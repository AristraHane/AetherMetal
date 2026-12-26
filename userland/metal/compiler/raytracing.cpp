// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's ray tracing on Mesa's ray queries, which its driver lowers to loops over the GPU's ray_intersection. An intersector is such a
// loop written out here, with the intersection functions it may call inlined.
#include "builtins.h"

#include <llvm/IR/Module.h>

namespace compiler {

using llvm::StringRef;

namespace {

enum Parameter { Winding, TriangleCull, GeometryCull, OpacityCull, ForcedOpacity, GeometryType, CurveBasis, CurveType, ControlPoints, Identity, AcceptAny, Parameters };
constexpr uint32_t opaque = 1;                         // of forced_opacity; 2 is non_opaque
enum IntersectionType { None, Triangle, Box };

}  // namespace

struct RayTracing {
    const Call &c;
    Translator &t = c.t;
    nir_builder *b = &t.b;
    StringRef function = c.name.split('.').first, tags = c.name.split('.').second;       // of get_ray_min_distance_intersection_query.instancing

    bool has(StringRef tag) const { return (("." + tags + ".").str()).find(("." + tag + ".").str()) != std::string::npos; }
    void checkTags() const {
        if (has("primitive_motion") || has("instance_motion")) c.refuse("is not supported: this GPU's ray tracing knows no motion");
        if (has("max_levels") || has("multi_level_instancing")) c.refuse("is not supported: this GPU's ray tracing knows one level of instances");
        for (StringRef known : {"instancing", "triangle_data", "world_space_data", "curve_data", "extended_limits"})
            if (has(known)) rest.push_back(known);
        if (rest.size() != unsigned(tags.empty() ? 0 : 1 + tags.count('.'))) c.refuse();
    }
    mutable std::vector<StringRef> rest;               // the tags that say nothing against it

    // ---- memory and control flow

    nir_def *word(uint64_t constantOffset, nir_def *address, unsigned bits = 32, unsigned count = 1, bool constant = true) const {
        return nir_load_global(b, count, bits, nir_iadd_imm(b, address, constantOffset), .access = gl_access_qualifier(constant ? ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER : 0),
                               .align_mul = bits / 8);
    }
    static nir_def *times(nir_builder *b, nir_def *n, uint32_t bytes) { return nir_imul_imm(b, nir_u2u64(b, n), bytes); }

    // What THEN makes if the condition holds, else OTHERWISE, whose members and types it must have.
    Value when(nir_def *condition, llvm::function_ref<Value()> then, const Value &otherwise) const {
        std::vector<nir_variable *> kept;
        auto declare = [&](auto &self, const Value &v) -> void {
            if (v.def) {
                const unsigned bits = v.def->bit_size;
                kept.push_back(nir_local_variable_create(t.impl, glsl_vector_type(bits == 1 ? GLSL_TYPE_BOOL : bits == 64 ? GLSL_TYPE_UINT64 : GLSL_TYPE_UINT, v.def->num_components), "choice"));
            }
            for (auto &member : v.members) self(self, member);
        };
        unsigned at = 0;
        auto put = [&](auto &self, const Value &v) -> void {
            if (v.def) nir_store_var(b, kept[at++], v.def, nir_component_mask(v.def->num_components));
            for (auto &member : v.members) self(self, member);
        };
        auto take = [&](auto &self, const Value &v) -> Value {
            Value loaded;
            if (v.def) loaded.def = nir_load_var(b, kept[at++]);
            for (auto &member : v.members) loaded.members.push_back(self(self, member));
            return loaded;
        };
        declare(declare, otherwise);
        nir_block *here = t.block(), *after = t.block();
        put(put, otherwise);
        nir_goto_if(b, here, condition, after);
        b->cursor = nir_after_block(here);
        at = 0;
        put(put, then());
        nir_goto(b, after);
        b->cursor = nir_after_block(after);
        at = 0;
        return take(take, otherwise);
    }
    nir_def *when(nir_def *condition, llvm::function_ref<nir_def *()> then, nir_def *otherwise) const {
        return when(condition, [&]() -> Value { return {then()}; }, Value{otherwise}).def;
    }

    // ---- a query

    using Query = Translator::RayQuery;

    unsigned create() const {
        Query q{};
        q.state = nir_local_variable_create(t.impl, glsl_uint_type(), "query");
        q.state->data.ray_query = true;
        q.structure = nir_local_variable_create(t.impl, glsl_uint64_t_type(), "structure");
        for (auto &p : q.parameters) p = nir_local_variable_create(t.impl, glsl_uint_type(), "parameter");
        nir_store_var(b, q.structure, nir_imm_int64(b, 0), 1);
        t.rayQueries.push_back(q);
        return t.rayQueries.size();
    }
    // The query that operand 0 leads to. One that a function keeps in memory is known when there is no other.
    Query query() const {
        nir_def *place = c.def(0);
        if (nir_def_is_const(place))
            if (uint64_t n = nir_scalar_as_uint(nir_get_scalar(place, 0)); n && n <= t.rayQueries.size()) return t.rayQueries[n - 1];
        if (t.rayQueries.size() != 1) c.refuse("is not supported where the function chooses among several intersection queries");
        return t.rayQueries[0];
    }

    nir_def *state(const Query &q) const { return &nir_build_deref_var(b, q.state)->def; }
    nir_def *structure(const Query &q) const { return nir_load_var(b, q.structure); }
    nir_def *value(const Query &q, nir_ray_query_value which, bool committed, unsigned lanes = 1, unsigned column = 0, unsigned bits = 32) const {
        return nir_rq_load(b, lanes, bits, state(q), .ray_query_value = which, .committed = committed, .column = column);
    }
    nir_def *type(const Query &q, bool committed) const {
        nir_def *x = value(q, nir_ray_query_value_intersection_type, committed);
        return committed ? x : nir_iadd_imm(b, x, 1);
    }

    // AT is the operand of the origin; direction, distances and structure follow, then the mask if there are instances, then the rest from
    // PARAMETERS on.
    void initialize(const Query &q, unsigned at, unsigned parameters, uint32_t moreFlags = 0) const {
        const bool instancing = has("instancing");
        nir_def *p[Parameters];
        for (unsigned i = 0; i < Identity; ++i) p[i] = c.def(parameters + i);
        p[Identity] = instancing ? nir_b2i32(b, c.def(parameters + Identity)) : nir_imm_int(b, 0);
        p[AcceptAny] = nir_b2i32(b, c.def(parameters + Identity + instancing));
        for (unsigned i = 0; i < Parameters; ++i) nir_store_var(b, q.parameters[i], p[i], 1);
        auto bits = [&](nir_def *x, unsigned from) { return nir_ishl_imm(b, nir_iand_imm(b, x, 3), from); };
        // Vulkan's flags: opaque 1, not opaque 2, end at the first hit 4, cull back faces 0x10, front 0x20, opaque 0x40, not opaque 0x80,
        // skip triangles 0x100, boxes 0x200. Vulkan's front is clockwise as Metal's is, unless this turns it round; Metal's bits for front
        // and back are the other way about.
        nir_def *cull = p[TriangleCull], *turned = nir_ior(b, nir_ishl_imm(b, cull, 1), nir_ushr_imm(b, cull, 1));
        nir_def *skipped = nir_ior(b, p[GeometryCull], nir_inot(b, p[GeometryType]));
        nir_def *flags = nir_ior(b, nir_iand_imm(b, p[ForcedOpacity], 3), nir_ishl_imm(b, p[AcceptAny], 2));
        flags = nir_ior(b, flags, bits(nir_bcsel(b, nir_ieq_imm(b, p[Winding], 0), turned, cull), 4));
        flags = nir_ior(b, flags, nir_ior(b, bits(p[OpacityCull], 6), bits(skipped, 8)));
        if (moreFlags & opaque) flags = nir_iand_imm(b, flags, ~3u);
        flags = nir_ior_imm(b, flags, moreFlags);
        nir_def *mask = instancing ? nir_iand_imm(b, c.def(at + 5), 0xff) : nir_imm_int(b, 0xff);
        nir_def *address = c.def(at + 4);
        nir_store_var(b, q.structure, address, 1);
        nir_rq_initialize(b, state(q), address, flags, mask, c.def(at), c.def(at + 2), c.def(at + 1), c.def(at + 3));
    }

    nir_def *instance(const Query &q, nir_def *id) const { return nir_iadd(b, structure(q), times(b, nir_iadd_imm(b, id, 1), shader::instanceStride)); }
    // Of the structure that an instance holds.
    nir_def *instanced(nir_def *instance) const {
        return nir_isub(b, word(shader::instanceNodes, instance, 64), nir_u2u64(b, word(shader::instanceNodesOffset, instance)));
    }
    // The hit geometry's GeometrySide; or 0.
    nir_def *side(const Query &q, bool committed) const {
        nir_def *primitives = has("instancing") ? instanced(instance(q, value(q, nir_ray_query_value_intersection_instance_id, committed))) : structure(q);
        nir_def *sides = word(shader::sideTableOffset, primitives, 64);
        nir_def *geometry = value(q, nir_ray_query_value_intersection_geometry_index, committed);
        return nir_bcsel(b, nir_ieq_imm(b, sides, 0), sides, nir_iadd(b, sides, times(b, geometry, sizeof(shader::GeometrySide))));
    }
    nir_def *primitiveData(const Query &q, bool committed) const {
        nir_def *entry = side(q, committed), *none = nir_imm_int64(b, 0);
        return when(nir_ine(b, entry, none), [&] {
            nir_def *data = word(offsetof(shader::GeometrySide, primitiveData), entry, 64);
            nir_def *stride = word(offsetof(shader::GeometrySide, primitiveStride), entry);
            nir_def *at = nir_iadd(b, data, nir_imul(b, nir_u2u64(b, value(q, nir_ray_query_value_intersection_primitive_index, committed)), nir_u2u64(b, stride)));
            return nir_bcsel(b, nir_ieq_imm(b, data, 0), data, at);
        }, none);
    }
    nir_def *userInstance(const Query &q, bool committed) const {
        return word(shader::instanceUserID, instance(q, value(q, nir_ray_query_value_intersection_instance_id, committed)));
    }
    void addColumns(const Query &q, bool toWorld, bool committed, std::vector<Value> &members) const {
        for (unsigned column = 0; column < 4; ++column)
            members.push_back({value(q, toWorld ? nir_ray_query_value_intersection_object_to_world : nir_ray_query_value_intersection_world_to_object, committed, 3, column)});
    }
    nir_def *frontFacing(const Query &q, bool committed) const {
        return nir_ixor(b, value(q, nir_ray_query_value_intersection_front_face, committed, 1, 0, 1), nir_ine_imm(b, nir_load_var(b, q.parameters[Winding]), 0));
    }

    // ---- an intersector

    nir_def *buffer(nir_def *table, nir_def *index) const {
        return word(offsetof(shader::IntersectionTable, buffers), nir_iadd(b, table, times(b, index, 8)), 64, 1, false);
    }

    Value input(const Query &q, const Input &in, nir_def *table, nir_def *payload) const {
        const auto kind = in.kind();
        auto *type = in.argument->getType();
        auto number = [&](nir_ray_query_value which, unsigned lanes = 1) -> Value { return {t.fit(value(q, which, false, lanes), type)}; };
        auto transform = [&](bool toWorld) -> Value {
            std::vector<Value> columns;
            addColumns(q, toWorld, false, columns);
            auto *g = glsl_array_type(glsl_vec_type(3), 4, 16);
            auto *matrix = nir_local_variable_create(t.impl, g, "transform");
            for (unsigned i = 0; i < 4; ++i) nir_store_array_var_imm(b, matrix, i, columns[i].def, 7);
            return {&nir_build_deref_var(b, matrix)->def};
        };
        if (kind == "origin") return number(nir_ray_query_value_intersection_object_ray_origin, 3);
        if (kind == "direction") return number(nir_ray_query_value_intersection_object_ray_direction, 3);
        if (kind == "world_space_origin") return number(nir_ray_query_value_world_ray_origin, 3);
        if (kind == "world_space_direction") return number(nir_ray_query_value_world_ray_direction, 3);
        if (kind == "min_distance") return number(nir_ray_query_value_tmin);
        if (kind == "max_distance") return {t.fit(value(q, nir_ray_query_value_intersection_t, true), type)};
        if (kind == "distance") return number(nir_ray_query_value_intersection_t);
        if (kind == "primitive_id") return number(nir_ray_query_value_intersection_primitive_index);
        if (kind == "geometry_id") return number(nir_ray_query_value_intersection_geometry_index);
        if (kind == "barycentric_coord") return number(nir_ray_query_value_intersection_barycentrics, 2);
        if (kind == "front_facing") return {frontFacing(q, false)};
        if (kind == "opaque_primitive") return {value(q, nir_ray_query_value_intersection_candidate_aabb_opaque, false, 1, 0, 1)};
        if (kind == "primitive_data") return {primitiveData(q, false)};
        if (kind == "geometry_intersection_function_table_offset") return {t.fit(tableOffset(q), type)};
        if (kind == "payload") return {payload};
        if (kind == "buffer" || kind == "visible_function_table" || kind == "intersection_function_table" || kind == "primitive_acceleration_structure" || kind == "instance_acceleration_structure")
            if (type->isPointerTy() && t.inBuffers(type->getPointerAddressSpace())) return {buffer(table, nir_imm_int(b, in.location()))};
        if (has("instancing")) {
            if (kind == "instance_id") return number(nir_ray_query_value_intersection_instance_id);
            if (kind == "user_instance_id") return {t.fit(userInstance(q, false), type)};
            if (kind == "instance_intersection_function_table_offset") return number(nir_ray_query_value_intersection_instance_sbt_index);
            if (kind == "object_to_world_transform") return transform(true);
            if (kind == "world_to_object_transform") return transform(false);
        }
        throw Refusal("The argument " + in.name() + " of the intersection function " + in.argument->getParent()->getName().str() + " is not supported");
    }

    nir_def *tableOffset(const Query &q) const {
        nir_def *entry = side(q, false);
        return when(nir_ine_imm(b, entry, 0), [&] { return word(offsetof(shader::GeometrySide, tableOffset), entry); }, nir_imm_int(b, 0));
    }

    // What the table's functions say of the candidate: whether it is a hit, at what distance if it is a box, and whether to go on.
    // Without a function a triangle is a hit and a box is none.
    Value judge(const Query &q, nir_def *table, nir_def *payload) const {
        nir_def *triangle = nir_ieq_imm(b, type(q, false), Triangle);
        Value verdict{nullptr, {{triangle}, {nir_imm_float(b, 0)}, {nir_imm_true(b)}}};
        nir_def *slot = tableOffset(q);
        if (has("instancing")) slot = nir_iadd(b, slot, value(q, nir_ray_query_value_intersection_instance_sbt_index, false));
        nir_def *known = nir_ult(b, slot, word(offsetof(shader::IntersectionTable, count), table));
        nir_def *handle = when(known, [&] { return word(offsetof(shader::IntersectionTable, handles), nir_iadd(b, table, times(b, slot, 4))); }, nir_imm_int(b, 0));
        for (auto &f : t.entry.intersections) {
            nir_def *chosen = nir_iand(b, nir_ieq(b, handle, Translator::handle(b, *f.function)), nir_ixor(b, triangle, nir_imm_bool(b, f.box)));
            verdict = when(chosen, [&] {
                std::vector<Value> arguments(f.function->arg_size());
                for (auto &a : f.function->args()) arguments[a.getArgNo()] = t.zero(a.getType());
                for (auto &in : f.inputs)
                    if (!in.argument->use_empty()) arguments[in.argument->getArgNo()] = input(q, in, table, payload);
                Value result = t.call(*f.function, std::move(arguments));
                auto output = [&](StringRef kind) -> nir_def * {
                    auto at = llvm::find(f.outputs, kind);
                    if (at == f.outputs.end()) return nullptr;
                    return result.members.empty() ? result.def : result.members.at(at - f.outputs.begin()).def;
                };
                nir_def *accept = output("accept_intersection"), *distance = output("distance"), *goOn = output("continue_search");
                if (!accept || (f.box && !distance)) throw Refusal("The intersection function " + f.function->getName().str() + " does not return what this driver expects");
                auto truth = [&](nir_def *x) { return x->bit_size == 1 ? x : nir_ine_imm(b, x, 0); };
                return Value{nullptr, {{truth(accept)}, {f.box ? distance : nir_imm_float(b, 0)}, {goOn ? truth(goOn) : nir_imm_true(b)}}};
            }, verdict);
        }
        return verdict;
    }

    // Operands: origin, direction, least and most distance, structure, [mask], table, payload, its size, parameters.
    Value intersect() const {
        const bool instancing = has("instancing");
        unsigned at = 5 + instancing;
        nir_def *table = c.def(at), *payload = c.def(at + 1);
        const unsigned parameters = at + 3;
        if (c.count() != parameters + Identity + instancing + 1) c.refuse("has a form that is not supported");
        // Without functions every triangle is a hit, which the GPU can decide alone, and no box is. Whether a triangle is opaque only matters
        // to be culled.
        const bool functions = !t.entry.intersections.empty() && !(nir_def_is_const(table) && !nir_scalar_as_uint(nir_get_scalar(table, 0)));
        const bool alone = !functions && c.constant(parameters + OpacityCull) == 0;
        const Query q = t.rayQueries[create() - 1];
        initialize(q, 0, parameters, (functions ? 0 : 0x200) | (alone ? opaque : 0));

        nir_block *again = t.block(), *candidate = t.block(), *done = t.block();
        nir_goto(b, again);
        b->cursor = nir_after_block(again);
        nir_goto_if(b, candidate, nir_rq_proceed(b, 1, state(q)), done);
        b->cursor = nir_after_block(candidate);
        if (functions) {
            nir_def *triangle = nir_ieq_imm(b, type(q, false), Triangle);
            const Value verdict = when(nir_ine_imm(b, table, 0), [&] { return judge(q, table, payload); }, Value{nullptr, {{triangle}, {nir_imm_float(b, 0)}, {nir_imm_true(b)}}});
            auto act = [&](nir_def *condition, llvm::function_ref<void()> action) {
                nir_block *here = t.block(), *after = t.block();
                nir_goto_if(b, here, condition, after);
                b->cursor = nir_after_block(here);
                action();
                nir_goto(b, after);
                b->cursor = nir_after_block(after);
            };
            nir_def *accepted = verdict.members[0].def;
            act(nir_iand(b, accepted, triangle), [&] { nir_rq_confirm_intersection(b, state(q)); });
            act(nir_iand(b, accepted, nir_inot(b, triangle)), [&] { nir_rq_generate_intersection(b, state(q), verdict.members[1].def); });
            act(nir_inot(b, verdict.members[2].def), [&] { nir_rq_terminate(b, state(q)); });
        } else nir_rq_confirm_intersection(b, state(q));
        nir_goto(b, again);
        b->cursor = nir_after_block(done);

        nir_def *found = type(q, true);
        Value miss = t.zero(c.call.getType());
        miss.members.at(1).def = c.def(3);
        return when(nir_ine_imm(b, found, None), [&] {
            Value v{nullptr, {{found}, {value(q, nir_ray_query_value_intersection_t, true)}, {value(q, nir_ray_query_value_intersection_primitive_index, true)},
                              {value(q, nir_ray_query_value_intersection_geometry_index, true)}, {primitiveData(q, true)}}};
            auto &m = v.members;
            if (instancing) m.insert(m.end(), {{value(q, nir_ray_query_value_intersection_instance_id, true)}, {userInstance(q, true)}});
            if (has("triangle_data")) {
                nir_def *triangle = nir_ieq_imm(b, found, Triangle);
                m.push_back({nir_bcsel(b, triangle, value(q, nir_ray_query_value_intersection_barycentrics, true, 2), nir_imm_vec2(b, 0, 0))});
                m.push_back({nir_iand(b, triangle, frontFacing(q, true))});
            }
            if (has("curve_data")) m.push_back({nir_imm_float(b, 0)});
            if (has("world_space_data")) {
                addColumns(q, false, true, m);
                addColumns(q, true, true, m);
            }
            if (m.size() != miss.members.size()) c.refuse("returns a form that is not supported");
            return v;
        }, miss);
    }

    // ---- functions of a query

    Value ofQuery(StringRef what) const {
        if (what == "allocate") return {nir_imm_int(b, create())};
        if (what == "deallocate") return {};
        const Query q = query();
        if (what == "reset") {
            const unsigned parameters = 6 + has("instancing");
            if (c.count() != parameters + Identity + has("instancing") + 1) c.refuse("has a form that is not supported");
            return initialize(q, 1, parameters), Value{};
        }
        if (what == "next") return {nir_rq_proceed(b, 1, state(q))};
        if (what == "abort") return nir_rq_terminate(b, state(q)), Value{};
        if (what == "commit_triangle_intersection") return nir_rq_confirm_intersection(b, state(q)), Value{};
        if (what == "commit_bounding_box_intersection") return nir_rq_generate_intersection(b, state(q), c.def(1)), Value{};
        if (what == "commit_curve_intersection") return {};                  // no structure holds curves
        if (what == "get_intersection_params") {
            auto *integer = llvm::Type::getInt32Ty(c.call.getContext()), *flag = llvm::Type::getInt1Ty(c.call.getContext());
            for (unsigned i = 0; i < Parameters; ++i) {
                if (c.count() < 1 + Parameters && i == Identity) continue;
                nir_def *p = nir_load_var(b, q.parameters[i]);
                auto *to = c.operand(i == AcceptAny ? c.count() - 1 : 1 + i);
                auto *type = i < Identity ? integer : flag;
                t.store(t.deref(to, type), type, {i < Identity ? p : nir_ine_imm(b, p, 0)}, 0);
            }
            return {};
        }

        auto *type = c.call.getType();
        auto number = [&](nir_ray_query_value which, bool committed, unsigned lanes = 1) -> Value { return {t.fit(value(q, which, committed, lanes), type)}; };
        if (what == "get_world_space_ray_origin") return number(nir_ray_query_value_world_ray_origin, false, 3);
        if (what == "get_world_space_ray_direction") return number(nir_ray_query_value_world_ray_direction, false, 3);
        if (what == "get_ray_min_distance") return number(nir_ray_query_value_tmin, false);
        const bool committed = what.consume_front("get_committed_") || what.consume_front("is_committed_");
        if (!committed && !what.consume_front("get_candidate_") && !what.consume_front("is_candidate_")) c.refuse();
        if (what == "intersection_type") return {this->type(q, committed)};
        if (what == "distance" || what == "triangle_distance") return number(nir_ray_query_value_intersection_t, committed);
        if (what == "primitive_id") return number(nir_ray_query_value_intersection_primitive_index, committed);
        if (what == "geometry_id") return number(nir_ray_query_value_intersection_geometry_index, committed);
        if (what == "instance_id") return number(nir_ray_query_value_intersection_instance_id, committed);
        if (what == "triangle_barycentric_coord") return number(nir_ray_query_value_intersection_barycentrics, committed, 2);
        if (what == "triangle_front_facing") return {frontFacing(q, committed)};
        if (what == "non_opaque_bounding_box") return {nir_inot(b, value(q, nir_ray_query_value_intersection_candidate_aabb_opaque, false, 1, 0, 1))};
        if (what == "ray_origin") return number(nir_ray_query_value_intersection_object_ray_origin, committed, 3);
        if (what == "ray_direction") return number(nir_ray_query_value_intersection_object_ray_direction, committed, 3);
        if (what.starts_with("curve_")) return t.zero(type);
        // The rest lies in the structure, which there has to be, and a hit in it.
        nir_def *there = nir_ine_imm(b, structure(q), 0);
        if (committed) there = nir_iand(b, there, nir_ine_imm(b, this->type(q, true), None));
        const bool toWorld = what == "object_to_world_transform";
        if (toWorld || what == "world_to_object_transform")
            return when(there, [&] {
                Value matrix;
                addColumns(q, toWorld, committed, matrix.members);
                return matrix;
            }, t.zero(type));
        if (what == "user_instance_id") return {when(there, [&] { return userInstance(q, committed); }, nir_imm_int(b, 0))};
        if (what == "primitive_data") return {when(there, [&] { return primitiveData(q, committed); }, nir_imm_int64(b, 0))};
        c.refuse();
    }

    // ---- structures and tables

    Value emit() const {
        if (function == "intersect") return checkTags(), intersect();
        if (StringRef what = function; what.consume_back("_intersection_query")) return checkTags(), ofQuery(what);
        if (function.starts_with("get_resource_id_") && function.ends_with("_acceleration_structure")) return {t.fit(c.def(0), c.call.getType())};
        if (function == "get_instance_count_instance_acceleration_structure")
            return {when(nir_ine_imm(b, c.def(0), 0), [&] { return nir_u2u32(b, word(shader::structureInstances, c.def(0), 64)); }, nir_imm_int(b, 0))};
        if (function == "get_primitive_acceleration_structure_instance_acceleration_structure" || function == "get_instance_acceleration_structure_instance_acceleration_structure")
            return {instanced(nir_iadd(b, c.def(0), times(b, nir_iadd_imm(b, c.def(1), 1), shader::instanceStride)))};
        if (function == "get_size_intersection_function_table")
            return {when(nir_ine_imm(b, c.def(0), 0), [&] { return word(offsetof(shader::IntersectionTable, count), c.def(0)); }, nir_imm_int(b, 0))};
        if (function == "get_buffer_intersection_function_table" || function == "get_visible_function_table_intersection_function_table") return {buffer(c.def(0), c.def(1))};
        if (function == "set_buffer_intersection_function_table" || function == "set_visible_function_table_intersection_function_table") {
            nir_store_global(b, c.def(1), nir_iadd(b, c.def(0), times(b, c.def(2), 8)), .align_mul = 8);
            return {};
        }
        c.refuse();
    }
};

Value Translator::rayTracing(const Call &call) { return RayTracing{call}.emit(); }

}  // namespace compiler
