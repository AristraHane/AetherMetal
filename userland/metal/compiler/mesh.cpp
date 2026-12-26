// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Object and mesh functions, which run as compute shaders: see MeshDraw in shader_abi.h. A mesh threadgroup's slot starts with how many
// primitives it set. Then come all that belongs to each vertex, all that belongs to each primitive, and the indices, a byte each.
#include "translator.h"
#include "builtins.h"

#include <algorithm>

namespace compiler {

using llvm::dyn_cast;

namespace {

constexpr unsigned headerBytes = 16;                   // the primitives, and room for the first vertex to start at a whole vector
constexpr auto unchanging = gl_access_qualifier(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

nir_def *at(nir_builder *b, nir_def *address, nir_def *offset) { return nir_iadd(b, address, nir_u2u64(b, offset)); }
nir_def *at(nir_builder *b, nir_def *address, uint32_t offset) { return nir_iadd_imm(b, address, offset); }

// The type each piece of data is set as, by its index: the metadata has but the name of it.
std::vector<llvm::Type *> typesOf(const llvm::Module &module, llvm::StringRef setter, size_t count) {
    std::vector<llvm::Type *> types(count);
    for (auto &function : module)
        if (function.getName().starts_with(setter))
            for (auto *user : function.users()) {
                auto *call = dyn_cast<llvm::CallInst>(user);
                auto *index = call && call->arg_size() == 4 ? dyn_cast<llvm::ConstantInt>(call->getArgOperand(1)) : nullptr;
                if (!index) throw Refusal("The mesh is filled in a way that is not supported");
                const uint64_t n = index->getZExtValue();                          // of data that a function constant turned off there is just the call
                if (n < count) types[n] = call->getArgOperand(3)->getType();
            }
    return types;
}

}  // namespace

nir_def *Translator::drawWords(uint32_t offset, unsigned words) {
    nir_def *draw = nir_pack_64_2x32(&b, recordWords(stage.arguments.meshDrawOffset(), 2));
    return nir_load_global(&b, words, 32, at(&b, draw, offset), .access = gl_access_qualifier(unchanging | ACCESS_CAN_SPECULATE), .align_mul = 4);
}

void Translator::arrangeMesh() {
    const auto &type = entry.mesh;
    auto arrange = [&](const std::vector<Item> &items, llvm::StringRef dataKind, llvm::StringRef setter, std::vector<MeshSlot::Member> &members) {
        const auto types = typesOf(module, setter, items.size());
        unsigned bytes = 0;
        for (auto &item : items) {
            MeshSlot::Member member{item, bytes, 1, true, std::nullopt};
            if (item.kind() == dataKind) {
                const uint64_t index = item.integer(0);
                auto *t = index < types.size() ? types[index] : nullptr;
                if (!t || !(member.location = varying(item))) continue;             // never set, or never read
                member.words = glsl_get_vector_elements(this->type(t));
                member.isFloat = t->isFPOrFPVectorTy();
            } else if (item.kind() == "position") member.words = 4;
            else if (item.kind() == "clip_distance") member.words = item.value("clip_distance_array_size").value_or(1);
            bytes += 4 * member.words;
            members.push_back(member);
        }
        return bytes;
    };
    slot.vertexBytes = arrange(type.vertex, "mesh_vertex_data", "air.set_vertex_data_mesh", slot.vertex);
    slot.primitiveBytes = arrange(type.primitive, "mesh_primitive_data", "air.set_primitive_data_mesh", slot.primitive);
    slot.vertices = headerBytes;
    slot.primitives = slot.vertices + type.vertices * slot.vertexBytes;
    slot.indices = slot.primitives + type.primitives * slot.primitiveBytes;
    auto &shape = stage.mesh;
    shape.corners = type.corners;
    shape.vertices = type.primitives * type.corners;
    shape.slotBytes = llvm::alignTo(slot.indices + shape.vertices, shader::meshUnit);
}

// Mesh threadgroups that an object function launched are one row. The grid that one of them belongs to is the last that starts at or before it.
void Translator::beginMesh() {
    using D = shader::MeshDraw;
    using G = shader::LaunchedGrid;
    nir_def *group = nir_load_workgroup_id(&b), *x = nir_channel(&b, group, 0);
    for (auto &input : entry.inputs)
        if (input.kind() == "payload") stage.mesh.payloadBytes = input.value("arg_type_size").value_or(0);
    const bool isMesh = entry.stage == shader::Stage::Mesh;
    if (isMesh) {
        if (key.amplification > 1) throw Refusal("Vertex amplification of meshes is not supported");
        if (stage.mesh.payloadBytes && !key.meshed) throw Refusal("The mesh function has a payload, and the pipeline no object function to write it");
        arrangeMesh();
    } else stage.mesh.mostThreadgroups = entry.maxMeshThreadgroups;

    nir_def *index = x, *object = nullptr;
    if (!isMesh || !key.meshed) {
        nir_def *groups = nir_load_num_workgroups(&b);
        nir_def *row = nir_iadd(&b, nir_imul(&b, nir_channel(&b, group, 2), nir_channel(&b, groups, 1)), nir_channel(&b, group, 1));
        index = nir_iadd(&b, nir_imul(&b, row, nir_channel(&b, groups, 0)), x);
        if (!isMesh) object = index;
    } else {
        nir_def *grids = drawAddress(offsetof(D, grids));
        auto load = [&](nir_def *n, unsigned offset, unsigned words) {
            return nir_load_global(&b, words, 32, at(&b, grids, nir_iadd_imm(&b, nir_imul_imm(&b, n, sizeof(G)), offset)), .access = unchanging, .align_mul = 4);
        };
        auto *low = nir_local_variable_create(impl, glsl_uint_type(), "object"), *left = nir_local_variable_create(impl, glsl_uint_type(), "objects");
        nir_store_var(&b, low, nir_imm_int(&b, 0), 1);
        nir_store_var(&b, left, drawWords(offsetof(D, objects), 1), 1);
        nir_block *test = block(), *halve = block(), *found = block();
        nir_goto(&b, test);
        b.cursor = nir_after_block(test);
        nir_goto_if(&b, halve, nir_ugt_imm(&b, nir_load_var(&b, left), 1), found);
        b.cursor = nir_after_block(halve);
        nir_def *count = nir_load_var(&b, left), *half = nir_ushr_imm(&b, count, 1), *from = nir_load_var(&b, low), *middle = nir_iadd(&b, from, half);
        nir_store_var(&b, low, nir_bcsel(&b, nir_uge(&b, x, load(middle, offsetof(G, first), 1)), middle, from), 1);
        nir_store_var(&b, left, nir_isub(&b, count, half), 1);
        nir_goto(&b, test);
        b.cursor = nir_after_block(found);
        object = nir_load_var(&b, low);
        nir_def *own = load(object, 0, 4);
        launchedGrid = nir_trim_vector(&b, own, 3);
        nir_def *nth = nir_isub(&b, x, nir_channel(&b, own, 3)), *width = nir_channel(&b, own, 0), *height = nir_channel(&b, own, 1);
        // The grid of a threadgroup that runs has no zero.
        nir_def *line = nir_udiv(&b, nth, width);
        launchedAt = nir_vec3(&b, nir_umod(&b, nth, width), nir_umod(&b, line, height), nir_udiv(&b, line, height));
    }
    if (object) {
        nir_def *offset = nir_imul(&b, nir_u2u64(&b, object), nir_u2u64(&b, drawWords(offsetof(D, payloadBytes), 1)));
        payload = nir_iadd(&b, drawAddress(offsetof(D, payloads)), offset);
    } else payload = nir_imm_int64(&b, 0);

    // A function that sets no primitives makes none, and one that sets no grid launches none.
    if (isMesh) {
        nir_def *offset = nir_imul_imm(&b, nir_u2u64(&b, index), stage.mesh.slotBytes);
        slotAddress = nir_iadd(&b, drawAddress(offsetof(D, slots)), offset);
        nir_store_global(&b, nir_imm_int(&b, 0), slotAddress, .align_mul = 16);
    } else {
        gridAddress = at(&b, drawAddress(offsetof(D, grids)), nir_imul_imm(&b, object, sizeof(G)));
        nir_store_global(&b, nir_imm_zero(&b, 4, 32), gridAddress, .align_mul = 16);
    }
    nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP, .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_global);
}

nir_def *Translator::launched(llvm::StringRef kind) {
    auto is = [&](const char *name) { return kind == name; };
    if (is("threadgroup_position_in_grid")) return launchedAt;
    if (is("threadgroups_per_grid")) return launchedGrid;
    nir_def *size = nir_load_workgroup_size(&b);
    if (is("thread_position_in_grid")) return nir_iadd(&b, nir_imul(&b, launchedAt, size), nir_load_local_invocation_id(&b));
    if (is("threads_per_grid")) return nir_imul(&b, launchedGrid, size);
    if (is("threads_per_threadgroup")) return size;
    if (is("thread_index_in_threadgroup")) return nir_load_local_invocation_index(&b);
    return nullptr;
}

Value emitMesh(const Call &c) {
    auto what = c.name;
    if (what.consume_front("set_threadgroups_per_grid_mesh_properties")) what = "grid";
    else {
        what.consume_front("set_");
        const auto end = what.find("_mesh");
        if (end == llvm::StringRef::npos) c.refuse();
        what = what.take_front(end);
    }
    llvm::SmallVector<nir_def *, 4> operands;
    for (unsigned i = 1; i < c.count(); ++i) operands.push_back(c.def(i));
    c.t.setMesh(what, operands);
    return {};
}

void Translator::setMesh(llvm::StringRef what, llvm::ArrayRef<nir_def *> x) {
    auto store = [&](nir_def *value, nir_def *address) { nir_store_global(&b, value, address, .align_mul = 4); };
    if (what == "grid" && gridAddress) return store(x[0], gridAddress);
    if (!slotAddress) throw Refusal("The function sets " + what.str() + " of a mesh it does not have");
    const auto &type = entry.mesh;
    if (what == "primitive_count") return store(nir_umin_imm(&b, x[0], type.primitives), slotAddress);
    if (what == "index" || what == "indices") {
        // Two or four at once may begin anywhere.
        nir_def *indices = at(&b, slotAddress, slot.indices);
        for (unsigned i = 0; i < x[1]->num_components; ++i) {
            nir_def *place = nir_umin_imm(&b, nir_iadd_imm(&b, x[0], i), stage.mesh.vertices - 1);
            nir_store_global(&b, nir_channel(&b, x[1], i), at(&b, indices, place), .align_mul = 1);
        }
        return;
    }
    auto set = [&](const std::vector<MeshSlot::Member> &members, unsigned start, unsigned bytes, unsigned most) {
        const bool data = what == "vertex_data" || what == "primitive_data", clip = what == "clip_distance";
        for (auto &member : members) {
            if (data ? member.item.kind() != ("mesh_" + what).str() || uint64_t(member.item.integer(0)) != nir_scalar_as_uint(nir_get_scalar(x[0], 0)) : member.item.kind() != what) continue;
            nir_def *which = nir_umin_imm(&b, x[data || clip], most - 1), *value = x[data || clip ? 2 : 1];
            nir_def *offset = nir_iadd_imm(&b, nir_imul_imm(&b, which, bytes), start + member.at);
            if (clip) offset = nir_iadd(&b, offset, nir_imul_imm(&b, nir_umin_imm(&b, x[0], member.words - 1), 4));
            value = data ? asVarying(member.item, value, member.isFloat) : value->bit_size == 1 ? nir_b2i32(&b, value) : value->bit_size == 32 ? value
                  : what == "position" || what == "point_size" || clip ? nir_f2f32(&b, value) : nir_u2u32(&b, value);
            store(value, at(&b, slotAddress, offset));
        }
    };
    set(slot.vertex, slot.vertices, slot.vertexBytes, type.vertices);
    set(slot.primitive, slot.primitives, slot.primitiveBytes, type.primitives);
}

// ---- drawing

std::vector<nir_shader *> Translator::rasterStage() {
    auto builder = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, shader->options, "meshes");
    auto *b = &builder;
    const auto &type = entry.mesh;
    nir_def *slots = nir_pack_64_2x32(b, loadRecord(b, shader::Stage::Mesh, offsetof(shader::MeshDraw, slots), 2));
    nir_def *own = nir_iadd(b, slots, nir_imul_imm(b, nir_u2u64(b, loadInstance(b)), stage.mesh.slotBytes));
    nir_def *vertex = nir_load_vertex_id(b), *primitive = nir_udiv_imm(b, vertex, type.corners);
    auto load = [&](nir_def *offset, unsigned words) { return nir_load_global(b, words, 32, at(b, own, offset), .access = unchanging, .align_mul = 4); };

    nir_def *drawn = nir_ult(b, primitive, nir_load_global(b, 1, 32, own, .access = unchanging, .align_mul = 16));
    nir_def *index = nir_u2u32(b, nir_load_global(b, 1, 8, at(b, own, nir_iadd_imm(b, vertex, slot.indices)), .access = unchanging, .align_mul = 1));
    nir_def *ofVertex = nir_iadd_imm(b, nir_imul_imm(b, nir_umin_imm(b, index, type.vertices - 1), slot.vertexBytes), slot.vertices);
    nir_def *ofPrimitive = nir_iadd_imm(b, nir_imul_imm(b, primitive, slot.primitiveBytes), slot.primitives);

    auto variable = [&](unsigned location, const glsl_type *t, const char *name) {
        auto *v = nir_variable_create(b->shader, nir_var_shader_out, t, name);
        v->data.location = location;
        return v;
    };
    auto put = [&](unsigned location, glsl_base_type base, nir_def *x) {
        nir_store_var(b, variable(location, glsl_vector_type(base, x->num_components), "out"), x, nir_component_mask(x->num_components));
    };
    nir_def *position = nullptr, *number = primitive;
    auto handOn = [&](const std::vector<MeshSlot::Member> &members, nir_def *place) {
        for (auto &member : members) {
            const auto kind = member.item.kind();
            nir_def *x = load(nir_iadd_imm(b, place, member.at), std::min(member.words, 4u));
            if (member.location) put(VARYING_SLOT_VAR0 + *member.location, member.isFloat ? GLSL_TYPE_FLOAT : GLSL_TYPE_UINT, x);
            else if (kind == "position") position = x;
            else if (kind == "point_size") put(VARYING_SLOT_PSIZ, GLSL_TYPE_FLOAT, x);
            else if (kind == "primitive_culled") drawn = nir_iand(b, drawn, nir_ieq_imm(b, x, 0));
            else if (kind == "render_target_array_index") put(VARYING_SLOT_LAYER, GLSL_TYPE_INT, nir_bcsel(b, drawn, x, nir_imm_int(b, 0)));
            else if (kind == "viewport_array_index") put(VARYING_SLOT_VIEWPORT, GLSL_TYPE_INT, nir_bcsel(b, drawn, x, nir_imm_int(b, 0)));
            else if (kind == "primitive_id") number = x;
            else if (kind == "clip_distance") {
                auto *distances = variable(VARYING_SLOT_CLIP_DIST0, glsl_array_type(glsl_float_type(), member.words, 0), "clip distances");
                distances->data.compact = true;
                b->shader->info.clip_distance_array_size = member.words;
                for (unsigned i = 0; i < member.words; ++i)
                    nir_store_deref(b, nir_build_deref_array_imm(b, nir_build_deref_var(b, distances), i), load(nir_iadd_imm(b, place, member.at + 4 * i), 1), 1);
            } else throw Refusal("The mesh output " + kind.str() + " is not supported");
        }
    };
    handOn(slot.vertex, ofVertex);
    handOn(slot.primitive, ofPrimitive);
    if (!position) throw Refusal("The mesh has no position");
    // The corners of what is not drawn are one point far outside.
    put(VARYING_SLOT_POS, GLSL_TYPE_FLOAT, nir_bcsel(b, drawn, position, nir_imm_vec4(b, 1024, 1024, 0, 1)));
    if (llvm::is_contained(key.varyings, primitiveName())) put(VARYING_SLOT_VAR0 + primitiveLocation, GLSL_TYPE_UINT, number);
    nir_shader_gather_info(b->shader, nir_shader_get_entrypoint(b->shader));
    return {b->shader};
}

}  // namespace compiler
