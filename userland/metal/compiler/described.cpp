// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Reads of buffers that nothing writes, through descriptors. The GPU fetches those as texels: they pass the texture caches, and a core
// gets several times as much per clock as by address. Only what differs between threads is worth it: the rest is read once, ahead of the
// shader. The descriptors are the windows of shader_abi.h, so all it takes is an address.
#include "arithmetic.h"
#include "translator.h"

#include "compiler/nir/nir_deref.h"

#include <algorithm>
#include <map>
#include <set>

namespace compiler {

namespace {

nir_alu_instr *asOperation(nir_def *def) {
    auto *from = nir_def_instr(def);
    return from->type == nir_instr_type_alu ? nir_instr_as_alu(from) : nullptr;
}
nir_intrinsic_instr *asIntrinsic(nir_def *def) {
    auto *from = nir_def_instr(def);
    return from->type == nir_instr_type_intrinsic ? nir_instr_as_intrinsic(from) : nullptr;
}

constexpr unsigned fixedAccess = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

nir_deref_instr *rootOf(nir_deref_instr *place) {
    while (place && (place->deref_type != nir_deref_type_cast || nir_src_is_deref(place->parent)))
        place = place->deref_type == nir_deref_type_var ? nullptr : nir_deref_instr_parent(place);
    return place;
}

// The word of the argument record that the 64-bit address ADDRESS was read from.
std::optional<uint32_t> recordWord(nir_def *address) {
    auto *pack = asOperation(address);
    if (!pack || pack->op != nir_op_pack_64_2x32 || pack->src[0].swizzle[0] != 0 || pack->src[0].swizzle[1] != 1) return std::nullopt;
    auto *load = asIntrinsic(pack->src[0].src.ssa);
    if (!load || load->intrinsic != nir_intrinsic_load_deref || !(nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE)) return std::nullopt;
    auto *element = nir_src_as_deref(load->src[0]);
    if (element->deref_type != nir_deref_type_array || !nir_src_is_const(element->arr.index)) return std::nullopt;
    auto *record = nir_deref_instr_parent(element);
    if (!record || record->deref_type != nir_deref_type_cast || nir_src_is_deref(record->parent)) return std::nullopt;
    auto *base = asOperation(record->parent.ssa);
    if (!base || base->op != nir_op_pack_64_2x32) return std::nullopt;
    auto *pushed = asIntrinsic(base->src[0].src.ssa);
    if (!pushed || pushed->intrinsic != nir_intrinsic_load_push_constant) return std::nullopt;
    return uint32_t(nir_src_as_uint(element->arr.index));
}

// The address of the argument record, which every shader is handed.
bool isPushed(nir_def *address) {
    auto *pack = asOperation(address);
    auto *pushed = pack && pack->op == nir_op_pack_64_2x32 ? asIntrinsic(pack->src[0].src.ssa) : nullptr;
    return pushed && pushed->intrinsic == nir_intrinsic_load_push_constant;
}

constexpr unsigned mostUnasked = 2, mostWork = 16;      // reads of one side of a branch, and what is computed there

// The most of a shader's constants that arrays may take. The others are for what is computed ahead, and for other stages.
constexpr uint32_t mostTables = 336 * 16, mostTablesElsewhere = 96 * 16;

// The same way from START as PLACE is from ROOT. With ASKED only threads for which that is true go anywhere but to the first element.
nir_deref_instr *rebuilt(nir_builder *b, nir_deref_instr *place, nir_deref_instr *root, nir_def *start, nir_variable_mode mode, nir_def *asked = nullptr) {
    std::vector<nir_deref_instr *> path;
    for (auto *step = place; step != root; step = nir_deref_instr_parent(step)) path.push_back(step);
    auto *moved = nir_build_deref_cast_with_alignment(b, start, mode, root->type, root->cast.ptr_stride, root->cast.align_mul, root->cast.align_offset);
    for (auto step = path.rbegin(); step != path.rend(); ++step)
        if (const bool pointer = (*step)->deref_type == nir_deref_type_ptr_as_array; asked && (pointer || (*step)->deref_type == nir_deref_type_array) &&
            !(nir_src_is_const((*step)->arr.index) && (!pointer || nir_src_as_int((*step)->arr.index) == 0))) {
            nir_def *index = nir_u2uN(b, (*step)->arr.index.ssa, moved->def.bit_size);
            index = nir_bcsel(b, asked, index, nir_imm_intN_t(b, 0, index->bit_size));
            moved = pointer ? nir_build_deref_ptr_as_array(b, moved, index) : nir_build_deref_array(b, moved, index);
        } else moved = (*step)->deref_type != nir_deref_type_cast ? nir_build_deref_follower(b, moved, *step) :
                nir_build_deref_cast_with_alignment(b, &moved->def, mode, (*step)->type, (*step)->cast.ptr_stride, (*step)->cast.align_mul, (*step)->cast.align_offset);
    return moved;
}

// The bytes from PARENT to STEP, but for its index if that is no constant. Nothing if they are not known.
std::optional<uint32_t> stepBytes(nir_deref_instr *step) {
    switch (step->deref_type) {
    case nir_deref_type_cast: return 0;
    case nir_deref_type_struct: {
        const int at = glsl_get_struct_field_offset(nir_deref_instr_parent(step)->type, step->strct.index);
        return at < 0 ? std::nullopt : std::optional(uint32_t(at));
    }
    case nir_deref_type_array: case nir_deref_type_ptr_as_array: {
        const unsigned stride = nir_deref_instr_array_stride(step);
        if (!stride) return std::nullopt;
        if (!nir_src_is_const(step->arr.index)) return stride;
        const int64_t at = nir_src_as_int(step->arr.index) * int64_t(stride);
        return at < 0 || at > int64_t(1) << 20 ? std::nullopt : std::optional(uint32_t(at));
    }
    default: return std::nullopt;
    }
}
bool isIndexed(nir_deref_instr *step) {
    return (step->deref_type == nir_deref_type_array || step->deref_type == nir_deref_type_ptr_as_array) && !nir_src_is_const(step->arr.index);
}

// The outermost array on the way to PLACE whose index differs between threads, if its length is known, or null. Of one element says
// nothing: that is how a buffer of any length is written.
nir_deref_instr *arrayOf(nir_deref_instr *place, nir_deref_instr *root) {
    nir_deref_instr *found = nullptr;
    bool words = true;                                 // whether everything so far is counted in whole ones
    for (auto *step = place; step != root; step = nir_deref_instr_parent(step)) {
        const auto bytes = stepBytes(step);
        if (!bytes) return nullptr;
        words &= *bytes % 4 == 0;
        if (int steps = 200; !isIndexed(step) || sameForAll(step->arr.index.ssa, steps)) continue;
        if (step->deref_type != nir_deref_type_array || !words) return nullptr;
        found = nir_deref_instr_parent(step);
    }
    return found && glsl_type_is_array(found->type) && glsl_get_length(found->type) > 1 && glsl_get_explicit_stride(found->type) ? found : nullptr;
}
uint32_t tableBytes(nir_deref_instr *table) {
    uint64_t n = uint64_t(glsl_get_length(table->type)) * glsl_get_explicit_stride(table->type);
    return n > UINT32_MAX ? UINT32_MAX : uint32_t(n);
}

// Assuming valid indices into the declared arrays, even the last field
// of the last element must fit. Never count run-time pointer arithmetic
// as an array dimension. Test before each add and multiply.
bool fieldFits(nir_deref_instr *place, nir_deref_instr *array, uint32_t width) {
    uint32_t left = tableBytes(array);
    if (!width || width > left) return false;
    left -= width;
    for (auto *step = place; step != array; step = nir_deref_instr_parent(step)) {
        if (!step) return false;
        auto bytes = stepBytes(step);
        if (!bytes || *bytes % 4) return false;
        if (!isIndexed(step)) {
            if (*bytes > left) return false;
            left -= *bytes;
            continue;
        }
        if (step->deref_type != nir_deref_type_array || !*bytes) return false;
        auto *parent = nir_deref_instr_parent(step);
        if (!parent || !glsl_type_is_array(parent->type)) return false;
        uint32_t length = glsl_get_length(parent->type);
        if (!length || length - 1 > left / *bytes) return false;
        left -= (length - 1) * *bytes;
    }
    return true;
}

// Whether two addresses that no thread differs in are the same.
bool sameAddress(nir_deref_instr *a, nir_deref_instr *b, nir_deref_instr *rootA, nir_deref_instr *rootB) {
    for (;; a = nir_deref_instr_parent(a), b = nir_deref_instr_parent(b)) {
        if (a == rootA || b == rootB) return a == rootA && b == rootB && a->parent.ssa == b->parent.ssa;
        if (a->deref_type != b->deref_type) return false;
        if (a->deref_type == nir_deref_type_struct ? stepBytes(a) != stepBytes(b) : a->deref_type != nir_deref_type_cast &&
            (nir_deref_instr_array_stride(a) != nir_deref_instr_array_stride(b) || !nir_srcs_equal(a->arr.index, b->arr.index))) return false;
    }
}

// Whether PLACE is for every thread that does not ASK for it one that KNOWN has: a loop over all but the thread's own element leaves
// out an index that equals the one of KNOWN. ASKED is what the branch wants to be true, or false without THEN.
bool leavesOut(nir_def *asked, bool then, nir_deref_instr *place, nir_deref_instr *root, nir_deref_instr *known, nir_deref_instr *knownRoot) {
    nir_scalar choice = nir_scalar_resolved(asked, 0);
    while (nir_scalar_is_alu(choice) && nir_scalar_alu_op(choice) == nir_op_inot) choice = nir_scalar_chase_alu_src(choice, 0), then = !then;
    if (!nir_scalar_is_alu(choice) || nir_scalar_alu_op(choice) != (then ? nir_op_ine : nir_op_ieq)) return false;
    const nir_scalar same[] = {nir_scalar_chase_alu_src(choice, 0), nir_scalar_chase_alu_src(choice, 1)};
    auto equal = [&](nir_def *a, nir_def *b) {
        nir_scalar x = nir_scalar_resolved(a, 0), y = nir_scalar_resolved(b, 0);
        if (nir_scalar_equal(x, y)) return true;
        auto widened = [](nir_scalar n) { return nir_scalar_is_alu(n) && (nir_scalar_alu_op(n) == nir_op_u2u64 || nir_scalar_alu_op(n) == nir_op_i2i64); };
        if (widened(x) && widened(y) && nir_scalar_alu_op(x) == nir_scalar_alu_op(y)) x = nir_scalar_chase_alu_src(x, 0), y = nir_scalar_chase_alu_src(y, 0);
        return nir_scalar_equal(x, y) || (nir_scalar_equal(x, same[0]) && nir_scalar_equal(y, same[1])) || (nir_scalar_equal(x, same[1]) && nir_scalar_equal(y, same[0]));
    };
    for (;; place = nir_deref_instr_parent(place), known = nir_deref_instr_parent(known)) {
        if (place == root || known == knownRoot) return place == root && known == knownRoot && place->parent.ssa == known->parent.ssa;
        if (place->deref_type != known->deref_type) return false;
        switch (place->deref_type) {
        case nir_deref_type_cast: if (place->type != known->type) return false; break;
        case nir_deref_type_struct: if (stepBytes(place) != stepBytes(known)) return false; break;
        case nir_deref_type_array: case nir_deref_type_ptr_as_array:
            if (nir_deref_instr_array_stride(place) != nir_deref_instr_array_stride(known) || !equal(place->arr.index.ssa, known->arr.index.ssa)) return false;
            break;
        default: return false;
        }
    }
}

// Behind everything that the address TABLE is computed from.
nir_cursor behind(nir_deref_instr *table, nir_deref_instr *root) {
    nir_instr *last = nir_def_instr(root->parent.ssa);
    for (auto *step = table; step != root; step = nir_deref_instr_parent(step)) {
        if (!isIndexed(step)) continue;
        auto *from = nir_def_instr(step->arr.index.ssa);
        if (from->block == last->block ? from->index > last->index : nir_block_dominates(last->block, from->block)) last = from;
    }
    return nir_after_instr(last);
}


// Canonicalize the arithmetic that describes a table before comparing
// addresses. Do not move a load or change any of its access flags.
bool entryArithmetic(nir_def *def, nir_block *first, int &steps) {
    if (--steps < 0) return false;
    auto *ins = nir_def_instr(def);
    if (ins->block == first) return true;
    if (ins->type == nir_instr_type_alu) {
        auto *op = nir_instr_as_alu(ins);
        if (op->op != nir_op_u2u64 && op->op != nir_op_iadd) return false;
        for (unsigned i = 0; i < nir_op_infos[op->op].num_inputs; ++i)
            if (!entryArithmetic(op->src[i].src.ssa, first, steps)) return false;
        return true;
    }
    return ins->type == nir_instr_type_load_const;
}

void shareArithmetic(nir_def *def, nir_block *first) {
    auto *ins = nir_def_instr(def);
    if (ins->block == first) return;
    if (ins->type == nir_instr_type_alu) {
        auto *op = nir_instr_as_alu(ins);
        for (unsigned i = 0; i < nir_op_infos[op->op].num_inputs; ++i)
            shareArithmetic(op->src[i].src.ssa, first);
    }
    nir_instr_move(nir_after_block_before_jump(first), ins);
}

struct Read {
    nir_intrinsic_instr *load;
    nir_deref_instr *root;
    uint32_t guessed;                                  // the buffer, if nothing but shader::BuffersApart speaks for it
    unsigned bits;                                     // of the texels it is read by: two or four bytes together are one
};

}  // namespace

// The address that a buffer of the record has, or that of the record if the application left the buffer out, whose address is 0 then.
static nir_def *standFor(nir_def *address) {
    nir_builder at = nir_builder_at(nir_after_instr(nir_def_instr(address)));
    auto *words = asOperation(address);
    auto *record = asOperation(nir_deref_instr_parent(nir_src_as_deref(asIntrinsic(words->src[0].src.ssa)->src[0]))->parent.ssa);
    nir_def *own = nir_mov_alu(&at, words->src[0], 2), *other = nir_mov_alu(&at, record->src[0], 2);
    return nir_pack_64_2x32(&at, nir_bcsel(&at, nir_ieq_imm(&at, nir_ior(&at, nir_channel(&at, own, 0), nir_channel(&at, own, 1)), 0), other, own));
}

// What a thread of a kernel reads and writes in its buffers, see CompiledStage::sweptBytes. BUFFER says whether an address is one's.
template <typename Known> static uint32_t sweptBytes(nir_function_impl *impl, Known buffer) {
    constexpr unsigned mostInstructions = 1000;
    uint32_t bytes = 0;
    unsigned instructions = 0;
    foreach_list_typed(nir_cf_node, node, node, &impl->body) if (node->type == nir_cf_node_loop) return 0;
    nir_foreach_block(block, impl) {
        for (auto *parent = block->cf_node.parent; parent; parent = parent->parent) if (parent->type == nir_cf_node_loop) return 0;
        nir_foreach_instr(i, block) {
            if (++instructions > mostInstructions || i->type == nir_instr_type_call || i->type == nir_instr_type_tex) return 0;
            if (nir_def *def = nir_instr_def(i); def && def->bit_size == 64 && buffer(def))                // nor may the address get out
                nir_foreach_use(use, def) if (nir_src_use_instr(use)->type != nir_instr_type_deref) return 0;
            if (i->type != nir_instr_type_intrinsic) continue;
            auto *use = nir_instr_as_intrinsic(i);
            const auto &info = nir_intrinsic_infos[use->intrinsic];
            const bool load = use->intrinsic == nir_intrinsic_load_deref, store = use->intrinsic == nir_intrinsic_store_deref;
            if (load || store) {
                auto *place = nir_src_as_deref(use->src[0]);
                if (!nir_deref_mode_may_be(place, nir_var_mem_global)) continue;
                auto *root = rootOf(place);
                if (!root || root->parent.ssa->bit_size != 64) return 0;
                if (load && isPushed(root->parent.ssa)) continue;                  // the record itself
                if (!buffer(root->parent.ssa)) return 0;
                const nir_def *value = load ? &use->def : use->src[1].ssa;
                bytes += value->num_components * value->bit_size / 8;
            } else if (!(info.flags & NIR_INTRINSIC_CAN_ELIMINATE) && use->intrinsic != nir_intrinsic_barrier) return 0;
            else if (info.num_srcs && nir_src_is_deref(use->src[0])) return 0;
        }
    }
    return bytes;
}

// Reads of a parameter in constant memory, marked as such by access(), may run ahead of the shader, and so where the function would not have
// come to them. A buffer that the application left out has the address 0. The argument record stands in for it then.
void Translator::readParametersAhead() {
    if (entry.stage == shader::Stage::Compute && !key.tile) stage.sweptBytes = sweptBytes(impl, [&](nir_def *address) {
        const auto word = recordWord(address);
        for (uint32_t left = word ? stage.arguments.buffers : 0; left; left &= left - 1)
            if (stage.arguments.bufferOffset(unsigned(std::countr_zero(left))) == 4 * *word) return true;
        return false;
    });
    std::map<nir_def *, nir_def *> stands;
    std::vector<std::pair<nir_intrinsic_instr *, nir_deref_instr *>> reads;
    nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
        if (i->type != nir_instr_type_intrinsic) continue;
        auto *load = nir_instr_as_intrinsic(i);
        if (load->intrinsic != nir_intrinsic_load_deref || !(nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE)) continue;
        if (nir_intrinsic_access(load) & ACCESS_IN_BOUNDS) {
            nir_intrinsic_set_access(load, gl_access_qualifier(nir_intrinsic_access(load) & ~unsigned(ACCESS_IN_BOUNDS)));
            continue;
        }
        auto *place = nir_src_as_deref(load->src[0]);
        if (!nir_deref_mode_is(place, nir_var_mem_global)) continue;
        auto *root = rootOf(place);
        if (root && root->parent.ssa->bit_size == 64 && isPushed(root->parent.ssa)) continue;                  // the record itself
        if (root && root->parent.ssa->bit_size == 64 && recordWord(root->parent.ssa)) reads.push_back({load, root});
        else nir_intrinsic_set_access(load, gl_access_qualifier(nir_intrinsic_access(load) & ~unsigned(ACCESS_CAN_SPECULATE)));
    }
    for (auto [load, root] : reads) {
        nir_def *address = root->parent.ssa, *&stand = stands[address];
        if (!stand) stand = standFor(address);
        nir_builder at = nir_builder_at(nir_before_instr(&load->instr));
        nir_src_rewrite(&load->src[0], &rebuilt(&at, nir_src_as_deref(load->src[0]), root, stand, nir_var_mem_global)->def);
    }
    nir_progress(!reads.empty(), impl, nir_metadata_control_flow);
    NIR_PASS(_, shader, nir_opt_dce);
}

void Translator::readThroughDescriptors() {
    // A function that writes nowhere reads what stays the same, also behind the pointers of an argument buffer.
    const nir_opt_access_options options = {.is_vulkan = true};
    NIR_PASS(_, shader, nir_opt_access, &options);
    auto &a = stage.arguments;
    uint32_t fixed = 0;                                // the buffers in device memory that nothing writes while the function runs
    for (auto &input : entry.inputs) {
        if (input.argument->use_empty() || input.kind() == "texture" || input.kind() == "sampler" || !input.argument->getType()->isPointerTy()) continue;
        const unsigned space = input.argument->getType()->getPointerAddressSpace();
        if (space != Device && space != Private) continue;
        // Metal's compiler assumes that no other argument leads to the same bytes, unless it is told otherwise.
        if (!input.argument->hasAttribute("air-buffer-no-alias") && !input.argument->hasNoAliasAttr()) continue;
        if ((input.has("write") || input.has("read_write")) && !(space == Device && input.argument->onlyReadsMemory())) continue;
        for (unsigned n = input.location(), end = n + input.count(); n < end && n < 31; ++n) fixed |= 1u << n;
    }
    fixed &= a.buffers;

    auto bufferAt = [&](nir_def *address) -> uint32_t {                            // its bit
        const auto word = recordWord(address);
        for (uint32_t left = word ? a.buffers : 0; left; left &= left - 1)
            if (a.bufferOffset(unsigned(std::countr_zero(left))) == 4 * *word) return left & -left;
        return 0;
    };
    // An array of buffers may hold one twice for all that Metal's compiler knows. The driver sees whether it does.
    uint32_t written = 0;
    bool guess = entry.stage == shader::Stage::Compute && !key.tile && !(key.refuted & shader::BuffersApart) && !(a.writtenTextures[0] | a.writtenTextures[1]);
    nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
        if (!guess || i->type != nir_instr_type_intrinsic) continue;
        auto *use = nir_instr_as_intrinsic(i);
        const auto &info = nir_intrinsic_infos[use->intrinsic];
        if (info.flags & NIR_INTRINSIC_CAN_ELIMINATE) continue;
        const nir_intrinsic_op elsewhere[] = {nir_intrinsic_barrier, nir_intrinsic_store_shared, nir_intrinsic_shared_atomic, nir_intrinsic_shared_atomic_swap, nir_intrinsic_store_scratch};
        if (std::ranges::find(elsewhere, use->intrinsic) != std::end(elsewhere)) continue;
        auto *place = info.num_srcs && nir_src_is_deref(use->src[0]) ? nir_src_as_deref(use->src[0]) : nullptr;
        if (place && !nir_deref_mode_may_be(place, nir_var_mem_global)) continue;
        auto *root = place ? rootOf(place) : nullptr;
        const uint32_t buffer = root && root->parent.ssa->bit_size == 64 ? bufferAt(root->parent.ssa) : 0;
        written |= buffer;
        // Anything else that has an effect may be a write to who knows where.
        if (!buffer && !nir_intrinsic_has_semantic(use, NIR_INTRINSIC_SUBGROUP)) guess = false;
    }


    if (entry.stage == shader::Stage::Fragment) {
        bool moved = false;
        auto *first = nir_start_block(impl);
        nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
            if (i->type != nir_instr_type_intrinsic || block == first) continue;
            auto *load = nir_instr_as_intrinsic(i);
            if (load->intrinsic != nir_intrinsic_load_deref || load->def.bit_size != 32 ||
                (nir_intrinsic_access(load) & (fixedAccess | ACCESS_VOLATILE | ACCESS_ATOMIC |
                                               ACCESS_COHERENT | ACCESS_NON_READABLE)) != fixedAccess) continue;
            auto *place = nir_src_as_deref(load->src[0]);
            auto *root = nir_deref_mode_is(place, nir_var_mem_global) ? rootOf(place) : nullptr;
            int budget = 200;
            if (!root || root->parent.ssa->bit_size != 64 || !sameForAll(root->parent.ssa, budget)) continue;
            auto *table = arrayOf(place, root);
            if (!table || tableBytes(table) > mostTables ||
                !fieldFits(place, table, 4 * load->def.num_components)) continue;
            auto share = [&](nir_def *v) {
                int steps = 200;
                if (nir_def_instr(v)->block != first && entryArithmetic(v, first, steps)) {
                    shareArithmetic(v, first);
                    moved = true;
                }
            };
            share(root->parent.ssa);
            for (auto *step = table; step != root; step = nir_deref_instr_parent(step))
                if (isIndexed(step)) share(step->arr.index.ssa);
        }
        if (moved) {
            nir_progress(true, impl, nir_metadata_control_flow);
            NIR_PASS(_, shader, nir_opt_copy_prop);
            NIR_PASS(_, shader, nir_opt_cse);
        }
    }

    std::vector<Read> reads;
    struct Tabled {
        nir_deref_instr *array, *root;
        uint32_t bytes;
        std::vector<Read> reads;
    };
    std::vector<Tabled> tables;
    nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
        if (i->type != nir_instr_type_intrinsic) continue;
        auto *load = nir_instr_as_intrinsic(i);
        if (load->intrinsic != nir_intrinsic_load_deref || load->def.bit_size < 8 || load->def.bit_size > 32 || load->def.num_components > 4) continue;
        if (nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_ATOMIC | ACCESS_COHERENT | ACCESS_NON_READABLE)) continue;
        auto *place = nir_src_as_deref(load->src[0]);
        if (!nir_deref_mode_is(place, nir_var_mem_global)) continue;
        auto *root = rootOf(place);
        if (!root || root->parent.ssa->bit_size != 64) continue;
        uint32_t guessed = 0;
        if ((nir_intrinsic_access(load) & fixedAccess) != fixedAccess) {
            const uint32_t buffer = bufferAt(root->parent.ssa);
            if (!(buffer & fixed)) guessed = guess ? buffer & ~written : 0;
            if (!(buffer & fixed) && !guessed) continue;
        }
        int steps = 200;
        if (sameForAll(&place->def, steps)) {
            continue;
        }
        const unsigned size = load->def.bit_size, bits = size > 8 ? size : 8 * util_next_power_of_two(load->def.num_components);
        uint32_t least = 0, offset = 0;
        const bool known = nir_get_explicit_deref_align(place, true, &least, &offset);
        if (bits > 8 && (known ? nir_combined_align(least, offset) < bits / 8 : size == 8)) continue;
        if (steps = 200; !sameForAll(root->parent.ssa, steps)) continue;
        if (auto *table = !guessed && size == 32 ? arrayOf(place, root) : nullptr; table && tableBytes(table) <= mostTables &&
            fieldFits(place, table, 4 * load->def.num_components)) {
            auto same = std::ranges::find_if(tables, [&](const Tabled &t) { return t.bytes == tableBytes(table) && sameAddress(t.array, table, t.root, root); });
            if (same == tables.end()) same = tables.insert(tables.end(), {table, root, tableBytes(table), {}});
            same->reads.push_back({load, root, guessed, bits});
        } else reads.push_back({load, root, guessed, bits});
    }
    // Arrays of known length are copied to the constants ahead of the shader, where an index costs next to nothing: first those that are
    // read in most places for their size.
    std::ranges::stable_sort(tables, [](const Tabled &a, const Tabled &b) { return a.bytes * b.reads.size() < b.bytes * a.reads.size(); });
    if (!tables.empty()) nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_instr_index);
    std::vector<nir_def *> bases;
    for (Tabled &table : tables) {
        nir_builder ahead = nir_builder_at(behind(table.array, table.root));
        bases.push_back(&rebuilt(&ahead, table.array, table.root, table.root->parent.ssa, nir_var_mem_global)->def);
    }
    uint32_t room = entry.stage == shader::Stage::Fragment ? mostTables : mostTablesElsewhere;
    for (Tabled &table : tables) {
        const uint32_t whole = (table.bytes + 15) & ~15u;
        if (whole > room) {
            reads.insert(reads.end(), table.reads.begin(), table.reads.end());
            continue;
        }
        room -= whole;
        // An aligned field proves the array origin only when every variable
        // stride preserves that alignment and the fixed displacement agrees.
        // A witness in a different control-flow arm must never be used.
        std::vector<nir_block *> aligned;
        const bool wholeTable = table.bytes == whole && entry.stage == shader::Stage::Fragment;
        uint32_t originMul = 0, originOffset = 0;
        const bool knownOrigin = wholeTable && nir_get_explicit_deref_align(table.array, false, &originMul, &originOffset) &&
                                 originMul >= 16 && originOffset % 16 == 0;
        if (wholeTable && !knownOrigin) {
            for (const Read &read : table.reads) {
                auto *place = nir_src_as_deref(read.load->src[0]);
                uint32_t mul = 0, offset = 0;
                if (!nir_get_explicit_deref_align(place, false, &mul, &offset) || mul < 16) continue;
                uint64_t fixed = 0;
                bool exact = true;
                for (auto *step = place, *array = arrayOf(place, read.root); step != array; step = nir_deref_instr_parent(step)) {
                    const uint32_t bytes = *stepBytes(step);
                    if (isIndexed(step)) exact &= bytes % 16 == 0;
                    else fixed += bytes;
                }
                if (exact && fixed % 16 == offset % 16)
                    aligned.push_back(read.load->instr.block);
            }
        }
        // An ordinary 32-bit global load can handle a dword-aligned
        // table. Limit these to eight vec4s to bound preamble register use.
        const bool small = wholeTable && whole <= 8 * 16 && std::ranges::all_of(table.reads, [](const Read &read) {
            uint32_t mul = 0, offset = 0;
            return nir_get_explicit_deref_align(nir_src_as_deref(read.load->src[0]), false, &mul, &offset) &&
                   mul >= 4 && offset % 4 == 0;
        });
        if (entry.stage == shader::Stage::Fragment && !knownOrigin && aligned.empty() && !small) {
            // Same descriptor path as a table that would exceed the budget.
            reads.insert(reads.end(), table.reads.begin(), table.reads.end());
            room += whole;
            continue;
        }
        for (const Read &read : table.reads) {
            nir_builder at = nir_builder_at(nir_before_instr(&read.load->instr));
            nir_def *word = nullptr;
            bool exact = knownOrigin || std::ranges::any_of(aligned, [&](nir_block *block) {
                return block == read.load->instr.block || nir_block_dominates(block, read.load->instr.block);
            });
            uint32_t fixedBytes = 0;
            for (auto *place = nir_src_as_deref(read.load->src[0]), *step = place, *array = arrayOf(place, read.root); step != array; step = nir_deref_instr_parent(step)) {
                const uint32_t bytes = *stepBytes(step);
                if (!isIndexed(step)) fixedBytes += bytes;
                else {
                    exact &= bytes % 16 == 0;
                    nir_def *part = nir_imul_imm(&at, nir_u2u32(&at, step->arr.index.ssa), bytes / 4);
                    word = word ? nir_iadd(&at, part, word) : part;
                }
            }
            nir_def_replace(&read.load->def, nir_load_global_offset(&at, read.load->def.num_components, 32, bases[&table - tables.data()], nir_iadd_imm(&at, word, fixedBytes / 4),
                .access = gl_access_qualifier(fixedAccess | ACCESS_CAN_SPECULATE), .align_mul = exact ? 16u : 4u,
                .align_offset = exact ? fixedBytes % 16 : 0u, .offset_shift = 2, .range = table.bytes));
        }
        nir_progress(true, impl, nir_metadata_control_flow);
    }
    if (reads.empty()) {
        NIR_PASS(_, shader, nir_opt_dce);
        return;
    }

    // Where each buffer starts, by the size of what is read from there: the slot of a window and the bytes from the start of that.
    std::map<std::pair<nir_def *, unsigned>, nir_def *> starts;
    auto startOf = [&](nir_def *address, unsigned bits) {
        nir_def *&start = starts[{address, bits}];
        if (start) return start;
        nir_builder at = nir_builder_at(nir_after_instr(nir_def_instr(address)));
        // The window that begins at least as far ahead of it as they are apart, where there is one: an index may be negative.
        const bool single = bits == 8;
        const uint32_t apart = single ? shader::byteWindowShift : shader::windowShift, last = (single ? shader::byteWindows : shader::windows) - 1;
        const uint32_t first = single ? shader::firstByteWindow : shader::firstWindow;
        nir_def *window = nir_u2u32(&at, nir_ushr_imm(&at, address, apart));
        window = nir_umin_imm(&at, nir_usub_sat(&at, window, nir_imm_int(&at, 1)), last);
        nir_def *bytes = nir_iadd_imm(&at, nir_isub(&at, nir_unpack_64_2x32_split_x(&at, address), nir_ishl_imm(&at, window, apart)), -int64_t(shader::windowStart(0)));
        static_assert(shader::windowStart(0) == shader::byteWindowStart(0));
        const unsigned shift = unsigned(std::countr_zero(bits / 8));
        if (shift) bytes = nir_ishl_imm(&at, nir_ushr_imm(&at, bytes, shift), shift);
        return start = nir_vec3(&at, nir_imm_int(&at, 0), nir_iadd_imm(&at, nir_ishl_imm(&at, window, 1), first), bytes);
    };
    // A choice of a read or two costs more in branches than the reads do. They move ahead of the branch, with all else on their side of it. The
    // threads that did not ask for one read the first element of the same buffer instead, which there is.
    std::map<nir_instr *, Read *> unasked;
    if (entry.stage == shader::Stage::Compute) {
        std::map<nir_instr *, Read *> known;
        for (Read &read : reads) if (recordWord(read.root->parent.ssa)) known[&read.load->instr] = &read;
        for (bool again = !known.empty(); again;) {
            // The branches that are a choice between values, and all that moving a read left of its own. Then an outer one may be the next.
            const nir_opt_peephole_select_options choices = {.limit = mostWork, .indirect_load_ok = true, .expensive_alu_ok = true};
            NIR_PASS(_, shader, nir_opt_peephole_select, &choices);
            again = false;
            nir_metadata_require(impl, nir_metadata_dominance);
            nir_foreach_block(block, impl) {
                auto *parent = block->cf_node.parent;
                if (parent->type != nir_cf_node_if) continue;
                auto *branch = nir_cf_node_as_if(parent);
                const bool then = nir_if_first_then_block(branch) == block;
                if (block != (then ? nir_if_last_then_block(branch) : nir_if_last_else_block(branch)) ||
                    (!then && block != nir_if_first_else_block(branch))) continue;
                std::vector<Read *> here;
                unsigned work = 0;
                bool possible = true;
                nir_foreach_instr(i, block)
                    if (auto one = known.find(i); one != known.end()) here.push_back(one->second);
                    else possible &= nir_instr_can_speculate(i), work += i->type == nir_instr_type_alu;
                if (!possible || here.empty() || here.size() > mostUnasked || work > mostWork) continue;
                auto *before = nir_cf_node_as_block(nir_cf_node_prev(parent));
                std::set<Read *> safe;                 // the threads that do not ask for it have read that element already
                for (Read *read : here) for (Read &other : reads)
                    if (std::ranges::find(here, &other) == here.end() && other.bits == read->bits && nir_block_dominates(other.load->instr.block, before) &&
                        other.load->def.num_components * other.load->def.bit_size >= read->load->def.num_components * read->load->def.bit_size &&
                        leavesOut(branch->condition.ssa, then, nir_src_as_deref(read->load->src[0]), read->root, nir_src_as_deref(other.load->src[0]), other.root))
                        safe.insert(read);
                nir_foreach_instr_safe(i, block) nir_instr_move(nir_after_block(before), i);
                nir_builder at = nir_builder_at(nir_after_block(before));
                for (Read *read : here) {
                    if (safe.contains(read)) continue;
                    at.cursor = nir_before_instr(&read->load->instr);
                    nir_def *asked = then ? branch->condition.ssa : nir_inot(&at, branch->condition.ssa);
                    auto *place = rebuilt(&at, nir_src_as_deref(read->load->src[0]), read->root, read->root->parent.ssa, nir_var_mem_global, asked);
                    nir_src_rewrite(&read->load->src[0], &place->def);
                    read->root = rootOf(place);
                    unasked[&read->load->instr] = read;
                }
                again = true;
            }
            nir_progress(again, impl, nir_metadata_none);
        }
    }
    std::map<nir_def *, nir_def *> stands;
    for (const Read &read : reads) {
        if (read.guessed && written) {
            stage.assumes |= shader::BuffersApart;
            stage.readsApart |= read.guessed;
            stage.writesApart = written;
        }
        auto *place = nir_src_as_deref(read.load->src[0]);
        nir_def *address = read.root->parent.ssa;
        if (unasked.contains(&read.load->instr)) {
            auto &stand = stands[address];
            address = stand = stand ? stand : standFor(address);
        }
        nir_def *start = startOf(address, read.bits);
        nir_builder at = nir_builder_at(nir_before_instr(&read.load->instr));
        auto *moved = rebuilt(&at, place, read.root, start, nir_var_mem_ssbo);
        const auto access = gl_access_qualifier(nir_intrinsic_access(read.load) | fixedAccess);
        if (read.bits > read.load->def.bit_size) {
            moved = nir_build_deref_cast_with_alignment(&at, &moved->def, nir_var_mem_ssbo, glsl_uintN_t_type(read.bits), read.bits / 8, read.bits / 8, 0);
            nir_def *bytes = nir_unpack_bits(&at, nir_load_deref_with_access(&at, moved, access), 8);
            nir_def_replace(&read.load->def, nir_trim_vector(&at, bytes, read.load->def.num_components));
            continue;
        }
        nir_src_rewrite(&read.load->src[0], &moved->def);
        nir_intrinsic_set_access(read.load, access);
    }
    // A descriptor spans an address window, not one buffer. A short
    // conditional does not imply that an inactive lane has a valid
    // address. All other reads keep the speculation rights that they had.
    nir_progress(true, impl, nir_metadata_control_flow);
    NIR_PASS(_, shader, nir_opt_dce);
}

// Turnip adds the byte offset of a deref to its base as an unsigned number of 32 bits. An index below zero, which is legal where the
// application bound the buffer with an offset, would lead 4 GB too far. The way to such a place starts 2 GB ahead of the buffer instead, and
// its index is that much higher: the sum in 32 bits stays positive, and the address is exact. Reads through descriptors need none of this,
// their offsets start in the middle of a window.
void Translator::keepSigns() {
    auto positive = [](auto &self, nir_def *n, unsigned depth) -> bool {
        auto *from = nir_def_instr(n);
        if (from->type == nir_instr_type_load_const) return nir_const_value_as_int(nir_instr_as_load_const(from)->value[0], n->bit_size) >= 0;
        auto *sum = asOperation(n);
        if (!sum) return false;
        if (sum->op == nir_op_u2u64) return sum->src[0].src.ssa->bit_size <= 32;
        auto source = [&](unsigned i) { return self(self, sum->src[i].src.ssa, depth + 1); };
        return sum->op == nir_op_iadd && depth < 4 && n->num_components == 1 && source(0) && source(1);
    };
    std::vector<nir_deref_instr *> places;
    nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
        if (i->type != nir_instr_type_deref) continue;
        auto *place = nir_instr_as_deref(i);
        if (!nir_deref_mode_is(place, nir_var_mem_global)) continue;
        bool used = false;                             // other than on the way to another place
        nir_foreach_use(use, &place->def) used |= nir_src_use_instr(use)->type != nir_instr_type_deref;
        if (used) places.push_back(place);
    }
    std::map<std::pair<nir_def *, uint32_t>, nir_def *> starts;
    bool progress = false;
    for (auto *place : places) {
        auto *root = rootOf(place);
        if (!root || root == place || root->parent.ssa->bit_size != 64) continue;
        std::vector<nir_deref_instr *> path;
        nir_deref_instr *behind = nullptr;             // the first step with such an index
        for (auto *step = place; step != root; step = nir_deref_instr_parent(step)) {
            path.push_back(step);
            const bool counted = step->deref_type == nir_deref_type_array || step->deref_type == nir_deref_type_ptr_as_array;
            if (counted && nir_deref_instr_array_stride(step) && !positive(positive, step->arr.index.ssa, 0)) behind = step;
        }
        if (!behind) continue;
        // A whole number of elements and, unless they are huge, of pages: what is known of the alignment holds.
        const uint32_t stride = nir_deref_instr_array_stride(behind);
        uint32_t whole = 4096;
        while (whole > 1 && uint64_t(whole) * stride > 1u << 31) whole /= 2;
        const uint32_t count = std::max(1u, (1u << 31) / (whole * stride)) * whole;
        nir_def *&start = starts[{root->parent.ssa, count * stride}];
        if (!start) {
            nir_def *address = root->parent.ssa;
            nir_builder at = nir_builder_at(nir_def_instr(address)->type == nir_instr_type_phi ? nir_after_phis(nir_def_instr(address)->block)
                                                                                                : nir_after_instr(nir_def_instr(address)));
            start = nir_iadd_imm(&at, address, -int64_t(uint64_t(count) * stride));
        }
        nir_builder at = nir_builder_at(nir_before_instr(&place->instr));
        auto *moved = nir_build_deref_cast_with_alignment(&at, start, place->modes, root->type, root->cast.ptr_stride, root->cast.align_mul, root->cast.align_offset);
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            auto *step = *it;
            if (step == behind) {
                nir_def *index = nir_u2u64(&at, nir_iadd_imm(&at, nir_u2u32(&at, step->arr.index.ssa), count));
                moved = step->deref_type == nir_deref_type_array ? nir_build_deref_array(&at, moved, index) : nir_build_deref_ptr_as_array(&at, moved, index);
            } else if (step->deref_type == nir_deref_type_cast)
                moved = nir_build_deref_cast_with_alignment(&at, &moved->def, place->modes, step->type, step->cast.ptr_stride, step->cast.align_mul, step->cast.align_offset);
            else moved = nir_build_deref_follower(&at, moved, step);
        }
        nir_foreach_use_safe(use, &place->def)
            if (nir_src_use_instr(use)->type != nir_instr_type_deref) nir_src_rewrite(use, &moved->def);
        progress = true;
    }
    nir_progress(progress, impl, nir_metadata_control_flow);
    if (progress) NIR_PASS(_, shader, nir_opt_dce);
}

}  // namespace compiler
