// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "machine_code.h"

#include <algorithm>
#include <bit>
#include <mutex>
#include <utility>

#include "tu_descriptor_set.h"
#include "tu_shader.h"
#include "util/blob.h"
#include "vk_alloc.h"


namespace compiler {

struct CodeGenerator::State {
    struct fd_dev_id id{};
    struct fd_dev_info info{};
    tu_compiler compiler{};
};

CodeGenerator::CodeGenerator() : state(std::make_unique<State>()) {
    state->id.chip_id = shader::chipID;
    state->info = fd_dev_info(&state->id);
    tu_compiler_options options{};
    options.no_multi_pos = true;                       // or the most views allowed would be what every draw has
    if (tu_compiler_init(&state->compiler, &state->id, &state->info, &options, state->info.props.max_sets - 1, state->info.props.supports_double_threadsize, shader::ucheTrapBase,
                         vk_default_allocator()) != VK_SUCCESS)
        throw Refusal("The GPU's compiler does not start");
    // Turnip publishes the common sample count, but A7xx and later expose 8x on individual formats.
    // NIR must not assume that a loop over texture2d_ms::get_num_samples() ends after four iterations.
    if (state->compiler.ir3->gen >= 7) state->compiler.ir3->nir_options.max_samples = 8;
}

CodeGenerator::~CodeGenerator() { tu_compiler_finish(&state->compiler); }

const nir_shader_compiler_options *CodeGenerator::options() const { return ir3_get_compiler_options(state->compiler.ir3); }

namespace {

// Slots of the argument record lead to descriptors that exist whether or not the code that uses them runs.
bool fromRecord(nir_def *slot) {
    auto scalar = nir_scalar_resolved(slot, 0);
    while (nir_scalar_is_alu(scalar) && (nir_scalar_alu_op(scalar) == nir_op_u2u32 || nir_scalar_alu_op(scalar) == nir_op_u2u64 || nir_scalar_alu_op(scalar) == nir_op_iadd))
        scalar = nir_scalar_chase_alu_src(scalar, 0);
    return nir_scalar_is_intrinsic(scalar) && nir_scalar_intrinsic_op(scalar) == nir_intrinsic_load_deref &&
           (nir_intrinsic_access(nir_instr_as_intrinsic(nir_def_instr(scalar.def))) & ACCESS_CAN_SPECULATE);
}

nir_def *descriptor(nir_builder *b, nir_def *slot) {
    return nir_bindless_resource_ir3(b, 32, slot, .desc_set = 0, .access = fromRecord(slot) ? ACCESS_CAN_SPECULATE : gl_access_qualifier(0));
}

// Fragment coverage is sometimes decided by a comparison of values already
// available at entry. Delay nothing that computes derivatives. Cross only
// read-only, lane-local work and retain demote's helper-invocation semantics.
namespace EarlyCoverage {

static bool resource(nir_intrinsic_instr *slot) {
    return slot && slot->intrinsic == nir_intrinsic_bindless_resource_ir3 &&
           nir_intrinsic_desc_set(slot) == 0 && !(unsigned(nir_intrinsic_access(slot)) & ~unsigned(ACCESS_CAN_SPECULATE)) &&
           slot->src[0].ssa->num_components == 1 && slot->src[0].ssa->bit_size == 32;
}

static bool sample(nir_tex_instr *tex, bool entry) {
    // No sample is moved or rewritten. Keep the original handles and
    // non-uniform flags. Outside entry, require explicit level selection.
    if (tex->is_sparse || tex->input_attachment_index || tex->is_gather_implicit_lod ||
        tex->texture_2_non_uniform || tex->sampler_2_non_uniform || tex->embedded_sampler || tex->embedded_sampler_2)
        return false;
    const bool implicit = tex->op == nir_texop_tex;
    if (implicit ? !entry : (tex->op != nir_texop_txl && tex->op != nir_texop_txf)) return false;
    if (!entry && nir_tex_instr_has_implicit_derivative(tex)) return false;
    unsigned coords = 0, textures = 0, samplers = 0, levels = 0, comparisons = 0;
    for (unsigned i = 0; i < tex->num_srcs; ++i) {
        auto &source = tex->src[i];
        switch (source.src_type) {
        case nir_tex_src_coord: ++coords; break;
        case nir_tex_src_lod: ++levels; break;
        case nir_tex_src_comparator: ++comparisons; break;
        case nir_tex_src_texture_handle:
        case nir_tex_src_sampler_handle:
            if (!resource(nir_def_as_intrinsic_or_null(source.src.ssa))) return false;
            if (source.src_type == nir_tex_src_texture_handle) ++textures;
            else ++samplers;
            break;
        default: return false;
        }
    }
    return coords == 1 && textures == 1 && samplers == unsigned(tex->op != nir_texop_txf) &&
           levels == unsigned(!implicit) && comparisons == unsigned(tex->is_shadow);
}

static bool read(nir_intrinsic_instr *op, bool entry) {
    auto *ref = nir_src_as_deref(op->src[0]);
    const unsigned flags = nir_intrinsic_access(op);
    if (entry && nir_deref_mode_is(ref, nir_var_shader_in)) return flags == 0;
    // Even previously speculated immutable loads stay exactly where they were.
    // Never acquire a new dereference or a stronger access qualifier here.
    constexpr unsigned required = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
    constexpr unsigned allowed = required | ACCESS_CAN_SPECULATE | ACCESS_IS_SPECULATED;
    return nir_deref_mode_is(ref, nir_var_mem_global) && (flags & required) == required &&
           !(flags & ~allowed) && nir_intrinsic_can_reorder(op);
}

static bool apply(nir_shader *s) {
    if (s->info.stage != MESA_SHADER_FRAGMENT || !s->info.fs.uses_discard) return false;
    auto *impl = nir_shader_get_entrypoint(s);
    auto *first = nir_start_block(impl);
    nir_intrinsic_instr *demote = nullptr;
    bool crossedSample = false;
    nir_foreach_block(block, impl) {
        const bool entry = block == first;
        // No loops, exits, or other control transfers. Both the comparison
        // and the demote must run on exactly the same paths as before.
        for (auto *p = block->cf_node.parent; p; p = p->parent)
            if (p->type == nir_cf_node_loop) return false;
        nir_foreach_instr(instr, block) {
            switch (instr->type) {
            case nir_instr_type_load_const:
            case nir_instr_type_phi:
            case nir_instr_type_deref:
            case nir_instr_type_undef: continue;
            case nir_instr_type_alu:
                if (!nir_instr_can_speculate(instr)) return false;
                continue;
            case nir_instr_type_tex:
                if (!sample(nir_instr_as_tex(instr), entry)) return false;
                crossedSample |= !entry && !demote;
                continue;
            case nir_instr_type_intrinsic: break;
            default: return false;
            }
            auto *op = nir_instr_as_intrinsic(instr);
            switch (op->intrinsic) {
            case nir_intrinsic_load_frag_coord:
            case nir_intrinsic_load_push_constant:
                if (!entry) return false;
                break;
            case nir_intrinsic_load_deref:
                if (!read(op, entry)) return false;
                break;
            case nir_intrinsic_bindless_resource_ir3:
                if (!resource(op)) return false;
                break;
            case nir_intrinsic_demote_if:
                if (demote || entry || block->cf_node.parent->type != nir_cf_node_function) return false;
                demote = op;
                break;
            case nir_intrinsic_demote:
                // A later unconditional demote on one arm stays after the
                // original decision. It cannot affect anything crossed.
                if (!demote) return false;
                break;
            case nir_intrinsic_store_deref:
                if (!demote || !nir_deref_mode_is(nir_src_as_deref(op->src[0]), nir_var_shader_out) ||
                    nir_intrinsic_access(op) != 0) return false;
                break;
            default: return false;  // Includes helper tests, interlocks, subgroups, derivatives, writes and barriers.
            }
        }
    }
    if (!demote || !crossedSample) return false;

    auto *test = nir_def_as_alu_or_null(demote->src[0].ssa);
    if (!test || test->instr.block != demote->instr.block || !list_is_singular(&test->def.uses) ||
        test->def.bit_size != 1 || test->def.num_components != 1) return false;
    switch (test->op) {
    case nir_op_flt: case nir_op_fge: case nir_op_feq: case nir_op_fneu: break;
    default: return false;
    }
    nir_instr *local = nullptr;
    for (unsigned i = 0; i != 2; ++i) {
        auto *src = nir_def_instr(test->src[i].src.ssa);
        if (src->block == first) continue;
        if (local || src->block != demote->instr.block || src->type != nir_instr_type_load_const) return false;
        local = src;
    }
    // Move the original instructions, preserving every test operand,
    // swizzle and floating-point control. The first block stays intact.
    if (local) nir_instr_move(nir_after_block_before_jump(first), local);
    nir_instr_move(nir_after_block_before_jump(first), &test->instr);
    nir_instr_move(nir_after_block_before_jump(first), &demote->instr);
    nir_progress(true, impl, nir_metadata_control_flow);
    return true;
}

}  // namespace EarlyCoverage


bool useDescriptors(nir_builder *b, nir_instr *instruction, void *) {
    b->cursor = nir_before_instr(instruction);
    if (instruction->type == nir_instr_type_tex) {
        auto *tex = nir_instr_as_tex(instruction);
        bool progress = false;
        for (unsigned i = 0; i < tex->num_srcs; ++i) {
            const auto kind = tex->src[i].src_type;
            if (kind != nir_tex_src_texture_heap_offset && kind != nir_tex_src_sampler_heap_offset) continue;
            nir_src_rewrite(&tex->src[i].src, descriptor(b, tex->src[i].src.ssa));
            tex->src[i].src_type = kind == nir_tex_src_texture_heap_offset ? nir_tex_src_texture_handle : nir_tex_src_sampler_handle;
            progress = true;
        }
        return progress;
    }
    if (instruction->type != nir_instr_type_intrinsic) return false;
    auto *image = nir_instr_as_intrinsic(instruction);
    switch (image->intrinsic) {
    case nir_intrinsic_image_heap_load: case nir_intrinsic_image_heap_store: case nir_intrinsic_image_heap_atomic: case nir_intrinsic_image_heap_atomic_swap:
        nir_rewrite_image_intrinsic(image, descriptor(b, image->src[0].ssa), nir_image_intrinsic_type_bindless);
        return true;
    default: return false;
    }
}


namespace RenderOffsets {

using shader::render_offsets::Plan;

static bool is(nir_scalar s, nir_op op) {
    return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

static nir_scalar arg(nir_scalar s, unsigned which) {
    return nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, which));
}

static bool equal(nir_scalar a, nir_scalar b) {
    return a.def == b.def && a.comp == b.comp;
}

static bool zero(nir_scalar s) {
    return nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 0;
}

static bool pair(nir_def *d, nir_scalar (&out)[2]) {
    if (d->bit_size != 64 || d->num_components != 1) return false;
    auto s = nir_scalar_chase_movs(nir_get_scalar(d, 0));
    if (!is(s, nir_op_pack_64_2x32)) return false;
    const auto &v = nir_instr_as_alu(nir_def_instr(s.def))->src[0];
    for (unsigned i = 0; i != 2; ++i)
        out[i] = nir_scalar_chase_movs(nir_get_scalar(v.src.ssa, v.swizzle[i]));
    return out[0].def->bit_size == 32 && out[1].def->bit_size == 32;
}

static bool record(nir_scalar lo, nir_scalar hi) {
    if (lo.def != hi.def || lo.comp != 0 || hi.comp != 1 || !nir_scalar_is_intrinsic(lo) ||
        nir_scalar_intrinsic_op(lo) != nir_intrinsic_load_push_constant) return false;
    auto *p = nir_def_as_intrinsic(lo.def);
    const bool fs = nir_cf_node_get_function(&p->instr.block->cf_node)->function->shader->info.stage == MESA_SHADER_FRAGMENT;
    const auto kind = fs ? shader::Stage::Fragment : shader::Stage::Vertex;
    return nir_intrinsic_base(p) == 0 && nir_src_is_const(p->src[0]) &&
           nir_src_as_uint(p->src[0]) == shader::recordAddressOffset(kind);
}

static bool readonlyLoad(nir_intrinsic_instr *l) {
    if (l->intrinsic != nir_intrinsic_load_global_offset || l->src[0].ssa->bit_size != 64 ||
        l->src[1].ssa->bit_size != 32 || l->src[1].ssa->num_components != 1 ||
        nir_intrinsic_offset_shift(l)) return false;
    constexpr unsigned fixed = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
    const unsigned access = nir_intrinsic_access(l);
    return (access & fixed) == fixed &&
           !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_NON_READABLE | ACCESS_ATOMIC));
}

static bool fixedOffset(nir_intrinsic_instr *l, uint32_t end, uint32_t &start) {
    if (!readonlyLoad(l) || !nir_src_is_const(l->src[1])) return false;
    const uint64_t base = uint64_t(nir_src_as_uint(l->src[1])) + nir_intrinsic_base(l);
    if (base + l->def.num_components * uint64_t(l->def.bit_size / 8) > end) return false;
    start = uint32_t(base);
    return true;
}

// Match both direct buffer addresses and the front end's exact null guard.
// The selected slot must be a non-null inline binding whenever this variant is used.
static bool slotFor(nir_def *d, const shader::Arguments &args, uint32_t &slot, nir_def *&pushed, nir_def **raw = nullptr) {
    nir_scalar words[2];
    if (!pair(d, words)) return false;
    if (is(words[0], nir_op_bcsel)) {
        if (!is(words[1], nir_op_bcsel)) return false;
        auto cond = arg(words[0], 0);
        if (!equal(cond, arg(words[1], 0)) || !is(cond, nir_op_ieq) ||
            !record(arg(words[0], 1), arg(words[1], 1))) return false;
        auto a = arg(cond, 0), b = arg(cond, 1);
        if (zero(a)) std::swap(a, b);
        if (!zero(b) || !is(a, nir_op_ior)) return false;
        words[0] = arg(words[0], 2);
        words[1] = arg(words[1], 2);
        const auto x = arg(a, 0), y = arg(a, 1);
        if (!(equal(x, words[0]) && equal(y, words[1])) &&
            !(equal(x, words[1]) && equal(y, words[0]))) return false;
    }
    if (words[0].def != words[1].def || words[0].comp || words[1].comp != 1 ||
        !nir_scalar_is_intrinsic(words[0])) return false;
    auto *load = nir_def_as_intrinsic(words[0].def);
    uint32_t offset;
    if (!fixedOffset(load, 8u * std::popcount(args.buffers), offset) || offset % 8 ||
        load->def.num_components != 2 || load->def.bit_size != 32) return false;
    pushed = load->src[0].ssa;
    nir_scalar address[2];
    if (!pair(pushed, address) || !record(address[0], address[1])) return false;
    uint32_t slots = args.buffers;
    for (unsigned i = 0; i < offset / 8; ++i) slots &= slots - 1;
    slot = std::countr_zero(slots);
    if (raw) *raw = words[0].def;
    return slot < 31;
}

struct Read {
    nir_intrinsic_instr *load;
    uint32_t source, byte, add, group;
    nir_def *pushed;
};

static bool match(nir_intrinsic_instr *l, const shader::Arguments &args, Read &r) {
    if (!readonlyLoad(l) || nir_intrinsic_base(l)) return false;
    // No change of load width or flags. The displacement remains a byte
    // displacement and the effective address retains its alignment.
    if (nir_cf_node_get_function(&l->instr.block->cf_node)->function->shader->info.stage != MESA_SHADER_FRAGMENT &&
        (l->def.bit_size != 32 || l->def.num_components != 4 ||
         nir_intrinsic_align_mul(l) < 16 || nir_intrinsic_align_offset(l) % 16)) return false;
    auto index = nir_scalar_chase_movs(nir_get_scalar(l->src[1].ssa, 0));
    uint32_t add = 0;
    if (is(index, nir_op_iadd)) {
        auto a = arg(index, 0), b = arg(index, 1);
        if (nir_scalar_is_const(a)) std::swap(a, b);
        if (!nir_scalar_is_const(b)) return false;
        add = uint32_t(nir_scalar_as_uint(b));
        index = a;
    }
    if (!nir_scalar_is_intrinsic(index) || index.def->bit_size != 32) return false;
    auto *field = nir_def_as_intrinsic(index.def);
    uint32_t start;
    if (!fixedOffset(field, shader::render_offsets::keptBytes, start) || !slotFor(field->src[0].ssa, args, r.source, r.pushed)) return false;
    r.load = l;
    r.byte = start + index.comp * 4u;
    r.add = add;
    return true;
}

static bool specialize(nir_shader *s, const shader::Arguments &args, Plan &plan) {
    const bool fragment = s->info.stage == MESA_SHADER_FRAGMENT;
    if ((!fragment && s->info.stage != MESA_SHADER_VERTEX) || !args.buffers || args.tessellated ||
        args.writtenBuffers || args.writtenTextures[0] || args.writtenTextures[1]) return false;
    // Match Turnip's explicit IO lowering on the clone only. The ordinary shader keeps its exact input.
    NIR_PASS(_, s, nir_convert_address_format, nir_var_mem_global,
             nir_address_format_64bit_global, nir_address_format_64bit_global_32bit_offset);
    NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_global, nir_address_format_64bit_global_32bit_offset);
    for (unsigned i = 0; i < 3; ++i) {
        NIR_PASS(_, s, nir_opt_algebraic);
        NIR_PASS(_, s, nir_opt_constant_folding);
        NIR_PASS(_, s, nir_opt_copy_prop);
        NIR_PASS(_, s, nir_opt_dce);
        NIR_PASS(_, s, nir_opt_cse);
    }
    std::vector<Read> reads;
    auto *impl = nir_shader_get_entrypoint(s);
    nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
        if (i->type != nir_instr_type_intrinsic) continue;
        Read r{};
        if (!match(nir_instr_as_intrinsic(i), args, r)) continue;
        if (reads.empty()) plan.slot = r.source;
        if (plan.slot != r.source) continue;
        for (r.group = 0; r.group < plan.count; ++r.group)
            if (plan.groups[r.group].byte == r.byte) break;
        if (r.group == plan.count) {
            if (plan.count == shader::render_offsets::maxGroups) return false;
            plan.groups[plan.count++] = {r.byte, r.add, 0};
        }
        auto &g = plan.groups[r.group];
        const auto high = std::max(g.first + g.span, r.add);
        g.first = std::min(g.first, r.add);
        g.span = high - g.first;
        reads.push_back(r);
    }
    if (!plan.valid(args.buffers) || reads.size() < 3 || reads.size() > (fragment ? 256u : 64u)) return false;
    // The encoder verifies every active raw address is non-null before selecting the variant.
    // Drop only the exact stand-in guard matched above. Other uses still see their original values.
    nir_foreach_block(block, impl) nir_foreach_instr_safe(i, block) {
        if (i->type != nir_instr_type_intrinsic) continue;
        auto *l = nir_instr_as_intrinsic(i);
        if (!readonlyLoad(l)) continue;
        nir_def *fresh = nullptr, *owner = nullptr;
        uint32_t slot = 0;
        if (!slotFor(l->src[0].ssa, args, slot, owner, &fresh)) continue;
        nir_builder at = nir_builder_at(nir_before_instr(i));
        nir_src_rewrite(&l->src[0], nir_pack_64_2x32(&at, fresh));
    }
    const uint32_t suffix = (args.bytes() + 15u) & ~15u;
    for (const Read &r : reads) {
        auto *l = r.load;
        nir_builder at = nir_builder_at(nir_before_instr(&l->instr));
        auto *b = &at;
        // Only this initialized record suffix is newly speculatable. Never inspect the GPU's
        // argument-buffer contents on CPU or widen or move the original target load here.
        const unsigned arrayWord = r.group & ~3u;
        auto *indexBlock = nir_load_global_offset(b, 4, 32, r.pushed, nir_imm_int(b, suffix + 4u * arrayWord),
            .access = gl_access_qualifier(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
            .align_mul = 16, .align_offset = 0);
        auto *index = nir_channel(b, indexBlock, r.group & 3u);
        auto *base = l->src[0].ssa;
        auto *low = nir_iadd(b, nir_unpack_64_2x32_split_x(b, base), index);
        auto *carry = nir_b2i32(b, nir_ult(b, low, index));
        auto *high = nir_iadd(b, nir_unpack_64_2x32_split_y(b, base), carry);
        nir_src_rewrite(&l->src[0], nir_pack_64_2x32_split(b, low, high));
        nir_src_rewrite(&l->src[1], nir_imm_int(b, int(r.add - plan.groups[r.group].first)));
    }
    nir_progress(true, impl, nir_metadata_control_flow);
    NIR_PASS(_, s, nir_opt_copy_prop);
    NIR_PASS(_, s, nir_opt_dce);
    NIR_PASS(_, s, nir_opt_cse);
    return true;
}

// Require exact, static access to a private stage record.
static bool pushRecord(nir_shader *s, const shader::Arguments &args, const Plan &plan, uint32_t &extent) {
    const bool fs = s->info.stage == MESA_SHADER_FRAGMENT;
    const uint32_t start = fs ? 96 : 32, capacity = fs ? 128 : 64;
    const uint32_t suffix = (args.bytes() + 15u) & ~15u;
    if (!suffix || suffix + plan.bytes() > capacity) return false;
    extent = start + suffix + plan.bytes();
    if (!plan.count) {
        NIR_PASS(_, s, nir_convert_address_format, nir_var_mem_global, nir_address_format_64bit_global,
                 nir_address_format_64bit_global_32bit_offset);
        NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_global, nir_address_format_64bit_global_32bit_offset);
        for (unsigned j = 0; j != 3; ++j) {
            NIR_PASS(_, s, nir_opt_algebraic);
            NIR_PASS(_, s, nir_opt_constant_folding);
            NIR_PASS(_, s, nir_opt_copy_prop);
            NIR_PASS(_, s, nir_opt_dce);
            NIR_PASS(_, s, nir_opt_cse);
        }
    }
    auto *impl = nir_shader_get_entrypoint(s);
    // Any live binding that could have used the null fallback must be non-null at draw time.
    if (!plan.count) {
        nir_foreach_block(block, impl) nir_foreach_instr_safe(i, block) {
            if (i->type != nir_instr_type_intrinsic) continue;
            auto *l = nir_instr_as_intrinsic(i);
            if (!readonlyLoad(l)) continue;
            nir_def *fresh = nullptr, *owner = nullptr;
            uint32_t slot = 0;
            if (!slotFor(l->src[0].ssa, args, slot, owner, &fresh)) continue;
            nir_builder at = nir_builder_at(nir_before_instr(i));
            nir_src_rewrite(&l->src[0], nir_pack_64_2x32(&at, fresh));
        }
    }
    nir_progress(true, impl, nir_metadata_control_flow);
    NIR_PASS(_, s, nir_opt_dce);
    unsigned hits = 0;
    nir_foreach_block(block, impl) nir_foreach_instr_safe(i, block) {
        if (i->type != nir_instr_type_intrinsic) continue;
        auto *l = nir_instr_as_intrinsic(i);
        uint32_t offset;
        if (!fixedOffset(l, suffix + plan.bytes(), offset) || l->def.bit_size != 32 || offset % 4u) continue;
        if (offset < suffix && offset + 4u*l->def.num_components > args.bytes()) continue;
        nir_scalar words[2];
        if (!pair(l->src[0].ssa, words) || !record(words[0], words[1])) continue;
        nir_builder at = nir_builder_at(nir_before_instr(i));
        auto *b = &at;
        const unsigned count = l->def.num_components;
        const unsigned pos = start + offset;
        if ((pos & 15u) + 4u * count <= 16u) {
            nir_def_replace(&l->def, nir_load_push_constant(b, count, 32, nir_imm_int(b, pos), .base = 0, .range = extent));
        } else {
            nir_def *parts[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c != count; ++c)
                parts[c] = nir_load_push_constant(b, 1, 32, nir_imm_int(b, pos + c*4u), .base = 0, .range = extent);
            nir_def_replace(&l->def, nir_vec(b, parts, count));
        }
        ++hits;
    }
    if (!hits) return false;
    nir_progress(true, impl, nir_metadata_control_flow);
    NIR_PASS(_, s, nir_opt_copy_prop);
    NIR_PASS(_, s, nir_opt_dce);
    NIR_PASS(_, s, nir_opt_cse);
    NIR_PASS(_, s, nir_opt_dce);
    nir_foreach_function_impl(fn, s) nir_foreach_block(bb, fn) nir_foreach_instr(i, bb) {
        if (i->type != nir_instr_type_intrinsic) continue;
        auto *l = nir_instr_as_intrinsic(i);
        if (l->intrinsic == nir_intrinsic_load_push_constant && (nir_intrinsic_range(l) != extent ||
            !nir_src_is_const(l->src[0]) || nir_src_as_uint(l->src[0]) < start)) return false;
    }
    return true;
}

// Count issued operations separately from encoded delays. Permit a
// small instruction increase for a more resident fragment variant only
// if preamble work falls and estimated waits per wave do not increase.
static bool withinBudget(const ir3_info &a, const ir3_info &b, bool fragment) {
    if (b.instrs_count <= a.instrs_count) return true;
    if (!fragment || !a.max_waves || b.max_waves <= a.max_waves ||
        b.preamble_instrs_count >= a.preamble_instrs_count ||
        a.nops_count > a.instrs_count || b.nops_count > b.instrs_count)
        return false;
    const uint32_t extra = b.instrs_count - a.instrs_count;
    const uint32_t original = a.instrs_count - a.nops_count;
    const uint32_t candidate = b.instrs_count - b.nops_count;
    const uint64_t oldWait = uint64_t(a.sstall) + a.systall;
    const uint64_t newWait = uint64_t(b.sstall) + b.systall;
    return extra <= a.instrs_count / 64 &&
           extra <= a.preamble_instrs_count - b.preamble_instrs_count &&
           (candidate <= original || candidate - original <= original / 64) &&
           newWait * a.max_waves <= oldWait * b.max_waves;
}

}  // namespace RenderOffsets

struct Compiled {
    tu_shader *stages[MESA_SHADER_STAGES]{};
    bool failed;

    // Consumes the shaders. THREADS are the most that a threadgroup of variable size may have.
    Compiled(tu_compiler &compiler, nir_shader **shaders, const tu_shader_key *keys, unsigned threads, uint32_t constants) {
        tu_pipeline_layout layout{};
        layout.push_constant_size = constants;
        VkPipelineCreationFeedback feedback[MESA_SHADER_STAGES]{};
        compiler.ir3->max_variable_workgroup_size = threads;
        failed = tu_compile_nir(&compiler, shaders, keys, &layout, nullptr, false, stages, nullptr, feedback) != VK_SUCCESS;
    }
    void free(tu_compiler &compiler) const {
        for (auto *s : stages)
            if (s) tu_shader_free(s, compiler.alloc);
    }
    // The accesses to private memory, for want of registers or not, of a compute function that a smaller threadgroup gives more registers.
    unsigned spills() const {
        const auto *variant = stages[MESA_SHADER_COMPUTE]->variant;
        return variant->has_barrier ? variant->info.ldp_count + variant->info.stp_count : 0;
    }
};

}  // namespace

void CodeGenerator::generate(std::vector<nir_shader *> shaders, const shader::CompileKey &key, unsigned maxTotalThreads, shader::CompiledStage &stage, std::vector<uint8_t> &code) {
    auto &compiler = state->compiler;
    nir_shader *nir[MESA_SHADER_STAGES]{};
    tu_shader_key keys[MESA_SHADER_STAGES]{};
    for (auto *s : shaders) {
        const auto which = s->info.stage;
        nir[which] = s;
        auto &k = keys[which];
        if (which == MESA_SHADER_FRAGMENT) {           // as Turnip fills it for dynamic rendering with colour input attachments only
            k.dynamic_renderpass = true;
            k.read_only_input_attachments = uint16_t(~BITFIELD_MASK(TU_DYN_INPUT_ATT_OFFSET + MAX_RTS));
        }
        tu_shader_key_subgroup_size(&k, false, false, nullptr, &compiler);
        const unsigned width = state->info.threadsize_base * (k.real_wavesize == IR3_DOUBLE_ONLY ? 2 : 1);
        s->info.api_subgroup_size = s->info.min_subgroup_size = s->info.max_subgroup_size = width;
        const unsigned small = key.packed ? key.threads[0] * key.threads[1] * key.threads[2] : width;
        if (key.packed && stage.threadExecutionWidth && small < 4) throw Refusal("Threadgroups of less than a quad cannot share a wave");
        if (stage.threadExecutionWidth) splitWaves(s, width, std::min<unsigned>(stage.threadExecutionWidth, small), stage.threadExecutionWidth);
        else stage.threadExecutionWidth = width;
        if (which == MESA_SHADER_COMPUTE) orderThreads(s);
        NIR_PASS(_, s, nir_shader_instructions_pass, useDescriptors, nir_metadata_control_flow, nullptr);
        tu_preprocess_nir(&compiler, s, &k);
        // Metal dispatch, including patched indirect commands, always has
        // a zero base workgroup. Lower the grid IDs before the Vulkan
        // compiler adds support for vkCmdDispatchBase.
        if (which == MESA_SHADER_COMPUTE && key.stage == shader::Stage::Compute &&
            !key.tile && !key.meshed && !s->options->has_cs_global_id) {
            const nir_lower_compute_system_values_options zeroBase{};
            NIR_PASS(_, s, nir_lower_compute_system_values, &zeroBase);
            // A grid position also uses the threadgroup size implicitly.
            // Reuse the asynchronous specialization and existing dispatch guards.
            if (s->info.workgroup_size_variable && !stage.asksSize) {
                nir_foreach_function_impl(impl, s)
                    nir_foreach_block(block, impl)
                        nir_foreach_instr(i, block)
                            if (i->type == nir_instr_type_intrinsic &&
                                nir_instr_as_intrinsic(i)->intrinsic == nir_intrinsic_load_workgroup_size)
                                stage.asksSize = true;
            }
        }
        if (which == MESA_SHADER_FRAGMENT && state->compiler.ir3->gen == 8 &&
            key.stage == shader::Stage::Fragment && !key.tile && !key.meshed &&
            !stage.arguments.imageblock && !stage.arguments.codedTextures && shaders.size() == 1)
            NIR_PASS(_, s, EarlyCoverage::apply);
    }

    // All waves of a threadgroup that has barriers are on the core at once: with 1024 threads each has 12 registers, with 256 the 48 that code
    // can name. What does not fit goes to private memory, which is many times slower. So a function that leaves the limit open and does not
    // fit gets the registers it needs, and its limit is the threads that leaves room for. The driver compiles it again for a program that
    // dispatches more all the same.
    const unsigned most = maxTotalThreads ? std::min(maxTotalThreads, shader::mostThreads) : shader::mostThreads;
    nir_shader *&compute = nir[MESA_SHADER_COMPUTE];
    nir_shader *spare = compute && compute->info.workgroup_size_variable && !maxTotalThreads ? nir_shader_clone(nullptr, compute) : nullptr;
    const uint32_t constants = shader::pushConstantBytesFor(key.amplification);
    // Link an optional companion without changing the original stage.
    nir_shader *indexed = nullptr;
    const bool fragment = key.stage == shader::Stage::Fragment;
    const auto target = fragment ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
    const bool ordinary = fragment ? !stage.arguments.imageblock && !stage.arguments.codedTextures :
                          key.stage == shader::Stage::Vertex && !key.tessellation.vertices;
    if (ordinary && key.amplification <= 1 &&
        !key.tile && !key.meshed && shaders.size() == 1 && nir[target] && stage.arguments.bytes() &&
        !stage.arguments.imageblock && !stage.arguments.codedTextures &&
        !stage.arguments.readsGrid && !stage.arguments.threadgroupBuffers &&
        (!stage.arguments.buffers || stage.arguments.bytes() > sizeof(uint64_t)) &&
        !stage.arguments.tessellated && !stage.arguments.meshes && !stage.arguments.writtenBuffers &&
        !stage.arguments.writtenTextures[0] && !stage.arguments.writtenTextures[1])
        indexed = nir_shader_clone(nullptr, nir[target]);
    Compiled best(compiler, nir, keys, most, constants);
    if (spare && (best.failed || best.spills())) {
        compute = std::exchange(spare, nullptr);
        Compiled roomy(compiler, nir, keys, 256, constants);
        if (!roomy.failed && (best.failed || roomy.spills() < best.spills())) std::swap(best, roomy);
        roomy.free(compiler);
    }
    ralloc_free(spare);

    unsigned written = 0;
    for (auto *s : best.stages) {
        if (!s) continue;
        if (!best.failed) {
            blob bytes;
            blob_init(&bytes);
            tu_shader_write(s, &bytes);
            stage.codeBytes[written++] = bytes.size;
            code.insert(code.end(), bytes.data, bytes.data + bytes.size);
            blob_finish(&bytes);
            if (s->variant->type == MESA_SHADER_COMPUTE) {
                if (!s->variant->local_operands) stage.assumes &= ~uint32_t(shader::LowMemoryOnly);
                stage.maxTotalThreads = s->variant->has_barrier ? std::min<unsigned>(most, s->variant->info.max_waves * s->variant->info.subgroup_size) : most;
            }
        }
    }
    if (indexed && !best.failed && written == 1 && best.stages[target]) {
        auto *before = best.stages[target]->variant;
        // At most one secondary shader per stage. Try the dynamic-index reduction first,
        // then just move its argument record. Never replace the ordinary shader.
        for (const bool offsets : {true, false}) {
            if (!before || before->info.preamble_instrs_count < 8) break;
            if (offsets && !stage.arguments.buffers) continue;
            auto *candidate = nir_shader_clone(nullptr, indexed);
            if (!candidate) break;
            shader::render_offsets::Plan plan{};
            uint32_t extent = 0;
            if ((offsets && !RenderOffsets::specialize(candidate, stage.arguments, plan)) ||
                !RenderOffsets::pushRecord(candidate, stage.arguments, plan, extent)) {
                ralloc_free(candidate);
                continue;
            }
            nir_validate_shader(candidate, "shared render arguments");
            nir_shader *trial[MESA_SHADER_STAGES]{};
            trial[target] = candidate;
            Compiled second(compiler, trial, keys, most, extent);
            if (!second.failed && second.stages[target]) {
                auto *made = second.stages[target];
                auto *after = made->variant;
                if (after && after->info.preamble_instrs_count + 8 <= before->info.preamble_instrs_count &&
                    RenderOffsets::withinBudget(before->info, after->info, fragment) &&
                    after->info.max_reg <= before->info.max_reg && after->info.max_half_reg <= before->info.max_half_reg &&
                    after->info.ldp_count <= before->info.ldp_count && after->info.stp_count <= before->info.stp_count &&
                    (!before->early_preamble || after->early_preamble)) {
                    blob bytes;
                    blob_init(&bytes);
                    tu_shader_write(made, &bytes);
                    if (!bytes.out_of_memory && bytes.size && bytes.size <= UINT32_MAX) {
                        plan.codeBytes = uint32_t(bytes.size);
                        const auto *data = reinterpret_cast<const uint8_t *>(&plan);
                        code.insert(code.end(), data, data + sizeof plan);
                        code.insert(code.end(), bytes.data, bytes.data + bytes.size);
                        // Old drivers stop at codeBytes[0]. New drivers check this marker and the version.
                        stage.assumes |= shader::render_offsets::extension;
                    }
                    blob_finish(&bytes);
                }
            }
            second.free(compiler);
            if (stage.assumes & shader::render_offsets::extension) break;
        }
    }
    ralloc_free(indexed);
    best.free(compiler);
    if (best.failed) throw Refusal("The GPU's compiler does not take this function");
}

}  // namespace compiler
