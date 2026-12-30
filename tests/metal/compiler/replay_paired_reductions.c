/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: BSD-2-Clause-Patent
 * Synthetic weighted sparse reductions. No device IO or application inputs.
 */
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "nir_constant_expressions.h"
#include "freedreno/ir3/ir3_nir.h"
#include <assert.h>
#include <stdio.h>
#include "freedreno/ir3/ir3_nir_opt_control_flow.h"

enum mode {
    OK,
    NESTED,
    TEX,
    REVERSED,
    SLOW,
    VOLATILE,
    MUTABLE,
    ORDERED,
    COHERENT,
    ATOMIC,
    NOREAD,
    KEEP_HELPERS,
    EXCLUDE_HELPERS,
    DENY,
    STRICT,
    NONZERO,
    NONIDENTITY,
    EXTRA,
    WRONG,
    SIDE_EFFECT,
    HELPER,
    BREAK,
    CARRY,
    VARYING_LIMIT,
    NO_HOT_BODY,
    NEGZERO,
    NAN_MISS,
    PLUS_INF,
    STRICT_MUL,
    PRECISE_MUL,
    STRICT_NAN,
    PRECISE_SUM,
    SS_MUTABLE,
    SS_ORDERED,
    SS_VOLATILE,
    SS_COHERENT,
    SS_INDEX,
    SS_DIVERGENT,
    SS_MISALIGNED,
    SS_ATOMIC,
    SS_SCALAR,
    SS_HANDLE,
    SECOND_USE,
    SECOND_MISS,
    TX_IMPLICIT,
    TX_INDEX,
    TX_SAMPINDEX,
    TX_NONUNIFORM,
    TX_NONUNIFORM_S,
    TX_DIVERGENT,
    TX_MUTABLE,
    TX_UNSUPPORTED,
    TX_OFFSET,
    TX_SPARSE,
    COUNT
};
static const nir_shader_compiler_options options = {0};
static unsigned passed, declined, loads, comparisons;

// Model a read-only sequence with per-element visibility and two independent outputs.
static uint32_t read_word(unsigned j, unsigned seed) {
    if (!seed)
        return 0;
    if (seed == 1)
        return 0xffffffffu;
    uint32_t mix = (j * 1103515245u + seed * 22009u + 1u);
    return (mix ^ (mix >> 12)) & ((seed & 1) ? 1023u : 31u);
}

static bool selected(unsigned j, unsigned seed) {
    uint32_t v = read_word(j, seed);
    return v && ((((v ^ (j * 59u)) & 63u) < 3u) || v == UINT32_MAX);
}

/* Every selected read is checked against the original scalar condition, in
 * order. Test both zero signs, subnormals, infinities, NaNs (including a
 * signaling payload) and finite cancellation in FP32. */
static uint32_t guarded(unsigned *next, unsigned j, unsigned count, unsigned seed) {
    static const uint32_t special[] = {0,           0x80000000u, 1,           0x80000001u,
                                       0x00800000u, 0x80800000u, 0x7f800000u, 0xff800000u,
                                       0x7fc0789au, 0xffc04567u, 0x7fa00013u, 0x7f7fffffu,
                                       0xff7fffffu, 0x3f000000u, 0xbf000000u, 0x40700000u};
    static const uint32_t finite[] = {0x4d000000u, 0x3f800000u, 0xcd000000u, 0x3f800000u,
                                      0x3e800000u, 0xc0400000u, 0x80000000u, 0,
                                      1,           0x80000001u, 0x40800000u};
    assert(j < count);
    while (*next < count && !selected(*next, seed))
        ++*next;
    assert(j == *next);
    ++*next;
    ++loads;
    if (seed == 1 || seed % 3 == 0)
        return special[(j + seed - 1) % ARRAY_SIZE(special)];
    return finite[(j + seed) % ARRAY_SIZE(finite)];
}

static nir_def *read_tex(nir_builder *b, enum mode mode, nir_def *i, nir_def *uniform, nir_def *vary) {
    bool explicit = mode != TX_IMPLICIT;
    bool offset = mode == TX_OFFSET;
    nir_def *tid = nir_iadd_imm(b, mode == TX_INDEX ? i : mode == TX_DIVERGENT ? vary : uniform, 1);
    nir_def *sid = nir_iadd_imm(b, mode == TX_SAMPINDEX ? i : uniform, 2);
    if (mode == TX_UNSUPPORTED)
        tid = nir_udiv_imm(b, tid, 3);
    nir_def *tex = nir_bindless_resource_ir3(b, 32, tid, .desc_set = 1,
                                             .access = mode == TX_MUTABLE ? ACCESS_VOLATILE : 0);
    nir_def *sam = nir_bindless_resource_ir3(b, 32, sid, .desc_set = 1);
    nir_def *coord = nir_u2f32(b, i);
    nir_tex_instr *t = nir_tex_instr_create(b->shader, 3 + explicit + offset);
    t->op = explicit ? nir_texop_txl : nir_texop_tex;
    t->sampler_dim = GLSL_SAMPLER_DIM_2D;
    t->coord_components = 2;
    t->dest_type = nir_type_float32;
    t->texture_non_uniform = mode == TX_NONUNIFORM;
    t->sampler_non_uniform = mode == TX_NONUNIFORM_S;
    t->is_sparse = mode == TX_SPARSE;
    t->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex);
    t->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sam);
    t->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(b, coord, coord));
    if (explicit)
        t->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
    if (offset)
        t->src[4] = nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(b, 1, 0));
    nir_def_init(&t->instr, &t->def, 4 + t->is_sparse, 32);
    nir_builder_instr_insert(b, &t->instr);
    return nir_channel(b, &t->def, 0);
}

static nir_shader *make(enum mode mode, unsigned count, int refuse, bool enabled) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "test_group_scan");
    b.shader->info.num_ssbos = 2;
    nir_def *base = nir_imm_int64(&b, 0);
    nir_def *zero = nir_imm_int(&b, 0);
    nir_def *start = mode == NONZERO ? nir_imm_int(&b, 1) : zero;
    nir_def *bound = mode == VARYING_LIMIT ? nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0))
                                           : nir_imm_int(&b, (int)count);
    nir_def *cond = nir_imm_bool(&b, enabled);
    nir_def *xout[4] = {0};
    enum mode primary = mode;
    for (unsigned lane = 0; lane < 2; lane++) {
        if (lane && refuse == 1)
            cond = nir_imm_bool(&b, !enabled);
        if (lane && refuse == 2)
            bound = nir_imm_int(&b, count + 1);
        if (lane && refuse == 3)
            nir_store_ssbo(&b, xout[0], zero, zero, .align_mul = 4);
        nir_if *guard = nir_push_if(&b, cond);
        mode = lane ? primary : TEX;
        nir_def *idx = nir_decl_reg(&b, 1, 32, 0);
        nir_def *ra = nir_decl_reg(&b, 1, 32, 0);
        nir_def *rb = nir_decl_reg(&b, 1, 32, 0);
        nir_store_reg(&b, start, idx);
        nir_store_reg(&b, zero, ra);
        nir_store_reg(&b, zero, rb);
        nir_def *miss = mode == NONIDENTITY ? nir_imm_float(&b, 0.5f) : zero;
        nir_def *one = nir_imm_int(&b, 1);
        nir_def *vary = (mode == SS_DIVERGENT || mode == TX_DIVERGENT)
                            ? nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0))
                            : NULL;
        if (mode == NEGZERO)
            miss = nir_imm_int(&b, (int)0x80000000u);
        if (mode == NAN_MISS)
            miss = nir_imm_int(&b, 0x7fc0abcd);
        if (mode == PLUS_INF)
            miss = nir_imm_int(&b, 0x7f800000);
        nir_loop *loop = nir_push_loop(&b);
        if (mode == DENY)
            loop->control = nir_loop_control_dont_unroll;
        nir_def *i = nir_load_reg(&b, idx);
        nir_def *a = nir_load_reg(&b, ra);
        nir_def *c = nir_load_reg(&b, rb);
        unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
        if (mode == MUTABLE)
            access &= ~ACCESS_NON_WRITEABLE;
        if (mode == ORDERED)
            access &= ~ACCESS_CAN_REORDER;
        if (mode == VOLATILE)
            access |= ACCESS_VOLATILE;
        if (mode == COHERENT)
            access |= ACCESS_COHERENT;
        if (mode == ATOMIC)
            access |= ACCESS_ATOMIC;
        if (mode == NOREAD)
            access |= ACCESS_NON_READABLE;
        if (mode == TEX || mode == REVERSED)
            access |= ACCESS_CAN_SPECULATE;
        if (mode == KEEP_HELPERS)
            access |= ACCESS_INCLUDE_HELPERS;
        if (mode == EXCLUDE_HELPERS)
            access |= ACCESS_SKIP_HELPERS;
        nir_def *v = nir_load_global_offset(&b, 1, 32, base, nir_ishl_imm(&b, i, 2), .base = 0,
                                            .access = access, .align_mul = 4, .range = 4096);
        nir_def *q = nir_iand_imm(&b, nir_ixor(&b, v, nir_imul_imm(&b, i, 59)), 63);
        nir_def *r = nir_ior(&b, nir_ult_imm(&b, q, 3), nir_ieq_imm(&b, v, -1));
        nir_def *pred = nir_iand(&b, r, nir_ine_imm(&b, v, 0));
        if (lane && refuse == 4)
            pred = nir_iand(&b, pred, nir_flt(&b, xout[0], zero));
        if (mode == CARRY)
            pred = nir_iand(&b, pred, nir_feq(&b, a, zero));
        nir_if *hit = nir_push_if(&b, pred);
        nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, v, 511));
        if (mode == NESTED) {
            nir_if *part = nir_push_if(&b, nir_ult_imm(&b, q, 2));
            nir_def *yes = nir_fadd_imm(&b, x, 4.5);
            nir_push_else(&b, part);
            nir_def *no = nir_fneg(&b, x);
            nir_pop_if(&b, part);
            x = nir_if_phi(&b, yes, no);
        }
        if (mode == SIDE_EFFECT)
            nir_store_ssbo(&b, v, zero, zero, .align_mul = 4);
        if (mode == HELPER)
            x = nir_bcsel(&b, nir_load_helper_invocation(&b, 1), x, zero);
        if (mode == BREAK)
            nir_break_if(&b, nir_ieq_imm(&b, v, 1));
        for (unsigned j = 0; j < (mode == NO_HOT_BODY ? 2u : 36u); j++)
            x = nir_fadd_imm(&b, nir_fmul_imm(&b, x, 0.9875), -0.125);
        nir_def *y;
        if (mode == TEX || mode >= TX_IMPLICIT) {
            y = read_tex(&b, mode, i, one, vary);
        } else {
            unsigned flags = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
            if (mode == SS_MUTABLE)
                flags &= ~ACCESS_NON_WRITEABLE;
            if (mode == SS_ORDERED)
                flags &= ~ACCESS_CAN_REORDER;
            if (mode == SS_VOLATILE)
                flags |= ACCESS_VOLATILE;
            if (mode == SS_COHERENT)
                flags |= ACCESS_COHERENT;
            if (mode == SS_ATOMIC)
                flags |= ACCESS_ATOMIC;
            if (mode == SS_INDEX)
                flags |= ACCESS_NON_UNIFORM;
            nir_def *id = mode == SS_DIVERGENT ? vary : mode == SS_HANDLE ? i : one;
            nir_def *v4 = nir_load_ssbo(&b, mode == SS_SCALAR ? 1 : 4, 32, id, nir_ishl_imm(&b, i, 4),
                                        .access = flags, .align_mul = mode == SS_MISALIGNED ? 2 : 16);
            y = nir_channel(&b, v4, 0);
        }
        nir_pop_if(&b, hit);
        nir_def *u = nir_if_phi(&b, x, miss);
        nir_def *w = nir_if_phi(&b, y, mode == SECOND_MISS ? one : zero);
        b.fp_math_ctrl = mode == STRICT_MUL    ? nir_fp_preserve_signed_zero
                         : mode == PRECISE_MUL ? nir_fp_exact
                                               : nir_fp_fast_math;
        nir_def *product = mode == REVERSED ? nir_fmul(&b, w, u) : nir_fmul(&b, u, w);
        b.fp_math_ctrl = mode == STRICT        ? nir_fp_preserve_signed_zero
                         : mode == STRICT_NAN  ? nir_fp_preserve_nan
                         : mode == PRECISE_SUM ? nir_fp_exact
                                               : nir_fp_fast_math;
        nir_def *aa = nir_fadd(&b, a, product);
        nir_def *cc = nir_fadd(&b, mode == SECOND_USE ? product : w, c);
        b.fp_math_ctrl = nir_fp_fast_math;
        nir_def *next = nir_iadd_imm(&b, i, mode == WRONG ? 2 : 1);
        nir_store_reg(&b, aa, ra);
        nir_store_reg(&b, cc, rb);
        nir_store_reg(&b, next, idx);
        nir_break_if(&b, nir_ieq(&b, next, bound));
        nir_pop_loop(&b, loop);
        if (mode == EXTRA)
            nir_store_ssbo(&b, next, zero, nir_imm_int(&b, 16), .align_mul = 4);
        nir_def *sum_a = nir_load_reg(&b, ra);
        nir_def *sum_b = nir_load_reg(&b, rb);
        nir_pop_if(&b, guard);
        xout[2 * lane] = nir_if_phi(&b, sum_a, zero);
        xout[2 * lane + 1] = nir_if_phi(&b, sum_b, zero);
    }
    for (unsigned i = 0; i < 4; i++)
        nir_store_ssbo(&b, xout[i], zero, nir_imm_int(&b, 4 * i), .align_mul = 4);
    nir_lower_reg_intrinsics_to_ssa_impl(b.impl);
    nir_opt_copy_prop(b.shader);
    nir_opt_dce(b.shader);
    nir_validate_shader(b.shader, "synthetic scan");
    nir_validate_ssa_dominance(b.shader, "synthetic scan");
    return b.shader;
}

static void interpret(nir_shader *s, unsigned count, unsigned seed, uint32_t out[4], bool enabled) {
    nir_function_impl *fn = nir_shader_get_entrypoint(s);
    nir_index_ssa_defs(fn);
    nir_const_value *value = calloc(fn->ssa_alloc, sizeof(*value));
    assert(value);
    unsigned written = 0, visits = 0, next = 0, other = 0;
    nir_block *pred = NULL;
    for (nir_block *bb = nir_start_block(fn); bb != fn->end_block;) {
        assert(++visits < 30000);
        nir_const_value incoming[64];
        unsigned dest[64], n = 0;
        nir_foreach_phi(phi, bb) {
            assert(n < 64 && pred);
            nir_def *v = nir_phi_get_src_from_block(phi, pred)->src.ssa;
            incoming[n] = value[v->index];
            dest[n++] = phi->def.index;
        }
        for (unsigned k = 0; k < n; k++)
            value[dest[k]] = incoming[k];
        nir_foreach_instr(ins, bb) {
            nir_def *v = nir_instr_def(ins);
            if (v)
                assert(v->num_components == 1 || ins->type == nir_instr_type_tex ||
                       ins->type == nir_instr_type_intrinsic ||
                       (ins->type == nir_instr_type_alu && nir_instr_as_alu(ins)->op == nir_op_vec2));
            if (ins->type == nir_instr_type_phi || ins->type == nir_instr_type_jump)
                continue;
            if (ins->type == nir_instr_type_load_const) {
                value[v->index] = nir_instr_as_load_const(ins)->value[0];
            } else if (ins->type == nir_instr_type_alu) {
                nir_alu_instr *a = nir_instr_as_alu(ins);
                const nir_op_info *o = &nir_op_infos[a->op];
                unsigned bits = nir_alu_type_get_type_size(o->output_type) ? 0 : v->bit_size;
                nir_const_value *src[NIR_ALU_MAX_INPUTS] = {0};
                for (unsigned i = 0; i < o->num_inputs; i++) {
                    nir_def *d = a->src[i].src.ssa;
                    assert(!a->src[i].swizzle[0]);
                    src[i] = &value[d->index];
                    if (!bits && !nir_alu_type_get_type_size(o->input_types[i]))
                        bits = d->bit_size;
                }
                if (a->op == nir_op_vec2) {
                    assert(src[0]->u32 == src[1]->u32);
                    value[v->index] = src[0][0];
                    continue;
                }
                nir_const_value output[NIR_MAX_VEC_COMPONENTS] = {0};
                nir_eval_const_opcode(a->op, output, NULL, 1, bits, src,
                                      s->info.float_controls_execution_mode);
                value[v->index] = output[0];
            } else if (ins->type == nir_instr_type_tex) {
                nir_tex_instr *t = nir_instr_as_tex(ins);
                assert(t->op == nir_texop_txl && t->num_srcs == 4);
                assert(value[t->src[0].src.ssa->index].u32 == 2);
                assert(value[t->src[1].src.ssa->index].u32 == 3);
                assert(value[t->src[3].src.ssa->index].u32 == 0);
                double pos = nir_const_value_as_float(value[t->src[2].src.ssa->index], 32);
                assert(pos >= 0 && pos < count && (unsigned)pos == pos);
                value[v->index].u32 = guarded(&next, (unsigned)pos, count, seed);
            } else if (ins->type == nir_instr_type_intrinsic) {
                nir_intrinsic_instr *l = nir_instr_as_intrinsic(ins);
                if (l->intrinsic == nir_intrinsic_load_global_offset) {
                    uint32_t off = value[l->src[1].ssa->index].u32;
                    assert(!nir_intrinsic_base(l) && !nir_intrinsic_offset_shift(l));
                    assert(off % 4 == 0 && off / 4 < count);
                    value[v->index].u32 = read_word(off / 4, seed);
                    ++loads;
                } else if (l->intrinsic == nir_intrinsic_bindless_resource_ir3) {
                    assert(nir_intrinsic_desc_set(l) == 1 && !nir_intrinsic_access(l));
                    value[v->index] = value[l->src[0].ssa->index];
                } else if (l->intrinsic == nir_intrinsic_load_ssbo) {
                    assert(value[l->src[0].ssa->index].u32 == 1 && v->num_components == 4);
                    assert(nir_intrinsic_align(l) == 16);
                    assert(nir_intrinsic_access(l) == (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
                    uint32_t off = value[l->src[1].ssa->index].u32;
                    assert(off % 16 == 0 && (uint64_t)off + 16 <= 16u * count);
                    value[v->index].u32 = guarded(&other, off / 16, count, seed);
                } else {
                    assert(l->intrinsic == nir_intrinsic_store_ssbo);
                    uint32_t offset = value[l->src[2].ssa->index].u32;
                    assert(offset < 16 && !(offset % 4));
                    out[offset / 4] = value[l->src[0].ssa->index].u32;
                    written++;
                }
            } else {
                assert(false);
            }
        }
        nir_if *cond = nir_block_get_following_if(bb);
        pred = bb;
        if (cond)
            bb = value[cond->condition.ssa->index].b ? nir_if_first_then_block(cond)
                                                     : nir_if_first_else_block(cond);
        else
            bb = bb->successors[0];
        assert(bb);
    }
    if (enabled) {
        while (next < count)
            assert(!selected(next++, seed));
        while (other < count)
            assert(!selected(other++, seed));
    } else {
        assert(!next && !other);
    }
    assert(written == 4);
    free(value);
}

int main(void) {
    for (unsigned refuse = 1; refuse <= 4; refuse++) {
        nir_shader *s = make(OK, 11, refuse, true);
        assert(!ir3_opt_pair_scans(s));
        declined++;
        ralloc_free(s);
    }
    for (enum mode m = VOLATILE; m < COUNT; m++) {
        nir_shader *s = make(m, 11, 0, true);
        bool ok = ir3_opt_pair_scans(s);
        if (ok)
            fprintf(stderr, "case %d unexpectedly fused\n", m);
        assert(!ok);
        declined++;
        ralloc_free(s);
    }
    unsigned sizes[] = {1,  2,  3,  4,  5,  7,  8,  9,  10,  11,  13,  15,  16,  17,
                        24, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 255, 256, 257};
    for (unsigned n = 0; n < ARRAY_SIZE(sizes); n++) {
        for (int enabled = 0; enabled <= 1; enabled++) {
            for (enum mode m = OK; m <= REVERSED; m++) {
                if (m == TEX)
                    continue;
                nir_shader *s = make(m, sizes[n], 0, enabled);
                nir_shader *p = nir_shader_clone(NULL, s);
                assert(ir3_opt_pair_scans(p));
                nir_validate_shader(p, "merged");
                nir_validate_ssa_dominance(p, "merged");
                nir_opt_dce(p);
                nir_opt_cse(p);
                nir_validate_shader(p, "CSE");
                nir_validate_ssa_dominance(p, "CSE");
                assert(!ir3_opt_pair_scans(p));
                for (unsigned seed = 0; seed < 24; seed++) {
                    uint32_t a[4], b[4];
                    interpret(s, sizes[n], seed, a, enabled);
                    interpret(p, sizes[n], seed, b, enabled);
                    for (unsigned j = 0; j < 4; j++) {
                        assert(a[j] == b[j]);
                        comparisons++;
                    }
                }
                passed++;
                ralloc_free(s);
                ralloc_free(p);
            }
        }
    }
    printf("%u positive, %u negative, %u bitwise compares, %u bounded reads\n", passed, declined,
           comparisons, loads);
    return 0;
}
