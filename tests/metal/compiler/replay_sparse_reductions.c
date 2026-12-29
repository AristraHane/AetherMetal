/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: BSD-2-Clause-Patent
 * Scalar synthetic sparse reductions. No device IO or application inputs.
 */
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "nir_constant_expressions.h"
#include <assert.h>
#include <stdio.h>
#include "freedreno/ir3/ir3_nir_opt_control_flow.h"

enum mode {
    OK,
    NESTED,
    SPLIT,
    SPLIT_REVERSED,
    EITHER,
    IDENTICAL,
    ONE_READ,
    VOLATILE,
    MUTABLE,
    ORDERED,
    COHERENT,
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
    COUNT
};
static const nir_shader_compiler_options options = {0};
static unsigned passed, declined, loads, comparisons;

// Model a read-only sequence with per-element visibility and two independent outputs.
static uint32_t read_word(unsigned j, unsigned seed) {
    static const uint32_t special[] = {
        0, 0x80000000u, 1, 0x80000001u, 0x7fc00000u, 0xffc0a5a5u,
        0x7f800000u, 0xff800000u, 0x7f7fffffu, 0xff7fffffu, 0x40000000u, 0xbf800000u
    };
    if (seed == 2)
        return special[j % ARRAY_SIZE(special)];
    if (!seed)
        return 0;
    if (seed == 1)
        return 0xffffffffu;
    uint32_t mix = (j * 1103515245u + seed * 22009u + 1u);
    if (seed < 19)
        return (mix ^ (mix >> 12)) & ((seed & 1) ? 1023u : 31u);
    if (seed == 19)
        return 0x3f800000u;
    if (seed == 20)
        return 0x3f000000u;
    if (seed & 1)
        return mix ^ (mix >> 12);
    return ((mix >> 20) & 1u) ? 0x3f000000u + (mix & 0xffffffu) : 0x3f000000u;
}

static nir_shader *make(enum mode mode, unsigned count) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "test_group_scan");
    b.shader->info.num_ssbos = 1;
    nir_def *base = nir_imm_int64(&b, 0);
    nir_def *zero = nir_imm_int(&b, 0);
    nir_def *start = mode == NONZERO ? nir_imm_int(&b, 1) : zero;
    nir_def *bound = mode == VARYING_LIMIT ? nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0))
                                           : nir_imm_int(&b, (int)count);
    nir_def *idx = nir_decl_reg(&b, 1, 32, 0);
    nir_def *ra = nir_decl_reg(&b, 1, 32, 0);
    nir_def *rb = nir_decl_reg(&b, 1, 32, 0);
    nir_store_reg(&b, start, idx);
    nir_store_reg(&b, zero, ra);
    nir_store_reg(&b, zero, rb);
    nir_def *miss = mode == NONIDENTITY ? nir_imm_float(&b, 0.5f) : zero;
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
    nir_def *v = nir_load_global_offset(&b, 1, 32, base, nir_ishl_imm(&b, i, 2), .base = 0, .access = access,
                                        .align_mul = 4, .range = 4096);
    nir_def *q = nir_iand_imm(&b, nir_ixor(&b, v, nir_imul_imm(&b, i, 59)), 63);
    nir_def *r = nir_ior(&b, nir_ult_imm(&b, q, 3), nir_ieq_imm(&b, v, -1));
    nir_def *pred = nir_iand(&b, r, nir_ine_imm(&b, v, 0));
    if (mode >= SPLIT && mode <= ONE_READ) {
        nir_def *cheap = nir_flt(&b, nir_imm_float(&b, 0.25f), nir_fmul(&b, v, v));
        nir_def *y = nir_fabs(&b, v);
        for (unsigned j = 0; j < 6; j++)
            y = nir_fadd_imm(&b, nir_fmul_imm(&b, y, 0.875), 0.0625);
        nir_def *other = nir_fge(&b, nir_imm_float(&b, 0.79f), y);
        if (mode == SPLIT_REVERSED)
            pred = nir_iand(&b, other, cheap);
        else if (mode == EITHER)
            pred = nir_ior(&b, cheap, other);
        else if (mode == IDENTICAL)
            pred = nir_iand(&b, other, other);
        else if (mode == ONE_READ)
            pred = nir_iand(&b, other, nir_flt(&b, nir_u2f32(&b, i), nir_imm_float(&b, 8)));
        else
            pred = nir_iand(&b, cheap, other);
    }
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
    nir_def *y = nir_fsub(&b, nir_u2f32(&b, i), x);
    nir_pop_if(&b, hit);
    nir_def *u = nir_if_phi(&b, x, miss);
    nir_def *w = nir_if_phi(&b, y, zero);
    b.fp_math_ctrl = mode == STRICT ? nir_fp_preserve_signed_zero : nir_fp_fast_math;
    nir_def *aa = nir_fadd(&b, a, u);
    nir_def *cc = nir_fadd(&b, w, c);
    b.fp_math_ctrl = nir_fp_fast_math;
    nir_def *next = nir_iadd_imm(&b, i, mode == WRONG ? 2 : 1);
    nir_store_reg(&b, aa, ra);
    nir_store_reg(&b, cc, rb);
    nir_store_reg(&b, next, idx);
    nir_break_if(&b, nir_ieq(&b, next, bound));
    nir_pop_loop(&b, loop);
    nir_store_ssbo(&b, nir_load_reg(&b, ra), zero, zero, .align_mul = 4);
    nir_store_ssbo(&b, nir_load_reg(&b, rb), zero, nir_imm_int(&b, 4), .align_mul = 4);
    if (mode == EXTRA)
        nir_store_ssbo(&b, next, zero, nir_imm_int(&b, 8), .align_mul = 4);
    nir_lower_reg_intrinsics_to_ssa_impl(b.impl);
    nir_opt_copy_prop(b.shader);
    nir_opt_dce(b.shader);
    nir_validate_shader(b.shader, "synthetic scan");
    nir_validate_ssa_dominance(b.shader, "synthetic scan");
    return b.shader;
}

static void interpret(nir_shader *s, unsigned count, unsigned seed, uint32_t out[2]) {
    nir_function_impl *fn = nir_shader_get_entrypoint(s);
    nir_index_ssa_defs(fn);
    nir_const_value *value = calloc(fn->ssa_alloc, sizeof(*value));
    assert(value);
    unsigned written = 0, visits = 0;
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
                assert(v->num_components == 1);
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
                    assert(d->num_components == 1 && !a->src[i].swizzle[0]);
                    src[i] = &value[d->index];
                    if (!bits && !nir_alu_type_get_type_size(o->input_types[i]))
                        bits = d->bit_size;
                }
                nir_const_value output[NIR_MAX_VEC_COMPONENTS] = {0};
                nir_eval_const_opcode(a->op, output, NULL, 1, bits, src, s->info.float_controls_execution_mode);
                value[v->index] = output[0];
            } else if (ins->type == nir_instr_type_intrinsic) {
                nir_intrinsic_instr *l = nir_instr_as_intrinsic(ins);
                if (l->intrinsic == nir_intrinsic_load_global_offset) {
                    uint32_t off = value[l->src[1].ssa->index].u32;
                    assert(!nir_intrinsic_base(l) && !nir_intrinsic_offset_shift(l));
                    assert(off % 4 == 0 && off / 4 < count);
                    value[v->index].u32 = read_word(off / 4, seed);
                    ++loads;
                } else {
                    assert(l->intrinsic == nir_intrinsic_store_ssbo);
                    uint32_t offset = value[l->src[2].ssa->index].u32;
                    assert(offset < 8 && !(offset % 4));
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
            bb = value[cond->condition.ssa->index].b ? nir_if_first_then_block(cond) : nir_if_first_else_block(cond);
        else
            bb = bb->successors[0];
        assert(bb);
    }
    assert(written == 2);
    free(value);
}

static bool can_split(nir_shader *s) {
    nir_function_impl *fn = nir_shader_get_entrypoint(s);
    nir_metadata_require(fn, nir_metadata_block_index | nir_metadata_dominance | nir_metadata_divergence);
    nir_foreach_block(bb, fn) {
        nir_loop *loop = nir_block_get_following_loop(bb);
        struct ir3_scan plan = {0};
        if (!loop || !ir3_scan_plan(&plan, loop))
            continue;
        ir3_scan_split(&plan);
        assert(!!plan.necessary == !!plan.remaining);
        return plan.necessary != NULL;
    }
    return false;
}

int main(void) {
    for (unsigned f = 2; f <= 8; f *= 2) {
        for (enum mode mode = OK; mode < COUNT; mode++) {
            nir_shader *s = make(mode, 11);
            assert(can_split(s) == (mode == SPLIT || mode == SPLIT_REVERSED));
            bool yes = ir3_opt_scan(s, f);
            if (yes != (mode <= ONE_READ))
                fprintf(stderr, "case %d expected %d got %d\n", mode, mode <= ONE_READ, yes);
            assert(yes == (mode <= ONE_READ));
            nir_validate_shader(s, "result");
            nir_validate_ssa_dominance(s, "result");
            assert(!ir3_opt_scan(s, f));
            if (!yes)
                declined++;
            ralloc_free(s);
        }
        unsigned counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 17, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 127, 128, 129, 255, 256, 257};
        for (unsigned i = 0; i < ARRAY_SIZE(counts); i++) {
            unsigned n = counts[i];
            for (enum mode mode = OK; mode <= ONE_READ; mode++) {
                nir_shader *base = make(mode, n);
                nir_shader *s = nir_shader_clone(NULL, base);
                assert(can_split(s) == (mode == SPLIT || mode == SPLIT_REVERSED));
                assert(ir3_opt_scan(s, f));
                nir_validate_shader(s, "grouped");
                nir_validate_ssa_dominance(s, "grouped");
                nir_opt_dce(s);
                nir_opt_cse(s);
                nir_validate_shader(s, "cleaned");
                nir_validate_ssa_dominance(s, "cleaned");
                for (unsigned seed = 0; seed < 29; seed++) {
                    uint32_t a[2], b[2];
                    interpret(base, n, seed, a);
                    interpret(s, n, seed, b);
                    assert(a[0] == b[0] && a[1] == b[1]);
                    comparisons += 2;
                }
                ++passed;
                ralloc_free(s);
                ralloc_free(base);
            }
        }
    }
    printf("%u positive, %u negative, %u bitwise compares, %u bounded reads\n", passed, declined, comparisons, loads);
    return 0;
}
