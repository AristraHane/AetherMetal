/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: BSD-2-Clause-Patent
 * Exercise the actual Gen8 NIR matchers on synthetic loops.
 */
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "freedreno/ir3/ir3_nir_opt_control_flow.h"
#include <assert.h>
#include <stdio.h>

static const nir_shader_compiler_options options = {0};
static unsigned passed, refused, compared;

enum counter_mode { UNIT, SWAP, NONZERO, WRONG_BIT, UNGUARDED, STRIDE, LOCAL_LIMIT, WRONG_EDGE, END_COUNTER };

static void check_counter(enum counter_mode mode, bool sign, uint32_t n) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "bounded step");
    nir_def *limit = nir_imm_int(&b, (int32_t)n);
    nir_def *reg = nir_decl_reg(&b, 1, 32, 0);
    nir_store_reg(&b, nir_imm_int(&b, mode == NONZERO), reg);
    nir_loop *loop = nir_push_loop(&b);
    nir_def *x = nir_load_reg(&b, reg);
    nir_def *word = nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
    nir_def *hit = nir_ult(&b, x, word);
    nir_def *step = mode == STRIDE ? nir_imm_int(&b, 2) : nir_b2i32(&b, hit);
    nir_def *next = nir_iadd(&b, x, step);
    nir_store_reg(&b, mode == WRONG_EDGE ? nir_iadd_imm(&b, x, 1) : next, reg);
    if (mode == LOCAL_LIMIT) limit = word;
    nir_def *below = sign ? nir_ilt(&b, next, limit) : nir_ult(&b, next, limit);
    nir_def *miss = nir_inot(&b, mode == WRONG_BIT ? nir_ieq(&b, word, x) : hit);
    nir_def *gate = mode == SWAP ? nir_ior(&b, below, miss) : nir_ior(&b, miss, below);
    nir_if *exit = nir_push_if(&b, mode == UNGUARDED ? gate : nir_inot(&b, gate));
    nir_jump(&b, nir_jump_break);
    nir_pop_if(&b, exit);
    nir_pop_loop(&b, loop);
    nir_lower_reg_intrinsics_to_ssa_impl(b.impl);
    nir_opt_copy_prop(b.shader);
    nir_validate_shader(b.shader, "before step");
    bool changed = nir_shader_instructions_pass(b.shader, ir3_fold_bounded_step, nir_metadata_control_flow, NULL);
    assert(changed == (mode <= SWAP));
    nir_validate_shader(b.shader, "after step");
    nir_validate_ssa_dominance(b.shader, "step dominance");
    if (changed) {
        ++passed;
        nir_alu_instr *inv = nir_def_as_alu(exit->condition.ssa);
        assert(inv->op == nir_op_inot);
        nir_alu_instr *ne = nir_def_as_alu(inv->src[0].src.ssa);
        assert(ne->op == nir_op_ine && ne->src[0].src.ssa == next);
        nir_alu_instr *cap = nir_def_as_alu(ne->src[1].src.ssa);
        assert(cap->op == (sign ? nir_op_imax : nir_op_umax));
        assert(cap->src[0].src.ssa == limit && nir_src_as_uint(cap->src[1].src) == 1);
        uint32_t bound = (sign ? (int32_t)n < 1 : !n) ? 1 : n;
        uint32_t values[] = {0, bound / 2, bound - 1};
        for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
            for (unsigned flag = 0; flag < 2; ++flag) {
                uint32_t y = values[i] + flag;
                bool before = !flag || (sign ? (int32_t)y < (int32_t)n : y < n);
                assert(before == (y != bound));
                ++compared;
            }
        }
    } else {
        ++refused;
    }
    ralloc_free(b.shader);
}

enum branch_mode { OK, NO_FETCH, TWO_FETCHES, SHARED, INVERT_TWICE, SHALLOW, NO_BREAK, END_BRANCH };

static bool evaluate(nir_def *v, nir_def **vars, unsigned mask) {
    for (unsigned i = 0; i < 4; ++i)
        if (v == vars[i]) return mask & (1u << i);
    nir_alu_instr *op = nir_def_as_alu(v);
    bool a = evaluate(op->src[0].src.ssa, vars, mask);
    if (op->op == nir_op_inot) return !a;
    bool b = evaluate(op->src[1].src.ssa, vars, mask);
    assert(op->op == nir_op_ior || op->op == nir_op_iand);
    return op->op == nir_op_ior ? a || b : a && b;
}

static void check_branch(enum branch_mode mode, nir_op op) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "loop exit tree");
    nir_loop *loop = nir_push_loop(&b);
    nir_def *p = nir_f2u32(&b, nir_channels(&b, nir_load_frag_coord(&b), 3));
    nir_def *v = mode == NO_FETCH ? nir_channel(&b, p, 0) :
                 nir_channel(&b, nir_txf(&b, p, .dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_uint32), 0);
    if (mode == TWO_FETCHES)
        v = nir_iadd(&b, v, nir_channel(&b, nir_txf(&b, p, .dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_uint32), 1));
    nir_def *vars[4] = {nir_ieq_imm(&b, v, 9), nir_ult_imm(&b, v, 13),
                        nir_ine_imm(&b, v, 4), nir_ult_imm(&b, v, 19)};
    nir_def *neg = nir_inot(&b, vars[1]);
    nir_def *other = mode == INVERT_TWICE ? nir_inot(&b, vars[3]) : vars[3];
    nir_def *left = nir_build_alu2(&b, op, vars[0], mode == SHALLOW ? other : neg);
    nir_def *pair = nir_build_alu2(&b, op, left, vars[2]);
    nir_def *tree = nir_build_alu2(&b, op, pair, mode == SHALLOW ? neg : other);
    if (mode == SHARED) nir_inot(&b, tree);
    nir_if *gate = nir_push_if(&b, tree);
    if (mode != NO_BREAK) nir_jump(&b, nir_jump_break);
    nir_pop_if(&b, gate);
    if (mode == NO_BREAK) nir_jump(&b, nir_jump_break);
    nir_pop_loop(&b, loop);
    nir_validate_shader(b.shader, "before tree");
    bool changed = nir_shader_instructions_pass(b.shader, ir3_expose_branch_negation, nir_metadata_control_flow, NULL);
    assert(changed == (mode == OK));
    nir_validate_shader(b.shader, "after tree");
    nir_validate_ssa_dominance(b.shader, "tree dominance");
    if (changed) {
        ++passed;
        nir_alu_instr *root = nir_def_as_alu(gate->condition.ssa);
        assert(root->op == op && root->src[1].src.ssa == neg);
        for (unsigned mask = 0; mask < 16; ++mask) {
            bool expected = op == nir_op_ior ? (mask ^ 2) != 0 : (mask ^ 2) == 15;
            assert(evaluate(gate->condition.ssa, vars, mask) == expected);
            ++compared;
        }
    } else {
        ++refused;
    }
    ralloc_free(b.shader);
}

int main(void) {
    const uint32_t bounds[] = {0, 1, 2, 17, INT32_MAX, 1u << 31, UINT32_MAX};
    for (unsigned i = 0; i < ARRAY_SIZE(bounds); ++i) {
        for (enum counter_mode m = UNIT; m < END_COUNTER; ++m) {
            check_counter(m, true, bounds[i]);
            check_counter(m, false, bounds[i]);
        }
    }
    for (enum branch_mode m = OK; m < END_BRANCH; ++m) {
        check_branch(m, nir_op_ior);
        check_branch(m, nir_op_iand);
    }
    printf("%u loop rewrites, %u declines, %u value checks\n", passed, refused, compared);
    return 0;
}
