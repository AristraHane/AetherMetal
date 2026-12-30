// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "arithmetic.h"

#include <algorithm>
#include <vector>

namespace compiler {

namespace {

nir_alu_instr *asOperation(nir_def *def) {
    auto *from = nir_def_instr(def);
    return from->type == nir_instr_type_alu ? nir_instr_as_alu(from) : nullptr;
}

constexpr unsigned fixedAccess = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

// ---- words

// Bits of a word that another number holds: bit n of it is bit n - shift of the source, where mask says so, and 0 elsewhere.
struct Piece {
    nir_scalar source;
    int shift;
    uint32_t mask;
};

constexpr uint32_t ones(unsigned bits) { return bits >= 32 ? ~0u : (1u << bits) - 1; }

Piece pieceOf(nir_scalar s, unsigned depth) {
    const unsigned bits = s.def->bit_size;
    const Piece whole{s, 0, ones(bits)};
    if (!depth || !nir_scalar_is_alu(s)) return whole;
    const nir_op op = nir_scalar_alu_op(s);
    auto from = [&](unsigned n) { return nir_scalar_chase_alu_src(s, n); };
    switch (op) {
    case nir_op_mov: return pieceOf(from(0), depth - 1);
    case nir_op_u2u8: case nir_op_u2u16: case nir_op_u2u32: {
        if (from(0).def->bit_size > 32) return whole;
        auto p = pieceOf(from(0), depth - 1);
        p.mask &= ones(bits);
        return p;
    }
    case nir_op_unpack_32_4x8: case nir_op_unpack_32_2x16: {
        auto *alu = nir_def_as_alu(s.def);
        auto p = pieceOf(nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]), depth - 1);
        p.shift -= int(bits * s.comp);
        p.mask = p.mask >> (bits * s.comp) & ones(bits);
        return p;
    }
    case nir_op_extract_u8: case nir_op_extract_u16: {
        if (bits > 32 || !nir_scalar_is_const(from(1))) return whole;
        const unsigned size = op == nir_op_extract_u8 ? 8 : 16;
        const auto index = nir_scalar_as_uint(from(1));
        if (index >= bits / size) return whole;         // leave out-of-range extractions alone
        const unsigned down = size * unsigned(index);
        auto p = pieceOf(from(0), depth - 1);
        p.shift -= int(down);
        p.mask = p.mask >> down & ones(size);
        return p;
    }
    case nir_op_iand: case nir_op_ishl: case nir_op_ushr: {
        unsigned fixed = 1;
        if (bits > 32) return whole;
        if (!nir_scalar_is_const(from(1))) {
            if (op != nir_op_iand || !nir_scalar_is_const(from(0))) return whole;
            fixed = 0;
        }
        const auto by = uint32_t(nir_scalar_as_uint(from(fixed)));
        auto p = pieceOf(from(1 - fixed), depth - 1);
        if (op == nir_op_iand) p.mask &= by;
        else if (op == nir_op_ishl) p.shift += int(by & (bits - 1)), p.mask = p.mask << (by & (bits - 1)) & ones(bits);
        else p.shift -= int(by & (bits - 1)), p.mask >>= by & (bits - 1);
        return p;
    }
    case nir_op_ior: {
        if (bits > 32) return whole;
        const auto a = pieceOf(from(0), depth - 1), b = pieceOf(from(1), depth - 1);
        if (!nir_scalar_equal(a.source, b.source) || a.shift != b.shift) return whole;
        return {a.source, a.shift, a.mask | b.mask};
    }
    default: return whole;
    }
}

// A word put together from its own bytes.
bool mendWord(nir_builder *b, nir_alu_instr *alu, void *) {
    if (alu->op != nir_op_ior || alu->def.num_components != 1 || alu->def.bit_size > 32) return false;
    const auto p = pieceOf(nir_get_scalar(&alu->def, 0), 12);
    if (p.source.def == &alu->def || p.shift || p.source.def->bit_size != alu->def.bit_size) return false;
    b->cursor = nir_before_instr(&alu->instr);
    nir_def *whole = nir_mov_scalar(b, p.source);
    nir_def_replace(&alu->def, p.mask == ones(alu->def.bit_size) ? whole : nir_iand_imm(b, whole, p.mask));
    return true;
}

// ---- exponentials

struct Factors { nir_def *value; float constant; };

nir_def *single(nir_alu_instr *alu, unsigned n) { return alu->src[n].src.ssa->num_components == 1 ? alu->src[n].src.ssa : nullptr; }

bool isOperation(nir_def *def, nir_op op, nir_def *(&sources)[2]) {
    auto *alu = def && def->num_components == 1 && def->bit_size == 32 ? asOperation(def) : nullptr;
    if (!alu || alu->op != op) return false;
    for (unsigned i = 0; i < nir_op_infos[op].num_inputs && i < 2; ++i)
        if (!(sources[i] = single(alu, i))) return false;
    return true;
}

bool isScaled(nir_def *def, Factors &f) {
    nir_def *s[2];
    if (!isOperation(def, nir_op_fmul, s)) return false;
    for (unsigned i = 0; i < 2; ++i) {
        auto *constant = nir_def_instr(s[i]);
        if (constant->type != nir_instr_type_load_const) continue;
        f = {s[1 - i], nir_instr_as_load_const(constant)->value[0].f32};
        return true;
    }
    return false;
}

// Metal's exact exp(x) is e = exp2(y), y = x * log2(e), and then e + e * (what y has lost) * ln(2), or e itself where that is not a number.
// The loss is the constant's, x * LOW, and that of the product, x * log2(e) - y, which takes a fused multiplication to see. This GPU has
// none, so that part is 0, or not a number for an infinite x. The one other way to get no number is 0 - 0 * infinity, for a large negative x.
bool mendExponential(nir_builder *b, nir_alu_instr *alu, void *) {
    if (alu->op != nir_op_bcsel || alu->def.num_components != 1 || alu->def.bit_size != 32) return false;
    nir_def *asked = single(alu, 0), *e = single(alu, 1), *r = single(alu, 2);
    if (!asked || !e || !r) return false;
    auto constant = [](nir_def *def, uint32_t value) {
        auto *from = nir_def_instr(def);
        return from->type == nir_instr_type_load_const && nir_instr_as_load_const(from)->value[0].u32 == value;
    };
    auto *compare = asOperation(asked);
    if (!compare || compare->op != nir_op_ult || !single(compare, 0) || !single(compare, 1) || !constant(single(compare, 0), 0x7f800000)) return false;
    nir_def *s[2], *product = nullptr, *lost = nullptr, *y[2], *none = nullptr;
    if (!isOperation(single(compare, 1), nir_op_iand, s) || !((s[0] == r && constant(s[1], 0x7fffffff)) || (s[1] == r && constant(s[0], 0x7fffffff)))) return false;
    if (!isOperation(r, nir_op_fadd, s) || (s[0] != e && s[1] != e)) return false;
    product = s[0] == e ? s[1] : s[0];
    if (!isOperation(product, nir_op_fmul, s) || (s[0] != e && s[1] != e)) return false;
    lost = s[0] == e ? s[1] : s[0];
    Factors all, low, high;
    if (!isScaled(lost, all) || !isOperation(e, nir_op_fexp2, y) || !isScaled(y[0], high) || !isOperation(all.value, nir_op_fadd, s)) return false;
    bool found = false;
    for (unsigned i = 0; i < 2 && !found; ++i) {
        found = isScaled(s[i], low) && low.value == high.value && s[i] != y[0];
        none = s[1 - i];
    }
    if (!found || !(low.constant > 0) || !(all.constant > 0) || !(high.constant > 0) || !(high.constant < 2)) return false;
    // The bound below may only matter where e is 0.
    if (high.constant < 256.0 * low.constant * all.constant) return false;
    nir_def *negated[2];
    if (!isOperation(none, nir_op_fadd, s)) return false;
    if (!(s[0] == y[0] && isOperation(s[1], nir_op_fneg, negated) && negated[0] == y[0]) &&
        !(s[1] == y[0] && isOperation(s[0], nir_op_fneg, negated) && negated[0] == y[0])) return false;
    b->cursor = nir_before_instr(&alu->instr);
    b->fp_math_ctrl = asOperation(r)->fp_math_ctrl;
    nir_def *loss = nir_fmax(b, nir_fmul_imm(b, nir_fmul_imm(b, low.value, low.constant), all.constant), nir_imm_float(b, -1));
    nir_def_replace(&alu->def, nir_fadd(b, nir_fmul(b, e, loss), e));
    b->fp_math_ctrl = 0;
    return true;
}

// ---- sums

struct Sum {
    std::vector<nir_scalar> own, common;               // what differs between threads, and what does not
    uint64_t constant = 0;
    unsigned constants = 0;
    unsigned terms() const { return unsigned(own.size() + common.size()) + (constants != 0); }
};

bool isCommon(nir_scalar s) {
    int steps = 60;
    return sameForAll(s.def, steps);
}

void collect(Sum &sum, nir_scalar s, bool top) {
    if (nir_scalar_is_const(s)) {
        sum.constant += nir_scalar_as_uint(s);
        ++sum.constants;
        return;
    }
    if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd && s.def->num_components == 1 && (top || list_is_singular(&s.def->uses)) && sum.terms() < 12) {
        collect(sum, nir_scalar_chase_alu_src(s, 0), false);
        collect(sum, nir_scalar_chase_alu_src(s, 1), false);
        return;
    }
    (isCommon(s) ? sum.common : sum.own).push_back(s);
}

// u * (a + v) is u * a + u * v: the second is computed ahead of the shader if u and v are the same for all.
bool distribute(nir_builder *b, nir_alu_instr *alu, void *) {
    if ((alu->op != nir_op_imul && alu->op != nir_op_ishl) || alu->def.num_components != 1 || alu->def.bit_size < 32) return false;
    const auto product = nir_get_scalar(&alu->def, 0);
    if (isCommon(product)) return false;
    for (unsigned i = 0; i < (alu->op == nir_op_imul ? 2 : 1); ++i) {
        const auto sum = nir_scalar_chase_alu_src(product, i), by = nir_scalar_chase_alu_src(product, 1 - i);
        if (!nir_scalar_is_alu(sum) || nir_scalar_alu_op(sum) != nir_op_iadd || !isCommon(by)) continue;
        for (unsigned k = 0; k < 2; ++k) {
            const auto common = nir_scalar_chase_alu_src(sum, k), own = nir_scalar_chase_alu_src(sum, 1 - k);
            if (!isCommon(common)) continue;
            b->cursor = nir_before_instr(&alu->instr);
            nir_def *u = nir_mov_scalar(b, by);
            nir_def *first = nir_build_alu2(b, alu->op, nir_mov_scalar(b, own), u), *second = nir_build_alu2(b, alu->op, nir_mov_scalar(b, common), u);
            nir_def_replace(&alu->def, nir_iadd(b, first, second));
            return true;
        }
    }
    return false;
}

bool isPartOfSum(nir_alu_instr *alu) {
    if (!list_is_singular(&alu->def.uses)) return false;
    auto *use = list_first_entry(&alu->def.uses, nir_src, use_link);
    if (nir_src_is_if(use)) return false;
    auto *user = nir_src_use_instr(use);
    return user->type == nir_instr_type_alu && nir_instr_as_alu(user)->op == nir_op_iadd && nir_instr_as_alu(user)->def.num_components == 1;
}

bool orderSum(nir_builder *b, nir_alu_instr *alu, void *) {
    if (alu->op != nir_op_iadd || alu->def.num_components != 1 || alu->def.bit_size < 32 || isPartOfSum(alu)) return false;
    Sum sum;
    collect(sum, nir_get_scalar(&alu->def, 0), true);
    if (sum.terms() < 3 || sum.own.empty()) return false;
    b->cursor = nir_before_instr(&alu->instr);
    const auto earlier = [](nir_scalar x, nir_scalar y) { return x.def->index != y.def->index ? x.def->index < y.def->index : x.comp < y.comp; };
    auto add = [&](std::vector<nir_scalar> &terms) {
        std::ranges::sort(terms, earlier);
        nir_def *total = nir_mov_scalar(b, terms[0]);
        for (size_t i = 1; i < terms.size(); ++i) total = nir_iadd(b, total, nir_mov_scalar(b, terms[i]));
        return total;
    };
    nir_def *total = add(sum.own);
    if (!sum.common.empty()) total = nir_iadd(b, total, add(sum.common));
    nir_def_replace(&alu->def, nir_iadd_imm(b, total, sum.constant));
    return true;
}

void clean(nir_shader *shader) {
    NIR_PASS(_, shader, nir_opt_copy_prop);
    NIR_PASS(_, shader, nir_opt_constant_folding);
    NIR_PASS(_, shader, nir_opt_cse);
    NIR_PASS(_, shader, nir_opt_dce);
}

}  // namespace

bool sameForAll(nir_def *value, int &steps) {
    if (--steps < 0) return false;
    auto *from = nir_def_instr(value);
    if (from->type == nir_instr_type_load_const || from->type == nir_instr_type_undef) return true;
    if (from->type == nir_instr_type_alu) {
        auto *alu = nir_instr_as_alu(from);
        for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
            if (!sameForAll(alu->src[i].src.ssa, steps)) return false;
        return true;
    }
    if (from->type == nir_instr_type_deref) {
        auto *place = nir_instr_as_deref(from);
        if (place->deref_type == nir_deref_type_var) return false;
        if ((place->deref_type == nir_deref_type_array || place->deref_type == nir_deref_type_ptr_as_array) && !sameForAll(place->arr.index.ssa, steps)) return false;
        return sameForAll(place->parent.ssa, steps);
    }
    if (from->type != nir_instr_type_intrinsic) return false;
    auto *read = nir_instr_as_intrinsic(from);
    switch (read->intrinsic) {
    case nir_intrinsic_load_push_constant: case nir_intrinsic_load_workgroup_size: case nir_intrinsic_load_num_workgroups: return true;
    case nir_intrinsic_load_deref: case nir_intrinsic_load_global:
        if ((nir_intrinsic_access(read) & fixedAccess) != fixedAccess) return false;
        return sameForAll(read->src[0].ssa, steps);
    default: return false;
    }
}

void mendNumbers(nir_shader *shader) {
    bool progress = false;
    NIR_PASS(progress, shader, nir_shader_alu_pass, mendWord, nir_metadata_control_flow, nullptr);
    if (progress) clean(shader);
    NIR_PASS(progress, shader, nir_shader_alu_pass, mendExponential, nir_metadata_control_flow, nullptr);
    if (progress) clean(shader);
}

void orderSums(nir_shader *shader) {
    bool progress;
    unsigned rounds = 0;
    do {
        progress = false;
        NIR_PASS(progress, shader, nir_shader_alu_pass, distribute, nir_metadata_control_flow, nullptr);
        if (progress) clean(shader);
    } while (progress && ++rounds < 4);
    nir_foreach_function_impl(impl, shader) nir_index_ssa_defs(impl);
    NIR_PASS(progress, shader, nir_shader_alu_pass, orderSum, nir_metadata_control_flow, nullptr);
    if (progress) clean(shader);
}

}  // namespace compiler
