// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Matrices that a simdgroup holds together, 8 x 8 numbers among 32 threads: a thread has two neighbours of a row. Bits 4, 2 and 1 of its
// lane say which row, bits 3 and 0 which of the row's four pairs. Functions rely on that, for they may work on a thread's own two numbers:
// LLVM's type for a matrix is <64 x float>, whose first two lanes they are. Translator::type has only those two.
#include "builtins.h"

#include <array>

namespace compiler {

namespace {

struct Matrix {
    const Call &c;
    nir_builder *b = c.b();
    nir_def *lane = nir_load_subgroup_invocation(b);
    nir_def *row = nir_ior(b, nir_iand_imm(b, nir_ushr_imm(b, lane, 2), 4), nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 3));
    nir_def *pair = nir_ior(b, nir_iand_imm(b, nir_ushr_imm(b, lane, 2), 2), nir_iand_imm(b, lane, 1));

    // The bits of a lane that hold a row or a pair.
    static constexpr unsigned laneOfRow(unsigned row) { return (row & 4) << 2 | (row & 3) << 1; }
    static constexpr unsigned laneOfPair(unsigned pair) { return (pair & 2) << 2 | (pair & 1); }

    static llvm::Type *number(const llvm::Value *matrix) { return cast<llvm::VectorType>(matrix->getType())->getElementType(); }

    // Of the two numbers' places in memory. The operands from FIRST are a pointer and then, since AIR 2.8, the memory's extent, the way from
    // one column to the next and from one row to the next, and the column and row where the matrix starts; before that the way from a row of
    // memory to the next, the column and row of memory where the matrix starts, and whether its rows are columns there.
    std::array<nir_deref_instr *, 2> places(unsigned first, llvm::Type *type) const {
        nir_def *acrossColumns, *acrossRows, *start, *cells[2];
        if (c.operand(first + 1)->getType()->isVectorTy()) {
            nir_def *steps = c.def(first + 2), *from = c.def(first + 3);
            acrossColumns = nir_channel(b, steps, 0), acrossRows = nir_channel(b, steps, 1);
            start = nir_iadd(b, nir_imul(b, nir_channel(b, from, 0), acrossColumns), nir_imul(b, nir_channel(b, from, 1), acrossRows));
        } else {
            nir_def *line = c.def(first + 1), *from = c.def(first + 2), *turned = c.def(first + 3), *one = nir_imm_intN_t(b, 1, line->bit_size);
            acrossColumns = nir_bcsel(b, turned, line, one), acrossRows = nir_bcsel(b, turned, one, line);
            start = nir_iadd(b, nir_channel(b, from, 0), nir_imul(b, nir_channel(b, from, 1), line));
        }
        auto *array = c.t.deref(c.operand(first), type);
        start = nir_iadd(b, start, nir_imul(b, nir_u2uN(b, row, start->bit_size), acrossRows));
        for (unsigned i = 0; i < 2; ++i) {
            nir_def *column = nir_iadd_imm(b, nir_ishl_imm(b, pair, 1), i);
            cells[i] = nir_iadd(b, start, nir_imul(b, nir_u2uN(b, column, start->bit_size), acrossColumns));
        }
        std::array<nir_deref_instr *, 2> made;
        for (unsigned i = 0; i < 2; ++i) made[i] = nir_build_deref_ptr_as_array(b, array, nir_u2uN(b, cells[i], array->def.bit_size));
        return made;
    }

    Value load() const {
        auto *type = number(&c.call);
        nir_def *numbers[2];
        auto cells = places(0, type);
        const unsigned known = c.t.access(c.operand(0), 1);
        for (unsigned i = 0; i < 2; ++i) numbers[i] = c.t.load(cells[i], type, known).def;
        return {nir_vec(b, numbers, 2)};
    }

    Value store() const {
        auto *type = number(c.operand(0));
        auto cells = places(1, type);
        for (unsigned i = 0; i < 2; ++i) c.t.store(cells[i], type, {nir_channel(b, c.def(0), i)}, 0);
        return {};
    }

    Value diagonal() const {
        nir_def *x = c.def(0), *numbers[2];
        for (unsigned i = 0; i < 2; ++i)
            numbers[i] = nir_bcsel(b, nir_ieq(b, row, nir_iadd_imm(b, nir_ishl_imm(b, pair, 1), i)), x, nir_imm_zero(b, 1, x->bit_size));
        return {nir_vec(b, numbers, 2)};
    }

    // A thread's numbers are the sum of a[row][k] * b[k][column] over k. Changing one bit of k changes one of the lane, whatever the lane, so
    // the threads exchange both factors by exclusive ors, with k = row ^ j for the j-th of the second.
    Value multiplyAdd() const {
        auto *type = number(&c.call);
        auto wide = [&](unsigned i) { return convertFloat(b, c.def(i), number(c.operand(i)), type); };
        if (type->isBFloatTy()) c.refuse("is not supported for bfloat");
        nir_def *x = wide(0), *y = wide(1), *sum = wide(2), *pairs[4];
        // Pair shuffles exchange only columns of the same row. In half precision,
        // put the two columns in use order once and exchange the whole 32-bit word.
        const bool packed = x->bit_size == 16;
        if (packed) {
            auto *reverse = nir_vec2(b, nir_channel(b, x, 1), nir_channel(b, x, 0));
            x = nir_pack_32_2x16(b, nir_bcsel(b, nir_test_mask(b, row, 1), reverse, x));
        }
        for (unsigned i = 0; i < 4; ++i) pairs[i] = i ? nir_shuffle_xor(b, x, nir_imm_int(b, laneOfPair(i))) : x;        // the columns of pair ^ i
        nir_def *from = nir_ixor(b, pair, nir_ushr_imm(b, row, 1));
        for (unsigned bit = 1; bit < 4; bit <<= 1) {
            nir_def *swapped = nir_test_mask(b, from, bit), *was[4];
            std::copy(pairs, pairs + 4, was);
            for (unsigned i = 0; i < 4; ++i) pairs[i] = nir_bcsel(b, swapped, was[i ^ bit], was[i]);
        }
        if (packed)
            for (auto &item : pairs) item = nir_unpack_32_2x16(b, item);
        nir_def *odd = packed ? nullptr : nir_test_mask(b, row, 1);
        for (unsigned j = 0; j < 8; ++j) {
            nir_def *factor = packed ? nir_channel(b, pairs[j >> 1], j & 1) :
                              nir_bcsel(b, odd, nir_channel(b, pairs[j >> 1], ~j & 1), nir_channel(b, pairs[j >> 1], j & 1));
            nir_def *other = j ? nir_shuffle_xor(b, y, nir_imm_int(b, laneOfRow(j))) : y;
            sum = nir_fadd(b, nir_fmul(b, nir_replicate(b, factor, 2), other), sum);
        }
        return {sum};
    }
};

}  // namespace

Value emitMatrix(const Call &c) {
    auto name = c.name;
    if (!name.consume_front("simdgroup_matrix_8x8_")) c.refuse();
    c.t.stage.threadExecutionWidth = simdgroupThreads;
    const Matrix m{c};
    if (name.starts_with("load.")) return m.load();
    if (name.starts_with("store.")) return m.store();
    if (name.starts_with("init_diag.")) return m.diagonal();
    if (name.starts_with("init_filled.")) return {nir_replicate(c.b(), c.def(0), 2)};
    if (name.starts_with("multiply_accumulate.")) return m.multiplyAdd();
    c.refuse();
}

}  // namespace compiler
