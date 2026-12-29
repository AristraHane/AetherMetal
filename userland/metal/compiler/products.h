// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

namespace compiler {

// How the threads of a simdgroup hold an 8 x 8 matrix: each has two neighbours of a row. Bits 4, 2 and 1 of its lane say which row, bits 3
// and 0 which of the row's four pairs.
constexpr unsigned rowBits = 0b10110, pairBits = 0b01001;
constexpr unsigned laneOfRow(unsigned row) { return (row & 4) << 2 | (row & 3) << 1; }
constexpr unsigned laneOfPair(unsigned pair) { return (pair & 2) << 2 | (pair & 1); }

// The two numbers of x * y + sum that a thread holds. It stays one instruction until multiplyMatrices, which sees where the factors come from.
nir_def *matrixProduct(nir_builder *, nir_def *x, nir_def *y, nir_def *sum);

// Makes arithmetic of the products, after threadgroup memory has offsets. A thread needs numbers of others: the row of x and the column of y
// that meet in its own. What the others loaded from threadgroup memory it loads itself, from where they do. That costs a fraction of
// a shuffle, which is what the rest takes.
void multiplyMatrices(nir_shader *);

// Unrolls the loops that turn a known number of times, and simplifies what that leaves.
void unrollLoops(nir_shader *);

}  // namespace compiler
