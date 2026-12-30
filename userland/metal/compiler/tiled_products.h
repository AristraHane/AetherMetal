// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "air.h"

namespace compiler {

// Products of large matrices that a group of 128 threads makes a tile of. They copy tiles of both factors to threadgroup memory, 16 columns
// a turn, for the matrix instructions that Apple's GPU has. Of what a thread then has of a row, two numbers lie next to each other, and one
// of a column: a read for nearly every number. This finds such a function and has every thread make a block of the result instead, for which
// it reads four numbers at once. A function is changed only if it, carried out here with matrices at random, makes just that product.
void straightenProducts(const EntryPoint &);

}  // namespace compiler
