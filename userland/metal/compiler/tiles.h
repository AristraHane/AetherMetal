// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "air.h"
#include "builtins.h"

namespace compiler {

// Threadgroup memory that holds nothing but copies of buffers, made by air.simdgroup_async_copy_2d, need not be: the caches of the GPU
// hold the same bytes, a read of a buffer gets several times as many of them per clock, and nobody has to wait for the copy. Before the
// function is translated, readTiles() finds the reads of such memory and marks each with its copy. Their addresses become a row and
// a column, which the products of matrices are free to change for other lanes. Then readSources() has them read what was copied.
struct Untiled : Refusal { using Refusal::Refusal; };          // the function has to be translated without

void readTiles(const EntryPoint &);
Value emitTile(const Call &);
void readSources(nir_shader *);

// How a read is marked: which copy it is of, in bits that mean nothing to Adreno, and at the top of its address. 0 is none.
constexpr unsigned tileAccessShift = 19, mostTiles = 15;
constexpr unsigned tileOf(unsigned access) { return access >> tileAccessShift & 15; }
constexpr unsigned tileRowShift = 16, tileIdShift = 28;          // the address: the copy, the row, and the byte in it

}  // namespace compiler
