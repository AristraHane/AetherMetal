// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>

struct nir_shader;

namespace compiler {

// Every GPU that Apple makes has simdgroups of 32 threads, and its libraries write that number into their kernels.
constexpr unsigned simdgroupThreads = 32;
constexpr unsigned mostThreads = 1024;                 // of a threadgroup

// Makes a subgroup of the NIR one of so many threads, where the hardware runs waves of a multiple of that. Both are powers of two.
// The program is told that there are SAID.
void splitWaves(nir_shader *, unsigned wave, unsigned threads, unsigned said);
inline void splitWaves(nir_shader *shader, unsigned wave, unsigned threads) { splitWaves(shader, wave, threads, threads); }

// Makes 1 << SHIFT threadgroups of THREADS that follow each other along AXIS one, see shader::Packed. The threads of each have to be a
// power of two. STRIDEOFFSET is where the push constants have the threadgroup memory of one. False for what cannot be told apart.
bool packGroups(nir_shader *, const uint16_t threads[3], unsigned shift, unsigned axis, unsigned strideOffset, unsigned constantBytes);

// Puts the threads of a threadgroup into simdgroups and quads row by row, as kernels expect that use what other threads hold or wait for
// their simdgroup alone. Elsewhere the hardware may keep to tiles of 4x4, which suit textures better and derivatives need.
void orderThreads(nir_shader *);

}  // namespace compiler
