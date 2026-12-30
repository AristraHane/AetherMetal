// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "air.h"

namespace compiler {

// Convolutions with 3 x 3 weights that are made the way of Winograd save multiplications, which Adreno has more than enough of, and pay for it
// with 32 KiB of threadgroup memory and two barriers a turn, for which its threads wait most of the time. This finds such a function and
// has every thread add up its own part of the result from the buffers. A function is changed only if a turn of it, carried out here
// with numbers at random, does what the finder believes it to do.
void straightenConvolutions(const EntryPoint &);

}  // namespace compiler
