// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>

namespace adreno {

// What the shader reads that turns timestamps into nanoseconds, in place. One of all ones is none and stays so.
struct TimeRows {
    uint64_t times;                                    // address of the first of them
    uint64_t zero;                                     // firstNanosecond()
};

}  // namespace adreno
