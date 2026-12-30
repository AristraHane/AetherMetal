// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>

namespace adreno {

// What the shader reads that copies whole lines of memory, each of which a thread takes. The threads come in rows of lineRow.
struct LineRows {
    static constexpr uint32_t line = 64, lineRow = 512;
    uint64_t from, to;                                 // multiples of 16
    uint32_t lines;
};

}  // namespace adreno
