// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>

namespace adreno {

// What the shader reads that resolves depth to the least or the greatest of a pixel's samples, and stencil to that of the same sample. It
// writes rows for a copy to a texture, as no shader writes these formats.
struct SampleRows {
    uint64_t depths, stencils;                         // addresses of the first texels, or none
    uint32_t depthBytesPerRow, stencilBytesPerRow;     // a stencil is a byte
    uint32_t depthBytes;                               // 2 for an integer, 4 for a float
    uint32_t depth, stencil;                           // slots of the textures with the samples
    uint32_t samples, greatest;
};

struct TileRows {
    uint64_t address;                                  // the first sample in this strip
    uint32_t origin[2], pitch, samples, slot;           // pitch in samples
};

}  // namespace adreno
