// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Layouts both sides use
#ifndef SHARED_H
#define SHARED_H
#include <simd/simd.h>
typedef struct {
    simd_float4 box, color;
    float z, pad[3];
} GRect; // box: x0 y0 x1 y1 in clip space
typedef struct {
    simd_float4x4 m;
} Inst;
typedef struct {
    uint32_t prim, inst;
    float dist, u;
} Hit;
#endif
