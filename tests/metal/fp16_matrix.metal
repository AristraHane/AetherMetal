// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
template <typename T, typename U, int M, int N>
static void product(const device T *a, const device T *b, const device U *seed, device U *result, uint steps, uint group) {
    uint bank = group & 7u;
    a += bank * M * 64u * steps;
    b += bank * N * 64u * steps;
    seed += bank * M * N * 64u;
    result += group * M * N * 64u;
    simdgroup_matrix<U, 8, 8> c[M * N];
#pragma unroll
    for (int i = 0; i < M * N; i++)
        simdgroup_load(c[i], seed + 64 * i, 8);
    for (uint k = 0; k < steps; k++) {
        simdgroup_matrix<T, 8, 8> x[M], y[N];
#pragma unroll
        for (int i = 0; i < M; i++)
            simdgroup_load(x[i], a + 64 * (k * M + i), 8);
#pragma unroll
        for (int j = 0; j < N; j++)
            simdgroup_load(y[j], b + 64 * (k * N + j), 8);
#pragma unroll
        for (int i = 0; i < M; i++) {
#pragma unroll
            for (int j = 0; j < N; j++)
                simdgroup_multiply_accumulate(c[i * N + j], x[i], y[j], c[i * N + j]);
        }
    }
#pragma unroll
    for (int i = 0; i < M * N; i++)
        simdgroup_store(c[i], result + 64 * i, 8);
}
#define PRODUCT(fn, T, U, M, N)                                                                                                  \
    kernel void fn(const device T *a [[buffer(0)]], const device T *b [[buffer(1)]], const device U *seed [[buffer(2)]],         \
                   device U *result [[buffer(3)]], constant uint &steps [[buffer(4)]],                                           \
                   uint group [[threadgroup_position_in_grid]]) {                                                                \
        product<T, U, M, N>(a, b, seed, result, steps, group);                                                                   \
    }
PRODUCT(half1x1, half, half, 1, 1)
PRODUCT(half2x2, half, half, 2, 2)
PRODUCT(half2x4, half, half, 2, 4)
PRODUCT(full2x2, float, float, 2, 2)
PRODUCT(mixed2x2, half, float, 2, 2)
