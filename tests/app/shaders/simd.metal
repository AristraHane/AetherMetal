// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
// 16 words a thread: what it had, then what it was told; the program works the answers out itself from the first four.
kernel void groups(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint size [[threads_per_simdgroup]], uint group [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint quad [[quadgroup_index_in_threadgroup]], uint corner [[thread_index_in_quadgroup]]) {
    device uint *r = o + i * 16; uint x = (i * 2654435761u) >> 20; r[0] = tg << 16 | group; r[1] = lane; r[2] = x; r[3] = quad << 16 | corner;
    r[4] = simd_sum(x); r[5] = simd_prefix_exclusive_sum(x); r[6] = simd_max(x); r[7] = simd_xor(x); r[8] = simd_shuffle(x, ushort(size - 1 - lane)); r[9] = simd_broadcast_first(x); r[10] = uint(simd_vote::vote_t(simd_ballot((x & 1) != 0)) & 0xffffffff); r[11] = quad_sum(x); r[12] = quad_shuffle(x, ushort(corner ^ 1)); r[13] = simd_min(x); r[14] = simd_prefix_inclusive_sum(x); r[15] = (simd_all(x < 4096) ? 1 : 0) | (simd_any((x & 15) == 3) ? 2 : 0) | (simd_is_first() ? 4 : 0) | size << 8;
}
kernel void shifts(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint size [[threads_per_simdgroup]]) { o[i * 4] = simd_shuffle_down(lane, 1); o[i * 4 + 1] = simd_shuffle_rotate_up(lane, 3); o[i * 4 + 2] = simd_shuffle_and_fill_up(lane, lane + 100, 2); o[i * 4 + 3] = lane | size << 16; }
kernel void matrices(const device float *a [[buffer(0)]], const device float *b [[buffer(1)]], device float *c [[buffer(2)]]) { simdgroup_float8x8 x, y; simdgroup_load(x, a, 8); simdgroup_load(y, b, 8); simdgroup_store(x * y, c, 8); }
// The two numbers that each thread holds itself, read out of one matrix and put into another.
kernel void own(const device float *a [[buffer(0)]], const device float *b [[buffer(1)]], device float *c [[buffer(2)]], device float2 *held [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 x, y; simdgroup_load(x, a, 8); held[lane] = reinterpret_cast<thread float2 &>(x);
    uint row = (lane >> 2 & 4) | (lane >> 1 & 3), column = (lane >> 1 & 4) | (lane << 1 & 2); reinterpret_cast<thread float2 &>(y) = float2(b[row * 8 + column], b[row * 8 + column + 1]); simdgroup_store(x * y, c, 8);
}
