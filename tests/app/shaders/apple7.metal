// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// What the family Apple7 adds to a fragment function's inputs and to threads that run together
#include <metal_stdlib>
using namespace metal;
constant float4 kCorner[3] = {float4(-1, 1, 0, 1), float4(3, 1, 0, 1), float4(-1, -3, 0, 1)};
constant float2 kPixel[3] = {float2(0, 0), float2(32, 0), float2(0, 32)};
struct Out { float4 p [[position]]; float2 flatly [[center_no_perspective]]; float2 deep; };
struct In {
    float4 p [[position]];
    interpolant<float2, interpolation::no_perspective> flatly;
    interpolant<float2, interpolation::perspective> deep;
};
vertex Out pull_vs(uint v [[vertex_id]]) { float w = 1 + v; return {kCorner[v] * w, kPixel[v], kPixel[v]}; }
fragment float4 pull_fs(In i [[stage_in]], uint s [[sample_id]], device float2 *o [[buffer(0)]]) {
    device float2 *a = o + (uint(i.p.y) * 16 + uint(i.p.x)) * 12;
    if (s == 0) {
        a[0] = i.flatly.interpolate_at_center(); a[1] = i.flatly.interpolate_at_centroid(); a[2] = i.flatly.interpolate_at_offset(float2(.25, .75));
        a[3] = i.deep.interpolate_at_center(); a[4] = i.deep.interpolate_at_centroid(); a[5] = i.deep.interpolate_at_offset(float2(.25, .75));
        for (uint n = 0; n < 4; ++n) a[6 + n] = i.flatly.interpolate_at_sample(n) - get_sample_position(n);
    }
    return 1;
}
fragment float4 bary_fs(float4 p [[position]], float3 b [[barycentric_coord]], uint id [[primitive_id]], device float4 *o [[buffer(0)]]) {
    o[uint(p.y) * 16 + uint(p.x)] = float4(b, id); return 1;
}
kernel void quad_scan(device float *a [[buffer(0)]], device int *b [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float x = i + 1; int y = int(i) - 5;
    a[i * 4] = quad_prefix_inclusive_sum(x); a[i * 4 + 1] = quad_prefix_exclusive_sum(x); a[i * 4 + 2] = quad_prefix_inclusive_product(x); a[i * 4 + 3] = quad_prefix_exclusive_product(x);
    b[i * 4] = quad_prefix_inclusive_sum(y); b[i * 4 + 1] = quad_prefix_exclusive_sum(y); b[i * 4 + 2] = quad_prefix_inclusive_product(y); b[i * 4 + 3] = quad_prefix_exclusive_product(y);
    a[256 + i] = uint(quad_vote::vote_t(quad_ballot(i % 3 == 0)));
}
kernel void votes(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    simd_vote all = simd_ballot(true), none = simd_ballot(false), one = simd_ballot(simd_is_first()); quad_vote qa = quad_ballot(true), qo = quad_ballot(quad_is_first());
    o[i] = all.all() | all.any() << 1 | none.all() << 2 | none.any() << 3 | one.all() << 4 | one.any() << 5 | qa.all() << 6 | qo.any() << 7 | qo.all() << 8;
}
kernel void texture_swap(texture2d<uint, access::read_write> t [[texture(0)]], device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint4 e(7), f(8);
    bool first = t.atomic_compare_exchange_weak(uint2(i, 0), &e, uint4(100 + i)); while (!first && e.x == 7) first = t.atomic_compare_exchange_weak(uint2(i, 0), &e, uint4(100 + i));
    bool second = t.atomic_compare_exchange_weak(uint2(i, 0), &f, uint4(1));
    o[i * 4] = first; o[i * 4 + 1] = second; o[i * 4 + 2] = f.x;
    e = uint4(0); bool done = false; while (!done) { uint4 want = e + 1; done = t.atomic_compare_exchange_weak(uint2(0, 1), &e, want); }     // all threads count in one texel
}
