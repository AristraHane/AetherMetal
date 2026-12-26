// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

// An explicit two-attachment path for applications that own their fragment
// shaders. The logical RGBA channels are ordered RG in slot 0 and BA in slot 1.
template<class T> struct Pair {
    vec<T,2> rg [[color(0)]];
    vec<T,2> ba [[color(1)]];
    uint mask [[sample_mask]];
    float z [[depth(any)]];
};

vertex float4 split_vs(uint i [[vertex_id]]) {
    return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1);
}

template<class T> static Pair<T> split_sample(vec<T,4> v, uint x) {
    return { v.xy, v.zw, 0xa5u, x & 1 ? .75f : .25f };
}

fragment Pair<float> split_float(float4 p [[position]], uint i [[sample_id]]) {
    float q = float(uint(p.x) + 64 * uint(p.y) + 4096 * i);
    return split_sample(float4(65536.f + q, -131072.f + 2*q, (q+1)/64.f, 0.5f + q/65536.f), uint(p.x));
}

fragment Pair<uint> split_uint(float4 p [[position]], uint i [[sample_id]]) {
    uint q = uint(p.x) + 64 * uint(p.y) + 4096 * i;
    return split_sample(uint4(0x81230000u + q, 0xffff0000u + q, q*127 + 1, 0xa5000021u ^ q), uint(p.x));
}

template<class T>
static vec<T,4> join_sample(texture2d_ms<T> rg, texture2d_ms<T> ba, uint2 p, uint i) {
    return vec<T,4>(rg.read(p,i).xy, ba.read(p,i).xy);
}

// Keep every sample for comparison. The GPU has already averaged each pair.
kernel void join_float(texture2d_ms<float> rg [[texture(0)]], texture2d_ms<float> ba [[texture(1)]],
                       texture2d<float,access::read> avgRG [[texture(2)]], texture2d<float,access::read> avgBA [[texture(3)]],
                       texture2d<float,access::write> out [[texture(4)]], device float4 *samples [[buffer(0)]],
                       uint2 p [[thread_position_in_grid]]) {
    uint base = (p.y*rg.get_width()+p.x)*8;
    for (uint i = 0; i < 8; ++i) samples[base+i] = join_sample(rg, ba, p, i);
    out.write(float4(avgRG.read(p).xy, avgBA.read(p).xy), p);
}

// Preserve integer values by selecting sample zero, without averaging them.
kernel void join_uint(texture2d_ms<uint> rg [[texture(0)]], texture2d_ms<uint> ba [[texture(1)]],
                      texture2d<uint,access::write> out [[texture(2)]], device uint4 *samples [[buffer(0)]],
                      uint2 p [[thread_position_in_grid]]) {
    uint base = (p.y*rg.get_width()+p.x)*8;
    for (uint i = 0; i < 8; ++i) samples[base+i] = join_sample(rg, ba, p, i);
    out.write(join_sample(rg, ba, p, 0), p);
}
