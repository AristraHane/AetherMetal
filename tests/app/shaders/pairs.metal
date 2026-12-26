// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

kernel void pairs(texture2d<float, access::read> t [[texture(0)]], device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constexpr sampler edge(coord::pixel, address::clamp_to_edge, filter::nearest);
    int2 at(int(i % 4), int(i / 4));
    auto x = t.block_read<2,1>(at);
    auto y = t.block_read<1,2>(edge, at, int2(-1,0));
    out[5*i] = x.value<0,0>();
    out[5*i+1] = x.value<1,0>();
    out[5*i+2] = y.value<0,0>();
    out[5*i+3] = y.value<0,1>();
    out[5*i+4] = t.read(edge, at, int2(1,-1));
}
