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

kernel void pairs_more(sampler edge [[sampler(0)]],
                       texture1d<float, access::read> line [[texture(0)]],
                       texture_buffer<uint, access::read> buf [[texture(1)]],
                       texturecube<float, access::read> cube [[texture(2)]],
                       texturecube_array<float, access::read> cubes [[texture(3)]],
                       depth2d<float, access::read> z [[texture(4)]],
                       device float *out [[buffer(0)]], uint p [[thread_position_in_grid]]) {
    auto a = line.block_read<2,1>(edge, int(p));
    auto b = buf.block_read<2,1>(edge, int(p));
    auto c = cube.block_read<2,1>(edge, int2(p,2), 3);
    auto d = cubes.block_read<1,2>(edge, int2(1,p), 2, 1);
    auto e = z.block_read<2,1>(edge, int2(p,1), int2(1,0));
    out[5*p] = a.value<1,0>().x;
    out[5*p+1] = float(b.value<1,0>().x);
    out[5*p+2] = c.value<1,0>().x;
    out[5*p+3] = d.value<0,1>().x;
    out[5*p+4] = e.value<1,0>();
}
