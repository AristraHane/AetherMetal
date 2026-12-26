// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
// For every tile of level 0 of SLICE: whether a read, a sample and a gather in it found memory, and what was read.
kernel void look(texture2d_array<uint, access::read> r [[texture(0)]], texture2d_array<uint> t [[texture(1)]], device uint4 *o [[buffer(0)]],
                 constant uint4 &c [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized, filter::nearest);
    const uint2 texel = at * c.xy + 3;
    const float2 where = (float2(texel) + .5f) / float2(r.get_width(), r.get_height());
    auto read = r.sparse_read(texel, c.z);
    auto sample = t.sparse_sample(s, where, c.z, level(0));
    auto gather = t.sparse_gather(s, where, c.z);
    o[at.y * c.w + at.x] = uint4(read.resident(), sample.resident(), gather.resident(), read.value().x);
}
