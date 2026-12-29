// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

// Deliberately avoid asking for threads_per_threadgroup. Constructing
// thread_position_in_grid already depends on the dispatch dimensions.
kernel void gridPositions(device uint4 *out [[buffer(0)]],
                          constant uint4 &extent [[buffer(1)]],
                          uint3 pos [[thread_position_in_grid]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 lane [[thread_position_in_threadgroup]]) {
    if (any(pos >= extent.xyz)) return;
    uint i = pos.x + extent.x * (pos.y + extent.y * pos.z);
    out[i] = uint4(group, lane.x | (lane.y << 10) | (lane.z << 20));
}
