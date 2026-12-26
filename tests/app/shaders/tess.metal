// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; };
struct P { float4 p [[attribute(0)]]; };
kernel void factors(device MTLTriangleTessellationFactorsHalf *t [[buffer(0)]], device MTLQuadTessellationFactorsHalf *q [[buffer(1)]]) { for (int i = 0; i < 3; i++) t->edgeTessellationFactor[i] = 16; t->insideTessellationFactor = 16; for (int i = 0; i < 4; i++) q->edgeTessellationFactor[i] = 16; q->insideTessellationFactor[0] = q->insideTessellationFactor[1] = 16; }
// a flat patch bent into a disc: only the inner points know of it
[[patch(quad, 4)]] vertex V vs_quad(patch_control_point<P> c [[stage_in]], float2 u [[position_in_patch]]) { float2 q = mix(mix(c[0].p.xy, c[1].p.xy, u.x), mix(c[3].p.xy, c[2].p.xy, u.x), u.y); float m = max(abs(q.x), abs(q.y)), l = length(q); return { float4(l > 0 ? q / l * m : q, 0, 1) }; }
[[patch(triangle, 3)]] vertex V vs_triangle(patch_control_point<P> c [[stage_in]], float3 u [[position_in_patch]]) { float2 q = c[0].p.xy * u.x + c[1].p.xy * u.y + c[2].p.xy * u.z; float m = 1 - 3 * min3(u.x, u.y, u.z), l = length(q); return { float4(l > 0 ? q / l * m * .9f : q, 0, 1) }; }
fragment float4 fs_one() { return 1; }
