// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void readf(texture2d<float> t [[texture(0)]], device float4 *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { o[p.y * t.get_width() + p.x] = t.read(p); }
kernel void readu(texture2d<uint> t [[texture(0)]], device uint4 *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { o[p.y * t.get_width() + p.x] = t.read(p); }
kernel void readi(texture2d<int> t [[texture(0)]], device int4 *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { o[p.y * t.get_width() + p.x] = t.read(p); }
kernel void readd(depth2d<float> t [[texture(0)]], device float4 *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { o[p.y * t.get_width() + p.x] = t.read(p); }
struct V { float4 pos [[position]]; };
vertex V vs_all(uint v [[vertex_id]]) { return { float4(float2(v & 1, v >> 1) * 4 - 1, .25, 1) }; }
fragment float4 fs_f(constant float4 &c [[buffer(0)]]) { return c; }
fragment uint4 fs_u(constant float4 &c [[buffer(0)]]) { return uint4(c * 100); }
fragment int4 fs_i(constant float4 &c [[buffer(0)]]) { return int4(c * -100); }
kernel void writef(texture2d<float, access::write> t [[texture(0)]], constant float4 &c [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { t.write(c, p); }
