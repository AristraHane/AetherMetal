// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
[[visible]] int f_add(int x) { return x + 100; }
[[visible]] int f_neg(int x) { return -x; }
[[visible]] int f_sq(int x) { return x * x; }
kernel void call(visible_function_table<int(int)> t [[buffer(0)]], device int *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = t[i % 3](int(i)); }
struct V { float4 pos [[position]]; };
fragment float4 fs_call(V in [[stage_in]], visible_function_table<int(int)> t [[buffer(0)]]) { return float4(t[uint(in.pos.x) % 3](3) == (uint(in.pos.x) % 3 == 0 ? 103 : uint(in.pos.x) % 3 == 1 ? -3 : 9), 0, 1, 1); }
