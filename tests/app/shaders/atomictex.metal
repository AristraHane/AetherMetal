// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void atomictex(texture2d<uint, access::read_write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.atomic_fetch_add(p % 4, uint4(p.x + 1)); t.atomic_fetch_max(uint2(4, 4), uint4(p.x * p.y)); }
