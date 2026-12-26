// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void atomic64(device atomic_ulong *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { atomic_max_explicit(o, ulong(i) << 33 | 5, memory_order_relaxed); atomic_min_explicit(o + 1, ulong(i + 1) << 33 | 5, memory_order_relaxed); }
