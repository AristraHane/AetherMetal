// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void atomicf(device atomic<float> *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { atomic_fetch_add_explicit(o, .5f, memory_order_relaxed); atomic_fetch_sub_explicit(o + 1, float(i & 3), memory_order_relaxed); }
