// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void atomics(device atomic_uint *o [[buffer(0)]], device atomic_int *s [[buffer(1)]], threadgroup atomic_uint *g [[threadgroup(0)]], uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    atomic_fetch_add_explicit(o, i, memory_order_relaxed); atomic_fetch_sub_explicit(o + 1, 1u, memory_order_relaxed); atomic_fetch_min_explicit(o + 2, i + 5, memory_order_relaxed); atomic_fetch_max_explicit(o + 3, i, memory_order_relaxed);
    atomic_fetch_or_explicit(o + 4, 1u << (i & 31), memory_order_relaxed); atomic_fetch_and_explicit(o + 5, ~(1u << (i % 30)), memory_order_relaxed); atomic_fetch_xor_explicit(o + 6, i, memory_order_relaxed); atomic_fetch_min_explicit(s, int(i) * -3, memory_order_relaxed);
    uint x = atomic_load_explicit(o + 7, memory_order_relaxed); while (!atomic_compare_exchange_weak_explicit(o + 7, &x, x + 2, memory_order_relaxed, memory_order_relaxed)) { } atomic_store_explicit(o + 16 + i, atomic_exchange_explicit(o + 16 + i, i, memory_order_relaxed) + i, memory_order_relaxed);
    if (l == 0) atomic_store_explicit(g, 0u, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup); atomic_fetch_add_explicit(g, 1u, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup); if (l == 0) atomic_fetch_add_explicit(o + 8, atomic_load_explicit(g, memory_order_relaxed), memory_order_relaxed);
}
kernel void order(device uint *data [[buffer(0)]], device atomic_uint *tick [[buffer(1)]], threadgroup uint *t [[threadgroup(0)]], uint l [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]], uint i [[thread_position_in_grid]]) { t[l] = i; threadgroup_barrier(mem_flags::mem_threadgroup); data[i] = t[(l + 1) % n]; }
