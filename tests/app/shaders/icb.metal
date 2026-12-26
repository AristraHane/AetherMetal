// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
#include "shared.h"
using namespace metal;
struct V { float4 pos [[position]]; float4 color; };
struct Box { command_buffer c [[id(0)]]; };
kernel void encode(const device Box &b [[buffer(0)]], const device GRect *r [[buffer(1)]], uint i [[thread_position_in_grid]]) { render_command c(b.c, i); if (i % 4 == 3) { c.reset(); return; } c.set_vertex_buffer(r + i, 0); c.draw_primitives(primitive_type::triangle, 0, 6, 1, 0); }

struct P { float4 pos [[position]]; float4 color; float2 uv; };
fragment float4 fs_plain(P in [[stage_in]], constant float4 &tint [[buffer(0)]]) { return in.color + tint; }
struct In { float4 pos [[attribute(0)]]; float4 color [[attribute(1)]]; };
vertex V vs_fetch(In in [[stage_in]]) { return { in.pos, in.color }; }
fragment float4 fs_tint(V in [[stage_in]], constant float4 &tint [[buffer(0)]]) { return in.color + tint; }
struct Draws { command_buffer c [[id(0)]]; array<render_pipeline_state, 2> p [[id(1)]]; };
// Every fourth command draws nothing; the others are a rectangle by vertex numbers, by 16-bit indices and a strip by 32-bit ones.
kernel void encode_draws(const device Draws &b [[buffer(0)]], const device GRect *r [[buffer(1)]], const device float4 *vertices [[buffer(2)]], const device ushort *small [[buffer(3)]], const device uint *large [[buffer(4)]], const device float4 *tints [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    render_command c(b.c, i);
    if (i % 4 == 3) { c.reset(); return; }
    c.set_render_pipeline_state(b.p[i % 4 != 0]);
    c.set_fragment_buffer(tints + i, 0);
    if (i % 4 == 0) { c.set_vertex_buffer(r + i, 0); c.draw_primitives(primitive_type::triangle, 0, 6, 1, 0); }
    else if (i % 4 == 1) { c.set_vertex_buffer(vertices, 0); c.draw_indexed_primitives(primitive_type::triangle, 6, small + 1, 1, 4 * i, 0); }
    else { c.set_vertex_buffer(vertices + 8 * i, 0); c.draw_indexed_primitives(primitive_type::triangle_strip, 4, large + 1, 1, 0, 0); }
}
kernel void write_range(device uint2 &r [[buffer(0)]], constant uint2 &x [[buffer(1)]]) { r = x; }

kernel void first(const device uint *in [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = in[i] * 3; }
// Turns round what the command before it wrote, a threadgroup at a time.
kernel void second(device uint *o [[buffer(1)]], threadgroup uint *m [[threadgroup(0)]], uint i [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]], uint all [[threads_per_grid]]) {
    m[l] = (o - 64)[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = m[n - 1 - l] + all * 1000;
}
struct Work { command_buffer c [[id(0)]]; array<compute_pipeline_state, 2> p [[id(1)]]; };
kernel void encode_work(const device Work &b [[buffer(0)]], const device uint *in [[buffer(1)]], device uint *o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    compute_command c(b.c, i);
    c.set_compute_pipeline_state(b.p[i % 2]);
    c.set_kernel_buffer(in, 0);
    c.set_kernel_buffer(o + 64 * i, 1);
    if (i % 2 == 0) { c.concurrent_dispatch_threadgroups(uint3(4, 1, 1), uint3(16, 1, 1)); return; }
    c.set_threadgroup_memory_length(64, 0);
    c.set_barrier();
    c.concurrent_dispatch_threads(uint3(40 + i, 1, 1), uint3(16, 1, 1));
}
