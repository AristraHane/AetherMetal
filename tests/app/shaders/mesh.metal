// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct Payload { float2 at[16]; float4 color[16]; };
struct V { float4 pos [[position]]; };
struct P { float4 color [[flat]]; };
using Quad = metal::mesh<V, P, 4, 2, topology::triangle>;
static float4 paint(uint i) { return float4((i & 3) / 3.f, (i >> 2) / 3.f, .5f, 1); }
[[object, max_total_threadgroups_per_mesh_grid(16)]] void ob_grid(object_data Payload &o [[payload]], mesh_grid_properties g, uint i [[thread_position_in_grid]], uint n [[threads_per_threadgroup]]) {
    o.at[i] = float2((i & 3) * .5f - 1, (i >> 2) * .5f - 1); o.color[i] = paint(i); if (i == 0) g.set_threadgroups_per_grid(uint3(16, 1, 1)); }
static void put(Quad m, float2 at, float4 color) { for (uint i = 0; i < 4; i++) { V v; v.pos = float4(at + float2(i & 1, i >> 1) * .25f, 0, 1); m.set_vertex(i, v); } const uchar k[6] = { 0, 1, 2, 2, 1, 3 }; for (uint i = 0; i < 6; i++) m.set_index(i, k[i]); P p; p.color = color; m.set_primitive(0, p); m.set_primitive(1, p); m.set_primitive_count(2); }
[[mesh]] void ms_quad(Quad m, const object_data Payload &o [[payload]], uint g [[threadgroup_position_in_grid]]) { put(m, o.at[g], o.color[g]); }
[[mesh]] void ms_alone(Quad m, uint g [[threadgroup_position_in_grid]]) { put(m, float2((g & 3) * .5f - 1, (g >> 2) * .5f - 1), paint(g)); }
struct In { V v; P p; };
fragment float4 fs_mesh(In in [[stage_in]]) { return in.p.color; }
fragment float4 fs_mesh_solid() { return float4(.25f, .75f, .5f, 1); }
