// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
#include <metal_raytracing>
#include "shared.h"
using namespace metal; using namespace raytracing;
static ray make(uint2 p) { ray r; r.origin = float3((float2(p) + .5f) / 32 - 1, -4); r.direction = normalize(float3(.05f, -.03f, 1)); r.min_distance = 0; r.max_distance = 100; return r; }
kernel void trace(primitive_acceleration_structure a [[buffer(0)]], device Hit *o [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    intersector<triangle_data> k; k.assume_geometry_type(geometry_type::triangle); auto h = k.intersect(make(p), a); device Hit &x = o[p.y * 64 + p.x]; bool y = h.type != intersection_type::none; x.prim = y ? h.primitive_id : ~0u; x.inst = 0; x.dist = y ? h.distance : 0; x.u = y ? h.triangle_barycentric_coord.x : 0; }
kernel void trace_inst(instance_acceleration_structure a [[buffer(0)]], device Hit *o [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    intersector<triangle_data, instancing> k; auto h = k.intersect(make(p), a, 0xff); device Hit &x = o[p.y * 64 + p.x]; bool y = h.type != intersection_type::none; x.prim = y ? h.primitive_id : ~0u; x.inst = y ? h.instance_id : 0; x.dist = y ? h.distance : 0; x.u = y ? h.triangle_barycentric_coord.x : 0; }
kernel void trace_any(primitive_acceleration_structure a [[buffer(0)]], device Hit *o [[buffer(1)]], uint2 p [[thread_position_in_grid]]) { intersector<> k; k.accept_any_intersection(true); auto h = k.intersect(make(p), a); o[p.y * 64 + p.x].prim = h.type != intersection_type::none; }
kernel void trace_query(primitive_acceleration_structure a [[buffer(0)]], device Hit *o [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    intersection_query<triangle_data> q; q.reset(make(p), a); while (q.next()) { q.commit_triangle_intersection(); } device Hit &x = o[p.y * 64 + p.x]; bool y = q.get_committed_intersection_type() != intersection_type::none; x.prim = y ? q.get_committed_primitive_id() : ~0u; x.inst = 0; x.dist = y ? q.get_committed_distance() : 0; x.u = y ? q.get_committed_triangle_barycentric_coord().x : 0; }
struct Box { bool accept [[accept_intersection]]; float distance [[distance]]; };
[[intersection(bounding_box)]] Box sphere(float3 o [[origin]], float3 d [[direction]], float lo [[min_distance]], float hi [[max_distance]], uint i [[primitive_id]], const device float4 *s [[buffer(0)]]) {
    float3 q = o - s[i].xyz; float b = dot(q, d), c = dot(q, q) - s[i].w * s[i].w, e = b * b - c; if (e < 0) return { false, 0 }; float t = -b - sqrt(e); return { t >= lo && t <= hi, t }; }
kernel void trace_box(primitive_acceleration_structure a [[buffer(0)]], device Hit *o [[buffer(1)]], intersection_function_table<> f [[buffer(2)]], uint2 p [[thread_position_in_grid]]) { intersector<> k; auto h = k.intersect(make(p), a, f); device Hit &x = o[p.y * 64 + p.x]; bool y = h.type != intersection_type::none; x.prim = y ? h.primitive_id : ~0u; x.inst = 0; x.dist = y ? h.distance : 0; x.u = 0; }
struct V { float4 pos [[position]]; };
vertex V vs_all(uint v [[vertex_id]]) { return { float4(float2(v & 1, v >> 1) * 4 - 1, 0, 1) }; }
fragment float4 fs_trace(V in [[stage_in]], primitive_acceleration_structure a [[buffer(0)]]) { intersector<triangle_data> k; auto h = k.intersect(make(uint2(in.pos.xy)), a); return h.type == intersection_type::none ? float4(0, 0, 0, 1) : float4(1, (h.primitive_id & 255) / 255.f, 0, 1); }

// A hit carries both its primitive ID and the payload fetched from the acceleration structure.
kernel void trace_data(primitive_acceleration_structure a [[buffer(0)]], device uint2 *out [[buffer(1)]],
                       uint2 p [[thread_position_in_grid]]) {
    intersector<triangle_data> k;
    k.assume_geometry_type(geometry_type::triangle);
    auto hit = k.intersect(make(p), a);
    uint2 pair = uint2(~0u, 0);
    if (hit.type == intersection_type::triangle) {
        pair.x = hit.primitive_id;
        if (hit.primitive_data) pair.y = *reinterpret_cast<const device uint *>(hit.primitive_data);
    }
    out[p.y * 64 + p.x] = pair;
}
