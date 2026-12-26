// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
#include "shared.h"
using namespace metal;
struct V { float4 pos [[position]]; float4 color; };
vertex V vs_rect(uint v [[vertex_id]], uint i [[instance_id]], const device GRect *r [[buffer(0)]]) { const uint k[6] = { 0, 1, 2, 2, 1, 3 }; float2 c = float2(k[v] & 1, k[v] >> 1); return { float4(mix(r[i].box.xy, r[i].box.zw, c), r[i].z, 1), r[i].color }; }
fragment float4 fs_color(V in [[stage_in]]) { return in.color; }
// programmable blending: what is there already comes in
fragment float4 fs_blend(V in [[stage_in]], float4 dst [[color(0)]]) { return float4(dst.b * .5f + in.color.r, dst.r, dst.g * in.color.g, 1); }
struct G { float4 out [[color(0)]]; float4 a [[color(1)]]; float d [[color(2)]]; };
fragment G fs_gbuffer(V in [[stage_in]], float4 out [[color(0)]]) { return { out, in.color, in.pos.x / 64 }; }
fragment float4 fs_resolve(V in [[stage_in]], G g) { return float4(g.a.rg, g.d, 1); }
// raster order groups: every draw makes x = 2x + bit, which only comes out when the draws of a pixel follow each other
fragment void fs_ordered(V in [[stage_in]], texture2d<uint, access::read_write> t [[texture(0), raster_order_group(0)]]) { uint2 p = uint2(in.pos.xy); t.write(t.read(p) * 2 + uint(in.color.r), p); }
struct Out { float4 c [[color(0)]]; };
// a tile function over the attachment itself
kernel void tile_implicit(imageblock<Out, imageblock_layout_implicit> b, ushort2 p [[thread_position_in_threadgroup]]) { Out o = b.read(p); o.c = float4(1 - o.c.rgb, 1); b.write(o, p); }
// a tile function that sums the tile in threadgroup memory
kernel void tile_average(imageblock<Out, imageblock_layout_implicit> b, threadgroup atomic_uint *s [[threadgroup(0)]], ushort2 p [[thread_position_in_threadgroup]], ushort2 n [[threads_per_threadgroup]], uint l [[thread_index_in_threadgroup]]) {
    if (l == 0) atomic_store_explicit(s, 0u, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup); Out o = b.read(p); atomic_fetch_add_explicit(s, uint(o.c.r * 255 + .5f), memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup); o.c = float4(float(atomic_load_explicit(s, memory_order_relaxed)) / (float(n.x) * n.y) / 255, 0, 0, 1); b.write(o, p); }
// explicit imageblock: fragments fill it, a tile function turns it into the attachment
struct Px { half4 sum [[raster_order_group(0)]]; ushort count [[raster_order_group(0)]]; };
struct Frag { Px p [[imageblock_data]]; };
fragment Frag fs_explicit(V in [[stage_in]], Px old [[imageblock_data]]) { Px n; n.sum = old.sum + half4(in.color); n.count = old.count + 1; return { n }; }
kernel void tile_clear(imageblock<Px, imageblock_layout_explicit> b, ushort2 p [[thread_position_in_threadgroup]]) { threadgroup_imageblock Px *x = b.data(p); x->sum = 0; x->count = 0; }
kernel void tile_explicit(imageblock<Px, imageblock_layout_explicit> b, texture2d<half, access::write> o [[texture(0)]], ushort2 p [[thread_position_in_threadgroup]], uint2 g [[thread_position_in_grid]]) { threadgroup_imageblock Px *x = b.data(p); if (g.x < o.get_width() && g.y < o.get_height()) o.write(half4(x->sum.rgb, x->count / 4.h), g); }
// imageblock of a compute pass
struct Cell { half4 v; };
kernel void kernel_block(imageblock<Cell, imageblock_layout_explicit> b, texture2d<half, access::write> o [[texture(0)]], ushort2 p [[thread_position_in_threadgroup]], ushort2 n [[threads_per_threadgroup]], uint2 g [[thread_position_in_grid]]) { b.data(p)->v = half4(p.x / 8.h, p.y / 8.h, 0, 1); threadgroup_barrier(mem_flags::mem_threadgroup_imageblock); o.write(half4(b.data(ushort2(n.x - 1 - p.x, p.y))->v), g); }
