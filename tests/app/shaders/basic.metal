// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
#include "shared.h"
using namespace metal;
struct V { float4 pos [[position]]; float4 color; float2 uv; };
vertex V vs_rect(uint v [[vertex_id]], uint i [[instance_id]], const device GRect *r [[buffer(0)]]) {
    const uint k[6] = { 0, 1, 2, 2, 1, 3 }; float2 c = float2(k[v % 6] & 1, k[v % 6] >> 1); float4 b = r[i].box; return { float4(mix(b.xy, b.zw, c), r[i].z, 1), r[i].color, c };
}
vertex V vs_pos(uint v [[vertex_id]], const device float4 *p [[buffer(0)]]) { return { p[v], float4(1), p[v].xy }; }
fragment float4 fs_color(V in [[stage_in]]) { return in.color; }
fragment float4 fs_uv(V in [[stage_in]]) { return float4(in.uv, 0, 1); }
struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment Two fs_two(V in [[stage_in]]) { return { in.color, 1 - in.color }; }

struct In { float3 pos [[attribute(0)]]; float4 color [[attribute(1)]]; float2 move [[attribute(2)]]; };
vertex V vs_fetch(In in [[stage_in]]) { return { float4(in.pos + float3(in.move, 0), 1), in.color, 0 }; }

struct Layered { float4 pos [[position]]; float4 color; uint layer [[render_target_array_index]]; };
vertex Layered vs_layer(uint v [[vertex_id]], uint i [[instance_id]], const device GRect *r [[buffer(0)]]) { const uint k[6] = { 0, 1, 2, 2, 1, 3 }; float2 c = float2(k[v] & 1, k[v] >> 1); return { float4(mix(r[i].box.xy, r[i].box.zw, c), 0, 1), r[i].color, i }; }
fragment float4 fs_layer(Layered in [[stage_in]]) { return in.color; }

fragment float4 fs_tex(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) { return t.sample(s, in.uv); }
fragment float4 fs_shadow(V in [[stage_in]], depth2d<float> t [[texture(0)]]) { constexpr sampler s(filter::nearest, compare_func::less); return float4(t.sample_compare(s, in.uv, 0.5), 0, 0, 1); }

constant uint kAdd [[function_constant(0)]]; constant bool kNeg [[function_constant(1)]];
kernel void square(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i * i + 7; }
kernel void constants(device int *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { int x = i + kAdd; o[i] = kNeg ? -x : x; }
kernel void copy(const device uint *a [[buffer(0)]], device uint *b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i] + 1; }
kernel void ids(device uint4 *o [[buffer(0)]], uint3 g [[thread_position_in_grid]], uint3 t [[threadgroup_position_in_grid]], uint3 l [[thread_position_in_threadgroup]], uint n [[thread_index_in_threadgroup]], uint3 s [[threads_per_threadgroup]], uint3 all [[threads_per_grid]]) { o[g.x + all.x * (g.y + all.y * g.z)] = uint4(t.x | t.y << 8 | t.z << 16, l.x | l.y << 8 | l.z << 16, n, s.x | s.y << 8 | s.z << 16); }
kernel void args_dispatch(device uint *o [[buffer(0)]]) { o[0] = 5; o[1] = 2; o[2] = 1; }
kernel void args_draw(device uint *o [[buffer(0)]]) { o[0] = 6; o[1] = 4; o[2] = 0; o[3] = 0; o[4] = 6; o[5] = 3; o[6] = 0; o[7] = 0; o[8] = 1; }       // draw, then drawIndexed (from its word 4)
kernel void average(texture2d_ms<float> t [[texture(0)]], texture2d<float, access::write> o [[texture(1)]], uint2 p [[thread_position_in_grid]]) { float4 c = 0; for (uint i = 0; i < t.get_num_samples(); i++) c += t.read(p, i); o.write(c / t.get_num_samples(), p); }
kernel void maths(const device float *a [[buffer(0)]], device float *o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float x = a[i]; device float *r = o + i * 16; r[0] = sin(x); r[1] = cos(x); r[2] = exp(x * .1f); r[3] = log(x + 40); r[4] = sqrt(x + 40); r[5] = pow(x + 40, 1.7f); r[6] = atan2(x, 3.f); r[7] = tanh(x * .1f); r[8] = floor(x); r[9] = fract(x); r[10] = rsqrt(x + 40); r[11] = float(half(x)); r[12] = fmod(x, 3.f); r[13] = rint(x); r[14] = float(popcount(uint(as_type<uint>(x)))); r[15] = float(clz(as_type<uint>(x) & 0xffffff));
}
kernel void integers(const device uint2 *a [[buffer(0)]], device ulong2 *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { uint2 p = a[i]; ulong x = (ulong(p.x) << 32) | p.y; o[i * 2] = ulong2(ulong(p.x) * p.y, x / (p.y | 1)); o[i * 2 + 1] = ulong2(mulhi(p.x, p.y) | ulong(extract_bits(p.x, 5, 11)) << 32, rotate(p.x, 7u) | ulong(ushort(p.x) + uchar(p.y)) << 32); }

// argument buffers
struct Args { texture2d<float> t [[id(0)]]; sampler s [[id(1)]]; const device float4 *add [[id(2)]]; float scale [[id(3)]]; device float4 *out [[id(4)]]; };
kernel void argbuf(const device Args &a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.out[i] = a.t.sample(a.s, float2((i % 4 + .5f) / 4, (i / 4 + .5f) / 4), level(0)) * a.scale + a.add[i]; }
struct Item { texture2d<float> t; const device float4 *b; };
kernel void bindless(const device Item *k [[buffer(0)]], device float4 *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = k[i].t.read(uint2(0)) + k[i].b[0]; }

// textures that are read and written
kernel void rw32(texture2d<uint, access::read_write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(t.read(p) * 3 + 1, p); }
kernel void rw8(texture2d<float, access::read_write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(1 - t.read(p), p); t.fence(); t.write(t.read(p) * .5f, p); }
kernel void tbuf(texture_buffer<float, access::read_write> t [[texture(0)]], uint p [[thread_position_in_grid]]) { t.write(t.read(p).yxwz, p); }
kernel void view3(texture3d<float> a [[texture(0)]], texturecube<float> c [[texture(1)]], texture2d_array<float> r [[texture(2)]], texture2d<float> m [[texture(3)]], device float4 *o [[buffer(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge); o[0] = a.sample(s, float3(.5)); const float3 d[6] = { { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 } };
    for (uint i = 0; i < 6; i++) o[1 + i] = c.sample(s, d[i]); for (uint i = 0; i < 3; i++) o[7 + i] = r.read(uint2(1), i); for (uint i = 0; i < 4; i++) o[10 + i] = m.read(uint2(0), i); o[14] = m.gather(s, float2(.25), int2(0), component::x); }
kernel void samplers(texture2d<float> t [[texture(0)]], sampler a [[sampler(0)]], sampler b [[sampler(1)]], sampler c [[sampler(2)]], sampler d [[sampler(3)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { float2 p = float2(i * .13f - .7f, i * .07f - .3f); o[i * 4] = t.sample(a, p, level(0)); o[i * 4 + 1] = t.sample(b, p, level(0)); o[i * 4 + 2] = t.sample(c, p, level(0)); o[i * 4 + 3] = t.sample(d, p, level(0)); }

kernel void region_args(device uint *a [[buffer(0)]]) {
    // Region and dispatch arguments follow a single word of padding.
    a[1] = 5; a[2] = 7; a[3] = 9;
    a[4] = 11; a[5] = 13; a[6] = 15;
    a[7] = 2; a[8] = 1; a[9] = 1;
}

kernel void region_info(device uint4 *out [[buffer(0)]], uint3 origin [[grid_origin]],
                        uint3 size [[grid_size]], uint i [[thread_position_in_grid]]) {
    out[2*i] = uint4(origin, i);
    out[2*i+1] = uint4(size, i);
}
