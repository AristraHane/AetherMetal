// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
constant int kSalt [[function_constant(0)]];
struct V { float4 pos [[position]]; float2 uv; };
vertex V vs_grid(uint v [[vertex_id]], constant uint2 &n [[buffer(0)]]) { uint q = v / 6; const uint k[6] = { 0, 1, 2, 2, 1, 3 }; uint c = k[v % 6]; float2 p = float2(q % n.x + (c & 1), q / n.x % n.y + (c >> 1)) / float2(n); return { float4(p * 2 - 1, .5f, 1), p }; }
vertex V vs_all(uint v [[vertex_id]]) { float2 p = float2(v & 1, v >> 1) * 2; return { float4(p * 2 - 1, .5f, 1), p }; }
fragment half4 fs_flat() { return half4(.2h, .4h, .6h, .5h); }
fragment half4 fs_tex(V in [[stage_in]], texture2d<half> t [[texture(0)]]) { constexpr sampler s(filter::linear, address::repeat); return t.sample(s, in.uv); }
// 256 multiply-adds of a float4: 2048 operations a thread and turn (the chain of clpeak, by any other name)
template <typename X, typename Y> static X chain(X x, X y, uint n) { for (uint j = 0; j < n; j++) { for (int i = 0; i < 16; i++) { x = fma(y, x, y); y = fma(x, y, x); x = fma(y, x, y); y = fma(x, y, x); x = fma(y, x, y); y = fma(x, y, x); x = fma(y, x, y); y = fma(x, y, x); x = fma(y, x, y); y = fma(x, y, x); x = fma(y, x, y); y = fma(x, y, x); x = fma(y, x, y); y = fma(x, y, x); x = fma(y, x, y); y = fma(x, y, x); } } return x + y; }
kernel void flops32(device float *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) { float4 r = chain<float4, float>(float4(i, i + 1, i + 2, i + 3) * 1e-9f, float4(1e-3f), n); if (r.x == 123.f) o[0] = r.y + r.z + r.w; }
kernel void flops16(device half *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) { half4 r = chain<half4, half>(half4(i & 7, 1, 2, 3) * 1e-3h, half4(1e-2h), n); if (r.x == 123.h) o[0] = r.y + r.z + r.w; }
kernel void ints32(device uint *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) { uint4 x = uint4(i, i + 1, i + 2, i + 3), y = x ^ 77; for (uint j = 0; j < n; j++) for (int k = 0; k < 64; k++) { x = x * y + 13; y = y * x + 17; } if (x.x == 12345) o[0] = x.y + y.z; }
kernel void copy(const device uint4 *a [[buffer(0)]], device uint4 *b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i]; }
kernel void sum(const device uint4 *a [[buffer(0)]], device uint4 *b [[buffer(1)]], uint i [[thread_position_in_grid]]) { uint4 s = 0; for (uint k = 0; k < 64; k++) s += a[i * 64 + k]; if (s.x == 0xdeadbeef && s.y == 0x12345) b[0] = s; }
kernel void salted(device float4 *o [[buffer(0)]], texture2d<float> t [[texture(0)]], uint i [[thread_position_in_grid]]) { constexpr sampler s(filter::linear); float4 c = 0; for (int k = 0; k < 8 + (kSalt & 3); k++) { c += t.sample(s, float2(k * .1f + i * .01f, .3f), level(0)); c = c.x > .5f ? sin(c * float(kSalt)) : sqrt(abs(c)) + cos(c.yzwx); } o[i] = c; }
// the same grid with nothing after it: only the vertex work counts
vertex void vs_none(uint v [[vertex_id]], constant uint2 &n [[buffer(0)]], device atomic_uint *o [[buffer(1)]]) { uint q = v / 6; const uint k[6] = { 0, 1, 2, 2, 1, 3 }; uint c = k[v % 6]; float2 p = float2(q % n.x + (c & 1), q / n.x % n.y + (c >> 1)) / float2(n); if (p.x > 2) atomic_fetch_add_explicit(o, 1u, memory_order_relaxed); }
