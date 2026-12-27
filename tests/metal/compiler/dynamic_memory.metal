// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

kernel void copy_bytes(device uchar *out [[buffer(0)]], const device uchar *in [[buffer(1)]],
                       constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memcpy(out + bounds.x, in + bounds.y, bounds.z);
}

kernel void copy_words(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                       constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memcpy(out + bounds.x, in + bounds.y, bounds.z);
}

kernel void fill_bytes(device uchar *out [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memset(out + bounds.x, bounds.w, bounds.z);
}

kernel void slide_bytes(device uchar *data [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memmove(data + bounds.x, data + bounds.y, bounds.z);
}

kernel void copy_halfwords(device ushort *out [[buffer(0)]], const device ushort *in [[buffer(1)]],
                           constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memcpy(out + bounds.x, in + bounds.y, bounds.z);
}

kernel void copy_const(device uchar *out [[buffer(0)]], constant uchar *in [[buffer(1)]],
                       constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memcpy(out + bounds.x, in + bounds.y, bounds.z);
}

kernel void copy_wide(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                      constant ulong4 &bounds [[buffer(2)]]) {
    __builtin_memcpy(out + bounds.x, in + bounds.y, bounds.z);
}

kernel void fill_words(device uint *out [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memset(out + bounds.x, bounds.w, bounds.z);
}

kernel void fill_halfwords(device ushort *out [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memset(out + bounds.x, bounds.w, bounds.z);
}

kernel void fixed_fill(device uint *out [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memset(out + bounds.x, bounds.w, 29);
}

kernel void slide_words(device uint *data [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memmove(data + bounds.x, data + bounds.y, bounds.z);
}

kernel void slide_halfwords(device ushort *data [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memmove(data + bounds.x, data + bounds.y, bounds.z);
}

kernel void slide_words_wide(device uint *data [[buffer(0)]], constant ulong4 &bounds [[buffer(2)]]) {
    __builtin_memmove(data + bounds.x, data + bounds.y, bounds.z);
}

kernel void slide_wide(device uchar *data [[buffer(0)]], constant ulong4 &bounds [[buffer(2)]]) {
    __builtin_memmove(data + bounds.x, data + bounds.y, bounds.z);
}

kernel void via_shared(device uchar *out [[buffer(0)]], const device uchar *in [[buffer(1)]],
                       constant uint4 &bounds [[buffer(2)]]) {
    threadgroup uchar tile[1024];
    uint count = min(bounds.z, 1024u);
    __builtin_memcpy(tile, in + bounds.y, count);
    if (count) tile[0] ^= uchar(bounds.w);
    __builtin_memcpy(out + bounds.x, tile, count);
}

kernel void via_private(device uchar *out [[buffer(0)]], const device uchar *in [[buffer(1)]],
                        constant uint4 &bounds [[buffer(2)]]) {
    uchar local[1024];
    uint count = min(bounds.z, 1024u);
    __builtin_memcpy(local, in + bounds.y, count);
    if (count) local[0] ^= uchar(bounds.w);
    __builtin_memcpy(out + bounds.x, local, count);
}

kernel void fixed_copy(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                       constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memcpy(out + bounds.x, in + bounds.y, 64);
}

kernel void fixed_move(device uint *data [[buffer(0)]], constant uint4 &bounds [[buffer(2)]]) {
    __builtin_memmove(data + bounds.x, data + bounds.y, 64);
}
