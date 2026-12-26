// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;

using Source = tensor<device const float, dextents<int, 2>, tensor_handle>;
using Target = tensor<device float, dextents<ushort, 2>, tensor_handle>;

kernel void tensor_rw(Source a [[buffer(0)]], Target b [[buffer(1)]], device uint *shape [[buffer(2)]],
                      uint2 p [[thread_position_in_grid]]) {
    if (is_null_tensor(a) || is_null_tensor(b)) return;
    if (p.x == 0 && p.y == 0) {
        shape[0] = a.get_extent(0);
        shape[1] = a.get_extent(1);
        shape[2] = a.get_stride(1);
        shape[3] = b.get_stride(1);
    }
    b[p.x, p.y] = a[p.x, p.y] * 3.0f + 2.0f;
}

kernel void tensor_inline_device(Source input [[buffer(0)]], device float *dst [[buffer(1)]],
                                 device int *shape [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    // Convert a shifted handle to a private descriptor. Slice the descriptor
    // again and keep the source's non-contiguous row stride in both views.
    auto first = input.slice<5, 4>(1, 1);
    tensor<device const float, dextents<int, 2>, tensor_inline> view(first);
    auto copy = view;
    auto second = copy.slice(1, 1);
    tensor<device float, dextents<ushort, 2>, tensor_inline> result(
        dst, dextents<ushort, 2>(6, 5), array<ushort, 2>{1, 11});
    auto part = result.slice<4, 3>(1, 1);
    part[p.x, p.y] = second[p.x, p.y] * 2.0f + float(p.x);
    if (p.x < 2 && !p.y) {
        shape[p.x] = second.get_extent(p.x);
        shape[p.x + 2] = second.get_stride(p.x);
        shape[p.x + 4] = part.get_stride(p.x);
        shape[p.x + 6] = is_null_tensor(second) || is_null_tensor(part);
    }
}

kernel void tensor_inline_local(device int *out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup half shared[32];
    tensor<threadgroup half, dextents<ushort, 2>, tensor_inline> tmp(shared, dextents<ushort, 2>(16, 2));
    int data[5];
    tensor<thread int, dextents<int, 1>, tensor_inline> own(data, dextents<int, 1>(5));
    for (uint j = 0; j < 5; ++j) own[j] = int(i * 32 + j);
    for (int j = 0; j < 2; ++j) tmp[i, j] = half(data[(i + j) % 5]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto second = tmp.slice(0, 1);
    out[i] = int(second[15-i, 0]) + own[(i+2) % 5];
}
