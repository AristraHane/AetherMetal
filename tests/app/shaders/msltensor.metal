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
