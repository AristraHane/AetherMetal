// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
// A triangle that covers the left half of view 0 and the right half of view 1, amplified; what the views tell about themselves.
struct Seen {
    float4 p [[position]];
    float2 told;                    // the view and their count, by the vertex function
    uint layer [[render_target_array_index]];
    uint port [[viewport_array_index]];
};
vertex Seen vs_views(uint i [[vertex_id]], uint draw [[instance_id]], ushort view [[amplification_id]], ushort views [[amplification_count]]) {
    const float x = float(i & 1) + (view ? 0 : -1), y = i & 2 ? 1 : -1;
    return { float4(x, y, 0, 1), float2(view + 1, views), draw, 0 };
}
struct Bare { float4 p [[position]]; float2 told; };
vertex Bare vs_bare(uint i [[vertex_id]], ushort view [[amplification_id]], ushort views [[amplification_count]]) {
    const float x = float(i & 1) + (view ? 0 : -1), y = i & 2 ? 1 : -1;
    return { float4(x, y, 0, 1), float2(view + 1, views) };
}
fragment float4 fs_views(Bare in [[stage_in]], ushort view [[amplification_id]]) { return float4(in.told * .25f, (view + 1) * .25f, 1); }

// Where a pixel of a map's pass lies on the screen, and back.
struct Mapped { float4 p [[position]]; };
fragment float4 fs_mapped(Mapped in [[stage_in]], constant rasterization_rate_map_data &data [[buffer(0)]]) {
    rasterization_rate_map_decoder map(data);
    const float2 screen = map.map_physical_to_screen_coordinates(in.p.xy), back = map.map_screen_to_physical_coordinates(screen);
    return float4(screen / 255.f, length(back - in.p.xy), 1);
}
vertex Mapped vs_mapped(uint i [[vertex_id]]) { return { float4(i & 1 ? 3 : -1, i & 2 ? 3 : -1, 0, 1) }; }

// The samples of a pixel one by one: their depth.
kernel void depths(texture2d_ms<float> t [[texture(0)]], device float *o [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    for (uint i = 0; i < t.get_num_samples(); i++) o[(at.y * t.get_width() + at.x) * t.get_num_samples() + i] = t.read(at, i).x;
}
