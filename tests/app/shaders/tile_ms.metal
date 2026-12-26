// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

vertex float4 tile_fullscreen(uint v [[vertex_id]]) {
    return float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1);
}
fragment float4 tile_seed(uint i [[sample_id]], float4 p [[position]]) {
    return float4(9 + i * 17, uint(p.x) % 127, uint(p.y) % 127, 255) / 255.f;
}

struct Color { float4 value [[color(0)]]; };
kernel void tile_samples(imageblock<Color, imageblock_layout_implicit> b, device uint4 *observed [[buffer(0)]],
                         ushort2 pos [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]]) {
    ushort samples = b.get_num_samples();
    ushort mask = 0;
    for (ushort i = 0; i < b.get_num_colors(pos); ++i) mask |= b.get_color_coverage_mask(pos, i);
    for (ushort i = 0; i < samples; ++i) {
        Color out = b.read(pos, i, imageblock_data_rate::sample);
        if (all(gid == 0)) observed[i] = uint4(round(out.value * 255.f));
        out.value.x = 1.f - out.value.x;
        out.value.y += float(gid.y % 17) / 255.f;
        out.value.w = float(mask) / 255.f;
        b.write(out, pos, i, imageblock_data_rate::sample);
    }
    b.write(Color{float4(23, 47, 69, 99) / 255.f}, pos, ushort(0xa5 & ((1 << samples) - 1)));
    if (all(gid == 0)) for (ushort i=0; i<samples; ++i)
        observed[8+i] = uint4(round(b.read(pos, i, imageblock_data_rate::sample).value * 255.f));
}

kernel void unpack_tile(texture2d_ms<float> image [[texture(0)]], device uchar4 *out [[buffer(0)]],
                        uint2 p [[thread_position_in_grid]]) {
    uint n = image.get_num_samples();
    for (uint i = 0; i < n; ++i) out[(p.y * image.get_width() + p.x) * n + i] = uchar4(round(image.read(p, i) * 255));
}

struct LayerCellVertex { float4 p [[position]]; uint layer [[render_target_array_index]]; };
vertex LayerCellVertex cells_v(uint v [[vertex_id]], uint layer [[instance_id]]) {
    return {float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1), layer};
}

struct CellMS { ushort value [[raster_order_group(0)]]; };
struct CellResult { CellMS cell [[imageblock_data]]; };

kernel void cells_init(imageblock<CellMS, imageblock_layout_explicit> b,
                       uint layer [[render_target_array_index]], ushort2 pos [[thread_position_in_threadgroup]]) {
    for (ushort i=0; i < b.get_num_samples(); ++i)
        b.data(pos, i, imageblock_data_rate::sample)->value = ushort(40 + i + 1000*layer);
    b.write(CellMS{ushort(300 + 1000*layer)}, pos, ushort(0x5 & ((1 << b.get_num_samples()) - 1)));
}

fragment CellResult cells_draw(CellMS old [[imageblock_data]], uint i [[sample_id]], uint layer [[render_target_array_index]]) {
    return {CellMS{ushort(old.value + 1 + 7*i + 100*layer)}};
}

kernel void cells_read(imageblock<CellMS, imageblock_layout_explicit> b, device uint *out [[buffer(0)]],
                       uint layer [[render_target_array_index]], uint2 groups [[threadgroups_per_grid]],
                       uint2 threads [[threads_per_grid]], ushort2 pos [[thread_position_in_threadgroup]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (any(groups != uint2(2, 2)) || any(threads != uint2(32, 32))) return;
    for (ushort i=0; i < b.get_num_samples(); ++i)
        out[((layer * 32 + gid.y) * 32 + gid.x) * b.get_num_samples() + i] = b.data(pos, i, imageblock_data_rate::sample)->value;
}

struct TilePlanes {
    float4 rgba [[color(0)]];
    uint raw [[color(2)]];
    int signedRaw [[color(7)]];
};

fragment TilePlanes tile_planes_start(float4 pos [[position]], uint i [[sample_id]]) {
    return { float4(0.f, 0.25f, 0.5f, 1.f), 0x88770000u + uint(pos.x) + i, -1000000 - int(pos.y) - int(i) };
}

kernel void tile_planes(imageblock<TilePlanes, imageblock_layout_implicit> block,
                        device int *initialSigned [[buffer(0)]], uint2 p [[thread_position_in_grid]],
                        ushort2 pos [[thread_position_in_threadgroup]]) {
    for (ushort i = 0; i < block.get_num_samples(); ++i) {
        TilePlanes c = block.read(pos, i, imageblock_data_rate::sample);
        c.rgba.r = float(i) / float(block.get_num_samples());
        c.rgba.gb = c.rgba.bg;
        c.raw += 30000;
        if (all(p == 0)) initialSigned[i] = c.signedRaw;
        c.signedRaw -= 800;
        block.write(c, pos, i, imageblock_data_rate::sample);
    }
}

kernel void read_planes(texture2d_ms<uint> u [[texture(0)]], texture2d_ms<int> s [[texture(1)]],
                        device uint2 *dst [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    uint n = u.get_num_samples();
    for (uint i = 0; i < n; ++i)
        dst[(p.y * u.get_width() + p.x) * n + i] = uint2(u.read(p,i).r, as_type<uint>(s.read(p,i).r));
}

kernel void tile_broadcast(imageblock<Color, imageblock_layout_implicit> b,
                           ushort2 pos [[thread_position_in_threadgroup]]) {
    float4 sum = 0.f;
    for (ushort i = 0; i < b.get_num_samples(); ++i)
        sum += b.read(pos, i, imageblock_data_rate::sample).value;
    float4 value = sum / float(b.get_num_samples());
    value.g += 0.125f;
    if (pos.y & 1) b.write(Color{value}, pos);
    else b.write(Color{value}, pos, ushort((1 << b.get_num_samples()) - 1));
}
