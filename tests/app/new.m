// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// What came with Apple's own GPUs and later: tile memory, mesh shaders, ray tracing, Metal 4, and the system's libraries over Metal.
#import "gt.h"
#import <CoreImage/CoreImage.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalFX/MetalFX.h>
#define RGBA8 MTLPixelFormatRGBA8Unorm
static const MTLClearColor kBlack = {0, 0, 0, 1};
static GRect box(float x0, float y0, float x1, float y1, float r, float g, float b, float a) {
    GRect q = {.box = {x0, y0, x1, y1}, .color = {r, g, b, a}};
    return q;
}
static id<MTLTexture> priv(MTLPixelFormat f, int n) { return gt_target(f, n, n, 1, MTLStorageModePrivate); }
static void rects(id<MTLRenderCommandEncoder> e, const GRect *r, int n) {
    [e setVertexBytes:r length:n * sizeof *r atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:n];
}

T(framebuffer_fetch) {
    gt_family(MTLGPUFamilyApple1, @"programmable blending");
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"tile", @"vs_rect", @"fs_blend", RGBA8));
    id<MTLTexture> t = priv(RGBA8, 32);
    GRect r[3];
    float w[4] = {.1f, .6f, .8f, 1};
    for (int i = 0; i < 3; i++) {
        r[i] = box(-1, 1, 1, -1, .1f * (i + 1), .5f, 0, 1);
        float n[3] = {w[2] * .5f + r[i].color[0], w[0], w[1] * .5f};
        memcpy(w, n, 12);
    }
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, MTLClearColorMake(.1, .6, .8, 1))];
    [e setRenderPipelineState:k];
    rects(e, r, 3);
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 1024; i += 31)
        gt_px(q, 32, i % 32, i / 32, w, 2, @"after 3 overlapping draws in one call");
    return GT_PASS;
}
T(memoryless) { // a G-buffer that never reaches memory, read by the last draw of the pass
    gt_family(MTLGPUFamilyApple1, @"memoryless targets read in the pass");
    id<MTLTexture> t = priv(RGBA8, 64), a = gt_target(RGBA8, 64, 64, 1, MTLStorageModeMemoryless),
                   d = gt_target(MTLPixelFormatR32Float, 64, 64, 1, MTLStorageModeMemoryless);
    id<MTLRenderPipelineState> k[2];
    for (int i = 0; i < 2; i++) {
        MTLRenderPipelineDescriptor *p = gt_rpd(@"tile", @"vs_rect", i ? @"fs_resolve" : @"fs_gbuffer", RGBA8);
        p.colorAttachments[1].pixelFormat = RGBA8;
        p.colorAttachments[2].pixelFormat = MTLPixelFormatR32Float;
        k[i] = gt_rps(p);
    }
    MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
    for (int i = 1; i < 3; i++) {
        rp.colorAttachments[i].texture = i == 1 ? a : d;
        rp.colorAttachments[i].loadAction = MTLLoadActionClear;
        rp.colorAttachments[i].storeAction = MTLStoreActionDontCare;
    }
    GRect r[2] = {box(-1, 1, 0, -1, .2f, .4f, 0, 1), box(0, 1, 1, -1, .8f, .6f, 0, 1)}, all = box(-1, 1, 1, -1, 0, 0, 0, 0);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k[0]];
    rects(e, r, 2);
    [e setRenderPipelineState:k[1]];
    rects(e, &all, 1);
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int x = 0; x < 64; x += 3)
        gt_px(q, 64, x, 20, (float[]){x < 32 ? .2f : .8f, x < 32 ? .4f : .6f, (x + .5f) / 64, 1}, 1, @"pixel");
    return GT_PASS;
}
T(raster_order) {
    if (!gForce && !gDev.areRasterOrderGroupsSupported)
        gt_skip(@"areRasterOrderGroupsSupported is NO");
    enum { N = 31 };
    MTLRenderPipelineDescriptor *d = gt_rpd(@"tile", @"vs_rect", @"fs_ordered", MTLPixelFormatInvalid);
    d.rasterSampleCount = 1;
    id<MTLRenderPipelineState> k = gt_rps(d);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:128 height:128 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:td];
    uint32_t *z = calloc(128 * 128, 4);
    [t replaceRegion:MTLRegionMake2D(0, 0, 128, 128) mipmapLevel:0 withBytes:z bytesPerRow:512];
    free(z);
    GRect r[N];
    uint32_t w = 0;
    gt_seed(77);
    for (int i = 0; i < N; i++) {
        int bit = gt_rand() >> 13 & 1;
        r[i] = box(-1, 1, 1, -1, bit, 0, 0, 1);
        w = w * 2 + bit;
    }
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.renderTargetWidth = rp.renderTargetHeight = 128;
    rp.defaultRasterSampleCount = 1;
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setFragmentTexture:t atIndex:0];
    rects(e, r, N);
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    int bad = 0;
    for (int i = 0; i < 16384; i++)
        bad += ((uint32_t *)q.bytes)[i] != w;
    NEED(!bad, @"%d of 16384 pixels out of order (first %x, not %x)", bad, *(uint32_t *)q.bytes, w);
    SAY(@"31 overlapping draws");
    return GT_PASS;
}
static id<MTLRenderPipelineState> tilePipe(NSString *f, MTLPixelFormat pf, BOOL whole) {
    gt_can(gDev, @selector(newRenderPipelineStateWithTileDescriptor:options:reflection:error:));
    MTLTileRenderPipelineDescriptor *d = [MTLTileRenderPipelineDescriptor new];
    d.tileFunction = gt_fn(@"tile", f);
    d.rasterSampleCount = 1;
    if (pf)
        d.colorAttachments[0].pixelFormat = pf;
    d.threadgroupSizeMatchesTileSize = whole;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [gDev newRenderPipelineStateWithTileDescriptor:d options:0 reflection:nil error:&e];
    NEED(p, @"tile pipeline %@: %@", f, e.localizedDescription);
    return p;
}
#include "tile_ms.inc"
T(tile_shader) {
    gt_family(MTLGPUFamilyApple4, @"tile shaders");
    id<MTLRenderPipelineState> k = tilePipe(@"tile_implicit", RGBA8, YES), c = gt_rps(gt_rpd(@"tile", @"vs_rect", @"fs_color", RGBA8));
    id<MTLTexture> t = priv(RGBA8, 100);
    GRect r = box(-1, 1, 0, -1, .2f, .6f, 1, 1);
    MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
    rp.tileWidth = rp.tileHeight = 32;
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:c];
    rects(e, &r, 1);
    [e setRenderPipelineState:k];
    [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
    SAY(@"tiles of %lux%lu", (unsigned long)e.tileWidth, (unsigned long)e.tileHeight);
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 10000; i += 7)
        gt_px(q, 100, i % 100, i / 100, i % 100 < 50 ? (float[]){.8f, .4f, 0, 1} : (float[]){1, 1, 1, 1}, 1, @"inverted");
    return GT_PASS;
}
T(tile_memory) {
    gt_family(MTLGPUFamilyApple4, @"tile shaders");
    id<MTLRenderPipelineState> k = tilePipe(@"tile_average", RGBA8, YES), c = gt_rps(gt_rpd(@"tile", @"vs_rect", @"fs_color", RGBA8));
    id<MTLTexture> t = priv(RGBA8, 64);
    GRect r = box(-.75f, 1, 0, -1, 1, 0, 0, 1);
    MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
    rp.tileWidth = rp.tileHeight = 32;
    rp.threadgroupMemoryLength = 16;
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:c];
    rects(e, &r, 1);
    [e setRenderPipelineState:k];
    [e setThreadgroupMemoryLength:16 offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(32, 32, 1)];
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 4096; i += 13)
        gt_px(q, 64, i % 64, i / 64, i % 64 < 32 ? (float[]){.75f, 0, 0, 1} : (float[]){0, 0, 0, 1}, 1, @"mean of its tile");
    return GT_PASS;
}
T(imageblock) {
    gt_family(MTLGPUFamilyApple4, @"imageblocks");
    id<MTLRenderPipelineState> clear = tilePipe(@"tile_clear", 0, YES), out = tilePipe(@"tile_explicit", 0, YES);
    MTLRenderPipelineDescriptor *d = gt_rpd(@"tile", @"vs_rect", @"fs_explicit", MTLPixelFormatInvalid);
    d.rasterSampleCount = 1;
    id<MTLRenderPipelineState> k = gt_rps(d);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:64 height:64 mipmapped:NO];
    td.usage = MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:td];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.tileWidth = rp.tileHeight = 32;
    rp.renderTargetWidth = rp.renderTargetHeight = 64;
    rp.defaultRasterSampleCount = 1;
    rp.imageblockSampleLength = out.imageblockSampleLength;
    GRect r[4];
    for (int i = 0; i < 4; i++)
        r[i] = box(-1 + i * .5f, 1, 1, -1, .2f, .1f, 0, 1);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:clear];
    [e dispatchThreadsPerTile:MTLSizeMake(32, 32, 1)];
    [e setRenderPipelineState:k];
    rects(e, r, 4);
    [e setRenderPipelineState:out];
    [e setTileTexture:t atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(32, 32, 1)];
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 4096; i += 11) {
        int n = i % 64 / 16 + 1;
        gt_px(q, 64, i % 64, i / 64, (float[]){.2f * n, .1f * n, 0, n / 4.f}, 1, @"counted layers");
    }
    SAY(@"%lu bytes a sample, kept over 4 layers", (unsigned long)out.imageblockSampleLength);
    return GT_PASS;
}
T(imageblock_kernel) {
    gt_family(MTLGPUFamilyApple4, @"imageblocks");
    id<MTLComputePipelineState> k = gt_cps(@"tile", @"kernel_block");
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:32 height:32 mipmapped:NO];
    td.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:td];
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    gt_can(e, @selector(setImageblockWidth:height:));
    [e setComputePipelineState:k];
    [e setImageblockWidth:8 height:8];
    [e setTexture:t atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(4, 4, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 1024; i++)
        gt_px(q, 32, i % 32, i / 32, (float[]){(7 - i % 8) / 8.f, i / 32 % 8 / 8.f, 0, 1}, 1, @"pixel");
    return GT_PASS;
}

static GTStatus mesh(NSMutableString *v, BOOL object, BOOL indirect) {
    if (!gForce && ![gDev supportsFamily:MTLGPUFamilyApple7] && ![gDev supportsFamily:MTLGPUFamilyMac2] && ![gDev supportsFamily:MTLGPUFamilyMetal3])
        gt_skip(@"mesh shaders: families apple7, mac2, metal3 are not claimed");
    gt_can(gDev, @selector(newRenderPipelineStateWithMeshDescriptor:options:reflection:error:));
    MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
    if (object) {
        d.objectFunction = gt_fn(@"mesh", @"ob_grid");
        d.payloadMemoryLength = 512;
    }
    d.meshFunction = gt_fn(@"mesh", object ? @"ms_quad" : @"ms_alone");
    d.fragmentFunction = gt_fn(@"mesh", @"fs_mesh");
    d.colorAttachments[0].pixelFormat = RGBA8;
    NSError *er = nil;
    id<MTLRenderPipelineState> k = [gDev newRenderPipelineStateWithMeshDescriptor:d options:0 reflection:nil error:&er];
    NEED(k, @"mesh pipeline: %@", er.localizedDescription);
    id<MTLTexture> t = priv(RGBA8, 64);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
    gt_can(e, @selector(drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:));
    [e setRenderPipelineState:k];
    MTLSize one = MTLSizeMake(1, 1, 1), ob = object ? MTLSizeMake(16, 1, 1) : one, n = object ? one : MTLSizeMake(16, 1, 1);
    if (indirect) {
        uint32_t a[3] = {(uint32_t)n.width, 1, 1};
        [e drawMeshThreadgroupsWithIndirectBuffer:gt_buf(a, 12) indirectBufferOffset:0 threadsPerObjectThreadgroup:ob threadsPerMeshThreadgroup:one];
    } else
        [e drawMeshThreadgroups:n threadsPerObjectThreadgroup:ob threadsPerMeshThreadgroup:one];
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 256; i++) {
        int x = i % 16, y = 15 - i / 16, on = x % 4 < 2 && y % 4 < 2;
        gt_px(q, 64, x * 4 + 2, i / 16 * 4 + 2, on ? (float[]){x / 4 / 3.f, y / 4 / 3.f, .5f, 1} : (float[]){0, 0, 0, 1}, 1, @"pixel");
    }
    SAY(@"16 meshlets");
    return GT_PASS;
}
T(mesh_only) { return mesh(v, NO, NO); }
T(mesh_object) { return mesh(v, YES, NO); }
T(mesh_indirect) { return mesh(v, NO, YES); }

// ---- ray tracing ----
enum { R = 64, TRI = 200, MANY = 6000 };
static simd_float3 gTri[MANY * 3];
static int gCount = TRI; // the triangles of the last soup
static id<MTLBuffer> soupOf(int count, float size) {
    gt_seed(4242);
    gCount = count;
    id<MTLBuffer> b = gt_buf(NULL, count * 36);
    float *p = b.contents;
    for (int i = 0; i < count; i++) {
        float c[3] = {gt_randf() * 2 - 1, gt_randf() * 2 - 1, gt_randf() * 2 - 1};
        for (int k = 0; k < 9; k++)
            p[i * 9 + k] = c[k % 3] + (gt_randf() - .5f) * size;
        for (int k = 0; k < 3; k++)
            gTri[i * 3 + k] = simd_make_float3(p[i * 9 + k * 3], p[i * 9 + k * 3 + 1], p[i * 9 + k * 3 + 2]);
    }
    return b;
}
static id<MTLBuffer> soup(void) { return soupOf(TRI, .5f); }
static void rayOf(int x, int y, simd_float3 *o, simd_float3 *d) {
    *o = simd_make_float3((x + .5f) / 32 - 1, (y + .5f) / 32 - 1, -4);
    *d = simd_normalize(simd_make_float3(.05f, -.03f, 1));
}
static BOOL cut(simd_float3 o, simd_float3 d, const simd_float3 *t, float *at) {
    simd_float3 a = t[1] - t[0], b = t[2] - t[0], p = simd_cross(d, b);
    float det = simd_dot(a, p);
    if (fabsf(det) < 1e-9f)
        return NO;
    simd_float3 s = o - t[0];
    float u = simd_dot(s, p) / det;
    simd_float3 q = simd_cross(s, a);
    float w = simd_dot(d, q) / det;
    if (u < 0 || w < 0 || u + w > 1)
        return NO;
    *at = simd_dot(b, q) / det;
    return *at >= 0;
}
static id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor *d, int step) { // step 1: also compacted
    gt_can(gDev, @selector(accelerationStructureSizesWithDescriptor:));
    MTLAccelerationStructureSizes s = [gDev accelerationStructureSizesWithDescriptor:d];
    NEED(s.accelerationStructureSize, @"acceleration structure size 0");
    id<MTLAccelerationStructure> a = [gDev newAccelerationStructureWithSize:s.accelerationStructureSize];
    NEED(a, @"no acceleration structure of %lu bytes", (unsigned long)s.accelerationStructureSize);
    id<MTLBuffer> x = [gDev newBufferWithLength:MAX(s.buildScratchBufferSize, 16) options:MTLResourceStorageModePrivate], o = gt_buf(NULL, 16);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    gt_can(b, @selector(accelerationStructureCommandEncoder));
    id<MTLAccelerationStructureCommandEncoder> e = [b accelerationStructureCommandEncoder];
    NEED(e, @"no acceleration structure encoder");
    [e buildAccelerationStructure:a descriptor:d scratchBuffer:x scratchBufferOffset:0];
    if (step == 1)
        [e writeCompactedAccelerationStructureSize:a toBuffer:o offset:0];
    [e endEncoding];
    gt_run(b);
    if (step != 1)
        return a;
    uint32_t n = *(uint32_t *)o.contents;
    NEED(n > 0 && n <= s.accelerationStructureSize, @"compacted size %u of %lu", n, (unsigned long)s.accelerationStructureSize);
    id<MTLAccelerationStructure> c = [gDev newAccelerationStructureWithSize:n];
    b = [gQ commandBuffer];
    e = [b accelerationStructureCommandEncoder];
    [e copyAndCompactAccelerationStructure:a toAccelerationStructure:c];
    [e endEncoding];
    gt_run(b);
    return c;
}
static MTLPrimitiveAccelerationStructureDescriptor *triangles(id<MTLBuffer> vb) {
    MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = vb;
    g.vertexStride = 12;
    g.triangleCount = gCount;
    g.vertexFormat = MTLAttributeFormatFloat3;
    g.opaque = YES;
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ g ];
    return d;
}
static NSData *shoot(id<MTLComputePipelineState> k, id<MTLAccelerationStructure> a, NSArray *also, id<MTLIntersectionFunctionTable> ft) {
    id<MTLBuffer> o = gt_buf(NULL, R * R * sizeof(Hit));
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    gt_can(e, @selector(setAccelerationStructure:atBufferIndex:));
    [e setComputePipelineState:k];
    [e setAccelerationStructure:a atBufferIndex:0];
    [e setBuffer:o offset:0 atIndex:1];
    if (ft)
        [e setIntersectionFunctionTable:ft atBufferIndex:2];
    for (id r in also)
        [e useResource:r usage:MTLResourceUsageRead];
    [e dispatchThreads:MTLSizeMake(R, R, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    gt_run(b);
    return [NSData dataWithBytes:o.contents length:o.length];
}
static int judge(NSData *d, int inst, const simd_float4x4 *m,
                 NSString *what) { // against every triangle on the CPU; rays that touch an edge may differ
    const Hit *h = d.bytes;
    int hits = 0, bad = 0;
    NSString *first = nil;
    for (int i = 0; i < R * R; i++) {
        simd_float3 o, r;
        rayOf(i % R, i / R, &o, &r);
        float best = 1e9;
        uint32_t bp = ~0u, bi = 0;
        for (int n = 0; n < MAX(1, inst); n++)
            for (int t = 0; t < gCount; t++) {
                simd_float3 q[3];
                for (int k = 0; k < 3; k++) {
                    simd_float3 p = gTri[t * 3 + k];
                    q[k] = m ? simd_mul(m[n], simd_make_float4(p, 1)).xyz : p;
                }
                float at;
                if (cut(o, r, q, &at) && at < best) {
                    best = at;
                    bp = t;
                    bi = n;
                }
            }
        hits += bp != ~0u;
        BOOL ok = h[i].prim == bp && h[i].inst == bi && (bp == ~0u || fabsf(h[i].dist - best) < 1e-3);
        if (!ok && bad++ == 0)
            first = F(@"ray %d: %u.%u at %g, not %u.%u at %g", i, h[i].inst, h[i].prim, h[i].dist, bi, bp, best == 1e9f ? 0 : best);
    }
    NEED(bad <= 3, @"%@: %d of %d rays wrong; %@", what, bad, R * R, first);
    return hits;
}
static void rt(void) {
    if (!gForce && !([gDev respondsToSelector:@selector(supportsRaytracing)] && gDev.supportsRaytracing))
        gt_skip(@"supportsRaytracing is NO");
}
T(ray_triangles) {
    rt();
    MTLPrimitiveAccelerationStructureDescriptor *d = triangles(soup());
    id<MTLAccelerationStructure> a = build(d, 0), c = build(d, 1);
    id<MTLComputePipelineState> k = gt_cps(@"rt", @"trace");
    int n = judge(shoot(k, a, nil, nil), 0, NULL, @"built");
    judge(shoot(k, c, nil, nil), 0, NULL, @"compacted");
    NSData *any = shoot(gt_cps(@"rt", @"trace_any"), a, nil, nil);
    int m = 0;
    for (int i = 0; i < R * R; i++)
        m += ((Hit *)any.bytes)[i].prim;
    NEED(abs(m - n) <= 3, @"any-hit %d, nearest %d", m, n);
    SAY(@"%d triangles, %d of %d rays hit; %lu bytes, compacted %lu", TRI, n, R * R, (unsigned long)a.size, (unsigned long)c.size);
    return GT_PASS;
}
T(ray_many) { // more leaves than one workgroup of the builders takes, by the slow and the fast one
    rt();
    NSMutableString *hits = [NSMutableString string];
    const int counts[] = {700, 1500, MANY};
    id<MTLComputePipelineState> k = gt_cps(@"rt", @"trace");
    for (int i = 0; i < 3; i++)
        for (int fast = 0; fast < 2; fast++) {
            MTLPrimitiveAccelerationStructureDescriptor *d = triangles(soupOf(counts[i], .1f));
            d.usage = fast ? MTLAccelerationStructureUsagePreferFastBuild : MTLAccelerationStructureUsageNone;
            [hits appendFormat:@" %d%s: %d", counts[i], fast ? " fast" : "",
                               judge(shoot(k, build(d, 0), nil, nil), 0, NULL, F(@"%d triangles%s", counts[i], fast ? ", fast build" : ""))];
        }
    SAY(@"hits of%@", hits);
    return GT_PASS;
}
T(ray_query) {
    rt();
    id<MTLAccelerationStructure> a = build(triangles(soup()), 0);
    int n = judge(shoot(gt_cps(@"rt", @"trace_query"), a, nil, nil), 0, NULL, @"intersection_query");
    SAY(@"%d hits", n);
    return GT_PASS;
}
T(ray_refit) {
    rt();
    id<MTLBuffer> vb = soup();
    MTLPrimitiveAccelerationStructureDescriptor *d = triangles(vb);
    d.usage = MTLAccelerationStructureUsageRefit;
    id<MTLAccelerationStructure> a = build(d, 0);
    float *p = vb.contents;
    for (int i = 0; i < TRI * 3; i++) {
        p[i * 3] *= -.8f;
        p[i * 3 + 1] += .1f;
        gTri[i] = simd_make_float3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
    }
    MTLAccelerationStructureSizes s = [gDev accelerationStructureSizesWithDescriptor:d];
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [b accelerationStructureCommandEncoder];
    [e refitAccelerationStructure:a
                       descriptor:d
                      destination:a
                    scratchBuffer:[gDev newBufferWithLength:MAX(16, s.refitScratchBufferSize) options:MTLResourceStorageModePrivate]
              scratchBufferOffset:0];
    [e endEncoding];
    gt_run(b);
    int n = judge(shoot(gt_cps(@"rt", @"trace"), a, nil, nil), 0, NULL, @"refitted");
    SAY(@"%d hits after the vertices moved", n);
    return GT_PASS;
}
T(ray_instances) {
    rt();
    enum { N = 6 };
    id<MTLAccelerationStructure> a = build(triangles(soup()), 0);
    simd_float4x4 m[N];
    id<MTLBuffer> ib = gt_buf(NULL, N * sizeof(MTLAccelerationStructureInstanceDescriptor));
    MTLAccelerationStructureInstanceDescriptor *p = ib.contents;
    for (int i = 0; i < N; i++) {
        float c = cosf(i) * .4f, s = sinf(i) * .4f;
        m[i] = (simd_float4x4){{{c, s, 0, 0}, {-s, c, 0, 0}, {0, 0, .5f, 0}, {(i % 3 - 1) * .6f, (i / 3 - .5f) * .8f, i * .1f, 1}}};
        for (int k = 0; k < 4; k++)
            p[i].transformationMatrix.columns[k] = MTLPackedFloat3Make(m[i].columns[k].x, m[i].columns[k].y, m[i].columns[k].z);
        p[i].mask = 0xff;
        p[i].options = MTLAccelerationStructureInstanceOptionOpaque;
        p[i].accelerationStructureIndex = 0;
    }
    MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
    d.instancedAccelerationStructures = @[ a ];
    d.instanceCount = N;
    d.instanceDescriptorBuffer = ib;
    id<MTLAccelerationStructure> t = build(d, 0);
    int n = judge(shoot(gt_cps(@"rt", @"trace_inst"), t, @[ a ], nil), N, m, @"instances");
    SAY(@"6 instances, %d hits", n);
    return GT_PASS;
}
T(ray_boxes) { // spheres by an intersection function
    rt();
    enum { N = 20 };
    simd_float4 s[N];
    float bb[N][6];
    gt_seed(5);
    for (int i = 0; i < N; i++) {
        s[i] = simd_make_float4(gt_randf() * 2 - 1, gt_randf() * 2 - 1, gt_randf() * 2 - 1, .1f + gt_randf() * .2f);
        for (int k = 0; k < 3; k++) {
            bb[i][k] = s[i][k] - s[i].w;
            bb[i][k + 3] = s[i][k] + s[i].w;
        }
    }
    MTLAccelerationStructureBoundingBoxGeometryDescriptor *g = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
    g.boundingBoxBuffer = gt_buf(bb, sizeof bb);
    g.boundingBoxCount = N;
    g.boundingBoxStride = 24;
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ g ];
    id<MTLAccelerationStructure> a = build(d, 0);
    id<MTLFunction> f = gt_fn(@"rt", @"sphere");
    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = gt_fn(@"rt", @"trace_box");
    pd.linkedFunctions = [MTLLinkedFunctions new];
    pd.linkedFunctions.functions = @[ f ];
    NSError *er = nil;
    id<MTLComputePipelineState> k = [gDev newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&er];
    NEED(k, @"pipeline: %@", er.localizedDescription);
    MTLIntersectionFunctionTableDescriptor *td = [MTLIntersectionFunctionTableDescriptor new];
    td.functionCount = 1;
    id<MTLIntersectionFunctionTable> ft = [k newIntersectionFunctionTableWithDescriptor:td];
    NEED(ft, @"no table");
    id<MTLBuffer> sb = gt_buf(s, sizeof s);
    [ft setFunction:[k functionHandleWithFunction:f] atIndex:0];
    [ft setBuffer:sb offset:0 atIndex:0];
    NSData *r = shoot(k, a, @[ sb ], ft);
    const Hit *h = r.bytes;
    int bad = 0, hits = 0;
    for (int i = 0; i < R * R; i++) {
        simd_float3 o, w;
        rayOf(i % R, i / R, &o, &w);
        float best = 1e9;
        uint32_t bp = ~0u;
        for (int n = 0; n < N; n++) {
            simd_float3 q = o - s[n].xyz;
            float b = simd_dot(q, w), c = simd_dot(q, q) - s[n].w * s[n].w, e = b * b - c;
            if (e >= 0 && -b - sqrtf(e) < best) {
                best = -b - sqrtf(e);
                bp = n;
            }
        }
        hits += bp != ~0u;
        bad += h[i].prim != bp || (bp != ~0u && fabsf(h[i].dist - best) > 2e-3);
    }
    NEED(bad <= 4, @"%d of 4096 rays wrong", bad);
    SAY(@"20 spheres, %d hits", hits);
    return GT_PASS;
}
T(ray_render) {
    rt();
    if (!gForce && !gDev.supportsRaytracingFromRender)
        gt_skip(@"supportsRaytracingFromRender is NO");
    id<MTLAccelerationStructure> a = build(triangles(soup()), 0);
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"rt", @"vs_all", @"fs_trace", RGBA8));
    id<MTLTexture> t = priv(RGBA8, R);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
    [e setRenderPipelineState:k];
    [e setFragmentAccelerationStructure:a atBufferIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    const uint8_t *p = q.bytes;
    Hit h[R * R];
    memset(h, 0, sizeof h);
    int bad = 0;
    for (int i = 0; i < R * R; i++) {
        simd_float3 o, r;
        rayOf(i % R, i / R, &o, &r);
        float best = 1e9, at;
        int bp = -1;
        for (int n = 0; n < TRI; n++)
            if (cut(o, r, gTri + n * 3, &at) && at < best) {
                best = at;
                bp = n;
            }
        bad += bp < 0 ? p[i * 4] != 0 : p[i * 4] != 255 || p[i * 4 + 1] != bp;
    }
    NEED(bad <= 3, @"%d of 4096 pixels wrong", bad);
    return GT_PASS;
}

// ---- Metal 4 ----
API_AVAILABLE(ios(26.0), macos(26.0)) static void run4(id<MTL4CommandQueue> q, id<MTL4CommandBuffer> b) {
    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    __block NSError *er = nil;
    MTL4CommitOptions *o = [MTL4CommitOptions new];
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
      er = f.error;
      dispatch_semaphore_signal(s);
    }];
    [q commit:&b count:1 options:o];
    NEED(!dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no feedback in 10 s");
    NEED(!er, @"commit: %@", er.localizedDescription);
}
static GTStatus metal4(NSMutableString *v, int what) {
    if (@available(iOS 26, macOS 26, *)) {
        if (!gTry && !gForce && ![gDev supportsFamily:MTLGPUFamilyMetal4])
            gt_skip(@"family metal4 is not claimed");
        gt_can(gDev, @selector(newMTL4CommandQueue));
        NSError *er = nil;
        id<MTL4CommandQueue> q = [gDev newMTL4CommandQueue];
        NEED(q, @"no queue");
        id<MTL4CommandAllocator> al = [gDev newCommandAllocator];
        NEED(al, @"no allocator");
        id<MTL4CommandBuffer> b = [gDev newCommandBuffer];
        NEED(b, @"no command buffer");
        id<MTL4Compiler> cc = [gDev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&er];
        NEED(cc, @"no compiler: %@", er.localizedDescription);
        MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 4;
        ad.maxTextureBindCount = 4;
        id<MTL4ArgumentTable> at = [gDev newArgumentTableWithDescriptor:ad error:&er];
        NEED(at, @"no argument table: %@", er.localizedDescription);
        id<MTLResidencySet> rs = [gDev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&er];
        NEED(rs, @"no residency set");
        MTL4LibraryFunctionDescriptor * (^fn)(NSString *, NSString *) = ^(NSString *l, NSString *n) {
          MTL4LibraryFunctionDescriptor *f = [MTL4LibraryFunctionDescriptor new];
          f.library = gt_lib(l);
          f.name = n;
          return f;
        };
        if (what == 0) {
            MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = fn(@"basic", @"square");
            id<MTLComputePipelineState> k = [cc newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&er];
            NEED(k, @"pipeline: %@", er.localizedDescription);
            pd.computeFunctionDescriptor = fn(@"basic", @"copy");
            id<MTLComputePipelineState> c = [cc newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&er];
            NEED(c, @"pipeline: %@", er.localizedDescription);
            id<MTLBuffer> x = gt_buf(NULL, 4096), y = gt_buf(NULL, 4096), z = gt_buf(NULL, 4096);
            for (id r in @[ x, y, z ])
                [rs addAllocation:r];
            [rs commit];
            [q addResidencySet:rs];
            [b beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> e = [b computeCommandEncoder];
            [e setArgumentTable:at];
            [at setAddress:x.gpuAddress atIndex:0];
            [e setComputePipelineState:k];
            [e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            [at setAddress:y.gpuAddress atIndex:1];
            [e setComputePipelineState:c];
            [e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
            [e copyFromBuffer:y sourceOffset:0 toBuffer:z destinationOffset:0 size:4096];
            [e endEncoding];
            [b endCommandBuffer];
            run4(q, b);
            for (uint32_t i = 0; i < 1024; i++)
                NEED(((uint32_t *)z.contents)[i] == i * i + 8, @"[%u] %u", i, ((uint32_t *)z.contents)[i]);
            SAY(@"argument table, barriers, copy, feedback");
            return GT_PASS;
        }
        MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
        pd.vertexFunctionDescriptor = fn(@"basic", @"vs_rect");
        pd.fragmentFunctionDescriptor = fn(@"basic", @"fs_color");
        pd.colorAttachments[0].pixelFormat = RGBA8;
        id<MTLRenderPipelineState> k = [cc newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&er];
        NEED(k, @"pipeline: %@", er.localizedDescription);
        GRect r = box(-1, 1, 0, -1, .2f, .4f, .6f, 1);
        id<MTLBuffer> rb = gt_buf(&r, sizeof r), o = gt_buf(NULL, 32 * 256);
        id<MTLTexture> t = priv(RGBA8, 32);
        for (id x in @[ rb, o, t ])
            [rs addAllocation:x];
        [rs commit];
        [q addResidencySet:rs];
        MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
        rp.colorAttachments[0].texture = t;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = kBlack;
        [b beginCommandBufferWithAllocator:al];
        id<MTL4RenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:k];
        [at setAddress:rb.gpuAddress atIndex:0];
        [e setArgumentTable:at atStages:MTLRenderStageVertex];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:1];
        [e endEncoding];
        id<MTL4ComputeCommandEncoder> c = [b computeCommandEncoder];
        [c barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [c copyFromTexture:t
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(32, 32, 1)
                            toBuffer:o
                   destinationOffset:0
              destinationBytesPerRow:256
            destinationBytesPerImage:8192];
        [c endEncoding];
        [b endCommandBuffer];
        run4(q, b);
        for (int x = 0; x < 32; x++)
            gt_px([NSData dataWithBytesNoCopy:o.contents length:8192 freeWhenDone:NO], 64, x, 9,
                  x < 16 ? (float[]){.2f, .4f, .6f, 1} : (float[]){0, 0, 0, 1}, 1, @"pixel");
        SAY(@"render pass, then a copy behind a queue barrier");
        return GT_PASS;
    }
    gt_skip(@"needs iOS 26");
}
#include "metal4.inc"
#include "metal4_render.inc"
#include "metal4compiler.inc"
#include "metal4_sparse.inc"
#include "metal4_views.inc"
#include "metal4_archive.inc"
#include "metal4_msltensor.inc"
#include "metal4_ml.inc"
#include "metal4_tensor.inc"
T(m4_compute) { return metal4(v, 0); }
T(m4_render) { return metal4(v, 1); }

#include "metal4_serialization.inc"
#include "metal4_tools.inc"

static GTStatus ray4(NSMutableString *v, BOOL archive) {
    Test4 t = start4();
    rt();
    id<MTLBuffer> vertices = soup();
    MTL4AccelerationStructureTriangleGeometryDescriptor *g = [MTL4AccelerationStructureTriangleGeometryDescriptor new];
    g.vertexBuffer = MTL4BufferRangeMake(vertices.gpuAddress, vertices.length);
    g.vertexStride = 12;
    g.vertexFormat = MTLAttributeFormatFloat3;
    g.triangleCount = TRI;
    g.opaque = YES;
    MTL4PrimitiveAccelerationStructureDescriptor *primitives = [MTL4PrimitiveAccelerationStructureDescriptor new];
    primitives.usage = MTLAccelerationStructureUsageRefit;
    id<MTLBuffer> payload = gt_buf(NULL, 3 * TRI * 8);
    for (int i = 0; i < TRI * 3; i++)
        ((uint32_t *)payload.contents)[2 * i] = 7001 + i;
    g.primitiveDataElementSize = 4;
    g.primitiveDataStride = 8;
    g.primitiveDataBuffer = MTL4BufferRangeMake(payload.gpuAddress, TRI * 8);
    primitives.geometryDescriptors = @[ g ];
    MTLAccelerationStructureSizes ps = [gDev accelerationStructureSizesWithDescriptor:primitives];
    NEED(ps.accelerationStructureSize, @"empty Metal 4 triangle structure");
    id<MTLAccelerationStructure> bottom = [gDev newAccelerationStructureWithSize:ps.accelerationStructureSize];
    NEED(bottom, @"no triangle structure");

    enum { N = 2 };
    simd_float4x4 transforms[N];
    id<MTLBuffer> rows = gt_buf(NULL, N * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor));
    MTLIndirectAccelerationStructureInstanceDescriptor *row = rows.contents;
    for (int i = 0; i < N; i++) {
        transforms[i] = matrix_identity_float4x4;
        transforms[i].columns[0].x = .45f;
        transforms[i].columns[3].x = i - .5f;
        for (int k = 0; k < 4; k++) {
            simd_float4 col = transforms[i].columns[k];
            row[i].transformationMatrix.columns[k] = MTLPackedFloat3Make(col.x, col.y, col.z);
        }
        row[i].mask = 0xff;
        row[i].options = MTLAccelerationStructureInstanceOptionOpaque;
        row[i].accelerationStructureID = bottom.gpuResourceID;
        row[i].userID = 97001 + i;
    }
    MTL4InstanceAccelerationStructureDescriptor *instances = [MTL4InstanceAccelerationStructureDescriptor new];
    instances.instanceDescriptorBuffer = MTL4BufferRangeMake(rows.gpuAddress, rows.length);
    instances.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    instances.instanceCount = N;
    MTLAccelerationStructureSizes ts = [gDev accelerationStructureSizesWithDescriptor:instances];
    NEED(ts.accelerationStructureSize, @"empty Metal 4 instance structure");
    id<MTLAccelerationStructure> top = [gDev newAccelerationStructureWithSize:ts.accelerationStructureSize];
    id<MTLBuffer> scratch = [gDev newBufferWithLength:MAX(16, MAX(ps.buildScratchBufferSize, ts.buildScratchBufferSize))
                                              options:MTLResourceStorageModePrivate];
    NEED(top && scratch, @"no instances or scratch buffer");
    MTL4BufferRange work = MTL4BufferRangeMake(scratch.gpuAddress, scratch.length);
    id<MTLBuffer> compact = gt_buf(NULL, 16), output = gt_buf(NULL, R * R * sizeof(Hit));
    memset(compact.contents, 0xff, 16);
    MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fn4(@"rt", @"trace_inst");
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [t.compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&error];
    NEED(pipeline, @"ray pipeline: %@", error);
    id<MTLAccelerationStructure> clone = [gDev newAccelerationStructureWithSize:ps.accelerationStructureSize];
    id<MTLBuffer> values = gt_buf(NULL, 3 * R * R * 8);
    pd.computeFunctionDescriptor = fn4(@"rt", @"trace_data");
    id<MTLComputePipelineState> inspect = [t.compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&error];
    NEED(inspect && clone, @"no payload inspection pipeline or clone %@", error);
    begin4(&t, @[ vertices, rows, bottom, top, scratch, compact, output, payload, clone, values ]);
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e buildAccelerationStructure:bottom descriptor:primitives scratchBuffer:work];
    [e barrierAfterEncoderStages:MTLStageAccelerationStructure
             beforeEncoderStages:MTLStageAccelerationStructure
               visibilityOptions:MTL4VisibilityOptionDevice];
    [e writeCompactedAccelerationStructureSize:bottom toBuffer:MTL4BufferRangeMake(compact.gpuAddress + 8, 8)];
    [e buildAccelerationStructure:top descriptor:instances scratchBuffer:work];
    if (archive) {
        [e endEncoding];
        [t.buffer endCommandBuffer];
        run4(t.queue, t.buffer);
        id<MTLAccelerationStructure> restored = [gDev newAccelerationStructureWithSize:bottom.size];
        id<MTLAccelerationStructure> scene = [gDev newAccelerationStructureWithSize:top.size];
        NEED(restored && scene, @"no room for restored BVHs");
        store4(&t, bottom, top, restored, scene, clone, v);
        bottom = restored;
        top = scene;
        [t.allocator reset];
        [t.buffer beginCommandBufferWithAllocator:t.allocator];
        e = [t.buffer computeCommandEncoder];
    }
    [e barrierAfterEncoderStages:MTLStageAccelerationStructure beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [e setComputePipelineState:pipeline];
    [e setArgumentTable:t.table];
    [t.table setResource:top.gpuResourceID atBufferIndex:0];
    [t.table setAddress:output.gpuAddress atIndex:1];
    [e dispatchThreads:MTLSizeMake(R, R, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    // The validation layer still requires a valid vertex buffer for a payload-only refit.
    [e setComputePipelineState:inspect];
    for (int pass = 0; pass < 3; pass++) {
        if (pass != 2) {
            [e barrierAfterEncoderStages:MTLStageDispatch | MTLStageAccelerationStructure
                     beforeEncoderStages:MTLStageAccelerationStructure
                       visibilityOptions:MTL4VisibilityOptionDevice];
            g.primitiveDataBuffer = MTL4BufferRangeMake(payload.gpuAddress + (pass + 1) * TRI * 8, TRI * 8);
            [e refitAccelerationStructure:pass ? clone : bottom
                               descriptor:primitives
                              destination:pass ? nil : clone
                            scratchBuffer:work
                                  options:MTLAccelerationStructureRefitOptionPerPrimitiveData];
            [e barrierAfterEncoderStages:MTLStageAccelerationStructure
                     beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [t.table setResource:(pass == 2 ? bottom : clone).gpuResourceID atBufferIndex:0];
        [t.table setAddress:values.gpuAddress + pass * R * R * 8 atIndex:1];
        [e dispatchThreads:MTLSizeMake(R, R, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    const uint64_t *n = compact.contents;
    NEED(n[0] == UINT64_MAX && n[1] && n[1] <= ps.accelerationStructureSize, @"64-bit compacted size %llu", n[1]);
    int hits = judge([NSData dataWithBytes:output.contents length:output.length], N, transforms, @"Metal 4 instances");
    SAY(@"%d triangles, %d instances, %d hits, compacted %llu bytes", TRI, N, hits, n[1]);
    const uint32_t *pairs = values.contents;
    int checked = 0;
    for (int i = 0; i < R * R; i++) {
        uint32_t primitive = pairs[2 * i + 4 * R * R];
        if (primitive != UINT32_MAX)
            checked++;
        for (int pass = 0; pass < 3; pass++) {
            const uint32_t *pair = pairs + 2 * (pass * R * R + i);
            uint32_t want = primitive == UINT32_MAX ? 0 : 7001 + primitive + ((pass + 1) % 3) * TRI;
            NEED(pair[0] == primitive && pair[1] == want, @"refit pass %d ray %d, got %u/%u expected %u/%u", pass, i, pair[0], pair[1], primitive,
                 want);
        }
    }
    NEED(checked, @"no payload hits");
    SAY(@", %d hits verified after clone and in-place payload refits", checked);
    return GT_PASS;
}

T(m4_ray) { return ray4(v, NO); }
#if TARGET_OS_IOS
T(m4_serialization) {
    if (!gTry)
        gt_skip(@"requires the embedded driver archive format");
    return ray4(v, YES);
}
#endif

// ---- the system's libraries ----
T(mps) {
    if (!MPSSupportsMTLDevice(gDev))
        gt_skip(@"MPSSupportsMTLDevice is NO");
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:33 height:33 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> a = [gDev newTextureWithDescriptor:d], o = [gDev newTextureWithDescriptor:d];
    float x[33 * 33] = {0};
    x[16 * 33 + 16] = 1;
    [a replaceRegion:MTLRegionMake2D(0, 0, 33, 33) mipmapLevel:0 withBytes:x bytesPerRow:132];
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    [[[MPSImageGaussianBlur alloc] initWithDevice:gDev sigma:2] encodeToCommandBuffer:b sourceTexture:a destinationTexture:o];
    gt_run(b);
    NSData *r = gt_read(o, 4);
    const float *p = r.bytes;
    double s = 0;
    for (int i = 0; i < 1089; i++)
        s += p[i];
    float mid = p[16 * 33 + 16], two = p[16 * 33 + 18];
    NEED(fabs(s - 1) < .01 && fabsf(two / mid - .6065f) < .05 && mid > .035 && mid < .045, @"sum %g, middle %g, at sigma %g", s, mid, two / mid);
    float m[2][16];
    for (int i = 0; i < 16; i++) {
        m[0][i] = i;
        m[1][i] = i == 0 || i == 5 || i == 10 || i == 15 ? 2 : 0;
    }
    MPSMatrixDescriptor *md = [MPSMatrixDescriptor matrixDescriptorWithRows:4 columns:4 rowBytes:16 dataType:MPSDataTypeFloat32];
    id<MTLBuffer> c = gt_buf(NULL, 64);
    b = [gQ commandBuffer];
    [[[MPSMatrixMultiplication alloc] initWithDevice:gDev resultRows:4 resultColumns:4
                                     interiorColumns:4] encodeToCommandBuffer:b
                                                                   leftMatrix:[[MPSMatrix alloc] initWithBuffer:gt_buf(m[0], 64) descriptor:md]
                                                                  rightMatrix:[[MPSMatrix alloc] initWithBuffer:gt_buf(m[1], 64) descriptor:md]
                                                                 resultMatrix:[[MPSMatrix alloc] initWithBuffer:c descriptor:md]];
    gt_run(b);
    for (int i = 0; i < 16; i++)
        NEED(((float *)c.contents)[i] == i * 2, @"matrix [%d] %g", i, ((float *)c.contents)[i]);
    SAY(@"Gaussian blur, matrix multiply");
    return GT_PASS;
}
T(core_image) {
    CIContext *c = [CIContext contextWithMTLDevice:gDev options:@{kCIContextWorkingColorSpace : NSNull.null, kCIContextCacheIntermediates : @NO}];
    NEED(c, @"no context");
    CIImage *i = [[CIImage imageWithColor:[CIColor colorWithRed:.2 green:.4 blue:.6]] imageByCroppingToRect:CGRectMake(0, 0, 64, 64)];
    i = [i imageByApplyingFilter:@"CIColorInvert"];
    i = [[[i imageByClampingToExtent] imageByApplyingGaussianBlurWithSigma:4] imageByCroppingToRect:CGRectMake(0, 0, 64, 64)];
    id<MTLTexture> t = gt_target(RGBA8, 64, 64, 1, MTLStorageModeShared);
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:64 height:64 mipmapped:NO];
    d.usage = MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    t = [gDev newTextureWithDescriptor:d];
    CIRenderDestination *o = [[CIRenderDestination alloc] initWithMTLTexture:t commandBuffer:nil];
    o.colorSpace = nil;
    NSError *e = nil;
    CIRenderTask *k = [c startTaskToRender:i toDestination:o error:&e];
    NEED(k, @"task: %@", e.localizedDescription);
    NEED([k waitUntilCompletedAndReturnError:&e], @"render: %@", e.localizedDescription);
    gt_px(gt_read(t, 4), 64, 30, 30, (float[]){.8f, .6f, .4f, 1}, 2, @"inverted and blurred");
    return GT_PASS;
}
T(metalfx) {
    if (!NSClassFromString(@"MTLFXSpatialScalerDescriptor"))
        gt_skip(@"no MetalFX");
    if (![MTLFXSpatialScalerDescriptor supportsDevice:gDev])
        gt_skip(@"MTLFXSpatialScalerDescriptor supportsDevice: is NO");
    MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
    d.inputWidth = d.inputHeight = 64;
    d.outputWidth = d.outputHeight = 128;
    d.colorTextureFormat = d.outputTextureFormat = RGBA8;
    id<MTLFXSpatialScaler> s = [d newSpatialScalerWithDevice:gDev];
    NEED(s, @"no scaler");
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:64 height:64 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = s.colorTextureUsage | MTLTextureUsageRenderTarget;
    id<MTLTexture> a = [gDev newTextureWithDescriptor:td];
    td.width = td.height = 128;
    td.usage = s.outputTextureUsage;
    id<MTLTexture> o = [gDev newTextureWithDescriptor:td];
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"tile", @"vs_rect", @"fs_color", RGBA8));
    GRect r = box(-1, 1, 0, -1, 1, .5f, 0, 1);
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(a, kBlack)];
    [e setRenderPipelineState:k];
    rects(e, &r, 1);
    [e endEncoding];
    s.colorTexture = a;
    s.outputTexture = o;
    [s encodeToCommandBuffer:b];
    gt_run(b);
    NSData *q = gt_read(o, 4);
    gt_px(q, 128, 20, 60, (float[]){1, .5f, 0, 1}, 4, @"left");
    gt_px(q, 128, 100, 60, (float[]){0, 0, 0, 1}, 4, @"right");
    return GT_PASS;
}
const GTest gt_new[] = {{"tile.programmable_blending", framebuffer_fetch},
                        {"tile.memoryless_gbuffer", memoryless},
                        {"tile.raster_order_groups", raster_order},
                        {"tile.shader", tile_shader},
                        {"tile.multisample", tile_multisample},
                        {"tile.ms_cells", tile_ms_cells},
                        {"tile.ms_planes", tile_ms_planes},
                        {"tile.group_memory", tile_memory},
                        {"tile.imageblock", imageblock},
                        {"tile.imageblock_kernel", imageblock_kernel},
                        {"mesh.mesh", mesh_only},
                        {"mesh.object", mesh_object},
                        {"mesh.indirect", mesh_indirect},
                        {"ray.triangles", ray_triangles},
                        {"ray.many", ray_many},
                        {"ray.instances", ray_instances},
                        {"ray.query", ray_query},
                        {"ray.refit", ray_refit},
                        {"ray.boxes", ray_boxes},
                        {"ray.fragment", ray_render},
                        {"metal4.compute", m4_compute},
                        {"metal4.allocator", m4_allocator},
                        {"metal4.render", m4_render},
                        {"metal4.indirect", m4_indirect},
                        {"metal4.depth", m4_depth},
                        {"metal4.counters", m4_counters},
                        {"metal4.ray", m4_ray},
                        {"metal4.resume", m4_resume},
                        {"metal4.mesh", m4_mesh},
                        {"metal4.tile", m4_tile},
                        {"metal4.tile_ms", m4_tile_ms},
                        {"metal4.compiler", m4_compiler},
                        {"metal4.specialize", m4_specialize},
                        {"metal4.fill", m4_fill},
                        {"metal4.sparse", m4_sparse},
                        {"metal4.views", m4_views},
                        {"metal4.archive", m4_archive},
                        {"metal4.binary_archive", m4_binary_archive},
                        {"metal4.msltensor", m4_msltensor},
                        {"metal4.inline_tensor", m4_inline_tensor},
                        {"metal4.ml", m4_ml},
                        {"metal4.networks", m4_networks},
                        {"metal4.tensor", m4_tensor},
#if TARGET_OS_IOS
                        {"metal4.drawable", m4_drawable},
                        {"metal4.serialization", m4_serialization},
                        {"metal4.tools", m4_tools},
#endif
                        {"lib.mps", mps},
                        {"lib.core_image", core_image},
                        {"lib.metalfx", metalfx},
                        {0}};
