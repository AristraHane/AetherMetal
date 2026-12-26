// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Short measurements, about 1 to 3 s each. The work is made longer until one command buffer takes about 60 ms, then the best of five counts. Only
// started by name or by "all+Benchmarks".
#import "gt.h"
#define RGBA8 MTLPixelFormatRGBA8Unorm
static double best(double (^once)(uint32_t n), double *units, double aim) { // units a second; *units comes in as units of one n
    uint32_t n = 1;
    double t = once(1);
    for (int i = 0; i < 12 && t < aim * .6; i++) {
        double f = MIN(8, MAX(1.3, aim / MAX(t, 1e-5)));
        n = (uint32_t)MAX(n + 1, n * f);
        t = once(n);
    }
    double r = 0;
    for (int i = 0; i < 5; i++) {
        t = once(n);
        r = MAX(r, n * *units / t);
    }
    return r;
}
static double kernel(id<MTLComputePipelineState> k, NSArray *res, uint32_t n, NSUInteger threads) {
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:k];
    NSUInteger i = 0;
    for (id r in res)
        [e setBuffer:r offset:0 atIndex:i++];
    if (n)
        [e setBytes:&n length:4 atIndex:i];
    [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(256, k.maxTotalThreadsPerThreadgroup), 1, 1)];
    [e endEncoding];
    gt_run(b);
    return gt_gpu(b);
}
static double flops(NSString *f, double per) {
    id<MTLComputePipelineState> k = gt_cps(@"bench", f);
    id<MTLBuffer> o = gt_buf(NULL, 256);
    double u = per * 65536;
    return best(^(uint32_t n) { return kernel(k, @[ o ], n, 65536); }, &u, .06) / 1e9;
}
T(flops_all) {
    double a = flops(@"flops32", 16 * 16 * 4 * 2), h = flops(@"flops16", 16 * 16 * 4 * 2), i = flops(@"ints32", 64 * 2 * 4 * 2);
    SAY(@"float %.0f GFLOPS, half %.0f GFLOPS, int %.0f GIOPS", a, h, i);
    return GT_PASS;
}
T(bandwidth) {
    NSUInteger size = 64 << 20;
    id<MTLBuffer> a = [gDev newBufferWithLength:size options:MTLResourceStorageModePrivate],
                  c = [gDev newBufferWithLength:size options:MTLResourceStorageModePrivate], o = gt_buf(NULL, 256);
    NEED(a && c, @"no buffers of 64 MB");
    double u = size / 1e9;
    id<MTLCommandBuffer> z = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> ze = [z blitCommandEncoder];
    [ze fillBuffer:a range:NSMakeRange(0, size) value:3];
    [ze fillBuffer:c range:NSMakeRange(0, size) value:4];
    [ze endEncoding];
    gt_run(z);
    double bl = best(
               ^(uint32_t n) {
                 id<MTLCommandBuffer> b = [gQ commandBuffer];
                 id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
                 for (uint32_t i = 0; i < n; i++)
                     [e copyFromBuffer:i & 1 ? c : a sourceOffset:0 toBuffer:i & 1 ? a : c destinationOffset:0 size:size];
                 [e endEncoding];
                 gt_run(b);
                 return gt_gpu(b);
               },
               &u, .08),
           fi = best(
               ^(uint32_t n) {
                 id<MTLCommandBuffer> b = [gQ commandBuffer];
                 id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
                 for (uint32_t i = 0; i < n; i++)
                     [e fillBuffer:i & 1 ? c : a range:NSMakeRange(0, size) value:i];
                 [e endEncoding];
                 gt_run(b);
                 return gt_gpu(b);
               },
               &u, .08);
    id<MTLComputePipelineState> k = gt_cps(@"bench", @"copy"), s = gt_cps(@"bench", @"sum");
    double cc = best(
               ^(uint32_t n) {
                 double t = 0;
                 for (uint32_t i = 0; i < n; i++)
                     t += kernel(k, @[ a, c ], 0, size / 16);
                 return t;
               },
               &u, .06),
           rd = best(
               ^(uint32_t n) {
                 double t = 0;
                 for (uint32_t i = 0; i < n; i++)
                     t += kernel(s, @[ a, o ], 0, size / 1024);
                 return t;
               },
               &u, .06);
    SAY(@"blit copy %.1f GB/s, fill %.1f GB/s, kernel copy %.1f GB/s, kernel read %.1f GB/s", bl, fi, cc, rd);
    return GT_PASS;
}
static double draw(id<MTLRenderPipelineState> k, id<MTLTexture> t, id<MTLTexture> from, uint32_t gx, uint32_t gy, uint32_t n, int verts) {
    MTLRenderPassDescriptor *p = gt_pass(t, MTLClearColorMake(0, 0, 0, 1));
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:k];
    simd_uint2 g = {gx, gy};
    [e setVertexBytes:&g length:8 atIndex:0];
    [e setVertexBuffer:gt_buf(NULL, 256) offset:0 atIndex:1];
    if (from)
        [e setFragmentTexture:from atIndex:0];
    for (uint32_t i = 0; i < n; i++)
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:verts];
    [e endEncoding];
    gt_run(b);
    return gt_gpu(b);
}
T(triangles) {
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"bench", @"vs_grid", @"fs_flat", RGBA8));
    id<MTLTexture> t = gt_target(RGBA8, 1920, 1080, 1, MTLStorageModePrivate);
    double u = 480 * 270 * 2 / 1e6;
    double a = best(^(uint32_t n) { return draw(k, t, nil, 480, 270, n, 480 * 270 * 6); }, &u, .06);
    MTLRenderPipelineDescriptor *d = gt_rpd(@"bench", @"vs_grid", nil, RGBA8);
    d.fragmentFunction = nil;
    d.rasterizationEnabled = NO;
    d.vertexFunction = gt_fn(@"bench", @"vs_none");
    id<MTLRenderPipelineState> no = gt_rps(d);
    double c = best(^(uint32_t n) { return draw(no, t, nil, 480, 270, n, 480 * 270 * 6); }, &u, .06);
    SAY(@"%.0f M triangles/s of 8 pixels, %.0f M/s without raster", a, c);
    return GT_PASS;
}
T(fill) {
    id<MTLTexture> t = gt_target(RGBA8, 1920, 1080, 1, MTLStorageModePrivate), s = gt_target(RGBA8, 1024, 1024, 1, MTLStorageModePrivate);
    id<MTLCommandBuffer> z = [gQ commandBuffer];
    [[z renderCommandEncoderWithDescriptor:gt_pass(s, MTLClearColorMake(.3, .5, .7, 1))] endEncoding];
    gt_run(z);
    double u = 1920 * 1080 / 1e9, r[3];
    for (int i = 0; i < 3; i++) {
        MTLRenderPipelineDescriptor *d = gt_rpd(@"bench", @"vs_all", i == 2 ? @"fs_tex" : @"fs_flat", RGBA8);
        if (i) {
            d.colorAttachments[0].blendingEnabled = YES;
            d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        } else
            d.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
        id<MTLRenderPipelineState> k = gt_rps(d);
        r[i] = best(^(uint32_t n) { return draw(k, t, i == 2 ? s : nil, 1, 1, n, 3); }, &u, .06);
    }
    SAY(@"opaque %.1f, blended %.1f, textured and blended %.1f Gpixel/s (Apple's GPUs draw hidden opaque layers once)", r[0], r[1], r[2]);
    return GT_PASS;
}
T(passes) {
    id<MTLTexture> t = gt_target(RGBA8, 1220, 2656, 1, MTLStorageModePrivate);
    double u = 1;
    double p = best(
        ^(uint32_t n) {
          id<MTLCommandBuffer> b = [gQ commandBuffer];
          for (uint32_t i = 0; i < n; i++)
              [[b renderCommandEncoderWithDescriptor:gt_pass(t, MTLClearColorMake(i & 1, 0, 0, 1))] endEncoding];
          gt_run(b);
          return gt_gpu(b);
        },
        &u, .04);
    double t0 = gt_now();
    int n = 0;
    while (gt_now() - t0 < .5) {
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
        [e fillBuffer:gt_buf(NULL, 256) range:NSMakeRange(0, 256) value:1];
        [e endEncoding];
        gt_run(b);
        n++;
    }
    SAY(@"clear of the whole screen %.3f ms, command buffer there and back %.3f ms", 1e3 / p, 500. / n);
    return GT_PASS;
}
T(pipelines) { // constants never used before: neither our cache nor the system's has them
    double t0 = gt_now(), worst = 0;
    int n = 0;
    while (gt_now() - t0 < 2 && n < 64) {
        MTLFunctionConstantValues *c = [MTLFunctionConstantValues new];
        int s = (int)(arc4random() >> 2);
        [c setConstantValue:&s type:MTLDataTypeInt atIndex:0];
        NSError *e = nil;
        double t = gt_now();
        id<MTLFunction> f = [gt_lib(@"bench") newFunctionWithName:@"salted" constantValues:c error:&e];
        id<MTLComputePipelineState> k = f ? [gDev newComputePipelineStateWithFunction:f error:&e] : nil;
        NEED(k, @"pipeline: %@", e.localizedDescription);
        worst = MAX(worst, gt_now() - t);
        n++;
    }
    double each = (gt_now() - t0) / n;
    t0 = gt_now();
    NSError *e = nil;
    NSString *s = F(@"#include <metal_stdlib>\nusing namespace metal;\nfragment float4 f%u(float4 p [[position]], texture2d<float> t [[texture(0)]]) "
                    @"{ constexpr sampler s; float4 c = 0; for (int i = 0; i < 9; i++) c += t.sample(s, p.xy * .01f + i); return c / 9; }\n",
                    arc4random());
    id<MTLLibrary> l = [gDev newLibraryWithSource:s options:nil error:&e];
    NEED(l, @"source: %@", e.localizedDescription);
    SAY(@"%d new pipelines, %.1f ms each, worst %.1f ms; library from source %.0f ms", n, each * 1e3, worst * 1e3, (gt_now() - t0) * 1e3);
    return GT_PASS;
}
T(rays) {
    if (!gForce && !([gDev respondsToSelector:@selector(supportsRaytracing)] && gDev.supportsRaytracing))
        gt_skip(@"supportsRaytracing is NO");
    enum { N = 50000 };
    float *p = malloc(N * 36);
    gt_seed(1);
    for (int i = 0; i < N; i++) {
        float c[3] = {gt_randf() * 2 - 1, gt_randf() * 2 - 1, gt_randf() * 2 - 1};
        for (int k = 0; k < 9; k++)
            p[i * 9 + k] = c[k % 3] + (gt_randf() - .5f) * .05f;
    }
    MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = gt_buf(p, N * 36);
    free(p);
    g.vertexStride = 12;
    g.triangleCount = N;
    g.opaque = YES;
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ g ];
    MTLAccelerationStructureSizes s = [gDev accelerationStructureSizesWithDescriptor:d];
    id<MTLAccelerationStructure> a = [gDev newAccelerationStructureWithSize:s.accelerationStructureSize];
    id<MTLBuffer> x = [gDev newBufferWithLength:s.buildScratchBufferSize options:MTLResourceStorageModePrivate];
    NEED(a && x, @"no acceleration structure");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [b accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:a descriptor:d scratchBuffer:x scratchBufferOffset:0];
    [e endEncoding];
    gt_run(b);
    double tb = gt_gpu(b);
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"rt", @"vs_all", @"fs_trace", RGBA8));
    id<MTLComputePipelineState> c = gt_cps(@"rt", @"trace");
    (void)k;
    id<MTLBuffer> o = gt_buf(NULL, 64 * 64 * 16);
    double u = 4096 / 1e6;
    double r = best(
        ^(uint32_t n) {
          id<MTLCommandBuffer> b = [gQ commandBuffer];
          id<MTLComputeCommandEncoder> e = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
          [e setComputePipelineState:c];
          [e setAccelerationStructure:a atBufferIndex:0];
          [e setBuffer:o offset:0 atIndex:1];
          for (uint32_t i = 0; i < n; i++)
              [e dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
          [e endEncoding];
          gt_run(b);
          return gt_gpu(b);
        },
        &u, .04);
    SAY(@"50000 triangles built in %.2f ms, %.0f M rays/s", tb * 1e3, r);
    return GT_PASS;
}
T(builds) { // acceleration structures of many sizes; a build that never ends shows how far it came: the counters of the builder lie at the start of
            // its scratch memory
    if (!gForce && !([gDev respondsToSelector:@selector(supportsRaytracing)] && gDev.supportsRaytracing))
        gt_skip(@"supportsRaytracing is NO");
    const int sizes[] = {5, 100, 1000, 1500, 3000, 10000, 50000, 200000};
    NSMutableString *times = [NSMutableString string];
    int bad = 0;
    for (int fast = 1; fast >= 0; fast--)
        for (int i = 0; i < 8 && bad < 2; i++) {
            int n = sizes[i];
            float *p = malloc(n * 36);
            gt_seed(1);
            for (int j = 0; j < n; j++) {
                float c[3] = {gt_randf() * 2 - 1, gt_randf() * 2 - 1, gt_randf() * 2 - 1};
                for (int k = 0; k < 9; k++)
                    p[j * 9 + k] = c[k % 3] + (gt_randf() - .5f) * .05f;
            }
            MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            g.vertexBuffer = gt_buf(p, n * 36);
            free(p);
            g.vertexStride = 12;
            g.triangleCount = n;
            g.opaque = YES;
            MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            d.geometryDescriptors = @[ g ];
            d.usage = fast ? MTLAccelerationStructureUsagePreferFastBuild : MTLAccelerationStructureUsageNone;
            MTLAccelerationStructureSizes s = [gDev accelerationStructureSizesWithDescriptor:d];
            id<MTLAccelerationStructure> a = [gDev newAccelerationStructureWithSize:s.accelerationStructureSize];
            id<MTLBuffer> x = [gDev newBufferWithLength:s.buildScratchBufferSize options:MTLResourceStorageModeShared];
            NEED(a && x, @"no acceleration structure");
            id<MTLCommandBuffer> b = [gQ commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> e = [b accelerationStructureCommandEncoder];
            [e buildAccelerationStructure:a descriptor:d scratchBuffer:x scratchBufferOffset:0];
            [e endEncoding];
            [b commit];
            [b waitUntilCompleted];
            if (!b.error) {
                [times appendFormat:@" %d%s %.2f", n, fast ? "f" : "", gt_gpu(b) * 1e3];
                continue;
            }
            bad++;
            const uint32_t *w = x.contents;
            [times appendFormat:@" %d%s HUNG [", n, fast ? "f" : ""];
            for (int k = 0; k < 30; k++)
                [times appendFormat:@"%x ", w[k]];
            [times appendString:@"]"];
        }
    NEED(!bad, @"%@", times);
    SAY(@"ms:%@", times);
    return GT_PASS;
}
#include "bench_submit.inc"

const GTest gt_bench[] = {{"bench.builds", builds},
                          {"bench.flops", flops_all},
                          {"bench.bandwidth", bandwidth},
                          {"bench.triangles", triangles},
                          {"bench.fill", fill},
                          {"bench.passes", passes},
                          {"bench.pipelines", pipelines},
                          {"bench.rays", rays},
                          {"bench.submit.empty.cb", submit_empty_cb},
                          {"bench.submit.empty.wait", submit_empty_wait},
                          {"bench.submit.reuse.cb", submit_reuse_cb},
                          {"bench.submit.reuse.wait", submit_reuse_wait},
                          {"bench.submit.alloc.cb", submit_alloc_cb},
                          {"bench.submit.alloc.wait", submit_alloc_wait},
                          {"bench.submit.metal4", submit_metal4},
                          {0}};
