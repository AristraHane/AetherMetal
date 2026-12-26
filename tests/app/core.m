// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// What the device says of itself, and the compute side.
#import "gt.h"
#import <sys/utsname.h>
#import <objc/message.h>
#import <objc/runtime.h>
T(device) {
    struct utsname u;
    uname(&u);
    NSOperatingSystemVersion o = NSProcessInfo.processInfo.operatingSystemVersion;
    SAY(@"%@ | %s | OS %ld.%ld.%ld | %@ | unified %d", gDev.name, u.machine, (long)o.majorVersion, (long)o.minorVersion, (long)o.patchVersion,
        NSStringFromClass([gDev class]), gDev.hasUnifiedMemory);
    return GT_PASS;
}
T(families) {
    int k[] = {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 2001, 2002, 3001, 3002, 3003, 5001, 5002};
    const char *n[] = {"apple1",  "apple2", "apple3", "apple4",  "apple5",  "apple6",  "apple7", "apple8", "apple9",
                       "apple10", "mac1",   "mac2",   "common1", "common2", "common3", "metal3", "metal4"};
    for (int i = 0; i < 17; i++)
        if ([gDev supportsFamily:(MTLGPUFamily)k[i]])
            SAY(@"%s ", n[i]);
    return v.length ? GT_PASS : GT_FAIL;
}
T(limits) {
    MTLSize m = gDev.maxThreadsPerThreadgroup;
    SAY(@"buffer %lu MB, working set %llu MB, group memory %lu, group %lux%lux%lu, argument buffers tier %ld, rw textures tier %ld, samplers %lu",
        (unsigned long)gDev.maxBufferLength >> 20, gDev.recommendedMaxWorkingSetSize >> 20, (unsigned long)gDev.maxThreadgroupMemoryLength,
        (unsigned long)m.width, (unsigned long)m.height, (unsigned long)m.depth, (long)gDev.argumentBuffersSupport + 1,
        (long)gDev.readWriteTextureSupport, (unsigned long)gDev.maxArgumentBufferSamplerCount);
    return GT_PASS;
}
T(flags) {
    const char *n[] = {"supportsRaytracing",
                       "supportsRaytracingFromRender",
                       "supportsPrimitiveMotionBlur",
                       "supportsFunctionPointers",
                       "supportsFunctionPointersFromRender",
                       "supportsDynamicLibraries",
                       "supportsRenderDynamicLibraries",
                       "supportsShaderBarycentricCoordinates",
                       "supportsPullModelInterpolation",
                       "supports32BitFloatFiltering",
                       "supports32BitMSAA",
                       "supportsQueryTextureLOD",
                       "supportsBCTextureCompression",
                       "areRasterOrderGroupsSupported",
                       "areProgrammableSamplePositionsSupported"};
    for (int i = 0; i < 15; i++) {
        SEL s = sel_registerName(n[i]);
        const char *q = strncmp(n[i], "supports", 8) ? n[i] : n[i] + 8;
        SAY(@"%s=%s ", q, ![gDev respondsToSelector:s] ? "?" : ((BOOL (*)(id, SEL))[(id)gDev methodForSelector:s])(gDev, s) ? "1" : "0");
    }
    SAY(@"samples=");
    for (int i = 1; i <= 16; i *= 2)
        if ([gDev supportsTextureSampleCount:i])
            SAY(@"%d ", i);
    return GT_PASS;
}

T(basic) {
    id<MTLBuffer> o = gt_buf(NULL, 4096 * 4);
    gt_kernel(gt_cps(@"basic", @"square"), @[ o ], MTLSizeMake(4096, 1, 1), MTLSizeMake(64, 1, 1));
    const uint32_t *p = o.contents;
    for (uint32_t i = 0; i < 4096; i++)
        NEED(p[i] == i * i + 7, @"[%u] %u", i, p[i]);
    SAY(@"4096 threads");
    return GT_PASS;
}
T(thread_ids) { // uneven threadgroups too
    enum { X = 13, Y = 7, Z = 3 };
    id<MTLBuffer> o = gt_buf(NULL, X * Y * Z * 16);
    gt_kernel(gt_cps(@"basic", @"ids"), @[ o ], MTLSizeMake(X, Y, Z), MTLSizeMake(5, 4, 2));
    const uint32_t *p = o.contents;
    for (int z = 0; z < Z; z++)
        for (int y = 0; y < Y; y++)
            for (int x = 0; x < X; x++, p += 4) {
                int sx = MIN(5, X - x / 5 * 5), sy = MIN(4, Y - y / 4 * 4), sz = MIN(2, Z - z / 2 * 2), lx = x % 5, ly = y % 4, lz = z % 2;
                uint32_t w[4] = {x / 5 | y / 4 << 8 | z / 2 << 16, lx | ly << 8 | lz << 16, lx + sx * (ly + sy * lz), sx | sy << 8 | sz << 16};
                for (int k = 0; k < 4; k++)
                    NEED(p[k] == w[k], @"thread %d,%d,%d word %d: %x not %x", x, y, z, k, p[k], w[k]);
            }
    SAY(@"13x7x3 in groups of 5x4x2");
    return GT_PASS;
}
T(constants) {
    MTLFunctionConstantValues *k = [MTLFunctionConstantValues new];
    uint32_t a = 41;
    bool n = true;
    [k setConstantValue:&a type:MTLDataTypeUInt atIndex:0];
    [k setConstantValue:&n type:MTLDataTypeBool atIndex:1];
    NSError *e = nil;
    id<MTLFunction> f = [gt_lib(@"basic") newFunctionWithName:@"constants" constantValues:k error:&e];
    NEED(f, @"function: %@", e.localizedDescription);
    id<MTLComputePipelineState> p = [gDev newComputePipelineStateWithFunction:f error:&e];
    NEED(p, @"pipeline: %@", e.localizedDescription);
    id<MTLBuffer> o = gt_buf(NULL, 64 * 4);
    gt_kernel(p, @[ o ], MTLSizeMake(64, 1, 1), MTLSizeMake(8, 1, 1));
    for (int i = 0; i < 64; i++)
        NEED(((int *)o.contents)[i] == -(i + 41), @"[%d] %d", i, ((int *)o.contents)[i]);
    return GT_PASS;
}
T(maths) {
    enum { N = 256 };
    float a[N];
    gt_seed(7);
    for (int i = 0; i < N; i++)
        a[i] = i < 8 ? (float[]){0, 1, -1, .5f, 2.5f, -2.5f, 3, -3}[i] : gt_randf() * 60 - 30;
    id<MTLBuffer> o = gt_buf(NULL, N * 64);
    gt_kernel(gt_cps(@"basic", @"maths"), @[ gt_buf(a, sizeof a), o ], MTLSizeMake(N, 1, 1), MTLSizeMake(32, 1, 1));
    const float *p = o.contents;
    double worst = 0;
    int at = 0;
    for (int i = 0; i < N; i++) {
        float x = a[i];
        uint32_t u;
        memcpy(&u, &x, 4);
        float w[16] = {sinf(x),
                       cosf(x),
                       expf(x * .1f),
                       logf(x + 40),
                       sqrtf(x + 40),
                       powf(x + 40, 1.7f),
                       atan2f(x, 3),
                       tanhf(x * .1f),
                       floorf(x),
                       x - floorf(x),
                       1 / sqrtf(x + 40),
                       (__fp16)x,
                       fmodf(x, 3),
                       rintf(x),
                       __builtin_popcount(u),
                       (u & 0xffffff) ? __builtin_clz(u & 0xffffff) : 32};
        for (int k = 0; k < 16; k++) {
            double d = fabs(p[i * 16 + k] - w[k]) / (1 + fabs(w[k]));
            if (!(d <= worst)) {
                worst = d;
                at = k;
            }
            NEED(d < 2e-5, @"function %d of %g: %.7g not %.7g", k, x, p[i * 16 + k], w[k]);
        }
    }
    SAY(@"worst error %.1e (function %d)", worst, at);
    return GT_PASS;
}
T(integers) {
    enum { N = 256 };
    uint32_t a[N][2];
    gt_seed(9);
    for (int i = 0; i < N; i++) {
        a[i][0] = gt_rand();
        a[i][1] = gt_rand();
    }
    id<MTLBuffer> o = gt_buf(NULL, N * 32);
    gt_kernel(gt_cps(@"basic", @"integers"), @[ gt_buf(a, sizeof a), o ], MTLSizeMake(N, 1, 1), MTLSizeMake(32, 1, 1));
    const uint64_t *p = o.contents;
    for (int i = 0; i < N; i++) {
        uint64_t x = a[i][0], y = a[i][1];
        uint64_t w[4] = {x * y, (x << 32 | y) / (y | 1), (x * y >> 32) | ((x >> 5) & 0x7ff) << 32,
                         (uint32_t)(x << 7 | x >> 25) | (uint64_t)(uint32_t)((uint16_t)x + (uint8_t)y) << 32};
        for (int k = 0; k < 4; k++)
            NEED(p[i * 4 + k] == w[k], @"%d of %llx, %llx: %llx not %llx", k, x, y, p[i * 4 + k], w[k]);
    }
    SAY(@"64 bit multiply and divide, 8 and 16 bit");
    return GT_PASS;
}
T(source) { // the system's own compiler, in the client
    double t = gt_now();
    NSError *e = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
    uint32_t salt = arc4random() & 0xffff;
    NSString *s = F(@"#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device uint *o [[buffer(0)]], uint i "
                    @"[[thread_position_in_grid]]) { o[i] = popcount(i) + %uu; }\n",
                    salt);
    id<MTLLibrary> l = [gDev newLibraryWithSource:s options:o error:&e];
    NEED(l, @"newLibraryWithSource: %@", e.localizedDescription);
    t = gt_now() - t;
    id<MTLComputePipelineState> p = [gDev newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&e];
    NEED(p, @"pipeline: %@", e.localizedDescription);
    id<MTLBuffer> b = gt_buf(NULL, 256);
    gt_kernel(p, @[ b ], MTLSizeMake(64, 1, 1), MTLSizeMake(8, 1, 1));
    for (int i = 0; i < 64; i++)
        NEED(((uint32_t *)b.contents)[i] == __builtin_popcount(i) + salt, @"[%d]", i);
    id<MTLLibrary> bad = [gDev newLibraryWithSource:@"kernel void k( {" options:nil error:&e];
    NEED(!bad && e, @"wrong source gave a library");
    SAY(@"compiled in %.0f ms", t * 1e3);
    return GT_PASS;
}
T(indirect) {
    id<MTLBuffer> a = gt_buf(NULL, 16), o = gt_buf(NULL, 4096 * 4);
    id<MTLComputePipelineState> w = gt_cps(@"basic", @"args_dispatch"), k = gt_cps(@"basic", @"square");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:w];
    [e setBuffer:a offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e setComputePipelineState:k];
    [e setBuffer:o offset:0 atIndex:0];
    [e dispatchThreadgroupsWithIndirectBuffer:a indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [e endEncoding];
    gt_run(b);
    int n = 0;
    for (int i = 0; i < 4096; i++)
        n += ((uint32_t *)o.contents)[i] != 0;
    NEED(n == 80, @"%d threads ran, not 80", n);
    SAY(@"5x2x1 groups of 16 from the GPU");
    return GT_PASS;
}
T(indirect_region) {
    id<MTLBuffer> data = gt_buf(NULL, 64), output = gt_buf(NULL, 3 * 256);
    id<MTLComputePipelineState> set = gt_cps(@"basic", @"region_args"), read = gt_cps(@"basic", @"region_info");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:set];
    [e setBuffer:data offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e setComputePipelineState:read];
    for (int j = 0; j < 3; ++j) {
        [e setBuffer:output offset:j * 256 atIndex:0];
        if (j == 1)
            [e setStageInRegionWithIndirectBuffer:data indirectBufferOffset:4];
        else
            [e setStageInRegion:MTLRegionMake3D(j + 1, 2, 3, 10, 17, 19)];
        [e dispatchThreadgroupsWithIndirectBuffer:data indirectBufferOffset:28 threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    }
    [e endEncoding];
    gt_run(b);
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 8; ++i) {
            const int region[] = {j + 1, 2, 3, i, 10, 17, 19, i}, generated[] = {5, 7, 9, i, 11, 13, 15, i};
            const int *actual = (const int *)output.contents + j * 64 + i * 8;
            for (int k = 0; k < 8; ++k) {
                int want = j == 1 ? generated[k] : region[k];
                NEED(actual[k] == want, @"region %d thread %d field %d got %d expected %d", j, i, k, actual[k], want);
            }
        }
    SAY(@"direct, GPU-written, direct stage-in regions with indirect dispatch");
    return GT_PASS;
}
T(barriers) { // a chain of 64 dispatches in one encoder, serial and concurrent with barriers
    for (int c = 0; c < 2; c++) {
        id<MTLComputePipelineState> k = gt_cps(@"basic", @"copy");
        id<MTLBuffer> x[2] = {gt_buf(NULL, 65536), gt_buf(NULL, 65536)};
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoderWithDispatchType:c ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        [e setComputePipelineState:k];
        for (int i = 0; i < 64; i++) {
            [e setBuffer:x[i & 1] offset:0 atIndex:0];
            [e setBuffer:x[~i & 1] offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(16384, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (c)
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [e endEncoding];
        gt_run(b);
        for (int i = 0; i < 16384; i++)
            NEED(((uint32_t *)x[0].contents)[i] == 64, @"%s: [%d] %u, not 64", c ? "concurrent" : "serial", i, ((uint32_t *)x[0].contents)[i]);
    }
    SAY(@"64 dispatches in a chain");
    return GT_PASS;
}
T(atomics) {
    enum { N = 1024 };
    id<MTLBuffer> o = gt_buf(NULL, (16 + N) * 4), s = gt_buf(NULL, 16);
    uint32_t *p = o.contents;
    p[2] = ~0u;
    p[5] = ~0u;
    id<MTLComputePipelineState> k = gt_cps(@"atomic", @"atomics");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:k];
    [e setBuffer:o offset:0 atIndex:0];
    [e setBuffer:s offset:0 atIndex:1];
    [e setThreadgroupMemoryLength:16 atIndex:0];
    [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    gt_run(b);
    uint32_t w[9] = {N * (N - 1) / 2, (uint32_t)-N, 5, N - 1, ~0u, ~((1u << 30) - 1), 0, N * 2, N};
    const char *n[] = {"add", "sub", "min", "max", "or", "and", "xor", "compare-exchange", "threadgroup add"};
    for (int i = 0; i < 9; i++)
        NEED(p[i] == w[i], @"%s: %x not %x", n[i], p[i], w[i]);
    NEED(*(int *)s.contents == -3 * (N - 1), @"signed min: %d", *(int *)s.contents);
    SAY(@"add sub min max or and xor cas exchange, threadgroup");
    return GT_PASS;
}
T(group_memory) {
    enum { N = 1024 };
    id<MTLBuffer> o = gt_buf(NULL, N * 4);
    id<MTLComputePipelineState> k = gt_cps(@"atomic", @"order");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:k];
    [e setBuffer:o offset:0 atIndex:0];
    [e setBuffer:gt_buf(NULL, 16) offset:0 atIndex:1];
    [e setThreadgroupMemoryLength:128 * 4 atIndex:0];
    [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
    gt_run(b);
    for (int i = 0; i < N; i++)
        NEED(((uint32_t *)o.contents)[i] == i / 128 * 128 + (i + 1) % 128, @"[%d] %u", i, ((uint32_t *)o.contents)[i]);
    return GT_PASS;
}
T(atomic_float) {
    gt_family(MTLGPUFamilyApple7, @"float atomics");
    id<MTLBuffer> o = gt_buf(NULL, 16);
    gt_kernel(gt_cps(@"atomicf", @"atomicf"), @[ o ], MTLSizeMake(1024, 1, 1), MTLSizeMake(64, 1, 1));
    float *p = o.contents;
    NEED(p[0] == 512 && p[1] == -1536, @"%g %g, not 512 -1536", p[0], p[1]);
    return GT_PASS;
}
T(atomic_64) {
    gt_family(MTLGPUFamilyApple9, @"64 bit atomics");
    id<MTLBuffer> o = gt_buf(NULL, 16);
    uint64_t *p = o.contents;
    p[1] = ~0ull;
    gt_kernel(gt_cps(@"atomic64", @"atomic64"), @[ o ], MTLSizeMake(1024, 1, 1), MTLSizeMake(64, 1, 1));
    NEED(p[0] == (1023ull << 33 | 5) && p[1] == (1ull << 33 | 5), @"%llx %llx", p[0], p[1]);
    return GT_PASS;
}
T(atomic_texture) {
    gt_family(MTLGPUFamilyApple6, @"texture atomics");
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:8 height:8 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (@available(iOS 17, macOS 14, *))
        d.usage |= MTLTextureUsageShaderAtomic;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    NEED(t, @"no texture with atomics");
    uint32_t z[64] = {0};
    [t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:z bytesPerRow:32];
    gt_kernel(gt_cps(@"atomictex", @"atomictex"), @[ t ], MTLSizeMake(32, 32, 1), MTLSizeMake(8, 8, 1));
    NSData *r = gt_read(t, 4);
    const uint32_t *p = r.bytes;
    for (int x = 0; x < 4; x++) {
        uint32_t w = 0;
        for (int i = x; i < 32; i += 4)
            w += (i + 1) * 8;
        for (int y = 0; y < 4; y++)
            NEED(p[y * 8 + x] == w, @"%d,%d: %u not %u", x, y, p[y * 8 + x], w);
    }
    NEED(p[4 * 8 + 4] == 31 * 31, @"max %u", p[36]);
    return GT_PASS;
}

T(simd) {
    enum { N = 512, G = 128 };
    id<MTLComputePipelineState> k = gt_cps(@"simd", @"groups");
    int size = (int)k.threadExecutionWidth;
    id<MTLBuffer> o = gt_buf(NULL, N * 64);
    gt_kernel(k, @[ o ], MTLSizeMake(N, 1, 1), MTLSizeMake(G, 1, 1));
    const uint32_t *p = o.contents;
    for (int i = 0; i < N; i++) {
        const uint32_t *r = p + i * 16;
        int sz = r[15] >> 8;
        uint32_t lane[128];
        int n = 0;
        memset(lane, 0xff, sizeof lane);
        uint32_t quad[4] = {0};
        for (int j = i / G * G; j < i / G * G + G; j++) {
            const uint32_t *q = p + j * 16;
            if (q[0] == r[0]) {
                NEED(q[1] < 128 && lane[q[1]] == ~0u, @"lane %u twice", q[1]);
                lane[q[1]] = q[2];
                n++;
            }
            if (q[0] == r[0] && q[3] >> 16 == r[3] >> 16)
                quad[q[3] & 3] = q[2];
        }
        NEED(n == sz && sz == size, @"a group of %d threads, told %d, the pipeline says %d", n, sz, size);
        uint32_t sum = 0, before = 0, mx = 0, mn = ~0u, xo = 0, vote = 0;
        BOOL any = NO;
        for (int l = 0; l < n; l++) {
            if (l == (int)r[1])
                before = sum;
            uint32_t x = lane[l];
            sum += x;
            mx = MAX(mx, x);
            mn = MIN(mn, x);
            xo ^= x;
            if (l < 32)
                vote |= (x & 1) << l;
            any |= (x & 15) == 3;
        }
        uint32_t w[12] = {sum,
                          before,
                          mx,
                          xo,
                          lane[n - 1 - r[1]],
                          lane[0],
                          vote,
                          quad[0] + quad[1] + quad[2] + quad[3],
                          quad[(r[3] & 3) ^ 1],
                          mn,
                          before + r[2],
                          1 | (any ? 2 : 0) | (r[1] == 0 ? 4 : 0) | sz << 8};
        const char *nm[] = {"sum",    "prefix sum", "max",          "xor", "shuffle",          "broadcast first",
                            "ballot", "quad sum",   "quad shuffle", "min", "inclusive prefix", "all any first"};
        for (int q = 0; q < 12; q++)
            NEED(r[4 + q] == w[q], @"%s, thread %d of a group of %d: %x not %x", nm[q], i, n, r[4 + q], w[q]);
    }
    SAY(@"groups of %d threads", size);
    return GT_PASS;
}
T(simd_shift) {
    gt_family(MTLGPUFamilyApple7, @"SIMD shuffles with a shift and fill");
    id<MTLComputePipelineState> k = gt_cps(@"simd", @"shifts");
    id<MTLBuffer> o = gt_buf(NULL, 128 * 16);
    gt_kernel(k, @[ o ], MTLSizeMake(128, 1, 1), MTLSizeMake(128, 1, 1));
    const uint32_t *p = o.contents;
    for (int i = 0; i < 128; i++, p += 4) {
        uint32_t l = p[3] & 0xffff, n = p[3] >> 16;
        if (l + 1 < n)
            NEED(p[0] == l + 1, @"shuffle down: lane %u got %u", l, p[0]);
        NEED(p[1] == (l + n - 3) % n, @"rotate up: lane %u got %u of %u", l, p[1], n);
        NEED(p[2] == (l >= 2 ? l - 2 : n - 2 + l + 100), @"shuffle and fill up: lane %u got %u", l, p[2]);
    }
    return GT_PASS;
}
T(simd_matrix) {
    gt_family(MTLGPUFamilyApple7, @"SIMD-group matrices");
    id<MTLComputePipelineState> k = gt_cps(@"simd", @"matrices");
    float a[64], b[64], w[64] = {0};
    gt_seed(3);
    for (int i = 0; i < 64; i++) {
        a[i] = gt_randf();
        b[i] = gt_randf() - .5f;
    }
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            for (int q = 0; q < 8; q++)
                w[i * 8 + j] += a[i * 8 + q] * b[q * 8 + j];
    id<MTLBuffer> o = gt_buf(NULL, 256);
    NSUInteger n = k.threadExecutionWidth;
    gt_kernel(k, @[ gt_buf(a, 256), gt_buf(b, 256), o ], MTLSizeMake(n, 1, 1), MTLSizeMake(n, 1, 1));
    for (int i = 0; i < 64; i++)
        NEED(fabsf(((float *)o.contents)[i] - w[i]) < 1e-4, @"[%d] %g not %g", i, ((float *)o.contents)[i], w[i]);
    k = gt_cps(@"simd", @"own");
    id<MTLBuffer> h = gt_buf(NULL, 256);
    memset(o.contents, 0, 256);
    gt_kernel(k, @[ gt_buf(a, 256), gt_buf(b, 256), o, h ], MTLSizeMake(32, 1, 1), MTLSizeMake(32, 1, 1));
    const float *q = h.contents;
    for (int l = 0; l < 32; l++) {
        int at = ((l >> 2 & 4) | (l >> 1 & 3)) * 8 + ((l >> 1 & 4) | (l << 1 & 2));
        NEED(q[l * 2] == a[at] && q[l * 2 + 1] == a[at + 1], @"lane %d holds %g %g, not number %d", l, q[l * 2], q[l * 2 + 1], at);
    }
    for (int i = 0; i < 64; i++)
        NEED(fabsf(((float *)o.contents)[i] - w[i]) < 1e-4, @"of its own numbers: [%d] %g not %g", i, ((float *)o.contents)[i], w[i]);
    return GT_PASS;
}
T(queries) { // what the device says no to, in lines of the log, for a look at which of them the GPU could do
    NSMutableArray *no = [NSMutableArray new];
    int n = 0;
    for (Class c = object_getClass(gDev); c && c != NSObject.class; c = class_getSuperclass(c)) {
        unsigned count = 0;
        Method *m = class_copyMethodList(c, &count);
        for (unsigned i = 0; i < count; i++) {
            SEL s = method_getName(m[i]);
            NSString *k = NSStringFromSelector(s);
            if (method_getNumberOfArguments(m[i]) != 2 || !([k hasPrefix:@"supports"] || [k hasPrefix:@"is"] || [k hasPrefix:@"are"]) ||
                !strchr("Bc", method_getTypeEncoding(m[i])[0]) || [no containsObject:k])
                continue;
            n++;
            if (!((BOOL (*)(id, SEL))objc_msgSend)(gDev, s))
                [no addObject:k];
        }
        free(m);
    }
    [no sortUsingSelector:@selector(compare:)];
    for (NSUInteger i = 0; i < no.count; i += 12)
        gt_log("no: %s", [[no subarrayWithRange:NSMakeRange(i, MIN(12u, no.count - i))] componentsJoinedByString:@" "].UTF8String);
    SAY(@"%lu of %d answers are no", (unsigned long)no.count, n);
    return GT_PASS;
}
T(function_table) {
    if (!gForce && !gTry && !gDev.supportsFunctionPointers)
        gt_skip(@"supportsFunctionPointers is NO");
    NSArray *f = @[ gt_fn(@"fptr", @"f_add"), gt_fn(@"fptr", @"f_neg"), gt_fn(@"fptr", @"f_sq") ];
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = gt_fn(@"fptr", @"call");
    d.linkedFunctions = [MTLLinkedFunctions new];
    d.linkedFunctions.functions = f;
    NSError *e = nil;
    id<MTLComputePipelineState> p = [gDev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
    NEED(p, @"pipeline: %@", e.localizedDescription);
    MTLVisibleFunctionTableDescriptor *t = [MTLVisibleFunctionTableDescriptor new];
    t.functionCount = 3;
    id<MTLVisibleFunctionTable> ft = [p newVisibleFunctionTableWithDescriptor:t];
    NEED(ft, @"no table");
    for (int i = 0; i < 3; i++) {
        id<MTLFunctionHandle> h = [p functionHandleWithFunction:f[i]];
        NEED(h, @"no handle");
        [ft setFunction:h atIndex:i];
    }
    id<MTLBuffer> o = gt_buf(NULL, 256);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> c = [b computeCommandEncoder];
    [c setComputePipelineState:p];
    [c setVisibleFunctionTable:ft atBufferIndex:0];
    [c setBuffer:o offset:0 atIndex:1];
    [c dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [c endEncoding];
    gt_run(b);
    for (int i = 0; i < 64; i++)
        NEED(((int *)o.contents)[i] == (i % 3 == 0 ? i + 100 : i % 3 == 1 ? -i : i * i), @"[%d] %d", i, ((int *)o.contents)[i]);
    SAY(@"3 functions, called by a divergent index");
    return GT_PASS;
}
static id<MTLFunction> binary(NSString *n) {
    MTLFunctionDescriptor *d = [MTLFunctionDescriptor functionDescriptor];
    d.name = n;
    d.options = MTLFunctionOptionCompileToBinary;
    NSError *e = nil;
    id<MTLFunction> f = [gt_lib(@"fptr") newFunctionWithDescriptor:d error:&e];
    NEED(f, @"%@: %@", n, e.localizedDescription);
    return f;
}
T(function_table_binary) { // two functions compiled before, a third added to the finished pipeline
    if (!gForce && !gTry && !gDev.supportsFunctionPointers)
        gt_skip(@"supportsFunctionPointers is NO");
    NSArray *f = @[ binary(@"f_add"), binary(@"f_neg"), binary(@"f_sq") ];
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = gt_fn(@"fptr", @"call");
    d.linkedFunctions = [MTLLinkedFunctions new];
    d.linkedFunctions.binaryFunctions = @[ f[0], f[1] ];
    d.supportAddingBinaryFunctions = YES;
    NSError *e = nil;
    id<MTLComputePipelineState> q = [gDev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
    NEED(q, @"pipeline: %@", e.localizedDescription);
    id<MTLComputePipelineState> p = [q newComputePipelineStateWithAdditionalBinaryFunctions:@[ f[2] ] error:&e];
    NEED(p, @"wider pipeline: %@", e.localizedDescription);
    MTLVisibleFunctionTableDescriptor *t = [MTLVisibleFunctionTableDescriptor new];
    t.functionCount = 3;
    id<MTLVisibleFunctionTable> ft = [p newVisibleFunctionTableWithDescriptor:t];
    NEED(ft, @"no table");
    for (int i = 0; i < 3; i++) {
        id<MTLFunctionHandle> h = [p functionHandleWithFunction:f[i]];
        NEED(h, @"no handle");
        [ft setFunction:h atIndex:i];
    }
    id<MTLBuffer> o = gt_buf(NULL, 256);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> c = [b computeCommandEncoder];
    [c setComputePipelineState:p];
    [c setVisibleFunctionTable:ft atBufferIndex:0];
    [c setBuffer:o offset:0 atIndex:1];
    [c dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [c endEncoding];
    gt_run(b);
    for (int i = 0; i < 64; i++)
        NEED(((int *)o.contents)[i] == (i % 3 == 0 ? i + 100 : i % 3 == 1 ? -i : i * i), @"[%d] %d", i, ((int *)o.contents)[i]);
    return GT_PASS;
}
T(function_table_render) {
    if (!gForce && !gTry && !gDev.supportsFunctionPointersFromRender)
        gt_skip(@"supportsFunctionPointersFromRender is NO");
    NSArray *f = @[ gt_fn(@"fptr", @"f_add"), gt_fn(@"fptr", @"f_neg"), gt_fn(@"fptr", @"f_sq") ];
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_rect", nil, MTLPixelFormatRGBA8Unorm);
    d.fragmentFunction = gt_fn(@"fptr", @"fs_call");
    d.fragmentLinkedFunctions = [MTLLinkedFunctions new];
    d.fragmentLinkedFunctions.functions = f;
    id<MTLRenderPipelineState> p = gt_rps(d);
    MTLVisibleFunctionTableDescriptor *t = [MTLVisibleFunctionTableDescriptor new];
    t.functionCount = 3;
    id<MTLVisibleFunctionTable> ft = [p newVisibleFunctionTableWithDescriptor:t stage:MTLRenderStageFragment];
    NEED(ft, @"no table");
    for (int i = 0; i < 3; i++)
        [ft setFunction:[p functionHandleWithFunction:f[i] stage:MTLRenderStageFragment] atIndex:i];
    GRect r = {{-1, -1, 1, 1}, {1, 1, 1, 1}};
    id<MTLTexture> x = gt_target(MTLPixelFormatRGBA8Unorm, 33, 33, 1, MTLStorageModePrivate);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> c = [b renderCommandEncoderWithDescriptor:gt_pass(x, MTLClearColorMake(0, 0, 0, 0))];
    [c setRenderPipelineState:p];
    [c setVertexBytes:&r length:sizeof r atIndex:0];
    [c setFragmentVisibleFunctionTable:ft atBufferIndex:0];
    [c drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [c endEncoding];
    gt_run(b);
    NSData *q = gt_read(x, 4);
    for (int i = 0; i < 33 * 33; i++)
        gt_px(q, 33, i % 33, i / 33, (float[]){1, 0, 1, 1}, 0, @"pixel");
    return GT_PASS;
}

static id<MTLTexture> small(int n, const float (*c)[4]) { // n*n RGBA32F of given colours
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:n height:n mipmapped:NO];
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    NEED(t, @"no texture");
    [t replaceRegion:MTLRegionMake2D(0, 0, n, n) mipmapLevel:0 withBytes:c bytesPerRow:n * 16];
    return t;
}
T(argument_encoder) {
    float c[16][4];
    for (int i = 0; i < 64; i++)
        c[i / 4][i % 4] = i;
    id<MTLTexture> t = small(4, c);
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    id<MTLSamplerState> s = [gDev newSamplerStateWithDescriptor:sd];
    float add[16][4];
    for (int i = 0; i < 64; i++)
        add[i / 4][i % 4] = i % 4 * 100;
    id<MTLBuffer> a = gt_buf(add, sizeof add), o = gt_buf(NULL, 256);
    id<MTLFunction> f = gt_fn(@"basic", @"argbuf");
    id<MTLArgumentEncoder> ae = [f newArgumentEncoderWithBufferIndex:0];
    NEED(ae && ae.encodedLength, @"no argument encoder");
    id<MTLBuffer> ab = gt_buf(NULL, ae.encodedLength);
    [ae setArgumentBuffer:ab offset:0];
    [ae setTexture:t atIndex:0];
    [ae setSamplerState:s atIndex:1];
    [ae setBuffer:a offset:0 atIndex:2];
    *(float *)[ae constantDataAtIndex:3] = 2;
    [ae setBuffer:o offset:0 atIndex:4];
    id<MTLComputePipelineState> p = gt_cps(@"basic", @"argbuf");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:ab offset:0 atIndex:0];
    [e useResource:t usage:MTLResourceUsageRead];
    [e useResource:a usage:MTLResourceUsageRead];
    [e useResource:o usage:MTLResourceUsageWrite];
    [e dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [e endEncoding];
    gt_run(b);
    for (int i = 0; i < 64; i++)
        NEED(((float *)o.contents)[i] == i * 2 + i % 4 * 100, @"[%d] %g", i, ((float *)o.contents)[i]);
    SAY(@"texture, sampler, buffers, constant; %lu bytes", (unsigned long)ae.encodedLength);
    return GT_PASS;
}
T(bindless) {
    if (!gForce && gDev.argumentBuffersSupport < MTLArgumentBuffersTier2)
        gt_skip(@"argument buffers tier 1");
    enum { N = 64 };
    struct {
        MTLResourceID t;
        uint64_t b;
    } k[N];
    NSMutableArray *keep = [NSMutableArray new];
    for (int i = 0; i < N; i++) {
        float c[1][4] = {{i, 1, 2, 3}}, d[4] = {0, i, 0, i};
        id<MTLTexture> t = small(1, c);
        id<MTLBuffer> b = gt_buf(d, 16);
        k[i].t = t.gpuResourceID;
        k[i].b = b.gpuAddress;
        [keep addObject:t];
        [keep addObject:b];
    }
    id<MTLBuffer> ab = gt_buf(k, sizeof k), o = gt_buf(NULL, N * 16);
    id<MTLComputePipelineState> p = gt_cps(@"basic", @"bindless");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:ab offset:0 atIndex:0];
    [e setBuffer:o offset:0 atIndex:1];
    for (id r in keep)
        [e useResource:r usage:MTLResourceUsageRead];
    [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    gt_run(b);
    for (int i = 0; i < N; i++) {
        float *q = (float *)o.contents + i * 4;
        NEED(q[0] == i && q[1] == 1 + i && q[2] == 2 && q[3] == 3 + i, @"[%d] %g %g %g %g", i, q[0], q[1], q[2], q[3]);
    }
    SAY(@"64 textures and buffers by address");
    return GT_PASS;
}
T(residency_set) {
    if (@available(iOS 18, macOS 15, *)) {
        gt_can(gDev, @selector(newResidencySetWithDescriptor:error:));
        struct {
            MTLResourceID t;
            uint64_t b;
        } k;
        float c[1][4] = {{5, 1, 2, 3}}, d[4] = {1, 1, 1, 1};
        id<MTLTexture> t = small(1, c);
        id<MTLBuffer> x = gt_buf(d, 16);
        k.t = t.gpuResourceID;
        k.b = x.gpuAddress;
        NSError *er = nil;
        id<MTLResidencySet> s = [gDev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&er];
        NEED(s, @"no set: %@", er.localizedDescription);
        [s addAllocation:t];
        [s addAllocation:x];
        [s commit];
        [s requestResidency];
        NEED(s.allocationCount == 2, @"%lu in it, not 2", (unsigned long)s.allocationCount);
        id<MTLComputePipelineState> p = gt_cps(@"basic", @"bindless");
        id<MTLBuffer> o = gt_buf(NULL, 16), ab = gt_buf(&k, sizeof k);
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        gt_can(b, @selector(useResidencySet:));
        [b useResidencySet:s];
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:ab offset:0 atIndex:0];
        [e setBuffer:o offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        gt_run(b);
        NEED(((float *)o.contents)[0] == 6, @"%g not 6", ((float *)o.contents)[0]);
        SAY(@"allocated %llu", s.allocatedSize);
        return GT_PASS;
    }
    gt_skip(@"needs iOS 18");
}
T(heap) {
    MTLHeapDescriptor *d = [MTLHeapDescriptor new];
    d.storageMode = MTLStorageModePrivate;
    d.size = 4 << 20;
    id<MTLHeap> h = [gDev newHeapWithDescriptor:d];
    NEED(h, @"no heap");
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> t = [h newTextureWithDescriptor:td];
    id<MTLBuffer> x = [h newBufferWithLength:65536 options:MTLResourceStorageModePrivate];
    NEED(t && x, @"texture %d, buffer %d", t != nil, x != nil);
    NEED(h.usedSize >= 65536 + 16384 && h.usedSize <= h.size, @"used %lu of %lu", (unsigned long)h.usedSize, (unsigned long)h.size);
    NEED(t.heap == h && x.heap == h, @"they do not know their heap");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    [[b renderCommandEncoderWithDescriptor:gt_pass(t, MTLClearColorMake(1, 0, .2, 1))] endEncoding];
    id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
    [e copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(64, 64, 1)
                        toBuffer:x
               destinationOffset:0
          destinationBytesPerRow:256
        destinationBytesPerImage:16384];
    id<MTLBuffer> o = gt_buf(NULL, 16384);
    [e copyFromBuffer:x sourceOffset:0 toBuffer:o destinationOffset:0 size:16384];
    [e endEncoding];
    gt_run(b);
    for (int i = 0; i < 4096; i++)
        NEED(((uint32_t *)o.contents)[i] == 0xff3300ff, @"[%d] %x", i, ((uint32_t *)o.contents)[i]);
    NSUInteger used = h.usedSize;
    t = nil;
    [NSThread sleepForTimeInterval:.05];
    SAY(@"used %lu, then %lu", (unsigned long)used, (unsigned long)h.usedSize);
    return GT_PASS;
}
T(heap_placement) {
    MTLHeapDescriptor *d = [MTLHeapDescriptor new];
    d.storageMode = MTLStorageModeShared;
    d.type = MTLHeapTypePlacement;
    d.size = 1 << 20;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    id<MTLHeap> h = [gDev newHeapWithDescriptor:d];
    NEED(h, @"no placement heap");
    id<MTLBuffer> a = [h newBufferWithLength:65536 options:MTLResourceStorageModeShared offset:0],
                  c = [h newBufferWithLength:65536 options:MTLResourceStorageModeShared offset:32768 / 65536 * 65536 + 65536],
                  al = [h newBufferWithLength:131072 options:MTLResourceStorageModeShared offset:0];
    NEED(a && c && al, @"buffers %d %d %d", a != nil, c != nil, al != nil);
    NEED(c.heapOffset == 65536, @"offset %lu", (unsigned long)c.heapOffset);
    memset(a.contents, 1, 65536);
    memset(c.contents, 2, 65536);
    const uint8_t *p = al.contents;
    NEED(p[0] == 1 && p[65535] == 1 && p[65536] == 2 && p[131071] == 2, @"the aliasing buffer sees %d %d %d %d", p[0], p[65535], p[65536], p[131071]);
    id<MTLBuffer> o = gt_buf(NULL, 4096 * 4);
    id<MTLComputePipelineState> k = gt_cps(@"basic", @"copy");
    gt_kernel(k, @[ al, o ], MTLSizeMake(4096, 1, 1), MTLSizeMake(64, 1, 1));
    NEED(*(uint32_t *)o.contents == 0x01010102, @"the GPU sees %x", *(uint32_t *)o.contents);
    return GT_PASS;
}
T(fence) { // untracked: only the fence orders the two encoders
    enum { N = 1 << 20 };
    id<MTLFence> f = [gDev newFence];
    NEED(f, @"no fence");
    id<MTLBuffer> a = [gDev newBufferWithLength:N * 4 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked],
                  o = gt_buf(NULL, N * 4);
    id<MTLComputePipelineState> k = gt_cps(@"basic", @"square");
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> c = [b computeCommandEncoder];
    [c setComputePipelineState:k];
    [c setBuffer:a offset:0 atIndex:0];
    [c dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [c updateFence:f];
    [c endEncoding];
    id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
    [e waitForFence:f];
    [e copyFromBuffer:a sourceOffset:0 toBuffer:o destinationOffset:0 size:N * 4];
    [e endEncoding];
    gt_run(b);
    for (uint32_t i = 0; i < N; i++)
        NEED(((uint32_t *)o.contents)[i] == i * i + 7, @"[%u]", i);
    return GT_PASS;
}
T(event) { // two queues: the second one's commands were committed first
    id<MTLEvent> ev = [gDev newEvent];
    id<MTLCommandQueue> q2 = [gDev newCommandQueue];
    NEED(ev && q2, @"no event or queue");
    id<MTLBuffer> a = gt_buf(NULL, 4096), o = gt_buf(NULL, 4096);
    id<MTLComputePipelineState> k = gt_cps(@"basic", @"square"), c = gt_cps(@"basic", @"copy");
    id<MTLCommandBuffer> b2 = [q2 commandBuffer], b1 = [gQ commandBuffer];
    [b2 encodeWaitForEvent:ev value:1];
    id<MTLComputeCommandEncoder> e = [b2 computeCommandEncoder];
    [e setComputePipelineState:c];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:o offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    [b2 commit];
    [NSThread sleepForTimeInterval:.05];
    NEED(b2.status < MTLCommandBufferStatusCompleted, @"the second queue did not wait");
    e = [b1 computeCommandEncoder];
    [e setComputePipelineState:k];
    [e setBuffer:a offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    [b1 encodeSignalEvent:ev value:1];
    gt_run(b1);
    for (int i = 0; i < 200 && b2.status < MTLCommandBufferStatusCompleted; i++)
        usleep(10000);
    NEED(b2.status == MTLCommandBufferStatusCompleted, @"the second queue never went on (status %lu)", (unsigned long)b2.status);
    for (uint32_t i = 0; i < 1024; i++)
        NEED(((uint32_t *)o.contents)[i] == i * i + 8, @"[%u] %u", i, ((uint32_t *)o.contents)[i]);
    return GT_PASS;
}
T(shared_event) {
    id<MTLSharedEvent> ev = [gDev newSharedEvent];
    NEED(ev, @"no shared event");
    ev.signaledValue = 3;
    NEED(ev.signaledValue == 3, @"value %llu", ev.signaledValue);
    static MTLSharedEventListener *ls;
    ls = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_get_global_queue(0, 0)];
    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    __block uint64_t told = 0;
    double t0 = gt_now();
    __block double t1 = 0;
    [ev notifyListener:ls
               atValue:5
                 block:^(id<MTLSharedEvent> x, uint64_t n) {
                   told = n;
                   t1 = gt_now();
                   dispatch_semaphore_signal(s);
                 }];
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    [b encodeWaitForEvent:ev value:4];
    [b encodeSignalEvent:ev value:5];
    [b commit];
    [NSThread sleepForTimeInterval:.03];
    NEED(ev.signaledValue == 3, @"the GPU did not wait for the CPU");
    t0 = gt_now();
    ev.signaledValue = 4;
    BOOL late = dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0;
    NEED(!late && told >= 5, @"the listener was not told (value %llu)", ev.signaledValue);
    SAY(@"CPU to GPU to CPU in %.2f ms", (t1 - t0) * 1e3);
    return GT_PASS;
}
T(icb_gpu_heapless) { // compute commands recorded once, run by the GPU
    MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    d.inheritBuffers = NO;
    d.inheritPipelineState = NO;
    d.maxKernelBufferBindCount = 2;
    gt_can(gDev, @selector(newIndirectCommandBufferWithDescriptor:maxCommandCount:options:));
    id<MTLIndirectCommandBuffer> ic = [gDev newIndirectCommandBufferWithDescriptor:d maxCommandCount:8 options:0];
    NEED(ic, @"no indirect command buffer");
    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = gt_fn(@"basic", @"square");
    pd.supportIndirectCommandBuffers = YES;
    NSError *er = nil;
    id<MTLComputePipelineState> p = [gDev newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&er];
    NEED(p, @"pipeline: %@", er.localizedDescription);
    id<MTLBuffer> o = gt_buf(NULL, 8 * 1024);
    for (int i = 0; i < 8; i++) {
        id<MTLIndirectComputeCommand> c = [ic indirectComputeCommandAtIndex:i];
        NEED(c, @"no command");
        [c setComputePipelineState:p];
        [c setKernelBuffer:o offset:i * 1024 atIndex:0];
        [c concurrentDispatchThreadgroups:MTLSizeMake(i + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    }
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e useResource:o usage:MTLResourceUsageWrite];
    [e executeCommandsInBuffer:ic withRange:NSMakeRange(0, 8)];
    [e endEncoding];
    gt_run(b);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 256; j++) {
            uint32_t x = ((uint32_t *)o.contents)[i * 256 + j], w = j < (i + 1) * 16 ? j * j + 7 : 0;
            NEED(x == w, @"command %d [%d] %u not %u", i, j, x, w);
        }
    SAY(@"8 dispatches");
    return GT_PASS;
}
T(texture_rw) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:16 height:16 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    uint32_t z[256];
    for (int i = 0; i < 256; i++)
        z[i] = i;
    [t replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:z bytesPerRow:64];
    id<MTLComputePipelineState> p = gt_cps(@"basic", @"rw32");
    for (int i = 0; i < 2; i++)
        gt_kernel(p, @[ t ], MTLSizeMake(16, 16, 1), MTLSizeMake(4, 4, 1));
    NSData *r = gt_read(t, 4);
    for (int i = 0; i < 256; i++)
        NEED(((uint32_t *)r.bytes)[i] == i * 9 + 4, @"R32Uint [%d] %u", i, ((uint32_t *)r.bytes)[i]);
    if (gDev.readWriteTextureSupport < MTLReadWriteTextureTier2) {
        SAY(@"tier %ld: RGBA8 left out", (long)gDev.readWriteTextureSupport);
        return GT_PASS;
    }
    d.pixelFormat = MTLPixelFormatRGBA8Unorm;
    t = [gDev newTextureWithDescriptor:d];
    for (int i = 0; i < 256; i++)
        z[i] = 0xff000000 | i * 0x010101;
    [t replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:z bytesPerRow:64];
    gt_kernel(gt_cps(@"basic", @"rw8"), @[ t ], MTLSizeMake(16, 16, 1), MTLSizeMake(4, 4, 1));
    r = gt_read(t, 4);
    for (int i = 0; i < 256; i++) {
        float c = (1 - i / 255.f) / 2;
        gt_px(r, 16, i % 16, i / 16, (float[]){c, c, c, 0}, 1, @"RGBA8");
    }
    SAY(@"R32Uint, RGBA8Unorm with a fence");
    return GT_PASS;
}
T(texture_buffer) {
    float a[64];
    for (int i = 0; i < 64; i++)
        a[i] = i;
    id<MTLBuffer> b = gt_buf(a, 256);
    MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                     width:16
                                                                           resourceOptions:MTLResourceStorageModeShared
                                                                                     usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
    id<MTLTexture> t = [b newTextureWithDescriptor:d offset:0 bytesPerRow:256];
    NEED(t, @"no texture over a buffer");
    if (gDev.readWriteTextureSupport < MTLReadWriteTextureTier2)
        gt_skip(@"read-write tier %ld", (long)gDev.readWriteTextureSupport);
    gt_kernel(gt_cps(@"basic", @"tbuf"), @[ t ], MTLSizeMake(16, 1, 1), MTLSizeMake(16, 1, 1));
    const float *p = b.contents;
    for (int i = 0; i < 16; i++)
        NEED(p[i * 4] == i * 4 + 1 && p[i * 4 + 1] == i * 4 && p[i * 4 + 2] == i * 4 + 3 && p[i * 4 + 3] == i * 4 + 2, @"[%d]", i);
    return GT_PASS;
}
T(texture_kinds) { // 3D, cube, array, mip levels made by the GPU, gather
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.textureType = MTLTextureType3D;
    d.pixelFormat = MTLPixelFormatRGBA32Float;
    d.width = d.height = d.depth = 2;
    id<MTLTexture> a = [gDev newTextureWithDescriptor:d];
    d.pixelFormat = MTLPixelFormatRGBA16Float;
    a = [gDev newTextureWithDescriptor:d];
    __fp16 x[8][4];
    for (int i = 0; i < 8; i++)
        for (int k = 0; k < 4; k++)
            x[i][k] = i * (k + 1);
    for (int z = 0; z < 2; z++)
        [a replaceRegion:MTLRegionMake3D(0, 0, z, 2, 2, 1) mipmapLevel:0 slice:0 withBytes:x[z * 4] bytesPerRow:16 bytesPerImage:32];
    id<MTLTexture> c = [gDev newTextureWithDescriptor:[MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                                            size:4
                                                                                                       mipmapped:NO]];
    uint8_t f[64];
    for (int s = 0; s < 6; s++) {
        memset(f, 40 * s, 64);
        [c replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:s withBytes:f bytesPerRow:16 bytesPerImage:64];
    }
    MTLTextureDescriptor *ad = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
    ad.textureType = MTLTextureType2DArray;
    ad.arrayLength = 3;
    id<MTLTexture> r = [gDev newTextureWithDescriptor:ad];
    for (int s = 0; s < 3; s++) {
        memset(f, 60 + s, 64);
        [r replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:s withBytes:f bytesPerRow:16 bytesPerImage:64];
    }
    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:8 height:8 mipmapped:YES];
    md.pixelFormat = MTLPixelFormatRGBA16Float;
    md.usage |= MTLTextureUsageRenderTarget;
    id<MTLTexture> m = [gDev newTextureWithDescriptor:md];
    __fp16 y[64][4];
    float mean = 0;
    for (int i = 0; i < 64; i++) {
        y[i][0] = i;
        y[i][1] = i & 1;
        y[i][2] = 3;
        y[i][3] = 1;
        mean += i / 64.f;
    }
    NEED(a && c && r && m && m.mipmapLevelCount == 4, @"textures %d %d %d %d", a != nil, c != nil, r != nil, m != nil);
    [m replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:y bytesPerRow:64];
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
    [e generateMipmapsForTexture:m];
    [e endEncoding];
    gt_run(b);
    id<MTLBuffer> o = gt_buf(NULL, 256);
    gt_kernel(gt_cps(@"basic", @"view3"), @[ a, c, r, m, o ], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
    const float *p = o.contents;
    for (int k = 0; k < 4; k++)
        NEED(fabsf(p[k] - 3.5f * (k + 1)) < .01, @"3D middle [%d] %g", k, p[k]);
    for (int s = 0; s < 6; s++)
        NEED(fabsf(p[4 + s * 4] * 255 - 40 * s) < .6, @"cube face %d: %g", s, p[4 + s * 4] * 255);
    for (int s = 0; s < 3; s++)
        NEED(fabsf(p[28 + s * 4] * 255 - 60 - s) < .1, @"array slice %d: %g", s, p[28 + s * 4] * 255);
    NEED(p[40] == 0 && fabsf(p[44] - 4.5f) < .02 && fabsf(p[48] - 13.5f) < .02 && fabsf(p[52] - mean) < .05 && fabsf(p[53] - .5f) < .01,
         @"mip levels %g %g %g %g", p[40], p[44], p[48], p[52]);
    float g[4] = {p[56], p[57], p[58], p[59]};
    float w[4] = {17, 18, 10, 9};
    for (int k = 0; k < 4; k++)
        NEED(g[k] == w[k], @"gather %g %g %g %g", g[0], g[1], g[2], g[3]);
    SAY(@"3D, cube, array, mip levels, gather");
    return GT_PASS;
}
T(samplers) {
    float c[16][4];
    for (int i = 0; i < 16; i++)
        for (int k = 0; k < 4; k++)
            c[i][k] = i + k * 20;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:4 height:4 mipmapped:NO];
    __fp16 h[16][4];
    for (int i = 0; i < 64; i++)
        h[i / 4][i % 4] = c[i / 4][i % 4];
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    [t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:h bytesPerRow:32];
    MTLSamplerAddressMode m[4] = {MTLSamplerAddressModeRepeat, MTLSamplerAddressModeMirrorRepeat, MTLSamplerAddressModeClampToEdge,
                                  MTLSamplerAddressModeClampToZero};
    id<MTLComputePipelineState> p = gt_cps(@"basic", @"samplers");
    id<MTLBuffer> o = gt_buf(NULL, 16 * 64);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setTexture:t atIndex:0];
    [e setBuffer:o offset:0 atIndex:0];
    for (int i = 0; i < 4; i++) {
        MTLSamplerDescriptor *s = [MTLSamplerDescriptor new];
        s.minFilter = s.magFilter = MTLSamplerMinMagFilterLinear;
        s.sAddressMode = s.tAddressMode = m[i];
        id<MTLSamplerState> q = [gDev newSamplerStateWithDescriptor:s];
        [e setSamplerState:q atIndex:i];
    }
    [e dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [e endEncoding];
    gt_run(b);
    const float *q = o.contents;
    const char *n[] = {"repeat", "mirror", "clamp", "zero"};
    for (int i = 0; i < 16; i++)
        for (int k = 0; k < 4; k++) {
            float x = (i * .13f - .7f) * 4 - .5f, y = (i * .07f - .3f) * 4 - .5f, w = 0;
            int ix = floorf(x), iy = floorf(y);
            for (int j = 0; j < 4; j++) {
                int a[2] = {ix + (j & 1), iy + (j >> 1)};
                float f = ((j & 1) ? x - ix : 1 - x + ix) * ((j >> 1) ? y - iy : 1 - y + iy);
                BOOL zero = NO;
                for (int u = 0; u < 2; u++) {
                    int z = a[u];
                    if (k == 0)
                        z = ((z % 4) + 4) % 4;
                    else if (k == 1) {
                        z = ((z % 8) + 8) % 8;
                        if (z > 3)
                            z = 7 - z;
                    } else if (z < 0 || z > 3) {
                        zero |= k == 3;
                        z = MIN(3, MAX(0, z));
                    }
                    a[u] = z;
                }
                w += zero ? 0 : f * (a[1] * 4 + a[0]);
            }
            NEED(fabsf(q[(i * 4 + k) * 4] - w) < .12, @"%s, point %d: %g not %g", n[k], i, q[(i * 4 + k) * 4], w);
        }
    SAY(@"linear with repeat, mirror, clamp, zero");
    return GT_PASS;
}
T(blits) {
    id<MTLBuffer> a = gt_buf(NULL, 65536), o = gt_buf(NULL, 65536);
    for (int i = 0; i < 65536; i++)
        ((uint8_t *)a.contents)[i] = i * 7;
    id<MTLTexture> t = gt_target(MTLPixelFormatRGBA8Unorm, 64, 64, 1, MTLStorageModePrivate),
                   u = gt_target(MTLPixelFormatRGBA8Unorm, 64, 64, 1, MTLStorageModePrivate);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
    [e copyFromBuffer:a
               sourceOffset:256
          sourceBytesPerRow:256
        sourceBytesPerImage:16384
                 sourceSize:MTLSizeMake(64, 64, 1)
                  toTexture:t
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [e copyFromTexture:t
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(3, 5, 0)
               sourceSize:MTLSizeMake(31, 29, 1)
                toTexture:u
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(7, 11, 0)];
    [e copyFromTexture:u
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(7, 11, 0)
                      sourceSize:MTLSizeMake(31, 29, 1)
                        toBuffer:o
               destinationOffset:512
          destinationBytesPerRow:256
        destinationBytesPerImage:256 * 29];
    [e fillBuffer:o range:NSMakeRange(61440, 4096) value:0xa5];
    [e copyFromBuffer:a sourceOffset:3 * 4 toBuffer:o destinationOffset:32768 size:1000];
    [e endEncoding];
    gt_run(b);
    const uint8_t *p = a.contents, *q = o.contents;
    for (int y = 0; y < 29; y++)
        NEED(!memcmp(q + 512 + y * 256, p + 256 + (y + 5) * 256 + 12, 31 * 4), @"row %d of the texture copies", y);
    NEED(q[61439] == 0 && q[61440] == 0xa5 && q[65535] == 0xa5, @"fill");
    NEED(!memcmp(q + 32768, p + 12, 1000) && q[33768] == 0, @"buffer copy");
    return GT_PASS;
}
T(binary_archive) {
    gt_can(gDev, @selector(newBinaryArchiveWithDescriptor:error:));
    NSError *e = nil;
    id<MTLBinaryArchive> a = [gDev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&e];
    NEED(a, @"no archive: %@", e.localizedDescription);
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = gt_fn(@"basic", @"square");
    NEED([a addComputePipelineFunctionsWithDescriptor:d error:&e], @"add: %@", e.localizedDescription);
    NSURL *u = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:@"gput.archive"]];
    [NSFileManager.defaultManager removeItemAtURL:u error:nil];
    NEED([a serializeToURL:u error:&e], @"serialize: %@", e.localizedDescription);
    NSNumber *n = nil;
    [u getResourceValue:&n forKey:NSURLFileSizeKey error:nil];
    MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
    ad.url = u;
    id<MTLBinaryArchive> r = [gDev newBinaryArchiveWithDescriptor:ad error:&e];
    NEED(r, @"read back: %@", e.localizedDescription);
    d.binaryArchives = @[ r ];
    id<MTLComputePipelineState> p = [gDev newComputePipelineStateWithDescriptor:d
                                                                        options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                     reflection:nil
                                                                          error:&e];
    BOOL hit = p != nil;
    if (!p)
        p = [gDev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
    NEED(p, @"pipeline with the archive: %@",
         e.localizedDescription); // (a Catalyst program misses on Apple's own Metal, a Mac program does not: said, not judged)
    id<MTLBuffer> o = gt_buf(NULL, 256);
    gt_kernel(p, @[ o ], MTLSizeMake(64, 1, 1), MTLSizeMake(32, 1, 1));
    NEED(((uint32_t *)o.contents)[9] == 88, @"wrong result");
    SAY(@"%@ bytes, read back: %@", n, hit ? @"found" : @"not found");
    return GT_PASS;
}
T(timestamps) {
    gt_can(gDev, @selector(counterSets));
    id<MTLCounterSet> s = nil;
    for (id<MTLCounterSet> c in gDev.counterSets)
        if ([c.name isEqual:MTLCommonCounterSetTimestamp])
            s = c;
    if (!s)
        gt_skip(@"no timestamp counter set (%lu sets)", (unsigned long)gDev.counterSets.count);
    if (![gDev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
        gt_skip(@"no sampling at stage boundaries");
    MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = s;
    d.sampleCount = 2;
    d.storageMode = MTLStorageModeShared;
    NSError *er = nil;
    id<MTLCounterSampleBuffer> c = [gDev newCounterSampleBufferWithDescriptor:d error:&er];
    NEED(c, @"no sample buffer: %@", er.localizedDescription);
    MTLComputePassDescriptor *p = [MTLComputePassDescriptor computePassDescriptor];
    p.sampleBufferAttachments[0].sampleBuffer = c;
    p.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
    p.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
    id<MTLComputePipelineState> k = gt_cps(@"basic", @"square");
    id<MTLBuffer> o = gt_buf(NULL, 4 << 20);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoderWithDescriptor:p];
    [e setComputePipelineState:k];
    [e setBuffer:o offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(1 << 20, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    gt_run(b);
    NSData *r = [c resolveCounterRange:NSMakeRange(0, 2)];
    const MTLCounterResultTimestamp *t = r.bytes;
    NEED(r.length >= 16 && t[1].timestamp > t[0].timestamp && t[1].timestamp != MTLCounterErrorValue, @"timestamps do not grow");
    uint64_t pass = t[1].timestamp - t[0].timestamp;
    double took = (b.GPUEndTime - b.GPUStartTime) * 1e3;
    // A render pass, resolved by the GPU, between two readings of both clocks.
    d.sampleCount = 6;
    c = [gDev newCounterSampleBufferWithDescriptor:d error:&er];
    NEED(c, @"no second sample buffer");
    MTLTimestamp cpu[2], gpu[2];
    [gDev sampleTimestamps:&cpu[0] gpuTimestamp:&gpu[0]];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:256 height:256 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = [gDev newTextureWithDescriptor:td];
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    MTLRenderPassSampleBufferAttachmentDescriptor *a = rp.sampleBufferAttachments[0];
    a.sampleBuffer = c;
    a.startOfVertexSampleIndex = 0;
    a.endOfVertexSampleIndex = 1;
    a.startOfFragmentSampleIndex = 2;
    a.endOfFragmentSampleIndex = 3;
    id<MTLBuffer> to = gt_buf(NULL, 64);
    b = [gQ commandBuffer];
    simd_float4 corner[3] = {{-1, 1, 0, 1}, {1, 1, 0, 1}, {-1, -1, 0, 1}}, red = {1, 0, 0, 1};
    id<MTLRenderCommandEncoder> draw = [b renderCommandEncoderWithDescriptor:rp];
    [draw setRenderPipelineState:gt_rps(gt_rpd(@"basic", @"vs_pos", @"fs_color", MTLPixelFormatRGBA8Unorm))];
    [draw setVertexBytes:corner length:sizeof corner atIndex:0];
    [draw setVertexBytes:&red length:sizeof red atIndex:1];
    [draw setFragmentBytes:&red length:sizeof red atIndex:0];
    [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [draw endEncoding];
    id<MTLBlitCommandEncoder> q = [b blitCommandEncoder];
    [q endEncoding];
    gt_run(b);
    b = [gQ commandBuffer];
    q = [b blitCommandEncoder];
    [q resolveCounters:c inRange:NSMakeRange(0, 4) destinationBuffer:to destinationOffset:16];
    [q endEncoding];
    gt_run(b);
    [gDev sampleTimestamps:&cpu[1] gpuTimestamp:&gpu[1]];
    const uint64_t *p2 = to.contents;
    r = [c resolveCounterRange:NSMakeRange(0, 4)];
    t = r.bytes;
    NEED(t[2].timestamp == p2[4] && t[3].timestamp == p2[5], @"the GPU resolves %llu %llu, the CPU %llu %llu", p2[4], p2[5], t[2].timestamp,
         t[3].timestamp);
    NEED(p2[4] != MTLCounterErrorValue && p2[5] != MTLCounterErrorValue && p2[5] >= p2[4], @"the fragment stage took from %llu to %llu", p2[4],
         p2[5]);
    NEED(p2[4] >= gpu[0] && p2[5] <= gpu[1], @"samples %llu %llu outside of %llu to %llu", p2[4], p2[5], gpu[0], gpu[1]);
    if (pass / 1e6 > took * 1.05 + .02 || pass / 1e6 < took * .01) {
        SAY(@"the pass took %llu ns in a command buffer of %.3f ms", pass, took);
        return GT_FAIL;
    }
    SAY(@"pass %llu ns, command buffer %.3f ms; GPU to CPU clock %.4f", pass, took, (double)(gpu[1] - gpu[0]) / (cpu[1] - cpu[0]));
    return GT_PASS;
}
const GTest gt_info[] = {{"info.device", device}, {"info.families", families}, {"info.limits", limits}, {"info.flags", flags}, {0}};
// Dynamic libraries: from source, one that uses another, loaded from a file by a kernel and by both stages of a drawing, and preloaded in place
// of the one a function was built against.
static id<MTLLibrary> dy_source(NSString *text, NSString *install, NSArray *with) {
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion3_1;
    if (install) {
        o.libraryType = MTLLibraryTypeDynamic;
        o.installName = install;
    }
    if (with)
        o.libraries = with;
    NSError *e = nil;
    id<MTLLibrary> l = [gDev newLibraryWithSource:F(@"#include <metal_stdlib>\nusing namespace metal;\n%@", text) options:o error:&e];
    NEED(l, @"source of %@: %@", install ?: @"the user", e.localizedDescription);
    return l;
}
static float called(id<MTLLibrary> user, NSArray *preloaded) {
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = [user newFunctionWithName:@"k"];
    if (preloaded)
        d.preloadedLibraries = preloaded;
    NSError *e = nil;
    id<MTLComputePipelineState> p = [gDev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
    NEED(p, @"kernel: %@", e.localizedDescription);
    id<MTLBuffer> b = gt_buf(NULL, 64);
    gt_kernel(p, @[ b ], MTLSizeMake(4, 1, 1), MTLSizeMake(1, 1, 1));
    return ((float *)b.contents)[3];
}
T(dynamic_library) {
    if (!gDev.supportsDynamicLibraries)
        gt_skip(@"supportsDynamicLibraries is NO");
    NSString *pa = [NSTemporaryDirectory() stringByAppendingPathComponent:@"gt-a.metallib"],
             *pb = [NSTemporaryDirectory() stringByAppendingPathComponent:@"gt-b.metallib"];
    NSError *e = nil;
    NSURL *ua = [NSURL fileURLWithPath:pa], *ub = [NSURL fileURLWithPath:pb]; // Metal finds a library by its install name, also one in memory
    id<MTLDynamicLibrary> a = [gDev newDynamicLibrary:dy_source(@"extern float twice(float x); float twice(float x) { return x * 2; }", pa, nil)
                                                error:&e];
    NEED(a, @"a: %@", e.localizedDescription);
    NEED([a serializeToURL:ua error:&e], @"writing a: %@", e.localizedDescription);
    id<MTLDynamicLibrary> b =
        [gDev newDynamicLibrary:dy_source(@"extern float twice(float); extern float more(float x); float more(float x) { return twice(x) + 1; }", pb,
                                          @[ a ])
                          error:&e];
    NEED(b, @"b: %@", e.localizedDescription);
    NEED([b.installName isEqual:pb], @"install name %@", b.installName);
    NEED([b serializeToURL:ub error:&e], @"writing b: %@", e.localizedDescription);
    NSString *user =
        @"extern float more(float); kernel void k(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = more(float(i)); }\n"
         "struct V { float4 p [[position]]; float c; }; vertex V v(uint i [[vertex_id]]) { return { float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1), "
         "more(-.25) }; }\n"
         "fragment float4 f(V v [[stage_in]]) { return float4(v.c, more(-.375), 0, 1); }";
    id<MTLLibrary> ul = dy_source(user, nil, @[ b ]);
    float x = called(ul, nil);
    NEED(x == 7, @"by the install names: %g, not 7", x);
    id<MTLDynamicLibrary> fa = [gDev newDynamicLibraryWithURL:ua error:&e];
    NEED(fa, @"reading a: %@", e.localizedDescription);
    id<MTLDynamicLibrary> fb = [gDev newDynamicLibraryWithURL:ub error:&e];
    NEED(fb, @"reading b: %@", e.localizedDescription);
    x = called(ul, @[ fb, fa ]);
    NEED(x == 7, @"preloaded: %g, not 7", x);
    id<MTLDynamicLibrary> other =
        [gDev newDynamicLibrary:dy_source(@"extern float more(float x); float more(float x) { return x * 10; }", @"/other.metallib", nil) error:&e];
    NEED(other, @"other: %@", e.localizedDescription);
    x = called(ul, @[ other ]);
    SAY(@"another preloaded: %g; ", x);
    NEED(x == 30, @"another preloaded: %g, not 30", x);
    if (!gDev.supportsRenderDynamicLibraries) {
        SAY(@"not in drawings");
        return GT_PASS;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [ul newFunctionWithName:@"v"];
    d.fragmentFunction = [ul newFunctionWithName:@"f"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> p = gt_rps(d);
    id<MTLTexture> t = gt_target(MTLPixelFormatRGBA8Unorm, 64, 64, 1, MTLStorageModePrivate);
    id<MTLCommandBuffer> c = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> r = [c renderCommandEncoderWithDescriptor:gt_pass(t, MTLClearColorMake(0, 0, 0, 0))];
    [r setRenderPipelineState:p];
    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [r endEncoding];
    gt_run(c);
    gt_px(gt_read(t, 4), 64, 30, 30, (float[]){.5f, .25f, 0, 1}, 2, @"drawing");
    return GT_PASS;
}
const GTest gt_core[] = {{"core.dynamic_library", dynamic_library},
                         {"compute.basic", basic},
                         {"compute.thread_ids", thread_ids},
                         {"compute.constants", constants},
                         {"compute.maths", maths},
                         {"compute.integers", integers},
                         {"compute.source", source},
                         {"compute.indirect", indirect},
                         {"compute.indirect_region", indirect_region},
                         {"compute.barriers", barriers},
                         {"compute.icb", icb_gpu_heapless},
                         {"atomic.basic", atomics},
                         {"atomic.group_memory", group_memory},
                         {"atomic.float", atomic_float},
                         {"atomic.64bit", atomic_64},
                         {"atomic.texture", atomic_texture},
                         {"device.queries", queries},
                         {"simd.group", simd},
                         {"simd.shift", simd_shift},
                         {"simd.matrix", simd_matrix},
                         {"fptr.compute", function_table},
                         {"fptr.binary", function_table_binary},
                         {"fptr.render", function_table_render},
                         {"args.encoder", argument_encoder},
                         {"args.bindless", bindless},
                         {"args.residency_set", residency_set},
                         {"heap.automatic", heap},
                         {"heap.placement", heap_placement},
                         {"sync.fence", fence},
                         {"sync.event", event},
                         {"sync.shared_event", shared_event},
                         {"texture.read_write", texture_rw},
                         {"texture.buffer", texture_buffer},
                         {"texture.kinds", texture_kinds},
                         {"texture.samplers", samplers},
                         {"blit.copies", blits},
                         {"pipeline.archive", binary_archive},
                         {"counter.timestamps", timestamps},
                         {0}};
