// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// The render side that every device has: read back and compared with arithmetic.
#import "gt.h"
#define RGBA8 MTLPixelFormatRGBA8Unorm
static const MTLClearColor kBlack = {0, 0, 0, 1};
static GRect box(float x0, float y0, float x1, float y1, float r, float g, float b, float a, float z) {
    GRect q = {.box = {x0, y0, x1, y1}, .color = {r, g, b, a}, .z = z};
    return q;
}
static id<MTLTexture> priv(MTLPixelFormat f, int n, int s) { return gt_target(f, n, n, s, MTLStorageModePrivate); }
static void rects(id<MTLRenderCommandEncoder> e, const GRect *r, int n) {
    [e setVertexBytes:r length:n * sizeof *r atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:n];
}

T(triangle) { // which way is up, which pixels a triangle takes, a shared target read by the CPU itself
    simd_float4 p[3] = {{-1, 1, 0, 1}, {1, 1, 0, 1}, {-1, -1, 0, 1}};
    id<MTLTexture> t = gt_target(RGBA8, 64, 64, 1, MTLStorageModeShared);
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"basic", @"vs_pos", @"fs_color", RGBA8));
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
    [e setRenderPipelineState:k];
    [e setVertexBytes:p length:sizeof p atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    NSMutableData *cpu = [NSMutableData dataWithLength:64 * 64 * 4];
    [t getBytes:cpu.mutableBytes bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    NSData *gpu = gt_read(t, 4);
    int wrong = 0;
    for (int i = 0; i < 4096; i++) {
        int x = i % 64, y = i / 64;
        if (x + y == 63)
            continue;
        wrong += (((uint8_t *)cpu.bytes)[i * 4] == 255) != (x + y < 63);
    }
    NEED(!wrong, @"%d of 4096 pixels wrong", wrong);
    NEED([cpu isEqual:gpu], @"getBytes and the blit differ");
    return GT_PASS;
}
T(instancing) { // 16 squares, base instance, then indexed with a base vertex
    GRect r[20];
    for (int i = 0; i < 20; i++) {
        int c = i - 4;
        r[i] = box((c & 3) * .5f - 1, 1 - (c >> 2) * .5f, (c & 3) * .5f - .75f, .75f - (c >> 2) * .5f, (c & 3) / 3.f, (c >> 2) / 3.f, 1, 1, 0);
    }
    id<MTLTexture> t = priv(RGBA8, 64, 1);
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8));
    id<MTLBuffer> rb = gt_buf(r, sizeof r);
    for (int way = 0; way < 2; way++) {
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
        [e setRenderPipelineState:k];
        [e setVertexBuffer:rb offset:0 atIndex:0];
        if (!way)
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:16 baseInstance:4];
        else {
            uint16_t ix[8] = {9, 9, 0, 1, 2, 3, 4, 5};
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                          indexCount:6
                           indexType:MTLIndexTypeUInt16
                         indexBuffer:gt_buf(ix, 16)
                   indexBufferOffset:4
                       instanceCount:16
                          baseVertex:6
                        baseInstance:4];
        }
        [e endEncoding];
        gt_run(b);
        NSData *d = gt_read(t, 4);
        for (int i = 0; i < 256; i++) {
            int x = i % 16, y = i / 16, on = x % 4 < 2 && y % 4 < 2;
            gt_px(d, 64, x * 4 + 2, y * 4 + 2, on ? (float[]){x / 4 / 3.f, y / 4 / 3.f, 1, 1} : (float[]){0, 0, 0, 1}, 1,
                  way ? @"indexed" : @"plain");
        }
    }
    SAY(@"base instance, base vertex, index offset");
    return GT_PASS;
}
T(vertex_fetch) {
    struct {
        float p[3];
        uint8_t c[4];
    } q[4] = {{{-1, 1, 0}, {255, 0, 51, 255}}, {{0, 1, 0}, {255, 0, 51, 255}}, {{-1, 0, 0}, {255, 0, 51, 255}}, {{0, 0, 0}, {255, 0, 51, 255}}};
    __fp16 m[4][2] = {{0, 0}, {1, 0}, {0, -1}, {0, 0}};
    uint16_t ix[4] = {0, 1, 2, 3};
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_fetch", @"fs_color", RGBA8);
    MTLVertexDescriptor *vd = [MTLVertexDescriptor new];
    vd.attributes[0].format = MTLVertexFormatFloat3;
    vd.attributes[0].bufferIndex = 1;
    vd.attributes[1].format = MTLVertexFormatUChar4Normalized;
    vd.attributes[1].offset = 12;
    vd.attributes[1].bufferIndex = 1;
    vd.attributes[2].format = MTLVertexFormatHalf2;
    vd.attributes[2].bufferIndex = 2;
    vd.layouts[1].stride = 16;
    vd.layouts[2].stride = 4;
    vd.layouts[2].stepFunction = MTLVertexStepFunctionPerInstance;
    d.vertexDescriptor = vd;
    id<MTLRenderPipelineState> k = gt_rps(d);
    id<MTLTexture> t = priv(RGBA8, 32, 1);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
    [e setRenderPipelineState:k];
    [e setVertexBytes:q length:sizeof q atIndex:1];
    [e setVertexBytes:m length:sizeof m atIndex:2];
    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                  indexCount:4
                   indexType:MTLIndexTypeUInt16
                 indexBuffer:gt_buf(ix, 8)
           indexBufferOffset:0
               instanceCount:3];
    [e endEncoding];
    gt_run(b);
    NSData *r = gt_read(t, 4);
    for (int i = 0; i < 64; i++) {
        int x = i % 8, y = i / 8;
        gt_px(r, 32, x * 4 + 2, y * 4 + 2, x < 4 || y < 4 ? (float[]){1, 0, .2f, 1} : (float[]){0, 0, 0, 1}, 1, @"pixel");
    }
    SAY(@"float3, uchar4 normalized, half2 per instance, strip");
    return GT_PASS;
}
T(draw_indirect) {
    GRect r[4];
    for (int i = 0; i < 4; i++)
        r[i] = box(i * .5f - 1, 1, i * .5f - .5f, -1, i / 3.f, 1, 0, 1, 0);
    id<MTLBuffer> a = gt_buf(NULL, 64);
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8));
    id<MTLComputePipelineState> w = gt_cps(@"basic", @"args_draw");
    uint16_t ix[12] = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 0};
    for (int way = 0; way < 2; way++) {
        id<MTLTexture> t = priv(RGBA8, 32, 1);
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLComputeCommandEncoder> c = [b computeCommandEncoder];
        [c setComputePipelineState:w];
        [c setBuffer:a offset:0 atIndex:0];
        [c dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [c endEncoding];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
        [e setRenderPipelineState:k];
        [e setVertexBytes:r length:sizeof r atIndex:0];
        if (!way)
            [e drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:a indirectBufferOffset:0];
        else
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                           indexType:MTLIndexTypeUInt16
                         indexBuffer:gt_buf(ix, 24)
                   indexBufferOffset:8
                      indirectBuffer:a
                indirectBufferOffset:16];
        [e endEncoding];
        gt_run(b);
        NSData *d = gt_read(t, 4);
        for (int i = 0; i < 8; i++)
            gt_px(d, 32, i * 4 + 2, 16, i / 2 >= way ? (float[]){i / 2 / 3.f, 1, 0, 1} : (float[]){0, 0, 0, 1}, 1, way ? @"indexed" : @"plain");
    }
    SAY(@"arguments from the GPU in the same command buffer");
    return GT_PASS;
}
T(icb) {
    GRect r[8];
    for (int i = 0; i < 8; i++)
        r[i] = box(i * .25f - 1, 1, i * .25f - .75f, -1, i / 7.f, 1, 0, 1, 0);
    id<MTLBuffer> rb = gt_buf(r, sizeof r);
    MTLRenderPipelineDescriptor *pd = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
    pd.supportIndirectCommandBuffers = YES;
    id<MTLRenderPipelineState> k = gt_rps(pd);
    MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeDraw;
    d.inheritPipelineState = YES;
    d.inheritBuffers = NO;
    d.maxVertexBufferBindCount = 1;
    d.maxFragmentBufferBindCount = 0;
    gt_can(gDev, @selector(newIndirectCommandBufferWithDescriptor:maxCommandCount:options:));
    for (int way = 0; way < 2; way++) {
        id<MTLIndirectCommandBuffer> ic = [gDev newIndirectCommandBufferWithDescriptor:d maxCommandCount:8 options:0];
        NEED(ic, @"no indirect command buffer");
        id<MTLTexture> t = priv(RGBA8, 32, 1);
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        if (!way)
            for (int i = 0; i < 8; i++) {
                id<MTLIndirectRenderCommand> c = [ic indirectRenderCommandAtIndex:i];
                if (i % 4 == 3) {
                    [c reset];
                    continue;
                }
                [c setVertexBuffer:rb offset:i * sizeof *r atIndex:0];
                [c drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:1 baseInstance:0];
            }
        else {
            id<MTLFunction> f = gt_fn(@"icb", @"encode");
            id<MTLComputePipelineState> cp = gt_cps(@"icb", @"encode");
            id<MTLArgumentEncoder> ae = [f newArgumentEncoderWithBufferIndex:0];
            id<MTLBuffer> ab = gt_buf(NULL, ae.encodedLength);
            [ae setArgumentBuffer:ab offset:0];
            [ae setIndirectCommandBuffer:ic atIndex:0];
            id<MTLComputeCommandEncoder> c = [b computeCommandEncoder];
            [c setComputePipelineState:cp];
            [c setBuffer:ab offset:0 atIndex:0];
            [c setBuffer:rb offset:0 atIndex:1];
            [c useResource:ic usage:MTLResourceUsageWrite];
            [c dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
            [c endEncoding];
        }
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
        [e setRenderPipelineState:k];
        [e useResource:rb usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        [e executeCommandsInBuffer:ic withRange:NSMakeRange(0, 8)];
        [e endEncoding];
        gt_run(b);
        NSData *q = gt_read(t, 4);
        for (int i = 0; i < 8; i++)
            gt_px(q, 32, i * 4 + 2, 9, i % 4 == 3 ? (float[]){0, 0, 0, 1} : (float[]){i / 7.f, 1, 0, 1}, 1,
                  way ? @"encoded by the GPU" : @"encoded by the CPU");
    }
    SAY(@"8 draws, encoded by the CPU and by the GPU");
    return GT_PASS;
}
// What a function of icb.metal needs to encode IC: its argument buffer, with PIPELINES after the commands.
static void encode_commands(id<MTLCommandBuffer> b, NSString *name, id<MTLIndirectCommandBuffer> ic, NSArray *pipelines,
                            NSArray<id<MTLBuffer>> *buffers, int n) {
    id<MTLArgumentEncoder> ae = [gt_fn(@"icb", name) newArgumentEncoderWithBufferIndex:0];
    id<MTLBuffer> ab = gt_buf(NULL, ae.encodedLength);
    [ae setArgumentBuffer:ab offset:0];
    [ae setIndirectCommandBuffer:ic atIndex:0];
    for (int i = 0; i < (int)pipelines.count; i++)
        if ([pipelines[i] conformsToProtocol:@protocol(MTLRenderPipelineState)])
            [ae setRenderPipelineState:pipelines[i] atIndex:1 + i];
        else
            [ae setComputePipelineState:pipelines[i] atIndex:1 + i];
    id<MTLComputeCommandEncoder> c = [b computeCommandEncoder];
    [c setComputePipelineState:gt_cps(@"icb", name)];
    [c setBuffer:ab offset:0 atIndex:0];
    for (int i = 0; i < (int)buffers.count; i++)
        [c setBuffer:buffers[i] offset:0 atIndex:1 + i];
    [c useResource:ic usage:MTLResourceUsageWrite];
    [c dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [c endEncoding];
}
T(icb_draws) { // the GPU chooses pipelines, buffers of both stages, indices of both sizes, and how many commands run
    GRect r[8];
    simd_float4 q[8][4][2], tints[8];
    for (int i = 0; i < 8; i++) {
        r[i] = box(i * .25f - 1, 1, i * .25f - .75f, -1, i / 7.f, 0, 0, 1, 0);
        tints[i] = (simd_float4){0, i / 14.f, 0, 0};
        for (int k = 0; k < 4; k++) {
            q[i][k][0] = (simd_float4){(i + (k & 1)) * .25f - 1, k >> 1 ? -1 : 1, 0, 1};
            q[i][k][1] = (simd_float4){i / 7.f, 0, 1, 1};
        }
    }
    uint16_t small[8] = {9, 0, 1, 2, 2, 1, 3, 9};
    uint32_t large[6] = {9, 0, 1, 2, 3, 9};
    id<MTLBuffer> rb = gt_buf(r, sizeof r), qb = gt_buf(q, sizeof q), sb = gt_buf(small, sizeof small), lb = gt_buf(large, sizeof large),
                  tb = gt_buf(tints, sizeof tints);
    MTLRenderPipelineDescriptor *a = gt_rpd(@"icb", @"vs_fetch", @"fs_tint", RGBA8);
    a.vertexFunction = gt_fn(@"basic", @"vs_rect");
    a.fragmentFunction = gt_fn(@"icb", @"fs_plain");
    a.supportIndirectCommandBuffers = YES;
    MTLRenderPipelineDescriptor *f = gt_rpd(@"icb", @"vs_fetch", @"fs_tint", RGBA8);
    f.supportIndirectCommandBuffers = YES;
    MTLVertexDescriptor *vd = [MTLVertexDescriptor new];
    for (int i = 0; i < 2; i++) {
        vd.attributes[i].format = MTLVertexFormatFloat4;
        vd.attributes[i].offset = 16 * i;
        vd.attributes[i].bufferIndex = 0;
    }
    vd.layouts[0].stride = 32;
    f.vertexDescriptor = vd;
    NSArray *pipelines = @[ gt_rps(a), gt_rps(f) ];
    MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
    d.inheritPipelineState = NO;
    d.inheritBuffers = NO;
    d.maxVertexBufferBindCount = 1;
    d.maxFragmentBufferBindCount = 1;
    for (int way = 0; way < 4; way++) {
        id<MTLIndirectCommandBuffer> ic = [gDev newIndirectCommandBufferWithDescriptor:d maxCommandCount:8 options:MTLResourceStorageModePrivate],
                                     copy = ic;
        NEED(ic, @"no indirect command buffer");
        id<MTLTexture> t = priv(RGBA8, 32, 1);
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        encode_commands(b, @"encode_draws", ic, pipelines, @[ rb, qb, sb, lb, tb ], 8);
        id<MTLBuffer> range = gt_buf(NULL, 32);
        int from = 0, to = 8;
        if (way == 1) {
            from = 1;
            to = 6;
            uint32_t x[2] = {from, to - from};
            id<MTLComputeCommandEncoder> c = [b computeCommandEncoder];
            [c setComputePipelineState:gt_cps(@"icb", @"write_range")];
            [c setBuffer:range offset:16 atIndex:0];
            [c setBytes:x length:8 atIndex:1];
            [c dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [c endEncoding];
        }
        if (way == 2) {
            copy = [gDev newIndirectCommandBufferWithDescriptor:d maxCommandCount:8 options:MTLResourceStorageModePrivate];
            from = 4;
            id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
            [c resetCommandsInBuffer:copy withRange:NSMakeRange(0, 8)];
            [c copyIndirectCommandBuffer:ic sourceRange:NSMakeRange(4, 4) destination:copy destinationIndex:4];
            [c optimizeIndirectCommandBuffer:copy withRange:NSMakeRange(0, 8)];
            [c endEncoding];
        }
        if (way == 3) {
            from = 3;
            id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
            [c resetCommandsInBuffer:ic withRange:NSMakeRange(0, 3)];
            [c endEncoding];
        }
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
        id<MTLResource> used[] = {rb, qb, sb, lb, tb};
        [e useResources:used count:5 usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
        if (way == 1)
            [e executeCommandsInBuffer:copy indirectBuffer:range indirectBufferOffset:16];
        else
            [e executeCommandsInBuffer:copy withRange:NSMakeRange(0, 8)];
        [e endEncoding];
        gt_run(b);
        NSData *p = gt_read(t, 4);
        for (int i = 0; i < 8; i++)
            gt_px(p, 32, i * 4 + 2, 9, i % 4 == 3 || i < from || i >= to ? (float[]){0, 0, 0, 1} : (float[]){i / 7.f, i / 14.f, i % 4 ? 1 : 0, 1}, 1,
                  (NSString *[]){@"all commands", @"a range from the GPU", @"copied commands", @"reset commands"}[way]);
    }
    SAY(@"2 pipelines, 3 kinds of draw, a range, copies and resets by the GPU");
    return GT_PASS;
}
T(icb_dispatches) { // kernels, buffers, threadgroup memory, sizes and barriers from the GPU
    uint32_t x[64];
    for (int i = 0; i < 64; i++)
        x[i] = i * i + 1;
    id<MTLBuffer> in = gt_buf(x, sizeof x), range = gt_buf((uint32_t[]){0, 6}, 8);
    NSMutableArray *pipelines = [NSMutableArray new];
    for (NSString *n in @[ @"first", @"second" ]) {
        MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = gt_fn(@"icb", n);
        pd.supportIndirectCommandBuffers = YES;
        id p = [gDev newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:nil];
        NEED(p, @"no pipeline");
        [pipelines addObject:p];
    }
    MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
    d.inheritPipelineState = NO;
    d.inheritBuffers = NO;
    d.maxKernelBufferBindCount = 2;
    d.maxKernelThreadgroupMemoryBindCount = 1;
    for (int way = 0; way < 2; way++) {
        id<MTLBuffer> o = gt_buf(NULL, 8 * 256);
        id<MTLIndirectCommandBuffer> ic = [gDev newIndirectCommandBufferWithDescriptor:d maxCommandCount:8 options:MTLResourceStorageModePrivate];
        NEED(ic, @"no indirect command buffer");
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        encode_commands(b, @"encode_work", ic, pipelines, @[ in, o ], 8);
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
        [e useResource:in usage:MTLResourceUsageRead];
        [e useResource:o usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        if (way)
            [e executeCommandsInBuffer:ic indirectBuffer:range indirectBufferOffset:0];
        else
            [e executeCommandsInBuffer:ic withRange:NSMakeRange(0, 8)];
        [e endEncoding];
        gt_run(b);
        const uint32_t *p = o.contents;
        for (int i = 0; i < 8; i++)
            for (int k = 0; k < 64; k++) {
                int all = 40 + i, from = k & ~15, n = MIN(16, all - from);
                uint32_t w = way && i >= 6 ? 0 : i % 2 == 0 ? x[k] * 3 : k < all ? x[from + n - 1 - (k - from)] * 3 + all * 1000 : 0;
                NEED(p[i * 64 + k] == w, @"%s: command %d [%d] %u not %u", way ? "range" : "all", i, k, p[i * 64 + k], w);
            }
    }
    SAY(@"8 dispatches of 2 kernels encoded by the GPU");
    return GT_PASS;
}
static GTStatus msaa(NSMutableString *v, int n) {
    if (![gDev supportsTextureSampleCount:n])
        gt_skip(@"supportsTextureSampleCount:%d is NO", n);
    simd_float4 p[3] = {{-.9f, -.83f, 0, 1}, {.91f, -.31f, 0, 1}, {-.17f, .93f, 0, 1}};
    id<MTLTexture> ms = priv(RGBA8, 64, n), t = priv(RGBA8, 64, 1), own = nil;
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_pos", @"fs_color", RGBA8);
    d.rasterSampleCount = n;
    id<MTLRenderPipelineState> k = gt_rps(d);
    MTLRenderPassDescriptor *rp = gt_pass(ms, MTLClearColorMake(0, 0, 0, 0));
    rp.colorAttachments[0].resolveTexture = t;
    rp.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setVertexBytes:p length:sizeof p atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    NSData *r = gt_read(t, 4);
    const uint8_t *q = r.bytes;
    int hist[17] = {0};
    double area = 0;
    for (int i = 0; i < 4096; i++) {
        double f = q[i * 4] / 255. * n;
        int l = (int)lround(f);
        NEED(fabs(f - l) < .02 * n, @"pixel %d is %d: not a multiple of 1/%d", i, q[i * 4], n);
        hist[l]++;
        area += f / n;
    }
    double w = fabs((p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y)) / 2 * 1024;
    NEED(fabs(area - w) < 12, @"area %.1f pixels, not %.1f", area, w);
    for (int l = 1; l < n; l++)
        NEED(hist[l] > 5, @"only %d edge pixels with %d of %d samples", hist[l], l, n);
    MTLTextureDescriptor *od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:64 height:64 mipmapped:NO];
    od.usage = MTLTextureUsageShaderWrite;
    own = [gDev newTextureWithDescriptor:od];
    gt_kernel(gt_cps(@"basic", @"average"), @[ ms, own ], MTLSizeMake(64, 64, 1), MTLSizeMake(8, 8, 1));
    NSData *o = gt_read(own, 4);
    for (int i = 0; i < 4096; i++)
        NEED(abs(((uint8_t *)o.bytes)[i * 4] - q[i * 4]) <= 1, @"pixel %d: the samples give %d, the resolve %d", i, ((uint8_t *)o.bytes)[i * 4],
             q[i * 4]);
    SAY(@"area %.1f of %.1f pixels, %d edge pixels", area, w, 4096 - hist[0] - hist[n]);
    return GT_PASS;
}
T(msaa2) { return msaa(v, 2); }
T(msaa4) { return msaa(v, 4); }
static GTStatus color8(NSMutableString *v, MTLPixelFormat fmt) {
    const simd_float4 p[3] = {{-.9f, -.83f, 0, 1}, {.91f, -.31f, 0, 1}, {-.17f, .93f, 0, 1}};
    id<MTLTexture> ms = priv(fmt, 64, 8), t = priv(fmt, 64, 1);
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_pos", @"fs_color", fmt);
    d.rasterSampleCount = 8;
    id<MTLRenderPipelineState> k = gt_rps(d);
    MTLRenderPassDescriptor *rp = gt_pass(ms, MTLClearColorMake(0, 0, 0, 0));
    rp.colorAttachments[0].resolveTexture = t;
    rp.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setVertexBytes:p length:sizeof p atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    id<MTLBuffer> raw = gt_buf(NULL, 4096 * 8 * 4), resolved = gt_buf(NULL, 4096 * 16);
    memset(raw.contents, 0xff, raw.length);
    gt_kernel(gt_cps(@"views", @"depths"), @[ ms, raw ], MTLSizeMake(64, 64, 1), MTLSizeMake(8, 8, 1));
    gt_kernel(gt_cps(@"format", @"readf"), @[ t, resolved ], MTLSizeMake(64, 64, 1), MTLSizeMake(8, 8, 1));
    int h[9] = {0};
    for (int i = 0; i < 4096; i++) {
        int n = 0;
        for (int j = 0; j < 8; j++) {
            float x = ((float *)raw.contents)[i * 8 + j];
            NEED(x == 0 || x == 1, @"invalid sample %d", j);
            n += x == 1;
        }
        float q = ((float *)resolved.contents)[4 * i];
        NEED(fabsf(q - n / 8.f) < .004f, @"bad resolve %d at %d", n, i);
        ++h[n];
    }
    for (int i = 0; i < 9; i++)
        NEED(h[i] > 5, @"missing level %d", i);
    return GT_PASS;
}
T(position8) { // the samples lie where the pass puts them: an edge at a quarter of each pixel
    const struct {
        MTLSamplePosition p[8];
        int left, top;
    } all[] = {{{{.0625, .0625}, {.125, .5}, {.1875, .625}, {.125, .75}, {.0625, .375}, {.75, .5}, {.5, .625}, {.875, .875}}, 5, 1},
               {{{.625, .125}, {.5, .1875}, {.75, .0625}, {.375, .125}, {.4375, .1875}, {.875, .125}, {.5625, .0625}, {.0625, .5}}, 1, 7}};
    for (int n = 0; n < 2; n++)
        for (int axis = 0; axis < 2; axis++) {
            id<MTLTexture> ms = priv(RGBA8, 32, 8), t = priv(RGBA8, 32, 1);
            MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
            d.rasterSampleCount = 8;
            id<MTLRenderPipelineState> k = gt_rps(d);
            MTLRenderPassDescriptor *rp = gt_pass(ms, MTLClearColorMake(0, 0, 0, 0));
            rp.colorAttachments[0].resolveTexture = t;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            [rp setSamplePositions:all[n].p count:8];
            const float edge = (8.25f / 32) * 2 - 1;
            GRect r = axis ? box(-1, 1, 1, -edge, 1, 1, 1, 1, 0) : box(-1, 1, edge, -1, 1, 1, 1, 1, 0);
            id<MTLCommandBuffer> b = [gQ commandBuffer];
            id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:k];
            rects(e, &r, 1);
            [e endEncoding];
            gt_run(b);
            NSData *q = gt_read(t, 4);
            const float w = (axis ? all[n].top : all[n].left) / 8.f;
            gt_px(q, 32, axis ? 5 : 8, axis ? 8 : 5, (float[]){w, w, w, w}, 1, F(@"set %d, axis %d", n, axis));
            gt_px(q, 32, axis ? 5 : 7, axis ? 7 : 5, (float[]){1, 1, 1, 1}, 0, @"inside");
            gt_px(q, 32, axis ? 5 : 9, axis ? 9 : 5, (float[]){0, 0, 0, 0}, 0, @"outside");
        }
    return GT_PASS;
}
T(sample8) {
    id<MTLTexture> target = priv(RGBA8, 8, 8);
    MTLRenderPipelineDescriptor *d = gt_rpd(@"views", @"vs_mapped", @"fs_covered", RGBA8);
    d.rasterSampleCount = 8;
    id<MTLRenderPipelineState> k = gt_rps(d);
    id<MTLBuffer> positions = gt_buf(NULL, 8 * sizeof(MTLSamplePosition));
    memset(positions.contents, 0xff, positions.length);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(target, MTLClearColorMake(0, 0, 0, 0))];
    [e setRenderPipelineState:k];
    [e setFragmentBuffer:positions offset:0 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    MTLSamplePosition expected[8], *actual = positions.contents;
    [gDev getDefaultSamplePositions:expected count:8];
    id<MTLBuffer> samples = gt_buf(NULL, 64 * 8 * sizeof(float));
    gt_kernel(gt_cps(@"views", @"depths"), @[ target, samples ], MTLSizeMake(8, 8, 1), MTLSizeMake(8, 8, 1));
    for (unsigned i = 0; i < 8; i++) {
        NEED(actual[i].x == expected[i].x && actual[i].y == expected[i].y, @"sample %u position (%g,%g) expected (%g,%g)", i, actual[i].x,
             actual[i].y, expected[i].x, expected[i].y);
        float value = ((0xa5 >> i) & 1) ? (i + 1) / 8.f : 0;
        for (unsigned p = 0; p < 64; p++) {
            float result = ((float *)samples.contents)[p * 8 + i];
            NEED(fabsf(result - value) < .004f, @"mask pixel %u sample %u got %g expected %g", p, i, result, value);
        }
    }
    return GT_PASS;
}
T(msaa8) {
    msaa(v, 8);
    sample8(v);
    const MTLPixelFormat formats[] = {MTLPixelFormatR8Unorm,  RGBA8, MTLPixelFormatBGRA8Unorm, MTLPixelFormatRGB10A2Unorm, MTLPixelFormatRGBA16Float,
                                      MTLPixelFormatRG32Float};
    for (unsigned i = 0; i < sizeof formats / sizeof *formats; i++)
        color8(v, formats[i]);
    if ([gDev areProgrammableSamplePositionsSupported])
        position8(v);
    return GT_PASS;
}

// A shader-controlled MRT experiment. The driver still rejects a single 128-bit
// multisample attachment at 8x, so the two physical attachments are explicit.
T(msaa_split) {
    if (![gDev supportsTextureSampleCount:8])
        gt_skip(@"requires 8x MSAA");
    enum { W = 37, H = 23 };
    for (int integer = 0; integer < 2; ++integer)
        @autoreleasepool {
            MTLPixelFormat fmt = integer ? MTLPixelFormatRG32Uint : MTLPixelFormatRG32Float;
            MTLRenderPipelineDescriptor *d = gt_rpd(@"split8", @"split_vs", integer ? @"split_uint" : @"split_float", fmt);
            d.colorAttachments[1].pixelFormat = fmt;
            d.rasterSampleCount = 8;
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            id<MTLRenderPipelineState> pso = gt_rps(d);
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionLess;
            dd.depthWriteEnabled = YES;
            id<MTLDepthStencilState> ds = [gDev newDepthStencilStateWithDescriptor:dd];
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
            NSMutableArray *args = [NSMutableArray array];
            for (int a = 0; a < 2; ++a) {
                MTLRenderPassColorAttachmentDescriptor *color = pass.colorAttachments[a];
                color.texture = gt_target(fmt, W, H, 8, MTLStorageModePrivate);
                color.loadAction = MTLLoadActionClear;
                color.clearColor = MTLClearColorMake(0, 0, 0, 0);
                color.storeAction = integer ? MTLStoreActionStore : MTLStoreActionStoreAndMultisampleResolve;
                if (!integer)
                    color.resolveTexture = gt_target(fmt, W, H, 1, MTLStorageModePrivate);
                [args addObject:color.texture];
            }
            if (!integer)
                for (int a = 0; a < 2; ++a)
                    [args addObject:pass.colorAttachments[a].resolveTexture];
            pass.depthAttachment.texture = gt_target(MTLPixelFormatDepth32Float, W, H, 8, MTLStorageModeMemoryless);
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.clearDepth = .5;
            pass.depthAttachment.storeAction = MTLStoreActionDontCare;
            id<MTLCommandBuffer> cb = [gQ commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
            [enc setDepthStencilState:ds];
            [enc setRenderPipelineState:pso];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            gt_run(cb);

            MTLPixelFormat output = integer ? MTLPixelFormatRGBA32Uint : MTLPixelFormatRGBA32Float;
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:output width:W height:H mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            id<MTLTexture> merged = [gDev newTextureWithDescriptor:td];
            id<MTLBuffer> raw = gt_buf(NULL, W * H * 8 * 16);
            NEED(ds && merged && raw, @"split resources");
            [args addObjectsFromArray:@[ merged, raw ]];
            gt_kernel(gt_cps(@"split8", integer ? @"join_uint" : @"join_float"), args, MTLSizeMake(W, H, 1), MTLSizeMake(8, 8, 1));
            NSData *done = gt_read(merged, 16);
            for (unsigned y = 0; y < H; ++y)
                for (unsigned x = 0; x < W; ++x) {
                    unsigned pixel = W * y + x;
                    float average[4] = {};
                    for (unsigned i = 0; i < 8; ++i) {
                        unsigned q = x + 64 * y + 4096 * i;
                        BOOL hit = !(x & 1) && ((0xa5u >> i) & 1);
                        uint32_t u[] = {0x81230000u + q, 0xffff0000u + q, q * 127 + 1, 0xa5000021u ^ q};
                        float f[] = {65536.f + q, -131072.f + 2.f * q, (q + 1) / 64.f, .5f + q / 65536.f};
                        for (unsigned lane = 0; lane < 4; ++lane) {
                            unsigned index = 4 * (8 * pixel + i) + lane;
                            if (integer) {
                                uint32_t want = hit ? u[lane] : 0;
                                NEED(((const uint32_t *)raw.contents)[index] == want, @"split uint pixel %u sample %u lane %u", pixel, i, lane);
                                if (!i)
                                    NEED(((const uint32_t *)done.bytes)[4 * pixel + lane] == want, @"split uint resolve %u lane %u", pixel, lane);
                            } else {
                                float want = hit ? f[lane] : 0.f;
                                NEED(((const float *)raw.contents)[index] == want, @"split float pixel %u sample %u lane %u", pixel, i, lane);
                                average[lane] += want / 8.f;
                            }
                        }
                    }
                    if (!integer)
                        for (unsigned lane = 0; lane < 4; ++lane)
                            NEED(((const float *)done.bytes)[4 * pixel + lane] == average[lane], @"split float resolve %u lane %u", pixel, lane);
                }
        }
    SAY(@"two RG32 targets, 8x, depth and mask, exact Float32 and UInt32 results");
    return GT_PASS;
}

T(msaa_memoryless) { // samples that never reach memory, with depth
    GRect r[2] = {box(-1, 1, 1, -1, 0, 1, 0, 1, .3f), box(-1, 1, 1, -1, 1, 0, 0, 1, .6f)};
    id<MTLTexture> ms = gt_target(RGBA8, 64, 64, 4, MTLStorageModeMemoryless),
                   z = gt_target(MTLPixelFormatDepth32Float, 64, 64, 4, MTLStorageModeMemoryless), t = priv(RGBA8, 64, 1);
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
    d.rasterSampleCount = 4;
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> k = gt_rps(d);
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    MTLRenderPassDescriptor *rp = gt_pass(ms, kBlack);
    rp.colorAttachments[0].resolveTexture = t;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.depthAttachment.texture = z;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setDepthStencilState:[gDev newDepthStencilStateWithDescriptor:dd]];
    rects(e, r, 2);
    [e endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 4096; i += 37)
        gt_px(q, 64, i % 64, i / 64, (float[]){0, 1, 0, 1}, 0, @"pixel");
    return GT_PASS;
}
T(depth) {
    MTLCompareFunction f[4] = {MTLCompareFunctionLess, MTLCompareFunctionGreaterEqual, MTLCompareFunctionEqual, MTLCompareFunctionAlways};
    float z[3] = {.25f, .75f, .5f};
    MTLPixelFormat zf[3] = {MTLPixelFormatDepth32Float, MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float_Stencil8};
    for (int m = 0; m < 3; m++) {
        MTLRenderPipelineDescriptor *pd = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
        pd.depthAttachmentPixelFormat = zf[m];
        if (m == 2)
            pd.stencilAttachmentPixelFormat = zf[m];
        id<MTLRenderPipelineState> k = gt_rps(pd);
        for (int c = 0; c < 4; c++) {
            if (m == 1 && c == 2)
                continue;
            id<MTLTexture> t = priv(RGBA8, 32, 1), d = priv(zf[m], 32, 1);
            MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
            rp.depthAttachment.texture = d;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp.depthAttachment.clearDepth = m == 1 ? .49 : .5;
            if (m == 2) {
                rp.stencilAttachment.texture = d;
                rp.stencilAttachment.loadAction = MTLLoadActionClear;
                rp.stencilAttachment.storeAction = MTLStoreActionStore;
            }
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = f[c];
            dd.depthWriteEnabled = YES;
            GRect r[3];
            for (int i = 0; i < 3; i++)
                r[i] = box(-1 + i * .5f, 1, i * .5f, -1, i == 0, i == 1, i == 2, 1, z[i]);
            id<MTLCommandBuffer> b = [gQ commandBuffer];
            id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:k];
            [e setDepthStencilState:[gDev newDepthStencilStateWithDescriptor:dd]];
            rects(e, r, 3);
            [e endEncoding];
            gt_run(b);
            NSData *q = gt_read(t, 4);
            id<MTLBuffer> o = gt_buf(NULL, 32 * 32 * 16);
            id<MTLComputePipelineState> rd = gt_cps(@"format", @"readd");
            gt_kernel(rd, @[ d, o ], MTLSizeMake(32, 32, 1), MTLSizeMake(8, 8, 1));
            for (int s = 0; s < 4; s++) {
                float now = m == 1 ? .49f : .5f;
                int col = -1;
                for (int i = 0; i < 3; i++)
                    if (s == i || s == i + 1) {
                        BOOL ok = c == 0 ? z[i] < now : c == 1 ? z[i] >= now : c == 2 ? z[i] == now : YES;
                        if (ok) {
                            now = z[i];
                            col = i;
                        }
                    }
                gt_px(q, 32, s * 8 + 4, 16, (float[]){col == 0, col == 1, col == 2, 1}, 0,
                      F(@"format %lu, function %lu", (unsigned long)zf[m], (unsigned long)f[c]));
                float got = ((float *)o.contents)[(16 * 32 + s * 8 + 4) * 4];
                NEED(fabsf(got - now) < 2e-5, @"format %lu, function %lu: depth %g not %g", (unsigned long)zf[m], (unsigned long)f[c], got, now);
            }
        }
    }
    SAY(@"D32, D16, D32S8 with less, greater-equal, equal, always; read by a shader");
    return GT_PASS;
}
T(stencil) { // write 5 where the first box is, count up in the second, draw where it is 6
    MTLPixelFormat zf = MTLPixelFormatDepth32Float_Stencil8;
    MTLRenderPipelineDescriptor *pd = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
    pd.depthAttachmentPixelFormat = pd.stencilAttachmentPixelFormat = zf;
    id<MTLRenderPipelineState> k = gt_rps(pd);
    id<MTLTexture> t = priv(RGBA8, 32, 1), d = priv(zf, 32, 1);
    MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
    rp.depthAttachment.texture = d;
    rp.stencilAttachment.texture = d;
    rp.stencilAttachment.loadAction = MTLLoadActionClear;
    rp.stencilAttachment.storeAction = MTLStoreActionStore;
    rp.stencilAttachment.clearStencil = 1;
    id<MTLDepthStencilState> s[3];
    MTLStencilOperation op[3] = {MTLStencilOperationReplace, MTLStencilOperationIncrementClamp, MTLStencilOperationKeep};
    for (int i = 0; i < 3; i++) {
        MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
        sd.stencilCompareFunction = i == 2 ? MTLCompareFunctionEqual : MTLCompareFunctionAlways;
        sd.depthStencilPassOperation = op[i];
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.frontFaceStencil = dd.backFaceStencil = sd;
        s[i] = [gDev newDepthStencilStateWithDescriptor:dd];
    }
    GRect a = box(-1, 1, .5f, -1, 0, 0, 0, 1, 0), c = box(-.5f, 1, 1, -1, 0, 0, 0, 1, 0), f = box(-1, 1, 1, -1, 1, .4f, 0, 1, 0);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setStencilReferenceValue:5];
    [e setDepthStencilState:s[0]];
    rects(e, &a, 1);
    [e setDepthStencilState:s[1]];
    rects(e, &c, 1);
    [e setStencilReferenceValue:6];
    [e setDepthStencilState:s[2]];
    rects(e, &f, 1);
    [e endEncoding];
    id<MTLBuffer> o = gt_buf(NULL, 32 * 256);
    id<MTLBlitCommandEncoder> bl = [b blitCommandEncoder];
    [bl copyFromTexture:d
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(32, 32, 1)
                        toBuffer:o
               destinationOffset:0
          destinationBytesPerRow:256
        destinationBytesPerImage:8192
                         options:MTLBlitOptionStencilFromDepthStencil];
    [bl endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    const uint8_t w[4] = {5, 6, 6, 2};
    for (int i = 0; i < 4; i++) {
        gt_px(q, 32, i * 8 + 4, 16, w[i] == 6 ? (float[]){1, .4f, 0, 1} : (float[]){0, 0, 0, 1}, 1, @"pixel");
        uint8_t g = ((uint8_t *)o.contents)[16 * 256 + i * 8 + 4];
        NEED(g == w[i], @"stencil %d not %d", g, w[i]);
    }
    return GT_PASS;
}
typedef MTLBlendFactor BF;
static float factor(BF f, const float *s, const float *d, const float *k, int i) {
    switch (f) {
    case MTLBlendFactorZero:
        return 0;
    case MTLBlendFactorOne:
        return 1;
    case MTLBlendFactorSourceAlpha:
        return s[3];
    case MTLBlendFactorOneMinusSourceAlpha:
        return 1 - s[3];
    case MTLBlendFactorDestinationColor:
        return d[i];
    case MTLBlendFactorOneMinusDestinationAlpha:
        return 1 - d[3];
    case MTLBlendFactorSourceColor:
        return s[i];
    case MTLBlendFactorBlendColor:
        return k[i];
    case MTLBlendFactorSourceAlphaSaturated:
        return i == 3 ? 1 : fminf(s[3], 1 - d[3]);
    default:
        return 0;
    }
}
T(blending) {
    struct {
        BF sc, dc, sa, da;
        MTLBlendOperation c, a;
    } m[] = {{MTLBlendFactorSourceAlpha, MTLBlendFactorOneMinusSourceAlpha, MTLBlendFactorOne, MTLBlendFactorOneMinusSourceAlpha, 0, 0},
             {MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendFactorOne, 0, 0},
             {MTLBlendFactorDestinationColor, MTLBlendFactorZero, MTLBlendFactorOne, MTLBlendFactorZero, 0, 0},
             {MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationReverseSubtract, MTLBlendOperationMax},
             {MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationMin, MTLBlendOperationSubtract},
             {MTLBlendFactorBlendColor, MTLBlendFactorSourceColor, MTLBlendFactorZero, MTLBlendFactorOne, 0, 0},
             {MTLBlendFactorSourceAlphaSaturated, MTLBlendFactorOneMinusDestinationAlpha, MTLBlendFactorOne, MTLBlendFactorZero,
              MTLBlendOperationSubtract, 0}};
    const float s[4] = {.8f, .3f, .1f, .6f}, d[4] = {.2f, .5f, .9f, .7f}, k[4] = {.5f, .25f, .75f, .1f};
    GRect r = box(-1, 1, 1, -1, s[0], s[1], s[2], s[3], 0);
    MTLPixelFormat pf[2] = {RGBA8, MTLPixelFormatRGBA16Float};
    for (int f = 0; f < 2; f++)
        for (int i = 0; i < 7; i++) {
            MTLRenderPipelineDescriptor *p = gt_rpd(@"basic", @"vs_rect", @"fs_color", pf[f]);
            MTLRenderPipelineColorAttachmentDescriptor *c = p.colorAttachments[0];
            c.blendingEnabled = YES;
            c.sourceRGBBlendFactor = m[i].sc;
            c.destinationRGBBlendFactor = m[i].dc;
            c.sourceAlphaBlendFactor = m[i].sa;
            c.destinationAlphaBlendFactor = m[i].da;
            c.rgbBlendOperation = m[i].c;
            c.alphaBlendOperation = m[i].a;
            id<MTLRenderPipelineState> ps = gt_rps(p);
            id<MTLTexture> t = priv(pf[f], 16, 1);
            id<MTLCommandBuffer> b = [gQ commandBuffer];
            id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, MTLClearColorMake(d[0], d[1], d[2], d[3]))];
            [e setRenderPipelineState:ps];
            [e setBlendColorRed:k[0] green:k[1] blue:k[2] alpha:k[3]];
            rects(e, &r, 1);
            [e endEncoding];
            gt_run(b);
            NSData *q = gt_read(t, f ? 8 : 4);
            for (int j = 0; j < 4; j++) {
                float x = s[j], y = d[j];
                MTLBlendOperation o = j == 3 ? m[i].a : m[i].c;
                if (o != MTLBlendOperationMin && o != MTLBlendOperationMax) {
                    x *= factor(j == 3 ? m[i].sa : m[i].sc, s, d, k, j);
                    y *= factor(j == 3 ? m[i].da : m[i].dc, s, d, k, j);
                }
                float w = o == MTLBlendOperationAdd               ? x + y
                          : o == MTLBlendOperationSubtract        ? x - y
                          : o == MTLBlendOperationReverseSubtract ? y - x
                          : o == MTLBlendOperationMin             ? MIN(x, y)
                                                                  : MAX(x, y);
                float g = f ? ((__fp16 *)q.bytes)[(5 * 16 + 5) * 4 + j] : ((uint8_t *)q.bytes)[(5 * 16 + 5) * 4 + j] / 255.f;
                if (!f)
                    w = MIN(1, MAX(0, w));
                NEED(fabsf(g - w) < (f ? .004f : .0085f), @"%s, mode %d, channel %d: %g not %g", f ? "RGBA16Float" : "RGBA8", i, j, g, w);
            }
        }
    SAY(@"7 modes in RGBA8 and RGBA16Float");
    return GT_PASS;
}
T(targets) { // two attachments, write masks, scissor, viewport
    MTLRenderPipelineDescriptor *p = gt_rpd(@"basic", @"vs_rect", @"fs_two", RGBA8);
    p.colorAttachments[1].pixelFormat = MTLPixelFormatBGRA8Unorm;
    p.colorAttachments[1].writeMask = MTLColorWriteMaskGreen | MTLColorWriteMaskAlpha;
    id<MTLRenderPipelineState> k = gt_rps(p);
    id<MTLTexture> t = priv(RGBA8, 32, 1), u = priv(MTLPixelFormatBGRA8Unorm, 32, 1);
    MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
    rp.colorAttachments[1].texture = u;
    rp.colorAttachments[1].loadAction = MTLLoadActionClear;
    rp.colorAttachments[1].storeAction = MTLStoreActionStore;
    rp.colorAttachments[1].clearColor = MTLClearColorMake(1, 0, 0, 0);
    GRect r = box(-1, 1, 1, -1, .2f, .4f, .6f, .8f, 0);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setViewport:(MTLViewport){8, 0, 24, 32, 0, 1}];
    [e setScissorRect:(MTLScissorRect){0, 0, 24, 16}];
    rects(e, &r, 1);
    [e endEncoding];
    gt_run(b);
    NSData *a = gt_read(t, 4), *c = gt_read(u, 4);
    for (int i = 0; i < 64; i++) {
        int x = i % 8 * 4 + 2, y = i / 8 * 4 + 2, in = x >= 8 && x < 24 && y < 16;
        gt_px(a, 32, x, y, in ? (float[]){.2f, .4f, .6f, .8f} : (float[]){0, 0, 0, 1}, 1, @"first");
        gt_px(c, 32, x, y, in ? (float[]){0, .6f, 1, .2f} : (float[]){0, 0, 1, 0}, 1, @"second (BGRA)");
    }
    SAY(@"two attachments, write mask, scissor, viewport");
    return GT_PASS;
}
T(texturing) { // drawn into one, sampled by the next pass; depth compare; a view with a swizzle and sRGB
    GRect r = box(-1, 1, 0, -1, 1, .5f, 0, 1, .25f), all = box(-1, 1, 1, -1, 0, 0, 0, 0, 0);
    id<MTLTexture> t = nil, z = priv(MTLPixelFormatDepth32Float, 32, 1), o = priv(RGBA8, 32, 1);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:32 height:32 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    td.storageMode = MTLStorageModePrivate;
    t = [gDev newTextureWithDescriptor:td];
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> a = gt_rps(d), s = gt_rps(gt_rpd(@"basic", @"vs_rect", @"fs_tex", RGBA8)),
                               sh = gt_rps(gt_rpd(@"basic", @"vs_rect", @"fs_shadow", RGBA8));
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthWriteEnabled = YES;
    dd.depthCompareFunction = MTLCompareFunctionAlways;
    id<MTLSamplerState> sm = [gDev newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
    id<MTLTexture> view = [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                               textureType:MTLTextureType2D
                                                    levels:NSMakeRange(0, 1)
                                                    slices:NSMakeRange(0, 1)
                                                   swizzle:MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleGreen,
                                                                                         MTLTextureSwizzleRed, MTLTextureSwizzleOne)];
    NEED(view, @"no view");
    for (int w = 0; w < 3; w++) {
        MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
        rp.depthAttachment.texture = z;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:a];
        [e setDepthStencilState:[gDev newDepthStencilStateWithDescriptor:dd]];
        rects(e, &r, 1);
        [e endEncoding];
        e = [b renderCommandEncoderWithDescriptor:gt_pass(o, kBlack)];
        [e setRenderPipelineState:w == 1 ? sh : s];
        [e setFragmentTexture:w == 0 ? t : w == 1 ? z : view atIndex:0];
        [e setFragmentSamplerState:sm atIndex:0];
        rects(e, &all, 1);
        [e endEncoding];
        gt_run(b);
        NSData *q = gt_read(o, 4);
        for (int x = 0; x < 2; x++)
            gt_px(q, 32, 8 + x * 16, 9,
                  w == 0   ? (float[4]){!x, x ? 0 : .5f, 0, 1}
                  : w == 1 ? (float[4]){x, 0, 0, 1}
                           : (float[4]){0, x ? 0 : .2159f, !x, 1},
                  1.2,
                  w == 0   ? @"sampled"
                  : w == 1 ? @"depth compare"
                           : @"sRGB view with a swizzle");
    }
    return GT_PASS;
}
T(layered) {
    GRect r[4];
    for (int i = 0; i < 4; i++)
        r[i] = box(-1, 1, 1, -1, i / 3.f, 1 - i / 3.f, .5f, 1, 0);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:16 height:16 mipmapped:NO];
    td.textureType = MTLTextureType2DArray;
    td.arrayLength = 4;
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:td];
    NEED(t, @"no array texture");
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_layer", @"fs_layer", RGBA8);
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    id<MTLRenderPipelineState> k = gt_rps(d);
    MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
    rp.renderTargetArrayLength = 4;
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    rects(e, r, 4);
    [e endEncoding];
    id<MTLBuffer> o = gt_buf(NULL, 16 * 256 * 4);
    id<MTLBlitCommandEncoder> bl = [b blitCommandEncoder];
    for (int i = 0; i < 4; i++)
        [bl copyFromTexture:t
                         sourceSlice:i
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(16, 16, 1)
                            toBuffer:o
                   destinationOffset:i * 4096
              destinationBytesPerRow:256
            destinationBytesPerImage:4096];
    [bl endEncoding];
    gt_run(b);
    for (int i = 0; i < 4; i++)
        gt_px([NSData dataWithBytesNoCopy : (char *)o.contents + i * 4096 length : 4096 freeWhenDone : NO], 64, 7, 9,
              (float[]) { i / 3.f, 1 - i / 3.f, .5f, 1 }, 1, F(@"layer %d", i));
    return GT_PASS;
}
T(block_read) {
    if (@available(iOS 27, macOS 27, *)) {
        gt_family(MTLGPUFamilyApple7, @"block texture reads");
        float source[20];
        for (unsigned i = 0; i < 20; i++)
            source[i] = i + 1;
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:5 height:4 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> input = [gDev newTextureWithDescriptor:td];
        NEED(input, @"no texture for block reads");
        [input replaceRegion:MTLRegionMake2D(0, 0, 5, 4) mipmapLevel:0 withBytes:source bytesPerRow:5 * sizeof(float)];
        id<MTLBuffer> output = gt_buf(NULL, 16 * 5 * sizeof(simd_float4));
        gt_kernel(gt_cps(@"pairs", @"pairs"), @[ input, output ], MTLSizeMake(16, 1, 1), MTLSizeMake(16, 1, 1));
        const simd_float4 *p = output.contents;
        for (int i = 0; i < 16; i++) {
            const int x = i % 4, y = i / 4, left = MAX(0, x - 1);
            const int taps[] = {y * 5 + x, y * 5 + x + 1, y * 5 + left, MIN(3, y + 1) * 5 + left, MAX(0, y - 1) * 5 + x + 1};
            for (unsigned j = 0; j < 5; j++) {
                const simd_float4 value = p[5 * i + j];
                NEED(value.x == source[taps[j]] && value.y == 0 && value.z == 0 && value.w == 1, @"block at %d,%d tap %u got %g instead of %g", x, y,
                     j, value.x, source[taps[j]]);
            }
        }
        // Exercise the other coordinate layouts using a runtime sampler. Test
        // the final texel too, where the second member must clamp to the edge.
        MTLTextureDescriptor *line = [MTLTextureDescriptor new];
        line.textureType = MTLTextureType1D;
        line.pixelFormat = MTLPixelFormatR32Float;
        line.width = 8;
        line.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> one = [gDev newTextureWithDescriptor:line];
        MTLTextureDescriptor *bd = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                          width:8
                                                                                resourceOptions:MTLResourceStorageModeShared
                                                                                          usage:MTLTextureUsageShaderRead];
        id<MTLBuffer> values = gt_buf(NULL, 256);
        id<MTLTexture> linear = [values newTextureWithDescriptor:bd offset:0 bytesPerRow:256];
        MTLTextureDescriptor *cd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatR32Float size:8 mipmapped:NO];
        cd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> cube = [gDev newTextureWithDescriptor:cd];
        cd.textureType = MTLTextureTypeCubeArray;
        cd.arrayLength = 2;
        id<MTLTexture> cubes = [gDev newTextureWithDescriptor:cd];
        id<MTLTexture> depth = gt_target(MTLPixelFormatDepth32Float, 8, 8, 1, MTLStorageModePrivate);
        NEED(one && linear && cube && cubes && depth, @"block textures");
        [one replaceRegion:MTLRegionMake1D(0, 8) mipmapLevel:0 withBytes:source bytesPerRow:0];
        for (unsigned i = 0; i < 8; ++i)
            ((uint32_t *)values.contents)[i] = 310 + i;
        for (int i = 0; i < 12; ++i) {
            float face[64];
            for (int j = 0; j < 64; ++j)
                face[j] = i * 100 + j;
            if (i < 6)
                [cube replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 slice:i withBytes:face bytesPerRow:32 bytesPerImage:256];
            [cubes replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 slice:i withBytes:face bytesPerRow:32 bytesPerImage:256];
        }
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.clearDepth = 0.25;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.normalizedCoordinates = NO;
        sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> sampler = [gDev newSamplerStateWithDescriptor:sd];
        id<MTLCommandBuffer> cb = [gQ commandBuffer];
        [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:gt_cps(@"pairs", @"pairs_more")];
        [enc setSamplerState:sampler atIndex:0];
        [enc setTextures:(id<MTLTexture>[]){one, linear, cube, cubes, depth} withRange:NSMakeRange(0, 5)];
        [enc setBuffer:output offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        [enc endEncoding];
        gt_run(cb);
        for (int i = 0; i < 8; ++i) {
            int next = MIN(i + 1, 7);
            float expected[] = {1 + next, 310 + next, 316 + next, 801 + 8 * next, 0.25f};
            for (int j = 0; j < 5; ++j) {
                float got = ((float *)output.contents)[5 * i + j];
                NEED(got == expected[j], @"block %d at %d got %g expected %g", j, i, got, expected[j]);
            }
        }
        SAY(@"1D, 2D, buffer, cube, cube array and depth, offsets and edge clamping");
        return GT_PASS;
    }
    gt_skip(@"needs Metal 4.1");
}

T(occlusion) {
    MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> k = gt_rps(d);
    id<MTLBuffer> o = gt_buf(NULL, 256);
    MTLRenderPassDescriptor *rp = gt_pass(priv(RGBA8, 32, 1), kBlack);
    rp.visibilityResultBuffer = o;
    rp.depthAttachment.texture = priv(MTLPixelFormatDepth32Float, 32, 1);
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 1;
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    GRect a = box(-1, 1, 0, -1, 1, 1, 1, 1, .2f), c = box(-1, 1, 1, -1, 1, 1, 1, 1, .5f), h = box(-1, 1, 0, -1, 1, 1, 1, 1, .7f);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setDepthStencilState:[gDev newDepthStencilStateWithDescriptor:dd]];
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
    rects(e, &a, 1);
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
    rects(e, &c, 1);
    [e setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:16];
    rects(e, &h, 1);
    [e setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:24];
    rects(e, &a, 0 + 1);
    [e endEncoding];
    gt_run(b);
    uint64_t *p = o.contents;
    NEED(p[0] == 512 && p[1] == 512 && p[2] == 0 && p[3] == 0, @"%llu %llu %llu %llu, not 512 512 0 0", p[0], p[1], p[2], p[3]);
    if (@available(macOS 26, iOS 26, *)) {
        rp.visibilityResultType = MTLVisibilityResultTypeAccumulate;
        b = [gQ commandBuffer];
        for (int pass = 0; pass < 2; pass++) {
            e = [b renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:k];
            [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
            rects(e, &a, 1);
            [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
            rects(e, &c, 1);
            [e endEncoding];
        }
        gt_run(b);
        NEED(p[0] == 1536 && p[1] == 2560 && !p[2] && !p[3], @"accumulated %llu %llu", p[0], p[1]);
    }
    return GT_PASS;
}
static GTStatus tess(NSMutableString *v, BOOL quad) {
    simd_float4 q[4] = {{-.9f, .9f, 0, 1}, {.9f, .9f, 0, 1}, {.9f, -.9f, 0, 1}, {-.9f, -.9f, 0, 1}},
                t3[3] = {{0, .9f, 0, 1}, {.8f, -.45f, 0, 1}, {-.8f, -.45f, 0, 1}};
    MTLRenderPipelineDescriptor *d = gt_rpd(@"tess", quad ? @"vs_quad" : @"vs_triangle", @"fs_one", RGBA8);
    MTLVertexDescriptor *vd = [MTLVertexDescriptor new];
    vd.attributes[0].format = MTLVertexFormatFloat4;
    vd.layouts[0].stride = 16;
    vd.layouts[0].stepFunction = MTLVertexStepFunctionPerPatchControlPoint;
    d.vertexDescriptor = vd;
    d.maxTessellationFactor = 16;
    d.tessellationPartitionMode = MTLTessellationPartitionModeInteger;
    d.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionConstant;
    id<MTLRenderPipelineState> k = gt_rps(d);
    id<MTLBuffer> a = [gDev newBufferWithLength:256 options:MTLResourceStorageModePrivate],
                  c = [gDev newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    id<MTLTexture> t = priv(RGBA8, 256, 1);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> x = [b computeCommandEncoder];
    [x setComputePipelineState:gt_cps(@"tess", @"factors")];
    [x setBuffer:a offset:0 atIndex:0];
    [x setBuffer:c offset:0 atIndex:1];
    [x dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [x endEncoding];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
    [e setRenderPipelineState:k];
    [e setTessellationFactorBuffer:quad ? c : a offset:0 instanceStride:0];
    [e setVertexBytes:quad ? q : t3 length:quad ? 64 : 48 atIndex:0];
    [e drawPatches:quad ? 4 : 3 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    [e endEncoding];
    gt_run(b);
    NSData *r = gt_read(t, 4);
    int n = 0;
    for (int i = 0; i < 65536; i++)
        n += ((uint8_t *)r.bytes)[i * 4] == 255;
    double disc = M_PI * pow(.9 * 128, 2);
    SAY(@"disc of %d pixels (%.3f of the round one)", n, n / disc);
    return n / disc > .97 && n / disc < 1.002 ? GT_PASS : GT_FAIL;
}
T(tess_triangle) { return tess(v, NO); }
T(tess_quad) { return tess(v, YES); }
T(sparse) {
    gt_family(MTLGPUFamilyApple6, @"sparse textures");
    gt_can(gDev, @selector(sparseTileSizeWithTextureType:pixelFormat:sampleCount:));
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypeSparse;
    hd.storageMode = MTLStorageModePrivate;
    hd.size = 64 * gDev.sparseTileSizeInBytes;
    id<MTLHeap> h = [gDev newHeapWithDescriptor:hd];
    NEED(h, @"no sparse heap");
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:1024 height:1024 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [h newTextureWithDescriptor:td];
    NEED(t && t.isSparse, @"no sparse texture");
    MTLSize s = [gDev sparseTileSizeWithTextureType:MTLTextureType2D pixelFormat:RGBA8 sampleCount:1];
    id<MTLBuffer> src = gt_buf(NULL, s.width * s.height * 4), o = gt_buf(NULL, 4096);
    memset(src.contents, 0x7b, src.length);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLResourceStateCommandEncoder> e = [b resourceStateCommandEncoder];
    [e updateTextureMapping:t mode:MTLSparseTextureMappingModeMap region:MTLRegionMake2D(1, 0, 1, 1) mipLevel:0 slice:0];
    [e endEncoding];
    id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
    [c copyFromBuffer:src
               sourceOffset:0
          sourceBytesPerRow:s.width * 4
        sourceBytesPerImage:s.width * s.height * 4
                 sourceSize:MTLSizeMake(s.width, s.height, 1)
                  toTexture:t
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(s.width, 0, 0)];
    for (int i = 0; i < 2; i++)
        [c copyFromTexture:t
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(i ? s.width : 0, 0, 0)
                          sourceSize:MTLSizeMake(16, 1, 1)
                            toBuffer:o
                   destinationOffset:i * 256
              destinationBytesPerRow:256
            destinationBytesPerImage:256];
    [c endEncoding];
    gt_run(b);
    uint32_t *p = o.contents;
    NEED(p[0] == 0 && p[64] == 0x7b7b7b7b, @"unmapped %x, mapped %x", p[0], p[64]);
    SAY(@"tiles of %lux%lu", (unsigned long)s.width, (unsigned long)s.height);
    return GT_PASS;
}
// Every level of a texture whose tiles lie anywhere in the heap: what is written comes back, and what has no tile is zero.
static uint8_t sparse_byte(NSUInteger level, NSUInteger i) {
    uint32_t x = (uint32_t)(i * 2654435761u + level * 977u);
    return (uint8_t)((x >> 24) | 1);
}
T(sparse_mips) {
    gt_family(MTLGPUFamilyApple6, @"sparse textures");
    const struct {
        MTLPixelFormat f;
        int bytes, block;
    } all[] = {{MTLPixelFormatR8Uint, 1, 1},     {MTLPixelFormatRG8Uint, 2, 1},     {MTLPixelFormatRGBA8Uint, 4, 1},
               {MTLPixelFormatRGBA16Uint, 8, 1}, {MTLPixelFormatRGBA32Uint, 16, 1}, {MTLPixelFormatASTC_4x4_LDR, 16, 4}};
    for (int n = 0; n < 6; n++) {
        const MTLSize s = [gDev sparseTileSizeWithTextureType:MTLTextureType2DArray pixelFormat:all[n].f sampleCount:1];
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeSparse;
        hd.storageMode = MTLStorageModePrivate;
        hd.size = 512 * gDev.sparseTileSizeInBytes;
        id<MTLHeap> h = [gDev newHeapWithDescriptor:hd];
        NEED(h, @"no sparse heap");
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:all[n].f
                                                                                      width:s.width * 5 + 20
                                                                                     height:s.height * 3 + 12
                                                                                  mipmapped:YES];
        td.textureType = MTLTextureType2DArray;
        td.arrayLength = 2;
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> t = [h newTextureWithDescriptor:td];
        NEED(t && t.isSparse, @"no sparse texture of format %lu", (unsigned long)all[n].f);
        const NSUInteger tail = t.firstMipmapInTail, levels = t.mipmapLevelCount, block = all[n].block;
        struct {
            NSUInteger start[16], row[16], rows[16];
        } at;
        NSUInteger total = 0, *start = at.start, *row = at.row, *rows = at.rows;
        for (NSUInteger l = 0; l < levels; l++) {
            start[l] = total;
            row[l] = (MAX(td.width >> l, 1) + block - 1) / block * all[n].bytes;
            rows[l] = (MAX(td.height >> l, 1) + block - 1) / block;
            total += (row[l] * rows[l] + 255) & ~255;
        }
        id<MTLBuffer> src = gt_buf(NULL, total), back = gt_buf(NULL, total);
        uint8_t *p = src.contents, *q = back.contents;
        for (NSUInteger l = 0; l < levels; l++)
            for (NSUInteger i = 0; i < row[l] * rows[l]; i++)
                p[start[l] + i] = sparse_byte(l, i);
        void (^copy)(id<MTLCommandBuffer>, BOOL) = ^(id<MTLCommandBuffer> b, BOOL in) {
          id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
          for (NSUInteger l = 0; l < levels; l++) {
              const MTLSize size = MTLSizeMake(MAX(td.width >> l, 1), MAX(td.height >> l, 1), 1);
              if (in)
                  [c copyFromBuffer:src
                             sourceOffset:start[l]
                        sourceBytesPerRow:row[l]
                      sourceBytesPerImage:row[l] * rows[l]
                               sourceSize:size
                                toTexture:t
                         destinationSlice:1
                         destinationLevel:l
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
              else
                  [c copyFromTexture:t
                                   sourceSlice:1
                                   sourceLevel:l
                                  sourceOrigin:MTLOriginMake(0, 0, 0)
                                    sourceSize:size
                                      toBuffer:back
                             destinationOffset:start[l]
                        destinationBytesPerRow:row[l]
                      destinationBytesPerImage:row[l] * rows[l]];
          }
          [c endEncoding];
        };
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLResourceStateCommandEncoder> e = [b resourceStateCommandEncoder];
        for (NSUInteger l = 0; l < tail && l < levels; l++)
            [e updateTextureMapping:t
                               mode:MTLSparseTextureMappingModeMap
                             region:MTLRegionMake2D(0, 0, ((td.width >> l) + s.width - 1) / s.width, ((td.height >> l) + s.height - 1) / s.height)
                           mipLevel:l
                              slice:1];
        if (tail < levels)
            [e updateTextureMapping:t mode:MTLSparseTextureMappingModeMap region:MTLRegionMake2D(0, 0, 1, 1) mipLevel:tail slice:1];
        [e endEncoding];
        copy(b, YES);
        copy(b, NO);
        gt_run(b);
        for (NSUInteger l = 0; l < levels; l++)
            for (NSUInteger i = 0; i < row[l] * rows[l]; i++)
                NEED(p[start[l] + i] == q[start[l] + i], @"format %lu, level %lu (tail from %lu), byte %lu: %x, not %x", (unsigned long)all[n].f,
                     (unsigned long)l, (unsigned long)tail, (unsigned long)i, q[start[l] + i], p[start[l] + i]);
        // Without tile (2, 1).
        b = [gQ commandBuffer];
        e = [b resourceStateCommandEncoder];
        [e updateTextureMapping:t mode:MTLSparseTextureMappingModeUnmap region:MTLRegionMake2D(2, 1, 1, 1) mipLevel:0 slice:1];
        [e endEncoding];
        copy(b, NO);
        gt_run(b);
        for (NSUInteger i = 0; i < row[0] * rows[0]; i++) {
            const NSUInteger x = i % row[0] / all[n].bytes * block / s.width, y = i / row[0] * block / s.height;
            const uint8_t want = x == 2 && y == 1 ? 0 : p[i];
            NEED(q[i] == want, @"format %lu without tile (2, 1), byte %lu: %x, not %x", (unsigned long)all[n].f, (unsigned long)i, q[i], want);
        }
        if (n == 2) {
            const uint32_t c[4] = {(uint32_t)s.width, (uint32_t)s.height, 1, 6};
            id<MTLBuffer> o = gt_buf(NULL, 6 * 4 * 16);
            b = [gQ commandBuffer];
            id<MTLComputeCommandEncoder> x = [b computeCommandEncoder];
            [x setComputePipelineState:gt_cps(@"sparse", @"look")];
            [x setTexture:t atIndex:0];
            [x setTexture:t atIndex:1];
            [x setBuffer:o offset:0 atIndex:0];
            [x setBytes:c length:16 atIndex:1];
            [x dispatchThreads:MTLSizeMake(6, 4, 1) threadsPerThreadgroup:MTLSizeMake(6, 1, 1)];
            [x endEncoding];
            gt_run(b);
            for (int i = 0; i < 24; i++) {
                const uint32_t *w = (uint32_t *)o.contents + i * 4;
                const BOOL has = i != 8;
                NEED(w[0] == has && w[1] == has && w[2] == has && !w[3] == !has, @"tile %d: resident %u %u %u, value %u", i, w[0], w[1], w[2], w[3]);
            }
            // Tile (2, 1) comes back through arguments in a buffer, and moves to level 0 of slice 0.
            struct {
                uint32_t count;
                MTLMapIndirectArguments a;
            } args = {1, {2, 1, 0, 1, 1, 1, 0, 1}};
            id<MTLBuffer> ab = gt_buf(&args, sizeof args);
            b = [gQ commandBuffer];
            e = [b resourceStateCommandEncoder];
            [e updateTextureMapping:t mode:MTLSparseTextureMappingModeMap indirectBuffer:ab indirectBufferOffset:0];
            [e endEncoding];
            copy(b, YES);
            copy(b, NO);
            gt_run(b);
            NEED(!memcmp(p, q, row[0] * rows[0]), @"what the buffer mapped does not keep its texels");
        }
        SAY(@"%lux%lu:%lu ", (unsigned long)s.width, (unsigned long)s.height, (unsigned long)tail);
    }
    return GT_PASS;
}
T(parallel) {
    GRect r[8];
    for (int i = 0; i < 8; i++)
        r[i] = box(-1, 1, 1, -1, i / 7.f, 0, 1, 1, 0);
    id<MTLTexture> t = priv(RGBA8, 32, 1);
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8));
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    gt_can(b, @selector(parallelRenderCommandEncoderWithDescriptor:));
    id<MTLParallelRenderCommandEncoder> pe = [b parallelRenderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
    NEED(pe, @"no parallel encoder");
    id<MTLRenderCommandEncoder> e[8];
    for (int i = 0; i < 8; i++)
        e[i] = [pe renderCommandEncoder];
    __strong id<MTLRenderCommandEncoder> *ep = e;
    GRect *rp = r;
    dispatch_apply(8, DISPATCH_APPLY_AUTO, ^(size_t i) {
      [ep[i] setRenderPipelineState:k];
      [ep[i] setScissorRect:(MTLScissorRect){0, 0, 32 - i * 4, 32}];
      rects(ep[i], rp + i, 1);
      [ep[i] endEncoding];
    });
    [pe endEncoding];
    gt_run(b);
    NSData *q = gt_read(t, 4);
    for (int i = 0; i < 8; i++)
        gt_px(q, 32, i * 4 + 2, 5, (float[]){(7 - i) / 7.f, 0, 1, 1}, 1, @"pixel");
    return GT_PASS;
}
T(pingpong) { // 200 passes that each read what the last one drew
    GRect r = box(-1, 1, 1, -1, 1 / 255.f, 0, 0, 1, 0), all = r;
    id<MTLTexture> t[2] = {priv(RGBA8, 256, 1), priv(RGBA8, 256, 1)};
    MTLRenderPipelineDescriptor *ad = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
    ad.colorAttachments[0].blendingEnabled = YES;
    ad.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
    id<MTLRenderPipelineState> add = gt_rps(ad), cp = gt_rps(gt_rpd(@"basic", @"vs_rect", @"fs_tex", RGBA8));
    id<MTLSamplerState> s = [gDev newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    [[b renderCommandEncoderWithDescriptor:gt_pass(t[0], kBlack)] endEncoding];
    for (int i = 0; i < 200; i++) {
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t[~i & 1], kBlack)];
        [e setRenderPipelineState:cp];
        [e setFragmentTexture:t[i & 1] atIndex:0];
        [e setFragmentSamplerState:s atIndex:0];
        rects(e, &all, 1);
        [e setRenderPipelineState:add];
        rects(e, &r, 1);
        [e endEncoding];
    }
    gt_run(b);
    NSData *q = gt_read(t[0], 4);
    for (int i = 0; i < 65536; i += 1021)
        gt_px(q, 256, i % 256, i / 256, (float[]){200 / 255.f, 0, 0, 1}, 0, @"pixel");
    SAY(@"200 passes, %.2f ms on the GPU", gt_gpu(b) * 1e3);
    return GT_PASS;
}
static id<MTLTexture> layers(NSUInteger w, NSUInteger n) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:w height:32 mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = n;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget;
    return [gDev newTextureWithDescriptor:d];
}
// Each of eight views goes to a different layer and viewport. The shader starts both indices at one.
static void amplifyEight(void) {
    MTLRenderPipelineDescriptor *d = gt_rpd(@"views", @"vs_offsets", @"fs_offsets", RGBA8);
    d.maxVertexAmplificationCount = 8;
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    id<MTLRenderPipelineState> pipeline = gt_rps(d);
    id<MTLTexture> t = layers(64, 9);
    NEED(t, @"no array target for eight views");
    MTLRenderPassDescriptor *pass = gt_pass(t, kBlack);
    pass.renderTargetArrayLength = 9;
    MTLViewport ports[9];
    for (int i = 0; i < 9; i++)
        ports[i] = (MTLViewport){i * 7, 0, 7, 32, 0, 1};
    MTLVertexAmplificationViewMapping maps[8];
    for (unsigned i = 0; i < 8; i++)
        maps[i] = (MTLVertexAmplificationViewMapping){.viewportArrayIndexOffset = (i * 3) % 8, .renderTargetArrayIndexOffset = 7 - i};
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipeline];
    [e setViewports:ports count:9];
    [e setVertexAmplificationCount:8 viewMappings:maps];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];

    // Read a row from every layer, checking the clear colour, the view count and both stages' amplification IDs.
    id<MTLBuffer> rows = gt_buf(NULL, 9 * 256);
    id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
    for (int layer = 0; layer < 9; layer++)
        [c copyFromTexture:t
                         sourceSlice:layer
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 16, 0)
                          sourceSize:MTLSizeMake(64, 1, 1)
                            toBuffer:rows
                   destinationOffset:layer * 256
              destinationBytesPerRow:256
            destinationBytesPerImage:256];
    [c endEncoding];
    gt_run(b);
    NSData *pixels = [NSData dataWithBytes:rows.contents length:rows.length];
    for (int layer = 0; layer < 9; layer++) {
        int view = 8 - layer, port = 1 + (view * 3) % 8;
        float idValue = (view + 1) / 16.f;
        for (int x = 0; x < 64; x++)
            gt_px(pixels, 64, x, layer, layer && x / 7 == port ? (float[]){idValue, .5f, idValue, 1} : (float[]){0, 0, 0, 1}, 1,
                  @"amplified viewport and layer");
    }
}
// Every draw twice, to layers and to viewports that the mappings add to the vertex function's own, or that stand alone.
T(amplify) {
    gt_can(gDev, @selector(supportsVertexAmplificationCount:));
    if (![gDev supportsVertexAmplificationCount:2])
        gt_skip(@"supportsVertexAmplificationCount:2 is NO");
    const uint16_t index[6] = {0, 1, 2, 2, 1, 3};
    id<MTLBuffer> ib = gt_buf(index, sizeof index);
    for (int way = 0; way < 4; way++) { // 0: layers of the function's own and the mapping's; 1: the mapping's alone; 2: viewports; 3: one view
        MTLRenderPipelineDescriptor *d = gt_rpd(@"views", way ? @"vs_bare" : @"vs_views", @"fs_views", RGBA8);
        d.maxVertexAmplificationCount = 2;
        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        id<MTLRenderPipelineState> k = gt_rps(d);
        id<MTLTexture> t = layers(64, 4);
        MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
        rp.renderTargetArrayLength = 4;
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:k];
        const MTLViewport ports[2] = {{0, 0, 32, 32, 0, 1}, {32, 0, 32, 32, 0, 1}};
        [e setViewports:ports count:2];
        const MTLVertexAmplificationViewMapping maps[2] = {{way == 2 ? 1 : 0, way == 2 ? 0 : 2}, {0, way == 2 ? 0 : 1}};
        if (way < 3)
            [e setVertexAmplificationCount:2 viewMappings:maps];
        if (way)
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        else
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                          indexCount:6
                           indexType:MTLIndexTypeUInt16
                         indexBuffer:ib
                   indexBufferOffset:0
                       instanceCount:2];
        [e endEncoding];
        id<MTLBuffer> o = gt_buf(NULL, 256 * 32 * 4);
        id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
        for (int l = 0; l < 4; l++)
            [c copyFromTexture:t
                             sourceSlice:l
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(64, 32, 1)
                                toBuffer:o
                       destinationOffset:l * 8192
                  destinationBytesPerRow:256
                destinationBytesPerImage:8192];
        [c endEncoding];
        gt_run(b);
        for (int l = 0; l < 4; l++)
            for (int x = 0; x < 64; x++) {
                int view = -1;
                if (way == 0) {
                    if (x < 16 && (l == 2 || l == 3))
                        view = 0;
                    if (x >= 16 && x < 32 && (l == 1 || l == 2))
                        view = 1;
                } else if (way == 1) {
                    if (x < 16 && l == 2)
                        view = 0;
                    if (x >= 16 && x < 32 && l == 1)
                        view = 1;
                } else if (way == 2) {
                    if (!l && x >= 32 && x < 48)
                        view = 0;
                    if (!l && x >= 16 && x < 32)
                        view = 1;
                } else if (!l && x < 16)
                    view = 0;
                const uint8_t *g = (uint8_t *)o.contents + l * 8192 + 20 * 256 + x * 4;
                const float q = .25f * 255;
                const int w[3] = {view < 0 ? 0 : lroundf((view + 1) * q), view < 0 ? 0 : lroundf((way == 3 ? 1 : 2) * q),
                                  view < 0 ? 0 : lroundf((view + 1) * q)};
                for (int i = 0; i < 3; i++)
                    NEED(abs(g[i] - w[i]) <= 1, @"way %d, layer %d, x %d, channel %d: %d, not %d", way, l, x, i, g[i], w[i]);
            }
    }
    BOOL eight = [gDev supportsVertexAmplificationCount:8];
    if (gTry)
        NEED(eight, @"embedded driver does not advertise eight views");
    if (eight)
        amplifyEight();
    SAY(@"%d views to layers and viewports", eight ? 8 : 2);
    return GT_PASS;
}
T(rate_map) { // the screen's coordinates come back, and the pass covers what the map says
    gt_can(gDev, @selector(supportsRasterizationRateMapWithLayerCount:));
    if (![gDev supportsRasterizationRateMapWithLayerCount:1])
        gt_skip(@"supportsRasterizationRateMapWithLayerCount:1 is NO");
    const float rate[5] = {.5f, .5f, 1, .5f, .5f};
    MTLRasterizationRateLayerDescriptor *l = [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(5, 5, 0)
                                                                                                   horizontal:rate
                                                                                                     vertical:rate];
    const MTLSize screen = MTLSizeMake(256, 256, 0);
    id<MTLRasterizationRateMap> m =
        [gDev newRasterizationRateMapWithDescriptor:[MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:screen layer:l]];
    NEED(m, @"no map");
    const MTLSize s = [m physicalSizeForLayer:0];
    NEED(m.screenSize.width == 256 && m.layerCount == 1 && s.width >= 128 && s.height >= 128 && s.width < 256 && s.height < 256,
         @"%lux%lu for a screen of 256", (unsigned long)s.width, (unsigned long)s.height);
    const MTLCoordinate2D a = {100, 60}, p = [m mapScreenToPhysicalCoordinates:a forLayer:0], c = [m mapPhysicalToScreenCoordinates:p forLayer:0];
    NEED(fabsf(c.x - a.x) < .5f && fabsf(c.y - a.y) < .5f, @"(100, 60) comes back as (%g, %g)", c.x, c.y);
    const MTLSizeAndAlign n = m.parameterBufferSizeAndAlign;
    id<MTLBuffer> data = gt_buf(NULL, n.size + n.align);
    [m copyParameterDataToBuffer:data offset:n.align];
    id<MTLTexture> t = priv(MTLPixelFormatRGBA32Float, 256, 1);
    MTLRenderPassDescriptor *rp = gt_pass(t, kBlack);
    rp.rasterizationRateMap = m;
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"views", @"vs_mapped", @"fs_mapped", MTLPixelFormatRGBA32Float));
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:k];
    [e setViewport:(MTLViewport){0, 0, 256, 256, 0, 1}];
    [e setFragmentBuffer:data offset:n.align atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    NSData *r = gt_read(t, 16);
    for (NSUInteger i = 0; i < 64; i++) {
        const NSUInteger x = i % 8 * s.width / 8 + 3, y = i / 8 * s.height / 8 + 3;
        const float *g = (float *)r.bytes + (y * 256 + x) * 4;
        const MTLCoordinate2D w = [m mapPhysicalToScreenCoordinates:(MTLCoordinate2D){x + .5f, y + .5f} forLayer:0];
        NEED(fabsf(g[0] * 255 - w.x) < 1.1f && fabsf(g[1] * 255 - w.y) < 1.1f && g[2] < .6f && g[3] < 1.2f,
             @"pixel (%lu, %lu): (%g,%g) expected (%g,%g), errors %g/%g", (unsigned long)x, (unsigned long)y, g[0] * 255, g[1] * 255, w.x, w.y, g[2],
             g[3]);
    }
    SAY(@"%lux%lu for 256x256", (unsigned long)s.width, (unsigned long)s.height);
    return GT_PASS;
}
T(positions) { // the samples lie where the pass puts them: an edge at a quarter of each pixel
    if (![gDev areProgrammableSamplePositionsSupported])
        gt_skip(@"areProgrammableSamplePositionsSupported is NO");
    MTLSamplePosition d4[4];
    [gDev getDefaultSamplePositions:d4 count:4];
    NEED(d4[0].x == .375f && d4[0].y == .125f && d4[3].x == .625f && d4[3].y == .875f, @"default (%g, %g), (%g, %g)", d4[0].x, d4[0].y, d4[3].x,
         d4[3].y);
    const struct {
        MTLSamplePosition p[4];
        int left, top;
    } all[] = {{{{.125f, .125f}, {.125f, .875f}, {.1875f, .5f}, {.875f, .5f}}, 3, 1},
               {{{.5f, .0625f}, {.5f, .125f}, {.5f, .1875f}, {.5f, .9375f}}, 0, 3}};
    for (int n = 0; n < 2; n++)
        for (int axis = 0; axis < 2; axis++) {
            id<MTLTexture> ms = priv(RGBA8, 32, 4), t = priv(RGBA8, 32, 1);
            MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_rect", @"fs_color", RGBA8);
            d.rasterSampleCount = 4;
            id<MTLRenderPipelineState> k = gt_rps(d);
            MTLRenderPassDescriptor *rp = gt_pass(ms, MTLClearColorMake(0, 0, 0, 0));
            rp.colorAttachments[0].resolveTexture = t;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            [rp setSamplePositions:all[n].p count:4];
            const float edge = (8.25f / 32) * 2 - 1;
            GRect r = axis ? box(-1, 1, 1, -edge, 1, 1, 1, 1, 0) : box(-1, 1, edge, -1, 1, 1, 1, 1, 0);
            id<MTLCommandBuffer> b = [gQ commandBuffer];
            id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:k];
            rects(e, &r, 1);
            [e endEncoding];
            gt_run(b);
            NSData *q = gt_read(t, 4);
            const float w = (axis ? all[n].top : all[n].left) / 4.f;
            gt_px(q, 32, axis ? 5 : 8, axis ? 8 : 5, (float[]){w, w, w, w}, 1, F(@"set %d, axis %d", n, axis));
            gt_px(q, 32, axis ? 5 : 7, axis ? 7 : 5, (float[]){1, 1, 1, 1}, 0, @"inside");
            gt_px(q, 32, axis ? 5 : 9, axis ? 9 : 5, (float[]){0, 0, 0, 0}, 0, @"outside");
        }
    return GT_PASS;
}
T(depth_filters) { // the first sample, the least and the greatest, of slopes across the pixels
    if (![gDev supportsFamily:MTLGPUFamilyApple3] && !gForce && !gTry)
        gt_skip(@"family Apple3 is not claimed");
    const MTLPixelFormat zf[3] = {MTLPixelFormatDepth32Float, MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float_Stencil8};
    const MTLMultisampleDepthResolveFilter filter[3] = {MTLMultisampleDepthResolveFilterSample0, MTLMultisampleDepthResolveFilterMin,
                                                        MTLMultisampleDepthResolveFilterMax};
    for (int m = 0; m < 3; m++)
        for (int n = 2; n <= 8; n *= 2)
            for (int f = 0; f < 3; f++) {
                if (![gDev supportsTextureSampleCount:n])
                    continue;
                MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_pos", @"fs_color", RGBA8);
                d.rasterSampleCount = n;
                d.depthAttachmentPixelFormat = zf[m];
                if (m == 2)
                    d.stencilAttachmentPixelFormat = zf[m];
                id<MTLRenderPipelineState> k = gt_rps(d);
                id<MTLTexture> ms = priv(RGBA8, 32, n), z = priv(zf[m], 32, n), o = priv(zf[m], 32, 1);
                MTLRenderPassDescriptor *rp = gt_pass(ms, kBlack);
                rp.depthAttachment.texture = z;
                rp.depthAttachment.loadAction = MTLLoadActionClear;
                rp.depthAttachment.clearDepth = .5;
                rp.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                rp.depthAttachment.resolveTexture = o;
                rp.depthAttachment.depthResolveFilter = filter[f];
                if (m == 2) {
                    rp.stencilAttachment.texture = z;
                    rp.stencilAttachment.loadAction = MTLLoadActionClear;
                    rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
                }
                MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
                dd.depthCompareFunction = MTLCompareFunctionAlways;
                dd.depthWriteEnabled = YES;
                const simd_float4 p[3] = {{-1, -1, 0, 1}, {1, -1, .9f, 1}, {-1, 1, .3f, 1}};
                id<MTLCommandBuffer> b = [gQ commandBuffer];
                id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
                [e setRenderPipelineState:k];
                [e setDepthStencilState:[gDev newDepthStencilStateWithDescriptor:dd]];
                [e setVertexBytes:p length:sizeof p atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
                gt_run(b);
                id<MTLBuffer> all = gt_buf(NULL, 32 * 32 * 4 * n), one = gt_buf(NULL, 32 * 32 * 16);
                gt_kernel(gt_cps(@"views", @"depths"), @[ z, all ], MTLSizeMake(32, 32, 1), MTLSizeMake(8, 8, 1));
                gt_kernel(gt_cps(@"format", @"readd"), @[ o, one ], MTLSizeMake(32, 32, 1), MTLSizeMake(8, 8, 1));
                int differ = 0;
                for (int i = 0; i < 1024; i++) {
                    const float *s = (float *)all.contents + i * n;
                    float w = s[0];
                    differ += s[1] != s[0];
                    for (int j = 1; j < n; j++)
                        w = f == 1 ? fminf(w, s[j]) : f == 2 ? fmaxf(w, s[j]) : w;
                    const float g = ((float *)one.contents)[i * 4];
                    NEED(g == w, @"format %lu, %d samples, filter %d, pixel %d: %g, not %g", (unsigned long)zf[m], n, f, i, g, w);
                }
                NEED(differ > 400, @"the samples of only %d pixels differ", differ);
            }
    SAY(@"D32, D16, D32S8 with supported sample counts");
    return GT_PASS;
}
T(stencil_filter) { // the stencil of the sample whose depth was the least or the greatest, of a memoryless texture
    if (![gDev supportsFamily:MTLGPUFamilyApple5] && !gForce && !gTry)
        gt_skip(@"family Apple5 is not claimed");
    const MTLPixelFormat zf = MTLPixelFormatDepth32Float_Stencil8;
    int inside[2] = {0, 0};
    for (int f = 0; f < 2; f++) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:zf width:32 height:32 mipmapped:NO];
        td.textureType = MTLTextureType2DMultisample;
        td.sampleCount = 4;
        td.storageMode = MTLStorageModeMemoryless;
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> z = [gDev newTextureWithDescriptor:td];
        td.textureType = MTLTextureType2D;
        td.sampleCount = 1;
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> o = [gDev newTextureWithDescriptor:td], ms = priv(RGBA8, 32, 4);
        NEED(z && o, @"no texture");
        MTLRenderPipelineDescriptor *d = gt_rpd(@"basic", @"vs_pos", @"fs_color", RGBA8);
        d.rasterSampleCount = 4;
        d.depthAttachmentPixelFormat = d.stencilAttachmentPixelFormat = zf;
        id<MTLRenderPipelineState> k = gt_rps(d);
        MTLRenderPassDescriptor *rp = gt_pass(ms, kBlack);
        rp.depthAttachment.texture = rp.stencilAttachment.texture = z;
        rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = .5;
        rp.stencilAttachment.clearStencil = 7;
        rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionMultisampleResolve;
        rp.depthAttachment.resolveTexture = rp.stencilAttachment.resolveTexture = o;
        rp.depthAttachment.depthResolveFilter = f ? MTLMultisampleDepthResolveFilterMax : MTLMultisampleDepthResolveFilterMin;
        rp.stencilAttachment.stencilResolveFilter = MTLMultisampleStencilResolveFilterDepthResolvedSample;
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionAlways;
        dd.depthWriteEnabled = YES;
        MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
        sd.depthStencilPassOperation = MTLStencilOperationReplace;
        dd.frontFaceStencil = dd.backFaceStencil = sd;
        const simd_float4 p[3] = {{-1, -1, .75f, 1}, {1, -1, .75f, 1}, {-1, .8f, .75f, 1}};
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:k];
        [e setDepthStencilState:[gDev newDepthStencilStateWithDescriptor:dd]];
        [e setStencilReferenceValue:200];
        [e setVertexBytes:p length:sizeof p atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        id<MTLBuffer> zs = gt_buf(NULL, 32 * 32 * 4), ss = gt_buf(NULL, 32 * 32);
        id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
        for (int i = 0; i < 2; i++)
            [c copyFromTexture:o
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(32, 32, 1)
                                toBuffer:i ? ss : zs
                       destinationOffset:0
                  destinationBytesPerRow:i ? 32 : 128
                destinationBytesPerImage:i ? 1024 : 4096
                                 options:i ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil];
        [c endEncoding];
        gt_run(b);
        for (int i = 0; i < 1024; i++) {
            const float g = ((float *)zs.contents)[i];
            const uint8_t s = ((uint8_t *)ss.contents)[i];
            NEED((g == .75f && s == 200) || (g == .5f && s == 7), @"filter %d, pixel %d: depth %g with stencil %d", f, i, g, s);
            inside[f] += s == 200;
        }
    }
    NEED(inside[1] >= inside[0] + 20 && inside[0] > 300, @"%d pixels inside with the least, %d with the greatest", inside[0], inside[1]);
    SAY(@"%d pixels with the least, %d with the greatest", inside[0], inside[1]);
    return GT_PASS;
}
static float deep(float x, float y, int axis) { // what perspective makes at pixel (x, y) of apple7.metal's triangle, whose w are 1, 2 and 3
    const float i = x / 32, j = y / 32, l[] = {1 - i - j, i / 2, j / 3}, at[] = {0, axis ? 0 : 32, axis ? 32 : 0};
    return (l[0] * at[0] + l[1] * at[1] + l[2] * at[2]) / (l[0] + l[1] + l[2]);
}
T(pull) {
    gt_family(MTLGPUFamilyApple7, @"interpolants");
    id<MTLBuffer> o = gt_buf(NULL, 256 * 12 * 8);
    MTLRenderPipelineDescriptor *d = gt_rpd(@"apple7", @"pull_vs", @"pull_fs", RGBA8);
    d.rasterSampleCount = 4;
    id<MTLRenderPipelineState> k = gt_rps(d);
    id<MTLTexture> t = priv(RGBA8, 16, 4);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, kBlack)];
    [e setRenderPipelineState:k];
    [e setFragmentBuffer:o offset:0 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            const float *a = (float *)o.contents + (y * 16 + x) * 24;
            const float want[10][2] = {{x + .5f, y + .5f},
                                       {x + .5f, y + .5f},
                                       {x + .25f, y + .75f},
                                       {deep(x + .5f, y + .5f, 0), deep(x + .5f, y + .5f, 1)},
                                       {deep(x + .5f, y + .5f, 0), deep(x + .5f, y + .5f, 1)},
                                       {deep(x + .25f, y + .75f, 0), deep(x + .25f, y + .75f, 1)},
                                       {x, y},
                                       {x, y},
                                       {x, y},
                                       {x, y}};
            // where the centroid lies within the pixel is the GPU's choice
            NEED(a[2] >= x && a[2] <= x + 1 && a[3] >= y && a[3] <= y + 1, @"pixel %d,%d: centroid %g %g", x, y, a[2], a[3]);
            NEED(fabsf(a[8] - deep(a[2], a[3], 0)) < .02f && fabsf(a[9] - deep(a[2], a[3], 1)) < .02f,
                 @"pixel %d,%d: centroid with perspective %g %g", x, y, a[8], a[9]);
            for (int i = 0; i < 20; i++)
                if (i / 2 != 1 && i / 2 != 4)
                    NEED(fabsf(a[i] - want[i / 2][i % 2]) < (i / 2 == 5 ? .05f : .02f), @"pixel %d,%d, value %d: %g instead of %g", x, y, i, a[i],
                         want[i / 2][i % 2]);
        }
    return GT_PASS;
}
T(barycentric) {
    gt_family(MTLGPUFamilyApple7, @"barycentric coordinates");
    id<MTLBuffer> o = gt_buf(NULL, 256 * 16);
    id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"apple7", @"pull_vs", @"bary_fs", RGBA8));
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(priv(RGBA8, 16, 1), kBlack)];
    [e setRenderPipelineState:k];
    [e setFragmentBuffer:o offset:0 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    gt_run(b);
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            const float *a = (float *)o.contents + (y * 16 + x) * 4, i = deep(x + .5f, y + .5f, 0) / 32, j = deep(x + .5f, y + .5f, 1) / 32;
            NEED(fabsf(a[0] - (1 - i - j)) < .002f && fabsf(a[1] - i) < .002f && fabsf(a[2] - j) < .002f && a[3] == 0,
                 @"pixel %d,%d: %g %g %g of %g instead of %g %g %g", x, y, a[0], a[1], a[2], a[3], 1 - i - j, i, j);
        }
    return GT_PASS;
}
T(quad_scan) {
    gt_family(MTLGPUFamilyApple7, @"scans of a quad");
    id<MTLBuffer> a = gt_buf(NULL, 1280), c = gt_buf(NULL, 1024);
    gt_kernel(gt_cps(@"apple7", @"quad_scan"), @[ a, c ], MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1));
    for (int i = 0; i < 64; i++) {
        float s = 0, m = 1;
        int t = 0, n = 1;
        for (int j = i & ~3; j < i; j++) {
            s += j + 1;
            m *= j + 1;
            t += j - 5;
            n *= j - 5;
        }
        const float *f = (float *)a.contents + i * 4;
        const int *g = (int *)c.contents + i * 4;
        NEED(f[0] == s + i + 1 && f[1] == s && fabsf(f[2] / (m * (i + 1)) - 1) < 1e-5 && fabsf(f[3] / m - 1) < 1e-5, @"thread %d: %g %g %g %g", i,
             f[0], f[1], f[2], f[3]);
        int bits = 0;
        for (int j = 0; j < 4; j++)
            bits |= ((i & ~3) + j) % 3 == 0 ? 1 << j : 0;
        NEED(((float *)a.contents)[256 + i] == bits, @"thread %d: ballot %g instead of %d", i, ((float *)a.contents)[256 + i], bits);
        NEED(g[0] == t + i - 5 && g[1] == t && g[2] == n * (i - 5) && g[3] == n, @"thread %d: %d %d %d %d", i, g[0], g[1], g[2], g[3]);
    }
    return GT_PASS;
}
T(votes) {
    gt_family(MTLGPUFamilyApple7, @"votes");
    id<MTLComputePipelineState> k = gt_cps(@"apple7", @"votes");
    id<MTLBuffer> o = gt_buf(NULL, 512);
    gt_kernel(k, @[ o ], MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1));
    const uint32_t *a = o.contents;
    for (int i = 0; i < 64; i++)
        NEED(a[i] == 0xe3, @"thread %d of a full group: %x", i, a[i]);
    id<MTLBuffer> q = gt_buf(NULL, 512);
    gt_kernel(k, @[ q ], MTLSizeMake(12, 1, 1), MTLSizeMake(12, 1, 1));
    NEED(*(uint32_t *)q.contents == (k.threadExecutionWidth > 12 ? 0xe2 : 0xe3), @"12 threads: %x", *(uint32_t *)q.contents);
    return GT_PASS;
}
T(texture_swap) {
    gt_family(MTLGPUFamilyApple7, @"texture atomics");
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:64 height:2 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    NEED(t, @"no texture");
    uint32_t in[128] = {0};
    for (int i = 0; i < 64; i++)
        in[i] = i % 2 ? 7 : 9;
    [t replaceRegion:MTLRegionMake2D(0, 0, 64, 2) mipmapLevel:0 withBytes:in bytesPerRow:256];
    id<MTLBuffer> o = gt_buf(NULL, 1024);
    gt_kernel(gt_cps(@"apple7", @"texture_swap"), @[ t, o ], MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1));
    const uint32_t *a = o.contents, *z = gt_read(t, 4).bytes;
    for (int i = 0; i < 64; i++) {
        const uint32_t now = i % 2 ? 100 + i : 9;
        NEED(a[i * 4] == i % 2 && !a[i * 4 + 1] && a[i * 4 + 2] == now && z[i] == now, @"texel %d: %d %d %d, holds %d", i, a[i * 4], a[i * 4 + 1],
             a[i * 4 + 2], z[i]);
    }
    NEED(z[64] == 64, @"64 threads counted to %d", z[64]);
    return GT_PASS;
}
const GTest gt_render[] = {{"apple7.interpolant", pull},
                           {"apple7.barycentric", barycentric},
                           {"apple7.quad_scan", quad_scan},
                           {"apple7.votes", votes},
                           {"apple7.texture_swap", texture_swap},
                           {"render.triangle", triangle},
                           {"render.instancing", instancing},
                           {"render.vertex_fetch", vertex_fetch},
                           {"render.indirect", draw_indirect},
                           {"render.icb", icb},
                           {"icb.draws", icb_draws},
                           {"icb.dispatches", icb_dispatches},
                           {"render.targets", targets},
                           {"render.texturing", texturing},
                           {"render.pass_chain", pingpong},
                           {"render.parallel", parallel},
                           {"render.layered", layered},
                           {"apple7.block_read", block_read},
                           {"render.occlusion", occlusion},
                           {"msaa.2x", msaa2},
                           {"msaa.4x", msaa4},
                           {"msaa.8x", msaa8},
                           {"msaa.split128", msaa_split},
                           {"msaa.memoryless_depth", msaa_memoryless},
                           {"depth.compare", depth},
                           {"stencil.ops", stencil},
                           {"blend.modes", blending},
                           {"tess.triangle", tess_triangle},
                           {"tess.quad", tess_quad},
                           {"sparse.texture", sparse},
                           {"sparse.mips", sparse_mips},
                           {"views.amplification", amplify},
                           {"views.rate_map", rate_map},
                           {"msaa.positions", positions},
                           {"msaa.depth_filters", depth_filters},
                           {"msaa.stencil_filter", stencil_filter},
                           {0}};
