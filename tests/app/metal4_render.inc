// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Included from new.m after metal4.inc.
T(m4_resume) {
    Test4 t = start4();
    MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
    pd.vertexFunctionDescriptor = fn4(@"basic", @"vs_rect");
    pd.fragmentFunctionDescriptor = fn4(@"basic", @"fs_tex");
    pd.colorAttachments[0].pixelFormat = RGBA8;
    id<MTLRenderPipelineState> pipeline = render4(&t, pd);

    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    __attribute__((objc_precise_lifetime)) id<MTLSamplerState> sampler = [gDev newSamplerStateWithDescriptor:sd];
    NEED(sampler, @"no sampler");
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:1 height:1 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> inputs[2] = { [gDev newTextureWithDescriptor:td], [gDev newTextureWithDescriptor:td] };
    NEED(inputs[0] && inputs[1], @"no source textures");
    const uint8_t rgba[2][4] = { {255, 0, 0, 255}, {0, 255, 0, 255} };
    for (int i = 0; i < 2; i++)
        [inputs[i] replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:rgba[i] bytesPerRow:4];

    GRect rects[4];
    for (int i = 0; i < 4; i++) rects[i] = box(i * .5f - 1, 1, i * .5f - .5f, -1, 0, 0, 0, 0);
    id<MTLBuffer> vertices = gt_buf(rects, sizeof rects);
    id<MTLTexture> color = priv(RGBA8, 32);
    MTL4RenderPassDescriptor *pass = pass4(color);
    NSError *error = nil;
    MTL4CounterHeapDescriptor *hd = [MTL4CounterHeapDescriptor new];
    hd.type = MTL4CounterHeapTypeTimestamp;
    hd.count = 2;
    id<MTL4CounterHeap> heap = [gDev newCounterHeapWithDescriptor:hd error:&error];
    NEED(heap, @"timestamp heap: %@", error);
    [heap invalidateCounterRange:NSMakeRange(0, 2)];

    id<MTL4CommandBuffer> buffers[2] = { t.buffer, [gDev newCommandBuffer] };
    NEED(buffers[1], @"no second command buffer");
    begin4(&t, @[vertices, color, inputs[0], inputs[1]]);
    for (int i = 0; i < 2; i++) {
        if (i) [buffers[i] beginCommandBufferWithAllocator:t.allocator];
        MTL4RenderEncoderOptions mode = i ? MTL4RenderEncoderOptionResuming : MTL4RenderEncoderOptionSuspending;
        id<MTL4RenderCommandEncoder> e = [buffers[i] renderCommandEncoderWithDescriptor:pass options:mode];
        NEED(e, @"no encoder for part %d", i);
        [e setRenderPipelineState:pipeline];
        [e setArgumentTable:t.table atStages:MTLRenderStageVertex | MTLRenderStageFragment];
        [t.table setSamplerState:sampler.gpuResourceID atIndex:0];
        if (!i) [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageVertex intoHeap:heap atIndex:0];
        for (int j = 0; j < 2; j++) {
            [t.table setAddress:vertices.gpuAddress + (2*i + j) * sizeof *rects atIndex:0];
            [t.table setTexture:inputs[j].gpuResourceID atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        if (i) [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageFragment intoHeap:heap atIndex:1];
        [e endEncoding];
        [buffers[i] endCommandBuffer];
    }
    NEED(pass.colorAttachments[0].loadAction == MTLLoadActionClear, @"pass descriptor changed while resuming");
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSError *failure = nil;
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        failure = feedback.error;
        dispatch_semaphore_signal(done);
    }];
    [t.queue commit:buffers count:2 options:options];
    NEED(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no feedback for two command buffers");
    NEED(!failure, @"commit: %@", failure);
    NSData *pixels = gt_read(color, 4);
    for (int x = 0; x < 32; x++)
        gt_px(pixels, 32, x, 16, x & 8 ? (float[]){0,1,0,1} : (float[]){1,0,0,1}, 1, @"resumed pass");
    NSData *times = [heap resolveCounterRange:NSMakeRange(0, 2)];
    const MTL4TimestampHeapEntry *entries = times.bytes;
    NEED(times.length == 2 * sizeof *entries && entries[0].timestamp && entries[0].timestamp <= entries[1].timestamp &&
         entries[1].timestamp != UINT64_MAX, @"invalid render timestamps");
    SAY(@"two command buffers, texture and sampler IDs, render timestamps");
    return GT_PASS;
}

T(m4_mesh) {
    Test4 t = start4();
    MTL4MeshRenderPipelineDescriptor *pd = [MTL4MeshRenderPipelineDescriptor new];
    pd.objectFunctionDescriptor = fn4(@"mesh", @"ob_grid");
    pd.payloadMemoryLength = 512;
    pd.meshFunctionDescriptor = fn4(@"mesh", @"ms_quad");
    pd.fragmentFunctionDescriptor = fn4(@"mesh", @"fs_mesh");
    pd.colorAttachments[0].pixelFormat = RGBA8;
    id<MTLRenderPipelineState> pipeline = render4(&t, pd);
    // The Apple reference driver on this Mac loses the primitive payload on
    // specialization. Keep that regression check on the bundled driver. The
    // portable case tests a deferred output format with a solid fragment.
    BOOL primitive = gTry || gForce;
    pd = [pd copy];
    pd.fragmentFunctionDescriptor = fn4(@"mesh", primitive ? @"fs_mesh" : @"fs_mesh_solid");
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatUnspecialized;
    pd.colorAttachments[0].writeMask = MTLColorWriteMaskUnspecialized;
    pd.colorAttachments[0].blendingState = MTL4BlendStateUnspecialized;
    id<MTLRenderPipelineState> base = render4(&t, pd);
    MTL4MeshRenderPipelineDescriptor *values = (id)[base newRenderPipelineDescriptorForSpecialization];
    NEED([values isKindOfClass:MTL4MeshRenderPipelineDescriptor.class], @"mesh specialization descriptor");
    values.colorAttachments[0].pixelFormat = RGBA8;
    values.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
    values.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
    NSError *error = nil;
    id<MTLRenderPipelineState> specialized = [t.compiler newRenderPipelineStateBySpecializationWithDescriptor:values pipeline:base error:&error];
    NEED(specialized, @"mesh specialization: %@", error);
    id<MTLTexture> color = priv(RGBA8, 64);
    uint32_t args[] = { 0, 0, 0, 0, 1, 1, 1 };
    id<MTLBuffer> indirect = gt_buf(args, sizeof args);
    begin4(&t, @[color, indirect]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass4(color)];
    [e setRenderPipelineState:pipeline];
    MTLSize one = MTLSizeMake(1, 1, 1), object = MTLSizeMake(16, 1, 1);
    [e setScissorRect:(MTLScissorRect){0, 0, 16, 64}];
    [e drawMeshThreadgroups:one threadsPerObjectThreadgroup:object threadsPerMeshThreadgroup:one];
    [e setRenderPipelineState:specialized];
    [e setScissorRect:(MTLScissorRect){16, 0, 16, 64}];
    [e drawMeshThreadgroups:one threadsPerObjectThreadgroup:object threadsPerMeshThreadgroup:one];
    [e setScissorRect:(MTLScissorRect){32, 0, 32, 64}];
    [e setRenderPipelineState:pipeline];
    [e drawMeshThreadgroupsWithIndirectBuffer:indirect.gpuAddress + 16 threadsPerObjectThreadgroup:object threadsPerMeshThreadgroup:one];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    NSData *pixels = gt_read(color, 4);
    for (int y = 0; y < 64; y += 4) for (int x = 0; x < 64; x += 4) {
        int row = 63 - y;
        BOOL filled = x % 16 < 8 && row % 16 < 8;
        const float paint[] = {x / 16 / 3.f, row / 16 / 3.f, .5f, 1}, solid[] = {.25f, .75f, .5f, 1};
        const float *expected = !primitive && x >= 16 && x < 32 ? solid : paint;
        gt_px(pixels, 64, x + 2, y + 2, filled ? expected : (float[]){0,0,0,1}, 1, @"mesh");
    }
    SAY(@"object shader, direct and indirect mesh draws, %@ specialization", primitive ? @"per-primitive" : @"solid");
    return GT_PASS;
}

T(m4_tile) {
    Test4 t = start4();
    MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
    pd.vertexFunctionDescriptor = fn4(@"tile", @"vs_rect");
    pd.fragmentFunctionDescriptor = fn4(@"tile", @"fs_color");
    pd.colorAttachments[0].pixelFormat = RGBA8;
    id<MTLRenderPipelineState> draw = render4(&t, pd);
    MTL4TileRenderPipelineDescriptor *td = [MTL4TileRenderPipelineDescriptor new];
    td.tileFunctionDescriptor = fn4(@"tile", @"tile_average");
    td.rasterSampleCount = 1;
    td.threadgroupSizeMatchesTileSize = YES;
    td.colorAttachments[0].pixelFormat = RGBA8;
    id<MTLRenderPipelineState> tile = render4(&t, td);
    id<MTLTexture> color = priv(RGBA8, 64);
    GRect rects[] = { box(-.75f, 1, 0, -1, 1, 0, 0, 1), box(.5f, 1, 1, -1, 0, 0, 1, 1) };
    id<MTLBuffer> vertices = gt_buf(rects, sizeof rects);
    MTL4RenderPassDescriptor *pass = pass4(color);
    pass.tileWidth = pass.tileHeight = 32;
    pass.threadgroupMemoryLength = 16;
    begin4(&t, @[color, vertices]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass];
    NEED(e.tileWidth == 32 && e.tileHeight == 32, @"unexpected tile size");
    [e setRenderPipelineState:draw];
    [e setArgumentTable:t.table atStages:MTLRenderStageVertex];
    [t.table setAddress:vertices.gpuAddress atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [e setRenderPipelineState:tile];
    [e setThreadgroupMemoryLength:16 offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
    [e setRenderPipelineState:draw];
    [t.table setAddress:vertices.gpuAddress + sizeof *rects atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    NSData *pixels = gt_read(color, 4);
    for (int y = 0; y < 64; y += 13) for (int x = 0; x < 64; x++)
        gt_px(pixels, 64, x, y, (float[]){x < 32 ? .75f : 0, 0, x >= 48 ? 1 : 0, 1}, 1, @"tile average and final draw");
    SAY(@"draw, tile average in threadgroup memory, draw");
    return GT_PASS;
}

T(m4_tile_ms) {
    Test4 t = start4();
    const int n = [gDev supportsTextureSampleCount:8] ? 8 : 4;
    const MTLPixelFormat fmt = MTLPixelFormatRGBA8Unorm_sRGB;
    MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
    pd.vertexFunctionDescriptor = fn4(@"tile_ms", @"tile_fullscreen");
    pd.fragmentFunctionDescriptor = fn4(@"tile_ms", @"tile_seed");
    pd.rasterSampleCount = n;
    pd.colorAttachments[0].pixelFormat = fmt;
    id<MTLRenderPipelineState> draw = render4(&t, pd);
    MTL4TileRenderPipelineDescriptor *td = [MTL4TileRenderPipelineDescriptor new];
    td.tileFunctionDescriptor = fn4(@"tile_ms", @"tile_broadcast");
    td.rasterSampleCount = n;
    td.threadgroupSizeMatchesTileSize = YES;
    td.colorAttachments[0].pixelFormat = fmt;
    id<MTLRenderPipelineState> tile = render4(&t, td);

    enum { W = 87, H = 43 };
    id<MTLTexture> color = gt_target(fmt, W, H, n, MTLStorageModePrivate);
    MTL4RenderPassDescriptor *pass = pass4(color);
    pass.tileWidth = pass.tileHeight = 16;
    begin4(&t, @[color]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:draw];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e setRenderPipelineState:tile];
    for (int i = 0; i < 2; ++i) [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);

    id<MTLBuffer> samples = gt_buf(NULL, W*H*n*4);
    gt_kernel(gt_cps(@"tile_ms", @"unpack_tile"), @[color, samples], MTLSizeMake(W,H,1), MTLSizeMake(8,8,1));
    const uint8_t *pixel = samples.contents;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) for (int i = 0; i < n; ++i) {
        // Pixel-rate writes update sample zero. A coverage mask selects every sample.
        float r = 9 + (n - 1) * 8.5f, g = x + 63.75f;
        if (y & 1) {
            r = i ? 9 + 17*i : r + (r - 9)/n;
            g = i ? x : x + 31.875f * (1 + 1.f/n);
        }
        NEED(fabsf(pixel[0] - r) <= 3 && fabsf(pixel[1] - g) <= 4 && abs(pixel[2] - y) <= 2 && pixel[3] == 255,
             @"broadcast %dx at %d %d sample %d got %u %u %u %u", n, x, y, i, pixel[0], pixel[1], pixel[2], pixel[3]);
        pixel += 4;
    }
    SAY(@"%dx sRGB, two tile dispatches, %d samples", n, W*H*n);
    return GT_PASS;
}
