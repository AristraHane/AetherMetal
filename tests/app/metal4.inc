// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Included from new.m. Exercise Metal 4 directly, using the same precompiled functions and pixel checks as Metal 3.
typedef struct {
    id<MTL4CommandQueue> queue;
    id<MTL4CommandBuffer> buffer;
    id<MTL4CommandAllocator> allocator;
    id<MTL4Compiler> compiler;
    id<MTL4ArgumentTable> table;
    id<MTLResidencySet> resources;
} Test4;

static Test4 start4(void) {
    if (@available(iOS 26, macOS 26, *)) {
        if (!gTry && !gForce && ![gDev supportsFamily:MTLGPUFamilyMetal4]) gt_skip(@"family metal4 is not claimed");
        gt_can(gDev, @selector(newMTL4CommandQueue));
        NSError *error = nil;
        MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 4;
        ad.maxTextureBindCount = 4;
        ad.maxSamplerStateBindCount = 1;
        ad.supportAttributeStrides = YES;
        ad.initializeBindings = YES;
        Test4 t = { [gDev newMTL4CommandQueue], [gDev newCommandBuffer], [gDev newCommandAllocator],
                    [gDev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error],
                    [gDev newArgumentTableWithDescriptor:ad error:&error],
                    [gDev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error] };
        NEED(t.queue && t.buffer && t.allocator && t.compiler && t.table && t.resources, @"Metal 4 setup: %@", error);
        return t;
    }
    gt_skip(@"needs iOS 26");
}

static void begin4(Test4 *t, NSArray *allocations) {
    for (id allocation in allocations) [t->resources addAllocation:allocation];
    [t->resources commit];
    [t->queue addResidencySet:t->resources];
    [t->buffer beginCommandBufferWithAllocator:t->allocator];
}

static MTL4LibraryFunctionDescriptor *fn4(NSString *lib, NSString *name) {
    MTL4LibraryFunctionDescriptor *f = [MTL4LibraryFunctionDescriptor new];
    f.library = gt_lib(lib);
    f.name = name;
    return f;
}

static MTL4RenderPassDescriptor *pass4(id<MTLTexture> color) {
    MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
    pass.colorAttachments[0].texture = color;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = kBlack;
    return pass;
}

static id<MTLRenderPipelineState> render4(Test4 *t, MTL4PipelineDescriptor *descriptor) {
    NSError *error = nil;
    id<MTLRenderPipelineState> p = [t->compiler newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];
    NEED(p, @"render pipeline: %@", error);
    return p;
}

T(m4_indirect) {
    Test4 t = start4();
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    uint32_t add = 17;
    bool negate = true;
    [values setConstantValue:&add type:MTLDataTypeUInt atIndex:0];
    [values setConstantValue:&negate type:MTLDataTypeBool atIndex:1];
    MTL4SpecializedFunctionDescriptor *f = [MTL4SpecializedFunctionDescriptor new];
    f.functionDescriptor = fn4(@"basic", @"constants");
    f.constantValues = values;
    MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = f;
    __block id<MTLComputePipelineState> pipeline;
    __block NSError *failure;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTL4CompilerTask> task = [t.compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil
        completionHandler:^(id<MTLComputePipelineState> state, NSError *error) {
            pipeline = state;
            failure = error;
            dispatch_semaphore_signal(done);
        }];
    NEED(task && !dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no compiler callback");
    [task waitUntilCompleted];
    NEED(pipeline && task.status == MTL4CompilerTaskStatusFinished, @"async pipeline: %@", failure);
    // Both indirect records are written on the GPU. The second grid has a partial final group.
    uint32_t groups[] = { 3, 1, 1, 37, 1, 1, 16, 1, 1 };
    id<MTLBuffer> src = gt_buf(groups, sizeof groups), grid = gt_buf(NULL, 64), data = gt_buf(NULL, 1024);
    begin4(&t, @[src, grid, data]);
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    [e setArgumentTable:t.table];
    [t.table setAddress:data.gpuAddress atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [e copyFromBuffer:src sourceOffset:0 toBuffer:grid destinationOffset:16 size:sizeof groups];
    [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [t.table setAddress:data.gpuAddress + 256 atIndex:0];
    [e dispatchThreadgroupsWithIndirectBuffer:grid.gpuAddress + 16 threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [t.table setAddress:data.gpuAddress + 512 atIndex:0];
    [e dispatchThreadsWithIndirectBuffer:grid.gpuAddress + 28];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    const int *p = data.contents;
    for (int i = 0; i < 64; i++) {
        NEED(p[i] == (i < 16 ? -17-i : 0), @"before copy [%d] = %d", i, p[i]);
        NEED(p[i+64] == (i < 48 ? -17-i : 0), @"indirect [%d] = %d", i, p[i+64]);
    }
    for (int i = 0; i < 64; i++)
        NEED(p[i+128] == (i < 37 ? -17-i : 0), @"indirect threads [%d] = %d", i, p[i+128]);
    SAY(@"async specialization, compute / copy / indirect groups and threads");
    return GT_PASS;
}

T(m4_depth) {
    Test4 t = start4();
    MTLVertexDescriptor *vd = [MTLVertexDescriptor new];
    vd.attributes[0].format = MTLVertexFormatFloat3;
    vd.attributes[1].format = MTLVertexFormatUChar4Normalized;
    vd.attributes[1].offset = 12;
    vd.attributes[2].format = MTLVertexFormatFloat2;
    vd.attributes[2].offset = 16;
    vd.layouts[0].stride = MTLBufferLayoutStrideDynamic;
    MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
    pd.vertexFunctionDescriptor = fn4(@"basic", @"vs_fetch");
    pd.fragmentFunctionDescriptor = fn4(@"basic", @"fs_color");
    pd.vertexDescriptor = vd;
    pd.colorAttachments[0].pixelFormat = RGBA8;
    id<MTLRenderPipelineState> pipeline = render4(&t, pd);
    MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
    ds.depthWriteEnabled = YES;
    ds.depthCompareFunction = MTLCompareFunctionLess;
    id<MTLDepthStencilState> state = [gDev newDepthStencilStateWithDescriptor:ds];
    struct Vertex4 { float x,y,z; uint8_t color[4]; float move[2], padding[2]; } vtx[8] = {};
    for (int i = 0; i < 8; i++) {
        vtx[i].x = i & 1 ? (i < 4 ? 0 : 1) : -1;
        vtx[i].y = i & 2 ? -1 : 1;
        vtx[i].z = i < 4 ? .25 : .75;
        vtx[i].color[i < 4 ? 0 : 1] = vtx[i].color[3] = 255;
    }
    uint16_t indices[] = { 0, 1, 2, 2, 1, 3 };
    MTLDrawIndexedPrimitivesIndirectArguments draw = { 6, 1, 0, 0, 0 };
    id<MTLBuffer> vb = gt_buf(vtx, sizeof vtx), ib = gt_buf(indices, sizeof indices), args = gt_buf(&draw, sizeof draw);
    id<MTLTexture> color = priv(RGBA8, 32), depth = priv(MTLPixelFormatDepth32Float, 32);
    MTL4RenderPassDescriptor *pass = pass4(color);
    pass.depthAttachment.texture = depth;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.clearDepth = 1;
    pass.depthAttachment.storeAction = MTLStoreActionDontCare;
    begin4(&t, @[vb, ib, args, color, depth]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass];
    [e setDepthStencilState:state];
    [e setRenderPipelineState:pipeline];
    [e setArgumentTable:t.table atStages:MTLRenderStageVertex];
    [t.table setAddress:vb.gpuAddress attributeStride:sizeof *vtx atIndex:0];
    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt16 indexBuffer:ib.gpuAddress
           indexBufferLength:ib.length indirectBuffer:args.gpuAddress];
    [t.table setAddress:vb.gpuAddress + 4 * sizeof *vtx attributeStride:sizeof *vtx atIndex:0];
    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                 indexBuffer:ib.gpuAddress indexBufferLength:ib.length];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    NSData *pixels = gt_read(color, 4);
    for (int x = 0; x < 32; x++) gt_px(pixels, 32, x, 16, x < 16 ? (float[]){1,0,0,1} : (float[]){0,1,0,1}, 1, @"depth");
    SAY(@"dynamic stride, indirect indices, depth occlusion");
    return GT_PASS;
}

T(m4_counters) {
    Test4 t = start4();
    NSError *error = nil;
    MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new];
    d.type = MTL4CounterHeapTypeTimestamp;
    d.count = 3;
    id<MTL4CounterHeap> heap = [gDev newCounterHeapWithDescriptor:d error:&error];
    NEED(heap && [gDev queryTimestampFrequency] && [gDev sizeOfCounterHeapEntry:d.type] == 8, @"timestamp heap: %@", error);
    NSRange range = NSMakeRange(0, 3);
    [heap invalidateCounterRange:range];
    id<MTLBuffer> data = gt_buf(NULL, 32768), result = gt_buf(NULL, 256);
    id<MTLSharedEvent> event = [gDev newSharedEvent];
    [t.queue signalEvent:event value:1];
    [t.queue waitForEvent:event value:1];
    begin4(&t, @[data, result]);
    [t.buffer writeTimestampIntoHeap:heap atIndex:0];
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e fillBuffer:data range:NSMakeRange(0, data.length) value:77];
    [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:heap atIndex:1];
    [e endEncoding];
    [t.buffer writeTimestampIntoHeap:heap atIndex:2];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    NEED(event.signaledValue >= 1 && ((uint8_t *)data.contents)[32767] == 77, @"signal or fill missing");
    NSData *times = [heap resolveCounterRange:range];
    const uint64_t *ticks = times.bytes;
    // A timestamp waits on earlier work but does not hold up later stages.
    NEED(times.length == 24, @"wrong number of timestamps");
    for (int i = 0; i < 3; i++) NEED(ticks[i] && ticks[i] != UINT64_MAX, @"no timestamp at %d", i);
    [heap invalidateCounterRange:NSMakeRange(0, 1)];
    NSData *again = [heap resolveCounterRange:range];
    const uint64_t *valid = again.bytes;
    NEED(again.length == 24 && !valid[0] && valid[1] == ticks[1] && valid[2] == ticks[2], @"partial invalidation");
    [t.allocator reset];
    [t.buffer beginCommandBufferWithAllocator:t.allocator];
    [t.buffer resolveCounterHeap:heap withRange:range intoBuffer:MTL4BufferRangeMake(result.gpuAddress, result.length)
                       waitFence:nil updateFence:nil];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    NEED(!memcmp(valid, result.contents, 24), @"CPU and GPU counter resolves differ");
    // Only the embedded driver is under test here. API validation on a reference device may abort on invalid input.
    if (gTry) {
        [t.allocator reset];
        [t.buffer beginCommandBufferWithAllocator:t.allocator];
        [t.buffer resolveCounterHeap:heap withRange:range intoBuffer:MTL4BufferRangeMake(result.gpuAddress, 8)
                           waitFence:nil updateFence:nil];
        [t.buffer endCommandBuffer];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block NSError *failure;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) { failure = f.error; dispatch_semaphore_signal(done); }];
        id<MTL4CommandBuffer> buffer = t.buffer;
        [t.queue commit:&buffer count:1 options:options];
        NEED(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)), @"no error callback");
        NEED([failure.domain isEqual:MTL4CommandQueueErrorDomain], @"bad counter range feedback: %@", failure);
        NEED(!memcmp(valid, result.contents, 24), @"invalid resolve changed its destination");
    }
    SAY(@"events, timestamp heap, CPU/GPU resolve, allocator reset, feedback");
    return GT_PASS;
}

#if TARGET_OS_IOS
#import <UIKit/UIKit.h>
#import <QuartzCore/CAMetalLayer.h>

// Exercise the actual display path. The CLI has no window or Core Animation scene.
T(m4_drawable) {
    Test4 t = start4();
    __block CAMetalLayer *layer;
    dispatch_sync(dispatch_get_main_queue(), ^{
        for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
            if (![scene isKindOfClass:UIWindowScene.class] || scene.activationState != UISceneActivationStateForegroundActive) continue;
            UIWindow *window = ((UIWindowScene *)scene).keyWindow;
            if (!window) continue;
            layer = [CAMetalLayer layer];
            layer.device = gDev;
            layer.frame = CGRectMake(8, CGRectGetMidY(window.bounds), 16, 16);
            layer.drawableSize = CGSizeMake(32, 32);
            layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            layer.framebufferOnly = NO;
            [window.layer addSublayer:layer];
            break;
        }
    });
    NEED(layer, @"no foreground window");
    @try {
        id<CAMetalDrawable> frame = [layer nextDrawable];
        NEED(frame && frame.texture.device == gDev, @"no drawable on the requested device");
        dispatch_semaphore_t shown = dispatch_semaphore_create(0), done = dispatch_semaphore_create(0);
        [frame addPresentedHandler:^(id<MTLDrawable> drawable) { dispatch_semaphore_signal(shown); }];
        __block NSError *error;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) { error = f.error; dispatch_semaphore_signal(done); }];
        id<MTLBuffer> pixels = gt_buf(NULL, 256 * 32);
        if (layer.residencySet) [t.queue addResidencySet:layer.residencySet];
        begin4(&t, @[pixels, frame.texture]);
        MTL4RenderPassDescriptor *pass = pass4(frame.texture);
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 1, 0, 1);
        [[t.buffer renderCommandEncoderWithDescriptor:pass] endEncoding];
        id<MTL4ComputeCommandEncoder> blit = [t.buffer computeCommandEncoder];
        [blit barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [blit copyFromTexture:frame.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(32,32,1) toBuffer:pixels destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:8192];
        [blit endEncoding];
        [t.buffer endCommandBuffer];
        [t.queue waitForDrawable:frame];
        id<MTL4CommandBuffer> buffer = t.buffer;
        [t.queue commit:&buffer count:1 options:options];
        [t.queue signalDrawable:frame];
        [frame present];
        NEED(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) && !error, @"drawable submission: %@", error);
        NEED(!dispatch_semaphore_wait(shown, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)), @"no presentation callback");
        const uint32_t *p = pixels.contents;
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++)
            NEED(p[y * 64 + x] == 0xff00ff00U, @"drawable pixel %d,%d = %08x", x, y, p[y * 64 + x]);
        SAY(@"CAMetalLayer, BGRA readback and presentation callback");
    } @finally {
        dispatch_sync(dispatch_get_main_queue(), ^{ [layer removeFromSuperlayer]; });
    }
    return GT_PASS;
}
#endif

// The byte-pattern fill is a system extension, separate from Metal's public
// buffer fill. Save the pattern at encode time and leave neighbouring texels alone.
@protocol GTTextureFill
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice region:(MTLRegion)region
              bytes:(const void *)bytes length:(NSUInteger)length;
@end

T(m4_fill) {
    Test4 t = start4();
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8 width:512 height:256 mipmapped:YES];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = 2;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [gDev newTextureWithDescriptor:d];
    NEED(tex, @"no array texture");
    id<MTLBuffer> out = gt_buf(NULL, 2*256*128*4);
    begin4(&t, @[tex, out]);
    id<MTL4ComputeCommandEncoder, GTTextureFill> e = (id)[t.buffer computeCommandEncoder];
    if (![e respondsToSelector:@selector(fillTexture:level:slice:region:bytes:length:)]) {
        [e endEncoding];
        [t.buffer endCommandBuffer];
        gt_skip(@"no system texture fill");
    }
    uint32_t initial = 0x33445566, paint = 0xc9e7249b;
    for (int i = 0; i < 2; i++)
        [e fillTexture:tex level:1 slice:i region:MTLRegionMake2D(0,0,256,128) bytes:&initial length:sizeof initial];
    [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    [e fillTexture:tex level:1 slice:1 region:MTLRegionMake2D(3,4,249,113) bytes:&paint length:sizeof paint];
    paint = initial = 0;
    [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    for (int i = 0; i < 2; i++)
        [e copyFromTexture:tex sourceSlice:i sourceLevel:1 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(256,128,1)
                  toBuffer:out destinationOffset:i*256*128*4 destinationBytesPerRow:1024 destinationBytesPerImage:256*128*4];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    const uint32_t *q = out.contents;
    for (int i = 0; i < 2; i++) for (int y = 0; y < 128; y++) for (int x = 0; x < 256; x++) {
        uint32_t want = i && x >= 3 && x < 252 && y >= 4 && y < 117 ? 0xc9e7249b : 0x33445566;
        uint32_t got = q[(i*128+y)*256+x];
        NEED(got == want, @"fill slice %d pixel %d,%d got %08x expected %08x",i,x,y,got,want);
    }
    SAY(@"byte pattern, level 1, two slices, partial rectangle, 65536 texels");
    return GT_PASS;
}

T(m4_allocator) {
    Test4 t = start4();
    MTL4ComputePipelineDescriptor *d = [MTL4ComputePipelineDescriptor new];
    d.computeFunctionDescriptor = fn4(@"basic", @"copy");
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [t.compiler newComputePipelineStateWithDescriptor:d compilerTaskOptions:nil error:&error];
    NEED(pipeline, @"allocator pipeline %@", error);
    enum { B = 3, Dispatches = 97, Words = 16, Count = B * Dispatches * Words };
    id<MTLBuffer> src = gt_buf(NULL, Count * 4), dst = gt_buf(NULL, Count * 4);
    id<MTL4CommandBuffer> buffers[B] = {t.buffer, [gDev newCommandBuffer], [gDev newCommandBuffer]};
    uint64_t first = 0;
    for (int round = 0; round < 3; ++round) {
        uint32_t *in = src.contents, *out = dst.contents;
        for (int i = 0; i < Count; ++i) { in[i] = round*Count + i; out[i] = 0; }
        if (!round) begin4(&t, @[src, dst]);
        else [t.allocator reset];
        // Record every buffer before committing any one of them. All records
        // must retain distinct addresses until the corresponding GPU work ends.
        for (int i = 0; i < B; ++i) {
            if (i || round) [buffers[i] beginCommandBufferWithAllocator:t.allocator];
            id<MTL4ComputeCommandEncoder> e = [buffers[i] computeCommandEncoder];
            [e setComputePipelineState:pipeline];
            [e setArgumentTable:t.table];
            for (int j = 0; j < Dispatches; ++j) {
                uint32_t offset = (i*Dispatches+j)*Words*4;
                [t.table setAddress:src.gpuAddress+offset atIndex:0];
                [t.table setAddress:dst.gpuAddress+offset atIndex:1];
                [e dispatchThreads:MTLSizeMake(Words,1,1) threadsPerThreadgroup:MTLSizeMake(Words,1,1)];
            }
            [e endEncoding];
            [buffers[i] endCommandBuffer];
        }
        uint64_t size = [t.allocator allocatedSize];
        if (!round) first = size;
        NEED(size && (!gTry || size == first), @"allocator size %llu first %llu", size, first);
        for (int i = 0; i < B; ++i) run4(t.queue, buffers[i]);
        for (int i = 0; i < Count; ++i)
            NEED(out[i] == in[i]+1, @"allocator round %d word %d got %u expected %u", round, i, out[i], in[i]+1);
    }
    SAY(@"three buffers, two resets, %llu bytes, %d dispatches", first, 3*B*Dispatches);
    return GT_PASS;
}
