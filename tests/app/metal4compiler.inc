// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

static id<MTL4BinaryFunction> binary4(Test4 *t, NSString *name) {
    MTL4BinaryFunctionDescriptor *d = [MTL4BinaryFunctionDescriptor new];
    d.name = name;
    if ([name isEqualToString:@"f_neg"]) d.options = MTL4BinaryFunctionOptionPipelineIndependent;
    d.functionDescriptor = fn4(@"fptr", name);
    NSError *error = nil;
    id<MTL4BinaryFunction> f = [t->compiler newBinaryFunctionWithDescriptor:d compilerTaskOptions:nil error:&error];
    // Inspect function types on the linked handles. An unlinked binary may report zero.
    NEED(f, @"binary %@: %@", name, error);
    return f;
}

static void specialize4(void) {
    Test4 t = start4();
    MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
    pd.vertexFunctionDescriptor = fn4(@"basic", @"vs_rect");
    pd.fragmentFunctionDescriptor = fn4(@"basic", @"fs_color");
    MTL4RenderPipelineColorAttachmentDescriptor *c = pd.colorAttachments[0];
    c.pixelFormat = MTLPixelFormatUnspecialized;
    c.blendingState = MTL4BlendStateUnspecialized;
    c.sourceRGBBlendFactor = c.destinationRGBBlendFactor = MTLBlendFactorUnspecialized;
    c.rgbBlendOperation = MTLBlendOperationUnspecialized;
    c.writeMask = MTLColorWriteMaskUnspecialized;
    id<MTLRenderPipelineState> base = render4(&t, pd);
    MTL4RenderPipelineDescriptor *values = (id)[base newRenderPipelineDescriptorForSpecialization];
    NEED(values && values.colorAttachments[0].pixelFormat == MTLPixelFormatUnspecialized, @"missing specialization descriptor");
    c = values.colorAttachments[0];
    c.pixelFormat = RGBA8;
    c.blendingState = MTL4BlendStateEnabled;
    c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    c.rgbBlendOperation = MTLBlendOperationAdd;
    c.writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskBlue;
    NSError *error = nil;
    id<MTLRenderPipelineState> p = [t.compiler newRenderPipelineStateBySpecializationWithDescriptor:values pipeline:base error:&error];
    NEED(p, @"specialization: %@", error);
    GRect rect = box(-1, 1, 1, -1, 1, 1, 0, .25);
    id<MTLBuffer> vertices = gt_buf(&rect, sizeof rect);
    id<MTLTexture> color = priv(RGBA8, 32);
    MTL4RenderPassDescriptor *pass = pass4(color);
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);
    begin4(&t, @[vertices, color]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [t.table setAddress:vertices.gpuAddress atIndex:0];
    [e setArgumentTable:t.table atStages:MTLRenderStageVertex];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    gt_px(gt_read(color, 4), 32, 16, 16, (float[]){.25f, 0, .75f, 1}, 2, @"specialized blend");
}

static BOOL specializeTile4(void) {
    Test4 t = start4();
    MTL4TileRenderPipelineDescriptor *d = [MTL4TileRenderPipelineDescriptor new];
    d.tileFunctionDescriptor = fn4(@"tile", @"tile_implicit");
    d.threadgroupSizeMatchesTileSize = YES;
    d.rasterSampleCount = 1;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatUnspecialized;
    NSError *creation = nil;
    id<MTLRenderPipelineState> base = [t.compiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&creation];
    if (!base && creation) return NO;                 // some GPUs require a concrete format for every tile output
    MTL4TileRenderPipelineDescriptor *values = (id)[base newRenderPipelineDescriptorForSpecialization];
    NEED([values isKindOfClass:MTL4TileRenderPipelineDescriptor.class] &&
         values.colorAttachments[0].pixelFormat == MTLPixelFormatUnspecialized, @"missing tile specialization descriptor");
    values.colorAttachments[0].pixelFormat = RGBA8;
    NSError *error = nil;
    id<MTLRenderPipelineState> p = [t.compiler newRenderPipelineStateBySpecializationWithDescriptor:values pipeline:base error:&error];
    NEED(p, @"tile specialization: %@", error);
    id<MTLTexture> color = priv(RGBA8, 32);
    MTL4RenderPassDescriptor *pass = pass4(color);
    pass.tileWidth = pass.tileHeight = 32;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(.25, 0, 1, 1);
    begin4(&t, @[color]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    gt_px(gt_read(color, 4), 32, 16, 16, (float[]){.75f, 1, 0, 1}, 2, @"specialized tile");
    return YES;
}

static void mappedColors4(void) {
    Test4 t = start4();
    MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
    d.vertexFunctionDescriptor = fn4(@"basic", @"vs_rect");
    d.fragmentFunctionDescriptor = fn4(@"basic", @"fs_two");
    d.colorAttachments[0].pixelFormat = d.colorAttachments[1].pixelFormat = RGBA8;
    d.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
    id<MTLRenderPipelineState> p = render4(&t, d);
    GRect rect = box(-1, 1, 1, -1, 1, 0, 0, 1);
    id<MTLBuffer> vertices = gt_buf(&rect, sizeof rect);
    id<MTLTexture> a = priv(RGBA8, 32), b = priv(RGBA8, 32);
    MTL4RenderPassDescriptor *pass = pass4(a);
    pass.supportColorAttachmentMapping = YES;
    id<MTLBuffer> counts = gt_buf(NULL, 256);
    uint64_t *visible = counts.contents;
    visible[0] = 573;
    visible[1] = 665;
    pass.visibilityResultBuffer = counts;
    pass.colorAttachments[1].texture = b;
    pass.colorAttachments[1].loadAction = MTLLoadActionClear;
    pass.colorAttachments[1].storeAction = MTLStoreActionStore;
    MTLLogicalToPhysicalColorAttachmentMap *map = [MTLLogicalToPhysicalColorAttachmentMap new];
    [map setPhysicalIndex:1 forLogicalIndex:0];
    [map setPhysicalIndex:0 forLogicalIndex:1];
    begin4(&t, @[a, b, vertices, counts]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [t.table setAddress:vertices.gpuAddress atIndex:0];
    [e setArgumentTable:t.table atStages:MTLRenderStageVertex];
    [e setColorAttachmentMap:map];
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
    [e setScissorRect:(MTLScissorRect){0, 0, 16, 32}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [e setColorAttachmentMap:nil];
    [e setScissorRect:(MTLScissorRect){16, 0, 16, 32}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
    [e setScissorRect:(MTLScissorRect){16, 0, 4, 16}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    NEED(visible[0] == 1024 && visible[1] == 64, @"mapped visibility %llu and %llu", visible[0], visible[1]);
    const float red[] = {1,0,0,1}, cyan[] = {0,1,1,0};
    NSData *first = gt_read(a, 4), *second = gt_read(b, 4);
    for (int x = 0; x < 32; x++) {
        gt_px(first, 32, x, 16, x < 16 ? cyan : red, 1, @"first attachment");
        gt_px(second, 32, x, 16, x < 16 ? red : cyan, 1, @"second attachment");
    }
}

T(m4_compiler) {
    Test4 t = start4();
    NSError *error = nil;
    id<MTL4BinaryFunction> negate = binary4(&t, @"f_neg"), square = binary4(&t, @"f_sq");
    MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fn4(@"fptr", @"call");
    pd.supportBinaryLinking = YES;
    pd.options = [MTL4PipelineOptions new];
    pd.options.shaderReflection = MTL4ShaderReflectionBindingInfo;
    MTL4StaticLinkingDescriptor *link = [MTL4StaticLinkingDescriptor new];
    link.functionDescriptors = @[fn4(@"fptr", @"f_add")];
    pd.staticLinkingDescriptor = link;
    MTL4PipelineStageDynamicLinkingDescriptor *dynamic = [MTL4PipelineStageDynamicLinkingDescriptor new];
    dynamic.binaryLinkedFunctions = @[negate, square];
    id<MTLComputePipelineState> p = [t.compiler newComputePipelineStateWithDescriptor:pd dynamicLinkingDescriptor:dynamic
                                                                    compilerTaskOptions:nil error:&error];
    NEED(p, @"linking: %@", error);
    BOOL outputBinding = NO;
    for (id<MTLBinding> binding in p.reflection.bindings)
        if (binding.type == MTLBindingTypeBuffer && binding.index == 1) outputBinding = YES;
    NEED(outputBinding, @"missing reflected output buffer");
    MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor new];
    d.functionCount = 3;
    id<MTLVisibleFunctionTable> table = [p newVisibleFunctionTableWithDescriptor:d];
    id<MTLFunctionHandle> add = [p functionHandleWithName:@"f_add"];
    id<MTLFunctionHandle> neg = [p functionHandleWithBinaryFunction:negate];
    id<MTLFunctionHandle> sq = [p functionHandleWithBinaryFunction:square];
    NEED(table && add && neg && sq, @"table %d handles %d %d %d", table != nil, add != nil, neg != nil, sq != nil);
    NEED(add.functionType == MTLFunctionTypeVisible && neg.functionType == MTLFunctionTypeVisible &&
         sq.functionType == MTLFunctionTypeVisible, @"unexpected function types %lu, %lu, %lu",
         (unsigned long)add.functionType, (unsigned long)neg.functionType, (unsigned long)sq.functionType);
    [table setFunction:add atIndex:0];
    id<MTLFunctionHandle> independent = [gDev functionHandleWithBinaryFunction:negate];
    // The device can return nil for visible functions. Exercise its handle whenever one is available.
    [table setFunction:independent ?: neg atIndex:1];
    [table setFunction:sq atIndex:2];
    id<MTLBuffer> out = gt_buf(NULL, 256);
    begin4(&t, @[table, out]);
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e setComputePipelineState:p];
    [t.table setResource:table.gpuResourceID atBufferIndex:0];
    [t.table setAddress:out.gpuAddress atIndex:1];
    [e setArgumentTable:t.table];
    [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    const int *result = out.contents;
    for (int i = 0; i < 64; i++) {
        int expected = i % 3 == 0 ? i + 100 : i % 3 == 1 ? -i : i * i;
        NEED(result[i] == expected, @"function %d at %d returned %d, expected %d", i % 3, i, result[i], expected);
    }

    // A failed task must still finish and report the error. Mutating its input after submission must not rescue it.
    MTL4LibraryDescriptor *bad = [MTL4LibraryDescriptor new];
    bad.source = @"kernel void broken( {";
    __block BOOL rejected = NO;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTL4CompilerTask> task = [t.compiler newLibraryWithDescriptor:bad
        completionHandler:^(id<MTLLibrary> library, NSError *failure) {
            rejected = !library && failure;
            dispatch_semaphore_signal(done);
        }];
    bad.source = @"kernel void valid() {}";
    NEED(task && !dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"missing error callback");
    [task waitUntilCompleted];
    NEED(task.status == MTL4CompilerTaskStatusFinished && rejected, @"invalid source should fail asynchronously");
    specialize4();
    BOOL tile = specializeTile4();
    mappedColors4();
    SAY(@"binary linking, reflection, 64 calls (%@ handle), async error, %@ specialization and attachment mapping", independent ? @"device" : @"pipeline", tile ? @"render/tile" : @"render");
    return GT_PASS;
}

// A single immutable base can yield unrelated states. The second target
// keeps its format and channel mask, even when the caller asks to change them.
T(m4_specialize) {
    Test4 t = start4();
    MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
    d.vertexFunctionDescriptor = fn4(@"basic", @"vs_rect");
    d.fragmentFunctionDescriptor = fn4(@"basic", @"fs_two");
    MTL4RenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
    c.pixelFormat = MTLPixelFormatUnspecialized;
    c.writeMask = MTLColorWriteMaskUnspecialized;
    c.blendingState = MTL4BlendStateUnspecialized;
    c.sourceRGBBlendFactor = c.destinationRGBBlendFactor = MTLBlendFactorUnspecialized;
    c.sourceAlphaBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorUnspecialized;
    c.rgbBlendOperation = c.alphaBlendOperation = MTLBlendOperationUnspecialized;
    d.colorAttachments[1].pixelFormat = RGBA8;
    d.colorAttachments[1].writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskBlue;
    id<MTLRenderPipelineState> base = render4(&t, d);
    MTL4RenderPipelineDescriptor *values = (id)[base newRenderPipelineDescriptorForSpecialization];
    NEED(values && values.colorAttachments[0].alphaBlendOperation == MTLBlendOperationUnspecialized, @"deferred alpha");
    values.colorAttachments[0].pixelFormat = RGBA8;
    // Leave every other deferred field at its documented default.
    NSError *failure = nil;
    id<MTLRenderPipelineState> plain = [t.compiler newRenderPipelineStateBySpecializationWithDescriptor:values pipeline:base error:&failure];
    NEED(plain, @"default specialization %@", failure);
    values = (id)[base newRenderPipelineDescriptorForSpecialization];
    c = values.colorAttachments[0];
    NEED(c.pixelFormat == MTLPixelFormatUnspecialized, @"base mutated by specialization");
    c.pixelFormat = RGBA8;
    c.blendingState = MTL4BlendStateEnabled;
    c.writeMask = MTLColorWriteMaskAll;
    c.sourceRGBBlendFactor = MTLBlendFactorOne;
    c.destinationRGBBlendFactor = MTLBlendFactorOne;
    c.sourceAlphaBlendFactor = MTLBlendFactorOne;
    c.destinationAlphaBlendFactor = MTLBlendFactorOne;
    c.rgbBlendOperation = MTLBlendOperationReverseSubtract;
    c.alphaBlendOperation = MTLBlendOperationSubtract;
    values.colorAttachments[1].writeMask = MTLColorWriteMaskAll;
    __block id<MTLRenderPipelineState> blend;
    __block NSError *asyncError;
    dispatch_semaphore_t signal = dispatch_semaphore_create(0);
    id<MTL4CompilerTask> task = [t.compiler newRenderPipelineStateBySpecializationWithDescriptor:values pipeline:base
        completionHandler:^(id<MTLRenderPipelineState> result, NSError *error) {
            blend = result;
            asyncError = error;
            dispatch_semaphore_signal(signal);
        }];
    NEED(task && !dispatch_semaphore_wait(signal, dispatch_time(DISPATCH_TIME_NOW, 10*NSEC_PER_SEC)), @"specialization callback");
    [task waitUntilCompleted];
    NEED(blend && !asyncError && task.status == MTL4CompilerTaskStatusFinished, @"async specialization %@", asyncError);
    if (gTry) {
        NSError *invalid = nil;
        NEED(![t.compiler newRenderPipelineStateBySpecializationWithDescriptor:values pipeline:blend error:&invalid] && invalid,
             @"specialized a fully specified pipeline");
    }
    GRect rect = box(-1, 1, 1, -1, .25f, .5f, .125f, .75f);
    id<MTLBuffer> vertices = gt_buf(&rect, sizeof rect);
    id<MTLTexture> a = priv(RGBA8, 32), b = priv(RGBA8, 32);
    MTL4RenderPassDescriptor *pass = pass4(a);
    pass.colorAttachments[0].clearColor = MTLClearColorMake(.75, .75, .875, .25);
    pass.colorAttachments[1].texture = b;
    pass.colorAttachments[1].loadAction = MTLLoadActionClear;
    pass.colorAttachments[1].storeAction = MTLStoreActionStore;
    pass.colorAttachments[1].clearColor = MTLClearColorMake(0, .25, 0, 1);
    begin4(&t, @[a, b, vertices]);
    id<MTL4RenderCommandEncoder> e = [t.buffer renderCommandEncoderWithDescriptor:pass];
    [t.table setAddress:vertices.gpuAddress atIndex:0];
    [e setArgumentTable:t.table atStages:MTLRenderStageVertex];
    for (NSUInteger i = 0; i < 2; i++) {
        [e setRenderPipelineState:i ? blend : plain];
        [e setScissorRect:(MTLScissorRect){16*i, 0, 16, 32}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    NSData *first = gt_read(a, 4), *second = gt_read(b, 4);
    gt_px(first, 32, 8, 16, (float[]){.25f,.5f,.125f,.75f}, 1, @"defaults");
    gt_px(first, 32, 24, 16, (float[]){.5f,.25f,.75f,.5f}, 2, @"independent alpha");
    for (int x = 8; x < 32; x += 16)
        gt_px(second, 32, x, 16, (float[]){.75f,.25f,.875f,1}, 1, @"fixed channels");
    SAY(@"two pipelines, default fields, independent alpha, fixed write mask, async compilation");
    return GT_PASS;
}
