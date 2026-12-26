// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

static id<MTL4Compiler> capture4(MTL4PipelineDataSetSerializerConfiguration configuration) {
    MTL4PipelineDataSetSerializerDescriptor *data = [MTL4PipelineDataSetSerializerDescriptor new];
    data.configuration = configuration;
    MTL4CompilerDescriptor *descriptor = [MTL4CompilerDescriptor new];
    descriptor.pipelineDataSetSerializer = [gDev newPipelineDataSetSerializerWithDescriptor:data];
    NEED(descriptor.pipelineDataSetSerializer, @"no pipeline data set serializer");
    NSError *error = nil;
    id<MTL4Compiler> compiler = [gDev newCompilerWithDescriptor:descriptor error:&error];
    NEED(compiler.pipelineDataSetSerializer, @"no capture compiler: %@", error);
    return compiler;
}

T(m4_archive) {
    Test4 t = start4();
    MTL4ComputePipelineDescriptor *kernel = [MTL4ComputePipelineDescriptor new];
    kernel.computeFunctionDescriptor = fn4(@"basic", @"square");
    MTL4RenderPipelineDescriptor *render = [MTL4RenderPipelineDescriptor new];
    render.vertexFunctionDescriptor = fn4(@"basic", @"vs_rect");
    render.fragmentFunctionDescriptor = fn4(@"basic", @"fs_color");
    render.colorAttachments[0].pixelFormat = RGBA8;
    NSError *error = nil;
    id<MTL4Compiler> writer = capture4(MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors);
    NEED([writer newComputePipelineStateWithDescriptor:kernel compilerTaskOptions:nil error:&error], @"script compute: %@", error);
    NEED([writer newRenderPipelineStateWithDescriptor:render compilerTaskOptions:nil error:&error], @"script render: %@", error);
    NSData *script = [writer.pipelineDataSetSerializer serializeAsPipelinesScriptWithError:&error];
    NEED(script.length > 16, @"empty script: %@", error);

    NSURL *directory = [NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES];
    NSURL *first = [directory URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
    NSURL *second = [directory URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
    @try {
        writer = capture4(MTL4PipelineDataSetSerializerConfigurationCaptureBinaries);
        NEED([writer newComputePipelineStateWithDescriptor:kernel compilerTaskOptions:nil error:&error], @"capture compute: %@", error);
        NEED([writer.pipelineDataSetSerializer serializeAsArchiveAndFlushToURL:first error:&error], @"write compute: %@", error);
        NEED([writer newRenderPipelineStateWithDescriptor:render compilerTaskOptions:nil error:&error], @"capture render: %@", error);
        NEED([writer.pipelineDataSetSerializer serializeAsArchiveAndFlushToURL:second error:&error], @"write render: %@", error);
        writer = nil;
        id<MTL4Archive> a = [gDev newArchiveWithURL:first error:&error];
        NEED(a, @"read compute: %@", error);
        id<MTL4Archive> b = [gDev newArchiveWithURL:second error:&error];
        NEED(b, @"read render: %@", error);
        id<MTLComputePipelineState> compute = [a newComputePipelineStateWithDescriptor:kernel error:&error];
        NEED(compute, @"compute archive miss: %@", error);
        id<MTLRenderPipelineState> graphics = [b newRenderPipelineStateWithDescriptor:render error:&error];
        NEED(graphics, @"render archive miss: %@", error);

        MTL4ComputePipelineDescriptor *other = [MTL4ComputePipelineDescriptor new];
        other.computeFunctionDescriptor = fn4(@"basic", @"copy");
        NSError *miss = nil;
        NEED(![a newComputePipelineStateWithDescriptor:other error:&miss] && miss, @"uncaptured kernel accepted or missing error");
        MTL4CompilerTaskOptions *options = [MTL4CompilerTaskOptions new];
        options.lookupArchives = @[b, a];
        NEED([t.compiler newComputePipelineStateWithDescriptor:kernel compilerTaskOptions:options error:&error], @"second archive: %@", error);
        NEED([t.compiler newRenderPipelineStateWithDescriptor:render compilerTaskOptions:options error:&error], @"first archive: %@", error);
        NEED([t.compiler newComputePipelineStateWithDescriptor:other compilerTaskOptions:options error:&error], @"fallback: %@", error);

        // Execute the two states returned directly by the archives, without a compiler fallback.
        GRect rect = box(-1, 1, 1, -1, .2, .4, .6, 1);
        id<MTLBuffer> vertices = gt_buf(&rect, sizeof rect), output = gt_buf(NULL, 256);
        id<MTLTexture> color = priv(RGBA8, 32);
        begin4(&t, @[vertices, output, color]);
        id<MTL4ComputeCommandEncoder> c = [t.buffer computeCommandEncoder];
        [c setComputePipelineState:compute];
        [t.table setAddress:output.gpuAddress atIndex:0];
        [c setArgumentTable:t.table];
        [c dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [c endEncoding];
        id<MTL4RenderCommandEncoder> r = [t.buffer renderCommandEncoderWithDescriptor:pass4(color)];
        [r setRenderPipelineState:graphics];
        [t.table setAddress:vertices.gpuAddress atIndex:0];
        [r setArgumentTable:t.table atStages:MTLRenderStageVertex];
        [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        [r endEncoding];
        [t.buffer endCommandBuffer];
        run4(t.queue, t.buffer);
        const uint32_t *result = output.contents;
        for (uint32_t i = 0; i < 64; i++) NEED(result[i] == i * i + 7, @"archived kernel index %u: %u", i, result[i]);
        gt_px(gt_read(color, 4), 32, 16, 16, (float[]){.2f, .4f, .6f, 1}, 1, @"archived render");
        SAY(@"%lu script bytes, compute + render archive hits, strict miss, compiler fallback", (unsigned long)script.length);
    } @finally {
        [NSFileManager.defaultManager removeItemAtURL:first error:nil];
        [NSFileManager.defaultManager removeItemAtURL:second error:nil];
    }
    return GT_PASS;
}
