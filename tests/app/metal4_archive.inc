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
        MTL4BinaryFunctionDescriptor *item = [MTL4BinaryFunctionDescriptor new];
        item.name = @"archived_negate";
        item.functionDescriptor = fn4(@"fptr", @"f_neg");
        item.options = MTL4BinaryFunctionOptionPipelineIndependent;
        NEED([writer newBinaryFunctionWithDescriptor:item compilerTaskOptions:nil error:&error], @"mixed capture %@", error);
        NEED([writer.pipelineDataSetSerializer serializeAsArchiveAndFlushToURL:first error:&error], @"write compute: %@", error);
        NEED([writer newRenderPipelineStateWithDescriptor:render compilerTaskOptions:nil error:&error], @"capture render: %@", error);
        NEED([writer.pipelineDataSetSerializer serializeAsArchiveAndFlushToURL:second error:&error], @"write render: %@", error);
        writer = nil;
        id<MTL4Archive> a = [gDev newArchiveWithURL:first error:&error];
        NEED(a, @"read compute: %@", error);
        id<MTL4Archive> b = [gDev newArchiveWithURL:second error:&error];
        NEED(b, @"read render: %@", error);
        id<MTL4BinaryFunction> function = [a newBinaryFunctionWithDescriptor:item error:&error];
        NEED(function, @"mixed function miss %@", error);
        NSError *afterFlush = nil;
        NEED(![b newBinaryFunctionWithDescriptor:item error:&afterFlush] && afterFlush, @"flush retained a function");
        if (gTry) {
            MTL4BinaryFunctionDescriptor *otherFunction = [item copy];
            otherFunction.functionDescriptor = fn4(@"fptr", @"f_add");
            NSError *conflict = nil;
            NEED(![a newBinaryFunctionWithDescriptor:otherFunction error:&conflict] && conflict, @"accepted a same-name mismatch");
        }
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
        SAY(@"%lu script bytes, mixed archive, flush, strict miss, compiler fallback", (unsigned long)script.length);
    } @finally {
        [NSFileManager.defaultManager removeItemAtURL:first error:nil];
        [NSFileManager.defaultManager removeItemAtURL:second error:nil];
    }
    return GT_PASS;
}

// Read back a standalone binary after dropping the capturing compiler and
// reopening the archive. A function from the same library must still miss.
static MTL4BinaryFunctionDescriptor *archiveFunction4(NSString *name) {
    MTL4BinaryFunctionDescriptor *d = [MTL4BinaryFunctionDescriptor new];
    d.name = name;
    d.functionDescriptor = fn4(@"fptr", name);
    return d;
}

// Build a visible specialization and a graph with two calls. The
// reader must distinguish different values and wiring under the same alias.
static MTL4BinaryFunctionDescriptor *specializedArchive4(id<MTLLibrary> library, int offset) {
    MTL4LibraryFunctionDescriptor *source = [MTL4LibraryFunctionDescriptor new];
    source.name = @"archive_offset";
    source.library = library;
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    int factor = 3;
    [values setConstantValue:&offset type:MTLDataTypeInt atIndex:0];
    [values setConstantValue:&factor type:MTLDataTypeInt withName:@"factor"];
    MTL4SpecializedFunctionDescriptor *f = [MTL4SpecializedFunctionDescriptor new];
    f.functionDescriptor = source;
    f.constantValues = values;
    f.specializedName = @"scale_and_offset";
    MTL4BinaryFunctionDescriptor *d = [MTL4BinaryFunctionDescriptor new];
    d.name = @"saved_offset";
    d.functionDescriptor = f;
    return d;
}

static MTL4BinaryFunctionDescriptor *stitchedArchive4(id<MTLLibrary> library, BOOL reverse) {
    MTL4LibraryFunctionDescriptor *plus = [MTL4LibraryFunctionDescriptor new], *times = [MTL4LibraryFunctionDescriptor new];
    plus.library = times.library = library;
    plus.name = @"archive_plus";
    times.name = @"archive_times";
    id input = [[MTLFunctionStitchingInputNode alloc] initWithArgumentIndex:0];
    id mid = [[MTLFunctionStitchingFunctionNode alloc] initWithName:reverse ? times.name : plus.name
                                                        arguments:@[input] controlDependencies:@[]];
    id end = [[MTLFunctionStitchingFunctionNode alloc] initWithName:reverse ? plus.name : times.name
                                                        arguments:@[mid] controlDependencies:@[]];
    MTL4StitchedFunctionDescriptor *f = [MTL4StitchedFunctionDescriptor new];
    f.functionGraph = [[MTLFunctionStitchingGraph alloc] initWithFunctionName:@"composed" nodes:@[mid] outputNode:end attributes:@[]];
    f.functionDescriptors = @[plus, times];
    MTL4BinaryFunctionDescriptor *d = [MTL4BinaryFunctionDescriptor new];
    d.name = @"saved_composed";
    d.functionDescriptor = f;
    return d;
}

static NSString *archiveSource4(void) {
    return @"#include <metal_stdlib>\nusing namespace metal;\n"
            "constant int offset [[function_constant(0)]];\n"
            "constant int factor [[function_constant(1)]];\n"
            "[[visible]] int archive_offset(int x) { return x * factor + offset; }\n"
            "[[stitchable]] int archive_plus(int x) { return x + 7; }\n"
            "[[stitchable]] int archive_times(int x) { return x * 5; }";
}

T(m4_binary_archive) {
    Test4 t = start4();
    NSURL *path = [[NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES] URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
    @try {
        NSError *compileError = nil;
        id<MTLLibrary> library = [gDev newLibraryWithSource:archiveSource4() options:nil error:&compileError];
        NEED(library, @"archive inputs %@", compileError);
        @autoreleasepool {
            id<MTL4Compiler> writer = capture4(MTL4PipelineDataSetSerializerConfigurationCaptureBinaries);
            NSError *error = nil;
            NEED([writer newBinaryFunctionWithDescriptor:archiveFunction4(@"f_sq") compilerTaskOptions:nil error:&error],
                 @"capture function: %@", error.localizedDescription);
            NEED([writer newBinaryFunctionWithDescriptor:specializedArchive4(library, 13) compilerTaskOptions:nil error:&error],
                 @"capture specialization %@", error);
            NEED([writer newBinaryFunctionWithDescriptor:stitchedArchive4(library, NO) compilerTaskOptions:nil error:&error],
                 @"capture graph %@", error);
            NEED([writer.pipelineDataSetSerializer serializeAsArchiveAndFlushToURL:path error:&error],
                 @"write function: %@", error.localizedDescription);
        }
        NSError *error = nil;
        id<MTL4Archive> archive = [gDev newArchiveWithURL:path error:&error];
        NEED(archive, @"read function archive: %@", error.localizedDescription);
        id<MTL4BinaryFunction> square = [archive newBinaryFunctionWithDescriptor:archiveFunction4(@"f_sq") error:&error];
        NEED(square, @"read function: %@", error.localizedDescription);
        id<MTL4BinaryFunction> add = [archive newBinaryFunctionWithDescriptor:specializedArchive4(library, 13) error:&error];
        NEED(add, @"reload specialization %@", error);
        id<MTL4BinaryFunction> graph = [archive newBinaryFunctionWithDescriptor:stitchedArchive4(library, NO) error:&error];
        NEED(graph, @"reload graph %@", error);
        for (MTL4BinaryFunctionDescriptor *changed in @[specializedArchive4(library, 14), stitchedArchive4(library, YES)]) {
            NSError *mismatch = nil;
            NEED(![archive newBinaryFunctionWithDescriptor:changed error:&mismatch] && mismatch, @"changed %@ accepted", changed.name);
        }
        if (gTry) {
            // Drop the descriptions. The reopened file now supplies the
            // actual function bytes and all constants for the GPU calls.
            MTL4BinaryFunctionDescriptor *lookup = [MTL4BinaryFunctionDescriptor new];
            lookup.name = @"saved_offset";
            add = [archive newBinaryFunctionWithDescriptor:lookup error:&error];
            NEED(add, @"name-only specialization %@", error);
            lookup.name = @"saved_composed";
            graph = [archive newBinaryFunctionWithDescriptor:lookup error:&error];
            NEED(graph, @"name-only graph %@", error);
        }
        NSError *miss = nil;
        MTL4BinaryFunctionDescriptor *uncaptured = archiveFunction4(@"f_neg");
        NEED(![archive newBinaryFunctionWithDescriptor:uncaptured error:&miss] && miss, @"uncaptured function accepted or missing error");
        MTL4CompilerTaskOptions *options = [MTL4CompilerTaskOptions new];
        options.lookupArchives = @[archive];
        id<MTL4BinaryFunction> neg = [t.compiler newBinaryFunctionWithDescriptor:uncaptured compilerTaskOptions:options error:&error];
        NEED(neg, @"function fallback: %@", error.localizedDescription);
        MTL4ComputePipelineDescriptor *d = [MTL4ComputePipelineDescriptor new];
        d.computeFunctionDescriptor = fn4(@"fptr", @"call");
        d.supportBinaryLinking = YES;
        MTL4PipelineStageDynamicLinkingDescriptor *links = [MTL4PipelineStageDynamicLinkingDescriptor new];
        links.binaryLinkedFunctions = @[square, neg, add, graph];
        id<MTLComputePipelineState> p = [t.compiler newComputePipelineStateWithDescriptor:d dynamicLinkingDescriptor:links
                                                                    compilerTaskOptions:nil error:&error];
        NEED(p, @"link archived function: %@", error.localizedDescription);
        MTLVisibleFunctionTableDescriptor *td = [MTLVisibleFunctionTableDescriptor new];
        td.functionCount = 3;
        id<MTLVisibleFunctionTable> table = [p newVisibleFunctionTableWithDescriptor:td];
        id<MTLFunctionHandle> a = [p functionHandleWithBinaryFunction:square], b = [p functionHandleWithBinaryFunction:neg];
        NEED(table && a && b, @"archived function handles");
        [table setFunction:a atIndex:0];
        [table setFunction:b atIndex:1];
        [table setFunction:a atIndex:2];
        id<MTLVisibleFunctionTable> second = [p newVisibleFunctionTableWithDescriptor:td];
        id<MTLFunctionHandle> c = [p functionHandleWithBinaryFunction:add], f = [p functionHandleWithBinaryFunction:graph];
        NEED(second && c && f, @"archived specialization and graph handles");
        [second setFunction:c atIndex:0];
        [second setFunction:f atIndex:1];
        [second setFunction:c atIndex:2];
        id<MTLBuffer> out = gt_buf(NULL, 256), extra = gt_buf(NULL, 256);
        begin4(&t, @[table, out, second, extra]);
        id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
        [e setComputePipelineState:p];
        [t.table setResource:table.gpuResourceID atBufferIndex:0];
        [t.table setAddress:out.gpuAddress atIndex:1];
        [e setArgumentTable:t.table];
        [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [t.table setResource:second.gpuResourceID atBufferIndex:0];
        [t.table setAddress:extra.gpuAddress atIndex:1];
        [e setArgumentTable:t.table];
        [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [t.buffer endCommandBuffer];
        run4(t.queue, t.buffer);
        const int *values = out.contents;
        for (int i = 0; i < 64; i++) NEED(values[i] == (i % 3 == 1 ? -i : i*i), @"archived call %d got %d", i, values[i]);
        const int *more = extra.contents;
        for (int i = 0; i < 64; i++)
            NEED(more[i] == (i % 3 == 1 ? (i+7)*5 : i*3+13), @"archived graph or constant %d got %d", i, more[i]);
        SAY(@"standalone binary, specialization, graph, strict misses, fallback, 128 GPU calls");
    } @finally {
        [NSFileManager.defaultManager removeItemAtURL:path error:nil];
    }
    return GT_PASS;
}
