// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
static id<MTL4MachineLearningPipelineState> model4(Test4 *t, NSString *name) {
    NSString *path = [gRes stringByAppendingPathComponent:[name stringByAppendingPathExtension:@"mtlpackage"]];
    if (![NSFileManager.defaultManager fileExistsAtPath:path]) gt_skip(@"missing ML package %@", name);
    NSError *error = nil;
    id<MTLLibrary> library = [gDev newLibraryWithURL:[NSURL fileURLWithPath:path isDirectory:YES] error:&error];
    NEED(library && [library.functionNames containsObject:@"main"], @"model entry %@ %@", name, error);
    MTL4LibraryFunctionDescriptor *function = [MTL4LibraryFunctionDescriptor new];
    function.library = library;
    function.name = @"main";
    MTL4MachineLearningPipelineDescriptor *pd = [MTL4MachineLearningPipelineDescriptor new];
    pd.machineLearningFunctionDescriptor = function;
    pd.options = [MTL4PipelineOptions new];
    pd.options.shaderReflection = MTL4ShaderReflectionBindingInfo;
    id<MTL4MachineLearningPipelineState> state = [t->compiler newMachineLearningPipelineStateWithDescriptor:pd error:&error];
    NEED(state, @"model pipeline %@ %@", name, error);
    return state;
}

// A real ML Program packaged by shaders/metal4_model.py. A GPU copy on either side of
// the network checks that it runs at the right place on the command buffer timeline.
T(m4_ml) {
    Test4 t = start4();
    NSError *error = nil;
    id<MTL4MachineLearningPipelineState> pipeline = model4(&t, @"relu");
    NSArray<id<MTLBinding>> *bindings = pipeline.reflection.bindings;
    NEED(bindings.count == 2 && bindings[0].type == MTLBindingTypeTensor && bindings[1].type == MTLBindingTypeTensor,
         @"ReLU reflection %@", bindings);
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = MTLStorageModePrivate;
    hd.size = MAX(pipeline.intermediatesHeapSize, 65536);
    id<MTLHeap> heap = [gDev newHeapWithDescriptor:hd];
    MTLTensorDescriptor *d = [MTLTensorDescriptor new];
    d.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){16, 1}];
    d.dataType = MTLTensorDataTypeFloat32;
    d.usage = MTLTensorUsageMachineLearning;
    d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){1, 16}];
    id<MTLBuffer> x = gt_buf(NULL, 64), y = gt_buf(NULL, 64);
    id<MTLTensor> input = [x newTensorWithDescriptor:d offset:0 error:&error];
    id<MTLTensor> output = [y newTensorWithDescriptor:d offset:0 error:&error];
    NEED(heap && input && output, @"ML heap or tensor creation %@", error);
    MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
    ad.maxBufferBindCount = 2;
    id<MTL4ArgumentTable> table = [gDev newArgumentTableWithDescriptor:ad error:&error];
    NEED(table, @"ML argument table %@", error);
    [table setResource:input.gpuResourceID atBufferIndex:0];
    [table setResource:output.gpuResourceID atBufferIndex:1];

    id<MTLBuffer> upload = gt_buf(NULL, 64), readback = gt_buf(NULL, 64);
    float *src = upload.contents, *dst = readback.contents;
    begin4(&t, @[input, output, x, y, upload, readback, heap, pipeline]);
    id<MTLFence> uploaded = [gDev newFence], evaluated = [gDev newFence];
    NEED(uploaded && evaluated, @"no ML fences");
    for (int pass = 0; pass < 3; pass++) {
        const BOOL fenced = pass == 2;
        if (pass) {
            [t.allocator reset];
            [t.buffer beginCommandBufferWithAllocator:t.allocator];
        }
        for (int i = 0; i < 16; i++) src[i] = (fenced ? (7 * i) % 17 - 8 : pass ? 5 - i : i - 8) * .25f;
        memset(y.contents, 0xff, 64);
        id<MTL4ComputeCommandEncoder> copy = [t.buffer computeCommandEncoder];
        [copy copyFromBuffer:upload sourceOffset:0 toBuffer:x destinationOffset:0 size:64];
        if (fenced) [copy updateFence:uploaded afterEncoderStages:MTLStageBlit];
        else [copy barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageMachineLearning visibilityOptions:MTL4VisibilityOptionDevice];
        [copy endEncoding];
        id<MTL4MachineLearningCommandEncoder> ml = [t.buffer machineLearningCommandEncoder];
        NEED(ml, @"no machine learning command encoder");
        if (fenced) {
            [ml waitForFence:uploaded beforeEncoderStages:MTLStageMachineLearning];
            [ml barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageMachineLearning visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [ml setPipelineState:pipeline];
        [ml setArgumentTable:table];
        [ml dispatchNetworkWithIntermediatesHeap:heap];
        if (fenced) {
            [ml barrierAfterEncoderStages:MTLStageMachineLearning beforeEncoderStages:MTLStageMachineLearning visibilityOptions:MTL4VisibilityOptionDevice];
            [ml updateFence:evaluated afterEncoderStages:MTLStageMachineLearning];
            [ml barrierAfterStages:MTLStageMachineLearning beforeQueueStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [ml endEncoding];
        copy = [t.buffer computeCommandEncoder];
        if (fenced) [copy waitForFence:evaluated beforeEncoderStages:MTLStageBlit];
        else [copy barrierAfterQueueStages:MTLStageMachineLearning beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [copy copyFromBuffer:y sourceOffset:0 toBuffer:readback destinationOffset:0 size:64];
        [copy endEncoding];
        [t.buffer endCommandBuffer];
        run4(t.queue, t.buffer);
        for (int i = 0; i < 16; i++) NEED(dst[i] == fmaxf(0, src[i]), @"ReLU pass %d index %d, %g from %g", pass, i, dst[i], src[i]);
    }
    SAY(@"ReLU on 48 floats, input and output blits, reused command buffer, ML fences and barriers");
    return GT_PASS;
}

T(m4_networks) {
    Test4 t = start4();
    NSError *error = nil;
    id<MTL4MachineLearningPipelineState> models[2] = {model4(&t, @"combine"), model4(&t, @"curve")};
    id<MTLBuffer> buffers[5];
    id<MTLHeap> heaps[2];
    id<MTL4ArgumentTable> tables[2];
    NSMutableArray *resident = [NSMutableArray array];
    for (int i = 0; i < 2; ++i) {
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.size = MAX(models[i].intermediatesHeapSize, 65536);
        heaps[i] = [gDev newHeapWithDescriptor:hd];
        MTLTensorDescriptor *d = [MTLTensorDescriptor new];
        d.dimensions = [[MTLTensorExtents alloc] initWithRank:2+i values:(NSInteger[]){32, 3, 2}];
        d.strides = [[MTLTensorExtents alloc] initWithRank:2+i values:(NSInteger[]){1, 32, 96}];
        d.dataType = i ? MTLTensorDataTypeFloat16 : MTLTensorDataTypeFloat32;
        d.usage = MTLTensorUsageMachineLearning;
        MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 3-i;
        tables[i] = [gDev newArgumentTableWithDescriptor:ad error:&error];
        NEED(tables[i] && heaps[i], @"model resources %d %@", i, error);
        [resident addObjectsFromArray:@[heaps[i], models[i]]];
        NSArray<id<MTLBinding>> *bindings = models[i].reflection.bindings;
        NEED(bindings.count == 3-i, @"model %d bindings %lu", i, (unsigned long)bindings.count);
        for (int j = 0; j < 3-i; ++j) {
            id<MTLBuffer> buf = gt_buf(NULL, 384);
            buffers[3*i+j] = buf;
            id<MTLTensor> tensor = [buf newTensorWithDescriptor:d offset:0 error:&error];
            NEED(tensor && bindings[j].type == MTLBindingTypeTensor, @"model %d tensor %d %@", i, j, error);
            [tables[i] setResource:tensor.gpuResourceID atBufferIndex:bindings[j].index];
            [resident addObjectsFromArray:@[buf, tensor]];
        }
    }
    float *a = buffers[0].contents, *b = buffers[1].contents, *ab = buffers[2].contents;
    _Float16 *x = buffers[3].contents, *curve = buffers[4].contents;
    begin4(&t, resident);
    for (int round = 0; round < 3; ++round) {
        if (round) {
            [t.allocator reset];
            [t.buffer beginCommandBufferWithAllocator:t.allocator];
        }
        for (int j = 0; j < 96; ++j) {
            a[j] = ((j*5+round)%21-10) * .125f;
            b[j] = ((j*7+round)%19-9) * .25f;
            ab[j] = -99;
        }
        for (int j = 0; j < 192; ++j) {
            x[j] = ((j*3+round)%31-15)*.125f;
            curve[j] = -99;
        }
        for (int j = 0; j < 2; ++j) {
            int i = (round+j)%2;
            id<MTL4MachineLearningCommandEncoder> ml = [t.buffer machineLearningCommandEncoder];
            NEED(ml, @"model %d encoder", i);
            [ml setPipelineState:models[i]];
            [ml setArgumentTable:tables[i]];
            [ml dispatchNetworkWithIntermediatesHeap:heaps[i]];
            [ml endEncoding];
        }
        [t.buffer endCommandBuffer];
        run4(t.queue, t.buffer);
        for (int j = 0; j < 96; ++j) {
            float want = fmaxf(a[j]+b[j],0)*a[j];
            NEED(ab[j] == want, @"combine %d at %d got %g expected %g", round, j, ab[j], want);
        }
        for (int j = 0; j < 192; ++j) {
            float want = (float)x[j]*x[j]+x[j];
            NEED(curve[j] == want, @"curve %d at %d got %g expected %g", round, j, (double)curve[j], want);
        }
    }
    SAY(@"three rounds of two networks, 288 Float32 and 576 Float16 values");
    return GT_PASS;
}
