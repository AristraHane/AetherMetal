// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// A real ML Program packaged by shaders/metal4_model.py. A GPU copy on either side of
// the network checks that it runs at the right place on the command buffer timeline.
T(m4_ml) {
    NSString *path = [gRes stringByAppendingPathComponent:@"relu.mtlpackage"];
    if (![NSFileManager.defaultManager fileExistsAtPath:path]) gt_skip(@"the Metal ML package builder was unavailable");
    Test4 t = start4();
    NSError *error = nil;
    id<MTLLibrary> library = [gDev newLibraryWithURL:[NSURL fileURLWithPath:path isDirectory:YES] error:&error];
    NEED(library && [library.functionNames containsObject:@"main"], @"missing ReLU entry point %@", error);
    MTL4LibraryFunctionDescriptor *function = [MTL4LibraryFunctionDescriptor new];
    function.library = library;
    function.name = @"main";
    MTL4MachineLearningPipelineDescriptor *pd = [MTL4MachineLearningPipelineDescriptor new];
    pd.machineLearningFunctionDescriptor = function;
    pd.options = [MTL4PipelineOptions new];
    pd.options.shaderReflection = MTL4ShaderReflectionBindingInfo;
    id<MTL4MachineLearningPipelineState> pipeline = [t.compiler newMachineLearningPipelineStateWithDescriptor:pd error:&error];
    NEED(pipeline, @"ReLU pipeline %@", error);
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
