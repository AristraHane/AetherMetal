// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

T(m4_msltensor) {
    Test4 t = start4();
    NSError *error = nil;
    MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fn4(@"msltensor", @"tensor_rw");
    pd.options = [MTL4PipelineOptions new];
    pd.options.shaderReflection = MTL4ShaderReflectionBindingInfo | MTL4ShaderReflectionBufferTypeInfo;
    id<MTLComputePipelineState> pipeline = [t.compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&error];
    NEED(pipeline, @"tensor kernel: %@", error);

    unsigned bindings = 0;
    for (id<MTLBinding> arg in pipeline.reflection.bindings) {
        if (!arg.argument || !arg.used) continue;
        if (arg.type == MTLBindingTypeBuffer && arg.index == 2) {
            bindings |= 4;
            continue;
        }
        NEED(arg.type == MTLBindingTypeTensor && arg.index < 2, @"unexpected binding %@ type %ld", arg.name, (long)arg.type);
        id<MTLTensorBinding> tensor = (id)arg;
        const BOOL source = arg.index == 0;
        NEED([arg.name isEqualToString:source ? @"a" : @"b"] &&
             arg.access == (source ? MTLBindingAccessReadOnly : MTLBindingAccessReadWrite) &&
             tensor.tensorDataType == MTLTensorDataTypeFloat32 &&
             tensor.indexType == (source ? MTLDataTypeInt : MTLDataTypeUShort),
             @"tensor %@ at %lu: access %ld, data %ld, index %ld", arg.name, (unsigned long)arg.index,
             (long)arg.access, (long)tensor.tensorDataType, (long)tensor.indexType);
        MTLTensorExtents *dimensions = tensor.dimensions;
        NEED(dimensions.rank == 2 && [dimensions extentAtDimensionIndex:0] == -1 && [dimensions extentAtDimensionIndex:1] == -1,
             @"missing dynamic shape for %@", arg.name);
        if (@available(iOS 27, macOS 27, *)) NEED(tensor.auxiliaryPlanes.count == 0, @"unexpected auxiliary planes");
        bindings |= 1u << arg.index;
    }
    NEED(bindings == 7, @"incomplete tensor reflection, mask %u", bindings);

    enum { width = 7, height = 5, pitchA = 10, pitchB = 12, offsetA = 32, offsetB = 64, words = 128 };
    id<MTLBuffer> input = gt_buf(NULL, words * sizeof(float)), output = gt_buf(NULL, words * sizeof(float));
    id<MTLBuffer> shape = gt_buf(NULL, 4 * sizeof(uint32_t));
    MTLTensorDescriptor *d = [MTLTensorDescriptor new];
    d.usage = MTLTensorUsageCompute;
    d.dataType = MTLTensorDataTypeFloat32;
    d.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){width, height}];
    d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){1, pitchA}];
    id<MTLTensor> a = [input newTensorWithDescriptor:d offset:offsetA * sizeof(float) error:&error];
    NEED(a, @"input view: %@", error);
    d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){1, pitchB}];
    id<MTLTensor> b = [output newTensorWithDescriptor:d offset:offsetB * sizeof(float) error:&error];
    NEED(b, @"output view: %@", error);

    float *src = input.contents, *dst = output.contents;
    for (int i = 0; i < words; ++i) src[i] = dst[i] = -103;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) src[offsetA + y * pitchA + x] = y * 32 + x + .25f;
    begin4(&t, @[a, b, input, output, shape]);
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    [t.table setResource:a.gpuResourceID atBufferIndex:0];
    [t.table setResource:b.gpuResourceID atBufferIndex:1];
    [t.table setAddress:shape.gpuAddress atIndex:2];
    [e setArgumentTable:t.table];
    [e dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);

    const uint32_t *got = shape.contents;
    NEED(got[0] == width && got[1] == height && got[2] == pitchA && got[3] == pitchB,
         @"tensor extents %u x %u strides %u/%u", got[0], got[1], got[2], got[3]);
    for (int i = 0; i < words; ++i) {
        int x = (i - offsetB) % pitchB, y = (i - offsetB) / pitchB;
        float expected = i >= offsetB && x < width && y < height ? (y * 32 + x + .25f) * 3 + 2 : -103;
        NEED(dst[i] == expected, @"tensor output or padding at %d: %g, expected %g", i, dst[i], expected);
    }
    SAY(@"MSL tensor 7x5, two reflected tensors, dynamic extents, strides 10/12, 35 writes and untouched padding");
    return GT_PASS;
}

T(m4_inline_tensor) {
    Test4 t = start4();
    NSError *error = nil;
    MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fn4(@"msltensor", @"tensor_inline_device");
    id<MTLComputePipelineState> device = [t.compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&error];
    NEED(device, @"inline device kernel %@", error);
    pd.computeFunctionDescriptor = fn4(@"msltensor", @"tensor_inline_local");
    id<MTLComputePipelineState> local = [t.compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&error];
    NEED(local, @"inline local kernel %@", error);

    float in[64], initial[64];
    for (int i = 0; i < 64; ++i) {
        in[i] = i + 0.25f;
        initial[i] = -987.f;
    }
    id<MTLBuffer> input = gt_buf(in, sizeof in), output = gt_buf(initial, sizeof initial);
    id<MTLBuffer> shape = gt_buf(NULL, 8 * sizeof(int)), gathered = gt_buf(NULL, 16 * sizeof(int));
    MTLTensorDescriptor *d = [MTLTensorDescriptor new];
    d.usage = MTLTensorUsageCompute;
    d.dataType = MTLTensorDataTypeFloat32;
    d.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){7, 5}];
    d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){1, 10}];
    id<MTLTensor> source = [input newTensorWithDescriptor:d offset:0 error:&error];
    NEED(source, @"inline source %@", error);
    begin4(&t, @[source, input, output, shape, gathered]);
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e setComputePipelineState:device];
    [t.table setResource:source.gpuResourceID atBufferIndex:0];
    [t.table setAddress:output.gpuAddress atIndex:1];
    [t.table setAddress:shape.gpuAddress atIndex:2];
    [e setArgumentTable:t.table];
    [e dispatchThreads:MTLSizeMake(4, 3, 1) threadsPerThreadgroup:MTLSizeMake(4, 3, 1)];
    [e setComputePipelineState:local];
    [t.table setAddress:gathered.gpuAddress atIndex:0];
    [e setArgumentTable:t.table];
    [e dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);

    const int want[] = {4, 3, 1, 10, 1, 11, 0, 0};
    const int *dims = shape.contents, *cross = gathered.contents;
    for (int i = 0; i < 8; ++i)
        NEED(dims[i] == want[i], @"inline shape %d got %d expected %d", i, dims[i], want[i]);
    for (int y = 0; y < 3; ++y) for (int x = 0; x < 4; ++x)
        initial[(y+1)*11+x+1] = in[(y+2)*10+x+2] * 2.f + x;
    const float *got = output.contents;
    for (int i = 0; i < 64; ++i)
        NEED(got[i] == initial[i], @"inline data %d got %g expected %g", i, got[i], initial[i]);
    for (int i = 0; i < 16; ++i) {
        const int other = 15 - i, expected = other*32 + (other+1)%5 + i*32 + (i+2)%5;
        NEED(cross[i] == expected, @"inline local %d got %d expected %d", i, cross[i], expected);
    }
    SAY(@"device, threadgroup, thread, shifted handle, nested slices and padding");
    return GT_PASS;
}
