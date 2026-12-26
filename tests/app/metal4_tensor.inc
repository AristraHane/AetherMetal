// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Included from new.m after metal4.inc.
static MTLTensorExtents *tensorXY(NSInteger x, NSInteger y) {
    return [[MTLTensorExtents alloc] initWithRank:2 values:(NSInteger[]){x, y}];
}

// The slice origins and widths count elements, but need to begin and end on byte boundaries.
// Copy twelve packs through differently shaped slices, leaving both buffers' padding intact.
static void packedTensorCopy(Test4 *t, MTLTensorDataType type, int group) {
    NSError *error = nil;
    MTLTensorDescriptor *d = [MTLTensorDescriptor new];
    d.usage = MTLTensorUsageCompute;
    d.dataType = type;
    d.dimensions = tensorXY(64, 5);
    d.strides = tensorXY(1, 128 * group);
    id<MTLBuffer> src = gt_buf(NULL, 768), dst = gt_buf(NULL, 768);
    memset(src.contents, 0x55, src.length);
    memset(dst.contents, 0xa5, dst.length);
    id<MTLTensor> a = [src newTensorWithDescriptor:d offset:128 error:&error];
    NEED(a, @"packed source type %lu %@", (unsigned long)type, error);
    id<MTLTensor> b = [dst newTensorWithDescriptor:d offset:128 error:&error];
    NEED(b, @"packed destination type %lu %@", (unsigned long)type, error);
    // macOS 27.2.1's GPU copy uses the innermost origin as a byte offset.
    // Exercise nonzero element offsets on the test driver and in forced runs.
    const int left = gTry || gForce ? 1 : 0, right = 3 * left;
    MTLTensorExtents *from = tensorXY(left * group, 1), *size = tensorXY(3 * group, 4);
    MTLTensorExtents *to = tensorXY(right * group, 2), *extent = tensorXY(4 * group, 3);
    uint8_t input[32], expected[768], output[40], want[40];
    memset(input, 0x77, sizeof input);
    memset(expected, 0x55, sizeof expected);
    for (int i = 0; i < 12; ++i)
        input[i/3*8 + i%3*2] = expected[256 + left + i/3*128 + i%3] = 0x23 + 11*i;
    [a replaceSliceOrigin:from sliceDimensions:size withBytes:input strides:tensorXY(2, 8 * group)];
    NEED(!memcmp(src.contents, expected, sizeof expected), @"packed host write, %d per byte", group);

    [t->allocator reset];
    begin4(t, @[a, b, src, dst]);
    id<MTL4ComputeCommandEncoder> e = [t->buffer computeCommandEncoder];
    [e copyFromTensor:a sourceOrigin:from sourceDimensions:size toTensor:b destinationOrigin:to destinationDimensions:extent];
    [e endEncoding];
    [t->buffer endCommandBuffer];
    run4(t->queue, t->buffer);
    memset(expected, 0xa5, sizeof expected);
    memset(want, 0x88, sizeof want);
    memset(output, 0x88, sizeof output);
    const int pitch = 9 * group + group / 2;
    for (int i = 0; i < 12; ++i) {
        expected[384 + right + i/4*128 + i%4] = 0x23 + 11*i;
        if (i % 4) want[(i/4 * pitch)/group + (i%4 - 1)*2] = 0x23 + 11*i;
    }
    NEED(!memcmp(dst.contents, expected, sizeof expected), @"packed GPU reshape, %d per byte", group);
    [b getBytes:output strides:tensorXY(2, pitch) fromSliceOrigin:tensorXY((right + 1) * group, 2) sliceDimensions:tensorXY(3 * group, 3)];
    NEED(!memcmp(output, want, sizeof output), @"packed host read, %d per byte", group);
}

T(m4_tensor) {
    Test4 t = start4();
    NSError *error = nil;
    MTLTensorDescriptor *d = [MTLTensorDescriptor new];
    d.usage = MTLTensorUsageCompute;
    d.dataType = MTLTensorDataTypeUInt32;
    d.dimensions = tensorXY(6, 4);
    d.strides = tensorXY(1, 8);
    MTLSizeAndAlign need = [gDev tensorSizeAndAlignWithDescriptor:d];
    NEED(need.size >= 30 * 4 && need.align, @"invalid tensor size or alignment");
    id<MTLBuffer> src = gt_buf(NULL, need.size + 256), dst = gt_buf(NULL, 512);
    memset(src.contents, 0x55, src.length);
    memset(dst.contents, 0xa5, dst.length);
    id<MTLTensor> a = [src newTensorWithDescriptor:d offset:256 error:&error];
    NEED(a && a.buffer == src && a.bufferOffset == 256 && [a.strides extentAtDimensionIndex:1] == 8, @"tensor view %@", error);
    uint32_t input[18] = {0};
    for (int i = 0; i < 12; i++) input[i / 4 * 6 + i % 4] = 1043 + i;
    MTLTensorExtents *origin = tensorXY(1, 1), *fourByThree = tensorXY(4, 3), *zero = tensorXY(0, 0);
    [a replaceSliceOrigin:origin sliceDimensions:fourByThree withBytes:input strides:tensorXY(1, 6)];
    uint32_t *words = src.contents;
    for (int i = 0; i < 30; i++) {
        int x = i % 8, y = i / 8;
        uint32_t want = y && x >= 1 && x < 5 ? 1043 + (y - 1) * 4 + x - 1 : 0x55555555;
        NEED(words[64 + i] == want, @"tensor CPU write at %d", i);
    }
    d.dimensions = tensorXY(5, 4);
    d.strides = tensorXY(1, 7);
    id<MTLTensor> b = [dst newTensorWithDescriptor:d offset:128 error:&error];
    NEED(b, @"destination tensor %@", error);
    d.storageMode = MTLStorageModePrivate;
    d.dimensions = tensorXY(3, 4);
    d.strides = nil;
    id<MTLTensor> middle = [gDev newTensorWithDescriptor:d error:&error];
    NEED(middle && !middle.buffer && !middle.strides && middle.gpuResourceID._impl, @"private tensor %@", error);
    begin4(&t, @[a, b, middle, src, dst]);
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e copyFromTensor:a sourceOrigin:origin sourceDimensions:fourByThree
             toTensor:middle destinationOrigin:zero destinationDimensions:middle.dimensions];
    [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    [e copyFromTensor:middle sourceOrigin:zero sourceDimensions:middle.dimensions
             toTensor:b destinationOrigin:origin destinationDimensions:fourByThree];
    NEED(e.stages & MTLStageBlit, @"missing tensor blit stage");
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    uint32_t output[18] = {0};
    [b getBytes:output strides:tensorXY(1, 6) fromSliceOrigin:origin sliceDimensions:fourByThree];
    NEED(!memcmp(output, input, sizeof input), @"tensor reshape through private storage");
    words = dst.contents;
    for (int i = 0; i < 128; i++) {
        int x = (i - 32) % 7, y = (i - 32) / 7;
        uint32_t want = y >= 1 && y <= 3 && x >= 1 && x <= 4 ? 1043 + (y - 1) * 4 + x - 1 : 0xa5a5a5a5;
        NEED(words[i] == want, @"tensor destination or padding at %d", i);
    }
    SAY(@"padded tensor views, private reshape and CPU readback");
    if (@available(iOS 27, macOS 27, *)) {
        MTLTensorAuxiliaryPlaneDescriptor *scale = [MTLTensorAuxiliaryPlaneDescriptor new];
        scale.blockFactors = tensorXY(32, 1);
        d = [MTLTensorDescriptor new];
        d.dataType = MTLTensorDataTypeUInt4;
        d.dimensions = tensorXY(128, 2);
        d.usage = MTLTensorUsageCompute;
        d.auxiliaryPlanes = [MTLTensorAuxiliaryPlaneDescriptorMap new];
        [d.auxiliaryPlanes setDescriptor:scale forPlane:MTLTensorPlaneTypeScales];
        id<MTLTensor> packed = [gDev newTensorWithDescriptor:d error:&error];
        NEED(packed && packed.auxiliaryPlanes.count == 1, @"packed tensor %@", error);
        MTLTensorBufferAttachments *attachments = [MTLTensorBufferAttachments new];
        id<MTLBuffer> data = gt_buf(NULL, 512), scales = gt_buf(NULL, 512);
        memset(data.contents, 0, data.length);
        memset(scales.contents, 0, scales.length);
        [attachments setBuffer:data offset:128 forPlane:MTLTensorPlaneTypeData];
        [attachments setBuffer:scales offset:128 forPlane:MTLTensorPlaneTypeScales];
        d.strides = tensorXY(1, 256);
        id<MTLTensor> planes = [gDev newTensorWithDescriptor:d attachments:attachments error:&error];
        NEED(planes && planes.auxiliaryPlanes.firstObject.buffer == scales, @"tensor attachments %@", error);
        uint8_t factors[8] = {11, 12, 13, 14, 21, 22, 23, 24}, bytes[128], readback[8] = {0};
        for (int i = 0; i < 128; i++) bytes[i] = (uint8_t)(i + 1);
        [packed replaceSliceOrigin:zero sliceDimensions:packed.dimensions withBytes:bytes strides:tensorXY(1, 128)];
        [packed replaceSliceOrigin:zero sliceDimensions:tensorXY(4, 2) plane:MTLTensorPlaneTypeScales
                         withBytes:factors strides:tensorXY(1, 4)];
        [t.allocator reset];
        begin4(&t, @[packed, planes, data, scales]);
        e = [t.buffer computeCommandEncoder];
        [e copyFromTensor:packed sourceOrigin:zero sourceDimensions:packed.dimensions sourcePlane:MTLTensorPlaneTypeData
                 toTensor:planes destinationOrigin:zero destinationDimensions:planes.dimensions destinationPlane:MTLTensorPlaneTypeData];
        [e copyFromTensor:packed sourceOrigin:zero sourceDimensions:tensorXY(4, 2) sourcePlane:MTLTensorPlaneTypeScales
                 toTensor:planes destinationOrigin:zero destinationDimensions:tensorXY(4, 2) destinationPlane:MTLTensorPlaneTypeScales];
        [e endEncoding];
        [t.buffer endCommandBuffer];
        run4(t.queue, t.buffer);
        [planes getBytes:readback strides:tensorXY(1, 4) fromSliceOrigin:zero sliceDimensions:tensorXY(4, 2) plane:MTLTensorPlaneTypeScales];
        NEED(!memcmp(readback, factors, sizeof factors) && !memcmp(scales.contents + 128, factors, 4), @"tensor scale data");
        NEED(!memcmp(data.contents + 128, bytes, 64) && !memcmp(data.contents + 256, bytes + 64, 64), @"tensor packed data");
        packedTensorCopy(&t, MTLTensorDataTypeInt4, 2);
        packedTensorCopy(&t, MTLTensorDataTypeUInt2, 4);
        SAY(@", UInt4 data and UE8M0 scales, strided Int4 and UInt2 reshapes");
    }
    return GT_PASS;
}
