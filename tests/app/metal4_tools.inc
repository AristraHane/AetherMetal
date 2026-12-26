// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

#if TARGET_OS_IOS
@protocol TestMapping
@property(readonly) uint64_t mappedAddress, mappedSize, binaryUniqueId;
@property(readonly) NSString *type;
@end
@protocol TestProgramTable
@property(readonly) NSArray<NSArray<id<TestMapping>> *> *binaryMappingsPerInvocation;
@end
@protocol TestSampled
- (uint32_t)commandBatchIdOffset;
- (BOOL)commandBatchIdRangeMin:(uint32_t *)first max:(uint32_t *)last;
- (id<TestProgramTable>)endEncodingAndRetrieveProgramAddressTable;
@end
@protocol TestSampledCompute <MTL4ComputeCommandEncoder, TestSampled>
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index;
@end
@protocol TestSampledRender <MTL4RenderCommandEncoder, TestSampled>
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index stages:(MTLRenderStages)stages;
@end
@protocol TestCapture
- (id<TestSampledCompute>)sampledComputeCommandEncoder:(void *)records capacity:(NSUInteger)capacity;
- (id<TestSampledRender>)sampledRenderCommandEncoderWithDescriptor:(id)pass programInfoBuffer:(void *)records capacity:(NSUInteger)capacity;
@end

static void mappings4(id<TestSampled> e, int start, NSArray<NSString *> *names) {
    uint32_t first = 0, last = 0;
    NEED([e commandBatchIdRangeMin:&first max:&last] && first == start && last == start + 1 &&
         e.commandBatchIdOffset == start, @"batch range %u-%u expected %d", first, last, start);
    id<TestProgramTable> table = [e endEncodingAndRetrieveProgramAddressTable];
    NSArray<NSArray<id<TestMapping>> *> *items = table.binaryMappingsPerInvocation;
    NEED(items.count == 2, @"%lu mappings", (unsigned long)items.count);
    for (int i = 0; i < 2; ++i) {
        NEED(items[i].count == names.count, @"%lu programs for batch %d", (unsigned long)items[i].count, i);
        for (NSUInteger j = 0; j < names.count; ++j) {
            id<TestMapping> m = items[i][j];
            NEED(m.mappedAddress && m.mappedSize && m.binaryUniqueId && [m.type isEqualToString:names[j]] &&
                 m.mappedAddress == items[0][j].mappedAddress, @"invalid %@ program range", names[j]);
        }
    }
}

T(m4_tools) {
    if (!gTry) gt_skip(@"requires embedded program capture");
    Test4 t = start4();
    MTL4ComputePipelineDescriptor *kd = [MTL4ComputePipelineDescriptor new];
    kd.computeFunctionDescriptor = fn4(@"basic", @"square");
    NSError *error = nil;
    id<MTLComputePipelineState> cp = [t.compiler newComputePipelineStateWithDescriptor:kd compilerTaskOptions:nil error:&error];
    NEED(cp, @"square pipeline %@", error);
    MTL4RenderPipelineDescriptor *rd = [MTL4RenderPipelineDescriptor new];
    rd.vertexFunctionDescriptor = fn4(@"basic", @"vs_rect");
    rd.fragmentFunctionDescriptor = fn4(@"basic", @"fs_color");
    rd.colorAttachments[0].pixelFormat = RGBA8;
    id<MTLRenderPipelineState> rp = render4(&t, rd);
    GRect left = box(-1, 1, 0, -1, 1, 0, 0, 1), right = box(0, 1, 1, -1, 0, 1, 0, 1);
    id<MTLBuffer> a = gt_buf(&left, sizeof left), b = gt_buf(&right, sizeof right);
    id<MTLBuffer> output = gt_buf(NULL, 3 * 256);
    id<MTLTexture> color = priv(RGBA8, 32);
    begin4(&t, @[a, b, output, color]);
    id<TestCapture> cb = (id)t.buffer;
    id<TestSampledCompute> e = [cb sampledComputeCommandEncoder:NULL capacity:0];
    NEED(e, @"no sampled compute encoder");
    [e setComputePipelineState:cp];
    [e setArgumentTable:t.table];
    [t.table setAddress:output.gpuAddress atIndex:0];
    [e setToolsDispatchBufferSPI:output.gpuAddress + 256 atIndex:0];
    [t.table setAddress:output.gpuAddress + 512 atIndex:0];
    [e dispatchThreads:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
    [e setToolsDispatchBufferSPI:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
    mappings4(e, 0, @[@"compute"]);
    id<TestSampledRender> r = [cb sampledRenderCommandEncoderWithDescriptor:pass4(color) programInfoBuffer:NULL capacity:0];
    NEED(r, @"no sampled render encoder");
    [r setRenderPipelineState:rp];
    [r setArgumentTable:t.table atStages:MTLRenderStageVertex];
    [t.table setAddress:a.gpuAddress atIndex:0];
    [r setToolsDispatchBufferSPI:b.gpuAddress atIndex:0 stages:MTLRenderStageVertex];
    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [r setToolsDispatchBufferSPI:0 atIndex:0 stages:MTLRenderStageVertex];
    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    mappings4(r, 2, @[@"vertex", @"fragment"]);
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    const uint32_t *p = output.contents;
    for (int i = 0; i < 64; i++)
        NEED(!p[i] && p[i+64] == i*i+7 && p[i+128] == i*i+7, @"capture argument %d", i);
    NSData *image = gt_read(color, 4);
    gt_px(image, 32, 8, 16, (float[]){1,0,0,1}, 1, @"application");
    gt_px(image, 32, 24, 16, (float[]){0,1,0,1}, 1, @"tools");
    SAY(@"four batches, compute/vertex/fragment ranges, tools overrides and restoration");
    return GT_PASS;
}
#endif
