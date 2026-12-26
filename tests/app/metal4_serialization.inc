// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Private selectors, exercised on the embedded driver only. The bytes are not an Apple archive.
@protocol TestBVHArchive <MTL4ComputeCommandEncoder>
- (void)serializePrimitiveAccelerationStructure:(id)structure toBuffer:(MTL4BufferRange)out;
- (void)serializeInstanceAccelerationStructure:(id)structure referencedAccelerationStructures:(NSArray *)references toBuffer:(MTL4BufferRange)out;
- (void)deserializePrimitiveAccelerationStructure:(id)structure fromBuffer:(MTL4BufferRange)in;
- (void)deserializeInstanceAccelerationStructure:(id)structure referencedAccelerationStructures:(NSArray *)references fromBuffer:(MTL4BufferRange)in;
- (void)writeSerializedAccelerationStructureSize:(id)structure toBuffer:(MTL4BufferRange)out;
- (void)writeDeserializedAccelerationStructureSize:(MTL4BufferRange)in toBuffer:(MTL4BufferRange)out;
- (void)writeAccelerationStructureSerializationData:(id)structure toBuffer:(MTL4BufferRange)out;
- (void)writeAccelerationStructureTraversalDepth:(id)structure toBuffer:(MTL4BufferRange)out;
- (void)writeGenericBVHStructureSizesOfAccelerationStructure:(id)structure toBuffer:(MTL4BufferRange)out;
@end

static void archiveBarrier(id<MTL4ComputeCommandEncoder> e) {
    [e barrierAfterEncoderStages:MTLStageAccelerationStructure beforeEncoderStages:MTLStageAccelerationStructure
               visibilityOptions:MTL4VisibilityOptionDevice];
}

// Read children, independently of the GPU query's parent links. Header addresses in the archive are relative.
static void inspect4(const uint8_t *file, NSUInteger length, const uint8_t *results, BOOL scene) {
    const uint8_t *body = file + 32;
    const uint64_t start = ((const uint64_t *)body)[3], live = ((const uint64_t *)body)[6];
    NEED(start >= 128 && live <= length - 32 && start < live && (live - start) % 64 == 0, @"bad BVH extents");
    const uint32_t count = (uint32_t)((live - start) / 64);
    NSMutableData *levels = [NSMutableData dataWithLength:count * sizeof(uint32_t)];
    uint32_t *depth = levels.mutableBytes, inner = 0, leaves = 0, maxLevel = 1;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *node = body + start + 64 * i;
        NEED(!i || depth[i], @"no link to node %u", i);
        if (node[63] & 2) {
            ++leaves;
            maxLevel = MAX(maxLevel, depth[i]);
        } else {
            ++inner;
            uint32_t child = *(const uint32_t *)node, n = node[61];
            NEED(n <= 8 && child > i && child <= count && n <= count - child, @"invalid children of node %u", i);
            for (unsigned j = 0; j < n; ++j) depth[child + j] = depth[i] + 1;
        }
    }
    const uint64_t *sizes = (const uint64_t *)results;
    const uint32_t *stack = (const uint32_t *)(results + 64);
    const uint64_t expected[] = {92, inner * 48, leaves * (scene ? 64 : 48), scene ? 0 : leaves * 48,
                                 scene ? 0 : 16, scene ? leaves * 64 : 0, scene ? 0 : TRI * 8, 0};
    for (int i = 0; i < 8; ++i)
        NEED(sizes[i] == expected[i], @"query %d field %d got %llu expected %llu", scene, i, sizes[i], expected[i]);
    NEED(stack[0] == maxLevel * 7 + (scene ? 2 : 0) && stack[1] == UINT32_MAX, @"query %d stack %u levels %u", scene, stack[0], maxLevel);
}

static void store4(Test4 *t, id<MTLAccelerationStructure> bottom, id<MTLAccelerationStructure> top,
                   id<MTLAccelerationStructure> restored, id<MTLAccelerationStructure> scene, id<MTLAccelerationStructure> other,
                   NSMutableString *v) {
    id<MTLBuffer> sizes = gt_buf(NULL, 240);
    memset(sizes.contents, 0xff, sizes.length);
    [t->allocator reset];
    [t->resources addAllocation:sizes];
    [t->resources commit];
    [t->buffer beginCommandBufferWithAllocator:t->allocator];
    id<TestBVHArchive> e = (id)[t->buffer computeCommandEncoder];
    [e writeSerializedAccelerationStructureSize:bottom toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 8, 4)];
    [e writeSerializedAccelerationStructureSize:top toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 16, 4)];
    [e writeAccelerationStructureSerializationData:bottom toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 40, 24)];
    [e endEncoding];
    [t->buffer endCommandBuffer];
    run4(t->queue, t->buffer);

    const uint32_t *n = sizes.contents;
    NEED(n[2] > bottom.size && n[4] > top.size && n[2] < (1 << 20) && n[4] < (1 << 20),
         @"unexpected archive sizes %u %u", n[2], n[4]);
    const NSUInteger bytes = n[2] + n[4];
    id<MTLBuffer> file = gt_buf(NULL, 2 * bytes + 32);
    memset(file.contents, 0xcd, file.length);
    [t->resources addAllocation:file];
    [t->resources addAllocation:restored];
    [t->resources addAllocation:scene];
    [t->resources commit];
    [t->allocator reset];
    [t->buffer beginCommandBufferWithAllocator:t->allocator];
    e = (id)[t->buffer computeCommandEncoder];
    const uint64_t start = file.gpuAddress + 16;
    MTL4BufferRange mesh = MTL4BufferRangeMake(start, n[2]), tree = MTL4BufferRangeMake(start + n[2], n[4]);
    [e serializePrimitiveAccelerationStructure:bottom toBuffer:mesh];
    [e serializeInstanceAccelerationStructure:top referencedAccelerationStructures:@[other, bottom] toBuffer:tree];
    archiveBarrier(e);
    [e writeDeserializedAccelerationStructureSize:mesh toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 24, 4)];
    [e writeDeserializedAccelerationStructureSize:tree toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 32, 4)];
    [e deserializePrimitiveAccelerationStructure:restored fromBuffer:mesh];
    archiveBarrier(e);
    [e deserializeInstanceAccelerationStructure:scene referencedAccelerationStructures:@[bottom, restored] fromBuffer:tree];
    archiveBarrier(e);
    [e writeGenericBVHStructureSizesOfAccelerationStructure:restored toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 80, 64)];
    [e writeAccelerationStructureTraversalDepth:restored toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 144, 4)];
    [e writeGenericBVHStructureSizesOfAccelerationStructure:scene toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 160, 64)];
    [e writeAccelerationStructureTraversalDepth:scene toBuffer:MTL4BufferRangeMake(sizes.gpuAddress + 224, 4)];
    mesh.bufferAddress += bytes;
    tree.bufferAddress += bytes;
    [e serializePrimitiveAccelerationStructure:restored toBuffer:mesh];
    [e serializeInstanceAccelerationStructure:scene referencedAccelerationStructures:@[bottom, restored] toBuffer:tree];
    [e endEncoding];
    [t->buffer endCommandBuffer];
    run4(t->queue, t->buffer);
    for (int i = 1; i <= 9; i += 2) NEED(n[i] == UINT32_MAX, @"size guard %d", i);
    const uint8_t *p = (const uint8_t *)file.contents + 16;
    NEED(n[0] == UINT32_MAX && n[16] == UINT32_MAX && n[6] == restored.size && n[8] == scene.size &&
         !memcmp(n + 10, p, 24), @"restore size or serialization prefix %u %u", n[6], n[8]);
    for (int i = 0; i < 16; ++i) NEED(p[i - 16] == 0xcd && p[2 * bytes + i] == 0xcd, @"archive guard %d", i);
    for (NSUInteger i = 0; i < bytes; ++i)
        NEED(p[i] == p[i + bytes], @"archive changed at %lu (%d, %d)", (unsigned long)i, p[i], p[i + bytes]);
    inspect4(p, n[2], (const uint8_t *)sizes.contents + 80, NO);
    inspect4(p + n[2], n[4], (const uint8_t *)sizes.contents + 160, YES);
    const uint64_t *first = (const uint64_t *)(p + n[2] + 32 + 128);
    NEED(first[0] == 2 && first[16] == 2, @"instance references were not stored by slot");
    SAY(@"%u + %u archive bytes, stable across relocation, ", n[2], n[4]);
}
