// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Included from new.m after metal4.inc. One pair of buffer pages and one RGBA tile, in that order.
static void sparseTransfer4(id<MTL4ComputeCommandEncoder> e, BOOL upload,
                            id<MTLBuffer> buffer, NSUInteger first, id<MTLTexture> texture, MTLOrigin origin, MTLSize tile,
                            id<MTLBuffer> staging, NSUInteger offset) {
    NSUInteger row = tile.width * 4, page = row * tile.height;
    if (upload) {
        [e copyFromBuffer:staging sourceOffset:offset toBuffer:buffer destinationOffset:first * page size:2 * page];
        [e copyFromBuffer:staging sourceOffset:offset + 2 * page sourceBytesPerRow:row sourceBytesPerImage:page sourceSize:tile
                toTexture:texture destinationSlice:0 destinationLevel:0 destinationOrigin:origin];
    } else {
        [e copyFromBuffer:buffer sourceOffset:first * page toBuffer:staging destinationOffset:offset size:2 * page];
        [e copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:origin sourceSize:tile
                  toBuffer:staging destinationOffset:offset + 2 * page destinationBytesPerRow:row destinationBytesPerImage:page];
    }
}

T(m4_sparse) {
    if (!gTry) {
        if (@available(iOS 26.4, macOS 26.4, *)) {
            if (!gDev.supportsPlacementSparse) gt_skip(@"placement sparse resources are not supported");
        } else gt_skip(@"cannot query placement sparse support");
    }
    Test4 t = start4();
    MTLSparsePageSize size = MTLSparsePageSize16;
    NSUInteger page = [gDev sparseTileSizeInBytesForSparsePageSize:size];
    MTLSize tile = [gDev sparseTileSizeWithTextureType:MTLTextureType2D pixelFormat:RGBA8 sampleCount:1 sparsePageSize:size];
    NEED(page == 16384 && tile.width * tile.height * 4 == page && tile.depth == 1, @"unexpected 16 KiB tile size");
    MTLResourceOptions options = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.resourceOptions = options;
    hd.maxCompatiblePlacementSparsePageSize = size;
    hd.size = 8 * page;
    id<MTLHeap> heap = [gDev newHeapWithDescriptor:hd];
    NEED(heap, @"no placement sparse heap");

    id<MTLBuffer> a = [gDev newBufferWithLength:4 * page options:options placementSparsePageSize:size];
    id<MTLBuffer> b = [gDev newBufferWithLength:4 * page options:options placementSparsePageSize:size];
    NEED(a.sparseBufferTier >= MTLBufferSparseTier1 && b.sparseBufferTier >= MTLBufferSparseTier1, @"no sparse buffers");
    // Check the physical page numbers using an ordinary placement resource, independently of both sparse virtual addresses.
    id<MTLBuffer> plain = [heap newBufferWithLength:2 * page options:options offset:2 * page];
    NEED(plain, @"no ordinary placement buffer");
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGBA8
                                                                               width:4 * tile.width height:4 * tile.height mipmapped:NO];
    td.resourceOptions = options;
    td.usage = MTLTextureUsageShaderRead;
    // Both textures must be able to interpret the same bytes without per-texture compression metadata.
    td.allowGPUOptimizedContents = NO;
    td.placementSparsePageSize = size;
    id<MTLTexture> x = [gDev newTextureWithDescriptor:td], y = [gDev newTextureWithDescriptor:td];
    NEED(x.isSparse && y.isSparse && x.sparseTextureTier >= MTLTextureSparseTier1 && y.sparseTextureTier >= MTLTextureSparseTier1,
         @"no sparse textures");

    id<MTLBuffer> upload = gt_buf(NULL, 9 * page), readback = gt_buf(NULL, 9 * page);
    uint8_t *pattern = upload.contents, *bytes = readback.contents;
    // Two distinct sets of three pages. Leave the final three zeroed for the unmap comparison.
    for (NSUInteger i = 0; i < 6 * page; i++) pattern[i] = 1 + (i * 17 + i / page * 31) % 251;
    // Move by one tile along both axes. In-page addressing must be independent of the virtual tile coordinates.
    MTLOrigin origin = MTLOriginMake(tile.width, 0, 0), destination = MTLOriginMake(0, tile.height, 0);
    MTL4UpdateSparseBufferMappingOperation buffer = { .mode = MTLSparseTextureMappingModeMap,
                                                     .bufferRange = NSMakeRange(1, 2), .heapOffset = 2 };
    MTL4UpdateSparseTextureMappingOperation texture = { .mode = MTLSparseTextureMappingModeMap,
                                                       .textureRegion = MTLRegionMake2D(1, 0, 1, 1), .heapOffset = 5 };
    MTL4CopySparseBufferMappingOperation copyBuffer = { .sourceRange = buffer.bufferRange, .destinationOffset = 2 };
    MTL4CopySparseTextureMappingOperation copyTexture = { .sourceRegion = texture.textureRegion, .destinationOrigin = MTLOriginMake(0, 1, 0) };
    begin4(&t, @[heap, a, b, x, y, upload, readback]);
    for (int step = 0; step < 3; step++) {
        if (step) {
            [t.allocator reset];
            [t.buffer beginCommandBufferWithAllocator:t.allocator];
        }
        memset(bytes, 0xa5, readback.length);
        if (step == 1) {
            [t.queue copyBufferMappingsFromBuffer:a toBuffer:b operations:&copyBuffer count:1];
            [t.queue copyTextureMappingsFromTexture:x toTexture:y operations:&copyTexture count:1];
        } else if (step == 2) {
            // Move the view of heap page 3 to page 0 in a single batch. Pages 1 and 2 must now read as zero.
            MTL4UpdateSparseBufferMappingOperation changes[] = {
                { .mode = MTLSparseTextureMappingModeUnmap, .bufferRange = buffer.bufferRange },
                { .mode = MTLSparseTextureMappingModeMap, .bufferRange = NSMakeRange(0, 1), .heapOffset = 3 }
            };
            [t.queue updateBufferMappings:a heap:heap operations:changes count:2];
            texture.mode = MTLSparseTextureMappingModeUnmap;
            [t.queue updateTextureMappings:x heap:nil operations:&texture count:1];
        } else {
            [t.queue updateBufferMappings:a heap:heap operations:&buffer count:1];
            [t.queue updateTextureMappings:x heap:heap operations:&texture count:1];
        }
        id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
        [e barrierAfterQueueStages:MTLStageResourceState | MTLStageBlit beforeStages:MTLStageBlit
                 visibilityOptions:MTL4VisibilityOptionResourceAlias];
        if (!step) {
            sparseTransfer4(e, YES, a, 1, x, origin, tile, upload, 0);
        } else {
            sparseTransfer4(e, NO, b, 2, y, destination, tile, readback, 0);
            if (step == 1) {
                [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionResourceAlias];
                sparseTransfer4(e, YES, b, 2, y, destination, tile, upload, 3 * page);
            }
            [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionResourceAlias];
            sparseTransfer4(e, NO, a, 1, x, origin, tile, readback, 3 * page);
            if (step == 2) [e copyFromBuffer:a sourceOffset:0 toBuffer:readback destinationOffset:8 * page size:page];
            [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionResourceAlias];
            [e copyFromBuffer:plain sourceOffset:0 toBuffer:readback destinationOffset:6 * page size:2 * page];
        }
        [e barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageResourceState visibilityOptions:MTL4VisibilityOptionResourceAlias];
        [e endEncoding];
        [t.buffer endCommandBuffer];
        run4(t.queue, t.buffer);
        if (!step) continue;
        const uint8_t *alias = pattern + (step - 1) * 3 * page;
        const uint8_t *source = pattern + step * 3 * page;
        NEED(!memcmp(bytes, alias, 2 * page), @"step %d: destination buffer mapping", step);
        NEED(!memcmp(bytes + 2 * page, alias + 2 * page, page), @"step %d: destination texture mapping", step);
        NEED(!memcmp(bytes + 3 * page, source, 2 * page), @"step %d: source buffer mapping", step);
        NEED(!memcmp(bytes + 5 * page, source + 2 * page, page), @"step %d: source texture mapping", step);
        NEED(!memcmp(bytes + 6 * page, pattern + 3 * page, 2 * page), @"step %d: heap offset in tiles", step);
        if (step == 2) NEED(!memcmp(bytes + 8 * page, pattern + 4 * page, page), @"new buffer mapping after unmap");
    }
    SAY(@"16 KiB pages, placement offsets, buffer and texture aliases, zero after unmap");
    return GT_PASS;
}
