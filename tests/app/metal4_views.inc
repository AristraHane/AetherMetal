// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Included from new.m after metal4.inc. Exercise both raw GPU IDs in a buffer and IDs in an argument table.
T(m4_views) {
    Test4 t = start4();
    NSError *error = nil;
    MTLResourceViewPoolDescriptor *d = [MTLResourceViewPoolDescriptor new];
    d.resourceViewCount = 4;
    d.label = @"texture views";
    __attribute__((objc_precise_lifetime)) id<MTLTextureViewPool> pool = [gDev newTextureViewPoolWithDescriptor:d error:&error];
    NEED(pool && pool.device == gDev && pool.resourceViewCount == 4 && pool.baseResourceID._impl, @"texture view pool: %@", error);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                width:2 height:2 mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [gDev newTextureWithDescriptor:td];
    NEED(texture, @"no source texture");
    const float base[16] = {1, 2, 3, 4}, mip[4] = {5, 6, 7, 8};
    [texture replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:base bytesPerRow:32];
    [texture replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:1 withBytes:mip bytesPerRow:16];

    MTLResourceID slots[4];
    for (int i = 3; i >= 0; i--) {
        slots[i]._impl = pool.baseResourceID._impl + i;
        NEED([pool setTextureView:texture atIndex:i]._impl == slots[i]._impl, @"wrong ID at %d", i);
    }
    id<MTLBuffer> texels = gt_buf(NULL, 512);
    float *data = texels.contents;
    for (int i = 0; i < 128; i++) data[i] = i;
    @autoreleasepool {
        id<MTLTextureViewPool> source = [gDev newTextureViewPoolWithDescriptor:d error:&error];
        NEED(source, @"source pool: %@", error);
        MTLTextureViewDescriptor *view = [MTLTextureViewDescriptor new];
        view.pixelFormat = td.pixelFormat;
        view.textureType = MTLTextureType2D;
        view.levelRange = NSMakeRange(1, 1);
        view.sliceRange = NSMakeRange(0, 1);
        view.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleOne);
        MTLTextureDescriptor *bufferView = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:td.pixelFormat width:16
                resourceOptions:MTLResourceStorageModeShared usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
        NEED([source setTextureView:texture atIndex:0]._impl, @"default view");
        MTLResourceID first = [source setTextureView:texture descriptor:view atIndex:1];
        NEED(first._impl, @"mip view");
        NEED([source setTextureViewFromBuffer:texels descriptor:bufferView offset:256 bytesPerRow:256 atIndex:2]._impl, @"buffer view");
        MTLResourceID copied = [pool copyResourceViewsFromPool:source sourceRange:NSMakeRange(0, 3) destinationIndex:1];
        NEED(copied._impl == slots[1]._impl, @"copy changed the destination ID");
        NEED([source setTextureView:texture atIndex:1]._impl == first._impl, @"replacement changed the source ID");
    }

    // The copied views must survive replacement and destruction of the source pool.
    id<MTLBuffer> zero = gt_buf(NULL, 16), out = gt_buf(NULL, 48);
    struct { MTLResourceID view; uint64_t add; } items[3];
    for (int i = 0; i < 3; i++) items[i] = (typeof(items[0])){ slots[i], zero.gpuAddress };
    id<MTLBuffer> args = gt_buf(items, sizeof items);
    MTL4ComputePipelineDescriptor *pipeline = [MTL4ComputePipelineDescriptor new];
    pipeline.computeFunctionDescriptor = fn4(@"basic", @"bindless");
    id<MTLComputePipelineState> read = [t.compiler newComputePipelineStateWithDescriptor:pipeline compilerTaskOptions:nil error:&error];
    NEED(read, @"bindless pipeline: %@", error);
    pipeline.computeFunctionDescriptor = fn4(@"basic", @"tbuf");
    id<MTLComputePipelineState> write = [t.compiler newComputePipelineStateWithDescriptor:pipeline compilerTaskOptions:nil error:&error];
    NEED(write, @"texture buffer pipeline: %@", error);
    // A level(0) sample must respect the view's minimum, even when the sampler allows the base level.
    id<MTLComputePipelineState> sample = nil;
    __attribute__((objc_precise_lifetime)) id<MTLSamplerState> sampler = nil;
    id<MTLBuffer> sampled = gt_buf(NULL, 16), argument = nil;
    NSMutableArray *resources = [@[texture, texels, args, zero, out] mutableCopy];
    SEL capability = NSSelectorFromString(@"supportsTextureViewMinLOD");
    if ([gDev respondsToSelector:capability] && ((BOOL (*)(id, SEL))[(id)gDev methodForSelector:capability])(gDev, capability)) {
        MTLTextureViewDescriptor *view = [MTLTextureViewDescriptor new];
        view.pixelFormat = td.pixelFormat;
        view.textureType = MTLTextureType2D;
        view.levelRange = NSMakeRange(0, 2);
        view.sliceRange = NSMakeRange(0, 1);
        view.minLOD = 1;
        id<MTLTexture> direct = [texture newTextureViewWithDescriptor:view];
        NEED(direct && direct.minLOD == 1, @"minimum LOD property");
        NEED([pool setTextureView:texture descriptor:view atIndex:0]._impl == slots[0]._impl, @"minimum LOD view");
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.supportArgumentBuffers = YES;
        sd.mipFilter = MTLSamplerMipFilterNearest;
        sampler = [gDev newSamplerStateWithDescriptor:sd];
        NEED(sampler, @"no mip sampler");
        struct { MTLResourceID view, sampler; uint64_t add; float scale; uint32_t pad; uint64_t out; } a =
            {slots[0], sampler.gpuResourceID, zero.gpuAddress, 1, 0, sampled.gpuAddress};
        argument = gt_buf(&a, sizeof a);
        [resources addObjectsFromArray:@[argument, sampled]];
        pipeline.computeFunctionDescriptor = fn4(@"basic", @"argbuf");
        sample = [t.compiler newComputePipelineStateWithDescriptor:pipeline compilerTaskOptions:nil error:&error];
        NEED(sample, @"minimum LOD pipeline: %@", error);
        items[0].view = slots[1];
        memcpy(args.contents, items, sizeof items);
    }
    begin4(&t, resources);
    id<MTL4ComputeCommandEncoder> e = [t.buffer computeCommandEncoder];
    [e setArgumentTable:t.table];
    [t.table setAddress:args.gpuAddress atIndex:0];
    [t.table setAddress:out.gpuAddress atIndex:1];
    [e setComputePipelineState:read];
    [e dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
    [t.table setTexture:slots[3] atIndex:0];
    [e setComputePipelineState:write];
    [e dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    if (sample) {
        [t.table setAddress:argument.gpuAddress atIndex:0];
        [e setComputePipelineState:sample];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [e endEncoding];
    [t.buffer endCommandBuffer];
    run4(t.queue, t.buffer);
    const float want[] = {1, 2, 3, 4, 1, 2, 3, 4, 7, 5, 6, 1};
    const float *got = out.contents;
    for (int i = 0; i < 12; i++) NEED(got[i] == want[i], @"view %d component %d: %g", i / 4, i % 4, got[i]);
    for (int i = 0; i < 128; i++) NEED(data[i] == (i < 64 ? i : (i ^ 1)), @"buffer view [%d] = %g", i, data[i]);
    if (sample) {
        const float *pixel = sampled.contents;
        for (int i = 0; i < 4; i++) NEED(pixel[i] == mip[i], @"minimum LOD component %d: %g", i, pixel[i]);
    }
    SAY(@"continuous IDs, mip swizzle, pool copy, buffer writes%@", sample ? @" and minimum LOD" : @"");
    return GT_PASS;
}
