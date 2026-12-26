// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

T(tile_multisample) {
    gt_family(MTLGPUFamilyApple4, @"tile shaders");
    // Exercise both axes of staging on large passes, including a short final column or row.
    const int counts[] = {2, 4, 8, 8};
    for (int test = 0; test < 4; ++test) @autoreleasepool {
        const int n = counts[test];
        if (![gDev supportsTextureSampleCount:n]) {
            NEED(!gTry, @"missing %dx MSAA", n);
            continue;
        }
        const int w = test == 3 ? 8209 : n == 8 ? 517 : 43;
        const int h = test == 3 ? 19 : n == 8 ? 299 : 29;
        MTLRenderPipelineDescriptor *draw = gt_rpd(@"tile_ms", @"tile_fullscreen", @"tile_seed", RGBA8);
        draw.rasterSampleCount = n;
        id<MTLRenderPipelineState> seed = gt_rps(draw);
        MTLTileRenderPipelineDescriptor *td = [MTLTileRenderPipelineDescriptor new];
        td.tileFunction = gt_fn(@"tile_ms", @"tile_samples");
        td.rasterSampleCount = n;
        td.colorAttachments[0].pixelFormat = RGBA8;
        td.threadgroupSizeMatchesTileSize = YES;
        NSError *error = nil;
        id<MTLRenderPipelineState> tile = [gDev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&error];
        NEED(tile, @"tile sample pipeline %dx %@", n, error);
        id<MTLTexture> image = gt_target(RGBA8, w, h, n, MTLStorageModePrivate);
        MTLRenderPassDescriptor *pass = gt_pass(image, kBlack);
        pass.tileWidth = pass.tileHeight = 16;
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:seed];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        id<MTLBuffer> record = gt_buf(NULL, 16 * 16);
        [e setRenderPipelineState:tile];
        [e setTileBuffer:record offset:0 atIndex:0];
        [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
        [e endEncoding];
        gt_run(b);
        const uint32_t *seen = record.contents;
        for (int i = 0; i < n; ++i) {
            NEED(seen[4*i] == 9 + 17*i, @"tile input %d sample %d got %u", n, i, seen[4*i]);
            const uint32_t red = (0xa5 >> i & 1) ? 23 : 246 - 17 * i;
            NEED(seen[32+4*i] == red, @"tile output %d sample %d got %u", n, i, seen[32+4*i]);
        }
        id<MTLBuffer> result = gt_buf(NULL, w * h * n * 4);
        gt_kernel(gt_cps(@"tile_ms", @"unpack_tile"), @[image, result], MTLSizeMake(w,h,1), MTLSizeMake(8,8,1));
        const uint8_t *p = result.contents;
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int i = 0; i < n; ++i) {
            int expect[] = {246 - 17 * i, x % 127 + y % 17, y % 127, (1 << n) - 1};
            const int masked[] = {23, 47, 69, 99};
            const int *want = (0xa5 >> i & 1) ? masked : expect;
            for (int j = 0; j < 4; ++j)
                NEED(abs(p[j] - want[j]) <= 1, @"tile %dx at %d %d sample %d got %u %u %u %u channel %d wanted %d",
                     n,x,y,i,p[0],p[1],p[2],p[3],j,want[j]);
            p += 4;
        }
        SAY(@"%dx %d samples, ", n, w*h*n);
    }
    return GT_PASS;
}

static id<MTLRenderPipelineState> cells4(NSString *name, NSUInteger n) {
    MTLTileRenderPipelineDescriptor *d = [MTLTileRenderPipelineDescriptor new];
    d.tileFunction = gt_fn(@"tile_ms", name);
    d.rasterSampleCount = n;
    d.threadgroupSizeMatchesTileSize = YES;
    NSError *error = nil;
    id<MTLRenderPipelineState> pipeline = [gDev newRenderPipelineStateWithTileDescriptor:d options:0 reflection:nil error:&error];
    NEED(pipeline, @"explicit %@ %@", name, error);
    return pipeline;
}
@protocol LayeredTiles
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region;
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region withRenderTargetArrayIndex:(uint32_t)index;
@end

T(tile_ms_cells) {
    gt_family(MTLGPUFamilyApple4, @"explicit imageblocks");
    enum { layers = 3 };
    for (int n = 1; n <= 8; n *= 2) @autoreleasepool {
        if (![gDev supportsTextureSampleCount:n]) continue;
        id<MTLRenderPipelineState> init = cells4(@"cells_init", n), read = cells4(@"cells_read", n);
        MTLRenderPipelineDescriptor *d = gt_rpd(@"tile_ms", @"cells_v", @"cells_draw", MTLPixelFormatInvalid);
        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        d.rasterSampleCount = n;
        id<MTLRenderPipelineState> draw = gt_rps(d);
        id<MTLBuffer> output = gt_buf(NULL, 32*32*n*layers*sizeof(uint32_t));
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.tileWidth = pass.tileHeight = 16;
        pass.renderTargetWidth = pass.renderTargetHeight = 32;
        pass.renderTargetArrayLength = layers;
        pass.defaultRasterSampleCount = n;
        pass.imageblockSampleLength = MAX(init.imageblockSampleLength, read.imageblockSampleLength);
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:init];
        [e dispatchThreadsPerTile:MTLSizeMake(16,16,1)];
        [e setRenderPipelineState:draw];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
        [e setRenderPipelineState:read];
        [e setTileBuffer:output offset:0 atIndex:0];
        [e dispatchThreadsPerTile:MTLSizeMake(16,16,1)];
        id<LayeredTiles> region = (id<LayeredTiles>)e;
        id<MTLBuffer> top = nil, right = nil;
        if ([e respondsToSelector:@selector(dispatchThreadsPerTile:inRegion:)]) {
            top = gt_buf(NULL, output.length);
            [e setTileBuffer:top offset:0 atIndex:0];
            [region dispatchThreadsPerTile:MTLSizeMake(16,16,1) inRegion:MTLRegionMake2D(15, 0, 2, 16)];
        }
        if ([e respondsToSelector:@selector(dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:)]) {
            right = gt_buf(NULL, output.length);
            [e setTileBuffer:right offset:0 atIndex:0];
            [region dispatchThreadsPerTile:MTLSizeMake(16,16,1) inRegion:MTLRegionMake2D(16, 15, 1, 2) withRenderTargetArrayIndex:1];
        }
        [e endEncoding];
        gt_run(b);
        const uint32_t *p = output.contents, *row = top.contents, *column = right.contents;
        for (int j=0; j<32*32*layers; ++j) for (int i=0; i<n; ++i) {
            const int layer = j / (32 * 32), x = j % 32, y = j / 32 % 32;
            const unsigned want = ((5 >> i) & 1 ? 300 : 40+i) + 1 + 7*i + layer * 1100;
            NEED(p[j*n+i] == want, @"cell %dx pixel %d sample %d got %u expected %u", n,j,i,p[j*n+i],want);
            if (row) NEED(row[j*n+i] == (y < 16 ? want : 0), @"cell row %dx pixel %d sample %d got %u", n,j,i,row[j*n+i]);
            if (column) NEED(column[j*n+i] == (layer == 1 && x >= 16 ? want : 0),
                             @"cell column %dx pixel %d sample %d got %u", n,j,i,column[j*n+i]);
        }
        SAY(@"%dx %d layers, %lu bytes per sample, ", n, layers, (unsigned long)pass.imageblockSampleLength);
    }
    return GT_PASS;
}

T(tile_ms_planes) {
    gt_family(MTLGPUFamilyApple4, @"tile shaders");
    enum { W = 45, H = 29 };
    const int slot[] = {0, 2, 7};
    const MTLPixelFormat fmt[] = {RGBA8, MTLPixelFormatR32Uint, MTLPixelFormatR32Sint};
    for (int n = 8; n >= 1; n /= 2) @autoreleasepool {
        if (![gDev supportsTextureSampleCount:n]) continue;
        MTLRenderPipelineDescriptor *p = gt_rpd(@"tile_ms", @"tile_fullscreen", @"tile_planes_start", RGBA8);
        MTLTileRenderPipelineDescriptor *t = [MTLTileRenderPipelineDescriptor new];
        t.tileFunction = gt_fn(@"tile_ms", @"tile_planes");
        t.threadgroupSizeMatchesTileSize = YES;
        t.rasterSampleCount = p.rasterSampleCount = n;
        id<MTLTexture> rgba = gt_target(RGBA8, W, H, 1, MTLStorageModePrivate);
        MTLRenderPassDescriptor *pass = gt_pass(rgba, kBlack);
        pass.tileWidth = pass.tileHeight = 16;
        for (int j = 0; j < 3; ++j) {
            t.colorAttachments[slot[j]].pixelFormat = p.colorAttachments[slot[j]].pixelFormat = fmt[j];
            MTLRenderPassColorAttachmentDescriptor *a = pass.colorAttachments[slot[j]];
            if (j || n > 1) a.texture = gt_target(fmt[j], W, H, n, j ? MTLStorageModePrivate : MTLStorageModeMemoryless);
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            if (!j && n > 1) {
                a.resolveTexture = rgba;
                a.storeAction = MTLStoreActionMultisampleResolve;
            }
        }
        NSError *error = nil;
        id<MTLRenderPipelineState> tile = [gDev newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error];
        NEED(tile, @"tile planes %dx %@", n, error);
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
        id<MTLBuffer> initialSigned = gt_buf(NULL, 32);
        [e setTileBuffer:initialSigned offset:0 atIndex:0];
        [e setRenderPipelineState:gt_rps(p)];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e setRenderPipelineState:tile];
        [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
        [e endEncoding];
        gt_run(b);

        for (int j=0; j<n; ++j) NEED(((const int *)initialSigned.contents)[j] == -1000000 - j, @"planes input %dx sample %d got %d", n,j,((const int *)initialSigned.contents)[j]);
        NSData *color = gt_read(rgba, 4);
        id<MTLTexture> u = pass.colorAttachments[2].texture, s = pass.colorAttachments[7].texture;
        id<MTLBuffer> dst = gt_buf(NULL, W * H * n * 8);
        NSData *plainU = nil, *plainS = nil;
        if (n == 1) {
            plainU = gt_read(u, 4);
            plainS = gt_read(s, 4);
        } else gt_kernel(gt_cps(@"tile_ms", @"read_planes"), @[u, s, dst], MTLSizeMake(W,H,1), MTLSizeMake(8,8,1));
        const uint32_t *data = dst.contents;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            gt_px(color, W, x, y, (float[]){(n-1.f)/(2*n), .5f, .25f, 1.f}, 2, @"tile planes resolve");
            const int pixel = y * W + x;
            for (int i = 0; i < n; ++i) {
                uint32_t a = n == 1 ? ((const uint32_t *)plainU.bytes)[pixel] : data[(pixel*n+i)*2];
                int32_t b = n == 1 ? ((const int32_t *)plainS.bytes)[pixel] : (int32_t)data[(pixel*n+i)*2+1];
                NEED(a == 0x88770000u + x + i + 30000 && b == -1000800 - y - i,
                     @"planes %dx at %d %d sample %d got %u %d", n, x, y, i, a, b);
            }
        }
        SAY(@"%dx ", n);
    }
    return GT_PASS;
}
