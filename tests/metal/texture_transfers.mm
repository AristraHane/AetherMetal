// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Check row and slice padding, shared image layouts, and compatible views.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>

static unsigned verifyTextureCopies(id<MTLDevice> gpu) {
    unsigned error = 0, checked = 0;
    for (unsigned scenario = 0; scenario < 7; ++scenario) @autoreleasepool {
        const bool volume = scenario >= 4;
        const bool raw = scenario == 4 || scenario == 5;
        const bool fp = scenario == 1 || scenario == 3;
        const NSUInteger nx = volume ? 67 : 322, ny = volume ? 33 : 275, nz = volume ? 19 : 1;
        const NSUInteger size = raw ? 1 : fp ? 8 : 4;
        const NSUInteger stride = nx * size + size * 11, plane = stride * (ny + (scenario == 4 ? 4 : 0));
        const NSUInteger pitch = plane;
        const NSUInteger width = nx * size;
        MTLTextureDescriptor *desc = [MTLTextureDescriptor new];
        desc.textureType = volume ? MTLTextureType3D : MTLTextureType2D;
        desc.width = nx;
        desc.height = ny;
        desc.depth = nz;
        desc.pixelFormat = raw ? MTLPixelFormatR8Unorm : fp ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
        desc.storageMode = MTLStorageModeShared;
        desc.allowGPUOptimizedContents = scenario != 2 && scenario != 3 && scenario != 5;
        desc.usage = volume ? (MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView)
                            : (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        id<MTLTexture> image = [gpu newTextureWithDescriptor:desc];
        if (!image) { error |= 1u << scenario; continue; }
        NSMutableData *source = [NSMutableData dataWithLength:plane * nz];
        NSMutableData *target = [NSMutableData dataWithLength:plane * nz];
        auto *src = static_cast<unsigned char *>(source.mutableBytes);
        auto *dst = static_cast<unsigned char *>(target.mutableBytes);
        memset(src, 0x86, plane * nz);
        memset(dst, 0x6c, plane * nz);
        for (NSUInteger z = 0; z < nz; ++z)
            for (NSUInteger y = 0; y < ny; ++y)
                for (NSUInteger x = 0; x < width; ++x)
                    src[z * plane + y * stride + x] = fp && (x & 1) ? 0x38 : uint8_t(7 * x + 31 * y + 29 * z);
        const auto region = MTLRegionMake3D(0, 0, 0, nx, ny, nz);
        [image replaceRegion:region mipmapLevel:0 slice:0 withBytes:src bytesPerRow:stride bytesPerImage:pitch];
        id<MTLTexture> reader = raw && scenario == 4 ? [image newTextureViewWithPixelFormat:MTLPixelFormatR8Uint] : image;
        if (!reader) { error |= 1u << scenario; continue; }
        [reader getBytes:dst bytesPerRow:stride bytesPerImage:pitch fromRegion:region mipmapLevel:0 slice:0];
        bool match = true;
        for (NSUInteger z = 0; z < nz; ++z) {
            for (NSUInteger y = 0; y < ny; ++y) {
                const NSUInteger pos = z * plane + y * stride;
                if (memcmp(src + pos, dst + pos, width)) match = false;
                for (NSUInteger x = width; x < stride; ++x) if (dst[pos + x] != 0x6c) match = false;
            }
            for (NSUInteger i = ny * stride; i < plane; ++i) if (dst[z * plane + i] != 0x6c) match = false;
        }
        if (!match) error |= 1u << scenario;
        ++checked;
    }
    fprintf(stderr, "Texture transfers checked %u, failure mask %#x\n", checked, error);
    return error;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) {
            fprintf(stderr, "Metal device unavailable\n");
            return 1;
        }
        return verifyTextureCopies(gpu) != 0;
    }
}
