// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Texels in memory a client fills on its own: what iOS's image frameworks ask of a device (newTextureLayoutWithDescriptor:…) to have an
// image ready for the GPU. Ours is plain rows of blocks, each level after the one before, each slice after the slice before.
#pragma once
#import "Texture.h"

NS_ASSUME_NONNULL_BEGIN

struct TextureLayoutWatermark { uint64_t words[2]; };

@interface AdrenoTextureLayout : NSObject
- (nullable instancetype)initWithDescriptor:(MTLTextureDescriptor *)descriptor;    // nil for a format without a layout of its own
@property (nonatomic, readonly) NSUInteger size;
@property (nonatomic, readonly) NSUInteger alignment;
@property (nonatomic, readonly) MTLSize copyGranularity;
@property (nonatomic, readonly) TextureLayoutWatermark watermark;
- (void)copy:(const char *)memory toTexture:(AdrenoTexture *)texture;              // all of it
@end

NS_ASSUME_NONNULL_END
