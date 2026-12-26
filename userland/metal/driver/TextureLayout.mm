// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "TextureLayout.h"

#include <algorithm>
#include <mach/vm_page_size.h>
#include <objc/runtime.h>

@implementation AdrenoTextureLayout {
    TextureShape _shape;
    format::Info _info;
    NSUInteger _sliceBytes;
}

- (instancetype)initWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (!descriptor || !(self = [super init])) return nil;
    _shape = shapeOf(descriptor);
    _info = format::info(_shape.pixelFormat);
    if (!_info.blockBytes || _shape.samples > 1 || (_info.aspects & (_info.aspects - 1))) return nil;
    _sliceBytes = [self offsetOfLevel:_shape.levels];
    return self;
}

- (NSUInteger)rowBytesOfLevel:(NSUInteger)level {
    return (_shape.sizeOfLevel(level).width + _info.blockWidth - 1) / _info.blockWidth * _info.blockBytes;
}
- (NSUInteger)rowsOfLevel:(NSUInteger)level { return (_shape.sizeOfLevel(level).height + _info.blockHeight - 1) / _info.blockHeight; }
- (NSUInteger)imageBytesOfLevel:(NSUInteger)level { return [self rowBytesOfLevel:level] * [self rowsOfLevel:level]; }
- (NSUInteger)offsetOfLevel:(NSUInteger)level {
    NSUInteger offset = 0;
    for (NSUInteger i = 0; i < level; i++) offset += [self imageBytesOfLevel:i] * _shape.sizeOfLevel(i).depth;
    return offset;
}

- (NSUInteger)size { return _sliceBytes * _shape.slices(); }
- (NSUInteger)alignment { return vm_page_size; }
- (MTLSize)copyGranularity { return MTLSizeMake(_info.blockWidth, _info.blockHeight, 1); }
// Names the layout, so memory another GPU's driver laid out is not taken for this one's.
- (TextureLayoutWatermark)watermark {
    TextureLayoutWatermark mark;
    static_assert(sizeof mark == 16);
    memcpy(&mark, "Adreno rows v1\0", sizeof mark);
    return mark;
}
- (void)initializeTextureMemory:(void *)memory {}
- (void)finalizeTextureMemory:(void *)memory {}

- (void)move:(MTLRegion)region
           slice:(NSUInteger)slice
           level:(NSUInteger)level
          memory:(char *)memory
          linear:(char *)linear
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
        toMemory:(bool)toMemory {
    if (!memory || !linear || slice >= _shape.slices() || level >= _shape.levels) return;
    const MTLSize size = _shape.sizeOfLevel(level);
    if (region.origin.x >= size.width || region.origin.y >= size.height || region.origin.z >= size.depth) return;
    const NSUInteger width = std::min(region.size.width, size.width - region.origin.x);
    const NSUInteger height = std::min(region.size.height, size.height - region.origin.y);
    const NSUInteger depth = std::min(std::max<NSUInteger>(region.size.depth, 1), size.depth - region.origin.z);
    const NSUInteger bytes = (width + _info.blockWidth - 1) / _info.blockWidth * _info.blockBytes;
    const NSUInteger rows = (height + _info.blockHeight - 1) / _info.blockHeight;
    const NSUInteger rowBytes = [self rowBytesOfLevel:level], imageBytes = [self imageBytesOfLevel:level];
    char *first = memory + slice * _sliceBytes + [self offsetOfLevel:level] + region.origin.z * imageBytes +
                  region.origin.y / _info.blockHeight * rowBytes + region.origin.x / _info.blockWidth * _info.blockBytes;
    for (NSUInteger z = 0; z < depth; z++)
        for (NSUInteger y = 0; y < rows; y++) {
            char *texels = first + z * imageBytes + y * rowBytes, *line = linear + z * bytesPerImage + y * bytesPerRow;
            memcpy(toMemory ? texels : line, toMemory ? line : texels, bytes);
        }
}
- (void)copyFromLinearBytes:(const void *)bytes
               linearOffset:(NSUInteger)offset
          linearBytesPerRow:(NSUInteger)bytesPerRow
        linearBytesPerImage:(NSUInteger)bytesPerImage
            toTextureMemory:(void *)memory
               textureSlice:(NSUInteger)slice
               textureLevel:(NSUInteger)level
              textureRegion:(MTLRegion)region {
    if (!bytes) return;
    [self move:region slice:slice level:level memory:static_cast<char *>(memory)
              linear:const_cast<char *>(static_cast<const char *>(bytes)) + offset
         bytesPerRow:bytesPerRow bytesPerImage:bytesPerImage toMemory:true];
}
- (void)copyFromTextureMemory:(const void *)memory
                 textureSlice:(NSUInteger)slice
                 textureLevel:(NSUInteger)level
                textureRegion:(MTLRegion)region
                toLinearBytes:(void *)bytes
                 linearOffset:(NSUInteger)offset
            linearBytesPerRow:(NSUInteger)bytesPerRow
          linearBytesPerImage:(NSUInteger)bytesPerImage {
    if (!bytes) return;
    [self move:region slice:slice level:level memory:const_cast<char *>(static_cast<const char *>(memory))
              linear:static_cast<char *>(bytes) + offset
         bytesPerRow:bytesPerRow bytesPerImage:bytesPerImage toMemory:false];
}

- (void)copy:(const char *)memory toTexture:(AdrenoTexture *)texture {
    for (NSUInteger slice = 0; slice < _shape.slices(); slice++)
        for (NSUInteger level = 0; level < _shape.levels; level++) {
            const MTLSize size = _shape.sizeOfLevel(level);
            [texture replaceRegion:MTLRegionMake3D(0, 0, 0, size.width, size.height, size.depth)
                       mipmapLevel:level
                             slice:slice
                         withBytes:memory + slice * _sliceBytes + [self offsetOfLevel:level]
                       bytesPerRow:[self rowBytesOfLevel:level]
                     bytesPerImage:[self imageBytesOfLevel:level]];
        }
}

@end

// The client's memory, given back when the texture made from it goes.
@interface AdrenoClientMemory : NSObject
@end
@implementation AdrenoClientMemory {
@public
    void *_bytes;
    NSUInteger _length;
    void (^_deallocator)(void *, NSUInteger);
}
- (void)dealloc {
    if (_deallocator) _deallocator(_bytes, _length);
}
@end

@implementation AdrenoDevice (TextureLayout)

- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor *)descriptor isHeapOrBufferBacked:(BOOL)backed {
    return [[AdrenoTextureLayout alloc] initWithDescriptor:descriptor];
}
// The texels go into a texture in the GPU's own layout: this GPU reads rows slower, and compressed formats in rows not at all.
- (id<MTLTexture>)newTextureWithBytesNoCopy:(void *)bytes
                                     length:(NSUInteger)length
                                 descriptor:(MTLTextureDescriptor *)descriptor
                                deallocator:(void (^)(void *, NSUInteger))deallocator {
    AdrenoTextureLayout *layout = [[AdrenoTextureLayout alloc] initWithDescriptor:descriptor];
    if (!layout || !bytes || (length && length < layout.size)) {
        logRefusal([NSString stringWithFormat:@"a texture of %lu bytes in memory, format %lu", length, descriptor.pixelFormat]);
        return nil;
    }
    MTLTextureDescriptor *shared = [descriptor copy];
    shared.storageMode = MTLStorageModeShared;
    AdrenoTexture *texture = (AdrenoTexture *)[self newTextureWithDescriptor:shared];
    if (!texture) return nil;
    [layout copy:static_cast<const char *>(bytes) toTexture:texture];
    if (deallocator) {
        AdrenoClientMemory *memory = [AdrenoClientMemory new];
        memory->_bytes = bytes;
        memory->_length = length;
        memory->_deallocator = deallocator;
        static const char key = 0;
        objc_setAssociatedObject(texture, &key, memory, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return texture;
}

@end
