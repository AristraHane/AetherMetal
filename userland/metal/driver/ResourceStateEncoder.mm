// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "ResourceStateEncoder.h"
#import "Buffer.h"
#import "Events.h"
#import "Heap.h"
#import "Texture.h"

#include <algorithm>

@implementation AdrenoResourceStateEncoder {
    PassTimes _times;
    AdrenoCommandBuffer *__unsafe_unretained _owner;
    std::vector<dispatch_block_t> _changes;
}

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer times:(const PassTimes &)times {
    if (!(self = [super initWithCommandBuffer:commandBuffer])) return nil;
    _owner = commandBuffer;
    _owner->_hazards.beginEncoder();
    _times = times;
    _times.begin(_owner);
    return self;
}

- (id<MTLDevice>)device { return _owner->_device; }

// The texture that has the tiles; nil, and the command buffer fails, for one that has none.
- (AdrenoTexture *)sparse:(id<MTLTexture>)texture __attribute__((objc_direct)) {
    AdrenoTexture *owner = ((AdrenoTexture *)texture).imageOwner;
    if (!owner->_sparse || owner->_sparse->placementBytes) {
        [_owner fail:@"a resource-state mapping needs a texture from a sparse heap"];
        return nil;
    }
    _owner->_upkeep.retain(owner);
    return owner;
}

- (void)updateTextureMappings:(id<MTLTexture>)texture
                         mode:(MTLSparseTextureMappingMode)mode
                      regions:(const MTLRegion *)regions
                    mipLevels:(const NSUInteger *)levels
                       slices:(const NSUInteger *)slices
                   numRegions:(NSUInteger)count {
    AdrenoTexture *owner = [self sparse:texture];
    if (!owner) return;
    const AdrenoTexture *shown = (AdrenoTexture *)texture;
    std::vector<TileRegion> all;
    for (NSUInteger i = 0; i < count; i++)
        all.push_back({regions[i], levels[i] + shown->_firstLevel, slices[i] + shown->_firstSlice});
    _changes.push_back(^{ [(AdrenoHeap *)owner->_heap map:mode == MTLSparseTextureMappingModeMap tilesOf:owner in:all]; });
}

- (void)updateTextureMapping:(id<MTLTexture>)texture
                        mode:(MTLSparseTextureMappingMode)mode
                      region:(MTLRegion)region
                    mipLevel:(NSUInteger)level
                       slice:(NSUInteger)slice {
    [self updateTextureMappings:texture mode:mode regions:&region mipLevels:&level slices:&slice numRegions:1];
}

// The GPU may write the arguments up to here, so they are read when it has.
- (void)updateTextureMapping:(id<MTLTexture>)texture
                        mode:(MTLSparseTextureMappingMode)mode
              indirectBuffer:(id<MTLBuffer>)indirectBuffer
        indirectBufferOffset:(NSUInteger)offset {
    AdrenoTexture *owner = [self sparse:texture];
    AdrenoBuffer *source = (AdrenoBuffer *)indirectBuffer;
    if (!owner) return;
    if (!source || offset + sizeof(uint32_t) > source.length) return [_owner fail:@"arguments of a mapping past the end of their buffer"];
    constexpr NSUInteger most = 1 << 20;
    const NSUInteger bytes = std::min(source.length - offset, most);
    Slice copy = _owner->_upkeep.allocate(bytes);
    if (!copy.buffer) return [_owner failWithoutMemoryFor:@"the arguments of a mapping"];
    _owner->_upkeep.retain(source);
    Hazards &hazards = _owner->_hazards;
    hazards.beginScope();
    hazards.access(source->_memory, bit(UnitTransfer), 0);
    record(_owner.commands, hazards.take());
    const VkBufferCopy region = {offset, copy.offset, bytes};
    vkCmdCopyBuffer(_owner.commands, source->_buffer, copy.buffer, 1, &region);
    const void *contents = copy.contents;
    const NSUInteger firstLevel = ((AdrenoTexture *)texture)->_firstLevel, firstSlice = ((AdrenoTexture *)texture)->_firstSlice;
    _changes.push_back(^{
        const auto *words = static_cast<const uint32_t *>(contents);
        const auto *arguments = reinterpret_cast<const MTLMapIndirectArguments *>(words + 1);
        const NSUInteger count = std::min<NSUInteger>(words[0], (bytes - sizeof(uint32_t)) / sizeof(*arguments));
        std::vector<TileRegion> all;
        for (NSUInteger i = 0; i < count; i++) {
            const MTLMapIndirectArguments one = arguments[i];
            all.push_back({MTLRegionMake3D(one.regionOriginX, one.regionOriginY, one.regionOriginZ, one.regionSizeWidth, one.regionSizeHeight,
                                           one.regionSizeDepth),
                           one.mipMapLevel + firstLevel, one.sliceId + firstSlice});
        }
        [(AdrenoHeap *)owner->_heap map:mode == MTLSparseTextureMappingModeMap tilesOf:owner in:all];
    });
}

- (void)moveTextureMappingsFromTexture:(id<MTLTexture>)source
                           sourceSlice:(NSUInteger)sourceSlice
                           sourceLevel:(NSUInteger)sourceLevel
                          sourceOrigin:(MTLOrigin)sourceOrigin
                            sourceSize:(MTLSize)size
                             toTexture:(id<MTLTexture>)destination
                      destinationSlice:(NSUInteger)destinationSlice
                      destinationLevel:(NSUInteger)destinationLevel
                     destinationOrigin:(MTLOrigin)destinationOrigin {
    AdrenoTexture *from = [self sparse:source], *to = [self sparse:destination];
    if (!from || !to) return;
    if (from->_heap != to->_heap) return [_owner fail:@"a move of mappings between textures of two heaps"];
    const TileRegion old = {{sourceOrigin, size}, sourceLevel + ((AdrenoTexture *)source)->_firstLevel,
                            sourceSlice + ((AdrenoTexture *)source)->_firstSlice};
    const TileRegion now = {{destinationOrigin, size}, destinationLevel + ((AdrenoTexture *)destination)->_firstLevel,
                            destinationSlice + ((AdrenoTexture *)destination)->_firstSlice};
    _changes.push_back(^{ [(AdrenoHeap *)to->_heap moveTilesOf:from in:old to:to in:now]; });
}

// Everything of this queue is done before a mapping changes, and what follows waits for it.
- (void)updateFence:(id<MTLFence>)fence { [_owner updateFence:(AdrenoFence *)fence after:everyUnit]; }
- (void)waitForFence:(id<MTLFence>)fence { [_owner waitForFence:(AdrenoFence *)fence before:everyUnit]; }

- (void)endEncoding {
    _times.end(_owner);
    if (!_changes.empty()) _owner->_segments.emplace_back().changes = std::move(_changes);
    [super endEncoding];
}

@end
