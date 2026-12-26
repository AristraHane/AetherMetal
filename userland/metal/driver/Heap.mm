// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Heap.h"
#import "AccelerationStructure.h"
#import "Buffer.h"
#import "Formats.h"
#import "Texture.h"

#include <algorithm>
#include <map>
#include <os/lock.h>

namespace {

constexpr NSUInteger nowhere = NSUIntegerMax;

constexpr NSUInteger alignUp(NSUInteger value, NSUInteger alignment) { return (value + alignment - 1) / alignment * alignment; }

struct Range {
    NSUInteger offset, bytes;
};

// Of a texture's tile. The tail counts tiles along x in its first level.
constexpr uint64_t keyOf(const adreno::TileBinding &one) {
    return uint64_t(one.level) | uint64_t(one.layer) << 8 | uint64_t(one.x) << 24 | uint64_t(one.y) << 44;
}

// The tiles of REGION that TEXTURE has; the whole tail for any tile of a level in it.
std::vector<adreno::TileBinding> tilesIn(const AdrenoTexture *texture, const TileRegion &where) {
    std::vector<adreno::TileBinding> tiles;
    const Sparse &sparse = *texture->_sparse;
    if (where.level >= texture->_shape.levels || where.slice >= texture->_shape.slices()) return tiles;
    const uint32_t level = where.level, slice = where.slice;
    const format::Info &info = format::info(texture->_shape.pixelFormat);
    if (level >= sparse.tail.firstLevel) {
        const uint64_t bytes = uint64_t(sparse.tile.width) * sparse.tile.height * info.blockBytes;
        for (uint32_t i = 0; i * bytes < sparse.tail.bytes; i++) tiles.push_back({sparse.tail.firstLevel, slice, i, 0, adreno::TileBinding::nothing});
        return tiles;
    }
    const MTLSize size = texture->_shape.sizeOfLevel(level);
    const NSUInteger width = info.blockWidth * sparse.tile.width, height = info.blockHeight * sparse.tile.height;
    const NSUInteger right = std::min<NSUInteger>(where.region.origin.x + where.region.size.width, (size.width + width - 1) / width);
    const NSUInteger bottom = std::min<NSUInteger>(where.region.origin.y + where.region.size.height, (size.height + height - 1) / height);
    for (NSUInteger y = where.region.origin.y; y < bottom; y++)
        for (NSUInteger x = where.region.origin.x; x < right; x++)
            tiles.push_back({level, slice, uint32_t(x), uint32_t(y), adreno::TileBinding::nothing});
    return tiles;
}

}  // namespace

NSUInteger sparseTileBytes(MTLSparsePageSize page) {
    return page == MTLSparsePageSize256 ? 262144 : page == MTLSparsePageSize64 ? 65536 : 16384;
}

@implementation AdrenoHeap {
    AdrenoDevice *__unsafe_unretained _device;
    NSUInteger _size;
    os_unfair_lock _lock;
    std::map<const void *, Range> _live;               // the resources whose range nothing else may take
    NSUInteger _tileBytes;                             // zero for a heap that is not sparse
    std::vector<uint32_t> _freeTiles;                  // the next to take is the last
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLHeapDescriptor *)descriptor {
    if (!(self = [super initWithType:descriptor.type options:descriptor.resourceOptions])) return nil;
    _device = device;
    constexpr NSUInteger page = 16384;                 // Apple's heaps are whole pages: clients make tiny ones and still place a resource in them
    _size = alignUp(std::max<NSUInteger>(descriptor.size, 1), page);
    _lock = OS_UNFAIR_LOCK_INIT;
    const MTLResourceOptions options = descriptor.resourceOptions;
    NSUInteger bytes = _size;
    if (descriptor.type == MTLHeapTypeSparse) {
        if (!adreno::canBind(device->_gpu) || descriptor.storageMode != MTLStorageModePrivate) {
            logRefusal(@"a sparse heap that is not private, or that the kernel has nothing for");
            return nil;
        }
        _tileBytes = sparseTileBytes(descriptor.sparsePageSize);
        _size = alignUp(_size, _tileBytes);
        for (NSUInteger i = _size / _tileBytes; i--;) _freeTiles.push_back(uint32_t(i));
        bytes = std::max<NSUInteger>(_size, 65536);    // so that it has an object of its own, see adreno::allocate
    }
    constexpr NSUInteger alignment = 4096;             // the most an image asks for
    _memory = [AdrenoMemory allocate:bytes alignment:alignment options:options tracked:isTracked(options, false) device:device];
    return _memory ? self : nil;
}

- (id<MTLDevice>)device { return _device; }
- (NSUInteger)size { return _size; }
- (NSUInteger)currentAllocatedSize { return _memory->_allocation.bytes; }
- (NSUInteger)allocatedSize { return _memory->_allocation.bytes; }
- (uint64_t)gpuAddress { return _memory->_allocation.address; }
- (uint64_t)globalTraceObjectID { return _memory->_allocation.address; }
- (MTLHazardTrackingMode)hazardTrackingMode {
    return _memory->_tracked ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return _tileBytes ? MTLPurgeableStateNonVolatile : [_memory setPurgeableState:state];
}
- (NSUInteger)protectionOptions { return 0; }

- (NSUInteger)usedSize {
    os_unfair_lock_lock(&_lock);
    NSUInteger used = _tileBytes ? _size - _freeTiles.size() * _tileBytes : 0;
    for (const auto &[resource, range] : _live) used += range.bytes;
    os_unfair_lock_unlock(&_lock);
    return used;
}

// The gaps between live resources, in order.
- (void)forEachGap:(void (^)(NSUInteger from, NSUInteger to, BOOL *stop))visit {
    std::vector<Range> ranges;
    for (const auto &[resource, range] : _live) ranges.push_back(range);
    std::ranges::sort(ranges, {}, &Range::offset);
    NSUInteger from = 0;
    BOOL stop = NO;
    for (const Range &range : ranges) {
        if (range.offset > from) visit(from, range.offset, &stop);
        if (stop) return;
        from = std::max(from, range.offset + range.bytes);
    }
    if (_size > from) visit(from, _size, &stop);
}

- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {
    os_unfair_lock_lock(&_lock);
    __block NSUInteger most = _freeTiles.size() * _tileBytes;
    if (!_tileBytes) [self forEachGap:^(NSUInteger from, NSUInteger to, BOOL *stop) {
        from = alignUp(from, std::max<NSUInteger>(alignment, 1));
        if (to > from) most = std::max(most, to - from);
    }];
    os_unfair_lock_unlock(&_lock);
    return most;
}

// Finds room for a resource of an automatic heap, or takes the place a placement heap's client chose.
- (NSUInteger)place:(AdrenoResource *)resource size:(MTLSizeAndAlign)size at:(NSUInteger)offset {
    os_unfair_lock_lock(&_lock);
    __block NSUInteger found = offset;
    if (offset == nowhere) {
        [self forEachGap:^(NSUInteger from, NSUInteger to, BOOL *stop) {
            from = alignUp(from, size.align);
            if (from + size.size > to) return;
            found = from;
            *stop = YES;
        }];
    } else if (offset % size.align || offset + size.size > _size) {
        found = nowhere;
    }
    if (found != nowhere) _live[(__bridge const void *)resource] = {found, size.size};
    os_unfair_lock_unlock(&_lock);
    if (found == nowhere) {
        if (offset != nowhere) logRefusal(  // a full automatic heap is an answer clients expect
            [NSString stringWithFormat:@"a resource of %lu bytes, for which its heap of %lu has no room (at %ld)", size.size, _size, long(offset)]);
        return nowhere;
    }
    resource->_heap = self;
    resource->_heapOffset = found;
    resource->_heapBytes = size.size;
    return found;
}

- (bool)accepts:(MTLResourceOptions)options at:(NSUInteger)offset {
    const MTLResourceOptions storage = MTLResourceStorageModeMask;
    const bool accepted = (options & storage) == (self.resourceOptions & storage) &&
                          self.type == (offset == nowhere ? MTLHeapTypeAutomatic : MTLHeapTypePlacement);
    if (!accepted) logRefusal(@"a resource in a heap of another storage mode or type");
    return accepted;
}

- (id<MTLBuffer>)bufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options at:(NSUInteger)offset {
    if (![self accepts:options at:offset]) return nil;
    AdrenoBuffer *buffer = [[AdrenoBuffer alloc] initInHeapOf:_device memory:_memory length:length options:options];
    const MTLSizeAndAlign size = [_device heapBufferSizeAndAlignWithLength:length options:options];
    const NSUInteger place = [self place:buffer size:size at:offset];
    if (place == nowhere) return nil;
    return [buffer bindAtOffset:place] ? buffer : nil;
}

- (id<MTLTexture>)textureWithDescriptor:(MTLTextureDescriptor *)descriptor at:(NSUInteger)offset {
    if (![self accepts:descriptor.resourceOptions at:offset]) return nil;
    AdrenoTexture *texture = [[AdrenoTexture alloc] initInHeapOf:_device memory:_memory descriptor:descriptor];
    if (!texture) return nil;
    const NSUInteger place = [self place:texture size:texture.imageSize at:offset];
    if (place == nowhere) return nil;
    return [texture bindAtOffset:place] ? texture : nil;
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    return [self bufferWithLength:length options:options at:nowhere];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset {
    return [self bufferWithLength:length options:options at:offset];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (_tileBytes) {
        if (descriptor.storageMode != MTLStorageModePrivate) {
            logRefusal(@"a sparse texture that is not private");
            return nil;
        }
        return [[AdrenoTexture alloc] initInSparseHeap:self device:_device memory:_memory tileBytes:_tileBytes descriptor:descriptor];
    }
    return [self textureWithDescriptor:descriptor at:nowhere];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset {
    return [self textureWithDescriptor:descriptor at:offset];
}

- (id<MTLAccelerationStructure>)structureOfSize:(NSUInteger)bytes at:(NSUInteger)offset {
    const MTLResourceOptions options = self.resourceOptions;
    if (!bytes || ![self accepts:options at:offset]) return nil;
    auto *structure = [[AdrenoAccelerationStructure alloc] initInHeapOf:_device memory:_memory size:bytes options:options];
    const NSUInteger place = [self place:structure size:heapSizeOfStructure(bytes) at:offset];
    if (place == nowhere) return nil;
    return [structure bindAtOffset:place] ? structure : nil;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size { return [self structureOfSize:size at:nowhere]; }
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size offset:(NSUInteger)offset {
    return [self structureOfSize:size at:offset];
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor *)descriptor {
    return [self structureOfSize:sizesOf(descriptor, _device).accelerationStructureSize at:nowhere];
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor *)descriptor offset:(NSUInteger)offset {
    return [self structureOfSize:sizesOf(descriptor, _device).accelerationStructureSize at:offset];
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size resourceIndex:(NSUInteger)index {
    return [self structureOfSize:size at:nowhere];
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size offset:(NSUInteger)offset resourceIndex:(NSUInteger)index {
    return [self structureOfSize:size at:offset];
}

// ---- tiles

// For whoever holds the lock.
- (void)bind:(const std::vector<adreno::TileBinding> &)tiles of:(AdrenoTexture *)texture __attribute__((objc_direct)) {
    if (tiles.empty()) return;
    if (!adreno::bindTiles(_device->_gpu, texture->_image, texture->_sparse->tile, texture->_sparse->tail, tiles))
        logRefusal(@"the kernel did not map tiles of a sparse texture");
}

- (void)map:(bool)mapped tilesOf:(AdrenoTexture *)texture in:(const std::vector<TileRegion> &)regions {
    std::unordered_map<uint64_t, uint32_t> &has = texture->_sparse->tiles;
    std::vector<adreno::TileBinding> changed;
    std::vector<uint32_t> given;
    bool full = false;
    os_unfair_lock_lock(&_lock);
    for (const TileRegion &region : regions) {
        for (adreno::TileBinding &tile : tilesIn(texture, region)) {
            const auto known = has.find(keyOf(tile));
            if (mapped == (known != has.end())) continue;
            if (!mapped) {
                given.push_back(known->second);
                has.erase(known);
            } else if (_freeTiles.empty()) {
                full = true;
                continue;
            } else {
                has[keyOf(tile)] = tile.memory = _freeTiles.back();
                _freeTiles.pop_back();
            }
            changed.push_back(tile);
        }
    }
    [self bind:changed of:texture];
    _freeTiles.insert(_freeTiles.end(), given.begin(), given.end());
    os_unfair_lock_unlock(&_lock);
    if (full) logRefusal(@"more tiles mapped than their sparse heap has");
}

- (void)moveTilesOf:(AdrenoTexture *)source in:(const TileRegion &)old to:(AdrenoTexture *)destination in:(const TileRegion &)now {
    std::vector<adreno::TileBinding> from = tilesIn(source, old), to = tilesIn(destination, now), left, taken;
    if (from.size() != to.size()) return logRefusal(@"a move of mappings to a region of another size");
    os_unfair_lock_lock(&_lock);
    for (size_t i = 0; i < from.size(); i++) {
        const auto known = source->_sparse->tiles.find(keyOf(from[i]));
        if (known == source->_sparse->tiles.end() || destination->_sparse->tiles.contains(keyOf(to[i]))) continue;
        destination->_sparse->tiles[keyOf(to[i])] = to[i].memory = known->second;
        source->_sparse->tiles.erase(keyOf(from[i]));
        left.push_back(from[i]);
        taken.push_back(to[i]);
    }
    [self bind:left of:source];
    [self bind:taken of:destination];
    os_unfair_lock_unlock(&_lock);
}

- (void)vacate:(AdrenoResource *)resource {
    os_unfair_lock_lock(&_lock);
    if (_tileBytes) {
        auto &tiles = ((AdrenoTexture *)resource)->_sparse->tiles;
        for (const auto &[key, tile] : tiles) _freeTiles.push_back(tile);
        tiles.clear();
    }
    _live.erase((__bridge const void *)resource);
    os_unfair_lock_unlock(&_lock);
}

@end
