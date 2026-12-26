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

// A sparse virtual allocation in this kernel can alias pages of only one physical allocation throughout its lifetime.
// Compatible placement heaps therefore share that allocation. It is created on demand, even when a resource precedes
// the first heap, and released as soon as the last range and sparse resource are gone.
@interface AdrenoPlacementPool : AdrenoMemory {
@public
    std::map<NSUInteger, NSUInteger> _ranges;           // byte offset to length, protected by the pool
}
@end
@implementation AdrenoPlacementPool
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
@end

@interface AdrenoPlacementRange : AdrenoMemory
- (instancetype)initIn:(AdrenoPlacementPool *)pool bytes:(NSUInteger)bytes alignment:(NSUInteger)alignment tracked:(bool)tracked;
@end

@implementation AdrenoPlacementRange {
    AdrenoPlacementPool *_pool;
}
- (instancetype)initIn:(AdrenoPlacementPool *)pool bytes:(NSUInteger)bytes alignment:(NSUInteger)alignment tracked:(bool)tracked {
    if (!(self = [super initWithDevice:pool->_device tracked:tracked])) return nil;
    @synchronized(pool) {
        NSUInteger start = 0;
        for (auto [at, size] : pool->_ranges) {
            if (at >= start && bytes <= at - start) break;
            start = alignUp(at + size, alignment);
        }
        if (start > pool->_allocation.bytes || bytes > pool->_allocation.bytes - start) return nil;
        pool->_ranges.emplace(start, bytes);
        _pool = pool;
        _allocation = pool->_allocation;
        _allocation.address += start;
        _allocation.offset = start;
        _allocation.bytes = bytes;
    }
    return self;
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (void)dealloc {
    if (_pool) @synchronized(_pool) { _pool->_ranges.erase(_allocation.offset); }
    _allocation = {};                                  // only the pool owns the VkDeviceMemory
}
@end

@implementation AdrenoHeap {
    AdrenoDevice *__unsafe_unretained _device;
    NSUInteger _size;
    os_unfair_lock _lock;
    std::map<const void *, Range> _live;               // the resources whose range nothing else may take
    NSUInteger _maxPageBytes;                          // of a placement heap compatible with sparse resources
    NSUInteger _tileBytes;                             // zero for a heap that is not sparse
    std::vector<uint32_t> _freeTiles;                  // the next to take is the last
}

+ (AdrenoMemory *)placementMemoryOn:(AdrenoDevice *)device minimum:(NSUInteger)bytes {
    if (!adreno::canBind(device->_gpu) || bytes > device->_gpu->limits.maxBufferBytes) return nil;
    @synchronized(device) {
        AdrenoMemory *pool = device->_placementMemory;
        if (!pool) {
            const NSUInteger capacity = std::max<NSUInteger>(16 << 20, bytes);
            pool = [AdrenoPlacementPool allocate:capacity alignment:262144 options:MTLResourceStorageModePrivate tracked:true device:device];
            device->_placementMemory = pool;
        }
        return pool;
    }
}
- (bool)canMap:(NSUInteger)count tilesOfSize:(NSUInteger)bytes at:(NSUInteger)offset {
    return bytes && bytes <= _maxPageBytes && offset <= _size / bytes && count <= _size / bytes - offset;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLHeapDescriptor *)descriptor {
    if (!(self = [super initWithType:descriptor.type options:descriptor.resourceOptions])) return nil;
    _device = device;
    constexpr NSUInteger page = 16384;                 // Apple's heaps are whole pages: clients make tiny ones and still place a resource in them
    if (descriptor.size > NSUIntegerMax - (page - 1)) return nil;
    _size = alignUp(std::max<NSUInteger>(descriptor.size, 1), page);
    _lock = OS_UNFAIR_LOCK_INIT;
    const MTLResourceOptions options = descriptor.resourceOptions;
    NSUInteger bytes = _size;
    if (descriptor.type == MTLHeapTypePlacement && descriptor.maxCompatiblePlacementSparsePageSize) {
        const MTLSparsePageSize size = descriptor.maxCompatiblePlacementSparsePageSize;
        if (size < MTLSparsePageSize16 || size > MTLSparsePageSize256 || descriptor.storageMode != MTLStorageModePrivate) return nil;
        _maxPageBytes = sparseTileBytes(size);
        auto *pool = (AdrenoPlacementPool *)[AdrenoHeap placementMemoryOn:device minimum:_size];
        if (!pool) return nil;
        _memory = [[AdrenoPlacementRange alloc] initIn:pool bytes:_size alignment:_maxPageBytes tracked:isTracked(options, false)];
        return _memory ? self : nil;
    }
    if (descriptor.type == MTLHeapTypeSparse) {
        if (!adreno::canBind(device->_gpu) || descriptor.storageMode != MTLStorageModePrivate) {
            logRefusal(@"a sparse heap that is not private, or that the kernel has nothing for");
            return nil;
        }
        _tileBytes = sparseTileBytes(descriptor.sparsePageSize);
        if (_size > device->_gpu->limits.maxBufferBytes || _size > NSUIntegerMax - (_tileBytes - 1)) return nil;
        _size = alignUp(_size, _tileBytes);
        if (_size > device->_gpu->limits.maxBufferBytes) return nil;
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
    if (!resource || !size.size || !size.align || size.size > _size) return nowhere;
    os_unfair_lock_lock(&_lock);
    __block NSUInteger found = offset;
    if (offset == nowhere) {
        [self forEachGap:^(NSUInteger from, NSUInteger to, BOOL *stop) {
            from = alignUp(from, size.align);
            if (from > to || size.size > to - from) return;
            found = from;
            *stop = YES;
        }];
    } else if (offset % size.align || offset > _size || size.size > _size - offset) {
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
    if (!length || length > _size || length > _device.maxBufferLength || ![self accepts:options at:offset]) return nil;
    AdrenoBuffer *buffer = [[AdrenoBuffer alloc] initInHeapOf:_device memory:_memory length:length options:options];
    const MTLSizeAndAlign size = [_device heapBufferSizeAndAlignWithLength:length options:options];
    const NSUInteger place = [self place:buffer size:size at:offset];
    if (place == nowhere) return nil;
    return [buffer bindAtOffset:place] ? buffer : nil;
}

- (id<MTLTexture>)textureWithDescriptor:(MTLTextureDescriptor *)descriptor at:(NSUInteger)offset {
    if (descriptor.placementSparsePageSize || ![self accepts:descriptor.resourceOptions at:offset]) return nil;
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
    if (descriptor.placementSparsePageSize) return nil;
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
    if (!bytes || bytes > _size || bytes > _device.maxBufferLength || ![self accepts:options at:offset]) return nil;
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

namespace {

using Tiles = std::vector<adreno::TileBinding>;

// Unlike automatic mappings, a placement mapping can cover only part of the mip tail.
Tiles placementTiles(AdrenoTexture *view, MTLRegion region, NSUInteger level, NSUInteger slice) {
    AdrenoTexture *texture = view.imageOwner;
    const Sparse &sparse = *texture->_sparse;
    if (level >= view->_shape.levels || slice >= view->_shape.slices() || region.origin.z || region.size.depth != 1 ||
        !region.size.width || !region.size.height) return {};
    level += view->_firstLevel;
    slice += view->_firstSlice;
    if (level > sparse.tail.firstLevel) return {};
    if (level == sparse.tail.firstLevel) {
        if (region.origin.y || region.size.height != 1) return {};
        const NSUInteger width = texture.tailSizeInBytes / sparse.placementBytes;
        if (region.origin.x >= width || region.size.width > width - region.origin.x) return {};
        Tiles tiles;
        for (NSUInteger x = region.origin.x; x < region.origin.x + region.size.width; x++)
            tiles.push_back({uint32_t(level), uint32_t(slice), uint32_t(x), 0, adreno::TileBinding::nothing});
        return tiles;
    }
    const auto &format = format::info(texture->_shape.pixelFormat);
    const MTLSize size = texture->_shape.sizeOfLevel(level);
    const NSUInteger w = sparse.tile.width * format.blockWidth, h = sparse.tile.height * format.blockHeight;
    const NSUInteger columns = (size.width + w - 1) / w, rows = (size.height + h - 1) / h;
    if (region.origin.x >= columns || region.size.width > columns - region.origin.x ||
        region.origin.y >= rows || region.size.height > rows - region.origin.y) return {};
    return tilesIn(texture, {region, level, slice});
}

// Both kinds of operation preserve mappings outside the destination region. Keep all the sources alive through the bind.
bool applyPages(AdrenoTexture *texture, Tiles &tiles, std::vector<PlacementPage> &pages) {
    Sparse &sparse = *texture->_sparse;
    for (size_t i = 0; i < tiles.size(); i++)
        if (pages[i].heap) tiles[i].memory = pages[i].index;
    const auto apply = [&] { return adreno::bindTiles(texture->_device->_gpu, texture->_image, sparse.tile, sparse.tail, tiles); };
    if (!apply()) {
        // A bind may have finished only part of a tile. Restore every tile before releasing the new backing.
        for (auto &tile : tiles) {
            const auto old = sparse.mappings.find(keyOf(tile));
            tile.memory = old == sparse.mappings.end() ? adreno::TileBinding::nothing : old->second.index;
        }
        if (!apply()) sparse.uncertain = std::move(pages);
        logRefusal(sparse.uncertain.empty() ? @"sparse texture mapping rolled back" : @"could not restore sparse texture mappings");
        return false;
    }
    for (size_t i = 0; i < tiles.size(); i++) {
        if (pages[i].heap) sparse.mappings[keyOf(tiles[i])] = pages[i];
        else sparse.mappings.erase(keyOf(tiles[i]));
    }
    return true;
}

}  // namespace

@implementation AdrenoTexture (Placement)

- (void)updateMappings:(const MTL4UpdateSparseTextureMappingOperation *)operations count:(NSUInteger)count heap:(AdrenoHeap *)heap {
    AdrenoTexture *texture = self.imageOwner;
    if (!texture->_sparse || !texture->_sparse->placementBytes) return logRefusal(@"expected a placement sparse texture");
    const NSUInteger bytes = texture->_sparse->placementBytes;
    @synchronized(texture->_memory) {
        if (!texture->_sparse->uncertain.empty()) return logRefusal(@"unknown mappings of a sparse texture");
        for (NSUInteger i = 0; i < count; i++) {
            const auto &op = operations[i];
            Tiles tiles = placementTiles(self, op.textureRegion, op.textureLevel, op.textureSlice);
            if (tiles.empty()) return logRefusal(@"region outside a placement sparse texture");
            std::vector<PlacementPage> pages(tiles.size());
            if (op.mode == MTLSparseTextureMappingModeMap) {
                if (!heap || texture->_memory->_allocation.memory != heap->_memory->_allocation.memory ||
                    ![heap canMap:tiles.size() tilesOfSize:bytes at:op.heapOffset]) return logRefusal(@"incompatible placement heap or tile range");
                const NSUInteger start = heap->_memory->_allocation.offset / bytes + op.heapOffset;
                for (size_t j = 0; j < tiles.size(); j++) pages[j] = {heap, uint32_t(start + j)};
            } else if (op.mode != MTLSparseTextureMappingModeUnmap) return logRefusal(@"unknown placement mapping mode");
            if (!applyPages(texture, tiles, pages)) return;
        }
    }
}

- (void)copyMappingsFrom:(AdrenoTexture *)source operations:(const MTL4CopySparseTextureMappingOperation *)operations count:(NSUInteger)count {
    AdrenoTexture *from = source.imageOwner, *to = self.imageOwner;
    if (!from || !from->_sparse || !to->_sparse || !from->_sparse->placementBytes || from->_memory != to->_memory ||
        from->_sparse->placementBytes != to->_sparse->placementBytes) return logRefusal(@"incompatible placement sparse textures");
    @synchronized(to->_memory) {
        if (!from->_sparse->uncertain.empty() || !to->_sparse->uncertain.empty()) return logRefusal(@"unknown mappings of a sparse texture");
        for (NSUInteger i = 0; i < count; i++) {
            const auto &op = operations[i];
            const Tiles src = placementTiles(source, op.sourceRegion, op.sourceLevel, op.sourceSlice);
            Tiles dst = placementTiles(self, {op.destinationOrigin, op.sourceRegion.size}, op.destinationLevel, op.destinationSlice);
            if (src.empty() || src.size() != dst.size()) return logRefusal(@"copy outside a placement sparse texture");
            // Take a snapshot before replacing any destinations, even if two views share an image.
            std::vector<PlacementPage> pages(src.size());
            const auto &mappings = from->_sparse->mappings;
            for (size_t j = 0; j < src.size(); j++) {
                auto known = mappings.find(keyOf(src[j]));
                if (known != mappings.end()) pages[j] = known->second;
            }
            if (!applyPages(to, dst, pages)) return;
        }
    }
}

@end
