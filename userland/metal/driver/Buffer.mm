// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Buffer.h"
#import "Heap.h"
#import "Texture.h"
#import "Tensor.h"

#include <memory>
#include <vector>

namespace {

constexpr VkBufferUsageFlags everyUsage =
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

// Each mapped tile retains its placement heap. A copied mapping owns its reference even after the source is unmapped.
struct BufferPages {
    const MTLSparsePageSize size;
    const NSUInteger bytes;
    std::vector<PlacementPage> table;
    std::vector<PlacementPage> uncertain;              // after a failed rollback, keep both sets of heaps until destruction
    NSUInteger mapped = 0;

    BufferPages(MTLSparsePageSize size, NSUInteger length) : size(size), bytes(sparseTileBytes(size)), table((length - 1) / bytes + 1) {}

    bool contains(NSRange range) const {
        return range.location <= table.size() && range.length <= table.size() - range.location;
    }

    // Snapshot before applying changes, including when a buffer copies between overlapping ranges of itself.
    template <typename Lookup>
    bool bind(VkBuffer buffer, NSRange range, Lookup pageAt) {
        std::vector<PlacementPage> pages(range.length);
        std::vector<uint32_t> tiles(range.length);
        for (NSUInteger i = 0; i < range.length; i++) {
            pages[i] = pageAt(i);
            tiles[i] = pages[i].heap ? pages[i].index : adreno::TileBinding::nothing;
        }
        const auto apply = [&] { return adreno::bindBufferTiles(buffer, uint32_t(bytes), uint32_t(range.location), tiles) == range.length; };
        if (!apply()) {
            // Even the refused batch may have changed some GPU pages. Restore the whole operation from the unchanged table.
            for (NSUInteger i = 0; i < range.length; i++) {
                const PlacementPage &old = table[range.location + i];
                tiles[i] = old.heap ? old.index : adreno::TileBinding::nothing;
            }
            if (!apply()) uncertain = std::move(pages);
            logRefusal(uncertain.empty() ? @"sparse buffer mapping rolled back" : @"could not restore sparse buffer mappings");
            return false;
        }
        for (NSUInteger i = 0; i < range.length; i++) {
            PlacementPage &old = table[range.location + i];
            if (old.heap) --mapped;
            if (pages[i].heap) ++mapped;
            old = std::move(pages[i]);
        }
        return true;
    }
};

}  // namespace

@implementation AdrenoBuffer {
    std::unique_ptr<BufferPages> _pages;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device length:(NSUInteger)length options:(MTLResourceOptions)options {
    if (!length || length > device->_gpu->limits.maxBufferBytes) {
        logRefusal([NSString stringWithFormat:@"a buffer of %lu bytes", length]);
        return nil;
    }
    AdrenoMemory *memory = [AdrenoMemory allocate:length
                                        alignment:bufferAlignment
                                          options:options
                                          tracked:isTracked(options)
                                           device:device];
    if (!memory) return nil;
    self = [self initInHeapOf:device memory:memory length:length options:options];
    return [self bindAtOffset:0] ? self : nil;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                         length:(NSUInteger)length
                        options:(MTLResourceOptions)options
        placementSparsePageSize:(MTLSparsePageSize)pageSize {
    if (!length || length > device->_gpu->limits.maxBufferBytes || storageMode(options) != MTLStorageModePrivate ||
        pageSize < MTLSparsePageSize16 || pageSize > MTLSparsePageSize256) {
        logRefusal(@"an invalid length, storage mode or page size for a sparse buffer");
        return nil;
    }
    AdrenoMemory *pool = [AdrenoHeap placementMemoryOn:device minimum:0];
    if (!pool || !(self = [self initInHeapOf:device memory:pool length:length options:options])) return nil;
    const VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = length, .usage = everyUsage};
    if (adreno::makeSparseBuffer(device->_gpu, info, pool->_allocation, &_buffer) != VK_SUCCESS) return nil;
    const VkBufferDeviceAddressInfo address = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = _buffer};
    _address = vkGetBufferDeviceAddress(device->_gpu->handle, &address);
    if (!_address) return nil;
    _pages = std::make_unique<BufferPages>(pageSize, length);
    return self;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                         bytes:(void *)bytes
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   deallocator:(void (^)(void *, NSUInteger))deallocator {
    const MTLStorageMode storage = storageMode(options);
    if (!length || (storage != MTLStorageModeShared && storage != storageModeManaged)) {
        logRefusal([NSString stringWithFormat:@"a buffer over %lu bytes, storage mode %lu", length, storage]);
        return nil;
    }
    AdrenoMemory *memory = [AdrenoMemory importBytes:bytes
                                              length:length
                                             tracked:isTracked(options)
                                         deallocator:deallocator
                                              device:device];
    if (!memory) return nil;
    self = [self initInHeapOf:device memory:memory length:length options:options];
    return [self bindAtOffset:0] ? self : nil;
}

- (instancetype)initWithSurface:(AdrenoMemory *)surface {
    self = [self initInHeapOf:surface->_device
                       memory:surface
                       length:IOSurfaceGetAllocSize(surface->_surface)
                      options:MTLResourceStorageModeShared];
    return [self bindAtOffset:0] ? self : nil;
}

- (instancetype)initInHeapOf:(AdrenoDevice *)device memory:(AdrenoMemory *)memory length:(NSUInteger)length options:(MTLResourceOptions)options {
    if ((self = [super initWithDevice:device memory:memory options:options])) _length = length;
    return self;
}

// It is never bound, so that Turnip has it start at address zero. Its 4096 bytes are for the hazards, which ask for a memory.
+ (instancetype)everywhereOn:(AdrenoDevice *)device {
    constexpr VkDeviceSize all = VkDeviceSize(1) << 48;
    constexpr MTLResourceOptions options = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    AdrenoMemory *memory = [AdrenoMemory allocate:4096 alignment:4096 options:options tracked:false device:device];
    AdrenoBuffer *buffer = memory ? [[self alloc] initInHeapOf:device memory:memory length:all options:options] : nil;
    const VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = all, .usage = everyUsage};
    return buffer && vkCreateBuffer(device->_gpu->handle, &info, nullptr, &buffer->_buffer) == VK_SUCCESS ? buffer : nil;
}

- (bool)bindAtOffset:(NSUInteger)offset {
    _memoryOffset = _memory->_allocation.offset + offset;
    _address = _memory->_allocation.address + offset;
    const VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = _length,
        .usage = everyUsage,
    };
    return vkCreateBuffer(_device->_gpu->handle, &info, nullptr, &_buffer) == VK_SUCCESS &&
           vkBindBufferMemory(_device->_gpu->handle, _buffer, _memory->_allocation.memory, _memoryOffset) == VK_SUCCESS;
}

- (void)dealloc {
    if (_buffer) vkDestroyBuffer(_device->_gpu->handle, _buffer, nullptr);
    [(AdrenoHeap *)_heap vacate:self];
}

- (NSUInteger)length { return _length; }
- (uint64_t)gpuAddress { return _address; }
- (IOSurfaceRef)_aneIOSurface { return self.iosurface; }

- (void *)contents {
    if (_pages) return nullptr;
    char *contents = static_cast<char *>(_memory->_allocation.contents);
    return contents ? contents + _heapOffset : nullptr;
}

- (void)didModifyRange:(NSRange)range {}               // the CPU and the GPU share the memory

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow {
    // A linear texture binds the backing allocation at one offset. Sparse ranges have no such offset.
    if (_pages) {
        logRefusal(@"a texture over a placement sparse buffer");
        return nil;
    }
    return [[AdrenoTexture alloc] initWithBuffer:self descriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage {
    return [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];      // of one image
}

- (void)addDebugMarker:(NSString *)marker range:(NSRange)range {}
- (void)removeAllDebugMarkers {}

- (id<MTLBuffer>)newRemoteBufferViewForDevice:(id<MTLDevice>)device { return nil; }      // there is no other device
- (id<MTLBuffer>)remoteStorageBuffer { return nil; }

// ---- placement sparse buffers

- (MTLBufferSparseTier)sparseBufferTier { return _pages ? MTLBufferSparseTier1 : MTLBufferSparseTierNone; }
- (BOOL)isSparse { return _pages != nullptr; }
- (MTLSparsePageSize)placementSparsePageSize { return _pages ? _pages->size : MTLSparsePageSize(0); }
- (NSUInteger)allocatedSize {
    if (!_pages) return [super allocatedSize];
    @synchronized(_memory) { return _pages->mapped * _pages->bytes; }
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return _pages ? MTLPurgeableStateNonVolatile : [super setPurgeableState:state];
}

// Queue operations run after earlier GPU work. Other queues can update either buffer, so the shared pool guards both tables.
- (void)updateMappings:(const MTL4UpdateSparseBufferMappingOperation *)operations count:(NSUInteger)count heap:(AdrenoHeap *)heap {
    if (!_pages) return logRefusal(@"a mapping of a buffer that is not sparse");
    @synchronized(_memory) {
        if (!_pages->uncertain.empty()) return logRefusal(@"unknown mappings of a sparse buffer");
        for (NSUInteger i = 0; i < count; i++) {
            const auto &op = operations[i];
            const bool map = op.mode == MTLSparseTextureMappingModeMap;
            const NSRange range = op.bufferRange;
            if (!_pages->contains(range) || (!map && op.mode != MTLSparseTextureMappingModeUnmap) ||
                (map && (![heap canMap:range.length tilesOfSize:_pages->bytes at:op.heapOffset] ||
                         heap->_memory->_allocation.memory != _memory->_allocation.memory))) {
                logRefusal(@"a mapping outside a sparse buffer or its placement heap");
                continue;
            }
            const NSUInteger first = map ? heap->_memory->_allocation.offset / _pages->bytes + op.heapOffset : 0;
            const auto pageAt = [&](NSUInteger j) { return map ? PlacementPage{heap, uint32_t(first + j)} : PlacementPage{}; };
            if (!_pages->bind(_buffer, range, pageAt)) return;
        }
    }
}
- (void)copyMappingsFrom:(AdrenoBuffer *)source operations:(const MTL4CopySparseBufferMappingOperation *)operations count:(NSUInteger)count {
    if (!_pages || !source || !source->_pages || _memory != source->_memory || _pages->bytes != source->_pages->bytes)
        return logRefusal(@"a copy between incompatible sparse buffers");
    @synchronized(_memory) {
        if (!_pages->uncertain.empty() || !source->_pages->uncertain.empty()) return logRefusal(@"unknown mappings of a sparse buffer");
        for (NSUInteger i = 0; i < count; i++) {
            const NSRange from = operations[i].sourceRange, to = NSMakeRange(operations[i].destinationOffset, from.length);
            if (!source->_pages->contains(from) || !_pages->contains(to)) {
                logRefusal(@"a copy of mappings outside a sparse buffer");
                continue;
            }
            if (!_pages->bind(_buffer, to, [&](NSUInteger j) { return source->_pages->table[from.location + j]; })) return;
        }
    }
}

REFUSED_OBJECT(newTiledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow)
- (id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor offset:(NSUInteger)offset error:(NSError **)error {
    return [[AdrenoTensor alloc] initWithDevice:_device descriptor:descriptor buffer:self offset:offset attachments:nil error:error];
}

@end
