// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Memory.h"

#include <vector>

NS_ASSUME_NONNULL_BEGIN

@class AdrenoTexture, AdrenoHeap;

// A copied mapping keeps the placement heap (and its range of the backing allocation) alive on its own.
struct PlacementPage {
    AdrenoHeap *heap;
    uint32_t index;                                    // in units of the mapped resource's page size
};

// Tiles of a texture, within one level and one slice of its image.
struct TileRegion {
    MTLRegion region;
    NSUInteger level, slice;
};
NSUInteger sparseTileBytes(MTLSparsePageSize);

// One allocation that buffers and textures are placed in, by the heap or by its client.
// The memory of a sparse heap is tiles, which its textures get and give back one by one.
@interface AdrenoHeap : _MTLHeap <MTLHeapSPI> {
@public
    AdrenoMemory *_memory;
    std::atomic<uint64_t> _retainer;                   // as in AdrenoResource
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLHeapDescriptor *)descriptor;

// One backing allocation per sparse address space on this kernel. Placement heaps take disjoint ranges of it.
+ (nullable AdrenoMemory *)placementMemoryOn:(AdrenoDevice *)device minimum:(NSUInteger)bytes;
- (bool)canMap:(NSUInteger)count tilesOfSize:(NSUInteger)bytes at:(NSUInteger)offset;

- (void)map:(bool)mapped tilesOf:(AdrenoTexture *)texture in:(const std::vector<TileRegion> &)regions;    // at once
// Of the same sizes. A tile moves where there is none.
- (void)moveTilesOf:(AdrenoTexture *)source in:(const TileRegion &)old to:(AdrenoTexture *)destination in:(const TileRegion &)now;

- (void)vacate:(AdrenoResource *)resource;             // others may have its place from here on
@end

NS_ASSUME_NONNULL_END
