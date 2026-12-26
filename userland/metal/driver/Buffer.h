// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Memory.h"

NS_ASSUME_NONNULL_BEGIN

@class AdrenoHeap;

constexpr NSUInteger bufferAlignment = 256;            // any texel buffer or linear texture fits at offset zero

@interface AdrenoBuffer : AdrenoResource <MTLBufferSPI> {
@public
    VkBuffer _buffer;
    uint64_t _address;
    NSUInteger _length;
    VkDeviceSize _memoryOffset;                        // of its first byte in the VkDeviceMemory
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device length:(NSUInteger)length options:(MTLResourceOptions)options;
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                                  bytes:(void *)bytes
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable instancetype)initWithSurface:(AdrenoMemory *)surface;

// Placement sparse buffers reserve addresses first. Queue operations assign them tiles of placement heaps.
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                                  length:(NSUInteger)length
                                 options:(MTLResourceOptions)options
                 placementSparsePageSize:(MTLSparsePageSize)pageSize;
- (void)updateMappings:(const MTL4UpdateSparseBufferMappingOperation *)operations count:(NSUInteger)count heap:(nullable AdrenoHeap *)heap;
- (void)copyMappingsFrom:(AdrenoBuffer *)source operations:(const MTL4CopySparseBufferMappingOperation *)operations count:(NSUInteger)count;

// A buffer that gets its place in a heap from bindAtOffset:.
- (instancetype)initInHeapOf:(AdrenoDevice *)device memory:(AdrenoMemory *)memory length:(NSUInteger)length options:(MTLResourceOptions)options;
- (bool)bindAtOffset:(NSUInteger)offset;

// All of the GPU's memory as one buffer, in which an offset is an address. It is only good for what takes a buffer and an offset.
+ (nullable instancetype)everywhereOn:(AdrenoDevice *)device;
@end

NS_ASSUME_NONNULL_END
