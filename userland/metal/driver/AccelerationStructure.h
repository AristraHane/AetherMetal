// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Buffer.h"

#include <vector>

NS_ASSUME_NONNULL_BEGIN

// A data-only refit must preserve the order and intersection functions of the existing geometries.
struct PrimitiveGroup {
    VkGeometryTypeKHR type;
    uint32_t count, tableOffset;
};

// Turnip's own structure, at the start of its memory: a shader takes its address as it takes a buffer's.
@interface AdrenoAccelerationStructure : AdrenoResource <MTLAccelerationStructureSPI> {
@public
    VkAccelerationStructureKHR _structure;
    VkBuffer _buffer;                                  // over its memory
    uint64_t _address;
    NSUInteger _bytes, _refitBytes;                    // the reservation can exceed the extent of live nodes
    // Of what it holds once the commands encoded so far have run:
    bool _isOfInstances;
    bool _gpuGroups;                                  // geometry count and table offsets are in a restored BVH
    std::vector<PrimitiveGroup> _groups;
    AdrenoBuffer *_Nullable _side;                     // its shader::GeometrySide array and the primitives' data
    NSArray *_Nullable _instanced;                     // the structures in it, whose memory its own points to
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device size:(NSUInteger)size;
- (nullable instancetype)initOverBuffer:(AdrenoBuffer *)buffer offset:(NSUInteger)offset;

// One that gets its place in a heap from bindAtOffset:.
- (instancetype)initInHeapOf:(AdrenoDevice *)device memory:(AdrenoMemory *)memory size:(NSUInteger)size options:(MTLResourceOptions)options;
- (bool)bindAtOffset:(NSUInteger)offset;
@end

// What a descriptor asks to build, in Vulkan's words.
struct Blueprint {
    Blueprint(MTLAccelerationStructureDescriptor *descriptor, AdrenoDevice *device,
              MTLAccelerationStructureRefitOptions updates = MTLAccelerationStructureRefitOptionVertexData |
                                                              MTLAccelerationStructureRefitOptionPerPrimitiveData);

    NSString *_Nullable problem = nil;                 // why it can be neither built nor measured
    NSString *_Nullable missing = nil;                 // what it cannot be built without; its sizes need no buffers

    VkAccelerationStructureTypeKHR type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    VkBuildAccelerationStructureFlagsKHR flags = 0;
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<uint32_t> counts;                      // the primitives of each, or the instances
    std::vector<AdrenoBuffer *> inputs;

    struct PrimitiveData { AdrenoBuffer *_Nullable buffer; NSUInteger offset, bytes; };
    std::vector<shader::GeometrySide> sides;           // of each geometry, but for the address of its data
    std::vector<PrimitiveData> data;
    std::vector<uint64_t> columnMatrices;              // addresses of transformations that Vulkan wants the other way round, or 0

    adreno::InstanceRows rows = {};                    // but for the addresses in the encoder's memory
    bool identified = false;                           // the rows have the structures' gpuResourceIDs, not places in this:
    NSArray *_Nullable instanced = nil;

    bool isOfInstances() const { return type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR; }
    VkAccelerationStructureBuildGeometryInfoKHR info() const;

    // The scratch memory is Vulkan's, aligned, and then the instances as Vulkan has them.
    static constexpr NSUInteger scratchAlignment = 128;
    struct Sizes { NSUInteger structure, scratch, instances; };
    Sizes sizes(AdrenoDevice *device) const;

private:
    uint64_t address(id<MTLBuffer> _Nullable buffer, NSUInteger offset);
    void read(MTLPrimitiveAccelerationStructureDescriptor *descriptor, MTLAccelerationStructureRefitOptions updates);
    void read(MTLAccelerationStructureTriangleGeometryDescriptor *triangles, VkAccelerationStructureGeometryKHR &geometry);
    void read(MTLAccelerationStructureBoundingBoxGeometryDescriptor *boxes, VkAccelerationStructureGeometryKHR &geometry);
    void readInstances(MTLAccelerationStructureInstanceDescriptorType type, id<MTLBuffer> _Nullable buffer, NSUInteger offset, NSUInteger stride,
                       NSUInteger count, MTLMatrixLayout layout);
};

MTLAccelerationStructureSizes sizesOf(MTLAccelerationStructureDescriptor *descriptor, AdrenoDevice *device);
MTLSizeAndAlign heapSizeOfStructure(NSUInteger size);

NS_ASSUME_NONNULL_END
