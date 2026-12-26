// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "AccelerationStructure.h"
#import "Heap.h"

#include <algorithm>

namespace {

constexpr NSUInteger alignUp(NSUInteger value, NSUInteger alignment) { return (value + alignment - 1) / alignment * alignment; }
constexpr NSUInteger mostInstances = 1 << 24, mostPrimitives = 1 << 29;                    // of Vulkan's structures

// The vertices that Mesa's build can fetch, see load_vertices in its vk_bvh_helpers.h; zero for any other.
uint32_t vertexBytes(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
    case VK_FORMAT_R32G32B32_SFLOAT: return 12;
    case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UNORM: return 8;
    case VK_FORMAT_R16G16B16_SFLOAT: return 6;
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return 4;
    case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UNORM: return 2;
    default: return 0;
    }
}

// A Metal 4 range names GPU memory directly. Its offset into the device-wide buffer is its address.
// Check the supplied extent here, while we still have it. Size queries can omit all the buffers.
struct Ranges {
    AdrenoBuffer *all;
    MTLAccelerationStructureRefitOptions updates;
    bool shortInput = false;

    AdrenoBuffer *buffer(MTL4BufferRange range, NSUInteger count, NSUInteger bytes, NSUInteger stride = 0) {
        if (!range.bufferAddress) return nil;
        if (count && bytes) {
            const uint64_t limit = std::min<uint64_t>(range.length, all->_length - std::min<uint64_t>(all->_length, range.bufferAddress));
            if (limit < bytes || (count - 1) > (limit - bytes) / (stride ?: bytes)) shortInput = true;
        }
        return all;
    }
};

MTLAccelerationStructureGeometryDescriptor *geometryOf(MTL4AccelerationStructureGeometryDescriptor *source, Ranges &ranges) {
    MTLAccelerationStructureGeometryDescriptor *geometry;
    NSUInteger count;
    if ([source isKindOfClass:MTL4AccelerationStructureTriangleGeometryDescriptor.class]) {
        auto *in = (MTL4AccelerationStructureTriangleGeometryDescriptor *)source;
        auto *out = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        count = out.triangleCount = in.triangleCount;
        out.vertexFormat = in.vertexFormat;
        out.vertexStride = in.vertexStride;
        out.indexType = in.indexType;
        const NSUInteger vertices = ranges.updates & MTLAccelerationStructureRefitOptionVertexData ? 3 * std::min(count, mostPrimitives) : 0;
        const auto format = format::vertex(MTLVertexFormat(in.vertexFormat ?: MTLAttributeFormatFloat3), true);
        out.indexBuffer = ranges.buffer(in.indexBuffer, vertices, in.indexType == MTLIndexTypeUInt16 ? 2 : 4);
        out.indexBufferOffset = in.indexBuffer.bufferAddress;
        out.vertexBuffer = ranges.buffer(in.vertexBuffer, out.indexBuffer && vertices ? 1 : vertices, vertexBytes(format), in.vertexStride);
        out.vertexBufferOffset = in.vertexBuffer.bufferAddress;
        out.transformationMatrixBuffer = ranges.buffer(in.transformationMatrixBuffer, vertices ? 1 : 0, sizeof(MTLPackedFloat4x3));
        out.transformationMatrixBufferOffset = in.transformationMatrixBuffer.bufferAddress;
        out.transformationMatrixLayout = in.transformationMatrixLayout;
        geometry = out;
    } else if ([source isKindOfClass:MTL4AccelerationStructureBoundingBoxGeometryDescriptor.class]) {
        auto *in = (MTL4AccelerationStructureBoundingBoxGeometryDescriptor *)source;
        auto *out = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
        count = out.boundingBoxCount = in.boundingBoxCount;
        out.boundingBoxStride = in.boundingBoxStride;
        out.boundingBoxBuffer = ranges.buffer(in.boundingBoxBuffer, ranges.updates & MTLAccelerationStructureRefitOptionVertexData ? count : 0, sizeof(MTLAxisAlignedBoundingBox), in.boundingBoxStride);
        out.boundingBoxBufferOffset = in.boundingBoxBuffer.bufferAddress;
        geometry = out;
    } else return nil;
    geometry.intersectionFunctionTableOffset = source.intersectionFunctionTableOffset;
    geometry.opaque = source.opaque;
    geometry.allowDuplicateIntersectionFunctionInvocation = source.allowDuplicateIntersectionFunctionInvocation;
    geometry.primitiveDataStride = source.primitiveDataStride;
    geometry.primitiveDataElementSize = source.primitiveDataElementSize;
    if (ranges.updates & MTLAccelerationStructureRefitOptionPerPrimitiveData)
        geometry.primitiveDataBuffer = ranges.buffer(source.primitiveDataBuffer, count, source.primitiveDataElementSize, source.primitiveDataStride);
    geometry.primitiveDataBufferOffset = source.primitiveDataBuffer.bufferAddress;
    return geometry;
}

// Instance rows in Metal 4 always hold resource IDs, including when their count is known at encode time.
template <typename Input, typename Output>
bool readInstances4(Input *in, Output *out, NSUInteger count, Ranges &ranges) {
    if (in.instanceDescriptorType != MTLAccelerationStructureInstanceDescriptorTypeIndirect) return false;
    out.instanceDescriptorType = in.instanceDescriptorType;
    out.instanceDescriptorStride = in.instanceDescriptorStride;
    out.instanceTransformationMatrixLayout = in.instanceTransformationMatrixLayout;
    out.instanceDescriptorBuffer = ranges.buffer(in.instanceDescriptorBuffer, count, sizeof(MTLIndirectAccelerationStructureInstanceDescriptor),
                                                 in.instanceDescriptorStride);
    out.instanceDescriptorBufferOffset = in.instanceDescriptorBuffer.bufferAddress;
    return true;
}

MTLAccelerationStructureDescriptor *descriptorOf(MTL4AccelerationStructureDescriptor *source, Ranges &ranges) {
    MTLAccelerationStructureDescriptor *descriptor;
    if ([source isKindOfClass:MTL4PrimitiveAccelerationStructureDescriptor.class]) {
        auto *in = (MTL4PrimitiveAccelerationStructureDescriptor *)source;
        auto *out = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        auto *geometries = [NSMutableArray arrayWithCapacity:in.geometryDescriptors.count];
        for (MTL4AccelerationStructureGeometryDescriptor *geometry in in.geometryDescriptors) {
            auto *one = geometryOf(geometry, ranges);
            if (!one) return nil;
            [geometries addObject:one];
        }
        out.geometryDescriptors = geometries;
        out.motionKeyframeCount = in.motionKeyframeCount;
        descriptor = out;
    } else if ([source isKindOfClass:MTL4InstanceAccelerationStructureDescriptor.class]) {
        auto *in = (MTL4InstanceAccelerationStructureDescriptor *)source;
        auto *out = [MTLInstanceAccelerationStructureDescriptor descriptor];
        if (in.motionTransformCount || !readInstances4(in, out, in.instanceCount, ranges)) return nil;
        out.instanceCount = in.instanceCount;
        descriptor = out;
    } else if ([source isKindOfClass:MTL4IndirectInstanceAccelerationStructureDescriptor.class]) {
        auto *in = (MTL4IndirectInstanceAccelerationStructureDescriptor *)source;
        auto *out = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
        if (in.maxMotionTransformCount || !readInstances4(in, out, in.maxInstanceCount, ranges)) return nil;
        out.maxInstanceCount = in.maxInstanceCount;
        out.instanceCountBuffer = ranges.buffer(in.instanceCountBuffer, 1, sizeof(uint32_t));
        out.instanceCountBufferOffset = in.instanceCountBuffer.bufferAddress;
        descriptor = out;
    } else return nil;
    descriptor.usage = source.usage;
    return descriptor;
}

static_assert(offsetof(MTLAccelerationStructureInstanceDescriptor, options) == 4 * adreno::instanceOptions &&
              offsetof(MTLAccelerationStructureInstanceDescriptor, mask) == 4 * adreno::instanceMask &&
              offsetof(MTLAccelerationStructureInstanceDescriptor, intersectionFunctionTableOffset) == 4 * adreno::instanceTableOffset &&
              offsetof(MTLAccelerationStructureInstanceDescriptor, accelerationStructureIndex) == 4 * adreno::instanceStructure);
static_assert(offsetof(MTLAccelerationStructureUserIDInstanceDescriptor, options) == 4 * adreno::instanceOptions &&
              offsetof(MTLAccelerationStructureUserIDInstanceDescriptor, mask) == 4 * adreno::instanceMask &&
              offsetof(MTLAccelerationStructureUserIDInstanceDescriptor, intersectionFunctionTableOffset) == 4 * adreno::instanceTableOffset &&
              offsetof(MTLAccelerationStructureUserIDInstanceDescriptor, accelerationStructureIndex) == 4 * adreno::instanceStructure);
static_assert(offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, options) == 4 * adreno::instanceOptions &&
              offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, mask) == 4 * adreno::instanceMask &&
              offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, intersectionFunctionTableOffset) == 4 * adreno::instanceTableOffset &&
              offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, accelerationStructureID) == 4 * adreno::indirectInstanceStructure);
static_assert(sizeof(MTLAxisAlignedBoundingBox) == sizeof(VkAabbPositionsKHR) && sizeof(MTLPackedFloat4x3) == sizeof(VkTransformMatrixKHR));

}  // namespace

@implementation AdrenoAccelerationStructure {
    AdrenoBuffer *_backing;                            // the client's, whose memory this is
    NSUInteger _backingOffset;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device size:(NSUInteger)size {
    if (!size || size > device->_gpu->limits.maxBufferBytes) {
        logRefusal([NSString stringWithFormat:@"an acceleration structure of %lu bytes", size]);
        return nil;
    }
    AdrenoMemory *memory = [AdrenoMemory allocate:alignUp(size, bufferAlignment)
                                        alignment:bufferAlignment
                                          options:MTLResourceStorageModePrivate
                                          tracked:true
                                           device:device];
    if (!memory) return nil;
    self = [self initInHeapOf:device memory:memory size:size options:MTLResourceStorageModePrivate];
    return [self bindAtOffset:0] ? self : nil;
}

- (instancetype)initOverBuffer:(AdrenoBuffer *)buffer offset:(NSUInteger)offset {
    if (![(id)buffer isKindOfClass:AdrenoBuffer.class] || offset >= buffer->_length || (buffer->_address + offset) % Blueprint::scratchAlignment) {
        logRefusal(@"an acceleration structure at this place of a buffer");
        return nil;
    }
    self = [self initInHeapOf:buffer->_device memory:buffer->_memory size:buffer->_length - offset options:buffer->_options];
    _backing = buffer;
    _backingOffset = offset;
    return [self bindAtOffset:buffer->_memoryOffset - buffer->_memory->_allocation.offset + offset] ? self : nil;
}

- (instancetype)initInHeapOf:(AdrenoDevice *)device memory:(AdrenoMemory *)memory size:(NSUInteger)size options:(MTLResourceOptions)options {
    if ((self = [super initWithDevice:device memory:memory options:options])) _bytes = size;
    return self;
}

- (bool)bindAtOffset:(NSUInteger)offset {
    const VkDevice device = _device->_gpu->handle;
    const adreno::Allocation &memory = _memory->_allocation;
    _address = memory.address + offset;
    const VkBufferCreateInfo buffer = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = _bytes,
        .usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    if (vkCreateBuffer(device, &buffer, nullptr, &_buffer) != VK_SUCCESS ||
        vkBindBufferMemory(device, _buffer, memory.memory, memory.offset + offset) != VK_SUCCESS)
        return false;
    const VkAccelerationStructureCreateInfoKHR structure = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = _buffer,
        .size = _bytes,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR,
    };
    return vkCreateAccelerationStructureKHR(device, &structure, nullptr, &_structure) == VK_SUCCESS;
}

- (void)dealloc {
    if (_structure) vkDestroyAccelerationStructureKHR(_device->_gpu->handle, _structure, nullptr);
    if (_buffer) vkDestroyBuffer(_device->_gpu->handle, _buffer, nullptr);
    [(AdrenoHeap *)_heap vacate:self];
}

- (NSUInteger)size { return _bytes; }
- (MTLResourceID)gpuResourceID { return {_address}; }
- (uint64_t)gpuHandle { return _address; }
- (uint64_t)uniqueIdentifier { return _address; }
- (NSUInteger)resourceIndex { return _address; }
- (uint64_t)accelerationStructureUniqueIdentifier { return _address; }
- (id<MTLBuffer>)buffer { return _backing; }
- (NSUInteger)bufferOffset { return _backingOffset; }

@end

// ---- what is to be built

uint64_t Blueprint::address(id<MTLBuffer> buffer, NSUInteger offset) {
    if (!buffer) return 0;
    if (![(id)buffer isKindOfClass:AdrenoBuffer.class]) {
        missing = @"an acceleration structure from another device's buffer";
        return 0;
    }
    AdrenoBuffer *input = (AdrenoBuffer *)buffer;
    if (std::ranges::find(inputs, input) == inputs.end()) inputs.push_back(input);
    return input->_address + offset;
}

Blueprint::Blueprint(MTLAccelerationStructureDescriptor *descriptor, AdrenoDevice *device, MTLAccelerationStructureRefitOptions updates) {
    if ([descriptor isKindOfClass:MTL4AccelerationStructureDescriptor.class]) {
        [device prepareMetal4];
        Ranges ranges{device->_everywhere, updates};
        if (!ranges.all) {
            problem = @"no memory for Metal 4 acceleration structure inputs";
            return;
        }
        descriptor = descriptorOf((MTL4AccelerationStructureDescriptor *)descriptor, ranges);
        if (!descriptor) {
            problem = @"a Metal 4 acceleration structure other than static triangles, boxes or instances";
            return;
        }
        if (ranges.shortInput) missing = @"an acceleration structure input outside of its buffer range";
    }
    const MTLAccelerationStructureUsage usage = descriptor.usage;
    // Turnip refits by building again. That would not fit in memory that only had to hold a compacted structure, so one that is to be
    // refitted says that it does not get any smaller.
    flags = usage & MTLAccelerationStructureUsageRefit ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
                                                       : VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    if (usage & MTLAccelerationStructureUsagePreferFastBuild) flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    else if (usage & MTLAccelerationStructureUsagePreferFastIntersection) flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (usage & MTLAccelerationStructureUsageMinimizeMemory) flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;

    if ([descriptor isKindOfClass:MTLPrimitiveAccelerationStructureDescriptor.class]) {
        read((MTLPrimitiveAccelerationStructureDescriptor *)descriptor, updates);
    } else if ([descriptor isKindOfClass:MTLInstanceAccelerationStructureDescriptor.class]) {
        auto *instances = (MTLInstanceAccelerationStructureDescriptor *)descriptor;
        readInstances(instances.instanceDescriptorType, instances.instanceDescriptorBuffer, instances.instanceDescriptorBufferOffset,
                      instances.instanceDescriptorStride, instances.instanceCount, instances.instanceTransformationMatrixLayout);
        instanced = [instances.instancedAccelerationStructures copy];
        if (instances.motionTransformCount) problem = @"instances that move";
    } else if ([descriptor isKindOfClass:MTLIndirectInstanceAccelerationStructureDescriptor.class]) {
        auto *instances = (MTLIndirectInstanceAccelerationStructureDescriptor *)descriptor;
        readInstances(instances.instanceDescriptorType, instances.instanceDescriptorBuffer, instances.instanceDescriptorBufferOffset,
                      instances.instanceDescriptorStride, instances.maxInstanceCount, instances.instanceTransformationMatrixLayout);
        rows.count = address(instances.instanceCountBuffer, instances.instanceCountBufferOffset);
        if (instances.instanceDescriptorType != MTLAccelerationStructureInstanceDescriptorTypeIndirect) problem = @"instances that move";
        if (!rows.count) missing = @"an acceleration structure without the buffer that counts its instances";
    } else {
        problem = [NSString stringWithFormat:@"an acceleration structure from a %@", descriptor.class];
    }
}

void Blueprint::read(MTLPrimitiveAccelerationStructureDescriptor *descriptor, MTLAccelerationStructureRefitOptions updates) {
    if (descriptor.motionKeyframeCount > 1) problem = @"primitives that move";
    for (MTLAccelerationStructureGeometryDescriptor *one in descriptor.geometryDescriptors) {
        VkAccelerationStructureGeometryKHR geometry = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        if (one.opaque) geometry.flags |= VK_GEOMETRY_OPAQUE_BIT_KHR;
        if (!one.allowDuplicateIntersectionFunctionInvocation) geometry.flags |= VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
        columnMatrices.push_back(0);
        if ([one isKindOfClass:MTLAccelerationStructureTriangleGeometryDescriptor.class]) {
            auto *triangles = (MTLAccelerationStructureTriangleGeometryDescriptor *)one;
            if (updates & MTLAccelerationStructureRefitOptionVertexData) read(triangles, geometry);
            else {
                geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                counts.push_back(uint32_t(std::min<NSUInteger>(triangles.triangleCount, UINT32_MAX)));
            }
        } else if ([one isKindOfClass:MTLAccelerationStructureBoundingBoxGeometryDescriptor.class]) {
            auto *boxes = (MTLAccelerationStructureBoundingBoxGeometryDescriptor *)one;
            if (updates & MTLAccelerationStructureRefitOptionVertexData) read(boxes, geometry);
            else {
                geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
                counts.push_back(uint32_t(std::min<NSUInteger>(boxes.boundingBoxCount, UINT32_MAX)));
            }
        } else
            problem = [NSString stringWithFormat:@"an acceleration structure of a %@", one.class];
        if (problem) return;
        geometries.push_back(geometry);

        const NSUInteger element = one.primitiveDataElementSize, stride = one.primitiveDataStride ?: element, count = counts.back();
        PrimitiveData primitives = {};
        if ((updates & MTLAccelerationStructureRefitOptionPerPrimitiveData) && element && count) {
            if (stride < element || stride > UINT32_MAX || (stride | element) % 4) {
                problem = @"invalid per-primitive data stride or size";
                return;
            }
            auto *buffer = (AdrenoBuffer *)one.primitiveDataBuffer;
            const NSUInteger offset = one.primitiveDataBufferOffset;
            address(buffer, 0);
            if (!buffer || missing || offset > buffer->_length || element > buffer->_length - offset ||
                count - 1 > (buffer->_length - offset - element) / stride)
                missing = missing ?: @"an acceleration structure with less data than primitives";
            else primitives = {buffer, offset, stride * (count - 1) + element};
        }
        data.push_back(primitives);
        sides.push_back({.tableOffset = uint32_t(one.intersectionFunctionTableOffset), .primitiveStride = uint32_t(stride)});
    }
    if (std::ranges::any_of(counts, [](uint32_t count) { return count > mostPrimitives; })) problem = @"an acceleration structure of so many primitives";
}

void Blueprint::read(MTLAccelerationStructureTriangleGeometryDescriptor *triangles, VkAccelerationStructureGeometryKHR &geometry) {
    const VkFormat format = format::vertex(MTLVertexFormat(triangles.vertexFormat ?: MTLAttributeFormatFloat3), true);
    const uint32_t bytes = vertexBytes(format);
    if (!bytes) problem = [NSString stringWithFormat:@"an acceleration structure of vertices of format %lu", triangles.vertexFormat];
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    VkAccelerationStructureGeometryTrianglesDataKHR &out = geometry.geometry.triangles = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
        .vertexFormat = format,
        .vertexStride = triangles.vertexStride ?: bytes,
        .maxVertex = UINT32_MAX,                       // which Metal does not tell and Mesa does not ask
        .indexType = !triangles.indexBuffer                          ? VK_INDEX_TYPE_NONE_KHR
                     : triangles.indexType == MTLIndexTypeUInt16 ? VK_INDEX_TYPE_UINT16
                                                                 : VK_INDEX_TYPE_UINT32,
    };
    out.vertexData.deviceAddress = address(triangles.vertexBuffer, triangles.vertexBufferOffset);
    out.indexData.deviceAddress = address(triangles.indexBuffer, triangles.indexBufferOffset);
    const uint64_t matrix = address(triangles.transformationMatrixBuffer, triangles.transformationMatrixBufferOffset);
    if (triangles.transformationMatrixLayout == MTLMatrixLayoutRowMajor) out.transformData.deviceAddress = matrix;
    else columnMatrices.back() = matrix;
    counts.push_back(uint32_t(std::min<NSUInteger>(triangles.triangleCount, UINT32_MAX)));
    if (counts.back() && !triangles.vertexBuffer) missing = @"an acceleration structure without its vertices";
}

void Blueprint::read(MTLAccelerationStructureBoundingBoxGeometryDescriptor *boxes, VkAccelerationStructureGeometryKHR &geometry) {
    geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    geometry.geometry.aabbs = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
        .data = {.deviceAddress = address(boxes.boundingBoxBuffer, boxes.boundingBoxBufferOffset)},
        .stride = boxes.boundingBoxStride ?: sizeof(MTLAxisAlignedBoundingBox),
    };
    counts.push_back(uint32_t(std::min<NSUInteger>(boxes.boundingBoxCount, UINT32_MAX)));
    if (counts.back() && !boxes.boundingBoxBuffer) missing = @"an acceleration structure without its bounding boxes";
}

void Blueprint::readInstances(MTLAccelerationStructureInstanceDescriptorType kind, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger stride,
                              NSUInteger count, MTLMatrixLayout layout) {
    type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    NSUInteger bytes = 0;
    switch (kind) {
    case MTLAccelerationStructureInstanceDescriptorTypeDefault: bytes = sizeof(MTLAccelerationStructureInstanceDescriptor); break;
    case MTLAccelerationStructureInstanceDescriptorTypeUserID:
        bytes = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
        rows.userWord = offsetof(MTLAccelerationStructureUserIDInstanceDescriptor, userID) / 4;
        break;
    case MTLAccelerationStructureInstanceDescriptorTypeIndirect:
        bytes = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
        identified = true;
        rows.userWord = offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, userID) / 4;
        break;
    default: problem = @"instances that move"; return;
    }
    if (count > mostInstances) problem = @"an acceleration structure of so many instances";
    rows.source = address(buffer, offset);
    rows.bytesPerRow = uint32_t(stride ?: bytes);
    rows.most = uint32_t(count);
    rows.rowMajor = layout == MTLMatrixLayoutRowMajor;
    if (count && !buffer) missing = @"an acceleration structure without its instances";
    geometries.push_back({
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry = {.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR}},
    });
    counts.push_back(rows.most);
}

VkAccelerationStructureBuildGeometryInfoKHR Blueprint::info() const {
    return {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = type,
        .flags = flags,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = uint32_t(geometries.size()),
        .pGeometries = geometries.data(),
    };
}

Blueprint::Sizes Blueprint::sizes(AdrenoDevice *device) const {
    const auto build = info();
    VkAccelerationStructureBuildSizesInfoKHR sizes = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device->_gpu->handle, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, counts.data(), &sizes);
    return {
        .structure = alignUp(sizes.accelerationStructureSize, bufferAlignment),
        .scratch = alignUp(sizes.buildScratchSize, scratchAlignment),
        .instances = rows.most * sizeof(VkAccelerationStructureInstanceKHR),
    };
}

MTLAccelerationStructureSizes sizesOf(MTLAccelerationStructureDescriptor *descriptor, AdrenoDevice *device) {
    const Blueprint blueprint(descriptor, device);
    if (blueprint.problem) {
        logRefusal(blueprint.problem);
        return {};
    }
    const auto sizes = blueprint.sizes(device);
    // The client may put the scratch memory anywhere in its buffer, and a refit is another build.
    const NSUInteger scratch = Blueprint::scratchAlignment + sizes.scratch + sizes.instances;
    return {.accelerationStructureSize = sizes.structure, .buildScratchBufferSize = scratch, .refitScratchBufferSize = scratch};
}

MTLSizeAndAlign heapSizeOfStructure(NSUInteger size) { return {alignUp(size, bufferAlignment), bufferAlignment}; }
