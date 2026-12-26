// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "AccelerationEncoder.h"
#import "AccelerationStructure.h"
#import "Events.h"
#import "Heap.h"

#include <algorithm>

namespace {

constexpr VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) { return (value + alignment - 1) / alignment * alignment; }
constexpr Units builder = bit(UnitCompute) | bit(UnitTransfer);         // what writes a structure

void barrier(VkCommandBuffer commands, VkPipelineStageFlags2 from, VkAccessFlags2 writes, VkPipelineStageFlags2 to, VkAccessFlags2 accesses) {
    const VkMemoryBarrier2 memory = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = from,
        .srcAccessMask = writes,
        .dstStageMask = to,
        .dstAccessMask = accesses,
    };
    const VkDependencyInfo info = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &memory};
    vkCmdPipelineBarrier2(commands, &info);
}

// What a structure still lacks after its build: the user IDs of its instances, or the address of its side table.
struct Addition {
    uint64_t rows;
    uint32_t instances;
    VkBuffer structure;
    Slice side;
};

}  // namespace

@protocol AdrenoBVHSizes
@property(readonly) NSUInteger version;
@property NSUInteger headerBufferSize, innerNodeBufferSize, leafNodeBufferSize, primitiveBufferSize;
@property NSUInteger geometryBufferSize, instanceTransformBufferSize, perPrimitiveDataBufferSize, controlPointBufferSize;
@end

@implementation AdrenoAccelerationEncoder {
    PassTimes _times;
    AdrenoCommandBuffer *__unsafe_unretained _owner;
    AdrenoDevice *__unsafe_unretained _device;
    VkCommandBuffer _commands;
    Accesses _reached;                                 // what the client says its builds use
    std::vector<Addition> _additions;
    bool _unfinished;                                  // builds have been recorded that finish has not followed
}

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer times:(const PassTimes &)times {
    if (!(self = [super initWithCommandBuffer:commandBuffer])) return nil;
    _owner = commandBuffer;
    _device = commandBuffer->_device;
    _commands = commandBuffer.commands;
    _owner->_hazards.beginEncoder();
    _times = times;
    _times.begin(_owner);
    return self;
}

- (void)refuse:(SEL)method { [_owner fail:NSStringFromSelector(method)]; }
- (NSUInteger)getType { return 1; }                    // compute, which Apple's encoder of these is a kind of

// ---- order

// The last of a structure's header comes from the command processor, past the caches of the shaders that wrote the rest, so nobody finds
// a whole structure before this. It takes a flush of everything and waits until something depends on the builds, which run at once.
- (void)finish __attribute__((objc_direct)) {
    if (!_unfinished) return;
    barrier(_commands, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    for (const Addition &one : _additions) {
        if (one.instances) {
            adreno::convert(_device->_gpu, _commands, adreno::Conversion::UserIDs, one.rows, one.instances, 1);
        } else {
            const VkBufferCopy region = {one.side.offset, shader::sideTableOffset, sizeof(uint64_t)};
            vkCmdCopyBuffer(_commands, one.side.buffer, one.structure, 1, &region);
        }
    }
    _additions.clear();
    _unfinished = false;
}

// Each command is a scope: these add what it uses, and startScope: comes before anything of it is recorded.
- (void)beginScope __attribute__((objc_direct)) {
    _owner->_hazards.beginScope();
    _owner->_hazards.access(_reached);
}
- (void)use:(AdrenoResource *)resource reads:(Units)reads writes:(Units)writes __attribute__((objc_direct)) {
    _owner->_upkeep.retain(resource);
    _owner->_hazards.access(resource->_memory, reads, writes);
}
- (void)startScope __attribute__((objc_direct)) {
    const Barrier barrier = _owner->_hazards.take();
    if (!barrier.empty()) [self finish];
    record(_commands, barrier);
}

- (void)endEncoding {
    [self finish];
    _times.end(_owner);
    [super endEncoding];
}

- (void)waitForFence:(id<MTLFence>)fence { [_owner waitForFence:(AdrenoFence *)fence before:bit(UnitCommand) | builder]; }
- (void)updateFence:(id<MTLFence>)fence {
    [self finish];
    [_owner updateFence:(AdrenoFence *)fence after:builder];
}
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before {
    _owner->_hazards.beginScope();
    _owner->_hazards.wait(everyUnit, bit(UnitCommand) | builder);
    [self startScope];
}
- (void)insertSplit {}

- (void)reach:(AdrenoMemory *)memory written:(bool)written __attribute__((objc_direct)) {
    Access &access = _reached[memory];
    access.reads = bit(UnitCompute);
    if (written) access.writes = bit(UnitCompute);
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (![(id)resource isKindOfClass:AdrenoResource.class]) return _owner->_upkeep.retain((id)resource);
    AdrenoResource *used = (AdrenoResource *)resource;
    _owner->_upkeep.retain(used);
    [self reach:used->_memory written:usage & MTLResourceUsageWrite];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    for (NSUInteger i = 0; i < count; i++) [self useResource:resources[i] usage:usage];
}
- (void)useHeap:(id<MTLHeap>)heap {
    AdrenoHeap *used = (AdrenoHeap *)heap;
    _owner->_upkeep.retain(used, used->_retainer);
    [self reach:used->_memory written:false];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) [self useHeap:heaps[i]];
}

// ---- building

- (AdrenoAccelerationStructure *)structure:(id)object __attribute__((objc_direct)) {
    if ([object isKindOfClass:AdrenoAccelerationStructure.class]) return object;
    [_owner fail:@"an acceleration structure that is missing or another device's"];
    return nil;
}

// What the structure holds from here on. Commands encoded before may still need what it held.
- (void)set:(AdrenoAccelerationStructure *)structure
       side:(AdrenoBuffer *)side
  instanced:(NSArray *)instanced
isOfInstances:(bool)isOfInstances __attribute__((objc_direct)) {
    if (structure->_side) _owner->_upkeep.retain(structure->_side);
    if (structure->_instanced) _owner->_upkeep.retain((id)structure->_instanced);
    structure->_side = side;
    structure->_instanced = instanced;
    structure->_isOfInstances = isOfInstances;
}

// The side table of a new structure: false when there is no memory for one, and none when its geometries need nothing of it.
- (bool)makeSide:(AdrenoBuffer *__strong *)made of:(const Blueprint &)blueprint force:(bool)needed __attribute__((objc_direct)) {
    VkDeviceSize bytes = blueprint.sides.size() * sizeof(shader::GeometrySide);
    for (size_t i = 0; i < blueprint.sides.size(); i++) {
        const NSUInteger extra = alignUp(blueprint.data[i].bytes, 16);
        if (extra > _device->_gpu->limits.maxBufferBytes || bytes > _device->_gpu->limits.maxBufferBytes - extra) return false;
        bytes += extra;
        needed |= blueprint.sides[i].tableOffset || blueprint.data[i].bytes;
    }
    if (!needed) return true;
    *made = [[AdrenoBuffer alloc] initWithDevice:_device
                                          length:bytes
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    return *made != nil;
}
- (void)fill:(AdrenoBuffer *)side of:(const Blueprint &)blueprint __attribute__((objc_direct)) {
    auto *geometry = static_cast<shader::GeometrySide *>(side.contents);
    VkDeviceSize at = blueprint.sides.size() * sizeof *geometry;
    static_assert(sizeof *geometry == 16);
    for (size_t i = 0; i < blueprint.sides.size(); i++) {
        shader::GeometrySide one = blueprint.sides[i];
        const auto &data = blueprint.data[i];
        if (data.bytes) {
            one.primitiveData = side->_address + at;
            const VkBufferCopy region = {data.offset, at, data.bytes};
            vkCmdCopyBuffer(_commands, data.buffer->_buffer, side->_buffer, 1, &region);
            at += alignUp(data.bytes, 16);
        }
        geometry[i] = one;
    }
}

// Writes the instances as Vulkan has them to TARGET, and tells finish to give the ones in STRUCTURE their user IDs.
- (void)convertInstances:(const Blueprint &)blueprint to:(uint64_t)target of:(AdrenoAccelerationStructure *)structure __attribute__((objc_direct)) {
    adreno::InstanceRows rows = blueprint.rows;
    if (!rows.most) return;
    Upkeep &upkeep = _owner->_upkeep;
    if (!blueprint.identified) {
        rows.known = uint32_t(blueprint.instanced.count);
        const Slice listed = upkeep.allocate(std::max(rows.known, 1u) * sizeof(uint64_t));
        auto *address = static_cast<uint64_t *>(listed.contents);
        for (AdrenoAccelerationStructure *one in blueprint.instanced) *address++ = one->_address;
        rows.structures = listed.address;
    }
    rows.target = target;
    adreno::convert(_device->_gpu, _commands, adreno::Conversion::Instances, upkeep.copy(&rows, sizeof rows).address, rows.most, 1);
    rows.target = structure->_address;
    _additions.push_back({.rows = upkeep.copy(&rows, sizeof rows).address, .instances = rows.most});
}

// Turns the matrices that are column by column into Vulkan's.
- (bool)convertMatrices:(Blueprint &)blueprint __attribute__((objc_direct)) {
    bool any = false;
    for (size_t i = 0; i < blueprint.columnMatrices.size(); i++) {
        if (!blueprint.columnMatrices[i]) continue;
        const Slice matrix = _owner->_upkeep.allocate(sizeof(VkTransformMatrixKHR));
        const adreno::InstanceRows rows = {.source = blueprint.columnMatrices[i], .target = matrix.address, .most = 1};
        adreno::convert(_device->_gpu, _commands, adreno::Conversion::Matrix, _owner->_upkeep.copy(&rows, sizeof rows).address, 1, 1);
        blueprint.geometries[i].geometry.triangles.transformData.deviceAddress = matrix.address;
        any = true;
    }
    return any;
}

// The memory for a build's intermediate results, or 0 when it does not have BYTES.
- (uint64_t)scratch:(id<MTLBuffer>)buffer offset:(NSUInteger)offset length:(NSUInteger)length bytes:(NSUInteger)bytes __attribute__((objc_direct)) {
    if (![(id)buffer isKindOfClass:AdrenoBuffer.class]) return 0;
    AdrenoBuffer *scratch = (AdrenoBuffer *)buffer;
    if (offset >= scratch->_length) return 0;
    const uint64_t address = scratch->_address + offset;
    const uint64_t start = alignUp(address, Blueprint::scratchAlignment);
    return (start - address) + bytes <= std::min(length, scratch->_length - offset) ? start : 0;
}

// Primitive payloads live outside the BVH. A clone can still share the old table, so always allocate a fresh one.
// Publish its address after the GPU has finished copying the structure, even when the new table is empty.
- (void)refitData:(MTLAccelerationStructureDescriptor *)descriptor from:(AdrenoAccelerationStructure *)source
               to:(AdrenoAccelerationStructure *)target __attribute__((objc_direct)) {
    if (!target) return;
    Blueprint blueprint(descriptor, _device, MTLAccelerationStructureRefitOptionPerPrimitiveData);
    if (blueprint.problem ?: blueprint.missing) return [_owner fail:blueprint.problem ?: blueprint.missing];
    if (source->_isOfInstances || blueprint.isOfInstances() ||
        (!source->_gpuGroups && source->_groups.size() != blueprint.geometries.size()))
        return [_owner fail:@"per-primitive refit requires matching primitive geometries"];
    for (size_t i = 0; i < source->_groups.size(); i++) {
        const auto &group = source->_groups[i];
        if (group.type != blueprint.geometries[i].geometryType || group.count != blueprint.counts[i])
            return [_owner fail:@"per-primitive refit changes the geometry type or primitive count"];
        blueprint.sides[i].tableOffset = group.tableOffset;
    }
    // Restored tables have no CPU copy. Preserve their intersection function offsets on the GPU.
    auto *prior = source->_gpuGroups ? source->_side : nil;
    if (prior && blueprint.sides.size() > prior->_length / sizeof(shader::GeometrySide))
        return [_owner fail:@"more geometries than fit in the restored table"];
    if (source->_gpuGroups && !blueprint.sides.empty()) {
        for (auto &one : blueprint.sides) one.tableOffset = 0;
    }
    AdrenoBuffer *side = nil;
    if (![self makeSide:&side of:blueprint force:prior && !blueprint.sides.empty()]) return [_owner failWithoutMemoryFor:@"refitted primitive data"];
    if (target != source) {
        [self copyAccelerationStructure:source toAccelerationStructure:target];
        if (_owner->_failure) return;
    }
    [self beginScope];
    for (AdrenoBuffer *buffer : blueprint.inputs) [self use:buffer reads:bit(UnitTransfer) writes:0];
    [self use:target reads:0 writes:builder];
    [self startScope];
    if (side) {
        _owner->_upkeep.retain(side);
        [self fill:side of:blueprint];
        if (prior) {
            _owner->_upkeep.retain(prior);
            std::vector<VkBufferCopy> offsets;
            for (size_t i = 0; i < blueprint.sides.size(); ++i) {
                const uint64_t offset = i * sizeof(shader::GeometrySide);
                offsets.push_back({offset, offset, sizeof(uint32_t)});
            }
            if (!offsets.empty()) vkCmdCopyBuffer(_commands, prior->_buffer, side->_buffer, uint32_t(offsets.size()), offsets.data());
        }
    }
    const uint64_t address = side ? side->_address : 0;
    _additions.push_back({.structure = target->_buffer, .side = _owner->_upkeep.copy(&address, sizeof address)});
    _unfinished = true;
    [self set:target side:side instanced:nil isOfInstances:false];
}

- (void)build:(MTLAccelerationStructureDescriptor *)descriptor
           in:(id<MTLAccelerationStructure>)target
      scratch:(id<MTLBuffer>)scratchBuffer
       offset:(NSUInteger)scratchOffset
       length:(NSUInteger)length
    refitting:(id<MTLAccelerationStructure>)source
      options:(MTLAccelerationStructureRefitOptions)options {
    AdrenoBuffer *keptSide = nil;
    if (source) {
        AdrenoAccelerationStructure *old = [self structure:source];
        if (!old) return;
        if (!(options & MTLAccelerationStructureRefitOptionVertexData)) {
            if (options == MTLAccelerationStructureRefitOptionPerPrimitiveData)
                return [self refitData:descriptor from:old to:target ? [self structure:target] : old];
            if (options) return [self refuse:_cmd];
            if (target) [self copyAccelerationStructure:source toAccelerationStructure:target];
            return;
        }
        if (!(options & MTLAccelerationStructureRefitOptionPerPrimitiveData)) keptSide = old->_side;
    }
    AdrenoAccelerationStructure *structure = [self structure:target ?: source];
    if (!structure) return;
    Blueprint blueprint(descriptor, _device, source ? options : MTLAccelerationStructureRefitOptionVertexData |
                                                              MTLAccelerationStructureRefitOptionPerPrimitiveData);
    if (blueprint.problem ?: blueprint.missing) return [_owner fail:blueprint.problem ?: blueprint.missing];
    for (id one in blueprint.instanced) {
        AdrenoAccelerationStructure *instanced = [self structure:one];
        if (!instanced) return;
        if (instanced->_isOfInstances) return [_owner fail:@"instances of an acceleration structure of instances"];
    }
    const auto sizes = blueprint.sizes(_device);
    if (sizes.structure > alignUp(structure->_bytes, bufferAlignment))
        return [_owner fail:[NSString stringWithFormat:@"an acceleration structure of %lu bytes in %lu", sizes.structure, structure->_bytes]];
    const uint64_t scratch = [self scratch:scratchBuffer offset:scratchOffset length:length bytes:sizes.scratch + sizes.instances];
    if (!scratch) return [_owner fail:@"an acceleration structure with less scratch memory than accelerationStructureSizesWithDescriptor: says"];
    AdrenoBuffer *side = keptSide;
    if (!adreno::canBuild(_device->_gpu) || (!side && ![self makeSide:&side of:blueprint force:false]))
        return [_owner failWithoutMemoryFor:@"an acceleration structure"];

    [self beginScope];
    for (AdrenoBuffer *input : blueprint.inputs) [self use:input reads:builder writes:0];
    for (AdrenoAccelerationStructure *one in blueprint.instanced) [self use:one reads:bit(UnitCompute) writes:0];
    [self use:(AdrenoBuffer *)scratchBuffer reads:0 writes:bit(UnitCompute)];
    [self use:structure reads:0 writes:builder];
    if (side) _owner->_upkeep.retain(side);
    [self startScope];

    if (side && side != keptSide) [self fill:side of:blueprint];
    bool converted = [self convertMatrices:blueprint];
    if (blueprint.isOfInstances() && blueprint.rows.most) {
        const uint64_t instances = scratch + sizes.scratch;
        [self convertInstances:blueprint to:instances of:structure];
        blueprint.geometries[0].geometry.instances.data.deviceAddress = instances;
        converted = true;
    }
    if (converted)
        barrier(_commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    auto info = blueprint.info();
    info.dstAccelerationStructure = structure->_structure;
    info.scratchData.deviceAddress = scratch;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    for (uint32_t count : blueprint.counts) ranges.push_back({.primitiveCount = count});
    const VkAccelerationStructureBuildRangeInfoKHR *each = ranges.data();
    vkCmdBuildAccelerationStructuresKHR(_commands, 1, &info, &each);
    _unfinished = true;
    if (side) {                                        // the build itself leaves none
        const uint64_t address = side->_address;
        _additions.push_back({.structure = structure->_buffer, .side = _owner->_upkeep.copy(&address, sizeof address)});
    }
    structure->_refitBytes = (blueprint.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) ? sizes.structure : 0;
    structure->_gpuGroups = false;
    structure->_groups.clear();
    for (size_t i = 0; i < blueprint.sides.size(); i++)
        structure->_groups.push_back({blueprint.geometries[i].geometryType, blueprint.counts[i], blueprint.sides[i].tableOffset});
    [self set:structure side:side instanced:blueprint.instanced isOfInstances:blueprint.isOfInstances()];
}

- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)structure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)offset {
    [self build:descriptor in:structure scratch:scratchBuffer offset:offset length:NSUIntegerMax refitting:nil options:0];
}

// Mesa has no update of a structure: this builds it again, from the same number of primitives as before.
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)source
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destination
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)offset
                           options:(MTLAccelerationStructureRefitOptions)options {
    if (!source) return [self refuse:_cmd];
    [self build:descriptor in:destination scratch:scratchBuffer offset:offset length:NSUIntegerMax refitting:source options:options];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)source
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destination
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)offset {
    [self refitAccelerationStructure:source
                          descriptor:descriptor
                         destination:destination
                       scratchBuffer:scratchBuffer
                 scratchBufferOffset:offset
                             options:MTLAccelerationStructureRefitOptionVertexData];
}

// ---- copies

- (void)copy:(id)from to:(id)to mode:(VkCopyAccelerationStructureModeKHR)mode __attribute__((objc_direct)) {
    AdrenoAccelerationStructure *source = [self structure:from], *destination = source ? [self structure:to] : nil;
    if (!destination || source == destination) return;
    if (destination->_bytes < (mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR ? source->_bytes : source->_refitBytes))
        return [_owner fail:@"a copy of an acceleration structure to a smaller one"];
    if (!adreno::canBuild(_device->_gpu)) return [_owner failWithoutMemoryFor:@"the copy of an acceleration structure"];
    [self beginScope];
    [self use:source reads:bit(UnitCommand) | bit(UnitCompute) writes:0];                  // its size is that of an indirect dispatch
    [self use:destination reads:0 writes:builder];
    if (source->_side) _owner->_upkeep.retain(source->_side);
    [self startScope];
    const VkCopyAccelerationStructureInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
        .src = source->_structure,
        .dst = destination->_structure,
        .mode = mode,
    };
    vkCmdCopyAccelerationStructureKHR(_commands, &info);
    _unfinished = true;
    destination->_groups = source->_groups;
    destination->_gpuGroups = source->_gpuGroups;
    destination->_refitBytes = source->_refitBytes;
    [self set:destination side:source->_side instanced:source->_instanced isOfInstances:source->_isOfInstances];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)source toAccelerationStructure:(id<MTLAccelerationStructure>)destination {
    [self copy:source to:destination mode:VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR];
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)source toAccelerationStructure:(id<MTLAccelerationStructure>)destination {
    [self copy:source to:destination mode:VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR];
}

- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)from
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset
                                   sizeDataType:(MTLDataType)type {
    AdrenoAccelerationStructure *structure = [self structure:from];
    AdrenoBuffer *target = (AdrenoBuffer *)buffer;
    if (!structure) return;
    if (!target || (type != MTLDataTypeUInt && type != MTLDataTypeULong)) return [self refuse:_cmd];
    [self beginScope];
    [self use:structure reads:bit(UnitTransfer) writes:0];
    [self use:target reads:0 writes:bit(UnitTransfer)];
    [self startScope];
    const uint64_t bytes = type == MTLDataTypeULong ? sizeof(uint64_t) : sizeof(uint32_t);
    if (structure->_refitBytes) {
        const Slice reserved = _owner->_upkeep.copy(&structure->_refitBytes, bytes);
        const VkBufferCopy region = {reserved.offset, offset, bytes};
        vkCmdCopyBuffer(_commands, reserved.buffer, target->_buffer, 1, &region);
    } else {
        const VkBufferCopy region = {shader::structureCompactedSize, offset, bytes};
        vkCmdCopyBuffer(_commands, structure->_buffer, target->_buffer, 1, &region);
    }
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)structure toBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    [self writeCompactedAccelerationStructureSize:structure toBuffer:buffer offset:offset sizeDataType:MTLDataTypeUInt];
}

// ---- portable within this driver's BVH format

// Serialization keeps the full allocation size in the prefix so callers can allocate a destination
// without any knowledge of Turnip. Only initialized BVH bytes are copied into the archive.
- (adreno::AccelerationArchive)info:(AdrenoAccelerationStructure *)as __attribute__((objc_direct)) {
    using namespace adreno;
    const uint64_t side = as->_side ? as->_side->_length : 0;
    const uint64_t bytes = alignUp(as->_bytes, 16);
    const uint64_t total = sizeof(AccelerationArchive) + bytes + side;
    if (bytes < shader::instanceStride || total > UINT32_MAX || (side & 15)) {
        [_owner fail:@"unsupported acceleration structure archive size"];
        return {};
    }
    return {archiveSignature, as->_isOfInstances, total, bytes, uint32_t(side), 0};
}

- (NSUInteger)available:(AdrenoBuffer *)buffer from:(NSUInteger)offset length:(NSUInteger)length
                 atLeast:(NSUInteger)needed __attribute__((objc_direct)) {
    if (![buffer isKindOfClass:AdrenoBuffer.class] || offset > buffer->_length || !(buffer->_address + offset) ||
        (buffer->_address + offset) % 4 || std::min(length, buffer->_length - offset) < needed) {
        [_owner fail:@"invalid acceleration structure archive range"];
        return 0;
    }
    return std::min(length, buffer->_length - offset);
}

- (void)archiveInfo:(id)structure buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset length:(NSUInteger)length sizeOnly:(bool)sizeOnly {
    auto *as = [self structure:structure];
    if (!as) return;
    auto info = [self info:as];
    // Both size queries write one uint32. The data query writes the 24-byte prefix.
    const uint64_t bytes = sizeOnly ? sizeof(uint32_t) : offsetof(adreno::AccelerationArchive, sideBytes);
    auto *target = (AdrenoBuffer *)buffer;
    if (!info.serializedSize || ![self available:target from:offset length:length atLeast:bytes]) return;
    [self beginScope];
    [self use:target reads:0 writes:bit(UnitTransfer)];
    [self startScope];
    const void *valueBytes = sizeOnly ? static_cast<const void *>(&info.serializedSize) : &info;
    const Slice value = _owner->_upkeep.copy(valueBytes, bytes);
    const VkBufferCopy region = {value.offset, offset, bytes};
    vkCmdCopyBuffer(_commands, value.buffer, target->_buffer, 1, &region);
}

- (void)restoredSize:(id<MTLBuffer>)source offset:(NSUInteger)offset length:(NSUInteger)length
            toBuffer:(id<MTLBuffer>)target offset:(NSUInteger)out length:(NSUInteger)outLength {
    auto *src = (AdrenoBuffer *)source, *dst = (AdrenoBuffer *)target;
    if (![self available:src from:offset length:length atLeast:offsetof(adreno::AccelerationArchive, sideBytes)] ||
        ![self available:dst from:out length:outLength atLeast:sizeof(uint32_t)]) return;
    [self beginScope];
    [self use:src reads:bit(UnitTransfer) writes:0];
    [self use:dst reads:0 writes:bit(UnitTransfer)];
    [self startScope];
    const VkBufferCopy region = {offset + offsetof(adreno::AccelerationArchive, structureSize), out, sizeof(uint32_t)};
    vkCmdCopyBuffer(_commands, src->_buffer, dst->_buffer, 1, &region);
}

- (void)archive:(id)structure references:(NSArray *)references buffer:(id<MTLBuffer>)buffer
         offset:(NSUInteger)offset length:(NSUInteger)length reading:(bool)reading {
    using namespace adreno;
    auto *as = [self structure:structure];
    auto *file = (AdrenoBuffer *)buffer;
    if (!as) return;
    auto info = [self info:as];
    if (!info.serializedSize) return;
    const bool instances = references != nil;
    if ((!reading && instances != as->_isOfInstances) || references.count > UINT32_MAX / sizeof(ArchiveReference))
        return [_owner fail:@"invalid acceleration structure archive references"];
    const uint64_t base = sizeof(info) + info.structureSize;
    const uint64_t available = [self available:file from:offset length:length atLeast:reading ? base : info.serializedSize];
    if (!available) return;
    const uint64_t start = file->_address + offset;
    if (start < as->_address + info.structureSize && as->_address < start + available)
        return [_owner fail:@"overlapping acceleration structure and archive"];
    auto *side = as->_side;
    if (reading) {
        // Reserve the maximum side table that fits the supplied range. The shader checks the
        // exact size, signature, allocation size and kind before doing any relocation.
        const uint64_t capacity = instances ? 0 : (available - base) & ~uint64_t(15);
        if (capacity > UINT32_MAX - base || capacity > _device->_gpu->limits.maxBufferBytes)
            return [_owner fail:@"acceleration structure archive payload too large"];
        info.instances = instances;
        info.sideBytes = uint32_t(capacity);
        side = capacity ? [[AdrenoBuffer alloc] initWithDevice:_device length:capacity
                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked] : nil;
        if (capacity && !side) return [_owner failWithoutMemoryFor:@"restored primitive data"];
    }
    ArchiveRows rows = {.info = info, .archive = start, .structure = as->_address, .side = side ? side->_address : 0,
                        .known = uint32_t(references.count), .groups = reading ? 0u : uint32_t(as->_groups.size())};
    Upkeep &upkeep = _owner->_upkeep;
    if (rows.known) {
        const Slice table = upkeep.allocate(sizeof(ArchiveReference) * rows.known);
        auto *entries = static_cast<ArchiveReference *>(table.contents);
        uint32_t i = 0;
        for (id item in references) {
            auto *one = [self structure:item];
            if (!one || one->_isOfInstances || one == as) return [_owner fail:@"invalid primitive in an instance archive"];
            entries[i] = {one->_address, i, 0};
            ++i;
        }
        if (!reading) std::stable_sort(entries, entries + i, [](const auto &a, const auto &b) { return a.address < b.address; });
        rows.references = table.address;
    }
    [self finish];
    [self beginScope];
    [self use:as reads:reading ? 0 : bit(UnitCompute) writes:reading ? builder : 0];
    [self use:file reads:reading ? bit(UnitCompute) : 0 writes:reading ? 0 : bit(UnitCompute)];
    if (side) upkeep.retain(side);
    for (AdrenoAccelerationStructure *one in references) [self use:one reads:bit(UnitCompute) writes:0];
    [self startScope];
    const uint32_t records = (info.structureSize + info.sideBytes) / 16;
    convert(_device->_gpu, _commands, reading ? Conversion::Deserialize : Conversion::Serialize,
            upkeep.copy(&rows, sizeof rows).address, std::min(records, archiveWidth), (records + archiveWidth - 1) / archiveWidth);
    if (reading) {
        as->_groups.clear();
        as->_gpuGroups = !instances;
        as->_refitBytes = as->_bytes;                  // the serialized structure may have allowed refitting
        [self set:as side:side instanced:[references copy] isOfInstances:instances];
    }
}

- (void)serializePrimitiveAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset {
    [self archive:structure references:nil buffer:buffer offset:offset length:NSUIntegerMax reading:false];
}
- (void)serializeInstanceAccelerationStructure:(id)structure primitiveAccelerationStructures:(NSArray *)references
                                      toBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset {
    [self archive:structure references:references ?: @[] buffer:buffer offset:offset length:NSUIntegerMax reading:false];
}
- (void)serializeAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset {
    auto *as = [self structure:structure];
    if (!as) return;
    if (as->_isOfInstances && !as->_instanced) return [_owner fail:@"serialization of indirect instances requires a reference list"];
    [self archive:as references:as->_instanced buffer:buffer offset:offset length:NSUIntegerMax reading:false];
}
- (void)deserializeAccelerationStructure:(id)structure fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset {
    [self archive:structure references:nil buffer:buffer offset:offset length:NSUIntegerMax reading:true];
}
- (void)deserializeAccelerationStructure:(id)structure primitiveAccelerationStructures:(NSArray *)references
                              fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset {
    [self archive:structure references:references buffer:buffer offset:offset length:NSUIntegerMax reading:true];
}
- (void)deserializePrimitiveAccelerationStructure:(id)structure fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset {
    [self archive:structure references:nil buffer:buffer offset:offset length:NSUIntegerMax reading:true];
}
- (void)deserializeInstanceAccelerationStructure:(id)structure primitiveAccelerationStructures:(NSArray *)references
                                      fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset {
    [self archive:structure references:references ?: @[] buffer:buffer offset:offset length:NSUIntegerMax reading:true];
}
- (void)writeSerializedAccelerationStructureSize:(id)structure toBuffer:(id<MTLBuffer>)buffer sizeBufferOffset:(NSUInteger)offset {
    [self archiveInfo:structure buffer:buffer offset:offset length:NSUIntegerMax sizeOnly:true];
}
- (void)writeAccelerationStructureSerializationData:(id)structure toBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    [self archiveInfo:structure buffer:buffer offset:offset length:NSUIntegerMax sizeOnly:false];
}
- (void)writeDeserializedAccelerationStructureSize:(id<MTLBuffer>)serialized serializedOffset:(NSUInteger)from
                                          toBuffer:(id<MTLBuffer>)buffer sizeBufferOffset:(NSUInteger)offset {
    [self restoredSize:serialized offset:from length:NSUIntegerMax toBuffer:buffer offset:offset length:NSUIntegerMax];
}

// ---- traversal and debugger queries

- (void)measure:(id)structure buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset length:(NSUInteger)length version:(NSUInteger)version {
    using namespace adreno;
    auto *as = [self structure:structure];
    auto *target = (AdrenoBuffer *)buffer;
    GenericSizes counts = {.header = version == 5 ? 92u : version == 4 ? 84u : version ? 80u : 0u};
    const NSUInteger output = version ? sizeof(counts) : sizeof(uint32_t);
    if (!as || ![self available:target from:offset length:length atLeast:output]) return;
    if (as->_bytes < shader::instanceStride || as->_bytes > UINT32_MAX || (as->_side && as->_side->_length > UINT32_MAX))
        return [_owner fail:@"unsupported acceleration structure query size"];
    if (!canConvert(_device->_gpu)) return [_owner failWithoutMemoryFor:@"BVH measurement"];
    [self finish];
    [self beginScope];
    [self use:as reads:bit(UnitCompute) writes:0];
    [self use:target reads:0 writes:bit(UnitTransfer)];
    [self startScope];
    const auto result = _owner->_upkeep.copy(&counts, sizeof counts);
    const uint32_t groups = as->_isOfInstances ? 0 : as->_gpuGroups ? UINT32_MAX : uint32_t(as->_groups.size());
    const MeasureRows rows = {as->_address, result.address, uint32_t(as->_bytes), groups,
                              as->_side ? uint32_t(as->_side->_length) : 0u, as->_isOfInstances, uint32_t(version)};
    const uint32_t nodes = rows.bytes / 64;
    convert(_device->_gpu, _commands, Conversion::Measure, _owner->_upkeep.copy(&rows, sizeof rows).address,
            std::min(nodes, archiveWidth), (nodes + archiveWidth - 1) / archiveWidth);
    barrier(_commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy region = {result.offset, offset, output};
    vkCmdCopyBuffer(_commands, result.buffer, target->_buffer, 1, &region);
}

- (void)writeAccelerationStructureTraversalDepth:(id)structure toBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    [self measure:structure buffer:buffer offset:offset length:NSUIntegerMax version:0];
}
- (void)writeGenericBVHStructureSizesOfAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer sizesBufferOffset:(NSUInteger)offset {
    [self measure:structure buffer:buffer offset:offset length:NSUIntegerMax version:5];
}
- (BOOL)writeGenericBVHStructureSizesOfAccelerationStructure:(id)structure into:(id)destination {
    if (![destination isKindOfClass:NSClassFromString(@"MTLGenericBVHBufferSizesSPI")]) return NO;
    id<AdrenoBVHSizes> sizes = destination;
    const NSUInteger version = sizes.version;
    if (version < 1 || version > 5) return NO;
    auto *data = [[AdrenoBuffer alloc] initWithDevice:_device length:sizeof(adreno::GenericSizes) options:MTLResourceStorageModeShared];
    if (!data) return NO;
    [self measure:structure buffer:data offset:0 length:data->_length version:version];
    if (_owner->_failure) return NO;
    [_owner addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.error) return;
        const auto &s = *static_cast<const adreno::GenericSizes *>(data.contents);
        sizes.headerBufferSize = s.header;
        sizes.innerNodeBufferSize = s.inner;
        sizes.leafNodeBufferSize = s.leaves;
        sizes.primitiveBufferSize = s.primitives;
        sizes.geometryBufferSize = s.geometries;
        sizes.instanceTransformBufferSize = s.transforms;
        sizes.perPrimitiveDataBufferSize = s.data;
        sizes.controlPointBufferSize = s.controlPoints;
    }];
    return YES;
}

// ---- what there is not

- (id)endEncodingAndRetrieveProgramAddressTable {
    [self endEncoding];
    return nil;
}
REFUSED(sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)buffer atSampleIndex:(NSUInteger)index withBarrier:(BOOL)barrier)

// Structures in a form to save: none.
REFUSED(writeDeserializedPrimitiveAccelerationStructureSizes:(id<MTLBuffer>)serialized serializedOffset:(NSUInteger)from
                                                    toBuffer:(id<MTLBuffer>)buffer sizesBufferOffset:(NSUInteger)offset)
REFUSED(writeGeometryOfAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer geometryBufferOffset:(NSUInteger)offset)
REFUSED(writeGeometrySizeOfAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer sizeBufferOffset:(NSUInteger)offset)

@end
