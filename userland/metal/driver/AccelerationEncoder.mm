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
- (bool)makeSide:(AdrenoBuffer *__strong *)made of:(const Blueprint &)blueprint __attribute__((objc_direct)) {
    bool needed = false;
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
    if (source->_isOfInstances || blueprint.isOfInstances() || source->_groups.size() != blueprint.geometries.size())
        return [_owner fail:@"per-primitive refit requires matching primitive geometries"];
    for (size_t i = 0; i < source->_groups.size(); i++) {
        const auto &group = source->_groups[i];
        if (group.type != blueprint.geometries[i].geometryType || group.count != blueprint.counts[i])
            return [_owner fail:@"per-primitive refit changes the geometry type or primitive count"];
        blueprint.sides[i].tableOffset = group.tableOffset;
    }
    AdrenoBuffer *side = nil;
    if (![self makeSide:&side of:blueprint]) return [_owner failWithoutMemoryFor:@"refitted primitive data"];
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
    if (!adreno::canBuild(_device->_gpu) || (!side && ![self makeSide:&side of:blueprint]))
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
    if (mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR && destination->_bytes < source->_bytes)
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
    const VkBufferCopy region = {shader::structureCompactedSize, offset, type == MTLDataTypeULong ? sizeof(uint64_t) : sizeof(uint32_t)};
    vkCmdCopyBuffer(_commands, structure->_buffer, target->_buffer, 1, &region);
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)structure toBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    [self writeCompactedAccelerationStructureSize:structure toBuffer:buffer offset:offset sizeDataType:MTLDataTypeUInt];
}

// ---- what there is not

- (id)endEncodingAndRetrieveProgramAddressTable {
    [self endEncoding];
    return nil;
}
REFUSED(sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)buffer atSampleIndex:(NSUInteger)index withBarrier:(BOOL)barrier)

// Structures in a form to save: none.
REFUSED(serializeAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset)
REFUSED(serializePrimitiveAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset)
REFUSED(serializeInstanceAccelerationStructure:(id)structure primitiveAccelerationStructures:(NSArray *)instanced
                                      toBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset)
REFUSED(deserializeAccelerationStructure:(id)structure fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset)
REFUSED(deserializeAccelerationStructure:(id)structure primitiveAccelerationStructures:(NSArray *)instanced
                              fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset)
REFUSED(deserializePrimitiveAccelerationStructure:(id)structure fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset)
REFUSED(deserializeInstanceAccelerationStructure:(id)structure primitiveAccelerationStructures:(NSArray *)instanced
                                      fromBuffer:(id<MTLBuffer>)buffer serializedBufferOffset:(NSUInteger)offset)
REFUSED(writeSerializedAccelerationStructureSize:(id)structure toBuffer:(id<MTLBuffer>)buffer sizeBufferOffset:(NSUInteger)offset)
REFUSED(writeDeserializedAccelerationStructureSize:(id<MTLBuffer>)serialized serializedOffset:(NSUInteger)from
                                          toBuffer:(id<MTLBuffer>)buffer sizeBufferOffset:(NSUInteger)offset)
REFUSED(writeDeserializedPrimitiveAccelerationStructureSizes:(id<MTLBuffer>)serialized serializedOffset:(NSUInteger)from
                                                    toBuffer:(id<MTLBuffer>)buffer sizesBufferOffset:(NSUInteger)offset)
REFUSED(writeGeometryOfAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer geometryBufferOffset:(NSUInteger)offset)
REFUSED(writeGeometrySizeOfAccelerationStructure:(id)structure toBuffer:(id<MTLBuffer>)buffer sizeBufferOffset:(NSUInteger)offset)

@end
