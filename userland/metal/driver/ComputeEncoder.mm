// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "ComputeEncoder.h"
#import "AccelerationStructure.h"
#import "Arguments.h"
#import "Events.h"
#import "FunctionTables.h"
#import "Heap.h"
#import "IndirectCommands.h"
#import "RenderEncoder.h"

#include <algorithm>

@implementation AdrenoComputeEncoder {
    PassTimes _times;
    AdrenoCommandBuffer *__unsafe_unretained _owner;
    AdrenoDevice *__unsafe_unretained _device;
    VkCommandBuffer _commands;
    MTLDispatchType _type;

    AdrenoComputePipeline *__unsafe_unretained _pipeline;
    AdrenoComputePipeline *__unsafe_unretained _coded; // the pipeline for the coded textures of the last dispatch
    AdrenoComputePipeline *__unsafe_unretained _bound; // and for the size of its threadgroups
    StageArguments _arguments;
    shader::Grid _grid;                                // that the last record holds
    uint32_t _imageblock[2];                           // the size that the client gave
    shader::Imageblock _block;                         // that the last record holds

    Accesses _indirect;                                // what the client says its dispatches use
    Copies _copies;                                    // up to date
}

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer dispatchType:(MTLDispatchType)type times:(const PassTimes &)times {
    if (!(self = [super initWithCommandBuffer:commandBuffer])) return nil;
    _owner = commandBuffer;
    _device = commandBuffer->_device;
    _commands = commandBuffer.commandsForKernels;
    _type = type;
    _owner->_hazards.beginEncoder();
    _times = times;
    _times.begin(_owner);
    return self;
}

- (void)endEncoding {
    _copies.writeBack(_commands, _owner->_hazards);
    _times.end(_owner);
    [super endEncoding];
}

- (void)refuse:(SEL)method { [_owner fail:NSStringFromSelector(method)]; }
- (void)takeArguments:(const StageArguments &)table { _arguments.takeBindings(table, _owner->_upkeep); }
- (NSUInteger)getType { return 1; }                    // compute, as the base class numbers its encoders
- (MTLDispatchType)dispatchType { return _type; }

// ---- arguments

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline {
    AdrenoComputePipeline *next = (AdrenoComputePipeline *)pipeline;
    if (next == _pipeline) return;
    _owner->_upkeep.retain(next);
    _pipeline = next;
    _arguments.rewrite();
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    AdrenoBuffer *bound = (AdrenoBuffer *)buffer;
    _owner->_upkeep.retain(bound);
    _arguments.setBuffer(bound, offset, index);
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index { _arguments.setBufferOffset(offset, index); }
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger[])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    _arguments.setBytes(_owner->_upkeep.copy(bytes, length), index);
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    AdrenoTexture *bound = (AdrenoTexture *)texture;
    _owner->_upkeep.retain(bound);
    _arguments.setTexture(bound, index);
}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setTexture:textures[i] atIndex:range.location + i];
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    AdrenoSampler *bound = (AdrenoSampler *)sampler;
    if (bound) _owner->_upkeep.retain(bound);
    _arguments.setSampler(bound ? bound->_slot : 0, index);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)min lodMaxClamp:(float)max atIndex:(NSUInteger)index {
    AdrenoSampler *bound = (AdrenoSampler *)sampler;
    if (bound) _owner->_upkeep.retain(bound);
    _arguments.setSampler(bound ? [bound slotWithLodMin:min max:max] : 0, index);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers
            lodMinClamps:(const float[])min
            lodMaxClamps:(const float[])max
               withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setSamplerState:samplers[i] lodMinClamp:min[i] lodMaxClamp:max[i] atIndex:range.location + i];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { _arguments.setThreadgroupMemory(uint32_t(length), index); }

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    _imageblock[0] = uint32_t(width);
    _imageblock[1] = uint32_t(height);
}

- (void)setStageInRegion:(MTLRegion)region {
    const uint32_t origin[] = {uint32_t(region.origin.x), uint32_t(region.origin.y), uint32_t(region.origin.z)};
    const uint32_t size[] = {uint32_t(region.size.width), uint32_t(region.size.height), uint32_t(region.size.depth)};
    std::ranges::copy(origin, _grid.origin);
    std::ranges::copy(size, _grid.size);
    _grid.regionAddress[0] = _grid.regionAddress[1] = 0;
    _arguments.rewrite();
}

- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)buffer indirectBufferOffset:(NSUInteger)offset {
    auto *region = (AdrenoBuffer *)buffer;
    static_assert(sizeof(MTLStageInRegionIndirectArguments) == sizeof _grid.origin + sizeof _grid.size);
    if (!region || buffer.device != _device || offset % 4 || offset > buffer.length ||
        buffer.length - offset < sizeof(MTLStageInRegionIndirectArguments))
        return [_owner fail:@"invalid indirect stage-in region"];
    _owner->_upkeep.retain(region);
    [self reach:region->_memory written:false];
    // Earlier GPU work can still be computing the region when we encode it.
    const uint64_t pointer = region->_address + offset;
    memcpy(_grid.regionAddress, &pointer, sizeof pointer);
    _arguments.rewrite();
}

// ---- ray tracing

- (void)setTable:(AdrenoFunctionTable *)table atIndex:(NSUInteger)index __attribute__((objc_direct)) {
    bind(_arguments, _owner->_upkeep, table, index, [&](AdrenoMemory *memory) { [self reach:memory written:true]; });
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)table atBufferIndex:(NSUInteger)index {
    [self setTable:(AdrenoVisibleFunctionTable *)table atIndex:index];
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])tables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setVisibleFunctionTable:tables[i] atBufferIndex:range.location + i];
}
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)table atBufferIndex:(NSUInteger)index {
    [self setTable:(AdrenoIntersectionFunctionTable *)table atIndex:index];
}
- (void)setIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])tables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setIntersectionFunctionTable:tables[i] atBufferIndex:range.location + i];
}
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)structure atBufferIndex:(NSUInteger)index {
    AdrenoAccelerationStructure *bound = (AdrenoAccelerationStructure *)structure;
    _owner->_upkeep.retain(bound);
    _arguments.setAddress(bound ? bound->_address : 0, bound ? bound->_memory : nil, index);
}

// ---- dispatching

- (void)rebind __attribute__((objc_direct)) {
    _bound = nil;
    _arguments.rewrite();
}
// Ahead of everything recorded that is not a dispatch the shelf was told of.
- (void)clearShelf __attribute__((objc_direct)) {
    if (_owner->_shelf.finish(_owner)) [self rebind];
}

// Brings a copy up to date, once: nothing but a dispatch of this encoder that has the rows as a buffer could change them after that.
- (void)refresh:(AdrenoTexture *)texture written:(bool)written __attribute__((objc_direct)) {
    if (!_copies.add(texture, written)) return;
    [self clearShelf];
    [texture refreshIn:_commands after:_owner->_hazards];
    _owner->_hazards.beginScope();
    _bound = nil;
    _arguments.rewrite();
}

// What a dispatch of KERNEL has with threadgroups or, for want of its own, imageblocks of SIZE.
- (uint32_t)threadgroupBytes:(AdrenoComputePipeline *)kernel size:(const uint32_t *)size __attribute__((objc_direct)) {
    if (!kernel) return 0;
    const shader::Arguments &used = kernel->_kernel.arguments;
    const uint32_t bytes = ((kernel->_threadgroupBytes + 15) & ~15u) + _arguments.threadgroupBytes(used);
    return used.imageblock ? bytes + (_imageblock[0] ?: size[0]) * (_imageblock[1] ?: size[1]) * kernel->_kernel.imageblockBytes : bytes;
}

// The shader::Assumptions of KERNEL that a dispatch over GRID threads, zero where unknown, does not bear out. Where its rows are not
// wide the answer is also about TallColumns, which the variant of KERNEL for that case goes by.
- (uint32_t)refutedFor:(AdrenoComputePipeline *)kernel size:(const uint32_t *)size grid:(const uint32_t *)grid __attribute__((objc_direct)) {
    const uint32_t assumed = kernel ? kernel->_assumes : 0;
    uint32_t refuted = 0;
    if (assumed & shader::LowMemoryOnly && [self threadgroupBytes:kernel size:size] > shader::lowThreadgroupMemory) refuted |= shader::LowMemoryOnly;
    // A threadgroup at the edge of a grid has what is left.
    const auto whole = [&](unsigned axis) { return grid[axis] && !(size[axis] % kernel.threadExecutionWidth) && !(grid[axis] % kernel.threadExecutionWidth); };
    if (assumed & (shader::WideRows | shader::TallColumns)) {
        if (assumed & shader::WideRows && !whole(0)) refuted |= shader::WideRows;
        if ((assumed & shader::TallColumns || refuted & shader::WideRows) && !(size[0] == 1 && whole(1))) refuted |= shader::TallColumns;
    }
    if (assumed & shader::WholeGroups)
        for (unsigned i = 0; i < 3; ++i) if (!grid[i] || !size[i] || grid[i] % size[i]) refuted |= shader::WholeGroups;
    if (assumed & shader::BuffersApart && _arguments.overlap(kernel->_readsApart, kernel->_writesApart)) refuted |= shader::BuffersApart;
    if (assumed & shader::LongParameters && !_arguments.reach(kernel->_readsAhead, kernel->_aheadBytes)) refuted |= shader::LongParameters;
    return refuted;
}

- (void)dispatch:(const adreno::Dispatch &)asked indirect:(AdrenoBuffer *)indirect __attribute__((objc_direct)) {
    if (!_pipeline) return [_owner fail:@"a dispatch without a compute pipeline"];
    Hazards &hazards = _owner->_hazards;
    if (_arguments.changed()) _coded = [_pipeline pipelineForCodedTextures:_arguments.coded(_pipeline->_kernel.arguments) in:_owner];
    const uint32_t *size = asked.threadsPerThreadgroup;
    AdrenoComputePipeline *fitting = [_coded pipelineForThreadgroup:MTLSizeMake(size[0], size[1], size[2]) in:_owner];
    if (fitting && fitting->_assumes)
        fitting = [fitting pipelineWithout:[self refutedFor:fitting size:size grid:asked.threadsPerGrid[0] ? asked.threadsPerGrid : size] in:_owner];
    if (!fitting) return;
    if (AdrenoComputePipeline *made = [fitting madeFor:asked bytes:[self threadgroupBytes:fitting size:size]]; made && ![self refutedFor:made size:size grid:size])
        fitting = made;
    const shader::Arguments &used = fitting->_kernel.arguments;

    _arguments.forEachCopy(used, [&](AdrenoTexture *__unsafe_unretained texture, bool written) { [self refresh:texture written:written]; });
    Shelf &shelf = _owner->_shelf;
    const uint32_t *grid = asked.threadsPerGrid[0] ? asked.threadsPerGrid : asked.threadgroups;
    const uint64_t threads = uint64_t(grid[0]) * grid[1] * grid[2] * (asked.threadsPerGrid[0] ? 1 : uint64_t(size[0]) * size[1] * size[2]);
    if (indirect || _type != MTLDispatchTypeSerial || !_indirect.entries().empty()) [self clearShelf];
    else if (shelf.dispatch(_owner, _commands, _pipeline, fitting, _arguments, threads)) [self rebind];
    if (fitting != _bound) {
        vkCmdBindPipeline(_commands, VK_PIPELINE_BIND_POINT_COMPUTE, fitting->_pipeline);
        _arguments.rewrite();
    }
    [_programCapture recordPipeline:fitting->_pipeline computeType:nil];
    _bound = fitting;
    if (_type == MTLDispatchTypeSerial) hazards.beginScope();
    _arguments.forEachMemory(used, [&](AdrenoMemory *__unsafe_unretained memory, bool written) {
        hazards.access(memory, bit(UnitCompute), written ? bit(UnitCompute) : 0);
    });
    hazards.access(_indirect);
    if (indirect) hazards.access(indirect->_memory, bit(UnitCommand), 0);
    record(_commands, hazards.take());

    if (used.readsGrid && memcmp(asked.threadsPerGrid, _grid.threads, sizeof _grid.threads)) {
        memcpy(_grid.threads, asked.threadsPerGrid, sizeof _grid.threads);
        _arguments.rewrite();
    }
    const uint32_t declared = (_bound->_threadgroupBytes + 15) & ~15u;
    uint32_t shared = declared + _arguments.threadgroupBytes(used);
    if (used.imageblock) {
        shader::Imageblock block = {
            .address = shared,
            .bytes = _bound->_kernel.imageblockBytes,
            .size = {_imageblock[0] ?: size[0], _imageblock[1] ?: size[1]},
        };
        shared += block.size[0] * block.size[1] * block.bytes;
        if (memcmp(&block, &_block, sizeof block)) {
            _block = block;
            _arguments.rewrite();
        }
    }
    if (_arguments.changed()) {
        const uint64_t record = shelf.open() ?
            _arguments.write(_owner->_upkeep, _bound->_kernel, &_grid, declared, nullptr, 0, &_block, nullptr, 0, nullptr,
                             [&](const BoundBuffer &buffer) { return shelf.address(buffer); }) :
            _arguments.write(_owner->_upkeep, _bound->_kernel, &_grid, declared, nullptr, 0, &_block);
        vkCmdPushConstants(_commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute),
                           sizeof record, &record);
    }
    adreno::Dispatch dispatch = asked;
    dispatch.threadgroupBytes = shared;
    if (const auto packed = shader::Packed::of(fitting->_packed); packed.shift) {
        dispatch.threadsPerThreadgroup[2] <<= packed.shift;
        dispatch.threadgroups[packed.axis] >>= packed.shift;
        dispatch.threadgroupBytes <<= packed.shift;
        if (shared) vkCmdPushConstants(_commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL, shader::packedStrideOffset, sizeof shared, &shared);
    }
    adreno::dispatch(_commands, dispatch);
}

- (void)dispatchThreadgroups:(MTLSize)threadgroups threadsPerThreadgroup:(MTLSize)threads {
    const adreno::Dispatch dispatch = {
        .threadsPerThreadgroup = {uint32_t(threads.width), uint32_t(threads.height), uint32_t(threads.depth)},
        .threadgroups = {uint32_t(threadgroups.width), uint32_t(threadgroups.height), uint32_t(threadgroups.depth)},
    };
    [self dispatch:dispatch indirect:nil];
}
- (void)dispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)threads {
    if (grid.width % threads.width == 0 && grid.height % threads.height == 0 && grid.depth % threads.depth == 0) {
        const MTLSize threadgroups = {grid.width / threads.width, grid.height / threads.height, grid.depth / threads.depth};
        return [self dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads];
    }
    const adreno::Dispatch dispatch = {
        .threadsPerThreadgroup = {uint32_t(threads.width), uint32_t(threads.height), uint32_t(threads.depth)},
        .threadsPerGrid = {uint32_t(grid.width), uint32_t(grid.height), uint32_t(grid.depth)},
    };
    [self dispatch:dispatch indirect:nil];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer
                          indirectBufferOffset:(NSUInteger)offset
                         threadsPerThreadgroup:(MTLSize)threads {
    AdrenoBuffer *indirect = (AdrenoBuffer *)buffer;
    _owner->_upkeep.retain(indirect);
    const adreno::Dispatch dispatch = {
        .threadsPerThreadgroup = {uint32_t(threads.width), uint32_t(threads.height), uint32_t(threads.depth)},
        .indirect = indirect->_address + offset,
    };
    [self dispatch:dispatch indirect:indirect];
}

// MTLDispatchThreadsIndirectArguments contains both the grid and the group dimensions. Neither is available to the CPU.
// Reuse the command patch shader to set the grid, the partial last group, and the driver's workgroup parameters together.
- (void)dispatchThreadsAtAddress:(MTLGPUAddress)address {
    static_assert(sizeof(MTLDispatchThreadsIndirectArguments) == sizeof(shader::CommandSlot::numbers));
    if (!_pipeline || !address || address % 4) return [_owner fail:@"invalid indirect thread dispatch"];
    adreno::Device *gpu = _device->_gpu;
    if (!adreno::canPatchCommands(gpu)) return [_owner failWithoutMemoryFor:@"indirect dispatch pipeline"];
    [self clearShelf];
    AdrenoComputePipeline *kernel = [_pipeline pipelineForCodedTextures:_arguments.coded(_pipeline->_kernel.arguments) in:_owner];
    const uint32_t exact[3] = {uint32_t(_pipeline->_requiredThreads.width), uint32_t(_pipeline->_requiredThreads.height), uint32_t(_pipeline->_requiredThreads.depth)};
    const uint32_t unknown[3] = {};
    kernel = [kernel pipelineWithout:[self refutedFor:kernel size:exact grid:unknown] in:_owner];
    if (!kernel) return;
    const auto &stage = kernel->_kernel;
    const auto &used = stage.arguments;
    _arguments.forEachCopy(used, [&](AdrenoTexture *__unsafe_unretained texture, bool written) { [self refresh:texture written:written]; });
    Upkeep &upkeep = _owner->_upkeep;
    upkeep.retain(kernel);
    const uint32_t declared = (kernel->_threadgroupBytes + 15) & ~15u;
    uint32_t shared = declared + _arguments.threadgroupBytes(used);
    const MTLSize required = kernel->_requiredThreads;
    if (used.imageblock) {
        _block = {.address = shared, .bytes = stage.imageblockBytes,
                  .size = {_imageblock[0] ?: uint32_t(required.width), _imageblock[1] ?: uint32_t(required.height)}};
        if (!_block.size[0] || !_block.size[1]) return [_owner fail:@"indirect dispatch needs explicit imageblock dimensions"];
        shared += _block.size[0] * _block.size[1] * _block.bytes;
    }
    if (shared > _device.maxThreadgroupMemoryLength) return [_owner fail:@"indirect dispatch exceeds threadgroup memory"];
    const shader::CommandSlot slot = {.kind = shader::CommandSlot::DispatchThreads};
    const auto head = upkeep.copy(&slot, sizeof slot);
    const uint64_t arguments = _arguments.write(upkeep, stage, &_grid, declared, nullptr, 0, &_block);
    constexpr size_t wordBytes = (4 * shader::dispatchWords + 15) & ~15u;
    const auto packet = upkeep.allocate(wordBytes + adreno::driverParameterBytes);
    if (!packet.contents || !head.contents) return;
    alignas(16) uint32_t words[(wordBytes + adreno::driverParameterBytes) / 4] = {};
    const uint32_t mode = adreno::prepareDispatch(gpu, kernel->_pipeline, words, reinterpret_cast<char *>(words) + wordBytes);
    memcpy(packet.contents, words, sizeof words);
    const shader::CommandPatch patch = {
        .slot = head.address, .records = {arguments}, .out = packet.address,
        .driverParameters = packet.address + wordBytes, .dispatchParameters = address,
        .declaredBytes = shared, .grid = used.readsGrid ? used.gridOffset() : 0,
        .threads = {uint32_t(required.width), uint32_t(required.height), uint32_t(required.depth)},
        .leastThreads = 1, .mostThreads = uint32_t(kernel.maxTotalThreadsPerThreadgroup), .constantMode = mode,
    };
    const auto step = upkeep.copy(&patch, sizeof patch);
    if (!step.contents) return;
    Hazards &hazards = _owner->_hazards;
    if (_type == MTLDispatchTypeSerial) hazards.beginScope();
    record(_commands, hazards.take());
    adreno::patchCommands(gpu, _commands, step.address, 1);
    hazards.beginScope();
    hazards.wait(bit(UnitCompute), bit(UnitCommand) | bit(UnitCompute));
    _arguments.forEachMemory(used, [&](AdrenoMemory *__unsafe_unretained memory, bool written) {
        hazards.access(memory, bit(UnitCompute), written ? bit(UnitCompute) : 0);
    });
    hazards.access(_indirect);
    record(_commands, hazards.take());
    [_programCapture recordPipeline:kernel->_pipeline computeType:nil];
    vkCmdBindPipeline(_commands, VK_PIPELINE_BIND_POINT_COMPUTE, kernel->_pipeline);
    vkCmdPushConstants(_commands, gpu->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute),
                       sizeof arguments, &arguments);
    adreno::dispatchEncoded(_commands, packet.address, packet.address + wordBytes);
    _bound = nil;
    _arguments.rewrite();
}

// Commands that the GPU encoded, or chooses from: one dispatch for each kernel that each of them could have. A step ahead of them has the
// dispatches do what the commands say, see shader::CommandPatch.
- (void)record:(AdrenoIndirectCommands *)commands
         range:(NSRange)range
        within:(AdrenoBuffer *)limits
        offset:(NSUInteger)offset __attribute__((objc_direct)) {
    adreno::Device *gpu = _device->_gpu;
    Hazards &hazards = _owner->_hazards;
    Upkeep &upkeep = _owner->_upkeep;
    if (commands->_onlyCalls) return [_owner fail:commands->_onlyCalls];
    if (commands->_compute.empty() || NSMaxRange(range) > commands->_list.count) return [_owner fail:@"commands outside of an indirect command buffer"];
    if (!adreno::canPatchCommands(gpu)) return [_owner failWithoutMemoryFor:@"a pipeline"];
    [self clearShelf];

    struct Kernel {
        AdrenoComputePipeline *__unsafe_unretained asked, *__unsafe_unretained pipeline;
        uint32_t declared;
        uint64_t record;                               // of all commands, when none of them changes it
    };
    std::vector<Kernel> kernels;
    const auto add = [&](AdrenoComputePipeline *asked) {
        const shader::Arguments &used = asked->_kernel.arguments;
        if (used.imageblock) return logRefusal(@"an imageblock in an indirect command buffer");
        AdrenoComputePipeline *pipeline = [asked pipelineForCodedTextures:_arguments.coded(used) in:_owner];
        pipeline = [pipeline pipelineWithout:shader::EveryAssumption in:_owner];                    // only the GPU knows what the commands ask for
        if (!pipeline) return;
        upkeep.retain(asked);
        kernels.push_back({asked, pipeline, (pipeline->_threadgroupBytes + 15) & ~15u, 0});
    };
    if (commands->_inheritsPipeline) {
        if (!_pipeline) return [_owner fail:@"a dispatch without a compute pipeline"];
        add(_pipeline);
    } else for (id one : [commands pipelinesOfClass:AdrenoComputePipeline.class]) add((AdrenoComputePipeline *)one);
    const size_t count = range.length * kernels.size();
    if (!count) return;
    if (count > 1 << 16) return [_owner fail:@"too many pipelines for so many commands"];

    for (const Kernel &kernel : kernels)
        _arguments.forEachCopy(kernel.pipeline->_kernel.arguments, [&](AdrenoTexture *__unsafe_unretained texture, bool written) { [self refresh:texture written:written]; });
    const Slice patches = upkeep.allocate(count * sizeof(shader::CommandPatch));
    constexpr size_t wordBytes = (4 * shader::dispatchWords + 15) & ~15u, packetBytes = wordBytes + adreno::driverParameterBytes;
    const Slice packets = upkeep.allocate(count * packetBytes);
    if (!patches.contents || !packets.contents) return;

    const uint64_t within = limits ? limits->_address + offset : 0;
    size_t n = 0;
    std::vector<uint64_t> records(count);
    for (NSUInteger i = 0; i < range.length; i++)
        for (Kernel &kernel : kernels) {
            const StageInterface &stage = kernel.pipeline->_kernel;
            const shader::Arguments &used = stage.arguments;
            shader::CommandPatch patch = [commands patchFor:range.location + i within:within];
            [commands describe:stage as:0 in:patch];
            const bool own = patch.settable[0] || used.threadgroupBuffers || used.readsGrid;
            if (own || !i) kernel.record = _arguments.write(upkeep, stage, &_grid, kernel.declared, nullptr, 0, &_block);
            records[n] = kernel.record;

            char *words = static_cast<char *>(packets.contents) + n * packetBytes;
            const MTLSize required = kernel.pipeline->_requiredThreads;
            patch.pipeline = commands->_inheritsPipeline ? 0 : kernel.asked.commandNumber;
            patch.records[0] = kernel.record;
            patch.out = packets.address + n * packetBytes;
            patch.driverParameters = patch.out + wordBytes;
            patch.threadgroupOffsets = used.threadgroupOffset(0);
            patch.declaredBytes = kernel.declared;
            patch.grid = used.readsGrid ? used.gridOffset() : 0;
            patch.threads[0] = uint32_t(required.width);
            patch.threads[1] = uint32_t(required.height);
            patch.threads[2] = uint32_t(required.depth);
            patch.leastThreads = 1;
            patch.mostThreads = uint32_t(kernel.pipeline.maxTotalThreadsPerThreadgroup);
            alignas(16) uint32_t packet[packetBytes / 4] = {};
            patch.constantMode = adreno::prepareDispatch(gpu, kernel.pipeline->_pipeline, packet, reinterpret_cast<char *>(packet) + wordBytes);
            memcpy(words, packet, sizeof packet);
            static_cast<shader::CommandPatch *>(patches.contents)[n++] = patch;
        }

    if (_type == MTLDispatchTypeSerial) hazards.beginScope();
    hazards.access(commands->_store->_memory, bit(UnitCompute), 0);
    if (limits) hazards.access(limits->_memory, bit(UnitCompute), 0);
    record(_commands, hazards.take());
    adreno::patchCommands(gpu, _commands, patches.address, uint32_t(count));

    hazards.beginScope();
    hazards.wait(bit(UnitCompute), bit(UnitCommand) | bit(UnitCompute));
    for (const Kernel &kernel : kernels)
        _arguments.forEachMemory(kernel.pipeline->_kernel.arguments, [&](AdrenoMemory *__unsafe_unretained memory, bool written) {
            hazards.access(memory, bit(UnitCompute), written ? bit(UnitCompute) : 0);
        });
    hazards.access(_indirect);
    record(_commands, hazards.take());
    AdrenoComputePipeline *__unsafe_unretained bound = nil;
    for (n = 0; n < count; n++) {
        AdrenoComputePipeline *__unsafe_unretained pipeline = kernels[n % kernels.size()].pipeline;
        [_programCapture recordPipeline:pipeline->_pipeline computeType:nil];
        if (pipeline != bound) vkCmdBindPipeline(_commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->_pipeline);
        bound = pipeline;
        vkCmdPushConstants(_commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute),
                           sizeof records[n], &records[n]);
        const uint64_t words = packets.address + n * packetBytes;
        adreno::dispatchEncoded(_commands, words, words + wordBytes);
    }
    _bound = nil;
    _arguments.rewrite();
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer
                 indirectBuffer:(id<MTLBuffer>)range
           indirectBufferOffset:(NSUInteger)offset {
    AdrenoIndirectCommands *commands = (AdrenoIndirectCommands *)buffer;
    AdrenoBuffer *limits = (AdrenoBuffer *)range;
    _owner->_upkeep.retain((id)commands);
    _owner->_upkeep.retain(limits);
    [self record:commands range:NSMakeRange(0, commands->_list.count) within:limits offset:offset];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    AdrenoIndirectCommands *commands = (AdrenoIndirectCommands *)buffer;
    _owner->_upkeep.retain((id)commands);
    if (commands->_named) return [self record:commands range:range within:nil offset:0];
    const StageArguments arguments = _arguments;
    const shader::Grid grid = _grid;
    AdrenoComputePipeline *pipeline = _pipeline;
    if (![commands executeRange:range inComputeEncoder:self]) [self refuse:_cmd];
    _arguments = arguments;
    _grid = grid;
    _pipeline = pipeline;
    _arguments.rewrite();
}

// ---- what dispatches reach without being given it

- (void)reach:(AdrenoMemory *)memory written:(bool)written __attribute__((objc_direct)) {
    Access &access = _indirect[memory];
    access.reads = bit(UnitCompute);
    if (written) access.writes = bit(UnitCompute);
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if ([(id)resource isKindOfClass:AdrenoIndirectCommands.class]) {
        _owner->_upkeep.retain((id)resource);
        resource = ((AdrenoIndirectCommands *)resource)->_store;
    }
    if (![(id)resource isKindOfClass:AdrenoResource.class]) return _owner->_upkeep.retain((id)resource);
    AdrenoResource *used = (AdrenoResource *)resource;
    _owner->_upkeep.retain(used);
    if ([(id)used isKindOfClass:AdrenoTexture.class] && ((AdrenoTexture *)used)->_copied)
        [self refresh:(AdrenoTexture *)used written:usage & MTLResourceUsageWrite];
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
- (void)useResidencySet:(id<MTLResidencySet>)set { [_owner useResidencySet:set]; }
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count {
    [_owner useResidencySets:sets count:count];
}

// ---- order

- (void)waitFor:(Units)units before:(Units)work {
    _owner->_hazards.beginScope();
    _owner->_hazards.wait(units, work);
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope { [self waitFor:bit(UnitCompute) before:bit(UnitCompute)]; }
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count {
    [self waitFor:bit(UnitCompute) before:bit(UnitCompute)];
}
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before { [self waitFor:everyUnit before:bit(UnitCommand) | bit(UnitCompute)]; }
- (void)waitForFence:(id<MTLFence>)fence { [_owner waitForFence:(AdrenoFence *)fence before:bit(UnitCommand) | bit(UnitCompute)]; }
- (void)updateFence:(id<MTLFence>)fence { [_owner updateFence:(AdrenoFence *)fence after:bit(UnitCompute)]; }
- (void)insertSplit {}
- (void)setThreadgroupPackingDisabled:(BOOL)disabled {}

REFUSED(sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)buffer atSampleIndex:(NSUInteger)index withBarrier:(BOOL)barrier)

// The stride of a stage-in buffer is compiled into the function.
REFUSED(setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index)
REFUSED(setBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index)
REFUSED(setBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger[])offsets
  attributeStrides:(const NSUInteger[])strides withRange:(NSRange)range)
REFUSED(setBytes:(const void *)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index)

// Dispatches that run while, or if, a value in memory says so.
REFUSED(encodeStartWhile:(id<MTLBuffer>)buffer offset:(NSUInteger)offset comparison:(NSUInteger)comparison referenceValue:(uint32_t)value)
REFUSED(encodeStartIf:(id<MTLBuffer>)buffer offset:(NSUInteger)offset comparison:(NSUInteger)comparison referenceValue:(uint32_t)value)
- (BOOL)encodeEndWhile { return NO; }
- (BOOL)encodeEndIf { return NO; }

- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index {
    AdrenoBuffer *all = _device->_everywhere;
    if (index >= 31 || !all || buffer >= all->_length) return [self refuse:_cmd];
    _arguments.setBuffer(buffer ? all : nil, buffer, index);
}
REFUSED_OBJECT(newKernelDebugInfo)

@end
