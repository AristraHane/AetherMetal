// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "IndirectCommands.h"
#import "ComputeEncoder.h"
#import "RenderEncoder.h"

#include <algorithm>
#include <array>

using shader::CommandSlot;

namespace {

// What a command can set, in the order it is set.
enum Setting : uint32_t {
    SetPipeline, SetRegion, SetVertexBuffer = 0x100, SetFragmentBuffer = 0x200, SetKernelBuffer = 0x300, SetThreadgroupMemory = 0x400,
};

}  // namespace

@interface AdrenoIndirectRenderCommand : _MTLIndirectRenderCommand
- (instancetype)initWithCommands:(AdrenoIndirectCommands *)commands index:(NSUInteger)index;
@end
@interface AdrenoIndirectComputeCommand : _MTLIndirectComputeCommand
- (instancetype)initWithCommands:(AdrenoIndirectCommands *)commands index:(NSUInteger)index;
@end

@implementation AdrenoIndirectCommands {
    AdrenoDevice *__unsafe_unretained _device;
    MTLResourceOptions _options;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                    descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                         count:(NSUInteger)count
                       options:(MTLResourceOptions)options {
    if (!(self = [super init])) return nil;
    _device = device;
    _options = options;
    constexpr MTLIndirectCommandType dispatches = MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
    if (descriptor.commandTypes & dispatches) _compute.resize(count);
    else _render.resize(count);

    _inheritsPipeline = descriptor.inheritPipelineState;
    _inheritsBuffers = descriptor.inheritBuffers;
    const NSUInteger first = _render.empty() ? descriptor.maxKernelBufferBindCount : descriptor.maxVertexBufferBindCount;
    _bufferCounts[0] = uint32_t(std::min<NSUInteger>(first, 31));
    _bufferCounts[1] = _render.empty() ? 0 : uint32_t(std::min<NSUInteger>(descriptor.maxFragmentBufferBindCount, 31));
    _threadgroupCount = _render.empty() ? uint32_t(std::min<NSUInteger>(descriptor.maxKernelThreadgroupMemoryBindCount, 31)) : 0;
    _list.count = uint32_t(count);
    _list.secondBuffers = sizeof(CommandSlot) + 8 * _bufferCounts[0];
    _list.threadgroups = _list.secondBuffers + 8 * _bufferCounts[1];
    _list.stride = (_list.threadgroups + 4 * _threadgroupCount + 7) & ~7u;
    _store = [[AdrenoBuffer alloc] initWithDevice:device
                                           length:sizeof _list + count * _list.stride
                                          options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
    if (!_store) return nil;
    memcpy(_store.contents, &_list, sizeof _list);     // the memory is zero, and so are the commands
    _pipelines = [NSMutableSet new];
    return self;
}

// ---- the commands in memory

- (char *)slot:(NSUInteger)index __attribute__((objc_direct)) {
    return static_cast<char *>(_store.contents) + sizeof _list + index * _list.stride;
}

- (void)command:(NSUInteger)index pipeline:(id)pipeline name:(uint64_t)name __attribute__((objc_direct)) {
    @synchronized(_pipelines) { [_pipelines addObject:pipeline]; }
    memcpy([self slot:index] + offsetof(CommandSlot, pipeline), &name, sizeof name);
}
- (void)command:(NSUInteger)index
         buffer:(id<MTLBuffer>)buffer
         offset:(NSUInteger)offset
             at:(NSUInteger)n
        ofStage:(unsigned)stage __attribute__((objc_direct)) {
    if (n >= _bufferCounts[stage]) return;
    const uint64_t address = buffer ? ((AdrenoBuffer *)buffer)->_address + offset : 0;
    memcpy([self slot:index] + (stage ? _list.secondBuffers : sizeof(CommandSlot)) + 8 * n, &address, sizeof address);
}
- (void)command:(NSUInteger)index threadgroupMemory:(NSUInteger)bytes at:(NSUInteger)n __attribute__((objc_direct)) {
    const uint32_t length = uint32_t(bytes);
    if (n < _threadgroupCount) memcpy([self slot:index] + _list.threadgroups + 4 * n, &length, sizeof length);
}
- (void)command:(NSUInteger)index barrier:(uint32_t)barrier __attribute__((objc_direct)) {
    memcpy([self slot:index] + offsetof(CommandSlot, barrier), &barrier, sizeof barrier);
}
- (void)command:(NSUInteger)index
           kind:(uint32_t)kind
        numbers:(std::array<NSUInteger, 6>)numbers
        indices:(uint64_t)indices __attribute__((objc_direct)) {
    CommandSlot command = {.kind = kind, .indices = indices};
    std::ranges::copy(numbers, command.numbers);
    char *slot = [self slot:index];
    memcpy(slot + offsetof(CommandSlot, numbers), command.numbers, sizeof command - offsetof(CommandSlot, numbers));
    memcpy(slot + offsetof(CommandSlot, kind), &kind, sizeof kind);
}
- (void)command:(NSUInteger)index
           kind:(uint32_t)kind
           type:(MTLPrimitiveType)type
        numbers:(std::array<NSUInteger, 5>)n
        indices:(uint64_t)indices __attribute__((objc_direct)) {
    if (type < shader::primitives) _draws |= shader::drawVariant(kind, uint32_t(type));
    [self command:index kind:kind numbers:{NSUInteger(type), n[0], n[1], n[2], n[3], n[4]} indices:indices];
}
- (void)eraseCommand:(NSUInteger)index __attribute__((objc_direct)) { memset([self slot:index], 0, _list.stride); }

- (std::vector<id>)pipelinesOfClass:(Class)kind {
    std::vector<id> found;
    if (_inheritsPipeline) return found;
    @synchronized(_pipelines) {
        for (id one in _pipelines) found.push_back(one);
    }
    if (_named)
        for (id one : namedPipelines(kind))
            if (std::ranges::find(found, one) == found.end()) found.push_back(one);
    return found;
}
- (shader::CommandPatch)patchFor:(NSUInteger)index within:(uint64_t)range {
    return {
        .slot = _store->_address + sizeof _list + index * _list.stride,
        .range = range,
        .index = uint32_t(index),
        .sources = {sizeof(CommandSlot), _list.secondBuffers},
        .lengths = _list.threadgroups,
    };
}
- (void)describe:(const StageInterface &)stage as:(unsigned)n in:(shader::CommandPatch &)patch {
    patch.buffers[n] = stage.arguments.buffers;
    patch.settable[n] = _inheritsBuffers ? 0 : stage.arguments.buffers & ((1u << _bufferCounts[n]) - 1);
    if (n == 0) patch.threadgroupBuffers = stage.arguments.threadgroupBuffers & ((1u << _threadgroupCount) - 1);
}
- (uint32_t)drawVariants { return _draws | (_named ? encodedDraws() : 0); }

- (NSUInteger)size { return std::max(_render.size(), _compute.size()); }

- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)index {
    return index < _render.size() ? [[AdrenoIndirectRenderCommand alloc] initWithCommands:self index:index] : nil;
}
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)index {
    return index < _compute.size() ? [[AdrenoIndirectComputeCommand alloc] initWithCommands:self index:index] : nil;
}

- (void)resetWithRange:(NSRange)range {
    for (NSUInteger i = range.location; i < NSMaxRange(range); i++) {
        if (i < _render.size()) _render[i] = {};
        if (i < _compute.size()) _compute[i] = {};
        if (i < _list.count) [self eraseCommand:i];
    }
}

- (void)copyRange:(NSRange)range to:(AdrenoIndirectCommands *)other at:(NSUInteger)index {
    const auto copy = [&](const auto &from, auto &to) {
        if (NSMaxRange(range) <= from.size() && index + range.length <= to.size())
            std::copy_n(from.begin() + range.location, range.length, to.begin() + index);
    };
    copy(_render, other->_render);
    copy(_compute, other->_compute);
    other->_refused = other->_refused ?: _refused;
    other->_onlyCalls = other->_onlyCalls ?: _onlyCalls;
    other->_draws |= _draws;
    @synchronized(_pipelines) {
        @synchronized(other->_pipelines) { [other->_pipelines unionSet:_pipelines]; }
    }
}

- (bool)executeRange:(NSRange)range inRenderEncoder:(AdrenoRenderEncoder *)encoder {
    if (_refused || NSMaxRange(range) > _render.size()) return false;
    for (NSUInteger i = range.location; i < NSMaxRange(range); i++) {
        const auto &command = _render[i];
        if (!command.run) continue;
        for (const auto &[setting, call] : command.state) call(encoder);
        command.run(encoder);
    }
    return true;
}

- (bool)executeRange:(NSRange)range inComputeEncoder:(AdrenoComputeEncoder *)encoder {
    if (_refused || NSMaxRange(range) > _compute.size()) return false;
    for (NSUInteger i = range.location; i < NSMaxRange(range); i++) {
        const auto &command = _compute[i];
        if (command.barrier) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        if (!command.run) continue;
        for (const auto &[setting, call] : command.state) call(encoder);
        command.run(encoder);
    }
    return true;
}

- (id<MTLDevice>)device { return _device; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLStorageMode)storageMode { return MTLStorageMode((_options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift); }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheMode(_options & MTLResourceCPUCacheModeMask); }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeUntracked; }
- (NSUInteger)allocatedSize { return _store.allocatedSize; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource { return NO; }
- (BOOL)doesAliasAnyResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count { return NO; }
- (BOOL)doesAliasAllResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count { return NO; }
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (void)waitUntilComplete {}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)token { return KERN_NOT_SUPPORTED; }

- (MTLResourceID)gpuResourceID {
    _named = true;
    return {_store->_address};
}
- (uint64_t)gpuHandle { return self.gpuResourceID._impl; }
- (uint64_t)uniqueIdentifier { return 0; }
- (void)getHeader:(void **)header headerSize:(NSUInteger *)size {
    *header = nullptr;
    *size = 0;
}

@end

// ---- render commands

@implementation AdrenoIndirectRenderCommand {
    AdrenoIndirectCommands *_commands;
    NSUInteger _index;
}

- (instancetype)initWithCommands:(AdrenoIndirectCommands *)commands index:(NSUInteger)index {
    if ((self = [super init])) {
        _commands = commands;
        _index = index;
    }
    return self;
}

using RenderCall = IndirectCommand<AdrenoRenderEncoder *>::Call;
- (void)set:(uint32_t)setting to:(RenderCall)call __attribute__((objc_direct)) { _commands->_render[_index].state[setting] = std::move(call); }
- (void)run:(RenderCall)call __attribute__((objc_direct)) { _commands->_render[_index].run = std::move(call); }
- (void)refuse:(SEL)method {
    _commands->_refused = NSStringFromSelector(method);
    logRefusal([@"indirect command buffer: " stringByAppendingString:_commands->_refused]);
}

- (void)keepAsCall:(SEL)method __attribute__((objc_direct)) { _commands->_onlyCalls = NSStringFromSelector(method); }

- (void)reset {
    _commands->_render[_index] = {};
    [_commands eraseCommand:_index];
}
- (void)setBarrier { _commands->_render[_index].barrier = true; }        // for mesh draws alone
- (void)clearBarrier { _commands->_render[_index].barrier = false; }

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline {
    [_commands command:_index pipeline:pipeline name:((AdrenoRenderPipeline *)pipeline).commandNumber];
    [self set:SetPipeline to:[=](AdrenoRenderEncoder *encoder) { [encoder setRenderPipelineState:pipeline]; }];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_commands command:_index buffer:buffer offset:offset at:index ofStage:0];
    [self set:SetVertexBuffer + index to:[=](AdrenoRenderEncoder *encoder) { [encoder setVertexBuffer:buffer offset:offset atIndex:index]; }];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    [self keepAsCall:_cmd];
    [self set:SetVertexBuffer + index to:[=](AdrenoRenderEncoder *encoder) {
        [encoder setVertexBuffer:buffer offset:offset attributeStride:stride atIndex:index];
    }];
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_commands command:_index buffer:buffer offset:offset at:index ofStage:1];
    [self set:SetFragmentBuffer + index to:[=](AdrenoRenderEncoder *encoder) { [encoder setFragmentBuffer:buffer offset:offset atIndex:index]; }];
}

- (void)drawPrimitives:(MTLPrimitiveType)type
           vertexStart:(NSUInteger)start
           vertexCount:(NSUInteger)count
         instanceCount:(NSUInteger)instances
          baseInstance:(NSUInteger)base {
    [_commands command:_index kind:CommandSlot::Draw type:type numbers:{count, instances, start, 0, base} indices:0];
    [self run:[=](AdrenoRenderEncoder *encoder) {
        [encoder drawPrimitives:type vertexStart:start vertexCount:count instanceCount:instances baseInstance:base];
    }];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(id<MTLBuffer>)buffer
            indexBufferOffset:(NSUInteger)offset
                instanceCount:(NSUInteger)instances
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    [_commands command:_index
                  kind:indices == MTLIndexTypeUInt16 ? CommandSlot::DrawIndexed16 : CommandSlot::DrawIndexed32
                  type:type
               numbers:{count, instances, 0, NSUInteger(baseVertex), baseInstance}
               indices:((AdrenoBuffer *)buffer)->_address + offset];
    [self run:[=](AdrenoRenderEncoder *encoder) {
        [encoder drawIndexedPrimitives:type indexCount:count indexType:indices indexBuffer:buffer indexBufferOffset:offset
                         instanceCount:instances baseVertex:baseVertex baseInstance:baseInstance];
    }];
}
- (void)drawPatches:(NSUInteger)controlPoints
                         patchStart:(NSUInteger)start
                         patchCount:(NSUInteger)count
                   patchIndexBuffer:(id<MTLBuffer>)indices
             patchIndexBufferOffset:(NSUInteger)indexOffset
                      instanceCount:(NSUInteger)instances
                       baseInstance:(NSUInteger)base
           tessellationFactorBuffer:(id<MTLBuffer>)factors
     tessellationFactorBufferOffset:(NSUInteger)factorOffset
tessellationFactorBufferInstanceStride:(NSUInteger)stride {
    [self keepAsCall:_cmd];
    [self run:[=](AdrenoRenderEncoder *encoder) {
        [encoder setTessellationFactorBuffer:factors offset:factorOffset instanceStride:stride];
        [encoder drawPatches:controlPoints patchStart:start patchCount:count patchIndexBuffer:indices patchIndexBufferOffset:indexOffset
               instanceCount:instances baseInstance:base];
    }];
}

// The state supportsExtendedIndirectRenderCommand is about; commands have the encoder's.
REFUSED(setDepthStencilState:(id<MTLDepthStencilState>)state)
REFUSED(setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp)
REFUSED(setDepthClipMode:(MTLDepthClipMode)mode)
REFUSED(setCullMode:(MTLCullMode)mode)
REFUSED(setFrontFacingWinding:(MTLWinding)winding)
REFUSED(setTriangleFillMode:(MTLTriangleFillMode)mode)

REFUSED(drawIndexedPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
          patchIndexBuffer:(id<MTLBuffer>)patches patchIndexBufferOffset:(NSUInteger)patchOffset
   controlPointIndexBuffer:(id<MTLBuffer>)indices controlPointIndexBufferOffset:(NSUInteger)indexOffset
             instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)base
  tessellationFactorBuffer:(id<MTLBuffer>)factors tessellationFactorBufferOffset:(NSUInteger)factorOffset
  tessellationFactorBufferInstanceStride:(NSUInteger)stride)
REFUSED(drawMeshThreadgroups:(MTLSize)groups threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh)
REFUSED(drawMeshThreads:(MTLSize)threads threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh)
REFUSED(setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index)
REFUSED(setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index)
REFUSED(setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index)

@end

// ---- compute commands

@implementation AdrenoIndirectComputeCommand {
    AdrenoIndirectCommands *_commands;
    NSUInteger _index;
}

- (instancetype)initWithCommands:(AdrenoIndirectCommands *)commands index:(NSUInteger)index {
    if ((self = [super init])) {
        _commands = commands;
        _index = index;
    }
    return self;
}

using ComputeCall = IndirectCommand<AdrenoComputeEncoder *>::Call;
- (void)set:(uint32_t)setting to:(ComputeCall)call __attribute__((objc_direct)) { _commands->_compute[_index].state[setting] = std::move(call); }
- (void)run:(ComputeCall)call __attribute__((objc_direct)) { _commands->_compute[_index].run = std::move(call); }
- (void)refuse:(SEL)method {
    _commands->_refused = NSStringFromSelector(method);
    logRefusal([@"indirect command buffer: " stringByAppendingString:_commands->_refused]);
}

- (void)reset {
    _commands->_compute[_index] = {};
    [_commands eraseCommand:_index];
}
- (void)setBarrier {
    _commands->_compute[_index].barrier = true;
    [_commands command:_index barrier:1];
}
- (void)clearBarrier {
    _commands->_compute[_index].barrier = false;
    [_commands command:_index barrier:0];
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline {
    [_commands command:_index pipeline:pipeline name:((AdrenoComputePipeline *)pipeline).commandNumber];
    [self set:SetPipeline to:[=](AdrenoComputeEncoder *encoder) { [encoder setComputePipelineState:pipeline]; }];
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_commands command:_index buffer:buffer offset:offset at:index ofStage:0];
    [self set:SetKernelBuffer + index to:[=](AdrenoComputeEncoder *encoder) { [encoder setBuffer:buffer offset:offset atIndex:index]; }];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    [_commands command:_index threadgroupMemory:length at:index];
    [self set:SetThreadgroupMemory + index to:[=](AdrenoComputeEncoder *encoder) { [encoder setThreadgroupMemoryLength:length atIndex:index]; }];
}
- (void)setStageInRegion:(MTLRegion)region {
    _commands->_onlyCalls = NSStringFromSelector(_cmd);
    [self set:SetRegion to:[=](AdrenoComputeEncoder *encoder) { [encoder setStageInRegion:region]; }];
}
- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroups threadsPerThreadgroup:(MTLSize)threads {
    [_commands command:_index
                  kind:CommandSlot::DispatchThreadgroups
               numbers:{threadgroups.width, threadgroups.height, threadgroups.depth, threads.width, threads.height, threads.depth}
               indices:0];
    [self run:[=](AdrenoComputeEncoder *encoder) { [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads]; }];
}
- (void)concurrentDispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)threads {
    [_commands command:_index
                  kind:CommandSlot::DispatchThreads
               numbers:{grid.width, grid.height, grid.depth, threads.width, threads.height, threads.depth}
               indices:0];
    [self run:[=](AdrenoComputeEncoder *encoder) { [encoder dispatchThreads:grid threadsPerThreadgroup:threads]; }];
}

REFUSED(setImageblockWidth:(NSUInteger)width height:(NSUInteger)height)
REFUSED(setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index)

@end
