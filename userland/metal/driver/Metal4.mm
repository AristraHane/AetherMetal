// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// The device's part of Metal 4, argument tables, counter heaps, command buffers and the queue.
#import "Metal4.h"
#import "Archive4.h"
#import "Events.h"
#import "Queue.h"
#import "ResidencySet.h"

#include <mach/mach_time.h>

Units unitsOfStages(MTLStages stages) {
    Units units = 0;
    // Changes on the serial mapper wait on the queue timeline. Aliases may be used at any stage.
    if (stages & MTLStageResourceState) return everyUnit;
    if (stages & MTLStageVertex) units |= bit(UnitVertex);
    if (stages & MTLStageFragment) units |= bit(UnitFragment) | bit(UnitAttachment);
    if (stages & (MTLStageTile | MTLStageObject | MTLStageMesh | MTLStageDispatch | MTLStageMachineLearning | MTLStageAccelerationStructure)) units |= bit(UnitCompute);
    // The driver copies with the transfer hardware or with a compute shader, as it suits the format.
    if (stages & (MTLStageBlit | MTLStageAccelerationStructure)) units |= bit(UnitTransfer) | bit(UnitCompute);
    return units;
}

// ---- the device

@implementation AdrenoDevice (Metal4)

- (void)prepareMetal4 __attribute__((objc_direct)) {
    dispatch_once(&_metal4, ^{
        self->_everywhere = [AdrenoBuffer everywhereOn:self];
        MTLCommandQueueDescriptor *recorder = [MTLCommandQueueDescriptor new];
        recorder.maxCommandBufferCount = 1 << 20;
        self->_recorder = [[AdrenoQueue alloc] initWithDevice:self descriptor:recorder];
    });
}

- (id<MTL4CommandQueue>)newMTL4CommandQueue { return [self newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:nil]; }
- (id<MTL4CommandQueue>)newMTL4CommandQueueWithDescriptor:(MTL4CommandQueueDescriptor *)descriptor error:(NSError **)error {
    [self prepareMetal4];
    AdrenoQueue4 *queue = [[AdrenoQueue4 alloc] initWithDevice:self descriptor:descriptor];
    if (!queue && error) *error = driverError(@"no memory for a command queue");
    return queue;
}
- (id<MTL4CommandAllocator>)newCommandAllocator { return [[AdrenoCommandAllocator alloc] initWithDevice:self]; }
- (id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(MTL4CommandAllocatorDescriptor *)descriptor error:(NSError **)error {
    return [[AdrenoCommandAllocator alloc] initWithDevice:self descriptor:descriptor];
}
- (id<MTL4CommandBuffer>)newCommandBuffer {
    [self prepareMetal4];
    return _everywhere && _recorder ? [[AdrenoCommandBuffer4 alloc] initWithDevice:self] : nil;
}
- (id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor *)descriptor error:(NSError **)error {
    [self prepareMetal4];
    if (!_everywhere) {
        if (error) *error = driverError(@"no memory for addressing buffers");
        return nil;
    }
    if (descriptor.maxBufferBindCount > 31 || descriptor.maxTextureBindCount > 128 || descriptor.maxSamplerStateBindCount > 16) {
        if (error) *error = driverError(@"an argument table has at most 31 buffers, 128 textures and 16 samplers");
        return nil;
    }
    return [[AdrenoArgumentTable alloc] initWithDevice:self descriptor:descriptor];
}
- (id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor *)descriptor error:(NSError **)error {
    AdrenoCompiler4 *compiler = [[AdrenoCompiler4 alloc] initWithDevice:self descriptor:descriptor];
    if (!compiler && error) *error = driverError(@"invalid compiler descriptor or pipeline data set serializer");
    return compiler;
}
- (id<MTL4Archive>)newArchiveWithURL:(NSURL *)url error:(NSError **)error {
    return [[AdrenoArchive4 alloc] initWithDevice:self URL:url error:error];
}
- (id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor *)descriptor error:(NSError **)error {
    return [[AdrenoCounterHeap alloc] initWithDevice:self descriptor:descriptor error:error];
}
- (NSUInteger)sizeOfCounterHeapEntry:(MTL4CounterHeapType)type { return type == MTL4CounterHeapTypeTimestamp ? sizeof(uint64_t) : 0; }
- (uint64_t)queryTimestampFrequency { return NSEC_PER_SEC; }
- (id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor {
    return [[AdrenoSerializer4 alloc] initWithDevice:self descriptor:descriptor];
}

@end

// ---- argument tables

@implementation AdrenoArgumentTable {
    AdrenoBuffer *__unsafe_unretained _everywhere;
    AdrenoTexture *_textures[128];                     // StageArguments stores only pointers
    NSUInteger _buffersCount, _texturesCount, _samplersCount;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTL4ArgumentTableDescriptor *)descriptor {
    if (!(self = [super initWithDescriptor:descriptor device:device])) return nil;
    _everywhere = device->_everywhere;
    _buffersCount = descriptor.maxBufferBindCount;
    _texturesCount = descriptor.maxTextureBindCount;
    _samplersCount = descriptor.maxSamplerStateBindCount;
    _version = 1;
    return self;
}
- (void)setAddress:(MTLGPUAddress)address atIndex:(NSUInteger)index { [self setAddress:address attributeStride:0 atIndex:index]; }
- (void)setAddress:(MTLGPUAddress)address attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (index >= _buffersCount) return logRefusal(@"buffer index outside an argument table");
    _bindings.setBuffer(address ? _everywhere : nil, address, index, stride);
    _version++;
}
// The system ML encoder snapshots these bindings before it resolves each tensor.
- (NSUInteger)bufferBindingCount { return _buffersCount; }
- (void)getBufferBindings:(MTLResourceID *)bindings bindingCount:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) bindings[i] = {i < _buffersCount ? _bindings.buffer(unsigned(i)).address : 0};
}
// Of a tensor, acceleration structure or function table, whose names are their addresses.
- (void)setResource:(MTLResourceID)resource atBufferIndex:(NSUInteger)index { [self setAddress:resource._impl atIndex:index]; }
- (void)setTexture:(MTLResourceID)texture atIndex:(NSUInteger)index {
    if (index >= _texturesCount) return logRefusal(@"texture index outside an argument table");
    const uint32_t slot = uint32_t(texture._impl);
    id bound = nil;
    if (slot & shader::poolTextureBit) {
        bound = textureViewSlot(_everywhere->_device, slot);
    } else if (slot) {
        auto *textures = _everywhere->_device->_textureIDs;
        @synchronized(textures) { bound = [textures objectForKey:@(slot)]; }
    }
    AdrenoTextureViewSlot *entry = [bound isKindOfClass:AdrenoTextureViewSlot.class] ? bound : nil;
    _textures[index] = entry ? nil : bound;
    if (_textures[index]) _bindings.setTexture(_textures[index], index);
    else _bindings.setTextureSlot((slot & shader::poolTextureBit) ? entry.slot : slot, index, entry);
    _version++;
}
- (void)setSamplerState:(MTLResourceID)sampler atIndex:(NSUInteger)index {
    if (index >= _samplersCount) return logRefusal(@"sampler index outside an argument table");
    _bindings.setSampler(uint32_t(sampler._impl), index);
    _version++;
}

@end

// ---- counter heaps

@implementation AdrenoCounterHeap {
    AdrenoDevice *__unsafe_unretained _device;
    MTL4CounterHeapType _type;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTL4CounterHeapDescriptor *)descriptor error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _device = device;
    _type = descriptor.type;
    MTLCounterSampleBufferDescriptor *samples = [MTLCounterSampleBufferDescriptor new];
    samples.counterSet = AdrenoCounterSet.all.firstObject;
    samples.sampleCount = descriptor.count;
    samples.storageMode = MTLStorageModeShared;
    if (_type != MTL4CounterHeapTypeTimestamp) {
        if (error) *error = driverError(@"a counter heap of no type");
        return nil;
    }
    _samples = [[AdrenoCounterSamples alloc] initWithDevice:device descriptor:samples error:error];
    if (!_samples) return nil;
    _samples->_invalid = 0;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)count { return _samples.sampleCount; }
- (MTL4CounterHeapType)type { return _type; }
- (NSData *)resolveCounterRange:(NSRange)range { return [_samples resolveCounterRange:range]; }
- (void)invalidateCounterRange:(NSRange)range {
    if (range.length && range.location < self.count && range.length <= self.count - range.location)
        vkResetQueryPool(_device->_gpu->handle, _samples->_queries, uint32_t(range.location), uint32_t(range.length));
}
- (void)writeIn:(VkCommandBuffer)commands atIndex:(NSUInteger)index {
    if (index >= self.count) return;
    vkCmdResetQueryPool(commands, _samples->_queries, uint32_t(index), 1);
    vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, _samples->_queries, uint32_t(index));
}

@end

// ---- command buffers

// Argument blocks belong to the Metal 4 allocator. Turnip command streams
// are separate, recycled by the queue after the GPU completes them.
@implementation AdrenoCommandAllocator {
    ArgumentHeap _heap;
}
- (void)lendTo:(AdrenoCommandBuffer *)work __attribute__((objc_direct)) {
    work->_upkeep.useHeap(_heap, self);
}
- (void)reset {
    _heap.reset();
    [self _executeResetHandlers];
}
- (uint64_t)allocatedSize { return _heap.allocatedSize(); }
@end

// Metal keeps the actual graph encoder in its preCommit list. Route ordering
// through the same hazard tracker as our compute and render encoders. The
// system base encoder on iOS raises for these five synchronization methods.
@interface AdrenoMLEncoder4 : NSObject <MTL4MachineLearningCommandEncoder>
- (instancetype)initWithOwner:(AdrenoCommandBuffer4 *)owner graph:(id<MTL4MachineLearningCommandEncoder>)graph;
@end

@implementation AdrenoMLEncoder4 {
    AdrenoCommandBuffer4 *_owner;
    id<MTL4MachineLearningCommandEncoder> _graph;
    MTLStages _after, _before;
}

- (instancetype)initWithOwner:(AdrenoCommandBuffer4 *)owner graph:(id<MTL4MachineLearningCommandEncoder>)graph {
    if (!(self = [super init])) return nil;
    _owner = owner;
    _graph = graph;
    return self;
}
- (id<MTL4CommandBuffer>)commandBuffer { return (id)_owner; }
- (void)setLabel:(NSString *)label { _graph.label = label; }
- (NSString *)label { return _graph.label; }
- (void)setPipelineState:(id<MTL4MachineLearningPipelineState>)pipeline { [_graph setPipelineState:pipeline]; }
- (void)setArgumentTable:(id<MTL4ArgumentTable>)table { [_graph setArgumentTable:table]; }
- (void)dispatchNetworkWithIntermediatesHeap:(id<MTLHeap>)heap { [_graph dispatchNetworkWithIntermediatesHeap:heap]; }
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    [_owner waitFor:after before:before];
}
- (void)barrierAfterEncoderStages:(MTLStages)after beforeEncoderStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    [_owner waitFor:after before:before];
}
- (void)barrierAfterStages:(MTLStages)after beforeQueueStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    _after |= after;
    _before |= before;
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)after {
    [_owner->_work updateFence:(AdrenoFence *)fence after:unitsOfStages(after)];
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)before {
    _owner->_work->_hazards.beginScope();
    [_owner->_work waitForFence:(AdrenoFence *)fence before:unitsOfStages(before) | bit(UnitCommand)];
}
- (void)insertDebugSignpost:(NSString *)string { [_graph insertDebugSignpost:string]; }
- (void)pushDebugGroup:(NSString *)string { [_graph pushDebugGroup:string]; }
- (void)popDebugGroup { [_graph popDebugGroup]; }
- (void)endEncoding {
    [_graph endEncoding];
    if (_before) [_owner waitFor:_after before:_before];
    _graph = nil;
    _owner = nil;
}
@end

@interface _MTL4CommandBuffer (MLRecording)
- (void)clearMLCommandEncoderList;
@end

// ---- Metal tools

@protocol AdrenoMappedBinary
- (instancetype)initWithMappedAddress:(uint64_t)address mappedSize:(uint64_t)size binaryUniqueId:(uint64_t)identifier type:(NSString *)type;
@end
@protocol AdrenoAddressTable
- (instancetype)initWithEncoderMappings:(NSArray *)mappings perInvocationMappings:(NSArray *)invocations internalMappings:(NSDictionary *)internal;
@end

@implementation AdrenoProgramCapture {
    NSMutableArray<NSMutableArray *> *_invocations;
    NSMutableDictionary<NSNumber *, id> *_binaries;
    Class _mappingClass, _tableClass;
}

- (instancetype)initWithBatchOffset:(uint32_t)first {
    if (!(self = [super init])) return nil;
    _mappingClass = NSClassFromString(@"_MTLProgramAddressTableMappedBinary");
    _tableClass = NSClassFromString(@"_MTLProgramAddressTable");
    if (![_mappingClass instancesRespondToSelector:@selector(initWithMappedAddress:mappedSize:binaryUniqueId:type:)] ||
        ![_tableClass instancesRespondToSelector:@selector(initWithEncoderMappings:perInvocationMappings:internalMappings:)]) return nil;
    _invocations = [NSMutableArray new];
    _binaries = [NSMutableDictionary new];
    _offset = first;
    return self;
}
- (void)beginInvocation { [_invocations addObject:[NSMutableArray new]]; }
- (BOOL)batchRangeMin:(uint32_t *)first max:(uint32_t *)last {
    if (first) *first = _offset;
    if (last) *last = _offset + uint32_t(_invocations.count ?: 1) - 1;
    return _invocations.count != 0;
}
- (void)recordPipeline:(VkPipeline)pipeline computeType:(NSString *)type {
    adreno::Program ranges[6];
    unsigned n = adreno::programs(pipeline, ranges);
    for (unsigned i = 0; i < n; ++i) {
        const auto &program = ranges[i];
        NSNumber *key = @(program.address);
        id mapping = _binaries[key];
        if (!mapping) {
            NSString *name;
            switch (program.stage) {
            case VK_SHADER_STAGE_VERTEX_BIT: name = @"vertex"; break;
            case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: name = @"tessellationControl"; break;
            case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: name = @"tessellationEvaluation"; break;
            case VK_SHADER_STAGE_GEOMETRY_BIT: name = @"geometry"; break;
            case VK_SHADER_STAGE_FRAGMENT_BIT: name = @"fragment"; break;
            default: name = type ?: @"compute"; break;
            }
            // The pipeline retains its shader allocation for the command buffer's lifetime.
            mapping = [(id<AdrenoMappedBinary>)[_mappingClass alloc] initWithMappedAddress:program.address
                         mappedSize:program.bytes binaryUniqueId:program.address type:name];
            if (!mapping) continue;
            _binaries[key] = mapping;
        }
        NSMutableArray *current = _invocations.lastObject;
        if (![current containsObject:mapping]) [current addObject:mapping];
    }
}
- (id)table {
    return [(id<AdrenoAddressTable>)[_tableClass alloc] initWithEncoderMappings:@[]
             perInvocationMappings:[_invocations copy] internalMappings:@{}];
}
@end

@implementation AdrenoCommandBuffer4

- (instancetype)initWithDevice:(AdrenoDevice *)device {
    if ((self = [super initWithDevice:device])) _device = device;
    return self;
}
- (void)beginWithHeap:(id<MTL4CommandAllocator>)allocator __attribute__((objc_direct)) {
    // preCommit: enumerates a buffer's network encoders. Do not submit them a second time on reuse.
    if ([self respondsToSelector:@selector(clearMLCommandEncoderList)]) [self clearMLCommandEncoderList];
    _nextBatch = 0;
    _work = (AdrenoCommandBuffer *)[_device->_recorder commandBuffer];
    if ([allocator isKindOfClass:[AdrenoCommandAllocator class]] && allocator.device == _device)
        [(AdrenoCommandAllocator *)allocator lendTo:_work];
    else [_work fail:@"a command allocator from a different device"];
    _beforeCommands = 0;
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    [super beginCommandBufferWithAllocator:allocator];
    [self beginWithHeap:allocator];
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator options:(MTL4CommandBufferOptions *)options {
    [super beginCommandBufferWithAllocator:allocator options:options];
    [self beginWithHeap:allocator];
}
- (void)endCommandBuffer {}

- (void)refuse:(SEL)method { [_work fail:NSStringFromSelector(method)]; }

- (void)waitFor:(MTLStages)after before:(MTLStages)before {
    const Units from = unitsOfStages(after);
    _work->_hazards.beginScope();
    _work->_hazards.wait(from, unitsOfStages(before));
    _beforeCommands |= from;                           // the GPU's front end is told only when it has something to read, as it costs a flush
}
- (void)waitForIndirectArguments {
    if (_beforeCommands) _work->_hazards.wait(_beforeCommands, bit(UnitCommand));
    _beforeCommands = 0;
}

- (id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor {
    return [self renderCommandEncoderWithDescriptor:descriptor options:MTL4RenderEncoderOptionNone];
}
- (id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor options:(MTL4RenderEncoderOptions)options {
    return [[AdrenoRenderEncoder4 alloc] initWithCommandBuffer:self descriptor:descriptor options:options];
}
- (id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    // Metal registers the encoder and splits our GPU work with a signal followed by a wait.
    // preCommit: then schedules the graph between those event values on the ML queue.
    if (!_work) return nil;
    id<MTL4MachineLearningCommandEncoder> encoder = [super machineLearningCommandEncoder];
    if (!encoder) return nil;
    _work->_upkeep.retain((id)encoder);
    return [[AdrenoMLEncoder4 alloc] initWithOwner:self graph:encoder];
}
- (id<MTL4ComputeCommandEncoder>)computeCommandEncoder { return [[AdrenoComputeEncoder4 alloc] initWithCommandBuffer:self]; }
- (id)computeCommandEncoderWithSubstreamCount:(uint32_t)count { return [self computeCommandEncoder]; }

- (void)useResidencySet:(id<MTLResidencySet>)set { [_work useResidencySet:set]; }
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count { [_work useResidencySets:sets count:count]; }
- (void)useInternalResidencySet:(id<MTLResidencySet>)set { [_work useResidencySet:set]; }
- (void)useInternalResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count { [_work useResidencySets:sets count:count]; }
- (void)pushDebugGroup:(NSString *)name {}
- (void)popDebugGroup {}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value { [_work encodeSignalEvent:event value:value]; }
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value { [_work encodeWaitForEvent:event value:value]; }
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(uint32_t)timeout { [_work encodeWaitForEvent:event value:value]; }

- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)heap atIndex:(NSUInteger)index {
    if (index >= heap.count) return [_work fail:@"timestamp outside of its heap"];
    [(AdrenoCounterHeap *)heap writeIn:_work.commands atIndex:index];
    _work->_upkeep.retain((id)heap);
}
- (void)resolveCounterHeap:(id<MTL4CounterHeap>)heap
                 withRange:(NSRange)range
                intoBuffer:(MTL4BufferRange)target
                 waitFence:(id<MTLFence>)before
               updateFence:(id<MTLFence>)after {
    if (!heap || range.location > heap.count || range.length > heap.count - range.location ||
        range.length > target.length / sizeof(MTL4TimestampHeapEntry) || (range.length && !target.bufferAddress))
        return [_work fail:@"counter range outside of its heap or destination"];
    id<MTLBlitCommandEncoder> encoder = [_work blitCommandEncoder];
    if (before) [encoder waitForFence:before];
    [encoder resolveCounters:((AdrenoCounterHeap *)heap)->_samples
                     inRange:range
           destinationBuffer:_device->_everywhere
           destinationOffset:target.bufferAddress];
    if (after) [encoder updateFence:after];
    [encoder endEncoding];
}
- (void)resolveCounterHeap:(id<MTL4CounterHeap>)heap
                 withRange:(NSRange)range
                intoBuffer:(id<MTLBuffer>)buffer
                  atOffset:(NSUInteger)offset
                 waitFence:(id<MTLFence>)before
               updateFence:(id<MTLFence>)after {
    if (offset > buffer.length) return [_work fail:@"counter destination past the end of a buffer"];
    _work->_upkeep.retain((AdrenoBuffer *)buffer);
    [self resolveCounterHeap:heap withRange:range intoBuffer:MTL4BufferRangeMake(buffer.gpuAddress + offset, buffer.length - offset)
                   waitFence:before updateFence:after];
}
// Opaque capture records. Both variants have the same layout on iOS.
typedef union {
    struct { uint32_t type : 8, index : 24, flags; uint64_t data, end; } compute;
    struct { uint32_t type : 8, index : 24, flags; uint64_t data, end; } render;
} SampleRecord;
// Metal 4 uses a null record buffer and returns an address table at the end of encoding.
- (id)sampledComputeCommandEncoder:(SampleRecord *)samples capacity:(NSUInteger)capacity {
    if (samples) return nil;
    auto *encoder = [[AdrenoComputeEncoder4 alloc] initWithCommandBuffer:self];
    encoder.programCapture = [[AdrenoProgramCapture alloc] initWithBatchOffset:_nextBatch];
    return encoder.programCapture ? encoder : nil;
}
- (id)sampledRenderCommandEncoderWithDescriptor:(id)descriptor programInfoBuffer:(SampleRecord *)buffer capacity:(NSUInteger)capacity {
    if (buffer) return nil;
    auto *encoder = [[AdrenoRenderEncoder4 alloc] initWithCommandBuffer:self descriptor:descriptor options:MTL4RenderEncoderOptionNone];
    encoder.programCapture = [[AdrenoProgramCapture alloc] initWithBatchOffset:_nextBatch];
    return encoder.programCapture ? encoder : nil;
}

@end

// ---- the queue

namespace {

NSError *queueError(NSError *error) {
    if (!error) return nil;
    MTL4CommandQueueError code = MTL4CommandQueueErrorInternal;
    if (error.code == MTLCommandBufferErrorTimeout) code = MTL4CommandQueueErrorTimeout;
    if (error.code == MTLCommandBufferErrorNotPermitted) code = MTL4CommandQueueErrorNotPermitted;
    if (error.code == MTLCommandBufferErrorOutOfMemory) code = MTL4CommandQueueErrorOutOfMemory;
    if (error.code == MTLCommandBufferErrorAccessRevoked) code = MTL4CommandQueueErrorAccessRevoked;
    return [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:code userInfo:error.userInfo];
}

uint64_t ticksOf(CFTimeInterval seconds) {
    static const double perSecond = [] {
        mach_timebase_info_data_t base;
        mach_timebase_info(&base);
        return 1e9 * base.denom / base.numer;
    }();
    return uint64_t(seconds * perSecond);
}

}  // namespace

@implementation AdrenoQueue4 {
    AdrenoQueue *_queue;                               // of Metal 3
    std::vector<std::pair<id<MTLEvent>, uint64_t>> _waits;                  // for what is committed next
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTL4CommandQueueDescriptor *)descriptor {
    if (!(self = [super initWithDescriptor:descriptor device:device])) return nil;
    MTLCommandQueueDescriptor *plain = [MTLCommandQueueDescriptor new];
    plain.maxCommandBufferCount = 1 << 16;
    return (_queue = [[AdrenoQueue alloc] initWithDevice:device descriptor:plain]) ? self : nil;
}

- (NSUInteger)getGPUPriority { return [_queue getGPUPriority]; }
- (NSUInteger)getBackgroundGPUPriority { return [_queue getBackgroundGPUPriority]; }
- (BOOL)setGPUPriority:(NSUInteger)priority { return [_queue setGPUPriority:priority]; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority { return [_queue setBackgroundGPUPriority:priority]; }

- (AdrenoCommandBuffer *)next __attribute__((objc_direct)) {
    AdrenoCommandBuffer *buffer = (AdrenoCommandBuffer *)[_queue commandBuffer];
    for (const auto &[event, value] : _waits) [buffer encodeWaitForEvent:event value:value];
    _waits.clear();
    return buffer;
}

- (void)commit:(const id<MTL4CommandBuffer> __unsafe_unretained [])buffers count:(NSUInteger)count {
    [self commit:buffers count:count options:nil];
}
- (void)commit:(const id<MTL4CommandBuffer> __unsafe_unretained [])buffers count:(NSUInteger)count options:(MTL4CommitOptions *)options {
    @synchronized(self) {
        // preCommit schedules ML work on a second queue. Keep its order identical
        // to the event signals and waits submitted below, even for concurrent callers.
        _MTL4CommitFeedback *feedback = [self preCommit:buffers count:count options:options];
        if (!count) {
            const uint64_t now = mach_absolute_time();
            return [feedback commandBufferComplete:now completionTime:now error:nil executeHandlers:YES];
        }
        for (NSUInteger i = 0; i < count; i++) {
            AdrenoCommandBuffer4 *given = (AdrenoCommandBuffer4 *)buffers[i];
            AdrenoCommandBuffer *buffer = [self next];
            if (given->_work) [buffer takeWorkOf:given->_work];
            given->_work = nil;
            if (given.label) buffer.label = given.label;
            const BOOL last = i == count - 1;
            if (feedback) [buffer addCompletedHandler:^(id<MTLCommandBuffer> done) {
                [feedback commandBufferComplete:ticksOf(done.GPUStartTime)
                                 completionTime:ticksOf(done.GPUEndTime)
                                          error:queueError(done.error)
                                executeHandlers:last];
            }];
            [buffer commit];
        }
    }
}
- (void)commitBlock:(dispatch_block_t)block { block(); }

- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    @synchronized(self) {
        AdrenoCommandBuffer *buffer = [self next];
        [buffer encodeSignalEvent:event value:value];
        [buffer commit];
    }
}
- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    @synchronized(self) { _waits.push_back({event, value}); }
}
- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(uint16_t)timeout { [self waitForEvent:event value:value]; }

// The kernel keeps a surface from the screen until the work that was submitted with it is done, and from being drawn to while it is there.
- (void)signalDrawable:(id<MTLDrawable>)drawable {}
- (void)waitForDrawable:(id<MTLDrawable>)drawable {}

- (void)addResidencySet:(id<MTLResidencySet>)set { [_queue addResidencySet:set]; }
- (void)addResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count { [_queue addResidencySets:sets count:count]; }
- (void)removeResidencySet:(id<MTLResidencySet>)set { [_queue removeResidencySet:set]; }
- (void)removeResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count { [_queue removeResidencySets:sets count:count]; }
- (void)addInternalResidencySet:(id<MTLResidencySet>)set { [_queue addResidencySet:set]; }
- (void)addInternalResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count { [_queue addResidencySets:sets count:count]; }
- (void)removeInternalResidencySet:(id<MTLResidencySet>)set { [_queue removeResidencySet:set]; }
- (void)removeInternalResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count { [_queue removeResidencySets:sets count:count]; }

// Mapping changes execute on the same serial mapper as a Metal 3 resource-state pass. A separate segment lets any
// pending event waits complete before the CPU edits page tables. The caller owns its operations only until we return.
- (void)changeMappings:(dispatch_block_t)change __attribute__((objc_direct)) {
    @synchronized(self) {
        AdrenoCommandBuffer *buffer = [self next];
        buffer->_segments.emplace_back().changes.push_back(change);
        [buffer commit];
    }
}

- (void)updateTextureMappings:(id<MTLTexture>)texture heap:(id<MTLHeap>)heap
                   operations:(const MTL4UpdateSparseTextureMappingOperation *)operations count:(NSUInteger)count {
    if (!count) return;
    const std::vector changes(operations, operations + count);
    [self changeMappings:^{ [(AdrenoTexture *)texture updateMappings:changes.data() count:changes.size() heap:(AdrenoHeap *)heap]; }];
}
- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)source toTexture:(id<MTLTexture>)destination
                            operations:(const MTL4CopySparseTextureMappingOperation *)operations count:(NSUInteger)count {
    if (!count) return;
    const std::vector changes(operations, operations + count);
    [self changeMappings:^{ [(AdrenoTexture *)destination copyMappingsFrom:(AdrenoTexture *)source operations:changes.data() count:changes.size()]; }];
}
- (void)updateBufferMappings:(id<MTLBuffer>)buffer heap:(id<MTLHeap>)heap
                  operations:(const MTL4UpdateSparseBufferMappingOperation *)operations count:(NSUInteger)count {
    if (!count) return;
    const std::vector changes(operations, operations + count);
    [self changeMappings:^{ [(AdrenoBuffer *)buffer updateMappings:changes.data() count:changes.size() heap:(AdrenoHeap *)heap]; }];
}
- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)source toBuffer:(id<MTLBuffer>)destination
                          operations:(const MTL4CopySparseBufferMappingOperation *)operations count:(NSUInteger)count {
    if (!count) return;
    const std::vector changes(operations, operations + count);
    [self changeMappings:^{ [(AdrenoBuffer *)destination copyMappingsFrom:(AdrenoBuffer *)source operations:changes.data() count:changes.size()]; }];
}

@end
