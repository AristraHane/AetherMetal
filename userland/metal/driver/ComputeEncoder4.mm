// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

#import "Metal4.h"
#import "AccelerationEncoder.h"
#import "BlitEncoder.h"
#import "ComputeEncoder.h"
#import "Events.h"

@interface AdrenoBlitEncoder (Pattern)
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern;
@end

// These commands share one pass in Metal 4. At most one Metal 3 encoder is open, and only for as long as its kind of work lasts.
@implementation AdrenoComputeEncoder4 {
    AdrenoCommandBuffer4 *_owner;
    AdrenoBuffer *_everywhere;
    AdrenoComputeEncoder *_compute;
    AdrenoBlitEncoder *_blit;
    AdrenoAccelerationEncoder *_acceleration;
    MTLStages _stages, _after, _before;

    id<MTLComputePipelineState> _pipeline;
    AdrenoArgumentTable *_table;
    uint64_t _version;
    ToolBuffers _tools;
    bool _toolsChanged;
    NSUInteger _threadgroupBytes[31], _width, _height;
}

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer4 *)commandBuffer {
    if (!commandBuffer->_work || !(self = [super initWithCommandAllocator:commandBuffer.commandAllocator])) return nil;
    _owner = commandBuffer;
    if (!(_everywhere = commandBuffer->_device->_everywhere)) {
        [commandBuffer->_work failWithoutMemoryFor:@"Metal 4 buffer addresses"];
        return nil;
    }
    [self setCommandBuffer:commandBuffer];
    return self;
}
- (void)refuse:(SEL)method { [_owner->_work fail:NSStringFromSelector(method)]; }
- (NSInteger)getType { return 1; }
- (MTLStages)stages { return _stages; }

- (void)finish __attribute__((objc_direct)) {
    if (_compute) {
        [_compute endEncoding];
        _compute = nil;
    } else if (_blit) {
        [_blit endEncoding];
        _blit = nil;
    } else if (_acceleration) {
        [_acceleration endEncoding];
        _acceleration = nil;
    }
}
- (void)endEncoding {
    [self finish];
    if (_before) [_owner waitFor:_after before:_before];
    [super endEncoding];
}
- (id)endEncodingAndRetrieveProgramAddressTable {
    [self endEncoding];
    return [_programCapture table];
}

// ---- order

// Capture tools can query batch IDs even when this queue cannot sample individual command batches.
- (uint32_t)commandBatchIdOffset { return _programCapture.offset; }
- (BOOL)commandBatchIdRangeMin:(uint32_t *)first max:(uint32_t *)last {
    if (_programCapture) return [_programCapture batchRangeMin:first max:last];
    if (first) *first = 0;
    if (last) *last = 0;
    return NO;
}
- (void)filterCounterRangeWithFirstBatch:(uint32_t)first lastBatch:(uint32_t)last filterIndex:(uint32_t)index { [self refuse:_cmd]; }

- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    [_owner waitFor:after before:before];
}
- (void)barrierAfterStages:(MTLStages)after beforeQueueStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    _after |= after;
    _before |= before;
}
- (void)barrierAfterEncoderStages:(MTLStages)after beforeEncoderStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    // Finish deferred writes (texture conversions and the last of a build) on the producer side of the barrier.
    if (_acceleration || (_compute && (before & ~MTLStageDispatch)) || (_blit && (before & ~MTLStageBlit))) [self finish];
    [_owner waitFor:after before:before];
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)after {
    [self finish];
    [_owner->_work updateFence:(AdrenoFence *)fence after:unitsOfStages(after)];
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)before {
    _owner->_work->_hazards.beginScope();
    [_owner->_work waitForFence:(AdrenoFence *)fence before:unitsOfStages(before) | bit(UnitCommand)];
}
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity intoHeap:(id<MTL4CounterHeap>)heap atIndex:(NSUInteger)index {
    [self finish];
    [_owner writeTimestampIntoHeap:heap atIndex:index];
}

// ---- dispatches

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _pipeline = state;
    [_compute setComputePipelineState:state];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= std::size(_threadgroupBytes)) return [self refuse:_cmd];
    _threadgroupBytes[index] = length;
    [_compute setThreadgroupMemoryLength:length atIndex:index];
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    _width = width;
    _height = height;
    [_compute setImageblockWidth:width height:height];
}
- (void)setArgumentTable:(id<MTL4ArgumentTable>)table {
    if (_table == table) return;
    _table = (AdrenoArgumentTable *)table;
    _version = 0;
    if (!table) _toolsChanged = true;
}
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index {
    if (index >= 31 || buffer >= _everywhere->_length) return [self refuse:_cmd];
    _tools.set(index, buffer);
    _toolsChanged = true;
}
- (id<MTL4ArgumentTable>)currentArgumentTable { return _table; }

- (AdrenoComputeEncoder *)dispatches __attribute__((objc_direct)) {
    if (!_compute) {
        [self finish];
        _stages |= MTLStageDispatch;
        _compute = (AdrenoComputeEncoder *)[_owner->_work computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (_pipeline) [_compute setComputePipelineState:_pipeline];
        for (NSUInteger i = 0; i < std::size(_threadgroupBytes); i++)
            if (_threadgroupBytes[i]) [_compute setThreadgroupMemoryLength:_threadgroupBytes[i] atIndex:i];
        if (_width || _height) [_compute setImageblockWidth:_width height:_height];
        _version = 0;
        _toolsChanged |= _tools.active != 0;
    }
    if (_programCapture) {
        _compute.programCapture = _programCapture;
        [_programCapture beginInvocation];
        _owner->_nextBatch++;
    }
    // A table can change between dispatches without another setArgumentTable:.
    if (_toolsChanged || (_table && _table->_version != _version)) {
        if (_table) [_compute takeArguments:_table->_bindings];
        else [_compute takeArguments:{}];
        _version = _table ? _table->_version : 0;
        forEachBit(_tools.active, [&](unsigned i) { [_compute setToolsDispatchBufferSPI:_tools.addresses[i] atIndex:i]; });
        _toolsChanged = false;
    }
    return _compute;
}
- (void)dispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)threads {
    if (!threads.width || !threads.height || !threads.depth) return [self refuse:_cmd];
    [[self dispatches] dispatchThreads:grid threadsPerThreadgroup:threads];
}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    if (!threads.width || !threads.height || !threads.depth) return [self refuse:_cmd];
    [[self dispatches] dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}
- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)address {
    if (!address || address % 4) return [self refuse:_cmd];
    [_owner waitForIndirectArguments];
    [[self dispatches] dispatchThreadsAtAddress:address];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)address threadsPerThreadgroup:(MTLSize)threads {
    if (!address || !threads.width || !threads.height || !threads.depth) return [self refuse:_cmd];
    [_owner waitForIndirectArguments];
    [[self dispatches] dispatchThreadgroupsWithIndirectBuffer:_everywhere indirectBufferOffset:address threadsPerThreadgroup:threads];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    [_owner waitForIndirectArguments];
    [[self dispatches] executeCommandsInBuffer:commands withRange:range];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands indirectBuffer:(MTLGPUAddress)address {
    if (!address) return [self refuse:_cmd];
    [_owner waitForIndirectArguments];
    [[self dispatches] executeCommandsInBuffer:commands indirectBuffer:_everywhere indirectBufferOffset:address];
}

// ---- copies

- (AdrenoBlitEncoder *)blits __attribute__((objc_direct)) {
    if (!_blit) {
        [self finish];
        _stages |= MTLStageBlit;
        _blit = (AdrenoBlitEncoder *)[_owner->_work blitCommandEncoder];
    }
    return _blit;
}
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice region:(MTLRegion)region
              bytes:(const void *)bytes length:(NSUInteger)length {
    [[self blits] fillTexture:texture level:level slice:slice region:region bytes:bytes length:length];
}
- (void)copyFromTensor:(id<MTLTensor>)source sourceOrigin:(MTLTensorExtents *)from sourceDimensions:(MTLTensorExtents *)size
              toTensor:(id<MTLTensor>)target destinationOrigin:(MTLTensorExtents *)to destinationDimensions:(MTLTensorExtents *)extent {
    [[self blits] copyFromTensor:source sourceOrigin:from sourceDimensions:size
                        toTensor:target destinationOrigin:to destinationDimensions:extent];
}
- (void)copyFromTensor:(id<MTLTensor>)source sourceOrigin:(MTLTensorExtents *)from sourceDimensions:(MTLTensorExtents *)size
           sourcePlane:(MTLTensorPlaneType)plane toTensor:(id<MTLTensor>)target destinationOrigin:(MTLTensorExtents *)to
 destinationDimensions:(MTLTensorExtents *)extent destinationPlane:(MTLTensorPlaneType)targetPlane {
    [[self blits] copyFromTensor:source sourceOrigin:from sourceDimensions:size sourcePlane:plane
                        toTensor:target destinationOrigin:to destinationDimensions:extent destinationPlane:targetPlane];
}
- (void)copyFromTexture:(id<MTLTexture>)source toTexture:(id<MTLTexture>)destination {
    [[self blits] copyFromTexture:source toTexture:destination];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level
              toTexture:(id<MTLTexture>)target destinationSlice:(NSUInteger)toSlice destinationLevel:(NSUInteger)toLevel
             sliceCount:(NSUInteger)slices levelCount:(NSUInteger)levels {
    [[self blits] copyFromTexture:source sourceSlice:slice sourceLevel:level
                        toTexture:target destinationSlice:toSlice destinationLevel:toLevel sliceCount:slices levelCount:levels];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level
           sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)target
       destinationSlice:(NSUInteger)toSlice destinationLevel:(NSUInteger)toLevel destinationOrigin:(MTLOrigin)toOrigin {
    [[self blits] copyFromTexture:source sourceSlice:slice sourceLevel:level sourceOrigin:origin sourceSize:size
                        toTexture:target destinationSlice:toSlice destinationLevel:toLevel destinationOrigin:toOrigin];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level
           sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toBuffer:(id<MTLBuffer>)target
      destinationOffset:(NSUInteger)offset destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)image {
    [[self blits] copyFromTexture:source sourceSlice:slice sourceLevel:level sourceOrigin:origin sourceSize:size
                         toBuffer:target destinationOffset:offset destinationBytesPerRow:row destinationBytesPerImage:image];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level
           sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toBuffer:(id<MTLBuffer>)target
      destinationOffset:(NSUInteger)offset destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)image
                options:(MTLBlitOption)options {
    [[self blits] copyFromTexture:source sourceSlice:slice sourceLevel:level sourceOrigin:origin sourceSize:size
                         toBuffer:target destinationOffset:offset destinationBytesPerRow:row destinationBytesPerImage:image options:options];
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)from
              toBuffer:(id<MTLBuffer>)target destinationOffset:(NSUInteger)to size:(NSUInteger)size {
    [[self blits] copyFromBuffer:source sourceOffset:from toBuffer:target destinationOffset:to size:size];
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)offset sourceBytesPerRow:(NSUInteger)row
   sourceBytesPerImage:(NSUInteger)image sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)target
      destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level destinationOrigin:(MTLOrigin)origin {
    [[self blits] copyFromBuffer:source sourceOffset:offset sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:size
                       toTexture:target destinationSlice:slice destinationLevel:level destinationOrigin:origin];
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)offset sourceBytesPerRow:(NSUInteger)row
   sourceBytesPerImage:(NSUInteger)image sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)target
      destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level destinationOrigin:(MTLOrigin)origin options:(MTLBlitOption)options {
    [[self blits] copyFromBuffer:source sourceOffset:offset sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:size
                       toTexture:target destinationSlice:slice destinationLevel:level destinationOrigin:origin options:options];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture { [[self blits] generateMipmapsForTexture:texture]; }
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    [[self blits] fillBuffer:buffer range:range value:value];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern {
    [[self blits] fillBuffer:buffer range:range pattern4:pattern];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture { [[self blits] optimizeContentsForGPUAccess:texture]; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture { [[self blits] optimizeContentsForCPUAccess:texture]; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [[self blits] optimizeContentsForGPUAccess:texture slice:slice level:level];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [[self blits] optimizeContentsForCPUAccess:texture slice:slice level:level];
}
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    [[self blits] resetCommandsInBuffer:commands withRange:range];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source sourceRange:(NSRange)range
                      destination:(id<MTLIndirectCommandBuffer>)target destinationIndex:(NSUInteger)index {
    [[self blits] copyIndirectCommandBuffer:source sourceRange:range destination:target destinationIndex:index];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    [[self blits] optimizeIndirectCommandBuffer:commands withRange:range];
}

// ---- acceleration structures

- (AdrenoAccelerationEncoder *)builds __attribute__((objc_direct)) {
    if (!_acceleration) {
        [self finish];
        _stages |= MTLStageAccelerationStructure;
        _acceleration = (AdrenoAccelerationEncoder *)[_owner->_work accelerationStructureCommandEncoder];
    }
    return _acceleration;
}
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)structure descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(MTL4BufferRange)scratch {
    if (!scratch.bufferAddress) return [self refuse:_cmd];
    [[self builds] build:descriptor in:structure scratch:_everywhere offset:scratch.bufferAddress length:scratch.length refitting:nil options:0];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)source descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)target scratchBuffer:(MTL4BufferRange)scratch {
    [self refitAccelerationStructure:source descriptor:descriptor destination:target scratchBuffer:scratch
                             options:MTLAccelerationStructureRefitOptionVertexData];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)source descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)target scratchBuffer:(MTL4BufferRange)scratch
                           options:(MTLAccelerationStructureRefitOptions)options {
    if (!source || !scratch.bufferAddress) return [self refuse:_cmd];
    [[self builds] build:descriptor in:target scratch:_everywhere offset:scratch.bufferAddress length:scratch.length
               refitting:source options:options];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)source toAccelerationStructure:(id<MTLAccelerationStructure>)target {
    [_owner waitForIndirectArguments];
    [[self builds] copyAccelerationStructure:source toAccelerationStructure:target];
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)structure toBuffer:(MTL4BufferRange)buffer {
    if (!buffer.bufferAddress || buffer.length < sizeof(uint64_t)) return [self refuse:_cmd];
    [[self builds] writeCompactedAccelerationStructureSize:structure toBuffer:_everywhere offset:buffer.bufferAddress sizeDataType:MTLDataTypeULong];
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)source toAccelerationStructure:(id<MTLAccelerationStructure>)target {
    [_owner waitForIndirectArguments];
    [[self builds] copyAndCompactAccelerationStructure:source toAccelerationStructure:target];
}

- (void)serializePrimitiveAccelerationStructure:(id)structure toBuffer:(MTL4BufferRange)buffer {
    [[self builds] archive:structure references:nil buffer:_everywhere
                   offset:buffer.bufferAddress length:buffer.length reading:false];
}
- (void)serializeInstanceAccelerationStructure:(id)structure referencedAccelerationStructures:(NSArray *)references toBuffer:(MTL4BufferRange)buffer {
    [[self builds] archive:structure references:references ?: @[] buffer:_everywhere
                   offset:buffer.bufferAddress length:buffer.length reading:false];
}
- (void)deserializePrimitiveAccelerationStructure:(id)structure fromBuffer:(MTL4BufferRange)buffer {
    [[self builds] archive:structure references:nil buffer:_everywhere
                   offset:buffer.bufferAddress length:buffer.length reading:true];
}
- (void)deserializeInstanceAccelerationStructure:(id)structure referencedAccelerationStructures:(NSArray *)references fromBuffer:(MTL4BufferRange)buffer {
    [[self builds] archive:structure references:references ?: @[] buffer:_everywhere
                   offset:buffer.bufferAddress length:buffer.length reading:true];
}
- (void)writeSerializedAccelerationStructureSize:(id)structure toBuffer:(MTL4BufferRange)buffer {
    [[self builds] archiveInfo:structure buffer:_everywhere offset:buffer.bufferAddress length:buffer.length sizeOnly:true];
}
- (void)writeDeserializedAccelerationStructureSize:(MTL4BufferRange)source toBuffer:(MTL4BufferRange)buffer {
    [[self builds] restoredSize:_everywhere offset:source.bufferAddress length:source.length
                     toBuffer:_everywhere offset:buffer.bufferAddress length:buffer.length];
}
- (void)writeAccelerationStructureSerializationData:(id)structure toBuffer:(MTL4BufferRange)buffer {
    [[self builds] archiveInfo:structure buffer:_everywhere offset:buffer.bufferAddress length:buffer.length sizeOnly:false];
}

- (void)writeAccelerationStructureTraversalDepth:(id)structure toBuffer:(MTL4BufferRange)buffer {
    [[self builds] measure:structure buffer:_everywhere offset:buffer.bufferAddress length:buffer.length version:0];
}
- (void)writeGenericBVHStructureSizesOfAccelerationStructure:(id)structure toBuffer:(MTL4BufferRange)buffer {
    [[self builds] measure:structure buffer:_everywhere offset:buffer.bufferAddress length:buffer.length version:5];
}
- (BOOL)writeGenericBVHStructureSizesOfAccelerationStructure:(id)structure into:(id)destination {
    return [[self builds] writeGenericBVHStructureSizesOfAccelerationStructure:structure into:destination];
}

// ---- commands the underlying encoders cannot run

- (BOOL)writeGenericBVHStructureOfAccelerationStructure:(id)structure into:(id)destination { return NO; }
REFUSED(encodeStartIf:(MTLGPUAddress)address comparison:(NSUInteger)comparison referenceValue:(uint32_t)value)
REFUSED(encodeStartIf:(id<MTLBuffer>)buffer offset:(NSUInteger)offset comparison:(NSUInteger)comparison referenceValue:(uint32_t)value)
REFUSED(encodeStartElse)
REFUSED(encodeStartWhile:(MTLGPUAddress)address comparison:(NSUInteger)comparison referenceValue:(uint32_t)value)
REFUSED(encodeStartWhile:(id<MTLBuffer>)buffer offset:(NSUInteger)offset comparison:(NSUInteger)comparison referenceValue:(uint32_t)value)
REFUSED(encodeStartDoWhile)
- (BOOL)encodeEndIf { return NO; }
- (BOOL)encodeEndWhile { return NO; }
- (BOOL)encodeEndDoWhile:(MTLGPUAddress)address comparison:(NSUInteger)comparison referenceValue:(uint32_t)value { return NO; }
- (BOOL)encodeEndDoWhile:(id<MTLBuffer>)buffer offset:(NSUInteger)offset comparison:(NSUInteger)comparison referenceValue:(uint32_t)value { return NO; }

@end
