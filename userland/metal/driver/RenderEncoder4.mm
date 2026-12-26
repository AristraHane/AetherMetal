// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

#import "Metal4.h"
#import "RenderEncoder.h"

@interface AdrenoRenderEncoder (RenderSPI)
- (void)setLineWidth:(float)width;
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value;
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode;
- (BOOL)isMemorylessRender;
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region;
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region withRenderTargetArrayIndex:(uint32_t)index;
@end

namespace {

constexpr MTLRenderStages vertices = MTLRenderStageVertex | MTLRenderStageFragment;
constexpr MTLRenderStages meshes = MTLRenderStageObject | MTLRenderStageMesh | MTLRenderStageFragment;
constexpr MTLRenderStages allStages = vertices | meshes | MTLRenderStageTile;
static_assert(NSUInteger(MTLStageVertex) == MTLRenderStageVertex && NSUInteger(MTLStageFragment) == MTLRenderStageFragment &&
              NSUInteger(MTLStageObject) == MTLRenderStageObject && NSUInteger(MTLStageMesh) == MTLRenderStageMesh &&
              NSUInteger(MTLStageTile) == MTLRenderStageTile);

MTLRenderPassDescriptor *passOf(MTL4RenderPassDescriptor *source) {
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    for (NSUInteger i = 0; i < 8; i++) {
        MTLRenderPassColorAttachmentDescriptor *color = source.colorAttachments[i];
        if (color.texture) pass.colorAttachments[i] = color;
    }
    pass.depthAttachment = source.depthAttachment;
    pass.stencilAttachment = source.stencilAttachment;
    pass.renderTargetArrayLength = source.renderTargetArrayLength;
    pass.imageblockSampleLength = source.imageblockSampleLength;
    pass.threadgroupMemoryLength = source.threadgroupMemoryLength;
    pass.tileWidth = source.tileWidth;
    pass.tileHeight = source.tileHeight;
    pass.defaultRasterSampleCount = source.defaultRasterSampleCount;
    pass.renderTargetWidth = source.renderTargetWidth;
    pass.renderTargetHeight = source.renderTargetHeight;
    pass.rasterizationRateMap = source.rasterizationRateMap;
    pass.visibilityResultBuffer = source.visibilityResultBuffer;
    pass.visibilityResultType = source.visibilityResultType;
    pass.supportColorAttachmentMapping = source.supportColorAttachmentMapping;
    if (NSUInteger count = [source getSamplePositions:nullptr count:0]) {
        std::vector<MTLSamplePosition> positions(count);
        [source getSamplePositions:positions.data() count:count];
        [pass setSamplePositions:positions.data() count:count];
    }
    return pass;
}

bool validIndices(MTLGPUAddress address, NSUInteger length, MTLIndexType type) {
    const NSUInteger size = type == MTLIndexTypeUInt16 ? 2 : 4;
    return type <= MTLIndexTypeUInt32 && address && !((address | length) % size);
}

struct Binding {
    AdrenoArgumentTable *table;
    uint64_t version;
};

}  // namespace

@implementation AdrenoRenderEncoder4 {
    AdrenoCommandBuffer4 *_owner;
    AdrenoRenderEncoder *_encoder;
    AdrenoBuffer *__unsafe_unretained _everywhere;
    Binding _bindings[std::bit_width(NSUInteger(allStages))];
    ToolBuffers _tools[std::bit_width(NSUInteger(allStages))];
    MTLRenderStages _toolsChanged;
    MTLStages _after, _before;
    bool _suspending, _drawn;
    std::vector<std::pair<id<MTL4CounterHeap>, NSUInteger>> _timestamps;
}

@dynamic tileWidth, tileHeight;

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer4 *)buffer
                            descriptor:(MTL4RenderPassDescriptor *)descriptor
                               options:(MTL4RenderEncoderOptions)options {
    if (!buffer->_work || !(self = [super initWithCommandAllocator:buffer.commandAllocator])) return nil;
    [self setCommandBuffer:buffer];
    _owner = buffer;
    _everywhere = buffer->_device->_everywhere;
    _encoder = [[AdrenoRenderEncoder alloc] initWithCommandBuffer:buffer->_work descriptor:passOf(descriptor)];
    if (!_encoder) return nil;
    if (options) [_encoder continuePassWithOptions:options];
    _suspending = options & MTL4RenderEncoderOptionSuspending;
    [self setTileWidth:_encoder.tileWidth];
    [self setTileHeight:_encoder.tileHeight];
    return self;
}

- (void)endEncoding {
    [_encoder endEncoding];
    for (const auto &[heap, index] : _timestamps) [_owner writeTimestampIntoHeap:heap atIndex:index];
    if (_before) [_owner waitFor:_after before:_before];
    [super endEncoding];
    _encoder = nil;
    _owner = nil;
}

- (NSInteger)getType { return 0; }
- (id)endEncodingAndRetrieveProgramAddressTable {
    [self endEncoding];
    return [_programCapture table];
}
- (void)insertDebugSignpost:(NSString *)string { [_encoder insertDebugSignpost:string]; }
- (void)pushDebugGroup:(NSString *)string { [_encoder pushDebugGroup:string]; }
- (void)popDebugGroup { [_encoder popDebugGroup]; }

// ---- synchronization

- (uint32_t)commandBatchIdOffset { return _programCapture.offset; }
- (BOOL)commandBatchIdRangeMin:(uint32_t *)first max:(uint32_t *)last {
    if (_programCapture) return [_programCapture batchRangeMin:first max:last];
    if (first) *first = 0;
    if (last) *last = 0;
    return NO;
}
- (void)filterCounterRangeWithFirstBatch:(uint32_t)first lastBatch:(uint32_t)last filterIndex:(uint32_t)index { [_encoder refuse:_cmd]; }

- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    [_owner waitFor:after before:before];
}
- (void)barrierAfterStages:(MTLStages)after beforeQueueStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    _after |= after;
    _before |= before;
}
- (void)barrierAfterEncoderStages:(MTLStages)after beforeEncoderStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    if ((after | before) & MTLStageTile ||
        ((after & (MTLStageVertex | MTLStageFragment)) && (before & (MTLStageObject | MTLStageMesh)))) {
        [_encoder splitForBarrier];
        return [_owner waitFor:after before:before];
    }
    MTLBarrierScope scope = MTLBarrierScopeBuffers | MTLBarrierScopeTextures;
    if (after & MTLStageFragment) scope |= barrierScopeRenderTargets;
    [_encoder memoryBarrierWithScope:scope afterStages:MTLRenderStages(after) beforeStages:MTLRenderStages(before)];
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    [_encoder updateFence:fence afterStages:MTLRenderStages(stages)];
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    [_encoder waitForFence:fence beforeStages:MTLRenderStages(stages)];
}

// Query resets must be outside rendering. The first sample can precede the pass, later ones may include subsequent draws.
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                           afterStage:(MTLRenderStages)stage
                             intoHeap:(id<MTL4CounterHeap>)heap
                              atIndex:(NSUInteger)index {
    if (_drawn) _timestamps.emplace_back(heap, index);
    else [_owner writeTimestampIntoHeap:heap atIndex:index];
}

// ---- state

- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap *)mapping {
    [_encoder setColorAttachmentMap:mapping];
}
- (void)setColorStoreAction:(MTLStoreAction)action atIndex:(NSUInteger)index {
    if (index >= 8) return [_encoder refuse:_cmd];
    if (!_suspending) [_encoder setColorStoreAction:action atIndex:index];
}
- (void)setDepthStoreAction:(MTLStoreAction)action { if (!_suspending) [_encoder setDepthStoreAction:action]; }
- (void)setStencilStoreAction:(MTLStoreAction)action { if (!_suspending) [_encoder setStencilStoreAction:action]; }

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline { [_encoder setRenderPipelineState:pipeline]; }
- (void)setViewport:(MTLViewport)viewport { [_encoder setViewport:viewport]; }
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (!count || count > 16) return [_encoder refuse:_cmd];
    [_encoder setViewports:viewports count:count];
}
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping *)mappings {
    [_encoder setVertexAmplificationCount:count viewMappings:mappings];
}
- (void)setCullMode:(MTLCullMode)mode {
    if (mode > MTLCullModeBack) return [_encoder refuse:_cmd];
    [_encoder setCullMode:mode];
}
- (void)setFrontFacingWinding:(MTLWinding)winding { [_encoder setFrontFacingWinding:winding]; }
- (void)setDepthClipMode:(MTLDepthClipMode)mode { [_encoder setDepthClipMode:mode]; }
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp { [_encoder setDepthBias:bias slopeScale:slope clamp:clamp]; }
- (void)setDepthTestMinBound:(float)min maxBound:(float)max { [_encoder setDepthTestMinBound:min maxBound:max]; }
- (void)setScissorRect:(MTLScissorRect)rect { [_encoder setScissorRect:rect]; }
- (void)setScissorRects:(const MTLScissorRect *)rects count:(NSUInteger)count {
    if (!count || count > 16) return [_encoder refuse:_cmd];
    [_encoder setScissorRects:rects count:count];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)mode { [_encoder setTriangleFillMode:mode]; }
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    [_encoder setBlendColorRed:red green:green blue:blue alpha:alpha];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state { [_encoder setDepthStencilState:state]; }
- (void)setStencilReferenceValue:(uint32_t)value { [_encoder setStencilReferenceValue:value]; }
- (void)setStencilFrontReferenceValue:(uint32_t)front backReferenceValue:(uint32_t)back {
    [_encoder setStencilFrontReferenceValue:front backReferenceValue:back];
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    [_encoder setVisibilityResultMode:mode offset:offset];
}

- (void)setLineWidth:(float)width { [_encoder setLineWidth:width]; }
- (void)setDepthClipModeSPI:(NSUInteger)mode { [_encoder setDepthClipMode:MTLDepthClipMode(mode)]; }
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value { [_encoder setVertexAmplificationMode:mode value:value]; }
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode { [_encoder setCommandDataCorruptModeSPI:mode]; }
- (BOOL)isMemorylessRender { return [_encoder isMemorylessRender]; }
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index stages:(MTLRenderStages)stages {
    if (index >= 31 || buffer >= _everywhere->_length || (stages & ~allStages)) return [_encoder refuse:_cmd];
    forEachBit(NSUInteger(stages), [&](unsigned i) { _tools[i].set(index, buffer); });
    _toolsChanged |= stages;
}

// ---- arguments

- (void)setArgumentTable:(id<MTL4ArgumentTable>)table atStages:(MTLRenderStages)stages {
    forEachBit(NSUInteger(stages & allStages), [&](unsigned i) {
        if (_bindings[i].table != table) _bindings[i] = {(AdrenoArgumentTable *)table, 0};
    });
    if (!table) _toolsChanged |= stages;
}

// A client can edit a bound table, including one bound to more than one stage, up to the draw that uses it.
- (void)prepare:(MTLRenderStages)stages __attribute__((objc_direct)) {
    _drawn = true;
    if (_programCapture) {
        _encoder.programCapture = _programCapture;
        [_programCapture beginInvocation];
        _owner->_nextBatch++;
    }
    forEachBit(NSUInteger(stages), [&](unsigned i) {
        Binding &bound = _bindings[i];
        const auto stage = MTLRenderStages(1u << i);
        if ((_toolsChanged & stage) || (bound.table && bound.version != bound.table->_version)) {
            if (bound.table) [_encoder takeArguments:bound.table->_bindings atStages:stage];
            else [_encoder takeArguments:{} atStages:stage];
            bound.version = bound.table ? bound.table->_version : 0;
            forEachBit(_tools[i].active, [&](unsigned slot) {
                [_encoder setToolsDispatchBufferSPI:_tools[i].addresses[slot] atIndex:slot stages:stage];
            });
            _toolsChanged &= ~stage;
        }
    });
}

// ---- vertices

- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count {
    [self drawPrimitives:type vertexStart:start vertexCount:count instanceCount:1 baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count instanceCount:(NSUInteger)instances {
    [self drawPrimitives:type vertexStart:start vertexCount:count instanceCount:instances baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)type
           vertexStart:(NSUInteger)start
           vertexCount:(NSUInteger)count
         instanceCount:(NSUInteger)instances
          baseInstance:(NSUInteger)base {
    if (type > MTLPrimitiveTypeTriangleStrip) return [_encoder refuse:_cmd];
    [self prepare:vertices];
    [_encoder drawPrimitives:type vertexStart:start vertexCount:count instanceCount:instances baseInstance:base];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(MTLGPUAddress)address
            indexBufferLength:(NSUInteger)length {
    [self drawIndexedPrimitives:type indexCount:count indexType:indices indexBuffer:address indexBufferLength:length
                  instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(MTLGPUAddress)address
            indexBufferLength:(NSUInteger)length
                instanceCount:(NSUInteger)instances {
    [self drawIndexedPrimitives:type indexCount:count indexType:indices indexBuffer:address indexBufferLength:length
                  instanceCount:instances baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(MTLGPUAddress)address
            indexBufferLength:(NSUInteger)length
                instanceCount:(NSUInteger)instances
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (type > MTLPrimitiveTypeTriangleStrip || !validIndices(address, length, indices)) return [_encoder refuse:_cmd];
    [self prepare:vertices];
    [_encoder drawIndexedPrimitives:type indexCount:count indexType:indices indexBuffer:_everywhere indexBufferOffset:address
                  indexBufferLength:length instanceCount:instances baseVertex:baseVertex baseInstance:baseInstance];
}
- (void)drawPrimitives:(MTLPrimitiveType)type indirectBuffer:(MTLGPUAddress)indirect {
    if (type > MTLPrimitiveTypeTriangleStrip || !indirect || indirect % 4) return [_encoder refuse:_cmd];
    [_owner waitForIndirectArguments];
    [self prepare:vertices];
    [_encoder drawPrimitives:type indirectBuffer:_everywhere indirectBufferOffset:indirect];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                    indexType:(MTLIndexType)indices
                  indexBuffer:(MTLGPUAddress)address
            indexBufferLength:(NSUInteger)length
               indirectBuffer:(MTLGPUAddress)indirect {
    if (type > MTLPrimitiveTypeTriangleStrip || !validIndices(address, length, indices) || !indirect || indirect % 4)
        return [_encoder refuse:_cmd];
    [_owner waitForIndirectArguments];
    [self prepare:vertices];
    [_encoder drawIndexedPrimitives:type indexType:indices indexBuffer:_everywhere indexBufferOffset:address
                  indexBufferLength:length indirectBuffer:_everywhere indirectBufferOffset:indirect];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    [_owner waitForIndirectArguments];
    [self prepare:vertices | meshes];
    [_encoder executeCommandsInBuffer:commands withRange:range];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands indirectBuffer:(MTLGPUAddress)indirect {
    if (!indirect || indirect % 4) return [_encoder refuse:_cmd];
    [_owner waitForIndirectArguments];
    [self prepare:vertices | meshes];
    [_encoder executeCommandsInBuffer:commands indirectBuffer:_everywhere indirectBufferOffset:indirect];
}

// ---- mesh and tile functions

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= 31) return [_encoder refuse:_cmd];
    [_encoder setObjectThreadgroupMemoryLength:length atIndex:index];
}
- (void)drawMeshThreadgroups:(MTLSize)groups threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh {
    [self prepare:meshes];
    [_encoder drawMeshThreadgroups:groups threadsPerObjectThreadgroup:object threadsPerMeshThreadgroup:mesh];
}
- (void)drawMeshThreads:(MTLSize)threads threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh {
    [self prepare:meshes];
    [_encoder drawMeshThreads:threads threadsPerObjectThreadgroup:object threadsPerMeshThreadgroup:mesh];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect
                   threadsPerObjectThreadgroup:(MTLSize)object
                     threadsPerMeshThreadgroup:(MTLSize)mesh {
    if (!indirect || indirect % 4) return [_encoder refuse:_cmd];
    [_owner waitForIndirectArguments];
    [self prepare:meshes];
    [_encoder drawMeshThreadgroupsWithIndirectBuffer:_everywhere indirectBufferOffset:indirect
                        threadsPerObjectThreadgroup:object threadsPerMeshThreadgroup:mesh];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= 31) return [_encoder refuse:_cmd];
    [_encoder setThreadgroupMemoryLength:length offset:offset atIndex:index];
}
- (void)dispatchThreadsPerTile:(MTLSize)threads {
    [self prepare:MTLRenderStageTile];
    [_encoder dispatchThreadsPerTile:threads];
}
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region {
    [self prepare:MTLRenderStageTile];
    [_encoder dispatchThreadsPerTile:threads inRegion:region];
}
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region withRenderTargetArrayIndex:(uint32_t)index {
    [self prepare:MTLRenderStageTile];
    [_encoder dispatchThreadsPerTile:threads inRegion:region withRenderTargetArrayIndex:index];
}

@end
