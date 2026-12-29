// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "RenderEncoder.h"
#import "AccelerationStructure.h"
#import "Events.h"
#import "FunctionTables.h"
#import "Heap.h"
#import "IndirectCommands.h"

#include "../backend/sample_rows.h"
#include <algorithm>
#include <memory>
#include <objc/runtime.h>

namespace {

struct Topology {
    VkPrimitiveTopology vulkan;
    bool restarts;                                     // at an index of all ones
};
constexpr Topology topologies[] = {
    {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, false},
    {VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false},
    {VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, true},
    {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false},
    {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, true},
    {VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, true},          // a loop, see drawLoop
    {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, true},
};
static_assert(MTLPrimitiveTypePoint == 0 && MTLPrimitiveTypeTriangleStrip == 4);
constexpr auto lineLoop = MTLPrimitiveType(5);         // it and the fan are OpenGL's
constexpr Topology patches = {VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, false};

constexpr MTLRenderStages drawStages = MTLRenderStageVertex | MTLRenderStageFragment;
constexpr uint32_t queriesPerPool = 64;

// What a command buffer of draws begins without, kept to set it again after a tile function.
struct FixedState {
    MTLViewport viewports[16];
    NSUInteger viewportCount;
    MTLCullMode cull;
    MTLWinding winding;
    MTLTriangleFillMode fill;
    MTLDepthClipMode clip;
    NSUInteger provoking;                              // 0: the first vertex of a primitive, 1: the last
    float bias, slope, clamp, minDepth, maxDepth, blend[4], lineWidth;
    uint32_t stencilFront, stencilBack;
    id<MTLDepthStencilState> depthStencil;
};

VkIndexType indexType(MTLIndexType type) { return type == MTLIndexTypeUInt16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32; }

}  // namespace

// The GPU counts the bytes of the indices in 32 bits.
static void bindIndices(VkCommandBuffer commands, const AdrenoBuffer *index, VkDeviceSize offset, VkIndexType type,
                        VkDeviceSize length = VK_WHOLE_SIZE) {
    const VkDeviceSize available = offset < index->_length ? index->_length - offset : 0;
    vkCmdBindIndexBuffer2(commands, index->_buffer, offset, std::min<VkDeviceSize>({available, length, UINT32_MAX & ~3u}), type);
}

@implementation AdrenoRenderEncoder {
    AdrenoCommandBuffer *__unsafe_unretained _owner;
    AdrenoDevice *__unsafe_unretained _device;
    std::unique_ptr<RenderPass> _ownPass;
    std::unique_ptr<PassPart> _ownPart;
    RenderPass *_pass;
    PassPart *_part;
    Upkeep *_upkeep;
    VkCommandBuffer _commands;

    AdrenoRenderPipeline *__unsafe_unretained _pipeline;
    bool _pipelineChanged;
    bool _mappingEnabled;
    RenderPass::ColorMap _requestedMap;
    uint8_t _tileWrites;
    uint32_t _queriesUsed;
    AdrenoRenderPipeline *__unsafe_unretained _fitted; // _pipeline, or it with room for the threadgroups of a mesh draw
    VkPipeline _bound;
    uint32_t _indices[shader::render_offsets::maxGroups];
    uint32_t _indexBytes;
    uint32_t _fragmentIndices[shader::render_offsets::maxGroups];
    uint32_t _fragmentBytes;
    VkPrimitiveTopology _topology;
    StageArguments _vertex, _fragment, _object, _mesh, _tile;
    uint64_t _records[2];                              // the last addresses of _vertex and _fragment in GPU memory
    AdrenoTilePipeline *__unsafe_unretained _tilePipeline;
    FixedState _fixed;
    bool _meshesWait;                                  // the next mesh draw's functions, for those of the draws before it
    uint32_t _viewports, _scissorsSet;
    VkViewport _fullViewports[16];                     // for the linear parts of a rasterization rate map
    VkRect2D _scissors[16], _scissor;                  // and all of them together
    shader::TessellationFactors _factors;
    AdrenoMemory *__unsafe_unretained _factorMemory;
    shader::View _views[shader::mostViews];

    VkQueryPool _queries;
    AdrenoBuffer *__unsafe_unretained _tileScratch;    // held through completion by the same encoder's upkeep
    MTLVisibilityResultMode _queryMode;
}

// ---- beginning and ending

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer descriptor:(MTLRenderPassDescriptor *)descriptor {
    auto pass = std::make_unique<RenderPass>();
    auto part = std::make_unique<PassPart>();
    NSString *problem = nil;
    if (!pass->make(descriptor, &problem)) [commandBuffer fail:[@"renderCommandEncoderWithDescriptor: " stringByAppendingString:problem]];
    if (!(self = [self initWithCommandBuffer:commandBuffer pass:pass.get() part:part.get() upkeep:&commandBuffer->_upkeep])) return nil;
    _ownPass = std::move(pass);
    _ownPart = std::move(part);
    _mappingEnabled = descriptor.supportColorAttachmentMapping;
    _requestedMap = RenderPass::identity;
    return self;
}

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer pass:(RenderPass *)pass part:(PassPart *)part {
    part->upkeep.begin(commandBuffer->_device);
    return [self initWithCommandBuffer:commandBuffer pass:pass part:part upkeep:&part->upkeep];
}

- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer
                                 pass:(RenderPass *)pass
                                 part:(PassPart *)part
                               upkeep:(Upkeep *)upkeep {
    if (!(self = [super initWithCommandBuffer:commandBuffer])) return nil;
    _owner = commandBuffer;
    _device = commandBuffer->_device;
    _pass = pass;
    _part = part;
    _upkeep = upkeep;
    _views[0] = {0, 1, 0, 0};
    _commands = _part->commands = pass->beginPart(_device->_gpu);
    _upkeep->retain(_commands);
    [self setInitialState];
    return self;
}

- (void)setInitialState {
    MTLSize size = _pass->rates ? _pass->rates.screenSize : MTLSizeMake(_pass->width(), _pass->height(), 0);
    const double width = size.width, height = size.height;
    _topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    _factors.scale = 1;
    [self setViewport:{0, 0, width, height, 0, 1}];
    [self setCullMode:MTLCullModeNone];
    [self setFrontFacingWinding:MTLWindingClockwise];
    [self setTriangleFillMode:MTLTriangleFillModeFill];
    [self setProvokingVertexMode:0];
    [self setLineWidth:1];
    [self setDepthClipMode:MTLDepthClipModeClip];
    [self setDepthBias:0 slopeScale:0 clamp:0];
    [self setDepthTestMinBound:0 maxBound:1];
    [self setBlendColorRed:0 green:0 blue:0 alpha:0];
    [self setStencilReferenceValue:0];
    [self setDepthStencilState:nil];
}

// In the command buffer of the pass's next part.
- (void)restoreState __attribute__((objc_direct)) {
    const FixedState state = _fixed;
    _topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    _viewports = 0;
    [self setViewports:state.viewports count:state.viewportCount];
    [self setCullMode:state.cull];
    [self setFrontFacingWinding:state.winding];
    [self setTriangleFillMode:state.fill];
    [self setProvokingVertexMode:state.provoking];
    [self setLineWidth:state.lineWidth];
    [self setDepthClipMode:state.clip];
    [self setDepthBias:state.bias slopeScale:state.slope clamp:state.clamp];
    [self setDepthTestMinBound:state.minDepth maxBound:state.maxDepth];
    [self setBlendColorRed:state.blend[0] green:state.blend[1] blue:state.blend[2] alpha:state.blend[3]];
    [self setStencilFrontReferenceValue:state.stencilFront backReferenceValue:state.stencilBack];
    [self setDepthStencilState:state.depthStencil];
}

- (void)endEncoding {
    [self endQuery];
    if (vkEndCommandBuffer(_commands) != VK_SUCCESS) [_owner failWithoutMemoryFor:@"commands"];
    if (_ownPass) {
        PassPart *parts[] = {_part};
        if (!_owner->_failure) _pass->record(_owner, parts);
        _ownPart.reset();
        _ownPass.reset();                              // which holds the attachments
    }
    [super endEncoding];
}

- (void)continuePassWithOptions:(MTL4RenderEncoderOptions)options {
    _pass->keepBetweenEncoders(options & MTL4RenderEncoderOptionSuspending, options & MTL4RenderEncoderOptionResuming);
}

- (void)refuse:(SEL)method { [_owner fail:NSStringFromSelector(method)]; }
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index stages:(MTLRenderStages)stages {
    AdrenoBuffer *all = _device->_everywhere;
    if (index >= 31 || !all || buffer >= all->_length) return [self refuse:_cmd];
    auto *address = buffer ? all : nil;
    if (stages & MTLRenderStageVertex) _vertex.setBuffer(address, buffer, index);
    if (stages & MTLRenderStageFragment) _fragment.setBuffer(address, buffer, index);
    if (stages & MTLRenderStageTile) _tile.setBuffer(address, buffer, index);
    if (stages & MTLRenderStageObject) _object.setBuffer(address, buffer, index);
    if (stages & MTLRenderStageMesh) _mesh.setBuffer(address, buffer, index);
}
- (void)takeArguments:(const StageArguments &)table atStages:(MTLRenderStages)stages {
    if (stages & MTLRenderStageVertex) _vertex.takeBindings(table, *_upkeep);
    if (stages & MTLRenderStageFragment) _fragment.takeBindings(table, *_upkeep);
    if (stages & MTLRenderStageTile) _tile.takeBindings(table, *_upkeep);
    if (stages & MTLRenderStageObject) _object.takeBindings(table, *_upkeep);
    if (stages & MTLRenderStageMesh) _mesh.takeBindings(table, *_upkeep);
}
- (NSUInteger)getType { return 0; }                    // render, as the base class numbers its encoders

- (void)setColorStoreAction:(MTLStoreAction)action atIndex:(NSUInteger)index {
    if (index >= 8) return [self refuse:_cmd];
    _pass->setStoreAction(action, _mappingEnabled ? _pass->logicalColor(unsigned(index)) : unsigned(index));
}
- (void)setDepthStoreAction:(MTLStoreAction)action { _pass->setDepthStoreAction(action); }
- (void)setStencilStoreAction:(MTLStoreAction)action { _pass->setStencilStoreAction(action); }
// The options allow a GPU to keep less of attachments with custom sample positions, which this one never does.
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)options atIndex:(NSUInteger)index {}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)options {}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)options {}

- (void)setColorResolveTexture:(id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)plane
                         level:(NSUInteger)level
                       yInvert:(BOOL)turned
                       atIndex:(NSUInteger)index {
    if (index >= 8) return [self refuse:_cmd];
    _pass->setColorResolve((AdrenoTexture *)texture, slice, plane, level, turned, _mappingEnabled ? _pass->logicalColor(unsigned(index)) : unsigned(index));
}
- (void)setDepthResolveTexture:(id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)plane
                         level:(NSUInteger)level
                       yInvert:(BOOL)turned {
    _pass->setDepthResolve((AdrenoTexture *)texture, slice, plane, level, turned);
}
- (void)setStencilResolveTexture:(id<MTLTexture>)texture
                           slice:(NSUInteger)slice
                      depthPlane:(NSUInteger)plane
                           level:(NSUInteger)level
                         yInvert:(BOOL)turned {
    _pass->setStencilResolve((AdrenoTexture *)texture, slice, plane, level, turned);
}
- (void)setColorResolveTexture:(id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)plane
                         level:(NSUInteger)level
                       atIndex:(NSUInteger)index {
    [self setColorResolveTexture:texture slice:slice depthPlane:plane level:level yInvert:NO atIndex:index];
}
- (void)setDepthResolveTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice depthPlane:(NSUInteger)plane level:(NSUInteger)level {
    [self setDepthResolveTexture:texture slice:slice depthPlane:plane level:level yInvert:NO];
}
- (void)setStencilResolveTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice depthPlane:(NSUInteger)plane level:(NSUInteger)level {
    [self setStencilResolveTexture:texture slice:slice depthPlane:plane level:level yInvert:NO];
}

- (NSUInteger)tileWidth { return _pass->tileWidth(); }
- (NSUInteger)tileHeight { return _pass->tileHeight(); }
- (BOOL)isMemorylessRender { return NO; }

// ---- fixed function state

- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap *)mapping {
    if (!mapping) {
        _requestedMap = RenderPass::identity;
        return;
    }
    if (!_mappingEnabled) return [self refuse:_cmd];
    for (unsigned i = 0; i < 8; i++) {
        const NSUInteger physical = [mapping getPhysicalIndexForLogicalIndex:i];
        if (physical >= 8) return [self refuse:_cmd];
        _requestedMap[i] = uint8_t(physical);
    }
}

// Unused outputs may still have their initial mapping. Assign them the remaining slots so no attachment
// gets dropped. End the previous part before changing the formats inherited by its secondary command buffer.
- (bool)mapOutputsFor:(AdrenoRenderPipeline *)pipeline __attribute__((objc_direct)) {
    RenderPass::ColorMap next = RenderPass::identity;
    if (pipeline && pipeline->_inheritsColorMap) {
        next = _requestedMap;
        uint32_t available = 0xff;
        for (unsigned i = 0; i < 8; i++) {
            if (!(pipeline->_usedColors >> i & 1)) continue;
            if (!(available >> next[i] & 1)) {
                [_owner fail:@"two active shader outputs mapped to one color attachment"];
                return false;
            }
            available &= ~(1u << next[i]);
        }
        for (unsigned i = 0; i < 8; i++) {
            if (pipeline->_usedColors >> i & 1) continue;
            if (!(available >> next[i] & 1)) next[i] = uint8_t(std::countr_zero(available));
            available &= ~(1u << next[i]);
        }
    }
    if (next == _pass->colorMap()) return true;
    [self splitPass:^{ self->_pass->remapColors(next); }];
    return !_owner->_failure;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline {
    if (object_getClass((id)pipeline) == AdrenoTilePipeline.class) {        // set beside the one that draws
        _tilePipeline = (AdrenoTilePipeline *)pipeline;
        return _upkeep->retain(_tilePipeline);
    }
    AdrenoRenderPipeline *next = (AdrenoRenderPipeline *)pipeline;
    if (next == _pipeline) return;
    _upkeep->retain(next);
    _indexBytes = _fragmentBytes = 0;
    _pipeline = next;
    _pipelineChanged = true;
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)state {
    _fixed.depthStencil = state;
    if (state) return [(AdrenoDepthStencil *)state setIn:_commands];
    vkCmdSetDepthTestEnable(_commands, false);
    vkCmdSetDepthWriteEnable(_commands, false);
    vkCmdSetStencilTestEnable(_commands, false);
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    std::copy_n(viewports, count, _fixed.viewports);
    _fixed.viewportCount = count;
    VkViewport flipped[16];
    // OpenGL clips z at -w and has -1..1 become the range, which starts at -(zfar - znear) for 0 then. Where Vulkan has no such range,
    // for the renderer's own clears and copies with a z of 0..1, the usual clip space gives the same depth.
    const double lowest = 2 * viewports[0].znear - viewports[0].zfar;
    const bool symmetric = _pass->isOpenGL() && lowest >= 0 && lowest <= 1;
    for (NSUInteger i = 0; i < count; i++) {
        const MTLViewport &one = viewports[i];         // Metal's clip space points up, Vulkan's down
        flipped[i] = {float(one.originX), float(one.originY + one.height), float(one.width), float(-one.height), float(one.znear), float(one.zfar)};
        if (_pass->isTurned()) {
            flipped[i].y = _pass->height() - flipped[i].y;
            flipped[i].height = -flipped[i].height;
        }
    }
    if (symmetric)
        for (NSUInteger i = 0; i < count; i++) flipped[i].minDepth = 2 * flipped[i].minDepth - flipped[i].maxDepth;
    vkCmdSetDepthClipNegativeOneToOneEXT(_commands, symmetric);
    if (_pass->rates) std::copy_n(flipped, count, _fullViewports);
    vkCmdSetViewportWithCount(_commands, uint32_t(count), flipped);
    if (count != _viewports) {
        _viewports = uint32_t(count);
        [self applyScissors];
    }
}
- (void)setViewport:(MTLViewport)viewport { [self setViewports:&viewport count:1]; }

- (void)setScissorRects:(const MTLScissorRect *)rects count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) {
        const uint32_t x = uint32_t(std::min<NSUInteger>(rects[i].x, _pass->width())), y = uint32_t(std::min<NSUInteger>(rects[i].y, _pass->height()));
        const uint32_t width = uint32_t(std::min<NSUInteger>(rects[i].width, _pass->width() - x));
        const uint32_t height = uint32_t(std::min<NSUInteger>(rects[i].height, _pass->height() - y));
        _scissors[i] = {{int32_t(x), int32_t(_pass->isTurned() ? _pass->height() - y - height : y)}, {width, height}};
    }
    _scissorsSet = uint32_t(count);
    [self applyScissors];
}
- (void)setScissorRect:(MTLScissorRect)rect { [self setScissorRects:&rect count:1]; }

// Vulkan wants one for each viewport. Metal's are the whole target until they are set.
- (void)applyScissors __attribute__((objc_direct)) {
    _scissor = {};
    for (uint32_t i = 0; i < _viewports; i++) {
        if (i >= _scissorsSet) _scissors[i] = {{0, 0}, {_pass->width(), _pass->height()}};
        _scissor = join(_scissor, _scissors[i]);
    }
    vkCmdSetScissorWithCount(_commands, _viewports, _scissors);
}

- (void)setCullMode:(MTLCullMode)mode {
    _fixed.cull = mode;
    static constexpr VkCullModeFlags modes[] = {VK_CULL_MODE_NONE, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_BACK_BIT};
    vkCmdSetCullMode(_commands, modes[mode]);
}
- (void)setFrontFacingWinding:(MTLWinding)winding {
    _fixed.winding = winding;
    vkCmdSetFrontFace(_commands, (winding == MTLWindingClockwise) != _pass->isTurned() ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)mode {
    _fixed.fill = mode;
    vkCmdSetPolygonModeEXT(_commands, mode == MTLTriangleFillModeFill ? VK_POLYGON_MODE_FILL : VK_POLYGON_MODE_LINE);
}
- (void)setProvokingVertexMode:(NSUInteger)mode {
    _fixed.provoking = mode;
    vkCmdSetProvokingVertexModeEXT(_commands, mode ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
}
- (void)setDepthClipMode:(MTLDepthClipMode)mode {
    _fixed.clip = mode;
    vkCmdSetDepthClampEnableEXT(_commands, mode == MTLDepthClipModeClamp);
    vkCmdSetDepthClipEnableEXT(_commands, mode == MTLDepthClipModeClip);
}
- (void)setDepthClipModeSPI:(NSUInteger)mode { [self setDepthClipMode:MTLDepthClipMode(mode)]; }
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp {
    _fixed.bias = bias, _fixed.slope = slope, _fixed.clamp = clamp;
    vkCmdSetDepthBiasEnable(_commands, bias != 0 || slope != 0);
    vkCmdSetDepthBias(_commands, bias, clamp, slope);
}
- (void)setDepthTestMinBound:(float)min maxBound:(float)max {
    _fixed.minDepth = min, _fixed.maxDepth = max;
    vkCmdSetDepthBoundsTestEnable(_commands, min > 0 || max < 1);
    vkCmdSetDepthBounds(_commands, min, max);
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    const float constants[4] = {red, green, blue, alpha};
    std::copy_n(constants, 4, _fixed.blend);
    vkCmdSetBlendConstants(_commands, constants);
}
- (void)setStencilReferenceValue:(uint32_t)value {
    _fixed.stencilFront = _fixed.stencilBack = value;
    vkCmdSetStencilReference(_commands, VK_STENCIL_FACE_FRONT_AND_BACK, value);
}
- (void)setStencilFrontReferenceValue:(uint32_t)front backReferenceValue:(uint32_t)back {
    _fixed.stencilFront = front, _fixed.stencilBack = back;
    vkCmdSetStencilReference(_commands, VK_STENCIL_FACE_FRONT_BIT, front);
    vkCmdSetStencilReference(_commands, VK_STENCIL_FACE_BACK_BIT, back);
}
- (void)setLineWidth:(float)width {
    _fixed.lineWidth = width;
    vkCmdSetLineWidth(_commands, std::clamp(width, 1.f, _device.limits->maxLineWidth));
}
// What OpenGL's renderer says before its draws and is so anyway: positions go through the viewport, the index of all ones restarts a
// strip, an alpha test is in the pipeline, and a clear by drawing is a draw.
- (void)setViewportTransformEnabled:(BOOL)enabled {
    if (!enabled) [self refuse:_cmd];
}
- (void)setPrimitiveRestartEnabled:(BOOL)enabled {}
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index {}
- (void)setAlphaTestReferenceValue:(float)value {}
- (void)setDepthCleared {}
- (void)setStencilCleared {}
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode {}

- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping *)mappings {
    if (!count || count > shader::mostViews) return [self refuse:_cmd];
    for (uint32_t i = 0; i < count; i++)
        _views[i] = {i, uint32_t(count), mappings ? mappings[i].viewportArrayIndexOffset : 0, mappings ? mappings[i].renderTargetArrayIndexOffset : 0};
}
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value {
    if (value > 1) [self refuse:_cmd];
}

// ---- arguments

#define STAGE(NAME, TABLE)                                                                                                            \
    - (void)set##NAME##Buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {                             \
        AdrenoBuffer *bound = (AdrenoBuffer *)buffer;                                                                                 \
        _upkeep->retain(bound);                                                                                                  \
        TABLE.setBuffer(bound, offset, index);                                                                                        \
    }                                                                                                                                 \
    - (void)set##NAME##BufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index { TABLE.setBufferOffset(offset, index); }            \
    - (void)set##NAME##Buffers:(const id<MTLBuffer> __unsafe_unretained [])buffers                                                    \
                       offsets:(const NSUInteger[])offsets                                                                            \
                     withRange:(NSRange)range {                                                                                       \
        for (NSUInteger i = 0; i < range.length; i++) [self set##NAME##Buffer:buffers[i] offset:offsets[i] atIndex:range.location + i]; \
    }                                                                                                                                 \
    - (void)set##NAME##Bytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {                                \
        TABLE.setInlineBytes(*_upkeep, bytes, length, index);                                                                     \
    }                                                                                                                                 \
    - (void)set##NAME##Texture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {                                                    \
        AdrenoTexture *bound = (AdrenoTexture *)texture;                                                                              \
        _upkeep->retain(bound);                                                                                                  \
        TABLE.setTexture(bound, index);                                                                                               \
    }                                                                                                                                 \
    - (void)set##NAME##Textures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {                      \
        for (NSUInteger i = 0; i < range.length; i++) [self set##NAME##Texture:textures[i] atIndex:range.location + i];               \
    }                                                                                                                                 \
    - (void)set##NAME##SamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {                                          \
        AdrenoSampler *bound = (AdrenoSampler *)sampler;                                                                              \
        if (bound) _upkeep->retain(bound);                                                                                       \
        TABLE.setSampler(bound ? bound->_slot : 0, index);                                                                            \
    }                                                                                                                                 \
    - (void)set##NAME##SamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {            \
        for (NSUInteger i = 0; i < range.length; i++) [self set##NAME##SamplerState:samplers[i] atIndex:range.location + i];          \
    }                                                                                                                                 \
    - (void)set##NAME##SamplerState:(id<MTLSamplerState>)sampler                                                                      \
                        lodMinClamp:(float)min                                                                                        \
                        lodMaxClamp:(float)max                                                                                        \
                            atIndex:(NSUInteger)index {                                                                               \
        AdrenoSampler *bound = (AdrenoSampler *)sampler;                                                                              \
        if (bound) _upkeep->retain(bound);                                                                                       \
        TABLE.setSampler(bound ? [bound slotWithLodMin:min max:max] : 0, index);                                                      \
    }                                                                                                                                 \
    - (void)set##NAME##SamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers                                       \
                        lodMinClamps:(const float[])min                                                                               \
                        lodMaxClamps:(const float[])max                                                                               \
                           withRange:(NSRange)range {                                                                                 \
        for (NSUInteger i = 0; i < range.length; i++)                                                                                 \
            [self set##NAME##SamplerState:samplers[i] lodMinClamp:min[i] lodMaxClamp:max[i] atIndex:range.location + i];              \
    }
STAGE(Vertex, _vertex)
STAGE(Fragment, _fragment)
STAGE(Object, _object)
STAGE(Mesh, _mesh)
STAGE(Tile, _tile)
#undef STAGE

- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    _tile.setThreadgroupMemory(uint32_t(length), index);
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    _object.setThreadgroupMemory(uint32_t(length), index);
}
#define STAGE(NAME, TABLE)                                                                                                            \
    - (void)set##NAME##Functions:(AdrenoFunctionTable *)table atIndex:(NSUInteger)index __attribute__((objc_direct)) {                \
        bind(TABLE, *_upkeep, table, index, [&](AdrenoMemory *memory) {                                                               \
            [self useMemory:memory usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:MTLRenderStage##NAME];                   \
        });                                                                                                                           \
    }                                                                                                                                 \
    - (void)set##NAME##VisibleFunctionTable:(id<MTLVisibleFunctionTable>)table atBufferIndex:(NSUInteger)index {                      \
        [self set##NAME##Functions:(AdrenoVisibleFunctionTable *)table atIndex:index];                                                \
    }                                                                                                                                 \
    - (void)set##NAME##VisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])tables                         \
                             withBufferRange:(NSRange)range {                                                                         \
        for (NSUInteger i = 0; i < range.length; i++) [self set##NAME##VisibleFunctionTable:tables[i] atBufferIndex:range.location + i]; \
    }                                                                                                                                 \
    - (void)set##NAME##IntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)table atBufferIndex:(NSUInteger)index {            \
        [self set##NAME##Functions:(AdrenoIntersectionFunctionTable *)table atIndex:index];                                           \
    }                                                                                                                                 \
    - (void)set##NAME##IntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])tables               \
                                  withBufferRange:(NSRange)range {                                                                    \
        for (NSUInteger i = 0; i < range.length; i++)                                                                                 \
            [self set##NAME##IntersectionFunctionTable:tables[i] atBufferIndex:range.location + i];                                   \
    }                                                                                                                                 \
    - (void)set##NAME##AccelerationStructure:(id<MTLAccelerationStructure>)structure atBufferIndex:(NSUInteger)index {                \
        AdrenoAccelerationStructure *bound = (AdrenoAccelerationStructure *)structure;                                                \
        _upkeep->retain(bound);                                                                                                       \
        TABLE.setAddress(bound ? bound->_address : 0, bound ? bound->_memory : nil, index);                                           \
    }
STAGE(Vertex, _vertex)
STAGE(Fragment, _fragment)
#undef STAGE

- (void)setFragmentTexture:(id<MTLTexture>)texture
            atTextureIndex:(NSUInteger)textureIndex
              samplerState:(id<MTLSamplerState>)sampler
            atSamplerIndex:(NSUInteger)samplerIndex {
    [self setFragmentTexture:texture atIndex:textureIndex];
    [self setFragmentSamplerState:sampler atIndex:samplerIndex];
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    AdrenoBuffer *bound = (AdrenoBuffer *)buffer;
    _upkeep->retain(bound);
    _vertex.setBuffer(bound, offset, index, stride);
}
- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    _vertex.setBufferOffset(offset, index);
    _vertex.setStride(stride, index);
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers
                 offsets:(const NSUInteger[])offsets
        attributeStrides:(const NSUInteger[])strides
               withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setVertexBuffer:buffers[i] offset:offsets[i] attributeStride:strides[i] atIndex:range.location + i];
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    _vertex.setInlineBytes(*_upkeep, bytes, length, index, stride);
}

- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)stride {
    AdrenoBuffer *bound = (AdrenoBuffer *)buffer;
    _upkeep->retain(bound);
    _factorMemory = bound ? bound->_memory : nil;
    _factors.address = bound ? bound->_address + offset : 0;
    _factors.instanceStride = uint32_t(stride);
    _vertex.rewrite();
}
- (void)setTessellationFactorScale:(float)scale {
    _factors.scale = scale;
    _vertex.rewrite();
}

// ---- drawing

- (void)use:(AdrenoMemory *__unsafe_unretained)memory by:(Unit)unit written:(bool)written __attribute__((objc_direct)) {
    Access &access = _part->accesses[memory];
    access.reads |= bit(unit);
    if (written) access.writes |= bit(unit);
}

- (void)useArgumentsOf:(StageArguments &)table stage:(const StageInterface &)stage unit:(Unit)unit __attribute__((objc_direct)) {
    table.forEachMemory(stage.arguments,
                        [&](AdrenoMemory *__unsafe_unretained memory, bool written) { [self use:memory by:unit written:written]; });
    table.forEachCopy(stage.arguments, [&](AdrenoTexture *__unsafe_unretained texture, bool written) { _part->copies.add(texture, written); });
}

- (void)writeArgumentsOf:(StageArguments &)table
                   stage:(const StageInterface &)stage
                    unit:(Unit)unit
                  offset:(uint32_t)offset
                 factors:(const shader::TessellationFactors *)factors __attribute__((objc_direct)) {
    [self useArgumentsOf:table stage:stage unit:unit];
    shader::Imageblock block = {};
    if (stage.arguments.imageblock && ![self describeImageblock:block for:stage by:unit]) return;
    const bool fragment = unit == UnitFragment;
    const uint32_t length = fragment ? _fragmentBytes : _indexBytes;
    if (length) {
        // Stack scratch replaces only the immutable argument record, never a bound buffer.
        alignas(16) unsigned char packet[128]{};
        const auto &plan = fragment ? _pipeline->_fragmentPlan : _pipeline->_indexPlan;
        table.write(*_upkeep, stage, nullptr, 0, factors, 0, &block,
                    fragment ? _fragmentIndices : _indices, plan.bytes(), packet);
        vkCmdPushConstants(_commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL,
                           fragment ? 96u : 32u, length, packet);
        _records[fragment] = 0;
        return;
    }
    const uint64_t record = table.write(*_upkeep, stage, nullptr, 0, factors, 0, &block);
    _records[unit == UnitFragment] = record;
    vkCmdPushConstants(_commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL, offset, sizeof record, &record);
}

// The imageblock that the application lays out itself, for a function of STAGE.
- (bool)describeImageblock:(shader::Imageblock &)block for:(const StageInterface &)stage by:(Unit)unit __attribute__((objc_direct)) {
    block.pitch = _pass->imageblockPitch();
    block.size[0] = _pass->tileWidth();
    block.size[1] = _pass->tileHeight();
    block.target[0] = _pass->width();
    block.target[1] = _pass->height();
    block.turnedRows = _pass->isTurned() ? _pass->height() : 0;
    if (!stage.imageblockBytes) return true;
    AdrenoBuffer *buffer = _pass->imageblock(_device, stage.imageblockBytes);
    if (!buffer) {
        [_owner failWithoutMemoryFor:@"an imageblock"];
        return false;
    }
    _upkeep->retain(buffer);
    [self use:buffer->_memory by:unit written:true];
    block.address = buffer->_address;
    block.bytes = _pass->imageblockBytes();
    block.layerStride = _pass->imageblockLayerStride();
    if (unit == UnitFragment) block.layer = _pass->layers() - 1;
    return true;
}

- (void)bindVertexBuffers __attribute__((objc_direct)) {
    const VertexBuffers &wanted = _pipeline->_vertexBuffers;
    if (!wanted.used) return;
    const VkBuffer everywhere = _device->_everywhere ? _device->_everywhere->_buffer : VK_NULL_HANDLE;
    VkBuffer handles[31] = {};
    VkDeviceSize offsets[31] = {}, sizes[31] = {}, strides[31] = {};
    forEachBit(wanted.used, [&](unsigned i) {
        const BoundBuffer &bound = _vertex.buffer(i);
        handles[i] = bound.handle;
        offsets[i] = bound.offset;
        // The GPU counts a range in 32 bits, and what an argument table names by its address has no end.
        sizes[i] = handles[i] && handles[i] == everywhere ? UINT32_MAX : VK_WHOLE_SIZE;
        strides[i] = wanted.dynamicStrides >> i & 1 ? bound.stride : wanted.strides[i];
        if (bound.memory) [self use:bound.memory by:UnitVertex written:false];
    });
    // The whole range at once: each call has the GPU load every buffer again.
    const uint32_t first = std::countr_zero(wanted.used);
    vkCmdBindVertexBuffers2(_commands, first, std::bit_width(wanted.used) - first, handles + first, offsets + first, sizes + first, strides + first);
}

// Binds PIPELINE and the arguments of its fragment function.
- (bool)bind:(AdrenoRenderPipeline *)pipeline __attribute__((objc_direct)) {
    if (_mappingEnabled && ![self mapOutputsFor:_pipeline]) return false;
    if ((_indexBytes || _fragmentBytes) &&
        (pipeline != _pipeline || pipeline->_mesh.pipeline || !pipeline->_indexPipeline)) {
        _indexBytes = _fragmentBytes = 0;
        _pipelineChanged = true;
    }
    if (!_pipelineChanged && pipeline == _fitted && !_fragment.changed()) {
        [_programCapture recordPipeline:_bound computeType:nil];
        return true;
    }
    // The fragment function is compiled for the textures that hold codes.
    AdrenoRenderPipeline *fitting = [pipeline pipelineForCodedTextures:_fragment.coded(pipeline->_fragment.arguments) in:_owner];
    if (!fitting) return false;
    // A coded-texture variant or a mesh always uses the ordinary vertex path.
    // Binding a mesh or a specialized pipeline can bypass the ordinary
    // draw selector. Never apply a stale packet length to a new interface.
    if ((_indexBytes || _fragmentBytes) &&
        (fitting != _pipeline ||
         _indexBytes != fitting->_indexPlan.pushed(false, fitting->_vertex.arguments.bytes()) ||
         _fragmentBytes != fitting->_fragmentPlan.pushed(true, fitting->_fragment.arguments.bytes()))) {
        _indexBytes = _fragmentBytes = 0;
        _pipelineChanged = true;
    }
    const VkPipeline selected = (_indexBytes || _fragmentBytes) && fitting == _pipeline && fitting->_indexPipeline ?
        fitting->_indexPipeline : fitting->_pipeline;
    [_programCapture recordPipeline:selected computeType:nil];
    _fitted = pipeline;
    if (selected != _bound) {
        vkCmdBindPipeline(_commands, VK_PIPELINE_BIND_POINT_GRAPHICS, selected);
        _bound = selected;
    }
    [self writeArgumentsOf:_fragment
                     stage:fitting->_fragment
                      unit:UnitFragment
                    offset:shader::recordAddressOffset(shader::Stage::Fragment)
                   factors:nullptr];
    return true;
}

- (void)willDraw:(const Topology &)topology __attribute__((objc_direct)) {
    _part->usedColors |= _pipeline->_usedColors;
    _pipelineChanged = false;
    if (topology.vulkan != _topology) {
        _topology = topology.vulkan;
        vkCmdSetPrimitiveTopology(_commands, topology.vulkan);
        vkCmdSetPrimitiveRestartEnable(_commands, topology.restarts);
    }
    _part->drawn = join(_part->drawn, _scissor);
    _part->draws = true;
}

// Everything a draw needs besides itself; false when it cannot be drawn.
- (bool)prepareToDraw:(const Topology &)topology __attribute__((objc_direct)) {
    return [self prepareToDraw:topology inlineVertex:true];
}

- (bool)prepareToDraw:(const Topology &)topology inlineVertex:(bool)allow __attribute__((objc_direct)) {
    if (!_pipeline || _pipeline->_mesh.pipeline) {
        [_owner fail:_pipeline ? @"a draw of vertices with a mesh pipeline" : @"a draw without a render pipeline"];
        return false;
    }
    const bool fast = allow && _pipeline->_indexPipeline && !_mappingEnabled &&
        _fragment.coded(_pipeline->_fragment.arguments) == _pipeline->_fragment.arguments.codedTextures &&
        (!_pipeline->_indexPlan.codeBytes ||
          _vertex.inlineOffsets(_pipeline->_indexPlan, _pipeline->_vertex.arguments.buffers, _indices)) &&
        (!_pipeline->_fragmentPlan.codeBytes ||
          _fragment.inlineOffsets(_pipeline->_fragmentPlan, _pipeline->_fragment.arguments.buffers, _fragmentIndices));
    const uint32_t bytes = fast ? _pipeline->_indexPlan.pushed(false, _pipeline->_vertex.arguments.bytes()) : 0;
    const uint32_t fsBytes = fast ? _pipeline->_fragmentPlan.pushed(true, _pipeline->_fragment.arguments.bytes()) : 0;
    if (_indexBytes != bytes || _fragmentBytes != fsBytes) {
        _fragmentBytes = fsBytes;
        _pipelineChanged = true;
        _indexBytes = bytes;
    }
    if (![self bind:_pipeline]) return false;
    if (_pipelineChanged || _vertex.changed()) {
        if (_vertex.coded(_pipeline->_vertex.arguments)) {
            [_owner fail:@"a texture of video or an extended range in a vertex function"];
            return false;
        }
        const bool tessellated = _pipeline->_tessellation.vertices != 0;
        shader::TessellationFactors factors = _factors;
        if (tessellated) {
            const MTLTessellationFactorStepFunction step = _pipeline->_factorStep;
            const bool perPatch = step == MTLTessellationFactorStepFunctionPerPatch || step == MTLTessellationFactorStepFunctionPerPatchAndPerInstance;
            const bool perInstance = step == MTLTessellationFactorStepFunctionPerInstance || step == MTLTessellationFactorStepFunctionPerPatchAndPerInstance;
            const uint32_t bytes = _pipeline->_tessellation.vertices == 3 ? sizeof(MTLTriangleTessellationFactorsHalf) : sizeof(MTLQuadTessellationFactorsHalf);
            factors.patchStride = perPatch ? bytes : 0;
            if (!perInstance) factors.instanceStride = 0;
            if (!_pipeline->_scalesFactors) factors.scale = 1;
            factors.most = _pipeline->_mostFactor;
            if (_factorMemory) [self use:_factorMemory by:UnitVertex written:false];
        }
        [self bindVertexBuffers];
        [self writeArgumentsOf:_vertex
                         stage:_pipeline->_vertex
                          unit:UnitVertex
                        offset:shader::recordAddressOffset(shader::Stage::Vertex)
                       factors:tessellated ? &factors : nullptr];
    }
    [self willDraw:topology];
    return true;
}

// A separable piecewise-linear map can use ordinary hardware rasterization.
// Restrict each transformed viewport to a disjoint rectangle. Adjacent pieces
// with the same slope need just one draw.
struct Band {
    float scale, translate;
    int32_t begin, end;
};

static unsigned bands(const RatePoint *points, unsigned axis, Band *out) {
    unsigned n = 0;
    float screen = 0, pixel = 0;
    for (unsigned i = 0; i < 3; i++) {
        float s = points[i].screen[axis], p = points[i].physical[axis];
        float rate = (p - pixel) / (s - screen);
        if (n && out[n - 1].scale == rate) out[n - 1].end = int32_t(p);
        else out[n++] = {rate, pixel - rate * screen, int32_t(pixel), int32_t(p)};
        screen = s;
        pixel = p;
    }
    return n;
}

- (void)eachRegion:(void(NS_NOESCAPE ^)(void))draw __attribute__((objc_direct)) {
    if (!_pass->rates) return draw();
    const RatePoint *points = _pass->rates->_points;
    Band horizontal[3], vertical[3];
    unsigned nx = bands(points, 0, horizontal), ny = bands(points, 1, vertical);
    VkViewport views[16];
    VkRect2D clips[16];
    for (unsigned j = 0; j < ny; j++) for (unsigned i = 0; i < nx; i++) {
        Band x = horizontal[i], y = vertical[j];
        if (_pass->isTurned()) {
            int32_t h = int32_t(_pass->height());
            y = {y.scale, h * (1 - y.scale) - y.translate, h - y.end, h - y.begin};
        }
        bool used = false;
        for (unsigned v = 0; v < _viewports; v++) {
            auto &view = views[v];
            view = _fullViewports[v];
            view.x = view.x * x.scale + x.translate;
            view.y = view.y * y.scale + y.translate;
            view.width *= x.scale;
            view.height *= y.scale;
            const VkRect2D &r = _scissors[v];
            int32_t left = std::max(x.begin, r.offset.x), top = std::max(y.begin, r.offset.y);
            int32_t w = std::min(x.end, r.offset.x + int32_t(r.extent.width)) - left;
            int32_t h = std::min(y.end, r.offset.y + int32_t(r.extent.height)) - top;
            clips[v] = w > 0 && h > 0 ? VkRect2D{{left, top}, {uint32_t(w), uint32_t(h)}} : VkRect2D{};
            used |= w > 0 && h > 0;
        }
        if (!used) continue;
        vkCmdSetViewportWithCount(_commands, _viewports, views);
        vkCmdSetScissorWithCount(_commands, _viewports, clips);
        draw();
    }
    vkCmdSetViewportWithCount(_commands, _viewports, _fullViewports);
    vkCmdSetScissorWithCount(_commands, _viewports, _scissors);
}

// Records DRAW for each view that the vertices go to.
- (void)eachView:(void(NS_NOESCAPE ^)(void))draw __attribute__((objc_direct)) {
    if (_pipeline->_views == 1) return [self eachRegion:draw];
    for (uint32_t i = 0; i < _views[0].count && i < _pipeline->_views; i++) {
        vkCmdPushConstants(_commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL, shader::viewOffset, sizeof _views[i], &_views[i]);
        [self eachRegion:draw];
    }
}

// Strips that end where they began. INDEX gives the vertices, of which one of all ones begins another loop.
template <typename Index>
static void drawLoop(VkCommandBuffer commands, Upkeep &upkeep, NSUInteger count, Index index, NSUInteger instances, NSInteger baseVertex,
                     NSUInteger baseInstance) {
    std::vector<uint32_t> strip;
    strip.reserve(count + 1);
    size_t first = 0;
    auto close = [&] {
        if (strip.size() > first) strip.push_back(strip[first]);
    };
    for (NSUInteger i = 0; i < count; i++) {
        const uint32_t vertex = index(i);
        if (vertex == UINT32_MAX) close();
        strip.push_back(vertex);
        if (vertex == UINT32_MAX) first = strip.size();
    }
    close();
    if (strip.empty()) return;
    const Slice indices = upkeep.copy(strip.data(), strip.size() * sizeof strip[0]);
    if (!indices.contents) return;
    vkCmdBindIndexBuffer(commands, indices.buffer, indices.offset, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(commands, uint32_t(strip.size()), uint32_t(instances), 0, int32_t(baseVertex), uint32_t(baseInstance));
}

- (void)drawPrimitives:(MTLPrimitiveType)type
           vertexStart:(NSUInteger)start
           vertexCount:(NSUInteger)count
         instanceCount:(NSUInteger)instances
          baseInstance:(NSUInteger)base {
    if (![self prepareToDraw:topologies[type]]) return;
    if (type == lineLoop) return [self eachView:^{ drawLoop(_commands, *_upkeep, count, [](NSUInteger i) { return uint32_t(i); }, instances, start, base); }];
    [self eachView:^{ vkCmdDraw(_commands, uint32_t(count), uint32_t(instances), uint32_t(start), uint32_t(base)); }];
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count instanceCount:(NSUInteger)instances {
    [self drawPrimitives:type vertexStart:start vertexCount:count instanceCount:instances baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count {
    [self drawPrimitives:type vertexStart:start vertexCount:count instanceCount:1 baseInstance:0];
}

- (void)readBuffer:(AdrenoBuffer *)buffer by:(Unit)unit __attribute__((objc_direct)) {
    _upkeep->retain(buffer);
    [self use:buffer->_memory by:unit written:false];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(id<MTLBuffer>)buffer
            indexBufferOffset:(NSUInteger)offset
                instanceCount:(NSUInteger)instances
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    [self drawIndexedPrimitives:type indexCount:count indexType:indices indexBuffer:(AdrenoBuffer *)buffer indexBufferOffset:offset
              indexBufferLength:NSUIntegerMax instanceCount:instances baseVertex:baseVertex baseInstance:baseInstance];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(AdrenoBuffer *)index
            indexBufferOffset:(NSUInteger)offset
            indexBufferLength:(NSUInteger)length
                instanceCount:(NSUInteger)instances
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (![self prepareToDraw:topologies[type]]) return;
    if (type == lineLoop) {
        const auto *bytes = (const uint8_t *)index.contents + offset;
        if (!index.contents) return [_owner fail:@"a line loop whose indices the CPU cannot read"];
        if (indices == MTLIndexTypeUInt32)
            return [self eachView:^{
                drawLoop(_commands, *_upkeep, count, [&](NSUInteger i) { return ((const uint32_t *)bytes)[i]; }, instances, baseVertex, baseInstance);
            }];
        return [self eachView:^{
            drawLoop(_commands, *_upkeep, count, [&](NSUInteger i) {
                const uint16_t vertex = ((const uint16_t *)bytes)[i];
                return vertex == UINT16_MAX ? UINT32_MAX : vertex;
            }, instances, baseVertex, baseInstance);
        }];
    }
    [self readBuffer:index by:UnitVertex];
    bindIndices(_commands, index, offset, indexType(indices), length);
    [self eachView:^{ vkCmdDrawIndexed(_commands, uint32_t(count), uint32_t(instances), 0, int32_t(baseVertex), uint32_t(baseInstance)); }];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(id<MTLBuffer>)buffer
            indexBufferOffset:(NSUInteger)offset
                instanceCount:(NSUInteger)instances {
    [self drawIndexedPrimitives:type indexCount:count indexType:indices indexBuffer:buffer indexBufferOffset:offset
                  instanceCount:instances baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(id<MTLBuffer>)buffer
            indexBufferOffset:(NSUInteger)offset {
    [self drawIndexedPrimitives:type indexCount:count indexType:indices indexBuffer:buffer indexBufferOffset:offset
                  instanceCount:1 baseVertex:0 baseInstance:0];
}

// Metal and Vulkan lay the arguments of indirect draws out alike.
- (void)drawPrimitives:(MTLPrimitiveType)type indirectBuffer:(id<MTLBuffer>)buffer indirectBufferOffset:(NSUInteger)offset {
    static_assert(sizeof(MTLDrawPrimitivesIndirectArguments) == sizeof(VkDrawIndirectCommand));
    if (![self prepareToDraw:topologies[type]]) return;
    AdrenoBuffer *indirect = (AdrenoBuffer *)buffer;
    [self readBuffer:indirect by:UnitCommand];
    [self eachView:^{ vkCmdDrawIndirect(_commands, indirect->_buffer, offset, 1, 0); }];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                    indexType:(MTLIndexType)indices
                  indexBuffer:(id<MTLBuffer>)buffer
            indexBufferOffset:(NSUInteger)offset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectOffset {
    [self drawIndexedPrimitives:type indexType:indices indexBuffer:(AdrenoBuffer *)buffer indexBufferOffset:offset
              indexBufferLength:NSUIntegerMax indirectBuffer:(AdrenoBuffer *)indirectBuffer indirectBufferOffset:indirectOffset];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                    indexType:(MTLIndexType)indices
                  indexBuffer:(AdrenoBuffer *)index
            indexBufferOffset:(NSUInteger)offset
            indexBufferLength:(NSUInteger)length
               indirectBuffer:(AdrenoBuffer *)indirect
         indirectBufferOffset:(NSUInteger)indirectOffset {
    static_assert(sizeof(MTLDrawIndexedPrimitivesIndirectArguments) == sizeof(VkDrawIndexedIndirectCommand));
    if (![self prepareToDraw:topologies[type]]) return;
    [self readBuffer:index by:UnitVertex];
    [self readBuffer:indirect by:UnitCommand];
    bindIndices(_commands, index, offset, indexType(indices), length);
    [self eachView:^{ vkCmdDrawIndexedIndirect(_commands, indirect->_buffer, indirectOffset, 1, 0); }];
}

// A patch is one vertex, whose index is the patch's; see shader::TessellationFactors.
- (void)drawPatches:(NSUInteger)controlPoints
                patchStart:(NSUInteger)start
                patchCount:(NSUInteger)count
          patchIndexBuffer:(id<MTLBuffer>)buffer
    patchIndexBufferOffset:(NSUInteger)offset
             instanceCount:(NSUInteger)instances
              baseInstance:(NSUInteger)baseInstance {
    if (![self prepareToDraw:patches]) return;
    if (!buffer) return [self eachView:^{ vkCmdDraw(_commands, uint32_t(count), uint32_t(instances), uint32_t(start), uint32_t(baseInstance)); }];
    AdrenoBuffer *index = (AdrenoBuffer *)buffer;
    [self readBuffer:index by:UnitVertex];
    bindIndices(_commands, index, offset, VK_INDEX_TYPE_UINT32);
    [self eachView:^{ vkCmdDrawIndexed(_commands, uint32_t(count), uint32_t(instances), uint32_t(start), 0, uint32_t(baseInstance)); }];
}
// The function itself reads the indices, which its pipeline knows the width of.
- (void)drawIndexedPatches:(NSUInteger)controlPoints
                       patchStart:(NSUInteger)start
                       patchCount:(NSUInteger)count
                 patchIndexBuffer:(id<MTLBuffer>)buffer
           patchIndexBufferOffset:(NSUInteger)offset
          controlPointIndexBuffer:(id<MTLBuffer>)indices
    controlPointIndexBufferOffset:(NSUInteger)indexOffset
                    instanceCount:(NSUInteger)instances
                     baseInstance:(NSUInteger)baseInstance {
    AdrenoBuffer *points = (AdrenoBuffer *)indices;
    _factors.controlPointIndices = points->_address + indexOffset;
    _vertex.rewrite();
    [self readBuffer:points by:UnitVertex];
    [self drawPatches:controlPoints patchStart:start patchCount:count patchIndexBuffer:buffer patchIndexBufferOffset:offset
        instanceCount:instances baseInstance:baseInstance];
}

// What it takes to run an object or mesh function for a draw, whose shader::MeshDraw is at the address DRAW.
- (MeshCommands::Function)commandsFor:(const MeshStage &)stage
                            arguments:(StageArguments &)table
                             dispatch:(adreno::Dispatch)dispatch
                              threads:(MTLSize)threads
                                 draw:(uint64_t)draw __attribute__((objc_direct)) {
    if (!stage.pipeline) return {};
    [self useArgumentsOf:table stage:stage.interface unit:UnitCompute];
    shader::Grid grid = {};
    memcpy(grid.threads, dispatch.threadsPerGrid, sizeof grid.threads);
    const uint32_t declared = (stage.threadgroupBytes + 15) & ~15u;
    dispatch.threadgroupBytes = declared + table.threadgroupBytes(stage.interface.arguments);
    dispatch.threadsPerThreadgroup[0] = uint32_t(threads.width);
    dispatch.threadsPerThreadgroup[1] = uint32_t(threads.height);
    dispatch.threadsPerThreadgroup[2] = uint32_t(threads.depth);
    return {stage.pipeline, table.write(*_upkeep, stage.interface, &grid, declared, nullptr, draw), dispatch};
}

// The grid is one of THREADGROUPS, of THREADS that may be no whole number of threadgroups, or in the memory of INDIRECT.
- (void)drawMeshThreadgroups:(MTLSize)threadgroups
                     threads:(MTLSize)threads
                    indirect:(AdrenoBuffer *)indirect
                      offset:(NSUInteger)offset
                      object:(MTLSize)objectThreads
                        mesh:(MTLSize)meshThreads __attribute__((objc_direct)) {
    if (!_pipeline || !_pipeline->_mesh.pipeline) return [_owner fail:@"a mesh draw without a mesh pipeline"];
    if (!indirect && !(threadgroups.width && threadgroups.height && threadgroups.depth)) return;
    AdrenoRenderPipeline *fitting = [_pipeline pipelineForObjectThreadgroup:objectThreads meshThreadgroup:meshThreads in:_owner];
    if (!fitting || ![self bind:fitting]) return;
    if (_mesh.coded(fitting->_mesh.interface.arguments) || (fitting->_object.pipeline && _object.coded(fitting->_object.interface.arguments)))
        return [_owner fail:@"a texture of video or an extended range in an object or mesh function"];
    const NSUInteger row = threadgroups.width * threadgroups.height, count = row * threadgroups.depth;
    if (!indirect && (std::max({threadgroups.width, threadgroups.height, threadgroups.depth, row}) > UINT32_MAX || count > UINT32_MAX))
        return [_owner fail:@"a mesh draw of too many threadgroups"];

    if (_programCapture) {
        if (fitting->_object.pipeline) [_programCapture recordPipeline:fitting->_object.pipeline computeType:@"object"];
        [_programCapture recordPipeline:fitting->_mesh.pipeline computeType:@"mesh"];
    }
    const bool launches = fitting->_object.pipeline;
    const shader::MeshShape &shape = fitting->_shape;
    const Slice place = _upkeep->allocate(sizeof(shader::MeshDraw));
    adreno::Dispatch grid = {
        .threadgroups = {uint32_t(threadgroups.width), uint32_t(threadgroups.height), uint32_t(threadgroups.depth)},
        .threadsPerGrid = {uint32_t(threads.width), uint32_t(threads.height), uint32_t(threads.depth)},
    };
    if (indirect) {
        _upkeep->retain(indirect);
        grid = {.indirect = place.address + (launches ? offsetof(shader::MeshDraw, objectDispatch) : offsetof(shader::MeshDraw, meshDispatch))};
    }
    const adreno::Dispatch launched = {.indirect = place.address + offsetof(shader::MeshDraw, meshDispatch)};
    _part->meshes.push_back({
        .object = [self commandsFor:fitting->_object arguments:_object dispatch:grid threads:objectThreads draw:place.address],
        .mesh = [self commandsFor:fitting->_mesh arguments:_mesh dispatch:launches ? launched : grid threads:meshThreads draw:place.address],
        .draw = {
            .indirect = indirect ? indirect->_address + offset : 0,
            .objects = launches ? uint32_t(count) : 0,
            .payloadBytes = _pipeline->_payloadBytes,
            .slotUnits = shape.slotBytes / shader::meshUnit,
            .launches = launches,
            .draw = {.vertexCount = shape.vertices},
        },
        .place = place,
        .threadgroups = uint32_t(count),
        .mostLaunched = _pipeline->_mostMeshThreadgroups ?: mostLaunched,
        .indirect = indirect ? indirect->_memory : nil,
        .waits = std::exchange(_meshesWait, false),
    });

    vkCmdPushConstants(_commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Vertex),
                       sizeof place.address, &place.address);
    static constexpr MTLPrimitiveType lists[] = {MTLPrimitiveTypePoint, MTLPrimitiveTypeLine, MTLPrimitiveTypeTriangle};
    [self willDraw:topologies[lists[shape.corners - 1]]];
    [self eachRegion:^{
        if (indirect || launches) vkCmdDrawIndirect(_commands, place.buffer, place.offset + offsetof(shader::MeshDraw, draw), 1, 0);
        else vkCmdDraw(_commands, shape.vertices, uint32_t(count), 0, 0);
    }];
}

- (void)drawMeshThreadgroups:(MTLSize)threadgroups threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh {
    [self drawMeshThreadgroups:threadgroups threads:{} indirect:nil offset:0 object:object mesh:mesh];
}
// Metal rounds the grid of a mesh function down to whole threadgroups, and leaves that of an object function as it is.
- (void)drawMeshThreads:(MTLSize)threads threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh {
    const bool launches = _pipeline && _pipeline->_object.pipeline;
    const MTLSize size = launches ? object : mesh;
    if (!(size.width && size.height && size.depth)) return [_owner fail:@"a mesh draw with threadgroups of no threads"];
    MTLSize threadgroups = {threads.width / size.width, threads.height / size.height, threads.depth / size.depth};
    const bool whole = threads.width % size.width == 0 && threads.height % size.height == 0 && threads.depth % size.depth == 0;
    if (launches && !whole)
        threadgroups = {(threads.width + size.width - 1) / size.width, (threads.height + size.height - 1) / size.height,
                        (threads.depth + size.depth - 1) / size.depth};
    [self drawMeshThreadgroups:threadgroups threads:launches && !whole ? threads : MTLSize{} indirect:nil offset:0 object:object mesh:mesh];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer
                          indirectBufferOffset:(NSUInteger)offset
                   threadsPerObjectThreadgroup:(MTLSize)object
                     threadsPerMeshThreadgroup:(MTLSize)mesh {
    [self drawMeshThreadgroups:{} threads:{} indirect:(AdrenoBuffer *)buffer offset:offset object:object mesh:mesh];
}

// Commands that the GPU encoded, or chooses from: a draw of each kind for each pipeline that each of them could have, none of which draws
// anything until a step ahead of the pass has written the one there is, see shader::CommandPatch.
- (void)record:(AdrenoIndirectCommands *)commands
         range:(NSRange)range
        within:(AdrenoBuffer *)limits
        offset:(NSUInteger)offset __attribute__((objc_direct)) {
    using shader::CommandSlot, shader::primitives;
    adreno::Device *gpu = _device->_gpu;
    if (commands->_onlyCalls) return [_owner fail:commands->_onlyCalls];
    if (commands->_render.empty() || NSMaxRange(range) > commands->_list.count) return [_owner fail:@"commands outside of an indirect command buffer"];
    if (!adreno::canPatchCommands(gpu)) return [_owner failWithoutMemoryFor:@"a pipeline"];

    std::vector<AdrenoRenderPipeline *> pipelines;
    if (commands->_inheritsPipeline) {
        if (!_pipeline || !_pipeline.takesVertices) return [_owner fail:@"indirect commands without a render pipeline for vertices"];
        pipelines.push_back(_pipeline);
    } else {
        MTLPixelFormat colors[8];
        for (unsigned i = 0; i < 8; i++) colors[i] = _pass->color(i).texture ? _pass->color(i).texture.pixelFormat : MTLPixelFormatInvalid;
        for (id one : [commands pipelinesOfClass:AdrenoRenderPipeline.class]) {
            AdrenoRenderPipeline *pipeline = one;
            if (!pipeline.takesVertices || ![pipeline drawsTo:colors samples:_pass->samples()]) continue;
            _upkeep->retain(pipeline);
            pipelines.push_back(pipeline);
        }
    }
    const uint32_t variants = commands.drawVariants, draws = std::popcount(variants);
    const size_t count = range.length * pipelines.size();
    if (!count || !draws) return;
    if (count * draws > 1 << 16) return [_owner fail:@"too many pipelines for so many commands"];
    const Slice patches = _upkeep->allocate(count * sizeof(shader::CommandPatch));
    const Slice out = _upkeep->allocate(count * draws * shader::drawVariantBytes);
    if (!patches.contents || !out.contents) return;
    memset(out.contents, 0, count * draws * shader::drawVariantBytes);

    const uint64_t within = limits ? limits->_address + offset : 0, window = adreno::indexWindow(gpu);
    size_t n = 0;
    uint32_t boundIndices = 0;
    for (NSUInteger i = 0; i < range.length; i++)
        for (AdrenoRenderPipeline *pipeline : pipelines) {
            if (pipeline != _pipeline) {
                _pipeline = pipeline;
                _pipelineChanged = true;
            }
            shader::CommandPatch patch = [commands patchFor:range.location + i within:within];
            [commands describe:pipeline->_vertex as:0 in:patch];
            [commands describe:pipeline->_fragment as:1 in:patch];
            patch.fetched = commands->_inheritsBuffers ? 0 : pipeline->_vertexBuffers.used & ((1u << commands->_bufferCounts[0]) - 1);
            if (patch.settable[0] || patch.fetched) _vertex.rewrite();
            if (patch.settable[1]) _fragment.rewrite();
            if (![self prepareToDraw:topologies[std::countr_zero(variants) % primitives] inlineVertex:false]) return;
            if (patch.fetched) {
                if (pipeline->_vertexBuffers.dynamicStrides) logRefusal(@"a vertex stride of its own in an indirect command buffer");
                const uint32_t buffers = std::popcount(patch.fetched);
                const Slice fetches = _upkeep->allocate(4 * shader::fetchWords * buffers);
                if (!fetches.contents) return;
                adreno::prepareVertexBuffers(static_cast<uint32_t *>(fetches.contents), patch.fetched);
                adreno::bindEncodedVertexBuffers(_commands, fetches.address, buffers);
                _vertex.rewrite();                     // the next draw has its own
                patch.fetches = fetches.address;
            }
            const size_t place = n * draws * shader::drawVariantBytes;
            patch.pipeline = commands->_inheritsPipeline ? 0 : pipeline.commandNumber;
            patch.records[0] = _records[0];
            patch.records[1] = _records[1];
            patch.out = out.address + place;
            patch.indexBase = window;
            patch.variants = variants;
            static_cast<shader::CommandPatch *>(patches.contents)[n++] = patch;

            VkDeviceSize at = out.offset + place;
            forEachBit(variants, [&](unsigned variant) {
                [self willDraw:topologies[variant % primitives]];
                const uint32_t kind = CommandSlot::Draw + variant / primitives;
                if (kind == CommandSlot::Draw) [self eachRegion:^{ vkCmdDrawIndirect(_commands, out.buffer, at, 1, shader::drawVariantBytes); }];
                else {
                    if (kind != boundIndices)
                        adreno::bindIndexWindow(_commands, window, kind == CommandSlot::DrawIndexed16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
                    boundIndices = kind;
                    [self eachRegion:^{ vkCmdDrawIndexedIndirect(_commands, out.buffer, at, 1, shader::drawVariantBytes); }];
                }
                at += shader::drawVariantBytes;
            });
        }
    _part->commandSteps.push_back({patches.address, uint32_t(count), commands->_store->_memory, limits ? limits->_memory : nil});
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    [self execute:(AdrenoIndirectCommands *)buffer range:range within:nil offset:0];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer
                 indirectBuffer:(id<MTLBuffer>)range
           indirectBufferOffset:(NSUInteger)offset {
    AdrenoIndirectCommands *commands = (AdrenoIndirectCommands *)buffer;
    _upkeep->retain((AdrenoBuffer *)range);
    [self execute:commands range:NSMakeRange(0, commands->_list.count) within:(AdrenoBuffer *)range offset:offset];
}
- (void)execute:(AdrenoIndirectCommands *)commands
          range:(NSRange)range
         within:(AdrenoBuffer *)limits
         offset:(NSUInteger)offset __attribute__((objc_direct)) {
    _upkeep->retain((id)commands);
    const StageArguments vertex = _vertex, fragment = _fragment;
    AdrenoRenderPipeline *pipeline = _pipeline;
    if (limits || commands->_named) [self record:commands range:range within:limits offset:offset];
    else if (![commands executeRange:range inRenderEncoder:self]) [self refuse:@selector(executeCommandsInBuffer:withRange:)];
    _vertex = vertex;
    _fragment = fragment;
    _indexBytes = _fragmentBytes = 0;
    _pipeline = pipeline;
    _pipelineChanged = true;
}

// ---- tile functions

// Records the function in the command buffer itself, between two parts of the pass.
- (void)recordTile:(AdrenoTilePipeline *)pipeline
           threads:(MTLSize)threads
            region:(MTLRegion)region
             layer:(uint32_t)layer
           scratch:(AdrenoBuffer *__strong &)scratch __attribute__((objc_direct)) {
    Hazards &hazards = _owner->_hazards;
    VkCommandBuffer commands = _owner.commands;
    const StageInterface &stage = pipeline->_tile;
    const shader::Arguments &used = stage.arguments;
    const uint32_t width = _pass->tileWidth(), height = _pass->tileHeight();

    shader::Imageblock block = {.layer = layer};
    if (used.imageblock && ![self describeImageblock:block for:stage by:UnitCompute]) return;
    Copies copies;
    _tile.forEachCopy(used, [&](AdrenoTexture *__unsafe_unretained texture, bool written) { copies.add(texture, written); });
    const uint32_t samples = _pass->samples();
    const bool ms = samples > 1 && pipeline->_usedColors;
    // A region selects every tile it intersects. Grid coordinates and counts still refer to the whole pass.
    const uint32_t left = uint32_t(region.origin.x / width), top = uint32_t(region.origin.y / height);
    const uint32_t columns = uint32_t((region.origin.x + region.size.width + width - 1) / width) - left;
    const uint32_t rows = uint32_t((region.origin.y + region.size.height + height - 1) / height) - top;
    block.groupCount[0] = (_pass->width() + width - 1) / width;
    block.groupCount[1] = (_pass->height() + height - 1) / height;
    uint32_t stripColumns = columns, stripRows = rows;
    uint64_t planeBytes = 0;
    if (ms) {
        // Limit the staging allocation even when a wide MRT row alone would exceed the budget.
        const uint64_t tileBytes = uint64_t(width) * height * samples * 16;
        const unsigned planes = std::popcount(pipeline->_usedColors);
        const uint32_t tiles = uint32_t((16u << 20) / (tileBytes * planes));
        if (!tiles || !adreno::canConvert(_device->_gpu))
            return [_owner failWithoutMemoryFor:@"multisample tile conversion"];
        stripColumns = std::min(columns, tiles);
        stripRows = std::min(rows, tiles / stripColumns);
        block.samplePitch = samples * stripColumns * width;
        planeBytes = stripRows * stripColumns * tileBytes;
        // The previous restore already orders a new read of this attachment. Reuse only its storage:
        // still expand every sample and track the scratch overwrite, just as for subsequent strips.
        const uint8_t common = _tileWrites & pipeline->_usedColors;
        if (!scratch && common && !_mappingEnabled && !_part->commandsMatter() && _part->waits.empty() &&
            _tileScratch && _tileScratch->_length >= planeBytes * planes) {
            AdrenoTexture *__unsafe_unretained texture = _pass->color(std::countr_zero(common)).texture;
            if (texture && !texture->_copied) scratch = _tileScratch;
        }
        if (!scratch) {
            scratch = [[AdrenoBuffer alloc] initWithDevice:_device length:planeBytes * planes options:MTLResourceStorageModePrivate];
            if (!scratch) return [_owner failWithoutMemoryFor:@"multisample tile samples"];
            _upkeep->retain(scratch);
        }
        block.sampleBase = scratch->_address;
    }

    struct Color {
        AdrenoTexture *__unsafe_unretained texture;
        VkImageView view;
        VkPipeline restore;
        adreno::Conversion read;
        uint32_t slot;
        uint64_t record;
    } colors[8] = {};
    unsigned planes = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const auto &color = _pass->color(i);
        if (!(pipeline->_usedColors >> i & 1)) continue;
        auto *texture = color.texture;
        if (!texture) return [_owner fail:@"tile function accesses a missing attachment"];
        if (![texture findMemory]) return [_owner failWithoutMemoryFor:@"a memoryless texture"];
        _upkeep->retain(texture);
        if (texture->_copied) copies.add(texture, pipeline->_writtenColors >> i & 1);
        if (!ms) {
            block.colors[i] = [texture tileSlotOfLevel:color.level slice:color.slice + layer];
            if (!block.colors[i]) return [_owner fail:@"an attachment's pixel format in a tile function"];
            continue;
        }
        Color &out = colors[i];
        block.colors[i] = uint32_t(planes++ * planeBytes);
        out.texture = texture;
        out.slot = [texture sampleSlotOfLevel:color.level slice:color.slice + layer aspect:VK_IMAGE_ASPECT_COLOR_BIT];
        if (!out.slot) return [_owner fail:@"no sampled view of a multisample tile attachment"];
        const auto values = format::info(texture->_shape.pixelFormat).values;
        out.read = values == format::Values::Float ? adreno::Conversion::TileFloat :
                   values == format::Values::Unsigned ? adreno::Conversion::TileUInt : adreno::Conversion::TileInt;
        if (pipeline->_writtenColors >> i & 1) {
            out.view = [texture attachmentViewOfLevel:color.level slice:color.slice + layer layers:1];
            out.restore = adreno::tileRestore(_device->_gpu, texture->_format, samples, out.read);
            if (!out.view || !out.restore) return [_owner failWithoutMemoryFor:@"tile sample restore pipeline"];
        }
    }
    copies.refresh(commands, hazards);
    const uint32_t size[] = {uint32_t(threads.width), uint32_t(threads.height), uint32_t(threads.depth)};
    const uint32_t declared = (pipeline->_threadgroupBytes + 15) & ~15u;
    const shader::Grid grid = {.threads = {block.groupCount[0] * size[0], block.groupCount[1] * size[1], size[2]}};
    auto strip = [&](uint32_t column, uint32_t row) {
        const uint32_t span = std::min(columns - column, stripColumns), count = std::min(rows - row, stripRows);
        block.firstTile[0] = left + column;
        block.firstTile[1] = top + row;
        const uint32_t x = block.firstTile[0] * width, y = block.firstTile[1] * height;
        const VkRect2D rect = {{int32_t(x), int32_t(y)},
                               {std::min(span * width, _pass->width() - x), std::min(count * height, _pass->height() - y)}};
        if (ms) {
            hazards.beginScope();
            hazards.access(scratch->_memory, 0, bit(UnitCompute));
            for (const auto &one : colors)
                if (one.texture) hazards.access(one.texture->_memory, bit(UnitCompute), 0);
            ::record(commands, hazards.take());
            for (unsigned i = 0; i < 8; ++i) {
                Color &one = colors[i];
                if (!one.texture) continue;
                const adreno::TileRows in = {block.sampleBase + block.colors[i], {x, y}, block.samplePitch, samples, one.slot};
                one.record = _upkeep->copy(&in, sizeof in).address;
                adreno::convert(_device->_gpu, commands, one.read, one.record, span * width * samples, count * height);
            }
        }

        hazards.beginScope();
        hazards.access(_part->accesses);
        _tile.forEachMemory(used, [&](AdrenoMemory *__unsafe_unretained memory, bool written) {
            hazards.access(memory, bit(UnitCompute), written ? bit(UnitCompute) : 0);
        });
        if (ms) hazards.access(scratch->_memory, bit(UnitCompute), bit(UnitCompute));
        else for (unsigned i = 0; i < 8; ++i)
            if (block.colors[i])
                hazards.access(_pass->color(i).texture->_memory, bit(UnitCompute), pipeline->_writtenColors >> i & 1 ? bit(UnitCompute) : 0);
        ::record(commands, hazards.take());
        const adreno::Dispatch dispatch = {
            .threadsPerThreadgroup = {size[0], size[1], size[2]},
            .threadgroups = {span, count, 1},
            .threadgroupBytes = declared + _tile.threadgroupBytes(used),
        };
        const uint64_t address = _tile.write(*_upkeep, stage, &grid, declared, nullptr, 0, &block);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->_pipeline);
        vkCmdPushConstants(commands, _device->_gpu->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute),
                           sizeof address, &address);
        adreno::dispatch(commands, dispatch);

        if (ms && pipeline->_writtenColors) {
            hazards.beginScope();
            hazards.access(scratch->_memory, bit(UnitFragment), 0);
            for (auto &one : colors)
                if (one.restore) hazards.access(one.texture->_memory, bit(UnitAttachment), bit(UnitAttachment));
            ::record(commands, hazards.take());
            for (const auto &one : colors)
                if (one.restore) adreno::restoreTile(_device->_gpu, commands, one.restore, one.view, rect, one.record);
        }
    };
    for (uint32_t row = 0; row < rows; row += stripRows)
        for (uint32_t column = 0; column < columns; column += stripColumns) strip(column, row);
    copies.writeBack(commands, hazards);
}

- (void)dispatchTileThreads:(MTLSize)threads region:(MTLRegion)region layers:(NSRange)layers __attribute__((objc_direct)) {
    if (!_tilePipeline) return [_owner fail:@"a tile dispatch without a tile pipeline"];
    if (!_ownPass) return [_owner fail:@"a tile dispatch in a parallel encoder"];
    if (_tilePipeline->_samples != _pass->samples()) return [_owner fail:@"tile pipeline and pass sample counts differ"];
    if (!threads.width || !threads.height || threads.depth != 1 ||
        threads.width > _pass->tileWidth() || threads.height > _pass->tileHeight() ||
        (_tilePipeline.threadgroupSizeMatchesTileSize &&
         (threads.width != _pass->tileWidth() || threads.height != _pass->tileHeight())))
        return [_owner fail:@"invalid tile threadgroup dimensions"];
    if (layers.location >= _pass->layers() || layers.length > _pass->layers() - layers.location ||
        region.origin.z || region.size.depth != 1 || region.origin.x > _pass->width() || region.origin.y > _pass->height() ||
        region.size.width > _pass->width() - region.origin.x || region.size.height > _pass->height() - region.origin.y)
        return [_owner fail:@"a tile dispatch outside the render pass"];
    if (!region.size.width || !region.size.height) return;
    if (_mappingEnabled && ![self mapOutputsFor:nil]) return;
    AdrenoTilePipeline *fitting = [_tilePipeline pipelineForCodedTextures:_tile.coded(_tilePipeline->_tile.arguments) in:_owner];
    fitting = [fitting pipelineForThreadgroup:threads in:_owner];
    if (!fitting) return;

    _part->usedColors |= fitting->_usedColors;         // or the pass would leave them out
    [_programCapture recordPipeline:fitting->_pipeline computeType:@"tile"];
    [self splitPass:^{
        AdrenoBuffer *scratch = nil;
        for (NSUInteger i = layers.location; i < NSMaxRange(layers) && !self->_owner->_failure; ++i)
            [self recordTile:fitting threads:threads region:region layer:uint32_t(i) scratch:scratch];
        self->_tileScratch = self->_owner->_failure ? nil : scratch;
        self->_tileWrites = self->_tileScratch ? fitting->_writtenColors : 0;
    }];
}

// Metal 4 can order object and mesh work after fragments in the same pass. This GPU launches those functions ahead of rendering,
// so the draws that produce their inputs have to finish in a separate part, just as they do before a tile function.
- (void)splitForBarrier {
    if (!_part->draws) return;
    [self splitPass:nil];
}

- (void)splitPass:(void(NS_NOESCAPE ^)(void))between __attribute__((objc_direct)) {
    // Vulkan queries must end in the same secondary command buffer that began
    // them. Resume the Metal query at the same offset in the next part.
    const auto mode = _queryMode;
    const VkDeviceSize offset = mode != MTLVisibilityResultModeDisabled ? _part->queries.back().offset : 0;
    [self endQuery];
    if (vkEndCommandBuffer(_commands) != VK_SUCCESS) [_owner failWithoutMemoryFor:@"commands"];
    auto updates = std::exchange(_part->updates, {});  // which are for after the whole pass
    if (!_owner->_failure) _pass->split(_owner, _part);
    if (between && !_owner->_failure) between();

    auto next = std::make_unique<PassPart>();
    next->accesses = _part->accesses;                  // what is resident is so until the encoder ends
    next->copies = _part->copies;
    next->updates = std::move(updates);
    _ownPart = std::move(next);
    _part = _ownPart.get();
    _commands = _part->commands = _pass->beginPart(_device->_gpu);
    _upkeep->retain(_commands);
    // A new secondary command buffer has no inherited argument registers.
    _indexBytes = _fragmentBytes = 0;
    _records[0] = _records[1] = 0;
    _bound = VK_NULL_HANDLE;
    _fitted = nil;
    _pipelineChanged = true;
    _vertex.rewrite();
    _fragment.rewrite();
    [self restoreState];
    if (!_owner->_failure && mode != MTLVisibilityResultModeDisabled) [self beginQuery:mode offset:offset continuation:YES];
}
- (void)dispatchThreadsPerTile:(MTLSize)threads {
    [self dispatchTileThreads:threads region:MTLRegionMake2D(0, 0, _pass->width(), _pass->height()) layers:NSMakeRange(0, _pass->layers())];
}
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region {
    [self dispatchTileThreads:threads region:region layers:NSMakeRange(0, _pass->layers())];
}
- (void)dispatchThreadsPerTile:(MTLSize)threads inRegion:(MTLRegion)region withRenderTargetArrayIndex:(uint32_t)index {
    [self dispatchTileThreads:threads region:region layers:NSMakeRange(index, 1)];
}

// ---- what draws reach without being given it

- (void)useMemory:(AdrenoMemory *)memory usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    Access &access = _part->accesses[memory];
    access.reads |= unitsOf(stages);
    if (usage & MTLResourceUsageWrite) access.writes |= unitsOf(stages);
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    if ([(id)resource isKindOfClass:AdrenoIndirectCommands.class]) {
        _upkeep->retain((id)resource);
        resource = ((AdrenoIndirectCommands *)resource)->_store;
    }
    if (![(id)resource isKindOfClass:AdrenoResource.class]) return _upkeep->retain((id)resource);
    AdrenoResource *used = (AdrenoResource *)resource;
    _upkeep->retain(used);
    if ([(id)used isKindOfClass:AdrenoTexture.class] && ((AdrenoTexture *)used)->_copied)
        _part->copies.add((AdrenoTexture *)used, usage & MTLResourceUsageWrite);
    [self useMemory:used->_memory usage:usage stages:stages];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
              stages:(MTLRenderStages)stages {
    for (NSUInteger i = 0; i < count; i++) [self useResource:resources[i] usage:usage stages:stages];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { [self useResource:resource usage:usage stages:drawStages]; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    [self useResources:resources count:count usage:usage stages:drawStages];
}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {
    AdrenoHeap *used = (AdrenoHeap *)heap;
    _upkeep->retain(used, used->_retainer);
    [self useMemory:used->_memory usage:MTLResourceUsageRead stages:stages];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count stages:(MTLRenderStages)stages {
    for (NSUInteger i = 0; i < count; i++) [self useHeap:heaps[i] stages:stages];
}
- (void)useHeap:(id<MTLHeap>)heap { [self useHeap:heap stages:drawStages]; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count { [self useHeaps:heaps count:count stages:drawStages]; }
- (void)useResidencySet:(id<MTLResidencySet>)set { [_owner useResidencySet:set]; }
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])sets count:(NSUInteger)count {
    [_owner useResidencySets:sets count:count];
}

// ---- order

- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {
    // Attachments are loaded before anything runs, so a wait of either stage is one of theirs too.
    _part->waits.push_back({(AdrenoFence *)fence, Units(bit(UnitCommand) | unitsOf(stages) | bit(UnitAttachment))});
}
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {
    _part->updates.push_back({(AdrenoFence *)fence, Units(unitsOf(stages) | bit(UnitAttachment))});
}
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before { _part->waits.push_back({nil, everyUnit}); }

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    // Object and mesh functions run ahead of the pass, so what is drawn always sees what they wrote. A barrier among themselves makes the
    // next mesh draw wait. They cannot wait for what the pass draws.
    constexpr MTLRenderStages ahead = MTLRenderStageObject | MTLRenderStageMesh;
    if (before & ahead) {
        if (after & ahead) _meshesWait = true;
        if (after & ~ahead) logRefusal(@"a barrier that makes object or mesh functions wait for what their own render pass draws");
    }
    after &= ~ahead;
    before &= ~ahead;
    if (!before || (!after && !(scope & barrierScopeRenderTargets))) return;
    Barrier barrier;
    barrier.add(unitsOf(after), unitsOf(before));
    // The client reads its attachments as textures now, at any place: naming the vertex functions as readers takes the pass out of tile
    // memory, where only an attachment's own pixel could be read.
    if (scope & barrierScopeRenderTargets) barrier.add(bit(UnitAttachment), unitsOf(before) | bit(UnitVertex));
    record(_commands, barrier, VK_DEPENDENCY_BY_REGION_BIT);
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources
                             count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after
                      beforeStages:(MTLRenderStages)before {
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures afterStages:after beforeStages:before];
}
- (void)textureBarrier {
    [self memoryBarrierWithScope:barrierScopeRenderTargets afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
}
// There is nothing to split: a pass of any size goes to the GPU whole.
- (void)insertSplit {}
- (void)addSplitHandler:(void (^)(void))handler {}

// ---- counting visible samples

- (void)endQuery {
    if (_queryMode != MTLVisibilityResultModeDisabled) vkCmdEndQuery(_commands, _queries, _queriesUsed - 1);
    _queryMode = MTLVisibilityResultModeDisabled;
}

- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    [self endQuery];
    if (mode == MTLVisibilityResultModeDisabled) return;
    if (!_pass->hasVisibilityBuffer()) return [_owner fail:@"setVisibilityResultMode: without a visibility result buffer"];
    if (_mappingEnabled && _pipeline && ![self mapOutputsFor:_pipeline]) return;
    [self beginQuery:mode offset:offset continuation:NO];
}

- (void)beginQuery:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset continuation:(BOOL)continuation __attribute__((objc_direct)) {
    if (!_queries || _queriesUsed == queriesPerPool) {
        const VkQueryPoolCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_OCCLUSION,
            .queryCount = queriesPerPool,
        };
        if (vkCreateQueryPool(_device->_gpu->handle, &info, nullptr, &_queries) != VK_SUCCESS) return [_owner failWithoutMemoryFor:@"queries"];
        _upkeep->retain(_queries);
        _queriesUsed = 0;
    }
    _part->queries.push_back({_queries, _queriesUsed, offset, bool(continuation)});
    vkCmdBeginQuery(_commands, _queries, _queriesUsed++, mode == MTLVisibilityResultModeCounting ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    _queryMode = mode;
}

#include "RenderRefused.inc"

@end
