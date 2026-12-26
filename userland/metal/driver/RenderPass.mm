// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "RenderPass.h"
#import "Buffer.h"
#import "Events.h"
#include "../backend/sample_rows.h"

#include <algorithm>
#include <bit>
#include <unordered_set>

namespace {

bool resolves(MTLStoreAction action) {
    return action == MTLStoreActionMultisampleResolve || action == MTLStoreActionStoreAndMultisampleResolve;
}
bool stores(MTLStoreAction action) {
    return action == MTLStoreActionStore || action == MTLStoreActionStoreAndMultisampleResolve || action == MTLStoreActionCustomSampleDepthStore;
}

VkClearValue clearColor(MTLClearColor color, MTLPixelFormat pixelFormat) {
    const double channels[4] = {color.red, color.green, color.blue, color.alpha};
    VkClearValue clear = {};
    for (int i = 0; i < 4; i++) {
        switch (format::info(pixelFormat).values) {
        case format::Values::Float: clear.color.float32[i] = float(channels[i]); break;
        case format::Values::Unsigned: clear.color.uint32[i] = uint32_t(std::clamp(channels[i], 0.0, double(UINT32_MAX))); break;
        case format::Values::Signed:
            clear.color.int32[i] = int32_t(std::clamp(channels[i], double(INT32_MIN), double(INT32_MAX)));
            break;
        }
    }
    if (pixelFormat == MTLPixelFormatBGR10_XR)          // the code of the colour, see shader::ColorCode
        for (int i = 0; i < 3; i++) clear.color.float32[i] = clear.color.float32[i] * 510 / 1023 + 384.0f / 1023;
    return clear;
}

Attachment attachment(MTLRenderPassAttachmentDescriptor *descriptor) {
    auto *texture = (AdrenoTexture *)descriptor.texture, *resolve = (AdrenoTexture *)descriptor.resolveTexture;
    const bool volume = texture && texture->_shape.type == MTLTextureType3D;
    const bool resolveVolume = resolve && resolve->_shape.type == MTLTextureType3D;
    return {
        .texture = texture,
        .resolveTexture = resolve,
        .level = descriptor.level,
        .slice = volume ? descriptor.depthPlane : descriptor.slice,
        .resolveLevel = descriptor.resolveLevel,
        .resolveSlice = resolveVolume ? descriptor.resolveDepthPlane : descriptor.resolveSlice,
        .load = descriptor.loadAction,
        .store = descriptor.storeAction,
        .resolveTurned = bool(descriptor.yInvert),
    };
}

bool isSampleFilter(VkResolveModeFlagBits mode) { return mode == VK_RESOLVE_MODE_MIN_BIT || mode == VK_RESOLVE_MODE_MAX_BIT; }

VkFormat formatOf(const Attachment &attachment) { return attachment.texture ? attachment.texture->_format : VK_FORMAT_UNDEFINED; }

VkRenderingAttachmentInfo renderingInfo(const Attachment &attachment, uint32_t layers) {
    VkRenderingAttachmentInfo info = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .loadOp = attachment.load == MTLLoadActionLoad    ? VK_ATTACHMENT_LOAD_OP_LOAD
                  : attachment.load == MTLLoadActionClear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                                          : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .storeOp = stores(attachment.store) || attachment.kept ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .clearValue = attachment.clear,
    };
    if (!attachment.texture) return info;
    info.imageView = [attachment.texture attachmentViewOfLevel:attachment.level slice:attachment.slice layers:layers];
    if (resolves(attachment.store) && attachment.resolveTexture && !isSampleFilter(attachment.resolveMode)) {
        info.resolveMode = attachment.resolveMode;
        info.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.resolveImageView = attachment.between ? [attachment.between attachmentViewOfLevel:0 slice:0 layers:layers]
                                                   : [attachment.resolveTexture attachmentViewOfLevel:attachment.resolveLevel
                                                                                                slice:attachment.resolveSlice
                                                                                               layers:layers];
    }
    return info;
}

}  // namespace

VkRect2D join(const VkRect2D &a, const VkRect2D &b) {
    if (!a.extent.width || !a.extent.height) return b;
    if (!b.extent.width || !b.extent.height) return a;
    const int32_t left = std::min(a.offset.x, b.offset.x), top = std::min(a.offset.y, b.offset.y);
    const int32_t right = std::max(a.offset.x + int32_t(a.extent.width), b.offset.x + int32_t(b.extent.width));
    const int32_t bottom = std::max(a.offset.y + int32_t(a.extent.height), b.offset.y + int32_t(b.extent.height));
    return {{left, top}, {uint32_t(right - left), uint32_t(bottom - top)}};
}

bool RenderPass::make(MTLRenderPassDescriptor *descriptor, NSString **problem) {
    if ((*problem = describe(descriptor))) {
        *this = {};                                    // something small that an encoder can still record for
        _width = _height = 1;
    } else _times.read(descriptor);
    return !*problem;
}

NSString *RenderPass::describe(MTLRenderPassDescriptor *descriptor) {
    if ([descriptor.rasterizationRateMap isKindOfClass:AdrenoRateMap.class])
        rates = (AdrenoRateMap *)descriptor.rasterizationRateMap;
    for (uint32_t i = 0; i < 8; i++) {
        MTLRenderPassColorAttachmentDescriptor *color = descriptor.colorAttachments[i];
        if (!color.texture) continue;
        const AdrenoTexture *texture = (AdrenoTexture *)color.texture;
        const MTLPixelFormat pixelFormat = texture->_shape.pixelFormat;
        if (!(texture->_features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) || texture->_aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
            texture->_format != format::info(pixelFormat).format)
            return [NSString stringWithFormat:@"pixel format %lu as a colour attachment", pixelFormat];
        _color[i] = attachment(color);
        _color[i].clear = clearColor(color.clearColor, pixelFormat);
        const bool averages = format::info(pixelFormat).values == format::Values::Float;
        _color[i].resolveMode = averages ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        _colors = i + 1;
    }
    if (MTLRenderPassDepthAttachmentDescriptor *depth = descriptor.depthAttachment; depth.texture) {
        _depth = attachment(depth);
        _depth.clear.depthStencil.depth = float(depth.clearDepth);
        const MTLMultisampleDepthResolveFilter filter = depth.depthResolveFilter;
        _depth.resolveMode = filter == MTLMultisampleDepthResolveFilterMin   ? VK_RESOLVE_MODE_MIN_BIT
                             : filter == MTLMultisampleDepthResolveFilterMax ? VK_RESOLVE_MODE_MAX_BIT
                                                                             : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    }
    if (MTLRenderPassStencilAttachmentDescriptor *stencil = descriptor.stencilAttachment; stencil.texture) {
        _stencil = attachment(stencil);
        _stencil.clear.depthStencil.stencil = stencil.clearStencil;
        const bool follows = stencil.stencilResolveFilter == MTLMultisampleStencilResolveFilterDepthResolvedSample && _depth.texture;
        _stencil.resolveMode = follows ? _depth.resolveMode : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    }

    for (uint32_t i = 0; i < _colors; i++) _turned |= _color[i].texture && _color[i].resolveTurned;
    for (uint32_t i = 0; i < _colors; i++)
        if (_color[i].texture && _color[i].resolveTurned != _turned) return @"colour attachments of which some are upside down";

    if (descriptor.renderTargetArrayLength > 2048 || descriptor.renderTargetWidth > 16384 || descriptor.renderTargetHeight > 16384 ||
        descriptor.tileWidth > shader::mostThreads || descriptor.tileHeight > shader::mostThreads ||
        descriptor.imageblockSampleLength > UINT32_MAX) return @"render pass dimensions outside device limits";
    _layers = uint32_t(std::max<NSUInteger>(descriptor.renderTargetArrayLength, 1));
    auto hasLayers = [&](const TextureShape &shape, NSUInteger level, NSUInteger start) {
        if (level >= shape.levels) return false;
        const NSUInteger count = shape.type == MTLTextureType3D ? shape.sizeOfLevel(level).depth : shape.slices();
        return start <= count && _layers <= count - start;
    };
    NSUInteger width = NSUIntegerMax, height = NSUIntegerMax, samples = 0;
    bool valid = true;
    forEachAttachment([&](const Attachment &one) {
        if (!one.texture) return;
        const TextureShape &shape = one.texture->_shape;
        if (!hasLayers(shape, one.level, one.slice) || (samples && samples != shape.samples) ||
            (resolves(one.store) && one.resolveTexture && !hasLayers(one.resolveTexture->_shape, one.resolveLevel, one.resolveSlice))) {
            valid = false;
            return;
        }
        const MTLSize size = shape.sizeOfLevel(one.level);
        width = std::min(width, size.width);
        height = std::min(height, size.height);
        samples = shape.samples;
    });
    if (!valid) return @"incompatible attachment levels, layers or sample counts";
    // The GPU hangs in the first draw with them.
    if (_depth.texture && _stencil.texture && _depth.texture->_format == VK_FORMAT_D16_UNORM) return @"Depth16Unorm with a stencil attachment";
    _accumulateVisibility = descriptor.visibilityResultType == MTLVisibilityResultTypeAccumulate;

    const bool attached = width != NSUIntegerMax;
    if (!attached && (!descriptor.renderTargetWidth || !descriptor.renderTargetHeight)) return @"neither attachments nor a size";
    _width = uint32_t(descriptor.renderTargetWidth ? std::min(width, descriptor.renderTargetWidth) : width);
    _height = uint32_t(descriptor.renderTargetHeight ? std::min(height, descriptor.renderTargetHeight) : height);
    if (_turned && _height != height) return @"upside down colour attachments that are higher than the pass";
    _samples = VkSampleCountFlagBits(std::max<NSUInteger>(attached ? samples : descriptor.defaultRasterSampleCount, 1));
    _visibility = (AdrenoBuffer *)descriptor.visibilityResultBuffer;
    if (!std::has_single_bit(uint32_t(_samples)) || uint32_t(_samples) > std::size(_positions)) return @"unsupported sample count";
    if (MTLSamplePosition positions[8]; const NSUInteger own = [descriptor getSamplePositions:nullptr count:0]) {
        if (own != _samples || own > std::size(positions)) return @"other sample positions than samples";
        [descriptor getSamplePositions:positions count:own];
        for (NSUInteger i = 0; i < own; i++) _positions[i] = {positions[i].x, _turned ? 1 - positions[i].y : positions[i].y};
        _ownPositions = true;
    }
    if (descriptor.tileWidth) _tile[0] = uint32_t(descriptor.tileWidth);
    if (descriptor.tileHeight) _tile[1] = uint32_t(descriptor.tileHeight);
    _blockBytes = uint32_t(descriptor.imageblockSampleLength);
    _openGL = descriptor.openGLModeEnabled;
    return nil;
}

VkCommandBuffer RenderPass::beginPart(adreno::Device *gpu) const {
    VkFormat formats[8];
    for (uint32_t i = 0; i < _colors; i++) formats[i] = formatOf(_color[i]);
    const VkCommandBufferInheritanceRenderingInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
        .colorAttachmentCount = _colors,
        .pColorAttachmentFormats = formats,
        .depthAttachmentFormat = formatOf(_depth),
        .stencilAttachmentFormat = formatOf(_stencil),
        .rasterizationSamples = _samples,
    };
    const VkCommandBufferInheritanceInfo inheritance = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, .pNext = &rendering};
    VkCommandBuffer commands = adreno::begin(gpu, VK_COMMAND_BUFFER_LEVEL_SECONDARY, &inheritance);
    vkCmdSetSampleLocationsEnableEXT(commands, _ownPositions);
    const VkSampleLocationsInfoEXT positions = {
        .sType = VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT,
        .sampleLocationsPerPixel = _samples,
        .sampleLocationGridSize = {1, 1},
        .sampleLocationsCount = uint32_t(_samples),
        .pSampleLocations = _positions,
    };
    if (_ownPositions) vkCmdSetSampleLocationsEXT(commands, &positions);
    return commands;
}

void RenderPass::setStoreAction(MTLStoreAction action, unsigned color) { _color[color].store = action; }

static void setResolve(Attachment &one, AdrenoTexture *texture, NSUInteger slice, NSUInteger plane, NSUInteger level, bool turned) {
    one.resolveTexture = texture;
    one.resolveTurned = turned;
    one.resolveLevel = level;
    one.resolveSlice = texture && texture->_shape.type == MTLTextureType3D ? plane : slice;
}
void RenderPass::setColorResolve(AdrenoTexture *texture, NSUInteger slice, NSUInteger plane, NSUInteger level, bool turned, unsigned color) {
    setResolve(_color[color], texture, slice, plane, level, turned);
}
void RenderPass::setDepthResolve(AdrenoTexture *texture, NSUInteger slice, NSUInteger plane, NSUInteger level, bool turned) {
    setResolve(_depth, texture, slice, plane, level, turned);
}
void RenderPass::setStencilResolve(AdrenoTexture *texture, NSUInteger slice, NSUInteger plane, NSUInteger level, bool turned) {
    setResolve(_stencil, texture, slice, plane, level, turned);
}

// The GPU resolves to the same format, row by row.
bool RenderPass::needsCopy(const Attachment &one) const {
    return one.texture && one.resolveTexture && resolves(one.store) &&
           (one.resolveTurned != _turned || one.resolveTexture->_format != one.texture->_format);
}

bool RenderPass::findBetween(AdrenoDevice *device) {
    bool found = true;
    forEachAttachment([&](Attachment &one) {
        one.between = nil;
        if (!needsCopy(one)) return;
        const MTLSize size = one.texture->_shape.sizeOfLevel(one.level);
        @synchronized(one.texture) {
            AdrenoTexture *between = one.texture->_resolved;
            if (!between || between->_shape.width != size.width || between->_shape.height != size.height || between->_shape.layers < _layers) {
                MTLTextureDescriptor *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:one.texture->_shape.pixelFormat
                                                                                                      width:size.width
                                                                                                     height:size.height
                                                                                                  mipmapped:NO];
                if (_layers > 1) descriptor.textureType = MTLTextureType2DArray;
                descriptor.arrayLength = _layers;
                descriptor.storageMode = MTLStorageModePrivate;
                descriptor.usage = MTLTextureUsageRenderTarget;
                one.texture->_resolved = between = [[AdrenoTexture alloc] initWithDevice:device descriptor:descriptor];
            }
            one.between = between;
        }
        found &= one.between != nil;
    });
    return found;
}

void RenderPass::copyResolved(AdrenoCommandBuffer *commandBuffer) {
    Hazards &hazards = commandBuffer->_hazards;
    bool any = false;
    forEachAttachment([&](const Attachment &one) {
        if (!one.between) return;
        if (!std::exchange(any, true)) hazards.beginScope();
        hazards.access(one.between->_memory, bit(UnitTransfer), 0);
        hazards.access(one.resolveTexture->_memory, 0, bit(UnitTransfer));
    });
    if (!any) return;
    ::record(commandBuffer.commands, hazards.take());
    forEachAttachment([&](const Attachment &one) {
        if (!one.between) return;
        const bool turns = one.resolveTurned != _turned;
        const auto rows = int32_t(one.resolveTexture->_shape.sizeOfLevel(one.resolveLevel).height), width = int32_t(_width), height = int32_t(_height);
        const VkImageAspectFlags aspect = &one == &_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : &one == &_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageBlit region = {
            [one.between layersOfLevel:0 slice:0 count:_layers],
            {{0, 0, 0}, {width, height, 1}},
            [one.resolveTexture layersOfLevel:one.resolveLevel slice:one.resolveSlice count:_layers],
            {{0, turns ? rows : 0, 0}, {width, turns ? rows - height : height, 1}},
        };
        region.srcSubresource.aspectMask = region.dstSubresource.aspectMask = aspect;
        vkCmdBlitImage(commandBuffer.commands, one.between->_image, VK_IMAGE_LAYOUT_GENERAL, one.resolveTexture->_image, VK_IMAGE_LAYOUT_GENERAL, 1,
                       &region, VK_FILTER_NEAREST);
    });
}

bool RenderPass::onlyLoads() {
    bool only = true;
    forEachAttachment([&](const Attachment &one) {
        if (one.texture && ((one.load == MTLLoadActionClear && stores(one.store)) || resolves(one.store))) only = false;
    });
    return only;
}

bool RenderPass::isFiltered(const Attachment &one) const {
    return one.texture && one.resolveTexture && resolves(one.store) && isSampleFilter(one.resolveMode);
}

// The rows of a layer: the depths, then the stencils, each row in whole blocks of 64 bytes for the copy.
static uint32_t rowBytes(uint32_t width, uint32_t bytes) { return (width * bytes + 63) / 64 * 64; }

bool RenderPass::findRows(AdrenoCommandBuffer *commandBuffer) {
    const bool depth = isFiltered(_depth), stencil = isFiltered(_stencil);
    _depth.kept = depth || stencil;
    _stencil.kept = stencil;
    if (!_depth.kept) return true;
    AdrenoDevice *device = commandBuffer->_device;
    const NSUInteger bytes = NSUInteger(rowBytes(_width, 4) + rowBytes(_width, 1)) * _height * _layers;
    @synchronized(_depth.texture) {
        if (_depth.texture->_resolvedRows.length < bytes)
            _depth.texture->_resolvedRows = [[AdrenoBuffer alloc] initWithDevice:device length:bytes options:MTLResourceStorageModePrivate];
        _rows = _depth.texture->_resolvedRows;
    }
    return _rows && adreno::canConvert(device->_gpu);
}

void RenderPass::resolveFiltered(AdrenoCommandBuffer *commandBuffer) {
    if (!_depth.kept) return;
    const bool depth = isFiltered(_depth), stencil = isFiltered(_stencil);
    adreno::Device *gpu = commandBuffer->_device->_gpu;
    VkCommandBuffer commands = commandBuffer.commands;
    Hazards &hazards = commandBuffer->_hazards;
    commandBuffer->_upkeep.retain(_rows);
    commandBuffer->_upkeep.retain(_depth.texture);     // their slots, even if they are memoryless
    if (stencil) commandBuffer->_upkeep.retain(_stencil.texture);
    hazards.beginScope();
    hazards.access(_depth.texture->_memory, bit(UnitCompute), 0);
    if (stencil) hazards.access(_stencil.texture->_memory, bit(UnitCompute), 0);
    hazards.access(_rows->_memory, 0, bit(UnitCompute));
    ::record(commands, hazards.take());

    const uint32_t depthBytes = _depth.texture->_format == VK_FORMAT_D16_UNORM ? 2 : 4;
    const uint32_t depthRow = rowBytes(_width, depthBytes), stencilRow = rowBytes(_width, 1);
    const NSUInteger stencils = NSUInteger(depthRow) * _height, layer = stencils + NSUInteger(stencilRow) * _height;
    for (uint32_t i = 0; i < _layers; i++) {
        const adreno::SampleRows rows = {
            .depths = depth ? _rows->_address + i * layer : 0,
            .stencils = stencil ? _rows->_address + i * layer + stencils : 0,
            .depthBytesPerRow = depthRow,
            .stencilBytesPerRow = stencilRow,
            .depthBytes = depthBytes,
            .depth = [_depth.texture sampleSlotOfLevel:_depth.level slice:_depth.slice + i aspect:VK_IMAGE_ASPECT_DEPTH_BIT],
            .stencil = stencil ? [_stencil.texture sampleSlotOfLevel:_stencil.level slice:_stencil.slice + i aspect:VK_IMAGE_ASPECT_STENCIL_BIT] : 0,
            .samples = uint32_t(_samples),
            .greatest = (depth ? _depth : _stencil).resolveMode == VK_RESOLVE_MODE_MAX_BIT,
        };
        if (!rows.depth || (stencil && !rows.stencil)) return [commandBuffer failWithoutMemoryFor:@"the samples of a texture"];
        adreno::convert(gpu, commands, adreno::Conversion::Samples, commandBuffer->_upkeep.copy(&rows, sizeof rows).address, _width, _height);
    }

    hazards.beginScope();
    hazards.access(_rows->_memory, bit(UnitTransfer), 0);
    const auto target = [](const Attachment &one) { return one.between ?: one.resolveTexture; };
    if (depth) hazards.access(target(_depth)->_memory, 0, bit(UnitTransfer));
    if (stencil) hazards.access(target(_stencil)->_memory, 0, bit(UnitTransfer));
    ::record(commands, hazards.take());
    const auto copy = [&](const Attachment &one, VkImageAspectFlags aspect, NSUInteger offset, uint32_t texelsPerRow) {
        for (uint32_t i = 0; i < _layers; i++) {
            VkBufferImageCopy region = {
                .bufferOffset = offset + i * layer,
                .bufferRowLength = texelsPerRow,
                .imageSubresource = [target(one) layersOfLevel:one.between ? 0 : one.resolveLevel slice:(one.between ? 0 : one.resolveSlice) + i count:1],
                .imageExtent = {_width, _height, 1},
            };
            region.imageSubresource.aspectMask = aspect;
            vkCmdCopyBufferToImage(commands, _rows->_buffer, target(one)->_image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        }
    };
    if (depth) copy(_depth, VK_IMAGE_ASPECT_DEPTH_BIT, 0, depthRow / depthBytes);
    if (stencil) copy(_stencil, VK_IMAGE_ASPECT_STENCIL_BIT, stencils, stencilRow);
}

// Drops the colour attachments that no draw touches and the pass leaves as they were, or as nobody may read them: it would still find
// tile memory or memory for them. Core Animation gives each of its passes a memoryless one that few use.
void RenderPass::leaveOutUnused(uint8_t usedColors) {
    for (uint32_t i = 0; i < _colors; i++) {
        Attachment &one = _color[i];
        if (!one.texture) continue;
        const bool cleared = one.load == MTLLoadActionClear;
        if (!(usedColors >> i & 1) && !resolves(one.store) && !(cleared && stores(one.store))) one = {};
        else if (one.texture.storageMode == MTLStorageModeMemoryless && !cleared && !(_kept >> i & 1)) {
            one.load = MTLLoadActionClear;             // to zero, as Metal's memoryless textures begin
            one.clear = clearColor({}, one.texture->_shape.pixelFormat);
        }
    }
}

void RenderPass::split(AdrenoCommandBuffer *commandBuffer, PassPart *part) {
    _split = true;
    Attachment colors[8];
    std::ranges::copy(_color, colors);
    const Attachment depth = _depth, stencil = _stencil;
    const uint8_t usedColors = part->usedColors;
    const bool draws = part->draws;
    forEachAttachment([](Attachment &one) { one.store = MTLStoreActionStore; });
    PassPart *parts[] = {part};
    record(commandBuffer, parts);
    std::ranges::copy(colors, _color);
    _depth = depth;
    _stencil = stencil;

    auto keep = [](Attachment &one, bool used) {
        if (!one.texture || !(used || one.load == MTLLoadActionClear)) return false;
        one.load = MTLLoadActionLoad;
        return true;
    };
    for (uint32_t i = 0; i < _colors; i++)
        if (keep(_color[i], usedColors >> i & 1)) _kept |= 1u << i;
    keep(_depth, draws);
    keep(_stencil, draws);
}

AdrenoBuffer *RenderPass::imageblock(AdrenoDevice *device, uint32_t bytes) {
    if (!_imageblock) {
        _blockBytes = std::max(_blockBytes, bytes);
        const NSUInteger rows = (_height + _tile[1] - 1) / _tile[1] * _tile[1];
        const NSUInteger cells = NSUInteger(imageblockPitch()) * rows * samples();
        if (!cells || _blockBytes > device.maxBufferLength / _layers / cells) return nil;
        // maxBufferLength is at most 4 GiB. A stride between two layers therefore fits in 32 bits.
        const NSUInteger stride = cells * _blockBytes;
        _layerStride = _layers > 1 ? uint32_t(stride) : 0;
        _imageblock = (AdrenoBuffer *)[device newBufferWithLength:std::max<NSUInteger>(stride * _layers, 16)
                                                          options:MTLResourceStorageModePrivate];
    }
    return bytes <= _blockBytes ? _imageblock : nil;
}

// The GPU moves blocks between memory and its tile memory fast, and anything else by drawing it.
VkRect2D RenderPass::inWholeBlocks(VkRect2D area, const adreno::Device *gpu) const {
    const VkRenderingAreaInfo info = {.sType = VK_STRUCTURE_TYPE_RENDERING_AREA_INFO};
    VkExtent2D block;
    vkGetRenderingAreaGranularity(gpu->handle, &info, &block);
    const uint32_t x = uint32_t(area.offset.x) / block.width * block.width, y = uint32_t(area.offset.y) / block.height * block.height;
    const uint32_t right = uint32_t(area.offset.x) + area.extent.width, bottom = uint32_t(area.offset.y) + area.extent.height;
    return {{int32_t(x), int32_t(y)},
            {std::min(_width, (right + block.width - 1) / block.width * block.width) - x,
             std::min(_height, (bottom + block.height - 1) / block.height * block.height) - y}};
}

// What the pass's draws from indirect command buffers need, all of it ahead of the pass.
static void recordCommandSteps(AdrenoCommandBuffer *commandBuffer, std::span<PassPart *const> parts) {
    if (std::ranges::all_of(parts, [](const PassPart *part) { return part->commandSteps.empty(); })) return;
    Hazards &hazards = commandBuffer->_hazards;
    VkCommandBuffer commands = commandBuffer.commands;
    hazards.beginScope();
    for (const PassPart *part : parts)
        for (const PassPart::FenceUse &wait : part->waits) {
            constexpr Units step = bit(UnitCompute);
            if (wait.fence) [commandBuffer waitForFence:wait.fence before:step];
            else hazards.wait(everyUnit, step);
        }
    for (const PassPart *part : parts)
        for (const PassPart::CommandStep &one : part->commandSteps) {
            hazards.access(one.commands, bit(UnitCompute), 0);
            if (one.range) hazards.access(one.range, bit(UnitCompute), 0);
        }
    ::record(commands, hazards.take());
    for (const PassPart *part : parts)
        for (const PassPart::CommandStep &one : part->commandSteps)
            adreno::patchCommands(commandBuffer->_device->_gpu, commands, one.patches, one.count);
    hazards.wait(bit(UnitCompute), bit(UnitCommand) | bit(UnitVertex) | bit(UnitFragment));
}

void RenderPass::record(AdrenoCommandBuffer *commandBuffer, std::span<PassPart *const> parts) {
    Hazards &hazards = commandBuffer->_hazards;
    VkCommandBuffer commands = commandBuffer.commands;

    bool matters = false;
    VkRect2D drawn = {};
    uint8_t usedColors = 0;
    if (std::exchange(_begun, true)) hazards.beginScope();
    else {
        hazards.beginEncoder();
        _times.begin(commandBuffer);
    }
    for (PassPart *part : parts) {
        matters |= part->commandsMatter();
        drawn = join(drawn, part->drawn);
        usedColors |= part->usedColors;
        part->copies.refresh(commands, hazards);
    }
    leaveOutUnused(usedColors);
    Copies targets;
    forEachAttachment([&](const Attachment &one) {
        if (one.texture && one.texture->_copied) targets.add(one.texture, stores(one.store));
        if (one.resolveTexture && one.resolveTexture->_copied) targets.add(one.resolveTexture, resolves(one.store));
    });
    targets.refresh(commands, hazards);
    recordCommandSteps(commandBuffer, parts);
    if (!recordMeshes(commandBuffer, parts)) return;

    hazards.beginScope();
    for (PassPart *part : parts) {
        for (const PassPart::FenceUse &wait : part->waits) {
            if (wait.fence) [commandBuffer waitForFence:wait.fence before:wait.units];
            else hazards.wait(everyUnit, wait.units);
        }
        hazards.access(part->accesses);
        for (const PassPart::Query &query : part->queries) vkCmdResetQueryPool(commands, query.pool, query.index, 1);
    }
    const bool partial = onlyLoads();
    if (matters || !partial) {
        bool found = true;
        forEachAttachment([&](const Attachment &one) { found &= !one.texture || [one.texture findMemory]; });
        if (!found) return [commandBuffer failWithoutMemoryFor:@"a memoryless texture"];
        if (!findBetween(commandBuffer->_device)) return [commandBuffer failWithoutMemoryFor:@"a resolved texture"];
        if (!findRows(commandBuffer)) return [commandBuffer failWithoutMemoryFor:@"resolved samples"];
        forEachAttachment([&](const Attachment &one) {
            if (!one.texture) return;
            // A memoryless one is of no use to anyone after its pass, and the commands do not refer to it: its memory is free for the next.
            if (!one.texture.isMemoryless || _split) commandBuffer->_upkeep.retain(one.texture);
            hazards.access(one.texture->_memory, one.load == MTLLoadActionLoad ? bit(UnitAttachment) : 0, bit(UnitAttachment));
            if (!resolves(one.store) || !one.resolveTexture) return;
            commandBuffer->_upkeep.retain(one.resolveTexture);
            if (one.between) commandBuffer->_upkeep.retain(one.between);
            hazards.access((one.between ?: one.resolveTexture)->_memory, 0, bit(UnitAttachment));
        });
        ::record(commands, hazards.take());

        VkRenderingAttachmentInfo colors[8];
        for (uint32_t i = 0; i < _colors; i++) colors[i] = renderingInfo(_color[i], _layers);
        const VkRenderingAttachmentInfo depth = renderingInfo(_depth, _layers), stencil = renderingInfo(_stencil, _layers);
        const VkRenderingInfo rendering = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
            // What is not drawn to need not be loaded and stored again, if the pass does nothing else to it.
            .renderArea = partial && drawn.extent.width && drawn.extent.height ? inWholeBlocks(drawn, commandBuffer->_device->_gpu)
                                                                               : VkRect2D{{0, 0}, {_width, _height}},
            .layerCount = _layers,
            .colorAttachmentCount = _colors,
            .pColorAttachments = colors,
            .pDepthAttachment = _depth.texture ? &depth : nullptr,
            .pStencilAttachment = _stencil.texture ? &stencil : nullptr,
        };
        vkCmdBeginRendering(commands, &rendering);
        for (PassPart *part : parts)
            if (part->commandsMatter()) vkCmdExecuteCommands(commands, 1, &part->commands);
        vkCmdEndRendering(commands);
        resolveFiltered(commandBuffer);
        copyResolved(commandBuffer);
        targets.writeBack(commands, hazards);
        for (PassPart *part : parts) part->copies.writeBack(commands, hazards);
    }

    size_t count = 0;
    bool combine = _accumulateVisibility;
    for (PassPart *part : parts) {
        count += part->queries.size();
        // Only the first query of a part can continue one split by the driver.
        if (!part->queries.empty() && part->queries.front().continuation) combine = true;
    }
    AdrenoBuffer *results = _visibility;
    if (count) {
        if (combine) {
            if (!adreno::canConvert(commandBuffer->_device->_gpu)) return [commandBuffer failWithoutMemoryFor:@"visibility pipeline"];
            results = [[AdrenoBuffer alloc] initWithDevice:commandBuffer->_device length:count * 16 options:MTLResourceStorageModeShared];
            if (!results) return [commandBuffer failWithoutMemoryFor:@"visibility results"];
            commandBuffer->_upkeep.retain(results);
        }
        hazards.beginScope();
        if (combine) hazards.access(_visibility->_memory, bit(UnitCompute), bit(UnitCompute));
        else hazards.access(_visibility->_memory, 0, bit(UnitTransfer));
        ::record(commands, hazards.take());
        commandBuffer->_upkeep.retain(_visibility);
    }
    std::vector<uint32_t> batches;
    std::unordered_set<VkDeviceSize> offsets;
    uint32_t index = 0;
    for (PassPart *part : parts) {
        for (const PassPart::Query &query : part->queries) {
            VkDeviceSize dst = query.offset;
            if (dst % 8 || dst > _visibility.length || _visibility.length - dst < 8)
                return [commandBuffer fail:@"visibility result outside its buffer"];
            if (combine) {
                if (offsets.contains(dst)) {
                    batches.push_back(index);
                    offsets.clear();
                }
                offsets.insert(dst);
                // Result addresses are 8-byte aligned. Tag fresh counters to
                // keep reset semantics for subsequent independent queries.
                const bool reset = !_accumulateVisibility && !query.continuation;
                static_cast<uint64_t *>(results.contents)[2 * index] = (_visibility->_address + dst) | uint64_t(reset);
                dst = 16 * index++ + 8;
            }
            vkCmdCopyQueryPoolResults(commands, query.pool, query.index, 1, results->_buffer, dst, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        }
        for (const PassPart::FenceUse &update : part->updates) [commandBuffer updateFence:update.fence after:update.units];
        commandBuffer->_upkeep.absorb(std::move(part->upkeep));
    }
    if (index) {
        batches.push_back(index);
        uint32_t start = 0;
        for (uint32_t end : batches) {
            Barrier ready;
            ready.add(start ? bit(UnitCompute) : bit(UnitTransfer), bit(UnitCompute));
            ::record(commands, ready);
            adreno::convert(commandBuffer->_device->_gpu, commands, adreno::Conversion::Visibility,
                            results->_address + 16 * start, end - start, 1);
            start = end;
        }
    }
    _times.end(commandBuffer);
}
