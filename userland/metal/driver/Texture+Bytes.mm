// SPDX-License-Identifier: BSD-2-Clause-Patent
// The CPU's access to texels.
#import "Buffer.h"
#import "Texture.h"

#include <vector>

@implementation AdrenoTexture (Bytes)

- (void)copy:(char *)bytes
        bytesPerRow:(NSUInteger)bytesPerRow
      bytesPerImage:(NSUInteger)bytesPerImage
             region:(MTLRegion)region
              level:(NSUInteger)level
              slice:(NSUInteger)slice
          toTexture:(bool)toTexture {
    format::Info info = format::info(_shape.pixelFormat);
    // An extended range that is not held as its codes: they become its colours on the way in, and the colours codes on the way out.
    const format::Coded *coded = info.blockBytes ? nullptr : format::coded(_shape.pixelFormat);
    if (coded && coded->second == MTLPixelFormatInvalid) {
        info.blockBytes = coded->texelBytes;
        if (!_codes) return [self copyCodes:bytes bytesPerRow:bytesPerRow bytesPerImage:bytesPerImage region:region level:level slice:slice
                                         as:*coded toTexture:toTexture];
    }
    [self copy:bytes bytesPerRow:bytesPerRow bytesPerImage:bytesPerImage region:region level:level slice:slice info:info toTexture:toTexture];
}

- (void)copyCodes:(char *)bytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
           region:(MTLRegion)region
            level:(NSUInteger)level
            slice:(NSUInteger)slice
               as:(const format::Coded &)coded
        toTexture:(bool)toTexture __attribute__((objc_direct)) {
    const auto [width, height, depth] = region.size;
    if (!bytesPerRow) bytesPerRow = width * coded.texelBytes;
    std::vector<__fp16> colors(4 * width * height * depth);
    format::Info info = format::info(_shape.pixelFormat);
    info.blockBytes = 4 * sizeof(__fp16);
    const auto move = [&](bool toTexture) {
        [self copy:reinterpret_cast<char *>(colors.data()) bytesPerRow:width * info.blockBytes bytesPerImage:width * height * info.blockBytes
            region:region level:level slice:slice info:info toTexture:toTexture];
    };
    if (!toTexture) move(false);
    for (NSUInteger z = 0; z < depth; z++)
        for (NSUInteger y = 0; y < height; y++) {
            char *codes = bytes + z * bytesPerImage + y * bytesPerRow;
            __fp16 *row = colors.data() + 4 * width * (z * height + y);
            if (toTexture) format::colorsOfCodes(coded, codes, row, width);
            else format::codesOfColors(coded, row, codes, width);
        }
    if (toTexture) move(true);
}

- (void)copy:(char *)bytes
        bytesPerRow:(NSUInteger)bytesPerRow
      bytesPerImage:(NSUInteger)bytesPerImage
             region:(MTLRegion)region
              level:(NSUInteger)level
              slice:(NSUInteger)slice
               info:(const format::Info &)info
          toTexture:(bool)toTexture __attribute__((objc_direct)) {
    const NSUInteger rowBytes = (region.size.width + info.blockWidth - 1) / info.blockWidth * info.blockBytes;
    const NSUInteger rows = (region.size.height + info.blockHeight - 1) / info.blockHeight;
    if (!info.blockBytes || (_aspects & (_aspects - 1))) return logRefusal([NSString stringWithFormat:@"CPU access to a texture without a defined layout: format %lu, usage 0x%lx", (unsigned long)_shape.pixelFormat, (unsigned long)_shape.usage]);
    if (!bytesPerRow) bytesPerRow = rowBytes;
    if (_rows) {
        for (NSUInteger y = 0; y < rows; y++) {
            char *row = _rows + (region.origin.y / info.blockHeight + y) * _bytesPerRow + region.origin.x / info.blockWidth * info.blockBytes;
            char *line = bytes + y * bytesPerRow;
            memcpy(toTexture ? row : line, toTexture ? line : row, rowBytes);
        }
        return;
    }
    const VkImageSubresourceLayers layers = [self layersOfLevel:level slice:slice count:1];
    const VkOffset3D offset = {int32_t(region.origin.x), int32_t(region.origin.y), int32_t(region.origin.z)};
    const VkExtent3D extent = {uint32_t(region.size.width), uint32_t(region.size.height), uint32_t(region.size.depth)};
    const VkDevice device = _device->_gpu->handle;
    if (_hostTransfer) {
        const uint32_t rowTexels = uint32_t(bytesPerRow / info.blockBytes * info.blockWidth);
        const uint32_t imageRows = bytesPerImage ? uint32_t(bytesPerImage / bytesPerRow * info.blockHeight) : 0;
        if (toTexture) {
            const VkMemoryToImageCopy part = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
                .pHostPointer = bytes,
                .memoryRowLength = rowTexels,
                .memoryImageHeight = imageRows,
                .imageSubresource = layers,
                .imageOffset = offset,
                .imageExtent = extent,
            };
            const VkCopyMemoryToImageInfo copy = {
                .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
                .dstImage = _image,
                .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
                .regionCount = 1,
                .pRegions = &part,
            };
            vkCopyMemoryToImage(device, &copy);
        } else {
            const VkImageToMemoryCopy part = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
                .pHostPointer = bytes,
                .memoryRowLength = rowTexels,
                .memoryImageHeight = imageRows,
                .imageSubresource = layers,
                .imageOffset = offset,
                .imageExtent = extent,
            };
            const VkCopyImageToMemoryInfo copy = {
                .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
                .srcImage = _image,
                .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
                .regionCount = 1,
                .pRegions = &part,
            };
            vkCopyImageToMemory(device, &copy);
        }
        return;
    }
    // The GPU's own layout: it moves the texels.
    // A zero image pitch requests consecutive slices (including any row padding).
    if (!bytesPerImage) bytesPerImage = bytesPerRow * rows;
    const NSUInteger imageBytes = rowBytes * rows;
    AdrenoBuffer *staging = [[AdrenoBuffer alloc] initWithDevice:_device
                                                          length:imageBytes * region.size.depth
                                                         options:MTLResourceStorageModeShared];
    if (!staging) return;
    auto forEachRow = [&](auto &&move) {
        for (NSUInteger z = 0; z < region.size.depth; z++)
            for (NSUInteger y = 0; y < rows; y++)
                move(static_cast<char *>(staging.contents) + z * imageBytes + y * rowBytes, bytes + z * bytesPerImage + y * bytesPerRow);
    };
    if (toTexture) forEachRow([&](char *texel, const char *line) { memcpy(texel, line, rowBytes); });
    const VkBufferImageCopy part = {.imageSubresource = layers, .imageOffset = offset, .imageExtent = extent};
    const VkImage image = _image;
    const bool done = [_device run:[&](VkCommandBuffer commands) {
        if (toTexture) vkCmdCopyBufferToImage(commands, staging->_buffer, image, VK_IMAGE_LAYOUT_GENERAL, 1, &part);
        else vkCmdCopyImageToBuffer(commands, image, VK_IMAGE_LAYOUT_GENERAL, staging->_buffer, 1, &part);
    } on:_memory];
    if (done && !toTexture) forEachRow([&](const char *texel, char *line) { memcpy(line, texel, rowBytes); });
}

@end
