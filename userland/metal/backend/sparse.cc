// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Images and buffers whose tiles get memory one by one. Turnip lays them out as it does for Vulkan's sparse images, except that the tiles are Metal's,
// of 16 KiB and up, and that every image binds from the one allocation of its heap.
#include "device.h"

#include <algorithm>

#include "tu_buffer.h"
#include "tu_image.h"
#include "util/u_math.h"

namespace adreno {

constexpr uint32_t page = 4096;                        // of the GPU, and the bytes that a macrotile has
constexpr uint32_t mostBindings = (GpuMaxInput - sizeof(GpuBoBind)) / sizeof(GpuBinding);

bool canBind(const Device *) { return kernel::info().flags & GpuInfoSparse; }

VkResult makeSparseImage(Device *d, const VkImageCreateInfo &wanted, const Allocation &memory, VkImage *out) {
    VkImageCreateInfo info = wanted;
    info.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
    tu_darwin_sparse_memory = tu_darwin_handle(tu_device_memory_from_handle(memory.memory)->bo);
    const VkResult result = vkCreateImage(d->handle, &info, nullptr, out);
    tu_darwin_sparse_memory = 0;
    return result;
}

VkResult makeSparseBuffer(Device *d, const VkBufferCreateInfo &wanted, const Allocation &memory, VkBuffer *out) {
    VkBufferCreateInfo info = wanted;
    info.flags |= VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    tu_darwin_sparse_memory = tu_darwin_handle(tu_device_memory_from_handle(memory.memory)->bo);
    const VkResult result = vkCreateBuffer(d->handle, &info, nullptr, out);
    tu_darwin_sparse_memory = 0;
    return result;
}

static const fdl_layout &layoutOf(VkImage image) { return tu_image_from_handle(image)->layout[0]; }

SparseTail sparseTail(VkImage image, SparseTile tile) {
    const fdl_layout &layout = layoutOf(image);
    const tu_image *whole = tu_image_from_handle(image);
    SparseTail tail = {.firstLevel = layout.mip_levels};
    for (uint32_t level = 0; level < layout.mip_levels; level++) {
        const uint32_t width = util_format_get_nblocksx(layout.format, u_minify(whole->vk.extent.width, level));
        const uint32_t height = util_format_get_nblocksy(layout.format, u_minify(whole->vk.extent.height, level));
        if (width >= tile.width || height >= tile.height) continue;             // as on Apple's GPUs
        const fdl_slice &last = layout.slices[layout.mip_levels - 1];
        tail.firstLevel = level;
        tail.offset = layout.slices[level].offset;
        tail.bytes = align64(uint64_t(last.offset) + last.size0, page) - tail.offset;
        break;
    }
    return tail;
}

// Collects what one tile after the other binds, and joins what follows on each other.
struct Bindings {
    struct { GpuBoBind head; GpuBinding all[mostBindings]; } message;
    bool refused = false;

    explicit Bindings(uint64_t handle) { message.head = {.handle = handle}; }
    void add(uint64_t offset, uint32_t memory, uint32_t pages) {
        const uint32_t at = offset / page;
        if (message.head.count) {
            GpuBinding &last = message.all[message.head.count - 1];
            const bool nothing = memory == GpuBindNothing && last.memory == GpuBindNothing;
            const bool follows = memory != GpuBindNothing && last.memory != GpuBindNothing && last.memory + last.pages == memory;
            if (last.page + last.pages == at && (nothing || follows)) {
                last.pages += pages;
                return;
            }
        }
        if (message.head.count == mostBindings) send();
        if (refused) return;
        message.all[message.head.count++] = {.page = at, .memory = memory, .pages = pages};
    }
    void send() {
        if (!message.head.count) return;
        refused |= kernel::call(GpuMethodBoBind, &message, sizeof(GpuBoBind) + message.head.count * sizeof(GpuBinding), nullptr, 0) != KERN_SUCCESS;
        message.head.count = 0;
    }
};

size_t bindBufferTiles(VkBuffer handle, uint32_t tileBytes, uint32_t first, std::span<const uint32_t> tiles) {
    const tu_buffer *buffer = tu_buffer_from_handle(handle);
    const uint32_t pages = tileBytes / page;
    const uint64_t count = (buffer->vk.size + tileBytes - 1) / tileBytes;
    if (first > count || tiles.size() > count - first) return 0;
    Bindings bindings(tu_darwin_handle(buffer->vma.kgsl.virtual_bo));
    size_t done = 0;
    for (size_t i = 0; i < tiles.size(); i++) {
        const uint64_t offset = (first + i) * uint64_t(tileBytes);
        const uint32_t memory = tiles[i] == TileBinding::nothing ? GpuBindNothing : tiles[i] * pages;
        // A buffer need not end on a Metal tile boundary. The kernel rounds its size up to a GPU page.
        const uint64_t bytes = std::min<uint64_t>(tileBytes, buffer->vk.size - offset);
        bindings.add(offset, memory, (bytes + page - 1) / page);
        // Limit the time spent under the kernel's page table lock, even when many tiles coalesce into one binding.
        if (bindings.message.head.count == mostBindings || (i + 1 - done) * tileBytes >= (1u << 22) || i + 1 == tiles.size()) {
            bindings.send();
            if (bindings.refused) break;
            done = i + 1;
        }
    }
    return done;
}

bool bindTiles(Device *d, VkImage handle, SparseTile tile, const SparseTail &tail, std::span<const TileBinding> tiles) {
    const tu_image *image = tu_image_from_handle(handle);
    const fdl_layout &layout = image->layout[0];
    const fdl_ubwc_config &config = state(d).tu->physical_device->ubwc_config;
    const uint32_t cpp = layout.cpp, tilePages = tile.width * tile.height * cpp / page;
    uint32_t macroWidth, macroHeight;
    fdl6_get_ubwc_macrotile_size(&layout, &macroWidth, &macroHeight);
    Bindings bindings(tu_darwin_handle(image->vma.kgsl.virtual_bo));
    for (const TileBinding &one : tiles) {
        if (bindings.refused) return false;
        const uint32_t first = one.memory == TileBinding::nothing ? GpuBindNothing : one.memory * tilePages;
        const auto memory = [&](uint32_t pages) { return first == GpuBindNothing ? first : first + pages; };
        if (one.level >= tail.firstLevel) {            // of which x counts pieces as large as a tile
            const uint64_t from = uint64_t(one.x) * tilePages * page;
            if (from >= tail.bytes) continue;
            const uint64_t bytes = std::min<uint64_t>(tail.bytes - from, uint64_t(tilePages) * page);
            bindings.add(layout.layer_size * one.layer + tail.offset + from, memory(0), bytes / page);
            continue;
        }
        const uint32_t width = util_format_get_nblocksx(layout.format, u_minify(image->vk.extent.width, one.level));
        const uint32_t height = util_format_get_nblocksy(layout.format, u_minify(image->vk.extent.height, one.level));
        const uint32_t pitch = fdl_pitch(&layout, one.level);
        const uint64_t start = fdl_surface_offset(&layout, one.level, one.layer);
        // Of a row, and the banks count rows of macrotiles.
        const uint32_t mask = fdl6_get_bank_mask(&layout, one.level, &config) * macroHeight;
        const uint32_t shift = fdl6_get_bank_shift(&config) - util_logbase2(macroHeight);
        const uint32_t left = one.x * tile.width, top = one.y * tile.height;
        for (uint32_t y = top; y < std::min(top + tile.height, height); y += macroHeight) {
            const uint32_t row = (y - top) / macroHeight * (tile.width / macroWidth);
            for (uint32_t x = left; x < std::min(left + tile.width, width); x += macroWidth)
                bindings.add(start + uint64_t(pitch) * y + ((x * macroHeight * cpp) ^ ((y & mask) << shift)), memory(row + (x - left) / macroWidth), 1);
        }
    }
    bindings.send();
    return !bindings.refused;
}

}  // namespace adreno
