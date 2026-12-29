// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Upkeep.h"

#include <algorithm>
#include <iterator>
#include <os/lock.h>

namespace {

constexpr size_t blockBytes = 65536;                   // an argument record is under 1 KiB and setBytes: takes at most 4 KiB
constexpr size_t blocksKept = 64;

os_unfair_lock poolLock = OS_UNFAIR_LOCK_INIT;
std::vector<ArgumentBlock> &pool() {
    static auto *blocks = new std::vector<ArgumentBlock>;
    return *blocks;
}

ArgumentBlock makeBlock(adreno::Device *gpu, size_t bytes) {
    ArgumentBlock block = {};
    const VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
    };
    vkCreateBuffer(gpu->handle, &info, nullptr, &block.buffer);
    if (adreno::allocate(gpu, bytes, 4096, adreno::Storage::Shared, &block.memory))
        vkBindBufferMemory(gpu->handle, block.buffer, block.memory.memory, block.memory.offset);
    else
        block.memory = {.bytes = bytes, .contents = operator new(bytes)};
    return block;
}

void freeBlock(adreno::Device *gpu, const ArgumentBlock &block) {
    vkDestroyBuffer(gpu->handle, block.buffer, nullptr);
    if (block.isOfGpu()) adreno::free(gpu, block.memory);
    else operator delete(block.memory.contents);
}

}  // namespace

ArgumentHeap::~ArgumentHeap() {
    for (const auto &block : _blocks) freeBlock(_gpu, block);
}

ArgumentBlock ArgumentHeap::lease(adreno::Device *gpu, size_t bytes) {
    std::lock_guard lock(_lock);
    _gpu = gpu;
    for (size_t i = _next; i < _blocks.size(); ++i) {
        if (_blocks[i].memory.bytes < bytes) continue;
        std::swap(_blocks[i], _blocks[_next]);
        return _blocks[_next++];
    }
    auto block = makeBlock(gpu, std::max(bytes, blockBytes));
    if (!block.isOfGpu()) return block;                 // the command buffer owns this failure and reports it
    block.borrowed = true;
    _blocks.push_back(block);
    std::swap(_blocks.back(), _blocks[_next++]);
    _bytes += block.memory.bytes;
    return block;
}

uint64_t ArgumentHeap::allocatedSize() {
    std::lock_guard lock(_lock);
    return _bytes;
}

void ArgumentHeap::reset() {
    // Metal requires all work using this allocator to be complete before reset.
    std::lock_guard lock(_lock);
    _next = 0;
}

uint64_t Upkeep::nextSerial() {
    static std::atomic<uint64_t> serial;
    return ++serial;
}

Slice Upkeep::allocate(size_t bytes, size_t alignment) {
    size_t at = (_used + alignment - 1) & ~(alignment - 1);
    const size_t whole = bytes + size_t(shader::mostAhead);  // for shaders that read all of a type where the application gave less
    if (_blocks.empty() || at + whole > _blocks.back().memory.bytes) {
        if (_heap) _blocks.push_back(_heap->lease(_device->_gpu, whole));
        else {
            ArgumentBlock block = {};
            os_unfair_lock_lock(&poolLock);
            const bool pooled = whole <= blockBytes && !pool().empty();
            if (pooled) {
                block = pool().back();
                pool().pop_back();
            }
            os_unfair_lock_unlock(&poolLock);
            _blocks.push_back(pooled ? block : makeBlock(_device->_gpu, std::max(whole, blockBytes)));
        }
        at = 0;
    }
    _used = at + bytes;
    const ArgumentBlock &block = _blocks.back();
    return {static_cast<char *>(block.memory.contents) + at, block.memory.address + at, block.buffer, at};
}

Slice Upkeep::copy(const void *bytes, size_t length) {
    Slice slice = allocate(length);
    memcpy(slice.contents, bytes, length);
    return slice;
}

bool Upkeep::lacksMemory() const { return !std::ranges::all_of(_blocks, &ArgumentBlock::isOfGpu); }

void Upkeep::absorb(Upkeep &&other) {
    // The destination of Metal 4 recording is normally empty. Transfer ownership of its backing stores
    // without walking every retained object. Parallel render parts still append to work already recorded.
    const auto append = [](auto &into, auto &from) {
        if (into.empty()) into.swap(from);
        else if (!from.empty()) {
            into.insert(into.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
            from.clear();
        }
    };
    append(_objects, other._objects);
    // The last block stays the one in use.
    if (_blocks.empty()) {
        _blocks.swap(other._blocks);
        _used = other._used;
    } else {
        _blocks.insert(_blocks.begin(), other._blocks.begin(), other._blocks.end());
        other._blocks.clear();
    }
    append(_commands, other._commands);
    append(_queries, other._queries);
    other._heap = nullptr;
    other._used = 0;
}

void Upkeep::release() {
    if (!_device) return;
    adreno::Device *gpu = _device->_gpu;
    for (VkCommandBuffer commands : _commands) adreno::recycle(gpu, commands);
    for (VkQueryPool queries : _queries) vkDestroyQueryPool(gpu->handle, queries, nullptr);
    // Empty, moved and Metal 4 allocator-owned lists do not return anything to the shared pool.
    if (!std::ranges::all_of(_blocks, &ArgumentBlock::borrowed)) {
        os_unfair_lock_lock(&poolLock);
        std::erase_if(_blocks, [](const ArgumentBlock &block) {
            if (block.borrowed) return true;
            const bool keep = block.isOfGpu() && block.memory.bytes <= blockBytes && pool().size() < blocksKept;
            if (keep) pool().push_back(block);
            return keep;
        });
        os_unfair_lock_unlock(&poolLock);
        for (const ArgumentBlock &block : _blocks) freeBlock(gpu, block);
    }
    _heap = nullptr;
    _objects.clear();
    _blocks.clear();
    _commands.clear();
    _queries.clear();
    _used = 0;
}
