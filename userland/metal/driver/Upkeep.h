// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Memory.h"

#include <mutex>
#include <span>
#include <vector>

NS_ASSUME_NONNULL_BEGIN

// Memory for what a client passes by value and for the argument records, in blocks that go from one command buffer to the next.
struct ArgumentBlock {
    adreno::Allocation memory;
    VkBuffer buffer;
    bool borrowed = false;                              // returned to an allocator by reset, not by GPU completion
    bool isOfGpu() const { return memory.memory; }
};

// Metal 4 allocators own the GPU blocks used for argument records. Lease a
// whole block at a time so encoding a dispatch needs no shared lock.
class ArgumentHeap {
public:
    ~ArgumentHeap();
    ArgumentBlock lease(adreno::Device *gpu, size_t bytes);
    uint64_t allocatedSize();
    void reset();

private:
    std::mutex _lock;
    adreno::Device *_Nullable _gpu = nullptr;
    std::vector<ArgumentBlock> _blocks;
    size_t _next = 0;
    uint64_t _bytes = 0;
};

struct Slice {
    void *contents;                                    // write combined: written in order, never read
    uint64_t address;
    VkBuffer buffer;
    VkDeviceSize offset;
};

// What encoded work needs for as long as the GPU may run it.
class Upkeep {
public:
    Upkeep() : _serial(nextSerial()) {}
    ~Upkeep() { release(); }
    Upkeep(const Upkeep &) = delete;
    void begin(AdrenoDevice *device) { _device = device; }   // before anything else

    void useHeap(ArgumentHeap &heap, id owner) {
        _heap = &heap;
        retain(owner);                                 // follows the blocks through absorb() until GPU completion
    }

    void retain(AdrenoResource *_Nullable resource) { if (resource) retain(resource, resource->_retainer); }
    void retain(id object, std::atomic<uint64_t> &retainer) {
        if (retainer.load(std::memory_order_relaxed) == _serial) return;
        retainer.store(_serial, std::memory_order_relaxed);
        _objects.push_back(object);
    }
    void retain(id object) { _objects.push_back(object); }
    void retain(VkCommandBuffer commands) { _commands.push_back(commands); }
    void retain(VkQueryPool queries) { _queries.push_back(queries); }

    // Without GPU memory this is the process's own: a draw has no way to say so, and the command buffer fails when it closes.
    Slice allocate(size_t bytes, size_t alignment = 16);
    Slice copy(const void *bytes, size_t length);
    bool lacksMemory() const;

    void absorb(Upkeep &&other);                       // from another thread, which is done with it
    void release();

private:
    static uint64_t nextSerial();

    AdrenoDevice *__unsafe_unretained _Nullable _device = nil;
    ArgumentHeap *_Nullable _heap = nullptr;
    uint64_t _serial;
    std::vector<id> _objects;
    std::vector<ArgumentBlock> _blocks;
    size_t _used = 0;                                  // of the last block
    std::vector<VkCommandBuffer> _commands;
    std::vector<VkQueryPool> _queries;
};

NS_ASSUME_NONNULL_END
