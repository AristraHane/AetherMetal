// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Differential CPU test for StageArguments. See run_arguments.py for the build.
#import <Foundation/Foundation.h>
#include <array>
#include <cassert>
#include <cstdio>
#include <memory>
#include "Hazards.h"

// No graphics runtime. The two indirect commands only appear in an unused mesh declaration.
using VkDeviceSize = uint64_t;
using VkBuffer = struct BufferHandle *;
using VkCommandBuffer = struct CommandHandle *;
using VkQueryPool = struct QueryHandle *;
struct VkDispatchIndirectCommand { uint32_t words[3]; };
struct VkDrawIndirectCommand { uint32_t words[4]; };
constexpr auto VK_NULL_HANDLE = nullptr;
namespace adreno {
struct Device;
struct Allocation { void *memory; };
}
#include "shader_abi.h"

@class AdrenoDevice;
@interface AdrenoMemory : NSObject
@end
@implementation AdrenoMemory
@end
@interface AdrenoResource : NSObject {
@public
    AdrenoMemory *_memory;
    std::atomic<uint64_t> _retainer;
}
@end
@implementation AdrenoResource
@end
@interface AdrenoBuffer : AdrenoResource {
@public
    uint64_t _address;
    NSUInteger _length;
    VkBuffer _buffer;
}
@end
@implementation AdrenoBuffer
@end
@interface AdrenoTexture : AdrenoResource {
@public
    uint32_t _slot;
    bool _copied, _shadersWrite;
    std::unique_ptr<shader::TextureCodes> _codes;
    struct { NSUInteger pixelFormat, usage; } _shape;
    AdrenoTexture *_second;
}
@end
@implementation AdrenoTexture
@end
@interface AdrenoTextureViewSlot : NSObject
@property(atomic, strong) AdrenoTexture *texture;
@property(nonatomic) uint32_t slot;
@end
@implementation AdrenoTextureViewSlot
@end

static unsigned refusals;
static void logRefusal(NSString *) { ++refusals; }
#include "Arguments.h"

using Record = std::array<uint8_t, 8192>;
alignas(16) static Record storage;
uint64_t Upkeep::nextSerial() { return ::nextSerial(); }
void Upkeep::release() { _objects.clear(); }
Slice Upkeep::allocate(size_t bytes, size_t alignment) {
    assert(bytes && bytes <= storage.size() && alignment == 16);
    return {storage.data(), 1, VK_NULL_HANDLE, 0};
}

static AdrenoTexture *texture(unsigned i) {
    AdrenoTexture *t = [AdrenoTexture new];
    t->_slot = 100 + i;
    t->_memory = [AdrenoMemory new];
    t->_shadersWrite = true;
    t->_copied = (i & 3) == 0;
    return t;
}

static auto visits(const StageArguments &table, const shader::Arguments &args) {
    std::vector<std::pair<const void *, bool>> result;
    auto add = [&](id object, bool written) { result.emplace_back((__bridge const void *)object, written); };
    table.forEachMemory(args, add);
    table.forEachCopy(args, add);
    return result;
}

static Record record(StageArguments &table, const StageInterface &stage, const shader::Imageblock &block) {
    Upkeep hold;
    storage.fill(0xa5);
    assert(table.write(hold, stage, nullptr, 128, nullptr, 0, &block) == 1);
    assert(!table.changed());
    const auto &args = stage.arguments;
    assert(!memcmp(storage.data() + args.imageblockOffset(), &block, sizeof block));
    assert(std::all_of(storage.begin() + args.bytes(), storage.end(), [](auto b) { return b == 0xa5; }));
    return storage;
}

// Compare the complete record against direct, per-slot binding. Reuse the
// destination across table switches so stale high bits stay observable.
static void compare(StageArguments &dst, StageArguments &src) {
    Upkeep keep;
    dst.takeBindings(src, keep);
    assert(dst.changed());
    for (unsigned i = 0; i < 31; ++i) {
        const auto &a = src.buffer(i), &b = dst.buffer(i);
        assert(a.address == b.address && a.handle == b.handle && a.offset == b.offset);
        assert(a.memory == b.memory && a.stride == b.stride);
    }
    for (unsigned i = 0; i < 128; ++i) assert(src.texture(i) == dst.texture(i));
    StageInterface stage = {};
    auto &args = stage.arguments;
    args.buffers = 0x7fffffff;
    args.writtenBuffers = 0x40000001;
    args.textures[0] = args.textures[1] = ~0ull;
    args.writtenTextures[0] = 1;
    args.writtenTextures[1] = 1ull << 63;
    args.samplers = 0xffff;
    args.threadgroupBuffers = 1u << 30;
    args.imageblock = 1;
    args.codedTextures = src.coded(args);
    assert(dst.coded(args) == args.codedTextures && dst.threadgroupBytes(args) == 64);
    assert(visits(src, args) == visits(dst, args));
    shader::Imageblock block = {};
    for (unsigned i = 0; i < 8; ++i) block.colors[i] = 70 + i;
    assert(record(dst, stage, block) == record(src, stage, block));

    // A different shader uses a short record and only attachments 0 and 7.
    args = {.buffers = 1u << 30, .textures = {1, 1ull << 63}, .samplers = 1u << 15, .imageblock = 1};
    block = {};
    block.colors[0] = 201;
    block.colors[7] = 202;
    assert(record(dst, stage, block) == record(src, stage, block));
}

static void transitions() {
    StageArguments dense, sparse, low, empty, dst;
    dst.setThreadgroupMemory(63, 30);
    dense.setThreadgroupMemory(7, 30);
    AdrenoBuffer *b = [AdrenoBuffer new];
    b->_memory = [AdrenoMemory new];
    b->_address = 0x100000000ull;
    b->_length = 8192;
    b->_buffer = reinterpret_cast<VkBuffer>(b->_address);
    AdrenoTexture *textures[128];
    for (unsigned i = 0; i < 128; ++i) {
        textures[i] = texture(i);
        dense.setTexture(textures[i], i);
    }
    textures[0]->_shadersWrite = false;
    textures[7]->_codes = std::make_unique<shader::TextureCodes>();
    textures[7]->_second = textures[92];
    dense.setTexture(textures[7], 7);
    for (unsigned i = 0; i < 31; ++i) dense.setBuffer(b, i * 64, i, i + 1);
    for (unsigned i = 0; i < 16; ++i) dense.setSampler(i + 1, i);
    compare(dst, dense);
    assert(refusals == 2);
    textures[0]->_shadersWrite = true;
    low.setBuffer(b, 16, 0);
    low.setTexture(textures[13], 2);
    for (unsigned i = 0; i < 128; ++i) {
        sparse = {};
        sparse.setBuffer(b, 512, i % 31);
        sparse.setBufferOffset(64 * i, i % 31);
        sparse.setStride(48, (i + 3) % 31);
        sparse.setBytes({storage.data(), 2048, b->_buffer, 64}, (i + 5) % 31, 8);
        sparse.setAddress(0x100001000ull, b->_memory, (i + 13) % 31);
        sparse.setBufferOffset(64, (i + 17) % 31);
        sparse.setTexture(textures[7], i);
        sparse.setTextureSlot(700 + i, (i + 3) % 128);
        sparse.setSampler(42, 15);
        dst.setTexture(textures[4], (i + 64) % 128);
        dst.setAddress(0x12345678, nil, 30);
        compare(dst, sparse);
        assert(dst.buffer(i % 31).address == b->_address + 64 * i);
        assert(dst.buffer(i % 31).offset == 64 * i);
        assert(dst.buffer(i % 31).length == b->_length);
        assert(dst.buffer((i + 5) % 31).length == 0);
        assert(dst.buffer((i + 13) % 31).length == 0);
        assert(dst.buffer((i + 17) % 31).offset == 64);
        compare(dst, low);
        compare(dst, empty);
    }
}

static void lifetime() {
    __weak AdrenoTexture *low = nil;
    __weak AdrenoTexture *regular = nil;
    __weak AdrenoTexture *view = nil;
    __weak AdrenoTextureViewSlot *entry = nil;
    Upkeep keep;
    @autoreleasepool {
        StageArguments src, dst;
        AdrenoTexture *a = texture(1), *b = texture(2), *c = texture(3);
        AdrenoTextureViewSlot *pool = [AdrenoTextureViewSlot new];
        regular = a;
        low = c;
        view = b;
        entry = pool;
        pool.texture = b;
        pool.slot = 9000;
        src.setTexture(c, 14);
        src.setTexture(c, 15);
        src.setTexture(a, 127);
        src.setTextureSlot(pool.slot, 64, pool);
        dst.takeBindings(src, keep);
        pool.texture = nil;
        assert(dst.texture(64) == b);
        StageInterface stage = {.arguments = {.textures = {0, 1}, .imageblock = 1}};
        auto bytes = record(dst, stage, {});
        uint32_t slot;
        memcpy(&slot, bytes.data(), sizeof slot);
        assert(slot == pool.slot);
        dst.takeBindings(src, keep);
        assert(!dst.texture(64));
        dst.takeBindings({}, keep);
    }
    @autoreleasepool { assert(low && regular && view && entry); }
    keep.release();
    assert(!low);
    assert(!regular);
    assert(!view);
    assert(!entry);
}

int main() {
    @autoreleasepool {
        transitions();
        lifetime();
        puts("PASS stage bindings, sparse transitions, imageblock records and ARC");
    }
}
