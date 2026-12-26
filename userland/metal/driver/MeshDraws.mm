// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "MeshDraws.h"
#import "RenderPass.h"

#include <algorithm>
#include <mutex>

using shader::MeshDraw, shader::MeshHeap, shader::meshUnit;

// Turnip reads the arguments of indirect commands at any multiple of four, and the backend's steps copy a grid of three words.
static_assert(offsetof(MeshDraw, objectDispatch) % 4 == 0 && offsetof(MeshDraw, meshDispatch) % 4 == 0 && offsetof(MeshDraw, draw) % 4 == 0);
static_assert(sizeof(shader::LaunchedGrid) == 16 && sizeof(MTLDispatchThreadgroupsIndirectArguments) == sizeof(VkDispatchIndirectCommand));

namespace {

constexpr uint64_t mostUnits = (512ull << 20) / meshUnit;               // for one pass; the backend's steps have the same limit
constexpr uint64_t firstGuess = (64ull << 20) / meshUnit, leastGuess = (8ull << 20) / meshUnit;
constexpr size_t heapsBytes = 16384, mostHeaps = heapsBytes / sizeof(MeshHeap);
constexpr uint64_t idleSeconds = 3;

struct MeshMemory {
    AdrenoMemory *units, *heaps;                       // the second for a MeshHeap of each pass
    uint64_t count;
    uint64_t since;                                    // when it became idle
};

// The memory that no command buffer has now, and the most that a pass has asked for. A process has one device.
struct Pool {
    std::mutex lock;
    std::vector<MeshMemory> idle;
    uint64_t demand = 0;
    bool trims = false;
};
Pool &pool() {
    static auto *one = new Pool;
    return *one;
}

void trim() {
    std::vector<MeshMemory> old;
    Pool &p = pool();
    std::lock_guard lock(p.lock);
    const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    std::erase_if(p.idle, [&](const MeshMemory &one) {
        const bool isOld = now - one.since >= idleSeconds * NSEC_PER_SEC;
        if (isOld) old.push_back(one);
        return isOld;
    });
    if ((p.trims = !p.idle.empty()))
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, idleSeconds * NSEC_PER_SEC), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ trim(); });
}

void give(MeshMemory memory) {
    Pool &p = pool();
    std::lock_guard lock(p.lock);
    memory.since = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    p.idle.push_back(memory);
    if (std::exchange(p.trims, true)) return;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, idleSeconds * NSEC_PER_SEC), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ trim(); });
}

constexpr uint64_t unitsFor(uint64_t bytes) { return (bytes + meshUnit - 1) / meshUnit; }
constexpr uint64_t launchBytes(const MeshDraw &draw) { return sizeof(shader::LaunchedGrid) + draw.payloadBytes; }

}  // namespace

@implementation AdrenoMeshMemory {
@public
    MeshMemory _memory;
    size_t _used;                                      // of the heaps
}

// At least LEAST units, and WANTED if there is memory for them.
+ (instancetype)newWithUnits:(uint64_t)wanted least:(uint64_t)least device:(AdrenoDevice *)device {
    AdrenoMeshMemory *taken = [self new];
    {
        Pool &p = pool();
        std::lock_guard lock(p.lock);
        const auto fitting = std::ranges::find_if(p.idle, [&](const MeshMemory &one) { return one.count >= wanted; });
        if (fitting != p.idle.end()) {
            taken->_memory = *fitting;
            p.idle.erase(fitting);
            return taken;
        }
        p.idle.clear();                                // passes need more by now
    }
    const MTLResourceOptions uncached = MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined;
    AdrenoMemory *heaps = [AdrenoMemory allocate:heapsBytes alignment:meshUnit options:uncached tracked:false device:device], *units = nil;
    while (heaps && !(units = [AdrenoMemory allocate:wanted * meshUnit alignment:4096 options:MTLResourceStorageModePrivate tracked:false device:device])) {
        if (wanted == least) return nil;
        wanted = std::max(least, wanted / 2);
    }
    if (!units) return nil;
    taken->_memory = {units, heaps, wanted, 0};
    return taken;
}

// The address of a MeshHeap whose first TAKEN units are not for the GPU to give away.
- (uint64_t)heapAfter:(uint64_t)taken {
    const size_t offset = _used++ * sizeof(MeshHeap);
    const MeshHeap heap = {_memory.units->_allocation.address, uint32_t(_memory.count), uint32_t(taken)};
    memcpy(static_cast<char *>(_memory.heaps->_allocation.contents) + offset, &heap, sizeof heap);
    return _memory.heaps->_allocation.address + offset;
}

// The GPU is done with it, or never got the work.
- (void)dealloc {
    if (!_memory.units) return;
    uint64_t demand = 0;
    for (size_t i = 0; i < _used; i++) {
        MeshHeap heap;
        memcpy(&heap, static_cast<const char *>(_memory.heaps->_allocation.contents) + i * sizeof heap, sizeof heap);
        demand = std::max<uint64_t>(demand, heap.next);
    }
    if (demand > _memory.count)
        logRefusal([NSString stringWithFormat:@"%llu MB for the meshes of a pass that had %llu; some were not drawn", demand * meshUnit >> 20,
                                              _memory.count * meshUnit >> 20]);
    {
        std::lock_guard lock(pool().lock);
        pool().demand = std::max(pool().demand, demand);
    }
    give(_memory);
}

@end

namespace {

struct Sizes {
    uint64_t fixed = 0;                                // units that the CPU gives to the draws whose grid it knows
    uint64_t open = 0;                                 // the most that the GPU may take for the others
};

Sizes sizesOf(std::span<const MeshCommands *const> draws) {
    Sizes sizes;
    for (const MeshCommands *one : draws) {
        const uint64_t slots = one->draw.slotUnits, count = one->threadgroups;
        if (one->indirect) sizes.open = mostUnits;
        else if (!one->draw.launches) sizes.fixed += count * slots;
        else {
            sizes.fixed += unitsFor(count * launchBytes(one->draw));
            sizes.open += count * one->mostLaunched * slots;
        }
    }
    sizes.open = std::min(sizes.open, mostUnits);
    return sizes;
}

// The memory of a pass, which waits for those before it that used the same.
AdrenoMeshMemory *memoryFor(const Sizes &sizes, AdrenoCommandBuffer *commandBuffer) {
    if (sizes.fixed > mostUnits) {
        [commandBuffer fail:@"meshes of more than 512 MB in a render pass"];
        return nil;
    }
    uint64_t guess;
    {
        std::lock_guard lock(pool().lock);
        guess = pool().demand ? std::max(2 * pool().demand, leastGuess) : firstGuess;
    }
    const uint64_t wanted = std::max<uint64_t>(std::min(sizes.fixed + std::min(sizes.open, guess), mostUnits), 1);
    AdrenoMeshMemory *memory = commandBuffer->_meshMemory;
    if (memory && memory->_memory.count >= wanted && memory->_used < mostHeaps) {
        commandBuffer->_hazards.wait(bit(UnitVertex) | bit(UnitCompute), bit(UnitCompute));
        return memory;
    }
    memory = [AdrenoMeshMemory newWithUnits:std::max(wanted, leastGuess) least:std::max<uint64_t>(sizes.fixed, 1) device:commandBuffer->_device];
    if (!memory) {
        [commandBuffer failWithoutMemoryFor:@"meshes"];
        return nil;
    }
    commandBuffer->_upkeep.retain(memory);
    return commandBuffer->_meshMemory = memory;
}

class Recorder {
public:
    Recorder(AdrenoCommandBuffer *commandBuffer, std::span<PassPart *const> parts)
        : _device(commandBuffer->_device->_gpu), _hazards(commandBuffer->_hazards), _commands(commandBuffer.commands), _parts(parts) {}

    // Draws whose functions need not see what each other's wrote.
    void run(std::span<const MeshCommands *const> draws) {
        const auto indirect = [](const MeshCommands *one) { return one->indirect != nil; };
        const auto launches = [](const MeshCommands *one) { return one->draw.launches != 0; };
        if (std::ranges::any_of(draws, indirect)) {
            begin();
            for (const MeshCommands *one : draws)
                if (one->indirect) _hazards.access(one->indirect, bit(UnitCompute), 0);
            step(draws, indirect, adreno::MeshStep::Prepare);
        }
        if (std::ranges::any_of(draws, launches)) {
            begin();
            useMemory();
            record(_commands, _hazards.take());
            for (const MeshCommands *one : draws)
                if (one->draw.launches) dispatch(one->object);
            begin();
            step(draws, launches, adreno::MeshStep::Gather);
        }
        begin();
        useMemory();
        record(_commands, _hazards.take());
        for (const MeshCommands *one : draws) dispatch(one->mesh);
    }

private:
    // Each scope uses what the one before it made.
    void begin() {
        _hazards.beginScope();
        _hazards.wait(bit(UnitCompute), bit(UnitCompute) | bit(UnitCommand));
    }
    // The pass knows its memory by stages, but not which of the functions of those stages are mesh functions, where a client named none.
    void useMemory() {
        for (PassPart *part : _parts)
            for (const auto &entry : part->accesses.entries())
                _hazards.access(entry.memory, bit(UnitCompute), entry.state.writes ? bit(UnitCompute) : 0);
    }
    void step(std::span<const MeshCommands *const> draws, auto needs, adreno::MeshStep step) {
        record(_commands, _hazards.take());
        for (const MeshCommands *one : draws)
            if (needs(one)) adreno::meshStep(_device, _commands, step, one->place.address);
    }
    void dispatch(const MeshCommands::Function &function) {
        vkCmdBindPipeline(_commands, VK_PIPELINE_BIND_POINT_COMPUTE, function.pipeline);
        vkCmdPushConstants(_commands, _device->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute),
                           sizeof function.record, &function.record);
        adreno::dispatch(_commands, function.dispatch);
    }

    adreno::Device *_device;
    Hazards &_hazards;
    VkCommandBuffer _commands;
    std::span<PassPart *const> _parts;
};

}  // namespace

bool recordMeshes(AdrenoCommandBuffer *commandBuffer, std::span<PassPart *const> parts) {
    std::vector<const MeshCommands *> draws;
    for (const PassPart *part : parts)
        for (const MeshCommands &one : part->meshes) draws.push_back(&one);
    if (draws.empty()) return true;
    const bool steps = std::ranges::any_of(draws, [](const MeshCommands *one) { return one->indirect || one->draw.launches; });
    if (steps && !adreno::canStepMeshes(commandBuffer->_device->_gpu)) {
        [commandBuffer failWithoutMemoryFor:@"a pipeline"];
        return false;
    }

    Hazards &hazards = commandBuffer->_hazards;
    hazards.beginScope();
    for (const PassPart *part : parts)
        for (const PassPart::FenceUse &wait : part->waits) {
            constexpr Units functions = bit(UnitCommand) | bit(UnitCompute);
            if (wait.fence) [commandBuffer waitForFence:wait.fence before:functions];
            else hazards.wait(everyUnit, functions);
        }
    const Sizes sizes = sizesOf(draws);
    AdrenoMeshMemory *memory = memoryFor(sizes, commandBuffer);
    if (!memory) return false;

    const uint64_t heap = [memory heapAfter:sizes.fixed];
    uint64_t next = memory->_memory.units->_allocation.address;
    const auto take = [&](uint64_t units) { return std::exchange(next, next + units * meshUnit); };
    for (const MeshCommands *one : draws) {
        MeshDraw draw = one->draw;
        draw.heap = heap;
        if (!one->indirect && draw.launches) {
            draw.grids = take(unitsFor(one->threadgroups * launchBytes(draw)));
            draw.payloads = draw.grids + one->threadgroups * sizeof(shader::LaunchedGrid);
        } else if (!one->indirect) draw.slots = take(one->threadgroups * uint64_t(draw.slotUnits));
        memcpy(one->place.contents, &draw, sizeof draw);
    }

    Recorder recorder(commandBuffer, parts);
    for (auto from = draws.begin(); from != draws.end();) {
        const auto to = std::find_if(from + 1, draws.end(), [](const MeshCommands *one) { return one->waits; });
        recorder.run({from, to});
        from = to;
    }
    hazards.wait(bit(UnitCompute), bit(UnitVertex) | bit(UnitCommand));                // in front of the pass
    return true;
}
