// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Shelf.h"
#import "CommandBuffer.h"
#include "../backend/line_rows.h"

namespace {

constexpr unsigned longRun = 8;                        // steps, which make up for the copies
// Nothing may interrupt the GPU while the buffers are there, and the display has to have its turn. A step is short, see
// CompiledStage::sweptBytes.
constexpr unsigned longestRun = 32;
constexpr uint64_t leastBytes = 4 << 20;               // fewer stay in the caches
constexpr uint64_t mostSwept = 1ull << 28;             // of a step
constexpr uint64_t alignment = 4096;

}  // namespace

// The buffers that a dispatch reaches. None: it is not one for the shelf.
unsigned Shelf::collect(const StageArguments &arguments, const AdrenoComputePipeline *kernel, Place (&places)[most]) {
    const shader::Arguments &used = kernel->_kernel.arguments;
    if (!kernel->_sweptBytes || used.textures[0] | used.textures[1] || used.imageblock) return 0;
    unsigned count = 0;
    for (uint32_t left = used.buffers; left; left &= left - 1) {
        const unsigned index = unsigned(std::countr_zero(left));
        const BoundBuffer &buffer = arguments.buffer(index);
        if (!buffer.memory) {
            if (!buffer.handle || used.writtenBuffers >> index & 1) return 0;
            continue;                                  // bytes given by value
        }
        const uint64_t start = buffer.address - buffer.offset;
        if (!buffer.length || kernel->_readsAhead >> index & 1 || start % 16 || buffer.length % adreno::LineRows::line) return 0;
        const bool written = used.writtenBuffers >> index & 1;
        bool known = false;
        for (unsigned i = 0; i < count; ++i) {
            if (places[i].start == start && places[i].bytes == buffer.length) {
                places[i].written |= written;
                known = true;
            } else if (places[i].start < start + buffer.length && start < places[i].start + places[i].bytes) return 0;
        }
        if (known) continue;
        if (count == most) return 0;
        places[count++] = {start, buffer.length, 0, buffer.memory, written};
    }
    return count;
}

bool Shelf::same(const Place (&places)[most], unsigned count) const {
    return count == _count && std::all_of(places, places + count, [&](const Place &one) {
        return std::any_of(_places, _places + _count, [&](const Place &other) { return one.start == other.start && one.bytes == other.bytes; });
    });
}

void Shelf::copy(AdrenoCommandBuffer *owner, bool back) {
    adreno::Device *gpu = owner->_device->_gpu;
    for (unsigned i = 0; i < _count; ++i) {
        const Place &place = _places[i];
        if (back && !place.written) continue;
        const adreno::LineRows rows = {back ? place.shelved : place.start, back ? place.start : place.shelved, uint32_t(place.bytes / adreno::LineRows::line)};
        constexpr uint32_t width = adreno::LineRows::lineRow;
        adreno::convert(gpu, _commands, adreno::Conversion::Lines, owner->_upkeep.copy(&rows, sizeof rows).address, width, (rows.lines + width - 1) / width);
    }
}

void Shelf::load(AdrenoCommandBuffer *owner) {
    Hazards &hazards = owner->_hazards;
    hazards.beginScope();
    for (unsigned i = 0; i < _count; ++i) hazards.access(_places[i].memory, bit(UnitCompute), 0);
    hazards.wait(everyUnit, bit(UnitCompute));         // an earlier pass may have its tiles there still
    record(_commands, hazards.take());
    adreno::keepRunning(_commands, true);
    copy(owner, false);
    hazards.beginScope();
    hazards.wait(bit(UnitCompute), bit(UnitCompute));
    _open = true;
    _shelvedSteps = 0;
}

void Shelf::store(AdrenoCommandBuffer *owner) {
    Hazards &hazards = owner->_hazards;
    hazards.beginScope();
    for (unsigned i = 0; i < _count; ++i)
        if (_places[i].written) hazards.access(_places[i].memory, 0, bit(UnitCompute));
    hazards.wait(bit(UnitCompute), bit(UnitCompute));
    record(_commands, hazards.take());
    copy(owner, true);
    hazards.beginScope();
    hazards.wait(bit(UnitCompute), everyUnit);         // the same the other way round
    record(_commands, hazards.take());
    adreno::keepRunning(_commands, false);
    hazards.beginScope();
    _open = false;
}

bool Shelf::end(AdrenoCommandBuffer *owner) {
    const bool copies = _open;
    if (_open) store(owner);
    _run->_runLength.store(_steps, std::memory_order_relaxed);
    _run = nil;
    _count = _steps = 0;
    return copies;
}

bool Shelf::dispatch(AdrenoCommandBuffer *owner, VkCommandBuffer commands, AdrenoComputePipeline *pipeline, AdrenoComputePipeline *kernel,
                     const StageArguments &arguments, uint64_t threads) {
    Place places[most];
    const unsigned count = collect(arguments, kernel, places);
    bool copied = false;
    if (_run && (!count || pipeline != _run || commands != _commands || !same(places, count))) copied = end(owner);
    if (!count) return copied;
    if (!_run) {
        std::copy_n(places, count, _places);
        _run = pipeline;
        _count = count;
        _commands = commands;
    }
    if (_open && _shelvedSteps == longestRun) {
        store(owner);
        copied = true;
    }
    const uint32_t before = pipeline->_runLength.load(std::memory_order_relaxed);
    if (!_open && before >= _steps + longRun) {
        uint64_t bytes = 0;
        for (unsigned i = 0; i < _count; ++i) {
            _places[i].shelved = adreno::ownMemory + bytes;
            _places[i].written = false;
            bytes += (_places[i].bytes + alignment - 1) & ~(alignment - 1);
        }
        const uint64_t swept = threads * kernel->_sweptBytes;
        adreno::Device *gpu = owner->_device->_gpu;
        if (bytes >= leastBytes && bytes <= adreno::ownMemoryBytes(gpu) && swept >= bytes && swept <= mostSwept && adreno::canConvert(gpu)) {
            load(owner);
            copied = true;
        }
    }
    ++_steps;
    if (!_open) return copied;
    ++_shelvedSteps;
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; places[i].written && j < _count; ++j) _places[j].written |= _places[j].start == places[i].start;
    return copied;
}
