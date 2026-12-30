// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// A solver runs one kernel over the same few buffers again and again, and where they are larger than the caches every step waits for the
// memory. The memory of the GPU itself, which holds the tiles of a render pass, is several times as fast and free while kernels run. So such
// a run gets its buffers there: they are copied in ahead of the first dispatch, and those it wrote are copied back behind the last.
// Which dispatch will be the first of many is known from the last time: a pipeline remembers how long its run was.
#pragma once
#import "Arguments.h"
#import "Barriers.h"

NS_ASSUME_NONNULL_BEGIN

class Shelf {
public:
    // The next dispatch, of KERNEL as the client's PIPELINE, over so many THREADS. True when copies were recorded: what was bound to
    // COMMANDS is no longer.
    bool dispatch(AdrenoCommandBuffer *, VkCommandBuffer, AdrenoComputePipeline *pipeline, AdrenoComputePipeline *kernel, const StageArguments &, uint64_t threads);
    // Something else comes, or nothing. The same.
    bool finish(AdrenoCommandBuffer *owner) { return _run && end(owner); }

    bool open() const { return _open; }
    // Where the bytes of a BUFFER of the dispatch are.
    uint64_t address(const BoundBuffer &buffer) const {
        if (buffer.memory)
            for (const Place *place = _places; place != _places + _count; ++place)
                if (place->start == buffer.address - buffer.offset) return place->shelved + buffer.offset;
        return buffer.address;
    }

private:
    static constexpr unsigned most = 6;                // buffers
    struct Place {
        uint64_t start, bytes, shelved;
        AdrenoMemory *__unsafe_unretained memory;
        bool written;
    };
    static unsigned collect(const StageArguments &, const AdrenoComputePipeline *, Place (&)[most]);
    bool same(const Place (&places)[most], unsigned count) const;
    bool end(AdrenoCommandBuffer *);
    void load(AdrenoCommandBuffer *);
    void store(AdrenoCommandBuffer *);
    void copy(AdrenoCommandBuffer *, bool back);

    AdrenoComputePipeline *__unsafe_unretained _Nullable _run = nil;                             // the command buffer retains it
    Place _places[most];                               // of the run
    unsigned _count = 0, _steps = 0, _shelvedSteps = 0;
    bool _open = false;
    VkCommandBuffer _Nullable _commands = VK_NULL_HANDLE;
};

NS_ASSUME_NONNULL_END
