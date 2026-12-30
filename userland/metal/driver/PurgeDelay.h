// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Memory that its client has just made volatile, before the kernel is told. Metal Performance Shaders lets its cached heaps go and takes
// them back with every command buffer, and each of the two would be a call into the kernel while the GPU waits for the work. Only what
// stays volatile for a whole period is told of. MEMORY is only a name here: nothing is retained, so what goes away is removed first.
#pragma once
#include <mutex>
#include <stdint.h>
#include <unordered_map>
#include <utility>

class PurgeDelay {
public:
    // True if nothing has asked for flush() yet: the caller sees to it that it runs a period from now.
    bool add(const void *memory) {
        std::lock_guard lock(_lock);
        _waiting.emplace(memory, _period);
        return !std::exchange(_armed, true);
    }

    // False if the kernel has been told of MEMORY, which it is not in the middle of being either.
    bool remove(const void *memory) {
        std::lock_guard lock(_lock);
        return _waiting.erase(memory) != 0;
    }

    bool has(const void *memory) {
        std::lock_guard lock(_lock);
        return _waiting.count(memory) != 0;
    }

    // TELL runs under the lock, so that no memory goes away meanwhile. True if flush() has to run again a period later.
    template <typename Tell> bool flush(Tell tell) {
        std::lock_guard lock(_lock);
        for (auto one = _waiting.begin(); one != _waiting.end();) {
            if (one->second == _period) {
                ++one;
            } else {
                tell(one->first);
                one = _waiting.erase(one);
            }
        }
        _period++;
        return _armed = !_waiting.empty();
    }

private:
    std::mutex _lock;
    std::unordered_map<const void *, uint64_t> _waiting;   // and the period in which it became volatile
    uint64_t _period = 0;
    bool _armed = false;
};
