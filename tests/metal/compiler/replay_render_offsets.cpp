// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Test the private, versioned argument record shared by the compiler and renderer.
#include "shader_abi.h"
#include <cassert>
#include <initializer_list>
#include <cstdio>

using namespace shader::render_offsets;

int main() {
    Plan p{};
    assert(!p.pushed(false, 16));
    p.codeBytes = 1;
    assert(p.valid(0));
    assert(p.pushed(false, 64) == 64 && p.pushed(true, 128) == 128);
    assert(!p.pushed(false, 65) && !p.pushed(true, 129));
    p.slot = 7;
    assert(!p.valid(1u << 7));
    p.count = 1;
    p.groups[0] = {5, 8, 11};
    assert(p.valid(1u << 7) && !p.valid(1u << 6));
    assert(p.pushed(false, 48) == 64 && p.pushed(true, 112) == 128);
    assert(!p.pushed(false, 49) && !p.pushed(true, 113));
    uint8_t data[keptBytes]{};
    uint32_t words[maxGroups]{};
    assert(!p.fill(nullptr, sizeof data, words));
    assert(!p.fill(data, 8, words) && p.fill(data, 9, words));
    assert(!p.fill(data, sizeof data + 1, words));
    unsigned tested = 0;

    // Wrapping before the lowest displacement is safe. The ordinary
    // variant must handle a wrap within a range of displacements.
    for (unsigned offset : {0u, 3u, 5u, keptBytes - 4}) {
        for (unsigned first : {0u, 1u, 16u, 4095u, UINT32_MAX - 4095u}) {
            for (unsigned span : {0u, 1u, 31u, 4095u}) {
                p.groups[0] = {offset, first, span};
                assert(p.valid(1u << 7));
                for (unsigned value : {0u, 1u, 0u - first, UINT32_MAX - first,
                                      UINT32_MAX - first - span, 0u - first - span, UINT32_MAX}) {
                    std::memcpy(data + offset, &value, sizeof value);
                    const uint32_t start = value + first;
                    const bool fits = uint64_t(start) + span <= UINT32_MAX;
                    assert(p.fill(data, sizeof data, words) == fits);
                    if (fits) {
                        assert(words[0] == start);
                        for (unsigned k = 1; k < maxGroups; k++) assert(words[k] == 0);
                        for (unsigned d : {0u, span / 2, span})
                            assert(uint64_t(words[0]) + d == uint32_t(value + first + d));
                    }
                    tested++;
                }
            }
        }
    }

    p.groups[0] = {0, 0, 4096};
    assert(!p.valid(1u << 7));
    p.groups[0] = {keptBytes - 3, 0, 0};
    assert(!p.valid(1u << 7) && !p.fill(data, sizeof data, words));
    p.groups[0] = {0, UINT32_MAX, 1};
    assert(!p.valid(1u << 7));
    p.groups[0] = {};
    p.count = maxGroups;
    assert(p.valid(1u << 7));
    assert(p.bytes() == 32 && p.pushed(true, 96) == 128);
    assert(!p.pushed(false, 33) && !p.pushed(true, 97));
    p.count++;
    assert(!p.valid(1u << 7) && !p.pushed(false, 16) && !p.fill(data, sizeof data, words));
    p.count = 1;
    p.slot = 31;
    assert(!p.valid(UINT32_MAX));
    p.slot = 7;
    p.tag++;
    assert(!p.valid(UINT32_MAX) && !p.pushed(true, 16));
    std::printf("%u offset cases and record boundary checks passed\n", tested);
}
