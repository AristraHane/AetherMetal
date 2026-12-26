// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// What compiled shaders and the driver agree on for ray tracing and function tables, beside shader_abi.h. Both build this one file.
#pragma once
#include <stdint.h>

namespace shader {

// The GPU has no indirect call: a function table holds hashes of functions' names, and a call compares them with the names of the
// functions that were linked in. Zero calls nothing.
constexpr uint32_t functionHandle(const char *name, uint64_t length) {
    uint32_t hash = 0x811c9dc5;                        // FNV-1a
    for (uint64_t i = 0; i < length; ++i) hash = (hash ^ uint8_t(name[i])) * 0x01000193;
    return hash > 1 ? hash : hash + 2;
}
constexpr uint32_t opaqueTriangle = 1;                 // the built-in intersection function that accepts every triangle

// An intersection function table is this, a visible function table only a uint64_t handle for each entry. Its address is what a buffer's
// is to the stage that uses it.
struct IntersectionTable {
    uint64_t buffers[31];                              // addresses, of the functions' own arguments; also those of visible function tables
    uint32_t count, reserved;
    uint32_t handles[];
};
static_assert(sizeof(IntersectionTable) == 256);

// An acceleration structure is Turnip's own at its address. These are what Metal has beyond that: they have room in its header and
// instances, and a copy takes them along.
constexpr uint32_t sideTableOffset = 88;               // of a primitive structure's header: the address of its GeometrySide array, or 0
constexpr uint32_t structureCompactedSize = 48;        // of any header, 8 bytes
constexpr uint32_t structureInstances = 72;            // of an instance structure's: how many it has
constexpr uint32_t instanceStride = 128;               // the header is one long, too
constexpr uint32_t instanceUserID = 68;                // of an instance, and
constexpr uint32_t instanceNodes = 0, instanceNodesOffset = 64;        // the address of its structure's nodes and their offset there

// Of one geometry of a primitive acceleration structure.
struct GeometrySide {
    uint32_t tableOffset;                              // in the intersection function table
    uint32_t primitiveStride;
    uint64_t primitiveData;                            // address, or 0
};

}  // namespace shader
