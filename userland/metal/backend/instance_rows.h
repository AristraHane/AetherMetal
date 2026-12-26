// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "../ray_abi.h"

#include <stdint.h>

namespace adreno {

// What the shaders around the build of an instance acceleration structure read: Metal's instance descriptors have a layout that Turnip's
// builder does not know, and more than it keeps.
struct InstanceRows {
    uint64_t source;                                   // address of Metal's descriptors
    uint64_t target;                                   // of the VkAccelerationStructureInstanceKHR to write, or of the structure that was built
    uint64_t structures;                               // of the addresses of the instanced structures; 0 when the descriptors have those
    uint64_t count;                                    // of a word that says how many there are, or 0 when all
    uint32_t bytesPerRow, most;                        // the descriptors there are at most
    uint32_t known;                                    // structures
    uint32_t userWord;                                 // of a descriptor; 0 when it has no user ID
    uint32_t rowMajor;                                 // matrices of three rows of 4, not four columns of 3
};

// This opaque format belongs to this driver. An archive contains this prefix, a copy of Turnip's
// structure with relative addresses, and the optional table of primitive payloads.
struct AccelerationArchive {
    uint32_t signature, instances;
    uint64_t serializedSize, structureSize;
    uint32_t sideBytes, reserved;
};
static_assert(sizeof(AccelerationArchive) == 32);
constexpr uint32_t archiveSignature = 0x014d5341;      // ASM, version 1
constexpr uint32_t archiveWidth = 1024;

struct ArchiveReference {
    uint64_t address;
    uint32_t index, reserved;
};

struct ArchiveRows {
    AccelerationArchive info;
    uint64_t archive, structure, side, references;
    uint32_t known, groups;
};

// The eight byte counts of MTLGenericBVHBufferSizesSPI, in buffer order.
struct GenericSizes {
    uint64_t header, inner, leaves, primitives, geometries, transforms, data, controlPoints;
};

struct MeasureRows {
    uint64_t structure, target;
    uint32_t bytes, groups, sideBytes, instances, version; // version zero selects the traversal stack query
};

// Words of Metal's descriptors.
constexpr uint32_t instanceOptions = 12, instanceMask = 13, instanceTableOffset = 14, instanceStructure = 15, indirectInstanceStructure = 16;

}  // namespace adreno
