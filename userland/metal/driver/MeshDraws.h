// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Draws with object and mesh functions. The functions run as compute shaders, see shader::MeshDraw, and all of a render pass's run ahead
// of it: a pass is recorded once its draws are known, so it never has to be interrupted for them. What this cannot give is a mesh function
// that sees what a vertex or fragment function of its own pass wrote.
#pragma once
#import "Barriers.h"
#import "Upkeep.h"

#include <span>

NS_ASSUME_NONNULL_BEGIN

@class AdrenoCommandBuffer;
struct PassPart;

struct MeshCommands {
    struct Function {
        VkPipeline _Nullable pipeline;                 // null: there is no object function
        uint64_t record;
        adreno::Dispatch dispatch;
    };
    Function object, mesh;
    shader::MeshDraw draw;                             // all but the memory for what the functions make
    Slice place;                                       // where it goes, which the records and the draw already refer to
    uint32_t threadgroups;                             // of the grid, unless the GPU reads that
    NSUInteger mostLaunched;                           // by one object threadgroup
    AdrenoMemory *__unsafe_unretained _Nullable indirect;               // that holds the grid
    bool waits;                                        // for the functions of the draws before it
};

// Records the functions of the draws in PARTS, after which the render pass can be; false when COMMANDBUFFER has failed.
bool recordMeshes(AdrenoCommandBuffer *commandBuffer, std::span<PassPart *const> parts);

// Memory for what the functions of a command buffer's passes make, of which each pass uses all. It goes to the next command buffer.
@interface AdrenoMeshMemory : NSObject
@end

NS_ASSUME_NONNULL_END
