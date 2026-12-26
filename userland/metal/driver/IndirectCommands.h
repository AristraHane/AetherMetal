// SPDX-License-Identifier: BSD-2-Clause-Patent
// Indirect command buffers. The GPU has no way to expand them, so their commands are kept as the calls to an encoder that they stand for
// and made when an encoder executes them. They are also kept in memory, as shader::CommandSlots, for functions to encode others there.
// Once a function may have, or when the GPU is to say how many run, an encoder records what each command could be and a compute shader
// fills in what it is, see shader::CommandPatch.
#pragma once
#import "Buffer.h"
#import "Pipeline.h"

#include <functional>
#include <map>
#include <vector>

NS_ASSUME_NONNULL_BEGIN

@class AdrenoComputeEncoder, AdrenoRenderEncoder;

template <typename Encoder> struct IndirectCommand {
    using Call = std::function<void(Encoder)>;
    std::map<uint32_t, Call> state;                    // one call for each thing that can be set
    Call run;                                          // the draw or dispatch
    bool barrier;                                      // it waits for the commands before it
};

@interface AdrenoIndirectCommands : _MTLResource <MTLIndirectCommandBuffer> {
@public
    std::vector<IndirectCommand<AdrenoRenderEncoder *>> _render;
    std::vector<IndirectCommand<AdrenoComputeEncoder *>> _compute;
    NSString *_Nullable _refused;                      // a method that has no such call
    NSString *_Nullable _onlyCalls;                    // one that a CommandSlot has no place for

    AdrenoBuffer *_store;                              // a shader::CommandList and its slots
    shader::CommandList _list;
    uint32_t _bufferCounts[2], _threadgroupCount;      // that a slot has: vertex or kernel, and fragment
    bool _inheritsPipeline, _inheritsBuffers;
    bool _named;                                       // its MTLResourceID is known: a function may encode commands
    uint32_t _draws;                                   // the draw variants that the CPU encoded
    NSMutableSet *_pipelines;                          // that the CPU set
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                    descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                         count:(NSUInteger)count
                       options:(MTLResourceOptions)options;
- (bool)executeRange:(NSRange)range inRenderEncoder:(AdrenoRenderEncoder *)encoder;
- (bool)executeRange:(NSRange)range inComputeEncoder:(AdrenoComputeEncoder *)encoder;
// What a command could be, for a patch: the pipelines, in no order, or none when COMMANDS inherit the encoder's.
- (std::vector<id>)pipelinesOfClass:(Class)kind;
- (uint32_t)drawVariants;
// All of a patch that the command itself decides. RANGE is that of a CommandPatch.
- (shader::CommandPatch)patchFor:(NSUInteger)index within:(uint64_t)range;
- (void)describe:(const StageInterface &)stage as:(unsigned)n in:(shader::CommandPatch &)patch;
- (void)copyRange:(NSRange)range to:(AdrenoIndirectCommands *)other at:(NSUInteger)index;
@end

NS_ASSUME_NONNULL_END
