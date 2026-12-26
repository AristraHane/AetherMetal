// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Metal 4: command buffers without a queue, argument tables, and one encoder for all that is not drawing. Everything is encoded by the
// encoders of Metal 3, in a command buffer of theirs that has no queue until it is committed. An address is an offset in the device's
// buffer `_everywhere`, so what those encoders take as a buffer and an offset, these pass on as they get it.
#pragma once
#import "Arguments.h"
#import "Buffer.h"
#import "CommandBuffer.h"
#import "ProgramCapture.h"
#import "Counters.h"
#import "Metal4SPI.h"
#import "Queue.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoArgumentTable : _MTL4ArgumentTable {
@public
    StageArguments _bindings;
    uint64_t _version;                                 // another one after each change
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTL4ArgumentTableDescriptor *)descriptor;
@end

// Metal.framework exports no base class for this one.
@interface AdrenoCounterHeap : _MTLObjectWithLabel <MTL4CounterHeap> {
@public
    AdrenoCounterSamples *_samples;
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                             descriptor:(MTL4CounterHeapDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
- (void)writeIn:(VkCommandBuffer)commands atIndex:(NSUInteger)index;       // outside a render pass
@end

@interface AdrenoCommandAllocator : _MTL4CommandAllocator
@end

@interface AdrenoCommandBuffer4 : _MTL4CommandBuffer {
@public
    AdrenoDevice *__unsafe_unretained _device;
    AdrenoCommandBuffer *_Nullable _work;              // from the beginning until it is committed
    uint32_t _nextBatch;                               // invocation IDs for sampled encoders
    Units _beforeCommands;                             // what a barrier waited for, but not yet for the sake of indirect arguments
}
- (void)waitFor:(MTLStages)after before:(MTLStages)before;                  // for the encoder that comes next, or its next command
- (void)waitForIndirectArguments;
@end

@interface AdrenoQueue4 : _MTL4CommandQueue
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor;
@end

// Tools may inject buffer bindings without changing the application's argument table.
struct ToolBuffers {
    uint32_t active = 0;
    MTLGPUAddress addresses[31] = {};
    void set(NSUInteger index, MTLGPUAddress address) {
        addresses[index] = address;
        if (address) active |= 1u << index;
        else active &= ~(1u << index);
    }
};

@interface AdrenoComputeEncoder4 : _MTL4ComputeCommandEncoder <MTL4ComputeCommandEncoder>
@property(nonatomic, strong, nullable) AdrenoProgramCapture *programCapture;
- (nullable instancetype)initWithCommandBuffer:(AdrenoCommandBuffer4 *)commandBuffer;
@end
@interface AdrenoRenderEncoder4 : _MTL4RenderCommandEncoder <MTL4RenderCommandEncoder>
@property(nonatomic, strong, nullable) AdrenoProgramCapture *programCapture;
- (nullable instancetype)initWithCommandBuffer:(AdrenoCommandBuffer4 *)commandBuffer
                                    descriptor:(MTL4RenderPassDescriptor *)descriptor
                                       options:(MTL4RenderEncoderOptions)options;
@end

@interface AdrenoBinaryFunction : _MTL4BinaryFunction {
@public
    id<MTLFunction> _function;
}
@end
@interface AdrenoCompiler4 : _MTL4Compiler
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTL4CompilerDescriptor *)descriptor;
@end

Units unitsOfStages(MTLStages stages);

NS_ASSUME_NONNULL_END
