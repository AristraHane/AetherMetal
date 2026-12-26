// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// The base classes of Metal 4 in Metal.framework, as far as this driver uses them.
#pragma once
#import "MetalSPI.h"

NS_ASSUME_NONNULL_BEGIN

@interface _MTL4CommandAllocator : _MTLObjectWithLabel <MTL4CommandAllocator>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device;
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CommandAllocatorDescriptor *)descriptor;
- (void)_executeResetHandlers;
@end

@interface _MTL4CommandBuffer : _MTLObjectWithLabel <MTL4CommandBuffer>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device;
- (id<MTL4CommandAllocator>)commandAllocator;
@end

@interface _MTL4CommandEncoder : _MTLObjectWithLabel <MTL4CommandEncoder>
- (nullable instancetype)initWithCommandAllocator:(id<MTL4CommandAllocator>)allocator;
- (void)setCommandBuffer:(nullable id<MTL4CommandBuffer>)commandBuffer;
@end
@interface _MTL4RenderCommandEncoder : _MTL4CommandEncoder
- (void)setTileWidth:(NSUInteger)width;
- (void)setTileHeight:(NSUInteger)height;
@end
@interface _MTL4ComputeCommandEncoder : _MTL4CommandEncoder
@end

@interface _MTL4CommitFeedback : NSObject <MTL4CommitFeedback>
// Once per command buffer, in ticks of the host; the handlers are for the last one to run.
- (void)commandBufferComplete:(uint64_t)start completionTime:(uint64_t)end error:(nullable NSError *)error executeHandlers:(BOOL)execute;
@end

@interface _MTL4CommandQueue : _MTLObjectWithLabel <MTL4CommandQueue>
- (nullable instancetype)initWithDescriptor:(nullable MTL4CommandQueueDescriptor *)descriptor device:(id<MTLDevice>)device;
// Takes the feedback handlers off the command buffers; nil when nobody wants to know.
- (nullable _MTL4CommitFeedback *)preCommit:(const id<MTL4CommandBuffer> _Nonnull __unsafe_unretained *_Nonnull)commandBuffers
                                      count:(NSUInteger)count
                                    options:(nullable MTL4CommitOptions *)options;
@end

@interface _MTL4ArgumentTable : _MTLObjectWithLabel <MTL4ArgumentTable>
- (nullable instancetype)initWithDescriptor:(MTL4ArgumentTableDescriptor *)descriptor device:(id<MTLDevice>)device;
@end

@interface _MTL4Compiler : _MTLObjectWithLabel <MTL4Compiler>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CompilerDescriptor *)descriptor;
@end
@interface _MTL4CompilerTask : NSObject <MTL4CompilerTask>
- (nullable instancetype)initWithCompiler:(id<MTL4Compiler>)compiler;
@end
@interface _MTL4BinaryFunction : NSObject <MTL4BinaryFunction>
- (nullable instancetype)initWithFunctionDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor;
@end
@interface _MTL4PipelineDataSetSerializer : NSObject <MTL4PipelineDataSetSerializer>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor;
@end

NS_ASSUME_NONNULL_END
