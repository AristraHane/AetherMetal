// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Arguments.h"
#import "ProgramCapture.h"
#import "RenderPass.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoRenderEncoder : _MTLCommandEncoder <MTLRenderCommandEncoder>
@property(nonatomic, strong, nullable) AdrenoProgramCapture *programCapture;
- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer descriptor:(MTLRenderPassDescriptor *)descriptor;
// An encoder for a part of a pass, with an upkeep of its own, that a parallel encoder records.
- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer pass:(RenderPass *)pass part:(PassPart *)part;
- (void)continuePassWithOptions:(MTL4RenderEncoderOptions)options;
- (void)splitForBarrier;
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index stages:(MTLRenderStages)stages;
- (void)refuse:(SEL)method;
- (void)takeArguments:(const StageArguments &)table atStages:(MTLRenderStages)stages;
// The address passed to an indexed draw in Metal 4 can denote a range shorter than the rest of the buffer.
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indices
                  indexBuffer:(AdrenoBuffer *)buffer
            indexBufferOffset:(NSUInteger)offset
            indexBufferLength:(NSUInteger)length
                instanceCount:(NSUInteger)instances
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance;
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                    indexType:(MTLIndexType)indices
                  indexBuffer:(AdrenoBuffer *)buffer
            indexBufferOffset:(NSUInteger)offset
            indexBufferLength:(NSUInteger)length
               indirectBuffer:(AdrenoBuffer *)indirect
         indirectBufferOffset:(NSUInteger)indirectOffset;
@end

NS_ASSUME_NONNULL_END
