// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Counters.h"
#import "CommandBuffer.h"
#import "ProgramCapture.h"
#import "Arguments.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoComputeEncoder : _MTLCommandEncoder <MTLComputeCommandEncoder>
@property(nonatomic, strong, nullable) AdrenoProgramCapture *programCapture;
- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer dispatchType:(MTLDispatchType)type times:(const PassTimes &)times;
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index;
- (void)refuse:(SEL)method;
- (void)dispatchThreadsAtAddress:(MTLGPUAddress)address;
- (void)takeArguments:(const StageArguments &)table;
@end

NS_ASSUME_NONNULL_END
