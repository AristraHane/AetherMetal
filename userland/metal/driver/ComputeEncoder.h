// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Counters.h"
#import "CommandBuffer.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoComputeEncoder : _MTLCommandEncoder <MTLComputeCommandEncoder>
- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer dispatchType:(MTLDispatchType)type times:(const PassTimes &)times;
- (void)refuse:(SEL)method;
@end

NS_ASSUME_NONNULL_END
