// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Counters.h"
#import "CommandBuffer.h"

NS_ASSUME_NONNULL_BEGIN

// Builds and copies acceleration structures.
@interface AdrenoAccelerationEncoder : _MTLCommandEncoder <MTLAccelerationStructureCommandEncoderSPI>
- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer times:(const PassTimes &)times;
@end

NS_ASSUME_NONNULL_END
