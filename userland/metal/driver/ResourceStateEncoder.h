// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "CommandBuffer.h"
#import "Counters.h"

NS_ASSUME_NONNULL_BEGIN

// Gives tiles of sparse textures memory of their heap and takes it back. The CPU does that, between what the GPU did before and what it
// does after, see Segment.
@interface AdrenoResourceStateEncoder : _MTLCommandEncoder <MTLResourceStateCommandEncoder>
- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer times:(const PassTimes &)times;
@end

NS_ASSUME_NONNULL_END
