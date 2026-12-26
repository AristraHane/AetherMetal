// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "CommandBuffer.h"

NS_ASSUME_NONNULL_BEGIN

// The encoder owns one list of program ranges for each draw or dispatch. Only sampled encoders allocate it.
@interface AdrenoProgramCapture : NSObject
- (nullable instancetype)initWithBatchOffset:(uint32_t)first;
- (void)beginInvocation;
- (void)recordPipeline:(VkPipeline)pipeline computeType:(nullable NSString *)type;
- (id)table;
- (BOOL)batchRangeMin:(uint32_t *_Nullable)first max:(uint32_t *_Nullable)last;
@property(nonatomic, readonly) uint32_t offset;
@end

NS_ASSUME_NONNULL_END
