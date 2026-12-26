// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Device.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoQueue : _MTLCommandQueue <MTLCommandQueueSPI>
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLCommandQueueDescriptor *)descriptor;
- (NSUInteger)getGPUPriority;
- (NSUInteger)getBackgroundGPUPriority;
- (BOOL)setGPUPriority:(NSUInteger)priority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority;
- (void)waitForValue:(uint64_t)value;                  // and finishes the command buffers up to it, unless another thread does
- (uint64_t)newestValueUsing:(AdrenoMemory *)memory;   // of an unfinished command buffer, or zero
@end

NS_ASSUME_NONNULL_END
