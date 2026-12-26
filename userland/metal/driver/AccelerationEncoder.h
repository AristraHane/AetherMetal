// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Counters.h"
#import "CommandBuffer.h"

NS_ASSUME_NONNULL_BEGIN

// Builds and copies acceleration structures.
@interface AdrenoAccelerationEncoder : _MTLCommandEncoder <MTLAccelerationStructureCommandEncoderSPI>
- (instancetype)initWithCommandBuffer:(AdrenoCommandBuffer *)commandBuffer times:(const PassTimes &)times;
// A Metal 4 scratch range can end before the end of the buffer it is in.
- (void)build:(MTLAccelerationStructureDescriptor *)descriptor
           in:(nullable id<MTLAccelerationStructure>)target
      scratch:(id<MTLBuffer>)scratchBuffer
       offset:(NSUInteger)offset
       length:(NSUInteger)length
    refitting:(nullable id<MTLAccelerationStructure>)source
      options:(MTLAccelerationStructureRefitOptions)options __attribute__((objc_direct));
@end

NS_ASSUME_NONNULL_END
