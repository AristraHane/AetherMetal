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
// A nil reference list selects a primitive structure. An empty array selects an empty instance structure.
- (void)archive:(id)structure references:(nullable NSArray *)references
         buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset length:(NSUInteger)length
        reading:(bool)reading __attribute__((objc_direct));
- (void)archiveInfo:(id)structure buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset
             length:(NSUInteger)length sizeOnly:(bool)sizeOnly __attribute__((objc_direct));
- (void)restoredSize:(id<MTLBuffer>)source offset:(NSUInteger)offset length:(NSUInteger)length
            toBuffer:(id<MTLBuffer>)target offset:(NSUInteger)out length:(NSUInteger)outLength __attribute__((objc_direct));
- (void)measure:(id)structure buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset length:(NSUInteger)length
        version:(NSUInteger)version __attribute__((objc_direct));
- (BOOL)writeGenericBVHStructureSizesOfAccelerationStructure:(id)structure into:(id)destination;
@end

NS_ASSUME_NONNULL_END
