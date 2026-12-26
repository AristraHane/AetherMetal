// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Memory.h"

#include <vector>

NS_ASSUME_NONNULL_BEGIN

@class AdrenoCommandBuffer;

// Times of the GPU, in its own ticks: the one set of counters there is.
@interface AdrenoCounterSet : NSObject <MTLCounterSet>
+ (NSArray<id<MTLCounterSet>> *)all;
@end

@interface AdrenoCounterSamples : NSObject <MTLCounterSampleBuffer> {
@public
    VkQueryPool _queries;
    uint64_t _invalid;                                 // missing samples resolve to all ones in Metal 3 and zero in Metal 4
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                             descriptor:(MTLCounterSampleBufferDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
@end

// The samples a pass takes when it starts and when it ends. The stages of a render pass run at the same time, so all of them start and end
// with it.
class PassTimes {
public:
    void read(MTLRenderPassDescriptor *);
    void read(MTLComputePassDescriptor *);
    void read(MTLBlitPassDescriptor *);
    void read(MTLAccelerationStructurePassDescriptor *);
    void read(MTLResourceStatePassDescriptor *);
    void begin(AdrenoCommandBuffer *);
    void end(AdrenoCommandBuffer *);                   // again, when more of the pass has come
private:
    struct Sample { AdrenoCounterSamples *samples; uint32_t index; bool start; };
    void add(id<MTLCounterSampleBuffer>, NSUInteger index, bool start);
    template <typename Attachments> void readStartAndEnd(Attachments *);
    std::vector<Sample> _samples;
};

NS_ASSUME_NONNULL_END
