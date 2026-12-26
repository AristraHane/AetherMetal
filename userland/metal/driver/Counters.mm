// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Counters.h"
#import "CommandBuffer.h"

#include <atomic>

@interface AdrenoCounter : NSObject <MTLCounter>
@end
@implementation AdrenoCounter
- (NSString *)name { return MTLCommonCounterTimestamp; }
@end

@implementation AdrenoCounterSet
+ (NSArray<id<MTLCounterSet>> *)all {
    static NSArray *all = @[[AdrenoCounterSet new]];
    return all;
}
- (NSString *)name { return MTLCommonCounterSetTimestamp; }
- (NSArray<id<MTLCounter>> *)counters {
    static NSArray *all = @[[AdrenoCounter new]];
    return all;
}
@end

static std::atomic<bool> sampled;                      // someone made a sample buffer: asking a descriptor for its samples allocates them

@implementation AdrenoCounterSamples {
    AdrenoDevice *_device;
    NSString *_label;
    NSUInteger _count;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLCounterSampleBufferDescriptor *)descriptor error:(NSError **)error {
    if (!(self = [super init])) return nil;
    const auto fail = [&](MTLCounterSampleBufferError code, NSString *text) -> id {
        if (error) *error = [NSError errorWithDomain:MTLCounterErrorDomain code:code userInfo:@{NSLocalizedDescriptionKey: text}];
        return nil;
    };
    _device = device;
    _label = [descriptor.label copy];
    _count = descriptor.sampleCount;
    _invalid = MTLCounterErrorValue;
    if (![(id)descriptor.counterSet isKindOfClass:AdrenoCounterSet.class] || !_count || _count > 1 << 16)
        return fail(MTLCounterSampleBufferErrorInvalid, @"no such counters, or too few or too many samples");
    const VkQueryPoolCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = uint32_t(_count),
    };
    if (vkCreateQueryPool(device->_gpu->handle, &info, nullptr, &_queries) != VK_SUCCESS)
        return fail(MTLCounterSampleBufferErrorOutOfMemory, @"out of memory for a counter sample buffer");
    vkResetQueryPool(device->_gpu->handle, _queries, 0, uint32_t(_count));
    sampled.store(true, std::memory_order_relaxed);
    return self;
}
- (void)dealloc {
    if (_queries) vkDestroyQueryPool(_device->_gpu->handle, _queries, nullptr);
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (NSUInteger)sampleCount { return _count; }

- (NSData *)resolveCounterRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location) return nil;
    NSMutableData *data = [NSMutableData dataWithLength:range.length * sizeof(MTLCounterResultTimestamp)];
    auto *times = static_cast<MTLCounterResultTimestamp *>(data.mutableBytes);
    for (NSUInteger i = 0; i < range.length; i++)
        if (vkGetQueryPoolResults(_device->_gpu->handle, _queries, uint32_t(range.location + i), 1, sizeof times[i], &times[i], sizeof times[i],
                                  VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            times[i].timestamp = _invalid;
        else
            times[i].timestamp = adreno::nanoseconds(_device->_gpu, times[i].timestamp);
    return data;
}
@end

void PassTimes::add(id<MTLCounterSampleBuffer> samples, NSUInteger index, bool start) {
    if (index < samples.sampleCount) _samples.push_back({(AdrenoCounterSamples *)samples, uint32_t(index), start});
}

template <typename Attachments> void PassTimes::readStartAndEnd(Attachments *attachments) {
    for (NSUInteger i = 0; i < 4; i++) {
        const auto one = attachments[i];
        if (!one.sampleBuffer) continue;
        add(one.sampleBuffer, one.startOfEncoderSampleIndex, true);
        add(one.sampleBuffer, one.endOfEncoderSampleIndex, false);
    }
}
void PassTimes::read(MTLComputePassDescriptor *d) { if (sampled.load(std::memory_order_relaxed)) readStartAndEnd(d.sampleBufferAttachments); }
void PassTimes::read(MTLBlitPassDescriptor *d) { if (sampled.load(std::memory_order_relaxed)) readStartAndEnd(d.sampleBufferAttachments); }
void PassTimes::read(MTLAccelerationStructurePassDescriptor *d) {
    if (sampled.load(std::memory_order_relaxed)) readStartAndEnd(d.sampleBufferAttachments);
}
void PassTimes::read(MTLResourceStatePassDescriptor *d) {
    if (sampled.load(std::memory_order_relaxed)) readStartAndEnd(d.sampleBufferAttachments);
}
void PassTimes::read(MTLRenderPassDescriptor *d) {
    if (!sampled.load(std::memory_order_relaxed)) return;
    for (NSUInteger i = 0; i < 4; i++) {
        MTLRenderPassSampleBufferAttachmentDescriptor *one = d.sampleBufferAttachments[i];
        if (!one.sampleBuffer) continue;
        add(one.sampleBuffer, one.startOfVertexSampleIndex, true);
        add(one.sampleBuffer, one.endOfVertexSampleIndex, false);
        add(one.sampleBuffer, one.startOfFragmentSampleIndex, true);
        add(one.sampleBuffer, one.endOfFragmentSampleIndex, false);
    }
}

void PassTimes::begin(AdrenoCommandBuffer *commandBuffer) {
    if (_samples.empty()) return;
    VkCommandBuffer commands = commandBuffer.commands;
    for (const Sample &one : _samples) {
        commandBuffer->_upkeep.retain((id)one.samples);
        vkCmdResetQueryPool(commands, one.samples->_queries, one.index, 1);
        if (one.start) vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, one.samples->_queries, one.index);
    }
}

void PassTimes::end(AdrenoCommandBuffer *commandBuffer) {
    if (_samples.empty()) return;
    VkCommandBuffer commands = commandBuffer.commands;
    for (const Sample &one : _samples)
        if (!one.start) vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, one.samples->_queries, one.index);
}
