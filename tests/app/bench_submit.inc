// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Keep bench.passes unchanged for historical comparisons. These tests time each submission separately
// and never interpret the CPU's kernelStartTime/kernelEndTime as a GPU timestamp.
enum { submitWarmup = 32, submitCount = 256, submitBytes = 256 };
typedef struct {
    double total[submitCount], encode[submitCount], setup[submitCount], commit[submitCount], wait[submitCount];
    double wake[submitCount], gpu[submitCount];
    unsigned wakes, stamps;
} SubmitTimes;

static int byTime(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void submitPercentiles(NSMutableString *v, NSString *label, double *seconds, unsigned n) {
    if (!n) { SAY(@" %@=na", label); return; }
    qsort(seconds, n, sizeof *seconds, byTime);
    SAY(@" %@=%.2f/%.2f/%.2f", label, seconds[(50*n-1)/100]*1e6, seconds[(95*n-1)/100]*1e6, seconds[(99*n-1)/100]*1e6);
}

static GTStatus submitSummary(NSMutableString *v, SubmitTimes *t) {
    SAY(@"n=%u us p50/p95/p99", submitCount);
    submitPercentiles(v, @"total", t->total, submitCount);
    submitPercentiles(v, @"encode", t->encode, submitCount);
    submitPercentiles(v, @"setup", t->setup, submitCount);
    submitPercentiles(v, @"commit", t->commit, submitCount);
    submitPercentiles(v, @"wait", t->wait, submitCount);
    if (t->wakes) submitPercentiles(v, @"wake", t->wake, t->wakes);
    submitPercentiles(v, F(@"gpu[%u]", t->stamps), t->gpu, t->stamps);
    return GT_PASS;
}

static void submitSample(SubmitTimes *t, int i, double begin, double encoded, double ready, double committed,
                         double end, double handler, double gpuStart, double gpuEnd) {
    if (i < 0) return;
    t->total[i] = end - begin;
    t->encode[i] = encoded - begin;
    t->setup[i] = ready - encoded;
    t->commit[i] = committed - ready;
    t->wait[i] = end - committed;
    if (handler > 0 && handler <= end) t->wake[t->wakes++] = end - handler;
    if (gpuStart > 0 && gpuEnd > gpuStart && isfinite(gpuEnd)) t->gpu[t->stamps++] = gpuEnd - gpuStart;
}

static void checkSubmitFill(id<MTLBuffer> buffer, uint8_t value) {
    const uint8_t *bytes = buffer.contents;
    NEED(bytes, @"missing CPU mapping");
    for (int i = 0; i < submitBytes; ++i) NEED(bytes[i] == value, @"fill at %d got %u, expected %u", i, bytes[i], value);
}

typedef enum { submitEmpty, submitReuse, submitAllocate } SubmitKind;
static GTStatus submitLatency(NSMutableString *v, SubmitKind kind, BOOL callback) {
    SubmitTimes t = {0};
    id<MTLBuffer> shared = kind == submitReuse ? gt_buf(NULL, submitBytes) : nil;
    for (int i = -submitWarmup; i < submitCount; ++i) @autoreleasepool {
        const uint8_t value = 1 + (i + submitWarmup) % 251;
        __block double handler = 0;
        const double begin = gt_now();
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        NEED(b, @"no command buffer");
        id<MTLBuffer> target = kind == submitAllocate ? gt_buf(NULL, submitBytes) : shared;
        if (target) {
            id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
            NEED(e, @"no blit encoder");
            [e fillBuffer:target range:NSMakeRange(0, submitBytes) value:value];
            [e endEncoding];
        }
        const double encoded = gt_now();
        dispatch_semaphore_t done = callback ? dispatch_semaphore_create(0) : nil;
        if (callback) [b addCompletedHandler:^(id<MTLCommandBuffer> ignored) {
            handler = gt_now();
            dispatch_semaphore_signal(done);
        }];
        const double ready = gt_now();
        [b commit];
        const double committed = gt_now();
        if (callback) {
            NEED(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no completion in 10 s");
        } else [b waitUntilCompleted];
        const double end = gt_now();
        NEED(b.status == MTLCommandBufferStatusCompleted, @"submission %d status %lu %@", i, (unsigned long)b.status, b.error);
        submitSample(&t, i, begin, encoded, ready, committed, end, handler, b.GPUStartTime, b.GPUEndTime);
        if (target) checkSubmitFill(target, value);
    }
    return submitSummary(v, &t);
}

T(submit_empty_cb) { return submitLatency(v, submitEmpty, YES); }
T(submit_empty_wait) { return submitLatency(v, submitEmpty, NO); }
T(submit_reuse_cb) { return submitLatency(v, submitReuse, YES); }
T(submit_reuse_wait) { return submitLatency(v, submitReuse, NO); }
T(submit_alloc_cb) { return submitLatency(v, submitAllocate, YES); }
T(submit_alloc_wait) { return submitLatency(v, submitAllocate, NO); }

T(submit_metal4) {
    if (@available(iOS 26, macOS 26, *)) {
        if (!gTry && !gForce && ![gDev supportsFamily:MTLGPUFamilyMetal4]) gt_skip(@"family metal4 is not claimed");
        gt_can(gDev, @selector(newMTL4CommandQueue));
        id<MTL4CommandQueue> q = [gDev newMTL4CommandQueue];
        id<MTL4CommandAllocator> allocator = [gDev newCommandAllocator];
        id<MTL4CommandBuffer> b = [gDev newCommandBuffer];
        id<MTLBuffer> target = gt_buf(NULL, submitBytes);
        NSError *error = nil;
        id<MTLResidencySet> set = [gDev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        NEED(q && allocator && b && set, @"no Metal 4 submission resources %@", error);
        [set addAllocation:target];
        [set commit];
        [q addResidencySet:set];
        SubmitTimes t = {0};
        for (int i = -submitWarmup; i < submitCount; ++i) @autoreleasepool {
            const uint8_t value = 1 + (i + submitWarmup) % 251;
            __block double handler = 0, start = 0, finish = 0;
            __block NSError *failure = nil;
            const double begin = gt_now();
            [allocator reset];
            [b beginCommandBufferWithAllocator:allocator];
            id<MTL4ComputeCommandEncoder> e = [b computeCommandEncoder];
            NEED(e, @"no Metal 4 encoder");
            [e fillBuffer:target range:NSMakeRange(0, submitBytes) value:value];
            [e endEncoding];
            [b endCommandBuffer];
            const double encoded = gt_now();
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            MTL4CommitOptions *options = [MTL4CommitOptions new];
            [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                handler = gt_now();
                failure = feedback.error;
                start = feedback.GPUStartTime;
                finish = feedback.GPUEndTime;
                dispatch_semaphore_signal(done);
            }];
            const double ready = gt_now();
            [q commit:&b count:1 options:options];
            const double committed = gt_now();
            NEED(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no feedback in 10 s");
            const double end = gt_now();
            NEED(!failure, @"submission %d %@", i, failure);
            submitSample(&t, i, begin, encoded, ready, committed, end, handler, start, finish);
            checkSubmitFill(target, value);
        }
        return submitSummary(v, &t);
    }
    gt_skip(@"Metal 4 needs OS 26");
}
