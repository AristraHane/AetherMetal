// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// During each sample only command creation, encoding, submission and the
// completion wait count towards CPU time. Validation follows every dispatch.
// Stage 1 is the GPU sample count, 2/3 are CPU p50/p95, 4/5 GPU p50/p95
// (nanoseconds), 8 reports a failure, 9 is the final number of failed cases.
typedef void (^Timing)(unsigned shape, unsigned stage, unsigned detail);
typedef struct {
    NSString *name;
    unsigned m, n;
    BOOL halfInput, halfOutput;
} Product;
static const Product products[] = {{@"half1x1", 1, 1, YES, YES},
                                   {@"half2x2", 2, 2, YES, YES},
                                   {@"half2x4", 2, 4, YES, YES},
                                   {@"full2x2", 2, 2, NO, NO},
                                   {@"mixed2x2", 2, 2, YES, NO}};
enum { Banks = 8, Steps = 64, Groups = 1024, Warmup = 4, Trials = 24 };
static unsigned width(BOOL half) { return half ? 2 : 4; }
static int stateValue(unsigned i, unsigned key) {
    uint32_t z = i + key * 0x3c6ef35fu;
    z = (z ^ (z >> 16)) * 0x7feb352du;
    z = (z ^ (z >> 15)) * 0x846ca68bu;
    return (int)((z ^ (z >> 16)) % 3) - 1;
}
static void fill(void *dst, NSUInteger count, BOOL half, unsigned key) {
    for (NSUInteger i = 0; i < count; i++) {
        int val = stateValue((unsigned)i, key);
        if (half)
            ((__fp16 *)dst)[i] = val;
        else
            ((float *)dst)[i] = val;
    }
}
// With ternary inputs every partial sum fits in [-513, 513] and is exact
// in both tested precisions. Eight input banks repeat across 1,024 groups.
static void expected(void *dst, Product s) {
    for (unsigned bank = 0; bank < Banks; bank++)
        for (unsigned i = 0; i < s.m; i++)
            for (unsigned j = 0; j < s.n; j++) {
                for (unsigned y = 0; y < 8; y++)
                    for (unsigned x = 0; x < 8; x++) {
                        unsigned q = 64 * ((bank * s.m + i) * s.n + j) + y * 8 + x;
                        int sum = stateValue(q, 3);
                        for (unsigned k = 0; k < Steps; k++)
                            for (unsigned t = 0; t < 8; t++) {
                                unsigned p = 64 * ((bank * Steps + k) * s.m + i) + y * 8 + t;
                                unsigned r = 64 * ((bank * Steps + k) * s.n + j) + t * 8 + x;
                                sum += stateValue(p, 1) * stateValue(r, 2);
                            }
                        if (s.halfOutput)
                            ((__fp16 *)dst)[q] = sum;
                        else
                            ((float *)dst)[q] = sum;
                    }
            }
}
static int compare(const void *lhs, const void *rhs) {
    uint64_t a = *(const uint64_t *)lhs, b = *(const uint64_t *)rhs;
    return (a > b) - (a < b);
}
static unsigned timeOne(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib, unsigned index, Timing report,
                        unsigned (^check)(void)) {
    Product s = products[index];
    id<MTLFunction> kernel = [lib newFunctionWithName:s.name];
    if (!kernel)
        return 11;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:kernel error:NULL];
    if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 32)
        return 12;
    NSUInteger elements[] = {Banks * Steps * 64 * s.m, Banks * Steps * 64 * s.n, Banks * 64 * s.m * s.n, Groups * 64 * s.m * s.n};
    id<MTLBuffer> buffers[4];
    for (unsigned j = 0; j < 4; j++) {
        BOOL half = j < 2 ? s.halfInput : s.halfOutput;
        buffers[j] = [device newBufferWithLength:elements[j] * width(half) options:MTLResourceStorageModeShared];
        if (!buffers[j] || !buffers[j].contents)
            return 13;
        if (j != 3)
            fill(buffers[j].contents, elements[j], half, j + 1);
    }
    NSMutableData *target = [NSMutableData dataWithLength:buffers[2].length];
    expected(target.mutableBytes, s);
    uint64_t cpu[Trials], gpu[Trials];
    unsigned valid = 0;
    const unsigned steps = Steps;
    for (unsigned i = 0; i < Trials + Warmup; i++)
        @autoreleasepool {
            if (check) {
                unsigned problem = check();
                if (problem)
                    return problem;
            }
            memset(buffers[3].contents, 0xff, buffers[3].length);
            dispatch_semaphore_t gate = dispatch_semaphore_create(0);
            uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encode = [cb computeCommandEncoder];
            [encode setComputePipelineState:pso];
            for (unsigned j = 0; j < 4; j++)
                [encode setBuffer:buffers[j] offset:0 atIndex:j];
            [encode setBytes:&steps length:sizeof(steps) atIndex:4];
            [encode dispatchThreadgroups:MTLSizeMake(Groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [encode endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) { dispatch_semaphore_signal(gate); }];
            [cb commit];
            if (dispatch_semaphore_wait(gate, dispatch_time(DISPATCH_TIME_NOW, 8 * NSEC_PER_SEC)))
                return 16;
            uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
            if (cb.status != MTLCommandBufferStatusCompleted || cb.error)
                return 14;
            if (elapsed == 0 || elapsed > UINT32_MAX)
                return 17;
            if (i >= Warmup) {
                cpu[i - Warmup] = elapsed;
                double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                if (cb.GPUStartTime > 0 && t >= 1 && isfinite(t) && t < UINT32_MAX)
                    gpu[valid++] = (uint64_t)llround(t);
            }
            for (unsigned first = 0; first < Groups; first += Banks)
                if (memcmp((const uint8_t *)buffers[3].contents + target.length * (first / Banks), target.bytes, target.length))
                    return 15;
        }
    qsort(cpu, Trials, sizeof(uint64_t), compare);
    qsort(gpu, valid, sizeof(uint64_t), compare);
    report(index + 1, 1, valid);
    report(index + 1, 2, (unsigned)cpu[(Trials - 1) / 2]);
    report(index + 1, 3, (unsigned)cpu[(Trials * 95 + 99) / 100 - 1]);
    if (valid == Trials) {
        report(index + 1, 4, (unsigned)gpu[(Trials - 1) / 2]);
        report(index + 1, 5, (unsigned)gpu[(Trials * 95 + 99) / 100 - 1]);
    }
    return 0;
}
unsigned runMatrixTiming(id<MTLDevice> device, NSURL *library, Timing report) {
    if (!report || !library)
        return 1;
    if (!device) {
        report(0, 8, 1);
        return 1;
    }
    id<MTLLibrary> lib = [device newLibraryWithURL:library error:NULL];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!lib || !queue) {
        report(0, 8, 2);
        return 1;
    }
    unsigned failed = 0;
    for (unsigned i = 0; i < sizeof(products) / sizeof(products[0]); i++)
        @autoreleasepool {
            report(i + 1, 0, 0);
            unsigned why = timeOne(device, queue, lib, i, report, ^unsigned {
              return NSProcessInfo.processInfo.thermalState >= NSProcessInfoThermalStateSerious ? 21 : 0;
            });
            if (why) {
                failed++;
                report(i + 1, 8, why);
                if (why == 21)
                    break;
            }
        }
    report(0, 9, failed);
    return failed;
}
#if TARGET_OS_OSX
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2)
            return 2;
        return runMatrixTiming(
                   MTLCreateSystemDefaultDevice(), [NSURL fileURLWithPath:@(argv[1])],
                   ^(unsigned test, unsigned stage, unsigned result) { printf("TILE %u %u %u\n", test, stage, result); }) != 0;
    }
}
#endif
