// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

// Small integral inputs keep every partial sum between -1020 and 1020.
// Even half precision can represent the exact result of every operation.
typedef void (^Progress)(unsigned test, unsigned stage, unsigned detail);
typedef struct {
    int m, k, n;
    BOOL half, matrix;
} Case;
static const Case Tests[] = {
    {4, 4, 4, NO, YES},     {4, 4, 4, NO, NO},        {7, 13, 11, NO, NO},     {32, 32, 32, NO, NO},
    {33, 65, 17, NO, NO},   {7, 13, 11, YES, NO},     {32, 32, 32, YES, NO},   {33, 65, 17, YES, NO},
    {65, 129, 127, NO, NO}, {129, 127, 131, YES, NO}, {128, 128, 128, NO, NO}, {257, 255, 257, YES, NO},
};
static int left(int i, int k) { return ((i * 17 + k * 7 + (i * k) % 13) % 5) - 2; }
static int right(int k, int j) { return ((k * 23 + j * 11 + (k * j) % 7) % 5) - 2; }

static MPSNDArray *tensor(id<MTLDevice> device, MPSDataType type, int rows, int columns, void *bytes) {
    MPSNDArrayDescriptor *shape = [MPSNDArrayDescriptor descriptorWithDataType:type shape:@[ @(rows), @(columns) ]];
    MPSNDArray *storage = [[MPSNDArray alloc] initWithDevice:device descriptor:shape];
    if (bytes)
        [storage writeBytes:bytes strideBytes:NULL];
    return storage;
}

static unsigned runOne(Case shape, id<MTLDevice> device, id<MTLCommandQueue> queue, unsigned test, Progress phase) {
    int m = shape.m, k = shape.k, n = shape.n;
    int size = shape.half ? 2 : 4;
    NSMutableData *lhs = [NSMutableData dataWithLength:m * k * size], *rhs = [NSMutableData dataWithLength:k * n * size];
    NSMutableData *out = [NSMutableData dataWithLength:m * n * size];
    memset(out.mutableBytes, 0xff, out.length);
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++) {
            if (shape.half)
                ((__fp16 *)lhs.mutableBytes)[i * k + p] = left(i, p);
            else
                ((float *)lhs.mutableBytes)[i * k + p] = left(i, p);
        }
    for (int p = 0; p < k; p++)
        for (int j = 0; j < n; j++) {
            if (shape.half)
                ((__fp16 *)rhs.mutableBytes)[p * n + j] = right(p, j);
            else
                ((float *)rhs.mutableBytes)[p * n + j] = right(p, j);
        }
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    if (!cmd)
        return 1;
    MPSNDArray *destination = nil;
    id<MTLBuffer> target = nil;
    phase(test, 1, 0);
    if (shape.matrix) {
        MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:4
                                                                          columns:4
                                                                         rowBytes:16
                                                                         dataType:MPSDataTypeFloat32];
        id<MTLBuffer> a = [device newBufferWithBytes:lhs.bytes length:lhs.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> b = [device newBufferWithBytes:rhs.bytes length:rhs.length options:MTLResourceStorageModeShared];
        target = [device newBufferWithBytes:out.bytes length:out.length options:MTLResourceStorageModeShared];
        if (!a || !b || !target)
            return 2;
        MPSMatrixMultiplication *multiply = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                                 resultRows:m
                                                                              resultColumns:n
                                                                            interiorColumns:k];
        if (!multiply)
            return 3;
        phase(test, 2, 0);
        [multiply encodeToCommandBuffer:cmd
                             leftMatrix:[[MPSMatrix alloc] initWithBuffer:a descriptor:desc]
                            rightMatrix:[[MPSMatrix alloc] initWithBuffer:b descriptor:desc]
                           resultMatrix:[[MPSMatrix alloc] initWithBuffer:target descriptor:desc]];
    } else {
        MPSDataType t = shape.half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        MPSNDArray *a = tensor(device, t, m, k, lhs.mutableBytes), *b = tensor(device, t, k, n, rhs.mutableBytes);
        destination = tensor(device, t, m, n, NULL);
        if (!a || !b || !destination)
            return 2;
        MPSNDArrayMatrixMultiplication *multiply = [[MPSNDArrayMatrixMultiplication alloc] initWithDevice:device sourceCount:2];
        if (!multiply)
            return 3;
        multiply.alpha = 1;
        multiply.beta = 0;
        phase(test, 2, 0);
        [multiply encodeToCommandBuffer:cmd sourceArrays:@[ a, b ] destinationArray:destination];
        [destination synchronizeOnCommandBuffer:cmd];
    }
    phase(test, 3, 0);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error)
        return 4;
    if (shape.matrix)
        memcpy(out.mutableBytes, target.contents, out.length);
    else
        [destination readBytes:out.mutableBytes strideBytes:NULL];
    unsigned mismatches = 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            int expected = 0;
            for (int p = 0; p < k; p++)
                expected += left(i, p) * right(p, j);
            float actual = shape.half ? ((__fp16 *)out.bytes)[i * n + j] : ((float *)out.bytes)[i * n + j];
            if (expected != actual)
                mismatches++;
        }
    phase(test, 4, mismatches);
    return mismatches ? 5 : 0;
}

unsigned runMatrix(id<MTLDevice> device, Progress phase) {
    if (!device || !MPSSupportsMTLDevice(device)) {
        phase(0, 8, 6);
        return 1;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) {
        phase(0, 8, 7);
        return 1;
    }
    unsigned failed = 0;
    for (unsigned t = 0; t < sizeof(Tests) / sizeof(Tests[0]); t++)
        @autoreleasepool {
            unsigned issue;
            @try {
                issue = runOne(Tests[t], device, queue, t + 1, phase);
            } @catch (NSException *ignored) {
                (void)ignored;
                issue = 8;
            }
            if (issue) {
                phase(t + 1, 8, issue);
                failed++;
            }
        }
    phase(0, 9, failed);
    return failed;
}

#if TARGET_OS_OSX
int main(void) {
    @autoreleasepool {
        return runMatrix(MTLCreateSystemDefaultDevice(), ^(unsigned t, unsigned phase, unsigned detail) {
                 if (!t || phase >= 4)
                     printf("MPS %u %u %u\n", t, phase, detail);
               }) != 0;
    }
}
#endif
