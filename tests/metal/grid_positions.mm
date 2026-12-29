// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Compile as Objective-C++ with ARC. Pass a grid_positions metallib for the target platform.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace grid_positions {
enum Mode { Groups, Tail, Indirect };
struct Shape {
    MTLSize extent, local;
    Mode mode;
};

static bool check(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline, Shape test) {
    const MTLSize e = test.extent, t = test.local;
    const NSUInteger n = e.width * e.height * e.depth;
    const uint32_t grid[] = {uint32_t(e.width), uint32_t(e.height), uint32_t(e.depth), 0};
    constexpr NSUInteger guard = 16;
    const NSUInteger length = (4 * n + guard) * sizeof(uint32_t);
    id<MTLBuffer> dst = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (!dst || !pipeline || t.width * t.height * t.depth > pipeline.maxTotalThreadsPerThreadgroup) return false;
    std::memset(dst.contents, 0xff, length);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:dst offset:0 atIndex:0];
    [enc setBytes:grid length:sizeof(grid) atIndex:1];
    MTLSize groups = MTLSizeMake(e.width / t.width, e.height / t.height, e.depth / t.depth);
    if (test.mode == Indirect) {
        MTLDispatchThreadgroupsIndirectArguments args = {{uint32_t(groups.width), uint32_t(groups.height), uint32_t(groups.depth)}};
        id<MTLBuffer> buf = [device newBufferWithBytes:&args length:sizeof(args) options:MTLResourceStorageModeShared];
        if (!buf) return false;
        [enc dispatchThreadgroupsWithIndirectBuffer:buf indirectBufferOffset:0 threadsPerThreadgroup:t];
    } else if (test.mode == Tail) {
        [enc dispatchThreads:e threadsPerThreadgroup:t];
    } else {
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:t];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    auto values = static_cast<const uint32_t *>(dst.contents);
    for (NSUInteger z = 0, i = 0; z < e.depth; ++z)
        for (NSUInteger y = 0; y < e.height; ++y)
            for (NSUInteger x = 0; x < e.width; ++x, i += 4) {
                const NSUInteger lane = x % t.width | ((y % t.height) << 10) | ((z % t.depth) << 20);
                if (values[i] != x / t.width || values[i+1] != y / t.height ||
                    values[i+2] != z / t.depth || values[i+3] != lane) return false;
            }
    for (NSUInteger i = 0; i < guard; ++i)
        if (values[4*n + i] != UINT32_MAX) return false;
    return true;
}

static unsigned verify(id<MTLDevice> device, id<MTLLibrary> library) {
    id<MTLFunction> kernel = [library newFunctionWithName:@"gridPositions"];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!kernel || !queue) return UINT32_MAX;
    id<MTLComputePipelineState> shared = [device newComputePipelineStateWithFunction:kernel error:nullptr];
    if (!shared) return UINT32_MAX;
    const Shape tests[] = {
        {{128, 256, 8}, {8, 8, 1}, Groups},
        {{32, 16, 8}, {4, 2, 4}, Groups},
        {{524288, 1, 1}, {64, 1, 1}, Groups},
        {{37, 29, 5}, {8, 8, 2}, Tail},
        {{64, 8, 2}, {32, 1, 2}, Indirect},
        {{96, 56, 3}, {8, 8, 1}, Groups},
        {{131, 1, 1}, {64, 1, 1}, Tail},
        {{32, 32, 8}, {8, 4, 2}, Indirect},
    };
    unsigned mask = 0, which = 0;
    for (const auto &test : tests) @autoreleasepool {
        if (!check(device, queue, shared, test)) mask |= 1u << which;
        if (test.mode == Groups) {
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = kernel;
            desc.requiredThreadsPerThreadgroup = test.local;
            id<MTLComputePipelineState> fixed = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nullptr error:nullptr];
            if (!check(device, queue, fixed, test)) mask |= 1u << (8 + which);
        }
        ++which;
    }
    return mask;
}
}  // namespace grid_positions

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:nullptr];
        const unsigned mask = grid_positions::verify(device, library);
        std::printf("Grid positions, 8 dynamic and 4 fixed checks, failure mask %x\n", mask);
        return mask != 0;
    }
}
