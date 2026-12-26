// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's calls for pipelines with object and mesh functions. It makes an ordinary render pipeline descriptor of the client's, in which a
// mesh function stands where the vertex function would, and asks for the three functions from the last to the first.
#import "Compiler.h"
#import "Pipeline.h"

#include <algorithm>

namespace {

// What only the client's descriptor tells.
id<MTLRenderPipelineState> complete(id<MTLRenderPipelineState> state, NSUInteger payloadBytes, NSUInteger mostThreadgroups) {
    AdrenoRenderPipeline *pipeline = (AdrenoRenderPipeline *)state;
    if (!pipeline || !pipeline->_object.pipeline) return state;
    pipeline->_payloadBytes = std::max(pipeline->_payloadBytes, uint32_t(payloadBytes + 15) & ~15u);
    if (mostThreadgroups) pipeline->_mostMeshThreadgroups = mostThreadgroups;
    return state;
}

}  // namespace

@interface AdrenoDevice (MeshPipelines)
@end

@implementation AdrenoDevice (MeshPipelines)

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    return [self newRenderPipelineStateWithMeshDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                                               options:(MTLPipelineOption)options
                                                            reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                                                 error:(NSError **)error {
    id<MTLRenderPipelineState> state = [super newRenderPipelineStateWithMeshDescriptor:descriptor options:options reflection:reflection error:error];
    return complete(state, descriptor.payloadMemoryLength, descriptor.maxTotalThreadgroupsPerMeshGrid);
}
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                               completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
    const NSUInteger payloadBytes = descriptor.payloadMemoryLength, most = descriptor.maxTotalThreadgroupsPerMeshGrid;
    [super newRenderPipelineStateWithMeshDescriptor:descriptor completionHandler:^(id<MTLRenderPipelineState> state, NSError *error) {
        handler(complete(state, payloadBytes, most), error);
    }];
}
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
    const NSUInteger payloadBytes = descriptor.payloadMemoryLength, most = descriptor.maxTotalThreadgroupsPerMeshGrid;
    [super newRenderPipelineStateWithMeshDescriptor:descriptor
                                            options:options
                                  completionHandler:^(id<MTLRenderPipelineState> state, MTLRenderPipelineReflection *reflection, NSError *error) {
        handler(complete(state, payloadBytes, most), reflection, error);
    }];
}

- (void *)meshFunctionKeyWithRenderPipelineDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                              options:(NSUInteger)options
                                     nextStageVariant:(MTLFunctionVariant *)next
                                          meshKeySize:(NSUInteger *)size {
    return copyKey(meshKey(descriptor, (AdrenoFunctionVariant *)next), descriptor.meshFunction, descriptor.meshLinkedFunctions, descriptor.meshPreloadedLibraries, size);
}
- (void)freeMeshFunctionKey:(void *)key meshKeySize:(NSUInteger)size { free(key); }

- (void *)objectFunctionKeyWithRenderPipelineDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                options:(NSUInteger)options
                                       nextStageVariant:(MTLFunctionVariant *)next
                                          objectKeySize:(NSUInteger *)size {
    return copyKey(objectKey(descriptor), descriptor.objectFunction, descriptor.objectLinkedFunctions, descriptor.objectPreloadedLibraries, size);
}
- (void)freeObjectFunctionKey:(void *)key objectKeySize:(NSUInteger)size { free(key); }

- (MTLFunctionVariant *)newMeshVariantWithCompilerOutput:(dispatch_data_t)output pipelineStatisticsOutput:(dispatch_data_t)statistics {
    return [[AdrenoFunctionVariant alloc] initWithCompilerOutput:output];
}
- (MTLFunctionVariant *)newObjectVariantWithCompilerOutput:(dispatch_data_t)output pipelineStatisticsOutput:(dispatch_data_t)statistics {
    return [[AdrenoFunctionVariant alloc] initWithCompilerOutput:output];
}

- (id<MTLRenderPipelineState>)newRenderPipelineWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                objectVariant:(AdrenoFunctionVariant *)object
                                                  meshVariant:(AdrenoFunctionVariant *)mesh
                                              fragmentVariant:(AdrenoFunctionVariant *)fragment
                                                 errorMessage:(NSString *__autoreleasing *)message {
    return [[AdrenoRenderPipeline alloc] initWithDevice:self descriptor:descriptor object:object vertex:mesh fragment:fragment error:message];
}

@end
