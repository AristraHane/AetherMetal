// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's calls for pipelines with a tile function.
#import "Compiler.h"
#import "Pipeline.h"

@interface AdrenoDevice (TilePipelines)
@end

@implementation AdrenoDevice (TilePipelines)

// Metal's base class refuses these two; a driver hands them to the compiler.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                                               options:(MTLPipelineOption)options
                                                            reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                                                 error:(NSError **)error {
    return [[self compiler] newRenderPipelineStateWithTileDescriptor:descriptor options:options reflection:reflection error:error completionHandler:nil];
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
    [[self compiler] newRenderPipelineStateWithTileDescriptor:descriptor options:options reflection:nil error:nil completionHandler:handler];
}

- (void *)tileFunctionKeyWithTilePipelineDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                            options:(NSUInteger)options
                                            keySize:(NSUInteger *)size {
    return copyKey(tileKey(descriptor), descriptor.tileFunction, descriptor.linkedFunctions, descriptor.preloadedLibraries, size);
}
- (void)freeTileFunctionKey:(void *)key keySize:(NSUInteger)size { free(key); }

- (MTLFunctionVariant *)newTileVariantWithCompilerOutput:(dispatch_data_t)output
                                pipelineStatisticsOutput:(dispatch_data_t)statistics
                                            functionType:(MTLFunctionType)type {
    return [[AdrenoFunctionVariant alloc] initWithCompilerOutput:output];
}

- (id<MTLRenderPipelineState>)newRenderPipelineWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                                      tileVariant:(AdrenoFunctionVariant *)tile
                                                     errorMessage:(NSString *__autoreleasing *)message {
    return [[AdrenoTilePipeline alloc] initWithDevice:self descriptor:descriptor tile:tile error:message];
}

@end
