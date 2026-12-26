// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

#pragma once
#import "Metal4.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoArchive4 : _MTLObjectWithLabel <MTL4Archive>
@property (nonatomic, readonly) id<MTLDevice> owner;
@property (nullable, nonatomic, readonly) id<MTLBinaryArchive> binaryArchive;
// The two short forms share these paths with no dynamic links.
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                    dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamic
                                                                       error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                  dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamic
                                                                     error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device URL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;
@end

@interface AdrenoBinaryFunction (Archive)
- (nullable instancetype)initWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor source:(id<MTLFunction>)source;
@end

@interface AdrenoCompiler4 (Archive)
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device requiringArchive:(id<MTLBinaryArchive>)archive;
@end

@interface AdrenoSerializer4 : _MTL4PipelineDataSetSerializer
@property (nonatomic, readonly) id<MTLDevice> owner;
- (void)capturePipeline:(MTL4PipelineDescriptor *)descriptor translated:(id)translated;
- (void)captureFunction:(MTL4BinaryFunctionDescriptor *)descriptor translated:(MTLFunctionDescriptor *)function library:(id<MTLLibrary>)library;
@end

NS_ASSUME_NONNULL_END
