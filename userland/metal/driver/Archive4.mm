// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Keep the descriptor script in Metal 4's format. The actual binaries belong to the compiler that
// produces our variants, so their keys, storage and version checks all go through MTLBinaryArchive.
#import "Archive4.h"

@interface _MTL4PipelineDataSetSerializer (Capture)
- (void)addPipelineWithDescriptor:(MTL4PipelineDescriptor *)descriptor;
- (void)addBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor;
@end

@interface MTLMeshRenderPipelineDescriptor (Archive)
// The device uses this same conversion before it hands a mesh pipeline to MTLCompiler.
- (MTLRenderPipelineDescriptor *)newRenderPipelineDescriptorWithDevice:(id<MTLDevice>)device error:(NSError **)error;
@end

static NSError *archiveError(MTLBinaryArchiveError code, NSString *reason) {
    return [NSError errorWithDomain:MTLBinaryArchiveDomain code:code userInfo:@{NSLocalizedDescriptionKey:reason}];
}

@implementation AdrenoArchive4 {
    AdrenoCompiler4 *_compiler;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device URL:(NSURL *)url error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if (!url.isFileURL) {
        if (error) *error = archiveError(MTLBinaryArchiveErrorInvalidFile, @"a binary archive requires a file URL");
        return nil;
    }
    if (![url checkResourceIsReachableAndReturnError:error]) return nil;
    MTLBinaryArchiveDescriptor *descriptor = [MTLBinaryArchiveDescriptor new];
    descriptor.url = url;
    NSError *failure = nil;
    _binaryArchive = [device newBinaryArchiveWithDescriptor:descriptor error:&failure];
    if (!_binaryArchive) {
        if (error) *error = failure ?: archiveError(MTLBinaryArchiveErrorInvalidFile, @"cannot read this binary archive");
        return nil;
    }
    _compiler = [[AdrenoCompiler4 alloc] initWithDevice:device requiringArchive:_binaryArchive];
    if (!_compiler) {
        if (error) *error = archiveError(MTLBinaryArchiveErrorInternalError, @"cannot create a compiler for this archive");
        return nil;
    }
    return self;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor error:(NSError **)error {
    return [self newComputePipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:nil error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                           dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)dynamic
                                                              error:(NSError **)error {
    NSError *failure = nil;
    id state = [_compiler newComputePipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:dynamic compilerTaskOptions:nil error:&failure];
    if (!state && error) *error = failure ?: archiveError(MTLBinaryArchiveErrorUnexpectedElement, @"compute pipeline not in archive");
    return state;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor error:(NSError **)error {
    return [self newRenderPipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                         dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)dynamic
                                                            error:(NSError **)error {
    NSError *failure = nil;
    id state = [_compiler newRenderPipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:dynamic compilerTaskOptions:nil error:&failure];
    if (!state && error) *error = failure ?: archiveError(MTLBinaryArchiveErrorUnexpectedElement, @"render pipeline not in archive");
    return state;
}
- (id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor error:(NSError **)error {
    if (error) *error = archiveError(MTLBinaryArchiveErrorUnexpectedElement, @"this archive contains linked pipelines only");
    return nil;
}

@end

@implementation AdrenoSerializer4 {
    MTL4PipelineDataSetSerializerConfiguration _configuration;
    id<MTLBinaryArchive> _binaries;
    NSError *_captureFailure;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor {
    const auto flags = descriptor.configuration;
    if (!flags || (flags & ~(MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors |
                            MTL4PipelineDataSetSerializerConfigurationCaptureBinaries))) return nil;
    // The system serializer only allocates its destination when configuration equals CaptureBinaries.
    // Use its script writer and manage the binary destination separately so both flags can be combined.
    MTL4PipelineDataSetSerializerDescriptor *script = [MTL4PipelineDataSetSerializerDescriptor new];
    script.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;
    if (!(self = [super initWithDevice:device descriptor:script])) return nil;
    _owner = device;
    _configuration = flags;
    if (flags & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) {
        _binaries = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:nil];
        if (!_binaries) return nil;
    }
    return self;
}

- (void)capturePipeline:(MTL4PipelineDescriptor *)descriptor translated:(id)translated {
    @synchronized(self) {
        if (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors)
            [super addPipelineWithDescriptor:descriptor];
        if (!_binaries || _captureFailure) return;
        NSError *failure = nil;
        BOOL added = NO;
        if ([translated isKindOfClass:MTLComputePipelineDescriptor.class]) {
            added = [_binaries addComputePipelineFunctionsWithDescriptor:translated error:&failure];
        } else if ([translated isKindOfClass:MTLTileRenderPipelineDescriptor.class]) {
            added = [_binaries addTileRenderPipelineFunctionsWithDescriptor:translated error:&failure];
        } else {
            // The generic Metal compiler rejects addMeshRenderPipelineFunctionsWithDescriptor:.
            MTLRenderPipelineDescriptor *render = translated;
            if ([translated isKindOfClass:MTLMeshRenderPipelineDescriptor.class])
                render = [translated newRenderPipelineDescriptorWithDevice:_owner error:&failure];
            if (render) added = [_binaries addRenderPipelineFunctionsWithDescriptor:render error:&failure];
        }
        if (!added) _captureFailure = failure ?: archiveError(MTLBinaryArchiveErrorCompilationFailure, @"cannot archive this pipeline");
    }
}

- (void)captureFunction:(MTL4BinaryFunctionDescriptor *)descriptor {
    @synchronized(self) {
        if (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors)
            [super addBinaryFunctionWithDescriptor:descriptor];
        // The compiler links these functions into pipelines. It has no separately compiled variant to store.
        if (_binaries && !_captureFailure)
            _captureFailure = archiveError(MTLBinaryArchiveErrorCompilationFailure, @"standalone binary functions cannot be archived");
    }
}

- (NSData *)serializeAsPipelinesScriptWithError:(NSError **)error {
    @synchronized(self) {
        if (!(_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors)) {
            if (error) *error = archiveError(MTLBinaryArchiveErrorUnexpectedElement, @"descriptor capture was not enabled");
            return nil;
        }
        NSError *failure = nil;
        NSData *script = [super serializeAsPipelinesScriptWithError:&failure];
        if (!script && error) *error = failure ?: archiveError(MTLBinaryArchiveErrorInternalError, @"cannot serialize pipeline script");
        return script;
    }
}

- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError **)error {
    @synchronized(self) {
        if (!_binaries || _captureFailure) {
            if (error) *error = _captureFailure ?: archiveError(MTLBinaryArchiveErrorUnexpectedElement, @"binary capture was not enabled");
            return NO;
        }
        if (!url.isFileURL) {
            if (error) *error = archiveError(MTLBinaryArchiveErrorInvalidFile, @"a binary archive requires a file URL");
            return NO;
        }
        NSError *failure = nil;
        id<MTLBinaryArchive> next = [_owner newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&failure];
        if (!next || ![_binaries serializeToURL:url error:&failure]) {
            if (error) *error = failure ?: archiveError(MTLBinaryArchiveErrorInternalError, @"cannot write binary archive");
            return NO;
        }
        _binaries = next;
        return YES;
    }
}

@end
