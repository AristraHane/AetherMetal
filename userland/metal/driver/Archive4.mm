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

// Metal stores final pipelines, but the standalone unit linked by AdrenoLinkingCompiler
// is AIR. Keep those linkable library binaries once per library, alongside an optional
// native pipeline archive. Pipeline-only files keep their original Metal format.
@protocol AdrenoLibraryData
- (NSData *)libraryDataContents;
@end

static NSData *libraryBytes(id<MTLLibrary> library) {
    if (![library respondsToSelector:@selector(libraryDataContents)]) return nil;
    NSData *data = [(id<AdrenoLibraryData>)library libraryDataContents];
    return [data isKindOfClass:NSData.class] && data.length >= 88 && !memcmp(data.bytes, "MTLB", 4) ? data : nil;
}

static NSURL *temporaryArchive() {
    return [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
}

@implementation AdrenoArchive4 {
    AdrenoCompiler4 *_compiler;
    NSDictionary<NSString *, NSArray *> *_functions;
    NSArray<NSData *> *_libraries;
    NSURL *_extracted;
}

- (void)dealloc {
    if (_extracted) [NSFileManager.defaultManager removeItemAtURL:_extracted error:nil];
}

- (BOOL)readContainer:(NSData *)bytes pipeline:(NSData **)pipeline error:(NSError **)error {
    id root = [NSPropertyListSerialization propertyListWithData:bytes options:NSPropertyListImmutable format:nil error:error];
    if (![root isKindOfClass:NSDictionary.class] || ![root[@"AdrenoMetal4"] isEqual:@1]) return NO;
    id functions = root[@"functions"], libraries = root[@"libraries"], binaries = root[@"pipelines"];
    if (![functions isKindOfClass:NSDictionary.class] || ![libraries isKindOfClass:NSArray.class] ||
        (binaries && ![binaries isKindOfClass:NSData.class])) return NO;
    for (NSData *data in libraries)
        if (![data isKindOfClass:NSData.class] || data.length < 88 || memcmp(data.bytes, "MTLB", 4)) return NO;
    for (NSArray *entry in [functions allValues]) {
        if (![entry isKindOfClass:NSArray.class] || entry.count != 3 || ![entry[0] isKindOfClass:NSString.class] ||
            ![entry[1] isKindOfClass:NSNumber.class] || ![entry[2] isKindOfClass:NSNumber.class] ||
            [entry[2] unsignedIntegerValue] >= [(NSArray *)libraries count]) return NO;
    }
    _functions = functions;
    _libraries = libraries;
    *pipeline = binaries;
    return _functions.count > 0;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device URL:(NSURL *)url error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if (!url.isFileURL) {
        if (error) *error = archiveError(MTLBinaryArchiveErrorInvalidFile, @"a binary archive requires a file URL");
        return nil;
    }
    _owner = device;
    NSData *bytes = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:error];
    if (!bytes) return nil;
    if (bytes.length >= 8 && !memcmp(bytes.bytes, "bplist00", 8)) {
        NSData *pipeline = nil;
        if (![self readContainer:bytes pipeline:&pipeline error:error]) {
            if (error) *error = archiveError(MTLBinaryArchiveErrorInvalidFile, @"invalid Adreno archive");
            return nil;
        }
        if (!pipeline) return self;
        // The framework API takes a file URL and may read lazily until the archive dies.
        _extracted = temporaryArchive();
        if (![pipeline writeToURL:_extracted options:NSDataWritingWithoutOverwriting error:error]) return nil;
        url = _extracted;
    }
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
    NSArray *entry = descriptor.name.length ? _functions[descriptor.name] : nil;
    if (entry && descriptor.options == [entry[1] unsignedIntegerValue]) {
        NSString *name = entry[0];
        NSData *bytes = _libraries[[entry[2] unsignedIntegerValue]];
        MTL4LibraryFunctionDescriptor *d = (id)descriptor.functionDescriptor;
        if (!d || ([d isKindOfClass:MTL4LibraryFunctionDescriptor.class] && d.library.device == _owner &&
                   [name isEqualToString:d.name] && [bytes isEqualToData:libraryBytes(d.library)])) {
            dispatch_data_t air = dispatch_data_create(bytes.bytes, bytes.length, nil, ^{ (void)bytes; });
            id<MTLLibrary> library = [_owner newLibraryWithData:air error:error];
            if (!library) return nil;
            id<MTLFunction> source = [library newFunctionWithName:name];
            if (source.functionType == MTLFunctionTypeVisible || source.functionType == MTLFunctionTypeIntersection) {
                AdrenoBinaryFunction *function = [[AdrenoBinaryFunction alloc] initWithDescriptor:descriptor source:source];
                if (function) return function;
            }
        }
    }
    // The system compiler can still return a cached function after a binary
    // archive miss. Never turn that into a hit on a direct archive lookup.
    if (error) *error = archiveError(MTLBinaryArchiveErrorUnexpectedElement, @"binary function not in archive");
    return nil;
}

@end

@implementation AdrenoSerializer4 {
    MTL4PipelineDataSetSerializerConfiguration _configuration;
    id<MTLBinaryArchive> _binaries;
    NSError *_captureFailure;
    NSMutableDictionary<NSString *, NSArray *> *_functions;
    NSMutableArray<NSData *> *_libraries;
    bool _hasNative;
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
        _functions = [NSMutableDictionary dictionary];
        _libraries = [NSMutableArray array];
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
        if (added) _hasNative = true;
        if (!added) _captureFailure = failure ?: archiveError(MTLBinaryArchiveErrorCompilationFailure, @"cannot archive this pipeline");
    }
}

- (void)captureFunction:(MTL4BinaryFunctionDescriptor *)descriptor translated:(MTLFunctionDescriptor *)function library:(id<MTLLibrary>)library {
    @synchronized(self) {
        if (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors)
            [super addBinaryFunctionWithDescriptor:descriptor];
        if (!_binaries || _captureFailure) return;
        NSError *failure = nil;
        if ([descriptor.functionDescriptor isKindOfClass:MTL4LibraryFunctionDescriptor.class]) {
            NSData *data = libraryBytes(library);
            if (!data) {
                _captureFailure = archiveError(MTLBinaryArchiveErrorCompilationFailure, @"library does not expose a linkable binary");
                return;
            }
            NSUInteger index = [_libraries indexOfObject:data];
            if (index == NSNotFound) {
                index = _libraries.count;
                [_libraries addObject:[data copy]];
            }
            NSString *key = descriptor.name ?: function.name;
            NSArray *value = @[function.name, @(descriptor.options), @(index)];
            if (_functions[key] && ![_functions[key] isEqual:value]) {
                _captureFailure = archiveError(MTLBinaryArchiveErrorUnexpectedElement, @"conflicting binary function names");
                return;
            }
            _functions[key] = value;
            return;
        }
        MTLFunctionDescriptor *capture = [function copy];
        capture.binaryArchives = nil;
        capture.options &= ~MTLFunctionOptionFailOnBinaryArchiveMiss;
        if (![_binaries addFunctionWithDescriptor:capture library:library error:&failure])
            _captureFailure = failure ?: archiveError(MTLBinaryArchiveErrorCompilationFailure, @"cannot archive this binary function");
        else _hasNative = true;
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

- (BOOL)writeBinariesToURL:(NSURL *)url error:(NSError **)error {
    if (!_functions.count) return [_binaries serializeToURL:url error:error];
    NSMutableDictionary *archive = [@{@"AdrenoMetal4": @1, @"functions": _functions, @"libraries": _libraries} mutableCopy];
    if (_hasNative) {
        NSURL *file = temporaryArchive();
        @try {
            if (![_binaries serializeToURL:file error:error]) return NO;
            NSData *bytes = [NSData dataWithContentsOfURL:file options:0 error:error];
            if (!bytes) return NO;
            archive[@"pipelines"] = bytes;
        } @finally {
            [NSFileManager.defaultManager removeItemAtURL:file error:nil];
        }
    }
    NSData *file = [NSPropertyListSerialization dataWithPropertyList:archive format:NSPropertyListBinaryFormat_v1_0 options:0 error:error];
    return file && [file writeToURL:url options:NSDataWritingAtomic error:error];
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
        if (!next || ![self writeBinariesToURL:url error:&failure]) {
            if (error) *error = failure ?: archiveError(MTLBinaryArchiveErrorInternalError, @"cannot write binary archive");
            return NO;
        }
        _binaries = next;
        _hasNative = false;
        [_functions removeAllObjects];
        [_libraries removeAllObjects];
        return YES;
    }
}

@end
