// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Resolve the functions in a Metal 4 descriptor before handing the pipeline to Metal's existing compiler.
#import "Metal4.h"
#import "Archive4.h"
#import "FunctionTables.h"
#import "Pipeline.h"

// Metal exposes these on its mesh descriptor only internally.
@interface MTLMeshRenderPipelineDescriptor (AdrenoLinking)
@property (nonatomic, copy) NSArray<id<MTLDynamicLibrary>> *objectPreloadedLibraries, *meshPreloadedLibraries, *fragmentPreloadedLibraries;
@property (nonatomic) BOOL supportAddingObjectBinaryFunctions, supportAddingMeshBinaryFunctions, supportAddingFragmentBinaryFunctions;
@property (nonatomic) NSUInteger maxObjectCallStackDepth, maxMeshCallStackDepth, maxFragmentCallStackDepth;
@end

@interface AdrenoBinaryFunction ()
@property (nonatomic) BOOL pipelineIndependent;
@property (nonatomic, copy) NSString *binaryName;
@end

@implementation AdrenoBinaryFunction
- (instancetype)initWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor source:(id<MTLFunction>)source {
    if (!(self = [super initWithFunctionDescriptor:descriptor])) return nil;
    _function = source;
    _binaryName = [descriptor.name ?: source.name copy];
    _pipelineIndependent = (descriptor.options & MTL4BinaryFunctionOptionPipelineIndependent) != 0;
    return self;
}
- (NSString *)name { return _binaryName; }
- (MTLFunctionType)functionType { return _function.functionType; }
- (NSUInteger)hash { return _function.hash; }
- (BOOL)isEqual:(id)other { return other == self; }
- (id)copyWithZone:(NSZone *)zone { return self; }
@end

@implementation AdrenoDevice (BinaryFunctions)
- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function {
    AdrenoBinaryFunction *binary = (AdrenoBinaryFunction *)function;
    if (![binary isKindOfClass:AdrenoBinaryFunction.class] || !binary.pipelineIndependent || binary->_function.device != self) return nil;
    return [[AdrenoFunctionHandle alloc] initWithFunction:binary->_function device:self];
}
@end

static id invalid(NSError **error, NSString *reason) {
    if (error) *error = driverError(reason);
    return nil;
}

NSArray<id<MTLFunction>> *binarySources(NSArray<id<MTL4BinaryFunction>> *functions, NSError **error) {
    NSMutableArray *sources = [NSMutableArray arrayWithCapacity:functions.count];
    for (AdrenoBinaryFunction *binary in functions) {
        if (![binary isKindOfClass:AdrenoBinaryFunction.class] || !binary->_function) return invalid(error, @"unknown binary function");
        [sources addObject:binary->_function];
    }
    return sources;
}

namespace {

using Functions = NSArray<id<MTLFunction>>;
using Archives = NSArray<id<MTLBinaryArchive>>;
using StageLinks = MTL4PipelineStageDynamicLinkingDescriptor;

id<MTLFunction> resolve(id<MTLDevice> device, MTL4FunctionDescriptor *descriptor, NSError **error);

Functions *resolveAll(id<MTLDevice> device, NSArray<MTL4FunctionDescriptor *> *descriptors, NSError **error) {
    NSMutableArray *functions = [NSMutableArray arrayWithCapacity:descriptors.count];
    for (MTL4FunctionDescriptor *descriptor in descriptors) {
        id<MTLFunction> function = resolve(device, descriptor, error);
        if (!function) return nil;
        [functions addObject:function];
    }
    return functions;
}

id<MTLLibrary> resolveLibrary(id<MTLDevice> device, MTL4FunctionDescriptor *descriptor, MTLFunctionDescriptor *function, NSError **error) {
    MTL4SpecializedFunctionDescriptor *specialization = nil;
    if ([descriptor isKindOfClass:MTL4SpecializedFunctionDescriptor.class]) {
        specialization = (MTL4SpecializedFunctionDescriptor *)descriptor;
        descriptor = specialization.functionDescriptor;
    }
    id<MTLLibrary> library;
    NSString *name;
    if ([descriptor isKindOfClass:MTL4LibraryFunctionDescriptor.class]) {
        MTL4LibraryFunctionDescriptor *entry = (MTL4LibraryFunctionDescriptor *)descriptor;
        library = entry.library;
        name = entry.name;
    } else if ([descriptor isKindOfClass:MTL4StitchedFunctionDescriptor.class]) {
        MTL4StitchedFunctionDescriptor *entry = (MTL4StitchedFunctionDescriptor *)descriptor;
        if (!entry.functionGraph) return invalid(error, @"missing stitching graph");
        Functions *functions = resolveAll(device, entry.functionDescriptors, error);
        if (!functions) return nil;
        MTLStitchedLibraryDescriptor *stitched = [MTLStitchedLibraryDescriptor new];
        stitched.functions = functions;
        stitched.functionGraphs = @[entry.functionGraph];
        library = [device newLibraryWithStitchedDescriptor:stitched error:error];
        if (!library) return nil;
        name = entry.functionGraph.functionName;
    } else return invalid(error, @"missing or unknown function descriptor");

    if (library.device != device || !name.length) return invalid(error, @"missing function name or library on this device");
    function.name = name;
    function.specializedName = specialization.specializedName;
    function.constantValues = specialization.constantValues;
    return library;
}

id<MTLFunction> resolve(id<MTLDevice> device, MTL4FunctionDescriptor *descriptor, NSError **error) {
    MTLFunctionDescriptor *function = [MTLFunctionDescriptor new];
    id<MTLLibrary> library = resolveLibrary(device, descriptor, function, error);
    if (!library) return nil;
    if ([descriptor isKindOfClass:MTL4SpecializedFunctionDescriptor.class])
        return [library newFunctionWithDescriptor:function error:error];
    return [library newFunctionWithName:function.name] ?: invalid(error, [NSString stringWithFormat:@"no function named %@ in library", function.name]);
}

MTLLinkedFunctions *linkStage(id<MTLDevice> device, MTL4StaticLinkingDescriptor *link, StageLinks *dynamic, NSError **error) {
    MTLLinkedFunctions *linked = [MTLLinkedFunctions new];
    if (link.functionDescriptors.count) {
        linked.functions = resolveAll(device, link.functionDescriptors, error);
        if (!linked.functions) return nil;
    }
    if (link.privateFunctionDescriptors.count) {
        linked.privateFunctions = resolveAll(device, link.privateFunctionDescriptors, error);
        if (!linked.privateFunctions) return nil;
    }
    if (link.groups.count) {
        NSMutableDictionary *groups = [NSMutableDictionary dictionary];
        for (NSString *name in link.groups) {
            Functions *group = resolveAll(device, link.groups[name], error);
            if (!group) return nil;
            groups[name] = group;
        }
        linked.groups = groups;
    }
    if (dynamic.binaryLinkedFunctions.count) {
        Functions *sources = binarySources(dynamic.binaryLinkedFunctions, error);
        if (!sources) return nil;
        for (id<MTLFunction> source in sources)
            if (source.device != device) return invalid(error, @"binary function from another device");
        linked.binaryFunctions = sources;               // AdrenoLinkingCompiler links their AIR
    }
    return linked;
}

// The Metal 3 blend tables only take concrete values. Resolve deferred fields to their documented defaults when
// building the base pipeline, keeping the original descriptor intact for a later specialization.
using Color4 = MTL4RenderPipelineColorAttachmentDescriptor;

bool specializeColor(Color4 *color, Color4 *values) {
    bool changed = false;
    auto select = [&](auto current, auto replacement, auto deferred, auto fallback) {
        if (current != deferred) return current;
        changed = true;
        return !values || replacement == deferred ? fallback : replacement;
    };
    color.pixelFormat = select(color.pixelFormat, values.pixelFormat, MTLPixelFormatUnspecialized, MTLPixelFormatInvalid);
    color.blendingState = select(color.blendingState, values.blendingState, MTL4BlendStateUnspecialized, MTL4BlendStateDisabled);
    color.sourceRGBBlendFactor = select(color.sourceRGBBlendFactor, values.sourceRGBBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorOne);
    color.sourceAlphaBlendFactor = select(color.sourceAlphaBlendFactor, values.sourceAlphaBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorOne);
    color.destinationRGBBlendFactor = select(color.destinationRGBBlendFactor, values.destinationRGBBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorZero);
    color.destinationAlphaBlendFactor = select(color.destinationAlphaBlendFactor, values.destinationAlphaBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorZero);
    color.rgbBlendOperation = select(color.rgbBlendOperation, values.rgbBlendOperation, MTLBlendOperationUnspecialized, MTLBlendOperationAdd);
    color.alphaBlendOperation = select(color.alphaBlendOperation, values.alphaBlendOperation, MTLBlendOperationUnspecialized, MTLBlendOperationAdd);
    color.writeMask = select(color.writeMask, values.writeMask, MTLColorWriteMaskUnspecialized, MTLColorWriteMaskAll);
    return changed;
}

template <typename Source, typename Target>
bool rasterization(id<MTLDevice> device, Source *source, Target *target, StageLinks *fragment, NSError **error) {
    if (source.fragmentFunctionDescriptor) {
        target.fragmentFunction = resolve(device, source.fragmentFunctionDescriptor, error);
        if (!target.fragmentFunction) return false;
    }
    MTLLinkedFunctions *linked = linkStage(device, source.fragmentStaticLinkingDescriptor, fragment, error);
    if (!linked) return false;
    target.fragmentLinkedFunctions = linked;
    target.supportAddingFragmentBinaryFunctions = source.supportFragmentBinaryLinking;
    if (fragment) {
        target.fragmentPreloadedLibraries = fragment.preloadedLibraries;
        target.maxFragmentCallStackDepth = fragment.maxCallStackDepth;
    }
    if (source.label) target.label = source.label;
    target.shaderValidation = source.options.shaderValidation;
    target.rasterSampleCount = source.rasterSampleCount;
    target.alphaToCoverageEnabled = source.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled;
    target.alphaToOneEnabled = source.alphaToOneState == MTL4AlphaToOneStateEnabled;
    target.rasterizationEnabled = source.rasterizationEnabled;
    target.maxVertexAmplificationCount = source.maxVertexAmplificationCount;
    target.supportIndirectCommandBuffers = source.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled;
    for (NSUInteger i = 0; i < 8; i++) {
        Color4 *from = [source.colorAttachments[i] copy];
        specializeColor(from, nil);
        MTLRenderPipelineColorAttachmentDescriptor *to = target.colorAttachments[i];
        to.pixelFormat = from.pixelFormat;
        to.blendingEnabled = from.blendingState == MTL4BlendStateEnabled;
        to.sourceRGBBlendFactor = from.sourceRGBBlendFactor;
        to.destinationRGBBlendFactor = from.destinationRGBBlendFactor;
        to.rgbBlendOperation = from.rgbBlendOperation;
        to.sourceAlphaBlendFactor = from.sourceAlphaBlendFactor;
        to.destinationAlphaBlendFactor = from.destinationAlphaBlendFactor;
        to.alphaBlendOperation = from.alphaBlendOperation;
        to.writeMask = from.writeMask;
    }
    return true;
}

MTLPipelineOption reflectionOptions(MTL4PipelineDescriptor *descriptor) {
    MTLPipelineOption options = MTLPipelineOptionNone;
    if (descriptor.options.shaderReflection & MTL4ShaderReflectionBindingInfo) options |= MTLPipelineOptionBindingInfo;
    if (descriptor.options.shaderReflection & MTL4ShaderReflectionBufferTypeInfo) options |= MTLPipelineOptionBufferTypeInfo;
    return options;
}

id<MTLRenderPipelineState> tilePipeline(id<MTLDevice> device, MTL4TileRenderPipelineDescriptor *source, StageLinks *dynamic,
                                       Archives *archives, MTLPipelineOption options, AdrenoSerializer4 *serializer, NSError **error) {
    MTLTileRenderPipelineDescriptor *tile = [MTLTileRenderPipelineDescriptor new];
    id<MTLFunction> function = resolve(device, source.tileFunctionDescriptor, error);
    if (!function) return nil;
    tile.tileFunction = function;
    MTLLinkedFunctions *linked = linkStage(device, source.staticLinkingDescriptor, dynamic, error);
    if (!linked) return nil;
    tile.linkedFunctions = linked;
    tile.supportAddingBinaryFunctions = source.supportBinaryLinking;
    if (dynamic) {
        tile.preloadedLibraries = dynamic.preloadedLibraries;
        tile.maxCallStackDepth = dynamic.maxCallStackDepth;
    }
    if (source.label) tile.label = source.label;
    tile.shaderValidation = source.options.shaderValidation;
    tile.rasterSampleCount = source.rasterSampleCount;
    tile.threadgroupSizeMatchesTileSize = source.threadgroupSizeMatchesTileSize;
    tile.maxTotalThreadsPerThreadgroup = source.maxTotalThreadsPerThreadgroup;
    tile.requiredThreadsPerThreadgroup = source.requiredThreadsPerThreadgroup;
    for (NSUInteger i = 0; i < 8; i++) {
        MTLPixelFormat format = source.colorAttachments[i].pixelFormat;
        tile.colorAttachments[i].pixelFormat = format == MTLPixelFormatUnspecialized ? MTLPixelFormatInvalid : format;
    }
    if (archives.count) tile.binaryArchives = archives;
    MTLRenderPipelineReflection *reflection = nil;
    AdrenoTilePipeline *pipeline = (id)[device newRenderPipelineStateWithTileDescriptor:tile options:options
                                                                           reflection:options ? &reflection : nil error:error];
    if (pipeline) {
        pipeline->_reflection4 = reflection;
        pipeline->_descriptor4 = [source copy];
        [serializer capturePipeline:source translated:tile];
        pipeline->_linking4 = [dynamic copy];
    }
    return pipeline;
}

}  // namespace

// A task owns its inputs until the callback returns. Waiting includes that callback, except when called by the callback itself.
@interface AdrenoCompiler4 ()
- (uint64_t)generation;
@end

@interface AdrenoCompilerTask : _MTL4CompilerTask
- (void)schedule:(id (^)(NSError **))compile completion:(void (^)(id, NSError *))handler;
@end

@implementation AdrenoCompilerTask {
    dispatch_group_t _group;
    std::atomic<MTL4CompilerTaskStatus> _state;
}

static thread_local AdrenoCompilerTask *__unsafe_unretained currentTask;

- (void)schedule:(id (^)(NSError **))compile completion:(void (^)(id, NSError *))handler {
    _group = dispatch_group_create();
    _state = MTL4CompilerTaskStatusScheduled;
    dispatch_group_async(_group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            self->_state = MTL4CompilerTaskStatusCompiling;
            NSError *error = nil;
            id result = compile(&error);
            self->_state = MTL4CompilerTaskStatusFinished;
            AdrenoCompilerTask *previous = currentTask;
            currentTask = self;
            handler(result, error);
            currentTask = previous;
        }
    });
}
- (MTL4CompilerTaskStatus)status { return _state.load(); }
- (void)waitUntilCompleted {
    if (currentTask != self) dispatch_group_wait(_group, DISPATCH_TIME_FOREVER);
}
@end

static id<MTL4CompilerTask> schedule(id<MTL4Compiler> compiler, id (^compile)(NSError **), void (^handler)(id, NSError *)) {
    AdrenoCompilerTask *task = [[AdrenoCompilerTask alloc] initWithCompiler:compiler];
    AdrenoCompiler4 *owner = (AdrenoCompiler4 *)compiler;
    const uint64_t generation = owner.generation;
    [task schedule:^id(NSError **error) {
        if (generation != owner.generation) return invalid(error, @"compilation cancelled");
        id result = compile(error);
        return generation == owner.generation ? result : invalid(error, @"compilation cancelled");
    } completion:handler];
    return task;
}

@implementation AdrenoCompiler4 {
    std::atomic<uint64_t> _generation;
    id<MTLBinaryArchive> _requiredArchive;   // only for direct MTL4Archive lookups
    AdrenoSerializer4 *_serializer;
}

// Let the compiler finish any call it already entered, but discard its result and complete the task with an error.
- (uint64_t)generation { return _generation.load(); }
- (void)cancel { ++_generation; }

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTL4CompilerDescriptor *)descriptor {
    AdrenoSerializer4 *serializer = (id)descriptor.pipelineDataSetSerializer;
    if (serializer && (![serializer isKindOfClass:AdrenoSerializer4.class] || serializer.owner != device)) return nil;
    if (!(self = [super initWithDevice:device descriptor:descriptor])) return nil;
    if (descriptor.label) [self setLabel:descriptor.label];
    _serializer = serializer;
    return self;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device requiringArchive:(id<MTLBinaryArchive>)archive {
    if ((self = [self initWithDevice:device descriptor:[MTL4CompilerDescriptor new]])) _requiredArchive = archive;
    return self;
}

// An ordinary compiler searches in caller order and may compile on a miss. The archive API must never do so.
- (Archives *)archivesForTask:(MTL4CompilerTaskOptions *)task error:(NSError **)error {
    if (_requiredArchive) return @[_requiredArchive];
    if (!task.lookupArchives.count) return @[];
    NSMutableArray *archives = [NSMutableArray arrayWithCapacity:task.lookupArchives.count];
    for (AdrenoArchive4 *archive in task.lookupArchives) {
        if (![archive isKindOfClass:AdrenoArchive4.class] || archive.owner != self.device)
            return invalid(error, @"lookup archive from another device");
        if (archive.binaryArchive) [archives addObject:archive.binaryArchive];
    }
    return archives;
}

- (id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor error:(NSError **)error {
    if (!descriptor.source) return invalid(error, @"no source for the library");
    id<MTLLibrary> library = [self.device newLibraryWithSource:descriptor.source options:descriptor.options error:error];
    if (descriptor.name) library.label = descriptor.name;
    return library;
}
- (id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError **)error {
    return [self.device newDynamicLibrary:library error:error];
}
- (id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError **)error {
    return [self.device newDynamicLibraryWithURL:url error:error];
}

- (id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                     compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                                   error:(NSError **)error {
    Archives *archives = [self archivesForTask:options error:error];
    if (!archives) return nil;
    MTLFunctionDescriptor *function = [MTLFunctionDescriptor new];
    id<MTLLibrary> library = resolveLibrary(self.device, descriptor.functionDescriptor, function, error);
    if (!library) return nil;
    function.options = MTLFunctionOptionCompileToBinary;
    if (descriptor.options & MTL4BinaryFunctionOptionPipelineIndependent) function.options |= MTLFunctionOptionPipelineIndependent;
    for (AdrenoArchive4 *archive in options.lookupArchives) {
        id<MTL4BinaryFunction> hit = [archive newBinaryFunctionWithDescriptor:descriptor error:nil];
        if (hit) {
            [_serializer captureFunction:descriptor translated:function library:library];
            return hit;
        }
    }
    id<MTLFunction> source = [library newFunctionWithDescriptor:function error:error];
    if (!source) return nil;
    if (source.functionType != MTLFunctionTypeVisible && source.functionType != MTLFunctionTypeIntersection)
        return invalid(error, @"only visible and intersection functions can be linked as binary functions");
    AdrenoBinaryFunction *binary = [[AdrenoBinaryFunction alloc] initWithDescriptor:descriptor source:source];
    if (!binary) return invalid(error, @"could not create a binary function");
    [_serializer captureFunction:descriptor translated:function library:library];
    return binary;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                                              error:(NSError **)error {
    return [self newComputePipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:nil compilerTaskOptions:options error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                           dynamicLinkingDescriptor:(StageLinks *)dynamic
                                                compilerTaskOptions:(MTL4CompilerTaskOptions *)taskOptions
                                                              error:(NSError **)error {
    id<MTLDevice> device = self.device;
    Archives *archives = [self archivesForTask:taskOptions error:error];
    if (!archives) return nil;
    MTLComputePipelineDescriptor *kernel = [MTLComputePipelineDescriptor new];
    if (archives.count) kernel.binaryArchives = archives;
    kernel.computeFunction = resolve(device, descriptor.computeFunctionDescriptor, error);
    if (!kernel.computeFunction) return nil;
    MTLLinkedFunctions *linked = linkStage(device, descriptor.staticLinkingDescriptor, dynamic, error);
    if (!linked) return nil;
    kernel.linkedFunctions = linked;
    kernel.supportAddingBinaryFunctions = descriptor.supportBinaryLinking;
    if (dynamic) {
        kernel.preloadedLibraries = dynamic.preloadedLibraries;
        kernel.maxCallStackDepth = dynamic.maxCallStackDepth;
    }
    if (descriptor.label) kernel.label = descriptor.label;
    kernel.shaderValidation = descriptor.options.shaderValidation;
    kernel.maxTotalThreadsPerThreadgroup = descriptor.maxTotalThreadsPerThreadgroup;
    kernel.requiredThreadsPerThreadgroup = descriptor.requiredThreadsPerThreadgroup;
    kernel.threadGroupSizeIsMultipleOfThreadExecutionWidth = descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    kernel.supportIndirectCommandBuffers = descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled;
    if ([descriptor respondsToSelector:@selector(forwardProgressUsage)] && [kernel respondsToSelector:@selector(setForwardProgressUsage:)]) {
        kernel.forwardProgressUsage = descriptor.forwardProgressUsage;
        kernel.contentionRelief = descriptor.contentionRelief;
        kernel.optimizeForPersistentKernel = descriptor.optimizeForPersistentKernel;
    }
    MTLPipelineOption options = reflectionOptions(descriptor);
    if (_requiredArchive) options |= MTLPipelineOptionFailOnBinaryArchiveMiss;
    MTLComputePipelineReflection *reflection = nil;
    AdrenoComputePipeline *pipeline = (id)[device newComputePipelineStateWithDescriptor:kernel options:options
                                                                            reflection:options ? &reflection : nil error:error];
    if (pipeline) {
        [_serializer capturePipeline:descriptor translated:kernel];
        pipeline->_reflection4 = reflection;
        pipeline->_descriptor4 = [descriptor copy];
        pipeline->_linking4 = [dynamic copy];
    }
    return pipeline;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                              compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                                            error:(NSError **)error {
    return [self newRenderPipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:nil compilerTaskOptions:options error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                         dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)dynamic
                                              compilerTaskOptions:(MTL4CompilerTaskOptions *)taskOptions
                                                            error:(NSError **)error {
    id<MTLDevice> device = self.device;
    MTLPipelineOption options = reflectionOptions(descriptor);
    if (_requiredArchive) options |= MTLPipelineOptionFailOnBinaryArchiveMiss;
    MTLRenderPipelineReflection *reflection = nil;
    Archives *archives = [self archivesForTask:taskOptions error:error];
    if (!archives) return nil;
    AdrenoRenderPipeline *pipeline;
    if ([descriptor isKindOfClass:MTL4RenderPipelineDescriptor.class]) {
        MTL4RenderPipelineDescriptor *source = (MTL4RenderPipelineDescriptor *)descriptor;
        MTLRenderPipelineDescriptor *render = [MTLRenderPipelineDescriptor new];
        render.vertexFunction = resolve(device, source.vertexFunctionDescriptor, error);
        if (!render.vertexFunction) return nil;
        render.vertexDescriptor = source.vertexDescriptor;
        render.inputPrimitiveTopology = source.inputPrimitiveTopology;
        StageLinks *vertex = dynamic.vertexLinkingDescriptor;
        MTLLinkedFunctions *linked = linkStage(device, source.vertexStaticLinkingDescriptor, vertex, error);
        if (!linked) return nil;
        render.vertexLinkedFunctions = linked;
        render.supportAddingVertexBinaryFunctions = source.supportVertexBinaryLinking;
        if (vertex) {
            render.vertexPreloadedLibraries = vertex.preloadedLibraries;
            render.maxVertexCallStackDepth = vertex.maxCallStackDepth;
        }
        if (!rasterization(device, source, render, dynamic.fragmentLinkingDescriptor, error)) return nil;
        if (archives.count) render.binaryArchives = archives;
        pipeline = (id)[device newRenderPipelineStateWithDescriptor:render options:options reflection:options ? &reflection : nil error:error];
        if (pipeline) [_serializer capturePipeline:descriptor translated:render];
    } else if ([descriptor isKindOfClass:MTL4MeshRenderPipelineDescriptor.class]) {
        MTL4MeshRenderPipelineDescriptor *source = (MTL4MeshRenderPipelineDescriptor *)descriptor;
        MTLMeshRenderPipelineDescriptor *mesh = [MTLMeshRenderPipelineDescriptor new];
        if (source.objectFunctionDescriptor) {
            mesh.objectFunction = resolve(device, source.objectFunctionDescriptor, error);
            if (!mesh.objectFunction) return nil;
        }
        mesh.meshFunction = resolve(device, source.meshFunctionDescriptor, error);
        if (!mesh.meshFunction) return nil;
        StageLinks *object = dynamic.objectLinkingDescriptor, *stage = dynamic.meshLinkingDescriptor;
        MTLLinkedFunctions *objects = linkStage(device, source.objectStaticLinkingDescriptor, object, error);
        if (!objects) return nil;
        MTLLinkedFunctions *meshes = linkStage(device, source.meshStaticLinkingDescriptor, stage, error);
        if (!meshes) return nil;
        mesh.objectLinkedFunctions = objects;
        mesh.meshLinkedFunctions = meshes;
        mesh.supportAddingObjectBinaryFunctions = source.supportObjectBinaryLinking;
        mesh.supportAddingMeshBinaryFunctions = source.supportMeshBinaryLinking;
        if (object) {
            mesh.objectPreloadedLibraries = object.preloadedLibraries;
            mesh.maxObjectCallStackDepth = object.maxCallStackDepth;
        }
        if (stage) {
            mesh.meshPreloadedLibraries = stage.preloadedLibraries;
            mesh.maxMeshCallStackDepth = stage.maxCallStackDepth;
        }
        mesh.maxTotalThreadsPerObjectThreadgroup = source.maxTotalThreadsPerObjectThreadgroup;
        mesh.maxTotalThreadsPerMeshThreadgroup = source.maxTotalThreadsPerMeshThreadgroup;
        mesh.requiredThreadsPerObjectThreadgroup = source.requiredThreadsPerObjectThreadgroup;
        mesh.requiredThreadsPerMeshThreadgroup = source.requiredThreadsPerMeshThreadgroup;
        mesh.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = source.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth;
        mesh.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = source.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth;
        mesh.payloadMemoryLength = source.payloadMemoryLength;
        mesh.maxTotalThreadgroupsPerMeshGrid = source.maxTotalThreadgroupsPerMeshGrid;
        if (!rasterization(device, source, mesh, dynamic.fragmentLinkingDescriptor, error)) return nil;
        if (archives.count) mesh.binaryArchives = archives;
        pipeline = (id)[device newRenderPipelineStateWithMeshDescriptor:mesh options:options reflection:options ? &reflection : nil error:error];
        if (pipeline) [_serializer capturePipeline:descriptor translated:mesh];
    } else if ([descriptor isKindOfClass:MTL4TileRenderPipelineDescriptor.class]) {
        return tilePipeline(device, (MTL4TileRenderPipelineDescriptor *)descriptor, dynamic.tileLinkingDescriptor,
                            archives, options, _serializer, error);
    } else return invalid(error, @"unknown render pipeline descriptor");
    if (pipeline) {
        pipeline->_inheritsColorMap = [(MTL4RenderPipelineDescriptor *)descriptor colorAttachmentMappingState] ==
                                      MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
        pipeline->_reflection4 = reflection;
        pipeline->_descriptor4 = [descriptor copy];
        pipeline->_linking4 = [dynamic copy];
    }
    return pipeline;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                        pipeline:(id<MTLRenderPipelineState>)pipeline
                                                                           error:(NSError **)error {
    if ([pipeline isKindOfClass:AdrenoTilePipeline.class] && pipeline.device == self.device &&
        [descriptor isKindOfClass:MTL4TileRenderPipelineDescriptor.class]) {
        AdrenoTilePipeline *base = (AdrenoTilePipeline *)pipeline;
        MTL4TileRenderPipelineDescriptor *copy = [base->_descriptor4 copy];
        MTL4TileRenderPipelineDescriptor *values = (MTL4TileRenderPipelineDescriptor *)descriptor;
        bool changed = false;
        for (NSUInteger i = 0; i < 8; i++) {
            if (copy.colorAttachments[i].pixelFormat != MTLPixelFormatUnspecialized) continue;
            MTLPixelFormat format = values.colorAttachments[i].pixelFormat;
            copy.colorAttachments[i].pixelFormat = format == MTLPixelFormatUnspecialized ? MTLPixelFormatInvalid : format;
            changed = true;
        }
        if (!changed) return invalid(error, @"the tile pipeline has no unspecialized state");
        return tilePipeline(self.device, copy, base->_linking4, nil, reflectionOptions(copy), _serializer, error);
    }
    AdrenoRenderPipeline *base = (AdrenoRenderPipeline *)pipeline;
    if (![base isKindOfClass:AdrenoRenderPipeline.class] || base.device != self.device || !base->_descriptor4 ||
        ![descriptor isKindOfClass:base->_descriptor4.class])
        return invalid(error, @"the pipeline and specialization descriptor do not match");
    // Both render and mesh descriptors have this same array. Leave every fixed property of the base intact.
    MTL4PipelineDescriptor *copy = [base->_descriptor4 copy];
    MTL4RenderPipelineColorAttachmentDescriptorArray *colors = [(MTL4RenderPipelineDescriptor *)copy colorAttachments];
    MTL4RenderPipelineColorAttachmentDescriptorArray *values = [(MTL4RenderPipelineDescriptor *)descriptor colorAttachments];
    bool changed = false;
    for (NSUInteger i = 0; i < 8; i++) changed |= specializeColor(colors[i], values[i]);
    if (!changed) return invalid(error, @"the pipeline has no unspecialized state");
    return [self newRenderPipelineStateWithDescriptor:copy dynamicLinkingDescriptor:base->_linking4 compilerTaskOptions:nil error:error];
}

- (id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                                               error:(NSError **)error {
    // The Metal framework owns the executable in a .mtlpackage. Let it specialize the
    // network and produce the matching reflected bindings, including dynamic input shapes.
    if (![descriptor.machineLearningFunctionDescriptor isKindOfClass:MTL4LibraryFunctionDescriptor.class])
        return invalid(error, @"a machine learning pipeline requires a library function");
    auto *function = (MTL4LibraryFunctionDescriptor *)descriptor.machineLearningFunctionDescriptor;
    if (!function.name.length || function.library.device != self.device ||
        ![function.library respondsToSelector:@selector(executableWithDeviceSelection:)])
        return invalid(error, @"a machine learning pipeline requires a model library on this device");
    return [super newMachineLearningPipelineStateWithDescriptor:descriptor error:error];
}

// Snapshot all mutable inputs before returning the task to the caller.
- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor completionHandler:(MTLNewLibraryCompletionHandler)handler {
    descriptor = [descriptor copy];
    return schedule(self, ^id(NSError **error) { return [self newLibraryWithDescriptor:descriptor error:error]; }, handler);
}
- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)library completionHandler:(MTLNewDynamicLibraryCompletionHandler)handler {
    return schedule(self, ^id(NSError **error) { return [self newDynamicLibrary:library error:error]; }, handler);
}
- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL *)url completionHandler:(MTLNewDynamicLibraryCompletionHandler)handler {
    return schedule(self, ^id(NSError **error) { return [self newDynamicLibraryWithURL:url error:error]; }, handler);
}
- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                   compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                     completionHandler:(MTL4NewBinaryFunctionCompletionHandler)handler {
    descriptor = [descriptor copy];
    options = [options copy];
    return schedule(self, ^id(NSError **error) {
        return [self newBinaryFunctionWithDescriptor:descriptor compilerTaskOptions:options error:error];
    }, handler);
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                         compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                           completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler {
    return [self newComputePipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:nil compilerTaskOptions:options completionHandler:handler];
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                    dynamicLinkingDescriptor:(StageLinks *)dynamic
                                         compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                           completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler {
    descriptor = [descriptor copy];
    dynamic = [dynamic copy];
    options = [options copy];
    return schedule(self, ^id(NSError **error) {
        return [self newComputePipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:dynamic compilerTaskOptions:options error:error];
    }, handler);
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                        compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                          completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
    return [self newRenderPipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:nil compilerTaskOptions:options completionHandler:handler];
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                   dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)dynamic
                                        compilerTaskOptions:(MTL4CompilerTaskOptions *)options
                                          completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
    descriptor = [descriptor copy];
    dynamic = [dynamic copy];
    options = [options copy];
    return schedule(self, ^id(NSError **error) {
        return [self newRenderPipelineStateWithDescriptor:descriptor dynamicLinkingDescriptor:dynamic compilerTaskOptions:options error:error];
    }, handler);
}
- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                   pipeline:(id<MTLRenderPipelineState>)pipeline
                                                          completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
    descriptor = [descriptor copy];
    return schedule(self, ^id(NSError **error) {
        return [self newRenderPipelineStateBySpecializationWithDescriptor:descriptor pipeline:pipeline error:error];
    }, handler);
}
- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                   completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)handler {
    descriptor = [descriptor copy];
    return schedule(self, ^id(NSError **error) {
        return [self newMachineLearningPipelineStateWithDescriptor:descriptor error:error];
    }, handler);
}

@end
