// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Compiler.h"
#import "Pipeline.h"

#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <algorithm>

namespace {

thread_local uint64_t wantedCodedTextures;             // see makeForCodedTextures
thread_local uint8_t wantedRefuted;                    // see makeWithoutAssuming
thread_local uint8_t wantedPacked;                     // see makePacked

}  // namespace

// ---- the key

std::optional<shader::ColorCode> colorCode(MTLRenderPipelineColorAttachmentDescriptor *attachment) {
    if (attachment.pixelFormat != MTLPixelFormatBGR10_XR) return shader::ColorCode::Plain;
    if (!attachment.blendingEnabled) return shader::ColorCode::Coded;
    const MTLBlendFactor source = attachment.sourceRGBBlendFactor, destination = attachment.destinationRGBBlendFactor;
    // The code of the blended colour is the source's and the destination's codes blended, if the constant is weighted to add up to one.
    if (attachment.rgbBlendOperation != MTLBlendOperationAdd) return std::nullopt;
    if (source == MTLBlendFactorOne && destination == MTLBlendFactorZero) return shader::ColorCode::Coded;
    if (source == MTLBlendFactorSourceAlpha && destination == MTLBlendFactorOneMinusSourceAlpha) return shader::ColorCode::Coded;
    if (source == MTLBlendFactorOne && destination == MTLBlendFactorOneMinusSourceAlpha) return shader::ColorCode::CodedTimesAlpha;
    if (source == MTLBlendFactorOne && destination == MTLBlendFactorOne) return shader::ColorCode::CodedWithoutConstant;
    return std::nullopt;
}

static shader::CompileKey stageKey(shader::Stage stage, MTLRenderPipelineDescriptor *descriptor) {
    return {.stage = stage, .amplification = uint8_t(std::max<NSUInteger>(descriptor.maxVertexAmplificationCount, 1))};
}

shader::CompileKey fragmentKey(MTLRenderPipelineDescriptor *descriptor) {
    auto key = stageKey(shader::Stage::Fragment, descriptor);
    key.samples = uint8_t(descriptor.rasterSampleCount);
    key.flipsPointCoord = descriptor.pointCoordLowerLeft || descriptor.openGLModeEnabled;
    key.turns = descriptor.openGLModeEnabled;
    for (unsigned i = 0; i < 8; i++)
        key.colorCodes |= unsigned(colorCode(descriptor.colorAttachments[i]).value_or(shader::ColorCode::Plain)) << 2 * i;
    key.codedTextures = wantedCodedTextures;
    key.meshed = descriptor.meshFunction != nil;
    return key;
}

static void setThreads(shader::CompileKey &key, MTLSize threads) {
    const uint16_t size[] = {uint16_t(threads.width), uint16_t(threads.height), uint16_t(threads.depth)};
    std::ranges::copy(size, key.threads);
}

shader::CompileKey meshKey(MTLRenderPipelineDescriptor *descriptor, AdrenoFunctionVariant *fragment) {
    auto key = stageKey(shader::Stage::Mesh, descriptor);
    setThreads(key, descriptor.requiredThreadsPerMeshThreadgroup);
    if (fragment) std::ranges::copy(fragment->_compiled.varyings, key.varyings);
    key.meshed = descriptor.objectFunction != nil;
    return key;
}

shader::CompileKey objectKey(MTLRenderPipelineDescriptor *descriptor) {
    auto key = stageKey(shader::Stage::Object, descriptor);
    setThreads(key, descriptor.requiredThreadsPerObjectThreadgroup);
    return key;
}

shader::CompileKey vertexKey(MTLRenderPipelineDescriptor *descriptor, AdrenoFunctionVariant *fragment) {
    auto key = stageKey(shader::Stage::Vertex, descriptor);
    if (fragment) std::ranges::copy(fragment->_compiled.varyings, key.varyings);
    id<MTLFunction> function = descriptor.vertexFunction;
    if (function.patchType == MTLPatchTypeNone) return key;
    key.tessellation = {
        .vertices = function.patchType == MTLPatchTypeTriangle ? uint8_t(3) : uint8_t(4),
        .partition = uint8_t(descriptor.tessellationPartitionMode),
        .clockwise = descriptor.tessellationOutputWindingOrder == MTLWindingClockwise,
        .controlPoints = uint8_t(std::max<NSInteger>(function.patchControlPointCount, 0)),
    };
    return key;
}

shader::CompileKey compileKey(MTLComputePipelineDescriptor *descriptor) {
    const MTLSize threads = descriptor.requiredThreadsPerThreadgroup;
    return {
        .stage = shader::Stage::Compute,
        .threads = {uint16_t(threads.width), uint16_t(threads.height), uint16_t(threads.depth)},
        .codedTextures = wantedCodedTextures,
        .refuted = wantedRefuted,
        .packed = wantedPacked,
    };
}

// A tile function reads and writes the attachments itself, so it converts what the hardware would convert for a fragment function.
shader::CompileKey tileKey(MTLTileRenderPipelineDescriptor *descriptor) {
    shader::CompileKey key = {
        .stage = shader::Stage::Compute,
        .samples = uint8_t(std::max<NSUInteger>(descriptor.rasterSampleCount, 1)),
        .codedTextures = wantedCodedTextures,
        .tile = 1,
    };
    setThreads(key, descriptor.requiredThreadsPerThreadgroup);
    for (unsigned i = 0; i < 8; i++) {
        const MTLPixelFormat pixelFormat = descriptor.colorAttachments[i].pixelFormat;
        if (pixelFormat == MTLPixelFormatBGR10_XR) key.colorCodes |= unsigned(shader::ColorCode::Coded) << 2 * i;
        if (format::isSRGB(pixelFormat)) key.srgbColors |= 1u << i;
        if (pixelFormat != MTLPixelFormatInvalid && format::info(pixelFormat).values == format::Values::Signed) key.signedColors |= 1u << i;
    }
    return key;
}

id makeForCodedTextures(uint64_t textures, NS_NOESCAPE id (^make)(void)) {
    wantedCodedTextures = textures;
    id made = make();
    wantedCodedTextures = 0;
    return made;
}

id makeWithoutAssuming(uint8_t refuted, NS_NOESCAPE id (^make)(void)) {
    wantedRefuted = refuted;
    id made = make();
    wantedRefuted = 0;
    return made;
}

id makePacked(uint8_t packed, NS_NOESCAPE id (^make)(void)) {
    wantedPacked = packed;
    id made = make();
    wantedPacked = 0;
    return made;
}

// ---- Metal's calls

@implementation AdrenoDevice (Compiler)

- (MTLCompiler *)newCompilerWithFlags:(uint64_t)flags {
    NSBundle *bundle = [NSBundle bundleForClass:AdrenoDevice.class];
    NSString *plugin = [bundle pathForResource:@"libAdrenoCompiler" ofType:@"dylib"];
    // Metal's cache key covers the function, the pipeline and the driver's key; this identity covers the compiler. See metal_driver.py.
    NSData *identity = [NSData dataWithContentsOfURL:[bundle URLForResource:@"compiler" withExtension:@"identity"]];
    if (!plugin || identity.length != CC_SHA256_DIGEST_LENGTH) return nil;
    // A compiler put in place by itself, with the bundle's identity left as it was, must not answer from the last one's results.
    NSMutableData *own = [identity mutableCopy];
    struct stat file = {};
    if (stat(plugin.fileSystemRepresentation, &file) == 0) {
        uint64_t *words = static_cast<uint64_t *>(own.mutableBytes);
        words[0] ^= uint64_t(file.st_size);
        words[1] ^= uint64_t(file.st_mtimespec.tv_sec) << 30 ^ uint64_t(file.st_mtimespec.tv_nsec);
    }
    identity = own;
    // iOS: MTLCompilerService stops itself unless the path starts with one of two system folders. A test build inside an app stays reachable.
    if (![plugin hasPrefix:@"/System/Library/"]) plugin = [@"/System/Library/Extensions/../../.." stringByAppendingString:plugin];
    static constexpr uint32_t chip = shader::chipID;
    dispatch_data_t target = dispatch_data_create(&chip, sizeof chip, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    return [[AdrenoLinkingCompiler alloc] initWithTargetData:target
                                                   cacheUUID:static_cast<const uint8_t *>(identity.bytes)
                                                  pluginPath:plugin
                                                      device:self
                                               compilerFlags:flags];
}

- (int)llvmVersion { return shader::bitcodeVersion; }

// The AIR slice of a universal library.
// iOS looks in a program for pipelines made ahead of time under this name, and takes an answer for granted.
struct MTLTargetDeviceArch { uint64_t target; uint32_t version; const char *name; };
- (const MTLTargetDeviceArch *)targetDeviceInfo {
    static const MTLTargetDeviceArch info = {0, 1, "adreno-840"};
    return &info;
}

- (MTLTargetDeviceArchitecture *)targetDeviceArchitecture {
    MTLTargetDeviceArchitecture *architecture = [MTLTargetDeviceArchitecture new];
    architecture.cpuType = 0x01000017;
    architecture.subType = 0xd;
    architecture.version = {1, 0, 0};
    architecture.driverVersion = 1;
    return architecture;
}

- (void *)vertexFunctionKeyWithRenderPipelineDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                options:(NSUInteger)options
                                       nextStageVariant:(MTLFunctionVariant *)next
                                          vertexKeySize:(NSUInteger *)size {
    return copyKey(vertexKey(descriptor, (AdrenoFunctionVariant *)next), descriptor.vertexFunction, descriptor.vertexLinkedFunctions, descriptor.vertexPreloadedLibraries, size);
}
- (void)freeVertexFunctionKey:(void *)key vertexKeySize:(NSUInteger)size { free(key); }

- (void *)fragmentFunctionKeyWithRenderPipelineDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                  options:(NSUInteger)options
                                     previousStateVariant:(MTLFunctionVariant *)previous
                                          fragmentKeySize:(NSUInteger *)size {
    return copyKey(fragmentKey(descriptor), descriptor.fragmentFunction, descriptor.fragmentLinkedFunctions, descriptor.fragmentPreloadedLibraries, size);
}
- (void)freeFragmentFunctionKey:(void *)key fragmentKeySize:(NSUInteger)size { free(key); }

- (void *)computeFunctionKeyWithComputePipelineDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                  options:(NSUInteger)options
                                                  keySize:(NSUInteger *)size {
    return copyKey(compileKey(descriptor), descriptor.computeFunction, descriptor.linkedFunctions, descriptor.preloadedLibraries, size);
}
- (void)freeComputeFunctionKey:(void *)key keySize:(NSUInteger)size { free(key); }

- (MTLFunctionVariant *)newVertexVariantWithCompilerOutput:(dispatch_data_t)output pipelineStatisticsOutput:(dispatch_data_t)statistics {
    return [[AdrenoFunctionVariant alloc] initWithCompilerOutput:output];
}
- (MTLFunctionVariant *)newFragmentVariantWithCompilerOutput:(dispatch_data_t)output pipelineStatisticsOutput:(dispatch_data_t)statistics {
    return [[AdrenoFunctionVariant alloc] initWithCompilerOutput:output];
}
- (MTLFunctionVariant *)newComputeVariantWithCompilerOutput:(dispatch_data_t)output pipelineStatisticsOutput:(dispatch_data_t)statistics {
    return [[AdrenoFunctionVariant alloc] initWithCompilerOutput:output];
}

- (id<MTLRenderPipelineState>)newRenderPipelineWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                vertexVariant:(AdrenoFunctionVariant *)vertex
                                              fragmentVariant:(AdrenoFunctionVariant *)fragment
                                                 errorMessage:(NSString *__autoreleasing *)message {
    return [[AdrenoRenderPipeline alloc] initWithDevice:self descriptor:descriptor object:nil vertex:vertex fragment:fragment error:message];
}
- (id<MTLComputePipelineState>)newComputePipelineWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                        variant:(AdrenoFunctionVariant *)kernel
                                                   errorMessage:(NSString *__autoreleasing *)message {
    return [[AdrenoComputePipeline alloc] initWithDevice:self descriptor:descriptor kernel:kernel error:message];
}

@end

@implementation AdrenoFunctionVariant

- (instancetype)initWithCompilerOutput:(dispatch_data_t)output {
    if (!(self = [super initWithCompilerOutput:output])) return nil;
    _output = [(NSData *)output copy];
    [_output getBytes:&_compiled length:std::min<NSUInteger>(_output.length, sizeof _compiled)];
    return self;
}

@end
