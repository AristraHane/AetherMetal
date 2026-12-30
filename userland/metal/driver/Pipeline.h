// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Compiler.h"

#include <string>
#include <atomic>
#include <vector>

NS_ASSUME_NONNULL_BEGIN

@class AdrenoCommandBuffer;

// A pipeline's number in the commands of indirect command buffers, which is its MTLResourceID.
struct CommandName {
    std::atomic<uint64_t> number;
    std::atomic<bool> known;                           // to the application
};
// What the GPU may encode there: the pipelines whose MTLResourceID the application has asked for, and the draws that the compute functions
// of this process encode, see shader::CompiledStage.
std::vector<id> namedPipelines(Class kind);
uint32_t encodedDraws();

// The Metal 3 compiler links a Metal 4 binary function using its original function.
NSArray<id<MTLFunction>> *_Nullable binarySources(NSArray<id<MTL4BinaryFunction>> *_Nullable functions, NSError *_Nullable *_Nullable error);

constexpr NSUInteger mostLaunched = 1024;              // threadgroups of a mesh grid, where an object function sets no limit of its own

// What an encoder needs of a pipeline's stage: its arguments, and the samplers the function brings itself.
struct StageInterface {
    shader::Arguments arguments;
    uint32_t constantSamplers[16];                     // heap slots
    uint32_t imageblockBytes;                          // of a pixel, when the application lays the imageblock out
};

struct VertexBuffers {
    uint32_t used;                                     // the buffers the hardware fetches attributes from
    uint32_t dynamicStrides;                           // those whose stride comes with the buffer
    uint32_t strides[31];
};

// An object or mesh function, which runs as a compute shader of its own.
struct MeshStage {
    VkPipeline _Nullable pipeline;                     // null: there is no such function
    StageInterface interface;
    MTLSize requiredThreads;                           // zero: whatever a draw asks for
    uint32_t threadgroupBytes;                         // that the function declares itself
    NSUInteger fitting, executionWidth;                // the threads this code has registers for
};

// A texture that holds codes changes the code of the functions that read it, and which textures do is known only when they are bound.
// So a pipeline makes itself again for each set of coded textures it meets in a draw or dispatch of COMMANDS, which fail if it cannot.
@interface AdrenoRenderPipeline : _MTLRenderPipelineState {
@public
    VkPipeline _pipeline;
    StageInterface _vertex, _fragment;
    shader::render_offsets::Plan _indexPlan, _fragmentPlan;
    VkPipeline _indexPipeline;
    MTLRenderPipelineReflection *_Nullable _reflection4;
    MTL4PipelineDescriptor *_Nullable _descriptor4;     // before specialization
    MTL4RenderPipelineDynamicLinkingDescriptor *_Nullable _linking4;
    bool _inheritsColorMap;
    VertexBuffers _vertexBuffers;
    shader::Tessellation _tessellation;
    MTLTessellationFactorStepFunction _factorStep;
    bool _scalesFactors;
    float _mostFactor;
    uint8_t _usedColors;                               // the colour attachments its fragments read or may write
    uint32_t _views;                                   // the most that a vertex goes to
    MeshStage _object, _mesh;                          // instead of _vertex
    shader::MeshShape _shape;
    uint32_t _payloadBytes;                            // whole vectors
    NSUInteger _mostMeshThreadgroups;                  // of an object threadgroup
}
// VERTEX is the mesh function when the descriptor has one.
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                 object:(nullable AdrenoFunctionVariant *)object
                                 vertex:(AdrenoFunctionVariant *)vertex
                               fragment:(nullable AdrenoFunctionVariant *)fragment
                                  error:(NSString *_Nullable *_Nullable)error;
- (uint64_t)commandNumber;
- (bool)takesVertices;                                 // draws of vertices alone, neither patches nor meshes
- (bool)drawsTo:(const MTLPixelFormat *)colors samples:(uint32_t)samples;       // eight formats
- (nullable AdrenoRenderPipeline *)pipelineForCodedTextures:(uint64_t)codedTextures in:(AdrenoCommandBuffer *)commands;
- (nullable AdrenoRenderPipeline *)pipelineForObjectThreadgroup:(MTLSize)object
                                                meshThreadgroup:(MTLSize)mesh
                                                             in:(AdrenoCommandBuffer *)commands;
@end

@interface AdrenoComputePipeline : _MTLComputePipelineState {
@public
    VkPipeline _pipeline;
    StageInterface _kernel;
    MTLComputePipelineReflection *_Nullable _reflection4;
    MTL4ComputePipelineDescriptor *_Nullable _descriptor4;
    MTL4PipelineStageDynamicLinkingDescriptor *_Nullable _linking4;
    MTLSize _requiredThreads;                          // zero: whatever a dispatch asks for
    uint32_t _threadgroupBytes;                        // that the function declares itself
    uint32_t _assumes, _readsApart, _writesApart, _readsAhead, _aheadBytes, _sweptBytes;                      // see CompiledStage
    uint8_t _packed;                                   // see shader::Packed
    std::atomic<uint32_t> _runLength;                  // dispatches in a row over the same buffers, the last time; see Shelf
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                             descriptor:(MTLComputePipelineDescriptor *)descriptor
                                 kernel:(AdrenoFunctionVariant *)kernel
                                  error:(NSString *_Nullable *_Nullable)error;
- (uint64_t)commandNumber;
- (nullable AdrenoComputePipeline *)pipelineForCodedTextures:(uint64_t)codedTextures in:(AdrenoCommandBuffer *)commands;
- (nullable AdrenoComputePipeline *)pipelineForThreadgroup:(MTLSize)size in:(AdrenoCommandBuffer *)commands;
- (nullable AdrenoComputePipeline *)pipelineWithout:(uint32_t)refuted in:(AdrenoCommandBuffer *)commands;   // shader::Assumptions
// The variant for the size of these threadgroups, each with so many BYTES of memory, which has several small ones in a wave; nil where there
// is none or it is still being compiled. The caller has to see whether what that assumes holds.
- (nullable AdrenoComputePipeline *)madeFor:(const adreno::Dispatch &)dispatch bytes:(uint32_t)bytes;
@end

// A tile function, which runs as a compute shader between two parts of its render pass, see shader::Imageblock.
@interface AdrenoTilePipeline : _MTLRenderPipelineState {
@public
    VkPipeline _pipeline;
    StageInterface _tile;
    MTLRenderPipelineReflection *_Nullable _reflection4;
    MTL4TileRenderPipelineDescriptor *_Nullable _descriptor4;
    MTL4PipelineStageDynamicLinkingDescriptor *_Nullable _linking4;
    MTLSize _requiredThreads;                          // zero: whatever a dispatch asks for
    uint32_t _threadgroupBytes;                        // that the function declares itself
    uint8_t _samples;
    uint8_t _usedColors, _writtenColors;               // the colour attachments it reads or writes
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                             descriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                   tile:(AdrenoFunctionVariant *)tile
                                  error:(NSString *_Nullable *_Nullable)error;
- (nullable AdrenoTilePipeline *)pipelineForCodedTextures:(uint64_t)codedTextures in:(AdrenoCommandBuffer *)commands;
- (nullable AdrenoTilePipeline *)pipelineForThreadgroup:(MTLSize)size in:(AdrenoCommandBuffer *)commands;
@end

NS_ASSUME_NONNULL_END
