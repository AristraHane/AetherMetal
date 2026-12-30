// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Pipeline.h"
#include "PipelineVariants.h"
extern "C" bool tu_can_link_draw_records(const void *vertex, const void *fragment, uint32_t vertex_bytes, uint32_t fragment_bytes);
extern "C" uint32_t adreno_direct_layout_capacity(void);
#import "CommandBuffer.h"
#import "FunctionTables.h"
#import "Metal4.h"
#include "Hazards.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <bit>
#include <math.h>

namespace {

// ---- stages

// The machine code of one function on the GPU.
class LoadedStage {
public:
    LoadedStage() = default;
    LoadedStage(const LoadedStage &) = delete;

    bool load(adreno::Device *gpu, NSData *output) {
        _gpu = gpu;
        const auto *compiled = static_cast<const shader::CompiledStage *>(output.bytes);
        const auto *code = reinterpret_cast<const uint8_t *>(compiled + 1);
        size_t left = output.length - sizeof *compiled;
        for (uint32_t bytes : compiled->codeBytes) {
            if (!bytes) break;
            if (bytes > left) return false;
            adreno::ShaderCode *one = adreno::loadShader(gpu, {code, bytes});
            if (!one) return false;
            _code.push_back(one);
            code += bytes;
            left -= bytes;
        }
        for (uint32_t slots = compiled->arguments.samplers >> 16; slots; slots &= slots - 1) {
            const int i = std::countr_zero(slots);
            const uint32_t slot = adreno::reserveSampler(gpu, compiled->constantSampler[i]);
            if (!slot) return false;
            _samplers.push_back(slot);
            _interface.constantSamplers[i] = slot;
        }
        if (((compiled->key.stage == shader::Stage::Vertex && !compiled->key.tessellation.vertices) ||
             (compiled->key.stage == shader::Stage::Fragment && !compiled->arguments.imageblock &&
              !compiled->arguments.codedTextures)) &&
            compiled->key.amplification <= 1 && (compiled->assumes & shader::render_offsets::extension) &&
            _code.size() == 1 && left >= sizeof _indices) {
            // A missing, stale or incomplete optional trailer leaves the ordinary shader in service.
            memcpy(&_indices, code, sizeof _indices);
            if (_indices.valid(compiled->arguments.buffers) && _indices.codeBytes <= left - sizeof _indices &&
                _indices.pushed(compiled->key.stage == shader::Stage::Fragment, compiled->arguments.bytes()) &&
                !compiled->key.tile && !compiled->key.meshed && !compiled->arguments.tessellated &&
                (!compiled->arguments.buffers || compiled->arguments.bytes() > sizeof(uint64_t)) &&
                !compiled->arguments.meshes && !compiled->arguments.readsGrid && !compiled->arguments.threadgroupBuffers &&
                !compiled->arguments.imageblock && !compiled->arguments.codedTextures && !compiled->arguments.writtenBuffers &&
                !compiled->arguments.writtenTextures[0] && !compiled->arguments.writtenTextures[1])
                _indexed = adreno::loadShader(gpu, {code + sizeof _indices, _indices.codeBytes});
        }
        _interface.arguments = compiled->arguments;
        _interface.imageblockBytes = compiled->imageblockBytes;
        return !_code.empty();
    }
    const shader::render_offsets::Plan &indices() const { return _indices; }
    adreno::ShaderCode *indexed() const { return _indexed; }
    ~LoadedStage() {
        if (_indexed) adreno::freeShader(_gpu, _indexed);
        for (adreno::ShaderCode *one : _code) adreno::freeShader(_gpu, one);
        for (uint32_t slot : _samplers) adreno::releaseSlot(_gpu, slot);
    }

    const StageInterface &interface() const { return _interface; }
    size_t parts() const { return _code.size(); }
    adreno::ShaderLink link(size_t part) const { return adreno::link(_code[part]); }

private:
    adreno::Device *_gpu = nullptr;
    std::vector<adreno::ShaderCode *> _code;
    std::vector<uint32_t> _samplers;
    StageInterface _interface = {};
    shader::render_offsets::Plan _indices{};
    adreno::ShaderCode *_indexed = nullptr;
};

VkPipelineShaderStageCreateInfo stageInfo(const adreno::ShaderLink &link, VkShaderStageFlagBits stage) {
    return {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &link, .stage = stage, .pName = "main"};
}

bool makeComputePipeline(adreno::Device *gpu, const adreno::ShaderLink &link, VkPipeline *pipeline) {
    const VkComputePipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
        .stage = stageInfo(link, VK_SHADER_STAGE_COMPUTE_BIT),
        .layout = gpu->layout,
    };
    return vkCreateComputePipelines(gpu->handle, VK_NULL_HANDLE, 1, &info, nullptr, pipeline) == VK_SUCCESS;
}

bool makeMeshStage(adreno::Device *gpu, const LoadedStage &loaded, const shader::CompiledStage &compiled, MeshStage &stage) {
    stage = {
        .interface = loaded.interface(),
        .requiredThreads = MTLSizeMake(compiled.threads[0], compiled.threads[1], compiled.threads[2]),
        .threadgroupBytes = compiled.threadgroupBytes,
        .fitting = compiled.maxTotalThreads,
        .executionWidth = compiled.threadExecutionWidth,
    };
    return makeComputePipeline(gpu, loaded.link(0), &stage.pipeline);
}

// ---- fixed function state

VkBlendFactor blendFactor(MTLBlendFactor factor) {
    static constexpr VkBlendFactor all[] = {
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE,
        VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
        VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
        VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
        VK_BLEND_FACTOR_CONSTANT_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
        VK_BLEND_FACTOR_SRC1_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR, VK_BLEND_FACTOR_SRC1_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA,
    };
    return all[factor];
}

VkPipelineColorBlendAttachmentState blendState(MTLRenderPipelineColorAttachmentDescriptor *attachment) {
    const MTLColorWriteMask mask = attachment.writeMask;
    return {
        .blendEnable = attachment.blendingEnabled && format::info(attachment.pixelFormat).values == format::Values::Float,
        .srcColorBlendFactor = blendFactor(attachment.sourceRGBBlendFactor),
        .dstColorBlendFactor = blendFactor(attachment.destinationRGBBlendFactor),
        .colorBlendOp = VkBlendOp(attachment.rgbBlendOperation),      // the two have the same values
        .srcAlphaBlendFactor = blendFactor(attachment.sourceAlphaBlendFactor),
        .dstAlphaBlendFactor = blendFactor(attachment.destinationAlphaBlendFactor),
        .alphaBlendOp = VkBlendOp(attachment.alphaBlendOperation),
        .colorWriteMask = (mask & MTLColorWriteMaskRed ? VK_COLOR_COMPONENT_R_BIT : 0u) |
                          (mask & MTLColorWriteMaskGreen ? VK_COLOR_COMPONENT_G_BIT : 0u) |
                          (mask & MTLColorWriteMaskBlue ? VK_COLOR_COMPONENT_B_BIT : 0u) |
                          (mask & MTLColorWriteMaskAlpha ? VK_COLOR_COMPONENT_A_BIT : 0u),
    };
}
static_assert(int(MTLBlendOperationAdd) == VK_BLEND_OP_ADD && int(MTLBlendOperationReverseSubtract) == VK_BLEND_OP_REVERSE_SUBTRACT &&
              int(MTLBlendOperationMin) == VK_BLEND_OP_MIN && int(MTLBlendOperationMax) == VK_BLEND_OP_MAX);

VkLogicOp logicOp(MTLLogicOperation operation) {
    static constexpr VkLogicOp all[] = {
        VK_LOGIC_OP_CLEAR, VK_LOGIC_OP_SET, VK_LOGIC_OP_COPY, VK_LOGIC_OP_COPY_INVERTED, VK_LOGIC_OP_NO_OP, VK_LOGIC_OP_INVERT,
        VK_LOGIC_OP_AND, VK_LOGIC_OP_NAND, VK_LOGIC_OP_OR, VK_LOGIC_OP_NOR, VK_LOGIC_OP_XOR, VK_LOGIC_OP_EQUIVALENT,
        VK_LOGIC_OP_AND_REVERSE, VK_LOGIC_OP_AND_INVERTED, VK_LOGIC_OP_OR_REVERSE, VK_LOGIC_OP_OR_INVERTED,
    };
    return all[operation];
}

// GL_SAMPLE_COVERAGE and GL_SAMPLE_MASK.
VkSampleMask sampleMask(MTLRenderPipelineDescriptor *descriptor) {
    if (descriptor.sampleCoverage >= 1) return VkSampleMask(descriptor.sampleMask);       // also OpenGL without GL_SAMPLE_COVERAGE, whatever the inversion
    const uint32_t covered = (1u << lroundf(descriptor.sampleCoverage * float(descriptor.rasterSampleCount))) - 1;
    return VkSampleMask(descriptor.sampleMask) & (descriptor.sampleCoverageInvert ? ~covered : covered);
}

struct VertexInput {
    std::vector<VkVertexInputAttributeDescription> attributes;
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputBindingDivisorDescription> divisors;
};

VkFormat attributeFormat(MTLVertexDescriptor *descriptor, const shader::CompiledStage &vertex, unsigned location) {
    return format::vertex(descriptor.attributes[location].format, vertex.floatAttributes >> location & 1);
}

// The attributes that the function fetches. A buffer keeps its Metal index as its binding.
VertexInput vertexInput(MTLVertexDescriptor *descriptor, const shader::CompiledStage &vertex, VertexBuffers &buffers) {
    VertexInput input;
    buffers = {};
    forEachBit(vertex.vertexAttributes, [&](unsigned location) {
        MTLVertexAttributeDescriptor *attribute = descriptor.attributes[location];
        const uint32_t binding = uint32_t(attribute.bufferIndex);
        input.attributes.push_back({location, binding, attributeFormat(descriptor, vertex, location), uint32_t(attribute.offset)});
        buffers.used |= 1u << binding;
    });
    for (uint32_t used = buffers.used; used; used &= used - 1) {
        const uint32_t binding = std::countr_zero(used);
        MTLVertexBufferLayoutDescriptor *layout = descriptor.layouts[binding];
        const bool perVertex = layout.stepFunction == MTLVertexStepFunctionPerVertex;
        // Instances a stride of zero apart all fetch the first element. A divisor of zero would fetch that of the base instance.
        const bool constant = layout.stepFunction == MTLVertexStepFunctionConstant;
        const bool dynamic = layout.stride == MTLBufferLayoutStrideDynamic && !constant;
        const uint32_t stride = dynamic || constant ? 0 : uint32_t(layout.stride);
        input.bindings.push_back({binding, stride, perVertex ? VK_VERTEX_INPUT_RATE_VERTEX : VK_VERTEX_INPUT_RATE_INSTANCE});
        buffers.strides[binding] = stride;
        if (dynamic) buffers.dynamicStrides |= 1u << binding;
        if (!perVertex) input.divisors.push_back({binding, constant ? 1 : uint32_t(layout.stepRate)});
    }
    return input;
}

// Whatever Metal sets on an encoder.
constexpr VkDynamicState dynamicStates[] = {
    VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT, VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE,
    VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE, VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
    VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
    VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
    VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT, VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_BOUNDS,
    VK_DYNAMIC_STATE_POLYGON_MODE_EXT, VK_DYNAMIC_STATE_LINE_WIDTH, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT, VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT,
    VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT, VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT,
};

NSString *sampleCountProblem(AdrenoDevice *device, NSUInteger count) {
    return count && ![device supportsTextureSampleCount:count] ? @"unsupported raster sample count" : nil;
}

NSString *eightSampleProblem(MTLPixelFormat pixelFormat) {
    return pixelFormat != MTLPixelFormatInvalid && format::info(pixelFormat).blockBytes > 8
               ? @"8x MSAA needs colour formats of at most 64 bits per pixel" : nil;
}

NSString *stageProblem(NSData *output, const shader::CompileKey &key) {
    if (output.length < sizeof(shader::CompiledStage)) return @"the compiler returned no code";
    shader::CompiledStage compiled;
    [output getBytes:&compiled length:sizeof compiled];
    return compiled.key == key ? nil : @"the compiler returned code for another pipeline";
}

// The functions to call through a table have become part of the stage's own, as private ones have; see supportsFunctionPointers.
NSString *_Nullable linkProblem(MTLLinkedFunctions *_Nullable linked) {
    return linked.binaryFunctions.count ? @"functions that were compiled before cannot be linked" : nil;
}

// A table finds a function by its name. Were the compiler service to give one another, no ray and no call would ever reach it.
void checkNames(MTLLinkedFunctions *_Nullable linked, const shader::CompiledStage &compiled) {
    const std::span known = compiled.tableFunctions;
    if (known.back()) return;                          // perhaps there are more than these
    for (id<MTLFunction> one in linked.functions)
        if (std::ranges::find(known, handleOfName(one.name)) == known.end())
            logRefusal([NSString stringWithFormat:@"calls of %@, which is not among the %zd functions that the compiler service linked", one.name,
                                                  std::ranges::find(known, 0u) - known.begin()]);
}

// All that can keep compiled code from becoming a pipeline. Metal's error has this text, and the same code as one of the compiler's.
NSString *const noMemory = @"out of memory for the pipeline";

NSString *const uncoded = @"a texture of video or an extended range that the function cannot be compiled for";
NSString *const tooWide = @"a threadgroup of no threads, or of more than the pipeline allows";

// The variant for what is WANTED of the pipeline that MAKE compiles again for coded TEXTURES; without one COMMANDS fail, for the reason
// REFUSAL.
template <typename Pipeline, typename Make>
Pipeline *_Nullable findVariant(PipelineVariants<Pipeline *> &variants, uint64_t wanted, uint64_t textures, NSString *refusal,
                                AdrenoCommandBuffer *commands, Make make) {
    const std::optional<Pipeline *> found = variants.find(wanted, [&]() -> std::optional<Pipeline *> {
        __block NSError *error = nil;
        Pipeline *made = makeForCodedTextures(textures, ^id { return make(&error); });
        if (!made && [error.localizedDescription isEqualToString:noMemory]) return std::nullopt;
        return made;
    });
    if (!found) [commands failWithoutMemoryFor:@"a pipeline"];
    else if (!*found) [commands fail:refusal];
    return found.value_or(nil);
}

}  // namespace

namespace {

struct NamedPipeline { __weak id object; };
struct PipelineNames {
    std::mutex lock;
    std::map<uint64_t, NamedPipeline> known;
};
PipelineNames &pipelineNames() {
    static auto *one = new PipelineNames;              // a process has one device
    return *one;
}
std::atomic<uint32_t> drawsEncoded;

uint64_t numberOf(CommandName &name) {
    static std::atomic<uint64_t> last;
    uint64_t number = name.number;
    if (number) return number;
    const uint64_t next = ++last;
    return name.number.compare_exchange_strong(number, next) ? next : number;
}

MTLResourceID tell(CommandName &name, id pipeline) {
    const uint64_t number = numberOf(name);
    if (!name.known.exchange(true)) {
        PipelineNames &names = pipelineNames();
        std::lock_guard lock(names.lock);
        std::erase_if(names.known, [](const auto &one) { return !one.second.object; });
        names.known[number].object = pipeline;
    }
    return {number};
}

}  // namespace

std::vector<id> namedPipelines(Class kind) {
    std::vector<id> found;
    PipelineNames &names = pipelineNames();
    std::lock_guard lock(names.lock);
    for (const auto &[name, one] : names.known)
        if (id object = one.object; object && [object isMemberOfClass:kind]) found.push_back(object);
    return found;
}

uint32_t encodedDraws() { return drawsEncoded; }

// ---- render pipelines

@implementation AdrenoRenderPipeline {
    AdrenoDevice *__unsafe_unretained _device;
    LoadedStage _objectStage, _vertexStage, _fragmentStage;
    CommandName _name;
    MTLRenderPipelineDescriptor *_descriptor;
    PipelineVariants<AdrenoRenderPipeline *> _coded, _wide;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                    descriptor:(MTLRenderPipelineDescriptor *)descriptor
                        object:(AdrenoFunctionVariant *)object
                        vertex:(AdrenoFunctionVariant *)vertex
                      fragment:(AdrenoFunctionVariant *)fragment
                         error:(NSString **)error {
    if (!(self = [super initWithDevice:device pipelineStateDescriptor:descriptor])) return nil;
    _device = device;
    _descriptor = [descriptor copy];
    NSString *problem = linkProblem(descriptor.vertexLinkedFunctions) ?: linkProblem(descriptor.fragmentLinkedFunctions);
    const bool meshed = descriptor.meshFunction != nil;
    if (!problem && meshed) problem = linkProblem(descriptor.objectLinkedFunctions) ?: linkProblem(descriptor.meshLinkedFunctions);
    if (!problem) problem = stageProblem(vertex->_output, meshed ? meshKey(descriptor, fragment) : vertexKey(descriptor, fragment));
    if (!problem && object) problem = stageProblem(object->_output, objectKey(descriptor));
    checkNames(descriptor.vertexLinkedFunctions, vertex->_compiled);
    if (fragment) checkNames(descriptor.fragmentLinkedFunctions, fragment->_compiled);
    if (!problem && fragment) {
        // The coded textures were asked for on another thread than this, if Metal chose to.
        shader::CompileKey key = fragmentKey(descriptor);
        key.codedTextures = fragment->_compiled.key.codedTextures;
        problem = stageProblem(fragment->_output, key);
    }
    const NSUInteger samples = problem ? 0 : descriptor.rasterSampleCount;
    if (!problem) problem = sampleCountProblem(device, samples);
    for (unsigned i = 0; i < 8 && !problem; i++) {
        MTLRenderPipelineColorAttachmentDescriptor *color = descriptor.colorAttachments[i];
        if (samples == 8) problem = eightSampleProblem(color.pixelFormat);
        if (!problem && !colorCode(color)) problem = @"BGR10_XR cannot be blended with these factors";
    }
    forEachBit(vertex->_compiled.vertexAttributes, [&](unsigned location) {
        if (!problem && !attributeFormat(descriptor.vertexDescriptor, vertex->_compiled, location))
            problem = [NSString stringWithFormat:@"attribute %u cannot be fetched from vertex format %lu", location,
                                                 descriptor.vertexDescriptor.attributes[location].format];
    });
    _views = uint32_t(std::max<NSUInteger>(descriptor.maxVertexAmplificationCount, 1));
    if (!problem && descriptor.maxVertexAmplificationCount > shader::mostViews) problem = @"too many views for vertex amplification";
    if (!problem && (!_vertexStage.load(device->_gpu, vertex->_output) || (fragment && !_fragmentStage.load(device->_gpu, fragment->_output)) ||
                     ![self makePipelineWithVertex:vertex->_compiled fragment:fragment ? &fragment->_compiled : nullptr]))
        problem = noMemory;
    if (problem) {
        if (error) *error = problem;
        return nil;
    }
    if (meshed) {
        if ((object && !(_objectStage.load(device->_gpu, object->_output) && makeMeshStage(device->_gpu, _objectStage, object->_compiled, _object))) ||
            !makeMeshStage(device->_gpu, _vertexStage, vertex->_compiled, _mesh)) {
            if (error) *error = noMemory;
            return nil;
        }
        _shape = vertex->_compiled.mesh;
        const shader::MeshShape launching = object ? object->_compiled.mesh : shader::MeshShape{};
        _payloadBytes = (std::max(_shape.payloadBytes, launching.payloadBytes) + 15) & ~15u;
        _mostMeshThreadgroups = launching.mostThreadgroups;
    } else _vertex = _vertexStage.interface();
    _fragment = _fragmentStage.interface();
    for (unsigned i = 0; i < 8 && fragment; i++) {
        const shader::CompiledStage &compiled = fragment->_compiled;
        const bool writes = compiled.writesAttachments >> i & 1 && descriptor.colorAttachments[i].writeMask != MTLColorWriteMaskNone;
        if (writes || compiled.readsAttachments >> i & 1) _usedColors |= 1 << i;
    }
    _factorStep = descriptor.tessellationFactorStepFunction;
    _scalesFactors = descriptor.tessellationFactorScaleEnabled;
    _mostFactor = float(descriptor.maxTessellationFactor);
    return self;
}

- (bool)makePipelineWithVertex:(const shader::CompiledStage &)vertex fragment:(const shader::CompiledStage *)fragment {
    MTLRenderPipelineDescriptor *descriptor = _descriptor;
    _tessellation = vertex.key.tessellation;

    static constexpr VkShaderStageFlagBits vertexParts[] = {
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
    };
    adreno::ShaderLink links[4];
    VkPipelineShaderStageCreateInfo stages[4];
    uint32_t stageCount = 0;
    const size_t first = vertex.key.stage == shader::Stage::Mesh;         // the vertex shader comes after the mesh function's own code
    for (size_t part = first; part < _vertexStage.parts(); part++, stageCount++) {
        links[stageCount] = _vertexStage.link(part);
        stages[stageCount] = stageInfo(links[stageCount], vertexParts[part - first]);
    }
    if (fragment) {
        links[stageCount] = _fragmentStage.link(0);
        stages[stageCount] = stageInfo(links[stageCount], VK_SHADER_STAGE_FRAGMENT_BIT);
        stageCount++;
    }

    const VertexInput input = vertexInput(descriptor.vertexDescriptor, vertex, _vertexBuffers);
    const VkPipelineVertexInputDivisorStateCreateInfo divisorState = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO,
        .vertexBindingDivisorCount = uint32_t(input.divisors.size()),
        .pVertexBindingDivisors = input.divisors.data(),
    };
    const VkPipelineVertexInputStateCreateInfo inputState = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = input.divisors.empty() ? nullptr : &divisorState,
        .vertexBindingDescriptionCount = uint32_t(input.bindings.size()),
        .pVertexBindingDescriptions = input.bindings.data(),
        .vertexAttributeDescriptionCount = uint32_t(input.attributes.size()),
        .pVertexAttributeDescriptions = input.attributes.data(),
    };
    const VkPipelineInputAssemblyStateCreateInfo assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = _tessellation.vertices ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineTessellationStateCreateInfo tessellation = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .patchControlPoints = 1,                       // the patch's index, see shader::TessellationFactors
    };
    const VkPipelineViewportStateCreateInfo viewport = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    const VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .rasterizerDiscardEnable = !descriptor.rasterizationEnabled,
    };
    const VkSampleMask samples = sampleMask(descriptor);
    const VkPipelineMultisampleStateCreateInfo multisample = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VkSampleCountFlagBits(descriptor.rasterSampleCount),
        .pSampleMask = &samples,
        .alphaToCoverageEnable = descriptor.alphaToCoverageEnabled,
        .alphaToOneEnable = descriptor.alphaToOneEnabled,
    };
    // Overlapping fragments take turns, which costs a flush each, so only where one reads what the last one wrote.
    const bool ordered = fragment && (fragment->readsAttachments || fragment->ordered);
    const VkPipelineDepthStencilStateCreateInfo depthStencil = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};

    VkPipelineColorBlendAttachmentState blend[8];
    VkFormat formats[8];
    uint32_t colors = 0;
    for (uint32_t i = 0; i < 8; i++) {
        MTLRenderPipelineColorAttachmentDescriptor *attachment = descriptor.colorAttachments[i];
        formats[i] = format::info(attachment.pixelFormat).format;
        blend[i] = blendState(attachment);
        if (formats[i] != VK_FORMAT_UNDEFINED) colors = i + 1;
    }
    const VkPipelineColorBlendStateCreateInfo blendInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .flags = ordered ? VkPipelineColorBlendStateCreateFlags(VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT) : 0,
        .logicOpEnable = descriptor.logicOperationEnabled,
        .logicOp = logicOp(descriptor.logicOperation),
        .attachmentCount = colors,
        .pAttachments = blend,
    };
    const VkPipelineDynamicStateCreateInfo dynamic = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = std::size(dynamicStates),
        .pDynamicStates = dynamicStates,
    };
    const format::Info &depth = format::info(descriptor.depthAttachmentPixelFormat), &stencil = format::info(descriptor.stencilAttachmentPixelFormat);
    const VkPipelineRenderingCreateInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = colors,
        .pColorAttachmentFormats = formats,
        .depthAttachmentFormat = depth.aspects & VK_IMAGE_ASPECT_DEPTH_BIT ? depth.format : VK_FORMAT_UNDEFINED,
        .stencilAttachmentFormat = stencil.aspects & VK_IMAGE_ASPECT_STENCIL_BIT ? stencil.format : VK_FORMAT_UNDEFINED,
    };
    const VkGraphicsPipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
        .stageCount = stageCount,
        .pStages = stages,
        .pVertexInputState = &inputState,
        .pInputAssemblyState = &assembly,
        .pTessellationState = &tessellation,
        .pViewportState = &viewport,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depthStencil,
        .pColorBlendState = &blendInfo,
        .pDynamicState = &dynamic,
        .layout = _device->_gpu->layout,
    };
    if (vkCreateGraphicsPipelines(_device->_gpu->handle, VK_NULL_HANDLE, 1, &info, nullptr, &_pipeline) != VK_SUCCESS)
        return false;
    auto *vs = _vertexStage.indexed();
    auto *fs = fragment && _views == 1 && !first && _vertexStage.parts() == 1 && stageCount == 2 ?
        _fragmentStage.indexed() : nullptr;
    const auto vertexBytes = vs ? _vertexStage.indices().pushed(false, vertex.arguments.bytes()) : 0;
    const auto fragmentBytes = fs ? _fragmentStage.indices().pushed(true, fragment->arguments.bytes()) : 0;
    if ((vs || fs) && _views == 1 && !first && _vertexStage.parts() == 1 && stageCount == (fragment ? 2u : 1u) &&
        (!vs || vertexBytes) && (!fs || fragmentBytes) && adreno_direct_layout_capacity() == 224 &&
        tu_can_link_draw_records(vs ? vs : links[0].shader, fs ? fs : fragment ? links[1].shader : nullptr,
                                 vertexBytes, fragmentBytes)) {
        if (vs) links[0] = adreno::link(vs);
        if (fs) links[1] = adreno::link(fs);
        VkPipeline fast = VK_NULL_HANDLE;
        if (vkCreateGraphicsPipelines(_device->_gpu->handle, VK_NULL_HANDLE, 1, &info, nullptr, &fast) == VK_SUCCESS) {
            _indexPipeline = fast;
            if (vs) _indexPlan = _vertexStage.indices();
            if (fs) _fragmentPlan = _fragmentStage.indices();
        }
    }
    return true;
}

- (void)dealloc {
    for (VkPipeline one : {_pipeline, _indexPipeline, _object.pipeline, _mesh.pipeline})
        if (one) vkDestroyPipeline(_device->_gpu->handle, one, nullptr);
}

- (AdrenoRenderPipeline *)pipelineForCodedTextures:(uint64_t)codedTextures in:(AdrenoCommandBuffer *)commands {
    if (codedTextures == _fragment.arguments.codedTextures) return self;
    return findVariant(_coded, codedTextures, codedTextures, uncoded, commands, [&](NSError **error) {
        AdrenoRenderPipeline *made = (id)[self->_device newRenderPipelineStateWithDescriptor:self->_descriptor options:MTLPipelineOptionNone reflection:nil error:error];
        return made && made->_fragment.arguments.codedTextures == codedTextures ? made : nil;
    });
}

// As pipelineForThreadgroup: of a compute pipeline, for two functions at once.
- (AdrenoRenderPipeline *)pipelineForObjectThreadgroup:(MTLSize)object meshThreadgroup:(MTLSize)mesh in:(AdrenoCommandBuffer *)commands {
    uint64_t packed = 0;                               // the sizes that do not fit, less one: one thread always does
    bool valid = true;
    auto pack = [&](const MeshStage &stage, MTLSize size) {
        const NSUInteger threads = size.width * size.height * size.depth;
        valid &= threads && std::max({size.width, size.height, size.depth, threads}) <= shader::mostThreads;
        packed <<= 30;
        if (threads > stage.fitting) packed |= (size.width - 1) | (size.height - 1) << 10 | (size.depth - 1) << 20;
        return threads > stage.fitting;
    };
    const bool wideObject = _object.pipeline && pack(_object, object), wideMesh = pack(_mesh, mesh);
    if (!valid) {
        [commands fail:tooWide];
        return nil;
    }
    if (!wideObject && !wideMesh) return self;
    return findVariant(_wide, packed, 0, tooWide, commands, [&](NSError **error) {
        MTLRenderPipelineDescriptor *exact = [self->_descriptor copy];
        if (wideObject) exact.requiredThreadsPerObjectThreadgroup = object;
        if (wideMesh) exact.requiredThreadsPerMeshThreadgroup = mesh;
        AdrenoRenderPipeline *made = (id)[self->_device newRenderPipelineStateWithDescriptor:exact options:MTLPipelineOptionNone reflection:nil error:error];
        const bool fits = made && (!wideObject || object.width * object.height * object.depth <= made->_object.fitting) &&
                          (!wideMesh || mesh.width * mesh.height * mesh.depth <= made->_mesh.fitting);
        return fits ? made : nil;
    });
}

- (MTLResourceID)gpuResourceID { return tell(_name, self); }
- (uint64_t)commandNumber { return numberOf(_name); }
- (bool)takesVertices { return !_mesh.pipeline && !_tessellation.vertices && _views == 1; }
- (bool)drawsTo:(const MTLPixelFormat *)colors samples:(uint32_t)samples {
    for (unsigned i = 0; i < 8; i++)
        if (_descriptor.colorAttachments[i].pixelFormat != colors[i]) return false;
    return std::max<NSUInteger>(_descriptor.rasterSampleCount, 1) == std::max(samples, 1u);
}
- (NSUInteger)maxTotalThreadsPerObjectThreadgroup { return _object.pipeline ? _descriptor.maxTotalThreadsPerObjectThreadgroup ?: _object.fitting : 0; }
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup { return _mesh.pipeline ? _descriptor.maxTotalThreadsPerMeshThreadgroup ?: _mesh.fitting : 0; }
- (NSUInteger)objectThreadExecutionWidth { return _object.executionWidth; }
- (NSUInteger)meshThreadExecutionWidth { return _mesh.executionWidth; }
- (MTLSize)requiredThreadsPerObjectThreadgroup { return _object.requiredThreads; }
- (MTLSize)requiredThreadsPerMeshThreadgroup { return _mesh.requiredThreads; }
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid { return _object.pipeline ? _mostMeshThreadgroups ?: mostLaunched : 0; }

// ---- the functions that were linked, by the name of the method the base class sends each stage's to

- (id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)function {
    return handleOf(function, _descriptor.vertexLinkedFunctions, _device);
}
- (id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)function {
    return handleOf(function, _descriptor.fragmentLinkedFunctions, _device);
}
- (MTLRenderPipelineReflection *)reflection { return _reflection4 ?: [super reflection]; }
- (MTL4PipelineDescriptor *)newRenderPipelineDescriptorForSpecialization { return [_descriptor4 copy]; }
- (MTLLinkedFunctions *)linkedAtStage:(MTLRenderStages)stage __attribute__((objc_direct)) {
    switch (stage) {
        case MTLRenderStageVertex: return _descriptor.vertexLinkedFunctions;
        case MTLRenderStageFragment: return _descriptor.fragmentLinkedFunctions;
        case MTLRenderStageObject: return _descriptor.objectLinkedFunctions;
        case MTLRenderStageMesh: return _descriptor.meshLinkedFunctions;
        default: return nil;
    }
}
- (id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name stage:(MTLRenderStages)stage {
    return handleNamed(name, [self linkedAtStage:stage], _device);
}
- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function stage:(MTLRenderStages)stage {
    if (![function isKindOfClass:AdrenoBinaryFunction.class]) return nil;
    return handleOf(((AdrenoBinaryFunction *)function)->_function, [self linkedAtStage:stage], _device);
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    return [[AdrenoVisibleFunctionTable alloc] initWithDevice:_device descriptor:descriptor];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    return [[AdrenoVisibleFunctionTable alloc] initWithDevice:_device descriptor:descriptor];
}
- (id<MTLIntersectionFunctionTable>)newVertexIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor *)descriptor {
    return [[AdrenoIntersectionFunctionTable alloc] initWithDevice:_device descriptor:descriptor];
}
- (id<MTLIntersectionFunctionTable>)newFragmentIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor *)descriptor {
    return [[AdrenoIntersectionFunctionTable alloc] initWithDevice:_device descriptor:descriptor];
}

// More functions make another pipeline. The tables of this one stay good for it, for they hold names.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithAdditionalBinaryFunctions:(MTLRenderPipelineFunctionsDescriptor *)more error:(NSError **)error {
    id wider = withFunctions(_descriptor, @"vertexLinkedFunctions", more.vertexAdditionalBinaryFunctions);
    return [_device newRenderPipelineStateWithDescriptor:withFunctions(wider, @"fragmentLinkedFunctions", more.fragmentAdditionalBinaryFunctions)
                                                   error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithBinaryFunctions:(MTL4RenderPipelineBinaryFunctionsDescriptor *)more
                                                                  error:(NSError **)error {
    if (_descriptor4) {
        // Reuse the original mesh descriptor and preserve any unspecialized state.
        MTL4RenderPipelineDynamicLinkingDescriptor *links = [_linking4 copy] ?: [MTL4RenderPipelineDynamicLinkingDescriptor new];
        auto append = [](MTL4PipelineStageDynamicLinkingDescriptor *stage, NSArray *functions) {
            if (functions.count) stage.binaryLinkedFunctions = [(stage.binaryLinkedFunctions ?: @[]) arrayByAddingObjectsFromArray:functions];
        };
        append(links.vertexLinkingDescriptor, more.vertexAdditionalBinaryFunctions);
        append(links.fragmentLinkingDescriptor, more.fragmentAdditionalBinaryFunctions);
        append(links.meshLinkingDescriptor, more.meshAdditionalBinaryFunctions);
        append(links.objectLinkingDescriptor, more.objectAdditionalBinaryFunctions);
        id<MTL4Compiler> compiler = [_device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:error];
        return [compiler newRenderPipelineStateWithDescriptor:_descriptor4 dynamicLinkingDescriptor:links compilerTaskOptions:nil error:error];
    }
    MTLRenderPipelineFunctionsDescriptor *functions = [MTLRenderPipelineFunctionsDescriptor new];
    functions.vertexAdditionalBinaryFunctions = binarySources(more.vertexAdditionalBinaryFunctions, error);
    if (!functions.vertexAdditionalBinaryFunctions) return nil;
    functions.fragmentAdditionalBinaryFunctions = binarySources(more.fragmentAdditionalBinaryFunctions, error);
    if (!functions.fragmentAdditionalBinaryFunctions) return nil;
    return [self newRenderPipelineStateWithAdditionalBinaryFunctions:functions error:error];
}

// What a debugger asks for.
REFUSED_OBJECT(functionReflectionWithFunctionDescriptor:(MTLFunctionDescriptor *)descriptor stage:(MTLRenderStages)stage)
REFUSED_OBJECT(reflectionForFunctionDescriptor:(MTLFunctionDescriptor *)descriptor)
REFUSED_OBJECT(newVertexShaderDebugInfo)
REFUSED_OBJECT(newFragmentShaderDebugInfo)

@end

// ---- compute pipelines

@implementation AdrenoComputePipeline {
    AdrenoDevice *__unsafe_unretained _device;
    LoadedStage _stage;
    CommandName _name;
    MTLComputePipelineDescriptor *_descriptor;
    NSUInteger _executionWidth;
    NSUInteger _fitting;                               // the threads this code has registers for
    uint8_t _refuted;                                  // see CompileKey
    PipelineVariants<AdrenoComputePipeline *> _coded, _wide, _careful;
    std::mutex _packLock;
    std::map<uint64_t, AdrenoComputePipeline *> _packs;                                          // by shape and shader::Packed, see madeFor; nil until there is one
    uint32_t _smallGroups, _threadsSeen;               // since the last of those was asked for
    bool _asksSize;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                    descriptor:(MTLComputePipelineDescriptor *)descriptor
                        kernel:(AdrenoFunctionVariant *)kernel
                         error:(NSString **)error {
    if (!(self = [super initWithDevice:device pipelineStateDescriptor:descriptor])) return nil;
    _device = device;
    _descriptor = [descriptor copy];
    const shader::CompiledStage &compiled = kernel->_compiled;
    shader::CompileKey key = compileKey(descriptor);
    key.codedTextures = compiled.key.codedTextures;
    key.refuted = _refuted = compiled.key.refuted;
    key.packed = _packed = compiled.key.packed;
    _assumes = compiled.assumes;
    _readsApart = compiled.readsApart;
    _writesApart = compiled.writesApart;
    _readsAhead = compiled.readsAhead;
    _aheadBytes = compiled.aheadBytes;
    _asksSize = compiled.asksSize;
    _sweptBytes = compiled.sweptBytes;
    NSString *problem = linkProblem(descriptor.linkedFunctions) ?: stageProblem(kernel->_output, key);
    checkNames(descriptor.linkedFunctions, compiled);
    if (!problem && !_stage.load(device->_gpu, kernel->_output)) problem = noMemory;
    if (!problem && !makeComputePipeline(device->_gpu, _stage.link(0), &_pipeline)) problem = noMemory;
    if (problem) {
        if (error) *error = problem;
        return nil;
    }
    _kernel = _stage.interface();
    _requiredThreads = MTLSizeMake(compiled.threads[0], compiled.threads[1], compiled.threads[2]);
    _threadgroupBytes = compiled.threadgroupBytes;
    drawsEncoded |= compiled.encodedDraws;
    _executionWidth = compiled.threadExecutionWidth;
    _fitting = compiled.maxTotalThreads;
    return self;
}

- (void)dealloc {
    if (_pipeline) vkDestroyPipeline(_device->_gpu->handle, _pipeline, nullptr);
}

- (NSUInteger)maxTotalThreadsPerThreadgroup { return _descriptor.maxTotalThreadsPerThreadgroup ?: _fitting; }
- (NSUInteger)threadExecutionWidth { return _executionWidth; }
- (MTLResourceID)gpuResourceID { return tell(_name, self); }
- (uint64_t)commandNumber { return numberOf(_name); }
- (NSUInteger)staticThreadgroupMemoryLength { return _threadgroupBytes; }
- (MTLSize)requiredThreadsPerThreadgroup { return _requiredThreads; }
- (NSInteger)forwardProgressUsage { return 0; }

- (AdrenoComputePipeline *)pipelineForCodedTextures:(uint64_t)codedTextures in:(AdrenoCommandBuffer *)commands {
    if (codedTextures == _kernel.arguments.codedTextures) return self;
    return findVariant(_coded, codedTextures, codedTextures, uncoded, commands, [&](NSError **error) {
        AdrenoComputePipeline *made = (id)[self->_device newComputePipelineStateWithDescriptor:self->_descriptor
                                                                                       options:MTLPipelineOptionNone
                                                                                    reflection:nil
                                                                                         error:error];
        return made && made->_kernel.arguments.codedTextures == codedTextures ? made : nil;
    });
}

// A program that does not ask for the maximum may dispatch more threads than the code has registers for. Then the same function is compiled
// for just that size, slower but whole. What does not fit on a core even so would wait at its first barrier for ever.
- (AdrenoComputePipeline *)pipelineForThreadgroup:(MTLSize)size in:(AdrenoCommandBuffer *)commands {
    const NSUInteger threads = size.width * size.height * size.depth;
    if (threads && threads <= _fitting) return self;
    if (!threads || threads > shader::mostThreads) {
        [commands fail:tooWide];
        return nil;
    }
    const uint64_t packed = size.width | size.height << 16 | size.depth << 32;
    return findVariant(_wide, packed, _kernel.arguments.codedTextures, tooWide, commands, [&](NSError **error) {
        MTLComputePipelineDescriptor *exact = [self->_descriptor copy];
        exact.requiredThreadsPerThreadgroup = size;
        AdrenoComputePipeline *made = (id)[self->_device newComputePipelineStateWithDescriptor:exact
                                                                                       options:MTLPipelineOptionNone
                                                                                    reflection:nil
                                                                                         error:error];
        return made && threads <= made->_fitting ? made : nil;
    });
}

// Slower code that does not count on what is REFUTED.
- (AdrenoComputePipeline *)pipelineWithout:(uint32_t)refuted in:(AdrenoCommandBuffer *)commands {
    if (!(_assumes & refuted)) return self;
    const uint8_t all = _refuted | uint8_t(refuted);
    return findVariant(_careful, all, _kernel.arguments.codedTextures, @"a dispatch that the function cannot be compiled for", commands, [&](NSError **error) {
        MTLComputePipelineDescriptor *same = [self->_descriptor copy];
        same.maxTotalThreadsPerThreadgroup = self.maxTotalThreadsPerThreadgroup;                 // that code has to do for all that this has registers for
        return (AdrenoComputePipeline *)makeWithoutAssuming(all, ^id {
            return [self->_device newComputePipelineStateWithDescriptor:same options:MTLPipelineOptionNone reflection:nil error:error];
        });
    });
}

// How many small threadgroups can share a wave, see shader::Packed; none if DISPATCH does not have such.
- (shader::Packed)packingOf:(const adreno::Dispatch &)dispatch bytes:(uint32_t)bytes __attribute__((objc_direct)) {
    constexpr uint32_t wave = 64, fewest = 8;
    const uint32_t *size = dispatch.threadsPerThreadgroup, *groups = dispatch.threadgroups, threads = size[0] * size[1] * size[2];
    if (threads > wave / 2 || !std::has_single_bit(threads) || _fitting < wave) return {};
    // What the ALU reads from threadgroup memory without a load is fast only where the whole wave reads the same.
    if (_assumes & shader::LowMemoryOnly || _kernel.arguments.imageblock || groups[0] * groups[1] * groups[2] < fewest) return {};
    shader::Packed packed = {.shift = unsigned(std::countr_zero(wave / threads))};
    unsigned best = 0;
    for (unsigned i = 0; i < 3; ++i)
        if (const unsigned shift = std::min<unsigned>(std::countr_zero(groups[i]), packed.shift); shift > best) {
            best = shift;
            packed.axis = i;
        }
    packed.shift = best;
    return !best || uint64_t(bytes) << best > _device.maxThreadgroupMemoryLength ? shader::Packed{} : packed;
}

// Better code for just the threadgroups of DISPATCH, all whole. It is compiled on the side once there have been enough of them.
- (AdrenoComputePipeline *)madeFor:(const adreno::Dispatch &)dispatch bytes:(uint32_t)bytes {
    constexpr uint32_t enoughGroups = 4096, enoughThreads = 1 << 18;                             // a program that has little to do is not worth a compilation
    if (dispatch.indirect || dispatch.threadsPerGrid[0] || _packed) return nil;
    const uint32_t *size = dispatch.threadsPerThreadgroup, *groups = dispatch.threadgroups;
    const shader::Packed packed = [self packingOf:dispatch bytes:bytes];
    if (!packed.shift && (!_asksSize || _requiredThreads.width)) return nil;
    const MTLSize exact = MTLSizeMake(size[0], size[1], size[2]);
    const uint64_t shape = size[0] | size[1] << 12 | uint64_t(size[2]) << 24 | uint64_t(packed.code()) << 36;
    {
        std::lock_guard lock(_packLock);
        if (const auto known = _packs.find(shape); known != _packs.end()) return known->second;
        uint32_t &seen = packed.shift ? _smallGroups : _threadsSeen;
        const uint32_t enough = packed.shift ? enoughGroups : enoughThreads;
        const uint64_t now = uint64_t(groups[0]) * groups[1] * groups[2] * (packed.shift ? 1 : size[0] * size[1] * size[2]);
        seen += uint32_t(std::min<uint64_t>(now, enough));
        if (seen < enough) return nil;
        seen = 0;
        _packs[shape] = nil;
    }
    void (^make)(void) = ^{
        MTLComputePipelineDescriptor *same = [self->_descriptor copy];
        same.requiredThreadsPerThreadgroup = exact;
        AdrenoComputePipeline *made = makeForCodedTextures(self->_kernel.arguments.codedTextures, ^id {
            return makeWithoutAssuming(self->_refuted, ^id {
                return makePacked(packed.code(), ^id {
                    return [self->_device newComputePipelineStateWithDescriptor:same options:MTLPipelineOptionNone reflection:nil error:nil];
                });
            });
        });
        if (!made || made->_packed != packed.code() || made->_assumes & ~(self->_assumes | shader::WholeGroups)) return;
        if (made->_fitting < exact.width * exact.height * exact.depth) return;
        std::lock_guard lock(self->_packLock);
        self->_packs[shape] = made;
    };
    static dispatch_queue_t queue = dispatch_queue_create("AdrenoPack", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    dispatch_async(queue, make);
    return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function { return handleOf(function, _descriptor.linkedFunctions, _device); }
- (id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name { return handleNamed(name, _descriptor.linkedFunctions, _device); }

REFUSED_OBJECT(functionReflectionWithFunctionDescriptor:(MTLFunctionDescriptor *)descriptor)
- (id<MTLComputePipelineState>)newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>> *)more error:(NSError **)error {
    return [_device newComputePipelineStateWithDescriptor:withFunctions(_descriptor, @"linkedFunctions", more)
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:error];
}
- (MTLComputePipelineReflection *)reflection { return _reflection4 ?: [super reflection]; }
- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function {
    if (![function isKindOfClass:AdrenoBinaryFunction.class]) return nil;
    return handleOf(((AdrenoBinaryFunction *)function)->_function, _descriptor.linkedFunctions, _device);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithBinaryFunctions:(NSArray<id<MTL4BinaryFunction>> *)functions error:(NSError **)error {
    if (_descriptor4) {
        MTL4PipelineStageDynamicLinkingDescriptor *link = [_linking4 copy] ?: [MTL4PipelineStageDynamicLinkingDescriptor new];
        link.binaryLinkedFunctions = [(link.binaryLinkedFunctions ?: @[]) arrayByAddingObjectsFromArray:functions];
        id<MTL4Compiler> compiler = [_device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:error];
        return [compiler newComputePipelineStateWithDescriptor:_descriptor4 dynamicLinkingDescriptor:link compilerTaskOptions:nil error:error];
    }
    NSArray *sources = binarySources(functions, error);
    return sources ? [self newComputePipelineStateWithAdditionalBinaryFunctions:sources error:error] : nil;
}

@end

// ---- tile pipelines

@implementation AdrenoTilePipeline {
    AdrenoDevice *__unsafe_unretained _device;
    LoadedStage _stage;
    MTLTileRenderPipelineDescriptor *_descriptor;
    NSUInteger _executionWidth;
    NSUInteger _fitting;                               // the threads this code has registers for
    PipelineVariants<AdrenoTilePipeline *> _coded, _wide;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                    descriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                          tile:(AdrenoFunctionVariant *)tile
                         error:(NSString **)error {
    if (!(self = [super initWithDeviceAndTileDesc:device tilePipelineStateDescriptor:descriptor])) return nil;
    _device = device;
    _descriptor = [descriptor copy];
    // Validate the descriptor before relying on the byte-sized sample count in the tile key.
    const NSUInteger samples = descriptor.rasterSampleCount;
    NSString *problem = linkProblem(descriptor.linkedFunctions) ?: sampleCountProblem(device, samples);
    if (samples == 8) {
#pragma clang loop unroll(disable)
        for (unsigned i = 0; i < 8 && !problem; i++)
            problem = eightSampleProblem(descriptor.colorAttachments[i].pixelFormat);
    }
    if (problem) {
        if (error) *error = problem;
        return nil;
    }
    const shader::CompiledStage &compiled = tile->_compiled;
    shader::CompileKey key = tileKey(descriptor);
    key.codedTextures = compiled.key.codedTextures;
    problem = stageProblem(tile->_output, key);
    checkNames(descriptor.linkedFunctions, compiled);
    if (!problem && !_stage.load(device->_gpu, tile->_output)) problem = noMemory;
    if (!problem && !makeComputePipeline(device->_gpu, _stage.link(0), &_pipeline)) problem = noMemory;
    if (problem) {
        if (error) *error = problem;
        return nil;
    }
    _samples = key.samples;
    _tile = _stage.interface();
    _requiredThreads = MTLSizeMake(compiled.threads[0], compiled.threads[1], compiled.threads[2]);
    _threadgroupBytes = compiled.threadgroupBytes;
    _executionWidth = compiled.threadExecutionWidth;
    _fitting = compiled.maxTotalThreads;
    _usedColors = compiled.readsAttachments | compiled.writesAttachments;
    _writtenColors = compiled.writesAttachments;
    return self;
}

- (void)dealloc {
    if (_pipeline) vkDestroyPipeline(_device->_gpu->handle, _pipeline, nullptr);
}

- (NSUInteger)maxTotalThreadsPerThreadgroup { return _descriptor.maxTotalThreadsPerThreadgroup ?: _fitting; }
- (BOOL)threadgroupSizeMatchesTileSize { return _descriptor.threadgroupSizeMatchesTileSize; }
- (MTLSize)requiredThreadsPerTileThreadgroup { return _requiredThreads; }
- (NSUInteger)imageblockSampleLength { return _tile.imageblockBytes; }
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)size { return size.width * size.height * size.depth * _tile.imageblockBytes; }

- (AdrenoTilePipeline *)pipelineForCodedTextures:(uint64_t)codedTextures in:(AdrenoCommandBuffer *)commands {
    if (codedTextures == _tile.arguments.codedTextures) return self;
    return findVariant(_coded, codedTextures, codedTextures, uncoded, commands, [&](NSError **error) {
        AdrenoTilePipeline *made = (id)[self->_device newRenderPipelineStateWithTileDescriptor:self->_descriptor
                                                                                     options:MTLPipelineOptionNone
                                                                                  reflection:nil
                                                                                       error:error];
        return made && made->_tile.arguments.codedTextures == codedTextures ? made : nil;
    });
}

// As the method of a compute pipeline.
- (AdrenoTilePipeline *)pipelineForThreadgroup:(MTLSize)size in:(AdrenoCommandBuffer *)commands {
    const NSUInteger threads = size.width * size.height * size.depth;
    if (threads && threads <= _fitting) return self;
    if (!threads || threads > shader::mostThreads) {
        [commands fail:tooWide];
        return nil;
    }
    const uint64_t packed = size.width | size.height << 16 | size.depth << 32;
    return findVariant(_wide, packed, _tile.arguments.codedTextures, tooWide, commands, [&](NSError **error) {
        MTLTileRenderPipelineDescriptor *exact = [self->_descriptor copy];
        exact.requiredThreadsPerThreadgroup = size;
        AdrenoTilePipeline *made = (id)[self->_device newRenderPipelineStateWithTileDescriptor:exact
                                                                                     options:MTLPipelineOptionNone
                                                                                  reflection:nil
                                                                                       error:error];
        return made && threads <= made->_fitting ? made : nil;
    });
}

- (id)newTileRenderPipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>> *)more error:(NSError **)error {
    return [_device newRenderPipelineStateWithTileDescriptor:withFunctions(_descriptor, @"linkedFunctions", more)
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil
                                                       error:error];
}
- (MTLRenderPipelineReflection *)reflection { return _reflection4 ?: [super reflection]; }
- (MTL4PipelineDescriptor *)newRenderPipelineDescriptorForSpecialization { return [_descriptor4 copy] ?: [MTL4TileRenderPipelineDescriptor new]; }
- (id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name stage:(MTLRenderStages)stage {
    return stage == MTLRenderStageTile ? handleNamed(name, _descriptor.linkedFunctions, _device) : nil;
}
- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function stage:(MTLRenderStages)stage {
    if (stage != MTLRenderStageTile || ![function isKindOfClass:AdrenoBinaryFunction.class]) return nil;
    return handleOf(((AdrenoBinaryFunction *)function)->_function, _descriptor.linkedFunctions, _device);
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithBinaryFunctions:(MTL4RenderPipelineBinaryFunctionsDescriptor *)more
                                                                  error:(NSError **)error {
    if (_descriptor4) {
        MTL4RenderPipelineDynamicLinkingDescriptor *links = [MTL4RenderPipelineDynamicLinkingDescriptor new];
        links.tileLinkingDescriptor.preloadedLibraries = _linking4.preloadedLibraries ?: @[];
        if (_linking4) links.tileLinkingDescriptor.maxCallStackDepth = _linking4.maxCallStackDepth;
        links.tileLinkingDescriptor.binaryLinkedFunctions = [(_linking4.binaryLinkedFunctions ?: @[])
            arrayByAddingObjectsFromArray:more.tileAdditionalBinaryFunctions ?: @[]];
        id<MTL4Compiler> compiler = [_device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:error];
        return [compiler newRenderPipelineStateWithDescriptor:_descriptor4 dynamicLinkingDescriptor:links compilerTaskOptions:nil error:error];
    }
    NSArray *sources = binarySources(more.tileAdditionalBinaryFunctions, error);
    return sources ? [self newTileRenderPipelineStateWithAdditionalBinaryFunctions:sources error:error] : nil;
}
- (id)tileFunctionHandleWithFunction:(id<MTLFunction>)function { return handleOf(function, _descriptor.linkedFunctions, _device); }

@end
