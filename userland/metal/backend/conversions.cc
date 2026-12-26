// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "device.h"
#include "tu_shader.h"
#include TU_BUILTIN_SHADERS                            // which builtin_shaders.cc wrote

namespace adreno {

VkPipeline makeOwnPipeline(Device *d, std::span<const uint8_t> code) {
    ShaderCode *shader = loadShader(d, code);
    if (!shader)
        return VK_NULL_HANDLE;
    const ShaderLink stage = link(shader);
    const VkComputePipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &stage, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .pName = "main"},
        .layout = d->layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    vkCreateComputePipelines(d->handle, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    freeShader(d, shader);                             // the pipeline has its own reference
    return pipeline;
}

bool canConvert(Device *d) {
    static_assert(std::size(adreno_conversions) == size_t(Conversion::Count));
    State &s = state(d);
    std::lock_guard lock(s.conversionsMutex);
    for (size_t i = 0; i < std::size(s.conversions); i++)
        if (!s.conversions[i] && !(s.conversions[i] = makeOwnPipeline(d, {adreno_conversions[i].data, adreno_conversions[i].size})))
            return false;
    return true;
}

void convert(Device *d, VkCommandBuffer commands, Conversion conversion, uint64_t rows, uint32_t width, uint32_t height) {
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, state(d).conversions[size_t(conversion)]);
    vkCmdPushConstants(commands, d->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute), sizeof rows, &rows);
    constexpr uint32_t side = conversionThreads;
    dispatch(commands, {.threadsPerThreadgroup = {side, side, 1}, .threadsPerGrid = {width, height, 1}});
}

// Restore a strip of sample data through a regular attachment. Storage writes to
// multisampled images are not supported, but a fragment may run once per sample.
VkPipeline tileRestore(Device *d, VkFormat format, uint32_t samples, Conversion conversion) {
    State &s = state(d);
    std::lock_guard lock(s.conversionsMutex);
    auto &pipeline = s.tilePipelines[std::make_pair(format, samples)];
    if (pipeline) return pipeline;
    const unsigned variant = unsigned(conversion) - unsigned(Conversion::TileFloat);
    if (variant >= 3) return VK_NULL_HANDLE;
    ShaderCode *shaders[2] = {};
    ShaderLink links[2] = {};
    VkPipelineShaderStageCreateInfo stages[2] = {};
    for (unsigned i = 0; i < 2; ++i) {
        const auto &program = adreno_tile_programs[2 * variant + i];
        if (!(shaders[i] = loadShader(d, {program.data, program.size}))) {
            if (i) freeShader(d, shaders[0]);
            return VK_NULL_HANDLE;
        }
        links[i] = link(shaders[i]);
        stages[i] = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &links[i],
                     .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT, .pName = "main"};
    }
    const VkPipelineVertexInputStateCreateInfo inputs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo assembly = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkPipelineViewportStateCreateInfo viewport = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                                       .viewportCount = 1, .scissorCount = 1};
    const VkPipelineRasterizationStateCreateInfo raster = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                          .lineWidth = 1.0f};
    const VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VkSampleCountFlagBits(samples), .sampleShadingEnable = VK_TRUE, .minSampleShading = 1.0f};
    const VkPipelineDepthStencilStateCreateInfo depth = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    const VkPipelineColorBlendAttachmentState color = {.colorWriteMask = 15};
    const VkPipelineColorBlendStateCreateInfo blend = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                                      .attachmentCount = 1, .pAttachments = &color};
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                                     .dynamicStateCount = 2, .pDynamicStates = states};
    const VkPipelineRenderingCreateInfo rendering = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                                     .colorAttachmentCount = 1, .pColorAttachmentFormats = &format};
    const VkGraphicsPipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering,
        .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, .stageCount = 2, .pStages = stages,
        .pVertexInputState = &inputs, .pInputAssemblyState = &assembly, .pViewportState = &viewport,
        .pRasterizationState = &raster, .pMultisampleState = &ms, .pDepthStencilState = &depth,
        .pColorBlendState = &blend, .pDynamicState = &dynamic, .layout = d->layout,
    };
    const auto result = vkCreateGraphicsPipelines(d->handle, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    for (auto *one : shaders) freeShader(d, one);
    if (result != VK_SUCCESS) pipeline = VK_NULL_HANDLE;
    return pipeline;
}

void restoreTile(Device *d, VkCommandBuffer commands, VkPipeline pipeline, VkImageView target, VkRect2D rect, uint64_t rows) {
    const VkRenderingAttachmentInfo color = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = target, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };
    const VkRenderingInfo rendering = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = rect,
                                       .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &color};
    const VkViewport view = {float(rect.offset.x), float(rect.offset.y), float(rect.extent.width), float(rect.extent.height), 0, 1};
    vkCmdBeginRendering(commands, &rendering);
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdSetViewport(commands, 0, 1, &view);
    vkCmdSetScissor(commands, 0, 1, &rect);
    vkCmdPushConstants(commands, d->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Fragment), sizeof rows, &rows);
    vkCmdDraw(commands, 3, 1, 0, 0);
    vkCmdEndRendering(commands);
}

}  // namespace adreno
