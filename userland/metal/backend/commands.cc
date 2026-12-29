// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// What the GPU decides about the commands of an indirect command buffer. See shader::CommandPatch.
#include "device.h"
#include "command_steps.h"
#include "tu_cmd_buffer.h"
#include "tu_pipeline.h"
#include "tu_shader.h"
#include TU_BUILTIN_SHADERS                            // which builtin_shaders.cc wrote

namespace adreno {

bool canPatchCommands(Device *d) {
    State &s = state(d);
    std::lock_guard lock(s.commandStepMutex);
    return s.commandStep || (s.commandStep = makeOwnPipeline(d, {adreno_command_step.data, adreno_command_step.size}));
}

void patchCommands(Device *d, VkCommandBuffer commands, uint64_t patches, uint32_t count) {
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, state(d).commandStep);
    vkCmdPushConstants(commands, d->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute), sizeof patches, &patches);
    dispatch(commands, {.threadsPerThreadgroup = {command_steps::threads, 1, 1}, .threadgroups = {DIV_ROUND_UP(count, command_steps::threads), 1, 1},
                        .threadsPerGrid = {count, 1, 1}});
}

template <chip CHIP>
static void writeDispatch(tu_device *, uint32_t *words) {
    using namespace command_steps;
    memset(words, 0, 4 * shader::dispatchWords);
    words[0] = pm4_pkt7_hdr(CP_NOP, shader::dispatchWords - 1);
    words[SharedSize - 1] = pm4_pkt4_hdr(A6XX_SP_CS_CNTL_1().reg, 1);
    words[Range - 1] = pm4_pkt4_hdr(SP_CS_NDRANGE_0(CHIP).reg, 7);
    words[LastRange - 1] = pm4_pkt4_hdr(SP_CS_NDRANGE_7(CHIP).reg, 1);
    words[LastRange + 1] = pm4_pkt7_hdr(CP_EXEC_CS, 4);
}
TU_GENX(writeDispatch);

uint32_t prepareDispatch(Device *d, VkPipeline kernel, uint32_t *words, void *driverParameters) {
    const ir3_shader_variant *variant = tu_pipeline_from_handle(kernel)->shaders[MESA_SHADER_COMPUTE]->variant;
    TU_CALLX(state(d).tu, writeDispatch)(state(d).tu, words);
    const ir3_driver_params_cs parameters = {.subgroup_size = variant->info.subgroup_size,
                                             .subgroup_id_shift = util_logbase2(variant->info.subgroup_size)};
    static_assert(offsetof(ir3_driver_params_cs, num_work_groups_x) == 0 && offsetof(ir3_driver_params_cs, local_group_size_x) == 32 &&
                  sizeof parameters <= driverParameterBytes);
    memset(driverParameters, 0, driverParameterBytes);
    memcpy(driverParameters, &parameters, sizeof parameters);
    const a6xx_const_ram_mode mode = variant->constlen > 256   ? CONSTLEN_512       // as in tu6_emit_cs_shared_size
                                     : variant->constlen > 192 ? CONSTLEN_256
                                     : variant->constlen > 128 ? CONSTLEN_192
                                                               : CONSTLEN_128;
    return A6XX_SP_CS_CNTL_1_CONSTANTRAMMODE(mode) | COND(variant->local_operands, A6XX_SP_CS_CNTL_1_LOCALOPERANDS);
}

void dispatchEncoded(VkCommandBuffer commands, uint64_t words, uint64_t driverParameters) {
    tu_cmd_buffer *cmd = tu_cmd_buffer_from_handle(commands);
    // The size only decides the order in which threadgroups start.
    const tu_dispatch_info info = {.local_size = {1, 1, 1}, .commands = words, .command_dwords = shader::dispatchWords, .driver_params = driverParameters};
    TU_CALLX(cmd->device, tu_dispatch)(cmd, &info);
}

void prepareVertexBuffers(uint32_t *words, uint32_t mask) {
    u_foreach_bit (binding, mask) {
        *words = pm4_pkt4_hdr(REG_A6XX_VFD_VERTEX_BUFFER(binding), 3);
        words[1] = words[2] = words[3] = 0;
        words += shader::fetchWords;
    }
}

void bindEncodedVertexBuffers(VkCommandBuffer commands, uint64_t words, uint32_t count) {
    tu_cmd_buffer *cmd = tu_cmd_buffer_from_handle(commands);
    cmd->state.vertex_buffers.iova = words;
    cmd->state.vertex_buffers.size = shader::fetchWords * count;
    cmd->state.dirty |= TU_CMD_DIRTY_VERTEX_BUFFERS;
}

// 2^32 indices of two bytes reach 8 GB, and the kernel gives a process 6 GB of addresses from the lowest up. Turnip's own globals are
// among the first things there.
uint64_t indexWindow(Device *d) { return state(d).tu->global_bo->iova - (256ull << 20); }

void bindIndexWindow(VkCommandBuffer commands, uint64_t address, VkIndexType type) {
    tu_cmd_buffer *cmd = tu_cmd_buffer_from_handle(commands);
    vk_cmd_set_index_buffer_type(&cmd->vk, type);
    cmd->state.index_va = address;
    cmd->state.max_index_count = ~0u;
    cmd->state.index_size = type == VK_INDEX_TYPE_UINT16 ? INDEX4_SIZE_16_BIT : INDEX4_SIZE_32_BIT;
}

}  // namespace adreno
