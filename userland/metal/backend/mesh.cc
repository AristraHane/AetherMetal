// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "device.h"
#include "mesh_steps.h"
#include "tu_shader.h"
#include TU_BUILTIN_SHADERS                            // which builtin_shaders.cc wrote

namespace adreno {

bool canStepMeshes(Device *d) {
    State &s = state(d);
    std::lock_guard lock(s.meshStepsMutex);
    for (size_t i = 0; i < std::size(s.meshSteps); i++)
        if (!s.meshSteps[i] && !(s.meshSteps[i] = makeOwnPipeline(d, {adreno_mesh_steps[i].data, adreno_mesh_steps[i].size})))
            return false;
    return true;
}

void meshStep(Device *d, VkCommandBuffer commands, MeshStep step, uint64_t draw) {
    const uint32_t threads = step == MeshStep::Gather ? mesh_steps::threads : 1;
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, state(d).meshSteps[size_t(step)]);
    vkCmdPushConstants(commands, d->layout, VK_SHADER_STAGE_ALL, shader::recordAddressOffset(shader::Stage::Compute), sizeof draw, &draw);
    dispatch(commands, {.threadsPerThreadgroup = {threads, 1, 1}, .threadgroups = {1, 1, 1},
                        .threadgroupBytes = step == MeshStep::Gather ? threads * 4 : 0});
}

}  // namespace adreno
