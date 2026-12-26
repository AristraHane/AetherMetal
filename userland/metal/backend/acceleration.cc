// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Mesa records the build of an acceleration structure and takes its pipelines from vk_meta.c. This is as much of that as it needs, without
// a compiler: the pipelines are made before the first build, from the shaders that builtin_shaders.cc compiled.
#include "device.h"
#include "tu_shader.h"
#include "vk_meta.h"
#include TU_BUILTIN_SHADERS

namespace adreno {

// By their place in adreno_bvh_shaders. Mesa asks with no more than its device in hand, of which the process has one.
static struct {
    std::mutex mutex;
    VkPipelineLayout layout;
    VkPipeline pipelines[std::size(adreno_bvh_shaders)];
} builders;

bool canBuild(Device *d) {
    std::lock_guard lock(builders.mutex);
    builders.layout = d->layout;                       // has room for no constants of theirs, but only compiling a shader looks at that
    for (size_t i = 0; i < std::size(builders.pipelines); i++)
        if (!builders.pipelines[i] && !(builders.pipelines[i] = makeOwnPipeline(d, {adreno_bvh_shaders[i].data, adreno_bvh_shaders[i].size})))
            return false;
    return canConvert(d);
}

}  // namespace adreno

using adreno::builders;

uint64_t vk_meta_lookup_object(struct vk_meta_device *, VkObjectType type, const void *key, size_t size) {
    std::lock_guard lock(builders.mutex);
    if (type == VK_OBJECT_TYPE_PIPELINE)
        for (size_t i = 0; i < std::size(adreno_bvh_shaders); i++)
            if (adreno_bvh_shaders[i].keySize == size && !memcmp(adreno_bvh_shaders[i].key, key, size))
                return uint64_t(builders.pipelines[i]);
    return 0;
}

VkResult vk_meta_get_pipeline_layout(struct vk_device *, struct vk_meta_device *, const VkDescriptorSetLayoutCreateInfo *, const VkPushConstantRange *,
                                     const void *, size_t, VkPipelineLayout *layout) {
    std::lock_guard lock(builders.mutex);
    *layout = builders.layout;
    return VK_SUCCESS;
}

// Comes here for a pipeline that vk_meta_lookup_object does not have: canBuild was not asked, or Mesa has one more. The build then fails.
VkResult vk_meta_create_compute_pipeline(struct vk_device *, struct vk_meta_device *, const VkComputePipelineCreateInfo *, const void *, size_t,
                                         VkPipeline *pipeline) {
    *pipeline = VK_NULL_HANDLE;
    return VK_PIPELINE_COMPILE_REQUIRED;
}
