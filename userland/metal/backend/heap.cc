// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "device.h"
#include "util/hash_table.h"

namespace adreno {

// What an unbound texture is read and written through is a descriptor of zeroes, so these are never given to anyone.
constexpr uint32_t emptySlots = 1 + maxLevels, firstCapacity = 1024;

size_t SamplerHash::operator()(const shader::SamplerState &state) const {
    static_assert(std::is_trivially_copyable_v<shader::SamplerState> && sizeof(shader::SamplerState) == 24, "hashed as bytes");
    return _mesa_hash_data(&state, sizeof(state));
}

uint64_t heapAddress(Device *d) { return state(d).heap.address.load(std::memory_order_acquire); }

static void *descriptor(Heap &heap, uint32_t slot) {
    return static_cast<char *>(heap.memory.contents) + size_t(slot) * shader::heapSlotBytes;
}

static bool grow(Device *d, uint32_t minimum = 0) {
    Heap &heap = state(d).heap;
    // makeHeap precedes the device's limits.
    const uint32_t limit = heap.capacity ? uint32_t(d->limits.maxBufferBytes / shader::heapSlotBytes) : firstCapacity;
    const uint32_t capacity = std::min(limit, std::max(minimum, heap.capacity ? 2 * heap.capacity : firstCapacity));
    if (capacity <= heap.capacity || capacity < minimum) return false;
    Allocation bigger;
    if (!allocate(d, VkDeviceSize(capacity) * shader::heapSlotBytes, shader::heapSlotBytes, Storage::Shared, &bigger))
        return false;
    const Allocation old = heap.memory;
    if (heap.capacity)
        memcpy(bigger.contents, old.contents, size_t(heap.touched) * shader::heapSlotBytes);
    heap.memory = bigger;
    heap.capacity = capacity;
    {
        // A job names the heap it was bound to until submit moves it to the present one, so the old one goes between two submissions.
        std::lock_guard lock(state(d).submitting);
        heap.address.store(bigger.address, std::memory_order_release);
    }
    if (old.memory)
        free(d, old);
    return true;
}

static void write(Device *d, uint32_t slot, VkDescriptorType type, const VkDescriptorDataEXT &data) {
    const VkDescriptorGetInfoEXT get = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = type, .data = data};
    vkGetDescriptorEXT(d->handle, &get, shader::heapSlotBytes, descriptor(state(d).heap, slot));
}

bool makeHeap(Device *d) {
    static_assert(shader::firstWindow == emptySlots && shader::windowStart(0));      // where Turnip takes zero for no buffer
    state(d).heap.touched = shader::byteWindowSlot(shader::byteWindows);
    if (!grow(d)) return false;
    auto window = [&](uint32_t slot, uint64_t start, uint64_t bytes) {
        const VkDescriptorAddressInfoEXT info = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, .address = start, .range = bytes};
        write(d, slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, {.pStorageBuffer = &info});
    };
    for (uint32_t i = 0; i < shader::windows; i++) window(shader::windowSlot(i), shader::windowStart(i), shader::windowBytes);
    for (uint32_t i = 0; i < shader::byteWindows; i++) window(shader::byteWindowSlot(i), shader::byteWindowStart(i), shader::byteWindowBytes);
    return true;
}

// COUNT slots in a row. They stay together, for the next one who wants as many.
static uint32_t reserve(Device *d, uint32_t count) {
    Heap &heap = state(d).heap;
    while (!heap.freed.empty() && state(d).jobs.done(heap.freed.front().first)) {
        const uint32_t slot = heap.freed.front().second;
        heap.free[heap.counts[slot]].push_back(slot);
        heap.freed.pop_front();
    }
    if (std::vector<uint32_t> &free = heap.free[count]; !free.empty()) {
        const uint32_t slot = free.back();
        free.pop_back();
        return slot;
    }
    if (heap.touched + count > heap.capacity && !grow(d, heap.touched + count))
        return 0;
    const uint32_t slot = heap.touched;
    heap.touched += count;
    heap.counts.resize(heap.touched);
    heap.counts[slot] = uint8_t(count);
    return slot;
}

uint32_t reserveTexture(Device *d, uint32_t writableLevels) {
    if (writableLevels > maxLevels) return 0;
    std::lock_guard lock(state(d).heap.mutex);
    return reserve(d, 1 + std::max(writableLevels, 1u));
}

// A pool is one range. Wait until the last job is done with it, as for individual descriptors.
uint32_t reserveTexturePool(Device *d, uint32_t entries) {
    constexpr uint32_t stride = shader::poolTextureStride;
    static_assert(1 + maxLevels == stride);
    if (!entries || entries > d->limits.maxBufferBytes / (stride * shader::heapSlotBytes)) return 0;
    const uint32_t count = entries * stride;
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    auto &ranges = heap.freePools;
    while (!heap.freedPools.empty() && state(d).jobs.done(heap.freedPools.front().job)) {
        auto [job, slot, length] = heap.freedPools.front();
        heap.freedPools.pop_front();
        auto next = ranges.lower_bound(slot);
        if (next != ranges.begin()) {
            auto previous = std::prev(next);
            if (previous->first + previous->second == slot) {
                slot = previous->first;
                length += previous->second;
                ranges.erase(previous);
            }
        }
        if (next != ranges.end() && slot + length == next->first) {
            length += next->second;
            ranges.erase(next);
        }
        ranges.emplace(slot, length);
    }
    for (auto it = ranges.begin(); it != ranges.end(); ++it) {
        const auto [slot, length] = *it;
        if (length < count) continue;
        ranges.erase(it);
        if (length > count) ranges.emplace(slot + count, length - count);
        memset(descriptor(heap, slot), 0, size_t(count) * shader::heapSlotBytes);
        return slot;
    }
    const uint32_t slot = (heap.touched + stride - 1) & ~(stride - 1);
    if (slot + count > heap.capacity && !grow(d, slot + count)) return 0;
    // The untouched tail is already zeroed by allocate.
    heap.touched = slot + count;
    heap.counts.resize(heap.touched);
    return slot;
}

void releaseTexturePool(Device *d, uint32_t base, uint32_t entries) {
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    heap.freedPools.push_back({state(d).jobs.newest(), base, entries * shader::poolTextureStride});
}

void copyTextureSlot(Device *d, uint32_t destination, uint32_t source) {
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    const uint32_t count = source ? heap.counts[source] : 0;
    assert(!(destination % shader::poolTextureStride) && destination + shader::poolTextureStride <= heap.touched && count <= 1 + maxLevels);
    if (count) memcpy(descriptor(heap, destination), descriptor(heap, source), count * shader::heapSlotBytes);
    if (count < 1 + maxLevels)
        memset(descriptor(heap, destination + count), 0, (1 + maxLevels - count) * shader::heapSlotBytes);
}

static VkFilter filter(uint8_t filter) { return filter == shader::filterCubic ? VK_FILTER_CUBIC_EXT : VkFilter(filter); }

static bool writeSampler(Device *d, const shader::SamplerState &s, void *to) {
    const VkSamplerReductionModeCreateInfo reduction = {.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
                                                        .reductionMode = VkSamplerReductionMode(s.reduction)};
    const VkSamplerCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = &reduction,
        .magFilter = filter(s.magFilter),
        .minFilter = filter(s.minFilter),
        .mipmapMode = VkSamplerMipmapMode(s.mipmapMode),
        .addressModeU = VkSamplerAddressMode(s.addressU),
        .addressModeV = VkSamplerAddressMode(s.addressV),
        .addressModeW = VkSamplerAddressMode(s.addressW),
        .mipLodBias = s.lodBias,
        .anisotropyEnable = s.maxAnisotropy > 1,
        .maxAnisotropy = float(s.maxAnisotropy),
        .compareEnable = s.compareOp != VK_COMPARE_OP_NEVER,
        .compareOp = VkCompareOp(s.compareOp),
        // Vulkan's own recipe for one level: a level of detail above zero still has to choose minFilter.
        .minLod = s.mipmapped ? s.lodMin : 0,
        .maxLod = s.mipmapped ? s.lodMax : 0.25f,
        .borderColor = VkBorderColor(s.borderColor),
        .unnormalizedCoordinates = s.unnormalized,
    };
    VkSampler sampler;
    if (vkCreateSampler(d->handle, &info, nullptr, &sampler) != VK_SUCCESS)
        return false;
    const VkDescriptorGetInfoEXT get = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = VK_DESCRIPTOR_TYPE_SAMPLER,
                                        .data = {.pSampler = &sampler}};
    vkGetDescriptorEXT(d->handle, &get, shader::heapSlotBytes, to);
    vkDestroySampler(d->handle, sampler, nullptr);
    return true;
}

uint32_t reserveSampler(Device *d, const shader::SamplerState &wanted) {
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    if (auto found = heap.samplers.find(wanted); found != heap.samplers.end()) {
        found->second.uses++;
        return found->second.slot;
    }
    const uint32_t slot = reserve(d, 1);
    if (!slot)
        return 0;
    if (!writeSampler(d, wanted, descriptor(heap, slot))) {
        heap.free[1].push_back(slot);
        return 0;
    }
    heap.samplers[wanted] = {.slot = slot, .uses = 1};
    heap.samplerAt[slot] = wanted;
    return slot;
}

void releaseSlot(Device *d, uint32_t slot) {
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    if (auto sampler = heap.samplerAt.find(slot); sampler != heap.samplerAt.end()) {
        auto shared = heap.samplers.find(sampler->second);
        if (--shared->second.uses)
            return;
        heap.samplers.erase(shared);
        heap.samplerAt.erase(sampler);
    }
    heap.freed.push_back({state(d).jobs.newest(), slot});
}

void writeTexture(Device *d, uint32_t slot, VkImageView sampled, std::span<const VkImageView> writable) {
    const VkDescriptorImageInfo read = {.imageView = sampled};
    std::lock_guard lock(state(d).heap.mutex);
    write(d, slot, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, {.pSampledImage = &read});
    if (writable.empty()) memset(descriptor(state(d).heap, shader::writableSlot(slot)), 0, shader::heapSlotBytes);
    for (uint32_t level = 0; level < writable.size(); level++) {
        const VkDescriptorImageInfo written = {.imageView = writable[level]};
        write(d, shader::writableSlot(slot, level), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, {.pStorageImage = &written});
    }
}

void writeTexelBuffer(Device *d, uint32_t slot, uint64_t address, VkDeviceSize bytes, VkFormat format) {
    const VkDescriptorAddressInfoEXT texels = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, .address = address, .range = bytes,
                                               .format = format};
    std::lock_guard lock(state(d).heap.mutex);
    write(d, slot, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, {.pUniformTexelBuffer = &texels});
    write(d, shader::writableSlot(slot), VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, {.pStorageTexelBuffer = &texels});
}

}  // namespace adreno
