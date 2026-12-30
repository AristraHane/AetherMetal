// SPDX-License-Identifier: BSD-2-Clause-Patent
// What a client has bound for one stage, and how it becomes the record the stage's function reads. A set costs a store and a flag; a
// draw or dispatch after one writes a new record with exactly what the function uses.
#pragma once
#import "Buffer.h"
#import "Hazards.h"
#import "Pipeline.h"
#import "States.h"
#import "Texture.h"
#import "Upkeep.h"

NS_ASSUME_NONNULL_BEGIN

struct BoundBuffer {
    uint64_t address;
    VkBuffer handle;
    VkDeviceSize offset;
    AdrenoMemory *__unsafe_unretained _Nullable memory;                 // null for bytes given by value
    uint32_t stride;                                   // of its elements, when the pipeline leaves that to the encoder
    uint64_t length;                                   // of the whole buffer, which begins OFFSET ahead of the address; zero: unknown
};

class StageArguments {
public:
    // The callers have put the objects in the command buffer's upkeep, so the table holds plain pointers.
    void setBuffer(AdrenoBuffer *_Nullable buffer, NSUInteger offset, NSUInteger index, NSUInteger stride = 0) {
        editBuffer(index) = buffer ? BoundBuffer{buffer->_address + offset, buffer->_buffer, offset, buffer->_memory, uint32_t(stride), buffer->_length} : BoundBuffer{};
        _changed = true;
    }
    void setBufferOffset(NSUInteger offset, NSUInteger index) {
        BoundBuffer &bound = editBuffer(index);
        bound.address += offset - bound.offset;
        bound.offset = offset;
        _changed = true;
    }
    void setBytes(const Slice &slice, NSUInteger index, NSUInteger stride = 0) {
        editBuffer(index) = {slice.address, slice.buffer, slice.offset, nil, uint32_t(stride), 0};
        _changed = true;
    }
    // Keep a small CPU copy of the newest by-value binding. Take the prefix
    // from the caller once, then write it to the upload slice. Never read write-combined memory.
    void setInlineBytes(Upkeep &upkeep, const void *data, NSUInteger length, NSUInteger index, NSUInteger stride = 0) {
        Slice slice = upkeep.allocate(length);
        const unsigned bytes = unsigned(std::min<NSUInteger>(length, sizeof _byValue));
        if (bytes) {
            memcpy(_byValue, data, bytes);
            memcpy(slice.contents, _byValue, bytes);
        }
        if (length > bytes)
            memcpy(static_cast<uint8_t *>(slice.contents) + bytes, static_cast<const uint8_t *>(data) + bytes, length - bytes);
        setBytes(slice, index, stride);
        _valueSlot = unsigned(index);
        _valueBytes = bytes;
    }

    template <class Plan, size_t N>
    bool inlineOffsets(const Plan &plan, uint32_t buffers, uint32_t (&words)[N]) const {
        if (!plan.count) {
            if (!plan.valid(buffers)) return false;
            for (uint32_t left = buffers; left; left &= left - 1)
                if (!_buffers[std::countr_zero(left)].address) return false;
            return true;
        }
        if (!_valueBytes || _valueSlot != plan.slot || !plan.valid(buffers) ||
            _buffers[_valueSlot].memory || !_buffers[_valueSlot].handle) return false;
        for (uint32_t left = buffers; left; left &= left - 1)
            if (!_buffers[std::countr_zero(left)].address) return false;
        return plan.fill(_byValue, _valueBytes, words);
    }
    // What a function takes in place of a buffer.
    void setTextureSlot(uint32_t slot, NSUInteger index, AdrenoTextureViewSlot *_Nullable entry = nil) {
        setTexture(nil, index);
        _slots[index] = slot;
        if (entry) {
            if (!_poolEntries) _poolEntries = [NSMutableDictionary new];
            _poolEntries[@(index)] = entry;
        }
    }
    // All that an argument table can hold, of OTHER; the threadgroup memory stays.
    void takeBindings(const StageArguments &other, Upkeep &upkeep) {
        _valueBytes = 0;
        // Unedited slots stay zero. Visit both masks so that changing to a
        // smaller table also overwrites the old high bindings with zeros.
        std::copy_n(other._buffers, std::max(_bufferEnd, other._bufferEnd), _buffers);
        _bufferEnd = other._bufferEnd;

        const unsigned textures = std::max(_textureEnd, other._textureEnd);
        if (textures) {
            std::copy_n(other._textures, textures, _textures);
            std::copy_n(other._slots, textures, _slots);
            _textureEnd = other._textureEnd;
            // The table may replace a binding as soon as the draw or dispatch is encoded.
            // Keep the original ascending order, including across the two ranges.
            for (unsigned i = 0; i < _textureEnd; ++i)
                if (_textures[i]) upkeep.retain(_textures[i]);
        }
        if (_highBuffers | other._highBuffers | _textureBlocks | other._textureBlocks) {
            forEachBit(unsigned(_highBuffers | other._highBuffers), [&](unsigned bit) {
                _buffers[lowBuffers + bit] = other._buffers[lowBuffers + bit];
            });
            _highBuffers = other._highBuffers;
            for (uint32_t mask = _textureBlocks | other._textureBlocks; mask; mask &= mask - 1) {
                const unsigned first = unsigned(std::countr_zero(mask)) * texturesPerBlock;
                std::copy_n(other._textures + first, texturesPerBlock, _textures + first);
                std::copy_n(other._slots + first, texturesPerBlock, _slots + first);
                // Keep a single retain loop even when the block size is constant.
#pragma clang loop unroll(disable)
                for (unsigned i = first; i < first + texturesPerBlock; ++i)
                    if (_textures[i]) upkeep.retain(_textures[i]);
            }
            _textureBlocks = other._textureBlocks;
        }
        std::copy_n(other._samplers, 16, _samplers);
        _coded = other._coded;
        // Pool IDs select the pool descriptor. Keep the view as well for hazard tracking and texture conversions.
        for (NSNumber *key in other._poolEntries) {
            AdrenoTextureViewSlot *entry = other._poolEntries[key];
            AdrenoTexture *view = entry.texture;
            upkeep.retain((id)entry);
            if (view) upkeep.retain(view);
            setTexture(view, key.unsignedIntegerValue);
            _slots[key.unsignedIntegerValue] = entry.slot;
        }
        _changed = true;
    }
    void setAddress(uint64_t address, AdrenoMemory *_Nullable memory, NSUInteger index) {
        editBuffer(index) = {address, VK_NULL_HANDLE, 0, memory, 0, 0};
        _changed = true;
    }
    void setStride(NSUInteger stride, NSUInteger index) { editBuffer(index).stride = uint32_t(stride); }
    void setTexture(AdrenoTexture *_Nullable texture, NSUInteger index) {
        if (_poolEntries) [_poolEntries removeObjectForKey:@(index)];
        if (index >= _textureEnd) {
            if (index < lowTextures) _textureEnd = uint8_t(index + 1);
            else _textureBlocks |= 1u << (index / texturesPerBlock);
        }
        _textures[index] = texture;
        _slots[index] = 0;
        if (index < 64) {
            const uint64_t bit = uint64_t(1) << index;
            _coded = texture && texture->_codes ? _coded | bit : _coded & ~bit;
        }
        _changed = true;
    }
    void setSampler(uint32_t slot, NSUInteger index) {
        _samplers[index] = slot;
        _changed = true;
    }
    void setThreadgroupMemory(uint32_t bytes, NSUInteger index) {
        _threadgroupBytes[index] = bytes;
        _changed = true;
    }

    const BoundBuffer &buffer(unsigned index) const { return _buffers[index]; }
    AdrenoTexture *_Nullable texture(unsigned index) const { return _textures[index]; }
    // The textures the function uses that hold codes.
    uint64_t coded(const shader::Arguments &arguments) const { return _coded & arguments.textures[0]; }

    bool changed() const { return _changed; }
    void rewrite() { _changed = true; }

    // Writes a record and returns its address.
    struct OwnAddress {
        uint64_t operator()(const BoundBuffer &buffer) const { return buffer.address; }
    };
    template <class AddressOf = OwnAddress>
    uint64_t write(Upkeep &upkeep, const StageInterface &stage, const shader::Grid *_Nullable grid, uint32_t threadgroupStart,
                   const shader::TessellationFactors *_Nullable factors = nullptr, uint64_t meshDraw = 0,
                   const shader::Imageblock *_Nullable imageblock = nullptr,
                   const uint32_t *_Nullable indices = nullptr, uint32_t indexBytes = 0, void *_Nullable direct = nullptr,
                   const AddressOf &addressOf = {}) {
        const shader::Arguments &arguments = stage.arguments;
        const uint32_t bytes = arguments.bytes();
        _changed = false;
        if (!bytes) return 0;
        const uint32_t suffix = (bytes + 15u) & ~15u;
        const Slice record = direct ? Slice{direct, 0, VK_NULL_HANDLE, 0} :
                                     upkeep.allocate(indexBytes ? suffix + indexBytes : bytes);
        auto *address = static_cast<uint64_t *>(record.contents);
        forEachBit(arguments.buffers, [&](unsigned i) { *address++ = addressOf(_buffers[i]); });
        auto *word = reinterpret_cast<uint32_t *>(address);
        for (int half = 0; half < 2; half++)
            forEachBit(arguments.textures[half], [&](unsigned i) {
                const AdrenoTexture *texture = _textures[64 * half + i];
                const uint32_t slot = _slots[64 * half + i];
                *word++ = slot || !texture ? slot : texture->_slot;
            });
        for (int half = 0; half < 2; half++)
            forEachBit(arguments.writtenTextures[half], [&](unsigned i) {
                const AdrenoTexture *texture = _textures[64 * half + i];
                if (texture && !texture->_shadersWrite)
                    logRefusal([NSString stringWithFormat:@"a shader's writes to a texture of pixel format %lu, usage %#lx",
                                                          texture->_shape.pixelFormat, texture->_shape.usage]);
            });
        forEachBit(arguments.samplers, [&](unsigned i) { *word++ = i < 16 ? _samplers[i] : stage.constantSamplers[i - 16]; });
        forEachBit(arguments.threadgroupBuffers, [&](unsigned i) {
            *word++ = threadgroupStart;
            threadgroupStart += (_threadgroupBytes[i] + 15) & ~15u;
        });
        forEachBit(arguments.codedTextures, [&](unsigned i) {
            memcpy(word, _textures[i]->_codes.get(), sizeof(shader::TextureCodes));
            word += sizeof(shader::TextureCodes) / sizeof *word;
        });
        auto *contents = static_cast<char *>(record.contents);
        if (arguments.meshes) memcpy(contents + arguments.meshDrawOffset(), &meshDraw, sizeof meshDraw);
        if (arguments.imageblock && imageblock) memcpy(contents + arguments.imageblockOffset(), imageblock, sizeof *imageblock);
        if (arguments.readsGrid) memcpy(contents + arguments.gridOffset(), grid, sizeof *grid);
        if (factors) memcpy(contents + arguments.factorsOffset(), factors, sizeof *factors);
        if (indexBytes) memcpy(contents + suffix, indices, indexBytes);
        return record.address;
    }

    // Whether one of the buffers READ may lead to bytes of one of WRITTEN.
    bool overlap(uint32_t read, uint32_t written) const {
        for (uint32_t left = read; left; left &= left - 1) {
            const BoundBuffer &a = _buffers[std::countr_zero(left)];
            if (!a.memory) continue;                   // nothing, or bytes given by value
            const uint64_t start = a.address - a.offset;
            for (uint32_t others = written; others; others &= others - 1) {
                const BoundBuffer &b = _buffers[std::countr_zero(others)];
                const uint64_t from = b.address - b.offset;
                if (a.memory == b.memory && (!a.length || !b.length || (start < from + b.length && from < start + a.length))) return true;
            }
        }
        return false;
    }

    // Whether BYTES from the start of each of the BUFFERS on are mapped.
    bool reach(uint32_t buffers, uint32_t bytes) const {
        for (uint32_t left = buffers; left; left &= left - 1) {
            const BoundBuffer &a = _buffers[std::countr_zero(left)];
            if (!a.address || (!a.memory && a.handle)) continue;            // code reads the record in place of nothing; Upkeep leaves room behind values
            if ((a.address & (vm_page_size - 1)) + bytes > vm_page_size && a.offset + bytes > a.length) return false;
        }
        return true;
    }

    // Threadgroup memory bound for the function, on top of what it declares.
    uint32_t threadgroupBytes(const shader::Arguments &arguments) const {
        uint32_t bytes = 0;
        forEachBit(arguments.threadgroupBuffers, [&](unsigned i) { bytes += (_threadgroupBytes[i] + 15) & ~15u; });
        return bytes;
    }

    // Calls VISIT(memory, written) for what the function can reach through its arguments.
    template <typename Visit> void forEachMemory(const shader::Arguments &arguments, Visit visit) const {
        forEachBit(arguments.buffers, [&](unsigned i) {
            if (_buffers[i].memory) visit(_buffers[i].memory, arguments.writtenBuffers >> i & 1);
        });
        forEachTexture(arguments, [&](AdrenoTexture *__unsafe_unretained texture, bool written) {
            visit(texture->_memory, written);
            if (texture->_second) visit(texture->_second->_memory, false);
        });
    }
    // Calls VISIT(texture, written) for the function's textures that are copies, see AdrenoTexture.
    template <typename Visit> void forEachCopy(const shader::Arguments &arguments, Visit visit) const {
        forEachTexture(arguments, [&](AdrenoTexture *__unsafe_unretained texture, bool written) {
            if (texture->_copied) visit(texture, written);
        });
    }

private:
    template <typename Visit> void forEachTexture(const shader::Arguments &arguments, Visit visit) const {
        for (int half = 0; half < 2; half++)
            forEachBit(arguments.textures[half], [&](unsigned i) {
                AdrenoTexture *__unsafe_unretained texture = _textures[64 * half + i];
                if (texture) visit(texture, arguments.writtenTextures[half] >> i & 1);
            });
    }

    BoundBuffer &editBuffer(NSUInteger index) {
        if (index == _valueSlot) _valueBytes = 0;
        if (index >= _bufferEnd) {
            if (index < lowBuffers) _bufferEnd = uint8_t(index + 1);
            else _highBuffers |= uint16_t(1u << (index - lowBuffers));
        }
        return _buffers[index];
    }

    unsigned _valueSlot = 0, _valueBytes = 0;
    uint8_t _byValue[64] = {};
    BoundBuffer _buffers[31] = {};
    AdrenoTexture *__unsafe_unretained _Nullable _textures[128] = {};
    NSMutableDictionary<NSNumber *, AdrenoTextureViewSlot *> *_Nullable _poolEntries = nil;
    uint32_t _slots[128] = {};                          // of textures known by their names alone, which an argument table has
    uint32_t _samplers[16] = {};
    uint32_t _threadgroupBytes[31] = {};
    static constexpr unsigned lowBuffers = 16, lowTextures = 16, texturesPerBlock = 4;
    uint32_t _textureBlocks = 0;                      // edited groups above the low prefix
    uint64_t _coded = 0;
    bool _changed = true;
    // End of each low prefix and individual high buffer slots. Nil bindings,
    // direct descriptor IDs and stride-only edits participate in the same bookkeeping.
    uint8_t _textureEnd = 0, _bufferEnd = 0;
    uint16_t _highBuffers = 0;
};

NS_ASSUME_NONNULL_END
