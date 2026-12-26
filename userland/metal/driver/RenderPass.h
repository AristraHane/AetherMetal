// SPDX-License-Identifier: BSD-2-Clause-Patent
// A render pass. The draws are recorded on their own while the client encodes them, and the pass around them only when it ends: by then
// it is known what they touch and what they wait for, how the client wants the attachments stored, and which part of them is drawn to.
#pragma once
#import "CommandBuffer.h"
#import "Counters.h"
#import "MeshDraws.h"
#import "RateMap.h"
#import "Texture.h"

#include <algorithm>
#include <array>
#include <span>

NS_ASSUME_NONNULL_BEGIN

struct Attachment {
    AdrenoTexture *_Nullable texture, *_Nullable resolveTexture;        // null: nothing is attached
    NSUInteger level, slice, resolveLevel, resolveSlice;
    MTLLoadAction load;
    MTLStoreAction store;
    VkClearValue clear;
    VkResolveModeFlagBits resolveMode;                 // of depth also MIN and MAX, and stencil has that of the depth it goes with
    bool kept;                                         // for resolveFiltered, so stored in any case
    bool resolveTurned;                                // the first row lies last in resolveTexture
    AdrenoTexture *_Nullable between;                  // what the GPU resolves to instead, for a copy after the pass
};

// The draws of one encoder and what they need.
struct PassPart {
    VkCommandBuffer commands;
    Upkeep upkeep;                                     // of a parallel encoder's part; others use the command buffer's
    Accesses accesses;
    Copies copies;                                     // that the shaders use
    struct FenceUse {
        AdrenoFence *_Nullable fence;                  // null: everything before the pass
        Units units;
    };
    std::vector<FenceUse> waits, updates;
    struct Query {
        VkQueryPool pool;
        uint32_t index;
        VkDeviceSize offset;                           // in the visibility result buffer
        bool continuation;                             // the preceding hardware pass already wrote the first part
    };
    std::vector<Query> queries;
    std::vector<MeshCommands> meshes;
    struct CommandStep {                               // before the pass, see shader::CommandPatch
        uint64_t patches;
        uint32_t count;
        AdrenoMemory *__unsafe_unretained commands, *__unsafe_unretained _Nullable range;
    };
    std::vector<CommandStep> commandSteps;
    bool draws;
    VkRect2D drawn;                                    // the scissors of every draw together
    uint8_t usedColors;                                // the colour attachments that a draw may have written or read
    bool commandsMatter() const { return draws || !queries.empty(); }
};

VkRect2D join(const VkRect2D &, const VkRect2D &);

class RenderPass {
public:
    // False, with the reason, for a descriptor that cannot be a pass; drawing in what it makes then is harmless.
    bool make(MTLRenderPassDescriptor *descriptor, NSString *_Nullable *_Nonnull problem);

    // The command buffer an encoder records its draws in.
    VkCommandBuffer beginPart(adreno::Device *) const;
    void setStoreAction(MTLStoreAction, unsigned color);
    void setDepthStoreAction(MTLStoreAction action) { _depth.store = action; }
    void setStencilStoreAction(MTLStoreAction action) { _stencil.store = action; }
    // OpenGL's renderer tells only at the end of a pass what its samples go to.
    void setColorResolve(AdrenoTexture *_Nullable, NSUInteger slice, NSUInteger plane, NSUInteger level, bool turned, unsigned color);
    void setDepthResolve(AdrenoTexture *_Nullable, NSUInteger slice, NSUInteger plane, NSUInteger level, bool turned);
    void setStencilResolve(AdrenoTexture *_Nullable, NSUInteger slice, NSUInteger plane, NSUInteger level, bool turned);

    void record(AdrenoCommandBuffer *commandBuffer, std::span<PassPart *const> parts);
    // Draws PART, what there is of the pass so far, and keeps every attachment in memory, where a tile function takes it from and the
    // rest of the pass goes on with it.
    void split(AdrenoCommandBuffer *commandBuffer, PassPart *part);

    // The next part of a Metal 4 pass can belong to another command buffer. Keep even memoryless attachments until it finishes.
    void keepBetweenEncoders(bool suspend, bool resume) {
        _split = true;
        if (resume) _kept = 0xff;
        forEachAttachment([&](Attachment &one) {
            if (suspend) one.store = MTLStoreActionStore;
            if (resume) one.load = MTLLoadActionLoad;
        });
    }

    AdrenoRateMap *_Nullable rates = nil;
    uint32_t width() const { return _width; }
    uint32_t height() const { return _height; }
    bool isOpenGL() const { return _openGL; }
    // OpenGL has its first row at the bottom and what shows a layer at the top, so there it has a pass store the rows from the last to
    // the first. That is drawn upside down, with viewports, scissors, windings and what the shaders see turned to match.
    bool isTurned() const { return _turned; }
    bool hasVisibilityBuffer() const { return _visibility != nil; }
    uint32_t tileWidth() const { return _tile[0]; }
    uint32_t tileHeight() const { return _tile[1]; }
    uint32_t samples() const { return _samples; }
    uint32_t layers() const { return _layers; }
    const Attachment &color(unsigned i) const { return _color[i]; }

    // The shader, blend state and attachment fetches all use logical indices. Between parts of the pass,
    // move each whole attachment (including its load/store and resolve state) to the matching logical slot.
    using ColorMap = std::array<uint8_t, 8>;
    static constexpr ColorMap identity = {0, 1, 2, 3, 4, 5, 6, 7};
    const ColorMap &colorMap() const { return _physical; }
    unsigned logicalColor(unsigned physical) const {
        return unsigned(std::ranges::find(_physical, physical) - _physical.begin());
    }
    void remapColors(const ColorMap &next) {
        Attachment previous[8];
        std::ranges::copy(_color, previous);
        const uint8_t kept = _kept;
        _kept = _colors = 0;
        for (unsigned i = 0; i < 8; i++) {
            const unsigned old = logicalColor(next[i]);
            _color[i] = previous[old];
            if (_color[i].texture) _colors = i + 1;
            if (kept >> old & 1u) _kept |= 1u << i;
        }
        _physical = next;
    }

    // The buffer that keeps the imageblock which the application lays out itself with BYTES or fewer to a sample; nil without memory.
    AdrenoBuffer *_Nullable imageblock(AdrenoDevice *, uint32_t bytes);
    uint32_t imageblockBytes() const { return _blockBytes; }
    uint32_t imageblockLayerStride() const { return _layerStride; }
    uint32_t imageblockPitch() const { return (_width + _tile[0] - 1) / _tile[0] * _tile[0]; }

private:
    template <typename Visit> void forEachAttachment(Visit visit) {
        for (uint32_t i = 0; i < _colors; i++) visit(_color[i]);
        visit(_depth);
        visit(_stencil);
    }
    NSString *_Nullable describe(MTLRenderPassDescriptor *descriptor);  // or why it cannot be a pass
    void leaveOutUnused(uint8_t usedColors);
    VkRect2D inWholeBlocks(VkRect2D area, const adreno::Device *gpu) const;
    bool onlyLoads();                                  // drawing nothing in this pass changes nothing
    bool needsCopy(const Attachment &) const;          // of what it resolves to
    bool findBetween(AdrenoDevice *);                  // false without memory
    void copyResolved(AdrenoCommandBuffer *);
    // This GPU resolves to the first sample alone: the least and the greatest a shader finds after the pass.
    bool isFiltered(const Attachment &) const;
    bool findRows(AdrenoCommandBuffer *);              // false without memory
    void resolveFiltered(AdrenoCommandBuffer *);

    VkSampleLocationEXT _positions[8] = {};            // of the samples in a pixel, where the application chooses them
    bool _ownPositions = false;
    bool _accumulateVisibility = false;
    Attachment _color[8] = {}, _depth = {}, _stencil = {};
    ColorMap _physical = identity;
    AdrenoBuffer *_Nullable _rows = nil;               // of resolveFiltered
    PassTimes _times;
    uint32_t _colors = 0, _width = 0, _height = 0, _layers = 1;
    VkSampleCountFlagBits _samples = VK_SAMPLE_COUNT_1_BIT;
    AdrenoBuffer *_Nullable _visibility = nil;
    uint32_t _tile[2] = {32, 32}, _blockBytes = 0, _layerStride = 0;
    AdrenoBuffer *_Nullable _imageblock = nil;
    bool _openGL = false, _turned = false;
    bool _begun = false, _split = false;               // a part of it is recorded, with more to come
    uint8_t _kept = 0;                                 // the colour attachments that hold something from the parts before
};

NS_ASSUME_NONNULL_END
