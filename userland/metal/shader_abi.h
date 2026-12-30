// SPDX-License-Identifier: BSD-2-Clause-Patent
// What compiled shaders and the code that runs them agree on. The compiler plug-in and the driver build this one file, and its
// digest is part of Metal's cache identity, so a change here empties every shader cache.
#pragma once
#include <bit>
#include <cstring>
#include <stdint.h>
#include <type_traits>
#include <vulkan/vulkan_core.h>

namespace shader {

// The GPU that shaders are compiled for. The backend opens no other.
constexpr uint32_t chipID = 0x44050a31;                // SM8850's Adreno 840 with its three slices
constexpr uint64_t ucheTrapBase = 0x1fffffffff000;

// What Metal's compiler service hands the plug-in: serialized bitcode (bit 8) of this version, in which it has already written the
// fetch of tessellation control points (3 and 4) and of a compute function's stage-in (unless 6) as buffer reads. The hardware fetches
// vertex attributes, so bit 2 is off; so is bit 5, for vertex outputs that the fragment function does not read to be left out.
constexpr int bitcodeVersion = 32023;
constexpr uint64_t serviceFlags = 1 << 3 | 1 << 4 | 1 << 8;
// OpenGL's translator calls every integer output of a vertex function unsigned, which the service then finds unlike the fragment function's
// input. With bit 5 it does not compare or number them, so the driver connects the stages, as Apple's do.
constexpr uint64_t openGLServiceFlags = serviceFlags | 1 << 5;

enum class Stage : uint8_t { Vertex, Fragment, Compute, Object, Mesh };
constexpr bool computes(Stage stage) { return stage >= Stage::Compute; }  // see MeshDraw

struct Tessellation {
    uint8_t vertices;              // of the domain: 3 triangle, 4 quad, 0 no tessellation
    uint8_t partition;             // MTLTessellationPartitionMode
    uint8_t clockwise;
    uint8_t controlPoints;
    bool operator==(const Tessellation &) const = default;
};

// How a colour attachment holds what the fragment function writes. Coded is BGR10_XR: r * 510 / 1023 + 384 / 1023, and its inverse where
// the function reads the attachment. The hardware blends the codes, so blending decides what becomes of the added constant.
enum class ColorCode : uint8_t { Plain, Coded, CodedTimesAlpha, CodedWithoutConstant };

// The bytes of threadgroup memory that the ALU can read without a load, see ir3_local.c.
constexpr uint32_t lowThreadgroupMemory = 16 << 10;

// What the compiler takes for granted of a compute function's dispatches, for the code is much better then. The driver looks at each dispatch
// and has the function compiled again, without what does not hold.
enum Assumption : uint8_t {
    LowMemoryOnly = 1,             // there is no more threadgroup memory than lowThreadgroupMemory
    WideRows = 2,                  // the width of a threadgroup is a multiple of a simdgroup, also of those at the grid's edge
    BuffersApart = 4,              // no buffer of CompiledStage::readsApart shares a byte with one of writesApart
    TallColumns = 8,               // where rows are not wide: a threadgroup is one thread wide and its height, also at the grid's edge, such a multiple
    LongParameters = 16,           // from the address of each buffer of CompiledStage::readsAhead on, aheadBytes are mapped
    WholeGroups = 32,              // where the size of a threadgroup is known: none at the edge of a grid is smaller
    EveryAssumption = 63,
};

// A wave belongs to one threadgroup, so one of 32 threads leaves half of the wave idle. Code for this many small ones, neighbours along an
// axis, runs as a single threadgroup that is so many times as deep. The bytes of threadgroup memory of each follow the record's address.
struct Packed {
    unsigned shift, axis;          // 1 << shift threadgroups
    constexpr uint8_t code() const { return uint8_t(shift | axis << 4); }
    static constexpr Packed of(uint8_t code) { return {code & 15u, unsigned(code >> 4)}; }
};
constexpr int64_t mostAhead = 1024;                       // bytes of a parameter that a shader may read without coming to where it does: that much is mapped
constexpr uint32_t packedStrideOffset = 8;             // of the push constants

// Everything outside the function itself that its machine code depends on.
struct CompileKey {
    Stage stage;
    uint8_t samples;               // fragment, tile: the raster sample count
    uint8_t amplification;         // vertex, fragment: the most views one vertex may go to
    uint8_t flipsPointCoord;       // fragment: a point's coordinate goes up, not down
    Tessellation tessellation;     // vertex
    uint16_t threads[3];           // compute: the threadgroup size the pipeline requires, or zero
    uint16_t colorCodes;           // fragment, tile: a ColorCode of two bits per colour attachment
    uint64_t codedTextures;        // fragment, compute: the textures of index 0 to 63 that TextureCodes describes
    uint8_t meshed;                // mesh: an object function launches it; fragment: a mesh function feeds it
    uint8_t tile;                  // compute: the function runs over the tiles of a render pass, see Imageblock
    uint8_t srgbColors;            // tile: the colour attachments whose descriptors leave sRGB's curve to the function
    uint8_t turns;                 // fragment: a pass may store its rows from the last to the first, see Imageblock::turnedRows
    uint8_t signedColors;          // tile: AIR erases signedness from integer imageblock operations
    uint8_t refuted;               // compute: Assumptions that do not hold
    uint8_t packed;                // compute: threadgroups of THREADS that share a wave, see Packed
    uint8_t unused;
    uint32_t varyings[32];         // vertex, mesh: CompiledStage::varyings of the fragment function

    constexpr ColorCode colorCode(unsigned attachment) const { return ColorCode(colorCodes >> 2 * attachment & 3); }
    bool operator==(const CompileKey &) const = default;
};
static_assert(std::has_unique_object_representations_v<CompileKey>);

// A texture that holds codes, not colours: a video frame or an extended range. The function samples or reads it as it lies, four codes, and
// a second plane at the same normalized coordinates through a linear filter: its red is the fourth code when it holds alpha, else its red
// and green are the second and third. Then red, green and blue are matrix * (first three codes, 1), through sRGB's curve if that is asked
// for, which goes on below zero as its mirror image; and alpha is the fourth code * alpha[0] + alpha[1].
struct TextureCodes {
    float matrix[3][4];
    float alpha[2];
    uint32_t plane;                // the heap slot of the second plane, or zero
    uint32_t planeIsAlpha;
    uint32_t srgb;
};

// The half precision factors MTL{Triangle,Quad}TessellationFactorsHalf of patch p of instance i, to be multiplied by scale, are at
// address + i * instanceStride + p * patchStride. A patch is drawn as one vertex whose index is p.
struct TessellationFactors {
    uint64_t address;
    uint32_t instanceStride, patchStride;
    float scale;
    float most;                    // where Metal clamps the scaled factors: maxTessellationFactor
    uint64_t controlPointIndices;  // of drawIndexedPatches: an address
};

// A tensor's resource ID is the address of this immutable descriptor. Strides count elements.
// A plane with no address is absent. The first is the data, the second its optional scales.
struct Tensor {
    struct Plane {
        uint64_t address, extent[16], stride[16];
        uint32_t elementBits, dataType;
    };
    Plane planes[2];
    uint32_t rank;
};

// What a compute function asks about its dispatch.
struct Grid {
    uint32_t threads[3];           // zero for a grid of whole threadgroups
    uint32_t origin[3], size[3];   // the stage-in region; a size of zero bounds nothing
    uint32_t regionAddress[2];     // or a GPU pointer to six words, aligned to four bytes
};

// The memory of a tile. The hardware's own is out of a compute shader's reach, so a tile function runs between two parts of its render pass:
// what [[color(n)]] names it reads from and writes to the attachments themselves, and a structure the application lays out itself is kept
// for the whole pass in a buffer, a pixel after the other. A compute function's imageblock lies in threadgroup memory.
struct Imageblock {
    uint64_t address;              // compute: the offset of threadgroup memory it starts at
    uint32_t bytes;                // of a sample, in a render pass
    uint32_t pitch;                // render pass: pixels in a row of the buffer, whole tiles
    uint32_t size[2];              // of a tile, or the one that the compute encoder was told
    uint32_t target[2];            // tile: the pixels that the attachments have
    uint32_t firstTile[2];         // tile
    uint32_t layer;                // tile: this layer. Fragment: last valid layer
    uint32_t colors[8];            // tile: the heap slot of each attachment
    uint32_t turnedRows;           // fragment: the rows of attachments that lie from the last to the first, or zero for those that do not
    uint64_t sampleBase;           // tile MSAA: colors[] are byte offsets from this strip's start
    uint32_t samplePitch;          // samples per strip row
    uint32_t groupCount[2];        // of the entire pass, including for a partial dispatch
    uint32_t layerStride;          // bytes per layer of explicit imageblock data, zero for a single layer
};

// Object and mesh functions run as compute shaders ahead of the render pass that draws what they make. A mesh threadgroup writes its
// vertices, primitives and indices to a slot of its own, and a generated vertex shader reads them back: a mesh draw is a list of as many
// primitives as a mesh may have, with an instance for each mesh threadgroup. What the function left out or culled lies outside every view.
//
// Object threadgroup i, counted along x first, has the payload at payloads + i * payloadBytes and writes the threadgroups it launches to
// grids[i]. Then a step of the backend, see adreno::MeshStep, places those one after another, and they are dispatched as one row.
constexpr uint32_t meshUnit = 64;  // bytes: how the memory of slots, payloads and grids is counted
struct MeshHeap {
    uint64_t address;
    uint32_t units;
    uint32_t next;                 // the first that is free; it goes on past the end, so it tells how many were asked for
};
struct LaunchedGrid {
    uint32_t threadgroups[3];
    uint32_t first;                // how many the object threadgroups before this one launched
};
struct MeshDraw {
    uint64_t slots, payloads, grids;                   // addresses
    uint64_t heap;                 // of a MeshHeap, for the steps to take memory from
    uint64_t indirect;             // of the VkDispatchIndirectCommand that the client's grid is read from, or zero
    uint32_t objects;              // object threadgroups; zero without an object function
    uint32_t payloadBytes;         // from one to the next
    uint32_t slotUnits;
    uint32_t launches;             // whether there is an object function
    VkDispatchIndirectCommand objectDispatch, meshDispatch;
    VkDrawIndirectCommand draw;
};

// What a mesh function makes, or an object function hands on.
struct MeshShape {
    uint32_t slotBytes;            // mesh; whole meshUnits
    uint32_t vertices;             // mesh: of an instance, which is corners * the most primitives
    uint32_t corners;              // mesh: of a primitive: 1 to 3
    uint32_t payloadBytes;         // of the type the function declares
    uint32_t mostThreadgroups;     // object: [[max_total_threadgroups_per_mesh_grid]], or zero
};

// The arguments of a stage, as the shader finds them: a record whose address is the stage's push constant. Bit n of a mask is the
// Metal index n. The record holds, for used indices only and in this order, a GPU address per buffer (uint64_t), then a heap slot
// per texture and per sampler and a byte offset per threadgroup buffer (uint32_t each), then the coded textures, the imageblock or
// the address of the MeshDraw, the grid and the tessellation factors.
struct Arguments {
    uint32_t buffers, writtenBuffers;
    uint64_t textures[2], writtenTextures[2];
    uint32_t samplers;             // bits 0-15 the API's, bits 16-31 the function's own constant samplers
    uint32_t threadgroupBuffers;
    uint32_t readsGrid;            // compute: the record has a Grid
    uint32_t tessellated;          // vertex: the record has TessellationFactors
    uint64_t codedTextures;        // a TextureCodes each
    uint64_t imageblock;           // fragment, compute: the record has an Imageblock
    uint64_t meshes;               // object, mesh: the record has the address of a MeshDraw

    constexpr uint32_t bufferOffset(unsigned n) const { return 8 * below(buffers, n); }
    constexpr uint32_t textureOffset(unsigned n) const {
        return 8 * std::popcount(buffers) + 4 * (n < 64 ? below(textures[0], n) : std::popcount(textures[0]) + below(textures[1], n - 64));
    }
    constexpr uint32_t samplerOffset(unsigned n) const { return textureOffset(128) + 4 * below(samplers, n); }
    constexpr uint32_t threadgroupOffset(unsigned n) const { return samplerOffset(32) + 4 * below(threadgroupBuffers, n); }
    constexpr uint32_t codesOffset(unsigned n) const { return threadgroupOffset(32) + sizeof(TextureCodes) * below(codedTextures, n); }
    constexpr uint32_t imageblockOffset() const { return (codesOffset(64) + 7) & ~7u; }
    constexpr uint32_t meshDrawOffset() const { return (codesOffset(64) + 7) & ~7u; }
    constexpr uint32_t gridOffset() const {           // no function has both
        return imageblock ? imageblockOffset() + sizeof(Imageblock) : meshes ? meshDrawOffset() + 8 : codesOffset(64);
    }
    constexpr uint32_t factorsOffset() const { return (codesOffset(64) + 7) & ~7u; }
    constexpr uint32_t bytes() const { return tessellated ? factorsOffset() + sizeof(TessellationFactors) : gridOffset() + (readsGrid ? sizeof(Grid) : 0); }

private:
    static constexpr int below(uint64_t mask, unsigned n) { return std::popcount(n < 64 ? mask & ((uint64_t(1) << n) - 1) : mask); }
};

constexpr unsigned mostThreads = 1024;                 // of a threadgroup

// An indirect command buffer in memory. Its MTLResourceID is the address of a CommandList, and the commands follow that. A pipeline's
// MTLResourceID is a number of its own.
struct CommandList {
    uint32_t count, stride;                            // of the commands
    uint32_t secondBuffers, threadgroups;              // in a command: where the fragment buffers and the threadgroup lengths begin
};
struct CommandSlot {                                   // then the addresses of its buffers and the threadgroup lengths
    enum Kind : uint32_t { None, DispatchThreadgroups, DispatchThreads, Draw, DrawIndexed16, DrawIndexed32 };
    uint32_t kind, barrier;
    uint64_t pipeline;
    uint32_t numbers[6];                               // the grid and the threadgroup; or a CommandDraw
    uint64_t indices;
};
struct CommandDraw { uint32_t primitive, count, instances, start, baseVertex, baseInstance; };
static_assert(sizeof(CommandList) == 16 && sizeof(CommandSlot) == 48 && sizeof(CommandDraw) == sizeof(CommandSlot::numbers));

constexpr unsigned primitives = 5;                     // MTLPrimitiveType
constexpr uint32_t drawVariant(uint32_t kind, uint32_t primitive) { return 1u << ((kind - CommandSlot::Draw) * primitives + primitive); }
constexpr uint32_t anyDrawVariant = (1u << 3 * primitives) - 1;
constexpr uint32_t drawVariantBytes = 32;              // a VkDrawIndirectCommand or VkDrawIndexedIndirectCommand
constexpr uint32_t dispatchWords = 19;                 // of the packets that make a dispatch, see adreno::dispatchEncoded
constexpr uint32_t fetchWords = 4;                     // of the packet that sets a vertex buffer

// A command and one pipeline it may have. The step that comes before the commands writes what the GPU then runs, if it is that pipeline.
struct CommandPatch {
    uint64_t slot;
    uint64_t range;                                    // of an MTLIndirectCommandBufferExecutionRange, or zero
    uint64_t pipeline;                                 // zero: any
    uint64_t records[2];                               // of the vertex function or kernel, and of the fragment function
    uint64_t out;                                      // draws: a draw for each variant; dispatches: the packets
    uint64_t fetches;                                  // draws: the packets of the vertex buffers
    uint64_t indexBase;                                // draws: the index buffer that is bound
    uint64_t driverParameters;                         // dispatches: an ir3_driver_params_cs, or zero
    uint64_t dispatchParameters;                       // address of six indirect dispatch words, or zero for an ICB
    uint32_t index;                                    // in the command buffer
    uint32_t variants;                                 // draws: those there are
    uint32_t buffers[2], settable[2];                  // of each record: those it has, and those the command sets
    uint32_t sources[2];                               // in the command: their addresses
    uint32_t fetched;                                  // draws: buffers that hold vertices
    uint32_t threadgroupBuffers, threadgroupOffsets;   // dispatches: of the kernel, and where in the record
    uint32_t lengths;                                  // in the command
    uint32_t declaredBytes;                            // of threadgroup memory, by the kernel
    uint32_t grid;                                     // in the record, or zero
    uint32_t threads[3];                               // of a threadgroup, where the kernel requires it, or zero
    uint32_t leastThreads, mostThreads;                // of a threadgroup it runs with
    uint32_t constantMode;                             // of SP_CS_CNTL_1
};

// Push constants: one record address per stage, so a graphics pipeline's stages never share one.
constexpr uint32_t pushConstantBytes = 16;

// What vertex amplification adds behind them, for the functions of a pipeline that has it: which view this is of how many, and what goes
// on top of the viewport and the layer that the vertex function chose. The encoder draws once for each view.
struct View { uint32_t id, count, viewport, layer; };
constexpr uint32_t viewOffset = pushConstantBytes;
constexpr uint32_t mostViews = 8;
constexpr uint32_t pushConstantBytesFor(unsigned amplification) { return pushConstantBytes + (amplification > 1 ? sizeof(View) : 0); }
constexpr uint32_t recordAddressOffset(Stage stage) { return stage == Stage::Fragment ? 8 : 0; }

// One heap of 64-byte descriptors holds every texture and sampler of the process; MTLResourceID is the slot. A texture is a slot to
// sample or read, followed by one to write each of the levels it was made to be written at. Those show a cube as an array of its faces.
// Metal permits baseResourceID + index for a pool. Its IDs count aligned groups of descriptors, not individual slots.
constexpr uint32_t poolTextureBit = 1u << 31, poolTextureShift = 4, poolTextureStride = 1u << poolTextureShift;
constexpr uint32_t poolTextureID(uint32_t slot) { return poolTextureBit | (slot >> poolTextureShift); }
constexpr uint32_t heapSlotBytes = 64;
// Integer reads do not send a sampler to the GPU. Keep each clamp-to-edge
// axis above the descriptor index so argument buffers carry it too.
constexpr uint32_t samplerSlotMask = (1u << 28) - 1;
constexpr uint32_t samplerEdge(unsigned axis) { return 1u << (28 + axis); }
constexpr uint32_t writableSlot(uint32_t texture, uint32_t level = 0) { return texture + 1 + level; }

// Ahead of them, all addresses as buffers of texels, which a shader reads several times as fast as by address. The windows begin
// 1 << windowShift apart and overlap, so that whatever lies around an address is in the same one. A window has two slots: Turnip has texels of a byte in the second.
constexpr uint32_t windowShift = 30, windows = 15, firstWindow = 16;
constexpr uint64_t windowBytes = (uint64_t(4) << windowShift) - 64;
constexpr uint32_t windowSlot(uint32_t window) { return firstWindow + 2 * window; }
constexpr uint64_t windowStart(uint32_t window) { return (uint64_t(window) << windowShift) + 64; }
// The GPU reads nothing from the texels behind the 2^31st, which of bytes are only 2 GiB. Reads of single bytes have windows of their own, closer
// together, so that at least 1792 MiB of one lie behind an address and 128 MiB ahead of it.
constexpr uint32_t byteWindowShift = 27, byteWindows = 129, firstByteWindow = firstWindow + 2 * windows;
constexpr uint64_t byteWindowBytes = (uint64_t(1) << 31) - 64;
constexpr uint32_t byteWindowSlot(uint32_t window) { return firstByteWindow + 2 * window; }
constexpr uint64_t byteWindowStart(uint32_t window) { return (uint64_t(window) << byteWindowShift) + 64; }

constexpr uint8_t filterCubic = 2;                     // VK_FILTER_CUBIC_EXT does not fit

// A sampler from either source, MTLSamplerDescriptor or a constexpr in the shader.
struct SamplerState {
    uint8_t minFilter, magFilter;                      // VkFilter, or filterCubic
    uint8_t mipmapMode;                                // VkSamplerMipmapMode
    uint8_t addressU, addressV, addressW;              // VkSamplerAddressMode
    uint8_t borderColor;                               // VkBorderColor
    uint8_t compareOp;                                 // VkCompareOp; VK_COMPARE_OP_NEVER compares nothing
    uint8_t maxAnisotropy;
    uint8_t unnormalized;
    uint8_t reduction;                                 // VkSamplerReductionMode
    uint8_t mipmapped;                                 // zero: only the first level
    float lodMin, lodMax, lodBias;
    bool operator==(const SamplerState &) const = default;
};

// What the compiler returns for a function: this, then the code of each hardware stage in turn.
// What Metal's reflection says of a pipeline's functions, by its bit there. OpenGL's renderer leaves out points that have no size.
enum PipelineFlag : uint8_t { Discards = 1 << 0, WritesSampleMask = 1 << 1, WritesDepth = 1 << 2, ReadsFramebuffer = 1 << 5, WritesPointSize = 1 << 7 };

struct CompiledStage {
    CompileKey key;                                    // the one it was compiled for
    Arguments arguments;
    uint32_t constantSamplers;
    SamplerState constantSampler[16];
    uint32_t threadgroupBytes;                         // compute: threadgroup memory the function itself declares
    uint16_t threads[3];                               // compute: the size the function or the key requires, or zero
    uint16_t threadExecutionWidth, maxTotalThreads;
    uint8_t readsAttachments;                          // fragment, tile: colour attachments it reads
    uint8_t writesAttachments;
    uint8_t flags;                                     // PipelineFlag
    uint8_t ordered;                                   // fragment: those of one pixel take turns, whatever memory they meet in
    uint32_t imageblockBytes;                          // of a pixel, where the function lays out the imageblock itself
    uint32_t vertexAttributes, floatAttributes;        // vertex: attribute indices it fetches, and those of floating point
    uint32_t varyings[32];                             // fragment, of OpenGL: hashes of its inputs' names, by location
    MeshShape mesh;                                    // object, mesh
    uint32_t encodedDraws;                             // draw variants it encodes into indirect command buffers
    uint32_t tableFunctions[32];                       // handles of the first functions linked in for tables, then zeros
    uint32_t assumes;                                  // compute: the code is only good for dispatches where these Assumptions hold
    uint32_t readsApart, writesApart;                  // compute: buffers by index, see BuffersApart
    uint32_t readsAhead, aheadBytes;                   // the same, see LongParameters
    uint32_t asksSize;                                 // compute: it asks for the size of a threadgroup, which nothing here fixes
    uint32_t sweptBytes;                               // compute: that a thread reads and writes in buffers, where it is a short way through
                                                       // without loops and gets to memory by its arguments alone; or zero
    uint32_t codeBytes[3];                             // vertex, then tessellation control and evaluation; mesh, then the generated vertex; or the one stage
};

// Optional render variant payload. The ordinary stage stays first in the cache.
namespace render_offsets {

constexpr unsigned maxGroups = 8;
constexpr unsigned keptBytes = 64;  // One CPU cache line. A longer parameter remains valid for normal GPU use.
constexpr uint32_t version = 0x33695856;  // VXi3: record stored in shared constants
constexpr uint32_t extension = 1u << 31;  // Render stages only. Standard codeBytes is left unchanged.

struct Group {
    uint32_t byte;   // Immutable u32 field in the captured parameter.
    uint32_t first;  // Smallest unsigned displacement in expressions of the form field + displacement.
    uint32_t span;   // Largest displacement minus first.
};

struct Plan {
    uint32_t tag = version, codeBytes = 0, slot = 0, count = 0;
    Group groups[maxGroups]{};

    bool valid(uint32_t buffers) const {
        if (!count) return tag == version && !slot;
        if (tag != version || slot >= 31 || !(buffers & (1u << slot)) || !count || count > maxGroups) return false;
        for (unsigned i = 0; i < count; ++i)
            if (groups[i].byte > keptBytes - sizeof(uint32_t) || groups[i].span > 4095u ||
                groups[i].first > UINT32_MAX - groups[i].span) return false;
        return true;
    }

    uint32_t bytes() const { return ((count + 3u) & ~3u) * sizeof(uint32_t); }

    uint32_t pushed(bool fragment, uint32_t width) const {
        const uint32_t limit = fragment ? 128u : 64u;
        if (tag != version || !codeBytes || !width || width > limit || count > maxGroups) return 0;
        const uint32_t packet = ((width + 15u) & ~15u) + bytes();
        return packet > limit ? 0u : packet;
    }

    // The original arithmetic is u32 addition before conversion to a 64-bit byte displacement.
    // Wrapping up to the first term is fine. Wrapping between fields needs the ordinary shader.
    bool fill(const uint8_t *data, unsigned available, uint32_t (&out)[maxGroups]) const {
        if (!data || !count || count > maxGroups || available > keptBytes) return false;
        for (unsigned i = 0; i < count; ++i) {
            const auto &g = groups[i];
            if (g.byte > available || available - g.byte < sizeof(uint32_t)) return false;
            uint32_t value;
            std::memcpy(&value, data + g.byte, sizeof(value));
            const uint32_t start = value + g.first;
            if (start > UINT32_MAX - g.span) return false;
            out[i] = start;
        }
        for (unsigned i = count; i < maxGroups; ++i) out[i] = 0;
        return true;
    }
};

static_assert(sizeof(Group) == 12 && sizeof(Plan) == 16 + 12 * maxGroups && std::is_trivially_copyable_v<Plan>);

}  // namespace render_offsets

}  // namespace shader
