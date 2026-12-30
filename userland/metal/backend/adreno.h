// SPDX-License-Identifier: BSD-2-Clause-Patent
// The GPU as the Metal driver sees it. Recording is plain Vulkan, called straight into Turnip in this image; this header has the
// parts Vulkan has no word for. Nothing here takes a lock the caller can see, and every function may be called on any thread.
#pragma once
#include <IOKit/IOKitLib.h>
#include <mach/mach_time.h>
#include <span>
#include "../shader_abi.h"
#include "coded_rows.h"
#include "instance_rows.h"

namespace adreno {

struct Limits {
    uint64_t workingSetBytes, maxBufferBytes;
    uint32_t linearTextureAlignment;                   // bytes, of address and row
    bool cachedMemory;                                 // Storage::Cached exists
};

struct Device {
    VkPhysicalDevice physical;
    VkDevice handle;
    VkPipelineLayout layout;                           // of every pipeline: the heap and the push constants of shader_abi.h
    Limits limits;
    bool textureViewMinLOD = false;
};

// The process's device, opened on the first call; null when the kernel has none.
Device *open(io_service_t accelerator);

// ---- memory

enum class Storage : uint8_t { Private, Shared, Cached, Memoryless };   // Shared is write-combined for the CPU, Cached is not

struct Block;                                          // memory that small allocations share

struct Allocation {
    VkDeviceMemory memory;
    VkDeviceSize offset, bytes;
    uint64_t address;
    void *contents;                                    // null for Private, Memoryless and surfaces
    Block *block;                                      // null for an allocation with its own memory
};

// Zeroed. Small requests share memory; large ones have their own. free may be called while the GPU still uses the memory.
bool allocate(Device *, VkDeviceSize bytes, VkDeviceSize alignment, Storage, Allocation *);
// KERN_SUCCESS, or why the kernel refused.
kern_return_t importSurface(Device *, uint32_t surfaceID, Allocation *);
kern_return_t importPages(Device *, void *pages, VkDeviceSize bytes, Allocation *);
void free(Device *, const Allocation &);
enum class Purgeable : uint8_t { Keep, Volatile, Empty };
// The state it was in: always Keep for an allocation that shares its memory. Empty, and still so, when there is no memory for it to Keep.
// Not for imports.
Purgeable setPurgeable(Device *, const Allocation &, Purgeable);

// ---- sparse images and buffers whose tiles are bound to the pages of one allocation

bool canBind(const Device *);                          // the kernel leaves tiles without memory reading zero and losing what is written
struct SparseTile { uint32_t width, height; };         // in blocks of the format, a power of two of at least four pages
// MEMORY has its own object, see allocate, and stays as it is while the image exists. For colours in two dimensions, one sample each.
VkResult makeSparseImage(Device *, const VkImageCreateInfo &, const Allocation &memory, VkImage *);
struct SparseTail {
    uint32_t firstLevel;                               // that is smaller than a tile both ways: it and those behind it are bound as one
    uint64_t offset, bytes;                            // within a layer
};
SparseTail sparseTail(VkImage, SparseTile);
struct TileBinding {
    static constexpr uint32_t nothing = UINT32_MAX;
    uint32_t level, layer, x, y;                       // in tiles; in the tail X counts its pieces of a tile's size
    uint32_t memory;                                   // which tile of the allocation, or nothing
};
// Takes effect at once, whatever the GPU is doing. False when the kernel refused some.
bool bindTiles(Device *, VkImage, SparseTile, const SparseTail &, std::span<const TileBinding>);

VkResult makeSparseBuffer(Device *, const VkBufferCreateInfo &, const Allocation &memory, VkBuffer *);
// Bind consecutive buffer tiles to the listed tiles of MEMORY (TileBinding::nothing unbinds). Returns the number bound.
size_t bindBufferTiles(VkBuffer, uint32_t tileBytes, uint32_t first, std::span<const uint32_t> tiles);

// ---- the heap of shader_abi.h

// No slot is ever zero: it reads as an unbound texture, and is the answer when there is no memory. A texture is written at up to
// maxLevels levels, each through a slot of its own (shader::writableSlot). One that may not be written has a slot that writes are lost
// in, since a shader may try. The heap keeps no view.
constexpr uint32_t maxLevels = 15;
uint32_t reserveTexture(Device *, uint32_t writableLevels);
uint32_t reserveTexturePool(Device *, uint32_t entries);
void releaseTexturePool(Device *, uint32_t base, uint32_t entries);
uint32_t reserveSampler(Device *, const shader::SamplerState &);        // equal samplers share a slot
void writeTexture(Device *, uint32_t slot, VkImageView sampled, std::span<const VkImageView> writable);
void writeTexelBuffer(Device *, uint32_t slot, uint64_t address, VkDeviceSize bytes, VkFormat);      // with one level to write
// Copy the whole texture descriptor, including its writable levels, into a slot reserved for maxLevels. A zero source clears it.
void copyTextureSlot(Device *, uint32_t destination, uint32_t source);
void releaseSlot(Device *, uint32_t slot);

// ---- shaders

// Address ranges of the primary programs in a bound pipeline, for a Metal tools capture.
struct Program {
    uint64_t address, bytes;
    VkShaderStageFlagBits stage;
};
unsigned programs(VkPipeline, std::span<Program>);

struct ShaderCode;
ShaderCode *loadShader(Device *, std::span<const uint8_t> code);        // one hardware stage of a CompiledStage
void freeShader(Device *, ShaderCode *);
// Chain it to a VkPipelineShaderStageCreateInfo whose module is null.
struct ShaderLink { VkStructureType sType; const void *pNext; void *shader; };
ShaderLink link(ShaderCode *);

// ---- recording

// A command buffer with the heap bound, ready for vkCmd calls. When the GPU has no memory for it, what is recorded goes nowhere and
// vkEndCommandBuffer fails; it is null only when the process has none either. It is submitted once.
VkCommandBuffer begin(Device *, VkCommandBufferLevel, const VkCommandBufferInheritanceInfo *);
void recycle(Device *, VkCommandBuffer);               // once its submission is done or abandoned

struct Dispatch {
    uint32_t threadsPerThreadgroup[3];
    uint32_t threadgroups[3];                          // or, when indirect is set, read from there
    uint32_t threadsPerGrid[3];                        // when not zero: a grid that need not be whole threadgroups
    uint64_t indirect;
    uint32_t threadgroupBytes;                         // all threadgroup memory, the function's own included
};
void dispatch(VkCommandBuffer, const Dispatch &);

// The memory of the GPU itself, which kernels reach by address like any other. From one submission to the next, in a render pass and
// wherever another submission may come between, it loses what it holds: keepRunning says that none may, until it is told otherwise.
constexpr uint64_t ownMemory = 0x4000000;
uint64_t ownMemoryBytes(Device *);
void keepRunning(VkCommandBuffer, bool);

// Fills the texture of the CodedRows at the address ROWS from their codes, or stores its colours there as codes. The command buffer has
// another compute pipeline and other push constants afterwards.
// Of InstanceRows: Instances writes what a build reads, UserIDs adds to the structure what the build left out. WIDTH is the number there
// are at most. Matrix writes one matrix of three rows of 4 from one of Metal's.
// Lines copies memory, given LineRows. Times turns WIDTH timestamps into nanoseconds, given TimeRows. Samples resolves depth and stencil, given SampleRows.
enum class Conversion : uint8_t { Decode, Encode, Instances, UserIDs, Matrix, Times, Samples, Visibility, Serialize, Deserialize, Measure, TileFloat, TileUInt, TileInt, Lines, Count };
bool canConvert(Device *);                             // before convert; false when there is no memory for its pipelines
VkPipeline tileRestore(Device *, VkFormat, uint32_t samples, Conversion);
void restoreTile(Device *, VkCommandBuffer, VkPipeline, VkImageView, VkRect2D, uint64_t rows);
void convert(Device *, VkCommandBuffer, Conversion, uint64_t rows, uint32_t width, uint32_t height);

// The steps between the dispatches of a draw with object or mesh functions, given the address of its shader::MeshDraw. Prepare reads the
// client's grid and takes memory for it; Gather comes once the object threadgroups are done. Both leave a grid or instances of zero where
// the MeshHeap has no more memory. The command buffer has another compute pipeline and other push constants afterwards.
enum class MeshStep : uint8_t { Prepare, Gather };
bool canStepMeshes(Device *);                          // before meshStep; false when there is no memory for its pipelines
void meshStep(Device *, VkCommandBuffer, MeshStep, uint64_t draw);

// The step before commands a shader encoded, given the address of COUNT shader::CommandPatches: it writes what the commands need. The command
// buffer has another compute pipeline and other push constants afterwards.
bool canPatchCommands(Device *);                       // before patchCommands; false when there is no memory for its pipeline
void patchCommands(Device *, VkCommandBuffer, uint64_t patches, uint32_t count);
// Fills the shader::dispatchWords and the driver's parameters of a dispatch with what does nothing. Returns a CommandPatch's constantMode.
constexpr uint32_t driverParameterBytes = 64;          // at an address that is a multiple of 16
uint32_t prepareDispatch(Device *, VkPipeline kernel, uint32_t *words, void *driverParameters);
void dispatchEncoded(VkCommandBuffer, uint64_t words, uint64_t driverParameters);       // of the pipeline that is bound
// The same for the shader::fetchWords of each vertex buffer in MASK; COUNT is how many there are. The strides stay as they are bound.
void prepareVertexBuffers(uint32_t *words, uint32_t mask);
void bindEncodedVertexBuffers(VkCommandBuffer, uint64_t words, uint32_t count);
uint64_t indexWindow(Device *);                        // below every buffer, and within what the indices of a draw reach
void bindIndexWindow(VkCommandBuffer, uint64_t address, VkIndexType);                   // of all the memory from there on

// Before vkCmdBuildAccelerationStructuresKHR, vkCmdCopyAccelerationStructureKHR and the conversions that go with them; false when there is no
// memory for their pipelines.
bool canBuild(Device *);

// ---- running

struct Queue;
Queue *makeQueue(Device *);
void freeQueue(Device *, Queue *);

struct Event;                                          // a timeline; other processes may share it
Event *makeEvent(Device *, uint64_t value);
Event *openEvent(Device *, mach_port_t);
mach_port_t exportEvent(Device *, Event *);
uint64_t value(const Event *);
void signal(Device *, Event *, uint64_t value);
void freeEvent(Device *, Event *);

struct EventPoint { Event *event; uint64_t value; };
struct SurfaceUse { VkDeviceMemory surface; bool written; };

// True if the whole submission was accepted. Advance THROUGH to the last accepted job even if a later job was refused.
// Leave it unchanged when nothing reached the GPU. Without commands, the work is done as soon as its waits are.
bool submit(Device *, Queue *, std::span<const VkCommandBuffer>, std::span<const SurfaceUse>, std::span<const EventPoint> waits,
            std::span<const EventPoint> signals, uint64_t &through);

uint64_t completed(const Queue *);                     // read from memory, no system call
uint64_t newestFault(const Queue *);                   // the newest value whose work hung or faulted
bool wait(Device *, const Queue *, uint64_t value, uint64_t deadline);  // mach_absolute_time; false when it passes or the GPU is lost
bool wait(Device *, const Event *, uint64_t value, uint64_t deadline);  // the same
constexpr size_t mostWaitPoints = 255;                 // that one call to the kernel can name
bool waitAny(Device *, std::span<const EventPoint>);   // sleeps at once, until one is reached; false when the GPU is lost
uint64_t hostTime(const Device *, uint64_t timestamp);                  // of what vkCmdWriteTimestamp2 wrote, as mach_absolute_time
uint64_t nanoseconds(const Device *, uint64_t timestamp);               // the same, as clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
uint64_t firstNanosecond(const Device *);              // of a timestamp of 0; it may lie before the clock's own start
bool lost(const Device *);

// ---- windows of OpenGL, which the window server's library opens in this process: GpuWindow in gpu_abi.h

struct Window { uint32_t id, mode, width, height; };
bool findWindow(Device *, uint32_t id, Window *);
// HELD becomes the image INDEX, 0 or 1, that the window has: SURFACE unless that is zero. False when the window is gone or has another
// size than WINDOW says.
bool windowImage(Device *, const Window &window, uint32_t index, uint32_t surfaceID, uint32_t *held);

}  // namespace adreno
