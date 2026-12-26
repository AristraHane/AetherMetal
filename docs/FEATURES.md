<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# What is supported, and what is not

The driver reports `MTLGPUFamilyApple1` to `Apple7`, `Mac1` and `Mac2`, `Common1` to `Common3`, `Metal3` and `Metal4`.
The [tests](TESTING.md) cover specific features on one device. A refusal can appear on the process's standard error in this form.

```
Adreno Metal: refused: <program>: <what>
```

## Added here

Upstream TurnipMetal at v0.15.0 refuses these or has only part of them. Most have a test in
[`tests/app`](../tests/app), named in the last column.

| Feature | What works | Tests |
| --- | --- | --- |
| Ray tracing | Acceleration structures of triangles and bounding boxes, one level or instances; build, refit, copy, compact; intersectors, ray queries, intersection function tables; rays from kernels and fragment functions | `ray.*` |
| Mesh shaders | Object and mesh functions, payloads, fragment inputs per primitive, direct and indirect draws | `mesh.*` |
| Tile shaders | Layered explicit and implicit imageblocks, colour coverage masks, multisampling, tile memory and raster order groups | `tile.*`, `metal4.tile_ms` |
| Function pointers | Visible function tables, linked functions, binary functions, from kernels and render pipelines | `fptr.*` |
| Dynamic libraries | `MTLDynamicLibrary` made, written to a file and read back; preloaded libraries; install names | `core.dynamic_library` |
| Indirect command buffers | Encoded by kernels as well as by the CPU: draws and dispatches | `icb.*`, `render.icb`, `compute.icb` |
| Indirect stage-in | GPU-written grid origins and extents, returning to a direct region on the next dispatch | `compute.indirect_region` |
| Sparse textures | Sparse heaps, mappings made and taken away, mips, residency in shaders (`sparse_sample`) | `sparse.*` |
| Counters | Timestamps at the bounds of encoders and stages, resolved on the CPU or the GPU, in nanoseconds | `counter.timestamps` |
| Vertex amplification | Up to eight views | `views.amplification` |
| Sample positions | Programmable with 2, 4 and 8 samples | `msaa.positions`, `msaa.8x` |
| Visibility results | Accumulate results across render passes | `render.occlusion` |
| Block reads | Horizontal and vertical pairs, signed offsets and per-axis clamp to edge with constant or bound samplers. Includes 1D, 2D, buffer, cube, cube array and depth textures | `apple7.block_read` |
| Variable rasterization rate | Separable maps with up to three intervals per axis, CPU and shader coordinate conversion | `views.rate_map` |
| Resolve filters | Depth and stencil | `msaa.depth_filters`, `msaa.stencil_filter` |
| Shader core | Barycentric coordinates, pull-model interpolation, votes and ballots, quad-group scans, SIMD-group matrices, floating-point atomics, 64-bit atomics in buffers | `apple7.*`, `simd.*`, `atomic.*` |
| Texture formats | BC, ASTC HDR, read-write textures of tier 2 | the tables in `formats.m`, `texture.read_write` |
| OpenGL ES | What the system's OpenGL ES renderer asks of a Metal driver: images of windows, which way up they are, points and lines | – |
| Displays | Shared events between the window server and the display driver (`GPU_SWAP_EVENTS`), which Core Animation uses once Apple7 is claimed | – |

## SIMD-group copies

The compiler handles `air.simdgroup_async_copy_1d`, `air.simdgroup_async_copy_2d` and
`air.wait_simdgroup_events` for transfers between device and threadgroup memory in either direction.
Active lanes cooperate to finish the copy before returning a completed event. A wait orders memory
at SIMD-group scope. This implementation offers no overlap between a transfer and subsequent arithmetic.

The two-dimensional form takes independent row and column strides in elements, a signed source origin
and a constant clamp mode. Out-of-bounds reads return zero or the closest source element. Empty sources
yield zeros. The element size is constant from 1 to 16 bytes. An explicit alignment must be a power of
two through 16 bytes. The older form without alignment uses byte loads and stores. Tiles must fit in
threadgroup memory and have distinct destination addresses. Other address spaces, dynamic clamp modes
and larger elements remain outside the supported range.

The [copy and matrix tests](TESTING.md#simd-group-copies-and-matrix-products) cover the compiler
and numerical results independently. MPS chooses its own kernels, so a successful matrix product
cannot establish which copy operations it used.

## 8× MSAA on Adreno 840

[Turnip checks sample counts per format](https://github.com/GameNative/mesa-turnip/blob/upstream-main/src/freedreno/vulkan/tu_formats.cc#L642-L658).
On the tested A8xx device, 8× uses the GPU's multisample attachments. The test renders a sloping triangle, reads each
sample, counts covered samples and compares the result with the resolved pixel. It requires all nine coverage levels
from zero through eight. It also compares all eight default positions with the shader's results and checks the
individual sample values written through a `0xa5` sample mask. Two additional patterns exercise programmable sample locations along both axes.

| Path | Tested formats |
| --- | --- |
| Colour, per-sample reads and resolve | R8Unorm, RGBA8Unorm, BGRA8Unorm, RGB10A2Unorm, RGBA16Float, RG32Float |
| Depth, sample zero, minimum and maximum | Depth16Unorm, Depth32Float, Depth32Float_Stencil8 |

Use an optimal 2D render attachment with at most 64 bits per texel. Storage images and 128-bit formats such as RGBA32Float
and RGBA32Uint are excluded. The pipeline and image checks reject wider formats. This feature is available
independently of the [Apple GPU family](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf).

### Explicit two-attachment experiment

When the application controls the shaders, [`split8.metal`](../tests/app/shaders/split8.metal) writes RG and BA
to two RG32 attachments in one draw. The Float32 path resolves both pairs in hardware and combines them in a
compute pass. The UInt32 path selects sample zero in the compute pass. In both cases the test reads every sample
and checks all four 32-bit channels, depth rejection and a sample mask.

The application allocates two physical targets per logical colour. It also needs a single-sample output for the
merge. The driver does not automatically split a texture. This experiment leaves blending disabled and does
not cover cross-attachment alpha blending, framebuffer fetch, resource aliases or texture views.

## Metal 4

`supportsFamily(.metal4)` returns true. The [Metal 4 tests](TESTING.md#metal-4) exercise these parts of the API.

- Command queues, reusable command buffers, residency sets, events, barriers, commit feedback and drawable presentation.
  Each Metal 4 allocator owns the GPU argument blocks it leases to recorded commands. `allocatedSize` reports their
  reserved bytes. Reset makes those blocks reusable. Wait for the GPU to finish using the allocator before reset.
  Turnip command streams are recycled separately by the queue.
- Argument tables with up to 31 buffers, 128 textures and 16 samplers. Compute and render encoders support copies, indirect dispatches
  and draws, depth testing, suspended and resumed passes, mesh and tile shaders, and building acceleration structures.
- Synchronous and asynchronous compilation, function constants, static and binary linking. Render pipeline specialisation covers
  colour formats, independent blending and write masks. Pipeline state object specialisation and late-bound
  render targets are enabled. Visibility counts survive changes to the colour attachment mapping.
- Texture view pools support swizzled mips, buffer views and copying entries. Compute dispatch can take a thread count
  from a GPU buffer, including a final partial threadgroup.
- Pipeline data sets record scripts and binaries. Archive lookups for compute and render pipelines can require a cache hit.
  Compiler lookup lists can fall back to compilation on a miss. Standalone library functions use a versioned
  archive containing linkable binaries. The final Adreno code is generated when linking a pipeline. Strict
  lookups match the library bytes, function, alias, options, typed constants and stitch graph. The archive stores
  stitched libraries and reconstructs specialisations from AIR and the recorded constants.
- Tensor resources support explicit strides, GPU copies, reshaping and CPU transfers. The global MSL tensor path uses
  a GPU descriptor for each tensor's plane addresses, dimensions and strides. Single-plane inline descriptors
  support nested slices, device buffers, threadgroup arrays and private thread arrays. Packed Int4 and UInt2
  transfers use element strides. The SDK requires the first dimension of a copy's origin and extent to be byte aligned.
- The system compiler specialises a packaged network. The driver supplies tensor bindings, command ordering, barriers
  and fences. Tests cover three ReLU dispatches around GPU copies and two networks submitted in alternating
  order, including two-input Float32 arithmetic and a rank-three Float16 polynomial. Other operators, dynamic
  shapes and larger models need independent testing.
- Timestamp heaps with CPU and GPU resolves. Sampled encoders return program address tables for the primary
  Adreno binaries. Hardware performance counters and collection of program counter samples remain unavailable.
- Private ray tracing commands store and restore primitive and instance structures on the GPU. The versioned
  archive is driver-specific. Use the reported allocation size, the same ordered list of BLAS references on
  export and import, and valid archives from this driver. Geometry payloads and instance pointers are relocated.
  Traversal stack and size queries operate on live nodes. The generic debugger tree dump remains unavailable.

Placement sparse buffers and textures need kernel support for sparse bindings. Check `supportsPlacementSparse` and query the tile size
for the format and page size (16, 64 or 256 KiB). Private placement heaps for these resources share a fixed pool per device.
If a heap is created first, the pool holds the larger of 16 MiB and the heap size. Creating a placement sparse resource first fixes
the pool at 16 MiB. Later heaps must fit in the remaining space. The queue can update or copy mappings. Copies keep the source
mapped and the two resources share writes.

Remaining limits include multi-plane inline tensors, conditional tile dispatch and hardware performance sampling.

## Limits

These are refused or missing today:

- **Lossy texture compression** (Apple8). Later family identifiers remain disabled.
- **64-bit atomics on textures.**
- **Ray tracing**: no curves, motion, nested instances or geometry readback.
- **Mesh shaders** need a separate hardware pass to see earlier vertex or fragment writes. An explicit Metal 4 barrier between
  those stages splits the pass and continues any active visibility query. For GPU-determined mesh counts, the initial
  memory estimate is 64 MiB. Mesh draws in indirect command buffers are refused.
- **Tile shaders** split the hardware render pass. For multisampling, the GPU expands each sample into a temporary
  buffer, runs the tile function and restores modified attachments with a per-sample draw. This adds memory traffic.
  The conversion uses strips of whole tiles with a 16 MiB scratch budget. Explicit imageblock storage is separate
  and scales with width, height, sample count and layer count. The implementation keeps one colour entry per sample.
- **Vertex amplification** together with indirect command buffers or mesh shaders.
- **Rasterization rate maps** use the highest requested rate within each interval across layers, rounded up to whole pixels.
  Rendering uses up to nine clipped viewports per draw. This can repeat vertex work and vertex shader side effects.
  A smaller physical image does not guarantee a faster frame.
- **Sparse textures** require single-sample colour formats in 2D, 2D array, cube or cube array textures. Sparse depth attachments are unavailable.
- **Custom border colours, YCbCr 12-bit formats.**
- Tiles and raster order groups are answered with *no* to Core Animation's private questions for them, on purpose: it would use them for
  Apple's display hardware.

## Shaders of the system

`build/lab` compiles every function of `.metallib` files on the Mac. Of the 26,514 functions in the libraries of iOS 27.2.1, 12,154 compile
on their own. Nearly all of the others (over 13,000) are visible or extern functions, which are only compiled as part of a pipeline and
cannot be judged that way; a few dozen use something the compiler does not know yet.

## Earlier benchmark results

Xiaomi 17 Pro (SM8850, Adreno 840), iOS 27.2.1, by `bench.*` of the test application. One run each, on a phone that was not cooled.

| | |
| --- | --- |
| Single precision | 1,074 GFLOPS |
| Half precision | 3,513 GFLOPS |
| 32-bit integers | 735 GOPS |
| Triangles | 1,775 million per second |
| Fill, opaque / blended / textured and blended | 42.9 / 42.9 / 42.5 Gpixel/s |
| Memory, four access patterns | 12 to 26 GB/s |
| Clearing pass | 0.036 ms |
| 256-byte buffer allocation, fill and wait for completion | 0.19–0.25 ms |
| New render pipeline, not cached | 12.9 ms |
| Rays, 50,000 small triangles, a compute function | 114 million per second |
| Building that acceleration structure, normal / fast build | 4.7 / 2.3 ms |

The host timing in [`bench.passes`](../tests/app/bench.m) includes creating a command buffer, allocating and
zeroing a shared buffer, encoding a 256-byte fill, submitting it and waiting for the completion handler.
It estimates the mean by dividing 500 ms by the number of iterations completed in that interval.
For the current queue, use the [submission latency tests](TESTING.md#submission-latency) to separate callback
latency from an explicit wait and to check individual round trips at p50, p95 and p99.

Upstream's numbers in [upstream's documents](upstream/METAL.en.md) come from another GPU and system. Do not compare the two.
