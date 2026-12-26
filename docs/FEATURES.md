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
| Tile shaders | Tile pipelines between draws, explicit and implicit imageblocks, threadgroup memory of a tile, raster order groups | `tile.*` |
| Function pointers | Visible function tables, linked functions, binary functions, from kernels and render pipelines | `fptr.*` |
| Dynamic libraries | `MTLDynamicLibrary` made, written to a file and read back; preloaded libraries; install names | `core.dynamic_library` |
| Indirect command buffers | Encoded by kernels as well as by the CPU: draws and dispatches | `icb.*`, `render.icb`, `compute.icb` |
| Sparse textures | Sparse heaps, mappings made and taken away, mips, residency in shaders (`sparse_sample`) | `sparse.*` |
| Counters | Timestamps at the bounds of encoders and stages, resolved on the CPU or the GPU, in nanoseconds | `counter.timestamps` |
| Vertex amplification | Two views | `views.amplification` |
| Sample positions | Programmable, for 2 and 4 samples | `msaa.positions` |
| Resolve filters | Depth and stencil | `msaa.depth_filters`, `msaa.stencil_filter` |
| Shader core | Barycentric coordinates, pull-model interpolation, votes and ballots, quad-group scans, SIMD-group matrices, floating-point atomics, 64-bit atomics in buffers | `apple7.*`, `simd.*`, `atomic.*` |
| Texture formats | BC, ASTC HDR, read-write textures of tier 2 | the tables in `formats.m`, `texture.read_write` |
| OpenGL ES | What the system's OpenGL ES renderer asks of a Metal driver: images of windows, which way up they are, points and lines | – |
| Displays | Shared events between the window server and the display driver (`GPU_SWAP_EVENTS`), which Core Animation uses once Apple7 is claimed | – |

## Metal 4

`supportsFamily(.metal4)` returns true. The [Metal 4 tests](TESTING.md#metal-4) exercise these parts of the API.

- Command queues, allocators, reusable command buffers, residency sets, events, barriers, commit feedback and drawable presentation.
- Argument tables with up to 31 buffers, 128 textures and 16 samplers. Compute and render encoders support copies, indirect dispatches
  and draws, depth testing, suspended and resumed passes, mesh and tile shaders, and building acceleration structures.
- Synchronous and asynchronous compilation, function constants, static and binary linking. Render pipeline specialisation covers
  colour formats, blending and write masks. The driver leaves the flags for general pipeline state object (PSO) specialisation
  and late-bound render targets off.
- Timestamp heaps with CPU and GPU resolves. Other counter types and sampling individual command batches are unavailable.

Placement sparse buffers and textures need kernel support for sparse bindings. Check `supportsPlacementSparse` and query the tile size
for the format and page size (16, 64 or 256 KiB). Private placement heaps for these resources share a fixed pool per device.
If a heap is created first, the pool holds the larger of 16 MiB and the heap size. Creating a placement sparse resource first fixes
the pool at 16 MiB. Later heaps must fit in the remaining space. The queue can update or copy mappings. Copies keep the source
mapped and the two resources share writes.

Metal 4 machine learning pipelines, tensor operations, archives, conditional execution and acceleration structure serialisation are
unsupported. For indirect compute, dispatch threadgroups with an explicit threadgroup size.

## Limits

These are refused or missing today:

- **MSAA**: 2 and 4 samples. The driver does not offer 8.
- **Lossy texture compression** (Apple8) and everything that later Apple families add.
- **64-bit atomics on textures.**
- **Ray tracing**: no curves, motion or instances of instances, no serialising of acceleration structures, no refit that changes only the
  data of primitives, and no writing of geometry back.
- **Mesh shaders** need a separate hardware pass to see earlier vertex or fragment writes. An explicit Metal 4 barrier between
  those stages splits the pass, which is unavailable during a visibility query. For GPU-determined mesh counts, the initial
  memory estimate is 64 MiB. Mesh draws in indirect command buffers are refused.
- **Tile shaders**: a dispatch ends the hardware's render pass and starts another, so they cost more than on Apple's GPUs. Not with
  several samples, and not with the eighth colour attachment.
- **Vertex amplification** together with indirect command buffers or mesh shaders.
- **Rasterization rate maps** are accepted but have no effect: every rate is 1. Pictures are right, only not cheaper.
- **Sparse textures** require single-sample colour formats in 2D, 2D array, cube or cube array textures. Sparse depth attachments are unavailable.
- **Custom border colours, YCbCr 12-bit formats.**
- Tiles and raster order groups are answered with *no* to Core Animation's private questions for them, on purpose: it would use them for
  Apple's display hardware.

## Shaders of the system

`build/lab` compiles every function of `.metallib` files on the Mac. Of the 26,514 functions in the libraries of iOS 27.2.1, 12,154 compile
on their own. Nearly all of the others (over 13,000) are visible or extern functions, which are only compiled as part of a pipeline and
cannot be judged that way; a few dozen use something the compiler does not know yet.

## Measured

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
| Submitting an empty job and waiting for it | 0.19–0.25 ms |
| New render pipeline, not cached | 12.9 ms |
| Rays, 50,000 small triangles, a compute function | 114 million per second |
| Building that acceleration structure, normal / fast build | 4.7 / 2.3 ms |

Upstream's numbers in [upstream's documents](upstream/METAL.en.md) come from another GPU and system. Do not compare the two.
