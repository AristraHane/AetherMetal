<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# AetherMetal

**AetherMetal is a native Metal driver for Qualcomm Adreno GPUs on iOS, built on Mesa's Turnip. It supports Metal 3 and Metal 4, GPU families through Apple7, ray tracing, mesh shaders and tile shaders.**

[中文](README.zh-CN.md) · [Features](docs/FEATURES.md) · [Building](docs/BUILDING.md) · [Testing](docs/TESTING.md) · [Porting](docs/PORTING.md) · [Upstream's design document](docs/upstream/METAL.en.md)

AetherMetal is what `Metal.framework` loads when the GPU is an Adreno instead of an Apple GPU. It compiles Metal's intermediate code (AIR) straight to Adreno machine code with Mesa's ir3 compiler, records command streams with Mesa's Turnip (freedreno) linked in as a library, and goes through neither a Metal-to-Vulkan translation layer nor SPIR-V. On our phone it draws the whole iOS 27 system: SpringBoard, Core Animation, Core Image, Metal Performance Shaders and OpenGL ES applications.

It is a port and extension of **TurnipMetal** from [yzddmr6/onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos), which brought macOS to an Adreno 830 tablet. The architecture is theirs; this repository moves it to iOS and to the Adreno 840, and adds the part of Metal that upstream refuses.

> [!IMPORTANT]
> This is not something to install on an iPhone, and it is not an application. It is a driver for XNU-based systems running on Snapdragon hardware, and it needs a kernel that offers the GPU interface described in [Porting](docs/PORTING.md). The board layer of our kernel (power-up, firmware, page tables, command ring) is not in this repository.

## What it adds to upstream

Upstream at v0.15.0 (commit `99d7077`), and this repository:

| | Upstream TurnipMetal | AetherMetal |
| --- | --- | --- |
| System | macOS 27 | iOS 27 (arm64e) |
| GPU | Adreno 830 (Snapdragon 8 Elite) | Adreno 840 (Snapdragon 8 Elite Gen 5, SM8850) |
| GPU families | Apple 1–3, Mac 1–2, Common 1–3 | **Apple 1–7, Mac 1–2, Common 1–3, Metal 3 and Metal 4** |
| Metal 4 APIs | – | command queues, argument tables, compute and render passes, compiler and archives, timestamps, placement sparse resources, view pools, tensors and ML encoding |
| Ray tracing | – | acceleration structures, intersection functions, ray queries, bounding boxes, refit, compaction |
| Mesh shaders | – | object and mesh functions, indirect draws |
| Tile shaders, imageblocks, raster order groups | programmable blending only | layered imageblocks and tile shading at 1×, 2×, 4× and 8× |
| Function pointers, dynamic libraries, binary functions | – | yes |
| Indirect command buffers | encoded by the CPU | encoded by the CPU or the GPU |
| Sparse textures, timestamp counters, vertex amplification, programmable sample positions | – | yes |
| SIMD-group matrices, pull-model interpolation, barycentric coordinates, 64-bit buffer atomics | – | yes |
| OpenGL ES | – (macOS OpenGL) | OpenGL ES 1–3 through the system's own renderer |

[Features](docs/FEATURES.md) has the details, with every limit we know of.

## Status

Measured on one device, a Xiaomi 17 Pro (SM8850, Adreno 840) with iOS 27.2.1 on a self-built XNU kernel:

- **All 135 graphics cases passed on the system driver** in the [latest device run](docs/TESTING.md#gen8-driver-validation). The run enabled the optional probes. An earlier run with the driver bundled in [`tests/app`](tests/app) also passed all 135.
- On Adreno 840 the driver groups constant loads, reuses sampler descriptors, and emits vertex state only for explicitly bound slots. It keeps suitable transient render targets in tile memory. The compiler preserves signed buffer offsets and the accumulation order of strict matrix operations.
- For eligible draws the compiler and driver share offsets from short inline buffers. For sparse reductions, the compiler can check the cheaper condition first, then evaluate the remaining condition for candidates in the original order. See the [render compiler checks](docs/TESTING.md#render-compiler-checks).
- On Gen8 the compiler simplifies exit tests for bounded fragment loops. Large writable 2D textures can use lossless GPU layouts when the app allows them. [Texture transfer tests](docs/TESTING.md#texture-transfers) check the pixels and row padding.
- On Gen8, eligible passes with several color attachments can fit more pixels in tile memory. The compute compiler also specializes whole groups when a kernel uses its grid position. [Grid tests](docs/TESTING.md#compute-grid-positions) cover direct and indirect dispatch and partial groups.
- On Gen8 the compiler can combine two independent weighted sums over the same range. The driver also dispatches smaller batches of waves for some texture-heavy fragment shaders. The compute compiler skips unused branches in small arithmetic helpers when integer constants determine the entire path. See the [compiler tests](docs/TESTING.md#render-compiler-checks).
- The compiler rewrites common matrix and convolution kernels to read buffers directly, after checking each on random inputs. The driver can keep the buffers of repeated dispatches in tile memory. See [compute kernels](docs/TESTING.md#compute-kernels-and-buffer-reads) for measurements.
- All 26 [Metal 4 tests](docs/TESTING.md#metal-4) passed, including allocator reuse, specialised and stitched function archives, ray tracing after relocation, multisampled tile shading, inline tensors and three ML networks.
- The [interface inventory](docs/TESTING.md#metal-4-interface-inventory) found 239 implementations and 39 inherited methods across 15 classes. It includes private selectors and does not measure full conformance.
- **70 of 70 OpenGL ES tests** pass. (That application is not in this repository yet.)
- The whole system runs on the driver: home screen, Control Center, Camera, Photos, Maps, Safari, video.
- [Argument binding](docs/TESTING.md#stage-arguments) took 6.09% less CPU time for sparse high slots and 10.72% less for clearing them. A table shared by vertex and fragment stages took 0.87% more. Each result is the median of six paired changes on the same CPU core.
- A [follow-up encoding test](docs/TESTING.md#encoding-and-resource-lifetimes) measured five workloads on matched CPU cores. Median CPU time per workload fell by 6.44% to 16.96% in one series and by 7.51% to 14.93% with the order reversed.
- In the [8× MSAA tile test](docs/TESTING.md#reusing-tile-scratch-storage), a second dispatch in the same encoder reused 16,220,160 bytes of scratch storage. Its median CPU time fell from 950.86 to 10.60 µs at 517 × 299 pixels.
- All 18 [memory kernels](docs/TESTING.md#runtime-byte-counts) passed in cold and warm runs. Sixteen use runtime byte counts for copy, fill or move operations.
- Packing [FP16 matrix pairs](docs/TESTING.md#fp16-matrix-timing) reduced median GPU time by 0.11%, 1.48% and 4.40% for 1×1, 2×2 and 2×4 grids of 8×8 output tiles over six warm runs per compiler. Median CPU round trips changed by less than 0.2%.
- Single precision reaches 1,074 GFLOPS, half precision 3,513; 1,775 M triangles/s; 42.9 Gpixel/s of fill, blended or not.

### Known limits

- The driver does not yet support hardware performance sampling or conditional tile dispatch in [**Metal 4**](docs/FEATURES.md#metal-4). ML tests cover three small networks with fixed shapes.
- **Apple7 is the highest Apple family reported.** Lossy texture compression is unavailable. [8× MSAA](docs/FEATURES.md#8-msaa-on-adreno-840) works on tested formats up to 64 bits per pixel. A [sample shader](tests/app/shaders/split8.metal) splits RGBA32Float or RGBA32Uint across two RG32 attachments. Applications must opt into that layout. A single 128-bit attachment at 8× is unsupported.
- **One device, one system version.** Nothing here has been tried on another phone, and the Adreno 830 that upstream supports has not been tested with these changes.
- On Adreno 840, [Metal 4 submission with feedback](docs/TESTING.md#submission-latency) took **33.91 µs** per round trip, down from 66.67 µs in the same warm test. This includes encoding and observing completion.
- The [256-byte buffer benchmark](docs/FEATURES.md#measured) took 0.19–0.25 ms per iteration, including allocation, encoding, submission and the completion callback.
- We have no comparison with an iPhone; the numbers above say what the driver reaches, not how it ranks.

## How it works

```mermaid
flowchart TB
    subgraph app["Application, or the window server"]
        framework["Metal.framework (system)"] --> driver["Driver<br/>userland/metal/driver"]
        driver -- "adreno.h" --> backend["Back end: Mesa's Turnip as a library<br/>userland/metal/backend"]
    end
    subgraph service["The system's Metal compiler service"]
        compiler["Compiler plug-in: AIR → NIR → ir3 machine code<br/>userland/metal/compiler"]
    end
    subgraph kernel["XNU"]
        gpu["GPU core: memory, timelines, queues<br/>drivers/soc/gpu/Sm8750Gpu/core"]
        port["Port to one kernel<br/>ports/xnu-sm8850"]
        gpu --- port
    end
    framework -- "shaders not in the cache" --> compiler
    compiler -- "machine code, shader_abi.h" --> driver
    backend -- "gpu_abi.h" --> gpu
    port --> hw["Adreno 840"]
```

Upstream's rules still hold: one owner for each fact, nothing written twice that the system or Mesa already has, and **what cannot be done is refused by name**, never silently ignored. Their [design document](docs/upstream/METAL.en.md) explains why, and is worth reading first.

| Directory | What it is |
| --- | --- |
| `userland/metal/driver` | Metal's objects: resources, encoders, pipelines, hazards |
| `userland/metal/backend` | what is to be drawn, turned into Adreno commands with Turnip |
| `userland/metal/compiler` | Metal's shaders to Adreno machine code |
| `userland/metal/mesa` | patches to the pinned Mesa |
| `drivers/soc/gpu/Sm8750Gpu/core` | the kernel's side: memory, timelines, scheduling |
| `ports/xnu-sm8850` | that core on our kernel, as an example of a port |
| `tests` | the test application, upstream's conformance cases, host tests |

To see what was changed here, check upstream out at `99d7077` beside this repository and run `git diff --no-index ../onepluspad-2pro-macos/userland/metal userland/metal` (and the same for `drivers/soc/gpu/Sm8750Gpu/core`).

The bundle, its classes and the name the kernel publishes keep upstream's name, `TurnipMetal`: they are the interface between the driver, the system and the kernel.

## Building

On an Apple silicon Mac with Xcode:

```bash
xcode-select -p && brew install llvm cmake bison glslang
./build.py setup        # fetches the pinned Mesa and LLVM into .cache
./build.py all          # build/TurnipMetal.bundle
```

[Building](docs/BUILDING.md) says what each step makes. Build outputs are unsigned but for an ad hoc signature.

## Thanks

This would not exist without [yzddmr6](https://github.com/yzddmr6/onepluspad-2pro-macos) and contributors, who designed and wrote TurnipMetal; the [Mesa](https://mesa3d.org/) and freedreno developers, whose Turnip and ir3 do the hardest part; [LLVM](https://llvm.org/); and the authors of the kernel parts and patches listed in [NOTICE](NOTICE): Shad0w23333, UniXNU, Leo Zhang, HuJK, Thxsry and others.

## Licence

[BSD-2-Clause-Patent](LICENSE); the kernel parts and the patches to Mesa are MIT. The SPDX line of each file decides. This repository contains no Apple and no Qualcomm files.

Not affiliated with Apple, Qualcomm, Xiaomi, the Mesa project or upstream TurnipMetal. Metal, iOS and iPhone are trademarks of Apple Inc.; Adreno and Snapdragon are trademarks of Qualcomm.
