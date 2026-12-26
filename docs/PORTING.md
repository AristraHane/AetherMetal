<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Porting

The driver in user space knows nothing of the board. It needs a kernel service that speaks
[`gpu_abi.h`](../drivers/soc/gpu/Sm8750Gpu/gpu_abi.h), a GPU that Mesa's Turnip supports, and an operating system with `Metal.framework`.

## The kernel's interface

A user client of type `0x4133` with twelve methods, and a thirteenth for sparse textures:

| | Methods |
| --- | --- |
| Device | `Info` |
| Memory | `BoCreate`, `BoState`, `BoBind` (only where `GpuInfoSparse` is set) |
| Timelines | `EventCreate`, `EventExport`, `EventSignal`, `Wait` |
| Work | `QueueCreate`, `Submit` |
| All objects | `Close` |
| Windows of OpenGL on macOS | `Window`, `WindowImage` |

`drivers/soc/gpu/Sm8750Gpu/core` implements it without knowing registers: address spaces, residency, purgeable memory, IOSurfaces,
timelines, scheduling and what happens after a hang. Two options of the core are ours:

- `GPU_SPARSE`: pages of a texture bound and unbound while the GPU works. The SMMU must read what is not mapped as zero; Adreno's
  partially resident regions (PRR) do this.
- `GPU_SWAP_EVENTS`: `signal()` and `reaches()` for events, for a display driver that must wait until the GPU has drawn a picture, and
  tell when that picture has left the glass. Core Animation uses shared events for this once the driver claims Apple7. **Without it, do not
  claim Apple7** (`userland/metal/driver/Capabilities.mm`): the window server waits for a signal that never comes.

## A port

[`ports/xnu-sm8850`](../ports/xnu-sm8850) connects the core to our kernel. It cannot be built from this repository, because the board's
part under it is not here, but it shows how much is needed: rings and fences, page tables, a clock, a user client.

A port to another board has to provide:

1. a GPU that is powered, clocked and running its firmware, with a ring to submit to;
2. page tables of the GPU for each process, 64 KiB alignment of addresses, and no object across a 4 GiB line;
3. the service that Metal finds, with the two properties in [Building](BUILDING.md#the-bundle). When that service does not open with
   type `0x4133`, the driver looks for one named `HakiosGPU` (`userland/metal/backend/kernel.cc`);
4. `Info` as the GPU is: chip, size and address of GMEM, how UBWC is laid out, memory.

Upstream has a complete kernel driver for the Adreno 830 (SM8750), from power to rings, in
[`drivers/soc/gpu/Sm8750Gpu`](https://github.com/yzddmr6/onepluspad-2pro-macos/tree/main/drivers/soc/gpu/Sm8750Gpu).

## Another Adreno

`userland/metal/shader_abi.h` names one GPU at compile time:

```cpp
constexpr uint32_t chipID = 0x44050a31;                // SM8850's Adreno 840 with its three slices
constexpr uint64_t ucheTrapBase = 0x1fffffffff000;
```

Both must equal what the kernel says in `Info`, or the driver does not start. Shaders are compiled for that chip, on the device and when the
driver is built. Other Adrenos of the seventh and eighth generation that Turnip knows should mostly need the two numbers. Nobody has tried
it with this repository.

## macOS

Upstream is made for macOS, and is the better starting point there. The code here still keeps apart what differs between the systems
(`userland/metal/driver/Platform.h`), but only the iOS side has been built and run.
