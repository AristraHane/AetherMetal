<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: MIT -->
# The driver's core on an XNU for the SM8850

These files connect [`core`](../../drivers/soc/gpu/Sm8750Gpu/core) to our kernel for the Snapdragon 8 Elite Gen 5 (Adreno 840). They are here as
an example of a port. **They do not build from this repository**: what `PandoraBoard.h` declares, from power and firmware to the page tables
and the rings, belongs to a kernel that is not published here.

| File | |
| --- | --- |
| `PandoraBoard.h` | everything the port asks of the board's driver |
| `PandoraGpu.cpp` | rings, the services, the user client, recovery, events for the display |
| `PandoraSpace.{h,cpp}` | the GPU's address space |
| `TurnipKernel.cpp` | the core as one object file |
| `A830Regs.h`, `A830Rings.h`, `FrameTrace.h` | the few names of upstream's kernel driver that the core uses, given what they mean on this kernel |

Upstream's own kernel driver, complete from the power supply on, is for the Adreno 830.
