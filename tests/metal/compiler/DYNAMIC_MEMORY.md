<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Dynamic memory operations

From the repository root on a Mac, use the [build prerequisites](../../../docs/BUILDING.md)
and Xcode's Metal toolchain. For a new checkout, run `./build.py setup` once. Then run

```sh
./build.py host lab
python3 -B tests/metal/compiler/run_dynamic_memory.py
```

After a compiler change, rebuild `./build.py lab` before rerunning the script.
The expected result is `PASS 18 kernels compiled (16 dynamic, 2 fixed controls)`.

The test builds its own Metal library in a temporary directory. It checks the generated AIR
for copies, overlapping moves and fills with runtime lengths or a runtime fill byte.
The kernels use byte, halfword and word alignment, 32-bit and 64-bit length inputs,
constant sources and intermediate thread or threadgroup storage. Two fixed-length
kernels exercise the existing copy and move paths. An unexpected AIR shape flags
a change in test coverage. A missing, rejected or empty compiler result fails the run.

This offline test ends at Adreno code generation. It requires no device and does not
execute the kernels or measure transfer speed.
