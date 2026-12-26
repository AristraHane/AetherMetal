<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Testing

## The test application

`tests/app` contains 126 graphics tests for iOS, plus benchmarks. The tests check results such as buffer contents, pixels, timestamps
and callbacks. Most can also run on a Mac with Apple's driver.

**On a Mac**, build the command line tool and give it the names of tests or groups to run.

```bash
mkdir -p build/mac && tests/app/cli.sh build/mac
build/mac/metaltests build/mac/res                   # everything, including benchmarks
build/mac/metaltests build/mac/res ray.query tile    # some
MTL_DEBUG_LAYER=1 build/mac/metaltests build/mac/res metal4.
```

**On the device**, the `turnip` option bundles the driver with the application. Check the `own driver` line at startup to confirm it loaded.

```bash
mkdir -p build/app && tests/app/build.sh build/app turnip     # build/app/tests.ipa
```

The application runs all tests except benchmarks by default. Pass `metal4.` as a launch argument or put it in
`Documents/tests.txt` to run that group. Each result on standard error starts with `GPUT` and reports `PASS`, `FAIL` or `UNSUPPORTED`.

### Results

| Run | Passed | Failed | Unsupported |
| --- | ---: | ---: | --- |
| Xiaomi 17 Pro (SM8850, Adreno 840), iOS 27.2.1, bundled driver | 126 | 0 | 0 |
| Metal 4 only, included in the iOS row above | 22 | 0 | 0 |
| Metal 4 only, Mac with Apple's driver and `MTL_DEBUG_LAYER=1` | 19 | 0 | 0 |

These are results on specific hardware. They do not establish full Metal 4 conformance.

### Metal 4

| Test | What it checks |
| --- | --- |
| `metal4.compute`, `metal4.indirect` | Argument table updates, barriers, copies, asynchronous function specialisation and indirect dispatch of groups or individual threads |
| `metal4.render`, `metal4.depth` | Pixel readback after a queue barrier, dynamic vertex strides, indirect indexed draws and depth occlusion |
| `metal4.resume` | A pass split across two command buffers in one submission, texture and sampler IDs, render timestamps |
| `metal4.mesh`, `metal4.tile` | Direct and indirect mesh draws with an object shader, a tile shader between draws |
| `metal4.ray` | Triangle and instance acceleration structures, compacted size, per-primitive data refit and ray hits |
| `metal4.serialization` | Bundled driver only. Re-export relocated BLAS and TLAS, inspect the tree on the CPU, compare traversal stack and eight size fields, trace rays and refit per-primitive data |
| `metal4.tools` | Bundled driver only. Program ranges for two dispatches and two draws, batch IDs, tool buffer overrides and original argument restoration |
| `metal4.fill` | Region fill, two slices, 65,536 pixels including guard regions |
| `metal4.specialize` | Repeated and asynchronous specialisation, defaults and independent alpha blending |
| `metal4.compiler` | Static and binary linking, an asynchronous error and pixel readback after pipeline specialisation and colour remapping, visibility counts across a remap |
| `metal4.counters` | Events, allocator reset, partial invalidation and matching CPU and GPU timestamp resolves |
| `metal4.sparse` | Nonzero heap offsets, 16 KiB buffer and texture aliases, a tile mapping copied from `(1,0)` to `(0,1)` and zero reads after unmapping |
| `metal4.views` | Mip swizzle, stable resource IDs, copied views after releasing the source pool and writes through a buffer view |
| `metal4.archive` | Mixed archives, compute and render hits, strict misses, alias conflicts, flush and compiler fallback |
| `metal4.binary_archive` | Reopen a standalone binary function archive, require a hit and a miss, link and check results on the GPU |
| `metal4.tensor` | Strided tensors, private reshaping, UInt4 values and auxiliary UE8M0 scale data |
| `metal4.msltensor` | Reflected arguments, 7×5 Float32 tensor with different row strides, 35 writes and untouched padding |
| `metal4.ml` | 48 ReLU results across three submissions, reflected bindings, a placement heap, GPU copies, command buffer reuse, ML fences and barriers |
| `metal4.drawable` | iOS only. A foreground `CAMetalLayer` provides a drawable for BGRA pixel readback and a presentation callback |

The bundled mesh test checks per-primitive data after pipeline specialisation. On the reference Mac that case
returned zero. There the default test checks specialised solid colour and ordinary direct and indirect draws
with per-primitive data separately. Run the CLI with `-f metal4.mesh` to exercise the same combination.

The build creates the tiny ReLU fixture locally using Python 3, `coremlc` and `metal-package-builder`. When the package is unavailable, `metal4.ml` reports `UNSUPPORTED`.

With the bundled driver, `metal4.counters` also tries to resolve three timestamps into space for one. It checks for an error
in the commit feedback and verifies that the buffer is unchanged. The Mac skips this invalid input because API validation can
abort the process.

## Tests without a GPU

```bash
tests/host.sh
```

runs the driver's bookkeeping under the address and undefined-behaviour sanitizers: hazards, the return of memory, notifications, pipeline
variants, and the checks of the conformance runner.

`tests/ios_contract.py CACHE DRIVER` compares the driver's Objective-C classes with those in the `Metal.framework` of a mounted iOS image and
lists methods that the framework expects of a driver and that nobody answers. It needs a dyld shared cache, which is not here.

### Metal 4 interface inventory

With `--list`, the last 15 classes added by `ios_contract.py` cover the command, compiler, archive, tensor,
ML encoder, texture view pool and counter interfaces tested here. The iOS 27.2.1 check counted 278 class and
selector pairs. The driver implements 239 directly and inherits 39 from Metal. None of the 278 entries
is marked as an unconditional refusal by this check.

This inventory includes private protocols. It counts an entry even when it handles only certain inputs.
It excludes other interfaces, shader language features and numerical limits. Use the GPU tests above for
evidence of behaviour. A family flag or selector count cannot establish conformance.

## Upstream's tests

`tests/metal` holds upstream's 212 conformance cases, and its tests of the back end and the compiler. **They have not been run since the
changes made here**: they expect a macOS device or a Linux host. What they say about upstream's driver does not carry over to this one.

## Not tested

- AetherMetal on a second device.
- Vertex amplification with offsets to other render targets and the Metal 3 operation that moves sparse texture mappings.
- The capabilities above for long times, under memory pressure, or with games.
