<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Testing

## The test application

`tests/app` contains 135 graphics tests for iOS, plus benchmarks. The tests check results such as buffer contents, pixels, timestamps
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

### Submission latency

Select `bench.submit.` for seven short tests. Each warms up for 32 iterations and measures 256 individual round trips.
The first six pair an empty command buffer, a fill of a reused 256-byte buffer and a fill of a newly allocated and
zeroed buffer with both a completion callback and `waitUntilCompleted`. The seventh uses a Metal 4 allocator,
command buffer and resident target across repeated commits with feedback. Every fill is checked after completion.

Each field gives p50/p95/p99 in microseconds. Total elapsed time includes encoding, callback setup, commit and the
remaining wait. The wake field overlaps that wait and measures the interval between handler entry and the caller's
observation of completion. The GPU field counts valid timestamp pairs only. Missing pairs have no CPU fallback.
Compare matching cases at similar device temperatures. These measurements do not include display presentation.
The older `bench.passes` measurement remains available for historical comparisons.

The completion thread sleeps on a condition variable until a command buffer has actually been submitted.
It waits for that buffer's final timeline value and drains completed handlers in order. An explicit waiter
that sees an incomplete value checks the ring once with an expired deadline, then uses the regular wait
if work is still pending. Idle queues and shutdown need no synthetic GPU submission.

`tests/host.sh` exercises idle shutdown, interrupted waits, rejected work, multi-job buffers, device loss
and a client waiting concurrently with the completion thread. It also checks that only an explicit waiter
requests a single nonblocking update when the shared timeline lags the ring.

When the backend accepts only the first jobs from a command buffer, the driver retains their
resources through the last accepted timeline value. A separate failure injection test exercised
42 ways of splitting and failing submissions. None released accepted work early.

#### Warm submission results

One Adreno 840 device ran five rounds per driver. In order, the rounds used B, A, A, B, A, B, B, A, A, B.
A was the earlier completion loop. B used the updated queue and explicit wait path. Each cell is
the median of the five per-round percentiles in microseconds. These runs predate the separate
partial-submission error handling change.

| Work and completion method | A p50 | B p50 | A p95 | B p95 | A p99 | B p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty, callback | 53.13 | 28.02 | 72.55 | 45.52 | 98.85 | 50.31 |
| Empty, wait | 36.77 | 13.54 | 51.72 | 16.04 | 60.26 | 22.97 |
| Reused buffer, callback | 52.66 | 30.62 | 297.45 | 77.08 | 339.53 | 90.47 |
| Reused buffer, wait | 41.04 | 23.02 | 74.17 | 45.89 | 103.23 | 53.28 |
| New buffer, callback | 55.21 | 30.99 | 298.33 | 78.65 | 1964.48 | 90.57 |
| New buffer, wait | 41.61 | 21.15 | 71.77 | 37.34 | 102.24 | 51.77 |
| Metal 4, feedback | 66.67 | 33.91 | 304.17 | 89.48 | 1935.00 | 97.24 |

For cases with GPU timestamps, median GPU work stayed at 0.94 µs. Some explicit waits
were slower on a cold start. These timings measure short submissions and cannot predict
game frame rates or compute benchmark scores.

### Gen8 driver validation

The 30 December 2026 run on Adreno 840 used the arm64e driver and compiler built from this repository
through Mesa patch 0054. The system loaded both binaries without profiling. A separate test app used the
system Metal device and enabled the optional family and archive probes. Its log contained **179 distinct
passing cases**, zero failures and zero unsupported cases. Matching names against `tests/app` gives all
135 graphics cases, including the 26 Metal 4 cases. The remaining 44 checks belong to the external
harness. The counts overlap and should not be added together.

The device reported no rejected GPU memory accesses during those tests. A longer third-party 3D workload
still triggered rejected reads on this system, including with the descriptor optimization disabled.
Both sampled scenes rendered without visible corruption. The cause remains open. A visual check cannot
establish pixel equivalence or rule out rendering errors in other frames.

Run these checks on the Mac after building the host compiler.

```bash
python3 -B build.py host lab
JOBS=1 python3 -B tests/metal/compiler/run_render_checks.py
JOBS=1 python3 -B tests/metal/compiler/run_fixed_path.py
JOBS=1 python3 -B tests/metal/compiler/run_signed_offsets.py
JOBS=1 python3 -B tests/metal/compiler/run_arithmetic.py
JOBS=1 python3 -B tests/metal/compiler/run_simd_copy.py
JOBS=1 python3 -B tests/metal/compiler/run_fp16_matrix.py
JOBS=1 python3 -B tests/metal/compiler/run_dynamic_memory.py
python3 -B tests/metal/run_arguments.py
python3 -B tests/metal/run_tile_scratch.py
bash tests/host.sh
```

The address test checked loads and stores at 132 offsets, including valid negative indices into a buffer
bound partway through its allocation. The arithmetic test covered 52 floating-point expressions, 2,304
integer words and eight invalid indices. Replay verified 12,600 SIMD copies and 210,432 matrices.
All 18 memory kernels compiled. The optional software Vulkan dispatch test skipped because this host
does not have `gpu.so`.

### Render compiler checks

For some draws, the encoder can derive offsets from an inline buffer at encoding time.
It stores the results in the shared constant record for the vertex and fragment stages.
The ordinary shader remains available if the buffer is too long, a field is missing or
the offsets wrap within a group. The host checks use AddressSanitizer and
UndefinedBehaviorSanitizer for 560 offset cases and additional record boundary tests.

For sparse reductions over immutable data, the compiler can test a group of entries
together. It visits the matches in their original order, with a scalar loop for the
tail. For some conjunctions of two floating-point comparisons, it first evaluates
the cheaper comparison. Only candidates need the second one. The host interpreter
checks both orders of the two comparisons as well as predicates that must stay
together. Across 651 positive runs and 48 rejected cases, all 37,758 bitwise
comparisons passed and 2,585,242 checked reads stayed in bounds. These synthetic
tests check correctness. They do not measure GPU timing.

The loop exit test builds NIR with signed and unsigned limits, swapped operands,
different back edges, and Boolean trees with zero, one or two fetches. It checks
30 accepted rewrites and 96 rejected candidates. The 200 value checks include
limits at both integer maxima and truth tables for the regrouped branches.

Two independent weighted sums can share a loop counter when their bounds and
entry conditions match. The compiler preserves the order of each sum and keeps
each branch guarding its own reads. The paired test accepted 168 examples and
declined 53. All 16,128 bitwise comparisons passed, and 484,128 checked reads
stayed in bounds.

Gen8 can dispatch a single wave pair at a time for eligible fragment shaders
with dense texture sampling. Subgroup size and register allocation stay unchanged.
The driver excludes loops, framebuffer reads and per-sample shading.

For small compute helpers, the translator can determine a path through the
function before emitting instructions. It needs a constant integer result at
every branch on the path. Loops on that path, memory accesses and unknown
conditions fall back to the general translator. The host test in
`run_fixed_path.py` passed 20,508 checks. The separate kernel execution tests
in `test_fixed_calls.py` require the software GPU lab.

### Compute kernels and buffer reads

Kernels written for Apple's matrix instructions often copy tiles of a buffer to threadgroup
memory first. On Adreno the copy and its barriers can cost more than the arithmetic. Three
changes in the compiler address this:

- Reads of threadgroup memory that only holds copies made by `simdgroup_async_copy` go to
  the source buffer.
- Large matrix products compute a block of the result per thread and read four values at once.
- 3 × 3 convolutions written with the Winograd method add up their result directly.

The last two replace a whole function. Before doing so the compiler interprets the original
on random inputs and keeps it unless the results match what the replacement computes.
The direct sums round differently from the original order of operations.

On one Adreno 840 the convolutions in a third-party inference workload ran 2.9 times as fast,
and its matrix products had 66% to 80% more throughput. Other kernels may see no change.

Mesa patch 0053 dispatches buffer-only kernels in rows on Gen8, so a wave stays within fewer
cache lines. Patch 0054 regroups integer sums and products. Integer arithmetic wraps, so the
results are exact.

When a kernel runs many times in a row over the same few buffers, the driver can keep them in
the GPU's tile memory for the length of the run. It copies written buffers back before
any other work sees them. An iterative fluid workload gained 45%.

Metal Performance Shaders marks cached heaps volatile and nonvolatile around each command buffer.
The driver now tells the kernel only about memory that stays volatile for a full period.
`tests/host.sh` covers the bookkeeping, including memory that is released while it waits.

### Compute grid positions

An ordinary Metal compute dispatch starts at group zero. A kernel that only asks
for its global position still needs the threadgroup dimensions. For whole groups,
the compiler can prepare a version with those dimensions fixed. The driver keeps
the dynamic version for dispatches that do not meet the specialization criteria.

Run the standalone check on a Mac with Xcode and a Metal device.

```bash
out=$(mktemp -d)
xcrun -sdk macosx metal -std=metal3.1 -c tests/metal/grid_positions.metal -o "$out/grid.air"
xcrun -sdk macosx metallib "$out/grid.air" -o "$out/grid.metallib"
xcrun clang++ -std=c++20 -fobjc-arc -O2 tests/metal/grid_positions.mm \
    -framework Foundation -framework Metal -o "$out/check"
"$out/check" "$out/grid.metallib"
```

All eight dynamic and four fixed-size checks passed on the Mac. The same cases
also passed in an instrumented device build. Each test checks the group and local
coordinates at every grid position and a guard region after the output. They include
direct dispatch, indirect dispatch and grids ending in partial groups. These twelve
checks are separate from the graphics suite.

### Texture transfers

For eligible single-level writable 2D images of at least 256 × 256 texels, the
backend can choose a lossless GPU layout. CPU uploads and readbacks then use a
staging buffer. The driver respects `allowGPUOptimizedContents` and only copies
staged data back to the caller after a successful transfer.

Run the standalone Metal test on a Mac with Xcode and a Metal device.

```bash
out=$(mktemp -d)
xcrun clang++ -std=c++20 -fobjc-arc tests/metal/texture_transfers.mm \
    -framework Foundation -framework Metal -o "$out/transfers"
"$out/transfers"
```

The test writes a deterministic pattern to shared textures, reads it back, and
checks each texel and the untouched padding. Its seven cases cover RGBA8 and
RGBA16Float with GPU optimization enabled and disabled, plus three volume
transfers including an R8 view. The Mac run checks the reference behavior on
the system Metal device. It does not measure throughput.

### Results

| Run | Passed | Failed | Unsupported |
| --- | ---: | ---: | --- |
| Xiaomi 17 Pro (SM8850, Adreno 840), iOS 27.2.1, bundled driver | 135 | 0 | 0 |
| Metal 4 only, included in the iOS row above | 26 | 0 | 0 |
| System device on the same phone, default run | 132 | 0 | 3 |
| System device, separate run of the three skipped cases | 3 | 0 | 0 |
| Metal 4 only, Mac with Apple's driver and `MTL_DEBUG_LAYER=1` | 23 | 0 | 0 |

The system run used the default Metal device. The application did not bundle a driver.
Its graphics list matched the 135 cases above in order. The default run skipped
`atomic.64bit` because the test checks for Apple9. The other two cases,
`metal4.serialization` and `metal4.tools`, require the test option for driver
archives. The separate run enabled these probes without changing the reported GPU family.
Twelve additional matrix checks passed on the same system device.
The system run was repeated with the resource lifetime and tile scratch changes
together. The default run passed 132 tests, the separate run passed all three
skipped cases and all twelve matrix checks passed. Both memory kernel runs
passed again. The timings below isolate each change in a separate build.

These are results on specific hardware. They do not establish full Metal 4 conformance.

### Metal 4

| Test | What it checks |
| --- | --- |
| `metal4.allocator` | Record three command buffers before submission, check 873 dispatches over three rounds and reuse argument memory after reset |
| `metal4.compute`, `metal4.indirect` | Argument table updates, barriers, copies, asynchronous function specialisation and indirect dispatch of groups or individual threads |
| `metal4.render`, `metal4.depth` | Pixel readback after a queue barrier, dynamic vertex strides, indirect indexed draws and depth occlusion |
| `metal4.resume` | A pass split across two command buffers in one submission, texture and sampler IDs, render timestamps |
| `metal4.mesh`, `metal4.tile` | Direct and indirect mesh draws with an object shader, a tile shader between draws |
| `metal4.tile_ms` | Two tile dispatches on an sRGB attachment, pixel and masked writes, 29,928 samples at 8× |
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
| `metal4.binary_archive` | Reopen ordinary, specialised and stitched functions by name or descriptor, reject changed constants and graph edges, check 128 GPU calls |
| `metal4.tensor` | Strided transfers, private reshaping, UInt4 values, UE8M0 scales and packed Int4 and UInt2 reshapes |
| `metal4.msltensor` | Reflected arguments, 7×5 Float32 tensor with different row strides, 35 writes and untouched padding |
| `metal4.inline_tensor` | Nested slices from a shifted handle, private and threadgroup storage, strides, extents and untouched padding |
| `metal4.networks` | Three rounds with two models in alternating order, 288 Float32 and 576 Float16 results |
| `metal4.ml` | 48 ReLU results across three submissions, reflected bindings, a placement heap, GPU copies, command buffer reuse, ML fences and barriers |
| `metal4.drawable` | iOS only. A foreground `CAMetalLayer` provides a drawable for BGRA pixel readback and a presentation callback |

The bundled mesh test checks per-primitive data after pipeline specialisation. On the reference Mac that case
returned zero. There the default test checks specialised solid colour and ordinary direct and indirect draws
with per-primitive data separately. Run the CLI with `-f metal4.mesh` to exercise the same combination.

For packed Int4 and UInt2 copies with a nonzero first-axis origin, the reference Mac on macOS 27.2.1
used the element offset as a byte offset. The default Mac test exercises nonzero row offsets. The bundled
driver and `-f metal4.tensor` also check nonzero offsets along the first dimension, in elements.

The build creates the three fixtures locally using Python 3, `coremlcompiler` and `metal-package-builder`.
A missing package produces `UNSUPPORTED` for the affected test. The graphs compute `relu(x)`,
`relu(a+b)*a` and `x*x+x`. Tests compare every output against a CPU reference.

The related `tile.multisample`, `tile.ms_planes` and `tile.ms_cells` tests exercise wide and tall attachments,
float and integer targets including colour slot 7, memoryless resolve, three layers and partial tile regions.
`compute.indirect_region` alternates immediate and GPU-written grid regions.

With the bundled driver, `metal4.counters` also tries to resolve three timestamps into space for one. It checks for an error
in the commit feedback and verifies that the buffer is unchanged. The Mac skips this invalid input because API validation can
abort the process.

### 8× MSAA with two physical targets

Run `msaa.split128` for the [two-attachment experiment](FEATURES.md#explicit-two-attachment-experiment).
For each of RG32Float and RG32Uint, a 37×23 image has 6,808 sample positions. The test checks each of the four
channels at every position and every pixel of the merged RGBA32 output. The fragment shader writes mask `0xa5`
and depth values on opposite sides of the depth test on alternating columns. Neither path enables blending.

## SIMD-group copies and matrix products

On a Mac with the `host` and `lab` targets already built, run the offline compiler checks.

```bash
JOBS=1 python3 -B tests/metal/compiler/run_simd_copy.py
```

The test creates 42 synthetic AIR kernels, compiles them to Adreno instructions and checks that four
invalid inputs fail explicitly. A small interpreter replays the generated NIR with 32, 64 and 128 physical
lanes, six active masks and runtime shapes, pitches and signed origins. It checks exact reads, writes,
untouched padding, event values and six barriers per lane across 3,780 executions. The interpreter runs
under the address and undefined behaviour sanitizers. Replay stops before hardware instruction scheduling.
The separate software Vulkan dispatch test requires the Linux test lab's `gpu.so` and skips on this Mac path.

For a numerical reference on a Mac with a Metal device, run the same public MPS operations used for the
device check.

```bash
mkdir -p build
xcrun --sdk macosx clang -O2 -fobjc-arc -fblocks tests/metal/mps_matrix.m \\
    -framework Foundation -framework Metal -framework MetalPerformanceShaders -o build/mps_matrix
build/mps_matrix
```

On iOS, pass the device under test and a progress block to `runMatrix` in the same source file.
One `MPSMatrixMultiplication` and eleven `MPSNDArrayMatrixMultiplication` cases cover FP32 and FP16
up to a 257 × 255 by 255 × 257 product. Every integer partial sum lies between −1,020 and 1,020, so the
test compares every element exactly. Stage 4 reports the mismatch count. Stage 8 reports an error and
stage 9 the number of failed cases. All 12 cases passed on the Mac reference device and on one Adreno
840 with both the app-bundled driver and the system default driver. On the same device the previous
system driver stopped at case 4 when compiling a 2D SIMD-group copy. This test covers matrix
multiplication only.

### FP16 matrix timing

For 8×8 SIMD-group multiply-accumulate with a half-precision result, the compiler puts each pair
of adjacent left-hand elements in consumption order and exchanges them as a single 32-bit word.
The elements stay in the same row. The multiplication and accumulation order is unchanged.
FP32 accumulation keeps the existing path, including when the inputs are FP16.

On a Mac with the `host` and `lab` targets built, replay the generated NIR without a GPU.

```bash
JOBS=1 python3 -B tests/metal/compiler/run_fp16_matrix.py
```

Four transpose combinations and physical wave sizes of 32, 64 and 128 exercise all 65,536
binary16 encodings in each input, including signed zeros, subnormals, infinities and NaN payloads.
The replay checks 6,488,064 pairs of multiply operands bit for bit, the accumulation chain and
811,008 output stores. Extra small-integer cases check the results against an integer reference.
The replay covers operand routing before hardware scheduling. It makes no assumptions about
NaN payloads after arithmetic on the GPU.

For a hardware reference, build and run the five synthetic kernels on a Mac with Metal.

```bash
mkdir -p build
xcrun --sdk macosx metal -std=metal3.1 -target air64-apple-macos14.0 \
    tests/metal/fp16_matrix.metal -o build/fp16_matrix.metallib
xcrun --sdk macosx clang -O2 -fobjc-arc -fblocks tests/metal/fp16_matrix.m \
    -framework Foundation -framework Metal -o build/fp16_matrix
build/fp16_matrix build/fp16_matrix.metallib
```

The output is `TILE case stage value`. Stage 1 counts valid GPU timestamps. Stages 2–5 give CPU
p50, CPU p95, GPU p50 and GPU p95 in nanoseconds. GPU percentiles require all 24 timestamps.
Stage 8 signals an error. The last line of a successful run is `TILE 0 9 0`.
On iOS, build the same shader with `--sdk iphoneos` and `-target air64-apple-ios17.0`.
Call `runMatrixTiming` on a worker thread with the device, library URL and result block.

One Adreno 840 ran six warm rounds per compiler in order B A A B, A B B A, B A A B. A used
the original compiler and B packed the FP16 pairs. Each case used four warmups and 24 timed
dispatches of 1,024 groups of 32 threads. Each group accumulated 64 steps over its output
tiles. Every dispatch passed a byte comparison against the CPU reference. The table reports
medians of per-round percentiles in microseconds and changes relative to A.

| Output tiles and precision | GPU p50 A | GPU p50 B | GPU p50 change | GPU p95 change | CPU p50 change | CPU p95 change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×1 FP16 | 415.42 | 414.95 | −0.11% | −0.10% | +0.09% | +2.49% |
| 2×2 FP16 | 850.44 | 837.84 | −1.48% | −1.46% | −0.02% | 0.00% |
| 2×4 FP16 | 1,443.23 | 1,379.79 | −4.40% | −4.43% | −0.18% | +0.32% |
| 2×2 FP32 | 1,641.62 | 1,641.61 | 0.00% | −0.01% | −0.10% | +1.18% |
| 2×2 FP16 input, FP32 accumulation | 1,448.07 | 1,448.00 | −0.01% | −0.01% | −0.19% | −0.09% |

CPU time includes encoding, submission and waiting for the completion handler. The largest
GPU saving was about 63 µs per dispatch. The corresponding median CPU round trip fell by
about 3 µs. These measurements cover only these matrix kernels on one device.

## Resource binding and dynamic memory operations

### Stage arguments

On a Mac with Xcode, run the following command from the root of the repository.

```sh
python3 -B tests/metal/run_arguments.py
```

This CPU test compares the bindings in each stage with a reference after updates.
It checks offsets, sparse bindings, cleared slots, imageblock records and object
lifetimes under ARC. The fixture uses the driver's headers with stand-ins for
GPU resources. It runs under AddressSanitizer and UndefinedBehaviorSanitizer.

We timed five encoding workloads on one device. Each build ran once to warm up.
The next twelve runs used the order ABBA BAAB ABBA. We paired runs in the same
block and compared samples taken on the same CPU core. The table reports the
median of six paired changes. A negative value means less CPU time per operation.

| Workload | Same-core sample pairs | Median change |
| --- | ---: | ---: |
| Six buffers | 38 | −0.22% |
| Four textures | 31 | −0.13% |
| Sparse bindings at high indices | 24 | −6.09% |
| Clearing high indices | 27 | −10.72% |
| Table shared by vertex and fragment stages | 35 | +0.87% |

The sparse and clear cases improved in both run orders. The shared table took
slightly longer in both orders. Combining samples from different cores reversed
the result for that case. The table measures CPU encoding time for these cases
only. The host test above checks correctness and does not reproduce the timing run.

### Encoding and resource lifetimes

The hazard table owns each allocation until completion. The access path and
synchronous surface visitors now read a reference to the stored pointer.
This avoids temporary Objective-C retains and releases. The earlier
[stage argument test](#stage-arguments) used a different baseline.

On the Adreno 840 device, two apps embedded the control and this change in
isolation. Each run took nine measurements of 32 encodes after two warm-up
batches. The first series alternated the two builds in the order
`ABBABAABABBA`, the second in `BAABABBABAAB`. A is the control. The first cold
pair is excluded. Within each adjacent pair of runs, we matched measurements
on the same CPU core with similar calibration timing. Each column reports
the median of the changes across five or six matched blocks. Submission and
callbacks are outside the timed region.

| Workload | First series, pairs | CPU time change | Second series, pairs | CPU time change |
| --- | ---: | ---: | ---: | ---: |
| Six buffers | 35 | −16.96% | 40 | −14.93% |
| Four textures | 26 | −7.82% | 23 | −7.95% |
| Sparse bindings at high indices | 12 | −6.44% | 23 | −7.51% |
| Clearing high indices | 29 | −7.43% | 16 | −8.65% |
| Table shared by vertex and fragment stages | 28 | −8.98% | 33 | −8.57% |

Matching by CPU cluster gave the same direction in every case. Mixing
cores without pairing changed the sign for the textures and shared table
in the first series, and for clearing in the second. These measurements
describe CPU encoding cost. Application frame time depends on other work too.

### Reusing tile scratch storage

Two successive multisample tile dispatches in one render encoder can now
use the same private buffer if the previous write orders a read of a
common attachment, the buffer fits, and no additional work or waits
intervene. Each dispatch still expands and restores its samples. No storage
is shared across encoders.

With this change in isolation, a 517 × 299 target at 8× MSAA used
16,220,160 fewer additional bytes at the second dispatch as reported by
`currentAllocatedSize` (16,220,160 bytes before, zero after).
All samples matched the reference in 18 warm measurements per build.
The unpaired median CPU time for the second call fell from 950.86 µs to
10.60 µs. In seven matched pairs on the same CPU core the median reduction
was 933.65 µs for that call. These figures apply to this repeated dispatch
and include CPU allocation work. GPU execution is timed separately.

On a Mac, run `python3 -B tests/metal/run_tile_scratch.py`. The test compiles
the allocation and publication code from RenderEncoder.mm with stand-in
objects under ARC and the address and undefined behaviour sanitizers. It
checks lifetime through submission, allocation failure, capacities, waits,
layers and changes to the attachment set.

### Runtime byte counts

The compiler accepts a runtime byte count for AIR memory copying, filling and
moving. The [offline test](../tests/metal/compiler/DYNAMIC_MEMORY.md) builds
sixteen dynamic kernels and two fixed-length controls. With the previous compiler
only the two controls compiled. All eighteen now compile.

On a device, the test app bundled the candidate driver. A cold run and a warm
run each executed 216 dispatches across the eighteen pipelines. Checks included
zero-length operations, byte tails, transfers between address spaces, and moves
with overlap in either direction. Both runs passed. The offline test stops at
code generation. The same kernels also passed a cold and a warm run with the
system device and no bundled driver, with 216 dispatches per run. These checks
do not measure peak bandwidth.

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
