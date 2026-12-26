<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Testing

## The test application

`tests/app` is one set of 105 graphics tests and a few measurements. Each test draws or computes something, reads it back and compares it
with what the CPU says it must be. The same tests run in two ways:

**On the Mac, by Apple's driver.** This shows whether a test is right, before asking whether the driver is:

```bash
mkdir -p build/mac && tests/app/cli.sh build/mac
build/mac/metaltests build/mac/res                   # everything
build/mac/metaltests build/mac/res ray.query tile    # some
```

**On the device.** `turnip` puts the driver just built into the application, which then uses that one and not the system's. A driver that
fails then takes down only this application, not the window server:

```bash
mkdir -p build/app && tests/app/build.sh build/app turnip     # build/app/tests.ipa
```

The application writes its results to standard error, one line for each test, starting with `GPUT`. A test passes, fails, or is *unsupported*,
which means that the driver said so when asked.

### Results

Xiaomi 17 Pro (SM8850, Adreno 840), iOS 27.2.1:

```
102 pass, 0 fail, 3 unsupported: msaa.8x, metal4.compute, metal4.render
```

## Tests without a GPU

```bash
tests/host.sh
```

runs the driver's bookkeeping under the address and undefined-behaviour sanitizers: hazards, the return of memory, notifications, pipeline
variants, and the checks of the conformance runner.

`tests/ios_contract.py CACHE DRIVER` compares the driver's Objective-C classes with those in the `Metal.framework` of a mounted iOS image and
lists methods that the framework expects of a driver and that nobody answers. It needs a dyld shared cache, which is not here.

## Upstream's tests

`tests/metal` holds upstream's 212 conformance cases, and its tests of the back end and the compiler. **They have not been run since the
changes made here**: they expect a macOS device or a Linux host. What they say about upstream's driver does not carry over to this one.

## Not tested

- Any device but one.
- Vertex amplification with offsets to other render targets, moving mappings between sparse textures.
- The capabilities above for long times, under memory pressure, or with games.
