<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Building

## What is needed

- A Mac with Apple silicon, about 6 GB of free disk space, and a network connection for the first step.
- Xcode with the iPhoneOS SDK. The driver's sources use Metal's newest headers; this was built with the SDK of iOS 27.3.
- `brew install llvm cmake bison glslang`, and Python 3.11 or later.

Nothing is installed outside this directory. Sources and objects go to `.cache/`, products to `build/`.

## Steps

```bash
./build.py setup
./build.py all
```

`setup` fetches Mesa at the commit in `pins/mesa.lock.toml` and LLVM's sources as named, with their digests, in
`pins/metal-compiler.lock.toml`, and puts Meson and Ninja in a virtual environment. `all` runs these in order; each can be run alone:

| Step | Makes |
| --- | --- |
| `turnip` | Mesa with the patches of `userland/metal/mesa`, and its compiler ir3 for the plug-in |
| `backend` | Mesa's Turnip and `userland/metal/backend` as a library |
| `llvm` | LLVM's bitcode reader |
| `compiler` | `libAdrenoCompiler.dylib`, which the system's compiler service loads |
| `driver` | `build/TurnipMetal.bundle` with the driver and the compiler in it |
| `host` | the driver's built-in shaders, compiled for the GPU on this Mac. Other steps start it when it is needed |
| `lab` | `build/lab`, the shader compiler as a program for this Mac |

After a change:

| Changed | Run |
| --- | --- |
| `userland/metal/driver` | `driver` |
| `userland/metal/compiler` | `compiler driver` |
| `userland/metal/backend` | `backend driver` |
| `userland/metal/mesa`, `shader_abi.h` | `all` |

`JOBS=8 ./build.py …` sets how many jobs run at once (4 without it), `LLVM=/path` another LLVM than Homebrew's.

## The bundle

`TurnipMetal.bundle` is an arm64e bundle signed ad hoc. The system must be willing to load it (our kernel is), and it belongs in
`/System/Library/Extensions`. Metal finds it by two properties of the accelerator's service in the I/O registry:

```
MetalPluginName      = "TurnipMetal"
MetalPluginClassName = "TurnipMetalDevice"
```

An application can also bring the bundle and use it alone, whatever driver the rest of the system has. The test application does so; see
[Testing](TESTING.md).

## The compiler on the Mac

`build/lab` compiles `.metallib` and `.air` files to machine code for the Adreno without a device, and tells what it cannot compile:

```bash
xcrun -sdk iphoneos metal -std=metal3.1 -mios-version-min=17.0 -o shaders.metallib shaders.metal
build/lab -v shaders.metallib                                      # OK or NO, function by function
IR3_SHADER_DEBUG=cs MESA_LOG=file MESA_LOG_LEVEL=debug build/lab -n '^name$' shaders.metallib      # the machine code
```
