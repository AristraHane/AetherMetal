#!/usr/bin/env python3
# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build AetherMetal for iOS (arm64e) on a Mac. See docs/BUILDING.md.

  ./build.py setup       fetch the pinned Mesa and LLVM, and Meson into a virtual environment (.cache/)
  ./build.py all         everything below in order: build/TurnipMetal.bundle

  ./build.py host        the shader compiler for this Mac, and the driver's built-in shaders
  ./build.py turnip      Mesa's compiler for the plug-in
  ./build.py backend     Mesa's Turnip and the back end
  ./build.py llvm        LLVM's bitcode reader
  ./build.py compiler    build/libAdrenoCompiler.dylib
  ./build.py driver      build/TurnipMetal.bundle
  ./build.py lab         the shader compiler as a program of this Mac, over .metallib files: build/lab

After a change to userland/metal/driver only `driver` is needed, after one to userland/metal/compiler `compiler driver`,
after one to userland/metal/backend `backend driver`, after one to userland/metal/mesa or shader_abi.h `all`.

Environment: JOBS (4), LLVM (/opt/homebrew/opt/llvm)."""
import hashlib
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE, OUT = ROOT / '.cache', ROOT / 'build'
WORK = CACHE / 'ios'
METAL = ROOT / 'userland/metal'
LLVM = Path(os.environ.get('LLVM', '/opt/homebrew/opt/llvm')) / 'bin'
LD = '/usr/bin/ld'
JOBS = os.environ.get('JOBS', '4')
IOS = '26.0'
PYTHON = ('meson==1.12.1', 'ninja==1.13.2', 'mako==1.4.3', 'pyyaml==6.0.3', 'packaging', 'markupsafe')

sys.path.insert(0, str(ROOT / 'tools/build-support'))
sys.dont_write_bytecode = True
import metal_backend as mb
import metal_compiler as mc
import metal_driver as md


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def ask(*args):
    return run(*args, capture_output=True, text=True).stdout.strip()


SDK = Path(ask('xcrun', '--sdk', 'iphoneos', '--show-sdk-path'))
SDK_VERSION = ask('xcrun', '--sdk', 'iphoneos', '--show-sdk-version')
TARGET = ['-target', f'arm64e-apple-ios{IOS}', '-isysroot', str(SDK), '-fstack-protector-strong']


def setup():
    CACHE.mkdir(exist_ok=True)
    venv = CACHE / 'venv'
    if not (venv / 'bin/meson').is_file():
        run(sys.executable, '-m', 'venv', venv)
        run(venv / 'bin/pip', 'install', '--quiet', *PYTHON)
    store = CACHE / 'mesa.git'
    if not store.is_dir():
        run('git', 'init', '--quiet', '--bare', store)
    if subprocess.run(['git', '-C', store, 'cat-file', '-e', mb.PIN['commit'] + '^{commit}'], stderr=subprocess.DEVNULL).returncode:
        run('git', '-C', store, 'fetch', '--depth', '1', mb.PIN['url'], mb.PIN['commit'])
    pin = tomllib.loads((ROOT / 'pins/metal-compiler.lock.toml').read_text())['llvm']
    source = CACHE / 'llvm-src'
    for name, digest in pin['sha256'].items():
        if (source / name).is_dir():
            continue
        archive = CACHE / f'{name}-{pin["version"]}.tar.xz'
        if not archive.is_file():
            print('fetching', archive.name, flush=True)
            urllib.request.urlretrieve(pin['url'].format(name=name), archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
            raise SystemExit(f'{archive} is not the file the pin names')
        with tarfile.open(archive) as files:
            files.extractall(source, filter='data')
        (source / f'{name}-{pin["version"]}.src').rename(source / name)
        archive.unlink()


def environment():
    venv = CACHE / 'venv/bin'
    missing = [t for t in ('clang++', 'llvm-ar', 'llvm-nm', 'llvm-ranlib') if not (LLVM / t).exists()]
    if missing or not (venv / 'meson').is_file():
        raise SystemExit(f'{LLVM} has no {", ".join(missing)}: brew install llvm' if missing else 'run ./build.py setup first')
    os.environ.update(PATH=f'{venv}:/opt/homebrew/opt/bison/bin:{os.environ["PATH"]}', LC_ALL='C', PYTHONDONTWRITEBYTECODE='1', TOOLCHAIN='homebrew-llvm',
                      NINJA_STATUS='[%f/%t] ')
    for name in ('CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS'):
        os.environ.pop(name, None)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    mb.LLVM = mc.LLVM = md.LLVM = LLVM
    mb.LINKER = LD


def tree():
    """Mesa is unpacked and patched only when the series has changed; the sources beside it always follow ours."""
    mb.prepare(CACHE / 'mesa.git', WORK / 'mesa')


def cross():
    file = WORK / 'ios.cross'
    text = '[binaries]\n' + ''.join(f"{k} = ['{LLVM / t}']\n" for k, t in (('c', 'clang'), ('cpp', 'clang++'), ('objc', 'clang')))
    text += f"ar = '{LLVM / 'llvm-ar'}'\npkg-config = '/usr/bin/false'\n"
    text += "[host_machine]\nsystem = 'darwin'\nsubsystem = 'ios'\nkernel = 'xnu'\ncpu_family = 'aarch64'\ncpu = 'arm64'\nendian = 'little'\n"
    text += '[properties]\nneeds_exe_wrapper = true\n[built-in options]\n'
    for key in ('c', 'cpp', 'objc'):
        text += f'{key}_args = {TARGET!r}\n{key}_link_args = {[*TARGET, "--ld-path=" + LD]!r}\n'
    if not file.is_file() or file.read_text() != text:
        file.write_text(text)
    return file


class MacBuild(mb.Build):
    """This Mac's own build: Apple's names have a leading underscore too."""

    def __init__(self, tree, directory, options):
        super().__init__(tree, directory, options, None, JOBS)
        self.prefix, self.nm, self.ar = '_', LLVM / 'llvm-nm', LLVM / 'llvm-ar'


NO_KERNEL = 'freedreno-kmds=wsl'
RELEASE = ['buildtype=release', 'b_ndebug=true']


def host():
    build = MacBuild(WORK / 'mesa', WORK / 'build-host', [NO_KERNEL, 'buildtype=release', 'b_ndebug=false'])
    library = build.archive(WORK / 'host/libturnip.a', vulkan=False)
    (WORK / 'host/flags').write_text(build.flags())
    source = build.tree / 'src/freedreno/vulkan/darwin/backend/builtin_shaders.cc'
    program, header = WORK / 'builtin-shaders', WORK / 'builtin_shaders.h'
    run('c++', build.compile(source, 'tu_shader.cc', WORK / 'builtin-shaders.o', '-std=c++20'), library, '-lz', '-o', program)
    text = ask(program) + '\n'
    if not header.is_file() or header.read_text() != text:
        header.write_text(text)


def turnip():
    build = mb.Build(WORK / 'mesa', WORK / 'build-compiler', [NO_KERNEL, *RELEASE], cross(), JOBS)
    build.archive(WORK / 'compiler/libturnip.a', vulkan=False)
    (WORK / 'compiler/flags').write_text(build.flags())


def backend():
    host()                                             # the built-in shaders are compiled there and are part of the driver
    options = ['freedreno-kmds=darwin', f'turnip-builtin-shaders={WORK / "builtin_shaders.h"}', *RELEASE]
    mb.Build(WORK / 'mesa', WORK / 'build-driver', options, cross(), JOBS).archive(WORK / 'driver/libadreno.a', vulkan=True)


def generator(*targets):
    """LLVM of the pinned version for this Mac: the generator of its tables must be of its sources' own version."""
    build = WORK / 'llvm-host'
    if not (build / 'build.ninja').is_file():
        run('cmake', '-G', 'Ninja', '-S', CACHE / 'llvm-src/llvm', '-B', build, '-DCMAKE_BUILD_TYPE=MinSizeRel', '-DLLVM_TARGETS_TO_BUILD=',
            *(f'-DLLVM_{n}=OFF' for n in ('INCLUDE_TESTS', 'INCLUDE_BENCHMARKS', 'INCLUDE_EXAMPLES', 'ENABLE_ZSTD', 'ENABLE_ZLIB', 'ENABLE_LIBXML2')),
            stdout=subprocess.DEVNULL)
    run('ninja', '-C', build, '-j' + JOBS, *targets)
    return build


def llvm():
    # Two files of LLVM 21 use malloc() and setpriority() without their headers, which this SDK no longer brings along: stdlib.h has both.
    build, flags = WORK / 'llvm-build', shlex.join(TARGET)
    tables = generator('llvm-tblgen') / 'bin/llvm-tblgen'
    wanted = dict(
        CMAKE_SYSTEM_NAME='Darwin', CMAKE_SYSTEM_PROCESSOR='arm64', CMAKE_OSX_SYSROOT=SDK, CMAKE_BUILD_TYPE='MinSizeRel',
        CMAKE_C_COMPILER=LLVM / 'clang', CMAKE_CXX_COMPILER=LLVM / 'clang++', CMAKE_ASM_COMPILER=LLVM / 'clang', CMAKE_AR=LLVM / 'llvm-ar',
        CMAKE_RANLIB=LLVM / 'llvm-ranlib', CMAKE_C_FLAGS=flags, CMAKE_CXX_FLAGS=flags + ' -include stdlib.h', CMAKE_TRY_COMPILE_TARGET_TYPE='STATIC_LIBRARY',
        LLVM_NATIVE_TOOL_DIR=LLVM, LLVM_TABLEGEN=tables, LLVM_HOST_TRIPLE='arm64e-apple-darwin25', LLVM_TARGETS_TO_BUILD='',
        **{'LLVM_' + n: 'OFF' for n in (
            'BUILD_TOOLS', 'INCLUDE_TESTS', 'INCLUDE_UTILS', 'INCLUDE_EXAMPLES', 'INCLUDE_BENCHMARKS', 'INCLUDE_DOCS', 'ENABLE_ZLIB', 'ENABLE_ZSTD',
            'ENABLE_LIBXML2', 'ENABLE_LIBEDIT', 'ENABLE_LIBPFM', 'ENABLE_ASSERTIONS', 'ENABLE_CRASH_OVERRIDES', 'ENABLE_BACKTRACES')})
    stamp, text = build / 'options', '\n'.join(f'{k}={v}' for k, v in wanted.items())
    if not stamp.is_file() or stamp.read_text() != text:
        shutil.rmtree(build, ignore_errors=True)
        build.mkdir(parents=True)
        run('cmake', '-G', 'Ninja', '-S', CACHE / 'llvm-src/llvm', '-B', build, *(f'-D{k}={v}' for k, v in wanted.items()), stdout=subprocess.DEVNULL)
        stamp.write_text(text)
    run('ninja', '-C', build, '-j' + JOBS, *('LLVM' + n for n in mc.LLVM_LIBRARIES))


def units(sources, objects, flags):
    objects.mkdir(parents=True, exist_ok=True)

    def one(source):
        target = objects / (source.stem + '.o')
        return target, subprocess.run([str(a) for a in (LLVM / 'clang++', *flags, '-c', source, '-o', target)]).returncode

    with ThreadPoolExecutor(int(JOBS)) as pool:
        made = list(pool.map(one, sources))
    if any(code for _, code in made):
        raise SystemExit(1)
    return [target for target, _ in made]


def lines(file):
    return file.read_text().split('\n')[:-1]


def compiler():
    includes = [f'-isystem{CACHE / "llvm-src/llvm/include"}', f'-isystem{WORK / "llvm-build/include"}']
    flags = [*TARGET, '-std=c++20', '-O2', '-fvisibility=hidden', '-Wall', *lines(WORK / 'compiler/flags'), *includes]
    objects = units(sorted((METAL / 'compiler').glob('*.cpp')), WORK / 'objects-compiler', flags)
    product = OUT / 'libAdrenoCompiler.dylib'
    run(LD, '-dylib', '-arch', 'arm64e', '-platform_version', 'ios', IOS, SDK_VERSION, '-syslibroot', SDK, '-dead_strip', '-S', '-x', '-install_name',
        '@rpath/libMetalCompiler.dylib', '-exported_symbol', '_MTLCompiler*', '-o', product, *objects, WORK / 'compiler/libturnip.a',
        *(WORK / f'llvm-build/lib/libLLVM{n}.a' for n in mc.LLVM_LIBRARIES), '-lc++', '-lz', '-lSystem')
    run('/usr/bin/codesign', '-f', '-s', '-', product)
    print(product, product.stat().st_size)


def lab():
    libraries = generator(*('LLVM' + n for n in mc.LLVM_LIBRARIES)) / 'lib'
    includes = [f'-isystem{CACHE / "llvm-src/llvm/include"}', f'-isystem{libraries.parent / "include"}']
    flags = ['-std=c++20', '-O2', *lines(WORK / 'host/flags'), *includes]
    sources = [f for f in sorted((METAL / 'compiler').glob('*.cpp')) if f.name != 'plugin.cpp']
    objects = units([*sources, ROOT / 'tools/lab.cpp'], WORK / 'objects-lab', flags)
    run(LLVM / 'clang++', '-o', OUT / 'lab', *objects, WORK / 'host/libturnip.a', *(libraries / f'libLLVM{n}.a' for n in mc.LLVM_LIBRARIES), '-lz')


def driver():
    flags = [*TARGET, '-std=c++20', '-O2', '-fobjc-arc', '-fno-exceptions', '-fvisibility=hidden', '-Wall', '-Wno-unguarded-availability-new',
             '-I', WORK / 'mesa/include']
    objects = units(sorted((METAL / 'driver').glob('*.mm')), WORK / 'objects-driver', flags)
    frameworks = WORK / 'frameworks'                   # what the driver uses of a framework that has no SDK
    (frameworks / 'IOGPU.framework').mkdir(parents=True, exist_ok=True)
    (frameworks / 'IOGPU.framework/IOGPU.tbd').write_text(md.IOGPU_TBD.replace('arm64e-macos', 'arm64e-ios').replace('/Versions/A', ''))
    bundle = OUT / 'TurnipMetal.bundle'
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir(parents=True)
    names = ['Foundation', 'CoreFoundation', 'Metal', 'IOSurface', 'IOKit', 'IOGPU']
    run(LD, '-arch', 'arm64e', '-platform_version', 'ios', IOS, SDK_VERSION, '-syslibroot', SDK, '-bundle', '-dead_strip', '-exported_symbol', md.PRINCIPAL,
        '-F', frameworks, '-S', '-o', bundle / 'TurnipMetal', *objects, WORK / 'driver/libadreno.a', *(a for n in names for a in ('-framework', n)),
        '-lobjc', '-lc++', '-lz', '-lSystem')
    info = plistlib.loads((METAL / 'driver/Info.plist').read_bytes())
    del info['LSMinimumSystemVersion']
    info.update(CFBundleSupportedPlatforms=['iPhoneOS'], MinimumOSVersion=IOS)
    (bundle / 'Info.plist').write_bytes(plistlib.dumps(info))
    plugin = bundle / 'libAdrenoCompiler.dylib'
    shutil.copyfile(OUT / 'libAdrenoCompiler.dylib', plugin)
    plugin.chmod(0o755)
    identity = plugin.read_bytes() + b''.join((METAL / n).read_bytes() for n in ('shader_abi.h', 'ray_abi.h'))
    (bundle / 'compiler.identity').write_bytes(hashlib.sha256(identity).digest())
    run('/usr/bin/codesign', '-f', '-s', '-', bundle)
    print(bundle, sum(f.stat().st_size for f in bundle.rglob('*') if f.is_file()))


STEPS = {'host': host, 'turnip': turnip, 'backend': backend, 'llvm': llvm, 'compiler': compiler, 'driver': driver, 'lab': lab}

if __name__ == '__main__':
    wanted = sys.argv[1:]
    if not wanted or set(wanted) - {'setup', 'all', *STEPS}:
        raise SystemExit(__doc__)
    if 'setup' in wanted:
        setup()
    steps = [s for w in wanted if w != 'setup' for s in (('turnip', 'backend', 'llvm', 'compiler', 'driver') if w == 'all' else (w,))]
    if steps:
        environment()
        if set(steps) & {'host', 'turnip', 'backend'} or not (WORK / 'mesa').is_dir():
            tree()
        for step in steps:
            print(f'== {step}', flush=True)
            STEPS[step]()
