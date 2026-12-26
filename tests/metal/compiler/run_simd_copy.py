# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Mac-only offline test using the Mesa, LLVM and build flags already prepared by host and lab."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--builder', type=Path, default=ROOT / 'build.py', help='Build script for an alternative host toolchain')
    parser.add_argument('--llvm-host', type=Path, help='LLVM host build, if supplied separately')
    args = parser.parse_args()
    settings = runpy.run_path(str(args.builder.resolve()))
    work, cache, llvm = (settings[n] for n in ('WORK', 'CACHE', 'LLVM'))
    host = args.llvm_host or work / 'llvm-host'
    flags = work / 'host/flags'
    archives = [work / 'host/libturnip.a', *(host / f'lib/libLLVM{n}.a' for n in settings['mc'].LLVM_LIBRARIES)]
    if not all(path.is_file() for path in (flags, *archives)):
        raise SystemExit('Prepare the host and lab targets first')
    compiler = ROOT / 'userland/metal/compiler'
    options = ['-std=c++20', '-O2', *flags.read_text().splitlines(),
               f'-isystem{cache}/llvm-src/llvm/include', f'-isystem{host}/include']
    sanitize = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']

    def clang(*args):
        subprocess.run([llvm / 'clang++', *args], check=True)

    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        sources = [p for p in sorted(compiler.glob('*.cpp')) if p.name != 'plugin.cpp']
        objects = settings['units'](sources, stage / 'objects', options)
        clang(*options, '-dynamiclib', '-o', stage / 'compiler.so', HERE / 'translate.cpp', *objects, *archives, '-lz')
        replay = stage / 'replay'
        clang(*options, '-Wall', '-Werror', *sanitize, '-o', replay, HERE / 'replay_simd_copy.cpp', *objects, *archives, '-lz')
        env = dict(os.environ, METAL_COMPILER_LAB=str(stage), LLVM_AS=str(llvm / 'llvm-as'))
        subprocess.run([sys.executable, '-B', HERE / 'test_simd_copy.py', '-v'], env=env, check=True)


if __name__ == '__main__':
    main()
