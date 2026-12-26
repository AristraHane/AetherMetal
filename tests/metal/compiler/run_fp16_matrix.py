# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Replay generated FP16 matrix NIR on a Mac using the existing host and lab dependencies."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

import air

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def fixture(ta, tb):
    """Synthetic 8 x 8 product with two independent transpose flags and a nonzero seed."""
    matrix = '<64 x half>'
    operation = '@air.simdgroup_matrix_8x8_'
    load = operation + 'load.v64f16.p1'
    store = operation + 'store.v64f16.p1'
    multiply = operation + 'multiply_accumulate.v64f16'
    declarations = f'''
declare {matrix} {load}(ptr addrspace(1), i64, <2 x i64>, i1)
declare void {store}({matrix}, ptr addrspace(1), i64, <2 x i64>, i1)
declare {matrix} {multiply}({matrix}, {matrix}, {matrix})'''
    body = f'''
%u = call {matrix} {load}(ptr addrspace(1) %a, i64 8, <2 x i64> zeroinitializer, i1 {ta})
%v = call {matrix} {load}(ptr addrspace(1) %b, i64 8, <2 x i64> zeroinitializer, i1 {tb})
%w = call {matrix} {load}(ptr addrspace(1) %c, i64 8, <2 x i64> zeroinitializer, i1 false)
%r = call {matrix} {multiply}({matrix} %u, {matrix} %v, {matrix} %w)
call void {store}({matrix} %r, ptr addrspace(1) %d, i64 8, <2 x i64> zeroinitializer, i1 false)
'''
    buffers = [(f'ptr addrspace(1) %{name}', f'!"air.buffer", !"air.location_index", i32 {i}, i32 1, !"air.read_write"')
               for i, name in enumerate('abcd')]
    return air.assemble(air.kernel(body, [], [], declarations, extra=buffers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--builder', type=Path, default=ROOT / 'build.py', help='Alternative host build script')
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
    os.environ['LLVM_AS'] = str(llvm / 'llvm-as')
    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        for a in (0, 1):
            for b in (0, 1):
                (stage / f'mat{a}{b}.bc').write_bytes(fixture(a, b))
        sources = [p for p in sorted(compiler.glob('*.cpp')) if p.name != 'plugin.cpp']
        objects = settings['units'](sources, stage / 'objects', options)
        replay = stage / 'replay'
        subprocess.run([llvm / 'clang++', *options, '-Wall', '-Werror', '-fsanitize=address,undefined',
                        '-fno-sanitize-recover=all', '-o', replay, HERE / 'replay_fp16_matrix.cpp',
                        *objects, *archives, '-lz'], check=True)
        subprocess.run([replay], check=True, cwd=stage)


if __name__ == '__main__':
    main()
