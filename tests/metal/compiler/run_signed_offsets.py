# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Verify signed buffer indices through AIR translation and Turnip address lowering."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

import air

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def cases(stage):
    for width in (1, 8, 16, 32, 64):
        cast = 'sext' if width == 64 else 'trunc'
        op = '' if width == 32 else f'%i = {cast} i32 %x to i{width}'
        var = '%x' if width == 32 else '%i'
        forms = [(op, f'i{width} {var}', lambda x: x)]
        if width == 32:
            forms += [('%i = zext i32 %x to i64', 'i64 %i', lambda x: x),
                      ('%i = and i32 %x, 63', 'i32 %i', lambda x: x & 63),
                      ('%i = lshr i32 %x, 1', 'i32 %i', lambda x: x >> 1)]
        for number, (op, index, convert) in enumerate(forms):
            for inbound in ('', 'inbounds'):
                for stride in (4, 12):
                    ty = 'i32' if stride == 4 else '{ i32, i32, i32 }'
                    field = '' if stride == 4 else ', i32 1'
                    path = stage / f'index-{width}-{number}-{inbound}-{stride}.bc'
                    path.write_bytes(air.assemble(f'''define void @test(ptr addrspace(1) %b) {{
%x = load i32, ptr addrspace(1) %b
{op}
%p = getelementptr {inbound} {ty}, ptr addrspace(1) %b, {index}{field}
%v = load i16, ptr addrspace(1) %p
%q = getelementptr inbounds i16, ptr addrspace(1) %p, i64 1
store i16 %v, ptr addrspace(1) %q
ret void
}}
!air.kernel = !{{!0}}
!0 = !{{ptr @test, !{{}}, !{{!{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}}}}}}
'''))
                    for value in ((-1, 0) if width == 1 else (-127, -1, 0, 4, 127)):
                        if value < 0 and number in (1, 3):
                            continue  # a zero extension or logical shift would leave the synthetic array
                        offset = convert(value) * stride + (4 if field else 0)
                        assert -65536 <= offset <= 65536 - 4
                        yield from (path, str(value), str(offset))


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
        inputs = list(cases(stage))
        sources = [p for p in sorted(compiler.glob('*.cpp')) if p.name not in ('compiler.cpp', 'machine_code.cpp', 'plugin.cpp')]
        objects = settings['units'](sources, stage / 'objects', options)
        replay = stage / 'replay'
        subprocess.run([llvm / 'clang++', *options, '-UNDEBUG', '-Wall', '-Werror', '-fsanitize=address,undefined',
                        '-fno-sanitize-recover=all', '-I', compiler, '-o', replay, HERE / 'replay_signed_offsets.cpp',
                        *objects, *archives, '-Wl,-dead_strip', '-lz'], check=True)
        subprocess.run([replay, *inputs], check=True)


if __name__ == '__main__':
    main()
