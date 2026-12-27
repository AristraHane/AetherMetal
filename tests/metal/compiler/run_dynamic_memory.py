# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Compile the memory transfer fixtures with Xcode, then with the repository's host compiler."""
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2] / 'build/lab'
EXPECTED = {
    'memcpy': 'copy_bytes copy_halfwords copy_words copy_const copy_wide via_shared via_private fixed_copy',
    'memmove': 'slide_bytes slide_halfwords slide_words slide_wide slide_words_wide fixed_move',
    'memset': 'fill_bytes fill_halfwords fill_words fixed_fill',
}
KERNELS = {name: op for op, names in EXPECTED.items() for name in names.split()}


def check_inputs(ir):
    """Fail explicitly if a front end change makes a fixture miss the intended lowering."""
    bodies = dict(re.findall(r'^define [^@\n]*@(\w+)\([^\n]*\{(.*?)^\}', ir, re.M | re.S))
    for name, op in KERNELS.items():
        calls = [s for s in bodies.get(name, '').splitlines() if 'call ' in s and f'@llvm.{op}.' in s]
        count = 2 if name.startswith('via_') else 1
        length = {'fixed_copy': '64', 'fixed_move': '64', 'fixed_fill': '29'}.get(name, r'%[\w.]+')
        end = rf', i(?:32|64) {length}, i1 false\)'
        if len(calls) != count or any(not re.search(end, s) for s in calls):
            raise SystemExit(f'Unexpected AIR for {name}, expected {count} nonvolatile {op} call(s)')
        if op == 'memset' and not re.search(r', i8 %[\w.]+, i(?:32|64) ', calls[0]):
            raise SystemExit(f'Expected a runtime fill value for {name}')


def check_results(result):
    seen = set()
    for line in result.stdout.splitlines():
        match = re.fullmatch(r'OK\tdynamic\.metallib\t(\w+)\t[1-9]\d* bytes', line)
        if not match or match[1] not in KERNELS or match[1] in seen:
            raise SystemExit(f'Unexpected compiler result: {line}')
        seen.add(match[1])
    if seen != set(KERNELS):
        raise SystemExit(f'Missing functions: {sorted(set(KERNELS) - seen)}')
    if f'{len(seen)} functions, 0 ended the compiler' not in result.stderr.splitlines():
        raise SystemExit(f'Unexpected compiler summary: {result.stderr}')
    print(f'PASS {len(seen)} kernels compiled (16 dynamic, 2 fixed controls)')


def main():
    if not LAB.is_file():
        raise SystemExit('Build the host compiler first with ./build.py host lab')
    with TemporaryDirectory() as tmp:
        def run(*args, **options):
            return subprocess.run(args, cwd=tmp, env=dict(os.environ, TMPDIR=tmp + os.sep),
                                  check=True, text=True, **options)

        metal = ['xcrun', '-sdk', 'iphoneos', 'metal', '-std=metal3.1', '-target', 'air64-apple-ios17.0',
                 '-Werror', HERE / 'dynamic_memory.metal']
        run(*metal, '-S', '-emit-llvm', '-o', 'dynamic.ll')
        check_inputs((Path(tmp) / 'dynamic.ll').read_text())
        run(*metal, '-o', 'dynamic.metallib')
        check_results(run(LAB, '-j', '1', '-v', 'dynamic.metallib', capture_output=True))


if __name__ == '__main__':
    main()
