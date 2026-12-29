# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Run both render record and sparse fragment loop checks after ./build.py host."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HOST = ROOT / '.cache/ios/host'


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    flags = (HOST / 'flags').read_text().splitlines()
    common = ('-Wall', '-Wextra', '-Werror', '-O1', '-UNDEBUG')
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        run('clang++', '-std=c++20', *common, '-Iuserland/metal',
            '-isystem.cache/ios/mesa/include', '-fsanitize=address,undefined',
            '-fno-sanitize-recover=all', HERE / 'replay_render_offsets.cpp', '-o', out / 'offsets')
        run(out / 'offsets')
        run('clang', '-std=c11', *flags, *common, '-Wno-unused-function',
            '-c', HERE / 'replay_sparse_reductions.c', '-o', out / 'test.o')
        run('clang++', out / 'test.o', HOST / 'libturnip.a', '-lz', '-o', out / 'sparse')
        run(out / 'sparse')


if __name__ == '__main__':
    main()
