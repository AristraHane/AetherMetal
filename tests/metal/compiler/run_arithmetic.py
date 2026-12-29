# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Check integer reconstruction and preservation of floating expressions with the host Mesa build."""
import argparse
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--builder', type=Path, default=ROOT / 'build.py', help='Alternative host build script')
    settings = runpy.run_path(str(parser.parse_args().builder.resolve()))
    host = settings['WORK'] / 'host'
    flags, library = host / 'flags', host / 'libturnip.a'
    if not flags.is_file() or not library.is_file():
        raise SystemExit('Prepare the host target first')
    with TemporaryDirectory() as temporary:
        test = Path(temporary) / 'arithmetic'
        subprocess.run([settings['LLVM'] / 'clang++', '-std=c++20', '-O2', *flags.read_text().splitlines(),
                        '-UNDEBUG', '-Wall', '-Werror', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                        '-o', test, HERE / 'replay_arithmetic.cpp', ROOT / 'userland/metal/compiler/arithmetic.cpp',
                        library, '-lz'], check=True)
        subprocess.run([test], check=True)


if __name__ == '__main__':
    main()
