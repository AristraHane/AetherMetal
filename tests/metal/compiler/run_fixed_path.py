# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Exercise constant path selection with LLVM, AddressSanitizer and UBSan."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--llvm-config', default=os.environ.get('LLVM_CONFIG'))
    args = p.parse_args()
    if not args.llvm_config:
        prefix = os.environ.get('LLVM')
        if prefix:
            args.llvm_config = Path(prefix) / 'bin/llvm-config'
        elif shutil.which('llvm-config'):
            args.llvm_config = shutil.which('llvm-config')
        elif shutil.which('brew'):
            prefix = subprocess.check_output(['brew', '--prefix', 'llvm'], text=True).strip()
            args.llvm_config = Path(prefix) / 'bin/llvm-config'
        else:
            p.error('Supply --llvm-config for a local LLVM installation with clang++')

    def llvm(*opts):
        return shlex.split(subprocess.check_output([args.llvm_config, *opts], text=True))

    compiler = Path(llvm('--bindir')[0]) / 'clang++'
    include = subprocess.check_output([args.llvm_config, '--includedir'], text=True).strip()
    flags = [x for x in llvm('--cxxflags') if not x.startswith(('-I', '-std='))]
    libs = llvm('--ldflags', '--libs', 'analysis', 'asmparser', '--system-libs')
    with TemporaryDirectory() as tmp:
        test = Path(tmp) / 'replay'
        subprocess.run([compiler, *flags, '-isystem', include, '-std=c++20', '-O1', '-UNDEBUG',
                        '-Wall', '-Werror', '-fno-omit-frame-pointer', '-fsanitize=address,undefined',
                        '-fno-sanitize-recover=all', '-o', test, HERE / 'replay_fixed_path.cpp', *libs],
                       cwd=tmp, check=True)
        subprocess.run([test], cwd=tmp, check=True)


if __name__ == '__main__':
    main()
