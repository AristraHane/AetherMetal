# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Mac CPU test. Run python3 -B tests/metal/run_arguments.py with Xcode installed."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
METAL = HERE.parents[1] / 'userland/metal'


def main():
    with TemporaryDirectory() as folder:
        stage = Path(folder)
        # Compile the original headers unchanged. The fixture supplies the resource
        # fields they access, a CPU allocator and opaque handles for unused objects.
        for header in ('Arguments.h', 'Upkeep.h', 'Hazards.h'):
            shutil.copyfile(METAL / 'driver' / header, stage / header)
        for name in ('Buffer', 'States', 'Texture', 'Memory'):
            (stage / f'{name}.h').touch()
        (stage / 'vulkan').mkdir()
        (stage / 'vulkan/vulkan_core.h').touch()
        pipeline = (METAL / 'driver/Pipeline.h').read_text()
        start = pipeline.index('struct StageInterface {')
        (stage / 'Pipeline.h').write_text(pipeline[start:pipeline.index('\n};', start) + 3] + '\n')
        env = dict(os.environ, TMPDIR=folder + os.sep)
        subprocess.run(['xcrun', '--sdk', 'macosx', 'clang++', '-std=c++20', '-fobjc-arc', '-fno-modules',
                        '-O1', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                        '-fno-sanitize-recover=all', '-I', stage, '-I', METAL, HERE / 'arguments.mm',
                        '-framework', 'Foundation', '-o', stage / 'arguments'], env=env, check=True)
        subprocess.run([stage / 'arguments'], env=env, check=True)


if __name__ == '__main__':
    main()
