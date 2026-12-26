# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build the small ReLU network used by metal4.ml. No Python ML libraries or downloaded model required."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def varint(number):
    encoded = bytearray()
    while number > 127:
        encoded.append(128 | (number & 127))
        number >>= 7
    encoded.append(number)
    return bytes(encoded)


def field(key, value):
    if isinstance(value, int):
        return varint(8 * key) + varint(value)
    return varint(8 * key + 2) + varint(len(value)) + value


def entry(key, value):
    return field(1, key) + field(2, value)


def model():
    # Core ML Model, specification v6. A single MIL function main(x) returning relu(x).
    shape = (1, 16)

    def feature(name):
        array = b''.join(field(1, dim) for dim in shape) + field(2, 65568)  # FLOAT32
        return field(1, name) + field(3, field(5, array))

    def value(name):
        tensor = field(1, 11) + field(2, len(shape))  # MIL FLOAT32
        tensor += b''.join(field(3, field(1, field(1, dim))) for dim in shape)
        return entry(name, field(1, tensor))

    description = field(1, feature(b'x')) + field(10, feature(b'y'))
    relu = field(1, b'relu') + field(2, entry(b'x', field(1, field(1, b'x')))) + field(3, value(b'y'))
    block = field(2, b'y') + field(3, relu)
    function = field(1, value(b'x')) + field(2, b'CoreML5') + field(3, entry(b'CoreML5', block))
    program = field(1, 1) + field(2, entry(b'main', function))
    return field(1, 6) + field(2, description) + field(502, program)


def build(work, sdk):
    target = 'macos26.0' if sdk == 'macosx' else 'ios26.0'
    (work / 'relu.mlmodel').write_bytes(model())

    def tool(name):
        return Path(subprocess.check_output(['xcrun', '--sdk', sdk, '--find', name], text=True).strip())

    compiler, builder = tool('coremlcompiler'), tool('metal-package-builder')
    # A downloaded Metal toolchain may be mounted outside Xcode. The builder looks for
    # XcodeDefault.xctoolchain beside Metal.xctoolchain. Recreate that layout just for this invocation.
    if not (builder.parents[3] / 'XcodeDefault.xctoolchain/usr/bin/coremlcompiler').exists():
        metal = work / 'Metal.xctoolchain'
        (metal / 'usr/bin').mkdir(parents=True)
        (work / 'XcodeDefault.xctoolchain').symlink_to(compiler.parents[2])
        (metal / 'System').symlink_to(builder.parents[2] / 'System')
        builder = Path(shutil.copy2(builder, metal / 'usr/bin'))
    subprocess.run([compiler, 'upgrade', 'relu.mlmodel', '.'], cwd=work, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([builder, '-ml', 'relu.mlpackage', '--mtargetos', target, '-o', 'relu.mtlpackage'],
                   cwd=work, check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    destination = Path(sys.argv[1]).resolve() / 'relu.mtlpackage'
    try:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            build(source, sys.argv[2])
            shutil.copytree(source / destination.name, destination, dirs_exist_ok=True)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f'metal4.ml fixture unavailable ({error})', file=sys.stderr)
