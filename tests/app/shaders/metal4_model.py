# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build test networks for Metal 4. No Python ML libraries or downloaded model required."""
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


def model(shape, inputs, nodes, half):
    # Each node has one output and either one or two inputs of the same shape.
    def feature(name):
        array = b''.join(field(1, dim) for dim in shape) + field(2, 65552 if half else 65568)
        return field(1, name) + field(3, field(5, array))

    def value(name):
        tensor = field(1, 10 if half else 11) + field(2, len(shape))
        tensor += b''.join(field(3, field(1, field(1, dim))) for dim in shape)
        return entry(name, field(1, tensor))

    description = b''.join(field(1, feature(name)) for name in inputs) + field(10, feature(b'y'))
    block = field(2, b'y')
    for kind, output, *args in nodes:
        op = field(1, kind)
        for key, arg in zip((b'x', b'y'), args):
            op += field(2, entry(key, field(1, field(1, arg))))
        block += field(3, op + field(3, value(output)))
    deployment = b'CoreML6' if half else b'CoreML5'
    function = b''.join(field(1, value(name)) for name in inputs)
    function += field(2, deployment) + field(3, entry(deployment, block))
    program = field(1, 1) + field(2, entry(b'main', function))
    return field(1, 7 if half else 6) + field(2, description) + field(502, program)


models = {
    'relu': ((1, 16), (b'x',), [(b'relu', b'y', b'x')], False),
    'combine': ((3, 32), (b'a', b'b'), [(b'add', b'sum', b'a', b'b'), (b'relu', b'pos', b'sum'),
                                            (b'mul', b'y', b'pos', b'a')], False),
    'curve': ((2, 3, 32), (b'x',), [(b'mul', b'sq', b'x', b'x'), (b'add', b'y', b'sq', b'x')], True),
}


def build(work, sdk, name):
    target = 'macos26.0' if sdk == 'macosx' else 'ios26.0'
    (work / f'{name}.mlmodel').write_bytes(model(*models[name]))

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
    subprocess.run([compiler, 'upgrade', f'{name}.mlmodel', '.'], cwd=work, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([builder, '-ml', f'{name}.mlpackage', '--mtargetos', target, '-o', f'{name}.mtlpackage'],
                   cwd=work, check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    for name in models:
        destination = Path(sys.argv[1]).resolve() / f'{name}.mtlpackage'
        try:
            with tempfile.TemporaryDirectory() as temp:
                source = Path(temp)
                build(source, sys.argv[2], name)
                shutil.copytree(source / destination.name, destination, dirs_exist_ok=True)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f'metal4.ml {name} fixture unavailable ({error})', file=sys.stderr)
