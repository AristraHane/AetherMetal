# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Stage an original test tile through threadgroup memory and copy it back to a strided buffer."""
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

import air
import lab


def stage(size=4, alignment=4, edge=0, flat=False, legacy=False):
    """One SIMD group, two completed events. Pass the shape and signed origin at dispatch time."""
    declarations = ['@tile = internal addrspace(3) global [2048 x i32] undef, align 16',
                    'declare void @air.wait_simdgroup_events(i32, ptr)',
                    'declare i1 @air.is_null_simdgroup_event(ptr)',
                    'declare ptr @air.get_null_simdgroup_event()']
    body = ['%events = alloca [2 x ptr], align 8',
            '%last = getelementptr ptr, ptr %events, i32 1',
            '%empty = call ptr @air.get_null_simdgroup_event()',
            'store ptr %empty, ptr %last, align 8']
    # The four fields are (width, height) for both rectangles, origin, then source and destination row pitches.
    for index, name in enumerate(('dst', 'src', 'offset', 'pitch')):
        body.extend([f'%p_{name} = getelementptr <2 x i64>, ptr addrspace(1) %config, i32 {index}',
                     f'%{name} = load <2 x i64>, ptr addrspace(1) %p_{name}, align 16'])
    for index, name in enumerate(('input', 'output')):
        body.append(f'%{name}Row = extractelement <2 x i64> %pitch, i32 {index}')

    def copy(event, to, source, target, dst_step, dst_pitch, src_step, src_pitch, extent, origin, mode):
        other = 4 - to
        name = f'air.simdgroup_async_copy_{1 if flat else 2}d.p{to}i8.p{other}i8'
        args = [('i64', size)]
        if not legacy:
            args.append(('i64', alignment))
        args.append((f'ptr addrspace({to})', target))
        if not flat:
            args += [('i64', dst_pitch), ('i64', dst_step), ('<2 x i64>', '%dst')]
        args.append((f'ptr addrspace({other})', source))
        if flat:
            args.append(('i64', 127))
        else:
            args += [('i64', src_pitch), ('i64', src_step), ('<2 x i64>', extent), ('<2 x i64>', origin), ('i32', mode)]
        declarations.append(f"declare ptr @{name}({', '.join(t for t, _ in args)})")
        body.append(f"%{event} = call ptr @{name}({', '.join(f'{t} {v}' for t, v in args)})")
        body.extend([f'store ptr %{event}, ptr %events, align 8', 'call void @air.wait_simdgroup_events(i32 2, ptr %events)'])

    copy('load', 3, '%input', '@tile', 2, 48, 3, '%inputRow', '%src', '%offset', edge)
    copy('save', 1, '@tile', '%output', 4, '%outputRow', 2, 48, '%dst', 'zeroinitializer', 0)
    body.extend(['%none = call i1 @air.is_null_simdgroup_event(ptr %empty)',
                 '%bad1 = call i1 @air.is_null_simdgroup_event(ptr %load)',
                 '%bad2 = call i1 @air.is_null_simdgroup_event(ptr %save)',
                 '%bad = or i1 %bad1, %bad2', '%ok = xor i1 %bad, true',
                 '%both = and i1 %none, %ok', '%r0 = zext i1 %both to i32'])
    buffers = [(f'ptr addrspace(1) %{name}', f'!"air.buffer", !"air.location_index", i32 {number}, i32 1, !"air.read_write"')
               for number, name in enumerate(('input', 'output', 'config'), 1)]
    return air.assemble(air.kernel('\n'.join(body), [], ['i32'], '\n'.join(declarations), extra=buffers))


def variants():
    for size, alignment in ((1, 1), (2, 2), (3, 1), (4, 4), (4, 1), (8, 8), (16, 16)):
        for flat, edge in ((True, 0), (False, 0), (False, 1)):
            for legacy in (False, True):
                yield size, alignment, edge, flat, legacy


class SimdCopy(unittest.TestCase):
    def test_header_layout(self):
        self.assertTrue(lab._compiler.matches_layout(*lab._layout))
        for field in range(len(lab._layout)):
            changed = list(lab._layout)
            changed[field] += 1
            self.assertFalse(lab._compiler.matches_layout(*changed))

    def test_tile_and_flat_copy(self):
        for args in variants():
            with self.subTest(variant=args):
                nir, header = lab.compile(stage(*args), lab.COMPUTE)
                self.assertTrue(nir and header.codeBytes[0])
                self.assertEqual(header.threadExecutionWidth, 32)
                self.assertEqual(header.threadgroupBytes, 8192)
                self.assertEqual(header.arguments.buffers & 7, 7)
                self.assertTrue(header.arguments.writtenBuffers & (1 << 2))

    @unittest.skipUnless((lab.BUILD / 'replay').is_file(), 'requires the NIR replay executable')
    def test_nir_round_trip(self):
        with TemporaryDirectory() as directory:
            rows = []
            for size, alignment, edge, flat, legacy in variants():
                name = f'{len(rows)}.bc'
                (Path(directory) / name).write_bytes(stage(size, alignment, edge, flat, legacy))
                rows.append(f'{name} {size} {int(flat)} {edge}')
            subprocess.run([(lab.BUILD / 'replay').resolve()], cwd=directory, input='\n'.join(rows) + '\n', text=True, check=True, timeout=120)

    def test_invalid_arguments_are_refused(self):
        for args, message in [({'size': 0}, 'element size'), ({'size': 17}, 'element size'),
                              ({'alignment': 3}, 'alignment'), ({'edge': 2}, 'clamp mode')]:
            with self.subTest(args=args), self.assertRaisesRegex(lab.Refused, message):
                lab.compile(stage(**args), lab.COMPUTE)

    @unittest.skipUnless((lab.BUILD / 'gpu.so').is_file(), 'requires the software Vulkan test driver')
    def test_round_trip(self):
        # The software driver splits physical waves into groups of four threads.
        src = bytes((i * 149 + 47 + i // 257) & 255 for i in range(8192))
        for size, alignment in ((1, 1), (2, 2), (3, 1), (4, 4), (8, 8), (16, 16)):
            for flat, edge in ((True, 0), (False, 0), (False, 1)):
                nir, header = lab.compile(stage(size, alignment, edge, flat), lab.COMPUTE)
                for w, h, sw, sh, ox, oy in ((13, 7, 11, 6, -3, 1), (6, 3, 8, 2, 3, -1), (0, 7, 2, 3, 0, 0), (4, 5, 0, 3, 0, 0)):
                    with self.subTest(size=size, flat=flat, edge=edge, shape=(w, h, sw, sh, ox, oy)):
                        expected = bytearray([0xaf] * len(src))
                        status = lab.Buffer(bytes(4 * 3))
                        input_data, output = lab.Buffer(src), lab.Buffer(expected)
                        config = lab.Buffer(struct.pack('<8q', w, h, sw, sh, ox, oy, 64, 56))
                        buffers = {i: b.address for i, b in enumerate((status, input_data, output, config))}
                        lab.dispatch(nir, header, lab.record(header, lab.Heap(), buffers), (1, 1, 1), (3, 1, 1))
                        if flat:
                            expected[:127 * size] = src[:127 * size]
                        else:
                            for y in range(h):
                                for x in range(w):
                                    u, v = x + ox, y + oy
                                    if edge and sw and sh:
                                        u, v = min(max(0, u), sw - 1), min(max(0, v), sh - 1)
                                    at, pos = (y * 56 + x * 4) * size, (v * 64 + u * 3) * size
                                    expected[at:at + size] = src[pos:pos + size] if 0 <= u < sw and 0 <= v < sh else bytes(size)
                        self.assertEqual(status.bytes(), struct.pack('<3I', 1, 1, 1))
                        self.assertEqual(input_data.bytes(), src)
                        self.assertEqual(output.bytes(), expected)


if __name__ == '__main__':
    unittest.main()
