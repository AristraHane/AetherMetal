# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Run small nested helper calls in the normal Metal compiler software GPU lab."""
import struct
import unittest

import air


PURE = '''
define i32 @select_int(i32 %x, i32 %mode) nounwind willreturn memory(none) {
entry:
    %m = and i32 %mode, 3
    %c = icmp eq i32 %m, 1
    br i1 %c, label %left, label %right
left:
    %a = add i32 %x, 7
    br label %join
right:
    %b = sub i32 %x, 3
    br label %join
join:
    %v = phi i32 [ %a, %left ], [ %b, %right ]
    ret i32 %v
}
define i32 @twice(i32 %x, i32 %mode) nounwind willreturn memory(none) {
    %first = call i32 @select_int(i32 %x, i32 %mode)
    %second = call i32 @select_int(i32 %first, i32 2)
    %out = xor i32 %second, %x
    ret i32 %out
}
'''

FLOAT = '''
define <2 x float> @lanes(float %a, float %b, i32 %mode) nounwind willreturn memory(none) {
entry:
    %c = icmp slt i32 %mode, 0
    br i1 %c, label %left, label %right
left:
    %sum = fadd float %a, %b
    br label %join
right:
    %diff = fsub float %a, %b
    br label %join
join:
    %v = phi float [ %sum, %left ], [ %diff, %right ]
    %p = insertelement <2 x float> undef, float %v, i32 0
    %q = insertelement <2 x float> %p, float %a, i32 1
    ret <2 x float> %q
}
'''

LOOP = '''
define i32 @count(i32 %x, i32 %count) nounwind willreturn memory(none) {
entry:
    br label %next
next:
    %n = phi i32 [ 0, %entry ], [ %i, %next ]
    %v = phi i32 [ %x, %entry ], [ %sum, %next ]
    %sum = add i32 %n, %v
    %i = add i32 %n, 1
    %more = icmp ult i32 %i, %count
    br i1 %more, label %next, label %done
done:
    ret i32 %sum
}
'''

MEMORY = '''
define i32 @maybe_store(ptr addrspace(1) %p, i32 %x, i32 %mode) {
entry:
    %c = icmp ne i32 %mode, 0
    br i1 %c, label %write, label %done
write:
    store i32 %x, ptr addrspace(1) %p
    br label %done
done:
    ret i32 %x
}
'''

CHECKED = '''
define i32 @checked(i32 %x, i32 %mode) nounwind willreturn memory(none) {
entry:
    %a = add nsw i32 %mode, 1
    %c = icmp eq i32 %a, 8
    br i1 %c, label %left, label %right
left:
    ret i32 %x
right:
    ret i32 0
}
'''


def word(value):
    return value & 0xffffffff


def selected(x, mode):
    return word(x + (7 if mode & 3 == 1 else -3))


def fbits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def program(declarations, body):
    return declarations + '''
define void @test(ptr addrspace(1) %p) {
    %q = getelementptr i32, ptr addrspace(1) %p, i32 1
    %r = getelementptr i32, ptr addrspace(1) %p, i32 2
    %x = load i32, ptr addrspace(1) %p
    %y = load i32, ptr addrspace(1) %q
''' + body + '''
    store i32 %a, ptr addrspace(1) %p
    store i32 %b, ptr addrspace(1) %q
    ret void
}
!air.kernel = !{!0}
!0 = !{ptr @test, !{}, !{!{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}}}
'''


def cases():
    yield 'nested', program(PURE, '''
    %f = call i32 @twice(i32 %x, i32 5)
    %d = call i32 @select_int(i32 %f, i32 %y)
    %a = call i32 @select_int(i32 %d, i32 0)
    %b = call i32 @twice(i32 %y, i32 4)'''), [
        ((x, y, 7), (selected(selected(word(x + 4) ^ x, y), 0), word(y - 6) ^ y, 7))
        for x in (0, 7, 0x7fffffff, 0xffffffff) for y in (0, 1, 5, 0x80000000)]
    yield 'floating', program(FLOAT, '''
    %u = bitcast i32 %x to float
    %v = bitcast i32 %y to float
    %pair = call <2 x float> @lanes(float %u, float %v, i32 -1)
    %first = extractelement <2 x float> %pair, i32 0
    %last = extractelement <2 x float> %pair, i32 1
    %a = bitcast float %first to i32
    %b = bitcast float %last to i32'''), [
        ((fbits(x), fbits(y), 11), (fbits(x+y), fbits(x), 11))
        for x, y in ((-0., -0.), (1., -1.), (3.5, .5), (-2.5, -1.5))]
    yield 'loop', program(PURE+LOOP, '''
    %a = call i32 @count(i32 %x, i32 5)
    %b = call i32 @select_int(i32 %y, i32 1)'''), [
        ((x, 5, 9), (word(x+10), 12, 9)) for x in (1, 0xffffffff)]
    yield 'memory', program(MEMORY+PURE, '''
    %a = call i32 @maybe_store(ptr addrspace(1) %r, i32 %x, i32 1)
    %v = call i32 @maybe_store(ptr addrspace(1) %r, i32 %y, i32 0)
    %b = call i32 @select_int(i32 %v, i32 1)'''), [
        ((x, 13, 9), (x, 20, x)) for x in (0, 17, 0x80000000)]
    yield 'poison_flags', program(CHECKED, '''
    %a = call i32 @checked(i32 %x, i32 7)
    %b = call i32 @checked(i32 %y, i32 3)'''), [
        ((x, 42, 0), (x, 0, 0)) for x in (0, 3, 0xffffffff)]


class FixedCalls(unittest.TestCase):
    def test_helpers(self):
        import lab
        for name, source, examples in cases():
            code = air.assemble(source)
            for shape in ((0, 0, 0), (1, 1, 1)):
                nir, header = lab.compile(code, lab.COMPUTE, threads=shape)
                for values, expected in examples:
                    with self.subTest(case=name, shape=shape, values=values):
                        memory = lab.Buffer(struct.pack('<3I', *values))
                        args = lab.record(header, lab.Heap(), {0: memory.address})
                        lab.dispatch(nir, header, args, (1, 1, 1), (1, 1, 1))
                        self.assertEqual(expected, struct.unpack('<3I', memory.bytes()))


if __name__ == '__main__':
    unittest.main()
