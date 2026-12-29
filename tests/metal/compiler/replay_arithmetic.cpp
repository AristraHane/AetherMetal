// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Validate integer reconstruction and make sure similar-looking floating
// expressions keep their original constants, grouping and rounding.
#include "../../../userland/metal/compiler/arithmetic.h"
#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstdint>

namespace {

const nir_shader_compiler_options options{};
constexpr unsigned strict = nir_fp_no_reassoc | nir_fp_no_contract | nir_fp_no_transform |
                            nir_fp_preserve_nan | nir_fp_preserve_inf | nir_fp_preserve_signed_zero;

struct Shader {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "arithmetic");
    nir_def *input, *x, *y;
    Shader() {
        b.shader->info.shared_size = 4;
        b.constant_fold_alu = false;
        input = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .range = 8);
        x = nir_channel(&b, input, 0);
        y = nir_channel(&b, input, 1);
    }
    ~Shader() { ralloc_free(b.shader); }

    void run(nir_def *value, bool optimize) {
        nir_store_shared(&b, value, nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
        nir_validate_shader(b.shader, "before integer reconstruction");
        if (optimize)
            compiler::mendNumbers(b.shader);
        nir_validate_shader(b.shader, "after integer reconstruction");
    }

    unsigned count(nir_op op) const {
        unsigned found = 0;
        nir_foreach_block(block, b.impl)
            nir_foreach_instr(i, block)
                if (i->type == nir_instr_type_alu && nir_instr_as_alu(i)->op == op)
                    ++found;
        return found;
    }

    // Only bind inputs after the pass. The compiler must reason about arbitrary bits.
    uint32_t evaluate(uint32_t a, uint32_t c) {
        b.cursor = nir_before_impl(b.impl);
        nir_def_rewrite_uses(input, nir_imm_ivec2(&b, a, c));
        for (unsigned i = 0; nir_opt_constant_folding(b.shader); ++i)
            assert(i < 32);
        nir_validate_shader(b.shader, "after evaluation");
        uint32_t result = 0;
        unsigned stores = 0;
        nir_foreach_block(block, b.impl)
            nir_foreach_instr(i, block) {
                if (i->type != nir_instr_type_intrinsic)
                    continue;
                auto *use = nir_instr_as_intrinsic(i);
                if (use->intrinsic != nir_intrinsic_store_shared)
                    continue;
                assert(nir_src_is_const(use->src[0]) && use->src[0].ssa->bit_size == 32);
                result = nir_src_as_uint(use->src[0]);
                ++stores;
            }
        assert(stores == 1);
        return result;
    }
};

uint32_t exponential(uint32_t bits, unsigned flags, bool standard, bool optimize) {
    Shader s;
    nir_builder *b = &s.b;
    b->fp_math_ctrl = flags;
    const float high = standard ? std::bit_cast<float>(0x3fb8aa3bu) : .5f;
    const float low = standard ? std::bit_cast<float>(0x32a57060u) : 2.f;
    const float scale = standard ? std::bit_cast<float>(0x3f317218u) : .75f;
    auto *y = nir_fmul_imm(b, s.x, high);
    auto *e = nir_fexp2(b, y);
    auto *delta = nir_fadd(b, y, nir_fneg(b, y));
    auto *error = nir_fmul_imm(b, nir_fadd(b, nir_fmul_imm(b, s.x, low), delta), scale);
    auto *r = nir_fadd(b, e, nir_fmul(b, e, error));
    auto *nan = nir_ult(b, nir_imm_int(b, 0x7f800000), nir_iand_imm(b, r, 0x7fffffff));
    s.run(nir_bcsel(b, nan, e, r), optimize);
    return s.evaluate(bits, 0);
}

void word(unsigned mode, uint32_t a, uint32_t c) {
    Shader s;
    nir_builder *b = &s.b;
    auto *x = s.x;
    nir_def *value = nullptr;
    uint32_t want = a;
    switch (mode) {
    case 0:
    case 1: {
        const unsigned stride = mode ? 16 : 8;
        auto *pieces = mode ? nir_unpack_32_2x16(b, x) : nir_unpack_32_4x8(b, x);
        for (unsigned i = 0; i < 32 / stride; ++i) {
            auto *part = nir_ishl_imm(b, nir_u2u32(b, nir_channel(b, pieces, i)), stride * i);
            value = value ? nir_ior(b, value, part) : part;
        }
        break;
    }
    case 2:
        value = nir_ior(b, nir_extract_u16(b, x, nir_imm_int(b, 0)),
                       nir_ishl_imm(b, nir_extract_u8(b, x, nir_imm_int(b, 3)), 24));
        want = a & 0xff00ffff;
        break;
    case 3:
        value = nir_ior(b, nir_iand(b, nir_imm_int(b, 0x55aa55aa), x), nir_iand_imm(b, x, 0xaa55aa55));
        break;
    case 4: {
        auto *by = nir_imm_int(b, 33);
        value = nir_ior(b, nir_ushr(b, nir_ishl(b, x, by), by), nir_iand_imm(b, x, 0x80000000));
        break;
    }
    case 5:
    case 6: {
        const unsigned width = mode == 5 ? 8 : 16;
        auto *v = nir_iadd_imm(b, nir_u2uN(b, x, width), 1);
        value = nir_u2u32(b, nir_ior(b, nir_iand_imm(b, v, 0x5555), nir_iand_imm(b, v, 0xaaaa)));
        want = (a + 1) & ((1u << width) - 1);
        break;
    }
    case 7: // Two different channels of the same SSA value.
        value = nir_ior(b, nir_iand_imm(b, x, 0xffff), nir_iand_imm(b, s.y, 0xffff0000));
        want = (a & 0xffff) | (c & 0xffff0000);
        break;
    case 8: // Equal sources, different shift distances.
        value = nir_ior(b, nir_iand_imm(b, x, 0xff), nir_ishl_imm(b, x, 8));
        want = (a & 0xff) | (a << 8);
        break;
    default: assert(false);
    }
    assert(s.count(nir_op_ior));
    s.run(value, true);
    assert(s.count(nir_op_ior) == unsigned(mode >= 7));
    assert(s.evaluate(a, c) == want);
}

void invalid(unsigned size, uint32_t index) {
    Shader s;
    auto *n = nir_imm_int(&s.b, index);
    auto *bad = size == 8 ? nir_extract_u8(&s.b, s.x, n) : nir_extract_u16(&s.b, s.x, n);
    s.run(nir_ior(&s.b, bad, s.x), true);
    // Out-of-range extraction is poison. Do not evaluate it or invent a mask.
    assert(s.count(nir_op_ior) == 1);
}

}  // namespace

int main() {
    unsigned numerical = 0;
    for (unsigned flags : {0u, strict}) {
        for (bool standard : {false, true}) {
            // Include true split log2(e) coefficients with inputs on a rounding
            // boundary, and a lookalike expression whose result can be negative.
            for (uint32_t x : {0xc0000000u, 0x4048367eu, 0x42134be3u, 0x424f2550u, 0u, 0x80000000u, 0x3f800000u,
                               0x00800000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc12345u}) {
                const auto reference = exponential(x, flags, standard, false);
                assert(exponential(x, flags, standard, true) == reference);
                if (!standard && x == 0xc0000000u)
                    assert(reference == 0xbf800000u);
                ++numerical;
            }
        }
    }
    for (unsigned mode = 0; mode < 9; ++mode)
        for (unsigned n = 0; n < 256; ++n) {
            const uint32_t x = n < 32 ? 1u << n : n < 64 ? ~(1u << (n - 32)) : n * 0x9e3779b9u;
            word(mode, x, ~x);
        }
    for (unsigned size : {8u, 16u})
        for (uint32_t index : {32u / size, 1u << 27, 1u << 28, UINT32_MAX})
            invalid(size, index);
    std::printf("verified %u floating expressions, %u integer words and 8 invalid indices\n", numerical, 9 * 256);
}
