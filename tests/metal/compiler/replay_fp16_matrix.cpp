// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Replay the unoptimised NIR of four synthetic 8x8 matrix products. Compare
// operands before arithmetic so even NaN payloads and the two zeros are covered.
#include "../../../userland/metal/compiler/compiler.h"
#include "../../../userland/metal/compiler/machine_code.h"
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/MemoryBuffer.h>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_constant_expressions.h"
#include <array>
#include <bit>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#define CHECK(x)                                                                                                                 \
    do {                                                                                                                         \
        if (!(x)) {                                                                                                              \
            std::fprintf(stderr, "test failure %d %s\n", __LINE__, #x);                                                          \
            std::abort();                                                                                                        \
        }                                                                                                                        \
    } while (0)
namespace {
using Cell = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
using Matrix = std::array<uint16_t, 64>;
constexpr uint64_t record = 0x1000, ptr = 0x104000000ull;
struct Tile {
    Matrix a, b, c, d, accumulator, product;
    uint64_t written = 0;
    void make(unsigned index, bool small) {
        written = 0;
        for (unsigned k = 0; k < 64; k++) {
            auto value = [&](unsigned n) {
                if (!small)
                    return uint16_t(n);
                __fp16 h = int(n % 7) - 3;
                return std::bit_cast<uint16_t>(h);
            };
            unsigned n = 64 * index + k;
            // Each odd multiplier permutes all 65536 encodings over 1024 tiles.
            a[k] = value(n * 149 + 23);
            b[k] = value(n * 313 + 101);
            accumulator[k] = c[k] = value(n * 377 + 31);
        }
    }
    void verify(bool ta, bool tb, bool small) {
        CHECK(written == ~uint64_t(0));
        CHECK(accumulator == d);
        if (small) {
            for (unsigned i = 0; i < 8; i++)
                for (unsigned j = 0; j < 8; j++) {
                    int sum = std::bit_cast<__fp16>(c[i * 8 + j]);
                    for (unsigned k = 0; k < 8; k++)
                        sum += int(std::bit_cast<__fp16>(a[ta ? k * 8 + i : i * 8 + k])) *
                               int(std::bit_cast<__fp16>(b[tb ? j * 8 + k : k * 8 + j]));
                    CHECK(std::bit_cast<__fp16>(d[i * 8 + j]) == sum);
                }
        }
    }
};
struct MatrixRun {
    unsigned wave;
    bool ta, tb;
    std::array<Tile, 4> tile;
    std::vector<Cell> regs;
    unsigned iteration = 0, additions = 0;
    nir_function_impl *impl;
    MatrixRun(unsigned w, nir_function_impl *f, bool x, bool y) : wave(w), ta(x), tb(y), regs(f->ssa_alloc * w), impl(f) {}
    Cell &get(unsigned k, nir_def *def) { return regs.at(size_t(wave) * def->index + k); }
    uint64_t scalar(unsigned k, nir_src src) {
        auto &v = get(k, src.ssa)[0];
        if (src.ssa->bit_size == 1)
            return v.b;
        return v.u64 & (UINT64_MAX >> (64 - src.ssa->bit_size));
    }
    void alu(unsigned k, nir_alu_instr *a) {
        const auto &info = nir_op_infos[a->op];
        unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : a->def.bit_size;
        Cell args[NIR_ALU_MAX_INPUTS]{};
        nir_const_value *sources[NIR_ALU_MAX_INPUTS];
        for (unsigned i = 0; i < info.num_inputs; i++) {
            if (!bits && !nir_alu_type_get_type_size(info.input_types[i]))
                bits = a->src[i].src.ssa->bit_size;
            for (unsigned j = 0; j < nir_ssa_alu_instr_src_components(a, i); j++)
                args[i][j] = get(k, a->src[i].src.ssa)[a->src[i].swizzle[j]];
            sources[i] = args[i].data();
        }
        auto &out = get(k, &a->def);
        uint16_t poison = 0;
        nir_eval_const_opcode(a->op, out.data(), &poison, a->def.num_components, bits ? bits : 32, sources, 0);
        CHECK(!poison);
        if (a->op != nir_op_fmul && a->op != nir_op_fadd)
            return;
        auto &data = tile[k / 32];
        unsigned row = ((k >> 2) & 4) | ((k >> 1) & 3), col = ((k >> 1) & 4) | ((k << 1) & 2);
        CHECK(a->def.num_components == 2 && a->def.bit_size == 16);
        for (unsigned j = 0; j < 2; j++) {
            unsigned cell = row * 8 + col + j;
            if (a->op == nir_op_fmul) {
                CHECK(iteration < 8 && iteration == additions);
                // Reference directly indexes the logical matrices. Each row visits
                // the reduction axis in row XOR iteration order.
                unsigned inner = row ^ iteration;
                uint16_t x = data.a[ta ? inner * 8 + row : row * 8 + inner];
                uint16_t y = data.b[tb ? (col + j) * 8 + inner : inner * 8 + col + j];
                CHECK(args[0][j].u16 == x && args[1][j].u16 == y);
                data.product[cell] = out[j].u16;
            } else {
                CHECK(additions < 8 && iteration == additions + 1);
                CHECK(args[0][j].u16 == data.product[cell]);
                CHECK(args[1][j].u16 == data.accumulator[cell]);
                data.accumulator[cell] = out[j].u16;
            }
        }
    }
    void intrinsic(unsigned k, nir_intrinsic_instr *i) {
        auto src = [&](unsigned n) { return scalar(k, i->src[n]); };
        auto &data = tile[k / 32];
        auto out = [&]() -> Cell & { return get(k, &i->def); };
        switch (i->intrinsic) {
        case nir_intrinsic_load_subgroup_invocation:
            out()[0].u32 = k;
            break;
        case nir_intrinsic_load_push_constant:
            out()[0].u32 = record;
            out()[1].u32 = 0;
            break;
        case nir_intrinsic_shuffle_xor: {
            uint64_t delta = src(1);
            CHECK(delta < 32);
            unsigned peer = k ^ delta;
            if (delta == 1 || delta == 8 || delta == 9) {
                CHECK(i->def.num_components == 1 && i->def.bit_size == 32);
            } else {
                CHECK(i->def.num_components == 2 && i->def.bit_size == 16);
            }
            CHECK(peer / 32 == k / 32);
            out() = get(peer, i->src[0].ssa);
            break;
        }
        case nir_intrinsic_load_deref: {
            auto address = src(0);
            auto &o = out();
            if (address >= record && address < record + 32) {
                CHECK((address - record) % 8 == 0);
                auto p = ptr + (address - record) * 32;
                o[0].u32 = uint32_t(p);
                o[1].u32 = uint32_t(p >> 32);
            } else {
                CHECK(address >= ptr && address < ptr + 768 && (address & 1) == 0 && (address & 255) < 128);
                auto pos = (address & 255) / 2, n = (address - ptr) >> 8;
                o[0].u16 = (n == 0 ? data.a : n == 1 ? data.b : data.c).at(pos);
            }
            break;
        }
        case nir_intrinsic_store_deref: {
            auto offset = src(0) - ptr - 768;
            CHECK(offset < 128 && !(offset & 1) && i->src[1].ssa->bit_size == 16);
            unsigned idx = offset / 2;
            CHECK(!(data.written & (uint64_t(1) << idx)));
            data.written |= uint64_t(1) << idx;
            data.d[idx] = src(1);
            break;
        }
        default:
            std::fprintf(stderr, "unknown intrinsic %s\n", nir_intrinsic_infos[i->intrinsic].name);
            std::abort();
        }
    }
    void run(unsigned start, bool small) {
        for (unsigned n = 0; n < wave / 32; n++)
            tile[n].make(start + n, small);
        iteration = additions = 0;
        unsigned packed = 0;
        auto *first = nir_start_block(impl);
        nir_foreach_instr(op, first) {
            for (unsigned k = 0; k < wave; k++)
                switch (op->type) {
                case nir_instr_type_load_const: {
                    auto *c = nir_instr_as_load_const(op);
                    auto &r = get(k, &c->def);
                    for (unsigned j = 0; j < c->def.num_components; j++)
                        r[j] = c->value[j];
                    break;
                }
                case nir_instr_type_alu:
                    alu(k, nir_instr_as_alu(op));
                    break;
                case nir_instr_type_deref: {
                    auto *d = nir_instr_as_deref(op);
                    auto addr = scalar(k, d->parent);
                    if (d->deref_type != nir_deref_type_cast) {
                        CHECK(d->deref_type == nir_deref_type_array || d->deref_type == nir_deref_type_ptr_as_array);
                        addr += scalar(k, d->arr.index) * nir_deref_instr_array_stride(d);
                    }
                    get(k, &d->def)[0].u64 = addr;
                    break;
                }
                case nir_instr_type_intrinsic:
                    intrinsic(k, nir_instr_as_intrinsic(op));
                    break;
                default:
                    CHECK(false);
                }
            if (op->type == nir_instr_type_alu) {
                auto operation = nir_instr_as_alu(op)->op;
                if (operation == nir_op_fmul)
                    iteration++;
                if (operation == nir_op_fadd)
                    additions++;
            } else if (op->type == nir_instr_type_intrinsic) {
                auto *intrinsic = nir_instr_as_intrinsic(op);
                if (intrinsic->intrinsic == nir_intrinsic_shuffle_xor && intrinsic->def.bit_size == 32)
                    ++packed;
            }
        }
        CHECK(iteration == 8 && additions == 8 && packed == 3);
        for (unsigned n = 0; n < wave / 32; n++)
            tile[n].verify(ta, tb, small);
    }
};

} // namespace

int main() {
    constexpr unsigned limit = 1024;
    compiler::CodeGenerator generator;
    unsigned tasks = 0;
    for (unsigned a : {0, 1})
        for (unsigned b : {0, 1}) {
            std::string path = "mat" + std::to_string(a) + std::to_string(b) + ".bc";
            llvm::LLVMContext context;
            auto bytes = llvm::MemoryBuffer::getFile(path);
            CHECK(bytes);
            auto module = llvm::parseBitcodeFile((*bytes)->getMemBufferRef(), context);
            CHECK(module);
            auto entry = compiler::readEntryPoint(**module);
            shader::CompileKey key{};
            key.stage = shader::Stage::Compute;
            key.samples = key.amplification = 1;
            auto result = compiler::Translator(entry, **module, key, generator.options()).run();
            CHECK(result.stage.threadExecutionWidth == 32 && result.stages.size() == 1);
            for (unsigned wave : {32, 64, 128}) {
                auto *shader = nir_shader_clone(nullptr, result.stages.front());
                compiler::splitWaves(shader, wave, 32);
                auto *impl = nir_shader_get_entrypoint(shader);
                nir_index_ssa_defs(impl);
                MatrixRun sim(wave, impl, a, b);
                for (unsigned n = 0; n < limit + 32; n += wave / 32) {
                    sim.run(n, n >= limit);
                    tasks += wave / 32;
                }
                ralloc_free(shader);
            }
            ralloc_free(result.stages.front());
        }
    CHECK(tasks == 4 * 3 * (limit + 32));
    std::printf("verified %u matrices, %u outputs, %u exact operand pairs\n", tasks, tasks * 64, tasks * 512);
}
