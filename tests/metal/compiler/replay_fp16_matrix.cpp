// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Replay the generated NIR of synthetic 8x8 matrix products. Compare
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
#include "replay_address.h"
namespace {
using Cell = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
using Matrix = std::array<uint16_t, 64>;
constexpr uint64_t record = 0x1000, ptr = 0x104000000ull;
struct Tile {
    Matrix a, b, c, d, accumulator, product;
    uint64_t written = 0;
    std::array<uint16_t, 128> local{};
    std::array<bool, 128> initialized{};
    void make(unsigned index, bool small, bool ta, bool cancellation) {
        written = 0;
        initialized.fill(false);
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
            if (cancellation) {
                // binary16: (2048 - 2048) + 1 gives 1, (1 + 2048) - 2048 gives 0.
                constexpr uint16_t terms[8] = {0x6800, 0xe800, 0x3c00};
                a[k] = terms[(ta ? k / 8 : k % 8) ^ (index & 3)];
                b[k] = 0x3c00;
                accumulator[k] = c[k] = 0;
            }
        }
    }
    void verify(bool ta, bool tb, bool small, bool cancellation, bool orderedK) {
        CHECK(written == ~uint64_t(0));
        CHECK(accumulator == d);
        if (cancellation) {
            for (unsigned i = 0; i < 8; ++i)
                for (unsigned j = 0; j < 8; ++j) {
                    __fp16 sum = 0;
                    for (unsigned n = 0; n < 8; ++n) {
                        const unsigned k = orderedK ? n : i ^ n;
                        const __fp16 x = std::bit_cast<__fp16>(a[ta ? k * 8 + i : i * 8 + k]);
                        const __fp16 y = std::bit_cast<__fp16>(b[tb ? j * 8 + k : k * 8 + j]);
                        const __fp16 product = x * y;
                        sum = sum + product;
                    }
                    CHECK(d[i * 8 + j] == std::bit_cast<uint16_t>(sum));
                }
        } else if (small) {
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
    unsigned wave, shared, controls;
    bool orderedK;
    bool ta, tb;
    std::array<Tile, 4> tile;
    std::vector<Cell> regs;
    unsigned iteration = 0, additions = 0;
    uint32_t peers = 0;
    unsigned fences = 0, reads = 0, indexed = 0, descriptors = 0;
    bool throughWindow;
    nir_function_impl *impl;
    MatrixRun(unsigned w, nir_function_impl *f, bool x, bool y, unsigned mask, unsigned flags, bool windows)
        : wave(w), shared(mask), controls(flags), orderedK(mask && flags == 3), ta(x), tb(y), regs(f->ssa_alloc * w), throughWindow(windows), impl(f) {}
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
        CHECK(bool(a->fp_math_ctrl & nir_fp_no_reassoc) == !(controls & 1));
        CHECK(bool(a->fp_math_ctrl & nir_fp_no_contract) == !(controls & 2));
        CHECK(bool(a->fp_math_ctrl & nir_fp_no_transform) == (controls != 3));
        for (unsigned j = 0; j < 2; j++) {
            unsigned cell = row * 8 + col + j;
            if (a->op == nir_op_fmul) {
                CHECK(iteration < 8 && iteration == additions);
                // The XOR exchange traverses k in row XOR iteration order.
                // Direct threadgroup reads instead enumerate k from 0 to 7.
                unsigned inner = orderedK ? iteration : row ^ iteration;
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
        case nir_intrinsic_store_shared: {
            const uint64_t addr = src(1) + nir_intrinsic_base(i);
            CHECK(!fences && !(addr & 1) && addr < 128u * std::popcount(shared));
            CHECK(i->src[0].ssa->num_components == 1 && i->src[0].ssa->bit_size == 16);
            CHECK(!data.initialized.at(addr / 2));
            data.local.at(addr / 2) = src(0);
            data.initialized.at(addr / 2) = true;
            break;
        }
        case nir_intrinsic_barrier: {
            CHECK(shared && nir_intrinsic_execution_scope(i) == SCOPE_SUBGROUP);
            CHECK(nir_intrinsic_memory_scope(i) == SCOPE_SUBGROUP && nir_intrinsic_memory_modes(i) == nir_var_mem_shared);
            CHECK(nir_intrinsic_memory_semantics(i) == NIR_MEMORY_ACQ_REL);
            if (!k) {
                CHECK(++fences == 1);
                for (unsigned n = 0; n < wave / 32; ++n)
                    for (unsigned j = 0; j < 64u * std::popcount(shared); ++j)
                        CHECK(tile[n].initialized[j]);
            }
            break;
        }
        case nir_intrinsic_load_shared: {
            const uint64_t addr = src(0) + nir_intrinsic_base(i);
            CHECK(fences == 1 && !(addr & 1) && addr < 128u * std::popcount(shared));
            CHECK(data.initialized.at(addr / 2) && i->def.bit_size == 16 && i->def.num_components == 1);
            out()[0].u16 = data.local.at(addr / 2);
            reads += !k;
            break;
        }
        case nir_intrinsic_shuffle: {
            CHECK(orderedK && (shared == 1 || shared == 2));
            CHECK(i->def.num_components == 1 && i->def.bit_size == 32);
            CHECK(i->src[0].ssa->num_components == 1 && i->src[0].ssa->bit_size == 32);
            const uint64_t peer = src(1);
            CHECK(peer < wave && peer / 32 == k / 32);
            out() = get(peer, i->src[0].ssa);
            indexed += !k;
            break;
        }
        case nir_intrinsic_shuffle_xor: {
            CHECK(!orderedK);
            uint64_t delta = src(1);
            CHECK(delta < 32);
            unsigned peer = k ^ delta;
            // Both factors exchange packed binary16 pairs. The three pair
            // exchanges and seven row exchanges must all be present once.
            CHECK(i->def.num_components == 1 && i->def.bit_size == 32);
            CHECK(i->src[0].ssa->num_components == 1 && i->src[0].ssa->bit_size == 32);
            CHECK(nir_src_is_const(i->src[1]) && delta);
            if (!k) {
                CHECK(!(peers & (1u << delta)));
                peers |= 1u << delta;
            }
            CHECK(peer / 32 == k / 32);
            out() = get(peer, i->src[0].ssa);
            break;
        }
        case nir_intrinsic_load_deref: {
            const bool window = nir_src_as_deref(i->src[0])->modes == nir_var_mem_ssbo;
            CHECK(window == (throughWindow && i->def.bit_size == 16));
            descriptors += !k && window;
            auto address = replay::readAddress(i->src[0], get(k, i->src[0].ssa), i->def.num_components * i->def.bit_size / 8);
            auto &o = out();
            if (address >= record && address < record + 32) {
                CHECK((address - record) % 8 == 0 && i->def.num_components == 2 && i->def.bit_size == 32);
                auto p = ptr + (address - record) * 32;
                o[0].u32 = uint32_t(p);
                o[1].u32 = uint32_t(p >> 32);
            } else {
                CHECK(i->def.num_components == 1 && i->def.bit_size == 16);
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
    void run(unsigned start, bool small, bool cancellation) {
        for (unsigned n = 0; n < wave / 32; n++)
            tile[n].make(start + n, small, ta, cancellation);
        iteration = additions = peers = fences = reads = indexed = descriptors = 0;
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
                    const auto index = d->deref_type == nir_deref_type_cast ? 0 : scalar(k, d->arr.index);
                    replay::deref(d, get(k, &d->def), get(k, d->parent.ssa), index);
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
        uint32_t required = 0;
        for (unsigned delta : {1, 8, 9, 2, 4, 6, 16, 18, 20, 22})
            required |= 1u << delta;
        CHECK(iteration == 8 && additions == 8);
        CHECK(packed == (orderedK ? 0u : 10u) && peers == (orderedK ? 0u : required));
        CHECK(fences == unsigned(shared != 0));
        CHECK(reads == (orderedK ? 8 * shared : 2u * std::popcount(shared)));
        CHECK(indexed == (orderedK ? (shared == 1 ? 8u : shared == 2 ? 4u : 0u) : 0u));
        CHECK(descriptors == (throughWindow ? 6u : 0u));
        for (unsigned n = 0; n < wave / 32; n++)
            tile[n].verify(ta, tb, small, cancellation, orderedK);
    }
};

} // namespace

int main() {
    constexpr unsigned limit = 1024;
    compiler::CodeGenerator generator;
    unsigned tasks = 0;
    for (unsigned controls = 0; controls < 4; ++controls)
        for (unsigned mode : {0u, unsigned(shader::BuffersApart)})
            for (unsigned shared = 0; shared < 4; ++shared)
                for (unsigned a : {0, 1})
                    for (unsigned b : {0, 1}) {
                        std::string path = "mat" + std::to_string(a) + std::to_string(b) + std::to_string(shared) + std::to_string(controls) + ".bc";
                        llvm::LLVMContext context;
                        auto bytes = llvm::MemoryBuffer::getFile(path);
                        CHECK(bytes);
                        auto module = llvm::parseBitcodeFile((*bytes)->getMemBufferRef(), context);
                        CHECK(module);
                        auto entry = compiler::readEntryPoint(**module);
                        shader::CompileKey key{};
                        key.stage = shader::Stage::Compute;
                        key.refuted = mode;
                        key.samples = key.amplification = 1;
                        auto result = compiler::Translator(entry, **module, key, generator.options()).run();
                        CHECK(result.stage.threadExecutionWidth == 32 && result.stages.size() == 1);
                        CHECK(result.stage.assumes == (mode ? 0u : unsigned(shader::BuffersApart)));
                        CHECK(result.stage.readsApart == (mode ? 0u : 7u));
                        CHECK(result.stage.writesApart == (mode ? 0u : 8u));
                        for (unsigned wave : {32, 64, 128}) {
                            auto *shader = nir_shader_clone(nullptr, result.stages.front());
                            compiler::splitWaves(shader, wave, 32);
                            auto *impl = nir_shader_get_entrypoint(shader);
                            nir_index_ssa_defs(impl);
                            MatrixRun sim(wave, impl, a, b, shared, controls, !mode);
                            const unsigned first = controls == 1 || controls == 2 ? limit : 0;
                            for (unsigned n = first; n < limit + 36; n += wave / 32) {
                                sim.run(n, n >= limit, n >= limit + 32);
                                tasks += wave / 32;
                            }
                            ralloc_free(shader);
                        }
                        ralloc_free(result.stages.front());
                    }
    CHECK(tasks == 2 * 4 * 4 * 3 * (2 * (limit + 36) + 2 * 36));
    std::printf("verified %u matrices, %u outputs, %u exact operand pairs\n", tasks, tasks * 64, tasks * 512);
}
