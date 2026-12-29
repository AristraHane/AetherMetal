// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Offline integer-only execution of NIR emitted by our compiler for our copy fixtures.
// No app images, captured programs or device resources are consumed.
#include "../../../userland/metal/compiler/compiler.h"
#include "../../../userland/metal/compiler/machine_code.h"
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/MemoryBuffer.h>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_constant_expressions.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>

#define CHECK(x)                                                                                                                 \
    do {                                                                                                                         \
        if (!(x)) {                                                                                                              \
            fprintf(stderr, "test failure %d %s\n", __LINE__, #x);                                                               \
            std::abort();                                                                                                        \
        }                                                                                                                        \
    } while (0)
#include "replay_address.h"
using Cell = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
namespace {
static constexpr uint64_t records = 0x1000, status = 0x103040000ull, input = 0x104030000ull, output = 0x105000000ull,
                          config = 0x106000000ull;
static uint64_t val(const Cell &c, unsigned bits) { return bits == 1 ? c[0].b : (c[0].u64 & (UINT64_MAX >> (64 - bits))); }

// Virtual addresses above 4 GiB catch accidental truncation of device pointers.
// The independent tiled reference also records exactly which bytes a copy may access.
struct Memory {
    std::array<uint64_t, 4> args{status, input, output, config};
    std::array<int64_t, 8> shape;
    std::array<unsigned char, 8192> seed{}, tile{}, actual{}, want{};
    std::array<unsigned char, 8192> sharedWritten{}, sharedExpected{}, written{}, expected{};
    std::array<unsigned, 8192> read{}, permitted{}, sharedRead{}, sharedPermitted{};
    unsigned valid = 0;
    Memory(std::array<int64_t, 8> params, unsigned size, bool flat, bool edge, unsigned mask) : shape(params) {
        actual.fill(0xaf);
        want.fill(0xaf);
        tile.fill(0xcc);
        for (unsigned i = 0; i < seed.size(); i++)
            seed[i] = uint8_t(i * 149 + 47 + i / 257);
        auto [w, h, sw, sh, ox, oy, sp, dp] = params;
        if (flat) {
            w = sw = 127;
            h = sh = 1;
            ox = oy = 0;
        }
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                int64_t u = x + ox, v = y + oy;
                if (edge && sw && sh) {
                    u = std::clamp<int64_t>(u, 0, sw - 1);
                    v = std::clamp<int64_t>(v, 0, sh - 1);
                }
                auto dst = size * (flat ? x : y * dp + x * 4);
                auto shared = size * (flat ? x : y * 48 + x * 2);
                for (unsigned j = 0; j < size; j++) {
                    CHECK(++sharedExpected.at(shared + j) == 1);
                    sharedPermitted.at(shared + j)++;
                    CHECK(++expected.at(dst + j) == 1);
                    if (u >= 0 && v >= 0 && u < sw && v < sh) {
                        auto off = size * (flat ? u : v * sp + u * 3) + j;
                        permitted.at(off)++;
                        want.at(dst + j) = seed.at(off);
                    } else
                        want.at(dst + j) = 0;
                }
            }
        // Each active lane may issue four runs together. A missing element
        // uses the first valid element as a placeholder. A whole missing
        // run in the full batch path uses the first valid run. Independently
        // account for every such byte, including repeated reads. No access
        // at all is valid when the source has zero width or height.
        const int64_t run = std::min(4u, 16 / size), live = std::popcount(mask);
        const int64_t runs = (w + run - 1) / run;
        CHECK(live && run);
        for (int64_t rank = 0; rank < live; ++rank) {
            for (int64_t first = rank; first < runs * h; first += 4 * live) {
                bool whole = sw >= run && sh;
                unsigned skipped = 0, tail = 0;
                for (unsigned t = 0; t < 4; ++t) {
                    const int64_t at = first + t * live;
                    const int64_t x = (at % runs) * run, y = at / runs;
                    unsigned inside = 0;
                    for (int64_t n = 0; n < run; ++n) {
                        const bool valid = x + n < w && y < h;
                        const int64_t u = x + n + ox, v = y + oy;
                        const bool source = u >= 0 && u < sw && v >= 0 && v < sh;
                        inside += valid && source;
                        tail += !valid;
                        skipped += !valid || (!edge && !source);
                    }
                    whole &= inside == run || (!inside && !edge);
                }
                for (unsigned j = 0; j < size; ++j) {
                    sharedPermitted.at(j) += tail;
                    if (!sw || !sh)
                        continue;
                    if (whole && !tail) {
                        CHECK(skipped % run == 0);
                        for (int64_t n = 0; n < run; ++n)
                            permitted.at(n * (flat ? 1 : 3) * size + j) += skipped / run;
                    } else {
                        permitted.at(j) += skipped;
                    }
                }
            }
        }
    }
    void load(bool shared, uint64_t address, Cell &out, unsigned bits, unsigned count) {
        if (!shared && address >= records && address < records + 32) {
            CHECK(bits == 32 && count == 2 && (address - records) % 8 == 0);
            auto ptr = args[(address - records) / 8];
            out[0].u32 = ptr;
            out[1].u32 = ptr >> 32;
            return;
        }
        if (!shared && address >= config && address < config + 64) {
            CHECK(bits == 64 && count == 2 && (address - config) % 16 == 0);
            out[0].i64 = shape[(address - config) / 8];
            out[1].i64 = shape[(address - config) / 8 + 1];
            return;
        }
        if (!shared) {
            CHECK(address >= input);
            address -= input;
        }
        CHECK(count == 1 && bits >= 8 && bits <= 32 && address <= seed.size() - bits / 8);
        for (unsigned i = 0; i < bits / 8; i++) {
            if (shared) {
                CHECK(sharedWritten[address + i] == 1);
                CHECK(++sharedRead[address + i] <= sharedPermitted[address + i]);
            } else
                CHECK(++read[address + i] <= permitted[address + i]);
        }
        std::memcpy(&out[0], shared ? &tile[address] : &seed[address], bits / 8);
    }
    void store(bool shared, uint64_t address, uint64_t number, unsigned bits, unsigned lane) {
        if (!shared && address >= status && address < status + 128) {
            CHECK(address - status == 4 * (lane % 32) && number == 1 && bits == 32);
            CHECK(!(valid & (1u << (lane % 32))));
            valid |= (1u << (lane % 32));
            return;
        }
        if (!shared) {
            CHECK(address >= output);
            address -= output;
        }
        CHECK(bits >= 8 && bits <= 32 && address <= actual.size() - bits / 8);
        for (unsigned i = 0; i < bits / 8; i++) {
            if (shared)
                CHECK(++sharedWritten[address + i] == 1);
            else
                CHECK(++written[address + i] == 1);
        }
        std::memcpy(shared ? &tile[address] : &actual[address], &number, bits / 8);
    }
    void check(unsigned mask) {
        CHECK(read == permitted);
        CHECK(written == expected && want == actual);
        CHECK(sharedPermitted == sharedRead && sharedExpected == sharedWritten);
        CHECK(valid == mask);
    }
};
// Run one lane up to the next subgroup barrier. All active lanes must arrive
// before any lane is allowed to proceed with the next phase of the copy.
struct Run {
    static nir_instr *first(nir_block *block) {
        return exec_list_is_empty(&block->instr_list) ? nullptr : nir_block_first_instr(block);
    }
    nir_function_impl *impl;
    Memory &memory;
    unsigned mask, lane, barriers = 0;
    nir_block *current = nir_start_block(impl), *previous = nullptr;
    nir_instr *next = first(current);
    std::vector<Cell> regs;
    Run(nir_function_impl *f, Memory &m, unsigned active, unsigned index)
        : impl(f), memory(m), mask(active), lane(index), regs(f->ssa_alloc) {}
    const Cell &data(nir_src src) { return regs.at(src.ssa->index); }
    uint64_t get(nir_src src) { return val(data(src), src.ssa->bit_size); }
    void alu(nir_alu_instr *a) {
        const auto &info = nir_op_infos[a->op];
        unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : a->def.bit_size;
        Cell args[NIR_ALU_MAX_INPUTS]{};
        nir_const_value *sources[NIR_ALU_MAX_INPUTS];
        for (unsigned i = 0; i < info.num_inputs; i++) {
            if (!bits && !nir_alu_type_get_type_size(info.input_types[i]))
                bits = a->src[i].src.ssa->bit_size;
            for (unsigned j = 0; j < nir_ssa_alu_instr_src_components(a, i); j++)
                args[i][j] = data(a->src[i].src)[a->src[i].swizzle[j]];
            sources[i] = args[i].data();
        }
        auto &out = regs.at(a->def.index);
        out = {};
        uint16_t poison = 0;
        nir_eval_const_opcode(a->op, out.data(), &poison, a->def.num_components, bits ? bits : 32, sources, 0);
        CHECK(!poison);
    }
    bool intrinsic(nir_intrinsic_instr *i) {
        auto src = [&](unsigned n) { return get(i->src[n]); };
        auto out = [&]() -> Cell & {
            auto &v = regs.at(i->def.index);
            v = {};
            return v;
        };
        switch (i->intrinsic) {
        case nir_intrinsic_barrier:
            CHECK(nir_intrinsic_execution_scope(i) == SCOPE_SUBGROUP);
            CHECK(nir_intrinsic_memory_scope(i) == SCOPE_SUBGROUP);
            CHECK((nir_intrinsic_memory_modes(i) & (nir_var_mem_shared | nir_var_mem_global | nir_var_mem_ssbo)) ==
                  (nir_var_mem_shared | nir_var_mem_global | nir_var_mem_ssbo));
            CHECK(nir_intrinsic_memory_semantics(i) == NIR_MEMORY_ACQ_REL);
            ++barriers;
            return true;
        case nir_intrinsic_load_global_invocation_id:
            out()[0].u32 = lane % 32;
            break;
        case nir_intrinsic_load_subgroup_invocation:
            out()[0].u32 = lane;
            break;
        case nir_intrinsic_load_push_constant:
            out()[0].u32 = records;
            break;
        case nir_intrinsic_ballot: {
            CHECK(src(0) == 1);
            auto &o = out();
            for (unsigned j = 0; j < 4; j++)
                o[j].u32 = j == lane / 32 ? mask : 0x81818181u;
            break;
        }
        case nir_intrinsic_load_deref: {
            const auto address = replay::readAddress(i->src[0], data(i->src[0]), i->def.num_components * i->def.bit_size / 8);
            memory.load(false, address, out(), i->def.bit_size, i->def.num_components);
            break;
        }
        case nir_intrinsic_load_shared:
            memory.load(true, src(0) + nir_intrinsic_base(i), out(), i->def.bit_size, i->def.num_components);
            break;
        case nir_intrinsic_store_shared:
            memory.store(true, src(1) + nir_intrinsic_base(i), src(0), i->src[0].ssa->bit_size, lane);
            break;
        case nir_intrinsic_store_deref:
            memory.store(false, src(0), src(1), i->src[1].ssa->bit_size, lane);
            break;
        default:
            std::cerr << "unsupported " << nir_intrinsic_infos[i->intrinsic].name << "\n";
            std::abort();
        }
        return false;
    }
    bool resume() {
        for (unsigned steps = 0; current && steps < 100000; steps++) {
            while (next) {
                auto *op = next;
                next = nir_instr_next(op);
                switch (op->type) {
                case nir_instr_type_load_const: {
                    auto *c = nir_instr_as_load_const(op);
                    auto &r = regs.at(c->def.index);
                    for (unsigned i = 0; i < c->def.num_components; i++)
                        r[i] = c->value[i];
                    break;
                }
                case nir_instr_type_alu:
                    alu(nir_instr_as_alu(op));
                    break;
                case nir_instr_type_phi: {
                    auto *phi = nir_instr_as_phi(op);
                    regs.at(phi->def.index) = data(nir_phi_get_src_from_block(phi, previous)->src);
                    break;
                }
                case nir_instr_type_deref: {
                    auto *d = nir_instr_as_deref(op);
                    const auto index = d->deref_type == nir_deref_type_cast ? 0 : get(d->arr.index);
                    replay::deref(d, regs.at(d->def.index), data(d->parent), index);
                    break;
                }
                case nir_instr_type_intrinsic:
                    if (intrinsic(nir_instr_as_intrinsic(op)))
                        return true;
                    break;
                case nir_instr_type_jump:
                    break;
                default:
                    CHECK(false);
                }
            }
            previous = current;
            if (auto *branch = nir_block_get_following_if(current))
                current = current->successors[get(branch->condition) ? 0 : 1];
            else
                current = current->successors[0];
            if (current)
                next = first(current);
        }
        CHECK(!current && barriers == 6);
        return false;
    }
};

} // namespace

int main() {
    compiler::CodeGenerator generator;
    unsigned tasks = 0;
    std::string path;
    unsigned size, flat, edge;
    unsigned masks[] = {0xffffffffu, 1, 0x55555555u, 0x80000000u, 0x4f013301u, 0x1fffu};
    std::array<int64_t, 8> shapes[] = {{13, 7, 11, 6, -3, 1, 64, 56},
                                       {6, 3, 8, 2, 3, -1, 32, 24},
                                       {0, 7, 2, 3, 0, 0, 11, 27},
                                       {4, 5, 0, 3, 0, 0, 53, 57},
                                       {7, 2, 5, 4, int64_t(1) << 40, 2, 17, 33},
                                       {5, 7, 4, 6, -1, -(int64_t(1) << 40), 24, 28},
                                       {1, 1, 1, 1, 0, 0, 1, 1},
                                       {5, 0, 8, 4, 1, 1, 48, 37},
                                       {7, 3, 9, 0, 1, 1, 48, 37},
                                       {8, 4, 1, 3, -2, 0, 8, 32},
                                       {16, 6, 16, 6, 24, 0, 64, 64},
                                       {16, 6, 16, 6, 0, 0, 64, 64}};
    while (std::cin >> path >> size >> flat >> edge) {
        CHECK(size >= 1 && size <= 16 && edge <= 1 && flat <= 1);
        for (unsigned refuted : {0u, unsigned(shader::EveryAssumption)}) {
            llvm::LLVMContext context;
            auto bytes = llvm::MemoryBuffer::getFile(path);
            CHECK(bytes);
            auto module = llvm::parseBitcodeFile((*bytes)->getMemBufferRef(), context);
            CHECK(module);
            auto entry = compiler::readEntryPoint(**module);
            shader::CompileKey key{};
            key.stage = shader::Stage::Compute;
            key.refuted = refuted;
            key.samples = key.amplification = 1;
            auto result = compiler::Translator(entry, **module, key, generator.options()).run();
            CHECK(result.stage.threadExecutionWidth == 32 && result.stages.size() == 1);
            CHECK(!(result.stage.assumes & refuted));
            for (unsigned wave : {32, 64, 128}) {
                auto *shader = nir_shader_clone(nullptr, result.stages.front());
                compiler::splitWaves(shader, wave, 32);
                auto *impl = nir_shader_get_entrypoint(shader);
                nir_index_ssa_defs(impl);
                for (unsigned i = 0; i < std::size(masks); i++)
                    for (unsigned j = 0; j < (flat ? 1 : std::size(shapes)); j++) {
                        unsigned mask = masks[i];
                        Memory mem(shapes[j], size, flat, edge, mask);
                        std::vector<Run> lanes;
                        for (unsigned k = 0; k < 32; k++)
                            if (mask & (1u << k))
                                lanes.emplace_back(impl, mem, mask, (i % (wave / 32)) * 32 + k);
                        for (unsigned count = 0; count < 7; count++)
                            for (auto &lane : lanes)
                                CHECK(lane.resume() == (count < 6));
                        mem.check(mask);
                        tasks++;
                    }
                ralloc_free(shader);
            }
            ralloc_free(result.stages.front());
        }
    }
    CHECK(tasks && std::cin.eof());
    std::cout << "PASS " << tasks << " staged NIR executions, dynamic shapes and offsets, 6 barriers per lane, 3 wave sizes\n";
}
