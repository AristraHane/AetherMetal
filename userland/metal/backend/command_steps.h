// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// The shader of adreno::patchCommands, for builtin_shaders.cc. Its push constant is the address of shader::CommandPatches, one for each
// thread. Whatever it writes was zero, or packets that do nothing, before: a command that has another pipeline leaves it so.
#pragma once
#include "../shader_abi.h"
#include "fd6_hw.h"
#include "freedreno_pm4.h"
#include "nir/nir_builder.h"

namespace command_steps {

constexpr unsigned threads = 64;                       // of a threadgroup

// The words of a dispatch: a barrier or none, then the registers and the packet that depend on the command.
enum DispatchWord { Wait, Invalidate, SharedSize = 3, Range = 5, LastRange = 13, Groups = 16 };
static_assert(Groups + 3 == shader::dispatchWords);

struct Patch {
    using P = shader::CommandPatch;
    using Slot = shader::CommandSlot;
    nir_builder *b;
    nir_def *at, *slot = address(offsetof(P, slot));

    nir_def *load(nir_def *base, size_t offset, unsigned words = 1) const {
        return nir_load_global(b, words, 32, nir_iadd_imm(b, base, offset), .align_mul = 4);
    }
    nir_def *load(size_t offset, unsigned words = 1) const { return load(at, offset, words); }
    nir_def *address(size_t offset) const { return nir_pack_64_2x32(b, load(offset, 2)); }
    void store(nir_def *base, size_t offset, nir_def *x) const { nir_store_global(b, x, nir_iadd_imm(b, base, offset), .align_mul = 4); }
    nir_def *plus(nir_def *base, nir_def *offset) const { return nir_iadd(b, base, nir_u2u64(b, offset)); }
    nir_def *below(nir_def *mask, nir_def *bit) const { return nir_bit_count(b, nir_iand(b, mask, nir_iadd_imm(b, bit, -1))); }

    // For each bit N of MASK.
    template <typename Body> void each(nir_def *mask, Body body) const {
        nir_variable *left = nir_local_variable_create(b->impl, glsl_uint_type(), "left");
        nir_store_var(b, left, mask, 1);
        nir_push_loop(b);
        nir_def *bits = nir_load_var(b, left);
        nir_break_if(b, nir_ieq_imm(b, bits, 0));
        nir_store_var(b, left, nir_iand(b, bits, nir_iadd_imm(b, bits, -1)), 1);
        body(nir_find_lsb(b, bits));
        nir_pop_loop(b, nullptr);
    }
    nir_def *buffer(unsigned stage, nir_def *n) const {        // the address the command has
        return load(plus(slot, nir_iadd(b, load(offsetof(P, sources) + 4 * stage), nir_ishl_imm(b, n, 3))), 0, 2);
    }

    void buffers() const {
        for (unsigned stage = 0; stage < 2; stage++) {
            nir_def *all = load(offsetof(P, buffers) + 4 * stage), *record = address(offsetof(P, records) + 8 * stage);
            each(load(offsetof(P, settable) + 4 * stage), [&](nir_def *n) {
                nir_def *place = below(all, nir_ishl(b, nir_imm_int(b, 1), n));
                store(plus(record, nir_ishl_imm(b, place, 3)), 0, buffer(stage, n));
            });
        }
    }

    void draw(nir_def *kind) const {
        nir_def *numbers[2] = {load(slot, offsetof(Slot, numbers), 3), load(slot, offsetof(Slot, numbers) + 12, 3)};
        nir_def *primitive = nir_channel(b, numbers[0], 0), *order = nir_iadd_imm(b, kind, -int(Slot::Draw)), *variants = load(offsetof(P, variants));
        nir_def *bit = nir_ishl(b, nir_imm_int(b, 1), nir_iadd(b, nir_imul_imm(b, order, shader::primitives), primitive));
        nir_def *known = nir_iand(b, nir_ult_imm(b, order, 3), nir_ult_imm(b, primitive, shader::primitives));
        nir_push_if(b, nir_iand(b, known, nir_ine_imm(b, nir_iand(b, variants, bit), 0)));
        buffers();
        nir_def *fetched = load(offsetof(P, fetched)), *fetches = address(offsetof(P, fetches));
        each(fetched, [&](nir_def *n) {
            nir_def *words = plus(fetches, nir_imul_imm(b, below(fetched, nir_ishl(b, nir_imm_int(b, 1), n)), 4 * shader::fetchWords));
            nir_def *vertices = buffer(0, n), *none = nir_ieq_imm(b, nir_pack_64_2x32(b, vertices), 0);
            nir_def *bytes = nir_bcsel(b, none, nir_imm_int(b, 0), nir_imm_int(b, 0x7fffffff));
            store(words, 4, nir_vec3(b, nir_channel(b, vertices, 0), nir_channel(b, vertices, 1), bytes));
        });
        nir_def *out = plus(address(offsetof(P, out)), nir_imul_imm(b, below(variants, bit), shader::drawVariantBytes));
        nir_def *count = nir_channel(b, numbers[0], 1), *instances = nir_channel(b, numbers[0], 2), *start = nir_channel(b, numbers[1], 0);
        nir_def *baseVertex = nir_channel(b, numbers[1], 1), *baseInstance = nir_channel(b, numbers[1], 2);
        nir_push_if(b, nir_ieq_imm(b, order, 0));
        store(out, 0, nir_vec4(b, count, instances, start, baseInstance));
        nir_push_else(b, nullptr);
        nir_def *indices = nir_isub(b, nir_pack_64_2x32(b, load(slot, offsetof(Slot, indices), 2)), address(offsetof(P, indexBase)));
        nir_def *first = nir_u2u32(b, nir_ushr(b, indices, order));                        // 2 bytes, then 4
        store(out, 0, nir_vec4(b, count, instances, first, baseVertex));
        store(out, 16, baseInstance);
        nir_pop_if(b, nullptr);
        nir_pop_if(b, nullptr);
    }

    void dispatch(nir_def *kind) const {
        // Select the address before loading. An indirect dispatch supplies exactly six words, without an ICB header.
        nir_def *external = address(offsetof(P, dispatchParameters));
        nir_def *numbers = nir_bcsel(b, nir_ine_imm(b, external, 0), external, nir_iadd_imm(b, slot, offsetof(Slot, numbers)));
        nir_def *grid = load(numbers, 0, 3), *required = load(offsetof(P, threads), 3);
        nir_def *threads = nir_bcsel(b, nir_ieq_imm(b, nir_channel(b, required, 0), 0), load(numbers, 12, 3), required);
        nir_def *whole = nir_ieq_imm(b, kind, Slot::DispatchThreadgroups);
        auto channel = [&](nir_def *x, unsigned i) { return nir_channel(b, x, i); };
        nir_def *count = nir_imul(b, nir_imul(b, channel(threads, 0), channel(threads, 1)), channel(threads, 2));
        nir_def *fits = nir_iand(b, nir_uge(b, count, load(offsetof(P, leastThreads))), nir_uge(b, load(offsetof(P, mostThreads)), count));
        fits = nir_iand(b, fits, nir_ine_imm(b, count, 0));
        for (unsigned i = 0; i < 3; i++) fits = nir_iand(b, fits, nir_iand(b, nir_ine_imm(b, channel(grid, i), 0), nir_ult_imm(b, channel(threads, i), shader::mostThreads + 1)));
        nir_push_if(b, nir_iand(b, fits, nir_ult_imm(b, nir_iadd_imm(b, kind, -int(Slot::DispatchThreadgroups)), 2)));
        buffers();

        nir_def *record = address(offsetof(P, records)), *mask = load(offsetof(P, threadgroupBuffers));
        nir_variable *used = nir_local_variable_create(b->impl, glsl_uint_type(), "used");
        nir_store_var(b, used, load(offsetof(P, declaredBytes)), 1);
        each(mask, [&](nir_def *n) {
            nir_def *place = nir_iadd(b, load(offsetof(P, threadgroupOffsets)), nir_ishl_imm(b, below(mask, nir_ishl(b, nir_imm_int(b, 1), n)), 2));
            nir_def *bytes = load(plus(slot, nir_iadd(b, load(offsetof(P, lengths)), nir_ishl_imm(b, n, 2))), 0), *start = nir_load_var(b, used);
            store(plus(record, place), 0, start);
            nir_store_var(b, used, nir_iadd(b, start, nir_iand_imm(b, nir_iadd_imm(b, bytes, 15), ~15u)), 1);
        });

        nir_def *atOnce = nir_bcsel(b, whole, nir_imul(b, grid, threads), grid);           // in threads
        nir_def *groups = nir_bcsel(b, whole, grid, nir_udiv(b, nir_iadd(b, grid, nir_iadd_imm(b, threads, -1)), threads));
        nir_def *last = nir_umod(b, nir_iadd_imm(b, atOnce, -1), threads), *local = nir_iadd_imm(b, threads, -1);
        auto size = [&](nir_def *lessOne, uint32_t dimensions) {
            nir_def *x = nir_ishl_imm(b, channel(lessOne, 0), 2), *y = nir_ishl_imm(b, channel(lessOne, 1), 12), *z = nir_ishl_imm(b, channel(lessOne, 2), 22);
            return nir_ior_imm(b, nir_ior(b, x, nir_ior(b, y, z)), dimensions);
        };
        nir_def *gridOffset = load(offsetof(P, grid));
        nir_push_if(b, nir_ine_imm(b, gridOffset, 0));
        store(plus(record, gridOffset), offsetof(shader::Grid, threads), nir_bcsel(b, whole, nir_imm_zero(b, 3, 32), grid));
        nir_pop_if(b, nullptr);
        nir_def *parameters = address(offsetof(P, driverParameters));
        nir_push_if(b, nir_ine_imm(b, parameters, 0));                                     // of an ir3_driver_params_cs
        store(parameters, 0, groups);
        store(parameters, 32, threads);
        nir_pop_if(b, nullptr);

        nir_def *out = address(offsetof(P, out)), *zero = nir_imm_int(b, 0), *barrier = nir_ine_imm(b, load(slot, offsetof(Slot, barrier)), 0);
        store(out, 4 * Wait, nir_bcsel(b, barrier, nir_imm_ivec2(b, pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0), pm4_pkt7_hdr(CP_CCHE_INVALIDATE, 0)),
                                       nir_imm_ivec2(b, pm4_pkt7_hdr(CP_NOP, 1), 0)));
        nir_def *shared = nir_imax(b, nir_idiv(b, nir_iadd_imm(b, nir_load_var(b, used), -1), nir_imm_int(b, 1024)), nir_imm_int(b, 1));
        store(out, 4 * SharedSize, nir_ior(b, shared, load(offsetof(P, constantMode))));
        store(out, 4 * Range, nir_vec4(b, size(local, 3), channel(atOnce, 0), zero, channel(atOnce, 1)));
        store(out, 4 * Range + 16, nir_vec3(b, zero, channel(atOnce, 2), zero));
        store(out, 4 * LastRange, size(last, 0));
        store(out, 4 * Groups, groups);
        nir_pop_if(b, nullptr);
    }

    void run() const {
        nir_def *head = load(slot, 0, 4), *kind = nir_channel(b, head, 0), *range = address(offsetof(P, range)), *own = address(offsetof(P, pipeline));
        nir_def *pipeline = nir_pack_64_2x32(b, nir_channels(b, head, 0xc));
        nir_variable *acts = nir_local_variable_create(b->impl, glsl_bool_type(), "acts");
        nir_store_var(b, acts, nir_iand(b, nir_ine_imm(b, kind, 0), nir_ior(b, nir_ieq_imm(b, own, 0), nir_ieq(b, own, pipeline))), 1);
        nir_push_if(b, nir_ine_imm(b, range, 0));
        nir_def *some = load(range, 0, 2), *from = nir_isub(b, load(offsetof(P, index)), nir_channel(b, some, 0));    // wraps before it
        nir_store_var(b, acts, nir_iand(b, nir_load_var(b, acts), nir_ult(b, from, nir_channel(b, some, 1))), 1);
        nir_pop_if(b, nullptr);
        nir_push_if(b, nir_load_var(b, acts));
        nir_push_if(b, nir_ine_imm(b, load(offsetof(P, variants)), 0));
        draw(kind);
        nir_push_else(b, nullptr);
        dispatch(kind);
        nir_pop_if(b, nullptr);
        nir_pop_if(b, nullptr);
    }
};

inline nir_shader *make(const nir_shader_compiler_options *options) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options, "command step");
    b.shader->info.workgroup_size[0] = threads;
    b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
    b.shader->info.api_subgroup_size = b.shader->info.max_subgroup_size = b.shader->info.min_subgroup_size = 64;
    nir_def *patches = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, shader::recordAddressOffset(shader::Stage::Compute)), .base = 0,
                                              .range = shader::pushConstantBytes);
    nir_def *index = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
    nir_def *offset = nir_imul_imm(&b, nir_u2u64(&b, index), sizeof(shader::CommandPatch));
    Patch{&b, nir_iadd(&b, nir_pack_64_2x32(&b, patches), offset)}.run();
    return b.shader;
}

}  // namespace command_steps
