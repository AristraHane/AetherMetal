// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// The shaders of adreno::meshStep, for builtin_shaders.cc. Their push constant is the address of a shader::MeshDraw.
#pragma once
#include <bit>
#include "../shader_abi.h"
#include "nir/nir_builder.h"

namespace mesh_steps {

constexpr unsigned threads = 64;                       // of the gathering step: one wave
constexpr uint32_t mostUnits = 1u << 23;               // that a draw may ask for: 512 MB, so that what draws ask for adds up in 32 bits
constexpr uint32_t mostObjects = 1u << 20, mostLaunched = 1u << 20;

struct Draw {
    nir_builder *b;
    nir_def *at;

    nir_def *field(size_t offset) const { return nir_iadd_imm(b, at, offset); }
    nir_def *load(size_t offset, unsigned words = 1) const { return nir_load_global(b, words, 32, field(offset), .align_mul = 4); }
    nir_def *address(size_t offset) const { return nir_pack_64_2x32(b, load(offset, 2)); }
    void store(size_t offset, nir_def *x) const { nir_store_global(b, x, field(offset), .align_mul = 4); }
    void storeAddress(size_t offset, nir_def *x) const { store(offset, nir_unpack_64_2x32(b, x)); }
};

inline nir_def *advanced(nir_builder *b, nir_def *address, nir_def *n, uint64_t bytes) {
    return nir_iadd(b, address, nir_imul_imm(b, nir_u2u64(b, n), bytes));
}
// x * y * z, or MOST when that is less.
inline nir_def *product(nir_builder *b, nir_def *xyz, uint32_t most) {
    nir_def *x = nir_u2u64(b, nir_channel(b, xyz, 0)), *y = nir_u2u64(b, nir_channel(b, xyz, 1)), *z = nir_u2u64(b, nir_channel(b, xyz, 2));
    nir_def *plane = nir_umin(b, nir_imul(b, x, y), nir_imm_int64(b, most));
    return nir_u2u32(b, nir_umin(b, nir_imul(b, plane, z), nir_imm_int64(b, most)));
}

struct Taken { nir_def *address, *units; };            // how much there is from there on, for this draw or not
inline Taken take(const Draw &draw, nir_def *units) {
    nir_builder *b = draw.b;
    nir_def *heap = draw.address(offsetof(shader::MeshDraw, heap));
    nir_def *start = nir_global_atomic(b, 32, nir_iadd_imm(b, heap, offsetof(shader::MeshHeap, next)), units, .atomic_op = nir_atomic_op_iadd);
    nir_def *all = nir_load_global(b, 1, 32, nir_iadd_imm(b, heap, offsetof(shader::MeshHeap, units)), .align_mul = 4);
    nir_def *memory = nir_pack_64_2x32(b, nir_load_global(b, 2, 32, nir_iadd_imm(b, heap, offsetof(shader::MeshHeap, address)), .align_mul = 4));
    return {advanced(b, memory, start, shader::meshUnit), nir_usub_sat(b, all, start)};
}

// Reads the grid of an indirect draw and takes the memory that depends on it: slots, or payloads and grids. All or nothing is drawn.
inline void prepare(const Draw &draw) {
    using D = shader::MeshDraw;
    nir_builder *b = draw.b;
    nir_def *grid = nir_load_global(b, 3, 32, draw.address(offsetof(D, indirect)), .align_mul = 4);
    nir_def *launches = nir_ine_imm(b, draw.load(offsetof(D, launches)), 0);
    nir_def *payloadBytes = draw.load(offsetof(D, payloadBytes)), *count = product(b, grid, mostObjects);
    nir_def *own = nir_iadd_imm(b, payloadBytes, sizeof(shader::LaunchedGrid));
    nir_def *launching = nir_iadd_imm(b, nir_imul(b, nir_u2u64(b, count), nir_u2u64(b, own)), shader::meshUnit - 1);
    launching = nir_ushr_imm(b, launching, std::countr_zero(shader::meshUnit));
    nir_def *drawing = nir_imul(b, nir_u2u64(b, count), nir_u2u64(b, draw.load(offsetof(D, slotUnits))));
    nir_def *units = nir_u2u32(b, nir_umin(b, nir_bcsel(b, launches, launching, drawing), nir_imm_int64(b, mostUnits)));
    const Taken memory = take(draw, units);
    nir_def *fits = nir_iand(b, nir_uge(b, memory.units, units), nir_iand(b, nir_ult_imm(b, units, mostUnits), nir_ult_imm(b, count, mostObjects)));
    grid = nir_bcsel(b, fits, grid, nir_imm_zero(b, 3, 32));
    count = nir_bcsel(b, fits, count, nir_imm_int(b, 0));
    nir_push_if(b, launches);
    draw.storeAddress(offsetof(D, grids), memory.address);
    draw.storeAddress(offsetof(D, payloads), advanced(b, memory.address, count, sizeof(shader::LaunchedGrid)));
    draw.store(offsetof(D, objects), count);
    draw.store(offsetof(D, objectDispatch), grid);
    nir_push_else(b, nullptr);
    draw.storeAddress(offsetof(D, slots), memory.address);
    draw.store(offsetof(D, meshDispatch), grid);
    draw.store(offsetof(D, draw) + offsetof(VkDrawIndirectCommand, instanceCount), count);
    nir_pop_if(b, nullptr);
}

// Places the mesh threadgroups that object threadgroups launched one after another. Each thread adds up a range of the grids, then
// begins its range where those of the threads before it end. As many are drawn as there is memory for.
inline void gather(const Draw &draw) {
    using D = shader::MeshDraw;
    using G = shader::LaunchedGrid;
    nir_builder *b = draw.b;
    b->shader->info.shared_size = threads * 4;
    nir_def *thread = nir_channel(b, nir_load_local_invocation_id(b), 0);
    nir_def *objects = draw.load(offsetof(D, objects)), *grids = draw.address(offsetof(D, grids));
    nir_def *each = nir_ushr_imm(b, nir_iadd_imm(b, objects, threads - 1), std::countr_zero(threads));
    nir_def *from = nir_umin(b, nir_imul(b, thread, each), objects), *to = nir_umin(b, nir_iadd(b, from, each), objects);

    nir_variable *at = nir_local_variable_create(b->impl, glsl_uint_type(), "at"), *sum = nir_local_variable_create(b->impl, glsl_uint_type(), "sum");
    auto loop = [&](nir_def *first, nir_def *end, auto body) {
        nir_store_var(b, at, first, 1);
        nir_push_loop(b);
        nir_def *n = nir_load_var(b, at);
        nir_break_if(b, nir_uge(b, n, end));
        nir_store_var(b, sum, nir_uadd_sat(b, nir_load_var(b, sum), body(n)), 1);
        nir_store_var(b, at, nir_iadd_imm(b, n, 1), 1);
        nir_pop_loop(b, nullptr);
    };
    auto launched = [&](nir_def *n) {
        return product(b, nir_load_global(b, 3, 32, advanced(b, grids, n, sizeof(G)), .align_mul = 16), mostLaunched);
    };
    nir_store_var(b, sum, nir_imm_int(b, 0), 1);
    loop(from, to, launched);
    nir_store_shared(b, nir_load_var(b, sum), nir_ishl_imm(b, thread, 2), .align_mul = 4);
    nir_barrier(b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP, .memory_semantics = NIR_MEMORY_ACQ_REL,
                .memory_modes = nir_var_mem_shared);
    nir_store_var(b, sum, nir_imm_int(b, 0), 1);
    loop(nir_imm_int(b, 0), thread, [&](nir_def *n) { return nir_load_shared(b, 1, 32, nir_ishl_imm(b, n, 2), .align_mul = 4); });
    loop(from, to, [&](nir_def *n) {
        nir_def *own = launched(n);
        nir_store_global(b, nir_load_var(b, sum), nir_iadd_imm(b, advanced(b, grids, n, sizeof(G)), offsetof(G, first)), .align_mul = 4);
        return own;
    });

    nir_push_if(b, nir_ieq_imm(b, thread, threads - 1));
    nir_def *slotUnits = draw.load(offsetof(D, slotUnits));
    nir_def *count = nir_umin(b, nir_load_var(b, sum), nir_udiv(b, nir_imm_int(b, mostUnits), slotUnits));
    const Taken memory = take(draw, nir_imul(b, count, slotUnits));
    count = nir_umin(b, count, nir_udiv(b, memory.units, slotUnits));
    draw.storeAddress(offsetof(D, slots), memory.address);
    draw.store(offsetof(D, meshDispatch), nir_vec3(b, count, nir_imm_int(b, 1), nir_imm_int(b, 1)));
    draw.store(offsetof(D, draw) + offsetof(VkDrawIndirectCommand, instanceCount), count);
    nir_pop_if(b, nullptr);
}

inline nir_shader *make(const nir_shader_compiler_options *options, void (*step)(const Draw &), unsigned threads) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options, "mesh step");
    b.shader->info.workgroup_size[0] = threads;
    b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
    b.shader->info.api_subgroup_size = b.shader->info.max_subgroup_size = b.shader->info.min_subgroup_size = 64;
    nir_def *record = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, shader::recordAddressOffset(shader::Stage::Compute)), .base = 0,
                                             .range = shader::pushConstantBytes);
    step({&b, nir_pack_64_2x32(&b, record)});
    return b.shader;
}

}  // namespace mesh_steps
