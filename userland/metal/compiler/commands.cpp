// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Commands a shader encodes into an indirect command buffer, which is a CommandList in memory: see shader_abi.h.
#include "translator.h"
#include "builtins.h"

namespace compiler {

using Slot = shader::CommandSlot;

namespace {

struct Encoder {
    const Call &c;
    nir_builder *b = c.b();
    nir_def *list = c.def(0);
    nir_def *slot;

    nir_def *header(size_t offset) const { return nir_load_global(b, 1, 32, nir_iadd_imm(b, list, offset), .align_mul = 4); }
    Encoder(const Call &call) : c(call) {
        nir_def *offset = nir_imul(b, nir_u2u64(b, index(1)), nir_u2u64(b, header(offsetof(shader::CommandList, stride))));
        slot = nir_iadd_imm(b, nir_iadd(b, list, offset), sizeof(shader::CommandList));
    }
    nir_def *index(unsigned i) const { return nir_u2u32(b, c.def(i)); }
    void store(size_t offset, nir_def *x) const { store(nir_iadd_imm(b, slot, offset), x); }
    void store(nir_def *address, nir_def *x) const {
        if (x->bit_size == 64) x = nir_unpack_64_2x32(b, x);
        nir_store_global(b, x, address, .align_mul = 4);
    }
    void store(size_t offset, uint32_t x) const { store(offset, nir_imm_int(b, x)); }
    // Buffer N of those that begin at OFFSET.
    void buffer(nir_def *offset, unsigned pointer, nir_def *n) const {
        store(nir_iadd(b, slot, nir_u2u64(b, nir_iadd(b, offset, nir_ishl_imm(b, n, 3)))), c.def(pointer));
    }
    void numbers(uint32_t kind, nir_def *first, nir_def *second) const {
        store(offsetof(Slot, numbers), first);
        store(offsetof(Slot, numbers) + 12, second);
        store(offsetof(Slot, kind), kind);
    }
    // Every primitive type it may be draws with a variant of the command.
    void draw(uint32_t kind, nir_def *count, nir_def *instances, nir_def *start, nir_def *baseVertex, nir_def *baseInstance) const {
        nir_def *primitive = index(2);
        if (auto type = c.constant(2); !type) c.t.stage.encodedDraws |= shader::anyDrawVariant;
        else if (*type < shader::primitives) c.t.stage.encodedDraws |= shader::drawVariant(kind, uint32_t(*type));
        else c.refuse();
        numbers(kind, nir_vec3(b, primitive, count, instances), nir_vec3(b, start, baseVertex, baseInstance));
    }
};

}  // namespace

Value emitCommand(const Call &c) {
    nir_builder *b = c.b();
    if (c.name == "get_size_command_buffer") {
        nir_def *count = nir_load_global(b, 1, 32, c.def(0), .align_mul = 4);
        return {nir_u2uN(b, count, c.call.getType()->getIntegerBitWidth())};
    }

    const Encoder e(c);
    const llvm::StringRef name = c.name;
    auto fixedStride = [&](unsigned i) {
        if (auto stride = c.constant(i); !stride || int64_t(*stride) != -1) c.refuse("with an attribute stride is not supported");
    };
    if (name.starts_with("reset_")) {
        e.store(size_t(0), nir_imm_ivec4(b, Slot::None, 0, 0, 0));
    } else if (name.starts_with("set_pipeline_state_")) {
        e.store(offsetof(Slot, pipeline), c.def(2));
    } else if (name.starts_with("set_vertex_buffer_") || name.starts_with("set_kernel_buffer_")) {
        fixedStride(3);
        e.buffer(nir_imm_int(b, sizeof(Slot)), 2, e.index(4));
    } else if (name.starts_with("set_fragment_buffer_")) {
        e.buffer(e.header(offsetof(shader::CommandList, secondBuffers)), 2, e.index(3));
    } else if (name.starts_with("set_threadgroup_memory_length_compute_")) {
        nir_def *at = nir_iadd(b, e.header(offsetof(shader::CommandList, threadgroups)), nir_ishl_imm(b, e.index(3), 2));
        e.store(nir_iadd(b, e.slot, nir_u2u64(b, at)), e.index(2));
    } else if (name.starts_with("set_barrier_")) {
        e.store(offsetof(Slot, barrier), 1u);
    } else if (name.starts_with("clear_barrier_")) {
        e.store(offsetof(Slot, barrier), 0u);
    } else if (name.starts_with("concurrent_dispatch_threadgroups_")) {
        e.numbers(Slot::DispatchThreadgroups, c.def(2), c.def(3));
    } else if (name.starts_with("concurrent_dispatch_threads_")) {
        e.numbers(Slot::DispatchThreads, c.def(2), c.def(3));
    } else if (name.starts_with("draw_primitives_")) {
        e.draw(Slot::Draw, e.index(4), e.index(5), e.index(3), nir_imm_int(b, 0), e.index(6));
    } else if (name.starts_with("draw_indexed_primitives_")) {
        const bool wide = name.contains(".p1i32") || name.contains(".p2i32");
        if (!wide && !name.contains(".p1i16") && !name.contains(".p2i16")) c.refuse();
        e.store(offsetof(Slot, indices), c.def(4));
        e.draw(wide ? Slot::DrawIndexed32 : Slot::DrawIndexed16, e.index(3), e.index(5), nir_imm_int(b, 0), e.index(6), e.index(7));
    } else {
        c.refuse();
    }
    return {};
}

}  // namespace compiler
