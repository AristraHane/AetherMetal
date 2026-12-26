// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Cooperatively stage a tile synchronously. Each lane moves a disjoint set of
// elements. A wait observes a completed copy and still orders the memory.
#include "builtins.h"

#include <bit>

namespace compiler {
namespace {

void orderCopy(const Call &c) {
    c.t.stage.threadExecutionWidth = simdgroupThreads;
    nir_barrier(c.b(), .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                .memory_semantics = NIR_MEMORY_ACQ_REL,
                .memory_modes = nir_variable_mode(nir_var_mem_global | nir_var_mem_shared | nir_var_mem_ssbo));
}

struct Rectangle {
    nir_deref_instr *data;
    nir_def *pitch, *stride, *width, *height;
};

}  // namespace

Value emitSimdWait(const Call &c) {
    if (c.count() != 2 || !c.operand(0)->getType()->isIntegerTy() || !c.operand(1)->getType()->isPointerTy() ||
        !c.call.getType()->isVoidTy()) c.refuse("has an unknown event list");
    orderCopy(c);
    return {};
}

Value emitSimdCopy(const Call &c) {
    auto *b = c.b();
    const bool flat = c.name.starts_with("simdgroup_async_copy_1d.");
    const unsigned normal = flat ? 5 : 12;
    if (c.count() != normal && c.count() != normal - 1) c.refuse("has an unknown argument list");
    const bool aligned = c.count() == normal;
    const unsigned to = aligned ? 2 : 1, from = to + (flat ? 1 : 4);
    auto space = [&](unsigned a) {
        if (!c.operand(a)->getType()->isPointerTy()) c.refuse("requires a pointer");
        return c.operand(a)->getType()->getPointerAddressSpace();
    };
    const unsigned dst = space(to), src = space(from);
    if (!((dst == Threadgroup && src == Device) || (dst == Device && src == Threadgroup)) ||
        !c.call.getType()->isPointerTy() || c.call.getType()->getPointerAddressSpace() != Private)
        c.refuse("has unsupported address spaces");
    const uint64_t bytes = c.immediate(0), alignment = aligned ? c.immediate(1) : 1;
    if (!bytes || bytes > 16 || alignment > 16 || !std::has_single_bit(alignment))
        c.refuse("requires a known element size and power-of-two alignment up to 16 bytes");
    // Moving integer pieces preserves all bit patterns, including half and bfloat NaNs.
    unsigned unit = std::min<uint64_t>(alignment, 4);
    while (bytes % unit) unit /= 2;
    const unsigned pieces = unsigned(bytes / unit);
    auto *element = llvm::IntegerType::get(c.call.getContext(), 8 * unit);
    auto word = [&](unsigned i) {
        auto *t = c.operand(i)->getType();
        if (!t->isIntegerTy(64) && !t->isIntegerTy(32)) c.refuse("requires an integer extent or stride");
        return nir_u2u64(b, c.def(i));
    };
    auto pair = [&](unsigned i) {
        auto *v = llvm::dyn_cast<llvm::FixedVectorType>(c.operand(i)->getType());
        if (!v || v->getNumElements() != 2 || !v->getElementType()->isIntegerTy(64)) c.refuse("requires a pair of 64-bit coordinates");
        return c.def(i);
    };
    auto rectangle = [&](unsigned i) {
        auto *d = c.t.deref(c.operand(i), element, unit);
        if (flat) {
            auto *width = word(from + 1), *one = nir_imm_int64(b, 1);
            return Rectangle{d, width, one, width, one};
        }
        auto *dims = pair(i + 3);
        return Rectangle{d, word(i + 1), word(i + 2), nir_channel(b, dims, 0), nir_channel(b, dims, 1)};
    };
    const Rectangle target = rectangle(to), source = rectangle(from);
    nir_def *origin = flat ? nullptr : pair(from + 4);
    const uint64_t mode = flat ? 0 : c.immediate(from + 5);
    if (mode > 1) c.refuse("has an unknown clamp mode");

    orderCopy(c);
    // Count only lanes participating in this call. splitWaves maps the ballot
    // and invocation to the current 32-thread Metal simdgroup.
    auto *mask = nir_channel(b, nir_ballot(b, 4, 32, nir_imm_true(b)), 0);
    auto *prior = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), nir_load_subgroup_invocation(b)), -1);
    auto *rank = nir_bit_count(b, nir_iand(b, mask, prior)), *live = nir_bit_count(b, mask);
    auto *width = nir_u2u32(b, target.width), *height = nir_u2u32(b, target.height);
    // A tile fits in threadgroup memory. Compute the offsets into the backing
    // buffers in 64 bits even when the tile itself is small.
    auto index = [&](const Rectangle &rect, nir_def *x, nir_def *y) {
        return nir_imul_imm(b, nir_iadd(b, nir_imul(b, x, rect.stride), nir_imul(b, y, rect.pitch)), pieces);
    };
    auto location = [&](const Rectangle &rect, nir_def *first, unsigned piece) {
        return nir_build_deref_ptr_as_array(b, rect.data, nir_u2uN(b, nir_iadd_imm(b, first, piece), rect.data->def.bit_size));
    };
    c.t.each(rank, nir_imul(b, width, height), live, [&](nir_def *n) {
        auto *row = flat ? nir_imm_int(b, 0) : nir_udiv(b, n, width);
        auto *x = nir_u2u64(b, flat ? n : nir_isub(b, n, nir_imul(b, row, width))), *y = nir_u2u64(b, row);
        auto *out = index(target, x, y);
        auto *sx = flat ? x : nir_iadd(b, x, nir_channel(b, origin, 0));
        auto *sy = flat ? y : nir_iadd(b, y, nir_channel(b, origin, 1));
        if (mode == 1) {
            auto edge = [&](nir_def *p, nir_def *extent) {
                return nir_umin(b, nir_imax(b, p, nir_imm_int64(b, 0)), nir_iadd_imm(b, extent, -1));
            };
            sx = edge(sx, source.width);
            sy = edge(sy, source.height);
        }
        auto *valid = nir_iand(b, nir_ult(b, sx, source.width), nir_ult(b, sy, source.height));
        auto *in = index(source, sx, sy);
        for (unsigned i = 0; i < pieces; ++i) {
            // Choose uses control flow. An invalid source must never even be read.
            auto load = [&] { return nir_u2u32(b, nir_load_deref(b, location(source, in, i))); };
            auto *v = flat ? load() : c.t.choose(valid, load, nir_imm_int(b, 0));
            nir_store_deref(b, location(target, out, i), nir_u2uN(b, v, 8 * unit), 1);
        }
    });
    orderCopy(c);
    // This opaque event is complete, yet distinct from the null event even
    // for an empty tile. Event arrays and PHIs transport it as a private pointer.
    return {nir_imm_int(b, 1)};
}
}  // namespace compiler
