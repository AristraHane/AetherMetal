// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Cooperatively stage a tile synchronously. Each lane moves a disjoint set of
// elements. A wait observes a completed copy and still orders the memory.
#include "builtins.h"

#include <bit>
#include <vector>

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
    // To a buffer the origin is the place of the source in the target: every element of the source goes there, if the target has that place.
    const bool out = !flat && dst == Device;
    if (mode > (out ? 0 : 1)) c.refuse("has an unknown clamp mode");
    const Rectangle &moved = out ? source : target, &other = out ? target : source;

    orderCopy(c);
    // Count only lanes participating in this call. splitWaves maps the ballot
    // and invocation to the current 32-thread Metal simdgroup.
    auto *mask = nir_channel(b, nir_ballot(b, 4, 32, nir_imm_true(b)), 0);
    auto *prior = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), nir_load_subgroup_invocation(b)), -1);
    auto *rank = nir_bit_count(b, nir_iand(b, mask, prior)), *live = nir_bit_count(b, mask);
    auto *width = nir_u2u32(b, moved.width), *height = nir_u2u32(b, moved.height);
    // A lane moves this many neighbours of a row at once, and this many such runs before it waits for any of them: a tile that comes from
    // memory one element at a time costs a round trip for each.
    const unsigned run = bytes >= 16 ? 1 : unsigned(std::min<uint64_t>(4, 16 / bytes)), turns = 4;
    auto *runs = nir_udiv_imm(b, nir_iadd_imm(b, width, run - 1), run);                             // in a row
    auto *all = nir_imul(b, runs, height);
    // A tile fits in threadgroup memory. Compute the offsets into the backing
    // buffers in 64 bits even when the tile itself is small.
    auto index = [&](const Rectangle &rect, nir_def *x, nir_def *y) {
        return nir_imul_imm(b, nir_iadd(b, nir_imul(b, x, rect.stride), nir_imul(b, y, rect.pitch)), pieces);
    };
    auto location = [&](const Rectangle &rect, nir_def *first, unsigned piece) {
        return nir_build_deref_ptr_as_array(b, rect.data, nir_u2uN(b, nir_iadd_imm(b, first, piece), rect.data->def.bit_size));
    };
    auto after = [&](const Rectangle &rect, nir_def *first, unsigned element) {
        return element ? nir_iadd(b, first, nir_imul_imm(b, rect.stride, uint64_t(element) * pieces)) : first;
    };
    auto when = [&](nir_def *condition, llvm::function_ref<void()> then, llvm::function_ref<void()> otherwise = [] {}) {
        nir_block *yes = c.t.block(), *no = c.t.block(), *done = c.t.block();
        nir_goto_if(b, yes, condition, no);
        b->cursor = nir_after_block(yes);
        then();
        nir_goto(b, done);
        b->cursor = nir_after_block(no);
        otherwise();
        nir_goto(b, done);
        b->cursor = nir_after_block(done);
    };
    struct Run { nir_def *there, *x, *y, *in, *out, *sx, *sy, *outside; };                          // SX, SY: in the other rectangle
    const uint64_t last = run - 1;
    c.t.each(rank, all, nir_imul_imm(b, live, turns), [&](nir_def *n) {
        Run list[turns];
        // An invalid source must never even be read. The first element stands in for it, where there is one.
        nir_def *whole = flat ? nir_imm_true(b) : out ? nir_imm_true(b) : nir_iand(b, nir_uge_imm(b, source.width, run), nir_ine_imm(b, source.height, 0));
        for (unsigned i = 0; i < turns; ++i) {
            Run &r = list[i];
            nir_def *at = nir_iadd(b, n, nir_imul_imm(b, live, i)), *row = flat ? nir_imm_int(b, 0) : nir_udiv(b, at, runs);
            auto *x = nir_imul_imm(b, flat ? at : nir_isub(b, at, nir_imul(b, row, runs)), run);
            auto *y = nir_u2u64(b, row);
            r.there = nir_ult(b, at, all);
            r.x = x;
            r.y = y;
            x = nir_u2u64(b, x);
            auto *here = index(moved, x, y);
            r.sx = flat ? x : nir_iadd(b, x, nir_channel(b, origin, 0));
            r.sy = flat ? y : nir_iadd(b, y, nir_channel(b, origin, 1));
            auto *beyond = index(other, r.sx, r.sy);
            r.in = out ? here : beyond;
            r.out = out ? beyond : here;
            r.outside = nir_imm_false(b);
            whole = nir_iand(b, whole, nir_iand(b, r.there, nir_uge(b, width, nir_iadd_imm(b, r.x, run))));
            if (flat) continue;
            auto *first = nir_ult(b, r.sx, other.width), *final = nir_ult(b, nir_iadd_imm(b, r.sx, last), other.width);
            auto *inside = nir_iand(b, nir_iand(b, first, final), nir_ult(b, r.sy, other.height));
            if (!mode && !out) r.outside = nir_ior(b, nir_uge(b, r.sy, source.height), nir_inot(b, nir_ior(b, first, final)));
            whole = nir_iand(b, whole, nir_ior(b, inside, r.outside));
        }
        const unsigned each = run * pieces;
        std::vector<nir_def *> values(turns * each);
        auto fetch = [&](nir_def *first, unsigned piece) { return nir_u2u32(b, nir_load_deref(b, location(source, first, piece))); };
        auto put = [&](const Run &r, unsigned element, nir_def *const *from) {
            for (unsigned p = 0; p < pieces; ++p) nir_store_deref(b, location(target, after(target, r.out, element), p), nir_u2uN(b, from[p], 8 * unit), 1);
        };
        when(whole, [&] {
            for (unsigned i = 0; i < turns; ++i) {
                auto *first = nir_bcsel(b, list[i].outside, nir_imm_int64(b, 0), list[i].in);
                for (unsigned e = 0; e < run; ++e) for (unsigned p = 0; p < pieces; ++p) values[i * each + e * pieces + p] = fetch(after(source, first, e), p);
            }
            for (unsigned i = 0; i < turns; ++i) for (unsigned e = 0; e < run; ++e) {
                nir_def *from[16];
                for (unsigned p = 0; p < pieces; ++p) from[p] = nir_bcsel(b, list[i].outside, nir_imm_int(b, 0), values[i * each + e * pieces + p]);
                put(list[i], e, from);
            }
        }, [&] {
            // Element by element at the edges.
            auto mine = [&](unsigned i, unsigned e) { return nir_iand(b, list[i].there, nir_ult(b, nir_iadd_imm(b, list[i].x, e), width)); };
            auto *any = flat || out ? nir_imm_true(b) : nir_iand(b, nir_ine_imm(b, source.width, 0), nir_ine_imm(b, source.height, 0));
            std::vector<nir_def *> puts(turns * run);
            for (unsigned i = 0; i < turns; ++i) for (unsigned e = 0; e < run; ++e) {
                auto *&put = puts[i * run + e] = mine(i, e);
                if (out) put = nir_iand(b, put, nir_iand(b, nir_ult(b, nir_iadd_imm(b, list[i].sx, e), other.width), nir_ult(b, list[i].sy, other.height)));
            }
            std::vector<nir_variable *> kept(values.size());
            for (auto &k : kept) {
                k = nir_local_variable_create(b->impl, glsl_uint_type(), "copied");
                nir_store_var(b, k, nir_imm_int(b, 0), 1);
            }
            when(any, [&] {
                std::vector<nir_def *> valid(turns * run);
                for (unsigned i = 0; i < turns; ++i) for (unsigned e = 0; e < run; ++e) {
                    auto *x = out ? nir_u2u64(b, nir_iadd_imm(b, list[i].x, e)) : nir_iadd_imm(b, list[i].sx, e), *y = out ? nir_u2u64(b, list[i].y) : list[i].sy;
                    if (mode == 1) {
                        auto edge = [&](nir_def *p, nir_def *extent) {
                            return nir_umin(b, nir_imax(b, p, nir_imm_int64(b, 0)), nir_iadd_imm(b, extent, -1));
                        };
                        x = edge(x, source.width);
                        y = edge(y, source.height);
                    }
                    auto *&good = valid[i * run + e] = puts[i * run + e];
                    if (!flat && !out) good = nir_iand(b, good, nir_iand(b, nir_ult(b, x, source.width), nir_ult(b, y, source.height)));
                    auto *first = nir_bcsel(b, good, index(source, x, y), nir_imm_int64(b, 0));
                    for (unsigned p = 0; p < pieces; ++p) values[i * each + e * pieces + p] = fetch(first, p);
                }
                for (size_t v = 0; v < values.size(); ++v) nir_store_var(b, kept[v], nir_bcsel(b, valid[v / pieces], values[v], nir_imm_int(b, 0)), 1);
            });
            for (unsigned i = 0; i < turns; ++i) for (unsigned e = 0; e < run; ++e)
                when(puts[i * run + e], [&] {
                    nir_def *from[16];
                    for (unsigned p = 0; p < pieces; ++p) from[p] = nir_load_var(b, kept[i * each + e * pieces + p]);
                    put(list[i], e, from);
                });
        });
    });
    orderCopy(c);
    // This opaque event is complete, yet distinct from the null event even
    // for an empty tile. Event arrays and PHIs transport it as a private pointer.
    return {nir_imm_int(b, 1)};
}
}  // namespace compiler
