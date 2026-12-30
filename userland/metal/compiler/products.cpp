// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "products.h"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "simdgroups.h"
#include "tiles.h"
#include "compiler/nir/nir_constant_expressions.h"

namespace compiler {

nir_def *matrixProduct(nir_builder *b, nir_def *x, nir_def *y, nir_def *sum) {
    return nir_dpas_intel(b, sum->bit_size, sum, x, y, .systolic_depth = b->fp_math_ctrl);
}

namespace {

constexpr unsigned lanes = simdgroupThreads;
using Scalar = std::tuple<nir_def *, unsigned, nir_block *>;

uint64_t maskOf(unsigned bits) { return bits >= 64 ? ~0ull : (1ull << bits) - 1; }

// An integer as an unknown that all threads have in common plus a number of each lane. The lowest VALID bits of the sum are right.
struct Shape {
    std::array<uint64_t, lanes> of{};
    bool known = false;                                // nothing unknown is in it
    unsigned valid = 64;
    uint64_t bits = 0;                                 // that the unknown may have set
    uint64_t most = 0;                                 // that the unknown may be, all ones where it is open
    bool same() const { return std::all_of(of.begin(), of.end(), [&](uint64_t v) { return v == of[0]; }); }
};

// Which lane a thread reads for: the one that has its own bits but for those in CHANGED, where it has VALUE's.
struct Other {
    unsigned changed, value;
    bool operator<(const Other &o) const { return std::tie(changed, value) < std::tie(o.changed, o.value); }
};

uint64_t addCapped(uint64_t x, uint64_t y) { return x > ~y ? ~0ull : x + y; }
uint64_t multiplyCapped(uint64_t x, uint64_t y) { return y && x > ~0ull / y ? ~0ull : x * y; }

struct Products {
    nir_builder b;
    nir_function_impl *impl;
    nir_def *lane;
    nir_cursor top;                                    // where the next number goes that is made once for the function
    std::map<Scalar, std::optional<Shape>> shapes;
    std::map<std::pair<uint64_t, uint64_t>, nir_def *> parts;                     // of an address, by the lane's bits
    std::map<Other, nir_def *> others;
    std::map<std::pair<nir_intrinsic_instr *, Other>, nir_def *> loads;

    explicit Products(nir_function_impl *impl) : b(nir_builder_at(nir_before_impl(impl))), impl(impl), lane(nir_load_subgroup_invocation(&b)), top(b.cursor) {}

    static bool common(nir_scalar s, nir_block *use) { return !nir_def_is_divergent_at_use_block(s.def, use); }
    static bool isLane(nir_scalar s) { return nir_scalar_is_intrinsic(s) && nir_scalar_intrinsic_op(s) == nir_intrinsic_load_subgroup_invocation; }
    // An operation that makes each number of its result from one number of each operand.
    static bool plain(nir_scalar s) {
        const auto &info = nir_op_infos[nir_scalar_alu_op(s)];
        bool each = !info.output_size && info.num_inputs <= 4;
        for (unsigned i = 0; i < info.num_inputs; ++i) each &= !info.input_sizes[i];
        return each;
    }

    static nir_const_value evaluate(nir_alu_instr *alu, nir_const_value *from) {
        const auto &info = nir_op_infos[alu->op];
        unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : alu->def.bit_size;
        nir_const_value *sources[4], made{};
        for (unsigned i = 0; i < info.num_inputs; ++i) {
            if (!bits && !nir_alu_type_get_type_size(info.input_types[i])) bits = alu->src[i].src.ssa->bit_size;
            sources[i] = &from[i];
        }
        nir_eval_const_opcode(alu->op, &made, nullptr, 1, bits ? bits : 32, sources, 0);
        return made;
    }

    // The bits that may be set.
    uint64_t possible(nir_scalar s, nir_block *use, unsigned depth = 0) {
        s = nir_scalar_chase_movs(s);
        const uint64_t all = maskOf(s.def->bit_size);
        if (nir_scalar_is_const(s)) return nir_scalar_as_uint(s);
        if (isLane(s)) return lanes - 1;
        if (nir_scalar_is_intrinsic(s) && nir_scalar_intrinsic_op(s) == nir_intrinsic_load_local_invocation_id) return mostThreads - 1;
        if (nir_scalar_is_intrinsic(s) && nir_scalar_intrinsic_op(s) == nir_intrinsic_as_uniform)
            return possible(nir_get_scalar(nir_def_as_intrinsic(s.def)->src[0].ssa, s.comp), use, depth + 1);
        if (!nir_scalar_is_alu(s) || depth > 8 || !plain(s)) return all;
        auto operand = [&](unsigned i) { return nir_scalar_chase_alu_src(s, i); };
        auto of = [&](unsigned i) { return possible(operand(i), use, depth + 1); };
        auto shift = [&]() -> std::optional<unsigned> {
            auto by = operand(1);
            if (!nir_scalar_is_const(by)) return {};
            return nir_scalar_as_uint(by) & (s.def->bit_size - 1);
        };
        switch (nir_scalar_alu_op(s)) {
        case nir_op_iand: return of(0) & of(1);
        case nir_op_ior: case nir_op_ixor: return of(0) | of(1);
        case nir_op_bcsel: return of(1) | of(2);
        case nir_op_u2u8: case nir_op_u2u16: case nir_op_u2u32: case nir_op_u2u64: return of(0) & all;
        case nir_op_b2i8: case nir_op_b2i16: case nir_op_b2i32: case nir_op_b2i64: return 1;
        case nir_op_ishl: if (auto n = shift()) return of(0) << *n & all; return all;
        case nir_op_ushr: if (auto n = shift()) return of(0) >> *n; return all;
        case nir_op_umod: if (auto by = operand(1); nir_scalar_is_const(by) && nir_scalar_as_uint(by)) return maskOf(util_last_bit64(nir_scalar_as_uint(by) - 1)); return all;
        default: return all;
        }
    }

    static bool fitsIn(const Shape &shape, uint64_t limit) {
        return addCapped(shape.most, *std::max_element(shape.of.begin(), shape.of.end())) <= limit && shape.most != ~0ull;
    }

    const std::optional<Shape> &shapeOf(nir_scalar s, nir_block *use) {
        s = nir_scalar_chase_movs(s);
        const Scalar key{s.def, s.comp, use};
        if (auto found = shapes.find(key); found != shapes.end()) return found->second;
        auto shape = findShape(s, use);
        if (shape) {
            const bool whole = shape->valid >= s.def->bit_size;
            const uint64_t all = maskOf(s.def->bit_size);
            uint64_t added = 0;
            for (auto &v : shape->of) added |= v &= all;
            const bool fits = fitsIn(*shape, all);
            shape->bits &= all;
            shape->most = std::min(shape->most, all);
            // Where nothing is carried, or not out of the number, nothing gets lost.
            shape->valid = whole && (fits || !(added & shape->bits)) ? 64 : std::min<unsigned>(shape->valid, s.def->bit_size);
        }
        return shapes[key] = shape;
    }

    std::optional<Shape> findShape(nir_scalar s, nir_block *use) {
        Shape made;
        if (nir_scalar_is_const(s)) {
            made.known = true;
            made.of.fill(nir_scalar_as_uint(s));
            return made;
        }
        if (common(s, use)) {
            made.bits = made.most = possible(s, use);
            return made;
        }
        if (isLane(s)) {
            made.known = true;
            for (unsigned i = 0; i < lanes; ++i) made.of[i] = i;
            return made;
        }
        if (!nir_scalar_is_alu(s) || !plain(s)) return {};
        auto *alu = nir_def_as_alu(s.def);
        const unsigned count = nir_op_infos[alu->op].num_inputs;
        std::array<nir_scalar, 4> operands;
        std::array<const Shape *, 4> x{};
        bool known = true;
        for (unsigned i = 0; i < count; ++i) {
            operands[i] = nir_scalar_chase_alu_src(s, i);
            auto &shape = shapeOf(operands[i], use);
            if (!shape) return {};
            x[i] = &*shape;
            known &= shape->known;
        }
        if (known) {
            made.known = true;
            for (unsigned l = 0; l < lanes; ++l) {
                nir_const_value from[4];
                for (unsigned i = 0; i < count; ++i) from[i] = nir_const_value_for_raw_uint(x[i]->of[l], operands[i].def->bit_size);
                made.of[l] = nir_const_value_as_uint(evaluate(alu, from), s.def->bit_size);
            }
            return made;
        }
        made.valid = 64;
        for (unsigned i = 0; i < count; ++i) if (!x[i]->known) made.valid = std::min(made.valid, x[i]->valid);
        // The bits of a sum of two, for the operations below that add.
        made.bits = !x[1] ? ~0ull : x[0]->bits & x[1]->bits ? ~0ull : x[0]->bits | x[1]->bits;
        made.most = ~0ull;
        auto each = [&](auto &&f) { for (unsigned l = 0; l < lanes; ++l) made.of[l] = f(l); return made; };
        switch (alu->op) {
        case nir_op_ior: case nir_op_ixor:
            if (possible(operands[0], use) & possible(operands[1], use)) return {};
            [[fallthrough]];
        case nir_op_iadd: made.most = addCapped(x[0]->most, x[1]->most); return each([&](unsigned l) { return x[0]->of[l] + x[1]->of[l]; });
        case nir_op_ushr: {
            if (!x[1]->known || !x[1]->same() || x[0]->valid < 64) return {};
            uint64_t added = 0;
            for (auto v : x[0]->of) added |= v;
            if (added & x[0]->bits) return {};
            const unsigned by = x[1]->of[0] & (s.def->bit_size - 1);
            made.bits = made.most = x[0]->bits >> by;
            return each([&](unsigned l) { return x[0]->of[l] >> by; });
        }
        case nir_op_iand:
            for (unsigned i = 0; i < 2; ++i) {
                if (!x[i]->known || !x[i]->same()) continue;
                const uint64_t mask = x[i]->of[0];
                uint64_t added = 0;
                for (auto v : x[!i]->of) added |= v;
                if (x[!i]->valid < 64) return {};
                if (!(mask & (mask + 1)) && fitsIn(*x[!i], mask)) return *x[!i];                       // it takes nothing away
                if (added & x[!i]->bits) return {};
                made.bits = made.most = x[!i]->bits & mask;
                return each([&](unsigned l) { return x[!i]->of[l] & mask; });
            }
            return {};
        case nir_op_isub:
            if (!x[1]->known) made.bits = ~0ull;
            return each([&](unsigned l) { return x[0]->of[l] - x[1]->of[l]; });
        case nir_op_ineg:
            made.bits = ~0ull;
            return each([&](unsigned l) { return -x[0]->of[l]; });
        case nir_op_imul:
            for (unsigned i = 0; i < 2; ++i)
                if (x[i]->known && x[i]->same()) {
                    const uint64_t by = x[i]->of[0];
                    made.bits = by & (by - 1) ? ~0ull : x[!i]->bits * by;
                    made.most = multiplyCapped(x[!i]->most, by);
                    return each([&](unsigned l) { return x[!i]->of[l] * by; });
                }
            return {};
        case nir_op_ishl:
            if (!x[1]->known || !x[1]->same()) return {};
            made.bits = x[0]->bits << (x[1]->of[0] & (s.def->bit_size - 1));
            made.most = multiplyCapped(x[0]->most, 1ull << (x[1]->of[0] & (s.def->bit_size - 1)));
            return each([&](unsigned l) { return x[0]->of[l] << (x[1]->of[0] & (s.def->bit_size - 1)); });
        case nir_op_i2i16: case nir_op_i2i32: case nir_op_i2i64:
            // A sign that is carried on is only known not to be there.
            if (s.def->bit_size > operands[0].def->bit_size) {
                uint64_t all = x[0]->bits;
                for (auto v : x[0]->of) all |= v;
                if (x[0]->valid == 64 && all >> (operands[0].def->bit_size - 1) & 1) made.valid = operands[0].def->bit_size;
            }
            [[fallthrough]];
        case nir_op_u2u16: case nir_op_u2u32: case nir_op_u2u64:
            made.bits = x[0]->bits;
            made.most = x[0]->most;
            return each([&](unsigned l) { return x[0]->of[l]; });
        default: return {};
        }
    }

    // How much each bit of the lane adds to a shape, where that is all there is to it.
    static std::optional<std::array<uint32_t, 5>> steps(const Shape &shape) {
        std::array<uint32_t, 5> made;
        for (unsigned i = 0; i < 5; ++i) made[i] = uint32_t(shape.of[1u << i] - shape.of[0]);
        for (unsigned l = 0; l < lanes; ++l)
            if (uint32_t(shape.of[l] - shape.of[0]) != sum(made, l)) return {};
        return made;
    }
    static uint32_t sum(const std::array<uint32_t, 5> &steps, unsigned lane) {
        uint32_t all = 0;
        for (unsigned i = 0; i < 5; ++i) if (lane >> i & 1) all += steps[i];
        return all;
    }

    // What the thread's own bits among CHANGED add, computed once for the function.
    nir_def *ownPart(const std::array<uint32_t, 5> &steps, unsigned changed) {
        nir_def *all = nullptr;
        b.cursor = top;
        for (unsigned i = 0; i < 5; ++i) {
            if (!(changed >> i & 1) || !steps[i]) continue;
            unsigned last = i;                         // neighbours that keep doubling make one field
            while (last + 1 < 5 && changed >> (last + 1) & 1 && steps[last + 1] == steps[last] * 2) ++last;
            const uint32_t field = maskOf(last + 1) & ~maskOf(i);
            auto &part = parts[{field, steps[i]}];
            if (!part) {
                part = nir_iand_imm(&b, lane, field);
                part = steps[i] & maskOf(i) ? nir_imul_imm(&b, nir_ushr_imm(&b, part, i), steps[i]) : nir_imul_imm(&b, part, steps[i] >> i);
            }
            all = all ? nir_iadd(&b, all, part) : part;
            i = last;
        }
        top = b.cursor;
        return all;
    }

    nir_def *otherLane(Other other) {
        auto &made = others[other];
        if (!made) {
            b.cursor = top;
            made = nir_ior_imm(&b, nir_iand_imm(&b, lane, (lanes - 1) & ~other.changed), other.value);
            top = b.cursor;
        }
        return made;
    }

    // Whether a value of another lane can be had by doing over what depends on the lane, and with how many operations at most.
    bool redoable(nir_scalar s, nir_block *use, int &budget, bool memory) {
        s = nir_scalar_chase_movs(s);
        if (nir_scalar_is_const(s) || common(s, use) || isLane(s)) return true;
        if (nir_scalar_is_intrinsic(s)) return memory && readable(nir_def_as_intrinsic(s.def), use);
        if (!nir_scalar_is_alu(s) || --budget < 0) return false;
        auto *alu = nir_def_as_alu(s.def);
        const auto &info = nir_op_infos[alu->op];
        if (info.num_inputs > 4) return false;
        for (unsigned i = 0; i < info.num_inputs; ++i)
            for (unsigned c = 0; c < std::max<unsigned>(info.input_sizes[i], 1); ++c)
                if (!redoable(nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[info.input_sizes[i] ? c : info.output_size ? c : s.comp]), use, budget, memory)) return false;
        return info.output_size == 0 || std::all_of(info.input_sizes, info.input_sizes + info.num_inputs, [](unsigned n) { return n; });
    }

    // At the builder's cursor.
    nir_def *redo(nir_scalar s, nir_block *use, Other other) {
        s = nir_scalar_chase_movs(s);
        if (nir_scalar_is_const(s) || common(s, use)) return nir_mov_scalar(&b, s);
        if (isLane(s)) return otherLane(s, other);
        if (nir_scalar_is_intrinsic(s)) {
            const auto cursor = b.cursor;
            nir_def *read = load(nir_def_as_intrinsic(s.def), other);
            b.cursor = cursor;
            return nir_channel(&b, read, s.comp);
        }
        auto *alu = nir_def_as_alu(s.def);
        const auto &info = nir_op_infos[alu->op];
        nir_def *sources[4]{};
        for (unsigned i = 0; i < info.num_inputs; ++i) {
            nir_def *numbers[NIR_MAX_VEC_COMPONENTS];
            const unsigned size = info.input_sizes[i];
            for (unsigned c = 0; c < std::max(size, 1u); ++c) numbers[c] = redo(nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[size ? c : s.comp]), use, other);
            sources[i] = size ? nir_vec(&b, numbers, size) : numbers[0];
        }
        const auto before = b.fp_math_ctrl;
        b.fp_math_ctrl = alu->fp_math_ctrl;
        nir_def *made = nir_build_alu(&b, alu->op, sources[0], sources[1], sources[2], sources[3]);
        b.fp_math_ctrl = before;
        return info.output_size ? nir_channel(&b, made, s.comp) : made;
    }
    nir_def *otherLane(nir_scalar s, Other other) {
        const auto cursor = b.cursor;
        nir_def *made = otherLane(other);
        b.cursor = cursor;
        return nir_u2uN(&b, made, s.def->bit_size);
    }

    // All threads that need the value have to have passed the load in the same turn of every loop.
    static bool sameTurn(nir_block *load, nir_block *use) {
        for (nir_cf_node *n = load->cf_node.parent; n; n = n->parent) {
            if (n->type != nir_cf_node_loop) continue;
            nir_cf_node *around = use->cf_node.parent;
            while (around && around != n) around = around->parent;
            return around;
        }
        return true;
    }

    static constexpr int mostForAddress = 10, mostForValue = 6;

    bool readable(nir_intrinsic_instr *i, nir_block *use) {
        if (i->intrinsic != nir_intrinsic_load_shared || nir_intrinsic_access(i) & ACCESS_VOLATILE || !sameTurn(i->instr.block, use)) return false;
        const auto address = nir_get_scalar(i->src[0].ssa, 0);
        if (auto &shape = shapeOf(address, i->instr.block); shape && shape->valid >= 32 && steps(*shape)) return true;
        int budget = mostForAddress;
        return redoable(address, i->instr.block, budget, false);
    }

    // What is left of an address without the constants, which are added to CONSTANT.
    static nir_scalar withoutConstants(nir_scalar address, uint32_t &constant) {
        auto rest = nir_scalar_chase_movs(address);
        while (nir_scalar_is_alu(rest) && nir_scalar_alu_op(rest) == nir_op_iadd) {
            auto x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(rest, 0)), y = nir_scalar_chase_movs(nir_scalar_chase_alu_src(rest, 1));
            if (nir_scalar_is_const(x)) std::swap(x, y);
            if (!nir_scalar_is_const(y)) break;
            constant += nir_scalar_as_uint(y);
            rest = x;
        }
        return rest;
    }

    nir_def *load(nir_intrinsic_instr *i, Other other) {
        auto &made = loads[{i, other}];
        if (made) return made;
        const auto address = nir_get_scalar(i->src[0].ssa, 0);
        nir_def *at;
        std::optional<std::array<uint32_t, 5>> by;
        if (auto &shape = shapeOf(address, i->instr.block); shape && shape->valid >= 32) by = steps(*shape);
        if (by) {
            // Constants last, for loads that differ in nothing else to be one, or at least share the rest.
            uint32_t constant = sum(*by, other.value);
            const auto rest = withoutConstants(address, constant);
            nir_def *own = ownPart(*by, other.changed);
            b.cursor = nir_before_instr(&i->instr);
            at = nir_mov_scalar(&b, rest);
            if (own) at = nir_isub(&b, at, own);
            at = nir_iadd_imm(&b, at, constant);
        } else {
            b.cursor = nir_before_instr(&i->instr);
            at = redo(address, i->instr.block, other);
        }
        auto *copy = nir_instr_as_intrinsic(nir_instr_clone(b.shader, &i->instr));
        copy->src[0] = nir_src_for_ssa(at);
        nir_builder_instr_insert(&b, &copy->instr);
        return made = &copy->def;
    }

    // What another lane holds costs the more to read, the more lines of threadgroup memory the lanes of a wave reach for: measured on an
    // Adreno 840, in tenths of what one word takes from up to four lines. A word from another thread takes a shuffle.
    // What is read from the buffer that it was copied from, see tiles.h, comes from a cache, wherever it is.
    static constexpr unsigned lineBytes = 64, shuffleCost = 11, sourceCost = 9;
    static unsigned readCost(unsigned words, unsigned lines) { return std::max(words > 2 ? 20u : words > 1 ? 14u : 10u, lines * 10 / 4); }

    struct Reads {
        // The bytes that are read behind each address that the lanes have in common, by what they add to it themselves.
        std::map<std::tuple<nir_def *, unsigned, std::array<uint32_t, 5>, bool>, std::vector<std::pair<uint32_t, uint32_t>>> from;
        bool open = false;                             // some address is not known well enough
    };

    void gather(nir_scalar s, nir_block *use, Other other, Reads &reads) {
        s = nir_scalar_chase_movs(s);
        if (nir_scalar_is_const(s) || common(s, use) || isLane(s)) return;
        if (nir_scalar_is_intrinsic(s)) {
            auto *i = nir_def_as_intrinsic(s.def);
            const auto address = nir_get_scalar(i->src[0].ssa, 0);
            auto &shape = shapeOf(address, i->instr.block);
            const auto by = shape && shape->valid >= 32 ? steps(*shape) : std::nullopt;
            if (!by) { reads.open = true; return; }
            uint32_t constant = nir_intrinsic_base(i) + sum(*by, other.value) + s.comp * s.def->bit_size / 8;
            const auto rest = withoutConstants(address, constant);
            auto own = *by;
            for (unsigned bit = 0; bit < 5; ++bit) if (other.changed >> bit & 1) own[bit] = 0;
            reads.from[{rest.def, rest.comp, own, tileOf(nir_intrinsic_access(i)) != 0}].push_back({constant, constant + s.def->bit_size / 8});
            return;
        }
        auto *alu = nir_def_as_alu(s.def);
        const auto &info = nir_op_infos[alu->op];
        for (unsigned i = 0; i < info.num_inputs; ++i)
            for (unsigned c = 0; c < std::max<unsigned>(info.input_sizes[i], 1); ++c)
                gather(nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[info.input_sizes[i] ? c : s.comp]), use, other, reads);
    }

    static unsigned costOf(Reads &reads) {
        unsigned all = 0;
        for (auto &[key, bytes] : reads.from) {
            std::array<uint32_t, lanes> line;
            for (unsigned l = 0; l < lanes; ++l) line[l] = sum(std::get<2>(key), l) / lineBytes;
            std::sort(line.begin(), line.end());
            const unsigned lines = std::unique(line.begin(), line.end()) - line.begin();
            std::sort(bytes.begin(), bytes.end());
            for (size_t n = 0; n < bytes.size();) {    // what lies within four words is one read
                const uint32_t start = bytes[n].first;
                uint32_t end = start;
                for (; n < bytes.size() && bytes[n].second - start <= 16; ++n) end = std::max(end, bytes[n].second);
                all += std::get<3>(key) ? sourceCost : readCost(DIV_ROUND_UP(end - start, 4), lines);
            }
        }
        return all;
    }

    // The two numbers of a factor that another lane holds, if they can be read, and at no more than it costs to have them handed over.
    using Source = std::optional<std::array<nir_scalar, 2>>;
    template <class Lane> Source source(nir_def *factor, nir_block *use, unsigned changed, unsigned count, Lane &&laneOf) {
        std::array<nir_scalar, 2> both{nir_scalar_chase_movs(nir_get_scalar(factor, 0)), nir_scalar_chase_movs(nir_get_scalar(factor, 1))};
        for (auto &s : both) {
            int budget = mostForValue;
            if (!redoable(s, use, budget, true)) return {};
        }
        Reads reads;
        for (unsigned n = 0; n < count; ++n) for (auto &s : both) gather(s, use, {changed, laneOf(n)}, reads);
        if (reads.open || costOf(reads) > count * factor->bit_size / 16 * shuffleCost) return {};
        return Source(both);
    }

    // Pairs of halves travel as one word.
    nir_def *shuffled(nir_def *factor, const std::function<nir_def *(nir_def *)> &shuffle) {
        if (factor->bit_size != 16) return shuffle(factor);
        return nir_unpack_32_2x16(&b, shuffle(nir_pack_32_2x16(&b, factor)));
    }

    // Changing one bit of k changes one of the lane, whatever the lane, so the threads can exchange both factors by exclusive ors, with
    // k = row ^ j for the j-th of the second. That is what is left when neither can be read.
    nir_def *exchange(nir_def *x, nir_def *y, nir_def *sum) {
        nir_def *pairs[4];
        nir_def *row = nir_ior(&b, nir_iand_imm(&b, nir_ushr_imm(&b, lane, 2), 4), nir_iand_imm(&b, nir_ushr_imm(&b, lane, 1), 3));
        nir_def *pair = nir_ior(&b, nir_iand_imm(&b, nir_ushr_imm(&b, lane, 2), 2), nir_iand_imm(&b, lane, 1));
        const bool packed = x->bit_size == 16;
        if (packed) {                                  // put the two columns in the order of their use before
            auto *reverse = nir_vec2(&b, nir_channel(&b, x, 1), nir_channel(&b, x, 0));
            x = nir_pack_32_2x16(&b, nir_bcsel(&b, nir_test_mask(&b, row, 1), reverse, x));
        }
        for (unsigned i = 0; i < 4; ++i) pairs[i] = i ? nir_shuffle_xor(&b, x, nir_imm_int(&b, laneOfPair(i))) : x;        // the columns of pair ^ i
        nir_def *from = nir_ixor(&b, pair, nir_ushr_imm(&b, row, 1));
        for (unsigned bit = 1; bit < 4; bit <<= 1) {
            nir_def *swapped = nir_test_mask(&b, from, bit), *was[4];
            std::copy(pairs, pairs + 4, was);
            for (unsigned i = 0; i < 4; ++i) pairs[i] = nir_bcsel(&b, swapped, was[i ^ bit], was[i]);
        }
        if (packed) for (auto &item : pairs) item = nir_unpack_32_2x16(&b, item);
        nir_def *odd = packed ? nullptr : nir_test_mask(&b, row, 1);
        for (unsigned j = 0; j < 8; ++j) {
            nir_def *factor = packed ? nir_channel(&b, pairs[j >> 1], j & 1) :
                              nir_bcsel(&b, odd, nir_channel(&b, pairs[j >> 1], ~j & 1), nir_channel(&b, pairs[j >> 1], j & 1));
            nir_def *other = j ? shuffled(y, [&](nir_def *v) { return nir_shuffle_xor(&b, v, nir_imm_int(&b, laneOfRow(j))); }) : y;
            sum = nir_fadd(&b, nir_fmul(&b, nir_replicate(&b, factor, 2), other), sum);
        }
        return sum;
    }

    // The sum of x[row][k] * y[k][column] over k.
    void expand(nir_intrinsic_instr *i, const Source &readX, const Source &readY) {
        auto *use = i->instr.block;
        nir_def *sum = i->src[0].ssa, *x = i->src[1].ssa, *y = i->src[2].ssa;
        auto fetch = [&](nir_def *factor, const Source &from, Other other) {
            if (!from) {
                nir_def *there = otherLane(other);
                b.cursor = nir_before_instr(&i->instr);
                return shuffled(factor, [&](nir_def *v) { return nir_shuffle(&b, v, there); });
            }
            b.cursor = nir_before_instr(&i->instr);
            nir_def *first = redo((*from)[0], use, other), *second = redo((*from)[1], use, other);
            return nir_vec2(&b, first, second);
        };
        b.fp_math_ctrl = nir_intrinsic_systolic_depth(i);
        if (!readX && !readY) {
            b.cursor = nir_before_instr(&i->instr);
            sum = exchange(x, y, sum);
        } else {
            nir_def *pairs[4], *rows[8];
            for (unsigned p = 0; p < 4; ++p) pairs[p] = fetch(x, readX, {pairBits, laneOfPair(p)});
            for (unsigned k = 0; k < 8; ++k) rows[k] = fetch(y, readY, {rowBits, laneOfRow(k)});
            b.cursor = nir_before_instr(&i->instr);
            for (unsigned k = 0; k < 8; ++k) sum = nir_fadd(&b, nir_fmul(&b, nir_replicate(&b, nir_channel(&b, pairs[k >> 1], k & 1), 2), rows[k]), sum);
        }
        nir_def_replace(&i->def, sum);
    }
};

}  // namespace

void multiplyMatrices(nir_shader *shader) {
    auto each = [&](nir_function_impl *impl, nir_intrinsic_op op) {
        std::vector<nir_intrinsic_instr *> all;
        nir_foreach_block(block, impl)
            nir_foreach_instr(instruction, block)
                if (instruction->type == nir_instr_type_intrinsic && nir_instr_as_intrinsic(instruction)->intrinsic == op) all.push_back(nir_instr_as_intrinsic(instruction));
        return all;
    };
    bool any = false;
    nir_foreach_function_impl(impl, shader) any |= !each(impl, nir_intrinsic_dpas_intel).empty();
    if (any) {
        unrollLoops(shader);                           // products of large matrices go over arrays of small ones, which hide where these are from
        nir_divergence_analysis(shader);
    }
    nir_foreach_function_impl(impl, shader) {
        if (any) {
            shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;                                  // the lanes are counted on, see orderThreads
            const auto products = each(impl, nir_intrinsic_dpas_intel);
            Products state(impl);
            // Before anything changes, for the analysis does not know what is new.
            std::vector<std::array<Products::Source, 2>> sources;
            for (auto *i : products) {
                // Direct reads sum in increasing k. Preserve the original row XOR k order
                // whenever AIR disallows reassociation or other arithmetic transforms.
                if (nir_intrinsic_systolic_depth(i) & (nir_fp_no_reassoc | nir_fp_no_transform)) {
                    sources.emplace_back();
                } else {
                    sources.push_back({state.source(i->src[1].ssa, i->instr.block, pairBits, 4, laneOfPair),
                                       state.source(i->src[2].ssa, i->instr.block, rowBits, 8, laneOfRow)});
                }
            }
            for (size_t n = 0; n < products.size(); ++n) state.expand(products[n], sources[n][0], sources[n][1]);
        }
        // They have told what they had to.
        for (auto *i : each(impl, nir_intrinsic_as_uniform)) nir_def_replace(&i->def, i->src[0].ssa);
        nir_progress(true, impl, nir_metadata_none);
    }
    if (any) NIR_PASS(_, shader, nir_opt_dce);
}

}  // namespace compiler
