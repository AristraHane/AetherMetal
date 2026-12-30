// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "tiled_products.h"

#include "trial.h"

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/Transforms/Utils/Local.h>

#include <array>
#include <cmath>
#include <optional>
#include <set>

namespace compiler {
namespace {

using namespace trial;

constexpr unsigned lanes = 32, mostSimdgroups = 8;
constexpr llvm::StringRef copies = "air.simdgroup_async_copy_2d.p3i8.p1i8";

// Numbers of a buffer, by row and by column; outside of what there is of it, zero.
struct Factor {
    llvm::Value *from = nullptr, *pitch = nullptr, *extent = nullptr;        // columns and rows
    uint64_t rows = 0;                                 // of a tile
    llvm::Type *type = nullptr;
};

struct Product {
    llvm::Argument *group = nullptr, *groups = nullptr, *simdgroup = nullptr, *lane = nullptr;
    std::array<Factor, 2> factors;                     // the first decides the column of the result, the second the row
    llvm::Value *to = nullptr, *pitch = nullptr;
    llvm::Type *type = nullptr, *result = nullptr;     // that it is added up in, and that is written
    unsigned simdgroups = 0;                           // of a group, at least
    bool sixteens = false;                             // only whole sixteens of columns
    std::optional<bool> all;                           // whether it writes zeros where there is nothing
};

// Whether all threads of a group have the same at the start.
bool common(const llvm::Value *v, const Product &p) {
    if (auto *argument = dyn_cast<llvm::Argument>(v)) return argument == p.group || argument == p.groups || argument->getType()->isPointerTy();
    if (isa<llvm::Constant>(v)) return true;
    auto *i = dyn_cast<llvm::Instruction>(v);
    if (!i) return false;
    if (auto *load = dyn_cast<llvm::LoadInst>(i)) return load->getPointerAddressSpace() == 2 && common(load->getPointerOperand(), p);
    if (auto *call = dyn_cast<llvm::CallInst>(i)) return builtinOf(call) == "air.min.u.i32" && common(call->getArgOperand(0), p) && common(call->getArgOperand(1), p);
    if (!isa<llvm::BinaryOperator>(i) && !isa<llvm::CastInst>(i) && !isa<llvm::GetElementPtrInst>(i) && !isa<llvm::ExtractElementInst>(i) && !isa<llvm::InsertElementInst>(i)) return false;
    return std::ranges::all_of(i->operands(), [&](auto &o) { return common(o, p); });
}

// The one number of a table that V depends on.
const llvm::LoadInst *sourceOf(const llvm::Value *v) {
    const llvm::LoadInst *source = nullptr;
    llvm::SmallVector<const llvm::Value *, 8> open{v};
    while (!open.empty()) {
        auto *i = dyn_cast<llvm::Instruction>(open.pop_back_val());
        if (!i) continue;
        if (auto *load = dyn_cast<llvm::LoadInst>(i)) { need(!source || source == load); source = load; }
        else for (auto &operand : i->operands()) open.push_back(operand);
    }
    need(source && source->getType()->isIntegerTy(32));
    return source;
}
const llvm::Value *elementOf(const llvm::Value *vector, uint64_t n) {
    for (auto *insert = dyn_cast<llvm::InsertElementInst>(vector); insert; insert = dyn_cast<llvm::InsertElementInst>(insert->getOperand(0))) {
        auto *at = dyn_cast<llvm::ConstantInt>(insert->getOperand(2));
        need(at);
        if (at->getZExtValue() == n) return insert->getOperand(1);
    }
    throw Unfit();
}

Product find(const EntryPoint &entry) {
    auto &function = *entry.function;
    Product p;
    for (auto &input : entry.inputs) {
        const auto kind = input.kind();
        if (kind == "threadgroup_position_in_grid") p.group = input.argument;
        if (kind == "threadgroups_per_grid") p.groups = input.argument;
        if (kind == "simdgroup_index_in_threadgroup") p.simdgroup = input.argument;
        if (kind == "thread_index_in_simdgroup") p.lane = input.argument;
    }
    need(p.group && p.simdgroup && p.lane && p.simdgroup->getType()->isIntegerTy() && p.lane->getType()->isIntegerTy());
    unsigned found = 0;
    for (auto &i : llvm::instructions(function)) {
        if (multiplies(i)) {
            auto *vector = dyn_cast<llvm::FixedVectorType>(i.getType());
            need(vector && vector->getNumElements() == 64 && (vector->getElementType()->isFloatTy() || vector->getElementType()->isHalfTy()) && (!p.type || p.type == vector->getElementType()));
            p.type = vector->getElementType();
        }
        if (auto *call = dyn_cast<llvm::CallInst>(&i); call && builtinOf(call).starts_with(copies) && found < 2) {
            auto &factor = p.factors[found++];
            auto *size = dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
            auto *tile = dyn_cast<llvm::Constant>(call->getArgOperand(5));
            need(size && tile && (size->getZExtValue() == 2 || size->getZExtValue() == 4));
            auto *rows = dyn_cast_or_null<llvm::ConstantInt>(tile->getAggregateElement(1u));
            need(rows);
            factor = {call->getArgOperand(6), call->getArgOperand(7), call->getArgOperand(9), rows->getZExtValue(),
                      size->getZExtValue() == 2 ? llvm::Type::getHalfTy(function.getContext()) : llvm::Type::getFloatTy(function.getContext())};
            need(factor.rows >= 8 && factor.rows <= 256 && std::has_single_bit(factor.rows));
            for (auto *v : {factor.from, factor.pitch, factor.extent}) need(common(v, p));
        }
        auto *store = dyn_cast<llvm::StoreInst>(&i);
        if (!store || store->getPointerAddressSpace() != 1 || p.pitch) continue;
        p.result = store->getValueOperand()->getType()->getScalarType();
        need(p.result->isFloatTy() || p.result->isHalfTy());
        // The place is a step from one that all threads know, or several. One of them is over rows.
        auto *at = store->getPointerOperand();
        while (!common(at, p)) {
            auto *gep = dyn_cast<llvm::GetElementPtrInst>(at);
            need(gep && gep->getNumIndices() == 1);
            auto *index = gep->getOperand(1);
            if (auto *wide = dyn_cast<llvm::ZExtInst>(index)) index = wide->getOperand(0);
            if (auto *times = dyn_cast<llvm::BinaryOperator>(index); times && times->getOpcode() == llvm::Instruction::Mul)
                for (unsigned n : {0u, 1u}) if (common(times->getOperand(n), p)) { need(!p.pitch || p.pitch == times->getOperand(n)); p.pitch = times->getOperand(n); }
            at = gep->getPointerOperand();
        }
        need(p.pitch);
        p.to = at;
    }
    need(p.type && found == 2 && p.to);
    return p;
}

// The function with matrices at random, of which this group has the first or the last tile of a row and a column.
struct Trial {
    const llvm::Function &function;
    Product &p;
    World world;
    std::array<std::array<uint64_t, 2>, 2> extents;
    std::array<uint64_t, 2> from, pitch;
    uint64_t to, toPitch, size;
    std::map<uint64_t, Cell> written;

    bool last = false;                                 // no more columns of the result after these
    std::vector<Run> threads;

    Trial(const llvm::Function &function, Product &p, uint64_t seed, unsigned count) : function(function), p(p), world{function.getDataLayout(), scramble(seed), 1000} {
        auto random = [&, n = uint64_t()](uint64_t below) mutable { return scramble(seed * 64 + ++n) % below; };
        const uint64_t columns = p.factors[0].rows, rows = p.factors[1].rows;
        std::array<uint64_t, 3> group{}, groups{1, 1, 1};
        // How much there is: a last tile in part, or whole ones.
        std::array<uint64_t, 2> all;
        for (unsigned n : {0u, 1u}) {
            const uint64_t tile = n ? rows : columns;
            groups[n] = 1 + random(3);
            all[n] = (groups[n] - 1) * tile + (seed % 3 == 1 ? tile : 1 + random(seed & 1 && !n ? tile / 2 : tile));
            group[n] = seed % 3 ? random(groups[n]) : groups[n] - 1;
        }
        groups[2] = 1 + (group[2] = random(3));
        last = group[0] == groups[0] - 1;
        auto set = [&](const llvm::Value *from, uint64_t value) {
            llvm::APInt offset(64, 0);
            auto *base = dyn_cast<llvm::Argument>(sourceOf(from)->getPointerOperand()->stripAndAccumulateConstantOffsets(world.layout, offset, true));
            need(base);
            world.set[placeOf(base) + offset.getZExtValue()] = value;
        };
        set(elementOf(p.factors[0].extent, 0), count);
        for (unsigned n : {0u, 1u}) set(elementOf(p.factors[n].extent, 1), all[n]);

        threads.reserve(p.simdgroups * lanes);
        for (unsigned n = 0; n < p.simdgroups * lanes; ++n) {
            auto &run = threads.emplace_back(world, function);
            run.first = n % lanes == 0;
            for (auto &argument : function.args()) {
                if (argument.getType()->isPointerTy()) continue;
                auto &x = run.values[&argument];
                if (&argument == p.group || &argument == p.groups) { need(Run::widthOf(argument.getType()) == 3); for (unsigned i = 0; i < 3; ++i) x.push_back({(&argument == p.group ? group : groups)[i], 0, true}); }
                else if (&argument == p.simdgroup) x.push_back({n / lanes, 0, true});
                else if (&argument == p.lane) x.push_back({n % lanes, 0, true});
                else x.resize(Run::widthOf(argument.getType()));             // unknown
            }
        }

        Run start = threads[0];
        auto integer = [&](llvm::Value *v, unsigned n = 0) { const Number x = start.find(v); need(x[n].known); return x[n].bits; };
        for (unsigned n : {0u, 1u}) {
            auto &factor = p.factors[n];
            from[n] = integer(factor.from); pitch[n] = integer(factor.pitch); extents[n] = {integer(factor.extent), integer(factor.extent, 1)};
            need(pitch[n] >= extents[n][0]);
        }
        need(extents[0][0] == count && extents[1][0] == count);
        to = integer(p.to); toPitch = integer(p.pitch);
        size = world.layout.getTypeStoreSize(p.result);
        need(toPitch >= columns);
    }

    void run() {
        std::array<bool, mostSimdgroups> ended{};
        std::fill(ended.begin() + p.simdgroups, ended.end(), true);
        while (!std::ranges::all_of(ended, std::identity())) for (unsigned s = 0; s < p.simdgroups; ++s) {
            while (!ended[s]) {                        // to the next barrier
                const llvm::Instruction *at = nullptr;
                for (unsigned n = 0; n < lanes; ++n) { auto *i = threads[s * lanes + n].next(); need(!n || i == at); at = i; }
                if (!at) ended[s] = true;
                if (!at || waits(*at)) break;
                multiply(cast<llvm::CallInst>(*at), &threads[s * lanes]);
            }
        }
        for (auto &thread : threads) {
            need(!thread.writes || thread.writes == p.result);
            for (auto &[place, value] : thread.written) { need(value.known && !written.contains(place)); written[place] = value; }
        }
    }
    static void multiply(const llvm::CallInst &call, Run *threads) {
        std::array<double, 64> x, y;
        for (unsigned n = 0; n < lanes; ++n) for (unsigned e : {0u, 1u}) {
            const Cell a = threads[n].of(call.getArgOperand(0))[e], b = threads[n].of(call.getArgOperand(1))[e];
            need(a.known && b.known);
            const unsigned at = rowOf(n) * 8 + pairOf(n) * 2 + e;
            x[at] = a.number, y[at] = b.number;
        }
        for (unsigned n = 0; n < lanes; ++n) {
            Number sum = threads[n].of(call.getArgOperand(2));
            for (unsigned e : {0u, 1u}) { need(sum[e].known); for (unsigned k = 0; k < 8; ++k) sum[e].number += x[rowOf(n) * 8 + k] * y[k * 8 + pairOf(n) * 2 + e]; }
            threads[n].values[&call] = sum;
        }
    }

    // Whether that is the product, with the factors as they are or the other way around.
    bool is(bool turned, bool sixteens, std::optional<bool> &all) const {
        std::array<unsigned, 2> which{turned, !turned};
        const uint64_t columns = p.factors[which[0]].rows, rows = p.factors[which[1]].rows, count = sixteens ? extents[0][0] & ~15 : extents[0][0];
        size_t seen = 0;
        for (uint64_t y = 0; y < rows; ++y) for (uint64_t x = 0; x < columns; ++x) {
            const bool there = x < extents[which[0]][1] && y < extents[which[1]][1];
            auto found = written.find(to + (y * toPitch + x) * size);
            if (found == written.end()) { if (there || all == true) return false; all = false; continue; }
            if (!there) { if (all == false) return false; all = true; }
            ++seen;
            double sum = 0;
            if (there) for (uint64_t k = 0; k < count; ++k)
                sum += world.at(from[which[0]] + (x * pitch[which[0]] + k) * world.layout.getTypeStoreSize(p.factors[which[0]].type), p.factors[which[0]].type).number *
                       world.at(from[which[1]] + (y * pitch[which[1]] + k) * world.layout.getTypeStoreSize(p.factors[which[1]].type), p.factors[which[1]].type).number;
            // Some functions leave out what is behind the first columns of the last tile. They are for matrices that have none there, and may do as
            // they like with others.
            if (std::abs(sum - found->second.number) > 1e-9 && !(last && x >= columns / 4 && !found->second.number)) return false;
        }
        return seen == written.size();
    }
};

bool confirm(const EntryPoint &entry, Product &p, unsigned simdgroups) {
    static constexpr unsigned counts[] = {23, 16, 5, 41};
    p.simdgroups = simdgroups;
    std::array<bool, 4> fits{true, true, true, true};
    std::array<std::optional<bool>, 4> all;
    for (unsigned n = 0; n < 4; ++n) {
        Trial trial(*entry.function, p, n * 6 + n, counts[n]);
        trial.run();
        for (unsigned way = 0; way < 4; ++way) fits[way] = fits[way] && trial.is(way & 1, way & 2, all[way]);
        if (std::ranges::none_of(fits, std::identity())) return false;
    }
    const auto way = unsigned(std::ranges::find(fits, true) - fits.begin());
    if (std::ranges::count(fits, true) != 1 || !all[way].has_value()) return false;
    if (way & 1) std::swap(p.factors[0], p.factors[1]);
    p.sixteens = way & 2;
    p.all = all[way];
    return true;
}

// ---- The new way

void replace(llvm::Function &function, const Product &p) {
    auto &context = function.getContext();
    auto &layout = function.getDataLayout();
    auto *old = &function.getEntryBlock();
    auto block = [&](const char *name) { return llvm::BasicBlock::Create(context, name, &function, old); };
    auto *entry = block("product"), *ahead = block("product.ahead"), *fours = block("product.fours"), *between = block("product.between"), *ones = block("product.ones"), *done = block("product.done"),
         *whole = block("product.whole"), *part = block("product.part"), *end = block("product.end");
    llvm::IRBuilder<> b(entry);
    llvm::FastMathFlags fast;
    fast.setFast();
    b.setFastMathFlags(fast);
    llvm::DenseMap<llvm::Value *, llvm::Value *> made;
    auto copy = [&](auto &self, llvm::Value *v) -> llvm::Value * {
        auto *i = dyn_cast<llvm::Instruction>(v);
        if (!i) return v;
        if (auto found = made.find(v); found != made.end()) return found->second;
        auto *clone = i->clone();
        for (auto &operand : clone->operands()) operand.set(self(self, operand));
        b.Insert(clone);
        return made[v] = clone;
    };
    auto *word = b.getInt32Ty(), *wide = b.getInt64Ty();
    const uint64_t columns = p.factors[0].rows, rows = p.factors[1].rows, each = columns * rows / (p.simdgroups * lanes);
    // What a thread makes: as many columns as rows, or twice as many.
    const uint64_t w = std::min(columns, uint64_t(1) << (std::bit_width(each)) / 2), h = each / w;
    std::array<llvm::Value *, 2> from, pitch, extent;
    llvm::Value *count = nullptr;
    for (unsigned n : {0u, 1u}) {
        from[n] = copy(copy, p.factors[n].from);
        pitch[n] = b.CreateTrunc(copy(copy, p.factors[n].pitch), word);
        auto *both = copy(copy, p.factors[n].extent);
        extent[n] = b.CreateTrunc(b.CreateExtractElement(both, 1), word);
        if (!n) count = b.CreateTrunc(b.CreateExtractElement(both, uint64_t(0)), word);
    }
    if (p.sixteens) count = b.CreateAnd(count, ~15u);
    auto *to = copy(copy, p.to), *toPitch = copy(copy, p.pitch);
    auto *thread = b.CreateAdd(b.CreateShl(b.CreateZExt(p.simdgroup, word), 5), b.CreateZExt(p.lane, word));
    auto *left = b.CreateMul(b.CreateURem(thread, b.getInt32(uint32_t(columns / w))), b.getInt32(uint32_t(w))), *top = b.CreateMul(b.CreateUDiv(thread, b.getInt32(uint32_t(columns / w))), b.getInt32(uint32_t(h)));
    auto *any = b.CreateAnd(b.CreateICmpULT(left, extent[0]), b.CreateICmpULT(top, extent[1]));
    const std::array<uint64_t, 2> sizes{w, h};
    std::array<std::vector<llvm::Value *>, 2> there;
    for (unsigned n : {0u, 1u}) for (uint64_t i = 0; i < sizes[n]; ++i) there[n].push_back(b.CreateICmpULT(b.CreateAdd(n ? top : left, b.getInt32(uint32_t(i))), extent[n]));
    std::vector<llvm::Value *> zero(w * h, llvm::ConstantFP::get(p.type, 0));
    auto *fourth = b.CreateAnd(count, ~3u);
    b.CreateCondBr(any, ahead, done);

    // A row that is not there: the first of the block, which is.
    b.SetInsertPoint(ahead);
    std::array<std::vector<llvm::Value *>, 2> starts;
    for (unsigned n : {0u, 1u}) for (uint64_t i = 0; i < sizes[n]; ++i) {
        auto *first = n ? top : left;
        starts[n].push_back(b.CreateMul(b.CreateSelect(there[n][i], b.CreateAdd(first, b.getInt32(uint32_t(i))), first), pitch[n]));
    }
    b.CreateCondBr(b.CreateICmpNE(fourth, b.getInt32(0)), fours, between);

    auto loop = [&](llvm::BasicBlock *body, llvm::BasicBlock *before, llvm::BasicBlock *after, const std::vector<llvm::Value *> &sums, llvm::Value *start, llvm::Value *stop, unsigned step) {
        b.SetInsertPoint(body);
        auto *k = b.CreatePHI(word, 2);
        k->addIncoming(start, before);
        std::vector<llvm::PHINode *> had;
        for (auto *sum : sums) { had.push_back(b.CreatePHI(p.type, 2)); had.back()->addIncoming(sum, before); }
        auto read = [&](unsigned n, uint64_t i) {
            auto *type = p.factors[n].type;
            auto *vector = llvm::FixedVectorType::get(type, step);
            llvm::Value *v = b.CreateAlignedLoad(vector, b.CreateGEP(type, from[n], b.CreateZExt(b.CreateAdd(starts[n][i], k), wide)), llvm::Align(layout.getTypeStoreSize(type)));
            return b.CreateFPCast(v, llvm::FixedVectorType::get(p.type, step));
        };
        std::vector<llvm::Value *> columnsOf, sum(had.begin(), had.end());
        for (uint64_t x = 0; x < w; ++x) columnsOf.push_back(read(0, x));
        for (uint64_t y = 0; y < h; ++y) {
            auto *row = read(1, y);
            for (uint64_t x = 0; x < w; ++x) for (unsigned e = 0; e < step; ++e)
                sum[y * w + x] = b.CreateFAdd(sum[y * w + x], b.CreateFMul(b.CreateExtractElement(row, e), b.CreateExtractElement(columnsOf[x], e)));
        }
        auto *next = b.CreateAdd(k, b.getInt32(step));
        k->addIncoming(next, body);
        for (size_t n = 0; n < sum.size(); ++n) had[n]->addIncoming(sum[n], body);
        b.CreateCondBr(b.CreateICmpULT(next, stop), body, after);
        return sum;
    };
    auto joined = [&](llvm::BasicBlock *in, llvm::ArrayRef<std::pair<const std::vector<llvm::Value *> *, llvm::BasicBlock *>> ways) {
        b.SetInsertPoint(in);
        std::vector<llvm::Value *> r;
        for (size_t n = 0; n < zero.size(); ++n) { auto *phi = b.CreatePHI(p.type, unsigned(ways.size())); for (auto &[sums, block] : ways) phi->addIncoming((*sums)[n], block); r.push_back(phi); }
        return r;
    };
    const auto most = loop(fours, ahead, between, zero, b.getInt32(0), fourth, 4);
    const auto sofar = joined(between, {{&zero, ahead}, {&most, fours}});
    b.CreateCondBr(b.CreateICmpULT(fourth, count), ones, done);
    const auto rest = loop(ones, between, done, sofar, fourth, count, 1);
    auto sums = joined(done, {{&zero, entry}, {&sofar, between}, {&rest, ones}});

    auto place = [&](uint64_t x, uint64_t y) {
        auto *index = b.CreateAdd(b.CreateMul(b.CreateAdd(top, b.getInt32(uint32_t(y))), toPitch), b.CreateAdd(left, b.getInt32(uint32_t(x))));
        return b.CreateGEP(p.result, to, b.CreateZExt(index, wide));
    };
    const llvm::Align alignment(layout.getTypeStoreSize(p.result));
    if (*p.all) {
        for (uint64_t y = 0; y < h; ++y) for (uint64_t x = 0; x < w; ++x) { auto &sum = sums[y * w + x]; sum = b.CreateSelect(b.CreateAnd(there[0][x], there[1][y]), sum, zero[0]); }
        b.CreateBr(whole);
    } else b.CreateCondBr(b.CreateAnd(there[0].back(), there[1].back()), whole, part);

    b.SetInsertPoint(whole);
    for (uint64_t y = 0; y < h; ++y) for (uint64_t x = 0; x < w;) {
        const unsigned n = unsigned(std::min(w - x, uint64_t(4)));
        llvm::Value *four = llvm::PoisonValue::get(llvm::FixedVectorType::get(p.type, n));
        for (unsigned e = 0; e < n; ++e) four = b.CreateInsertElement(four, sums[y * w + x + e], e);
        b.CreateAlignedStore(b.CreateFPCast(four, llvm::FixedVectorType::get(p.result, n)), place(x, y), alignment);
        x += n;
    }
    b.CreateBr(end);

    b.SetInsertPoint(part);
    if (*p.all) b.CreateUnreachable();
    else {
        for (uint64_t y = 0; y < h; ++y) for (uint64_t x = 0; x < w; ++x) {
            auto *store = block("product.store"), *next = block("product.next");
            b.CreateCondBr(b.CreateAnd(there[0][x], there[1][y]), store, next);
            b.SetInsertPoint(store);
            b.CreateAlignedStore(b.CreateFPCast(sums[y * w + x], p.result), place(x, y), alignment);
            b.CreateBr(next);
            b.SetInsertPoint(next);
        }
        b.CreateBr(end);
    }
    b.SetInsertPoint(end);
    b.CreateRetVoid();
    llvm::removeUnreachableBlocks(function);
}

// How the threads of a tile go together where a factor is held in threadgroup memory: all 64 of a wave have the same numbers of that one, a column of
// the product for each, and a row of the other one each. A wave thus reads little from the buffers, and multiplies with what it holds.
struct Waves {
    unsigned across = 0;                               // the factor that the threads have a row each of
    unsigned rows = 0, columns = 0;                    // of a tile, and that a wave makes; half of a wave has the same rows as the other if there are only 32
    unsigned bands = 0, waves = 0;                     // of 64 rows in a tile
    unsigned turn = 0;                                 // how far along the rows of the factors a turn of the loop goes
};
std::optional<Waves> wavesOf(const Product &p) {
    constexpr unsigned wave = 2 * lanes;
    if (p.simdgroups % 2) return {};
    Waves w;
    w.across = p.factors[1].rows >= std::min<uint64_t>(p.factors[0].rows, wave);
    w.rows = unsigned(p.factors[w.across].rows), w.waves = p.simdgroups / 2, w.bands = std::max(w.rows / wave, 1u);
    if (w.rows < lanes || w.bands > w.waves || p.factors[!w.across].rows % (w.waves / w.bands)) return {};
    w.columns = unsigned(p.factors[!w.across].rows) / (w.waves / w.bands);
    if (w.columns < 8 || w.columns > 32) return {};
    w.turn = w.columns == 8 ? 32 : 16;
    return w;
}

void replaceWithWaves(llvm::Function &function, const Product &p, const Waves &w) {
    auto &context = function.getContext();
    auto &layout = function.getDataLayout();
    auto *real = llvm::Type::getFloatTy(context);      // even for halves: only those can be read where they are multiplied
    auto *module = function.getParent();
    auto *old = &function.getEntryBlock();
    auto block = [&](const char *name) { return llvm::BasicBlock::Create(context, name, &function, old); };
    auto *entry = block("product"), *turn = block("product.turn"), *full = block("product.full"), *part = block("product.part"), *sums = block("product.sums"), *done = block("product.done"),
         *whole = block("product.whole"), *some = block("product.some"), *end = block("product.end");
    llvm::IRBuilder<> b(entry);
    llvm::FastMathFlags fast;
    fast.setFast();
    b.setFastMathFlags(fast);
    llvm::DenseMap<llvm::Value *, llvm::Value *> made;
    auto copy = [&](auto &self, llvm::Value *v) -> llvm::Value * {
        auto *i = dyn_cast<llvm::Instruction>(v);
        if (!i) return v;
        if (auto found = made.find(v); found != made.end()) return found->second;
        auto *clone = i->clone();
        for (auto &operand : clone->operands()) operand.set(self(self, operand));
        b.Insert(clone);
        return made[v] = clone;
    };
    auto *word = b.getInt32Ty(), *wide = b.getInt64Ty();
    auto number = [&](uint64_t n) { return b.getInt32(uint32_t(n)); };
    std::array<llvm::Value *, 2> from, pitch, extent;
    llvm::Value *count = nullptr;
    for (unsigned n : {0u, 1u}) {
        from[n] = copy(copy, p.factors[n].from);
        pitch[n] = b.CreateTrunc(copy(copy, p.factors[n].pitch), word);
        auto *both = copy(copy, p.factors[n].extent);
        extent[n] = b.CreateTrunc(b.CreateExtractElement(both, 1), word);
        if (!n) count = b.CreateTrunc(b.CreateExtractElement(both, uint64_t(0)), word);
    }
    if (p.sixteens) count = b.CreateAnd(count, ~15u);
    auto *to = copy(copy, p.to), *toPitch = copy(copy, p.pitch);

    const unsigned A = w.across, B = !A, quads = w.turn / 4, brings = w.columns * quads / 64;
    auto *held = llvm::ArrayType::get(real, w.waves * w.columns * w.turn);
    auto *shared = new llvm::GlobalVariable(*module, held, false, llvm::GlobalValue::InternalLinkage, llvm::UndefValue::get(held), "product.memory", nullptr, llvm::GlobalValue::NotThreadLocal, 3);
    shared->setAlignment(llvm::Align(16));
    auto place = [&](llvm::Value *at) { return b.CreateGEP(real, shared, at); };
    auto waitFor = module->getOrInsertFunction("air.wg.barrier", b.getVoidTy(), word, word, word);
    if (auto *f = dyn_cast<llvm::Function>(waitFor.getCallee())) f->addFnAttr(llvm::Attribute::Convergent);
    auto wait = [&] { b.CreateCall(waitFor, {number(2), number(5), number(1)})->setConvergent(); };

    // The wave as all its threads know it, and as each does.
    auto *wave = b.CreateAnd(b.CreateCall(module->getOrInsertFunction("air.get_wave_index_in_threadgroup", word)), w.waves - 1);
    auto *mine = b.CreateMul(wave, number(w.columns * w.turn));
    auto *simdgroup = b.CreateZExt(p.simdgroup, word);
    auto *lane = b.CreateOr(b.CreateShl(b.CreateAnd(simdgroup, 1), 5), b.CreateZExt(p.lane, word)), *ownWave = b.CreateAnd(b.CreateLShr(simdgroup, 1), w.waves - 1);
    auto *band = b.CreateURem(ownWave, number(w.bands)), *side = b.CreateUDiv(ownWave, number(w.bands));
    auto *row = b.CreateAdd(b.CreateMul(band, number(64)), w.rows < 64 ? b.CreateAnd(lane, w.rows - 1) : lane);
    auto *column = b.CreateMul(side, number(w.columns));
    // A row that is not there: the first of the tile, which is.
    auto start = [&](unsigned n, llvm::Value *at) { return b.CreateMul(b.CreateSelect(b.CreateICmpULT(at, extent[n]), at, number(0)), pitch[n]); };
    auto *rowStart = start(A, row);
    struct Bring { llvm::Value *from, *quad, *to; };
    std::array<Bring, 2> bring;
    for (unsigned n = 0; n < brings; ++n) {
        auto *item = b.CreateAdd(lane, number(64 * n));
        auto *u = b.CreateAnd(item, w.columns - 1), *quad = b.CreateLShr(item, unsigned(std::countr_zero(w.columns)));
        auto *at = b.CreateAdd(b.CreateMul(ownWave, number(w.columns * w.turn)), b.CreateShl(b.CreateAdd(b.CreateMul(quad, number(w.columns)), u), 2));
        quad = b.CreateShl(quad, 2);
        bring[n] = {b.CreateAdd(start(B, b.CreateAdd(column, u)), quad), quad, place(at)};
    }
    auto *four = llvm::FixedVectorType::get(real, 4);
    auto load = [&](unsigned n, llvm::Value *at, unsigned count) {
        auto *type = p.factors[n].type;
        auto *v = b.CreateAlignedLoad(llvm::FixedVectorType::get(type, count), b.CreateGEP(type, from[n], b.CreateZExt(at, wide)), llvm::Align(layout.getTypeStoreSize(type)));
        return b.CreateFPCast(v, llvm::FixedVectorType::get(real, count));
    };
    auto *none = llvm::ConstantFP::get(real, 0);
    b.CreateCondBr(b.CreateICmpNE(count, number(0)), turn, done);

    b.SetInsertPoint(turn);
    auto *k = b.CreatePHI(word, 2);
    k->addIncoming(number(0), entry);
    std::vector<llvm::PHINode *> before;
    for (unsigned n = 0; n < w.columns; ++n) { before.push_back(b.CreatePHI(real, 2)); before.back()->addIncoming(none, entry); }
    auto *next = b.CreateAdd(k, number(w.turn));
    b.CreateCondBr(b.CreateICmpULE(next, count), full, part);

    std::vector<std::array<llvm::Value *, 2>> read(quads + brings);
    b.SetInsertPoint(full);
    for (unsigned n = 0; n < quads; ++n) read[n][0] = load(A, b.CreateAdd(rowStart, b.CreateAdd(k, number(4 * n))), 4);
    for (unsigned n = 0; n < brings; ++n) read[quads + n][0] = load(B, b.CreateAdd(bring[n].from, k), 4);
    b.CreateBr(sums);
    // Behind the end, zeros. What is read for them is the last that there is.
    b.SetInsertPoint(part);
    auto *last = b.CreateSub(count, number(1));
    auto until = [&](unsigned n, llvm::Value *begin, llvm::Value *at) -> llvm::Value * {
        if (p.sixteens) return b.CreateSelect(b.CreateICmpULT(at, count), load(n, b.CreateAdd(begin, b.CreateBinaryIntrinsic(llvm::Intrinsic::umin, at, b.CreateSub(count, number(4)))), 4), llvm::Constant::getNullValue(four));
        llvm::Value *v = llvm::PoisonValue::get(four);
        for (unsigned e = 0; e < 4; ++e) {
            auto *one = b.CreateAdd(at, number(e));
            auto *x = load(n, b.CreateAdd(begin, b.CreateBinaryIntrinsic(llvm::Intrinsic::umin, one, last)), 1);
            v = b.CreateInsertElement(v, b.CreateSelect(b.CreateICmpULT(one, count), b.CreateExtractElement(x, uint64_t(0)), none), e);
        }
        return v;
    };
    for (unsigned n = 0; n < quads; ++n) read[n][1] = until(A, rowStart, b.CreateAdd(k, number(4 * n)));
    for (unsigned n = 0; n < brings; ++n) read[quads + n][1] = until(B, b.CreateSub(bring[n].from, bring[n].quad), b.CreateAdd(k, bring[n].quad));
    b.CreateBr(sums);

    b.SetInsertPoint(sums);
    std::vector<llvm::PHINode *> in;
    for (auto &[most, rest] : read) { in.push_back(b.CreatePHI(four, 2)); in.back()->addIncoming(most, full); in.back()->addIncoming(rest, part); }
    for (unsigned n = 0; n < brings; ++n) b.CreateAlignedStore(in[quads + n], bring[n].to, llvm::Align(16));
    wait();
    std::vector<llvm::Value *> sum(before.begin(), before.end());
    for (unsigned q = 0; q < quads; ++q) {
        std::vector<llvm::Value *> factor;
        for (unsigned u = 0; u < w.columns; ++u) factor.push_back(b.CreateAlignedLoad(four, place(b.CreateAdd(mine, number((q * w.columns + u) * 4))), llvm::Align(16)));
        for (unsigned e = 0; e < 4; ++e) for (unsigned u = 0; u < w.columns; ++u)
            sum[u] = b.CreateFAdd(sum[u], b.CreateFMul(b.CreateExtractElement(factor[u], e), b.CreateExtractElement(in[q], e)));
    }
    wait();
    k->addIncoming(next, sums);
    for (unsigned n = 0; n < w.columns; ++n) before[n]->addIncoming(sum[n], sums);
    b.CreateCondBr(b.CreateICmpULT(next, count), turn, done);

    b.SetInsertPoint(done);
    std::vector<llvm::Value *> result, there;
    for (unsigned n = 0; n < w.columns; ++n) {
        auto *phi = b.CreatePHI(real, 2);
        phi->addIncoming(none, entry);
        phi->addIncoming(sum[n], sums);
        result.push_back(phi);
    }
    for (unsigned n = 0; n < w.columns; ++n) there.push_back(b.CreateAnd(b.CreateICmpULT(row, extent[A]), b.CreateICmpULT(b.CreateAdd(column, number(n)), extent[B])));
    auto where = [&](unsigned n) {
        auto *along = b.CreateAdd(column, number(n));
        auto *x = A ? along : row, *y = A ? row : along;
        return b.CreateGEP(p.result, to, b.CreateZExt(b.CreateAdd(b.CreateMul(y, toPitch), x), wide));
    };
    const llvm::Align alignment(layout.getTypeStoreSize(p.result));
    if (*p.all) {
        for (unsigned n = 0; n < w.columns; ++n) result[n] = b.CreateSelect(there[n], result[n], none);
        b.CreateBr(whole);
    } else b.CreateCondBr(there.back(), whole, some);

    b.SetInsertPoint(whole);
    for (unsigned n = 0; n < w.columns;) {
        const unsigned together = A ? 4 : 1;
        llvm::Value *v = result[n];
        if (A) { v = llvm::PoisonValue::get(four); for (unsigned e = 0; e < 4; ++e) v = b.CreateInsertElement(v, result[n + e], e); }
        b.CreateAlignedStore(b.CreateFPCast(v, A ? llvm::FixedVectorType::get(p.result, 4) : p.result), where(n), alignment);
        n += together;
    }
    b.CreateBr(end);
    b.SetInsertPoint(some);
    if (*p.all) b.CreateUnreachable();
    else {
        for (unsigned n = 0; n < w.columns; ++n) {
            auto *store = block("product.store"), *after = block("product.next");
            b.CreateCondBr(there[n], store, after);
            b.SetInsertPoint(store);
            b.CreateAlignedStore(b.CreateFPCast(result[n], p.result), where(n), alignment);
            b.CreateBr(after);
            b.SetInsertPoint(after);
        }
        b.CreateBr(end);
    }
    b.SetInsertPoint(end);
    b.CreateRetVoid();
    llvm::removeUnreachableBlocks(function);
}

}  // namespace

void straightenProducts(const EntryPoint &entry) try {
    if (entry.stage != shader::Stage::Compute || !entry.function->getReturnType()->isVoidTy()) return;
    unsigned products = 0, tiles = 0;
    for (auto &f : *entry.function->getParent()) if (f.isDeclaration()) {
        if (f.getName().starts_with("air.simdgroup_matrix_8x8_multiply_accumulate.")) products += f.getNumUses();
        if (f.getName().starts_with(copies)) tiles += f.getNumUses();
    }
    if (!products || products > 4 || tiles < 2 || tiles > 8) return;
    auto product = find(entry);
    if (!confirm(entry, product, 4) && !confirm(entry, product, mostSimdgroups)) return;
    if (auto waves = wavesOf(product)) replaceWithWaves(*entry.function, product, *waves);
    else replace(*entry.function, product);
} catch (const Unfit &) {}

}  // namespace compiler
