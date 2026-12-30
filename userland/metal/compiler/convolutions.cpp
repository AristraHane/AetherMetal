// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "convolutions.h"

#include "trial.h"

#include <llvm/Analysis/LoopInfo.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>

namespace compiler {
namespace {

using namespace trial;
namespace match = llvm::PatternMatch;

using Thread = std::array<unsigned, 3>;                // where it is in its group of 32 x 4 x 2

// A group makes 32 blocks of 2 x 2 pixels, 16 or 8 channels of each. The threads that make the numbers of the products are others than
// those that add up: the inputs of one block and the weights of one channel are made by those that have it, one for each of 8 channels of input.
Thread makerOf(unsigned set, unsigned row, unsigned column) { return {(row & 3) << 3 | column, (set & 1) << 1 | row >> 2, set >> 1}; }

// ---- What the function consists of

struct Convolution {
    llvm::Argument *thread = nullptr;                  // thread_position_in_threadgroup
    llvm::Loop *turns = nullptr;
    llvm::BasicBlock *before = nullptr, *after = nullptr;
    llvm::Value *weights = nullptr, *inputs = nullptr, *start = nullptr;             // the first of each that a thread reads: two pointers, and an index of inputs
    llvm::Type *weight = nullptr, *input = nullptr;
    std::array<llvm::Value *, 9> taps{};               // how far each of the 3 x 3 weights is from the first; null for the first
    llvm::Value *there = nullptr;                      // whether a thread's channel of output is one; zeros otherwise. Null if they all are
    bool where = true;                                 // what THERE is for that
    llvm::Value *weightStep = nullptr;                 // over 8 channels of input
    llvm::Value *right = nullptr, *down = nullptr;     // to the next pixel; without the former that is the next number
    llvm::Value *inputStep = nullptr;                  // over 8 channels, null where they are next to each other
    llvm::Value *mask = nullptr, *pad = nullptr;       // which of the 4 x 4 pixels there are, and where to read the others
    bool together = false;                             // the weights of a channel of output are next to each other: 3 x 3 for each channel of input
    llvm::Value *channels = nullptr;                   // of input
    llvm::AllocaInst *sums = nullptr;
    std::vector<llvm::CallInst *> products;            // in the order of the channels they are for
};

llvm::Value *offsetOf(llvm::Value *pointer, llvm::Value *base) {               // null for base itself
    if (pointer == base) return nullptr;
    auto *gep = dyn_cast<llvm::GetElementPtrInst>(pointer);
    need(gep && gep->getNumIndices() == 1 && gep->getPointerOperand() == base);
    return gep->getOperand(1);
}

// Which of the 4 x 4 pixels there are tells whether the loop at BLOCK is taken.
template <class Outside> void findMask(Convolution &c, llvm::BasicBlock *before, const Outside &outside) {
    llvm::CmpPredicate how;
    auto *choice = dyn_cast<llvm::BranchInst>(before->getTerminator());
    need(choice && choice->isConditional() && match::match(choice->getCondition(), match::m_ICmp(how, match::m_Value(c.mask), match::m_AllOnes())) && how == llvm::CmpInst::ICMP_EQ);
    need(outside(c.mask) && c.mask->getType()->isIntegerTy(16));
}

// Where all pixels are there, four at once in a loop over the rows.
template <class Outside> void findRows(Convolution &c, llvm::PHINode &p, llvm::LoopInfo &loops, const Outside &outside) {
    for (auto *u : p.users()) {
        auto *gep = dyn_cast<llvm::GetElementPtrInst>(u);
        auto *next = gep && gep->hasOneUse() ? *gep->user_begin() : nullptr;
        if (next && isa<llvm::BitCastInst>(next) && next->hasOneUse()) next = *next->user_begin();
        auto *load = dyn_cast_or_null<llvm::LoadInst>(next);
        auto *four = load ? dyn_cast<llvm::FixedVectorType>(load->getType()) : nullptr;
        if (!four) continue;
        need(four->getNumElements() == 4 && !c.start);
        c.input = four->getElementType();
        auto *block = load->getParent();
        auto *rows = loops.getLoopFor(block);
        llvm::Value *index = nullptr;
        need(rows && rows->getHeader() == block && match::match(offsetOf(gep, &p), match::m_ZExtOrSExt(match::m_Value(index))));
        auto *row = dyn_cast<llvm::PHINode>(index);
        need(row && row->getParent() == block && row->getNumIncomingValues() == 2);
        const unsigned entering = row->getIncomingBlock(0) == block;
        c.start = row->getIncomingValue(entering);
        need(match::match(row->getIncomingValue(!entering), match::m_Add(match::m_Specific(row), match::m_Value(c.down))));
        need(outside(c.start) && outside(c.down));
        findMask(c, row->getIncomingBlock(entering), outside);
    }
}

Convolution find(const EntryPoint &entry, llvm::LoopInfo &loops, llvm::DominatorTree &dominators) {
    auto &function = *entry.function;
    Convolution c;
    for (auto &input : entry.inputs) if (input.kind() == "thread_position_in_threadgroup") c.thread = input.argument;
    need(c.thread && c.thread->getType() == llvm::FixedVectorType::get(llvm::Type::getInt16Ty(function.getContext()), 3));

    std::vector<llvm::Instruction *> barriers;
    for (auto &i : llvm::instructions(function)) {
        if (waits(i)) barriers.push_back(&i);
        if (multiplies(i)) c.products.push_back(cast<llvm::CallInst>(&i));
    }
    need(barriers.size() == 2 && (c.products.size() == 1 || c.products.size() == 2));
    auto *inner = loops.getLoopFor(c.products[0]->getParent());
    need(inner && inner->getParentLoop() && !inner->getParentLoop()->getParentLoop());
    c.turns = inner->getParentLoop();
    for (auto *b : barriers) need(loops.getLoopFor(b->getParent()) == c.turns);
    c.before = c.turns->getLoopPreheader();
    auto *latch = c.turns->getLoopLatch(), *header = c.turns->getHeader();
    c.after = c.turns->getExitBlock();
    need(c.before && latch && c.after && c.turns->getExitingBlock() == latch);
    auto outside = [&](llvm::Value *v) { auto *i = dyn_cast<llvm::Instruction>(v); return !i || dominators.dominates(i, c.before->getTerminator()); };

    // The turns: 8 channels each.
    llvm::Value *next = nullptr, *phi = nullptr; llvm::CmpPredicate how;
    auto *branch = dyn_cast<llvm::BranchInst>(latch->getTerminator());
    need(branch && branch->isConditional() && branch->getSuccessor(0) == header);
    need(match::match(branch->getCondition(), match::m_ICmp(how, match::m_Value(next), match::m_Value(c.channels))) && how == llvm::CmpInst::ICMP_ULT && outside(c.channels));
    need(match::match(next, match::m_And(match::m_Add(match::m_Value(phi), match::m_SpecificInt(8)), match::m_SpecificInt(65535))));
    auto *count = dyn_cast<llvm::PHINode>(phi);
    need(count && count->getParent() == header && match::match(count->getIncomingValueForBlock(c.before), match::m_Zero()));

    // The weights are read nine times next to each other, the inputs in loops of their own.
    for (auto &p : header->phis()) {
        if (!p.getType()->isPointerTy() || p.getType()->getPointerAddressSpace() != 1) continue;
        std::map<llvm::BasicBlock *, std::vector<llvm::LoadInst *>> reads;
        auto add = [&](llvm::Value *pointer) { for (auto *u : pointer->users()) if (auto *load = dyn_cast<llvm::LoadInst>(u)) reads[load->getParent()].push_back(load); };
        add(&p);
        for (auto *u : p.users()) if (auto *gep = dyn_cast<llvm::GetElementPtrInst>(u)) add(gep);
        const auto nine = std::ranges::find_if(reads, [&](auto &r) { return r.second.size() == 9 && loops.getLoopFor(r.first) == c.turns; });
        auto *first = p.getIncomingValueForBlock(c.before);
        need(outside(first));
        if (nine != reads.end()) {
            need(!c.weights);
            c.weights = first;
            c.weight = nine->second[0]->getType();
            for (unsigned n = 0; n < 9; ++n) {
                need(nine->second[n]->getType() == c.weight);
                c.taps[n] = offsetOf(nine->second[n]->getPointerOperand(), &p);
                need(!c.taps[n] || outside(c.taps[n]));
            }
            if (auto *before = nine->first->getSinglePredecessor()) if (auto *choice = dyn_cast<llvm::BranchInst>(before->getTerminator()); choice && choice->isConditional()) {
                need(outside(choice->getCondition()));
                c.there = choice->getCondition(), c.where = choice->getSuccessor(0) == nine->first;
            }
            auto *step = p.getIncomingValueForBlock(latch);
            if (auto *q = dyn_cast<llvm::PHINode>(step)) {                     // where only some of the threads read weights
                need(q->getNumIncomingValues() == 2);
                step = q->getIncomingValue(q->getIncomingValue(0) == &p);
            }
            c.weightStep = offsetOf(step, &p);
            need(c.weightStep && outside(c.weightStep));
        } else {
            need(!c.inputs);
            c.inputs = first;
            auto *step = offsetOf(p.getIncomingValueForBlock(latch), &p);
            if (!match::match(step, match::m_SpecificInt(8))) {                // the pixels of a channel are next to each other
                need(step && outside(step));
                c.inputStep = step;
                findRows(c, p, loops, outside);
                continue;
            }
            // Where all pixels are there, a loop over the rows.
            for (auto &[block, loads] : reads) {
                auto *rows = loops.getLoopFor(block);
                if (loads.size() != 4 || !rows || rows->getHeader() != block) continue;
                need(!c.start);
                std::ranges::sort(loads, [](auto *x, auto *y) { return x->comesBefore(y); });
                c.input = loads[0]->getType();
                auto at = [&](unsigned n) { llvm::Value *v = nullptr; need(match::match(offsetOf(loads[n]->getPointerOperand(), &p), match::m_ZExt(match::m_Value(v)))); return v; };
                auto *row = dyn_cast<llvm::PHINode>(at(0));
                need(row && row->getParent() == block && row->getNumIncomingValues() == 2);
                const unsigned entering = row->getIncomingBlock(0) == block;
                c.start = row->getIncomingValue(entering);
                need(match::match(row->getIncomingValue(!entering), match::m_Add(match::m_Specific(row), match::m_Value(c.down))));
                need(match::match(at(1), match::m_Add(match::m_Specific(row), match::m_Value(c.right))));
                need(outside(c.start) && outside(c.right) && outside(c.down));
                findMask(c, row->getIncomingBlock(entering), outside);
            }
        }
    }
    need(c.weights && c.inputs && c.start);
    for (auto *type : {c.weight, c.input}) need(type->isFloatTy() || type->isHalfTy());
    for (auto *block : c.turns->blocks()) for (auto &i : *block)
        if (auto *load = dyn_cast<llvm::LoadInst>(&i))
            if (auto *select = dyn_cast<llvm::SelectInst>(load->getPointerOperand())) { need(!c.pad && outside(select->getTrueValue())); c.pad = select->getTrueValue(); }
    need(c.pad && c.pad->getType()->isPointerTy());

    for (size_t n = 0; n < c.products.size(); ++n) {
        auto *product = c.products[n];
        auto *sum = dyn_cast<llvm::LoadInst>(product->getArgOperand(2));
        auto *vector = dyn_cast<llvm::FixedVectorType>(product->getType());
        need(product->getParent() == inner->getHeader() && sum && vector && vector->getNumElements() == 64 && (vector->getElementType()->isFloatTy() || vector->getElementType()->isHalfTy()));
        auto *gep = dyn_cast<llvm::GetElementPtrInst>(sum->getPointerOperand());
        need(gep && isa<llvm::AllocaInst>(gep->getPointerOperand()) && (!c.sums || c.sums == gep->getPointerOperand()));
        c.sums = cast<llvm::AllocaInst>(gep->getPointerOperand());
    }
    return c;
}

// ---- A thread of it, carried out

struct Maker : Run {
    const Convolution &c;
    struct Product { uint64_t sum; std::array<Cell, 2> x, y; };
    std::vector<Product> products;

    Maker(World &world, const Convolution &c, const llvm::Function &function, const Thread &group, const Thread &thread) : Run(world, function), c(c) {
        end = c.after;
        for (auto &argument : function.args()) {
            auto *type = argument.getType();
            const unsigned n = widthOf(type);
            if (type->isPointerTy() || !type->isIntOrIntVectorTy() || n > 3) continue;
            Number &x = values[&argument];
            for (unsigned i = 0; i < n; ++i) x.push_back({&argument == c.thread ? thread[i] : group[i], 0, true});
        }
    }

    // Goes on to the next barrier. Whether there is one.
    bool on() {
        while (auto *i = next()) {
            if (waits(*i)) return true;
            auto &call = cast<llvm::CallInst>(*i);
            const Number x = of(call.getArgOperand(0)), y = of(call.getArgOperand(1)), at = of(cast<llvm::LoadInst>(call.getArgOperand(2))->getPointerOperand());
            need(at[0].known);
            products.push_back({at[0].bits - of(c.sums)[0].bits, {x[0], x[1]}, {y[0], y[1]}});
            values[i] = Number(2);
        }
        return false;
    }
};

// Whether a turn makes of its numbers what a thread's sums are believed to be. Also brings the taps in order.
// Of the 4 x 4 numbers the sums of a block are made of, which each are a number of the weights by one of the inputs.
bool confirm(const EntryPoint &entry, Convolution &c, uint64_t seed) {
    auto &function = *entry.function;
    World world{function.getDataLayout(), scramble(seed)};
    const Thread group{unsigned(scramble(seed + 1) % 50), unsigned(scramble(seed + 2) % 50), unsigned(scramble(seed + 3) % 3)};
    const uint64_t any = scramble(seed + 4);
    const Thread thread{unsigned(any & 31), unsigned(any >> 8 & 3), unsigned(any >> 16 & 1)};
    const unsigned row = rowOf(thread[0]), pair = pairOf(thread[0]), slots = unsigned(c.products.size());
    auto setOf = [&](unsigned slot) { return slots == 2 ? thread[2] * 2 + slot : thread[2]; };

    std::vector<Maker> makers;                           // 8 of the inputs, then those of the weights
    makers.reserve(8 + 16 * slots);
    for (unsigned k = 0; k < 8; ++k) makers.emplace_back(world, c, function, group, makerOf(thread[1], row, k));
    for (unsigned slot = 0; slot < slots; ++slot) for (unsigned k = 0; k < 8; ++k) for (unsigned e = 0; e < 2; ++e) makers.emplace_back(world, c, function, group, makerOf(setOf(slot), k, pair * 2 + e));
    for (auto &maker : makers) if (!maker.on()) return false;                  // too few channels: other numbers may tell

    // What it is believed to be.
    auto &inputs = makers[0], &weights = makers[8];
    const uint64_t inputSize = world.layout.getTypeStoreSize(c.input), weightSize = world.layout.getTypeStoreSize(c.weight);
    std::array<uint64_t, 9> far;
    uint64_t one = ~0ull;
    for (unsigned n = 0; n < 9; ++n) if ((far[n] = weights.integer(c.taps[n]))) one = std::min(one, far[n]);
    std::array<llvm::Value *, 9> taps{};
    unsigned found = 0;
    for (unsigned n = 0; n < 9; ++n) { need(far[n] % one == 0 && far[n] / one < 9); taps[far[n] / one] = c.taps[n]; found |= 1u << far[n] / one; }
    need(found == 511);
    c.taps = taps;
    const uint64_t firstInput = inputs.integer(c.inputs), inputStep = c.inputStep ? inputs.integer(c.inputStep) : 8, start = inputs.integer(c.start), right = c.right ? inputs.integer(c.right) : 1, down = inputs.integer(c.down), mask = inputs.integer(c.mask), pad = inputs.integer(c.pad);
    c.together = one == 1;
    const uint64_t firstWeight = weights.integer(c.weights), step = weights.integer(c.weightStep);
    need(step % 8 == 0 && inputStep % 8 == 0);
    if (one == 1) need(isa<llvm::ConstantInt>(c.weightStep) && step == 72);
    std::array<std::array<double, 4>, 16> expected{};
    auto spread = [](std::array<double, 16> &x, auto line) { for (unsigned way : {1u, 4u}) for (unsigned n = 0; n < 4; ++n) line(x, n * (5 - way), way); };
    for (unsigned k = 0; k < 8; ++k) {
        std::array<double, 16> in;
        for (unsigned y = 0; y < 4; ++y) for (unsigned x = 0; x < 4; ++x) {
            const uint64_t index = uint32_t(start + y * down + x * right);
            in[y * 4 + x] = world.at(mask >> (y * 4 + x) & 1 ? firstInput + (index + k * (inputStep / 8)) * inputSize : pad, c.input).number;
        }
        spread(in, [](auto &v, unsigned at, unsigned way) {
            const double a = v[at], b = v[at + way], d = v[at + 2 * way], e = v[at + 3 * way];
            v[at] = a - d; v[at + way] = b + d; v[at + 2 * way] = d - b; v[at + 3 * way] = b - e;
        });
        for (unsigned channel = 0; channel < 2 * slots; ++channel) {
            std::array<double, 16> w{};
            auto &its = makers[8 + channel / 2 * 16 + channel % 2];
            if (!c.there || bool(its.integer(c.there)) == c.where) for (unsigned y = 0; y < 3; ++y) for (unsigned x = 0; x < 3; ++x) {
                const uint64_t first = c.together ? makers[8 + channel / 2 * 16 + channel % 2].integer(c.weights) : firstWeight + channel * weightSize;
                w[y * 4 + x] = world.at(first + ((y * 3 + x) * one + k * (step / 8)) * weightSize, c.weight).number;
            }
            spread(w, [](auto &v, unsigned at, unsigned way) {
                const double a = v[at], b = v[at + way], d = v[at + 2 * way];
                v[at + way] = (a + b + d) / 2; v[at + 2 * way] = (a - b + d) / 2; v[at + 3 * way] = d;
            });
            for (unsigned p = 0; p < 16; ++p) expected[p][channel] += in[p] * w[p];
        }
    }

    // What it is: the left factor's row and the right factor's columns are spread over lanes.
    std::vector<Maker> readers;
    readers.reserve(12);
    for (unsigned n = 0; n < 4; ++n) readers.emplace_back(world, c, function, group, Thread{laneOf(row, n), thread[1], thread[2]});
    for (unsigned k = 0; k < 8; ++k) readers.emplace_back(world, c, function, group, Thread{laneOf(k, pair), thread[1], thread[2]});
    for (auto &reader : readers) need(reader.on());
    for (auto &reader : readers) need(reader.on() && reader.products.size() == 16 * slots);
    const uint64_t matrix = 64 * world.layout.getTypeStoreSize(c.products[0]->getType()->getScalarType());
    unsigned seen = 0;
    for (size_t n = 0; n < 16 * slots; ++n) {
        const uint64_t place = readers[0].products[n].sum;
        need(place % matrix == 0 && place / matrix < 16 * slots);
        for (auto &reader : readers) need(reader.products[n].sum == place);
        seen |= 1u << place / matrix;
        const unsigned p = unsigned(place / matrix) / slots, slot = unsigned(place / matrix) % slots;
        for (unsigned e = 0; e < 2; ++e) {
            double sum = 0;
            for (unsigned k = 0; k < 8; ++k) {
                const Cell x = readers[k / 2].products[n].x[k % 2], y = readers[4 + k].products[n].y[e];
                need(x.known && y.known);
                sum += x.number * y.number;
            }
            need(std::abs(sum - expected[p][slot * 2 + e]) < 1e-9);
        }
    }
    need(seen == uint32_t((1ull << 16 * slots) - 1));
    return true;
}

// ---- The new way

// Reading buffers is what takes long, so few threads bring the weights for all. The 64 threads of a wave make the same channels, 8 or 4
// of them, and take the weights from threadgroup memory, where they need no load of their own (ir3_local.c). Each has 2 of the 4 pixels
// of a block. In the end they hand over what they have to the threads that go on with it: 4 pixels, 4 or 2 channels.
struct Straight {
    Convolution &c;
    llvm::Function &function;
    llvm::DominatorTree &dominators;
    llvm::IRBuilder<> b;
    const unsigned slots = unsigned(c.products.size()), own = 2 * slots, made = 4 * slots;                            // channels a thread goes on with, and makes
    llvm::Type *real = c.products[0]->getType()->getScalarType();
    llvm::IntegerType *word = b.getInt32Ty();
    const uint64_t realSize = function.getDataLayout().getTypeStoreSize(real);

    Straight(Convolution &c, llvm::Function &function, llvm::DominatorTree &dominators) : c(c), function(function), dominators(dominators), b(c.before->getTerminator()) {
        llvm::FastMathFlags fast;
        fast.setFast();
        b.setFastMathFlags(fast);
    }

    using Copies = llvm::DenseMap<llvm::Value *, llvm::Value *>;
    llvm::DenseMap<llvm::Value *, bool> seen;
    bool copies(llvm::Value *v) {                      // whether V is made of the thread's position in ways that can be copied
        if (v == c.thread) return true;
        auto *i = dyn_cast<llvm::Instruction>(v);
        if (!i) return false;
        if (auto found = seen.find(v); found != seen.end()) return found->second;
        bool any = false;
        for (auto &operand : i->operands()) any |= copies(operand);
        if (any) need(!isa<llvm::PHINode>(i) && !i->mayHaveSideEffects() && !i->isTerminator() && !isa<llvm::CallInst>(i));
        return seen[v] = any;
    }
    llvm::Value *copy(llvm::Value *v, Copies &copied) {
        if (auto found = copied.find(v); found != copied.end()) return found->second;
        if (!copies(v)) return v;
        auto *clone = cast<llvm::Instruction>(v)->clone();
        for (auto &operand : clone->operands()) operand.set(copy(operand, copied));
        b.Insert(clone);
        return copied[v] = clone;
    }

    // Whether only the turns use what is made of V.
    bool endsInTurns(llvm::Value *v) {
        return std::ranges::all_of(v->users(), [&](llvm::User *u) {
            auto *i = dyn_cast<llvm::Instruction>(u);
            return i && (c.turns->contains(i) || ((isa<llvm::GetElementPtrInst>(i) || isa<llvm::CastInst>(i)) && endsInTurns(i)));
        });
    }

    llvm::Value *add(llvm::Value *x, llvm::Value *y) { return b.CreateAdd(x, y); }
    llvm::Value *times(llvm::Value *x, unsigned n) { return b.CreateMul(x, b.getInt32(n)); }
    llvm::Value *bits(llvm::Value *v, unsigned from, unsigned count, unsigned to) { return b.CreateShl(b.CreateAnd(b.CreateLShr(v, from), (1u << count) - 1), to); }
    llvm::Value *far(llvm::Value *v) { return b.CreateZExt(v, b.getInt64Ty()); }
    llvm::Value *load(llvm::Type *element, unsigned count, llvm::Value *from) {
        auto *read = b.CreateAlignedLoad(llvm::FixedVectorType::get(element, count), from, llvm::Align(function.getDataLayout().getTypeStoreSize(element)));
        return b.CreateFPCast(read, llvm::FixedVectorType::get(real, count));
    }
    llvm::Value *splat(llvm::Value *v, unsigned count, unsigned n) { return b.CreateShuffleVector(v, llvm::SmallVector<int, 8>(count, int(n))); }

    void run() {
        // What all threads have in common has to be so, and nothing but the turns may want the threadgroup memory, for that goes away.
        for (auto *v : {c.weightStep, c.down, c.channels, c.pad, c.taps[1]}) need(v && !copies(v));
        need((!c.right || !copies(c.right)) && (!c.inputStep || !copies(c.inputStep)));
        for (auto *v : {c.inputs, c.start, c.mask, c.weights, c.there}) if (v) copies(v);
        std::vector<llvm::Argument *> memory;
        for (auto &argument : function.args()) if (argument.getType()->isPointerTy() && argument.getType()->getPointerAddressSpace() == 3) memory.push_back(&argument);
        for (auto *m : memory) need(endsInTurns(m));
        for (auto &g : function.getParent()->globals()) need(g.getAddressSpace() != 3 || g.use_empty());
        for (auto &phi : c.after->phis()) for (unsigned n = 0; n < phi.getNumIncomingValues(); ++n) {
            auto *i = dyn_cast<llvm::Instruction>(phi.getIncomingValue(n));
            need(!c.turns->contains(phi.getIncomingBlock(n)) || !i || dominators.dominates(i, c.before->getTerminator()));
        }
        llvm::CallInst *barrier = nullptr;
        for (auto *block : c.turns->blocks()) for (auto &i : *block) if (waits(i)) barrier = cast<llvm::CallInst>(&i);
        need(barrier && std::ranges::all_of(barrier->args(), [](auto &a) { return isa<llvm::Constant>(a); }));

        auto &context = function.getContext();
        auto *module = function.getParent();
        const unsigned words = 32 * 8 * 4 * own;       // for the end; a turn has 4 waves x 4 channels x 9 weights x MADE
        auto *held = llvm::ArrayType::get(real, words);
        auto *shared = new llvm::GlobalVariable(*module, held, false, llvm::GlobalValue::InternalLinkage, llvm::UndefValue::get(held), "straight.memory", nullptr, llvm::GlobalValue::NotThreadLocal, 3);
        shared->setAlignment(llvm::Align(16));
        auto place = [&](llvm::Value *at) { return b.CreateGEP(real, shared, at); };
        auto wait = [&] { b.Insert(barrier->clone()); };
        auto aligned = [&](unsigned count) { return llvm::Align(count * realSize); };

        auto *old = c.before->getTerminator();
        b.SetInsertPoint(old);
        std::array<llvm::Value *, 3> at;
        for (unsigned n = 0; n < 3; ++n) at[n] = b.CreateZExt(b.CreateExtractElement(c.thread, n), word);
        auto *x = at[0], *y = at[1], *z = at[2];
        auto position = [&](llvm::Value *x, llvm::Value *y, llvm::Value *z) {
            llvm::Value *v = llvm::PoisonValue::get(c.thread->getType());
            for (unsigned n = 0; auto *part : {x, y, z}) v = b.CreateInsertElement(v, b.CreateTrunc(part, b.getInt16Ty()), uint64_t(n++));
            return v;
        };
        auto *none = b.getInt32(0);
        // Two threads next to each other share a block: this ROW of it (rowOf) in this SET.
        auto *lower = bits(x, 0, 1, 0), *row = bits(x, 1, 3, 0), *set = b.CreateOr(bits(x, 4, 1, 0), bits(y, 0, 1, 1));
        Copies ofInputs{{c.thread, position(bits(row, 0, 2, 3), b.CreateOr(bits(set, 0, 1, 1), bits(row, 2, 1, 0)), bits(set, 1, 1, 0))}};
        auto *inputs = copy(c.inputs, ofInputs), *start = copy(c.start, ofInputs), *mask = copy(c.mask, ofInputs);
        // Of the 36 weights of 4 channels of input, 32 are for the first loads, and 4 for the others.
        auto *number = b.CreateOr(bits(x, 3, 2, 0), b.CreateOr(bits(y, 0, 2, 2), bits(z, 0, 1, 4)));
        // Eight threads next to each other bring the same weight for the eight parts that the channels come in, see makerOf().
        auto *which = c.together ? b.CreateAnd(number, own - 1) : none;        // of the channels in that part
        auto *column = b.CreateOr(bits(x, 0, 2, 1), bits(which, 0, 1, 0)), *upper = bits(x, 2, 1, 0);
        Copies ofWeights{{c.thread, slots == 2 ? position(column, bits(which, 1, 1, 1), upper) : position(column, bits(upper, 0, 1, 1), none)}};
        auto *weights = copy(c.weights, ofWeights);
        // Which of the channels of output there are, for each of the numbers that are loaded together or for all.
        std::vector<llvm::Value *> are;
        for (unsigned n = 0; c.there && n < (c.together ? 1 : own); ++n) {
            Copies ofIt = ofWeights;
            if (!c.together) {
                auto *lane = b.CreateOr(column, b.getInt32(n % 2));
                ofIt = {{c.thread, slots == 2 ? position(lane, b.getInt32(n / 2 * 2), upper) : position(lane, bits(upper, 0, 1, 1), none)}};
            }
            auto *is = copy(c.there, ofIt);
            are.push_back(c.where ? is : b.CreateNot(is));
        }
        auto *step = b.CreateLShr(c.weightStep, 3);

        // Of what there is not, the start of the buffer is read. The choice is one of offsets, so that the buffer stays known.
        auto baseOf = [](llvm::Value *v) { while (auto *gep = dyn_cast<llvm::GetElementPtrInst>(v)) v = gep->getPointerOperand(); return v; };
        auto offsetFrom = [&](llvm::Value *v) {
            llvm::Value *sum = b.getInt64(0);
            for (; auto *gep = dyn_cast<llvm::GetElementPtrInst>(v); v = gep->getPointerOperand()) {
                need(gep->getNumIndices() == 1);
                sum = b.CreateAdd(sum, b.CreateMul(b.CreateSExtOrTrunc(gep->getOperand(1), b.getInt64Ty()), b.getInt64(function.getDataLayout().getTypeAllocSize(gep->getSourceElementType()))));
            }
            return sum;
        };
        auto *inputBase = baseOf(inputs), *weightBase = baseOf(weights);
        auto *inputOffset = offsetFrom(inputs);
        const uint64_t inputSize = function.getDataLayout().getTypeAllocSize(c.input), weightSize = function.getDataLayout().getTypeAllocSize(c.weight);
        std::array<llvm::Value *, 12> pixel, there;
        for (unsigned v = 0; v < 3; ++v) for (unsigned u = 0; u < 4; ++u) {
            auto *down = add(lower, b.getInt32(v));
            auto *index = add(start, add(b.CreateMul(c.down, down), c.right ? b.CreateMul(c.right, b.getInt32(u)) : b.getInt32(u)));
            pixel[v * 4 + u] = b.CreateAdd(inputOffset, b.CreateMul(far(index), b.getInt64(inputSize)));
            there[v * 4 + u] = b.CreateICmpNE(b.CreateAnd(b.CreateLShr(b.CreateZExt(mask, word), add(b.CreateShl(down, 2), b.getInt32(u))), 1), none);
        }
        auto *whole = b.CreateICmpEQ(mask, llvm::ConstantInt::getAllOnesValue(mask->getType()));
        auto *padding = b.CreateFPCast(b.CreateAlignedLoad(c.input, c.pad, llvm::Align(inputSize)), real);
        auto *plane = c.inputStep ? b.CreateLShr(b.CreateZExtOrTrunc(c.inputStep, b.getInt64Ty()), 3) : nullptr;
        const unsigned perWave = 36 * made;
        struct Bring { llvm::Value *from, *to, *channel; };
        std::array<Bring, 2> bring;
        for (unsigned n = 0; n < 2; ++n) if (c.together) {
            auto *first = times(add(b.CreateUDiv(number, b.getInt32(own)), b.getInt32(n * 32 / own)), own);
            auto *to = add(times(b.CreateOr(bits(x, 1, 1, 0), bits(x, 2, 1, 1)), perWave), add(times(first, made), add(times(bits(x, 0, 1, 0), own), which)));
            bring[n] = {b.CreateGEP(c.weight, weights, far(first)), to, none};
        } else {
            auto *k = bits(number, 0, 2, 0);
            llvm::Value *tap = n ? b.getInt32(8) : b.CreateLShr(number, 2);
            auto *from = b.CreateGEP(c.weight, weights, b.CreateMul(b.CreateZExtOrTrunc(c.taps[1], b.getInt64Ty()), far(tap)));
            auto *to = add(times(b.CreateOr(bits(x, 1, 1, 0), bits(x, 2, 1, 1)), perWave), add(times(add(times(k, 9), tap), made), times(bits(x, 0, 1, 0), own)));
            bring[n] = {from, to, k};
        }
        auto *brings = b.CreateICmpULT(number, b.getInt32(4));
        auto *wave = b.CreateCall(module->getOrInsertFunction("air.get_wave_index_in_threadgroup", word));
        auto *mine = times(wave, perWave);

        auto block = [&](const char *name) { return llvm::BasicBlock::Create(context, name, &function, c.after); };
        auto *turn = block("straight.turn"), *full = block("straight.full"), *part = block("straight.part"), *more = block("straight.more"), *rest = block("straight.rest"), *sums = block("straight.sums"), *done = block("straight.done");
        b.CreateBr(turn);
        old->eraseFromParent();

        auto *many = llvm::FixedVectorType::get(real, made), *four = llvm::FixedVectorType::get(real, 4);
        b.SetInsertPoint(turn);
        auto *channel = b.CreatePHI(word, 2);
        channel->addIncoming(none, c.before);
        std::array<llvm::PHINode *, 2> before;
        for (auto &sum : before) { sum = b.CreatePHI(many, 2); sum->addIncoming(llvm::Constant::getNullValue(many), c.before); }
        auto fetch = [&](const Bring &w) -> llvm::Value * {
            auto *from = b.CreateGEP(c.weight, w.from, b.CreateMul(far(add(channel, w.channel)), b.CreateZExtOrTrunc(step, b.getInt64Ty())));
            if (are.empty()) return load(c.weight, own, from);
            auto *offset = offsetFrom(from);
            auto only = [&](llvm::Value *is, unsigned count, unsigned n) { return load(c.weight, count, b.CreateGEP(b.getInt8Ty(), weightBase, b.CreateSelect(is, b.CreateAdd(offset, b.getInt64(n * weightSize)), b.getInt64(0)))); };
            auto *nothing = llvm::Constant::getNullValue(llvm::FixedVectorType::get(real, own));
            if (c.together) return b.CreateSelect(are[0], only(are[0], own, 0), nothing);
            llvm::Value *v = nothing;                  // one by one: a choice between that and all at once would take more registers
            for (unsigned n = 0; n < own; ++n)
                v = b.CreateInsertElement(v, b.CreateSelect(are[n], b.CreateExtractElement(only(are[n], 1, n), uint64_t(0)), llvm::Constant::getNullValue(real)), n);
            return v;
        };
        auto keep = [&](llvm::Value *v, const Bring &w) {
            if (!c.together) b.CreateAlignedStore(v, place(w.to), aligned(own));
            else for (unsigned n = 0; n < own; ++n) b.CreateAlignedStore(b.CreateExtractElement(v, n), place(add(w.to, b.getInt32(n * made))), aligned(1));
        };
        auto *first = fetch(bring[0]);
        b.CreateCondBr(whole, full, part);
        std::array<llvm::Value *, 12> all, some, in;
        b.SetInsertPoint(full);
        auto after = [&](unsigned n, llvm::Value *by) { return b.CreateAdd(pixel[n], b.CreateMul(by, b.getInt64(inputSize))); };
        auto from = [&](unsigned n, unsigned k) { return after(n, b.CreateMul(far(add(channel, b.getInt32(k))), plane)); };
        auto input = [&](llvm::Value *offset) { return b.CreateGEP(b.getInt8Ty(), inputBase, offset); };
        auto turned = [&](std::array<llvm::Value *, 12> &to, auto number) {    // of rows of pixels for each channel
            for (unsigned n = 0; n < 12; ++n) {
                llvm::Value *v = llvm::PoisonValue::get(four);
                for (unsigned k = 0; k < 4; ++k) v = b.CreateInsertElement(v, number(n, k), k);
                to[n] = v;
            }
        };
        if (plane) {
            std::array<llvm::Value *, 12> read;
            for (unsigned v = 0; v < 3; ++v) for (unsigned k = 0; k < 4; ++k) read[v * 4 + k] = load(c.input, 4, input(from(v * 4, k)));
            turned(all, [&](unsigned n, unsigned k) { return b.CreateExtractElement(read[n / 4 * 4 + k], n % 4); });
        } else for (unsigned n = 0; n < 12; ++n) all[n] = load(c.input, 4, input(after(n, far(channel))));
        b.CreateBr(more);
        b.SetInsertPoint(part);
        auto there0 = [&](unsigned n, llvm::Value *offset) { return input(b.CreateSelect(there[n], offset, b.getInt64(0))); };
        if (plane) turned(some, [&](unsigned n, unsigned k) { return b.CreateSelect(there[n], b.CreateExtractElement(load(c.input, 1, there0(n, from(n, k))), uint64_t(0)), padding); });
        else for (unsigned n = 0; n < 12; ++n) some[n] = b.CreateSelect(there[n], load(c.input, 4, there0(n, after(n, far(channel)))), b.CreateVectorSplat(4, padding));
        b.CreateBr(more);
        b.SetInsertPoint(more);
        for (unsigned n = 0; n < 12; ++n) { auto *phi = b.CreatePHI(four, 2); phi->addIncoming(all[n], full); phi->addIncoming(some[n], part); in[n] = phi; }
        keep(first, bring[0]);
        b.CreateCondBr(brings, rest, sums);
        b.SetInsertPoint(rest);
        keep(fetch(bring[1]), bring[1]);
        b.CreateBr(sums);

        b.SetInsertPoint(sums);
        wait();
        std::array<llvm::Value *, 2> sum{before[0], before[1]};
        for (unsigned k = 0; k < 4; ++k) for (unsigned tap = 0; tap < 9; ++tap) {
            auto *weight = b.CreateAlignedLoad(many, place(add(mine, b.getInt32((k * 9 + tap) * made))), aligned(own));
            for (unsigned p = 0; p < 2; ++p) sum[p] = b.CreateFAdd(sum[p], b.CreateFMul(weight, splat(in[tap / 3 * 4 + tap % 3 + p], made, k)));
        }
        wait();
        auto *next = add(channel, b.getInt32(4));
        channel->addIncoming(next, sums);
        for (unsigned p = 0; p < 2; ++p) before[p]->addIncoming(sum[p], sums);
        b.CreateCondBr(b.CreateICmpULT(next, c.channels), turn, done);

        // [block][part of the channels][pixel][channel]
        b.SetInsertPoint(done);
        auto where = [&](llvm::Value *row, llvm::Value *set, llvm::Value *part) { return times(add(add(row, b.CreateShl(set, 3)), b.CreateShl(part, 5)), 4 * own); };
        auto run = [&](llvm::Value *v, unsigned from, unsigned count) { llvm::SmallVector<int, 8> order; for (unsigned n = 0; n < count; ++n) order.push_back(int(from + n)); return b.CreateShuffleVector(v, order); };
        for (unsigned n = 0; n < 2; ++n) for (unsigned p = 0; p < 2; ++p)
            b.CreateAlignedStore(run(sum[p], n * own, own), place(add(where(row, set, add(b.CreateShl(wave, 1), b.getInt32(n))), times(add(b.CreateShl(lower, 1), b.getInt32(p)), own))), aligned(own));
        wait();
        auto *ownRow = b.CreateOr(bits(x, 1, 2, 0), bits(x, 4, 1, 2)), *ownPart = b.CreateOr(b.CreateOr(bits(x, 0, 1, 0), bits(x, 3, 1, 1)), b.CreateShl(z, 2));
        auto *result = where(ownRow, y, ownPart);
        std::array<llvm::Value *, 4> pixels;
        for (unsigned p = 0; p < 4; ++p) pixels[p] = b.CreateAlignedLoad(llvm::FixedVectorType::get(real, own), place(add(result, b.getInt32(p * own))), aligned(own));

        // The end of the function makes the four pixels of 16 numbers. With these it gets them from one each.
        auto *few = llvm::FixedVectorType::get(real, 2);
        for (unsigned p = 0; p < 16; ++p) for (unsigned slot = 0; slot < slots; ++slot) {
            llvm::Value *v = llvm::Constant::getNullValue(few);
            if (p % 4 % 3 == 0 && p / 4 % 3 == 0) {
                const unsigned pixel = p / 12 * 2 + p % 4 / 3;
                v = run(pixels[pixel], slot * 2, 2);
                if (pixel == 1 || pixel == 2) v = b.CreateFNeg(v);
            }
            std::array<int, 64> lane;
            lane.fill(-1);
            lane[0] = 0, lane[1] = 1;
            llvm::Value *to = b.CreateConstGEP2_32(c.sums->getAllocatedType(), c.sums, 0, p);
            if (slots == 2) to = b.CreateConstGEP2_32(cast<llvm::ArrayType>(c.sums->getAllocatedType())->getElementType(), to, 0, slot);
            b.CreateStore(b.CreateShuffleVector(v, lane), to);
        }
        b.CreateBr(c.after);
        for (auto &phi : c.after->phis()) phi.addIncoming(phi.getIncomingValueForBlock(c.turns->getLoopLatch()), done);
        llvm::removeUnreachableBlocks(function);
        for (auto *m : memory) forget(m);
    }

    static void forget(llvm::Value *v) {
        for (auto *u : llvm::SmallVector<llvm::User *, 8>(v->users())) {
            forget(u);
            if (u->use_empty()) cast<llvm::Instruction>(u)->eraseFromParent();
        }
    }
};

}  // namespace

void straightenConvolutions(const EntryPoint &entry) try {
    if (entry.stage != shader::Stage::Compute) return;
    unsigned products = 0;
    for (auto &f : *entry.function->getParent()) if (f.isDeclaration() && f.getName().starts_with("air.simdgroup_matrix_8x8_multiply_accumulate.")) products += f.getNumUses();
    if (!products || products > 2) return;
    llvm::DominatorTree dominators(*entry.function);
    llvm::LoopInfo loops(dominators);
    auto convolution = find(entry, loops, dominators);
    unsigned confirmed = 0;
    for (uint64_t seed = 0; confirmed < 3; ++seed) { need(seed < 12); confirmed += confirm(entry, convolution, seed * 8); }
    Straight(convolution, *entry.function, dominators).run();
} catch (const Unfit &) {}

}  // namespace compiler
