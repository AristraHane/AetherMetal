// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "tiles.h"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/AssumptionCache.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/PostDominators.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/NoFolder.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <bit>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace compiler {
namespace {

using llvm::dyn_cast, llvm::isa, llvm::cast;

llvm::StringRef builtinOf(const llvm::Value *v) {
    auto *call = dyn_cast<llvm::CallInst>(v);
    auto *f = call ? call->getCalledFunction() : nullptr;
    return f && f->isDeclaration() ? f->getName() : "";
}

struct Copy {
    llvm::CallInst *call;
    llvm::CallInst *barrier = nullptr;                 // behind which every thread finds it done
    uint64_t element, pitch, width, height;            // of the threadgroup memory: bytes, and elements
    unsigned id = 0;
};

// Where a read is, as a sum of parts whose columns never add up to more than a row.
struct Place {
    llvm::Value *address = nullptr;                    // of 32 bits
    uint64_t column = 0;                               // the most bytes into a row
};

struct Tiles {
    const EntryPoint &entry;
    llvm::Function &function;
    const llvm::DataLayout &layout;
    llvm::DominatorTree dominators;
    llvm::PostDominatorTree behind;
    llvm::LoopInfo loops;
    std::vector<llvm::CallInst *> barriers;
    unsigned ids = 0;

    Tiles(const EntryPoint &entry, llvm::Function &function) :
        entry(entry), function(function), layout(function.getDataLayout()), dominators(function), behind(function), loops(dominators) {
        for (auto &i : llvm::instructions(function))
            if (auto *call = dyn_cast<llvm::CallInst>(&i); call && builtinOf(call) == "air.wg.barrier" && call->arg_size() == 3) {
                auto *flags = dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
                if (flags && flags->getZExtValue() & 2) barriers.push_back(call);
            }
    }

    std::string kindOf(const llvm::Value *v) const {
        for (auto &input : entry.inputs) if (input.argument == v) return input.kind().str();
        return "";
    }

    using Seen = std::set<std::pair<const llvm::Value *, const llvm::BasicBlock *>>;

    // Whether all threads of the group that are in the same turn of the loops around BLOCK have the same number there.
    bool shared(const llvm::Value *v, const llvm::BasicBlock *block, Seen &seen) const {
        if (isa<llvm::Constant>(v) || !seen.emplace(v, block).second) return true;
        if (isa<llvm::Argument>(v)) {
            if (v->getType()->isPointerTy()) return true;
            const auto kind = kindOf(v);
            for (auto same : {"threadgroup_position_in_grid", "threadgroups_per_grid", "threads_per_grid", "threads_per_threadgroup", "dispatch_threads_per_threadgroup",
                              "simdgroups_per_threadgroup", "dispatch_simdgroups_per_threadgroup", "threads_per_simdgroup"}) if (kind == same) return true;
            return false;
        }
        auto *i = dyn_cast<llvm::Instruction>(v);
        if (!i) return false;
        // Out of a loop comes what its last turn had, and that has to be the same turn for all.
        for (auto *loop = loops.getLoopFor(i->getParent()); loop && !loop->contains(block); loop = loop->getParentLoop()) {
            llvm::SmallVector<llvm::BasicBlock *> exits;
            loop->getExitingBlocks(exits);
            for (auto *exit : exits) if (!together(exit, seen)) return false;
        }
        if (auto *load = dyn_cast<llvm::LoadInst>(i)) {
            if (!load->isSimple()) return false;
            auto *from = dyn_cast<llvm::Argument>(llvm::getUnderlyingObject(load->getPointerOperand(), 0));
            if (!from || !(load->getPointerAddressSpace() == Constant || (load->getPointerAddressSpace() == Device && from->onlyReadsMemory()))) return false;
        } else if (auto *phi = dyn_cast<llvm::PHINode>(i)) {
            // Every turn has all threads wait for each other, so they leave the loop together too.
            auto *loop = loops.getLoopFor(phi->getParent());
            const bool turns = loop && loop->getHeader() == phi->getParent();
            if (turns ? !loop->getLoopLatch() || !loop->getLoopPredecessor() : !sameWay(phi->getParent(), seen)) return false;
            for (unsigned n = 0; n < phi->getNumIncomingValues(); ++n) if (!shared(phi->getIncomingValue(n), phi->getIncomingBlock(n), seen)) return false;
            return true;
        } else if (!pure(i)) return false;
        return std::ranges::all_of(i->operands(), [&](const llvm::Use &o) { return isa<llvm::Function>(o) || shared(o, i->getParent(), seen); });
    }

    // Whether all threads leave BLOCK by the same way.
    bool together(const llvm::BasicBlock *block, Seen &seen) const {
        auto *end = block->getTerminator();
        if (end->getNumSuccessors() < 2) return true;
        if (auto *branch = dyn_cast<llvm::BranchInst>(end)) return shared(branch->getCondition(), block, seen);
        if (auto *choice = dyn_cast<llvm::SwitchInst>(end)) return shared(choice->getCondition(), block, seen);
        return false;
    }

    // Whether all threads come to BLOCK from the same block. Those that part on the way have to have met again before it.
    bool sameWay(const llvm::BasicBlock *block, Seen &seen) const {
        auto *node = dominators.getNode(block);
        if (!node || !node->getIDom()) return false;
        auto *start = node->getIDom()->getBlock();
        llvm::SmallPtrSet<const llvm::BasicBlock *, 32> between{start};
        llvm::SmallVector<const llvm::BasicBlock *> open(llvm::predecessors(block));
        while (!open.empty()) {
            auto *next = open.pop_back_val();
            if (next == block) return false;
            if (between.insert(next).second) open.append(llvm::pred_begin(next), llvm::pred_end(next));
        }
        for (auto *from : between) {
            if (Seen sofar = seen; together(from, sofar)) {
                seen = std::move(sofar);                     // only a yes is worth remembering
                continue;
            }
            auto *place = behind.getNode(from);
            auto *meet = place && place->getIDom() ? place->getIDom()->getBlock() : nullptr;
            if (!meet || meet == block || !between.contains(meet) || from == start) return false;
            llvm::SmallPtrSet<const llvm::BasicBlock *, 32> been;
            llvm::SmallVector<const llvm::BasicBlock *> way(llvm::successors(from));
            while (!way.empty()) {
                auto *next = way.pop_back_val();
                if (next == block) return false;
                if (next != meet && between.contains(next) && been.insert(next).second) way.append(llvm::succ_begin(next), llvm::succ_end(next));
            }
        }
        return true;
    }
    static bool pure(const llvm::Instruction *i) {
        if (isa<llvm::CastInst, llvm::GetElementPtrInst, llvm::SelectInst, llvm::CmpInst, llvm::InsertElementInst, llvm::ExtractElementInst, llvm::FreezeInst>(i)) return true;
        if (auto *two = dyn_cast<llvm::BinaryOperator>(i)) return !two->isIntDivRem();
        const auto name = builtinOf(i);
        return name.starts_with("air.min.") || name.starts_with("air.max.") || name.starts_with("air.clamp.");
    }

    static std::optional<std::pair<uint64_t, uint64_t>> pairOf(const llvm::Value *v) {
        auto *c = dyn_cast<llvm::Constant>(v);
        if (!c || !c->getType()->isVectorTy()) return {};
        auto *x = llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getAggregateElement(0u)), *y = llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getAggregateElement(1u));
        if (!x || !y) return {};
        return std::pair(x->getZExtValue(), y->getZExtValue());
    }

    // One number of a pair, whichever way it was put together.
    static llvm::Value *half(llvm::Value *pair, unsigned which, llvm::IRBuilder<> &at) {
        for (auto *v = pair;;) {
            if (auto *c = dyn_cast<llvm::Constant>(v)) return c->getAggregateElement(which);
            auto *put = dyn_cast<llvm::InsertElementInst>(v);
            auto *place = put ? dyn_cast<llvm::ConstantInt>(put->getOperand(2)) : nullptr;
            if (!place) return at.CreateExtractElement(pair, which);
            if (place->getZExtValue() == which) return put->getOperand(1);
            v = put->getOperand(0);
        }
    }

    // A copy into the start of MEMORY from a buffer that stays as it is, of which every thread of the group knows where it is from.
    std::optional<Copy> understood(llvm::CallInst *call, const llvm::Value *memory) {
        if (!builtinOf(call).starts_with("air.simdgroup_async_copy_2d.") || call->arg_size() != 12) return {};
        auto number = [&](unsigned i) -> uint64_t { auto *c = dyn_cast<llvm::ConstantInt>(call->getArgOperand(i)); return c ? c->getZExtValue() : 0; };
        const auto extent = pairOf(call->getArgOperand(5));
        auto *mode = dyn_cast<llvm::ConstantInt>(call->getArgOperand(11));
        Copy copy{.call = call, .element = number(0), .pitch = number(3), .width = extent ? extent->first : 0, .height = extent ? extent->second : 0};
        if (!std::has_single_bit(copy.element) || copy.element > 16 || number(1) < std::min<uint64_t>(copy.element, 4) || !std::has_single_bit(copy.pitch) || number(4) != 1 ||
            number(8) != 1 || !mode || !mode->isZero() || copy.width != copy.pitch || !copy.height || copy.height >= 1u << (tileIdShift - tileRowShift) ||
            copy.pitch * copy.element >= 1u << tileRowShift || call->getArgOperand(2)->stripPointerCasts() != memory) return {};
        auto *source = call->getArgOperand(6);
        if (source->getType()->getPointerAddressSpace() != Device) return {};
        auto *buffer = dyn_cast<llvm::Argument>(llvm::getUnderlyingObject(source, 0));
        if (!buffer || !buffer->onlyReadsMemory() || !(buffer->hasNoAliasAttr() || buffer->hasAttribute("air-buffer-no-alias"))) return {};
        for (unsigned i : {6u, 7u, 9u, 10u}) {
            Seen seen;
            if (!shared(call->getArgOperand(i), call->getParent(), seen)) return {};
        }
        // Numbers of 32 bits have to do.
        llvm::IRBuilder<> at(call);
        if (!narrow(call->getArgOperand(7), false)) return {};
        for (unsigned which : {0u, 1u})
            if (!narrow(half(call->getArgOperand(9), which, at), false) || !narrow(half(call->getArgOperand(10), which, at), true)) return {};
        if (!findBarrier(copy)) return {};
        for (unsigned i : {6u, 7u, 9u, 10u}) if (!movable(call->getArgOperand(i), copy.barrier)) return {};
        return copy;
    }
    // Whether a number can be had at the barrier too: a choice between two ways is not one that can be made again elsewhere.
    bool movable(const llvm::Value *v, const llvm::Instruction *to) const {
        auto *i = dyn_cast<llvm::Instruction>(v);
        if (!i || dominators.dominates(i, to)) return true;
        return !isa<llvm::PHINode>(i) && std::ranges::all_of(i->operands(), [&](const llvm::Use &o) { return movable(o, to); });
    }
    bool narrow(llvm::Value *v, bool isSigned) const {
        if (!v->getType()->isIntegerTy()) return false;
        if (v->getType()->getIntegerBitWidth() <= 31) return true;
        if (isSigned && llvm::ComputeNumSignBits(v, layout) + 31 > v->getType()->getIntegerBitWidth()) return true;
        return llvm::computeKnownBits(v, layout).countMaxActiveBits() <= (isSigned ? 31 : 32);
    }

    // The first barrier behind the copy that every thread comes to, whether or not it is one of those that copy. All of them come from
    // where that was decided, and there is one simdgroup that always does.
    bool findBarrier(Copy &copy) const {
        auto *block = copy.call->getParent();
        auto *from = block;
        if (auto *before = block->getSinglePredecessor(); before && !dominatesAll(block))
            if (auto *branch = dyn_cast<llvm::BranchInst>(before->getTerminator()); branch && branch->isConditional()) {
                auto *test = dyn_cast<llvm::ICmpInst>(branch->getCondition());
                auto *zero = test ? dyn_cast<llvm::ConstantInt>(test->getOperand(1)) : nullptr;
                auto *asked = test ? test->getOperand(0) : nullptr;
                while (asked && isa<llvm::ZExtInst, llvm::TruncInst>(asked)) asked = cast<llvm::CastInst>(asked)->getOperand(0);
                if (zero && zero->isZero() && test->isEquality() && branch->getSuccessor(test->getPredicate() != llvm::ICmpInst::ICMP_EQ) == block &&
                    branch->getSuccessor(0) != branch->getSuccessor(1) && kindOf(asked) == "simdgroup_index_in_threadgroup") from = before;
            }
        for (auto *barrier : barriers) {
            auto *to = barrier->getParent();
            if (to == block ? !copy.call->comesBefore(barrier) : !(dominators.dominates(from, to) && behind.dominates(to, from) && from != to)) continue;
            if (loops.getLoopFor(from) != loops.getLoopFor(to) || loops.getLoopFor(block) != loops.getLoopFor(to)) continue;
            if (!copy.barrier || dominators.dominates(barrier, copy.barrier)) copy.barrier = barrier;
        }
        return copy.barrier;
    }
    bool dominatesAll(const llvm::BasicBlock *block) const {
        return std::ranges::any_of(barriers, [&](auto *b) { return b->getParent() == block || (dominators.dominates(block, b->getParent()) && behind.dominates(b->getParent(), block)); });
    }

    // Whether a thread may get from one place to the other without passing the barrier.
    static bool passes(const llvm::Instruction *from, const llvm::Instruction *to, const llvm::Instruction *barrier) {
        auto clear = [&](const llvm::Instruction *first, const llvm::Instruction *last) {              // within a block; null is its end or its start
            auto *block = first ? first->getParent() : last->getParent();
            if (barrier->getParent() != block) return true;
            return (first && !first->comesBefore(barrier)) || (last && !barrier->comesBefore(last));
        };
        if (from->getParent() == to->getParent() && from->comesBefore(to) && clear(from, to)) return true;
        if (!clear(from, nullptr) || !clear(nullptr, to)) return false;
        llvm::SmallPtrSet<const llvm::BasicBlock *, 32> seen;
        llvm::SmallVector<const llvm::BasicBlock *> open(llvm::successors(from->getParent()));
        while (!open.empty()) {
            auto *block = open.pop_back_val();
            if (!seen.insert(block).second) continue;
            if (block == to->getParent()) return true;
            if (block != barrier->getParent()) open.append(llvm::succ_begin(block), llvm::succ_end(block));
        }
        return false;
    }

    struct Read {
        llvm::LoadInst *load;
        const Copy *copy;
    };

    void forward(llvm::Value *memory) {
        std::vector<Copy> copies;
        std::vector<llvm::LoadInst *> loads;
        llvm::SmallVector<llvm::Value *> open{memory};
        llvm::SmallPtrSet<llvm::Value *, 32> seen;
        while (!open.empty()) {
            auto *pointer = open.pop_back_val();
            if (!seen.insert(pointer).second) continue;
            for (auto *user : pointer->users()) {
                if (isa<llvm::BitCastInst, llvm::GetElementPtrInst>(user)) { open.push_back(user); continue; }
                if (auto *load = dyn_cast<llvm::LoadInst>(user); load && load->isSimple()) { loads.push_back(load); continue; }
                auto *call = dyn_cast<llvm::CallInst>(user);
                auto copy = call && call->getFunction() == &function ? understood(call, memory) : std::nullopt;
                if (!copy) return;
                copies.push_back(*copy);
            }
        }
        if (copies.empty() || loads.empty() || ids + copies.size() > mostTiles) return;
        const Copy &first = copies.front();
        const uint64_t row = first.pitch * first.element;
        for (auto &copy : copies) if (copy.element != first.element || copy.pitch != first.pitch) return;
        std::vector<Read> reads;
        for (auto *load : loads) {
            const Copy *best = nullptr;
            for (auto &copy : copies)
                if (dominators.dominates(copy.barrier, load) && (!best || dominators.dominates(best->barrier, copy.barrier))) best = &copy;
            if (!best) return;
            for (auto &copy : copies) if (passes(copy.call, load, best->barrier) || (&copy != best && copy.barrier == best->barrier)) return;
            auto *type = load->getType()->getScalarType();
            const uint64_t scalar = layout.getTypeStoreSize(type), bytes = layout.getTypeStoreSize(load->getType());
            if (!(type->isIntegerTy() || type->isFloatingPointTy()) || !std::has_single_bit(scalar) || scalar > std::min<uint64_t>(first.element, 4) || bytes > 16) return;
            reads.push_back({load, best});
        }
        // Everything is known to be possible once the addresses are.
        std::map<llvm::LoadInst *, Place> places;
        std::vector<llvm::Instruction *> made;
        bool possible = true;
        for (auto &read : reads) {
            auto place = placeOf(read.load->getPointerOperand(), memory, row, made);
            possible &= place && place->column + layout.getTypeStoreSize(read.load->getType()) <= row;
            if (!possible) break;
            places[read.load] = *place;
        }
        if (!possible) {
            for (auto it = made.rbegin(); it != made.rend(); ++it) if ((*it)->use_empty()) (*it)->eraseFromParent();
            return;
        }
        for (auto &copy : copies) { copy.id = ++ids; hold(copy); }
        auto &context = function.getContext();
        auto *nowhere = llvm::ConstantPointerNull::get(llvm::PointerType::get(context, Threadgroup));
        for (auto &read : reads) {
            llvm::IRBuilder<> at(read.load);
            read.load->setOperand(0, at.CreateGEP(at.getInt8Ty(), nowhere, at.CreateAdd(places[read.load].address, at.getInt32(read.copy->id << tileIdShift))));
            read.load->setMetadata("tile", llvm::MDNode::get(context, llvm::ConstantAsMetadata::get(at.getInt32(read.copy->id))));
        }
        for (auto &copy : copies) drop(copy.call);
    }

    // Tells what is copied, where the barrier was: there everything that the copy was told is known.
    void hold(const Copy &copy) {
        llvm::IRBuilder<> at(copy.barrier->getNextNode());
        std::map<llvm::Value *, llvm::Value *> moved;
        auto here = [&](auto &self, llvm::Value *v) -> llvm::Value * {
            auto *i = dyn_cast<llvm::Instruction>(v);
            if (!i || dominators.dominates(i, copy.barrier)) return v;
            auto &made = moved[v];
            if (made) return made;
            std::vector<llvm::Value *> operands;
            for (auto &o : i->operands()) operands.push_back(self(self, o));
            auto *twin = i->clone();
            for (unsigned n = 0; n < operands.size(); ++n) twin->setOperand(n, operands[n]);
            at.Insert(twin);
            return moved[v] = twin;
        };
        auto word = [&](llvm::Value *v, bool isSigned) { return at.CreateIntCast(here(here, v), at.getInt32Ty(), isSigned); };
        auto side = [&](unsigned operand, unsigned which, bool isSigned) { return word(half(copy.call->getArgOperand(operand), which, at), isSigned); };
        auto *source = here(here, copy.call->getArgOperand(6));
        llvm::SmallVector<llvm::Value *> operands{at.getInt32(copy.id), source, word(copy.call->getArgOperand(7), false), side(9, 0, false), side(9, 1, false),
            side(10, 0, true), side(10, 1, true), at.getInt32(copy.element), at.getInt32(copy.width), at.getInt32(copy.height)};
        llvm::SmallVector<llvm::Type *> types;
        for (auto *o : operands) types.push_back(o->getType());
        auto *type = llvm::FunctionType::get(at.getVoidTy(), types, false);
        at.CreateCall(function.getParent()->getOrInsertFunction("air.hold_tile", type), operands);
    }

    // The event of a copy that is not made has happened. Nobody waits for it.
    void drop(llvm::CallInst *copy) {
        auto *null = llvm::ConstantPointerNull::get(cast<llvm::PointerType>(copy->getType()));
        std::set<llvm::Value *> slots;
        for (auto *user : copy->users()) if (auto *store = dyn_cast<llvm::StoreInst>(user); store && store->getValueOperand() == copy) slots.insert(store->getPointerOperand());
        copy->replaceAllUsesWith(null);
        copy->eraseFromParent();
        std::vector<llvm::CallInst *> waits;
        for (auto *slot : slots) {
            bool only = true;
            std::vector<llvm::CallInst *> here;
            for (auto *user : slot->users()) {
                if (auto *store = dyn_cast<llvm::StoreInst>(user)) only &= store->getPointerOperand() == slot && isa<llvm::ConstantPointerNull>(store->getValueOperand());
                else if (builtinOf(user) == "air.wait_simdgroup_events" && cast<llvm::ConstantInt>(cast<llvm::CallInst>(user)->getArgOperand(0))->isOne()) here.push_back(cast<llvm::CallInst>(user));
                else only = false;
            }
            if (only) waits.insert(waits.end(), here.begin(), here.end());
        }
        for (auto *wait : waits) wait->eraseFromParent();
    }

    std::map<llvm::Value *, std::optional<Place>> known;

    // What is known of a value's bits. LLVM looks six operations deep, and a lane's place is put together from more bits than that.
    llvm::KnownBits bitsOf(llvm::Value *value, const llvm::Instruction *at, unsigned depth = 0) {
        auto bits = llvm::computeKnownBits(value, layout, nullptr, at, &dominators);
        auto *i = dyn_cast<llvm::Instruction>(value);
        if (!i || depth == 24) return bits;
        const unsigned width = bits.getBitWidth();
        auto operand = [&](unsigned n) { return bitsOf(i->getOperand(n), at, depth + 1); };
        auto *by = i->getNumOperands() == 2 ? dyn_cast<llvm::ConstantInt>(i->getOperand(1)) : nullptr;
        const bool shift = by && by->getValue().ult(width);
        switch (i->getOpcode()) {
            case llvm::Instruction::ZExt: return bits.unionWith(operand(0).zext(width));
            case llvm::Instruction::Trunc: return bits.unionWith(operand(0).trunc(width));
            case llvm::Instruction::And: return bits.unionWith(operand(0) & operand(1));
            case llvm::Instruction::Or: return bits.unionWith(operand(0) | operand(1));
            case llvm::Instruction::Shl:
                if (shift) return bits.unionWith(llvm::KnownBits::shl(operand(0), llvm::KnownBits::makeConstant(by->getValue())));
                return bits;
            case llvm::Instruction::LShr:
                if (shift) return bits.unionWith(llvm::KnownBits::lshr(operand(0), llvm::KnownBits::makeConstant(by->getValue())));
                return bits;
            default: return bits;
        }
    }

    std::optional<Place> placeOf(llvm::Value *pointer, llvm::Value *memory, uint64_t row, std::vector<llvm::Instruction *> &made) {
        auto *word = llvm::Type::getInt32Ty(function.getContext());
        if (pointer == memory) return Place{llvm::ConstantInt::get(word, 0), 0};
        if (auto found = known.find(pointer); found != known.end()) return found->second;
        auto &result = known[pointer];
        if (auto *cast = dyn_cast<llvm::BitCastInst>(pointer)) return known[pointer] = placeOf(cast->getOperand(0), memory, row, made);
        auto *gep = dyn_cast<llvm::GetElementPtrInst>(pointer);
        if (!gep) return result;
        auto place = placeOf(gep->getPointerOperand(), memory, row, made);
        if (!place) return {};
        llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
        llvm::APInt constant(64, 0);
        if (!cast<llvm::GEPOperator>(gep)->collectOffset(layout, 64, variable, constant) || constant.isNegative()) return {};
        llvm::IRBuilder<llvm::NoFolder> at(gep);
        auto keep = [&](llvm::Value *v) { if (auto *i = dyn_cast<llvm::Instruction>(v)) made.push_back(i); return v; };
        auto add = [&](llvm::Value *v) { place->address = keep(at.CreateAdd(place->address, v)); };
        const unsigned rowBits = std::countr_zero(row);
        for (auto &[index, scale] : variable) {
            if (!scale.isPowerOf2() || index->getType()->getIntegerBitWidth() > 64) return {};
            const unsigned by = scale.logBase2();
            auto bits = bitsOf(index, gep);
            if (!bits.isNonNegative()) return {};
            auto *x = keep(at.CreateIntCast(index, word, false));
            const uint64_t most = (~bits.Zero).zextOrTrunc(64).getZExtValue();
            const unsigned within = by < rowBits ? rowBits - by : 0;          // bits of the index that are a column
            const uint64_t columns = most & ((1ull << within) - 1);
            if (columns) {
                place->column += columns << by;
                auto *column = columns == most ? x : keep(at.CreateAnd(x, (1ull << within) - 1));
                add(by ? keep(at.CreateShl(column, by)) : column);
            }
            if (most >> within) {
                auto *rows = within ? keep(at.CreateLShr(x, within)) : x;
                add(keep(at.CreateShl(rows, tileRowShift + (by > rowBits ? by - rowBits : 0))));
            }
        }
        const uint64_t fixed = constant.getZExtValue();
        place->column += fixed & (row - 1);
        if (place->column >= row || fixed >> rowBits >= 1u << (tileIdShift - tileRowShift)) return {};
        if (fixed) add(at.getInt32(uint32_t(fixed >> rowBits << tileRowShift | (fixed & (row - 1)))));
        return known[pointer] = place;
    }
};

}  // namespace

void readTiles(const EntryPoint &entry) {
    if (entry.stage != shader::Stage::Compute) return;
    auto &function = *entry.function;
    bool any = false;
    for (auto &f : *function.getParent()) any |= f.isDeclaration() && f.getName().starts_with("air.simdgroup_async_copy_2d.") && !f.use_empty();
    if (!any) return;
    Tiles tiles(entry, function);
    for (auto &argument : function.args())
        if (auto *type = dyn_cast<llvm::PointerType>(argument.getType()); type && type->getAddressSpace() == Threadgroup) tiles.forward(&argument);
}

// ---- in NIR

namespace {

constexpr int tellBase = 1 << 24;                      // no threadgroup memory is this large
enum Told { Source, Pitch, Width, Height, Left, Top, Element, Columns, Rows, tellings };

struct Tile { std::array<nir_def *, tellings> told{}; nir_def *whole = nullptr; };

}  // namespace

Value emitTile(const Call &c) {
    auto *b = c.b();
    c.t.stage.threadExecutionWidth = simdgroupThreads;
    const int base = tellBase + int(c.immediate(0)) * 16;
    // Writes, for nobody to think that they do nothing. readSources() takes them back.
    for (unsigned i = 0; i < tellings; ++i) nir_store_shared(b, c.def(i + 1), nir_imm_int(b, 0), .base = base + int(i), .write_mask = 1, .align_mul = 1);
    return {};
}

void readSources(nir_shader *shader) {
    nir_foreach_function_impl(impl, shader) {
        std::array<Tile, mostTiles + 1> tiles;
        std::vector<nir_instr *> told;
        std::array<nir_instr *, mostTiles + 1> last{};
        nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
            if (i->type != nir_instr_type_intrinsic) continue;
            auto *store = nir_instr_as_intrinsic(i);
            if (store->intrinsic != nir_intrinsic_store_shared || nir_intrinsic_base(store) < tellBase) continue;
            const unsigned n = unsigned(nir_intrinsic_base(store) - tellBase);
            if (n / 16 > mostTiles || n % 16 >= tellings || tiles[n / 16].told[n % 16]) throw Untiled("A tile is told of twice");
            tiles[n / 16].told[n % 16] = store->src[0].ssa;
            told.push_back(i);
            last[n / 16] = i;
        }
        if (told.empty()) continue;
        NIR_PASS(_, shader, nir_opt_copy_prop);
        NIR_PASS(_, shader, nir_opt_dce);
        // After the clean-up the operands may be others.
        for (auto *i : told) {
            auto *store = nir_instr_as_intrinsic(i);
            const unsigned n = unsigned(nir_intrinsic_base(store) - tellBase);
            tiles[n / 16].told[n % 16] = store->src[0].ssa;
        }
        nir_builder b = nir_builder_create(impl);
        for (unsigned id = 1; id <= mostTiles; ++id) {
            if (!last[id]) continue;
            auto &t = tiles[id].told;
            b.cursor = nir_after_instr(last[id]);
            auto fits = [&](Told start, Told count, Told all) {               // the whole tile lies in the source
                return nir_iand(&b, nir_ige_imm(&b, t[start], 0), nir_uge(&b, t[all], nir_iadd(&b, t[start], t[count])));
            };
            tiles[id].whole = nir_iand(&b, fits(Left, Columns, Width), fits(Top, Rows, Height));
        }

        // Reads that follow each other, up to the first number that is made of one of them, ask once whether all of the tile is there.
        struct Group { std::vector<nir_intrinsic_instr *> loads; std::vector<nir_instr *> later; unsigned words = 0; };
        std::vector<Group> groups;
        nir_foreach_block(block, impl) {
            Group group;
            std::set<nir_def *> fresh;
            auto close = [&] {
                if (!group.loads.empty()) groups.push_back(std::move(group));
                group = {};
                fresh.clear();
            };
            nir_foreach_instr(i, block) {
                bool uses = false;
                nir_foreach_src(i, [](nir_src *src, void *data) {
                    auto &[fresh, uses] = *static_cast<std::pair<std::set<nir_def *> *, bool *> *>(data);
                    *uses |= fresh->contains(src->ssa);
                    return true;
                }, std::array{std::pair(&fresh, &uses)}.data());
                if (uses) {
                    const bool moves = i->type == nir_instr_type_alu && (nir_op_is_vec_or_mov(nir_instr_as_alu(i)->op));
                    if (moves) { group.later.push_back(i); fresh.insert(&nir_instr_as_alu(i)->def); continue; }
                    close();
                }
                if (i->type != nir_instr_type_intrinsic) continue;
                auto *load = nir_instr_as_intrinsic(i);
                if (load->intrinsic != nir_intrinsic_load_shared || !tileOf(nir_intrinsic_access(load))) continue;
                if (!group.loads.empty() && tileOf(nir_intrinsic_access(group.loads[0])) != tileOf(nir_intrinsic_access(load))) close();
                group.loads.push_back(load);
                fresh.insert(&load->def);
            }
            close();
        }

        std::map<nir_def *, uint32_t> starts;
        for (auto &group : groups) {
            auto &tile = tiles[tileOf(nir_intrinsic_access(group.loads[0]))];
            auto &t = tile.told;
            if (!tile.whole) throw Untiled("A tile is read that nobody told of");
            const unsigned element = nir_src_as_uint(nir_src_for_ssa(t[Element])), id = tileOf(nir_intrinsic_access(group.loads[0]));
            b.cursor = nir_after_instr(&group.loads.back()->instr);
            struct Item { nir_intrinsic_instr *load; nir_def *row, *column; uint32_t rows, columns; };        // each a variable part and a constant one
            std::vector<Item> items;
            std::map<std::pair<nir_def *, unsigned>, std::array<nir_def *, 2>> parts;
            for (auto *load : group.loads) {
                uint32_t constant = nir_intrinsic_base(load) - (id << tileIdShift);
                auto rest = nir_scalar_chase_movs(nir_get_scalar(load->src[0].ssa, 0));
                while (nir_scalar_is_alu(rest) && nir_scalar_alu_op(rest) == nir_op_iadd) {
                    auto x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(rest, 0)), y = nir_scalar_chase_movs(nir_scalar_chase_alu_src(rest, 1));
                    if (nir_scalar_is_const(x)) std::swap(x, y);
                    if (!nir_scalar_is_const(y)) break;
                    constant += nir_scalar_as_uint(y);
                    rest = x;
                }
                if (nir_scalar_is_const(rest)) constant += nir_scalar_as_uint(rest), rest = nir_get_scalar(nir_imm_int(&b, 0), 0);
                auto &part = parts[{rest.def, rest.comp}];
                if (!part[0]) {
                    nir_def *all = nir_mov_scalar(&b, rest);
                    part = {nir_ushr_imm(&b, all, tileRowShift), nir_iand_imm(&b, all, (1u << tileRowShift) - 1)};
                }
                // What the variable part lacks of a row is never in the constant: every part of an address is a row and a column of its own.
                if (constant >> tileIdShift) throw Untiled("A tile is read at an unknown place");
                items.push_back({load, part[0], part[1], constant >> tileRowShift, constant & ((1u << tileRowShift) - 1)});
            }
            auto read = [&](const Item &item, bool whole) {
                const unsigned bytes = item.load->def.bit_size / 8, count = item.load->def.num_components, per = element / bytes;
                nir_def *row = nir_iadd(&b, item.row, t[Top]);
                // In units of what is read. The constant is added last, for neighbours to be known as such.
                nir_def *index = nir_iadd(&b, nir_imul(&b, row, nir_imul_imm(&b, t[Pitch], per)), nir_iadd(&b, nir_ushr_imm(&b, item.column, std::countr_zero(bytes)), nir_imul_imm(&b, t[Left], per)));
                if (item.rows) index = nir_iadd(&b, index, nir_imul_imm(&b, t[Pitch], uint64_t(item.rows) * per));
                auto *type = glsl_uintN_t_type(8 * bytes);
                auto from = [&](nir_def *at, unsigned n) {
                    auto *source = nir_build_deref_cast(&b, t[Source], nir_var_mem_global, n == 1 ? type : glsl_vector_type(glsl_get_base_type(type), n), bytes);
                    auto *place = nir_build_deref_ptr_as_array(&b, source, nir_u2u64(&b, at));
                    return nir_load_deref_with_access(&b, nir_build_deref_cast_with_alignment(&b, &place->def, nir_var_mem_global, source->type, 0, bytes, 0), gl_access_qualifier(0));
                };
                if (whole) return from(nir_iadd_imm(&b, index, item.columns / bytes), count);
                std::array<nir_def *, NIR_MAX_VEC_COMPONENTS> each;
                nir_def *there = nir_ult(&b, nir_iadd_imm(&b, row, item.rows), t[Height]);
                for (unsigned n = 0; n < count; ++n) {
                    nir_def *column = nir_iadd(&b, nir_ushr_imm(&b, nir_iadd_imm(&b, item.column, item.columns + n * bytes), std::countr_zero(element)), t[Left]);
                    nir_def *inside = nir_iand(&b, there, nir_ult(&b, column, t[Width]));
                    nir_def *value = from(nir_bcsel(&b, inside, nir_iadd_imm(&b, index, item.columns / bytes + n), nir_imm_int(&b, 0)), 1);
                    each[n] = nir_bcsel(&b, inside, value, nir_imm_intN_t(&b, 0, 8 * bytes));
                }
                return nir_vec(&b, each.data(), count);
            };
            std::vector<nir_def *> full, some, none;
            nir_push_if(&b, tile.whole);
            for (auto &item : items) full.push_back(read(item, true));
            nir_push_else(&b, nullptr);
            {
                // Whoever reads nothing reads the first element instead, if there is one.
                nir_push_if(&b, nir_iand(&b, nir_ine_imm(&b, t[Width], 0), nir_ine_imm(&b, t[Height], 0)));
                for (auto &item : items) some.push_back(read(item, false));
                nir_push_else(&b, nullptr);
                for (auto &item : items) none.push_back(nir_imm_zero(&b, item.load->def.num_components, item.load->def.bit_size));
                nir_pop_if(&b, nullptr);
                for (size_t n = 0; n < items.size(); ++n) some[n] = nir_if_phi(&b, some[n], none[n]);
            }
            nir_pop_if(&b, nullptr);
            for (size_t n = 0; n < items.size(); ++n) nir_def_rewrite_uses(&items[n].load->def, nir_if_phi(&b, full[n], some[n]));
            for (auto *i : group.later) nir_instr_move(b.cursor, i), b.cursor = nir_after_instr(i);
            for (auto &item : items) nir_instr_remove(&item.load->instr);
        }
        for (auto *i : told) nir_instr_remove(i);

        // Threads that no longer share memory need not wait for each other to.
        bool shares = false;
        std::vector<nir_instr *> barriers;
        nir_foreach_block(block, impl) nir_foreach_instr(i, block) {
            if (i->type == nir_instr_type_tex) continue;
            if (i->type != nir_instr_type_intrinsic) continue;
            auto *op = nir_instr_as_intrinsic(i);
            const std::string_view name = nir_intrinsic_infos[op->intrinsic].name;
            shares |= name.find("shared") != name.npos || name.find("atomic") != name.npos;
            if (op->intrinsic == nir_intrinsic_barrier && nir_intrinsic_memory_modes(op) == nir_var_mem_shared) barriers.push_back(i);
        }
        if (!shares) for (auto *i : barriers) nir_instr_remove(i);
        nir_progress(true, impl, nir_metadata_none);
        NIR_PASS(_, shader, nir_opt_dce);
        NIR_PASS(_, shader, nir_opt_dead_cf);
        NIR_PASS(_, shader, nir_opt_cse);
        NIR_PASS(_, shader, nir_opt_constant_folding);
    }
}

}  // namespace compiler
