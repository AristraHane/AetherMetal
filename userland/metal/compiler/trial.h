// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Carries out threads of a function here, with numbers at random, to see whether it does what it seems to do.
#pragma once
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <map>
#include <vector>

namespace compiler::trial {

using llvm::dyn_cast, llvm::isa, llvm::cast;

struct Unfit {};                                       // the function is not one of these, or not surely
inline void need(bool is) { if (!is) throw Unfit(); }

inline llvm::StringRef builtinOf(const llvm::Value *v) {
    auto *call = dyn_cast<llvm::CallInst>(v);
    auto *f = call ? call->getCalledFunction() : nullptr;
    return f && f->isDeclaration() ? f->getName() : "";
}
inline bool waits(const llvm::Instruction &i) { return builtinOf(&i) == "air.wg.barrier"; }
inline bool multiplies(const llvm::Instruction &i) { return builtinOf(&i).starts_with("air.simdgroup_matrix_8x8_multiply_accumulate."); }

// Which numbers of a matrix a thread has: two neighbours of a row (products.h).
inline unsigned rowOf(unsigned lane) { return (lane >> 1 & 3) | (lane >> 2 & 4); }
inline unsigned pairOf(unsigned lane) { return (lane & 1) | (lane >> 2 & 2); }
inline unsigned laneOf(unsigned row, unsigned pair) { return (pair & 1) | (row & 3) << 1 | (pair & 2) << 2 | (row & 4) << 2; }

struct Cell { uint64_t bits = 0; double number = 0; bool known = false; };
using Number = llvm::SmallVector<Cell, 4>;

inline uint64_t scramble(uint64_t x) {
    x += 0x9e3779b97f4a7c15; x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9; x = (x ^ x >> 27) * 0x94d049bb133111eb;
    return x ^ x >> 31;
}

struct World {
    const llvm::DataLayout &layout;
    uint64_t seed;
    uint64_t least = 1;                                // of the integers in buffers
    std::map<uint64_t, uint64_t> set;                  // but these
    std::map<uint64_t, Cell> shared;

    // What a buffer holds.
    Cell at(uint64_t address, llvm::Type *type) const {
        if (auto found = set.find(address); found != set.end()) return {found->second, 0, true};
        const uint64_t x = scramble(address ^ seed);
        if (type->isIntegerTy()) return {least + x % 4000, 0, true};
        need(type->isHalfTy() || type->isFloatTy());
        return {0, double(x % 4001) / 2000 - 1, true};
    }
};

// Where a buffer is.
inline uint64_t placeOf(const llvm::Argument *argument) { return uint64_t(argument->getArgNo() + 1) << 48; }

struct Run {
    World &world;
    llvm::DenseMap<const llvm::Value *, Number> values;                      // the caller sets those of the arguments that are no buffers
    std::map<uint64_t, Cell> own;
    std::vector<std::pair<uint64_t, Cell>> written;    // to buffers
    const llvm::Type *writes = nullptr;
    const llvm::BasicBlock *block, *from = nullptr, *end = nullptr;
    llvm::BasicBlock::const_iterator here;
    unsigned steps = 0;
    bool first = true;                                 // of its simdgroup, for what one thread does for all

    Run(World &world, const llvm::Function &function) : world(world), block(&function.getEntryBlock()), here(block->begin()) {}

    static uint64_t cut(uint64_t x, const llvm::Type *type) { const unsigned n = type->getScalarSizeInBits(); return type->isPtrOrPtrVectorTy() || n >= 64 ? x : x & ((1ull << n) - 1); }
    static int64_t wide(const Cell &x, const llvm::Type *type) { const unsigned n = 64 - type->getScalarSizeInBits(); return int64_t(x.bits << n) >> n; }

    // Of a matrix, the two that the thread has.
    static unsigned widthOf(const llvm::Type *type) { auto *vector = dyn_cast<llvm::FixedVectorType>(type); return !vector ? 1 : vector->getNumElements() == 64 ? 2 : vector->getNumElements(); }

    Number of(const llvm::Value *v) {
        if (auto found = values.find(v); found != values.end()) return found->second;
        auto *vector = dyn_cast<llvm::FixedVectorType>(v->getType());
        const unsigned n = widthOf(v->getType());
        Number result(n);
        if (auto *constant = dyn_cast<llvm::Constant>(v)) {
            for (unsigned i = 0; i < n; ++i) {
                auto *element = vector ? constant->getAggregateElement(i) : constant;
                if (auto *integer = dyn_cast_or_null<llvm::ConstantInt>(element)) result[i] = {integer->getZExtValue(), 0, true};
                else if (auto *real = dyn_cast_or_null<llvm::ConstantFP>(element)) { auto x = real->getValueAPF(); bool lost; x.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &lost); result[i] = {0, x.convertToDouble(), true}; }
            }
        } else if (auto *argument = dyn_cast<llvm::Argument>(v)) {
            if (argument->getType()->isPointerTy()) result[0] = {placeOf(argument), 0, true};
        }
        return result;
    }

    Number binary(const llvm::Instruction &i) {
        using I = llvm::Instruction;
        const Number x = of(i.getOperand(0)), y = of(i.getOperand(1));
        auto *type = i.getType();
        Number r(x.size());
        for (size_t n = 0; n < x.size(); ++n) {
            r[n].known = x[n].known && y[n].known;
            const uint64_t a = x[n].bits, b = y[n].bits;
            const double p = x[n].number, q = y[n].number;
            switch (i.getOpcode()) {
            case I::Add: r[n].bits = a + b; break;
            case I::Sub: r[n].bits = a - b; break;
            case I::Mul: r[n].bits = a * b; break;
            case I::And: r[n].bits = a & b; break;
            case I::Or: r[n].bits = a | b; break;
            case I::Xor: r[n].bits = a ^ b; break;
            case I::Shl: r[n].bits = b < 64 ? a << b : 0; break;
            case I::LShr: r[n].bits = b < 64 ? a >> b : 0; break;
            case I::AShr: r[n].bits = uint64_t(wide(x[n], type) >> std::min<uint64_t>(b, 63)); break;
            case I::FAdd: r[n].number = p + q; break;
            case I::FSub: r[n].number = p - q; break;
            case I::FMul: r[n].number = p * q; break;
            default: throw Unfit();
            }
            r[n].bits = cut(r[n].bits, type);
        }
        return r;
    }

    Number carryOut(const llvm::Instruction &i) {
        if (auto *op = dyn_cast<llvm::BinaryOperator>(&i)) return binary(*op);
        if (auto *op = dyn_cast<llvm::CastInst>(&i)) {
            Number x = of(op->getOperand(0));
            need(!isa<llvm::BitCastInst>(op) || op->getType()->isPointerTy());
            for (auto &n : x) {
                if (isa<llvm::SExtInst>(op)) n.bits = cut(uint64_t(wide(n, op->getSrcTy())), op->getType());
                else if (isa<llvm::TruncInst>(op)) n.bits = cut(n.bits, op->getType());
                else need(isa<llvm::ZExtInst>(op) || isa<llvm::BitCastInst>(op) || isa<llvm::FPExtInst>(op) || isa<llvm::FPTruncInst>(op));
            }
            return x;
        }
        if (auto *op = dyn_cast<llvm::GetElementPtrInst>(&i)) {
            Number r = of(op->getPointerOperand());
            llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
            llvm::APInt constant(64, 0);
            need(r.size() == 1 && cast<llvm::GEPOperator>(op)->collectOffset(world.layout, 64, variable, constant));
            r[0].bits += constant.getZExtValue();
            for (auto &[index, scale] : variable) {
                const Number x = of(index);
                r[0].bits += uint64_t(wide(x[0], index->getType())) * scale.getZExtValue();
                r[0].known &= x[0].known;
            }
            return r;
        }
        if (auto *op = dyn_cast<llvm::ICmpInst>(&i)) {
            const Number x = of(op->getOperand(0)), y = of(op->getOperand(1));
            need(op->getOperand(0)->getType()->isIntegerTy());
            const llvm::APInt a(64, uint64_t(op->isSigned() ? wide(x[0], op->getOperand(0)->getType()) : int64_t(x[0].bits))), b(64, uint64_t(op->isSigned() ? wide(y[0], op->getOperand(0)->getType()) : int64_t(y[0].bits)));
            return {{llvm::ICmpInst::compare(a, b, op->getPredicate()), 0, x[0].known && y[0].known}};
        }
        if (auto *op = dyn_cast<llvm::SelectInst>(&i)) {
            const Number x = of(op->getCondition());
            need(x.size() == 1 && x[0].known);
            return of(x[0].bits ? op->getTrueValue() : op->getFalseValue());
        }
        if (auto *op = dyn_cast<llvm::ExtractElementInst>(&i)) { const Number at = of(op->getIndexOperand()); need(at[0].known); const Number x = of(op->getVectorOperand()); need(at[0].bits < x.size()); return {x[at[0].bits]}; }
        if (auto *op = dyn_cast<llvm::InsertElementInst>(&i)) { const Number at = of(op->getOperand(2)); need(at[0].known); Number x = of(op->getOperand(0)); need(at[0].bits < x.size()); x[at[0].bits] = of(op->getOperand(1))[0]; return x; }
        if (auto *op = dyn_cast<llvm::ShuffleVectorInst>(&i)) {
            const Number x = of(op->getOperand(0)), y = of(op->getOperand(1));
            Number r;
            for (int n : op->getShuffleMask().take_front(widthOf(op->getType()))) r.push_back(n < 0 ? Cell() : size_t(n) < x.size() ? x[size_t(n)] : y[size_t(n) - x.size()]);
            return r;
        }
        auto access = [&](const llvm::Value *pointer, llvm::Type *type, auto each) {
            const Number at = of(pointer);
            need(at[0].known);
            const uint64_t size = world.layout.getTypeStoreSize(type->getScalarType());
            for (unsigned n = 0; n < widthOf(type); ++n) each(n, at[0].bits + n * size);
        };
        if (auto *op = dyn_cast<llvm::LoadInst>(&i)) {
            Number r;
            const unsigned space = op->getPointerAddressSpace();
            need(!op->getType()->getScalarType()->isBFloatTy());
            access(op->getPointerOperand(), op->getType(), [&](unsigned, uint64_t at) { r.push_back(space == 1 || space == 2 ? world.at(at, op->getType()->getScalarType()) : space == 3 ? world.shared[at] : own[at]); });
            return r;
        }
        if (auto *op = dyn_cast<llvm::StoreInst>(&i)) {
            const Number x = of(op->getValueOperand());
            const unsigned space = op->getPointerAddressSpace();
            need(space == 0 || space == 1 || space == 3);
            auto *type = op->getValueOperand()->getType()->getScalarType();
            if (space == 1) { need(!writes || writes == type); writes = type; }
            access(op->getPointerOperand(), op->getValueOperand()->getType(), [&](unsigned n, uint64_t at) { if (space == 1) written.push_back({at, x[n]}); else (space ? world.shared : own)[at] = x[n]; });
            return {};
        }
        if (isa<llvm::AllocaInst>(i)) return {{uint64_t(1 + values.size()) << 32, 0, true}};
        auto *call = dyn_cast<llvm::CallInst>(&i);
        need(call);
        if (isa<llvm::AssumeInst>(call) || isa<llvm::LifetimeIntrinsic>(call)) return {};
        const auto name = builtinOf(call);
        if (name == "air.simdgroup.barrier") return {};
        if (name == "air.min.u.i32") { const Cell x = of(call->getArgOperand(0))[0], y = of(call->getArgOperand(1))[0]; return {{std::min(x.bits, y.bits), 0, x.known && y.known}}; }
        if (name == "air.is_null_simdgroup_event") return {{0, 0, true}};
        if (name == "air.wait_simdgroup_events") return {};
        if (name.starts_with("air.simdgroup_matrix_8x8_init_diag.")) { const Cell x = of(call->getArgOperand(0))[0]; need(x.known && !x.number); return Number(2, x); }
        if (name.starts_with("air.simdgroup_async_copy_2d.p3i8.p1i8")) { if (first) fetch(*call); return {{1, 0, true}}; }
        if (name.starts_with("air.is_uniform.")) return {{1, 0, true}};
        if (name.starts_with("air.fma.")) {
            Number x = of(call->getArgOperand(0));
            const Number y = of(call->getArgOperand(1)), z = of(call->getArgOperand(2));
            for (size_t n = 0; n < x.size(); ++n) x[n] = {0, x[n].number * y[n].number + z[n].number, x[n].known && y[n].known && z[n].known};
            return x;
        }
        need(name.starts_with("air.convert.f.") && call->getArgOperand(0)->getType()->isFPOrFPVectorTy());                     // between lengths
        return of(call->getArgOperand(0));
    }

    // A tile of a buffer, of which some may lie outside: that is zero.
    void fetch(const llvm::CallInst &call) {
        auto word = [&](unsigned n, unsigned e = 0) { const Number x = of(call.getArgOperand(n)); need(x[e].known); return x[e].bits; };
        const uint64_t size = word(0), to = word(2), toPitch = word(3), width = word(5), height = word(5, 1), at = word(6), pitch = word(7);
        need((size == 2 || size == 4) && word(4) == 1 && word(8) == 1 && !word(11) && width * height <= 65536);
        auto *type = size == 2 ? llvm::Type::getHalfTy(call.getContext()) : llvm::Type::getFloatTy(call.getContext());
        for (uint64_t y = 0; y < height; ++y) for (uint64_t x = 0; x < width; ++x) {
            const uint64_t u = x + word(10), v = y + word(10, 1);
            world.shared[to + (y * toPitch + x) * size] = u < word(9) && v < word(9, 1) ? world.at(at + (v * pitch + u) * size, type) : Cell{0, 0, true};
        }
    }

    // What V will be at the start, where nothing but that decides it.
    Number find(const llvm::Value *v) {
        auto *i = dyn_cast<llvm::Instruction>(v);
        if (!i || values.contains(v)) return of(v);
        need(!isa<llvm::PHINode>(i));
        for (auto &operand : i->operands()) if (!isa<llvm::Function>(operand)) find(operand);
        return values[v] = carryOut(*i);
    }

    // Goes on to the next barrier or product, and returns that; null at the end.
    const llvm::Instruction *next() {
        for (;; ++steps) {
            need(steps < 200000);
            const llvm::Instruction &i = *here;
            if (i.isTerminator()) {
                if (isa<llvm::ReturnInst>(i)) return nullptr;
                auto *branch = dyn_cast<llvm::BranchInst>(&i);
                need(branch);
                unsigned to = 0;
                if (branch->isConditional()) { const Number x = of(branch->getCondition()); need(x[0].known); to = !x[0].bits; }
                from = block;
                block = branch->getSuccessor(to);
                std::vector<std::pair<const llvm::Value *, Number>> incoming;
                for (auto &phi : block->phis()) incoming.push_back({&phi, of(phi.getIncomingValueForBlock(from))});
                for (auto &[phi, value] : incoming) values[phi] = std::move(value);
                here = block->getFirstNonPHIIt();
                continue;
            }
            ++here;
            if (waits(i)) return &i;
            if (block == end) return nullptr;
            if (multiplies(i)) return &i;
            values[&i] = carryOut(i);
        }
    }
    uint64_t integer(const llvm::Value *v) { if (!v) return 0; const Number x = of(v); need(x[0].known); return x[0].bits; }
};

}  // namespace compiler::trial
