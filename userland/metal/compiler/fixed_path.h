// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Recognize small pure calls whose entire control path follows from integer
// literals. Do not emit any instructions until the whole path is known.
#pragma once
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>

#include <cstdint>
#include <optional>

namespace compiler::fixed_path {
using Blocks = llvm::SmallVector<const llvm::BasicBlock *, 16>;

inline bool integerType(const llvm::Type *t) {
    return t->isIntegerTy(1) || t->isIntegerTy(8) || t->isIntegerTy(16) ||
           t->isIntegerTy(32) || t->isIntegerTy(64);
}

inline bool resultType(llvm::Type *t) {
    if (integerType(t)) return true;
    if (auto *vec = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
        if (vec->getNumElements() > 4) return false;
        t = vec->getElementType();
    }
    return t->isHalfTy() || t->isFloatTy();
}

// A single budget covers all the decisions in the call, including repeated
// visits to shared subexpressions. Never reason about a non-integer value.
template <typename Resolve>
static llvm::ConstantInt *integer(const llvm::Value *value, const Resolve &resolve,
                                  const llvm::DataLayout &layout, unsigned &budget, unsigned depth) {
    using namespace llvm;
    if (!depth || !budget || !integerType(value->getType())) return nullptr;
    --budget;
    if (auto *literal = dyn_cast<ConstantInt>(value))
        return ConstantInt::get(cast<IntegerType>(value->getType()), literal->getZExtValue());
    if (auto *arg = dyn_cast<Argument>(value)) {
        auto bits = resolve(*arg);
        if (!bits) return nullptr;
        return ConstantInt::get(cast<IntegerType>(value->getType()), *bits);
    }
    const auto *i = dyn_cast<Instruction>(value);
    if (!i || i->hasPoisonGeneratingAnnotations()) return nullptr;
    using I = Instruction;
    switch (i->getOpcode()) {
        case I::ICmp: case I::And: case I::Or: case I::Xor:
        case I::Add: case I::Sub: case I::Mul:
        case I::LShr: case I::AShr: case I::Shl:
        case I::Trunc: case I::ZExt: case I::SExt: break;
        default: return nullptr;
    }
    SmallVector<llvm::Constant *, 2> operands;
    for (const auto &op : i->operands()) {
        auto *c = integer(op.get(), resolve, layout, budget, depth - 1);
        if (!c) return nullptr;
        operands.push_back(c);
    }
    // Poison and undef are not ConstantInt. Do not let the constant folder
    // choose between multiple possible results.
    return dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(i, operands, layout, nullptr, false));
}

template <typename Resolve>
static std::optional<Blocks> find(const llvm::Function &function, const llvm::DataLayout &layout,
                                  const Resolve &resolve) {
    using namespace llvm;
    if (function.empty() || function.isVarArg() || !resultType(function.getReturnType())) return {};
    // Include the untaken branches in the side-effect check. Keep resource
    // tracking, convergence requirements and synchronization on the full path.
    unsigned blocks = 0, instructions = 0;
    for (const auto &bb : function) {
        if (++blocks > 64) return {};
        for (const auto &i : bb) {
            if (++instructions > 256 || i.mayReadOrWriteMemory() || i.mayHaveSideEffects() || isa<AllocaInst>(i)) return {};
            if (const auto *call = dyn_cast<CallBase>(&i)) {
                const auto *target = call->getCalledFunction();
                if (!target || target == &function || call->isConvergent() || call->cannotDuplicate() ||
                    call->hasOperandBundles() || call->getFunctionType() != target->getFunctionType()) return {};
            }
        }
    }
    Blocks path;
    unsigned budget = 128;
    const BasicBlock *bb = &function.getEntryBlock();
    while (bb && path.size() < blocks && !is_contained(path, bb)) {
        for (const auto &phi : bb->phis()) {
            if (path.empty() || !resultType(phi.getType())) return {};
            const int incoming = phi.getBasicBlockIndex(path.back());
            if (incoming < 0 || isa<UndefValue>(phi.getIncomingValue(unsigned(incoming)))) return {};
        }
        path.push_back(bb);
        const auto *end = bb->getTerminator();
        if (!end) return {};
        if (const auto *ret = dyn_cast<ReturnInst>(end)) {
            if (!ret->getReturnValue() || isa<UndefValue>(ret->getReturnValue())) return {};
            return path;
        }
#if LLVM_VERSION_MAJOR >= 23
        if (!isa<CondBrInst, UncondBrInst>(end)) return {};
#else
        if (!isa<BranchInst>(end)) return {};
#endif
        unsigned next = 0;
        if (end->getNumSuccessors() == 2) {
            auto *choice = integer(end->getOperand(0), resolve, layout, budget, 24);
            if (!choice) return {};
            next = choice->isZero();
        }
        bb = end->getSuccessor(next);
    }
    return {};
}
}  // namespace compiler::fixed_path
