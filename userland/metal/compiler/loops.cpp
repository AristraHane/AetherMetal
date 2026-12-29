// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "loops.h"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/AssumptionCache.h>
#include <llvm/Analysis/CodeMetrics.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/OptimizationRemarkEmitter.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/Analysis/TargetLibraryInfo.h>
#include <llvm/Analysis/TargetTransformInfo.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/LoopSimplify.h>
#include <llvm/Transforms/Utils/LoopUtils.h>
#include <llvm/Transforms/Utils/UnrollLoop.h>

#include <bit>

namespace compiler {
namespace {

constexpr unsigned mostHinted = 8;                     // turns at once where the program asks for a number of them
constexpr unsigned mostWork = 400;                     // instructions of a loop that takes several
constexpr unsigned littleWork = 40, someWork = 100;    // of one turn, to take four or two of them unasked
constexpr unsigned mesaTurns = 32;                     // a loop of a known number of turns that Mesa undoes altogether

// How many turns the loop should take at once; one for a loop that is best left alone.
unsigned turnsOf(const llvm::Loop &loop, llvm::ScalarEvolution &evolution) {
    if (llvm::hasDisableAllTransformsHint(&loop) || llvm::getBooleanLoopAttribute(&loop, "llvm.loop.unroll.disable") ||
        llvm::getBooleanLoopAttribute(&loop, "llvm.loop.unroll.full")) return 1;
    if (!loop.isLoopExiting(loop.getLoopLatch()) || !loop.getUniqueExitBlock() || !loop.getExitingBlock()) return 1;
    if (const unsigned known = evolution.getSmallConstantTripCount(&loop); known && known <= mesaTurns) return 1;
    unsigned work = 0;
    for (const llvm::BasicBlock *block : loop.blocks())
        for (const llvm::Instruction &i : *block) {
            if (const auto *call = llvm::dyn_cast<llvm::CallBase>(&i)) {
                if (call->isConvergent() || call->cannotDuplicate() || !call->getCalledFunction() || !call->getCalledFunction()->isDeclaration()) return 1;
                if (llvm::isa<llvm::DbgInfoIntrinsic>(call) || call->getCalledFunction()->getName().starts_with("llvm.lifetime")) continue;
            }
            if (llvm::isa<llvm::AllocaInst>(i)) return 1;
            work += !llvm::isa<llvm::PHINode, llvm::BranchInst, llvm::GetElementPtrInst, llvm::BitCastInst, llvm::ZExtInst, llvm::SExtInst>(i);
        }
    unsigned turns = work <= littleWork ? 4 : work <= someWork ? 2 : 1;
    if (const auto asked = llvm::getOptionalIntLoopAttribute(&loop, "llvm.loop.unroll.count"); asked && *asked > 0)
        turns = std::bit_ceil(std::min<unsigned>(*asked, mostHinted));
    while (turns > 1 && turns * work > mostWork) turns /= 2;
    return turns;
}

void spreadLoops(llvm::Function &function) {
    llvm::DominatorTree dominators(function);
    llvm::LoopInfo loops(dominators);
    if (loops.empty()) return;
    llvm::AssumptionCache assumptions(function);
    llvm::TargetLibraryInfoImpl library{llvm::Triple(function.getParent()->getTargetTriple())};
    library.disableAllFunctions();
    llvm::TargetLibraryInfo known(library);
    llvm::ScalarEvolution evolution(function, known, assumptions, dominators, loops);
    llvm::TargetTransformInfo target(function.getDataLayout());
    llvm::OptimizationRemarkEmitter remarks(&function);
    llvm::SmallVector<llvm::Loop *> innermost;
    for (llvm::Loop *loop : loops.getLoopsInPreorder()) if (loop->isInnermost()) innermost.push_back(loop);
    for (llvm::Loop *loop : innermost) {
        // First ask, for a loop that stays as it was should not even change its shape.
        if (!loop->getLoopLatch() || turnsOf(*loop, evolution) < 2) continue;
        llvm::Loop *outermost = loop->getOutermostLoop();
        llvm::simplifyLoop(loop, &dominators, &loops, &evolution, &assumptions, nullptr, false);
        llvm::formLCSSARecursively(*outermost, dominators, &loops, &evolution);
        llvm::UnrollLoopOptions options{};
        options.Count = loop->isLoopSimplifyForm() ? turnsOf(*loop, evolution) : 1;
        options.Runtime = true;
        options.SCEVExpansionBudget = 16;
        if (options.Count < 2) continue;
        llvm::UnrollLoop(loop, options, &loops, &evolution, &dominators, &assumptions, &target, &remarks, true);
    }
}

// Replaces what the function is handed, and whatever becomes known by that.
void settle(llvm::Argument &argument, llvm::ArrayRef<uint32_t> numbers) {
    auto *type = argument.getType();
    llvm::Constant *known;
    if (auto *vector = llvm::dyn_cast<llvm::FixedVectorType>(type)) {
        llvm::SmallVector<llvm::Constant *> each;
        for (unsigned i = 0; i < vector->getNumElements(); ++i) each.push_back(llvm::ConstantInt::get(vector->getElementType(), i < numbers.size() ? numbers[i] : 1));
        known = llvm::ConstantVector::get(each);
    } else known = llvm::ConstantInt::get(type, numbers[0]);
    llvm::SmallVector<llvm::WeakTrackingVH> users;
    for (llvm::User *user : argument.users()) users.push_back(user);
    argument.replaceAllUsesWith(known);
    for (auto &user : users)
        if (auto *i = llvm::dyn_cast_or_null<llvm::Instruction>(user))
            if (auto *simpler = llvm::simplifyInstruction(i, llvm::SimplifyQuery(i->getDataLayout(), i))) llvm::replaceAndRecursivelySimplify(i, simpler);
}

}  // namespace

uint32_t settleSize(const EntryPoint &entry, const shader::CompileKey &key, bool &asks) {
    if (entry.stage != shader::Stage::Compute || key.tile) return 0;
    const uint16_t *size = key.threads[0] ? key.threads : entry.threads;
    const uint32_t threads[] = {size[0], size[1], size[2]}, all = threads[0] * threads[1] * threads[2];
    uint32_t assumed = 0;
    for (const Input &input : entry.inputs) {
        if (!input.argument || input.argument->use_empty() || !input.argument->getType()->isIntOrIntVectorTy()) continue;
        const auto kind = input.kind();
        const bool here = kind == "threads_per_threadgroup";
        if (!here && kind != "dispatch_threads_per_threadgroup") continue;
        if (!all) asks = true;
        if (!all || (here && key.refuted & shader::WholeGroups)) continue;
        if (here) assumed |= shader::WholeGroups;
        settle(*input.argument, threads);
    }
    return assumed;
}

void spreadLoops(llvm::Module &module) {
    for (llvm::Function &function : module) if (!function.isDeclaration()) spreadLoops(function);
}

}  // namespace compiler
