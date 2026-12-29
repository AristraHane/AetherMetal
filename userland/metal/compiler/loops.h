// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "air.h"

namespace compiler {

// Puts the size of a threadgroup into a compute function, where it is known: loops over it can be undone then. Returns the
// shader::Assumptions that takes. ASKS becomes true if the function would like to know and cannot.
uint32_t settleSize(const EntryPoint &, const shader::CompileKey &, bool &asks);

// Has the innermost loops that turn as often as only a dispatch can say take several turns at once. A thread waits for each load and each
// branch of such a loop, and what it waits for it has to do nothing meanwhile but the other turns.
void spreadLoops(llvm::Module &);

}  // namespace compiler
