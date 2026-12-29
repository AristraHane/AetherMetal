// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

namespace compiler {

// Whether all threads of a dispatch have the same value wherever they ask for it, as far as STEPS tell.
bool sameForAll(nir_def *value, int &steps);

// Recover integer words reconstructed from their own bytes or halfwords.
void mendNumbers(nir_shader *);

// Orders sums, addresses above all: first what differs between threads, then what is the same for all of them, then the constant. Elements
// that are a fixed way apart share the first part, and the second is computed once, ahead of the shader.
void orderSums(nir_shader *);

}  // namespace compiler
