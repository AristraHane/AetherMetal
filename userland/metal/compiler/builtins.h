// SPDX-License-Identifier: BSD-2-Clause-Patent
// The functions AIR leaves to the back end, air.* and llvm.*. One table names them all; a call that is not in it is refused.
#pragma once
#include "translator.h"

namespace compiler {

struct Call {
    Translator &t;
    const llvm::CallInst &call;
    llvm::StringRef name;                              // without its "air."

    nir_builder *b() const { return &t.b; }
    unsigned count() const { return call.arg_size(); }
    const llvm::Value *operand(unsigned i) const { return call.getArgOperand(i); }
    nir_def *def(unsigned i) const { return t.def(operand(i)); }
    std::optional<uint64_t> constant(unsigned i) const;
    uint64_t immediate(unsigned i) const;              // refuses what is not constant
    [[noreturn]] void refuse(const std::string &why = "is not supported") const;
};

Value emitBuiltin(Translator &, const llvm::CallInst &, llvm::StringRef name);

// from and to: 'u', 's' or 'f'. A one-bit integer is a NIR boolean.
nir_def *convertNumber(nir_builder *, nir_def *, char from, char to, unsigned bits);
nir_def *convertFloat(nir_builder *, nir_def *, const llvm::Type *from, const llvm::Type *to);        // bfloat is 16 bits of integer

// texture.cpp
Value emitTexture(const Call &);

// imageblock.cpp
Value storeExplicitMask(const Call &);
Value loadImageblock(const Call &);
Value storeImageblock(const Call &);
Value imageblockData(const Call &);
Value imageblockSize(const Call &);
Value writeSlice(const Call &);

// tensor.cpp: a tensor argument and its shape, strides and element pointers
Value emitTensor(const Call &);
Value emitInlineTensor(const Call &);
// A private descriptor holds a base, element width, rank, null flag, extents and strides.
constexpr unsigned inlineTensorWords = 4 + 2 * 16;
bool tensorSizeFunction(const llvm::Function &);

// simd_copy.cpp: cooperative copies between threadgroup and device memory
Value emitSimdCopy(const Call &);
Value emitSimdWait(const Call &);

// matrices.cpp: air.simdgroup_matrix_*
Value emitMatrix(const Call &);

// mesh.cpp: air.set_*_mesh and air.set_threadgroups_per_grid_mesh_properties
Value emitMesh(const Call &);

// commands.cpp: air.*_render_command, air.*_compute_command and air.get_size_command_buffer
Value emitCommand(const Call &);

}  // namespace compiler
