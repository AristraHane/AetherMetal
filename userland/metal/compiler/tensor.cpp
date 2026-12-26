// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

// Tensor handles in buffer slots point to immutable shader::Tensor descriptors. The ordinary
// load/store lowering handles the element itself once we have computed its address.
#include "builtins.h"

namespace compiler {

Value emitTensor(const Call &c) {
    using Plane = shader::Tensor::Plane;
    nir_builder *b = c.b();
    const auto [op, tags] = c.name.split('.');
    if (!c.count() || !c.operand(0)->getType()->isPointerTy()) c.refuse();
    nir_def *descriptor = c.def(0);
    if (descriptor->bit_size != 64) c.refuse();
    auto read = [&](nir_def *base, size_t offset, unsigned bits = 64) {
        return nir_load_global(b, 1, bits, nir_iadd_imm(b, base, offset),
                               .access = gl_access_qualifier(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER), .align_mul = bits / 8);
    };
    if (op == "get_unique_identifier_global_tensor") return {descriptor};
    if (op == "get_rank_global_tensor") return {nir_u2u16(b, read(descriptor, offsetof(shader::Tensor, rank), 32))};

    // MSL 4.0 names only the data plane. In 4.1 the last argument selects data or scales.
    const bool pointer = op == "get_data_pointer_global_tensor";
    if (c.count() != 3 && c.count() != (pointer ? 5 : 4)) c.refuse();
    const uint64_t rank = c.immediate(1), which = c.count() == 3 ? 0 : c.immediate(c.count() - 1);
    if (rank > 16 || which > 1) c.refuse();
    nir_def *plane = nir_iadd_imm(b, descriptor, which * sizeof(Plane));
    auto bitsToBytes = [&](nir_def *elements) {
        nir_def *bits = nir_u2u64(b, read(plane, offsetof(Plane, elementBits), 32));
        return nir_ishr_imm(b, nir_imul(b, elements, bits), 3);
    };
    if (!pointer) {
        if (!rank || !c.operand(2)->getType()->isIntegerTy()) c.refuse();
        nir_def *dimension = nir_umin_imm(b, nir_u2u32(b, c.def(2)), rank - 1);
        nir_def *at = nir_iadd(b, plane, nir_imul_imm(b, nir_u2u64(b, dimension), sizeof(uint64_t)));
        nir_def *value = read(at, op == "get_extent_global_tensor" ? offsetof(Plane, extent) : offsetof(Plane, stride));
        if (op == "get_stride_bytes_global_tensor") value = bitsToBytes(value);
        return {c.t.fit(value, c.call.getType())};
    }

    nir_def *base = read(plane, offsetof(Plane, address));
    if (!rank || llvm::isa<llvm::ConstantPointerNull>(c.operand(2))) return {base};
    // AIR passes the coordinates in an array in private memory. Its element type, including
    // signedness, is encoded in the builtin's suffix, independently of the tensor element type.
    const auto [sign, rest] = tags.split('.');
    const auto [width, space] = rest.split('.');
    const unsigned bits = width == "i16" ? 16 : width == "i32" ? 32 : width == "i64" ? 64 : 0;
    if (!bits || (sign != "s" && sign != "u") || (space != "global" && space != "constant") ||
        !c.operand(2)->getType()->isPointerTy()) c.refuse();
    auto *indexType = llvm::IntegerType::get(c.call.getContext(), bits);
    auto *indices = c.t.deref(c.operand(2), llvm::ArrayType::get(indexType, rank));
    nir_def *elements = nir_imm_int64(b, 0);
    for (unsigned i = 0; i < rank; ++i) {
        nir_def *index = nir_load_deref(b, nir_build_deref_array_imm(b, indices, i));
        nir_def *wide = sign == "s" ? nir_i2i64(b, index) : nir_u2u64(b, index);
        nir_def *stride = read(plane, offsetof(Plane, stride) + i * sizeof(uint64_t));
        elements = nir_iadd(b, elements, nir_imul(b, wide, stride));
    }
    return {nir_iadd(b, base, bitsToBytes(elements))};
}

}  // namespace compiler
