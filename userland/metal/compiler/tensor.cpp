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

// MSL defers the size of tensor_inline to the back end. Only recognise the
// descriptor helper, leaving ordinary dynamic stack allocations unsupported.
bool tensorSizeFunction(const llvm::Function &f) {
    if (!f.hasFnAttribute("deferred-static-alloca-size") || !f.getReturnType()->isIntegerTy(64) || !f.arg_empty()) return false;
    for (const auto &bb : f) for (const auto &i : bb)
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(&i); call && call->getCalledFunction() &&
            call->getCalledFunction()->getName() == "air.get_descriptor_size_tensor") return true;
    return false;
}

Value emitInlineTensor(const Call &c) {
    using Plane = shader::Tensor::Plane;
    enum : unsigned { Base, Bits, Rank, Null, Extent, Stride = Extent + 16 };
    static_assert(Stride + 16 == inlineTensorWords);
    nir_builder *b = c.b();
    const auto [op, tags] = c.name.split('.');
    if (!c.count() || !c.operand(0)->getType()->isPointerTy() || c.operand(0)->getType()->getPointerAddressSpace() != Private) c.refuse();
    auto *layout = llvm::ArrayType::get(llvm::Type::getInt64Ty(c.call.getContext()), inlineTensorWords);
    auto *dst = c.t.deref(c.operand(0), layout);
    auto get = [&](nir_deref_instr *d, unsigned k) { return nir_load_deref(b, nir_build_deref_array_imm(b, d, k)); };
    auto set = [&](unsigned k, nir_def *v) {
        nir_store_deref(b, nir_build_deref_array_imm(b, dst, k), nir_u2u64(b, v), 1);
    };
    auto imm = [&](uint64_t x) { return nir_imm_int64(b, x); };
    auto bytes = [&](nir_def *n, nir_def *bits) { return nir_ishr_imm(b, nir_imul(b, n, bits), 3); };
    if (op == "is_null_private_tensor") return {nir_ine_imm(b, get(dst, Null), 0)};
    if (op == "get_rank_private_tensor") return {c.t.fit(get(dst, Rank), c.call.getType())};
    const bool init = op == "init_strided_private_tensor";
    const bool global = op == "slice_private_tensor_global_tensor";
    const bool slice = global || op == "slice_private_tensor_private_tensor";
    if (c.count() < 3 || (slice && c.count() != 5) || (init && c.count() != 6 && c.count() != 9)) c.refuse();
    const uint64_t rank = c.immediate(slice ? 2 : 1);
    if (rank > 16) c.refuse();

    // Index arrays use the descriptor's index width, independent of its element type.
    auto indices = [&](unsigned arg) -> nir_deref_instr * {
        if (llvm::isa<llvm::ConstantPointerNull>(c.operand(arg))) return nullptr;
        auto suffix = init ? tags : tags.split('.').second;
        auto width = suffix.split('.').first;
        unsigned bits = width == "i16" ? 16 : width == "i32" ? 32 : width == "i64" ? 64 : 0;
        if (!bits || !c.operand(arg)->getType()->isPointerTy() || c.operand(arg)->getType()->getPointerAddressSpace() != Private) c.refuse();
        return c.t.deref(c.operand(arg), llvm::ArrayType::get(llvm::IntegerType::get(c.call.getContext(), bits), rank));
    };
    auto index = [&](nir_deref_instr *values, unsigned i) {
        if (!values) return imm(0);
        nir_def *x = get(values, i);
        return tags.starts_with("s.") ? nir_i2i64(b, x) : nir_u2u64(b, x);
    };
    if (init) {
        // AIR's element tags are float, half, bfloat, char/uchar, short/ushort, int/uint.
        constexpr unsigned widths[] = {32, 16, 16, 8, 8, 16, 16, 32, 32};
        const auto type = c.immediate(5);
        if (type >= std::size(widths) || (c.count() == 9 && !llvm::isa<llvm::ConstantPointerNull>(c.operand(6))))
            c.refuse("uses an unsupported inline tensor element format");
        nir_def *base = c.def(2);
        set(Base, base);
        set(Bits, imm(widths[type]));
        set(Rank, imm(rank));
        // A threadgroup allocation at byte offset zero is a valid pointer.
        set(Null, base->bit_size == 64 ? nir_b2i64(b, nir_ieq_imm(b, base, 0)) :
                                        imm(llvm::isa<llvm::ConstantPointerNull>(c.operand(2))));
        auto *extent = indices(3), *stride = indices(4);
        for (unsigned i = 0; i < rank; ++i) {
            set(Extent + i, index(extent, i));
            set(Stride + i, index(stride, i));
        }
        return {};
    }
    if (slice) {
        if (!c.operand(1)->getType()->isPointerTy() || c.operand(1)->getType()->getPointerAddressSpace() != (global ? Device : Private)) c.refuse();
        auto *src = global ? nullptr : c.t.deref(c.operand(1), layout);
        auto read = [&](unsigned k, size_t offset, unsigned bits = 64) {
            if (src) return get(src, k);
            nir_def *at = nir_iadd_imm(b, c.def(1), offset);
            return nir_u2u64(b, nir_load_global(b, 1, bits, at, .access = ACCESS_NON_WRITEABLE, .align_mul = bits / 8));
        };
        auto *origin = indices(3), *extent = indices(4);
        nir_def *base = read(Base, offsetof(Plane, address)), *bits = read(Bits, offsetof(Plane, elementBits), 32);
        nir_def *start = imm(0);
        for (unsigned i = 0; i < rank; ++i) {
            nir_def *axis = index(origin, i);
            nir_def *stride = read(Stride + i, offsetof(Plane, stride) + i * sizeof(uint64_t));
            start = nir_iadd(b, start, nir_imul(b, stride, axis));
            set(Extent + i, extent ? index(extent, i) :
                nir_isub(b, read(Extent + i, offsetof(Plane, extent) + i * sizeof(uint64_t)), axis));
            set(Stride + i, stride);
        }
        set(Base, nir_iadd(b, base, bytes(start, bits)));
        set(Bits, bits);
        set(Rank, imm(rank));
        set(Null, global ? nir_b2i64(b, nir_ieq_imm(b, base, 0)) : get(src, Null));
        return {};
    }

    const bool pointer = op == "get_data_pointer_private_tensor";
    if (c.count() != 3 && (c.count() != (pointer ? 5 : 4) || c.immediate(c.count() - 1))) c.refuse();
    if (pointer) {
        nir_def *base = get(dst, Base);
        if (auto *at = indices(2)) {
            nir_def *start = imm(0);
            for (unsigned i = 0; i < rank; ++i)
                start = nir_iadd(b, start, nir_imul(b, index(at, i), get(dst, Stride + i)));
            base = nir_iadd(b, base, bytes(start, get(dst, Bits)));
        }
        return {nir_u2uN(b, base, c.t.pointerBits(c.call.getType()))};
    }
    if (!rank) c.refuse();
    unsigned first = op == "get_extent_private_tensor" ? Extent : Stride;
    // Use constant dereferences so small descriptors stay in registers.
    nir_def *value = get(dst, first);
    for (unsigned i = 1; i < rank; ++i)
        value = nir_bcsel(b, nir_ieq_imm(b, c.def(2), i), get(dst, first + i), value);
    if (op == "get_stride_bytes_private_tensor") value = bytes(value, get(dst, Bits));
    return {c.t.fit(value, c.call.getType())};
}

}  // namespace compiler
