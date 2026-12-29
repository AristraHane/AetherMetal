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

static constexpr unsigned scaledTensorWords = inlineTensorWords + 1 + 16;

static bool queriesScale(const llvm::CallInst &call) {
    const auto *f = call.getCalledFunction();
    if (!f) return false;
    const auto name = f->getName();
    const bool pointer = name.starts_with("air.get_data_pointer_private_tensor.");
    if (!pointer && !name.starts_with("air.get_extent_private_tensor.") &&
        !name.starts_with("air.get_stride_private_tensor.") && !name.starts_with("air.get_stride_bytes_private_tensor.")) return false;
    if (call.arg_size() != (pointer ? 5u : 4u)) return false;
    const auto *plane = llvm::dyn_cast<llvm::ConstantInt>(call.getArgOperand(call.arg_size() - 1));
    return plane && plane->isOne();
}

// The deferred allocation and every view of it must agree, including across
// inlined calls. Leave the original descriptor alone unless the module actually
// queries a private scale plane. The handle in shader::Tensor does not change.
unsigned Translator::tensorWords() {
    if (descriptorWords) return descriptorWords;
    for (const auto &f : module) {
        if (!f.getName().starts_with("air.get_") || !f.getName().contains("_private_tensor.")) continue;
        for (auto *u : f.users()) {
            const auto *call = llvm::dyn_cast<llvm::CallInst>(u);
            if (call && queriesScale(*call)) return descriptorWords = scaledTensorWords;
        }
    }
    return descriptorWords = inlineTensorWords;
}

Value emitInlineTensor(const Call &c) {
    using Plane = shader::Tensor::Plane;
    enum : unsigned { Base, Bits, Rank, Null, Extent, Stride = Extent + 16, ScaleBase = Stride + 16, ScaleStride };
    static_assert(ScaleBase == inlineTensorWords && ScaleStride + 16 == scaledTensorWords);
    const unsigned words = c.t.tensorWords();
    const bool keepScales = words == scaledTensorWords;
    nir_builder *b = c.b();
    const auto [op, tags] = c.name.split('.');
    if (!c.count() || !c.operand(0)->getType()->isPointerTy() || c.operand(0)->getType()->getPointerAddressSpace() != Private) c.refuse();
    auto *layout = llvm::ArrayType::get(llvm::Type::getInt64Ty(c.call.getContext()), words);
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
    const bool pointer = op == "get_data_pointer_private_tensor";
    const auto [sign, rest] = tags.split('.');
    const auto [width, space] = (pointer || slice ? rest : tags).split('.');
    const unsigned indexBits = width == "i16" ? 16 : width == "i32" ? 32 : width == "i64" ? 64 : 0;
    if (!indexBits || ((pointer || slice) && sign != "s" && sign != "u")) c.refuse("uses an unsupported tensor index type");
    auto indices = [&](unsigned arg) -> nir_deref_instr * {
        if (llvm::isa<llvm::ConstantPointerNull>(c.operand(arg))) return nullptr;
        if (!c.operand(arg)->getType()->isPointerTy() || c.operand(arg)->getType()->getPointerAddressSpace() != Private) c.refuse();
        return c.t.deref(c.operand(arg), llvm::ArrayType::get(llvm::IntegerType::get(c.call.getContext(), indexBits), rank));
    };
    auto index = [&](nir_deref_instr *values, unsigned i) {
        if (!values) return imm(0);
        nir_def *x = get(values, i);
        return sign == "s" ? nir_i2i64(b, x) : nir_u2u64(b, x);
    };
    if (init) {
        // AIR's element tags are float, half, bfloat, char/uchar, short/ushort, int/uint.
        constexpr unsigned widths[] = {32, 16, 16, 8, 8, 16, 16, 32, 32};
        const auto type = c.immediate(5);
        unsigned bits = type < std::size(widths) ? widths[type] : 0;
        // Packed formats are byte-addressed by MSL. Keep the true bit width
        // through all element-stride calculations, without decoding a value.
        if (type == 16 || type == 17) bits = 2;               // int2b, uint2b
        if (type == 20 || type == 21 || type == 22) bits = 4; // int4b, uint4b, E2M1
        if (type == 25 || type == 26) bits = 8;               // E4M3, E5M2
        const bool hasScales = c.count() == 9 && !llvm::isa<llvm::ConstantPointerNull>(c.operand(6));
        if (!bits || ((hasScales || type >= std::size(widths)) &&
            (!rank || space != "global" || !c.operand(2)->getType()->isPointerTy() ||
             c.operand(2)->getType()->getPointerAddressSpace() != Device)))
            c.refuse("uses an unsupported inline tensor element format or address space");
        if (c.count() == 9) {
            const auto block = c.immediate(7), format = c.immediate(8);
            if (hasScales ? (bits > 8 || block != 32 || format != 27 || !c.operand(6)->getType()->isPointerTy() ||
                          c.operand(6)->getType()->getPointerAddressSpace() != Device) : (block || format != 255))
                c.refuse("needs device UE8M0 scales in blocks of 32 or no scale plane");
        }
        // A typed empty descriptor is initialized with rank zero before assignment.
        if (keepScales && !hasScales && rank) {
            for (const auto *u : c.operand(0)->users()) {
                const auto *query = llvm::dyn_cast<llvm::CallInst>(u);
                if (query && queriesScale(*query) && query->getArgOperand(0) == c.operand(0))
                    c.refuse("queries scales on a single-plane inline tensor");
            }
        }
        nir_def *base = c.def(2);
        set(Base, base);
        set(Bits, imm(bits));
        set(Rank, imm(rank));
        // A threadgroup allocation at byte offset zero is a valid pointer.
        set(Null, base->bit_size == 64 ? nir_b2i64(b, nir_ieq_imm(b, base, 0)) :
                                        imm(llvm::isa<llvm::ConstantPointerNull>(c.operand(2))));
        auto *extent = indices(3), *stride = indices(4);
        if (rank && (!extent || !stride)) c.refuse("needs explicit extents and strides");
        if (keepScales) set(ScaleBase, hasScales ? c.def(6) : imm(0));
        nir_def *pitch = hasScales && keepScales ? imm(1) : nullptr;
        for (unsigned i = 0; i < rank; ++i) {
            nir_def *size = index(extent, i);
            set(Extent + i, size);
            set(Stride + i, index(stride, i));
            if (keepScales) set(ScaleStride + i, pitch ? pitch : imm(0));
            if (pitch && i + 1 < rank) {
                // The auxiliary plane is independent of user data padding.
                // Match the 128-byte UE8M0 row alignment of Tensor.mm.
                if (!i) size = nir_ushr_imm(b, size, 5);
                pitch = nir_iand_imm(b, nir_iadd_imm(b, nir_imul(b, pitch, size), 127), -128);
            }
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
        nir_def *scale = keepScales ? read(ScaleBase, sizeof(Plane) + offsetof(Plane, address)) : nullptr;
        nir_def *offset = scale;
        nir_def *start = imm(0);
        for (unsigned i = 0; i < rank; ++i) {
            nir_def *axis = index(origin, i);
            nir_def *stride = read(Stride + i, offsetof(Plane, stride) + i * sizeof(uint64_t));
            start = nir_iadd(b, start, nir_imul(b, stride, axis));
            set(Extent + i, extent ? index(extent, i) :
                nir_isub(b, read(Extent + i, offsetof(Plane, extent) + i * sizeof(uint64_t)), axis));
            set(Stride + i, stride);
            if (keepScales) {
                // Offsets of slices count *data* elements. Preserve both parent
                // pitches, even when the slice now fits in a much shorter row.
                nir_def *step = read(ScaleStride + i, sizeof(Plane) + offsetof(Plane, stride) + i * sizeof(uint64_t));
                set(ScaleStride + i, step);
                offset = nir_iadd(b, offset, nir_imul(b, step, i ? axis : nir_ushr_imm(b, axis, 5)));
            }
        }
        if (keepScales) set(ScaleBase, nir_bcsel(b, nir_ieq_imm(b, scale, 0), scale, offset));
        set(Base, nir_iadd(b, base, bytes(start, bits)));
        set(Bits, bits);
        set(Rank, imm(rank));
        set(Null, global ? nir_b2i64(b, nir_ieq_imm(b, base, 0)) : get(src, Null));
        return {};
    }

    if (c.count() != 3 && c.count() != (pointer ? 5 : 4)) c.refuse();
    const auto plane = c.count() == 3 ? 0 : c.immediate(c.count() - 1);
    if (plane > 1 || (plane && (!keepScales || !rank))) c.refuse("uses an unsupported inline tensor plane");
    const unsigned strides = plane ? ScaleStride : Stride;
    if (pointer) {
        if (c.count() == 5 && ((c.immediate(3) == 27) != (plane == 1))) c.refuse("uses a mismatched tensor plane element format");
        if (plane && (space != "global" || !c.call.getType()->isPointerTy() || c.call.getType()->getPointerAddressSpace() != Device))
            c.refuse("needs a device UE8M0 scale pointer");
        // MSL subscripts are already expressed in the requested plane.
        nir_def *base = get(dst, plane ? ScaleBase : Base);
        if (auto *at = indices(2)) {
            nir_def *start = imm(0);
            for (unsigned i = 0; i < rank; ++i)
                start = nir_iadd(b, start, nir_imul(b, index(at, i), get(dst, strides + i)));
            base = nir_iadd(b, base, plane ? start : bytes(start, get(dst, Bits)));
        }
        return {nir_u2uN(b, base, c.t.pointerBits(c.call.getType()))};
    }
    if (!rank || !c.operand(2)->getType()->isIntegerTy()) c.refuse();
    const unsigned first = op == "get_extent_private_tensor" ? unsigned(Extent) : strides;
    // Use constant dereferences so small descriptors stay in registers.
    nir_def *value = get(dst, first);
    if (plane && first == Extent) value = nir_ushr_imm(b, value, 5);
    for (unsigned i = 1; i < rank; ++i)
        value = nir_bcsel(b, nir_ieq_imm(b, c.def(2), i), get(dst, first + i), value);
    if (!plane && op == "get_stride_bytes_private_tensor") value = bytes(value, get(dst, Bits));
    return {c.t.fit(value, c.call.getType())};
}

}  // namespace compiler
