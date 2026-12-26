// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Imageblocks: the memory of a tile, see shader::Imageblock. A tile function finds colour attachments through the texture heap; what the
// application laid out is addressed by pixel, in a buffer or, for a compute function, in threadgroup memory.
#include "builtins.h"

#include "compiler/nir/nir_deref.h"
#include "compiler/nir/nir_format_convert.h"

namespace compiler {

using llvm::dyn_cast;

nir_def *Translator::imageblockWords(uint32_t member, unsigned words) {
    stage.arguments.imageblock = 1;
    return recordWords(stage.arguments.imageblockOffset() + member, words);
}

nir_def *Translator::placeInAttachment(nir_def *position) {
    nir_def *tile = nir_iadd(&b, imageblockWords(offsetof(shader::Imageblock, firstTile), 2), nir_trim_vector(&b, nir_load_workgroup_id(&b), 2));
    return nir_iadd(&b, nir_imul(&b, tile, imageblockWords(offsetof(shader::Imageblock, size), 2)), position);
}

nir_def *Translator::pixelAddress(nir_def *position, nir_def *sample) {
    position = nir_u2u32(&b, position);
    if (sharesImageblock()) {
        nir_def *row = nir_imul(&b, nir_channel(&b, position, 1), imageblockWords(offsetof(shader::Imageblock, size), 1));
        return nir_iadd(&b, imageblockWords(offsetof(shader::Imageblock, address), 1), nir_imul_imm(&b, nir_iadd(&b, row, nir_channel(&b, position, 0)), stage.imageblockBytes));
    }
    nir_def *place = entry.stage == shader::Stage::Compute ? placeInAttachment(position) : position;
    nir_def *row = nir_imul(&b, nir_channel(&b, place, 1), imageblockWords(offsetof(shader::Imageblock, pitch), 1));
    nir_def *index = nir_iadd(&b, row, nir_channel(&b, place, 0));
    if (key.samples > 1) {
        index = nir_imul_imm(&b, index, key.samples);
        if (sample) index = nir_iadd(&b, index, nir_iand_imm(&b, nir_u2u32(&b, sample), key.samples - 1));
    }
    nir_def *bytes = nir_umul_2x32_64(&b, index, imageblockWords(offsetof(shader::Imageblock, bytes), 1));
    nir_def *layer = imageblockWords(offsetof(shader::Imageblock, layer), 1);
    if (entry.stage == shader::Stage::Fragment) layer = nir_umin(&b, nir_load_layer_id(&b), layer);
    nir_def *stride = imageblockWords(offsetof(shader::Imageblock, layerStride), 1);
    bytes = nir_iadd(&b, bytes, nir_umul_2x32_64(&b, layer, stride));
    return nir_iadd(&b, nir_pack_64_2x32(&b, imageblockWords(offsetof(shader::Imageblock, address), 2)), bytes);
}

static nir_alu_type numberOf(const llvm::Type *t, bool isSigned) { return t->isFPOrFPVectorTy() ? nir_type_float : isSigned ? nir_type_int : nir_type_uint; }

static nir_def *slotOf(Translator &t, unsigned attachment) {
    if (attachment > 7) throw Refusal("The function uses colour attachment " + std::to_string(attachment) + ", above Metal's limit");
    return nir_iadd_imm(&t.b, t.imageblockWords(offsetof(shader::Imageblock, colors) + 4 * attachment, 1), shader::writableSlot(0));
}

static nir_def *imageCoordinate(nir_builder *b, nir_def *place) {
    nir_def *none = nir_imm_int(b, 0);
    return nir_vec4(b, nir_channel(b, place, 0), nir_channel(b, place, 1), none, none);
}

// The current strip is padded to whole tiles. The origin is already reflected in
// sampleBase. Use the local workgroup index even when firstTile is nonzero.
static nir_def *sampleAddress(Translator &t, unsigned attachment, nir_def *position, nir_def *sample) {
    nir_builder *b = &t.b;
    nir_def *group = nir_trim_vector(b, nir_load_workgroup_id(b), 2);
    nir_def *origin = nir_imul(b, group, t.imageblockWords(offsetof(shader::Imageblock, size), 2));
    nir_def *xy = nir_iadd(b, origin, nir_u2u32(b, position));
    nir_def *row = nir_imul(b, nir_channel(b, xy, 1), t.imageblockWords(offsetof(shader::Imageblock, samplePitch), 1));
    nir_def *entry = nir_iand_imm(b, nir_u2u32(b, sample), t.key.samples - 1);
    nir_def *x = nir_iadd(b, nir_imul_imm(b, nir_channel(b, xy, 0), t.key.samples), entry);
    nir_def *offset = t.imageblockWords(offsetof(shader::Imageblock, colors) + 4 * attachment, 1);
    nir_def *start = nir_pack_64_2x32(b, t.imageblockWords(offsetof(shader::Imageblock, sampleBase), 2));
    nir_def *bytes = nir_iadd(b, nir_ishl_imm(b, nir_iadd(b, row, x), 4), offset);
    return nir_iadd(b, start, nir_u2u64(b, bytes));
}

// The tiles at the far edges go past the attachments: there, a pixel reads as zero, and writes are lost, as those of images are.
Value Translator::loadColor(unsigned attachment, nir_def *position, nir_def *sample, llvm::Type *t, bool isSigned) {
    nir_def *slot = slotOf(*this, attachment), *none = nir_imm_int(&b, 0);
    isSigned |= key.signedColors >> attachment & 1;
    stage.readsAttachments |= 1u << attachment;
    nir_def *texel = key.samples > 1
        ? nir_load_global(&b, 4, 32, sampleAddress(*this, attachment, position, sample), .align_mul = 16)
        : nir_image_heap_load(&b, 4, 32, slot, imageCoordinate(&b, placeInAttachment(nir_u2u32(&b, position))), none, none, .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .access = ACCESS_NON_UNIFORM, .dest_type = nir_alu_type(numberOf(t, isSigned) | 32));
    if (t->isFPOrFPVectorTy()) {
        if (key.colorCode(attachment) != shader::ColorCode::Plain) texel = decode(&b, texel);
        if (key.samples <= 1 && (key.srgbColors >> attachment & 1))
            texel = nir_vector_insert_imm(&b, nir_pad_vec4(&b, nir_format_srgb_to_linear(&b, nir_trim_vector(&b, texel, 3))), nir_channel(&b, texel, 3), 3);
    }
    return {fit(texel, t)};
}

void Translator::storeColor(unsigned attachment, nir_def *position, nir_def *sample, nir_def *texel, llvm::Type *t, bool isSigned) {
    nir_def *slot = slotOf(*this, attachment), *none = nir_imm_int(&b, 0);
    isSigned |= key.signedColors >> attachment & 1;
    stage.writesAttachments |= 1u << attachment;
    const auto number = numberOf(t, isSigned);
    if (number == nir_type_float) {
        if (auto code = key.colorCode(attachment); code != shader::ColorCode::Plain) texel = encode(&b, texel, code);
        if (key.samples <= 1 && (key.srgbColors >> attachment & 1)) {
            texel = nir_pad_vec4(&b, nir_f2f32(&b, texel));
            texel = nir_vector_insert_imm(&b, nir_pad_vec4(&b, nir_format_linear_to_srgb(&b, nir_trim_vector(&b, texel, 3))), nir_channel(&b, texel, 3), 3);
        }
    } else if (texel->bit_size < 32) texel = isSigned ? nir_i2i32(&b, texel) : nir_u2u32(&b, texel);
    if (key.samples > 1) {
        if (number == nir_type_float) texel = nir_f2f32(&b, texel);
        nir_store_global(&b, nir_pad_vec4(&b, texel), sampleAddress(*this, attachment, position, sample), .align_mul = 16);
        return;
    }
    nir_image_heap_store(&b, slot, imageCoordinate(&b, placeInAttachment(nir_u2u32(&b, position))), none, nir_pad_vec4(&b, texel), none, .image_dim = GLSL_SAMPLER_DIM_2D,
                         .access = ACCESS_NON_UNIFORM, .src_type = nir_alu_type(number | texel->bit_size));
}

// AIR passes the rate before the sample index. Every colour entry here owns one sample.
Value loadImageblock(const Call &c) {
    return c.t.loadColor(c.immediate(0), c.def(1), c.def(3), c.call.getType(), c.name.contains(".s."));
}

template <typename F>
static void maskedSamples(const Call &c, nir_def *mask, F body) {
    auto *b = c.b();
    const unsigned count = std::max<unsigned>(c.t.key.samples, 1);
    // AIR is still an unstructured CFG here. Emit the same kind of loop as a
    // memory copy and let the translator structure it after all calls are lowered.
    auto *left = nir_local_variable_create(b->impl, glsl_uint_type(), "samples");
    nir_def *bits = nir_iand_imm(b, nir_u2u32(b, mask), (1u << count) - 1);
    nir_store_var(b, left, bits, 1);
    c.t.each(nir_imm_int(b, 0), nir_bit_count(b, bits), nir_imm_int(b, 1), [&](nir_def *) {
        nir_def *active = nir_load_var(b, left);
        nir_store_var(b, left, nir_iand(b, active, nir_iadd_imm(b, active, -1)), 1);
        body(nir_find_lsb(b, active));
    });
}

Value storeImageblock(const Call &c) {
    auto store = [&](nir_def *sample) {
        c.t.storeColor(c.immediate(1), c.def(2), sample, c.def(0), c.operand(0)->getType(), c.name.contains(".s."));
    };
    if (c.name.contains(".mask.")) maskedSamples(c, c.def(3), store);
    else store(c.def(4));   // pixel rate carries index zero, not an all-samples mask
    return {};
}

Value storeExplicitMask(const Call &c) {
    nir_builder *b = c.b();
    nir_def *value = c.def(0), *first = c.def(1);
    nir_def *stride = c.t.sharesImageblock() ? nir_imm_int(b, c.t.stage.imageblockBytes)
        : c.t.imageblockWords(offsetof(shader::Imageblock, bytes), 1);
    maskedSamples(c, c.def(2), [&](nir_def *sample) {
        nir_def *bytes = nir_imul(b, sample, stride);
        if (c.t.sharesImageblock()) nir_store_shared(b, value, nir_iadd(b, first, bytes), .align_mul = 1);
        else nir_store_global(b, value, nir_iadd(b, first, nir_u2u64(b, bytes)), .align_mul = 1);
    });
    return {};
}

Value imageblockData(const Call &c) { return {c.t.pixelAddress(c.def(0), c.def(2))}; }

Value imageblockSize(const Call &c) {
    nir_def *size = c.t.imageblockWords(offsetof(shader::Imageblock, size) + (c.name.contains("height") ? 4 : 0), 1);
    return {c.t.fit(size, c.call.getType())};
}

// (texture, place in the first pixel, whether there is a region, its origin, its size, coordinate, [face], [layer], level, ..., access):
// every thread of the threadgroup makes this call, and together they write the same member of all pixels.
Value writeSlice(const Call &c) {
    auto *b = c.b();
    const bool layered = c.name.contains("_2d_array.");
    if ((!layered && !c.name.contains("_2d.")) || c.count() != 9u + layered) c.refuse();
    auto *data = dyn_cast<llvm::CallInst>(c.operand(1)->stripInBoundsOffsets());
    if (!data || !data->getCalledFunction() || data->getCalledFunction()->getName() != "air.imageblock_data") c.refuse("is only supported for a member of the imageblock's own structure");
    nir_def *offset = nir_isub(b, c.def(1), c.t.def(data)), *whole = c.t.imageblockWords(offsetof(shader::Imageblock, size), 2), *region = c.def(2);
    nir_def *none = nir_imm_ivec2(b, 0, 0), *origin = nir_bcsel(b, region, nir_u2u32(b, c.def(3)), none), *size = nir_bcsel(b, region, nir_u2u32(b, c.def(4)), whole);
    nir_def *slot = nir_iadd(b, nir_iadd_imm(b, c.t.heapSlot(c.operand(0)), shader::writableSlot(0)), nir_u2u32(b, c.def(6 + layered)));
    // The texel's type is the last part of the function's name.
    auto &context = c.call.getContext();
    auto spelled = c.name.rsplit('.').second;
    const unsigned lanes = spelled.consume_front("v") ? unsigned(spelled[0] - '0') : 1;
    if (isdigit(spelled[0])) spelled = spelled.drop_front();
    llvm::Type *lane = spelled == "f16" ? llvm::Type::getHalfTy(context) : spelled == "f32" ? llvm::Type::getFloatTy(context) : spelled == "i16" ? llvm::Type::getInt16Ty(context)
                       : spelled == "i32" ? llvm::Type::getInt32Ty(context) : nullptr;
    if (!lane) c.refuse();
    llvm::Type *t = lanes > 1 ? static_cast<llvm::Type *>(llvm::FixedVectorType::get(lane, lanes)) : lane;
    // Thread n writes pixels n, n + threads and so on: each its own when there are as many as the imageblock has pixels.
    nir_def *thread = c.t.systemValue("thread_index_in_threadgroup"), *threads = nir_load_workgroup_size(b), *count = nir_imul(b, nir_channel(b, size, 0), nir_channel(b, size, 1));
    threads = nir_imul(b, nir_imul(b, nir_channel(b, threads, 0), nir_channel(b, threads, 1)), nir_channel(b, threads, 2));
    c.t.each(thread, count, threads, [&](nir_def *pixel) {
        nir_def *at = nir_vec2(b, nir_umod(b, pixel, nir_channel(b, size, 0)), nir_udiv(b, pixel, nir_channel(b, size, 0)));
        nir_def *place = c.t.pixelAddress(nir_iadd(b, origin, at));
        nir_def *member = nir_iadd(b, place, offset);
        auto *cell = nir_build_deref_cast(b, member, c.t.sharesImageblock() ? nir_var_mem_shared : nir_var_mem_global, c.t.type(t), c.t.layout.getTypeAllocSize(t));
        nir_def *texel = c.t.load(cell, t, 0).def;
        const auto number = numberOf(t, c.name.contains(".s."));
        if (texel->bit_size < 32 && number != nir_type_float) texel = number == nir_type_int ? nir_i2i32(b, texel) : nir_u2u32(b, texel);
        nir_def *coordinate = imageCoordinate(b, nir_iadd(b, nir_u2u32(b, c.def(5)), at));
        if (layered) coordinate = nir_vector_insert_imm(b, coordinate, nir_u2u32(b, c.def(6)), 2);
        nir_image_heap_store(b, slot, coordinate, nir_imm_int(b, 0), nir_pad_vec4(b, texel), nir_imm_int(b, 0), .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = layered, .access = gl_access_qualifier(ACCESS_NON_READABLE | ACCESS_NON_UNIFORM), .src_type = nir_alu_type(number | texel->bit_size));
    });
    return {};
}

}  // namespace compiler
