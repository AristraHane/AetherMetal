// SPDX-License-Identifier: BSD-2-Clause-Patent
// Runs at build time. Prints the header of Turnip's turnip-builtin-shaders option: its builtin shaders and, for commands.cc,
// conversions.cc and mesh.cc, the backend's own.
#include <cstdio>
#include <span>
#include "../shader_abi.h"
#include "coded_rows.h"
#include "command_steps.h"
#include "mesh_steps.h"
#include "instance_rows.h"
#include "line_rows.h"
#include "sample_rows.h"
#include "time_rows.h"
#include "bvh/tu_bvh_defines.h"
#include "tu_acceleration_structure.h"
#include "tu_clear_blit.h"
#include "tu_device.h"
#include "tu_shader.h"
#include "ir3/ir3_nir.h"
#include "nir/nir_builder.h"
#include "util/blob.h"

namespace {

// ---- the shaders of adreno::convert

nir_def *descriptor(nir_builder *b, nir_def *slot) { return nir_bindless_resource_ir3(b, 32, slot, .desc_set = 0); }

// CURVE, which goes on below zero as its mirror image.
nir_def *mirrored(nir_builder *b, nir_def *x, nir_def *(*curve)(nir_builder *, nir_def *)) {
    return nir_fmul(b, nir_fsign(b, x), curve(b, nir_fabs(b, x)));
}
nir_def *toLinear(nir_builder *b, nir_def *x) {
    return nir_bcsel(b, nir_fle_imm(b, x, 0.04045), nir_fdiv_imm(b, x, 12.92),
                     nir_fpow(b, nir_fdiv_imm(b, nir_fadd_imm(b, x, 0.055), 1.055), nir_imm_float(b, 2.4f)));
}
nir_def *fromLinear(nir_builder *b, nir_def *x) {
    return nir_bcsel(b, nir_fle_imm(b, x, 0.0031308), nir_fmul_imm(b, x, 12.92),
                     nir_fadd_imm(b, nir_fmul_imm(b, nir_fpow(b, x, nir_imm_float(b, 1 / 2.4f)), 1.055), -0.055));
}

// The 10 bits of an extended range are 384 for black and 510 more for white.
constexpr double black = 384, range = 510;

struct Rows {
    nir_builder *b;
    nir_def *record, *at;                              // a texel

    nir_def *load(uint32_t offset, unsigned words) const {
        return nir_load_global(b, words, 32, nir_iadd_imm(b, record, offset), .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
    }
    nir_def *word(uint32_t offset) const { return load(offset, 1); }
    nir_def *address(uint32_t offset) const { return nir_pack_64_2x32(b, load(offset, 2)); }
    nir_def *texel(uint32_t base, uint32_t bytesPerRow, unsigned bytes) const {
        nir_def *offset = nir_iadd(b, nir_imul(b, nir_channel(b, at, 1), word(bytesPerRow)), nir_imul_imm(b, nir_channel(b, at, 0), bytes));
        return nir_iadd(b, address(base), nir_u2u64(b, offset));
    }
    nir_def *packed() const { return texel(offsetof(adreno::CodedRows, colors), offsetof(adreno::CodedRows, bytesPerRow), 4); }
    nir_def *words() const { return texel(offsetof(adreno::CodedRows, colors), offsetof(adreno::CodedRows, bytesPerRow), 8); }
    nir_def *alpha() const { return texel(offsetof(adreno::CodedRows, alpha), offsetof(adreno::CodedRows, alphaBytesPerRow), 1); }
    nir_def *hasAlpha() const { return nir_ine_imm(b, address(offsetof(adreno::CodedRows, alpha)), 0); }
    nir_def *hasWords() const { return nir_ine_imm(b, word(offsetof(adreno::CodedRows, words)), 0); }
    nir_def *isCurved() const { return nir_ine_imm(b, word(offsetof(adreno::CodedRows, srgb)), 0); }
    nir_def *slot() const { return word(offsetof(adreno::CodedRows, texture)); }
};

nir_def *transformed(const Rows &rows, uint32_t matrix, nir_def *x) {
    nir_builder *b = rows.b;
    nir_def *sums[3];
    for (unsigned i = 0; i < 3; i++) {
        nir_def *row = rows.load(matrix + i * 16, 4);
        sums[i] = nir_fadd(b, nir_fdot3(b, nir_trim_vector(b, row, 3), x), nir_channel(b, row, 3));
    }
    return nir_vec(b, sums, 3);
}

// The address of the pair of chroma that AT shares, and component WHICH of it.
nir_def *chroma(const Rows &rows, unsigned bytes, unsigned which) {
    nir_builder *b = rows.b;
    nir_def *x = nir_ushr(b, nir_channel(b, rows.at, 0), rows.word(offsetof(adreno::CodedRows, chromaRight)));
    nir_def *y = nir_ushr(b, nir_channel(b, rows.at, 1), rows.word(offsetof(adreno::CodedRows, chromaDown)));
    nir_def *offset = nir_iadd(b, nir_imul(b, y, rows.word(offsetof(adreno::CodedRows, alphaBytesPerRow))), nir_imul_imm(b, x, 2 * bytes));
    return nir_iadd(b, rows.address(offsetof(adreno::CodedRows, alpha)), nir_u2u64(b, nir_iadd_imm(b, offset, which * bytes)));
}
nir_def *luma(const Rows &rows, unsigned bytes) {
    return rows.texel(offsetof(adreno::CodedRows, colors), offsetof(adreno::CodedRows, bytesPerRow), bytes);
}

nir_def *storedVideo(const Rows &rows, unsigned bytes) {
    nir_builder *b = rows.b;
    nir_def *at[3] = {luma(rows, bytes), chroma(rows, bytes, 0), chroma(rows, bytes, 1)}, *codes[3];
    for (unsigned i = 0; i < 3; i++)
        codes[i] = nir_fmul_imm(b, nir_u2f32(b, nir_load_global(b, 1, 8 * bytes, at[i], .align_mul = bytes)), bytes == 1 ? 1 / 255.0 : 1 / 65535.0);
    return nir_vec(b, codes, 3);
}
void storeVideo(const Rows &rows, unsigned bytes, nir_def *address, nir_def *code) {
    nir_builder *b = rows.b;
    code = nir_fsat(b, code);
    if (bytes == 1) {
        nir_store_global(b, nir_u2u8(b, nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, code, 255)))), address, .align_mul = 1);
    } else {
        nir_def *ten = nir_f2u32(b, nir_fmin_imm(b, nir_fround_even(b, nir_fmul_imm(b, code, 65535 / 64.0)), 1023));
        nir_store_global(b, nir_u2u16(b, nir_ishl_imm(b, ten, 6)), address, .align_mul = 2);
    }
}
nir_def *isVideo(const Rows &rows) { return nir_ine_imm(rows.b, rows.word(offsetof(adreno::CodedRows, videoBytes)), 0); }
nir_def *isBytes(const Rows &rows) { return nir_ieq_imm(rows.b, rows.word(offsetof(adreno::CodedRows, videoBytes)), 1); }

void decode(const Rows &rows) {
    nir_builder *b = rows.b;
    nir_push_if(b, isVideo(rows));
    nir_push_if(b, isBytes(rows));
    nir_def *bytes = storedVideo(rows, 1);
    nir_push_else(b, nullptr);
    nir_def *halves = storedVideo(rows, 2);
    nir_pop_if(b, nullptr);
    nir_def *video = transformed(rows, offsetof(adreno::CodedRows, decode), nir_if_phi(b, bytes, halves));
    video = nir_vec4(b, nir_channel(b, video, 0), nir_channel(b, video, 1), nir_channel(b, video, 2), nir_imm_float(b, 1));
    nir_push_else(b, nullptr);
    nir_push_if(b, rows.hasWords());
    nir_def *w = nir_unpack_64_4x16(b, nir_pack_64_2x32(b, nir_load_global(b, 2, 32, rows.words(), .align_mul = 8)));
    nir_def *wide = nir_fmul_imm(b, nir_u2f32(b, w), 1 / 64.0);
    wide = nir_vec4(b, nir_channel(b, wide, 2), nir_channel(b, wide, 1), nir_channel(b, wide, 0), nir_channel(b, wide, 3));
    wide = nir_fmul_imm(b, nir_fadd_imm(b, wide, -black), 1 / range);
    nir_push_else(b, nullptr);
    nir_def *p = nir_load_global(b, 1, 32, rows.packed(), .align_mul = 4);
    nir_def *codes = nir_iand_imm(b, nir_vec3(b, nir_ushr_imm(b, p, 20), nir_ushr_imm(b, p, 10), p), 1023);
    nir_def *narrow = nir_fmul_imm(b, nir_fadd_imm(b, nir_u2f32(b, codes), -black), 1 / range);
    nir_def *opaque = nir_imm_float(b, 1);
    nir_push_if(b, rows.hasAlpha());
    nir_def *stored = nir_fmul_imm(b, nir_u2f32(b, nir_load_global(b, 1, 8, rows.alpha(), .align_mul = 1)), 1 / 255.0);
    nir_pop_if(b, nullptr);
    nir_def *alpha = nir_if_phi(b, stored, opaque);
    narrow = nir_vec4(b, nir_channel(b, narrow, 0), nir_channel(b, narrow, 1), nir_channel(b, narrow, 2), alpha);
    nir_pop_if(b, nullptr);
    nir_def *extended = nir_if_phi(b, wide, narrow);
    nir_pop_if(b, nullptr);
    nir_def *texel = nir_if_phi(b, video, extended);

    nir_def *rgb = nir_trim_vector(b, texel, 3);
    rgb = nir_bcsel(b, rows.isCurved(), mirrored(b, rgb, toLinear), rgb);
    texel = nir_vec4(b, nir_channel(b, rgb, 0), nir_channel(b, rgb, 1), nir_channel(b, rgb, 2), nir_channel(b, texel, 3));
    nir_def *zero = nir_imm_int(b, 0);
    nir_bindless_image_store(b, descriptor(b, nir_iadd_imm(b, rows.slot(), shader::writableSlot(0))), nir_pad_vec4(b, rows.at), zero, texel, zero,
                             .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R16G16B16A16_FLOAT, .access = ACCESS_NON_READABLE,
                             .src_type = nir_type_float32);
}

nir_def *fetched(const Rows &rows, nir_def *at) {
    nir_builder *b = rows.b;
    nir_tex_instr *fetch = nir_tex_instr_create(b->shader, 3);
    fetch->op = nir_texop_txf;
    fetch->sampler_dim = GLSL_SAMPLER_DIM_2D;
    fetch->coord_components = 2;
    fetch->dest_type = nir_type_float32;
    fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, at);
    fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
    fetch->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, descriptor(b, rows.slot()));
    nir_def_init(&fetch->instr, &fetch->def, 4, 32);
    nir_builder_instr_insert(b, &fetch->instr);
    return &fetch->def;
}

void encodeVideo(const Rows &rows, unsigned bytes, nir_def *own, nir_def *mean) {
    nir_builder *b = rows.b;
    storeVideo(rows, bytes, luma(rows, bytes), nir_channel(b, own, 0));
    // The first of the texels that share a pair of chroma stores it.
    nir_def *right = rows.word(offsetof(adreno::CodedRows, chromaRight)), *down = rows.word(offsetof(adreno::CodedRows, chromaDown));
    nir_push_if(b, nir_ieq_imm(b, nir_ior(b, nir_iand(b, nir_channel(b, rows.at, 0), right), nir_iand(b, nir_channel(b, rows.at, 1), down)), 0));
    storeVideo(rows, bytes, chroma(rows, bytes, 0), nir_channel(b, mean, 1));
    storeVideo(rows, bytes, chroma(rows, bytes, 1), nir_channel(b, mean, 2));
    nir_pop_if(b, nullptr);
}
void encodeVideo(const Rows &rows) {
    nir_builder *b = rows.b;
    nir_def *right = rows.word(offsetof(adreno::CodedRows, chromaRight)), *down = rows.word(offsetof(adreno::CodedRows, chromaDown));
    nir_def *last = nir_iadd_imm(b, rows.load(offsetof(adreno::CodedRows, width), 2), -1);
    nir_def *own = nullptr, *mean = nir_imm_vec3(b, 0, 0, 0);
    for (unsigned i = 0; i < 4; i++) {
        nir_def *aside = nir_vec2(b, i & 1 ? right : nir_imm_int(b, 0), i & 2 ? down : nir_imm_int(b, 0));
        nir_def *rgb = nir_trim_vector(b, fetched(rows, nir_umin(b, nir_iadd(b, rows.at, aside), last)), 3);
        rgb = nir_bcsel(b, rows.isCurved(), mirrored(b, rgb, fromLinear), rgb);
        nir_def *codes = transformed(rows, offsetof(adreno::CodedRows, encode), rgb);
        if (!i) own = codes;
        mean = nir_fadd(b, mean, nir_fmul_imm(b, codes, 0.25));
    }
    nir_push_if(b, isBytes(rows));
    encodeVideo(rows, 1, own, mean);
    nir_push_else(b, nullptr);
    encodeVideo(rows, 2, own, mean);
    nir_pop_if(b, nullptr);
}

void encode(const Rows &rows) {
    nir_builder *b = rows.b;
    nir_push_if(b, isVideo(rows));
    encodeVideo(rows);
    nir_push_else(b, nullptr);
    nir_def *drawn = fetched(rows, rows.at);
    nir_def *rgb = nir_trim_vector(b, drawn, 3), *alpha = nir_channel(b, drawn, 3);
    rgb = nir_bcsel(b, rows.isCurved(), mirrored(b, rgb, fromLinear), rgb);
    nir_def *texel = nir_vec4(b, nir_channel(b, rgb, 0), nir_channel(b, rgb, 1), nir_channel(b, rgb, 2), alpha);
    texel = nir_fadd_imm(b, nir_fmul_imm(b, texel, range), black);
    nir_def *codes = nir_f2u32(b, nir_fround_even(b, nir_fmin_imm(b, nir_fmax_imm(b, texel, 0), 1023)));
    nir_def *red = nir_channel(b, codes, 0), *green = nir_channel(b, codes, 1), *blue = nir_channel(b, codes, 2);
    nir_push_if(b, rows.hasWords());
    nir_def *low = nir_ior(b, nir_ishl_imm(b, blue, 6), nir_ishl_imm(b, green, 22));
    nir_def *high = nir_ior(b, nir_ishl_imm(b, red, 6), nir_ishl_imm(b, nir_channel(b, codes, 3), 22));
    nir_store_global(b, nir_vec2(b, low, high), rows.words(), .align_mul = 8);
    nir_push_else(b, nullptr);
    nir_def *packed = nir_ior(b, nir_ior(b, blue, nir_ishl_imm(b, green, 10)), nir_ior_imm(b, nir_ishl_imm(b, red, 20), 3u << 30));
    nir_store_global(b, packed, rows.packed(), .align_mul = 4);
    nir_push_if(b, rows.hasAlpha());
    nir_def *byte = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, alpha), 255)));
    nir_store_global(b, nir_u2u8(b, byte), rows.alpha(), .align_mul = 1);
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
}

// ---- the shaders of adreno::build, one thread for each instance

using adreno::InstanceRows;

struct Instances {
    const Rows &rows;
    nir_builder *b = rows.b;
    nir_def *index = nir_channel(b, rows.at, 0);
    nir_def *source = rows.address(offsetof(InstanceRows, source)), *target = rows.address(offsetof(InstanceRows, target));

    nir_def *element(nir_def *base, nir_def *stride, uint32_t offset) const {
        return nir_iadd_imm(b, nir_iadd(b, base, nir_umul_2x32_64(b, index, stride)), offset);
    }
    nir_def *words(nir_def *address, unsigned count) const {
        return nir_load_global(b, count, 32, address, .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
    }
    nir_def *field(uint32_t word, unsigned count = 1) const {
        return words(element(source, rows.word(offsetof(InstanceRows, bytesPerRow)), word * 4), count);
    }
    nir_def *isOne() const {                           // not one past those there are
        nir_def *count = rows.address(offsetof(InstanceRows, count)), *most = rows.word(offsetof(InstanceRows, most));
        nir_push_if(b, nir_ine_imm(b, count, 0));
        nir_def *counted = nir_umin(b, words(count, 1), most);
        nir_pop_if(b, nullptr);
        return nir_ult(b, index, nir_if_phi(b, counted, most));
    }
};

// Three rows of 4 from the 12 words at SOURCE, which are that or four columns of 3.
void copyMatrix(const Instances &in, nir_def *source, nir_def *target) {
    nir_builder *b = in.b;
    nir_def *columns[4], *rowMajor = nir_ine_imm(b, in.rows.word(offsetof(InstanceRows, rowMajor)), 0);
    for (unsigned c = 0; c < 4; c++)
        columns[c] = in.words(nir_iadd_imm(b, source, c * 12), 3);
    for (unsigned r = 0; r < 3; r++) {
        nir_def *row[4];
        for (unsigned c = 0; c < 4; c++)
            row[c] = nir_bcsel(b, rowMajor, nir_channel(b, columns[(r * 4 + c) / 3], (r * 4 + c) % 3), nir_channel(b, columns[c], r));
        nir_store_global(b, nir_vec(b, row, 4), nir_iadd_imm(b, target, r * 16), .align_mul = 4);
    }
}

void convertInstances(const Rows &rows) {
    const Instances in{rows};
    nir_builder *b = rows.b;
    nir_def *target = in.element(in.target, nir_imm_int(b, sizeof(VkAccelerationStructureInstanceKHR)), 0);
    nir_push_if(b, in.isOne());
    copyMatrix(in, in.element(in.source, rows.word(offsetof(InstanceRows, bytesPerRow)), 0), target);
    nir_def *structures = rows.address(offsetof(InstanceRows, structures));
    nir_push_if(b, nir_ine_imm(b, structures, 0));
    nir_def *which = in.field(adreno::instanceStructure), *none = nir_imm_ivec2(b, 0, 0);
    nir_push_if(b, nir_ult(b, which, rows.word(offsetof(InstanceRows, known))));
    nir_def *listed = in.words(nir_iadd(b, structures, nir_u2u64(b, nir_ishl_imm(b, which, 3))), 2);
    nir_pop_if(b, nullptr);
    listed = nir_if_phi(b, listed, none);
    nir_push_else(b, nullptr);
    nir_def *named = in.field(adreno::indirectInstanceStructure, 2);
    nir_pop_if(b, nullptr);
    nir_def *structure = nir_if_phi(b, listed, named);
    // The four options are Vulkan's flags bit for bit. The user ID does not fit in the custom index: see keepUserIDs.
    nir_def *mask = nir_ishl_imm(b, in.field(adreno::instanceMask), 24);
    nir_def *offset = nir_ior(b, nir_iand_imm(b, in.field(adreno::instanceTableOffset), 0xffffff),
                              nir_ishl_imm(b, nir_iand_imm(b, in.field(adreno::instanceOptions), 15), 24));
    nir_store_global(b, nir_vec4(b, mask, offset, nir_channel(b, structure, 0), nir_channel(b, structure, 1)),
                     nir_iadd_imm(b, target, offsetof(VkAccelerationStructureInstanceKHR, transform) + 48), .align_mul = 4);
    nir_push_else(b, nullptr);
    for (unsigned i = 0; i < sizeof(VkAccelerationStructureInstanceKHR); i += 16)       // one without a structure is no part of the scene
        nir_store_global(b, nir_imm_ivec4(b, 0, 0, 0, 0), nir_iadd_imm(b, target, i), .align_mul = 4);
    nir_pop_if(b, nullptr);
}

void keepUserIDs(const Rows &rows) {
    const Instances in{rows};
    nir_builder *b = rows.b;
    nir_def *word = rows.word(offsetof(InstanceRows, userWord)), *none = nir_imm_int(b, 0);
    nir_push_if(b, nir_iand(b, nir_ine_imm(b, word, 0), in.isOne()));
    nir_def *user = in.words(nir_iadd(b, in.element(in.source, rows.word(offsetof(InstanceRows, bytesPerRow)), 0),
                                      nir_u2u64(b, nir_ishl_imm(b, word, 2))), 1);
    nir_pop_if(b, nullptr);
    user = nir_if_phi(b, user, none);
    nir_def *instance = in.element(in.target, nir_imm_int(b, shader::instanceStride), shader::instanceStride + shader::instanceUserID);
    nir_store_global(b, user, instance, .align_mul = 4);
}

// One invocation per 16-byte block. No archived value is used as a device address. The reference
// list is sorted by source address for encoding, and supplied in the caller's order for decoding.
struct Archive {
    using A = adreno::ArchiveRows;
    const Rows &r;
    nir_builder *b = r.b;

    nir_def *add(nir_def *base, nir_def *offset) const { return nir_iadd(b, base, nir_u2u64(b, offset)); }
    nir_def *load(nir_def *base, uint32_t offset, unsigned words = 1) const {
        return nir_load_global(b, words, 32, nir_iadd_imm(b, base, offset), .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
    }
    nir_def *wide(nir_def *base, uint32_t offset) const { return nir_pack_64_2x32(b, load(base, offset, 2)); }
    nir_def *join(nir_def *lo, nir_def *hi) const {
        return nir_vec4(b, nir_channel(b, lo, 0), nir_channel(b, lo, 1), nir_channel(b, hi, 0), nir_channel(b, hi, 1));
    }
    nir_def *reference(nir_def *index) const {
        return add(r.address(offsetof(A, references)), nir_ishl_imm(b, index, 4));
    }
    nir_def *relocate(nir_def *value, nir_def *offset, bool reading) const {
        nir_def *count = r.word(offsetof(A, known)), *zero = nir_imm_int64(b, 0);
        if (reading) {
            // Slot zero denotes an inactive instance.
            nir_def *index = nir_iadd_imm(b, nir_u2u32(b, value), -1);
            nir_push_if(b, nir_ult(b, index, count));
            nir_def *address = nir_iadd(b, wide(reference(index), 0), offset);
            nir_pop_if(b, nullptr);
            return nir_if_phi(b, address, zero);
        }
        nir_def *base = nir_isub(b, value, offset);
        auto *lo = nir_local_variable_create(b->impl, glsl_uint_type(), "first");
        auto *hi = nir_local_variable_create(b->impl, glsl_uint_type(), "last");
        nir_store_var(b, lo, nir_imm_int(b, 0), 1);
        nir_store_var(b, hi, count, 1);
        nir_push_loop(b);
        nir_def *first = nir_load_var(b, lo), *last = nir_load_var(b, hi);
        nir_break_if(b, nir_uge(b, first, last));
        nir_def *mid = nir_ushr_imm(b, nir_iadd(b, first, last), 1);
        nir_def *less = nir_ult(b, wide(reference(mid), 0), base);
        nir_store_var(b, lo, nir_bcsel(b, less, nir_iadd_imm(b, mid, 1), first), 1);
        nir_store_var(b, hi, nir_bcsel(b, less, last, mid), 1);
        nir_pop_loop(b, nullptr);
        nir_def *index = nir_load_var(b, lo);
        nir_push_if(b, nir_ult(b, index, count));
        nir_def *entry = reference(index);
        nir_def *slot = nir_u2u64(b, nir_iadd_imm(b, load(entry, 8), 1));
        nir_def *encoded = nir_bcsel(b, nir_ieq(b, wide(entry, 0), base), slot, zero);
        nir_pop_if(b, nullptr);
        return nir_if_phi(b, encoded, zero);
    }

    void copy(bool reading) const {
        using Info = adreno::AccelerationArchive;
        nir_def *file = r.address(offsetof(A, archive)), *structure = r.address(offsetof(A, structure));
        nir_def *side = r.address(offsetof(A, side)), *body = nir_iadd_imm(b, file, sizeof(Info));
        nir_def *src = reading ? body : structure, *dst = reading ? structure : body;
        nir_def *at = nir_iadd(b, nir_channel(b, r.at, 0), nir_imul_imm(b, nir_channel(b, r.at, 1), adreno::archiveWidth));
        nir_def *bytes = r.word(offsetof(Info, structureSize)), *capacity = r.word(offsetof(Info, sideBytes));
        nir_def *instances = r.word(offsetof(Info, instances)), *zero = nir_imm_int(b, 0), *none = nir_imm_int64(b, 0);
        nir_def *valid = nir_ult(b, at, nir_ushr_imm(b, nir_iadd(b, bytes, capacity), 4));
        nir_def *payload = capacity;
        if (reading) {
            payload = load(file, offsetof(Info, sideBytes));
            valid = nir_iand(b, valid, nir_ieq_imm(b, load(file, offsetof(Info, signature)), adreno::archiveSignature));
            valid = nir_iand(b, valid, nir_ieq(b, load(file, offsetof(Info, instances)), instances));
            valid = nir_iand(b, valid, nir_ieq(b, wide(file, offsetof(Info, structureSize)), nir_u2u64(b, bytes)));
            valid = nir_iand(b, valid, nir_uge(b, capacity, payload));
            valid = nir_iand(b, valid, nir_ieq_imm(b, nir_iand_imm(b, payload, 15), 0));
            nir_def *length = nir_u2u64(b, nir_iadd_imm(b, nir_iadd(b, bytes, payload), sizeof(Info)));
            valid = nir_iand(b, valid, nir_ieq(b, wide(file, offsetof(Info, serializedSize)), length));
        }
        nir_push_if(b, valid);
        nir_def *offset = nir_ishl_imm(b, at, 4);
        if (!reading) {
            nir_push_if(b, nir_ult_imm(b, offset, sizeof(Info)));
            nir_store_global(b, load(add(r.record, offset), 0, 4), add(file, offset), .align_mul = 4);
            nir_pop_if(b, nullptr);
        }

        // A restored table keeps its geometry count in the header, so a later export also works
        // before this command buffer has run. Bytes beyond a compacted BVH or a table are zero.
        constexpr unsigned groupField = shader::sideTableOffset + 8;
        nir_def *given = r.word(offsetof(A, groups));
        nir_def *groups = nir_bcsel(b, nir_ine_imm(b, given, 0), given, load(src, groupField));
        nir_def *entries = nir_umin(b, groups, nir_ushr_imm(b, payload, 4));
        nir_def *empty = nir_vec4(b, zero, zero, zero, zero);
        nir_push_if(b, nir_ult(b, offset, bytes));
        nir_def *live = nir_umin(b, bytes, load(src, shader::structureCompactedSize));
        nir_def *input = add(src, offset);
        nir_def *word = load(input, 0, 4);
        nir_def *lo = nir_channels(b, word, 3), *hi = nir_channels(b, word, 12);
        nir_def *nodes = nir_pack_64_2x32(b, hi);
        nodes = reading ? nir_iadd(b, nodes, structure) : nir_isub(b, nodes, structure);
        word = nir_bcsel(b, nir_ieq_imm(b, offset, 16), join(lo, nir_unpack_64_2x32(b, nodes)), word);
        nir_def *table = reading ? nir_bcsel(b, nir_ine_imm(b, entries, 0), side, none) : none;
        nir_def *addresses = join(nir_unpack_64_2x32(b, reading ? structure : none), nir_unpack_64_2x32(b, table));
        word = nir_bcsel(b, nir_ieq_imm(b, offset, 80), addresses, word);
        word = nir_bcsel(b, nir_ieq_imm(b, offset, groupField), nir_vec4(b, groups, zero, zero, zero), word);
        word = nir_bcsel(b, nir_ieq_imm(b, offset, 112), empty, word);

        nir_def *slot = nir_iadd_imm(b, nir_ushr_imm(b, offset, 7), -1);
        nir_def *active = nir_iand(b, nir_ine_imm(b, instances, 0), nir_ult(b, slot, load(src, shader::structureInstances)));
        active = nir_iand(b, active, nir_ieq_imm(b, nir_iand_imm(b, offset, 127), 0));
        active = nir_iand(b, active, nir_uge(b, bytes, nir_iadd_imm(b, offset, 128)));
        nir_push_if(b, active);
        nir_def *relative = nir_u2u64(b, load(input, shader::instanceNodesOffset));
        nir_def *fixed = relocate(nir_pack_64_2x32(b, lo), relative, reading);
        nir_def *relocated = join(nir_unpack_64_2x32(b, fixed), hi);
        nir_pop_if(b, nullptr);
        word = nir_if_phi(b, relocated, word);
        nir_store_global(b, nir_bcsel(b, nir_ult(b, offset, live), word, empty), add(dst, offset), .align_mul = 4);

        nir_push_else(b, nullptr);
        nir_def *delta = nir_isub(b, offset, bytes);
        nir_def *in = reading ? add(body, offset) : add(side, delta);
        nir_def *out = reading ? add(side, delta) : add(body, offset);
        nir_def *data = load(in, 0, 4);
        nir_def *pointer = nir_pack_64_2x32(b, nir_channels(b, data, 12));
        nir_def *pos = reading ? pointer : nir_isub(b, pointer, side);
        nir_def *bounded = nir_iand(b, nir_ine_imm(b, pos, 0), nir_ult(b, pos, nir_u2u64(b, payload)));
        nir_def *address = nir_bcsel(b, bounded, reading ? nir_iadd(b, side, pos) : pos, none);
        nir_def *entry = join(nir_channels(b, data, 3), nir_unpack_64_2x32(b, address));
        data = nir_bcsel(b, nir_ult(b, nir_ushr_imm(b, delta, 4), entries), entry, data);
        nir_store_global(b, nir_bcsel(b, nir_ult(b, delta, payload), data, empty), out, .align_mul = 4);
        nir_pop_if(b, nullptr);
        nir_pop_if(b, nullptr);
    }
};

void serializeBVH(const Rows &r) { Archive{r}.copy(false); }
void deserializeBVH(const Rows &r) { Archive{r}.copy(true); }

static_assert(offsetof(tu_accel_struct_header, bvh_ptr) == 24 && offsetof(tu_accel_struct_header, self_ptr) == 80 &&
              offsetof(tu_accel_struct_header, compacted_size) == shader::structureCompactedSize &&
              offsetof(tu_accel_struct_header, instance_count) == shader::structureInstances);

// Measure the tree the GPU actually built. Each node has a parent link immediately
// before the node array, in reverse order. Each branch may leave seven siblings pending.
void measureBVH(const Rows &r) {
    using A = adreno::MeasureRows;
    using S = adreno::GenericSizes;
    nir_builder *b = r.b;
    const Archive reads{r};
    nir_def *structure = r.address(offsetof(A, structure)), *target = r.address(offsetof(A, target));
    nir_def *node = nir_iadd(b, nir_channel(b, r.at, 0), nir_imul_imm(b, nir_channel(b, r.at, 1), adreno::archiveWidth));
    nir_def *start = nir_isub(b, reads.wide(structure, offsetof(tu_accel_struct_header, bvh_ptr)), structure);
    nir_def *bytes = nir_umin(b, r.word(offsetof(A, bytes)), reads.load(structure, shader::structureCompactedSize));
    nir_def *offset = nir_u2u32(b, start);
    nir_def *valid = nir_iand(b, nir_ult(b, start, nir_u2u64(b, bytes)), nir_uge_imm(b, offset, shader::instanceStride));
    nir_def *count = nir_ushr_imm(b, nir_isub(b, bytes, offset), 6);
    nir_def *limit = nir_umin(b, count, nir_ushr_imm(b, offset, 2));
    nir_push_if(b, nir_iand(b, valid, nir_ult(b, node, limit)));
    nir_def *base = nir_iadd(b, structure, start);
    nir_def *tlas = nir_ine_imm(b, r.word(offsetof(A, instances)), 0);
    nir_def *version = r.word(offsetof(A, version));
    nir_push_if(b, nir_ieq_imm(b, version, 0));
    auto *current = nir_local_variable_create(b->impl, glsl_uint_type(), "node");
    auto *levels = nir_local_variable_create(b->impl, glsl_uint_type(), "levels");
    nir_store_var(b, current, node, 1);
    nir_store_var(b, levels, nir_imm_int(b, 0), 1);
    nir_push_loop(b);
    nir_def *index = nir_load_var(b, current), *depth = nir_load_var(b, levels);
    nir_break_if(b, nir_ior(b, nir_ieq_imm(b, index, 0), nir_uge(b, index, limit)));
    // Every parent has a lower index, even after compaction. A bad link must never cause a loop.
    nir_def *distance = nir_ishl_imm(b, nir_iadd_imm(b, index, 1), 2);
    nir_def *parent = reads.load(nir_isub(b, base, nir_u2u64(b, distance)), 0);
    nir_break_if(b, nir_uge(b, parent, index));
    nir_store_var(b, current, parent, 1);
    nir_store_var(b, levels, nir_iadd_imm(b, depth, 1), 1);
    nir_pop_loop(b, nullptr);
    nir_def *stack = nir_imul_imm(b, nir_umax(b, nir_load_var(b, levels), nir_imm_int(b, 1)), 7);
    stack = nir_iadd(b, stack, nir_bcsel(b, tlas, nir_imm_int(b, 2), nir_imm_int(b, 0)));
    nir_global_atomic(b, 32, target, stack, .atomic_op = nir_atomic_op_umax);
    nir_push_else(b, nullptr);
    nir_def *p = reads.add(base, nir_ishl_imm(b, node, 6));
    nir_def *flags = reads.load(p, offsetof(tu_leaf_node, type_flags));
    auto add = [&](uint32_t at, nir_def *n) {
        nir_global_atomic(b, 32, nir_iadd_imm(b, target, at), n, .atomic_op = nir_atomic_op_iadd);
    };
    nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, flags, TU_NODE_TYPE_LEAF), 0));
    nir_push_if(b, tlas);
    add(offsetof(S, leaves), nir_imm_int(b, 64));
    add(offsetof(S, transforms), nir_imm_int(b, 64));
    nir_push_else(b, nullptr);
    add(offsetof(S, leaves), nir_imm_int(b, 48));
    nir_def *box = nir_ine_imm(b, nir_iand_imm(b, flags, TU_NODE_TYPE_AABB), 0);
    add(offsetof(S, primitives), nir_bcsel(b, box, nir_imm_int(b, 16), nir_imm_int(b, 48)));
    nir_pop_if(b, nullptr);
    nir_push_else(b, nullptr);
    add(offsetof(S, inner), nir_imm_int(b, 48));
    nir_pop_if(b, nullptr);
    nir_push_if(b, nir_ieq_imm(b, node, 0));
    nir_def *groups = r.word(offsetof(A, groups));
    groups = nir_bcsel(b, nir_ieq_imm(b, groups, UINT32_MAX), reads.load(structure, shader::sideTableOffset + 8), groups);
    nir_def *geom = nir_ishl(b, groups, nir_bcsel(b, nir_ieq_imm(b, version, 1), nir_imm_int(b, 3), nir_imm_int(b, 4)));
    nir_def *table = nir_ishl_imm(b, groups, 4), *side = r.word(offsetof(A, sideBytes));
    nir_def *extra = nir_isub(b, nir_umax(b, side, table), table);
    nir_store_global(b, geom, nir_iadd_imm(b, target, offsetof(S, geometries)), .align_mul = 4);
    nir_store_global(b, extra, nir_iadd_imm(b, target, offsetof(S, data)), .align_mul = 4);
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
}

void convertMatrix(const Rows &rows) {
    const Instances in{rows};
    copyMatrix(in, in.source, in.target);
}

// GpuTicksToNs with divisions of 32 bits: TICKS are 12 * QUOTIENT + REST, and 2^32 is 12 * 357913941 + 4.
void convertTimes(const Rows &rows) {
    nir_builder *b = rows.b;
    nir_def *address = nir_iadd(b, rows.address(offsetof(adreno::TimeRows, times)), nir_u2u64(b, nir_ishl_imm(b, nir_channel(b, rows.at, 0), 3)));
    nir_def *ticks = nir_load_global(b, 2, 32, address, .align_mul = 8), *low = nir_channel(b, ticks, 0), *high = nir_channel(b, ticks, 1);
    nir_push_if(b, nir_ine_imm(b, high, ~0u));
    nir_def *carried = nir_iadd(b, nir_ishl_imm(b, high, 2), nir_umod_imm(b, low, 12));
    nir_def *quotient = nir_iadd(b, nir_umul_2x32_64(b, high, nir_imm_int(b, 357913941)),
                                 nir_u2u64(b, nir_iadd(b, nir_udiv_imm(b, low, 12), nir_udiv_imm(b, carried, 12))));
    nir_def *rest = nir_udiv_imm(b, nir_imul_imm(b, nir_umod_imm(b, carried, 12), 625), 12);
    nir_def *whole = nir_iadd(b, nir_umul_2x32_64(b, nir_unpack_64_2x32_split_x(b, quotient), nir_imm_int(b, 625)),
                              nir_ishl_imm(b, nir_umul_2x32_64(b, nir_unpack_64_2x32_split_y(b, quotient), nir_imm_int(b, 625)), 32));
    nir_def *time = nir_iadd(b, nir_iadd(b, whole, nir_u2u64(b, rest)), rows.address(offsetof(adreno::TimeRows, zero)));
    nir_store_global(b, nir_unpack_64_2x32(b, time), address, .align_mul = 8);
    nir_push_else(b, nullptr);
    nir_store_global(b, rows.load(offsetof(adreno::TimeRows, invalid), 2), address, .align_mul = 8);
    nir_pop_if(b, nullptr);
}

// The component of one sample of the texture in SLOT.
nir_def *sampleTexel(const Rows &rows, nir_def *slot, nir_def *sample, nir_alu_type type) {
    nir_builder *b = rows.b;
    nir_tex_instr *fetch = nir_tex_instr_create(b->shader, 3);
    fetch->op = nir_texop_txf_ms;
    fetch->sampler_dim = GLSL_SAMPLER_DIM_MS;
    fetch->coord_components = 2;
    fetch->dest_type = type;
    fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, rows.at);
    fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index, sample);
    fetch->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, descriptor(b, slot));
    nir_def_init(&fetch->instr, &fetch->def, 4, 32);
    nir_builder_instr_insert(b, &fetch->instr);
    return &fetch->def;
}

nir_def *sampleOf(const Rows &rows, nir_def *slot, nir_def *sample, nir_alu_type type) {
    return nir_channel(rows.b, sampleTexel(rows, slot, sample, type), 0);
}

// MSAA attachments cannot be storage images on Turnip. Expand each sample into a
// full-width texel before the tile dispatch, then restore with a sample-frequency draw.
void readTile(const Rows &rows, nir_alu_type type) {
    using R = adreno::TileRows;
    nir_builder *b = rows.b;
    nir_def *x = nir_channel(b, rows.at, 0), *y = nir_channel(b, rows.at, 1);
    nir_def *samples = rows.word(offsetof(R, samples)), *pitch = rows.word(offsetof(R, pitch));
    nir_def *pixel = nir_vec2(b, nir_udiv(b, x, samples), y);
    pixel = nir_iadd(b, pixel, rows.load(offsetof(R, origin), 2));
    nir_def *value = sampleTexel({b, rows.record, pixel}, rows.word(offsetof(R, slot)), nir_umod(b, x, samples), type);
    nir_def *index = nir_iadd(b, nir_imul(b, pitch, y), x);
    nir_def *dst = nir_iadd(b, rows.address(offsetof(R, address)), nir_u2u64(b, nir_ishl_imm(b, index, 4)));
    nir_store_global(b, value, dst, .align_mul = 16);
}
void readTileFloat(const Rows &r) { readTile(r, nir_type_float32); }
void readTileUInt(const Rows &r) { readTile(r, nir_type_uint32); }
void readTileInt(const Rows &r) { readTile(r, nir_type_int32); }

// Each sixteen-byte pair holds the destination GPU address and a fresh occlusion query result.
// The encoder starts another batch when two queries would update the same counter.
void accumulateVisibility(const Rows &rows) {
    nir_builder *b = rows.b;
    nir_def *index = nir_channel(b, rows.at, 0);
    nir_def *pair = nir_iadd(b, rows.record, nir_u2u64(b, nir_ishl_imm(b, index, 4)));
    nir_def *tagged = nir_pack_64_2x32(b, nir_load_global(b, 2, 32, pair, .align_mul = 8));
    nir_def *dest = nir_iand_imm(b, tagged, -2);
    nir_def *delta = nir_pack_64_2x32(b, nir_load_global(b, 2, 32, nir_iadd_imm(b, pair, 8), .align_mul = 8));
    nir_def *prior = nir_pack_64_2x32(b, nir_load_global(b, 2, 32, dest, .align_mul = 8));
    nir_def *value = nir_bcsel(b, nir_ieq(b, tagged, dest), nir_iadd(b, prior, delta), delta);
    nir_store_global(b, nir_unpack_64_2x32(b, value), dest, .align_mul = 8);
}

void resolveSamples(const Rows &rows) {
    using adreno::SampleRows;
    nir_builder *b = rows.b;
    nir_def *slot = rows.word(offsetof(SampleRows, depth)), *last = nir_iadd_imm(b, rows.word(offsetof(SampleRows, samples)), -1);
    nir_def *greatest = nir_ine_imm(b, rows.word(offsetof(SampleRows, greatest)), 0);
    nir_def *chosen = nir_imm_int(b, 0), *depth = sampleOf(rows, slot, chosen, nir_type_float32);
    for (unsigned i = 1; i < 8; i++) {
        nir_def *sample = nir_umin(b, nir_imm_int(b, i), last), *other = sampleOf(rows, slot, sample, nir_type_float32);
        nir_def *better = nir_bcsel(b, greatest, nir_flt(b, depth, other), nir_flt(b, other, depth));
        chosen = nir_bcsel(b, better, sample, chosen);
        depth = nir_bcsel(b, better, other, depth);
    }

    nir_push_if(b, nir_ine_imm(b, rows.address(offsetof(SampleRows, stencils)), 0));
    nir_def *stencil = sampleOf(rows, rows.word(offsetof(SampleRows, stencil)), chosen, nir_type_uint32);
    nir_store_global(b, nir_u2u8(b, stencil), rows.texel(offsetof(SampleRows, stencils), offsetof(SampleRows, stencilBytesPerRow), 1), .align_mul = 1);
    nir_pop_if(b, nullptr);
    nir_push_if(b, nir_ine_imm(b, rows.address(offsetof(SampleRows, depths)), 0));
    nir_push_if(b, nir_ieq_imm(b, rows.word(offsetof(SampleRows, depthBytes)), 2));
    nir_def *whole = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, depth), 65535)));
    nir_store_global(b, nir_u2u16(b, whole), rows.texel(offsetof(SampleRows, depths), offsetof(SampleRows, depthBytesPerRow), 2), .align_mul = 2);
    nir_push_else(b, nullptr);
    nir_store_global(b, depth, rows.texel(offsetof(SampleRows, depths), offsetof(SampleRows, depthBytesPerRow), 4), .align_mul = 4);
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
}

static_assert(sizeof(VkAccelerationStructureInstanceKHR) == 64 && offsetof(VkAccelerationStructureInstanceKHR, accelerationStructureReference) == 56);
static_assert(sizeof(struct tu_instance_descriptor) == shader::instanceStride && sizeof(struct tu_accel_struct_header) == shader::instanceStride &&
              offsetof(struct tu_instance_descriptor, reserved) == shader::instanceUserID &&
              offsetof(struct tu_instance_descriptor, bvh_ptr) == shader::instanceNodes &&
              offsetof(struct tu_instance_descriptor, bvh_offset) == shader::instanceNodesOffset &&
              offsetof(struct tu_accel_struct_header, padding) == shader::sideTableOffset);

void copyLines(const Rows &rows) {
    using adreno::LineRows;
    nir_builder *b = rows.b;
    nir_def *line = nir_iadd(b, nir_imul_imm(b, nir_channel(b, rows.at, 1), LineRows::lineRow), nir_channel(b, rows.at, 0));
    nir_push_if(b, nir_ult(b, line, rows.word(offsetof(LineRows, lines))));
    nir_def *offset = nir_u2u64(b, nir_imul_imm(b, line, LineRows::line));
    nir_def *from = nir_iadd(b, rows.address(offsetof(LineRows, from)), offset), *to = nir_iadd(b, rows.address(offsetof(LineRows, to)), offset);
    nir_def *part[LineRows::line / 16];
    for (unsigned i = 0; i < std::size(part); i++) part[i] = nir_load_global(b, 4, 32, nir_iadd_imm(b, from, 16 * i), .align_mul = 16);
    for (unsigned i = 0; i < std::size(part); i++) nir_store_global(b, part[i], nir_iadd_imm(b, to, 16 * i), .align_mul = 16);
    nir_pop_if(b, nullptr);
}

nir_shader *conversion(const nir_shader_compiler_options *options, void (*convert)(const Rows &)) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options, "conversion");
    b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] = adreno::conversionThreads;
    b.shader->info.workgroup_size[2] = 1;
    b.shader->info.api_subgroup_size = b.shader->info.max_subgroup_size = b.shader->info.min_subgroup_size = 64;
    nir_def *record = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, shader::recordAddressOffset(shader::Stage::Compute)), .base = 0,
                                             .range = shader::pushConstantBytes);
    nir_def *at = nir_iadd(&b, nir_imul_imm(&b, nir_load_workgroup_id(&b), adreno::conversionThreads), nir_load_local_invocation_id(&b));
    convert({&b, nir_pack_64_2x32(&b, record), nir_trim_vector(&b, at, 2)});
    return b.shader;
}

// ---- printing

void print(const char *name, unsigned index, struct blob &blob) {
    printf("alignas(8) [[maybe_unused]] static const uint8_t %s_%u[] = {", name, index);
    for (size_t i = 0; i < blob.size; i++)
        printf("%u,", blob.data[i]);
    printf("};\n");
}

size_t print(unsigned index, const struct ir3_shader_variant *shader) {
    struct blob blob;
    blob_init(&blob);
    ir3_blob_write writer{&blob};
    writer.variant(shader);
    print("tu_builtin_shader", index, blob);
    const size_t size = blob.size;
    blob_finish(&blob);
    return size;
}

size_t printCompute(struct tu_compiler &compiler, const char *name, unsigned index, nir_shader *nir) {
    nir_shader *stages[MESA_SHADER_STAGES] = {nullptr};
    struct tu_shader_key keys[MESA_SHADER_STAGES] = {};
    struct tu_shader *compiled[MESA_SHADER_STAGES] = {nullptr};
    VkPipelineCreationFeedback feedback[MESA_SHADER_STAGES] = {};
    struct tu_pipeline_layout layout = {};
    layout.push_constant_size = shader::pushConstantBytes;
    stages[MESA_SHADER_COMPUTE] = nir;
    tu_shader_key_subgroup_size(&keys[MESA_SHADER_COMPUTE], false, false, nullptr, &compiler);
    tu_preprocess_nir(&compiler, nir, &keys[MESA_SHADER_COMPUTE]);
    if (tu_compile_nir(&compiler, stages, keys, &layout, nullptr, false, compiled, nullptr, feedback) != VK_SUCCESS)
        return 0;
    struct blob blob;
    blob_init(&blob);
    tu_shader_write(compiled[MESA_SHADER_COMPUTE], &blob);
    print(name, index, blob);
    const size_t size = blob.size;
    blob_finish(&blob);
    return size;
}

bool printTileRestore(tu_compiler &compiler, const nir_shader_compiler_options *options, unsigned variant, glsl_base_type type) {
    using R = adreno::TileRows;
    nir_builder vs = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, options, "tile vertices");
    nir_builder fs = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options, "tile samples");
    // Turnip supplies SYSTEM_VALUE_VERTEX_ID, including for a draw that starts at zero.
    nir_def *id = nir_load_vertex_id(&vs);
    auto coordinate = [&](int bit) {
        return nir_bcsel(&vs, nir_ieq_imm(&vs, id, bit), nir_imm_float(&vs, 3), nir_imm_float(&vs, -1));
    };
    auto *position = nir_variable_create(vs.shader, nir_var_shader_out, glsl_vec4_type(), "position");
    position->data.location = VARYING_SLOT_POS;
    nir_store_var(&vs, position, nir_vec4(&vs, coordinate(1), coordinate(2), nir_imm_float(&vs, 0), nir_imm_float(&vs, 1)), 15);

    const unsigned offset = shader::recordAddressOffset(shader::Stage::Fragment);
    nir_def *record = nir_load_push_constant(&fs, 2, 32, nir_imm_int(&fs, offset), .base = 0, .range = shader::pushConstantBytes);
    nir_def *xy = nir_f2u32(&fs, nir_trim_vector(&fs, nir_load_frag_coord(&fs), 2));
    Rows rows{&fs, nir_pack_64_2x32(&fs, record), xy};
    nir_def *local = nir_isub(&fs, xy, rows.load(offsetof(R, origin), 2));
    nir_def *row = nir_imul(&fs, nir_channel(&fs, local, 1), rows.word(offsetof(R, pitch)));
    nir_def *first = nir_imul(&fs, nir_channel(&fs, local, 0), rows.word(offsetof(R, samples)));
    nir_def *index = nir_iadd(&fs, nir_iadd(&fs, row, first), nir_load_sample_id(&fs));
    nir_def *src = nir_iadd(&fs, rows.address(offsetof(R, address)), nir_u2u64(&fs, nir_ishl_imm(&fs, index, 4)));
    nir_def *texel = nir_load_global(&fs, 4, 32, src, .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
    auto *color = nir_variable_create(fs.shader, nir_var_shader_out, glsl_vector_type(type, 4), "sample");
    color->data.location = FRAG_RESULT_DATA0;
    nir_store_var(&fs, color, texel, 15);
    fs.shader->info.fs.uses_sample_shading = true;

    nir_shader *stages[MESA_SHADER_STAGES] = {};
    tu_shader_key keys[MESA_SHADER_STAGES] = {};
    tu_shader *compiled[MESA_SHADER_STAGES] = {};
    VkPipelineCreationFeedback feedback[MESA_SHADER_STAGES] = {};
    tu_pipeline_layout layout = {};
    layout.push_constant_size = shader::pushConstantBytes;
    keys[MESA_SHADER_FRAGMENT].dynamic_renderpass = true;
    for (auto *s : {vs.shader, fs.shader}) {
        nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
        auto &key = keys[s->info.stage];
        stages[s->info.stage] = s;
        tu_shader_key_subgroup_size(&key, false, false, nullptr, &compiler);
        tu_preprocess_nir(&compiler, s, &key);
    }
    if (tu_compile_nir(&compiler, stages, keys, &layout, nullptr, false, compiled, nullptr, feedback) != VK_SUCCESS)
        return false;
    for (unsigned i = 0; i < 2; ++i) {
        struct blob blob;
        blob_init(&blob);
        tu_shader_write(compiled[i ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX], &blob);
        print("adreno_tile_restore", variant * 2 + i, blob);
        blob_finish(&blob);
    }
    return true;
}

// ---- the shaders that build acceleration structures

const uint32_t leaf[] = {
#include "bvh/leaf.spv.h"
}, morton[] = {
#include "bvh/morton_sort_32.spv.h"
}, lbvhMain[] = {
#include "bvh/lbvh_main.spv.h"
}, lbvhGenerate[] = {
#include "bvh/lbvh_generate_ir.spv.h"
}, ploc[] = {
#include "bvh/ploc_internal.spv.h"
}, encodeNodes[] = {
#include "bvh/encode.spv.h"
}, writeHeader[] = {
#include "bvh/header.spv.h"
}, copyStructure[] = {
#include "bvh/copy.spv.h"
};

// Mesa itself makes the pipelines, of a device that only prints them. The phone's finds them by the keys that Mesa asks for.
struct Printer {
    struct tu_device *device;
    unsigned count = 0;
    size_t sizes[8] = {};
    char keys[8][64];                                  // as the inside of an array
    size_t keySizes[8] = {};

    void key(const void *data, size_t size) {
        size_t at = 0;
        for (size_t i = 0; i < size; i++)
            at += snprintf(keys[count] + at, sizeof keys[count] - at, "%u,", static_cast<const uint8_t *>(data)[i]);
        keySizes[count] = size;
    }
} printer;

VKAPI_ATTR VkResult VKAPI_CALL printerLayout(VkDevice, const VkPipelineLayoutCreateInfo *info, const VkAllocationCallbacks *, VkPipelineLayout *out) {
    auto *layout = static_cast<struct tu_pipeline_layout *>(calloc(1, sizeof(struct tu_pipeline_layout)));
    vk_object_base_init(&printer.device->vk, &layout->base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
    layout->push_constant_size = info->pPushConstantRanges[0].size;
    *out = tu_pipeline_layout_to_handle(layout);
    return VK_SUCCESS;
}

// As tu_compute_pipeline_create does it.
VKAPI_ATTR VkResult VKAPI_CALL printerPipeline(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *info,
                                               const VkAllocationCallbacks *, VkPipeline *out) {
    struct tu_compiler *compiler = &printer.device->shader_compiler;
    struct tu_shader_key key = {};
    tu_shader_key_subgroup_size(&key, false, info->stage.flags & VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                                vk_find_struct_const(&info->stage, PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO), compiler);
    void *memory = ralloc_context(nullptr);
    nir_shader *nir = tu_spirv_to_nir(printer.device, memory, 0, &info->stage, &key);
    if (!nir)
        return VK_ERROR_INITIALIZATION_FAILED;
    // The builders' threadgroups wait for one another (the sort for the passes
    // before, the prefix sums for the partition to the left): each has to get
    // its turn, however many of them spin.
    nir->info.occupancy_bounded_workgroup_fairness = true;
    struct ir3_shader_key ir3Key = {};
    struct tu_shader_info lowered = {};
    struct tu_shader *shader = nullptr;
    tu_lower_nir(compiler, nir, &key, &ir3Key, &lowered);
    if (tu_shader_create(compiler, &shader, nir, &key, &lowered, &ir3Key, nullptr, 0, tu_pipeline_layout_from_handle(info->layout), false) != VK_SUCCESS)
        return VK_ERROR_INITIALIZATION_FAILED;
    struct blob blob;
    blob_init(&blob);
    tu_shader_write(shader, &blob);
    print("adreno_bvh_shader", printer.count, blob);
    printer.sizes[printer.count++] = blob.size;
    blob_finish(&blob);
    ralloc_free(memory);

    auto *pipeline = static_cast<struct vk_object_base *>(calloc(1, sizeof(struct vk_object_base)));
    vk_object_base_init(&printer.device->vk, pipeline, VK_OBJECT_TYPE_PIPELINE);
    *out = reinterpret_cast<VkPipeline>(pipeline);
    return VK_SUCCESS;
}

bool printCommon(enum vk_meta_object_key_type type, std::span<const uint32_t> code, size_t constants, bool unaligned) {
    // tu_CmdBuildAccelerationStructuresKHR's.
    const struct vk_acceleration_structure_build_args args = {.subgroup_size = printer.device->vk.physical->properties.subgroupSize, .bvh_bounds_offset = offsetof(struct tu_accel_struct_header, aabb),
                                                              .morton_sort_workgroup_size = 512, .morton_sort_kvs_per_thread = 2};
    const struct { enum vk_meta_object_key_type type; uint32_t flags; } key = {type, 0};
    printer.key(&key, sizeof key);
    VkPipeline pipeline;
    return vk_get_bvh_build_pipeline_spv(&printer.device->vk, &printer.device->meta, type, code.data(), code.size_bytes(), constants, &args, 0, &pipeline,
                                         unaligned) == VK_SUCCESS;
}
bool printOwn(const char *name, std::span<const uint32_t> code, size_t constants) {      // tu_acceleration_structure.cc's
    printer.key(name, strlen(name));
    const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(constants)};
    const VkPipelineLayoutCreateInfo layoutInfo = {.pushConstantRangeCount = 1, .pPushConstantRanges = &range};
    VkPipelineLayout layout;
    printerLayout(VK_NULL_HANDLE, &layoutInfo, nullptr, &layout);
    const VkShaderModuleCreateInfo module = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = code.size_bytes(), .pCode = code.data()};
    const VkComputePipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &module, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"},
        .layout = layout,
    };
    VkPipeline pipeline;
    return printerPipeline(VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) == VK_SUCCESS;
}

bool printBuilders(const struct tu_compiler &compiler, uint32_t threads) {
    auto *device = printer.device = static_cast<struct tu_device *>(calloc(1, sizeof(struct tu_device)));
    auto *physical = static_cast<struct vk_physical_device *>(calloc(1, sizeof(struct vk_physical_device)));
    auto *instance = physical->instance = static_cast<struct vk_instance *>(calloc(1, sizeof(struct vk_instance)));
    instance->app_info.api_version = VK_API_VERSION_1_4;
    instance->base.client_visible = true;
    list_inithead(&instance->debug_utils.callbacks);
    list_inithead(&instance->debug_report.callbacks);
    vk_object_base_init(nullptr, &physical->base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
    vk_object_base_init(&device->vk, &device->vk.base, VK_OBJECT_TYPE_DEVICE);
    device->vk.base.client_visible = true;
    device->vk.physical = physical;
    memset(&physical->supported_features, true, sizeof physical->supported_features);      // or the translator warns
    physical->properties.subgroupSupportedOperations = ~0u;
    physical->properties.shaderSignedZeroInfNanPreserveFloat32 = true;
    // As tu_CmdBuildAccelerationStructuresKHR counts: the builders divide a workgroup by this size, and a wrong one loses nodes.
    physical->properties.subgroupSize = physical->properties.maxSubgroupSize = threads * (compiler.double_threadsize ? 2 : 1);
    physical->properties.minSubgroupSize = threads;
    device->vk.alloc = *vk_default_allocator();
    device->shader_compiler = compiler;
    device->compiler = compiler.ir3;
    device->vk.dispatch_table.CreatePipelineLayout = printerLayout;
    device->vk.dispatch_table.CreateComputePipelines = printerPipeline;
    if (vk_meta_device_init(&device->vk, &device->meta) != VK_SUCCESS ||
        !printCommon(VK_META_OBJECT_KEY_LEAF, leaf, sizeof(struct leaf_args), true) ||
        !printCommon(VK_META_OBJECT_KEY_MORTON, morton, sizeof(struct morton_sort_args), false) ||
        !printCommon(VK_META_OBJECT_KEY_LBVH_MAIN, lbvhMain, sizeof(struct lbvh_main_args), true) ||
        !printCommon(VK_META_OBJECT_KEY_LBVH_GENERATE_IR, lbvhGenerate, sizeof(struct lbvh_generate_ir_args), true) ||
        !printCommon(VK_META_OBJECT_KEY_PLOC, ploc, sizeof(struct ploc_args), false) ||
        !printOwn("encode", encodeNodes, sizeof(struct encode_args)) || !printOwn("header", writeHeader, sizeof(struct header_args)) ||
        !printOwn("copy", copyStructure, sizeof(struct copy_args)))
        return false;
    for (unsigned i = 0; i < printer.count; i++)
        printf("[[maybe_unused]] static const uint8_t adreno_bvh_key_%u[] = {%s};\n", i, printer.keys[i]);
    printf("[[maybe_unused]] static const struct { const uint8_t *key; size_t keySize; const uint8_t *data; size_t size; } adreno_bvh_shaders[] = {\n");
    for (unsigned i = 0; i < printer.count; i++)
        printf("{adreno_bvh_key_%u, %zu, adreno_bvh_shader_%u, %zu},\n", i, printer.keySizes[i], i, printer.sizes[i]);
    printf("};\n");
    return true;
}

}  // namespace

int main() {
    const struct fd_dev_id id = {.chip_id = shader::chipID};
    const struct fd_dev_info info = fd_dev_info(&id);
    const struct tu_compiler_options options = {};
    struct tu_compiler compiler;
    if (tu_compiler_init(&compiler, &id, &info, &options, info.props.max_sets - 1, info.props.supports_double_threadsize, shader::ucheTrapBase,
                         vk_default_allocator()) != VK_SUCCESS)
        return 1;

    // The shaders are stored as the structures in memory, so the two compilers must lay them out alike.
    printf("static_assert(sizeof(struct ir3_shader_variant) == %zu && sizeof(struct ir3_const_state) == %zu && "
           "sizeof(struct tu_const_state) == %zu);\n",
           sizeof(struct ir3_shader_variant), sizeof(struct ir3_const_state), sizeof(struct tu_const_state));
    size_t sizes[GLOBAL_SH_COUNT + 1];
    for (unsigned i = 0; i < GLOBAL_SH_COUNT; i++)
        sizes[i] = print(i, tu_global_shader(compiler.ir3, static_cast<enum global_shader>(i)));
    sizes[GLOBAL_SH_COUNT] = print(GLOBAL_SH_COUNT, tu_empty_fs(compiler.ir3));
    printf("[[maybe_unused]] static const struct { const uint8_t *data; size_t size; } tu_builtin_shaders[] = {\n");
    for (unsigned i = 0; i <= GLOBAL_SH_COUNT; i++)
        printf("{tu_builtin_shader_%u, %zu},\n", i, sizes[i]);
    printf("};\n");

    const nir_shader_compiler_options *nirOptions = ir3_get_compiler_options(compiler.ir3);
    const size_t preparing = printCompute(compiler, "adreno_mesh_step", 0, mesh_steps::make(nirOptions, mesh_steps::prepare, 1));
    const size_t gathering = printCompute(compiler, "adreno_mesh_step", 1, mesh_steps::make(nirOptions, mesh_steps::gather, mesh_steps::threads));
    if (!preparing || !gathering)
        return 1;
    printf("[[maybe_unused]] static const struct { const uint8_t *data; size_t size; } adreno_mesh_steps[] = "    // by adreno::MeshStep
           "{{adreno_mesh_step_0, %zu}, {adreno_mesh_step_1, %zu}};\n", preparing, gathering);
    const size_t patching = printCompute(compiler, "adreno_command_step", 0, command_steps::make(nirOptions));
    if (!patching)
        return 1;
    printf("[[maybe_unused]] static const struct { const uint8_t *data; size_t size; } adreno_command_step = {adreno_command_step_0, %zu};\n",
           patching);
    void (*const conversions[])(const Rows &) = {decode, encode, convertInstances, keepUserIDs, convertMatrix, convertTimes,
                                                         resolveSamples, accumulateVisibility, serializeBVH, deserializeBVH, measureBVH,
                                                         readTileFloat, readTileUInt, readTileInt, copyLines};        // by adreno::Conversion
    size_t conversionSizes[std::size(conversions)];
    for (unsigned i = 0; i < std::size(conversions); i++)
        if (!(conversionSizes[i] = printCompute(compiler, "adreno_conversion", i, conversion(nirOptions, conversions[i]))))
            return 1;
    printf("[[maybe_unused]] static const struct { const uint8_t *data; size_t size; } adreno_conversions[] = {\n");
    for (unsigned i = 0; i < std::size(conversions); i++)
        printf("{adreno_conversion_%u, %zu},\n", i, conversionSizes[i]);
    printf("};\n");
    for (unsigned i = 0; i < 3; ++i) {
        const glsl_base_type types[] = {GLSL_TYPE_FLOAT, GLSL_TYPE_UINT, GLSL_TYPE_INT};
        if (!printTileRestore(compiler, nirOptions, i, types[i])) return 1;
    }
    printf("[[maybe_unused]] static const struct { const uint8_t *data; size_t size; } adreno_tile_programs[] = {\n");
    for (unsigned i = 0; i < 6; ++i)
        printf("{adreno_tile_restore_%u, sizeof(adreno_tile_restore_%u)},\n", i, i);
    printf("};\n");
    return printBuilders(compiler, info.threadsize_base) ? 0 : 1;
}
