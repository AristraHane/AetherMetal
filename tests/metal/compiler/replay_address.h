// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// The copy and matrix fixtures access ordinary 64-bit globals and read-only
// SSBO windows. Keep all three descriptor words until a memory operation.
#pragma once

namespace replay {

template <class Cell>
void deref(nir_deref_instr *d, Cell &out, const Cell &parent, uint64_t index) {
    uint64_t offset = 0;
    if (d->deref_type != nir_deref_type_cast) {
        CHECK(d->deref_type == nir_deref_type_array || d->deref_type == nir_deref_type_ptr_as_array);
        offset = index * nir_deref_instr_array_stride(d);
    }
    if (d->modes == nir_var_mem_ssbo) {
        CHECK(d->def.num_components == 3 && d->def.bit_size == 32);
        CHECK(d->parent.ssa->num_components == 3 && d->parent.ssa->bit_size == 32);
        out = parent;
        out[2].u32 += uint32_t(offset);
    } else {
        CHECK(d->def.num_components == 1 && d->parent.ssa->num_components == 1);
        const uint64_t base = nir_const_value_as_uint(parent[0], d->parent.ssa->bit_size);
        out[0].u64 = base + offset;
    }
}

template <class Cell>
uint64_t readAddress(nir_src src, const Cell &value, unsigned size) {
    CHECK(nir_src_is_deref(src) && size);
    if (nir_src_as_deref(src)->modes != nir_var_mem_ssbo) {
        CHECK(src.ssa->num_components == 1 && src.ssa->bit_size == 64);
        return value[0].u64;
    }
    CHECK(src.ssa->num_components == 3 && src.ssa->bit_size == 32);
    const uint32_t slot = value[1].u32;
    CHECK(!value[0].u32 && slot >= shader::firstWindow && slot < shader::byteWindowSlot(shader::byteWindows));
    const uint64_t offset = value[2].u32;
    if (slot >= shader::firstByteWindow) {
        const unsigned window = (slot - shader::firstByteWindow) / 2;
        CHECK(offset + size <= shader::byteWindowBytes);
        return shader::byteWindowStart(window) + offset;
    }
    const unsigned window = (slot - shader::firstWindow) / 2;
    CHECK(offset + size <= shader::windowBytes);
    return shader::windowStart(window) + offset;
}

}  // namespace replay
