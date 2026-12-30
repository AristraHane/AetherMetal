// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "simdgroups.h"

#include <bit>
#include <functional>
#include <string_view>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

namespace compiler {

namespace {

struct Waves {
    nir_builder *b;
    unsigned wave, threads, said;

    nir_def *lane() const { return nir_load_subgroup_invocation(b); }           // of the wave
    nir_def *member() const { return nir_iand_imm(b, lane(), threads - 1); }    // of the simdgroup
    nir_def *start() const { return nir_iand_imm(b, lane(), ~(threads - 1)); }

    // The members for which it is true, one bit each.
    nir_def *members(nir_def *x) const {
        nir_def *lanes = nir_ballot(b, 4, 32, x);
        nir_def *word = wave > 32 ? nir_vector_extract(b, lanes, nir_ushr_imm(b, lane(), 5)) : nir_channel(b, lanes, 0);
        if (threads == 32) return word;
        return nir_iand_imm(b, nir_ushr(b, word, nir_iand_imm(b, start(), 31)), (1u << threads) - 1);
    }

    // What VALUE makes in each simdgroup while only its threads run. VALUE is given the simdgroup's first lane.
    nir_def *apart(const std::function<nir_def *(unsigned)> &value, unsigned first = 0) const {
        if (first + threads == wave) return value(first);
        nir_if *branch = nir_push_if(b, nir_ult_imm(b, lane(), first + threads));
        nir_def *here = value(first);
        nir_push_else(b, branch);
        nir_def *others = apart(value, first + threads);
        nir_pop_if(b, branch);
        return nir_if_phi(b, here, others);
    }

    nir_def *replacement(nir_intrinsic_instr *i) const {
        nir_def *x = nir_intrinsic_infos[i->intrinsic].num_srcs ? i->src[0].ssa : nullptr;
        // The operation itself, with another operand where it has one.
        auto again = [&](nir_def *operand = nullptr) {
            auto *copy = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &i->instr));
            if (operand) copy->src[1] = nir_src_for_ssa(operand);
            nir_builder_instr_insert(b, &copy->instr);
            return &copy->def;
        };
        switch (i->intrinsic) {
        case nir_intrinsic_load_subgroup_invocation: return member();
        case nir_intrinsic_load_subgroup_size: return nir_imm_int(b, said);
        case nir_intrinsic_load_subgroup_id: {             // of the simdgroup, and what is only of the wave stays known as such
            const unsigned shift = std::countr_zero(wave / threads);
            nir_foreach_use_safe(use, &i->def) {
                nir_instr *user = nir_src_use_instr(use);
                if (user->type != nir_instr_type_alu) continue;
                auto *alu = nir_instr_as_alu(user);
                if (alu->op != nir_op_ushr || &alu->src[0].src != use || !nir_src_is_const(alu->src[1].src)) continue;
                const unsigned count = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) & 31;
                if (count < shift || alu->def.num_components != 1) continue;
                nir_def_replace(&alu->def, nir_ushr_imm(b, again(), count - shift));
            }
            return nir_ior(b, nir_ishl_imm(b, again(), shift), nir_ushr_imm(b, lane(), std::countr_zero(threads)));
        }
        case nir_intrinsic_ballot: return nir_pad_vector_imm_int(b, members(x), 0, 4);
        case nir_intrinsic_elect: return nir_ieq(b, nir_find_lsb(b, members(nir_imm_true(b))), member());
        case nir_intrinsic_vote_any: return nir_ine_imm(b, members(x), 0);
        case nir_intrinsic_vote_all: return nir_ieq_imm(b, members(nir_inot(b, x)), 0);
        case nir_intrinsic_read_first_invocation: return apart([&](unsigned) { return again(); });
        case nir_intrinsic_read_invocation: return apart([&](unsigned first) { return again(nir_iadd_imm(b, i->src[1].ssa, first)); });
        case nir_intrinsic_shuffle: return nir_shuffle(b, x, nir_iadd(b, start(), i->src[1].ssa));
        case nir_intrinsic_rotate: {
            nir_def *count = nir_iand_imm(b, i->src[1].ssa, threads - 1), *rest = nir_isub(b, nir_imm_int(b, threads), count);
            return nir_bcsel(b, nir_ult(b, member(), rest), nir_shuffle_down(b, x, count), nir_shuffle_up(b, x, rest));
        }
        case nir_intrinsic_reduce:
            if (!nir_intrinsic_cluster_size(i)) nir_intrinsic_set_cluster_size(i, threads);
            return nullptr;
        case nir_intrinsic_inclusive_scan: case nir_intrinsic_exclusive_scan: return apart([&](unsigned) { return again(); });
        default: return nullptr;                       // among them quads, and shuffles whose other lane is undefined outside the simdgroup
        }
    }
};

}  // namespace

void splitWaves(nir_shader *shader, unsigned wave, unsigned threads, unsigned said) {
    nir_foreach_function_impl(impl, shader) {
        std::vector<nir_intrinsic_instr *> all;
        nir_foreach_block(block, impl)
            nir_foreach_instr(instruction, block)
                if (instruction->type == nir_instr_type_intrinsic && (wave != threads || nir_instr_as_intrinsic(instruction)->intrinsic == nir_intrinsic_as_uniform)) all.push_back(nir_instr_as_intrinsic(instruction));
        nir_builder b = nir_builder_create(impl);
        const Waves waves{&b, wave, threads, said};
        bool changed = false;
        for (auto *i : all) {
            b.cursor = nir_before_instr(&i->instr);
            nir_def *made = waves.replacement(i);
            if (!made) continue;
            nir_def_replace(&i->def, made);
            changed = true;
        }
        nir_progress(changed, impl, nir_metadata_none);
    }
}

void orderThreads(nir_shader *shader) {
    auto knowsItsSimdgroup = [](nir_intrinsic_instr *i) {
        return nir_intrinsic_has_semantic(i, NIR_INTRINSIC_SUBGROUP) || (i->intrinsic == nir_intrinsic_barrier && nir_intrinsic_execution_scope(i) == SCOPE_SUBGROUP);
    };
    nir_foreach_function_impl(impl, shader)
        nir_foreach_block(block, impl)
            nir_foreach_instr(instruction, block)
                if (instruction->type == nir_instr_type_intrinsic && knowsItsSimdgroup(nir_instr_as_intrinsic(instruction)))
                    shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
}

bool packGroups(nir_shader *shader, const uint16_t threads[3], unsigned shift, unsigned axis, unsigned strideOffset, unsigned constantBytes) {
    nir_function_impl *impl = nir_shader_get_entrypoint(shader);
    std::vector<nir_intrinsic_instr *> all;
    nir_foreach_block(block, impl)
        nir_foreach_instr(instruction, block)
            if (instruction->type == nir_instr_type_intrinsic) all.push_back(nir_instr_as_intrinsic(instruction));

    nir_builder b = nir_builder_at(nir_before_impl(impl));
    nir_def *place = nir_load_local_invocation_id(&b), *wide = nir_load_workgroup_id(&b), *groups = nir_load_num_workgroups(&b);
    nir_def *deep = nir_channel(&b, place, 2), *which = nir_udiv_imm(&b, deep, threads[2]);
    nir_def *local = nir_vector_insert_imm(&b, place, nir_umod_imm(&b, deep, threads[2]), 2);
    nir_def *group = nir_vector_insert_imm(&b, wide, nir_ior(&b, nir_ishl_imm(&b, nir_channel(&b, wide, axis), shift), which), axis);
    nir_def *count = nir_vector_insert_imm(&b, groups, nir_ishl_imm(&b, nir_channel(&b, groups, axis), shift), axis);
    nir_def *size = nir_imm_ivec3(&b, threads[0], threads[1], threads[2]);
    nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, strideOffset), .base = 0, .range = constantBytes);
    nir_def *start = nir_imul(&b, which, stride);

    for (auto *i : all) {
        b.cursor = nir_before_instr(&i->instr);
        nir_def *made = nullptr;
        switch (i->intrinsic) {
        case nir_intrinsic_load_local_invocation_id: made = local; break;
        case nir_intrinsic_load_workgroup_id: made = group; break;
        case nir_intrinsic_load_num_workgroups: made = count; break;
        case nir_intrinsic_load_workgroup_size: made = size; break;
        case nir_intrinsic_load_global_invocation_id: made = nir_iadd(&b, nir_imul(&b, group, size), local); break;
        case nir_intrinsic_load_local_invocation_index: case nir_intrinsic_load_global_invocation_index: case nir_intrinsic_load_workgroup_index:
        case nir_intrinsic_load_subgroup_id: case nir_intrinsic_load_num_subgroups: return false;
        case nir_intrinsic_load_shared: case nir_intrinsic_store_shared: case nir_intrinsic_shared_atomic: case nir_intrinsic_shared_atomic_swap: {
            nir_src *offset = nir_get_io_offset_src(i);
            nir_src_rewrite(offset, nir_iadd(&b, offset->ssa, start));
            continue;
        }
        default:
            if (std::string_view(nir_intrinsic_infos[i->intrinsic].name).find("shared") != std::string_view::npos) return false;
            continue;
        }
        nir_def_replace(&i->def, i->def.bit_size == 32 ? made : nir_u2uN(&b, made, i->def.bit_size));
    }
    auto &info = shader->info;
    info.workgroup_size[2] = threads[2] << shift;
    info.shared_size <<= shift;
    info.derivative_group = DERIVATIVE_GROUP_LINEAR;   // so the threads of each are neighbours in the wave
    nir_progress(true, impl, nir_metadata_none);
    return true;
}

}  // namespace compiler
