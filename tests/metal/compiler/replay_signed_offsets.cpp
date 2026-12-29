// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Check the lowered addresses without accessing the memory they represent.
#include "translator.h"
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Support/MemoryBuffer.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr uint64_t base = 0x123400000ull + 65536;

uint64_t address(nir_intrinsic_instr *op, unsigned src) {
    assert(nir_src_is_const(op->src[src]) && nir_src_is_const(op->src[src + 1]));
    return nir_src_as_uint(op->src[src]) + nir_src_as_uint(op->src[src + 1]);
}

void check(nir_shader *s, int index, int offset) {
    // Use the same address conversion and lowering as the Vulkan backend. The index stays
    // dynamic through both passes. Folding it earlier would miss a sign extension error.
    nir_convert_address_format(s, nir_var_mem_global, nir_address_format_64bit_global,
                               nir_address_format_64bit_global_32bit_offset);
    nir_lower_explicit_io(s, nir_var_mem_global, nir_address_format_64bit_global_32bit_offset);
    nir_validate_shader(s, "after global address lowering");
    auto b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
    nir_intrinsic_instr *load = nullptr, *store = nullptr;
    unsigned records = 0, indices = 0;
    nir_foreach_block(block, b.impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            auto *op = nir_instr_as_intrinsic(instr);
            switch (op->intrinsic) {
            case nir_intrinsic_load_global_offset:
            case nir_intrinsic_load_global_constant_offset:
                if (op->def.num_components == 2 && op->def.bit_size == 32) {
                    nir_def_rewrite_uses(&op->def, nir_unpack_64_2x32(&b, nir_imm_int64(&b, base)));
                    ++records;
                } else if (op->def.num_components == 1 && op->def.bit_size == 32) {
                    nir_def_rewrite_uses(&op->def, nir_imm_int(&b, index));
                    ++indices;
                } else {
                    assert(op->def.num_components == 1 && op->def.bit_size == 16 && !load);
                    load = op;
                }
                break;
            case nir_intrinsic_store_global_offset:
                assert(!store);
                store = op;
                break;
            default: break;
            }
        }
    }
    assert(records == 1 && indices == 1 && load && store);
    while (nir_opt_constant_folding(s)) {}
    nir_validate_shader(s, "after index specialization");
    assert(address(load, 0) == base + offset);
    assert(address(store, 1) == base + offset + 2);
}

}  // namespace

int main(int argc, char **argv) {
    assert(argc > 1 && (argc - 1) % 3 == 0);
    glsl_type_singleton_init_or_ref();
    nir_shader_compiler_options options{};
    options.has_global_offset = true;
    for (int a = 1; a < argc; a += 3) {
        auto file = llvm::MemoryBuffer::getFile(argv[a]);
        assert(file);
        llvm::LLVMContext context;
        auto module = llvm::parseBitcodeFile((*file)->getMemBufferRef(), context);
        assert(module);
        auto entry = compiler::readEntryPoint(**module);
        shader::CompileKey key{};
        key.stage = shader::Stage::Compute;
        key.samples = key.amplification = 1;
        auto translated = compiler::Translator(entry, **module, key, &options).run();
        assert(translated.stages.size() == 1);
        auto *s = translated.stages.front();
        check(s, std::atoi(argv[a + 1]), std::atoi(argv[a + 2]));
        ralloc_free(s);
    }
    glsl_type_singleton_decref();
    std::printf("Checked %d signed buffer offsets for loads and stores\n", (argc - 1) / 3);
}
