// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "compiler.h"
#include "loops.h"
#include "convolutions.h"
#include "tiled_products.h"
#include "tiles.h"
#include "machine_code.h"

#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/MemoryBuffer.h>

namespace compiler {

struct Compiler::State {
    CodeGenerator generator;
};

Compiler::Compiler(std::unique_ptr<State> state) : state(std::move(state)) {}
Compiler::~Compiler() = default;

std::unique_ptr<Compiler> Compiler::create(std::string &error) try {
    return std::unique_ptr<Compiler>(new Compiler(std::make_unique<State>()));
} catch (const std::exception &e) {
    error = e.what();
    return nullptr;
}

std::variant<std::vector<uint8_t>, std::string> Compiler::compile(std::span<const uint8_t> bitcode, const shader::CompileKey &key, std::span<const uint8_t> libraries) try {
    return compile(bitcode, key, libraries, true);
} catch (const Untiled &) {
    return compile(bitcode, key, libraries, false);
}

std::variant<std::vector<uint8_t>, std::string> Compiler::compile(std::span<const uint8_t> bitcode, const shader::CompileKey &key, std::span<const uint8_t> rest, bool tiles) try {
    llvm::LLVMContext context;
    llvm::StringRef bytes(reinterpret_cast<const char *>(bitcode.data()), bitcode.size());
    auto module = llvm::parseBitcodeFile(llvm::MemoryBufferRef(bytes, "function"), context);
    if (!module) return "The function's bitcode cannot be read: " + llvm::toString(module.takeError());
    Modules libraries;
    while (!rest.empty()) {
        uint32_t size;
        if (rest.size() < sizeof size) return "The dynamic libraries' bitcode is cut short";
        memcpy(&size, rest.data(), sizeof size);
        rest = rest.subspan(sizeof size);
        if (size > rest.size()) return "The dynamic libraries' bitcode is cut short";
        auto library = llvm::parseBitcodeFile(llvm::MemoryBufferRef({reinterpret_cast<const char *>(rest.data()), size}, "library"), context);
        if (!library) return "A dynamic library's bitcode cannot be read: " + llvm::toString(library.takeError());
        libraries.push_back(std::move(*library));
        rest = rest.subspan(size);
    }
    const EntryPoint entry = readEntryPoint(**module, libraries);
    if (entry.stage != key.stage) return "The function is not of the stage its key names";
    if (key.codedTextures && key.stage == shader::Stage::Vertex) return "Textures of video or BGR10_XR are not supported in vertex functions";
    if (entry.patchVertices != key.tessellation.vertices) return "The function is not made for the pipeline's patches";

    bool asks = false;
    const uint32_t settled = settleSize(entry, key, asks);
    if (tiles) straightenConvolutions(entry), straightenProducts(entry), readTiles(entry);
    spreadLoops(**module);
    auto [stages, raster, stage] = Translator(entry, **module, key, state->generator.options()).run();
    stage.assumes |= settled;
    stage.asksSize = asks;
    std::vector<uint8_t> code;
    state->generator.generate(std::move(stages), key, entry.maxTotalThreads, stage, code);
    if (!raster.empty()) {
        shader::CompiledStage vertex{};
        state->generator.generate(std::move(raster), key, 0, vertex, code);
        stage.codeBytes[1] = vertex.codeBytes[0];
    }

    std::vector<uint8_t> reply(sizeof stage + code.size());
    memcpy(reply.data(), &stage, sizeof stage);
    memcpy(reply.data() + sizeof stage, code.data(), code.size());
    return reply;
} catch (const Untiled &) {
    throw;
} catch (const std::exception &e) {
    return std::string(e.what());
}

}  // namespace compiler
