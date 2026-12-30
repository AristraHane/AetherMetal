// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's intermediate representation of one shader stage into Adreno machine code.
#pragma once
#include "../shader_abi.h"

#include <memory>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace compiler {

class Compiler {
public:
    static std::unique_ptr<Compiler> create(std::string &error);
    ~Compiler();

    // One vertex, fragment or kernel function, specialized and linked. Returns a shader::CompiledStage with the code after it, or one
    // sentence on what is not supported.
    // LIBRARIES is the bitcode of the dynamic libraries it may call, each preceded by its size in 32 bits, in the order they are searched.
    std::variant<std::vector<uint8_t>, std::string> compile(std::span<const uint8_t> bitcode, const shader::CompileKey &, std::span<const uint8_t> libraries = {});

private:
    struct State;
    explicit Compiler(std::unique_ptr<State>);
    std::variant<std::vector<uint8_t>, std::string> compile(std::span<const uint8_t> bitcode, const shader::CompileKey &, std::span<const uint8_t> libraries, bool tiles);
    std::unique_ptr<State> state;
};

}  // namespace compiler
