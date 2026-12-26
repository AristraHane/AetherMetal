// SPDX-License-Identifier: BSD-2-Clause-Patent
// The entry point of an AIR module as its metadata describes it. Nothing else reads that metadata.
#pragma once
#include "../ray_abi.h"
#include "../shader_abi.h"

#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace compiler {

// Something this compiler does not translate. The text is one sentence that names it, for the application's NSError.
struct Refusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One input or output of the entry point: a kind, then keys, some followed by integers.
class Item {
public:
    explicit Item(const llvm::MDNode *node, unsigned kindAt) : node(node), kindAt(kindAt) {}
    llvm::StringRef kind() const;                              // without its "air." prefix, like every key
    bool has(llvm::StringRef key) const { return position(key) != 0; }
    int64_t integer(unsigned afterKind) const;
    std::optional<int64_t> value(llvm::StringRef key, unsigned nth = 0) const;
    llvm::StringRef text(llvm::StringRef key) const;
    llvm::StringRef semantic(unsigned afterKind = 0) const;    // the name that connects a varying of the two stages
    llvm::StringRef word(unsigned afterKind) const;            // an operand that is a key
    Item nested(unsigned afterKind) const;                     // one that is a node of its own
    std::vector<Item> items(unsigned afterKind) const;         // one that lists nodes
    unsigned location() const { return value("location_index").value_or(0); }
    unsigned count() const { return value("location_index", 1).value_or(1); }
    std::string name() const;

private:
    unsigned position(llvm::StringRef key) const;

    const llvm::MDNode *node;
    unsigned kindAt;
};

struct Input : Item {
    Input(const Item &item, llvm::Argument *argument) : Item(item), argument(argument) {}
    llvm::Argument *argument;
};

// What the mesh of a mesh function is made of.
struct MeshType {
    std::vector<Item> vertex, primitive;
    unsigned vertices = 0, primitives = 0, corners = 0;       // the most there may be, and of each primitive
};

// A function that an intersector calls for a candidate it is not sure of.
struct IntersectionFunction {
    const llvm::Function *function;
    bool box;                                          // for bounding boxes, not triangles
    std::vector<Input> inputs;
    std::vector<std::string> outputs;                  // the kinds, by member of what it returns
};

using Modules = std::vector<std::unique_ptr<llvm::Module>>;

struct EntryPoint {
    shader::Stage stage;
    llvm::Function *function;
    std::vector<Input> inputs;                         // absent ones left out
    std::vector<std::optional<Item>> outputs;          // by member of the returned structure; empty where absent
    llvm::MapVector<const llvm::Value *, shader::SamplerState> samplers;         // constexpr samplers
    bool earlyFragmentTests = false;
    uint16_t threads[3] = {};                          // [[required_threads_per_threadgroup]]
    unsigned maxTotalThreads = 0;                      // [[max_total_threads_per_threadgroup]]
    unsigned maxMeshThreadgroups = 0;                  // object functions: [[max_total_threadgroups_per_mesh_grid]]
    MeshType mesh;
    unsigned patchVertices = 0;                        // post-tessellation vertex functions: 3 or 4, of the domain
    std::vector<const llvm::Function *> constructors;  // compute the program-scope constants that nothing folded
    std::vector<const llvm::Function *> linked;        // visible functions; a function pointer is shader::functionHandle of the name
    std::vector<IntersectionFunction> intersections;
    std::vector<const llvm::Module *> modules;         // the function's own and those of the dynamic libraries it reaches
    llvm::StringMap<const llvm::Function *> imports;   // what the libraries define of the functions these modules only declare
};

EntryPoint readEntryPoint(llvm::Module &, const Modules &libraries = {});     // the first library that has a name wins
bool samplesIntegers(llvm::StringRef function);

}  // namespace compiler
