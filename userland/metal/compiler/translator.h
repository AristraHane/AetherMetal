// SPDX-License-Identifier: BSD-2-Clause-Patent
// LLVM IR as Metal's compiler service hands it over, into NIR. LLVM's blocks become NIR gotos, pointers become derefs, and Mesa
// restructures and lowers both. Functions are inlined where they are called.
#pragma once
#include "air.h"
#include "simdgroups.h"

#include <llvm/IR/DataLayout.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/MathExtras.h>
#include <map>
#include <unordered_map>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

namespace compiler {

// A scalar, vector or pointer in def, an aggregate's members in members. A pointer to memory of the shader itself is a 32-bit
// deref or offset, one to a buffer a 64-bit deref or address; a texture or sampler is its heap slot, widened to 64 bits.
struct Value {
    nir_def *def = nullptr;
    std::vector<Value> members;
};

inline unsigned heldBits(unsigned bits) { return bits == 1 ? 1 : std::max(8u, unsigned(llvm::PowerOf2Ceil(bits))); }     // of an integer's width

enum AddressSpace { Private = 0, Device = 1, Constant = 2, Threadgroup = 3, Imageblock = 4, RayData = 5, Payload = 6, Mesh = 7, Resources = 8 };

// So many words of a stage's argument record, more bytes past offset.
nir_def *loadRecord(nir_builder *, shader::Stage, uint32_t offset, unsigned words, nir_def *more = nullptr);

// From BGR10_XR's codes and to them, see shader::ColorCode.
nir_def *decode(nir_builder *, nir_def *texel);
nir_def *encode(nir_builder *, nir_def *colour, shader::ColorCode);

nir_def *loadInstance(nir_builder *);                  // Metal's instance_id, which counts from the base instance

// What precedes a post-tessellation vertex function, in tessellation.cpp: Vulkan's vertex and control stages. They hand it the patch
// and the instance it belongs to at patchLocation.
std::vector<nir_shader *> patchStages(const shader::Tessellation &, const shader::Arguments &, const nir_shader_compiler_options *);
constexpr unsigned patchLocation = VARYING_SLOT_PATCH0;

// Where a mesh hands the primitive_id it set to the fragment function, and what stands there in CompiledStage::varyings.
constexpr unsigned primitiveLocation = 31;
uint32_t primitiveName();

// Where a mesh threadgroup's slot keeps what the function sets: places are in bytes. See mesh.cpp.
struct MeshSlot {
    struct Member { Item item; unsigned at, words; bool isFloat; std::optional<unsigned> location; };        // place: from the vertex or primitive
    std::vector<Member> vertex, primitive;
    unsigned vertexBytes = 0, primitiveBytes = 0;      // of each
    unsigned vertices = 0, primitives = 0, indices = 0;        // where they start
};

struct Translation {
    std::vector<nir_shader *> stages;                  // the caller frees them with ralloc_free
    std::vector<nir_shader *> raster;                  // of a mesh function: the vertex shader that draws what it made
    shader::CompiledStage stage;                       // all but codeBytes and threadExecutionWidth
};

class Translator {
public:
    Translator(const EntryPoint &, const llvm::Module &, const shader::CompileKey &, const nir_shader_compiler_options *);
    ~Translator();
    Translation run();

    // What builtin emitters use.
    unsigned tensorWords();
    nir_builder b{};
    const EntryPoint &entry;
    const shader::CompileKey &key;
    const llvm::DataLayout &layout;
    shader::CompiledStage stage{};

    Value get(const llvm::Value *);
    nir_def *def(const llvm::Value *value) { return get(value).def; }
    Value zero(llvm::Type *type) { return filled(type, true); }
    nir_def *fit(nir_def *, llvm::Type *, bool isSigned = false);        // to the type's width, and the number of its components

    // memory.cpp
    const glsl_type *type(llvm::Type *);
    bool sharesImageblock() const { return entry.stage == shader::Stage::Compute && !key.tile; }        // it lies in threadgroup memory
    bool inBuffers(unsigned space) const { return space == Device || space == Constant || space == Payload || space == Resources || (space == Imageblock && !sharesImageblock()); }
    unsigned pointerBits(const llvm::Type *t) const { return inBuffers(t->getPointerAddressSpace()) ? 64 : 32; }
    nir_deref_instr *deref(const llvm::Value *pointer, llvm::Type *pointee, unsigned align = 0);
    unsigned access(const llvm::Value *pointer, uint64_t bytes);          // what is known of all memory it leads to
    nir_def *interpolate(const llvm::CallInst &, llvm::StringRef where);
    Value load(nir_deref_instr *, llvm::Type *, unsigned access);
    void store(nir_deref_instr *, llvm::Type *, const Value &, unsigned access);
    void copy(const llvm::Value *to, const llvm::Value *from, uint64_t bytes, unsigned toAlign, unsigned fromAlign, bool overlapping);
    nir_block *block();
    void each(nir_def *first, nir_def *end, nir_def *step, llvm::function_ref<void(nir_def *)>);          // a loop
    void fill(const llvm::Value *to, uint8_t byte, uint64_t bytes, unsigned align);

    // stage_io.cpp
    std::optional<unsigned> neighbours();              // the axis that a simdgroup's threads follow each other on, counted on from then on
    nir_def *heapSlot(const llvm::Value *resource) {
        nir_def *id = nir_u2u32(&b, def(resource));
        // A pool ID counts groups of slots. The shift also discards the tag bit.
        static_assert(shader::poolTextureBit == 1u << 31);
        return nir_bcsel(&b, nir_ilt(&b, id, nir_imm_int(&b, 0)), nir_ishl_imm(&b, id, shader::poolTextureShift), id);
    }
    nir_def *recordWords(uint32_t offset, unsigned words) { return loadRecord(&b, entry.stage, offset, words); }
    nir_def *view(uint32_t member);                    // of a shader::View
    nir_def *systemValue(llvm::StringRef kind);        // null when no such kind exists in this stage
    nir_def *attachment(unsigned index, llvm::Type *);
    std::optional<unsigned> codedTexture(const llvm::Value *);            // its index, for one that TextureCodes describes
    nir_def *samplerSlot(const llvm::Value *sampler, bool integers);      // for a texture of integers or not
    nir_def *plainSampler(VkFilter);                                      // one that assignArguments foresaw

    // imageblock.cpp
    nir_def *imageblockWords(uint32_t member, unsigned words);
    nir_def *turnedRows() { return imageblockWords(offsetof(shader::Imageblock, turnedRows), 1); }     // see CompileKey::turns
    nir_def *pixelAddress(nir_def *position, nir_def *sample = nullptr);          // in the tile, of what the application laid out
    Value loadColor(unsigned attachment, nir_def *position, nir_def *sample, llvm::Type *, bool isSigned);
    void storeColor(unsigned attachment, nir_def *position, nir_def *sample, nir_def *texel, llvm::Type *, bool isSigned);

    nir_def *asVarying(const Item &, nir_def *, bool isFloat);             // 32 bits wide
    void setMesh(llvm::StringRef what, llvm::ArrayRef<nir_def *> operands); // mesh.cpp: of the mesh, or of the grid to launch

    // raytracing.cpp
    Value rayTracing(const struct Call &);
    static nir_def *handle(nir_builder *b, const llvm::Function &f) { return nir_imm_int(b, shader::functionHandle(f.getName().data(), f.getName().size())); }

    nir_def *choose(nir_def *condition, llvm::function_ref<nir_def *()> then, nir_def *otherwise);       // vectors of 32-bit floats

private:
    using Frame = std::unordered_map<const llvm::Value *, Value>;
    using Leaves = std::vector<nir_variable *>;

    // translator.cpp
    Value filled(llvm::Type *, bool zero);
    Value constant(const llvm::Constant *);
    Value call(const llvm::Function &, std::vector<Value> arguments);
    Value callLinked(const llvm::CallInst &);
    Value invoke(const llvm::CallInst &);
    Value instruction(const llvm::Instruction &);
    void branch(const llvm::Instruction *terminator, std::unordered_map<const llvm::BasicBlock *, nir_block *> &, nir_block *after);
    nir_def *compare(const llvm::CmpInst &);
    Value select(nir_def *condition, const Value &, const Value &, llvm::Type *);
    void addLeaves(llvm::Type *, bool inShader, Leaves &);
    void put(const Value &, const Leaves &, unsigned &at);
    Value take(llvm::Type *, const Leaves &, unsigned &at);
    void finish();
    std::optional<std::optional<unsigned>> alongAxis;  // see neighbours

    // raytracing.cpp
    struct RayQuery {
        nir_variable *state, *structure, *parameters[11];      // Mesa's own; the structure's address; what Metal's intersection_params holds
    };
    struct Interpolant {
        unsigned location;
        bool perspective;
        nir_variable *variable;                        // once a call has told its type
    };
    std::vector<Interpolant> interpolants;             // an interpolant is a pointer: its place in here, from 1
    std::vector<RayQuery> rayQueries;                  // an intersection_query is a pointer: its place in here, from 1
    friend struct RayTracing;

    // memory.cpp
    nir_def *global(const llvm::GlobalVariable *);
    nir_def *address(const llvm::GEPOperator &);
    bool inShader(const llvm::Value *pointer);         // whether it leads to the shader's own memory
    nir_variable_mode mode(const llvm::Value *pointer);
    nir_constant *initializer(const llvm::Constant *);
    void repeat(unsigned count, llvm::function_ref<void(nir_def *)>);
    void lowerMemory();
    void readParametersAhead();
    void readThroughDescriptors();                     // see described.cpp
    void keepSigns();
    bool readTable(nir_builder *, nir_intrinsic_instr *);

    // stage_io.cpp
    void assignArguments();
    Value argument(const Input &);
    std::optional<unsigned> varying(const Item &);
    nir_def *asIndex(const Item &, nir_def *);
    nir_def *meshPrimitive();
    nir_def *patchInput(unsigned lane);
    Value slots(const Input &, llvm::Type *, unsigned index);
    uint32_t recordOffset(const Input &, unsigned index);
    std::optional<unsigned> tableElement(nir_def *slot);
    nir_def *placeInAttachment(nir_def *position);     // imageblock.cpp
    nir_def *shaderInput(unsigned location, llvm::Type *, const Item *);
    nir_deref_instr *imageblockPixel(llvm::Type *);    // a fragment's own
    void output(const Item &, const Value &, llvm::Type *);
    void outputView();
    void outputVariable(unsigned location, glsl_base_type, nir_def *, unsigned index = 0);
    nir_def *constantSampler(const shader::SamplerState &);                // one that assignArguments foresaw

    // mesh.cpp
    void arrangeMesh();                                // the slot
    void beginMesh();                                  // before the function: finds the slot, and nothing is in it
    nir_def *launched(llvm::StringRef kind);           // a system value of a mesh function that an object function launches
    nir_def *drawWords(uint32_t offset, unsigned words);                   // of the MeshDraw
    nir_def *drawAddress(uint32_t offset) { return nir_pack_64_2x32(&b, drawWords(offset, 2)); }
    std::vector<nir_shader *> rasterStage();

    const llvm::Module &module;
    unsigned descriptorWords = 0;                      // deferred until tensor_inline is used
    MeshSlot slot;
    nir_def *slotAddress = nullptr;                    // mesh
    nir_def *payload = nullptr, *gridAddress = nullptr;                    // object
    nir_def *launchedGrid = nullptr, *launchedAt = nullptr;                // launched: the threadgroups of the mesh grid, and this one's place
    nir_shader *shader = nullptr;
    nir_variable *patch = nullptr;
    nir_def *layerOut = nullptr, *viewportOut = nullptr;    // what a vertex function returns
    nir_function_impl *impl = nullptr;
    Frame *frame = nullptr;
    std::vector<const llvm::Function *> calls;         // the functions being inlined
    std::unordered_map<const llvm::GlobalVariable *, nir_variable *> globals;
    std::unordered_map<const llvm::Type *, const glsl_type *> types;
    std::unordered_map<const nir_def *, unsigned> codedSlots;             // of the coded textures, by the value that holds the slot
    struct Table { uint32_t offset; unsigned first; bool addresses; };
    std::unordered_map<const nir_variable *, Table> tables;               // resource arrays, which stay in the record: variables of nir_var_uniform
    bool privateResources = false;                     // whether pointers to resources may lead to the function's own memory
    const Table *tableOf(nir_deref_instr *);
    const Table *tableOf(nir_def *place) { return nir_def_instr(place)->type == nir_instr_type_deref ? tableOf(nir_def_as_deref(place)) : nullptr; }
    nir_def *tableEntry(nir_builder *, const Table &, nir_def *at);
    nir_def *tableAddress(nir_def *place);
    nir_def *kept(nir_def *pointer, llvm::Type *);     // a pointer as memory holds it
    nir_def *readResource(nir_def *address);
};

}  // namespace compiler
