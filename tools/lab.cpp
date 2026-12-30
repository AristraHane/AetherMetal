// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// The shader compiler of the driver on the Mac, over whole .metallib files: what does not compile, or the machine code of what does.
//
//   lab [-n REGEX] [-j JOBS] [-s SAMPLES] [-v] FILE.metallib...      one line for each refusal; -v also the size of each function
//   lab [-t W,H,D] ...     kernels for threadgroups of that size, as the driver compiles them anew once it knows it
//   lab [-m] [-f FRAGMENT] ...        for mesh functions: an object function launches them; the fragment function of the same file they feed
//   IR3_SHADER_DEBUG=fs MESA_LOG_LEVEL=debug MESA_LOG=file lab -n '^fs_tex$' FILE      Turnip's listing of the machine code
//
// Each function is compiled in a process of its own: a failed assertion is one line too. Functions with constants or for linking
// come as they lie in the file, not specialized, which the translator says. A .air file (metal -c) is one module: of one entry point and,
// as Metal's service links them, the visible and intersection functions it calls.
#include "../userland/metal/compiler/compiler.h"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <regex>
#include <sys/wait.h>
#include <unistd.h>

constexpr int linked = 100;
struct Function { std::string file, name; int type; std::vector<uint8_t> code; };
static bool launched;
static unsigned threads[3];
static std::string fragment;
static std::vector<Function> everything;

template <class T> static T at(const std::vector<uint8_t> &b, size_t o) { T v{}; if (o + sizeof v <= b.size()) memcpy(&v, &b[o], sizeof v); return v; }

static void library(const std::string &file, const std::vector<uint8_t> &b, std::vector<Function> &out) {
    const uint64_t list = at<uint64_t>(b, 0x18), code = at<uint64_t>(b, 0x48);
    const uint32_t count = at<uint32_t>(b, list);
    size_t o = list + 4;
    for (uint32_t i = 0; i < count && o + 8 < b.size(); ++i) {
        const size_t end = o + at<uint32_t>(b, o);
        Function f{file, "", -1, {}};
        uint64_t size = 0, offset = 0;
        for (size_t t = o + 4; t + 6 <= end && t + 6 <= b.size();) {
            const std::string tag(reinterpret_cast<const char *>(&b[t]), 4);
            if (tag == "ENDT") break;
            const uint16_t length = at<uint16_t>(b, t + 4);
            if (tag == "NAME") f.name = reinterpret_cast<const char *>(&b[t + 6]);
            if (tag == "TYPE") f.type = b[t + 6];
            if (tag == "MDSZ") size = at<uint64_t>(b, t + 6);
            if (tag == "OFFT") offset = at<uint64_t>(b, t + 6 + 16);
            t += 6 + length;
        }
        if (code + offset + size <= b.size()) f.code.assign(&b[code + offset], &b[code + offset] + size);
        out.push_back(std::move(f));
        o = end;
    }
}

static void open(const std::string &file, std::vector<Function> &out) {
    std::vector<uint8_t> b;
    FILE *f = fopen(file.c_str(), "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    b.resize(size_t(ftell(f)));
    rewind(f);
    if (fread(b.data(), 1, b.size(), f) != b.size()) b.clear();
    fclose(f);
    if (at<uint32_t>(b, 0) == 0xcbfebabe)                 // more than one GPU
        for (uint32_t i = 0; i < at<uint32_t>(b, 4); ++i) {
            const uint64_t o = at<uint32_t>(b, 8 + 20 * i + 8), n = at<uint32_t>(b, 8 + 20 * i + 12);
            if (o + n <= b.size() && at<uint32_t>(b, o) == 0x424c544d) library(file, {b.begin() + long(o), b.begin() + long(o + n)}, out);
        }
    else if (at<uint32_t>(b, 0) == 0x424c544d) library(file, b, out);
    else if (at<uint32_t>(b, 0) == 0xdec04342 || at<uint32_t>(b, 0) == 0x0b17c0de) out.push_back({file, "module", linked, std::move(b)});
}

static std::string compile(const Function &f, unsigned samples, bool &good) {
    static std::string error;
    static auto compiler = compiler::Compiler::create(error);
    static const char *const kinds[] = {"", "", "", "a function to link", "a visible function", "an extern function", "an intersection function", "a mesh function", "an object function"};
    const bool isMesh = f.type == 7, isObject = f.type == 8;
    if (f.type == linked)
        for (int stage = 0;; ++stage) {
            auto text = compile({f.file, f.name, stage, f.code}, samples, good);
            if (stage == 2 || text != "The function is not of the stage its key names") return text;
        }
    if (f.type < 0 || (f.type > 2 && !isMesh && !isObject)) return std::string("this is ") + (f.type >= 0 && f.type < 9 ? kinds[f.type] : "of another type");
    shader::CompileKey key{};
    key.stage = isMesh ? shader::Stage::Mesh : isObject ? shader::Stage::Object : shader::Stage(f.type);
    key.samples = uint8_t(samples);
    key.amplification = 1;
    if (f.type == 2) for (int i = 0; i < 3; ++i) key.threads[i] = uint16_t(threads[i]);
    static constexpr std::string_view ofTiles = "implicit_imageblock";       // no compute function has one, and only its calls tell
    key.tile = f.type == 2 && std::string_view(reinterpret_cast<const char *>(f.code.data()), f.code.size()).find(ofTiles) != std::string_view::npos;
    key.meshed = isMesh && launched;
    if (isMesh && !fragment.empty())
        for (const Function &other : everything)
            if (other.file == f.file && other.name == fragment) {
                shader::CompileKey its{};
                its.stage = shader::Stage::Fragment;
                its.samples = its.amplification = 1;
                its.meshed = 1;
                auto read = compiler->compile(other.code, its);
                if (auto *code = std::get_if<0>(&read)) memcpy(key.varyings, code->data() + offsetof(shader::CompiledStage, varyings), sizeof key.varyings);
            }
    if (f.type == 0) for (auto &v : key.varyings) v = ~0u;
    auto made = compiler->compile(f.code, key);
    if (auto *why = std::get_if<std::string>(&made)) return *why;
    good = true;
    return std::to_string(std::get<0>(made).size()) + " bytes";
}

int main(int argc, char **argv) {
    std::string name = ".";
    unsigned jobs = 6, samples = 1;
    bool all = false;
    int c;
    while ((c = getopt(argc, argv, "n:j:s:f:t:mv")) != -1)
        if (c == 'n') name = optarg; else if (c == 'j') jobs = unsigned(atoi(optarg)); else if (c == 's') samples = unsigned(atoi(optarg)); else if (c == 'v') all = true; else if (c == 'm') launched = true; else if (c == 'f') fragment = optarg; else if (c == 't') sscanf(optarg, "%u,%u,%u", threads, threads + 1, threads + 2); else return 2;
    std::vector<Function> functions;
    for (int i = optind; i < argc; ++i) open(argv[i], functions);
    if (!fragment.empty()) everything = functions;
    const std::regex wanted(name);
    std::erase_if(functions, [&](const Function &f) { return !std::regex_search(f.name, wanted); });
    // One process works through the list until one function ends it; another goes on behind that one.
    std::map<pid_t, unsigned> parts;
    std::vector<unsigned> next(jobs);
    auto start = [&](unsigned part) {
        fflush(stdout);
        const pid_t p = fork();
        if (p) { parts[p] = part; return; }
        const std::string mark = std::string(getenv("TMPDIR") ?: "/tmp/") + "turnipmetal-lab." + std::to_string(getppid()) + "." + std::to_string(part);
        for (unsigned i = next[part]; i < functions.size() / jobs + 1; ++i) {
            const size_t at = size_t(i) * jobs + part;
            if (at >= functions.size()) break;
            const int fd = ::open(mark.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
            write(fd, &i, sizeof i);
            close(fd);
            const auto &f = functions[at];
            bool good = false;
            alarm(60);
            const auto text = compile(f, samples, good);
            if (!good || all) printf("%s\t%s\t%s\t%s\n", good ? "OK" : "NO", f.file.c_str(), f.name.c_str(), text.c_str());
            fflush(stdout);
        }
        _exit(0);
    };
    for (unsigned p = 0; p < jobs; ++p) start(p);
    unsigned died = 0;
    for (int status; !parts.empty();) {
        const pid_t p = wait(&status);
        if (p < 0 || !parts.count(p)) break;
        const unsigned part = parts[p];
        parts.erase(p);
        const std::string mark = std::string(getenv("TMPDIR") ?: "/tmp/") + "turnipmetal-lab." + std::to_string(getpid()) + "." + std::to_string(part);
        if (WIFSIGNALED(status)) {
            unsigned i = 0;
            const int fd = ::open(mark.c_str(), O_RDONLY);
            read(fd, &i, sizeof i);
            close(fd);
            const auto &f = functions[size_t(i) * jobs + part];
            printf("NO\t%s\t%s\tends by signal %d\n", f.file.c_str(), f.name.c_str(), WTERMSIG(status));
            ++died;
            next[part] = i + 1;
            start(part);
        } else unlink(mark.c_str());
    }
    fprintf(stderr, "%zu functions, %u ended the compiler\n", functions.size(), died);
}
