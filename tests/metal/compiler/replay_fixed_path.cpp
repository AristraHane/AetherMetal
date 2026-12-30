// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Synthetic LLVM inputs. No device, binary cache or application data needed.
#include "../../../userland/metal/compiler/fixed_path.h"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
static unsigned tests;
static void require(bool ok) {
    ++tests;
    if (!ok) {
        std::fprintf(stderr, "condition %u failed\n", tests);
        std::abort();
    }
}

std::string sizes() {
    std::string cases;
    for (unsigned n : {64u, 65u}) {
        cases += "define i32 @blocks" + std::to_string(n) + "() {\n";
        for (unsigned i = 0; i < n; ++i) {
            cases += "b" + std::to_string(i) + ":\n";
            if (i + 1 < n)
                cases += "br label %b" + std::to_string(i + 1) + "\n";
            else
                cases += "ret i32 0\n";
        }
        cases += "}\n";
    }
    for (unsigned n : {32u, 255u, 256u}) {
        cases += "define i32 @operations" + std::to_string(n) + "(i32 %x) {\nstart:\n";
        for (unsigned i = 0; i < n; ++i) {
            std::string last = i ? "%v" + std::to_string(i - 1) : "%x";
            cases += "%v" + std::to_string(i) + " = add i32 " + last + ", 1\n";
        }
        if (n == 32)
            cases += "%cmp = icmp eq i32 %v31, 32\nbr i1 %cmp, label %a, label %b\na:\nret i32 1\nb:\n";
        cases += "ret i32 0\n}\n";
    }
    return cases;
}
} // namespace

int main() {
    llvm::LLVMContext context;
    llvm::SMDiagnostic error;
    const char *src = R"(
define i32 @branches(i32 %x, i32 %y) {
entry:
    %cmp = icmp eq i32 %x, 7
    br i1 %cmp, label %left, label %right
left:
    %tx = and i32 %y, 3
    %is = icmp ult i32 %tx, 2
    br i1 %is, label %small, label %big
right:
    %ty = sub i32 %x, 9
    %signed = icmp slt i32 %ty, 0
    br i1 %signed, label %small, label %big
small:
    %a = phi i32 [ %x, %left ], [ %y, %right ]
    ret i32 %a
big:
    ret i32 100
}
define i32 @loop(i32 %x) {
entry:
    %cmp = icmp eq i32 %x, 0
    br i1 %cmp, label %forever, label %done
forever:
    br label %forever
done:
    ret i32 10
}
define i32 @nowrap(i32 %x) {
    %n = add nsw i32 %x, 1
    %cmp = icmp eq i32 %n, 5
    br i1 %cmp, label %yes, label %no
yes:
    ret i32 1
no:
    ret i32 2
}
define i32 @unknown(i32 %x) {
    %n = udiv i32 %x, 2
    %cmp = icmp eq i32 %n, 5
    br i1 %cmp, label %yes, label %no
yes:
    ret i32 1
no:
    ret i32 2
}
define i32 @shift(i32 %x) {
    %n = lshr i32 4, %x
    %cmp = icmp eq i32 %n, 1
    br i1 %cmp, label %yes, label %no
yes:
    ret i32 1
no:
    ret i32 2
}
define i32 @badcondition() {
    br i1 poison, label %yes, label %no
yes:
    ret i32 1
no:
    ret i32 2
}
define i32 @badphi(i32 %x) {
    %c = icmp eq i32 %x, 0
    br i1 %c, label %l, label %r
l:
    br label %join
r:
    br label %join
join:
    %v = phi i32 [ poison, %l ], [ 1, %r ]
    ret i32 %v
}
define i32 @store(ptr %p) {
    store i32 1, ptr %p
    ret i32 2
}
define i32 @read(ptr %p) {
    %v = load i32, ptr %p
    ret i32 %v
}
define i32 @deadwrite(i32 %x, ptr %p) {
    %cmp = icmp eq i32 %x, 0
    br i1 %cmp, label %a, label %b
a:
    store i32 2, ptr %p
    ret i32 1
b:
    ret i32 0
}
define i32 @stack() {
    %p = alloca i32
    ret i32 1
}
define i32 @indirect(ptr %f) {
    %v = call i32 %f()
    ret i32 %v
}
define ptr @badret() { ret ptr null }
define i32 @undefret() { ret i32 undef }
define i32 @poisonret() { ret i32 poison }
define i32 @mixed(i32 %x) {
    %q = trunc i32 %x to i16
    %s = sext i16 %q to i64
    %cmp = icmp slt i64 %s, 0
    br i1 %cmp, label %yes, label %no
yes:
    ret i32 1
no:
    ret i32 2
}
define i32 @floating(float %x) {
    %cmp = fcmp olt float %x, 0.0
    br i1 %cmp, label %yes, label %no
yes:
    ret i32 1
no:
    ret i32 2
}
)";
    auto m = llvm::parseAssemblyString(src + sizes(), error, context);
    require(!!m && !llvm::verifyModule(*m, &llvm::errs()));
    auto select = [&](const char *name, uint32_t x, uint32_t y = 0, bool known = true, unsigned bits = 32,
                      unsigned components = 1) {
        auto &func = *m->getFunction(name);
        auto constant = [&](const llvm::Argument &arg) -> std::optional<uint64_t> {
            if (arg.getArgNo() == 0 &&
                (!known || bits != arg.getType()->getIntegerBitWidth() || components != 1))
                return {};
            return arg.getArgNo() ? y : x;
        };
        auto path = compiler::fixed_path::find(func, m->getDataLayout(), constant);
        if (!path)
            return std::string("-");
        return path->back()->getName().str();
    };
    for (unsigned x : {0u, 1u, 7u, 8u, 9u, 10u, 0x7fffffffu, 0x80000000u, 0x80000009u, 0xffffffffu})
        for (unsigned y = 0; y < 1024; y++) {
            const bool yes = x == 7 ? (y & 3) < 2 : static_cast<int32_t>(x - 9) < 0;
            require(select("branches", x, y) == (yes ? "small" : "big"));
            require(select("mixed", x) == ((x & 0x8000) ? "yes" : "no"));
        }
    require(select("branches", 1, 2, false) == "-");
    require(select("branches", 1, 2, true, 16) == "-");
    require(select("branches", 1, 2, true, 32, 2) == "-");
    require(select("loop", 0) == "-");
    require(select("loop", 1) == "done");
    require(select("nowrap", 4) == "-");
    require(select("unknown", 10) == "-");
    require(select("shift", 2) == "yes");
    require(select("shift", 35) == "-");
    for (const auto *f :
         {"badret", "undefret", "poisonret", "floating", "store", "read", "stack", "indirect", "deadwrite"})
        require(select(f, 0) == "-");
    require(select("deadwrite", 1) == "-");
    require(select("badcondition", 0) == "-");
    require(select("badphi", 0) == "-");
    require(select("badphi", 1) == "join");
    require(select("blocks64", 0) == "b63");
    require(select("blocks65", 0) == "-");
    require(select("operations32", 0) == "-");
    require(select("operations255", 0) == "start");
    require(select("operations256", 0) == "-");
    std::printf("static helper paths, %u checks\n", tests);
}
