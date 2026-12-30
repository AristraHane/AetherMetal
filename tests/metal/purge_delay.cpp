// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// clang++ -std=c++20 -fsanitize=address,undefined tests/metal/purge_delay.cpp -o /tmp/purge_delay && /tmp/purge_delay
#include "../../userland/metal/driver/PurgeDelay.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { printf("line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

int main() {
    int memory[3];
    std::vector<const void *> told;
    PurgeDelay delay;
    auto flush = [&] { return delay.flush([&](const void *one) { told.push_back(one); }); };

    CHECK(delay.add(&memory[0]) && !delay.add(&memory[1]));        // one flush is asked for, not two
    CHECK(delay.has(&memory[0]) && delay.remove(&memory[0]) && !delay.has(&memory[0]) && !delay.remove(&memory[0]));
    CHECK(flush() && told.empty());                                // not a whole period yet
    CHECK(!delay.add(&memory[2]));
    CHECK(flush() && told.size() == 1 && told[0] == &memory[1] && !delay.remove(&memory[1]));
    CHECK(!flush() && told.size() == 2 && told[1] == &memory[2]);
    CHECK(delay.add(&memory[0]) && delay.remove(&memory[0]) && !delay.add(&memory[0]));     // the flush asked for is still to come
    CHECK(flush() && !flush() && told.size() == 3);

    for (int i = 0; i < 1000; i++) {                               // taken back in time every time: never told
        delay.add(&memory[1]);
        flush();
        CHECK(delay.remove(&memory[1]));
    }
    CHECK(told.size() == 3);
    puts("purge delay: passed");
}
