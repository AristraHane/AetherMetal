#!/bin/bash
# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
# host.sh: the tests of the driver's bookkeeping that need no GPU: hazards, the return of memory, notifications, pipeline variants, and
# the checks of the conformance runner itself.
set -e
cd "$(dirname "$0")/.."
O=$(mktemp -d)
trap 'rm -rf "$O"' EXIT
FLAGS="-std=c++20 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all"
for t in hazards retirement notifications pipeline_variants purge_delay; do
  c++ $FLAGS tests/metal/$t.cpp -o "$O/$t"
  "$O/$t"
  echo "ok $t"
done
c++ $FLAGS tests/metal/conformance/host/test_expect.cpp -o "$O/expect"
"$O/expect"
c++ $FLAGS tests/metal/conformance/host/test_runner.cpp tests/metal/conformance/Runner.cpp -o "$O/runner"
"$O/runner"
echo "ok conformance runner"
