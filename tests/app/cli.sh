#!/bin/bash
# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
# cli.sh OUT -> OUT/metaltests and OUT/res: the same tests on this Mac, by Apple's own driver. Then: OUT/metaltests OUT/res [-f] [NAME...]
set -e
[ -d "$1" ] || { echo "cli.sh OUT (an existing directory)"; exit 1; }
O=$(cd "$1" && pwd)
cd "$(dirname "$0")"
mkdir -p "$O/res"
./shaders.sh "$O/res" macosx
cp formats.bin "$O/res"
xcrun clang -target arm64-apple-macos14.0 -O1 -g -fobjc-arc -fmodules -fmodules-cache-path="$O/modules" -Wall -Wno-nullability \
  -Wno-missing-braces -Wno-unguarded-availability-new -o "$O/metaltests" main_mac.m gt.m core.m render.m new.m formats.m bench.m \
  -framework Foundation -framework Metal -weak_framework MetalFX -weak_framework MetalPerformanceShaders -weak_framework CoreImage \
  -framework CoreMedia -framework CoreVideo -framework CoreGraphics
