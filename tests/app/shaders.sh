#!/bin/bash
# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
# shaders.sh OUT iphoneos|macosx: one metallib of each file (a library that cannot be loaded takes only its own tests with it)
set -e
cd "$(dirname "$0")/shaders"; mkdir -p "$1"
for f in *.metal; do n=${f%.metal}; v=3.1; t=air64-apple-ios17.0; [ "$2" = macosx ] && t=air64-apple-macos14.0
  xcrun --sdk "$2" metal -std=metal$v -target $t -Wall -Wno-unused-variable -Wno-missing-braces -o "$1/$n.metallib" "$f"; done
