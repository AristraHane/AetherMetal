#!/bin/bash
# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
# build.sh OUT [turnip] -> OUT/tests.ipa, the tests as an application (arm64, signed ad hoc). turnip: the application brings
# build/TurnipMetal.bundle and draws with it, whatever driver the system has.
set -e
[ -d "$1" ] || { echo "build.sh OUT (an existing directory) [turnip]"; exit 1; }
O=$(cd "$1" && pwd)
cd "$(dirname "$0")"
B=$O/Payload/Tests.app
rm -rf "${O:?}/Payload" "${O:?}/tests.ipa"
mkdir -p "$B/res"
./shaders.sh "$B/res" iphoneos
cp formats.bin "$B/res"
xcrun --sdk iphoneos clang -target arm64-apple-ios17.0 -Os -fobjc-arc -fmodules -fmodules-cache-path="$O/modules" -Wall -Wno-nullability \
  -Wno-missing-braces -Wno-unguarded-availability-new -o "$B/AetherMetalTests" main_ios.m gt.m core.m render.m new.m formats.m bench.m \
  -framework UIKit -framework QuartzCore -framework Foundation -framework Metal -weak_framework MetalFX -weak_framework MetalPerformanceShaders \
  -weak_framework CoreImage -framework CoreGraphics -framework CoreMedia -framework CoreVideo -framework IOKit -framework IOSurface
plutil -convert binary1 -o "$B/Info.plist" Info.plist
plutil -remove CFBundleIcons "$B/Info.plist"
if [ "$2" = turnip ]; then
  plutil -replace CFBundleIdentifier -string org.turnipmetal.tests2 "$B/Info.plist"
  plutil -replace CFBundleDisplayName -string "AetherMetal Tests" "$B/Info.plist"
  cp -R ../../build/TurnipMetal.bundle "$B/"
fi
printf 'APPL????' > "$B/PkgInfo"
codesign -s - -f --timestamp=none "$B"
(cd "$O" && zip -qryX tests.ipa Payload)
ls -l "$O/tests.ipa"
