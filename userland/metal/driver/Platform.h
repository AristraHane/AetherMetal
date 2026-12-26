// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// What this driver uses of macOS and iOS's headers hide. The values are the same on both: the framework is built from one source.
#pragma once
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include <stdlib.h>
#include <string.h>

#if TARGET_OS_IPHONE
constexpr MTLStorageMode storageModeManaged = MTLStorageMode(1);
constexpr MTLBarrierScope barrierScopeRenderTargets = MTLBarrierScope(1 << 2);
constexpr MTLCommandBufferError errorDeviceRemoved = MTLCommandBufferError(11);
typedef NS_ENUM(NSUInteger, MTLDeviceLocation) { MTLDeviceLocationBuiltIn = 0 };
constexpr const char *compositor = "backboardd";
#else
constexpr MTLStorageMode storageModeManaged = MTLStorageModeManaged;
constexpr MTLBarrierScope barrierScopeRenderTargets = MTLBarrierScopeRenderTargets;
constexpr MTLCommandBufferError errorDeviceRemoved = MTLCommandBufferErrorDeviceRemoved;
constexpr const char *compositor = "WindowServer";
#endif

inline bool isCompositor() { return !strcmp(getprogname(), compositor); }
