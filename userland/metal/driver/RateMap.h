// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Device.h"

NS_ASSUME_NONNULL_BEGIN

// Three linear pieces per axis. The last point gives both full extents.
// This is also the shader parameter buffer, read by mapCoordinates in builtins.cpp.
struct RatePoint {
    float screen[2], physical[2];
};

@interface AdrenoRateMap : NSObject <MTLRasterizationRateMap> {
@public
    RatePoint _points[3];
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLRasterizationRateMapDescriptor *)descriptor;
- (instancetype)init NS_UNAVAILABLE;
@end

NS_ASSUME_NONNULL_END
