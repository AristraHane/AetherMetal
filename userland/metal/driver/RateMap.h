// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Device.h"

NS_ASSUME_NONNULL_BEGIN

// The rates of a map are the least that an application takes; a GPU may shade more finely. This one shades everything at the full rate, so
// physical coordinates are screen coordinates: here, in the shaders' own conversions, and in the size of the attachments.
@interface AdrenoRateMap : NSObject <MTLRasterizationRateMap>
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLRasterizationRateMapDescriptor *)descriptor;
- (instancetype)init NS_UNAVAILABLE;
@end

NS_ASSUME_NONNULL_END
