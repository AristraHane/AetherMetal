// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "RateMap.h"
#import "Buffer.h"

@implementation AdrenoRateMap {
    AdrenoDevice *_device;
    NSString *_label;
    MTLSize _size;
    NSUInteger _layers;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLRasterizationRateMapDescriptor *)descriptor {
    if (!(self = [super init])) return nil;
    _device = device;
    _label = [descriptor.label copy];
    _size = descriptor.screenSize;
    _layers = descriptor.layerCount;
    if (!_size.width || !_size.height || !_layers) return nil;
    _size.depth = 0;
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (MTLSize)screenSize { return _size; }
- (MTLSize)physicalGranularity { return MTLSizeMake(32, 32, 0); }
- (NSUInteger)layerCount { return _layers; }

// What a shader gets to convert with. It does so without, but an application's buffer has room for it.
- (MTLSizeAndAlign)parameterBufferSizeAndAlign { return {16, 16}; }
- (void)copyParameterDataToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    const uint32_t data[] = {uint32_t(_size.width), uint32_t(_size.height), uint32_t(_layers), 0};
    if (buffer.contents && offset <= buffer.length && buffer.length - offset >= sizeof data)
        memcpy(static_cast<uint8_t *>(buffer.contents) + offset, data, sizeof data);
}

- (MTLSize)physicalSizeForLayer:(NSUInteger)layer { return layer < _layers ? _size : MTLSizeMake(0, 0, 0); }
- (MTLCoordinate2D)mapScreenToPhysicalCoordinates:(MTLCoordinate2D)coordinates forLayer:(NSUInteger)layer { return coordinates; }
- (MTLCoordinate2D)mapPhysicalToScreenCoordinates:(MTLCoordinate2D)coordinates forLayer:(NSUInteger)layer { return coordinates; }

@end
