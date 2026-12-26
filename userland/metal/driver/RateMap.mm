// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "RateMap.h"
#import "Buffer.h"

#include <algorithm>
#include <cmath>

namespace {

// Bound the piecewise linear input from above. Each interval's maximum is at
// an end or a sample. Layers share the finer rate so one draw can target both.
bool compileAxis(MTLRasterizationRateMapDescriptor *descriptor, unsigned axis, uint32_t size, RatePoint *points) {
    if (!size) return false;
    if (size < 3) {
        for (unsigned i = 0; i < 3; i++) points[i].screen[axis] = points[i].physical[axis] = float(size) * (i + 1) / 3;
        return true;
    }
    uint32_t edge = std::max(1u, size / 4);
    uint32_t cuts[] = {0, edge, size - edge, size};
    double peak[3] = {};
    for (NSUInteger layer = 0; layer < descriptor.layerCount; layer++) {
        MTLRasterizationRateLayerDescriptor *l = [descriptor layerAtIndex:layer];
        NSUInteger n = axis ? l.sampleCount.height : l.sampleCount.width;
        const float *rates = axis ? l.verticalSampleStorage : l.horizontalSampleStorage;
        if (!n || !rates) return false;
        for (NSUInteger i = 0; i < n; i++)
            if (!(rates[i] >= 0 && rates[i] <= 1)) return false;
        auto sample = [&](double x) {
            NSUInteger i = NSUInteger(x);
            double a = rates[i], b = rates[std::min(i + 1, n - 1)];
            return a + (b - a) * (x - i);
        };
        for (unsigned i = 0; i < 3; i++) {
            double a = double(cuts[i]) * (n - 1) / size, b = double(cuts[i + 1]) * (n - 1) / size;
            peak[i] = std::max({peak[i], sample(a), sample(b)});
            for (NSUInteger j = NSUInteger(ceil(a)); j < b; j++) peak[i] = std::max(peak[i], double(rates[j]));
        }
    }
    uint32_t pixels = 0;
    for (unsigned i = 0; i < 3; i++) {
        pixels += std::max(1u, uint32_t(ceil(peak[i] * (cuts[i + 1] - cuts[i]))));
        points[i].screen[axis] = cuts[i + 1];
        points[i].physical[axis] = pixels;
    }
    return true;
}

float convert(const RatePoint *points, unsigned axis, float coordinate, bool inverse) {
    float x = 0, y = 0;
    for (unsigned i = 0; ; i++) {
        float a = points[i].screen[axis], b = points[i].physical[axis];
        if (inverse) std::swap(a, b);
        if (coordinate <= a || i == 2) return y + (coordinate - x) * ((b - y) / (a - x));
        x = a;
        y = b;
    }
}

} // namespace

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
    if (![_device supportsRasterizationRateMapWithLayerCount:_layers] || _size.width > 16384 || _size.height > 16384 ||
        !compileAxis(descriptor, 0, uint32_t(_size.width), _points) || !compileAxis(descriptor, 1, uint32_t(_size.height), _points)) return nil;
    _size.depth = 0;
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (MTLSize)screenSize { return _size; }
- (MTLSize)physicalGranularity { return MTLSizeMake(1, 1, 0); }
- (NSUInteger)layerCount { return _layers; }

- (MTLSizeAndAlign)parameterBufferSizeAndAlign { return {sizeof _points, 16}; }
- (void)copyParameterDataToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    if (buffer.contents && offset <= buffer.length && buffer.length - offset >= sizeof _points)
        memcpy(static_cast<uint8_t *>(buffer.contents) + offset, _points, sizeof _points);
}
- (MTLSize)physicalSizeForLayer:(NSUInteger)layer {
    if (layer >= _layers) return {};
    return MTLSizeMake(NSUInteger(_points[2].physical[0]), NSUInteger(_points[2].physical[1]), 0);
}
- (MTLCoordinate2D)mapScreenToPhysicalCoordinates:(MTLCoordinate2D)p forLayer:(NSUInteger)layer {
    return {convert(_points, 0, p.x, false), convert(_points, 1, p.y, false)};
}
- (MTLCoordinate2D)mapPhysicalToScreenCoordinates:(MTLCoordinate2D)p forLayer:(NSUInteger)layer {
    return {convert(_points, 0, p.x, true), convert(_points, 1, p.y, true)};
}

@end
