// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent

#import "Texture.h"
#import "Buffer.h"

// Each slot holds the range, since a table or an encoded command can outlive the pool.
@interface AdrenoTextureViewRange : NSObject {
@public
    AdrenoDevice *_device;
    uint32_t _base, _count;
}
- (instancetype)initWithDevice:(AdrenoDevice *)device count:(uint32_t)count;
@end

@implementation AdrenoTextureViewRange
- (instancetype)initWithDevice:(AdrenoDevice *)device count:(uint32_t)count {
    if (!(self = [super init])) return nil;
    _device = device;
    _count = count;
    _base = adreno::reserveTexturePool(device->_gpu, count);
    if (!_base) return nil;
    return self;
}
- (void)dealloc {
    if (_base) adreno::releaseTexturePool(_device->_gpu, _base, _count);
}
@end

@interface AdrenoTextureViewSlot ()
@property (atomic, readwrite, nullable) AdrenoTexture *texture;
- (instancetype)initWithRange:(AdrenoTextureViewRange *)range index:(uint32_t)index;
@end

@implementation AdrenoTextureViewSlot {
    AdrenoTextureViewRange *_range;
}
- (instancetype)initWithRange:(AdrenoTextureViewRange *)range index:(uint32_t)index {
    if (!(self = [super init])) return nil;
    _range = range;
    _slot = range->_base + index * shader::poolTextureStride;
    [range->_device->_textureIDs setObject:self forKey:@(shader::poolTextureID(_slot))];
    return self;
}
- (void)dealloc {
    if (!_slot) return;
    auto *ids = _range->_device->_textureIDs;
    @synchronized(ids) { [ids removeObjectForKey:@(shader::poolTextureID(_slot))]; }
}
@end

@interface AdrenoTextureViewPool : NSObject <MTLTextureViewPool>
- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLResourceViewPoolDescriptor *)descriptor;
- (AdrenoTextureViewSlot *)entryAtIndex:(NSUInteger)index;
@end

AdrenoTextureViewSlot *textureViewSlot(AdrenoDevice *device, uint32_t identifier) {
    @synchronized(device->_textureIDs) {
        AdrenoTextureViewSlot *slot = [device->_textureIDs objectForKey:@(identifier)];
        if (slot) return slot;
        // A table may name baseResourceID + index even before the first setTextureView.
        for (AdrenoTextureViewPool *pool in device->_texturePools) {
            const NSUInteger index = identifier - pool.baseResourceID._impl;
            if (index < pool.resourceViewCount) return [pool entryAtIndex:index];
        }
        return nil;
    }
}

@implementation AdrenoTextureViewPool {
    AdrenoDevice *_device;
    NSString *_label;
    NSUInteger _count;
    AdrenoTextureViewRange *_range;
    // All slot lookup and changes, including copies between pools, synchronize on the device's ID map.
    NSMutableDictionary<NSNumber *, AdrenoTextureViewSlot *> *_entries;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLResourceViewPoolDescriptor *)descriptor {
    if (!(self = [super init])) return nil;
    _device = device;
    _label = [descriptor.label copy];
    _count = descriptor.resourceViewCount;
    _range = [[AdrenoTextureViewRange alloc] initWithDevice:device count:uint32_t(_count)];
    if (!_range) return nil;
    _entries = [NSMutableDictionary new];
    @synchronized(device->_textureIDs) {
        if (!device->_texturePools) device->_texturePools = [NSHashTable weakObjectsHashTable];
        [device->_texturePools addObject:self];
    }
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (NSUInteger)resourceViewCount { return _count; }
- (MTLResourceID)baseResourceID { return {shader::poolTextureID(_range->_base)}; }

- (AdrenoTextureViewSlot *)entryAtIndex:(NSUInteger)index {
    AdrenoTextureViewSlot *entry = _entries[@(index)];
    if (!entry) {
        entry = [[AdrenoTextureViewSlot alloc] initWithRange:_range index:uint32_t(index)];
        if (entry) _entries[@(index)] = entry;
    }
    return entry;
}

// A nil view clears a previously populated entry when copying an empty one.
- (MTLResourceID)store:(AdrenoTexture *)view at:(NSUInteger)index {
    if (index >= _count || (view && (view.device != _device || !view->_slot))) {
        logRefusal(@"invalid texture view or pool index");
        return {};
    }
    @synchronized(_device->_textureIDs) {
        AdrenoTextureViewSlot *entry = [self entryAtIndex:index];
        if (!entry) return {};
        adreno::copyTextureSlot(_device->_gpu, entry.slot, view ? view->_slot : 0);
        entry.texture = view;
        return {shader::poolTextureID(entry.slot)};
    }
}

- (MTLResourceID)setTextureView:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (![texture isKindOfClass:AdrenoTexture.class]) return {};
    return [self store:(AdrenoTexture *)texture at:index];
}

- (MTLResourceID)setTextureView:(id<MTLTexture>)texture descriptor:(MTLTextureViewDescriptor *)descriptor atIndex:(NSUInteger)index {
    if (index >= _count || texture.device != _device || !descriptor) return {};
    return [self setTextureView:[texture newTextureViewWithDescriptor:descriptor] atIndex:index];
}

- (MTLResourceID)setTextureViewFromBuffer:(id<MTLBuffer>)buffer
                               descriptor:(MTLTextureDescriptor *)descriptor
                                   offset:(NSUInteger)offset
                              bytesPerRow:(NSUInteger)bytesPerRow
                                  atIndex:(NSUInteger)index {
    if (index >= _count || buffer.device != _device || !descriptor || offset > buffer.length) return {};
    return [self setTextureView:[buffer newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow] atIndex:index];
}

- (MTLResourceID)copyResourceViewsFromPool:(id<MTLResourceViewPool>)sourcePool
                               sourceRange:(NSRange)range
                          destinationIndex:(NSUInteger)start {
    if (![sourcePool isKindOfClass:AdrenoTextureViewPool.class] || sourcePool.device != _device) return {};
    auto *source = (AdrenoTextureViewPool *)sourcePool;
    if (!range.length || start >= _count || range.length > _count - start ||
        range.location >= source->_count || range.length > source->_count - range.location) return {};
    @synchronized(_device->_textureIDs) {
        // Walk backwards if the destination overlaps the unread part of the source.
        const bool backwards = source == self && start > range.location && start < NSMaxRange(range);
        for (NSUInteger i = 0; i < range.length; i++) {
            const NSUInteger j = backwards ? range.length - i - 1 : i;
            AdrenoTexture *view = source->_entries[@(range.location + j)].texture;
            if (!view && j && !_entries[@(start + j)]) continue;
            if (![self store:view at:start + j]._impl) return {};
        }
        return {self.baseResourceID._impl + start};
    }
}
@end

@implementation AdrenoDevice (TextureViewPool)
- (BOOL)supportsMTLTextureViewPools { return YES; }
- (BOOL)supportsTextureViewMinLOD { return _gpu && _gpu->textureViewMinLOD; }
- (id<MTLTextureViewPool>)newTextureViewPoolWithDescriptor:(MTLResourceViewPoolDescriptor *)descriptor error:(NSError **)error {
    if (!descriptor.resourceViewCount || descriptor.resourceViewCount > (1u << 27)) {
        if (error) *error = driverError(@"invalid texture view count");
        return nil;
    }
    AdrenoTextureViewPool *pool = [[AdrenoTextureViewPool alloc] initWithDevice:self descriptor:descriptor];
    if (!pool && error) *error = driverError(@"no memory for a texture view pool");
    return pool;
}
@end
