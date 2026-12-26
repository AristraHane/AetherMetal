// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "FunctionTables.h"

#include <algorithm>

uint32_t handleOfName(NSString *name) {
    const char *text = name.UTF8String;
    return text ? shader::functionHandle(text, strlen(text)) : 0;
}

id<MTLFunctionHandle> handleOf(id<MTLFunction> function, MTLLinkedFunctions *linked, AdrenoDevice *device) {
    if (!function) return nil;
    for (id<MTLFunction> one in linked.functions)
        if (one == function || [one.name isEqualToString:function.name]) return [[AdrenoFunctionHandle alloc] initWithFunction:one device:device];
    logRefusal([NSString stringWithFormat:@"a handle of %@, which the pipeline has not linked", function.name]);
    return nil;
}
id<MTLFunctionHandle> handleNamed(NSString *name, MTLLinkedFunctions *linked, AdrenoDevice *device) {
    for (id<MTLFunction> one in linked.functions)
        if ([one.name isEqualToString:name]) return [[AdrenoFunctionHandle alloc] initWithFunction:one device:device];
    return nil;
}

@implementation AdrenoFunctionHandle

- (instancetype)initWithFunction:(id<MTLFunction>)function device:(AdrenoDevice *)device {
    if ((self = [super initWithFunctionType:function.functionType name:function.name device:device])) _handle = handleOfName(function.name);
    return self;
}
- (MTLResourceID)gpuResourceID { return {_handle}; }
- (NSUInteger)resourceIndex { return _handle; }

@end

@interface AdrenoFunctionTable () {
@package
    uint32_t _count;
}
- (instancetype)initWithDevice:(AdrenoDevice *)device bytes:(NSUInteger)bytes count:(NSUInteger)count;
- (bool)has:(NSUInteger)index __attribute__((objc_direct));
@end

@implementation AdrenoFunctionTable

- (instancetype)initWithDevice:(AdrenoDevice *)device bytes:(NSUInteger)bytes count:(NSUInteger)count {
    constexpr MTLResourceOptions options = MTLResourceStorageModeShared;
    if (count > UINT16_MAX) {
        logRefusal([NSString stringWithFormat:@"a table of %lu functions", count]);
        return nil;
    }
    AdrenoMemory *memory = [AdrenoMemory allocate:bytes alignment:bufferAlignment options:options tracked:true device:device];
    if (!memory || !(self = [super initWithDevice:device memory:memory options:options])) return nil;
    _count = uint32_t(count);
    _address = memory->_allocation.address;
    return self;
}

- (void)refuse:(SEL)method { logRefusal([@"function table: " stringByAppendingString:NSStringFromSelector(method)]); }

- (MTLResourceID)gpuResourceID { return {_address}; }
- (uint64_t)gpuHandle { return _address; }
- (uint64_t)gpuAddress { return _address; }
- (uint64_t)uniqueIdentifier { return _address; }

// Whether the table has an entry INDEX.
- (bool)has:(NSUInteger)index {
    if (index >= _count) logRefusal([NSString stringWithFormat:@"entry %lu of a table of %u functions", index, _count]);
    return index < _count;
}

@end

@implementation AdrenoIntersectionFunctionTable

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLIntersectionFunctionTableDescriptor *)descriptor {
    const NSUInteger count = descriptor.functionCount;
    if ((self = [super initWithDevice:device bytes:sizeof(shader::IntersectionTable) + count * sizeof(uint32_t) count:count]))
        self.table->count = _count;
    return self;
}
- (shader::IntersectionTable *)table __attribute__((objc_direct)) {
    return static_cast<shader::IntersectionTable *>(_memory->_allocation.contents);
}

- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if ([self has:index]) self.table->handles[index] = function ? ((AdrenoFunctionHandle *)function)->_handle : 0;
}
- (void)setFunctions:(const id<MTLFunctionHandle> __unsafe_unretained [])functions withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setFunction:functions[i] atIndex:range.location + i];
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index {
    if ([self has:index]) self.table->handles[index] = shader::opaqueTriangle;
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setOpaqueTriangleIntersectionFunctionWithSignature:signature atIndex:range.location + i];
}

- (void)reach:(AdrenoResource *)resource address:(uint64_t)address atIndex:(NSUInteger)index __attribute__((objc_direct)) {
    if (index >= std::size(_reached)) return logRefusal([NSString stringWithFormat:@"buffer %lu of an intersection function table", index]);
    _reached[index] = resource;
    self.table->buffers[index] = address;
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    AdrenoBuffer *reached = (AdrenoBuffer *)buffer;
    [self reach:reached address:reached ? reached->_address + offset : 0 atIndex:index];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger[])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)table atBufferIndex:(NSUInteger)index {
    AdrenoVisibleFunctionTable *reached = (AdrenoVisibleFunctionTable *)table;
    [self reach:reached address:reached ? reached->_address : 0 atIndex:index];
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])tables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setVisibleFunctionTable:tables[i] atBufferIndex:range.location + i];
}
- (uint64_t)bufferAddressAtIndex:(NSUInteger)index { return index < std::size(_reached) ? self.table->buffers[index] : 0; }

// There are no curves for one to accept.
REFUSED(setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index)
REFUSED(setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range)

@end

@implementation AdrenoVisibleFunctionTable

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    const NSUInteger count = descriptor.functionCount;
    return [super initWithDevice:device bytes:std::max<NSUInteger>(count, 1) * sizeof(uint64_t) count:count];
}

- (void)setValue:(uint64_t)value atIndex:(NSUInteger)index {
    if ([self has:index]) static_cast<uint64_t *>(_memory->_allocation.contents)[index] = value;
}
- (void)setValue:(uint64_t)value withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setValue:value atIndex:range.location + i];
}
- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    [self setValue:function ? ((AdrenoFunctionHandle *)function)->_handle : 0 atIndex:index];
}
- (void)setFunctions:(const id<MTLFunctionHandle> __unsafe_unretained [])functions withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) [self setFunction:functions[i] atIndex:range.location + i];
}

// Arguments that come with the table instead of the call.
- (uint64_t)bufferAddressAtIndex:(NSUInteger)index { return 0; }
REFUSED(setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index)
REFUSED(setBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger[])offsets withRange:(NSRange)range)
REFUSED(setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)table atBufferIndex:(NSUInteger)index)
REFUSED(setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])tables withBufferRange:(NSRange)range)

@end
