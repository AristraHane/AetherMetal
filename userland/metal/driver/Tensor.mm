// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Tensor.h"
#import "BlitEncoder.h"

#include <algorithm>
#include <bit>

namespace {

// The system's ML encoder resolves resource IDs when it records a network. A tensor view needs
// its own ID even if a second view starts at the same byte and has different dimensions.
NSMapTable<NSNumber *, AdrenoTensor *> *tensorIDs() {
    static auto *table = [NSMapTable<NSNumber *, AdrenoTensor *> strongToWeakObjectsMapTable];
    return table;
}

// Express a slice as byte runs. Adjacent dimensions with no padding form a single run,
// even when the destination uses a different shape. Dimension zero varies fastest.
struct Runs {
    NSUInteger rank = 0, count[MTL_TENSOR_MAX_RANK], step[MTL_TENSOR_MAX_RANK];
    NSUInteger base = 0, bytes = 0, run = 0, span = 0;
    // Only packed host arrays can have a row pitch that is a fraction of a byte.
    // Keep their step and span in elements until all dimension offsets are summed.
    unsigned unitShift = 0;

    bool start(NSUInteger bits, NSUInteger width) {
        if (!bits || !width || width > NSUIntegerMax / bits || width * bits % 8) return false;
        bytes = run = span = width * bits / 8;
        return true;
    }
    bool append(NSUInteger n, NSUInteger stride) {
        if (!n || stride < span || n - 1 > (NSUIntegerMax - span) / stride) return false;
        if (n == 1) return true;
        if (!rank && stride == span) run *= n;
        else {
            count[rank] = n;
            step[rank++] = stride;
        }
        span += (n - 1) * stride;
        bytes *= n;
        return true;
    }
    NSUInteger at(NSUInteger pos) const {
        const NSUInteger first = base + pos % run;
        NSUInteger offset = 0;
        pos /= run;
        for (NSUInteger i = 0; i < rank; i++) {
            offset += pos % count[i] * step[i];
            pos /= count[i];
        }
        return first + (offset >> unitShift);
    }
};

template<class F>
void transfer(const Runs &from, const Runs &to, F copy) {
    for (NSUInteger pos = 0; pos < from.bytes;) {
        const NSUInteger n = std::min(from.run - pos % from.run, to.run - pos % to.run);
        copy(from.at(pos), to.at(pos), n);
        pos += n;
    }
}

struct Plane {
    AdrenoBuffer *buffer = nil;
    NSUInteger offset = 0, rank = 0, bits = 0, alignment = 0, bytes = 0;
    NSInteger dims[MTL_TENSOR_MAX_RANK], strides[MTL_TENSOR_MAX_RANK];
    MTLTensorDataType type = MTLTensorDataTypeNone;

    bool layout(MTLTensorDescriptor *descriptor, bool scales) {
        MTLTensorExtents *dimensions = descriptor.dimensions, *steps = scales ? nil : descriptor.strides;
        type = scales ? MTLTensorDataTypeMetalFloat8UE8M0 : descriptor.dataType;
        switch (type) {
        case MTLTensorDataTypeInt32: case MTLTensorDataTypeUInt32: case MTLTensorDataTypeFloat32: bits = 32; break;
        case MTLTensorDataTypeInt16: case MTLTensorDataTypeUInt16:
        case MTLTensorDataTypeFloat16: case MTLTensorDataTypeBFloat16: bits = 16; break;
        case MTLTensorDataTypeInt8: case MTLTensorDataTypeUInt8: bits = 8; break;
        case MTLTensorDataTypeMetalFloat8UE8M0:
            if (!scales) return false;
            [[fallthrough]];
        case MTLTensorDataTypeMetalFloat8E5M2: case MTLTensorDataTypeMetalFloat8E4M3: bits = 8; break;
        case MTLTensorDataTypeInt4: case MTLTensorDataTypeUInt4: case MTLTensorDataTypeMetalFloat4E2M1: bits = 4; break;
        case MTLTensorDataTypeInt2: case MTLTensorDataTypeUInt2: bits = 2; break;
        default: return false;
        }
        const bool packed = bits < 8 || (bits == 8 && type != MTLTensorDataTypeInt8 && type != MTLTensorDataTypeUInt8);
        alignment = packed ? 128 : bits / 8;
        const bool ml = descriptor.usage & MTLTensorUsageMachineLearning;
        rank = dimensions.rank;
        if (!dimensions || rank > MTL_TENSOR_MAX_RANK || (steps && steps.rank != rank) || (!rank && packed)) return false;
        NSUInteger minimum = 1, last = 0;
        for (NSUInteger i = 0; i < rank; i++) {
            NSInteger dim = [dimensions extentAtDimensionIndex:i];
            if (dim <= 0 || (!i && packed && dim % 32)) return false;
            dims[i] = !i && scales ? dim / 32 : dim;
            const NSUInteger multiple = !i ? 1 : packed ? 1024 / bits : ml && i == 1 ? 512 / bits : 1;
            if (minimum > NSIntegerMax - multiple + 1) return false;
            NSInteger stride = steps ? [steps extentAtDimensionIndex:i] : NSInteger((minimum + multiple - 1) / multiple * multiple);
            if (stride <= 0 || NSUInteger(stride) < minimum || stride % multiple || (!i && stride != 1) ||
                (ml && i > 1 && NSUInteger(stride) != minimum) || NSUInteger(stride) > NSIntegerMax / dims[i]) return false;
            strides[i] = stride;
            minimum = NSUInteger(stride) * dims[i];
            last += NSUInteger(stride) * (dims[i] - 1);
        }
        if (last + 1 > NSUIntegerMax / bits) return false;
        bytes = (last + 1) * bits / 8;
        return bytes != 0;
    }

    bool slice(MTLTensorExtents *origin, MTLTensorExtents *size, Runs &runs) const {
        if (!origin || !size || origin.rank != rank || size.rank != rank) return false;
        runs.base = offset;
        if (!rank) return runs.start(bits, 1);
        for (NSUInteger i = 0; i < rank; i++) {
            const NSInteger first = [origin extentAtDimensionIndex:i], n = [size extentAtDimensionIndex:i];
            if (first < 0 || n <= 0 || first > dims[i] - n) return false;
            const NSUInteger shift = NSUInteger(first) * strides[i] * bits;
            if (shift % 8 || (!i ? !runs.start(bits, n) : !runs.append(n, strides[i] * bits / 8))) return false;
            runs.base += shift / 8;
        }
        return true;
    }

    bool host(MTLTensorExtents *size, MTLTensorExtents *steps, Runs &runs) const {
        if (!steps || steps.rank != rank) return false;
        const NSUInteger group = bits < 8 ? 8 / bits : 1;
        if (!runs.start(bits, group)) return false;
        if (group > 1) {
            runs.unitShift = std::countr_zero(group);
            runs.span = group;
        }
        NSUInteger minimum = 1;
        for (NSUInteger i = 0; i < rank; i++) {
            NSInteger stride = [steps extentAtDimensionIndex:i], n = [size extentAtDimensionIndex:i];
            // The innermost host stride separates complete packs. Outer strides
            // count individual elements, even for formats with several in a byte.
            const NSUInteger scale = group == 1 ? bits / 8 : i ? 1 : group;
            if (stride <= 0 || NSUInteger(stride) < minimum || NSUInteger(stride) > NSUIntegerMax / n ||
                NSUInteger(stride) > NSUIntegerMax / scale) return false;
            minimum = NSUInteger(stride) * n;
            if (!runs.append(i ? n : n / group, NSUInteger(stride) * scale)) return false;
        }
        return true;
    }
};

MTLTensorAuxiliaryPlaneDescriptor *scalesOf(MTLTensorDescriptor *descriptor) {
    if (![descriptor respondsToSelector:@selector(auxiliaryPlanes)]) return nil;
    return [descriptor.auxiliaryPlanes descriptorForPlane:MTLTensorPlaneTypeScales];
}

id invalidTensor(NSError **error, NSString *reason, MTLTensorError code = MTLTensorErrorInvalidDescriptor) {
    if (error) *error = [NSError errorWithDomain:MTLTensorDomain code:code userInfo:@{NSLocalizedDescriptionKey: reason}];
    return nil;
}

}  // namespace

@interface AdrenoTensorScales : NSObject <MTLTensorAuxiliaryPlane>
@property (nonatomic, strong) MTLTensorExtents *blockFactors;
@property (nonatomic, strong) id<MTLBuffer> buffer;
@property (nonatomic) NSUInteger bufferOffset;
@end
@implementation AdrenoTensorScales
- (MTLTensorDataType)dataType { return MTLTensorDataTypeMetalFloat8UE8M0; }
- (MTLTensorPlaneType)planeType { return MTLTensorPlaneTypeScales; }
@end

@implementation AdrenoTensor {
@public
    Plane _planes[2];
    AdrenoBuffer *_handle;
    NSArray<id<MTLTensorAuxiliaryPlane>> *_auxiliaryPlanes;
    MTLTensorExtents *_dimensions, *_strides;
    MTLTensorUsage _usage;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLTensorDescriptor *)descriptor
                        buffer:(AdrenoBuffer *)buffer offset:(NSUInteger)offset
                   attachments:(MTLTensorBufferAttachments *)attachments error:(NSError **)error {
    const bool wrapped = buffer || attachments;
    MTLTensorAuxiliaryPlaneDescriptor *scales = scalesOf(descriptor);
    if (!descriptor || (!wrapped && descriptor.strides) || (buffer && scales) ||
        (descriptor.storageMode != MTLStorageModeShared && descriptor.storageMode != MTLStorageModePrivate))
        return invalidTensor(error, @"invalid storage or strides for a tensor");
    if (!(self = [super initWithDevice:device memory:nil options:descriptor.resourceOptions])) return nil;
    _dimensions = [descriptor.dimensions copy];
    _usage = descriptor.usage;
    if (scales) {
        if (!_dimensions.rank || scales.blockFactors.rank != _dimensions.rank ||
            scales.dataType != MTLTensorDataTypeMetalFloat8UE8M0 || (_usage & MTLTensorUsageMachineLearning))
            return invalidTensor(error, @"invalid tensor scales");
        for (NSUInteger i = 0; i < _dimensions.rank; i++)
            if ([scales.blockFactors extentAtDimensionIndex:i] != (i ? 1 : 32)) return invalidTensor(error, @"invalid tensor block factors");
    }
    for (NSUInteger i = 0; i < (scales ? 2 : 1); i++) {
        Plane &plane = _planes[i];
        if (!plane.layout(descriptor, i != 0) || (scales && plane.bits > 8) || plane.bytes > device->_gpu->limits.maxBufferBytes)
            return invalidTensor(error, @"invalid tensor shape, stride or data type");
        if (wrapped) {
            MTLTensorPlaneType type = i ? MTLTensorPlaneTypeScales : MTLTensorPlaneTypeData;
            plane.buffer = buffer ?: (AdrenoBuffer *)[attachments bufferForPlane:type];
            plane.offset = buffer ? offset : [attachments offsetForPlane:type];
            if (![plane.buffer isKindOfClass:AdrenoBuffer.class] || plane.buffer->_device != device ||
                plane.buffer.storageMode != descriptor.storageMode || plane.offset % plane.alignment ||
                ((_usage & MTLTensorUsageMachineLearning) && plane.offset) ||
                plane.offset > plane.buffer.length || plane.bytes > plane.buffer.length - plane.offset)
                return invalidTensor(error, @"missing, incompatible, misaligned or short tensor buffer");
        } else {
            plane.buffer = [[AdrenoBuffer alloc] initWithDevice:device length:plane.bytes options:_options];
            if (!plane.buffer) return invalidTensor(error, @"no memory for tensor", MTLTensorErrorInternalError);
        }
    }
    Plane &data = _planes[0];
    _memory = data.buffer->_memory;
    if (wrapped) {
        _options = data.buffer->_options;
        _strides = [[MTLTensorExtents alloc] initWithRank:data.rank values:data.strides];
    }
    if (scales) {
        AdrenoTensorScales *aux = [AdrenoTensorScales new];
        aux.blockFactors = [scales.blockFactors copy];
        if (wrapped) aux.buffer = _planes[1].buffer;
        aux.bufferOffset = _planes[1].offset;
        _auxiliaryPlanes = @[aux];
    } else _auxiliaryPlanes = @[];

    // A handle is immutable. Both a resource ID in an argument table and a tensor in
    // an argument buffer point to this record; the shader reads the plane addresses.
    shader::Tensor record = {};
    record.rank = uint32_t(data.rank);
    for (unsigned i = 0; i < (scales ? 2 : 1); i++) {
        Plane &plane = _planes[i];
        auto &out = record.planes[i];
        out.address = plane.buffer.gpuAddress + plane.offset;
        out.elementBits = uint32_t(plane.bits);
        out.dataType = uint32_t(plane.type);
        std::copy_n(plane.dims, plane.rank, out.extent);
        std::copy_n(plane.strides, plane.rank, out.stride);
    }
    _handle = [[AdrenoBuffer alloc] initWithDevice:device length:sizeof record options:MTLResourceStorageModeShared];
    if (!_handle.contents) return invalidTensor(error, @"no memory for tensor descriptor", MTLTensorErrorInternalError);
    memcpy(_handle.contents, &record, sizeof record);
    auto *ids = tensorIDs();
    @synchronized(ids) { [ids setObject:self forKey:@(_handle.gpuAddress)]; }
    return self;
}
- (void)dealloc {
    if (!_handle) return;
    auto *ids = tensorIDs();
    @synchronized(ids) { [ids removeObjectForKey:@(_handle.gpuAddress)]; }
}
- (MTLResourceID)gpuResourceID { return {_handle.gpuAddress}; }
// The system uses a 64-byte row pitch for tensors it owns and the public strides for buffer views.
- (id<MTLBuffer>)internalMTLBuffer { return _strides ? nil : _planes[0].buffer; }
- (id<MTLBuffer>)buffer { return _strides ? _planes[0].buffer : nil; }
- (NSUInteger)bufferOffset { return _planes[0].offset; }
- (MTLTensorExtents *)dimensions { return _dimensions; }
- (MTLTensorExtents *)strides { return _strides; }
- (MTLTensorDataType)dataType { return _planes[0].type; }
- (MTLTensorUsage)usage { return _usage; }
- (NSArray<id<MTLTensorAuxiliaryPlane>> *)auxiliaryPlanes { return _auxiliaryPlanes; }
- (NSUInteger)allocatedSize { return _planes[0].bytes + _planes[1].bytes; }

- (void)moveBytes:(void *)bytes strides:(MTLTensorExtents *)strides origin:(MTLTensorExtents *)origin
       dimensions:(MTLTensorExtents *)size plane:(MTLTensorPlaneType)type write:(bool)write __attribute__((objc_direct)) {
    if (type != MTLTensorPlaneTypeData && type != MTLTensorPlaneTypeScales) return logRefusal(@"invalid tensor plane");
    Plane &plane = _planes[type];
    auto *gpu = static_cast<char *>(plane.buffer.contents), *cpu = static_cast<char *>(bytes);
    Runs slice, host;
    if (!cpu || !gpu || self.storageMode != MTLStorageModeShared ||
        !plane.slice(origin, size, slice) || !plane.host(size, strides, host)) return logRefusal(@"invalid CPU tensor slice");
    transfer(slice, host, [=](NSUInteger a, NSUInteger b, NSUInteger n) {
        if (write) memmove(gpu + a, cpu + b, n);
        else memmove(cpu + b, gpu + a, n);
    });
}
- (void)getBytes:(void *)bytes strides:(MTLTensorExtents *)strides fromSliceOrigin:(MTLTensorExtents *)origin sliceDimensions:(MTLTensorExtents *)size {
    [self moveBytes:bytes strides:strides origin:origin dimensions:size plane:MTLTensorPlaneTypeData write:false];
}
- (void)getBytes:(void *)bytes strides:(MTLTensorExtents *)strides fromSliceOrigin:(MTLTensorExtents *)origin
 sliceDimensions:(MTLTensorExtents *)size plane:(MTLTensorPlaneType)plane {
    [self moveBytes:bytes strides:strides origin:origin dimensions:size plane:plane write:false];
}
- (void)replaceSliceOrigin:(MTLTensorExtents *)origin sliceDimensions:(MTLTensorExtents *)size
                 withBytes:(const void *)bytes strides:(MTLTensorExtents *)strides {
    [self moveBytes:const_cast<void *>(bytes) strides:strides origin:origin dimensions:size plane:MTLTensorPlaneTypeData write:true];
}
- (void)replaceSliceOrigin:(MTLTensorExtents *)origin sliceDimensions:(MTLTensorExtents *)size plane:(MTLTensorPlaneType)plane
                 withBytes:(const void *)bytes strides:(MTLTensorExtents *)strides {
    [self moveBytes:const_cast<void *>(bytes) strides:strides origin:origin dimensions:size plane:plane write:true];
}
@end

@implementation AdrenoDevice (Tensors)
- (id<MTLTensor>)mtlTensorFromGpuResourceID:(MTLResourceID)name {
    auto *ids = tensorIDs();
    @synchronized(ids) {
        AdrenoTensor *tensor = [ids objectForKey:@(name._impl)];
        return tensor && tensor->_device == self ? tensor : nil;
    }
}
- (MTLSizeAndAlign)tensorSizeAndAlignWithDescriptor:(MTLTensorDescriptor *)descriptor {
    Plane data;
    if (scalesOf(descriptor) || !data.layout(descriptor, false) || data.bytes > _gpu->limits.maxBufferBytes) return {};
    return {data.bytes, data.alignment};
}
- (id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor error:(NSError **)error {
    return [[AdrenoTensor alloc] initWithDevice:self descriptor:descriptor buffer:nil offset:0 attachments:nil error:error];
}
- (id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                             attachments:(MTLTensorBufferAttachments *)attachments error:(NSError **)error {
    if (!attachments) return invalidTensor(error, @"missing tensor attachments");
    return [[AdrenoTensor alloc] initWithDevice:self descriptor:descriptor buffer:nil offset:0 attachments:attachments error:error];
}
@end

bool copyTensor(AdrenoBlitEncoder *encoder, AdrenoDevice *device,
                id<MTLTensor> source, MTLTensorExtents *from, MTLTensorExtents *size, MTLTensorPlaneType sourcePlane,
                id<MTLTensor> target, MTLTensorExtents *to, MTLTensorExtents *extent, MTLTensorPlaneType targetPlane) {
    if (![source isKindOfClass:AdrenoTensor.class] || ![target isKindOfClass:AdrenoTensor.class] ||
        source.device != device || target.device != device || NSUInteger(sourcePlane) > 1 || NSUInteger(targetPlane) > 1) return false;
    const Plane &src = ((AdrenoTensor *)source)->_planes[sourcePlane], &dst = ((AdrenoTensor *)target)->_planes[targetPlane];
    Runs a, b;
    if (!src.buffer || !dst.buffer || src.type != dst.type || !src.slice(from, size, a) || !dst.slice(to, extent, b) ||
        a.bytes != b.bytes) return false;
    const auto blit = [&](AdrenoBuffer *read, const Runs &in, AdrenoBuffer *write, const Runs &out) {
        transfer(in, out, [&](NSUInteger x, NSUInteger y, NSUInteger n) {
            [encoder copyFromBuffer:read sourceOffset:x toBuffer:write destinationOffset:y size:n];
        });
    };
    // A Vulkan copy cannot overlap itself. Gather the source before scattering it to a different view of the same bytes.
    const uint64_t first = src.buffer.gpuAddress + a.base, second = dst.buffer.gpuAddress + b.base;
    if (first < second + b.span && second < first + a.span) {
        AdrenoBuffer *temp = [[AdrenoBuffer alloc] initWithDevice:device length:a.bytes
                                                        options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked];
        if (!temp) return false;
        Runs packed;
        if (!packed.start(8, a.bytes)) return false;
        blit(src.buffer, a, temp, packed);
        blit(temp, packed, dst.buffer, b);
    } else blit(src.buffer, a, dst.buffer, b);
    return true;
}
