// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Tables of functions that pipelines have linked in, for shaders to call by their place: see functionHandle in ray_abi.h.
#pragma once
#import "Arguments.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoFunctionHandle : _MTLFunctionHandle <MTLFunctionHandleSPI> {
@public
    uint32_t _handle;
}
- (instancetype)initWithFunction:(id<MTLFunction>)function device:(AdrenoDevice *)device;
@end

@interface AdrenoFunctionTable : AdrenoResource {
@public
    uint64_t _address;
    AdrenoResource *_Nullable _reached[31];            // what the functions get through the table
}
@end

@interface AdrenoIntersectionFunctionTable : AdrenoFunctionTable <MTLIntersectionFunctionTableSPI>
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLIntersectionFunctionTableDescriptor *)descriptor;
@end

@interface AdrenoVisibleFunctionTable : AdrenoFunctionTable <MTLVisibleFunctionTableSPI>
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLVisibleFunctionTableDescriptor *)descriptor;
@end

uint32_t handleOfName(NSString *name);
// The handle of a function that LINKED has, by the function or its name.
id<MTLFunctionHandle> _Nullable handleOf(id<MTLFunction> function, MTLLinkedFunctions *_Nullable linked, AdrenoDevice *device);
id<MTLFunctionHandle> _Nullable handleNamed(NSString *name, MTLLinkedFunctions *_Nullable linked, AdrenoDevice *device);

// Binds TABLE for a stage and calls REACH(memory) for what its functions may read and write.
template <typename Reach>
void bind(StageArguments &arguments, Upkeep &upkeep, AdrenoFunctionTable *_Nullable table, NSUInteger index, Reach reach) {
    upkeep.retain(table);
    arguments.setAddress(table ? table->_address : 0, table ? table->_memory : nil, index);
    if (!table) return;
    for (AdrenoResource *one : table->_reached) {
        if (!one) continue;
        upkeep.retain(one);
        reach(one->_memory);
    }
}

NS_ASSUME_NONNULL_END
