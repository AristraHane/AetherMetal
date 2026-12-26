// SPDX-License-Identifier: BSD-2-Clause-Patent
// Methods of AdrenoRenderEncoder for which this GPU has no counterpart. RenderEncoder.mm includes them, as a protocol's methods have to be
// in the class's own implementation.

// Patches whose arguments the GPU writes; see supportsIndirectTessellation.
REFUSED(drawPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patches patchIndexBufferOffset:(NSUInteger)patchOffset
     indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)indirectOffset)
REFUSED(drawIndexedPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patches patchIndexBufferOffset:(NSUInteger)patchOffset
   controlPointIndexBuffer:(id<MTLBuffer>)indices controlPointIndexBufferOffset:(NSUInteger)indexOffset
            indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)indirectOffset)

REFUSED(sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)buffer atSampleIndex:(NSUInteger)index withBarrier:(BOOL)barrier)
REFUSED(setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index stages:(MTLRenderStages)stages)
REFUSED(setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap *)map)

// Tables of functions and ray tracing in those.
#define STAGE(NAME)                                                                                                                   \
    REFUSED(set##NAME##VisibleFunctionTable:(id<MTLVisibleFunctionTable>)table atBufferIndex:(NSUInteger)index)                       \
    REFUSED(set##NAME##VisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])tables withBufferRange:(NSRange)range) \
    REFUSED(set##NAME##IntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)table atBufferIndex:(NSUInteger)index)             \
    REFUSED(set##NAME##IntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])tables               \
                                  withBufferRange:(NSRange)range)                                                                     \
    REFUSED(set##NAME##AccelerationStructure:(id<MTLAccelerationStructure>)structure atBufferIndex:(NSUInteger)index)
STAGE(Tile)
STAGE(Object)
STAGE(Mesh)
#undef STAGE
