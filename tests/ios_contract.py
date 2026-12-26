#!/usr/bin/env python3
# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""tests/metal/driver_contract.py against the Metal of an iOS system: ios_contract.py SHARED_CACHE_DIR build/TurnipMetal.bundle/TurnipMetal [--list]"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent / 'metal'))
import driver_contract as d

d.METAL, d.TOOLS = 'Metal.framework/Metal', 'MetalTools.framework/MetalTools'
d.OBJECTS.update({
    'AdrenoTextureViewPool': ('NSObject', 'MTLTextureViewPool'),
    'AdrenoMLEncoder4': ('NSObject', 'MTL4MachineLearningCommandEncoder'),
    'AdrenoTensor': ('_MTLResource', 'MTLTensor'),
    'AdrenoArchive4': ('_MTLObjectWithLabel', 'MTL4Archive'),
    'AdrenoSerializer4': ('_MTL4PipelineDataSetSerializer', 'MTL4PipelineDataSetSerializer'),
    'AdrenoCompiler4': ('_MTL4Compiler', 'MTL4CompilerSPI'),
    'AdrenoCompilerTask': ('_MTL4CompilerTask', 'MTL4CompilerTaskSPI'),
    'AdrenoBinaryFunction': ('_MTL4BinaryFunction', 'MTL4BinaryFunctionSPI'),
    'AdrenoQueue4': ('_MTL4CommandQueue', 'MTL4CommandQueueSPI'),
    'AdrenoCommandBuffer4': ('_MTL4CommandBuffer', 'MTL4CommandBufferSPI'),
    'AdrenoCommandAllocator': ('_MTL4CommandAllocator', 'MTL4CommandAllocatorSPI'),
    'AdrenoArgumentTable': ('_MTL4ArgumentTable', 'MTL4ArgumentTableSPI'),
    'AdrenoCounterHeap': ('_MTLObjectWithLabel', 'MTL4CounterHeap'),
    'AdrenoRenderEncoder4': ('_MTL4RenderCommandEncoder', 'MTL4RenderCommandEncoderSPI'),
    'AdrenoComputeEncoder4': ('_MTL4ComputeCommandEncoder', 'MTL4ComputeCommandEncoderSPI'),
})

d.PARENTS['AdrenoTensor'] = ['AdrenoResource']

# The upstream exclusions describe macOS. Remove desktop-only and already implemented selectors on iOS.
for owner, selectors in {
    'AdrenoDevice': ('isSystemDefaultDevice newMotionEstimationPipelineWithDescriptor: '
                     'newResourceGroupFromResources:count: newTextureLayoutWithDescriptor:isHeapOrBufferBacked:'),
    'AdrenoCommandBuffer': ('doCorruptCBSPI: encodeCacheHintFinalize:resourceGroups:count: '
                            'encodeCacheHintTag:resourceGroups:count: videoCommandEncoder'),
    'AdrenoBlitEncoder': ('getTextureAccessCounters:region:mipLevel:slice:resetCounters:countersBuffer:countersBufferOffset: '
                          'resetTextureAccessCounters:region:mipLevel:slice:'),
}.items():
    d.UNANSWERED[owner] = ' '.join(sorted(set(d.UNANSWERED[owner].split()) - set(selectors.split())))

# Optional legacy queue statistics. The iOS driver exposes timestamps via counter sample buffers and counter heaps.
d.UNANSWERED['AdrenoQueue'] += ' counterInfo getSPIStats subdivideCounterList:'
sys.exit(d.main())
