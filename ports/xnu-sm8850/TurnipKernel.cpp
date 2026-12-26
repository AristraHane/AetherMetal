/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: MIT
 * TurnipMetal's kernel core (drivers/soc/gpu/Sm8750Gpu/core) in one object. */
#include "GpuDevice.h"
#include "PandoraBoard.h"
#include "AdrenoPM4.h"
/* (its kit's other functions are not used here) */
extern "C" AdrenoPM4Status AdrenoPM4Type7(uint32_t opcode, uint32_t count, uint32_t *header)
{
	if (opcode > 0x7f || count > 0x3fff || !header)return AdrenoPM4InvalidArgument;
	*header = 7u << 28 | (~__builtin_popcount(opcode) & 1u) << 23 | opcode << 16 | (~__builtin_popcount(count) & 1u) << 15 | count;
	return AdrenoPM4Success;
}
#include "GpuMemory.cpp"
#include "GpuResidency.cpp"
#include "GpuScheduler.cpp"
#include "GpuDevice.cpp"
#include "PandoraSpace.cpp"
#include "PandoraGpu.cpp"
