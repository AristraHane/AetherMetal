/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: MIT
 * The GPU's addresses for TurnipMetal's core: a stretch of the space board/adreno_gen8.c keeps, with its page tables
 * (upstream's own tables: core/GpuSpace.cpp; the same interface). */
#pragma once
#include "GpuMemory.h"
#include "GpuPlatform.h"

enum : unsigned { ArmSmmu4KRead = 1, ArmSmmu4KWrite = 2 };

struct GpuRange {
	uint64_t iova = 0, bytes = 0;
	uint32_t owner = 0;
	uint32_t tail = 0;      /* so many bytes behind it repeat its last page: the GPU fetches a little past a picture's end */
	bool mapped = false;
};
struct GpuAccess { unsigned permissions; bool cached; };        /* cached: write-back, looking into the processor's caches */

class GpuSpace final {
	GpuMutex lock_;
	uint64_t start_ = 0, end_ = 0, taken_ = 0, hint_ = 0;
	GpuRange **ranges_ = nullptr;                           /* by address */
	size_t count_ = 0, capacity_ = 0;
	size_t after(uint64_t iova) const;
	IOReturn insert(GpuRange *, size_t at);
public:
	GpuSpace() = default;
	GpuSpace(const GpuSpace &) = delete;
	GpuSpace &operator=(const GpuSpace &) = delete;
	IOReturn prepare(uint64_t start, uint64_t end);
	IOReturn reserve(GpuRange *, uint64_t bytes, uint64_t kept = 0);
	IOReturn map(GpuRange *, const GpuMemory &, GpuAccess);
	void unmap(GpuRange *);
#ifdef GPU_SPARSE
	/* Every page reads as zeros and drops what is written: the SMMU knows them by their physical address (gen8_gpu_nothing). */
	IOReturn mapNothing(GpuRange *);
	IOReturn bind(const GpuRange *, const GpuMemory &, GpuAccess, const GpuBinding *, uint32_t count);
#endif
	void release(GpuRange *);
	void settle() {}
	bool readable(uint32_t owner, uint64_t iova, uint64_t bytes);
	uint32_t ownerAt(uint64_t iova);
	uint64_t tableBytes() const { return 0; }
	size_t rangeCount() const { return count_; }
};
