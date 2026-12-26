/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: MIT
 * after/insert/reserve/release/readable/ownerAt: TurnipMetal, core/GpuSpace.cpp. */
#include "PandoraSpace.h"
#include "PandoraBoard.h"
#include <IOKit/IOLib.h>
#include <string.h>

namespace {
enum : uint64_t { SpaceAlign = 0x10000, SpaceLine = UINT64_C(1) << 32 };
constexpr uint64_t spaceUp(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
}

IOReturn GpuSpace::prepare(uint64_t start, uint64_t end)
{
	if (!lock_.init())return kIOReturnNoMemory;
	start_ = hint_ = start;
	end_ = end;
	return kIOReturnSuccess;
}
size_t GpuSpace::after(uint64_t iova) const
{
	size_t low = 0, high = count_;

	while (low < high) {
		const size_t mid = low + (high - low) / 2;

		if (ranges_[mid]->iova + ranges_[mid]->bytes + ranges_[mid]->tail <= iova)low = mid + 1;
		else high = mid;
	}
	return low;
}
IOReturn GpuSpace::insert(GpuRange *range, size_t at)
{
	if (count_ == capacity_) {
		const size_t capacity = capacity_ ? 2 * capacity_ : 1024;
		GpuRange **wider = IONew(GpuRange *, capacity);

		if (!wider)return kIOReturnNoMemory;
		if (count_)memcpy(wider, ranges_, count_ * sizeof *ranges_);
		if (ranges_)IODelete(ranges_, GpuRange *, capacity_);
		ranges_ = wider;
		capacity_ = capacity;
	}
	memmove(ranges_ + at + 1, ranges_ + at, (count_ - at) * sizeof *ranges_);
	ranges_[at] = range;
	++count_;
	return kIOReturnSuccess;
}
IOReturn GpuSpace::reserve(GpuRange *range, uint64_t bytes, uint64_t kept)
{
	if (range->bytes || !bytes || bytes % GpuPageSize || bytes > GpuMemoryMaxBytes)return kIOReturnBadArgument;
	GpuHeld held(lock_);
	const uint64_t whole = bytes + range->tail;

	if (taken_ + whole + kept > end_ - start_)return kIOReturnNoResources;
	uint64_t iova = hint_;
	size_t at = after(iova);

	for (;;) {
		if ((iova ^ (iova + whole - 1)) >= SpaceLine) { iova = spaceUp(iova + 1, SpaceLine); at = after(iova); }
		if (iova >= end_ || whole > end_ - iova)return kIOReturnNoResources;
		if (at == count_ || ranges_[at]->iova >= iova + whole)break;
		const uint64_t end = spaceUp(ranges_[at]->iova + ranges_[at]->bytes + ranges_[at]->tail, SpaceAlign);

		if (end > iova)iova = end;
		++at;
	}
	const IOReturn status = insert(range, at);

	if (status)return status;
	range->iova = iova;
	range->bytes = bytes;
	taken_ += whole;
	if (iova == hint_)hint_ = spaceUp(iova + whole, SpaceAlign);
	return kIOReturnSuccess;
}
void GpuSpace::release(GpuRange *range)
{
	if (!range->bytes)return;
	unmap(range);
	GpuHeld held(lock_);
	const size_t at = after(range->iova);

	memmove(ranges_ + at, ranges_ + at + 1, (count_ - at - 1) * sizeof *ranges_);
	--count_;
	taken_ -= range->bytes + range->tail;
	if (range->iova < hint_)hint_ = range->iova & ~(SpaceAlign - 1);
	*range = GpuRange{};
}
/* The attributes: what adreno_gen8.c expects. */
IOReturn GpuSpace::map(GpuRange *range, const GpuMemory &memory, GpuAccess access)
{
	if (!memory.wired() || memory.bytes() != range->bytes || range->mapped)return kIOReturnBadArgument;
	const bool write = access.permissions & ArmSmmu4KWrite && !memory.readOnly();
	const uint64_t attributes = pandora_attributes(access.cached) | (write ? 0 : 1u << 7);
	uint64_t at = range->iova, last = 0;
	bool good = true;

	pandora_lock();
	for (size_t i = 0; good && i < memory.spanCount(); i++) {
		const GpuSpan &span = memory.spans()[i];

		for (uint64_t into = 0; good && into < span.bytes; into += GpuPageSize, at += GpuPageSize) {
			last = span.physical + into;
			good = gen8_gpu_map_as(at, last, attributes);
		}
	}
	for (uint32_t into = 0; good && into < range->tail; into += GpuPageSize, at += GpuPageSize) {
		good = gen8_gpu_map_as(at, last, attributes | 1u << 7);
	}
	if (good)hakios_gpu_mapped();
	else (void)hakios_gpu_unmap(range->iova, range->bytes + range->tail);
	pandora_unlock();
	range->mapped = good;
	return good ? kIOReturnSuccess : kIOReturnNoMemory;
}
void GpuSpace::unmap(GpuRange *range)
{
	if (!range->mapped)return;
	range->mapped = false;
	pandora_lock();
	(void)hakios_gpu_unmap(range->iova, range->bytes + range->tail);
	pandora_unlock();
}
#ifdef GPU_SPARSE
IOReturn GpuSpace::mapNothing(GpuRange *range)
{
	const uint64_t nothing = gen8_gpu_nothing();
	bool good = nothing != 0;

	for (uint64_t from = 0; good && from < range->bytes;) {         /* others get their turn: a large one takes milliseconds */
		pandora_lock();
		for (const uint64_t to = from + (1u << 22); good && from < to && from < range->bytes; from += GpuPageSize) {
			good = gen8_gpu_map_as(range->iova + from, nothing, pandora_attributes(false));
		}
		hakios_gpu_mapped();
		pandora_unlock();
	}
	range->mapped = true;
	if (!good)unmap(range);
	return good ? kIOReturnSuccess : kIOReturnNoMemory;
}
IOReturn GpuSpace::bind(const GpuRange *range, const GpuMemory &memory, GpuAccess access, const GpuBinding *bindings, uint32_t count)
{
	const uint64_t nothing = gen8_gpu_nothing(), own = range->bytes / GpuPageSize, theirs = memory.bytes() / GpuPageSize;
	const uint64_t attributes = pandora_attributes(access.cached) | (access.permissions & ArmSmmu4KWrite ? 0 : 1u << 7);

	if (!memory.wired())return kIOReturnNotReady;
	for (uint32_t i = 0; i < count; i++) {
		const GpuBinding &b = bindings[i];

		if (b.zero || uint64_t(b.page) + b.pages > own || (b.memory != GpuBindNothing && uint64_t(b.memory) + b.pages > theirs)) {
			return kIOReturnBadArgument;
		}
	}
	size_t span = 0;
	uint64_t before = 0;                            /* pages before that span */
	bool good = true;

	pandora_lock();
	for (uint32_t i = 0; good && i < count; i++) {
		const GpuBinding &b = bindings[i];

		for (uint32_t p = 0; good && p < b.pages; p++) {
			uint64_t physical = nothing;

			if (b.memory != GpuBindNothing) {
				const uint64_t page = uint64_t(b.memory) + p;

				if (page < before)span = before = 0;
				while (page >= before + memory.spans()[span].bytes / GpuPageSize)before += memory.spans()[span++].bytes / GpuPageSize;
				physical = memory.spans()[span].physical + (page - before) * GpuPageSize;
			}
			good = gen8_gpu_map_as(range->iova + (uint64_t(b.page) + p) * GpuPageSize, physical,
			    physical == nothing ? pandora_attributes(false) : attributes);
		}
	}
	hakios_gpu_mapped();
	(void)hakios_gpu_unmap(range->iova, 0);         /* nothing goes; the SMMU looks anew */
	pandora_unlock();
	return good ? kIOReturnSuccess : kIOReturnNoMemory;
}
#endif
bool GpuSpace::readable(uint32_t owner, uint64_t iova, uint64_t bytes)
{
	GpuHeld held(lock_);
	const size_t at = after(iova);

	if (at == count_)return false;
	const GpuRange &r = *ranges_[at];

	return r.mapped && r.owner == owner && iova >= r.iova && bytes <= r.bytes && iova - r.iova <= r.bytes - bytes;
}
uint32_t GpuSpace::ownerAt(uint64_t iova)
{
	GpuHeld held(lock_);
	const size_t at = after(iova);

	return at < count_ && ranges_[at]->iova <= iova ? ranges_[at]->owner : 0;
}
