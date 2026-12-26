/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: MIT
 * TurnipMetal's two lanes on this kernel's rings (board/adreno_gen8.c submit_rings): PandoraGpu.cpp. */
#pragma once
#include "GpuPlatform.h"
enum : unsigned { NativeAdrenoRingBetweenWords = 8 };

class NativeAdrenoRing final {
public:
	unsigned lane = 0;
	uint32_t context = 0;

	uint32_t completed() const;
	uint32_t lastSubmitted() const;
	/* words: groups of a CP_INDIRECT_BUFFER header, its address and its dwords; an all-zero group stands between two command buffers */
	IOReturn submitFramed(const uint32_t *words, size_t count, uint32_t *seq);
	unsigned between(uint32_t *w) { w[0] = w[1] = w[2] = w[3] = 0; return 4; }
	void useContext(uint32_t c) { context = c; }
};

class A830Rings final {
	NativeAdrenoRing rings_[2];
	GpuTimes switches_;
public:
	enum : unsigned { High, Low, Count };
	A830Rings() { rings_[High].lane = High; rings_[Low].lane = Low; }
	void look() {}
	void stop() {}
	unsigned current() const;
	GpuTimes &switches() { return switches_; }
	NativeAdrenoRing &operator[](unsigned i) { return rings_[i]; }
};
