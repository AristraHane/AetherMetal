/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: MIT
 * Between TurnipMetal's core (src/turnip273) and this kernel's GPU (BoardGPU.cpp, board/adreno_gen8.c). */
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
class IOService;
class IOUserClient;
class OSDictionary;
struct GpuJob;
extern "C" uintptr_t phystokv(uint64_t physical);

extern "C" {
/* BoardGPU.cpp: around everything that is the GPU's */
void pandora_lock(void);
void pandora_unlock(void);
bool pandora_dead(void);                                /* no recovery brought it back */
void pandora_owner(uint32_t fence, int pid);
void pandora_stuck(const char *why);                    /* under the lock */
/* board/adreno_gen8.c */
bool gen8_gpu_map_as(uint64_t address, uint64_t phys, uint64_t attributes);
#ifdef GPU_SPARSE
uint64_t gen8_gpu_nothing(void);                        /* the page that stands for none, or 0: the SMMU knows no such page */
#endif
uint32_t gen8_gpu_fence(uint32_t ring);
bool gen8_gpu_clock(uint64_t *gpu, uint64_t *cpu);
bool gen8_gpu_rings(void);
void gen8_gpu_next_ring(uint32_t ring);
extern int pandora_submit_pid;
extern volatile uint32_t pandora_knob[32];
/* board/adreno.c */
bool hakios_gpu_ready(void);
bool hakios_gpu_parameter(uint32_t which, uint64_t *value);
uint64_t hakios_gpu_address(uint64_t size);
void hakios_gpu_mapped(void);
bool hakios_gpu_unmap(uint64_t address, uint64_t size);
void hakios_gpu_to_memory(void *start, uint64_t size);
uint32_t hakios_gpu_submit(const uint64_t *addresses, const uint32_t *words, uint32_t count);
uint64_t hakios_gpu_stuck_ms(void);
void loader_log_line(const char *line);
/* PandoraGpu.cpp, called by both */
void pandora_gpu_poll(void);
bool pandora_gpu_wanted(void);
void pandora_gpu_stopping(void);
void pandora_gpu_stopped(bool good, uint32_t stuck);
bool pandora_gpu_ours(uint32_t ticket);
void pandora_gpu_drawn(const void *surface, uint32_t milliseconds);
}
int PandoraGpuNewUserClient(IOService *provider, void *task, void *security, uint32_t type, OSDictionary *properties, IOUserClient **handler);
void pandora_placing(GpuJob *);
void pandora_placed(GpuJob *);

/* A page's attributes for the GPU: what space_map does not add itself. Cached: SMMU_MAIR0's second attribute (write-back) and inner
 * shareable; else the first (0x44, not cacheable) and outer shareable. For the GPU alone (unprivileged), accessed, not global. */
static inline uint64_t pandora_attributes(bool cached)
{
	return 1u << 6 | 1u << 10 | 1u << 11 | (cached ? 1u << 2 | 3u << 8 : 2u << 8);
}
