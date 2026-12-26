/* Copyright (c) 2026 @hane.fly
 * SPDX-License-Identifier: MIT
 * TurnipMetal's core on this kernel: its rings, its services, its user client (after core/GpuUserClient.cpp) and what
 * BoardGPU.cpp and board/adreno_gen8.c call. The older driver (HakiosGPUUserClient) works beside it on the same ring. */
#include "GpuDevice.h"
#include "PandoraBoard.h"
#include "MiniIOSurface.h"
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOKitKeysPrivate.h>
#include <IOKit/IOKitKeys.h>
#include <string.h>
#include <sys/kernel_types.h>

extern "C" {
void proc_name(int pid, char *, int);
int proc_selfpid(void);
proc_t current_proc(void);
int csproc_get_platform_binary(proc_t);
const char *cs_identity_get(proc_t);
}
int pandora_submit_pid;                                 /* whose submission it is (0: the caller's); under the lock */

extern "C" IOLock *pandora_common273[2];                 /* (a common symbol of 16 bytes) */
#define gStarting pandora_common273[0]

namespace {
enum : uint32_t { Tickets = 256, Entries = 2 * GpuScheduler::MaxIbs + 2, StuckMs = 3000 };
struct State {
	GpuDevice device;
	GpuSpace space;
	A830Rings rings;
	A830Call *retire, *recover;
	uint64_t addresses[Entries];
	uint32_t dwords[Entries];
	struct { uint32_t fence; uint32_t lane; } tickets[Tickets];
	uint32_t ticket;                                /* how many there were */
	uint32_t mine[2], seen[2], frozen[2];           /* by hakios ring: the newest of ours, the fence last looked at, the fence in a recovery */
	uint32_t frozen_lane, placing, recovering, clients;
	uint32_t stuck;
	int pid;
	bool good, high_ring;
	char text[2048];                                /* the ticker's */
};
State *gState;                                          /* once the device runs */

inline bool reached(uint32_t fence, uint32_t ticket) { return int32_t(fence - ticket) >= 0; }
inline unsigned ringOf(unsigned lane) { return gState->high_ring ? lane : 0; }

/* ---- services */

IOReturn acquire(void *)
{
	State *s = gState;

	if (__atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE))return kIOReturnBusy;
	pandora_lock();
	const bool ready = !pandora_dead() && hakios_gpu_ready();
	pandora_unlock();
	return ready ? kIOReturnSuccess : kIOReturnNotReady;
}
void nothing(void *) {}
bool awake(void *) { return true; }
bool polled(void *) { return !gen8_gpu_rings(); }
bool surfaceFind(void *, uint32_t id, void **surface, IOMemoryDescriptor **memory, uint64_t *offset, uint64_t *bytes)
{
	MiniIOSurface *s = MiniIOSurfaceCopy(id);

	if (!s)return false;
	*bytes = s->info.allocSize;
	if (!s->client) {
		*memory = s->memory;
		*offset = PAGE_SIZE;
	} else if (s->snapshot) {
		if (s->shared()->seed != s->snapshotSeed) {
			memcpy(s->snapshot->getBytesNoCopy(), s->kpixels, s->snapshot->getLength() < *bytes ? s->snapshot->getLength() : *bytes);
			s->snapshotSeed = s->shared()->seed;
			hakios_gpu_to_memory(s->snapshot->getBytesNoCopy(), s->snapshot->getLength());
		}
		*memory = s->snapshot;
		*offset = 0;
	} else {
		*memory = s->client;
		*offset = s->clientAddress & (GpuPageSize - 1);
	}
	if (!*memory || !*bytes) { MiniIOSurfaceDrop(s); return false; }
	*surface = s;
	return true;
}
void *surfaceWatch(void *surface) { return surface; }
void surfaceDone(void *surface, void *) { MiniIOSurfaceDrop(static_cast<MiniIOSurface *>(surface)); }
IOMemoryMap *mapIn(IOMemoryDescriptor *memory, void *task, bool cached, uint64_t *address)
{
	IOMemoryMap *map = memory->createMappingInTask(static_cast<task_t>(task), 0, kIOMapAnywhere | (cached ? 0 : kIOMapWriteCombineCache));

	if (map)*address = map->getAddress();
	return map;
}
void unmap(IOMemoryMap *map) { map->release(); }
void pageDone(void *page) { static_cast<IOBufferMemoryDescriptor *>(page)->release(); }

bool callerIsRenderServer()
{
	proc_t process = current_proc();
	const char *id = process && csproc_get_platform_binary(process) ? cs_identity_get(process) : nullptr;

	return id && !strcmp(id, "com.apple.backboardd");
}

/* ---- threads */

void retireCall(void *, void *) { gState->device.retired(); }
void recoverCall(void *, void *)
{
	State *s = gState;
	uint32_t replayed = 0, hung = 0;

	if (!s->good) {
		s->device.lose();
		__atomic_store_n(&s->recovering, 0, __ATOMIC_RELEASE);
		return;
	}
	const bool blame = pandora_gpu_ours(s->stuck);

	s->device.halt(true);
	hung = s->device.rewind(blame, &replayed);
	char line[128];
	snprintf(line, sizeof line, "turnip273: recovery: submission %u %s, %u skipped, %u again\n", s->stuck, blame ? "ours" : "not ours", hung, replayed);
	loader_log_line(line);
	s->mine[0] = s->mine[1] = 0;
	bzero(s->tickets, sizeof s->tickets);
	__atomic_store_n(&s->recovering, 0, __ATOMIC_RELEASE);
	s->device.halt(false);
	s->device.retired();
}
void describe(State *s)
{
	char *text = s->text;
	size_t used = s->device.describe(text, sizeof s->text - 1);

	text[used < sizeof s->text ? used : sizeof s->text - 1] = 0;
	for (char *line = text; *line;) {
		char *end = strchr(line, '\n'), out[192];

		if (end)*end = 0;
		snprintf(out, sizeof out, "turnip273: %s\n", line);
		loader_log_line(out);
		if (!end)break;
		line = end + 1;
	}
}
void ticker(void *, wait_result_t)
{
	State *s = gState;
	unsigned rest = 0;

	for (unsigned round = 0;; round++) {
		uint64_t gpu, cpu;

		if (__atomic_load_n(&s->clients, __ATOMIC_ACQUIRE))rest = 5;
		else if (rest)rest--;
		if (rest) {
			if (gen8_gpu_clock(&gpu, &cpu))s->device.setClock(gpu, cpu);
			s->device.tick();
			pandora_lock();
			if (!pandora_dead() && hakios_gpu_stuck_ms() >= StuckMs)pandora_stuck("no answer (turnip273: nothing done for 3 s)");
			pandora_unlock();
			if (round % 30 == 29)describe(s);
		}
		a830AssertWait(&s->clients, rest ? a830Now() + a830NsToAbs(1000000000) : UINT64_MAX, false);
		if (!rest && __atomic_load_n(&s->clients, __ATOMIC_ACQUIRE))a830ClearWait();
		else a830Block();
	}
}

IOReturn begin()
{
	uint64_t v[7] = {}, base;
	static const uint32_t which[7] = {0x02, 0x03, 0x10, 0x12, 0x13, 0x14, 0x06};
	const uint64_t pool = UINT64_C(6) << 30;
	auto *s = static_cast<State *>(IOMallocZero(sizeof(State)));

	if (!s)return kIOReturnNoMemory;
	new (s) State{};
	pandora_lock();
	const bool ready = !pandora_dead() && hakios_gpu_ready();
	for (unsigned i = 0; ready && i < 7; i++)(void)hakios_gpu_parameter(which[i], &v[i]);
	base = ready ? hakios_gpu_address(pool) : 0;
	pandora_unlock();
	if (!base || s->space.prepare(base, base + pool))return kIOReturnNotReady;
	GpuDeviceConfig config{};
	config.rings = &s->rings;
	config.space = &s->space;
	config.services = {nullptr, acquire, nothing, awake, nothing, polled, nothing, loader_log_line, surfaceFind, surfaceWatch, nothing,
		surfaceDone, mapIn, unmap, pageDone};
	config.info.chip_id = uint32_t(v[1]);
	config.info.flags = GpuInfoCached;
#ifdef GPU_SPARSE
	if (gen8_gpu_nothing())config.info.flags |= GpuInfoSparse;
#endif
	config.info.gmem_base = 0;
	config.info.gmem_bytes = uint32_t(v[0]);
	config.info.highest_bank_bit = uint32_t(v[2]);
	config.info.ubwc_swizzle = uint32_t(v[3]);
	config.info.macrotile_mode = uint32_t(v[4]);
	config.info.ubwc_version = 5;
	config.info.uche_trap_base = v[5];
	config.info.max_bo_bytes = GpuMemoryMaxBytes;
	config.info.budget_bytes = UINT64_C(3) << 30;
	config.output_bits = 40;
	config.render_reserve = UINT64_C(256) << 20;
	gState = s;
	if (!(s->retire = a830CallAllocate(retireCall, nullptr)) || !(s->recover = a830CallAllocate(recoverCall, nullptr)) ||
	    s->device.start(config)) {
		gState = nullptr;
		return kIOReturnNoMemory;
	}
	thread_t thread;
	if (kernel_thread_start(ticker, nullptr, &thread) == KERN_SUCCESS)thread_deallocate(thread);
	char line[160];
	snprintf(line, sizeof line, "turnip273: TurnipMetal's kernel part runs: chip %08x, trap base %llx, addresses %llx+%llx\n",
	    config.info.chip_id, v[5], base, pool);
	loader_log_line(line);
	return kIOReturnSuccess;
}
}

/* ---- rings */

uint32_t NativeAdrenoRing::completed() const
{
	State *s = gState;
	const unsigned r = ringOf(lane);

	if (__atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE))return s->frozen[r];
	return gen8_gpu_fence(r);
}
uint32_t NativeAdrenoRing::lastSubmitted() const { return gState->mine[ringOf(lane)]; }
unsigned A830Rings::current() const { return gState->frozen_lane; }
IOReturn NativeAdrenoRing::submitFramed(const uint32_t *words, size_t count, uint32_t *seq)
{
	State *s = gState;
	const unsigned r = ringOf(lane);
	uint32_t entries = 0;

	__atomic_fetch_add(&s->placing, 1, __ATOMIC_SEQ_CST);
	pandora_lock();
	/* (count 2: a CP_NOP, nothing to run and only a fence) */
	for (size_t i = 0; i + 4 <= count && entries < Entries; i += 4) {
		s->addresses[entries] = words[i + 1] | uint64_t(words[i + 2]) << 32;
		s->dwords[entries++] = words[i + 3];
	}
	uint32_t fence = 0;
	if (!__atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE) && !pandora_dead()) {
		gen8_gpu_next_ring(r);
		pandora_submit_pid = s->pid;
		fence = hakios_gpu_submit(s->addresses, s->dwords, entries);
		pandora_submit_pid = 0;
	}
	if (fence) {
		pandora_owner(fence, s->pid);
		s->tickets[s->ticket % Tickets] = {fence, lane};
		__atomic_store_n(&s->ticket, s->ticket + 1, __ATOMIC_RELEASE);
		__atomic_store_n(&s->mine[r], fence, __ATOMIC_RELEASE);
		*seq = fence;
	}
	pandora_unlock();
	__atomic_fetch_sub(&s->placing, 1, __ATOMIC_SEQ_CST);
	return fence ? kIOReturnSuccess : kIOReturnBusy;
}
void pandora_placing(GpuJob *job) { gState->pid = job->pid; }
void pandora_placed(GpuJob *job)
{
	for (unsigned i = 0; i < job->writes; i++) {
		static_cast<MiniIOSurface *>(job->surface()[i]->surface)->drawn = job->seq;
	}
}

/* ---- what the board calls */

/* The poll thread, with no lock held. */
void pandora_gpu_poll(void)
{
	State *s = gState;
	bool moved = false;

	if (!s)return;
	for (unsigned r = 0; r < 2; r++) {
		const uint32_t fence = gen8_gpu_fence(r);

		if (fence != s->seen[r]) { s->seen[r] = fence; moved = true; }
	}
	if (moved && s->ticket && !__atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE)) {
		s->device.completed();
		a830CallEnter(s->retire);
	}
}
/* The poll thread goes on looking. */
bool pandora_gpu_wanted(void)
{
	State *s = gState;

	if (!s || __atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE))return false;
	if (__atomic_load_n(&s->placing, __ATOMIC_SEQ_CST))return true;
	for (unsigned r = 0; r < 2; r++) {
		const uint32_t mine = __atomic_load_n(&s->mine[r], __ATOMIC_ACQUIRE);

		if (mine && !reached(s->seen[r], mine))return true;
	}
	return false;
}
bool pandora_gpu_ours(uint32_t ticket)
{
	State *s = gState;

	for (unsigned i = 0; s && ticket && i < Tickets; i++) {
		if (s->tickets[i].fence == ticket)return true;
	}
	return false;
}
/* Under the lock, around hakios_gpu_recover(). */
void pandora_gpu_stopping(void)
{
	State *s = gState;
	uint32_t oldest = 0;

	if (!s || __atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE))return;
	s->frozen[0] = gen8_gpu_fence(0);
	s->frozen[1] = gen8_gpu_fence(1);
	s->frozen_lane = 0;
	for (unsigned i = 0; i < Tickets; i++) {
		const uint32_t fence = s->tickets[i].fence;

		if (fence && !reached(s->frozen[ringOf(s->tickets[i].lane)], fence) && (!oldest || int32_t(fence - oldest) < 0)) {
			oldest = fence;
			s->frozen_lane = s->tickets[i].lane;
		}
	}
	__atomic_store_n(&s->recovering, 1, __ATOMIC_RELEASE);
}
void pandora_gpu_stopped(bool good, uint32_t stuck)
{
	State *s = gState;

	if (!s || !__atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE))return;
	s->good = good;
	s->stuck = stuck;
	a830CallEnter(s->recover);
}
/* With no lock held: writes of a surface not on the ring yet. */
void pandora_gpu_drawn(const void *surface, uint32_t milliseconds)
{
	State *s = gState;
	GpuRun run{};

	if (!s || !__atomic_load_n(&s->clients, __ATOMIC_ACQUIRE) || __atomic_load_n(&s->recovering, __ATOMIC_ACQUIRE))return;
	(void)s->device.waitSurface(surface, a830Now() + a830NsToAbs(uint64_t(milliseconds) * 1000000), &run);
}

/* ---- the user client: after TurnipMetal's core/GpuUserClient.cpp */

class GpuEventPort final : public OSObject {
	OSDeclareFinalStructors(GpuEventPort)
public:
	GpuTimeline *timeline = nullptr;
	static GpuEventPort *with(GpuTimeline *event)
	{
		auto *port = new GpuEventPort;

		if (!port || !port->init()) { event->release(); OSSafeReleaseNULL(port); return nullptr; }
		port->timeline = event;
		return port;
	}
	void free() APPLE_KEXT_OVERRIDE { if (timeline)timeline->release(); OSObject::free(); }
};
OSDefineMetaClassAndFinalStructors(GpuEventPort, OSObject)

#ifdef GPU_SWAP_EVENTS
/* (UFS283) The events a swap names (IOMobileFramebufferSwapSetEventWait, ...Signal, ...SignalOnGlass): the display keeps the timeline of the
 * caller's port, waits for a value of it before it shows a picture, and signals one when it reads that picture no longer. No lock held. */
struct EventLookup : public IOUserClient { static OSObject *named(task_t task, uint32_t name)
{
	OSObject *object = nullptr;

	return copyObjectForPortNameInTask(task, name, &object) == kIOReturnSuccess ? object : nullptr;
} };
extern "C" {
void *pandora_event_copy(uint32_t name)
{
	OSObject *object = gState && name ? EventLookup::named(current_task(), name) : nullptr;
	auto *port = OSDynamicCast(GpuEventPort, object);
	GpuTimeline *event = port ? port->timeline : nullptr;

	if (event)event->retain();
	OSSafeReleaseNULL(object);
	return event;
}
void pandora_event_release(void *event) { static_cast<GpuTimeline *>(event)->release(); }
void pandora_event_signal(void *event, uint64_t value) { gState->device.signal(static_cast<GpuTimeline *>(event), value); }
bool pandora_event_wait(void *event, uint64_t value, uint32_t milliseconds)
{
	return gState->device.reaches(static_cast<GpuTimeline *>(event), value, a830Now() + a830NsToAbs(uint64_t(milliseconds) * 1000000));
}
}
#endif

class AGXDeviceUserClient final : public IOUserClient {
	OSDeclareFinalStructors(AGXDeviceUserClient)
	task_t task_ = nullptr;
	GpuConnection *connection_ = nullptr;
	IOMemoryMap *page_ = nullptr;
	uint32_t closed_ = 0;
	IOReturn call(uint32_t method, const void *in, uint32_t in_bytes, void *out, uint32_t out_bytes);
public:
	IOReturn mount(task_t);
	void close();
	IOReturn clientClose() APPLE_KEXT_OVERRIDE;
	IOReturn clientDied() APPLE_KEXT_OVERRIDE { return clientClose(); }
	void free() APPLE_KEXT_OVERRIDE;
	IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *, IOExternalMethodDispatch *, OSObject *, void *) APPLE_KEXT_OVERRIDE;
};
OSDefineMetaClassAndFinalStructors(AGXDeviceUserClient, IOUserClient)

IOReturn AGXDeviceUserClient::mount(task_t task)
{
	State *s = gState;

	task_ = task;
	/* (the device has its own locks: a wait must not hold up the program's other threads) */
	setProperty(kIOUserClientDefaultLockingKey, kOSBooleanFalse);
	setProperty(kIOUserClientDefaultLockingSetPropertiesKey, kOSBooleanFalse);
	setProperty(kIOUserClientDefaultLockingSingleThreadExternalMethodKey, kOSBooleanFalse);
	if (s->device.lost())return kIOReturnNotResponding;
	auto *page = IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, kIODirectionInOut, GpuPageBytes, PAGE_SIZE);
	if (!page)return kIOReturnNoMemory;
	memset(page->getBytesNoCopy(), 0, GpuPageBytes);
	char name[32] = {};
	proc_name(proc_selfpid(), name, sizeof name);
	connection_ = s->device.open(static_cast<GpuPage *>(page->getBytesNoCopy()), page, proc_selfpid(), name, callerIsRenderServer());
	if (!connection_) { page->release(); return kIOReturnNoMemory; }
	__atomic_fetch_add(&s->clients, 1, __ATOMIC_ACQ_REL);
	a830Wakeup(&s->clients);
	char line[128];
	snprintf(line, sizeof line, "turnip273: %s[%d] opens the GPU\n", name, proc_selfpid());
	loader_log_line(line);
	return (page_ = page->createMappingInTask(task, 0, kIOMapAnywhere | kIOMapReadOnly)) ? kIOReturnSuccess : kIOReturnNoMemory;
}
void AGXDeviceUserClient::close()
{
	if (__atomic_exchange_n(&closed_, 1, __ATOMIC_ACQ_REL))return;
	if (connection_)gState->device.close(connection_);
}
IOReturn AGXDeviceUserClient::clientClose()
{
	close();
	terminate();
	return kIOReturnSuccess;
}
void AGXDeviceUserClient::free()
{
	if (connection_) {
		gState->device.forget(connection_);
		__atomic_fetch_sub(&gState->clients, 1, __ATOMIC_ACQ_REL);
	}
	OSSafeReleaseNULL(page_);
	IOUserClient::free();
}
IOReturn AGXDeviceUserClient::externalMethod(uint32_t selector, IOExternalMethodArguments *a, IOExternalMethodDispatch *, OSObject *, void *)
{
	if (!a || a->scalarInputCount || a->scalarOutputCount || a->structureInputDescriptor || a->structureOutputDescriptor) {
		return kIOReturnBadArgument;
	}
	return call(selector, a->structureInput, a->structureInputSize, a->structureOutput, a->structureOutputSize);
}
IOReturn AGXDeviceUserClient::call(uint32_t method, const void *in, uint32_t in_bytes, void *out, uint32_t out_bytes)
{
	GpuDevice &device = gState->device;
	enum : uint16_t { Arrays = UINT16_MAX };        /* a header and its arrays, which the device measures */
	static const struct { uint16_t in, out; } sizes[GpuMethodCount] = {
		{0, sizeof(GpuInfo)}, {sizeof(GpuBoCreate), sizeof(GpuBoCreated)}, {sizeof(GpuBoState), sizeof(GpuBoState)}, {0, sizeof(GpuQueueCreated)},
		{sizeof(GpuEventCreate), sizeof(GpuEventCreated)}, {sizeof(GpuHandle), sizeof(GpuPort)}, {sizeof(GpuPoint), 0},
		{Arrays, sizeof(GpuSubmitted)}, {Arrays, 0}, {sizeof(GpuHandle), 0}, {sizeof(GpuWindow), sizeof(GpuWindow)},
		{sizeof(GpuWindowImage), sizeof(GpuWindowImage)}};

#ifdef GPU_SPARSE
	if (method == GpuMethodBoBind)return out_bytes ? kIOReturnBadArgument : device.bindBo(connection_, in, in_bytes);
#endif
	if (method >= GpuMethodCount)return kIOReturnUnsupported;
	if ((sizes[method].in != Arrays && in_bytes != sizes[method].in) || out_bytes != sizes[method].out)return kIOReturnBadArgument;
	const auto request = [in]<class T>(T *v) { memcpy(v, in, sizeof *v); };
	const auto reply = [out](const auto &v) { memcpy(out, &v, sizeof v); return kIOReturnSuccess; };
	IOReturn status;

	switch (method) {
	case GpuMethodInfo: {
		GpuInfo info;
		device.info(connection_, &info);
		info.page = page_->getAddress();
		return reply(info);
	}
	case GpuMethodBoCreate: {
		GpuBoCreate create;
		GpuBoCreated created;
		request(&create);
		status = device.createBo(connection_, task_, create, &created);
		return status ? status : reply(created);
	}
	case GpuMethodBoState: {
		GpuBoState state;
		request(&state);
		status = device.setBoState(connection_, state, &state.state);
		return status ? status : reply(state);
	}
	case GpuMethodQueueCreate: {
		GpuQueueCreated created;
		status = device.createQueue(connection_, &created);
		return status ? status : reply(created);
	}
	case GpuMethodEventCreate: {
		GpuEventCreate create;
		GpuEventCreated created;
		request(&create);
		if (create.zero || (create.port && create.initial))return kIOReturnBadArgument;
		OSObject *named = nullptr;
		if (create.port && copyObjectForPortNameInTask(task_, create.port, &named) != kIOReturnSuccess)return kIOReturnBadArgument;
		auto *port = OSDynamicCast(GpuEventPort, named);
		status = create.port && !port ? kIOReturnBadArgument :
		    device.createEvent(connection_, port ? port->timeline : nullptr, create.initial, &created);
		OSSafeReleaseNULL(named);
		return status ? status : reply(created);
	}
	case GpuMethodEventExport: {
		GpuHandle event;
		request(&event);
		GpuTimeline *timeline = device.copyEvent(connection_, event.handle);
		if (!timeline)return kIOReturnBadArgument;
		auto *port = GpuEventPort::with(timeline);
		if (!port)return kIOReturnNoMemory;
		GpuPort name{};
		status = copyPortNameForObjectInTask(task_, port, &name.name);
		port->release();
		return status ? status : reply(name);
	}
	case GpuMethodEventSignal: {
		GpuPoint point;
		request(&point);
		return device.signal(connection_, point);
	}
	case GpuMethodSubmit: {
		GpuSubmitted submitted;
		status = device.submit(connection_, in, in_bytes, &submitted.value);
		return status ? status : reply(submitted);
	}
	case GpuMethodWait: return device.wait(connection_, in, in_bytes);
	case GpuMethodWindow:                           /* (a Mac's windows) */
	case GpuMethodWindowImage: return kIOReturnUnsupported;
	default: {
		GpuHandle object;
		request(&object);
		return device.closeHandle(connection_, object.handle);
	}
	}
}

int PandoraGpuNewUserClient(IOService *provider, void *owner, void *security, uint32_t type, OSDictionary *properties, IOUserClient **handler)
{
	task_t task = static_cast<task_t>(owner);

	*handler = nullptr;
	if (type != GpuOpenType)return kIOReturnUnsupported;
	if (!gStarting) {
		IOLock *lock = IOLockAlloc(), *none = nullptr;

		if (!__atomic_compare_exchange_n(&gStarting, &none, lock, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))IOLockFree(lock);
	}
	IOLockLock(gStarting);
	IOReturn status = gState ? kIOReturnSuccess : begin();
	IOLockUnlock(gStarting);
	if (status)return status;
	auto *client = new AGXDeviceUserClient;
	if (!client)return kIOReturnNoMemory;
	status = client->initWithTask(task, security, type, properties) ? client->mount(task) : kIOReturnNoResources;
	if (!status && !client->attach(provider))status = kIOReturnNoResources;
	if (!status && !client->start(provider)) { client->detach(provider); status = kIOReturnNoResources; }
	if (status) {
		client->close();
		client->release();
		return status;
	}
	*handler = client;
	return kIOReturnSuccess;
}
