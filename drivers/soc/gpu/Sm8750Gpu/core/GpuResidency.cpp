/* SPDX-License-Identifier: MIT */
/* GpuDevice's memory: what programs make and share, and when its pages are the GPU's. */
#include "GpuDevice.h"
#include <IOKit/IOLib.h>

namespace {
enum : uint32_t {IdleTicks=2};                         /* a surface unused for a whole tick */
#ifdef PANDORA                                          /* the surface's locks clean and invalidate */
constexpr GpuAccess kSharedPages={ArmSmmu4KRead|ArmSmmu4KWrite,false};
#else
constexpr GpuAccess kSharedPages={ArmSmmu4KRead|ArmSmmu4KWrite,true};
#endif
constexpr uint64_t pageUp(uint64_t bytes) {return (bytes+GpuPageSize-1)&~uint64_t(GpuPageSize-1);}
}

/* ---- buffers */

IOReturn GpuDevice::charge(uint64_t bytes,bool render_server)
{
    for(bool swept=false;;swept=true) {
        {
            GpuHeld held(lock_);
            if(wired_+bytes+keptFrom(render_server)<=config_.info.budget_bytes) {wired_+=bytes;return kIOReturnSuccess;}
        }
        if(swept)return kIOReturnNoResources;
        sweep();                                       /* what was closed a moment ago may be all that is missing */
    }
}
void GpuDevice::refund(uint64_t bytes)
{
    GpuHeld held(lock_);
    wired_-=bytes;
}
GpuBuffer *GpuDevice::newBuffer(GpuConnection *c)
{
    auto *b=new GpuBuffer;
    if(!b)return nullptr;
    b->owner=c;b->range.owner=c->id;
    GpuHeld held(lock_);
    ++c->references;
    return b;
}
IOReturn GpuDevice::back(GpuBuffer *b)
{
    IOReturn status=b->memory.wired()?kIOReturnSuccess:b->memory.wire();
#ifdef PANDORA
    if(!status && !b->access.cached)                   /* the kernel zeroed the pages through its cache */
        for(size_t i=0;i<b->memory.spanCount();++i)
            hakios_gpu_to_memory(reinterpret_cast<void *>(phystokv(b->memory.spans()[i].physical)),b->memory.spans()[i].bytes);
#endif
    if(!status && (status=config_.space->map(&b->range,b->memory,b->access)))b->memory.unwire();
    GpuHeld held(lock_);
    if(status)wired_-=b->memory.bytes();else b->owner->bytes+=b->memory.bytes();
    return status;
}
void GpuDevice::unback(GpuBuffer *b)
{
    config_.space->unmap(&b->range);
    b->memory.unwire();
    GpuHeld held(lock_);
    wired_-=b->memory.bytes();b->owner->bytes-=b->memory.bytes();
}
void GpuDevice::destroy(GpuBuffer *b)
{
    if(b->cpu)config_.services.unmap(b->cpu);
#ifdef GPU_SPARSE
    if(b->backing) {
        config_.space->release(&b->range);             /* unmaps it */
        GpuHeld held(lock_);
        if(!--b->backing->bindings && b->backing->closed)whenIdleLocked(b->backing);
    }
#endif
    if(b->range.mapped)unback(b);
    config_.space->release(&b->range);
    b->memory.release();
    {
        GpuHeld held(lock_);
        dropLocked(b->owner);
    }
    delete b;
}
IOReturn GpuDevice::createBo(GpuConnection *c,void *task,const GpuBoCreate &request,GpuBoCreated *out)
{
    *out={};
    if(request.source==GpuBoSurface)
        return request.bytes || request.flags || request.object>UINT32_MAX?kIOReturnBadArgument:
            importSurface(c,task,uint32_t(request.object),out);
    const bool made=request.source==GpuBoNew;
    const unsigned allowed=made?GpuBoCached|GpuBoNoCpu|GpuBoGpuReadOnly|GpuBoUnbacked:unsigned(GpuBoGpuReadOnly);
#ifdef GPU_SPARSE
    if(made && request.flags&GpuBoSparse)return createSparse(c,request,out);
#endif
    if(request.source>GpuBoPages || request.flags&~allowed || !request.bytes || request.bytes>GpuMemoryMaxBytes ||
        (made?request.object!=0:request.object%GpuPageSize || request.bytes%GpuPageSize))return kIOReturnBadArgument;
    if(lost())return kIOReturnNotResponding;
#ifdef PANDORA                                          /* the kernel's pages are 16 KiB */
    const uint64_t bytes=made?(request.bytes+PAGE_MASK)&~uint64_t(PAGE_MASK):pageUp(request.bytes);
    if(bytes>GpuMemoryMaxBytes)return kIOReturnBadArgument;
#else
    const uint64_t bytes=pageUp(request.bytes);
#endif
    const bool backed=!(request.flags&GpuBoUnbacked),cached=!made || request.flags&GpuBoCached;
    IOReturn status=backed?charge(bytes,c->render_server):kIOReturnSuccess;
    if(status)return status;
    GpuBuffer *b=newBuffer(c);
    if(!b)status=kIOReturnNoMemory;
    else {
        b->made=made;
        b->access={ArmSmmu4KRead|(request.flags&GpuBoGpuReadOnly?0u:unsigned(ArmSmmu4KWrite)),cached};
        status=made?b->memory.create(bytes,config_.output_bits,cached):b->memory.importTask(task,request.object,bytes,config_.output_bits);
        if(!status)status=config_.space->reserve(&b->range,bytes,c->render_server?0:RenderAddresses);
    }
    if(status) {
        if(backed)refund(bytes);
    } else if(!backed)b->wanted=b->applied=GpuPurge::Empty;
    else status=back(b);
    if(!status && made && !(request.flags&GpuBoNoCpu) &&
        !(b->cpu=config_.services.map(b->memory.descriptor(),task,cached,&out->cpu)))status=kIOReturnNoMemory;
    if(!status) {
        GpuHeld held(lock_);
        out->iova=b->range.iova;out->bytes=bytes;
        /* Last: a program that guesses the handle may close it from here on. */
        out->handle=c->closed?0:addHandleLocked(c,GpuHandleEntry::Buffer,b);
        if(!out->handle)status=kIOReturnNoResources;
    }
    if(status) {
        if(b)destroy(b);
        bury();
        *out={};
    }
    return status;
}
#ifdef GPU_SPARSE
IOReturn GpuDevice::createSparse(GpuConnection *c,const GpuBoCreate &request,GpuBoCreated *out)
{
    const uint64_t bytes=pageUp(request.bytes);
    if(!(config_.info.flags&GpuInfoSparse) || request.flags!=(GpuBoSparse|GpuBoNoCpu) || !bytes || request.bytes>GpuMemoryMaxBytes)
        return kIOReturnBadArgument;
    GpuBuffer *b=newBuffer(c);
    if(!b)return kIOReturnNoMemory;
    IOReturn status=kIOReturnBadArgument;
    {
        GpuHeld held(lock_);
        GpuHandleEntry *e=entryLocked(c,request.object,1u<<GpuHandleEntry::Buffer);
        GpuBuffer *memory=e?e->buffer:nullptr;
        if(memory && memory->made && !memory->backing && memory->wanted==GpuPurge::Keep && memory->applied==GpuPurge::Keep) {
            b->backing=memory;++memory->bindings;
            status=kIOReturnSuccess;
        }
    }
    b->access={ArmSmmu4KRead|ArmSmmu4KWrite,false};
    if(!status)status=config_.space->reserve(&b->range,bytes,c->render_server?0:RenderAddresses);
    if(!status)status=config_.space->mapNothing(&b->range);
    if(!status) {
        GpuHeld held(lock_);
        out->iova=b->range.iova;out->bytes=bytes;
        out->handle=c->closed?0:addHandleLocked(c,GpuHandleEntry::Buffer,b);
        if(!out->handle)status=kIOReturnNoResources;
    }
    if(status) {
        {
            GpuHeld pages(pages_);                     /* the sweeper may be about to look at its memory's bindings */
            destroy(b);
        }
        bury();
        *out={};
    }
    return status;
}
IOReturn GpuDevice::bindBo(GpuConnection *c,const void *input,size_t bytes)
{
    const auto *request=static_cast<const GpuBoBind *>(input);
    if(bytes<sizeof *request || request->zero || request->count!=(bytes-sizeof *request)/sizeof(GpuBinding) ||
        (bytes-sizeof *request)%sizeof(GpuBinding))return kIOReturnBadArgument;
    GpuHeld pages(pages_);                             /* no buffer goes away */
    GpuBuffer *b;
    {
        GpuHeld held(lock_);
        GpuHandleEntry *e=entryLocked(c,request->handle,1u<<GpuHandleEntry::Buffer);
        b=e?e->buffer:nullptr;
    }
    if(!b || !b->backing)return kIOReturnBadArgument;
    return config_.space->bind(&b->range,b->backing->memory,b->backing->access,reinterpret_cast<const GpuBinding *>(request+1),request->count);
}
#endif
void GpuDevice::whenIdleLocked(GpuBuffer *b)
{
    GpuConnection *c=b->owner;
    b->after=c->submitted;
    if(b->queued)return;
    b->queued=true;b->next=nullptr;
    *c->idle_last=b;c->idle_last=&b->next;
}
IOReturn GpuDevice::setBoState(GpuConnection *c,const GpuBoState &request,uint32_t *before)
{
    if(request.zero || request.state>GpuBoEmpty)return kIOReturnBadArgument;
    const auto state=GpuPurge(request.state);
    const auto buffer=[&] {
        GpuHandleEntry *e=entryLocked(c,request.handle,1u<<GpuHandleEntry::Buffer);
        return e && e->buffer->made?e->buffer:nullptr;
    };
    uint64_t missing=0,charged=0;                      /* charge() may need pages_ itself */
    IOReturn status;
    do {
        if(missing && (status=charge(missing,c->render_server)))return status;
        charged=missing;missing=0;status=kIOReturnSuccess;
        GpuHeld pages(pages_);                         /* no buffer goes away and no state is applied meanwhile */
        GpuBuffer *b;
        {
            GpuHeld held(lock_);
            b=buffer();
            if(!b)status=kIOReturnBadArgument;
#ifdef GPU_SPARSE
            else if(b->backing || b->bindings) {*before=GpuBoKeep;b=nullptr;}
#endif
            else if(state==GpuPurge::Keep && b->applied!=GpuPurge::Keep && !charged)missing=b->memory.bytes();
            else {
                *before=uint32_t(b->wanted);
                b->wanted=state;
                if(state!=GpuPurge::Keep && b->applied==GpuPurge::Keep)whenIdleLocked(b);
            }
        }
        if(missing || !b || b->applied==GpuPurge::Keep)continue;
        if(b->memory.purge(state)==GpuPurge::Empty)*before=GpuBoEmpty;
        if(state!=GpuPurge::Keep)b->applied=state;
        else {
            status=back(b);
            charged=0;
            if(status) {b->memory.purge(b->applied);b->wanted=b->applied;}
            else b->applied=GpuPurge::Keep;
        }
    } while(missing);
    if(charged)refund(charged);
    a830CallEnter(sweeper_);
    return status;
}

/* ---- surfaces */

IOReturn GpuDevice::importSurface(GpuConnection *c,void *task,uint32_t id,GpuBoCreated *out)
{
    const GpuServices &services=config_.services;
    void *surface=nullptr;
    IOMemoryDescriptor *memory=nullptr;
    uint64_t offset=0,bytes=0;
    if(!services.surface(task,id,&surface,&memory,&offset,&bytes))return kIOReturnNotFound;
    void *const watch=services.surface_watch(surface);  /* the surface's own for this device, however often it is imported */
    if(!watch) {services.surface_done(surface,nullptr);return kIOReturnNoMemory;}
    const uint64_t into=offset%GpuPageSize;
    IOReturn status=kIOReturnSuccess;
    {
        GpuHeld held(lock_);
        GpuSurface *s=surfaces_;
        while(s && s->surface!=surface)s=s->next;
        if(!s && !(s=new GpuSurface))status=kIOReturnNoMemory;
        if(!status && !s->surface) {
            status=s->memory.import(memory,offset-into,pageUp(into+bytes),config_.output_bits);
#ifdef PANDORA                                          /* texture fetches go a little past the last row */
            s->range.tail=65536;
#endif
            if(!status)status=config_.space->reserve(&s->range,s->memory.bytes(),c->render_server?0:RenderAddresses);
            if(status) {s->memory.release();delete s;}
            else {s->surface=surface;s->watch=watch;surface=nullptr;s->next=surfaces_;surfaces_=s;}
        }
        if(!status) {
            ++s->handles;
            askLocked(s,c->render_server);             /* it is about to be used */
            out->handle=c->closed?0:addHandleLocked(c,GpuHandleEntry::Surface,s);
            out->iova=s->range.iova+into;out->bytes=bytes;
            if(!out->handle) {--s->handles;status=kIOReturnNoResources;}
        }
    }
    if(surface)services.surface_done(surface,watch);
    if(status)a830CallEnter(sweeper_);
    return status;
}
/* worker_ is their thread: wiring a large surface takes milliseconds, most of them for zeroing its pages. */
void GpuDevice::askLocked(GpuSurface *s,bool render_server)
{
    if(s->pages==GpuSurfacePages::Wired)return;
    s->for_render_server|=render_server;
    if(s->pages!=GpuSurfacePages::Cold)return;
    s->pages=GpuSurfacePages::Asked;++s->jobs;
    s->asked=a830Now();
    s->next_asked=nullptr;
    *asked_last_=s;asked_last_=&s->next_asked;
    a830CallEnter(worker_);
}
void GpuDevice::work()
{
    for(;;) {
        GpuSurface *s;
        bool render_server;
        {
            GpuHeld held(lock_);
            if(!(s=asked_))break;
            if(!(asked_=s->next_asked))asked_last_=&asked_;
            render_server=s->for_render_server;
        }
        IOReturn status=charge(s->memory.bytes(),render_server);
        if(!status && (status=pin(s)))refund(s->memory.bytes());
        {
            GpuHeld held(lock_);
            s->pages=status?GpuSurfacePages::Cold:GpuSurfacePages::Wired;
            s->for_render_server=false;
            if(!status)surface_bytes_+=s->memory.bytes();
            unsigned lost=0;
            scheduler_.eachPending([&](GpuJob *job) {
                for(unsigned i=0;i<job->surfaces;++i)if(job->surface()[i]==s) {
                    --job->cold;
                    if(status) {lost+=!job->skipped;job->skipped=true;}
                }
            });
            if(lost) {
                char line[96];
                snprintf(line,sizeof line,"a surface's pages cannot be the GPU's (%#x): skipped %u jobs",unsigned(status),lost);
                config_.services.log(line);
            }
            const auto took=uint32_t(a830AbsToNs(a830Now()-s->asked)/1000);
            if(arrivals_.add(took))arrivals_.longest=took;
            if(!--s->jobs)s->idle_since=ticks_;
        }
        drive();
    }
    drive();
}
IOReturn GpuDevice::pin(GpuSurface *s)
{
    IOReturn status=s->memory.wire();
    if(!status && (status=config_.space->map(&s->range,s->memory,kSharedPages)))s->memory.unwire();
    return status;
}
void GpuDevice::unpin(GpuSurface *s)
{
    config_.space->unmap(&s->range);
    s->memory.unwire();
    s->memory.settlePurge();
    GpuHeld held(lock_);
    wired_-=s->memory.bytes();surface_bytes_-=s->memory.bytes();
}
void GpuDevice::destroy(GpuSurface *s)
{
    if(s->range.mapped)unpin(s);
    config_.space->release(&s->range);
    s->memory.release();
    if(s->written.timeline)s->written.timeline->release();
    config_.services.surface_done(s->surface,s->watch);
    delete s;
}
IOReturn GpuDevice::waitMoment(const GpuMoment &moment,uint64_t deadline,GpuRun *run)
{
    const IOReturn status=sleep(&moment.timeline->waiting,nullptr,deadline,[&] {return moment.timeline->reached()>=moment.value;});
    GpuRun last;
    if(!status && scheduler_.ran(moment,&last) && last.done>run->done)*run=last;
    return status;
}
#ifdef GPU_SWAP_EVENTS
bool GpuDevice::reaches(GpuTimeline *event,uint64_t value,uint64_t deadline)
{
    return sleep(&event->waiting,nullptr,deadline,[&] {return event->reached()>=value;})==kIOReturnSuccess;
}
#endif
IOReturn GpuDevice::waitSurface(const void *surface,uint64_t deadline,GpuRun *run)
{
    GpuMoment written;
    {
        GpuHeld held(lock_);
        const GpuSurface *s=surfaces_;
        while(s && s->surface!=surface && s->watch!=surface)s=s->next;
        if(!s || !s->written.timeline)return kIOReturnSuccess;
        written=s->written;written.timeline->retain();
    }
    const IOReturn status=waitMoment(written,deadline,run);
    written.timeline->release();
    return status;
}

/* ---- giving back */

/* One buffer or surface; false when nothing is left. A program that waits for pages_ gets its turn in between. */
bool GpuDevice::giveBack()
{
    GpuHeld pages(pages_);
    GpuBuffer *b=nullptr;
    GpuSurface *gone=nullptr,*cold=nullptr;
    {
        GpuHeld held(lock_);
        for(GpuConnection *c=connections_;c && !b;c=c->next)if(c->idle && c->idle->after<=doneUpTo(c)) {
            b=c->idle;
            c->idle=b->next;
            if(!c->idle)c->idle_last=&c->idle;
            b->queued=false;
        }
        if(!b)for(GpuSurface **at=&surfaces_;*at;at=&(*at)->next) {
            GpuSurface *s=*at;
            if(s->jobs)continue;
            if(!s->handles) {gone=s;*at=s->next;break;}
            if(s->pages==GpuSurfacePages::Wired && ticks_-s->idle_since>=IdleTicks) {cold=s;s->pages=GpuSurfacePages::Leaving;s->jobs=1;break;}
        }
    }
    if(b) {
#ifdef GPU_SPARSE
        if(b->closed && __atomic_load_n(&b->bindings,__ATOMIC_ACQUIRE)) {}         /* the last of them queues it again */
        else
#endif
        if(b->closed)destroy(b);
        else if(b->wanted!=GpuPurge::Keep && b->applied==GpuPurge::Keep) {unback(b);b->memory.purge(b->wanted);b->applied=b->wanted;}
    } else if(gone)destroy(gone);
    else if(cold) {
        unpin(cold);
        GpuHeld held(lock_);
        cold->pages=GpuSurfacePages::Cold;
        if(--cold->jobs)askLocked(cold,false);         /* a job came meanwhile */
        else cold->idle_since=ticks_;
    }
    return b || gone || cold;
}
void GpuDevice::sweep()
{
    while(giveBack()) {}
    bury();
}
void GpuDevice::tick()
{
    if(!started_)return;
    __atomic_fetch_add(&ticks_,1,__ATOMIC_RELAXED);
    a830CallEnter(sweeper_);
}
void GpuDevice::sweepCall(void *self,void *)
{
    auto *device=static_cast<GpuDevice *>(self);
    if(device->scheduler_.complete())device->retired();
    device->sweep();
}
