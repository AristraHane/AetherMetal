// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// No Metal calls. Compile the production allocation / publication sites with
// fake resource objects, real ARC and a recording lifetime matching Upkeep.
#import <Foundation/Foundation.h>
#include <array>
#include <bit>
#include <cassert>
#include <random>
#include <vector>

static unsigned alive, created;
static bool reject;
constexpr unsigned MTLResourceStorageModePrivate = 32;

@interface AdrenoBuffer : NSObject {
@public
    uint64_t _length;
    unsigned _id;
}
@end
@implementation AdrenoBuffer
- (instancetype)initWithDevice:(id)device length:(uint64_t)bytes options:(unsigned)options {
    assert(device && bytes && bytes <= (16u<<20) && options == MTLResourceStorageModePrivate);
    if (!(self=[super init])) return nil;
    if (reject) return nil;
    _length=bytes;
    _id=++created;
    ++alive;
    return self;
}
- (void)dealloc { if (_id) --alive; }
@end

@interface AdrenoTexture : NSObject { @public bool _copied; }
@end
@implementation AdrenoTexture @end
struct Attachment { AdrenoTexture *texture; };
struct Pass {
    std::array<Attachment,8> attachments;
    const Attachment &color(unsigned i) const { return attachments.at(i); }
};
struct Part {
    bool matters;
    std::vector<int> waits;
    bool commandsMatter() const { return matters; }
};
struct Upkeep {
    std::vector<AdrenoBuffer *> objects;
    void retain(AdrenoBuffer *buf) { objects.push_back(buf); }
};
struct Pipeline { uint8_t _usedColors,_writtenColors; };
@interface Owner : NSObject {
@public
    bool _failure;
}
@end
@implementation Owner
- (void)failWithoutMemoryFor:(NSString *)message { assert(message); _failure=true; }
@end

struct Input {
    uint8_t used=1, written=1, copied=0, missing=0;
    unsigned bytes=16384, layers=1;
    bool mapped=false, draw=false, waits=false, failure=false, ms=true;
};
@interface Encoder : NSObject {
@public
    Upkeep *_upkeep;
    Pass *_pass;
    Part *_part;
    Owner *_owner;
    id _device;
    bool _mappingEnabled;
    uint8_t _tileWrites;
    AdrenoBuffer *__unsafe_unretained _tileScratch;
}
@end
@implementation Encoder
- (void)record:(Pipeline *)pipeline bytes:(uint64_t)planeBytes scratch:(AdrenoBuffer *__strong &)scratch {
    const unsigned planes = std::popcount(pipeline->_usedColors);
    // ALLOCATION
}
- (unsigned)run:(Input)p {
    _mappingEnabled=p.mapped;
    _part->matters=p.draw;
    _part->waits.resize(p.waits);
    for (unsigned i=0; i<8; i++) {
        AdrenoTexture *t = (p.missing >> i) & 1 ? nil : [AdrenoTexture new];
        if(t) t->_copied = (p.copied >> i) & 1;
        _pass->attachments[i].texture=t;
    }
    Pipeline work={p.used,p.written}, *fitting=&work;
    AdrenoBuffer *scratch=nil;
    unsigned initial=0;
    for (unsigned i=0; i<p.layers && !_owner->_failure; ++i) {
        if (p.ms && p.used) {
            [self record:fitting bytes:p.bytes scratch:scratch];
            if (!_owner->_failure) {
                assert(scratch && scratch->_length>=uint64_t(p.bytes)*std::popcount(p.used));
                if (i) assert(scratch->_id==initial);
                initial=scratch->_id;
            }
        }
        if (p.failure) _owner->_failure=true;
    }
    // PUBLICATION
    return initial;
}
@end

static unsigned total, hit;
static void replay(const std::vector<Input> &steps, bool fail=false) {
    assert(!alive);
    Upkeep keep;
    Pass pass={};
    Part part={};
    Encoder *e=[Encoder new];
    e->_upkeep=&keep;
    e->_pass=&pass;
    e->_part=&part;
    e->_owner=[Owner new];
    e->_device=[NSObject new];
    assert(!e->_tileScratch && !e->_tileWrites);
    unsigned mask=0, previous=0, capacity=0;
    auto before=created;
    for (size_t i=0; i<steps.size(); ++i) {
        auto p=steps[i];
        unsigned common = mask & p.used;
        unsigned bytes = p.bytes*std::popcount(p.used);
        bool requested = p.ms && p.used && p.layers;
        bool expected = requested && previous && !p.draw && !p.mapped && !p.waits &&
                        bytes<=capacity && common && !((common & -common) & (p.copied | p.missing));
        unsigned count=created;
        reject = fail && i+1==steps.size();
        unsigned idnum=[e run:p];
        bool fails = reject && requested && !expected;
        assert(e->_owner->_failure == (fails || p.failure));
        if (fails || p.failure) {
            assert(!e->_tileScratch && !e->_tileWrites && i+1==steps.size());
            if(fails) assert(!idnum && created==count);
            break;
        }
        assert(created==count+unsigned(requested && !expected));
        if (!requested) assert(!idnum);
        else if (expected) { assert(idnum==previous && previous); ++hit; }
        else { assert(idnum!=previous && idnum); capacity=bytes; }
        previous=idnum;
        mask=requested ? p.written : 0;
        assert(e->_tileWrites==mask);
        ++total;
    }
    reject=false;
    assert(alive==created-before && keep.objects.size()==alive);
    e=nil;
    assert(alive==created-before);
    // Model Metal 4 moving the retained object list to a queue command buffer.
    Upkeep submitted;
    submitted.objects.swap(keep.objects);
    assert(alive==created-before);
    submitted.objects.clear();
    assert(!alive);
}

int main() {
    @autoreleasepool {
        const Input a{}, b{.used=2,.written=2}, read{.written=0};
        for (Input f : {a, b, read, Input{.copied=1}, Input{.missing=1}, Input{.draw=true}, Input{.waits=true},
                        Input{.mapped=true}, Input{.ms=false}, Input{.layers=0}, Input{.used=0,.written=0},
                        Input{.bytes=32768,.layers=3},Input{.bytes=8192,.layers=4}})
            replay({a,f,a});
        replay({a, {.failure=true}});
        replay({a,b},true);
        replay({a,a},true); // independent proof that a reuse does not allocate
        replay({read,a},true);
        replay({a,{.bytes=32768}}, true);
        replay({a},true);
        replay({{.used=0x85,.written=0x04,.bytes=5406720,.layers=3},
                {.used=0x44,.written=0x44,.bytes=32768,.layers=2}, a});
        std::mt19937 rng(317);
        for (unsigned i=0; i<1024; ++i) {
            std::vector<Input> steps;
            for (unsigned j=0; j<8; ++j) {
                Input p;
                p.used=rng()&255;
                p.written=p.used & rng();
                p.bytes=4096u << (rng()%10);
                p.layers=rng()%4;
                p.copied=rng()%8 ? 0 : rng();
                p.mapped=rng()%11==0;
                p.draw=rng()%9==0;
                p.waits=rng()%13==0;
                p.ms=rng()%6!=0;
                steps.push_back(p);
            }
            replay(steps);
        }
        printf("ARC selection PASS, %u successful steps, %u reused, %u allocated, live %u\n",total,hit,created,alive);
    }
}
