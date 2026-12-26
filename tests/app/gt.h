// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// GPU test: what every test file uses. One set of sources for the application on the phone (main_ios.m) and for the command line tool on this Mac
// (main_mac.m).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>
#include "shaders/shared.h"

typedef enum { GT_PASS, GT_FAIL, GT_UNSUPPORTED } GTStatus;
typedef struct {
    const char *name;
    GTStatus (*run)(NSMutableString *v);
    int limit;
} GTest; // limit: seconds, 0 = 60
#define T(f) static GTStatus f(NSMutableString *v)
#define F(...) [NSString stringWithFormat:__VA_ARGS__]
#define SAY(...) [v appendFormat:__VA_ARGS__]

extern id<MTLDevice> gDev;
extern id<MTLCommandQueue> gQ;
extern BOOL gForce,
    gTry; // gForce: do not ask the family first, try; gTry: the same for what a driver may have without its family (the app with a driver of its own)
extern NSString *gRes;                                                                    // the folder of the metallibs and clips
extern const GTest gt_info[], gt_core[], gt_render[], gt_new[], gt_formats[], gt_bench[]; // each ends with a nil name

// Ends the test: failed / not there. (NSExceptions, caught by the runner)
void gt_fail(NSString *f, ...) __attribute__((noreturn)) NS_FORMAT_FUNCTION(1, 2);
void gt_skip(NSString *f, ...) __attribute__((noreturn)) NS_FORMAT_FUNCTION(1, 2);
#define NEED(c, ...)                                                                                                                                 \
    do {                                                                                                                                             \
        if (!(c))                                                                                                                                    \
            gt_fail(__VA_ARGS__);                                                                                                                    \
    } while (0)
void gt_family(MTLGPUFamily f, NSString *what); // skips when the device does not claim it
void gt_can(id o, SEL s);                       // skips when the object has no such method

id<MTLLibrary> gt_lib(NSString *name); // NAME.metallib
id<MTLFunction> gt_fn(NSString *lib, NSString *name);
id<MTLComputePipelineState> gt_cps(NSString *lib, NSString *name);
MTLRenderPipelineDescriptor *gt_rpd(NSString *lib, NSString *vs, NSString *fs, MTLPixelFormat f);
id<MTLRenderPipelineState> gt_rps(MTLRenderPipelineDescriptor *d);
id<MTLBuffer> gt_buf(const void *p, NSUInteger n);                                                            // shared; zeroed when p is NULL
id<MTLTexture> gt_target(MTLPixelFormat f, NSUInteger w, NSUInteger h, NSUInteger samples, MTLStorageMode m); // render target, readable by shaders
MTLRenderPassDescriptor *gt_pass(id<MTLTexture> t, MTLClearColor c);
void gt_run(id<MTLCommandBuffer> b);                                                         // commits, waits 10 s at most, fails on an error
void gt_kernel(id<MTLComputePipelineState> p, NSArray *res, MTLSize threads, MTLSize group); // one dispatch: buffers and textures by their order each
NSData *gt_read(id<MTLTexture> t, NSUInteger bpp);                                           // level 0 by a blit into a buffer, rows packed
void gt_px(NSData *d, int w, int x, int y, const float want[4], float tol, NSString *what);  // RGBA8 pixel against floats
double gt_now(void);
double gt_gpu(id<MTLCommandBuffer> b); // its seconds on the GPU (or on the clock when the device does not say)
uint32_t gt_rand(void);
void gt_seed(uint32_t s);
float gt_randf(void);

// runner
void gt_log_open(void);                                                // first in main()
void gt_log(const char *f, ...) __attribute__((format(printf, 1, 2))); // "GPUT " + the line, one write, ASCII only
typedef void (^GTReport)(NSString *name, GTStatus s, NSString *value);
NSArray<NSString *> *gt_names(void);
BOOL gt_start(NSString *res);                                                       // the device; NO when there is none
void gt_go(NSArray<NSString *> *only, GTReport each, void (^step)(NSString *name)); // only: names or their beginnings; nil = all
void gt_one(NSString *name, GTReport each);
const char *gt_word(GTStatus s);
