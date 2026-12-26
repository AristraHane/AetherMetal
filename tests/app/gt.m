// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <objc/message.h>
#import "gt.h"
#import <dlfcn.h>
#import <execinfo.h>
#import <fcntl.h>
#import <mach/mach_time.h>
#import <pthread.h>
#import <signal.h>
#import <sys/stat.h>
#import <unistd.h>
id<MTLDevice> gDev;
id<MTLCommandQueue> gQ;
BOOL gForce, gTry;
NSString *gRes;
static int gFd = 2;
int gt_copy = -1; // gt_copy: a file that gets the lines too

// Our Metal plug-in puts a pipe over fd 2 when it loads and passes on only the first 40 lines of a program: a copy taken before that is the log
// itself (as gltest264/sign.m).
void gt_log_open(void) {
    struct stat e, n;
    int c = -1;
#if TARGET_OS_IPHONE
    if (fstat(2, &e) || (!stat("/dev/null", &n) && S_ISCHR(e.st_mode) && e.st_rdev == n.st_rdev))
        c = open("/dev/console", O_WRONLY | O_NOCTTY);
#else
    (void)e;
    (void)n;
#endif
    if (c < 0)
        c = dup(2);
    if (c >= 0) {
        fcntl(c, F_SETFD, FD_CLOEXEC);
        gFd = c;
    }
}
void gt_log(const char *f, ...) {
    char b[700];
    va_list a;
    va_start(a, f);
    int n = snprintf(b, sizeof b, "GPUT ");
    n += vsnprintf(b + n, sizeof b - n - 1, f, a);
    va_end(a);
    if (n > (int)sizeof b - 2)
        n = sizeof b - 2;
    for (int i = 0; i < n; i++)
        if (b[i] < 32 || b[i] > 126)
            b[i] = b[i] == '\n' ? ' ' : '?';
    b[n++] = '\n';
    (void)!write(gFd, b, n);
    if (gt_copy >= 0)
        (void)!write(gt_copy, b, n);
    usleep(4000); // (the phone's console loses characters of lines that come too fast)
}
const char *gt_word(GTStatus s) { return s == GT_PASS ? "PASS" : s == GT_FAIL ? "FAIL" : "UNSUPPORTED"; }

void gt_fail(NSString *f, ...) {
    va_list a;
    va_start(a, f);
    NSString *s = [[NSString alloc] initWithFormat:f arguments:a];
    va_end(a);
    @throw [NSException exceptionWithName:@"GTFail" reason:s userInfo:nil];
}
void gt_skip(NSString *f, ...) {
    va_list a;
    va_start(a, f);
    NSString *s = [[NSString alloc] initWithFormat:f arguments:a];
    va_end(a);
    @throw [NSException exceptionWithName:@"GTSkip" reason:s userInfo:nil];
}
void gt_family(MTLGPUFamily f, NSString *what) {
    if (!gForce && !(gTry && f <= MTLGPUFamilyApple9) && ![gDev supportsFamily:f])
        gt_skip(@"%@: the device does not claim family %ld", what, (long)f);
}
void gt_can(id o, SEL s) {
    if (![o respondsToSelector:s])
        gt_skip(@"no method %@", NSStringFromSelector(s));
}

static NSMutableDictionary *gLibs;
id<MTLLibrary> gt_lib(NSString *name) {
    @synchronized(gLibs) {
        id<MTLLibrary> l = gLibs[name];
        if (l)
            return l;
        NSError *e = nil;
        l = [gDev newLibraryWithURL:[NSURL fileURLWithPath:F(@"%@/%@.metallib", gRes, name)] error:&e];
        NEED(l, @"library %@: %@", name, e.localizedDescription);
        return gLibs[name] = l;
    }
}
id<MTLFunction> gt_fn(NSString *lib, NSString *name) {
    id<MTLFunction> f = [gt_lib(lib) newFunctionWithName:name];
    NEED(f, @"no function %@.%@", lib, name);
    return f;
}
id<MTLComputePipelineState> gt_cps(NSString *lib, NSString *name) {
    NSError *e = nil;
    id<MTLComputePipelineState> p = [gDev newComputePipelineStateWithFunction:gt_fn(lib, name) error:&e];
    NEED(p, @"compute pipeline %@: %@", name, e.localizedDescription);
    return p;
}
MTLRenderPipelineDescriptor *gt_rpd(NSString *lib, NSString *vs, NSString *fs, MTLPixelFormat f) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.label = fs ?: vs;
    d.vertexFunction = gt_fn(lib, vs);
    if (fs)
        d.fragmentFunction = gt_fn(lib, fs);
    d.colorAttachments[0].pixelFormat = f;
    return d;
}
id<MTLRenderPipelineState> gt_rps(MTLRenderPipelineDescriptor *d) {
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [gDev newRenderPipelineStateWithDescriptor:d error:&e];
    NEED(p, @"render pipeline %@: %@", d.label, e.localizedDescription);
    return p;
}
id<MTLBuffer> gt_buf(const void *p, NSUInteger n) {
    id<MTLBuffer> b = p ? [gDev newBufferWithBytes:p length:n options:MTLResourceStorageModeShared]
                        : [gDev newBufferWithLength:n options:MTLResourceStorageModeShared];
    NEED(b, @"no buffer of %lu bytes", (unsigned long)n);
    if (!p)
        memset(b.contents, 0, n);
    return b;
}
id<MTLTexture> gt_target(MTLPixelFormat f, NSUInteger w, NSUInteger h, NSUInteger samples, MTLStorageMode m) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | (m == MTLStorageModeMemoryless ? 0 : MTLTextureUsageShaderRead);
    d.storageMode = m;
    if (samples > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = samples;
    }
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    NEED(t, @"no texture of format %lu, %lu samples", (unsigned long)f, (unsigned long)samples);
    return t;
}
MTLRenderPassDescriptor *gt_pass(id<MTLTexture> t, MTLClearColor c) {
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = t;
    p.colorAttachments[0].loadAction = MTLLoadActionClear;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    p.colorAttachments[0].clearColor = c;
    return p;
}
void gt_run(id<MTLCommandBuffer> b) {
    NEED(b, @"no command buffer");
    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    [b addCompletedHandler:^(id<MTLCommandBuffer> x) { dispatch_semaphore_signal(s); }];
    [b commit];
    if (dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) {
        gQ = [gDev newCommandQueue];
        gt_fail(@"the GPU did not finish in 10 s (status %lu)", (unsigned long)b.status);
    }
    NEED(b.status == MTLCommandBufferStatusCompleted, @"command buffer: %@",
         b.error.localizedDescription ?: F(@"status %lu", (unsigned long)b.status));
}
void gt_kernel(id<MTLComputePipelineState> p, NSArray *res, MTLSize threads, MTLSize group) {
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    NSUInteger nb = 0, nt = 0;
    [e setComputePipelineState:p];
    for (id r in res)
        if ([r conformsToProtocol:@protocol(MTLTexture)])
            [e setTexture:r atIndex:nt++];
        else
            [e setBuffer:r offset:0 atIndex:nb++];
    [e dispatchThreads:threads threadsPerThreadgroup:group];
    [e endEncoding];
    gt_run(b);
}
NSData *gt_read(id<MTLTexture> t, NSUInteger bpp) {
    NSUInteger row = (t.width * bpp + 255) & ~255ul;
    id<MTLBuffer> o = gt_buf(NULL, row * t.height);
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
    [e copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(t.width, t.height, 1)
                        toBuffer:o
               destinationOffset:0
          destinationBytesPerRow:row
        destinationBytesPerImage:row * t.height];
    [e endEncoding];
    gt_run(b);
    NSMutableData *d = [NSMutableData dataWithLength:t.width * t.height * bpp];
    for (NSUInteger y = 0; y < t.height; y++)
        memcpy((char *)d.mutableBytes + y * t.width * bpp, (char *)o.contents + y * row, t.width * bpp);
    return d;
}
void gt_px(NSData *d, int w, int x, int y, const float c[4], float tol, NSString *what) {
    const uint8_t *p = (const uint8_t *)d.bytes + (y * w + x) * 4;
    for (int i = 0; i < 4; i++) {
        float t = fminf(fmaxf(c[i], 0), 1) * 255;
        if (fabsf(p[i] - t) > tol + .5f)
            gt_fail(@"%@ at %d,%d: %d %d %d %d, not %.0f %.0f %.0f %.0f", what, x, y, p[0], p[1], p[2], p[3], c[0] * 255, c[1] * 255, c[2] * 255,
                    c[3] * 255);
    }
}
double gt_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }
double gt_gpu(id<MTLCommandBuffer> b) {
    double t = b.GPUEndTime - b.GPUStartTime;
    return t > 0 ? t : b.kernelEndTime - b.kernelStartTime;
}
static uint32_t gSeed = 1;
void gt_seed(uint32_t s) { gSeed = s; }
uint32_t gt_rand(void) {
    gSeed ^= gSeed << 13;
    gSeed ^= gSeed >> 17;
    return gSeed ^= gSeed << 5;
} // xorshift32
float gt_randf(void) { return (gt_rand() >> 8) / 16777216.f; }

// A test that aborts or reads bad memory: its thread is told, kept and never goes on; the runner goes to the next one.
static char gName[80];
static dispatch_semaphore_t gDone;
static int gSignal;
static BOOL gLive;
static void hit(int s, siginfo_t *i, void *u) {
    if (!gLive) {
        signal(s, SIG_DFL);
        raise(s);
        return;
    }
    void *f[12];
    int n = backtrace(f, 12);
    char b[600];
    int k = snprintf(b, sizeof b, "GPUT %s crash signal %d:", gName, s);
    for (int j = 2; j < n && k < 520; j++) {
        Dl_info d;
        if (dladdr(f[j], &d) && d.dli_fname) {
            const char *m = strrchr(d.dli_fname, '/');
            k += snprintf(b + k, sizeof b - k, " %.24s+%lx", m ? m + 1 : d.dli_fname, (long)f[j] - (long)d.dli_fbase);
        }
    }
    b[k++] = '\n';
    (void)!write(gFd, b, k);
    if (gt_copy >= 0)
        (void)!write(gt_copy, b, k);
    gSignal = s;
    gLive = NO;
    dispatch_semaphore_signal(gDone);
    for (;;)
        pause();
}
static void *body(void *a) {
    @autoreleasepool {
        ((__bridge_transfer void (^)(void))a)();
    }
    return NULL;
}
static void one(const GTest *t, GTReport each) {
    NSMutableString *v = [NSMutableString new];
    __block GTStatus r = GT_FAIL;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    gDone = done;
    gSignal = 0;
    strlcpy(gName, t->name, sizeof gName);
    double t0 = gt_now();
    void (^run)(void) = ^{
      @try {
          r = t->run(v);
      } @catch (NSException *x) {
          BOOL k = [x.name isEqual:@"GTSkip"];
          r = k ? GT_UNSUPPORTED : GT_FAIL;
          [v setString:k || [x.name isEqual:@"GTFail"] ? x.reason ?: @"?" : F(@"exception %@: %@", x.name, x.reason)];
      }
      dispatch_semaphore_signal(done);
    };
    pthread_attr_t a;
    pthread_t p;
    pthread_attr_init(&a);
    pthread_attr_setstacksize(&a, 8 << 20);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_attr_set_qos_class_np(&a, QOS_CLASS_USER_INITIATED, 0);
    gLive = YES;
    if (pthread_create(&p, &a, body, (__bridge_retained void *)[run copy])) {
        each(@(t->name), GT_FAIL, @"no thread");
        return;
    }
    int limit = t->limit ?: 60;
    BOOL late = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, limit * NSEC_PER_SEC)) != 0;
    gLive = NO;
    if (late) {
        gQ = [gDev newCommandQueue];
        each(@(t->name), GT_FAIL, F(@"not finished in %d s", limit));
        return;
    }
    if (gSignal) {
        gQ = [gDev newCommandQueue];
        each(@(t->name), GT_FAIL, F(@"ended by signal %d", gSignal));
        return;
    }
    double s = gt_now() - t0;
    if (s >= 1)
        SAY(@" (%.1f s)", s);
    each(@(t->name), r, v.length ? [v copy] : @"-");
}
static const GTest *const *tables(void) {
    static const GTest *k[8];
    k[0] = gt_info;
    k[1] = gt_core;
    k[2] = gt_render;
    k[3] = gt_new;
    k[4] = gt_formats;
    k[5] = gt_bench;
    k[6] = NULL;
    return k;
}
NSArray<NSString *> *gt_names(void) {
    NSMutableArray *a = [NSMutableArray new];
    for (const GTest *const *k = tables(); *k; k++)
        for (const GTest *t = *k; t->name; t++)
            [a addObject:@(t->name)];
    return a;
}
// A driver in the program's own folder (build.sh OUT turnip) instead of the one the system names.
@interface NSObject (Own)
- (id)initWithAcceleratorPort:(unsigned)port;
@end
static id<MTLDevice> own_device(void) {
    NSString *p = [NSBundle.mainBundle pathForResource:@"TurnipMetal" ofType:@"bundle"];
    if (!p)
        return nil;
    NSError *e = nil;
    NSBundle *b = [NSBundle bundleWithPath:p];
    if (![b loadAndReturnError:&e]) {
        gt_log("own driver: does not load: %s", e.description.UTF8String);
        return nil;
    }
    CFTypeRef (*match)(const char *) = dlsym(RTLD_DEFAULT, "IOServiceMatching");
    unsigned (*get)(unsigned, CFTypeRef) = dlsym(RTLD_DEFAULT, "IOServiceGetMatchingService");
    unsigned port = match && get ? get(0, match("HakiosGPU")) : 0;
    double t = gt_now();
    id<MTLDevice> d = (id)[[b.principalClass alloc] initWithAcceleratorPort:port];
    for (NSString *n in @[ @"initFeatureQueries", @"initLimits" ])
        if ([d respondsToSelector:NSSelectorFromString(n)])
            ((void (*)(id, SEL))objc_msgSend)(d, NSSelectorFromString(n)); // Metal does this for a system device
    gt_log("own driver: service %x, device %s in %.1f ms", port, d ? d.name.UTF8String : "none", (gt_now() - t) * 1e3);
    return d;
}
BOOL gt_start(NSString *res) {
    gRes = res;
    gLibs = [NSMutableDictionary new];
    gDev = own_device();
    // A comparison must fail visibly if its bundled driver could not be started.
    if (!gDev && NSBundle.mainBundle.infoDictionary[@"GTSubmissionVariant"])
        return NO;
    if (!gDev)
        gDev = MTLCreateSystemDefaultDevice();
    gQ = [gDev newCommandQueue];
    struct sigaction s = {.sa_sigaction = hit, .sa_flags = SA_SIGINFO};
    for (int i = 0; i < 5; i++)
        sigaction((int[]){SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGTRAP}[i], &s, NULL);
    return gDev && gQ;
}
void gt_go(NSArray<NSString *> *only, GTReport each, void (^step)(NSString *)) {
    for (const GTest *const *k = tables(); *k; k++)
        for (const GTest *t = *k; t->name; t++) {
            if (only) {
                BOOL in = NO;
                for (NSString *o in only)
                    in |= [@(t->name) hasPrefix:o];
                if (!in)
                    continue;
            }
            step(@(t->name));
            @autoreleasepool {
                one(t, each);
            }
        }
}
void gt_one(NSString *name, GTReport each) {
    for (const GTest *const *k = tables(); *k; k++)
        for (const GTest *t = *k; t->name; t++)
            if ([@(t->name) isEqual:name])
                @autoreleasepool {
                    one(t, each);
                }
}
