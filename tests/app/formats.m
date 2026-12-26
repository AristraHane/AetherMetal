// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Pixel formats against formats.bin: 64 blocks of random bits in each and what Apple's own Metal (this Mac's GPU) reads out of them, texel by texel.
// "metaltests --gold FILE" makes the file.
#import "gt.h"
#import <IOSurface/IOSurfaceRef.h>
enum { B = 8 }; // 8 x 8 blocks
typedef struct {
    const char *name;
    int pf, bytes, bw, bh;
    char kind;
    float tol;
    const char *lack;
} Fmt; // kind: f u i; tol: absolute (or 1% when that is more); lack: the answer that may excuse it
#define FM(n, b, k, t) {#n, MTLPixelFormat##n, b, 1, 1, k, t}
#define FB(n, b, w, h, t, l) {#n, MTLPixelFormat##n, b, w, h, 'f', t, l}
static const Fmt kPlain[] = {FM(A8Unorm, 1, 'f', .002f),
                             FM(R8Unorm, 1, 'f', .002f),
                             FM(R8Snorm, 1, 'f', .004f),
                             FM(RG8Unorm, 2, 'f', .002f),
                             FM(RG8Snorm, 2, 'f', .004f),
                             FM(RGBA8Unorm, 4, 'f', .002f),
                             FM(RGBA8Unorm_sRGB, 4, 'f', .002f),
                             FM(RGBA8Snorm, 4, 'f', .004f),
                             FM(BGRA8Unorm, 4, 'f', .002f),
                             FM(BGRA8Unorm_sRGB, 4, 'f', .002f),
                             FM(R16Unorm, 2, 'f', 2e-5f),
                             FM(R16Snorm, 2, 'f', 4e-5f),
                             FM(RG16Unorm, 4, 'f', 2e-5f),
                             FM(RG16Snorm, 4, 'f', 4e-5f),
                             FM(RGBA16Unorm, 8, 'f', 2e-5f),
                             FM(RGBA16Snorm, 8, 'f', 4e-5f),
                             FM(B5G6R5Unorm, 2, 'f', .005f),
                             FM(A1BGR5Unorm, 2, 'f', .005f),
                             FM(ABGR4Unorm, 2, 'f', .005f),
                             FM(BGR5A1Unorm, 2, 'f', .005f),
                             FM(RGB10A2Unorm, 4, 'f', .0006f),
                             FM(BGR10A2Unorm, 4, 'f', .0006f),
                             FM(BGR10_XR, 4, 'f', .002f),
                             FM(BGR10_XR_sRGB, 4, 'f', .004f),
                             FM(BGRA10_XR, 8, 'f', .002f),
                             FM(BGRA10_XR_sRGB, 8, 'f', .004f),
                             FM(R16Float, 2, 'f', 1e-4f),
                             FM(RG16Float, 4, 'f', 1e-4f),
                             FM(RGBA16Float, 8, 'f', 1e-4f),
                             FM(R32Float, 4, 'f', 0),
                             FM(RG32Float, 8, 'f', 0),
                             FM(RGBA32Float, 16, 'f', 0),
                             FM(RG11B10Float, 4, 'f', 1e-4f),
                             FM(RGB9E5Float, 4, 'f', 1e-4f),
                             FM(R8Uint, 1, 'u', 0),
                             FM(RGBA8Uint, 4, 'u', 0),
                             FM(R16Uint, 2, 'u', 0),
                             FM(RGBA16Uint, 8, 'u', 0),
                             FM(R32Uint, 4, 'u', 0),
                             FM(RGBA32Uint, 16, 'u', 0),
                             FM(RGB10A2Uint, 4, 'u', 0),
                             FM(RGBA8Sint, 4, 'i', 0),
                             FM(RG16Sint, 4, 'i', 0),
                             FM(R32Sint, 4, 'i', 0),
                             {0}};
static const Fmt kBC[] = {FB(BC1_RGBA, 8, 4, 4, .016f, 0),       FB(BC1_RGBA_sRGB, 8, 4, 4, .02f, 0),        FB(BC2_RGBA, 16, 4, 4, .016f, 0),
                          FB(BC3_RGBA, 16, 4, 4, .016f, 0),      FB(BC4_RUnorm, 8, 4, 4, .01f, 0),           FB(BC4_RSnorm, 8, 4, 4, .015f, 0),
                          FB(BC5_RGUnorm, 16, 4, 4, .01f, 0),    FB(BC6H_RGBFloat, 16, 4, 4, .001f, 0),      FB(BC6H_RGBUfloat, 16, 4, 4, .001f, 0),
                          FB(BC7_RGBAUnorm, 16, 4, 4, .003f, 0), FB(BC7_RGBAUnorm_sRGB, 16, 4, 4, .004f, 0), {0}};
static const Fmt kETC[] = {FB(ETC2_RGB8, 8, 4, 4, .003f, 0),      FB(ETC2_RGB8_sRGB, 8, 4, 4, .004f, 0),
                           FB(ETC2_RGB8A1, 8, 4, 4, .003f, 0),    FB(EAC_RGBA8, 16, 4, 4, .003f, 0),
                           FB(EAC_R11Unorm, 8, 4, 4, .001f, 0),   FB(EAC_R11Snorm, 8, 4, 4, .002f, 0),
                           FB(EAC_RG11Unorm, 16, 4, 4, .001f, 0), {0}};
static const Fmt kASTC[] = {FB(ASTC_4x4_LDR, 16, 4, 4, .006f, 0),     FB(ASTC_4x4_sRGB, 16, 4, 4, .008f, 0),    FB(ASTC_5x5_LDR, 16, 5, 5, .006f, 0),
                            FB(ASTC_6x6_LDR, 16, 6, 6, .006f, 0),     FB(ASTC_8x5_LDR, 16, 8, 5, .006f, 0),     FB(ASTC_8x8_LDR, 16, 8, 8, .006f, 0),
                            FB(ASTC_10x10_LDR, 16, 10, 10, .006f, 0), FB(ASTC_12x12_LDR, 16, 12, 12, .006f, 0), {0}};
static const Fmt kHDR[] = {FB(ASTC_4x4_HDR, 16, 4, 4, .01f, 0), FB(ASTC_6x6_HDR, 16, 6, 6, .01f, 0), FB(ASTC_8x8_HDR, 16, 8, 8, .01f, 0), {0}};
static const Fmt *const kAll[] = {kPlain, kBC, kETC, kASTC, kHDR, NULL};
// Colour attachments of the Apple families (Metal feature set tables); a constant colour is drawn and read by a shader
static const Fmt kDraw[] = {FM(R8Unorm, 1, 'f', .003f),
                            FM(R8Snorm, 1, 'f', .005f),
                            FM(RG8Unorm, 2, 'f', .003f),
                            FM(RGBA8Unorm, 4, 'f', .003f),
                            FM(RGBA8Unorm_sRGB, 4, 'f', .004f),
                            FM(RGBA8Snorm, 4, 'f', .005f),
                            FM(BGRA8Unorm, 4, 'f', .003f),
                            FM(BGRA8Unorm_sRGB, 4, 'f', .004f),
                            FM(R16Unorm, 2, 'f', 1e-4f),
                            FM(RGBA16Unorm, 8, 'f', 1e-4f),
                            FM(RGBA16Snorm, 8, 'f', 1e-4f),
                            FM(B5G6R5Unorm, 2, 'f', .02f),
                            FM(A1BGR5Unorm, 2, 'f', .02f),
                            FM(ABGR4Unorm, 2, 'f', .068f),
                            FM(BGR5A1Unorm, 2, 'f', .02f),
                            FM(RGB10A2Unorm, 4, 'f', .001f),
                            FM(BGR10A2Unorm, 4, 'f', .001f),
                            FM(BGR10_XR, 4, 'f', .003f),
                            FM(BGR10_XR_sRGB, 4, 'f', .005f),
                            FM(BGRA10_XR, 8, 'f', .003f),
                            FM(BGRA10_XR_sRGB, 8, 'f', .005f),
                            FM(R16Float, 2, 'f', .001f),
                            FM(RG16Float, 4, 'f', .001f),
                            FM(RGBA16Float, 8, 'f', .001f),
                            FM(R32Float, 4, 'f', 1e-6f),
                            FM(RG32Float, 8, 'f', 1e-6f),
                            FM(RGBA32Float, 16, 'f', 1e-6f),
                            FM(RG11B10Float, 4, 'f', .01f),
                            FM(RGB9E5Float, 4, 'f', .005f),
                            FM(R8Uint, 1, 'u', 0),
                            FM(RGBA8Uint, 4, 'u', 0),
                            FM(RGBA16Uint, 8, 'u', 0),
                            FM(R32Uint, 4, 'u', 0),
                            FM(RGB10A2Uint, 4, 'u', 0),
                            FM(RGBA8Sint, 4, 'i', 0),
                            FM(RGBA16Sint, 8, 'i', 0),
                            FM(R32Sint, 4, 'i', 0),
                            {0}};
static const Fmt kWrite[] = {
    FM(R8Unorm, 1, 'f', .003f),         FM(RG8Unorm, 2, 'f', .003f),    FM(RGBA8Unorm, 4, 'f', .003f),   FM(BGRA8Unorm, 4, 'f', .003f),
    FM(RGBA8Unorm_sRGB, 4, 'f', .004f), FM(RGBA8Snorm, 4, 'f', .005f),  FM(RGBA16Unorm, 8, 'f', 1e-4f),  FM(RGB10A2Unorm, 4, 'f', .001f),
    FM(BGR10A2Unorm, 4, 'f', .001f),    FM(RG11B10Float, 4, 'f', .01f), FM(RGB9E5Float, 4, 'f', .005f),  FM(R16Float, 2, 'f', .001f),
    FM(RGBA16Float, 8, 'f', .001f),     FM(R32Float, 4, 'f', 1e-6f),    FM(RGBA32Float, 16, 'f', 1e-6f), {0}};

static NSData *decode(const Fmt *f, const void *bits, int n) { // N x N blocks -> 4 words a texel
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)f->pf
                                                                                 width:n * f->bw
                                                                                height:n * f->bh
                                                                             mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    if (!t)
        return nil;
    [t replaceRegion:MTLRegionMake2D(0, 0, t.width, t.height) mipmapLevel:0 withBytes:bits bytesPerRow:n * f->bytes];
    id<MTLBuffer> o = gt_buf(NULL, t.width * t.height * 16);
    gt_kernel(gt_cps(@"format", f->kind == 'f'   ? @"readf"
                                : f->kind == 'u' ? @"readu"
                                                 : @"readi"),
              @[ t, o ], MTLSizeMake(t.width, t.height, 1), MTLSizeMake(8, 8, 1));
    return [NSData dataWithBytes:o.contents length:o.length];
}
static NSData *made(const Fmt *f, int way) { // way 0: drawn, 1: written by a kernel; 8 x 8 texels, the one at 3,5 is kept
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)f->pf width:8 height:8 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | (way ? MTLTextureUsageShaderWrite : MTLTextureUsageRenderTarget);
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    if (!t)
        return nil;
    float c[4] = {.3f, .55f, .8f, 1};
    id<MTLCommandBuffer> b = [gQ commandBuffer];
    if (way) {
        id<MTLComputePipelineState> k = gt_cps(@"format", @"writef");
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
        [e setComputePipelineState:k];
        [e setTexture:t atIndex:0];
        [e setBytes:c length:16 atIndex:0];
        [e dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
    } else {
        id<MTLRenderPipelineState> k = gt_rps(gt_rpd(@"format", @"vs_all",
                                                     f->kind == 'f'   ? @"fs_f"
                                                     : f->kind == 'u' ? @"fs_u"
                                                                      : @"fs_i",
                                                     (MTLPixelFormat)f->pf));
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, MTLClearColorMake(0, 0, 0, 0))];
        [e setRenderPipelineState:k];
        [e setFragmentBytes:c length:16 atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    }
    gt_run(b);
    id<MTLBuffer> o = gt_buf(NULL, 1024);
    gt_kernel(gt_cps(@"format", f->kind == 'f'   ? @"readf"
                                : f->kind == 'u' ? @"readu"
                                                 : @"readi"),
              @[ t, o ], MTLSizeMake(8, 8, 1), MTLSizeMake(8, 8, 1));
    return [NSData dataWithBytes:(char *)o.contents + (5 * 8 + 3) * 16 length:16];
}
static void bits(const Fmt *f, uint8_t *p, int n) { // random, without the bit patterns no decoder promises anything about
    for (int i = 0; i < n * f->bytes; i++)
        p[i] = gt_rand() >> 11;
    for (int i = 0; i < n; i++, p += f->bytes)
        switch (f->pf) {
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatRGBA16Float:
            for (int k = 1; k < f->bytes; k += 2)
                p[k] &= 0xbf;
            break;
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRGBA32Float:
            for (int k = 0; k < f->bytes; k += 4) {
                float x = gt_randf() * 4 - 2;
                memcpy(p + k, &x, 4);
            }
            break;
        case MTLPixelFormatRG11B10Float:
            *(uint32_t *)p &= ~(1u << 10 | 1u << 21 | 1u << 31);
            break;
        case MTLPixelFormatBC6H_RGBFloat:
        case MTLPixelFormatBC6H_RGBUfloat:
            if ((p[0] & 0x13) == 0x13)
                p[0] &= ~1;
            break;
        case MTLPixelFormatBC7_RGBAUnorm:
        case MTLPixelFormatBC7_RGBAUnorm_sRGB:
            if (!p[0])
                p[0] = 1 << (i % 8);
            break;
        case MTLPixelFormatBGRA10_XR:
        case MTLPixelFormatBGRA10_XR_sRGB:
            for (int k = 0; k < 8; k += 2)
                p[k] &= 0xc0;
            break; // (the six low bits are padding)
        default:
            break;
        }
}
NSData *gt_gold(void) { // name, bits, texels of every format, one after the other
    NSMutableData *g = [NSMutableData new];
    for (const Fmt *const *k = kAll; *k; k++)
        for (const Fmt *f = *k; f->name; f++) {
            gt_seed(f->pf * 7919 + 1);
            uint8_t *p = malloc(B * B * f->bytes);
            if (*k == kASTC || *k == kHDR) {
                int have = 0, tries = 0;
                while (have < B * B && tries++ < 400) {
                    uint8_t c[256 * 16];
                    bits(f, c, 256);
                    NSData *d = decode(f, c, 16);
                    const float *t = d.bytes;
                    for (int i = 0; i < 256 && have < B * B; i++) {
                        int bad = 0;
                        for (int y = 0; y < f->bh; y++)
                            for (int x = 0; x < f->bw; x++) {
                                const float *q = t + ((i / 16 * f->bh + y) * 16 * f->bw + i % 16 * f->bw + x) * 4;
                                bad += (q[0] == 1 && q[1] == 0 && q[2] == 1 && q[3] == 1) || isnan(q[0]);
                            }
                        if (!bad) {
                            memcpy(p + have++ * 16, c + i * 16, 16);
                        }
                    }
                }
                NEED(have == B * B, @"%s: only %d legal blocks", f->name, have);
            } // (an illegal block is Apple's magenta)
            else
                bits(f, p, B * B);
            NSData *d = decode(f, p, B);
            NEED(d, @"%s: not on this Mac", f->name);
            char n[32] = {0};
            strlcpy(n, f->name, 32);
            [g appendBytes:n length:32];
            [g appendBytes:p length:B * B * f->bytes];
            [g appendData:d];
            free(p);
        }
    for (int w = 0; w < 2; w++)
        for (const Fmt *f = w ? kWrite : kDraw; f->name; f++) {
            NSData *d = made(f, w);
            NEED(d, @"%s: not on this Mac", f->name);
            char n[32] = {0};
            strlcpy(n, f->name, 32);
            n[31] = w + 1;
            [g appendBytes:n length:32];
            [g appendData:d];
        }
    return g;
}
static const uint8_t *find(const Fmt *f, int mark, NSData **keep) { // in formats.bin
    static NSData *g;
    @synchronized(@"gold") {
        if (!g)
            g = [NSData dataWithContentsOfFile:F(@"%@/formats.bin", gRes)];
    }
    NEED(g.length, @"no formats.bin");
    *keep = g;
    const uint8_t *p = g.bytes, *e = p + g.length;
    for (const Fmt *const *k = kAll; *k; k++)
        for (const Fmt *q = *k; q->name; q++) {
            if (q == f && !mark)
                return p + 32;
            p += 32 + B * B * (q->bytes + q->bw * q->bh * 16);
        }
    for (int w = 0; w < 2; w++)
        for (const Fmt *q = w ? kWrite : kDraw; q->name; q++) {
            if (q == f && mark == w + 1)
                return p + 32;
            p += 48;
        }
    NEED(p <= e, @"formats.bin is of another version");
    return NULL;
}
static NSString *differ(const Fmt *f, const void *got, const void *want, int texels) { // nil when right
    int bad = 0, at = -1;
    double worst = 0;
    for (int i = 0; i < texels * 4; i++) {
        if (f->kind != 'f') {
            if (((uint32_t *)got)[i] != ((uint32_t *)want)[i]) {
                if (!bad++)
                    at = i;
            }
            continue;
        }
        float g = ((float *)got)[i], w = ((float *)want)[i];
        if (isnan(g) && isnan(w))
            continue;
        double d = fabs(g - w), t = MAX(f->tol, .01 * fabs(w));
        if (!(d <= t) && g != w) {
            bad++;
            if (!(d <= worst)) {
                worst = d;
                at = i;
            }
        }
    }
    if (!bad)
        return nil;
    return f->kind == 'f' ? F(@"%d%% wrong, %.3g not %.3g", MAX(1, bad * 100 / (texels * 4)), ((float *)got)[at], ((float *)want)[at])
                          : F(@"%d%% wrong, %d not %d", MAX(1, bad * 100 / (texels * 4)), ((int *)got)[at], ((int *)want)[at]);
}
static GTStatus judge(NSMutableString *v, const Fmt *k, int mark) {
    int n = 0, no = 0;
    NSMutableString *bad = [NSMutableString new], *none = [NSMutableString new];
    for (const Fmt *f = k; f->name; f++) {
        n++;
        @autoreleasepool {
            NSString *r = nil;
            NSData *keep = nil;
            const uint8_t *g = find(f, mark, &keep);
            @try {
                NSData *d = mark ? made(f, mark - 1) : decode(f, g, B);
                if (!d) {
                    [none appendFormat:@" %s", f->name];
                    no++;
                    continue;
                }
                r = mark ? differ(f, d.bytes, g, 1) : differ(f, d.bytes, g + B * B * f->bytes, B * B * f->bw * f->bh);
            } @catch (NSException *x) { r = x.reason; }
            if (r) {
                no++;
                [bad appendFormat:@" %s (%@)", f->name, r];
            }
        }
    }
    SAY(@"%d of %d formats right%@%@%@%@", n - no, n, bad.length ? @"; wrong:" : @"", bad, none.length ? @"; no texture:" : @"", none);
    return no ? GT_FAIL : GT_PASS;
}
T(plain) { return judge(v, kPlain, 0); }
T(bc) {
    if (!gForce && !gTry && !gDev.supportsBCTextureCompression)
        gt_skip(@"supportsBCTextureCompression is NO");
    return judge(v, kBC, 0);
}
T(etc) {
    gt_family(MTLGPUFamilyApple1, @"ETC2 and EAC");
    return judge(v, kETC, 0);
}
T(astc) {
    gt_family(MTLGPUFamilyApple2, @"ASTC");
    return judge(v, kASTC, 0);
}
T(hdr) {
    gt_family(MTLGPUFamilyApple6, @"ASTC HDR");
    return judge(v, kHDR, 0);
}
T(drawn) { return judge(v, kDraw, 1); }
T(written) { return judge(v, kWrite, 2); }
// Surfaces with a plane of luma and one of pairs of chroma: drawn to and read back, by their codes in memory. Formats without a public name: the
// codes as components (red Cr, green Y, blue Cb).
typedef struct {
    int pf, bits, right, down;
    uint32_t code;
} Two;
static const Two kTwo[] = {{540, 8, 2, 2, '420f'},  {541, 8, 2, 1, '422f'},  {542, 8, 1, 1, '444f'},
                           {543, 10, 2, 2, 'xf20'}, {544, 10, 2, 1, 'xf22'}, {545, 10, 1, 1, 'xf44'}};
static IOSurfaceRef two(const Two *f, int w, int h) {
    int n = f->bits > 8 ? 2 : 1;
    size_t r0 = (w * n + 255) & ~255, r1 = ((w / f->right) * 2 * n + 255) & ~255, o1 = (r0 * h + 16383) & ~16383,
           all = (o1 + r1 * (h / f->down) + 16383) & ~16383;
    NSDictionary *d = @{
        (id)kIOSurfaceWidth : @(w),
        (id)kIOSurfaceHeight : @(h),
        (id)kIOSurfacePixelFormat : @(f->code),
        (id)kIOSurfaceAllocSize : @(all),
        (id)kIOSurfacePlaneInfo : @[
            @{
                (id)kIOSurfacePlaneWidth : @(w),
                (id)kIOSurfacePlaneHeight : @(h),
                (id)kIOSurfacePlaneBytesPerElement : @(n),
                (id)kIOSurfacePlaneBytesPerRow : @(r0),
                (id)kIOSurfacePlaneOffset : @0,
                (id)kIOSurfacePlaneSize : @(o1)
            },
            @{
                (id)kIOSurfacePlaneWidth : @(w / f->right),
                (id)kIOSurfacePlaneHeight : @(h / f->down),
                (id)kIOSurfacePlaneBytesPerElement : @(2 * n),
                (id)kIOSurfacePlaneBytesPerRow : @(r1),
                (id)kIOSurfacePlaneOffset : @(o1),
                (id)kIOSurfacePlaneSize : @(all - o1)
            }
        ]
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)d);
}
T(video_written) {
    NSError *x = nil;
    id<MTLLibrary> l =
        [gDev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? "
                                   @"3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
                                    "fragment float4 f(float4 p [[position]]) { uint2 q = uint2(p.xy); return float4(float((q.x / 2 * 3 + 7) & 255) "
                                    "/ 255, float((q.x + q.y * 5) & 255) / 255, float((q.y / 2 * 7 + 60) & 255) / 255, 1); }\n"
                                    "kernel void r(texture2d<float> t [[texture(0)]], device float4 *o [[buffer(0)]], uint2 p "
                                    "[[thread_position_in_grid]]) { o[p.y * t.get_width() + p.x] = t.read(p); }"
                           options:nil
                             error:&x];
    NEED(l, @"%@", x);
    const int w = 64, h = 32;
    int bad = 0;
    for (const Two *f = kTwo; f < kTwo + 6; f++) {
        IOSurfaceRef s = two(f, w, h);
        if (!s) {
            SAY(@" %d: no surface;", f->pf);
            bad++;
            continue;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)f->pf width:w height:h mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> t = [gDev newTextureWithDescriptor:d iosurface:s plane:0];
        if (!t) {
            SAY(@" %d: no texture;", f->pf);
            bad++;
            CFRelease(s);
            continue;
        }
        MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
        p.vertexFunction = [l newFunctionWithName:@"v"];
        p.fragmentFunction = [l newFunctionWithName:@"f"];
        p.colorAttachments[0].pixelFormat = (MTLPixelFormat)f->pf;
        id<MTLRenderPipelineState> k = gt_rps(p);
        id<MTLCommandBuffer> b = [gQ commandBuffer];
        id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:gt_pass(t, MTLClearColorMake(0, 0, 0, 1))];
        [e setRenderPipelineState:k];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        gt_run(b);
        IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
        const uint8_t *y = IOSurfaceGetBaseAddressOfPlane(s, 0), *c = IOSurfaceGetBaseAddressOfPlane(s, 1);
        size_t ry = IOSurfaceGetBytesPerRowOfPlane(s, 0), rc = IOSurfaceGetBytesPerRowOfPlane(s, 1);
        int wrong = 0, wy = 0;
        NSMutableString *first = [NSMutableString new];
        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++) {
                int Y = f->bits > 8 ? ((uint16_t *)(y + j * ry))[i] >> 6 : y[j * ry + i], want = (i + j * 5) & 255;
                if (f->bits > 8)
                    want = lround(want * 1023 / 255.);
                wy += abs(Y - want) > 1;
                if (!j && i < 6)
                    [first appendFormat:@" %d/%d", Y, want];
            }
        [first appendString:@" |"];
        for (int j = 0; j < h / f->down; j++)
            for (int i = 0; i < w / f->right; i++)
                for (int z = 0; z < 2; z++) {
                    int C = f->bits > 8 ? ((uint16_t *)(c + j * rc))[i * 2 + z] >> 6 : c[j * rc + i * 2 + z], X = i * f->right, J = j * f->down,
                        want = z ? (X / 2 * 3 + 7) & 255 : (J / 2 * 7 + 60) & 255;
                    if (f->bits > 8)
                        want = lround(want * 1023 / 255.);
                    wrong += abs(C - want) > 1;
                    if (!j && i < 4)
                        [first appendFormat:@" %d/%d", C, want];
                }
        IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
        id<MTLBuffer> o = gt_buf(NULL, w * h * 16);
        gt_kernel([gDev newComputePipelineStateWithFunction:[l newFunctionWithName:@"r"] error:NULL], @[ t, o ], MTLSizeMake(w, h, 1),
                  MTLSizeMake(8, 8, 1));
        const float *q = o.contents;
        int back = 0;
        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++, q += 4)
                back += fabsf(q[1] - ((i + j * 5) & 255) / 255.f) > .006f;
        if (wy || wrong || back) {
            bad++;
            SAY(@" %d: luma %d of %d wrong, chroma %d, read %d:%@;", f->pf, wy, w * h, wrong, back, first);
        }
        CFRelease(s);
    }
    SAY(@"%d of 6 formats right", 6 - bad);
    return bad ? GT_FAIL : GT_PASS;
}
const GTest gt_formats[] = {{"format.sampled", plain},
                            {"format.drawn", drawn},
                            {"format.written", written},
                            {"format.video_written", video_written},
                            {"format.astc", astc},
                            {"format.astc_hdr", hdr},
                            {"format.etc2_eac", etc},
                            {"format.bc", bc},
                            {0}};
