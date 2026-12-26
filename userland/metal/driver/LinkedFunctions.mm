// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Functions that an application had compiled on their own ("binary" functions). Metal's base class compiles nothing for them and each keeps
// its source, so a pipeline takes them as it takes those it links from source: before Metal's compiler reads a descriptor, they move from
// one list to the other.
//
// Dynamic libraries: Metal's own object for one keeps the library's AIR beside the machine code. Here the machine code is a mark, and a
// function that needs such a library, by its imports or because the application preloads it, is compiled together with that AIR: it follows
// the function's key, which is also how Metal's cache tells apart what different libraries make of one function.
#import "Compiler.h"
#import "Device.h"
#import "Pipeline.h"
#import <objc/runtime.h>

#include <algorithm>
#include <vector>

namespace {

NSString *const places[] = {@"linkedFunctions", @"vertexLinkedFunctions", @"fragmentLinkedFunctions", @"objectLinkedFunctions", @"meshLinkedFunctions"};

NSArray<id<MTLFunction>> *together(NSArray<id<MTLFunction>> *some, NSArray<id<MTLFunction>> *more) {
    NSMutableArray<id<MTLFunction>> *all = [NSMutableArray arrayWithArray:some ?: @[]];
    for (id<MTLFunction> one in more)
        if (![all containsObject:one]) [all addObject:one];
    return all;
}

// The bitcode of a dynamic library's modules, each preceded by its size, from its AIR: a file whose list of functions, a count and then for
// each its size and its tags, says where each function's module lies. Functions share modules.
NSData *modulesIn(dispatch_data_t air) {
    struct Header {
        char magic[4];
        uint8_t versions[12];
        uint64_t bytes, functions, functionBytes, publicMetadata, publicBytes, privateMetadata, privateBytes, bitcode, bitcodeBytes;
    } header;
    const void *contents;
    size_t length;
    NS_VALID_UNTIL_END_OF_SCOPE dispatch_data_t map = dispatch_data_create_map(air, &contents, &length);
    auto file = static_cast<const uint8_t *>(contents);
    if (!map || length < sizeof header) return nil;
    memcpy(&header, file, sizeof header);
    if (memcmp(header.magic, "MTLB", 4) || header.functions > length || header.functionBytes > length - header.functions || header.bitcode > length ||
        header.bitcodeBytes > length - header.bitcode) return nil;
    NSMutableData *modules = [NSMutableData data];
    std::vector<uint64_t> taken;
    const uint64_t end = std::min<uint64_t>(header.functions + header.functionBytes + 4, length);
    for (uint64_t at = header.functions + 4; at + 4 <= end;) {
        uint32_t size;
        memcpy(&size, file + at, 4);
        if (size < 8 || size > end - at) break;
        uint64_t offsets[3] = {}, bytes = 0;
        for (uint64_t tag = at + 4; tag + 6 <= at + size && memcmp(file + tag, "ENDT", 4);) {
            uint16_t count;
            memcpy(&count, file + tag + 4, 2);
            if (tag + 6 + count > at + size) return nil;
            if (!memcmp(file + tag, "OFFT", 4) && count == sizeof offsets) memcpy(offsets, file + tag + 6, count);
            if (!memcmp(file + tag, "MDSZ", 4) && count == sizeof bytes) memcpy(&bytes, file + tag + 6, count);
            tag += 6 + count;
        }
        at += size;
        if (!bytes || offsets[2] > header.bitcodeBytes || bytes > std::min<uint64_t>(header.bitcodeBytes - offsets[2], UINT32_MAX)) return nil;
        if (std::ranges::find(taken, offsets[2]) != taken.end()) continue;
        taken.push_back(offsets[2]);
        const uint32_t module = uint32_t(bytes);
        [modules appendBytes:&module length:sizeof module];
        [modules appendBytes:file + header.bitcode + offsets[2] length:module];
    }
    return modules;
}

NSData *modulesOf(id<MTLDynamicLibrary> dynamic) {
    static char key;
    @synchronized(dynamic) {
        NSData *modules = objc_getAssociatedObject(dynamic, &key);
        if (modules) return modules;
        dispatch_data_t air = [(id)dynamic airData];
        modules = air ? modulesIn(air) : nil;
        if (!modules.length) logRefusal([NSString stringWithFormat:@"dynamic library %@: no functions in its AIR", dynamic.installName]);
        modules = modules ?: [NSData data];
        objc_setAssociatedObject(dynamic, &key, modules, OBJC_ASSOCIATION_RETAIN);
        return modules;
    }
}

// DESCRIPTOR, or a copy of it that has its binary functions among the others.
id relinked(id descriptor) {
    id copy = nil;
    for (NSString *place : places) {
        if (![descriptor respondsToSelector:NSSelectorFromString(place)]) continue;
        MTLLinkedFunctions *linked = [descriptor valueForKey:place];
        if (!linked.binaryFunctions.count) continue;
        MTLLinkedFunctions *changed = [linked copy];
        changed.functions = together(linked.functions, linked.binaryFunctions);
        changed.binaryFunctions = nil;
        if (!copy) copy = [descriptor copy];
        [copy setValue:changed forKey:place];
    }
    return copy ?: descriptor;
}

}  // namespace

void *copyKey(const shader::CompileKey &key, id<MTLFunction> function, MTLLinkedFunctions *linked, NSArray<id<MTLDynamicLibrary>> *preloaded, NSUInteger *size) {
    NSMutableArray<id<MTLDynamicLibrary>> *libraries = [NSMutableArray array];
    auto reach = [&](id<MTLFunction> one) {
        for (id<MTLDynamicLibrary> library in [(id)one.device loadDynamicLibrariesForFunction:one insertLibraries:preloaded options:0 error:nil])
            if (![libraries containsObject:library]) [libraries addObject:library];
    };
    if (function) reach(function);
    for (id<MTLFunction> one in linked.functions) reach(one);
    for (id<MTLFunction> one in linked.privateFunctions) reach(one);
    NSMutableData *bytes = [NSMutableData dataWithBytes:&key length:sizeof key];
    for (id<MTLDynamicLibrary> library in libraries) [bytes appendData:modulesOf(library)];
    void *copy = malloc(bytes.length);
    memcpy(copy, bytes.bytes, bytes.length);
    *size = bytes.length;
    return copy;
}

id withFunctions(id descriptor, NSString *place, NSArray<id<MTLFunction>> *functions) {
    id copy = [descriptor copy];
    MTLLinkedFunctions *linked = [[copy valueForKey:place] copy] ?: [MTLLinkedFunctions new];
    linked.functions = together(linked.functions, functions);
    [copy setValue:linked forKey:place];
    return copy;
}

@implementation AdrenoLinkingCompiler

- (void)compileDynamicLibraryWithDescriptor:(id)descriptor
                  computePipelineDescriptor:(id)pipeline
                               compilerTask:(id)task
                          completionHandler:(void (^)(const MTLBinaryRequestReply *, NSError *))handler {
    static const char mark[] = "linked from AIR";
    MTLBinaryRequestReply reply = {};
    reply.binary = dispatch_data_create(mark, sizeof mark, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    handler(&reply, nil);
}

- (id)newComputePipelineStateWithDescriptorInternal:(MTLComputePipelineDescriptor *)descriptor
                                            options:(NSUInteger)options
                                      pipelineCache:(id)cache
                           destinationBinaryArchive:(id)archive
                                         reflection:(id _Nullable *)reflection
                                              error:(NSError **)error
                                       compilerTask:(id)task
                                  completionHandler:(id)handler {
    return [super newComputePipelineStateWithDescriptorInternal:relinked(descriptor)
                                                        options:options
                                                  pipelineCache:cache
                                       destinationBinaryArchive:archive
                                                     reflection:reflection
                                                          error:error
                                                   compilerTask:task
                                              completionHandler:handler];
}
- (id)newRenderPipelineStateWithDescriptorInternal:(MTLRenderPipelineDescriptor *)descriptor
                                           options:(NSUInteger)options
                                        reflection:(id _Nullable *)reflection
                          destinationBinaryArchive:(id)archive
                                             error:(NSError **)error
                                      compilerTask:(id)task
                                 completionHandler:(id)handler {
    return [super newRenderPipelineStateWithDescriptorInternal:relinked(descriptor)
                                                       options:options
                                                    reflection:reflection
                                      destinationBinaryArchive:archive
                                                         error:error
                                                  compilerTask:task
                                             completionHandler:handler];
}
- (id)newRenderPipelineStateWithTileDescriptorInternal:(MTLTileRenderPipelineDescriptor *)descriptor
                                               options:(NSUInteger)options
                                            reflection:(id _Nullable *)reflection
                              destinationBinaryArchive:(id)archive
                                                 error:(NSError **)error
                                          compilerTask:(id)task
                                     completionHandler:(id)handler {
    return [super newRenderPipelineStateWithTileDescriptorInternal:relinked(descriptor)
                                                           options:options
                                                        reflection:reflection
                                          destinationBinaryArchive:archive
                                                             error:error
                                                      compilerTask:task
                                                 completionHandler:handler];
}

@end
