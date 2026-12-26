// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Barriers.h"
#import "Heap.h"

#include <memory>
#include <unordered_map>
#include <vector>

NS_ASSUME_NONNULL_BEGIN

@class AdrenoBuffer, AdrenoHeap;

// What a client asked for, or what a view shows.
struct TextureShape {
    MTLTextureType type;
    MTLPixelFormat pixelFormat;
    NSUInteger width, height, depth, levels, samples, layers;
    MTLTextureUsage usage;
    MTLTextureSwizzleChannels swizzle;
    BOOL optimizedContents;

    bool isCube() const { return type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray; }
    NSUInteger faces() const { return isCube() ? 6 : 1; }
    NSUInteger slices() const { return layers * faces(); }
    MTLSize sizeOfLevel(NSUInteger level) const;
};
TextureShape shapeOf(MTLTextureDescriptor *);

// What a texture of a sparse heap has besides: tiles that get memory from the heap one by one, see AdrenoHeap's mapTilesOf:.
struct Sparse {
    adreno::SparseTile tile;                           // in blocks
    adreno::SparseTail tail;
    NSUInteger placementBytes = 0;
    std::unordered_map<uint64_t, PlacementPage> mappings;   // guarded by the common backing allocation
    std::vector<PlacementPage> uncertain;              // possible additional backing after a failed rollback
    std::unordered_map<uint64_t, uint32_t> tiles;      // which tile of the heap one of these has; guarded by the heap's lock
};
// The size of a sparse tile of BYTES, in blocks of that format; nothing for a format that sparse textures do not have.
adreno::SparseTile sparseTileOf(MTLPixelFormat, NSUInteger bytes);

@interface AdrenoTexture : AdrenoResource <MTLTextureSPI> {
@public
    VkImage _image;                                    // null for a texture buffer
    uint32_t _slot;                                    // in the heap, zero for a texture no shader may use
    std::unique_ptr<shader::TextureCodes> _codes;      // null for a texture that holds colours
    TextureShape _shape;
    VkFormat _format;
    VkFormatFeatureFlags2 _features;
    VkImageAspectFlags _aspects;
    NSUInteger _firstLevel, _firstSlice;               // in the image
    float _minLOD;                                     // sampled view's lower bound relative to its parent
    char *_Nullable _rows;                             // the texels, where the CPU has them in rows of _bytesPerRow
    NSUInteger _bytesPerRow;
    bool _hostTransfer;                                // the CPU can reach the texels of _image
    bool _shadersWrite;                                // through slots of their own; else such writes are lost
    bool _copied;                                      // it or its second plane is a copy, see refreshIn: and writeBackIn:
    AdrenoTexture *_Nullable _second;                  // the second plane, of a video frame or of alpha
    std::unique_ptr<Sparse> _sparse;                   // null for a view, too
    AdrenoTexture *_Nullable _resolved;                // what its samples come to, on the way to a texture that the GPU cannot resolve to
    AdrenoBuffer *_Nullable _resolvedRows;             // and what adreno::SampleRows does with them
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device descriptor:(MTLTextureDescriptor *)descriptor;
- (nullable instancetype)initWithBuffer:(AdrenoBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 offset:(NSUInteger)offset
                            bytesPerRow:(NSUInteger)bytesPerRow;
- (nullable instancetype)initWithSurface:(AdrenoMemory *)surface plane:(NSUInteger)plane descriptor:(MTLTextureDescriptor *)descriptor;

// A texture that gets its place in a heap from bindAtOffset:.
- (nullable instancetype)initInHeapOf:(AdrenoDevice *)device memory:(nullable AdrenoMemory *)memory descriptor:(MTLTextureDescriptor *)descriptor;
- (bool)bindAtOffset:(NSUInteger)offset;
// One whose tiles come from HEAP.
- (nullable instancetype)initInSparseHeap:(nullable AdrenoHeap *)heap
                                   device:(AdrenoDevice *)device
                                   memory:(AdrenoMemory *)memory
                                tileBytes:(NSUInteger)bytes
                               descriptor:(MTLTextureDescriptor *)descriptor;
@property (nonatomic, readonly) AdrenoTexture *imageOwner;                  // itself, or what it is a view of
@property (nonatomic, readonly) MTLSizeAndAlign imageSize;
+ (MTLSizeAndAlign)imageSizeOf:(MTLTextureDescriptor *)descriptor device:(AdrenoDevice *)device;

// Before a pass uses the texture: false when there is no memory for it.
- (bool)findMemory;
- (bool)isMemoryless;                                  // with memory that goes to the next such texture, see takeMemoryless:
- (VkImageView)attachmentViewOfLevel:(NSUInteger)level slice:(NSUInteger)slice layers:(NSUInteger)layers;
- (uint32_t)tileSlotOfLevel:(NSUInteger)level slice:(NSUInteger)slice;  // for a tile function to read and write it there, or zero
- (uint32_t)sampleSlotOfLevel:(NSUInteger)level slice:(NSUInteger)slice aspect:(VkImageAspectFlags)aspect;   // to read samples, or zero
- (VkImageSubresourceLayers)layersOfLevel:(NSUInteger)level slice:(NSUInteger)slice count:(NSUInteger)count;

// A texture over rows that the GPU cannot reach where they are is a copy, and so is one to draw an extended range to, see
// adreno::CodedRows. Each encoder that uses it brings it up to date first, and one that writes it writes it back afterwards, in scopes of
// their own. Both may leave another compute pipeline and other push constants behind.
- (void)refreshIn:(VkCommandBuffer)commands after:(Hazards &)hazards;
- (void)writeBackIn:(VkCommandBuffer)commands after:(Hazards &)hazards;
@end

// A pool entry keeps a stable descriptor address when its underlying texture or buffer view changes.
@interface AdrenoTextureViewSlot : NSObject
@property (nonatomic, readonly) uint32_t slot;
@property (atomic, readonly, nullable) AdrenoTexture *texture;
@end

AdrenoTextureViewSlot *_Nullable textureViewSlot(AdrenoDevice *device, uint32_t identifier);

// The copies that an encoder uses, and whether it writes them.
class Copies {
public:
    // Whether TEXTURE is new here. A view has its texture's copy.
    bool add(AdrenoTexture *texture, bool written) {
        for (Use &one : _uses) {
            if (one.texture->_image != texture->_image) continue;
            one.written |= written;
            return false;
        }
        _uses.push_back({texture, written});
        return true;
    }
    void refresh(VkCommandBuffer commands, Hazards &hazards) const {
        for (const Use &one : _uses) [one.texture refreshIn:commands after:hazards];
    }
    void writeBack(VkCommandBuffer commands, Hazards &hazards) const {
        for (const Use &one : _uses)
            if (one.written) [one.texture writeBackIn:commands after:hazards];
    }

private:
    struct Use {
        AdrenoTexture *texture;
        bool written;
    };
    std::vector<Use> _uses;
};

@interface AdrenoTexture (Placement)
- (void)updateMappings:(const MTL4UpdateSparseTextureMappingOperation *)operations count:(NSUInteger)count heap:(nullable AdrenoHeap *)heap;
- (void)copyMappingsFrom:(AdrenoTexture *)source operations:(const MTL4CopySparseTextureMappingOperation *)operations count:(NSUInteger)count;
@end

@interface AdrenoTexture (Bytes)
// Moves REGION between the texture and CPU memory with rows of BYTESPERROW.
- (void)copy:(char *)bytes
        bytesPerRow:(NSUInteger)bytesPerRow
      bytesPerImage:(NSUInteger)bytesPerImage
             region:(MTLRegion)region
              level:(NSUInteger)level
              slice:(NSUInteger)slice
          toTexture:(bool)toTexture;
@end

NS_ASSUME_NONNULL_END
