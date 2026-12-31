// Metal 3 driver backend for Apple Silicon (ARC Objective-C).
// Built and verified on macOS 15+ arm64; not executed on Linux devbox.

#import "vein_gpu_common.h"
#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <dispatch/dispatch.h>
#include <stdio.h>

#define VEIN_TS_SAMPLE_COUNT 20u

@interface VeinMetalDevice : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLDepthStencilState> reverseZDepthState;
@property (nonatomic, strong) id<MTLCounterSampleBuffer> tsSampleBuffer;
@property (nonatomic, assign) double tsScaleNsPerTick;
@property (nonatomic, strong) id<MTLBuffer> resetDispatchBuf;
@property (nonatomic, strong) id<MTLBuffer> dummyScatterCounter;

@property (nonatomic, strong) id<MTLComputePipelineState> cullPso;
@property (nonatomic, strong) id<MTLRenderPipelineState> visPso;
@property (nonatomic, strong) id<MTLComputePipelineState> hizPso;
@property (nonatomic, strong) id<MTLComputePipelineState> shadePso;
@property (nonatomic, strong) id<MTLComputePipelineState> synthPbrPso;
@property (nonatomic, strong) id<MTLRenderPipelineState> shadowPso;
@property (nonatomic, strong) id<MTLComputePipelineState> scatterPso;
@property (nonatomic, strong) id<MTLComputePipelineState> taaPso;
@property (nonatomic, strong) id<MTLComputePipelineState> voxelGiInjectPso;
@property (nonatomic, strong) id<MTLComputePipelineState> voxelGiSmoothPso;
@property (nonatomic, strong) id<MTLComputePipelineState> froxelScatterPso;
@property (nonatomic, strong) id<MTLComputePipelineState> froxelAccumPso;
@property (nonatomic, strong) id<MTLComputePipelineState> bloomDownPso;
@property (nonatomic, strong) id<MTLComputePipelineState> bloomUpPso;
@property (nonatomic, assign) uint32_t pipelinesReady;

@property (nonatomic, strong) id<MTLSamplerState> shadowCmpSampler;
@property (nonatomic, strong) id<MTLSamplerState> materialSampler;
@property (nonatomic, strong) id<MTLSamplerState> linearClampSampler;
@property (nonatomic, strong) id<MTLTexture> albedoAoTex;
@property (nonatomic, strong) id<MTLTexture> normalRhTex;
@property (nonatomic, assign) uint32_t pbrTexSize;
@property (nonatomic, strong) id<MTLTexture> shadowMapTex;
@property (nonatomic, assign) uint32_t shadowMapSize;

@property (nonatomic, strong) id<MTLTexture> fallback3dZeroTex;
@property (nonatomic, strong) id<MTLTexture> fallbackBloomZeroTex;
@property (nonatomic, strong) id<MTLTexture> vgiClipmapRawTex;
@property (nonatomic, strong) id<MTLTexture> vgiClipmapSmoothTex;
@property (nonatomic, strong) id<MTLBuffer> vgiDummyBricksBuf;
@property (nonatomic, strong) id<MTLBuffer> vgiDummyAttrsBuf;
@property (nonatomic, strong) id<MTLBuffer> vgiCellLookupBuf;
@property (nonatomic, strong) id<MTLTexture> froxelScatterTex0;
@property (nonatomic, strong) id<MTLTexture> froxelScatterTex1;
@property (nonatomic, strong) id<MTLTexture> froxelIntegratedTex;
@property (nonatomic, strong) NSArray<id<MTLTexture>> *bloomDownTex;
@property (nonatomic, strong) NSArray<id<MTLTexture>> *bloomUpTex;
@property (nonatomic, assign) uint32_t bloomRtWidth;
@property (nonatomic, assign) uint32_t bloomRtHeight;

@property (nonatomic, assign) uint32_t rtWidth;
@property (nonatomic, assign) uint32_t rtHeight;
@property (nonatomic, assign) uint32_t hizWidth;
@property (nonatomic, assign) uint32_t hizHeight;
@property (nonatomic, assign) uint32_t hizMipCount;
@property (nonatomic, strong) id<MTLTexture> visTex;
@property (nonatomic, strong) id<MTLTexture> depthTex;
@property (nonatomic, strong) id<MTLTexture> hizTex;
@property (nonatomic, strong) NSArray<id<MTLTexture>> *hizMipViews;
@property (nonatomic, strong) id<MTLTexture> outHdrTex;
@property (nonatomic, strong) id<MTLTexture> motionTex;
@property (nonatomic, strong) id<MTLTexture> historyHdrTex0;
@property (nonatomic, strong) id<MTLTexture> historyHdrTex1;
@property (nonatomic, strong) id<MTLTexture> prevDepthTex;
@property (nonatomic, strong) id<MTLTexture> displayTex;
@end

@implementation VeinMetalDevice
@end

@interface VeinMetalScene : NSObject
@property (nonatomic, strong) id<MTLBuffer> instances;
@property (nonatomic, strong) id<MTLBuffer> clusters;
@property (nonatomic, strong) id<MTLBuffer> workItems;
@property (nonatomic, strong) id<MTLBuffer> vertices;
@property (nonatomic, strong) id<MTLBuffer> triangles;
@property (nonatomic, strong) id<MTLBuffer> visibleOut;
@property (nonatomic, strong) id<MTLBuffer> meshDispatchArgs;
@property (nonatomic, strong) id<MTLBuffer> indexedFallbackArgs;
@property (nonatomic, strong) id<MTLBuffer> rawCounter;
@property (nonatomic, assign) uint32_t instanceCount;
@property (nonatomic, assign) uint32_t instanceCapacity;
@property (nonatomic, assign) uint32_t clusterCount;
@property (nonatomic, assign) uint32_t workItemCount;
@property (nonatomic, assign) uint32_t shadowWorkCount;
@property (nonatomic, assign) uint32_t workCapacity;
@property (nonatomic, assign) uint32_t maxVisibleClusters;

@property (nonatomic, assign) uint32_t gcEnabled;
@property (nonatomic, strong) id<MTLTexture> gcTerrainField;
@property (nonatomic, strong) id<MTLBuffer> gcSpecies;
@property (nonatomic, strong) id<MTLBuffer> gcDispatchArgs;
@property (nonatomic, strong) id<MTLBuffer> gcCounters;
@property (nonatomic, assign) VeinTerrainMetaUniforms gcTerrainMeta;
@property (nonatomic, assign) uint32_t gcInstanceBase;
@property (nonatomic, assign) uint32_t gcWorkBase;
@property (nonatomic, assign) uint32_t gcCapacity;
@property (nonatomic, assign) uint32_t gcSeed;

@property (nonatomic, strong) id<MTLBuffer> voxelBricks;
@property (nonatomic, strong) id<MTLBuffer> voxelAttrs;
@property (nonatomic, assign) VeinVoxelBrickHeader *voxelBricksCpu;
@property (nonatomic, assign) uint32_t voxelBrickCount;
@property (nonatomic, assign) uint32_t voxelAttrCount;
@end

@implementation VeinMetalScene
- (void)dealloc {
    free(_voxelBricksCpu);
    _voxelBricksCpu = NULL;
}
@end

// ARC forbids Objective-C object pointers directly inside C structs;
// bridge through retained CFTypeRef handles so C23 callers see clean opaque structs.
struct VeinGpuDevice {
    CFTypeRef impl;
    VeinDeviceCaps caps;
    VeinTaaHistoryState taa_state;
    uint32_t hiz_history_valid;
    uint32_t custom_pbr_loaded;
    float hiz_prev_view[16];
    float hiz_prev_proj[4];
};

struct VeinGpuScene {
    CFTypeRef impl;
};

static id<MTLLibrary> load_metal_library(id<MTLDevice> device, VeinShaderBlob blob, const char *label) {
    if (!blob.data || blob.size == 0) {
        fprintf(stderr, "vein_metal: empty shader blob for %s\n", label ? label : "unknown");
        return nil;
    }
    NSError *err = nil;
    if (blob.size >= 4 && memcmp(blob.data, "MTLB", 4) == 0) {
        dispatch_data_t data = dispatch_data_create(blob.data, blob.size, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [device newLibraryWithData:data error:&err];
        if (!lib) {
            fprintf(stderr, "vein_metal: newLibraryWithData(%s) failed: %s\n",
                    label ? label : "unknown",
                    err ? err.localizedDescription.UTF8String : "unknown error");
        }
        return lib;
    }
    NSString *src = [[NSString alloc] initWithBytes:blob.data length:blob.size encoding:NSUTF8StringEncoding];
    if (!src) {
        fprintf(stderr, "vein_metal: invalid UTF-8 MSL source for %s\n", label ? label : "unknown");
        return nil;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_0;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "vein_metal: newLibraryWithSource(%s) failed: %s\n",
                label ? label : "unknown",
                err ? err.localizedDescription.UTF8String : "unknown error");
    }
    return lib;
}

static id<MTLBuffer> create_shared_buffer(id<MTLDevice> device, const void *src, size_t byte_size) {
    size_t alloc_size = byte_size < 16u ? 16u : byte_size;
    id<MTLBuffer> buf = [device newBufferWithLength:alloc_size options:MTLResourceStorageModeShared];
    if (!buf) {
        return nil;
    }
    if (src && byte_size > 0) {
        memcpy(buf.contents, src, byte_size);
    } else {
        memset(buf.contents, 0, alloc_size);
    }
    return buf;
}

static int32_t init_metal_samplers(VeinMetalDevice *m) {
    MTLSamplerDescriptor *cmpDesc = [[MTLSamplerDescriptor alloc] init];
    cmpDesc.minFilter = MTLSamplerMinMagFilterLinear;
    cmpDesc.magFilter = MTLSamplerMinMagFilterLinear;
    cmpDesc.mipFilter = MTLSamplerMipFilterNotMipmapped;
    cmpDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    cmpDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    cmpDesc.rAddressMode = MTLSamplerAddressModeClampToEdge;
    cmpDesc.compareFunction = MTLCompareFunctionGreaterEqual; // Reverse-Z: zRef + bias >= shadowDepth -> lit
    m.shadowCmpSampler = [m.device newSamplerStateWithDescriptor:cmpDesc];

    MTLSamplerDescriptor *matDesc = [[MTLSamplerDescriptor alloc] init];
    matDesc.minFilter = MTLSamplerMinMagFilterLinear;
    matDesc.magFilter = MTLSamplerMinMagFilterLinear;
    matDesc.mipFilter = MTLSamplerMipFilterLinear;
    matDesc.sAddressMode = MTLSamplerAddressModeRepeat;
    matDesc.tAddressMode = MTLSamplerAddressModeRepeat;
    matDesc.rAddressMode = MTLSamplerAddressModeClampToEdge;
    m.materialSampler = [m.device newSamplerStateWithDescriptor:matDesc];

    MTLSamplerDescriptor *clampDesc = [[MTLSamplerDescriptor alloc] init];
    clampDesc.minFilter = MTLSamplerMinMagFilterLinear;
    clampDesc.magFilter = MTLSamplerMinMagFilterLinear;
    clampDesc.mipFilter = MTLSamplerMipFilterNotMipmapped;
    clampDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    clampDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    clampDesc.rAddressMode = MTLSamplerAddressModeClampToEdge;
    m.linearClampSampler = [m.device newSamplerStateWithDescriptor:clampDesc];

    return (m.shadowCmpSampler && m.materialSampler && m.linearClampSampler) ? 0 : -1;
}

static int32_t init_metal_fallback_pbr_textures(VeinMetalDevice *m) {
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType2DArray;
    desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
    desc.width = 1u;
    desc.height = 1u;
    desc.mipmapLevelCount = 1u;
    desc.arrayLength = VEIN_PBR_LAYER_COUNT;
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;

    id<MTLTexture> albedoTex = [m.device newTextureWithDescriptor:desc];
    id<MTLTexture> normalTex = [m.device newTextureWithDescriptor:desc];
    if (!albedoTex || !normalTex) {
        return -1;
    }

    uint8_t albedo_texels[VEIN_PBR_LAYER_COUNT][4];
    uint8_t normal_texels[VEIN_PBR_LAYER_COUNT][4];
    vein_fill_fallback_pbr_texels(albedo_texels, normal_texels);

    MTLRegion region = MTLRegionMake2D(0u, 0u, 1u, 1u);
    for (uint32_t layer = 0u; layer < VEIN_PBR_LAYER_COUNT; ++layer) {
        [albedoTex replaceRegion:region mipmapLevel:0u slice:layer withBytes:albedo_texels[layer] bytesPerRow:4u bytesPerImage:4u];
        [normalTex replaceRegion:region mipmapLevel:0u slice:layer withBytes:normal_texels[layer] bytesPerRow:4u bytesPerImage:4u];
    }

    m.albedoAoTex = albedoTex;
    m.normalRhTex = normalTex;
    m.pbrTexSize = 1u;
    return 0;
}

static int32_t init_metal_fallback_m9_textures(VeinMetalDevice *m) {
    MTLTextureDescriptor *d3 = [[MTLTextureDescriptor alloc] init];
    d3.textureType = MTLTextureType3D;
    d3.pixelFormat = MTLPixelFormatRGBA16Float;
    d3.width = 1u;
    d3.height = 1u;
    d3.depth = 1u;
    d3.mipmapLevelCount = 1u;
    d3.usage = MTLTextureUsageShaderRead;
    d3.storageMode = MTLStorageModeShared;
    id<MTLTexture> zero3d = [m.device newTextureWithDescriptor:d3];

    MTLTextureDescriptor *d2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                  width:1u
                                                                                 height:1u
                                                                              mipmapped:NO];
    d2.usage = MTLTextureUsageShaderRead;
    d2.storageMode = MTLStorageModeShared;
    id<MTLTexture> zero2d = [m.device newTextureWithDescriptor:d2];
    if (!zero3d || !zero2d) {
        return -1;
    }

    const uint16_t zeros[4] = { 0u, 0u, 0u, 0u };
    [zero3d replaceRegion:MTLRegionMake3D(0u, 0u, 0u, 1u, 1u, 1u)
              mipmapLevel:0u
                    slice:0u
                withBytes:zeros
              bytesPerRow:8u
            bytesPerImage:8u];
    [zero2d replaceRegion:MTLRegionMake2D(0u, 0u, 1u, 1u)
              mipmapLevel:0u
                withBytes:zeros
              bytesPerRow:8u];

    m.fallback3dZeroTex = zero3d;
    m.fallbackBloomZeroTex = zero2d;
    return 0;
}

static int32_t ensure_metal_voxel_gi_resources(VeinMetalDevice *m) {
    if (m.vgiClipmapRawTex != nil && m.vgiClipmapSmoothTex != nil && m.vgiCellLookupBuf != nil) {
        return 0;
    }
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatRGBA16Float;
    desc.width = VEIN_VOXEL_GI_DIM_XZ;
    desc.height = VEIN_VOXEL_GI_DIM_XZ;
    desc.depth = VEIN_VOXEL_GI_DEPTH;
    desc.mipmapLevelCount = 1u;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    desc.storageMode = MTLStorageModePrivate;

    id<MTLTexture> rawTex = [m.device newTextureWithDescriptor:desc];
    id<MTLTexture> smoothTex = [m.device newTextureWithDescriptor:desc];
    id<MTLBuffer> bricksBuf = create_shared_buffer(m.device, NULL, sizeof(VeinVoxelBrickHeader));
    id<MTLBuffer> attrsBuf = create_shared_buffer(m.device, NULL, sizeof(uint32_t) * 2u);
    id<MTLBuffer> lookupBuf = create_shared_buffer(m.device, NULL, (size_t)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t));
    if (!rawTex || !smoothTex || !bricksBuf || !attrsBuf || !lookupBuf) {
        return -1;
    }
    memset(lookupBuf.contents, 0xFF, (size_t)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t));

    m.vgiClipmapRawTex = rawTex;
    m.vgiClipmapSmoothTex = smoothTex;
    m.vgiDummyBricksBuf = bricksBuf;
    m.vgiDummyAttrsBuf = attrsBuf;
    m.vgiCellLookupBuf = lookupBuf;
    return 0;
}

static int32_t ensure_metal_froxel_resources(VeinMetalDevice *m) {
    if (m.froxelScatterTex0 != nil && m.froxelScatterTex1 != nil && m.froxelIntegratedTex != nil) {
        return 0;
    }
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatRGBA16Float;
    desc.width = VEIN_FROXEL_WIDTH;
    desc.height = VEIN_FROXEL_HEIGHT;
    desc.depth = VEIN_FROXEL_DEPTH;
    desc.mipmapLevelCount = 1u;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    desc.storageMode = MTLStorageModePrivate;

    id<MTLTexture> s0 = [m.device newTextureWithDescriptor:desc];
    id<MTLTexture> s1 = [m.device newTextureWithDescriptor:desc];
    id<MTLTexture> integ = [m.device newTextureWithDescriptor:desc];
    if (!s0 || !s1 || !integ) {
        return -1;
    }

    m.froxelScatterTex0 = s0;
    m.froxelScatterTex1 = s1;
    m.froxelIntegratedTex = integ;
    return 0;
}

static int32_t ensure_metal_bloom_targets(VeinMetalDevice *m, uint32_t width, uint32_t height) {
    if (m.bloomRtWidth == width && m.bloomRtHeight == height && m.bloomDownTex != nil && m.bloomUpTex != nil) {
        return 0;
    }
    uint32_t bw[VEIN_BLOOM_MIP_COUNT], bh[VEIN_BLOOM_MIP_COUNT];
    vein_compute_bloom_mip_sizes(width, height, bw, bh);

    NSMutableArray<id<MTLTexture>> *downArr = [NSMutableArray arrayWithCapacity:VEIN_BLOOM_MIP_COUNT];
    NSMutableArray<id<MTLTexture>> *upArr = [NSMutableArray arrayWithCapacity:VEIN_BLOOM_MIP_COUNT - 1u];
    for (uint32_t i = 0u; i < VEIN_BLOOM_MIP_COUNT; ++i) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                      width:bw[i]
                                                                                     height:bh[i]
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> dTex = [m.device newTextureWithDescriptor:td];
        if (!dTex) {
            return -1;
        }
        [downArr addObject:dTex];
        if (i + 1u < VEIN_BLOOM_MIP_COUNT) {
            id<MTLTexture> uTex = [m.device newTextureWithDescriptor:td];
            if (!uTex) {
                return -1;
            }
            [upArr addObject:uTex];
        }
    }

    m.bloomDownTex = downArr;
    m.bloomUpTex = upArr;
    m.bloomRtWidth = width;
    m.bloomRtHeight = height;
    return 0;
}

static int32_t ensure_metal_shadow_map(VeinMetalDevice *m, uint32_t size) {
    if (m.shadowMapSize == size && m.shadowMapTex != nil) {
        return 0;
    }
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType2DArray;
    desc.pixelFormat = MTLPixelFormatDepth32Float;
    desc.width = size;
    desc.height = size;
    desc.mipmapLevelCount = 1u;
    desc.arrayLength = VEIN_CSM_CASCADE_COUNT;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;

    id<MTLTexture> shadowTex = [m.device newTextureWithDescriptor:desc];
    if (!shadowTex) {
        return -1;
    }

    // Clear all 3 Reverse-Z slices to 0.0 so fallback lookups are deterministic.
    id<MTLCommandBuffer> cmdBuf = [m.queue commandBuffer];
    if (!cmdBuf) {
        return -1;
    }
    for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.depthAttachment.texture = shadowTex;
        rpd.depthAttachment.slice = c;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionStore;
        rpd.depthAttachment.clearDepth = 0.0;
        id<MTLRenderCommandEncoder> renc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        [renc endEncoding];
    }
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
    if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "vein_metal: shadow map clear failed: %s\n",
                cmdBuf.error ? cmdBuf.error.localizedDescription.UTF8String : "unknown error");
        return -1;
    }

    m.shadowMapTex = shadowTex;
    m.shadowMapSize = size;
    return 0;
}

static int32_t run_metal_synth_pbr_textures(VeinMetalDevice *m, uint32_t tex_size) {
    if (!m.synthPbrPso) {
        return -1;
    }
    const uint32_t mip_count = vein_compute_mip_count(tex_size, tex_size);
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType2DArray;
    desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
    desc.width = tex_size;
    desc.height = tex_size;
    desc.mipmapLevelCount = mip_count;
    desc.arrayLength = VEIN_PBR_LAYER_COUNT;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    desc.storageMode = MTLStorageModePrivate;

    id<MTLTexture> albedoTex = [m.device newTextureWithDescriptor:desc];
    id<MTLTexture> normalTex = [m.device newTextureWithDescriptor:desc];
    if (!albedoTex || !normalTex) {
        return -1;
    }

    id<MTLCommandBuffer> cmdBuf = [m.queue commandBuffer];
    if (!cmdBuf) {
        return -1;
    }

    VeinSynthPbrUniforms synthU = { tex_size, VEIN_PBR_LAYER_COUNT, 0u, 0u };
    {
        id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoder];
        [cenc setComputePipelineState:m.synthPbrPso];
        [cenc setBytes:&synthU length:sizeof(synthU) atIndex:0];
        [cenc setTexture:albedoTex atIndex:0];
        [cenc setTexture:normalTex atIndex:1];
        [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(tex_size, 8u),
                                               vein_div_ceil_u32(tex_size, 8u),
                                               VEIN_PBR_LAYER_COUNT)
             threadsPerThreadgroup:MTLSizeMake(8u, 8u, 1u)];
        [cenc endEncoding];
    }
    {
        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        [blit generateMipmapsForTexture:albedoTex];
        [blit generateMipmapsForTexture:normalTex];
        [blit endEncoding];
    }

    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
    if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "vein_metal: synthPbrMain dispatch failed: %s\n",
                cmdBuf.error ? cmdBuf.error.localizedDescription.UTF8String : "unknown error");
        return -1;
    }

    m.albedoAoTex = albedoTex;
    m.normalRhTex = normalTex;
    m.pbrTexSize = tex_size;
    return 0;
}

static int32_t ensure_metal_render_targets(
    VeinGpuDevice *dev,
    VeinMetalDevice *m,
    uint32_t width,
    uint32_t height,
    BOOL need_display_tex
) {
    if (m.rtWidth == width && m.rtHeight == height && m.visTex != nil) {
        if (!need_display_tex || m.displayTex != nil) {
            return 0;
        }
        MTLTextureDescriptor *dispDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                            width:width
                                                                                           height:height
                                                                                        mipmapped:NO];
        dispDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        dispDesc.storageMode = MTLStorageModeShared;
        id<MTLTexture> displayTex = [m.device newTextureWithDescriptor:dispDesc];
        if (!displayTex) {
            return -1;
        }
        m.displayTex = displayTex;
        return 0;
    }

    uint32_t hizW = width > 1u ? (width >> 1u) : 1u;
    uint32_t hizH = height > 1u ? (height >> 1u) : 1u;
    uint32_t hizMips = vein_compute_mip_count(hizW, hizH);

    MTLTextureDescriptor *visDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                       width:width
                                                                                      height:height
                                                                                   mipmapped:NO];
    visDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    visDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> visTex = [m.device newTextureWithDescriptor:visDesc];

    MTLTextureDescriptor *depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                         width:width
                                                                                        height:height
                                                                                     mipmapped:NO];
    depthDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    depthDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> depthTex = [m.device newTextureWithDescriptor:depthDesc];

    MTLTextureDescriptor *prevDepthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                             width:width
                                                                                            height:height
                                                                                         mipmapped:NO];
    prevDepthDesc.usage = MTLTextureUsageShaderRead;
    prevDepthDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> prevDepthTex = [m.device newTextureWithDescriptor:prevDepthDesc];

    MTLTextureDescriptor *hizDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                       width:hizW
                                                                                      height:hizH
                                                                                   mipmapped:YES];
    hizDesc.mipmapLevelCount = hizMips;
    hizDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    hizDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> hizTex = [m.device newTextureWithDescriptor:hizDesc];

    // Linear RGBA16Float HDR target (shared so legacy fallback without taa_resolve reads back directly).
    MTLTextureDescriptor *hdrDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                       width:width
                                                                                      height:height
                                                                                   mipmapped:NO];
    hdrDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    hdrDesc.storageMode = MTLStorageModeShared;
    id<MTLTexture> outHdrTex = [m.device newTextureWithDescriptor:hdrDesc];

    MTLTextureDescriptor *motionDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                                          width:width
                                                                                         height:height
                                                                                      mipmapped:NO];
    motionDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    motionDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> motionTex = [m.device newTextureWithDescriptor:motionDesc];

    MTLTextureDescriptor *histDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                        width:width
                                                                                       height:height
                                                                                    mipmapped:NO];
    histDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    histDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> historyHdrTex0 = [m.device newTextureWithDescriptor:histDesc];
    id<MTLTexture> historyHdrTex1 = [m.device newTextureWithDescriptor:histDesc];

    // Unified memory shared RGBA8 display texture for zero-copy headless CPU readback after taaResolveMain.
    id<MTLTexture> displayTex = nil;
    if (need_display_tex) {
        MTLTextureDescriptor *dispDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                            width:width
                                                                                           height:height
                                                                                        mipmapped:NO];
        dispDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        dispDesc.storageMode = MTLStorageModeShared;
        displayTex = [m.device newTextureWithDescriptor:dispDesc];
    }

    if (!visTex || !depthTex || !prevDepthTex || !hizTex || !outHdrTex ||
        !motionTex || !historyHdrTex0 || !historyHdrTex1 || (need_display_tex && !displayTex)) {
        return -1;
    }

    NSMutableArray<id<MTLTexture>> *mipViews = [NSMutableArray arrayWithCapacity:hizMips];
    for (uint32_t mip = 0; mip < hizMips; ++mip) {
        id<MTLTexture> view = [hizTex newTextureViewWithPixelFormat:MTLPixelFormatR32Float
                                                        textureType:MTLTextureType2D
                                                             levels:NSMakeRange(mip, 1)
                                                             slices:NSMakeRange(0, 1)];
        if (!view) {
            return -1;
        }
        [mipViews addObject:view];
    }

    m.visTex = visTex;
    m.depthTex = depthTex;
    m.prevDepthTex = prevDepthTex;
    m.hizTex = hizTex;
    m.hizMipViews = mipViews;
    m.outHdrTex = outHdrTex;
    m.motionTex = motionTex;
    m.historyHdrTex0 = historyHdrTex0;
    m.historyHdrTex1 = historyHdrTex1;
    m.displayTex = displayTex;
    m.rtWidth = width;
    m.rtHeight = height;
    m.hizWidth = hizW;
    m.hizHeight = hizH;
    m.hizMipCount = hizMips;
    dev->hiz_history_valid = 0u;
    vein_taa_history_reset(&dev->taa_state);
    return 0;
}

VeinGpuDevice *vein_gpu_create(VeinDeviceCaps *out_caps) {
    @autoreleasepool {
        id<MTLDevice> mtl = MTLCreateSystemDefaultDevice();
        if (!mtl) {
            return NULL;
        }
        id<MTLCommandQueue> q = [mtl newCommandQueue];
        if (!q) {
            return NULL;
        }

        MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionGreater; // Reverse-Z
        dsd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> dss = [mtl newDepthStencilStateWithDescriptor:dsd];
        if (!dss) {
            return NULL;
        }

        const VeinDispatchIndirectArgs init_dispatch = { 0u, 1u, 1u };
        id<MTLBuffer> resetDispatchBuf = create_shared_buffer(mtl, &init_dispatch, sizeof(init_dispatch));
        id<MTLBuffer> dummyScatterCounter = create_shared_buffer(mtl, NULL, sizeof(uint32_t) * 2u);
        if (!resetDispatchBuf || !dummyScatterCounter) {
            return NULL;
        }

        VeinMetalDevice *m = [[VeinMetalDevice alloc] init];
        m.device = mtl;
        m.queue = q;
        m.reverseZDepthState = dss;
        m.resetDispatchBuf = resetDispatchBuf;
        m.dummyScatterCounter = dummyScatterCounter;

        MTLTimestamp calCpu0 = 0u, calGpu0 = 0u;
        BOOL hasSampleTimestamps = [mtl respondsToSelector:@selector(sampleTimestamps:gpuTimestamp:)];
        if (hasSampleTimestamps) {
            [mtl sampleTimestamps:&calCpu0 gpuTimestamp:&calGpu0];
        }

        if (init_metal_samplers(m) != 0 ||
            init_metal_fallback_pbr_textures(m) != 0 ||
            init_metal_fallback_m9_textures(m) != 0 ||
            ensure_metal_shadow_map(m, 1u) != 0) {
            return NULL;
        }

        // Optional stage-boundary GPU timestamp counter buffer for per-pass GPU timings.
        if ([mtl supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in mtl.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    MTLCounterSampleBufferDescriptor *csbd = [[MTLCounterSampleBufferDescriptor alloc] init];
                    csbd.counterSet = cs;
                    csbd.storageMode = MTLStorageModeShared;
                    csbd.sampleCount = VEIN_TS_SAMPLE_COUNT;
                    NSError *tsErr = nil;
                    m.tsSampleBuffer = [mtl newCounterSampleBufferWithDescriptor:csbd error:&tsErr];
                    break;
                }
            }
        }

        // Calibrate GPU timestamp tick scale once so per-pass timings never absorb untimed blit overhead.
        if (m.tsSampleBuffer != nil && hasSampleTimestamps) {
            MTLTimestamp calCpu1 = 0u, calGpu1 = 0u;
            [mtl sampleTimestamps:&calCpu1 gpuTimestamp:&calGpu1];
            if (calCpu1 <= calCpu0 || calGpu1 <= calGpu0 || (calCpu1 - calCpu0) < 100000ULL) {
                volatile uint32_t spin = 0u;
                for (uint32_t iter = 0u; iter < 64u; ++iter) {
                    for (uint32_t j = 0u; j < 4096u; ++j) {
                        spin = spin + j;
                    }
                    [mtl sampleTimestamps:&calCpu1 gpuTimestamp:&calGpu1];
                    if (calCpu1 > calCpu0 && calGpu1 > calGpu0 && (calCpu1 - calCpu0) >= 1000000ULL) {
                        break;
                    }
                }
                (void)spin;
            }
            if (calCpu1 > calCpu0 && calGpu1 > calGpu0) {
                m.tsScaleNsPerTick = (double)(calCpu1 - calCpu0) / (double)(calGpu1 - calGpu0);
            }
        }

        VeinGpuDevice *dev = (VeinGpuDevice *)calloc(1, sizeof(VeinGpuDevice));
        if (!dev) {
            return NULL;
        }
        dev->impl = CFBridgingRetain(m);

        BOOL supportsMesh = [mtl supportsFamily:MTLGPUFamilyApple7] || [mtl supportsFamily:MTLGPUFamilyMetal3];
        dev->caps.backend = VEIN_BACKEND_METAL3;
        dev->caps.supports_mesh_shaders = supportsMesh ? 1u : 0u;
        dev->caps.subgroup_width = 32u; // Apple Silicon SIMD-group width
        dev->caps.max_mesh_verts = supportsMesh ? 64u : 0u;
        dev->caps.max_mesh_tris = supportsMesh ? 124u : 0u;
        dev->caps.reverse_z = 1u;

        const char *name = mtl.name.UTF8String;
        if (name) {
            strncpy(dev->caps.device_name, name, sizeof(dev->caps.device_name) - 1u);
        }
        if (out_caps) {
            *out_caps = dev->caps;
        }
        return dev;
    }
}

void vein_gpu_destroy(VeinGpuDevice *dev) {
    if (!dev) {
        return;
    }
    @autoreleasepool {
        if (dev->impl) {
            id released = CFBridgingRelease(dev->impl);
            (void)released;
            dev->impl = NULL;
        }
    }
    free(dev);
}

int32_t vein_gpu_query_caps(const VeinGpuDevice *dev, VeinDeviceCaps *out_caps) {
    if (!dev || !out_caps) {
        return -1;
    }
    *out_caps = dev->caps;
    return 0;
}

int32_t vein_gpu_load_shaders(VeinGpuDevice *dev, const VeinShaderBundleDesc *bundle) {
    if (!dev || !dev->impl || !bundle) {
        return -1;
    }
    if (!dev->caps.supports_mesh_shaders) {
        return -2;
    }
    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;
        m.pipelinesReady = 0u;
        m.cullPso = nil;
        m.visPso = nil;
        m.hizPso = nil;
        m.shadePso = nil;
        m.synthPbrPso = nil;
        m.shadowPso = nil;
        m.scatterPso = nil;
        m.taaPso = nil;
        m.voxelGiInjectPso = nil;
        m.voxelGiSmoothPso = nil;
        m.froxelScatterPso = nil;
        m.froxelAccumPso = nil;
        m.bloomDownPso = nil;
        m.bloomUpPso = nil;
        dev->hiz_history_valid = 0u;
        vein_taa_history_reset(&dev->taa_state);
        id<MTLLibrary> cullLib = load_metal_library(m.device, bundle->cull_clusters, "cull_clusters");
        id<MTLLibrary> meshLib = load_metal_library(m.device, bundle->vis_mesh, "vis_mesh");
        id<MTLLibrary> fragLib = load_metal_library(m.device, bundle->vis_frag, "vis_frag");
        id<MTLLibrary> hizLib = load_metal_library(m.device, bundle->hiz_reduce, "hiz_reduce");
        id<MTLLibrary> shadeLib = load_metal_library(m.device, bundle->shade_visibility, "shade_visibility");
        if (!cullLib || !meshLib || !fragLib || !hizLib || !shadeLib) {
            return -1;
        }

        const uint32_t wantSynth = (bundle->synth_pbr_compute.data != NULL && bundle->synth_pbr_compute.size > 0u) ? 1u : 0u;
        const uint32_t wantShadow = (bundle->shadow_mesh.data != NULL && bundle->shadow_mesh.size > 0u) ? 1u : 0u;
        const uint32_t wantScatter = (bundle->scatter_groundcover.data != NULL && bundle->scatter_groundcover.size > 0u) ? 1u : 0u;
        const uint32_t wantTaa = (bundle->taa_resolve.data != NULL && bundle->taa_resolve.size > 0u) ? 1u : 0u;
        const uint32_t wantVgiInject = (bundle->voxel_gi_inject.data != NULL && bundle->voxel_gi_inject.size > 0u) ? 1u : 0u;
        const uint32_t wantVgiSmooth = (bundle->voxel_gi_smooth.data != NULL && bundle->voxel_gi_smooth.size > 0u) ? 1u : 0u;
        const uint32_t wantFroxelScatter = (bundle->froxel_scatter.data != NULL && bundle->froxel_scatter.size > 0u) ? 1u : 0u;
        const uint32_t wantFroxelAccum = (bundle->froxel_accumulate.data != NULL && bundle->froxel_accumulate.size > 0u) ? 1u : 0u;
        const uint32_t wantBloomDown = (bundle->bloom_downsample.data != NULL && bundle->bloom_downsample.size > 0u) ? 1u : 0u;
        const uint32_t wantBloomUp = (bundle->bloom_upsample.data != NULL && bundle->bloom_upsample.size > 0u) ? 1u : 0u;

        id<MTLLibrary> synthLib = wantSynth ? load_metal_library(m.device, bundle->synth_pbr_compute, "synth_pbr_compute") : nil;
        id<MTLLibrary> shadowLib = wantShadow ? load_metal_library(m.device, bundle->shadow_mesh, "shadow_mesh") : nil;
        id<MTLLibrary> scatterLib = wantScatter ? load_metal_library(m.device, bundle->scatter_groundcover, "scatter_groundcover") : nil;
        id<MTLLibrary> taaLib = wantTaa ? load_metal_library(m.device, bundle->taa_resolve, "taa_resolve") : nil;
        id<MTLLibrary> vgiInjectLib = wantVgiInject ? load_metal_library(m.device, bundle->voxel_gi_inject, "voxel_gi_inject") : nil;
        id<MTLLibrary> vgiSmoothLib = wantVgiSmooth ? load_metal_library(m.device, bundle->voxel_gi_smooth, "voxel_gi_smooth") : nil;
        id<MTLLibrary> froxelScatterLib = wantFroxelScatter ? load_metal_library(m.device, bundle->froxel_scatter, "froxel_scatter") : nil;
        id<MTLLibrary> froxelAccumLib = wantFroxelAccum ? load_metal_library(m.device, bundle->froxel_accumulate, "froxel_accumulate") : nil;
        id<MTLLibrary> bloomDownLib = wantBloomDown ? load_metal_library(m.device, bundle->bloom_downsample, "bloom_downsample") : nil;
        id<MTLLibrary> bloomUpLib = wantBloomUp ? load_metal_library(m.device, bundle->bloom_upsample, "bloom_upsample") : nil;
        if ((wantSynth && !synthLib) || (wantShadow && !shadowLib) ||
            (wantScatter && !scatterLib) || (wantTaa && !taaLib) ||
            (wantVgiInject && !vgiInjectLib) || (wantVgiSmooth && !vgiSmoothLib) ||
            (wantFroxelScatter && !froxelScatterLib) || (wantFroxelAccum && !froxelAccumLib) ||
            (wantBloomDown && !bloomDownLib) || (wantBloomUp && !bloomUpLib)) {
            return -1;
        }

        id<MTLFunction> cullFn = [cullLib newFunctionWithName:@"cullClustersMain"];
        id<MTLFunction> visMeshFn = [meshLib newFunctionWithName:@"visMeshletMain"];
        id<MTLFunction> visFragFn = [fragLib newFunctionWithName:@"visFragmentMain"];
        id<MTLFunction> hizFn = [hizLib newFunctionWithName:@"hizReduceMinMain"];
        id<MTLFunction> shadeFn = [shadeLib newFunctionWithName:@"shadeVisibilityMain"];
        id<MTLFunction> synthFn = wantSynth ? [synthLib newFunctionWithName:@"synthPbrMain"] : nil;
        id<MTLFunction> shadowFn = wantShadow ? [shadowLib newFunctionWithName:@"shadowMeshletMain"] : nil;
        id<MTLFunction> scatterFn = wantScatter ? [scatterLib newFunctionWithName:@"scatterGroundcoverMain"] : nil;
        id<MTLFunction> taaFn = wantTaa ? [taaLib newFunctionWithName:@"taaResolveMain"] : nil;
        id<MTLFunction> vgiInjectFn = wantVgiInject ? [vgiInjectLib newFunctionWithName:@"voxelGiInjectMain"] : nil;
        id<MTLFunction> vgiSmoothFn = wantVgiSmooth ? [vgiSmoothLib newFunctionWithName:@"voxelGiSmoothMain"] : nil;
        id<MTLFunction> froxelScatterFn = wantFroxelScatter ? [froxelScatterLib newFunctionWithName:@"froxelScatterMain"] : nil;
        id<MTLFunction> froxelAccumFn = wantFroxelAccum ? [froxelAccumLib newFunctionWithName:@"froxelAccumulateMain"] : nil;
        id<MTLFunction> bloomDownFn = wantBloomDown ? [bloomDownLib newFunctionWithName:@"bloomDownsampleMain"] : nil;
        id<MTLFunction> bloomUpFn = wantBloomUp ? [bloomUpLib newFunctionWithName:@"bloomUpsampleMain"] : nil;
        if (!cullFn || !visMeshFn || !visFragFn || !hizFn || !shadeFn ||
            (wantSynth && !synthFn) || (wantShadow && !shadowFn) ||
            (wantScatter && !scatterFn) || (wantTaa && !taaFn) ||
            (wantVgiInject && !vgiInjectFn) || (wantVgiSmooth && !vgiSmoothFn) ||
            (wantFroxelScatter && !froxelScatterFn) || (wantFroxelAccum && !froxelAccumFn) ||
            (wantBloomDown && !bloomDownFn) || (wantBloomUp && !bloomUpFn)) {
            fprintf(stderr, "vein_metal: missing entrypoint function\n");
            return -1;
        }

        NSError *err = nil;
        id<MTLComputePipelineState> cullPso = [m.device newComputePipelineStateWithFunction:cullFn error:&err];
        if (!cullPso) {
            fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(cullClustersMain) failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return -1;
        }
        err = nil;
        id<MTLComputePipelineState> hizPso = [m.device newComputePipelineStateWithFunction:hizFn error:&err];
        if (!hizPso) {
            fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(hizReduceMinMain) failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return -1;
        }
        err = nil;
        id<MTLComputePipelineState> shadePso = [m.device newComputePipelineStateWithFunction:shadeFn error:&err];
        if (!shadePso) {
            fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(shadeVisibilityMain) failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return -1;
        }

        MTLMeshRenderPipelineDescriptor *meshDesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        meshDesc.meshFunction = visMeshFn;
        meshDesc.fragmentFunction = visFragFn;
        meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
        meshDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        meshDesc.maxTotalThreadsPerMeshThreadgroup = 64;
        meshDesc.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
        err = nil;
        id<MTLRenderPipelineState> visPso = [m.device newRenderPipelineStateWithMeshDescriptor:meshDesc
                                                                                       options:MTLPipelineOptionNone
                                                                                    reflection:nil
                                                                                         error:&err];
        if (!visPso) {
            fprintf(stderr, "vein_metal: newRenderPipelineStateWithMeshDescriptor(visMeshletMain) failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return -1;
        }

        id<MTLComputePipelineState> synthPbrPso = nil;
        if (wantSynth) {
            err = nil;
            synthPbrPso = [m.device newComputePipelineStateWithFunction:synthFn error:&err];
            if (!synthPbrPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(synthPbrMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLRenderPipelineState> shadowPso = nil;
        if (wantShadow) {
            MTLMeshRenderPipelineDescriptor *shadowDesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
            shadowDesc.meshFunction = shadowFn;
            shadowDesc.fragmentFunction = nil; // Depth-only hardware rasterization
            shadowDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            shadowDesc.maxTotalThreadsPerMeshThreadgroup = 64;
            shadowDesc.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
            err = nil;
            shadowPso = [m.device newRenderPipelineStateWithMeshDescriptor:shadowDesc
                                                                   options:MTLPipelineOptionNone
                                                                reflection:nil
                                                                     error:&err];
            if (!shadowPso) {
                fprintf(stderr, "vein_metal: newRenderPipelineStateWithMeshDescriptor(shadowMeshletMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> scatterPso = nil;
        if (wantScatter) {
            err = nil;
            scatterPso = [m.device newComputePipelineStateWithFunction:scatterFn error:&err];
            if (!scatterPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(scatterGroundcoverMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> taaPso = nil;
        if (wantTaa) {
            err = nil;
            taaPso = [m.device newComputePipelineStateWithFunction:taaFn error:&err];
            if (!taaPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(taaResolveMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> voxelGiInjectPso = nil;
        if (wantVgiInject) {
            err = nil;
            voxelGiInjectPso = [m.device newComputePipelineStateWithFunction:vgiInjectFn error:&err];
            if (!voxelGiInjectPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(voxelGiInjectMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> voxelGiSmoothPso = nil;
        if (wantVgiSmooth) {
            err = nil;
            voxelGiSmoothPso = [m.device newComputePipelineStateWithFunction:vgiSmoothFn error:&err];
            if (!voxelGiSmoothPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(voxelGiSmoothMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> froxelScatterPso = nil;
        if (wantFroxelScatter) {
            err = nil;
            froxelScatterPso = [m.device newComputePipelineStateWithFunction:froxelScatterFn error:&err];
            if (!froxelScatterPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(froxelScatterMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> froxelAccumPso = nil;
        if (wantFroxelAccum) {
            err = nil;
            froxelAccumPso = [m.device newComputePipelineStateWithFunction:froxelAccumFn error:&err];
            if (!froxelAccumPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(froxelAccumulateMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> bloomDownPso = nil;
        if (wantBloomDown) {
            err = nil;
            bloomDownPso = [m.device newComputePipelineStateWithFunction:bloomDownFn error:&err];
            if (!bloomDownPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(bloomDownsampleMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        id<MTLComputePipelineState> bloomUpPso = nil;
        if (wantBloomUp) {
            err = nil;
            bloomUpPso = [m.device newComputePipelineStateWithFunction:bloomUpFn error:&err];
            if (!bloomUpPso) {
                fprintf(stderr, "vein_metal: newComputePipelineStateWithFunction(bloomUpsampleMain) failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown error");
                return -1;
            }
        }

        m.cullPso = cullPso;
        m.visPso = visPso;
        m.hizPso = hizPso;
        m.shadePso = shadePso;
        m.synthPbrPso = synthPbrPso;
        m.shadowPso = shadowPso;
        m.scatterPso = scatterPso;
        m.taaPso = taaPso;
        m.voxelGiInjectPso = voxelGiInjectPso;
        m.voxelGiSmoothPso = voxelGiSmoothPso;
        m.froxelScatterPso = froxelScatterPso;
        m.froxelAccumPso = froxelAccumPso;
        m.bloomDownPso = bloomDownPso;
        m.bloomUpPso = bloomUpPso;

        if (dev->custom_pbr_loaded == 0u) {
            if (wantSynth) {
                if (run_metal_synth_pbr_textures(m, VEIN_PBR_TEX_SIZE) != 0) {
                    return -1;
                }
            } else if (m.pbrTexSize != 1u) {
                if (init_metal_fallback_pbr_textures(m) != 0) {
                    return -1;
                }
            }
        }

        if (ensure_metal_shadow_map(m, wantShadow ? VEIN_SHADOW_MAP_SIZE : 1u) != 0) {
            return -1;
        }

        if (wantVgiInject && wantVgiSmooth) {
            if (ensure_metal_voxel_gi_resources(m) != 0) {
                return -1;
            }
        } else {
            m.vgiClipmapRawTex = nil;
            m.vgiClipmapSmoothTex = nil;
            m.vgiDummyBricksBuf = nil;
            m.vgiDummyAttrsBuf = nil;
            m.vgiCellLookupBuf = nil;
        }

        if (wantFroxelScatter && wantFroxelAccum) {
            if (ensure_metal_froxel_resources(m) != 0) {
                return -1;
            }
        } else {
            m.froxelScatterTex0 = nil;
            m.froxelScatterTex1 = nil;
            m.froxelIntegratedTex = nil;
        }

        if (!(wantBloomDown && wantBloomUp)) {
            m.bloomDownTex = nil;
            m.bloomUpTex = nil;
            m.bloomRtWidth = 0u;
            m.bloomRtHeight = 0u;
        }

        m.pipelinesReady = 1u;
        return 0;
    }
}

int32_t vein_gpu_upload_pbr_textures(
    VeinGpuDevice *dev,
    uint32_t width,
    uint32_t height,
    uint32_t layer_count,
    const uint8_t *albedo_ao_rgba8,
    const uint8_t *normal_rh_rgba8
) {
    if (!dev || !dev->impl ||
        vein_validate_pbr_texture_upload(width, height, layer_count, albedo_ao_rgba8, normal_rh_rgba8) != 0) {
        return -1;
    }
    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;
        const uint32_t mipCount = vein_compute_mip_count(width, height);

        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
        desc.textureType = MTLTextureType2DArray;
        desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.width = width;
        desc.height = height;
        desc.mipmapLevelCount = mipCount;
        desc.arrayLength = layer_count;
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;

        id<MTLTexture> albedoTex = [m.device newTextureWithDescriptor:desc];
        id<MTLTexture> normalTex = [m.device newTextureWithDescriptor:desc];
        if (!albedoTex || !normalTex) {
            return -1;
        }

        const NSUInteger bytesPerRow = (NSUInteger)width * 4u;
        const NSUInteger bytesPerImage = bytesPerRow * (NSUInteger)height;
        const size_t arrayBytes = (size_t)bytesPerImage * (size_t)layer_count;

        id<MTLBuffer> stagingA = create_shared_buffer(m.device, albedo_ao_rgba8, arrayBytes);
        id<MTLBuffer> stagingN = create_shared_buffer(m.device, normal_rh_rgba8, arrayBytes);
        if (!stagingA || !stagingN) {
            return -1;
        }

        id<MTLCommandBuffer> cmdBuf = [m.queue commandBuffer];
        if (!cmdBuf) {
            return -1;
        }
        {
            id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
            for (uint32_t layer = 0u; layer < layer_count; ++layer) {
                const NSUInteger offset = (NSUInteger)layer * bytesPerImage;
                [blit copyFromBuffer:stagingA
                        sourceOffset:offset
                   sourceBytesPerRow:bytesPerRow
                 sourceBytesPerImage:bytesPerImage
                          sourceSize:MTLSizeMake(width, height, 1u)
                           toTexture:albedoTex
                    destinationSlice:layer
                    destinationLevel:0u
                   destinationOrigin:MTLOriginMake(0u, 0u, 0u)];
                [blit copyFromBuffer:stagingN
                        sourceOffset:offset
                   sourceBytesPerRow:bytesPerRow
                 sourceBytesPerImage:bytesPerImage
                          sourceSize:MTLSizeMake(width, height, 1u)
                           toTexture:normalTex
                    destinationSlice:layer
                    destinationLevel:0u
                   destinationOrigin:MTLOriginMake(0u, 0u, 0u)];
            }
            if (mipCount > 1u) {
                [blit generateMipmapsForTexture:albedoTex];
                [blit generateMipmapsForTexture:normalTex];
            }
            [blit endEncoding];
        }

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "vein_metal: vein_gpu_upload_pbr_textures failed: %s\n",
                    cmdBuf.error ? cmdBuf.error.localizedDescription.UTF8String : "unknown error");
            return -1;
        }

        m.albedoAoTex = albedoTex;
        m.normalRhTex = normalTex;
        m.pbrTexSize = width;
        dev->custom_pbr_loaded = 1u;
        vein_taa_history_reset(&dev->taa_state);
        return 0;
    }
}

VeinGpuScene *vein_gpu_upload_scene(VeinGpuDevice *dev, const VeinSceneUploadDesc *desc) {
    if (!dev || !dev->impl || vein_validate_scene_upload(desc) != 0) {
        return NULL;
    }

    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;

        const VeinCullWorkItem *work_ptr = NULL;
        uint32_t work_count = 0u;
        VeinCullWorkItem *auto_work = NULL;
        if (vein_prepare_work_items(desc, &work_ptr, &work_count, &auto_work) != 0) {
            return NULL;
        }

        const uint32_t hw_mesh_cap = vein_compute_mesh_grid_capacity(
            VEIN_METAL_MAX_MESH_GRID_AXIS,
            VEIN_METAL_MAX_MESH_GRID_AXIS,
            VEIN_METAL_APPLE9_MAX_MESH_GROUPS);
        uint32_t max_vis = vein_clamp_max_visible_clusters(desc->max_visible_clusters, work_count, hw_mesh_cap);

        VeinMetalScene *s = [[VeinMetalScene alloc] init];
        s.instanceCount = desc->instance_count;
        s.instanceCapacity = desc->instance_count;
        s.clusterCount = desc->cluster_count;
        s.workItemCount = work_count;
        s.shadowWorkCount = vein_compute_shadow_work_prefix(
            desc->instances, desc->instance_count, work_ptr, work_count);
        s.workCapacity = work_count;
        s.maxVisibleClusters = max_vis;
        s.instances = create_shared_buffer(m.device, desc->instances, (size_t)desc->instance_count * sizeof(VeinInstanceGpu));
        s.clusters = create_shared_buffer(m.device, desc->clusters, (size_t)desc->cluster_count * sizeof(VeinClusterHeader));
        s.workItems = create_shared_buffer(m.device, work_ptr, (size_t)work_count * sizeof(VeinCullWorkItem));
        s.vertices = create_shared_buffer(m.device, desc->vertices, (size_t)desc->vertex_count * sizeof(VeinClusterVertex));
        s.triangles = create_shared_buffer(m.device, desc->triangles, (size_t)desc->triangle_count * sizeof(uint32_t));
        s.visibleOut = create_shared_buffer(m.device, NULL, (size_t)max_vis * sizeof(VeinVisibleCluster));
        s.meshDispatchArgs = create_shared_buffer(m.device, NULL, sizeof(VeinDispatchIndirectArgs));
        // Mesh-only devices never write fallback args (emit_indexed_fallback == 0u), so bind a 1-element dummy buffer.
        s.indexedFallbackArgs = create_shared_buffer(m.device, NULL, sizeof(VeinDrawIndexedIndirectArgs));
        s.rawCounter = create_shared_buffer(m.device, NULL, sizeof(uint32_t));

        free(auto_work);

        if (!s.instances || !s.clusters || !s.workItems || !s.vertices || !s.triangles ||
            !s.visibleOut || !s.meshDispatchArgs || !s.indexedFallbackArgs || !s.rawCounter) {
            return NULL;
        }

        VeinGpuScene *scene = (VeinGpuScene *)calloc(1, sizeof(VeinGpuScene));
        if (!scene) {
            return NULL;
        }
        scene->impl = CFBridgingRetain(s);
        return scene;
    }
}

int32_t vein_gpu_configure_groundcover(
    VeinGpuDevice *dev,
    VeinGpuScene *scene,
    const VeinGroundcoverDesc *desc
) {
    if (!dev || !dev->impl || !scene || !scene->impl) {
        return -1;
    }
    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;
        VeinMetalScene *s = (__bridge VeinMetalScene *)scene->impl;
        if (vein_validate_groundcover_desc(desc, s.clusterCount) != 0 ||
            desc->instance_base > s.instanceCount ||
            desc->work_base > s.workItemCount) {
            return -1;
        }

        const uint32_t species_slots = (desc->species_count < VEIN_SCATTER_MIN_SPECIES)
            ? VEIN_SCATTER_MIN_SPECIES
            : desc->species_count;
        VeinGroundcoverSpecies *species_padded =
            (VeinGroundcoverSpecies *)calloc(species_slots, sizeof(VeinGroundcoverSpecies));
        if (!species_padded) {
            return -1;
        }
        for (uint32_t i = 0u; i < species_slots; ++i) {
            species_padded[i] = desc->species[i % desc->species_count];
        }

        MTLTextureDescriptor *texDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                               width:desc->terrain_res
                                                              height:desc->terrain_res
                                                           mipmapped:NO];
        texDesc.usage = MTLTextureUsageShaderRead;
        texDesc.storageMode = MTLStorageModeShared;
        id<MTLTexture> terrainTex = [m.device newTextureWithDescriptor:texDesc];
        id<MTLBuffer> speciesBuf = create_shared_buffer(
            m.device, species_padded, (size_t)species_slots * sizeof(VeinGroundcoverSpecies));
        id<MTLBuffer> dispatchBuf = create_shared_buffer(m.device, NULL, sizeof(VeinDispatchIndirectArgs));
        id<MTLBuffer> countersBuf = create_shared_buffer(m.device, NULL, sizeof(uint32_t) * 2u);
        free(species_padded);

        if (!terrainTex || !speciesBuf || !dispatchBuf || !countersBuf) {
            return -1;
        }

        [terrainTex replaceRegion:MTLRegionMake2D(0u, 0u, desc->terrain_res, desc->terrain_res)
                      mipmapLevel:0u
                        withBytes:desc->terrain_height_normals_rgba32f
                      bytesPerRow:(NSUInteger)desc->terrain_res * 4u * sizeof(float)];

        // Grow scene buffers if desc->capacity exceeds the initial static scene upload.
        if (desc->capacity > s.instanceCapacity) {
            id<MTLBuffer> grownInst = create_shared_buffer(
                m.device, NULL, (size_t)desc->capacity * sizeof(VeinInstanceGpu));
            if (!grownInst) {
                return -1;
            }
            if (s.instanceCount > 0u && s.instances != nil) {
                memcpy(grownInst.contents, s.instances.contents,
                       (size_t)s.instanceCount * sizeof(VeinInstanceGpu));
            }
            s.instances = grownInst;
            s.instanceCapacity = desc->capacity;
        }
        if (desc->capacity > s.workCapacity) {
            id<MTLBuffer> grownWork = create_shared_buffer(
                m.device, NULL, (size_t)desc->capacity * sizeof(VeinCullWorkItem));
            if (!grownWork) {
                return -1;
            }
            if (s.workItemCount > 0u && s.workItems != nil) {
                memcpy(grownWork.contents, s.workItems.contents,
                       (size_t)s.workItemCount * sizeof(VeinCullWorkItem));
            }
            s.workItems = grownWork;
            s.workCapacity = desc->capacity;
        }
        const uint32_t inst_room = desc->capacity - desc->instance_base;
        const uint32_t work_room = desc->capacity - desc->work_base;
        const uint32_t max_emit = (inst_room < work_room) ? inst_room : work_room;
        const uint32_t max_total_work = desc->work_base + max_emit;
        const uint32_t hw_mesh_cap = vein_compute_mesh_grid_capacity(
            VEIN_METAL_MAX_MESH_GRID_AXIS,
            VEIN_METAL_MAX_MESH_GRID_AXIS,
            VEIN_METAL_APPLE9_MAX_MESH_GROUPS);
        uint32_t needed_max_vis = vein_clamp_max_visible_clusters(max_total_work, max_total_work, hw_mesh_cap);
        if (needed_max_vis > s.maxVisibleClusters) {
            id<MTLBuffer> newVis = create_shared_buffer(
                m.device, NULL, (size_t)needed_max_vis * sizeof(VeinVisibleCluster));
            if (!newVis) {
                return -1;
            }
            s.visibleOut = newVis;
            s.maxVisibleClusters = needed_max_vis;
        }

        VeinTerrainMetaUniforms terrainMeta;
        vein_fill_terrain_meta_uniforms(
            &terrainMeta, desc->origin_x, desc->origin_z, desc->inv_step, desc->terrain_res);
        s.gcTerrainField = terrainTex;
        s.gcSpecies = speciesBuf;
        s.gcDispatchArgs = dispatchBuf;
        s.gcCounters = countersBuf;
        s.gcTerrainMeta = terrainMeta;
        s.gcInstanceBase = desc->instance_base;
        s.gcWorkBase = desc->work_base;
        s.gcCapacity = desc->capacity;
        s.gcSeed = desc->seed;
        s.gcEnabled = 1u;

        if (dev->taa_state.last_scene == scene) {
            dev->hiz_history_valid = 0u;
            vein_taa_history_reset(&dev->taa_state);
        }
        return 0;
    }
}

int32_t vein_gpu_upload_voxels(
    VeinGpuDevice *dev,
    VeinGpuScene *scene,
    const VeinVoxelBrickHeader *bricks,
    uint32_t brick_count,
    const uint64_t *attrs,
    uint32_t attr_count
) {
    if (!dev || !dev->impl || !scene || !scene->impl ||
        vein_validate_voxel_upload(bricks, brick_count, attrs, attr_count) != 0) {
        return -1;
    }
    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;
        VeinMetalScene *s = (__bridge VeinMetalScene *)scene->impl;

        free(s.voxelBricksCpu);
        s.voxelBricksCpu = NULL;
        s.voxelBricks = nil;
        s.voxelAttrs = nil;
        s.voxelBrickCount = 0u;
        s.voxelAttrCount = 0u;

        if (brick_count == 0u) {
            if (dev->taa_state.last_scene == scene) {
                dev->hiz_history_valid = 0u;
                vein_taa_history_reset(&dev->taa_state);
            }
            return 0;
        }

        VeinVoxelBrickHeader *cpuCopy =
            (VeinVoxelBrickHeader *)malloc((size_t)brick_count * sizeof(VeinVoxelBrickHeader));
        if (!cpuCopy) {
            return -1;
        }
        memcpy(cpuCopy, bricks, (size_t)brick_count * sizeof(VeinVoxelBrickHeader));

        id<MTLBuffer> bricksBuf = create_shared_buffer(
            m.device, bricks, (size_t)brick_count * sizeof(VeinVoxelBrickHeader));
        id<MTLBuffer> attrsBuf = create_shared_buffer(
            m.device, attrs, (size_t)attr_count * sizeof(uint64_t));
        if (!bricksBuf || !attrsBuf) {
            free(cpuCopy);
            return -1;
        }

        s.voxelBricksCpu = cpuCopy;
        s.voxelBricks = bricksBuf;
        s.voxelAttrs = attrsBuf;
        s.voxelBrickCount = brick_count;
        s.voxelAttrCount = attr_count;
        if (dev->taa_state.last_scene == scene) {
            dev->hiz_history_valid = 0u;
            vein_taa_history_reset(&dev->taa_state);
        }
        return 0;
    }
}

void vein_gpu_destroy_scene(VeinGpuDevice *dev, VeinGpuScene *scene) {
    if (dev && dev->taa_state.last_scene == scene) {
        dev->hiz_history_valid = 0u;
        vein_taa_history_reset(&dev->taa_state);
    }
    if (!scene) {
        return;
    }
    @autoreleasepool {
        if (scene->impl) {
            id released = CFBridgingRelease(scene->impl);
            (void)released;
            scene->impl = NULL;
        }
    }
    free(scene);
}

static int32_t metal_render_frame(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinCamera *camera,
    uint32_t width,
    uint32_t height,
    uint32_t debug_view,
    uint8_t *out_rgba8,
    VeinFrameTimings *out_timings,
    id<CAMetalDrawable> drawable
) {
    if (!dev || !dev->impl || !scene || !scene->impl || !camera || width == 0u || height == 0u) {
        return -1;
    }

    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;
        VeinMetalScene *s = (__bridge VeinMetalScene *)scene->impl;
        if (!m.pipelinesReady) {
            return -1;
        }
        if (drawable != nil) {
            if (m.taaPso == nil || drawable.texture == nil ||
                drawable.texture.width != width || drawable.texture.height != height) {
                return -1;
            }
        }
        if (ensure_metal_render_targets(dev, m, width, height, (drawable == nil)) != 0) {
            return -1;
        }

        // Reset shared indirect dispatch args and atomic counter (unified memory).
        VeinDispatchIndirectArgs *dispatchArgs = (VeinDispatchIndirectArgs *)s.meshDispatchArgs.contents;
        dispatchArgs->x = 0u;
        dispatchArgs->y = 1u;
        dispatchArgs->z = 1u;
        *(uint32_t *)s.rawCounter.contents = 0u;

        const uint32_t force_reset = vein_taa_should_reset(&dev->taa_state, camera, scene, debug_view);
        const uint32_t build_hiz = (camera->enable_hiz != 0u && debug_view == 0u) ? 1u : 0u;
        const uint32_t cull_use_hiz =
            (build_hiz != 0u && dev->hiz_history_valid != 0u && force_reset == 0u &&
             vein_hiz_camera_matches(dev->hiz_prev_view, dev->hiz_prev_proj, camera->view, camera->proj_params) != 0u)
                ? 1u
                : 0u;
        const uint32_t enable_csm = (m.shadowPso != nil) ? 1u : 0u;
        const uint32_t enable_taa = (m.taaPso != nil) ? 1u : 0u;
        const uint32_t enable_scatter = (s.gcEnabled != 0u && m.scatterPso != nil) ? 1u : 0u;
        const uint32_t enable_vgi = (m.voxelGiInjectPso != nil &&
                                     m.voxelGiSmoothPso != nil &&
                                     m.vgiClipmapSmoothTex != nil &&
                                     s.voxelBrickCount > 0u &&
                                     debug_view == 0u) ? 1u : 0u;
        const uint32_t enable_froxel = (m.froxelScatterPso != nil &&
                                        m.froxelAccumPso != nil &&
                                        m.froxelIntegratedTex != nil &&
                                        debug_view == 0u) ? 1u : 0u;
        const uint32_t enable_bloom = (enable_taa != 0u &&
                                       debug_view == 0u &&
                                       m.bloomDownPso != nil &&
                                       m.bloomUpPso != nil) ? 1u : 0u;

        if (enable_bloom != 0u && ensure_metal_bloom_targets(m, width, height) != 0) {
            return -1;
        }

        if (enable_scatter != 0u) {
            VeinDispatchIndirectArgs *scArgs = (VeinDispatchIndirectArgs *)s.gcDispatchArgs.contents;
            scArgs->x = (s.gcWorkBase + 63u) / 64u;
            scArgs->y = 1u;
            scArgs->z = 1u;
            uint32_t *scCounters = (uint32_t *)s.gcCounters.contents;
            scCounters[0] = 0u;
            scCounters[1] = 0u;
        }

        const uint32_t histReset = force_reset;

        // Automatic 8-frame Halton(2, 3) sub-pixel jitter when TAA is active and caller didn't pre-jitter.
        float curJitter[2] = { 0.0f, 0.0f };
        vein_extract_taa_jitter_col_major(camera->view, camera->view_proj, width, height, &curJitter[0], &curJitter[1]);
        float activeVP[16];
        memcpy(activeVP, camera->view_proj, sizeof(activeVP));
        if (enable_taa != 0u && debug_view == 0u &&
            fabsf(curJitter[0]) < 1e-7f && fabsf(curJitter[1]) < 1e-7f) {
            const uint32_t jitterFrameIdx = histReset ? 0u : dev->taa_state.frame_index;
            vein_halton_jitter_8(jitterFrameIdx, width, height, &curJitter[0], &curJitter[1]);
            vein_apply_taa_jitter_to_vp_col_major(camera->view_proj, curJitter[0], curJitter[1], activeVP);
        }

        VeinCsmCascades csm;
        vein_compute_csm_cascades(camera, m.shadowMapSize, enable_csm, &csm);

        const uint32_t csmWorkLimit = enable_scatter ? s.gcWorkBase : s.workItemCount;
        const uint32_t csmWorkCount = (s.shadowWorkCount < csmWorkLimit) ? s.shadowWorkCount : csmWorkLimit;
        const uint32_t mainWorkCount = enable_scatter
            ? (VEIN_CULL_DYNAMIC_WORK_FLAG | s.gcWorkBase)
            : s.workItemCount;

        VeinCullUniforms cullU;
        vein_fill_cull_uniforms(
            &cullU, camera, mainWorkCount, s.maxVisibleClusters,
            m.hizWidth, m.hizHeight, m.hizMipCount, cull_use_hiz, 0u);
        cullU.disable_normal_cone = 0u;

        VeinViewUniforms viewU;
        vein_fill_view_uniforms(&viewU, camera, s.maxVisibleClusters);
        memcpy(viewU.view_proj, activeVP, sizeof(viewU.view_proj));

        VeinShadeUniforms shadeU;
        vein_fill_shade_uniforms(&shadeU, camera, width, height, debug_view);
        memcpy(shadeU.view_proj, activeVP, sizeof(shadeU.view_proj));
        vein_apply_csm_to_shade_uniforms(&shadeU, &csm);

        VeinTaaUniforms taaU;
        vein_fill_taa_uniforms(&taaU, &dev->taa_state, camera, activeVP, curJitter, scene, width, height, debug_view);
        taaU.reset = vein_pack_taa_flags(
            (!enable_taa || (taaU.reset & VEIN_TAA_RESET_BIT) != 0u) ? 1u : 0u,
            enable_bloom,
            camera->mood);

        const uint32_t m9Reset = histReset;
        const uint32_t m9Frame = m9Reset ? 0u : dev->taa_state.frame_index;
        VeinM9Uniforms m9U;
        vein_fill_m9_uniforms(
            &m9U, camera, m9Frame,
            enable_vgi,
            enable_froxel,
            m9Reset);

        VeinScatterUniforms scatterU;
        if (enable_scatter != 0u) {
            vein_fill_scatter_uniforms(
                &scatterU, camera, s.gcInstanceBase, s.gcWorkBase, s.gcCapacity, s.gcSeed);
        }

        id<MTLCommandBuffer> cmdBuf = [m.queue commandBuffer];
        if (!cmdBuf) {
            return -1;
        }

        // Pass 0: 3-cascade Reverse-Z CSM depth-only meshlet passes (when shadow_mesh is loaded).
        if (enable_csm != 0u) {
            for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
                {
                    MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor];
                    if (c == 0u && m.tsSampleBuffer) {
                        bpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                        bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 10;
                        bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = MTLCounterDontSample;
                    }
                    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoderWithDescriptor:bpd];
                    [blit copyFromBuffer:m.resetDispatchBuf
                            sourceOffset:0u
                                toBuffer:s.meshDispatchArgs
                       destinationOffset:0u
                                    size:sizeof(VeinDispatchIndirectArgs)];
                    [blit fillBuffer:s.rawCounter range:NSMakeRange(0u, sizeof(uint32_t)) value:0u];
                    [blit endEncoding];
                }

                VeinCullUniforms csmCullU;
                vein_fill_csm_cull_uniforms(&csmCullU, &cullU, &csm, c, csmWorkCount);

                VeinViewUniforms csmViewU = viewU;
                memcpy(csmViewU.view_proj, csm.light_vp[c], sizeof(csmViewU.view_proj));

                {
                    id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoder];
                    if (csmWorkCount > 0u) {
                        [cenc setComputePipelineState:m.cullPso];
                        [cenc setBytes:&csmCullU length:sizeof(csmCullU) atIndex:0];
                        [cenc setBuffer:s.instances offset:0 atIndex:1];
                        [cenc setBuffer:s.clusters offset:0 atIndex:2];
                        [cenc setBuffer:s.workItems offset:0 atIndex:3];
                        [cenc setBuffer:s.visibleOut offset:0 atIndex:4];
                        [cenc setBuffer:s.meshDispatchArgs offset:0 atIndex:5];
                        [cenc setBuffer:s.indexedFallbackArgs offset:0 atIndex:6];
                        [cenc setBuffer:s.rawCounter offset:0 atIndex:7];
                        [cenc setBuffer:m.dummyScatterCounter offset:0 atIndex:8];
                        [cenc setTexture:m.hizTex atIndex:0];
                        [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(csmWorkCount, 64u), 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    [cenc endEncoding];
                }

                {
                    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    rpd.depthAttachment.texture = m.shadowMapTex;
                    rpd.depthAttachment.slice = c;
                    rpd.depthAttachment.loadAction = MTLLoadActionClear;
                    rpd.depthAttachment.storeAction = MTLStoreActionStore;
                    rpd.depthAttachment.clearDepth = 0.0;

                    id<MTLRenderCommandEncoder> renc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
                    MTLViewport vp = { 0.0, 0.0, (double)m.shadowMapSize, (double)m.shadowMapSize, 0.0, 1.0 };
                    [renc setViewport:vp];
                    [renc setCullMode:MTLCullModeNone];
                    [renc setDepthStencilState:m.reverseZDepthState];
                    [renc setRenderPipelineState:m.shadowPso];
                    [renc setMeshBytes:&csmViewU length:sizeof(csmViewU) atIndex:0];
                    [renc setMeshBuffer:s.instances offset:0 atIndex:1];
                    [renc setMeshBuffer:s.clusters offset:0 atIndex:2];
                    [renc setMeshBuffer:s.visibleOut offset:0 atIndex:3];
                    [renc setMeshBuffer:s.vertices offset:0 atIndex:4];
                    [renc setMeshBuffer:s.triangles offset:0 atIndex:5];
                    [renc setMeshBuffer:s.rawCounter offset:0 atIndex:6];
                    [renc drawMeshThreadgroupsWithIndirectBuffer:s.meshDispatchArgs
                                            indirectBufferOffset:0
                                     threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                       threadsPerMeshThreadgroup:MTLSizeMake(64, 1, 1)];
                    [renc endEncoding];
                }
            }

            // Reset indirect dispatch args + counter on GPU timeline before Pass 1 (main camera cull).
            MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor];
            if (m.tsSampleBuffer) {
                bpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = MTLCounterDontSample;
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 11;
            }
            id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoderWithDescriptor:bpd];
            [blit copyFromBuffer:m.resetDispatchBuf
                    sourceOffset:0u
                        toBuffer:s.meshDispatchArgs
               destinationOffset:0u
                            size:sizeof(VeinDispatchIndirectArgs)];
            [blit fillBuffer:s.rawCounter range:NSMakeRange(0u, sizeof(uint32_t)) value:0u];
            [blit endEncoding];
        }

        // Pass 0.5: scatterGroundcoverMain into s.instances + s.workItems + s.gcDispatchArgs.
        // Separate compute encoder establishes Metal's inter-pass compute/indirect memory barrier.
        if (enable_scatter != 0u) {
            VeinTerrainMetaUniforms terrainMetaU = s.gcTerrainMeta;
            MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
            if (m.tsSampleBuffer) {
                cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 8;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 9;
            }
            id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
            [cenc setComputePipelineState:m.scatterPso];
            [cenc setBytes:&scatterU length:sizeof(scatterU) atIndex:0];
            [cenc setBuffer:s.gcSpecies offset:0 atIndex:1];
            [cenc setBuffer:s.instances offset:0 atIndex:2];
            [cenc setBuffer:s.workItems offset:0 atIndex:3];
            [cenc setBuffer:s.gcDispatchArgs offset:0 atIndex:4];
            [cenc setBuffer:s.gcCounters offset:0 atIndex:5];
            [cenc setBytes:&terrainMetaU length:sizeof(terrainMetaU) atIndex:6];
            [cenc setTexture:s.gcTerrainField atIndex:0];
            [cenc dispatchThreadgroups:MTLSizeMake(VEIN_SCATTER_THREADGROUPS, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [cenc endEncoding];
        }

        // Pass 1: cullClustersMain (static + GPU-scattered groundcover in one dispatch)
        {
            MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
            if (m.tsSampleBuffer) {
                cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
            }
            id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
            if (enable_scatter != 0u || s.workItemCount > 0u) {
                [cenc setComputePipelineState:m.cullPso];
                [cenc setBytes:&cullU length:sizeof(cullU) atIndex:0];
                [cenc setBuffer:s.instances offset:0 atIndex:1];
                [cenc setBuffer:s.clusters offset:0 atIndex:2];
                [cenc setBuffer:s.workItems offset:0 atIndex:3];
                [cenc setBuffer:s.visibleOut offset:0 atIndex:4];
                [cenc setBuffer:s.meshDispatchArgs offset:0 atIndex:5];
                [cenc setBuffer:s.indexedFallbackArgs offset:0 atIndex:6];
                [cenc setBuffer:s.rawCounter offset:0 atIndex:7];
                [cenc setBuffer:(enable_scatter ? s.gcCounters : m.dummyScatterCounter) offset:0 atIndex:8];
                [cenc setTexture:m.hizTex atIndex:0];
                if (enable_scatter != 0u) {
                    [cenc dispatchThreadgroupsWithIndirectBuffer:s.gcDispatchArgs
                                            indirectBufferOffset:0
                                           threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(s.workItemCount, 64u), 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            [cenc endEncoding];
        }

        // Pass 2: visMeshletMain + visFragmentMain (Reverse-Z D32Float clear 0.0 + R32Uint vis buffer)
        {
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = m.visTex;
            rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            rpd.depthAttachment.texture = m.depthTex;
            rpd.depthAttachment.loadAction = MTLLoadActionClear;
            rpd.depthAttachment.storeAction = MTLStoreActionStore;
            rpd.depthAttachment.clearDepth = 0.0;
            if (m.tsSampleBuffer) {
                rpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = 2;
                rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = 3;
            }

            id<MTLRenderCommandEncoder> renc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
            MTLViewport vp = { 0.0, 0.0, (double)width, (double)height, 0.0, 1.0 };
            [renc setViewport:vp];
            [renc setCullMode:MTLCullModeNone];
            [renc setDepthStencilState:m.reverseZDepthState];
            [renc setRenderPipelineState:m.visPso];
            [renc setMeshBytes:&viewU length:sizeof(viewU) atIndex:0];
            [renc setMeshBuffer:s.instances offset:0 atIndex:1];
            [renc setMeshBuffer:s.clusters offset:0 atIndex:2];
            [renc setMeshBuffer:s.visibleOut offset:0 atIndex:3];
            [renc setMeshBuffer:s.vertices offset:0 atIndex:4];
            [renc setMeshBuffer:s.triangles offset:0 atIndex:5];
            [renc setMeshBuffer:s.rawCounter offset:0 atIndex:6];
            [renc drawMeshThreadgroupsWithIndirectBuffer:s.meshDispatchArgs
                                    indirectBufferOffset:0
                             threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                               threadsPerMeshThreadgroup:MTLSizeMake(64, 1, 1)];
            [renc endEncoding];
        }

        // Pass 3: hizReduceMinMain mip pyramid (skipped when Hi-Z is disabled)
        if (build_hiz != 0u) {
            MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
            if (m.tsSampleBuffer) {
                cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 4;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 5;
            }
            id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
            [cenc setComputePipelineState:m.hizPso];
            uint32_t sw = width;
            uint32_t sh = height;
            for (uint32_t mip = 0; mip < m.hizMipCount; ++mip) {
                uint32_t dw = (mip == 0u) ? m.hizWidth : (sw > 1u ? (sw >> 1u) : 1u);
                uint32_t dh = (mip == 0u) ? m.hizHeight : (sh > 1u ? (sh >> 1u) : 1u);
                VeinHiZUniforms hu = { sw, sh, dw, dh };
                id<MTLTexture> srcTex = (mip == 0u) ? m.depthTex : m.hizMipViews[mip - 1u];
                id<MTLTexture> dstTex = m.hizMipViews[mip];
                [cenc setBytes:&hu length:sizeof(hu) atIndex:0];
                [cenc setTexture:srcTex atIndex:0];
                [cenc setTexture:dstTex atIndex:1];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(dw, 8u), vein_div_ceil_u32(dh, 8u), 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                if (mip + 1u < m.hizMipCount) {
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                }
                sw = dw;
                sh = dh;
            }
            [cenc endEncoding];
        }

        // Pass 3.5a: Optional M9 2-cascade Voxel GI injection + 6-neighbor diffusion
        if (enable_vgi != 0u) {
            vein_build_voxel_gi_lookup(
                s.voxelBricksCpu, s.voxelBrickCount, &m9U,
                (uint32_t *)m.vgiCellLookupBuf.contents);
            {
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                if (m.tsSampleBuffer) {
                    cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 12;
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = MTLCounterDontSample;
                }
                id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
                [cenc setComputePipelineState:m.voxelGiInjectPso];
                [cenc setBytes:&shadeU length:sizeof(shadeU) atIndex:0];
                [cenc setBytes:&m9U length:sizeof(m9U) atIndex:1];
                [cenc setBuffer:(s.voxelBricks ? s.voxelBricks : m.vgiDummyBricksBuf) offset:0 atIndex:2];
                [cenc setBuffer:(s.voxelAttrs ? s.voxelAttrs : m.vgiDummyAttrsBuf) offset:0 atIndex:3];
                [cenc setBuffer:m.vgiCellLookupBuf offset:0 atIndex:4];
                [cenc setTexture:m.vgiClipmapRawTex atIndex:0];
                [cenc setTexture:m.shadowMapTex atIndex:2];
                [cenc setSamplerState:m.shadowCmpSampler atIndex:0];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
                                                       vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
                                                       vein_div_ceil_u32(VEIN_VOXEL_GI_DEPTH, 4u))
                     threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                [cenc endEncoding];
            }
            {
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                if (m.tsSampleBuffer) {
                    cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = MTLCounterDontSample;
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 13;
                }
                id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
                [cenc setComputePipelineState:m.voxelGiSmoothPso];
                [cenc setTexture:m.vgiClipmapSmoothTex atIndex:0];
                [cenc setTexture:m.vgiClipmapRawTex atIndex:1];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
                                                       vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
                                                       vein_div_ceil_u32(VEIN_VOXEL_GI_DEPTH, 4u))
                     threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                [cenc endEncoding];
            }
        }

        // Pass 3.5b: Optional M9 160x90x64 Froxel volumetric scatter + Beer-Lambert front-to-back integration
        if (enable_froxel != 0u) {
            id<MTLTexture> readFroxelTex = (dev->taa_state.history_idx & 1u) ? m.froxelScatterTex1 : m.froxelScatterTex0;
            id<MTLTexture> writeFroxelTex = (dev->taa_state.history_idx & 1u) ? m.froxelScatterTex0 : m.froxelScatterTex1;
            {
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                if (m.tsSampleBuffer) {
                    cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 14;
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = MTLCounterDontSample;
                }
                id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
                [cenc setComputePipelineState:m.froxelScatterPso];
                [cenc setBytes:&shadeU length:sizeof(shadeU) atIndex:0];
                [cenc setBytes:&m9U length:sizeof(m9U) atIndex:1];
                [cenc setBytes:&taaU length:sizeof(taaU) atIndex:2];
                [cenc setTexture:readFroxelTex atIndex:0];
                [cenc setTexture:writeFroxelTex atIndex:1];
                [cenc setTexture:m.shadowMapTex atIndex:4];
                [cenc setSamplerState:m.linearClampSampler atIndex:0];
                [cenc setSamplerState:m.shadowCmpSampler atIndex:1];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(VEIN_FROXEL_WIDTH, 4u),
                                                       vein_div_ceil_u32(VEIN_FROXEL_HEIGHT, 4u),
                                                       vein_div_ceil_u32(VEIN_FROXEL_DEPTH, 4u))
                     threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                [cenc endEncoding];
            }
            {
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                if (m.tsSampleBuffer) {
                    cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = MTLCounterDontSample;
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 15;
                }
                id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
                [cenc setComputePipelineState:m.froxelAccumPso];
                [cenc setBytes:&m9U length:sizeof(m9U) atIndex:1];
                [cenc setBytes:&taaU length:sizeof(taaU) atIndex:2];
                [cenc setTexture:writeFroxelTex atIndex:2];
                [cenc setTexture:m.froxelIntegratedTex atIndex:3];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(VEIN_FROXEL_WIDTH, 8u),
                                                       vein_div_ceil_u32(VEIN_FROXEL_HEIGHT, 8u),
                                                       1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc endEncoding];
            }
        }

        // Pass 4: shadeVisibilityMain -> linear RGBA16Float HDR + RG16Float motion vectors
        // (buffers 0..7, textures 0..8, samplers 0..2)
        {
            MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
            if (m.tsSampleBuffer) {
                cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 6;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 7;
            }
            id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
            [cenc setComputePipelineState:m.shadePso];
            [cenc setBytes:&shadeU length:sizeof(shadeU) atIndex:0];
            [cenc setBuffer:s.instances offset:0 atIndex:1];
            [cenc setBuffer:s.clusters offset:0 atIndex:2];
            [cenc setBuffer:s.visibleOut offset:0 atIndex:3];
            [cenc setBuffer:s.vertices offset:0 atIndex:4];
            [cenc setBuffer:s.triangles offset:0 atIndex:5];
            [cenc setBytes:&taaU length:sizeof(taaU) atIndex:6];
            [cenc setBytes:&m9U length:sizeof(m9U) atIndex:7];
            [cenc setTexture:m.visTex atIndex:0];
            [cenc setTexture:m.depthTex atIndex:1];
            [cenc setTexture:m.outHdrTex atIndex:2];
            [cenc setTexture:m.shadowMapTex atIndex:3];
            [cenc setTexture:m.albedoAoTex atIndex:4];
            [cenc setTexture:m.normalRhTex atIndex:5];
            [cenc setTexture:m.motionTex atIndex:6];
            [cenc setTexture:(enable_vgi != 0u ? m.vgiClipmapSmoothTex : m.fallback3dZeroTex) atIndex:7];
            [cenc setTexture:(enable_froxel != 0u ? m.froxelIntegratedTex : m.fallback3dZeroTex) atIndex:8];
            [cenc setSamplerState:m.shadowCmpSampler atIndex:0];
            [cenc setSamplerState:m.materialSampler atIndex:1];
            [cenc setSamplerState:m.linearClampSampler atIndex:2];
            [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(width, 8u), vein_div_ceil_u32(height, 8u), 1)
                 threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [cenc endEncoding];
        }

        // Pass 4.5: Optional M9 4-mip Karis Bloom downsample + 9-tap tent upsample pyramid
        if (enable_bloom != 0u) {
            uint32_t bw[VEIN_BLOOM_MIP_COUNT], bh[VEIN_BLOOM_MIP_COUNT];
            vein_compute_bloom_mip_sizes(width, height, bw, bh);

            for (uint32_t mip = 0u; mip < VEIN_BLOOM_MIP_COUNT; ++mip) {
                const uint32_t sw = (mip == 0u) ? width : bw[mip - 1u];
                const uint32_t sh = (mip == 0u) ? height : bh[mip - 1u];
                VeinBloomUniforms bu;
                vein_fill_bloom_uniforms(&bu, sw, sh, bw[mip], bh[mip], (mip == 0u) ? 1u : 0u);
                id<MTLTexture> srcTex = (mip == 0u) ? m.outHdrTex : m.bloomDownTex[mip - 1u];
                id<MTLTexture> dstTex = m.bloomDownTex[mip];
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                if (mip == 0u && m.tsSampleBuffer) {
                    cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 16;
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = MTLCounterDontSample;
                }
                id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
                [cenc setComputePipelineState:m.bloomDownPso];
                [cenc setBytes:&bu length:sizeof(bu) atIndex:0];
                [cenc setTexture:srcTex atIndex:0];
                [cenc setTexture:dstTex atIndex:2];
                [cenc setSamplerState:m.linearClampSampler atIndex:0];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(bw[mip], 8u),
                                                       vein_div_ceil_u32(bh[mip], 8u), 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc endEncoding];
            }

            for (int32_t mip = (int32_t)VEIN_BLOOM_MIP_COUNT - 2; mip >= 0; --mip) {
                const uint32_t compute_ev = (mip == (int32_t)VEIN_BLOOM_MIP_COUNT - 2) ? 1u : 0u;
                VeinBloomUniforms bu;
                vein_fill_bloom_uniforms(&bu, bw[mip + 1], bh[mip + 1], bw[mip], bh[mip], compute_ev);
                id<MTLTexture> srcTex = (mip == (int32_t)VEIN_BLOOM_MIP_COUNT - 2)
                    ? m.bloomDownTex[VEIN_BLOOM_MIP_COUNT - 1u]
                    : m.bloomUpTex[(NSUInteger)(mip + 1)];
                id<MTLTexture> finerTex = m.bloomDownTex[(NSUInteger)mip];
                id<MTLTexture> dstTex = m.bloomUpTex[(NSUInteger)mip];
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                if (mip == 0 && m.tsSampleBuffer) {
                    cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = MTLCounterDontSample;
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 17;
                }
                id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
                [cenc setComputePipelineState:m.bloomUpPso];
                [cenc setBytes:&bu length:sizeof(bu) atIndex:0];
                [cenc setTexture:srcTex atIndex:0];
                [cenc setTexture:finerTex atIndex:1];
                [cenc setTexture:dstTex atIndex:2];
                [cenc setSamplerState:m.linearClampSampler atIndex:0];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(bw[mip], 8u),
                                                       vein_div_ceil_u32(bh[mip], 8u), 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc endEncoding];
            }
        }

        // Pass 5: taaResolveMain -> shared RGBA8 display + ping-ponged linear HDR history + prev depth copy
        if (enable_taa != 0u) {
            id<MTLTexture> readHistTex = (dev->taa_state.history_idx & 1u) ? m.historyHdrTex1 : m.historyHdrTex0;
            id<MTLTexture> writeHistTex = (dev->taa_state.history_idx & 1u) ? m.historyHdrTex0 : m.historyHdrTex1;
            id<MTLTexture> bloomTex = (enable_bloom != 0u && m.bloomUpTex != nil) ? m.bloomUpTex[0] : m.fallbackBloomZeroTex;
            {
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                if (m.tsSampleBuffer) {
                    cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 18;
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 19;
                }
                id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
                [cenc setComputePipelineState:m.taaPso];
                [cenc setBytes:&taaU length:sizeof(taaU) atIndex:0];
                [cenc setTexture:m.outHdrTex atIndex:0];
                [cenc setTexture:readHistTex atIndex:1];
                [cenc setTexture:m.depthTex atIndex:2];
                [cenc setTexture:m.motionTex atIndex:3];
                [cenc setTexture:writeHistTex atIndex:4];
                [cenc setTexture:(drawable != nil ? drawable.texture : m.displayTex) atIndex:5];
                [cenc setTexture:m.prevDepthTex atIndex:6];
                [cenc setTexture:bloomTex atIndex:7];
                [cenc setSamplerState:m.linearClampSampler atIndex:0];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(width, 8u), vein_div_ceil_u32(height, 8u), 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc endEncoding];
            }
            {
                id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
                [blit copyFromTexture:m.depthTex
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(width, height, 1)
                            toTexture:m.prevDepthTex
                     destinationSlice:0
                     destinationLevel:0
                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit endEncoding];
            }
        }

        if (drawable != nil) {
            [cmdBuf presentDrawable:drawable];
        }
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "vein_metal: command buffer failed: %s\n",
                    cmdBuf.error ? cmdBuf.error.localizedDescription.UTF8String : "unknown error");
            return -1;
        }

        if (build_hiz != 0u) {
            memcpy(dev->hiz_prev_view, camera->view, sizeof(dev->hiz_prev_view));
            memcpy(dev->hiz_prev_proj, camera->proj_params, sizeof(dev->hiz_prev_proj));
            dev->hiz_history_valid = 1u;
        } else {
            dev->hiz_history_valid = 0u;
        }
        vein_taa_history_commit(
            &dev->taa_state, activeVP, camera, scene, curJitter, debug_view,
            (enable_taa != 0u || enable_froxel != 0u || build_hiz != 0u) ? 1u : 0u);

        if (out_rgba8 && drawable == nil) {
            if (enable_taa != 0u) {
                [m.displayTex getBytes:out_rgba8
                           bytesPerRow:(NSUInteger)width * 4u
                            fromRegion:MTLRegionMake2D(0, 0, width, height)
                           mipmapLevel:0];
            } else {
                const uint32_t pixelCount = width * height;
                uint16_t *hdrBuf = (uint16_t *)malloc((size_t)pixelCount * 4u * sizeof(uint16_t));
                if (!hdrBuf) {
                    return -1;
                }
                [m.outHdrTex getBytes:hdrBuf
                          bytesPerRow:(NSUInteger)width * 8u
                           fromRegion:MTLRegionMake2D(0, 0, width, height)
                          mipmapLevel:0];
                vein_convert_hdr16f_to_agx_rgba8_mood(
                    hdrBuf, out_rgba8, width, height, vein_sanitize_mood(camera->mood));
                free(hdrBuf);
            }
        }

        if (out_timings) {
            memset(out_timings, 0, sizeof(*out_timings));
            const uint32_t raw_vis = *(const uint32_t *)s.rawCounter.contents;
            out_timings->visible_clusters = (raw_vis < s.maxVisibleClusters) ? raw_vis : s.maxVisibleClusters;

            double gpuSec = cmdBuf.GPUEndTime - cmdBuf.GPUStartTime;
            uint64_t totalNs = (gpuSec > 0.0) ? (uint64_t)(gpuSec * 1e9) : 0u;
            out_timings->total_gpu_ns = totalNs;

            const uint32_t passActiveMask =
                (1u << 0u) |
                (1u << 1u) |
                ((build_hiz != 0u) ? (1u << 2u) : 0u) |
                (1u << 3u) |
                ((enable_scatter != 0u) ? (1u << 4u) : 0u) |
                ((enable_csm != 0u) ? (1u << 5u) : 0u) |
                ((enable_vgi != 0u) ? (1u << 6u) : 0u) |
                ((enable_froxel != 0u) ? (1u << 7u) : 0u) |
                ((enable_bloom != 0u) ? (1u << 8u) : 0u) |
                ((enable_taa != 0u) ? (1u << 9u) : 0u);

            if (m.tsSampleBuffer) {
                NSData *tsData = [m.tsSampleBuffer resolveCounterRange:NSMakeRange(0, VEIN_TS_SAMPLE_COUNT)];
                if (tsData && tsData.length >= VEIN_TS_SAMPLE_COUNT * sizeof(MTLCounterResultTimestamp)) {
                    const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)tsData.bytes;
                    uint64_t minStart = UINT64_MAX;
                    uint64_t maxEnd = 0u;
                    for (uint32_t p = 0u; p < 10u; ++p) {
                        if ((passActiveMask & (1u << p)) == 0u) {
                            continue;
                        }
                        uint64_t t0 = ts[p * 2u + 0u].timestamp;
                        uint64_t t1 = ts[p * 2u + 1u].timestamp;
                        if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue) {
                            continue;
                        }
                        if (t0 < minStart) minStart = t0;
                        if (t1 > maxEnd) maxEnd = t1;
                    }
                    if (minStart < maxEnd || m.tsScaleNsPerTick > 0.0) {
                        double scale = (m.tsScaleNsPerTick > 0.0)
                            ? m.tsScaleNsPerTick
                            : ((totalNs > 0u && minStart < maxEnd)
                                   ? ((double)totalNs / (double)(maxEnd - minStart))
                                   : 1.0);
                        uint64_t passNs[10] = {0};
                        for (uint32_t p = 0u; p < 10u; ++p) {
                            if ((passActiveMask & (1u << p)) == 0u) {
                                continue;
                            }
                            uint64_t t0 = ts[p * 2u + 0u].timestamp;
                            uint64_t t1 = ts[p * 2u + 1u].timestamp;
                            if (t0 != MTLCounterErrorValue && t1 != MTLCounterErrorValue && t1 > t0) {
                                passNs[p] = (uint64_t)((double)(t1 - t0) * scale);
                            }
                        }
                        out_timings->cull_gpu_ns    = passNs[0];
                        out_timings->vis_gpu_ns     = passNs[1];
                        out_timings->hiz_gpu_ns     = passNs[2];
                        out_timings->shade_gpu_ns   = passNs[3];
                        out_timings->scatter_gpu_ns = passNs[4];
                        out_timings->csm_gpu_ns     = passNs[5];
                        out_timings->vgi_gpu_ns     = passNs[6];
                        out_timings->froxel_gpu_ns  = passNs[7];
                        out_timings->bloom_gpu_ns   = passNs[8];
                        out_timings->taa_gpu_ns     = passNs[9];
                    }
                }
            }
        }

        return 0;
    }
}

int32_t vein_gpu_render_headless(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinCamera *camera,
    uint32_t width,
    uint32_t height,
    uint32_t debug_view,
    uint8_t *out_rgba8,
    VeinFrameTimings *out_timings
) {
    return metal_render_frame(dev, scene, camera, width, height, debug_view, out_rgba8, out_timings, nil);
}

@interface VeinViewerView : NSView
@property (nonatomic, strong) CAMetalLayer *metalLayer;
@end

@implementation VeinViewerView
- (instancetype)initWithFrame:(NSRect)frameRect metalLayer:(CAMetalLayer *)layer {
    self = [super initWithFrame:frameRect];
    if (self) {
        _metalLayer = layer;
        self.layer = layer;
        self.wantsLayer = YES;
        self.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    }
    return self;
}

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (BOOL)wantsUpdateLayer {
    return YES;
}
@end

@interface VeinViewerDelegate : NSObject <NSWindowDelegate>
@property (nonatomic, assign) BOOL closed;
@property (nonatomic, assign) BOOL needsInputReset;
@property (nonatomic, assign) BOOL resized;
@end

@implementation VeinViewerDelegate
- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    self.closed = YES;
}

- (void)windowDidResignKey:(NSNotification *)notification {
    (void)notification;
    self.needsInputReset = YES;
}

- (void)windowDidMiniaturize:(NSNotification *)notification {
    (void)notification;
    self.needsInputReset = YES;
}

- (void)windowDidResize:(NSNotification *)notification {
    (void)notification;
    self.resized = YES;
}

- (void)windowDidChangeBackingProperties:(NSNotification *)notification {
    (void)notification;
    self.resized = YES;
}
@end

static BOOL sVeinAppLaunched = NO;

static NSString *vein_format_viewer_title(
    uint32_t mood,
    BOOL has_stats,
    double fps,
    double gpu_ms,
    uint32_t visible_clusters,
    BOOL paused,
    BOOL vsync_enabled
) {
    const char *moodName = vein_mood_name(mood);
    const char *animStr = paused ? "Paused" : "Live";
    const char *vsyncStr = vsync_enabled ? "On" : "Off";
    if (has_stats) {
        return [NSString stringWithFormat:
            @"Vein — %s | %.0f FPS (%.2f ms GPU) | %u clusters | Wind/Water: %s | VSync: %s | [WASD/QE+Drag, Shift, 1-6 View, T Mood, P Pause, V VSync, R Reset, ESC]",
            moodName, fps, gpu_ms, visible_clusters, animStr, vsyncStr];
    }
    return [NSString stringWithFormat:
        @"Vein — %s | -- FPS (-- ms GPU) | -- clusters | Wind/Water: %s | VSync: %s | [WASD/QE+Drag, Shift, 1-6 View, T Mood, P Pause, V VSync, R Reset, ESC]",
        moodName, animStr, vsyncStr];
}

int32_t vein_gpu_run_interactive_viewer(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinViewerConfig *cfg
) {
    if (!dev || !dev->impl || !scene || !scene->impl || !cfg) {
        return -1;
    }
    VeinViewerConfig resolved;
    if (vein_validate_viewer_config(cfg, &resolved) != 0) {
        return -1;
    }

    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;
        if (!m.pipelinesReady || m.taaPso == nil) {
            return -1;
        }
        if (![NSThread isMainThread]) {
            fprintf(stderr, "vein_metal: vein_gpu_run_interactive_viewer must be called on the main thread\n");
            return -1;
        }

        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        if (!sVeinAppLaunched) {
            [app finishLaunching];
            sVeinAppLaunched = YES;
        }

        NSRect frame = NSMakeRect(0.0, 0.0, (CGFloat)resolved.width, (CGFloat)resolved.height);
        NSWindowStyleMask style =
            NSWindowStyleMaskTitled |
            NSWindowStyleMaskClosable |
            NSWindowStyleMaskMiniaturizable |
            NSWindowStyleMaskResizable;
        NSWindow *window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:style
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        if (!window) {
            return -1;
        }
        window.releasedWhenClosed = NO;
        [window center];

        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = m.device;
        // RGBA16Float supports Metal 3 access::read_write required by taaResolveMain gOutDisplay.
        layer.pixelFormat = MTLPixelFormatRGBA16Float;
        layer.framebufferOnly = NO;
        layer.displaySyncEnabled = YES;
        layer.allowsNextDrawableTimeout = YES;
        layer.maximumDrawableCount = 2u;
        layer.opaque = YES;
        layer.colorspace = NSColorSpace.sRGBColorSpace.CGColorSpace;

        VeinViewerView *view = [[VeinViewerView alloc] initWithFrame:window.contentView.bounds metalLayer:layer];
        window.contentView = view;
        [window makeFirstResponder:view];

        VeinViewerDelegate *delegate = [[VeinViewerDelegate alloc] init];
        window.delegate = delegate;

        VeinFlyCamera flyCam;
        vein_fly_camera_init(&flyCam, &resolved.initial_camera);
        uint32_t debugView = resolved.debug_view;
        uint32_t mood = vein_sanitize_mood(resolved.initial_camera.mood);
        BOOL moodOverride = NO;
        BOOL paused = NO;
        double lastFps = 0.0;
        double lastGpuMs = 0.0;
        uint32_t lastVisibleClusters = 0u;
        BOOL hasStats = NO;

        window.title = vein_format_viewer_title(
            mood, hasStats, lastFps, lastGpuMs, lastVisibleClusters, paused, layer.displaySyncEnabled);

        [window makeKeyAndOrderFront:nil];
        if (@available(macOS 14.0, *)) {
            [app activate];
        }

        BOOL keyW = NO, keyA = NO, keyS = NO, keyD = NO, keyQ = NO, keyE = NO;
        BOOL sprintHeld = NO;
        BOOL leftDrag = NO, rightDrag = NO;

        const double startTime = [NSProcessInfo processInfo].systemUptime;
        double lastFrameTime = startTime;
        double animationTime = (double)resolved.initial_camera.time_sec;
        double animationLast = startTime;
        double lastTitleTime = startTime;
        uint32_t titleFrames = 0u;
        double titleGpuMsSum = 0.0;
        uint32_t nilDrawableCount = 0u;
        int32_t rc = 0;

        dev->hiz_history_valid = 0u;
        vein_taa_history_reset(&dev->taa_state);

        while (!delegate.closed) {
            @autoreleasepool {
                float mouseDx = 0.0f;
                float mouseDy = 0.0f;

                for (;;) {
                    NSEvent *event = [app nextEventMatchingMask:NSEventMaskAny
                                                      untilDate:NSDate.distantPast
                                                         inMode:NSDefaultRunLoopMode
                                                        dequeue:YES];
                    if (event == nil) {
                        break;
                    }

                    BOOL forwardToApp = YES;
                    const BOOL forViewerWindow = (event.window == window || window.isKeyWindow);
                    switch (event.type) {
                        case NSEventTypeKeyDown: {
                            if (!forViewerWindow) {
                                break;
                            }
                            NSString *chars = event.charactersIgnoringModifiers.lowercaseString;
                            unichar ch = (chars.length > 0u) ? [chars characterAtIndex:0u] : 0u;
                            if ((event.modifierFlags & NSEventModifierFlagCommand) != 0u) {
                                if (ch == 'q' || ch == 'w') {
                                    [window performClose:nil];
                                    forwardToApp = NO;
                                }
                                break;
                            }
                            forwardToApp = NO;
                            if (event.keyCode == 53u || ch == 27u) {
                                [window performClose:nil];
                            } else if (event.keyCode == 17u) {
                                if (!event.isARepeat) {
                                    mood = (mood + 1u) & 3u;
                                    moodOverride = YES;
                                    dev->hiz_history_valid = 0u;
                                    vein_taa_history_reset(&dev->taa_state);
                                    window.title = vein_format_viewer_title(
                                        mood, hasStats, lastFps, lastGpuMs, lastVisibleClusters, paused, layer.displaySyncEnabled);
                                }
                            } else if (event.keyCode == 35u) {
                                if (!event.isARepeat) {
                                    const double t = [NSProcessInfo processInfo].systemUptime;
                                    if (!paused && t > animationLast) {
                                        animationTime += (t - animationLast);
                                    }
                                    animationLast = t;
                                    paused = !paused;
                                    window.title = vein_format_viewer_title(
                                        mood, hasStats, lastFps, lastGpuMs, lastVisibleClusters, paused, layer.displaySyncEnabled);
                                }
                            } else if (event.keyCode == 9u) {
                                if (!event.isARepeat) {
                                    layer.displaySyncEnabled = !layer.displaySyncEnabled;
                                    window.title = vein_format_viewer_title(
                                        mood, hasStats, lastFps, lastGpuMs, lastVisibleClusters, paused, layer.displaySyncEnabled);
                                }
                            } else if (ch == 'w') {
                                keyW = YES;
                            } else if (ch == 's') {
                                keyS = YES;
                            } else if (ch == 'a') {
                                keyA = YES;
                            } else if (ch == 'd') {
                                keyD = YES;
                            } else if (ch == 'q') {
                                keyQ = YES;
                            } else if (ch == 'e') {
                                keyE = YES;
                            } else if (ch == 'r' && !event.isARepeat) {
                                vein_fly_camera_init(&flyCam, &resolved.initial_camera);
                                mouseDx = 0.0f;
                                mouseDy = 0.0f;
                                dev->hiz_history_valid = 0u;
                                vein_taa_history_reset(&dev->taa_state);
                            } else if (!event.isARepeat) {
                                int32_t nextView = -1;
                                switch (event.keyCode) {
                                    case 18u: nextView = VEIN_DEBUG_SHADED; break;
                                    case 19u: nextView = VEIN_DEBUG_CLUSTER_ID; break;
                                    case 20u: nextView = VEIN_DEBUG_LOD_LEVEL; break;
                                    case 21u: nextView = VEIN_DEBUG_DEPTH; break;
                                    case 23u: nextView = VEIN_DEBUG_NORMALS; break;
                                    case 22u: nextView = VEIN_DEBUG_VERTEX_AO; break;
                                    default: break;
                                }
                                if (nextView >= 0 && (uint32_t)nextView != debugView) {
                                    debugView = (uint32_t)nextView;
                                    dev->hiz_history_valid = 0u;
                                    vein_taa_history_reset(&dev->taa_state);
                                }
                            }
                            break;
                        }
                        case NSEventTypeKeyUp: {
                            if (!forViewerWindow) {
                                break;
                            }
                            NSString *chars = event.charactersIgnoringModifiers.lowercaseString;
                            unichar ch = (chars.length > 0u) ? [chars characterAtIndex:0u] : 0u;
                            if (ch == 'w') keyW = NO;
                            else if (ch == 's') keyS = NO;
                            else if (ch == 'a') keyA = NO;
                            else if (ch == 'd') keyD = NO;
                            else if (ch == 'q') keyQ = NO;
                            else if (ch == 'e') keyE = NO;
                            forwardToApp = NO;
                            break;
                        }
                        case NSEventTypeFlagsChanged:
                            if (forViewerWindow) {
                                sprintHeld = (event.modifierFlags & NSEventModifierFlagShift) != 0u;
                            }
                            break;
                        case NSEventTypeLeftMouseDown: {
                            if (forViewerWindow && event.window == window) {
                                NSPoint pt = [view convertPoint:event.locationInWindow fromView:nil];
                                if (NSPointInRect(pt, view.bounds)) {
                                    leftDrag = YES;
                                }
                            }
                            break;
                        }
                        case NSEventTypeLeftMouseUp:
                            leftDrag = NO;
                            break;
                        case NSEventTypeRightMouseDown: {
                            if (forViewerWindow && event.window == window) {
                                NSPoint pt = [view convertPoint:event.locationInWindow fromView:nil];
                                if (NSPointInRect(pt, view.bounds)) {
                                    rightDrag = YES;
                                }
                            }
                            break;
                        }
                        case NSEventTypeRightMouseUp:
                            rightDrag = NO;
                            break;
                        case NSEventTypeLeftMouseDragged:
                            if (leftDrag && forViewerWindow) {
                                mouseDx += (float)event.deltaX;
                                mouseDy += (float)event.deltaY;
                            }
                            break;
                        case NSEventTypeRightMouseDragged:
                            if (rightDrag && forViewerWindow) {
                                mouseDx += (float)event.deltaX;
                                mouseDy += (float)event.deltaY;
                            }
                            break;
                        default:
                            break;
                    }

                    if (forwardToApp) {
                        [app sendEvent:event];
                    }
                }
                [app updateWindows];

                if (delegate.closed) {
                    break;
                }
                if (delegate.needsInputReset) {
                    keyW = keyA = keyS = keyD = keyQ = keyE = NO;
                    sprintHeld = NO;
                    leftDrag = rightDrag = NO;
                    mouseDx = 0.0f;
                    mouseDy = 0.0f;
                    delegate.needsInputReset = NO;
                }

                NSRect backingRect = [view convertRectToBacking:view.bounds];
                const double rawW = (double)backingRect.size.width;
                const double rawH = (double)backingRect.size.height;
                BOOL occluded = ((window.occlusionState & NSWindowOcclusionStateVisible) == 0u);
                if (window.isMiniaturized || occluded ||
                    !isfinite(rawW) || !isfinite(rawH) || rawW <= 0.0 || rawH <= 0.0) {
                    nilDrawableCount = 0u;
                    NSEvent *wake = [app nextEventMatchingMask:NSEventMaskAny
                                                     untilDate:[NSDate dateWithTimeIntervalSinceNow:0.016]
                                                        inMode:NSDefaultRunLoopMode
                                                       dequeue:YES];
                    if (wake != nil) {
                        [app postEvent:wake atStart:YES];
                    }
                    lastFrameTime = [NSProcessInfo processInfo].systemUptime;
                    animationLast = lastFrameTime;
                    continue;
                }

                double clampedW = rawW;
                double clampedH = rawH;
                const double maxDim = (double)VEIN_VIEWER_MAX_DIM;
                const double maxPixels = (double)VEIN_VIEWER_MAX_PIXELS;
                BOOL scaledDown = NO;
                if (clampedW > maxDim || clampedH > maxDim) {
                    const double s = fmin(maxDim / clampedW, maxDim / clampedH);
                    clampedW *= s;
                    clampedH *= s;
                    scaledDown = YES;
                }
                if (clampedW * clampedH > maxPixels) {
                    const double s = sqrt(maxPixels / (clampedW * clampedH));
                    clampedW *= s;
                    clampedH *= s;
                    scaledDown = YES;
                }
                uint32_t fbW = scaledDown ? (uint32_t)floor(clampedW) : (uint32_t)llround(clampedW);
                uint32_t fbH = scaledDown ? (uint32_t)floor(clampedH) : (uint32_t)llround(clampedH);
                if (fbW == 0u) fbW = 1u;
                if (fbH == 0u) fbH = 1u;
                if (fbW > VEIN_VIEWER_MAX_DIM) fbW = VEIN_VIEWER_MAX_DIM;
                if (fbH > VEIN_VIEWER_MAX_DIM) fbH = VEIN_VIEWER_MAX_DIM;
                while ((uint64_t)fbW * (uint64_t)fbH > (uint64_t)VEIN_VIEWER_MAX_PIXELS) {
                    if (fbW >= fbH && fbW > 1u) {
                        --fbW;
                    } else if (fbH > 1u) {
                        --fbH;
                    } else {
                        break;
                    }
                }

                CGFloat scale = window.backingScaleFactor;
                if (scale <= 0.0) {
                    scale = 1.0;
                }
                if (layer.contentsScale != scale) {
                    layer.contentsScale = scale;
                }
                CGSize wantSize = CGSizeMake((CGFloat)fbW, (CGFloat)fbH);
                if (delegate.resized ||
                    layer.drawableSize.width != wantSize.width ||
                    layer.drawableSize.height != wantSize.height) {
                    layer.drawableSize = wantSize;
                    delegate.resized = NO;
                }

                id<CAMetalDrawable> drawable = [layer nextDrawable];
                if (drawable == nil || drawable.texture == nil) {
                    ++nilDrawableCount;
                    if (nilDrawableCount > 30u) {
                        fprintf(stderr, "vein_metal: CAMetalLayer nextDrawable returned nil %u consecutive times\n",
                                nilDrawableCount);
                        rc = -1;
                        break;
                    }
                    lastFrameTime = [NSProcessInfo processInfo].systemUptime;
                    animationLast = lastFrameTime;
                    continue;
                }
                nilDrawableCount = 0u;

                const uint32_t drawW = (uint32_t)drawable.texture.width;
                const uint32_t drawH = (uint32_t)drawable.texture.height;
                if (drawW == 0u || drawH == 0u ||
                    drawW > VEIN_VIEWER_MAX_DIM || drawH > VEIN_VIEWER_MAX_DIM ||
                    (uint64_t)drawW * (uint64_t)drawH > (uint64_t)VEIN_VIEWER_MAX_PIXELS) {
                    continue;
                }

                const double now = [NSProcessInfo processInfo].systemUptime;
                const float dt = (float)(now - lastFrameTime);
                lastFrameTime = now;
                if (!paused && now > animationLast) {
                    animationTime += (now - animationLast);
                }
                animationLast = now;
                const float timeSec = (float)animationTime;

                const float fwdInput = (keyW ? 1.0f : 0.0f) - (keyS ? 1.0f : 0.0f);
                const float rgtInput = (keyD ? 1.0f : 0.0f) - (keyA ? 1.0f : 0.0f);
                const float upInput  = (keyE ? 1.0f : 0.0f) - (keyQ ? 1.0f : 0.0f);
                const float curSpeed = resolved.move_speed * (sprintHeld ? resolved.sprint_multiplier : 1.0f);
                vein_fly_camera_step(
                    &flyCam, fwdInput, rgtInput, upInput,
                    mouseDx, mouseDy, curSpeed, resolved.mouse_sensitivity, dt);

                VeinCamera frameCam;
                if (vein_build_fly_camera(
                        &frameCam, &resolved.initial_camera, &flyCam,
                        drawW, drawH, resolved.max_error_px, timeSec) != 0) {
                    rc = -1;
                    break;
                }
                if (moodOverride) {
                    vein_apply_forest_mood(&frameCam, mood);
                }

                VeinFrameTimings timings;
                memset(&timings, 0, sizeof(timings));
                if (metal_render_frame(
                        dev, scene, &frameCam, drawW, drawH, debugView,
                        NULL, &timings, drawable) != 0) {
                    rc = -1;
                    break;
                }

                ++titleFrames;
                titleGpuMsSum += (double)timings.total_gpu_ns * 1e-6;
                const double titleElapsed = now - lastTitleTime;
                if (titleElapsed >= 0.5 && titleFrames > 0u) {
                    lastFps = (double)titleFrames / titleElapsed;
                    lastGpuMs = titleGpuMsSum / (double)titleFrames;
                    lastVisibleClusters = timings.visible_clusters;
                    hasStats = YES;
                    window.title = vein_format_viewer_title(
                        mood, hasStats, lastFps, lastGpuMs, lastVisibleClusters, paused, layer.displaySyncEnabled);
                    titleFrames = 0u;
                    titleGpuMsSum = 0.0;
                    lastTitleTime = now;
                }
            }
        }

        window.delegate = nil;
        [window orderOut:nil];
        if (!delegate.closed) {
            [window close];
        }
        dev->hiz_history_valid = 0u;
        vein_taa_history_reset(&dev->taa_state);
        return rc;
    }
}
