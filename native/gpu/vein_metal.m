// Metal 3 driver backend for Apple Silicon (ARC Objective-C).
// Built and verified on macOS 15+ arm64; not executed on Linux devbox.

#import "vein_gpu_common.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <stdio.h>

#define VEIN_TS_SAMPLE_COUNT 8u

@interface VeinMetalDevice : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLDepthStencilState> reverseZDepthState;
@property (nonatomic, strong) id<MTLCounterSampleBuffer> tsSampleBuffer;
@property (nonatomic, strong) id<MTLBuffer> initDispatchBuf;

@property (nonatomic, strong) id<MTLComputePipelineState> cullPso;
@property (nonatomic, strong) id<MTLRenderPipelineState> visPso;
@property (nonatomic, strong) id<MTLComputePipelineState> hizPso;
@property (nonatomic, strong) id<MTLComputePipelineState> shadePso;
@property (nonatomic, strong) id<MTLComputePipelineState> synthPbrPso;
@property (nonatomic, strong) id<MTLRenderPipelineState> shadowPso;
@property (nonatomic, assign) uint32_t pipelinesReady;

@property (nonatomic, strong) id<MTLSamplerState> shadowCmpSampler;
@property (nonatomic, strong) id<MTLSamplerState> materialSampler;
@property (nonatomic, strong) id<MTLTexture> albedoAoTex;
@property (nonatomic, strong) id<MTLTexture> normalRhTex;
@property (nonatomic, assign) uint32_t pbrTexSize;
@property (nonatomic, strong) id<MTLTexture> shadowMapTex;
@property (nonatomic, assign) uint32_t shadowMapSize;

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
@property (nonatomic, assign) uint32_t workItemCount;
@property (nonatomic, assign) uint32_t maxVisibleClusters;
@end

@implementation VeinMetalScene
@end

// ARC forbids Objective-C object pointers directly inside C structs;
// bridge through retained CFTypeRef handles so C23 callers see clean opaque structs.
struct VeinGpuDevice {
    CFTypeRef impl;
    VeinDeviceCaps caps;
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

    return (m.shadowCmpSampler && m.materialSampler) ? 0 : -1;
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

static int32_t ensure_metal_render_targets(VeinMetalDevice *m, uint32_t width, uint32_t height) {
    if (m.rtWidth == width && m.rtHeight == height && m.visTex != nil) {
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

    MTLTextureDescriptor *hizDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                       width:hizW
                                                                                      height:hizH
                                                                                   mipmapped:YES];
    hizDesc.mipmapLevelCount = hizMips;
    hizDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    hizDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> hizTex = [m.device newTextureWithDescriptor:hizDesc];

    // Unified memory shared texture for zero-copy RGBA8 CPU readback on Apple Silicon.
    MTLTextureDescriptor *outDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                       width:width
                                                                                      height:height
                                                                                   mipmapped:NO];
    outDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    outDesc.storageMode = MTLStorageModeShared;
    id<MTLTexture> outHdrTex = [m.device newTextureWithDescriptor:outDesc];

    if (!visTex || !depthTex || !hizTex || !outHdrTex) {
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
    m.hizTex = hizTex;
    m.hizMipViews = mipViews;
    m.outHdrTex = outHdrTex;
    m.rtWidth = width;
    m.rtHeight = height;
    m.hizWidth = hizW;
    m.hizHeight = hizH;
    m.hizMipCount = hizMips;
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
        id<MTLBuffer> initDispatchBuf = create_shared_buffer(mtl, &init_dispatch, sizeof(init_dispatch));
        if (!initDispatchBuf) {
            return NULL;
        }

        VeinMetalDevice *m = [[VeinMetalDevice alloc] init];
        m.device = mtl;
        m.queue = q;
        m.reverseZDepthState = dss;
        m.initDispatchBuf = initDispatchBuf;

        if (init_metal_samplers(m) != 0 ||
            init_metal_fallback_pbr_textures(m) != 0 ||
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
        id<MTLLibrary> synthLib = wantSynth ? load_metal_library(m.device, bundle->synth_pbr_compute, "synth_pbr_compute") : nil;
        id<MTLLibrary> shadowLib = wantShadow ? load_metal_library(m.device, bundle->shadow_mesh, "shadow_mesh") : nil;
        if ((wantSynth && !synthLib) || (wantShadow && !shadowLib)) {
            return -1;
        }

        id<MTLFunction> cullFn = [cullLib newFunctionWithName:@"cullClustersMain"];
        id<MTLFunction> visMeshFn = [meshLib newFunctionWithName:@"visMeshletMain"];
        id<MTLFunction> visFragFn = [fragLib newFunctionWithName:@"visFragmentMain"];
        id<MTLFunction> hizFn = [hizLib newFunctionWithName:@"hizReduceMinMain"];
        id<MTLFunction> shadeFn = [shadeLib newFunctionWithName:@"shadeVisibilityMain"];
        id<MTLFunction> synthFn = wantSynth ? [synthLib newFunctionWithName:@"synthPbrMain"] : nil;
        id<MTLFunction> shadowFn = wantShadow ? [shadowLib newFunctionWithName:@"shadowMeshletMain"] : nil;
        if (!cullFn || !visMeshFn || !visFragFn || !hizFn || !shadeFn ||
            (wantSynth && !synthFn) || (wantShadow && !shadowFn)) {
            fprintf(stderr, "vein_metal: missing entrypoint function (cull=%p visMesh=%p visFrag=%p hiz=%p shade=%p synth=%p shadow=%p)\n",
                    (__bridge void *)cullFn, (__bridge void *)visMeshFn, (__bridge void *)visFragFn,
                    (__bridge void *)hizFn, (__bridge void *)shadeFn,
                    (__bridge void *)synthFn, (__bridge void *)shadowFn);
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

        m.cullPso = cullPso;
        m.visPso = visPso;
        m.hizPso = hizPso;
        m.shadePso = shadePso;
        m.synthPbrPso = synthPbrPso;
        m.shadowPso = shadowPso;

        if (wantSynth) {
            if (run_metal_synth_pbr_textures(m, VEIN_PBR_TEX_SIZE) != 0) {
                return -1;
            }
        } else if (m.pbrTexSize != 1u) {
            if (init_metal_fallback_pbr_textures(m) != 0) {
                return -1;
            }
        }

        if (ensure_metal_shadow_map(m, wantShadow ? VEIN_SHADOW_MAP_SIZE : 1u) != 0) {
            return -1;
        }

        m.pipelinesReady = 1u;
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

        uint32_t max_vis = vein_clamp_max_visible_clusters(desc->max_visible_clusters, work_count, 0u);

        VeinMetalScene *s = [[VeinMetalScene alloc] init];
        s.workItemCount = work_count;
        s.maxVisibleClusters = max_vis;
        s.instances = create_shared_buffer(m.device, desc->instances, (size_t)desc->instance_count * sizeof(VeinInstanceGpu));
        s.clusters = create_shared_buffer(m.device, desc->clusters, (size_t)desc->cluster_count * sizeof(VeinClusterHeader));
        s.workItems = create_shared_buffer(m.device, work_ptr, (size_t)work_count * sizeof(VeinCullWorkItem));
        s.vertices = create_shared_buffer(m.device, desc->vertices, (size_t)desc->vertex_count * sizeof(VeinClusterVertex));
        s.triangles = create_shared_buffer(m.device, desc->triangles, (size_t)desc->triangle_count * sizeof(uint32_t));
        s.visibleOut = create_shared_buffer(m.device, NULL, (size_t)max_vis * sizeof(VeinVisibleCluster));
        s.meshDispatchArgs = create_shared_buffer(m.device, NULL, sizeof(VeinDispatchIndirectArgs));
        s.indexedFallbackArgs = create_shared_buffer(m.device, NULL, (size_t)max_vis * sizeof(VeinDrawIndexedIndirectArgs));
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

void vein_gpu_destroy_scene(VeinGpuDevice *dev, VeinGpuScene *scene) {
    (void)dev;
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
    if (!dev || !dev->impl || !scene || !scene->impl || !camera || width == 0u || height == 0u) {
        return -1;
    }

    @autoreleasepool {
        VeinMetalDevice *m = (__bridge VeinMetalDevice *)dev->impl;
        VeinMetalScene *s = (__bridge VeinMetalScene *)scene->impl;
        if (!m.pipelinesReady) {
            return -1;
        }
        if (ensure_metal_render_targets(m, width, height) != 0) {
            return -1;
        }

        // Reset shared indirect dispatch args and atomic counter (unified memory).
        VeinDispatchIndirectArgs *dispatchArgs = (VeinDispatchIndirectArgs *)s.meshDispatchArgs.contents;
        dispatchArgs->x = 0u;
        dispatchArgs->y = 1u;
        dispatchArgs->z = 1u;
        *(uint32_t *)s.rawCounter.contents = 0u;

        // Headless renders are independent single frames: never consume stale cross-frame Hi-Z history.
        const uint32_t enable_hiz = 0u;
        const uint32_t enable_csm = (m.shadowPso != nil) ? 1u : 0u;

        VeinCsmCascades csm;
        vein_compute_csm_cascades(camera, m.shadowMapSize, enable_csm, &csm);

        VeinCullUniforms cullU;
        vein_fill_cull_uniforms(
            &cullU, camera, s.workItemCount, s.maxVisibleClusters,
            m.hizWidth, m.hizHeight, m.hizMipCount, enable_hiz, 0u);
        cullU.disable_normal_cone = 0u;

        VeinViewUniforms viewU;
        vein_fill_view_uniforms(&viewU, camera, s.maxVisibleClusters);

        VeinShadeUniforms shadeU;
        vein_fill_shade_uniforms(&shadeU, camera, width, height, debug_view);
        vein_apply_csm_to_shade_uniforms(&shadeU, &csm);

        id<MTLCommandBuffer> cmdBuf = [m.queue commandBuffer];
        if (!cmdBuf) {
            return -1;
        }

        // Pass 0: 3-cascade Reverse-Z CSM depth-only meshlet passes (when shadow_mesh is loaded).
        if (enable_csm != 0u) {
            for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
                {
                    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
                    [blit copyFromBuffer:m.initDispatchBuf
                            sourceOffset:0u
                                toBuffer:s.meshDispatchArgs
                       destinationOffset:0u
                                    size:sizeof(VeinDispatchIndirectArgs)];
                    [blit fillBuffer:s.rawCounter range:NSMakeRange(0u, sizeof(uint32_t)) value:0u];
                    [blit endEncoding];
                }

                VeinCullUniforms csmCullU = cullU;
                memcpy(csmCullU.frustum_planes, csm.frustum_planes[c], sizeof(csmCullU.frustum_planes));
                csmCullU.enable_hiz = 0u;
                csmCullU.disable_normal_cone = 1u;

                VeinViewUniforms csmViewU = viewU;
                memcpy(csmViewU.view_proj, csm.light_vp[c], sizeof(csmViewU.view_proj));

                {
                    id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoder];
                    if (s.workItemCount > 0u) {
                        [cenc setComputePipelineState:m.cullPso];
                        [cenc setBytes:&csmCullU length:sizeof(csmCullU) atIndex:0];
                        [cenc setBuffer:s.instances offset:0 atIndex:1];
                        [cenc setBuffer:s.clusters offset:0 atIndex:2];
                        [cenc setBuffer:s.workItems offset:0 atIndex:3];
                        [cenc setBuffer:s.visibleOut offset:0 atIndex:4];
                        [cenc setBuffer:s.meshDispatchArgs offset:0 atIndex:5];
                        [cenc setBuffer:s.indexedFallbackArgs offset:0 atIndex:6];
                        [cenc setBuffer:s.rawCounter offset:0 atIndex:7];
                        [cenc setTexture:m.hizTex atIndex:0];
                        [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(s.workItemCount, 64u), 1, 1)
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
                    [renc drawMeshThreadgroupsWithIndirectBuffer:s.meshDispatchArgs
                                            indirectBufferOffset:0
                                     threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                       threadsPerMeshThreadgroup:MTLSizeMake(64, 1, 1)];
                    [renc endEncoding];
                }
            }

            // Reset indirect dispatch args + counter on GPU timeline before Pass 1 (main camera cull).
            id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
            [blit copyFromBuffer:m.initDispatchBuf
                    sourceOffset:0u
                        toBuffer:s.meshDispatchArgs
               destinationOffset:0u
                            size:sizeof(VeinDispatchIndirectArgs)];
            [blit fillBuffer:s.rawCounter range:NSMakeRange(0u, sizeof(uint32_t)) value:0u];
            [blit endEncoding];
        }

        // Pass 1: cullClustersMain
        {
            MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
            if (m.tsSampleBuffer) {
                cpd.sampleBufferAttachments[0].sampleBuffer = m.tsSampleBuffer;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
            }
            id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDescriptor:cpd];
            if (s.workItemCount > 0u) {
                [cenc setComputePipelineState:m.cullPso];
                [cenc setBytes:&cullU length:sizeof(cullU) atIndex:0];
                [cenc setBuffer:s.instances offset:0 atIndex:1];
                [cenc setBuffer:s.clusters offset:0 atIndex:2];
                [cenc setBuffer:s.workItems offset:0 atIndex:3];
                [cenc setBuffer:s.visibleOut offset:0 atIndex:4];
                [cenc setBuffer:s.meshDispatchArgs offset:0 atIndex:5];
                [cenc setBuffer:s.indexedFallbackArgs offset:0 atIndex:6];
                [cenc setBuffer:s.rawCounter offset:0 atIndex:7];
                [cenc setTexture:m.hizTex atIndex:0];
                [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(s.workItemCount, 64u), 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
            [renc drawMeshThreadgroupsWithIndirectBuffer:s.meshDispatchArgs
                                    indirectBufferOffset:0
                             threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                               threadsPerMeshThreadgroup:MTLSizeMake(64, 1, 1)];
            [renc endEncoding];
        }

        // Pass 3: hizReduceMinMain mip pyramid (skipped when Hi-Z is disabled)
        if (enable_hiz != 0u) {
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

        // Pass 4: shadeVisibilityMain -> shared RGBA8 texture (buffers 0..5, textures 0..5, samplers 0..1)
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
            [cenc setTexture:m.visTex atIndex:0];
            [cenc setTexture:m.depthTex atIndex:1];
            [cenc setTexture:m.outHdrTex atIndex:2];
            [cenc setTexture:m.shadowMapTex atIndex:3];
            [cenc setTexture:m.albedoAoTex atIndex:4];
            [cenc setTexture:m.normalRhTex atIndex:5];
            [cenc setSamplerState:m.shadowCmpSampler atIndex:0];
            [cenc setSamplerState:m.materialSampler atIndex:1];
            [cenc dispatchThreadgroups:MTLSizeMake(vein_div_ceil_u32(width, 8u), vein_div_ceil_u32(height, 8u), 1)
                 threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [cenc endEncoding];
        }

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "vein_metal: command buffer failed: %s\n",
                    cmdBuf.error ? cmdBuf.error.localizedDescription.UTF8String : "unknown error");
            return -1;
        }

        if (out_rgba8) {
            [m.outHdrTex getBytes:out_rgba8
                      bytesPerRow:(NSUInteger)width * 4u
                       fromRegion:MTLRegionMake2D(0, 0, width, height)
                      mipmapLevel:0];
        }

        if (out_timings) {
            memset(out_timings, 0, sizeof(*out_timings));
            out_timings->visible_clusters = ((const VeinDispatchIndirectArgs *)s.meshDispatchArgs.contents)->x;

            double gpuSec = cmdBuf.GPUEndTime - cmdBuf.GPUStartTime;
            uint64_t totalNs = (gpuSec > 0.0) ? (uint64_t)(gpuSec * 1e9) : 0u;

            if (m.tsSampleBuffer) {
                NSData *tsData = [m.tsSampleBuffer resolveCounterRange:NSMakeRange(0, VEIN_TS_SAMPLE_COUNT)];
                if (tsData && tsData.length >= VEIN_TS_SAMPLE_COUNT * sizeof(MTLCounterResultTimestamp)) {
                    const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)tsData.bytes;
                    BOOL valid = YES;
                    for (uint32_t i = 0; i < VEIN_TS_SAMPLE_COUNT; ++i) {
                        if (enable_hiz == 0u && (i == 4u || i == 5u)) {
                            continue;
                        }
                        if (ts[i].timestamp == MTLCounterErrorValue) {
                            valid = NO;
                            break;
                        }
                    }
                    if (valid && ts[7].timestamp > ts[0].timestamp) {
                        uint64_t span = ts[7].timestamp - ts[0].timestamp;
                        double scale = (totalNs > 0u) ? ((double)totalNs / (double)span) : 1.0;
                        out_timings->cull_gpu_ns  = (ts[1].timestamp > ts[0].timestamp) ? (uint64_t)((double)(ts[1].timestamp - ts[0].timestamp) * scale) : 0u;
                        out_timings->vis_gpu_ns   = (ts[3].timestamp > ts[2].timestamp) ? (uint64_t)((double)(ts[3].timestamp - ts[2].timestamp) * scale) : 0u;
                        out_timings->hiz_gpu_ns   = (enable_hiz != 0u && ts[5].timestamp > ts[4].timestamp)
                            ? (uint64_t)((double)(ts[5].timestamp - ts[4].timestamp) * scale)
                            : 0u;
                        out_timings->shade_gpu_ns = (ts[7].timestamp > ts[6].timestamp) ? (uint64_t)((double)(ts[7].timestamp - ts[6].timestamp) * scale) : 0u;
                    }
                }
            }
        }

        return 0;
    }
}
