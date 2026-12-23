// Metal 3 driver shim for Apple Silicon (ARC Objective-C).
// Built and verified on macOS 15+ arm64; not executed on Linux devbox.

#import "vein_gpu_abi.h"
#import <Metal/Metal.h>
#import <stdlib.h>
#import <string.h>

struct VeinGpuDevice {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    VeinDeviceCaps caps;
};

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

        VeinGpuDevice *dev = (VeinGpuDevice *)calloc(1, sizeof(VeinGpuDevice));
        if (!dev) {
            return NULL;
        }
        dev->device = mtl;
        dev->queue = q;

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
        dev->queue = nil;
        dev->device = nil;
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
