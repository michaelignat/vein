#ifndef VEIN_GPU_ABI_H
#define VEIN_GPU_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Shared C23 ABI — byte-for-byte identical to pkg/core/gpu_layout.blood and shaders/abi.slang.

typedef struct VeinInstanceGpu {
    float pos_x;
    float pos_y;
    float pos_z;
    uint32_t asset_id;
    uint32_t rot_xy;
    uint32_t rot_zw;
    uint32_t material_id;
    uint32_t flags;
    float scale_x;
    float scale_y;
    float scale_z;
    uint32_t variation_seed;
} VeinInstanceGpu;

typedef struct VeinClusterHeader {
    float center_x;
    float center_y;
    float center_z;
    float radius;
    uint32_t normal_cone;
    float lod_error;
    float parent_error;
    uint32_t group_id;
    uint32_t vertex_offset;
    uint32_t triangle_offset;
    uint32_t counts;
    uint32_t generating_group_id;
} VeinClusterHeader;

typedef struct VeinClusterGroup {
    float center_x;
    float center_y;
    float center_z;
    float radius;
    float lod_error;
    float parent_error;
    uint32_t first_cluster_ref;
    uint32_t cluster_count;
} VeinClusterGroup;

typedef struct VeinVoxelBrickHeader {
    uint32_t occupancy_lo;
    uint32_t occupancy_hi;
    uint32_t attribute_offset;
    uint32_t flags;
    float origin_x;
    float origin_y;
    float origin_z;
    float voxel_size;
} VeinVoxelBrickHeader;

typedef struct VeinVisibleCluster {
    uint32_t instance_index;
    uint32_t cluster_index;
} VeinVisibleCluster;

typedef struct VeinDispatchIndirectArgs {
    uint32_t x;
    uint32_t y;
    uint32_t z;
} VeinDispatchIndirectArgs;

typedef struct VeinDrawIndexedIndirectArgs {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t vertex_offset;
    uint32_t first_instance;
} VeinDrawIndexedIndirectArgs;

typedef struct VeinClusterVertex {
    float px;
    float py;
    float pz;
    uint32_t packed_normal;
} VeinClusterVertex;

_Static_assert(sizeof(VeinInstanceGpu) == 48, "InstanceGpu stride must be 48B");
_Static_assert(offsetof(VeinInstanceGpu, asset_id) == 12, "InstanceGpu.asset_id offset");
_Static_assert(offsetof(VeinInstanceGpu, rot_xy) == 16, "InstanceGpu.rot_xy offset");
_Static_assert(offsetof(VeinInstanceGpu, scale_x) == 32, "InstanceGpu.scale_x offset");
_Static_assert(offsetof(VeinInstanceGpu, variation_seed) == 44, "InstanceGpu.variation_seed offset");

_Static_assert(sizeof(VeinClusterHeader) == 48, "ClusterHeader stride must be 48B");
_Static_assert(offsetof(VeinClusterHeader, normal_cone) == 16, "ClusterHeader.normal_cone offset");
_Static_assert(offsetof(VeinClusterHeader, counts) == 40, "ClusterHeader.counts offset");
_Static_assert(offsetof(VeinClusterHeader, generating_group_id) == 44, "ClusterHeader.generating_group_id offset");

_Static_assert(sizeof(VeinClusterGroup) == 32, "ClusterGroup stride must be 32B");
_Static_assert(sizeof(VeinVoxelBrickHeader) == 32, "VoxelBrickHeader stride must be 32B");
_Static_assert(offsetof(VeinVoxelBrickHeader, origin_x) == 16, "VoxelBrickHeader.origin_x offset");
_Static_assert(sizeof(VeinVisibleCluster) == 8, "VisibleCluster stride must be 8B");
_Static_assert(sizeof(VeinDispatchIndirectArgs) == 12, "DispatchIndirectArgs stride must be 12B");
_Static_assert(sizeof(VeinDrawIndexedIndirectArgs) == 20, "DrawIndexedIndirectArgs stride must be 20B");
_Static_assert(sizeof(VeinClusterVertex) == 16, "ClusterVertex stride must be 16B");

typedef enum VeinBackendKind {
    VEIN_BACKEND_SIM = 0,
    VEIN_BACKEND_METAL3 = 1,
    VEIN_BACKEND_VULKAN13 = 2,
} VeinBackendKind;

typedef struct VeinDeviceCaps {
    uint32_t backend;
    uint32_t supports_mesh_shaders;
    uint32_t subgroup_width;
    uint32_t max_mesh_verts;
    uint32_t max_mesh_tris;
    uint32_t reverse_z;
    char device_name[128];
} VeinDeviceCaps;

typedef struct VeinFrameTimings {
    uint64_t cull_gpu_ns;
    uint64_t vis_gpu_ns;
    uint64_t hiz_gpu_ns;
    uint64_t shade_gpu_ns;
    uint32_t visible_clusters;
    uint32_t pad0;
} VeinFrameTimings;

typedef struct VeinGpuDevice VeinGpuDevice;

VeinGpuDevice *vein_gpu_create(VeinDeviceCaps *out_caps);
void vein_gpu_destroy(VeinGpuDevice *dev);
int32_t vein_gpu_query_caps(const VeinGpuDevice *dev, VeinDeviceCaps *out_caps);

#ifdef __cplusplus
}
#endif

#endif // VEIN_GPU_ABI_H
