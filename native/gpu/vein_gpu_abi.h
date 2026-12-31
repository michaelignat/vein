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

typedef struct VeinCullWorkItem {
    uint32_t instance_index;
    uint32_t cluster_index;
} VeinCullWorkItem;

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
    uint32_t packed_normal; // Octahedral SNORM16x2
    uint32_t tint_ao;       // R8:G8:B8:AO8 (IEC sRGB8 RGB + linear AO8)
    uint32_t material_wind; // Material12:Sub4:Bend8:Flutter8
} VeinClusterVertex;

// Shader uniform buffers — exact layout match to shaders/*.slang (column-major matrices).

typedef struct VeinCullUniforms {
    float view[16];
    float frustum_planes[24]; // 6 x float4
    float camera_pos_and_lod_scale[4];
    float proj_params[4];
    uint32_t work_item_count;
    uint32_t max_visible_clusters;
    uint32_t hiz_width;
    uint32_t hiz_height;
    uint32_t hiz_mip_count;
    uint32_t enable_hiz;
    uint32_t emit_indexed_fallback;
    uint32_t disable_normal_cone;
} VeinCullUniforms;

typedef struct VeinViewUniforms {
    float view_proj[16];
    uint32_t visible_cluster_count;
    uint32_t vis_pad0;
    uint32_t vis_pad1;
    uint32_t vis_pad2;
    float wind_dir_and_strength[4]; // xyz = unit horizontal wind dir, w = wind strength 0..1.5
    float time_sec;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} VeinViewUniforms;

typedef struct VeinHiZUniforms {
    uint32_t src_width;
    uint32_t src_height;
    uint32_t dst_width;
    uint32_t dst_height;
} VeinHiZUniforms;

typedef struct VeinSynthPbrUniforms {
    uint32_t tex_size;
    uint32_t layer_count;
    uint32_t pad0;
    uint32_t pad1;
} VeinSynthPbrUniforms;

typedef struct VeinShadeUniforms {
    float view_proj[16];
    float sun_dir_and_intensity[4];
    float sky_color_and_ambient[4];
    float camera_pos_and_time[4];   // xyz = camera world pos, w = timeSec
    float wind_dir_and_strength[4]; // xyz = unit horizontal wind dir, w = wind strength 0..1.5
    float fog_color_and_ground_y[4]; // rgb = linear fog color, w = ground elevation Y
    uint32_t screen_width;
    uint32_t screen_height;
    uint32_t debug_view;
    float near_plane;
    float light_vp[3][16];             // 3 x column-major Reverse-Z ortho cascade view-projection
    float cascade_splits[4];           // xyz = cascade far splits (20, 90, 400), w = enableCSM (0 or 1)
    float cascade_texel_depth_scale[4]; // xyz = worldTexelSize / depthRange per cascade, w = shadowMapSize
} VeinShadeUniforms;

typedef struct VeinScatterUniforms {
    float frustum_planes[24];  //   0 (96B) 6 x inward-facing normalized planes
    float camera_and_cell[4];  //  96 (16B) xyz = camera world pos, w = cellSize
    uint32_t instance_base;    // 112 (4B)
    uint32_t work_base;        // 116 (4B)
    uint32_t capacity;         // 120 (4B)
    uint32_t seed;             // 124 (4B)
} VeinScatterUniforms;

typedef struct VeinTerrainMetaUniforms {
    float origin_xz_inv_step_res[4]; // 0 (16B) xy = originXZ, z = invStep, w = gridRes
} VeinTerrainMetaUniforms;

typedef struct VeinTaaUniforms {
    float inv_vp[16];          //   0 (64B) column-major inverse current view-projection
    float prev_vp[16];         //  64 (64B) column-major previous frame view-projection
    float jitter_uv[4];        // 128 (16B) xy = cur jitter UV, zw = prev jitter UV
    float prev_wind[4];        // 144 (16B) xyz = prev unit wind dir, w = prev wind strength
    float prev_time_sec;       // 160 (4B)
    uint32_t width;            // 164 (4B)
    uint32_t height;           // 168 (4B)
    uint32_t reset;            // 172 (4B)
} VeinTaaUniforms;

typedef struct VeinM9Uniforms {
    float origin_size[2][4];   //   0 (32B) xyz minimum snapped to voxel size, w = voxel metres (0.5m / 2.0m)
    float fog_params[4];       //  32 (16B) near, far, density, albedo
    uint32_t control[4];       //  48 (16B) x=frame, y=enableGI, z=enableFog, w=reset
} VeinM9Uniforms;

typedef struct VeinBloomUniforms {
    float inv_source_size[2];     // 0 (8B)
    uint32_t destination_size[2]; // 8 (8B)
} VeinBloomUniforms;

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
_Static_assert(sizeof(VeinCullWorkItem) == 8, "CullWorkItem stride must be 8B");
_Static_assert(offsetof(VeinCullWorkItem, cluster_index) == 4, "CullWorkItem.cluster_index offset");
_Static_assert(sizeof(VeinDispatchIndirectArgs) == 12, "DispatchIndirectArgs stride must be 12B");
_Static_assert(sizeof(VeinDrawIndexedIndirectArgs) == 20, "DrawIndexedIndirectArgs stride must be 20B");
_Static_assert(sizeof(VeinClusterVertex) == 24, "ClusterVertex stride must be 24B");
_Static_assert(offsetof(VeinClusterVertex, px) == 0, "ClusterVertex.px offset");
_Static_assert(offsetof(VeinClusterVertex, py) == 4, "ClusterVertex.py offset");
_Static_assert(offsetof(VeinClusterVertex, pz) == 8, "ClusterVertex.pz offset");
_Static_assert(offsetof(VeinClusterVertex, packed_normal) == 12, "ClusterVertex.packed_normal offset");
_Static_assert(offsetof(VeinClusterVertex, tint_ao) == 16, "ClusterVertex.tint_ao offset");
_Static_assert(offsetof(VeinClusterVertex, material_wind) == 20, "ClusterVertex.material_wind offset");

_Static_assert(sizeof(VeinCullUniforms) == 224, "CullUniforms size must be 224B");
_Static_assert(offsetof(VeinCullUniforms, view) == 0, "CullUniforms.view offset");
_Static_assert(offsetof(VeinCullUniforms, frustum_planes) == 64, "CullUniforms.frustum_planes offset");
_Static_assert(offsetof(VeinCullUniforms, camera_pos_and_lod_scale) == 160, "CullUniforms.camera_pos_and_lod_scale offset");
_Static_assert(offsetof(VeinCullUniforms, proj_params) == 176, "CullUniforms.proj_params offset");
_Static_assert(offsetof(VeinCullUniforms, work_item_count) == 192, "CullUniforms.work_item_count offset");
_Static_assert(offsetof(VeinCullUniforms, max_visible_clusters) == 196, "CullUniforms.max_visible_clusters offset");
_Static_assert(offsetof(VeinCullUniforms, hiz_width) == 200, "CullUniforms.hiz_width offset");
_Static_assert(offsetof(VeinCullUniforms, hiz_height) == 204, "CullUniforms.hiz_height offset");
_Static_assert(offsetof(VeinCullUniforms, hiz_mip_count) == 208, "CullUniforms.hiz_mip_count offset");
_Static_assert(offsetof(VeinCullUniforms, enable_hiz) == 212, "CullUniforms.enable_hiz offset");
_Static_assert(offsetof(VeinCullUniforms, emit_indexed_fallback) == 216, "CullUniforms.emit_indexed_fallback offset");
_Static_assert(offsetof(VeinCullUniforms, disable_normal_cone) == 220, "CullUniforms.disable_normal_cone offset");

_Static_assert(sizeof(VeinViewUniforms) == 112, "ViewUniforms size must be 112B");
_Static_assert(offsetof(VeinViewUniforms, view_proj) == 0, "ViewUniforms.view_proj offset");
_Static_assert(offsetof(VeinViewUniforms, visible_cluster_count) == 64, "ViewUniforms.visible_cluster_count offset");
_Static_assert(offsetof(VeinViewUniforms, vis_pad2) == 76, "ViewUniforms.vis_pad2 offset");
_Static_assert(offsetof(VeinViewUniforms, wind_dir_and_strength) == 80, "ViewUniforms.wind_dir_and_strength offset");
_Static_assert(offsetof(VeinViewUniforms, time_sec) == 96, "ViewUniforms.time_sec offset");
_Static_assert(offsetof(VeinViewUniforms, pad0) == 100, "ViewUniforms.pad0 offset");
_Static_assert(offsetof(VeinViewUniforms, pad1) == 104, "ViewUniforms.pad1 offset");
_Static_assert(offsetof(VeinViewUniforms, pad2) == 108, "ViewUniforms.pad2 offset");

_Static_assert(sizeof(VeinHiZUniforms) == 16, "HiZUniforms size must be 16B");
_Static_assert(offsetof(VeinHiZUniforms, src_width) == 0, "HiZUniforms.src_width offset");
_Static_assert(offsetof(VeinHiZUniforms, src_height) == 4, "HiZUniforms.src_height offset");
_Static_assert(offsetof(VeinHiZUniforms, dst_width) == 8, "HiZUniforms.dst_width offset");
_Static_assert(offsetof(VeinHiZUniforms, dst_height) == 12, "HiZUniforms.dst_height offset");

_Static_assert(sizeof(VeinSynthPbrUniforms) == 16, "SynthPbrUniforms size must be 16B");
_Static_assert(offsetof(VeinSynthPbrUniforms, tex_size) == 0, "SynthPbrUniforms.tex_size offset");
_Static_assert(offsetof(VeinSynthPbrUniforms, layer_count) == 4, "SynthPbrUniforms.layer_count offset");
_Static_assert(offsetof(VeinSynthPbrUniforms, pad0) == 8, "SynthPbrUniforms.pad0 offset");
_Static_assert(offsetof(VeinSynthPbrUniforms, pad1) == 12, "SynthPbrUniforms.pad1 offset");

_Static_assert(sizeof(VeinShadeUniforms) == 384, "ShadeUniforms size must be 384B");
_Static_assert(offsetof(VeinShadeUniforms, view_proj) == 0, "ShadeUniforms.view_proj offset");
_Static_assert(offsetof(VeinShadeUniforms, sun_dir_and_intensity) == 64, "ShadeUniforms.sun_dir_and_intensity offset");
_Static_assert(offsetof(VeinShadeUniforms, sky_color_and_ambient) == 80, "ShadeUniforms.sky_color_and_ambient offset");
_Static_assert(offsetof(VeinShadeUniforms, camera_pos_and_time) == 96, "ShadeUniforms.camera_pos_and_time offset");
_Static_assert(offsetof(VeinShadeUniforms, wind_dir_and_strength) == 112, "ShadeUniforms.wind_dir_and_strength offset");
_Static_assert(offsetof(VeinShadeUniforms, fog_color_and_ground_y) == 128, "ShadeUniforms.fog_color_and_ground_y offset");
_Static_assert(offsetof(VeinShadeUniforms, screen_width) == 144, "ShadeUniforms.screen_width offset");
_Static_assert(offsetof(VeinShadeUniforms, screen_height) == 148, "ShadeUniforms.screen_height offset");
_Static_assert(offsetof(VeinShadeUniforms, debug_view) == 152, "ShadeUniforms.debug_view offset");
_Static_assert(offsetof(VeinShadeUniforms, near_plane) == 156, "ShadeUniforms.near_plane offset");
_Static_assert(offsetof(VeinShadeUniforms, light_vp) == 160, "ShadeUniforms.light_vp offset");
_Static_assert(offsetof(VeinShadeUniforms, cascade_splits) == 352, "ShadeUniforms.cascade_splits offset");
_Static_assert(offsetof(VeinShadeUniforms, cascade_texel_depth_scale) == 368, "ShadeUniforms.cascade_texel_depth_scale offset");

_Static_assert(sizeof(VeinScatterUniforms) == 128, "ScatterUniforms size must be 128B");
_Static_assert(offsetof(VeinScatterUniforms, frustum_planes) == 0, "ScatterUniforms.frustum_planes offset");
_Static_assert(offsetof(VeinScatterUniforms, camera_and_cell) == 96, "ScatterUniforms.camera_and_cell offset");
_Static_assert(offsetof(VeinScatterUniforms, instance_base) == 112, "ScatterUniforms.instance_base offset");
_Static_assert(offsetof(VeinScatterUniforms, work_base) == 116, "ScatterUniforms.work_base offset");
_Static_assert(offsetof(VeinScatterUniforms, capacity) == 120, "ScatterUniforms.capacity offset");
_Static_assert(offsetof(VeinScatterUniforms, seed) == 124, "ScatterUniforms.seed offset");

_Static_assert(sizeof(VeinTerrainMetaUniforms) == 16, "TerrainMetaUniforms size must be 16B");
_Static_assert(offsetof(VeinTerrainMetaUniforms, origin_xz_inv_step_res) == 0, "TerrainMetaUniforms.origin_xz_inv_step_res offset");

_Static_assert(sizeof(VeinTaaUniforms) == 176, "TaaUniforms size must be 176B");
_Static_assert(offsetof(VeinTaaUniforms, inv_vp) == 0, "TaaUniforms.inv_vp offset");
_Static_assert(offsetof(VeinTaaUniforms, prev_vp) == 64, "TaaUniforms.prev_vp offset");
_Static_assert(offsetof(VeinTaaUniforms, jitter_uv) == 128, "TaaUniforms.jitter_uv offset");
_Static_assert(offsetof(VeinTaaUniforms, prev_wind) == 144, "TaaUniforms.prev_wind offset");
_Static_assert(offsetof(VeinTaaUniforms, prev_time_sec) == 160, "TaaUniforms.prev_time_sec offset");
_Static_assert(offsetof(VeinTaaUniforms, width) == 164, "TaaUniforms.width offset");
_Static_assert(offsetof(VeinTaaUniforms, height) == 168, "TaaUniforms.height offset");
_Static_assert(offsetof(VeinTaaUniforms, reset) == 172, "TaaUniforms.reset offset");

_Static_assert(sizeof(VeinM9Uniforms) == 64, "M9Uniforms size must be 64B");
_Static_assert(offsetof(VeinM9Uniforms, origin_size) == 0, "M9Uniforms.origin_size offset");
_Static_assert(offsetof(VeinM9Uniforms, fog_params) == 32, "M9Uniforms.fog_params offset");
_Static_assert(offsetof(VeinM9Uniforms, control) == 48, "M9Uniforms.control offset");

_Static_assert(sizeof(VeinBloomUniforms) == 16, "BloomUniforms size must be 16B");
_Static_assert(offsetof(VeinBloomUniforms, inv_source_size) == 0, "BloomUniforms.inv_source_size offset");
_Static_assert(offsetof(VeinBloomUniforms, destination_size) == 8, "BloomUniforms.destination_size offset");

typedef enum VeinBackendKind {
    VEIN_BACKEND_SIM = 0,
    VEIN_BACKEND_METAL3 = 1,
    VEIN_BACKEND_VULKAN13 = 2,
} VeinBackendKind;

typedef enum VeinDebugView {
    VEIN_DEBUG_SHADED = 0,
    VEIN_DEBUG_CLUSTER_ID = 1,
    VEIN_DEBUG_LOD_LEVEL = 2,
    VEIN_DEBUG_DEPTH = 3,
    VEIN_DEBUG_NORMALS = 4,
    VEIN_DEBUG_VERTEX_AO = 5,
} VeinDebugView;

#define VEIN_MOOD_GOLDEN   0u
#define VEIN_MOOD_OVERCAST 1u
#define VEIN_MOOD_NOON     2u
#define VEIN_MOOD_DUSK     3u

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
    uint64_t scatter_gpu_ns;
    uint64_t csm_gpu_ns;
    uint64_t vgi_gpu_ns;
    uint64_t froxel_gpu_ns;
    uint64_t bloom_gpu_ns;
    uint64_t taa_gpu_ns;
    uint64_t total_gpu_ns;
} VeinFrameTimings;

typedef struct VeinCamera {
    float view[16];                    // Column-major right-handed view matrix
    float view_proj[16];               // Column-major Reverse-Z view-projection matrix
    float frustum_planes[24];          // 6 x float4 inward-facing normalized planes
    float camera_pos_and_lod_scale[4]; // xyz = world pos, w = pixelsPerUnit / maxErrorPx
    float proj_params[4];              // x = proj[0][0], y = proj[1][1], z = nearPlane, w = 0
    float sun_dir_and_intensity[4];    // xyz = sun dir, w = intensity
    float sky_color_and_ambient[4];    // rgb = sky color, a = ambient
    uint32_t enable_hiz;
    float time_sec;                    // Optional elapsed time in seconds for GPU wind
    uint32_t mood;                     // VEIN_MOOD_GOLDEN..VEIN_MOOD_DUSK
    uint32_t pad1;
    float wind_dir[3];                 // Optional unit horizontal wind dir (zero => default)
    float wind_strength;               // Optional wind strength 0..1.5
    float fog_color[3];                // Optional linear RGB fog color (zero => default)
    float ground_y;                    // Optional ground elevation Y for height fog
} VeinCamera;

_Static_assert(sizeof(VeinFrameTimings) == 96, "FrameTimings size must be 96B");
_Static_assert(offsetof(VeinFrameTimings, cull_gpu_ns) == 0, "FrameTimings.cull_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, vis_gpu_ns) == 8, "FrameTimings.vis_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, hiz_gpu_ns) == 16, "FrameTimings.hiz_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, shade_gpu_ns) == 24, "FrameTimings.shade_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, visible_clusters) == 32, "FrameTimings.visible_clusters offset");
_Static_assert(offsetof(VeinFrameTimings, scatter_gpu_ns) == 40, "FrameTimings.scatter_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, csm_gpu_ns) == 48, "FrameTimings.csm_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, vgi_gpu_ns) == 56, "FrameTimings.vgi_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, froxel_gpu_ns) == 64, "FrameTimings.froxel_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, bloom_gpu_ns) == 72, "FrameTimings.bloom_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, taa_gpu_ns) == 80, "FrameTimings.taa_gpu_ns offset");
_Static_assert(offsetof(VeinFrameTimings, total_gpu_ns) == 88, "FrameTimings.total_gpu_ns offset");
_Static_assert(sizeof(VeinCamera) == 336, "Camera size must be 336B");
_Static_assert(offsetof(VeinCamera, view_proj) == 64, "Camera.view_proj offset");
_Static_assert(offsetof(VeinCamera, frustum_planes) == 128, "Camera.frustum_planes offset");
_Static_assert(offsetof(VeinCamera, camera_pos_and_lod_scale) == 224, "Camera.camera_pos_and_lod_scale offset");
_Static_assert(offsetof(VeinCamera, proj_params) == 240, "Camera.proj_params offset");
_Static_assert(offsetof(VeinCamera, sun_dir_and_intensity) == 256, "Camera.sun_dir_and_intensity offset");
_Static_assert(offsetof(VeinCamera, sky_color_and_ambient) == 272, "Camera.sky_color_and_ambient offset");
_Static_assert(offsetof(VeinCamera, enable_hiz) == 288, "Camera.enable_hiz offset");
_Static_assert(offsetof(VeinCamera, time_sec) == 292, "Camera.time_sec offset");
_Static_assert(offsetof(VeinCamera, mood) == 296, "Camera.mood offset");
_Static_assert(offsetof(VeinCamera, wind_dir) == 304, "Camera.wind_dir offset");
_Static_assert(offsetof(VeinCamera, wind_strength) == 316, "Camera.wind_strength offset");
_Static_assert(offsetof(VeinCamera, fog_color) == 320, "Camera.fog_color offset");
_Static_assert(offsetof(VeinCamera, ground_y) == 332, "Camera.ground_y offset");

typedef struct VeinViewerConfig {
    VeinCamera initial_camera;  //   0 (336B)
    uint32_t width;             // 336 (logical points; 0 => 1280)
    uint32_t height;            // 340 (logical points; 0 => 720)
    uint32_t debug_view;        // 344 (0..5)
    uint32_t flags;             // 348 (reserved; must be 0)
    float move_speed;           // 352 (m/s; 0 => 5.0)
    float sprint_multiplier;    // 356 (0 => 4.0)
    float mouse_sensitivity;    // 360 (rad/delta; 0 => 0.0025)
    float max_error_px;         // 364 (0 => 1.5)
} VeinViewerConfig;

_Static_assert(sizeof(VeinViewerConfig) == 368, "ViewerConfig size must be 368B");
_Static_assert(_Alignof(VeinViewerConfig) == 4, "ViewerConfig alignment must be 4B");
_Static_assert(offsetof(VeinViewerConfig, width) == 336, "ViewerConfig.width offset");
_Static_assert(offsetof(VeinViewerConfig, move_speed) == 352, "ViewerConfig.move_speed offset");
_Static_assert(offsetof(VeinViewerConfig, max_error_px) == 364, "ViewerConfig.max_error_px offset");

typedef struct VeinShaderBlob {
    const void *data;
    size_t size;
} VeinShaderBlob;

typedef struct VeinShaderBundleDesc {
    VeinShaderBlob cull_clusters;       // SPIR-V (Vulkan 1.3) or MSL source / metallib (Metal 3)
    VeinShaderBlob vis_mesh;            // SPIR-V (Vulkan 1.3) or MSL source / metallib (Metal 3)
    VeinShaderBlob vis_frag;            // SPIR-V (Vulkan 1.3) or MSL source / metallib (Metal 3)
    VeinShaderBlob hiz_reduce;          // SPIR-V (Vulkan 1.3) or MSL source / metallib (Metal 3)
    VeinShaderBlob shade_visibility;    // SPIR-V (Vulkan 1.3) or MSL source / metallib (Metal 3)
    VeinShaderBlob synth_pbr_compute;   // Optional: GPU-synthesized 6-layer PBR texture compute shader
    VeinShaderBlob shadow_mesh;         // Optional: Depth-only 3-cascade CSM mesh shader
    VeinShaderBlob scatter_groundcover; // Optional: GPU-driven micro-groundcover scatter compute shader
    VeinShaderBlob taa_resolve;         // Optional: Temporal anti-aliasing + AgX resolve compute shader
    VeinShaderBlob voxel_gi_inject;     // Optional: M9 2-cascade voxel GI direct lighting injection compute shader
    VeinShaderBlob voxel_gi_smooth;     // Optional: M9 2-cascade voxel GI 6-neighbor diffusion compute shader
    VeinShaderBlob froxel_scatter;      // Optional: M9 160x90x64 froxel volumetric light scattering compute shader
    VeinShaderBlob froxel_accumulate;   // Optional: M9 160x90x64 froxel Beer-Lambert front-to-back integration compute shader
    VeinShaderBlob bloom_downsample;    // Optional: M9 4-mip Karis-weighted bloom downsample compute shader
    VeinShaderBlob bloom_upsample;      // Optional: M9 4-mip 9-tap tent bloom upsample compute shader
} VeinShaderBundleDesc;

_Static_assert(sizeof(VeinShaderBundleDesc) == 240, "ShaderBundleDesc size must be 240B");
_Static_assert(offsetof(VeinShaderBundleDesc, scatter_groundcover) == 112, "ShaderBundleDesc.scatter_groundcover offset");
_Static_assert(offsetof(VeinShaderBundleDesc, taa_resolve) == 128, "ShaderBundleDesc.taa_resolve offset");
_Static_assert(offsetof(VeinShaderBundleDesc, voxel_gi_inject) == 144, "ShaderBundleDesc.voxel_gi_inject offset");
_Static_assert(offsetof(VeinShaderBundleDesc, voxel_gi_smooth) == 160, "ShaderBundleDesc.voxel_gi_smooth offset");
_Static_assert(offsetof(VeinShaderBundleDesc, froxel_scatter) == 176, "ShaderBundleDesc.froxel_scatter offset");
_Static_assert(offsetof(VeinShaderBundleDesc, froxel_accumulate) == 192, "ShaderBundleDesc.froxel_accumulate offset");
_Static_assert(offsetof(VeinShaderBundleDesc, bloom_downsample) == 208, "ShaderBundleDesc.bloom_downsample offset");
_Static_assert(offsetof(VeinShaderBundleDesc, bloom_upsample) == 224, "ShaderBundleDesc.bloom_upsample offset");

// 16 bytes — matches gSpecies StructuredBuffer<uint4> in shaders/scatter_groundcover.slang
typedef struct VeinGroundcoverSpecies {
    uint32_t asset_id;
    uint32_t first_cluster;
    uint32_t cluster_count;
    uint32_t material_id;
} VeinGroundcoverSpecies;

_Static_assert(sizeof(VeinGroundcoverSpecies) == 16, "GroundcoverSpecies stride must be 16B");
_Static_assert(offsetof(VeinGroundcoverSpecies, asset_id) == 0, "GroundcoverSpecies.asset_id offset");
_Static_assert(offsetof(VeinGroundcoverSpecies, first_cluster) == 4, "GroundcoverSpecies.first_cluster offset");
_Static_assert(offsetof(VeinGroundcoverSpecies, cluster_count) == 8, "GroundcoverSpecies.cluster_count offset");
_Static_assert(offsetof(VeinGroundcoverSpecies, material_id) == 12, "GroundcoverSpecies.material_id offset");

typedef struct VeinGroundcoverDesc {
    const float *terrain_height_normals_rgba32f;
    uint32_t terrain_res;
    float origin_x;
    float origin_z;
    float inv_step;
    const VeinGroundcoverSpecies *species;
    uint32_t species_count;
    uint32_t instance_base;
    uint32_t work_base;
    uint32_t capacity;
    uint32_t seed;
} VeinGroundcoverDesc;

typedef struct VeinSceneUploadDesc {
    const VeinInstanceGpu *instances;
    uint32_t instance_count;
    const VeinClusterHeader *clusters;
    uint32_t cluster_count;
    const VeinCullWorkItem *work_items; // Optional: NULL + count 0 expands all instance x cluster pairs
    uint32_t work_item_count;
    const VeinClusterVertex *vertices;
    uint32_t vertex_count;
    const uint32_t *triangles; // 3 x U8 local indices packed per U32
    uint32_t triangle_count;
    uint32_t max_visible_clusters; // 0 => defaults to work_item_count (min 1)
} VeinSceneUploadDesc;

typedef struct VeinGpuDevice VeinGpuDevice;
typedef struct VeinGpuScene VeinGpuScene;

VeinGpuDevice *vein_gpu_create(VeinDeviceCaps *out_caps);
void vein_gpu_destroy(VeinGpuDevice *dev);
int32_t vein_gpu_query_caps(const VeinGpuDevice *dev, VeinDeviceCaps *out_caps);

int32_t vein_gpu_load_shaders(VeinGpuDevice *dev, const VeinShaderBundleDesc *bundle);
int32_t vein_gpu_upload_pbr_textures(
    VeinGpuDevice *dev,
    uint32_t width,
    uint32_t height,
    uint32_t layer_count,
    const uint8_t *albedo_ao_rgba8,
    const uint8_t *normal_rh_rgba8
);

VeinGpuScene *vein_gpu_upload_scene(VeinGpuDevice *dev, const VeinSceneUploadDesc *desc);
void vein_gpu_destroy_scene(VeinGpuDevice *dev, VeinGpuScene *scene);
int32_t vein_gpu_configure_groundcover(
    VeinGpuDevice *dev,
    VeinGpuScene *scene,
    const VeinGroundcoverDesc *desc
);
int32_t vein_gpu_upload_voxels(
    VeinGpuDevice *dev,
    VeinGpuScene *scene,
    const VeinVoxelBrickHeader *bricks,
    uint32_t brick_count,
    const uint64_t *attrs,
    uint32_t attr_count
);

int32_t vein_gpu_render_headless(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinCamera *camera,
    uint32_t width,
    uint32_t height,
    uint32_t debug_view,
    uint8_t *out_rgba8,
    VeinFrameTimings *out_timings
);

// Runs an interactive live fly-cam viewport until the user closes the window.
// Returns 0 on clean exit, -1 on invalid arguments or render failure, -3 on unsupported headless hosts.
int32_t vein_gpu_run_interactive_viewer(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinViewerConfig *cfg
);

#ifdef __cplusplus
}
#endif

#endif // VEIN_GPU_ABI_H
