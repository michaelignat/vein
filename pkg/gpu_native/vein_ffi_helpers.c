#include "../../native/gpu/vein_gpu_abi.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

// Zero-logic flat-slice FFI adapters so Blood stays 100% zero-unsafe when
// passing slice buffers into VeinShaderBundleDesc / VeinSceneUploadDesc / VeinGroundcoverDesc.

static inline VeinShaderBlob vein_ffi_blob(const uint8_t *data, size_t size) {
    VeinShaderBlob b;
    b.data = (size > 0u) ? (const void *)data : NULL;
    b.size = size;
    return b;
}

int32_t vein_ffi_load_shaders_15(
    VeinGpuDevice *dev,
    const uint8_t *cull_data, size_t cull_size,
    const uint8_t *vis_mesh_data, size_t vis_mesh_size,
    const uint8_t *vis_frag_data, size_t vis_frag_size,
    const uint8_t *hiz_data, size_t hiz_size,
    const uint8_t *shade_data, size_t shade_size,
    const uint8_t *synth_pbr_data, size_t synth_pbr_size,
    const uint8_t *shadow_mesh_data, size_t shadow_mesh_size,
    const uint8_t *scatter_data, size_t scatter_size,
    const uint8_t *taa_data, size_t taa_size,
    const uint8_t *vgi_inject_data, size_t vgi_inject_size,
    const uint8_t *vgi_smooth_data, size_t vgi_smooth_size,
    const uint8_t *froxel_scatter_data, size_t froxel_scatter_size,
    const uint8_t *froxel_accum_data, size_t froxel_accum_size,
    const uint8_t *bloom_down_data, size_t bloom_down_size,
    const uint8_t *bloom_up_data, size_t bloom_up_size
) {
    VeinShaderBundleDesc bundle;
    bundle.cull_clusters = vein_ffi_blob(cull_data, cull_size);
    bundle.vis_mesh = vein_ffi_blob(vis_mesh_data, vis_mesh_size);
    bundle.vis_frag = vein_ffi_blob(vis_frag_data, vis_frag_size);
    bundle.hiz_reduce = vein_ffi_blob(hiz_data, hiz_size);
    bundle.shade_visibility = vein_ffi_blob(shade_data, shade_size);
    bundle.synth_pbr_compute = vein_ffi_blob(synth_pbr_data, synth_pbr_size);
    bundle.shadow_mesh = vein_ffi_blob(shadow_mesh_data, shadow_mesh_size);
    bundle.scatter_groundcover = vein_ffi_blob(scatter_data, scatter_size);
    bundle.taa_resolve = vein_ffi_blob(taa_data, taa_size);
    bundle.voxel_gi_inject = vein_ffi_blob(vgi_inject_data, vgi_inject_size);
    bundle.voxel_gi_smooth = vein_ffi_blob(vgi_smooth_data, vgi_smooth_size);
    bundle.froxel_scatter = vein_ffi_blob(froxel_scatter_data, froxel_scatter_size);
    bundle.froxel_accumulate = vein_ffi_blob(froxel_accum_data, froxel_accum_size);
    bundle.bloom_downsample = vein_ffi_blob(bloom_down_data, bloom_down_size);
    bundle.bloom_upsample = vein_ffi_blob(bloom_up_data, bloom_up_size);
    return vein_gpu_load_shaders(dev, &bundle);
}

VeinGpuScene *vein_ffi_upload_scene_flat(
    VeinGpuDevice *dev,
    const VeinInstanceGpu *instances, size_t instance_count,
    const VeinClusterHeader *clusters, size_t cluster_count,
    const VeinCullWorkItem *work_items, size_t work_item_count,
    const VeinClusterVertex *vertices, size_t vertex_count,
    const uint32_t *triangles, size_t triangle_count,
    uint32_t max_visible_clusters
) {
    if (instance_count > UINT32_MAX || cluster_count > UINT32_MAX ||
        work_item_count > UINT32_MAX || vertex_count > UINT32_MAX ||
        triangle_count > UINT32_MAX) {
        return NULL;
    }
    VeinSceneUploadDesc desc;
    desc.instances = (instance_count > 0u) ? instances : NULL;
    desc.instance_count = (uint32_t)instance_count;
    desc.clusters = (cluster_count > 0u) ? clusters : NULL;
    desc.cluster_count = (uint32_t)cluster_count;
    desc.work_items = (work_item_count > 0u) ? work_items : NULL;
    desc.work_item_count = (uint32_t)work_item_count;
    desc.vertices = (vertex_count > 0u) ? vertices : NULL;
    desc.vertex_count = (uint32_t)vertex_count;
    desc.triangles = (triangle_count > 0u) ? triangles : NULL;
    desc.triangle_count = (uint32_t)triangle_count;
    desc.max_visible_clusters = max_visible_clusters;
    return vein_gpu_upload_scene(dev, &desc);
}

int32_t vein_ffi_configure_groundcover_flat(
    VeinGpuDevice *dev,
    VeinGpuScene *scene,
    const float *terrain_rgba32f, size_t terrain_floats,
    uint32_t terrain_res,
    float origin_x,
    float origin_z,
    float inv_step,
    const VeinGroundcoverSpecies *species, size_t species_count,
    uint32_t instance_base,
    uint32_t work_base,
    uint32_t capacity,
    uint32_t seed
) {
    if (species_count > UINT32_MAX) {
        return -1;
    }
    if (terrain_res < 2u || terrain_res > 8192u) {
        return -1;
    }
    const uint64_t expected_floats = (uint64_t)terrain_res * (uint64_t)terrain_res * 4u;
    if ((uint64_t)terrain_floats < expected_floats) {
        return -1;
    }
    VeinGroundcoverDesc desc;
    desc.terrain_height_normals_rgba32f = terrain_rgba32f;
    desc.terrain_res = terrain_res;
    desc.origin_x = origin_x;
    desc.origin_z = origin_z;
    desc.inv_step = inv_step;
    desc.species = (species_count > 0u) ? species : NULL;
    desc.species_count = (uint32_t)species_count;
    desc.instance_base = instance_base;
    desc.work_base = work_base;
    desc.capacity = capacity;
    desc.seed = seed;
    return vein_gpu_configure_groundcover(dev, scene, &desc);
}

int32_t vein_ffi_render_headless_no_readback(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinCamera *camera,
    uint32_t width,
    uint32_t height,
    uint32_t debug_view,
    VeinFrameTimings *out_timings
) {
    return vein_gpu_render_headless(
        dev, scene, camera, width, height, debug_view, NULL, out_timings
    );
}
