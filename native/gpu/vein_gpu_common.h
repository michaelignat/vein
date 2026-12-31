#ifndef VEIN_GPU_COMMON_H
#define VEIN_GPU_COMMON_H

#include "vein_gpu_abi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define VEIN_MAX_HIZ_MIPS 16u
// Visibility buffer packs (visClusterIndex << 7) | (triId & 0x7F) into 32 bits -> 25-bit cluster cap.
#define VEIN_MAX_VISIBLE_CLUSTERS 0x01FFFFFFu
#define VEIN_MESH_GRID_STRIDE_X 1024u
#define VEIN_METAL_MAX_MESH_GRID_AXIS 65535u
#define VEIN_METAL_APPLE9_MAX_MESH_GROUPS 1048575u
#define VEIN_CSM_CASCADE_COUNT 3u
#define VEIN_SHADOW_MAP_SIZE 2048u
#define VEIN_PBR_LAYER_COUNT 6u
#define VEIN_PBR_TEX_SIZE 1024u
#define VEIN_MAT_WATER 7u
#define VEIN_MAT_HORIZON 8u
#define VEIN_SCATTER_GRID_DIM 640u
#define VEIN_SCATTER_THREADGROUPS ((VEIN_SCATTER_GRID_DIM * VEIN_SCATTER_GRID_DIM) / 64u)
#define VEIN_SCATTER_DEFAULT_CELL_SIZE 0.12f
#define VEIN_SCATTER_MIN_SPECIES 5u
#define VEIN_CULL_DYNAMIC_WORK_FLAG 0x80000000u

#define VEIN_VOXEL_GI_DIM_XZ 64u
#define VEIN_VOXEL_GI_DIM_Y 32u
#define VEIN_VOXEL_GI_DEPTH 64u
#define VEIN_VOXEL_GI_CELLS (VEIN_VOXEL_GI_DIM_XZ * VEIN_VOXEL_GI_DIM_XZ * VEIN_VOXEL_GI_DEPTH)
#define VEIN_VOXEL_GI_SIZE_C0 0.5f
#define VEIN_VOXEL_GI_SIZE_C1 2.0f
#define VEIN_FROXEL_WIDTH 160u
#define VEIN_FROXEL_HEIGHT 90u
#define VEIN_FROXEL_DEPTH 64u
#define VEIN_BLOOM_MIP_COUNT 4u
#define VEIN_BLOOM_PASS_COUNT 7u
#define VEIN_TAA_RESET_BIT 1u
#define VEIN_TAA_BLOOM_BIT 2u
#define VEIN_BLOOM_KARIS_FLAG 0x80000000u
#define VEIN_BLOOM_AUTO_EXPOSURE_FLAG 0x80000000u
#define VEIN_VIEWER_MAX_DIM 8192u
#define VEIN_VIEWER_MAX_PIXELS 16777216u

typedef struct VeinCsmCascades {
    float light_vp[VEIN_CSM_CASCADE_COUNT][16];
    float frustum_planes[VEIN_CSM_CASCADE_COUNT][24]; // 6 inward-facing unit planes per cascade
    float cascade_splits[4];                          // xyz = 20, 90, 400; w = enableCSM (0 or 1)
    float texel_depth_scale[4];                       // xyz = texelWorld / depthRange; w = shadowMapSize
    float texel_world[VEIN_CSM_CASCADE_COUNT];        // world-space shadow texel size per cascade
} VeinCsmCascades;

static inline uint32_t vein_sanitize_mood(uint32_t mood) {
    return (mood <= VEIN_MOOD_DUSK) ? mood : VEIN_MOOD_GOLDEN;
}

static inline const char *vein_mood_name(uint32_t mood) {
    switch (vein_sanitize_mood(mood)) {
        case VEIN_MOOD_OVERCAST: return "Overcast";
        case VEIN_MOOD_NOON:     return "Noon";
        case VEIN_MOOD_DUSK:     return "Dusk";
        case VEIN_MOOD_GOLDEN:
        default:                 return "Golden";
    }
}

static inline void vein_apply_forest_mood(VeinCamera *cam, uint32_t mood) {
    if (!cam) {
        return;
    }
    const uint32_t m = vein_sanitize_mood(mood);
    cam->mood = m;

    float sx = 0.60f, sy = 0.41f, sz = -0.68f, sun_intensity = 3.20f;
    float sky_r = 0.35f, sky_g = 0.56f, sky_b = 0.88f, ambient = 0.28f;
    float fog_r = 0.22f, fog_g = 0.30f, fog_b = 0.42f;
    float wind_strength = 0.65f;

    switch (m) {
        case VEIN_MOOD_OVERCAST:
            sx = 0.45f; sy = 0.80f; sz = -0.39f; sun_intensity = 0.00f;
            sky_r = 0.54f; sky_g = 0.65f; sky_b = 0.70f; ambient = 0.43f;
            fog_r = 0.36f; fog_g = 0.46f; fog_b = 0.49f;
            wind_strength = 0.32f;
            break;
        case VEIN_MOOD_NOON:
            sx = 0.27f; sy = 0.94f; sz = -0.21f; sun_intensity = 4.20f;
            sky_r = 0.40f; sky_g = 0.62f; sky_b = 0.96f; ambient = 0.24f;
            fog_r = 0.30f; fog_g = 0.42f; fog_b = 0.58f;
            wind_strength = 0.50f;
            break;
        case VEIN_MOOD_DUSK:
            sx = 0.68f; sy = 0.075f; sz = -0.73f; sun_intensity = 2.15f;
            sky_r = 0.105f; sky_g = 0.165f; sky_b = 0.345f; ambient = 0.22f;
            fog_r = 0.105f; fog_g = 0.145f; fog_b = 0.285f;
            wind_strength = 0.24f;
            break;
        case VEIN_MOOD_GOLDEN:
        default:
            break;
    }

    const float inv_len = 1.0f / sqrtf(sx * sx + sy * sy + sz * sz);
    cam->sun_dir_and_intensity[0] = sx * inv_len;
    cam->sun_dir_and_intensity[1] = sy * inv_len;
    cam->sun_dir_and_intensity[2] = sz * inv_len;
    cam->sun_dir_and_intensity[3] = sun_intensity;
    cam->sky_color_and_ambient[0] = sky_r;
    cam->sky_color_and_ambient[1] = sky_g;
    cam->sky_color_and_ambient[2] = sky_b;
    cam->sky_color_and_ambient[3] = ambient;
    cam->fog_color[0] = fog_r;
    cam->fog_color[1] = fog_g;
    cam->fog_color[2] = fog_b;
    cam->wind_strength = wind_strength;
}

static inline uint32_t vein_pack_taa_flags(uint32_t reset_bit, uint32_t bloom_bit, uint32_t mood) {
    return (reset_bit ? VEIN_TAA_RESET_BIT : 0u) |
           (bloom_bit ? VEIN_TAA_BLOOM_BIT : 0u) |
           ((vein_sanitize_mood(mood) & 3u) << 2u);
}

static inline uint32_t vein_div_ceil_u32(uint32_t a, uint32_t b) {
    if (b == 0u) {
        return 0u;
    }
    return a ? (1u + (a - 1u) / b) : 0u;
}

static inline uint32_t vein_compute_mip_count(uint32_t w, uint32_t h) {
    uint32_t m = 1u;
    uint32_t d = w > h ? w : h;
    while (d > 1u && m < VEIN_MAX_HIZ_MIPS) {
        d >>= 1u;
        ++m;
    }
    return m;
}

static inline int32_t vein_validate_scene_upload_desc(const VeinSceneUploadDesc *desc) {
    if (!desc) {
        return -1;
    }
    if ((desc->instance_count > 0u && !desc->instances) ||
        (desc->cluster_count > 0u && !desc->clusters) ||
        (desc->work_item_count > 0u && !desc->work_items) ||
        (desc->vertex_count > 0u && !desc->vertices) ||
        (desc->triangle_count > 0u && !desc->triangles)) {
        return -1;
    }
    return 0;
}

static inline int32_t vein_validate_scene_upload(const VeinSceneUploadDesc *desc) {
    if (vein_validate_scene_upload_desc(desc) != 0) {
        return -1;
    }
    // Bit 31 is reserved for VEIN_CULL_DYNAMIC_WORK_FLAG.
    if (desc->work_item_count > 0x7FFFFFFFu) {
        return -1;
    }
    for (uint32_t i = 0u; i < desc->cluster_count; ++i) {
        const VeinClusterHeader *cl = &desc->clusters[i];
        const uint64_t vert_count = (uint64_t)(cl->counts & 0xFFFFu);
        const uint64_t tri_count = (uint64_t)((cl->counts >> 16u) & 0xFFFFu);
        if ((uint64_t)cl->vertex_offset + vert_count > (uint64_t)desc->vertex_count ||
            (uint64_t)cl->triangle_offset + tri_count > (uint64_t)desc->triangle_count) {
            return -1;
        }
        for (uint64_t t = 0u; t < tri_count; ++t) {
            const uint32_t packed = desc->triangles[cl->triangle_offset + (uint32_t)t];
            const uint32_t i0 = packed & 0xFFu;
            const uint32_t i1 = (packed >> 8u) & 0xFFu;
            const uint32_t i2 = (packed >> 16u) & 0xFFu;
            if (i0 >= vert_count || i1 >= vert_count || i2 >= vert_count) {
                return -1;
            }
        }
    }
    if (desc->work_items) {
        for (uint32_t i = 0u; i < desc->work_item_count; ++i) {
            if (desc->work_items[i].instance_index >= desc->instance_count ||
                desc->work_items[i].cluster_index >= desc->cluster_count) {
                return -1;
            }
        }
    }
    return 0;
}

static inline uint32_t vein_hiz_camera_matches(
    const float prev_view[16],
    const float prev_proj[4],
    const float cur_view[16],
    const float cur_proj[4]
) {
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (!(fabsf(prev_view[i] - cur_view[i]) <= 1e-5f)) {
            return 0u;
        }
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (!(fabsf(prev_proj[i] - cur_proj[i]) <= 1e-5f)) {
            return 0u;
        }
    }
    return 1u;
}

static inline int32_t vein_validate_groundcover_desc(
    const VeinGroundcoverDesc *desc,
    uint32_t cluster_count
) {
    if (!desc || !desc->terrain_height_normals_rgba32f || !desc->species) {
        return -1;
    }
    if (desc->terrain_res < 2u || desc->terrain_res > 8192u ||
        !(desc->inv_step > 0.0f) || desc->species_count == 0u ||
        desc->capacity == 0u || desc->capacity > 0x7FFFFFFFu ||
        desc->instance_base > desc->capacity || desc->work_base > desc->capacity) {
        return -1;
    }
    for (uint32_t i = 0u; i < desc->species_count; ++i) {
        if (desc->species[i].cluster_count > 0u &&
            (cluster_count == 0u || desc->species[i].first_cluster >= cluster_count)) {
            return -1;
        }
    }
    return 0;
}

static inline void vein_fill_scatter_uniforms(
    VeinScatterUniforms *out,
    const VeinCamera *camera,
    uint32_t instance_base,
    uint32_t work_base,
    uint32_t capacity,
    uint32_t seed
) {
    memset(out, 0, sizeof(*out));
    memcpy(out->frustum_planes, camera->frustum_planes, sizeof(out->frustum_planes));
    out->camera_and_cell[0] = camera->camera_pos_and_lod_scale[0];
    out->camera_and_cell[1] = camera->camera_pos_and_lod_scale[1];
    out->camera_and_cell[2] = camera->camera_pos_and_lod_scale[2];
    out->camera_and_cell[3] = VEIN_SCATTER_DEFAULT_CELL_SIZE;
    out->instance_base = instance_base;
    out->work_base = work_base;
    out->capacity = capacity;
    out->seed = seed;
}

static inline void vein_fill_terrain_meta_uniforms(
    VeinTerrainMetaUniforms *out,
    float origin_x,
    float origin_z,
    float inv_step,
    uint32_t terrain_res
) {
    out->origin_xz_inv_step_res[0] = origin_x;
    out->origin_xz_inv_step_res[1] = origin_z;
    out->origin_xz_inv_step_res[2] = inv_step;
    out->origin_xz_inv_step_res[3] = (terrain_res > 1u) ? (float)(terrain_res - 1u) : 0.0f;
}

static inline uint32_t vein_compute_mesh_grid_capacity(
    uint32_t hw_max_x,
    uint32_t hw_max_y,
    uint32_t hw_max_total
) {
    if (hw_max_x == 0u || hw_max_y == 0u || hw_max_total == 0u) {
        return 0u;
    }
    uint64_t cap = 0u;
    if (hw_max_x < VEIN_MESH_GRID_STRIDE_X || hw_max_total < VEIN_MESH_GRID_STRIDE_X) {
        cap = (hw_max_x < hw_max_total) ? (uint64_t)hw_max_x : (uint64_t)hw_max_total;
    } else {
        uint64_t max_rows_total = (uint64_t)hw_max_total / (uint64_t)VEIN_MESH_GRID_STRIDE_X;
        uint64_t rows = ((uint64_t)hw_max_y < max_rows_total) ? (uint64_t)hw_max_y : max_rows_total;
        cap = rows * (uint64_t)VEIN_MESH_GRID_STRIDE_X;
    }
    if (cap > (uint64_t)VEIN_MAX_VISIBLE_CLUSTERS) {
        cap = (uint64_t)VEIN_MAX_VISIBLE_CLUSTERS;
    }
    return (uint32_t)cap;
}

static inline void vein_compute_mesh_grid_dims(
    uint32_t visible_count,
    uint32_t *out_x,
    uint32_t *out_y
) {
    uint32_t gx = 0u;
    uint32_t gy = 1u;
    if (visible_count > 0u) {
        gx = (visible_count < VEIN_MESH_GRID_STRIDE_X) ? visible_count : VEIN_MESH_GRID_STRIDE_X;
        gy = (uint32_t)(((uint64_t)visible_count + (uint64_t)(VEIN_MESH_GRID_STRIDE_X - 1u)) /
                        (uint64_t)VEIN_MESH_GRID_STRIDE_X);
    }
    if (out_x) {
        *out_x = gx;
    }
    if (out_y) {
        *out_y = gy;
    }
}

static inline uint32_t vein_clamp_max_visible_clusters(
    uint32_t requested,
    uint32_t work_count,
    uint32_t hw_dispatch_limit
) {
    uint32_t max_vis = requested ? requested : (work_count ? work_count : 1u);
    if (max_vis > VEIN_MAX_VISIBLE_CLUSTERS) {
        max_vis = VEIN_MAX_VISIBLE_CLUSTERS;
    }
    if (hw_dispatch_limit > 0u && max_vis > hw_dispatch_limit) {
        max_vis = hw_dispatch_limit;
    }
    return max_vis;
}

static inline uint32_t vein_compute_shadow_work_prefix(
    const VeinInstanceGpu *instances,
    uint32_t instance_count,
    const VeinCullWorkItem *work_items,
    uint32_t static_work_count
) {
    if (!instances || !work_items || instance_count == 0u || static_work_count == 0u) {
        return static_work_count;
    }
    uint32_t n = static_work_count;
    while (n > 0u) {
        const uint32_t inst_idx = work_items[n - 1u].instance_index;
        if (inst_idx >= instance_count) {
            break;
        }
        const uint32_t mat_id = instances[inst_idx].material_id;
        if (mat_id != VEIN_MAT_HORIZON && mat_id != VEIN_MAT_WATER) {
            break;
        }
        --n;
    }
    return n;
}

static inline int32_t vein_prepare_work_items(
    const VeinSceneUploadDesc *desc,
    const VeinCullWorkItem **out_items,
    uint32_t *out_count,
    VeinCullWorkItem **out_owned_work
) {
    *out_items = desc->work_items;
    *out_count = desc->work_item_count;
    *out_owned_work = NULL;

    if (!desc->work_items && desc->work_item_count == 0u &&
        desc->instance_count > 0u && desc->cluster_count > 0u) {
        uint64_t total = (uint64_t)desc->instance_count * (uint64_t)desc->cluster_count;
        if (total > UINT32_MAX || total > (uint64_t)(SIZE_MAX / sizeof(VeinCullWorkItem))) {
            return -1;
        }
        VeinCullWorkItem *auto_work = (VeinCullWorkItem *)malloc((size_t)total * sizeof(VeinCullWorkItem));
        if (!auto_work) {
            return -1;
        }
        uint32_t k = 0u;
        for (uint32_t i = 0u; i < desc->instance_count; ++i) {
            for (uint32_t c = 0u; c < desc->cluster_count; ++c) {
                auto_work[k].instance_index = i;
                auto_work[k].cluster_index = c;
                ++k;
            }
        }
        *out_items = auto_work;
        *out_count = k;
        *out_owned_work = auto_work;
    }
    return 0;
}

static inline void vein_fill_cull_uniforms(
    VeinCullUniforms *out,
    const VeinCamera *camera,
    uint32_t work_item_count,
    uint32_t max_visible_clusters,
    uint32_t hiz_width,
    uint32_t hiz_height,
    uint32_t hiz_mip_count,
    uint32_t enable_hiz,
    uint32_t emit_indexed_fallback
) {
    memset(out, 0, sizeof(*out));
    memcpy(out->view, camera->view, sizeof(out->view));
    memcpy(out->frustum_planes, camera->frustum_planes, sizeof(out->frustum_planes));
    memcpy(out->camera_pos_and_lod_scale, camera->camera_pos_and_lod_scale, sizeof(out->camera_pos_and_lod_scale));
    memcpy(out->proj_params, camera->proj_params, sizeof(out->proj_params));
    out->proj_params[3] = 0.0f;
    out->work_item_count = work_item_count;
    out->max_visible_clusters = max_visible_clusters;
    out->hiz_width = hiz_width;
    out->hiz_height = hiz_height;
    out->hiz_mip_count = hiz_mip_count;
    out->enable_hiz = enable_hiz;
    out->emit_indexed_fallback = emit_indexed_fallback;
    out->disable_normal_cone = 0u;
}

static inline void vein_resolve_wind(const VeinCamera *camera, float out_wind[4]) {
    float len_sq = camera->wind_dir[0] * camera->wind_dir[0] +
                   camera->wind_dir[1] * camera->wind_dir[1] +
                   camera->wind_dir[2] * camera->wind_dir[2];
    if (len_sq > 1e-8f) {
        out_wind[0] = camera->wind_dir[0];
        out_wind[1] = camera->wind_dir[1];
        out_wind[2] = camera->wind_dir[2];
    } else {
        // Default unit horizontal breeze vector (2/sqrt(5), 0, 1/sqrt(5)).
        out_wind[0] = 0.89442719f;
        out_wind[1] = 0.0f;
        out_wind[2] = 0.44721360f;
    }
    out_wind[3] = camera->wind_strength;
}

static inline void vein_fill_view_uniforms(
    VeinViewUniforms *out,
    const VeinCamera *camera,
    uint32_t visible_cluster_count
) {
    memset(out, 0, sizeof(*out));
    memcpy(out->view_proj, camera->view_proj, sizeof(out->view_proj));
    out->visible_cluster_count = visible_cluster_count;
    vein_resolve_wind(camera, out->wind_dir_and_strength);
    out->time_sec = camera->time_sec;
}

static inline void vein_fill_shade_uniforms(
    VeinShadeUniforms *out,
    const VeinCamera *camera,
    uint32_t width,
    uint32_t height,
    uint32_t debug_view
) {
    memset(out, 0, sizeof(*out));
    memcpy(out->view_proj, camera->view_proj, sizeof(out->view_proj));
    float sun_sum = camera->sun_dir_and_intensity[0] * camera->sun_dir_and_intensity[0] +
                    camera->sun_dir_and_intensity[1] * camera->sun_dir_and_intensity[1] +
                    camera->sun_dir_and_intensity[2] * camera->sun_dir_and_intensity[2];
    if (sun_sum > 1e-8f) {
        memcpy(out->sun_dir_and_intensity, camera->sun_dir_and_intensity, sizeof(out->sun_dir_and_intensity));
    } else {
        out->sun_dir_and_intensity[0] = 0.45f;
        out->sun_dir_and_intensity[1] = 0.80f;
        out->sun_dir_and_intensity[2] = 0.39f;
        out->sun_dir_and_intensity[3] = (vein_sanitize_mood(camera->mood) == VEIN_MOOD_OVERCAST) ? 0.0f : 2.2f;
    }
    float sky_sum = camera->sky_color_and_ambient[0] + camera->sky_color_and_ambient[1] + camera->sky_color_and_ambient[2];
    if (sky_sum > 1e-6f) {
        memcpy(out->sky_color_and_ambient, camera->sky_color_and_ambient, sizeof(out->sky_color_and_ambient));
    } else {
        out->sky_color_and_ambient[0] = 0.35f;
        out->sky_color_and_ambient[1] = 0.55f;
        out->sky_color_and_ambient[2] = 0.85f;
        out->sky_color_and_ambient[3] = 0.25f;
    }
    out->camera_pos_and_time[0] = camera->camera_pos_and_lod_scale[0];
    out->camera_pos_and_time[1] = camera->camera_pos_and_lod_scale[1];
    out->camera_pos_and_time[2] = camera->camera_pos_and_lod_scale[2];
    out->camera_pos_and_time[3] = camera->time_sec;
    vein_resolve_wind(camera, out->wind_dir_and_strength);
    float fog_sum = camera->fog_color[0] + camera->fog_color[1] + camera->fog_color[2];
    if (fog_sum > 1e-6f) {
        out->fog_color_and_ground_y[0] = camera->fog_color[0];
        out->fog_color_and_ground_y[1] = camera->fog_color[1];
        out->fog_color_and_ground_y[2] = camera->fog_color[2];
    } else {
        out->fog_color_and_ground_y[0] = 0.38f;
        out->fog_color_and_ground_y[1] = 0.48f;
        out->fog_color_and_ground_y[2] = 0.54f;
    }
    out->fog_color_and_ground_y[3] = camera->ground_y;
    out->screen_width = width;
    out->screen_height = height;
    out->debug_view = debug_view;
    out->near_plane = (camera->proj_params[2] > 1e-4f) ? camera->proj_params[2] : 0.1f;
    out->cascade_splits[0] = 20.0f;
    out->cascade_splits[1] = 90.0f;
    out->cascade_splits[2] = 400.0f;
    out->cascade_splits[3] = 0.0f;
    out->cascade_texel_depth_scale[3] = (float)VEIN_SHADOW_MAP_SIZE;
}

static inline float vein_dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void vein_cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void vein_normalize3(const float v[3], const float fallback[3], float out[3]) {
    float len_sq = vein_dot3(v, v);
    if (len_sq > 1e-10f) {
        float inv = 1.0f / sqrtf(len_sq);
        out[0] = v[0] * inv;
        out[1] = v[1] * inv;
        out[2] = v[2] * inv;
    } else {
        out[0] = fallback[0];
        out[1] = fallback[1];
        out[2] = fallback[2];
    }
}

static inline void vein_resolve_sun_dir(const VeinCamera *camera, float out_dir[3]) {
    const float default_sun_raw[3] = { 0.45f, 0.80f, 0.39f };
    float default_sun[3];
    vein_normalize3(default_sun_raw, default_sun_raw, default_sun);
    if (!camera) {
        out_dir[0] = default_sun[0];
        out_dir[1] = default_sun[1];
        out_dir[2] = default_sun[2];
        return;
    }
    vein_normalize3(camera->sun_dir_and_intensity, default_sun, out_dir);
}

static inline void vein_resolve_cam_pos(const VeinCamera *camera, float out_pos[3]) {
    if (!camera) {
        out_pos[0] = 0.0f;
        out_pos[1] = 0.0f;
        out_pos[2] = 0.0f;
        return;
    }
    out_pos[0] = camera->camera_pos_and_lod_scale[0];
    out_pos[1] = camera->camera_pos_and_lod_scale[1];
    out_pos[2] = camera->camera_pos_and_lod_scale[2];
}

// Texel-snapped 3-cascade Reverse-Z orthographic shadow projections ([near,20], [18,90], [81,400]).
// Shared verbatim by both Vulkan 1.3 and Metal 3 drivers.
static inline void vein_compute_csm_cascades(
    const VeinCamera *camera,
    uint32_t shadow_map_size,
    uint32_t enable_csm,
    VeinCsmCascades *out
) {
    memset(out, 0, sizeof(*out));
    uint32_t map_size = shadow_map_size > 0u ? shadow_map_size : VEIN_SHADOW_MAP_SIZE;
    out->cascade_splits[0] = 20.0f;
    out->cascade_splits[1] = 90.0f;
    out->cascade_splits[2] = 400.0f;
    out->cascade_splits[3] = enable_csm ? 1.0f : 0.0f;
    out->texel_depth_scale[3] = (float)map_size;

    const float near_z = (camera->proj_params[2] > 1e-4f) ? camera->proj_params[2] : 0.1f;
    const float p00 = (camera->proj_params[0] > 1e-4f) ? camera->proj_params[0] : 0.97427858f;
    const float p11 = (camera->proj_params[1] > 1e-4f) ? camera->proj_params[1] : 1.73205081f;

    // Resolve normalized sun direction pointing toward the sun.
    const float default_sun_raw[3] = { 0.45f, 0.80f, 0.39f };
    float default_sun[3];
    vein_normalize3(default_sun_raw, default_sun_raw, default_sun);
    float light_z[3];
    vein_normalize3(camera->sun_dir_and_intensity, default_sun, light_z);

    // Build orthonormal right-handed light basis (light_x, light_y, light_z).
    const float up_y[3] = { 0.0f, 1.0f, 0.0f };
    const float up_z[3] = { 0.0f, 0.0f, 1.0f };
    const float *up_ref = (fabsf(light_z[1]) > 0.99f) ? up_z : up_y;
    const float fallback_x[3] = { 1.0f, 0.0f, 0.0f };
    float raw_lx[3], light_x[3], light_y[3];
    vein_cross3(up_ref, light_z, raw_lx);
    vein_normalize3(raw_lx, fallback_x, light_x);
    vein_cross3(light_z, light_x, light_y);

    // Extract camera basis (right, up, forward) from column-major right-handed view matrix.
    const float def_r[3] = { 1.0f, 0.0f, 0.0f };
    const float def_u[3] = { 0.0f, 1.0f, 0.0f };
    const float def_b[3] = { 0.0f, 0.0f, 1.0f };
    const float row0[3] = { camera->view[0], camera->view[4], camera->view[8] };
    const float row1[3] = { camera->view[1], camera->view[5], camera->view[9] };
    const float row2[3] = { camera->view[2], camera->view[6], camera->view[10] };
    float cam_r[3], cam_u[3], cam_b[3];
    vein_normalize3(row0, def_r, cam_r);
    vein_normalize3(row1, def_u, cam_u);
    vein_normalize3(row2, def_b, cam_b);
    const float cam_f[3] = { -cam_b[0], -cam_b[1], -cam_b[2] };

    float cam_pos[3] = {
        camera->camera_pos_and_lod_scale[0],
        camera->camera_pos_and_lod_scale[1],
        camera->camera_pos_and_lod_scale[2],
    };
    const float pos_sq = vein_dot3(cam_pos, cam_pos);
    const float view_t[3] = { camera->view[12], camera->view[13], camera->view[14] };
    const float view_t_sq = vein_dot3(view_t, view_t);
    if (pos_sq <= 1e-8f && view_t_sq > 1e-8f) {
        cam_pos[0] = -(cam_r[0] * view_t[0] + cam_u[0] * view_t[1] + cam_b[0] * view_t[2]);
        cam_pos[1] = -(cam_r[1] * view_t[0] + cam_u[1] * view_t[1] + cam_b[1] * view_t[2]);
        cam_pos[2] = -(cam_r[2] * view_t[0] + cam_u[2] * view_t[1] + cam_b[2] * view_t[2]);
    }

    const float z_starts[VEIN_CSM_CASCADE_COUNT] = { (near_z < 19.0f) ? near_z : 0.1f, 18.0f, 81.0f };
    const float z_ends[VEIN_CSM_CASCADE_COUNT]   = { 20.0f, 90.0f, 400.0f };

    for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
        const float z0 = z_starts[c];
        const float z1 = z_ends[c];
        const float z_mid = 0.5f * (z0 + z1);
        const float half_len = 0.5f * (z1 - z0);
        const float hx1 = z1 / p00;
        const float hy1 = z1 / p11;

        // Rotation-invariant bounding sphere radius rounded to 1/16m so texel size never drifts.
        float radius = sqrtf(half_len * half_len + hx1 * hx1 + hy1 * hy1);
        radius = ceilf(radius * 16.0f) / 16.0f;
        if (radius < 1.0f) {
            radius = 1.0f;
        }
        // 4-texel guard band covers texel-snap shift and 8-tap rotated Poisson PCF radius.
        const float guard_radius = radius + (2.0f * radius / fmaxf((float)map_size, 1.0f)) * 4.0f;

        const float center[3] = {
            cam_pos[0] + cam_f[0] * z_mid,
            cam_pos[1] + cam_f[1] * z_mid,
            cam_pos[2] + cam_f[2] * z_mid,
        };

        const float texel_world = (2.0f * guard_radius) / (float)map_size;
        const float cx = floorf(vein_dot3(center, light_x) / texel_world) * texel_world;
        const float cy = floorf(vein_dot3(center, light_y) / texel_world) * texel_world;
        const float cz = vein_dot3(center, light_z);

        // Extend sun-ward (+light_z) generously so tall off-frustum trees/hills still cast shadows.
        const float front_pad = guard_radius;
        const float back_pad = fmaxf(250.0f, guard_radius * 2.0f);
        const float z_min_light = cz - front_pad; // Reverse-Z 0.0 (farthest from sun)
        const float z_max_light = cz + back_pad;  // Reverse-Z 1.0 (closest to sun)
        const float depth_range = z_max_light - z_min_light;

        const float inv_r = 1.0f / guard_radius;
        const float inv_d = 1.0f / depth_range;

        float *m = out->light_vp[c];
        m[0]  = light_x[0] * inv_r;  m[4]  = light_x[1] * inv_r;  m[8]  = light_x[2] * inv_r;  m[12] = -cx * inv_r;
        m[1]  = light_y[0] * inv_r;  m[5]  = light_y[1] * inv_r;  m[9]  = light_y[2] * inv_r;  m[13] = -cy * inv_r;
        m[2]  = light_z[0] * inv_d;  m[6]  = light_z[1] * inv_d;  m[10] = light_z[2] * inv_d;  m[14] = -z_min_light * inv_d;
        m[3]  = 0.0f;                m[7]  = 0.0f;                m[11] = 0.0f;                m[15] = 1.0f;

        // 6 inward-facing unit world-space frustum planes for GPU cascade culling.
        float *fp = out->frustum_planes[c];
        // Left: dot(light_x, P) >= cx - guard_radius
        fp[0]  =  light_x[0]; fp[1]  =  light_x[1]; fp[2]  =  light_x[2]; fp[3]  = guard_radius - cx;
        // Right: dot(light_x, P) <= cx + guard_radius
        fp[4]  = -light_x[0]; fp[5]  = -light_x[1]; fp[6]  = -light_x[2]; fp[7]  = guard_radius + cx;
        // Bottom: dot(light_y, P) >= cy - guard_radius
        fp[8]  =  light_y[0]; fp[9]  =  light_y[1]; fp[10] =  light_y[2]; fp[11] = guard_radius - cy;
        // Top: dot(light_y, P) <= cy + guard_radius
        fp[12] = -light_y[0]; fp[13] = -light_y[1]; fp[14] = -light_y[2]; fp[15] = guard_radius + cy;
        // Far (Reverse-Z 0): dot(light_z, P) >= z_min_light
        fp[16] =  light_z[0]; fp[17] =  light_z[1]; fp[18] =  light_z[2]; fp[19] = -z_min_light;
        // Near (Reverse-Z 1): dot(light_z, P) <= z_max_light
        fp[20] = -light_z[0]; fp[21] = -light_z[1]; fp[22] = -light_z[2]; fp[23] =  z_max_light;

        out->texel_depth_scale[c] = texel_world / depth_range;
        out->texel_world[c] = texel_world;
    }
}

static inline void vein_apply_csm_to_shade_uniforms(
    VeinShadeUniforms *out,
    const VeinCsmCascades *csm
) {
    memcpy(out->light_vp, csm->light_vp, sizeof(out->light_vp));
    memcpy(out->cascade_splits, csm->cascade_splits, sizeof(out->cascade_splits));
    memcpy(out->cascade_texel_depth_scale, csm->texel_depth_scale, sizeof(out->cascade_texel_depth_scale));
}

static inline void vein_fill_csm_cull_uniforms(
    VeinCullUniforms *out,
    const VeinCullUniforms *main_cull,
    const VeinCsmCascades *csm,
    uint32_t cascade_idx,
    uint32_t csm_work_count
) {
    *out = *main_cull;
    const uint32_t ci = (cascade_idx < VEIN_CSM_CASCADE_COUNT) ? cascade_idx : (VEIN_CSM_CASCADE_COUNT - 1u);
    memcpy(out->frustum_planes, csm->frustum_planes[ci], sizeof(out->frustum_planes));
    out->work_item_count = csm_work_count;
    out->enable_hiz = 0u;
    out->disable_normal_cone = 1u;

    const float texel_world = fmaxf(0.0f, csm->texel_world[ci]);

    if (ci == 0u) {
        out->proj_params[0] = 0.0f;
        out->proj_params[3] = 0.0f;
    } else if (ci == 1u) {
        out->proj_params[0] = 0.50f * texel_world;
        out->proj_params[3] = 0.50f * texel_world;
    } else {
        out->proj_params[0] = 0.75f * texel_world;
        out->proj_params[3] = 0.75f * texel_world;
    }
}

static inline int32_t vein_validate_pbr_texture_upload(
    uint32_t width,
    uint32_t height,
    uint32_t layer_count,
    const uint8_t *albedo_ao_rgba8,
    const uint8_t *normal_rh_rgba8
) {
    if (width < 4u || width > 4096u || height < 4u || height > 4096u ||
        layer_count != VEIN_PBR_LAYER_COUNT || !albedo_ao_rgba8 || !normal_rh_rgba8) {
        return -1;
    }
    return 0;
}

static inline void vein_fill_fallback_pbr_texels(
    uint8_t albedo_ao[VEIN_PBR_LAYER_COUNT][4],
    uint8_t normal_rh[VEIN_PBR_LAYER_COUNT][4]
) {
    // Calibrated default roughness per material layer:
    // 0=Terrain(0.90), 1=Bark(0.35), 2=Foliage(0.42), 3=Rock(0.72), 4=Moss(0.92), 5=Fern(0.40)
    static const uint8_t default_rough[VEIN_PBR_LAYER_COUNT] = { 230u, 89u, 107u, 184u, 235u, 102u };
    for (uint32_t i = 0u; i < VEIN_PBR_LAYER_COUNT; ++i) {
        // Linear modulation * 0.5: (128/255) * 2.0 ~= 1.004 (neutral 1.0), linear AO = 1.0
        albedo_ao[i][0] = 128u;
        albedo_ao[i][1] = 128u;
        albedo_ao[i][2] = 128u;
        albedo_ao[i][3] = 255u;
        // Neutral tangent normal (0, 0, 1) => RG=(0.5, 0.5), B=roughness, A=mid-height 0.5
        normal_rh[i][0] = 128u;
        normal_rh[i][1] = 128u;
        normal_rh[i][2] = default_rough[i];
        normal_rh[i][3] = 128u;
    }
}

// Halton(2, 3) 8-frame sub-pixel jitter in UV units ([-0.5/W, +0.5/W], [-0.5/H, +0.5/H]).
static inline void vein_halton_jitter_8(
    uint32_t frame_idx,
    uint32_t width,
    uint32_t height,
    float *out_jx,
    float *out_jy
) {
    static const float halton2[8] = {
        1.0f / 2.0f,  1.0f / 4.0f,  3.0f / 4.0f,  1.0f / 8.0f,
        5.0f / 8.0f,  3.0f / 8.0f,  7.0f / 8.0f,  1.0f / 16.0f,
    };
    static const float halton3[8] = {
        1.0f / 3.0f,  2.0f / 3.0f,  1.0f / 9.0f,  4.0f / 9.0f,
        7.0f / 9.0f,  2.0f / 9.0f,  5.0f / 9.0f,  8.0f / 9.0f,
    };
    const uint32_t idx = frame_idx & 7u;
    const float w = (width > 0u) ? (float)width : 1.0f;
    const float h = (height > 0u) ? (float)height : 1.0f;
    if (out_jx) {
        *out_jx = (halton2[idx] - 0.5f) / w;
    }
    if (out_jy) {
        *out_jy = (halton3[idx] - 0.5f) / h;
    }
}

// Apply sub-pixel UV jitter (jx, jy) onto column-major projection matrix proj[2][0] / proj[2][1].
static inline void vein_apply_taa_jitter_col_major(
    const float proj[16],
    float jx,
    float jy,
    float out_proj[16]
) {
    if (out_proj != proj) {
        memcpy(out_proj, proj, 16u * sizeof(float));
    }
    out_proj[8] -= 2.0f * jx;
    out_proj[9] += 2.0f * jy;
}

// Apply sub-pixel UV jitter (jx, jy) directly onto a column-major view-projection matrix.
static inline void vein_apply_taa_jitter_to_vp_col_major(
    const float vp[16],
    float jx,
    float jy,
    float out_vp[16]
) {
    for (uint32_t col = 0u; col < 4u; ++col) {
        const float w = vp[col * 4u + 3u];
        out_vp[col * 4u + 0u] = vp[col * 4u + 0u] + 2.0f * jx * w;
        out_vp[col * 4u + 1u] = vp[col * 4u + 1u] - 2.0f * jy * w;
        out_vp[col * 4u + 2u] = vp[col * 4u + 2u];
        out_vp[col * 4u + 3u] = w;
    }
}

// Recover UV jitter (jx, jy) embedded in a column-major view_proj = proj_jittered * view.
static inline void vein_extract_taa_jitter_col_major(
    const float view[16],
    const float view_proj[16],
    uint32_t width,
    uint32_t height,
    float *out_jx,
    float *out_jy
) {
    float jx = 0.0f;
    float jy = 0.0f;
    const float cam_b[3] = { view[2], view[6], view[10] };
    const float b_len_sq = vein_dot3(cam_b, cam_b);
    if (b_len_sq > 0.9f && b_len_sq < 1.1f && width > 0u && height > 0u) {
        const float p20 = view_proj[0] * cam_b[0] + view_proj[4] * cam_b[1] + view_proj[8]  * cam_b[2];
        const float p21 = view_proj[1] * cam_b[0] + view_proj[5] * cam_b[1] + view_proj[9]  * cam_b[2];
        const float cand_jx = -0.5f * p20;
        const float cand_jy =  0.5f * p21;
        if (fabsf(cand_jx) <= 1.0f / (float)width && fabsf(cand_jy) <= 1.0f / (float)height) {
            jx = cand_jx;
            jy = cand_jy;
        }
    }
    if (out_jx) *out_jx = jx;
    if (out_jy) *out_jy = jy;
}

// Exact 4x4 column-major matrix inversion in double precision (identity fallback if singular).
static inline int32_t vein_invert_mat4_col_major(const float m[16], float out_inv[16]) {
    double a[16];
    for (int i = 0; i < 16; ++i) {
        a[i] = (double)m[i];
    }

    double inv[16];
    inv[0]  =  a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4]  = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8]  =  a[4] * a[9]  * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9]  * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

    inv[1]  = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5]  =  a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9]  = -a[0] * a[9]  * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] =  a[0] * a[9]  * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

    inv[2]  =  a[1] * a[6]  * a[15] - a[1] * a[7]  * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7]  - a[13] * a[3] * a[6];
    inv[6]  = -a[0] * a[6]  * a[15] + a[0] * a[7]  * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7]  + a[12] * a[3] * a[6];
    inv[10] =  a[0] * a[5]  * a[15] - a[0] * a[7]  * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7]  - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5]  * a[14] + a[0] * a[6]  * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6]  + a[12] * a[2] * a[5];

    inv[3]  = -a[1] * a[6]  * a[11] + a[1] * a[7]  * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9]  * a[2] * a[7]  + a[9]  * a[3] * a[6];
    inv[7]  =  a[0] * a[6]  * a[11] - a[0] * a[7]  * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8]  * a[2] * a[7]  - a[8]  * a[3] * a[6];
    inv[11] = -a[0] * a[5]  * a[11] + a[0] * a[7]  * a[9]  + a[4] * a[1] * a[11] - a[4] * a[3] * a[9]  - a[8]  * a[1] * a[7]  + a[8]  * a[3] * a[5];
    inv[15] =  a[0] * a[5]  * a[10] - a[0] * a[6]  * a[9]  - a[4] * a[1] * a[10] + a[4] * a[2] * a[9]  + a[8]  * a[1] * a[6]  - a[8]  * a[2] * a[5];

    double det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if (fabs(det) <= 1e-18) {
        memset(out_inv, 0, 16u * sizeof(float));
        out_inv[0] = 1.0f;
        out_inv[5] = 1.0f;
        out_inv[10] = 1.0f;
        out_inv[15] = 1.0f;
        return -1;
    }
    double inv_det = 1.0 / det;
    for (int i = 0; i < 16; ++i) {
        out_inv[i] = (float)(inv[i] * inv_det);
    }
    return 0;
}

// Shared temporal history state used identically by both Vulkan 1.3 and Metal 3 drivers.
typedef struct VeinTaaHistoryState {
    uint32_t history_idx;
    uint32_t valid;
    uint32_t frame_index;
    uint32_t prev_mood;
    const void *last_scene;
    float prev_vp[16];
    float prev_jitter[2];
    float prev_wind[4];
    float prev_time_sec;
    float prev_sun_dir[3];
    float prev_cam_pos[3];
} VeinTaaHistoryState;

static inline void vein_taa_history_reset(VeinTaaHistoryState *st) {
    st->valid = 0u;
    st->frame_index = 0u;
    st->last_scene = NULL;
}

static inline uint32_t vein_taa_should_reset(
    const VeinTaaHistoryState *st,
    const VeinCamera *camera,
    const void *scene_key,
    uint32_t debug_view
) {
    if (!st || !st->valid || st->last_scene != scene_key || debug_view != 0u) {
        return 1u;
    }
    const uint32_t cur_mood = camera ? vein_sanitize_mood(camera->mood) : VEIN_MOOD_GOLDEN;
    if (cur_mood != st->prev_mood) {
        return 1u;
    }
    float cur_sun[3], cur_pos[3];
    vein_resolve_sun_dir(camera, cur_sun);
    vein_resolve_cam_pos(camera, cur_pos);
    const float sun_dot = vein_dot3(cur_sun, st->prev_sun_dir);
    const float dx = cur_pos[0] - st->prev_cam_pos[0];
    const float dy = cur_pos[1] - st->prev_cam_pos[1];
    const float dz = cur_pos[2] - st->prev_cam_pos[2];
    const float disp_sq = dx * dx + dy * dy + dz * dz;
    if (sun_dot < 0.9995f || disp_sq > 64.0f) {
        return 1u;
    }
    return 0u;
}

static inline void vein_fill_taa_uniforms(
    VeinTaaUniforms *out,
    const VeinTaaHistoryState *st,
    const VeinCamera *camera,
    const float active_vp[16],
    const float cur_jitter[2],
    const void *scene_key,
    uint32_t width,
    uint32_t height,
    uint32_t debug_view
) {
    memset(out, 0, sizeof(*out));
    vein_invert_mat4_col_major(active_vp, out->inv_vp);

    float cur_wind[4];
    vein_resolve_wind(camera, cur_wind);

    const uint32_t reset = vein_taa_should_reset(st, camera, scene_key, debug_view);
    if (reset) {
        memcpy(out->prev_vp, active_vp, sizeof(out->prev_vp));
        out->jitter_uv[0] = cur_jitter[0];
        out->jitter_uv[1] = cur_jitter[1];
        out->jitter_uv[2] = cur_jitter[0];
        out->jitter_uv[3] = cur_jitter[1];
        memcpy(out->prev_wind, cur_wind, sizeof(out->prev_wind));
        out->prev_time_sec = camera->time_sec;
    } else {
        memcpy(out->prev_vp, st->prev_vp, sizeof(out->prev_vp));
        out->jitter_uv[0] = cur_jitter[0];
        out->jitter_uv[1] = cur_jitter[1];
        out->jitter_uv[2] = st->prev_jitter[0];
        out->jitter_uv[3] = st->prev_jitter[1];
        memcpy(out->prev_wind, st->prev_wind, sizeof(out->prev_wind));
        out->prev_time_sec = st->prev_time_sec;
    }
    out->width = width;
    out->height = height;
    out->reset = reset;
}

static inline void vein_taa_history_commit(
    VeinTaaHistoryState *st,
    const float active_vp[16],
    const VeinCamera *camera,
    const void *scene_key,
    const float cur_jitter[2],
    uint32_t debug_view,
    uint32_t taa_active
) {
    if (taa_active && debug_view == 0u) {
        const uint32_t was_reset = vein_taa_should_reset(st, camera, scene_key, debug_view);
        st->history_idx ^= 1u;
        st->valid = 1u;
        st->frame_index = was_reset ? 1u : (st->frame_index + 1u);
        st->prev_mood = camera ? vein_sanitize_mood(camera->mood) : VEIN_MOOD_GOLDEN;
        st->last_scene = scene_key;
        memcpy(st->prev_vp, active_vp, sizeof(st->prev_vp));
        st->prev_jitter[0] = cur_jitter[0];
        st->prev_jitter[1] = cur_jitter[1];
        vein_resolve_wind(camera, st->prev_wind);
        st->prev_time_sec = camera->time_sec;
        vein_resolve_sun_dir(camera, st->prev_sun_dir);
        vein_resolve_cam_pos(camera, st->prev_cam_pos);
    } else {
        vein_taa_history_reset(st);
    }
}

// IEEE-754 binary16 -> binary32 decode for RGBA16F CPU fallback readback.
static inline float vein_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15u) << 31u;
    const uint32_t exp = (uint32_t)((h >> 10u) & 0x1Fu);
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) {
            uint32_t bits = sign;
            float out = 0.0f;
            memcpy(&out, &bits, sizeof(out));
            return out;
        }
        float val = ldexpf((float)mant, -24);
        return sign ? -val : val;
    }
    if (exp == 31u) {
        return (mant == 0u && sign == 0u) ? 65504.0f : 0.0f;
    }
    uint32_t bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t vein_f32_to_f16(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = (int32_t)((bits >> 23u) & 0xFFu) - 127;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 128) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    if (exp < -14) {
        if (exp < -24) {
            return (uint16_t)sign;
        }
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(-14 - exp + 13);
        const uint32_t sub = (mant + (1u << (shift - 1u))) >> shift;
        return (uint16_t)(sign | sub);
    }
    uint32_t h_exp = (uint32_t)(exp + 15) << 10u;
    uint32_t h_mant = (mant + 0x00001000u) >> 13u;
    if (h_mant == 0x0400u) {
        h_mant = 0u;
        h_exp += 0x0400u;
        if (h_exp >= 0x7C00u) {
            return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | h_exp | h_mant);
}

static inline float vein_clamp01(float x) {
    return (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
}

static inline float vein_smoothstep(float edge0, float edge1, float x) {
    const float t = vein_clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

static inline float vein_fractf(float x) {
    return x - floorf(x);
}

static inline float vein_mood_ev_bias(uint32_t mood) {
    switch (vein_sanitize_mood(mood)) {
        case VEIN_MOOD_OVERCAST: return -0.15f;
        case VEIN_MOOD_NOON:     return -0.10f;
        case VEIN_MOOD_DUSK:     return -0.75f;
        case VEIN_MOOD_GOLDEN:
        default:                 return 0.0f;
    }
}

static inline float vein_linear_to_srgb_channel(float c) {
    c = vein_clamp01(c);
    if (c <= 0.0031308f) {
        return c * 12.92f;
    }
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static inline void vein_agx_tonemap_rgb(
    float hr,
    float hg,
    float hb,
    float *out_r,
    float *out_g,
    float *out_b
) {
    hr = fmaxf(hr, 0.0f);
    hg = fmaxf(hg, 0.0f);
    hb = fmaxf(hb, 0.0f);

    const float in_r = 0.842479f * hr + 0.078434f * hg + 0.079224f * hb;
    const float in_g = 0.042328f * hr + 0.878469f * hg + 0.079166f * hb;
    const float in_b = 0.042375f * hr + 0.078434f * hg + 0.879143f * hb;

    const float xr = vein_clamp01((log2f(fmaxf(in_r, 1e-10f)) + 12.47393f) / 16.5f);
    const float xg = vein_clamp01((log2f(fmaxf(in_g, 1e-10f)) + 12.47393f) / 16.5f);
    const float xb = vein_clamp01((log2f(fmaxf(in_b, 1e-10f)) + 12.47393f) / 16.5f);

    const float xr2 = xr * xr, xr4 = xr2 * xr2;
    const float xg2 = xg * xg, xg4 = xg2 * xg2;
    const float xb2 = xb * xb, xb4 = xb2 * xb2;

    const float yr = 15.5f * xr4 * xr2 - 40.14f * xr4 * xr + 31.96f * xr4 - 6.868f * xr2 * xr + 0.4298f * xr2 + 0.1191f * xr - 0.00232f;
    const float yg = 15.5f * xg4 * xg2 - 40.14f * xg4 * xg + 31.96f * xg4 - 6.868f * xg2 * xg + 0.4298f * xg2 + 0.1191f * xg - 0.00232f;
    const float yb = 15.5f * xb4 * xb2 - 40.14f * xb4 * xb + 31.96f * xb4 - 6.868f * xb2 * xb + 0.4298f * xb2 + 0.1191f * xb - 0.00232f;

    *out_r = powf(fmaxf( 1.1968790f * yr - 0.0980213f * yg - 0.0990301f * yb, 0.0f), 2.2f);
    *out_g = powf(fmaxf(-0.0528966f * yr + 1.1519027f * yg - 0.0989610f * yb, 0.0f), 2.2f);
    *out_b = powf(fmaxf(-0.0529707f * yr - 0.0980440f * yg + 1.1510736f * yb, 0.0f), 2.2f);
}

// Exact C23 mirror of abi.slang applyPhotographicGrade (Rec.709 S-curve, per-mood split-tone,
// luminance normalization, chroma-protected saturation, and luminance-preserving gamut compression).
static inline void vein_apply_photographic_grade_rgb(
    float *r,
    float *g,
    float *b,
    uint32_t mood
) {
    if (!r || !g || !b) {
        return;
    }
    const float rgb_r = vein_clamp01(*r);
    const float rgb_g = vein_clamp01(*g);
    const float rgb_b = vein_clamp01(*b);
    const float wr = 0.2126f, wg = 0.7152f, wb = 0.0722f;
    const float Y = vein_clamp01(rgb_r * wr + rgb_g * wg + rgb_b * wb);
    if (!(Y > 1e-6f)) {
        *r = 0.0f;
        *g = 0.0f;
        *b = 0.0f;
        return;
    }

    const uint32_t m = vein_sanitize_mood(mood);
    float sh_r = 0.954f, sh_g = 0.997f, sh_b = 1.066f;
    float hi_r = 1.048f, hi_g = 1.008f, hi_b = 0.932f;
    float k = 0.105f;
    float mood_sat = 1.045f;
    if (m == VEIN_MOOD_OVERCAST) {
        sh_r = 0.952f; sh_g = 1.012f; sh_b = 1.052f;
        hi_r = 0.986f; hi_g = 1.010f; hi_b = 1.016f;
        k = 0.085f;
        mood_sat = 1.085f;
    } else if (m == VEIN_MOOD_NOON) {
        sh_r = 0.978f; sh_g = 1.000f; sh_b = 1.028f;
        hi_r = 1.012f; hi_g = 1.002f; hi_b = 0.982f;
        k = 0.075f;
        mood_sat = 1.025f;
    } else if (m == VEIN_MOOD_DUSK) {
        sh_r = 0.918f; sh_g = 0.960f; sh_b = 1.115f;
        hi_r = 1.078f; hi_g = 1.002f; hi_b = 0.884f;
        k = 0.110f;
        mood_sat = 1.055f;
    }

    const float Yc = vein_clamp01(Y + k * Y * (1.0f - Y) * (2.0f * Y - 1.0f));
    const float shadow_w = 1.0f - vein_smoothstep(0.025f, 0.32f, Y);
    const float light_w = vein_smoothstep(0.32f, 0.82f, Y);

    const float split_r = (1.0f + (sh_r - 1.0f) * shadow_w) * (1.0f + (hi_r - 1.0f) * light_w);
    const float split_g = (1.0f + (sh_g - 1.0f) * shadow_w) * (1.0f + (hi_g - 1.0f) * light_w);
    const float split_b = (1.0f + (sh_b - 1.0f) * shadow_w) * (1.0f + (hi_b - 1.0f) * light_w);

    float cr = rgb_r * split_r;
    float cg = rgb_g * split_g;
    float cb = rgb_b * split_b;
    const float lum_scale = Yc / fmaxf(cr * wr + cg * wg + cb * wb, 1e-6f);
    cr *= lum_scale;
    cg *= lum_scale;
    cb *= lum_scale;

    const float c_max = fmaxf(cr, fmaxf(cg, cb));
    const float c_min = fminf(cr, fminf(cg, cb));
    const float chroma = c_max - c_min;
    const float eff_sat = 1.0f + (mood_sat - 1.0f) * (1.0f - vein_smoothstep(0.18f, 0.55f, chroma));

    const float dr = (cr - Yc) * eff_sat;
    const float dg = (cg - Yc) * eff_sat;
    const float db = (cb - Yc) * eff_sat;

    const float up_r = (dr > 1e-6f) ? ((1.0f - Yc) / fmaxf(dr, 1e-6f)) : 1.0f;
    const float up_g = (dg > 1e-6f) ? ((1.0f - Yc) / fmaxf(dg, 1e-6f)) : 1.0f;
    const float up_b = (db > 1e-6f) ? ((1.0f - Yc) / fmaxf(db, 1e-6f)) : 1.0f;

    const float lo_r = (dr < -1e-6f) ? (Yc / fmaxf(-dr, 1e-6f)) : 1.0f;
    const float lo_g = (dg < -1e-6f) ? (Yc / fmaxf(-dg, 1e-6f)) : 1.0f;
    const float lo_b = (db < -1e-6f) ? (Yc / fmaxf(-db, 1e-6f)) : 1.0f;

    const float lim_r = fminf(up_r, lo_r);
    const float lim_g = fminf(up_g, lo_g);
    const float lim_b = fminf(up_b, lo_b);
    const float limit = vein_clamp01(fminf(lim_r, fminf(lim_g, lim_b)));

    *r = vein_clamp01(Yc + dr * limit);
    *g = vein_clamp01(Yc + dg * limit);
    *b = vein_clamp01(Yc + db * limit);
}

// Exact C23 mirror of abi.slang agxTonemap(hdr * 1.15) -> linearToSrgb.
// Kept intact for legacy callers and harness tests.
static inline void vein_convert_hdr16f_to_agx_rgba8(
    const uint16_t *hdr_rgba16f,
    uint32_t pixel_count,
    uint8_t *out_rgba8
) {
    for (uint32_t i = 0u; i < pixel_count; ++i) {
        const float r_raw = vein_f16_to_f32(hdr_rgba16f[i * 4u + 0u]);
        const float g_raw = vein_f16_to_f32(hdr_rgba16f[i * 4u + 1u]);
        const float b_raw = vein_f16_to_f32(hdr_rgba16f[i * 4u + 2u]);
        const float a_raw = vein_f16_to_f32(hdr_rgba16f[i * 4u + 3u]);

        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
        if (a_raw < 0.5f) {
            // Debug view passthrough (matches taa_resolve.slang).
            sr = vein_clamp01(r_raw);
            sg = vein_clamp01(g_raw);
            sb = vein_clamp01(b_raw);
        } else {
            float or_lin = 0.0f, og_lin = 0.0f, ob_lin = 0.0f;
            vein_agx_tonemap_rgb(r_raw * 1.15f, g_raw * 1.15f, b_raw * 1.15f, &or_lin, &og_lin, &ob_lin);
            sr = vein_linear_to_srgb_channel(or_lin);
            sg = vein_linear_to_srgb_channel(og_lin);
            sb = vein_linear_to_srgb_channel(ob_lin);
        }

        out_rgba8[i * 4u + 0u] = (uint8_t)(sr * 255.0f + 0.5f);
        out_rgba8[i * 4u + 1u] = (uint8_t)(sg * 255.0f + 0.5f);
        out_rgba8[i * 4u + 2u] = (uint8_t)(sb * 255.0f + 0.5f);
        out_rgba8[i * 4u + 3u] = 255u;
    }
}

// Mood-aware C23 mirror of taa_resolve.slang display conversion for no-TAA fallback bundles:
// mood EV bias -> AgX(hdr * 1.15) -> applyPhotographicGrade -> IEC sRGB + monochromatic IGN dither.
static inline void vein_convert_hdr16f_to_agx_rgba8_mood(
    const uint16_t *src_rgba16f,
    uint8_t *dst_rgba8,
    uint32_t width,
    uint32_t height,
    uint32_t mood
) {
    if (!src_rgba16f || !dst_rgba8 || width == 0u || height == 0u) {
        return;
    }
    const uint32_t m = vein_sanitize_mood(mood);
    const float exposure_mul = exp2f(vein_mood_ev_bias(m)) * 1.15f;

    for (uint32_t y = 0u; y < height; ++y) {
        for (uint32_t x = 0u; x < width; ++x) {
            const size_t i = (size_t)y * (size_t)width + (size_t)x;
            const float r_raw = vein_f16_to_f32(src_rgba16f[i * 4u + 0u]);
            const float g_raw = vein_f16_to_f32(src_rgba16f[i * 4u + 1u]);
            const float b_raw = vein_f16_to_f32(src_rgba16f[i * 4u + 2u]);
            const float a_raw = vein_f16_to_f32(src_rgba16f[i * 4u + 3u]);

            float sr = 0.0f, sg = 0.0f, sb = 0.0f;
            if (a_raw < 0.5f) {
                sr = vein_clamp01(r_raw);
                sg = vein_clamp01(g_raw);
                sb = vein_clamp01(b_raw);
            } else {
                float mr = 0.0f, mg = 0.0f, mb = 0.0f;
                vein_agx_tonemap_rgb(
                    fmaxf(r_raw, 0.0f) * exposure_mul,
                    fmaxf(g_raw, 0.0f) * exposure_mul,
                    fmaxf(b_raw, 0.0f) * exposure_mul,
                    &mr, &mg, &mb);
                vein_apply_photographic_grade_rgb(&mr, &mg, &mb, m);

                const float dot_xy = (float)x * 0.06711056f + (float)y * 0.00583715f;
                const float dither_n = vein_fractf(52.9829189f * vein_fractf(dot_xy));
                const float dither_off = (dither_n - 0.5f) / 255.0f;

                sr = vein_clamp01(vein_linear_to_srgb_channel(mr) + dither_off);
                sg = vein_clamp01(vein_linear_to_srgb_channel(mg) + dither_off);
                sb = vein_clamp01(vein_linear_to_srgb_channel(mb) + dither_off);
            }

            dst_rgba8[i * 4u + 0u] = (uint8_t)(sr * 255.0f + 0.5f);
            dst_rgba8[i * 4u + 1u] = (uint8_t)(sg * 255.0f + 0.5f);
            dst_rgba8[i * 4u + 2u] = (uint8_t)(sb * 255.0f + 0.5f);
            dst_rgba8[i * 4u + 3u] = 255u;
        }
    }
}

static inline void vein_fill_m9_uniforms(
    VeinM9Uniforms *out,
    const VeinCamera *camera,
    uint32_t frame,
    uint32_t enable_gi,
    uint32_t enable_fog,
    uint32_t reset
) {
    memset(out, 0, sizeof(*out));
    const float cam_x = camera ? camera->camera_pos_and_lod_scale[0] : 0.0f;
    const float cam_y = camera ? camera->camera_pos_and_lod_scale[1] : 0.0f;
    const float cam_z = camera ? camera->camera_pos_and_lod_scale[2] : 0.0f;
    const float sizes[2] = { VEIN_VOXEL_GI_SIZE_C0, VEIN_VOXEL_GI_SIZE_C1 };
    for (uint32_t c = 0u; c < 2u; ++c) {
        const float vs = sizes[c];
        const float half_xz = 0.5f * (float)VEIN_VOXEL_GI_DIM_XZ * vs;
        const float half_y  = 0.5f * (float)VEIN_VOXEL_GI_DIM_Y * vs;
        out->origin_size[c][0] = floorf((cam_x - half_xz) / vs) * vs;
        out->origin_size[c][1] = floorf((cam_y - half_y) / vs) * vs;
        out->origin_size[c][2] = floorf((cam_z - half_xz) / vs) * vs;
        out->origin_size[c][3] = vs;
    }
    const uint32_t mood = camera ? vein_sanitize_mood(camera->mood) : VEIN_MOOD_GOLDEN;
    float fog_density = 0.008f;
    float fog_albedo = 0.85f;
    switch (mood) {
        case VEIN_MOOD_OVERCAST:
            fog_density = 0.015f;
            fog_albedo = 0.92f;
            break;
        case VEIN_MOOD_NOON:
            fog_density = 0.0045f;
            fog_albedo = 0.82f;
            break;
        case VEIN_MOOD_DUSK:
            fog_density = 0.011f;
            fog_albedo = 0.88f;
            break;
        case VEIN_MOOD_GOLDEN:
        default:
            fog_density = 0.008f;
            fog_albedo = 0.85f;
            break;
    }
    const float near_z = (camera && camera->proj_params[2] > 0.05f) ? camera->proj_params[2] : 0.5f;
    out->fog_params[0] = fmaxf(near_z, 0.5f);
    out->fog_params[1] = 160.0f;
    out->fog_params[2] = fog_density;
    out->fog_params[3] = fog_albedo;
    out->control[0] = (frame & 0x3FFFFFFFu) | ((mood & 3u) << 30u);
    out->control[1] = enable_gi ? 1u : 0u;
    out->control[2] = enable_fog ? 1u : 0u;
    out->control[3] = reset ? 1u : 0u;
}

static inline void vein_compute_bloom_mip_sizes(
    uint32_t width,
    uint32_t height,
    uint32_t out_w[VEIN_BLOOM_MIP_COUNT],
    uint32_t out_h[VEIN_BLOOM_MIP_COUNT]
) {
    uint32_t w = width;
    uint32_t h = height;
    for (uint32_t i = 0u; i < VEIN_BLOOM_MIP_COUNT; ++i) {
        w = (w > 1u) ? (w >> 1u) : 1u;
        h = (h > 1u) ? (h >> 1u) : 1u;
        out_w[i] = w;
        out_h[i] = h;
    }
}

static inline uint32_t vein_popcount_u32(uint32_t x) {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
}

static inline int32_t vein_validate_voxel_upload(
    const VeinVoxelBrickHeader *bricks,
    uint32_t brick_count,
    const uint64_t *attrs,
    uint32_t attr_count
) {
    if (brick_count == 0u) {
        return (attr_count > 0u && !attrs) ? -1 : 0;
    }
    if (!bricks || (attr_count > 0u && !attrs)) {
        return -1;
    }
    for (uint32_t i = 0u; i < brick_count; ++i) {
        const uint64_t occ = (uint64_t)vein_popcount_u32(bricks[i].occupancy_lo) +
                             (uint64_t)vein_popcount_u32(bricks[i].occupancy_hi);
        if (occ > 0u && (uint64_t)bricks[i].attribute_offset + occ > (uint64_t)attr_count) {
            return -1;
        }
    }
    return 0;
}

static inline void vein_build_voxel_gi_lookup(
    const VeinVoxelBrickHeader *bricks,
    uint32_t brick_count,
    const VeinM9Uniforms *m9,
    uint32_t *out_lookup_262144
) {
    if (!out_lookup_262144) {
        return;
    }
    memset(out_lookup_262144, 0xFF, (size_t)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t));
    if (!bricks || brick_count == 0u || !m9) {
        return;
    }

    const float dim_xz_f = (float)VEIN_VOXEL_GI_DIM_XZ;
    const float dim_y_f = (float)VEIN_VOXEL_GI_DIM_Y;

    for (uint32_t c = 0u; c < 2u; ++c) {
        const float orig_x = m9->origin_size[c][0];
        const float orig_y = m9->origin_size[c][1];
        const float orig_z = m9->origin_size[c][2];
        const float vs = m9->origin_size[c][3];
        if (!(vs > 0.0f)) {
            continue;
        }
        const float inv_vs = 1.0f / vs;
        const float max_wx = orig_x + dim_xz_f * vs;
        const float max_wy = orig_y + dim_y_f * vs;
        const float max_wz = orig_z + dim_xz_f * vs;
        const uint32_t z_base = c * VEIN_VOXEL_GI_DIM_Y;

        for (uint32_t b = 0u; b < brick_count; ++b) {
            const VeinVoxelBrickHeader *br = &bricks[b];
            if (!(br->voxel_size > 0.0f) || (br->occupancy_lo == 0u && br->occupancy_hi == 0u)) {
                continue;
            }
            const float ext = 4.0f * br->voxel_size;
            const float bmin_x = br->origin_x;
            const float bmin_y = br->origin_y;
            const float bmin_z = br->origin_z;
            const float bmax_x = bmin_x + ext;
            const float bmax_y = bmin_y + ext;
            const float bmax_z = bmin_z + ext;

            if (bmax_x <= orig_x || bmin_x >= max_wx ||
                bmax_y <= orig_y || bmin_y >= max_wy ||
                bmax_z <= orig_z || bmin_z >= max_wz) {
                continue;
            }

            const float eps = 1e-4f * br->voxel_size;
            const float fx0 = ceilf((bmin_x - orig_x) * inv_vs - 0.5f);
            const float fx1 = floorf((bmax_x - eps - orig_x) * inv_vs - 0.5f);
            const float fy0 = ceilf((bmin_y - orig_y) * inv_vs - 0.5f);
            const float fy1 = floorf((bmax_y - eps - orig_y) * inv_vs - 0.5f);
            const float fz0 = ceilf((bmin_z - orig_z) * inv_vs - 0.5f);
            const float fz1 = floorf((bmax_z - eps - orig_z) * inv_vs - 0.5f);

            const int32_t x0 = (fx0 < 0.0f) ? 0 : ((fx0 > dim_xz_f - 1.0f) ? (int32_t)VEIN_VOXEL_GI_DIM_XZ : (int32_t)fx0);
            const int32_t x1 = (fx1 < 0.0f) ? -1 : ((fx1 > dim_xz_f - 1.0f) ? (int32_t)(VEIN_VOXEL_GI_DIM_XZ - 1u) : (int32_t)fx1);
            const int32_t y0 = (fy0 < 0.0f) ? 0 : ((fy0 > dim_y_f - 1.0f) ? (int32_t)VEIN_VOXEL_GI_DIM_Y : (int32_t)fy0);
            const int32_t y1 = (fy1 < 0.0f) ? -1 : ((fy1 > dim_y_f - 1.0f) ? (int32_t)(VEIN_VOXEL_GI_DIM_Y - 1u) : (int32_t)fy1);
            const int32_t z0 = (fz0 < 0.0f) ? 0 : ((fz0 > dim_xz_f - 1.0f) ? (int32_t)VEIN_VOXEL_GI_DIM_XZ : (int32_t)fz0);
            const int32_t z1 = (fz1 < 0.0f) ? -1 : ((fz1 > dim_xz_f - 1.0f) ? (int32_t)(VEIN_VOXEL_GI_DIM_XZ - 1u) : (int32_t)fz1);

            uint32_t stamped_bounds = 0u;
            for (int32_t iy = y0; iy <= y1; ++iy) {
                const uint32_t tex_z = z_base + (uint32_t)iy;
                const uint32_t z_off = tex_z * (VEIN_VOXEL_GI_DIM_XZ * VEIN_VOXEL_GI_DIM_XZ);
                for (int32_t iz = z0; iz <= z1; ++iz) {
                    const uint32_t yz_off = z_off + (uint32_t)iz * VEIN_VOXEL_GI_DIM_XZ;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        out_lookup_262144[yz_off + (uint32_t)ix] = b;
                        stamped_bounds = 1u;
                    }
                }
            }

            if (!stamped_bounds) {
                const float fcx = floorf(((bmin_x + 0.5f * ext) - orig_x) * inv_vs);
                const float fcy = floorf(((bmin_y + 0.5f * ext) - orig_y) * inv_vs);
                const float fcz = floorf(((bmin_z + 0.5f * ext) - orig_z) * inv_vs);
                if (fcx >= 0.0f && fcx < dim_xz_f &&
                    fcy >= 0.0f && fcy < dim_y_f &&
                    fcz >= 0.0f && fcz < dim_xz_f) {
                    const uint32_t idx = (uint32_t)fcx +
                                         (uint32_t)fcz * VEIN_VOXEL_GI_DIM_XZ +
                                         (z_base + (uint32_t)fcy) * (VEIN_VOXEL_GI_DIM_XZ * VEIN_VOXEL_GI_DIM_XZ);
                    if (out_lookup_262144[idx] == 0xFFFFFFFFu) {
                        out_lookup_262144[idx] = b;
                    }
                }
            }
        }
    }
}

static inline void vein_fill_bloom_uniforms(
    VeinBloomUniforms *out,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t dst_w,
    uint32_t dst_h,
    uint32_t control_flag
) {
    out->inv_source_size[0] = 1.0f / (float)(src_w > 0u ? src_w : 1u);
    out->inv_source_size[1] = 1.0f / (float)(src_h > 0u ? src_h : 1u);
    out->destination_size[0] = dst_w > 0u ? dst_w : 1u;
    const uint32_t clamped_h = (dst_h > 0u ? dst_h : 1u) & 0x7FFFFFFFu;
    out->destination_size[1] = clamped_h | (control_flag ? VEIN_BLOOM_KARIS_FLAG : 0u);
}

// Interactive fly-cam state and viewer config validation helpers (shared across Metal 3 & Vulkan 1.3).

#define VEIN_FLY_PI_F 3.14159265358979323846f
#define VEIN_FLY_MAX_PITCH_RAD (89.0f * (VEIN_FLY_PI_F / 180.0f))

typedef struct VeinFlyCamera {
    float position[3];
    float yaw;
    float pitch;
} VeinFlyCamera;

static inline float vein_clamp_fly_pitch(float pitch) {
    if (!isfinite(pitch)) {
        return 0.0f;
    }
    if (pitch > VEIN_FLY_MAX_PITCH_RAD) {
        return VEIN_FLY_MAX_PITCH_RAD;
    }
    if (pitch < -VEIN_FLY_MAX_PITCH_RAD) {
        return -VEIN_FLY_MAX_PITCH_RAD;
    }
    return pitch;
}

static inline int32_t vein_validate_viewer_config(
    const VeinViewerConfig *cfg,
    VeinViewerConfig *resolved_out
) {
    if (!cfg) {
        return -1;
    }
    if (cfg->flags != 0u || cfg->debug_view > VEIN_DEBUG_VERTEX_AO) {
        return -1;
    }
    const uint32_t w = (cfg->width == 0u) ? 1280u : cfg->width;
    const uint32_t h = (cfg->height == 0u) ? 720u : cfg->height;
    if (w > VEIN_VIEWER_MAX_DIM || h > VEIN_VIEWER_MAX_DIM ||
        (uint64_t)w * (uint64_t)h > (uint64_t)VEIN_VIEWER_MAX_PIXELS) {
        return -1;
    }
    if (!isfinite(cfg->move_speed) || cfg->move_speed < 0.0f ||
        !isfinite(cfg->sprint_multiplier) || cfg->sprint_multiplier < 0.0f ||
        !isfinite(cfg->mouse_sensitivity) || cfg->mouse_sensitivity < 0.0f ||
        !isfinite(cfg->max_error_px) || cfg->max_error_px < 0.0f) {
        return -1;
    }
    const VeinCamera *cam = &cfg->initial_camera;
    const float p11 = cam->proj_params[1];
    const float near_z = cam->proj_params[2];
    if (!isfinite(p11) || p11 <= 0.0f || !isfinite(near_z) || near_z <= 0.0f) {
        return -1;
    }
    if (!isfinite(cam->camera_pos_and_lod_scale[0]) ||
        !isfinite(cam->camera_pos_and_lod_scale[1]) ||
        !isfinite(cam->camera_pos_and_lod_scale[2]) ||
        !isfinite(cam->time_sec) ||
        !isfinite(cam->wind_strength) ||
        !isfinite(cam->ground_y)) {
        return -1;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (!isfinite(cam->sun_dir_and_intensity[i]) ||
            !isfinite(cam->sky_color_and_ambient[i])) {
            return -1;
        }
    }
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (!isfinite(cam->wind_dir[i]) || !isfinite(cam->fog_color[i])) {
            return -1;
        }
    }

    const float move_speed = (cfg->move_speed == 0.0f) ? 5.0f : cfg->move_speed;
    const float sprint_mult = (cfg->sprint_multiplier == 0.0f) ? 4.0f : cfg->sprint_multiplier;
    const float mouse_sens = (cfg->mouse_sensitivity == 0.0f) ? 0.0025f : cfg->mouse_sensitivity;
    const float max_error_px = (cfg->max_error_px == 0.0f) ? 1.5f : cfg->max_error_px;

    const float sprint_speed = move_speed * sprint_mult;
    const float p00 = p11 * ((float)h / (float)w);
    const float lod_scale = (0.5f * (float)h * p11) / max_error_px;
    if (!isfinite(sprint_speed) || !(sprint_speed > 0.0f) ||
        !isfinite(p00) || !(p00 > 0.0f) ||
        !isfinite(lod_scale) || !(lod_scale > 0.0f)) {
        return -1;
    }

    if (resolved_out) {
        VeinViewerConfig out = *cfg;
        out.width = w;
        out.height = h;
        out.move_speed = move_speed;
        out.sprint_multiplier = sprint_mult;
        out.mouse_sensitivity = mouse_sens;
        out.max_error_px = max_error_px;
        *resolved_out = out;
    }
    return 0;
}

static inline void vein_fly_camera_init(VeinFlyCamera *out, const VeinCamera *initial) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!initial) {
        return;
    }

    out->position[0] = initial->camera_pos_and_lod_scale[0];
    out->position[1] = initial->camera_pos_and_lod_scale[1];
    out->position[2] = initial->camera_pos_and_lod_scale[2];

    const float raw_fwd[3] = {
        -initial->view[2],
        -initial->view[6],
        -initial->view[10],
    };
    const float fallback_fwd[3] = { 0.0f, 0.0f, -1.0f };
    float fwd[3];
    vein_normalize3(raw_fwd, fallback_fwd, fwd);

    const float fy = (fwd[1] < -1.0f) ? -1.0f : ((fwd[1] > 1.0f) ? 1.0f : fwd[1]);
    const float horiz_sq = fwd[0] * fwd[0] + fwd[2] * fwd[2];
    out->yaw = (horiz_sq > 1e-10f) ? atan2f(fwd[0], -fwd[2]) : 0.0f;
    out->pitch = vein_clamp_fly_pitch(asinf(fy));
}

static inline void vein_fly_camera_step(
    VeinFlyCamera *state,
    float forward,
    float right,
    float up,
    float mouse_dx,
    float mouse_dy,
    float speed,
    float sensitivity,
    float dt
) {
    if (!state) {
        return;
    }
    if (!isfinite(state->yaw)) {
        state->yaw = 0.0f;
    }
    if (isfinite(mouse_dx) && isfinite(sensitivity)) {
        const float next_yaw = state->yaw + mouse_dx * sensitivity;
        if (isfinite(next_yaw)) {
            state->yaw = next_yaw;
        }
    }
    state->yaw = remainderf(state->yaw, 2.0f * VEIN_FLY_PI_F);
    if (isfinite(mouse_dy) && isfinite(sensitivity)) {
        state->pitch = vein_clamp_fly_pitch(state->pitch - mouse_dy * sensitivity);
    } else {
        state->pitch = vein_clamp_fly_pitch(state->pitch);
    }

    const float clamped_dt = (!isfinite(dt) || dt <= 0.0f) ? 0.0f : ((dt > 0.05f) ? 0.05f : dt);
    const float safe_speed = (!isfinite(speed) || speed <= 0.0f) ? 0.0f : speed;
    if (clamped_dt == 0.0f || safe_speed == 0.0f) {
        return;
    }

    const float f_in = isfinite(forward) ? forward : 0.0f;
    const float r_in = isfinite(right) ? right : 0.0f;
    const float u_in = isfinite(up) ? up : 0.0f;

    const float cp = cosf(state->pitch);
    const float sp = sinf(state->pitch);
    const float sy = sinf(state->yaw);
    const float cy = cosf(state->yaw);

    const float fwd[3] = { cp * sy, sp, -cp * cy };
    const float rgt[3] = { cy, 0.0f, sy };

    float move[3] = {
        fwd[0] * f_in + rgt[0] * r_in,
        fwd[1] * f_in + u_in,
        fwd[2] * f_in + rgt[2] * r_in,
    };
    const float len_sq = move[0] * move[0] + move[1] * move[1] + move[2] * move[2];
    if (len_sq > 1.0f) {
        const float inv_len = 1.0f / sqrtf(len_sq);
        move[0] *= inv_len;
        move[1] *= inv_len;
        move[2] *= inv_len;
    }

    const float step = safe_speed * clamped_dt;
    state->position[0] += move[0] * step;
    state->position[1] += move[1] * step;
    state->position[2] += move[2] * step;
}

static inline void vein_normalize_frustum_plane(
    float nx,
    float ny,
    float nz,
    float d,
    float out_plane[4]
) {
    const float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len <= 1e-12f || !isfinite(len)) {
        out_plane[0] = 0.0f;
        out_plane[1] = 0.0f;
        out_plane[2] = 0.0f;
        out_plane[3] = 0.0f;
        return;
    }
    const float inv = 1.0f / len;
    out_plane[0] = nx * inv;
    out_plane[1] = ny * inv;
    out_plane[2] = nz * inv;
    out_plane[3] = d * inv;
}

static inline int32_t vein_build_fly_camera(
    VeinCamera *out,
    const VeinCamera *initial,
    const VeinFlyCamera *state,
    uint32_t width,
    uint32_t height,
    float max_error_px,
    float time_sec
) {
    if (!out || !initial || !state ||
        width == 0u || height == 0u ||
        width > VEIN_VIEWER_MAX_DIM || height > VEIN_VIEWER_MAX_DIM) {
        return -1;
    }
    const float p11 = initial->proj_params[1];
    const float near_z = initial->proj_params[2];
    if (!isfinite(p11) || p11 <= 0.0f ||
        !isfinite(near_z) || near_z <= 0.0f ||
        !isfinite(max_error_px) || max_error_px <= 0.0f ||
        !isfinite(time_sec) ||
        !isfinite(state->position[0]) || !isfinite(state->position[1]) || !isfinite(state->position[2]) ||
        !isfinite(state->yaw) || !isfinite(state->pitch)) {
        return -1;
    }

    const float p00 = p11 * ((float)height / (float)width);
    const float lod_scale = (0.5f * (float)height * p11) / max_error_px;
    if (!isfinite(p00) || !(p00 > 0.0f) || !isfinite(lod_scale) || !(lod_scale > 0.0f)) {
        return -1;
    }

    if (out != initial) {
        *out = *initial;
    }

    const float pitch = vein_clamp_fly_pitch(state->pitch);
    const float cp = cosf(pitch);
    const float sp = sinf(pitch);
    const float sy = sinf(state->yaw);
    const float cy = cosf(state->yaw);

    const float f[3] = { cp * sy, sp, -cp * cy };
    const float r[3] = { cy, 0.0f, sy };
    const float u[3] = { -sp * sy, cp, sp * cy };

    const float px = state->position[0];
    const float py = state->position[1];
    const float pz = state->position[2];

    float v[16];
    v[0]  = r[0]; v[1]  = u[0]; v[2]  = -f[0]; v[3]  = 0.0f;
    v[4]  = r[1]; v[5]  = u[1]; v[6]  = -f[1]; v[7]  = 0.0f;
    v[8]  = r[2]; v[9]  = u[2]; v[10] = -f[2]; v[11] = 0.0f;
    v[12] = -(r[0] * px + r[1] * py + r[2] * pz);
    v[13] = -(u[0] * px + u[1] * py + u[2] * pz);
    v[14] =  (f[0] * px + f[1] * py + f[2] * pz);
    v[15] = 1.0f;

    float p[16];
    memset(p, 0, sizeof(p));
    p[0]  = p00;
    p[5]  = p11;
    p[11] = -1.0f;
    p[14] = near_z;

    float vp[16];
    for (uint32_t col = 0u; col < 4u; ++col) {
        for (uint32_t row = 0u; row < 4u; ++row) {
            float sum = 0.0f;
            for (uint32_t k = 0u; k < 4u; ++k) {
                sum += p[k * 4u + row] * v[col * 4u + k];
            }
            vp[col * 4u + row] = sum;
        }
    }

    memcpy(out->view, v, sizeof(out->view));
    memcpy(out->view_proj, vp, sizeof(out->view_proj));

    const float r0[4] = { vp[0], vp[4], vp[8],  vp[12] };
    const float r1[4] = { vp[1], vp[5], vp[9],  vp[13] };
    const float r2[4] = { vp[2], vp[6], vp[10], vp[14] };
    const float r3[4] = { vp[3], vp[7], vp[11], vp[15] };

    vein_normalize_frustum_plane(r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3], &out->frustum_planes[0]);
    vein_normalize_frustum_plane(r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3], &out->frustum_planes[4]);
    vein_normalize_frustum_plane(r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3], &out->frustum_planes[8]);
    vein_normalize_frustum_plane(r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3], &out->frustum_planes[12]);
    vein_normalize_frustum_plane(r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3], &out->frustum_planes[16]);
    vein_normalize_frustum_plane(r2[0],         r2[1],         r2[2],         r2[3],         &out->frustum_planes[20]);

    out->camera_pos_and_lod_scale[0] = px;
    out->camera_pos_and_lod_scale[1] = py;
    out->camera_pos_and_lod_scale[2] = pz;
    out->camera_pos_and_lod_scale[3] = lod_scale;

    out->proj_params[0] = p00;
    out->proj_params[1] = p11;
    out->proj_params[2] = near_z;
    out->proj_params[3] = 0.0f;

    out->time_sec = time_sec;
    return 0;
}

#endif // VEIN_GPU_COMMON_H
