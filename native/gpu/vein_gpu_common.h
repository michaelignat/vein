#ifndef VEIN_GPU_COMMON_H
#define VEIN_GPU_COMMON_H

#include "vein_gpu_abi.h"

#include <stdlib.h>
#include <string.h>

#define VEIN_MAX_HIZ_MIPS 16u
// Visibility buffer packs (visClusterIndex << 7) | (triId & 0x7F) into 32 bits -> 25-bit cluster cap.
#define VEIN_MAX_VISIBLE_CLUSTERS 0x01FFFFFFu

static inline uint32_t vein_div_ceil_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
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
    out->work_item_count = work_item_count;
    out->max_visible_clusters = max_visible_clusters;
    out->hiz_width = hiz_width;
    out->hiz_height = hiz_height;
    out->hiz_mip_count = hiz_mip_count;
    out->enable_hiz = enable_hiz;
    out->emit_indexed_fallback = emit_indexed_fallback;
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
        out->sun_dir_and_intensity[3] = 2.2f;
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
}

#endif // VEIN_GPU_COMMON_H
