#ifndef VEIN_GPU_COMMON_H
#define VEIN_GPU_COMMON_H

#include "vein_gpu_abi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define VEIN_MAX_HIZ_MIPS 16u
// Visibility buffer packs (visClusterIndex << 7) | (triId & 0x7F) into 32 bits -> 25-bit cluster cap.
#define VEIN_MAX_VISIBLE_CLUSTERS 0x01FFFFFFu
#define VEIN_CSM_CASCADE_COUNT 3u
#define VEIN_SHADOW_MAP_SIZE 2048u
#define VEIN_PBR_LAYER_COUNT 6u
#define VEIN_PBR_TEX_SIZE 1024u

typedef struct VeinCsmCascades {
    float light_vp[VEIN_CSM_CASCADE_COUNT][16];
    float frustum_planes[VEIN_CSM_CASCADE_COUNT][24]; // 6 inward-facing unit planes per cascade
    float cascade_splits[4];                          // xyz = 20, 90, 400; w = enableCSM (0 or 1)
    float texel_depth_scale[4];                       // xyz = texelWorld / depthRange; w = shadowMapSize
} VeinCsmCascades;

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

static inline int32_t vein_validate_scene_upload(const VeinSceneUploadDesc *desc) {
    if (vein_validate_scene_upload_desc(desc) != 0) {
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

#endif // VEIN_GPU_COMMON_H
