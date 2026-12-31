#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

cat > "$OUT/abi_harness.c" <<'EOF'
#include "vein_gpu_common.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void mul_mat4_vec4(const float m[16], const float v[4], float out[4]) {
    for (int r = 0; r < 4; ++r) {
        out[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
    }
}

#ifdef __APPLE__
static VeinShaderBlob load_shader_file(const char *dir, const char *name) {
    VeinShaderBlob blob = { NULL, 0u };
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s.metal", dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        return blob;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        return blob;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return blob;
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return blob;
    }
    void *buf = malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return blob;
    }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return blob;
    }
    fclose(f);
    blob.data = buf;
    blob.size = (size_t)sz;
    return blob;
}
#endif

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    // Runtime check mirroring all C23 _Static_asserts on ABI & shader uniform structs.
    assert(sizeof(VeinInstanceGpu) == 48u);
    assert(sizeof(VeinClusterHeader) == 48u);
    assert(sizeof(VeinClusterGroup) == 32u);
    assert(sizeof(VeinVoxelBrickHeader) == 32u);
    assert(sizeof(VeinVisibleCluster) == 8u);
    assert(sizeof(VeinCullWorkItem) == 8u);
    assert(sizeof(VeinDispatchIndirectArgs) == 12u);
    assert(sizeof(VeinDrawIndexedIndirectArgs) == 20u);
    assert(sizeof(VeinClusterVertex) == 24u);
    assert(offsetof(VeinClusterVertex, packed_normal) == 12u);
    assert(offsetof(VeinClusterVertex, tint_ao) == 16u);
    assert(offsetof(VeinClusterVertex, material_wind) == 20u);

    assert(sizeof(VeinCullUniforms) == 224u);
    assert(offsetof(VeinCullUniforms, frustum_planes) == 64u);
    assert(offsetof(VeinCullUniforms, camera_pos_and_lod_scale) == 160u);
    assert(offsetof(VeinCullUniforms, proj_params) == 176u);
    assert(offsetof(VeinCullUniforms, work_item_count) == 192u);
    assert(offsetof(VeinCullUniforms, disable_normal_cone) == 220u);

    assert(sizeof(VeinViewUniforms) == 112u);
    assert(offsetof(VeinViewUniforms, visible_cluster_count) == 64u);
    assert(offsetof(VeinViewUniforms, wind_dir_and_strength) == 80u);
    assert(offsetof(VeinViewUniforms, time_sec) == 96u);

    assert(sizeof(VeinHiZUniforms) == 16u);
    assert(offsetof(VeinHiZUniforms, dst_height) == 12u);

    assert(sizeof(VeinSynthPbrUniforms) == 16u);
    assert(offsetof(VeinSynthPbrUniforms, tex_size) == 0u);
    assert(offsetof(VeinSynthPbrUniforms, layer_count) == 4u);
    assert(offsetof(VeinSynthPbrUniforms, pad1) == 12u);

    assert(sizeof(VeinShadeUniforms) == 384u);
    assert(offsetof(VeinShadeUniforms, view_proj) == 0u);
    assert(offsetof(VeinShadeUniforms, sun_dir_and_intensity) == 64u);
    assert(offsetof(VeinShadeUniforms, sky_color_and_ambient) == 80u);
    assert(offsetof(VeinShadeUniforms, camera_pos_and_time) == 96u);
    assert(offsetof(VeinShadeUniforms, wind_dir_and_strength) == 112u);
    assert(offsetof(VeinShadeUniforms, fog_color_and_ground_y) == 128u);
    assert(offsetof(VeinShadeUniforms, screen_width) == 144u);
    assert(offsetof(VeinShadeUniforms, debug_view) == 152u);
    assert(offsetof(VeinShadeUniforms, near_plane) == 156u);
    assert(offsetof(VeinShadeUniforms, light_vp) == 160u);
    assert(offsetof(VeinShadeUniforms, cascade_splits) == 352u);
    assert(offsetof(VeinShadeUniforms, cascade_texel_depth_scale) == 368u);

    assert(sizeof(VeinScatterUniforms) == 128u);
    assert(offsetof(VeinScatterUniforms, frustum_planes) == 0u);
    assert(offsetof(VeinScatterUniforms, camera_and_cell) == 96u);
    assert(offsetof(VeinScatterUniforms, instance_base) == 112u);
    assert(offsetof(VeinScatterUniforms, work_base) == 116u);
    assert(offsetof(VeinScatterUniforms, capacity) == 120u);
    assert(offsetof(VeinScatterUniforms, seed) == 124u);

    assert(sizeof(VeinTerrainMetaUniforms) == 16u);
    assert(offsetof(VeinTerrainMetaUniforms, origin_xz_inv_step_res) == 0u);

    assert(sizeof(VeinGroundcoverSpecies) == 16u);
    assert(offsetof(VeinGroundcoverSpecies, asset_id) == 0u);
    assert(offsetof(VeinGroundcoverSpecies, first_cluster) == 4u);
    assert(offsetof(VeinGroundcoverSpecies, cluster_count) == 8u);
    assert(offsetof(VeinGroundcoverSpecies, material_id) == 12u);

    assert(sizeof(VeinTaaUniforms) == 176u);
    assert(offsetof(VeinTaaUniforms, inv_vp) == 0u);
    assert(offsetof(VeinTaaUniforms, prev_vp) == 64u);
    assert(offsetof(VeinTaaUniforms, jitter_uv) == 128u);
    assert(offsetof(VeinTaaUniforms, prev_wind) == 144u);
    assert(offsetof(VeinTaaUniforms, prev_time_sec) == 160u);
    assert(offsetof(VeinTaaUniforms, width) == 164u);
    assert(offsetof(VeinTaaUniforms, height) == 168u);
    assert(offsetof(VeinTaaUniforms, reset) == 172u);

    assert(sizeof(VeinM9Uniforms) == 64u);
    assert(offsetof(VeinM9Uniforms, origin_size) == 0u);
    assert(offsetof(VeinM9Uniforms, fog_params) == 32u);
    assert(offsetof(VeinM9Uniforms, control) == 48u);

    assert(sizeof(VeinBloomUniforms) == 16u);
    assert(offsetof(VeinBloomUniforms, inv_source_size) == 0u);
    assert(offsetof(VeinBloomUniforms, destination_size) == 8u);

    assert(sizeof(VeinShaderBundleDesc) == 240u);
    assert(offsetof(VeinShaderBundleDesc, scatter_groundcover) == 112u);
    assert(offsetof(VeinShaderBundleDesc, taa_resolve) == 128u);
    assert(offsetof(VeinShaderBundleDesc, voxel_gi_inject) == 144u);
    assert(offsetof(VeinShaderBundleDesc, voxel_gi_smooth) == 160u);
    assert(offsetof(VeinShaderBundleDesc, froxel_scatter) == 176u);
    assert(offsetof(VeinShaderBundleDesc, froxel_accumulate) == 192u);
    assert(offsetof(VeinShaderBundleDesc, bloom_downsample) == 208u);
    assert(offsetof(VeinShaderBundleDesc, bloom_upsample) == 224u);

    assert(sizeof(VeinCamera) == 336u);
    assert(offsetof(VeinCamera, time_sec) == 292u);
    assert(offsetof(VeinCamera, mood) == 296u);
    assert(offsetof(VeinCamera, wind_dir) == 304u);
    assert(offsetof(VeinCamera, fog_color) == 320u);
    assert(sizeof(VeinViewerConfig) == 368u);
    assert(_Alignof(VeinViewerConfig) == 4u);
    assert(offsetof(VeinViewerConfig, initial_camera) == 0u);
    assert(offsetof(VeinViewerConfig, width) == 336u);
    assert(offsetof(VeinViewerConfig, height) == 340u);
    assert(offsetof(VeinViewerConfig, debug_view) == 344u);
    assert(offsetof(VeinViewerConfig, flags) == 348u);
    assert(offsetof(VeinViewerConfig, move_speed) == 352u);
    assert(offsetof(VeinViewerConfig, sprint_multiplier) == 356u);
    assert(offsetof(VeinViewerConfig, mouse_sensitivity) == 360u);
    assert(offsetof(VeinViewerConfig, max_error_px) == 364u);
    assert(sizeof(VeinFrameTimings) == 96u);
    assert(offsetof(VeinFrameTimings, cull_gpu_ns) == 0u);
    assert(offsetof(VeinFrameTimings, vis_gpu_ns) == 8u);
    assert(offsetof(VeinFrameTimings, hiz_gpu_ns) == 16u);
    assert(offsetof(VeinFrameTimings, shade_gpu_ns) == 24u);
    assert(offsetof(VeinFrameTimings, visible_clusters) == 32u);
    assert(offsetof(VeinFrameTimings, scatter_gpu_ns) == 40u);
    assert(offsetof(VeinFrameTimings, csm_gpu_ns) == 48u);
    assert(offsetof(VeinFrameTimings, vgi_gpu_ns) == 56u);
    assert(offsetof(VeinFrameTimings, froxel_gpu_ns) == 64u);
    assert(offsetof(VeinFrameTimings, bloom_gpu_ns) == 72u);
    assert(offsetof(VeinFrameTimings, taa_gpu_ns) == 80u);
    assert(offsetof(VeinFrameTimings, total_gpu_ns) == 88u);

    // Verify uniform helper defaults & wind synchronization between view and shade passes.
    VeinCamera default_cam;
    memset(&default_cam, 0, sizeof(default_cam));
    default_cam.view[0] = 1.0f;
    default_cam.view[5] = 1.0f;
    default_cam.view[10] = 1.0f;
    default_cam.view[15] = 1.0f;
    default_cam.camera_pos_and_lod_scale[0] = 1.0f;
    default_cam.camera_pos_and_lod_scale[1] = 2.0f;
    default_cam.camera_pos_and_lod_scale[2] = 3.0f;
    default_cam.time_sec = 4.5f;
    default_cam.wind_strength = 0.75f;
    default_cam.ground_y = 1.25f;
    VeinViewUniforms view_u;
    VeinShadeUniforms shade_u;
    vein_fill_view_uniforms(&view_u, &default_cam, 7u);
    vein_fill_shade_uniforms(&shade_u, &default_cam, 640u, 360u, VEIN_DEBUG_VERTEX_AO);
    assert(view_u.visible_cluster_count == 7u);
    assert(view_u.time_sec == 4.5f && shade_u.camera_pos_and_time[3] == 4.5f);
    assert(memcmp(view_u.wind_dir_and_strength, shade_u.wind_dir_and_strength, sizeof(view_u.wind_dir_and_strength)) == 0);
    assert(view_u.wind_dir_and_strength[0] > 0.8f && view_u.wind_dir_and_strength[3] == 0.75f);
    assert(shade_u.fog_color_and_ground_y[0] > 0.3f && shade_u.fog_color_and_ground_y[3] == 1.25f);
    assert(shade_u.debug_view == VEIN_DEBUG_VERTEX_AO);
    assert(shade_u.near_plane == 0.1f);
    assert(shade_u.cascade_splits[0] == 20.0f && shade_u.cascade_splits[1] == 90.0f &&
           shade_u.cascade_splits[2] == 400.0f && shade_u.cascade_splits[3] == 0.0f);
    default_cam.proj_params[0] = 1.0f;
    default_cam.proj_params[1] = 1.7320508f;
    default_cam.proj_params[2] = 0.25f;
    vein_fill_shade_uniforms(&shade_u, &default_cam, 640u, 360u, VEIN_DEBUG_VERTEX_AO);
    assert(shade_u.near_plane == 0.25f);

    // CSM 3-cascade texel-snapped Reverse-Z projection unit tests.
    VeinCsmCascades csm_off;
    vein_compute_csm_cascades(&default_cam, VEIN_SHADOW_MAP_SIZE, 0u, &csm_off);
    assert(csm_off.cascade_splits[3] == 0.0f);

    VeinCsmCascades csm;
    vein_compute_csm_cascades(&default_cam, VEIN_SHADOW_MAP_SIZE, 1u, &csm);
    assert(csm.cascade_splits[0] == 20.0f);
    assert(csm.cascade_splits[1] == 90.0f);
    assert(csm.cascade_splits[2] == 400.0f);
    assert(csm.cascade_splits[3] == 1.0f);
    assert(csm.texel_depth_scale[3] == 2048.0f);
    assert(csm.texel_depth_scale[0] > 0.0f && csm.texel_depth_scale[1] > csm.texel_depth_scale[0]);
    assert(csm.texel_depth_scale[2] > csm.texel_depth_scale[1]);

    // Verify Reverse-Z depth ordering and frustum-plane containment for each cascade midpoint.
    const float test_z[3] = { 10.0f, 54.0f, 240.0f };
    for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
        const float p_mid[4] = {
            default_cam.camera_pos_and_lod_scale[0],
            default_cam.camera_pos_and_lod_scale[1],
            default_cam.camera_pos_and_lod_scale[2] - test_z[c],
            1.0f,
        };
        const float p_sunward[4] = {
            p_mid[0] + 0.45f * 10.0f,
            p_mid[1] + 0.80f * 10.0f,
            p_mid[2] + 0.39f * 10.0f,
            1.0f,
        };
        float clip_mid[4], clip_sun[4];
        mul_mat4_vec4(csm.light_vp[c], p_mid, clip_mid);
        mul_mat4_vec4(csm.light_vp[c], p_sunward, clip_sun);
        assert(fabsf(clip_mid[3] - 1.0f) < 1e-5f);
        assert(clip_mid[0] >= -1.0f && clip_mid[0] <= 1.0f);
        assert(clip_mid[1] >= -1.0f && clip_mid[1] <= 1.0f);
        assert(clip_mid[2] > 0.0f && clip_mid[2] < 1.0f);
        // Reverse-Z: point closer to sun must have strictly larger NDC Z.
        assert(clip_sun[2] > clip_mid[2] && clip_sun[2] < 1.0f);

        // Frustum planes must contain the cascade midpoint with unit-length normals.
        for (uint32_t p = 0u; p < 6u; ++p) {
            const float *pl = &csm.frustum_planes[c][p * 4u];
            float nlen = sqrtf(pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]);
            assert(fabsf(nlen - 1.0f) < 1e-4f);
            float signed_dist = pl[0] * p_mid[0] + pl[1] * p_mid[1] + pl[2] * p_mid[2] + pl[3];
            assert(signed_dist > 0.0f);
        }
    }

    // Apply CSM to ShadeUniforms and verify propagation.
    vein_apply_csm_to_shade_uniforms(&shade_u, &csm);
    assert(shade_u.cascade_splits[3] == 1.0f);
    assert(memcmp(shade_u.light_vp, csm.light_vp, sizeof(csm.light_vp)) == 0);

    // M14 CSM texel-aware LOD floor & sub-texel shadow radius cull uniform tests.
    {
        VeinCamera csm_cam = default_cam;
        csm_cam.camera_pos_and_lod_scale[3] = 950.0f;
        csm_cam.proj_params[3] = 42.0f; // Must be zeroed by vein_fill_cull_uniforms on main pass.

        VeinCullUniforms main_cull;
        vein_fill_cull_uniforms(&main_cull, &csm_cam, 1234u, 4096u, 640u, 360u, 10u, 1u, 0u);
        assert(main_cull.proj_params[0] == csm_cam.proj_params[0]);
        assert(main_cull.proj_params[3] == 0.0f);
        assert(main_cull.enable_hiz == 1u);
        assert(main_cull.disable_normal_cone == 0u);

        const float map_size = csm.texel_depth_scale[3];
        for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
            const float *fp = csm.frustum_planes[c];
            const float expected_texel = (fp[3] + fp[7]) / map_size;
            assert(csm.texel_world[c] > 0.0f);
            assert(fabsf(csm.texel_world[c] - expected_texel) < 1e-5f);
        }
        const float texel_c1 = csm.texel_world[1];
        const float texel_c2 = csm.texel_world[2];
        assert(texel_c1 > csm.texel_world[0] && texel_c2 > texel_c1);

        VeinCullUniforms c0_u, c1_u, c2_u, c5_u;
        vein_fill_csm_cull_uniforms(&c0_u, &main_cull, &csm, 0u, 777u);
        vein_fill_csm_cull_uniforms(&c1_u, &main_cull, &csm, 1u, 777u);
        vein_fill_csm_cull_uniforms(&c2_u, &main_cull, &csm, 2u, 777u);
        vein_fill_csm_cull_uniforms(&c5_u, &main_cull, &csm, 5u, 777u);

        // Cascade 0: exact LOD0 parity (zero floor, zero min shadow radius).
        assert(c0_u.proj_params[0] == 0.0f);
        assert(c0_u.proj_params[3] == 0.0f);
        assert(c0_u.enable_hiz == 0u);
        assert(c0_u.disable_normal_cone == 1u);
        assert(c0_u.work_item_count == 777u);
        assert(memcmp(c0_u.camera_pos_and_lod_scale, main_cull.camera_pos_and_lod_scale, sizeof(c0_u.camera_pos_and_lod_scale)) == 0);
        assert(memcmp(c0_u.frustum_planes, csm.frustum_planes[0], sizeof(c0_u.frustum_planes)) == 0);

        // Cascade 1: 0.50 * texel_world_c1 for both LOD error floor and min shadow caster radius.
        assert(c1_u.proj_params[0] > 0.0f && fabsf(c1_u.proj_params[0] - 0.50f * texel_c1) < 1e-6f);
        assert(c1_u.proj_params[3] > 0.0f && fabsf(c1_u.proj_params[3] - 0.50f * texel_c1) < 1e-6f);
        assert(c1_u.enable_hiz == 0u && c1_u.disable_normal_cone == 1u && c1_u.work_item_count == 777u);
        assert(memcmp(c1_u.camera_pos_and_lod_scale, main_cull.camera_pos_and_lod_scale, sizeof(c1_u.camera_pos_and_lod_scale)) == 0);
        assert(memcmp(c1_u.frustum_planes, csm.frustum_planes[1], sizeof(c1_u.frustum_planes)) == 0);

        // Cascade 2: 0.75 * texel_world_c2 > C1 for both LOD error floor and min shadow caster radius.
        assert(c2_u.proj_params[0] > c1_u.proj_params[0] && fabsf(c2_u.proj_params[0] - 0.75f * texel_c2) < 1e-6f);
        assert(c2_u.proj_params[3] > c1_u.proj_params[3] && fabsf(c2_u.proj_params[3] - 0.75f * texel_c2) < 1e-6f);
        assert(c2_u.enable_hiz == 0u && c2_u.disable_normal_cone == 1u && c2_u.work_item_count == 777u);
        assert(memcmp(c2_u.camera_pos_and_lod_scale, main_cull.camera_pos_and_lod_scale, sizeof(c2_u.camera_pos_and_lod_scale)) == 0);
        assert(memcmp(c2_u.frustum_planes, csm.frustum_planes[2], sizeof(c2_u.frustum_planes)) == 0);

        // Out-of-range cascade index (5u) clamps cleanly to cascade 2.
        assert(c5_u.proj_params[0] == c2_u.proj_params[0]);
        assert(c5_u.proj_params[3] == c2_u.proj_params[3]);
        assert(c5_u.enable_hiz == 0u && c5_u.disable_normal_cone == 1u && c5_u.work_item_count == 777u);
        assert(memcmp(c5_u.frustum_planes, csm.frustum_planes[2], sizeof(c5_u.frustum_planes)) == 0);
        assert(memcmp(&c5_u, &c2_u, sizeof(c2_u)) == 0);
    }

    // Fallback neutral PBR texel check (linear modulation * 0.5 => 128/255).
    uint8_t fb_albedo[VEIN_PBR_LAYER_COUNT][4];
    uint8_t fb_normal[VEIN_PBR_LAYER_COUNT][4];
    vein_fill_fallback_pbr_texels(fb_albedo, fb_normal);
    for (uint32_t i = 0u; i < VEIN_PBR_LAYER_COUNT; ++i) {
        assert(fb_albedo[i][0] == 128u && fb_albedo[i][1] == 128u &&
               fb_albedo[i][2] == 128u && fb_albedo[i][3] == 255u);
        assert(fb_normal[i][0] == 128u && fb_normal[i][1] == 128u && fb_normal[i][3] == 128u);
    }

    // Custom photogrammetry PBR texture upload validation & null-guard checks.
    {
        uint8_t pbr_dummy[4u * 4u * VEIN_PBR_LAYER_COUNT * 4u];
        memset(pbr_dummy, 128, sizeof(pbr_dummy));
        assert(vein_validate_pbr_texture_upload(4u, 4u, VEIN_PBR_LAYER_COUNT, pbr_dummy, pbr_dummy) == 0);
        assert(vein_validate_pbr_texture_upload(4096u, 4096u, VEIN_PBR_LAYER_COUNT, pbr_dummy, pbr_dummy) == 0);
        assert(vein_validate_pbr_texture_upload(3u, 4u, VEIN_PBR_LAYER_COUNT, pbr_dummy, pbr_dummy) != 0);
        assert(vein_validate_pbr_texture_upload(4u, 3u, VEIN_PBR_LAYER_COUNT, pbr_dummy, pbr_dummy) != 0);
        assert(vein_validate_pbr_texture_upload(4097u, 4u, VEIN_PBR_LAYER_COUNT, pbr_dummy, pbr_dummy) != 0);
        assert(vein_validate_pbr_texture_upload(4u, 4097u, VEIN_PBR_LAYER_COUNT, pbr_dummy, pbr_dummy) != 0);
        assert(vein_validate_pbr_texture_upload(4u, 4u, VEIN_PBR_LAYER_COUNT - 1u, pbr_dummy, pbr_dummy) != 0);
        assert(vein_validate_pbr_texture_upload(4u, 4u, VEIN_PBR_LAYER_COUNT + 1u, pbr_dummy, pbr_dummy) != 0);
        assert(vein_validate_pbr_texture_upload(4u, 4u, VEIN_PBR_LAYER_COUNT, NULL, pbr_dummy) != 0);
        assert(vein_validate_pbr_texture_upload(4u, 4u, VEIN_PBR_LAYER_COUNT, pbr_dummy, NULL) != 0);
        assert(vein_gpu_upload_pbr_textures(NULL, 4u, 4u, VEIN_PBR_LAYER_COUNT, pbr_dummy, pbr_dummy) != 0);
        assert(vein_gpu_upload_pbr_textures(NULL, 0u, 0u, 0u, NULL, NULL) != 0);
    }

    // Halton(2, 3) 8-frame sub-pixel jitter + column-major projection application + recovery tests.
    {
        const uint32_t W = 1280u, H = 720u;
        float jx_arr[8], jy_arr[8];
        for (uint32_t f = 0u; f < 8u; ++f) {
            vein_halton_jitter_8(f, W, H, &jx_arr[f], &jy_arr[f]);
            assert(fabsf(jx_arr[f]) <= 0.5f / (float)W + 1e-7f);
            assert(fabsf(jy_arr[f]) <= 0.5f / (float)H + 1e-7f);
            for (uint32_t prev = 0u; prev < f; ++prev) {
                assert(fabsf(jx_arr[f] - jx_arr[prev]) > 1e-7f || fabsf(jy_arr[f] - jy_arr[prev]) > 1e-7f);
            }
        }
        // Period-8 wraparound check.
        float jx8 = 0.0f, jy8 = 0.0f;
        vein_halton_jitter_8(8u, W, H, &jx8, &jy8);
        assert(fabsf(jx8 - jx_arr[0]) < 1e-9f && fabsf(jy8 - jy_arr[0]) < 1e-9f);

        // Verify column-major proj[2][0] (index 8) and proj[2][1] (index 9) jitter & extraction.
        float base_proj[16] = {
            0.97427858f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.73205081f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, -1.0f,
            0.0f, 0.0f, 0.1f, 0.0f,
        };
        float jit_proj[16];
        vein_apply_taa_jitter_col_major(base_proj, jx_arr[2], jy_arr[2], jit_proj);
        assert(fabsf(jit_proj[8] - (base_proj[8] - 2.0f * jx_arr[2])) < 1e-7f);
        assert(fabsf(jit_proj[9] - (base_proj[9] + 2.0f * jy_arr[2])) < 1e-7f);

        // Identity view => view_proj == jit_proj; extract must recover exact (jx, jy).
        float eye[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        float rec_jx = 0.0f, rec_jy = 0.0f;
        vein_extract_taa_jitter_col_major(eye, jit_proj, W, H, &rec_jx, &rec_jy);
        assert(fabsf(rec_jx - jx_arr[2]) < 1e-7f && fabsf(rec_jy - jy_arr[2]) < 1e-7f);

        // Verify vein_apply_taa_jitter_to_vp_col_major exact UV shift parity against proj jitter.
        // Build a non-trivial translated + yawed column-major view matrix and VP = base_proj * view.
        const float cy = cosf(0.42f), sy = sinf(0.42f);
        float test_view[16] = {
            cy,   0.0f, -sy,  0.0f,
            0.0f, 1.0f,  0.0f, 0.0f,
            sy,   0.0f,  cy,  0.0f,
            -3.5f, -1.2f, -8.0f, 1.0f,
        };
        float base_vp[16] = {0};
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    s += base_proj[k * 4 + r] * test_view[c * 4 + k];
                }
                base_vp[c * 4 + r] = s;
            }
        }
        float jit_vp[16] = {0};
        vein_apply_taa_jitter_to_vp_col_major(base_vp, jx_arr[2], jy_arr[2], jit_vp);

        // Project a world point with base_vp vs jit_vp: UV must shift by exact (+jx, +jy) with identical depth.
        const float world_pt[4] = { 2.3f, 1.7f, -4.5f, 1.0f };
        float clip_base[4], clip_jit[4];
        mul_mat4_vec4(base_vp, world_pt, clip_base);
        mul_mat4_vec4(jit_vp, world_pt, clip_jit);
        assert(clip_base[3] > 1.0f && fabsf(clip_jit[3] - clip_base[3]) < 1e-6f);
        assert(fabsf(clip_jit[2] - clip_base[2]) < 1e-6f);
        const float uv_base_x = (clip_base[0] / clip_base[3]) * 0.5f + 0.5f;
        const float uv_base_y = 0.5f - (clip_base[1] / clip_base[3]) * 0.5f;
        const float uv_jit_x = (clip_jit[0] / clip_jit[3]) * 0.5f + 0.5f;
        const float uv_jit_y = 0.5f - (clip_jit[1] / clip_jit[3]) * 0.5f;
        assert(fabsf((uv_jit_x - uv_base_x) - jx_arr[2]) < 1e-6f);
        assert(fabsf((uv_jit_y - uv_base_y) - jy_arr[2]) < 1e-6f);

        // Extract jitter from jit_vp must recover exact (jx_arr[2], jy_arr[2]) under rotated view.
        float rec_vp_jx = 0.0f, rec_vp_jy = 0.0f;
        vein_extract_taa_jitter_col_major(test_view, jit_vp, W, H, &rec_vp_jx, &rec_vp_jy);
        assert(fabsf(rec_vp_jx - jx_arr[2]) < 1e-6f && fabsf(rec_vp_jy - jy_arr[2]) < 1e-6f);

        // Verify VeinTaaHistoryState frame_index progression & reset semantics.
        VeinTaaHistoryState hist_st;
        memset(&hist_st, 0, sizeof(hist_st));
        const float dummy_scene_a = 1.0f;
        const float dummy_scene_b = 2.0f;
        VeinTaaUniforms taa_u;
        float j0[2] = { jx_arr[0], jy_arr[0] };
        float j1[2] = { jx_arr[1], jy_arr[1] };
        vein_fill_taa_uniforms(&taa_u, &hist_st, &default_cam, jit_vp, j0, &dummy_scene_a, W, H, 0u);
        assert(taa_u.reset == 1u);
        vein_taa_history_commit(&hist_st, jit_vp, &default_cam, &dummy_scene_a, j0, 0u, 1u);
        assert(hist_st.valid == 1u && hist_st.frame_index == 1u);
        vein_fill_taa_uniforms(&taa_u, &hist_st, &default_cam, base_vp, j1, &dummy_scene_a, W, H, 0u);
        assert(taa_u.reset == 0u);
        assert(memcmp(taa_u.prev_vp, jit_vp, sizeof(jit_vp)) == 0);
        assert(fabsf(taa_u.jitter_uv[0] - j1[0]) < 1e-7f && fabsf(taa_u.jitter_uv[2] - j0[0]) < 1e-7f);
        vein_taa_history_commit(&hist_st, base_vp, &default_cam, &dummy_scene_a, j1, 0u, 1u);
        assert(hist_st.frame_index == 2u);
        // Switching scene resets frame_index to 1 on commit.
        vein_taa_history_commit(&hist_st, base_vp, &default_cam, &dummy_scene_b, j0, 0u, 1u);
        assert(hist_st.frame_index == 1u && hist_st.last_scene == &dummy_scene_b);

        // Sun-shift and camera-cut (>8m) temporal history reset tests.
        VeinCamera moved_cam = default_cam;
        // Small camera move (1m < 8m) with identical sun -> keep history.
        moved_cam.camera_pos_and_lod_scale[0] += 1.0f;
        vein_fill_taa_uniforms(&taa_u, &hist_st, &moved_cam, base_vp, j1, &dummy_scene_b, W, H, 0u);
        assert(taa_u.reset == 0u);
        // Large camera cut (9m > 8m, disp_sq = 81 > 64) -> force reset.
        VeinCamera cut_cam = default_cam;
        cut_cam.camera_pos_and_lod_scale[0] += 9.0f;
        vein_fill_taa_uniforms(&taa_u, &hist_st, &cut_cam, base_vp, j1, &dummy_scene_b, W, H, 0u);
        assert(taa_u.reset == 1u);
        vein_taa_history_commit(&hist_st, base_vp, &cut_cam, &dummy_scene_b, j1, 0u, 1u);
        assert(hist_st.frame_index == 1u);
        // Advance one steady frame so frame_index == 2.
        vein_taa_history_commit(&hist_st, base_vp, &cut_cam, &dummy_scene_b, j0, 0u, 1u);
        assert(hist_st.frame_index == 2u);
        // Tiny sun wobble (dot >= 0.9995) -> keep history.
        VeinCamera sun_tiny = cut_cam;
        sun_tiny.sun_dir_and_intensity[0] = 0.45f;
        sun_tiny.sun_dir_and_intensity[1] = 0.80f;
        sun_tiny.sun_dir_and_intensity[2] = 0.39f;
        vein_fill_taa_uniforms(&taa_u, &hist_st, &sun_tiny, base_vp, j1, &dummy_scene_b, W, H, 0u);
        assert(taa_u.reset == 0u);
        // Significant sun direction shift (dot < 0.9995) -> force reset & frame_index reset on commit.
        VeinCamera sun_shift = cut_cam;
        sun_shift.sun_dir_and_intensity[0] = -0.35f;
        sun_shift.sun_dir_and_intensity[1] = 0.85f;
        sun_shift.sun_dir_and_intensity[2] = 0.39f;
        vein_fill_taa_uniforms(&taa_u, &hist_st, &sun_shift, base_vp, j1, &dummy_scene_b, W, H, 0u);
        assert(taa_u.reset == 1u);
        vein_taa_history_commit(&hist_st, base_vp, &sun_shift, &dummy_scene_b, j1, 0u, 1u);
        assert(hist_st.frame_index == 1u);

        // Verify 4x4 matrix inversion on infinite Reverse-Z projection matrix.
        float inv_proj[16];
        assert(vein_invert_mat4_col_major(jit_proj, inv_proj) == 0);
        const float far_ndc[4] = { 0.25f, -0.5f, 0.0f, 1.0f };
        float world_ray[4], re_clip[4];
        mul_mat4_vec4(inv_proj, far_ndc, world_ray);
        mul_mat4_vec4(jit_proj, world_ray, re_clip);
        assert(fabsf(world_ray[3]) < 1e-6f);
        assert(fabsf(re_clip[0] / re_clip[3] - far_ndc[0]) < 1e-5f);
        assert(fabsf(re_clip[1] / re_clip[3] - far_ndc[1]) < 1e-5f);
    }

    // C23 IEEE-754 binary16 -> AgX + sRGB fallback conversion tests (HDR + debug passthrough).
    {
        // Round-trip FP16 sanity checks.
        assert(fabsf(vein_f16_to_f32(vein_f32_to_f16(0.0f))) < 1e-7f);
        assert(fabsf(vein_f16_to_f32(vein_f32_to_f16(1.0f)) - 1.0f) < 1e-4f);
        assert(fabsf(vein_f16_to_f32(vein_f32_to_f16(0.5f)) - 0.5f) < 1e-4f);
        assert(fabsf(vein_f16_to_f32(vein_f32_to_f16(4.0f)) - 4.0f) < 1e-3f);
        assert(fabsf(vein_f16_to_f32(vein_f32_to_f16(-0.25f)) + 0.25f) < 1e-4f);

        uint16_t hdr_px[4 * 4] = {
            // Pixel 0: linear HDR black (a=1.0) -> near 0 sRGB8
            vein_f32_to_f16(0.0f), vein_f32_to_f16(0.0f), vein_f32_to_f16(0.0f), vein_f32_to_f16(1.0f),
            // Pixel 1: linear HDR mid-grey 0.18 (a=1.0) -> mid-range AgX sRGB8
            vein_f32_to_f16(0.18f), vein_f32_to_f16(0.18f), vein_f32_to_f16(0.18f), vein_f32_to_f16(1.0f),
            // Pixel 2: linear HDR bright highlight 6.0 (a=1.0) -> monotonic highlight below 255
            vein_f32_to_f16(6.0f), vein_f32_to_f16(6.0f), vein_f32_to_f16(6.0f), vein_f32_to_f16(1.0f),
            // Pixel 3: debug passthrough (a=0.0) -> exact raw [0.2, 0.5, 0.8] -> [51, 128, 204, 255]
            vein_f32_to_f16(0.2f), vein_f32_to_f16(0.5f), vein_f32_to_f16(0.8f), vein_f32_to_f16(0.0f),
        };
        uint8_t out_px[4 * 4];
        memset(out_px, 0, sizeof(out_px));
        vein_convert_hdr16f_to_agx_rgba8(hdr_px, 4u, out_px);

        // HDR black stays dark, alpha 255
        assert(out_px[0] <= 2u && out_px[1] <= 2u && out_px[2] <= 2u && out_px[3] == 255u);
        // HDR mid-grey is neutral and strictly brighter than black
        assert(out_px[4] > 80u && out_px[4] < 180u);
        assert(abs((int)out_px[4] - (int)out_px[5]) <= 2 && abs((int)out_px[5] - (int)out_px[6]) <= 2);
        assert(out_px[7] == 255u);
        // HDR bright highlight is strictly brighter than mid-grey and rolls off smoothly
        assert(out_px[8] > out_px[4] && out_px[8] >= 220u && out_px[11] == 255u);
        // Debug passthrough bypasses AgX and sRGB encoding (within FP16 rounding of 1 LSB)
        assert(abs((int)out_px[12] - 51) <= 1);
        assert(abs((int)out_px[13] - 128) <= 1);
        assert(abs((int)out_px[14] - 204) <= 1);
        assert(out_px[15] == 255u);
    }

    // Scene upload index/offset validation tests.
    VeinInstanceGpu val_inst[1];
    VeinClusterHeader val_cl[1];
    VeinClusterVertex val_verts[4];
    uint32_t val_tris[2] = { 0u, 0u };
    VeinCullWorkItem val_work[1] = { { 0u, 0u } };
    memset(val_inst, 0, sizeof(val_inst));
    memset(val_cl, 0, sizeof(val_cl));
    memset(val_verts, 0, sizeof(val_verts));
    val_cl[0].vertex_offset = 1u;
    val_cl[0].triangle_offset = 0u;
    val_cl[0].counts = (2u << 16u) | 3u; // 3 verts (1..4 <= 4), 2 tris (0..2 <= 2)
    VeinSceneUploadDesc val_desc = {
        .instances = val_inst,
        .instance_count = 1u,
        .clusters = val_cl,
        .cluster_count = 1u,
        .work_items = val_work,
        .work_item_count = 1u,
        .vertices = val_verts,
        .vertex_count = 4u,
        .triangles = val_tris,
        .triangle_count = 2u,
    };
    assert(vein_validate_scene_upload(&val_desc) == 0);
    // Out-of-bounds vertex offset + count
    val_cl[0].vertex_offset = 2u;
    assert(vein_validate_scene_upload(&val_desc) != 0);
    // Uint32 overflow in vertex offset + count
    val_cl[0].vertex_offset = 0xFFFFFFFFu;
    assert(vein_validate_scene_upload(&val_desc) != 0);
    val_cl[0].vertex_offset = 1u;
    // Out-of-bounds triangle offset + count
    val_cl[0].triangle_offset = 1u;
    assert(vein_validate_scene_upload(&val_desc) != 0);
    val_cl[0].triangle_offset = 0u;
    // Out-of-bounds packed local vertex indices (i0, i1, i2 >= vert_count=3)
    val_tris[1] = 3u | (0u << 8u) | (1u << 16u);
    assert(vein_validate_scene_upload(&val_desc) != 0);
    val_tris[1] = 0u | (3u << 8u) | (1u << 16u);
    assert(vein_validate_scene_upload(&val_desc) != 0);
    val_tris[1] = 0u | (1u << 8u) | (3u << 16u);
    assert(vein_validate_scene_upload(&val_desc) != 0);
    val_tris[1] = 0u | (1u << 8u) | (2u << 16u);
    assert(vein_validate_scene_upload(&val_desc) == 0);
    // Out-of-bounds work item instance / cluster indices
    val_work[0].instance_index = 1u;
    assert(vein_validate_scene_upload(&val_desc) != 0);
    val_work[0].instance_index = 0u;
    val_work[0].cluster_index = 1u;
    assert(vein_validate_scene_upload(&val_desc) != 0);

    // Hi-Z camera match check (view & projection invariance tolerance).
    {
        float v0[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        float p0[4] = { 1.0f, 1.7320508f, 0.1f, 0.0f };
        float v1[16];
        float p1[4];
        memcpy(v1, v0, sizeof(v0));
        memcpy(p1, p0, sizeof(p0));
        assert(vein_hiz_camera_matches(v0, p0, v1, p1) == 1u);
        v1[12] = 5e-6f;
        assert(vein_hiz_camera_matches(v0, p0, v1, p1) == 1u);
        v1[12] = 1e-3f;
        assert(vein_hiz_camera_matches(v0, p0, v1, p1) == 0u);
        v1[12] = 0.0f;
        p1[0] += 1e-3f;
        assert(vein_hiz_camera_matches(v0, p0, v1, p1) == 0u);
    }

    // Shared common helper checks (overflow-safe div_ceil + 25-bit vis cap + 2D mesh grid capacity/dims + HW dispatch cap + work-item expansion).
    assert(vein_div_ceil_u32(0u, 8u) == 0u);
    assert(vein_div_ceil_u32(1u, 8u) == 1u);
    assert(vein_div_ceil_u32(8u, 8u) == 1u);
    assert(vein_div_ceil_u32(9u, 8u) == 2u);
    assert(vein_div_ceil_u32(UINT32_MAX, 1u) == UINT32_MAX);
    assert(vein_div_ceil_u32(UINT32_MAX, 64u) == 67108864u);
    assert(vein_div_ceil_u32(10u, 0u) == 0u);
    assert(vein_compute_mesh_grid_capacity(65535u, 65535u, 1048575u) == 1047552u);
    assert(vein_compute_mesh_grid_capacity(65535u, 65535u, 4194303u) == 4193280u);
    assert(vein_compute_mesh_grid_capacity(65535u, 65535u, 4194304u) == 4194304u);
    assert(vein_compute_mesh_grid_capacity(512u, 65535u, 4194304u) == 512u);
    assert(vein_compute_mesh_grid_capacity(0u, 65535u, 4194304u) == 0u);
    assert(vein_compute_mesh_grid_capacity(65535u, 0u, 4194304u) == 0u);
    assert(vein_compute_mesh_grid_capacity(65535u, 65535u, 0u) == 0u);
    assert(vein_compute_mesh_grid_capacity(65535u, 65535u, 512u) == 512u);
    assert(vein_compute_mesh_grid_capacity(65535u, 65535u, UINT32_MAX) == VEIN_MAX_VISIBLE_CLUSTERS);
    {
        uint32_t gx = 999u, gy = 999u;
        vein_compute_mesh_grid_dims(0u, &gx, &gy);
        assert(gx == 0u && gy == 1u);
        vein_compute_mesh_grid_dims(1u, &gx, &gy);
        assert(gx == 1u && gy == 1u);
        vein_compute_mesh_grid_dims(1024u, &gx, &gy);
        assert(gx == 1024u && gy == 1u);
        vein_compute_mesh_grid_dims(1025u, &gx, &gy);
        assert(gx == 1024u && gy == 2u);
        vein_compute_mesh_grid_dims(65535u, &gx, &gy);
        assert(gx == 1024u && gy == 64u);
        vein_compute_mesh_grid_dims(65536u, &gx, &gy);
        assert(gx == 1024u && gy == 64u);
        vein_compute_mesh_grid_dims(65537u, &gx, &gy);
        assert(gx == 1024u && gy == 65u);
        vein_compute_mesh_grid_dims(262144u, &gx, &gy);
        assert(gx == 1024u && gy == 256u);
    }
    assert(vein_clamp_max_visible_clusters(0u, 0u, 0u) == 1u);
    assert(vein_clamp_max_visible_clusters(0u, 0x05000000u, 0u) == VEIN_MAX_VISIBLE_CLUSTERS);
    assert(vein_clamp_max_visible_clusters(0x05000000u, 10u, 65535u) == 65535u);
    assert(vein_clamp_max_visible_clusters(1024u, 10u, 65535u) == 1024u);

    VeinInstanceGpu dummy_inst[2];
    VeinClusterHeader dummy_cl[3];
    memset(dummy_inst, 0, sizeof(dummy_inst));
    memset(dummy_cl, 0, sizeof(dummy_cl));
    VeinSceneUploadDesc expand_desc;
    memset(&expand_desc, 0, sizeof(expand_desc));
    expand_desc.instances = dummy_inst;
    expand_desc.instance_count = 2u;
    expand_desc.clusters = dummy_cl;
    expand_desc.cluster_count = 3u;
    const VeinCullWorkItem *items = NULL;
    uint32_t item_count = 0u;
    VeinCullWorkItem *owned = NULL;
    assert(vein_prepare_work_items(&expand_desc, &items, &item_count, &owned) == 0);
    assert(item_count == 6u && items == owned && items[5].instance_index == 1u && items[5].cluster_index == 2u);
    free(owned);

    // M18 shadow work prefix trimming tests (zero CSM cost for trailing MAT_HORIZON / MAT_WATER).
    {
        assert(VEIN_MAT_WATER == 7u);
        assert(VEIN_MAT_HORIZON == 8u);
        assert(vein_compute_shadow_work_prefix(NULL, 0u, NULL, 0u) == 0u);
        assert(vein_compute_shadow_work_prefix(NULL, 0u, NULL, 4u) == 4u);

        VeinInstanceGpu sw_inst[4];
        memset(sw_inst, 0, sizeof(sw_inst));
        sw_inst[0].material_id = 0u;                // MAT_TERRAIN (shadow caster)
        sw_inst[1].material_id = 1u;                // MAT_BARK (shadow caster)
        sw_inst[2].material_id = VEIN_MAT_WATER;    // non-caster
        sw_inst[3].material_id = VEIN_MAT_HORIZON;  // non-caster

        VeinCullWorkItem sw_mixed[6] = {
            { 0u, 0u }, { 2u, 0u }, { 1u, 0u }, { 2u, 1u }, { 3u, 0u }, { 3u, 1u },
        };
        // Trims trailing water + horizon (indices 3, 4, 5) and stops at bark caster (index 2).
        assert(vein_compute_shadow_work_prefix(sw_inst, 4u, sw_mixed, 6u) == 3u);
        assert(vein_compute_shadow_work_prefix(sw_inst, 4u, sw_mixed, 3u) == 3u);
        assert(vein_compute_shadow_work_prefix(sw_inst, 4u, sw_mixed, 0u) == 0u);
        assert(vein_compute_shadow_work_prefix(sw_inst, 0u, sw_mixed, 6u) == 6u);
        assert(vein_compute_shadow_work_prefix(sw_inst, 4u, NULL, 6u) == 6u);

        // All trailing items are horizon/water -> trims all the way to 0.
        VeinCullWorkItem sw_all_non_casters[3] = { { 2u, 0u }, { 3u, 0u }, { 3u, 1u } };
        assert(vein_compute_shadow_work_prefix(sw_inst, 4u, sw_all_non_casters, 3u) == 0u);

        // Out-of-bounds instance index stops scan conservatively without UB.
        VeinCullWorkItem sw_oob[2] = { { 3u, 0u }, { 99u, 0u } };
        assert(vein_compute_shadow_work_prefix(sw_inst, 4u, sw_oob, 2u) == 2u);
    }

    // Groundcover desc validation & null-guard checks.
    const float dummy_terrain[4 * 4] = {0};
    const VeinGroundcoverSpecies dummy_species[1] = { { 10u, 0u, 1u, 2u } };
    VeinGroundcoverDesc gc_desc = {
        .terrain_height_normals_rgba32f = dummy_terrain,
        .terrain_res = 2u,
        .origin_x = -16.0f,
        .origin_z = -16.0f,
        .inv_step = 0.5f,
        .species = dummy_species,
        .species_count = 1u,
        .instance_base = 4u,
        .work_base = 8u,
        .capacity = 64u,
        .seed = 42u,
    };
    assert(vein_validate_groundcover_desc(&gc_desc, 1u) == 0);
    assert(vein_validate_groundcover_desc(NULL, 1u) != 0);
    gc_desc.terrain_res = 1u;
    assert(vein_validate_groundcover_desc(&gc_desc, 1u) != 0);
    gc_desc.terrain_res = 2u;
    gc_desc.work_base = 65u;
    assert(vein_validate_groundcover_desc(&gc_desc, 1u) != 0);
    gc_desc.work_base = 8u;
    assert(vein_validate_groundcover_desc(&gc_desc, 0u) != 0);
    assert(vein_gpu_configure_groundcover(NULL, NULL, NULL) != 0);
    assert(vein_gpu_configure_groundcover(NULL, NULL, &gc_desc) != 0);

    // M9 uniform & bloom pyramid helper tests.
    {
        VeinCamera m9_cam;
        memset(&m9_cam, 0, sizeof(m9_cam));
        m9_cam.camera_pos_and_lod_scale[0] = 10.3f;
        m9_cam.camera_pos_and_lod_scale[1] = 4.7f;
        m9_cam.camera_pos_and_lod_scale[2] = -7.2f;
        m9_cam.proj_params[2] = 0.25f;

        VeinM9Uniforms m9_u;
        vein_fill_m9_uniforms(&m9_u, &m9_cam, 5u, 1u, 1u, 0u);
        assert(m9_u.origin_size[0][3] == VEIN_VOXEL_GI_SIZE_C0);
        assert(m9_u.origin_size[1][3] == VEIN_VOXEL_GI_SIZE_C1);
        // Cascade origins must snap cleanly to exact integer multiples of voxel size.
        for (uint32_t c = 0u; c < 2u; ++c) {
            const float vs = m9_u.origin_size[c][3];
            for (uint32_t a = 0u; a < 3u; ++a) {
                const float q = m9_u.origin_size[c][a] / vs;
                assert(fabsf(q - roundf(q)) < 1e-6f);
            }
        }
        assert(m9_u.fog_params[0] >= 0.5f && m9_u.fog_params[1] > m9_u.fog_params[0]);
        assert(m9_u.fog_params[2] > 0.0f && m9_u.fog_params[3] > 0.0f && m9_u.fog_params[3] <= 1.0f);
        assert(m9_u.control[0] == 5u && m9_u.control[1] == 1u && m9_u.control[2] == 1u && m9_u.control[3] == 0u);

        uint32_t bw[VEIN_BLOOM_MIP_COUNT], bh[VEIN_BLOOM_MIP_COUNT];
        vein_compute_bloom_mip_sizes(1280u, 720u, bw, bh);
        assert(bw[0] == 640u && bh[0] == 360u);
        assert(bw[1] == 320u && bh[1] == 180u);
        assert(bw[2] == 160u && bh[2] == 90u);
        assert(bw[3] == 80u  && bh[3] == 45u);
        vein_compute_bloom_mip_sizes(3u, 1u, bw, bh);
        assert(bw[0] == 1u && bh[0] == 1u && bw[3] == 1u && bh[3] == 1u);

        VeinBloomUniforms bu;
        vein_fill_bloom_uniforms(&bu, 1280u, 720u, 640u, 360u, 1u);
        assert(fabsf(bu.inv_source_size[0] - (1.0f / 1280.0f)) < 1e-7f);
        assert(fabsf(bu.inv_source_size[1] - (1.0f / 720.0f)) < 1e-7f);
        assert(bu.destination_size[0] == 640u);
        assert((bu.destination_size[1] & VEIN_BLOOM_KARIS_FLAG) != 0u);
        assert((bu.destination_size[1] & 0x7FFFFFFFu) == 360u);

        VeinBloomUniforms bu_mip1;
        vein_fill_bloom_uniforms(&bu_mip1, 640u, 360u, 320u, 180u, 0u);
        assert(bu_mip1.destination_size[0] == 320u);
        assert((bu_mip1.destination_size[1] & VEIN_BLOOM_KARIS_FLAG) == 0u);
        assert(bu_mip1.destination_size[1] == 180u);

        // Coarsest bloom upsample pass sets bit 31 (VEIN_BLOOM_AUTO_EXPOSURE_FLAG) for zero-pass EV reduction.
        VeinBloomUniforms bu_up_coarsest;
        vein_fill_bloom_uniforms(&bu_up_coarsest, 80u, 45u, 160u, 90u, 1u);
        assert(bu_up_coarsest.destination_size[0] == 160u);
        assert((bu_up_coarsest.destination_size[1] & VEIN_BLOOM_AUTO_EXPOSURE_FLAG) != 0u);
        assert((bu_up_coarsest.destination_size[1] & 0x7FFFFFFFu) == 90u);

        // Voxel GI lookup builder + upload validation unit tests.
        uint32_t *lookup = (uint32_t *)malloc((size_t)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t));
        assert(lookup != NULL);

        VeinCamera zero_cam;
        memset(&zero_cam, 0, sizeof(zero_cam));
        VeinM9Uniforms m9_zero;
        vein_fill_m9_uniforms(&m9_zero, &zero_cam, 0u, 1u, 1u, 1u);
        assert(m9_zero.origin_size[0][0] == -16.0f && m9_zero.origin_size[0][1] == -8.0f && m9_zero.origin_size[0][2] == -16.0f);
        assert(m9_zero.origin_size[1][0] == -64.0f && m9_zero.origin_size[1][1] == -32.0f && m9_zero.origin_size[1][2] == -64.0f);

        // Empty brick list clears all 262,144 cells to 0xFFFFFFFFu.
        vein_build_voxel_gi_lookup(NULL, 0u, &m9_zero, lookup);
        for (uint32_t i = 0u; i < VEIN_VOXEL_GI_CELLS; ++i) {
            assert(lookup[i] == 0xFFFFFFFFu);
        }

        // Brick 0 at [0, 2)^3 (0.5m voxels) stamps 4x4x4 cells in cascade 0 and 1 cell in cascade 1.
        // Brick 1 at [24, 26)^3 (outside cascade 0, inside cascade 1) stamps only cascade 1.
        // Brick 2 has 0 occupancy and must be skipped.
        VeinVoxelBrickHeader test_bricks[3];
        memset(test_bricks, 0, sizeof(test_bricks));
        test_bricks[0].occupancy_lo = 0x00000003u; // 2 occupied voxels
        test_bricks[0].attribute_offset = 0u;
        test_bricks[0].origin_x = 0.0f;
        test_bricks[0].origin_y = 0.0f;
        test_bricks[0].origin_z = 0.0f;
        test_bricks[0].voxel_size = 0.5f;

        test_bricks[1].occupancy_hi = 0x00000001u; // 1 occupied voxel
        test_bricks[1].attribute_offset = 2u;
        test_bricks[1].origin_x = 24.0f;
        test_bricks[1].origin_y = 0.0f;
        test_bricks[1].origin_z = 0.0f;
        test_bricks[1].voxel_size = 0.5f;

        test_bricks[2].occupancy_lo = 0u;
        test_bricks[2].occupancy_hi = 0u;
        test_bricks[2].origin_x = -4.0f;
        test_bricks[2].origin_y = 0.0f;
        test_bricks[2].origin_z = -4.0f;
        test_bricks[2].voxel_size = 0.5f;

        const uint64_t test_attrs[3] = { 1u, 2u, 3u };
        assert(vein_validate_voxel_upload(test_bricks, 3u, test_attrs, 3u) == 0);
        assert(vein_validate_voxel_upload(test_bricks, 3u, test_attrs, 2u) != 0);
        assert(vein_validate_voxel_upload(NULL, 1u, test_attrs, 3u) != 0);
        assert(vein_validate_voxel_upload(test_bricks, 0u, NULL, 0u) == 0);
        assert(vein_gpu_upload_voxels(NULL, NULL, NULL, 0u, NULL, 0u) != 0);
        assert(vein_gpu_upload_voxels(NULL, NULL, test_bricks, 3u, test_attrs, 3u) != 0);

        vein_build_voxel_gi_lookup(test_bricks, 3u, &m9_zero, lookup);
        uint32_t c0_brick0_count = 0u, c1_brick0_count = 0u;
        uint32_t c0_brick1_count = 0u, c1_brick1_count = 0u;
        uint32_t any_brick2_count = 0u;
        for (uint32_t z = 0u; z < VEIN_VOXEL_GI_DEPTH; ++z) {
            for (uint32_t y = 0u; y < VEIN_VOXEL_GI_DIM_XZ; ++y) {
                for (uint32_t x = 0u; x < VEIN_VOXEL_GI_DIM_XZ; ++x) {
                    const uint32_t v = lookup[x + y * 64u + z * 4096u];
                    if (v == 0u) {
                        if (z < 32u) ++c0_brick0_count; else ++c1_brick0_count;
                    } else if (v == 1u) {
                        if (z < 32u) ++c0_brick1_count; else ++c1_brick1_count;
                    } else if (v == 2u) {
                        ++any_brick2_count;
                    } else {
                        assert(v == 0xFFFFFFFFu);
                    }
                }
            }
        }
        assert(c0_brick0_count == 64u && c1_brick0_count == 1u);
        assert(c0_brick1_count == 0u && c1_brick1_count == 1u);
        assert(any_brick2_count == 0u);
        // Verify exact cell index for brick 0 in cascade 0 (32, 32, 16) and cascade 1 (32, 32, 48).
        assert(lookup[32u + 32u * 64u + 16u * 4096u] == 0u);
        assert(lookup[32u + 32u * 64u + 48u * 4096u] == 0u);
        // Verify exact cell index for brick 1 in cascade 1: x=(24 - (-64))/2 = 44, z=32, y=32+16=48.
        assert(lookup[44u + 32u * 64u + 48u * 4096u] == 1u);
        free(lookup);
    }

    // Interactive viewer config validation, fly-camera math, and headless Linux -3 contract tests.
    {
        VeinViewerConfig vcfg;
        memset(&vcfg, 0, sizeof(vcfg));
        vcfg.initial_camera.proj_params[1] = 1.73205081f;
        vcfg.initial_camera.proj_params[2] = 0.25f;
        vcfg.initial_camera.camera_pos_and_lod_scale[0] = 2.0f;
        vcfg.initial_camera.camera_pos_and_lod_scale[1] = 4.5f;
        vcfg.initial_camera.camera_pos_and_lod_scale[2] = 10.0f;
        vcfg.initial_camera.sun_dir_and_intensity[0] = 0.6f;
        vcfg.initial_camera.sun_dir_and_intensity[1] = 0.4f;
        vcfg.initial_camera.sun_dir_and_intensity[2] = -0.7f;
        vcfg.initial_camera.sun_dir_and_intensity[3] = 3.2f;
        vcfg.initial_camera.wind_strength = 0.65f;
        vcfg.initial_camera.ground_y = -2.5f;

        VeinViewerConfig resolved;
        assert(vein_validate_viewer_config(&vcfg, &resolved) == 0);
        assert(resolved.width == 1280u && resolved.height == 720u);
        assert(resolved.debug_view == VEIN_DEBUG_SHADED && resolved.flags == 0u);
        assert(fabsf(resolved.move_speed - 5.0f) < 1e-6f);
        assert(fabsf(resolved.sprint_multiplier - 4.0f) < 1e-6f);
        assert(fabsf(resolved.mouse_sensitivity - 0.0025f) < 1e-7f);
        assert(fabsf(resolved.max_error_px - 1.5f) < 1e-6f);

        // Explicit positive values are preserved.
        VeinViewerConfig custom_cfg = vcfg;
        custom_cfg.width = 1920u;
        custom_cfg.height = 1080u;
        custom_cfg.debug_view = VEIN_DEBUG_VERTEX_AO;
        custom_cfg.move_speed = 9.0f;
        custom_cfg.sprint_multiplier = 3.0f;
        custom_cfg.mouse_sensitivity = 0.004f;
        custom_cfg.max_error_px = 2.0f;
        assert(vein_validate_viewer_config(&custom_cfg, &resolved) == 0);
        assert(resolved.width == 1920u && resolved.height == 1080u && resolved.debug_view == VEIN_DEBUG_VERTEX_AO);
        assert(fabsf(resolved.move_speed - 9.0f) < 1e-6f && fabsf(resolved.max_error_px - 2.0f) < 1e-6f);

        // Error rejection cases.
        assert(vein_validate_viewer_config(NULL, &resolved) == -1);
        VeinViewerConfig bad_cfg = vcfg;
        bad_cfg.flags = 1u;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.debug_view = 6u;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.move_speed = -1.0f;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.sprint_multiplier = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.mouse_sensitivity = INFINITY;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.max_error_px = -0.5f;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.proj_params[1] = 0.0f;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.proj_params[2] = -0.1f;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.proj_params[1] = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.width = VEIN_VIEWER_MAX_DIM + 1u;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.height = VEIN_VIEWER_MAX_DIM + 1u;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.width = VEIN_VIEWER_MAX_DIM;
        bad_cfg.height = 4096u;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.time_sec = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.wind_strength = INFINITY;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.ground_y = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.sun_dir_and_intensity[2] = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.wind_dir[1] = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.fog_color[0] = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.initial_camera.camera_pos_and_lod_scale[1] = NAN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.move_speed = 1e30f;
        bad_cfg.sprint_multiplier = 1e30f;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);
        bad_cfg = vcfg;
        bad_cfg.max_error_px = FLT_MIN;
        assert(vein_validate_viewer_config(&bad_cfg, &resolved) == -1);

        // Fly-camera build -> init round-trip & infinite Reverse-Z projection / frustum / aspect / LOD checks.
        VeinFlyCamera fly_src = { { 2.0f, 4.5f, 10.0f }, 0.65f, -0.35f };
        VeinCamera built_cam;
        assert(vein_build_fly_camera(&built_cam, &vcfg.initial_camera, &fly_src, 1280u, 720u, 1.5f, 12.25f) == 0);
        assert(fabsf(built_cam.time_sec - 12.25f) < 1e-6f);
        assert(fabsf(built_cam.wind_strength - 0.65f) < 1e-6f);
        assert(fabsf(built_cam.ground_y - (-2.5f)) < 1e-6f);
        assert(fabsf(built_cam.proj_params[0] - (1.73205081f * 720.0f / 1280.0f)) < 1e-5f);
        assert(fabsf(built_cam.proj_params[1] - 1.73205081f) < 1e-6f);
        assert(fabsf(built_cam.proj_params[2] - 0.25f) < 1e-6f);
        assert(fabsf(built_cam.camera_pos_and_lod_scale[3] - (0.5f * 720.0f * 1.73205081f / 1.5f)) < 1e-4f);

        // Round-trip vein_fly_camera_init recovers exact position, yaw, pitch.
        VeinFlyCamera fly_rt;
        vein_fly_camera_init(&fly_rt, &built_cam);
        assert(fabsf(fly_rt.position[0] - fly_src.position[0]) < 1e-5f);
        assert(fabsf(fly_rt.position[1] - fly_src.position[1]) < 1e-5f);
        assert(fabsf(fly_rt.position[2] - fly_src.position[2]) < 1e-5f);
        assert(fabsf(fly_rt.yaw - fly_src.yaw) < 1e-5f);
        assert(fabsf(fly_rt.pitch - fly_src.pitch) < 1e-5f);

        // Verify infinite Reverse-Z projection depth ordering (near -> 1.0, far -> near/d) and frustum planes.
        const float fwd_x = -built_cam.view[2];
        const float fwd_y = -built_cam.view[6];
        const float fwd_z = -built_cam.view[10];
        const float p_near[4] = {
            fly_src.position[0] + fwd_x * 0.25f,
            fly_src.position[1] + fwd_y * 0.25f,
            fly_src.position[2] + fwd_z * 0.25f,
            1.0f,
        };
        const float p_mid[4] = {
            fly_src.position[0] + fwd_x * 10.0f,
            fly_src.position[1] + fwd_y * 10.0f,
            fly_src.position[2] + fwd_z * 10.0f,
            1.0f,
        };
        float clip_near[4], clip_mid[4];
        mul_mat4_vec4(built_cam.view_proj, p_near, clip_near);
        mul_mat4_vec4(built_cam.view_proj, p_mid, clip_mid);
        assert(fabsf(clip_near[2] / clip_near[3] - 1.0f) < 1e-5f);
        assert(fabsf(clip_mid[2] / clip_mid[3] - (0.25f / 10.0f)) < 1e-5f);
        assert(fabsf(clip_mid[0] / clip_mid[3]) < 1e-5f && fabsf(clip_mid[1] / clip_mid[3]) < 1e-5f);

        // First 5 frustum planes are unit-normalized and accept p_mid; 6th (infinite far) is exact 0.
        for (uint32_t pl = 0u; pl < 5u; ++pl) {
            const float *fpl = &built_cam.frustum_planes[pl * 4u];
            const float nlen = sqrtf(fpl[0] * fpl[0] + fpl[1] * fpl[1] + fpl[2] * fpl[2]);
            assert(fabsf(nlen - 1.0f) < 1e-5f);
            const float dist = fpl[0] * p_mid[0] + fpl[1] * p_mid[1] + fpl[2] * p_mid[2] + fpl[3];
            assert(dist > 0.0f);
        }
        for (uint32_t k = 20u; k < 24u; ++k) {
            assert(built_cam.frustum_planes[k] == 0.0f);
        }

        // Aspect ratio change updates proj_params[0] and LOD scale.
        VeinCamera sq_cam;
        assert(vein_build_fly_camera(&sq_cam, &vcfg.initial_camera, &fly_src, 800u, 800u, 2.0f, 1.0f) == 0);
        assert(fabsf(sq_cam.proj_params[0] - 1.73205081f) < 1e-5f);
        assert(fabsf(sq_cam.camera_pos_and_lod_scale[3] - (0.5f * 800.0f * 1.73205081f / 2.0f)) < 1e-4f);
        assert(vein_build_fly_camera(&sq_cam, &vcfg.initial_camera, &fly_src, 0u, 800u, 1.5f, 0.0f) == -1);
        assert(vein_build_fly_camera(&sq_cam, &vcfg.initial_camera, &fly_src, 800u, 800u, 0.0f, 0.0f) == -1);
        assert(vein_build_fly_camera(&sq_cam, &vcfg.initial_camera, &fly_src, VEIN_VIEWER_MAX_DIM + 1u, 800u, 1.5f, 0.0f) == -1);
        assert(vein_build_fly_camera(&sq_cam, &vcfg.initial_camera, &fly_src, 800u, 800u, FLT_MIN, 0.0f) == -1);

        // Fly-camera step: dt-independent mouse look, ±89° pitch clamp, yaw wrap into [-pi, pi], diagonal normalization, dt clamp.
        VeinFlyCamera step_cam = { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f };
        vein_fly_camera_step(&step_cam, 1.0f, 0.0f, 0.0f, 100.0f, -100000.0f, 10.0f, 0.0025f, 0.0f);
        assert(fabsf(step_cam.yaw - 0.25f) < 1e-6f);
        assert(fabsf(step_cam.pitch - VEIN_FLY_MAX_PITCH_RAD) < 1e-6f);
        assert(step_cam.position[0] == 0.0f && step_cam.position[1] == 0.0f && step_cam.position[2] == 0.0f);

        vein_fly_camera_step(&step_cam, 0.0f, 0.0f, 0.0f, 0.0f, 200000.0f, 10.0f, 0.0025f, 0.0f);
        assert(fabsf(step_cam.pitch + VEIN_FLY_MAX_PITCH_RAD) < 1e-6f);

        // Long fly session yaw wraps cleanly into [-pi, pi] in both positive and negative directions.
        VeinFlyCamera wrap_cam = { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f };
        vein_fly_camera_step(&wrap_cam, 0.0f, 0.0f, 0.0f, 20000.0f * VEIN_FLY_PI_F + 0.5f, 0.0f, 10.0f, 1.0f, 0.0f);
        assert(wrap_cam.yaw >= -VEIN_FLY_PI_F && wrap_cam.yaw <= VEIN_FLY_PI_F);
        assert(fabsf(wrap_cam.yaw - 0.5f) < 1e-3f);
        vein_fly_camera_step(&wrap_cam, 0.0f, 0.0f, 0.0f, -20000.0f * VEIN_FLY_PI_F - 1.25f, 0.0f, 10.0f, 1.0f, 0.0f);
        assert(wrap_cam.yaw >= -VEIN_FLY_PI_F && wrap_cam.yaw <= VEIN_FLY_PI_F);
        assert(fabsf(wrap_cam.yaw + 0.75f) < 1e-3f);

        // Diagonal W+D movement at yaw=0, pitch=0 must move exact speed*dt (normalized), not sqrt(2)*speed*dt.
        VeinFlyCamera diag_cam = { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f };
        vein_fly_camera_step(&diag_cam, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0025f, 0.04f);
        const float diag_dist = sqrtf(
            diag_cam.position[0] * diag_cam.position[0] +
            diag_cam.position[1] * diag_cam.position[1] +
            diag_cam.position[2] * diag_cam.position[2]);
        assert(fabsf(diag_dist - 0.4f) < 1e-5f);
        assert(diag_cam.position[0] > 0.0f && diag_cam.position[2] < 0.0f);

        // Lag-spike dt=2.0s clamps to 0.05s => max step 10.0 * 0.05 = 0.5m.
        VeinFlyCamera clamp_cam = { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f };
        vein_fly_camera_step(&clamp_cam, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 10.0f, 0.0025f, 2.0f);
        assert(fabsf(clamp_cam.position[1] - 0.5f) < 1e-6f);

        // Viewer FFI null guards and headless Linux -3 contract.
        assert(vein_gpu_run_interactive_viewer(NULL, NULL, NULL) == -1);
        assert(vein_gpu_run_interactive_viewer(NULL, NULL, &vcfg) == -1);
#ifndef __APPLE__
        int dummy_dev_tok = 0;
        int dummy_scene_tok = 0;
        assert(vein_gpu_run_interactive_viewer(
            (VeinGpuDevice *)&dummy_dev_tok, (const VeinGpuScene *)&dummy_scene_tok, &bad_cfg) == -1);
        assert(vein_gpu_run_interactive_viewer(
            (VeinGpuDevice *)&dummy_dev_tok, (const VeinGpuScene *)&dummy_scene_tok, &vcfg) == -3);
#endif
    }

    // M19 atmospheric mood presets, uniform packing, and TAA history reset tests.
    {
        assert(VEIN_MOOD_GOLDEN == 0u);
        assert(VEIN_MOOD_OVERCAST == 1u);
        assert(VEIN_MOOD_NOON == 2u);
        assert(VEIN_MOOD_DUSK == 3u);
        assert(vein_sanitize_mood(VEIN_MOOD_GOLDEN) == VEIN_MOOD_GOLDEN);
        assert(vein_sanitize_mood(VEIN_MOOD_OVERCAST) == VEIN_MOOD_OVERCAST);
        assert(vein_sanitize_mood(VEIN_MOOD_NOON) == VEIN_MOOD_NOON);
        assert(vein_sanitize_mood(VEIN_MOOD_DUSK) == VEIN_MOOD_DUSK);
        assert(vein_sanitize_mood(4u) == VEIN_MOOD_GOLDEN);
        assert(vein_sanitize_mood(99u) == VEIN_MOOD_GOLDEN);
        assert(strcmp(vein_mood_name(VEIN_MOOD_GOLDEN), "Golden") == 0);
        assert(strcmp(vein_mood_name(VEIN_MOOD_OVERCAST), "Overcast") == 0);
        assert(strcmp(vein_mood_name(VEIN_MOOD_NOON), "Noon") == 0);
        assert(strcmp(vein_mood_name(VEIN_MOOD_DUSK), "Dusk") == 0);
        assert(strcmp(vein_mood_name(42u), "Golden") == 0);

        VeinCamera mood_cam;
        memset(&mood_cam, 0, sizeof(mood_cam));
        mood_cam.view[0] = 1.0f;
        mood_cam.view[5] = 1.0f;
        mood_cam.view[10] = 1.0f;
        mood_cam.view[15] = 1.0f;
        mood_cam.camera_pos_and_lod_scale[0] = 3.5f;
        mood_cam.camera_pos_and_lod_scale[1] = 2.25f;
        mood_cam.camera_pos_and_lod_scale[2] = -7.5f;
        mood_cam.camera_pos_and_lod_scale[3] = 512.0f;
        mood_cam.proj_params[0] = 1.0f;
        mood_cam.proj_params[1] = 1.7320508f;
        mood_cam.proj_params[2] = 0.25f;
        mood_cam.enable_hiz = 1u;
        mood_cam.time_sec = 9.75f;
        mood_cam.wind_dir[0] = 0.6f;
        mood_cam.wind_dir[1] = 0.0f;
        mood_cam.wind_dir[2] = 0.8f;
        mood_cam.ground_y = -3.25f;

        const float exp_intensity[4] = { 3.20f, 0.00f, 4.20f, 2.15f };
        const float exp_sky[4][4] = {
            { 0.35f,  0.56f,  0.88f,  0.28f },
            { 0.54f,  0.65f,  0.70f,  0.43f },
            { 0.40f,  0.62f,  0.96f,  0.24f },
            { 0.105f, 0.165f, 0.345f, 0.22f },
        };
        const float exp_fog[4][3] = {
            { 0.22f,  0.30f,  0.42f  },
            { 0.36f,  0.46f,  0.49f  },
            { 0.30f,  0.42f,  0.58f  },
            { 0.105f, 0.145f, 0.285f },
        };
        const float exp_wind[4] = { 0.65f, 0.32f, 0.50f, 0.24f };
        const float exp_fog_density[4] = { 0.008f, 0.015f, 0.0045f, 0.011f };
        const float exp_fog_albedo[4] = { 0.85f, 0.92f, 0.82f, 0.88f };

        for (uint32_t m = 0u; m < 4u; ++m) {
            VeinCamera c = mood_cam;
            vein_apply_forest_mood(&c, m);
            assert(c.mood == m);
            const float slen = sqrtf(
                c.sun_dir_and_intensity[0] * c.sun_dir_and_intensity[0] +
                c.sun_dir_and_intensity[1] * c.sun_dir_and_intensity[1] +
                c.sun_dir_and_intensity[2] * c.sun_dir_and_intensity[2]);
            assert(fabsf(slen - 1.0f) < 1e-5f);
            assert(fabsf(c.sun_dir_and_intensity[3] - exp_intensity[m]) < 1e-6f);
            for (uint32_t k = 0u; k < 4u; ++k) {
                assert(fabsf(c.sky_color_and_ambient[k] - exp_sky[m][k]) < 1e-6f);
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                assert(fabsf(c.fog_color[k] - exp_fog[m][k]) < 1e-6f);
            }
            assert(fabsf(c.wind_strength - exp_wind[m]) < 1e-6f);
            // Preserves camera geometry/transform/timing/Hi-Z/wind_dir/ground_y fields.
            assert(c.camera_pos_and_lod_scale[0] == 3.5f && c.camera_pos_and_lod_scale[3] == 512.0f);
            assert(c.enable_hiz == 1u && c.time_sec == 9.75f && c.ground_y == -3.25f);
            assert(c.wind_dir[0] == 0.6f && c.wind_dir[2] == 0.8f);

            // Shade uniform preserves Overcast intensity == 0.0f.
            VeinShadeUniforms su;
            vein_fill_shade_uniforms(&su, &c, 640u, 360u, VEIN_DEBUG_SHADED);
            assert(fabsf(su.sun_dir_and_intensity[3] - exp_intensity[m]) < 1e-6f);

            // M9 uniforms pack mood in control[0] top 2 bits and per-mood fog density/albedo.
            VeinM9Uniforms m9;
            vein_fill_m9_uniforms(&m9, &c, 123u, 1u, 1u, 0u);
            assert((m9.control[0] >> 30u) == m);
            assert((m9.control[0] & 0x3FFFFFFFu) == 123u);
            assert(fabsf(m9.fog_params[2] - exp_fog_density[m]) < 1e-6f);
            assert(fabsf(m9.fog_params[3] - exp_fog_albedo[m]) < 1e-6f);

            // TAA flag packer encodes reset (bit 0), bloom (bit 1), mood (bits 2..3).
            assert(vein_pack_taa_flags(0u, 0u, m) == (m << 2u));
            assert(vein_pack_taa_flags(1u, 0u, m) == (1u | (m << 2u)));
            assert(vein_pack_taa_flags(0u, 1u, m) == (2u | (m << 2u)));
            assert(vein_pack_taa_flags(1u, 1u, m) == (3u | (m << 2u)));
        }

        // Invalid mood sanitizes to Golden across apply_forest_mood, fill_m9_uniforms, and pack_taa_flags.
        VeinCamera invalid_mood_cam = mood_cam;
        vein_apply_forest_mood(&invalid_mood_cam, 77u);
        assert(invalid_mood_cam.mood == VEIN_MOOD_GOLDEN);
        assert(fabsf(invalid_mood_cam.sun_dir_and_intensity[3] - 3.20f) < 1e-6f);
        invalid_mood_cam.mood = 77u;
        VeinM9Uniforms m9_inv;
        vein_fill_m9_uniforms(&m9_inv, &invalid_mood_cam, 0xFFFFFFFFu, 1u, 1u, 0u);
        assert((m9_inv.control[0] >> 30u) == VEIN_MOOD_GOLDEN);
        assert((m9_inv.control[0] & 0x3FFFFFFFu) == 0x3FFFFFFFu);
        assert(vein_pack_taa_flags(1u, 1u, 77u) == 3u);

        // Overcast with zeroed sun_dir still yields 0.0f intensity in vein_fill_shade_uniforms.
        VeinCamera zero_sun_overcast = mood_cam;
        zero_sun_overcast.mood = VEIN_MOOD_OVERCAST;
        VeinShadeUniforms su_overcast;
        vein_fill_shade_uniforms(&su_overcast, &zero_sun_overcast, 640u, 360u, VEIN_DEBUG_SHADED);
        assert(su_overcast.sun_dir_and_intensity[3] == 0.0f);

        // Mood change alone triggers vein_taa_should_reset even with identical camera pose & sun_dir.
        VeinTaaHistoryState mood_hist;
        memset(&mood_hist, 0, sizeof(mood_hist));
        const int dummy_mood_scene = 1;
        const float zero_j[2] = { 0.0f, 0.0f };
        VeinCamera hist_cam = mood_cam;
        vein_apply_forest_mood(&hist_cam, VEIN_MOOD_GOLDEN);
        vein_taa_history_commit(&mood_hist, hist_cam.view_proj, &hist_cam, &dummy_mood_scene, zero_j, 0u, 1u);
        assert(vein_taa_should_reset(&mood_hist, &hist_cam, &dummy_mood_scene, 0u) == 0u);
        hist_cam.mood = VEIN_MOOD_OVERCAST;
        assert(vein_taa_should_reset(&mood_hist, &hist_cam, &dummy_mood_scene, 0u) == 1u);
        vein_taa_history_commit(&mood_hist, hist_cam.view_proj, &hist_cam, &dummy_mood_scene, zero_j, 0u, 1u);
        assert(mood_hist.frame_index == 1u);
        assert(vein_taa_should_reset(&mood_hist, &hist_cam, &dummy_mood_scene, 0u) == 0u);

        // Mood-aware no-TAA fallback conversion parity tests (EV bias, photographic grade, endpoints, debug passthrough).
        assert(fabsf(vein_mood_ev_bias(VEIN_MOOD_GOLDEN) - 0.0f) < 1e-6f);
        assert(fabsf(vein_mood_ev_bias(VEIN_MOOD_OVERCAST) - (-0.15f)) < 1e-6f);
        assert(fabsf(vein_mood_ev_bias(VEIN_MOOD_NOON) - (-0.10f)) < 1e-6f);
        assert(fabsf(vein_mood_ev_bias(VEIN_MOOD_DUSK) - (-0.75f)) < 1e-6f);
        assert(fabsf(vein_mood_ev_bias(99u) - 0.0f) < 1e-6f);

        // 2x2 tile: (0,0)=black, (1,0)=mid-HDR (0.25), (0,1)=white/bright HDR (16.0), (1,1)=debug passthrough (a=0).
        const uint16_t mood_hdr[4 * 4] = {
            vein_f32_to_f16(0.0f),  vein_f32_to_f16(0.0f),  vein_f32_to_f16(0.0f),  vein_f32_to_f16(1.0f),
            vein_f32_to_f16(0.25f), vein_f32_to_f16(0.25f), vein_f32_to_f16(0.25f), vein_f32_to_f16(1.0f),
            vein_f32_to_f16(16.0f), vein_f32_to_f16(16.0f), vein_f32_to_f16(16.0f), vein_f32_to_f16(1.0f),
            vein_f32_to_f16(0.2f),  vein_f32_to_f16(0.5f),  vein_f32_to_f16(0.8f),  vein_f32_to_f16(0.0f),
        };
        float mid_luma[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t m = 0u; m < 4u; ++m) {
            uint8_t out_m[4 * 4];
            memset(out_m, 0, sizeof(out_m));
            vein_convert_hdr16f_to_agx_rgba8_mood(mood_hdr, out_m, 2u, 2u, m);

            // Black endpoint stays 0, alpha 255.
            assert(out_m[0] == 0u && out_m[1] == 0u && out_m[2] == 0u && out_m[3] == 255u);
            // Mid-HDR pixel produces valid mid-range output with alpha 255.
            assert(out_m[4] > 40u && out_m[4] < 220u && out_m[7] == 255u);
            mid_luma[m] = 0.2126f * (float)out_m[4] + 0.7152f * (float)out_m[5] + 0.0722f * (float)out_m[6];
            // Bright highlight rolls off cleanly near white (>= 240) and strictly brighter than mid-HDR.
            assert(out_m[8] >= 240u && out_m[9] >= 240u && out_m[10] >= 235u && out_m[11] == 255u);
            assert(out_m[8] > out_m[4] && out_m[9] > out_m[5] && out_m[10] > out_m[6]);
            // Debug passthrough (a < 0.5) bypasses exposure, AgX, grade, sRGB, and dither verbatim.
            assert(abs((int)out_m[12] - 51) <= 1);
            assert(abs((int)out_m[13] - 128) <= 1);
            assert(abs((int)out_m[14] - 204) <= 1);
            assert(out_m[15] == 255u);

            // Direct photographic grade check: finite outputs in [0, 1], black & white endpoints preserved.
            float gr = 0.0f, gg = 0.0f, gb = 0.0f;
            vein_apply_photographic_grade_rgb(&gr, &gg, &gb, m);
            assert(gr == 0.0f && gg == 0.0f && gb == 0.0f);
            gr = 1.0f; gg = 1.0f; gb = 1.0f;
            vein_apply_photographic_grade_rgb(&gr, &gg, &gb, m);
            assert(isfinite(gr) && isfinite(gg) && isfinite(gb));
            assert(fabsf(gr - 1.0f) < 1e-4f && fabsf(gg - 1.0f) < 1e-4f && fabsf(gb - 1.0f) < 1e-4f);
            gr = 0.85f; gg = 0.12f; gb = 0.05f;
            vein_apply_photographic_grade_rgb(&gr, &gg, &gb, m);
            assert(isfinite(gr) && isfinite(gg) && isfinite(gb));
            assert(gr >= 0.0f && gr <= 1.0f && gg >= 0.0f && gg <= 1.0f && gb >= 0.0f && gb <= 1.0f);
        }
        // Identical mid-HDR input obeys Dusk < Overcast < Golden luminance ordering.
        assert(mid_luma[VEIN_MOOD_DUSK] < mid_luma[VEIN_MOOD_OVERCAST]);
        assert(mid_luma[VEIN_MOOD_OVERCAST] < mid_luma[VEIN_MOOD_GOLDEN]);
    }

    // Null-guard API safety (no physical GPU required).
    VeinDeviceCaps caps;
    memset(&caps, 0, sizeof(caps));
    VeinShaderBundleDesc bundle;
    memset(&bundle, 0, sizeof(bundle));
    VeinSceneUploadDesc upload;
    memset(&upload, 0, sizeof(upload));
    VeinCamera cam;
    memset(&cam, 0, sizeof(cam));
    VeinFrameTimings timings;
    memset(&timings, 0, sizeof(timings));
    uint8_t px[16] = {0};

    vein_gpu_destroy(NULL);
    vein_gpu_destroy_scene(NULL, NULL);
    assert(vein_gpu_query_caps(NULL, NULL) != 0);
    assert(vein_gpu_query_caps(NULL, &caps) != 0);
    assert(vein_gpu_load_shaders(NULL, NULL) != 0);
    assert(vein_gpu_load_shaders(NULL, &bundle) != 0);
    assert(vein_gpu_upload_scene(NULL, NULL) == NULL);
    assert(vein_gpu_upload_scene(NULL, &upload) == NULL);
    assert(vein_gpu_render_headless(NULL, NULL, NULL, 0u, 0u, 0u, NULL, NULL) != 0);
    assert(vein_gpu_render_headless(NULL, NULL, &cam, 2u, 2u, VEIN_DEBUG_SHADED, px, &timings) != 0);

#ifdef __APPLE__
    // Live Metal 3 device-caps & optional 2-frame 15-shader render smoke check on macOS.
    const char *req_live_env = getenv("VEIN_REQUIRE_LIVE_METAL");
    const int require_live_metal = (req_live_env != NULL && strcmp(req_live_env, "1") == 0);
    VeinDeviceCaps live_caps;
    memset(&live_caps, 0, sizeof(live_caps));
    VeinGpuDevice *live_dev = vein_gpu_create(&live_caps);
    if (live_dev) {
        assert(live_caps.backend == VEIN_BACKEND_METAL3);
        assert(live_caps.reverse_z == 1u);
        assert(live_caps.subgroup_width == 32u);
        VeinDeviceCaps queried_caps;
        assert(vein_gpu_query_caps(live_dev, &queried_caps) == 0);
        assert(memcmp(&live_caps, &queried_caps, sizeof(live_caps)) == 0);
        printf("Live Metal 3 device verified: %s (mesh=%u, maxVerts=%u, maxTris=%u)\n",
               live_caps.device_name, live_caps.supports_mesh_shaders,
               live_caps.max_mesh_verts, live_caps.max_mesh_tris);

        if (live_caps.supports_mesh_shaders == 0u || argc <= 1 || argv[1][0] == '\0') {
            vein_gpu_destroy(live_dev);
            if (require_live_metal) {
                fprintf(stderr, "ERROR: VEIN_REQUIRE_LIVE_METAL=1 requires Metal 3 mesh shaders and compiled shaders\n");
                return 1;
            }
        } else {
            const char *shader_dir = argv[1];
            VeinShaderBundleDesc smoke_bundle;
            memset(&smoke_bundle, 0, sizeof(smoke_bundle));
            smoke_bundle.cull_clusters       = load_shader_file(shader_dir, "cull_clusters");
            smoke_bundle.vis_mesh            = load_shader_file(shader_dir, "vis_mesh");
            smoke_bundle.vis_frag            = load_shader_file(shader_dir, "vis_frag");
            smoke_bundle.hiz_reduce          = load_shader_file(shader_dir, "hiz_reduce");
            smoke_bundle.shade_visibility    = load_shader_file(shader_dir, "shade_visibility");
            smoke_bundle.synth_pbr_compute   = load_shader_file(shader_dir, "synth_pbr_compute");
            smoke_bundle.shadow_mesh         = load_shader_file(shader_dir, "shadow_mesh");
            smoke_bundle.scatter_groundcover = load_shader_file(shader_dir, "scatter_groundcover");
            smoke_bundle.taa_resolve         = load_shader_file(shader_dir, "taa_resolve");
            smoke_bundle.voxel_gi_inject     = load_shader_file(shader_dir, "voxel_gi_inject");
            smoke_bundle.voxel_gi_smooth     = load_shader_file(shader_dir, "voxel_gi_smooth");
            smoke_bundle.froxel_scatter      = load_shader_file(shader_dir, "froxel_scatter");
            smoke_bundle.froxel_accumulate   = load_shader_file(shader_dir, "froxel_accumulate");
            smoke_bundle.bloom_downsample    = load_shader_file(shader_dir, "bloom_downsample");
            smoke_bundle.bloom_upsample      = load_shader_file(shader_dir, "bloom_upsample");

            assert(vein_gpu_load_shaders(live_dev, &smoke_bundle) == 0);

            // Exercise custom PBR texture upload API with 8x8x6 mipmapped arrays.
            uint8_t custom_albedo[8u * 8u * VEIN_PBR_LAYER_COUNT * 4u];
            uint8_t custom_normal[8u * 8u * VEIN_PBR_LAYER_COUNT * 4u];
            for (size_t i = 0; i < sizeof(custom_albedo); i += 4u) {
                custom_albedo[i + 0u] = 140u;
                custom_albedo[i + 1u] = 136u;
                custom_albedo[i + 2u] = 128u;
                custom_albedo[i + 3u] = 255u;
                custom_normal[i + 0u] = 128u;
                custom_normal[i + 1u] = 128u;
                custom_normal[i + 2u] = 160u;
                custom_normal[i + 3u] = 128u;
            }
            assert(vein_gpu_upload_pbr_textures(
                live_dev, 8u, 8u, VEIN_PBR_LAYER_COUNT, custom_albedo, custom_normal) == 0);

            VeinInstanceGpu smoke_inst = {
                .pos_x = 0.0f, .pos_y = 0.0f, .pos_z = 0.0f, .asset_id = 0u,
                .rot_xy = 0u, .rot_zw = (0x7FFFu << 16u), .material_id = 0u, .flags = 0u,
                .scale_x = 1.0f, .scale_y = 1.0f, .scale_z = 1.0f, .variation_seed = 1u,
            };
            VeinClusterVertex smoke_verts[8] = {
                // Cluster 0: full-viewport occluder quad at z = -5
                { -3.0f, -3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                {  3.0f, -3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                {  3.0f,  3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                { -3.0f,  3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                // Cluster 1: smaller quad directly behind Cluster 0 at z = -15 (occluded on Frame 2 Hi-Z)
                { -0.5f, -0.5f, -15.0f, 0u, 0xFFC0C0C0u, 0u },
                {  0.5f, -0.5f, -15.0f, 0u, 0xFFC0C0C0u, 0u },
                {  0.5f,  0.5f, -15.0f, 0u, 0xFFC0C0C0u, 0u },
                { -0.5f,  0.5f, -15.0f, 0u, 0xFFC0C0C0u, 0u },
            };
            uint32_t smoke_tris[4] = {
                0u | (1u << 8u) | (2u << 16u),
                0u | (2u << 8u) | (3u << 16u),
                0u | (1u << 8u) | (2u << 16u),
                0u | (2u << 8u) | (3u << 16u),
            };
            VeinClusterHeader smoke_cl[2] = {
                {
                    .center_x = 0.0f, .center_y = 0.0f, .center_z = -5.0f, .radius = 4.5f,
                    .normal_cone = 0x7F000000u,
                    .lod_error = 0.0f, .parent_error = 1e6f, .group_id = 0u,
                    .vertex_offset = 0u, .triangle_offset = 0u,
                    .counts = (2u << 16u) | 4u, .generating_group_id = 0u,
                },
                {
                    .center_x = 0.0f, .center_y = 0.0f, .center_z = -15.0f, .radius = 0.8f,
                    .normal_cone = 0x7F000000u,
                    .lod_error = 0.0f, .parent_error = 1e6f, .group_id = 1u,
                    .vertex_offset = 4u, .triangle_offset = 2u,
                    .counts = (2u << 16u) | 4u, .generating_group_id = 0u,
                },
            };
            VeinCullWorkItem smoke_work[2] = { { 0u, 0u }, { 0u, 1u } };
            VeinSceneUploadDesc smoke_scene_desc = {
                .instances = &smoke_inst, .instance_count = 1u,
                .clusters = smoke_cl, .cluster_count = 2u,
                .work_items = smoke_work, .work_item_count = 2u,
                .vertices = smoke_verts, .vertex_count = 8u,
                .triangles = smoke_tris, .triangle_count = 4u,
                .max_visible_clusters = 16u,
            };
            VeinGpuScene *smoke_scene = vein_gpu_upload_scene(live_dev, &smoke_scene_desc);
            assert(smoke_scene != NULL);

            VeinCamera smoke_cam;
            memset(&smoke_cam, 0, sizeof(smoke_cam));
            const float p = 1.73205081f;
            const float near_z = 0.1f;
            const float s = 1.0f / sqrtf(p * p + 1.0f);
            smoke_cam.view[0] = 1.0f; smoke_cam.view[5] = 1.0f;
            smoke_cam.view[10] = 1.0f; smoke_cam.view[15] = 1.0f;
            smoke_cam.view_proj[0] = p;
            smoke_cam.view_proj[5] = p;
            smoke_cam.view_proj[11] = -1.0f;
            smoke_cam.view_proj[14] = near_z;
            // 6 inward-facing unit frustum planes.
            const float fp[24] = {
                 p * s, 0.0f,  -s,    0.0f,
                -p * s, 0.0f,  -s,    0.0f,
                 0.0f,  p * s, -s,    0.0f,
                 0.0f, -p * s, -s,    0.0f,
                 0.0f,  0.0f,  -1.0f, -near_z,
                 0.0f,  0.0f,   1.0f,  1000.0f,
            };
            memcpy(smoke_cam.frustum_planes, fp, sizeof(fp));
            smoke_cam.camera_pos_and_lod_scale[3] = 64.0f;
            smoke_cam.proj_params[0] = p;
            smoke_cam.proj_params[1] = p;
            smoke_cam.proj_params[2] = near_z;
            smoke_cam.sun_dir_and_intensity[0] = 0.45f;
            smoke_cam.sun_dir_and_intensity[1] = 0.80f;
            smoke_cam.sun_dir_and_intensity[2] = 0.39f;
            smoke_cam.sun_dir_and_intensity[3] = 2.2f;
            smoke_cam.sky_color_and_ambient[0] = 0.35f;
            smoke_cam.sky_color_and_ambient[1] = 0.55f;
            smoke_cam.sky_color_and_ambient[2] = 0.85f;
            smoke_cam.sky_color_and_ambient[3] = 0.25f;
            smoke_cam.enable_hiz = 1u;

            const uint32_t sw = 64u, sh = 64u;
            uint8_t *rgba = (uint8_t *)calloc((size_t)sw * (size_t)sh * 4u, 1u);
            assert(rgba != NULL);
            VeinFrameTimings t1, t2;
            memset(&t1, 0, sizeof(t1));
            memset(&t2, 0, sizeof(t2));

            // Frame 1: enable_hiz=1 builds Hi-Z pyramid (cull_use_hiz=0); both clusters visible.
            assert(vein_gpu_render_headless(live_dev, smoke_scene, &smoke_cam, sw, sh, VEIN_DEBUG_SHADED, rgba, &t1) == 0);
            uint64_t rgb_sum1 = 0u;
            for (uint32_t i = 0u; i < sw * sh * 4u; i += 4u) {
                rgb_sum1 += (uint64_t)rgba[i] + (uint64_t)rgba[i + 1u] + (uint64_t)rgba[i + 2u];
            }
            assert(rgb_sum1 > 0u);
            assert(t1.visible_clusters == 2u);
            assert(t1.total_gpu_ns > 0u);
            if (t1.cull_gpu_ns > 0u) {
                assert(t1.hiz_gpu_ns > 0u && t1.csm_gpu_ns > 0u);
            }

            // Frame 2: enable_hiz=1 culls rear cluster against frame 1 Hi-Z pyramid + TAA history + CSM cascades.
            memset(rgba, 0, (size_t)sw * (size_t)sh * 4u);
            assert(vein_gpu_render_headless(live_dev, smoke_scene, &smoke_cam, sw, sh, VEIN_DEBUG_SHADED, rgba, &t2) == 0);
            uint64_t rgb_sum2 = 0u;
            for (uint32_t i = 0u; i < sw * sh * 4u; i += 4u) {
                rgb_sum2 += (uint64_t)rgba[i] + (uint64_t)rgba[i + 1u] + (uint64_t)rgba[i + 2u];
            }
            assert(rgb_sum2 > 0u);
            assert(t2.visible_clusters >= 1u && t2.visible_clusters < t1.visible_clusters);
            assert(t2.total_gpu_ns > 0u);
            if (t2.cull_gpu_ns > 0u) {
                assert(t2.hiz_gpu_ns > 0u && t2.csm_gpu_ns > 0u);
            }

            printf("Live Metal 3 2-frame 15-shader smoke test passed "
                   "(f1: vis=%u hiz=%lluns csm=%lluns total=%lluns; "
                   "f2: vis=%u hiz=%lluns csm=%lluns total=%lluns)\n",
                   t1.visible_clusters, (unsigned long long)t1.hiz_gpu_ns,
                   (unsigned long long)t1.csm_gpu_ns, (unsigned long long)t1.total_gpu_ns,
                   t2.visible_clusters, (unsigned long long)t2.hiz_gpu_ns,
                   (unsigned long long)t2.csm_gpu_ns, (unsigned long long)t2.total_gpu_ns);

            // 2D Indirect Mesh Grid & Geometry Coverage Regression Suite (VEIN_DEBUG_DEPTH: sky=0, geometry>8).
            {
                VeinCamera grid_cam = smoke_cam;
                grid_cam.enable_hiz = 0u;

                VeinInstanceGpu grid_insts[2] = {
                    // Instance 0: visible at origin
                    smoke_inst,
                    // Instance 1: behind camera (+Z), frustum-culled
                    {
                        .pos_x = 0.0f, .pos_y = 0.0f, .pos_z = 50.0f, .asset_id = 1u,
                        .rot_xy = 0u, .rot_zw = (0x7FFFu << 16u), .material_id = 0u, .flags = 0u,
                        .scale_x = 1.0f, .scale_y = 1.0f, .scale_z = 1.0f, .variation_seed = 2u,
                    },
                };
                VeinClusterVertex grid_verts[7] = {
                    // Cluster 0: full-viewport center quad at z = -5
                    { -3.0f, -3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                    {  3.0f, -3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                    {  3.0f,  3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                    { -3.0f,  3.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                    // Cluster 1: zero-area degenerate micro-cluster at z = -5 (survives cull, rasterizes 0 px)
                    {  0.0f,  0.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                    {  0.0f,  0.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                    {  0.0f,  0.0f, -5.0f, 0u, 0xFFC0C0C0u, 0u },
                };
                uint32_t grid_tris[3] = {
                    0u | (1u << 8u) | (2u << 16u),
                    0u | (2u << 8u) | (3u << 16u),
                    0u | (1u << 8u) | (2u << 16u),
                };
                VeinClusterHeader grid_cl[2] = {
                    {
                        .center_x = 0.0f, .center_y = 0.0f, .center_z = -5.0f, .radius = 4.5f,
                        .normal_cone = 0x7F000000u,
                        .lod_error = 0.0f, .parent_error = 1e6f, .group_id = 0u,
                        .vertex_offset = 0u, .triangle_offset = 0u,
                        .counts = (2u << 16u) | 4u, .generating_group_id = 0u,
                    },
                    {
                        .center_x = 0.0f, .center_y = 0.0f, .center_z = -5.0f, .radius = 0.5f,
                        .normal_cone = 0x7F000000u,
                        .lod_error = 0.0f, .parent_error = 1e6f, .group_id = 1u,
                        .vertex_offset = 4u, .triangle_offset = 2u,
                        .counts = (1u << 16u) | 3u, .generating_group_id = 0u,
                    },
                };

                const uint32_t pixel_count = sw * sh;
                const uint32_t center_off = ((sh / 2u) * sw + (sw / 2u)) * 4u;

                // Case 0: 0 survivors (frustum-culled instance) -> visible_clusters == 0, covered == 0.
                {
                    VeinCullWorkItem w0[1] = { { 1u, 0u } };
                    VeinSceneUploadDesc d0 = {
                        .instances = grid_insts, .instance_count = 2u,
                        .clusters = grid_cl, .cluster_count = 2u,
                        .work_items = w0, .work_item_count = 1u,
                        .vertices = grid_verts, .vertex_count = 7u,
                        .triangles = grid_tris, .triangle_count = 3u,
                        .max_visible_clusters = 16u,
                    };
                    VeinGpuScene *sc = vein_gpu_upload_scene(live_dev, &d0);
                    assert(sc != NULL);
                    VeinFrameTimings tg;
                    memset(&tg, 0, sizeof(tg));
                    memset(rgba, 0, (size_t)pixel_count * 4u);
                    assert(vein_gpu_render_headless(live_dev, sc, &grid_cam, sw, sh, VEIN_DEBUG_DEPTH, rgba, &tg) == 0);
                    uint32_t covered = 0u;
                    for (uint32_t i = 0u; i < pixel_count; ++i) {
                        if (rgba[i * 4u] > 8u) {
                            ++covered;
                        }
                    }
                    assert(tg.visible_clusters == 0u);
                    assert(covered == 0u);
                    vein_gpu_destroy_scene(live_dev, sc);
                }

                // Case 1: Deterministic wave-order-independent later-row (gid.y > 0) tiled coverage proof.
                // 2,048 non-overlapping quads (64 cols x 32 rows) tile x,y in [-3.0, 3.0] at z = -5.0.
                // Row 0 (1,024 clusters) can cover at most ~54% of viewport pixels regardless of wave order;
                // > 90% coverage mathematically proves gid.y == 1 rasterized geometry.
                {
                    const uint32_t tile_cols = 64u;
                    const uint32_t tile_rows = 32u;
                    const uint32_t tile_count = tile_cols * tile_rows;
                    VeinClusterVertex *tile_verts =
                        (VeinClusterVertex *)malloc((size_t)tile_count * 4u * sizeof(VeinClusterVertex));
                    uint32_t *tile_tris =
                        (uint32_t *)malloc((size_t)tile_count * 2u * sizeof(uint32_t));
                    VeinClusterHeader *tile_cl =
                        (VeinClusterHeader *)calloc((size_t)tile_count, sizeof(VeinClusterHeader));
                    VeinCullWorkItem *tile_work =
                        (VeinCullWorkItem *)malloc((size_t)tile_count * sizeof(VeinCullWorkItem));
                    assert(tile_verts != NULL && tile_tris != NULL && tile_cl != NULL && tile_work != NULL);

                    for (uint32_t r = 0u; r < tile_rows; ++r) {
                        const float y0 = -3.0f + 6.0f * (float)r / (float)tile_rows;
                        const float y1 = -3.0f + 6.0f * (float)(r + 1u) / (float)tile_rows;
                        for (uint32_t c = 0u; c < tile_cols; ++c) {
                            const float x0 = -3.0f + 6.0f * (float)c / (float)tile_cols;
                            const float x1 = -3.0f + 6.0f * (float)(c + 1u) / (float)tile_cols;
                            const uint32_t idx = r * tile_cols + c;
                            const uint32_t vbase = idx * 4u;
                            const uint32_t tbase = idx * 2u;

                            tile_verts[vbase + 0u] = (VeinClusterVertex){ x0, y0, -5.0f, 0u, 0xFFC0C0C0u, 0u };
                            tile_verts[vbase + 1u] = (VeinClusterVertex){ x1, y0, -5.0f, 0u, 0xFFC0C0C0u, 0u };
                            tile_verts[vbase + 2u] = (VeinClusterVertex){ x1, y1, -5.0f, 0u, 0xFFC0C0C0u, 0u };
                            tile_verts[vbase + 3u] = (VeinClusterVertex){ x0, y1, -5.0f, 0u, 0xFFC0C0C0u, 0u };

                            tile_tris[tbase + 0u] = 0u | (1u << 8u) | (2u << 16u);
                            tile_tris[tbase + 1u] = 0u | (2u << 8u) | (3u << 16u);

                            tile_cl[idx].center_x = 0.5f * (x0 + x1);
                            tile_cl[idx].center_y = 0.5f * (y0 + y1);
                            tile_cl[idx].center_z = -5.0f;
                            tile_cl[idx].radius = 0.2f;
                            tile_cl[idx].normal_cone = 0x7F000000u;
                            tile_cl[idx].lod_error = 0.0f;
                            tile_cl[idx].parent_error = 1e6f;
                            tile_cl[idx].group_id = idx;
                            tile_cl[idx].vertex_offset = vbase;
                            tile_cl[idx].triangle_offset = tbase;
                            tile_cl[idx].counts = (2u << 16u) | 4u;
                            tile_cl[idx].generating_group_id = 0u;

                            tile_work[idx].instance_index = 0u;
                            tile_work[idx].cluster_index = idx;
                        }
                    }

                    VeinSceneUploadDesc dt = {
                        .instances = grid_insts, .instance_count = 2u,
                        .clusters = tile_cl, .cluster_count = tile_count,
                        .work_items = tile_work, .work_item_count = tile_count,
                        .vertices = tile_verts, .vertex_count = tile_count * 4u,
                        .triangles = tile_tris, .triangle_count = tile_count * 2u,
                        .max_visible_clusters = tile_count,
                    };
                    VeinGpuScene *sc = vein_gpu_upload_scene(live_dev, &dt);
                    free(tile_verts);
                    free(tile_tris);
                    free(tile_cl);
                    free(tile_work);
                    assert(sc != NULL);

                    VeinFrameTimings tg;
                    memset(&tg, 0, sizeof(tg));
                    memset(rgba, 0, (size_t)pixel_count * 4u);
                    assert(vein_gpu_render_headless(live_dev, sc, &grid_cam, sw, sh, VEIN_DEBUG_DEPTH, rgba, &tg) == 0);
                    uint32_t covered = 0u;
                    for (uint32_t i = 0u; i < pixel_count; ++i) {
                        if (rgba[i * 4u] > 8u) {
                            ++covered;
                        }
                    }
                    assert(tg.visible_clusters == tile_count);
                    assert(covered > (pixel_count * 90u) / 100u);
                    vein_gpu_destroy_scene(live_dev, sc);
                }

                // Case 2: Deterministic stale-entry gRawCounter[0] trailing-slot guard test.
                // Frame 1 fills all 2,048 visibleOut slots with live full-viewport quads (cl 0).
                // Frame 2 LOD-culls all 2,048 quads while 1,025 degenerates (cl 1) survive -> 1024x2 grid
                // with stale live quads still sitting in visibleOut[1025..2047]. covered == 0 proves
                // trailing row-1 threads check gRawCounter[0] and exit early.
                {
                    VeinClusterHeader stale_cl[2] = {
                        {
                            .center_x = 0.0f, .center_y = 0.0f, .center_z = -5.0f, .radius = 4.5f,
                            .normal_cone = 0x7F000000u,
                            .lod_error = 0.0f, .parent_error = 0.002f, .group_id = 0u,
                            .vertex_offset = 0u, .triangle_offset = 0u,
                            .counts = (2u << 16u) | 4u, .generating_group_id = 0u,
                        },
                        {
                            .center_x = 0.0f, .center_y = 0.0f, .center_z = -5.0f, .radius = 0.5f,
                            .normal_cone = 0x7F000000u,
                            .lod_error = 0.002f, .parent_error = FLT_MAX, .group_id = 1u,
                            .vertex_offset = 4u, .triangle_offset = 2u,
                            .counts = (1u << 16u) | 3u, .generating_group_id = 0u,
                        },
                    };
                    const uint32_t quad_n = 2048u;
                    const uint32_t degen_n = 1025u;
                    const uint32_t total_w = quad_n + degen_n;
                    VeinCullWorkItem *w = (VeinCullWorkItem *)malloc((size_t)total_w * sizeof(VeinCullWorkItem));
                    assert(w != NULL);
                    for (uint32_t i = 0u; i < quad_n; ++i) {
                        w[i].instance_index = 0u;
                        w[i].cluster_index = 0u;
                    }
                    for (uint32_t i = 0u; i < degen_n; ++i) {
                        w[quad_n + i].instance_index = 0u;
                        w[quad_n + i].cluster_index = 1u;
                    }

                    VeinSceneUploadDesc ds = {
                        .instances = grid_insts, .instance_count = 2u,
                        .clusters = stale_cl, .cluster_count = 2u,
                        .work_items = w, .work_item_count = total_w,
                        .vertices = grid_verts, .vertex_count = 7u,
                        .triangles = grid_tris, .triangle_count = 3u,
                        .max_visible_clusters = quad_n,
                    };
                    VeinGpuScene *sc = vein_gpu_upload_scene(live_dev, &ds);
                    free(w);
                    assert(sc != NULL);

                    VeinCamera stale_cam = grid_cam;
                    // Frame 1: instPos == camPos -> distToCam = 0.1, lod_scale = 100000 -> threshold = 0.1 / 1e5 = 1e-6 < 0.002 (cl0 survives, cl1 culled).
                    stale_cam.camera_pos_and_lod_scale[3] = 100000.0f;
                    VeinFrameTimings tf1;
                    memset(&tf1, 0, sizeof(tf1));
                    memset(rgba, 0, (size_t)pixel_count * 4u);
                    assert(vein_gpu_render_headless(live_dev, sc, &stale_cam, sw, sh, VEIN_DEBUG_DEPTH, rgba, &tf1) == 0);
                    uint32_t cov1 = 0u;
                    for (uint32_t i = 0u; i < pixel_count; ++i) {
                        if (rgba[i * 4u] > 8u) {
                            ++cov1;
                        }
                    }
                    assert(tf1.visible_clusters == quad_n);
                    assert(cov1 > (pixel_count * 90u) / 100u);

                    // Frame 2: instPos == camPos -> distToCam = 0.1, lod_scale = 1.0 -> threshold = 0.1 / 1.0 = 0.1 >= 0.002 (cl0 culled, cl1 survives).
                    stale_cam.camera_pos_and_lod_scale[3] = 1.0f;
                    VeinFrameTimings tf2;
                    memset(&tf2, 0, sizeof(tf2));
                    memset(rgba, 0, (size_t)pixel_count * 4u);
                    assert(vein_gpu_render_headless(live_dev, sc, &stale_cam, sw, sh, VEIN_DEBUG_DEPTH, rgba, &tf2) == 0);
                    uint32_t cov2 = 0u;
                    for (uint32_t i = 0u; i < pixel_count; ++i) {
                        if (rgba[i * 4u] > 8u) {
                            ++cov2;
                        }
                    }
                    assert(tf2.visible_clusters == degen_n);
                    assert(cov2 == 0u);
                    vein_gpu_destroy_scene(live_dev, sc);
                }

                // Cases 3 & 4: 65,537 (1024x65) and 262,144 (1024x256) survivors.
                const uint32_t grid_counts[2] = { 65537u, 262144u };
                for (uint32_t ci = 0u; ci < 2u; ++ci) {
                    const uint32_t n = grid_counts[ci];
                    VeinCullWorkItem *w = (VeinCullWorkItem *)malloc((size_t)n * sizeof(VeinCullWorkItem));
                    assert(w != NULL);
                    for (uint32_t i = 0u; i + 1u < n; ++i) {
                        w[i].instance_index = 0u;
                        w[i].cluster_index = 1u;
                    }
                    w[n - 1u].instance_index = 0u;
                    w[n - 1u].cluster_index = 0u;

                    VeinSceneUploadDesc dn = {
                        .instances = grid_insts, .instance_count = 2u,
                        .clusters = grid_cl, .cluster_count = 2u,
                        .work_items = w, .work_item_count = n,
                        .vertices = grid_verts, .vertex_count = 7u,
                        .triangles = grid_tris, .triangle_count = 3u,
                        .max_visible_clusters = n,
                    };
                    VeinGpuScene *sc = vein_gpu_upload_scene(live_dev, &dn);
                    free(w);
                    assert(sc != NULL);

                    VeinFrameTimings tg;
                    memset(&tg, 0, sizeof(tg));
                    memset(rgba, 0, (size_t)pixel_count * 4u);
                    assert(vein_gpu_render_headless(live_dev, sc, &grid_cam, sw, sh, VEIN_DEBUG_DEPTH, rgba, &tg) == 0);
                    uint32_t covered = 0u;
                    for (uint32_t i = 0u; i < pixel_count; ++i) {
                        if (rgba[i * 4u] > 8u) {
                            ++covered;
                        }
                    }
                    assert(tg.visible_clusters == n);
                    assert(covered > pixel_count / 4u);
                    assert(rgba[center_off] > 8u);
                    vein_gpu_destroy_scene(live_dev, sc);
                }

                // Case 5: Overflow clamp (2,048 survivors with max_visible_clusters = 1,500).
                {
                    const uint32_t n = 2048u;
                    const uint32_t cap = 1500u;
                    VeinCullWorkItem *w = (VeinCullWorkItem *)malloc((size_t)n * sizeof(VeinCullWorkItem));
                    assert(w != NULL);
                    for (uint32_t i = 0u; i < n; ++i) {
                        w[i].instance_index = 0u;
                        // > (n - cap) center quads guarantee coverage regardless of GPU wave order.
                        w[i].cluster_index = (i < 600u) ? 0u : 1u;
                    }
                    VeinSceneUploadDesc dc = {
                        .instances = grid_insts, .instance_count = 2u,
                        .clusters = grid_cl, .cluster_count = 2u,
                        .work_items = w, .work_item_count = n,
                        .vertices = grid_verts, .vertex_count = 7u,
                        .triangles = grid_tris, .triangle_count = 3u,
                        .max_visible_clusters = cap,
                    };
                    VeinGpuScene *sc = vein_gpu_upload_scene(live_dev, &dc);
                    free(w);
                    assert(sc != NULL);

                    VeinFrameTimings tg;
                    memset(&tg, 0, sizeof(tg));
                    memset(rgba, 0, (size_t)pixel_count * 4u);
                    assert(vein_gpu_render_headless(live_dev, sc, &grid_cam, sw, sh, VEIN_DEBUG_DEPTH, rgba, &tg) == 0);
                    uint32_t covered = 0u;
                    for (uint32_t i = 0u; i < pixel_count; ++i) {
                        if (rgba[i * 4u] > 8u) {
                            ++covered;
                        }
                    }
                    assert(tg.visible_clusters == cap);
                    assert(covered > pixel_count / 4u);
                    vein_gpu_destroy_scene(live_dev, sc);
                }

                printf("Live Metal 3 2D indirect mesh grid regression suite passed "
                       "(0, tiled-2048 gid.y>0, stale-slot 2048->1025, 65537, 262144, overflow-clamp 2048->1500)\n");
            }

            free(rgba);
            vein_gpu_destroy_scene(live_dev, smoke_scene);
            free((void *)smoke_bundle.cull_clusters.data);
            free((void *)smoke_bundle.vis_mesh.data);
            free((void *)smoke_bundle.vis_frag.data);
            free((void *)smoke_bundle.hiz_reduce.data);
            free((void *)smoke_bundle.shade_visibility.data);
            free((void *)smoke_bundle.synth_pbr_compute.data);
            free((void *)smoke_bundle.shadow_mesh.data);
            free((void *)smoke_bundle.scatter_groundcover.data);
            free((void *)smoke_bundle.taa_resolve.data);
            free((void *)smoke_bundle.voxel_gi_inject.data);
            free((void *)smoke_bundle.voxel_gi_smooth.data);
            free((void *)smoke_bundle.froxel_scatter.data);
            free((void *)smoke_bundle.froxel_accumulate.data);
            free((void *)smoke_bundle.bloom_downsample.data);
            free((void *)smoke_bundle.bloom_upsample.data);
            vein_gpu_destroy(live_dev);
        }
    } else {
        if (require_live_metal) {
            fprintf(stderr, "ERROR: VEIN_REQUIRE_LIVE_METAL=1 failed: no Metal hardware device present\n");
            return 1;
        }
        printf("No Metal hardware device present; skipped live Metal caps check.\n");
    }
#endif

    printf("Vein C23 GPU ABI, CSM, TAA/Halton, M9, FP16->AgX & null-guard harness passed "
           "(CullUniforms=%zuB ViewUniforms=%zuB HiZUniforms=%zuB SynthPbrUniforms=%zuB "
           "ShadeUniforms=%zuB ScatterUniforms=%zuB TaaUniforms=%zuB M9Uniforms=%zuB "
           "BloomUniforms=%zuB ShaderBundleDesc=%zuB Camera=%zuB Timings=%zuB)\n",
           sizeof(VeinCullUniforms), sizeof(VeinViewUniforms), sizeof(VeinHiZUniforms),
           sizeof(VeinSynthPbrUniforms), sizeof(VeinShadeUniforms),
           sizeof(VeinScatterUniforms), sizeof(VeinTaaUniforms), sizeof(VeinM9Uniforms),
           sizeof(VeinBloomUniforms), sizeof(VeinShaderBundleDesc),
           sizeof(VeinCamera), sizeof(VeinFrameTimings));
    return 0;
}
EOF

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  echo "Compiling Metal 3 backend (vein_metal.m)..."
  clang -std=c23 -fobjc-arc -Wall -Wextra -Werror -c "$ROOT/vein_metal.m" -o "$OUT/vein_metal.o"
  clang -std=c23 -Wall -Wextra -Werror -I"$ROOT" "$OUT/abi_harness.c" "$OUT/vein_metal.o" \
    -framework Metal -framework Foundation -framework AppKit -framework QuartzCore -lm -o "$OUT/abi_harness"
  REPO_ROOT="$(cd "$ROOT/../.." && pwd)"
  if command -v slangc >/dev/null 2>&1 && [ -x "$REPO_ROOT/shaders/compile-shaders.sh" ]; then
    echo "Compiling 15 Metal 3 shaders for live 2-frame smoke test..."
    "$REPO_ROOT/shaders/compile-shaders.sh" "$OUT/shaders" metal
    "$OUT/abi_harness" "$OUT/shaders/metal"
  elif [ "${VEIN_REQUIRE_LIVE_METAL:-0}" = "1" ]; then
    echo "ERROR: VEIN_REQUIRE_LIVE_METAL=1 requires slangc and shaders/compile-shaders.sh" >&2
    exit 1
  else
    "$OUT/abi_harness"
  fi
  echo "Metal 3 backend + C23 ABI verification passed."
else
  echo "Compiling Vulkan 1.3 backend (vein_vulkan.c)..."
  clang -std=c23 -Wall -Wextra -Werror -c "$ROOT/vein_vulkan.c" -o "$OUT/vein_vulkan.o"
  clang -std=c23 -Wall -Wextra -Werror -I"$ROOT" "$OUT/abi_harness.c" "$OUT/vein_vulkan.o" \
    -lvulkan -lm -o "$OUT/abi_harness"
  "$OUT/abi_harness"
  echo "Vulkan 1.3 backend + C23 ABI verification passed."
fi
