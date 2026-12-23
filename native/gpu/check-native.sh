#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

cat > "$OUT/abi_harness.c" <<'EOF'
#include "vein_gpu_common.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void mul_mat4_vec4(const float m[16], const float v[4], float out[4]) {
    for (int r = 0; r < 4; ++r) {
        out[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
    }
}

int main(void) {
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

    assert(sizeof(VeinCamera) == 336u);
    assert(offsetof(VeinCamera, time_sec) == 292u);
    assert(offsetof(VeinCamera, wind_dir) == 304u);
    assert(offsetof(VeinCamera, fog_color) == 320u);
    assert(sizeof(VeinFrameTimings) == 40u);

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

    // Fallback neutral PBR texel check (linear modulation * 0.5 => 128/255).
    uint8_t fb_albedo[VEIN_PBR_LAYER_COUNT][4];
    uint8_t fb_normal[VEIN_PBR_LAYER_COUNT][4];
    vein_fill_fallback_pbr_texels(fb_albedo, fb_normal);
    for (uint32_t i = 0u; i < VEIN_PBR_LAYER_COUNT; ++i) {
        assert(fb_albedo[i][0] == 128u && fb_albedo[i][1] == 128u &&
               fb_albedo[i][2] == 128u && fb_albedo[i][3] == 255u);
        assert(fb_normal[i][0] == 128u && fb_normal[i][1] == 128u && fb_normal[i][3] == 128u);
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
    // Out-of-bounds work item instance / cluster indices
    val_work[0].instance_index = 1u;
    assert(vein_validate_scene_upload(&val_desc) != 0);
    val_work[0].instance_index = 0u;
    val_work[0].cluster_index = 1u;
    assert(vein_validate_scene_upload(&val_desc) != 0);

    // Shared common helper checks (25-bit vis cap + HW mesh dispatch cap + work-item expansion).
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
    // Live Metal 3 device-caps smoke check when Metal hardware is present on macOS.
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
        vein_gpu_destroy(live_dev);
    } else {
        printf("No Metal hardware device present; skipped live Metal caps check.\n");
    }
#endif

    printf("Vein C23 GPU ABI, CSM & null-guard harness passed "
           "(CullUniforms=%zuB ViewUniforms=%zuB HiZUniforms=%zuB SynthPbrUniforms=%zuB "
           "ShadeUniforms=%zuB Camera=%zuB Timings=%zuB)\n",
           sizeof(VeinCullUniforms), sizeof(VeinViewUniforms), sizeof(VeinHiZUniforms),
           sizeof(VeinSynthPbrUniforms), sizeof(VeinShadeUniforms),
           sizeof(VeinCamera), sizeof(VeinFrameTimings));
    return 0;
}
EOF

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  echo "Compiling Metal 3 backend (vein_metal.m)..."
  clang -std=c23 -fobjc-arc -Wall -Wextra -Werror -c "$ROOT/vein_metal.m" -o "$OUT/vein_metal.o"
  clang -std=c23 -Wall -Wextra -Werror -I"$ROOT" "$OUT/abi_harness.c" "$OUT/vein_metal.o" \
    -framework Metal -framework Foundation -lm -o "$OUT/abi_harness"
  "$OUT/abi_harness"
  echo "Metal 3 backend + C23 ABI verification passed."
else
  echo "Compiling Vulkan 1.3 backend (vein_vulkan.c)..."
  clang -std=c23 -Wall -Wextra -Werror -c "$ROOT/vein_vulkan.c" -o "$OUT/vein_vulkan.o"
  clang -std=c23 -Wall -Wextra -Werror -I"$ROOT" "$OUT/abi_harness.c" "$OUT/vein_vulkan.o" \
    -lvulkan -lm -o "$OUT/abi_harness"
  "$OUT/abi_harness"
  echo "Vulkan 1.3 backend + C23 ABI verification passed."
fi
