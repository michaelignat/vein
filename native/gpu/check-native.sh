#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

cat > "$OUT/abi_harness.c" <<'EOF'
#include "vein_gpu_common.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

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
    assert(offsetof(VeinCullUniforms, pad0) == 220u);

    assert(sizeof(VeinViewUniforms) == 112u);
    assert(offsetof(VeinViewUniforms, visible_cluster_count) == 64u);
    assert(offsetof(VeinViewUniforms, wind_dir_and_strength) == 80u);
    assert(offsetof(VeinViewUniforms, time_sec) == 96u);

    assert(sizeof(VeinHiZUniforms) == 16u);
    assert(offsetof(VeinHiZUniforms, dst_height) == 12u);

    assert(sizeof(VeinShadeUniforms) == 160u);
    assert(offsetof(VeinShadeUniforms, view_proj) == 0u);
    assert(offsetof(VeinShadeUniforms, sun_dir_and_intensity) == 64u);
    assert(offsetof(VeinShadeUniforms, sky_color_and_ambient) == 80u);
    assert(offsetof(VeinShadeUniforms, camera_pos_and_time) == 96u);
    assert(offsetof(VeinShadeUniforms, wind_dir_and_strength) == 112u);
    assert(offsetof(VeinShadeUniforms, fog_color_and_ground_y) == 128u);
    assert(offsetof(VeinShadeUniforms, screen_width) == 144u);
    assert(offsetof(VeinShadeUniforms, debug_view) == 152u);
    assert(offsetof(VeinShadeUniforms, near_plane) == 156u);

    assert(sizeof(VeinCamera) == 336u);
    assert(offsetof(VeinCamera, time_sec) == 292u);
    assert(offsetof(VeinCamera, wind_dir) == 304u);
    assert(offsetof(VeinCamera, fog_color) == 320u);
    assert(sizeof(VeinFrameTimings) == 40u);

    // Verify uniform helper defaults & wind synchronization between view and shade passes.
    VeinCamera default_cam;
    memset(&default_cam, 0, sizeof(default_cam));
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
    default_cam.proj_params[2] = 0.25f;
    vein_fill_shade_uniforms(&shade_u, &default_cam, 640u, 360u, VEIN_DEBUG_VERTEX_AO);
    assert(shade_u.near_plane == 0.25f);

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

    printf("Vein C23 GPU ABI & null-guard harness passed "
           "(CullUniforms=%zuB ViewUniforms=%zuB HiZUniforms=%zuB ShadeUniforms=%zuB Camera=%zuB Timings=%zuB)\n",
           sizeof(VeinCullUniforms), sizeof(VeinViewUniforms), sizeof(VeinHiZUniforms),
           sizeof(VeinShadeUniforms), sizeof(VeinCamera), sizeof(VeinFrameTimings));
    return 0;
}
EOF

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  echo "Compiling Metal 3 backend (vein_metal.m)..."
  clang -std=c23 -fobjc-arc -Wall -Wextra -Werror -c "$ROOT/vein_metal.m" -o "$OUT/vein_metal.o"
  clang -std=c23 -Wall -Wextra -Werror -I"$ROOT" "$OUT/abi_harness.c" "$OUT/vein_metal.o" \
    -framework Metal -framework Foundation -o "$OUT/abi_harness"
  "$OUT/abi_harness"
  echo "Metal 3 backend + C23 ABI verification passed."
else
  echo "Compiling Vulkan 1.3 backend (vein_vulkan.c)..."
  clang -std=c23 -Wall -Wextra -Werror -c "$ROOT/vein_vulkan.c" -o "$OUT/vein_vulkan.o"
  clang -std=c23 -Wall -Wextra -Werror -I"$ROOT" "$OUT/abi_harness.c" "$OUT/vein_vulkan.o" \
    -lvulkan -o "$OUT/abi_harness"
  "$OUT/abi_harness"
  echo "Vulkan 1.3 backend + C23 ABI verification passed."
fi
