#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 <out_dir> [metal|spirv|both]" >&2
  exit 1
fi

OUT_DIR="$1"
TARGET="${2:-both}"
case "$TARGET" in
  metal|spirv|both) ;;
  *)
    echo "Invalid target '$TARGET' (expected metal, spirv, or both)" >&2
    exit 1
    ;;
esac

ROOT="$(cd "$(dirname "$0")" && pwd)"

if [ "$TARGET" = "metal" ] || [ "$TARGET" = "both" ]; then
  mkdir -p "$OUT_DIR/metal"
fi
if [ "$TARGET" = "spirv" ] || [ "$TARGET" = "both" ]; then
  mkdir -p "$OUT_DIR/spirv"
fi

compile_shader() {
  local name="$1"
  local src="$2"
  local entry="$3"
  local stage="$4"

  if [ "$TARGET" = "spirv" ] || [ "$TARGET" = "both" ]; then
    slangc "$ROOT/$src" -I "$ROOT" \
      -warnings-as-errors all \
      -entry "$entry" -stage "$stage" \
      -target spirv -emit-spirv-directly -fvk-use-entrypoint-name \
      -o "$OUT_DIR/spirv/${name}.spv"
  fi

  if [ "$TARGET" = "metal" ] || [ "$TARGET" = "both" ]; then
    slangc "$ROOT/$src" -I "$ROOT" \
      -warnings-as-errors all \
      -entry "$entry" -stage "$stage" \
      -target metal \
      -o "$OUT_DIR/metal/${name}.metal"
  fi
}

compile_shader "cull_clusters"       "cull_clusters.slang"       "cullClustersMain"       "compute"
compile_shader "vis_mesh"            "vis_meshlet.slang"         "visMeshletMain"         "mesh"
compile_shader "vis_frag"            "vis_meshlet.slang"         "visFragmentMain"        "fragment"
compile_shader "hiz_reduce"          "hiz_reduce.slang"          "hizReduceMinMain"       "compute"
compile_shader "shade_visibility"    "shade_visibility.slang"    "shadeVisibilityMain"    "compute"
compile_shader "synth_pbr_compute"   "synth_pbr_textures.slang"  "synthPbrMain"           "compute"
compile_shader "shadow_mesh"         "shadow_meshlet.slang"      "shadowMeshletMain"      "mesh"
compile_shader "scatter_groundcover" "scatter_groundcover.slang" "scatterGroundcoverMain" "compute"
compile_shader "taa_resolve"         "taa_resolve.slang"         "taaResolveMain"         "compute"
compile_shader "voxel_gi_inject"     "voxel_gi.slang"            "voxelGiInjectMain"      "compute"
compile_shader "voxel_gi_smooth"     "voxel_gi.slang"            "voxelGiSmoothMain"      "compute"
compile_shader "froxel_scatter"      "volumetric_fog.slang"      "froxelScatterMain"      "compute"
compile_shader "froxel_accumulate"   "volumetric_fog.slang"      "froxelAccumulateMain"   "compute"
compile_shader "bloom_downsample"    "post_bloom.slang"          "bloomDownsampleMain"    "compute"
compile_shader "bloom_upsample"      "post_bloom.slang"          "bloomUpsampleMain"      "compute"
