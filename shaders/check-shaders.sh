#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

compile_pair() {
  local src="$1"
  local entry="$2"
  local stage="$3"
  local tag="$4"

  slangc "$ROOT/$src" -I "$ROOT" \
    -entry "$entry" -stage "$stage" \
    -target spirv -emit-spirv-directly -fvk-use-entrypoint-name \
    -reflection-json "$OUT/${tag}.spv.reflect.json" \
    -o "$OUT/${tag}.spv"

  slangc "$ROOT/$src" -I "$ROOT" \
    -entry "$entry" -stage "$stage" \
    -target metal \
    -reflection-json "$OUT/${tag}.metal.reflect.json" \
    -o "$OUT/${tag}.metal"
}

echo "Compiling all Vein Slang shaders -> Vulkan 1.3 SPIR-V + Metal 3 MSL..."
compile_pair "hiz_reduce.slang" "hizReduceMinMain" "compute" "hiz"
compile_pair "cull_clusters.slang" "cullClustersMain" "compute" "cull"
compile_pair "vis_meshlet.slang" "visMeshletMain" "mesh" "vis_mesh"
compile_pair "vis_meshlet.slang" "visFragmentMain" "fragment" "vis_frag"
compile_pair "vox_raymarch.slang" "voxRaymarchMain" "compute" "vox"
compile_pair "shade_visibility.slang" "shadeVisibilityMain" "compute" "shade"

# Verify reflection strides & offsets match pkg/core/gpu_layout.blood on BOTH SPIR-V and Metal 3.
python3 - "$OUT/cull.spv.reflect.json" "$OUT/cull.metal.reflect.json" "$OUT/vox.spv.reflect.json" "$OUT/vox.metal.reflect.json" <<'PY'
import json, sys

expected_cull = {
    "gInstances": (48, {
        "posX": 0, "posY": 4, "posZ": 8, "assetId": 12,
        "rotXY": 16, "rotZW": 20, "materialId": 24, "flags": 28,
        "scaleX": 32, "scaleY": 36, "scaleZ": 40, "variationSeed": 44,
    }),
    "gClusters": (48, {
        "centerX": 0, "centerY": 4, "centerZ": 8, "radius": 12,
        "normalCone": 16, "lodError": 20, "parentError": 24, "groupId": 28,
        "vertexOffset": 32, "triangleOffset": 36, "counts": 40, "generatingGroupId": 44,
    }),
    "gVisibleOut": (8, {"instanceIndex": 0, "clusterIndex": 4}),
    "gMeshDispatchArgs": (12, {"x": 0, "y": 4, "z": 8}),
    "gIndexedFallbackArgs": (20, {
        "indexCount": 0, "instanceCount": 4, "firstIndex": 8,
        "vertexOffset": 12, "firstInstance": 16,
    }),
}

expected_vox = {
    "gBricks": (32, {
        "occupancyLo": 0, "occupancyHi": 4, "attributeOffset": 8, "flags": 12,
        "originX": 16, "originY": 20, "originZ": 24, "voxelSize": 28,
    }),
}

def verify(path, expected):
    doc = json.load(open(path))
    found = {}
    for p in doc.get("parameters", []):
        name = p.get("name")
        if name in expected:
            rt = p["type"]["resultType"]
            size = rt["sizes"][0]["value"]
            fields = {f["name"]: f["binding"]["offset"] for f in rt["fields"]}
            want_size, want_fields = expected[name]
            assert size == want_size, f"{path} {name}: size {size} != {want_size}"
            assert fields == want_fields, f"{path} {name}: offsets {fields} != {want_fields}"
            found[name] = size
    assert set(found.keys()) == set(expected.keys()), f"{path}: missing {set(expected) - set(found)}"
    print(f"ABI reflection verified ({path.split('/')[-1]}):", found)

verify(sys.argv[1], expected_cull)
verify(sys.argv[2], expected_cull)
verify(sys.argv[3], expected_vox)
verify(sys.argv[4], expected_vox)
PY

echo "All 6 Slang entrypoints compiled cleanly to Vulkan 1.3 SPIR-V and Metal 3 MSL."
