#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

echo "Compiling cull_clusters.slang -> Vulkan 1.3 SPIR-V + Metal 3 MSL..."
slangc "$ROOT/cull_clusters.slang" -I "$ROOT" \
  -entry cullClustersMain -stage compute \
  -target spirv -emit-spirv-directly -fvk-use-entrypoint-name \
  -reflection-json "$OUT/cull.reflect.json" \
  -o "$OUT/cull.spv"

slangc "$ROOT/cull_clusters.slang" -I "$ROOT" \
  -entry cullClustersMain -stage compute \
  -target metal \
  -reflection-json "$OUT/cull.metal.reflect.json" \
  -o "$OUT/cull.metal"

echo "Compiling vis_meshlet.slang -> Vulkan 1.3 SPIR-V (Mesh+Frag) + Metal 3 MSL (Mesh+Frag)..."
slangc "$ROOT/vis_meshlet.slang" -I "$ROOT" \
  -entry visMeshletMain -stage mesh \
  -target spirv -emit-spirv-directly -fvk-use-entrypoint-name \
  -o "$OUT/vis_mesh.spv"

slangc "$ROOT/vis_meshlet.slang" -I "$ROOT" \
  -entry visFragmentMain -stage fragment \
  -target spirv -emit-spirv-directly -fvk-use-entrypoint-name \
  -o "$OUT/vis_frag.spv"

slangc "$ROOT/vis_meshlet.slang" -I "$ROOT" \
  -entry visMeshletMain -stage mesh \
  -target metal \
  -o "$OUT/vis_mesh.metal"

slangc "$ROOT/vis_meshlet.slang" -I "$ROOT" \
  -entry visFragmentMain -stage fragment \
  -target metal \
  -o "$OUT/vis_frag.metal"

# Verify reflection strides match pkg/core/gpu_layout.blood ABI on BOTH SPIR-V and Metal 3.
python3 - "$OUT/cull.reflect.json" "$OUT/cull.metal.reflect.json" <<'PY'
import json, sys

expected = {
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
}

for path in sys.argv[1:]:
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
PY

echo "All Slang shaders compiled cleanly to Vulkan 1.3 SPIR-V and Metal 3 MSL."
