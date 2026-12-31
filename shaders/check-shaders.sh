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
    -warnings-as-errors all \
    -entry "$entry" -stage "$stage" \
    -target spirv -emit-spirv-directly -fvk-use-entrypoint-name \
    -reflection-json "$OUT/${tag}.spv.reflect.json" \
    -o "$OUT/${tag}.spv"

  slangc "$ROOT/$src" -I "$ROOT" \
    -warnings-as-errors all \
    -entry "$entry" -stage "$stage" \
    -target metal \
    -reflection-json "$OUT/${tag}.metal.reflect.json" \
    -o "$OUT/${tag}.metal"
}

echo "Compiling all 16 Vein Slang shaders -> Vulkan 1.3 SPIR-V + Metal 3 MSL..."
compile_pair "hiz_reduce.slang" "hizReduceMinMain" "compute" "hiz"
compile_pair "cull_clusters.slang" "cullClustersMain" "compute" "cull"
compile_pair "vis_meshlet.slang" "visMeshletMain" "mesh" "vis_mesh"
compile_pair "vis_meshlet.slang" "visFragmentMain" "fragment" "vis_frag"
compile_pair "shadow_meshlet.slang" "shadowMeshletMain" "mesh" "shadow_mesh"
compile_pair "synth_pbr_textures.slang" "synthPbrMain" "compute" "synth_pbr"
compile_pair "vox_raymarch.slang" "voxRaymarchMain" "compute" "vox"
compile_pair "shade_visibility.slang" "shadeVisibilityMain" "compute" "shade"
compile_pair "scatter_groundcover.slang" "scatterGroundcoverMain" "compute" "scatter"
compile_pair "taa_resolve.slang" "taaResolveMain" "compute" "taa"
compile_pair "voxel_gi.slang" "voxelGiInjectMain" "compute" "voxel_gi_inject"
compile_pair "voxel_gi.slang" "voxelGiSmoothMain" "compute" "voxel_gi_smooth"
compile_pair "volumetric_fog.slang" "froxelScatterMain" "compute" "froxel_scatter"
compile_pair "volumetric_fog.slang" "froxelAccumulateMain" "compute" "froxel_accumulate"
compile_pair "post_bloom.slang" "bloomDownsampleMain" "compute" "bloom_downsample"
compile_pair "post_bloom.slang" "bloomUpsampleMain" "compute" "bloom_upsample"

# Verify reflection strides, uniform layouts, matrix layout, SPIR-V capabilities, and exact SPIR-V + Metal 3 binding slots.
python3 - "$OUT" <<'PY'
import json, os, struct, sys

out = sys.argv[1]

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

expected_vertices = {
    "gVertices": (24, {
        "px": 0, "py": 4, "pz": 8,
        "packedNormal": 12, "tintAO": 16, "materialWind": 20,
    }),
}

expected_vox = {
    "gBricks": (32, {
        "occupancyLo": 0, "occupancyHi": 4, "attributeOffset": 8, "flags": 12,
        "originX": 16, "originY": 20, "originZ": 24, "voxelSize": 28,
    }),
    "gVoxelAttrs": (8, {
        "albedoExtinction": 0, "packedNormal": 4,
    }),
}

expected_scatter = {
    "gInstancesOut": expected_cull["gInstances"],
    "gWorkOut": (8, {"instanceIndex": 0, "clusterIndex": 4}),
    "gCullDispatchArgs": (12, {"x": 0, "y": 4, "z": 8}),
}

expected_voxel_gi = {
    "gBricks": expected_vox["gBricks"],
}

expected_uniforms = [
    ("hiz", "uHiZ", 16, {
        "srcWidth": 0, "srcHeight": 4, "dstWidth": 8, "dstHeight": 12,
    }),
    ("cull", "uCull", 224, {
        "view": 0, "frustumPlanes": 64, "cameraPosAndLodScale": 160, "projParams": 176,
        "workItemCount": 192, "maxVisibleClusters": 196, "hizWidth": 200, "hizHeight": 204,
        "hizMipCount": 208, "enableHiZ": 212, "emitIndexedFallback": 216, "disableNormalCone": 220,
    }),
    ("vis_mesh", "uView", 112, {
        "viewProj": 0, "visibleClusterCount": 64, "visPad0": 68, "visPad1": 72, "visPad2": 76,
        "windDirAndStrength": 80, "timeSec": 96, "pad0": 100, "pad1": 104, "pad2": 108,
    }),
    ("shadow_mesh", "uView", 112, {
        "viewProj": 0, "visibleClusterCount": 64, "visPad0": 68, "visPad1": 72, "visPad2": 76,
        "windDirAndStrength": 80, "timeSec": 96, "pad0": 100, "pad1": 104, "pad2": 108,
    }),
    ("synth_pbr", "uSynth", 16, {
        "texSize": 0, "layerCount": 4, "pad0": 8, "pad1": 12,
    }),
    ("shade", "uShade", 384, {
        "viewProj": 0, "sunDirAndIntensity": 64, "skyColorAndAmbient": 80,
        "cameraPosAndTime": 96, "windDirAndStrength": 112, "fogColorAndGroundY": 128,
        "screenWidth": 144, "screenHeight": 148, "debugView": 152, "nearPlane": 156,
        "lightVP": 160, "cascadeSplits": 352, "cascadeTexelDepthScale": 368,
    }),
    ("shade", "uTaa", 176, {
        "invVP": 0, "prevVP": 64, "jitterUV": 128, "prevWind": 144,
        "prevTimeSec": 160, "width": 164, "height": 168, "reset": 172,
    }),
    ("shade", "uM9", 64, {
        "originSize": 0, "fogParams": 32, "control": 48,
    }),
    ("vox", "uVox", 112, {
        "invViewProj": 0, "cameraPos": 64, "sunDir": 80,
        "screenWidth": 96, "screenHeight": 100, "brickCount": 104, "pad0": 108,
    }),
    ("scatter", "uScatter", 128, {
        "frustumPlanes": 0, "cameraAndCell": 96,
        "instanceBase": 112, "workBase": 116, "capacity": 120, "seed": 124,
    }),
    ("scatter", "uTerrainMeta", 16, {
        "originXZ_invStep_res": 0,
    }),
    ("taa", "uTaa", 176, {
        "invVP": 0, "prevVP": 64, "jitterUV": 128, "prevWind": 144,
        "prevTimeSec": 160, "width": 164, "height": 168, "reset": 172,
    }),
    ("voxel_gi_inject", "uShade", 384, {
        "viewProj": 0, "sunDirAndIntensity": 64, "skyColorAndAmbient": 80,
        "cameraPosAndTime": 96, "windDirAndStrength": 112, "fogColorAndGroundY": 128,
        "screenWidth": 144, "screenHeight": 148, "debugView": 152, "nearPlane": 156,
        "lightVP": 160, "cascadeSplits": 352, "cascadeTexelDepthScale": 368,
    }),
    ("voxel_gi_inject", "uM9", 64, {
        "originSize": 0, "fogParams": 32, "control": 48,
    }),
    ("froxel_scatter", "uShade", 384, {
        "viewProj": 0, "sunDirAndIntensity": 64, "skyColorAndAmbient": 80,
        "cameraPosAndTime": 96, "windDirAndStrength": 112, "fogColorAndGroundY": 128,
        "screenWidth": 144, "screenHeight": 148, "debugView": 152, "nearPlane": 156,
        "lightVP": 160, "cascadeSplits": 352, "cascadeTexelDepthScale": 368,
    }),
    ("froxel_scatter", "uM9", 64, {
        "originSize": 0, "fogParams": 32, "control": 48,
    }),
    ("froxel_scatter", "uTaa", 176, {
        "invVP": 0, "prevVP": 64, "jitterUV": 128, "prevWind": 144,
        "prevTimeSec": 160, "width": 164, "height": 168, "reset": 172,
    }),
    ("froxel_accumulate", "uM9", 64, {
        "originSize": 0, "fogParams": 32, "control": 48,
    }),
    ("froxel_accumulate", "uTaa", 176, {
        "invVP": 0, "prevVP": 64, "jitterUV": 128, "prevWind": 144,
        "prevTimeSec": 160, "width": 164, "height": 168, "reset": 172,
    }),
    ("bloom_downsample", "uBloom", 16, {
        "invSourceSize": 0, "destinationSize": 8,
    }),
    ("bloom_upsample", "uBloom", 16, {
        "invSourceSize": 0, "destinationSize": 8,
    }),
]

# Exact Vulkan SPIR-V descriptor bindings (matching native/gpu/vein_vulkan.c).
expected_spv_bindings = {
    "hiz": {
        "uHiZ": ("descriptorTableSlot", 0),
        "gSrcDepth": ("descriptorTableSlot", 1),
        "gDstDepth": ("descriptorTableSlot", 2),
    },
    "cull": {
        "uCull": ("descriptorTableSlot", 0),
        "gInstances": ("descriptorTableSlot", 1),
        "gClusters": ("descriptorTableSlot", 2),
        "gWorkItems": ("descriptorTableSlot", 3),
        "gHiZ": ("descriptorTableSlot", 4),
        "gVisibleOut": ("descriptorTableSlot", 5),
        "gMeshDispatchArgs": ("descriptorTableSlot", 6),
        "gIndexedFallbackArgs": ("descriptorTableSlot", 7),
        "gRawCounter": ("descriptorTableSlot", 8),
        "gScatterCounters": ("descriptorTableSlot", 9),
    },
    "vis_mesh": {
        "uView": ("descriptorTableSlot", 0),
        "gInstances": ("descriptorTableSlot", 1),
        "gClusters": ("descriptorTableSlot", 2),
        "gVisibleClusters": ("descriptorTableSlot", 3),
        "gVertices": ("descriptorTableSlot", 4),
        "gTriangles": ("descriptorTableSlot", 5),
        "gRawCounter": ("descriptorTableSlot", 6),
    },
    "shadow_mesh": {
        "uView": ("descriptorTableSlot", 0),
        "gInstances": ("descriptorTableSlot", 1),
        "gClusters": ("descriptorTableSlot", 2),
        "gVisibleClusters": ("descriptorTableSlot", 3),
        "gVertices": ("descriptorTableSlot", 4),
        "gTriangles": ("descriptorTableSlot", 5),
        "gRawCounter": ("descriptorTableSlot", 6),
    },
    "synth_pbr": {
        "uSynth": ("descriptorTableSlot", 0),
        "gAlbedoAOOut": ("descriptorTableSlot", 1),
        "gNormalRHOut": ("descriptorTableSlot", 2),
    },
    "shade": {
        "uShade": ("descriptorTableSlot", 0),
        "gVisBuffer": ("descriptorTableSlot", 1),
        "gDepth": ("descriptorTableSlot", 2),
        "gInstances": ("descriptorTableSlot", 3),
        "gClusters": ("descriptorTableSlot", 4),
        "gVisibleClusters": ("descriptorTableSlot", 5),
        "gVertices": ("descriptorTableSlot", 6),
        "gTriangles": ("descriptorTableSlot", 7),
        "gOutHdr": ("descriptorTableSlot", 8),
        "gShadowMap": ("descriptorTableSlot", 9),
        "gShadowCmp": ("descriptorTableSlot", 10),
        "gAlbedoAO": ("descriptorTableSlot", 11),
        "gNormalRH": ("descriptorTableSlot", 12),
        "gMaterialSampler": ("descriptorTableSlot", 13),
        "gMotion": ("descriptorTableSlot", 14),
        "uTaa": ("descriptorTableSlot", 15),
        "gVoxelGiClipmap": ("descriptorTableSlot", 16),
        "gVolumetricFog": ("descriptorTableSlot", 17),
        "gLinearClamp": ("descriptorTableSlot", 18),
        "uM9": ("descriptorTableSlot", 19),
    },
    "vox": {
        "uVox": ("descriptorTableSlot", 0),
        "gBricks": ("descriptorTableSlot", 1),
        "gVoxelAttrs": ("descriptorTableSlot", 2),
        "gDepth": ("descriptorTableSlot", 3),
        "gOutColor": ("descriptorTableSlot", 4),
    },
    "scatter": {
        "uScatter": ("descriptorTableSlot", 0),
        "gTerrainField": ("descriptorTableSlot", 1),
        "gSpecies": ("descriptorTableSlot", 2),
        "gInstancesOut": ("descriptorTableSlot", 3),
        "gWorkOut": ("descriptorTableSlot", 4),
        "gCullDispatchArgs": ("descriptorTableSlot", 5),
        "gCounters": ("descriptorTableSlot", 6),
        "uTerrainMeta": ("descriptorTableSlot", 7),
    },
    "taa": {
        "uTaa": ("descriptorTableSlot", 0),
        "gCurrentHdr": ("descriptorTableSlot", 1),
        "gHistoryHdr": ("descriptorTableSlot", 2),
        "gDepth": ("descriptorTableSlot", 3),
        "gMotion": ("descriptorTableSlot", 4),
        "gLinearClamp": ("descriptorTableSlot", 5),
        "gNextHistoryHdr": ("descriptorTableSlot", 6),
        "gOutDisplay": ("descriptorTableSlot", 7),
        "gPrevDepth": ("descriptorTableSlot", 8),
        "gBloomTex": ("descriptorTableSlot", 9),
    },
    "voxel_gi_inject": {
        "uShade": ("descriptorTableSlot", 0),
        "uM9": ("descriptorTableSlot", 1),
        "gBricks": ("descriptorTableSlot", 2),
        "gVoxelAttrs": ("descriptorTableSlot", 3),
        "gCellBrickLookup": ("descriptorTableSlot", 4),
        "gClipmapOut": ("descriptorTableSlot", 5),
        "gClipmapSrc": ("descriptorTableSlot", 6),
        "gShadowMap": ("descriptorTableSlot", 9),
        "gShadowCmp": ("descriptorTableSlot", 10),
    },
    "voxel_gi_smooth": {
        "uShade": ("descriptorTableSlot", 0),
        "uM9": ("descriptorTableSlot", 1),
        "gBricks": ("descriptorTableSlot", 2),
        "gVoxelAttrs": ("descriptorTableSlot", 3),
        "gCellBrickLookup": ("descriptorTableSlot", 4),
        "gClipmapOut": ("descriptorTableSlot", 5),
        "gClipmapSrc": ("descriptorTableSlot", 6),
        "gShadowMap": ("descriptorTableSlot", 9),
        "gShadowCmp": ("descriptorTableSlot", 10),
    },
    "froxel_scatter": {
        "uShade": ("descriptorTableSlot", 0),
        "uM9": ("descriptorTableSlot", 1),
        "uTaa": ("descriptorTableSlot", 2),
        "gPrevScatter": ("descriptorTableSlot", 3),
        "gScatterOut": ("descriptorTableSlot", 4),
        "gScatterSrc": ("descriptorTableSlot", 5),
        "gIntegratedOut": ("descriptorTableSlot", 6),
        "gLinearClamp": ("descriptorTableSlot", 7),
        "gShadowMap": ("descriptorTableSlot", 9),
        "gShadowCmp": ("descriptorTableSlot", 10),
    },
    "froxel_accumulate": {
        "uShade": ("descriptorTableSlot", 0),
        "uM9": ("descriptorTableSlot", 1),
        "uTaa": ("descriptorTableSlot", 2),
        "gPrevScatter": ("descriptorTableSlot", 3),
        "gScatterOut": ("descriptorTableSlot", 4),
        "gScatterSrc": ("descriptorTableSlot", 5),
        "gIntegratedOut": ("descriptorTableSlot", 6),
        "gLinearClamp": ("descriptorTableSlot", 7),
        "gShadowMap": ("descriptorTableSlot", 9),
        "gShadowCmp": ("descriptorTableSlot", 10),
    },
    "bloom_downsample": {
        "uBloom": ("descriptorTableSlot", 0),
        "gSrcTex": ("descriptorTableSlot", 1),
        "gFinerTex": ("descriptorTableSlot", 2),
        "gLinearClamp": ("descriptorTableSlot", 3),
        "gDstTex": ("descriptorTableSlot", 4),
    },
    "bloom_upsample": {
        "uBloom": ("descriptorTableSlot", 0),
        "gSrcTex": ("descriptorTableSlot", 1),
        "gFinerTex": ("descriptorTableSlot", 2),
        "gLinearClamp": ("descriptorTableSlot", 3),
        "gDstTex": ("descriptorTableSlot", 4),
    },
}

# Exact Metal 3 buffer/texture/sampler slots (matching native/gpu/vein_metal.m):
# Slang reflects Metal [[buffer(N)]] as kind="constantBuffer", [[texture(N)]] as kind="shaderResource",
# and [[sampler(N)]] as kind="samplerState".
expected_metal_bindings = {
    "hiz": {
        "uHiZ": ("constantBuffer", 0),
        "gSrcDepth": ("shaderResource", 0),
        "gDstDepth": ("shaderResource", 1),
    },
    "cull": {
        "uCull": ("constantBuffer", 0),
        "gInstances": ("constantBuffer", 1),
        "gClusters": ("constantBuffer", 2),
        "gWorkItems": ("constantBuffer", 3),
        "gHiZ": ("shaderResource", 0),
        "gVisibleOut": ("constantBuffer", 4),
        "gMeshDispatchArgs": ("constantBuffer", 5),
        "gIndexedFallbackArgs": ("constantBuffer", 6),
        "gRawCounter": ("constantBuffer", 7),
        "gScatterCounters": ("constantBuffer", 8),
    },
    "vis_mesh": {
        "uView": ("constantBuffer", 0),
        "gInstances": ("constantBuffer", 1),
        "gClusters": ("constantBuffer", 2),
        "gVisibleClusters": ("constantBuffer", 3),
        "gVertices": ("constantBuffer", 4),
        "gTriangles": ("constantBuffer", 5),
        "gRawCounter": ("constantBuffer", 6),
    },
    "shadow_mesh": {
        "uView": ("constantBuffer", 0),
        "gInstances": ("constantBuffer", 1),
        "gClusters": ("constantBuffer", 2),
        "gVisibleClusters": ("constantBuffer", 3),
        "gVertices": ("constantBuffer", 4),
        "gTriangles": ("constantBuffer", 5),
        "gRawCounter": ("constantBuffer", 6),
    },
    "synth_pbr": {
        "uSynth": ("constantBuffer", 0),
        "gAlbedoAOOut": ("shaderResource", 0),
        "gNormalRHOut": ("shaderResource", 1),
    },
    "shade": {
        "uShade": ("constantBuffer", 0),
        "gVisBuffer": ("shaderResource", 0),
        "gDepth": ("shaderResource", 1),
        "gInstances": ("constantBuffer", 1),
        "gClusters": ("constantBuffer", 2),
        "gVisibleClusters": ("constantBuffer", 3),
        "gVertices": ("constantBuffer", 4),
        "gTriangles": ("constantBuffer", 5),
        "gOutHdr": ("shaderResource", 2),
        "gShadowMap": ("shaderResource", 3),
        "gShadowCmp": ("samplerState", 0),
        "gAlbedoAO": ("shaderResource", 4),
        "gNormalRH": ("shaderResource", 5),
        "gMaterialSampler": ("samplerState", 1),
        "gMotion": ("shaderResource", 6),
        "uTaa": ("constantBuffer", 6),
        "gVoxelGiClipmap": ("shaderResource", 7),
        "gVolumetricFog": ("shaderResource", 8),
        "gLinearClamp": ("samplerState", 2),
        "uM9": ("constantBuffer", 7),
    },
    "vox": {
        "uVox": ("constantBuffer", 0),
        "gBricks": ("constantBuffer", 1),
        "gVoxelAttrs": ("constantBuffer", 2),
        "gDepth": ("shaderResource", 0),
        "gOutColor": ("shaderResource", 1),
    },
    "scatter": {
        "uScatter": ("constantBuffer", 0),
        "gTerrainField": ("shaderResource", 0),
        "gSpecies": ("constantBuffer", 1),
        "gInstancesOut": ("constantBuffer", 2),
        "gWorkOut": ("constantBuffer", 3),
        "gCullDispatchArgs": ("constantBuffer", 4),
        "gCounters": ("constantBuffer", 5),
        "uTerrainMeta": ("constantBuffer", 6),
    },
    "taa": {
        "uTaa": ("constantBuffer", 0),
        "gCurrentHdr": ("shaderResource", 0),
        "gHistoryHdr": ("shaderResource", 1),
        "gDepth": ("shaderResource", 2),
        "gMotion": ("shaderResource", 3),
        "gLinearClamp": ("samplerState", 0),
        "gNextHistoryHdr": ("shaderResource", 4),
        "gOutDisplay": ("shaderResource", 5),
        "gPrevDepth": ("shaderResource", 6),
        "gBloomTex": ("shaderResource", 7),
    },
    "voxel_gi_inject": {
        "uShade": ("constantBuffer", 0),
        "uM9": ("constantBuffer", 1),
        "gBricks": ("constantBuffer", 2),
        "gVoxelAttrs": ("constantBuffer", 3),
        "gCellBrickLookup": ("constantBuffer", 4),
        "gClipmapOut": ("shaderResource", 0),
        "gClipmapSrc": ("shaderResource", 1),
        "gShadowMap": ("shaderResource", 2),
        "gShadowCmp": ("samplerState", 0),
    },
    "voxel_gi_smooth": {
        "uShade": ("constantBuffer", 0),
        "uM9": ("constantBuffer", 1),
        "gBricks": ("constantBuffer", 2),
        "gVoxelAttrs": ("constantBuffer", 3),
        "gCellBrickLookup": ("constantBuffer", 4),
        "gClipmapOut": ("shaderResource", 0),
        "gClipmapSrc": ("shaderResource", 1),
        "gShadowMap": ("shaderResource", 2),
        "gShadowCmp": ("samplerState", 0),
    },
    "froxel_scatter": {
        "uShade": ("constantBuffer", 0),
        "uM9": ("constantBuffer", 1),
        "uTaa": ("constantBuffer", 2),
        "gPrevScatter": ("shaderResource", 0),
        "gScatterOut": ("shaderResource", 1),
        "gScatterSrc": ("shaderResource", 2),
        "gIntegratedOut": ("shaderResource", 3),
        "gLinearClamp": ("samplerState", 0),
        "gShadowMap": ("shaderResource", 4),
        "gShadowCmp": ("samplerState", 1),
    },
    "froxel_accumulate": {
        "uShade": ("constantBuffer", 0),
        "uM9": ("constantBuffer", 1),
        "uTaa": ("constantBuffer", 2),
        "gPrevScatter": ("shaderResource", 0),
        "gScatterOut": ("shaderResource", 1),
        "gScatterSrc": ("shaderResource", 2),
        "gIntegratedOut": ("shaderResource", 3),
        "gLinearClamp": ("samplerState", 0),
        "gShadowMap": ("shaderResource", 4),
        "gShadowCmp": ("samplerState", 1),
    },
    "bloom_downsample": {
        "uBloom": ("constantBuffer", 0),
        "gSrcTex": ("shaderResource", 0),
        "gFinerTex": ("shaderResource", 1),
        "gLinearClamp": ("samplerState", 0),
        "gDstTex": ("shaderResource", 2),
    },
    "bloom_upsample": {
        "uBloom": ("constantBuffer", 0),
        "gSrcTex": ("shaderResource", 0),
        "gFinerTex": ("shaderResource", 1),
        "gLinearClamp": ("samplerState", 0),
        "gDstTex": ("shaderResource", 2),
    },
}

def verify_struct_buffers(path, expected):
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
    print(f"ABI reflection verified ({os.path.basename(path)}):", found)

def verify_uniform(path, uname, want_size, want_fields):
    doc = json.load(open(path))
    for p in doc.get("parameters", []):
        if p.get("name") == uname:
            et = p["type"]["elementType"]
            size = et["sizes"][0]["value"]
            fields = {f["name"]: f["binding"]["offset"] for f in et["fields"]}
            assert size == want_size, f"{path} {uname}: size {size} != {want_size}"
            assert fields == want_fields, f"{path} {uname}: offsets {fields} != {want_fields}"
            return
    raise AssertionError(f"{path}: missing uniform {uname}")

def verify_bindings(path, want_bindings):
    doc = json.load(open(path))
    actual = {}
    for p in doc.get("parameters", []):
        b = p.get("binding", {})
        actual[p["name"]] = (b.get("kind"), b.get("index"))
    assert actual == want_bindings, f"{path}: bindings {actual} != {want_bindings}"
    print(f"Binding slots verified ({os.path.basename(path)}):", actual)

verify_struct_buffers(os.path.join(out, "cull.spv.reflect.json"), expected_cull)
verify_struct_buffers(os.path.join(out, "cull.metal.reflect.json"), expected_cull)
verify_struct_buffers(os.path.join(out, "vis_mesh.spv.reflect.json"), expected_vertices)
verify_struct_buffers(os.path.join(out, "vis_mesh.metal.reflect.json"), expected_vertices)
verify_struct_buffers(os.path.join(out, "shadow_mesh.spv.reflect.json"), expected_vertices)
verify_struct_buffers(os.path.join(out, "shadow_mesh.metal.reflect.json"), expected_vertices)
verify_struct_buffers(os.path.join(out, "shade.spv.reflect.json"), expected_vertices)
verify_struct_buffers(os.path.join(out, "shade.metal.reflect.json"), expected_vertices)
verify_struct_buffers(os.path.join(out, "vox.spv.reflect.json"), expected_vox)
verify_struct_buffers(os.path.join(out, "vox.metal.reflect.json"), expected_vox)
verify_struct_buffers(os.path.join(out, "scatter.spv.reflect.json"), expected_scatter)
verify_struct_buffers(os.path.join(out, "scatter.metal.reflect.json"), expected_scatter)
verify_struct_buffers(os.path.join(out, "voxel_gi_inject.spv.reflect.json"), expected_voxel_gi)
verify_struct_buffers(os.path.join(out, "voxel_gi_inject.metal.reflect.json"), expected_voxel_gi)

for tag, uname, sz, fields in expected_uniforms:
    verify_uniform(os.path.join(out, f"{tag}.spv.reflect.json"), uname, sz, fields)
    verify_uniform(os.path.join(out, f"{tag}.metal.reflect.json"), uname, sz, fields)

for tag in (
    "hiz", "cull", "vis_mesh", "shadow_mesh", "synth_pbr", "shade", "vox", "scatter", "taa",
    "voxel_gi_inject", "voxel_gi_smooth", "froxel_scatter", "froxel_accumulate",
    "bloom_downsample", "bloom_upsample",
):
    verify_bindings(os.path.join(out, f"{tag}.spv.reflect.json"), expected_spv_bindings[tag])
    verify_bindings(os.path.join(out, f"{tag}.metal.reflect.json"), expected_metal_bindings[tag])

# Assert ZERO StorageImageReadWithoutFormat (cap 55) or StorageImageWriteWithoutFormat (cap 56) in SPIR-V.
def verify_no_formatless_storage_image(spv_path):
    data = open(spv_path, "rb").read()
    assert len(data) >= 20 and len(data) % 4 == 0, f"{spv_path}: invalid SPIR-V length"
    words = struct.unpack(f"<{len(data)//4}I", data)
    assert words[0] == 0x07230203, f"{spv_path}: invalid SPIR-V magic"
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        assert wc >= 1 and i + wc <= len(words), f"{spv_path}: malformed instruction"
        if op == 17 and wc == 2:  # OpCapability
            cap = words[i + 1]
            assert cap not in (55, 56), f"{spv_path}: forbidden StorageImage*WithoutFormat capability ({cap})"
        i += wc

for tag in (
    "hiz", "cull", "vis_mesh", "vis_frag", "shadow_mesh", "synth_pbr", "shade", "vox", "scatter", "taa",
    "voxel_gi_inject", "voxel_gi_smooth", "froxel_scatter", "froxel_accumulate",
    "bloom_downsample", "bloom_upsample",
):
    verify_no_formatless_storage_image(os.path.join(out, f"{tag}.spv"))
print("Verified ZERO StorageImage*WithoutFormat capabilities across all 16 SPIR-V shaders.")

# Assert explicit column-major matrix storage in Metal 3 output (never row-major default).
for tag in ("cull", "vis_mesh", "shadow_mesh", "shade", "vox", "taa", "voxel_gi_inject", "froxel_scatter", "froxel_accumulate"):
    msl = open(os.path.join(out, f"{tag}.metal")).read()
    assert "_MatrixStorage_float4x4_ColMajor" in msl, f"{tag}.metal: expected column_major float4x4 storage"
    assert "_MatrixStorage_float4x4_RowMajor" not in msl, f"{tag}.metal: unexpected row_major float4x4 storage"
print("Column-major matrix layout verified for cull, vis_mesh, shadow_mesh, shade, vox, taa, voxel_gi_inject, froxel_scatter, and froxel_accumulate Metal outputs.")
PY

echo "All 16 Slang entrypoints compiled cleanly to Vulkan 1.3 SPIR-V and Metal 3 MSL."
