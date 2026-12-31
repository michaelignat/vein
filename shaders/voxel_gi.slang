import abi;

// M9 2-cascade stacked 64x64x64 RGBA16F voxel GI clipmap:
//   z =  0..31 -> cascade 0 (64x32x64, 0.5m voxels)
//   z = 32..63 -> cascade 1 (64x32x64, 2.0m voxels)
// Texture axes map (x, y, z) = (worldX, worldZ, cascade*32 + worldY).

[[vk::binding(0, 0)]] ConstantBuffer<ShadeUniforms> uShade;
[[vk::binding(1, 0)]] ConstantBuffer<M9Uniforms> uM9;
[[vk::binding(2, 0)]] StructuredBuffer<VoxelBrickHeader> gBricks;
[[vk::binding(3, 0)]] StructuredBuffer<uint2> gVoxelAttrs;
[[vk::binding(4, 0)]] StructuredBuffer<uint> gCellBrickLookup;
[[vk::binding(5, 0)]] [format("rgba16f")] RWTexture3D<float4> gClipmapOut;
[[vk::binding(6, 0)]] Texture3D<float4> gClipmapSrc;
[[vk::binding(9, 0)]] Texture2DArray<float> gShadowMap;
[[vk::binding(10, 0)]] SamplerComparisonState gShadowCmp;

[shader("compute")]
[numthreads(4, 4, 4)]
void voxelGiInjectMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64u || tid.y >= 64u || tid.z >= 64u) {
        return;
    }

    uint cellIdx = tid.x + tid.y * 64u + tid.z * 4096u;
    uint brickIdx = gCellBrickLookup[cellIdx];
    if (brickIdx == 0xFFFFFFFFu) {
        gClipmapOut[tid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    uint cascade = (tid.z >= 32u) ? 1u : 0u;
    uint localY = tid.z - cascade * 32u;
    float4 origSize = uM9.originSize[cascade];
    float voxelSize = max(origSize.w, 1e-4);
    float3 worldPos = origSize.xyz + (float3(float(tid.x), float(localY), float(tid.y)) + 0.5) * voxelSize;

    VoxelBrickHeader brick = gBricks[brickIdx];
    float bSize = max(brick.voxelSize, 1e-4);
    float3 bmin = float3(brick.originX, brick.originY, brick.originZ);
    float3 rel = floor((worldPos - bmin) / bSize);
    if (any(rel < 0.0) || any(rel >= 4.0)) {
        gClipmapOut[tid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    uint3 cell = uint3(rel);
    uint bit = voxelBitIndex(cell.x, cell.y, cell.z);
    if (!voxelIsOccupied(brick, bit)) {
        gClipmapOut[tid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    uint attrIdx = voxelAttrIndex(brick, bit);
    uint2 attr = gVoxelAttrs[attrIdx];
    float4 albedoAlpha = unpackTintAO(attr.x);
    float3 geomN = decodeNormalSnorm8x3(attr.y);

    uint mood = uM9.control.x >> 30u;

    float sunLenSq = dot(uShade.sunDirAndIntensity.xyz, uShade.sunDirAndIntensity.xyz);
    float3 L = (sunLenSq > 1e-10)
        ? (uShade.sunDirAndIntensity.xyz * rsqrt(sunLenSq))
        : float3(0.0, 1.0, 0.0);
    float3 sunLight = evaluateSunTint(L.y) * max(uShade.sunDirAndIntensity.w, 0.0);

    float3 camFwdRaw = uShade.viewProj[3].xyz;
    float camFwdLenSq = dot(camFwdRaw, camFwdRaw);
    float3 camForward = (camFwdLenSq > 1e-10)
        ? (camFwdRaw * rsqrt(camFwdLenSq))
        : float3(0.0, 0.0, -1.0);
    float viewDepth = max(dot(worldPos - uShade.cameraPosAndTime.xyz, camForward), 0.0);
    float csm = sampleCsmSingleTap(worldPos, geomN, viewDepth, uShade, gShadowMap, gShadowCmp);
    float nL = saturate(dot(geomN, L));
    float alpha = saturate(albedoAlpha.a);
    float3 directIrrad = sunLight * nL * csm;
    if (mood == MOOD_OVERCAST) {
        float hemi = 0.28 + 0.72 * saturate(geomN.y * 0.5 + 0.5);
        float3 diffuseSky = uShade.skyColorAndAmbient.rgb * hemi * 0.55;
        directIrrad += diffuseSky;
    }
    float3 radiance = alpha * albedoAlpha.rgb * directIrrad * 0.31830989;

    gClipmapOut[tid] = float4(radiance, alpha);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void voxelGiSmoothMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64u || tid.y >= 64u || tid.z >= 64u) {
        return;
    }

    int3 p = int3(tid);
    int zMin = (tid.z >= 32u) ? 32 : 0;
    int zMax = zMin + 31;

    float4 c  = gClipmapSrc.Load(int4(p, 0));
    float4 xm = gClipmapSrc.Load(int4(max(p.x - 1, 0),  p.y, p.z, 0));
    float4 xp = gClipmapSrc.Load(int4(min(p.x + 1, 63), p.y, p.z, 0));
    float4 ym = gClipmapSrc.Load(int4(p.x, max(p.y - 1, 0),  p.z, 0));
    float4 yp = gClipmapSrc.Load(int4(p.x, min(p.y + 1, 63), p.z, 0));
    float4 zm = gClipmapSrc.Load(int4(p.x, p.y, max(p.z - 1, zMin), 0));
    float4 zp = gClipmapSrc.Load(int4(p.x, p.y, min(p.z + 1, zMax), 0));

    gClipmapOut[tid] = 0.5 * c + (xm + xp + ym + yp + zm + zp) * (1.0 / 12.0);
}
