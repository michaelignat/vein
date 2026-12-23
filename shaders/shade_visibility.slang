import abi;

// Visibility buffer deferred shading + hybrid screen-space AO / sky-bounce GI
// + agent diagnostic view modes (0=shaded, 1=clusters, 2=lod, 3=depth, 4=normals).

struct ShadeUniforms {
    float4x4 viewProj;
    float4 sunDirAndIntensity;
    float4 skyColorAndAmbient;
    uint screenWidth;
    uint screenHeight;
    uint debugView; // 0=shaded, 1=clusterId, 2=lodLevel, 3=depth, 4=normals
    uint pad0;
};

[[vk::binding(0, 0)]] ConstantBuffer<ShadeUniforms> uShade;
[[vk::binding(1, 0)]] Texture2D<uint> gVisBuffer;
[[vk::binding(2, 0)]] Texture2D<float> gDepth;
[[vk::binding(3, 0)]] StructuredBuffer<InstanceGpu> gInstances;
[[vk::binding(4, 0)]] StructuredBuffer<ClusterHeader> gClusters;
[[vk::binding(5, 0)]] StructuredBuffer<VisibleCluster> gVisibleClusters;
[[vk::binding(6, 0)]] StructuredBuffer<ClusterVertex> gVertices;
[[vk::binding(7, 0)]] StructuredBuffer<uint> gTriangles;
[[vk::binding(8, 0)]] RWTexture2D<float4> gOutHdr;

float3 hashColor(uint id) {
    uint h = id * 0x27D4EB2Du;
    h = (h ^ (h >> 15u)) * 0x85EBCA6Bu;
    return float3(
        float((h) & 0xFFu),
        float((h >> 8u) & 0xFFu),
        float((h >> 16u) & 0xFFu)
    ) / 255.0;
}

// Fast 4-tap screen-space ambient occlusion in Reverse-Z depth buffer.
float computeScreenSpaceAO(uint2 px, float centerDepth) {
    int2 offsets[4] = { int2(2, 0), int2(-2, 0), int2(0, 2), int2(0, -2) };
    int2 maxPx = int2(int(uShade.screenWidth) - 1, int(uShade.screenHeight) - 1);
    float occ = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        int2 c = clamp(int2(px) + offsets[i], int2(0, 0), maxPx);
        float d = gDepth.Load(int3(c, 0));
        // In Reverse-Z, larger depth is closer to the camera -> occluder.
        if (d > centerDepth + 0.0005 && d < centerDepth + 0.03) {
            occ += 0.25;
        }
    }
    return 1.0 - occ * 0.65;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadeVisibilityMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uShade.screenWidth || tid.y >= uShade.screenHeight) {
        return;
    }

    float depth = gDepth.Load(int3(tid.xy, 0));
    if (depth <= 0.0) {
        // Sky background (Reverse-Z clear value is 0.0).
        float v = float(tid.y) / max(float(uShade.screenHeight), 1.0);
        float3 sky = lerp(uShade.skyColorAndAmbient.rgb, uShade.skyColorAndAmbient.rgb * 1.45, v);
        gOutHdr[tid.xy] = float4(sky, 1.0);
        return;
    }

    uint visId = gVisBuffer.Load(int3(tid.xy, 0));
    uint visClusterIdx = visId >> 7u;
    uint triId = visId & 0x7Fu;

    VisibleCluster vc = gVisibleClusters[visClusterIdx];
    ClusterHeader cl = gClusters[vc.clusterIndex];
    InstanceGpu inst = gInstances[vc.instanceIndex];

    if (uShade.debugView == 1u) {
        gOutHdr[tid.xy] = float4(hashColor(vc.clusterIndex + 1u), 1.0);
        return;
    }
    if (uShade.debugView == 2u) {
        float lodHeat = saturate(cl.lodError * 2.0);
        gOutHdr[tid.xy] = float4(lodHeat, 1.0 - lodHeat, 0.15, 1.0);
        return;
    }
    if (uShade.debugView == 3u) {
        float dVis = pow(saturate(depth), 0.25);
        gOutHdr[tid.xy] = float4(dVis, dVis, dVis, 1.0);
        return;
    }

    // Reconstruct geometric normal from the visibility buffer triangle (handling nonuniform scale).
    uint3 tri = unpackTriangleU8x3(gTriangles[cl.triangleOffset + triId]);
    ClusterVertex v0 = gVertices[cl.vertexOffset + tri.x];
    ClusterVertex v1 = gVertices[cl.vertexOffset + tri.y];
    ClusterVertex v2 = gVertices[cl.vertexOffset + tri.z];

    float4 q = decodeQuatSnorm16(inst.rotXY, inst.rotZW);
    float3 n0 = normalize(decodeNormalCone(v0.packedNormal).xyz);
    float3 n1 = normalize(decodeNormalCone(v1.packedNormal).xyz);
    float3 n2 = normalize(decodeNormalCone(v2.packedNormal).xyz);
    float3 localN = normalize(n0 + n1 + n2);
    float3 rawScale = float3(inst.scaleX, inst.scaleY, inst.scaleZ);
    float3 safeScale = select(abs(rawScale) > 1e-5, rawScale, select(rawScale < 0.0, float3(-1e-5), float3(1e-5)));
    float3 worldN = normalize(rotateByQuat(q, normalize(localN / safeScale)));

    if (uShade.debugView == 4u) {
        gOutHdr[tid.xy] = float4(worldN * 0.5 + 0.5, 1.0);
        return;
    }

    float3 sunDir = normalize(uShade.sunDirAndIntensity.xyz);
    float ndl = saturate(dot(worldN, sunDir));
    float ao = computeScreenSpaceAO(tid.xy, depth);

    // Subtle per-instance foliage variation driven by variationSeed.
    float tint = float(inst.variationSeed & 0xFFu) / 255.0;
    float3 albedo = lerp(float3(0.11, 0.24, 0.08), float3(0.18, 0.34, 0.11), tint);
    float3 direct = albedo * ndl * uShade.sunDirAndIntensity.w;
    float3 bounce = albedo * uShade.skyColorAndAmbient.rgb * (0.4 + 0.6 * saturate(worldN.y * 0.5 + 0.5)) * ao;

    gOutHdr[tid.xy] = float4(direct + bounce, 1.0);
}
