import abi;

struct CullUniforms {
    column_major float4x4 view;
    float4 frustumPlanes[6];
    float4 cameraPosAndLodScale; // xyz = camera world pos, w = pixelsPerUnit / maxErrorPx
    float4 projParams;           // x = proj[0][0] (or CSM world error floor when enableHiZ==0 && disableNormalCone!=0), y = proj[1][1], z = nearPlane, w = minShadowRadius
    uint workItemCount;
    uint maxVisibleClusters;
    uint hizWidth;
    uint hizHeight;
    uint hizMipCount;
    uint enableHiZ;
    uint emitIndexedFallback;
    uint disableNormalCone;
};

[[vk::binding(0, 0)]] ConstantBuffer<CullUniforms> uCull;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceGpu> gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<ClusterHeader> gClusters;
[[vk::binding(3, 0)]] StructuredBuffer<CullWorkItem> gWorkItems;
[[vk::binding(4, 0)]] Texture2D<float> gHiZ;
[[vk::binding(5, 0)]] RWStructuredBuffer<VisibleCluster> gVisibleOut;
[[vk::binding(6, 0)]] RWStructuredBuffer<DispatchIndirectArgs> gMeshDispatchArgs;
[[vk::binding(7, 0)]] RWStructuredBuffer<DrawIndexedIndirectArgs> gIndexedFallbackArgs;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> gRawCounter;
[[vk::binding(9, 0)]] StructuredBuffer<uint> gScatterCounters;

bool frustumContainsSphere(float3 center, float radius) {
    [unroll]
    for (int i = 0; i < 6; ++i) {
        float4 p = uCull.frustumPlanes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

// Conservative view-space sphere projection + 4-texel min-reduction Reverse-Z Hi-Z test.
// Handles off-axis spheres, FOV/aspect scaling, near-plane clipping, and mip straddling.
bool isOccludedByHiZ(float3 worldCenter, float worldRadius) {
    if (uCull.enableHiZ == 0u || uCull.hizWidth == 0u || uCull.hizHeight == 0u) {
        return false;
    }

    float3 vc = mul(uCull.view, float4(worldCenter, 1.0)).xyz;
    float nearPlane = uCull.projParams.z;

    // Right-handed view space: camera looks down -Z, so depth = -vc.z.
    // Nearest point on sphere is at view Z = vc.z + worldRadius.
    float nearestDepth = -vc.z - worldRadius;
    if (nearestDepth <= nearPlane) {
        return false;
    }

    // Infinite Reverse-Z depth of sphere's nearest view-space plane: z_ndc = near / nearestDepth.
    float sphereMaxZ = nearPlane / nearestDepth;

    // Conservative screen-space AABB via view-space tangent bounds (Mara/McGuire sphere projection).
    float p00 = uCull.projParams.x;
    float p11 = uCull.projParams.y;
    float zDist = max(-vc.z, nearPlane);
    float r = worldRadius;

    float minX = (vc.x - r) / max(zDist - r, nearPlane) * p00;
    float maxX = (vc.x + r) / max(zDist - r, nearPlane) * p00;
    float minY = (vc.y - r) / max(zDist - r, nearPlane) * p11;
    float maxY = (vc.y + r) / max(zDist - r, nearPlane) * p11;

    float2 uvMin = saturate(float2(minX * 0.5 + 0.5, 0.5 - maxY * 0.5));
    float2 uvMax = saturate(float2(maxX * 0.5 + 0.5, 0.5 - minY * 0.5));

    float2 sizePx = (uvMax - uvMin) * float2(float(uCull.hizWidth), float(uCull.hizHeight));
    float maxDim = max(sizePx.x, sizePx.y);
    uint mip = min(uint(ceil(log2(max(maxDim, 1.0)))), max(uCull.hizMipCount, 1u) - 1u);

    uint mipW = max(uCull.hizWidth >> mip, 1u);
    uint mipH = max(uCull.hizHeight >> mip, 1u);
    int2 maxC = int2(int(mipW) - 1, int(mipH) - 1);

    int2 c0 = clamp(int2(floor(uvMin * float2(float(mipW), float(mipH)))), int2(0, 0), maxC);
    int2 c1 = clamp(int2(floor(uvMax * float2(float(mipW), float(mipH)))), int2(0, 0), maxC);

    // Sample all 4 corners of the projected footprint so straddling texels never false-cull.
    float d00 = gHiZ.Load(int3(c0.x, c0.y, int(mip)));
    float d10 = gHiZ.Load(int3(c1.x, c0.y, int(mip)));
    float d01 = gHiZ.Load(int3(c0.x, c1.y, int(mip)));
    float d11 = gHiZ.Load(int3(c1.x, c1.y, int(mip)));
    float hizMinZ = min(min(d00, d10), min(d01, d11));

    return sphereMaxZ < hizMinZ;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cullClustersMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    bool survived = false;
    CullWorkItem item = { 0u, 0u };
    ClusterHeader cl = (ClusterHeader)0;

    uint effectiveWorkCount = ((uCull.workItemCount & 0x80000000u) != 0u)
        ? ((uCull.workItemCount & 0x7FFFFFFFu) + gScatterCounters[0])
        : uCull.workItemCount;

    if (idx < effectiveWorkCount) {
        item = gWorkItems[idx];
        InstanceGpu inst = gInstances[item.instanceIndex];
        cl = gClusters[item.clusterIndex];

        float4 q = decodeQuatSnorm16(inst.rotXY, inst.rotZW);
        float3 scale = float3(inst.scaleX, inst.scaleY, inst.scaleZ);
        float3 localCenter = float3(cl.centerX, cl.centerY, cl.centerZ);
        float3 worldCenter = rotateByQuat(q, localCenter * scale) + float3(inst.posX, inst.posY, inst.posZ);

        float3 absScale = abs(scale);
        float maxScale = max(absScale.x, max(absScale.y, absScale.z));
        float minScale = min(absScale.x, min(absScale.y, absScale.z));
        float worldRadius = cl.radius * maxScale;

        float minRadius = uCull.projParams.w;
        bool visible = (uCull.disableNormalCone == 0u || (inst.materialId != MAT_WATER && inst.materialId != MAT_HORIZON)) &&
            (minRadius <= 0.0 || worldRadius >= minRadius) &&
            frustumContainsSphere(worldCenter, worldRadius);

        // Normal cone backface cull: only valid for uniform positive scale (conservative otherwise),
        // and disabled during shadow cascade passes where back-facing-to-camera clusters still cast shadows.
        if (visible && uCull.disableNormalCone == 0u) {
            bool uniformPosScale = (scale.x > 0.0 && scale.y > 0.0 && scale.z > 0.0) &&
                (minScale >= maxScale * 0.99);
            if (uniformPosScale && cl.normalCone != NORMAL_CONE_DISABLED) {
                float4 cone = decodeNormalCone(cl.normalCone);
                if (cone.w < 0.999) {
                    float3 worldAxis = normalize(rotateByQuat(q, cone.xyz));
                    float3 viewVec = worldCenter - uCull.cameraPosAndLodScale.xyz;
                    float dist = max(length(viewVec), 1e-5);
                    if (dot(viewVec, worldAxis) >= cone.w * dist + worldRadius) {
                        visible = false;
                    }
                }
            }
        }

        // Instance-consistent CLOD DAG cut: every cluster in an instance evaluates the exact
        // same threshold so parent/child intervals [lodError, parentError) partition [0, +inf)
        // with zero holes and zero overlaps while ClusterHeader spheres stay tight for Hi-Z/frustum.
        if (visible && (cl.lodError > 0.0 || cl.parentError < 1e30)) {
            float3 instPos = float3(inst.posX, inst.posY, inst.posZ);
            float distToCam = max(length(instPos - uCull.cameraPosAndLodScale.xyz), 0.1);
            float threshold = distToCam / max(uCull.cameraPosAndLodScale.w, 1e-4);
            if (uCull.enableHiZ == 0u && uCull.disableNormalCone != 0u && uCull.projParams.x > 0.0) {
                threshold = max(threshold, uCull.projParams.x);
            }
            float unscaledThreshold = threshold / max(maxScale, 1e-6);
            bool passLo = (cl.lodError <= unscaledThreshold);
            bool passHi = (cl.parentError >= 1e30) || (unscaledThreshold < cl.parentError);
            if (!(passLo && passHi)) {
                visible = false;
            }
        }

        if (visible && !isOccludedByHiZ(worldCenter, worldRadius)) {
            survived = true;
        }
    }

    // Wave/subgroup-level compaction: one atomic increment + one indirect clamp per wave.
    // Uses WavePrefixSum/WaveActiveSum (simd_prefix_exclusive_sum/simd_sum on Metal 3,
    // OpGroupNonUniformIAdd on Vulkan 1.3 SPIR-V) for portable cross-target support.
    uint survivedFlag = survived ? 1u : 0u;
    uint laneOffset = WavePrefixSum(survivedFlag);
    uint waveCount = WaveActiveSum(survivedFlag);
    bool isFirst = WaveIsFirstLane();
    uint baseIdx = 0u;
    if (isFirst && waveCount > 0u) {
        InterlockedAdd(gRawCounter[0], waveCount, baseIdx);
    }
    baseIdx = WaveReadLaneFirst(baseIdx);
    if (isFirst && waveCount > 0u && baseIdx < uCull.maxVisibleClusters) {
        uint endIdx = min(baseIdx + waveCount, uCull.maxVisibleClusters);
        uint gridX = min(endIdx, MESH_GRID_STRIDE_X);
        uint gridY = (endIdx + MESH_GRID_STRIDE_X - 1u) / MESH_GRID_STRIDE_X;
        InterlockedMax(gMeshDispatchArgs[0].x, gridX);
        InterlockedMax(gMeshDispatchArgs[0].y, gridY);
    }

    if (survived) {
        uint outIdx = baseIdx + laneOffset;
        if (outIdx < uCull.maxVisibleClusters) {
            VisibleCluster vc;
            vc.instanceIndex = item.instanceIndex;
            vc.clusterIndex = item.clusterIndex;
            gVisibleOut[outIdx] = vc;

            // Emit indexed-indirect args ONLY on non-mesh-shader fallback hardware
            // (paired with an unpacked U32/U16 index buffer bound on the fallback path).
            if (uCull.emitIndexedFallback != 0u) {
                uint triCount = cl.counts >> 16u;
                DrawIndexedIndirectArgs drawArg;
                drawArg.indexCount = triCount * 3u;
                drawArg.instanceCount = 1u;
                drawArg.firstIndex = cl.triangleOffset * 3u;
                drawArg.vertexOffset = int(cl.vertexOffset);
                drawArg.firstInstance = outIdx;
                gIndexedFallbackArgs[outIdx] = drawArg;
            }
        }
    }
}
