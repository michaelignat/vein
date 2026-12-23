import abi;

struct CullUniforms {
    float4 frustumPlanes[6];
    float4 cameraPosAndLodScale; // xyz = camera world pos, w = pixelsPerUnit / maxErrorPx
    uint workItemCount;
    uint maxVisibleClusters;
    uint pad0;
    uint pad1;
};

struct CullWorkItem {
    uint instanceIndex;
    uint clusterIndex;
};

[[vk::binding(0, 0)]] ConstantBuffer<CullUniforms> uCull;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceGpu> gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<ClusterHeader> gClusters;
[[vk::binding(3, 0)]] StructuredBuffer<CullWorkItem> gWorkItems;
[[vk::binding(4, 0)]] RWStructuredBuffer<VisibleCluster> gVisibleOut;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gCounters; // [0] = visible count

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

[shader("compute")]
[numthreads(64, 1, 1)]
void cullClustersMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= uCull.workItemCount) {
        return;
    }

    CullWorkItem item = gWorkItems[idx];
    InstanceGpu inst = gInstances[item.instanceIndex];
    ClusterHeader cl = gClusters[item.clusterIndex];

    float4 q = decodeQuatSnorm16(inst.rotXY, inst.rotZW);
    float3 localCenter = float3(cl.centerX, cl.centerY, cl.centerZ);
    float3 scaledCenter = localCenter * float3(inst.scaleX, inst.scaleY, inst.scaleZ);
    float3 worldCenter = rotateByQuat(q, scaledCenter) + float3(inst.posX, inst.posY, inst.posZ);

    float maxScale = max(abs(inst.scaleX), max(abs(inst.scaleY), abs(inst.scaleZ)));
    float worldRadius = cl.radius * maxScale;

    if (!frustumContainsSphere(worldCenter, worldRadius)) {
        return;
    }

    // Normal cone backface cull (skipped when cutoff >= 1.0, e.g., two-sided foliage).
    if (cl.normalCone != NORMAL_CONE_DISABLED) {
        float4 cone = decodeNormalCone(cl.normalCone);
        if (cone.w < 0.999) {
            float3 worldAxis = normalize(rotateByQuat(q, cone.xyz));
            float3 viewVec = worldCenter - uCull.cameraPosAndLodScale.xyz;
            float dist = max(length(viewVec), 1e-5);
            if (dot(viewVec, worldAxis) >= cone.w * dist + worldRadius) {
                return;
            }
        }
    }

    // Projected CLOD DAG cut test: render iff cluster error <= threshold < parentError.
    float distToCam = max(length(worldCenter - uCull.cameraPosAndLodScale.xyz) - worldRadius, 0.1);
    float threshold = distToCam / max(uCull.cameraPosAndLodScale.w, 1e-4);
    float scaledLodErr = cl.lodError * maxScale;
    float scaledParentErr = cl.parentError * maxScale;
    if (!(scaledLodErr <= threshold && threshold < scaledParentErr)) {
        return;
    }

    uint outIdx;
    InterlockedAdd(gCounters[0], 1u, outIdx);
    if (outIdx < uCull.maxVisibleClusters) {
        VisibleCluster vc;
        vc.instanceIndex = item.instanceIndex;
        vc.clusterIndex = item.clusterIndex;
        gVisibleOut[outIdx] = vc;
    }
}
