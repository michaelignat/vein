import abi;

// Depth-only 3-cascade CSM meshlet rasterizer (reuses ViewUniforms 112B & bindings 0..6).

struct ViewUniforms {
    column_major float4x4 viewProj;
    uint visibleClusterCount;
    uint visPad0;
    uint visPad1;
    uint visPad2;
    float4 windDirAndStrength; // xyz = unit horizontal wind dir, w = wind strength 0..1.5
    float timeSec;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ShadowOutVertex {
    float4 clipPos : SV_Position;
};

[[vk::binding(0, 0)]] ConstantBuffer<ViewUniforms> uView;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceGpu> gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<ClusterHeader> gClusters;
[[vk::binding(3, 0)]] StructuredBuffer<VisibleCluster> gVisibleClusters;
[[vk::binding(4, 0)]] StructuredBuffer<ClusterVertex> gVertices;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gTriangles; // 3 x U8 local indices packed per U32
[[vk::binding(6, 0)]] StructuredBuffer<uint> gRawCounter;

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(64, 1, 1)]
void shadowMeshletMain(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    OutputVertices<ShadowOutVertex, MESHLET_MAX_VERTS> outVerts,
    OutputIndices<uint3, MESHLET_MAX_TRIS> outIndices
) {
    uint visIdx = gid.y * MESH_GRID_STRIDE_X + gid.x;
    uint visibleCount = min(gRawCounter[0], uView.visibleClusterCount);
    if (visIdx >= visibleCount) {
        SetMeshOutputCounts(0, 0);
        return;
    }

    VisibleCluster vc = gVisibleClusters[visIdx];
    ClusterHeader cl = gClusters[vc.clusterIndex];
    InstanceGpu inst = gInstances[vc.instanceIndex];

    uint vertCount = min(cl.counts & 0xFFFFu, MESHLET_MAX_VERTS);
    uint triCount = min(cl.counts >> 16u, MESHLET_MAX_TRIS);
    SetMeshOutputCounts(vertCount, triCount);

    uint lane = gtid.x;
    if (lane < vertCount) {
        ClusterVertex v = gVertices[cl.vertexOffset + lane];
        float3 worldPos = transformClusterVertex(
            v,
            inst,
            uView.windDirAndStrength,
            uView.timeSec
        );
        ShadowOutVertex sv;
        sv.clipPos = mul(uView.viewProj, float4(worldPos, 1.0));
        outVerts[lane] = sv;
    }

    for (uint t = lane; t < triCount; t += 64u) {
        outIndices[t] = unpackTriangleU8x3(gTriangles[cl.triangleOffset + t]);
    }
}
