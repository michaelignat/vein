import abi;

struct ViewUniforms {
    float4x4 viewProj;
    uint visibleClusterCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MeshOutVertex {
    float4 clipPos : SV_Position;
    nointerpolation uint visClusterIndex : TEXCOORD0;
};

struct MeshOutPrim {
    nointerpolation uint primTriangleId : TEXCOORD1;
};

[[vk::binding(0, 0)]] ConstantBuffer<ViewUniforms> uView;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceGpu> gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<ClusterHeader> gClusters;
[[vk::binding(3, 0)]] StructuredBuffer<VisibleCluster> gVisibleClusters;
[[vk::binding(4, 0)]] StructuredBuffer<ClusterVertex> gVertices;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gTriangles; // 3 x U8 local indices packed per U32

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(64, 1, 1)]
void visMeshletMain(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    OutputVertices<MeshOutVertex, MESHLET_MAX_VERTS> outVerts,
    OutputIndices<uint3, MESHLET_MAX_TRIS> outIndices,
    OutputPrimitives<MeshOutPrim, MESHLET_MAX_TRIS> outPrims
) {
    uint visIdx = gid.x;
    if (visIdx >= uView.visibleClusterCount) {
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
        float4 q = decodeQuatSnorm16(inst.rotXY, inst.rotZW);
        float3 scaled = float3(v.px * inst.scaleX, v.py * inst.scaleY, v.pz * inst.scaleZ);
        float3 worldPos = rotateByQuat(q, scaled) + float3(inst.posX, inst.posY, inst.posZ);
        MeshOutVertex mv;
        mv.clipPos = mul(uView.viewProj, float4(worldPos, 1.0));
        mv.visClusterIndex = visIdx;
        outVerts[lane] = mv;
    }

    for (uint t = lane; t < triCount; t += 64u) {
        uint packed = gTriangles[cl.triangleOffset + t];
        uint i0 = packed & 0xFFu;
        uint i1 = (packed >> 8u) & 0xFFu;
        uint i2 = (packed >> 16u) & 0xFFu;
        outIndices[t] = uint3(i0, i1, i2);
        MeshOutPrim mp;
        mp.primTriangleId = t;
        outPrims[t] = mp;
    }
}

[shader("fragment")]
uint visFragmentMain(MeshOutVertex v, MeshOutPrim p) : SV_Target0 {
    // 32-bit visibility buffer ID: 25 bits visibleClusterIndex + 7 bits triangleId (< 124).
    return (v.visClusterIndex << 7u) | (p.primTriangleId & 0x7Fu);
}
