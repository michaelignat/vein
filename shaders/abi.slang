module abi;

// Vein shared GPU ABI — must match pkg/core/gpu_layout.blood byte-for-byte.
// Scalar 4-byte-aligned fields only: no float3, no bool, no implicit padding.

public static const uint MESHLET_MAX_VERTS = 64;
public static const uint MESHLET_MAX_TRIS = 124;
public static const uint NORMAL_CONE_DISABLED = 0x7F000000u;

// 48 bytes
public struct InstanceGpu {
    public float posX;
    public float posY;
    public float posZ;
    public uint assetId;
    public uint rotXY;
    public uint rotZW;
    public uint materialId;
    public uint flags;
    public float scaleX;
    public float scaleY;
    public float scaleZ;
    public uint variationSeed;
};

// 48 bytes
public struct ClusterHeader {
    public float centerX;
    public float centerY;
    public float centerZ;
    public float radius;
    public uint normalCone;
    public float lodError;
    public float parentError;
    public uint groupId;
    public uint vertexOffset;
    public uint triangleOffset;
    public uint counts;
    public uint generatingGroupId;
};

// 32 bytes
public struct ClusterGroup {
    public float centerX;
    public float centerY;
    public float centerZ;
    public float radius;
    public float lodError;
    public float parentError;
    public uint firstClusterRef;
    public uint clusterCount;
};

// 32 bytes
public struct VoxelBrickHeader {
    public uint occupancyLo;
    public uint occupancyHi;
    public uint attributeOffset;
    public uint flags;
    public float originX;
    public float originY;
    public float originZ;
    public float voxelSize;
};

// 8 bytes
public struct VisibleCluster {
    public uint instanceIndex;
    public uint clusterIndex;
};

// 12 bytes
public struct DispatchIndirectArgs {
    public uint x;
    public uint y;
    public uint z;
};

// 20 bytes (compute-culling + indexed-indirect fallback when mesh shaders are absent)
public struct DrawIndexedIndirectArgs {
    public uint indexCount;
    public uint instanceCount;
    public uint firstIndex;
    public int vertexOffset;
    public uint firstInstance;
};

// 16 bytes per vertex (quantized position + packed oct normal)
public struct ClusterVertex {
    public float px;
    public float py;
    public float pz;
    public uint packedNormal;
};

public float2 unpackSnorm16x2(uint word) {
    int lo = int(word << 16) >> 16;
    int hi = int(word) >> 16;
    return clamp(float2(float(lo), float(hi)) / 32767.0, -1.0, 1.0);
}

public float4 decodeQuatSnorm16(uint rotXY, uint rotZW) {
    float2 xy = unpackSnorm16x2(rotXY);
    float2 zw = unpackSnorm16x2(rotZW);
    return normalize(float4(xy.x, xy.y, zw.x, zw.y));
}

public float3 rotateByQuat(float4 q, float3 v) {
    float3 u = q.xyz;
    float3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

public float4 decodeNormalCone(uint word) {
    int x = int(word << 24) >> 24;
    int y = int(word << 16) >> 24;
    int z = int(word << 8) >> 24;
    int c = int(word) >> 24;
    return clamp(float4(float(x), float(y), float(z), float(c)) / 127.0, -1.0, 1.0);
}

public uint3 unpackTriangleU8x3(uint packed) {
    return uint3(packed & 0xFFu, (packed >> 8u) & 0xFFu, (packed >> 16u) & 0xFFu);
}

public uint voxelBitIndex(uint x, uint y, uint z) {
    return (x & 3u) + ((y & 3u) << 2u) + ((z & 3u) << 4u);
}

public bool voxelIsOccupied(VoxelBrickHeader b, uint bit) {
    if (bit < 32u) {
        return (b.occupancyLo & (1u << bit)) != 0u;
    }
    return (b.occupancyHi & (1u << (bit - 32u))) != 0u;
}

public uint voxelAttrIndex(VoxelBrickHeader b, uint bit) {
    if (bit < 32u) {
        uint mask = (bit == 0u) ? 0u : ((1u << bit) - 1u);
        return b.attributeOffset + countbits(b.occupancyLo & mask);
    }
    uint hiBit = bit - 32u;
    uint hiMask = (hiBit == 0u) ? 0u : ((1u << hiBit) - 1u);
    return b.attributeOffset + countbits(b.occupancyLo) + countbits(b.occupancyHi & hiMask);
}
