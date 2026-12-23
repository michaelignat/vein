module abi;

// Vein shared GPU ABI — must match pkg/core/gpu_layout.blood byte-for-byte.
// Scalar 4-byte-aligned fields only: no float3, no bool, no implicit padding.

public static const uint MESHLET_MAX_VERTS = 64;
public static const uint MESHLET_MAX_TRIS = 124;
public static const uint NORMAL_CONE_DISABLED = 0x7F000000u;

// Material IDs packed into ClusterVertex.materialWind (bits 0..11).
public static const uint MAT_TERRAIN = 0u;
public static const uint MAT_BARK = 1u;
public static const uint MAT_FOLIAGE = 2u;
public static const uint MAT_ROCK = 3u;
public static const uint MAT_MOSS = 4u;
public static const uint MAT_FERN = 5u;
public static const uint MAT_CHARACTER = 6u;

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

// 8 bytes
public struct CullWorkItem {
    public uint instanceIndex;
    public uint clusterIndex;
};

// 128 bytes — GPU-driven groundcover scatter uniforms
public struct ScatterUniforms {
    public float4 frustumPlanes[6]; //   0 (96B)
    public float4 cameraAndCell;    //  96 (16B) xyz = camera world pos, w = cellSize
    public uint instanceBase;       // 112 (4B)
    public uint workBase;           // 116 (4B)
    public uint capacity;           // 120 (4B)
    public uint seed;               // 124 (4B)
};

// 16 bytes — terrain height/normal texture metadata
public struct TerrainMetaUniforms {
    public float4 originXZ_invStep_res; // 0 (16B) xy = originXZ, z = invStep, w = gridRes
};

// 176 bytes — TAA & motion vector uniforms
public struct TaaUniforms {
    public column_major float4x4 invVP;  //   0 (64B)
    public column_major float4x4 prevVP; //  64 (64B)
    public float4 jitterUV;              // 128 (16B) xy = cur jitter UV, zw = prev jitter UV
    public float4 prevWind;              // 144 (16B)
    public float prevTimeSec;            // 160 (4B)
    public uint width;                   // 164 (4B)
    public uint height;                  // 168 (4B)
    public uint reset;                   // 172 (4B)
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

// 24 bytes per vertex (position + oct16 normal + sRGB8 tint/linear AO + material/wind)
public struct ClusterVertex {
    public float px;
    public float py;
    public float pz;
    public uint packedNormal; // Octahedral SNORM16x2
    public uint tintAO;       // R8:G8:B8:AO8 (IEC sRGB8 RGB + linear baked AO)
    public uint materialWind; // Material12:Sub4:Bend8:Flutter8
};

public float2 unpackSnorm16x2(uint word) {
    int lo = int(word << 16) >> 16;
    int hi = int(word) >> 16;
    return clamp(float2(float(lo), float(hi)) / 32767.0, -1.0, 1.0);
}

public uint packSnorm16x2(float a, float b) {
    int ia = int(round(clamp(a, -1.0, 1.0) * 32767.0));
    int ib = int(round(clamp(b, -1.0, 1.0) * 32767.0));
    return (uint(ia) & 0xFFFFu) | ((uint(ib) & 0xFFFFu) << 16u);
}

public uint2 packQuatSnorm16(float4 q) {
    float lenSq = dot(q, q);
    float4 n = (lenSq > 1e-8) ? (q * rsqrt(lenSq)) : float4(0.0, 0.0, 0.0, 1.0);
    return uint2(packSnorm16x2(n.x, n.y), packSnorm16x2(n.z, n.w));
}

// Cigolle octahedral SNORM16x2 unit normal decode (exact match to core.unpack_normal_oct16).
public float3 decodeNormalOct16(uint word) {
    float2 o = unpackSnorm16x2(word);
    float3 n = float3(o.x, o.y, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) {
        float2 s = select(o >= 0.0, float2(1.0, 1.0), float2(-1.0, -1.0));
        n.xy = (1.0 - abs(o.yx)) * s;
    }
    return normalize(n);
}

// Exact IEC 61966-2-1 sRGB -> Linear channel decode.
public float srgbChannelToLinear(float c) {
    return (c <= 0.04045) ? (c / 12.92) : pow(max((c + 0.055) / 1.055, 0.0), 2.4);
}

public float3 srgbToLinear(float3 c) {
    return float3(
        srgbChannelToLinear(c.x),
        srgbChannelToLinear(c.y),
        srgbChannelToLinear(c.z)
    );
}

// Decodes IEC sRGB8 RGB to linear reflectance while keeping AO/alpha strictly linear.
public float4 unpackTintAO(uint word) {
    float3 srgb = float3(
        float(word & 0xFFu),
        float((word >> 8u) & 0xFFu),
        float((word >> 16u) & 0xFFu)
    ) / 255.0;
    float ao = float((word >> 24u) & 0xFFu) / 255.0;
    return float4(srgbToLinear(srgb), ao);
}

public uint unpackMaterialId(uint word) {
    return word & 0x0FFFu;
}

public uint unpackMaterialSub(uint word) {
    return (word >> 12u) & 0xFu;
}

public float unpackWindBend(uint word) {
    return float((word >> 16u) & 0xFFu) / 255.0;
}

public float unpackWindFlutter(uint word) {
    return float((word >> 24u) & 0xFFu) / 255.0;
}

public float3 applyWindWithBendPhase(
    float3 worldPos,
    uint materialWind,
    float4 windDirAndStrength,
    float timeSec,
    float bendWave,
    float phi
) {
    if (windDirAndStrength.w <= 1e-4 || (materialWind >> 16u) == 0u) {
        return worldPos;
    }
    float bend = unpackWindBend(materialWind);
    float flutter = unpackWindFlutter(materialWind);
    worldPos += windDirAndStrength.xyz * windDirAndStrength.w * (
        0.35 * bend * bendWave +
        0.045 * flutter * sin(11.0 * timeSec + phi + 3.0 * worldPos.y)
    );
    return worldPos;
}

public void computeWindPhase(
    uint variationSeed,
    float timeSec,
    out float phi,
    out float bendWave
) {
    phi = float(variationSeed & 1023u) * 0.006135923;
    bendWave = sin(1.6 * timeSec + phi);
}

public float3 applyWindDisplacement(
    float3 worldPos,
    uint materialWind,
    float4 windDirAndStrength,
    float timeSec,
    uint variationSeed
) {
    if (windDirAndStrength.w <= 1e-4 || (materialWind >> 16u) == 0u) {
        return worldPos;
    }
    float phi;
    float bendWave;
    computeWindPhase(variationSeed, timeSec, phi, bendWave);
    return applyWindWithBendPhase(
        worldPos,
        materialWind,
        windDirAndStrength,
        timeSec,
        bendWave,
        phi
    );
}

public float3 acesTonemap(float3 x) {
    float3 v = max(x, float3(0.0, 0.0, 0.0));
    return saturate((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14));
}

// Troy Sobotka's minimal Rec.709 AgX filmic tonemapper (linear HDR -> linear display).
public float3 agxTonemap(float3 hdr) {
    const float3x3 agxMat = float3x3(
        0.842479, 0.078434, 0.079224,
        0.042328, 0.878469, 0.079166,
        0.042375, 0.078434, 0.879143
    );
    const float3x3 agxInvMat = float3x3(
         1.1968790, -0.0980213, -0.0990301,
        -0.0528966,  1.1519027, -0.0989610,
        -0.0529707, -0.0980440,  1.1510736
    );
    float3 inset = mul(agxMat, max(hdr, float3(0.0, 0.0, 0.0)));
    float3 x = saturate((log2(max(inset, float3(1e-10, 1e-10, 1e-10))) + 12.47393) / 16.5);
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    float3 y = 15.5 * x4 * x2
             - 40.14 * x4 * x
             + 31.96 * x4
             - 6.868 * x2 * x
             + 0.4298 * x2
             + 0.1191 * x
             - 0.00232;
    float3 outVal = max(mul(agxInvMat, y), float3(0.0, 0.0, 0.0));
    return pow(outVal, float3(2.2, 2.2, 2.2));
}

public float3 decodeTangentNormalXY(float2 rg) {
    float2 xy = rg * 2.0 - 1.0;
    return normalize(float3(xy, sqrt(saturate(1.0 - dot(xy, xy)))));
}

public float3 linearToSrgb(float3 x) {
    float3 c = saturate(x);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, float3(0.0, 0.0, 0.0)), float3(1.0 / 2.4)) - 0.055;
    return select(c <= 0.0031308, lo, hi);
}

public float3 encodeDisplayColor(float3 hdr) {
    return linearToSrgb(agxTonemap(hdr * 1.15));
}

public float4 decodeQuatSnorm16(uint rotXY, uint rotZW) {
    float2 xy = unpackSnorm16x2(rotXY);
    float2 zw = unpackSnorm16x2(rotZW);
    float4 q = float4(xy.x, xy.y, zw.x, zw.y);
    float lenSq = dot(q, q);
    return (lenSq > 1e-8) ? (q * rsqrt(lenSq)) : float4(0.0, 0.0, 0.0, 1.0);
}

public float3 rotateByQuat(float4 q, float3 v) {
    float3 u = q.xyz;
    float3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

// Single source of truth for cluster vertex world-space transform + GPU wind,
// shared by vis_meshlet.slang and shade_visibility.slang so transforms never drift.
public float3 transformClusterVertex(
    ClusterVertex v,
    InstanceGpu inst,
    float4 windDirAndStrength,
    float timeSec
) {
    float4 q = decodeQuatSnorm16(inst.rotXY, inst.rotZW);
    float3 scaled = float3(v.px * inst.scaleX, v.py * inst.scaleY, v.pz * inst.scaleZ);
    float3 worldPos = rotateByQuat(q, scaled) + float3(inst.posX, inst.posY, inst.posZ);
    return applyWindDisplacement(
        worldPos,
        v.materialWind,
        windDirAndStrength,
        timeSec,
        inst.variationSeed
    );
}

public float4 decodeNormalCone(uint word) {
    int x = int(word << 24) >> 24;
    int y = int(word << 16) >> 24;
    int z = int(word << 8) >> 24;
    int c = int(word) >> 24;
    return clamp(float4(float(x), float(y), float(z), float(c)) / 127.0, -1.0, 1.0);
}

public float3 decodeNormalSnorm8x3(uint word) {
    float3 n = decodeNormalCone(word).xyz;
    float lenSq = dot(n, n);
    return (lenSq > 1e-10) ? (n * rsqrt(lenSq)) : float3(0.0, 1.0, 0.0);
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
