module abi;

// Vein shared GPU ABI — must match pkg/core/gpu_layout.blood byte-for-byte.
// Scalar 4-byte-aligned fields only: no float3, no bool, no implicit padding.

public static const uint MESHLET_MAX_VERTS = 64;
public static const uint MESHLET_MAX_TRIS = 124;
public static const uint NORMAL_CONE_DISABLED = 0x7F000000u;
public static const uint MESH_GRID_STRIDE_X = 1024u;

// Material IDs packed into ClusterVertex.materialWind (bits 0..11).
public static const uint MAT_TERRAIN = 0u;
public static const uint MAT_BARK = 1u;
public static const uint MAT_FOLIAGE = 2u;
public static const uint MAT_ROCK = 3u;
public static const uint MAT_MOSS = 4u;
public static const uint MAT_FERN = 5u;
public static const uint MAT_CHARACTER = 6u;
public static const uint MAT_WATER = 7u;
public static const uint MAT_HORIZON = 8u;

// Atmospheric lighting & photographic grading moods.
public static const uint MOOD_GOLDEN = 0u;
public static const uint MOOD_OVERCAST = 1u;
public static const uint MOOD_NOON = 2u;
public static const uint MOOD_DUSK = 3u;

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

// 384 bytes — Deferred shading, CSM, and atmospheric uniforms
public struct ShadeUniforms {
    public column_major float4x4 viewProj;           //   0 (64B)
    public float4 sunDirAndIntensity;                //  64 (16B)
    public float4 skyColorAndAmbient;                //  80 (16B)
    public float4 cameraPosAndTime;                  //  96 (16B) xyz = camera world pos, w = timeSec
    public float4 windDirAndStrength;                // 112 (16B) xyz = unit horizontal wind dir, w = wind strength 0..1.5
    public float4 fogColorAndGroundY;                // 128 (16B) rgb = linear fog color, w = ground elevation Y
    public uint screenWidth;                         // 144 (4B)
    public uint screenHeight;                        // 148 (4B)
    public uint debugView;                           // 152 (4B) 0=shaded, 1=clusterId, 2=lodLevel, 3=depth, 4=normals, 5=vertexAO
    public float nearPlane;                          // 156 (4B)
    public column_major float4x4 lightVP[3];         // 160 (192B) 3 x Reverse-Z ortho cascade view-projection
    public float4 cascadeSplits;                     // 352 (16B) xyz = 20, 90, 400; w = enableCSM (0 or 1)
    public float4 cascadeTexelDepthScale;            // 368 (16B) xyz = texelWorld / depthRange; w = shadowMapSize
};

// 64 bytes — M9 Voxel GI clipmap & Froxel volumetric fog uniforms
public struct M9Uniforms {
    public float4 originSize[2]; //   0 (32B) xyz minimum snapped to voxel size, w = voxel metres (0.5m / 2.0m)
    public float4 fogParams;     //  32 (16B) near, far, density, albedo
    public uint4 control;        //  48 (16B) x=frame, y=enableGI, z=enableFog, w=reset
};

// 16 bytes — Bloom pyramid downsample/upsample uniforms
public struct BloomUniforms {
    public float2 invSourceSize;  // 0 (8B)
    public uint2 destinationSize; // 8 (8B)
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

// Sun elevation spectral tint shared across direct shading, clouds, GI, and froxels.
public float3 evaluateSunTint(float sunY) {
    float golden = 1.0 - smoothstep(0.18, 0.62, sunY);
    float dusk = 1.0 - smoothstep(0.04, 0.22, sunY);
    float3 tint = lerp(float3(1.00, 0.975, 0.935), float3(1.12, 0.835, 0.570), golden);
    return lerp(tint, float3(1.28, 0.605, 0.285), dusk);
}

// Post-AgX, pre-sRGB photographic look grade in display-linear RGB:
// monotonic contrast S-curve, luminance-normalized split-toning, chroma-protected
// saturation, and luminance-preserving gamut compression.
public float3 applyPhotographicGrade(float3 mappedRgb, uint mood) {
    float3 rgb = saturate(mappedRgb);
    const float3 W = float3(0.2126, 0.7152, 0.0722);
    float Y = saturate(dot(rgb, W));
    if (Y <= 1e-6) {
        return float3(0.0, 0.0, 0.0);
    }

    float3 shadowTint = float3(0.954, 0.997, 1.066);
    float3 lightTint  = float3(1.048, 1.008, 0.932);
    float k = 0.105;
    float moodSat = 1.045;
    if (mood == MOOD_OVERCAST) {
        shadowTint = float3(0.952, 1.012, 1.052);
        lightTint  = float3(0.986, 1.010, 1.016);
        k = 0.085;
        moodSat = 1.085;
    } else if (mood == MOOD_NOON) {
        shadowTint = float3(0.978, 1.000, 1.028);
        lightTint  = float3(1.012, 1.002, 0.982);
        k = 0.075;
        moodSat = 1.025;
    } else if (mood == MOOD_DUSK) {
        shadowTint = float3(0.918, 0.960, 1.115);
        lightTint  = float3(1.078, 1.002, 0.884);
        k = 0.110;
        moodSat = 1.055;
    }

    float Yc = saturate(Y + k * Y * (1.0 - Y) * (2.0 * Y - 1.0));
    float shadowW = 1.0 - smoothstep(0.025, 0.32, Y);
    float lightW = smoothstep(0.32, 0.82, Y);
    float3 splitMul = lerp(float3(1.0, 1.0, 1.0), shadowTint, shadowW)
                    * lerp(float3(1.0, 1.0, 1.0), lightTint, lightW);

    float3 c = rgb * splitMul;
    c *= Yc / max(dot(c, W), 1e-6);

    float chroma = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float effSat = 1.0 + (moodSat - 1.0) * (1.0 - smoothstep(0.18, 0.55, chroma));
    float3 d = (c - float3(Yc, Yc, Yc)) * effSat;

    float3 upper = select(d > 1e-6, (1.0 - Yc) / max(d, float3(1e-6, 1e-6, 1e-6)), float3(1.0, 1.0, 1.0));
    float3 lower = select(d < -1e-6, Yc / max(-d, float3(1e-6, 1e-6, 1e-6)), float3(1.0, 1.0, 1.0));
    float3 perChan = min(upper, lower);
    float limit = min(perChan.r, min(perChan.g, perChan.b));
    return saturate(float3(Yc, Yc, Yc) + d * saturate(limit));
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

// Single-scattering physical sky (Rayleigh + Mie + Ozone) + optional solar disk.
// Optical depth coefficients:
//   Rayleigh r = (0.046, 0.108, 0.265)
//   Mie      b = 0.024 (Henyey-Greenstein g = 0.76)
//   Ozone    o = (0.003, 0.009, 0.0004)
//   Air mass m(v) = 1 / sqrt(max(v.y, 0)^2 + 0.0016)
float3 evaluatePhysicalSkyCore(float3 rayDir, float3 sunDir, float sunIntensity, bool includeSunDisk) {
    float rayLenSq = dot(rayDir, rayDir);
    float3 v = (rayLenSq > 1e-10) ? (rayDir * rsqrt(rayLenSq)) : float3(0.0, 1.0, 0.0);
    float sunLenSq = dot(sunDir, sunDir);
    float3 l = (sunLenSq > 1e-10) ? (sunDir * rsqrt(sunLenSq)) : float3(0.0, 1.0, 0.0);

    const float3 r = float3(0.046, 0.108, 0.265);
    const float b = 0.024;
    const float3 o = float3(0.003, 0.009, 0.0004);
    const float g = 0.76;
    const float g2 = g * g;

    float vy = max(v.y, 0.0);
    float ly = max(l.y, 0.0);
    float mV = rsqrt(vy * vy + 0.0016);
    float mS = rsqrt(ly * ly + 0.0016);

    float3 betaExt = r + float3(b, b, b) + o;
    float3 tauV = betaExt * mV;
    float3 tauS = betaExt * mS;

    float3 delta = tauV - tauS;
    float3 safeDelta = select(abs(delta) < 1e-4, float3(1.0, 1.0, 1.0), delta);
    float3 intFactor = select(
        abs(delta) < 1e-4,
        1.0 - 0.5 * delta,
        (1.0 - exp(-clamp(delta, -80.0, 80.0))) / safeDelta
    );
    float3 scatterPath = mV * exp(-min(tauS, float3(80.0, 80.0, 80.0))) * intFactor;

    float cosTheta = clamp(dot(v, l), -1.0, 1.0);
    float phaseR = 0.05968310366 * (1.0 + cosTheta * cosTheta); // 3 / (16 * pi)
    float k = 1.0 + g2 - 2.0 * g * cosTheta;
    float phaseM = (1.0 - g2) / (12.56637061 * k * sqrt(k));

    float sunVis = smoothstep(-0.12, 0.04, l.y);
    float sunIrrad = max(sunIntensity, 0.0) * 12.56637061 * sunVis;
    float3 inscatter = sunIrrad * scatterPath * (r * phaseR + float3(b, b, b) * phaseM);

    float3 tv = exp(-min(tauV, float3(80.0, 80.0, 80.0)));
    float3 tsHalf = exp(-min(tauS * 0.5, float3(80.0, 80.0, 80.0)));
    float3 multiScatter = (1.0 - tv) * tsHalf * float3(0.06, 0.09, 0.14) * max(sunIntensity, 0.0) * sunVis;

    float3 solarDisk = float3(0.0, 0.0, 0.0);
    if (includeSunDisk) {
        float horizonMask = smoothstep(-0.02, 0.02, v.y);
        float diskMask = smoothstep(0.9994, 0.99985, cosTheta) * horizonMask * sunVis;
        solarDisk = diskMask * tv * float3(1.0, 0.96, 0.90) * max(sunIntensity, 0.0) * 12.0;
    }

    float3 sky = inscatter + multiScatter + solarDisk;
    if (v.y < 0.0) {
        float below = saturate(-v.y * 4.0);
        sky = lerp(sky, sky * float3(0.45, 0.48, 0.42), below);
    }
    return max(sky, float3(0.0, 0.0, 0.0));
}

public float3 evaluatePhysicalSky(float3 rayDir, float3 sunDir, float sunIntensity) {
    return evaluatePhysicalSkyCore(rayDir, sunDir, sunIntensity, true);
}

public float3 evaluatePhysicalSkyNoSunDisk(float3 rayDir, float3 sunDir, float sunIntensity) {
    return evaluatePhysicalSkyCore(rayDir, sunDir, sunIntensity, false);
}

// Weather-aware sky: CIE diffuse overcast luminance dome for MOOD_OVERCAST,
// Rayleigh+Mie+Ozone physical sky for clear/golden/dusk moods.
public float3 evaluateWeatherSky(
    float3 rayDir,
    float3 sunDir,
    float sunIntensity,
    float3 skyRGB,
    uint mood,
    bool includeSunDisk
) {
    if (mood == MOOD_OVERCAST) {
        float rayLenSq = dot(rayDir, rayDir);
        float3 v = (rayLenSq > 1e-10) ? (rayDir * rsqrt(rayLenSq)) : float3(0.0, 1.0, 0.0);
        float mu = saturate(v.y);
        float dome = (1.0 + 2.0 * mu) / 3.0;
        float3 sky = max(skyRGB, float3(0.0, 0.0, 0.0)) * (0.65 + 0.75 * dome);
        if (v.y < 0.0) {
            float below = saturate(-v.y * 4.0);
            sky = lerp(sky, sky * float3(0.45, 0.48, 0.42), below);
        }
        return max(sky, float3(0.0, 0.0, 0.0));
    }
    return evaluatePhysicalSkyCore(rayDir, sunDir, sunIntensity, includeSunDisk);
}

// Height-integrated analytical optical depth factor phi(x) = (1 - exp(-x)) / x
// with Taylor expansion near zero and clamped exponent to avoid FP32 overflow.
float opticalDepthPhi(float x) {
    float xc = clamp(x, -12.0, 20.0);
    if (abs(xc) < 1e-3) {
        return 1.0 - 0.5 * xc + (xc * xc) * (1.0 / 6.0);
    }
    return (1.0 - exp(-xc)) / xc;
}

// Height-integrated PNW aerial transmittance (Rayleigh + maritime aerosol + low valley mist)
// starting at altitude h0 above groundY along unit rayDir over distance tailDist (meters).
public float3 evaluateAlpineAerialTransmittance(float h0, float rayDirY, float tailDist) {
    if (tailDist <= 1e-4) {
        return float3(1.0, 1.0, 1.0);
    }
    float h = max(h0, 0.0);
    float I_R = exp(-h * (1.0 / 8000.0)) * tailDist * opticalDepthPhi(rayDirY * tailDist * (1.0 / 8000.0));
    float I_M = exp(-h * (1.0 / 420.0))  * tailDist * opticalDepthPhi(rayDirY * tailDist * (1.0 / 420.0));
    float I_V = exp(-h * (1.0 / 85.0))   * tailDist * opticalDepthPhi(rayDirY * tailDist * (1.0 / 85.0));

    const float3 betaR = float3(0.046, 0.108, 0.265) / 5200.0;
    const float3 betaM = float3(0.000234, 0.000220, 0.000202);
    const float3 betaV = float3(0.000122, 0.000126, 0.000133);

    float3 tau = max(betaR * I_R + betaM * I_M + betaV * I_V, float3(0.0, 0.0, 0.0));
    return exp(-min(tau, float3(80.0, 80.0, 80.0)));
}

public float evaluateAlpineAirlightGain(float dist) {
    return lerp(0.22, 1.0, smoothstep(500.0, 2600.0, dist));
}

// 37-degree 2D rotation for anti-tiling and organic multi-octave noise.
public float2 rotate37(float2 p) {
    const float cos37 = 0.79863551;
    const float sin37 = 0.60181502;
    return float2(cos37 * p.x - sin37 * p.y, sin37 * p.x + cos37 * p.y);
}

uint pcgHashU32(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float latticeHash2D(int2 p) {
    uint h = pcgHashU32(uint(p.x) ^ pcgHashU32(uint(p.y)));
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// Fast integer-lattice 2D value noise returning [0, 1] with cubic Hermite interpolation (no sin() hash).
public float valueNoise2D(float2 p) {
    float2 fl = floor(p);
    int2 i = int2(fl);
    float2 f = p - fl;
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = latticeHash2D(i);
    float b = latticeHash2D(i + int2(1, 0));
    float c = latticeHash2D(i + int2(0, 1));
    float d = latticeHash2D(i + int2(1, 1));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

// Rationalized 80 km curved sky-dome intersection distance avoiding zenith cancellation.
float domeDistance(float ry, float altitudeAboveCam) {
    const float domeRadius = 80000.0;
    float b = domeRadius * max(ry, 0.0);
    float h = max(altitudeAboveCam, 1.0);
    float c = h * (2.0 * domeRadius + h);
    return c / max(sqrt(b * b + c) + b, 1e-4);
}

// Analytical 2-layer PNW cloud deck (1650 m altostratus banks + 6800 m cirrus streaks, 4 noise evals).
public float3 evaluateCloudDeck(
    float3 sky,
    float3 R,
    float3 L,
    float intensity,
    float4 cameraPosAndTime
) {
    float3 safeSky = max(sky, float3(0.0, 0.0, 0.0));
    if (R.y <= 0.010) {
        return safeSky;
    }

    float timeSec = cameraPosAndTime.w;
    float lowDist = domeDistance(R.y, max(1650.0 - cameraPosAndTime.y, 1.0));
    float2 lowPos = cameraPosAndTime.xz + R.xz * lowDist;
    float2 lowUv = lowPos * 0.00042 + float2(timeSec * 0.0028, timeSec * 0.0011);
    float lowN0 = valueNoise2D(lowUv);
    float lowN1 = valueNoise2D(rotate37(lowUv) * 2.17 + float2(13.7, 7.3) + float2(timeSec * 0.0042, -timeSec * 0.0018));
    float lowCloud = smoothstep(0.46, 0.78, lowN0 * 0.65 + lowN1 * 0.35);

    float highDist = domeDistance(R.y, max(6800.0 - cameraPosAndTime.y, 1.0));
    float2 highPos = cameraPosAndTime.xz + R.xz * highDist;
    float2 highUv = rotate37(highPos * 0.00018) * float2(0.55, 2.15) + float2(timeSec * 0.0016, timeSec * 0.0006);
    float highN0 = valueNoise2D(highUv);
    float highN1 = valueNoise2D(rotate37(highUv) * 2.05 + float2(29.1, 41.3));
    float cirrus = smoothstep(0.54, 0.86, highN0 * 0.62 + highN1 * 0.38) * 0.42;

    const float g = 0.76;
    const float g2 = g * g;
    float cosTheta = clamp(dot(R, L), -1.0, 1.0);
    float k = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    float hg = min((1.0 - g2) / (12.56637061 * k * sqrt(k)), 2.5);

    float sunVis = smoothstep(-0.08, 0.08, L.y);
    float safeIntensity = max(intensity, 0.0);
    float sunIrrad = safeIntensity * sunVis;
    float golden = 1.0 - smoothstep(0.05, 0.42, L.y);
    float3 warmDay = float3(1.00, 0.96, 0.90);
    float3 warmGolden = float3(1.18, 0.76, 0.44);
    float3 sunTint = lerp(warmDay, warmGolden, golden);

    float edge = 4.0 * lowCloud * (1.0 - lowCloud);
    float3 slateShadow = float3(0.11, 0.15, 0.21) * safeIntensity * (0.20 + 0.80 * sunVis);
    float underside = saturate(1.0 - lowCloud * 0.65) * (0.35 + 0.65 * saturate(cosTheta * 0.5 + 0.5));
    float3 lowColor = slateShadow * (0.55 + 0.45 * (1.0 - lowCloud))
        + sunTint * sunIrrad * (0.28 * underside + 0.42 * edge * hg);

    float3 cirrusColor = float3(0.16, 0.20, 0.26) * safeIntensity * (0.20 + 0.80 * sunVis)
        + sunTint * sunIrrad * (0.22 + 0.18 * hg);

    float horizon = smoothstep(0.010, 0.11, R.y);
    float cirrusAlpha = saturate(cirrus * horizon * 0.75);
    float lowAlpha = saturate(lowCloud * horizon * 0.86);

    float3 outSky = lerp(safeSky, max(cirrusColor, float3(0.0, 0.0, 0.0)), cirrusAlpha);
    outSky = lerp(outSky, max(lowColor, float3(0.0, 0.0, 0.0)), lowAlpha);
    return max(outSky, float3(0.0, 0.0, 0.0));
}

// Weather-aware 2-layer PNW cloud deck adapting coverage, opacity, and sun tint per mood.
public float3 evaluateWeatherCloudDeck(
    float3 sky,
    float3 R,
    float3 L,
    float intensity,
    float3 skyRGB,
    float4 cameraPosAndTime,
    uint mood
) {
    float3 safeSky = max(sky, float3(0.0, 0.0, 0.0));
    if (R.y <= 0.010) {
        return safeSky;
    }

    float timeSec = cameraPosAndTime.w;
    float lowDist = domeDistance(R.y, max(1650.0 - cameraPosAndTime.y, 1.0));
    float2 lowPos = cameraPosAndTime.xz + R.xz * lowDist;
    float2 lowUv = lowPos * 0.00042 + float2(timeSec * 0.0028, timeSec * 0.0011);
    float lowN0 = valueNoise2D(lowUv);
    float lowN1 = valueNoise2D(rotate37(lowUv) * 2.17 + float2(13.7, 7.3) + float2(timeSec * 0.0042, -timeSec * 0.0018));
    float lowBlend = lowN0 * 0.65 + lowN1 * 0.35;
    float horizon = smoothstep(0.010, 0.11, R.y);

    if (mood == MOOD_OVERCAST) {
        float lowCloud = smoothstep(0.08, 0.42, lowBlend);
        float thicknessMod = lerp(1.08, 0.86, smoothstep(0.12, 0.88, lowBlend));
        float3 baseCloud = lerp(safeSky, max(skyRGB, float3(0.0, 0.0, 0.0)) * (0.68 + 0.56 * saturate(R.y)), 0.35);
        float3 stratoColor = baseCloud * thicknessMod;
        float lowAlpha = saturate(lowCloud * horizon * 0.98);
        return max(lerp(safeSky, max(stratoColor, float3(0.0, 0.0, 0.0)), lowAlpha), float3(0.0, 0.0, 0.0));
    }

    float lowLo = 0.46;
    float lowHi = 0.78;
    float lowMaxOpacity = 0.86;
    if (mood == MOOD_NOON) {
        lowLo = 0.61;
        lowHi = 0.88;
        lowMaxOpacity = 0.72;
    } else if (mood == MOOD_DUSK) {
        lowLo = 0.42;
        lowHi = 0.75;
        lowMaxOpacity = 0.83;
    }
    float lowCloud = smoothstep(lowLo, lowHi, lowBlend);

    float highDist = domeDistance(R.y, max(6800.0 - cameraPosAndTime.y, 1.0));
    float2 highPos = cameraPosAndTime.xz + R.xz * highDist;
    float2 highUv = rotate37(highPos * 0.00018) * float2(0.55, 2.15) + float2(timeSec * 0.0016, timeSec * 0.0006);
    float highN0 = valueNoise2D(highUv);
    float highN1 = valueNoise2D(rotate37(highUv) * 2.05 + float2(29.1, 41.3));
    float cirrus = smoothstep(0.54, 0.86, highN0 * 0.62 + highN1 * 0.38) * 0.42;

    const float g = 0.76;
    const float g2 = g * g;
    float cosTheta = clamp(dot(R, L), -1.0, 1.0);
    float k = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    float hg = min((1.0 - g2) / (12.56637061 * k * sqrt(k)), 2.5);

    float sunVis = smoothstep(-0.08, 0.08, L.y);
    float safeIntensity = max(intensity, 0.0);
    float sunIrrad = safeIntensity * sunVis;
    float3 sunTint = evaluateSunTint(L.y);

    float edge = 4.0 * lowCloud * (1.0 - lowCloud);
    float3 slateShadow = float3(0.11, 0.15, 0.21) * safeIntensity * (0.20 + 0.80 * sunVis);
    float underside = saturate(1.0 - lowCloud * 0.65) * (0.35 + 0.65 * saturate(cosTheta * 0.5 + 0.5));
    float3 lowColor = slateShadow * (0.55 + 0.45 * (1.0 - lowCloud))
        + sunTint * sunIrrad * (0.28 * underside + 0.42 * edge * hg);

    float3 cirrusColor = float3(0.16, 0.20, 0.26) * safeIntensity * (0.20 + 0.80 * sunVis)
        + sunTint * sunIrrad * (0.22 + 0.18 * hg);

    float cirrusAlpha = saturate(cirrus * horizon * 0.75);
    float lowAlpha = saturate(lowCloud * horizon * lowMaxOpacity);

    float3 outSky = lerp(safeSky, max(cirrusColor, float3(0.0, 0.0, 0.0)), cirrusAlpha);
    outSky = lerp(outSky, max(lowColor, float3(0.0, 0.0, 0.0)), lowAlpha);
    return max(outSky, float3(0.0, 0.0, 0.0));
}

// Single-tap 3-cascade Reverse-Z CSM lookup shared by voxel GI injection and froxel volumetrics.
public float sampleCsmSingleTap(
    float3 worldPos,
    float3 geomN,
    float viewDepth,
    ShadeUniforms uShade,
    Texture2DArray<float> gShadowMap,
    SamplerComparisonState gShadowCmp
) {
    if (uShade.cascadeSplits.w < 0.5) {
        return 1.0;
    }

    float s0 = uShade.cascadeSplits.x;
    float s1 = uShade.cascadeSplits.y;
    float s2 = uShade.cascadeSplits.z;
    if (viewDepth >= s2) {
        return 1.0;
    }

    int c = (viewDepth < s0) ? 0 : ((viewDepth < s1) ? 1 : 2);
    float4 lc = mul(uShade.lightVP[c], float4(worldPos, 1.0));
    float3 lndc = lc.xyz / max(abs(lc.w), 1e-6);
    float2 uv = lndc.xy * float2(0.5, -0.5) + 0.5;
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || lndc.z <= 0.0 || lndc.z >= 1.0) {
        return 1.0;
    }

    float texelDepthScale = (c == 0)
        ? uShade.cascadeTexelDepthScale.x
        : ((c == 1) ? uShade.cascadeTexelDepthScale.y : uShade.cascadeTexelDepthScale.z);

    float bias = texelDepthScale * 1.5;
    float nLenSq = dot(geomN, geomN);
    if (nLenSq > 1e-6) {
        float3 n = geomN * rsqrt(nLenSq);
        float sunLenSq = dot(uShade.sunDirAndIntensity.xyz, uShade.sunDirAndIntensity.xyz);
        float3 l = (sunLenSq > 1e-10)
            ? (uShade.sunDirAndIntensity.xyz * rsqrt(sunLenSq))
            : float3(0.0, 1.0, 0.0);
        float nL = saturate(dot(n, l));
        float slopeBias = clamp(sqrt(saturate(1.0 - nL * nL)) / max(nL, 0.15), 0.0, 3.0);
        bias = texelDepthScale * (1.25 + 1.5 * slopeBias);
    }

    float zCmp = saturate(lndc.z + bias);
    return gShadowMap.SampleCmpLevelZero(gShadowCmp, float3(uv, float(c)), zCmp);
}
