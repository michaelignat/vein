import abi;

// Visibility buffer deferred shading with analytical perspective-correct barycentrics,
// GPU wind sync, multi-material forest micro-detail, backlit foliage SSS,
// Reverse-Z SSAO x baked vertex AO, hemispherical sky + forest bounce, exponential height fog,
// ACES filmic tonemapping + sRGB output, and 6 agent diagnostic views
// (0=shaded, 1=clusterId, 2=lodLevel, 3=depth, 4=normals, 5=vertexAO).

struct ShadeUniforms {
    column_major float4x4 viewProj;
    float4 sunDirAndIntensity;
    float4 skyColorAndAmbient;
    float4 cameraPosAndTime;   // xyz = camera world pos, w = timeSec
    float4 windDirAndStrength; // xyz = unit horizontal wind dir, w = wind strength 0..1.5
    float4 fogColorAndGroundY; // rgb = linear fog color, w = ground elevation Y
    uint screenWidth;
    uint screenHeight;
    uint debugView; // 0=shaded, 1=clusterId, 2=lodLevel, 3=depth, 4=normals, 5=vertexAO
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

float det2(float2 u, float2 v) {
    return u.x * v.y - u.y * v.x;
}

float hash21(float2 p) {
    float3 p3 = frac(float3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float hash31(float3 p) {
    float3 p3 = frac(p * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return frac((p3.x + p3.y) * p3.z);
}

float valueNoise2D(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float valueNoise3D(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + float3(0.0, 0.0, 0.0));
    float n100 = hash31(i + float3(1.0, 0.0, 0.0));
    float n010 = hash31(i + float3(0.0, 1.0, 0.0));
    float n110 = hash31(i + float3(1.0, 1.0, 0.0));
    float n001 = hash31(i + float3(0.0, 0.0, 1.0));
    float n101 = hash31(i + float3(1.0, 0.0, 1.0));
    float n011 = hash31(i + float3(0.0, 1.0, 1.0));
    float n111 = hash31(i + float3(1.0, 1.0, 1.0));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

float fbm2D(float2 p) {
    return 0.65 * valueNoise2D(p) + 0.35 * valueNoise2D(p * 2.13 + float2(17.3, 9.7));
}

float fbm3D(float3 p) {
    return 0.65 * valueNoise3D(p) + 0.35 * valueNoise3D(p * 2.07 + float3(13.1, 7.4, 5.9));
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
        if (uShade.debugView != 0u) {
            gOutHdr[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
            return;
        }
        // Sky background (Reverse-Z clear value is 0.0): derive view ray elevation from
        // viewProj so the sky smoothly meets fogColorAndGroundY.rgb at the true horizon.
        float2 skyUv = (float2(tid.xy) + 0.5) / float2(float(uShade.screenWidth), float(uShade.screenHeight));
        float2 skyNdc = float2(skyUv.x * 2.0 - 1.0, 1.0 - skyUv.y * 2.0);
        float3 r0 = uShade.viewProj[0].xyz;
        float3 r1 = uShade.viewProj[1].xyz;
        float3 r3 = uShade.viewProj[3].xyz;
        float3 rawRay = cross(r1 - skyNdc.y * r3, r0 - skyNdc.x * r3);
        float rayLenSq = dot(rawRay, rawRay);
        float elev;
        if (rayLenSq > 1e-10) {
            if (dot(rawRay, r3) < 0.0) {
                rawRay = -rawRay;
            }
            elev = saturate(rawRay.y * rsqrt(rayLenSq));
        } else {
            elev = saturate(1.0 - skyUv.y);
        }
        float skyBlend = smoothstep(0.0, 0.55, elev);
        float3 zenithSky = uShade.skyColorAndAmbient.rgb * 0.9;
        float3 horizonSky = uShade.fogColorAndGroundY.rgb;
        float3 skyHdr = lerp(horizonSky, zenithSky, skyBlend);
        gOutHdr[tid.xy] = float4(linearToSrgb(acesTonemap(skyHdr * 1.15)), 1.0);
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

    // Fetch triangle vertices and replay the exact shared transformClusterVertex + GPU wind.
    uint3 tri = unpackTriangleU8x3(gTriangles[cl.triangleOffset + triId]);
    ClusterVertex v0 = gVertices[cl.vertexOffset + tri.x];
    ClusterVertex v1 = gVertices[cl.vertexOffset + tri.y];
    ClusterVertex v2 = gVertices[cl.vertexOffset + tri.z];

    float3 w0 = transformClusterVertex(v0, inst, uShade.windDirAndStrength, uShade.cameraPosAndTime.w);
    float3 w1 = transformClusterVertex(v1, inst, uShade.windDirAndStrength, uShade.cameraPosAndTime.w);
    float3 w2 = transformClusterVertex(v2, inst, uShade.windDirAndStrength, uShade.cameraPosAndTime.w);

    float4 c0 = mul(uShade.viewProj, float4(w0, 1.0));
    float4 c1 = mul(uShade.viewProj, float4(w1, 1.0));
    float4 c2 = mul(uShade.viewProj, float4(w2, 1.0));

    // Analytical perspective-correct barycentrics via homogeneous 2D determinants (no ddx/ddy).
    float2 pixelUv = (float2(tid.xy) + 0.5) / float2(float(uShade.screenWidth), float(uShade.screenHeight));
    float2 ndcP = float2(pixelUv.x * 2.0 - 1.0, 1.0 - pixelUv.y * 2.0);
    float2 a = c0.xy - ndcP * c0.w;
    float2 b = c1.xy - ndcP * c1.w;
    float2 c = c2.xy - ndcP * c2.w;

    float3 h = float3(det2(b, c), det2(c, a), det2(a, b));
    float D = h.x + h.y + h.z;
    float3 beta = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    if (abs(D) >= 1e-8) {
        float3 rawBeta = h / D;
        float3 clampedBeta = max(rawBeta, float3(0.0, 0.0, 0.0));
        float betaSum = clampedBeta.x + clampedBeta.y + clampedBeta.z;
        if (betaSum > 1e-6) {
            beta = clampedBeta / betaSum;
        }
    }

    // Perspective-correct interpolation of world position, octahedral normal, and tint/AO.
    float3 worldPos = beta.x * w0 + beta.y * w1 + beta.z * w2;

    float4 q = decodeQuatSnorm16(inst.rotXY, inst.rotZW);
    float3 n0 = decodeNormalOct16(v0.packedNormal);
    float3 n1 = decodeNormalOct16(v1.packedNormal);
    float3 n2 = decodeNormalOct16(v2.packedNormal);
    float3 localN = beta.x * n0 + beta.y * n1 + beta.z * n2;

    float3 rawScale = float3(inst.scaleX, inst.scaleY, inst.scaleZ);
    float3 safeScale = select(abs(rawScale) > 1e-5, rawScale, select(rawScale < 0.0, float3(-1e-5), float3(1e-5)));
    float3 invScaledN = localN / safeScale;
    float invScaledLenSq = dot(invScaledN, invScaledN);
    float3 unitLocalN = (invScaledLenSq > 1e-12) ? (invScaledN * rsqrt(invScaledLenSq)) : float3(0.0, 1.0, 0.0);
    // Unit quaternion rotation preserves length; no second normalize needed.
    float3 worldN = rotateByQuat(q, unitLocalN);

    float4 ta0 = unpackTintAO(v0.tintAO);
    float4 ta1 = unpackTintAO(v1.tintAO);
    float4 ta2 = unpackTintAO(v2.tintAO);
    float4 tintAO = saturate(beta.x * ta0 + beta.y * ta1 + beta.z * ta2);
    float3 vertexTint = tintAO.rgb;
    float vertexAO = tintAO.a;

    uint dominantMatWind = (beta.x >= beta.y && beta.x >= beta.z)
        ? v0.materialWind
        : ((beta.y >= beta.z) ? v1.materialWind : v2.materialWind);
    uint matId = unpackMaterialId(dominantMatWind);

    float3 toCam = uShade.cameraPosAndTime.xyz - worldPos;
    float dist = length(toCam);
    float3 V = (dist > 1e-5) ? (toCam / dist) : float3(0.0, 0.0, 1.0);

    // Orient two-sided foliage normal toward viewer.
    bool isTwoSidedFoliage = (matId == MAT_FOLIAGE || matId == MAT_FERN);
    if (isTwoSidedFoliage && dot(worldN, V) < 0.0) {
        worldN = -worldN;
    }

    if (uShade.debugView == 4u) {
        gOutHdr[tid.xy] = float4(worldN * 0.5 + 0.5, 1.0);
        return;
    }
    if (uShade.debugView == 5u) {
        gOutHdr[tid.xy] = float4(vertexAO, vertexAO, vertexAO, 1.0);
        return;
    }

    // Multi-material procedural micro-detail and surface parameters.
    float3 albedo = vertexTint;
    float roughness = 0.78;
    float specStrength = 0.06;
    float microAO = 1.0;
    float3 mossSheen = float3(0.0, 0.0, 0.0);
    float instVar = float(inst.variationSeed & 0xFFu) / 255.0;

    if (matId == MAT_TERRAIN) {
        // Rich forest floor variation: damp moss patches, pine-needle loam, and fine litter grain.
        float macroPatch = fbm2D(worldPos.xz * 0.28);
        float fineLitter = valueNoise2D(worldPos.xz * 2.4 + float2(3.7, 11.2));
        float slopeSoil = smoothstep(0.65, 0.92, worldN.y);
        float3 patchTint = lerp(float3(1.08, 0.95, 0.84), float3(0.84, 1.06, 0.84), macroPatch * slopeSoil);
        albedo *= patchTint * lerp(0.86, 1.14, fineLitter);
        microAO = lerp(0.88, 1.0, fineLitter);
        roughness = 0.92;
        specStrength = 0.04;
    } else if (matId == MAT_BARK) {
        // Procedural world-space bark furrow and vertical fiber grain modulation.
        float furrow = fbm3D(float3(worldPos.x * 8.5, worldPos.y * 1.35, worldPos.z * 8.5));
        float fiber = valueNoise3D(float3(worldPos.x * 24.0, worldPos.y * 4.0, worldPos.z * 24.0));
        float ridge = smoothstep(0.20, 0.80, furrow * 0.72 + fiber * 0.28);
        albedo *= lerp(0.52, 1.20, ridge) * lerp(0.92, 1.08, instVar);
        microAO = lerp(0.66, 1.0, ridge);
        roughness = lerp(0.94, 0.74, ridge);
        specStrength = 0.06;
    } else if (isTwoSidedFoliage) {
        // Canopy dapple (foliage) or frond micro-vein (fern) + per-instance tint variation.
        bool isFern = (matId == MAT_FERN);
        float pattern = valueNoise3D(worldPos * (isFern ? 6.5 : 3.4));
        float3 tintLo = isFern ? float3(0.92, 0.98, 0.88) : float3(0.91, 0.97, 0.92);
        float3 tintHi = isFern ? float3(1.08, 1.04, 0.92) : float3(1.09, 1.03, 0.90);
        albedo *= lerp(tintLo, tintHi, instVar) * lerp(0.84, 1.16, pattern);
        roughness = isFern ? 0.52 : 0.46;
        specStrength = isFern ? 0.11 : 0.14;
    } else if (matId == MAT_ROCK) {
        // Single-octave granite grain + trig micro-grain + upward-facing lichen.
        float grain = valueNoise3D(worldPos * 3.4);
        float microGrain = 0.5 + 0.5 * sin(worldPos.x * 23.0 + sin(worldPos.z * 19.0)) * cos(worldPos.y * 21.0 + worldPos.x * 7.0);
        float lichenWave = 0.5 + 0.5 * sin(worldPos.x * 2.1 + 1.3) * cos(worldPos.z * 1.9 + worldPos.y * 1.1);
        float lichenMask = smoothstep(0.52, 0.86, worldN.y) * smoothstep(0.35, 0.75, 0.6 * grain + 0.4 * lichenWave);
        albedo *= lerp(0.58, 1.00, grain) * lerp(0.84, 1.12, microGrain);
        float rockLuma = max(dot(albedo, float3(0.299, 0.587, 0.114)), 0.03);
        float3 lichenAlbedo = float3(0.042, 0.082, 0.020) * clamp(rockLuma * 5.0, 0.65, 1.35);
        albedo = lerp(albedo, lichenAlbedo, lichenMask * 0.42);
        microAO = lerp(0.76, 1.0, grain);
        roughness = lerp(lerp(0.42, 0.72, microGrain), 0.90, lichenMask);
        specStrength = lerp(0.14, 0.05, lichenMask);
    } else if (matId == MAT_MOSS) {
        // Organic clump variation + plush velvet grazing diffuse sheen.
        float clump = fbm3D(worldPos * 5.2);
        float tuft = valueNoise3D(worldPos * 16.0);
        albedo *= lerp(0.58, 0.98, clump) * lerp(0.86, 1.12, tuft);
        microAO = lerp(0.74, 1.0, clump);
        float velvet = pow(1.0 - saturate(dot(worldN, V)), 3.0);
        mossSheen = (albedo * 0.45 + float3(0.014, 0.036, 0.007)) * velvet;
        roughness = 0.95;
        specStrength = 0.02;
    } else {
        // MAT_CHARACTER and general opaque surfaces.
        roughness = 0.55;
        specStrength = 0.12;
    }

    // Directional sun + Blinn-Phong specular + backlit foliage subsurface transmission.
    float3 L = normalize(uShade.sunDirAndIntensity.xyz);
    float3 sunLight = float3(1.0, 0.95, 0.86) * uShade.sunDirAndIntensity.w;
    float ndl = saturate(dot(worldN, L));

    float3 H = L + V;
    float hLenSq = dot(H, H);
    float3 halfVec = (hLenSq > 1e-8) ? (H * rsqrt(hLenSq)) : worldN;
    float ndh = saturate(dot(worldN, halfVec));
    float specPower = lerp(96.0, 8.0, roughness * roughness);
    float specNorm = (specPower + 8.0) / 25.132741;
    float fresnel = 0.04 + 0.96 * pow(1.0 - saturate(dot(V, halfVec)), 5.0);

    float3 direct = albedo * sunLight * ndl;
    float3 specular = sunLight * (specStrength * fresnel * specNorm * pow(ndh, specPower) * ndl);

    float ssao = computeScreenSpaceAO(tid.xy, depth);
    float ao = saturate(ssao * vertexAO * microAO);

    float3 sss = float3(0.0, 0.0, 0.0);
    if (isTwoSidedFoliage) {
        float sssTerm = 0.68 * saturate(-dot(worldN, L)) * (0.28 + 0.72 * pow(saturate(dot(-L, V)), 5.0));
        float3 leafTint = albedo * float3(1.28, 1.38, 0.62);
        sss = leafTint * sunLight * sssTerm * lerp(0.45, 1.0, vertexAO);
    }

    // Hemispherical sky + forest-green ground bounce modulated by SSAO x baked vertex AO.
    float skyFactor = saturate(worldN.y * 0.5 + 0.5);
    float3 skyBounce = uShade.skyColorAndAmbient.rgb * (0.28 + 0.72 * skyFactor) * (0.48 + uShade.skyColorAndAmbient.w);
    float3 groundBounce = float3(0.05, 0.09, 0.03) * saturate(-worldN.y * 0.5 + 0.5);
    float3 ambient = albedo * (skyBounce + groundBounce) * ao;
    float3 sheen = mossSheen * (skyBounce + sunLight * (0.25 + 0.75 * ndl)) * ao;

    float3 litColor = direct + specular + sss + ambient + sheen;

    // Exponential height fog.
    float groundY = uShade.fogColorAndGroundY.w;
    float midY = 0.5 * (uShade.cameraPosAndTime.y + worldPos.y);
    float tau = 0.008 * dist * exp(-0.045 * max(midY - groundY, -20.0));
    float fogFactor = 1.0 - exp(-max(tau, 0.0));
    float3 hdrColor = lerp(litColor, uShade.fogColorAndGroundY.rgb, saturate(fogFactor));

    // Exposure + ACES filmic tonemapping + sRGB output.
    gOutHdr[tid.xy] = float4(linearToSrgb(acesTonemap(hdrColor * 1.15)), 1.0);
}
