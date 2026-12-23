import abi;

// Visibility buffer deferred shading with analytical perspective-correct barycentrics,
// GPU wind sync, multi-material forest micro-detail, energy-conserving GGX BRDF,
// 6-step Reverse-Z screen-space contact shadows, backlit foliage SSS,
// Reverse-Z SSAO x baked vertex AO, hemispherical sky + forest bounce,
// seamless Henyey-Greenstein Mie scattering + analytic height-fog integral,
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
    float nearPlane;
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

// Six-step Reverse-Z screen-space contact shadows reusing gDepth (zero new bindings).
float computeContactShadow(uint2 px, float3 P, float3 N, float3 L, float dist, float nL) {
    if (dist > 30.0 || nL <= 0.0) {
        return 1.0;
    }

    float nearZ = max(uShade.nearPlane, 1e-4);
    float j = frac(52.9829189 * frac(dot(float2(px), float2(0.06711056, 0.00583715))));

    float4 C = mul(uShade.viewProj, float4(P + N * 0.008, 1.0));
    float4 S = mul(uShade.viewProj, float4(L * 0.10, 0.0));
    float maxDz = max(0.085, abs(S.w) * 1.35);
    float2 res = float2(float(uShade.screenWidth), float(uShade.screenHeight));
    int2 maxPx = int2(int(uShade.screenWidth) - 1, int(uShade.screenHeight) - 1);

    float occ = 0.0;
    [unroll]
    for (int i = 0; i < 6; ++i) {
        float4 Q = C + S * (float(i) + 0.5 + j);
        if (Q.w <= nearZ) {
            break;
        }
        float2 uv = (Q.xy / Q.w) * float2(0.5, -0.5) + 0.5;
        if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) {
            break;
        }
        int2 p = clamp(int2(uv * res), int2(0, 0), maxPx);
        if (p.x == int(px.x) && p.y == int(px.y)) {
            continue;
        }
        float d = gDepth.Load(int3(p, 0));
        float dz = Q.w - nearZ / max(d, 1e-8);
        if (dz > 0.012 && dz < maxDz) {
            occ = 1.0 - float(i) * 0.12;
            break;
        }
    }
    return 1.0 - 0.85 * occ * (1.0 - smoothstep(18.0, 30.0, dist));
}

// Reconstruct unit world-space camera ray from viewProj for sky pixels.
float3 computeSkyRay(uint2 px) {
    float2 skyUv = (float2(px) + 0.5) / float2(float(uShade.screenWidth), float(uShade.screenHeight));
    float2 skyNdc = float2(skyUv.x * 2.0 - 1.0, 1.0 - skyUv.y * 2.0);
    float3 r0 = uShade.viewProj[0].xyz;
    float3 r1 = uShade.viewProj[1].xyz;
    float3 r3 = uShade.viewProj[3].xyz;
    float3 rawRay = cross(r1 - skyNdc.y * r3, r0 - skyNdc.x * r3);
    float rayLenSq = dot(rawRay, rawRay);
    if (rayLenSq > 1e-10) {
        if (dot(rawRay, r3) < 0.0) {
            rawRay = -rawRay;
        }
        return rawRay * rsqrt(rayLenSq);
    }
    return normalize(float3(0.0, saturate(1.0 - skyUv.y), -1.0));
}

// Shared Henyey-Greenstein Mie scattering + analytic height-fog integral for both sky and geometry.
// Pass dist < 0.0 for sky pixels so horizon radiance matches distant geometry identically.
float3 applyAtmosphere(float3 baseColor, float3 R, float dist, float3 L, float3 sunLight) {
    const float g = 0.76;
    const float g2 = g * g;
    float cosTheta = clamp(dot(R, L), -1.0, 1.0);
    float k = 1.0 + g2 - 2.0 * g * cosTheta;
    float HG = (1.0 - g2) / (12.56637061 * k * sqrt(k));
    float3 S = uShade.fogColorAndGroundY.rgb + 0.85 * sunLight * HG;

    float camAlt = max(uShade.cameraPosAndTime.y - uShade.fogColorAndGroundY.w, -20.0);
    float rho = 0.008 * exp(-0.045 * camAlt);

    float T;
    if (dist < 0.0) {
        float T_inf = (R.y > 0.0) ? exp(-rho / max(0.045 * R.y, 1e-6)) : 0.0;
        T = T_inf;
    } else {
        float x = 0.045 * R.y * dist;
        float integralFactor = (abs(x) < 0.001)
            ? (1.0 - 0.5 * x)
            : ((1.0 - exp(clamp(-x, -80.0, 40.0))) / x);
        float tau = max(rho * dist * integralFactor, 0.0);
        T = exp(-min(tau, 80.0));
    }

    return baseColor * T + S * (1.0 - T);
}

float4 encodeDisplayColor(float3 hdr) {
    return float4(linearToSrgb(acesTonemap(hdr * 1.15)), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadeVisibilityMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uShade.screenWidth || tid.y >= uShade.screenHeight) {
        return;
    }

    float sunLenSq = dot(uShade.sunDirAndIntensity.xyz, uShade.sunDirAndIntensity.xyz);
    float3 L = (sunLenSq > 1e-10)
        ? (uShade.sunDirAndIntensity.xyz * rsqrt(sunLenSq))
        : float3(0.0, 1.0, 0.0);
    float3 sunLight = float3(1.0, 0.95, 0.86) * uShade.sunDirAndIntensity.w;

    float depth = gDepth.Load(int3(tid.xy, 0));
    if (depth <= 0.0) {
        if (uShade.debugView != 0u) {
            gOutHdr[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
            return;
        }
        // Sky background (Reverse-Z clear value is 0.0) sharing the exact atmospheric integral.
        float3 R = computeSkyRay(tid.xy);
        float3 zenithSky = uShade.skyColorAndAmbient.rgb * 0.9;
        float3 skyHdr = applyAtmosphere(zenithSky, R, -1.0, L, sunLight);
        gOutHdr[tid.xy] = encodeDisplayColor(skyHdr);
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

    // Fetch triangle vertices and decode instance quaternion + wind bend phase ONCE per pixel.
    uint3 tri = unpackTriangleU8x3(gTriangles[cl.triangleOffset + triId]);
    ClusterVertex v0 = gVertices[cl.vertexOffset + tri.x];
    ClusterVertex v1 = gVertices[cl.vertexOffset + tri.y];
    ClusterVertex v2 = gVertices[cl.vertexOffset + tri.z];

    float4 q = decodeQuatSnorm16(inst.rotXY, inst.rotZW);
    float3 instPos = float3(inst.posX, inst.posY, inst.posZ);
    float3 rawScale = float3(inst.scaleX, inst.scaleY, inst.scaleZ);
    float timeSec = uShade.cameraPosAndTime.w;
    bool hasWind = (uShade.windDirAndStrength.w > 1e-4) &&
        (((v0.materialWind | v1.materialWind | v2.materialWind) >> 16u) != 0u);
    float phi = 0.0;
    float bendWave = 0.0;
    if (hasWind) {
        computeWindPhase(inst.variationSeed, timeSec, phi, bendWave);
    }

    float3 w0 = applyWindWithBendPhase(
        rotateByQuat(q, float3(v0.px, v0.py, v0.pz) * rawScale) + instPos,
        v0.materialWind, uShade.windDirAndStrength, timeSec, bendWave, phi
    );
    float3 w1 = applyWindWithBendPhase(
        rotateByQuat(q, float3(v1.px, v1.py, v1.pz) * rawScale) + instPos,
        v1.materialWind, uShade.windDirAndStrength, timeSec, bendWave, phi
    );
    float3 w2 = applyWindWithBendPhase(
        rotateByQuat(q, float3(v2.px, v2.py, v2.pz) * rawScale) + instPos,
        v2.materialWind, uShade.windDirAndStrength, timeSec, bendWave, phi
    );

    float4 c0 = mul(uShade.viewProj, float4(w0, 1.0));
    float4 c1 = mul(uShade.viewProj, float4(w1, 1.0));
    float4 c2 = mul(uShade.viewProj, float4(w2, 1.0));

    // Analytical perspective-correct barycentrics via homogeneous 2D determinants (no ddx/ddy).
    float2 pixelUv = (float2(tid.xy) + 0.5) / float2(float(uShade.screenWidth), float(uShade.screenHeight));
    float2 ndcP = float2(pixelUv.x * 2.0 - 1.0, 1.0 - pixelUv.y * 2.0);
    float2 pa = c0.xy - ndcP * c0.w;
    float2 pb = c1.xy - ndcP * c1.w;
    float2 pc = c2.xy - ndcP * c2.w;

    float3 h = float3(det2(pb, pc), det2(pc, pa), det2(pa, pb));
    float baryDenom = h.x + h.y + h.z;
    float3 beta = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    if (abs(baryDenom) >= 1e-8) {
        float3 rawBeta = h / baryDenom;
        float3 clampedBeta = max(rawBeta, float3(0.0, 0.0, 0.0));
        float betaSum = clampedBeta.x + clampedBeta.y + clampedBeta.z;
        if (betaSum > 1e-6) {
            beta = clampedBeta / betaSum;
        }
    }

    // Perspective-correct interpolation of world position, octahedral normal, and tint/AO.
    float3 worldPos = beta.x * w0 + beta.y * w1 + beta.z * w2;

    float3 n0 = decodeNormalOct16(v0.packedNormal);
    float3 n1 = decodeNormalOct16(v1.packedNormal);
    float3 n2 = decodeNormalOct16(v2.packedNormal);
    float3 localN = beta.x * n0 + beta.y * n1 + beta.z * n2;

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
    uint subMat = unpackMaterialSub(dominantMatWind);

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

    // Multi-material procedural micro-detail and calibrated GGX parameters.
    float3 albedo = vertexTint;
    float rough = 0.55;
    float F0 = 0.040;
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
        rough = 0.90;
        F0 = 0.030;
    } else if (matId == MAT_BARK) {
        // Single-octave 3D noise for bark furrow or shelf mushroom surface modulation (distance-gated).
        float ridge = 0.5;
        if (dist < 45.0) {
            float furrow = valueNoise3D(float3(worldPos.x * 8.5, worldPos.y * 1.35, worldPos.z * 8.5));
            ridge = lerp(0.5, smoothstep(0.20, 0.80, furrow), 1.0 - smoothstep(32.0, 45.0, dist));
        }
        if (subMat == 1u) {
            albedo *= lerp(0.86, 1.12, ridge) * lerp(0.94, 1.06, instVar);
            microAO = lerp(0.82, 1.0, ridge);
            rough = 0.72;
            F0 = 0.035;
        } else {
            albedo *= lerp(0.52, 1.20, ridge) * lerp(0.92, 1.08, instVar);
            microAO = lerp(0.66, 1.0, ridge);
            rough = 0.35;
            F0 = 0.020;
        }
    } else if (isTwoSidedFoliage) {
        // Canopy dapple (foliage) or frond micro-vein (fern) + waxy needle cuticle (distance-gated).
        bool isFern = (matId == MAT_FERN);
        float pattern = 0.5;
        if (dist < 45.0) {
            float n = valueNoise3D(worldPos * (isFern ? 6.5 : 3.4));
            pattern = lerp(0.5, n, 1.0 - smoothstep(32.0, 45.0, dist));
        }
        float3 tintLo = isFern ? float3(0.92, 0.98, 0.88) : float3(0.91, 0.97, 0.92);
        float3 tintHi = isFern ? float3(1.08, 1.04, 0.92) : float3(1.09, 1.03, 0.90);
        albedo *= lerp(tintLo, tintHi, instVar) * lerp(0.84, 1.16, pattern);
        if (isFern) {
            rough = 0.40;
        } else {
            rough = (subMat == 1u) ? 0.48 : 0.42;
        }
        F0 = 0.035;
    } else if (matId == MAT_ROCK) {
        // Single-octave granite grain + trig micro-grain + upward-facing lichen (3D noise distance-gated).
        float grain = 0.5;
        float microGrain = 0.5;
        if (dist < 45.0) {
            float detailFade = 1.0 - smoothstep(32.0, 45.0, dist);
            grain = lerp(0.5, valueNoise3D(worldPos * 3.4), detailFade);
            float rawMicro = 0.5 + 0.5 * sin(worldPos.x * 23.0 + sin(worldPos.z * 19.0)) * cos(worldPos.y * 21.0 + worldPos.x * 7.0);
            microGrain = lerp(0.5, rawMicro, detailFade);
        }
        float lichenWave = 0.5 + 0.5 * sin(worldPos.x * 2.1 + 1.3) * cos(worldPos.z * 1.9 + worldPos.y * 1.1);
        float lichenMask = smoothstep(0.52, 0.86, worldN.y) * smoothstep(0.35, 0.75, 0.6 * grain + 0.4 * lichenWave);
        albedo *= lerp(0.58, 1.00, grain) * lerp(0.84, 1.12, microGrain);
        float rockLuma = max(dot(albedo, float3(0.299, 0.587, 0.114)), 0.03);
        float3 lichenAlbedo = float3(0.042, 0.082, 0.020) * clamp(rockLuma * 5.0, 0.65, 1.35);
        albedo = lerp(albedo, lichenAlbedo, lichenMask * 0.42);
        microAO = lerp(0.76, 1.0, grain);
        rough = 0.72;
        F0 = 0.040;
    } else if (matId == MAT_MOSS) {
        // Single-octave clump variation + plush velvet grazing diffuse sheen (distance-gated).
        float clump = 0.5;
        if (dist < 45.0) {
            clump = lerp(0.5, valueNoise3D(worldPos * 5.2), 1.0 - smoothstep(32.0, 45.0, dist));
        }
        albedo *= lerp(0.58, 1.06, clump);
        microAO = lerp(0.74, 1.0, clump);
        float velvet = pow(1.0 - saturate(dot(worldN, V)), 3.0);
        mossSheen = (saturate(albedo) * 0.45 + float3(0.014, 0.036, 0.007)) * velvet;
        rough = 0.92;
        F0 = 0.030;
    }

    albedo = saturate(albedo);

    // Energy-conserving GGX microfacet BRDF + Reverse-Z screen-space contact shadows.
    float nL = saturate(dot(worldN, L));
    float nV = max(dot(worldN, V), 1e-4);

    float3 H = L + V;
    float hLenSq = dot(H, H);
    float3 halfVec = (hLenSq > 1e-8) ? (H * rsqrt(hLenSq)) : worldN;
    float nH = saturate(dot(worldN, halfVec));
    float vH = saturate(dot(V, halfVec));

    float a = rough * rough;
    float a2 = a * a;
    float f = nH * nH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * f * f);
    float Vis = 0.5 / max(1e-5, nL * lerp(nV, 1.0, a) + nV * lerp(nL, 1.0, a));
    float omvH = 1.0 - vH;
    float F = F0 + (1.0 - F0) * (omvH * omvH * omvH * omvH * omvH);
    float3 direct = sunLight * nL * (albedo * (1.0 - F) * 0.31830989 + D * Vis * F);

    float contactShadow = computeContactShadow(tid.xy, worldPos, worldN, L, dist, nL);

    float ssao = computeScreenSpaceAO(tid.xy, depth);
    float ao = saturate(ssao * vertexAO * microAO);

    float3 sss = float3(0.0, 0.0, 0.0);
    if (isTwoSidedFoliage) {
        float sssTerm = 0.55 * saturate(-dot(worldN, L)) * (0.25 + 0.75 * pow(saturate(dot(-L, V)), 6.0));
        float3 leafTint = albedo * float3(1.28, 1.38, 0.62);
        sss = leafTint * sunLight * sssTerm * lerp(0.45, 1.0, vertexAO);
    }

    // Hemispherical sky + forest-green ground bounce modulated by SSAO x baked vertex AO.
    float skyFactor = saturate(worldN.y * 0.5 + 0.5);
    float3 skyBounce = uShade.skyColorAndAmbient.rgb * (0.28 + 0.72 * skyFactor) * (0.48 + uShade.skyColorAndAmbient.w);
    float3 groundBounce = float3(0.05, 0.09, 0.03) * saturate(-worldN.y * 0.5 + 0.5);
    float3 ambient = albedo * (skyBounce + groundBounce) * ao;
    float3 sheen = mossSheen * (skyBounce + sunLight * (0.25 + 0.75 * nL * contactShadow)) * ao;

    float3 litColor = (direct + sss) * contactShadow + ambient + sheen;

    // Seamless Henyey-Greenstein Mie scattering + analytic height-fog integral.
    float3 hdrColor = applyAtmosphere(litColor, -V, dist, L, sunLight);

    // Exposure + ACES filmic tonemapping + sRGB output.
    gOutHdr[tid.xy] = encodeDisplayColor(hdrColor);
}
