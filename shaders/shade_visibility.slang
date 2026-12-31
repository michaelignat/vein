import abi;

// Visibility buffer deferred shading with analytical perspective-correct barycentrics,
// GPU wind sync, 2-fetch dominant-axis GPU-synthesized PBR texture arrays (layers 0..5),
// energy-conserving GGX BRDF, 3-cascade Reverse-Z CSM with 4-tap IGN-rotated Vogel PCF,
// 3-step Reverse-Z screen-space contact shadows, backlit foliage SSS,
// Reverse-Z SSAO x baked vertex AO x micro-AO, 3-cone IGN-rotated diffuse Voxel GI clipmap,
// Rayleigh+Mie+Ozone physical sky, 160x90x64 froxel volumetrics / analytic height fog,
// linear RGBA16F HDR output + analytical wind-aware RG16F motion vectors (for TAA + AgX),
// and 6 agent diagnostic views (0=shaded, 1=clusterId, 2=lodLevel, 3=depth, 4=normals, 5=vertexAO).

[[vk::binding(0, 0)]] ConstantBuffer<ShadeUniforms> uShade;
[[vk::binding(1, 0)]] Texture2D<uint> gVisBuffer;
[[vk::binding(2, 0)]] Texture2D<float> gDepth;
[[vk::binding(3, 0)]] StructuredBuffer<InstanceGpu> gInstances;
[[vk::binding(4, 0)]] StructuredBuffer<ClusterHeader> gClusters;
[[vk::binding(5, 0)]] StructuredBuffer<VisibleCluster> gVisibleClusters;
[[vk::binding(6, 0)]] StructuredBuffer<ClusterVertex> gVertices;
[[vk::binding(7, 0)]] StructuredBuffer<uint> gTriangles;
[[vk::binding(8, 0)]] [format("rgba16f")] RWTexture2D<float4> gOutHdr;
[[vk::binding(9, 0)]] Texture2DArray<float> gShadowMap;
[[vk::binding(10, 0)]] SamplerComparisonState gShadowCmp;
[[vk::binding(11, 0)]] Texture2DArray<float4> gAlbedoAO;
[[vk::binding(12, 0)]] Texture2DArray<float4> gNormalRH;
[[vk::binding(13, 0)]] SamplerState gMaterialSampler;
[[vk::binding(14, 0)]] [format("rg16f")] RWTexture2D<float2> gMotion;
[[vk::binding(15, 0)]] ConstantBuffer<TaaUniforms> uTaa;
[[vk::binding(16, 0)]] Texture3D<float4> gVoxelGiClipmap;
[[vk::binding(17, 0)]] Texture3D<float4> gVolumetricFog;
[[vk::binding(18, 0)]] SamplerState gLinearClamp;
[[vk::binding(19, 0)]] ConstantBuffer<M9Uniforms> uM9;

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

// Fast-math-safe per-channel HDR sanitization: rejects NaN/negative to 0.0 and clamps
// values >= 32000.0 (including +Inf) well below FP16 max (65504.0).
float sanitizeHdrChannel(float x) {
    uint bits = asuint(x);
    uint absBits = bits & 0x7FFFFFFFu;
    bool isNegOrNaN = ((bits & 0x80000000u) != 0u) || (absBits > 0x7F800000u);
    bool isHugeOrInf = absBits >= 0x46FA0000u; // 32000.0f
    return isNegOrNaN ? 0.0 : (isHugeOrInf ? 32000.0 : x);
}

float3 sanitizeHdr3(float3 c) {
    return float3(
        sanitizeHdrChannel(c.x),
        sanitizeHdrChannel(c.y),
        sanitizeHdrChannel(c.z)
    );
}

float evalHorizonIntegral(float horizon, float nv, float b) {
    float c = clamp(horizon, -1.0, 1.0);
    float s = sqrt(max(1.0 - c * c, 0.0));
    float h = acos(c);
    return 0.5 * (nv * s * s + b * (h - s * c));
}

// Fast 6-tap temporal Horizon GTAO in Reverse-Z depth buffer (1 IGN slice x 2 sides x 3 quadratic steps).
float computeHorizonGtao(uint2 pixel, float depth, float3 geomN, float3 V, float jAO, float frameMod) {
    float nearZ = max(uShade.nearPlane, 1e-4);
    float viewZ = nearZ / max(depth, 1e-8);
    if (depth <= 0.0 || viewZ >= 55.0) {
        return 1.0;
    }

    float fade = 1.0 - smoothstep(30.0, 55.0, viewZ);
    if (fade <= 1e-4) {
        return 1.0;
    }

    float2 screenSize = float2(float(uShade.screenWidth), float(uShade.screenHeight));
    float2 invScreen = 1.0 / max(screenSize, float2(1.0, 1.0));
    float fy = max(length(uShade.viewProj[1].xyz), 0.5);
    float radiusPx = clamp(0.5 * screenSize.y * fy * (0.85 / viewZ), 2.5, 24.0);

    float angle = 3.14159265 * jAO;
    float2 dir = float2(cos(angle), sin(angle));
    float jitter = frac(dot(float2(pixel), float2(0.75487767, 0.56984029)) + frameMod);

    // Precompute camera-relative ray basis once per pixel from uTaa.invVP (zero per-sample mat4 muls).
    // For infinite Reverse-Z, Q(ndc + off, d) - Q(ndc, depth) = ray * (sampleZ - viewZ) + (dx * off.x + dy * off.y) * sampleZ.
    float2 centerPx = float2(pixel) + 0.5;
    float2 ndcP = float2(centerPx.x * invScreen.x * 2.0 - 1.0, 1.0 - centerPx.y * invScreen.y * 2.0);
    float3 ray = mul(uTaa.invVP, float4(ndcP, 0.0, 1.0)).xyz;
    float3 dx = mul(uTaa.invVP, float4(2.0 * invScreen.x, 0.0, 0.0, 0.0)).xyz;
    float3 dy = mul(uTaa.invVP, float4(0.0, -2.0 * invScreen.y, 0.0, 0.0)).xyz;

    float3 rawSlice = dx * dir.x + dy * dir.y;
    float3 sliceOrtho = rawSlice - V * dot(rawSlice, V);
    float sliceLenSq = dot(sliceOrtho, sliceOrtho);
    if (sliceLenSq <= 1e-12) {
        return 1.0;
    }
    float3 sliceT = sliceOrtho * rsqrt(sliceLenSq);

    float3 planeN = cross(sliceT, V);
    float3 projN = geomN - planeN * dot(geomN, planeN);
    float projNLenSq = dot(projN, projN);
    if (projNLenSq <= 1e-10) {
        return 1.0;
    }
    float3 nSlice = projN * rsqrt(projNLenSq);

    float nv = dot(nSlice, V);
    if (nv <= 1e-4) {
        return 1.0;
    }
    float nt = dot(nSlice, sliceT);
    float invNLen = rsqrt(max(nv * nv + nt * nt, 1e-8));
    nv = clamp(nv * invNLen, 0.0, 1.0);
    nt = clamp(nt * invNLen, -1.0, 1.0);

    int screenW = int(uShade.screenWidth);
    int screenH = int(uShade.screenHeight);

    float bPlus = nt;
    float bMinus = -nt;
    float h0Plus = clamp(-bPlus, -1.0, 1.0);
    float h0Minus = clamp(-bMinus, -1.0, 1.0);
    float horizonPlus = h0Plus;
    float horizonMinus = h0Minus;

    [unroll]
    for (int sideIdx = 0; sideIdx < 2; ++sideIdx) {
        float side = (sideIdx == 0) ? 1.0 : -1.0;
        float h0 = (sideIdx == 0) ? h0Plus : h0Minus;
        float maxH = h0;
        [unroll]
        for (int i = 0; i < 3; ++i) {
            float t = (float(i) + 0.35 + 0.65 * jitter) / 3.0;
            float stepPx = max(1.0, radiusPx * t * t);
            int2 samplePx = int2(floor(centerPx + dir * (side * stepPx)));
            if (samplePx.x < 0 || samplePx.x >= screenW || samplePx.y < 0 || samplePx.y >= screenH) {
                continue;
            }
            if (samplePx.x == int(pixel.x) && samplePx.y == int(pixel.y)) {
                continue;
            }
            float d = gDepth.Load(int3(samplePx, 0));
            if (d <= 0.0) {
                continue;
            }
            float sampleZ = nearZ / max(d, 1e-8);
            if (abs(sampleZ - viewZ) >= 0.85) {
                continue;
            }
            float2 pxOff = float2(samplePx - int2(pixel));
            float3 delta = ray * (sampleZ - viewZ) + (dx * pxOff.x + dy * pxOff.y) * sampleZ;
            float r2 = dot(delta, delta);
            if (r2 <= 1e-8 || r2 >= 0.7225) {
                continue;
            }
            float r = sqrt(r2);
            float nDotD = dot(geomN, delta);
            if (nDotD <= 0.008 + 0.015 * r) {
                continue;
            }
            float weight = 1.0 - smoothstep(0.0625, 0.7225, r2);
            float sh = clamp(dot(delta / r, V), -1.0, 1.0);
            maxH = max(maxH, lerp(h0, sh, weight));
        }
        if (sideIdx == 0) {
            horizonPlus = maxH;
        } else {
            horizonMinus = maxH;
        }
    }

    if (horizonPlus <= h0Plus && horizonMinus <= h0Minus) {
        return 1.0;
    }
    float i0Total = max(nv + nt * asin(clamp(nt, -1.0, 1.0)), 1e-5);
    float iPlus = evalHorizonIntegral(horizonPlus, nv, bPlus);
    float iMinus = evalHorizonIntegral(horizonMinus, nv, bMinus);
    float visibility = saturate((iPlus + iMinus) / i0Total);
    return lerp(1.0, visibility, 0.78 * fade);
}

// Jimenez multi-bounce colored ambient occlusion approximation.
float3 multiBounceAO(float visibility, float3 albedo) {
    float3 a =  2.0404 * albedo - 0.3324;
    float3 b = -4.7951 * albedo + 0.6417;
    float3 c =  2.7552 * albedo + 0.6903;
    float x = saturate(visibility);
    return saturate(max(float3(x, x, x), ((x * a + b) * x + c) * x));
}

// Three-step Reverse-Z screen-space contact shadows reusing gDepth (biased along geometric normal).
float computeContactShadow(
    uint2 px,
    float3 P,
    float3 geomN,
    float3 L,
    float dist,
    float nL,
    float csmShadow,
    float j
) {
    if (csmShadow <= 0.01 || dist > 30.0 || nL <= 0.0 || dot(geomN, L) <= 0.0) {
        return 1.0;
    }

    float nearZ = max(uShade.nearPlane, 1e-4);
    float4 C = mul(uShade.viewProj, float4(P + geomN * 0.008, 1.0));
    float4 S = mul(uShade.viewProj, float4(L, 0.0));
    float2 res = float2(float(uShade.screenWidth), float(uShade.screenHeight));
    int2 maxPx = int2(int(uShade.screenWidth) - 1, int(uShade.screenHeight) - 1);

    // Near-receiver-biased steps (0.05, 0.20, 0.50 m) with bounded ±35% span jitter.
    static const float STEP_BASE[3] = { 0.05, 0.20, 0.50 };
    static const float STEP_SPAN[3] = { 0.05, 0.15, 0.30 };
    static const float STEP_MIN_MAX_DZ[3] = { 0.08, 0.14, 0.24 };
    float jSigned = (j - 0.5) * 0.70;

    float occ = 0.0;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        float t = STEP_BASE[i] + STEP_SPAN[i] * jSigned;
        float4 Q = C + S * t;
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
        float maxDz = max(STEP_MIN_MAX_DZ[i], abs(S.w) * STEP_SPAN[i] * 1.35);
        if (dz > 0.012 && dz < maxDz) {
            occ = 1.0 - float(i) * 0.24;
            break;
        }
    }
    return 1.0 - 0.85 * occ * (1.0 - smoothstep(18.0, 30.0, dist));
}

// 4-tap IGN-rotated Vogel disk PCF lookup into Reverse-Z CSM cascade c.
float sampleCascadePcf(float3 P, float nL, int c, float sinA, float cosA) {
    float4 lc = mul(uShade.lightVP[c], float4(P, 1.0));
    float3 lndc = lc.xyz / max(abs(lc.w), 1e-6);
    float2 uv = lndc.xy * float2(0.5, -0.5) + 0.5;
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || lndc.z <= 0.0 || lndc.z >= 1.0) {
        return 1.0;
    }

    float texelDepthScale = (c == 0)
        ? uShade.cascadeTexelDepthScale.x
        : ((c == 1) ? uShade.cascadeTexelDepthScale.y : uShade.cascadeTexelDepthScale.z);
    float slopeBias = clamp(sqrt(saturate(1.0 - nL * nL)) / max(nL, 0.15), 0.0, 3.0);
    float bias = texelDepthScale * (1.25 + 1.5 * slopeBias);
    float zCmp = saturate(lndc.z + bias);

    float invMapSize = 1.0 / max(uShade.cascadeTexelDepthScale.w, 1.0);
    float filterRadius = ((c == 0) ? 1.8 : ((c == 1) ? 2.0 : 2.2)) * invMapSize;

    // r = sqrt((i + 0.5) / 4.0), theta = i * 2.39996323 (golden angle).
    static const float2 VOGEL_4[4] = {
        float2( 0.35355339,  0.00000000),
        float2(-0.45154438,  0.41365164),
        float2( 0.06911610, -0.78754236),
        float2( 0.56914244,  0.74234553),
    };

    float vis = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float2 o = VOGEL_4[i];
        float2 rotOffset = float2(cosA * o.x - sinA * o.y, sinA * o.x + cosA * o.y) * filterRadius;
        vis += gShadowMap.SampleCmpLevelZero(gShadowCmp, float3(uv + rotOffset, float(c)), zCmp);
    }
    return vis * 0.25;
}

// 3-cascade Reverse-Z CSM with smooth 0.9*split..split overlap blending and far fade to 1.0.
// Slope-scale depth bias uses the unperturbed geometric normal so normal-map ripples never cause acne.
float computeCsmShadow(float3 P, float3 geomN, float3 L, float depth, float sinA, float cosA) {
    if (uShade.cascadeSplits.w < 0.5) {
        return 1.0;
    }

    float d = max(uShade.nearPlane, 1e-4) / max(depth, 1e-8);
    float s0 = uShade.cascadeSplits.x;
    float s1 = uShade.cascadeSplits.y;
    float s2 = uShade.cascadeSplits.z;
    if (d >= s2) {
        return 1.0;
    }

    float geomNL = saturate(dot(geomN, L));
    int c = (d < s0) ? 0 : ((d < s1) ? 1 : 2);
    float shadow = sampleCascadePcf(P, geomNL, c, sinA, cosA);

    if (c == 0 && d > s0 * 0.9) {
        float nextShadow = sampleCascadePcf(P, geomNL, 1, sinA, cosA);
        shadow = lerp(shadow, nextShadow, smoothstep(s0 * 0.9, s0, d));
    } else if (c == 1 && d > s1 * 0.9) {
        float nextShadow = sampleCascadePcf(P, geomNL, 2, sinA, cosA);
        shadow = lerp(shadow, nextShadow, smoothstep(s1 * 0.9, s1, d));
    } else if (c == 2 && d > s2 * 0.9) {
        shadow = lerp(shadow, 1.0, smoothstep(s2 * 0.9, s2, d));
    }
    return shadow;
}

float materialUvScale(uint matId) {
    if (matId == MAT_TERRAIN) return 0.35;
    if (matId == MAT_BARK) return 0.75;
    if (matId == MAT_FOLIAGE) return 1.10;
    if (matId == MAT_ROCK) return 0.45;
    if (matId == MAT_MOSS) return 1.20;
    return 1.35; // MAT_FERN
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
float3 applyAtmosphere(float3 baseColor, float3 R, float dist, float3 L, float3 sunLight, uint mood) {
    const float g = 0.76;
    const float g2 = g * g;
    float cosTheta = clamp(dot(R, L), -1.0, 1.0);
    float k = 1.0 + g2 - 2.0 * g * cosTheta;
    float HG = (1.0 - g2) / (12.56637061 * k * sqrt(k));
    float3 S = uShade.fogColorAndGroundY.rgb + 0.85 * sunLight * HG;

    float camAlt = max(uShade.cameraPosAndTime.y - uShade.fogColorAndGroundY.w, -20.0);
    float baseDensity = (uM9.fogParams.z > 0.0) ? uM9.fogParams.z : 0.008;
    float rho = baseDensity * exp(-0.045 * camAlt);

    float3 surfaceColor = baseColor;
    float T;
    if (dist < 0.0) {
        float T_inf = (R.y > 0.0) ? exp(-rho / max(0.045 * R.y, 1e-6)) : 0.0;
        T = T_inf;
    } else {
        float fgDist = min(dist, 160.0);
        float rawTail = max(dist - 160.0, 0.0);
        float tailDist = (rawTail < 20.0) ? (rawTail * rawTail * (1.0 / 40.0)) : (rawTail - 10.0);
        if (tailDist > 0.001) {
            float h0 = max((uShade.cameraPosAndTime.y + R.y * 160.0) - uShade.fogColorAndGroundY.w, 0.0);
            float3 tailTrans = evaluateAlpineAerialTransmittance(h0, R.y, tailDist);
            float3 airlight = evaluateWeatherSky(R, L, uShade.sunDirAndIntensity.w, uShade.skyColorAndAmbient.rgb, mood, false);
            float airGain = evaluateAlpineAirlightGain(dist);
            surfaceColor = surfaceColor * tailTrans + airlight * airGain * (1.0 - tailTrans);
        }
        float x = 0.045 * R.y * fgDist;
        float integralFactor = (abs(x) < 0.001)
            ? (1.0 - 0.5 * x)
            : ((1.0 - exp(clamp(-x, -80.0, 40.0))) / x);
        float tau = max(rho * fgDist * integralFactor, 0.0);
        T = exp(-min(tau, 80.0));
    }

    return surfaceColor * T + S * (1.0 - T);
}

// Sample a single cascade of the stacked 2-cascade 64x64x64 voxel GI clipmap clamped strictly
// within its half-texel Z bounds (0.5..31.5 / 64 for cascade 0, 32.5..63.5 / 64 for cascade 1),
// returning normalized edge distance in [0, 1+] for smooth cross-cascade blending.
float4 sampleVoxelGiLevel(
    float3 worldPos,
    uint cascade,
    M9Uniforms m9,
    Texture3D<float4> clipmap,
    SamplerState linearClamp,
    out float maxEdge
) {
    float4 os = m9.originSize[cascade];
    float vs = max(os.w, 1e-4);
    float3 g = (worldPos - os.xyz) / vs;
    float3 normDist = abs(g / float3(64.0, 32.0, 64.0) - 0.5) * 2.0;
    maxEdge = max(normDist.x, max(normDist.y, normDist.z));
    if (g.x < 0.5 || g.x > 63.5 || g.y < 0.5 || g.y > 31.5 || g.z < 0.5 || g.z > 63.5) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float zBase = float(cascade) * 32.0;
    float3 uvw = float3(
        clamp(g.x / 64.0, 0.5 / 64.0, 63.5 / 64.0),
        clamp(g.z / 64.0, 0.5 / 64.0, 63.5 / 64.0),
        clamp((zBase + g.y) / 64.0, (zBase + 0.5) / 64.0, (zBase + 31.5) / 64.0)
    );
    return clipmap.SampleLevel(linearClamp, uvw, 0.0);
}

float4 sampleVoxelGiBlended(
    float3 worldPos,
    M9Uniforms m9,
    Texture3D<float4> clipmap,
    SamplerState linearClamp
) {
    float maxEdge0;
    float4 s0 = sampleVoxelGiLevel(worldPos, 0u, m9, clipmap, linearClamp, maxEdge0);
    float blend = smoothstep(0.75, 0.98, maxEdge0);
    if (blend <= 0.0) {
        return s0;
    }
    float maxEdge1;
    float4 s1 = sampleVoxelGiLevel(worldPos, 1u, m9, clipmap, linearClamp, maxEdge1);
    s1 *= (1.0 - smoothstep(0.85, 1.0, maxEdge1));
    return lerp(s0, s1, blend);
}

float4 sampleVoxelGiCoarse(
    float3 worldPos,
    M9Uniforms m9,
    Texture3D<float4> clipmap,
    SamplerState linearClamp
) {
    float maxEdge1;
    float4 s1 = sampleVoxelGiLevel(worldPos, 1u, m9, clipmap, linearClamp, maxEdge1);
    return s1 * (1.0 - smoothstep(0.85, 1.0, maxEdge1));
}

// 3-cone IGN-rotated diffuse Voxel Cone Tracing: returns (indirectBounce.rgb, skyTransmittance).
// Fine steps (0.625, 1.875m * jitter) sample cascade 0 with smooth cross-cascade blend into cascade 1;
// coarse steps (4.0, 8.0m * jitter) sample cascade 1, terminating early once coneAlpha > 0.95.
float4 evaluateVoxelGI(
    float3 worldPos,
    float3 geomN,
    float j,
    float sinA,
    float cosA,
    M9Uniforms m9,
    Texture3D<float4> clipmap,
    SamplerState linearClamp
) {
    float3 up = (abs(geomN.y) < 0.99) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(up, geomN));
    float3 B = cross(geomN, T);
    float3 D = T * cosA + B * sinA;

    float3 dirs[3] = {
        geomN,
        normalize(geomN + D),
        normalize(geomN - D),
    };
    static const float FINE_DISTS[2] = { 0.625, 1.875 };
    static const float COARSE_DISTS[2] = { 4.0, 8.0 };

    float distScale = 0.90 + 0.20 * j;
    float3 startPos = worldPos + geomN * (max(m9.originSize[0].w, 0.25) * 0.5);
    float3 giC = float3(0.0, 0.0, 0.0);
    float giT = 0.0;

    [unroll]
    for (int c = 0; c < 3; ++c) {
        float3 coneColor = float3(0.0, 0.0, 0.0);
        float coneAlpha = 0.0;
        [unroll]
        for (int s = 0; s < 2; ++s) {
            if (coneAlpha <= 0.95) {
                float4 samp = sampleVoxelGiBlended(
                    startPos + dirs[c] * (FINE_DISTS[s] * distScale),
                    m9,
                    clipmap,
                    linearClamp
                );
                float a = saturate(samp.a);
                coneColor += (1.0 - coneAlpha) * max(samp.rgb, float3(0.0, 0.0, 0.0));
                coneAlpha += (1.0 - coneAlpha) * a;
            }
        }
        [unroll]
        for (int s = 0; s < 2; ++s) {
            if (coneAlpha <= 0.95) {
                float4 samp = sampleVoxelGiCoarse(
                    startPos + dirs[c] * (COARSE_DISTS[s] * distScale),
                    m9,
                    clipmap,
                    linearClamp
                );
                float a = saturate(samp.a);
                coneColor += (1.0 - coneAlpha) * max(samp.rgb, float3(0.0, 0.0, 0.0));
                coneAlpha += (1.0 - coneAlpha) * a;
            }
        }
        giC += coneColor * (1.0 / 3.0);
        giT += (1.0 - coneAlpha) * (1.0 / 3.0);
    }

    return float4(giC, saturate(giT));
}

float4 unpackRawUint8x4(uint word) {
    return float4(
        float(word & 0xFFu),
        float((word >> 8u) & 0xFFu),
        float((word >> 16u) & 0xFFu),
        float((word >> 24u) & 0xFFu)
    ) * (1.0 / 255.0);
}

uint waterHashU32(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float waterLatticeHash(int2 p) {
    uint h = waterHashU32(uint(p.x) ^ waterHashU32(uint(p.y)));
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// Analytical 2D gradient of cubic-Hermite lattice noise (4 corner hashes, zero finite-diff step).
float2 waterNoiseGrad(float2 p) {
    float2 fl = floor(p);
    int2 i = int2(fl);
    float2 f = p - fl;
    float2 u = f * f * (3.0 - 2.0 * f);
    float2 du = 6.0 * f * (1.0 - f);
    float a = waterLatticeHash(i);
    float b = waterLatticeHash(i + int2(1, 0));
    float c = waterLatticeHash(i + int2(0, 1));
    float d = waterLatticeHash(i + int2(1, 1));
    float k0 = b - a;
    float k1 = c - a;
    float k2 = a - b - c + d;
    return float2(k0 + k2 * u.y, k1 + k2 * u.x) * du;
}

float2 invRotate37(float2 p) {
    const float cos37 = 0.79863551;
    const float sin37 = 0.60181502;
    return float2(cos37 * p.x + sin37 * p.y, -sin37 * p.x + cos37 * p.y);
}

// Organic domain-warped noise gradients + gentle localized broken capillary wavelets
// (wavelengths 0.40, 0.17, 0.095 m) with strict Nyquist footprint attenuation.
float2 evalWaterCapillarySlope(float2 p, float riffle, float atten0, float atten1, float atten2) {
    float wx = valueNoise2D(p * 1.35 + float2(3.1, -4.7)) - 0.5;
    float wy = valueNoise2D(rotate37(p) * 1.35 + float2(-6.2, 2.9)) - 0.5;
    float2 pw = p + float2(wx, wy) * 0.42;

    float2 g0 = waterNoiseGrad(pw * 2.5 + float2(1.7, -3.2));
    float2 g1 = invRotate37(waterNoiseGrad(rotate37(pw) * 5.2 + float2(-7.3, 4.1)));

    // Smooth localized wavelet packet envelopes eliminate continuous parallel stripe artefacts.
    float envA = 0.20 + 0.80 * smoothstep(0.22, 0.78, valueNoise2D(p * 1.9 + float2(11.3, 5.7)));
    float envB = 0.20 + 0.80 * smoothstep(0.22, 0.78, valueNoise2D(rotate37(p) * 2.3 + float2(-8.9, 14.1)));

    const float2 d0 = float2( 0.93969262,  0.34202014);
    const float2 d1 = float2(-0.42261826,  0.90630779);
    const float2 d2 = float2(-0.64278761, -0.76604444);
    float wPhase = wx * 2.4 + wy * 1.9;

    float2 wv1 = d0 * (cos(dot(pw, d0) * (6.28318530 / 0.19) + wPhase) * envA)
        + d1 * (cos(dot(pw, d1) * (6.28318530 / 0.17) - wPhase * 1.2 + 1.37) * envB);

    float2 g2 = invRotate37(invRotate37(waterNoiseGrad(rotate37(rotate37(pw)) * 10.2 + float2(13.1, -9.7))));
    float2 wv2 = d2 * (cos(dot(pw, d2) * (6.28318530 / 0.095) + wPhase * 1.6 + 2.51) * (0.5 * (envA + envB)));

    float amp0 = lerp(0.018, 0.042, riffle) * atten0;
    float amp1 = lerp(0.016, 0.034, riffle) * atten1;
    float amp2 = lerp(0.014, 0.026, riffle) * atten2;

    return g0 * amp0
        + (g1 * 0.65 + wv1 * 0.35) * amp1
        + (g2 * 0.55 + wv2 * 0.45) * amp2;
}

float3 computeWaterNormal(
    float3 worldPos,
    float3 geomN,
    float2 flowDir,
    float riffle,
    float depthM,
    float timeSec,
    float worldPixelFootprint,
    float rippleScale,
    out float2 p0,
    out float2 p1,
    out float phaseBlend
) {
    const float period = 1.6;
    float speed = lerp(0.35, 1.15, riffle);
    float phase0 = frac(timeSec / period);
    float phase1 = frac(phase0 + 0.5);
    phaseBlend = abs(2.0 * phase0 - 1.0);

    p0 = worldPos.xz - flowDir * (speed * phase0 * period);
    p1 = worldPos.xz - flowDir * (speed * phase1 * period) + float2(1.73, -2.41);

    // Strict Nyquist cutoff (0.25*lambda .. 0.50*lambda) against conservative grazing footprint.
    float atten0 = 1.0 - smoothstep(0.40 * 0.25, 0.40 * 0.50, worldPixelFootprint);
    if (atten0 <= 1e-4) {
        return geomN;
    }
    float atten1 = 1.0 - smoothstep(0.17 * 0.25, 0.17 * 0.50, worldPixelFootprint);
    float atten2 = 1.0 - smoothstep(0.095 * 0.25, 0.095 * 0.50, worldPixelFootprint);

    float2 s0 = evalWaterCapillarySlope(p0, riffle, atten0, atten1, atten2);
    float2 s1 = evalWaterCapillarySlope(p1, riffle, atten0, atten1, atten2);
    float w0 = 1.0 - phaseBlend;
    float w1 = phaseBlend;
    float varianceNorm = rsqrt(max(w0 * w0 + w1 * w1, 0.5));
    float shoreDamp = lerp(0.45, 1.0, smoothstep(0.0, 0.06, depthM));
    float2 slope = (s0 * w0 + s1 * w1) * (varianceNorm * shoreDamp * rippleScale);

    float3 rawT = (abs(geomN.x) < 0.98) ? float3(1.0, 0.0, 0.0) : float3(0.0, 0.0, 1.0);
    float3 rawB = (abs(geomN.x) < 0.98) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
    float3 projT = rawT - geomN * dot(rawT, geomN);
    float3 T = projT * rsqrt(max(dot(projT, projT), 1e-8));
    float3 crossB = cross(geomN, T);
    float3 B = crossB * (dot(crossB, rawB) < 0.0 ? -1.0 : 1.0);
    float3 rawWaterN = geomN - T * slope.x - B * slope.y;
    return rawWaterN * rsqrt(max(dot(rawWaterN, rawWaterN), 1e-8));
}

// Physically-based alpine creek water: Schlick Fresnel, conifer-canopy horizon mask + sky/cloud
// + 3-tap Voxel GI canopy reflection, Snell-refracted mossy cobble bed with two-way Beer-Lambert
// extinction + teal in-scatter, guarded GGX sun sparkle, variance-preserving filtered foam,
// and soft shallow shoreline blending.
float3 shadeWaterSurface(
    float3 worldPos,
    float3 geomN,
    float3 waterN,
    float3 V,
    float3 L,
    float3 sunLight,
    float csmShadow,
    float depthM,
    float riffle,
    float worldPixelFootprint,
    float2 p0,
    float2 p1,
    float phaseBlend,
    uint mood
) {
    const float WATER_F0 = 0.020373;
    const float3 WATER_ABSORB = float3(0.65, 0.19, 0.095);

    float nV = max(dot(waterN, V), 1e-4);
    float omNV = saturate(1.0 - nV);
    float fresnel = WATER_F0 + (1.0 - WATER_F0) * (omNV * omNV * omNV * omNV * omNV);

    float3 rawR = reflect(-V, waterN);
    rawR.y = max(rawR.y, 0.01);
    float3 R = rawR * rsqrt(max(dot(rawR, rawR), 1e-8));

    float sunIntensity = uShade.sunDirAndIntensity.w;
    float3 reflSky = evaluateWeatherCloudDeck(
        evaluateWeatherSky(R, L, sunIntensity, uShade.skyColorAndAmbient.rgb, mood, false),
        R,
        L,
        sunIntensity,
        uShade.skyColorAndAmbient.rgb,
        uShade.cameraPosAndTime,
        mood
    );

    // Forest-canopy horizon mask: conifers lining both banks replace milky grazing sky washout
    // with deep shaded canopy bounce while opening smoothly to sky/clouds overhead.
    float canopyOpen = smoothstep(0.08, 0.48, R.y);
    float3 forestCanopyRefl = (mood == MOOD_OVERCAST)
        ? (float3(0.042, 0.095, 0.038) * uShade.skyColorAndAmbient.rgb * (0.48 + uShade.skyColorAndAmbient.w))
        : (float3(0.014, 0.030, 0.013) * max(sunIntensity, 0.2));
    float3 baseReflected = lerp(forestCanopyRefl, reflSky, canopyOpen);

    float3 canopy = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;
    float3 reflected = baseReflected;
    float canopyBlend = smoothstep(0.02, 0.22, R.y);
    if (uM9.control.y != 0u) {
        float3 startPos = worldPos + geomN * (max(uM9.originSize[0].w, 0.25) * 0.5);

        float4 s0 = sampleVoxelGiBlended(startPos + R * 1.875, uM9, gVoxelGiClipmap, gLinearClamp);
        canopy += transmittance * max(s0.rgb, float3(0.0, 0.0, 0.0));
        transmittance *= 1.0 - saturate(s0.a);

        float4 s1 = sampleVoxelGiBlended(startPos + R * 4.0, uM9, gVoxelGiClipmap, gLinearClamp);
        canopy += transmittance * max(s1.rgb, float3(0.0, 0.0, 0.0));
        transmittance *= 1.0 - saturate(s1.a);

        float4 s2 = sampleVoxelGiCoarse(startPos + R * 8.0, uM9, gVoxelGiClipmap, gLinearClamp);
        canopy += transmittance * max(s2.rgb, float3(0.0, 0.0, 0.0));
        transmittance *= 1.0 - saturate(s2.a);

        reflected = lerp(baseReflected, canopy + transmittance * baseReflected, canopyBlend);
    }

    // Snell-refracted submerged mossy granite cobble bed.
    float3 refrDir = refract(-V, waterN, 1.0 / 1.333);
    float refrLenSq = dot(refrDir, refrDir);
    refrDir = (refrLenSq > 1e-6)
        ? (refrDir * rsqrt(max(refrLenSq, 1e-8)))
        : float3(0.0, -1.0, 0.0);
    float pathM = depthM / max(-refrDir.y, 0.20);
    float2 bedXZ = worldPos.xz + refrDir.xz * pathM;

    uint texW = 1u, texH = 1u, texLayers = 1u, texMips = 1u;
    gAlbedoAO.GetDimensions(0u, texW, texH, texLayers, texMips);
    float maxMip = float(max(texMips, 1u) - 1u);
    float bedRockMip = clamp(log2(max(worldPixelFootprint * 0.45 * float(texW), 1.0)), 0.0, maxMip);
    float bedMossMip = clamp(log2(max(worldPixelFootprint * 1.20 * float(texW), 1.0)), 0.0, maxMip);

    float4 bedRockAA = gAlbedoAO.SampleLevel(gMaterialSampler, float3(bedXZ * 0.45, float(MAT_ROCK)), bedRockMip);
    float4 bedRockNRH = gNormalRH.SampleLevel(gMaterialSampler, float3(bedXZ * 0.45, float(MAT_ROCK)), bedRockMip);
    float4 bedMossAA = gAlbedoAO.SampleLevel(gMaterialSampler, float3(bedXZ * 1.20, float(MAT_MOSS)), bedMossMip);

    float3 rockAlbedo = float3(0.115, 0.130, 0.142) * (bedRockAA.rgb * 2.0) * 0.62;
    float3 mossAlbedo = float3(0.028, 0.074, 0.016) * (bedMossAA.rgb * 2.0) * 0.72;
    float bedCrevice = 1.0 - smoothstep(0.18, 0.42, bedRockNRH.a);
    float bedMossMask = bedCrevice * 0.85;
    float3 bedAlbedo = saturate(lerp(rockAlbedo, mossAlbedo, bedMossMask));
    float bedMicroAO = lerp(bedRockAA.a, bedMossAA.a, bedMossMask);

    float3 rawT = (abs(geomN.x) < 0.98) ? float3(1.0, 0.0, 0.0) : float3(0.0, 0.0, 1.0);
    float3 rawB = (abs(geomN.x) < 0.98) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
    float3 projT = rawT - geomN * dot(rawT, geomN);
    float3 T = projT * rsqrt(max(dot(projT, projT), 1e-8));
    float3 crossB = cross(geomN, T);
    float3 B = crossB * (dot(crossB, rawB) < 0.0 ? -1.0 : 1.0);
    float3 bedTn = decodeTangentNormalXY(bedRockNRH.rg);
    float3 rawBedN = T * bedTn.x + B * bedTn.y + geomN * bedTn.z;
    float3 bedN = rawBedN * rsqrt(max(dot(rawBedN, rawBedN), 1e-8));

    float ly = max(L.y, 0.0);
    float sinSunSq = max(1.0 - ly * ly, 0.0);
    float cosSunInWater = sqrt(saturate(1.0 - sinSunSq * (1.0 / (1.333 * 1.333))));
    float inPathM = depthM / max(cosSunInWater, 0.25);
    float3 inTrans = exp(-inPathM * WATER_ABSORB);

    float skyFactor = saturate(geomN.y * 0.5 + 0.5);
    float3 skyBounce = uShade.skyColorAndAmbient.rgb * (0.28 + 0.72 * skyFactor) * (0.48 + uShade.skyColorAndAmbient.w);
    float3 bedAmbientLight = (uM9.control.y != 0u)
        ? lerp(skyBounce, canopy + transmittance * skyBounce, canopyBlend * 0.65)
        : skyBounce;

    float3 bedDirect = bedAlbedo * 0.31830989 * sunLight * saturate(dot(bedN, L)) * csmShadow * inTrans;
    float3 bedAmbient = bedAlbedo * bedMicroAO * bedAmbientLight * exp(-depthM * WATER_ABSORB);
    float3 bedLit = bedDirect + bedAmbient;

    float3 trans = exp(-pathM * WATER_ABSORB);
    float scatterShadow = (mood == MOOD_OVERCAST) ? 1.0 : (0.25 + 0.75 * csmShadow);
    float3 waterScatter = float3(0.018, 0.055, 0.062) * scatterShadow * skyBounce;
    float3 throughWater = bedLit * trans + waterScatter * (1.0 - trans);
    float3 waterColor = lerp(throughWater, reflected, fresnel);

    // CSM-shadowed GGX sun sparkle (strictly gated against degenerate half-vectors and back-facing ripples).
    float rawNdotV = dot(waterN, V);
    float rawNdotL = dot(waterN, L);
    float3 H = L + V;
    float hLenSq = dot(H, H);
    if (hLenSq > 1e-8 && rawNdotV > 0.0 && rawNdotL > 0.0) {
        float waterRough = lerp(0.065, 0.18, riffle);
        waterRough = saturate(max(waterRough, smoothstep(0.01, 0.18, worldPixelFootprint) * 0.22));
        float3 halfVec = H * rsqrt(max(hLenSq, 1e-8));
        float nH = saturate(dot(waterN, halfVec));
        float vH = saturate(dot(V, halfVec));
        float a = waterRough * waterRough;
        float a2 = a * a;
        float f = nH * nH * (a2 - 1.0) + 1.0;
        float D = a2 / max(3.14159265 * f * f, 1e-8);
        float Vis = 0.5 / max(1e-5, rawNdotL * lerp(rawNdotV, 1.0, a) + rawNdotV * lerp(rawNdotL, 1.0, a));
        float omVH = 1.0 - vH;
        float Fspec = WATER_F0 + (1.0 - WATER_F0) * (omVH * omVH * omVH * omVH * omVH);
        waterColor += sunLight * rawNdotL * (D * Vis * Fspec) * csmShadow;
    }

    // Dual-phase advected sparse shoreline & riffle foam: both octaves Nyquist-filtered by footprint,
    // with variance compensation around 0.5 so foam coverage stays steady across phase transitions.
    float foamAttenLo = 1.0 - smoothstep(0.3125 * 0.25, 0.3125 * 0.50, worldPixelFootprint);
    float foamAttenHi = 1.0 - smoothstep(0.1282 * 0.25, 0.1282 * 0.50, worldPixelFootprint);
    float fn0Lo = lerp(0.5, valueNoise2D(p0 * 3.2), foamAttenLo);
    float fn1Lo = lerp(0.5, valueNoise2D(p1 * 3.2), foamAttenLo);
    float fn0Hi = lerp(0.5, valueNoise2D(rotate37(p0) * 7.8 + float2(5.3, -2.7)), foamAttenHi);
    float fn1Hi = lerp(0.5, valueNoise2D(rotate37(p1) * 7.8 + float2(5.3, -2.7)), foamAttenHi);
    float fn0 = fn0Lo * 0.60 + fn0Hi * 0.40;
    float fn1 = fn1Lo * 0.60 + fn1Hi * 0.40;

    float w0 = 1.0 - phaseBlend;
    float w1 = phaseBlend;
    float foamVarNorm = rsqrt(max(w0 * w0 + w1 * w1, 0.5));
    float foamNoise = saturate(0.5 + ((fn0 - 0.5) * w0 + (fn1 - 0.5) * w1) * foamVarNorm);
    float breakup = smoothstep(0.38, 0.76, foamNoise);

    float shallow = 1.0 - smoothstep(0.025, 0.16, depthM);
    float rapid = smoothstep(0.55, 0.95, riffle);
    float foam = saturate((0.12 * shallow + 0.30 * rapid) * breakup);
    float3 foamLit = float3(0.82, 0.86, 0.88)
        * (sunLight * saturate(dot(geomN, L)) * csmShadow * 0.31830989 + bedAmbientLight);
    float3 fullWater = lerp(waterColor, foamLit, foam);

    // Graceful shallow shoreline fade into wet shoreline pebbles/moss with zero harsh ribbon edge.
    float shallowBlend = smoothstep(0.0, 0.08, depthM);
    return lerp(bedLit, fullWater, shallowBlend);
}

// Height-blended 3-layer world-space terrain splatting (duff, granite, moss) shared by
// MAT_TERRAIN and the 0..65 m inner perimeter blend of MAT_HORIZON for a zero-seam transition.
void evaluateTerrainMaterial(
    float3 worldPos,
    float3 geomN,
    float3 V,
    float3 vertexTint,
    float dist,
    float shoreWet,
    out float3 outAlbedo,
    out float3 outWorldN,
    out float outRough,
    out float outF0,
    out float outMicroAO,
    out float3 outMossSheen
) {
    float patchNoise = valueNoise2D(worldPos.xz * (1.0 / 4.6));
    float humidNoise = valueNoise2D(worldPos.xz * (1.0 / 18.0) + float2(17.3, -9.1));
    float regionNoise = valueNoise2D(worldPos.xz * (1.0 / 45.0) + float2(-23.7, 31.4));

    float slope = 1.0 - saturate(geomN.y);
    float elev = worldPos.y + 4.0;
    float lowHollow = 1.0 - smoothstep(1.5, 9.5, elev);
    float moisture = saturate(0.55 * humidNoise + 0.25 * regionNoise + 0.35 * lowHollow + 0.15 * (patchNoise - 0.5));
    moisture = max(moisture, shoreWet);

    float rockDrive = slope + 0.025 * (patchNoise - 0.5) + 0.02 * smoothstep(5.0, 14.0, elev);
    float rockMask = smoothstep(0.055, 0.145, rockDrive);
    float flatBank = 1.0 - smoothstep(0.04, 0.16, slope);
    float mossMask = smoothstep(0.46, 0.74, moisture * 0.65 + patchNoise * 0.35) * flatBank;
    float3 base = float3((1.0 - rockMask) * (1.0 - mossMask), rockMask, (1.0 - rockMask) * mossMask);

    uint texW = 1u, texH = 1u, texLayers = 1u, texMips = 1u;
    gAlbedoAO.GetDimensions(0u, texW, texH, texLayers, texMips);
    float maxMip = float(max(texMips, 1u) - 1u);
    float worldPixelFootprint = (dist / max(float(uShade.screenHeight) * 0.85, 1.0)) / max(abs(dot(geomN, V)), 0.18);

    float2 duffUv = worldPos.xz * 0.35;
    float2 rockUv = worldPos.xz * 0.45;
    float2 mossUv = worldPos.xz * 1.20;

    float duffMip = clamp(log2(max(worldPixelFootprint * 0.35 * float(texW), 1.0)), 0.0, maxMip);
    float rockMip = clamp(log2(max(worldPixelFootprint * 0.45 * float(texW), 1.0)), 0.0, maxMip);
    float mossMip = clamp(log2(max(worldPixelFootprint * 1.20 * float(texW), 1.0)), 0.0, maxMip);
    float terrainMip = duffMip;

    float4 duffAA = float4(0.5, 0.5, 0.5, 1.0);
    float4 duffNRH = float4(0.5, 0.5, 0.85, 0.5);
    if (base.x > 1e-4) {
        duffAA = gAlbedoAO.SampleLevel(gMaterialSampler, float3(duffUv, float(MAT_TERRAIN)), duffMip);
        duffNRH = gNormalRH.SampleLevel(gMaterialSampler, float3(duffUv, float(MAT_TERRAIN)), duffMip);
    }

    float4 rockAA = float4(0.5, 0.5, 0.5, 1.0);
    float4 rockNRH = float4(0.5, 0.5, 0.78, 0.5);
    if (base.y > 1e-4) {
        rockAA = gAlbedoAO.SampleLevel(gMaterialSampler, float3(rockUv, float(MAT_ROCK)), rockMip);
        rockNRH = gNormalRH.SampleLevel(gMaterialSampler, float3(rockUv, float(MAT_ROCK)), rockMip);
    }

    float4 mossAA = float4(0.5, 0.5, 0.5, 1.0);
    float4 mossNRH = float4(0.5, 0.5, 0.90, 0.5);
    if (base.z > 1e-4) {
        mossAA = gAlbedoAO.SampleLevel(gMaterialSampler, float3(mossUv, float(MAT_MOSS)), mossMip);
        mossNRH = gNormalRH.SampleLevel(gMaterialSampler, float3(mossUv, float(MAT_MOSS)), mossMip);
    }

    float3 layerHeights = float3(duffNRH.a, rockNRH.a, mossNRH.a);
    float3 score = base + 0.38 * (layerHeights - 0.5);
    float3 activeScore = select(base > 1e-4, score, float3(-1.0, -1.0, -1.0));
    float peak = max(activeScore.x, max(activeScore.y, activeScore.z));
    float width = lerp(0.075, 0.19, smoothstep(3.0, 7.0, terrainMip));
    float3 splatW = max(score - peak + width, float3(0.0, 0.0, 0.0)) * base;
    splatW *= splatW;
    float splatSum = splatW.x + splatW.y + splatW.z;
    splatW = (splatSum > 1e-6) ? (splatW / splatSum) : base;

    float2 duffTanXY = duffNRH.rg * 2.0 - 1.0;
    float2 rockTanXY = rockNRH.rg * 2.0 - 1.0;
    float2 mossTanXY = mossNRH.rg * 2.0 - 1.0;

    // Single rotated-37 deg macro dual-frequency sample on dominant duff or rock layer.
    const float cos37 = 0.79863551;
    const float sin37 = 0.60181502;
    if (splatW.x >= splatW.y && splatW.x > splatW.z) {
        float secondW = max(splatW.y, splatW.z);
        float macroBlend = 0.42 * smoothstep(0.08, 0.35, splatW.x - secondW)
            * (1.0 - smoothstep(4.5, 7.5, duffMip));
        if (macroBlend > 1e-4) {
            float2 macroUv = rotate37(duffUv) * 0.273 + float2(0.173, 0.691);
            float macroMip = clamp(log2(max(worldPixelFootprint * (0.35 * 0.273) * float(texW), 1.0)), 0.0, maxMip);
            float4 macroAA = gAlbedoAO.SampleLevel(gMaterialSampler, float3(macroUv, float(MAT_TERRAIN)), macroMip);
            float4 macroNRH = gNormalRH.SampleLevel(gMaterialSampler, float3(macroUv, float(MAT_TERRAIN)), macroMip);
            float2 mXY = macroNRH.rg * 2.0 - 1.0;
            float2 mInvRotXY = float2(cos37 * mXY.x + sin37 * mXY.y, -sin37 * mXY.x + cos37 * mXY.y);
            duffAA = lerp(duffAA, macroAA, macroBlend);
            duffTanXY = lerp(duffTanXY, mInvRotXY, macroBlend);
            duffNRH.ba = lerp(duffNRH.ba, macroNRH.ba, macroBlend);
        }
    } else if (splatW.y > splatW.x && splatW.y > splatW.z) {
        float secondW = max(splatW.x, splatW.z);
        float macroBlend = 0.42 * smoothstep(0.08, 0.35, splatW.y - secondW)
            * (1.0 - smoothstep(4.5, 7.5, rockMip));
        if (macroBlend > 1e-4) {
            float2 macroUv = rotate37(rockUv) * 0.273 + float2(0.173, 0.691);
            float macroMip = clamp(log2(max(worldPixelFootprint * (0.45 * 0.273) * float(texW), 1.0)), 0.0, maxMip);
            float4 macroAA = gAlbedoAO.SampleLevel(gMaterialSampler, float3(macroUv, float(MAT_ROCK)), macroMip);
            float4 macroNRH = gNormalRH.SampleLevel(gMaterialSampler, float3(macroUv, float(MAT_ROCK)), macroMip);
            float2 mXY = macroNRH.rg * 2.0 - 1.0;
            float2 mInvRotXY = float2(cos37 * mXY.x + sin37 * mXY.y, -sin37 * mXY.x + cos37 * mXY.y);
            rockAA = lerp(rockAA, macroAA, macroBlend);
            rockTanXY = lerp(rockTanXY, mInvRotXY, macroBlend);
            rockNRH.ba = lerp(rockNRH.ba, macroNRH.ba, macroBlend);
        }
    }

    float3 duffAlbedo = vertexTint * (duffAA.rgb * 2.0);
    float3 rockAlbedo = float3(0.115, 0.130, 0.142) * (rockAA.rgb * 2.0);
    float3 mossAlbedo = float3(0.028, 0.074, 0.016) * (mossAA.rgb * 2.0);

    float duffRough = duffNRH.b;
    float rockRough = rockNRH.b;
    float mossRough = mossNRH.b;

    // Combine shoreline wetness with per-layer granite scree & duff puddle wetness before height
    // blending to prevent compounded double-darkening on wet creek banks.
    float wetRock = smoothstep(0.45, 0.85, moisture) * (1.0 - smoothstep(0.25, 0.65, rockNRH.a));
    float effRockWet = max(wetRock, shoreWet);
    rockAlbedo *= lerp(1.0, 0.62, effRockWet);
    rockRough = lerp(rockRough, 0.22, effRockWet);

    float moistureMask = smoothstep(0.32, 0.78, moisture);
    float duffCrevice = 1.0 - smoothstep(0.18, 0.38, duffNRH.a);
    float puddleW = duffCrevice * smoothstep(0.65, 0.94, geomN.y) * moistureMask;
    float effDuffWet = max(puddleW, shoreWet);
    duffAlbedo *= lerp(1.0, 0.55, effDuffWet);
    duffRough = lerp(duffRough, 0.18, effDuffWet);
    duffTanXY *= (1.0 - max(puddleW * 0.92, shoreWet * 0.35));

    mossAlbedo *= lerp(1.0, 0.68, shoreWet);
    mossRough = lerp(mossRough, 0.28, shoreWet * 0.85);

    float3 albedo = duffAlbedo * splatW.x + rockAlbedo * splatW.y + mossAlbedo * splatW.z;
    outMicroAO = duffAA.a * splatW.x + rockAA.a * splatW.y + mossAA.a * splatW.z;
    outRough = duffRough * splatW.x + rockRough * splatW.y + mossRough * splatW.z;

    float2 blendTanXY = duffTanXY * splatW.x + rockTanXY * splatW.y + mossTanXY * splatW.z;
    float3 tn = normalize(float3(blendTanXY, sqrt(saturate(1.0 - dot(blendTanXY, blendTanXY)))));

    float3 rawT = (abs(geomN.x) < 0.98) ? float3(1.0, 0.0, 0.0) : float3(0.0, 0.0, 1.0);
    float3 rawB = (abs(geomN.x) < 0.98) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
    float3 T = normalize(rawT - geomN * dot(rawT, geomN));
    float3 crossB = cross(geomN, T);
    float3 B = crossB * (dot(crossB, rawB) < 0.0 ? -1.0 : 1.0);
    outWorldN = normalize(T * tn.x + B * tn.y + geomN * tn.z);

    // 18m/45m aerial-scale humus/moisture breakup.
    float3 aerialTint = lerp(float3(0.84, 0.87, 0.80), float3(1.12, 1.07, 0.98), 0.60 * regionNoise + 0.40 * (1.0 - humidNoise));
    albedo *= lerp(aerialTint, float3(1.0, 1.0, 1.0), splatW.y * 0.45);
    albedo *= lerp(1.0, 0.86, moisture * 0.65);
    outAlbedo = albedo;

    outMossSheen = float3(0.0, 0.0, 0.0);
    if (splatW.z > 1e-4) {
        float velvet = pow(1.0 - saturate(dot(outWorldN, V)), 3.0) * lerp(0.65, 1.25, mossNRH.a);
        outMossSheen = (saturate(mossAlbedo) * 0.40 + float3(0.012, 0.032, 0.006))
            * velvet * splatW.z * (1.0 - 0.7 * shoreWet);
    }
    float baseF0 = lerp(0.030, 0.040, splatW.y);
    outF0 = lerp(baseF0, 0.038, shoreWet);
}

uint horizonHash2D(int2 p) {
    return waterHashU32(uint(p.x) ^ waterHashU32(uint(p.y) ^ 0x85EBCA6Bu));
}

// Analytically Nyquist-filtered multi-scale distant alpine terrain:
// timber stands (~36m/95m) + 16m stand clumps + 5.5m 2x2 jittered conifer cone crowns + 2.2m bough grain,
// 14m/3.5m granite cliff strata, and wind-sculpted alpine snow.
void evaluateHorizonMaterial(
    float3 worldPos,
    float3 geomN,
    float3 vertexTint,
    float footprint,
    float canopyFootprint,
    out float3 outAlbedo,
    out float3 outNormal,
    out float outRough,
    out float outF0,
    out float outMicroAO,
    out float outSnowMask
) {
    float minTint = min(vertexTint.r, min(vertexTint.g, vertexTint.b));
    float snowMask = smoothstep(0.30, 0.56, minTint);
    float forestMask = smoothstep(0.003, 0.020, vertexTint.g - vertexTint.r)
        * smoothstep(0.40, 0.68, geomN.y) * (1.0 - snowMask);
    float rockMask = saturate(1.0 - forestMask - snowMask);
    outSnowMask = snowMask;

    float3 albedo = vertexTint;
    float3 perturbedN = geomN;
    float microAO = 1.0;

    // 1. Macro timberland stand variation (~36 m / 95 m), 16 m stand clumps, 5.5 m jittered 2x2 conifer crowns,
    //    and 2.2 m bough detail — each energy-preserving and attenuated by canopy pixel footprint.
    float standRes = 1.0 - smoothstep(0.25, 0.72, canopyFootprint * (1.0 / 36.0));
    if (forestMask > 0.02 && standRes > 0.01) {
        float standA = valueNoise2D(worldPos.xz * (1.0 / 36.0) + float2(7.3, -11.9));
        float standB = valueNoise2D(rotate37(worldPos.xz) * (1.0 / 95.0) + float2(-19.1, 23.4));
        float standMix = standA * 0.62 + standB * 0.38;
        float3 standTint = lerp(float3(0.86, 0.96, 0.94), float3(1.12, 1.03, 0.90), standMix);
        albedo *= lerp(float3(1.0, 1.0, 1.0), standTint, forestMask * standRes);
    }

    float clumpRes = 1.0 - smoothstep(0.25, 0.72, canopyFootprint * (1.0 / 16.0));
    if (forestMask > 0.02 && clumpRes > 0.01) {
        float2 clumpUv = rotate37(worldPos.xz) * (1.0 / 16.0) + float2(-13.7, 9.2);
        float clumpN = valueNoise2D(clumpUv);
        float clumpWeight = forestMask * clumpRes;
        albedo *= lerp(1.0, lerp(0.78, 1.16, clumpN), clumpWeight);
        float2 clumpG = invRotate37(waterNoiseGrad(clumpUv));
        float3 cG = float3(clumpG.x, 0.0, clumpG.y);
        float3 clumpTanG = cG - geomN * dot(geomN, cG);
        perturbedN -= clumpTanG * (clumpWeight * 0.38);
    }

    const float CROWN_CELL = 5.5;
    float crownRes = 1.0 - smoothstep(0.25, 0.72, canopyFootprint * (1.0 / CROWN_CELL));
    if (forestMask > 0.02 && crownRes > 0.01) {
        float2 cellCoord = worldPos.xz * (1.0 / CROWN_CELL);
        int2 baseCell = int2(floor(cellCoord - 0.5));

        float bestC = 0.0;
        float bestU = 0.0;
        float bestH = 1.0;
        float bestA = 0.5;
        float bestDist = 1.0;
        float2 bestQ = float2(0.0, 0.0);
        float bestHue = 0.5;

        [unroll]
        for (int dy = 0; dy < 2; ++dy) {
            [unroll]
            for (int dx = 0; dx < 2; ++dx) {
                int2 cell = baseCell + int2(dx, dy);
                uint h0 = horizonHash2D(cell);
                uint h1 = waterHashU32(h0 ^ 0x9E3779B9u);

                float jx = (float(h0 & 0xFFu) * (1.0 / 255.0) - 0.5) * 0.56;
                float jy = (float((h0 >> 8u) & 0xFFu) * (1.0 / 255.0) - 0.5) * 0.56;
                float a = lerp(0.42, 0.62, float((h0 >> 16u) & 0xFFu) * (1.0 / 255.0));
                float hCrown = lerp(0.75, 1.35, float((h0 >> 24u) & 0xFFu) * (1.0 / 255.0));

                float2 center = float2(cell) + 0.5 + float2(jx, jy);
                float2 q = cellCoord - center;
                float d = length(q);
                float uCrown = max(0.0, 1.0 - d / a);
                float cVal = hCrown * uCrown;
                if (cVal > bestC) {
                    bestC = cVal;
                    bestU = uCrown;
                    bestH = hCrown;
                    bestA = a;
                    bestDist = d;
                    bestQ = q;
                    bestHue = float(h1 & 0xFFu) * (1.0 / 255.0);
                }
            }
        }

        float crownWeight = forestMask * crownRes;
        float tipFactor = pow(saturate(bestC * (1.0 / 0.95)), 0.55);
        float crownMod = lerp(0.38, 1.18, tipFactor);
        float3 crownHue = lerp(float3(0.86, 0.98, 1.06), float3(1.12, 1.02, 0.88), bestHue);

        float boughRes = 1.0 - smoothstep(0.25, 0.72, canopyFootprint * (1.0 / 2.2));
        float boughMod = 1.0;
        if (boughRes > 0.01 && bestC > 0.02) {
            float boughN = valueNoise2D(rotate37(worldPos.xz) * (1.0 / 2.2) + float2(3.7, -5.1));
            boughMod = lerp(1.0, lerp(0.86, 1.14, boughN), boughRes * saturate(bestC * 2.0));
        }

        albedo *= lerp(1.0, crownMod * boughMod, crownWeight);
        albedo *= lerp(float3(1.0, 1.0, 1.0), crownHue, crownWeight * 0.85 * saturate(bestC * 2.5));
        microAO = lerp(1.0, lerp(0.40, 1.0, tipFactor), crownWeight * 0.85);

        if (bestC > 1e-4) {
            float skirtSmooth = smoothstep(0.0, 0.12, bestU);
            float2 crownGrad = -(bestH / bestA) * (bestQ / max(bestDist, 0.08)) * skirtSmooth;
            float3 G = float3(crownGrad.x, 0.0, crownGrad.y);
            float3 tangentG = G - geomN * dot(geomN, G);
            perturbedN -= tangentG * (crownWeight * 0.70);
        }
    }

    // 2. Granite micro-detail (~14 m strata + ~3.5 m ledges) on exposed rock faces.
    float rockRes14 = 1.0 - smoothstep(0.25, 0.72, footprint * (1.0 / 14.0));
    if (rockMask > 0.02 && rockRes14 > 0.01) {
        float2 rockUv14 = float2(worldPos.x * 0.07 + worldPos.z * 0.05, worldPos.y * 0.14);
        float r14 = valueNoise2D(rockUv14 + float2(4.1, -8.3));
        float ridge14 = 1.0 - abs(r14 * 2.0 - 1.0);
        float2 g14 = waterNoiseGrad(worldPos.xz * (1.0 / 14.0) + float2(4.1, -8.3));

        float rockShade = lerp(0.84, 1.16, ridge14);
        float2 rockSlope = g14 * (0.28 * rockRes14);
        float strataY = (r14 - 0.5) * 0.30 * rockRes14;

        float rockRes35 = 1.0 - smoothstep(0.25, 0.72, footprint * (1.0 / 3.5));
        if (rockRes35 > 0.01) {
            float2 rockUv35 = rotate37(worldPos.xz) * (1.0 / 3.5) + float2(worldPos.y * 0.22, -worldPos.y * 0.18);
            float r35 = valueNoise2D(rockUv35);
            float ridge35 = 1.0 - abs(r35 * 2.0 - 1.0);
            rockShade *= lerp(1.0, lerp(0.88, 1.12, ridge35), rockRes35);
            float2 g35 = invRotate37(waterNoiseGrad(rotate37(worldPos.xz) * (1.0 / 3.5) + float2(-11.7, 6.2)));
            rockSlope += g35 * (0.20 * rockRes35);
            strataY += (r35 - 0.5) * 0.18 * rockRes35;
        }

        albedo *= lerp(1.0, rockShade, rockMask * rockRes14);
        float3 rockG = float3(rockSlope.x, strataY, rockSlope.y);
        float3 rockTanG = rockG - geomN * dot(geomN, rockG);
        perturbedN -= rockTanG * rockMask;
    }

    // 3. Subtle wind-sculpted alpine snow drift ripples (~18 m scale).
    float snowRes18 = 1.0 - smoothstep(0.25, 0.72, footprint * (1.0 / 18.0));
    if (snowMask > 0.02 && snowRes18 > 0.01) {
        float2 snowG = invRotate37(waterNoiseGrad(rotate37(worldPos.xz) * float2(1.0 / 18.0, 1.0 / 9.0) + float2(15.3, -4.7)));
        float3 sG = float3(snowG.x, 0.0, snowG.y) * (0.14 * snowRes18);
        float3 sTanG = sG - geomN * dot(geomN, sG);
        perturbedN -= sTanG * snowMask;
    }

    float nLenSq = dot(perturbedN, perturbedN);
    outNormal = (nLenSq > 1e-8) ? (perturbedN * rsqrt(nLenSq)) : geomN;
    outAlbedo = albedo;
    outRough = forestMask * 0.88 + rockMask * 0.78 + snowMask * 0.66;
    outF0 = forestMask * 0.028 + rockMask * 0.042 + snowMask * 0.040;
    outMicroAO = microAO;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadeVisibilityMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uShade.screenWidth || tid.y >= uShade.screenHeight) {
        return;
    }

    uint mood = uM9.control.x >> 30u;
    float2 pixelUv = (float2(tid.xy) + 0.5) / float2(float(uShade.screenWidth), float(uShade.screenHeight));
    float sunLenSq = dot(uShade.sunDirAndIntensity.xyz, uShade.sunDirAndIntensity.xyz);
    float3 L = (sunLenSq > 1e-10)
        ? (uShade.sunDirAndIntensity.xyz * rsqrt(sunLenSq))
        : float3(0.0, 1.0, 0.0);
    float3 sunLight = evaluateSunTint(L.y) * max(uShade.sunDirAndIntensity.w, 0.0);

    float depth = gDepth.Load(int3(tid.xy, 0));
    if (depth <= 0.0) {
        if (uShade.debugView != 0u) {
            gOutHdr[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
            gMotion[tid.xy] = float2(0.0, 0.0);
            return;
        }
        // Sky background (Reverse-Z clear value is 0.0) using weather-aware sky + PNW clouds.
        float3 R = computeSkyRay(tid.xy);
        float3 physSky = evaluateWeatherSky(R, L, uShade.sunDirAndIntensity.w, uShade.skyColorAndAmbient.rgb, mood, true);
        physSky = evaluateWeatherCloudDeck(physSky, R, L, uShade.sunDirAndIntensity.w, uShade.skyColorAndAmbient.rgb, uShade.cameraPosAndTime, mood);
        float3 skyHdr;
        if (uM9.control.z != 0u) {
            float4 skyFog = gVolumetricFog.SampleLevel(gLinearClamp, float3(pixelUv, 63.5 / 64.0), 0.0);
            skyHdr = physSky * skyFog.a + skyFog.rgb;
        } else {
            skyHdr = applyAtmosphere(physSky, R, -1.0, L, sunLight, mood);
        }
        gOutHdr[tid.xy] = float4(sanitizeHdr3(skyHdr), 1.0);

        // Reconstruct far world ray via uTaa.invVP and project with uTaa.prevVP for sky velocity.
        float2 skyNdc = float2(pixelUv.x * 2.0 - 1.0, 1.0 - pixelUv.y * 2.0);
        float4 farH = mul(uTaa.invVP, float4(skyNdc.x, skyNdc.y, 0.0, 1.0));
        float3 rayDir = (abs(farH.w) > 1e-6)
            ? (farH.xyz / farH.w - uShade.cameraPosAndTime.xyz)
            : farH.xyz;
        if (dot(rayDir, rayDir) <= 1e-10) {
            rayDir = R;
        }
        float4 prevSkyClip = mul(uTaa.prevVP, float4(rayDir, 0.0));
        float2 skyVel = float2(-2.0, -2.0);
        if (prevSkyClip.w > 1e-6) {
            float2 histUv = (prevSkyClip.xy / prevSkyClip.w) * float2(0.5, -0.5) + 0.5;
            skyVel = (histUv - pixelUv) + (uTaa.jitterUV.xy - uTaa.jitterUV.zw);
        }
        gMotion[tid.xy] = skyVel;
        return;
    }

    uint visId = gVisBuffer.Load(int3(tid.xy, 0));
    uint visClusterIdx = visId >> 7u;
    uint triId = visId & 0x7Fu;

    VisibleCluster vc = gVisibleClusters[visClusterIdx];
    ClusterHeader cl = gClusters[vc.clusterIndex];
    InstanceGpu inst = gInstances[vc.instanceIndex];

    if (uShade.debugView == 1u) {
        gOutHdr[tid.xy] = float4(hashColor(vc.clusterIndex + 1u), 0.0);
        gMotion[tid.xy] = float2(0.0, 0.0);
        return;
    }
    if (uShade.debugView == 2u) {
        float lodHeat = saturate(cl.lodError * 2.0);
        gOutHdr[tid.xy] = float4(lodHeat, 1.0 - lodHeat, 0.15, 0.0);
        gMotion[tid.xy] = float2(0.0, 0.0);
        return;
    }
    if (uShade.debugView == 3u) {
        float dVis = pow(saturate(depth), 0.25);
        gOutHdr[tid.xy] = float4(dVis, dVis, dVis, 0.0);
        gMotion[tid.xy] = float2(0.0, 0.0);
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
    bool hasAnimWeights = (((v0.materialWind | v1.materialWind | v2.materialWind) >> 16u) != 0u);
    bool hasWind = (uShade.windDirAndStrength.w > 1e-4) && hasAnimWeights;
    float phi = 0.0;
    float bendWave = 0.0;
    if (hasWind) {
        computeWindPhase(inst.variationSeed, timeSec, phi, bendWave);
    }

    float3 lp0 = float3(v0.px, v0.py, v0.pz) * rawScale;
    float3 lp1 = float3(v1.px, v1.py, v1.pz) * rawScale;
    float3 lp2 = float3(v2.px, v2.py, v2.pz) * rawScale;

    float3 baseW0 = rotateByQuat(q, lp0) + instPos;
    float3 baseW1 = rotateByQuat(q, lp1) + instPos;
    float3 baseW2 = rotateByQuat(q, lp2) + instPos;

    float3 w0 = hasWind
        ? applyWindWithBendPhase(baseW0, v0.materialWind, uShade.windDirAndStrength, timeSec, bendWave, phi)
        : baseW0;
    float3 w1 = hasWind
        ? applyWindWithBendPhase(baseW1, v1.materialWind, uShade.windDirAndStrength, timeSec, bendWave, phi)
        : baseW1;
    float3 w2 = hasWind
        ? applyWindWithBendPhase(baseW2, v2.materialWind, uShade.windDirAndStrength, timeSec, bendWave, phi)
        : baseW2;

    float4 c0 = mul(uShade.viewProj, float4(w0, 1.0));
    float4 c1 = mul(uShade.viewProj, float4(w1, 1.0));
    float4 c2 = mul(uShade.viewProj, float4(w2, 1.0));

    // Analytical perspective-correct barycentrics via homogeneous 2D determinants (no ddx/ddy).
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

    // Perspective-correct interpolation of world/local position, octahedral normal, and tint/AO.
    float3 worldPos = beta.x * w0 + beta.y * w1 + beta.z * w2;
    float3 localPos = beta.x * lp0 + beta.y * lp1 + beta.z * lp2;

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
    bool isFoliageUnderside = false;
    if (isTwoSidedFoliage && dot(worldN, V) < 0.0) {
        worldN = -worldN;
        isFoliageUnderside = true;
    }
    float3 geomN = worldN;

    if (uShade.debugView == 5u) {
        gOutHdr[tid.xy] = float4(vertexAO, vertexAO, vertexAO, 0.0);
        gMotion[tid.xy] = float2(0.0, 0.0);
        return;
    }

    // 2-fetch dominant-axis PBR texture sampling for layers 0..5 (bypassing MAT_CHARACTER = 6 and MAT_WATER = 7).
    float3 albedo = vertexTint;
    float rough = 0.55;
    float F0 = 0.040;
    float microAO = 1.0;
    float3 mossSheen = float3(0.0, 0.0, 0.0);
    float instVar = float(inst.variationSeed & 0xFFu) / 255.0;

    float waterDepthM = 0.0;
    float waterRiffle = 0.0;
    float waterFootprint = 0.0;
    float2 waterP0 = float2(0.0, 0.0);
    float2 waterP1 = float2(0.0, 0.0);
    float waterPhaseBlend = 0.0;
    float horizonBlend = 0.0;
    float horizonSnowMask = 0.0;

    if (matId == MAT_WATER) {
        // Decode raw linear bytes from tintAO (flowU, flowV, riffle, depthNorm) without sRGB curve.
        float4 wAttr = beta.x * unpackRawUint8x4(v0.tintAO)
            + beta.y * unpackRawUint8x4(v1.tintAO)
            + beta.z * unpackRawUint8x4(v2.tintAO);
        waterDepthM = saturate(wAttr.a) * 1.2;
        float2 flowRaw = wAttr.rg * 2.0 - 1.0;
        float flowLenSq = dot(flowRaw, flowRaw);
        float2 flowDir = (flowLenSq > 1e-6) ? (flowRaw * rsqrt(max(flowLenSq, 1e-8))) : float2(0.0, -1.0);
        waterRiffle = saturate(wAttr.b);
        waterFootprint = (dist / max(float(uShade.screenHeight) * 0.85, 1.0)) / max(abs(dot(geomN, V)), 0.08);
        worldN = computeWaterNormal(
            worldPos,
            geomN,
            flowDir,
            waterRiffle,
            waterDepthM,
            timeSec,
            waterFootprint,
            (mood == MOOD_OVERCAST) ? 0.65 : 1.0,
            waterP0,
            waterP1,
            waterPhaseBlend
        );
    } else if (matId == MAT_TERRAIN) {
        // Smooth per-pixel shoreline wetness from barycentrically interpolated 4-bit material sub nibble.
        float shoreWet = saturate((beta.x * float(unpackMaterialSub(v0.materialWind))
            + beta.y * float(unpackMaterialSub(v1.materialWind))
            + beta.z * float(unpackMaterialSub(v2.materialWind))) * (1.0 / 15.0));

        evaluateTerrainMaterial(
            worldPos,
            geomN,
            V,
            vertexTint,
            dist,
            shoreWet,
            albedo,
            worldN,
            rough,
            F0,
            microAO,
            mossSheen
        );
    } else if (matId == MAT_HORIZON) {
        // Smooth per-pixel perimeter transition (0 = exact local MAT_TERRAIN, 1 = alpine horizon).
        horizonBlend = saturate((beta.x * float(unpackMaterialSub(v0.materialWind))
            + beta.y * float(unpackMaterialSub(v1.materialWind))
            + beta.z * float(unpackMaterialSub(v2.materialWind))) * (1.0 / 15.0));

        if (horizonBlend <= 0.001) {
            evaluateTerrainMaterial(
                worldPos,
                geomN,
                V,
                vertexTint,
                dist,
                0.0,
                albedo,
                worldN,
                rough,
                F0,
                microAO,
                mossSheen
            );
            horizonSnowMask = 0.0;
        } else {
            float fPx = 0.5 * float(uShade.screenHeight) * max(length(uShade.viewProj[1].xyz), 0.5);
            float horizonViewZ = max(uShade.nearPlane, 1e-4) / max(depth, 1e-8);
            float horizonFootprint = horizonViewZ / max(fPx * max(abs(dot(geomN, V)), 0.14), 1.0);
            float canopyFootprint = horizonViewZ / max(fPx * max(abs(dot(geomN, V)), 0.42), 1.0);

            float3 hAlbedo;
            float3 hNormal;
            float hRough;
            float hF0;
            float hMicroAO;
            float hSnowMask;
            evaluateHorizonMaterial(
                worldPos,
                geomN,
                vertexTint,
                horizonFootprint,
                canopyFootprint,
                hAlbedo,
                hNormal,
                hRough,
                hF0,
                hMicroAO,
                hSnowMask
            );

            if (horizonBlend < 0.99) {
                float3 tAlbedo;
                float3 tNormal;
                float tRough;
                float tF0;
                float tMicroAO;
                float3 tMossSheen;
                evaluateTerrainMaterial(
                    worldPos,
                    geomN,
                    V,
                    vertexTint,
                    dist,
                    0.0,
                    tAlbedo,
                    tNormal,
                    tRough,
                    tF0,
                    tMicroAO,
                    tMossSheen
                );
                albedo = lerp(tAlbedo, hAlbedo, horizonBlend);
                float3 blendN = lerp(tNormal, hNormal, horizonBlend);
                float blendNLenSq = dot(blendN, blendN);
                worldN = (blendNLenSq > 1e-8) ? (blendN * rsqrt(blendNLenSq)) : geomN;
                rough = lerp(tRough, hRough, horizonBlend);
                F0 = lerp(tF0, hF0, horizonBlend);
                microAO = lerp(tMicroAO, hMicroAO, horizonBlend);
                mossSheen = tMossSheen * (1.0 - horizonBlend);
                horizonSnowMask = hSnowMask * horizonBlend;
            } else {
                albedo = hAlbedo;
                worldN = hNormal;
                rough = hRough;
                F0 = hF0;
                microAO = hMicroAO;
                mossSheen = float3(0.0, 0.0, 0.0);
                horizonSnowMask = hSnowMask;
            }
        }
    } else if (matId < MAT_CHARACTER) {
        float uvScale = materialUvScale(matId);
        float3 texPos = localPos;
        float3 axisN = unitLocalN;
        float3 absN = abs(axisN);

        float2 texUv;
        float3 rawT;
        float3 rawB;
        if (absN.x >= absN.y && absN.x >= absN.z) {
            // YZ plane: u = z (horizontal), v = y (vertical) keeps bark fissures upright.
            texUv = float2(texPos.z, texPos.y) * uvScale;
            rawT = float3(0.0, 0.0, 1.0);
            rawB = float3(0.0, 1.0, 0.0);
        } else if (absN.y >= absN.z) {
            // ZX plane
            texUv = float2(texPos.x, texPos.z) * uvScale;
            rawT = float3(1.0, 0.0, 0.0);
            rawB = float3(0.0, 0.0, 1.0);
        } else {
            // XY plane
            texUv = float2(texPos.x, texPos.y) * uvScale;
            rawT = float3(1.0, 0.0, 0.0);
            rawB = float3(0.0, 1.0, 0.0);
        }

        uint texW = 1u, texH = 1u, texLayers = 1u, texMips = 1u;
        gAlbedoAO.GetDimensions(0u, texW, texH, texLayers, texMips);
        float worldPixelFootprint = dist / max(float(uShade.screenHeight) * 0.85, 1.0);
        float texelsPerPixel = worldPixelFootprint * uvScale * float(texW);
        float mipLevel = clamp(log2(max(texelsPerPixel, 1.0)), 0.0, float(max(texMips, 1u) - 1u));

        float4 texAlbedoAO = gAlbedoAO.SampleLevel(gMaterialSampler, float3(texUv, float(matId)), mipLevel);
        float4 texNormalRH = gNormalRH.SampleLevel(gMaterialSampler, float3(texUv, float(matId)), mipLevel);

        float3 texAlbedoMod = texAlbedoAO.rgb * 2.0;
        float texMicroAO = texAlbedoAO.a;
        float3 tn = decodeTangentNormalXY(texNormalRH.rg);
        float texRough = texNormalRH.b;
        float texHeight = texNormalRH.a;

        // Perturb world normal using an orthonormal tangent frame derived from geomN and dominant axis.
        float3 worldRawT = rotateByQuat(q, rawT);
        float3 worldRawB = rotateByQuat(q, rawB);
        float3 T = normalize(worldRawT - geomN * dot(worldRawT, geomN));
        float3 crossB = cross(geomN, T);
        float3 B = crossB * (dot(crossB, worldRawB) < 0.0 ? -1.0 : 1.0);
        worldN = normalize(T * tn.x + B * tn.y + geomN * tn.z);

        albedo *= texAlbedoMod;
        microAO = texMicroAO;
        rough = texRough;

        // Height-driven crevice moss for bark and boulders.
        float c = 1.0 - smoothstep(0.18, 0.38, texHeight);
        float m = c * smoothstep(-0.15, 0.65, geomN.y);
        if (matId == MAT_BARK) {
            if (subMat == 1u) {
                albedo *= lerp(0.94, 1.06, instVar);
                rough = max(texRough, 0.58);
                F0 = 0.035;
            } else {
                albedo *= lerp(0.92, 1.08, instVar);
                F0 = 0.025;
                if (subMat == 0u) {
                    albedo = lerp(albedo, float3(0.042, 0.088, 0.022), m);
                    rough = lerp(rough, 0.90, m);
                }
            }
        } else if (isTwoSidedFoliage) {
            bool isFern = (matId == MAT_FERN);
            bool isWoodySub = (!isFern && subMat == 1u);
            float3 tintLo = isFern ? float3(0.92, 0.98, 0.88) : float3(0.91, 0.97, 0.92);
            float3 tintHi = isFern ? float3(1.08, 1.04, 0.92) : float3(1.09, 1.03, 0.90);
            albedo *= lerp(tintLo, tintHi, instVar);
            float exposed = smoothstep(0.32, 0.88, vertexAO * microAO);
            float cuticle = exposed * smoothstep(0.30, 0.82, texHeight) * (isWoodySub ? 0.25 : 1.0);
            rough = lerp(texRough, isFern ? 0.24 : 0.28, cuticle * 0.65);
            if (isWoodySub) {
                rough = saturate(rough + 0.10);
            }
            F0 = lerp(0.032, isFern ? 0.052 : 0.048, cuticle);
        } else if (matId == MAT_ROCK) {
            albedo = lerp(albedo, float3(0.042, 0.088, 0.022), m);
            rough = lerp(texRough, 0.90, m);
            F0 = 0.040;
        } else if (matId == MAT_MOSS) {
            float velvet = pow(1.0 - saturate(dot(worldN, V)), 3.0) * lerp(0.65, 1.25, texHeight);
            mossSheen = (saturate(albedo) * 0.45 + float3(0.014, 0.036, 0.007)) * velvet;
            F0 = 0.030;
        }
    }

    // Overcast Hoh Rainforest polish: subtle PNW rain-wetness floor on damp forest surfaces.
    if (mood == MOOD_OVERCAST) {
        float rainMask = 0.0;
        if (matId == MAT_TERRAIN || matId == MAT_BARK || matId == MAT_MOSS || matId == MAT_ROCK || matId == MAT_FERN) {
            rainMask = 1.0;
        } else if (matId == MAT_HORIZON) {
            rainMask = 1.0 - horizonBlend;
        }
        if (rainMask > 1e-4) {
            float rainWet = 0.34 * rainMask;
            albedo *= lerp(1.0, 0.93, rainMask);
            rough = lerp(rough, min(rough, 0.28), rainWet);
            F0 = lerp(F0, max(F0, 0.038), rainWet);
        }
    }

    if (uShade.debugView == 4u) {
        gOutHdr[tid.xy] = float4(worldN * 0.5 + 0.5, 0.0);
        gMotion[tid.xy] = float2(0.0, 0.0);
        return;
    }

    bool isHorizon = (matId == MAT_HORIZON);
    bool cheapHorizonLighting = isHorizon && (horizonBlend > 0.98);
    float horizonFade = isHorizon ? smoothstep(0.82, 0.98, horizonBlend) : 0.0;

    // Decoupled temporal interleaved gradient noise (IGN) across CSM, contact shadows, GTAO, and VCT.
    // Distant alpine horizon pixels (horizonBlend > 0.98) skip CSM/GTAO/contact-shadow/VCT fetches.
    float ign = 0.0;
    float csmShadow = 1.0;
    if (!cheapHorizonLighting) {
        ign = frac(52.9829189 * frac(dot(float2(tid.xy), float2(0.06711056, 0.00583715)))
            + float(uM9.control.x & 15u) * 0.618034);
        float csmAngle = 6.2831853 * ign;
        float csmSin = sin(csmAngle);
        float csmCos = cos(csmAngle);
        csmShadow = computeCsmShadow(worldPos, geomN, L, depth, csmSin, csmCos);
        if (isHorizon) {
            csmShadow = lerp(csmShadow, 1.0, horizonFade);
        }
    }

    float3 litColor;
    if (matId == MAT_WATER) {
        // Skip GTAO, contact shadows, and 3-cone diffuse VCT for crystal-clear creek water.
        litColor = shadeWaterSurface(
            worldPos,
            geomN,
            worldN,
            V,
            L,
            sunLight,
            csmShadow,
            waterDepthM,
            waterRiffle,
            waterFootprint,
            waterP0,
            waterP1,
            waterPhaseBlend,
            mood
        );
    } else {
        albedo = saturate(albedo);
        rough = clamp(rough, 0.08, 0.98);

        // Energy-conserving GGX microfacet BRDF + 3-cascade CSM x Reverse-Z contact shadows.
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
        if (mood == MOOD_DUSK && isHorizon) {
            float altAboveGround = max(worldPos.y - uShade.fogColorAndGroundY.w, 0.0);
            float peakSunVis = lerp(0.12, 1.0, smoothstep(80.0, 350.0, altAboveGround));
            direct *= lerp(1.0, peakSunVis, horizonBlend);
        }

        float shadow = csmShadow;
        float macroAo = saturate(vertexAO * microAO);
        float3 ao = float3(macroAo, macroAo, macroAo);
        float ignGiRot = 0.0;
        float ignGiDist = 0.0;
        if (!cheapHorizonLighting) {
            float ignContact = frac(ign + 0.381966);
            ignGiRot = frac(ign + 0.618034);
            ignGiDist = frac(ign + 0.754877);
            float ignGtao = frac(ign + 0.245122);
            float frameMod = float(uM9.control.x & 15u) * 0.75487767;

            float contactShadow = computeContactShadow(tid.xy, worldPos, geomN, L, dist, nL, csmShadow, ignContact);
            float gtao = computeHorizonGtao(tid.xy, depth, geomN, V, ignGtao, frameMod);
            if (isHorizon) {
                contactShadow = lerp(contactShadow, 1.0, horizonFade);
                gtao = lerp(gtao, 1.0, horizonFade);
            }
            shadow = contactShadow * csmShadow;
            ao = macroAo * multiBounceAO(gtao, albedo);
        }

        float3 sss = float3(0.0, 0.0, 0.0);
        if (isTwoSidedFoliage) {
            float back = saturate(-dot(worldN, L));
            float fwd = saturate(dot(-L, V));
            float f2 = fwd * fwd;
            float f4 = f2 * f2;
            float f8 = f4 * f4;
            float grazing = 1.0 - nV;
            float exposure = smoothstep(0.20, 0.90, vertexAO * microAO);
            float sssTerm = 0.42 * back * (0.16 + 0.52 * f4 + 0.32 * f8)
                * (0.78 + 0.22 * grazing) * lerp(0.16, 1.0, exposure);
            if (matId == MAT_FOLIAGE && subMat == 1u) {
                sssTerm *= 0.15;
            }
            float3 leafTint = albedo * float3(1.42, 1.48, 0.48);
            sss = leafTint * sunLight * sssTerm;
        }

        // Indirect ambient: 3-cone IGN-rotated Voxel GI when enabled, otherwise hemispherical sky + ground bounce.
        float skyFactor = saturate(worldN.y * 0.5 + 0.5);
        float3 skyBounce = uShade.skyColorAndAmbient.rgb * (0.28 + 0.72 * skyFactor) * (0.48 + uShade.skyColorAndAmbient.w);
        if (isTwoSidedFoliage) {
            float underside = isFoliageUnderside ? saturate(0.55 - 0.45 * worldN.y) : saturate(-worldN.y);
            float openness = saturate(vertexAO * microAO);
            skyBounce *= lerp(float3(1.0, 1.0, 1.0), float3(0.83, 1.015, 1.18), underside * openness);
        } else if (horizonSnowMask > 0.01) {
            skyBounce *= lerp(float3(1.0, 1.0, 1.0), float3(0.92, 1.02, 1.18), horizonSnowMask * 0.65);
        }
        float3 groundBounce = float3(0.05, 0.09, 0.03) * saturate(-worldN.y * 0.5 + 0.5);
        float3 hemiAmbient = albedo * (skyBounce + groundBounce) * ao;
        float3 ambient = hemiAmbient;
        if (!cheapHorizonLighting && uM9.control.y != 0u) {
            float giAngle = 6.2831853 * ignGiRot;
            float4 gi = evaluateVoxelGI(worldPos, geomN, ignGiDist, sin(giAngle), cos(giAngle), uM9, gVoxelGiClipmap, gLinearClamp);
            float3 vgiAmbient = albedo * ao * (gi.rgb + gi.a * skyBounce);
            ambient = isHorizon ? lerp(vgiAmbient, hemiAmbient, horizonFade) : vgiAmbient;
        }
        float3 sheen = mossSheen * (skyBounce + sunLight * (0.25 + 0.75 * nL * shadow)) * ao;

        litColor = (direct + sss) * shadow + ambient + sheen;
    }

    // Volumetric froxel god-rays & fog (0..160 m) + seamless C1 analytical PNW aerial perspective (>160 m).
    float3 hdrColor;
    if (uM9.control.z != 0u) {
        float fogNear = max(uM9.fogParams.x, 1e-3);
        float fogFar = max(uM9.fogParams.y, fogNear + 1.0);
        float viewZ = max(uShade.nearPlane, 1e-4) / max(depth, 1e-8);
        float fogW = clamp(log(max(viewZ, fogNear) / fogNear) / log(fogFar / fogNear) - 0.5 / 64.0, 0.0, 63.5 / 64.0);
        float4 fog = gVolumetricFog.SampleLevel(gLinearClamp, float3(pixelUv, fogW), 0.0);
        float nearFade = saturate(viewZ / fogNear);
        fog = lerp(float4(0.0, 0.0, 0.0, 1.0), fog, nearFade);

        float cosView = clamp(viewZ / max(dist, 1e-5), 0.15, 1.0);
        float rayFar = fogFar / cosView;
        float rawTail = max(dist - rayFar, 0.0);
        float tailDist = (rawTail < 20.0) ? (rawTail * rawTail * (1.0 / 40.0)) : (rawTail - 10.0);
        if (tailDist > 0.001) {
            float3 rayDir = -V;
            float h0 = max((uShade.cameraPosAndTime.y + rayDir.y * rayFar) - uShade.fogColorAndGroundY.w, 0.0);
            float3 tailTrans = evaluateAlpineAerialTransmittance(h0, rayDir.y, tailDist);
            float3 airlight = evaluateWeatherSky(rayDir, L, uShade.sunDirAndIntensity.w, uShade.skyColorAndAmbient.rgb, mood, false);
            float airGain = evaluateAlpineAirlightGain(dist);
            float3 farLit = litColor * tailTrans + airlight * airGain * (1.0 - tailTrans);
            hdrColor = fog.rgb + fog.a * farLit;
        } else {
            hdrColor = fog.rgb + fog.a * litColor;
        }
    } else {
        hdrColor = applyAtmosphere(litColor, -V, dist, L, sunLight, mood);
    }

    // Analytical wind-aware motion vector: reuse previous-frame wind bend phase across all 3 vertices.
    float3 prevWorldPos = worldPos;
    if (hasAnimWeights) {
        if (uTaa.prevWind.w > 1e-4) {
            float prevPhi;
            float prevBendWave;
            computeWindPhase(inst.variationSeed, uTaa.prevTimeSec, prevPhi, prevBendWave);
            float3 pw0 = applyWindWithBendPhase(baseW0, v0.materialWind, uTaa.prevWind, uTaa.prevTimeSec, prevBendWave, prevPhi);
            float3 pw1 = applyWindWithBendPhase(baseW1, v1.materialWind, uTaa.prevWind, uTaa.prevTimeSec, prevBendWave, prevPhi);
            float3 pw2 = applyWindWithBendPhase(baseW2, v2.materialWind, uTaa.prevWind, uTaa.prevTimeSec, prevBendWave, prevPhi);
            prevWorldPos = beta.x * pw0 + beta.y * pw1 + beta.z * pw2;
        } else {
            prevWorldPos = beta.x * baseW0 + beta.y * baseW1 + beta.z * baseW2;
        }
    }
    float4 prevClip = mul(uTaa.prevVP, float4(prevWorldPos, 1.0));
    float2 velocity = float2(-2.0, -2.0);
    if (prevClip.w > 1e-6) {
        float2 historyUV = (prevClip.xy / prevClip.w) * float2(0.5, -0.5) + 0.5;
        velocity = (historyUV - pixelUv) + (uTaa.jitterUV.xy - uTaa.jitterUV.zw);
    }

    // Linear HDR output (a = 1.0) and RG16F screen-space motion vector for taa_resolve.slang.
    gOutHdr[tid.xy] = float4(sanitizeHdr3(hdrColor), 1.0);
    gMotion[tid.xy] = velocity;
}
