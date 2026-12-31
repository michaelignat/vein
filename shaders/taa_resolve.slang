import abi;

// Temporal Anti-Aliasing + AgX filmic tonemapping & sRGB display resolve pass.
// Performs 5-tap Catmull-Rom history sampling, Reverse-Z depth disocclusion rejection,
// 3x3 neighborhood YCoCg variance clipping (gamma = 1.25), velocity-weighted temporal
// blending in linear HDR, and final AgX + sRGB encoding into gOutDisplay.
// Debug views (current.a < 0.5) bypass temporal blending and tonemapping cleanly.

[[vk::binding(0, 0)]] ConstantBuffer<TaaUniforms> uTaa;
[[vk::binding(1, 0)]] Texture2D<float4> gCurrentHdr;
[[vk::binding(2, 0)]] Texture2D<float4> gHistoryHdr;
[[vk::binding(3, 0)]] Texture2D<float> gDepth;
[[vk::binding(4, 0)]] Texture2D<float2> gMotion;
[[vk::binding(5, 0)]] SamplerState gLinearClamp;
[[vk::binding(6, 0)]] [format("rgba16f")] RWTexture2D<float4> gNextHistoryHdr;
[[vk::binding(7, 0)]] [format("rgba8")] RWTexture2D<float4> gOutDisplay;
[[vk::binding(8, 0)]] Texture2D<float> gPrevDepth;
[[vk::binding(9, 0)]] Texture2D<float4> gBloomTex;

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

float sanitizeEV(float ev) {
    uint absBits = asuint(ev) & 0x7FFFFFFFu;
    if (absBits >= 0x7F800000u) {
        return 0.0;
    }
    return clamp(ev, -3.0, 2.0);
}

float3 rgbToYCoCg(float3 rgb) {
    float y  =  0.25 * rgb.r + 0.50 * rgb.g + 0.25 * rgb.b;
    float co =  0.50 * rgb.r                - 0.50 * rgb.b;
    float cg = -0.25 * rgb.r + 0.50 * rgb.g - 0.25 * rgb.b;
    return float3(y, co, cg);
}

float3 yCoCgToRgb(float3 ycocg) {
    float tmp = ycocg.x - ycocg.z;
    float r = tmp + ycocg.y;
    float g = ycocg.x + ycocg.z;
    float b = tmp - ycocg.y;
    return max(float3(r, g, b), float3(0.0, 0.0, 0.0));
}

// 5-tap Catmull-Rom bicubic history fetch leveraging hardware bilinear filtering.
float3 sampleHistoryCatmullRom5(float2 uv, float2 texSize, float2 invTexSize) {
    float2 samplePos = uv * texSize;
    float2 texPos1 = floor(samplePos - 0.5) + 0.5;
    float2 f = samplePos - texPos1;
    float2 f2 = f * f;

    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f2 * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f2 * (-0.5 + 0.5 * f);

    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-5, 1e-5));

    float2 tc0 = (texPos1 - 1.0) * invTexSize;
    float2 tc3 = (texPos1 + 2.0) * invTexSize;
    float2 tc12 = (texPos1 + offset12) * invTexSize;

    float wt0 = w12.x * w0.y;
    float wt1 = w0.x * w12.y;
    float wt2 = w12.x * w12.y;
    float wt3 = w3.x * w12.y;
    float wt4 = w12.x * w3.y;

    float3 sum = float3(0.0, 0.0, 0.0);
    sum += gHistoryHdr.SampleLevel(gLinearClamp, float2(tc12.x, tc0.y),  0.0).rgb * wt0;
    sum += gHistoryHdr.SampleLevel(gLinearClamp, float2(tc0.x,  tc12.y), 0.0).rgb * wt1;
    sum += gHistoryHdr.SampleLevel(gLinearClamp, float2(tc12.x, tc12.y), 0.0).rgb * wt2;
    sum += gHistoryHdr.SampleLevel(gLinearClamp, float2(tc3.x,  tc12.y), 0.0).rgb * wt3;
    sum += gHistoryHdr.SampleLevel(gLinearClamp, float2(tc12.x, tc3.y),  0.0).rgb * wt4;

    float weightSum = wt0 + wt1 + wt2 + wt3 + wt4;
    return max(sum / max(weightSum, 1e-5), float3(0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void taaResolveMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uTaa.width || tid.y >= uTaa.height) {
        return;
    }

    float4 current = gCurrentHdr.Load(int3(tid.xy, 0));
    if (current.a < 0.5) {
        gNextHistoryHdr[tid.xy] = current;
        gOutDisplay[tid.xy] = float4(saturate(current.rgb), 1.0);
        return;
    }

    float2 texSize = float2(float(uTaa.width), float(uTaa.height));
    float2 invTexSize = 1.0 / texSize;
    float2 uv = (float2(tid.xy) + 0.5) * invTexSize;
    float2 motion = gMotion.Load(int3(tid.xy, 0));
    float2 histUV = uv + motion;
    float2 depthUV = histUV - (uTaa.jitterUV.xy - uTaa.jitterUV.zw);

    int2 maxPx = int2(int(uTaa.width) - 1, int(uTaa.height) - 1);
    bool doReset = (uTaa.reset & 1u) != 0u;
    bool enableBloom = (uTaa.reset & 2u) != 0u;
    uint mood = (uTaa.reset >> 2u) & 3u;
    bool useHistory = !doReset &&
        !(any(histUV <= 0.0) || any(histUV >= 1.0)) &&
        !(any(depthUV <= 0.0) || any(depthUV >= 1.0));
    if (useHistory) {
        float curD = gDepth.Load(int3(tid.xy, 0));
        int2 prevPx = clamp(int2(floor(depthUV * texSize)), int2(0, 0), maxPx);
        float prevD = gPrevDepth.Load(int3(prevPx, 0));
        if (curD <= 0.0) {
            // Sky pixel (Reverse-Z clear value is 0.0): reject history if previous pixel had geometry.
            if (prevD > 1e-5) {
                useHistory = false;
            }
        } else {
            float2 curNdc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
            float4 worldH = mul(uTaa.invVP, float4(curNdc.x, curNdc.y, curD, 1.0));
            if (abs(worldH.w) <= 1e-6) {
                useHistory = false;
            } else {
                float4 worldPos = float4(worldH.xyz / worldH.w, 1.0);
                float4 prevClip = mul(uTaa.prevVP, worldPos);
                float expectedPrevD = prevClip.z / max(prevClip.w, 1e-6);
                if (prevClip.w <= 0.0 || abs(prevD - expectedPrevD) / max(expectedPrevD, 1e-4) > 0.02) {
                    useHistory = false;
                }
            }
        }
    }

    float3 curRgb = sanitizeHdr3(current.rgb);
    float3 resolved = curRgb;

    if (useHistory) {
        // 3x3 neighborhood YCoCg variance clipping (gamma = 1.25).
        float3 sum = float3(0.0, 0.0, 0.0);
        float3 sumSq = float3(0.0, 0.0, 0.0);
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                int2 p = clamp(int2(tid.xy) + int2(dx, dy), int2(0, 0), maxPx);
                float3 c = rgbToYCoCg(sanitizeHdr3(gCurrentHdr.Load(int3(p, 0)).rgb));
                sum += c;
                sumSq += c * c;
            }
        }
        float3 mu = sum * (1.0 / 9.0);
        float3 sigma = sqrt(max(sumSq * (1.0 / 9.0) - mu * mu, float3(0.0, 0.0, 0.0)));
        float3 boxMin = mu - 1.25 * sigma;
        float3 boxMax = mu + 1.25 * sigma;

        float3 histRgb = sanitizeHdr3(sampleHistoryCatmullRom5(histUV, texSize, invTexSize));
        float3 histClamped = yCoCgToRgb(clamp(rgbToYCoCg(histRgb), boxMin, boxMax));
        float alpha = lerp(0.08, 0.25, saturate(length(motion) * 40.0));
        resolved = lerp(histClamped, curRgb, alpha);
    }

    resolved = sanitizeHdr3(resolved);

    float adaptedEV = 0.0;
    if (enableBloom) {
        float targetEV = sanitizeEV(gBloomTex.Load(int3(0, 0, 0)).a);
        if (doReset) {
            adaptedEV = targetEV;
        } else {
            float prevEV = sanitizeEV(gHistoryHdr.Load(int3(0, 0, 0)).a);
            adaptedEV = lerp(prevEV, targetEV, 0.035);
        }
    }
    float nextHistAlpha = (tid.x == 0u && tid.y == 0u) ? adaptedEV : 1.0;
    gNextHistoryHdr[tid.xy] = float4(resolved, nextHistAlpha);

    float moodEvBias = 0.0;
    if (mood == MOOD_OVERCAST) {
        moodEvBias = -0.15;
    } else if (mood == MOOD_NOON) {
        moodEvBias = -0.10;
    } else if (mood == MOOD_DUSK) {
        moodEvBias = -0.75;
    }

    float3 finalHdr = resolved;
    float vig = 1.0;
    if (enableBloom) {
        float3 bloom = sanitizeHdr3(gBloomTex.SampleLevel(gLinearClamp, uv, 0.0).rgb);
        finalHdr = lerp(resolved, bloom, 0.04);
        float aspect = texSize.x / max(texSize.y, 1.0);
        float2 aspectScale = (aspect >= 1.0)
            ? float2(1.0, 1.0 / aspect)
            : float2(aspect, 1.0);
        float2 q = (uv * 2.0 - 1.0) * aspectScale;
        float vDenom = 1.0 + 0.085 * dot(q, q);
        vig = 1.0 / (vDenom * vDenom);
    }
    float3 exposedHdr = finalHdr * (exp2(adaptedEV + moodEvBias) * vig);
    float3 mapped = agxTonemap(exposedHdr * 1.15);
    float3 graded = applyPhotographicGrade(mapped, mood);
    float3 encoded = linearToSrgb(graded);
    float ditherN = frac(52.9829189 * frac(dot(float2(tid.xy), float2(0.06711056, 0.00583715))));
    float3 dithered = saturate(encoded + (ditherN - 0.5) / 255.0);
    gOutDisplay[tid.xy] = float4(dithered, 1.0);
}
