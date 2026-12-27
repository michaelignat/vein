import abi;

// M9 4-mip Karis-weighted bloom downsample + 9-tap tent upsample passes.

[[vk::binding(0, 0)]] ConstantBuffer<BloomUniforms> uBloom;
[[vk::binding(1, 0)]] Texture2D<float4> gSrcTex;
[[vk::binding(2, 0)]] Texture2D<float4> gFinerTex;
[[vk::binding(3, 0)]] SamplerState gLinearClamp;
[[vk::binding(4, 0)]] [format("rgba16f")] RWTexture2D<float4> gDstTex;

// Fast-math-safe per-channel HDR sanitization: rejects NaN/negative to 0.0 and clamps
// values >= 32000.0 (including +Inf) well below FP16 max (65504.0), preventing Inf * 0 NaN in Karis weighting.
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

[shader("compute")]
[numthreads(8, 8, 1)]
void bloomDownsampleMain(uint3 tid : SV_DispatchThreadID) {
    uint dstW = uBloom.destinationSize.x;
    uint dstH = uBloom.destinationSize.y & 0x7FFFFFFFu;
    bool useKaris = (uBloom.destinationSize.y & 0x80000000u) != 0u;
    if (tid.x >= dstW || tid.y >= dstH) {
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(dstW), float(dstH));
    float2 d = uBloom.invSourceSize * 0.5;

    float3 c0 = sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x, -d.y), 0.0).rgb);
    float3 c1 = sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x, -d.y), 0.0).rgb);
    float3 c2 = sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x,  d.y), 0.0).rgb);
    float3 c3 = sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x,  d.y), 0.0).rgb);

    float3 avg;
    if (useKaris) {
        float w0 = 1.0 / (1.0 + dot(c0, float3(0.2126, 0.7152, 0.0722)));
        float w1 = 1.0 / (1.0 + dot(c1, float3(0.2126, 0.7152, 0.0722)));
        float w2 = 1.0 / (1.0 + dot(c2, float3(0.2126, 0.7152, 0.0722)));
        float w3 = 1.0 / (1.0 + dot(c3, float3(0.2126, 0.7152, 0.0722)));
        avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-5);
    } else {
        avg = (c0 + c1 + c2 + c3) * 0.25;
    }
    gDstTex[tid.xy] = float4(sanitizeHdr3(avg), 1.0);
}

groupshared float gsLogLum[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void bloomUpsampleMain(
    uint3 tid : SV_DispatchThreadID,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID
) {
    uint dstW = uBloom.destinationSize.x;
    uint dstH = uBloom.destinationSize.y & 0x7FFFFFFFu;
    bool computeEV = (uBloom.destinationSize.y & 0x80000000u) != 0u;

    // Zero-pass auto-exposure: coarsest upsample pass reduces 256 stratified taps (64 lanes x 2x2)
    // across a 16x16 grid of the coarsest bloom mip in workgroup (0, 0) before any early return
    // so every GroupMemoryBarrierWithGroupSync() remains strictly workgroup-uniform.
    float targetEV = 1.0;
    if (computeEV && gid.x == 0u && gid.y == 0u) {
        uint lane = gtid.y * 8u + gtid.x;
        float threadSum = 0.0;
        [unroll]
        for (uint sy = 0u; sy < 2u; ++sy) {
            [unroll]
            for (uint sx = 0u; sx < 2u; ++sx) {
                float2 sampleUv = (float2(gtid.xy * 2u + uint2(sx, sy)) + 0.5) * (1.0 / 16.0);
                float3 rgb = sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, sampleUv, 0.0).rgb);
                float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));
                threadSum += log(max(lum, 1e-4));
            }
        }
        gsLogLum[lane] = threadSum;
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                gsLogLum[lane] += gsLogLum[lane + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (lane == 0u) {
            float avgLogLum = gsLogLum[0] * (1.0 / 256.0);
            targetEV = clamp(log2(0.18 / max(exp(avgLogLum), 0.005)), -3.0, 2.0);
        }
    }

    if (tid.x >= dstW || tid.y >= dstH) {
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(dstW), float(dstH));
    float2 d = uBloom.invSourceSize;

    float3 s = float3(0.0, 0.0, 0.0);
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x, -d.y), 0.0).rgb) * 1.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2( 0.0, -d.y), 0.0).rgb) * 2.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x, -d.y), 0.0).rgb) * 1.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x,  0.0), 0.0).rgb) * 2.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv,                      0.0).rgb) * 4.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x,  0.0), 0.0).rgb) * 2.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x,  d.y), 0.0).rgb) * 1.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2( 0.0,  d.y), 0.0).rgb) * 2.0;
    s += sanitizeHdr3(gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x,  d.y), 0.0).rgb) * 1.0;

    float3 tent = sanitizeHdr3(s * (1.0 / 16.0));
    float3 finer = sanitizeHdr3(gFinerTex.SampleLevel(gLinearClamp, uv, 0.0).rgb);
    float outAlpha = 1.0;
    if (tid.x == 0u && tid.y == 0u) {
        outAlpha = computeEV ? targetEV : gSrcTex.Load(int3(0, 0, 0)).a;
    }
    gDstTex[tid.xy] = float4(sanitizeHdr3(lerp(finer, tent, 0.5)), outAlpha);
}
