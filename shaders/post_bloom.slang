import abi;

// M9 4-mip Karis-weighted bloom downsample + 9-tap tent upsample passes.

[[vk::binding(0, 0)]] ConstantBuffer<BloomUniforms> uBloom;
[[vk::binding(1, 0)]] Texture2D<float4> gSrcTex;
[[vk::binding(2, 0)]] Texture2D<float4> gFinerTex;
[[vk::binding(3, 0)]] SamplerState gLinearClamp;
[[vk::binding(4, 0)]] [format("rgba16f")] RWTexture2D<float4> gDstTex;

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

    float3 c0 = max(gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x, -d.y), 0.0).rgb, float3(0.0, 0.0, 0.0));
    float3 c1 = max(gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x, -d.y), 0.0).rgb, float3(0.0, 0.0, 0.0));
    float3 c2 = max(gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x,  d.y), 0.0).rgb, float3(0.0, 0.0, 0.0));
    float3 c3 = max(gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x,  d.y), 0.0).rgb, float3(0.0, 0.0, 0.0));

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
    gDstTex[tid.xy] = float4(avg, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void bloomUpsampleMain(uint3 tid : SV_DispatchThreadID) {
    uint dstW = uBloom.destinationSize.x;
    uint dstH = uBloom.destinationSize.y & 0x7FFFFFFFu;
    if (tid.x >= dstW || tid.y >= dstH) {
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(dstW), float(dstH));
    float2 d = uBloom.invSourceSize;

    float3 s = float3(0.0, 0.0, 0.0);
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x, -d.y), 0.0).rgb * 1.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2( 0.0, -d.y), 0.0).rgb * 2.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x, -d.y), 0.0).rgb * 1.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x,  0.0), 0.0).rgb * 2.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv,                      0.0).rgb * 4.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x,  0.0), 0.0).rgb * 2.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2(-d.x,  d.y), 0.0).rgb * 1.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2( 0.0,  d.y), 0.0).rgb * 2.0;
    s += gSrcTex.SampleLevel(gLinearClamp, uv + float2( d.x,  d.y), 0.0).rgb * 1.0;

    float3 tent = max(s * (1.0 / 16.0), float3(0.0, 0.0, 0.0));
    float3 finer = max(gFinerTex.SampleLevel(gLinearClamp, uv, 0.0).rgb, float3(0.0, 0.0, 0.0));
    gDstTex[tid.xy] = float4(lerp(finer, tent, 0.5), 1.0);
}
