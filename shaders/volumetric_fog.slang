import abi;

// M9 160x90x64 exponential-depth froxel volumetric fog & god-rays passes.
// Slice depth: z(i) = near * pow(far / near, i / 64.0).

static const uint FROXEL_WIDTH = 160u;
static const uint FROXEL_HEIGHT = 90u;
static const uint FROXEL_DEPTH = 64u;

[[vk::binding(0, 0)]] ConstantBuffer<ShadeUniforms> uShade;
[[vk::binding(1, 0)]] ConstantBuffer<M9Uniforms> uM9;
[[vk::binding(2, 0)]] ConstantBuffer<TaaUniforms> uTaa;
[[vk::binding(3, 0)]] Texture3D<float4> gPrevScatter;
[[vk::binding(4, 0)]] [format("rgba16f")] RWTexture3D<float4> gScatterOut;
[[vk::binding(5, 0)]] Texture3D<float4> gScatterSrc;
[[vk::binding(6, 0)]] [format("rgba16f")] RWTexture3D<float4> gIntegratedOut;
[[vk::binding(7, 0)]] SamplerState gLinearClamp;
[[vk::binding(9, 0)]] Texture2DArray<float> gShadowMap;
[[vk::binding(10, 0)]] SamplerComparisonState gShadowCmp;

float3 reconstructFroxelWorldPos(float2 ndc, float viewZ) {
    float ndcZ = max(uShade.nearPlane, 1e-4) / max(viewZ, 1e-4);
    float4 worldH = mul(uTaa.invVP, float4(ndc.x, ndc.y, ndcZ, 1.0));
    return worldH.xyz / max(abs(worldH.w), 1e-6);
}

float3 reconstructFroxelRayDir(float2 ndc) {
    float4 nearH = mul(uTaa.invVP, float4(ndc.x, ndc.y, 1.0, 1.0));
    float4 midH  = mul(uTaa.invVP, float4(ndc.x, ndc.y, 0.5, 1.0));
    float nearInvW = (nearH.w < 0.0 ? -1.0 : 1.0) / max(abs(nearH.w), 1e-6);
    float midInvW  = (midH.w  < 0.0 ? -1.0 : 1.0) / max(abs(midH.w),  1e-6);
    float3 d = midH.xyz * midInvW - nearH.xyz * nearInvW;
    float lenSq = dot(d, d);
    return (lenSq > 1e-10) ? (d * rsqrt(lenSq)) : float3(0.0, 0.0, -1.0);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void froxelScatterMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= FROXEL_WIDTH || tid.y >= FROXEL_HEIGHT || tid.z >= FROXEL_DEPTH) {
        return;
    }

    float baseDensity = max(uM9.fogParams.z, 0.0);
    if (baseDensity <= 0.0) {
        gScatterOut[tid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float fogNear = max(uM9.fogParams.x, 1e-3);
    float fogFar = max(uM9.fogParams.y, fogNear + 1.0);
    float fogAlbedo = saturate(uM9.fogParams.w);
    float depthRatio = fogFar / fogNear;

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(FROXEL_WIDTH), float(FROXEL_HEIGHT));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    float frameOffset = frac(float(uM9.control.x & 63u) * 0.61803398875);
    float ign = frac(52.9829189 * frac(dot(float2(tid.xy) + frameOffset * 17.0, float2(0.06711056, 0.00583715))));

    float jitteredT = (float(tid.z) + ign) / float(FROXEL_DEPTH);
    float centerT = (float(tid.z) + 0.5) / float(FROXEL_DEPTH);
    float viewZ = fogNear * pow(depthRatio, jitteredT);
    float centerZ = fogNear * pow(depthRatio, centerT);

    float3 worldPos = reconstructFroxelWorldPos(ndc, viewZ);
    float3 centerWorldPos = reconstructFroxelWorldPos(ndc, centerZ);

    float groundY = uShade.fogColorAndGroundY.w;
    float heightAboveGround = max(worldPos.y - groundY, 0.0);
    float heightFactor = exp(-0.045 * heightAboveGround);
    float lowBand = exp(-0.14 * heightAboveGround);

    float mistMod = 1.0;
    if (lowBand >= 0.02) {
        float2 windXZ = uShade.windDirAndStrength.xz;
        float windLenSq = dot(windXZ, windXZ);
        float2 windUnit = (windLenSq > 1e-6) ? (windXZ * rsqrt(max(windLenSq, 1e-6))) : float2(0.8, 0.6);
        float windSpeed = 0.015 + 0.025 * max(uShade.windDirAndStrength.w, 0.0);
        float2 windDrift = windUnit * (uShade.cameraPosAndTime.w * windSpeed);

        float mist = valueNoise2D(worldPos.xz * 0.028 + windDrift);
        float mistDetail = valueNoise2D(rotate37(worldPos.xz * 0.062) - windDrift * 1.4 + float2(11.3, 5.7));
        float mistWisp = smoothstep(0.28, 0.82, mist * 0.68 + mistDetail * 0.32);
        mistMod = lerp(1.0, lerp(0.55, 1.85, mistWisp), lowBand);
    }
    float sigma = baseDensity * heightFactor * mistMod;

    uint mood = uM9.control.x >> 30u;

    float sunLenSq = dot(uShade.sunDirAndIntensity.xyz, uShade.sunDirAndIntensity.xyz);
    float3 L = (sunLenSq > 1e-10)
        ? (uShade.sunDirAndIntensity.xyz * rsqrt(sunLenSq))
        : float3(0.0, 1.0, 0.0);
    float3 sunLight = evaluateSunTint(L.y) * max(uShade.sunDirAndIntensity.w, 0.0);

    float3 toPos = worldPos - uShade.cameraPosAndTime.xyz;
    float dist = length(toPos);
    float3 V = (dist > 1e-5) ? (toPos / dist) : float3(0.0, 0.0, -1.0);

    float csm = sampleCsmSingleTap(worldPos, float3(0.0, 0.0, 0.0), viewZ, uShade, gShadowMap, gShadowCmp);

    const float g = 0.76;
    const float g2 = g * g;
    float cosTheta = clamp(dot(V, L), -1.0, 1.0);
    float k = 1.0 + g2 - 2.0 * g * cosTheta;
    float hg = (1.0 - g2) / (12.56637061 * k * sqrt(k));

    float3 skyAmbient = evaluateWeatherSky(
        normalize(float3(V.x * 0.25, 0.55, V.z * 0.25)),
        L,
        uShade.sunDirAndIntensity.w,
        uShade.skyColorAndAmbient.rgb,
        mood,
        false
    );
    float3 scatterColor = sigma * fogAlbedo * (sunLight * csm * hg * 2.5 + uShade.fogColorAndGroundY.rgb * 0.45 + skyAmbient * 0.25);
    float4 current = float4(max(scatterColor, float3(0.0, 0.0, 0.0)), sigma);

    // Temporal reprojection through uTaa.prevVP + exponential log depth (0.90 history / 0.10 current).
    if (uM9.control.w == 0u) {
        float4 prevClip = mul(uTaa.prevVP, float4(centerWorldPos, 1.0));
        if (prevClip.w > fogNear && prevClip.w < fogFar) {
            float2 prevUv = (prevClip.xy / prevClip.w) * float2(0.5, -0.5) + 0.5;
            float prevW = log(prevClip.w / fogNear) / log(depthRatio);
            if (prevUv.x > 0.0 && prevUv.x < 1.0 &&
                prevUv.y > 0.0 && prevUv.y < 1.0 &&
                prevW > 0.0 && prevW < 1.0) {
                float4 prev = gPrevScatter.SampleLevel(gLinearClamp, float3(prevUv, prevW), 0.0);
                current = lerp(prev, current, 0.10);
            }
        }
    }

    gScatterOut[tid] = current;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void froxelAccumulateMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= FROXEL_WIDTH || tid.y >= FROXEL_HEIGHT) {
        return;
    }

    float fogNear = max(uM9.fogParams.x, 1e-3);
    float fogFar = max(uM9.fogParams.y, fogNear + 1.0);
    float depthRatio = fogFar / fogNear;

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(FROXEL_WIDTH), float(FROXEL_HEIGHT));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float3 rayDir = reconstructFroxelRayDir(ndc);
    float3 camForward = reconstructFroxelRayDir(float2(0.0, 0.0));
    float cosAngle = max(dot(rayDir, camForward), 0.15);

    float3 accumInscatter = float3(0.0, 0.0, 0.0);
    float accumTrans = 1.0;
    float prevZ = fogNear;

    for (uint z = 0u; z < FROXEL_DEPTH; ++z) {
        float nextZ = fogNear * pow(depthRatio, float(z + 1u) / float(FROXEL_DEPTH));
        float ds = max((nextZ - prevZ) / cosAngle, 1e-4);
        prevZ = nextZ;

        float4 cell = gScatterSrc.Load(int4(int(tid.x), int(tid.y), int(z), 0));
        float3 S = max(cell.rgb, float3(0.0, 0.0, 0.0));
        float sigma = max(cell.a, 0.0);

        float sliceTrans = exp(-min(sigma * ds, 80.0));
        float3 sliceInscatter = (S - S * sliceTrans) / max(sigma, 1e-5);

        accumInscatter += accumTrans * sliceInscatter;
        accumTrans *= sliceTrans;

        gIntegratedOut[uint3(tid.xy, z)] = float4(accumInscatter, accumTrans);
    }
}
