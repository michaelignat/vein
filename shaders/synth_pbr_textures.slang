import abi;

// GPU-synthesized tileable 6-layer PBR texture arrays (one-time init compute pass).
// Layers: 0=Terrain Duff, 1=Wet Bark, 2=Conifer Needles, 3=Slate Granite, 4=Woodland Moss, 5=Sword Fern.
// Every noise octave wraps on an integer lattice period so textures tile with zero seams.
// gAlbedoAOOut: RGB = linear modulation * 0.5 (neutral 1.0 => 0.5 linear => 128/255), A = linear micro-AO.
// gNormalRHOut: RG = tangent normal xy * 0.5 + 0.5, B = linear roughness, A = normalized height.

struct SynthPbrUniforms {
    uint texSize;
    uint layerCount;
    uint pad0;
    uint pad1;
};

[[vk::binding(0, 0)]] ConstantBuffer<SynthPbrUniforms> uSynth;
[[vk::binding(1, 0)]] [format("rgba8")] RWTexture2DArray<float4> gAlbedoAOOut;
[[vk::binding(2, 0)]] [format("rgba8")] RWTexture2DArray<float4> gNormalRHOut;

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float hashU2(uint2 p, uint seed) {
    uint h = pcgHash(p.x + pcgHash(p.y + pcgHash(seed)));
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float2 hashU2Vec(uint2 p, uint seed) {
    uint h0 = pcgHash(p.x + pcgHash(p.y + pcgHash(seed)));
    uint h1 = pcgHash(h0 ^ 0x9E3779B9u);
    return float2(float(h0 & 0x00FFFFFFu), float(h1 & 0x00FFFFFFu)) * (1.0 / 16777216.0);
}

// Seamless periodic 2D value noise with independent integer X/Y periods.
float tileValueNoise(float2 uv, uint2 period, uint seed) {
    float2 p = frac(uv) * float2(float(period.x), float(period.y));
    uint2 i0 = uint2(floor(p)) % period;
    uint2 i1 = (i0 + uint2(1u, 1u)) % period;
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);

    float a = hashU2(uint2(i0.x, i0.y), seed);
    float b = hashU2(uint2(i1.x, i0.y), seed);
    float c = hashU2(uint2(i0.x, i1.y), seed);
    float d = hashU2(uint2(i1.x, i1.y), seed);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

// Seamless 4-octave periodic fBM.
float tileFbm(float2 uv, uint2 basePeriod, uint seed) {
    float sum = 0.0;
    float amp = 0.5;
    float norm = 0.0;
    uint2 per = basePeriod;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        sum += amp * tileValueNoise(uv, per, seed + uint(i) * 97u);
        norm += amp;
        per *= 2u;
        amp *= 0.5;
    }
    return sum / norm;
}

// Seamless periodic cellular Voronoi returning (F1, F2 - F1, cellId).
float3 tileVoronoi(float2 uv, uint2 period, uint seed) {
    float2 p = frac(uv) * float2(float(period.x), float(period.y));
    int2 baseCell = int2(floor(p));
    float2 localF = frac(p);

    float d1 = 8.0;
    float d2 = 8.0;
    float cellId = 0.0;
    int2 perI = int2(int(period.x), int(period.y));

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 neighbor = baseCell + int2(dx, dy);
            uint2 wrapped = uint2(
                uint(((neighbor.x % perI.x) + perI.x) % perI.x),
                uint(((neighbor.y % perI.y) + perI.y) % perI.y)
            );
            float2 jitter = hashU2Vec(wrapped, seed);
            float2 diff = float2(float(dx), float(dy)) + jitter - localF;
            float d = dot(diff, diff);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                cellId = hashU2(wrapped, seed + 53u);
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float f1 = sqrt(d1);
    float f2 = sqrt(d2);
    return float3(f1, f2 - f1, cellId);
}

struct LayerSample {
    float height;
    float3 albedoMod; // linear modulation around 1.0 (e.g. 0.55..1.35)
    float microAO;
    float roughness;
    float reliefScale;
};

LayerSample evalTerrainDuff(float2 uv) {
    // Rich forest floor duff: clodded humus + criss-crossed fallen pine needles + damp litter.
    float macroLoam = tileFbm(uv, uint2(6u, 6u), 101u);
    float3 clods = tileVoronoi(uv, uint2(14u, 14u), 137u);
    // Integer-shear periodic coordinates keep criss-crossed needle layers 100% tileable.
    float2 nUvA = float2(uv.x + uv.y, uv.x - uv.y);
    float2 nUvB = float2(uv.x * 2.0 - uv.y, uv.x + uv.y * 2.0);
    float needlesA = 1.0 - abs(tileValueNoise(nUvA, uint2(18u, 6u), 173u) * 2.0 - 1.0);
    float needlesB = 1.0 - abs(tileValueNoise(nUvB, uint2(8u, 20u), 211u) * 2.0 - 1.0);
    float needleLayer = max(pow(needlesA, 3.0), pow(needlesB, 3.0));
    float fineGrit = tileValueNoise(uv, uint2(48u, 48u), 251u);

    float h = saturate(0.45 * macroLoam + 0.20 * (1.0 - saturate(clods.x)) + 0.25 * needleLayer + 0.10 * fineGrit);

    float3 darkHumus = float3(0.62, 0.56, 0.48);
    float3 warmNeedle = float3(1.24, 1.04, 0.78);
    float3 mossFleck = float3(0.76, 1.08, 0.68);
    float3 col = lerp(darkHumus, float3(1.02, 0.96, 0.88), macroLoam);
    col = lerp(col, warmNeedle, needleLayer * 0.68);
    col = lerp(col, mossFleck, smoothstep(0.68, 0.90, macroLoam) * (1.0 - needleLayer) * 0.35);
    col *= lerp(0.88, 1.10, fineGrit);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.62, 1.0, smoothstep(0.12, 0.78, h));
    s.roughness = lerp(0.80, 0.95, 0.6 * needleLayer + 0.4 * fineGrit);
    s.reliefScale = 0.032;
    return s;
}

LayerSample evalWetBark(float2 uv) {
    // Deep vertical redwood/Douglas-fir bark furrows + scaly bark plates + horizontal lenticels.
    float warp = (tileFbm(uv, uint2(6u, 3u), 307u) - 0.5) * 0.045;
    float2 warpedUv = float2(uv.x + warp, uv.y);

    float furrowA = tileFbm(warpedUv, uint2(14u, 3u), 331u);
    float furrowB = tileValueNoise(warpedUv, uint2(28u, 6u), 353u);
    float3 plates = tileVoronoi(warpedUv, uint2(12u, 4u), 389u);
    float lenticels = tileValueNoise(uv, uint2(8u, 40u), 419u);
    float fineGrain = tileValueNoise(warpedUv, uint2(56u, 16u), 443u);

    float ridge = smoothstep(0.18, 0.82, 0.62 * furrowA + 0.38 * furrowB);
    float crackMask = smoothstep(0.03, 0.22, plates.y);
    float h = saturate(ridge * crackMask * 0.78 + 0.12 * lenticels + 0.10 * fineGrain);

    float3 deepFissure = float3(0.46, 0.40, 0.36);
    float3 wetPlate = float3(1.16, 1.00, 0.88) * lerp(0.88, 1.12, plates.z);
    float3 barkLichen = float3(0.88, 1.06, 0.82);
    float3 col = lerp(deepFissure, wetPlate, smoothstep(0.15, 0.72, h));
    col = lerp(col, barkLichen, smoothstep(0.76, 0.94, furrowA * lenticels) * 0.25);
    col *= lerp(0.90, 1.08, fineGrain);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.46, 1.0, smoothstep(0.08, 0.70, h));
    // Rain-slick outer plates and damp fissures have lower roughness; fibrous flakes stay rougher.
    s.roughness = lerp(0.28, 0.62, 0.55 * fineGrain + 0.45 * (1.0 - smoothstep(0.35, 0.85, h)));
    s.reliefScale = 0.055;
    return s;
}

LayerSample evalConiferNeedles(float2 uv) {
    // Overlapping conifer needle sprays with integer-periodic crossed shoots.
    float2 sprayA = float2(uv.x + uv.y, uv.y * 2.0 - uv.x);
    float2 sprayB = float2(uv.x - uv.y, uv.y * 2.0 + uv.x);
    float nA = 1.0 - abs(tileValueNoise(sprayA, uint2(16u, 8u), 503u) * 2.0 - 1.0);
    float nB = 1.0 - abs(tileValueNoise(sprayB, uint2(16u, 8u), 541u) * 2.0 - 1.0);
    float3 clumps = tileVoronoi(uv, uint2(10u, 10u), 577u);
    float fine = tileValueNoise(uv, uint2(44u, 44u), 607u);

    float needles = max(pow(nA, 2.2), pow(nB, 2.2));
    float h = saturate(0.45 * needles + 0.35 * (1.0 - saturate(clumps.x)) + 0.20 * fine);

    float3 deepCanopy = float3(0.64, 0.72, 0.62);
    float3 freshTip = float3(1.18, 1.24, 0.88);
    float3 col = lerp(deepCanopy, freshTip, smoothstep(0.20, 0.85, h));
    col *= lerp(0.90, 1.10, clumps.z);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.55, 1.0, smoothstep(0.10, 0.75, h));
    s.roughness = lerp(0.34, 0.54, 1.0 - needles * 0.65);
    s.reliefScale = 0.036;
    return s;
}

LayerSample evalSlateGranite(float2 uv) {
    // Fractured slate-granite: sharp Voronoi cleavage + horizontal strata + crystalline mineral speckle.
    float strata = tileFbm(uv, uint2(5u, 14u), 701u);
    float3 macroCrack = tileVoronoi(uv, uint2(6u, 6u), 733u);
    float3 subFacet = tileVoronoi(uv, uint2(16u, 16u), 769u);
    float sparkle = tileValueNoise(uv, uint2(64u, 64u), 809u);

    float crack = smoothstep(0.02, 0.14, macroCrack.y);
    float facet = smoothstep(0.04, 0.24, subFacet.y);
    float h = saturate((0.48 * strata + 0.32 * facet + 0.20 * (1.0 - saturate(subFacet.x))) * lerp(0.35, 1.0, crack));

    float3 darkCrack = float3(0.48, 0.50, 0.52);
    float3 slateBase = lerp(float3(0.84, 0.87, 0.90), float3(1.12, 1.10, 1.06), macroCrack.z);
    float3 quartzSpeck = float3(1.26, 1.25, 1.22);
    float3 col = lerp(darkCrack, slateBase, crack * lerp(0.70, 1.0, strata));
    col = lerp(col, quartzSpeck, smoothstep(0.76, 0.96, sparkle) * 0.35);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.48, 1.0, smoothstep(0.10, 0.65, h) * lerp(0.55, 1.0, crack));
    s.roughness = lerp(0.54, 0.84, 0.6 * (1.0 - smoothstep(0.72, 0.95, sparkle)) + 0.4 * strata);
    s.reliefScale = 0.048;
    return s;
}

LayerSample evalWoodlandMoss(float2 uv) {
    // Plush mossy cushions (inverted Voronoi domes) + dense fine velvety micro-tufts.
    float3 domes = tileVoronoi(uv, uint2(10u, 10u), 907u);
    float tufts = tileFbm(uv, uint2(24u, 24u), 941u);
    float micro = tileValueNoise(uv, uint2(64u, 64u), 977u);

    float cushion = pow(saturate(1.0 - domes.x * 1.05), 1.4);
    float h = saturate(0.58 * cushion + 0.28 * tufts + 0.14 * micro);

    float3 deepMoss = float3(0.58, 0.68, 0.52);
    float3 plushTip = float3(1.18, 1.28, 0.84);
    float3 col = lerp(deepMoss, plushTip, smoothstep(0.18, 0.84, h));
    col *= lerp(0.90, 1.10, domes.z);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.52, 1.0, smoothstep(0.12, 0.72, h));
    s.roughness = lerp(0.82, 0.97, 0.5 * tufts + 0.5 * micro);
    s.reliefScale = 0.042;
    return s;
}

LayerSample evalSwordFern(float2 uv) {
    // Sword fern pinnae chevrons + central rachis + fine botanical blade venation.
    float uCentered = abs(frac(uv.x * 2.0) * 2.0 - 1.0);
    float chevronPhase = uv.y * 16.0 - uCentered * 4.0;
    float pinnae = 0.5 + 0.5 * cos(chevronPhase * 6.2831853);
    float subVein = 0.5 + 0.5 * cos((uv.y * 48.0 - uCentered * 12.0) * 6.2831853);
    float rachis = exp(-uCentered * uCentered * 42.0);
    float organic = tileFbm(uv, uint2(8u, 12u), 1031u);

    float h = saturate(0.45 * pinnae + 0.22 * rachis + 0.15 * subVein + 0.18 * organic);

    float3 bladeDark = float3(0.74, 0.86, 0.68);
    float3 bladeFresh = float3(1.16, 1.22, 0.88);
    float3 veinTint = float3(1.22, 1.26, 0.84);
    float3 col = lerp(bladeDark, bladeFresh, smoothstep(0.18, 0.82, 0.65 * pinnae + 0.35 * organic));
    col = lerp(col, veinTint, rachis * 0.45);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.68, 1.0, smoothstep(0.12, 0.75, h));
    s.roughness = lerp(0.32, 0.50, 0.6 * (1.0 - pinnae) + 0.4 * organic);
    s.reliefScale = 0.030;
    return s;
}

LayerSample evalLayer(float2 uv, uint layer) {
    if (layer == MAT_TERRAIN) {
        return evalTerrainDuff(uv);
    }
    if (layer == MAT_BARK) {
        return evalWetBark(uv);
    }
    if (layer == MAT_FOLIAGE) {
        return evalConiferNeedles(uv);
    }
    if (layer == MAT_ROCK) {
        return evalSlateGranite(uv);
    }
    if (layer == MAT_MOSS) {
        return evalWoodlandMoss(uv);
    }
    return evalSwordFern(uv);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void synthPbrMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uSynth.texSize || tid.y >= uSynth.texSize || tid.z >= uSynth.layerCount) {
        return;
    }

    float invSize = 1.0 / float(max(uSynth.texSize, 1u));
    float2 uv = (float2(tid.xy) + 0.5) * invSize;
    uint layer = tid.z;

    LayerSample center = evalLayer(uv, layer);
    float hL = evalLayer(frac(uv + float2(-invSize, 0.0)), layer).height;
    float hR = evalLayer(frac(uv + float2( invSize, 0.0)), layer).height;
    float hD = evalLayer(frac(uv + float2(0.0, -invSize)), layer).height;
    float hU = evalLayer(frac(uv + float2(0.0,  invSize)), layer).height;

    float slopeScale = 0.5 * float(max(uSynth.texSize, 1u)) * center.reliefScale;
    float dhdu = (hR - hL) * slopeScale;
    float dhdv = (hU - hD) * slopeScale;
    float3 tangentN = normalize(float3(-dhdu, -dhdv, 1.0));

    // Store linear modulation * 0.5 directly in RGBA8Unorm so hardware mip generation
    // and trilinear filtering average linearly without gamma distortion (neutral 1.0 => 0.5).
    gAlbedoAOOut[tid] = float4(saturate(center.albedoMod * 0.5), saturate(center.microAO));
    gNormalRHOut[tid] = float4(
        tangentN.x * 0.5 + 0.5,
        tangentN.y * 0.5 + 0.5,
        saturate(center.roughness),
        saturate(center.height)
    );
}
