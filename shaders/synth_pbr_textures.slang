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

    [loop]
    for (int dy = -1; dy <= 1; ++dy) {
        [loop]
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

float periodicRidge(float t) {
    return 1.0 - abs(frac(t) * 2.0 - 1.0);
}

struct LayerSample {
    float height;
    float3 albedoMod; // linear modulation around 1.0 (e.g. 0.45..1.35)
    float microAO;
    float roughness;
    float reliefScale;
};

LayerSample evalTerrainDuff(float2 uv) {
    // Photogrammetry-grade dry forest floor duff: layered FBM humus + Voronoi grit +
    // three integer-sheared non-orthogonal pine-needle ridge layers + fine grain.
    // Puddle darkening, specular roughness drop, and normal flattening are applied once
    // at runtime in shade_visibility.slang gated by terrain slope (geomN.y).
    float macroHumus = tileFbm(uv, uint2(6u, 6u), 101u);
    float midHumus = tileFbm(uv, uint2(18u, 18u), 113u);
    float3 grit = tileVoronoi(uv, uint2(24u, 24u), 137u);
    // Three integer-sheared periodic coordinates eliminate crosshatch regularity while tiling seamlessly.
    float2 nUvA = float2(uv.x + uv.y, uv.x - uv.y);
    float2 nUvB = float2(uv.x - uv.y, uv.x + uv.y);
    float2 nUvC = float2(2.0 * uv.x + uv.y, uv.x - uv.y);
    float rawNA = 1.0 - abs(tileValueNoise(nUvA, uint2(192u, 8u), 173u) * 2.0 - 1.0);
    float rawNB = 1.0 - abs(tileValueNoise(nUvB, uint2(192u, 8u), 211u) * 2.0 - 1.0);
    float rawNC = 1.0 - abs(tileValueNoise(nUvC, uint2(128u, 8u), 233u) * 2.0 - 1.0);
    float needles = max(max(pow(rawNA, 6.0), pow(rawNB, 6.0)), pow(rawNC, 6.0));
    float fineGrain = tileValueNoise(uv, uint2(256u, 256u), 251u);

    float hRaw = saturate(
        0.38 * macroHumus +
        0.16 * midHumus +
        0.16 * (1.0 - saturate(grit.x)) +
        0.22 * needles +
        0.08 * fineGrain
    );

    float3 darkHumus = float3(0.48, 0.42, 0.36);
    float3 midLoam = float3(0.98, 0.90, 0.80);
    float3 warmNeedle = float3(1.26, 1.02, 0.74);
    float3 mossFleck = float3(0.74, 1.08, 0.66);
    float3 col = lerp(darkHumus, midLoam, smoothstep(0.18, 0.78, 0.65 * macroHumus + 0.35 * midHumus));
    col = lerp(col, warmNeedle, needles * 0.75);
    col = lerp(col, mossFleck, smoothstep(0.68, 0.90, macroHumus) * (1.0 - needles) * 0.30);
    col *= lerp(0.86, 1.10, fineGrain);
    // Darken dry humus crevices while keeping puddle wetness strictly runtime-only.
    col *= lerp(0.74, 1.0, smoothstep(0.16, 0.48, hRaw));

    LayerSample s;
    s.height = hRaw;
    s.albedoMod = col;
    s.microAO = lerp(0.54, 1.0, smoothstep(0.14, 0.74, hRaw));
    s.roughness = lerp(0.78, 0.95, 0.55 * needles + 0.45 * fineGrain);
    s.reliefScale = 0.026;
    return s;
}

LayerSample evalWetBark(float2 uv) {
    // Domain-warped Douglas Fir bark plates + deep vertical fissures + horizontal scale flakes + olive lichen.
    float warp = 0.055 * (tileFbm(uv, uint2(6u, 3u), 307u) - 0.5);
    float2 warpedUv = float2(uv.x + warp, uv.y);

    float furrow = tileFbm(warpedUv, uint2(24u, 4u), 331u);
    float3 plates = tileVoronoi(warpedUv, uint2(18u, 5u), 389u);
    float plateMask = smoothstep(0.015, 0.10, plates.y);
    float scaleFlake = smoothstep(0.76, 0.86, tileValueNoise(warpedUv, uint2(12u, 112u), 419u));
    float lichenNoise = tileFbm(uv, uint2(32u, 32u), 433u);
    float lichenMask = smoothstep(0.66, 0.76, lichenNoise) * plateMask;
    float fineFiber = tileValueNoise(warpedUv, uint2(128u, 32u), 443u);

    float barkPlate = furrow * plateMask;
    float h = saturate(barkPlate * 0.82 - scaleFlake * 0.18 + 0.12 * fineFiber + 0.06 * plates.z * plateMask);

    float3 deepFissure = float3(0.42, 0.35, 0.30);
    float3 wetPlate = float3(1.16, 0.98, 0.84) * lerp(0.86, 1.14, plates.z);
    float3 oliveLichen = float3(0.82, 1.08, 0.66);
    float3 col = lerp(deepFissure, wetPlate, smoothstep(0.10, 0.68, h));
    col *= lerp(1.0, 0.72, scaleFlake * 0.75);
    col = lerp(col, oliveLichen, lichenMask * 0.34);
    col *= lerp(0.90, 1.08, fineFiber);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.42, 1.0, smoothstep(0.06, 0.68, h) * lerp(0.60, 1.0, plateMask));
    float baseRough = lerp(0.30, 0.64, 0.50 * fineFiber + 0.50 * (1.0 - smoothstep(0.30, 0.82, h)));
    s.roughness = lerp(baseRough, 0.86, lichenMask * 0.45);
    s.reliefScale = 0.044;
    return s;
}

LayerSample evalConiferNeedles(float2 uv) {
    // Criss-crossing needle bundle ridges across multi-angle sprays + dark woody twig stems + waxy cuticle contrast.
    float2 sprayA = float2(uv.x + uv.y, uv.y - uv.x);
    float2 sprayB = float2(uv.x - uv.y, uv.x + uv.y);
    float2 sprayC = float2(uv.x * 2.0 + uv.y, uv.y - uv.x);
    float rA = 1.0 - abs(tileValueNoise(sprayA, uint2(128u, 6u), 503u) * 2.0 - 1.0);
    float rB = 1.0 - abs(tileValueNoise(sprayB, uint2(128u, 6u), 541u) * 2.0 - 1.0);
    float rC = 1.0 - abs(tileValueNoise(sprayC, uint2(128u, 6u), 563u) * 2.0 - 1.0);
    float needles = max(max(pow(rA, 2.5), pow(rB, 2.5)), pow(rC, 2.8));

    float3 clumps = tileVoronoi(uv, uint2(12u, 12u), 577u);
    float twigRidge = periodicRidge(12.0 * uv.x + 0.16 * (tileValueNoise(uv, uint2(4u, 8u), 593u) - 0.5));
    float twigMask = (1.0 - smoothstep(0.040, 0.068, twigRidge)) * (1.0 - smoothstep(0.48, 0.82, needles));
    float fine = tileValueNoise(uv, uint2(128u, 128u), 607u);

    float h = saturate(0.48 * needles + 0.28 * (1.0 - saturate(clumps.x)) + 0.14 * twigMask + 0.10 * fine);

    float3 deepCanopy = float3(0.58, 0.68, 0.56);
    float3 freshTip = float3(1.18, 1.26, 0.86);
    float3 woodyTwig = float3(0.54, 0.42, 0.32);
    float3 col = lerp(deepCanopy, freshTip, smoothstep(0.18, 0.82, h));
    col *= lerp(0.90, 1.10, clumps.z);
    col = lerp(col, woodyTwig, twigMask * 0.85);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.50, 1.0, smoothstep(0.10, 0.74, h));
    // Waxy cuticle sheen on exposed needle ridges; matte inner gaps and woody twigs.
    float needleRough = lerp(0.56, 0.26, smoothstep(0.25, 0.85, needles));
    s.roughness = lerp(needleRough, 0.78, twigMask);
    s.reliefScale = 0.028;
    return s;
}

LayerSample evalSlateGranite(float2 uv) {
    // Domain-warped natural rock cleavage + sparkling quartz/mica micro-speckle + pale mineral veins.
    float2 warp = float2(
        tileFbm(uv, uint2(4u, 4u), 709u) - 0.5,
        tileFbm(uv, uint2(4u, 4u), 719u) - 0.5
    ) * 0.095;
    float strata = tileFbm(uv + warp * 0.5, uint2(6u, 18u), 701u);
    float3 macroFacet = tileVoronoi(uv + warp, uint2(9u, 9u), 733u);
    float3 subFacet = tileVoronoi(uv + warp * 0.65, uint2(22u, 22u), 769u);
    float sparkleNoise = tileValueNoise(uv, uint2(384u, 384u), 809u);

    float cleavage = smoothstep(0.015, 0.11, macroFacet.y);
    float subCleavage = smoothstep(0.025, 0.18, subFacet.y);
    float veinMask = 1.0 - smoothstep(0.008, 0.022, abs(strata - 0.5));
    float micaMask = smoothstep(0.82, 0.90, sparkleNoise);

    float h = saturate(
        (0.42 * strata + 0.34 * subCleavage + 0.18 * (1.0 - saturate(subFacet.x)) + 0.06 * veinMask)
        * lerp(0.42, 1.0, cleavage)
    );

    float3 darkCrack = float3(0.54, 0.56, 0.59);
    float3 slateBase = lerp(float3(0.80, 0.84, 0.88), float3(1.12, 1.10, 1.06), macroFacet.z);
    float3 paleVein = float3(1.28, 1.26, 1.20);
    float3 quartzMica = float3(1.34, 1.32, 1.28);

    float3 col = lerp(darkCrack, slateBase, lerp(0.25, 1.0, cleavage) * lerp(0.74, 1.0, strata));
    col = lerp(col, paleVein, veinMask * cleavage * 0.55);
    col = lerp(col, quartzMica, micaMask * 0.42);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.48, 1.0, smoothstep(0.08, 0.64, h) * lerp(0.60, 1.0, cleavage));
    float baseRough = lerp(0.56, 0.84, 0.55 * strata + 0.45 * (1.0 - subCleavage));
    s.roughness = lerp(baseRough, 0.22, micaMask * 0.75);
    s.reliefScale = 0.038;
    return s;
}

LayerSample evalWoodlandMoss(float2 uv) {
    // Dense velvety cushion tufts + deeply darkened interstitial crevices + plush ~0.92 roughness.
    float3 tufts = tileVoronoi(uv, uint2(18u, 18u), 907u);
    float midFluff = tileFbm(uv, uint2(48u, 48u), 941u);
    float microFiber = tileValueNoise(uv, uint2(256u, 256u), 977u);

    float cushion = saturate(1.0 - tufts.x);
    float h = saturate(0.55 * cushion + 0.30 * midFluff + 0.15 * microFiber);
    float creviceMask = smoothstep(0.04, 0.24, tufts.y) * smoothstep(0.18, 0.55, cushion);

    float3 deepCrevice = float3(0.40, 0.52, 0.34);
    float3 plushTip = float3(1.20, 1.30, 0.82);
    float3 col = lerp(deepCrevice, plushTip, smoothstep(0.16, 0.84, h) * lerp(0.55, 1.0, creviceMask));
    col *= lerp(0.90, 1.10, tufts.z);

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.38, 1.0, smoothstep(0.12, 0.72, h) * lerp(0.52, 1.0, creviceMask));
    s.roughness = lerp(0.88, 0.96, 0.55 * midFluff + 0.45 * microFiber);
    s.reliefScale = 0.032;
    return s;
}

LayerSample evalSwordFern(float2 uv) {
    // Organically warped central rachis + angled pinnae + incommensurate pinnate veinlets + waxy sheen.
    float organic = tileFbm(uv, uint2(12u, 16u), 1031u);
    float uWarp = 0.032 * (tileFbm(uv, uint2(4u, 8u), 1049u) - 0.5);
    float vWarp = 0.018 * (tileFbm(uv, uint2(6u, 12u), 1063u) - 0.5);
    float x = abs(frac((uv.x + uWarp) * 2.0) * 2.0 - 1.0);
    float rachis = exp(-180.0 * x * x);
    float pinnae = periodicRidge(24.0 * (uv.y + vWarp) - 6.0 * x);
    // Prime frequency (131) + organic phase modulation breaks exact 6x harmonic locking with pinnae.
    float veinlets = saturate(
        pow(periodicRidge(131.0 * (uv.y + vWarp) - 29.0 * x + 1.8 * (organic - 0.5)), 5.0)
        * lerp(0.55, 1.15, organic)
    );

    float h = saturate(0.42 * pinnae + 0.26 * rachis + 0.18 * veinlets + 0.14 * organic);

    float3 bladeDark = float3(0.68, 0.84, 0.62);
    float3 bladeFresh = float3(1.18, 1.24, 0.86);
    float3 rachisTint = float3(1.24, 1.28, 0.82);
    float3 col = lerp(bladeDark, bladeFresh, smoothstep(0.16, 0.84, 0.60 * pinnae + 0.25 * organic + 0.15 * veinlets));
    col = lerp(col, rachisTint, saturate(rachis * 0.60 + veinlets * 0.25));

    LayerSample s;
    s.height = h;
    s.albedoMod = col;
    s.microAO = lerp(0.62, 1.0, smoothstep(0.10, 0.72, h));
    // Waxy translucent sheen across pinnae, rachis, and fine veinlets.
    s.roughness = lerp(0.44, 0.24, 0.55 * pinnae + 0.25 * rachis + 0.20 * veinlets);
    s.reliefScale = 0.024;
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
