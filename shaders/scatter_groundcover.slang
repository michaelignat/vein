import abi;

// GPU-driven micro-groundcover scatter pass.
// Evaluates a world-snapped 640x640 candidate grid around the camera, applies radial
// density falloff, exact gen_terrain_patch diagonal height/normal interpolation, slope
// filtering, 6-plane frustum culling with wind-expanded bounds, weighted species selection,
// and portable wave-level compaction into gInstancesOut + gWorkOut + gCullDispatchArgs.

static const uint SCATTER_GRID_DIM = 640u;
static const uint SCATTER_CANDIDATE_COUNT = SCATTER_GRID_DIM * SCATTER_GRID_DIM;

[[vk::binding(0, 0)]] ConstantBuffer<ScatterUniforms> uScatter;
[[vk::binding(1, 0)]] Texture2D<float4> gTerrainField;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> gSpecies;
[[vk::binding(3, 0)]] RWStructuredBuffer<InstanceGpu> gInstancesOut;
[[vk::binding(4, 0)]] RWStructuredBuffer<CullWorkItem> gWorkOut;
[[vk::binding(5, 0)]] RWStructuredBuffer<DispatchIndirectArgs> gCullDispatchArgs;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gCounters;
[[vk::binding(7, 0)]] ConstantBuffer<TerrainMetaUniforms> uTerrainMeta;

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float hashToUnitFloat(uint h) {
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float4 quatMul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

// Shortest-arc quaternion rotating +Y onto unit target normal `upDir`.
float4 quatFromUpToNormal(float3 upDir) {
    float3 u = float3(0.0, 1.0, 0.0);
    float d = clamp(dot(u, upDir), -1.0, 1.0);
    if (d > 0.9999) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    if (d < -0.9999) {
        return float4(1.0, 0.0, 0.0, 0.0);
    }
    float3 axis = cross(u, upDir);
    float4 q = float4(axis.x, axis.y, axis.z, 1.0 + d);
    return q * rsqrt(max(dot(q, q), 1e-8));
}

void decodeTerrainSample(float4 sampleT, out float3 unitN, out float wet) {
    float lenSq = dot(sampleT.gba, sampleT.gba);
    float invLen = rsqrt(max(lenSq, 1e-8));
    bool validN = (lenSq > 1e-8);
    unitN = validN ? (sampleT.gba * invLen) : float3(0.0, 1.0, 0.0);
    float len = validN ? (lenSq * invLen) : 1.0;
    wet = saturate((len - 1.0) * 0.5);
}

bool frustumContainsSphere(float3 center, float radius) {
    [unroll]
    for (int i = 0; i < 6; ++i) {
        float4 p = uScatter.frustumPlanes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scatterGroundcoverMain(uint3 tid : SV_DispatchThreadID) {
    uint id = tid.x;
    bool survived = false;
    InstanceGpu inst = (InstanceGpu)0;
    uint clusterIdx = 0u;

    if (id < SCATTER_CANDIDATE_COUNT) {
        float cellSize = max(uScatter.cameraAndCell.w, 1e-3);
        float3 camPos = uScatter.cameraAndCell.xyz;
        int2 camCell = int2(floor(camPos.xz / cellSize));
        int2 cell = camCell + int2(int(id % SCATTER_GRID_DIM), int(id / SCATTER_GRID_DIM)) - int2(320, 320);

        uint h0 = pcgHash(uint(cell.x) ^ pcgHash(uint(cell.y) ^ pcgHash(uScatter.seed)));
        uint h1 = pcgHash(h0 ^ 0x9E3779B9u);
        uint h2 = pcgHash(h1 ^ 0x85EBCA6Bu);
        uint h3 = pcgHash(h2 ^ 0xC2B2AE35u);
        uint h4 = pcgHash(h3 ^ 0x27D4EB2Fu);
        uint h5 = pcgHash(h4 ^ 0x165667B1u);

        float2 hash2 = float2(hashToUnitFloat(h0), hashToUnitFloat(h1));
        float2 xz = cellSize * (float2(cell) + hash2);

        float dist = length(xz - camPos.xz);
        float density = 1.0 - smoothstep(10.0, 36.0, dist);
        float rDensity = hashToUnitFloat(h2);

        float gridRes = uTerrainMeta.originXZ_invStep_res.w;
        float2 gridCoord = (xz - uTerrainMeta.originXZ_invStep_res.xy) * uTerrainMeta.originXZ_invStep_res.z;

        if (density > 0.0 && rDensity < density &&
            gridRes >= 1.0 &&
            gridCoord.x >= 0.0 && gridCoord.y >= 0.0 &&
            gridCoord.x < gridRes && gridCoord.y < gridRes) {
            int maxCellIdx = max(int(gridRes) - 1, 0);
            int2 i0 = clamp(int2(floor(gridCoord)), int2(0, 0), int2(maxCellIdx, maxCellIdx));
            float2 f = saturate(gridCoord - float2(i0));

            // Exact gen_terrain_patch triangle-diagonal interpolation:
            // tri 0 = (i00, i01, i10) for u + v <= 1; tri 1 = (i10, i01, i11) otherwise.
            // Decode unit normal and scalar wetness per corner BEFORE triangle interpolation
            // so creek-bed wetness never skews shoreline normals or cancels across opposing banks.
            float4 t00 = gTerrainField.Load(int3(i0.x,      i0.y,      0));
            float4 t10 = gTerrainField.Load(int3(i0.x + 1,  i0.y,      0));
            float4 t01 = gTerrainField.Load(int3(i0.x,      i0.y + 1,  0));
            float4 t11 = gTerrainField.Load(int3(i0.x + 1,  i0.y + 1,  0));

            float3 n00, n10, n01, n11;
            float w00, w10, w01, w11;
            decodeTerrainSample(t00, n00, w00);
            decodeTerrainSample(t10, n10, w10);
            decodeTerrainSample(t01, n01, w01);
            decodeTerrainSample(t11, n11, w11);

            float terrainY;
            float3 rawN;
            float wetness;
            if (f.x + f.y <= 1.0) {
                float b0 = 1.0 - f.x - f.y;
                float b1 = f.x;
                float b2 = f.y;
                terrainY = b0 * t00.r + b1 * t10.r + b2 * t01.r;
                rawN = b0 * n00 + b1 * n10 + b2 * n01;
                wetness = b0 * w00 + b1 * w10 + b2 * w01;
            } else {
                float b0 = f.x + f.y - 1.0;
                float b1 = 1.0 - f.x;
                float b2 = 1.0 - f.y;
                terrainY = b0 * t11.r + b1 * t01.r + b2 * t10.r;
                rawN = b0 * n11 + b1 * n01 + b2 * n10;
                wetness = b0 * w11 + b1 * w01 + b2 * w10;
            }

            float rawNLenSq = dot(rawN, rawN);
            float3 terrainN = (rawNLenSq > 1e-8)
                ? (rawN * rsqrt(max(rawNLenSq, 1e-8)))
                : float3(0.0, 1.0, 0.0);
            wetness = saturate(wetness);

            if (terrainN.y >= 0.79 && wetness <= 0.68) {
                float rSpecies = hashToUnitFloat(h3);
                // Species weights: 40% grass, 25% pine needles, 15% clover-moss, 10% twigs, 10% pebbles.
                uint speciesIdx = (rSpecies < 0.40) ? 0u
                    : ((rSpecies < 0.65) ? 1u
                    : ((rSpecies < 0.80) ? 2u
                    : ((rSpecies < 0.90) ? 3u : 4u)));

                bool wetReject = (wetness > 0.28 && (speciesIdx == 1u || speciesIdx == 3u))
                    || (wetness > 0.50 && speciesIdx == 0u);

                uint4 sp = gSpecies[speciesIdx];
                float scale = lerp(0.75, 1.30, hashToUnitFloat(h4));
                float cullRadius = 0.65 * scale;
                float3 worldPos = float3(xz.x, terrainY, xz.y);

                if (!wetReject && sp.z > 0u && frustumContainsSphere(worldPos, cullRadius)) {
                    float yaw = hashToUnitFloat(h5) * 6.2831853;
                    float4 qYaw = float4(0.0, sin(yaw * 0.5), 0.0, cos(yaw * 0.5));
                    // Align partially with terrain slope (more upright for grass, flush for litter/pebbles).
                    float slopeAlign = (speciesIdx == 0u) ? 0.35 : 0.85;
                    float3 rawAlignedUp = lerp(float3(0.0, 1.0, 0.0), terrainN, slopeAlign);
                    float alignedUpLenSq = dot(rawAlignedUp, rawAlignedUp);
                    float3 alignedUp = (alignedUpLenSq > 1e-8)
                        ? (rawAlignedUp * rsqrt(max(alignedUpLenSq, 1e-8)))
                        : float3(0.0, 1.0, 0.0);
                    float4 qTilt = quatFromUpToNormal(alignedUp);
                    float4 q = quatMul(qTilt, qYaw);
                    uint2 packedRot = packQuatSnorm16(q);

                    inst.posX = worldPos.x;
                    inst.posY = worldPos.y;
                    inst.posZ = worldPos.z;
                    inst.assetId = sp.x;
                    inst.rotXY = packedRot.x;
                    inst.rotZW = packedRot.y;
                    inst.materialId = sp.w;
                    inst.flags = 0u;
                    inst.scaleX = scale;
                    inst.scaleY = scale;
                    inst.scaleZ = scale;
                    inst.variationSeed = h0;
                    clusterIdx = sp.y;
                    survived = true;
                }
            }
        }
    }

    // Portable subgroup/wave compaction with strict capacity clamping
    // (works identically on Metal 3 32-wide & AMD/NVIDIA 32/64-wide).
    // gCounters[1] is the raw monotonic allocator; gCounters[0] is strictly clamped to maxEmit.
    uint remInst = (uScatter.capacity > uScatter.instanceBase) ? (uScatter.capacity - uScatter.instanceBase) : 0u;
    uint remWork = (uScatter.capacity > uScatter.workBase) ? (uScatter.capacity - uScatter.workBase) : 0u;
    uint maxEmit = min(remInst, remWork);

    uint survivedFlag = survived ? 1u : 0u;
    uint laneOffset = WavePrefixSum(survivedFlag);
    uint waveCount = WaveActiveSum(survivedFlag);
    bool isFirst = WaveIsFirstLane();
    uint baseIdx = 0u;
    if (isFirst && waveCount > 0u) {
        InterlockedAdd(gCounters[1], waveCount, baseIdx);
    }
    baseIdx = WaveReadLaneFirst(baseIdx);
    if (isFirst && waveCount > 0u && baseIdx < maxEmit) {
        uint boundedCount = min(baseIdx + waveCount, maxEmit);
        InterlockedMax(gCounters[0], boundedCount);
        InterlockedMax(gCullDispatchArgs[0].x, (uScatter.workBase + boundedCount + 63u) / 64u);
    }

    if (survived && baseIdx < maxEmit && laneOffset < (maxEmit - baseIdx)) {
        uint emittedOffset = baseIdx + laneOffset;
        if (emittedOffset < maxEmit) {
            uint instIdx = uScatter.instanceBase + emittedOffset;
            uint workIdx = uScatter.workBase + emittedOffset;
            gInstancesOut[instIdx] = inst;
            CullWorkItem wi;
            wi.instanceIndex = instIdx;
            wi.clusterIndex = clusterIdx;
            gWorkOut[workIdx] = wi;
        }
    }
}
