import abi;

// Sparse 4x4x4 volumetric foliage brick raymarcher (mid-distance LOD replacing billboards)
// with opaque Reverse-Z depth occlusion and early transmittance termination.

struct VoxelAttrGpu {
    uint albedoExtinction; // RGBA8 (RGB albedo, A extinction)
    uint packedNormal;     // SNORM8x3
};

struct VoxelPassUniforms {
    column_major float4x4 invViewProj;
    float4 cameraPos;
    float4 sunDir;
    uint screenWidth;
    uint screenHeight;
    uint brickCount;
    uint pad0;
};

[[vk::binding(0, 0)]] ConstantBuffer<VoxelPassUniforms> uVox;
[[vk::binding(1, 0)]] StructuredBuffer<VoxelBrickHeader> gBricks;
[[vk::binding(2, 0)]] StructuredBuffer<VoxelAttrGpu> gVoxelAttrs;
[[vk::binding(3, 0)]] Texture2D<float> gDepth;
[[vk::binding(4, 0)]] [format("rgba8")] RWTexture2D<float4> gOutColor;

float2 intersectRayAabb(float3 ro, float3 invDir, float3 bmin, float3 bmax) {
    float3 t0 = (bmin - ro) * invDir;
    float3 t1 = (bmax - ro) * invDir;
    float3 tmin = min(t0, t1);
    float3 tmax = max(t0, t1);
    float enterT = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    float exitT = min(min(tmax.x, tmax.y), tmax.z);
    return float2(enterT, exitT);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void voxRaymarchMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uVox.screenWidth || tid.y >= uVox.screenHeight) {
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(uVox.screenWidth), float(uVox.screenHeight));
    // Reconstruct ray using Reverse-Z near plane (z = 0.5) so infinite-far never divides by zero.
    float4 ndcMid = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    float4 worldMid = mul(uVox.invViewProj, ndcMid);
    float3 ro = uVox.cameraPos.xyz;
    float3 rd = normalize(worldMid.xyz / max(abs(worldMid.w), 1e-6) - ro);
    float3 safeRd = select(abs(rd) > 1e-6, rd, select(rd < 0.0, float3(-1e-6), float3(1e-6)));
    float3 invRd = 1.0 / safeRd;

    // Respect opaque geometry depth in Reverse-Z (depth > 0 means an opaque surface was hit).
    float opaqueDepth = gDepth.Load(int3(tid.xy, 0));
    float maxRayT = 1e6;
    if (opaqueDepth > 1e-6) {
        float4 ndcHit = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, opaqueDepth, 1.0);
        float4 worldHit = mul(uVox.invViewProj, ndcHit);
        if (abs(worldHit.w) > 1e-6) {
            maxRayT = length(worldHit.xyz / worldHit.w - ro);
        }
    }

    float4 accum = float4(0.0, 0.0, 0.0, 1.0); // rgb radiance, a transmittance
    float sunLenSq = dot(uVox.sunDir.xyz, uVox.sunDir.xyz);
    float3 sunDir = (sunLenSq > 1e-10)
        ? (uVox.sunDir.xyz * rsqrt(sunLenSq))
        : float3(0.0, 1.0, 0.0);

    for (uint b = 0u; b < uVox.brickCount; ++b) {
        if (accum.a < 0.02) {
            break;
        }
        VoxelBrickHeader brick = gBricks[b];
        float3 bmin = float3(brick.originX, brick.originY, brick.originZ);
        float3 bmax = bmin + float3(brick.voxelSize * 4.0);
        float2 hit = intersectRayAabb(ro, invRd, bmin, bmax);
        float exitT = min(hit.y, maxRayT);
        if (hit.x >= exitT) {
            continue;
        }

        float stepSize = brick.voxelSize * 0.65;
        float t = hit.x + 1e-4;
        [unroll]
        for (int s = 0; s < 12; ++s) {
            if (t >= exitT || accum.a < 0.02) {
                break;
            }
            float3 pos = ro + rd * t;
            uint3 cell = uint3(clamp(floor((pos - bmin) / brick.voxelSize), 0.0, 3.0));
            uint bit = voxelBitIndex(cell.x, cell.y, cell.z);
            if (voxelIsOccupied(brick, bit)) {
                uint attrIdx = voxelAttrIndex(brick, bit);
                VoxelAttrGpu attr = gVoxelAttrs[attrIdx];
                // unpackTintAO linearizes IEC sRGB8 albedo while keeping extinction linear.
                float4 col = unpackTintAO(attr.albedoExtinction);
                float3 n = decodeNormalSnorm8x3(attr.packedNormal);
                float ndlRaw = dot(n, sunDir);
                float ndl = saturate(ndlRaw);
                float back = 0.38 * saturate(-ndlRaw);
                float3 sunLight = float3(2.4, 2.25, 1.95) * (ndl + back);
                float skyFactor = saturate(n.y * 0.5 + 0.5);
                float3 hemi = lerp(float3(0.05, 0.09, 0.03), float3(0.24, 0.36, 0.54), skyFactor);
                float3 lit = col.rgb * (sunLight + hemi);
                float alpha = col.a * 0.55;
                accum.rgb += accum.a * lit * alpha;
                accum.a *= (1.0 - alpha);
            }
            t += stepSize;
        }
    }

    // Composite premultiplied linear HDR voxel radiance over linear HDR background.
    // Final AgX tonemapping + sRGB encoding belongs to the output pass.
    float4 prev = gOutColor[tid.xy];
    gOutColor[tid.xy] = float4(accum.rgb + prev.rgb * accum.a, 1.0);
}
