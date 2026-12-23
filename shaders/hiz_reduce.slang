// Reverse-Z Hi-Z pyramid generator (min reduction: smaller Z = farther depth).
// Handles odd source dimensions conservatively with a 3rd texel tap on odd edges.

struct HiZUniforms {
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
};

[[vk::binding(0, 0)]] ConstantBuffer<HiZUniforms> uHiZ;
[[vk::binding(1, 0)]] Texture2D<float> gSrcDepth;
[[vk::binding(2, 0)]] [format("r32f")] RWTexture2D<float> gDstDepth;

[shader("compute")]
[numthreads(8, 8, 1)]
void hizReduceMinMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uHiZ.dstWidth || tid.y >= uHiZ.dstHeight) {
        return;
    }

    uint2 base = tid.xy * 2u;
    uint2 maxCoord = uint2(uHiZ.srcWidth - 1u, uHiZ.srcHeight - 1u);

    float d00 = gSrcDepth.Load(int3(min(base + uint2(0, 0), maxCoord), 0));
    float d10 = gSrcDepth.Load(int3(min(base + uint2(1, 0), maxCoord), 0));
    float d01 = gSrcDepth.Load(int3(min(base + uint2(0, 1), maxCoord), 0));
    float d11 = gSrcDepth.Load(int3(min(base + uint2(1, 1), maxCoord), 0));

    float d = min(min(d00, d10), min(d01, d11));

    // Conservative extra taps when source mip dimension is odd.
    bool oddX = (uHiZ.srcWidth & 1u) != 0u && (tid.x + 1u == uHiZ.dstWidth);
    bool oddY = (uHiZ.srcHeight & 1u) != 0u && (tid.y + 1u == uHiZ.dstHeight);
    if (oddX) {
        float d20 = gSrcDepth.Load(int3(min(base + uint2(2, 0), maxCoord), 0));
        float d21 = gSrcDepth.Load(int3(min(base + uint2(2, 1), maxCoord), 0));
        d = min(d, min(d20, d21));
    }
    if (oddY) {
        float d02 = gSrcDepth.Load(int3(min(base + uint2(0, 2), maxCoord), 0));
        float d12 = gSrcDepth.Load(int3(min(base + uint2(1, 2), maxCoord), 0));
        d = min(d, min(d02, d12));
    }
    if (oddX && oddY) {
        float d22 = gSrcDepth.Load(int3(min(base + uint2(2, 2), maxCoord), 0));
        d = min(d, d22);
    }

    gDstDepth[tid.xy] = d;
}
