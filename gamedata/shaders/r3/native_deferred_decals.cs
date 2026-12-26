// ============================================================================
// Native DX12 Compute Deferred Static Decals (SM 6.6 DXIL Bindless)
//   - 16x16 tiled depth-bounds culling in LDS -> deterministic chronological
//     layering (oldest -> newest)
//   - In-place typed UAV RMW on rt_Color (preserves gloss in .a and Atmos
//     2-bit-per-channel PBR material code in .rgb LSBs)
//   - Supports bullet/scorch (multiplicative 2x), SSS/vanilla blood (smooth
//     alpha), and Atmos 2.69 dither-cutout blood
// ============================================================================

#define NATIVE_CUSTOM_FRAME_CB

cbuffer SDeferredDecalFrameCB : register(b1)
{
    row_major float4x4 mView;
    row_major float4x4 mInvView;
    float4 vProjParams;     // x = P00, y = P11, z = P20, w = P21
    float4 vScreenParams;   // x = W, y = H, z = 1/W, w = 1/H
};

cbuffer SDeferredDecalPassCB : register(b2)
{
    uint  decalCount;
    float timeNow;
    uint  isSVP;
    uint  isAtmosPbr;
    float bloodScale;
    float bloodAlphaScale;
    float maxRange;
    uint  pad;
};

#include "native_common.hlsli"

struct SDecalGPU
{
    float3 posWorld;
    float  radius;
    float3 normalWorld;
    float  depthExtent;
    float3 tangentWorld;
    uint   texSrvIndex;
    float  timeStart;
    float  timeEnd;
    uint   flags;
    float  fadeDistSqr;
};

static const uint DECAL_FLAG_BLOOD         = 1u;
static const uint DECAL_FLAG_DITHER_CUTOUT = 2u;
static const uint DECAL_FLAG_SKIP_FLORA    = 4u;
static const uint MAX_TILE_DECALS          = 128u;
static const uint INVALID_DESCRIPTOR       = 0xFFFFFFFFu;

groupshared uint s_tileMinZ;
groupshared uint s_tileMaxZ;
groupshared uint s_tileCount;
groupshared uint s_tileDecals[MAX_TILE_DECALS];

float AtmosPackLsb2(float c, uint bits)
{
    float x = saturate(c) * 255.0f;
    int lo = (((int)floor(x)) & ~3) | (int)(bits & 3u);
    if ((float)lo > x)
        lo -= 4;
    int k = ((x - (float)lo) * 0.25f > 0.5f) ? (lo + 4) : lo;
    if (k < 0)
        k += 4;
    if (k > 255)
        k -= 4;
    return (float)k / 255.0f;
}

float3 AtmosReencodeCode(float3 rgb, uint code)
{
    return float3(
        AtmosPackLsb2(rgb.r,  code        & 3u),
        AtmosPackLsb2(rgb.g, (code >> 2u) & 3u),
        AtmosPackLsb2(rgb.b, (code >> 4u) & 3u));
}

[numthreads(16, 16, 1)]
void main(
    uint3 dispatchId : SV_DispatchThreadID,
    uint3 groupId    : SV_GroupID,
    uint  groupIndex : SV_GroupIndex)
{
    if (groupIndex == 0u)
    {
        s_tileMinZ  = 0x7F7FFFFFu; // FLT_MAX as uint
        s_tileMaxZ  = 0u;
        s_tileCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint screenW = (uint)vScreenParams.x;
    uint screenH = (uint)vScreenParams.y;
    uint2 px = dispatchId.xy;
    bool inBounds = (px.x < screenW && px.y < screenH);

    uint rtPosSrvIdx  = NATIVE_BINDLESS_IDX(0);
    uint mvSrvIdx     = NATIVE_BINDLESS_IDX(1);
    uint decalSrvIdx  = NATIVE_BINDLESS_IDX(2);
    uint depthSrvIdx  = NATIVE_BINDLESS_IDX(3);
    uint rtColUavIdx  = NATIVE_BINDLESS_IDX(4);
    uint smpLinearIdx = NATIVE_BINDLESS_IDX(5);

    Texture2D<float4>           tPosition      = ResourceDescriptorHeap[rtPosSrvIdx];
    Texture2D<float4>           tMotionVectors = ResourceDescriptorHeap[mvSrvIdx];
    StructuredBuffer<SDecalGPU> tDecals        = ResourceDescriptorHeap[decalSrvIdx];
    RWTexture2D<float4>         u_Color        = ResourceDescriptorHeap[rtColUavIdx];
    SamplerState                s_LinearClamp  = SamplerDescriptorHeap[smpLinearIdx];

    float4 gpos = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float viewZ = 0.0f;
    float mtl = 0.0f;
    bool validPixel = false;

    if (inBounds)
    {
        gpos = tPosition.Load(int3(px, 0));
        viewZ = gpos.z;
        bool isSky = !(viewZ > 0.001f && viewZ < (HIZ_SKY_DEPTH - 1.0f));
        if (!isSky && viewZ <= maxRange)
        {
            float4 mv = tMotionVectors.Load(int3(px, 0));
            mtl = UnpackGBufMtl(gpos.w);

            bool isHud = IsAtmosHudTag(mv.b);
            if (!isHud && depthSrvIdx != INVALID_DESCRIPTOR)
            {
                Texture2D<float> tDepth = ResourceDescriptorHeap[depthSrvIdx];
                float hwDepth = tDepth.Load(int3(px, 0));
                if (hwDepth <= 0.02005f)
                    isHud = true;
            }

            bool isFlora = IsFloraMtl(mtl) || IsAtmosFloraTag(mv.b);
            if (!isHud && !isFlora)
            {
                validPixel = true;
                uint zBits = asuint(viewZ);
                InterlockedMin(s_tileMinZ, zBits);
                InterlockedMax(s_tileMaxZ, zBits);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Early out whole tile if no valid non-sky/non-HUD/non-flora pixels exist in range
    if (s_tileMinZ > s_tileMaxZ)
        return;

    float tileMinZ = asfloat(s_tileMinZ);
    float tileMaxZ = asfloat(s_tileMaxZ);

    float2 tilePxMin = float2(groupId.xy * 16u);
    float2 tilePxMax = min(tilePxMin + 16.0f, vScreenParams.xy);
    float2 uvMin = tilePxMin * vScreenParams.zw;
    float2 uvMax = tilePxMax * vScreenParams.zw;

    float3 p00n = ReconstructViewPos(float2(uvMin.x, uvMin.y), tileMinZ);
    float3 p10n = ReconstructViewPos(float2(uvMax.x, uvMin.y), tileMinZ);
    float3 p01n = ReconstructViewPos(float2(uvMin.x, uvMax.y), tileMinZ);
    float3 p11n = ReconstructViewPos(float2(uvMax.x, uvMax.y), tileMinZ);
    float3 p00f = ReconstructViewPos(float2(uvMin.x, uvMin.y), tileMaxZ);
    float3 p10f = ReconstructViewPos(float2(uvMax.x, uvMin.y), tileMaxZ);
    float3 p01f = ReconstructViewPos(float2(uvMin.x, uvMax.y), tileMaxZ);
    float3 p11f = ReconstructViewPos(float2(uvMax.x, uvMax.y), tileMaxZ);

    float3 aabbMin = min(min(min(p00n, p10n), min(p01n, p11n)), min(min(p00f, p10f), min(p01f, p11f)));
    float3 aabbMax = max(max(max(p00n, p10n), max(p01n, p11n)), max(max(p00f, p10f), max(p01f, p11f)));

    // Collaboratively cull decals newest -> oldest in 256-decal waves so the newest
    // decals deterministically claim tile slots first when a tile exceeds MAX_TILE_DECALS.
    uint numWaves = (decalCount + 255u) / 256u;
    for (uint wave = 0u; wave < numWaves; ++wave)
    {
        uint revOffset = wave * 256u + groupIndex;
        if (revOffset < decalCount)
        {
            uint i = (decalCount - 1u) - revOffset;
            SDecalGPU dec = tDecals[i];
            if (dec.texSrvIndex != INVALID_DESCRIPTOR)
            {
                float3 posView = mul(float4(dec.posWorld, 1.0f), mView).xyz;
                float boundR = sqrt(2.0f * dec.radius * dec.radius + dec.depthExtent * dec.depthExtent);
                float3 closest = clamp(posView, aabbMin, aabbMax);
                float3 diff = posView - closest;
                if (dot(diff, diff) <= boundR * boundR)
                {
                    uint slot;
                    InterlockedAdd(s_tileCount, 1u, slot);
                    if (slot < MAX_TILE_DECALS)
                        s_tileDecals[slot] = i;
                }
            }
        }
        if (numWaves > 1u)
        {
            GroupMemoryBarrierWithGroupSync();
            if (s_tileCount >= MAX_TILE_DECALS)
                break;
        }
    }

    if (numWaves <= 1u)
        GroupMemoryBarrierWithGroupSync();

    uint tileCount = min(s_tileCount, MAX_TILE_DECALS);
    if (tileCount == 0u)
        return;

    // Sort tile decal indices ascending so older decals always apply before newer decals
    if (tileCount > 1u)
    {
        uint sortN = 2u;
        while (sortN < tileCount)
            sortN <<= 1u;

        if (groupIndex >= tileCount && groupIndex < sortN)
            s_tileDecals[groupIndex] = INVALID_DESCRIPTOR;
        GroupMemoryBarrierWithGroupSync();

        for (uint k = 2u; k <= sortN; k <<= 1u)
        {
            for (uint j = k >> 1u; j > 0u; j >>= 1u)
            {
                if (groupIndex < sortN)
                {
                    uint ixj = groupIndex ^ j;
                    if (ixj > groupIndex)
                    {
                        uint a = s_tileDecals[groupIndex];
                        uint b = s_tileDecals[ixj];
                        bool ascending = ((groupIndex & k) == 0u);
                        if ((ascending && a > b) || (!ascending && a < b))
                        {
                            s_tileDecals[groupIndex] = b;
                            s_tileDecals[ixj] = a;
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }

    if (!validPixel)
        return;

    float2 uv = (float2(px) + 0.5f) * vScreenParams.zw;
    float3 posView = ReconstructViewPos(uv, viewZ);
    float3 posWorld = mul(float4(posView, 1.0f), mInvView).xyz;
    float3 normalView = UnpackGBufNormal(gpos.xy);
    float3 surfNormalWorld = normalize(mul(float4(normalView, 0.0f), mInvView).xyz);

    float4 dst = u_Color[px];
    float3 curRgb = dst.rgb;
    uint curCode = AtmosPbrCode(dst);
    bool modified = false;

    [loop]
    for (uint ti = 0u; ti < tileCount; ++ti)
    {
        uint decIdx = s_tileDecals[ti];
        if (decIdx >= decalCount)
            continue;

        SDecalGPU dec = tDecals[decIdx];
        if (dec.texSrvIndex == INVALID_DESCRIPTOR)
            continue;

        float r = dec.radius;
        if (r <= 1e-4f)
            continue;

        float3 d = posWorld - dec.posWorld;
        float3 N = dec.normalWorld;
        float3 T = dec.tangentWorld;
        float3 B = cross(N, T);

        float lx = dot(d, T);
        float ly = dot(d, B);
        float lz = dot(d, N);

        if (abs(lx) > r || abs(ly) > r || abs(lz) > dec.depthExtent)
            continue;

        float nDot = dot(surfNormalWorld, N);
        if (nDot < 0.25f)
            continue;

        float life = (dec.timeEnd < 0.0f) ? 0.0f : saturate((timeNow - dec.timeStart) / max(dec.timeEnd, 1e-4f));
        if (life >= 1.0f)
            continue;

        float nFade = smoothstep(0.25f, 0.55f, nDot);
        float zFade = 1.0f - smoothstep(dec.depthExtent * 0.65f, dec.depthExtent, abs(lz));
        float distFade = 1.0f - smoothstep(maxRange - 15.0f, maxRange, viewZ);

        float2 duv = float2(-lx, -ly) / (2.0f * r) + 0.5f;
        Texture2D<float4> decTex = ResourceDescriptorHeap[NonUniformResourceIndex(dec.texSrvIndex)];
        float4 tex = decTex.SampleLevel(s_LinearClamp, duv, 0.0f);

        bool isBlood = ((dec.flags & DECAL_FLAG_BLOOD) != 0u);
        if (!isBlood)
        {
            if (all(abs(tex.rgb - 0.5f) <= (3.0f / 255.0f)))
                continue;

            float w = nFade * zFade * distFade * (1.0f - life);
            if (w <= 1e-4f)
                continue;

            curRgb = saturate(curRgb * lerp(1.0f, tex.rgb * 2.0f, w));
            modified = true;
        }
        else
        {
            float a = saturate(tex.a * 1.7f - 0.7f) * bloodAlphaScale * (1.0f - life) * nFade * zFade * distFade;
            if (a <= (1.0f / 64.0f))
                continue;

            bool useDither = ((dec.flags & DECAL_FLAG_DITHER_CUTOUT) != 0u);
            if (useDither)
            {
                float dither = frac(52.9829189f * frac(dot(float2(px), float2(0.06711056f, 0.00583715f))));
                if (a > dither)
                {
                    curRgb = saturate(tex.rgb * bloodScale);
                    curCode = 0u;
                    modified = true;
                }
            }
            else
            {
                curRgb = lerp(curRgb, saturate(tex.rgb * bloodScale), a);
                if (a > 0.5f)
                    curCode = 0u;
                modified = true;
            }
        }
    }

    if (modified)
    {
        if (isAtmosPbr != 0u && IsAtmosPbrWorldOrHud(mtl, false))
            curRgb = AtmosReencodeCode(curRgb, curCode);

        u_Color[px] = float4(curRgb, dst.a);
    }
}
