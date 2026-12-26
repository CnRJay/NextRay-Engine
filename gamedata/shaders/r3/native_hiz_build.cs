#include "native_common.hlsli"

#ifndef USE_DX12_BINDLESS
#ifdef USE_MSAA
Texture2DMS<float4> g_Position      : register(t0);
Texture2DMS<float4> g_MotionVectors : register(t1);
#else
Texture2D<float4>   g_Position      : register(t0);
Texture2D<float4>   g_MotionVectors : register(t1);
#endif

RWTexture2D<float2> g_HiZMip0 : register(u0);
RWTexture2D<float2> g_HiZMip1 : register(u1);
RWTexture2D<float2> g_HiZMip2 : register(u2);
RWTexture2D<float2> g_HiZMip3 : register(u3);
RWTexture2D<float2> g_HiZMip4 : register(u4);
#endif

#ifdef USE_DX12_DXIL
// Mip 0 -> Mip 1 reduces in-register via SM 6.6 2D quad intrinsics, shrinking LDS 4x (8x8 vs 16x16)
groupshared float2 s_tile[8][8];
#else
groupshared float2 s_tile[16][16];
#endif

float2 CombineMinMax(float2 a, float2 b, float2 c, float2 d)
{
    float mn = min(min(a.x, b.x), min(c.x, d.x));
    float mx = max(max(a.y, b.y), max(c.y, d.y));
    return float2(mn, mx);
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchID : SV_DispatchThreadID, uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
#ifdef USE_DX12_BINDLESS
    Texture2D<float4>   g_Position      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture2D<float4>   g_MotionVectors = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture2D<float2> g_HiZMip0       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWTexture2D<float2> g_HiZMip1       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    RWTexture2D<float2> g_HiZMip2       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    RWTexture2D<float2> g_HiZMip3       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    RWTexture2D<float2> g_HiZMip4       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
#endif

    uint2 srcDims = uint2(vScreenParams.xy);
    uint2 clampedPix = min(dispatchID.xy, srcDims - 1u);

#ifdef USE_MSAA
    float rawZ = g_Position.Load(int2(clampedPix), 0).z;
    float mvz  = g_MotionVectors.Load(int2(clampedPix), 0).b;
#else
    float rawZ = g_Position.Load(int3(clampedPix, 0)).z;
    float mvz  = g_MotionVectors.Load(int3(clampedPix, 0)).b;
#endif

    // Map sky (<= 0.001), HUD weapons/hands, and non-finite values to far sentinel inside FP16 range
    // so HUD viewmodels never pollute world Hi-Z mips or cast dark AO/shadow halos onto nearby walls/ground.
    bool isHud = IsAtmosHudTag(mvz);
    float z = (isHud || rawZ <= 0.001f || isnan(rawZ) || isinf(rawZ)) ? HIZ_SKY_DEPTH : min(rawZ, HIZ_SKY_DEPTH);
    float2 mm = float2(z, z);

    if (all(dispatchID.xy < srcDims))
        g_HiZMip0[dispatchID.xy] = mm;

#ifdef USE_DX12_DXIL
    // Mip 1 (8x8 per threadgroup): SM 6.6 2D compute guarantees 2x2 quad alignment for even (16x16) groups.
    // All 4 lanes of every quad execute scalar QuadReadAcross* on z before the lane-0 store (3 quad ops total),
    // eliminating 1 full barrier and 75% of LDS footprint/writes.
    float zX = QuadReadAcrossX(z);
    float zY = QuadReadAcrossY(z);
    float zD = QuadReadAcrossDiagonal(z);
    float2 mip1Val = float2(min(min(z, zX), min(zY, zD)), max(max(z, zX), max(zY, zD)));

    if ((localID.x & 1u) == 0u && (localID.y & 1u) == 0u)
    {
        uint2 q = localID.xy >> 1u;
        s_tile[q.y][q.x] = mip1Val;

        uint2 mip1Dims = max(srcDims >> 1u, uint2(1u, 1u));
        uint2 mip1Pos = dispatchID.xy >> 1u;
        if (all(mip1Pos < mip1Dims))
            g_HiZMip1[mip1Pos] = mip1Val;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 2 (4x4 per threadgroup)
    if ((localID.x & 3u) == 0u && (localID.y & 3u) == 0u)
    {
        uint2 q = localID.xy >> 1u;
        float2 v = CombineMinMax(
            s_tile[q.y][q.x],
            s_tile[q.y][q.x + 1u],
            s_tile[q.y + 1u][q.x],
            s_tile[q.y + 1u][q.x + 1u]);
        s_tile[q.y][q.x] = v;

        uint2 mip2Dims = max(srcDims >> 2u, uint2(1u, 1u));
        uint2 mip2Pos = dispatchID.xy >> 2u;
        if (all(mip2Pos < mip2Dims))
            g_HiZMip2[mip2Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 3 (2x2 per threadgroup)
    if ((localID.x & 7u) == 0u && (localID.y & 7u) == 0u)
    {
        uint2 q = localID.xy >> 1u;
        float2 v = CombineMinMax(
            s_tile[q.y][q.x],
            s_tile[q.y][q.x + 2u],
            s_tile[q.y + 2u][q.x],
            s_tile[q.y + 2u][q.x + 2u]);
        s_tile[q.y][q.x] = v;

        uint2 mip3Dims = max(srcDims >> 3u, uint2(1u, 1u));
        uint2 mip3Pos = dispatchID.xy >> 3u;
        if (all(mip3Pos < mip3Dims))
            g_HiZMip3[mip3Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 4 (1x1 per threadgroup)
    if (localID.x == 0u && localID.y == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[0][0],
            s_tile[0][4],
            s_tile[4][0],
            s_tile[4][4]);

        uint2 mip4Dims = max(srcDims >> 4u, uint2(1u, 1u));
        if (all(groupID.xy < mip4Dims))
            g_HiZMip4[groupID.xy] = v;
    }
#else
    s_tile[localID.y][localID.x] = mm;
    GroupMemoryBarrierWithGroupSync();

    // Mip 1 (8x8 per threadgroup)
    if ((localID.x & 1u) == 0u && (localID.y & 1u) == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[localID.y][localID.x],
            s_tile[localID.y][localID.x + 1u],
            s_tile[localID.y + 1u][localID.x],
            s_tile[localID.y + 1u][localID.x + 1u]);
        s_tile[localID.y][localID.x] = v;

        uint2 mip1Dims = max(srcDims >> 1u, uint2(1u, 1u));
        uint2 mip1Pos = dispatchID.xy >> 1u;
        if (all(mip1Pos < mip1Dims))
            g_HiZMip1[mip1Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 2 (4x4 per threadgroup)
    if ((localID.x & 3u) == 0u && (localID.y & 3u) == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[localID.y][localID.x],
            s_tile[localID.y][localID.x + 2u],
            s_tile[localID.y + 2u][localID.x],
            s_tile[localID.y + 2u][localID.x + 2u]);
        s_tile[localID.y][localID.x] = v;

        uint2 mip2Dims = max(srcDims >> 2u, uint2(1u, 1u));
        uint2 mip2Pos = dispatchID.xy >> 2u;
        if (all(mip2Pos < mip2Dims))
            g_HiZMip2[mip2Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 3 (2x2 per threadgroup)
    if ((localID.x & 7u) == 0u && (localID.y & 7u) == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[localID.y][localID.x],
            s_tile[localID.y][localID.x + 4u],
            s_tile[localID.y + 4u][localID.x],
            s_tile[localID.y + 4u][localID.x + 4u]);
        s_tile[localID.y][localID.x] = v;

        uint2 mip3Dims = max(srcDims >> 3u, uint2(1u, 1u));
        uint2 mip3Pos = dispatchID.xy >> 3u;
        if (all(mip3Pos < mip3Dims))
            g_HiZMip3[mip3Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 4 (1x1 per threadgroup)
    if (localID.x == 0u && localID.y == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[0][0],
            s_tile[0][8],
            s_tile[8][0],
            s_tile[8][8]);

        uint2 mip4Dims = max(srcDims >> 4u, uint2(1u, 1u));
        if (all(groupID.xy < mip4Dims))
            g_HiZMip4[groupID.xy] = v;
    }
#endif
}

#ifdef USE_DX12_BINDLESS
// ----------------------------------------------------------------------------
// Two-Phase Z-Prepass Hi-Z Build directly from Hardware Depth Buffer (DSV SRV)
// Converts hardware depth d in [0, 1] -> linear positive viewZ via X-Ray mProj
// (d = mProj._33 + mProj._43 / viewZ  =>  viewZ = mProj._43 / (d - mProj._33))
// and writes Mip 0 + Mips 1..4 in one pass with HIZ_SKY_DEPTH for cleared sky.
// ----------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void CSBuildFromDsv(uint3 dispatchID : SV_DispatchThreadID, uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    Texture2D<float>    g_DepthDsv = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWTexture2D<float2> g_HiZMip0  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture2D<float2> g_HiZMip1  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWTexture2D<float2> g_HiZMip2  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    RWTexture2D<float2> g_HiZMip3  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    RWTexture2D<float2> g_HiZMip4  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];

    uint2 srcDims = uint2(vScreenParams.xy);
    uint2 clampedPix = min(dispatchID.xy, srcDims - 1u);

    float d = g_DepthDsv.Load(int3(clampedPix, 0));
    float denom = d - mProj._33;
    float rawZ = (d >= (1.0f - 1e-6f) || abs(denom) < 1e-7f) ? HIZ_SKY_DEPTH : (mProj._43 / denom);
    float z = (rawZ <= 0.001f || isnan(rawZ) || isinf(rawZ)) ? HIZ_SKY_DEPTH : min(rawZ, HIZ_SKY_DEPTH);
    float2 mm = float2(z, z);

    if (all(dispatchID.xy < srcDims))
        g_HiZMip0[dispatchID.xy] = mm;

#ifdef USE_DX12_DXIL
    float zX = QuadReadAcrossX(z);
    float zY = QuadReadAcrossY(z);
    float zD = QuadReadAcrossDiagonal(z);
    float2 mip1Val = float2(min(min(z, zX), min(zY, zD)), max(max(z, zX), max(zY, zD)));

    if ((localID.x & 1u) == 0u && (localID.y & 1u) == 0u)
    {
        uint2 q = localID.xy >> 1u;
        s_tile[q.y][q.x] = mip1Val;

        uint2 mip1Dims = max(srcDims >> 1u, uint2(1u, 1u));
        uint2 mip1Pos = dispatchID.xy >> 1u;
        if (all(mip1Pos < mip1Dims))
            g_HiZMip1[mip1Pos] = mip1Val;
    }
    GroupMemoryBarrierWithGroupSync();

    if ((localID.x & 3u) == 0u && (localID.y & 3u) == 0u)
    {
        uint2 q = localID.xy >> 1u;
        float2 v = CombineMinMax(
            s_tile[q.y][q.x],
            s_tile[q.y][q.x + 1u],
            s_tile[q.y + 1u][q.x],
            s_tile[q.y + 1u][q.x + 1u]);
        s_tile[q.y][q.x] = v;

        uint2 mip2Dims = max(srcDims >> 2u, uint2(1u, 1u));
        uint2 mip2Pos = dispatchID.xy >> 2u;
        if (all(mip2Pos < mip2Dims))
            g_HiZMip2[mip2Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if ((localID.x & 7u) == 0u && (localID.y & 7u) == 0u)
    {
        uint2 q = localID.xy >> 1u;
        float2 v = CombineMinMax(
            s_tile[q.y][q.x],
            s_tile[q.y][q.x + 2u],
            s_tile[q.y + 2u][q.x],
            s_tile[q.y + 2u][q.x + 2u]);
        s_tile[q.y][q.x] = v;

        uint2 mip3Dims = max(srcDims >> 3u, uint2(1u, 1u));
        uint2 mip3Pos = dispatchID.xy >> 3u;
        if (all(mip3Pos < mip3Dims))
            g_HiZMip3[mip3Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if (localID.x == 0u && localID.y == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[0][0],
            s_tile[0][4],
            s_tile[4][0],
            s_tile[4][4]);

        uint2 mip4Dims = max(srcDims >> 4u, uint2(1u, 1u));
        if (all(groupID.xy < mip4Dims))
            g_HiZMip4[groupID.xy] = v;
    }
#else
    s_tile[localID.y][localID.x] = mm;
    GroupMemoryBarrierWithGroupSync();

    if ((localID.x & 1u) == 0u && (localID.y & 1u) == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[localID.y][localID.x],
            s_tile[localID.y][localID.x + 1u],
            s_tile[localID.y + 1u][localID.x],
            s_tile[localID.y + 1u][localID.x + 1u]);
        s_tile[localID.y][localID.x] = v;

        uint2 mip1Dims = max(srcDims >> 1u, uint2(1u, 1u));
        uint2 mip1Pos = dispatchID.xy >> 1u;
        if (all(mip1Pos < mip1Dims))
            g_HiZMip1[mip1Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if ((localID.x & 3u) == 0u && (localID.y & 3u) == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[localID.y][localID.x],
            s_tile[localID.y][localID.x + 2u],
            s_tile[localID.y + 2u][localID.x],
            s_tile[localID.y + 2u][localID.x + 2u]);
        s_tile[localID.y][localID.x] = v;

        uint2 mip2Dims = max(srcDims >> 2u, uint2(1u, 1u));
        uint2 mip2Pos = dispatchID.xy >> 2u;
        if (all(mip2Pos < mip2Dims))
            g_HiZMip2[mip2Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if ((localID.x & 7u) == 0u && (localID.y & 7u) == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[localID.y][localID.x],
            s_tile[localID.y][localID.x + 4u],
            s_tile[localID.y + 4u][localID.x],
            s_tile[localID.y + 4u][localID.x + 4u]);
        s_tile[localID.y][localID.x] = v;

        uint2 mip3Dims = max(srcDims >> 3u, uint2(1u, 1u));
        uint2 mip3Pos = dispatchID.xy >> 3u;
        if (all(mip3Pos < mip3Dims))
            g_HiZMip3[mip3Pos] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if (localID.x == 0u && localID.y == 0u)
    {
        float2 v = CombineMinMax(
            s_tile[0][0],
            s_tile[0][8],
            s_tile[8][0],
            s_tile[8][8]);

        uint2 mip4Dims = max(srcDims >> 4u, uint2(1u, 1u));
        if (all(groupID.xy < mip4Dims))
            g_HiZMip4[groupID.xy] = v;
    }
#endif
}
#endif
