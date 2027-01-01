// ============================================================================
// Unified Compute Skinning (SM 6.6 Bindless DXIL)
// ============================================================================
// Skins each visible skeleton mesh ONCE per frame into tightly packed split
// streams shared directly by BOTH Raster IA and DXR 1.1 BLAS:
//   - SkinnedPos     (12 B/vert, float3): Raster IA Stream 0 + DXR BLAS VB
//   - SkinnedPosPrev (12 B/vert, float3): Raster IA Stream 2 (exact 1-frame MV)
//   - SkinnedAttrs   (24 B/vert):         Raster IA Stream 1 (UV + Oct N/T/B)
//   - Optional DxrVertexGPU mirror (32 B/vert) into m_dxrVertsBuf for DXR hit
//     surface shading (keeps all existing DXR hit shaders 100% untouched).
// Supports 1..256 bones via full 16-bit bone indices (eliminates u8 overflow).

#include "native_dxr_common.hlsli"

struct SkinnedSrcVertexGPU
{
    float3 pos;       // 0..11
    float2 uv;        // 12..19
    uint   packedN;   // 20..23 (Oct SNORM16x2)
    uint   packedT;   // 24..27 (Oct SNORM16x2)
    uint   packedB;   // 28..31 (Oct SNORM16x2)
    uint   boneIdx01; // 32..35 (lo16 = b0, hi16 = b1)
    uint   boneIdx23; // 36..39 (lo16 = b2, hi16 = b3)
    uint   weights;   // 40..43 (4 x UNORM8, last = 255 - sum)
    uint   matId;     // 44..47
};

struct SkinnedAttrsGPU
{
    float2 uv;        // 0..7
    uint   packedN;   // 8..11  (Oct SNORM16x2)
    uint   packedT;   // 12..15 (Oct SNORM16x2)
    uint   packedB;   // 16..19 (Oct SNORM16x2)
    uint   matId;     // 20..23
};

cbuffer UnifiedSkinRootConstants : register(b0)
{
    uint g_srcSrvIdx;      // 0: StructuredBuffer<SkinnedSrcVertexGPU> (or SkinnedPos SRV in CSPackUnifiedToDxr)
    uint g_dstPosUavIdx;   // 1: RWStructuredBuffer<float3> (or SkinnedAttrs SRV in CSPackUnifiedToDxr)
    uint g_dstPrevUavIdx;  // 2: RWStructuredBuffer<float3>
    uint g_dstAttrsUavIdx; // 3: RWStructuredBuffer<SkinnedAttrsGPU>
    uint g_dxrVertsUavIdx; // 4: RWStructuredBuffer<DxrVertexGPU> or DXR_INVALID_SRV
    uint g_srcFirst;       // 5: first vertex in source pool
    uint g_dstFirst;       // 6: first vertex in destination split-stream pool
    uint g_count;          // 7: vertex count
    uint g_dxrVertBase;    // 8: first vertex in m_dxrVertsBuf, or 0xFFFFFFFFu
    uint g_dxrMatId;       // 9: DXR material index
    uint g_flags;          // 10: bit0 = copyCurrToPrev (skip prev matrix blend)
    uint g_pad0;           // 11
    uint g_pad1;           // 12
    uint g_pad2;           // 13
    uint g_pad3;           // 14
    uint g_pad4;           // 15
};

cbuffer UnifiedSkinPaletteCurr : register(b1)
{
    row_major float3x4 g_bonesCurr[256];
};

cbuffer UnifiedSkinPalettePrev : register(b2)
{
    row_major float3x4 g_bonesPrev[256];
};

[numthreads(64, 1, 1)]
void CSUnifiedSkin(uint id : SV_DispatchThreadID)
{
    if (id >= g_count)
        return;

    StructuredBuffer<SkinnedSrcVertexGPU> src      = ResourceDescriptorHeap[g_srcSrvIdx];
    RWStructuredBuffer<float3>            dstPos   = ResourceDescriptorHeap[g_dstPosUavIdx];
    RWStructuredBuffer<float3>            dstPrev  = ResourceDescriptorHeap[g_dstPrevUavIdx];
    RWStructuredBuffer<SkinnedAttrsGPU>   dstAttrs = ResourceDescriptorHeap[g_dstAttrsUavIdx];

    SkinnedSrcVertexGPU v = src[g_srcFirst + id];

    uint b0 =  v.boneIdx01        & 0xFFFFu;
    uint b1 = (v.boneIdx01 >> 16) & 0xFFFFu;
    uint b2 =  v.boneIdx23        & 0xFFFFu;
    uint b3 = (v.boneIdx23 >> 16) & 0xFFFFu;

    float w0 = float( v.weights        & 255u) * (1.0f / 255.0f);
    float w1 = float((v.weights >> 8)  & 255u) * (1.0f / 255.0f);
    float w2 = float((v.weights >> 16) & 255u) * (1.0f / 255.0f);
    float w3 = float((v.weights >> 24) & 255u) * (1.0f / 255.0f);

    float3x4 mCurr = g_bonesCurr[b0] * w0;
    if (w1 > 0.0f) mCurr += g_bonesCurr[b1] * w1;
    if (w2 > 0.0f) mCurr += g_bonesCurr[b2] * w2;
    if (w3 > 0.0f) mCurr += g_bonesCurr[b3] * w3;

    float4 restPos = float4(v.pos, 1.0f);
    float3 posedPos = mul(mCurr, restPos);

    float3x3 mCurr3 = (float3x3)mCurr;
    float3 posedN = mul(mCurr3, DxrUnpackOctNormal(v.packedN));
    float3 posedT = mul(mCurr3, DxrUnpackOctNormal(v.packedT));
    float3 posedB = mul(mCurr3, DxrUnpackOctNormal(v.packedB));

    uint packedPosedN = DxrPackOctNormal(posedN);

    uint dstIdx = g_dstFirst + id;
    dstPos[dstIdx] = posedPos;

    SkinnedAttrsGPU attrs;
    attrs.uv      = v.uv;
    attrs.packedN = packedPosedN;
    attrs.packedT = DxrPackOctNormal(posedT);
    attrs.packedB = DxrPackOctNormal(posedB);
    attrs.matId   = (g_dxrVertBase != 0xFFFFFFFFu) ? g_dxrMatId : v.matId;
    dstAttrs[dstIdx] = attrs;

    if ((g_flags & 1u) != 0u)
    {
        dstPrev[dstIdx] = posedPos;
    }
    else
    {
        float3x4 mPrev = g_bonesPrev[b0] * w0;
        if (w1 > 0.0f) mPrev += g_bonesPrev[b1] * w1;
        if (w2 > 0.0f) mPrev += g_bonesPrev[b2] * w2;
        if (w3 > 0.0f) mPrev += g_bonesPrev[b3] * w3;
        dstPrev[dstIdx] = mul(mPrev, restPos);
    }

    if (g_dxrVertsUavIdx != DXR_INVALID_SRV && g_dxrVertBase != 0xFFFFFFFFu)
    {
        RWStructuredBuffer<DxrVertexGPU> dstDxr = ResourceDescriptorHeap[g_dxrVertsUavIdx];
        DxrVertexGPU dv;
        dv.pos          = posedPos;
        dv.matId        = g_dxrMatId;
        dv.uv           = v.uv;
        dv.packedNormal = packedPosedN;
        dv.pad          = 0u;
        dstDxr[g_dxrVertBase + id] = dv;
    }
}

// Fast zero-skinning pack from unified split streams -> m_dxrVertsBuf
// (used only on frame 0 when a brand-new DXR dynamic skin attaches to an already-skinned mesh).
[numthreads(64, 1, 1)]
void CSPackUnifiedToDxr(uint id : SV_DispatchThreadID)
{
    if (id >= g_count || g_dxrVertsUavIdx == DXR_INVALID_SRV || g_dxrVertBase == 0xFFFFFFFFu)
        return;

    StructuredBuffer<float3>          srcPos   = ResourceDescriptorHeap[g_srcSrvIdx];
    StructuredBuffer<SkinnedAttrsGPU> srcAttrs = ResourceDescriptorHeap[g_dstPosUavIdx];
    RWStructuredBuffer<DxrVertexGPU>  dstDxr   = ResourceDescriptorHeap[g_dxrVertsUavIdx];

    uint idx = g_srcFirst + id;
    SkinnedAttrsGPU a = srcAttrs[idx];

    DxrVertexGPU dv;
    dv.pos          = srcPos[idx];
    dv.matId        = g_dxrMatId;
    dv.uv           = a.uv;
    dv.packedNormal = a.packedN;
    dv.pad          = 0u;
    dstDxr[g_dxrVertBase + id] = dv;
}
