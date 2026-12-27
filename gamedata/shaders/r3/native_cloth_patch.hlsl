// ============================================================================
// Opt-In Bone-Hull Cloth Vertex Patcher (SM 6.6 Bindless DXIL, RootSig B)
// ============================================================================
// Patches CPU/TBB-simulated PBD cloth vertices into:
//   1. Unified Compute Skinning split streams (CSPatchUnifiedCloth):
//      - SkinnedPos     (12 B/vert): Raster G-Buffer, Shadows, Forward & DXR BLAS
//      - SkinnedPosPrev (12 B/vert): Exact 1-frame cloth motion vectors (DLSS/FSR/TAA)
//      - SkinnedAttrs   (24 B/vert): Recomputed smooth cloth normal (packedN)
//      - Optional DxrVertexGPU mirror (32 B/vert) when DXR dynamic TLAS mirrors it
//   2. Legacy DXR skinning buffer (CSPatchLegacyDxrCloth):
//      - DxrVertexGPU   (32 B/vert) in m_dxrVertsBuf right before BLAS refit
//        when unified skinning is disabled or a mesh falls back to legacy DXR skin.

#include "native_dxr_common.hlsli"

static const uint CLOTH_KEEP_NORMAL = 0xFFFFFFFFu;

struct SkinnedAttrsGPU
{
    float2 uv;        // 0..7
    uint   packedN;   // 8..11  (Oct SNORM16x2)
    uint   packedT;   // 12..15 (Oct SNORM16x2)
    uint   packedB;   // 16..19 (Oct SNORM16x2)
    uint   matId;     // 20..23
};

// 32-byte simulated cloth vertex patch (matches CR5ClothSim::SClothPatchVertexGPU)
struct ClothPatchVertexGPU
{
    float3 currPos;      // 0..11  model-space current simulated position
    uint   vertIdx;      // 12..15 mesh-local vertex index [0..g_meshVertCount-1]
    float3 prevPos;      // 16..27 model-space previous-frame simulated position
    uint   packedNormal; // 28..31 Oct SNORM16x2 simulated normal, or CLOTH_KEEP_NORMAL
};

cbuffer ClothPatchRootConstants : register(b0)
{
    uint g_patchSrvIdx;     // 0: StructuredBuffer<ClothPatchVertexGPU>
    uint g_dstPosUavIdx;    // 1: RWStructuredBuffer<float3> (m_skinnedPosBuf)
    uint g_dstPrevUavIdx;   // 2: RWStructuredBuffer<float3> (m_skinnedPosPrevBuf)
    uint g_dstAttrsUavIdx;  // 3: RWStructuredBuffer<SkinnedAttrsGPU> (m_skinnedAttrsBuf)
    uint g_dxrVertsUavIdx;  // 4: RWStructuredBuffer<DxrVertexGPU> (m_dxrVertsBuf) or DXR_INVALID_SRV
    uint g_patchFirst;      // 5: first entry in ClothPatchVertexGPU buffer
    uint g_patchCount;      // 6: number of cloth vertices to patch for this mesh
    uint g_uniFirstVert;    // 7: first vertex in unified split-stream pool
    uint g_meshVertCount;   // 8: total vertex count of the mesh (bounds check)
    uint g_dxrVertBase;     // 9: first vertex in m_dxrVertsBuf, or 0xFFFFFFFFu
    uint g_pad0;            // 10
    uint g_pad1;            // 11
    uint g_pad2;            // 12
    uint g_pad3;            // 13
    uint g_pad4;            // 14
    uint g_pad5;            // 15
};

[numthreads(64, 1, 1)]
void CSPatchUnifiedCloth(uint id : SV_DispatchThreadID)
{
    if (id >= g_patchCount || g_patchSrvIdx == DXR_INVALID_SRV)
        return;

    StructuredBuffer<ClothPatchVertexGPU> patchBuf = ResourceDescriptorHeap[g_patchSrvIdx];
    ClothPatchVertexGPU pv = patchBuf[g_patchFirst + id];

    if (pv.vertIdx >= g_meshVertCount)
        return;

    uint dstIdx = g_uniFirstVert + pv.vertIdx;

    if (g_dstPosUavIdx != DXR_INVALID_SRV)
    {
        RWStructuredBuffer<float3> dstPos = ResourceDescriptorHeap[g_dstPosUavIdx];
        dstPos[dstIdx] = pv.currPos;
    }

    if (g_dstPrevUavIdx != DXR_INVALID_SRV)
    {
        RWStructuredBuffer<float3> dstPrev = ResourceDescriptorHeap[g_dstPrevUavIdx];
        dstPrev[dstIdx] = pv.prevPos;
    }

    if (pv.packedNormal != CLOTH_KEEP_NORMAL && g_dstAttrsUavIdx != DXR_INVALID_SRV)
    {
        RWStructuredBuffer<SkinnedAttrsGPU> dstAttrs = ResourceDescriptorHeap[g_dstAttrsUavIdx];
        dstAttrs[dstIdx].packedN = pv.packedNormal;
    }

    if (g_dxrVertsUavIdx != DXR_INVALID_SRV && g_dxrVertBase != 0xFFFFFFFFu)
    {
        RWStructuredBuffer<DxrVertexGPU> dstDxr = ResourceDescriptorHeap[g_dxrVertsUavIdx];
        uint dxrIdx = g_dxrVertBase + pv.vertIdx;
        dstDxr[dxrIdx].pos = pv.currPos;
        if (pv.packedNormal != CLOTH_KEEP_NORMAL)
            dstDxr[dxrIdx].packedNormal = pv.packedNormal;
    }
}

[numthreads(64, 1, 1)]
void CSPatchLegacyDxrCloth(uint id : SV_DispatchThreadID)
{
    if (id >= g_patchCount ||
        g_patchSrvIdx == DXR_INVALID_SRV ||
        g_dxrVertsUavIdx == DXR_INVALID_SRV ||
        g_dxrVertBase == 0xFFFFFFFFu)
        return;

    StructuredBuffer<ClothPatchVertexGPU> patchBuf = ResourceDescriptorHeap[g_patchSrvIdx];
    ClothPatchVertexGPU pv = patchBuf[g_patchFirst + id];

    if (pv.vertIdx >= g_meshVertCount)
        return;

    RWStructuredBuffer<DxrVertexGPU> dstDxr = ResourceDescriptorHeap[g_dxrVertsUavIdx];
    uint dxrIdx = g_dxrVertBase + pv.vertIdx;
    dstDxr[dxrIdx].pos = pv.currPos;
    if (pv.packedNormal != CLOTH_KEEP_NORMAL)
        dstDxr[dxrIdx].packedNormal = pv.packedNormal;
}
