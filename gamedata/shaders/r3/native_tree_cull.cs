// ============================================================================
// Native DX12 GPU-Driven Instanced Tree Compute Culler (Frustum + Hi-Z + LOD)
// ============================================================================
// Culls visible FTreeVisual instances in parallel, selects per-tree SWI LOD
// bucket matching CPU calcLOD(), compacts surviving tree IDs into a per-batch
// per-LOD contiguous slice, and emits D3D12 ExecuteIndirect arguments (20 B/slot).

struct TreeCullMeta
{
    float4 sphere;      // world-space xyz = center, w = radius
    uint   archetypeId; // archetype index
    uint   visualFlags; // bit0 = isPM, bits 1..3 = lodCount (1..4)
    float  lodScale;    // vis.sphere.R
    uint   pad;
};

struct TreeVisEntry
{
    uint  treeId;   // global index into g_TreeInstances / t_treeMeta
    uint  batchIdx; // index into t_batchMeta
    float ssa;      // pre-scaled screen-space area (includes svp_ssa on SVP)
    uint  pad;
};

struct TreeBatchSlotInit
{
    uint indexCount;
    uint startIndex;
    uint baseVertex;
    uint pad;
};

struct TreeBatchMeta
{
    uint  slotBase; // base index into u_indirectArgs (20 bytes per slot)
    uint  lodCount; // 1..4
    uint  pad0;
    uint  pad1;
    uint4 dstBase;  // per-LOD-bucket base offset into u_culledTreeIds
};

#ifndef NATIVE_BINDLESS_CB_DEFINED
#define NATIVE_BINDLESS_CB_DEFINED
#ifdef USE_DX12_BINDLESS
#define NATIVE_CB_FRAME register(b1)
#define NATIVE_CB_PASS  register(b2)
cbuffer NativeBindlessIndices : register(b0)
{
    uint4 g_Bindless[4];
};
#define NATIVE_BINDLESS_IDX(i) (g_Bindless[uint(i) >> 2u][uint(i) & 3u])
#else
#define NATIVE_CB_FRAME register(b0)
#define NATIVE_CB_PASS  register(b1)
#endif
#endif

cbuffer TreeCullCB : NATIVE_CB_FRAME
{
    row_major float4x4 mViewProj;
    row_major float4x4 mPrevView;
    row_major float4x4 mPrevViewProj;

    float4 vFrustumPlanes[6]; // xyz = inward unit normal, w = d
    float4 vCameraPos;        // xyz = eye pos, w = pad
    float4 vHiZParams;        // x = width, y = height, z = maxMip, w = hizEnabled (0/1)
    float4 vPrevProjScale;    // x = abs(prevProj._11), y = abs(prevProj._22), z = prevProj._31, w = prevProj._32
    float4 vLodParams;        // x = r_ssaGLOD_start, y = r_ssaGLOD_end, z = spherePadScale, w = spherePadMin
    uint4  vCounts;           // x = visTreeCount, y = totalSlotCount, z = flags (bit0 = isOrtho), w = batchCount
};

#ifndef USE_DX12_BINDLESS
StructuredBuffer<TreeCullMeta>      t_treeMeta      : register(t0);
StructuredBuffer<TreeVisEntry>      t_visTrees      : register(t1);
StructuredBuffer<TreeBatchSlotInit> t_slotInit      : register(t2);
StructuredBuffer<TreeBatchMeta>     t_batchMeta     : register(t3);
Texture2D<float2>                   t_prevHiZ       : register(t4);

RWStructuredBuffer<uint>            u_culledTreeIds : register(u0);
RWByteAddressBuffer                 u_indirectArgs  : register(u1);
#endif

// Entry 1: Initialize DrawIndexedInstancedIndirect arguments for each (batch, lodBucket) slot
// Bindless layout (srvCount=5, uavCount=2): rc[2]=t_slotInit, rc[6]=u_indirectArgs
[numthreads(64, 1, 1)]
void CSClearArgs(uint3 tid : SV_DispatchThreadID)
{
    uint slot = tid.x;
    if (slot >= vCounts.y)
        return;

#ifdef USE_DX12_BINDLESS
    StructuredBuffer<TreeBatchSlotInit> t_slotInit     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWByteAddressBuffer                 u_indirectArgs = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
#endif

    TreeBatchSlotInit s = t_slotInit[slot];
    uint byteOff = slot * 20u;
    u_indirectArgs.Store(byteOff + 0u,  s.indexCount);
    u_indirectArgs.Store(byteOff + 4u,  0u); // InstanceCount (atomically incremented by CSCullTrees)
    u_indirectArgs.Store(byteOff + 8u,  s.startIndex);
    u_indirectArgs.Store(byteOff + 12u, s.baseVertex);
    u_indirectArgs.Store(byteOff + 16u, 0u); // StartInstanceLocation
}

// Conservative previous-frame Hi-Z occlusion test (returns true if definitely occluded)
bool IsTreeOccludedByPrevHiZ(float3 sphereCenter, float radius)
{
    if (vHiZParams.w < 0.5f)
        return false;

#ifdef USE_DX12_BINDLESS
    Texture2D<float2> t_prevHiZ = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
#endif

    float4 prevView = mul(float4(sphereCenter, 1.0f), mPrevView);
    float zNear = prevView.z - radius;
    float closestZ = zNear - 0.75f;
    if (closestZ <= 0.45f)
        return false;

    float zFar = prevView.z + radius;
    float xMin = prevView.x - radius;
    float xMax = prevView.x + radius;
    float yMin = prevView.y - radius;
    float yMax = prevView.y + radius;

    float ndcMinX = vPrevProjScale.x * ((xMin < 0.0f) ? (xMin / zNear) : (xMin / zFar)) + vPrevProjScale.z;
    float ndcMaxX = vPrevProjScale.x * ((xMax > 0.0f) ? (xMax / zNear) : (xMax / zFar)) + vPrevProjScale.z;
    float ndcMinY = vPrevProjScale.y * ((yMin < 0.0f) ? (yMin / zNear) : (yMin / zFar)) + vPrevProjScale.w;
    float ndcMaxY = vPrevProjScale.y * ((yMax > 0.0f) ? (yMax / zNear) : (yMax / zFar)) + vPrevProjScale.w;

    float2 invHiZRes = 1.0f / max(vHiZParams.xy, float2(1.0f, 1.0f));
    float2 uvMin = float2(ndcMinX * 0.5f + 0.5f, 0.5f - ndcMaxY * 0.5f) - invHiZRes;
    float2 uvMax = float2(ndcMaxX * 0.5f + 0.5f, 0.5f - ndcMinY * 0.5f) + invHiZRes;

    // Conservative disocclusion rule: pass if touching or outside previous screen bounds
    if (uvMin.x < 0.002f || uvMin.y < 0.002f || uvMax.x > 0.998f || uvMax.y > 0.998f)
        return false;

    int2 fullDims = max(int2(vHiZParams.xy), int2(1, 1));
    int2 pixMin = clamp(int2(floor(uvMin * vHiZParams.xy)), int2(0, 0), fullDims - 1);
    int2 pixMax = clamp(int2(floor(uvMax * vHiZParams.xy)), int2(0, 0), fullDims - 1);

    float spanPx = float(max(pixMax.x - pixMin.x + 1, pixMax.y - pixMin.y + 1));
    int maxMip = int(vHiZParams.z);
    int mip = clamp(int(ceil(log2(max(spanPx, 1.0f)))), 0, maxMip);

    int2 mipDims = max(fullDims >> mip, int2(1, 1));
    int2 pMin = clamp(pixMin >> mip, int2(0, 0), mipDims - 1);
    int2 pMax = clamp(pixMax >> mip, int2(0, 0), mipDims - 1);

    if ((pMax.x - pMin.x > 1 || pMax.y - pMin.y > 1) && mip < maxMip)
    {
        mip += 1;
        mipDims = max(fullDims >> mip, int2(1, 1));
        pMin = clamp(pixMin >> mip, int2(0, 0), mipDims - 1);
        pMax = clamp(pixMax >> mip, int2(0, 0), mipDims - 1);
    }

    float maxOccluderZ = 0.0f;
    [loop]
    for (int py = pMin.y; py <= pMax.y; ++py)
    {
        [loop]
        for (int px = pMin.x; px <= pMax.x; ++px)
        {
            maxOccluderZ = max(maxOccluderZ, t_prevHiZ.Load(int3(px, py, mip)).y);
        }
    }

    return closestZ > maxOccluderZ;
}

#ifdef USE_DX12_DXIL
// Wave-coalesced per-slot atomic allocation (supports Wave32, Wave64, and Wave128)
uint WaveAllocTreeSlot(RWByteAddressBuffer indirectArgs, uint targetSlot)
{
    uint4 ballot = WaveMatch(targetSlot);
    uint lane = WaveGetLaneIndex();
    uint lowerMask = (1u << (lane & 31u)) - 1u;

    uint prefix = 0u;
    if (lane < 32u)
        prefix = countbits(ballot.x & lowerMask);
    else if (lane < 64u)
        prefix = countbits(ballot.x) + countbits(ballot.y & lowerMask);
    else if (lane < 96u)
        prefix = countbits(ballot.x) + countbits(ballot.y) + countbits(ballot.z & lowerMask);
    else
        prefix = countbits(ballot.x) + countbits(ballot.y) + countbits(ballot.z) + countbits(ballot.w & lowerMask);

    uint total = countbits(ballot.x) + countbits(ballot.y) + countbits(ballot.z) + countbits(ballot.w);
    uint leader = (ballot.x != 0u) ? firstbitlow(ballot.x)
                : ((ballot.y != 0u) ? (32u + firstbitlow(ballot.y))
                : ((ballot.z != 0u) ? (64u + firstbitlow(ballot.z))
                                    : (96u + firstbitlow(ballot.w))));

    uint baseSlot = 0u;
    if (lane == leader)
        indirectArgs.InterlockedAdd(targetSlot * 20u + 4u, total, baseSlot);

    baseSlot = WaveReadLaneAt(baseSlot, leader);
    return baseSlot + prefix;
}
#endif

// Entry 2: Cull visible trees (frustum + optional prev-frame Hi-Z), select LOD bucket, and compact IDs
// Bindless layout (srvCount=5, uavCount=2): rc[0]=meta, rc[1]=vis, rc[2]=slotInit, rc[3]=batchMeta, rc[4]=prevHiZ, rc[5]=culledIds, rc[6]=args
[numthreads(64, 1, 1)]
void CSCullTrees(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= vCounts.x)
        return;

#ifdef USE_DX12_BINDLESS
    StructuredBuffer<TreeCullMeta>  t_treeMeta      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    StructuredBuffer<TreeVisEntry>  t_visTrees      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    StructuredBuffer<TreeBatchMeta> t_batchMeta     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    RWStructuredBuffer<uint>        u_culledTreeIds = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    RWByteAddressBuffer             u_indirectArgs  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
#endif

    TreeVisEntry vis = t_visTrees[idx];
    if (vis.batchIdx >= vCounts.w)
        return;

    TreeCullMeta meta = t_treeMeta[vis.treeId];
    TreeBatchMeta batch = t_batchMeta[vis.batchIdx];

    // Conservative wind-sway radius padding so swaying foliage never pops at screen borders
    float3 center = meta.sphere.xyz;
    float radius = meta.sphere.w + max(vLodParams.w, meta.sphere.w * vLodParams.z);

    // 1. Frustum cull (skip near plane on ortho shadow cascades so casters near light plane remain intact)
    bool isOrtho = ((vCounts.z & 1u) != 0u);
    [unroll]
    for (uint p = 0u; p < 6u; ++p)
    {
        if (isOrtho && p == 4u)
            continue;
        float4 pl = vFrustumPlanes[p];
        if (dot(pl.xyz, center) + pl.w < -radius)
            return;
    }

    // 2. Conservative previous-frame Hi-Z occlusion cull (main perspective G-Buffer only)
    if (IsTreeOccludedByPrevHiZ(center, radius))
        return;

    // 3. Select LOD bucket matching CPU calcLOD(ssa) + FTreeVisual_PM::Render(LOD)
    uint lodCount = max(batch.lodCount, 1u);
    uint lodBucket = 0u;
    if (lodCount > 1u)
    {
        float denom = max(vLodParams.x - vLodParams.y, 1e-6f);
        float lodVal = sqrt(saturate((vis.ssa - vLodParams.y) / denom));
        float rawIdx = floor((1.0f - lodVal) * float(lodCount - 1u) + 0.5f);
        lodBucket = min(uint(max(rawIdx, 0.0f)), lodCount - 1u);
    }

    uint targetSlot = batch.slotBase + lodBucket;
    uint dstBase = batch.dstBase[lodBucket];

    uint localSlot = 0u;
#ifdef USE_DX12_DXIL
    localSlot = WaveAllocTreeSlot(u_indirectArgs, targetSlot);
#else
    u_indirectArgs.InterlockedAdd(targetSlot * 20u + 4u, 1u, localSlot);
#endif

    u_culledTreeIds[dstBase + localSlot] = vis.treeId;
}
