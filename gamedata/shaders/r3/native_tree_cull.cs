// ============================================================================
// Native DX11/DX12 GPU-Driven Tree Compute Hi-Z Occlusion Culler
// ============================================================================
// Tests visible tree bounding spheres (conservatively inflated for wind sway)
// against the previous-frame Hi-Z depth pyramid, compacts surviving 64-byte
// TreeInstance records per (material, mesh, lod) bucket, and emits
// DrawIndexedInstancedIndirect / ExecuteIndirect arguments (5 uints = 20B).

struct TreeInstance
{
    float4 m0;
    float4 m1;
    float4 m2;
    float4 lighting;
};

struct TreeBounds
{
    float3 center;
    float  radius;
};

struct TreeBucketMeta
{
    uint srcBase;
    uint srcCount;
    uint dstBase;
    uint indexCount;
    uint startIndex;
    uint baseVertex;
    uint pad0;
    uint pad1;
};

cbuffer TreeCullCB : register(b0)
{
    row_major float4x4 mPrevView;
    float4 vHiZParams;      // x = width, y = height, z = maxMip, w = hizEnabled (0/1)
    float4 vPrevProjScale;  // x = abs(prevProj._11), y = abs(prevProj._22), z = prevProj._31, w = prevProj._32
    uint4  vCounts;         // x = totalInstances, y = totalBuckets, z = unused, w = unused
};

StructuredBuffer<TreeInstance>   t_srcInstances : register(t0);
StructuredBuffer<TreeBounds>     t_srcBounds    : register(t1);
StructuredBuffer<TreeBucketMeta> t_buckets      : register(t2);
Texture2D<float2>                t_prevHiZ      : register(t3);

RWStructuredBuffer<TreeInstance> u_culledInstances : register(u0);
RWByteAddressBuffer              u_indirectArgs    : register(u1);

// Entry 1: Initialize DrawIndexedInstancedIndirect args for each tree bucket
[numthreads(64, 1, 1)]
void CSClearTreeArgs(uint3 tid : SV_DispatchThreadID)
{
    uint b = tid.x;
    if (b >= vCounts.y)
        return;

    TreeBucketMeta meta = t_buckets[b];
    uint byteOff = b * 20u;
    u_indirectArgs.Store(byteOff + 0u,  meta.indexCount);
    u_indirectArgs.Store(byteOff + 4u,  0u); // InstanceCount (atomically incremented by CSCullTrees)
    u_indirectArgs.Store(byteOff + 8u,  meta.startIndex);
    u_indirectArgs.Store(byteOff + 12u, meta.baseVertex);
    u_indirectArgs.Store(byteOff + 16u, 0u); // StartInstanceLocation
}

// Binary search bucket owning global instance index
uint FindTreeBucket(uint instIdx, uint bucketCount)
{
    uint lo = 0u;
    uint hi = bucketCount;
    [loop]
    while (lo + 1u < hi)
    {
        uint mid = (lo + hi) >> 1u;
        if (instIdx >= t_buckets[mid].srcBase)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

// Conservative previous-frame Hi-Z occlusion test (returns true only if definitely occluded)
bool IsTreeOccludedByPrevHiZ(float3 sphereCenter, float baseRadius)
{
    if (vHiZParams.w < 0.5f)
        return false;

    // Conservative inflation covers tall canopy wind sway and interactive bush bending
    float radius = baseRadius + max(0.75f, baseRadius * 0.12f);

    float4 prevView = mul(float4(sphereCenter, 1.0f), mPrevView);
    float zNear = prevView.z - radius;
    float closestZ = zNear - 0.65f;
    // Never cull trees intersecting or close to the previous-frame near plane
    if (closestZ <= 0.65f)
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

    // Conservative disocclusion guard: never cull anything touching/leaving previous screen edges
    if (uvMin.x < 0.005f || uvMin.y < 0.005f || uvMax.x > 0.995f || uvMax.y > 0.995f)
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

// Entry 2: Cull all visible tree instances against previous-frame Hi-Z and compact survivors
[numthreads(64, 1, 1)]
void CSCullTrees(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= vCounts.x || vCounts.y == 0u)
        return;

    TreeBounds bnd = t_srcBounds[idx];
    if (IsTreeOccludedByPrevHiZ(bnd.center, bnd.radius))
        return;

    uint b = FindTreeBucket(idx, vCounts.y);
    TreeBucketMeta meta = t_buckets[b];
    if (idx < meta.srcBase || idx >= (meta.srcBase + meta.srcCount))
        return;

    uint localSlot = 0u;
    u_indirectArgs.InterlockedAdd(b * 20u + 4u, 1u, localSlot);
    if (localSlot < meta.srcCount)
    {
        u_culledInstances[meta.dstBase + localSlot] = t_srcInstances[idx];
    }
    else
    {
        u_indirectArgs.InterlockedMin(b * 20u + 4u, meta.srcCount);
    }
}
