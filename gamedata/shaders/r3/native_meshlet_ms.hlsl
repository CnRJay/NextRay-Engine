// ============================================================================
// Native DX12 SM 6.6 Bindless Hardware Mesh Shader (AS/MS)
//   - Shadow Cascades (ortho directional frustum + normal-cone cull)
//   - Main G-Buffer Depth Z-Prepass (Single-Phase or Two-Phase Hi-Z occlusion)
// ============================================================================
// Compiled via DXC (as_6_6 + ms_6_6 + cs_6_6) on DX12 Mesh Shader Tier 1 GPUs.
// Uses Root Signature B (16 inline bindless descriptor indices + b1 Pass CB)
// with SM 6.6 ResourceDescriptorHeap[] direct heap indexing & Wave Intrinsics.

struct HwMeshletGPU
{
    float4 boundSphere;    // xyz = world center, w = radius
    float4 coneAxisCutoff; // xyz = outward normal cone axis, w = sin(halfAngle) (>= 1.0 disables cone cull)
    uint4  packed;         // x = vertOffset, y = primOffset, z = vertCount (<= 64), w = triCount (<= 126)
};

cbuffer BindlessIndices : register(b0)
{
    uint  g_meshletSrvIdx;     // [0]  StructuredBuffer<HwMeshletGPU>
    uint  g_posSrvIdx;         // [1]  StructuredBuffer<float3>
    uint  g_vertIdxSrvIdx;     // [2]  StructuredBuffer<uint>
    uint  g_primIdxSrvIdx;     // [3]  StructuredBuffer<uint>
    uint  g_meshletCount;      // [4]  total HW meshlets
    uint  g_flags;             // [5]  bit0=coneCull, bit1=ortho, bit2=enableHiZ, bit3=twoPhasePhase1, bit4=applyJitterToHiZ
    uint  g_hizSrvIdx;         // [6]  Hi-Z SRV (R16G16_FLOAT: r=minZ, g=maxZ)
    float g_jitterX;           // [7]  TAA clip-space jitter X (perspective Z-prepass; 0 for ortho shadows)
    float g_jitterY;           // [8]  TAA clip-space jitter Y (perspective Z-prepass; 0 for ortho shadows)
    uint  g_lateListIdx;       // [9]  Phase 1: RWStructuredBuffer<uint> UAV | Phase 2: StructuredBuffer<uint> SRV
    uint  g_lateCountIdx;      // [10] Phase 1 / CSReset / CSBuildArgs: RWStructuredBuffer<uint> UAV | Phase 2: StructuredBuffer<uint> SRV
    uint  g_lateArgsUavIdx;    // [11] CSBuildArgs: RWByteAddressBuffer UAV (12B D3D12_DISPATCH_MESH_ARGUMENTS)
    uint  g_lateListCapacity;  // [12] max elements in g_lateListIdx
    uint  g_pad[3];            // [13..15]
};

cbuffer MeshPassCB : register(b1)
{
    row_major float4x4 mViewProj;
    row_major float4x4 mPrevView;
    row_major float4x4 mPrevViewProj;
    float4 vFrustumPlanes[6];
    float4 vCameraPos;
    float4 vLightDir;
    float4 vHiZParams;     // x = width, y = height, z = maxMip, w = enableHiZ
    float4 vPrevProjScale; // x = abs(projP11), y = abs(projP22), z = proj._31, w = proj._32
};

struct SPayload
{
    uint meshletIndices[32];
};

groupshared SPayload s_payload;
groupshared uint     s_visibleCount;

// ----------------------------------------------------------------------------
// Conservative linear view-Z Hi-Z occlusion test (shared by Phase 1 & Phase 2).
// Phase 1 passes Frame N-1 mPrevView / vPrevProjScale / prev Hi-Z.
// Phase 2 passes Frame N current mView / vProjScale / fresh Phase-1 Hi-Z.
// Returns true ONLY when the bounding sphere is strictly behind valid occluders.
// ----------------------------------------------------------------------------
bool TestHiZOccluded(float3 center, float radius, bool applyJitter)
{
    float3 hizViewPos = mul(float4(center, 1.0f), mPrevView).xyz;
    float nearZ = hizViewPos.z - radius;
    float closestZ = nearZ - 0.65f;
    if (closestZ <= 0.45f)
        return false;

    float farZ = hizViewPos.z + radius;
    float xMin = hizViewPos.x - radius;
    float xMax = hizViewPos.x + radius;
    float yMin = hizViewPos.y - radius;
    float yMax = hizViewPos.y + radius;

    float ndcMinX = vPrevProjScale.x * ((xMin < 0.0f) ? (xMin / nearZ) : (xMin / farZ)) + vPrevProjScale.z;
    float ndcMaxX = vPrevProjScale.x * ((xMax > 0.0f) ? (xMax / nearZ) : (xMax / farZ)) + vPrevProjScale.z;
    float ndcMinY = vPrevProjScale.y * ((yMin < 0.0f) ? (yMin / nearZ) : (yMin / farZ)) + vPrevProjScale.w;
    float ndcMaxY = vPrevProjScale.y * ((yMax > 0.0f) ? (yMax / nearZ) : (yMax / farZ)) + vPrevProjScale.w;

    if (applyJitter)
    {
        ndcMinX += g_jitterX;
        ndcMaxX += g_jitterX;
        ndcMinY += g_jitterY;
        ndcMaxY += g_jitterY;
    }

    float2 invHiZRes = 1.0f / max(vHiZParams.xy, float2(1.0f, 1.0f));
    float2 uvMin = float2(ndcMinX * 0.5f + 0.5f, 0.5f - ndcMaxY * 0.5f) - invHiZRes;
    float2 uvMax = float2(ndcMaxX * 0.5f + 0.5f, 0.5f - ndcMinY * 0.5f) + invHiZRes;

    if (!(uvMin.x > 0.002f && uvMin.y > 0.002f && uvMax.x < 0.998f && uvMax.y < 0.998f))
        return false;

    // Map via mip-0 pixel coordinates shifted right by mip so non-POT resolutions
    // (1080p, 1440p, ultrawide, DLSS/FSR) sample the exact 2^mip texels covering the rect.
    int2 fullDims = max(int2(vHiZParams.xy), int2(1, 1));
    int2 pixMin = clamp(int2(floor(uvMin * vHiZParams.xy)), int2(0, 0), fullDims - 1);
    int2 pixMax = clamp(int2(floor(uvMax * vHiZParams.xy)), int2(0, 0), fullDims - 1);

    float pxSpan = float(max(pixMax.x - pixMin.x + 1, pixMax.y - pixMin.y + 1));
    int maxMip = (int)vHiZParams.z;
    int mip = clamp((int)ceil(log2(max(pxSpan, 1.0f))), 0, maxMip);
    int2 mipDims = max(fullDims >> mip, int2(1, 1));

    int2 p0 = clamp(pixMin >> mip, int2(0, 0), mipDims - 1);
    int2 p1 = clamp(pixMax >> mip, int2(0, 0), mipDims - 1);
    if ((p1.x - p0.x > 1 || p1.y - p0.y > 1) && mip < maxMip)
    {
        mip += 1;
        mipDims = max(fullDims >> mip, int2(1, 1));
        p0 = clamp(pixMin >> mip, int2(0, 0), mipDims - 1);
        p1 = clamp(pixMax >> mip, int2(0, 0), mipDims - 1);
    }

    Texture2D<float2> hizTex = ResourceDescriptorHeap[g_hizSrvIdx];
    float maxOccluderZ = 0.0f;
    [loop]
    for (int py = p0.y; py <= p1.y; ++py)
    {
        [loop]
        for (int px = p0.x; px <= p1.x; ++px)
        {
            maxOccluderZ = max(maxOccluderZ, hizTex.Load(int3(px, py, mip)).y);
        }
    }

    // Reject only when clearly behind valid occluder (sky = 65000.0f)
    return (maxOccluderZ > 0.01f && maxOccluderZ < 900.0f && closestZ > maxOccluderZ);
}

// ----------------------------------------------------------------------------
// Two-Phase Helper CS: Reset late-pass counter to 0 before Phase 1
// ----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSResetLateCount()
{
    RWStructuredBuffer<uint> lateCountBuf = ResourceDescriptorHeap[g_lateCountIdx];
    lateCountBuf[0] = 0u;
}

// ----------------------------------------------------------------------------
// Two-Phase Helper CS: Build D3D12_DISPATCH_MESH_ARGUMENTS for Phase 2
// ----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSBuildLateDispatchArgs()
{
    RWStructuredBuffer<uint> lateCountBuf = ResourceDescriptorHeap[g_lateCountIdx];
    RWByteAddressBuffer      lateArgsBuf  = ResourceDescriptorHeap[g_lateArgsUavIdx];

    uint lateCount = min(lateCountBuf[0], g_lateListCapacity);
    lateCountBuf[0] = lateCount;

    uint groupsX = min((lateCount + 31u) >> 5u, 65535u);
    lateArgsBuf.Store3(0u, uint3(groupsX, 1u, 1u));
}

// ----------------------------------------------------------------------------
// Phase 1 Amplification Shader: 32 meshlets/group, frustum + cone + prev-Hi-Z
// When two-phase bit3 is set, prev-Hi-Z-rejected meshlets are wave-compacted
// into g_lateListIdx for Phase 2 re-evaluation against fresh Phase-1 Hi-Z.
// ----------------------------------------------------------------------------
[numthreads(32, 1, 1)]
void ASMain(uint gtid : SV_GroupThreadID, uint dtid : SV_DispatchThreadID)
{
    if (gtid == 0u)
        s_visibleCount = 0u;
    GroupMemoryBarrierWithGroupSync();

    bool visible = false;
    bool deferredToLate = false;

    if (dtid < g_meshletCount)
    {
        StructuredBuffer<HwMeshletGPU> meshlets = ResourceDescriptorHeap[g_meshletSrvIdx];
        HwMeshletGPU m = meshlets[dtid];
        float3 center = m.boundSphere.xyz;
        float radius = m.boundSphere.w;

        visible = (m.packed.w > 0u);

        // 1. 6-plane frustum cull
        [unroll]
        for (uint p = 0u; p < 6u; ++p)
        {
            float4 pl = vFrustumPlanes[p];
            if (dot(pl.xyz, center) + pl.w < -radius)
            {
                visible = false;
                break;
            }
        }

        // 2. Normal-cone backface cull
        if (visible && ((g_flags & 1u) != 0u) && m.coneAxisCutoff.w < 0.96f)
        {
            float3 coneAxis = m.coneAxisCutoff.xyz;
            float sinHalf = m.coneAxisCutoff.w;
            if ((g_flags & 2u) != 0u)
            {
                if (dot(coneAxis, vLightDir.xyz) > sinHalf + 0.02f)
                    visible = false;
            }
            else
            {
                float3 toCenter = center - vCameraPos.xyz;
                float dist = length(toCenter);
                if (dist > radius + 0.05f)
                {
                    if (dot(coneAxis, toCenter / dist) > (sinHalf + (radius / dist) + 0.03f))
                        visible = false;
                }
            }
        }

        // 3. Conservative previous-frame Hi-Z occlusion cull (perspective Z-prepass only)
        if (visible && ((g_flags & 4u) != 0u) && ((g_flags & 2u) == 0u) && vHiZParams.w > 0.5f)
        {
            if (TestHiZOccluded(center, radius, false))
            {
                visible = false;
                if ((g_flags & 8u) != 0u)
                    deferredToLate = true;
            }
        }
    }

    // Wave-compacted append of prev-Hi-Z-rejected meshlets for Phase 2 disocclusion re-test
    if ((g_flags & 8u) != 0u)
    {
        uint lateWaveCount = WaveActiveCountBits(deferredToLate);
        if (lateWaveCount > 0u)
        {
            uint baseIdx = 0u;
            if (WaveIsFirstLane())
            {
                RWStructuredBuffer<uint> lateCountBuf = ResourceDescriptorHeap[g_lateCountIdx];
                InterlockedAdd(lateCountBuf[0], lateWaveCount, baseIdx);
            }
            baseIdx = WaveReadLaneFirst(baseIdx);
            if (deferredToLate)
            {
                uint dstIdx = baseIdx + WavePrefixCountBits(deferredToLate);
                if (dstIdx < g_lateListCapacity)
                {
                    RWStructuredBuffer<uint> lateListBuf = ResourceDescriptorHeap[g_lateListIdx];
                    lateListBuf[dstIdx] = dtid;
                }
            }
        }
    }

    // Wave-size-agnostic payload compaction (safe on Wave16 Intel Arc, Wave32 NVIDIA/RDNA, and Wave64 AMD)
    uint waveVisCount = WaveActiveCountBits(visible);
    if (waveVisCount > 0u)
    {
        uint waveBase = 0u;
        if (WaveIsFirstLane())
            InterlockedAdd(s_visibleCount, waveVisCount, waveBase);
        waveBase = WaveReadLaneFirst(waveBase);
        if (visible)
        {
            uint outIdx = waveBase + WavePrefixCountBits(visible);
            s_payload.meshletIndices[outIdx] = dtid;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint visibleCount = s_visibleCount;
    DispatchMesh(visibleCount, 1, 1, s_payload);
}

// ----------------------------------------------------------------------------
// Phase 2 Amplification Shader (ExecuteIndirect): re-tests deferred meshlets
// against the fresh Phase-1 current-frame Hi-Z pyramid and emits disoccluded ones.
// ----------------------------------------------------------------------------
[numthreads(32, 1, 1)]
void ASLate(uint gtid : SV_GroupThreadID, uint dtid : SV_DispatchThreadID)
{
    if (gtid == 0u)
        s_visibleCount = 0u;
    GroupMemoryBarrierWithGroupSync();

    StructuredBuffer<uint> lateCountBuf = ResourceDescriptorHeap[g_lateCountIdx];
    uint lateCount = min(lateCountBuf[0], g_lateListCapacity);

    bool visible = false;
    uint meshletId = 0u;
    if (dtid < lateCount)
    {
        StructuredBuffer<uint> lateListBuf = ResourceDescriptorHeap[g_lateListIdx];
        meshletId = lateListBuf[dtid];
        if (meshletId < g_meshletCount)
        {
            StructuredBuffer<HwMeshletGPU> meshlets = ResourceDescriptorHeap[g_meshletSrvIdx];
            HwMeshletGPU m = meshlets[meshletId];
            visible = (m.packed.w > 0u);
            if (visible && ((g_flags & 4u) != 0u) && vHiZParams.w > 0.5f)
            {
                if (TestHiZOccluded(m.boundSphere.xyz, m.boundSphere.w, (g_flags & 16u) != 0u))
                    visible = false;
            }
        }
    }

    // Wave-size-agnostic payload compaction (safe on Wave16 Intel Arc, Wave32 NVIDIA/RDNA, and Wave64 AMD)
    uint waveVisCount = WaveActiveCountBits(visible);
    if (waveVisCount > 0u)
    {
        uint waveBase = 0u;
        if (WaveIsFirstLane())
            InterlockedAdd(s_visibleCount, waveVisCount, waveBase);
        waveBase = WaveReadLaneFirst(waveBase);
        if (visible)
        {
            uint outIdx = waveBase + WavePrefixCountBits(visible);
            s_payload.meshletIndices[outIdx] = meshletId;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint visibleCount = s_visibleCount;
    DispatchMesh(visibleCount, 1, 1, s_payload);
}

struct SOutVert
{
    float4 pos : SV_Position;
};

// ----------------------------------------------------------------------------
// Mesh Shader: 64 threads emit up to 64 vertices & 126 triangles directly
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void MSMain(
    uint gtid : SV_GroupThreadID,
    uint gid  : SV_GroupID,
    in payload SPayload payload,
    out vertices SOutVert verts[64],
    out indices uint3 tris[126])
{
    uint meshletId = payload.meshletIndices[gid];
    StructuredBuffer<HwMeshletGPU> meshlets = ResourceDescriptorHeap[g_meshletSrvIdx];
    StructuredBuffer<float3>       positions = ResourceDescriptorHeap[g_posSrvIdx];
    StructuredBuffer<uint>         vertIndices = ResourceDescriptorHeap[g_vertIdxSrvIdx];
    StructuredBuffer<uint>         primIndices = ResourceDescriptorHeap[g_primIdxSrvIdx];

    HwMeshletGPU m = meshlets[meshletId];
    uint vCount = min(m.packed.z, 64u);
    uint tCount = min(m.packed.w, 126u);
    SetMeshOutputCounts(vCount, tCount);

    if (gtid < vCount)
    {
        uint vIdx = vertIndices[m.packed.x + gtid];
        float3 p = positions[vIdx];
        precise float4 clipPos = mul(float4(p, 1.0f), mViewProj);
        // Match SSS 24 / Native TAA clip-space vertex jitter (O.hpos.xy += ssfx_jitter.xy * O.hpos.w)
        // on perspective G-Buffer Z-prepass so frontmost fragments match ModCompat VS coordinates.
        if ((g_flags & 2u) == 0u)
        {
            precise float2 jitterOffset = float2(g_jitterX, g_jitterY) * clipPos.w;
            precise float2 jitteredXY = clipPos.xy + jitterOffset;
            clipPos.xy = jitteredXY;
        }
        verts[gtid].pos = clipPos;
    }

    for (uint t = gtid; t < tCount; t += 64u)
    {
        uint pk = primIndices[m.packed.y + t];
        tris[t] = uint3(pk & 0xFFu, (pk >> 8u) & 0xFFu, (pk >> 16u) & 0xFFu);
    }
}
