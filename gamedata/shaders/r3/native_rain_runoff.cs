// ============================================================================
// NextRay-Engine — Pass 1: Roof-Edge Runoff Emitter Simulation (SM 6.6 CS)
// ============================================================================
// Advances per-edge catchment reservoirs within 35 m of camera and spawns
// heavy gravity-accelerated drips (IS_DRIP) at quantized persistent gutter
// points into the last 4,096 slots of m_rainDropsBuf.

#include "native_rain_common.hlsli"

[numthreads(64, 1, 1)]
void CSRunoff(uint3 dtid : SV_DispatchThreadID)
{
    uint id = dtid.x;
    uint edgeCount = vCounts.z;
    if (id >= edgeCount)
        return;

    StructuredBuffer<SRoofEdgeEmitterGPU> g_RoofEdges     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    RWStructuredBuffer<float>             g_EdgeReservoir = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    RWStructuredBuffer<SRainDropGPU>      g_RainDrops     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    RWStructuredBuffer<uint>              g_Counters      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];

    if (vCounts.w != 0u)
    {
        g_EdgeReservoir[id] = 0.0f;
        return;
    }

    SRoofEdgeEmitterGPU e = g_RoofEdges[id];
    float3 mid = 0.5f * (e.p0 + e.p1);
    float3 dCam = mid - vCameraPos.xyz;
    if (dot(dCam, dCam) > (35.0f * 35.0f))
        return;

    float dt = clamp(vRainParams.z, 0.0f, 0.05f);
    float rainDensity = saturate(vRainParams.x);
    float res = g_EdgeReservoir[id];

    if (rainDensity > 0.001f)
    {
        float catchRate = clamp(e.flowRate, 0.25f, 12.0f) * clamp(e.length, 0.25f, 8.0f);
        res += dt * rainDensity * catchRate * 0.22f;
    }
    else
    {
        // Post-rain residual gutter dripping decays gradually
        res = max(0.0f, res - dt * 0.06f);
    }

    const float kDripThreshold = 0.075f;
    uint dropCapacity = vCounts.x;
    uint dripBase = (dropCapacity > RAIN_DRIP_SLOTS) ? (dropCapacity - RAIN_DRIP_SLOTS) : 0u;
    uint numDripPts = max(1u, uint(e.length / 0.35f));

    [unroll]
    for (uint s = 0u; s < 2u; ++s)
    {
        if (res < kDripThreshold)
            break;
        res -= kDripThreshold;

        uint cursor;
        InterlockedAdd(g_Counters[0], 1u, cursor);
        uint slot = dripBase + (cursor % RAIN_DRIP_SLOTS);

        uint seed = id * 1973u + vFlags.x * 37u + s * 613u + cursor * 17u;
        uint ptIdx = DxrHashU32(seed) % numDripPts;
        float u = saturate((float(ptIdx) + 0.5f + (RainHash01(seed ^ 0xA511E9B3u) - 0.5f) * 0.15f) / float(numDripPts));

        float3 outDir = e.outwardDir;
        float outLenSq = dot(outDir, outDir);
        outDir = (outLenSq > 1e-5f) ? (outDir * rsqrt(outLenSq)) : float3(1.0f, 0.0f, 0.0f);

        SRainDropGPU drop;
        drop.pos     = lerp(e.p0, e.p1, u) + outDir * 0.045f - float3(0.0f, 0.025f, 0.0f);
        drop.radius  = lerp(0.0022f, 0.0032f, RainHash01(seed ^ 0x517CC1B7u));
        drop.prevPos = drop.pos;
        drop.flags   = RAIN_DROP_ACTIVE | RAIN_DROP_IS_DRIP;
        drop.vel     = outDir * (0.18f + 0.22f * RainHash01(seed ^ 0x27D4EB2Du)) + float3(0.0f, -0.35f, 0.0f);
        drop.hitT    = -1.0f; // Force immediate DXR TraceRayInline on first sim step

        g_RainDrops[slot] = drop;
    }

    g_EdgeReservoir[id] = clamp(res, 0.0f, 0.40f);
}
