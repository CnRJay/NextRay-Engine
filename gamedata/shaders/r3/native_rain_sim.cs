// ============================================================================
// NextRay-Engine — Pass 2: 3D Physical Rain Sim, Amortized DXR 1.1 TraceRayInline,
//   Analytical Ripple Ring Writer & WavePrefixCountBits Visibility Compaction
// ============================================================================
// Entrypoints:
//   - CSClearArgs        : Reset DrawIndexedIndirect args (and counters on reset)
//   - CSSimulateDrops    : Toroidal 3D drops + roof drips + DXR TraceRayInline + ripples/splashes + cull
//   - CSSimulateSplashes : Advance impact splashes + frustum/Hi-Z cull + wave compaction
//   - CSCullSvpDrops     : Lightweight SVP-only frustum/Hi-Z cull of already-simulated drops
//   - CSCullSvpSplashes  : Lightweight SVP-only frustum/Hi-Z cull of already-simulated splashes

#include "native_rain_common.hlsli"

cbuffer SRainDxrSceneCB : register(b2)
{
    DxrSceneCBData g_scene;
};

// ----------------------------------------------------------------------------
// 1. CSClearArgs — Reset indirect draw counts (and optional pool counters)
// ----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSClearArgs(uint3 dtid : SV_DispatchThreadID)
{
    RWByteAddressBuffer      g_DropArgs   = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    RWByteAddressBuffer      g_SplashArgs = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    RWStructuredBuffer<uint> g_Counters   = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];

    // D3D12_DRAW_INDEXED_ARGUMENTS: { IndexCountPerInstance=6, InstanceCount=0, StartIndexLocation=0, BaseVertexLocation=0, StartInstanceLocation=0 }
    g_DropArgs.Store4(0u,   uint4(6u, 0u, 0u, 0u));
    g_DropArgs.Store(16u,   0u);
    g_SplashArgs.Store4(0u, uint4(6u, 0u, 0u, 0u));
    g_SplashArgs.Store(16u, 0u);

    if (vCounts.w != 0u)
    {
        g_Counters[0] = 0u; // drip ring cursor
        g_Counters[1] = 0u; // splash ring cursor
    }
}

// Helper: TraceRayInline along ray against active TLAS with optional foliage alpha-test
bool TraceRainObstacle(
    RaytracingAccelerationStructure tlas,
    float3 origin,
    float3 dir,
    float tMin,
    float tMax,
    bool firstHitOnly,
    SamplerState sLinearWrap,
    out float outHitT)
{
    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = tMin;
    ray.TMax      = tMax;

    if (g_scene.vSceneFlags.z != 0u)
    {
        if (firstHitOnly)
        {
            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
            q.TraceRayInline(tlas, DXR_LIGHT_RAY_FLAGS, 0xFFu, ray);
            while (q.Proceed())
            {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                {
                    if (DxrAlphaTestCandidate(
                        q.CandidateInstanceID(),
                        q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics(),
                        q.CandidateTriangleRayT(),
                        g_scene, sLinearWrap))
                    {
                        q.CommitNonOpaqueTriangleHit();
                    }
                }
            }
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                outHitT = q.CommittedRayT();
                return true;
            }
        }
        else
        {
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(tlas, DXR_LIGHT_RAY_FLAGS, 0xFFu, ray);
            while (q.Proceed())
            {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                {
                    if (DxrAlphaTestCandidate(
                        q.CandidateInstanceID(),
                        q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics(),
                        q.CandidateTriangleRayT(),
                        g_scene, sLinearWrap))
                    {
                        q.CommitNonOpaqueTriangleHit();
                    }
                }
            }
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                outHitT = q.CommittedRayT();
                return true;
            }
        }
        outHitT = tMax;
        return false;
    }

    if (firstHitOnly)
    {
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_NON_OPAQUE> q;
        q.TraceRayInline(tlas, DXR_LIGHT_RAY_FLAGS, 0xFFu, ray);
        q.Proceed();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            outHitT = q.CommittedRayT();
            return true;
        }
    }
    else
    {
        RayQuery<RAY_FLAG_CULL_NON_OPAQUE> q;
        q.TraceRayInline(tlas, DXR_LIGHT_RAY_FLAGS, 0xFFu, ray);
        q.Proceed();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            outHitT = q.CommittedRayT();
            return true;
        }
    }
    outHitT = tMax;
    return false;
}

// ----------------------------------------------------------------------------
// 2. CSSimulateDrops — Simulate toroidal 3D raindrops + roof drips & wave-cull
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSSimulateDrops(uint3 dtid : SV_DispatchThreadID)
{
    uint activeSkyCount = min(uint(vRainConfig.x), vCounts.x - RAIN_DRIP_SLOTS);
    uint totalSimThreads = activeSkyCount + RAIN_DRIP_SLOTS;
    uint tid = dtid.x;
    bool validThread = (tid < totalSimThreads);

    RWStructuredBuffer<SRainDropGPU>   g_RainDrops     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    RWStructuredBuffer<SRainSplashGPU> g_Splashes      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    RWStructuredBuffer<SRainRippleGPU> g_RippleCells   = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    RWStructuredBuffer<uint>           g_RippleCursors = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];
    RWStructuredBuffer<uint>           g_VisibleDrops  = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(4)];
    RWByteAddressBuffer                g_DropArgs      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(5)];
    RWStructuredBuffer<uint>           g_Counters      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(6)];
    RaytracingAccelerationStructure    tlas            = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(7)];
    Texture2D<float4>                  tPuddleMap      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(8)];
    Texture2D<float4>                  tWindField      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(9)];
    Texture2D<float2>                  tHiZ            = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(10)];
    SamplerState                       sLinearClamp    = SamplerDescriptorHeap[RAIN_BINDLESS_IDX(11)];
    SamplerState                       sLinearWrap     = SamplerDescriptorHeap[RAIN_BINDLESS_IDX(12)];

    bool isVisible = false;
    uint slot = 0u;

    if (validThread)
    {
        bool isDripThread = (tid >= activeSkyCount);
        slot = isDripThread ? ((vCounts.x - RAIN_DRIP_SLOTS) + (tid - activeSkyCount)) : tid;

        SRainDropGPU d = g_RainDrops[slot];
        float dt = clamp(vRainParams.z, 0.0005f, 0.05f);
        float rainDensity = saturate(vRainParams.x);
        float3 camPos = vCameraPos.xyz;

        // Toroidal volume: 20m x 14m x 20m around camera, shifted +2m up ([-5m, +9m] vertical)
        const float3 boxSize = float3(20.0f, 14.0f, 20.0f);
        const float3 boxCenter = camPos + float3(0.0f, 2.0f, 0.0f);
        const float3 boxMin = boxCenter - boxSize * 0.5f;

        bool resetPool = (vCounts.w != 0u);
        if (resetPool && isDripThread)
        {
            d.flags = 0u;
            g_RainDrops[slot] = d;
        }
        else if (isDripThread)
        {
            // Roof-edge drip lifecycle (spawned by CSRunoff)
            if ((d.flags & RAIN_DROP_ACTIVE) != 0u)
            {
                float3 wind = RainSampleWind(tWindField, sLinearClamp, d.pos.xz);
                d.vel.y = max(d.vel.y - 9.81f * dt, -14.0f);
                d.vel.xz = lerp(d.vel.xz, wind.xz * 0.55f, saturate(dt * 2.2f));
                d.vel.y += wind.y * dt;

                d.prevPos = d.pos;
                float3 stepVec = d.vel * dt;
                float stepDist = length(stepVec);
                float3 moveDir = (stepDist > 1e-5f) ? (stepVec / stepDist) : float3(0.0f, -1.0f, 0.0f);
                float distToCam = length(d.pos - camPos);

                if (distToCam > 36.0f || d.pos.y < camPos.y - 18.0f)
                {
                    d.flags = 0u;
                }
                else
                {
                    bool needTrace = (d.hitT < 0.0f) || (((vFlags.x + slot) & 15u) == 0u && distToCam < 14.0f);
                    if (needTrace)
                    {
                        float dxrHitT = 14.0f;
                        TraceRainObstacle(tlas, d.pos, moveDir, 0.01f, 14.0f, false, sLinearWrap, dxrHitT);

                        float waterHitT = 1e6f;
                        float4 pud = RainSamplePuddleMap(tPuddleMap, d.pos.xz);
                        float wCur = (pud.x > RAIN_NO_ELEVATION && vRainConfig.y > 0.5f)
                            ? (pud.x - (1.0f - vPuddleGridExtra.y) * pud.y) : -10000.0f;
                        float waterY = max(wCur, pud.z);
                        if (waterY > RAIN_NO_ELEVATION && d.pos.y > waterY && moveDir.y < -0.05f)
                            waterHitT = (waterY - d.pos.y) / moveDir.y;

                        d.hitT = min(dxrHitT, waterHitT);
                        if (waterHitT <= dxrHitT + 0.005f)
                            d.flags |= RAIN_DROP_HIT_WATER;
                        else
                            d.flags &= ~RAIN_DROP_HIT_WATER;
                    }

                    d.pos += stepVec;
                    d.hitT -= stepDist;

                    if (d.hitT <= 0.0f)
                    {
                        float3 impactPos = d.prevPos + moveDir * max(0.0f, stepDist + d.hitT);
                        bool hitWater = ((d.flags & RAIN_DROP_HIT_WATER) != 0u);
                        if (distToCam < 18.0f)
                        {
                            if (hitWater && vRainConfig.z > 0.5f)
                            {
                                int2 cXZ = int2(floor(impactPos.xz));
                                uint2 wc = uint2(cXZ) & RAIN_RIPPLE_MASK;
                                uint cellIdx = wc.y * RAIN_RIPPLE_GRID + wc.x;
                                uint rCur;
                                InterlockedAdd(g_RippleCursors[cellIdx], 1u, rCur);
                                SRainRippleGPU rip;
                                rip.posXZ = impactPos.xz;
                                rip.birthTime = vRainParams.w;
                                rip.energy = 1.35f; // Heavy roof drip -> stronger ripple!
                                g_RippleCells[cellIdx * RAIN_RIPPLE_SLOTS + (rCur & (RAIN_RIPPLE_SLOTS - 1u))] = rip;
                            }
                            uint sCur;
                            InterlockedAdd(g_Counters[1], 1u, sCur);
                            SRainSplashGPU sp;
                            sp.pos = impactPos + float3(0.0f, 0.012f, 0.0f);
                            sp.age = 0.0f;
                            sp.normal = float3(0.0f, 1.0f, 0.0f);
                            sp.scaleFlags = (hitWater ? 1.0f : -1.0f) * lerp(0.045f, 0.075f, RainHash01(slot ^ vFlags.x));
                            g_Splashes[sCur % vCounts.y] = sp;
                        }
                        d.flags = 0u;
                    }
                    else
                    {
                        float dropRadius = max(d.radius * 4.0f, 0.03f);
                        bool hasHiZ = (vFogParams.z > 0.5f);
                        isVisible = RainIsVisibleFrustumHiZ(d.pos, dropRadius, tHiZ, hasHiZ);
                    }
                }
                g_RainDrops[slot] = d;
            }
        }
        else
        {
            // Sky raindrop pool [0 .. activeSkyCount - 1]
            uint liveSkyTarget = uint(float(activeSkyCount) * saturate(rainDensity * 1.15f));
            if (rainDensity <= 0.001f || tid >= liveSkyTarget)
            {
                d.flags = 0u;
                g_RainDrops[slot] = d;
            }
            else
            {
                bool justSpawned = false;
                if (resetPool || (d.flags & RAIN_DROP_ACTIVE) == 0u)
                {
                    float3 rnd = RainHash3(slot * 747796405u + vFlags.x * 2891336453u + 13u);
                    d.pos = boxMin + rnd * boxSize;
                    d.radius = lerp(0.00075f, 0.00185f, pow(RainHash01(slot * 2654435761u + 7u), 1.5f));
                    float vTerm = 3.5f + 3200.0f * d.radius;
                    float3 wind = RainSampleWind(tWindField, sLinearClamp, d.pos.xz);
                    d.vel = float3(wind.x, -vTerm, wind.z);
                    d.prevPos = d.pos - d.vel * dt;
                    d.flags = RAIN_DROP_ACTIVE;
                    d.hitT = -1.0f;
                    justSpawned = true;
                }
                else
                {
                    // Toroidal wrap around camera box
                    float3 rel = d.pos - boxMin;
                    float3 wrappedRel = rel - floor(rel / boxSize) * boxSize;
                    bool wrappedY = (abs(wrappedRel.y - rel.y) > 0.5f);
                    bool wrappedXZ = (abs(wrappedRel.x - rel.x) > 0.5f || abs(wrappedRel.z - rel.z) > 0.5f);
                    if (wrappedY || wrappedXZ)
                    {
                        d.pos = boxMin + wrappedRel;
                        d.prevPos = d.pos;
                        d.hitT = -1.0f;
                        d.flags = RAIN_DROP_ACTIVE;
                        justSpawned = true;
                    }
                }

                float3 wind = RainSampleWind(tWindField, sLinearClamp, d.pos.xz);
                float vTerm = 3.5f + 3200.0f * d.radius;
                float3 targetVel = float3(wind.x, -vTerm + wind.y, wind.z);
                d.vel = lerp(d.vel, targetVel, saturate(dt * 4.5f));

                if (!justSpawned)
                    d.prevPos = d.pos;

                float3 stepVec = d.vel * dt;
                float stepDist = length(stepVec);
                float3 moveDir = (stepDist > 1e-5f) ? (stepVec / stepDist) : float3(0.0f, -1.0f, 0.0f);
                float distToCam = length(d.pos - camPos);

                // On spawn/wrap, trace upward against TLAS so sky drops never appear under roofs!
                if (justSpawned)
                {
                    float skyHitT = 45.0f;
                    bool sheltered = TraceRainObstacle(tlas, d.pos, -moveDir, 0.04f, 45.0f, true, sLinearWrap, skyHitT);
                    if (sheltered)
                        d.flags |= RAIN_DROP_SHELTERED;
                    else
                        d.flags &= ~RAIN_DROP_SHELTERED;
                }

                if ((d.flags & RAIN_DROP_SHELTERED) == 0u)
                {
                    bool needTrace = (d.hitT < 0.0f) || (((vFlags.x + slot) & 15u) == 0u && distToCam < 14.0f);
                    if (needTrace)
                    {
                        float dxrHitT = 14.0f;
                        TraceRainObstacle(tlas, d.pos, moveDir, 0.01f, 14.0f, false, sLinearWrap, dxrHitT);

                        float waterHitT = 1e6f;
                        float4 pud = RainSamplePuddleMap(tPuddleMap, d.pos.xz);
                        float wCur = (pud.x > RAIN_NO_ELEVATION && vRainConfig.y > 0.5f)
                            ? (pud.x - (1.0f - vPuddleGridExtra.y) * pud.y) : -10000.0f;
                        float waterY = max(wCur, pud.z);
                        if (waterY > RAIN_NO_ELEVATION && d.pos.y > waterY && moveDir.y < -0.05f)
                            waterHitT = (waterY - d.pos.y) / moveDir.y;

                        d.hitT = min(dxrHitT, waterHitT);
                        if (waterHitT <= dxrHitT + 0.005f)
                            d.flags |= RAIN_DROP_HIT_WATER;
                        else
                            d.flags &= ~RAIN_DROP_HIT_WATER;
                    }

                    d.pos += stepVec;
                    d.hitT -= stepDist;

                    if (d.hitT <= 0.0f)
                    {
                        float3 impactPos = d.prevPos + moveDir * max(0.0f, stepDist + d.hitT);
                        bool hitWater = ((d.flags & RAIN_DROP_HIT_WATER) != 0u);
                        if (distToCam < 16.0f)
                        {
                            if (hitWater && vRainConfig.z > 0.5f)
                            {
                                int2 cXZ = int2(floor(impactPos.xz));
                                uint2 wc = uint2(cXZ) & RAIN_RIPPLE_MASK;
                                uint cellIdx = wc.y * RAIN_RIPPLE_GRID + wc.x;
                                uint rCur;
                                InterlockedAdd(g_RippleCursors[cellIdx], 1u, rCur);
                                SRainRippleGPU rip;
                                rip.posXZ = impactPos.xz;
                                rip.birthTime = vRainParams.w;
                                rip.energy = lerp(0.55f, 1.05f, saturate((d.radius - 0.00075f) / 0.0011f));
                                g_RippleCells[cellIdx * RAIN_RIPPLE_SLOTS + (rCur & (RAIN_RIPPLE_SLOTS - 1u))] = rip;
                            }

                            // Throttle splash spawn slightly on very heavy rain so 4096 ring covers full 0.28s life
                            if (((slot + vFlags.x) & 3u) == 0u || hitWater)
                            {
                                uint sCur;
                                InterlockedAdd(g_Counters[1], 1u, sCur);
                                SRainSplashGPU sp;
                                sp.pos = impactPos + float3(0.0f, 0.01f, 0.0f);
                                sp.age = 0.0f;
                                sp.normal = float3(0.0f, 1.0f, 0.0f);
                                sp.scaleFlags = (hitWater ? 1.0f : -1.0f) * lerp(0.028f, 0.055f, RainHash01(slot ^ vFlags.x));
                                g_Splashes[sCur % vCounts.y] = sp;
                            }
                        }

                        // Respawn at top of toroidal box and verify upward sky shelter (prevents drops indoors under >9m ceilings)
                        float3 rnd = RainHash3(slot * 1664525u + vFlags.x * 1013904223u + 97u);
                        d.pos = float3(
                            boxMin.x + rnd.x * boxSize.x,
                            boxMin.y + boxSize.y - rnd.y * 1.5f,
                            boxMin.z + rnd.z * boxSize.z);
                        d.prevPos = d.pos;
                        d.hitT = -1.0f;
                        d.flags = RAIN_DROP_ACTIVE;
                        float respawnSkyHitT = 45.0f;
                        if (TraceRainObstacle(tlas, d.pos, -moveDir, 0.04f, 45.0f, true, sLinearWrap, respawnSkyHitT))
                            d.flags |= RAIN_DROP_SHELTERED;
                    }
                    else if (distToCam < 18.0f)
                    {
                        float streakR = max(stepDist * 0.5f + d.radius * 4.0f, 0.03f);
                        bool hasHiZ = (vFogParams.z > 0.5f);
                        isVisible = RainIsVisibleFrustumHiZ(0.5f * (d.pos + d.prevPos), streakR, tHiZ, hasHiZ);
                    }
                }
                else
                {
                    // Sheltered drop still drifts down so it exits box and wraps cleanly when player walks outdoors
                    d.pos += stepVec;
                }

                g_RainDrops[slot] = d;
            }
        }
    }

    // WavePrefixCountBits compaction into g_VisibleDrops + g_DropArgs.InstanceCount (offset 4)
    uint waveCount = WaveActiveCountBits(isVisible);
    uint laneOffset = WavePrefixCountBits(isVisible);
    uint baseIdx = 0u;
    if (WaveIsFirstLane() && waveCount > 0u)
        g_DropArgs.InterlockedAdd(4u, waveCount, baseIdx);
    baseIdx = WaveReadLaneFirst(baseIdx);
    if (isVisible && (baseIdx + laneOffset) < vCounts.x)
        g_VisibleDrops[baseIdx + laneOffset] = slot;
}

// ----------------------------------------------------------------------------
// 3. CSSimulateSplashes — Advance impact splashes & wave-compact visible indices
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSSimulateSplashes(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    uint splashCap = vCounts.y;
    bool valid = (idx < splashCap);

    RWStructuredBuffer<SRainSplashGPU> g_Splashes        = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    RWStructuredBuffer<uint>           g_VisibleSplashes = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    RWByteAddressBuffer                g_SplashArgs      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    Texture2D<float2>                  tHiZ              = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];

    bool isVisible = false;
    if (valid)
    {
        SRainSplashGPU sp = g_Splashes[idx];
        float dt = clamp(vRainParams.z, 0.0f, 0.05f);
        if (vCounts.w != 0u)
        {
            sp.age = 10.0f;
            g_Splashes[idx] = sp;
        }
        else if (sp.age >= 0.0f && sp.age < RAIN_SPLASH_LIFE)
        {
            sp.age += dt;
            g_Splashes[idx] = sp;
            if (sp.age < RAIN_SPLASH_LIFE)
            {
                float r = max(abs(sp.scaleFlags) * 1.5f, 0.04f);
                bool hasHiZ = (vFogParams.z > 0.5f);
                isVisible = RainIsVisibleFrustumHiZ(sp.pos, r, tHiZ, hasHiZ);
            }
        }
    }

    uint waveCount = WaveActiveCountBits(isVisible);
    uint laneOffset = WavePrefixCountBits(isVisible);
    uint baseIdx = 0u;
    if (WaveIsFirstLane() && waveCount > 0u)
        g_SplashArgs.InterlockedAdd(4u, waveCount, baseIdx);
    baseIdx = WaveReadLaneFirst(baseIdx);
    if (isVisible && (baseIdx + laneOffset) < splashCap)
        g_VisibleSplashes[baseIdx + laneOffset] = idx;
}

// ----------------------------------------------------------------------------
// 4. CSCullSvpDrops — Lightweight SVP-only visibility cull (no physics!)
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSCullSvpDrops(uint3 dtid : SV_DispatchThreadID)
{
    uint activeSkyCount = min(uint(vRainConfig.x), vCounts.x - RAIN_DRIP_SLOTS);
    uint totalThreads = activeSkyCount + RAIN_DRIP_SLOTS;
    uint tid = dtid.x;

    StructuredBuffer<SRainDropGPU> g_RainDrops    = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    RWStructuredBuffer<uint>       g_VisibleDrops = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    RWByteAddressBuffer            g_DropArgs     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    Texture2D<float2>              tHiZ           = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];

    bool isVisible = false;
    uint slot = 0u;
    if (tid < totalThreads)
    {
        slot = (tid >= activeSkyCount) ? ((vCounts.x - RAIN_DRIP_SLOTS) + (tid - activeSkyCount)) : tid;
        SRainDropGPU d = g_RainDrops[slot];
        if ((d.flags & RAIN_DROP_ACTIVE) != 0u && (d.flags & RAIN_DROP_SHELTERED) == 0u)
        {
            float3 mid = 0.5f * (d.pos + d.prevPos);
            float streakR = max(length(d.pos - d.prevPos) * 0.5f + d.radius * 4.0f, 0.03f);
            bool hasHiZ = (vFogParams.z > 0.5f);
            isVisible = RainIsVisibleFrustumHiZ(mid, streakR, tHiZ, hasHiZ);
        }
    }

    uint waveCount = WaveActiveCountBits(isVisible);
    uint laneOffset = WavePrefixCountBits(isVisible);
    uint baseIdx = 0u;
    if (WaveIsFirstLane() && waveCount > 0u)
        g_DropArgs.InterlockedAdd(4u, waveCount, baseIdx);
    baseIdx = WaveReadLaneFirst(baseIdx);
    if (isVisible && (baseIdx + laneOffset) < vCounts.x)
        g_VisibleDrops[baseIdx + laneOffset] = slot;
}

// ----------------------------------------------------------------------------
// 5. CSCullSvpSplashes — Lightweight SVP-only splash visibility cull
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSCullSvpSplashes(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    uint splashCap = vCounts.y;

    StructuredBuffer<SRainSplashGPU> g_Splashes        = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    RWStructuredBuffer<uint>         g_VisibleSplashes = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    RWByteAddressBuffer              g_SplashArgs      = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    Texture2D<float2>                tHiZ              = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];

    bool isVisible = false;
    if (idx < splashCap)
    {
        SRainSplashGPU sp = g_Splashes[idx];
        if (sp.age >= 0.0f && sp.age < RAIN_SPLASH_LIFE)
        {
            float r = max(abs(sp.scaleFlags) * 1.5f, 0.04f);
            bool hasHiZ = (vFogParams.z > 0.5f);
            isVisible = RainIsVisibleFrustumHiZ(sp.pos, r, tHiZ, hasHiZ);
        }
    }

    uint waveCount = WaveActiveCountBits(isVisible);
    uint laneOffset = WavePrefixCountBits(isVisible);
    uint baseIdx = 0u;
    if (WaveIsFirstLane() && waveCount > 0u)
        g_SplashArgs.InterlockedAdd(4u, waveCount, baseIdx);
    baseIdx = WaveReadLaneFirst(baseIdx);
    if (isVisible && (baseIdx + laneOffset) < splashCap)
        g_VisibleSplashes[baseIdx + laneOffset] = idx;
}
