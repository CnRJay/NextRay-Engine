// ============================================================================
// Native DX12 GPU Compute Particles — Simulation & Compaction (SM 6.6 Bindless)
//   Entrypoints:
//     - CSInitPool          : One-time dead-list & counter initialization
//     - CSPrepareFrame      : Race-free spawn slot reservation & DispatchIndirect args
//     - CSSpawnParticles    : Pop dead indices & initialize new particles
//     - CSSimulateParticles : Physics, curl noise, wind field, Hi-Z bounce & wave compaction
//     - CSFinalizeArgs      : Ping-pong counter commit & DrawIndexedIndirect args
// ============================================================================

#define PARTICLE_SHADER_SIM
#include "native_particles_common.hlsli"

// Analytic 3D divergence-free curl noise (2-octave trigonometric vector potential)
float3 EvalCurlNoise3D(float3 p, float t)
{
    // Octave 1 (large eddies)
    float3 q1 = p * 0.45f;
    float s1x = sin(q1.x + t * 0.85f);
    float c1x = cos(q1.x + t * 0.85f);
    float s1y = sin(q1.y - t * 0.70f);
    float c1y = cos(q1.y - t * 0.70f);
    float s1z = sin(q1.z + t * 0.95f);
    float c1z = cos(q1.z + t * 0.95f);

    // Psi1 = (s1y + c1z, s1z + c1x, s1x + c1y) -> div(curl(Psi1)) == 0 identically
    float3 curl1 = float3(
        -s1y - c1z,
        -s1z - c1x,
        -s1x - c1y) * 0.45f;

    // Octave 2 (fine wispy turbulence)
    float3 q2 = p * 1.35f + float3(11.3f, 5.7f, 19.1f);
    float s2x = sin(q2.x - t * 1.65f);
    float c2x = cos(q2.x - t * 1.65f);
    float s2y = sin(q2.y + t * 1.40f);
    float c2y = cos(q2.y + t * 1.40f);
    float s2z = sin(q2.z - t * 1.80f);
    float c2z = cos(q2.z - t * 1.80f);

    float3 curl2 = float3(
        -s2y - c2z,
        -s2z - c2x,
        -s2x - c2y) * (1.35f * 0.25f);

    return curl1 + curl2;
}

// ----------------------------------------------------------------------------
// 1. CSInitPool — Populate dead stack [0..maxParticles-1] and reset counters
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSInitPool(uint3 dtid : SV_DispatchThreadID)
{
    uint maxParticles = vCounts.x;
    uint idx = dtid.x;

    RWStructuredBuffer<uint> g_DeadList     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWStructuredBuffer<uint> g_Counters     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWByteAddressBuffer      g_IndirectArgs = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];

    if (idx < maxParticles)
        g_DeadList[idx] = idx;

    if (idx == 0u)
    {
        g_Counters[0] = maxParticles; // deadCount
        g_Counters[1] = 0u;           // aliveCountCurr
        g_Counters[2] = 0u;           // aliveCountNext
        g_Counters[3] = 0u;           // alphaCount
        g_Counters[4] = 0u;           // addCount
        g_Counters[5] = 0u;           // actualSpawn
        g_Counters[6] = maxParticles; // deadReadBase
        g_Counters[7] = 0u;           // aliveWriteBase

        // Alpha DrawIndexedIndirect args (offset 0, 20 bytes)
        g_IndirectArgs.Store4(0u,  uint4(6u, 0u, 0u, 0u));
        g_IndirectArgs.Store(16u,  0u);
        // Additive DrawIndexedIndirect args (offset 20, 20 bytes)
        g_IndirectArgs.Store4(20u, uint4(6u, 0u, 0u, 0u));
        g_IndirectArgs.Store(36u,  0u);
        // Simulate DispatchIndirect args (offset 40, 12 bytes)
        g_IndirectArgs.Store3(40u, uint3(0u, 1u, 1u));
    }
}

// ----------------------------------------------------------------------------
// 2. CSPrepareFrame — Exact atomic-free reservation for spawn + sim dispatch
// ----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSPrepareFrame(uint3 dtid : SV_DispatchThreadID)
{
    uint maxParticles = vCounts.x;
    uint reqSpawn     = vCounts.y;

    RWStructuredBuffer<uint> g_Counters     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWByteAddressBuffer      g_IndirectArgs = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];

    uint deadAvail   = min(g_Counters[0], maxParticles);
    uint aliveBase   = min(g_Counters[1], maxParticles - deadAvail);
    uint actualSpawn = min(reqSpawn, deadAvail);
    uint newDead     = deadAvail - actualSpawn;
    uint totalSim    = aliveBase + actualSpawn;

    g_Counters[0] = newDead;
    g_Counters[1] = totalSim;
    g_Counters[2] = 0u;
    g_Counters[3] = 0u;
    g_Counters[4] = 0u;
    g_Counters[5] = actualSpawn;
    g_Counters[6] = newDead;   // CSSpawnParticles reads g_DeadList[newDead + sIdx]
    g_Counters[7] = aliveBase; // CSSpawnParticles writes g_AliveIn[aliveBase + sIdx]

    uint simGroups = (totalSim + 63u) >> 6u;
    g_IndirectArgs.Store3(40u, uint3(simGroups, 1u, 1u));
}

// ----------------------------------------------------------------------------
// 3. CSSpawnParticles — Initialize newly spawned particles from CPU upload buf
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSSpawnParticles(uint3 dtid : SV_DispatchThreadID)
{
    uint sIdx = dtid.x;

    StructuredBuffer<SGpuParticleSpawn> g_Spawns    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWStructuredBuffer<uint>            g_DeadList  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWStructuredBuffer<SGpuParticle>    g_Particles = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWStructuredBuffer<uint>            g_AliveIn   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    RWStructuredBuffer<uint>            g_Counters  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];

    uint actualSpawn = g_Counters[5];
    if (sIdx >= actualSpawn)
        return;

    uint deadBase  = g_Counters[6];
    uint aliveBase = g_Counters[7];
    uint pIdx      = g_DeadList[deadBase + sIdx];

    SGpuParticleSpawn sp = g_Spawns[sIdx];
    SGpuParticle p;
    p.pos            = sp.pos;
    p.age            = sp.initAge;
    p.vel            = sp.vel;
    p.lifetime       = max(sp.lifetime, 0.05f);
    p.colorStartRGBA = sp.colorStartRGBA;
    p.colorEndRGBA   = sp.colorEndRGBA;
    p.sizeStartEnd   = sp.sizeStartEnd;
    p.rot            = sp.rot;
    p.drag           = sp.drag;
    p.flags          = sp.flags;
    p.texSrvIdx      = sp.texSrvIdx;

    g_Particles[pIdx]        = p;
    g_AliveIn[aliveBase + sIdx] = pIdx;
}

// ----------------------------------------------------------------------------
// 4. CSSimulateParticles — Physics, curl noise, wind field, Hi-Z bounce & wave compaction
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSSimulateParticles(uint3 dtid : SV_DispatchThreadID)
{
    RWStructuredBuffer<SGpuParticle> g_Particles  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    StructuredBuffer<uint>           g_AliveIn    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWStructuredBuffer<uint>         g_AliveOut   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWStructuredBuffer<uint>         g_AliveAlpha = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    RWStructuredBuffer<uint>         g_AliveAdd   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    RWStructuredBuffer<uint>         g_DeadList   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    RWStructuredBuffer<uint>         g_Counters   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
    Texture2D<float2>                tHiZ         = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(7)];
    Texture2D<float4>                tPosition    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(8)];
    Texture2D<float4>                tWindField   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(9)];
    SamplerState                     sLinearClamp = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(10)];

    uint aliveCount = g_Counters[1];
    uint laneIdx    = dtid.x;
    bool validLane  = (laneIdx < aliveCount);

    uint pIdx       = 0u;
    bool died       = false;
    bool alive      = false;
    bool isAdditive = false;

    if (validLane)
    {
        pIdx = g_AliveIn[laneIdx];
        SGpuParticle p = g_Particles[pIdx];

        float dt = clamp(vSimParams.x, 0.0f, 0.05f);
        p.age += dt;

        if (p.age >= p.lifetime || p.lifetime <= 1e-4f || any(isnan(p.pos)) || any(isnan(p.vel)))
        {
            died = true;
        }
        else
        {
            float3 acc = float3(0.0f, 0.0f, 0.0f);

            // Gravity / thermal buoyancy
            if ((p.flags & PARTICLE_FLAG_GRAVITY) != 0u)
                acc.y -= 9.81f * vSimParams.z;
            if ((p.flags & PARTICLE_FLAG_BUOYANT) != 0u)
                acc.y += 0.65f;

            // World-anchored CNativeWindField advection (128m x 128m including explosion shockwaves)
            if (vWindGlobal.w > 0.5f)
            {
                float2 windUv = (p.pos.xz - vWindOrigin.xy) / max(vWindOrigin.z, 1.0f) + 0.5f;
                if (all(windUv > 0.005f) && all(windUv < 0.995f))
                {
                    float4 wf = tWindField.SampleLevel(sLinearClamp, windUv, 0.0f);
                    float windScale = ((p.flags & PARTICLE_FLAG_GRAVITY) != 0u) ? 0.55f : 1.85f;
                    acc.xz += wf.xy * windScale;
                    // Explosion shockwave crush/lift impulse
                    acc.y  += wf.z * 2.4f;
                }
                else
                {
                    acc.xz += vWindGlobal.xy * (vWindGlobal.z * 0.45f);
                }
            }
            else
            {
                acc.xz += vWindGlobal.xy * (vWindGlobal.z * 0.35f);
            }

            // 3D divergence-free curl noise turbulence
            if ((p.flags & PARTICLE_FLAG_CURL_NOISE) != 0u)
            {
                float curlAmp = ((p.flags & PARTICLE_FLAG_LIT_SMOKE) != 0u) ? 1.15f : 2.1f;
                acc += EvalCurlNoise3D(p.pos, vSimParams.y) * curlAmp;
            }

            // Integrate velocity with exponential drag
            p.vel += acc * dt;
            p.vel *= exp(-max(p.drag, 0.0f) * dt);

            float3 nextPos = p.pos + p.vel * dt;

            // Hi-Z Screen-Space Depth Collision & Bounce
            if ((p.flags & PARTICLE_FLAG_COLLIDE) != 0u && vSimParams.w > 0.5f && vCameraPos.w > 0.5f && dt > 1e-5f)
            {
                float4 clip  = mul(float4(nextPos, 1.0f), mViewProj);
                float  viewZ = mul(float4(nextPos, 1.0f), mView).z;
                if (clip.w > 0.1f && viewZ > 0.25f)
                {
                    float2 ndc = clip.xy / clip.w;
                    float2 uv  = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
                    if (all(uv > 0.002f) && all(uv < 0.998f))
                    {
                        int2 maxPix = int2(vScreenParams.xy) - 1;
                        int2 pix    = clamp(int2(uv * vScreenParams.xy), int2(0, 0), maxPix);
                        float2 hiz0 = tHiZ.Load(int3(pix, 0));
                        float sceneZ = hiz0.x;

                        if (sceneZ > 0.15f && sceneZ < (HIZ_SKY_DEPTH - 1.0f))
                        {
                            float pen = viewZ - sceneZ;
                            if (pen > 0.0f && pen < 0.65f)
                            {
                                float4 gpos   = tPosition.Load(int3(pix, 0));
                                float3 nView  = UnpackGBufNormal(gpos.xy);
                                float3 nWorld = mul(float4(nView, 0.0f), mInvView).xyz;
                                float  nLenSq = dot(nWorld, nWorld);
                                nWorld = (nLenSq > 1e-6f) ? (nWorld * rsqrt(nLenSq)) : float3(0.0f, 1.0f, 0.0f);

                                float vn = dot(p.vel, nWorld);
                                if (vn < 0.0f)
                                {
                                    float3 vNormal = nWorld * vn;
                                    float3 vTang   = p.vel - vNormal;
                                    // Restitution 0.35 + tangential friction 0.65
                                    p.vel = vTang * 0.65f - vNormal * 0.35f;

                                    // Clamp bounce speed so thin silhouettes never launch particles
                                    float spdSq = dot(p.vel, p.vel);
                                    if (spdSq > 144.0f)
                                        p.vel *= (12.0f * rsqrt(spdSq));

                                    nextPos = p.pos + nWorld * 0.03f;
                                }
                            }
                        }
                    }
                }
            }

            p.pos  = nextPos;
            p.rot += UnpackParticleSpinSpeed(p.flags) * dt;
            g_Particles[pIdx] = p;

            alive      = true;
            isAdditive = ((p.flags & PARTICLE_FLAG_ADDITIVE) != 0u);
        }
    }

    // Wave-level compaction (1 atomic per wave per output list — zero lane divergence)
    uint deadWaveCount = WaveActiveCountBits(died);
    uint deadWaveBase  = 0u;
    if (WaveIsFirstLane() && deadWaveCount > 0u)
        InterlockedAdd(g_Counters[0], deadWaveCount, deadWaveBase);
    deadWaveBase = WaveReadLaneFirst(deadWaveBase);
    if (died)
        g_DeadList[deadWaveBase + WavePrefixCountBits(died)] = pIdx;

    uint aliveWaveCount = WaveActiveCountBits(alive);
    uint aliveWaveBase  = 0u;
    if (WaveIsFirstLane() && aliveWaveCount > 0u)
        InterlockedAdd(g_Counters[2], aliveWaveCount, aliveWaveBase);
    aliveWaveBase = WaveReadLaneFirst(aliveWaveBase);
    if (alive)
        g_AliveOut[aliveWaveBase + WavePrefixCountBits(alive)] = pIdx;

    bool isAlpha = alive && !isAdditive;
    uint alphaWaveCount = WaveActiveCountBits(isAlpha);
    uint alphaWaveBase  = 0u;
    if (WaveIsFirstLane() && alphaWaveCount > 0u)
        InterlockedAdd(g_Counters[3], alphaWaveCount, alphaWaveBase);
    alphaWaveBase = WaveReadLaneFirst(alphaWaveBase);
    if (isAlpha)
        g_AliveAlpha[alphaWaveBase + WavePrefixCountBits(isAlpha)] = pIdx;

    bool isAdd = alive && isAdditive;
    uint addWaveCount = WaveActiveCountBits(isAdd);
    uint addWaveBase  = 0u;
    if (WaveIsFirstLane() && addWaveCount > 0u)
        InterlockedAdd(g_Counters[4], addWaveCount, addWaveBase);
    addWaveBase = WaveReadLaneFirst(addWaveBase);
    if (isAdd)
        g_AliveAdd[addWaveBase + WavePrefixCountBits(isAdd)] = pIdx;
}

// ----------------------------------------------------------------------------
// 5. CSFinalizeArgs — Commit next-frame aliveCount & write DrawIndexedIndirect
// ----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSFinalizeArgs(uint3 dtid : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> g_Counters     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWByteAddressBuffer      g_IndirectArgs = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];

    uint aliveNext  = g_Counters[2];
    uint alphaCount = g_Counters[3];
    uint addCount   = g_Counters[4];

    // Commit ping-pong surviving count for next frame
    g_Counters[1] = aliveNext;

    // Alpha bucket DrawIndexedInstanced args (byte offset 0)
    g_IndirectArgs.Store4(0u,  uint4(6u, alphaCount, 0u, 0u));
    g_IndirectArgs.Store(16u,  0u);

    // Additive bucket DrawIndexedInstanced args (byte offset 20)
    g_IndirectArgs.Store4(20u, uint4(6u, addCount, 0u, 0u));
    g_IndirectArgs.Store(36u,  0u);
}
