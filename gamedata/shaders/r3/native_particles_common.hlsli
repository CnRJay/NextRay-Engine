#ifndef NATIVE_PARTICLES_COMMON_HLSLI
#define NATIVE_PARTICLES_COMMON_HLSLI

#define NATIVE_CUSTOM_FRAME_CB
#define NATIVE_LIGHTING_CUSTOM_CB

#ifdef PARTICLE_SHADER_SIM
cbuffer SGpuParticleSimCB : register(b1)
{
    row_major float4x4 mView;       // 64 B
    row_major float4x4 mInvView;    // 64 B
    row_major float4x4 mViewProj;   // 64 B
    float4 vProjParams;             // x = P00, y = P11, z = P20, w = P21
    float4 vScreenParams;           // x = W, y = H, z = 1/W, w = 1/H
    float4 vSimParams;              // x = dt, y = timeSec, z = gravityScale, w = collideEnabled (0/1)
    float4 vWindOrigin;             // xy = fieldOriginXZ, z = fieldWorldSize (128), w = invFieldRes (1/256)
    float4 vWindGlobal;             // xy = windDirXZ, z = windStrength, w = windReady (0/1)
    float4 vCameraPos;              // xyz = camera world pos, w = hizReady (0/1)
    uint4  vCounts;                 // x = maxParticles, y = spawnCount, z = frameIndex, w = reserved
};
#endif

#ifdef PARTICLE_SHADER_RENDER
cbuffer SGpuParticleRenderCB : register(b1)
{
    row_major float4x4 mView;       // 64 B
    row_major float4x4 mViewProj;   // 64 B
    float4 vProjParams;             // x = P00, y = P11, z = P20, w = P21
    float4 vCameraRight;            // xyz = world camera right, w = softFadeRange (m)
    float4 vCameraUp;               // xyz = world camera up, w = isSVP (0/1)
    float4 vCameraPos;              // xyz = world camera pos, w = isAdditivePass (0/1)
    float4 vScreenParams;           // x = W, y = H, z = 1/W, w = 1/H
    float4 vSunDirWorld;            // xyz = world light travel dir (sun -> scene), w = sunActive (0/1)
    float4 vSunColor;               // xyz = linear sun color, w = sunIntensity
    float4 vHemiColor;              // xyz = hemi sky color, w = isUnderground (0/1)
    float4 vAmbientColor;           // xyz = ambient color, w = hasClusters (0/1)
    float4 vFogColor;               // xyz = fog color, w = fogNear
    float4 vFogParams;              // x = invFogRange, y = fogFar, z = timeSec, w = reserved
    float4 vClusterParams;          // x = gridX (16), y = gridY (9), z = gridZ (24), w = lightCount
    float4 vClusterDepth;           // x = zNear, y = zFar, z = logScale, w = logBias
};
#endif

#include "native_common.hlsli"
#include "native_lighting_common.hlsli"

// ============================================================================
// Native DX12 GPU Compute Particles — Shared Structures & Constants (SM 6.6)
//   Exact binary parity with C++ CGpuParticlesDX12 (static_assert verified)
// ============================================================================

static const uint PARTICLE_FLAG_ADDITIVE    = 1u << 0u;
static const uint PARTICLE_FLAG_VEL_STRETCH = 1u << 1u;
static const uint PARTICLE_FLAG_COLLIDE     = 1u << 2u;
static const uint PARTICLE_FLAG_LIT_SMOKE   = 1u << 3u;
static const uint PARTICLE_FLAG_CURL_NOISE  = 1u << 4u;
static const uint PARTICLE_FLAG_BUOYANT     = 1u << 5u;
static const uint PARTICLE_FLAG_GRAVITY     = 1u << 6u;
static const uint PARTICLE_INVALID_SRV      = 0xFFFFFFFFu;

// 64-byte live particle record
struct SGpuParticle
{
    float3 pos;            // 12 B (offset 0)
    float  age;            //  4 B (offset 12)
    float3 vel;            // 12 B (offset 16)
    float  lifetime;       //  4 B (offset 28)
    uint   colorStartRGBA; //  4 B (offset 32)
    uint   colorEndRGBA;   //  4 B (offset 36)
    float2 sizeStartEnd;   //  8 B (offset 40)
    float  rot;            //  4 B (offset 48)
    float  drag;           //  4 B (offset 52)
    uint   flags;          //  4 B (offset 56) — bits 0..7 flags, 8..15 HDR intensity (0=>1x, 1..255=>v*8/255), 16..23 spin
    uint   texSrvIdx;      //  4 B (offset 60) — bindless Texture2D SRV index or 0xFFFFFFFF for procedural SDF
};

// 64-byte CPU->GPU spawn request (identical layout to SGpuParticle)
struct SGpuParticleSpawn
{
    float3 pos;
    float  initAge;
    float3 vel;
    float  lifetime;
    uint   colorStartRGBA;
    uint   colorEndRGBA;
    float2 sizeStartEnd;
    float  rot;
    float  drag;
    uint   flags;
    uint   texSrvIdx;
};

float4 UnpackParticleRGBA8(uint packed)
{
    return float4(
        float( packed         & 0xFFu),
        float((packed >> 8u)  & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)) * (1.0f / 255.0f);
}

float UnpackParticleHdrScale(uint flags)
{
    uint encoded = (flags >> 8u) & 0xFFu;
    return (encoded == 0u) ? 1.0f : (float(encoded) * (8.0f / 255.0f));
}

float UnpackParticleSpinSpeed(uint flags)
{
    uint encoded = (flags >> 16u) & 0xFFu;
    if (encoded == 0u)
        return 0.0f;
    // Maps 1..255 -> [-4.0, +4.0] rad/s (128 = 0)
    return (float(int(encoded) - 128) * (4.0f / 127.0f));
}

#endif
