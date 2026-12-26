// ============================================================================
// Native DX12 DXR 1.1 SM 6.6 Actor Luminance Probe (r5_stealth_dynamic_lights)
// ============================================================================
// Single-thread [numthreads(1,1,1)] bindless compute pass (RootSig B):
//   - Samples 3 world-space body heights (feet +0.40m, +1.00m, +1.65m)
//   - Traces opaque + alpha-tested foliage shadow ray toward active sun
//   - Traces shadow rays to strongest nearby world dynamic lights (point/spot)
//   - Evaluates active AllWeatherJS lightning flash (with sky shadow ray)
//   - Evaluates ambient + sky-occluded hemisphere base
//   - Writes Reinhard-mapped [0, 1] exposure to a 16-byte UAV buffer for
//     zero-stall triple-buffered CPU readback

#include "native_dxr_common.hlsli"

cbuffer ActorLumRootIndices : register(b0)
{
    uint g_tlasSrvIdx;
    uint g_outUavIdx;
    uint g_sampleCount;
    uint g_flags;
    uint g_pad0;
    uint g_pad1;
    uint g_pad2;
    uint g_pad3;
    uint g_pad4;
    uint g_pad5;
    uint g_pad6;
    uint g_pad7;
    uint g_pad8;
    uint g_pad9;
    uint g_pad10;
    uint g_pad11;
};

cbuffer SActorLumProbeCB : register(b1)
{
    float4 vSamplePos0;    // xyz = actor feet + (0, 0.40, 0), w = weight
    float4 vSamplePos1;    // xyz = actor feet + (0, 1.00, 0), w = weight
    float4 vSamplePos2;    // xyz = actor feet + (0, 1.65, 0), w = weight
    float4 vAmbientParams; // x = ambientLum, y = hemiLum, z = sunScale, w = dynScale
};

cbuffer ActorLumSceneCB : register(b2)
{
    DxrSceneCBData g_scene;
};

struct ActorLumProbeOut
{
    float exposure;
    float sunVis;
    float dynLum;
    float pad;
};

static const float3 kLumaWeights = float3(0.2126f, 0.7152f, 0.0722f);
static const float  kSelfHitTMin = 0.15f;

[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x != 0u || dtid.y != 0u || dtid.z != 0u)
        return;

    RWStructuredBuffer<ActorLumProbeOut> outBuf = ResourceDescriptorHeap[g_outUavIdx];

    if (g_tlasSrvIdx == DXR_INVALID_SRV)
    {
        ActorLumProbeOut fallbackOut;
        fallbackOut.exposure = 0.0f;
        fallbackOut.sunVis   = 0.0f;
        fallbackOut.dynLum   = 0.0f;
        fallbackOut.pad      = 0.0f;
        outBuf[0u] = fallbackOut;
        return;
    }

    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g_tlasSrvIdx];
    SamplerState smpLinearWrap = SamplerDescriptorHeap[asuint(g_scene.vCamPosPad.w)];

    float3 samplePositions[3];
    samplePositions[0] = vSamplePos0.xyz;
    samplePositions[1] = vSamplePos1.xyz;
    samplePositions[2] = vSamplePos2.xyz;

    float3 skyProbeDirs[3];
    skyProbeDirs[0] = float3(0.0f, 1.0f, 0.0f);
    skyProbeDirs[1] = normalize(float3(0.24f, 0.94f, 0.24f));
    skyProbeDirs[2] = normalize(float3(-0.24f, 0.94f, -0.24f));

    const bool sunActive = (g_scene.vSunDirActive.w > 0.5f) && (g_scene.vSunColorUnder.w < 0.5f);
    float3 toSun = float3(0.0f, 1.0f, 0.0f);
    float  sunRadianceLum = 0.0f;
    if (sunActive)
    {
        toSun = normalize(g_scene.vSunDirActive.xyz);
        sunRadianceLum = dot(max(g_scene.vSunColorUnder.rgb, 0.0f), kLumaWeights) * max(vAmbientParams.z, 0.0f);
    }

    const bool lightningActive = (g_scene.vLightningDirIntensity.w > 0.001f) && (g_scene.vSunColorUnder.w < 0.5f);
    float3 toBolt = float3(0.0f, 1.0f, 0.0f);
    float  lightningLum = 0.0f;
    if (lightningActive)
    {
        toBolt = normalize(g_scene.vLightningDirIntensity.xyz);
        lightningLum = dot(max(g_scene.vLightningColorEnv.rgb, 0.0f), kLumaWeights) *
                       g_scene.vLightningDirIntensity.w * 0.65f;
    }

    const uint lightCount = min(g_scene.vCacheIndices.w, 64u);
    const bool hasWorldLights = (lightCount > 0u) && (g_scene.vCacheIndices.z != DXR_INVALID_SRV);
    const float dynScale = max(vAmbientParams.w, 0.0f);
    const bool isUnderground = (g_scene.vSunColorUnder.w >= 0.5f);

    float totalLumSum = 0.0f;
    float sunVisSum   = 0.0f;
    float dynLumSum   = 0.0f;

    [unroll]
    for (uint s = 0u; s < 3u; ++s)
    {
        float3 P = samplePositions[s];
        float sampleSunLum = 0.0f;
        float sampleDynLum = 0.0f;
        float sampleAmbLum = max(vAmbientParams.x, 0.0f);

        // 1. Direct Sun Shadow Ray (opaque + alpha-tested foliage)
        if (sunActive && toSun.y > 0.01f && sunRadianceLum > 1e-4f)
        {
            float hitT = 0.0f;
            bool sunOccluded = DxrTraceShadowOccluded(
                tlas, P, toSun, kSelfHitTMin, 220.0f, DXR_LIGHT_RAY_FLAGS,
                g_scene, smpLinearWrap, hitT);
            if (!sunOccluded)
            {
                sunVisSum += 1.0f;
                sampleSunLum = sunRadianceLum;
            }
        }

        // 2. Sky / Hemisphere Base (1 upward shadow ray to distinguish indoor/roofed vs open sky)
        if (!isUnderground && vAmbientParams.y > 1e-4f)
        {
            float hitT = 0.0f;
            bool roofed = DxrTraceShadowOccluded(
                tlas, P, skyProbeDirs[s], kSelfHitTMin, 45.0f, DXR_LIGHT_RAY_FLAGS,
                g_scene, smpLinearWrap, hitT);
            sampleAmbLum += vAmbientParams.y * (roofed ? 0.14f : 1.0f);
        }
        else if (vAmbientParams.y > 1e-4f)
        {
            sampleAmbLum += vAmbientParams.y * 0.08f;
        }

        // 3. AllWeatherJS Lightning Sky Flash (shadowed by roof/cover)
        if (lightningActive && lightningLum > 1e-4f)
        {
            float hitT = 0.0f;
            bool boltOccluded = DxrTraceShadowOccluded(
                tlas, P, toBolt, kSelfHitTMin, 220.0f, DXR_LIGHT_RAY_FLAGS,
                g_scene, smpLinearWrap, hitT);
            if (!boltOccluded)
            {
                sampleDynLum += lightningLum;
            }
        }

        // 4. Top Nearby World-Space Dynamic Lights (point/spot with per-light DXR shadow ray)
        if (hasWorldLights)
        {
            StructuredBuffer<DxrWorldLightGPU> lights = ResourceDescriptorHeap[g_scene.vCacheIndices.z];

            uint  bestIdx[6]   = { 0u, 0u, 0u, 0u, 0u, 0u };
            float bestScore[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

            [loop]
            for (uint li = 0u; li < lightCount; ++li)
            {
                DxrWorldLightGPU L = lights[li];
                float3 toL = L.posRange.xyz - P;
                float distSq = dot(toL, toL);
                float range = L.posRange.w;
                float rangeSq = range * range;
                if (range <= 0.05f || distSq >= rangeSq || distSq < 1e-4f)
                    continue;

                float dist = sqrt(distSq);
                float3 lDir = toL / dist;

                float attLin = saturate(1.0f - max(distSq, 0.1f) / max(rangeSq * 0.9025f, 0.1f));
                float att = pow(attLin, 2.2f);

                if (L.colorType.w > 0.5f)
                {
                    float spotCos = dot(-lDir, L.dirCone.xyz);
                    float spotAtt = saturate((spotCos - L.dirCone.w) * L.extra.x);
                    att *= spotAtt * spotAtt;
                }

                if (att <= 0.002f)
                    continue;

                float3 linCol = pow(max(L.colorType.rgb, 0.0f), 2.2f);
                float score = dot(linCol, kLumaWeights) * att * dynScale;
                if (score <= 0.003f)
                    continue;

                // Insert into sorted top-6 candidate slots
                if (score > bestScore[5])
                {
                    uint insertPos = 5u;
                    [unroll]
                    for (int k = 4; k >= 0; --k)
                    {
                        if (score > bestScore[k])
                        {
                            bestScore[k + 1] = bestScore[k];
                            bestIdx[k + 1]   = bestIdx[k];
                            insertPos = uint(k);
                        }
                    }
                    bestScore[insertPos] = score;
                    bestIdx[insertPos]   = li;
                }
            }

            [unroll]
            for (uint k = 0u; k < 6u; ++k)
            {
                if (bestScore[k] <= 0.003f)
                    continue;

                DxrWorldLightGPU L = lights[bestIdx[k]];
                float3 toL = L.posRange.xyz - P;
                float dist = length(toL);
                bool occluded = false;
                if (dist > kSelfHitTMin + 0.20f)
                {
                    float hitT = 0.0f;
                    occluded = DxrTraceShadowOccluded(
                        tlas, P, toL / dist, kSelfHitTMin, dist - 0.18f, DXR_LIGHT_RAY_FLAGS,
                        g_scene, smpLinearWrap, hitT);
                }
                if (!occluded)
                {
                    sampleDynLum += bestScore[k];
                }
            }
        }

        dynLumSum   += sampleDynLum;
        totalLumSum += sampleAmbLum + sampleSunLum + sampleDynLum;
    }

    const float avgSunVis   = sunVisSum * (1.0f / 3.0f);
    const float avgDynLum   = dynLumSum * (1.0f / 3.0f);
    const float avgTotalLum = max(totalLumSum * (1.0f / 3.0f), 0.0f);
    const float rawExposure = avgTotalLum / (1.0f + avgTotalLum);
    const float exposure    = isfinite(rawExposure) ? clamp(rawExposure, 0.0f, 1.0f) : 0.0f;

    ActorLumProbeOut result;
    result.exposure = exposure;
    result.sunVis   = saturate(avgSunVis);
    result.dynLum   = isfinite(avgDynLum) ? max(avgDynLum, 0.0f) : 0.0f;
    result.pad      = 0.0f;
    outBuf[0u] = result;
}
