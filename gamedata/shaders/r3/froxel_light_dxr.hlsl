// ============================================================================
// Native DX12 SM 6.6 Bindless Froxel Volumetric Lighting + DXR 1.1 Shadows
// ============================================================================
// Mirrors froxel_light.cs and traces 1 inline DXR 1.1 RayQuery (with alpha-test
// candidate evaluation) toward each spot/point light tagged with FL_RT_SHADOWED
// (bit 0 of asuint(L.spotParams.w)) to eliminate flashlight/spotlight wall bleed.
//
// RootSig B layout:
//   b0 : NativeBindlessIndices (16 root 32-bit descriptor indices)
//   b1 : FroxelFrameCB (from froxel_common.hlsli)
//   b2 : DxrSceneCBData (from native_dxr_common.hlsli)

#include "froxel_common.hlsli"
#include "native_dxr_common.hlsli"

cbuffer FroxelDxrSceneCB : register(b2)
{
    DxrSceneCBData g_scene;
};

static const uint FL_RT_SHADOWED = 1u << 0u;
static const uint FL_CAMPFIRE    = 1u << 1u;
static const uint FL_EXPLOSION   = 1u << 2u;
static const uint FL_BURNER      = 1u << 3u;

[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint3 dims = uint3(vGridParams.xyz);
    if (any(id >= dims))
        return;

    Texture3D<float4>              g_Media         = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float>               g_SunVis        = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture3D<float4>              g_SpotAccum     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    Texture3D<float4>              g_History       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    StructuredBuffer<SFroxelLight> g_Lights        = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    RWTexture3D<float4>            g_LightOut      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    SamplerState                   g_SmpLinear     = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
    uint                           tlasIdx         = NATIVE_BINDLESS_IDX(7);
    SamplerState                   g_SmpLinearWrap = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(8)];

    float4 media = g_Media[id];
    hfloat3 albedo = hfloat3(saturate(media.rgb));
    float extinction = media.a;

    float jitter = FroxelIGN(id, vWindAndJitter.w);
    float3 worldPos = FroxelToWorldPos(id, jitter);
    float3 viewDir = normalize(worldPos - vCameraPos.xyz);
    hfloat g = hfloat(vSunColor.w);

    float3 sunLight = float3(0.0f, 0.0f, 0.0f);
    float3 dynLight = float3(0.0f, 0.0f, 0.0f);

    // 1. Multi-cascade shadowed Sun scattering (god-rays + Oz/Wrenninge dual-octave multi-scattering)
    float sunScatterScale = max(vWindAndJitter.z, 0.0f);
    if (vSunDir.w > 0.5f && sunScatterScale > 0.001f)
    {
        hfloat sunVis = hfloat(saturate(g_SunVis[id]));
        hfloat cosTheta = hfloat(dot(viewDir, -vSunDir.xyz));
        hfloat phase1 = min(PhaseDualHG_H(cosTheta, g), hfloat(2.15));
        hfloat phase2 = min(PhaseHG_H(cosTheta, g * hfloat(0.45)), hfloat(1.0));
        hfloat msWeight = hfloat(vFroxelV2.x) * hfloat(0.42);
        hfloat msSunVis = lerp(sunVis, sqrt(saturate(sunVis)), hfloat(0.35));
        hfloat volMult = lerp(hfloat(1.0), hfloat(vFroxelV2.z), hfloat(0.5));
        sunLight = float3(hfloat3(min(max(vSunColor.rgb, 0.0f), 64.0f)) * (sunVis * phase1 * hfloat(2.8) + msSunVis * phase2 * msWeight) * volMult) * sunScatterScale;
    }

    // 2. Shadowed spotlights accumulated from the live shadow atlas
    dynLight += float3(hfloat3(min(max(g_SpotAccum[id].rgb, 0.0f), 64.0f)) * hfloat(2.1));

    // 3. Dynamic point lights and spotlights (with DXR 1.1 inline shadow queries for FL_RT_SHADOWED lights)
    float localDensityBoost = 0.0f;
    uint numLights = uint(vCascadeAndLights.z);
    [loop]
    for (uint i = 0u; i < numLights; ++i)
    {
        SFroxelLight L = g_Lights[i];
        float3 toFroxel = worldPos - L.posRange.xyz;
        float distSq = dot(toFroxel, toFroxel);
        float normDistSq = distSq * L.posRange.w;
        bool inRange = (normDistSq < 1.0f);
        if (!WaveActiveAnyTrue(inRange))
            continue;
        if (!inRange)
            continue;

        float dist = sqrt(max(distSq, 1e-4f));
        float3 lightToFroxel = toFroxel / dist;

        hfloat spotAtten = hfloat(1.0);
        bool isSpot = (L.spotParams.z > 0.5f);
        if (isSpot)
        {
            float c = dot(lightToFroxel, L.dirCone.xyz);
            if (c <= L.dirCone.w)
                continue;
            spotAtten = hfloat(saturate((c - L.dirCone.w) * L.spotParams.x));
            spotAtten *= spotAtten;
        }

        // Hardware DXR 1.1 volumetric visibility ray toward RT-shadowed spotlights/point lights
        uint tagBits = asuint(L.spotParams.w);
        if ((tagBits & FL_RT_SHADOWED) != 0u && tlasIdx != DXR_INVALID_SRV && dist > 0.25f)
        {
            RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[tlasIdx];
            RayDesc ray;
            ray.Origin    = worldPos;
            ray.Direction = -lightToFroxel;
            ray.TMin      = 0.05f;
            ray.TMax      = max(dist - 0.18f, 0.06f);

            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
            q.TraceRayInline(tlas, DXR_LIGHT_RAY_FLAGS, 0xFFu, ray);
            while (q.Proceed())
            {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                {
                    if (g_scene.vSceneFlags.z == 0u ||
                        DxrAlphaTestCandidate(
                            q.CandidateInstanceID(),
                            q.CandidatePrimitiveIndex(),
                            q.CandidateTriangleBarycentrics(),
                            q.CandidateTriangleRayT(),
                            g_scene,
                            g_SmpLinearWrap))
                    {
                        q.CommitNonOpaqueTriangleHit();
                    }
                }
            }
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                continue;
        }

        if (!isSpot)
        {
            // Campfires / burners / anomalies get localized rising mist/smoke plume density inside their inner core
            float plumeBoost = ((tagBits & (FL_CAMPFIRE | FL_BURNER)) != 0u) ? 1.25f : 1.0f;
            float core = saturate(1.0f - normDistSq * 2.5f);
            float plumeNoise = 0.55f + 0.45f * Noise3D(worldPos * 0.65f - float3(0.0f, vAmbientColor.w * 0.9f, 0.0f));
            localDensityBoost += core * core * plumeNoise * 0.0022f * plumeBoost;
        }

        hfloat window = hfloat(saturate(1.0f - normDistSq * normDistSq));
        hfloat distAtten = (window * window) / hfloat(1.0f + distSq * 0.45f);
        hfloat phase = isSpot
            ? PhaseSpotDual_H(viewDir, lightToFroxel, g)
            : hfloat(1.0 / (4.0 * FROXEL_PI));

        dynLight += float3(hfloat3(min(max(L.colorVol.rgb, 0.0f), 64.0f)) * (spotAtten * distAtten * phase * hfloat(L.spotParams.y) * hfloat(2.0)));
    }

    // 4. Hemisphere / sky / weather-fog equilibrium scattering
    hfloat3 fogLin  = hfloat3(pow(max(min(vFogColor.rgb, 64.0f), 0.0f), 1.55f));
    hfloat3 hemiLin = hfloat3(pow(max(min(vHemiColor.rgb, 64.0f), 0.0f), 1.40f));
    hfloat3 ambLin  = hfloat3(pow(max(min(vAmbientColor.rgb, 64.0f), 0.0f), 1.40f));
    hfloat3 ambientScatter = fogLin * hfloat(0.34) + hemiLin * hfloat(0.14) + ambLin * hfloat(0.08);
    float3 ambLight = float3(ambientScatter * (hfloat(1.0) + hfloat(vFroxelV2.x) * hfloat(0.14)));

    localDensityBoost *= saturate(vFogColor.w);
    float totalExtinction = extinction + localDensityBoost;

    // Decouple direct sunbeam and 3D dynamic light aerosol scattering from background fog extinction
    // so clear skies stay haze-free while god-rays and flashlight/campfire beams remain visible.
    float camDist = length(worldPos - vCameraPos.xyz);
    float sunNearFade = smoothstep(0.6f, 4.5f, camDist);
    float sunHeightFade = clamp(exp(-max(worldPos.y - (vCameraPos.y - 1.6f), -4.0f) * 0.025f), 0.35f, 1.15f);
    float sunBeamExt = max(totalExtinction, 0.0034f * vFogColor.w * sunHeightFade * sunNearFade);

    float dynNearFade = smoothstep(0.35f, 2.2f, camDist);
    float dynBeamExt = max(totalExtinction, 0.0042f * vFogColor.w * dynNearFade);

    float3 inScatter = (ambLight * totalExtinction + sunLight * sunBeamExt + dynLight * dynBeamExt) * float3(albedo);
    float4 currentRaw = float4(inScatter, totalExtinction);
    if (any(isnan(currentRaw)) || any(isinf(currentRaw)))
        currentRaw = float4(0.0f, 0.0f, 0.0f, 0.0f);
    hfloat4 currentVal = hfloat4(clamp(currentRaw, float4(0.0f, 0.0f, 0.0f, 0.0f), float4(64.0f, 64.0f, 64.0f, 8.0f)));

    // 5. Temporal reprojection using unjittered froxel center
    float temporalBlend = vInvGridParams.w;
    if (temporalBlend > 0.001f)
    {
        float3 unjitteredWorld = FroxelToWorldPos(id, 0.5f);
        float4 prevClip = mul(float4(unjitteredWorld, 1.0f), mPrevViewProj);
        if (prevClip.w > 0.05f)
        {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
            float prevSlice = LinearDepthToSlice(prevClip.w);

            if (all(prevUv > 0.0f) && all(prevUv < 1.0f) && prevSlice > 0.0f && prevSlice < 1.0f)
            {
                float4 historyRaw = g_History.SampleLevel(g_SmpLinear, float3(prevUv, prevSlice), 0.0f);
                if (!any(isnan(historyRaw)) && !any(isinf(historyRaw)))
                {
                    hfloat4 history = hfloat4(clamp(historyRaw, float4(0.0f, 0.0f, 0.0f, 0.0f), float4(64.0f, 64.0f, 64.0f, 8.0f)));
                    float2 edgeDist = min(prevUv, 1.0f - prevUv);
                    float edgeWeight = saturate(min(edgeDist.x, edgeDist.y) * 16.0f);
                    hfloat blend = hfloat(temporalBlend * edgeWeight);
                    currentVal = lerp(currentVal, history, blend);
                }
            }
        }
    }

    g_LightOut[id] = float4(clamp(currentVal, hfloat4(0.0, 0.0, 0.0, 0.0), hfloat4(64.0, 64.0, 64.0, 8.0)));
}
