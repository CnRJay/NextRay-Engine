#include "froxel_common.hlsli"

#ifndef USE_DX12_BINDLESS
Texture3D<float4> g_Media : register(t0);
Texture3D<float>  g_SunVis : register(t1);
Texture3D<float4> g_SpotAccum : register(t2);
Texture3D<float4> g_History : register(t3);
StructuredBuffer<SFroxelLight> g_Lights : register(t4);

SamplerState g_SmpLinear : register(s0);
RWTexture3D<float4> g_LightOut : register(u0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint3 dims = uint3(vGridParams.xyz);
    if (any(id >= dims))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>              g_Media     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float>               g_SunVis    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture3D<float4>              g_SpotAccum = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    Texture3D<float4>              g_History   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    StructuredBuffer<SFroxelLight> g_Lights    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    RWTexture3D<float4>            g_LightOut  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    SamplerState                   g_SmpLinear = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
#endif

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
    //    vWindAndJitter.z carries sunScatterScale * sunShaftMod (0.0 on DX12 when Epipolar Volumetric
    //    God Rays handle direct sun in-scattering; sunShaftMod otherwise).
    float sunScatterScale = max(vWindAndJitter.z, 0.0f);
    if (vSunDir.w > 0.5f && sunScatterScale > 0.001f)
    {
        hfloat sunVis = hfloat(saturate(g_SunVis[id]));
        // vSunDir.xyz points from sun toward scene (same direction as photon travel),
        // so forward scatter peaks when viewDir aligns with -vSunDir (looking toward sun)
        hfloat cosTheta = hfloat(dot(viewDir, -vSunDir.xyz));
        hfloat phase1 = min(PhaseDualHG_H(cosTheta, g), hfloat(2.15));
        // Second softer scattering octave keeps dense Zone fog & sun shafts rich instead of flat grey
        hfloat phase2 = min(PhaseHG_H(cosTheta, g * hfloat(0.45)), hfloat(1.0));
        hfloat msWeight = hfloat(vFroxelV2.x) * hfloat(0.42);
        hfloat msSunVis = lerp(sunVis, sqrt(saturate(sunVis)), hfloat(0.35));
        hfloat volMult = lerp(hfloat(1.0), hfloat(vFroxelV2.z), hfloat(0.5));
        sunLight = float3(hfloat3(min(max(vSunColor.rgb, 0.0f), 64.0f)) * (sunVis * phase1 * hfloat(2.8) + msSunVis * phase2 * msWeight) * volMult) * sunScatterScale;
    }

    // 2. Shadowed spotlights accumulated from the live shadow atlas
    dynLight += float3(hfloat3(min(max(g_SpotAccum[id].rgb, 0.0f), 64.0f)) * hfloat(2.1));

    // 3. Dynamic point lights and unshadowed spotlights (campfires, anomalies, lamps, flashes)
    //    Also injects subtle localized volumetric haze around bright point emitters (campfires/anomalies)
    float localDensityBoost = 0.0f;
    uint numLights = uint(vCascadeAndLights.z);
    [loop]
    for (uint i = 0; i < numLights; ++i)
    {
        SFroxelLight L = g_Lights[i];
        float3 toFroxel = worldPos - L.posRange.xyz;
        float distSq = dot(toFroxel, toFroxel);
        float normDistSq = distSq * L.posRange.w;
        bool inRange = (normDistSq < 1.0f);
#ifdef USE_DX12_DXIL
        // Wave-uniform early skip when no froxel in the wave intersects this light's bounding sphere
        if (!WaveActiveAnyTrue(inRange))
            continue;
#endif
        if (!inRange)
            continue;

        float dist = sqrt(max(distSq, 1e-4f));
        float3 lightToFroxel = toFroxel / dist;

        hfloat spotAtten = hfloat(1.0);
        if (L.spotParams.z > 0.5f)
        {
            float c = dot(lightToFroxel, L.dirCone.xyz);
            if (c <= L.dirCone.w)
                continue;
            spotAtten = hfloat(saturate((c - L.dirCone.w) * L.spotParams.x));
            spotAtten *= spotAtten;
        }
        else
        {
            // Campfires / anomalies get localized rising mist/smoke plume density inside their inner core
            float core = saturate(1.0f - normDistSq * 2.5f);
            float plumeNoise = 0.55f + 0.45f * Noise3D(worldPos * 0.65f - float3(0.0f, vAmbientColor.w * 0.9f, 0.0f));
            localDensityBoost += core * core * plumeNoise * 0.0022f;
        }

        hfloat window = hfloat(saturate(1.0f - normDistSq * normDistSq));
        hfloat distAtten = (window * window) / hfloat(1.0f + distSq * 0.45f);
        hfloat phase = (L.spotParams.z > 0.5f)
            ? PhaseSpotDual_H(viewDir, lightToFroxel, g)
            : hfloat(1.0 / (4.0 * FROXEL_PI));

        dynLight += float3(hfloat3(min(max(L.colorVol.rgb, 0.0f), 64.0f)) * (spotAtten * distAtten * phase * hfloat(L.spotParams.y) * hfloat(2.0)));
    }

    // 4. Hemisphere / sky / weather-fog equilibrium scattering.
    // Keep shadowed & overcast fog converging toward the weather preset's fog_color (converted cleanly
    // from sRGB-like weather values) instead of attenuating the scene into dark black soot.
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

    // 5. Temporal reprojection using unjittered froxel center to stabilize jittered shadow & noise samples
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
#ifndef USE_DX12_DXIL
#pragma warning(push)
#pragma warning(disable: 3577)
#endif
                if (!any(isnan(historyRaw)) && !any(isinf(historyRaw)))
#ifndef USE_DX12_DXIL
#pragma warning(pop)
#endif
                {
                    hfloat4 history = hfloat4(clamp(historyRaw, float4(0.0f, 0.0f, 0.0f, 0.0f), float4(64.0f, 64.0f, 64.0f, 8.0f)));
                    // Reduce history weight slightly near edges and on sharp brightness changes to avoid ghosting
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
