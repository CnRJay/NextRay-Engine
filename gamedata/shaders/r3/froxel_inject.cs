#include "froxel_common.hlsli"

#ifndef USE_DX12_BINDLESS
Texture2D<float4>              g_WindField : register(t0);
StructuredBuffer<SFroxelLight> g_Lights    : register(t1);
SamplerState                   g_SmpLinear : register(s0);
RWTexture3D<float4>            g_MediaOut  : register(u0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint3 dims = uint3(vGridParams.xyz);
    if (any(id >= dims))
        return;

#ifdef USE_DX12_BINDLESS
    RWTexture3D<float4> g_MediaOut  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    SamplerState        g_SmpLinear = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
#endif

    float jitter = FroxelIGN(id, vWindAndJitter.w);
    float3 worldPos = FroxelToWorldPos(id, jitter);

    // Sample live 256x256 GPU wind-field + blast/anomaly shockwave simulation
    float2 localWindBend = float2(0.0f, 0.0f);
    float localShockCrush = 0.0f;
    if (vWindFieldOrigin.w > 0.5f)
    {
#ifdef USE_DX12_BINDLESS
        Texture2D<float4> g_WindField = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
#endif
        float2 wUV = (worldPos.xz - vWindFieldOrigin.xy) * vWindFieldOrigin.z + 0.5f;
        if (all(wUV >= 0.01f) && all(wUV <= 0.99f))
        {
            float4 wf = g_WindField.SampleLevel(g_SmpLinear, wUV, 0.0f);
            float groundWeight = exp(-max(worldPos.y - (vCameraPos.y - 2.0f), 0.0f) * 0.08f);
            localWindBend = wf.xy * groundWeight;
            localShockCrush = saturate(wf.z) * groundWeight;
        }
    }

    // Base weather fog density scaled into physically balanced extinction units (1/m)
    // Scale by fog_density / fog_far and Atmospherics ssfx_fog_scattering hookup
    float envFog = clamp(vFogParams.x, 0.0f, 2.0f);
    float fogFar = max(vFogParams.z, 50.0f);
    float weatherFogRate = clamp(envFog / fogFar, 0.0f, 0.015f);
    float rainRaw = saturate(vFogParams.w);
    float fogScatterHook = lerp(1.0f, vFroxelV2.w, 0.45f);
    // Heavy storms create genuine atmospheric downpour haze and rolling visibility squalls,
    // while crystal-clear mornings stay clean instead of adding a milky veil over combine_1's distance fog.
    float rainExtinction = rainRaw * 0.0014f + rainRaw * rainRaw * 0.0085f;
    float baseExtinction = (0.00010f + weatherFogRate * 0.32f + rainExtinction) * vFogColor.w * fogScatterHook;

    // Height-stratified valley & swamp mist (world elevation + camera-relative ground hug)
    float relHeight = worldPos.y - (vCameraPos.y - 1.6f);
    float heightFalloff = exp(-max(relHeight, -4.0f) * 0.045f);
    heightFalloff = clamp(heightFalloff, 0.15f, 1.35f);

    // Animated 3D curl-advected wind mist pockets + valley/swamp low-lying fog banks
    float windSpeed = clamp(vHemiColor.w * 0.08f, 0.15f, 1.5f) * (1.0f + rainRaw * 1.4f);
    float3 windDrift = float3(vWindAndJitter.x, 0.08f + rainRaw * 0.15f, vWindAndJitter.y) * (vAmbientColor.w * windSpeed);
    float3 samplePos = worldPos - float3(localWindBend.x, localShockCrush * 0.65f, localWindBend.y) * 2.2f;
    float n = Fbm3D(samplePos * 0.045f + windDrift);
    float valleyNoise = Fbm3D(samplePos * float3(0.018f, 0.055f, 0.018f) + windDrift * 0.65f + float3(5.3f, 0.0f, 11.7f));
    float valleyLayer = exp(-max(relHeight + 0.8f, 0.0f) * 0.22f) * smoothstep(0.35f, 0.80f, valleyNoise);
    float mistDriver = saturate(weatherFogRate * 165.0f + rainRaw * 1.35f);
    float valleyMist = valleyLayer * vFroxelV2.y * (0.00025f + mistDriver * 0.0016f + weatherFogRate * 0.42f + rainRaw * 0.0012f) * vFogColor.w;
    float gustDensityBoost = 1.0f + length(localWindBend) * 0.14f + localShockCrush * 0.45f;
    float noiseMod = lerp(0.68f - rainRaw * 0.12f, 1.42f + rainRaw * 0.35f, n) * gustDensityBoost;

    // Soft near-camera fade so fog never muddies weapon HUD / immediate foreground
    float camDist = length(worldPos - vCameraPos.xyz);
    float nearFade = smoothstep(0.6f, 4.5f, camDist);

    float extinction = (baseExtinction * heightFalloff * noiseMod + valleyMist) * nearFade;

    // Scattering albedo tinted subtly toward weather fog color
    float3 albedo = lerp(float3(0.88f, 0.90f, 0.92f), saturate(vFogColor.rgb * 1.15f + 0.15f), 0.45f);

    // Localized 3D Volumetric Smoke Plumes (explicit 4-bit spotParams.w tagged campfires/burners/explosions) & Anomaly Mist
    uint numLights = min((uint)(vCascadeAndLights.z + 0.5f), 64u);
    if (numLights > 0u && camDist < 85.0f)
    {
#ifdef USE_DX12_BINDLESS
        StructuredBuffer<SFroxelLight> g_Lights = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
#endif
        static const uint FL_CAMPFIRE  = 2u;
        static const uint FL_EXPLOSION = 4u;
        static const uint FL_BURNER    = 8u;

        float localExt = 0.0f;
        float3 localTint = float3(0.0f, 0.0f, 0.0f);
        float tintWeight = 0.0f;
        float tSec = vAmbientColor.w;
        bool allowLegacyHeuristic = (vSunCascadeUVClip.z > 0.5f);

        [loop]
        for (uint li = 0u; li < numLights; ++li)
        {
            SFroxelLight L = g_Lights[li];
            // Only point lights (campfires, burners, explosions, electro/chemical/gravitational anomalies)
            if (L.spotParams.z > 0.5f)
                continue;

            float3 d = worldPos - L.posRange.xyz;
            float range = max(L.colorVol.w, 1.0f);
            float maxHoriz = min(range * 0.60f, 5.2f);
            if (dot(d.xz, d.xz) > (maxHoriz * maxHoriz * 2.25f) || d.y < -2.2f || d.y > 6.8f)
                continue;

            float3 lc = L.colorVol.rgb;
            float maxC = max(lc.r, max(lc.g, lc.b));
            if (maxC < 0.08f)
                continue;

            // Decode unified 4-bit SFroxelLightGPU::spotParams.w tag mask
            uint tagBits = asuint(L.spotParams.w);
            bool isCampfire  = (tagBits & FL_CAMPFIRE)  != 0u;
            bool isExplosion = (tagBits & FL_EXPLOSION) != 0u;
            bool isBurner    = (tagBits & FL_BURNER)    != 0u;
            bool isLegacyFire = allowLegacyHeuristic && ((tagBits & (FL_CAMPFIRE | FL_EXPLOSION | FL_BURNER)) == 0u) &&
                                (lc.r > lc.g * 1.18f && lc.r > lc.b * 1.65f);

            // 1. Tagged campfire / burner (or opt-in legacy fire heuristic) -> rising wind-bent 3D volumetric smoke plume
            if ((isCampfire || isBurner || isLegacyFire) && d.y > 0.35f && d.y < 6.4f)
            {
                float hNorm = saturate((d.y - 0.35f) / 6.05f);
                float2 windDriftXZ = (vWindAndJitter.xy * clamp(vHemiColor.w * 0.12f, 0.15f, 1.2f) + localWindBend * 0.55f) * (hNorm * 1.95f);
                float2 relXZ = d.xz - windDriftXZ;
                float plumeRad = lerp(isBurner ? 0.55f : 0.42f, isBurner ? 2.15f : 1.85f, hNorm);
                float radial = 1.0f - saturate(length(relXZ) / plumeRad);
                if (radial > 0.01f)
                {
                    float riseSpeed = isBurner ? 1.25f : 0.85f;
                    float billow = Fbm3D(worldPos * 0.75f - float3(vWindAndJitter.x * 0.4f, tSec * riseSpeed, vWindAndJitter.y * 0.4f));
                    float vertEnv = smoothstep(0.0f, 0.22f, hNorm) * (1.0f - smoothstep(0.45f, 1.0f, hNorm));
                    float plume = radial * radial * vertEnv * smoothstep(0.30f, 0.84f, billow);
                    float densityGain = isBurner ? 0.017f : 0.013f;
                    float addE = plume * densityGain * clamp(vFogColor.w, 0.5f, 1.8f);
                    float3 smokeCol = isBurner ? float3(0.92f, 0.82f, 0.74f) : float3(0.86f, 0.87f, 0.90f);
                    localExt += addE;
                    localTint += smokeCol * addE;
                    tintWeight += addE;
                }
            }
            // 2. Tagged explosion light -> warm expanding blast dust & soot haze
            else if (isExplosion)
            {
                float blastRad = clamp(range * 0.55f, 1.8f, 5.2f);
                float dist = length(d * float3(1.0f, 0.85f, 1.0f));
                if (dist < blastRad)
                {
                    float falloff = 1.0f - saturate(dist / blastRad);
                    float dust = Fbm3D(worldPos * 0.55f - float3(0.0f, tSec * 1.15f, 0.0f));
                    float addE = falloff * falloff * smoothstep(0.20f, 0.85f, dust) * 0.024f * clamp(vFogColor.w, 0.5f, 1.8f);
                    localExt += addE;
                    localTint += float3(0.94f, 0.82f, 0.68f) * addE;
                    tintWeight += addE;
                }
            }
            // 3. Vivid cyan/green/violet anomaly light -> swirling localized 3D anomaly mist pocket
            else if (!(isCampfire || isBurner || isExplosion) &&
                     (lc.b > lc.r * 1.45f || (lc.g > lc.r * 1.28f && lc.g > lc.b * 1.25f)))
            {
                float anomRad = clamp(range * 0.36f, 1.2f, 3.6f);
                float dist = length(d * float3(1.0f, 1.35f, 1.0f));
                if (dist < anomRad)
                {
                    float falloff = 1.0f - saturate(dist / anomRad);
                    float swirl = Fbm3D(worldPos * 0.65f + float3(tSec * 0.25f, -tSec * 0.35f, -tSec * 0.20f));
                    float pocket = falloff * falloff * smoothstep(0.25f, 0.85f, swirl);
                    float addE = pocket * 0.028f * clamp(vFogColor.w, 0.5f, 1.8f);
                    float3 normTint = saturate(lc / max(maxC, 0.01f) * 0.75f + 0.25f);
                    localExt += addE;
                    localTint += normTint * addE;
                    tintWeight += addE;
                }
            }
        }

        if (localExt > 1e-5f)
        {
            localExt *= nearFade;
            float3 avgTint = localTint / max(tintWeight, 1e-5f);
            float blendT = saturate(localExt / max(extinction + localExt, 1e-5f));
            albedo = lerp(albedo, avgTint, blendT * 0.65f);
            extinction += min(localExt, 0.085f);
        }
    }

    g_MediaOut[id] = float4(albedo, extinction);
}
