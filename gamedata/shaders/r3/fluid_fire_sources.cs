#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 1: Campfire Fuel Injection, Oxygen-Limited Combustion, Radiative &
// Convective Cooling, Thermal Buoyancy, World Wind & Disturbance Forces
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn      : register(t0);
Texture3D<float4>   g_ScalarIn   : register(t1);

RWTexture3D<float4> g_VelOut     : register(u0);
RWTexture3D<float4> g_ScalarOut  : register(u1);
#endif

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   g_VelIn     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float4>   g_ScalarIn  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture3D<float4> g_VelOut    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWTexture3D<float4> g_ScalarOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
#endif

    float dt = vSimParams.x;
    float t  = vSimParams.y;
    float intensity = saturate(vBoxMin.w);
    float emitRadius = max(vBoxMax.w, 0.14f);
    uint  flags = uint(vPassParams.z + 0.5f);
    float seed  = vPassParams.w;

    float4 velData = SanitizeFinite4(g_VelIn.Load(int4(id, 0)),    float4(0.0f, 0.0f, 0.0f, 0.0f));
    float4 sc      = SanitizeFinite4(g_ScalarIn.Load(int4(id, 0)), float4(0.0f, 0.0f, 1.0f, 0.0f));

    float3 vel  = velData.xyz;
    float  temp = max(sc.x, 0.0f);          // Normalized temperature above ambient (1.0 = +1000 K)
    float  fuel = max(sc.y, 0.0f);          // Unburned fuel gas
    float  oxy  = saturate(sc.z);           // Oxygen concentration (1.0 = ambient air)
    float  soot = max(sc.w, 0.0f);          // Carbon soot density

    // Normalized cell coordinates [0..1] and local physical meters relative to base center
    float3 uvw = (float3(id) + 0.5f) * vInvGridDim.xyz;
    float3 boxSize = vBoxMax.xyz - vBoxMin.xyz;
    float3 localM  = float3((uvw.x - 0.5f) * boxSize.x, uvw.y * boxSize.y, (uvw.z - 0.5f) * boxSize.z);

    // Solid bottom ground plane (y == 0)
    if (id.y == 0)
    {
        g_VelOut[id]    = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_ScalarOut[id] = float4(temp * 0.85f, 0.0f, 1.0f, soot * 0.7f);
        return;
    }

    // ------------------------------------------------------------------------
    // 1. Procedural Campfire / Burning Barrel Fuel & Heat Bed Emitter
    // ------------------------------------------------------------------------
    bool isBarrel = ((flags & FLUID_FLAG_BARREL) != 0u);
    float rXZ = length(localM.xz);
    float bedRadius = isBarrel ? (emitRadius * 0.82f) : emitRadius;
    float bedHeight = isBarrel ? 0.24f : 0.19f;
    float bedCenterY = isBarrel ? 0.16f : 0.10f;

    if (intensity > 0.005f && localM.y < bedCenterY + bedHeight * 2.2f && rXZ < bedRadius * 1.45f)
    {
        // Multi-scale turbulent noise creates flickering wood-log jets & braided filaments
        float3 nPos = float3(localM.x * 7.2f, localM.y * 5.2f - t * 2.55f, localM.z * 7.2f)
                    + float3(seed * 17.3f, 0.0f, seed * 31.7f);
        float turb = FluidFbm3D(nPos);
        float filament = pow(max(saturate(turb * 1.15f), 1e-6f), 1.35f);

        // Secondary radial lobes simulate 3-4 crossed campfire logs emitting fuel plumes
        float angle = atan2(localM.z, localM.x) + seed * 6.28318f;
        float logLobes = 0.78f + 0.22f * sin(angle * 3.0f + sin(t * 1.4f + seed) * 0.45f)
                       + 0.14f * cos(angle * 5.0f - t * 1.1f);

        float radialNorm = rXZ / max(bedRadius * logLobes, 0.08f);
        float radialMask = saturate(1.0f - radialNorm * radialNorm);
        radialMask = radialMask * radialMask;

        float dy = (localM.y - bedCenterY) / max(bedHeight, 0.05f);
        float vertMask = exp(-dy * dy * 2.8f) * smoothstep(0.015f, 0.065f, localM.y);

        // Organic pulsing modulation so flames breathe, braid & shed rising wisps
        float flicker = 0.62f + 0.78f * filament;
        float emitMask = radialMask * vertMask * flicker * intensity;

        // Rain slightly dampens exposed open campfires
        float rainDamp = 1.0f - saturate(vWindRain.w) * (isBarrel ? 0.12f : 0.24f);
        emitMask *= rainDamp;

        if (emitMask > 1e-4f)
        {
            // Inject vaporized hydrocarbon fuel gas
            float fuelInject = emitMask * 16.0f * dt;
            fuel = min(fuel + fuelInject, 2.4f);

            // Hot ember bed pre-heats fuel into bright incandescent yellow-white core (~1350-1950 K)
            float targetBedTemp = (1.28f + 0.68f * filament) * intensity * rainDamp;
            temp = max(temp, lerp(temp, targetBedTemp, saturate(emitMask * 20.0f * dt)));

            // Upward thermal draft + turbulent radial swirl from heated logs
            float swirlAngle = angle + 1.5707963f;
            float swirlMag = (turb - 0.5f) * 0.95f * emitMask;
            vel.x += cos(swirlAngle) * swirlMag * dt * 9.0f;
            vel.z += sin(swirlAngle) * swirlMag * dt * 9.0f;
            vel.y += (0.65f + 1.15f * filament) * emitMask * dt * 7.2f;
        }
    }

    // ------------------------------------------------------------------------
    // 2. Oxygen-Limited Combustion (Fuel + O2 -> Heat + Thermal Expansion + Soot)
    // ------------------------------------------------------------------------
    float burnRate    = vCombustParams.x;
    float heatRelease = vCombustParams.y;

    // Ignition gate (~560 K = T_norm 0.26; full rate above ~1050 K = T_norm 0.75)
    float arrhenius = smoothstep(0.22f, 0.76f, temp);
    // Stoichiometric limiter: combustion stops wherever oxygen is locally depleted,
    // forcing fuel to rise & curl outward until it entrains fresh surrounding air!
    float stoichAvail = min(fuel, oxy * 0.78f);
    float burn = stoichAvail * burnRate * arrhenius * dt;
    burn = min(burn, min(fuel, oxy * 0.85f));

    fuel = max(fuel - burn, 0.0f);
    oxy  = saturate(oxy - burn * 1.15f);
    temp += burn * heatRelease;

    // Fuel-rich incomplete combustion generates glowing carbon soot filaments
    // (balanced for clean wood-fire smoke haze rather than heavy black oil smoke)
    float richness = saturate(fuel / max(oxy + 0.06f, 0.06f));
    float sootProd = burn * (0.18f + 0.48f * richness);
    soot += sootProd;

    // High-temperature soot oxidation in oxygen-rich zones keeps flames luminous & crisp
    // while cooled soot above forms light warm-lit rising smoke wisps
    float sootOxidize = soot * smoothstep(0.80f, 1.50f, temp) * oxy * 2.25f * dt;
    soot = max(soot - sootOxidize, 0.0f);

    // Thermal expansion divergence source (hot expanding combustion gases push outward!)
    // Packed into vel.w for the Divergence + Pressure Projection passes.
    float thermalExpansion = (burn / max(dt, 1e-4f)) * 0.56f;

    // ------------------------------------------------------------------------
    // 3. Radiative (Stefan-Boltzmann T^4) & Convective Cooling
    // ------------------------------------------------------------------------
    float radCoeff  = vCombustParams.z;
    float convCoeff = vCombustParams.w;

    float tempK_k = (FLUID_T_AMBIENT + temp * FLUID_T_SCALE) * 0.001f; // Kelvin / 1000
    float ambK_k  = FLUID_T_AMBIENT * 0.001f;
    float t4      = tempK_k * tempK_k;
    t4 = t4 * t4;
    float amb4    = ambK_k * ambK_k;
    amb4 = amb4 * amb4;

    // Stefan-Boltzmann radiative loss strongly cools hottest tips (realistic flame height)
    float dT_rad  = radCoeff * max(t4 - amb4, 0.0f) * dt;
    // Convective cooling + rain mist cooling
    float rainCool = 1.0f + saturate(vWindRain.w) * 0.35f;
    float dT_conv = convCoeff * rainCool * temp * dt;

    temp = max(temp - dT_rad - dT_conv, 0.0f);
    temp = min(temp, 2.65f); // Cap around ~2950 K for FP16 stability

    // Gentle oxygen entrainment from ambient air & soot dissipation near outer borders
    float edgeDistXZ = max(abs(uvw.x - 0.5f), abs(uvw.z - 0.5f)) * 2.0f; // 0 center .. 1 border
    float borderMask = saturate(max((edgeDistXZ - 0.76f) / 0.24f, (uvw.y - 0.84f) / 0.16f));

    // Ambient oxygen slowly replenishes everywhere & snaps to 1.0 at open borders
    float oxyReplenish = (0.35f + 8.5f * borderMask) * dt;
    oxy = saturate(lerp(oxy, 1.0f, saturate(oxyReplenish)));

    // Gentle soot dispersion + soft fade at top/sides so smoke never pools against AABB lid
    float sootFade = (0.28f + 5.5f * borderMask) * dt;
    soot = max(soot * saturate(1.0f - sootFade), 0.0f);
    soot = min(soot, 3.0f);

    // ------------------------------------------------------------------------
    // 4. Thermal Buoyancy, Soot Weight, World Wind & Shockwave Disturbance
    // ------------------------------------------------------------------------
    float buoyancy = vSimParams.w;
    // Boussinesq approximation: hot gases rise strongly, cool dense soot weighs down slightly
    float fy = buoyancy * temp - 0.16f * soot;
    vel.y += fy * dt;

    // Height-profiled world wind (anchored near logs/ground, bends rising flames & smoke!)
    float windHeightProfile = smoothstep(0.06f, 0.42f, uvw.y);
    float2 windTargetXZ = vWindRain.xz * windHeightProfile;
    vel.xz += (windTargetXZ - vel.xz * 0.22f) * (1.65f * windHeightProfile * dt);

    // Optional explosion / player shockwave velocity impulse (zero-vector guarded against NaN)
    if (vDisturbPos.w > 0.001f)
    {
        float3 toCell = uvw - vDisturbPos.xyz;
        float distSq = dot(toCell, toCell);
        float impulse = exp(-distSq * 14.0f) * vDisturbPos.w;
        float3 dVec = toCell + float3(0.0f, 0.15f, 0.0f);
        float dLen = length(dVec);
        float3 dir = (dLen > 1e-4f) ? (dVec / dLen) : float3(0.0f, 1.0f, 0.0f);
        vel += dir * impulse * dt * 12.0f;
    }

    // Mild viscous damping prevents energy runaway on long-running campfires
    vel *= saturate(1.0f - 0.35f * dt);

    // Barrel rim collar keeps lower barrel fire velocity channelled upward inside the drum
    if (isBarrel && localM.y < 0.28f && rXZ > bedRadius * 1.08f)
    {
        vel *= 0.25f;
        fuel *= 0.5f;
    }

    g_VelOut[id]    = SanitizeFinite4(float4(vel, thermalExpansion), float4(0.0f, 0.0f, 0.0f, 0.0f));
    g_ScalarOut[id] = SanitizeFinite4(float4(temp, fuel, oxy, soot), float4(0.0f, 0.0f, 1.0f, 0.0f));
}
