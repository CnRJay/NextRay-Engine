#include "fluid_fire_common.hlsli"

// ============================================================================
// Dual-Phase Physical Source & Chemistry Shader (MAC Staggered + Solid Obstacles)
//   Phase 0 (vPassParams.x < 0.5): Pre-Advection Fuel/Heat/Jet Injection,
//                                  Buoyancy, Sheltered Wind, Shockwave & Solid Clamp
//   Phase 1 (vPassParams.x >= 0.5): Post-Advection Oxygen-Limited Combustion,
//                                   Soot Chemistry, Radiative/Convective Cooling,
//                                   Border Attenuation & Zero-Lag Thermal Expansion
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn      : register(t0);
Texture3D<float4>   g_ScalarIn   : register(t1);
Texture3D<float>    g_Solid      : register(t2);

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
    Texture3D<float>    g_Solid     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWTexture3D<float4> g_VelOut    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    RWTexture3D<float4> g_ScalarOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
#endif

    float dt        = vSimParams.x;
    float t         = vSimParams.y;
    float intensity = saturate(vBoxMin.w);
    float emitRadius = max(vBoxMax.w, 0.04f);
    bool  postAdvect = (vPassParams.x >= 0.5f);
    uint  flags     = uint(vPassParams.z + 0.5f);
    float seed      = vPassParams.w;
    bool  isBarrel  = ((flags & FLUID_FLAG_BARREL) != 0u);
    bool  isJet     = ((flags & FLUID_FLAG_JET) != 0u);

    float4 velData = SanitizeFinite4(g_VelIn.Load(int4(id, 0)),    float4(0.0f, 0.0f, 0.0f, 0.0f));
    float4 sc      = SanitizeFinite4(g_ScalarIn.Load(int4(id, 0)), float4(0.0f, 0.0f, 1.0f, 0.0f));

    bool solidC = IsSolidCell(g_Solid, id, dim);
    bool solidL = IsSolidCell(g_Solid, id - int3(1, 0, 0), dim);
    bool solidD = IsSolidCell(g_Solid, id - int3(0, 1, 0), dim);
    bool solidB = IsSolidCell(g_Solid, id - int3(0, 0, 1), dim);

    // Solid cells hold zero scalars and zero face velocities on all bordering faces
    if (solidC)
    {
        g_VelOut[id]    = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_ScalarOut[id] = float4(0.0f, 0.0f, 1.0f, 0.0f);
        return;
    }

    float3 vel  = velData.xyz;
    float  temp = max(sc.x, 0.0f);
    float  fuel = max(sc.y, 0.0f);
    float  oxy  = saturate(sc.z);
    float  soot = max(sc.w, 0.0f);

    float3 uvw     = (float3(id) + 0.5f) * vInvGridDim.xyz;
    float3 boxSize = vBoxMax.xyz - vBoxMin.xyz;
    float3 localM  = float3((uvw.x - 0.5f) * boxSize.x, uvw.y * boxSize.y, (uvw.z - 0.5f) * boxSize.z);

    float moisture     = saturate(vWindRain.w);        // Stateful per-fire fuel moisture [0..1]
    float rainExposure = saturate(vExtraParams.y);     // rainDensity * skyExposure [0..1]
    float maxSpeed     = max(vExtraParams.w, 8.0f);

    if (!postAdvect)
    {
        if (isBarrel)
        {
            // Hot gas is thick: viscosity and heat diffusion smooth out detail below about a centimetre
            float hotK = (FLUID_T_AMBIENT + temp * FLUID_T_SCALE) / 300.0f;
            float k = 1.6e-5f * pow(hotK, 1.7f) * dt * vInvGridDim.w * vInvGridDim.w;
            float3 lapV = float3(0.0f, 0.0f, 0.0f);
            float4 lapS = float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int3 offs[6] = { int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0), int3(0, -1, 0), int3(0, 0, 1), int3(0, 0, -1) };
            [unroll]
            for (int i = 0; i < 6; ++i)
            {
                int3 c = id + offs[i];
                if (any(c < 0) || any(c >= dim) || IsSolidCell(g_Solid, c, dim))
                    continue;
                lapV += g_VelIn.Load(int4(c, 0)).xyz - velData.xyz;
                lapS += g_ScalarIn.Load(int4(c, 0)) - sc;
            }
            vel += lapV * min(k * 1.27f, 0.12f);
            sc  += lapS * min(k * 1.76f, 0.12f);
            temp = max(sc.x, 0.0f);
            fuel = max(sc.y, 0.0f);
            oxy  = saturate(sc.z);
            soot = max(sc.w, 0.0f);
        }
        // ====================================================================
        // PHASE 0: Pre-Advection Fuel/Heat/Jet Injection & External Forces
        // ====================================================================
        float dryFactor = 1.0f - 0.72f * moisture;

        if (isJet)
        {
            // Pressurized directional gas jet nozzle (high-momentum premixed fuel stream)
            float3 jetDir = vJetParams.xyz;
            float jdLen = length(jetDir);
            jetDir = (jdLen > 1e-4f) ? (jetDir / jdLen) : float3(1.0f, 0.0f, 0.0f);
            float jetSpeed = max(vJetParams.w, 4.0f);

            // Nozzle origin sits 16% inside the upwind/inlet side and 24% above the floor
            float3 nozzleWorld = 0.5f * (vBoxMin.xyz + vBoxMax.xyz) - jetDir * (0.34f * min(boxSize.x, boxSize.z));
            nozzleWorld.y = vBoxMin.y + 0.24f * boxSize.y;

            float3 cellWorld = vBoxMin.xyz + uvw * boxSize;
            float3 rel = cellWorld - nozzleWorld;
            float axial = dot(rel, jetDir);
            float3 radialVec = rel - jetDir * axial;
            float rPerp = length(radialVec);

            float nozzleRad = clamp(emitRadius, 0.035f, 0.12f);
            if (intensity > 0.005f && axial > -0.05f && axial < 0.24f && rPerp < nozzleRad * 1.65f)
            {
                float axialMask  = smoothstep(-0.04f, 0.02f, axial) * (1.0f - smoothstep(0.08f, 0.22f, axial));
                float radialMask = saturate(1.0f - (rPerp / nozzleRad) * (rPerp / nozzleRad));
                float jetMask    = axialMask * radialMask * intensity;

                if (jetMask > 1e-4f)
                {
                    // Mild shear perturbation triggers natural Kelvin-Helmholtz roll-up downstream
                    float3 nPos = cellWorld * 11.0f - jetDir * (t * 9.5f) + float3(seed * 19.1f, 0.0f, seed * 7.3f);
                    float shearNoise = (FluidNoise3D(nPos) - 0.5f) * 2.0f;

                    float blendRate = 1.0f - exp(-48.0f * jetMask * dt);
                    float3 targetVel = jetDir * (jetSpeed * (0.94f + 0.08f * shearNoise));
                    targetVel.y += shearNoise * 0.45f * smoothstep(0.04f, 0.18f, axial);
                    vel = lerp(vel, targetVel, blendRate);

                    // High-density pressurized fuel gas + ignition pilot heat at nozzle rim
                    fuel = min(fuel + jetMask * 26.0f * dt, 2.8f);
                    float pilotTemp = 1.45f * intensity;
                    temp = max(temp, lerp(temp, pilotTemp, 1.0f - exp(-24.0f * jetMask * dt)));
                    // Keep core partially premixed so blue CH/C2 combustion stays locked to the nozzle
                    oxy  = lerp(oxy, 0.88f, 1.0f - exp(-12.0f * jetMask * dt));
                }
            }
        }
        else
        {
            // Campfire / Burning Barrel Fuel & Ember Bed Emitter
            float rXZ        = length(localM.xz);
            float bedRadius  = isBarrel ? (emitRadius * 0.95f) : (emitRadius * 1.2f);
            float bedHeight  = isBarrel ? 0.076f : 0.18f;
            float bedCenterY = isBarrel ? 0.16f : 0.10f;

            if (intensity > 0.005f && localM.y < bedCenterY + bedHeight * 2.2f && rXZ < bedRadius * 1.45f)
            {
                float3 nPos = float3(localM.x * 15.0f, localM.y * 7.5f - t * 3.0f, localM.z * 15.0f)
                            + float3(seed * 17.3f, t * 0.6f, seed * 31.7f);
                float turb = FluidFbm3D(nPos);
                float filament = smoothstep(0.45f, 0.61f, turb);
                // Whole-fire puffing at ~2.2 Hz
                float puff = 1.0f + 0.35f * sin(t * 13.8f + seed * 6.28f + sin(t * 3.1f) * 1.3f);

                float angle = atan2(localM.z, localM.x) + seed * 6.28318f;
                float logLobes = 0.78f + 0.22f * sin(angle * 3.0f + sin(t * 1.4f + seed) * 0.45f)
                               + 0.14f * cos(angle * 5.0f - t * 1.1f);

                float radialNorm = rXZ / max(bedRadius * logLobes, 0.08f);
                float radialMask = saturate(1.0f - radialNorm * radialNorm);
                radialMask = pow(max(radialMask, 1e-5f), 0.6f);

                float dy = (localM.y - bedCenterY) / max(bedHeight, 0.05f);
                float vertMask = (isBarrel ? 1.1f : 1.0f) * exp(-dy * dy * 2.9f) * smoothstep(0.015f, 0.060f, localM.y);

                float flicker  = (0.06f + 1.25f * filament) * puff;
                float emitMask = radialMask * vertMask * flicker * intensity * dryFactor;

                if (emitMask > 1e-4f)
                {
                    float fuelInject = emitMask * pow(max(radialMask, 1e-5f), 2.0f) * (isBarrel ? 15.0f : 12.0f) * dt;
                    fuel = min(fuel + fuelInject, 1.5f);
                    oxy *= exp(-5.0f * emitMask * dt); // wood gas displaces air

                    // Wetter fuel burns cooler and dimmer (exact dt-invariant exponential approach)
                    float wetTempScale  = 1.0f - 0.34f * moisture;
                    float targetBedTemp = (1.55f + 0.75f * filament) * intensity * wetTempScale;
                    float tempAlpha     = 1.0f - exp(-22.0f * emitMask * dt);
                    temp = max(temp, lerp(temp, targetBedTemp, tempAlpha));

                    float swirlAngle = angle + 1.5707963f;
                    float swirlMag   = (turb - 0.5f) * 1.05f * emitMask;
                    // Random sideways kicks tear the flame into tongues; faded out for wet, weak fires
                    float kick = (isBarrel ? 11.9f : 11.0f) * dt * radialMask * intensity * saturate(1.0f - 1.4f * moisture);
                    float kickX = (FluidNoise3D(nPos * 0.6f + 31.0f) - 0.5f) * kick;
                    float kickZ = (FluidNoise3D(nPos * 0.6f + 77.0f) - 0.5f) * kick;
                    vel.x += cos(swirlAngle) * swirlMag * dt * 8.5f + kickX;
                    vel.z += sin(swirlAngle) * swirlMag * dt * 8.5f + kickZ;
                    vel.y += (0.58f + 1.05f * filament) * emitMask * dt * (isBarrel ? 6.8f : 5.0f);
                }
            }
        }

        // Boussinesq Thermal Buoyancy applied cleanly to bottom Y-face v(i, j-1/2, k)
        float buoyancy = vSimParams.w * (isBarrel ? 1.17f : 0.82f); // look tuning at r4_fluid_fire_buoyancy default
        float4 scBelow = SanitizeFinite4(LoadClamped4(g_ScalarIn, id - int3(0, 1, 0), dim), float4(0.0f, 0.0f, 1.0f, 0.0f));
        float tempFaceY = solidD ? temp : 0.5f * (temp + max(scBelow.x, 0.0f));
        float sootFaceY = solidD ? soot : 0.5f * (soot + max(scBelow.w, 0.0f));
        float fy = buoyancy * tempFaceY - 0.14f * sootFaceY;
        vel.y += fy * dt;

        // Height-profiled wall-sheltered world wind (anchored near fuel bed, bends rising plume)
        float windHeightProfile = isJet ? smoothstep(0.18f, 0.70f, uvw.y) : smoothstep(0.06f, 0.42f, uvw.y);
        float2 windTargetXZ = vWindRain.xz * windHeightProfile;
        vel.xz += (windTargetXZ - vel.xz * 0.20f) * (1.75f * windHeightProfile * dt);

        // Explosion / player shockwave velocity impulse (zero-vector guarded)
        if (vDisturbPos.w > 0.001f)
        {
            float3 toCell = uvw - vDisturbPos.xyz;
            float distSq  = dot(toCell, toCell);
            float impulse = exp(-distSq * 14.0f) * vDisturbPos.w;
            float3 dVec   = toCell + float3(0.0f, 0.15f, 0.0f);
            float dLen    = length(dVec);
            float3 dir    = (dLen > 1e-4f) ? (dVec / dLen) : float3(0.0f, 1.0f, 0.0f);
            vel += dir * impulse * dt * 12.0f;
        }

        // Exact dt-invariant viscous damping
        vel *= exp(-0.32f * dt);

        // Enforce MAC no-penetration on solid-adjacent faces
        if (solidL) vel.x = 0.0f;
        if (solidD) vel.y = 0.0f;
        if (solidB) vel.z = 0.0f;

        float speed = length(vel);
        if (speed > maxSpeed)
            vel *= (maxSpeed / speed);

        g_VelOut[id]    = SanitizeFinite4(float4(vel, 0.0f), float4(0.0f, 0.0f, 0.0f, 0.0f));
        g_ScalarOut[id] = SanitizeFinite4(float4(temp, fuel, oxy, soot), float4(0.0f, 0.0f, 1.0f, 0.0f));
        return;
    }

    // ========================================================================
    // PHASE 1: Post-Advection Oxygen-Limited Combustion, Cooling & Expansion
    // Runs immediately before Divergence + Pressure Projection (zero expansion lag!)
    // ========================================================================
    float burnRate    = vCombustParams.x * (1.0f - 0.25f * moisture);
    float heatRelease = vCombustParams.y * (1.0f - 0.18f * moisture);

    // Ignition gate (~540 K = T_norm 0.24; full rate above ~1040 K = T_norm 0.74)
    float arrhenius   = smoothstep(0.22f, 0.74f, temp);
    float stoichAvail = min(fuel, oxy * 0.78f);
    float burn        = stoichAvail * burnRate * arrhenius * dt;
    burn = min(burn, min(fuel, oxy * 0.85f));

    fuel  = max(fuel - burn, 0.0f);
    oxy   = saturate(oxy - burn * 1.15f);
    temp += burn * heatRelease;

    // Fuel-rich incomplete combustion generates crisp carbon soot filaments;
    // damp wood emits slightly more smoke per unit burn while jets produce clean soot downstream
    float richness = saturate(fuel / max(oxy + 0.05f, 0.05f));
    float jetSootBias = isJet ? smoothstep(0.18f, 0.85f, 1.0f - oxy) : 1.0f;
    float sootProd = burn * (0.14f + 0.36f * richness + 0.18f * moisture) * (isJet ? (0.35f + 0.65f * jetSootBias) : 1.0f);
    soot += sootProd;

    // Stronger high-temperature soot oxidation in oxygen-rich flame cores keeps flames crisp
    // and luminous while clean billowing dark smoke forms right at the cooling flame tips
    float sootOxidize = soot * smoothstep(0.82f, 1.50f, temp) * oxy * 2.85f * dt;
    soot = max(soot - sootOxidize, 0.0f);

    // Zero-lag thermal expansion divergence source packed into vel.w for Divergence pass
    float expansionScale = max(vExtraParams.x, 0.0f);
    float thermalExpansion = (burn / max(dt, 1e-4f)) * expansionScale;

    // Stefan-Boltzmann Radiative (T^4) + Convective Cooling (exact dt scaling)
    float radCoeff  = vCombustParams.z * (isBarrel ? 2.18f : 2.6f);
    float convCoeff = vCombustParams.w;

    float tempK_k = (FLUID_T_AMBIENT + temp * FLUID_T_SCALE) * 0.001f;
    float ambK_k  = FLUID_T_AMBIENT * 0.001f;
    float t4      = tempK_k * tempK_k;
    t4 = t4 * t4;
    float amb4    = ambK_k * ambK_k;
    amb4 = amb4 * amb4;

    float dT_rad   = radCoeff * max(t4 - amb4, 0.0f) * dt;
    float rainCool = 1.0f + rainExposure * 0.40f;
    float dT_conv  = convCoeff * rainCool * temp * dt;

    temp = max(temp - dT_rad - dT_conv, 0.0f);
    temp = min(temp, 2.65f);

    // Gentle open-boundary oxygen entrainment & smooth border attenuation (prevents hard AABB edge clipping under wind)
    float edgeDistXZ = max(abs(uvw.x - 0.5f), abs(uvw.z - 0.5f)) * 2.0f;
    float borderMask = saturate(max((edgeDistXZ - 0.80f) / 0.20f, (uvw.y - 0.86f) / 0.14f));

    oxy  = saturate(lerp(oxy, 1.0f, 1.0f - exp(-(0.36f + 9.0f * borderMask) * dt)));
    soot = clamp(soot * exp(-(0.26f + 6.0f * borderMask) * dt), 0.0f, 3.0f);
    if (borderMask > 0.001f)
    {
        // Smoothly cool/extinguish hot wind-blown tongues just before the domain wall
        float edgeDecay = exp(-4.5f * borderMask * dt);
        temp *= edgeDecay;
        fuel *= edgeDecay;
    }

    if (solidL) vel.x = 0.0f;
    if (solidD) vel.y = 0.0f;
    if (solidB) vel.z = 0.0f;

    g_VelOut[id]    = SanitizeFinite4(float4(vel, thermalExpansion), float4(0.0f, 0.0f, 0.0f, 0.0f));
    g_ScalarOut[id] = SanitizeFinite4(float4(temp, fuel, oxy, soot), float4(0.0f, 0.0f, 1.0f, 0.0f));
}
