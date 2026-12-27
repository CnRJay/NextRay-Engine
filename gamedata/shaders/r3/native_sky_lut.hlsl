// ============================================================================
// NextRay-Engine — Wave 5.3a (Part D.1) Hillaire (sebh) 4-LUT Atmosphere CS
//   1. CSTransmittance    : 256x64   RGBA16F
//   2. CSMultiScattering  : 32x32    RGBA16F
//   3. CSSkyView          : 192x108  RGBA16F
//   4. CSAerialPerspective: 32x32x32 RGBA16F
// All 6 upstream sebh bug fixes baked in (NaN guard, space-miss alpha=0,
// exact sub-texel UVs, F_ms clamp, unit E=1 LUTs, +11m below-ground clamp).
// ============================================================================

#include "native_sky_common.hlsli"

// ============================================================================
// 1. Transmittance LUT (256x64)
// Bindless slots: [0] = uTransmittance (RWTexture2D<float4>)
// ============================================================================
[numthreads(8, 8, 1)]
void CSTransmittance(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= uint(SKY_TRANS_W) || dtid.y >= uint(SKY_TRANS_H))
        return;

    RWTexture2D<float4> uTrans = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];

    float2 uv = (float2(dtid.xy) + 0.5f) / float2(SKY_TRANS_W, SKY_TRANS_H);
    float r, mu;
    SkyUvToTransmittanceParams(uv, r, mu);

    float3 ro = float3(0.0f, r, 0.0f);
    float sinTheta = sqrt(max(1.0f - mu * mu, 0.0f));
    float3 rd = float3(sinTheta, mu, 0.0f);

    float tMax = SkyRaySphereDist(ro, rd, SKY_TOP_RADIUS);
    if (tMax <= 0.0f)
    {
        uTrans[dtid.xy] = float4(1.0f, 1.0f, 1.0f, 1.0f);
        return;
    }

    const uint kSteps = 40u;
    float dt = tMax / float(kSteps);
    float3 opticalDepth = float3(0.0f, 0.0f, 0.0f);

    [loop]
    for (uint i = 0u; i < kSteps; ++i)
    {
        float t = (float(i) + 0.5f) * dt;
        float3 p = ro + rd * t;
        float pR = max(length(p), SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
        SMediaSample m = SkySampleMedium(pR - SKY_BOTTOM_RADIUS);
        opticalDepth += m.extinction * dt;
    }

    float3 trans = exp(-opticalDepth);
    uTrans[dtid.xy] = float4(trans, 1.0f);
}

// ============================================================================
// 2. Multi-Scattering LUT (32x32)
// Bindless slots:
//   [0] = tTransmittance (Texture2D<float4>)
//   [1] = uMultiScatter  (RWTexture2D<float4>)
//   [2] = sLinearClamp   (SamplerState)
// ============================================================================
[numthreads(8, 8, 1)]
void CSMultiScattering(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= uint(SKY_MS_SIZE) || dtid.y >= uint(SKY_MS_SIZE))
        return;

    Texture2D<float4>   tTrans = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    RWTexture2D<float4> uMS    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    SamplerState        smp    = SamplerDescriptorHeap[SKY_BINDLESS_IDX(2)];

    float2 uv = (float2(dtid.xy) + 0.5f) / SKY_MS_SIZE;
    float muSun = SkyFromSubUv(uv.x, SKY_MS_SIZE) * 2.0f - 1.0f;
    float altFrac = saturate(SkyFromSubUv(uv.y, SKY_MS_SIZE));
    float r = max(SKY_BOTTOM_RADIUS + altFrac * (SKY_TOP_RADIUS - SKY_BOTTOM_RADIUS),
                  SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);

    float3 ro = float3(0.0f, r, 0.0f);
    float3 sunDir = float3(sqrt(max(1.0f - muSun * muSun, 0.0f)), muSun, 0.0f);

    const uint kDirCount = 64u;
    const uint kRaySteps = 20u;
    const float kUniformPhase = 1.0f / (4.0f * SKY_PI);
    const float kGoldenAngle = 2.399963229728653f;

    float3 lumTotal = float3(0.0f, 0.0f, 0.0f);
    float3 fmsTotal = float3(0.0f, 0.0f, 0.0f);

    [loop]
    for (uint d = 0u; d < kDirCount; ++d)
    {
        float y = 1.0f - (2.0f * (float(d) + 0.5f) / float(kDirCount));
        float rad = sqrt(max(1.0f - y * y, 0.0f));
        float phi = kGoldenAngle * float(d);
        float3 rd = float3(cos(phi) * rad, y, sin(phi) * rad);

        float tAtmo = SkyRaySphereDist(ro, rd, SKY_TOP_RADIUS);
        float tGround = SkyRaySphereDist(ro, rd, SKY_BOTTOM_RADIUS);
        float tMax = (tGround > 0.0f) ? min(tAtmo, tGround) : tAtmo;
        if (tMax <= 0.0f)
            continue;

        float dt = tMax / float(kRaySteps);
        float3 throughput = float3(1.0f, 1.0f, 1.0f);
        float3 L = float3(0.0f, 0.0f, 0.0f);
        float3 fms = float3(0.0f, 0.0f, 0.0f);

        [loop]
        for (uint i = 0u; i < kRaySteps; ++i)
        {
            float t = (float(i) + 0.3f) * dt;
            float3 p = ro + rd * t;
            float pR = max(length(p), SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
            float3 up = p / pR;

            SMediaSample m = SkySampleMedium(pR - SKY_BOTTOM_RADIUS);
            float3 stepT = exp(-m.extinction * dt);

            float3 scatter = m.scatterRayleigh + m.scatterMie;
            // Exact sebh fix #1: sigma_t < 1e-7 NaN guard
            float3 sInt = select(m.extinction > 1e-7f,
                (scatter - scatter * stepT) / max(m.extinction, 1e-7f),
                scatter * dt);
            fms += throughput * sInt;

            float muS = dot(up, sunDir);
            float earthShadow = (SkyRaySphereDist(p, sunDir, SKY_BOTTOM_RADIUS) > 0.0f) ? 0.0f : 1.0f;
            float3 transSun = SkySampleTransmittance(tTrans, smp, pR, muS);
            float3 S = scatter * (transSun * earthShadow * kUniformPhase);
            float3 LInt = select(m.extinction > 1e-7f,
                (S - S * stepT) / max(m.extinction, 1e-7f),
                S * dt);
            L += throughput * LInt;

            throughput *= stepT;
        }

        // Ground bounce contribution (unit sun irradiance E = 1)
        if (tGround > 0.0f && tGround <= tAtmo)
        {
            float3 pG = ro + rd * tGround;
            float pR = max(length(pG), SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
            float3 upG = pG / pR;
            float nDotL = saturate(dot(upG, sunDir));
            float3 transSunG = SkySampleTransmittance(tTrans, smp, pR, nDotL);
            L += throughput * transSunG * (nDotL * SKY_INV_PI) * vGroundAlbedo.rgb;
        }

        lumTotal += L;
        fmsTotal += fms;
    }

    float invDir = 1.0f / float(kDirCount);
    float3 L2nd = lumTotal * invDir;
    float3 fBar = fmsTotal * invDir;
    // Exact sebh fix #4: clamp denominator max(1 - f_bar, 1e-4)
    float3 psiMS = L2nd / max(1.0f - fBar, 1e-4f);
    uMS[dtid.xy] = float4(max(psiMS, 0.0f), 1.0f);
}

// ============================================================================
// 3. Sky-View LUT (192x108, unit sun irradiance E = 1)
// Bindless slots:
//   [0] = tTransmittance (Texture2D<float4>)
//   [1] = tMultiScatter  (Texture2D<float4>)
//   [2] = uSkyView       (RWTexture2D<float4>)
//   [3] = sLinearClamp   (SamplerState)
// ============================================================================
[numthreads(8, 8, 1)]
void CSSkyView(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= uint(SKY_VIEW_W) || dtid.y >= uint(SKY_VIEW_H))
        return;

    Texture2D<float4>   tTrans   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float4>   tMS      = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    RWTexture2D<float4> uSkyView = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    SamplerState        smp      = SamplerDescriptorHeap[SKY_BINDLESS_IDX(3)];

    float2 uv = (float2(dtid.xy) + 0.5f) / float2(SKY_VIEW_W, SKY_VIEW_H);
    float3 rd = SkyViewLutUvToDir(uv, vCamPosKm.w);

    // Exact sebh fix #6: below-ground clamp (+11 m)
    float r0 = max(SKY_BOTTOM_RADIUS + vCamPosKm.w, SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
    float3 ro = float3(0.0f, r0, 0.0f);

    float tAtmo = SkyRaySphereDist(ro, rd, SKY_TOP_RADIUS);
    if (tAtmo <= 0.0f)
    {
        // Exact sebh fix #2: space-miss returns alpha = 0
        uSkyView[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float tGround = SkyRaySphereDist(ro, rd, SKY_BOTTOM_RADIUS);
    bool hitGround = (tGround > 0.0f && tGround < tAtmo);
    float tMax = hitGround ? tGround : tAtmo;

    float3 sunDir = normalize(vSunDirElev.xyz);
    float cosTheta = dot(rd, sunDir);
    float phaseR = SkyRayleighPhase(cosTheta);
    float phaseM = SkyMiePhase(cosTheta, vMieParams.w);

    const uint kSteps = 32u;
    float3 L = float3(0.0f, 0.0f, 0.0f);
    float3 throughput = float3(1.0f, 1.0f, 1.0f);
    float prevT = 0.0f;

    [loop]
    for (uint i = 0u; i < kSteps; ++i)
    {
        // Quadratic step distribution for high precision near camera / horizon
        float f0 = float(i) / float(kSteps);
        float f1 = float(i + 1u) / float(kSteps);
        float t1 = tMax * (f1 * f1);
        float dt = max(t1 - prevT, 1e-5f);
        float tMid = prevT + 0.5f * dt;
        prevT = t1;

        float3 p = ro + rd * tMid;
        float pR = max(length(p), SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
        float3 up = p / pR;

        SMediaSample m = SkySampleMedium(pR - SKY_BOTTOM_RADIUS);
        float3 stepT = exp(-m.extinction * dt);

        float muS = dot(up, sunDir);
        float earthShadow = (SkyRaySphereDist(p, sunDir, SKY_BOTTOM_RADIUS) > 0.0f) ? 0.0f : 1.0f;
        float3 transSun = SkySampleTransmittance(tTrans, smp, pR, muS);
        float3 psiMS = SkySampleMultiScatter(tMS, smp, pR, muS);

        // Unit sun irradiance E = 1 (sebh fix #5)
        float3 phaseScatter = m.scatterRayleigh * phaseR + m.scatterMie * phaseM;
        float3 scatterTotal = m.scatterRayleigh + m.scatterMie;
        float3 S = transSun * earthShadow * phaseScatter + psiMS * scatterTotal;

        // Exact sebh fix #1: sigma_t < 1e-7 NaN guard
        float3 LInt = select(m.extinction > 1e-7f,
            (S - S * stepT) / max(m.extinction, 1e-7f),
            S * dt);
        L += throughput * LInt;
        throughput *= stepT;
    }

    float meanTrans = hitGround ? 0.0f : saturate(dot(throughput, float3(0.333333f, 0.333333f, 0.333333f)));
    uSkyView[dtid.xy] = float4(max(L, 0.0f), meanTrans);
}

// ============================================================================
// 4. Aerial Perspective 3D LUT (32x32x32, unit sun irradiance E = 1)
// Bindless slots:
//   [0] = tTransmittance (Texture2D<float4>)
//   [1] = tMultiScatter  (Texture2D<float4>)
//   [2] = uAerialPersp   (RWTexture3D<float4>)
//   [3] = sLinearClamp   (SamplerState)
// ============================================================================
[numthreads(4, 4, 4)]
void CSAerialPerspective(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= uint(SKY_AP_SIZE) || dtid.y >= uint(SKY_AP_SIZE) || dtid.z >= uint(SKY_AP_SIZE))
        return;

    Texture2D<float4>   tTrans = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float4>   tMS    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    RWTexture3D<float4> uAP    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    SamplerState        smp    = SamplerDescriptorHeap[SKY_BINDLESS_IDX(3)];

    float2 uv = (float2(dtid.xy) + 0.5f) / SKY_AP_SIZE;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 worldFar = mul(float4(ndc, 1.0f, 1.0f), mInvViewProj);
    float3 farPos = worldFar.xyz / max(abs(worldFar.w), 1e-5f);
    float3 rd = normalize(farPos - vCamPosKm.xyz);

    float sliceFrac = (float(dtid.z) + 0.5f) / SKY_AP_SIZE;
    float maxDistKm = max(vOzoneAbsorb.w, 1.0f);
    float targetDistKm = sliceFrac * sliceFrac * maxDistKm;

    float r0 = max(SKY_BOTTOM_RADIUS + vCamPosKm.w, SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
    float3 ro = float3(0.0f, r0, 0.0f);

    float tAtmo = SkyRaySphereDist(ro, rd, SKY_TOP_RADIUS);
    if (tAtmo <= 0.0f)
    {
        uAP[dtid] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    float tMax = min(targetDistKm, tAtmo);
    float tGround = SkyRaySphereDist(ro, rd, SKY_BOTTOM_RADIUS);
    if (tGround > 0.0f)
        tMax = min(tMax, tGround);
    if (tMax <= 1e-5f)
    {
        uAP[dtid] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    float3 sunDir = normalize(vSunDirElev.xyz);
    float cosTheta = dot(rd, sunDir);
    float phaseR = SkyRayleighPhase(cosTheta);
    float phaseM = SkyMiePhase(cosTheta, vMieParams.w);

    const uint kSteps = 12u;
    float dt = tMax / float(kSteps);
    float3 L = float3(0.0f, 0.0f, 0.0f);
    float3 throughput = float3(1.0f, 1.0f, 1.0f);

    [loop]
    for (uint i = 0u; i < kSteps; ++i)
    {
        float tMid = (float(i) + 0.5f) * dt;
        float3 p = ro + rd * tMid;
        float pR = max(length(p), SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
        float3 up = p / pR;

        SMediaSample m = SkySampleMedium(pR - SKY_BOTTOM_RADIUS);
        float3 stepT = exp(-m.extinction * dt);

        float muS = dot(up, sunDir);
        float earthShadow = (SkyRaySphereDist(p, sunDir, SKY_BOTTOM_RADIUS) > 0.0f) ? 0.0f : 1.0f;
        float3 transSun = SkySampleTransmittance(tTrans, smp, pR, muS);
        float3 psiMS = SkySampleMultiScatter(tMS, smp, pR, muS);

        float3 phaseScatter = m.scatterRayleigh * phaseR + m.scatterMie * phaseM;
        float3 scatterTotal = m.scatterRayleigh + m.scatterMie;
        float3 S = transSun * earthShadow * phaseScatter + psiMS * scatterTotal;

        float3 LInt = select(m.extinction > 1e-7f,
            (S - S * stepT) / max(m.extinction, 1e-7f),
            S * dt);
        L += throughput * LInt;
        throughput *= stepT;
    }

    float meanTrans = saturate(dot(throughput, float3(0.333333f, 0.333333f, 0.333333f)));
    uAP[dtid] = float4(max(L, 0.0f), meanTrans);
}
