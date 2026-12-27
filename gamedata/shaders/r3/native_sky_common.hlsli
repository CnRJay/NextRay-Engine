// ============================================================================
// NextRay-Engine — Wave 5.3a (Part D.1) Shared Physical Sky & Cloud Header
// Hillaire (sebh) 4-LUT Physical Atmosphere + Procedural Night Sky +
// Three-Geospatial Volumetric Clouds + Real-Time SkyLight Cubemap Bake
// ============================================================================
#ifndef NATIVE_SKY_COMMON_HLSLI
#define NATIVE_SKY_COMMON_HLSLI

#define SKY_PI               3.14159265359f
#define SKY_INV_PI           0.31830988618f
#define SKY_TWO_PI           6.28318530718f
#define SKY_INVALID_SRV      0xFFFFFFFFu

// Planetary geometry in kilometers (Y-up, planet center at (0, -SKY_BOTTOM_RADIUS, 0))
#define SKY_BOTTOM_RADIUS    6360.0f
#define SKY_TOP_RADIUS       6460.0f
#define SKY_MIN_HEIGHT_KM    0.011f   // +11 m below-ground safety clamp (prevents valley/tunnel NaN)

// LUT fixed dimensions
#define SKY_TRANS_W          256.0f
#define SKY_TRANS_H          64.0f
#define SKY_MS_SIZE          32.0f
#define SKY_VIEW_W           192.0f
#define SKY_VIEW_H           108.0f
#define SKY_AP_SIZE          32.0f

// Bindless Root Signature B: b0 = 16 uint32 descriptor indices
cbuffer SkyBindlessCB : register(b0)
{
    uint4 g_skyIdx[4];
};
#define SKY_BINDLESS_IDX(i) (g_skyIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

// b1: Shared Atmosphere & Frame Parameters (must match C++ SSkyAtmosphereCB bit-for-bit)
cbuffer SkyAtmosphereCB : register(b1)
{
    row_major float4x4 mViewProj;
    row_major float4x4 mInvViewProj;
    row_major float4x4 mPrevViewProj;
    row_major float4x4 mInvView;

    float4 vCamPosKm;          // xyz = camera world pos (m), w = camera altitude above ground (km, clamped >= 0.011)
    float4 vSunDirElev;        // xyz = unit dir TOWARD sun (un-hijacked base_sun_dir), w = sin(elevation) = dir.y
    float4 vSunIlluminance;    // rgb = calibrated physical sun illuminance, w = solar disc brightness multiplier
    float4 vMoonDirPhase;      // xyz = unit dir TOWARD moon, w = moon phase luminance [0..1]
    float4 vMoonIlluminance;   // rgb = cool moonlight illuminance, w = starfield visibility [0..1]

    float4 vRayleighScat;      // rgb = Rayleigh scatter coeff (km^-1), w = Rayleigh scale height (km)
    float4 vMieParams;         // x = Mie scatter (km^-1), y = Mie absorb (km^-1), z = Mie scale height (km), w = Mie g
    float4 vOzoneAbsorb;       // rgb = Ozone absorb coeff (km^-1), w = aerial perspective max dist (km)
    float4 vGroundAlbedo;      // rgb = ground albedo for multi-scattering, w = sky radiance exposure gain

    float4 vFogTintParams;     // rgb = Atmospherics fog/horizon tint, w = fog turbidity [0..1]
    float4 vSkyColorCalib;     // rgb = max(base_sky_color, 0.002) * 1.7 for sky cube norm, w = ATMOS_CUBE_LEVEL (1.75)
    float4 vEnvColorCalib;     // rgb = calibrated linear hemi/env color, w = wfxBlend [0..1]
    float4 vWfxEmission;       // rgb = crimson/violet emission tint, w = emission flash pulse [0..1]

    float4 vLightningDirFlash; // xyz = unit dir toward lightning bolt, w = sky-flash intensity
    float4 vLightningColor;    // rgb = lightning bolt flash color, w = legacy sky_rotation (radians)

    float4 vScreenParams;      // x = renderW, y = renderH, z = 1/renderW, w = 1/renderH
    float4 vTimeParams;        // x = timeSec, y = deltaTime, z = frameIndex, w = gameTimeHours [0..24]
    uint4  vFlags;             // x = wfxMode (0=phys, 1=legacy blend), y = isUnderground, z = isSVP, w = extraFlags
};

// b2: Volumetric Cloud & Cubemap Bake Parameters (must match C++ SSkyCloudCB bit-for-bit)
cbuffer SkyCloudCB : register(b2)
{
    float4 vCloudLayer;        // x = baseAltKm, y = topAltKm, z = globalCoverage [0..1], w = densityScale
    float4 vCloudShape;        // x = shapeScale (1/km), y = detailScale (1/km), z = detailAmount [0..1], w = cloudType [0..1]
    float4 vCloudWind;         // xy = wrapped wind offset (km), zw = deltaWindXZ this frame (m)
    float4 vCloudCirrus;       // x = cirrusAltKm, y = cirrusCoverage [0..1], z = silverLining, w = multiScatterBoost
    float4 vCloudDims;         // x = cloudW, y = cloudH, z = traceW, w = traceH
    float4 vCloudLighting;     // rgb = ambient cloud base tint, w = historyValid (0 or 1)
    uint4  vCloudParams;       // x = bayerIndex (0..15), y = quality (0..2), z = bakeFace (0..5), w = bakeMipSize
    uint4  vCloudExtra;        // x = stepCount, y = sunSteps, z = legacyWfxSky0Idx, w = legacyWfxSky1Idx
    float4 vCloudExtraF;       // x = legacyEnvWeight, y = wfxStormAnvil [0..1], z = rainDensity [0..1], w = cubeBakeCount

    // Wave 5.3b (Part D.2a): ochre Approaching Storm Fronts & solstice Cloud Shadows
    float4 vFrontDirWeight;    // xy = wind-aligned front march dir (unit XZ), z = frontPosKm [-18..+18], w = frontBlend [0..1]
    float4 vFrontState0;       // x = cov0, y = type0, z = rain0, w = densMul0 (outgoing Current[0])
    float4 vFrontState1;       // x = cov1, y = type1, z = rain1, w = densMul1 (incoming Current[1])
    float4 vFrontSquall;       // xy = wrapped 16km frontOriginKm (CPU double2), z = squallStrength [0..1], w = wallAnvilBoost [0..1]
    float4 vCloudShadowU;      // xyz = R * invExtent, w = 0.5 - snappedCx * invExtent (0 when inactive)
    float4 vCloudShadowV;      // xyz = U * invExtent, w = 0.5 - snappedCy * invExtent (0 when inactive)
    float4 vCloudShadowAxisX;  // xyz = R (unit world right), w = snappedCx (m)
    float4 vCloudShadowAxisY;  // xyz = U (unit world up),    w = snappedCy (m)
    float4 vCloudShadowParams; // x = shadowExtentM, y = shadowStrength [0..1], z = invShadowRes (1/512), w = active (0/1)
};

// ============================================================================
// Exact Sub-Texel UV Helpers (sebh fix #3)
// ============================================================================
float SkyToSubUv(float x, float res)
{
    return (x * (res - 1.0f) + 0.5f) / res;
}

float SkyFromSubUv(float u, float res)
{
    return (u * res - 0.5f) / (res - 1.0f);
}

// ============================================================================
// Analytic Ray-Sphere Intersection (returns nearest positive t, or -1 if miss)
// ============================================================================
float2 SkyIntersectSphere(float3 ro, float3 rd, float radius)
{
    float b = dot(ro, rd);
    float c = dot(ro, ro) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0f)
        return float2(-1.0f, -1.0f);
    float s = sqrt(disc);
    return float2(-b - s, -b + s);
}

float SkyRaySphereDist(float3 ro, float3 rd, float radius)
{
    float2 hits = SkyIntersectSphere(ro, rd, radius);
    if (hits.y < 0.0f)
        return -1.0f;
    return (hits.x >= 0.0f) ? hits.x : hits.y;
}

// ============================================================================
// Medium Optical Properties at Altitude h (km above SKY_BOTTOM_RADIUS)
// ============================================================================
struct SMediaSample
{
    float3 scatterRayleigh;
    float3 scatterMie;
    float3 extinction;
};

SMediaSample SkySampleMedium(float altitudeKm)
{
    float h = max(altitudeKm, 0.0f);
    float rayleighDens = exp(-h / max(vRayleighScat.w, 0.5f));
    float mieDens      = exp(-h / max(vMieParams.z, 0.1f));
    float ozoneDens    = max(0.0f, 1.0f - abs(h - 25.0f) / 15.0f);

    SMediaSample m;
    m.scatterRayleigh = vRayleighScat.rgb * rayleighDens;
    m.scatterMie      = vMieParams.xxx * mieDens;
    float3 mieExt     = (vMieParams.x + vMieParams.y) * mieDens;
    float3 ozoneExt   = vOzoneAbsorb.rgb * ozoneDens;
    m.extinction      = m.scatterRayleigh + mieExt + ozoneExt;
    return m;
}

// Phase functions
float SkyRayleighPhase(float cosTheta)
{
    return (3.0f / (16.0f * SKY_PI)) * (1.0f + cosTheta * cosTheta);
}

float SkyMiePhase(float cosTheta, float g)
{
    float g2 = g * g;
    float denom = max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
    return ((1.0f - g2) / (4.0f * SKY_PI)) * pow(denom, -1.5f);
}

// Dual-lobe cloud Henyey-Greenstein phase (forward silver-lining + back-scatter)
float SkyCloudPhase(float cosTheta, float silverBoost)
{
    float fwd = SkyMiePhase(cosTheta, 0.76f);
    float mid = SkyMiePhase(cosTheta, 0.35f);
    float bck = SkyMiePhase(cosTheta, -0.25f);
    return lerp(lerp(bck, mid, 0.65f), fwd, saturate(0.45f + 0.35f * silverBoost));
}

// ============================================================================
// Transmittance LUT Parameterization (Bruneton / Hillaire)
// ============================================================================
float2 SkyTransmittanceParamsToUv(float r, float mu)
{
    float rClamped = clamp(r, SKY_BOTTOM_RADIUS + 0.001f, SKY_TOP_RADIUS - 0.001f);
    float H = sqrt(max(SKY_TOP_RADIUS * SKY_TOP_RADIUS - SKY_BOTTOM_RADIUS * SKY_BOTTOM_RADIUS, 1e-4f));
    float rho = sqrt(max(rClamped * rClamped - SKY_BOTTOM_RADIUS * SKY_BOTTOM_RADIUS, 0.0f));

    float disc = rClamped * rClamped * (mu * mu - 1.0f) + SKY_TOP_RADIUS * SKY_TOP_RADIUS;
    float d = max(0.0f, -rClamped * mu + sqrt(max(disc, 0.0f)));
    float dMin = SKY_TOP_RADIUS - rClamped;
    float dMax = rho + H;

    float xMu = saturate((d - dMin) / max(dMax - dMin, 1e-4f));
    float xR  = saturate(rho / max(H, 1e-4f));
    return float2(SkyToSubUv(xMu, SKY_TRANS_W), SkyToSubUv(xR, SKY_TRANS_H));
}

void SkyUvToTransmittanceParams(float2 uv, out float r, out float mu)
{
    float xMu = saturate(SkyFromSubUv(uv.x, SKY_TRANS_W));
    float xR  = saturate(SkyFromSubUv(uv.y, SKY_TRANS_H));

    float H = sqrt(max(SKY_TOP_RADIUS * SKY_TOP_RADIUS - SKY_BOTTOM_RADIUS * SKY_BOTTOM_RADIUS, 1e-4f));
    float rho = H * xR;
    r = sqrt(rho * rho + SKY_BOTTOM_RADIUS * SKY_BOTTOM_RADIUS);

    float dMin = SKY_TOP_RADIUS - r;
    float dMax = rho + H;
    float d = dMin + xMu * (dMax - dMin);
    mu = (d <= 1e-5f) ? 1.0f : (H * H - rho * rho - d * d) / max(2.0f * r * d, 1e-5f);
    mu = clamp(mu, -1.0f, 1.0f);
}

float3 SkySampleTransmittance(Texture2D<float4> tTrans, SamplerState smp, float r, float mu)
{
    float2 uv = SkyTransmittanceParamsToUv(r, mu);
    return tTrans.SampleLevel(smp, uv, 0.0f).rgb;
}

float3 SkySampleMultiScatter(Texture2D<float4> tMS, SamplerState smp, float r, float muSun)
{
    float u = SkyToSubUv(saturate(muSun * 0.5f + 0.5f), SKY_MS_SIZE);
    float v = SkyToSubUv(saturate((r - SKY_BOTTOM_RADIUS) / (SKY_TOP_RADIUS - SKY_BOTTOM_RADIUS)), SKY_MS_SIZE);
    return tMS.SampleLevel(smp, float2(u, v), 0.0f).rgb;
}

// ============================================================================
// Sky-View LUT Non-Linear Horizon Mapping (Hillaire Section 5.3)
// ============================================================================
float2 SkyDirToViewLutUv(float3 viewDir, float viewHeightKm)
{
    float r = max(SKY_BOTTOM_RADIUS + viewHeightKm, SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
    float horizonCos = clamp(SKY_BOTTOM_RADIUS / r, 0.0f, 1.0f);
    float horizonAngle = -acos(horizonCos); // <= 0

    // Azimuth relative to sun horizontal projection so sun halo gets clean symmetry
    float2 sunHoriz = vSunDirElev.xz;
    float sunLen = length(sunHoriz);
    float2 fwd = (sunLen > 1e-4f) ? (sunHoriz / sunLen) : float2(0.0f, 1.0f);
    float2 right = float2(-fwd.y, fwd.x);

    float azimuth = atan2(dot(viewDir.xz, right), dot(viewDir.xz, fwd)); // [-PI, PI]
    float u = frac(azimuth / SKY_TWO_PI + 1.0f);

    float elev = asin(clamp(viewDir.y, -1.0f, 1.0f)); // [-PI/2, PI/2]
    float v = 0.5f;
    if (elev < horizonAngle)
    {
        float coord = saturate((horizonAngle - elev) / max(horizonAngle + 0.5f * SKY_PI, 1e-4f));
        v = 0.5f - 0.5f * sqrt(coord);
    }
    else
    {
        float coord = saturate((elev - horizonAngle) / max(0.5f * SKY_PI - horizonAngle, 1e-4f));
        v = 0.5f + 0.5f * sqrt(coord);
    }
    // Periodic azimuth U in [0, 1] (no duplicate endpoint texel); sub-texel clamped V in [0.5/H, 1-0.5/H]
    return float2(u, SkyToSubUv(v, SKY_VIEW_H));
}

float3 SkyViewLutUvToDir(float2 uv, float viewHeightKm)
{
    float u = frac(uv.x);
    float v = saturate(SkyFromSubUv(uv.y, SKY_VIEW_H));

    float r = max(SKY_BOTTOM_RADIUS + viewHeightKm, SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
    float horizonCos = clamp(SKY_BOTTOM_RADIUS / r, 0.0f, 1.0f);
    float horizonAngle = -acos(horizonCos);

    float elev;
    if (v < 0.5f)
    {
        float t = 1.0f - 2.0f * v;
        elev = horizonAngle - (t * t) * (horizonAngle + 0.5f * SKY_PI);
    }
    else
    {
        float t = 2.0f * v - 1.0f;
        elev = horizonAngle + (t * t) * (0.5f * SKY_PI - horizonAngle);
    }

    float azimuth = u * SKY_TWO_PI;
    float2 sunHoriz = vSunDirElev.xz;
    float sunLen = length(sunHoriz);
    float2 fwd = (sunLen > 1e-4f) ? (sunHoriz / sunLen) : float2(0.0f, 1.0f);
    float2 right = float2(-fwd.y, fwd.x);

    float cosE = cos(elev);
    float sinE = sin(elev);
    float2 xz = fwd * (cosE * cos(azimuth)) + right * (cosE * sin(azimuth));
    return normalize(float3(xz.x, sinE, xz.y));
}

// Seamless periodic-U / clamped-V lookup for Sky-View LUT using only a linear-clamp sampler
float4 SkySampleViewLut(Texture2D<float4> tSkyView, SamplerState smpClamp, float2 svUv)
{
    const float halfTexU = 0.5f / SKY_VIEW_W;
    if (svUv.x >= halfTexU && svUv.x <= (1.0f - halfTexU))
        return tSkyView.SampleLevel(smpClamp, svUv, 0.0f);

    float4 sFirst = tSkyView.SampleLevel(smpClamp, float2(halfTexU, svUv.y), 0.0f);
    float4 sLast  = tSkyView.SampleLevel(smpClamp, float2(1.0f - halfTexU, svUv.y), 0.0f);
    float  wFirst = frac(svUv.x * SKY_VIEW_W - 0.5f);
    return lerp(sLast, sFirst, wFirst);
}

// ============================================================================
// Procedural Night Sky: Phased Lunar Disc + Transmittance-Extinguished Stars
// ============================================================================
float SkyHash31(float3 p)
{
    p = frac(p * float3(443.8975f, 397.2973f, 491.1871f));
    p += dot(p, p.yzx + 19.19f);
    return frac((p.x + p.y) * p.z);
}

float3 SkyHash33(float3 p)
{
    p = frac(p * float3(443.8975f, 397.2973f, 491.1871f));
    p += dot(p, p.yxz + 19.19f);
    return frac((p.xxy + p.yxx) * p.zyx);
}

float3 SkyBlackbodyStarColor(float temp01)
{
    // Cool K/M orange -> solar G white -> hot O/B blue-white
    float3 warm = float3(1.00f, 0.72f, 0.48f);
    float3 mid  = float3(0.98f, 0.96f, 0.94f);
    float3 cool = float3(0.68f, 0.82f, 1.00f);
    return (temp01 < 0.5f) ? lerp(warm, mid, temp01 * 2.0f) : lerp(mid, cool, (temp01 - 0.5f) * 2.0f);
}

float3 SkyEvaluateStarLayer(float3 dir, float gridScale, float densityThresh, float brightness, float timeSec)
{
    // Project onto unit-sphere quantized grid (rotation-invariant, crisp at any FOV)
    float3 p = dir * gridScale;
    float3 cell = floor(p);
    float3 f = frac(p) - 0.5f;

    float3 rnd = SkyHash33(cell);
    if (rnd.x < densityThresh)
        return float3(0.0f, 0.0f, 0.0f);

    float3 starOff = (rnd - 0.5f) * 0.65f;
    float d = length(f - starOff);
    float radius = lerp(0.045f, 0.11f, rnd.y);
    float core = exp(- (d * d) / max(radius * radius * 0.22f, 1e-5f));
    if (core < 1e-3f)
        return float3(0.0f, 0.0f, 0.0f);

    float mag = pow(saturate((rnd.x - densityThresh) / max(1.0f - densityThresh, 1e-4f)), 2.2f);
    float twinkle = 0.85f + 0.15f * sin(timeSec * (1.8f + rnd.z * 3.5f) + rnd.y * 62.8f);
    return SkyBlackbodyStarColor(rnd.z) * (core * (0.25f + 1.8f * mag) * brightness * twinkle);
}

float3 SkyEvaluateNightCelestials(
    float3 worldDir,
    float3 transmittance,
    float sunDiscMask)
{
    float starVis = vMoonIlluminance.w;
    if (worldDir.y < -0.02f || (starVis <= 1e-4f && vMoonDirPhase.w <= 1e-4f))
        return float3(0.0f, 0.0f, 0.0f);

    float3 accum = float3(0.0f, 0.0f, 0.0f);
    float horizonFade = smoothstep(-0.01f, 0.12f, worldDir.y);

    // 1. Procedural Moon Disc (0.26 deg radius + phase shading + soft lunar corona)
    float3 moonDir = normalize(vMoonDirPhase.xyz);
    float cosM = dot(worldDir, moonDir);
    float moonRad = 0.00454f; // ~0.26 deg
    float angM = acos(clamp(cosM, -1.0f, 1.0f));
    float moonDisc = 1.0f - smoothstep(moonRad * 0.85f, moonRad * 1.15f, angM);
    float moonHalo = exp(-angM * 18.0f) * 0.12f + exp(-angM * 4.5f) * 0.025f;

    if (moonDisc > 1e-4f)
    {
        // Construct local tangent basis on moon sphere for subtle lunar maria & phase limb shading
        float3 upRef = (abs(moonDir.y) < 0.95f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 mRight = normalize(cross(upRef, moonDir));
        float3 mUp = cross(moonDir, mRight);
        float2 diskPos = float2(dot(worldDir - moonDir, mRight), dot(worldDir - moonDir, mUp)) / max(moonRad, 1e-5f);
        float r2 = dot(diskPos, diskPos);
        float zSph = sqrt(max(1.0f - r2, 0.0f));
        float3 sphN = normalize(mRight * diskPos.x + mUp * diskPos.y - moonDir * zSph);
        // Illuminated from sun direction (plus gentle earthshine so dark side isn't invisible)
        float phaseLit = saturate(dot(sphN, normalize(vSunDirElev.xyz)) * 0.85f + 0.35f);
        float maria = 0.82f + 0.18f * sin(diskPos.x * 5.2f + diskPos.y * 3.1f) * cos(diskPos.y * 6.4f - diskPos.x * 2.3f);
        float limb = pow(saturate(zSph), 0.35f);
        float3 moonCol = float3(0.90f, 0.93f, 1.00f) * (0.25f + 2.4f * vMoonDirPhase.w) * (0.22f + 0.78f * phaseLit) * maria * limb;
        accum += moonCol * moonDisc * transmittance * horizonFade;
    }

    // Soft atmospheric moonlight corona + Rayleigh night glow
    float moonPhaseR = SkyRayleighPhase(cosM);
    float moonPhaseM = SkyMiePhase(cosM, 0.72f);
    float3 moonSky = vMoonIlluminance.rgb * (
        vRayleighScat.rgb * (18.0f * moonPhaseR) +
        float3(0.75f, 0.84f, 1.0f) * (moonHalo + 0.08f * moonPhaseM)
    ) * horizonFade;
    accum += moonSky * (0.35f + 0.65f * transmittance);

    // 2. Crisp Procedural Starfield (extinguished by Transmittance LUT, suppressed inside moon disc)
    if (starVis > 1e-4f && moonDisc < 0.5f && sunDiscMask < 0.05f)
    {
        float3 stars =
            SkyEvaluateStarLayer(worldDir, 150.0f, 0.975f, 1.35f, vTimeParams.x) +
            SkyEvaluateStarLayer(worldDir, 290.0f, 0.982f, 0.65f, vTimeParams.x);
        float moonSuppress = 1.0f - smoothstep(0.08f, 0.01f, angM) * 0.85f;
        accum += stars * transmittance * (starVis * horizonFade * moonSuppress);
    }

    return accum;
}

// ============================================================================
// Solar Disc & Atmospheric Glow Evaluation
// ============================================================================
float3 SkyEvaluateSunDisc(float3 worldDir, float3 transmittance, out float outDiscMask)
{
    float3 sunDir = normalize(vSunDirElev.xyz);
    float cosS = dot(worldDir, sunDir);
    float sunAngRad = 0.00465f; // ~0.266 deg solar half-angle
    float ang = acos(clamp(cosS, -1.0f, 1.0f));
    float disc = 1.0f - smoothstep(sunAngRad * 0.85f, sunAngRad * 1.25f, ang);
    outDiscMask = disc;

    if (worldDir.y < -0.02f || vSunIlluminance.w <= 1e-4f)
        return float3(0.0f, 0.0f, 0.0f);

    float horizonClip = smoothstep(-0.01f, 0.015f, worldDir.y);
    float3 discRad = vSunIlluminance.rgb * (disc * vSunIlluminance.w * 24.0f * horizonClip) * transmittance;
    return discRad;
}

// ============================================================================
// Unified Physical Sky Radiance Evaluation (Sky-View LUT + Moon + Stars + WFX)
// ============================================================================
float3 SkyEvaluateFullAtmosphere(
    float3 worldDir,
    Texture2D<float4> tTrans,
    Texture2D<float4> tSkyView,
    SamplerState smpLinear,
    bool includeSunDisc)
{
    float3 d = normalize(worldDir);
    float2 svUv = SkyDirToViewLutUv(d, vCamPosKm.w);
    float4 svSample = SkySampleViewLut(tSkyView, smpLinear, svUv);

    // Multiply unit-irradiance Sky-View LUT by calibrated solar illuminance ONCE (sebh fix #5)
    float3 skyRad = max(svSample.rgb, 0.0f) * vSunIlluminance.rgb;

    // Transmittance to outer space along view ray for sun disc, moon & stars
    float r = max(SKY_BOTTOM_RADIUS + vCamPosKm.w, SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
    float3 viewTrans = (d.y > -0.04f)
        ? SkySampleTransmittance(tTrans, smpLinear, r, d.y)
        : float3(0.0f, 0.0f, 0.0f);

    // Subtle Atmospherics fog/horizon mood blend near horizon so Zone overcast stays humid & gritty
    float horizMask = 1.0f - smoothstep(-0.02f, 0.22f, d.y);
    float fogAmt = saturate(vFogTintParams.w) * horizMask;
    skyRad = lerp(skyRad, max(skyRad, vFogTintParams.rgb * 0.75f) * 0.55f + vFogTintParams.rgb * 0.45f, fogAmt * 0.60f);

    // Sun disc
    float sunDiscMask = 0.0f;
    if (includeSunDisc)
        skyRad += SkyEvaluateSunDisc(d, viewTrans, sunDiscMask);

    // Procedural night sky (Moon + Moonlight scatter + Stars)
    skyRad += SkyEvaluateNightCelestials(d, viewTrans, sunDiscMask);

    // Physical Blowout / Emission sky mood (r5_sky_wfx_mode == 0)
    float wfxBlend = vEnvColorCalib.w;
    if (vFlags.x == 0u && wfxBlend > 1e-4f)
    {
        float zenithFactor = saturate(d.y * 1.4f + 0.15f);
        float3 emCol = vWfxEmission.rgb * lerp(1.35f, 0.45f, zenithFactor);
        float pulse = 1.0f + 0.65f * vWfxEmission.w * exp(-abs(d.y - 0.18f) * 5.0f);
        skyRad = lerp(skyRad, skyRad * 0.35f + emCol * pulse, wfxBlend * 0.85f);
    }

    // Transient AllWeatherJS lightning bolt sky-flash
    if (vLightningDirFlash.w > 1e-4f)
    {
        float3 boltDir = normalize(vLightningDirFlash.xyz);
        float cosB = saturate(dot(d, boltDir));
        float flashGlow = (0.18f + 0.82f * pow(cosB, 5.0f)) * smoothstep(-0.05f, 0.25f, d.y);
        skyRad += vLightningColor.rgb * (vLightningDirFlash.w * flashGlow * 1.6f);
    }

    return max(skyRad, 0.0f);
}

// ============================================================================
// Direct3D 12 Cubemap Face Direction Helpers
// ============================================================================
// uv in [0, 1]^2 -> unnormalized cube face vector in [-1, 1]^3
float3 SkyCubeFaceVector(uint face, float2 uv)
{
    float u = uv.x * 2.0f - 1.0f;
    float v = uv.y * 2.0f - 1.0f;
    switch (face)
    {
    case 0u: return float3( 1.0f, -v,    -u);    // +X
    case 1u: return float3(-1.0f, -v,     u);    // -X
    case 2u: return float3( u,     1.0f,  v);    // +Y
    case 3u: return float3( u,    -1.0f, -v);    // -Y
    case 4u: return float3( u,    -v,     1.0f); // +Z
    default: return float3(-u,    -v,    -1.0f); // -Z
    }
}

// Exact inverse of X-Ray's domeDir.y = boxDir.y * 2 - 1 skybox mapping for $user$sky0
float3 SkyCubeFaceToXRayDomeWorldDir(uint face, float2 uv)
{
    float3 c = SkyCubeFaceVector(face, uv);
    if (face == 2u) // +Y zenith face
        return normalize(c);
    if (face == 3u) // -Y ground face -> horizon tint
        return normalize(float3(c.x, 0.015f, c.z));
    // Side faces (+X, -X, +Z, -Z): c.y in [-1, 1] maps to upper hemisphere boxDir.y in [0, 1]
    return normalize(float3(c.x, max((c.y + 1.0f) * 0.5f, 0.005f), c.z));
}

// X-Ray HDR/SDR sky tonemap matching sky2.ps / native_ssr_trace.cs
float3 SkyApplyXRayTonemap(float3 linearSky, float tmScale)
{
    float3 exposed = min(max(linearSky * tmScale, 0.0f), 64.0f);
    // Soft Reinhard-with-white-point shoulder (matching sky2.ps while preserving bright solar bloom > 1.0)
    return (exposed * (1.0f + exposed * (1.0f / 2.89f))) / (exposed + 1.0f);
}

#endif // NATIVE_SKY_COMMON_HLSLI
