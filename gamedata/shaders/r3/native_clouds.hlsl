// ============================================================================
// NextRay-Engine — Wave 5.3a (Part D.1) Volumetric Clouds (three-geospatial)
//   1. CSGenShapeNoise3D  : 64^3  RGBA8_UNORM tileable Perlin-Worley + 3x Worley
//   2. CSGenDetailNoise3D : 32^3  RGBA8_UNORM tileable 3x Worley + cirrus curl
//   3. CSCloudWeatherMap  : 256^2 RGBA16F     dynamic toroidal coverage/type/cirrus
//   4. CSCloudTrace       : 1/16 Bayer quarter-rate volumetric raymarch
//   5. CSCloudResolve     : wind-compensated temporal reprojection + 3x3 clamp
// All 5 three-geospatial upstream bug fixes baked in!
// ============================================================================

#include "native_sky_common.hlsli"

// ============================================================================
// Tileable 3D Gradient Perlin & Worley Cellular Noise (for one-time bake)
// ============================================================================
float3 CloudHash3(float3 p, float period)
{
    p = fmod(p, period);
    p = select(p < 0.0f, p + period, p);
    float3 q = float3(
        dot(p, float3(127.1f, 311.7f, 74.7f)),
        dot(p, float3(269.5f, 183.3f, 246.1f)),
        dot(p, float3(113.5f, 271.9f, 124.6f)));
    return frac(sin(q) * 43758.5453123f);
}

float CloudPerlin3D(float3 uvw, float freq)
{
    float3 p = uvw * freq;
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);

    float n000 = dot(CloudHash3(i + float3(0,0,0), freq) * 2.0f - 1.0f, f - float3(0,0,0));
    float n100 = dot(CloudHash3(i + float3(1,0,0), freq) * 2.0f - 1.0f, f - float3(1,0,0));
    float n010 = dot(CloudHash3(i + float3(0,1,0), freq) * 2.0f - 1.0f, f - float3(0,1,0));
    float n110 = dot(CloudHash3(i + float3(1,1,0), freq) * 2.0f - 1.0f, f - float3(1,1,0));
    float n001 = dot(CloudHash3(i + float3(0,0,1), freq) * 2.0f - 1.0f, f - float3(0,0,1));
    float n101 = dot(CloudHash3(i + float3(1,0,1), freq) * 2.0f - 1.0f, f - float3(1,0,1));
    float n011 = dot(CloudHash3(i + float3(0,1,1), freq) * 2.0f - 1.0f, f - float3(0,1,1));
    float n111 = dot(CloudHash3(i + float3(1,1,1), freq) * 2.0f - 1.0f, f - float3(1,1,1));

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z) * 0.5f + 0.5f;
}

float CloudWorley3D(float3 uvw, float freq)
{
    float3 p = uvw * freq;
    float3 i = floor(p);
    float3 f = frac(p);
    float minD2 = 1e9f;

    [unroll]
    for (int z = -1; z <= 1; ++z)
    {
        [unroll]
        for (int y = -1; y <= 1; ++y)
        {
            [unroll]
            for (int x = -1; x <= 1; ++x)
            {
                float3 o = float3(float(x), float(y), float(z));
                float3 cellPt = o + CloudHash3(i + o, freq);
                float3 diff = cellPt - f;
                minD2 = min(minD2, dot(diff, diff));
            }
        }
    }
    return saturate(1.0f - sqrt(minD2));
}

float CloudRemap(float v, float lo, float hi, float newLo, float newHi)
{
    return newLo + saturate((v - lo) / max(hi - lo, 1e-5f)) * (newHi - newLo);
}

// ============================================================================
// 1. One-Time Bake: 64^3 Cloud Base Shape Noise (RGBA8_UNORM)
// Bindless slots: [0] = uShape3D (RWTexture3D<float4>)
// ============================================================================
[numthreads(4, 4, 4)]
void CSGenShapeNoise3D(uint3 dtid : SV_DispatchThreadID)
{
    if (any(dtid >= 64u))
        return;

    RWTexture3D<float4> uShape = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    float3 uvw = (float3(dtid) + 0.5f) / 64.0f;

    float perlin =
        CloudPerlin3D(uvw, 4.0f) * 0.52f +
        CloudPerlin3D(uvw, 8.0f) * 0.28f +
        CloudPerlin3D(uvw, 16.0f) * 0.14f +
        CloudPerlin3D(uvw, 32.0f) * 0.06f;

    float w0 = CloudWorley3D(uvw, 4.0f);
    float w1 = CloudWorley3D(uvw, 8.0f);
    float w2 = CloudWorley3D(uvw, 16.0f);
    float w3 = CloudWorley3D(uvw, 32.0f);

    float pw = CloudRemap(perlin, 1.0f - w0, 1.0f, 0.0f, 1.0f);
    float pwMix = saturate(lerp(pw, w0, 0.35f));

    uShape[dtid] = float4(pwMix, w1, w2, w3);
}

// ============================================================================
// 2. One-Time Bake: 32^3 Cloud Detail Erosion + Cirrus Noise (RGBA8_UNORM)
// Bindless slots: [0] = uDetail3D (RWTexture3D<float4>)
// ============================================================================
[numthreads(4, 4, 4)]
void CSGenDetailNoise3D(uint3 dtid : SV_DispatchThreadID)
{
    if (any(dtid >= 32u))
        return;

    RWTexture3D<float4> uDetail = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    float3 uvw = (float3(dtid) + 0.5f) / 32.0f;

    float w0 = CloudWorley3D(uvw, 4.0f);
    float w1 = CloudWorley3D(uvw, 8.0f);
    float w2 = CloudWorley3D(uvw, 16.0f);
    float wispy = CloudPerlin3D(uvw * float3(1.0f, 2.0f, 1.0f), 4.0f) * 0.65f +
                  CloudPerlin3D(uvw * float3(2.0f, 1.0f, 2.0f), 8.0f) * 0.35f;

    uDetail[dtid] = float4(w0, w1, w2, saturate(wispy));
}

// ============================================================================
// 3. Dynamic 256x256 Toroidal 2D Weather Map
// Bindless slots: [0] = uWeather2D (RWTexture2D<float4>)
// ============================================================================
float CloudHash21(float2 p)
{
    float h = dot(p, float2(127.1f, 311.7f));
    return frac(sin(h) * 43758.5453123f);
}

float CloudValueNoise2D(float2 p, float period)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0f - 2.0f * f);

    float2 i00 = fmod(i + float2(0,0), period); i00 = select(i00 < 0.0f, i00 + period, i00);
    float2 i10 = fmod(i + float2(1,0), period); i10 = select(i10 < 0.0f, i10 + period, i10);
    float2 i01 = fmod(i + float2(0,1), period); i01 = select(i01 < 0.0f, i01 + period, i01);
    float2 i11 = fmod(i + float2(1,1), period); i11 = select(i11 < 0.0f, i11 + period, i11);

    float a = CloudHash21(i00);
    float b = CloudHash21(i10);
    float c = CloudHash21(i01);
    float d = CloudHash21(i11);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float CloudFbm2D(float2 uv)
{
    float v = 0.0f;
    v += 0.500f * CloudValueNoise2D(uv * 4.0f,  4.0f);
    v += 0.250f * CloudValueNoise2D(uv * 8.0f,  8.0f);
    v += 0.125f * CloudValueNoise2D(uv * 16.0f, 16.0f);
    v += 0.0625f * CloudValueNoise2D(uv * 32.0f, 32.0f);
    return v / 0.9375f;
}

[numthreads(8, 8, 1)]
void CSCloudWeatherMap(uint3 dtid : SV_DispatchThreadID)
{
    if (any(dtid.xy >= 256u))
        return;

    RWTexture2D<float4> uWeather = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];

    // Toroidal world-aligned UV offset by CPU-wrapped double2 wind (zero float jitter).
    // Subtract windUv so cloud patterns physically drift WITH +wind (matching CSCloudResolve reprojection).
    float2 uv = (float2(dtid.xy) + 0.5f) / 256.0f;
    float2 windUv = vCloudWind.xy * (1.0f / 48.0f);
    float2 p0 = frac(uv - windUv);
    float2 p1 = frac(uv - windUv * 0.65f + float2(0.37f, 0.71f));

    float nCov = CloudFbm2D(p0);
    float nType = CloudFbm2D(p1);
    float nCir = CloudFbm2D(frac(uv - windUv * 1.45f + float2(0.19f, 0.53f)));

    // Shape macro coverage around globalCoverage [0..1], optionally modulated spatially by ochre Approaching Storm Fronts
    float globalCov = saturate(vCloudLayer.z);
    float localCloudTypeBase = vCloudShape.w;
    float localRain = vCloudExtraF.z;
    float localWallAnvil = 0.0f;

    if (vFlags.y == 0u && (vFrontDirWeight.w > 1e-4f || vFrontSquall.z > 1e-4f))
    {
        // Seamless camera-relative offset on the 48 km toroidal domain ([-24, +24] km, zero wrap seam!)
        float2 camUv = frac(vCamPosKm.xz * (0.001f / 48.0f) + 0.5f);
        float2 dUv = uv - camUv;
        dUv -= round(dUv);
        float2 relKm = dUv * 48.0f;

        // 16 km toroidal mesoscale squall field (3x frequency on 48 km domain -> exact periodic tile!)
        float2 squallUv = frac(uv * 3.0f - vFrontSquall.xy * (1.0f / 16.0f));
        float squallField = CloudFbm2D(squallUv);

        // Advancing weather-transition front plane (ahead = outgoing Current[0], behind = incoming Current[1])
        if (vFrontDirWeight.w > 1e-4f)
        {
            float2 frontDir = vFrontDirWeight.xy;
            float warpNoise = CloudFbm2D(frac(uv * 2.0f - vFrontSquall.xy * (0.5f / 16.0f) + float2(0.11f, 0.63f)));
            float frontWarpKm = (warpNoise - 0.5f) * 7.0f;
            // signedDistKm > 0: ahead of front (outgoing Current[0]); < 0: behind front (incoming Current[1])
            float signedDistKm = dot(relKm, frontDir) - vFrontDirWeight.z + frontWarpKm;
            float behindFront = smoothstep(3.4f, -3.4f, signedDistKm);

            float frontCov  = lerp(vFrontState0.x, vFrontState1.x, behindFront);
            float frontType = lerp(vFrontState0.y, vFrontState1.y, behindFront);
            float frontRain = lerp(vFrontState0.z, vFrontState1.z, behindFront);

            // Cumulonimbus leading-edge squall wall (steeper anvil coverage + denser darker base)
            float wallBand = exp(-(signedDistKm * signedDistKm) / 10.5f) * vFrontSquall.w;
            localWallAnvil = wallBand;
            frontCov  = saturate(frontCov + wallBand * 0.28f);
            frontType = saturate(frontType + wallBand * 0.45f);

            float fw = saturate(vFrontDirWeight.w);
            globalCov          = lerp(globalCov, frontCov, fw);
            localCloudTypeBase = lerp(localCloudTypeBase, frontType, fw);
            localRain          = lerp(localRain, frontRain, fw);
        }

        // Passing mesoscale squall cells modulate cloud density & coverage subtly without overriding clear/WFX weather
        if (vFrontSquall.z > 1e-4f && globalCov > 0.05f)
        {
            float squallDelta = (squallField - 0.5f) * 0.28f * vFrontSquall.z;
            globalCov = saturate(globalCov + squallDelta);
            localWallAnvil = saturate(localWallAnvil + saturate(squallField - 0.58f) * 1.4f * vFrontSquall.z);
        }
    }

    float cov = saturate((nCov - (1.0f - globalCov * 1.15f)) / max(0.42f, 1e-4f));
    // Smooth power curve preserves clear sky patches on partly cloudy days while filling overcast storms
    cov = saturate(lerp(cov * cov, sqrt(cov), saturate(globalCov * 1.25f - 0.25f)));
    if (globalCov <= 0.01f)
        cov = 0.0f;

    float cloudType = saturate(lerp(localCloudTypeBase * 0.6f, 1.0f, nType * 0.55f + vCloudExtraF.y * 0.45f) + localWallAnvil * 0.35f);
    float cirrus = saturate((nCir - (0.65f - 0.50f * vCloudCirrus.y)) * 2.2f) * vCloudCirrus.y;
    float densityMul = lerp(0.75f, 1.65f, saturate(localRain * 0.7f + vCloudExtraF.y * 0.6f + localWallAnvil * 0.55f)) * (0.75f + 0.5f * nType);

    uWeather[dtid.xy] = float4(cov, cloudType, cirrus, densityMul);
}

// ============================================================================
// Volumetric Cloud Density & Lighting Evaluation (three-geospatial fixes #1-#3)
// ============================================================================
float CloudHeightGradient(float hFrac, float cloudType)
{
    // Stratus (0) -> thin low flat deck; Stratocumulus (0.5) -> puffy mid; Cumulonimbus (1) -> tall anvil
    float topHeight = lerp(0.35f, 0.96f, cloudType);
    float botGrad = smoothstep(0.0f, 0.14f, hFrac);
    float topGrad = 1.0f - smoothstep(topHeight * 0.55f, topHeight, hFrac);
    return saturate(botGrad * topGrad);
}

float CloudSampleDensity(
    float3 worldKm,
    float hFrac,
    Texture3D<float4> tShape,
    Texture3D<float4> tDetail,
    Texture2D<float4> tWeather,
    SamplerState smpWrap,
    bool useDetail,
    out float outRainWeight)
{
    outRainWeight = 1.0f;
    if (hFrac <= 0.001f || hFrac >= 0.999f)
        return 0.0f;

    // 48 km toroidal weather domain
    float2 wUv = frac(worldKm.xz * (1.0f / 48.0f) + 0.5f);
    float4 weather = tWeather.SampleLevel(smpWrap, wUv, 0.0f);
    float coverage = weather.r;
    // Exact three-geospatial fix #3: NO w = 0.6 floor! Zero coverage -> exact 0 density
    if (coverage <= 1e-4f)
        return 0.0f;

    float cloudType = weather.g;
    outRainWeight = weather.a;

    float heightSignal = CloudHeightGradient(hFrac, cloudType);
    if (heightSignal <= 1e-4f)
        return 0.0f;

    // Wind shear + drift (subtract wind offset so clouds physically drift WITH +wind, matching CSCloudResolve)
    float3 samplePos = worldKm;
    samplePos.xz += -vCloudWind.xy + float2(hFrac * 0.22f, hFrac * 0.12f);

    float4 shape = tShape.SampleLevel(smpWrap, samplePos * vCloudShape.x, 0.0f);
    float shapeFbm = shape.g * 0.625f + shape.b * 0.25f + shape.a * 0.125f;
    float baseCloud = CloudRemap(shape.r, shapeFbm - 1.0f, 1.0f, 0.0f, 1.0f);
    baseCloud *= heightSignal;

    // Apply macro weather coverage without artificial haze floor
    float baseDensity = CloudRemap(baseCloud, 1.0f - coverage, 1.0f, 0.0f, 1.0f) * coverage;
    if (baseDensity <= 1e-4f)
        return 0.0f;

    float finalDensity = baseDensity;

    // Exact three-geospatial fix #2: gate detail erosion on detailAmount > 1e-4 and lerp
    float detailAmount = vCloudShape.z;
    if (useDetail && detailAmount > 1e-4f)
    {
        float4 det = tDetail.SampleLevel(smpWrap, samplePos * vCloudShape.y, 0.0f);
        float detFbm = det.r * 0.625f + det.g * 0.25f + det.b * 0.125f;
        float detMod = lerp(detFbm, 1.0f - detFbm, saturate(hFrac * 4.0f));
        float eroded = CloudRemap(baseDensity, detMod * 0.32f, 1.0f, 0.0f, 1.0f);
        finalDensity = lerp(baseDensity, eroded, detailAmount);
    }

    // Soft bottom/top feathering + global density scale (km^-1)
    return max(finalDensity * vCloudLayer.w * outRainWeight, 0.0f);
}

// ============================================================================
// 4. 1/16 Bayer Quarter-Rate Cloud Raymarch
// Bindless slots:
//   [0] = tTransmittance  (Texture2D<float4>)
//   [1] = tSkyView        (Texture2D<float4>)
//   [2] = tShape3D        (Texture3D<float4>)
//   [3] = tDetail3D       (Texture3D<float4>)
//   [4] = tWeather2D      (Texture2D<float4>)
//   [5] = uTraceColor     (RWTexture2D<float4>)
//   [6] = uTraceDepth     (RWTexture2D<float>)
//   [7] = sLinearClamp    (SamplerState)
//   [8] = sLinearWrap     (SamplerState)
// ============================================================================
static const uint2 kBayer4x4[16] =
{
    uint2(0, 0), uint2(2, 2), uint2(2, 0), uint2(0, 2),
    uint2(1, 1), uint2(3, 3), uint2(3, 1), uint2(1, 3),
    uint2(1, 0), uint2(3, 2), uint2(3, 0), uint2(1, 2),
    uint2(0, 1), uint2(2, 3), uint2(2, 1), uint2(0, 3)
};

[numthreads(8, 8, 1)]
void CSCloudTrace(uint3 dtid : SV_DispatchThreadID)
{
    uint2 traceDims = uint2(vCloudDims.zw);
    if (any(dtid.xy >= traceDims))
        return;

    Texture2D<float4>   tTrans      = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float4>   tSkyView    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    Texture3D<float4>   tShape      = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    Texture3D<float4>   tDetail     = ResourceDescriptorHeap[SKY_BINDLESS_IDX(3)];
    Texture2D<float4>   tWeather    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(4)];
    RWTexture2D<float4> uTraceCol   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(5)];
    RWTexture2D<float>  uTraceDepth = ResourceDescriptorHeap[SKY_BINDLESS_IDX(6)];
    SamplerState        smpClamp    = SamplerDescriptorHeap[SKY_BINDLESS_IDX(7)];
    SamplerState        smpWrap     = SamplerDescriptorHeap[SKY_BINDLESS_IDX(8)];

    if (vFlags.y != 0u) // underground
    {
        uTraceCol[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        uTraceDepth[dtid.xy] = 100.0f;
        return;
    }

    // Reconstruct full-cloud-grid pixel for this 4x4 Bayer sub-sample (or centered for SVP)
    uint2 cloudDims = uint2(vCloudDims.xy);
    uint2 subOff = (vFlags.z != 0u) ? uint2(1u, 1u) : kBayer4x4[vCloudParams.x & 15u];
    uint2 fullPx = min(dtid.xy * 4u + subOff, cloudDims - 1u);
    float2 uv = (float2(fullPx) + 0.5f) / float2(cloudDims);

    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 worldFar = mul(float4(ndc, 1.0f, 1.0f), mInvViewProj);
    float3 farPos = worldFar.xyz / max(abs(worldFar.w), 1e-5f);
    float3 rd = normalize(farPos - vCamPosKm.xyz);

    // Below horizon: no clouds
    if (rd.y < -0.025f)
    {
        uTraceCol[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        uTraceDepth[dtid.xy] = 100.0f;
        return;
    }

    float baseAltKm = max(vCloudLayer.x, 0.30f);
    float topAltKm  = max(vCloudLayer.y, baseAltKm + 0.50f);
    float rBot = SKY_BOTTOM_RADIUS + baseAltKm;
    float rTop = SKY_BOTTOM_RADIUS + topAltKm;
    float camR = max(SKY_BOTTOM_RADIUS + vCamPosKm.w, SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
    float3 roPlanet = float3(0.0f, camR, 0.0f);

    float2 hitBot = SkyIntersectSphere(roPlanet, rd, rBot);
    float2 hitTop = SkyIntersectSphere(roPlanet, rd, rTop);
    float tGround = SkyRaySphereDist(roPlanet, rd, SKY_BOTTOM_RADIUS);

    float tStart = 0.0f;
    float tEnd = 0.0f;
    if (camR < rBot)
    {
        tStart = max(hitBot.y, 0.0f);
        tEnd   = max(hitTop.y, 0.0f);
    }
    else if (camR <= rTop)
    {
        tStart = 0.0f;
        tEnd   = (hitBot.x > 0.0f) ? hitBot.x : max(hitTop.y, 0.0f);
    }
    else
    {
        tStart = max(hitTop.x, 0.0f);
        tEnd   = (hitBot.x > 0.0f) ? hitBot.x : max(hitTop.y, 0.0f);
    }

    if (tGround > 0.0f)
        tEnd = min(tEnd, tGround);

    const float kMaxCloudDistKm = 65.0f;
    tEnd = min(tEnd, kMaxCloudDistKm);

    // Exact three-geospatial fix #1: init frontDist = maxDist even if march skips or has zero hits
    float frontDistKm = kMaxCloudDistKm;
    float3 inScatter = float3(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;

    // Choose dominant celestial light (Sun during day/twilight, Moon at deep night)
    bool useMoonLight = (vSunDirElev.w < -0.07f) && (dot(vMoonIlluminance.rgb, float3(1,1,1)) > 1e-4f);
    float3 lightDir = normalize(useMoonLight ? vMoonDirPhase.xyz : vSunDirElev.xyz);
    float3 lightColor = useMoonLight ? (vMoonIlluminance.rgb * 1.8f) : vSunIlluminance.rgb;
    float cosTheta = dot(rd, lightDir);
    float phasePrimary = SkyCloudPhase(cosTheta, vCloudCirrus.z);
    float phaseIso = 0.25f * SKY_INV_PI;

    // Ambient sky zenith/horizon tint for shaded cloud undersides
    float3 skyAmb = max(vCloudLighting.rgb, float3(0.004f, 0.005f, 0.007f));
    float wfxBlend = vEnvColorCalib.w;
    if (vFlags.x == 0u && wfxBlend > 1e-4f)
        skyAmb = lerp(skyAmb, vWfxEmission.rgb * 0.55f, wfxBlend * 0.75f);

    if (tEnd > tStart + 0.02f && vCloudLayer.z > 0.005f)
    {
        uint steps = clamp(vCloudExtra.x, 12u, 64u);
        if (vFlags.z != 0u)
            steps = min(steps, 18u); // Fast SVP march
        uint sunSteps = clamp(vCloudExtra.y, 3u, 6u);
        float marchLen = tEnd - tStart;
        float dt = marchLen / float(steps);

        // Interleaved gradient noise per pixel for smooth sub-step dithering
        float jitter = frac(52.9829189f * frac(dot(float2(fullPx), float2(0.06711056f, 0.00583715f))) +
                            float(vCloudParams.x) * 0.0625f);
        float t = tStart + jitter * dt;

        // Transmittance from mid-cloud altitude to dominant light
        float midCloudR = SKY_BOTTOM_RADIUS + 0.5f * (baseAltKm + topAltKm);
        float3 sunTransMid = SkySampleTransmittance(tTrans, smpClamp, midCloudR, max(lightDir.y, -0.04f));
        float3 directIrr = lightColor * sunTransMid;

        float weightedDist = 0.0f;
        float weightSum = 0.0f;

        [loop]
        for (uint s = 0u; s < steps; ++s)
        {
            if (transmittance < 0.015f || t > tEnd)
                break;

            float3 pPlanet = roPlanet + rd * t;
            float pR = length(pPlanet);
            float altKm = pR - SKY_BOTTOM_RADIUS;
            float hFrac = saturate((altKm - baseAltKm) / max(topAltKm - baseAltKm, 0.05f));

            // Camera-relative km offset (zero 6.4M m float jitter!)
            float3 worldKm = float3(vCamPosKm.x * 0.001f, 0.0f, vCamPosKm.z * 0.001f) + rd * t;
            worldKm.y = altKm;

            float rainW = 1.0f;
            float dens = CloudSampleDensity(worldKm, hFrac, tShape, tDetail, tWeather, smpWrap, (vFlags.z == 0u), rainW);

            if (dens > 1e-4f)
            {
                // Light march toward Sun / Moon (three-geospatial fix #1: init tau = 0)
                float tauSun = 0.0f;
                float sunStepKm = (topAltKm - baseAltKm) * 0.14f;
                [loop]
                for (uint ls = 0u; ls < sunSteps; ++ls)
                {
                    float lt = sunStepKm * (float(ls) + 0.5f) * (1.0f + 0.35f * float(ls));
                    float3 lp = worldKm + lightDir * lt;
                    float lh = saturate((lp.y - baseAltKm) / max(topAltKm - baseAltKm, 0.05f));
                    if (lh >= 0.999f)
                        break;
                    float dummyR;
                    float ld = CloudSampleDensity(lp, lh, tShape, tDetail, tWeather, smpWrap, false, dummyR);
                    tauSun += ld * sunStepKm;
                }

                // Multi-scattering approximation (2-octave Beer-Powder silver lining)
                float beer0 = exp(-tauSun);
                float beer1 = exp(-tauSun * 0.25f) * 0.45f * vCloudCirrus.w;
                float beer2 = exp(-tauSun * 0.08f) * 0.16f * vCloudCirrus.w;
                float powder = 1.0f - 0.65f * exp(-tauSun * 2.0f);
                float directAtten = (beer0 * powder * phasePrimary) + (beer1 * lerp(phaseIso, phasePrimary, 0.4f)) + (beer2 * phaseIso);

                // Vertical ambient lighting (darker cloud bottoms, brighter tops)
                float ambHeight = lerp(0.32f, 1.0f, pow(hFrac, 0.65f));
                float3 scatterLight = directIrr * directAtten + skyAmb * (ambHeight * 0.75f);

                // Internal cloud lightning flash & blowout crimson discharge
                if (vLightningDirFlash.w > 1e-4f)
                {
                    float cosB = saturate(dot(rd, normalize(vLightningDirFlash.xyz)));
                    float boltBoost = (0.25f + 2.5f * pow(cosB, 6.0f)) * vLightningDirFlash.w;
                    scatterLight += vLightningColor.rgb * boltBoost;
                }
                if (vFlags.x == 0u && wfxBlend > 1e-4f && vWfxEmission.w > 1e-4f)
                {
                    scatterLight += vWfxEmission.rgb * (vWfxEmission.w * wfxBlend * (0.4f + 0.8f * (1.0f - hFrac)));
                }

                float sigmaT = dens;
                float stepT = exp(-sigmaT * dt);
                // Energy-conserving analytical integration across step
                float3 integ = scatterLight * (1.0f - stepT);
                inScatter += transmittance * integ;

                float sampleW = transmittance * (1.0f - stepT);
                weightedDist += t * sampleW;
                weightSum += sampleW;

                transmittance *= stepT;
            }

            t += dt;
        }

        if (weightSum > 1e-4f)
            frontDistKm = weightedDist / weightSum;
    }

    // High-altitude thin cirrus layer (single analytical intersection at ~9 km)
    if (vCloudCirrus.y > 0.01f && rd.y > 0.02f && transmittance > 0.05f)
    {
        float rCir = SKY_BOTTOM_RADIUS + max(vCloudCirrus.x, 7.0f);
        float tCir = SkyRaySphereDist(roPlanet, rd, rCir);
        if (tCir > 0.0f && tCir < 120.0f)
        {
            float3 cirWorldKm = float3(vCamPosKm.x * 0.001f, 0.0f, vCamPosKm.z * 0.001f) + rd * tCir;
            float2 wUv = frac(cirWorldKm.xz * (1.0f / 48.0f) + 0.5f);
            float cirMask = tWeather.SampleLevel(smpWrap, wUv, 0.0f).b;
            if (cirMask > 0.01f)
            {
                float3 detUvw = float3((cirWorldKm.xz - vCloudWind.xy * 1.5f) * 0.18f, 0.25f);
                float wispy = tDetail.SampleLevel(smpWrap, detUvw, 0.0f).a;
                float cirDens = saturate((cirMask * wispy - 0.12f) * 1.6f) * 0.35f;
                float cirT = exp(-cirDens);
                float3 cirSunT = SkySampleTransmittance(tTrans, smpClamp, rCir, max(lightDir.y, -0.04f));
                float3 cirLit = (lightColor * cirSunT * (0.35f + 0.65f * phasePrimary) + skyAmb * 0.6f) * (1.0f - cirT);
                inScatter += transmittance * cirLit;
                if (frontDistKm >= kMaxCloudDistKm - 0.5f && cirDens > 0.02f)
                    frontDistKm = min(tCir, kMaxCloudDistKm);
                transmittance *= cirT;
            }
        }
    }

    // Aerial perspective fade toward horizon (blends distant clouds seamlessly into atmospheric haze)
    if (transmittance < 0.999f)
    {
        float distFade = saturate((frontDistKm - 8.0f) / 52.0f);
        float horizFade = 1.0f - smoothstep(0.0f, 0.16f, rd.y);
        float apBlend = saturate(max(distFade * 0.65f, horizFade * 0.78f));

        float2 svUv = SkyDirToViewLutUv(rd, vCamPosKm.w);
        float3 horizonAtmo = max(SkySampleViewLut(tSkyView, smpClamp, svUv).rgb, 0.0f) * vSunIlluminance.rgb;
        horizonAtmo = lerp(horizonAtmo, vFogTintParams.rgb * 0.65f, saturate(vFogTintParams.w) * 0.45f);

        float opacity = 1.0f - transmittance;
        inScatter = lerp(inScatter, horizonAtmo * opacity, apBlend);
        // Smooth horizon extinction so cloud silhouette never forms a hard band at y = 0
        float fadeOut = smoothstep(-0.01f, 0.04f, rd.y);
        inScatter *= fadeOut;
        transmittance = lerp(1.0f, transmittance, fadeOut);
    }

    uTraceCol[dtid.xy] = float4(max(inScatter, 0.0f), saturate(transmittance));
    uTraceDepth[dtid.xy] = frontDistKm;
}

// ============================================================================
// 5. Wind-Compensated 1/16 Bayer Temporal Cloud Resolve + 3x3 Neighborhood Clamp
// Bindless slots:
//   [0] = tTraceColor   (Texture2D<float4>)
//   [1] = tTraceDepth   (Texture2D<float>)
//   [2] = tPrevHistCol  (Texture2D<float4>)
//   [3] = tPrevHistDep  (Texture2D<float>)
//   [4] = uCurrHistCol  (RWTexture2D<float4>)
//   [5] = uCurrHistDep  (RWTexture2D<float>)
//   [6] = sLinearClamp  (SamplerState)
// ============================================================================
[numthreads(8, 8, 1)]
void CSCloudResolve(uint3 dtid : SV_DispatchThreadID)
{
    uint2 cloudDims = uint2(vCloudDims.xy);
    if (any(dtid.xy >= cloudDims))
        return;

    Texture2D<float4>   tTraceCol   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float>    tTraceDep   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    Texture2D<float4>   tPrevCol    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    Texture2D<float>    tPrevDep    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(3)];
    RWTexture2D<float4> uCurrCol    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(4)];
    RWTexture2D<float>  uCurrDep    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(5)];
    SamplerState        smpClamp    = SamplerDescriptorHeap[SKY_BINDLESS_IDX(6)];

    uint2 traceDims = uint2(vCloudDims.zw);
    int2 traceCoord = clamp(int2(dtid.xy / 4u), int2(0, 0), int2(traceDims) - 1);

    float4 freshCol = tTraceCol.Load(int3(traceCoord, 0));
    float  freshDep = tTraceDep.Load(int3(traceCoord, 0));

    float2 uv = (float2(dtid.xy) + 0.5f) / float2(cloudDims);
    bool histValid = (vCloudLighting.w > 0.5f);

    if (!histValid)
    {
        float4 biCol = tTraceCol.SampleLevel(smpClamp, uv, 0.0f);
        float  biDep = tTraceDep.SampleLevel(smpClamp, uv, 0.0f);
        uCurrCol[dtid.xy] = biCol;
        uCurrDep[dtid.xy] = biDep;
        return;
    }

    // Compute 3x3 min/max neighborhood bounds on the fresh quarter-rate grid
    float4 minC = freshCol;
    float4 maxC = freshCol;
    float  minD = freshDep;
    float  maxD = freshDep;
    [unroll]
    for (int oy = -1; oy <= 1; ++oy)
    {
        [unroll]
        for (int ox = -1; ox <= 1; ++ox)
        {
            int2 sc = clamp(traceCoord + int2(ox, oy), int2(0, 0), int2(traceDims) - 1);
            float4 c = tTraceCol.Load(int3(sc, 0));
            float  d = tTraceDep.Load(int3(sc, 0));
            minC = min(minC, c);
            maxC = max(maxC, c);
            minD = min(minD, d);
            maxD = max(maxD, d);
        }
    }

    // Wind-compensated world-space reprojection (three-geospatial fix #4)
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 worldFar = mul(float4(ndc, 1.0f, 1.0f), mInvViewProj);
    float3 farPos = worldFar.xyz / max(abs(worldFar.w), 1e-5f);
    float3 rd = normalize(farPos - vCamPosKm.xyz);

    float distM = clamp(freshDep * 1000.0f, 500.0f, 65000.0f);
    float3 curCloudWorld = vCamPosKm.xyz + rd * distM;
    float3 prevCloudWorld = curCloudWorld - float3(vCloudWind.z, 0.0f, vCloudWind.w);

    float4 prevClip = mul(float4(prevCloudWorld, 1.0f), mPrevViewProj);
    bool reprojOk = (prevClip.w > 1e-3f);
    float2 prevUv = uv;
    if (reprojOk)
    {
        float2 pNdc = prevClip.xy / prevClip.w;
        prevUv = float2(pNdc.x * 0.5f + 0.5f, 0.5f - pNdc.y * 0.5f);
        reprojOk = all(prevUv >= 0.0f) && all(prevUv <= 1.0f);
    }

    uint2 subOff = kBayer4x4[vCloudParams.x & 15u];
    bool isTracedPixel = all((dtid.xy & 3u) == subOff);

    if (!reprojOk)
    {
        uCurrCol[dtid.xy] = isTracedPixel ? freshCol : tTraceCol.SampleLevel(smpClamp, uv, 0.0f);
        uCurrDep[dtid.xy] = isTracedPixel ? freshDep : tTraceDep.SampleLevel(smpClamp, uv, 0.0f);
        return;
    }

    float4 histCol = tPrevCol.SampleLevel(smpClamp, prevUv, 0.0f);
    float  histDep = tPrevDep.SampleLevel(smpClamp, prevUv, 0.0f);

    // Tight neighborhood clamp kills ghosting on fast turns and dynamic lighting changes
    float4 clampedHist = clamp(histCol, minC, maxC);
    float  clampedDep  = clamp(histDep, minD, maxD);

    if (isTracedPixel)
    {
        // Freshly raymarched pixel: mostly fresh with gentle temporal stabilization
        uCurrCol[dtid.xy] = lerp(freshCol, clampedHist, 0.25f);
        uCurrDep[dtid.xy] = lerp(freshDep, clampedDep, 0.25f);
    }
    else
    {
        // Reprojected 15/16 pixels: clamped history gently pulled toward neighborhood bilinear
        float4 biCol = tTraceCol.SampleLevel(smpClamp, uv, 0.0f);
        uCurrCol[dtid.xy] = lerp(clampedHist, biCol, 0.08f);
        uCurrDep[dtid.xy] = lerp(clampedDep, freshDep, 0.08f);
    }
}

// ============================================================================
// 6. Wave 5.3b (Part D.2a): solstice World-Texel-Snapped Cloud Shadow Map
// Produces a 512x512 R16_FLOAT orthographic transmittance map along base_sun_dir.
// Because texel origin is snapped to exact integer multiples of (extent / 512)
// in light-ortho space (R, U) and ray intersection with y = baseAltKm is
// invariant to motion along L, shadows NEVER shimmer as the player walks or turns!
// Bindless slots:
//   [0] = tShape3D      (Texture3D<float4>)
//   [1] = tDetail3D     (Texture3D<float4>)
//   [2] = tWeather2D    (Texture2D<float4>)
//   [3] = uCloudShadow  (RWTexture2D<float>)
//   [4] = sLinearWrap   (SamplerState)
// ============================================================================
[numthreads(8, 8, 1)]
void CSCloudShadowMap(uint3 dtid : SV_DispatchThreadID)
{
    uint shadowRes = uint(round(1.0f / max(vCloudShadowParams.z, 1e-6f)));
    if (any(dtid.xy >= shadowRes))
        return;

    RWTexture2D<float> uCloudShadow = ResourceDescriptorHeap[SKY_BINDLESS_IDX(3)];

    float3 sunDir = normalize(vSunDirElev.xyz);
    if (vFlags.y != 0u || vCloudShadowParams.w < 0.5f || sunDir.y <= 0.015f || vCloudLayer.z <= 0.005f)
    {
        uCloudShadow[dtid.xy] = 1.0f;
        return;
    }

    Texture3D<float4> tShape   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture3D<float4> tDetail  = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    Texture2D<float4> tWeather = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    SamplerState      smpWrap  = SamplerDescriptorHeap[SKY_BINDLESS_IDX(4)];

    float2 uv = (float2(dtid.xy) + 0.5f) * vCloudShadowParams.z;

    // Exact inverse of consumer projection:
    //   u = (dot(P, R) - snappedCx) / extent + 0.5  ==>  ox = (u - 0.5) * extent + snappedCx
    float extentM = vCloudShadowParams.x;
    float ox = (uv.x - 0.5f) * extentM + vCloudShadowAxisX.w;
    float oy = (uv.y - 0.5f) * extentM + vCloudShadowAxisY.w;
    float3 pTexelKm = (vCloudShadowAxisX.xyz * ox + vCloudShadowAxisY.xyz * oy) * 0.001f;

    float baseAltKm = max(vCloudLayer.x, 0.30f);
    float topAltKm  = max(vCloudLayer.y, baseAltKm + 0.50f);
    float invLy = 1.0f / max(sunDir.y, 0.02f);

    float tStart = (baseAltKm - pTexelKm.y) * invLy;
    float tEnd   = (topAltKm  - pTexelKm.y) * invLy;
    float marchLen = min(max(tEnd - tStart, 0.05f), 7.5f);

    const uint kSteps = 8u;
    float dt = marchLen / float(kSteps);
    float tau = 0.0f;

    [unroll]
    for (uint s = 0u; s < kSteps; ++s)
    {
        float t = tStart + (float(s) + 0.5f) * dt;
        float3 sampleKm = pTexelKm + sunDir * t;
        float hFrac = saturate((sampleKm.y - baseAltKm) / max(topAltKm - baseAltKm, 0.05f));
        float rainW = 1.0f;
        float dens = CloudSampleDensity(sampleKm, hFrac, tShape, tDetail, tWeather, smpWrap, false, rainW);
        tau += dens * dt;
    }

    // Subtle high-altitude cirrus veil contribution
    if (vCloudCirrus.y > 0.02f)
    {
        float tCir = (max(vCloudCirrus.x, 7.0f) - pTexelKm.y) * invLy;
        float3 cirKm = pTexelKm + sunDir * tCir;
        float2 cirUv = frac(cirKm.xz * (1.0f / 48.0f) + 0.5f);
        float cirMask = tWeather.SampleLevel(smpWrap, cirUv, 0.0f).b;
        tau += cirMask * 0.16f;
    }

    // Soft Beer-Lambert + silver-lining multi-scatter transmittance
    float beer = exp(-tau * 1.15f);
    float ms   = exp(-tau * 0.28f) * 0.24f;
    float rawTrans = saturate(beer * 0.80f + ms);

    // Smoothly lift cloud shadows near sunrise/sunset so twilight sun never snaps
    float horizonAtten = smoothstep(0.015f, 0.14f, sunDir.y);
    float effStrength = saturate(vCloudShadowParams.y) * horizonAtten;
    float trans = lerp(1.0f, rawTrans, effStrength);

    // Smooth outer border fade to 1.0 inside the map so distant terrain never sees a hard box edge
    float2 edgeDist = abs(uv - 0.5f) * 2.0f;
    float edgeFade = 1.0f - smoothstep(0.82f, 0.98f, max(edgeDist.x, edgeDist.y));
    uCloudShadow[dtid.xy] = lerp(1.0f, trans, edgeFade);
}

// ============================================================================
// 7. Wave 5.3b (Part D.2a): Direct Sun Accumulator Cloud Shadow Multiply
// Runs unconditionally after render_sun_cascades() (DXR, raster, and True PIP
// SVP) before DEFER_SELF_ILLUM and dynamic lights so rt_Accumulator contains
// ONLY direct sun lighting while rt_ssfx_sss stays pure geometric shadow!
// Bindless slots:
//   [0] = tPos          (Texture2D<float4>)
//   [1] = tCloudShadow  (Texture2D<float>)
//   [2] = tMv           (Texture2D<float4> or SKY_INVALID_SRV)
//   [3] = uAccum        (RWTexture2D<float4>)
//   [4] = sLinearClamp  (SamplerState)
// ============================================================================
[numthreads(8, 8, 1)]
void CSApplyCloudShadows(uint3 dtid : SV_DispatchThreadID)
{
    uint2 dims = uint2(vScreenParams.xy);
    if (any(dtid.xy >= dims) || vCloudShadowParams.w < 0.5f || vFlags.y != 0u)
        return;

    Texture2D<float4>   tPos         = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float>    tCloudShadow = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    RWTexture2D<float4> uAccum       = ResourceDescriptorHeap[SKY_BINDLESS_IDX(3)];
    SamplerState        smpClamp     = SamplerDescriptorHeap[SKY_BINDLESS_IDX(4)];

    float viewZ = tPos.Load(int3(dtid.xy, 0)).z;
    if (viewZ <= 0.005f || isnan(viewZ) || isinf(viewZ))
        return;

    bool isHud = false;
    uint mvIdx = SKY_BINDLESS_IDX(2);
    if (mvIdx != SKY_INVALID_SRV)
    {
        Texture2D<float4> tMv = ResourceDescriptorHeap[mvIdx];
        float mvz = tMv.Load(int3(dtid.xy, 0)).b;
        isHud = abs(abs(mvz) - 1.0f) <= 0.05f;
    }

    float3 worldPos = vCamPosKm.xyz;
    if (!isHud)
    {
        float2 uv = (float2(dtid.xy) + 0.5f) * vScreenParams.zw;
        float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        float4 worldFar = mul(float4(ndc, 1.0f, 1.0f), mInvViewProj);
        float3 farPos = worldFar.xyz / max(abs(worldFar.w), 1e-5f);
        float3 rd = normalize(farPos - vCamPosKm.xyz);
        float3 camFwd = normalize(mInvView[2].xyz);
        float cosTheta = max(dot(rd, camFwd), 0.1f);
        worldPos = vCamPosKm.xyz + rd * (viewZ / cosTheta);
    }

    float2 shadowUv = float2(
        dot(worldPos, vCloudShadowU.xyz) + vCloudShadowU.w,
        dot(worldPos, vCloudShadowV.xyz) + vCloudShadowV.w);
    if (any(shadowUv <= 0.0f) || any(shadowUv >= 1.0f))
        return;

    float2 edgeDist = abs(shadowUv - 0.5f) * 2.0f;
    float edgeFade = 1.0f - smoothstep(0.82f, 0.98f, max(edgeDist.x, edgeDist.y));
    float cloudTrans = lerp(1.0f, saturate(tCloudShadow.SampleLevel(smpClamp, shadowUv, 0.0f)), edgeFade);
    if (cloudTrans < 0.999f)
        uAccum[dtid.xy] = uAccum[dtid.xy] * cloudTrans;
}
