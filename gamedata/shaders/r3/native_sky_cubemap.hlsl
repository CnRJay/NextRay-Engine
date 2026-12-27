// ============================================================================
// NextRay-Engine — Wave 5.3a (Part D.1) Amortized Real-Time SkyLight Cubemap Bake
//   1. CSBakeSkyFace        : 128x128x6 RGBA16F ($user$sky0/1 — X-Ray dome mapped)
//   2. CSDownsampleCubeMip  : 2x2 mip chain generation for both sky & irr cubes
//   3. CSBakeIrradianceFace : 32x32x6   RGBA16F ($user$env_s0/1 — full-sphere cosine irr)
// ============================================================================

#include "native_sky_common.hlsli"

// Fast single-layer cloud evaluation for cubemap baking (fast, consistent with 3D clouds)
float4 SkyBakeFastCloud(
    float3 worldDir,
    Texture2D<float4> tTrans,
    Texture2D<float4> tWeather,
    SamplerState smpClamp,
    SamplerState smpWrap)
{
    if (worldDir.y <= 0.02f || vCloudLayer.z <= 0.005f)
        return float4(0.0f, 0.0f, 0.0f, 1.0f);

    float midAltKm = 0.5f * (vCloudLayer.x + vCloudLayer.y);
    float camR = max(SKY_BOTTOM_RADIUS + vCamPosKm.w, SKY_BOTTOM_RADIUS + SKY_MIN_HEIGHT_KM);
    float tHit = SkyRaySphereDist(float3(0.0f, camR, 0.0f), worldDir, SKY_BOTTOM_RADIUS + midAltKm);
    if (tHit <= 0.0f || tHit > 65.0f)
        return float4(0.0f, 0.0f, 0.0f, 1.0f);

    float3 hitKm = float3(vCamPosKm.x * 0.001f, 0.0f, vCamPosKm.z * 0.001f) + worldDir * tHit;
    float2 wUv = frac(hitKm.xz * (1.0f / 48.0f) + 0.5f);
    float4 w = tWeather.SampleLevel(smpWrap, wUv, 0.0f);
    float cov = saturate(w.r + w.b * 0.25f);
    if (cov <= 0.01f)
        return float4(0.0f, 0.0f, 0.0f, 1.0f);

    float fade = smoothstep(0.02f, 0.14f, worldDir.y) * (1.0f - saturate((tHit - 12.0f) / 53.0f) * 0.65f);
    float opacity = saturate(cov * 0.85f * fade);

    bool useMoon = (vSunDirElev.w < -0.07f);
    float3 lDir = normalize(useMoon ? vMoonDirPhase.xyz : vSunDirElev.xyz);
    float3 lCol = useMoon ? (vMoonIlluminance.rgb * 1.5f) : vSunIlluminance.rgb;
    float3 lTrans = SkySampleTransmittance(tTrans, smpClamp, SKY_BOTTOM_RADIUS + midAltKm, max(lDir.y, -0.04f));
    float phase = SkyCloudPhase(dot(worldDir, lDir), vCloudCirrus.z);
    float3 lit = lCol * lTrans * (0.28f + 0.55f * phase) * lerp(0.55f, 1.0f, 1.0f - cov * 0.5f) +
                 max(vCloudLighting.rgb, float3(0.004f, 0.005f, 0.007f)) * 0.65f;

    float wfxBlend = vEnvColorCalib.w;
    if (vFlags.x == 0u && wfxBlend > 1e-4f)
        lit = lerp(lit, vWfxEmission.rgb * (0.55f + 0.45f * vWfxEmission.w), wfxBlend * 0.75f);

    return float4(lit * opacity, 1.0f - opacity);
}

// ============================================================================
// 1. Bake Sky Radiance Cubemap Mip 0 (128x128, face = vCloudParams.z or z-dispatch)
// Bindless slots:
//   [0] = tTransmittance  (Texture2D<float4>)
//   [1] = tSkyView        (Texture2D<float4>)
//   [2] = tWeather2D      (Texture2D<float4>)
//   [3] = uSkyCubeMip0    (RWTexture2DArray<float4>)
//   [4] = sLinearClamp    (SamplerState)
//   [5] = sLinearWrap     (SamplerState)
// ============================================================================
[numthreads(8, 8, 1)]
void CSBakeSkyFace(uint3 dtid : SV_DispatchThreadID)
{
    uint faceSize = vCloudParams.w;
    if (dtid.x >= faceSize || dtid.y >= faceSize)
        return;

    uint face = vCloudParams.z + dtid.z;
    if (face >= 6u)
        return;

    Texture2D<float4>        tTrans   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float4>        tSkyView = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    Texture2D<float4>        tWeather = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    RWTexture2DArray<float4> uCube    = ResourceDescriptorHeap[SKY_BINDLESS_IDX(3)];
    SamplerState             smpClamp = SamplerDescriptorHeap[SKY_BINDLESS_IDX(4)];
    SamplerState             smpWrap  = SamplerDescriptorHeap[SKY_BINDLESS_IDX(5)];

    float2 uv = (float2(dtid.xy) + 0.5f) / float(faceSize);
    // Exact inverse X-Ray dome mapping so SSR, DXR Reflections & ssfx_water align 1:1
    float3 worldDir = SkyCubeFaceToXRayDomeWorldDir(face, uv);

    // Evaluate physical sky + fast cloud layer (exclude harsh sun disc spike from glossy cube specular)
    float3 skyRad = SkyEvaluateFullAtmosphere(worldDir, tTrans, tSkyView, smpClamp, false);
    float4 cloud = SkyBakeFastCloud(worldDir, tTrans, tWeather, smpClamp, smpWrap);
    float3 totalRad = skyRad * cloud.a + cloud.rgb;

    // Normalize by vSkyColorCalib.rgb = max(base_sky_color, 0.002) * 1.7 so SSR/DXR Reflections
    // (which multiply by max(vSkyColor.rgb, 0.002) * 1.7) recover the exact physical linear radiance even at night/dusk!
    float3 skyNorm = clamp(totalRad / max(vSkyColorCalib.rgb, float3(0.0034f, 0.0034f, 0.0034f)), 0.0f, 64.0f);

    // Optional Legacy WFX Skybox Blend (r5_sky_wfx_mode == 1) with pre-rotated sky_rotation
    float wfxBlend = vEnvColorCalib.w;
    if (vFlags.x == 1u && wfxBlend > 1e-4f &&
        vCloudExtra.z != SKY_INVALID_SRV && vCloudExtra.w != SKY_INVALID_SRV)
    {
        TextureCube<float4> tLeg0 = ResourceDescriptorHeap[vCloudExtra.z];
        TextureCube<float4> tLeg1 = ResourceDescriptorHeap[vCloudExtra.w];

        // Pre-rotate legacy WFX cubemap by sky_rotation so baked cube stays world-space (outSkyRot = 0)
        float sR, cR;
        sincos(vLightningColor.w, sR, cR);
        float3 rotDir = float3(worldDir.x * cR - worldDir.z * sR, worldDir.y, worldDir.x * sR + worldDir.z * cR);
        float3 da = abs(rotDir);
        float3 domeDir = rotDir / max(da.x, max(da.y, da.z));
        domeDir.y = domeDir.y * 2.0f - 1.0f;

        float3 leg0 = tLeg0.SampleLevel(smpClamp, domeDir, 0.0f).rgb;
        float3 leg1 = tLeg1.SampleLevel(smpClamp, domeDir, 0.0f).rgb;
        float3 leg = lerp(leg0, leg1, saturate(vCloudExtraF.x));
        skyNorm = lerp(skyNorm, leg, wfxBlend);
    }

    uCube[uint3(dtid.xy, face)] = float4(skyNorm, 1.0f);
}

// ============================================================================
// 2. 2x2 Box Mipmap Downsample for Cubemap Array Faces
// Bindless slots:
//   [0] = tSrcMipArray (Texture2DArray<float4>)
//   [1] = uDstMipArray (RWTexture2DArray<float4>)
// ============================================================================
[numthreads(8, 8, 1)]
void CSDownsampleCubeMip(uint3 dtid : SV_DispatchThreadID)
{
    uint dstSize = vCloudParams.w;
    if (dtid.x >= dstSize || dtid.y >= dstSize)
        return;

    uint face = vCloudParams.z + dtid.z;
    if (face >= 6u)
        return;

    Texture2DArray<float4>   tSrc = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    RWTexture2DArray<float4> uDst = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];

    int2 srcBase = int2(dtid.xy * 2u);
    int maxSrc = int(dstSize * 2u) - 1;
    int2 p00 = clamp(srcBase + int2(0, 0), int2(0, 0), int2(maxSrc, maxSrc));
    int2 p10 = clamp(srcBase + int2(1, 0), int2(0, 0), int2(maxSrc, maxSrc));
    int2 p01 = clamp(srcBase + int2(0, 1), int2(0, 0), int2(maxSrc, maxSrc));
    int2 p11 = clamp(srcBase + int2(1, 1), int2(0, 0), int2(maxSrc, maxSrc));

    float4 avg = 0.25f * (
        tSrc.Load(int4(p00, int(face), 0)) +
        tSrc.Load(int4(p10, int(face), 0)) +
        tSrc.Load(int4(p01, int(face), 0)) +
        tSrc.Load(int4(p11, int(face), 0)));

    uDst[uint3(dtid.xy, face)] = avg;
}

// ============================================================================
// 3. Cosine-Weighted Hemisphere Irradiance Cubemap Bake (32x32x6)
// Standard full-sphere cubemap for combine_1 hmodel & DxrSampleSkyDomeIrradiance
// Bindless slots:
//   [0] = tTransmittance  (Texture2D<float4>)
//   [1] = tSkyView        (Texture2D<float4>)
//   [2] = tWeather2D      (Texture2D<float4>)
//   [3] = uIrrCubeMip0    (RWTexture2DArray<float4>)
//   [4] = sLinearClamp    (SamplerState)
//   [5] = sLinearWrap     (SamplerState)
// ============================================================================
[numthreads(8, 8, 1)]
void CSBakeIrradianceFace(uint3 dtid : SV_DispatchThreadID)
{
    uint faceSize = vCloudParams.w;
    if (dtid.x >= faceSize || dtid.y >= faceSize)
        return;

    uint face = vCloudParams.z + dtid.z;
    if (face >= 6u)
        return;

    Texture2D<float4>        tTrans   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float4>        tSkyView = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    Texture2D<float4>        tWeather = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    RWTexture2DArray<float4> uIrr     = ResourceDescriptorHeap[SKY_BINDLESS_IDX(3)];
    SamplerState             smpClamp = SamplerDescriptorHeap[SKY_BINDLESS_IDX(4)];
    SamplerState             smpWrap  = SamplerDescriptorHeap[SKY_BINDLESS_IDX(5)];

    float2 uv = (float2(dtid.xy) + 0.5f) / float(faceSize);
    float3 N = normalize(SkyCubeFaceVector(face, uv));

    // Orthonormal tangent frame around N
    float3 upRef = (abs(N.y) < 0.95f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(upRef, N));
    float3 B = cross(N, T);

    // Zenith reference sky luminance for ATMOS_CUBE_LEVEL = 1.75 calibration (zero exposure pop on toggle)
    float3 zenithRad = SkyEvaluateFullAtmosphere(float3(0.0f, 1.0f, 0.0f), tTrans, tSkyView, smpClamp, false);
    float3 horizRad  = SkyEvaluateFullAtmosphere(normalize(float3(1.0f, 0.12f, 0.0f)), tTrans, tSkyView, smpClamp, false);
    float3 groundBounce = (zenithRad * 0.35f + horizRad * 0.65f) * vGroundAlbedo.rgb * 0.65f;

    const uint kSamples = 32u;
    const float kGoldenAngle = 2.399963229728653f;
    float3 irrSum = float3(0.0f, 0.0f, 0.0f);

    [loop]
    for (uint i = 0u; i < kSamples; ++i)
    {
        // Cosine-weighted hemisphere sampling (Malley's method)
        float u1 = (float(i) + 0.5f) / float(kSamples);
        float r = sqrt(u1);
        float phi = kGoldenAngle * float(i);
        float3 localDir = float3(r * cos(phi), r * sin(phi), sqrt(max(1.0f - u1, 0.0f)));
        float3 sampleDir = normalize(T * localDir.x + B * localDir.y + N * localDir.z);

        float3 rad;
        if (sampleDir.y >= -0.02f)
        {
            rad = SkyEvaluateFullAtmosphere(sampleDir, tTrans, tSkyView, smpClamp, false);
            float4 cld = SkyBakeFastCloud(sampleDir, tTrans, tWeather, smpClamp, smpWrap);
            rad = rad * cld.a + cld.rgb;
        }
        else
        {
            rad = groundBounce;
        }
        irrSum += rad;
    }

    float3 irrLin = irrSum * (1.0f / float(kSamples));

    // Normalize directional physical irradiance into X-Ray's sRGB [0..1] cubemap contract
    // (DxrSampleSkyDomeIrradiance computes pow(saturate(e0), 2.2) * envColLin where envColLin includes ATMOS_CUBE_LEVEL=1.75)
    float refScale = max(dot(zenithRad * 0.55f + horizRad * 0.45f, float3(0.2126f, 0.7152f, 0.0722f)) * vSkyColorCalib.w, 0.025f);
    float3 normalizedLin = saturate(irrLin / refScale);
    float3 srgbIrr = pow(max(normalizedLin, 1e-5f), 1.0f / 2.2f);

    // Optional Legacy WFX Irradiance Blend (r5_sky_wfx_mode == 1)
    float wfxBlend = vEnvColorCalib.w;
    if (vFlags.x == 1u && wfxBlend > 1e-4f &&
        vCloudExtra.z != SKY_INVALID_SRV && vCloudExtra.w != SKY_INVALID_SRV)
    {
        TextureCube<float4> tLeg0 = ResourceDescriptorHeap[vCloudExtra.z];
        TextureCube<float4> tLeg1 = ResourceDescriptorHeap[vCloudExtra.w];
        float3 leg0 = tLeg0.SampleLevel(smpClamp, N, 2.0f).rgb;
        float3 leg1 = tLeg1.SampleLevel(smpClamp, N, 2.0f).rgb;
        srgbIrr = lerp(srgbIrr, lerp(leg0, leg1, saturate(vCloudExtraF.x)), wfxBlend);
    }

    uIrr[uint3(dtid.xy, face)] = float4(saturate(srgbIrr), 1.0f);
}
