// ============================================================================
// Native DX12 DXR 1.1 Hybrid Ray-Traced Reflections (SM 6.6 DXIL Bindless)
// ============================================================================
// Combines fast Hi-Z Screen-Space Reflections (for live dynamic objects, NPCs,
// weapons, campfires) with Hardware DXR 1.1 Inline RayQuery off-screen tracing
// backed by our 2-Cascade 3D World GI Radiance Clipmap + calibrated live skybox!
// Also outputs exact Specular Hit Distance (meters) for NVIDIA DLSS Ray Reconstruction.

#include "native_dxr_common.hlsli"

cbuffer DxrReflRootIndices : register(b0)
{
    uint g_tlasSrvIdx;
    uint g_hizSrvIdx;
    uint g_posSrvIdx;
    uint g_colSrvIdx;
    uint g_sceneSrvIdx;
    uint g_mvSrvIdx;
    uint g_stbnSrvIdx;
    uint g_env0SrvIdx;
    uint g_env1SrvIdx;
    uint g_tonemapSrvIdx;
    uint g_wgiClip0SrvIdx;    // CSMain: WGI clip0 SRV          | CSResolve: hitDist R16F SRV
    uint g_wgiClip1SrvIdx;
    uint g_outRawUavIdx;      // CSMain: R16G16B16A16F raw refl | CSResolve: resolved out UAV
    uint g_outMetaUavIdx;     // CSMain: R8G8B8A8 meta          | CSResolve: raw SRV
    uint g_outHitDistUavIdx;  // CSMain: R16F specular hitDist  | CSResolve: meta SRV
    uint g_extraIdx;          // CSResolve: prev resolved history SRV
};

cbuffer DxrReflPassCB : register(b1)
{
    row_major float4x4 mView;
    row_major float4x4 mInvView;
    row_major float4x4 mProj;
    row_major float4x4 mPrevViewProj;

    float4 vScreenParams;     // x = W, y = H, z = 1/W, w = 1/H
    float4 vProjParams;       // P00, P11, P20, P21
    float4 vSsrParams;        // x = worldInt, y = skyInt, z = wpnInt, w = maxWpn
    float4 vSsrConfig;        // x = hizSteps, y = maxRoughness, z = temporalWeight, w = envBlend
    float4 vSsrEnv;           // xyz = hemiSkyColor, w = rainDensity
    float4 vSsrFog;           // x = fogNear, y = invFogRange, z = maxDist, w = isUnderground
    float4 vSsrExtra;         // x = sunLuma, y = skyRotation, z = frameMod64, w = hizMipCount
    float4 vSkyColor;         // xyz = live sky_color, w = flagsBits (asuint)
    float4 vFogColorWorld;    // xyz = live fog_color, w = fogFar
    uint4  vSamplers;         // x = pointClamp, y = linearClamp, z = linearWrap, w = quality
};

cbuffer DxrReflWgiCB : register(b2)
{
    DxrSceneCBData g_scene;
};

float DxrReflLuma(float3 c)
{
    return dot(max(c, 0.0f), float3(0.2126f, 0.7152f, 0.0722f));
}

float DxrReflReinhardLuma(float3 c)
{
    float y = DxrReflLuma(c);
    return y / (1.0f + y);
}

float3 DxrReflReinhardCompress(float3 c)
{
    float y = DxrReflLuma(c);
    return max(c, 0.0f) / (1.0f + y);
}

float3 DxrReflReinhardInvert(float3 c)
{
    float y = min(DxrReflLuma(c), 0.96f);
    return max(c, 0.0f) / max(1.0f - y, 0.04f);
}

float3 DxrReflRgbToYCoCg(float3 rgb)
{
    float y  =  0.25f * rgb.r + 0.50f * rgb.g + 0.25f * rgb.b;
    float co =  0.50f * rgb.r                 - 0.50f * rgb.b;
    float cg = -0.25f * rgb.r + 0.50f * rgb.g - 0.25f * rgb.b;
    return float3(y, co, cg);
}

float3 DxrReflYCoCgToRgb(float3 ycocg)
{
    float t = ycocg.x - ycocg.z;
    return max(float3(t + ycocg.y, ycocg.x + ycocg.z, t - ycocg.y), 0.0f);
}

// iso-native perspective slope-variance specular glint on perturbed flat water / puddles
float EvaluateSlopeVarianceGlint(float3 worldN, float3 e, float3 L, float roughness, float lightSize)
{
    if (L.y <= 0.01f || e.y < 0.05f)
        return 0.0f;

    float3 h = normalize(L + e);
    float hy = dot(h, worldN);
    float ey = dot(e, worldN);
    if (hy < 0.05f || ey < 0.05f || h.y < 0.05f)
        return 0.0f;

    float3 hTan = h - worldN * hy;
    float mSq = dot(hTan, hTan) / (hy * hy);
    float W = max(roughness * roughness * 0.5f, 0.0012f) + 0.5f * lightSize * lightSize;
    float hy2 = hy * hy;
    float hy4 = hy2 * hy2;
    float F = DxrFresnelDielectric(saturate(dot(e, h)), 1.333f);
    float g = exp(-mSq / W) / max(DXR_PI * W * hy4, 1e-5f) * F / (4.0f * ey);
    return g / (1.0f + g * 0.25f);
}

float3 SampleCalibratedSky(float3 worldReflDir, float roughness, float hemiVis, bool isPuddle)
{
    if (vSsrFog.w > 0.5f)
        return float3(0.0f, 0.0f, 0.0f);

    float upMask = isPuddle ? smoothstep(-0.06f, 0.16f, worldReflDir.y) : smoothstep(-0.02f, 0.36f, worldReflDir.y);
    float skyVis = (isPuddle ? smoothstep(0.04f, 0.35f, hemiVis) : smoothstep(0.06f, 0.50f, hemiVis)) * upMask;
    if (skyVis <= 0.002f)
        return float3(0.0f, 0.0f, 0.0f);

    float3 d = normalize(float3(worldReflDir.x, max(worldReflDir.y, 0.015f), worldReflDir.z));
    float sRot, cRot;
    sincos(vSsrExtra.y, sRot, cRot);
    float3 skyDir = float3(d.x * cRot - d.z * sRot, d.y, d.x * sRot + d.z * cRot);
    float3 da = abs(skyDir);
    float3 domeDir = skyDir / max(da.x, max(da.y, da.z));
    domeDir.y = domeDir.y * 2.0f - 1.0f;

    SamplerState smpLinear = SamplerDescriptorHeap[vSamplers.y];
    TextureCube<float4> env0 = ResourceDescriptorHeap[g_env0SrvIdx];
    TextureCube<float4> env1 = ResourceDescriptorHeap[g_env1SrvIdx];
    Texture2D<float4> tmTex  = ResourceDescriptorHeap[g_tonemapSrvIdx];

    float mip = isPuddle ? clamp(roughness * 2.0f, 0.0f, 1.5f) : clamp(roughness * 4.5f, 0.0f, 4.5f);
    float3 e0 = env0.SampleLevel(smpLinear, domeDir, mip).rgb;
    float3 e1 = env1.SampleLevel(smpLinear, domeDir, mip).rgb;
    float3 env = lerp(e0, e1, saturate(vSsrConfig.w));

    float3 skyTint = max(vSkyColor.rgb, float3(0.002f, 0.002f, 0.002f)) * 1.7f;
    float3 cubeSky = env * skyTint;
    float horizonBlend = 1.0f - smoothstep(0.0f, 0.14f, d.y);
    cubeSky = lerp(cubeSky, vFogColorWorld.rgb * 1.35f, horizonBlend * 0.45f);

    float rawTm = tmTex.Load(int3(0, 0, 0)).x;
    float tmScale = (isnan(rawTm) || isinf(rawTm)) ? 1.0f : clamp(rawTm, 0.35f, 2.5f);
    float3 exposedSky = cubeSky * tmScale;
    float3 tonemappedSky = (exposedSky * (1.0f + exposedSky * (1.0f / 2.89f))) / (exposedSky + 1.0f);

    float skyLuma = dot(vSkyColor.rgb, float3(0.2126f, 0.7152f, 0.0722f));
    float nightSkyDamp = lerp(0.55f, 1.0f, smoothstep(0.008f, 0.055f, skyLuma));
    return clamp(tonemappedSky * (vSsrParams.y * nightSkyDamp), 0.0f, 3.0f);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint2 dims = uint2(vScreenParams.xy);
    if (any(id.xy >= dims))
        return;

    Texture2D<float2> hizTex   = ResourceDescriptorHeap[g_hizSrvIdx];
    Texture2D<float4> posTex   = ResourceDescriptorHeap[g_posSrvIdx];
    Texture2D<float4> colTex   = ResourceDescriptorHeap[g_colSrvIdx];
    Texture2D<float4> sceneTex = ResourceDescriptorHeap[g_sceneSrvIdx];
    Texture2D<float4> mvTex    = ResourceDescriptorHeap[g_mvSrvIdx];
    Texture3D<float4> stbnTex  = ResourceDescriptorHeap[g_stbnSrvIdx];

    RWTexture2D<float4> outRaw     = ResourceDescriptorHeap[g_outRawUavIdx];
    RWTexture2D<float4> outMeta    = ResourceDescriptorHeap[g_outMetaUavIdx];
    RWTexture2D<float>  outHitDist = ResourceDescriptorHeap[g_outHitDistUavIdx];

    SamplerState smpPoint      = SamplerDescriptorHeap[vSamplers.x];
    SamplerState smpLinear     = SamplerDescriptorHeap[vSamplers.y];
    SamplerState smpLinearWrap = SamplerDescriptorHeap[vSamplers.z];

    const uint flags = asuint(vSkyColor.w);
    const uint isStereo = flags & 1u;
    const uint isHemiSq = (flags >> 1u) & 1u;

    float4 gpos = posTex.Load(int3(id.xy, 0));
    float4 gcol = colTex.Load(int3(id.xy, 0));
    float hudMask = mvTex.Load(int3(id.xy, 0)).b;
    float gloss = gcol.a;
    float viewZ = gpos.z;

    if (viewZ <= 0.001f || viewZ >= vSsrFog.z || isnan(viewZ) || isinf(viewZ))
    {
        outRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        outMeta[id.xy] = float4(0.0f, 1.0f, 0.0f, 0.0f);
        outHitDist[id.xy] = 0.0f;
        return;
    }

    bool isHud = DxrIsHudTag(hudMask);
    float mtl = DxrUnpackMtl(gpos.w);
    bool isFlora = DxrIsFloraMtl(mtl) || DxrIsFloraTag(hudMask);
    bool isTerrain = (abs(mtl - 1.311828f) <= 0.030f) || (hudMask <= -0.25f && hudMask >= -0.35f);
    bool isAtmosPbrTerrain = (abs(mtl * (31.0f / 1.333333f) - 30.0f) < 0.25f);
    bool isAtmosCloth = (!isTerrain && !isFlora && DxrIsAtmosPbrWorldOrHud(mtl, isHud) && DxrAtmosPbrCloth(gcol));
    if (isAtmosCloth)
    {
        outRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        outMeta[id.xy] = float4(0.0f, 1.0f, 0.0f, 0.0f);
        outHitDist[id.xy] = 0.0f;
        return;
    }

    float roughness = clamp(1.0f - saturate(gloss * 1.05f), 0.02f, 0.98f);
    bool needExtTerrainCheck = (!isHud && isTerrain);
    bool maybeExtNonTerrainPuddle = (!isHud && !isTerrain && !isFlora && gloss > 0.72f);

    if (!needExtTerrainCheck && !maybeExtNonTerrainPuddle && (roughness > vSsrConfig.y || gloss < 0.16f))
    {
        outRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        outMeta[id.xy] = float4(0.0f, roughness, 0.0f, 0.0f);
        outHitDist[id.xy] = 0.0f;
        return;
    }

    float2 uv = (float2(id.xy) + 0.5f) * vScreenParams.zw;
    float3 viewPos = DxrReconstructViewPos(uv, viewZ, vProjParams);
    float3 viewN = DxrUnpackViewNormal(gpos.xy, isStereo);
    float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
    float3 worldN = normalize(mul(float4(viewN, 0.0f), mInvView).xyz);

    float puddleMask = 0.0f;
    float puddleDepth = 0.0f;
    bool isPuddle = false;
    if (needExtTerrainCheck)
    {
        float extPuddle = 0.0f;
        if (isAtmosPbrTerrain)
        {
            uint a = f32tof16(gpos.x) & 0x7FFFu;
            uint span = (uint)clamp(13 - (int)(a >> 10), 1, 4);
            uint mBits = (1u << span) - 1u;
            extPuddle = (float)(a & mBits) / (float)mBits;
        }
        else
        {
            extPuddle = smoothstep(0.52f, 0.78f, gloss) * smoothstep(0.90f, 0.98f, worldN.y);
        }
        if (extPuddle <= 0.04f)
        {
            outRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            outMeta[id.xy] = float4(0.0f, roughness, 0.0f, 0.0f);
            outHitDist[id.xy] = 0.0f;
            return;
        }
        puddleMask = extPuddle;
        puddleDepth = extPuddle;
        isPuddle = true;
        roughness = lerp(roughness, 0.015f, smoothstep(0.04f, 0.35f, puddleMask));
    }
    else if (maybeExtNonTerrainPuddle)
    {
        float extPuddle = smoothstep(0.76f, 0.90f, gloss) * smoothstep(0.94f, 0.99f, worldN.y);
        if (extPuddle > 0.04f)
        {
            puddleMask = extPuddle;
            puddleDepth = extPuddle;
            isPuddle = true;
            roughness = lerp(roughness, 0.015f, smoothstep(0.04f, 0.35f, puddleMask));
        }
    }

    float3 viewDir = normalize(viewPos);
    float3 toCam = -viewDir;
    float nDotV = saturate(dot(viewN, toCam));
    float fogT = saturate((length(viewPos) - vSsrFog.x) * vSsrFog.y);
    float fogFade = (1.0f - fogT) * (1.0f - fogT);
    float distFade = 1.0f - smoothstep(vSsrFog.z * 0.72f, vSsrFog.z, viewZ);

    float waterFresnel = DxrFresnelDielectric(nDotV, 1.333f);
    float reflectWeight = 0.0f;
    float steepSceneFloor = 0.0f;
    float puddleSkyFloor = 0.0f;
    if (isPuddle)
    {
        steepSceneFloor = lerp(0.02f, 0.07f, puddleDepth);
        puddleSkyFloor  = lerp(0.015f, 0.055f, puddleDepth);
        float puddleFresnel = max(waterFresnel, steepSceneFloor);
        float depthWeight = lerp(0.35f, 1.0f, puddleDepth);
        reflectWeight = clamp(puddleMask * depthWeight * puddleFresnel * vSsrParams.x, 0.0f, 0.94f) * fogFade * distFade;
    }
    else
    {
        float schlick = lerp(0.03f, 1.0f, pow(1.0f - nDotV, 5.0f));
        float wetFresnel = lerp(schlick, waterFresnel, saturate(vSsrEnv.w * 0.5f + 0.35f));
        float worldSmoothGate = smoothstep(0.24f, 0.55f, gloss) * smoothstep(0.62f, 0.18f, roughness);
        float reflGloss = gloss * wetFresnel * (isFlora ? 0.16f : 1.0f);
        float worldMask = clamp(reflGloss * worldSmoothGate * vSsrParams.x * 1.05f, 0.0f, 0.84f);
        float wpnCap = vSsrParams.w + vSsrEnv.w * 0.12f;
        float wpnSmoothMask = smoothstep(0.58f, 0.22f, roughness);
        float wpnMask = clamp(gloss * schlick * vSsrParams.z * wpnSmoothMask, 0.0f, wpnCap);
        reflectWeight = (isHud ? wpnMask : worldMask) * fogFade * distFade;
        reflectWeight *= smoothstep(vSsrConfig.y, max(vSsrConfig.y - 0.14f, 0.05f), roughness);
    }

    float minReflectWeight = isPuddle ? 0.012f : 0.025f;
    if (reflectWeight < minReflectWeight)
    {
        outRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        outMeta[id.xy] = float4(0.0f, roughness, 0.0f, 0.0f);
        outHitDist[id.xy] = 0.0f;
        return;
    }

    uint frameMod64 = uint(vSsrExtra.z);
    float4 noise = stbnTex.Load(int4(id.x & 31u, id.y & 31u, isHud ? 0 : (frameMod64 & 63u), 0));
    float3 reflDir;
    if (isHud || isPuddle)
    {
        reflDir = reflect(viewDir, viewN);
    }
    else
    {
        float3 T, B;
        DxrBuildOrthonormalBasis(viewN, T, B);
        float3 Ve = float3(dot(toCam, T), dot(toCam, B), max(dot(toCam, viewN), 0.02f));
        float ggxAlpha = clamp(roughness * roughness * 0.55f, 0.001f, 0.42f);
        float3 Hlocal = DxrSampleGGXVNDF(Ve, ggxAlpha, noise.xy);
        float3 Hview = normalize(T * Hlocal.x + B * Hlocal.y + viewN * Hlocal.z);
        reflDir = reflect(viewDir, Hview);
        if (dot(reflDir, viewN) < 0.02f)
            reflDir = reflect(viewDir, viewN);
    }

    float hemiVis = DxrUnpackHemi(gpos.w, isHemiSq);
    float3 worldRefl = normalize(mul(float4(reflDir, 0.0f), mInvView).xyz);
    float3 fallbackSky = SampleCalibratedSky(worldRefl, roughness, hemiVis, isPuddle);
    float skyFallbackWeight = (vSsrFog.w > 0.5f) ? 0.0f : (isPuddle
        ? (smoothstep(0.04f, 0.35f, hemiVis) * smoothstep(-0.06f, 0.16f, worldRefl.y))
        : (smoothstep(0.06f, 0.50f, hemiVis) * smoothstep(-0.02f, 0.36f, worldRefl.y)));

    if (isPuddle)
    {
        float3 curScene = sceneTex.Load(int3(id.xy, 0)).rgb;
        float sceneLum = dot(curScene, float3(0.2126f, 0.7152f, 0.0722f));
        float sunOut = smoothstep(0.05f, 0.18f, vSsrExtra.x);
        float litGround = smoothstep(0.02f, 0.16f, sceneLum);
        float shadowSkyMod = lerp(1.0f, lerp(0.55f, 1.0f, litGround), sunOut);
        float rainSkyMod = lerp(1.0f, 0.85f, saturate(vSsrEnv.w));
        fallbackSky *= shadowSkyMod * rainSkyMod;
    }

    // AllWeatherJS multi-restrike lightning sky-flash reflection (directed toward active bolt;
    // kept subtle because CEffect_Thunderbolt already flashes CurrentEnv->sky_color in SampleCalibratedSky)
    if (vSsrFog.w < 0.5f && g_scene.vLightningDirIntensity.w > 0.002f && skyFallbackWeight > 0.002f && vSsrParams.y > 0.001f)
    {
        float3 lDir = normalize(g_scene.vLightningDirIntensity.xyz);
        float flashEnv = g_scene.vLightningDirIntensity.w; // returnStroke + 0.35*afterglow + 0.15*leader
        float cosAng = saturate(dot(worldRefl, lDir));
        float upFlash = isPuddle ? smoothstep(-0.06f, 0.16f, worldRefl.y) : smoothstep(-0.02f, 0.28f, worldRefl.y);
        float broadSky = 0.22f + 0.78f * pow(cosAng, 3.0f);
        float boltCorona = pow(cosAng, lerp(20.0f, 5.0f, saturate(roughness * 1.4f)));
        float skyFlash = flashEnv * upFlash * (broadSky * 0.22f + boltCorona * 0.85f);
        float3 flashLin = g_scene.vLightningColorEnv.rgb * (skyFlash * vSsrParams.y);
        float flashY = DxrReflLuma(flashLin);
        float3 flashTm = flashLin / (1.0f + flashY * 0.55f);
        fallbackSky = clamp(fallbackSky + flashTm, 0.0f, 3.2f);
    }

    // ------------------------------------------------------------------------
    // Stage 1: Fast Hi-Z Screen-Space Trace (captures dynamic NPCs, weapons, flames)
    // ------------------------------------------------------------------------
    bool hitFound = false;
    float3 hitColor = fallbackSky;
    float hitViewZ = 0.0f;
    float hitDistMeters = 100.0f;
    float hitConfidence = 0.0f;

    float cameraFade = smoothstep(-0.65f, -0.10f, reflDir.z);
    if (cameraFade > 0.01f)
    {
        float maxRayDist = isHud ? 12.0f : (isPuddle ? 95.0f : 70.0f);
        if (reflDir.z < -1e-4f)
        {
            float maxToNear = max((viewPos.z - 0.12f) / (-reflDir.z), 0.1f);
            maxRayDist = min(maxRayDist, maxToNear * 0.92f);
        }

        float normalBias = isHud ? 0.012f : (isPuddle ? (0.014f + viewZ * 0.0014f) : (0.03f + viewZ * 0.0025f));
        float3 rayOrigin = viewPos + viewN * normalBias;
        float3 rayEnd = rayOrigin + reflDir * maxRayDist;

        float3 startScr = DxrProjectViewPosToUV(rayOrigin, vProjParams);
        float3 endScr = DxrProjectViewPosToUV(rayEnd, vProjParams);
        float2 rayDeltaUV = endScr.xy - startScr.xy;

        float tMax = 1.0f;
        if (rayDeltaUV.x > 1e-5f)       tMax = min(tMax, (1.0f - startScr.x) / rayDeltaUV.x);
        else if (rayDeltaUV.x < -1e-5f) tMax = min(tMax, (0.0f - startScr.x) / rayDeltaUV.x);
        if (rayDeltaUV.y > 1e-5f)       tMax = min(tMax, (1.0f - startScr.y) / rayDeltaUV.y);
        else if (rayDeltaUV.y < -1e-5f) tMax = min(tMax, (0.0f - startScr.y) / rayDeltaUV.y);
        tMax = saturate(tMax);

        rayDeltaUV *= tMax;
        float startInvZ = 1.0f / max(rayOrigin.z, 0.05f);
        float endInvZ   = 1.0f / max(rayEnd.z, 0.05f);
        float deltaInvZ = (endInvZ - startInvZ) * tMax;

        uint numSteps = clamp(uint(vSsrConfig.x), 12u, 36u);
        float invSteps = 1.0f / float(numSteps);
        float maxMip = clamp(vSsrExtra.w - 1.0f, 0.0f, 2.0f);
        float prevT = 0.0f;

        [loop]
        for (uint s = 0; s < numSteps; ++s)
        {
            float tLin = (float(s) + 0.25f + noise.z * 0.65f) * invSteps;
            float t = lerp(tLin, tLin * tLin, 0.52f);
            float2 curUV = startScr.xy + rayDeltaUV * t;
            float curInvZ = startInvZ + deltaInvZ * t;
            if (any(curUV < 0.002f) || any(curUV > 0.998f) || curInvZ <= 1e-5f)
                break;
            float curZ = 1.0f / curInvZ;
            if (curZ <= 0.1f)
                break;

            float mip = (s > 3u) ? min(1.0f, maxMip) : 0.0f;
            float coarseZ = hizTex.SampleLevel(smpPoint, curUV, mip).x;
            if (coarseZ < curZ)
            {
                float sampleZ = hizTex.SampleLevel(smpPoint, curUV, 0.0f).x;
                uint2 samplePix = min(uint2(curUV * vScreenParams.xy), dims - 1u);
                float sampleHud = mvTex.Load(int3(samplePix, 0)).b;
                bool validOcc = (sampleZ < DXR_HIZ_SKY - 1.0f) && !DxrIsHudTag(sampleHud);
                float prevZ = 1.0f / max(startInvZ + deltaInvZ * prevT, 1e-5f);
                float thickness = 0.18f + sampleZ * 0.045f + abs(curZ - prevZ) * 0.25f;
                float delta = curZ - sampleZ;
                if (validOcc && delta > 0.002f && delta < thickness)
                {
                    float lo = prevT, hi = t;
                    [unroll]
                    for (int b = 0; b < 4; ++b)
                    {
                        float mid = 0.5f * (lo + hi);
                        float2 mUV = startScr.xy + rayDeltaUV * mid;
                        float mZRay = 1.0f / max(startInvZ + deltaInvZ * mid, 1e-5f);
                        float mZ = hizTex.SampleLevel(smpPoint, mUV, 0.0f).x;
                        if (mZ < mZRay) hi = mid; else lo = mid;
                    }
                    float2 hUV = startScr.xy + rayDeltaUV * hi;
                    float hZ = hizTex.SampleLevel(smpPoint, hUV, 0.0f).x;
                    float3 hitViewPos = DxrReconstructViewPos(hUV, hZ, vProjParams);
                    float2 edge = min(hUV, 1.0f - hUV);
                    float edgeFade = smoothstep(0.005f, 0.06f, min(edge.x, edge.y));
                    hitColor = clamp(sceneTex.SampleLevel(smpLinear, hUV, 0.0f).rgb, 0.0f, 12.0f);
                    hitViewZ = hZ;
                    hitDistMeters = length(hitViewPos - viewPos);
                    hitConfidence = edgeFade * cameraFade;
                    hitFound = (hitConfidence > 0.35f);
                    break;
                }
            }
            prevT = t;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Hardware DXR 1.1 Inline RayQuery (true off-screen & grazing reflections!)
    // ------------------------------------------------------------------------
    if (!hitFound && !isHud)
    {
        RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g_tlasSrvIdx];
        float rayBias = 0.045f + 0.0020f * viewZ;
        RayDesc ray;
        ray.Origin = worldPos + worldN * rayBias;
        ray.Direction = worldRefl;
        ray.TMin = 0.03f;
        ray.TMax = min(vSsrFog.z, 110.0f);

        bool hit = false;
        uint hitInst = 0u;
        uint hitPrim = 0u;
        float2 hitBary = float2(0.0f, 0.0f);
        float3x3 hitWorldToObj = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
        float rtDist = 0.0f;

        if (g_scene.vSceneFlags.z != 0u)
        {
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(tlas, RAY_FLAG_NONE, 0x01u, ray);
            while (q.Proceed())
            {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                {
                    if (DxrAlphaTestCandidate(
                        q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics(), q.CandidateTriangleRayT(), g_scene, smpLinearWrap))
                    {
                        q.CommitNonOpaqueTriangleHit();
                    }
                }
            }
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                hit = true;
                hitInst = q.CommittedInstanceID();
                hitPrim = q.CommittedPrimitiveIndex();
                hitBary = q.CommittedTriangleBarycentrics();
                hitWorldToObj = (float3x3)q.CommittedWorldToObject3x4();
                rtDist = q.CommittedRayT();
            }
        }
        else
        {
            RayQuery<RAY_FLAG_CULL_NON_OPAQUE> q;
            q.TraceRayInline(tlas, RAY_FLAG_NONE, 0x01u, ray);
            q.Proceed();
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                hit = true;
                hitInst = q.CommittedInstanceID();
                hitPrim = q.CommittedPrimitiveIndex();
                hitBary = q.CommittedTriangleBarycentrics();
                hitWorldToObj = (float3x3)q.CommittedWorldToObject3x4();
                rtDist = q.CommittedRayT();
            }
        }

        if (hit)
        {
            float3 hitWorldPos = ray.Origin + worldRefl * rtDist;
            hitDistMeters = rtDist;

            // 1. Check if DXR hit point is actually on-screen (catches thin walls/disocclusions Hi-Z stepped over!)
            float3 hitView = mul(float4(hitWorldPos, 1.0f), mView).xyz;
            bool sampledScreen = false;
            float3 rtRad = float3(0.0f, 0.0f, 0.0f);

            if (hitView.z > 0.15f)
            {
                float3 proj = DxrProjectViewPosToUV(hitView, vProjParams);
                if (all(proj.xy > 0.01f) && all(proj.xy < 0.99f))
                {
                    float scrZ = hizTex.SampleLevel(smpPoint, proj.xy, 0.0f).x;
                    if (abs(scrZ - hitView.z) < max(0.35f, hitView.z * 0.08f))
                    {
                        rtRad = clamp(sceneTex.SampleLevel(smpLinear, proj.xy, 0.0f).rgb, 0.0f, 12.0f);
                        sampledScreen = true;
                        hitViewZ = hitView.z;
                    }
                }
            }

            // 2. Off-screen DXR hit: shade REAL bindless hit-surface texture + Sun + dynamic lights + SHARC!
            if (!sampledScreen)
            {
                if (g_scene.vSceneFlags.x != 0u)
                {
                    float3 hitN;
                    float3 linRad = DxrEvaluateHitSurface(
                        tlas, hitInst, hitPrim, hitBary, hitWorldToObj, hitWorldPos, worldRefl, rtDist,
                        g_scene, smpLinearWrap, (vSamplers.w >= 1u), hitN);

                    // Match live rt_Generic_0 exposure & tonemap space seamlessly
                    Texture2D<float4> tmTex = ResourceDescriptorHeap[g_tonemapSrvIdx];
                    float rawTm = tmTex.Load(int3(0, 0, 0)).x;
                    float tmScale = (isnan(rawTm) || isinf(rawTm)) ? 1.0f : clamp(rawTm, 0.35f, 2.5f);
                    float3 expRad = linRad * tmScale * 1.15f;
                    float3 tmRad = (expRad * (1.0f + expRad * (1.0f / 2.89f))) / (expRad + 1.0f);
                    rtRad = pow(saturate(tmRad), 1.0f / 2.2f);
                }
                else if (g_scene.vWgiClip0Extra.y > 0.5f)
                {
                    Texture3D<float4> clip0 = ResourceDescriptorHeap[g_wgiClip0SrvIdx];
                    Texture3D<float4> clip1 = ResourceDescriptorHeap[g_wgiClip1SrvIdx];
                    float4 clipRad = DxrSampleWorldClipmap(
                        hitWorldPos - worldRefl * 0.35f, clip0, clip1, smpLinearWrap,
                        g_scene.vWgiClip0Origin, g_scene.vWgiClip0Extra,
                        g_scene.vWgiClip1Origin, g_scene.vWgiClip1Extra);
                    rtRad = clipRad.rgb * 0.72f;
                }
                // Indoor surfaces reflect real dark rooms (driven by SHaRC + dynamic lights in DxrEvaluateHitSurface);
                // only add a gentle ambient silhouette floor outdoors so distant shadowed exteriors never crush to pure black.
                float outdoorVis = (vSsrFog.w > 0.5f) ? 0.0f : smoothstep(0.18f, 0.75f, hemiVis);
                float3 ambFloor = max(float3(0.008f, 0.008f, 0.008f), (vSsrEnv.rgb * 0.08f + vFogColorWorld.rgb * 0.04f) * outdoorVis);
                rtRad = max(rtRad, ambFloor);
                hitViewZ = max(viewZ + rtDist * 0.5f, 0.5f);
            }

            // Apply live weather distance fog along the reflected ray (suppressed indoors/underground so tunnels stay dark)
            float fogVis = (vSsrFog.w > 0.5f) ? 0.0f : smoothstep(0.08f, 0.45f, hemiVis);
            float reflFog = saturate((rtDist - vSsrFog.x) * vSsrFog.y) * fogVis;
            rtRad = lerp(rtRad, vFogColorWorld.rgb * 0.85f, reflFog * 0.75f);

            // Blend seamlessly if Hi-Z had a partial edge hit
            hitColor = lerp(rtRad, hitColor, hitConfidence);
            hitConfidence = max(hitConfidence, 0.88f);
            hitFound = true;
        }
    }

    float finalWeight = reflectWeight;
    if (!hitFound)
    {
        finalWeight = reflectWeight * skyFallbackWeight;
        if (isPuddle)
        {
            float skyRatio = max(waterFresnel, puddleSkyFloor) / max(max(waterFresnel, steepSceneFloor), 1e-4f);
            finalWeight *= skyRatio;
        }
        hitColor = fallbackSky;
        hitViewZ = 0.0f;
        hitDistMeters = 100.0f;
    }
    else
    {
        hitColor = lerp(fallbackSky, hitColor, saturate(hitConfidence));
    }

    // iso-native perspective slope-variance glints on wet puddles / upward-facing water
    if (!isHud && vSsrFog.w < 0.5f && worldN.y > 0.70f && (isPuddle || gloss > 0.65f))
    {
        float glintSurfMask = isPuddle
            ? smoothstep(0.05f, 0.35f, puddleMask)
            : (smoothstep(0.65f, 0.88f, gloss) * smoothstep(0.70f, 0.90f, worldN.y));
        if (glintSurfMask > 0.01f)
        {
            float3 eyeDir = normalize(g_scene.vCamPosPad.xyz - worldPos);
            float glintRough = isPuddle ? max(roughness, 0.015f) : roughness;
            float glintBias = 0.045f + 0.0020f * viewZ;
            float3 glintOrig = worldPos + worldN * glintBias;
            float3 glintAccum = float3(0.0f, 0.0f, 0.0f);
            RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g_tlasSrvIdx];

            // 1. Direct Sun glint (gated by shadow ray only inside narrow glint lobe)
            if (g_scene.vSunDirActive.w > 0.5f && vSsrExtra.x > 0.02f && hemiVis > 0.12f)
            {
                float3 toSun = normalize(g_scene.vSunDirActive.xyz);
                float gSun = EvaluateSlopeVarianceGlint(worldN, eyeDir, toSun, glintRough, 0.015f);
                if (gSun > 0.015f)
                {
                    float dummyT;
                    bool occ = DxrTraceShadowOpaque(tlas, glintOrig, toSun, 0.04f, 120.0f, DXR_LIGHT_RAY_FLAGS, dummyT);
                    if (!occ)
                        glintAccum += g_scene.vSunColorUnder.rgb * (gSun * 0.45f * smoothstep(0.12f, 0.50f, hemiVis));
                }
            }

            // 2. Active AllWeatherJS Lightning restrike glint (always shadow-gated toward bolt)
            if (g_scene.vLightningColorEnv.w > 0.005f && hemiVis > 0.08f)
            {
                float3 toBolt = normalize(g_scene.vLightningDirIntensity.xyz);
                float gBolt = EvaluateSlopeVarianceGlint(worldN, eyeDir, toBolt, glintRough, 0.065f);
                if (gBolt > 0.010f)
                {
                    float dummyT;
                    bool occ = DxrTraceShadowOpaque(tlas, glintOrig, toBolt, 0.04f, 120.0f, DXR_LIGHT_RAY_FLAGS, dummyT);
                    if (!occ)
                        glintAccum += g_scene.vLightningColorEnv.rgb * (g_scene.vLightningColorEnv.w * gBolt * 0.65f * smoothstep(0.08f, 0.42f, hemiVis));
                }
            }

            // 3. Strongest nearby dynamic light glint on standing puddles (campfires, lamps, flashlights)
            uint lCount = min(g_scene.vCacheIndices.w, 16u);
            if (isPuddle && lCount > 0u && g_scene.vCacheIndices.z != DXR_INVALID_SRV)
            {
                StructuredBuffer<DxrWorldLightGPU> lights = ResourceDescriptorHeap[g_scene.vCacheIndices.z];
                float  bestScore = 0.0f;
                float3 bestCol = float3(0.0f, 0.0f, 0.0f);
                float3 bestDir = float3(0.0f, 1.0f, 0.0f);
                float  bestDist = 0.0f;

                [loop]
                for (uint li = 0u; li < lCount; ++li)
                {
                    DxrWorldLightGPU L = lights[li];
                    float3 toL = L.posRange.xyz - worldPos;
                    float distSq = dot(toL, toL);
                    float rangeSq = L.posRange.w * L.posRange.w;
                    if (distSq >= rangeSq || distSq < 0.04f)
                        continue;
                    float dist = sqrt(distSq);
                    float3 lDir = toL / dist;
                    if (lDir.y <= 0.02f)
                        continue;
                    float attLin = saturate(1.0f - distSq / max(rangeSq * 0.9025f, 0.1f));
                    float att = attLin * attLin;
                    if (L.colorType.w > 0.5f)
                    {
                        float spotCos = dot(-lDir, L.dirCone.xyz);
                        float spotAtt = saturate((spotCos - L.dirCone.w) * L.extra.x);
                        att *= spotAtt * spotAtt;
                    }
                    if (att <= 0.005f)
                        continue;
                    float lightRad = max(L.extra.y, 0.08f);
                    float lightAng = clamp(lightRad / max(dist, 0.5f), 0.015f, 0.18f);
                    float gL = EvaluateSlopeVarianceGlint(worldN, eyeDir, lDir, glintRough, lightAng) * att;
                    float specScale = (L.extra.w > 0.0f) ? L.extra.w : 1.0f;
                    float3 linCol = pow(max(L.colorType.rgb, 0.0f), 2.2f);
                    float3 col = linCol * (gL * specScale * 0.55f);
                    float sc = DxrReflLuma(col);
                    if (sc > bestScore)
                    {
                        bestScore = sc;
                        bestCol = col;
                        bestDir = lDir;
                        bestDist = dist;
                    }
                }

                if (bestScore > 0.02f)
                {
                    float dummyT;
                    bool occ = (bestDist > 0.35f) &&
                        DxrTraceShadowOpaque(tlas, glintOrig, bestDir, 0.04f, bestDist - 0.25f, DXR_LIGHT_RAY_FLAGS, dummyT);
                    if (!occ)
                        glintAccum += bestCol;
                }
            }

            float3 gScaled = glintAccum * glintSurfMask;
            float gY = DxrReflLuma(gScaled);
            if (gY > 1e-4f)
            {
                // Hue-preserving soft HDR shoulder so glints never produce TAA/bloom fireflies
                float3 glintOut = min(gScaled / (1.0f + gY * 0.35f), float3(3.5f, 3.5f, 3.5f));
                hitColor += glintOut;
                finalWeight = max(finalWeight, saturate(DxrReflLuma(glintOut) * 0.65f) * reflectWeight);
            }
        }
    }

    outRaw[id.xy] = float4(clamp(hitColor, 0.0f, 12.0f), hitViewZ);
    outMeta[id.xy] = float4(saturate(finalWeight), roughness, hitConfidence, saturate(hitDistMeters / 60.0f));
    outHitDist[id.xy] = hitDistMeters;
}

// ----------------------------------------------------------------------------
// Pass 2: Roughness-Adaptive Spatial Reuse + Dual-Reprojection Temporal Resolve
// ----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CSResolve(uint3 id : SV_DispatchThreadID)
{
    uint2 dims = uint2(vScreenParams.xy);
    if (any(id.xy >= dims))
        return;

    Texture2D<float4> rawTex     = ResourceDescriptorHeap[g_outMetaUavIdx];    // raw SRV
    Texture2D<float4> metaTex    = ResourceDescriptorHeap[g_outHitDistUavIdx]; // meta SRV
    Texture2D<float>  hitDistTex = ResourceDescriptorHeap[g_wgiClip0SrvIdx];   // exact R16F hitDist SRV
    Texture2D<float4> posTex     = ResourceDescriptorHeap[g_posSrvIdx];
    Texture2D<float4> mvTex      = ResourceDescriptorHeap[g_mvSrvIdx];
    Texture2D<float4> histTex    = ResourceDescriptorHeap[g_extraIdx];
    RWTexture2D<float4> outRes   = ResourceDescriptorHeap[g_outRawUavIdx];
    SamplerState smpLinear       = SamplerDescriptorHeap[vSamplers.y];

    const uint flags = asuint(vSkyColor.w);
    const uint isStereo = flags & 1u;
    const bool dlssRR = ((flags & 4u) != 0u);

    float4 cRaw = rawTex.Load(int3(id.xy, 0));
    float4 cMeta = metaTex.Load(int3(id.xy, 0));
    float weight = cMeta.r;
    float roughness = cMeta.g;

    if (weight <= 0.002f)
    {
        outRes[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float4 gpos = posTex.Load(int3(id.xy, 0));
    float centerZ = gpos.z;
    if (centerZ <= 0.001f || isnan(centerZ) || isinf(centerZ))
    {
        outRes[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    // DLSS Ray Reconstruction handles specular denoising directly using our clean 1-spp reflections + hit distance
    if (dlssRR)
    {
        float3 rrRgb = (any(isnan(cRaw.rgb)) || any(isinf(cRaw.rgb))) ? float3(0.0f, 0.0f, 0.0f) : clamp(cRaw.rgb, 0.0f, 12.0f);
        outRes[id.xy] = float4(rrRgb, saturate(weight));
        return;
    }

    float3 centerN = DxrUnpackViewNormal(gpos.xy, isStereo);
    float3 centerWorldN = normalize(mul(float4(centerN, 0.0f), mInvView).xyz);

    float3 sumRgb = cRaw.rgb * 4.0f;
    float sumW = 4.0f;

    float cRL = DxrReflReinhardLuma(cRaw.rgb);
    float3 cYC = DxrReflRgbToYCoCg(DxrReflReinhardCompress(cRaw.rgb));
    float rlSum = cRL;
    float rlSqSum = cRL * cRL;
    float3 ycSum = cYC;
    float3 ycSqSum = cYC * cYC;
    float mW = 1.0f;
    float minWeight = weight;
    float maxWeight = weight;

    // Mirror puddles stay razor-sharp spatially while gathering 3x3 depth-weighted moments for dual-reprojection
    const bool mirror = (roughness < 0.06f);
    const bool isFlatWaterPuddle = (mirror && centerWorldN.y > 0.72f);
    int radius = (roughness > 0.25f) ? 2 : 1;
    float invZTol = 1.0f / max(centerZ * 0.04f, 0.05f);

    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0)
                continue;
            int2 p = clamp(int2(id.xy) + int2(dx, dy) * radius, int2(0, 0), int2(dims) - 1);
            float4 sm = metaTex.Load(int3(p, 0));
            if (sm.r <= 0.002f)
                continue;
            float4 sp = posTex.Load(int3(p, 0));
            if (sp.z <= 0.001f)
                continue;
            float wZ = exp(-abs(sp.z - centerZ) * invZTol);
            float3 sN = DxrUnpackViewNormal(sp.xy, isStereo);
            float wN = pow(saturate(dot(centerN, sN)), 10.0f);
            float wR = exp(-abs(sm.g - roughness) * 8.0f);
            float kernelW = (dx == 0 || dy == 0) ? 1.0f : 0.5f;
            float w = wZ * wN * wR * kernelW;
            float3 sr = rawTex.Load(int3(p, 0)).rgb;

            if (!mirror)
            {
                sumRgb += sr * (w * 2.0f);
                sumW += (w * 2.0f);
            }

            if (w > 0.02f)
            {
                float sRL = DxrReflReinhardLuma(sr);
                float3 sYC = DxrReflRgbToYCoCg(DxrReflReinhardCompress(sr));
                rlSum += sRL * w;
                rlSqSum += sRL * sRL * w;
                ycSum += sYC * w;
                ycSqSum += sYC * sYC * w;
                mW += w;
                if (w > 0.15f)
                {
                    minWeight = min(minWeight, sm.r);
                    maxWeight = max(maxWeight, sm.r);
                }
            }
        }
    }

    float3 resolved = mirror ? cRaw.rgb : (sumRgb / max(sumW, 1e-4f));
    float rlMean = rlSum / max(mW, 1e-4f);
    float rlStd  = sqrt(max(rlSqSum / max(mW, 1e-4f) - rlMean * rlMean, 0.0f));
    float3 ycMean = ycSum / max(mW, 1e-4f);
    float3 ycStd  = sqrt(max(ycSqSum / max(mW, 1e-4f) - ycMean * ycMean, 0.0f));

    // Dual-Reprojection Temporal Resolve (Surface UV + Virtual Reflection UV + 4-Step Safe Ripple Backoff)
    float temporalW = vSsrConfig.z;
    if (temporalW > 0.01f)
    {
        float4 mv = mvTex.Load(int3(id.xy, 0));
        if (!DxrIsHudTag(mv.b) && !DxrIsSkinnedTag(mv.b))
        {
            float2 uv = (float2(id.xy) + 0.5f) * vScreenParams.zw;
            float3 viewPos = DxrReconstructViewPos(uv, centerZ, vProjParams);
            float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
            float3 camPos = g_scene.vCamPosPad.xyz;

            // Candidate 1: Surface-reprojected UV
            float2 uvSurface = uv;
            float prevSurfZ = 0.0f;
            bool validSurface = DxrComputePrevUV(uv, mv.xy, worldPos, mPrevViewProj, uvSurface, prevSurfZ);
            float4 histSurface = float4(0.0f, 0.0f, 0.0f, 0.0f);
            bool validSurfHist = false;
            if (validSurface)
            {
                histSurface = histTex.SampleLevel(smpLinear, uvSurface, 0.0f);
                validSurfHist = !any(isnan(histSurface)) && !any(isinf(histSurface)) && (histSurface.a > 0.005f);
            }

            // Candidate 2: Virtual-reflection reprojected UV using exact R16F hit distance
            float rawHitDist = hitDistTex.Load(int3(id.xy, 0));
            if (rawHitDist <= 0.001f || isnan(rawHitDist) || isinf(rawHitDist))
                rawHitDist = cMeta.a * 60.0f;
            bool isSkyMiss = (cRaw.a <= 0.001f && cMeta.b <= 0.05f);

            float2 uvVirtual = uvSurface;
            float4 histVirtual = float4(0.0f, 0.0f, 0.0f, 0.0f);
            bool validVirtHist = false;

            if (roughness < 0.65f && (rawHitDist > 0.01f || isSkyMiss))
            {
                float3 camToSurf = worldPos - camPos;
                float camDist = length(camToSurf);
                float3 viewRayDir = camToSurf / max(camDist, 1e-4f);
                float effHitDist = isSkyMiss ? 1000.0f : min(rawHitDist, 1000.0f);
                float3 virtualWorldPos = camPos + viewRayDir * (camDist + effHitDist);
                float4 vClip = mul(float4(virtualWorldPos, 1.0f), mPrevViewProj);

                if (vClip.w > 0.05f)
                {
                    float2 vNdc = vClip.xy / vClip.w;
                    float2 targetUv = float2(vNdc.x * 0.5f + 0.5f, 0.5f - vNdc.y * 0.5f);

                    if (isFlatWaterPuddle)
                    {
                        if (validSurface)
                        {
                            // iso-native 4-step safe-lookup backoff: keep virtual/ripple lookup on a compatible glossy water/puddle surface
                            float2 surfDelta = uv - uvSurface;
                            [unroll]
                            for (int step = 0; step < 4; ++step)
                            {
                                float t = 1.0f - 0.25f * float(step);
                                float2 testUv = lerp(uvSurface, targetUv, t);
                                if (any(testUv <= 0.003f) || any(testUv >= 0.997f))
                                    continue;

                                float4 testHist = histTex.SampleLevel(smpLinear, testUv, 0.0f);
                                if (any(isnan(testHist)) || any(isinf(testHist)) || testHist.a <= 0.01f)
                                    continue;

                                float2 curApproxUv = testUv + surfDelta;
                                if (any(curApproxUv < 0.002f) || any(curApproxUv > 0.998f))
                                    continue;

                                int2 curPix = clamp(int2(curApproxUv * vScreenParams.xy), int2(0, 0), int2(dims) - 1);
                                float4 curP = posTex.Load(int3(curPix, 0));
                                if (curP.z <= 0.001f || abs(curP.z - centerZ) >= max(centerZ * 0.08f, 0.20f))
                                    continue;

                                float4 curM = metaTex.Load(int3(curPix, 0));
                                if (curM.r <= 0.008f || curM.g >= 0.22f)
                                    continue;

                                float3 curWN = normalize(mul(float4(DxrUnpackViewNormal(curP.xy, isStereo), 0.0f), mInvView).xyz);
                                bool histOk = abs(testHist.a - weight) < max(0.35f, weight * 0.70f);
                                if (curWN.y > 0.68f && histOk)
                                {
                                    uvVirtual = testUv;
                                    histVirtual = testHist;
                                    validVirtHist = true;
                                    break;
                                }
                            }
                        }
                        // else: leave validVirtHist = false so newly disoccluded flat puddles never smear dry bank history
                    }
                    else if (all(targetUv > 0.002f) && all(targetUv < 0.998f))
                    {
                        float4 testHist = histTex.SampleLevel(smpLinear, targetUv, 0.0f);
                        if (!any(isnan(testHist)) && !any(isinf(testHist)) && testHist.a > 0.005f)
                        {
                            uvVirtual = targetUv;
                            histVirtual = testHist;
                            validVirtHist = true;
                        }
                    }
                }
            }

            if (validSurfHist || validVirtHist)
            {
                // Score candidates against depth-weighted Reinhard-luma 3x3 moments + roughness prior
                float rlDenom = max(rlStd, 0.035f);
                float ycDenom = max(length(ycStd), 0.05f);

                float errSurf = 1e6f;
                float scoreSurf = 1e6f;
                if (validSurfHist)
                {
                    float sRL = DxrReflReinhardLuma(histSurface.rgb);
                    float3 sYC = DxrReflRgbToYCoCg(DxrReflReinhardCompress(histSurface.rgb));
                    errSurf = abs(sRL - rlMean) / rlDenom;
                    float colErr = length(sYC - ycMean) / ycDenom;
                    float smoothPenalty = lerp(0.40f, 0.0f, smoothstep(0.02f, 0.28f, roughness));
                    scoreSurf = errSurf + colErr * 0.25f + smoothPenalty;
                }

                float errVirt = 1e6f;
                float scoreVirt = 1e6f;
                if (validVirtHist)
                {
                    float vRL = DxrReflReinhardLuma(histVirtual.rgb);
                    float3 vYC = DxrReflRgbToYCoCg(DxrReflReinhardCompress(histVirtual.rgb));
                    errVirt = abs(vRL - rlMean) / rlDenom;
                    float colErr = length(vYC - ycMean) / ycDenom;
                    float roughPenalty = smoothstep(0.20f, 0.58f, roughness) * 0.65f;
                    scoreVirt = errVirt + colErr * 0.25f + roughPenalty;
                }

                float useVirt = (!validSurfHist) ? 1.0f
                    : ((!validVirtHist) ? 0.0f : saturate(0.5f + (scoreSurf - scoreVirt) * 1.25f));

                float4 chosenHist = lerp(histSurface, histVirtual, useVirt);
                float2 chosenUv   = lerp(uvSurface, uvVirtual, useVirt);
                float  chosenErr  = lerp(errSurf, errVirt, useVirt);

                // Variance-box clamp in Reinhard-YCoCg space
                float kSigma = mirror ? 1.15f : lerp(1.25f, 1.85f, smoothstep(0.05f, 0.45f, roughness));
                float3 padYc = max(ycStd * kSigma, float3(0.025f, 0.015f, 0.015f));
                float3 hYc = DxrReflRgbToYCoCg(DxrReflReinhardCompress(chosenHist.rgb));
                float3 clampedYc = clamp(hYc, ycMean - padYc, ycMean + padYc);
                float3 clampedRgb = DxrReflReinhardInvert(DxrReflYCoCgToRgb(clampedYc));
                float  clampedA = clamp(chosenHist.a, max(minWeight - 0.04f, 0.0f), min(maxWeight + 0.04f, 1.0f));

                // Adaptive rejection on disocclusion, sudden flash/variance jump, and fast mirror parallax
                float errReject = saturate(1.0f - max(chosenErr - 2.2f, 0.0f) * 0.22f);
                float weightDiff = abs(chosenHist.a - weight) / max(max(weight, chosenHist.a), 0.08f);
                float disoccReject = saturate(1.0f - max(weightDiff - 0.35f, 0.0f) * 1.2f);
                float velPx = length((chosenUv - uv) * vScreenParams.xy);
                float velReject = mirror ? saturate(1.0f - velPx * 0.025f) : saturate(1.0f - velPx * 0.010f);

                float effBlend = temporalW * (mirror ? 0.85f : lerp(0.55f, 1.0f, smoothstep(0.05f, 0.35f, roughness)))
                    * errReject * disoccReject * velReject;

                resolved = lerp(resolved, clampedRgb, effBlend);
                weight = lerp(weight, clampedA, effBlend);
            }
        }
    }

    if (any(isnan(resolved)) || any(isinf(resolved)))
        resolved = float3(0.0f, 0.0f, 0.0f);

    outRes[id.xy] = float4(clamp(resolved, 0.0f, 12.0f), saturate(weight));
}
