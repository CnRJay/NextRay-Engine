#include "native_common.hlsli"

#ifndef USE_DX12_BINDLESS
Texture2D<float4>   g_SsrRaw     : register(t0);
Texture2D<float4>   g_SsrMeta    : register(t1);
#ifdef USE_MSAA
Texture2DMS<float4> g_Position      : register(t2);
Texture2DMS<float4> g_MotionVectors : register(t4);
#else
Texture2D<float4>   g_Position      : register(t2);
Texture2D<float4>   g_MotionVectors : register(t4);
#endif
Texture2D<float4>   g_SsrHistory    : register(t3);

SamplerState g_SmpLinear : register(s0);

RWTexture2D<float4> g_SsrResolved : register(u0); // rgb = resolved reflection, a = reflectWeight
#endif

float SsrLuma(float3 c)
{
    return dot(max(c, 0.0f), float3(0.2126f, 0.7152f, 0.0722f));
}

float SsrReinhardLuma(float3 c)
{
    float y = SsrLuma(c);
    return y / (1.0f + y);
}

float3 SsrReinhardCompress(float3 c)
{
    float y = SsrLuma(c);
    return max(c, 0.0f) / (1.0f + y);
}

float3 SsrReinhardInvert(float3 c)
{
    float y = min(SsrLuma(c), 0.96f);
    return max(c, 0.0f) / max(1.0f - y, 0.04f);
}

float3 SsrRgbToYCoCg(float3 rgb)
{
    float y  =  0.25f * rgb.r + 0.50f * rgb.g + 0.25f * rgb.b;
    float co =  0.50f * rgb.r                 - 0.50f * rgb.b;
    float cg = -0.25f * rgb.r + 0.50f * rgb.g - 0.25f * rgb.b;
    return float3(y, co, cg);
}

float3 SsrYCoCgToRgb(float3 ycocg)
{
    float t = ycocg.x - ycocg.z;
    return max(float3(t + ycocg.y, ycocg.x + ycocg.z, t - ycocg.y), 0.0f);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 dims = uint2(vScreenParams.xy);
    if (any(id.xy >= dims))
        return;

#ifdef USE_DX12_BINDLESS
    Texture2D<float4>   g_SsrRaw        = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture2D<float4>   g_SsrMeta       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture2D<float4>   g_Position      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    Texture2D<float4>   g_SsrHistory    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    Texture2D<float4>   g_MotionVectors = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    RWTexture2D<float4> g_SsrResolved   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    SamplerState        g_SmpLinear     = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
#endif

    float4 meta = g_SsrMeta.Load(int3(id.xy, 0));
    float reflectWeight = meta.r;
    if (reflectWeight < 0.012f)
    {
        g_SsrResolved[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

#ifdef USE_MSAA
    float4 cPos = g_Position.Load(int2(id.xy), 0);
    float4 cMv  = g_MotionVectors.Load(int2(id.xy), 0);
#else
    float4 cPos = g_Position.Load(int3(id.xy, 0));
    float4 cMv  = g_MotionVectors.Load(int3(id.xy, 0));
#endif
    float hudMask = cMv.b;
    float centerZ = cPos.z;
    if (centerZ <= 0.001f || isnan(centerZ) || isinf(centerZ))
    {
        g_SsrResolved[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float3 centerN = UnpackGBufNormal(cPos.xy);
    float3 centerWorldN = normalize(mul(float4(centerN, 0.0f), mInvView).xyz);
    float4 centerRaw = g_SsrRaw.Load(int3(id.xy, 0));
    float roughness = meta.g;

    const bool isHud = IsAtmosHudTag(hudMask);
    const bool isMirrorPuddle = (!isHud && roughness < 0.06f);
    const bool isFlatWaterPuddle = (isMirrorPuddle && centerWorldN.y > 0.72f);

    // Mirror puddles stay pixel-for-pixel razor sharp (skip spatial blur!); rough surfaces gather smoothly
    int stride = (!isHud && roughness > 0.28f) ? 2 : 1;
    float spatialMix = isMirrorPuddle ? 0.0f : smoothstep(0.06f, 0.26f, roughness);
    if (isHud)
        spatialMix = max(spatialMix, 0.35f);
    float invDepthSigma = 1.0f / max(centerZ * 0.035f, 0.025f);

    float3 sumRgb = centerRaw.rgb * 1.5f;
    float sumW = 1.5f;

    float cRL = SsrReinhardLuma(centerRaw.rgb);
    float3 cYC = SsrRgbToYCoCg(SsrReinhardCompress(centerRaw.rgb));
    float rlSum = cRL;
    float rlSqSum = cRL * cRL;
    float3 ycSum = cYC;
    float3 ycSqSum = cYC * cYC;
    float mW = 1.0f;

    static const int2 kOff[8] = {
        int2(-1, -1), int2(0, -1), int2(1, -1),
        int2(-1,  0),              int2(1,  0),
        int2(-1,  1), int2(0,  1), int2(1,  1)
    };
    static const float kBase[8] = {
        0.5f, 1.0f, 0.5f,
        1.0f,       1.0f,
        0.5f, 1.0f, 0.5f
    };

    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        int2 sp = clamp(int2(id.xy) + kOff[i] * stride, int2(0, 0), int2(dims) - 1);
        float4 sMeta = g_SsrMeta.Load(int3(sp, 0));
        if (sMeta.r < 0.012f)
            continue;

#ifdef USE_MSAA
        float4 sPos = g_Position.Load(sp, 0);
        float sHud = g_MotionVectors.Load(sp, 0).b;
#else
        float4 sPos = g_Position.Load(int3(sp, 0));
        float sHud = g_MotionVectors.Load(int3(sp, 0)).b;
#endif
        if (sPos.z <= 0.001f || IsAtmosHudTag(sHud) != isHud)
            continue;

        float3 sN = UnpackGBufNormal(sPos.xy);
        float wDepth = exp(-abs(sPos.z - centerZ) * invDepthSigma);
        float wNorm = pow(saturate(dot(centerN, sN)), isHud ? 8.0f : 12.0f);
        float wRough = exp(-abs(sMeta.g - roughness) * 6.0f);
        float w = kBase[i] * wDepth * wNorm * wRough;

        float3 sRgb = g_SsrRaw.Load(int3(sp, 0)).rgb;
        if (!isMirrorPuddle)
        {
            float sw = w * lerp(0.25f, 1.0f, spatialMix);
            sumRgb += sRgb * sw;
            sumW += sw;
        }

        if (w > 0.02f)
        {
            float sRL = SsrReinhardLuma(sRgb);
            float3 sYC = SsrRgbToYCoCg(SsrReinhardCompress(sRgb));
            rlSum += sRL * w;
            rlSqSum += sRL * sRL * w;
            ycSum += sYC * w;
            ycSqSum += sYC * sYC * w;
            mW += w;
        }
    }

    float3 spatialRgb = isMirrorPuddle ? centerRaw.rgb : (sumRgb / max(sumW, 1e-4f));
    float rlMean = rlSum / max(mW, 1e-4f);
    float rlStd  = sqrt(max(rlSqSum / max(mW, 1e-4f) - rlMean * rlMean, 0.0f));
    float3 ycMean = ycSum / max(mW, 1e-4f);
    float3 ycStd  = sqrt(max(ycSqSum / max(mW, 1e-4f) - ycMean * ycMean, 0.0f));

    float3 resolved = spatialRgb;
    float temporalMax = isMirrorPuddle ? min(vSsrConfig.z, 0.55f) : vSsrConfig.z;

    // Dual-Reprojection Temporal Resolve (Surface UV + Virtual Reflection UV + 4-Step Safe Puddle Backoff)
    if (temporalMax > 0.001f && !isHud)
    {
        float2 uv = (float2(id.xy) + 0.5f) * vScreenParams.zw;
        float3 viewPos = ReconstructViewPos(uv, centerZ);
        float3 surfWorldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;

        // Candidate 1: Surface-reprojected UV (preferring G-Buffer MV when non-zero)
        float2 uvSurface = uv;
        bool validSurface = false;
        float4 surfClip = mul(float4(surfWorldPos, 1.0f), mPrevViewProj);
        if (surfClip.w > 0.05f)
        {
            if (dot(cMv.xy, cMv.xy) > 1e-10f)
            {
                uvSurface = uv - cMv.xy;
            }
            else
            {
                float2 surfNdc = surfClip.xy / surfClip.w;
                uvSurface = float2(surfNdc.x * 0.5f + 0.5f, 0.5f - surfNdc.y * 0.5f);
            }
            validSurface = all(uvSurface > 0.003f) && all(uvSurface < 0.997f);
        }

        float4 histSurface = float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool validSurfHist = false;
        if (validSurface)
        {
            histSurface = g_SsrHistory.SampleLevel(g_SmpLinear, uvSurface, 0.0f);
            validSurfHist = !any(isnan(histSurface)) && !any(isinf(histSurface)) && (histSurface.a > 0.01f);
        }

        // Candidate 2: Virtual-reflection reprojected UV using reflected hit distance
        float hitDist = meta.a * 50.0f;
        bool isSkyMiss = (centerRaw.a <= 0.001f && meta.b <= 0.05f);
        float2 uvVirtual = uvSurface;
        float4 histVirtual = float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool validVirtHist = false;

        if (roughness < 0.65f && (hitDist > 0.01f || isSkyMiss))
        {
            float effHitDist = isSkyMiss ? 1000.0f : hitDist;
            float3 reprojViewPos = viewPos + normalize(viewPos) * effHitDist;
            float3 virtWorldPos = mul(float4(reprojViewPos, 1.0f), mInvView).xyz;
            float4 prevClip = mul(float4(virtWorldPos, 1.0f), mPrevViewProj);

            if (prevClip.w > 0.05f)
            {
                float2 prevNdc = prevClip.xy / prevClip.w;
                float2 targetUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);

                if (isFlatWaterPuddle)
                {
                    if (validSurface)
                    {
                        // 4-step safe-lookup backoff keeps rippled puddle lookups off dry banks/shorelines
                        float2 surfDelta = uv - uvSurface;
                        [unroll]
                        for (int step = 0; step < 4; ++step)
                        {
                            float t = 1.0f - 0.25f * float(step);
                            float2 testUv = lerp(uvSurface, targetUv, t);
                            if (any(testUv <= 0.003f) || any(testUv >= 0.997f))
                                continue;

                            float4 testHist = g_SsrHistory.SampleLevel(g_SmpLinear, testUv, 0.0f);
                            if (any(isnan(testHist)) || any(isinf(testHist)) || testHist.a <= 0.01f)
                                continue;

                            float2 curApproxUv = testUv + surfDelta;
                            if (any(curApproxUv < 0.002f) || any(curApproxUv > 0.998f))
                                continue;

                            int2 curPix = clamp(int2(curApproxUv * vScreenParams.xy), int2(0, 0), int2(dims) - 1);
#ifdef USE_MSAA
                            float4 curP = g_Position.Load(curPix, 0);
#else
                            float4 curP = g_Position.Load(int3(curPix, 0));
#endif
                            if (curP.z <= 0.001f || abs(curP.z - centerZ) >= max(centerZ * 0.08f, 0.20f))
                                continue;

                            float4 curM = g_SsrMeta.Load(int3(curPix, 0));
                            if (curM.r < 0.012f || curM.g >= 0.22f)
                                continue;

                            float3 curWN = normalize(mul(float4(UnpackGBufNormal(curP.xy), 0.0f), mInvView).xyz);
                            bool histOk = abs(testHist.a - reflectWeight) < max(0.35f, reflectWeight * 0.70f);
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
                else if (all(targetUv > 0.004f) && all(targetUv < 0.996f))
                {
                    float4 testHist = g_SsrHistory.SampleLevel(g_SmpLinear, targetUv, 0.0f);
                    if (!any(isnan(testHist)) && !any(isinf(testHist)) && testHist.a > 0.01f)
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
            float rlDenom = max(rlStd, 0.035f);
            float ycDenom = max(length(ycStd), 0.05f);

            float errSurf = 1e6f;
            float scoreSurf = 1e6f;
            if (validSurfHist)
            {
                float sRL = SsrReinhardLuma(histSurface.rgb);
                float3 sYC = SsrRgbToYCoCg(SsrReinhardCompress(histSurface.rgb));
                errSurf = abs(sRL - rlMean) / rlDenom;
                float colErr = length(sYC - ycMean) / ycDenom;
                float smoothPenalty = lerp(0.40f, 0.0f, smoothstep(0.02f, 0.28f, roughness));
                scoreSurf = errSurf + colErr * 0.25f + smoothPenalty;
            }

            float errVirt = 1e6f;
            float scoreVirt = 1e6f;
            if (validVirtHist)
            {
                float vRL = SsrReinhardLuma(histVirtual.rgb);
                float3 vYC = SsrRgbToYCoCg(SsrReinhardCompress(histVirtual.rgb));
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

            float clampSigma = isMirrorPuddle ? 1.05f : lerp(1.25f, 1.75f, smoothstep(0.05f, 0.45f, roughness));
            float3 padYc = max(ycStd * clampSigma, float3(0.025f, 0.015f, 0.015f));
            float3 hYc = SsrRgbToYCoCg(SsrReinhardCompress(chosenHist.rgb));
            float3 clampedYc = clamp(hYc, ycMean - padYc, ycMean + padYc);
            float3 clampedHist = SsrReinhardInvert(SsrYCoCgToRgb(clampedYc));

            float errReject = saturate(1.0f - max(chosenErr - 2.2f, 0.0f) * 0.22f);
            float weightDiff = abs(chosenHist.a - reflectWeight) / max(max(reflectWeight, chosenHist.a), 0.08f);
            float disoccReject = saturate(1.0f - max(weightDiff - 0.35f, 0.0f) * 1.2f);
            float2 velPx = abs(chosenUv - uv) * vScreenParams.xy;
            float velReject = saturate(1.0f - length(velPx) * (isMirrorPuddle ? 0.04f : 0.020f));
            float wBlend = temporalMax * errReject * disoccReject * velReject;
            resolved = lerp(resolved, clampedHist, wBlend);
        }
    }

    if (any(isnan(resolved)) || any(isinf(resolved)))
        resolved = float3(0.0f, 0.0f, 0.0f);

    g_SsrResolved[id.xy] = float4(clamp(resolved, 0.0f, 16.0f), saturate(reflectWeight));
}
