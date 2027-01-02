#include "native_common.hlsli"

// Edge-preserving 3x3 bilateral + motion-vector/reprojected temporal denoiser for
// Native Hi-Z Per-Light Dynamic Contact Shadows (rt_ssfx_sss_tmp: left half = slots 0..3, right half = slots 4..7).
// Eliminates per-pixel STBN stipple grain on grass, mud, and rocks around campfires/lamps while
// preserving bold dark shadows and sharp depth silhouettes with zero cross-half bleed.

Texture2D<float4>   g_DynRaw        : register(t0);
#ifdef USE_MSAA
Texture2DMS<float4> g_Position      : register(t1);
Texture2DMS<float4> g_MotionVectors : register(t3);
#else
Texture2D<float4>   g_Position      : register(t1);
Texture2D<float4>   g_MotionVectors : register(t3);
#endif
Texture2D<float4>   g_DynHist       : register(t2);

SamplerState g_SmpLinear : register(s0);

RWTexture2D<float4> g_DynOut : register(u0);

float4 LoadPos(int2 p)
{
#ifdef USE_MSAA
    return g_Position.Load(p, 0);
#else
    return g_Position.Load(int3(p, 0));
#endif
}

float4 LoadMV(int2 p)
{
#ifdef USE_MSAA
    return g_MotionVectors.Load(p, 0);
#else
    return g_MotionVectors.Load(int3(p, 0));
#endif
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 dims = uint2(vScreenParams.xy);
    if (any(id.xy >= dims))
        return;

    int halfMode = int(vMisc.z + 0.5f); // 0=both, 1=left only (slots 0..3), 2=right only (slots 4..7)
    uint splitX = dims.x >> 1u;
    uint leftW = (halfMode == 1) ? ((dims.x + 1u) >> 1u) : splitX;

    // Inactive half stays neutral unshadowed white (1.0)
    if (halfMode == 1 && id.x >= leftW)
    {
        g_DynOut[id.xy] = float4(1.0f, 1.0f, 1.0f, 1.0f);
        return;
    }
    if (halfMode == 2 && id.x < splitX)
    {
        g_DynOut[id.xy] = float4(1.0f, 1.0f, 1.0f, 1.0f);
        return;
    }

    bool rightHalf = (halfMode == 2) ? true : ((halfMode == 1) ? false : (id.x >= splitX));
    int halfMinX = rightHalf ? int(splitX) : 0;
    int halfMaxX = rightHalf ? (int(dims.x) - 1) : max(int(leftW) - 1, 0);
    float halfSpan = float(max(halfMaxX - halfMinX + 1, 1));
    int2 maxPix = int2(dims) - 1;

    float2 sceneUV = float2(
        saturate((float(int(id.x) - halfMinX) + 0.5f) / halfSpan),
        saturate((float(id.y) + 0.5f) * vScreenParams.w));
    int2 centerSp = clamp(int2(sceneUV * float2(dims)), int2(0, 0), maxPix);

    float4 centerPos = LoadPos(centerSp);
    float centerZ = centerPos.z;
    if (centerZ <= 0.001f || centerZ > 180.0f || isnan(centerZ) || isinf(centerZ))
    {
        g_DynOut[id.xy] = float4(1.0f, 1.0f, 1.0f, 1.0f);
        return;
    }

    float4 mvCenter = LoadMV(centerSp);
    bool isHud = IsAtmosHudTag(mvCenter.b);
    if (isHud)
    {
        g_DynOut[id.xy] = float4(1.0f, 1.0f, 1.0f, 1.0f);
        return;
    }

    bool isSkinned = (abs(mvCenter.b + 0.7f) < 0.05f);
    bool isTerrain = IsSsfxTerrainTag(mvCenter.b);
    bool isFlora = !isTerrain && (IsFloraMtl(UnpackGBufMtl(centerPos.w)) || IsAtmosFloraTag(mvCenter.b));
    float3 centerN = UnpackGBufNormal(centerPos.xy);

    float depthSigma = max(centerZ * (isFlora ? 0.070f : 0.028f), isFlora ? 0.035f : 0.015f);
    float invDepthSigma = 1.0f / depthSigma;

    float4 centerRaw = g_DynRaw.Load(int3(id.xy, 0));
    float4 sumVal = centerRaw * (isFlora ? 1.0f : 1.5f);
    float sumWeight = (isFlora ? 1.0f : 1.5f);
    float4 minRaw = centerRaw;
    float4 maxRaw = centerRaw;

    static const int2 kOff[8] = {
        int2(-1, -1), int2( 0, -1), int2( 1, -1),
        int2(-1,  0),               int2( 1,  0),
        int2(-1,  1), int2( 0,  1), int2( 1,  1)
    };
    static const float kSpat[8] = {
        0.55f, 0.85f, 0.55f,
        0.85f,        0.85f,
        0.55f, 0.85f, 0.55f
    };

    [unroll]
    for (int k = 0; k < 8; ++k)
    {
        int2 np = int2(
            clamp(int(id.x) + kOff[k].x, halfMinX, halfMaxX),
            clamp(int(id.y) + kOff[k].y, 0, maxPix.y));

        float2 nUV = float2(
            saturate((float(np.x - halfMinX) + 0.5f) / halfSpan),
            saturate((float(np.y) + 0.5f) * vScreenParams.w));
        int2 nSp = clamp(int2(nUV * float2(dims)), int2(0, 0), maxPix);

        float4 sPos = LoadPos(nSp);
        float sZ = sPos.z;
        if (sZ <= 0.001f || isnan(sZ) || isinf(sZ))
            continue;

        float sMvB = LoadMV(nSp).b;
        if (IsAtmosHudTag(sMvB))
            continue;

        float wDepth = exp(-abs(sZ - centerZ) * invDepthSigma);
        float wNorm = isFlora ? 1.0f : pow(saturate(dot(centerN, UnpackGBufNormal(sPos.xy))), 6.0f);
        float w = kSpat[k] * wDepth * wNorm;

        float4 sVal = g_DynRaw.Load(int3(np, 0));
        sumVal += sVal * w;
        sumWeight += w;

        if (wDepth > 0.30f)
        {
            minRaw = min(minRaw, sVal);
            maxRaw = max(maxRaw, sVal);
        }
    }

    float4 filtered = saturate(sumVal / max(sumWeight, 1e-4f));

    // Motion-vector + reprojected temporal accumulation clamped to local 3x3 bounds (zero ghosting, zero grain)
    float temporalWeight = vGtaoExtra.z;
    if (temporalWeight > 0.001f && !isSkinned)
    {
        float2 prevSceneUV;
        bool validReproj = false;
        if (dot(mvCenter.xy, mvCenter.xy) > 1e-10f)
        {
            prevSceneUV = sceneUV - mvCenter.xy;
            validReproj = true;
        }
        else
        {
            float3 viewPos = ReconstructViewPos(sceneUV, centerZ);
            float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
            float4 prevClip = mul(float4(worldPos, 1.0f), mPrevViewProj);
            if (prevClip.w > 0.05f)
            {
                float2 prevNdc = prevClip.xy / prevClip.w;
                prevSceneUV = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
                validReproj = true;
            }
        }

        if (validReproj && all(prevSceneUV > 0.001f) && all(prevSceneUV < 0.999f))
        {
            // Keep bilinear history sample strictly inside the active half so left/right light slots never bleed
            float minU = (float(halfMinX) + 0.5f) * vScreenParams.z;
            float maxU = (float(halfMaxX) + 0.5f) * vScreenParams.z;
            float prevU = clamp((float(halfMinX) + prevSceneUV.x * halfSpan) * vScreenParams.z, minU, maxU);
            float4 hist = g_DynHist.SampleLevel(g_SmpLinear, float2(prevU, prevSceneUV.y), 0.0f);
            if (!any(isnan(hist)) && !any(isinf(hist)))
            {
                float pad = isFlora ? 0.12f : 0.05f;
                hist = clamp(hist, saturate(minRaw - pad), saturate(maxRaw + pad));
                float2 velPx = abs(prevSceneUV - sceneUV) * vScreenParams.xy;
                float velReject = saturate(1.0f - length(velPx) * 0.045f);
                float effTemp = isFlora ? max(temporalWeight, 0.78f) : temporalWeight;
                filtered = lerp(filtered, hist, effTemp * velReject);
            }
        }
    }

    g_DynOut[id.xy] = saturate(filtered);
}
