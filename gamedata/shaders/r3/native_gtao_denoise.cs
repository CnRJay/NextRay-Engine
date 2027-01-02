#include "native_common.hlsli"

Texture2D<float>    g_GtaoRaw     : register(t0);
#ifdef USE_MSAA
Texture2DMS<float4> g_Position      : register(t1);
Texture2DMS<float4> g_MotionVectors : register(t3);
#else
Texture2D<float4>   g_Position      : register(t1);
Texture2D<float4>   g_MotionVectors : register(t3);
#endif
Texture2D<float4>   g_GtaoHistory   : register(t2);

SamplerState g_SmpLinear : register(s0);

RWTexture2D<float4> g_GtaoResolved : register(u0);

// 6x6 half-res shared tile covering the full 3x3 neighborhood of all 8x8 full-res threads (~1.1 KB LDS).
// Cuts 3x3 bilateral upsample G-buffer/MV/AO loads and normal unpacks by 16x with bit-exact output.
groupshared float4 s_TileNZ[36];  // xyz = unpacked view normal, w = linear viewZ (0 if invalid/sky)
groupshared float  s_TileAo[36];  // half-res raw GTAO value
groupshared uint   s_TileHud[36]; // 1 if HUD pixel, 0 otherwise
groupshared int2   s_TileSp[36];  // full-res tap pixel coordinate matching min(hp * 2, dims - 1)

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    int2 dimsI = int2(vScreenParams.xy);
    int2 maxPix = max(dimsI - 1, int2(0, 0));
    int2 halfDims = max(int2(vHalfScreenParams.xy), int2(1, 1));
    int2 maxHalf = halfDims - 1;
    // Clamp groupHalfOrigin so even odd-dimension rightmost/bottommost full-res pixels keep baseHp + (-1..+1) in [0..5].
    int2 groupHalfOrigin = min(int2(groupID.xy) * 4, maxHalf) - 1;
    uint flatIdx = localID.y * 8u + localID.x;

    if (flatIdx < 36u)
    {
        int ly = int(flatIdx / 6u);
        int lx = int(flatIdx - uint(ly) * 6u);
        int2 hp = clamp(groupHalfOrigin + int2(lx, ly), int2(0, 0), maxHalf);
        int2 sp = min(hp * 2, maxPix);
#ifdef USE_MSAA
        float4 sPos = g_Position.Load(sp, 0);
        float  sMvB = g_MotionVectors.Load(sp, 0).b;
#else
        float4 sPos = g_Position.Load(int3(sp, 0));
        float  sMvB = g_MotionVectors.Load(int3(sp, 0)).b;
#endif
        float sZ = sPos.z;
        bool validZ = (sZ > 0.001f && !isnan(sZ) && !isinf(sZ));
        float3 sN = validZ ? UnpackGBufNormal(sPos.xy) : float3(0.0f, 0.0f, 1.0f);
        s_TileNZ[flatIdx] = float4(sN, validZ ? sZ : 0.0f);
        s_TileAo[flatIdx] = g_GtaoRaw.Load(int3(hp, 0));
        s_TileHud[flatIdx] = IsAtmosHudTag(sMvB) ? 1u : 0u;
        s_TileSp[flatIdx] = sp;
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 dims = uint2(dimsI);
    if (any(id.xy >= dims))
        return;

#ifdef USE_MSAA
    float4 centerPos = g_Position.Load(int2(id.xy), 0);
    float4 mvCenter  = g_MotionVectors.Load(int2(id.xy), 0);
#else
    float4 centerPos = g_Position.Load(int3(id.xy, 0));
    float4 mvCenter  = g_MotionVectors.Load(int3(id.xy, 0));
#endif
    float centerZ = centerPos.z;
    if (centerZ <= 0.001f || isnan(centerZ) || isinf(centerZ))
    {
        g_GtaoResolved[id.xy] = float4(0.0f, 1.0f, 0.0f, 1.0f);
        return;
    }

    bool isHud = IsAtmosHudTag(mvCenter.b);
    bool isSkinned = (!isHud) && (abs(mvCenter.b + 0.7f) < 0.05f);
    bool isFlora = (!isHud) && (IsFloraMtl(UnpackGBufMtl(centerPos.w)) || IsAtmosFloraTag(mvCenter.b));

    float3 centerN = UnpackGBufNormal(centerPos.xy);
    int2 baseHp = clamp(int2(id.xy >> 1), int2(0, 0), maxHalf);
    int2 centerTile = baseHp - groupHalfOrigin;
    float fallbackVal = s_TileAo[centerTile.y * 6 + centerTile.x];

    float depthSigma = max(centerZ * (isFlora ? 0.060f : 0.03f), isFlora ? 0.035f : 0.02f);
    float invDepthSigma = 1.0f / depthSigma;

    float sumVal = 0.0f;
    float sumWeight = 0.0f;
    float minAO = 1.0f;
    float maxAO = 0.0f;
    bool hasValidAoBounds = false;

    // Full-res 3x3 half-res joint depth+normal bilateral upsample.
    // Never cross HUD/world boundaries so HUD weapons never bleed AO halos onto nearby walls or ground.
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        int rowOff = (centerTile.y + dy) * 6;
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            int idx = rowOff + (centerTile.x + dx);
            float4 sNZ = s_TileNZ[idx];
            float sZ = sNZ.w;
            bool sHud = (s_TileHud[idx] != 0u);
            if (sZ <= 0.001f || sHud != isHud)
                continue;

            float3 sN = sNZ.xyz;
            float wDepth = exp(-abs(sZ - centerZ) * invDepthSigma);
            float wNorm = isFlora ? 1.0f : pow(saturate(dot(centerN, sN)), 6.0f);
            float2 dPx = float2(s_TileSp[idx] - int2(id.xy));
            float wSpatial = exp(-dot(dPx, dPx) * (isFlora ? 0.10f : 0.14f));
            float w = wSpatial * wDepth * wNorm;

            float sVal = s_TileAo[idx];
            sumVal += sVal * w;
            sumWeight += w;

            if (wDepth > 0.35f)
            {
                minAO = min(minAO, sVal);
                maxAO = max(maxAO, sVal);
                hasValidAoBounds = true;
            }
        }
    }

    float filtered = (sumWeight > 1e-4f) ? (sumVal / sumWeight) : fallbackVal;
    if (!hasValidAoBounds)
    {
        minAO = filtered;
        maxAO = filtered;
    }

    // Depth-rejected + motion-vector temporal stabilization (zero ghost trails behind moving guns or walking NPCs).
    // .r stores signed linear viewZ (negative for HUD, positive for world, 0 for sky/invalid).
    float temporalWeight = vGtaoExtra.z;
    if (temporalWeight > 0.001f && !isHud && !isSkinned)
    {
        float2 uv = (float2(id.xy) + 0.5f) * vScreenParams.zw;
        float3 viewPos = ReconstructViewPos(uv, centerZ);
        float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
        float4 prevClip = mul(float4(worldPos, 1.0f), mPrevViewProj);
        if (prevClip.w > 0.05f)
        {
            float2 prevUv;
            if (dot(mvCenter.xy, mvCenter.xy) > 1e-10f)
            {
                prevUv = uv - mvCenter.xy;
            }
            else
            {
                float2 prevNdc = prevClip.xy / prevClip.w;
                prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
            }

            if (all(prevUv > 0.0005f) && all(prevUv < 0.9995f))
            {
                // Verify 2x2 footprint in history buffer: reject immediately if any tap was HUD, sky,
                // or a different depth (e.g., gun/character disocclusion).
                float2 fPix = prevUv * float2(dims) - 0.5f;
                int2 p0 = clamp(int2(floor(fPix)), int2(0, 0), int2(dims) - 1);
                int2 p1 = min(p0 + int2(1, 1), int2(dims) - 1);
                float d00 = g_GtaoHistory.Load(int3(p0.x, p0.y, 0)).r;
                float d10 = g_GtaoHistory.Load(int3(p1.x, p0.y, 0)).r;
                float d01 = g_GtaoHistory.Load(int3(p0.x, p1.y, 0)).r;
                float d11 = g_GtaoHistory.Load(int3(p1.x, p1.y, 0)).r;

                float expectedPrevZ = prevClip.w;
                float minHistZ = min(min(d00, d10), min(d01, d11));
                float maxHistZ = max(max(d00, d10), max(d01, d11));
                float maxDepthErr = max(abs(minHistZ - expectedPrevZ), abs(maxHistZ - expectedPrevZ))
                                  / max(expectedPrevZ, 0.25f);

                float depthErrLo  = isFlora ? 0.05f : 0.03f;
                float depthErrMax = isFlora ? 0.14f : 0.08f;
                if (minHistZ > 0.001f && maxDepthErr < depthErrMax)
                {
                    float4 hist = g_GtaoHistory.SampleLevel(g_SmpLinear, prevUv, 0.0f);
                    if (!any(isnan(hist)) && !any(isinf(hist)))
                    {
                        // Accumulate in pre-boost linear-ish space (.g) so flora AO converges smoothly
                        // without grain before the post-denoise darkening curve is applied to .a.
                        float histAo = hist.g;
                        float pad = isFlora ? 0.12f : 0.02f;
                        histAo = clamp(histAo, saturate(minAO - pad), saturate(maxAO + pad));
                        float2 vel = abs(prevUv - uv) * vScreenParams.xy;
                        float velReject = saturate(1.0f - length(vel) * 0.04f);
                        float depthReject = 1.0f - smoothstep(depthErrLo, depthErrMax, maxDepthErr);
                        float effTemporal = isFlora ? max(temporalWeight, 0.78f) : temporalWeight;
                        float wBlend = effTemporal * velReject * depthReject;
                        filtered = lerp(filtered, histAo, wBlend);
                    }
                }
            }
        }
    }

    float unboosted = saturate(filtered);
    float minOcc = clamp(vMisc.w, 0.13f, 0.45f);
    float finalAo = isFlora
        ? max(pow(max(unboosted, 1e-4f), 2.15f / 1.15f), minOcc)
        : unboosted;
    float signedZ = isHud ? -centerZ : centerZ;
    g_GtaoResolved[id.xy] = float4(signedZ, unboosted, 0.0f, saturate(finalAo));
}
