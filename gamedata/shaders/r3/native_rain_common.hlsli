#ifndef NATIVE_RAIN_COMMON_HLSLI
#define NATIVE_RAIN_COMMON_HLSLI

// ============================================================================
// NextRay-Engine — Shared SM 6.6 DXIL Contracts for 3D Ray-Traced Physical Rain
// ============================================================================
// Exact binary parity with CRainSystemDX12 (src/Layers/xrRenderPC_R5/r5_rt_rain.h)
// and nextray::rain_bake::SRoofEdgeEmitter (r5_rain_bake_core.h).

#include "native_dxr_common.hlsli"

cbuffer NativeRainBindlessIndices : register(b0)
{
    uint4 g_RainBindless[4];
};
#define RAIN_BINDLESS_IDX(i) (g_RainBindless[uint(i) >> 2u][uint(i) & 3u])

// Exact 672-byte match with CRainSystemDX12::SRainPassCB
cbuffer SRainPassCB : register(b1)
{
    row_major float4x4 mView;
    row_major float4x4 mInvView;
    row_major float4x4 mProj;
    row_major float4x4 mViewProj;
    row_major float4x4 mPrevViewProj;

    float4 vCameraPos;        // xyz = camWorldPos, w = zNear
    float4 vCameraRight;      // xyz = worldRight, w = pixelWorldScale (2.0 / (height * P11))
    float4 vCameraUp;         // xyz = worldUp, w = isSVP (0/1)
    float4 vScreenParams;     // x = W, y = H, z = 1/W, w = 1/H
    float4 vHalfScreenParams; // x = halfW, y = halfH, z = 1/halfW, w = 1/halfH
    float4 vProjParams;       // x = P00, y = P11, z = P20, w = P21

    float4 vRainParams;       // x = rainDensity (0..1), y = wetness (0..1), z = deltaTime, w = engineTime
    float4 vRainConfig;       // x = activeSkyDropCount, y = puddleMode (0/1/2), z = ripplesEnabled (0/1), w = shelterDxrEnabled (0/1)
    float4 vWindGlobal;       // x = windDirX, y = windDirZ, z = windStrength, w = hasWindField (0/1)
    float4 vWindOrigin;       // x = snapX, y = snapZ, z = fieldWorldSize, w = 1/fieldRes
    float4 vPuddleGrid;       // x = originX, y = originZ, z = invGridWidthM, w = invGridHeightM
    float4 vPuddleGridExtra;  // x = cellSize, y = puddleFill (0..1), z = hasBake (0/1), w = gridTexW (float)

    float4 vSunDirColor;      // xyz = dir TOWARD sun (world, normalized), w = sunActive (0/1)
    float4 vSunColor;         // rgb = sunColor, w = skyOpen (0..1)
    float4 vHemiColor;        // rgb = hemiColor, w = isUnderground (0/1)
    float4 vFogColor;         // rgb = fogColor, w = fogNear
    float4 vFogParams;        // x = invFogRange, y = fogFar, z = hizMipCount, w = historyValid (0/1)

    float4 vLightningDir;     // xyz = dirToBoltWorld, w = lightningActive (0/1)
    float4 vLightningColor;   // rgb = flashColor, w = totalFlashIntensity
    float4 vLightningEnv;     // x = leader, y = returnStroke, z = bolt, w = afterglow

    uint4  vFlags;            // x = frameIndex, y = isAtmos (0/1), z = isStereo (0/1), w = isHemiSq (0/1)
    uint4  vCounts;           // x = dropCapacity, y = splashCapacity, z = roofEdgeCount, w = resetPool (0/1)
};

// 48-byte GPU raindrop (matches CRainSystemDX12::SRainDropGPU)
struct SRainDropGPU
{
    float3 pos;
    float  radius;
    float3 prevPos;
    uint   flags;
    float3 vel;
    float  hitT;
};

// 32-byte GPU impact splash (matches CRainSystemDX12::SRainSplashGPU)
struct SRainSplashGPU
{
    float3 pos;
    float  age;
    float3 normal;
    float  scaleFlags; // abs() = radius scale (m), > 0 = water crown, < 0 = solid spray
};

// 16-byte spatial-hashed analytical impact ripple (matches CRainSystemDX12::SRainRippleGPU)
struct SRainRippleGPU
{
    float2 posXZ;
    float  birthTime;
    float  energy;
};

// 48-byte baked roof-edge runoff emitter (matches nextray::rain_bake::SRoofEdgeEmitter)
struct SRoofEdgeEmitterGPU
{
    float3 p0;
    float  length;
    float3 p1;
    float  flowRate;
    float3 outwardDir;
    float  clearance;
};

static const uint  RAIN_DROP_ACTIVE    = 1u << 0u;
static const uint  RAIN_DROP_IS_DRIP   = 1u << 1u;
static const uint  RAIN_DROP_SHELTERED = 1u << 2u;
static const uint  RAIN_DROP_HIT_WATER = 1u << 3u;

static const uint  RAIN_MAX_DROPS      = 65536u;
static const uint  RAIN_DRIP_SLOTS     = 4096u;
static const uint  RAIN_MAX_SPLASHES   = 4096u;
static const uint  RAIN_RIPPLE_GRID    = 32u;
static const uint  RAIN_RIPPLE_MASK    = 31u;
static const uint  RAIN_RIPPLE_SLOTS   = 8u;
static const float RAIN_NO_ELEVATION   = -9000.0f;
static const float RAIN_SPLASH_LIFE    = 0.28f;

float RainHash01(uint x)
{
    return float(DxrHashU32(x) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float3 RainHash3(uint x)
{
    uint h0 = DxrHashU32(x);
    uint h1 = DxrHashU32(h0 ^ 0x9E3779B9u);
    uint h2 = DxrHashU32(h1 ^ 0x85EBCA6Bu);
    return float3(
        float(h0 & 0x00FFFFFFu),
        float(h1 & 0x00FFFFFFu),
        float(h2 & 0x00FFFFFFu)) * (1.0f / 16777216.0f);
}

float2 RainPackViewNormal(float3 n, uint isStereo)
{
    float lenSq = dot(n, n);
    n = (lenSq > 1e-6f) ? (n * rsqrt(lenSq)) : float3(0.0f, 0.0f, -1.0f);
    if (isStereo != 0u)
    {
        float2 xy = (n.z >= 0.999999f) ? float2(1.4142e-3f, 0.0f) : n.xy;
        return xy / (1.0f - min(n.z, 0.999999f));
    }
    float2 xy = (abs(n.x) + abs(n.y) < 1e-5f) ? float2(1e-5f, 0.0f) : n.xy;
    return float2(atan2(xy.y, xy.x) / 3.14159f, clamp(n.z, -1.0f, 1.0f));
}

// Safe Priority-Flood puddle map sampling: avoids bilinear corruption across -10000 sentinel edges.
// Returns float4(W_spill, maxDepth, permanentWaterY, capillaryRim).
float4 RainSamplePuddleMap(Texture2D<float4> puddleTex, float2 worldXZ)
{
    if (vPuddleGridExtra.z < 0.5f || vPuddleGrid.z <= 0.0f || vPuddleGrid.w <= 0.0f)
        return float4(-10000.0f, 0.0f, -10000.0f, 0.0f);

    float2 uv = (worldXZ - vPuddleGrid.xy) * vPuddleGrid.zw;
    if (any(uv < 0.0f) || any(uv >= 1.0f))
        return float4(-10000.0f, 0.0f, -10000.0f, 0.0f);

    uint texW, texH;
    puddleTex.GetDimensions(texW, texH);
    if (texW == 0u || texH == 0u)
        return float4(-10000.0f, 0.0f, -10000.0f, 0.0f);

    float2 fCoord = uv * float2(texW, texH) - 0.5f;
    int2 i0 = clamp(int2(floor(fCoord)), int2(0, 0), int2(int(texW) - 1, int(texH) - 1));
    int2 i1 = min(i0 + int2(1, 1), int2(int(texW) - 1, int(texH) - 1));
    float2 f = saturate(fCoord - float2(i0));

    float4 s00 = puddleTex.Load(int3(i0.x, i0.y, 0));
    float4 s10 = puddleTex.Load(int3(i1.x, i0.y, 0));
    float4 s01 = puddleTex.Load(int3(i0.x, i1.y, 0));
    float4 s11 = puddleTex.Load(int3(i1.x, i1.y, 0));

    float w00 = (1.0f - f.x) * (1.0f - f.y);
    float w10 = f.x * (1.0f - f.y);
    float w01 = (1.0f - f.x) * f.y;
    float w11 = f.x * f.y;

    // Bilinear capillaryRim (always valid [0..1])
    float rim = s00.a * w00 + s10.a * w10 + s01.a * w01 + s11.a * w11;

    // Valid-only weighted blend for W_spill & maxDepth so sentinel (-10000) never poisons rims
    float spillSum = 0.0f;
    float depthSum = 0.0f;
    float spillW = 0.0f;
    if (s00.x > RAIN_NO_ELEVATION) { spillSum += s00.x * w00; depthSum += s00.y * w00; spillW += w00; }
    if (s10.x > RAIN_NO_ELEVATION) { spillSum += s10.x * w10; depthSum += s10.y * w10; spillW += w10; }
    if (s01.x > RAIN_NO_ELEVATION) { spillSum += s01.x * w01; depthSum += s01.y * w01; spillW += w01; }
    if (s11.x > RAIN_NO_ELEVATION) { spillSum += s11.x * w11; depthSum += s11.y * w11; spillW += w11; }

    float wSpill = (spillW > 0.20f) ? (spillSum / spillW) : -10000.0f;
    float maxDepth = (spillW > 0.20f) ? (depthSum / spillW) : 0.0f;

    // Valid-only blend for permanentWaterY
    float waterSum = 0.0f;
    float waterW = 0.0f;
    if (s00.z > RAIN_NO_ELEVATION) { waterSum += s00.z * w00; waterW += w00; }
    if (s10.z > RAIN_NO_ELEVATION) { waterSum += s10.z * w10; waterW += w10; }
    if (s01.z > RAIN_NO_ELEVATION) { waterSum += s01.z * w01; waterW += w01; }
    if (s11.z > RAIN_NO_ELEVATION) { waterSum += s11.z * w11; waterW += w11; }
    float permWaterY = (waterW > 0.20f) ? (waterSum / waterW) : -10000.0f;

    return float4(wSpill, maxDepth, permWaterY, rim);
}

// Sample 3x3 toroidal spatial-hashed analytical impact ripples around worldXZ
float2 RainEvalRippleGrad(StructuredBuffer<SRainRippleGPU> rippleCells, float2 worldXZ, float engineTime)
{
    int2 baseCell = int2(floor(worldXZ));
    float2 gradXZ = float2(0.0f, 0.0f);

    [unroll]
    for (int dz = -1; dz <= 1; ++dz)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            uint2 wc = uint2(baseCell + int2(dx, dz)) & RAIN_RIPPLE_MASK;
            uint cellBase = (wc.y * RAIN_RIPPLE_GRID + wc.x) * RAIN_RIPPLE_SLOTS;

            [unroll]
            for (uint s = 0u; s < RAIN_RIPPLE_SLOTS; ++s)
            {
                SRainRippleGPU r = rippleCells[cellBase + s];
                if (r.energy <= 1e-4f)
                    continue;
                float age = engineTime - r.birthTime;
                if (age <= 0.0f || age > 1.85f)
                    continue;
                float2 d = worldXZ - r.posXZ;
                float distSq = dot(d, d);
                if (distSq > 2.25f)
                    continue;
                float dist = sqrt(distSq);
                float dr = dist - age * 0.48f;
                float env = exp(-dr * dr * 95.0f) * exp(-age * 2.6f) * r.energy;
                gradXZ += (d / max(dist, 1e-4f)) * (-sin(dr * 38.0f) * env);
            }
        }
    }
    return gradXZ;
}

// Sample CNativeWindField (256x256 RGBA16F over 128m x 128m) with global wind fallback
float3 RainSampleWind(Texture2D<float4> windTex, SamplerState smpLinear, float2 worldXZ)
{
    float2 baseWind = vWindGlobal.xy * clamp(vWindGlobal.z * 2.4f, 0.0f, 6.0f);
    if (vWindGlobal.w < 0.5f)
        return float3(baseWind.x, 0.0f, baseWind.y);

    float2 windUv = (worldXZ - vWindOrigin.xy) / max(vWindOrigin.z, 1.0f) + 0.5f;
    if (all(windUv > 0.005f) && all(windUv < 0.995f))
    {
        float4 wf = windTex.SampleLevel(smpLinear, windUv, 0.0f);
        return float3(baseWind.x + wf.x * 2.2f, wf.z * 1.8f, baseWind.y + wf.y * 2.2f);
    }
    return float3(baseWind.x, 0.0f, baseWind.y);
}

// Frustum + Hi-Z occlusion test for a world-space bounding sphere
bool RainIsVisibleFrustumHiZ(
    float3 worldPos,
    float radius,
    Texture2D<float2> hizTex,
    bool hasHiZ)
{
    float3 viewPos = mul(float4(worldPos, 1.0f), mView).xyz;
    if (viewPos.z + radius < max(vCameraPos.w, 0.12f) || viewPos.z - radius > 26.0f)
        return false;

    float4 clip = mul(float4(worldPos, 1.0f), mViewProj);
    if (clip.w <= 0.05f)
        return false;

    float margin = radius * max(abs(vProjParams.x), abs(vProjParams.y)) / max(clip.w, 0.1f) + 0.08f;
    float2 ndc = clip.xy / clip.w;
    if (abs(ndc.x) > 1.0f + margin || abs(ndc.y) > 1.0f + margin)
        return false;

    if (hasHiZ && vFogParams.z > 0.5f)
    {
        float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        if (all(uv >= 0.0f) && all(uv <= 1.0f))
        {
            float pxRadius = radius * abs(vProjParams.y) * vScreenParams.y * 0.5f / max(viewPos.z, 0.2f);
            uint mip = min(uint(max(floor(log2(max(pxRadius * 2.0f, 1.0f))), 0.0f)), uint(max(vFogParams.z - 1.0f, 0.0f)));
            uint mw = max(uint(vScreenParams.x) >> mip, 1u);
            uint mh = max(uint(vScreenParams.y) >> mip, 1u);
            int2 coord = clamp(int2(uv * float2(mw, mh)), int2(0, 0), int2(int(mw) - 1, int(mh) - 1));
            float2 hizMinMax = hizTex.Load(int3(coord, int(mip)));
            float maxSceneZ = hizMinMax.y;
            // Conservative occlusion check: drop is occluded only if closer surface is behind maxZ?
            // Wait: maxZ is the farthest surface in the tile! If viewPos.z - radius > maxSceneZ, the drop is strictly behind every pixel in the tile.
            if (maxSceneZ > 0.001f && maxSceneZ < (DXR_HIZ_SKY - 1.0f) && (viewPos.z - radius - 0.12f) > maxSceneZ)
                return false;
        }
    }
    return true;
}

#endif // NATIVE_RAIN_COMMON_HLSLI
