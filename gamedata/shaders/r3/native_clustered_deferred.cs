#define NATIVE_LIGHTING_CUSTOM_CB
#include "native_direct_brdf.hlsli"

// ============================================================================
// Hybrid Clustered Deferred Direct Lighting (DX12 R5 Compute)
//   Evaluates all eligible unshadowed point & spot lights in a single tiled
//   3D-cluster pass, reading G-Buffer + async-built light clusters and writing
//   additive direct radiance into rt_Accumulator UAV (preserving .a emissive!).
// ============================================================================

cbuffer SClusterDeferredCB : NATIVE_CB_FRAME
{
    row_major float4x4 mInvView;
    row_major float4x4 mView;

    float4 vCameraPos;     // xyz = camera world pos, w = unused
    float4 vScreenRes;     // x = W, y = H, z = 1/W, w = 1/H
    float4 vProjParams;    // x = P00, y = P11, z = P20, w = P21
    float4 vClusterDims;   // x = gridX (16), y = gridY (9), z = gridZ (24), w = lightCount
    float4 vClusterDepth;  // x = zNear, y = zFar, z = logScale, w = logBias
    float4 vFlags;         // x = atmosMode (0/1), y = linearLight (0/1), z = stereoNormal (0/1), w = unused
    float4 vAtmosParams;   // x = specIntensity, y = specTintBlend, z = rainWetness, w = rainDensity
};

#ifndef USE_DX12_BINDLESS
Texture2D<float4>                     tPosition      : register(t0);
Texture2D<float4>                     tColor         : register(t1);
Texture2D<float4>                     tMotionVectors : register(t2);
StructuredBuffer<SNativeClusterLight> tLights        : register(t3);
StructuredBuffer<uint2>               tGrid          : register(t4);
StructuredBuffer<uint>                tIndices       : register(t5);

RWTexture2D<float4>                   u_Accum        : register(u0);
#endif

static const uint MAX_LIGHTS_PER_CLUSTER = 64u;

float3 CD_ReconstructViewPos(float2 uv, float viewZ)
{
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float vx = viewZ * (ndc.x - vProjParams.z) / max(abs(vProjParams.x), 1e-5f);
    float vy = viewZ * (ndc.y - vProjParams.w) / max(abs(vProjParams.y), 1e-5f);
    return float3(vx, vy, viewZ);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint screenW = (uint)vScreenRes.x;
    uint screenH = (uint)vScreenRes.y;
    if (id.x >= screenW || id.y >= screenH)
        return;

#ifdef USE_DX12_BINDLESS
    Texture2D<float4>                     tPosition      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture2D<float4>                     tColor         = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture2D<float4>                     tMotionVectors = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    StructuredBuffer<SNativeClusterLight> tLights        = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    StructuredBuffer<uint2>               tGrid          = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    StructuredBuffer<uint>                tIndices       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    RWTexture2D<float4>                   u_Accum        = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
#endif

    // 1. Depth / sky / NaN / Inf early-out (IEEE-safe without triggering FXC X3577)
    float4 gpos = tPosition.Load(int3(id.xy, 0));
    float viewZ = gpos.z;
    if (!(viewZ > 0.005f && viewZ < vClusterDepth.y))
        return;

    // 2. HUD pixels stay on raster accum_point / accum_spot (HUD projection scale + HUD SSS)
    float4 mv = tMotionVectors.Load(int3(id.xy, 0));
    if (NDB_IsHudTag(mv.b))
        return;

    // 3. Locate 3D frustum cluster using exact stored slice parameters from BuildLightClusters()
    float2 uv = (float2(id.xy) + 0.5f) * vScreenRes.zw;
    uint gx = (uint)vClusterDims.x;
    uint gy = (uint)vClusterDims.y;
    uint gz = (uint)vClusterDims.z;
    uint cx = min((uint)(uv.x * vClusterDims.x), gx - 1u);
    uint cy = min((uint)(uv.y * vClusterDims.y), gy - 1u);
    uint cz = min((uint)max(floor(log(max(viewZ, vClusterDepth.x)) * vClusterDepth.z + vClusterDepth.w), 0.0f), gz - 1u);

    uint clusterIdx = cx + cy * gx + cz * (gx * gy);
    uint2 grid = tGrid[clusterIdx];
    if (grid.y == 0u)
        return;

    // 4. Decode G-Buffer surface & PBR material once per pixel
    bool isStereo = (vFlags.z > 0.5f);
    SDirectSurface surf;
    surf.posView     = CD_ReconstructViewPos(uv, viewZ);
    surf.normalView  = NDB_UnpackGBufNormal(gpos.xy, isStereo);
    surf.viewDir     = normalize(-surf.posView);
    surf.albedoGloss = tColor.Load(int3(id.xy, 0));
    surf.mtl         = NDB_UnpackGBufMtl(gpos.w);
    surf.mvB         = mv.b;

    SDirectParams params;
    params.flags = ((vFlags.x > 0.5f) ? NDB_FLAG_ATMOS_PBR : 0u)
                 | ((vFlags.y > 0.5f) ? NDB_FLAG_LINEAR_LIGHT : 0u)
                 | (isStereo ? NDB_FLAG_STEREO_NORMAL : 0u);
    params.specIntensity = vAtmosParams.x;
    params.specTintBlend = vAtmosParams.y;
    params.rainWetness   = vAtmosParams.z;

    SDirectMaterial mat = NDB_DecodeSurfaceMaterial(surf, params);

    // 5. Evaluate all clustered-deferred eligible lights (spotExtra.w <= 0.5 skips shadowed & raster-fallback)
    float3 rgbSum = float3(0.0f, 0.0f, 0.0f);
    uint count = min(grid.y, MAX_LIGHTS_PER_CLUSTER);

    [loop]
    for (uint k = 0u; k < count; ++k)
    {
        uint lightIdx = tIndices[grid.x + k];
        SNativeClusterLight L = tLights[lightIdx];
        if (L.spotExtra.w > 0.5f)
            continue;

        rgbSum += EvalDirectPointSpotBRDF(L, surf, mat, params);
    }

    if (!(all(rgbSum >= 0.0f) && all(rgbSum < 1e6f)))
        return;

    // 6. Read-modify-write additive into rt_Accumulator UAV (preserve curAccum.a!)
    if (any(rgbSum > 1e-6f))
    {
        float4 curAccum = u_Accum[id.xy];
        u_Accum[id.xy] = float4(curAccum.rgb + clamp(rgbSum, 0.0f, 16.0f), curAccum.a);
    }
}
