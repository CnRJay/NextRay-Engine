// ============================================================================
// NextRay-Engine — Pass 3a: Half-Res DXR 1.1 Rain Shelter Raycast (SM 6.6 CS)
// ============================================================================
// Traces 1 ray per half-res pixel along the wind-tilted sky vector (TMax=60 m,
// alpha-testing foliage) and temporally blends (alpha=0.12 on Main, raw on SVP).

#include "native_rain_common.hlsli"

cbuffer SRainDxrSceneCB : register(b2)
{
    DxrSceneCBData g_scene;
};

[numthreads(8, 8, 1)]
void CSShelter(uint3 dtid : SV_DispatchThreadID)
{
    uint2 halfDims = uint2(vHalfScreenParams.xy);
    if (any(dtid.xy >= halfDims))
        return;

    RaytracingAccelerationStructure tlas         = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    Texture2D<float4>               tPosition    = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    Texture2D<float4>               tMotionVecs  = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    Texture2D<float>                tPrevShelter = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];
    RWTexture2D<float>              uCurrShelter = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(4)];
    SamplerState                    sLinearClamp = SamplerDescriptorHeap[RAIN_BINDLESS_IDX(5)];
    SamplerState                    sLinearWrap  = SamplerDescriptorHeap[RAIN_BINDLESS_IDX(6)];

    // Checkerboard sub-pixel jitter across 2x2 block on Main for smooth temporal coverage
    uint2 fullDims = uint2(vScreenParams.xy);
    uint2 jitter = (vCameraUp.w < 0.5f)
        ? uint2(vFlags.x & 1u, (vFlags.x >> 1u) & 1u)
        : uint2(0u, 0u);
    uint2 fullPx = min(dtid.xy * 2u + jitter, fullDims - 1u);

    float4 gpos = tPosition.Load(int3(fullPx, 0));
    float viewZ = gpos.z;
    if (viewZ <= 0.001f || viewZ > 150.0f || isnan(viewZ) || isinf(viewZ))
    {
        uCurrShelter[dtid.xy] = 1.0f;
        return;
    }

    float2 uv = (float2(fullPx) + 0.5f) * vScreenParams.zw;
    float3 viewPos = DxrReconstructViewPos(uv, viewZ, vProjParams);
    float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
    float3 viewN = DxrUnpackViewNormal(gpos.xy, vFlags.z);
    float3 worldN = normalize(mul(float4(viewN, 0.0f), mInvView).xyz);

    // Wind-tilted upward sky ray (-normalize(float3(windXZ * 0.5f, -8.0f)))
    float2 windXZ = vWindGlobal.xy * clamp(vWindGlobal.z * 2.0f, 0.0f, 3.0f);
    float3 skyRayDir = normalize(float3(-windXZ.x * 0.5f, 8.0f, -windXZ.y * 0.5f));
    float3 rayOrigin = worldPos + worldN * 0.06f + float3(0.0f, 0.04f, 0.0f);

    float hitT = 60.0f;
    bool occluded = DxrTraceShadowOccluded(
        tlas, rayOrigin, skyRayDir, 0.04f, 60.0f, DXR_LIGHT_RAY_FLAGS,
        g_scene, sLinearWrap, hitT);

    float exposed = occluded ? 0.0f : 1.0f;

    // Temporal accumulation on Main viewport (reset on disocclusion / camera cut / SVP)
    if (vCameraUp.w < 0.5f && vFogParams.w > 0.5f)
    {
        float2 mvXY = tMotionVecs.Load(int3(fullPx, 0)).xy;
        float2 prevUv;
        float prevZ;
        if (DxrComputePrevUV(uv, mvXY, worldPos, mPrevViewProj, prevUv, prevZ))
        {
            float prevVal = tPrevShelter.SampleLevel(sLinearClamp, prevUv, 0.0f);
            // Smooth 0.12 temporal blend stabilizes foliage canopy dither while responding quickly to doors/roof edges
            exposed = lerp(prevVal, exposed, 0.12f);
        }
    }

    uCurrShelter[dtid.xy] = saturate(exposed);
}
