#include "froxel_common.hlsli"

#ifndef USE_DX12_BINDLESS
Texture2D<float> g_SunSmap : register(t0);
SamplerComparisonState g_SmpShadowCmp : register(s0);
RWTexture3D<float> g_SunVisOut : register(u0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint3 dims = uint3(vGridParams.xyz);
    if (any(id >= dims))
        return;

#ifdef USE_DX12_BINDLESS
    Texture2D<float>       g_SunSmap        = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture2D<float>       g_CloudShadow    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture3D<float>     g_SunVisOut      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    SamplerComparisonState g_SmpShadowCmp   = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    SamplerState           g_SmpLinearClamp = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
#endif

    float jitter = FroxelIGN(id, vWindAndJitter.w);
    float sliceNorm = (float(id.z) + jitter) * vInvGridParams.z;
    float linearZ = SliceToLinearDepth(sliceNorm);

    // Only touch slices that belong to this cascade's depth interval
    if (linearZ < vCascadeAndLights.x || linearZ > vCascadeAndLights.y)
        return;

    float3 worldPos = FroxelToWorldPos(id, jitter);
    float4 shadowCoord = mul(float4(worldPos, 1.0f), mSunCascadeXform);
    float invW = 1.0f / max(abs(shadowCoord.w), 1e-6f);
    float3 tc = shadowCoord.xyz * invW;

    float vis = 1.0f;
    bool inCascade = (tc.x > 0.002f && tc.x < 0.998f && tc.y > 0.002f && tc.y < 0.998f && tc.z > 0.0f && tc.z < 1.0f);
    if (inCascade)
    {
        // 4-tap rotated hardware PCF filter to keep volumetric god-rays crisp without aliasing
        float texel = vSunCascadeUVClip.x * 1.5f;
        float zCmp = saturate(tc.z - vSunCascadeUVClip.y);

        vis = 0.0f;
        vis += g_SunSmap.SampleCmpLevelZero(g_SmpShadowCmp, tc.xy + float2(-texel, -texel * 0.5f), zCmp);
        vis += g_SunSmap.SampleCmpLevelZero(g_SmpShadowCmp, tc.xy + float2( texel,  texel * 0.5f), zCmp);
        vis += g_SunSmap.SampleCmpLevelZero(g_SmpShadowCmp, tc.xy + float2( texel * 0.5f, -texel), zCmp);
        vis += g_SunSmap.SampleCmpLevelZero(g_SmpShadowCmp, tc.xy + float2(-texel * 0.5f,  texel), zCmp);
        vis *= 0.25f;
    }

    // Wave 5.3b (Part D.2a): modulate volumetric sun beams by moving solstice cloud shadows (DX12 only)
    bool hasCloudShadow = false;
#ifdef USE_DX12_BINDLESS
    hasCloudShadow = (dot(vCloudShadowU.xyz, vCloudShadowU.xyz) > 0.0f);
    if (hasCloudShadow)
    {
        float2 cUv = float2(
            dot(worldPos, vCloudShadowU.xyz) + vCloudShadowU.w,
            dot(worldPos, vCloudShadowV.xyz) + vCloudShadowV.w);
        if (all(cUv > 0.0f) && all(cUv < 1.0f))
        {
            float2 edgeDist = abs(cUv - 0.5f) * 2.0f;
            float edgeFade = 1.0f - smoothstep(0.82f, 0.98f, max(edgeDist.x, edgeDist.y));
            float cloudTrans = saturate(g_CloudShadow.SampleLevel(g_SmpLinearClamp, cUv, 0.0f));
            vis *= lerp(1.0f, cloudTrans, edgeFade);
        }
    }
#endif

    if (inCascade || hasCloudShadow)
        g_SunVisOut[id] = vis;
}
