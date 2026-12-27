#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 2: Vorticity (Curl of Velocity Field: omega = curl(u), w = |omega|)
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn   : register(t0);
RWTexture3D<float4> g_CurlOut : register(u0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   g_VelIn   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWTexture3D<float4> g_CurlOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
#endif

    float inv2dx = 0.5f * vInvGridDim.w;

    float3 vL = LoadClamped4(g_VelIn, id - int3(1, 0, 0), dim).xyz;
    float3 vR = LoadClamped4(g_VelIn, id + int3(1, 0, 0), dim).xyz;
    float3 vD = LoadClamped4(g_VelIn, id - int3(0, 1, 0), dim).xyz;
    float3 vU = LoadClamped4(g_VelIn, id + int3(0, 1, 0), dim).xyz;
    float3 vB = LoadClamped4(g_VelIn, id - int3(0, 0, 1), dim).xyz;
    float3 vF = LoadClamped4(g_VelIn, id + int3(0, 0, 1), dim).xyz;

    float3 omega;
    omega.x = (vU.z - vD.z) - (vF.y - vB.y);
    omega.y = (vF.x - vB.x) - (vR.z - vL.z);
    omega.z = (vR.y - vL.y) - (vU.x - vD.x);
    omega *= inv2dx;

    g_CurlOut[id] = SanitizeFinite4(float4(omega, length(omega)), float4(0.0f, 0.0f, 0.0f, 0.0f));
}
