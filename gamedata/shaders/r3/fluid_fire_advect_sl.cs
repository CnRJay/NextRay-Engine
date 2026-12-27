#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 4a / 4b: Semi-Lagrangian Advection (Forward & Backward for MacCormack)
// Supports both Velocity (isVelocity = 1) and Scalars (isVelocity = 0).
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn    : register(t0);
Texture3D<float4>   g_FieldIn  : register(t1);
RWTexture3D<float4> g_FieldOut : register(u0);

SamplerState g_SmpLinear : register(s0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   g_VelIn     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float4>   g_FieldIn   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture3D<float4> g_FieldOut  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    SamplerState        g_SmpLinear = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
#endif

    float dt         = vSimParams.x;
    float dir        = vPassParams.x; // +1.0 for forward (backtrace), -1.0 for backward (forwardtrace)
    bool  isVelocity = (vPassParams.y > 0.5f);

    if (id.y == 0)
    {
        g_FieldOut[id] = isVelocity ? float4(0.0f, 0.0f, 0.0f, 0.0f) : g_FieldIn.Load(int4(id, 0));
        return;
    }

    float3 vel = g_VelIn.Load(int4(id, 0)).xyz;
    float3 cellCenter = float3(id) + 0.5f;
    float3 srcCell = cellCenter - dir * vel * dt * vInvGridDim.w;
    float3 srcUvw  = srcCell * vInvGridDim.xyz;

    // Floor reflection clamp for Y < 0; open-air inflow on sides & top
    bool outOpenAir = (srcUvw.x < 0.0f || srcUvw.x > 1.0f ||
                       srcUvw.z < 0.0f || srcUvw.z > 1.0f ||
                       srcUvw.y > 1.0f);

    if (outOpenAir && !isVelocity)
    {
        // Fresh ambient air enters from outside the open sides/top: T=0, fuel=0, O2=1, soot=0
        g_FieldOut[id] = float4(0.0f, 0.0f, 1.0f, 0.0f);
        return;
    }

    float3 clampedUvw = clamp(srcUvw, float3(0.5f, 0.5f, 0.5f) * vInvGridDim.xyz,
                                      float3(1.0f, 1.0f, 1.0f) - float3(0.5f, 0.5f, 0.5f) * vInvGridDim.xyz);
    float4 sampled = g_FieldIn.SampleLevel(g_SmpLinear, clampedUvw, 0.0f);

    if (isVelocity)
    {
        // Preserve cell's thermal expansion rate in .w
        sampled.w = g_FieldIn.Load(int4(id, 0)).w;
    }

    g_FieldOut[id] = SanitizeFinite4(sampled, isVelocity ? float4(0.0f, 0.0f, 0.0f, 0.0f) : float4(0.0f, 0.0f, 1.0f, 0.0f));
}
