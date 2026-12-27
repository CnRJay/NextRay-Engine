#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 7: Pressure Gradient Subtraction (Velocity Projection)
// Makes the velocity field divergence-free (modulo combustion thermal expansion).
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn    : register(t0);
Texture3D<float>    g_Pressure : register(t1);
RWTexture3D<float4> g_VelOut   : register(u0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   g_VelIn    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float>    g_Pressure = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture3D<float4> g_VelOut   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
#endif

    if (id.y == 0)
    {
        g_VelOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float inv2dx = 0.5f * vInvGridDim.w;

    float pC = g_Pressure.Load(int4(id, 0));
    float pL = (id.x > 0)         ? g_Pressure.Load(int4(id - int3(1, 0, 0), 0)) : 0.0f;
    float pR = (id.x < dim.x - 1) ? g_Pressure.Load(int4(id + int3(1, 0, 0), 0)) : 0.0f;
    float pD = (id.y > 1)         ? g_Pressure.Load(int4(id - int3(0, 1, 0), 0)) : pC;
    float pU = (id.y < dim.y - 1) ? g_Pressure.Load(int4(id + int3(0, 1, 0), 0)) : 0.0f;
    float pB = (id.z > 0)         ? g_Pressure.Load(int4(id - int3(0, 0, 1), 0)) : 0.0f;
    float pF = (id.z < dim.z - 1) ? g_Pressure.Load(int4(id + int3(0, 0, 1), 0)) : 0.0f;

    float3 gradP = float3(pR - pL, pU - pD, pF - pB) * inv2dx;
    float3 vel   = g_VelIn.Load(int4(id, 0)).xyz - gradP;

    // Prevent downward flow into solid floor just above y == 0
    if (id.y == 1 && vel.y < 0.0f)
        vel.y = 0.0f;

    float4 outV = SanitizeFinite4(float4(vel, 0.0f), float4(0.0f, 0.0f, 0.0f, 0.0f));
    float speed = length(outV.xyz);
    if (speed > 12.0f)
        outV.xyz *= (12.0f / speed);

    g_VelOut[id] = outV;
}
