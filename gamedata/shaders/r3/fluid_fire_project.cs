#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 8: Compact MAC Staggered Pressure Gradient Subtraction
// Updates u(i-1/2), v(j-1/2), w(k-1/2) using exact adjacent cell pressure
// difference (pC - pNeighbor) / dx and enforces zero velocity on solid faces.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn    : register(t0);
Texture3D<float>    g_Pressure : register(t1);
Texture3D<float>    g_Solid    : register(t2);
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
    Texture3D<float>    g_Solid    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWTexture3D<float4> g_VelOut   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
#endif

    if (IsSolidCell(g_Solid, id, dim))
    {
        g_VelOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float invDx = vInvGridDim.w;
    float3 vel  = g_VelIn.Load(int4(id, 0)).xyz;
    float  pC   = g_Pressure.Load(int4(id, 0));

    // Left X-face u(i-1/2, j, k)
    if (IsSolidCell(g_Solid, id - int3(1, 0, 0), dim))
    {
        vel.x = 0.0f;
    }
    else
    {
        float pL = (id.x > 0) ? g_Pressure.Load(int4(id - int3(1, 0, 0), 0)) : 0.0f;
        vel.x -= (pC - pL) * invDx;
    }

    // Bottom Y-face v(i, j-1/2, k)
    if (IsSolidCell(g_Solid, id - int3(0, 1, 0), dim))
    {
        vel.y = 0.0f;
    }
    else
    {
        float pD = g_Pressure.Load(int4(id - int3(0, 1, 0), 0));
        vel.y -= (pC - pD) * invDx;
    }

    // Back Z-face w(i, j, k-1/2)
    if (IsSolidCell(g_Solid, id - int3(0, 0, 1), dim))
    {
        vel.z = 0.0f;
    }
    else
    {
        float pB = (id.z > 0) ? g_Pressure.Load(int4(id - int3(0, 0, 1), 0)) : 0.0f;
        vel.z -= (pC - pB) * invDx;
    }

    float4 outV = SanitizeFinite4(float4(vel, 0.0f), float4(0.0f, 0.0f, 0.0f, 0.0f));
    float maxSpeed = max(vExtraParams.w, 8.0f);
    float speed = length(outV.xyz);
    if (speed > maxSpeed)
        outV.xyz *= (maxSpeed / speed);

    g_VelOut[id] = outV;
}
