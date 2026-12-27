#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 5: Velocity Divergence minus Combustion Thermal Expansion Source
// Computes rhs = div(u) - thermalExpansion for Poisson pressure projection.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>  g_VelIn         : register(t0);
RWTexture3D<float> g_DivergenceOut : register(u0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>  g_VelIn         = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWTexture3D<float> g_DivergenceOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
#endif

    if (id.y == 0)
    {
        g_DivergenceOut[id] = 0.0f;
        return;
    }

    float inv2dx = 0.5f * vInvGridDim.w;

    float4 vC = g_VelIn.Load(int4(id, 0));
    float  vL = LoadClamped4(g_VelIn, id - int3(1, 0, 0), dim).x;
    float  vR = LoadClamped4(g_VelIn, id + int3(1, 0, 0), dim).x;
    float  vD = (id.y > 1) ? LoadClamped4(g_VelIn, id - int3(0, 1, 0), dim).y : 0.0f; // Solid ground v=0
    float  vU = LoadClamped4(g_VelIn, id + int3(0, 1, 0), dim).y;
    float  vB = LoadClamped4(g_VelIn, id - int3(0, 0, 1), dim).z;
    float  vF = LoadClamped4(g_VelIn, id + int3(0, 0, 1), dim).z;

    float div = ((vR - vL) + (vU - vD) + (vF - vB)) * inv2dx;

    // Subtract thermal expansion rate packed into vC.w during Pass 1
    // (positive expansion -> negative rhs -> positive pressure -> outward radial expansion!)
    float thermalExpansion = vC.w;
    g_DivergenceOut[id] = SanitizeFinite1(div - thermalExpansion, 0.0f);
}
