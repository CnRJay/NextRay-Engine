#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 6: Compact MAC Staggered Divergence minus Zero-Lag Thermal Expansion
// div(u) = ((u_{i+1/2} - u_{i-1/2}) + (v_{j+1/2} - v_{j-1/2}) + (w_{k+1/2} - w_{k-1/2})) / dx
// Algebraically paired 1:1 with the compact 7-point Laplacian in pressure_rb.cs
// and face gradient in project.cs (zero checkerboard null-space!).
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>  g_VelIn         : register(t0);
Texture3D<float>   g_Solid         : register(t1);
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
    Texture3D<float>   g_Solid         = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture3D<float> g_DivergenceOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
#endif

    if (IsSolidCell(g_Solid, id, dim))
    {
        g_DivergenceOut[id] = 0.0f;
        return;
    }

    float invDx = vInvGridDim.w;
    float4 vC = g_VelIn.Load(int4(id, 0));

    // Solid faces have u_normal = 0; open domain exit faces extrapolate smoothly
    float uL = IsSolidCell(g_Solid, id - int3(1, 0, 0), dim) ? 0.0f : vC.x;
    float uR = IsSolidCell(g_Solid, id + int3(1, 0, 0), dim) ? 0.0f :
               ((id.x + 1 < dim.x) ? g_VelIn.Load(int4(id + int3(1, 0, 0), 0)).x : vC.x);

    float vD = IsSolidCell(g_Solid, id - int3(0, 1, 0), dim) ? 0.0f : vC.y;
    float vU = IsSolidCell(g_Solid, id + int3(0, 1, 0), dim) ? 0.0f :
               ((id.y + 1 < dim.y) ? g_VelIn.Load(int4(id + int3(0, 1, 0), 0)).y : vC.y);

    float wB = IsSolidCell(g_Solid, id - int3(0, 0, 1), dim) ? 0.0f : vC.z;
    float wF = IsSolidCell(g_Solid, id + int3(0, 0, 1), dim) ? 0.0f :
               ((id.z + 1 < dim.z) ? g_VelIn.Load(int4(id + int3(0, 0, 1), 0)).z : vC.z);

    float div = ((uR - uL) + (vU - vD) + (wF - wB)) * invDx;

    // Subtract zero-lag post-advection combustion thermal expansion rate packed in vC.w
    float thermalExpansion = vC.w;
    g_DivergenceOut[id] = SanitizeFinite1(div - thermalExpansion, 0.0f);
}
