#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 6: In-Place Red-Black Gauss-Seidel Pressure Solver (with SOR)
// Uses RWTexture3D<float> (R32_FLOAT — universally guaranteed typed UAV load+store
// on both DX11 FL11.0 and DX12 Tier 1+).
// Dispatched with ceil(W/2) threads along X; each parity pass only reads opposite
// checkerboard neighbors and writes its own parity cells -> 100% race-free.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float>   g_Divergence : register(t0);
RWTexture3D<float> g_Pressure   : register(u0);
#endif

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int parity = int(vPassParams.x + 0.5f) & 1;

    int y = int(dtid.y);
    int z = int(dtid.z);
    int x = int(dtid.x) * 2 + ((y + z + parity) & 1);

    int3 id = int3(x, y, z);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float>   g_Divergence = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWTexture3D<float> g_Pressure   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
#endif

    // Solid bottom floor (y == 0): Neumann dp/dy = 0 -> copy opposite-parity neighbor above
    if (y == 0)
    {
        g_Pressure[id] = SanitizeFinite1(g_Pressure[int3(x, 1, z)], 0.0f);
        return;
    }

    float dx2   = vGridDim.w * vGridDim.w;
    float omega = clamp(vPassParams.y, 1.0f, 1.45f);

    // Open atmospheric sides & top -> Dirichlet p = 0 outside domain
    // Solid floor (y == 0) -> Neumann dp/dy = 0
    float pC = SanitizeFinite1(g_Pressure[id], 0.0f);
    float pL = (x > 0)         ? g_Pressure[int3(x - 1, y, z)] : 0.0f;
    float pR = (x < dim.x - 1) ? g_Pressure[int3(x + 1, y, z)] : 0.0f;
    float pD = (y > 1)         ? g_Pressure[int3(x, y - 1, z)] : pC;
    float pU = (y < dim.y - 1) ? g_Pressure[int3(x, y + 1, z)] : 0.0f;
    float pB = (z > 0)         ? g_Pressure[int3(x, y, z - 1)] : 0.0f;
    float pF = (z < dim.z - 1) ? g_Pressure[int3(x, y, z + 1)] : 0.0f;

    float rhs = g_Divergence.Load(int4(id, 0));
    float pGS = ((pL + pR + pD + pU + pB + pF) - rhs * dx2) * (1.0f / 6.0f);

    float pNew = SanitizeFinite1(lerp(pC, pGS, omega), 0.0f);
    g_Pressure[id] = clamp(pNew, -250.0f, 250.0f);
}
