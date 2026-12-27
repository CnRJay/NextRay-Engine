#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 7: In-Place Red-Black Gauss-Seidel SOR Pressure Solver (MAC + Solids)
// Exact Neumann dp/dn = 0 at solid obstacles (excluded from diagonal divisor!)
// and Dirichlet p = 0 at open atmospheric sides & top.
// Uses R32_FLOAT UAV; each parity pass reads opposite checkerboard neighbors
// and writes only its own parity cells -> 100% race-free.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float>   g_Divergence : register(t0);
Texture3D<float>   g_Solid      : register(t1);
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
    Texture3D<float>   g_Solid      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture3D<float> g_Pressure   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
#endif

    // Solid cells (including y == 0 floor) are excluded from the Poisson system
    if (IsSolidCell(g_Solid, id, dim))
    {
        g_Pressure[id] = 0.0f;
        return;
    }

    float dx2   = vGridDim.w * vGridDim.w;
    float omega = clamp(vPassParams.y, 1.0f, 1.50f);

    float sumP = 0.0f;
    float diag = 0.0f;

    // -X neighbor
    if (x == 0) { diag += 1.0f; } // Open atmospheric Dirichlet p = 0
    else if (!IsSolidCell(g_Solid, int3(x - 1, y, z), dim)) { sumP += g_Pressure[int3(x - 1, y, z)]; diag += 1.0f; }

    // +X neighbor
    if (x == dim.x - 1) { diag += 1.0f; }
    else if (!IsSolidCell(g_Solid, int3(x + 1, y, z), dim)) { sumP += g_Pressure[int3(x + 1, y, z)]; diag += 1.0f; }

    // -Y neighbor (y == 0 is always solid -> Neumann dp/dy = 0, diag += 0)
    if (!IsSolidCell(g_Solid, int3(x, y - 1, z), dim)) { sumP += g_Pressure[int3(x, y - 1, z)]; diag += 1.0f; }

    // +Y neighbor
    if (y == dim.y - 1) { diag += 1.0f; }
    else if (!IsSolidCell(g_Solid, int3(x, y + 1, z), dim)) { sumP += g_Pressure[int3(x, y + 1, z)]; diag += 1.0f; }

    // -Z neighbor
    if (z == 0) { diag += 1.0f; }
    else if (!IsSolidCell(g_Solid, int3(x, y, z - 1), dim)) { sumP += g_Pressure[int3(x, y, z - 1)]; diag += 1.0f; }

    // +Z neighbor
    if (z == dim.z - 1) { diag += 1.0f; }
    else if (!IsSolidCell(g_Solid, int3(x, y, z + 1), dim)) { sumP += g_Pressure[int3(x, y, z + 1)]; diag += 1.0f; }

    if (diag < 0.5f)
    {
        g_Pressure[id] = 0.0f;
        return;
    }

    float pC  = SanitizeFinite1(g_Pressure[id], 0.0f);
    float rhs = g_Divergence.Load(int4(id, 0));
    float pGS = (sumP - rhs * dx2) / diag;

    float pNew = SanitizeFinite1(lerp(pC, pGS, omega), 0.0f);
    g_Pressure[id] = clamp(pNew, -250.0f, 250.0f);
}
