#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 4c: MacCormack 2nd-Order Error Correction + Extrema Clamping
// (Selle et al. 2008) — Checks BOTH forward and reverse trace bounds and
// falls back cleanly to 1st-order SL near domain walls or solid obstacles.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn    : register(t0);
Texture3D<float4>   g_PhiN     : register(t1);
Texture3D<float4>   g_PhiHat   : register(t2);
Texture3D<float4>   g_PhiHat2  : register(t3);
Texture3D<float>    g_Solid    : register(t4);

RWTexture3D<float4> g_FieldOut : register(u0);
#endif

bool IsSafeMacCormackPoint(float3 p, float3 dimF)
{
    return (p.x >= 1.5f && p.x <= dimF.x - 2.5f &&
            p.y >= 1.5f && p.y <= dimF.y - 2.5f &&
            p.z >= 1.5f && p.z <= dimF.z - 2.5f);
}

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   g_VelIn    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float4>   g_PhiN     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture3D<float4>   g_PhiHat   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    Texture3D<float4>   g_PhiHat2  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    Texture3D<float>    g_Solid    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    RWTexture3D<float4> g_FieldOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
#endif

    float dt         = vSimParams.x;
    bool  isVelocity = (vPassParams.y > 0.5f);
    float4 fallback  = isVelocity ? float4(0.0f, 0.0f, 0.0f, 0.0f) : float4(0.0f, 0.0f, 1.0f, 0.0f);

    if (IsSolidCell(g_Solid, id, dim))
    {
        g_FieldOut[id] = fallback;
        return;
    }

    float4 phiN   = SanitizeFinite4(g_PhiN.Load(int4(id, 0)), fallback);
    float4 phiHat = SanitizeFinite4(g_PhiHat.Load(int4(id, 0)), fallback);

    float3 vel     = SampleCellVelocityMAC(g_VelIn, id, dim);
    float3 p0      = float3(id) + 0.5f;
    float3 disp    = vel * dt * vInvGridDim.w;
    float3 srcCell = p0 - disp;
    float3 revCell = p0 + disp;
    float3 dimF    = float3(dim);

    // Require BOTH forward and reverse traces to remain safely inside fluid interior
    bool safeInterior = IsSafeMacCormackPoint(srcCell, dimF) && IsSafeMacCormackPoint(revCell, dimF);

    if (safeInterior)
    {
        // Fall back to 1st-order SL if current cell or departure stencil touches any solid obstacle
        int3 baseIdx = int3(floor(srcCell - 0.5f));
        bool nearSolid =
            IsSolidCell(g_Solid, id - int3(1, 0, 0), dim) || IsSolidCell(g_Solid, id + int3(1, 0, 0), dim) ||
            IsSolidCell(g_Solid, id - int3(0, 1, 0), dim) || IsSolidCell(g_Solid, id + int3(0, 1, 0), dim) ||
            IsSolidCell(g_Solid, id - int3(0, 0, 1), dim) || IsSolidCell(g_Solid, id + int3(0, 0, 1), dim) ||
            IsSolidCell(g_Solid, baseIdx + int3(0, 0, 0), dim) || IsSolidCell(g_Solid, baseIdx + int3(1, 0, 0), dim) ||
            IsSolidCell(g_Solid, baseIdx + int3(0, 1, 0), dim) || IsSolidCell(g_Solid, baseIdx + int3(1, 1, 0), dim) ||
            IsSolidCell(g_Solid, baseIdx + int3(0, 0, 1), dim) || IsSolidCell(g_Solid, baseIdx + int3(1, 0, 1), dim) ||
            IsSolidCell(g_Solid, baseIdx + int3(0, 1, 1), dim) || IsSolidCell(g_Solid, baseIdx + int3(1, 1, 1), dim);

        if (nearSolid)
            safeInterior = false;
    }

    float4 result = phiHat;
    if (safeInterior)
    {
        float4 phiHat2 = SanitizeFinite4(g_PhiHat2.Load(int4(id, 0)), phiHat);
        float4 phiMC   = phiHat + 0.5f * (phiN - phiHat2);

        if (!isVelocity)
        {
            int3 baseIdx = int3(floor(srcCell - 0.5f));
            float4 n000 = LoadClamped4(g_PhiN, baseIdx + int3(0, 0, 0), dim);
            float4 n100 = LoadClamped4(g_PhiN, baseIdx + int3(1, 0, 0), dim);
            float4 n010 = LoadClamped4(g_PhiN, baseIdx + int3(0, 1, 0), dim);
            float4 n110 = LoadClamped4(g_PhiN, baseIdx + int3(1, 1, 0), dim);
            float4 n001 = LoadClamped4(g_PhiN, baseIdx + int3(0, 0, 1), dim);
            float4 n101 = LoadClamped4(g_PhiN, baseIdx + int3(1, 0, 1), dim);
            float4 n011 = LoadClamped4(g_PhiN, baseIdx + int3(0, 1, 1), dim);
            float4 n111 = LoadClamped4(g_PhiN, baseIdx + int3(1, 1, 1), dim);

            float4 minVal = min(min(min(n000, n100), min(n010, n110)),
                                min(min(n001, n101), min(n011, n111)));
            float4 maxVal = max(max(max(n000, n100), max(n010, n110)),
                                max(max(n001, n101), max(n011, n111)));
            result = clamp(phiMC, minVal, maxVal);
        }
        else
        {
            // Component-wise 8-neighbor clamp around each MAC face's staggered departure point
            int3 bU = int3(floor(srcCell - float3(0.0f, 0.5f, 0.5f)));
            int3 bV = int3(floor(srcCell - float3(0.5f, 0.0f, 0.5f)));
            int3 bW = int3(floor(srcCell - float3(0.5f, 0.5f, 0.0f)));

            float uMin = 1e6f, uMax = -1e6f;
            float vMin = 1e6f, vMax = -1e6f;
            float wMin = 1e6f, wMax = -1e6f;
            [unroll]
            for (int dz = 0; dz <= 1; ++dz)
            [unroll]
            for (int dy = 0; dy <= 1; ++dy)
            [unroll]
            for (int dx = 0; dx <= 1; ++dx)
            {
                int3 off = int3(dx, dy, dz);
                float uS = LoadClamped4(g_PhiN, bU + off, dim).x;
                float vS = LoadClamped4(g_PhiN, bV + off, dim).y;
                float wS = LoadClamped4(g_PhiN, bW + off, dim).z;
                uMin = min(uMin, uS); uMax = max(uMax, uS);
                vMin = min(vMin, vS); vMax = max(vMax, vS);
                wMin = min(wMin, wS); wMax = max(wMax, wS);
            }
            result.x = clamp(phiMC.x, uMin, uMax);
            result.y = clamp(phiMC.y, vMin, vMax);
            result.z = clamp(phiMC.z, wMin, wMax);
            result.w = 0.0f;
        }
    }

    result = SanitizeFinite4(result, fallback);

    if (isVelocity)
    {
        if (IsSolidCell(g_Solid, id - int3(1, 0, 0), dim)) result.x = 0.0f;
        if (IsSolidCell(g_Solid, id - int3(0, 1, 0), dim)) result.y = 0.0f;
        if (IsSolidCell(g_Solid, id - int3(0, 0, 1), dim)) result.z = 0.0f;
        result.w = 0.0f;
        float maxSpeed = max(vExtraParams.w, 8.0f);
        float speed = length(result.xyz);
        if (speed > maxSpeed)
            result.xyz *= (maxSpeed / speed);
    }
    else
    {
        // Enforce physical bounds: T >= 0, fuel >= 0, O2 in [0, 1], soot >= 0
        result.x = clamp(result.x, 0.0f, 2.75f);
        result.y = clamp(result.y, 0.0f, 2.80f);
        result.z = saturate(result.z);
        result.w = clamp(result.w, 0.0f, 3.00f);
    }

    g_FieldOut[id] = result;
}
