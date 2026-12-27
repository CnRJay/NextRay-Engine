#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 4c: MacCormack 2nd-Order Error Correction + Extrema Clamping
// (Selle et al. 2008) — Unconditionally stable, low-dissipation advection
// preserving crisp billowing tongues of flame and curling smoke plumes.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn      : register(t0);
Texture3D<float4>   g_PhiN       : register(t1);
Texture3D<float4>   g_PhiHat     : register(t2);
Texture3D<float4>   g_PhiHat2    : register(t3);

RWTexture3D<float4> g_FieldOut   : register(u0);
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
    Texture3D<float4>   g_PhiN     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture3D<float4>   g_PhiHat   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    Texture3D<float4>   g_PhiHat2  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    RWTexture3D<float4> g_FieldOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
#endif

    float dt         = vSimParams.x;
    bool  isVelocity = (vPassParams.y > 0.5f);
    float4 fallback  = isVelocity ? float4(0.0f, 0.0f, 0.0f, 0.0f) : float4(0.0f, 0.0f, 1.0f, 0.0f);

    float4 phiN   = SanitizeFinite4(g_PhiN.Load(int4(id, 0)), fallback);
    float4 phiHat = SanitizeFinite4(g_PhiHat.Load(int4(id, 0)), fallback);

    if (id.y == 0)
    {
        g_FieldOut[id] = isVelocity ? float4(0.0f, 0.0f, 0.0f, 0.0f) : phiN;
        return;
    }

    float3 vel = g_VelIn.Load(int4(id, 0)).xyz;
    float3 srcCell = (float3(id) + 0.5f) - vel * dt * vInvGridDim.w;

    // Use 1st-order semi-Lagrangian fallback near outer 1-voxel shell or out-of-domain backtrace
    bool safeInterior = (srcCell.x >= 1.0f && srcCell.x <= float(dim.x) - 2.0f &&
                         srcCell.y >= 1.0f && srcCell.y <= float(dim.y) - 2.0f &&
                         srcCell.z >= 1.0f && srcCell.z <= float(dim.z) - 2.0f);

    float4 result = phiHat;
    if (safeInterior)
    {
        float4 phiHat2 = SanitizeFinite4(g_PhiHat2.Load(int4(id, 0)), phiHat);
        float4 phiMC   = phiHat + 0.5f * (phiN - phiHat2);

        // Compute component-wise min/max of the 8 surrounding texels at the departure point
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

    result = SanitizeFinite4(result, fallback);

    if (isVelocity)
    {
        // Keep local thermal expansion source intact for divergence pass
        result.w = phiN.w;
        float speed = length(result.xyz);
        if (speed > 12.0f)
            result.xyz *= (12.0f / speed);
    }
    else
    {
        // Enforce physical bounds: T >= 0, fuel >= 0, O2 in [0, 1], soot >= 0
        result.x = clamp(result.x, 0.0f, 2.75f);
        result.y = clamp(result.y, 0.0f, 2.50f);
        result.z = saturate(result.z);
        result.w = clamp(result.w, 0.0f, 3.00f);
    }

    g_FieldOut[id] = result;
}
