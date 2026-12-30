#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 3: Vorticity Confinement (Fedkiw et al. 2001, MAC Staggered + Solids)
// Re-injects sub-grid swirling eddies dissipated by numerical viscosity so
// flames curl, neck, pinch off, and roll Kelvin-Helmholtz billows naturally.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn  : register(t0);
Texture3D<float4>   g_CurlIn : register(t1);
Texture3D<float>    g_Solid  : register(t2);
RWTexture3D<float4> g_VelOut : register(u0);
#endif

float3 ComputeConfinementAccel(Texture3D<float4> curlTex, Texture3D<float> solidTex, int3 c, int3 dim)
{
    if (IsSolidCell(solidTex, c, dim) || c.x <= 0 || c.y <= 1 || c.z <= 0 ||
        c.x >= dim.x - 1 || c.y >= dim.y - 1 || c.z >= dim.z - 1)
        return float3(0.0f, 0.0f, 0.0f);

    float4 curlC = curlTex.Load(int4(c, 0));
    float wL = LoadClamped4(curlTex, c - int3(1, 0, 0), dim).w;
    float wR = LoadClamped4(curlTex, c + int3(1, 0, 0), dim).w;
    float wD = LoadClamped4(curlTex, c - int3(0, 1, 0), dim).w;
    float wU = LoadClamped4(curlTex, c + int3(0, 1, 0), dim).w;
    float wB = LoadClamped4(curlTex, c - int3(0, 0, 1), dim).w;
    float wF = LoadClamped4(curlTex, c + int3(0, 0, 1), dim).w;

    float3 eta = float3(wR - wL, wU - wD, wF - wB) * (0.5f * vInvGridDim.w);
    float etaLen = length(eta);
    float3 N = (etaLen > 1e-5f) ? (eta / etaLen) : float3(0.0f, 0.0f, 0.0f);

    float3 uvw = (float3(c) + 0.5f) * vInvGridDim.xyz;
    float edgeFade = smoothstep(0.04f, 0.14f, min(min(uvw.x, 1.0f - uvw.x), min(uvw.z, 1.0f - uvw.z)))
                   * smoothstep(0.02f, 0.10f, uvw.y)
                   * smoothstep(0.04f, 0.14f, 1.0f - uvw.y);

    // Barrel flames hold together in larger tongues
    bool isBarrel = ((uint(vPassParams.z + 0.5f) & FLUID_FLAG_BARREL) != 0u);
    float3 fConf = vSimParams.z * (isBarrel ? 1.12f : 1.39f) * vGridDim.w * cross(N, curlC.xyz) * edgeFade;
    float fLen = length(fConf);
    if (fLen > 35.0f)
        fConf *= (35.0f / fLen);
    return fConf;
}

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   g_VelIn  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float4>   g_CurlIn = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture3D<float>    g_Solid  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWTexture3D<float4> g_VelOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
#endif

    float4 velData = SanitizeFinite4(g_VelIn.Load(int4(id, 0)), float4(0.0f, 0.0f, 0.0f, 0.0f));

    bool solidC = IsSolidCell(g_Solid, id, dim);
    if (solidC)
    {
        g_VelOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    bool solidL = IsSolidCell(g_Solid, id - int3(1, 0, 0), dim);
    bool solidD = IsSolidCell(g_Solid, id - int3(0, 1, 0), dim);
    bool solidB = IsSolidCell(g_Solid, id - int3(0, 0, 1), dim);

    float dt = vSimParams.x;
    float3 fC = ComputeConfinementAccel(g_CurlIn, g_Solid, id, dim);
    float3 fL = solidL ? float3(0.0f, 0.0f, 0.0f) : ComputeConfinementAccel(g_CurlIn, g_Solid, id - int3(1, 0, 0), dim);
    float3 fD = solidD ? float3(0.0f, 0.0f, 0.0f) : ComputeConfinementAccel(g_CurlIn, g_Solid, id - int3(0, 1, 0), dim);
    float3 fB = solidB ? float3(0.0f, 0.0f, 0.0f) : ComputeConfinementAccel(g_CurlIn, g_Solid, id - int3(0, 0, 1), dim);

    // Average cell-centered confinement acceleration onto the 3 MAC faces owned by cell id
    velData.x = solidL ? 0.0f : (velData.x + 0.5f * (fC.x + fL.x) * dt);
    velData.y = solidD ? 0.0f : (velData.y + 0.5f * (fC.y + fD.y) * dt);
    velData.z = solidB ? 0.0f : (velData.z + 0.5f * (fC.z + fB.z) * dt);

    g_VelOut[id] = SanitizeFinite4(velData, float4(0.0f, 0.0f, 0.0f, 0.0f));
}
