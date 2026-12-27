#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 3: Vorticity Confinement (Fedkiw et al. 2001)
// Re-injects sub-grid swirling eddies dissipated by numerical viscosity so
// flames curl, billow, and lick naturally without artificial noise.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn  : register(t0);
Texture3D<float4>   g_CurlIn : register(t1);
RWTexture3D<float4> g_VelOut : register(u0);
#endif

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
    RWTexture3D<float4> g_VelOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
#endif

    float4 velData = SanitizeFinite4(g_VelIn.Load(int4(id, 0)), float4(0.0f, 0.0f, 0.0f, 0.0f));

    // Skip solid floor & outermost 1-voxel shell to prevent boundary ringing
    if (id.y <= 1 || id.x == 0 || id.z == 0 || id.x >= dim.x - 1 || id.y >= dim.y - 1 || id.z >= dim.z - 1)
    {
        g_VelOut[id] = velData;
        return;
    }

    float dx = vGridDim.w;
    float dt = vSimParams.x;
    float epsConf = vSimParams.z;

    float4 curlC = g_CurlIn.Load(int4(id, 0));
    float wL = LoadClamped4(g_CurlIn, id - int3(1, 0, 0), dim).w;
    float wR = LoadClamped4(g_CurlIn, id + int3(1, 0, 0), dim).w;
    float wD = LoadClamped4(g_CurlIn, id - int3(0, 1, 0), dim).w;
    float wU = LoadClamped4(g_CurlIn, id + int3(0, 1, 0), dim).w;
    float wB = LoadClamped4(g_CurlIn, id - int3(0, 0, 1), dim).w;
    float wF = LoadClamped4(g_CurlIn, id + int3(0, 0, 1), dim).w;

    float3 eta = float3(wR - wL, wU - wD, wF - wB) * (0.5f * vInvGridDim.w);
    float etaLen = length(eta);
    float3 N = (etaLen > 1e-5f) ? (eta / etaLen) : float3(0.0f, 0.0f, 0.0f);

    // Taper confinement gently near domain edges so turbulence stays focused on the plume
    float3 uvw = (float3(id) + 0.5f) * vInvGridDim.xyz;
    float edgeFade = smoothstep(0.04f, 0.14f, min(min(uvw.x, 1.0f - uvw.x), min(uvw.z, 1.0f - uvw.z)))
                   * smoothstep(0.02f, 0.10f, uvw.y)
                   * smoothstep(0.04f, 0.14f, 1.0f - uvw.y);

    float3 fConf = epsConf * dx * cross(N, curlC.xyz) * edgeFade;
    // Clamp per-step impulse to guarantee unconditional stability
    float fLen = length(fConf);
    if (fLen > 35.0f)
        fConf *= (35.0f / fLen);

    velData.xyz += fConf * dt;
    g_VelOut[id] = SanitizeFinite4(velData, float4(0.0f, 0.0f, 0.0f, 0.0f));
}
