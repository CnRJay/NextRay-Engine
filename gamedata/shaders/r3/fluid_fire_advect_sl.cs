#include "fluid_fire_common.hlsli"

// ============================================================================
// Pass 4a / 4b: Semi-Lagrangian Advection (MAC Velocity & Cell-Centered Scalars)
// Supports forward (dir = +1) & backward (dir = -1) steps for MacCormack,
// with solid obstacle backtrace clamping so fire/smoke never leaks through walls.
// ============================================================================

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   g_VelIn    : register(t0);
Texture3D<float4>   g_FieldIn  : register(t1);
Texture3D<float>    g_Solid    : register(t2);
RWTexture3D<float4> g_FieldOut : register(u0);

SamplerState g_SmpLinear : register(s0);
#endif

// Sample MAC velocity at arbitrary physical grid coordinate P = (px, py, pz) in [0..W, 0..H, 0..D]
// Texel (i,j,k) stores u at (i, j+0.5, k+0.5), v at (i+0.5, j, k+0.5), w at (i+0.5, j+0.5, k).
float3 SampleMACVelocityAtGridPos(Texture3D<float4> velTex, SamplerState smp, float3 pGrid, float3 invDim)
{
    float3 uvMin = 0.5f * invDim;
    float3 uvMax = float3(1.0f, 1.0f, 1.0f) - 0.5f * invDim;

    float3 uvwU = clamp((pGrid + float3(0.5f, 0.0f, 0.0f)) * invDim, uvMin, uvMax);
    float3 uvwV = clamp((pGrid + float3(0.0f, 0.5f, 0.0f)) * invDim, uvMin, uvMax);
    float3 uvwW = clamp((pGrid + float3(0.0f, 0.0f, 0.5f)) * invDim, uvMin, uvMax);

    float u = velTex.SampleLevel(smp, uvwU, 0.0f).x;
    float v = velTex.SampleLevel(smp, uvwV, 0.0f).y;
    float w = velTex.SampleLevel(smp, uvwW, 0.0f).z;
    return float3(u, v, w);
}

[numthreads(8, 8, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    int3 dim = int3(vGridDim.xyz);
    int3 id  = int3(dtid);
    if (any(id >= dim))
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   g_VelIn     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float4>   g_FieldIn   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture3D<float>    g_Solid     = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    RWTexture3D<float4> g_FieldOut  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    SamplerState        g_SmpLinear = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
#endif

    float dt         = vSimParams.x;
    float dir        = vPassParams.x; // +1.0 for forward backtrace, -1.0 for reverse trace
    bool  isVelocity = (vPassParams.y > 0.5f);
    float3 invDim    = vInvGridDim.xyz;
    float  invDx     = vInvGridDim.w;

    bool solidC = IsSolidCell(g_Solid, id, dim);
    if (solidC)
    {
        g_FieldOut[id] = isVelocity ? float4(0.0f, 0.0f, 0.0f, 0.0f) : float4(0.0f, 0.0f, 1.0f, 0.0f);
        return;
    }

    float3 uvMin = 0.5f * invDim;
    float3 uvMax = float3(1.0f, 1.0f, 1.0f) - 0.5f * invDim;

    if (!isVelocity)
    {
        // Cell-centered scalar advection (T, fuel, O2, soot) using RK2 midpoint backtrace
        float3 p0   = float3(id) + 0.5f;
        float3 vel0 = SampleCellVelocityMAC(g_VelIn, id, dim);
        float3 pMid = p0 - 0.5f * dir * vel0 * dt * invDx;
        float3 vMid = SampleMACVelocityAtGridPos(g_VelIn, g_SmpLinear, pMid, invDim);
        float3 srcCell = p0 - dir * vMid * dt * invDx;
        float3 srcUvw  = srcCell * invDim;

        bool outOpenAir = (srcUvw.x < 0.0f || srcUvw.x > 1.0f ||
                           srcUvw.z < 0.0f || srcUvw.z > 1.0f ||
                           srcUvw.y > 1.0f);
        if (outOpenAir)
        {
            g_FieldOut[id] = float4(0.0f, 0.0f, 1.0f, 0.0f);
            return;
        }

        // Prevent scalars from being pulled through solid walls/obstacles
        int3 srcIdx = int3(floor(srcCell));
        if (IsSolidCell(g_Solid, srcIdx, dim))
        {
            float3 midCell = 0.5f * (p0 + srcCell);
            srcCell = IsSolidCell(g_Solid, int3(floor(midCell)), dim) ? p0 : midCell;
            srcUvw  = srcCell * invDim;
        }

        float4 sampled = g_FieldIn.SampleLevel(g_SmpLinear, clamp(srcUvw, uvMin, uvMax), 0.0f);
        g_FieldOut[id] = SanitizeFinite4(sampled, float4(0.0f, 0.0f, 1.0f, 0.0f));
        return;
    }

    // Staggered MAC face velocity advection: advect u(i-1/2), v(j-1/2), w(k-1/2) from their true face centers
    bool solidL = IsSolidCell(g_Solid, id - int3(1, 0, 0), dim);
    bool solidD = IsSolidCell(g_Solid, id - int3(0, 1, 0), dim);
    bool solidB = IsSolidCell(g_Solid, id - int3(0, 0, 1), dim);

    float3 outVel = float3(0.0f, 0.0f, 0.0f);

    if (!solidL)
    {
        float3 pU = float3(float(id.x), float(id.y) + 0.5f, float(id.z) + 0.5f);
        float3 vU = SampleMACVelocityAtGridPos(g_VelIn, g_SmpLinear, pU, invDim);
        float3 srcU = pU - dir * vU * dt * invDx;
        float3 uvwU = clamp((srcU + float3(0.5f, 0.0f, 0.0f)) * invDim, uvMin, uvMax);
        outVel.x = g_FieldIn.SampleLevel(g_SmpLinear, uvwU, 0.0f).x;
    }
    if (!solidD)
    {
        float3 pV = float3(float(id.x) + 0.5f, float(id.y), float(id.z) + 0.5f);
        float3 vV = SampleMACVelocityAtGridPos(g_VelIn, g_SmpLinear, pV, invDim);
        float3 srcV = pV - dir * vV * dt * invDx;
        float3 uvwV = clamp((srcV + float3(0.0f, 0.5f, 0.0f)) * invDim, uvMin, uvMax);
        outVel.y = g_FieldIn.SampleLevel(g_SmpLinear, uvwV, 0.0f).y;
    }
    if (!solidB)
    {
        float3 pW = float3(float(id.x) + 0.5f, float(id.y) + 0.5f, float(id.z));
        float3 vW = SampleMACVelocityAtGridPos(g_VelIn, g_SmpLinear, pW, invDim);
        float3 srcW = pW - dir * vW * dt * invDx;
        float3 uvwW = clamp((srcW + float3(0.0f, 0.0f, 0.5f)) * invDim, uvMin, uvMax);
        outVel.z = g_FieldIn.SampleLevel(g_SmpLinear, uvwW, 0.0f).z;
    }

    g_FieldOut[id] = SanitizeFinite4(float4(outVel, 0.0f), float4(0.0f, 0.0f, 0.0f, 0.0f));
}
