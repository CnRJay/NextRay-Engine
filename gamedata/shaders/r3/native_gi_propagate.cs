#include "native_gi_common.hlsli"

// Pass 2: Anisotropic 6-neighbor 3D Radiance Propagation (Multi-Bounce Diffusion).
// Propagates bounced light cleanly through open air and doorways while blocking light
// transmission across opposing-normal solid walls (prevents bunker/room light leaks).

#ifndef USE_DX12_BINDLESS
Texture3D<float4>   tRadIn   : register(t0);
Texture3D<float4>   tNormIn  : register(t1);
RWTexture3D<float4> uRadOut  : register(u0);
#endif

static const int3 kDirs[6] = {
    int3( 1,  0,  0),
    int3(-1,  0,  0),
    int3( 0,  1,  0),
    int3( 0, -1,  0),
    int3( 0,  0,  1),
    int3( 0,  0, -1)
};

[numthreads(4, 4, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= WGI_GRID_XZ || id.y >= WGI_GRID_Y || id.z >= WGI_GRID_XZ)
        return;

#ifdef USE_DX12_BINDLESS
    Texture3D<float4>   tRadIn  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture3D<float4>   tNormIn = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture3D<float4> uRadOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
#endif

    hfloat4 centerRad = hfloat4(clamp(tRadIn.Load(int4(id, 0)), 0.0f, 6.0f));
    hfloat4 centerNrm = hfloat4(tNormIn.Load(int4(id, 0)));
    bool isSolid = (centerRad.a > hfloat(0.12));
    hfloat3 cN = centerNrm.xyz;
    hfloat cNLenSq = dot(cN, cN);
    bool hasCN = isSolid && (cNLenSq > hfloat(0.04));
    if (hasCN)
        cN *= rsqrt(cNLenSq);

    uint3 mask = uint3(WGI_GRID_XZ - 1u, WGI_GRID_Y - 1u, WGI_GRID_XZ - 1u);
    hfloat3 gatherSum = hfloat3(0.0, 0.0, 0.0);
    hfloat weightSum = hfloat(0.0);

    [unroll]
    for (int d = 0; d < 6; ++d)
    {
        uint3 nid = (id + uint3(kDirs[d] + int3(WGI_GRID_XZ, WGI_GRID_Y, WGI_GRID_XZ))) & mask;
        hfloat4 nRad = hfloat4(clamp(tRadIn.Load(int4(nid, 0)), 0.0f, 6.0f));
        hfloat4 nNrm = hfloat4(tNormIn.Load(int4(nid, 0)));

        hfloat3 dirToNeighbor = hfloat3(kDirs[d]);
        hfloat w = hfloat(1.0);

        // If center is a solid surface, only gather from the front hemisphere of centerN (no rear-wall bleed)
        if (hasCN)
        {
            hfloat front = dot(cN, dirToNeighbor);
            if (front <= hfloat(0.0))
                continue;
            w *= saturate(front);
        }

        // If neighbor is a solid surface facing AWAY from center, block transmission through that wall!
        if (nRad.a > hfloat(0.20))
        {
            hfloat nLenSq = dot(nNrm.xyz, nNrm.xyz);
            if (nLenSq > hfloat(0.04))
            {
                hfloat3 nN = nNrm.xyz * rsqrt(nLenSq);
                hfloat facing = dot(nN, -dirToNeighbor);
                if (facing < hfloat(0.05))
                    continue;
                w *= saturate(facing);
            }
        }

        gatherSum += nRad.rgb * w;
        weightSum += w;
    }

    hfloat3 diffused = (weightSum > hfloat(1e-3)) ? (gatherSum / max(weightSum, hfloat(2.8))) : hfloat3(0.0, 0.0, 0.0);

    // Energy-conserving propagation:
    // - Solid voxels retain their direct injected exitance + subtle secondary bounce (< 1.0 prevents runaway!)
    // - Empty air voxels transport bounced light smoothly through open rooms without leaking around corners
    hfloat bounceGain = clamp(hfloat(vCascadeSel.z) * hfloat(0.72), hfloat(0.15), hfloat(0.56));
    hfloat3 outRgb = isSolid
        ? max(centerRad.rgb, diffused * (bounceGain * hfloat(0.45)))
        : lerp(centerRad.rgb * hfloat(0.55), diffused * bounceGain, hfloat(0.65));

    uRadOut[id] = float4(float3(clamp(outRgb, hfloat(0.0), hfloat(6.0))), float(centerRad.a));
}
