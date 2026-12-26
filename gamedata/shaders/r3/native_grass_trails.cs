#ifndef NATIVE_BINDLESS_CB_DEFINED
#define NATIVE_BINDLESS_CB_DEFINED
#ifdef USE_DX12_BINDLESS
#define NATIVE_CB_FRAME register(b1)
#define NATIVE_CB_PASS  register(b2)
cbuffer NativeBindlessIndices : register(b0)
{
    uint4 g_Bindless[4];
};
#define NATIVE_BINDLESS_IDX(i) (g_Bindless[uint(i) >> 2u][uint(i) & 3u])
#else
#define NATIVE_CB_FRAME register(b0)
#define NATIVE_CB_PASS  register(b1)
#endif
#endif

struct SGrassTrailStamp
{
    float x0;
    float z0;
    float x1;
    float z1;
    float radius;
    float strength;
    float vx;
    float vz;
};

cbuffer GrassTrailCB : NATIVE_CB_FRAME
{
    int4   vRingCenter; // x = curCenterX, y = curCenterZ, z = prevCenterX, w = prevCenterZ
    float4 vRingParams; // x = cellSize, y = dt, z = invRecoverySec (1/60), w = 0
    uint4  vRingCounts; // x = ringSize (256 or 512), y = stampCount (0..128), z = fullClear (0/1), w = 0
};

#ifndef USE_DX12_BINDLESS
Texture2D<float4>                  tPrevTrail : register(t0);
StructuredBuffer<SGrassTrailStamp> tStamps    : register(t1);
RWTexture2D<unorm float4>          uNextTrail : register(u0);
#endif

// Strict non-negative Euclidean modulo for power-of-2 ring sizes (256, 512) without slow signed %
uint RemEuclidPow2(int v, uint ringSize)
{
    return asuint(v) & (ringSize - 1u);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint ringSize = vRingCounts.x;
    if (dtid.x >= ringSize || dtid.y >= ringSize)
        return;

#ifdef USE_DX12_BINDLESS
    Texture2D<float4>                  tPrevTrail = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    StructuredBuffer<SGrassTrailStamp> tStamps    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture2D<unorm float4>          uNextTrail = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
#endif

    int ringSizeI = int(ringSize);
    int halfN = ringSizeI >> 1;

    // World integer cell inside active camera-centered window [center - N/2, center + N/2 - 1]
    int wx = vRingCenter.x - halfN + int(dtid.x);
    int wz = vRingCenter.y - halfN + int(dtid.y);

    // Strict non-negative Euclidean modulo into toroidal ring texture coordinates
    uint2 texel = uint2(RemEuclidPow2(wx, ringSize), RemEuclidPow2(wz, ringSize));

    // Clear newly scrolled-in border strips in world-cell coordinates BEFORE wrap
    bool newlyScrolledIn = (vRingCounts.z != 0u)
        || (wx < (vRingCenter.z - halfN)) || (wx >= (vRingCenter.z + halfN))
        || (wz < (vRingCenter.w - halfN)) || (wz >= (vRingCenter.w + halfN));

    float strength = 0.0f;
    float2 lean = float2(0.0f, 0.0f);
    float carry = 0.0f;

    if (!newlyScrolledIn)
    {
        float4 prev = tPrevTrail.Load(int3(texel, 0));
        strength = prev.r;
        lean = prev.gb * 2.0f - 1.0f;
        carry = prev.a;
    }

    // Sub-byte carry recovery (~60s spring-back, smooth even at 240+ FPS)
    float dt = vRingParams.y;
    if (strength > 0.0f && dt > 0.0f)
    {
        float carryAccum = carry + dt * vRingParams.z * 255.0f;
        float decSteps = floor(carryAccum);
        carry = frac(carryAccum);
        strength = max(0.0f, strength - decSteps * (1.0f / 255.0f));
    }

    if (strength <= 0.002f)
    {
        strength = 0.0f;
        lean = float2(0.0f, 0.0f);
        carry = 0.0f;
    }

    // Stamp capsule segments [p0, p1] into world XZ texel center
    float2 worldXZ = (float2(wx, wz) + 0.5f) * vRingParams.x;
    uint stampCount = min(vRingCounts.y, 128u);

    [loop]
    for (uint i = 0u; i < stampCount; ++i)
    {
        SGrassTrailStamp st = tStamps[i];
        float2 p0 = float2(st.x0, st.z0);
        float2 p1 = float2(st.x1, st.z1);

        // Cheap AABB early-out before capsule projection
        float2 bMin = min(p0, p1) - st.radius;
        float2 bMax = max(p0, p1) + st.radius;
        if (worldXZ.x < bMin.x || worldXZ.x > bMax.x || worldXZ.y < bMin.y || worldXZ.y > bMax.y)
            continue;

        float2 seg = p1 - p0;
        float segLenSq = dot(seg, seg);
        float t = (segLenSq > 1e-6f) ? saturate(dot(worldXZ - p0, seg) / segLenSq) : 0.0f;
        float2 closest = p0 + seg * t;

        float2 diff = worldXZ - closest;
        float dist = length(diff);
        if (dist >= st.radius)
            continue;

        float falloff = smoothstep(st.radius, st.radius * 0.2f, dist);
        float sVal = falloff * st.strength;
        if (sVal <= 0.002f)
            continue;

        // Outward parting + forward directional lean along entity motion
        float2 outVec = diff + float2(st.vx, st.vz) * (0.35f * st.radius);
        float outLenSq = dot(outVec, outVec);
        float2 outDir = (outLenSq > 1e-6f) ? (outVec * rsqrt(outLenSq)) : float2(1.0f, 0.0f);

        if (sVal >= strength)
        {
            lean = (strength > 0.05f) ? lerp(lean, outDir, saturate(0.65f + 0.35f * sVal)) : outDir;
            strength = sVal;
            carry = 0.0f;
        }
        else if (sVal > 0.1f)
        {
            lean = lerp(lean, outDir, saturate(sVal * 0.35f));
        }

        float leanLenSq = dot(lean, lean);
        lean = (leanLenSq > 1e-6f) ? (lean * rsqrt(leanLenSq)) : outDir;
    }

    float2 leanEnc = (strength > 0.002f) ? saturate(lean * 0.5f + 0.5f) : float2(0.5f, 0.5f);
    uNextTrail[texel] = float4(saturate(strength), leanEnc.x, leanEnc.y, saturate(carry));
}
