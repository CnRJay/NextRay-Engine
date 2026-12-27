// ============================================================================
// NextRay-Engine — Wave 5.3c (Part D.2b): Epipolar Volumetric God Rays
// Yusov (2013) / three-geospatial 7-Stage SM 6.6 Bindless Compute + Composite
// ============================================================================
// Stages:
//   1. CSComputeSliceEndpoints  : Project un-hijacked base_sun_dir to epipole &
//                                 clip perimeter rays to viewport [-1, 1]^2
//   2. CSGenerateCoordsAndDepth : Unwrap screen UV + linear viewZ along slices
//                                 (sky/invalid explicitly tagged — zero near streaks)
//   3. CSRefineSampleLocations  : Wave-size-agnostic groupshared discontinuity
//                                 detection + parallel prefix-max/suffix-min brackets
//   4. CSBuildMinMaxShadowMap   : 1D RG32F Standard-Z (0=near, 1=far) min/max
//                                 shadow depth tree across all levels in 1 dispatch
//   5. CSRaymarchEpipolar       : O(log N) min/max tree march ONLY on refined
//                                 samples + solstice cloud shadows + Hillaire LUT
//   6. CSInterpolateEpipolar    : Lock-free bracket interpolation on non-refined
//   7. VSEpipolarComposite /    : Depth-aware 2-slice/4-tap bilateral unwrap &
//      PSEpipolarComposite        hardware additive composite into rt_Generic_0
//
// RootSig B Layout:
//   b0 : EpipolarBindlessCB (16 uint32 descriptor indices)
//   b1 : EpipolarFrameCB    (must match CR5EpipolarShafts::SEpipolarFrameCB)
// ============================================================================

#define EPI_PI           3.14159265359f
#define EPI_INVALID_SRV  0xFFFFFFFFu
#define EPI_BOTTOM_RAD   6360.0f
#define EPI_TOP_RAD      6460.0f
#define EPI_TRANS_W      256.0f
#define EPI_TRANS_H      64.0f

cbuffer EpipolarBindlessCB : register(b0)
{
    uint4 g_epiIdx[4];
};
#define EPI_IDX(i) (g_epiIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

cbuffer EpipolarFrameCB : register(b1)
{
    row_major float4x4 mViewProj;
    row_major float4x4 mInvViewProj;
    row_major float4x4 mWorldToSunShadow; // mTexelAdjust * farCascade.xform

    float4 vCameraPos;          // xyz = world cam pos (m), w = zNear
    float4 vCameraDir;          // xyz = world cam forward, w = maxRayDist (m)
    float4 vSunDirToward;       // xyz = unit dir TOWARD sun (un-hijacked base_sun_dir), w = sin(elev)
    float4 vSunColor;           // rgb = calibrated sun radiance, w = anisotropy g (~0.76)

    float4 vSunScreenNdc;       // xy = epipole NDC (or unit dir if z > 0.5), z = isParallel (0/1), w = epipolarWeight [0..1]
    float4 vDensityParams;      // x = baseExtinction (1/m), y = heightFalloff, z = intensity, w = skyScale
    float4 vFogTintParams;      // rgb = scattering albedo/tint, w = depthBreakThreshold
    float4 vShadowParams;       // x = 1/smapSize, y = depthBias, z = maxRaymarchSteps, w = initialSampleStep

    float4 vScreenParams;       // x = renderW, y = renderH, z = 1/renderW, w = 1/renderH
    float4 vCloudShadowU;       // xyz = R * invExtent, w = 0.5 - snappedCx * invExtent (0 when inactive)
    float4 vCloudShadowV;       // xyz = U * invExtent, w = 0.5 - snappedCy * invExtent (0 when inactive)
    float4 vSkyTransParams;     // x = camAltKm (>=0.011), y = hasTransLut (0/1), z = hasCloudShadow (0/1), w = frameIndexMod64

    uint4  vDims;               // x = numSlices (256..512), y = numSamples (256..512), z = maxTreeLevel (8..9), w = pad
};

// ============================================================================
// Common Helpers
// ============================================================================

float2 NdcToUv(float2 ndc)
{
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

float2 UvToNdc(float2 uv)
{
    return float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
}

// Reconstruct world-space unit view ray from DX12 UV [0..1]^2
float3 UvToWorldRay(float2 uv)
{
    float2 ndc = UvToNdc(uv);
    float4 farClip = mul(float4(ndc, 1.0f, 1.0f), mInvViewProj);
    float3 farWorld = farClip.xyz / max(abs(farClip.w), 1e-6f);
    return normalize(farWorld - vCameraPos.xyz);
}

// Perimeter point on [-1, 1]^2 CCW: bottom(0) -> right(1) -> top(2) -> left(3)
float2 SliceIndexToBoundaryNdc(uint sliceIdx, uint numSlices)
{
    float t = ((float(sliceIdx) + 0.5f) / float(numSlices)) * 4.0f;
    float edge = floor(t);
    float f = frac(t);
    if (edge < 0.5f)      return float2(-1.0f + 2.0f * f, -1.0f); // Bottom
    else if (edge < 1.5f) return float2( 1.0f, -1.0f + 2.0f * f); // Right
    else if (edge < 2.5f) return float2( 1.0f - 2.0f * f,  1.0f); // Top
    else                  return float2(-1.0f,  1.0f - 2.0f * f); // Left
}

// Liang-Barsky 2D segment/ray clip against [bMin, bMax]
bool ClipLineToBox(float2 orig, float2 dir, float2 bMin, float2 bMax, inout float tMin, inout float tMax)
{
    [unroll]
    for (int axis = 0; axis < 2; ++axis)
    {
        float o = (axis == 0) ? orig.x : orig.y;
        float d = (axis == 0) ? dir.x  : dir.y;
        float lo = (axis == 0) ? bMin.x : bMin.y;
        float hi = (axis == 0) ? bMax.x : bMax.y;
        if (abs(d) < 1e-7f)
        {
            if (o < lo || o > hi)
                return false;
        }
        else
        {
            float invD = 1.0f / d;
            float t0 = (lo - o) * invD;
            float t1 = (hi - o) * invD;
            if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
            tMin = max(tMin, t0);
            tMax = min(tMax, t1);
            if (tMin > tMax)
                return false;
        }
    }
    return true;
}

// Packed 1D min/max tree x-offset for mip level L (constant N_slices rows!)
uint TreeLevelOffset(uint level, uint numSamples)
{
    uint twoN = numSamples << 1u;
    return twoN - (twoN >> level);
}

// Dual-lobe Henyey-Greenstein Mie phase (sharp forward sunbeams + soft surround glow)
float EpiPhaseHG(float cosTheta, float g)
{
    float g2 = g * g;
    float om = 1.0f - g;
    float denom = max(om * om + 2.0f * g * (1.0f - cosTheta), 1.5e-3f);
    return (1.0f - g2) / (4.0f * EPI_PI * denom * sqrt(denom));
}

float EpiPhaseDualHG(float cosTheta, float g)
{
    float pFwd = min(EpiPhaseHG(cosTheta, g), 1.65f);
    float pWrap = min(EpiPhaseHG(cosTheta, g * 0.40f), 0.55f);
    float pBack = EpiPhaseHG(cosTheta, -0.22f);
    return pFwd * 0.72f + pWrap * 0.22f + pBack * 0.06f;
}

// Hillaire Transmittance LUT lookup (matches native_sky_common.hlsli bit-for-bit)
float3 EpiSampleSkyTransmittance(Texture2D<float4> tTrans, SamplerState smp, float altKm, float muSun)
{
    float r = clamp(EPI_BOTTOM_RAD + altKm, EPI_BOTTOM_RAD + 0.001f, EPI_TOP_RAD - 0.001f);
    float H = sqrt(max(EPI_TOP_RAD * EPI_TOP_RAD - EPI_BOTTOM_RAD * EPI_BOTTOM_RAD, 1e-4f));
    float rho = sqrt(max(r * r - EPI_BOTTOM_RAD * EPI_BOTTOM_RAD, 0.0f));
    float disc = r * r * (muSun * muSun - 1.0f) + EPI_TOP_RAD * EPI_TOP_RAD;
    float d = max(0.0f, -r * muSun + sqrt(max(disc, 0.0f)));
    float dMin = EPI_TOP_RAD - r;
    float dMax = rho + H;
    float xMu = saturate((d - dMin) / max(dMax - dMin, 1e-4f));
    float xR  = saturate(rho / max(H, 1e-4f));
    float2 uv = float2((xMu * (EPI_TRANS_W - 1.0f) + 0.5f) / EPI_TRANS_W,
                       (xR  * (EPI_TRANS_H - 1.0f) + 0.5f) / EPI_TRANS_H);
    return saturate(tTrans.SampleLevel(smp, uv, 0.0f).rgb);
}

// Interleaved gradient noise for banding-free SDR dithering
float EpiIGN(uint2 px, float frameMod)
{
    float2 p = float2(px) + float2(frameMod * 5.588238f, frameMod * 17.31f);
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

// ============================================================================
// Stage 1: CSComputeSliceEndpoints
// Bindless: [0] = RWStructuredBuffer<float4> g_SliceEndpoints (startUV.xy, endUV.xy)
// ============================================================================
[numthreads(64, 1, 1)]
void CSComputeSliceEndpoints(uint3 tid : SV_DispatchThreadID)
{
    uint sliceIdx = tid.x;
    uint numSlices = vDims.x;
    if (sliceIdx >= numSlices)
        return;

    RWStructuredBuffer<float4> g_SliceEndpoints = ResourceDescriptorHeap[EPI_IDX(0)];

    float2 B = SliceIndexToBoundaryNdc(sliceIdx, numSlices);
    float2 startNdc = float2(-2.0f, -2.0f);
    float2 endNdc   = float2(-2.0f, -2.0f);
    bool valid = false;

    if (vSunScreenNdc.z > 0.5f)
    {
        // Parallel ray mode (sun near 90 deg from camera forward -> epipole at infinity).
        // Every screen pixel P shoots ray P + t * D_par to exit boundary B,
        // so walking backward from B along -D_par finds entry edge B_enter inside [-1, 1]^2!
        float2 D = vSunScreenNdc.xy;
        float tMin = 0.0f;
        float tMax = 4.0f;
        // Inset box slightly outward so boundary points on [-1,1] never fail strict < check
        if (ClipLineToBox(B, -D, float2(-1.0001f, -1.0001f), float2(1.0001f, 1.0001f), tMin, tMax))
        {
            if (tMax > 1e-4f)
            {
                startNdc = clamp(B - D * tMax, float2(-1.0f, -1.0f), float2(1.0f, 1.0f));
                endNdc   = clamp(B, float2(-1.0f, -1.0f), float2(1.0f, 1.0f));
                valid = true;
            }
        }
    }
    else
    {
        float2 E = vSunScreenNdc.xy;
        bool epipoleInside = (abs(E.x) <= 1.0f && abs(E.y) <= 1.0f);
        if (epipoleInside)
        {
            startNdc = E;
            endNdc   = B;
            valid = true;
        }
        else
        {
            // Epipole is outside [-1, 1]^2: clip ray E -> B against [-1, 1]^2.
            // Valid ONLY if the ray enters the interior BEFORE reaching B (i.e. B is on a far exit edge).
            float2 seg = B - E;
            float tMin = 0.0f;
            float tMax = 1.0f;
            if (ClipLineToBox(E, seg, float2(-1.0001f, -1.0001f), float2(1.0001f, 1.0001f), tMin, tMax))
            {
                if (tMin < 1.0f - 1e-4f && tMax > tMin + 1e-5f)
                {
                    startNdc = clamp(E + seg * tMin, float2(-1.0f, -1.0f), float2(1.0f, 1.0f));
                    endNdc   = clamp(E + seg * tMax, float2(-1.0f, -1.0f), float2(1.0f, 1.0f));
                    valid = true;
                }
            }
        }
    }

    if (valid && length(endNdc - startNdc) < 1e-3f)
        valid = false;

    if (valid)
        g_SliceEndpoints[sliceIdx] = float4(NdcToUv(startNdc), NdcToUv(endNdc));
    else
        g_SliceEndpoints[sliceIdx] = float4(-2.0f, -2.0f, -2.0f, -2.0f);
}

// ============================================================================
// Stage 2: CSGenerateCoordsAndDepth
// Bindless:
//   [0] = StructuredBuffer<float4>   g_SliceEndpoints
//   [1] = Texture2D<float4>          g_Position       (rt_Position: .z = linear viewZ)
//   [2] = RWTexture2D<float4>        g_CoordsDepthOut (uv.xy, linearDepth, validFlag)
// ============================================================================
[numthreads(64, 1, 1)]
void CSGenerateCoordsAndDepth(uint3 tid : SV_DispatchThreadID)
{
    uint sampleIdx  = tid.x;
    uint sliceIdx   = tid.y;
    uint numSlices  = vDims.x;
    uint numSamples = vDims.y;
    if (sampleIdx >= numSamples || sliceIdx >= numSlices)
        return;

    StructuredBuffer<float4> g_SliceEndpoints = ResourceDescriptorHeap[EPI_IDX(0)];
    Texture2D<float4>        g_Position       = ResourceDescriptorHeap[EPI_IDX(1)];
    RWTexture2D<float4>      g_CoordsDepthOut = ResourceDescriptorHeap[EPI_IDX(2)];

    float4 ep = g_SliceEndpoints[sliceIdx];
    if (ep.x < -1.0f)
    {
        g_CoordsDepthOut[uint2(sampleIdx, sliceIdx)] = float4(-1.0f, -1.0f, -1.0f, 0.0f);
        return;
    }

    float t = float(sampleIdx) / float(max(numSamples - 1u, 1u));
    float2 uv = lerp(ep.xy, ep.zw, t);

    int2 maxPix = int2(vScreenParams.xy) - 1;
    int2 px = clamp(int2(uv * vScreenParams.xy), int2(0, 0), maxPix);
    float viewZ = g_Position.Load(int3(px, 0)).z;

    float maxRayDist = vCameraDir.w;
    bool isSky = (viewZ <= 0.001f || isnan(viewZ) || isinf(viewZ));
    // Part D.2 fix #3: explicitly tag sky pixels (w = 0.5) vs solid geometry (w = 1.0)
    // so near-plane sky viewZ == 0 never creates black streaks or cross-edge bilateral bleed!
    float linearDepth = isSky ? maxRayDist : clamp(viewZ, 0.05f, maxRayDist);
    float validFlag   = isSky ? 0.5f : 1.0f;

    g_CoordsDepthOut[uint2(sampleIdx, sliceIdx)] = float4(uv, linearDepth, validFlag);
}

// ============================================================================
// Stage 3: CSRefineSampleLocations
// Wave-size-agnostic groupshared discontinuity scan (Wave16 / Wave32 / Wave64 safe!)
// Dispatch: (1, N_slices, 1), [numthreads(256, 1, 1)]
// Bindless:
//   [0] = Texture2D<float4>   g_CoordsDepth
//   [1] = RWTexture2D<uint2>  g_InterpSourcesOut (leftRefinedIdx, rightRefinedIdx)
// ============================================================================
groupshared float s_refDepth[512];
groupshared float s_refFlag[512];
groupshared uint  s_refLeft[512];
groupshared uint  s_refRight[512];

[numthreads(256, 1, 1)]
void CSRefineSampleLocations(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint sliceIdx   = gid.y;
    uint numSlices  = vDims.x;
    uint numSamples = vDims.y; // 256 or 512
    if (sliceIdx >= numSlices)
        return;

    Texture2D<float4>  g_CoordsDepth      = ResourceDescriptorHeap[EPI_IDX(0)];
    RWTexture2D<uint2> g_InterpSourcesOut = ResourceDescriptorHeap[EPI_IDX(1)];

    uint t  = gtid.x;          // 0..255
    uint x0 = t;
    uint x1 = t + 256u;
    bool hasX1 = (x1 < numSamples);

    float4 cd0 = g_CoordsDepth.Load(int3(x0, sliceIdx, 0));
    s_refDepth[x0] = cd0.z;
    s_refFlag[x0]  = cd0.w;
    if (hasX1)
    {
        float4 cd1 = g_CoordsDepth.Load(int3(x1, sliceIdx, 0));
        s_refDepth[x1] = cd1.z;
        s_refFlag[x1]  = cd1.w;
    }

    GroupMemoryBarrierWithGroupSync();

    // Invalid slice fast-out (still writes safe 0,0)
    if (s_refFlag[0] <= 0.0f)
    {
        g_InterpSourcesOut[uint2(x0, sliceIdx)] = uint2(x0, x0);
        if (hasX1)
            g_InterpSourcesOut[uint2(x1, sliceIdx)] = uint2(x1, x1);
        return;
    }

    uint  initStep   = max(uint(vShadowParams.w), 4u);
    float breakRatio = max(vFogTintParams.w, 0.015f);

    // Evaluate discontinuity & initial sample flags
    uint isInit0 = 0u;
    {
        bool isEnd = (x0 == 0u || x0 == numSamples - 1u || (x0 % initStep) == 0u);
        bool isBreak = false;
        if (x0 > 0u && x0 + 1u < numSamples)
        {
            float dC = s_refDepth[x0];
            float dL = s_refDepth[x0 - 1u];
            float dR = s_refDepth[x0 + 1u];
            float fC = s_refFlag[x0];
            float fL = s_refFlag[x0 - 1u];
            float fR = s_refFlag[x0 + 1u];
            bool skyEdge = (abs(fC - fL) > 0.25f) || (abs(fC - fR) > 0.25f);
            float diffL = abs(dC - dL) / max(max(dC, dL), 0.5f);
            float diffR = abs(dC - dR) / max(max(dC, dR), 0.5f);
            isBreak = skyEdge || (diffL > breakRatio) || (diffR > breakRatio);
        }
        isInit0 = (isEnd || isBreak) ? 1u : 0u;
    }

    uint isInit1 = 0u;
    if (hasX1)
    {
        bool isEnd = (x1 == 0u || x1 == numSamples - 1u || (x1 % initStep) == 0u);
        bool isBreak = false;
        if (x1 > 0u && x1 + 1u < numSamples)
        {
            float dC = s_refDepth[x1];
            float dL = s_refDepth[x1 - 1u];
            float dR = s_refDepth[x1 + 1u];
            float fC = s_refFlag[x1];
            float fL = s_refFlag[x1 - 1u];
            float fR = s_refFlag[x1 + 1u];
            bool skyEdge = (abs(fC - fL) > 0.25f) || (abs(fC - fR) > 0.25f);
            float diffL = abs(dC - dL) / max(max(dC, dL), 0.5f);
            float diffR = abs(dC - dR) / max(max(dC, dR), 0.5f);
            isBreak = skyEdge || (diffL > breakRatio) || (diffR > breakRatio);
        }
        isInit1 = (isEnd || isBreak) ? 1u : 0u;
    }

    s_refLeft[x0]  = (isInit0 != 0u) ? x0 : 0u;
    s_refRight[x0] = (isInit0 != 0u) ? x0 : (numSamples - 1u);
    if (hasX1)
    {
        s_refLeft[x1]  = (isInit1 != 0u) ? x1 : 0u;
        s_refRight[x1] = (isInit1 != 0u) ? x1 : (numSamples - 1u);
    }

    GroupMemoryBarrierWithGroupSync();

    // Race-free Hillis-Steele inclusive prefix-max (left bracket) and suffix-min (right bracket)
    [loop]
    for (uint stride = 1u; stride < numSamples; stride <<= 1u)
    {
        uint l0 = s_refLeft[x0];
        uint r0 = s_refRight[x0];
        if (x0 >= stride)             l0 = max(l0, s_refLeft[x0 - stride]);
        if (x0 + stride < numSamples) r0 = min(r0, s_refRight[x0 + stride]);

        uint l1 = 0u, r1 = numSamples - 1u;
        if (hasX1)
        {
            l1 = s_refLeft[x1];
            r1 = s_refRight[x1];
            if (x1 >= stride)             l1 = max(l1, s_refLeft[x1 - stride]);
            if (x1 + stride < numSamples) r1 = min(r1, s_refRight[x1 + stride]);
        }

        GroupMemoryBarrierWithGroupSync();

        s_refLeft[x0]  = l0;
        s_refRight[x0] = r0;
        if (hasX1)
        {
            s_refLeft[x1]  = l1;
            s_refRight[x1] = r1;
        }

        GroupMemoryBarrierWithGroupSync();
    }

    g_InterpSourcesOut[uint2(x0, sliceIdx)] = uint2(s_refLeft[x0], s_refRight[x0]);
    if (hasX1)
        g_InterpSourcesOut[uint2(x1, sliceIdx)] = uint2(s_refLeft[x1], s_refRight[x1]);
}

// ============================================================================
// Stage 4: CSBuildMinMaxShadowMap
// Projects each epipolar slice's 2D plane onto a 1D line in sun_cascade_smap(farIdx)
// and builds ALL mip levels of the 1D RG32F Standard-Z min/max tree in 1 dispatch!
// Dispatch: (1, N_slices, 1), [numthreads(256, 1, 1)]
// Bindless:
//   [0] = StructuredBuffer<float4>   g_SliceEndpoints
//   [1] = Texture2D<float>           g_SunSmap          (sun_cascade_smap(farIdx))
//   [2] = RWStructuredBuffer<float4> g_SliceShadowSeg   (segStartUV.xy, segEndUV.xy)
//   [3] = RWTexture2D<float2>        g_MinMaxTreeOut    ((2*N_samples) x N_slices, RG32F)
//   [4] = SamplerState               g_SmpPointClamp
// ============================================================================
groupshared float2 s_mmTree[512];
groupshared float4 s_mmShadowSeg;

[numthreads(256, 1, 1)]
void CSBuildMinMaxShadowMap(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint sliceIdx   = gid.y;
    uint numSlices  = vDims.x;
    uint numSamples = vDims.y; // 256 or 512
    uint maxLevel   = vDims.z; // 8 or 9
    if (sliceIdx >= numSlices)
        return;

    StructuredBuffer<float4>   g_SliceEndpoints = ResourceDescriptorHeap[EPI_IDX(0)];
    Texture2D<float>           g_SunSmap        = ResourceDescriptorHeap[EPI_IDX(1)];
    RWStructuredBuffer<float4> g_SliceShadowSeg = ResourceDescriptorHeap[EPI_IDX(2)];
    RWTexture2D<float2>        g_MinMaxTreeOut  = ResourceDescriptorHeap[EPI_IDX(3)];
    SamplerState               g_SmpPointClamp  = SamplerDescriptorHeap[EPI_IDX(4)];

    uint t = gtid.x;

    // Thread 0 computes the exact 1D shadow-map chord for this epipolar slice
    if (t == 0u)
    {
        float4 segOut = float4(-2.0f, -2.0f, -2.0f, -2.0f);
        float4 ep = g_SliceEndpoints[sliceIdx];
        if (ep.x >= -1.0f)
        {
            float4 shCam4 = mul(float4(vCameraPos.xyz, 1.0f), mWorldToSunShadow);
            float2 shCam = shCam4.xy / max(abs(shCam4.w), 1e-6f);

            // Pick endpoint maximally far from epipole so epipolar plane basis is non-degenerate
            float3 endRayDir = UvToWorldRay(ep.zw);
            float3 endWorld = vCameraPos.xyz + endRayDir * vCameraDir.w;
            float4 shEnd4 = mul(float4(endWorld, 1.0f), mWorldToSunShadow);
            float2 shEnd = shEnd4.xy / max(abs(shEnd4.w), 1e-6f);

            float2 segDir = shEnd - shCam;
            if (dot(segDir, segDir) < 1e-8f)
            {
                // Fallback to start endpoint ray
                float3 startRayDir = UvToWorldRay(ep.xy);
                float3 startWorld = vCameraPos.xyz + startRayDir * vCameraDir.w;
                float4 shStart4 = mul(float4(startWorld, 1.0f), mWorldToSunShadow);
                float2 shStart = shStart4.xy / max(abs(shStart4.w), 1e-6f);
                segDir = shStart - shCam;
            }

            if (dot(segDir, segDir) >= 1e-8f)
            {
                float tMin = 0.0f;
                float tMax = 1.0f;
                if (ClipLineToBox(shCam, segDir, float2(0.002f, 0.002f), float2(0.998f, 0.998f), tMin, tMax))
                {
                    if (tMax > tMin + 1e-5f)
                    {
                        float2 s0 = shCam + segDir * tMin;
                        float2 s1 = shCam + segDir * tMax;
                        segOut = float4(s0, s1);
                    }
                }
            }
        }
        s_mmShadowSeg = segOut;
        g_SliceShadowSeg[sliceIdx] = segOut;
    }

    GroupMemoryBarrierWithGroupSync();

    float4 seg = s_mmShadowSeg;
    bool segValid = (seg.x >= -1.0f);
    float invN = 1.0f / float(numSamples);

    // Populate Level 0 (min = closest occluder in Standard-Z, max = farthest)
    // Conservatively cover full shadow-map texel footprint per leaf so thin occluders (poles, tree trunks, fences) are never skipped.
    float spanTexels = segValid ? (length(seg.zw - seg.xy) * invN / max(vShadowParams.x, 1e-6f)) : 0.0f;
    uint  numTaps    = clamp((uint)ceil(spanTexels * 0.5f), 2u, 8u);

    uint x0 = t;
    uint x1 = t + 256u;
    bool hasX1 = (x1 < numSamples);

    float2 mm0 = float2(1.0f, 1.0f);
    if (segValid)
    {
        float2 leafStart = lerp(seg.xy, seg.zw, float(x0) * invN);
        float2 leafEnd   = lerp(seg.xy, seg.zw, float(x0 + 1u) * invN);
        float minD = 1.0f;
        float maxD = 0.0f;
        [loop]
        for (uint tap = 0u; tap < numTaps; ++tap)
        {
            float tapT = (float(tap) + 0.5f) / float(numTaps);
            float4 d = g_SunSmap.GatherRed(g_SmpPointClamp, lerp(leafStart, leafEnd, tapT));
            minD = min(minD, min(min(d.x, d.y), min(d.z, d.w)));
            maxD = max(maxD, max(max(d.x, d.y), max(d.z, d.w)));
        }
        mm0 = float2(minD, maxD);
    }
    s_mmTree[x0] = mm0;
    g_MinMaxTreeOut[uint2(x0, sliceIdx)] = mm0;

    if (hasX1)
    {
        float2 mm1 = float2(1.0f, 1.0f);
        if (segValid)
        {
            float2 leafStart = lerp(seg.xy, seg.zw, float(x1) * invN);
            float2 leafEnd   = lerp(seg.xy, seg.zw, float(x1 + 1u) * invN);
            float minD = 1.0f;
            float maxD = 0.0f;
            [loop]
            for (uint tap = 0u; tap < numTaps; ++tap)
            {
                float tapT = (float(tap) + 0.5f) / float(numTaps);
                float4 d = g_SunSmap.GatherRed(g_SmpPointClamp, lerp(leafStart, leafEnd, tapT));
                minD = min(minD, min(min(d.x, d.y), min(d.z, d.w)));
                maxD = max(maxD, max(max(d.x, d.y), max(d.z, d.w)));
            }
            mm1 = float2(minD, maxD);
        }
        s_mmTree[x1] = mm1;
        g_MinMaxTreeOut[uint2(x1, sliceIdx)] = mm1;
    }

    GroupMemoryBarrierWithGroupSync();

    // Hierarchical 1D reduction Levels 1..maxLevel in groupshared memory
    uint levelWidth = numSamples >> 1u;
    [loop]
    for (uint level = 1u; level <= maxLevel; ++level)
    {
        float2 reduced = float2(1.0f, 1.0f);
        if (t < levelWidth)
        {
            float2 a = s_mmTree[t * 2u];
            float2 b = s_mmTree[t * 2u + 1u];
            reduced = float2(min(a.x, b.x), max(a.y, b.y));
        }

        GroupMemoryBarrierWithGroupSync();

        if (t < levelWidth)
        {
            s_mmTree[t] = reduced;
            uint xOff = TreeLevelOffset(level, numSamples);
            g_MinMaxTreeOut[uint2(xOff + t, sliceIdx)] = reduced;
        }

        GroupMemoryBarrierWithGroupSync();
        levelWidth >>= 1u;
    }
}

// ============================================================================
// Stage 5: CSRaymarchEpipolar
// Marches ONLY refined samples using O(log N) 1D RG32F Standard-Z min/max tree
// + solstice cloud shadows + Hillaire Transmittance LUT + Dual-HG Mie phase!
// Bindless:
//   [0] = Texture2D<float4>        g_CoordsDepth
//   [1] = Texture2D<uint2>         g_InterpSources
//   [2] = StructuredBuffer<float4> g_SliceShadowSeg
//   [3] = Texture2D<float2>        g_MinMaxTree
//   [4] = Texture2D<float>         g_SunSmap
//   [5] = Texture2D<float>         g_CloudShadow      (EPI_INVALID_SRV if inactive)
//   [6] = Texture2D<float4>        g_TransmittanceLut (EPI_INVALID_SRV if inactive)
//   [7] = RWTexture2D<float4>      g_InScatterOut     (N_samples x N_slices, RGBA16F)
//   [8] = SamplerComparisonState   g_SmpShadowCmp
//   [9] = SamplerState             g_SmpLinearClamp
// ============================================================================

float SampleCloudTrans(uint cloudIdx, SamplerState smpLinear, float3 worldPos)
{
    if (vSkyTransParams.z < 0.5f || cloudIdx == EPI_INVALID_SRV)
        return 1.0f;
    Texture2D<float> g_CloudShadow = ResourceDescriptorHeap[cloudIdx];
    float2 cUv = float2(
        dot(worldPos, vCloudShadowU.xyz) + vCloudShadowU.w,
        dot(worldPos, vCloudShadowV.xyz) + vCloudShadowV.w);
    if (all(cUv > 0.0f) && all(cUv < 1.0f))
    {
        float2 edgeDist = abs(cUv - 0.5f) * 2.0f;
        float edgeFade = 1.0f - smoothstep(0.82f, 0.98f, max(edgeDist.x, edgeDist.y));
        float cloudT = saturate(g_CloudShadow.SampleLevel(smpLinear, cUv, 0.0f));
        return lerp(1.0f, cloudT, edgeFade);
    }
    return 1.0f;
}

float EvalMediumExtinction(float3 worldPos)
{
    float relY = worldPos.y - (vCameraPos.y - 1.6f);
    float hFalloff = clamp(exp(-max(relY, -4.0f) * vDensityParams.y), 0.18f, 1.35f);
    return vDensityParams.x * hFalloff;
}

void AccumulateRaySegment(
    float3 camPos, float3 rayDir,
    float dist0, float dist1,
    float geomVis,
    uint cloudIdx, SamplerState smpLinear,
    inout float accumLight, inout float opticalDepth)
{
    float segLen = max(dist1 - dist0, 0.0f);
    if (segLen <= 1e-4f)
        return;

    float midDist = 0.5f * (dist0 + dist1);
    float3 midPos = camPos + rayDir * midDist;
    float ext = EvalMediumExtinction(midPos);
    float segTau = ext * segLen;
    float viewTrans = exp(-opticalDepth);
    // Analytic Beer-Lambert segment integral: (1 - exp(-segTau)) / ext == segLen when segTau -> 0
    float scatterWeight = (segTau > 1e-4f) ? ((1.0f - exp(-segTau)) / max(ext, 1e-6f)) : segLen;

    if (geomVis > 1e-4f)
    {
        // For long skipped segments (e.g. clear sky), sample cloud shadow at 2 sub-points
        float cloudT = 1.0f;
        if (vSkyTransParams.z > 0.5f && cloudIdx != EPI_INVALID_SRV)
        {
            if (segLen > 18.0f)
            {
                float3 pA = camPos + rayDir * lerp(dist0, dist1, 0.28f);
                float3 pB = camPos + rayDir * lerp(dist0, dist1, 0.72f);
                cloudT = 0.5f * (SampleCloudTrans(cloudIdx, smpLinear, pA) + SampleCloudTrans(cloudIdx, smpLinear, pB));
            }
            else
            {
                cloudT = SampleCloudTrans(cloudIdx, smpLinear, midPos);
            }
        }
        accumLight += geomVis * cloudT * ext * scatterWeight * viewTrans;
    }

    opticalDepth += segTau;
}

[numthreads(64, 1, 1)]
void CSRaymarchEpipolar(uint3 tid : SV_DispatchThreadID)
{
    uint sampleIdx  = tid.x;
    uint sliceIdx   = tid.y;
    uint numSlices  = vDims.x;
    uint numSamples = vDims.y;
    uint maxLevel   = vDims.z;
    if (sampleIdx >= numSamples || sliceIdx >= numSlices)
        return;

    Texture2D<uint2> g_InterpSources = ResourceDescriptorHeap[EPI_IDX(1)];
    uint2 srcIdx = g_InterpSources.Load(int3(sampleIdx, sliceIdx, 0));
    // Only raymarch refined samples; non-refined samples are filled in Stage 6!
    if (srcIdx.x != sampleIdx || srcIdx.y != sampleIdx)
        return;

    Texture2D<float4>        g_CoordsDepth    = ResourceDescriptorHeap[EPI_IDX(0)];
    StructuredBuffer<float4> g_SliceShadowSeg = ResourceDescriptorHeap[EPI_IDX(2)];
    Texture2D<float2>        g_MinMaxTree     = ResourceDescriptorHeap[EPI_IDX(3)];
    Texture2D<float>         g_SunSmap        = ResourceDescriptorHeap[EPI_IDX(4)];
    uint                     cloudIdx         = EPI_IDX(5);
    uint                     transIdx         = EPI_IDX(6);
    RWTexture2D<float4>      g_InScatterOut   = ResourceDescriptorHeap[EPI_IDX(7)];
    SamplerComparisonState   g_SmpShadowCmp   = SamplerDescriptorHeap[EPI_IDX(8)];
    SamplerState             g_SmpLinearClamp = SamplerDescriptorHeap[EPI_IDX(9)];

    float4 cd = g_CoordsDepth.Load(int3(sampleIdx, sliceIdx, 0));
    if (cd.w <= 0.0f)
    {
        g_InScatterOut[uint2(sampleIdx, sliceIdx)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float3 camPos = vCameraPos.xyz;
    float3 rayDir = UvToWorldRay(cd.xy);
    float viewCos = max(dot(rayDir, vCameraDir.xyz), 0.1f);
    float maxRayDist = vCameraDir.w;
    float rayStart = max(vCameraPos.w, 0.65f);
    float rayEnd   = min(cd.z / viewCos, maxRayDist);
    if (rayEnd <= rayStart + 0.05f)
    {
        g_InScatterOut[uint2(sampleIdx, sliceIdx)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float3 pStart = camPos + rayDir * rayStart;
    float3 pEnd   = camPos + rayDir * rayEnd;
    float  rayLen = rayEnd - rayStart;

    float4 sh0_4 = mul(float4(pStart, 1.0f), mWorldToSunShadow);
    float4 sh1_4 = mul(float4(pEnd,   1.0f), mWorldToSunShadow);
    float3 sh0 = sh0_4.xyz / max(abs(sh0_4.w), 1e-6f);
    float3 sh1 = sh1_4.xyz / max(abs(sh1_4.w), 1e-6f);

    float bias     = max(vShadowParams.y, 0.0008f);
    uint  maxSteps = uint(vShadowParams.z);

    float accumLight   = 0.0f;
    float opticalDepth = 0.0f;

    // Check if this slice has a valid 1D min/max shadow chord AND ray projects non-trivially onto it
    float4 seg = g_SliceShadowSeg[sliceIdx];
    float2 segDir = seg.zw - seg.xy;
    float  segLenSq = dot(segDir, segDir);
    bool   usedTree = false;

    if (seg.x >= -1.0f && segLenSq > 1e-7f)
    {
        float invSegLenSq = 1.0f / segLenSq;
        float u0 = dot(sh0.xy - seg.xy, segDir) * invSegLenSq;
        float u1 = dot(sh1.xy - seg.xy, segDir) * invSegLenSq;
        float du = u1 - u0;

        // Determine ray interval [tEnter, tExit] in [0, 1] inside shadow-map chord u in [0, 1]
        float tEnter = 0.0f;
        float tExit  = 1.0f;
        bool insideShadow = false;
        if (abs(du) > 1e-4f)
        {
            float ta = (0.0f - u0) / du;
            float tb = (1.0f - u0) / du;
            tEnter = max(0.0f, min(ta, tb));
            tExit  = min(1.0f, max(ta, tb));
            insideShadow = (tExit > tEnter + 1e-4f);
        }

        if (insideShadow)
        {
            usedTree = true;

            // Prefix outside shadow map (unoccluded geometrically, still cloud-shadowed)
            if (tEnter > 1e-4f)
            {
                AccumulateRaySegment(camPos, rayDir, rayStart, rayStart + rayLen * tEnter,
                    1.0f, cloudIdx, g_SmpLinearClamp, accumLight, opticalDepth);
            }

            float uEnter = saturate(u0 + du * tEnter);
            float uExit  = saturate(u0 + du * tExit);
            bool  forward = (uExit >= uEnter);
            float fStartIdx = uEnter * float(numSamples);
            float fEndIdx   = uExit  * float(numSamples);

            int currIdx = forward ? int(floor(fStartIdx)) : int(ceil(fStartIdx));
            int endIdx  = forward ? int(ceil(fEndIdx))    : int(floor(fEndIdx));
            currIdx = clamp(currIdx, 0, int(numSamples));
            endIdx  = clamp(endIdx,  0, int(numSamples));

            float invDu = 1.0f / du;
            float invN  = 1.0f / float(numSamples);
            uint  level = 0u;
            uint  stepCount = 0u;

            [loop]
            while ((forward ? (currIdx < endIdx) : (currIdx > endIdx)) && stepCount < maxSteps)
            {
                ++stepCount;

                // Try ascending up the 1D min/max tree while aligned and within [currIdx, endIdx]
                [unroll]
                for (uint up = 0u; up < 3u; ++up)
                {
                    if (level >= maxLevel)
                        break;
                    uint nextStride = 1u << (level + 1u);
                    if ((uint(currIdx) & (nextStride - 1u)) != 0u)
                        break;
                    int nextPos = forward ? (currIdx + int(nextStride)) : (currIdx - int(nextStride));
                    if (forward ? (nextPos <= endIdx) : (nextPos >= endIdx))
                        ++level;
                    else
                        break;
                }

                uint stride = 1u << level;
                int  nextIdx = forward ? min(currIdx + int(stride), endIdx) : max(currIdx - int(stride), endIdx);
                uint nodeIdx = uint(forward ? currIdx : (currIdx - int(stride))) >> level;
                uint xOff    = TreeLevelOffset(level, numSamples);
                float2 mm    = g_MinMaxTree.Load(int3(int(xOff + nodeIdx), int(sliceIdx), 0));

                float uA = float(currIdx) * invN;
                float uB = float(nextIdx) * invN;
                float tA = clamp((uA - u0) * invDu, tEnter, tExit);
                float tB = clamp((uB - u0) * invDu, tEnter, tExit);
                float tLo = min(tA, tB);
                float tHi = max(tA, tB);

                float zA = lerp(sh0.z, sh1.z, tLo);
                float zB = lerp(sh0.z, sh1.z, tHi);
                float zLo = min(zA, zB);
                float zHi = max(zA, zB);

                // NextRay Standard-Z (0 = near sun, 1 = far):
                //   mm.x = minZ (closest occluder), mm.y = maxZ (farthest occluder)
                //   LIT      iff zHi <= mm.x + bias (entire ray segment in front of closest occluder)
                //   OCCLUDED iff zLo >  mm.y + bias (entire ray segment behind farthest occluder)
                bool fullyLit      = (zHi <= mm.x + bias) || (zHi <= 0.0f) || (zLo >= 1.0f);
                bool fullyOccluded = (!fullyLit) && (zLo > mm.y + bias);

                if (fullyLit)
                {
                    AccumulateRaySegment(camPos, rayDir, rayStart + rayLen * tLo, rayStart + rayLen * tHi,
                        1.0f, cloudIdx, g_SmpLinearClamp, accumLight, opticalDepth);
                    currIdx = nextIdx;
                }
                else if (fullyOccluded)
                {
                    // Still advance optical depth along shadowed segment so foreground attenuation stays physical
                    AccumulateRaySegment(camPos, rayDir, rayStart + rayLen * tLo, rayStart + rayLen * tHi,
                        0.0f, cloudIdx, g_SmpLinearClamp, accumLight, opticalDepth);
                    currIdx = nextIdx;
                }
                else if (level > 0u)
                {
                    // Ray straddles occluder depth interval: descend to finer tree level
                    --level;
                }
                else
                {
                    // Leaf level straddling shadow edge: 1 hardware PCF compare for crisp smooth rays
                    float tMid = 0.5f * (tLo + tHi);
                    float3 shMid = lerp(sh0, sh1, tMid);
                    float leafVis = 1.0f;
                    if (all(shMid.xy > 0.002f) && all(shMid.xy < 0.998f) && shMid.z > 0.0f && shMid.z < 1.0f)
                        leafVis = g_SunSmap.SampleCmpLevelZero(g_SmpShadowCmp, shMid.xy, saturate(shMid.z - bias));
                    AccumulateRaySegment(camPos, rayDir, rayStart + rayLen * tLo, rayStart + rayLen * tHi,
                        leafVis, cloudIdx, g_SmpLinearClamp, accumLight, opticalDepth);
                    currIdx = nextIdx;
                }
            }

            // If step cap reached early, finish remaining in-shadow tail with coarse uniform samples
            if (forward ? (currIdx < endIdx) : (currIdx > endIdx))
            {
                float uRem = float(currIdx) * invN;
                float tRem = clamp((uRem - u0) * invDu, tEnter, tExit);
                const uint kTailSteps = 4u;
                float dtTail = (tExit - tRem) / float(kTailSteps);
                [unroll]
                for (uint k = 0u; k < kTailSteps; ++k)
                {
                    float ta = tRem + dtTail * float(k);
                    float tb = ta + dtTail;
                    float3 shMid = lerp(sh0, sh1, 0.5f * (ta + tb));
                    float vis = 1.0f;
                    if (all(shMid.xy > 0.002f) && all(shMid.xy < 0.998f) && shMid.z > 0.0f && shMid.z < 1.0f)
                        vis = g_SunSmap.SampleCmpLevelZero(g_SmpShadowCmp, shMid.xy, saturate(shMid.z - bias));
                    AccumulateRaySegment(camPos, rayDir, rayStart + rayLen * ta, rayStart + rayLen * tb,
                        vis, cloudIdx, g_SmpLinearClamp, accumLight, opticalDepth);
                }
            }

            // Suffix beyond far cascade shadow map (smooth distance falloff + cloud shadows)
            if (tExit < 1.0f - 1e-4f)
            {
                AccumulateRaySegment(camPos, rayDir, rayStart + rayLen * tExit, rayEnd,
                    1.0f, cloudIdx, g_SmpLinearClamp, accumLight, opticalDepth);
            }
        }
    }

    // Fallback uniform march (e.g. ray parallel to sun direction or outside shadow chord)
    if (!usedTree)
    {
        const uint kFallbackSteps = 24u;
        float dt = 1.0f / float(kFallbackSteps);
        float jitter = EpiIGN(uint2(sampleIdx, sliceIdx), vSkyTransParams.w) * 0.5f;
        [loop]
        for (uint k = 0u; k < kFallbackSteps; ++k)
        {
            float ta = dt * float(k);
            float tb = ta + dt;
            float tMid = min(ta + dt * (0.25f + jitter), 1.0f);
            float3 shMid = lerp(sh0, sh1, tMid);
            float vis = 1.0f;
            if (all(shMid.xy > 0.002f) && all(shMid.xy < 0.998f) && shMid.z > 0.0f && shMid.z < 1.0f)
                vis = g_SunSmap.SampleCmpLevelZero(g_SmpShadowCmp, shMid.xy, saturate(shMid.z - bias));
            AccumulateRaySegment(camPos, rayDir, rayStart + rayLen * ta, rayStart + rayLen * tb,
                vis, cloudIdx, g_SmpLinearClamp, accumLight, opticalDepth);
        }
    }

    // Physical Mie forward-scattering phase + Hillaire atmospheric transmittance tint
    float cosTheta = dot(rayDir, vSunDirToward.xyz);
    float phase = EpiPhaseDualHG(cosTheta, vSunColor.w);

    float3 transTint = float3(1.0f, 1.0f, 1.0f);
    if (vSkyTransParams.y > 0.5f && transIdx != EPI_INVALID_SRV)
    {
        Texture2D<float4> g_TransLut = ResourceDescriptorHeap[transIdx];
        float3 lutT = EpiSampleSkyTransmittance(g_TransLut, g_SmpLinearClamp, vSkyTransParams.x, vSunDirToward.w);
        // Preserve sun hue shift at sunrise/sunset without crushing already-calibrated X-Ray sun_color
        float maxC = max(max(lutT.r, lutT.g), max(lutT.b, 0.05f));
        float3 hueT = lutT / maxC;
        transTint = lerp(float3(1.0f, 1.0f, 1.0f), hueT, 0.55f);
    }

    // Soft sky scale prevents over-brightening open sky while keeping crisp shafts against sky & trees
    bool isSky = (cd.w < 0.75f);
    float skyMul = isSky ? vDensityParams.w : 1.0f;

    float3 inScatter = vSunColor.rgb * transTint * vFogTintParams.rgb
                     * (accumLight * phase * vDensityParams.z * vSunScreenNdc.w * skyMul);

    if (any(isnan(inScatter)) || any(isinf(inScatter)))
        inScatter = float3(0.0f, 0.0f, 0.0f);

    g_InScatterOut[uint2(sampleIdx, sliceIdx)] = float4(clamp(inScatter, 0.0f, 32.0f), 1.0f);
}

// ============================================================================
// Stage 6: CSInterpolateEpipolar
// Lock-free in-place bracket interpolation (reads ONLY refined samples from Stage 5,
// writes ONLY non-refined samples -> zero data races!).
// Bindless:
//   [0] = Texture2D<uint2>    g_InterpSources
//   [1] = RWTexture2D<float4> g_InScatterRW
// ============================================================================
[numthreads(64, 1, 1)]
void CSInterpolateEpipolar(uint3 tid : SV_DispatchThreadID)
{
    uint sampleIdx  = tid.x;
    uint sliceIdx   = tid.y;
    uint numSlices  = vDims.x;
    uint numSamples = vDims.y;
    if (sampleIdx >= numSamples || sliceIdx >= numSlices)
        return;

    Texture2D<uint2>    g_InterpSources = ResourceDescriptorHeap[EPI_IDX(0)];
    RWTexture2D<float4> g_InScatterRW   = ResourceDescriptorHeap[EPI_IDX(1)];

    uint2 srcIdx = g_InterpSources.Load(int3(sampleIdx, sliceIdx, 0));
    if (srcIdx.x == sampleIdx && srcIdx.y == sampleIdx)
        return; // Already marched in Stage 5

    float4 sL = g_InScatterRW[uint2(srcIdx.x, sliceIdx)];
    float4 sR = g_InScatterRW[uint2(srcIdx.y, sliceIdx)];
    float span = float(max(srcIdx.y - srcIdx.x, 1u));
    float w = saturate(float(sampleIdx - srcIdx.x) / span);
    g_InScatterRW[uint2(sampleIdx, sliceIdx)] = lerp(sL, sR, w);
}

// ============================================================================
// Stage 7: VSEpipolarComposite & PSEpipolarComposite
// Depth-aware 2-slice / 4-tap bilateral unwrap & hardware Additive blend into rt_Generic_0!
// Bindless:
//   [0] = StructuredBuffer<float4> g_SliceEndpoints
//   [1] = Texture2D<float4>        g_CoordsDepth
//   [2] = Texture2D<float4>        g_InScatter
//   [3] = Texture2D<float4>        g_Position       (rt_Position)
//   [4] = Texture2D<float4>        g_Tonemap        (rt_LUM_pool[0])
// ============================================================================
struct VSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSEpipolarComposite(uint vid : SV_VertexID)
{
    VSOut o;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    o.uv = uv;
    return o;
}

float4 PSEpipolarComposite(VSOut i) : SV_Target0
{
    StructuredBuffer<float4> g_SliceEndpoints = ResourceDescriptorHeap[EPI_IDX(0)];
    Texture2D<float4>        g_CoordsDepth    = ResourceDescriptorHeap[EPI_IDX(1)];
    Texture2D<float4>        g_InScatter      = ResourceDescriptorHeap[EPI_IDX(2)];
    Texture2D<float4>        g_Position       = ResourceDescriptorHeap[EPI_IDX(3)];
    Texture2D<float4>        g_Tonemap        = ResourceDescriptorHeap[EPI_IDX(4)];

    uint numSlices  = vDims.x;
    uint numSamples = vDims.y;

    int2 maxPix = int2(vScreenParams.xy) - 1;
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), maxPix);
    float viewZ = g_Position.Load(int3(px, 0)).z;
    float maxRayDist = vCameraDir.w;
    bool  isSky = (viewZ <= 0.001f || isnan(viewZ) || isinf(viewZ));
    float pixDepth = isSky ? maxRayDist : clamp(viewZ, 0.05f, maxRayDist);

    // Map pixel P_ndc onto exact exit boundary B on [-1, 1]^2 (starting from P for full FP32 stability!)
    float2 P = UvToNdc(i.uv);
    float2 D;
    if (vSunScreenNdc.z > 0.5f)
    {
        D = vSunScreenNdc.xy;
    }
    else
    {
        D = P - vSunScreenNdc.xy;
        float lenSq = dot(D, D);
        D = (lenSq > 1e-10f) ? (D * rsqrt(lenSq)) : float2(1.0f, 0.0f);
    }

    float tx = (D.x >  1e-7f) ? (( 1.0f - P.x) / D.x) :
               (D.x < -1e-7f) ? ((-1.0f - P.x) / D.x) : 1e30f;
    float ty = (D.y >  1e-7f) ? (( 1.0f - P.y) / D.y) :
               (D.y < -1e-7f) ? ((-1.0f - P.y) / D.y) : 1e30f;
    float tExit = max(min(tx, ty), 0.0f);
    float2 B = clamp(P + D * tExit, float2(-1.0f, -1.0f), float2(1.0f, 1.0f));

    // Exact continuous perimeter parameter matching SliceIndexToBoundaryNdc (bottom=0, right=1, top=2, left=3)
    float edgeParam;
    if (tx < ty)
        edgeParam = (D.x > 0.0f) ? (1.0f + (B.y + 1.0f) * 0.5f) : (3.0f + (1.0f - B.y) * 0.5f);
    else
        edgeParam = (D.y > 0.0f) ? (2.0f + (1.0f - B.x) * 0.5f) : (0.0f + (B.x + 1.0f) * 0.5f);

    float sliceCoord = edgeParam * (float(numSlices) * 0.25f) - 0.5f;
    int   s0Raw = int(floor(sliceCoord));
    float fSlice = sliceCoord - float(s0Raw);
    uint  s0 = uint((s0Raw % int(numSlices) + int(numSlices)) % int(numSlices));
    uint  s1 = (s0 + 1u) % numSlices;

    uint  slices[2]   = { s0, s1 };
    float angW[2]     = { 1.0f - fSlice, fSlice };

    float3 sumScat = float3(0.0f, 0.0f, 0.0f);
    float  sumW    = 0.0f;

    [unroll]
    for (uint k = 0u; k < 2u; ++k)
    {
        uint s = slices[k];
        float4 ep = g_SliceEndpoints[s];
        if (ep.x < -1.0f)
            continue;

        float2 seg = ep.zw - ep.xy;
        float segLenSq = dot(seg, seg);
        float sampleT = (segLenSq > 1e-8f) ? saturate(dot(i.uv - ep.xy, seg) / segLenSq) : 0.0f;
        float fIdx = sampleT * float(numSamples - 1u);
        uint  i0 = min(uint(floor(fIdx)), numSamples - 1u);
        uint  i1 = min(i0 + 1u, numSamples - 1u);
        float fSamp = fIdx - float(i0);

        uint  sampIdx[2] = { i0, i1 };
        float sampW[2]   = { 1.0f - fSamp, fSamp };

        [unroll]
        for (uint j = 0u; j < 2u; ++j)
        {
            float4 cd = g_CoordsDepth.Load(int3(sampIdx[j], s, 0));
            if (cd.w <= 0.0f)
                continue;

            float3 scat = g_InScatter.Load(int3(sampIdx[j], s, 0)).rgb;
            bool tapSky = (cd.w < 0.75f);

            float wDepth;
            if (isSky != tapSky)
            {
                // Strong sky/geometry separation prevents bright sky shafts haloing foreground silhouettes
                wDepth = 0.015f;
            }
            else
            {
                float relDiff = abs(pixDepth - cd.z) / max(max(pixDepth, cd.z), 1.0f);
                wDepth = exp(-relDiff * 24.0f);
            }

            float w = angW[k] * sampW[j] * max(wDepth, 1e-5f);
            sumScat += scat * w;
            sumW    += w;
        }
    }

    float3 outScat = (sumW > 1e-5f) ? (sumScat / sumW) : float3(0.0f, 0.0f, 0.0f);

    // Match froxel_apply.ps eye-adaptation exposure scaling
    float rawTm = g_Tonemap.Load(int3(0, 0, 0)).x;
    float tmScale = (isnan(rawTm) || isinf(rawTm)) ? 1.0f : clamp(rawTm, 0.25f, 2.4f);
    outScat *= tmScale;

    // Subtle 8-bit SDR dither to keep smooth sunbeams band-free (gated so pure black indoor/occluded pixels stay exact 0.0 in HDR10 FP16)
    if (any(outScat > 1e-5f))
    {
        float dither = (EpiIGN(uint2(px), vSkyTransParams.w) - 0.5f) * (0.65f / 255.0f);
        outScat = max(outScat + dither, 0.0f);
    }

    if (any(isnan(outScat)) || any(isinf(outScat)))
        outScat = float3(0.0f, 0.0f, 0.0f);

    return float4(clamp(outScat, 0.0f, 32.0f), 0.0f);
}
