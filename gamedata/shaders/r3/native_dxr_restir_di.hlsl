// ============================================================================
// Native DX12 DXR 1.1 Spatiotemporal ReSTIR DI (SM 6.6 Inline RayQuery)
// ============================================================================
// Replaces per-light raster shadow maps + rt_dxr_lights for up to 64 shadowed
// dynamic point/spot lights with a 5-pass unbiased Spatiotemporal ReSTIR DI
// pipeline sharing the exact Atmos v2.69 / Classic direct BRDF from Wave 3.1a:
//   1. CSInitialRIS          - Stratified candidate RIS (<=32) + 1 initial vis ray
//   2. CSTemporalReuse       - Motion-vector bilateral reprojection + UID remap
//   3. CSSpatialReuseAndShade- Unbiased Pairwise MIS (0..5 neighbors) + 1 final vis ray
//   4. CSTemporalDenoise     - Bilateral 2x2 temporal SVGF + 3x3 variance clamp + moments
//   5. CSATrousApply         - Variance-guided 5x5 A-Trous (skipped under DLSS-RR)
//                              -> remodulate & add to rt_Accumulator + store prev G-Buffer

#define NATIVE_BINDLESS_CB_DEFINED
#define NATIVE_LIGHTING_CUSTOM_CB
#include "native_dxr_common.hlsli"
#include "native_direct_brdf.hlsli"

cbuffer RestirDiRootIndices : register(b0)
{
    uint g_tlasSrvIdx;
    uint g_posSrvIdx;
    uint g_colSrvIdx;
    uint g_mvSrvIdx;
    uint g_stbnSrvIdx;
    uint g_rtLightsSrvIdx;
    uint g_resPrevSrvIdx;     // Pass 2: prev reservoir SRV | Pass 3: cur reservoir SRV
    uint g_resCurUavIdx;      // Pass 1, 2: cur reservoir UAV
    uint g_prevGBufIdx;       // Pass 2, 4: prev G-Buffer SRV | Pass 5: prev G-Buffer UAV
    uint g_rawIdx;            // Pass 3: raw demodulated UAV | Pass 4: raw demodulated SRV
    uint g_histPrevSrvIdx;    // Pass 4: prev history SRV | Pass 5: cur history SRV
    uint g_histCurUavIdx;     // Pass 4: cur history UAV | Pass 5: rt_Accumulator UAV
    uint g_momentsPrevSrvIdx; // Pass 4: prev moments SRV | Pass 5: cur moments SRV
    uint g_momentsCurUavIdx;  // Pass 4: cur moments UAV
    uint g_smpLinearWrapIdx;
    uint g_smpLinearClampIdx;
};

cbuffer RestirDiPassCB : register(b1)
{
    row_major float4x4 mInvView;
    row_major float4x4 mPrevViewProj;
    float4 vProjParams;       // P00, P11, P20, P21
    float4 vScreenParams;     // W, H, 1/W, 1/H
    float4 vAtmosParams;      // x = specIntensity, y = specTintBlend, z = rainWetness, w = rainDensity
    uint4  vDims;             // x = width, y = height, z = lightCount, w = frameIndex
    uint4  vFlags;            // x = flags (bit0=stereo, bit1=dlssRR, bit2=histValid), y = spatialCount, z = quality, w = brdfFlags
    int4   vPrevToCurr[16];   // 64-entry previous-frame -> current-frame light slot remap (-1 = evict)
};

cbuffer RestirDiSceneCB : register(b2)
{
    DxrSceneCBData g_scene;
};

// 16-byte per-pixel ReSTIR DI reservoir
// lightSlotAndM packing:
//   bits  0..7 : lightSlot (0..63, 0xFF = empty)
//   bits  8..15: M (sample confidence count, clamped <= 20)
//   bits 16..23: quantized area-light sample U (0..255)
//   bits 24..31: quantized area-light sample V (0..255)
struct ReSTIRReservoirGPU
{
    uint  lightSlotAndM;
    float weightSum;
    float W;
    float pHat;
};

static const uint RESTIR_EMPTY_SLOT = 0xFFu;
static const uint RESTIR_MAX_LIGHTS = 64u;
static const uint RESTIR_MAX_CANDS  = 32u;

uint RestirPackMeta(uint slot, uint M, uint qU, uint qV)
{
    return (slot & 0xFFu)
         | ((min(M, 255u) & 0xFFu) << 8u)
         | ((qU & 0xFFu) << 16u)
         | ((qV & 0xFFu) << 24u);
}

uint RestirGetSlot(ReSTIRReservoirGPU r) { return r.lightSlotAndM & 0xFFu; }
uint RestirGetM(ReSTIRReservoirGPU r)    { return (r.lightSlotAndM >> 8u) & 0xFFu; }
uint RestirGetQU(ReSTIRReservoirGPU r)   { return (r.lightSlotAndM >> 16u) & 0xFFu; }
uint RestirGetQV(ReSTIRReservoirGPU r)   { return (r.lightSlotAndM >> 24u) & 0xFFu; }

ReSTIRReservoirGPU RestirMakeEmpty(uint M)
{
    ReSTIRReservoirGPU r;
    r.lightSlotAndM = RestirPackMeta(RESTIR_EMPTY_SLOT, M, 128u, 128u);
    r.weightSum = 0.0f;
    r.W = 0.0f;
    r.pHat = 0.0f;
    return r;
}

int RestirLookupPrevToCurr(uint prevSlot)
{
    if (prevSlot >= RESTIR_MAX_LIGHTS)
        return -1;
    return vPrevToCurr[prevSlot >> 2u][prevSlot & 3u];
}

uint RestirHash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

uint RestirInitRng(uint2 pix, uint frameIndex, uint salt)
{
    return RestirHash(pix.x * 1973u + pix.y * 9277u + frameIndex * 26699u + salt * 91193u);
}

float RestirRand01(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float RestirLuma(float3 rgb)
{
    return max(dot(rgb, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
}

SDirectParams RestirBuildDirectParams()
{
    SDirectParams p;
    p.flags         = vFlags.w;
    p.specIntensity = vAtmosParams.x;
    p.specTintBlend = vAtmosParams.y;
    p.rainWetness   = vAtmosParams.z;
    return p;
}

float3 RestirComputeDemodColor(SDirectMaterial mat)
{
    // Preserves high-frequency albedo texture detail across spatial filtering while
    // keeping dark dielectrics from amplifying specular noise when demodulated.
    return max(mat.albedo + mat.f0 * (1.0f - mat.metalness), float3(0.06f, 0.06f, 0.06f));
}

bool RestirLoadSurface(
    int2 pix,
    Texture2D<float4> posTex,
    Texture2D<float4> colTex,
    Texture2D<float4> mvTex,
    SDirectParams params,
    out float  outViewZ,
    out float3 outWorldPos,
    out float3 outWorldN,
    out float3 outWorldV,
    out float4 outMv,
    out SDirectMaterial outMat)
{
    outViewZ    = 0.0f;
    outWorldPos = float3(0.0f, 0.0f, 0.0f);
    outWorldN   = float3(0.0f, 1.0f, 0.0f);
    outWorldV   = float3(0.0f, 0.0f, 1.0f);
    outMv       = float4(0.0f, 0.0f, 0.0f, 0.0f);
    outMat      = (SDirectMaterial)0;

    float4 gpos = posTex.Load(int3(pix, 0));
    float viewZ = gpos.z;
    if (!(viewZ > 0.005f && viewZ <= 180.0f))
        return false;

    float4 mv = mvTex.Load(int3(pix, 0));
    if (NDB_IsHudTag(mv.b))
        return false;

    bool isStereo = (vFlags.x & 1u) != 0u;
    float2 uv = (float2(pix) + 0.5f) * vScreenParams.zw;
    float3 viewPos = DxrReconstructViewPos(uv, viewZ, vProjParams);
    float3 viewN   = NDB_UnpackGBufNormal(gpos.xy, isStereo);
    float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
    float3 worldN   = normalize(mul(float4(viewN, 0.0f), mInvView).xyz);
    float3 camPos   = mInvView[3].xyz;
    float3 toCam    = camPos - worldPos;
    float  toCamLenSq = dot(toCam, toCam);
    float3 worldV   = (toCamLenSq > 1e-8f) ? (toCam * rsqrt(toCamLenSq)) : float3(0.0f, 1.0f, 0.0f);

    SDirectSurface surf;
    surf.posView     = viewPos;
    surf.normalView  = viewN;
    surf.viewDir     = normalize(-viewPos);
    surf.albedoGloss = colTex.Load(int3(pix, 0));
    surf.mtl         = NDB_UnpackGBufMtl(gpos.w);
    surf.mvB         = mv.b;

    outViewZ    = viewZ;
    outWorldPos = worldPos;
    outWorldN   = worldN;
    outWorldV   = worldV;
    outMv       = mv;
    outMat      = NDB_DecodeSurfaceMaterial(surf, params);
    return true;
}

float3 RestirEvalLightBRDF(
    DxrWorldLightGPU L,
    float3 worldPos,
    float3 worldN,
    float3 worldV,
    SDirectMaterial mat,
    SDirectParams params)
{
    return NDB_EvalWorldPointSpotBRDF(
        L.posRange, L.colorType, L.dirCone, L.extra.x, L.extra.w,
        worldPos, worldN, worldV, mat, params);
}

// World-space invariant 3D sample point on the light emitter (sphere for point, disk for spot).
// Parameterized solely by (qU, qV) stored in the reservoir so temporal/spatial reuse preserves
// the exact validated emitter point with zero penumbra double-shadowing!
float3 RestirComputeLightTargetPos(DxrWorldLightGPU L, uint qU, uint qV)
{
    float u = (float(qU) + 0.5f) * (1.0f / 256.0f);
    float v = (float(qV) + 0.5f) * (1.0f / 256.0f);
    float srcRadius = max(L.extra.y, 0.05f);

    if (L.colorType.w > 0.5f)
    {
        float3 lT, lB;
        DxrBuildOrthonormalBasis(L.dirCone.xyz, lT, lB);
        float angle = u * 6.2831853f;
        float rad = sqrt(v) * srcRadius;
        float sA, cA;
        sincos(angle, sA, cA);
        return L.posRange.xyz + (lT * cA + lB * sA) * rad;
    }

    float z = 1.0f - 2.0f * u;
    float r = sqrt(max(1.0f - z * z, 0.0f));
    float phi = v * 6.2831853f;
    float sP, cP;
    sincos(phi, sP, cP);
    return L.posRange.xyz + float3(r * cP, z, r * sP) * srcRadius;
}

bool RestirTraceLightVisible(
    DxrWorldLightGPU L,
    uint qU,
    uint qV,
    float viewZ,
    float3 worldPos,
    float3 worldN,
    RaytracingAccelerationStructure tlas,
    SamplerState smpLinearWrap)
{
    float3 toCenter = L.posRange.xyz - worldPos;
    float distCenter = length(toCenter);
    const float endpointClear = 0.25f;
    if (distCenter <= endpointClear + 0.12f)
        return true;

    float3 lDir = toCenter / max(distCenter, 1e-4f);
    float3 targetPos = RestirComputeLightTargetPos(L, qU, qV);

    float grazing = 1.0f - saturate(dot(worldN, lDir));
    float nBias = (0.065f + 0.0025f * viewZ) * (1.0f + grazing * 1.5f);
    float3 origin = worldPos + worldN * nBias + lDir * 0.04f;
    float3 rayVec = targetPos - origin;
    float rayLen = length(rayVec);
    float traceMax = rayLen - endpointClear;
    if (traceMax <= 0.05f)
        return true;

    float hitT;
    bool occluded = DxrTraceShadowOccluded(
        tlas, origin, rayVec / max(rayLen, 1e-4f), 0.03f, traceMax, DXR_LIGHT_RAY_FLAGS,
        g_scene, smpLinearWrap, hitT);
    return !occluded;
}

// ============================================================================
// Pass 1: CSInitialRIS
//   Stratified candidate RIS over up to 32 lights + 1 initial visibility ray
// ============================================================================
[numthreads(8, 8, 1)]
void CSInitialRIS(uint3 id : SV_DispatchThreadID)
{
    uint width  = vDims.x;
    uint height = vDims.y;
    if (id.x >= width || id.y >= height)
        return;

    uint pixelIdx = id.y * width + id.x;
    RWStructuredBuffer<ReSTIRReservoirGPU> resOut = ResourceDescriptorHeap[g_resCurUavIdx];

    uint lightCount = min(vDims.z, RESTIR_MAX_LIGHTS);
    if (lightCount == 0u)
    {
        resOut[pixelIdx] = RestirMakeEmpty(0u);
        return;
    }

    Texture2D<float4> posTex = ResourceDescriptorHeap[g_posSrvIdx];
    Texture2D<float4> colTex = ResourceDescriptorHeap[g_colSrvIdx];
    Texture2D<float4> mvTex  = ResourceDescriptorHeap[g_mvSrvIdx];
    SDirectParams params = RestirBuildDirectParams();

    float viewZ;
    float3 worldPos, worldN, worldV;
    float4 mv;
    SDirectMaterial mat;
    if (!RestirLoadSurface(int2(id.xy), posTex, colTex, mvTex, params, viewZ, worldPos, worldN, worldV, mv, mat))
    {
        resOut[pixelIdx] = RestirMakeEmpty(0u);
        return;
    }

    StructuredBuffer<DxrWorldLightGPU> lights = ResourceDescriptorHeap[g_rtLightsSrvIdx];
    Texture3D<float4> stbnTex = ResourceDescriptorHeap[g_stbnSrvIdx];
    uint frameIndex = vDims.w;
    float4 stbn = stbnTex.Load(int4(id.x & 31u, id.y & 31u, frameIndex & 63u, 0));
    uint rng = RestirInitRng(id.xy, frameIndex, 1u);

    uint  selectedSlot = RESTIR_EMPTY_SLOT;
    float selectedPHat = 0.0f;
    float weightSum    = 0.0f;

    if (lightCount <= RESTIR_MAX_CANDS)
    {
        // Deterministic evaluation of all active lights (zero candidate variance!)
        [loop]
        for (uint li = 0u; li < lightCount; ++li)
        {
            float3 brdf = RestirEvalLightBRDF(lights[li], worldPos, worldN, worldV, mat, params);
            float pHat = RestirLuma(brdf);
            if (pHat <= 1e-6f)
                continue;

            weightSum += pHat;
            float u = (li == 0u) ? stbn.w : RestirRand01(rng);
            if (u * weightSum < pHat)
            {
                selectedSlot = li;
                selectedPHat = pHat;
            }
        }
    }
    else
    {
        // Exact stratified partition of [0, lightCount) into 32 disjoint strata
        [loop]
        for (uint s = 0u; s < RESTIR_MAX_CANDS; ++s)
        {
            uint startIdx = (s * lightCount) / RESTIR_MAX_CANDS;
            uint endIdx   = ((s + 1u) * lightCount) / RESTIR_MAX_CANDS;
            uint strataN  = max(endIdx - startIdx, 1u);
            float uStrat  = (s == 0u) ? stbn.z : RestirRand01(rng);
            uint li       = min(startIdx + uint(uStrat * float(strataN)), endIdx - 1u);

            float3 brdf = RestirEvalLightBRDF(lights[li], worldPos, worldN, worldV, mat, params);
            float pHat = RestirLuma(brdf);
            if (pHat <= 1e-6f)
                continue;

            float w = pHat * float(strataN);
            weightSum += w;
            float uPick = (s == 0u) ? stbn.w : RestirRand01(rng);
            if (uPick * weightSum < w)
            {
                selectedSlot = li;
                selectedPHat = pHat;
            }
        }
    }

    uint qU = uint(clamp(stbn.x * 255.0f, 0.0f, 255.0f));
    uint qV = uint(clamp(stbn.y * 255.0f, 0.0f, 255.0f));
    float W = (selectedSlot != RESTIR_EMPTY_SLOT && selectedPHat > 1e-6f)
        ? clamp(weightSum / selectedPHat, 0.0f, 64.0f)
        : 0.0f;

    // 1 initial visibility ray to kill lights behind walls before temporal/spatial reuse
    if (selectedSlot != RESTIR_EMPTY_SLOT && W > 0.0f)
    {
        RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g_tlasSrvIdx];
        SamplerState smpLinearWrap = SamplerDescriptorHeap[g_smpLinearWrapIdx];
        bool vis = RestirTraceLightVisible(
            lights[selectedSlot], qU, qV, viewZ, worldPos, worldN, tlas, smpLinearWrap);
        if (!vis)
        {
            W = 0.0f;
            weightSum = 0.0f;
        }
    }

    ReSTIRReservoirGPU outRes;
    outRes.lightSlotAndM = RestirPackMeta(selectedSlot, 1u, qU, qV);
    outRes.weightSum     = (W > 0.0f) ? (selectedPHat * W) : 0.0f;
    outRes.W             = W;
    outRes.pHat          = selectedPHat;
    resOut[pixelIdx]     = outRes;
}

// ============================================================================
// Pass 2: CSTemporalReuse
//   Motion-vector reprojection + bilateral G-Buffer check + UID remap + MIS
// ============================================================================
[numthreads(8, 8, 1)]
void CSTemporalReuse(uint3 id : SV_DispatchThreadID)
{
    uint width  = vDims.x;
    uint height = vDims.y;
    if (id.x >= width || id.y >= height)
        return;

    bool histValid = (vFlags.x & 4u) != 0u;
    if (!histValid)
        return;

    uint lightCount = min(vDims.z, RESTIR_MAX_LIGHTS);
    if (lightCount == 0u)
        return;

    Texture2D<float4> posTex = ResourceDescriptorHeap[g_posSrvIdx];
    Texture2D<float4> colTex = ResourceDescriptorHeap[g_colSrvIdx];
    Texture2D<float4> mvTex  = ResourceDescriptorHeap[g_mvSrvIdx];
    SDirectParams params = RestirBuildDirectParams();

    float viewZ;
    float3 worldPos, worldN, worldV;
    float4 mv;
    SDirectMaterial mat;
    if (!RestirLoadSurface(int2(id.xy), posTex, colTex, mvTex, params, viewZ, worldPos, worldN, worldV, mv, mat))
        return;

    bool isSkinned = DxrIsSkinnedTag(mv.b);
    float2 uv = (float2(id.xy) + 0.5f) * vScreenParams.zw;
    float2 prevUv;
    float prevExpectedZ;
    if (!DxrComputePrevUV(uv, mv.xy, worldPos, mPrevViewProj, prevUv, prevExpectedZ))
        return;

    int2 prevPix = int2(floor(prevUv * vScreenParams.xy));
    if (prevPix.x < 0 || prevPix.y < 0 || prevPix.x >= int(width) || prevPix.y >= int(height))
        return;

    Texture2D<uint2> prevGBufTex = ResourceDescriptorHeap[g_prevGBufIdx];
    uint2 prevG = prevGBufTex.Load(int3(prevPix, 0));
    uint prevFlags = prevG.x >> 16u;
    if ((prevFlags & 8u) == 0u || (prevFlags & 1u) != 0u) // require valid non-HUD surface
        return;

    float prevZ = f16tof32(prevG.x & 0xFFFFu);
    float zTol = max(0.08f, prevExpectedZ * (isSkinned ? 0.08f : 0.05f));
    if (prevZ <= 0.005f || abs(prevZ - prevExpectedZ) > zTol)
        return;

    float3 prevWorldN = DxrUnpackOctNormal(prevG.y);
    if (dot(worldN, prevWorldN) < 0.85f)
        return;

    StructuredBuffer<ReSTIRReservoirGPU>   resPrevBuf = ResourceDescriptorHeap[g_resPrevSrvIdx];
    RWStructuredBuffer<ReSTIRReservoirGPU> resCurBuf  = ResourceDescriptorHeap[g_resCurUavIdx];

    uint curIdx  = id.y * width + id.x;
    uint prevIdx = uint(prevPix.y) * width + uint(prevPix.x);

    ReSTIRReservoirGPU cur  = resCurBuf[curIdx];
    ReSTIRReservoirGPU prev = resPrevBuf[prevIdx];

    uint maxHistM = isSkinned ? 8u : 20u;
    uint prevM = min(RestirGetM(prev), maxHistM);
    if (prevM == 0u)
        return;

    uint prevSlotRaw = RestirGetSlot(prev);
    int remappedSlot = -1;
    if (prevSlotRaw != RESTIR_EMPTY_SLOT)
    {
        remappedSlot = RestirLookupPrevToCurr(prevSlotRaw);
        if (remappedSlot < 0 || uint(remappedSlot) >= lightCount)
            return; // Light removed, teleported, or drastically resized -> evict!
    }

    StructuredBuffer<DxrWorldLightGPU> lights = ResourceDescriptorHeap[g_rtLightsSrvIdx];

    uint  curSlot = RestirGetSlot(cur);
    uint  curM    = max(RestirGetM(cur), 1u);
    float curPHat = cur.pHat;
    float curW    = cur.W;

    float prevPHatAtCur = 0.0f;
    if (remappedSlot >= 0 && prev.W > 0.0f)
    {
        float3 brdf = RestirEvalLightBRDF(lights[uint(remappedSlot)], worldPos, worldN, worldV, mat, params);
        prevPHatAtCur = RestirLuma(brdf);
    }

    // Prevent stale empty history (e.g. a light just switched on) from diluting a newly lit pixel
    if (prevSlotRaw == RESTIR_EMPTY_SLOT && curW > 0.0f)
        prevM = min(prevM, 2u);

    // Unbiased balance-heuristic MIS temporal combination
    float wCur  = (curW > 0.0f) ? (curPHat * curW * float(curM)) : 0.0f;
    float wPrev = (prevPHatAtCur > 0.0f && prev.W > 0.0f) ? (prevPHatAtCur * prev.W * float(prevM)) : 0.0f;
    float wTotal = wCur + wPrev;

    uint rng = RestirInitRng(id.xy, vDims.w, 2u);
    bool pickPrev = (wPrev > 0.0f) && (wCur <= 0.0f || (RestirRand01(rng) * wTotal < wPrev));

    uint  outSlot = pickPrev ? uint(remappedSlot) : curSlot;
    uint  outQU   = pickPrev ? RestirGetQU(prev)  : RestirGetQU(cur);
    uint  outQV   = pickPrev ? RestirGetQV(prev)  : RestirGetQV(cur);
    float outPHat = pickPrev ? prevPHatAtCur      : curPHat;
    uint  outM    = min(curM + prevM, maxHistM);

    float denom = outPHat * float(curM + prevM);
    float outW  = (outSlot != RESTIR_EMPTY_SLOT && denom > 1e-6f)
        ? clamp(wTotal / denom, 0.0f, 64.0f)
        : 0.0f;

    ReSTIRReservoirGPU outRes;
    outRes.lightSlotAndM = RestirPackMeta(outSlot, outM, outQU, outQV);
    outRes.weightSum     = outPHat * outW * float(outM);
    outRes.W             = outW;
    outRes.pHat          = outPHat;
    resCurBuf[curIdx]    = outRes;
}

// ============================================================================
// Pass 3: CSSpatialReuseAndShade
//   Unbiased Pairwise MIS across K (0..5) STBN-rotated disk neighbors
//   + 1 final visibility shadow ray + demodulated radiance -> m_dynLightRawTex
// ============================================================================
[numthreads(8, 8, 1)]
void CSSpatialReuseAndShade(uint3 id : SV_DispatchThreadID)
{
    uint width  = vDims.x;
    uint height = vDims.y;
    if (id.x >= width || id.y >= height)
        return;

    RWTexture2D<float4> rawOut = ResourceDescriptorHeap[g_rawIdx];
    uint lightCount = min(vDims.z, RESTIR_MAX_LIGHTS);
    if (lightCount == 0u)
    {
        rawOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    Texture2D<float4> posTex = ResourceDescriptorHeap[g_posSrvIdx];
    Texture2D<float4> colTex = ResourceDescriptorHeap[g_colSrvIdx];
    Texture2D<float4> mvTex  = ResourceDescriptorHeap[g_mvSrvIdx];
    SDirectParams params = RestirBuildDirectParams();

    float viewZ;
    float3 worldPos, worldN, worldV;
    float4 mv;
    SDirectMaterial mat;
    if (!RestirLoadSurface(int2(id.xy), posTex, colTex, mvTex, params, viewZ, worldPos, worldN, worldV, mv, mat))
    {
        rawOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    StructuredBuffer<ReSTIRReservoirGPU> resBuf = ResourceDescriptorHeap[g_resPrevSrvIdx];
    StructuredBuffer<DxrWorldLightGPU>   lights = ResourceDescriptorHeap[g_rtLightsSrvIdx];

    uint curIdx = id.y * width + id.x;
    ReSTIRReservoirGPU rc = resBuf[curIdx];

    uint  cSlot = RestirGetSlot(rc);
    uint  cM    = max(RestirGetM(rc), 1u);
    float cPHat = rc.pHat;
    float cW    = rc.W;
    uint  cQU   = RestirGetQU(rc);
    uint  cQV   = RestirGetQV(rc);

    uint finalSlot = cSlot;
    uint finalQU   = cQU;
    uint finalQV   = cQV;
    float finalW   = cW;

    uint spatialK = min(vFlags.y, 5u);
    if (spatialK > 0u)
    {
        bool isSkinned = DxrIsSkinnedTag(mv.b);
        float radius = isSkinned ? 12.0f : 20.0f;
        uint maxNighM = isSkinned ? 8u : 20u;

        Texture3D<float4> stbnTex = ResourceDescriptorHeap[g_stbnSrvIdx];
        float4 stbn = stbnTex.Load(int4(id.x & 31u, id.y & 31u, (vDims.w + 17u) & 63u, 0));
        float baseAngle = stbn.x * 6.2831853f;
        uint rng = RestirInitRng(id.xy, vDims.w, 3u);

        // First collect valid bilateral neighbors so Pairwise MIS uses exact valid count k
        int2  validPix[5];
        float validNViewZ[5];
        float3 validNWPos[5];
        float3 validNWNorm[5];
        float3 validNWView[5];
        SDirectMaterial validNMat[5];
        uint  validCount = 0u;

        float zTol = max(0.08f, viewZ * (isSkinned ? 0.08f : 0.06f));
        [loop]
        for (uint j = 0u; j < spatialK; ++j)
        {
            float jitterR = (j == 0u) ? stbn.y : RestirRand01(rng);
            float fracR = sqrt((float(j) + 0.35f + jitterR * 0.55f) / float(spatialK));
            float ang = baseAngle + float(j) * 2.39996323f;
            float sA, cA;
            sincos(ang, sA, cA);
            int2 nPix = int2(id.xy) + int2(round(float2(cA, sA) * (fracR * radius)));
            if (nPix.x < 0 || nPix.y < 0 || nPix.x >= int(width) || nPix.y >= int(height))
                continue;
            if (nPix.x == int(id.x) && nPix.y == int(id.y))
                continue;

            float nZ;
            float3 nWPos, nWNorm, nWView;
            float4 nMv;
            SDirectMaterial nMat;
            if (!RestirLoadSurface(nPix, posTex, colTex, mvTex, params, nZ, nWPos, nWNorm, nWView, nMv, nMat))
                continue;
            if (abs(nZ - viewZ) > zTol || dot(worldN, nWNorm) < 0.85f)
                continue;

            validPix[validCount]    = nPix;
            validNViewZ[validCount] = nZ;
            validNWPos[validCount]  = nWPos;
            validNWNorm[validCount] = nWNorm;
            validNWView[validCount] = nWView;
            validNMat[validCount]   = nMat;
            ++validCount;
        }

        if (validCount > 0u)
        {
            float invK = 1.0f / float(validCount);
            float fK   = float(validCount);
            float fMc  = float(cM);

            uint  selSlot = RESTIR_EMPTY_SLOT;
            uint  selQU   = 128u;
            uint  selQV   = 128u;
            float selPHat = 0.0f;
            float combWSum = 0.0f;
            float canonicalMisSum = 0.0f;

            [loop]
            for (uint i = 0u; i < validCount; ++i)
            {
                int2 nPix = validPix[i];
                ReSTIRReservoirGPU rj = resBuf[uint(nPix.y) * width + uint(nPix.x)];
                uint jM = min(RestirGetM(rj), maxNighM);
                if (jM == 0u)
                {
                    canonicalMisSum += invK;
                    continue;
                }
                float fMj = float(jM);

                // Canonical MIS term paired against neighbor j
                float pHatCAtJ = 0.0f;
                if (cSlot != RESTIR_EMPTY_SLOT && cSlot < lightCount && cPHat > 1e-6f)
                {
                    float3 brdfCJ = RestirEvalLightBRDF(
                        lights[cSlot], validNWPos[i], validNWNorm[i], validNWView[i], validNMat[i], params);
                    pHatCAtJ = RestirLuma(brdfCJ);
                }
                float denomC = fMc * cPHat + fK * fMj * pHatCAtJ;
                canonicalMisSum += (denomC > 1e-7f) ? (invK * (fMc * cPHat) / denomC) : invK;

                // Neighbor j contribution paired against canonical c
                uint jSlot = RestirGetSlot(rj);
                if (jSlot != RESTIR_EMPTY_SLOT && jSlot < lightCount && rj.W > 0.0f)
                {
                    float3 brdfJC = RestirEvalLightBRDF(
                        lights[jSlot], worldPos, worldN, worldV, mat, params);
                    float pHatJAtC = RestirLuma(brdfJC);
                    if (pHatJAtC > 1e-6f)
                    {
                        float denomJ = fMc * pHatJAtC + fK * fMj * rj.pHat;
                        float mJ = (denomJ > 1e-7f) ? ((fMj * rj.pHat) / denomJ) : 0.0f;
                        float wJ = mJ * pHatJAtC * rj.W;
                        if (wJ > 0.0f)
                        {
                            combWSum += wJ;
                            if (RestirRand01(rng) * combWSum < wJ)
                            {
                                selSlot = jSlot;
                                selQU   = RestirGetQU(rj);
                                selQV   = RestirGetQV(rj);
                                selPHat = pHatJAtC;
                            }
                        }
                    }
                }
            }

            // Combine canonical sample with its exact Pairwise MIS weight
            if (cSlot != RESTIR_EMPTY_SLOT && cSlot < lightCount && cW > 0.0f && cPHat > 1e-6f)
            {
                float wC = canonicalMisSum * cPHat * cW;
                if (wC > 0.0f)
                {
                    combWSum += wC;
                    if (selSlot == RESTIR_EMPTY_SLOT || (RestirRand01(rng) * combWSum < wC))
                    {
                        selSlot = cSlot;
                        selQU   = cQU;
                        selQV   = cQV;
                        selPHat = cPHat;
                    }
                }
            }

            finalSlot = selSlot;
            finalQU   = selQU;
            finalQV   = selQV;
            finalW    = (selSlot != RESTIR_EMPTY_SLOT && selPHat > 1e-6f)
                ? clamp(combWSum / selPHat, 0.0f, 64.0f)
                : 0.0f;
        }
    }

    float3 demodRad = float3(0.0f, 0.0f, 0.0f);
    if (finalSlot != RESTIR_EMPTY_SLOT && finalSlot < lightCount && finalW > 0.0f)
    {
        RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g_tlasSrvIdx];
        SamplerState smpLinearWrap = SamplerDescriptorHeap[g_smpLinearWrapIdx];

        DxrWorldLightGPU L = lights[finalSlot];
        bool vis = RestirTraceLightVisible(L, finalQU, finalQV, viewZ, worldPos, worldN, tlas, smpLinearWrap);
        if (vis)
        {
            float3 directRgb = RestirEvalLightBRDF(L, worldPos, worldN, worldV, mat, params) * finalW;
            float3 demodAlbedo = RestirComputeDemodColor(mat);
            demodRad = directRgb / demodAlbedo;

            // Firefly clamp on demodulated radiance (prevents specular spikes from poisoning SVGF/moments)
            float lum = RestirLuma(demodRad);
            if (lum > 12.0f)
                demodRad *= (12.0f / lum);
            if (any(isnan(demodRad)) || any(isinf(demodRad)))
                demodRad = float3(0.0f, 0.0f, 0.0f);
        }
    }

    rawOut[id.xy] = float4(max(demodRad, 0.0f), 1.0f);
}

// ============================================================================
// Pass 4: CSTemporalDenoise
//   Manual 2x2 bilateral reprojection + 3x3 variance clamp + luminance moments
// ============================================================================
[numthreads(8, 8, 1)]
void CSTemporalDenoise(uint3 id : SV_DispatchThreadID)
{
    uint width  = vDims.x;
    uint height = vDims.y;
    if (id.x >= width || id.y >= height)
        return;

    RWTexture2D<float4> histOut    = ResourceDescriptorHeap[g_histCurUavIdx];
    RWTexture2D<float2> momentsOut = ResourceDescriptorHeap[g_momentsCurUavIdx];

    Texture2D<float4> rawTex = ResourceDescriptorHeap[g_rawIdx];
    float4 centerRaw = rawTex.Load(int3(id.xy, 0));
    if (centerRaw.a < 0.5f)
    {
        histOut[id.xy]    = float4(0.0f, 0.0f, 0.0f, 0.0f);
        momentsOut[id.xy] = float2(0.0f, 0.0f);
        return;
    }

    Texture2D<float4> posTex = ResourceDescriptorHeap[g_posSrvIdx];
    float4 gpos = posTex.Load(int3(id.xy, 0));
    float centerZ = gpos.z;
    if (!(centerZ > 0.005f && centerZ <= 180.0f))
    {
        histOut[id.xy]    = float4(0.0f, 0.0f, 0.0f, 0.0f);
        momentsOut[id.xy] = float2(0.0f, 0.0f);
        return;
    }

    Texture2D<float4> mvTex = ResourceDescriptorHeap[g_mvSrvIdx];
    float4 mv = mvTex.Load(int3(id.xy, 0));
    if (NDB_IsHudTag(mv.b))
    {
        histOut[id.xy]    = float4(0.0f, 0.0f, 0.0f, 0.0f);
        momentsOut[id.xy] = float2(0.0f, 0.0f);
        return;
    }

    const bool isStereo  = (vFlags.x & 1u) != 0u;
    const bool dlssRR    = (vFlags.x & 2u) != 0u;
    const bool histValid = (vFlags.x & 4u) != 0u;
    const bool isSkinned = DxrIsSkinnedTag(mv.b);

    float rawLum = RestirLuma(centerRaw.rgb);
    float3 outRad = centerRaw.rgb;
    float  outHistLen = 1.0f;
    float  outM1 = rawLum;
    float  outM2 = rawLum * rawLum;

    if (histValid)
    {
        float2 uv = (float2(id.xy) + 0.5f) * vScreenParams.zw;
        float3 viewPos  = DxrReconstructViewPos(uv, centerZ, vProjParams);
        float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
        float3 viewN    = NDB_UnpackGBufNormal(gpos.xy, isStereo);
        float3 worldN   = normalize(mul(float4(viewN, 0.0f), mInvView).xyz);

        float2 prevUv;
        float prevExpectedZ;
        if (DxrComputePrevUV(uv, mv.xy, worldPos, mPrevViewProj, prevUv, prevExpectedZ))
        {
            Texture2D<uint2>  prevGBufTex = ResourceDescriptorHeap[g_prevGBufIdx];
            Texture2D<float4> histPrevTex = ResourceDescriptorHeap[g_histPrevSrvIdx];
            Texture2D<float2> momPrevTex  = ResourceDescriptorHeap[g_momentsPrevSrvIdx];

            float2 prevF = prevUv * vScreenParams.xy - 0.5f;
            int2   baseP = int2(floor(prevF));
            float2 fracP = saturate(prevF - float2(baseP));
            float  bW[4] = {
                (1.0f - fracP.x) * (1.0f - fracP.y),
                fracP.x          * (1.0f - fracP.y),
                (1.0f - fracP.x) * fracP.y,
                fracP.x          * fracP.y
            };
            static const int2 kOff[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };

            float hTol = max(0.08f, prevExpectedZ * (isSkinned ? 0.075f : 0.050f));
            float3 accHist = float3(0.0f, 0.0f, 0.0f);
            float  accLen  = 0.0f;
            float2 accMom  = float2(0.0f, 0.0f);
            float  wSum    = 0.0f;

            [unroll]
            for (uint t = 0u; t < 4u; ++t)
            {
                int2 p = baseP + kOff[t];
                if (p.x < 0 || p.y < 0 || p.x >= int(width) || p.y >= int(height))
                    continue;
                uint2 pg = prevGBufTex.Load(int3(p, 0));
                uint pFlags = pg.x >> 16u;
                if ((pFlags & 8u) == 0u || (pFlags & 1u) != 0u)
                    continue;
                float pz = f16tof32(pg.x & 0xFFFFu);
                if (pz <= 0.005f || abs(pz - prevExpectedZ) > hTol)
                    continue;
                float3 pWN = DxrUnpackOctNormal(pg.y);
                if (dot(worldN, pWN) < 0.85f)
                    continue;

                float4 hVal = histPrevTex.Load(int3(p, 0));
                if (hVal.a <= 0.001f)
                    continue;
                float2 mVal = momPrevTex.Load(int3(p, 0));
                float w = bW[t];
                accHist += hVal.rgb * w;
                accLen  += hVal.a   * w;
                accMom  += mVal     * w;
                wSum    += w;
            }

            if (wSum > 1e-4f)
            {
                float invW = 1.0f / wSum;
                float3 prevRad = accHist * invW;
                float  prevLen = accLen  * invW;
                float2 prevMom = accMom  * invW;

                // 3x3 raw neighborhood variance clamp for responsive firefly-free lighting changes
                float3 m1 = float3(0.0f, 0.0f, 0.0f);
                float3 m2 = float3(0.0f, 0.0f, 0.0f);
                float  wN = 0.0f;
                int2 maxCoord = int2(int(width) - 1, int(height) - 1);
                float zClampTol = max(0.08f, centerZ * 0.04f);

                [unroll]
                for (int dy = -1; dy <= 1; ++dy)
                {
                    [unroll]
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        int2 p = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), maxCoord);
                        float4 sRaw = rawTex.Load(int3(p, 0));
                        if (sRaw.a < 0.5f)
                            continue;
                        float sz = posTex.Load(int3(p, 0)).z;
                        if (sz > 0.005f && abs(sz - centerZ) < zClampTol)
                        {
                            m1 += sRaw.rgb;
                            m2 += sRaw.rgb * sRaw.rgb;
                            wN += 1.0f;
                        }
                    }
                }

                float3 mean   = (wN > 0.5f) ? (m1 / wN) : centerRaw.rgb;
                float3 stdDev = sqrt(max((wN > 0.5f ? (m2 / wN) : (centerRaw.rgb * centerRaw.rgb)) - mean * mean, 0.0f));
                float sigma   = isSkinned ? 1.50f : 2.00f;
                float3 cMin   = max(mean - sigma * stdDev - 0.02f, 0.0f);
                float3 cMax   = mean + sigma * stdDev + 0.05f;
                float3 clampedHist = clamp(prevRad, cMin, cMax);

                outHistLen = min(prevLen + 1.0f, isSkinned ? 8.0f : 16.0f);
                float maxBlend = dlssRR
                    ? (isSkinned ? 0.45f : 0.55f)
                    : (isSkinned ? 0.72f : 0.88f);
                float blend = min(1.0f - (1.0f / max(outHistLen, 1.0f)), maxBlend);
                outRad = lerp(centerRaw.rgb, clampedHist, blend);

                float momBlend = min(1.0f - (1.0f / max(outHistLen, 1.0f)), dlssRR ? 0.55f : 0.85f);
                outM1 = lerp(rawLum, prevMom.x, momBlend);
                outM2 = lerp(rawLum * rawLum, prevMom.y, momBlend);
            }
        }
    }

    histOut[id.xy]    = float4(max(outRad, 0.0f), outHistLen);
    momentsOut[id.xy] = float2(max(outM1, 0.0f), max(outM2, 0.0f));
}

// ============================================================================
// Pass 5: CSATrousApply
//   - DLSS-RR ON : skip spatial A-Trous blur completely -> direct remodulate
//   - SVGF       : variance-guided 5x5 edge-stopping A-Trous -> remodulate
//   - Additive write into rt_Accumulator UAV (preserving accum.a!)
//   - Always stores current frame compact G-Buffer into m_restirPrevGBufTex
// ============================================================================
[numthreads(8, 8, 1)]
void CSATrousApply(uint3 id : SV_DispatchThreadID)
{
    uint width  = vDims.x;
    uint height = vDims.y;
    if (id.x >= width || id.y >= height)
        return;

    RWTexture2D<uint2> prevGBufOut = ResourceDescriptorHeap[g_prevGBufIdx];
    Texture2D<float4>  posTex      = ResourceDescriptorHeap[g_posSrvIdx];

    float4 gpos = posTex.Load(int3(id.xy, 0));
    float centerZ = gpos.z;
    if (!(centerZ > 0.005f && centerZ <= 180.0f))
    {
        prevGBufOut[id.xy] = uint2(0u, 0u);
        return;
    }

    const bool isStereo = (vFlags.x & 1u) != 0u;
    const bool dlssRR   = (vFlags.x & 2u) != 0u;

    Texture2D<float4> mvTex = ResourceDescriptorHeap[g_mvSrvIdx];
    float4 mv = mvTex.Load(int3(id.xy, 0));
    bool isHud     = NDB_IsHudTag(mv.b);
    bool isSkinned = DxrIsSkinnedTag(mv.b);
    float mtl      = NDB_UnpackGBufMtl(gpos.w);
    bool isFlora   = NDB_IsFloraMtl(mtl) || NDB_IsAtmosFloraTag(mv.b);

    float3 centerViewN  = NDB_UnpackGBufNormal(gpos.xy, isStereo);
    float3 centerWorldN = normalize(mul(float4(centerViewN, 0.0f), mInvView).xyz);

    // Store current frame's compact G-Buffer for NEXT frame's Pass 2 & Pass 4
    uint gFlags = 8u | (isHud ? 1u : 0u) | (isSkinned ? 2u : 0u) | (isFlora ? 4u : 0u);
    prevGBufOut[id.xy] = uint2((f32tof16(centerZ) & 0xFFFFu) | (gFlags << 16u), DxrPackOctNormal(centerWorldN));

    if (isHud)
        return;

    Texture2D<float4> histTex = ResourceDescriptorHeap[g_histPrevSrvIdx];
    float4 centerHist = histTex.Load(int3(id.xy, 0));
    if (centerHist.a <= 0.001f)
        return;

    float3 filteredDemod = centerHist.rgb;

    if (!dlssRR)
    {
        Texture2D<float2> momTex = ResourceDescriptorHeap[g_momentsPrevSrvIdx];
        float2 moments = momTex.Load(int3(id.xy, 0));
        float variance = max(moments.y - moments.x * moments.x, 0.0f);
        if (centerHist.a < 4.0f)
            variance = max(variance, 0.12f * (1.0f - centerHist.a * 0.25f));

        // Variance-guided 5x5 edge-stopping A-Trous filter (skip when already converged & clean)
        if (variance > 1e-4f || centerHist.a < 4.0f)
        {
            static const float kKern[5] = { 1.0f / 16.0f, 1.0f / 4.0f, 3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f };
            float zTol = max(0.05f, centerZ * 0.025f);
            float invZTolSq = 1.0f / (zTol * zTol);
            float centerLum = RestirLuma(centerHist.rgb);
            float phiLum = max(2.5f * sqrt(variance + 1e-5f), 0.05f);
            int2 maxCoord = int2(int(width) - 1, int(height) - 1);

            float3 sum = float3(0.0f, 0.0f, 0.0f);
            float  wSum = 0.0f;

            [unroll]
            for (int dy = -2; dy <= 2; ++dy)
            {
                float ky = kKern[dy + 2];
                [unroll]
                for (int dx = -2; dx <= 2; ++dx)
                {
                    float kw = ky * kKern[dx + 2];
                    int2 p = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), maxCoord);
                    float4 sH = histTex.Load(int3(p, 0));
                    if (sH.a <= 0.001f)
                        continue;

                    if (dx == 0 && dy == 0)
                    {
                        sum  += sH.rgb * kw;
                        wSum += kw;
                        continue;
                    }

                    float4 np = posTex.Load(int3(p, 0));
                    if (!(np.z > 0.005f && np.z <= 180.0f))
                        continue;

                    float dz = np.z - centerZ;
                    float wZ = exp(-(dz * dz) * invZTolSq);
                    float3 sN = NDB_UnpackGBufNormal(np.xy, isStereo);
                    float wN = pow(saturate(dot(centerViewN, sN)), 16.0f);
                    float sLum = RestirLuma(sH.rgb);
                    float wL = exp(-abs(sLum - centerLum) / phiLum);

                    float w = kw * wZ * wN * wL;
                    sum  += sH.rgb * w;
                    wSum += w;
                }
            }

            if (wSum > 1e-5f)
                filteredDemod = sum / wSum;
        }
    }

    if (max(filteredDemod.r, max(filteredDemod.g, filteredDemod.b)) <= 1e-5f)
        return;

    // Remodulate by exact same demodulation color used in Pass 3
    Texture2D<float4> colTex = ResourceDescriptorHeap[g_colSrvIdx];
    SDirectSurface surf;
    surf.posView     = float3(0.0f, 0.0f, centerZ);
    surf.normalView  = centerViewN;
    surf.viewDir     = float3(0.0f, 0.0f, -1.0f);
    surf.albedoGloss = colTex.Load(int3(id.xy, 0));
    surf.mtl         = mtl;
    surf.mvB         = mv.b;
    SDirectMaterial mat = NDB_DecodeSurfaceMaterial(surf, RestirBuildDirectParams());

    float3 finalRgb = filteredDemod * RestirComputeDemodColor(mat);
    if (any(isnan(finalRgb)) || any(isinf(finalRgb)))
        return;
    finalRgb = clamp(finalRgb, 0.0f, 16.0f);
    if (max(finalRgb.r, max(finalRgb.g, finalRgb.b)) <= 1e-5f)
        return;

    RWTexture2D<float4> accumTex = ResourceDescriptorHeap[g_histCurUavIdx];
    float4 curAccum = accumTex[id.xy];
    accumTex[id.xy] = float4(curAccum.rgb + finalRgb, curAccum.a);
}
