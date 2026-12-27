// ============================================================================
// NextRay-Engine — Wave 5.3d (Part D.3): Post-Upscale Gravitational Anomaly
// Lensing (`MisterPrada/singularity`, clean-room SM 6.6 Bindless on RootSig B)
// ============================================================================
// Entry Points:
//   VSGravLens             : Instanced screen-space AABB quad per visible anomaly
//   PSGravLens             : Symplectic velocity-Verlet geodesic lensing (1 RT)
//   PSGravLensWithFgMask   : Same + stamps Einstein-ring mask into rt_fg_mask.a
//   CSGravLensInvalidateMV : Replaces distorted background MVs inside anomaly
//                            rings with rigid anomaly-sphere reprojection MVs
//
// RootSig B Layout:
//   b0 : GravLensBindlessCB (16 uint32 descriptor indices)
//   b1 : GravLensCB         (exact 1312-byte parity with CR5GravLensing::SGravLensCB)
// ============================================================================

#define GRAV_MAX_LENSES 16u

cbuffer GravLensBindlessCB : register(b0)
{
    uint4 g_gravIdx[4];
};
#define GRAV_IDX(i) (g_gravIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

struct SGravLensGPU
{
    float4 localCenterAndOuterR; // xyz = anomalyPos - camPos (CPU double diff), w = outerRadius (m)
    float4 viewCenterAndFrontZ;  // xyz = view-space center, w = lensFrontZ (m)
    float4 screenRect;           // xy = min UV, zw = max UV
    float4 params;               // x = rs (m), y = strength, z = pulsePhase, w = kind (0/1/2)
};

cbuffer GravLensCB : register(b1)
{
    row_major float4x4 mViewProj;
    row_major float4x4 mInvViewProj;
    row_major float4x4 mPrevViewProj;

    float4 vCameraPos;     // xyz = world cam pos, w = timeGlobal
    float4 vCameraFwd;     // xyz = world cam forward, w = zNear
    float4 vScreenParams;  // x = targetW, y = targetH, z = 1/targetW, w = 1/targetH
    float4 vCopyUvBounds;  // xy = safe copy min UV, zw = safe copy max UV
    float4 vLensConfig;    // x = strengthMult, y = chromaMult, z = isHdr10, w = mvWidth/targetWidth
    uint4  vLensCounts;    // x = activeCount, y = numSteps (16..32), z = posTexW, w = posTexH

    SGravLensGPU g_lenses[GRAV_MAX_LENSES];
};

// ============================================================================
// Coordinate & Geodesic Helpers
// ============================================================================

float2 NdcToUv(float2 ndc)
{
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

float2 UvToNdc(float2 uv)
{
    return float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
}

float3 UvToWorldRay(float2 uv)
{
    float2 ndc = UvToNdc(uv);
    float4 farClip = mul(float4(ndc, 1.0f, 1.0f), mInvViewProj);
    float3 farWorld = farClip.xyz / max(abs(farClip.w), 1e-6f);
    return normalize(farWorld - vCameraPos.xyz);
}

float LoadSceneLinearZ(Texture2D<float4> tPos, float2 uv)
{
    int2 maxP = max(int2(vLensCounts.zw) - 1, int2(0, 0));
    int2 p = clamp(int2(uv * float2(vLensCounts.zw)), int2(0, 0), maxP);
    float z = tPos.Load(int3(p, 0)).z;
    return (z > 0.001f) ? z : 1e5f;
}

// Smooth C2-windowed Schwarzschild null-geodesic acceleration in anomaly-local space
// (a = -1.5 * rs * h^2 * p / r^5, safely clamped at rMin with exact C2 fade at R_outer)
float3 ComputeGeodesicAccel(float3 p, float3 v, float rs, float outerR, float rMin, float kind, float pulsePhase)
{
    float rSq = dot(p, p);
    float r = sqrt(max(rSq, 1e-12f));
    if (r >= outerR || r <= 1e-6f)
        return float3(0.0f, 0.0f, 0.0f);

    float q = r / max(outerR, 1e-4f);
    float env = saturate(1.0f - q * q);
    env = env * env; // C2 smooth falloff to 0 at boundary (zero circular seam)

    float3 hVec = cross(p, v);
    float hSq = dot(hVec, hVec);

    float rEff = max(r, rMin);
    float rEff2 = rEff * rEff;
    float invR5 = 1.0f / max(rEff2 * rEff2 * rEff, 1e-6f);

    // Primary gravitational inward bending
    float3 accel = (-1.5f * rs * hSq * invR5) * p;

    // Archetype flavor:
    //   kind 0 (Springboard): crisp vertical breathing wave
    //   kind 1 (Vortex):      subtle azimuthal swirl around Y
    //   kind 2 (Whirligig):   tighter rotational vortex torsion
    if (kind > 0.5f)
    {
        float swirlAmp = (kind > 1.5f) ? 0.14f : 0.07f;
        float3 swirlDir = float3(-p.z, 0.0f, p.x);
        float swirlLen = sqrt(max(dot(swirlDir, swirlDir), 1e-12f));
        if (swirlLen > 1e-5f)
        {
            float pulseMod = 0.85f + 0.25f * sin(pulsePhase + q * 6.2831853f);
            accel += (swirlDir / swirlLen) * (swirlAmp * rs * pulseMod / max(rEff2, 0.04f));
        }
    }
    else
    {
        float wave = sin(q * 9.424778f - pulsePhase * 2.0f) * 0.06f * rs / max(rEff2, 0.04f);
        accel.y += wave;
    }

    return accel * env;
}

// ============================================================================
// Instanced Quad Vertex Shader (6 vertices per visible anomaly, zero VB)
// ============================================================================

struct VSGravOut
{
    float4 pos       : SV_Position;
    float2 uv        : TEXCOORD0;
    nointerpolation uint lensIdx : TEXCOORD1;
};

VSGravOut VSGravLens(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSGravOut o;
    uint idx = min(iid, max(vLensCounts.x, 1u) - 1u);
    float4 rect = g_lenses[idx].screenRect;

    // Two triangles covering [rect.xy .. rect.zw]
    static const float2 kCorners[6] = {
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f),
        float2(1.0f, 0.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 1.0f)
    };
    float2 c = kCorners[vid % 6u];
    float2 uv = lerp(rect.xy, rect.zw, c);
    float2 ndc = UvToNdc(uv);

    o.pos = float4(ndc, 0.0f, 1.0f);
    o.uv = uv;
    o.lensIdx = idx;
    return o;
}

// ============================================================================
// Shared Lensing Core (returns lensed RGBA + Einstein ring mask for FG)
// ============================================================================

void EvaluateGravLens(
    float2 uv,
    uint lensIdx,
    out float4 outColorAlpha,
    out float outFgRingMask)
{
    outColorAlpha = float4(0.0f, 0.0f, 0.0f, 0.0f);
    outFgRingMask = 0.0f;

    Texture2D<float4> tSceneCopy   = ResourceDescriptorHeap[GRAV_IDX(0)];
    Texture2D<float4> tScenePos    = ResourceDescriptorHeap[GRAV_IDX(1)];
    SamplerState      sLinearClamp = SamplerDescriptorHeap[GRAV_IDX(2)];

    SGravLensGPU lens = g_lenses[lensIdx];
    float3 localCenter = lens.localCenterAndOuterR.xyz; // anomalyPos - camPos
    float  outerR      = max(lens.localCenterAndOuterR.w, 0.25f);
    float  rs          = max(lens.params.x * vLensConfig.x, 0.01f);
    float  strength    = max(lens.params.y, 0.0f);
    float  pulsePhase  = lens.params.z;
    float  kind        = lens.params.w;

    float3 rayDirW = UvToWorldRay(uv);
    float  cosFwd  = max(dot(rayDirW, vCameraFwd.xyz), 0.15f);

    // Ray-sphere intersection in camera-centered coordinates
    float tClosest = dot(localCenter, rayDirW);
    float distSqToCenter = dot(localCenter, localCenter);
    float bSq = distSqToCenter - tClosest * tClosest;
    float outerR2 = outerR * outerR;
    if (bSq >= outerR2)
        discard;

    float halfChord = sqrt(max(outerR2 - bSq, 0.0f));
    float tEntry = max(tClosest - halfChord, 0.0f);
    float tExit  = tClosest + halfChord;
    if (tExit <= 0.001f)
        discard;

    // Depth-aware foreground occlusion: weapons/hands/solid cover in front of sphere NEVER warp
    float sceneZ = LoadSceneLinearZ(tScenePos, uv);
    float entryViewZ = tEntry * cosFwd;
    if (sceneZ < entryViewZ)
        discard;

    // Smooth depth fade when geometry lies inside the outer boundary shell
    float depthFade = saturate((sceneZ - entryViewZ) / max(outerR * 0.42f, 0.25f));
    if (depthFade <= 0.001f)
        discard;

    // Graceful camera-inside-outer-radius attenuation (zero NaN/explosion when stepping into an anomaly)
    float camDist = sqrt(max(distSqToCenter, 1e-12f));
    float insideFade = saturate((camDist - 0.15f) / max(outerR * 0.35f, 0.35f));

    // Integrate photon geodesic through the anomaly sphere in anomaly-local coordinates
    // using symplectic Velocity-Verlet (16..32 steps via r5_anomaly_lens_steps)
    float sceneRayDist = min(sceneZ / cosFwd, 250.0f);
    float tEnd = min(tExit, sceneRayDist);
    float marchLen = max(tEnd - tEntry, 0.0f);
    if (marchLen <= 1e-4f)
        discard;

    uint numSteps = clamp(vLensCounts.y, 16u, 32u);
    float ds = marchLen / float(numSteps);
    float rMin = max(outerR * 0.20f, 0.24f);

    float3 p = (-localCenter) + rayDirW * tEntry;
    float3 v = rayDirW;
    float minR = outerR;

    float3 a = ComputeGeodesicAccel(p, v, rs, outerR, rMin, kind, pulsePhase);
    [loop]
    for (uint s = 0u; s < numSteps; ++s)
    {
        p += v * ds + (0.5f * ds * ds) * a;
        float r = sqrt(max(dot(p, p), 1e-12f));
        minR = min(minR, r);
        if (r <= 1e-6f)
            break;
        float3 aNext = ComputeGeodesicAccel(p, v, rs, outerR, rMin, kind, pulsePhase);
        v = normalize(v + (0.5f * ds) * (a + aNext));
        a = aNext;
    }

    // Reproject deflected ray onto screen at background distance
    float3 deflectedDirW = normalize(v);
    float  projDist = max(sceneRayDist, tExit + 1.0f);
    float3 sampleWorldPos = vCameraPos.xyz + deflectedDirW * projDist;
    float4 sampleClip = mul(float4(sampleWorldPos, 1.0f), mViewProj);

    float2 refractedUv = uv;
    if (sampleClip.w > 1e-4f)
        refractedUv = NdcToUv(sampleClip.xy / sampleClip.w);

    // Clamp deflection magnitude & stay strictly inside the copied rect bounds (zero aliased garbage)
    float2 deltaUv = refractedUv - uv;
    float  maxDelta = 0.22f;
    float  deltaLen = length(deltaUv);
    if (deltaLen > maxDelta)
        deltaUv *= (maxDelta / deltaLen);

    float2 targetUv = clamp(uv + deltaUv, vCopyUvBounds.xy, vCopyUvBounds.zw);

    // Prevent foreground weapons/cover from bleeding into the anomaly interior via refracted lookup
    float sampledZ = LoadSceneLinearZ(tScenePos, targetUv);
    if (sampledZ < entryViewZ - 0.10f)
    {
        // Pull back halfway and verify, otherwise fall back cleanly to unwarped pixel
        float2 midUv = clamp(uv + deltaUv * 0.35f, vCopyUvBounds.xy, vCopyUvBounds.zw);
        float midZ = LoadSceneLinearZ(tScenePos, midUv);
        targetUv = (midZ >= entryViewZ - 0.10f) ? midUv : uv;
        deltaUv = targetUv - uv;
        deltaLen = length(deltaUv);
    }

    // Subtle spectral chromatic dispersion along photon ring
    float radialNorm = sqrt(max(bSq, 0.0f)) / outerR;
    float ringBand = exp(-pow((radialNorm - 0.42f) / 0.24f, 2.0f));
    float chromaK = vLensConfig.y * (0.055f * ringBand) * saturate(deltaLen * 28.0f);

    float2 uvR = clamp(uv + deltaUv * (1.0f + chromaK), vCopyUvBounds.xy, vCopyUvBounds.zw);
    float2 uvG = targetUv;
    float2 uvB = clamp(uv + deltaUv * (1.0f - chromaK), vCopyUvBounds.xy, vCopyUvBounds.zw);

    float3 col;
    if (chromaK > 1e-4f)
    {
        // Reject foreground contamination on R/B chroma taps as well
        float zR = LoadSceneLinearZ(tScenePos, uvR);
        float zB = LoadSceneLinearZ(tScenePos, uvB);
        if (zR < entryViewZ - 0.10f) uvR = uvG;
        if (zB < entryViewZ - 0.10f) uvB = uvG;

        col.r = tSceneCopy.SampleLevel(sLinearClamp, uvR, 0.0f).r;
        col.g = tSceneCopy.SampleLevel(sLinearClamp, uvG, 0.0f).g;
        col.b = tSceneCopy.SampleLevel(sLinearClamp, uvB, 0.0f).b;
    }
    else
    {
        col = tSceneCopy.SampleLevel(sLinearClamp, uvG, 0.0f).rgb;
    }

    // Subtle caustic brightening on compressed Einstein ring + faint gravitational core dimming during blowout
    float caustic = 1.0f + (0.10f * ringBand * saturate(deltaLen * 24.0f) * min(strength, 1.8f));
    float coreDark = (kind > 0.5f)
        ? (1.0f - 0.18f * saturate(1.0f - minR / max(rMin * 1.15f, 0.1f)) * saturate(strength - 0.65f))
        : 1.0f;
    col *= (caustic * coreDark);

    // Smooth C2 border fade (zero hard circular boundary)
    float borderFade = 1.0f - smoothstep(0.68f, 1.0f, radialNorm);
    float alpha = saturate(borderFade * depthFade * insideFade);

    outColorAlpha = float4(col, alpha);
    outFgRingMask = saturate(alpha * saturate(deltaLen * 45.0f + ringBand * 0.55f));
}

float4 PSGravLens(VSGravOut i) : SV_Target0
{
    float4 colAlpha;
    float  fgRingMask;
    EvaluateGravLens(i.uv, i.lensIdx, colAlpha, fgRingMask);
    return colAlpha;
}

struct PSGravFgOut
{
    float4 color  : SV_Target0;
    float4 fgMask : SV_Target1; // Writes .a only (MAX blend) -> shared rt_fg_mask Einstein-ring slot
};

PSGravFgOut PSGravLensWithFgMask(VSGravOut i)
{
    PSGravFgOut o;
    float fgRingMask;
    EvaluateGravLens(i.uv, i.lensIdx, o.color, fgRingMask);
    o.fgMask = float4(0.0f, 0.0f, 0.0f, fgRingMask);
    return o;
}

// ============================================================================
// Frame Generation Anomaly Motion Vector Invalidation (Compute Pass)
// Runs BEFORE phase_svp_lens_motion so True PIP scope MVs always take priority.
// Replaces warped distant-background MVs inside visible Einstein rings with
// exact rigid anomaly-sphere camera-reprojection MVs (zero FP16 Inf/NaN).
// ============================================================================

[numthreads(8, 8, 1)]
void CSGravLensInvalidateMV(uint3 tid : SV_DispatchThreadID)
{
    uint2 mvDims = uint2(vScreenParams.xy);
    if (tid.x >= mvDims.x || tid.y >= mvDims.y)
        return;

    Texture2D<float4>   tPos   = ResourceDescriptorHeap[GRAV_IDX(0)];
    RWTexture2D<float2> uMvOut = ResourceDescriptorHeap[GRAV_IDX(1)];

    float2 uv = (float2(tid.xy) + 0.5f) * vScreenParams.zw;
    float  sceneZ = LoadSceneLinearZ(tPos, uv);
    float3 rayDirW = UvToWorldRay(uv);
    float  cosFwd  = max(dot(rayDirW, vCameraFwd.xyz), 0.15f);

    uint count = min(vLensCounts.x, GRAV_MAX_LENSES);
    float bestWeight = 0.0f;
    float bestT = 1e9f;

    [loop]
    for (uint i = 0u; i < count; ++i)
    {
        float4 rect = g_lenses[i].screenRect;
        if (uv.x < rect.x || uv.x > rect.z || uv.y < rect.y || uv.y > rect.w)
            continue;

        float3 localCenter = g_lenses[i].localCenterAndOuterR.xyz;
        float  outerR      = max(g_lenses[i].localCenterAndOuterR.w, 0.25f);
        float  tClosest    = dot(localCenter, rayDirW);
        float  bSq         = dot(localCenter, localCenter) - tClosest * tClosest;
        float  outerR2     = outerR * outerR;
        if (bSq >= outerR2)
            continue;

        float halfChord = sqrt(max(outerR2 - bSq, 0.0f));
        float tEntry    = max(tClosest - halfChord, 0.0f);
        float tExit     = tClosest + halfChord;
        if (tExit <= 0.001f)
            continue;

        float entryViewZ = tEntry * cosFwd;
        if (sceneZ < entryViewZ)
            continue;

        float radialNorm = sqrt(max(bSq, 0.0f)) / outerR;
        float depthFade  = saturate((sceneZ - entryViewZ) / max(outerR * 0.42f, 0.25f));
        float weight     = (1.0f - smoothstep(0.68f, 1.0f, radialNorm)) * depthFade;
        if (weight > bestWeight)
        {
            bestWeight = weight;
            bestT = max(tClosest, tEntry);
        }
    }

    if (bestWeight <= 0.02f)
        return;

    // Reproject the anomaly's 3D world position at this ray to previous frame UV
    float3 hitWorld = vCameraPos.xyz + rayDirW * bestT;
    float4 prevClip = mul(float4(hitWorld, 1.0f), mPrevViewProj);
    float2 anomMv = float2(0.0f, 0.0f);
    if (prevClip.w > 1e-4f)
    {
        float2 prevUv = NdcToUv(prevClip.xy / prevClip.w);
        // Match native_mv_prepare.cs convention: curUV - prevUV, safely clamped for FP16
        anomMv = clamp(uv - prevUv, float2(-0.5f, -0.5f), float2(0.5f, 0.5f));
    }

    float2 curMv = uMvOut[tid.xy];
    if (!all(isfinite(curMv)))
        curMv = float2(0.0f, 0.0f);

    uMvOut[tid.xy] = lerp(curMv, anomMv, saturate(bestWeight * 1.35f));
}
