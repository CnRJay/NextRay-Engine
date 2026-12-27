// ============================================================================
// NextRay-Engine — Wave 5.3e (Part D.4):
//   - HollywoodFX-Safe Volumetric Explosions:
//       * Mode 1: Closed-form Abramowitz & Stegun `erf` shock-flash overlay
//       * Mode 2: Displaced-lobe billowing volumetric airburst fireball
//   - `openember` Blackbody Campfire & Burner Fire Plumes (256x1 Planck LUT)
//   - 60 Hz `FireyJS` Rain-Quenched Spreading Brush Fire (4x 128x128 RGBA16F
//     packed into 256x256 ping-pong atlas, strict skyOpen roof check!)
//   - 3DSS-Safe Thermal Signatures into rt_Heat.rgb (MAX blend, 0 when cold)
// ============================================================================
// SM 6.6 Bindless on RootSig B:
//   b0 : VolVfxBindlessCB (16 uint32 descriptor indices)
//   b1 : VolVfxCB         (exact 2784-byte parity with CR5VolumetricVfx::SVolVfxCB)
// ============================================================================

#define VOL_VFX_MAX_PROXIES 32u

cbuffer VolVfxBindlessCB : register(b0)
{
    uint4 g_vfxIdx[4];
};
#define VFX_IDX(i) (g_vfxIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

struct SVolVfxProxyGPU
{
    float4 worldPosAndRadius; // xyz = world anchor (blast center / flame base / brush center), w = radius (m)
    float4 normalAndHeight;   // xyz = up/ground normal, w = height (m) or blastDuration (s)
    float4 screenRect;        // xy = min UV, zw = max UV
    float4 timingAndEnergy;   // x = ageSec or intensity, y = fuel or blastNormAge, z = rainQuench or expIntensity, w = seedFloat
    float4 extraParams;       // x = kind/flags, y = simSlot (-1 or 0..3), z = skyOpen (0/1), w = camDist (m)
};

cbuffer VolVfxCB : register(b1)
{
    row_major float4x4 mViewProj;
    row_major float4x4 mInvViewProj;

    float4 vCameraPos;        // xyz = world cam pos, w = timeGlobal
    float4 vCameraFwd;        // xyz = world cam forward, w = simSubStepDt
    float4 vScreenParams;     // x = targetW, y = targetH, z = 1/targetW, w = 1/targetH
    float4 vWindParams;       // x = windDirX, y = windDirZ, z = windSpeed, w = rainDensity
    float4 vVfxTuning;        // x = expMode (1/2), y = isHdr10 (0/1), z = brushQuenchScale, w = sunAmbientLum
    uint4  vCounts;           // x = activeCount / activeSlotMask, y = posTexW, z = posTexH, w = auxFlags / slotResetMask

    SVolVfxProxyGPU g_proxies[VOL_VFX_MAX_PROXIES];
};

// ============================================================================
// Math, Noise, and Analytic Helpers
// ============================================================================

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
    int2 maxP = max(int2(vCounts.yz) - 1, int2(0, 0));
    int2 p = clamp(int2(uv * float2(vCounts.yz)), int2(0, 0), maxP);
    float z = tPos.Load(int3(p, 0)).z;
    return (z > 0.001f) ? z : 1e5f;
}

float Hash13(float3 p)
{
    p = frac(p * 0.1031f);
    p += dot(p, p.zyx + 31.32f);
    return frac((p.x + p.y) * p.z);
}

float Hash12(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.x + p3.y) * p3.z);
}

float ValueNoise3D(float3 x)
{
    float3 i = floor(x);
    float3 f = frac(x);
    f = f * f * (3.0f - 2.0f * f);

    float n000 = Hash13(i + float3(0, 0, 0));
    float n100 = Hash13(i + float3(1, 0, 0));
    float n010 = Hash13(i + float3(0, 1, 0));
    float n110 = Hash13(i + float3(1, 1, 0));
    float n001 = Hash13(i + float3(0, 0, 1));
    float n101 = Hash13(i + float3(1, 0, 1));
    float n011 = Hash13(i + float3(0, 1, 1));
    float n111 = Hash13(i + float3(1, 1, 1));

    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    float nxy0 = lerp(nx00, nx10, f.y);
    float nxy1 = lerp(nx01, nx11, f.y);
    return lerp(nxy0, nxy1, f.z);
}

float Fbm3(float3 p)
{
    float v = 0.0f;
    float a = 0.54f;
    [unroll]
    for (int i = 0; i < 3; ++i)
    {
        v += a * ValueNoise3D(p);
        p = p * 2.07f + float3(13.1f, 7.7f, 19.3f);
        a *= 0.48f;
    }
    return v;
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7)
float ApproxErf(float x)
{
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - poly * exp(-ax * ax));
}

bool IntersectSphere(float3 ro, float3 rd, float3 center, float radius, out float t0, out float t1)
{
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float h = b * b - c;
    if (h <= 0.0f)
    {
        t0 = 0.0f;
        t1 = 0.0f;
        return false;
    }
    h = sqrt(h);
    t0 = -b - h;
    t1 = -b + h;
    return (t1 > 0.0f);
}

bool IntersectAABB(float3 ro, float3 rd, float3 bMin, float3 bMax, out float t0, out float t1)
{
    float3 safeRd = float3(
        abs(rd.x) > 1e-6f ? rd.x : 1e-6f,
        abs(rd.y) > 1e-6f ? rd.y : 1e-6f,
        abs(rd.z) > 1e-6f ? rd.z : 1e-6f);
    float3 invD = 1.0f / safeRd;
    float3 tA = (bMin - ro) * invD;
    float3 tB = (bMax - ro) * invD;
    float3 tMin = min(tA, tB);
    float3 tMax = max(tA, tB);
    t0 = max(max(tMin.x, tMin.y), tMin.z);
    t1 = min(min(tMax.x, tMax.y), tMax.z);
    return (t1 > max(t0, 0.0f));
}

// ============================================================================
// Pass 0: Build 256x1 RGBA16F Planckian Blackbody LUT (800K -> 3500K)
// Bindless slots: [0] = RWTexture2D<float4> uBlackbodyLut
// ============================================================================

float3 PlanckBlackbodyLinearRGB(float tempK)
{
    // Evaluate Planck's law at representative Rec.709 RGB wavelengths (650nm, 540nm, 460nm)
    // B(lambda, T) ~ (1 / lambda^5) / (exp(c2 / (lambda * T)) - 1), c2 = 1.4388e7 nm*K
    const float3 lambdaNm = float3(650.0f, 540.0f, 460.0f);
    const float3 invL5 = pow(float3(550.0f, 550.0f, 550.0f) / lambdaNm, 5.0f);
    float T = clamp(tempK, 750.0f, 4000.0f);
    float3 expo = clamp(1.4388e7f / (lambdaNm * T), 0.1f, 60.0f);
    float3 rad = invL5 / max(exp(expo) - 1.0f, 1e-6f);

    // Normalize chromaticity and apply perceptually balanced thermal luminance curve
    float maxC = max(rad.r, max(rad.g, rad.b));
    float3 chroma = rad / max(maxC, 1e-6f);
    float tNorm = saturate((T - 800.0f) / (3500.0f - 800.0f));
    float intensity = 0.08f + 5.8f * pow(tNorm, 2.35f);
    return chroma * intensity;
}

[numthreads(64, 1, 1)]
void CSBuildBlackbodyLUT(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= 256u || id.y >= 1u)
        return;

    RWTexture2D<float4> uLut = ResourceDescriptorHeap[VFX_IDX(0)];
    float u = (float(id.x) + 0.5f) / 256.0f;
    float tempK = lerp(800.0f, 3500.0f, u);
    float3 rgb = PlanckBlackbodyLinearRGB(tempK);
    // Alpha holds normalized thermal signature for 3DSS rt_Heat
    float thermal = smoothstep(0.05f, 0.72f, u);
    uLut[uint2(id.x, 0u)] = float4(rgb, thermal);
}

// ============================================================================
// Pass 1: 60 Hz `FireyJS` Rain-Quenched Brush Fire Simulation
//   256x256 RGBA16F ping-pong atlas = 4 independent 128x128 quadrants (slots 0..3)
//   Channel layout: R = temperature [0..2], G = fuel [0..1], B = steam/smoke [0..1], A = ember [0..1]
// Bindless slots: [0] = Texture2D<float4> tPrev, [1] = RWTexture2D<float4> uCurr
// ============================================================================

[numthreads(8, 8, 1)]
void CSSimBrushFire(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= 256u || id.y >= 256u)
        return;

    Texture2D<float4>   tPrev = ResourceDescriptorHeap[VFX_IDX(0)];
    RWTexture2D<float4> uCurr = ResourceDescriptorHeap[VFX_IDX(1)];

    uint qx = (id.x >= 128u) ? 1u : 0u;
    uint qy = (id.y >= 128u) ? 1u : 0u;
    uint slot = qx + qy * 2u;

    uint activeMask = vCounts.x;
    if ((activeMask & (1u << slot)) == 0u)
    {
        uCurr[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    SVolVfxProxyGPU p = g_proxies[slot];
    int2 qOrigin = int2(qx * 128u, qy * 128u);
    int2 local = int2(id.xy) - qOrigin;
    float2 qUv = (float2(local) + 0.5f) / 128.0f;
    float2 centered = qUv * 2.0f - 1.0f;
    float rDist = length(centered);
    float seed = p.timingAndEnergy.w;

    // Fresh patch initialization (when this slot was newly assigned)
    uint resetMask = vCounts.w;
    if ((resetMask & (1u << slot)) != 0u)
    {
        float n0 = ValueNoise3D(float3(qUv * 7.5f, seed * 0.13f));
        float n1 = ValueNoise3D(float3(qUv * 17.0f + 5.2f, seed * 0.29f));
        float radialEnv = saturate(1.0f - rDist * rDist * (1.05f + 0.35f * (n0 - 0.5f)));
        float fuel = radialEnv * lerp(0.55f, 1.0f, n0 * 0.65f + n1 * 0.35f);
        // Ignite central ring + scattered hot sparks
        float ignition = smoothstep(0.52f, 0.12f, rDist + (n1 - 0.5f) * 0.22f);
        float temp = ignition * (0.95f + 0.45f * n1);
        float ember = smoothstep(0.30f, 0.90f, temp);
        uCurr[id.xy] = float4(temp, fuel, 0.0f, ember);
        return;
    }

    // Clamp strictly inside this 128x128 quadrant (zero cross-slot bleeding!)
    int2 qMin = qOrigin;
    int2 qMax = qOrigin + int2(127, 127);
    int2 cPos = clamp(int2(id.xy), qMin, qMax);

    float dt = clamp(vCameraFwd.w, 0.001f, 0.05f);
    float2 windDir = vWindParams.xy;
    float2 windBias = clamp(windDir * vWindParams.z * dt * 0.15f, -0.35f, 0.35f);

    float4 sC = tPrev.Load(int3(cPos, 0));
    float4 sL = tPrev.Load(int3(clamp(cPos + int2(-1,  0), qMin, qMax), 0));
    float4 sR = tPrev.Load(int3(clamp(cPos + int2( 1,  0), qMin, qMax), 0));
    float4 sD = tPrev.Load(int3(clamp(cPos + int2( 0, -1), qMin, qMax), 0));
    float4 sU = tPrev.Load(int3(clamp(cPos + int2( 0,  1), qMin, qMax), 0));

    // Guard upstream FireyJS r==0 silent-reset trap & NaN/Inf
    if (any(isnan(sC)) || any(isinf(sC)))
        sC = float4(0.0f, 0.0f, 0.0f, 0.0f);

    float temp  = max(sC.r, 0.0f);
    float fuel  = clamp(sC.g, 0.0f, 1.0f);
    float steam = clamp(sC.b, 0.0f, 1.0f);
    float ember = clamp(sC.a, 0.0f, 1.0f);

    // Gentle damped upwind-biased diffusion weights (sum == 1.0, keeps burn center anchored on quadrant)
    float wL = 0.25f * (1.0f + windBias.x);
    float wR = 0.25f * (1.0f - windBias.x);
    float wD = 0.25f * (1.0f + windBias.y);
    float wU = 0.25f * (1.0f - windBias.y);

    float avgNbrTemp  = wL * max(sL.r, 0.0f) + wR * max(sR.r, 0.0f) + wD * max(sD.r, 0.0f) + wU * max(sU.r, 0.0f);
    float avgNbrSteam = wL * clamp(sL.b, 0.0f, 1.0f) + wR * clamp(sR.b, 0.0f, 1.0f)
                      + wD * clamp(sD.b, 0.0f, 1.0f) + wU * clamp(sU.b, 0.0f, 1.0f);

    // Heat diffusion across neighboring brush cells
    float diffRate = 11.5f * dt;
    temp = lerp(temp, avgNbrTemp, saturate(diffRate * 0.55f));

    // Combustion: active fire consumes fuel and sustains temperature
    float nFlicker = Hash12(float2(local) + float2(vCameraPos.w * 17.3f, seed * 3.1f));
    float patchFuelCap = saturate(p.timingAndEnergy.y);
    float burnDrive = smoothstep(0.18f, 0.70f, temp) * fuel * patchFuelCap;
    float heatGen = burnDrive * (2.65f + 0.95f * nFlicker) * dt;
    float fuelConsumed = burnDrive * 0.22f * dt;

    // Natural radiative cooling + outer border containment
    float edgeMask = saturate(1.0f - smoothstep(0.84f, 0.99f, rDist));
    float cooling = (0.72f + 0.45f * (1.0f - fuel)) * dt;

    // CRITICAL SHELTER RULE: Rain quenching ONLY when skyOpen > 0.5f!
    float skyOpen = p.extraParams.z;
    float rainQuench = (skyOpen > 0.5f) ? saturate(p.timingAndEnergy.z * vVfxTuning.z) : 0.0f;

    // Raindrops strike exposed brush fire: cool temp, damp fuel, produce hissing white steam!
    float rainHit = (rainQuench > 0.001f) ? (0.45f + 0.55f * step(0.62f, nFlicker)) : 0.0f;
    float steamBurst = rainQuench * rainHit * saturate(temp * 1.4f + ember * 0.9f) * 3.4f * dt;
    temp = max(temp + heatGen - cooling - rainQuench * (2.8f + 1.4f * rainHit) * dt, 0.0f) * edgeMask;
    fuel = saturate(fuel - fuelConsumed - rainQuench * 0.45f * dt);
    fuel = min(fuel, patchFuelCap + 0.08f);

    // Glowing char/embers lag behind flame temperature and persist briefly before cooling
    float targetEmber = saturate(temp * 0.85f + burnDrive * 0.5f);
    ember = lerp(ember, targetEmber, saturate(dt * (2.4f + rainQuench * 3.5f))) * edgeMask;

    // Steam/smoke dissipates smoothly over time
    float smokeGen = burnDrive * 0.40f * dt;
    steam = saturate(lerp(steam, avgNbrSteam, saturate(dt * 4.0f)) + steamBurst + smokeGen - dt * 0.95f) * edgeMask;

    uCurr[id.xy] = float4(clamp(temp, 0.0f, 2.2f), fuel, steam, ember);
}

// ============================================================================
// Shared Instanced Quad Vertex Shader (zero VB, 6 vertices per visible proxy)
// ============================================================================

struct VSVolVfxOut
{
    float4 pos       : SV_Position;
    float2 uv        : TEXCOORD0;
    nointerpolation uint proxyIdx : TEXCOORD1;
};

VSVolVfxOut VSVolVfx(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSVolVfxOut o;
    uint idx = min(iid, max(vCounts.x, 1u) - 1u);
    float4 rect = g_proxies[idx].screenRect;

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
    o.pos = float4(UvToNdc(uv), 0.0f, 1.0f);
    o.uv = uv;
    o.proxyIdx = idx;
    return o;
}

// ============================================================================
// Pass 2: Volumetric Explosions
//   Mode 1: Closed-form `erf` shock-flash overlay (HollywoodFX-safe, zero steps)
//   Mode 2: `00GameDevs-VFX-Library` displaced-lobe billowing airburst + `erf`
// Bindless slots:
//   [0] = Texture2D<float4> tPos
//   [1] = Texture2D<float4> tBlackbodyLut
//   [2] = SamplerState      sLinearClamp
// ============================================================================

void EvalExplosion(VSVolVfxOut inp, out float4 outColor, out float outHeat)
{
    outColor = float4(0.0f, 0.0f, 0.0f, 0.0f);
    outHeat = 0.0f;

    Texture2D<float4> tPos = ResourceDescriptorHeap[VFX_IDX(0)];
    Texture2D<float4> tLut = ResourceDescriptorHeap[VFX_IDX(1)];
    SamplerState      sLin = SamplerDescriptorHeap[VFX_IDX(2)];

    SVolVfxProxyGPU p = g_proxies[inp.proxyIdx];
    float3 center   = p.worldPosAndRadius.xyz;
    float  blastR   = max(p.worldPosAndRadius.w, 1.5f);
    float3 upNorm   = normalize(p.normalAndHeight.xyz);
    float  ageSec   = p.timingAndEnergy.x;
    float  normAge  = saturate(p.timingAndEnergy.y);
    float  energy   = p.timingAndEnergy.z;
    float  seed     = p.timingAndEnergy.w;
    float  camDist  = p.extraParams.w;

    float3 ro = vCameraPos.xyz;
    float3 rd = UvToWorldRay(inp.uv);
    float cosView = max(dot(rd, vCameraFwd.xyz), 0.1f);
    float sceneZ = LoadSceneLinearZ(tPos, inp.uv);
    float sceneDist = sceneZ / cosView;

    // Bounding outer shock radius expands rapidly then holds
    float shockExpand = 1.0f - exp(-ageSec * 5.2f);
    float outerR = blastR * (0.45f + 0.95f * shockExpand);

    float t0, t1;
    if (!IntersectSphere(ro, rd, center, outerR, t0, t1))
        return;

    float tNear = max(t0, 0.05f);
    float tFar  = min(t1, sceneDist);
    if (tFar <= tNear)
        return;

    // Soft depth fade when scene geometry cuts through the blast sphere
    float depthSoft = saturate((sceneDist - tNear) / max(blastR * 0.25f, 0.45f));

    // ---- 1. Closed-form `erf` shock-flash & thermal halo (always active in Mode 1 & Mode 2) ----
    float3 oc = ro - center;
    float tClosest = -dot(oc, rd);
    float3 closestPt = ro + rd * clamp(tClosest, tNear, tFar);
    float bSq = dot(closestPt - center, closestPt - center);

    // Core thermal flash sigma expands fast then cools smoothly over ~0.45s
    float flashEnv = exp(-ageSec * 4.8f) * smoothstep(0.0f, 0.035f, ageSec + 0.02f);
    float flashSigma = max(blastR * (0.18f + 0.42f * shockExpand), 0.45f);
    float invSqrt2Sig = 0.70710678f / flashSigma;
    float erfSpan = ApproxErf((tFar - tClosest) * invSqrt2Sig) - ApproxErf((tNear - tClosest) * invSqrt2Sig);
    float radialGauss = exp(-bSq / max(2.0f * flashSigma * flashSigma, 0.04f));
    float opticalDepthFlash = max(0.0f, 0.5f * 1.77245385f * flashSigma * radialGauss * erfSpan) / max(flashSigma, 0.5f);

    // Expanding thin pressure shockwave shell (visible first ~0.55s)
    float shockFrontR = blastR * (0.28f + 1.05f * saturate(ageSec / 0.55f));
    float shockWidth  = max(blastR * 0.14f, 0.30f);
    float shockDist   = abs(sqrt(max(bSq, 0.0f)) - shockFrontR);
    float shockRing   = exp(-(shockDist * shockDist) / max(2.0f * shockWidth * shockWidth, 0.01f))
                      * exp(-ageSec * 4.2f) * smoothstep(0.0f, 0.04f, ageSec + 0.01f);

    float flashTempNorm = saturate(1.0f - ageSec * 1.45f);
    float4 bbFlash = tLut.SampleLevel(sLin, float2(flashTempNorm, 0.5f), 0.0f);
    float3 flashRadiance = bbFlash.rgb * (opticalDepthFlash * flashEnv * energy * 1.65f)
                         + float3(1.15f, 0.96f, 0.78f) * (shockRing * energy * 0.42f);

    // Subtle warm heat-soot ring (keeps HollywoodFX particles crystal clear in Mode 1)
    float sootEnv = smoothstep(0.04f, 0.25f, normAge) * (1.0f - smoothstep(0.55f, 1.0f, normAge));
    float sootAlpha = saturate(opticalDepthFlash * sootEnv * 0.16f);
    float3 accumCol = flashRadiance + float3(0.09f, 0.07f, 0.06f) * sootAlpha * vVfxTuning.w;
    float accumAlpha = sootAlpha;
    float heatSig = saturate(opticalDepthFlash * flashEnv * bbFlash.a * 1.8f);

    // ---- 2. Mode 2 Full Volumetric Displaced-Lobe Airburst Fireball ----
    bool fullAirburst = (vVfxTuning.x >= 1.5f) && (p.extraParams.x > 0.5f);
    if (fullAirburst)
    {
        // Buoyant rising fireball biased strongly toward world +Y (so side-facing blasts still rise upward cleanly)
        float3 riseAxis = normalize(lerp(upNorm, float3(0.0f, 1.0f, 0.0f), 0.85f));
        float riseH = blastR * 0.65f * pow(normAge, 0.72f);
        float3 ballCenter = center + riseAxis * riseH;
        float ballR = blastR * (0.32f + 0.62f * pow(normAge, 0.45f));

        float bt0, bt1;
        if (IntersectSphere(ro, rd, ballCenter, ballR * 1.25f, bt0, bt1))
        {
            float mNear = max(bt0, 0.05f);
            float mFar  = min(bt1, sceneDist);
            if (mFar > mNear)
            {
                uint steps = (camDist < 20.0f) ? 20u : ((camDist < 60.0f) ? 14u : 8u);
                float dtStep = (mFar - mNear) / float(steps);
                float jitter = Hash12(inp.pos.xy + frac(vCameraPos.w * 7.1f));
                float t = mNear + dtStep * jitter;

                float3 volCol = float3(0.0f, 0.0f, 0.0f);
                float  trans  = 1.0f;
                float  volHeat = 0.0f;

                float coolFactor = saturate(1.0f - normAge * 1.28f);
                float fadeOut = 1.0f - smoothstep(0.70f, 1.0f, normAge);
                float3 smokeLit = float3(0.11f, 0.10f, 0.095f) * max(vVfxTuning.w, 0.20f);

                [loop]
                for (uint s = 0u; s < steps; ++s)
                {
                    float3 wp = ro + rd * t;
                    float3 lp = (wp - ballCenter) / max(ballR, 0.25f);
                    float r = length(lp);
                    if (r < 1.25f)
                    {
                        // Displaced turbulent billowing lobes + toroidal mushroom curl
                        float3 curlP = lp * 2.15f - riseAxis * (ageSec * 1.35f) + float3(seed * 0.11f, 0.0f, seed * 0.17f);
                        float disp = Fbm3(curlP);
                        float lobeR = r - (disp - 0.42f) * 0.58f;
                        float dens = smoothstep(0.98f, 0.34f, lobeR) * fadeOut;

                        if (dens > 0.01f)
                        {
                            float sampleDepthSoft = saturate((sceneDist - t) / max(ballR * 0.28f, 0.35f));
                            dens *= sampleDepthSoft;

                            // Hot incandescent inner core cooling radially & over time into dark billowing smoke
                            float coreMask = saturate(1.0f - r * 0.95f) * coolFactor;
                            float tempU = saturate(coreMask * (0.65f + 0.55f * disp));
                            float4 bb = tLut.SampleLevel(sLin, float2(tempU, 0.5f), 0.0f);

                            float emissionMask = smoothstep(0.10f, 0.55f, tempU) * (1.0f - normAge * 0.72f);
                            float3 emit = bb.rgb * (emissionMask * energy * 1.35f);
                            // Self-shadowed billowing smoke top-lit by sky/ambient
                            float topShade = 0.45f + 0.55f * saturate(dot(lp, riseAxis) * 0.5f + 0.5f);
                            float3 scatter = smokeLit * topShade;

                            float sigmaT = dens * (1.75f / max(ballR, 0.5f));
                            float stepAlpha = 1.0f - exp(-sigmaT * dtStep);
                            volCol += trans * (emit * dens * dtStep * 0.65f + scatter * stepAlpha);
                            volHeat = max(volHeat, bb.a * emissionMask * saturate(dens * 1.6f));
                            trans *= (1.0f - stepAlpha);
                            if (trans < 0.02f)
                                break;
                        }
                    }
                    t += dtStep;
                }

                float volAlpha = 1.0f - trans;
                // Premultiplied over-composite of billowing fireball with outer erf shock-flash
                accumCol = volCol + flashRadiance * (0.45f + 0.55f * trans);
                accumAlpha = saturate(volAlpha + sootAlpha * trans);
                heatSig = max(heatSig, volHeat);
            }
        }
    }

    accumCol *= depthSoft;
    accumAlpha *= depthSoft;
    if (vVfxTuning.y < 0.5f)
    {
        // Soft HDR compression on SDR R8G8B8A8_UNORM targets so bright cores keep rich orange/gold hue
        accumCol = accumCol / (1.0f + accumCol * 0.28f);
    }

    outColor = float4(accumCol, accumAlpha);
    outHeat = saturate(heatSig * depthSoft);
}

float4 PSVolExplosion(VSVolVfxOut inp) : SV_Target0
{
    float4 col;
    float heat;
    EvalExplosion(inp, col, heat);
    return col;
}

struct PSHeatOut
{
    float4 color : SV_Target0;
    float4 heat  : SV_Target1;
};

PSHeatOut PSVolExplosionHeat(VSVolVfxOut inp)
{
    PSHeatOut o;
    float heat;
    EvalExplosion(inp, o.color, heat);
    // 3DSS-safe: strictly 0 when cold (MAX blend preserves background 0.0)
    float h = (heat > 0.04f) ? heat : 0.0f;
    o.heat = float4(h, h, h, 0.0f);
    return o;
}

// ============================================================================
// Pass 3: `openember` Blackbody Campfire & Burner Fire Plumes
// Bindless slots:
//   [0] = Texture2D<float4> tPos
//   [1] = Texture2D<float4> tBlackbodyLut
//   [2] = SamplerState      sLinearClamp
// ============================================================================

void EvalFirePlume(VSVolVfxOut inp, out float4 outColor, out float outHeat)
{
    outColor = float4(0.0f, 0.0f, 0.0f, 0.0f);
    outHeat = 0.0f;

    Texture2D<float4> tPos = ResourceDescriptorHeap[VFX_IDX(0)];
    Texture2D<float4> tLut = ResourceDescriptorHeap[VFX_IDX(1)];
    SamplerState      sLin = SamplerDescriptorHeap[VFX_IDX(2)];

    SVolVfxProxyGPU p = g_proxies[inp.proxyIdx];
    float3 basePos   = p.worldPosAndRadius.xyz; // Physical flame base inside logs (below m_fIdleLightHeight)
    float  baseR     = max(p.worldPosAndRadius.w, 0.25f);
    float  plumeH    = max(p.normalAndHeight.w, 0.65f);
    float  intensity = p.timingAndEnergy.x;
    float  seed      = p.timingAndEnergy.w;
    float  kind      = p.extraParams.x; // 0 = campfire, 1 = burner idle/awaking, 2 = burner blowout
    float  camDist   = p.extraParams.w;

    // Fade smoothly to froxel-only beyond 60m per Part D.4 spec
    float distFade = 1.0f - smoothstep(46.0f, 60.0f, camDist);
    if (distFade <= 0.005f || intensity <= 0.01f)
        return;

    float3 ro = vCameraPos.xyz;
    float3 rd = UvToWorldRay(inp.uv);
    float cosView = max(dot(rd, vCameraFwd.xyz), 0.1f);
    float sceneZ = LoadSceneLinearZ(tPos, inp.uv);
    float sceneDist = sceneZ / cosView;

    // Wind sway bends upper flame tips smoothly downwind
    float2 windSway = vWindParams.xy * clamp(vWindParams.z * 0.08f, 0.0f, 0.45f) * (kind > 1.5f ? 0.45f : 1.0f);
    float boxHalfXZ = baseR * 1.65f + length(windSway) * plumeH * 0.65f;
    float3 bMin = basePos + float3(-boxHalfXZ, -0.10f, -boxHalfXZ);
    float3 bMax = basePos + float3( boxHalfXZ, plumeH * 1.15f, boxHalfXZ);

    float t0, t1;
    if (!IntersectAABB(ro, rd, bMin, bMax, t0, t1))
        return;

    float tNear = max(t0, 0.05f);
    float tFar  = min(t1, sceneDist);
    if (tFar <= tNear)
        return;

    uint steps = (camDist < 16.0f) ? 22u : ((camDist < 36.0f) ? 16u : 12u);
    float dtStep = (tFar - tNear) / float(steps);
    float jitter = Hash12(inp.pos.xy + frac(vCameraPos.w * 11.7f));
    float t = tNear + dtStep * jitter;

    float3 accumCol = float3(0.0f, 0.0f, 0.0f);
    float  trans    = 1.0f;
    float  peakHeat = 0.0f;
    float  tSec     = vCameraPos.w;
    bool   isBlowout = (kind > 1.5f);
    float  riseSpeed = isBlowout ? 4.6f : 2.35f;

    [loop]
    for (uint s = 0u; s < steps; ++s)
    {
        float3 wp = ro + rd * t;
        float h = (wp.y - basePos.y) / plumeH;

        if (h >= -0.05f && h <= 1.08f)
        {
            float hClamped = saturate(h);
            // Flame axis leans downwind quadratically with height
            float2 axisXZ = basePos.xz + windSway * (hClamped * hClamped * plumeH);
            float2 relXZ = wp.xz - axisXZ;

            // Tapered flame radius (wider at log bed, sharp flickering tongues near top)
            float taper = isBlowout
                ? lerp(0.92f, 0.58f, hClamped)
                : lerp(1.00f, 0.24f, pow(hClamped, 0.78f));
            float localR = max(baseR * taper, 0.08f);

            // Advected 3D flame turbulence
            float3 nCoord = float3(relXZ / max(baseR, 0.35f) * 2.1f, hClamped * 2.6f)
                          - float3(windSway.x * tSec * 1.1f, windSway.y * tSec * 1.1f, tSec * riseSpeed)
                          + float3(seed * 0.17f, seed * 0.23f, 0.0f);
            float turb = Fbm3(nCoord);
            float fine = ValueNoise3D(nCoord * 2.35f - float3(0.0f, 0.0f, tSec * riseSpeed * 1.5f));

            float radialDist = length(relXZ) / localR;
            // Displace radial silhouette with rising turbulent flame tongues
            float displacedR = radialDist - (turb - 0.46f) * (0.55f + 0.65f * hClamped);
            float baseEnv = smoothstep(-0.04f, 0.14f, h) * (1.0f - smoothstep(0.62f, 1.04f, h + (turb - 0.5f) * 0.30f));
            float flameShape = smoothstep(1.02f, 0.18f, displacedR) * baseEnv;

            // Soft scene-depth intersection fade (zero hard edges against logs/terrain)
            float softDepth = saturate((sceneDist - t) / max(baseR * 0.45f, 0.18f));
            flameShape *= softDepth;

            if (flameShape > 0.01f)
            {
                // Temperature drops with height and radial distance from core
                float coreTemp = saturate((1.0f - hClamped * (isBlowout ? 0.55f : 0.82f)) * (1.0f - radialDist * 0.48f)
                                        + (fine - 0.35f) * 0.38f + (isBlowout ? 0.24f : 0.04f));
                float4 bb = tLut.SampleLevel(sLin, float2(coreTemp, 0.5f), 0.0f);

                // Incandescent flame emission
                float emitWeight = flameShape * smoothstep(0.06f, 0.42f, coreTemp) * intensity * (isBlowout ? 1.55f : 1.05f);
                float3 emit = bb.rgb * emitWeight * dtStep * 2.4f;

                // Subtle upper soot absorption at cooling flame tips
                float sootMask = smoothstep(0.45f, 0.95f, hClamped) * (1.0f - coreTemp) * flameShape;
                float stepAlpha = 1.0f - exp(-(sootMask * 1.15f + flameShape * 0.22f) * dtStep);
                float3 sootScatter = float3(0.07f, 0.065f, 0.06f) * max(vVfxTuning.w, 0.18f);

                accumCol += trans * (emit + sootScatter * stepAlpha);
                peakHeat = max(peakHeat, bb.a * saturate(flameShape * intensity * 1.4f));
                trans *= (1.0f - stepAlpha);
                if (trans < 0.03f)
                    break;
            }

            // Rising glowing embers drifting downwind above the fire
            if (hClamped > 0.20f)
            {
                float3 emberCell = wp * 4.2f - float3(windSway.x * tSec * 2.2f, tSec * 2.6f, windSway.y * tSec * 2.2f);
                float eHash = Hash13(floor(emberCell) + floor(seed * 0.01f));
                if (eHash > 0.945f)
                {
                    float3 fCell = frac(emberCell) - 0.5f;
                    float spark = smoothstep(0.18f, 0.02f, length(fCell)) * smoothstep(1.35f, 0.25f, radialDist) * softDepth;
                    accumCol += trans * float3(4.2f, 1.45f, 0.22f) * (spark * intensity * dtStep * 3.5f);
                }
            }
        }
        t += dtStep;
    }

    accumCol *= distFade;
    float accumAlpha = (1.0f - trans) * distFade;
    if (vVfxTuning.y < 0.5f)
        accumCol = accumCol / (1.0f + accumCol * 0.30f);

    outColor = float4(accumCol, accumAlpha);
    outHeat = saturate(peakHeat * distFade);
}

float4 PSVolFire(VSVolVfxOut inp) : SV_Target0
{
    float4 col;
    float heat;
    EvalFirePlume(inp, col, heat);
    return col;
}

PSHeatOut PSVolFireHeat(VSVolVfxOut inp)
{
    PSHeatOut o;
    float heat;
    EvalFirePlume(inp, o.color, heat);
    float h = (heat > 0.04f) ? heat : 0.0f;
    o.heat = float4(h, h, h, 0.0f);
    return o;
}

// ============================================================================
// Pass 4: `FireyJS` Rain-Quenched Spreading Brush Fire Patches
// Bindless slots:
//   [0] = Texture2D<float4> tPos
//   [1] = Texture2D<float4> tBlackbodyLut
//   [2] = Texture2D<float4> tBrushSim (256x256 4-quadrant FireyJS atlas)
//   [3] = SamplerState      sLinearClamp
// ============================================================================

void EvalBrushFire(VSVolVfxOut inp, out float4 outColor, out float outHeat)
{
    outColor = float4(0.0f, 0.0f, 0.0f, 0.0f);
    outHeat = 0.0f;

    Texture2D<float4> tPos = ResourceDescriptorHeap[VFX_IDX(0)];
    Texture2D<float4> tLut = ResourceDescriptorHeap[VFX_IDX(1)];
    Texture2D<float4> tSim = ResourceDescriptorHeap[VFX_IDX(2)];
    SamplerState      sLin = SamplerDescriptorHeap[VFX_IDX(3)];

    SVolVfxProxyGPU p = g_proxies[inp.proxyIdx];
    float3 center    = p.worldPosAndRadius.xyz;
    float  patchR    = max(p.worldPosAndRadius.w, 0.8f);
    float3 groundN   = normalize(p.normalAndHeight.xyz);
    float  slabH     = 0.95f;
    float  fuel      = saturate(p.timingAndEnergy.y);
    float  rainQ     = (p.extraParams.z > 0.5f) ? saturate(p.timingAndEnergy.z * vVfxTuning.z) : 0.0f;
    float  seed      = p.timingAndEnergy.w;
    int    simSlot   = int(round(p.extraParams.y));
    float  camDist   = p.extraParams.w;

    float distFade = 1.0f - smoothstep(50.0f, 68.0f, camDist);
    if (distFade <= 0.005f || fuel <= 0.005f)
        return;

    float3 ro = vCameraPos.xyz;
    float3 rd = UvToWorldRay(inp.uv);
    float cosView = max(dot(rd, vCameraFwd.xyz), 0.1f);
    float sceneZ = LoadSceneLinearZ(tPos, inp.uv);
    float sceneDist = sceneZ / cosView;

    float slopeExtent = patchR * sqrt(max(1.0f - groundN.y * groundN.y, 0.0f));
    float3 bMin = center + float3(-patchR * 1.15f, -0.25f - slopeExtent, -patchR * 1.15f);
    float3 bMax = center + float3( patchR * 1.15f,  slabH + slopeExtent,  patchR * 1.15f);

    float t0, t1;
    if (!IntersectAABB(ro, rd, bMin, bMax, t0, t1))
        return;

    float tNear = max(t0, 0.05f);
    float tFar  = min(t1, sceneDist);
    if (tFar <= tNear)
        return;

    uint steps = (camDist < 22.0f) ? 14u : 9u;
    float dtStep = (tFar - tNear) / float(steps);
    float jitter = Hash12(inp.pos.xy + frac(vCameraPos.w * 13.3f));
    float t = tNear + dtStep * jitter;

    float3 accumCol = float3(0.0f, 0.0f, 0.0f);
    float  trans    = 1.0f;
    float  peakHeat = 0.0f;
    float  tSec     = vCameraPos.w;
    float2 windSway = vWindParams.xy * clamp(vWindParams.z * 0.09f, 0.0f, 0.45f);

    // Precompute quadrant UV clamp bounds when backed by live 60 Hz FireyJS sim slot (0..3)
    float2 qUvMin = float2(0.0f, 0.0f);
    float2 qUvMax = float2(1.0f, 1.0f);
    if (simSlot >= 0 && simSlot < 4)
    {
        float qx = float(simSlot & 1);
        float qy = float((simSlot >> 1) & 1);
        qUvMin = float2(qx * 0.5f, qy * 0.5f) + (0.75f / 256.0f);
        qUvMax = float2(qx * 0.5f + 0.5f, qy * 0.5f + 0.5f) - (0.75f / 256.0f);
    }

    [loop]
    for (uint s = 0u; s < steps; ++s)
    {
        float3 wp = ro + rd * t;
        float3 d = wp - center;
        float h = dot(d, groundN) / slabH;
        if (h >= -0.08f && h <= 1.02f)
        {
            float hClamped = saturate(h);
            float2 relXZ = (d.xz - windSway * (hClamped * 0.45f)) / patchR;
            float rDist = length(relXZ);
            if (rDist < 1.0f)
            {
                float softDepth = saturate((sceneDist - t) / 0.22f);

                float simTemp  = 0.0f;
                float simSteam = 0.0f;
                float simEmber = 0.0f;

                if (simSlot >= 0 && simSlot < 4)
                {
                    float2 localUv = saturate(relXZ * 0.5f + 0.5f);
                    float2 atlasUv = clamp(lerp(qUvMin, qUvMax, localUv), qUvMin, qUvMax);
                    float4 simSample = tSim.SampleLevel(sLin, atlasUv, 0.0f);
                    simTemp  = simSample.r;
                    simSteam = simSample.b;
                    simEmber = simSample.a;
                }
                else
                {
                    // Analytic fallback for patches 5..32 beyond the 4 GPU FireyJS slots
                    float n = Fbm3(float3(relXZ * 3.2f, tSec * 0.8f + seed * 0.07f));
                    float ring = saturate(1.0f - rDist * rDist) * fuel;
                    simTemp  = ring * smoothstep(0.28f, 0.85f, n) * (1.25f - rainQ * 0.75f);
                    simEmber = ring * 0.75f;
                    simSteam = ring * rainQ * 0.85f;
                }

                // 3D flame tongue height modulated by FireyJS temperature
                float turb = ValueNoise3D(wp * 3.1f - float3(windSway.x * tSec * 1.4f, tSec * 2.8f, windSway.y * tSec * 1.4f));
                float flameMaxH = saturate(simTemp * 0.65f + 0.15f) * (0.65f + 0.55f * turb);
                float flameEnv = smoothstep(-0.05f, 0.12f, h) * (1.0f - smoothstep(flameMaxH * 0.45f, max(flameMaxH, 0.15f), hClamped));
                float flameDens = saturate(simTemp * flameEnv * softDepth);

                if (flameDens > 0.01f)
                {
                    float tempU = saturate(simTemp * 0.68f * (1.0f - hClamped * 0.65f) + 0.12f * turb);
                    float4 bb = tLut.SampleLevel(sLin, float2(tempU, 0.5f), 0.0f);
                    accumCol += trans * bb.rgb * (flameDens * dtStep * 2.6f);
                    peakHeat = max(peakHeat, bb.a * saturate(flameDens * 1.5f + simEmber * 0.6f));
                }

                // Glowing ground ember bed near h ~ 0
                if (hClamped < 0.22f && simEmber > 0.05f)
                {
                    float bed = (1.0f - hClamped / 0.22f) * simEmber * softDepth;
                    float4 bbBed = tLut.SampleLevel(sLin, float2(saturate(0.18f + simEmber * 0.28f), 0.5f), 0.0f);
                    accumCol += trans * bbBed.rgb * (bed * dtStep * 1.9f);
                    peakHeat = max(peakHeat, 0.65f * bed);
                }

                // Rain-quenched white steam / dark brush smoke rising smoothly
                float vaporDens = simSteam * smoothstep(0.0f, 0.35f, hClamped) * (1.0f - smoothstep(0.65f, 1.0f, hClamped)) * softDepth;
                if (vaporDens > 0.01f)
                {
                    float stepAlpha = 1.0f - exp(-vaporDens * 2.1f * dtStep);
                    // Rain-quenched steam is bright cool-white; dry brush smoke is dark warm-gray
                    float3 vaporCol = lerp(float3(0.12f, 0.11f, 0.10f), float3(0.72f, 0.76f, 0.80f), saturate(rainQ * 1.5f))
                                    * max(vVfxTuning.w, 0.22f);
                    accumCol += trans * vaporCol * stepAlpha;
                    trans *= (1.0f - stepAlpha);
                    if (trans < 0.04f)
                        break;
                }
            }
        }
        t += dtStep;
    }

    accumCol *= distFade;
    float accumAlpha = (1.0f - trans) * distFade;
    if (vVfxTuning.y < 0.5f)
        accumCol = accumCol / (1.0f + accumCol * 0.28f);

    outColor = float4(accumCol, accumAlpha);
    outHeat = saturate(peakHeat * distFade);
}

float4 PSVolBrushFire(VSVolVfxOut inp) : SV_Target0
{
    float4 col;
    float heat;
    EvalBrushFire(inp, col, heat);
    return col;
}

PSHeatOut PSVolBrushFireHeat(VSVolVfxOut inp)
{
    PSHeatOut o;
    float heat;
    EvalBrushFire(inp, o.color, heat);
    float h = (heat > 0.04f) ? heat : 0.0f;
    o.heat = float4(h, h, h, 0.0f);
    return o;
}
