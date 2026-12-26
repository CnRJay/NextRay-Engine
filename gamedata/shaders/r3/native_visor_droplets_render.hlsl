// ============================================================================
// NextRay-Engine — Full-Res Physical Gas-Mask / Visor Droplet Composite
//   Two-Interface Snell Refraction (IOR = 1.333) + Total Internal Reflection Rim
//   + Schlick Fresnel Sky / Sun / Lightning Specular Glints (SM 6.6 Bindless)
// ============================================================================

cbuffer VisorBindlessIndices : register(b0)
{
    uint4 g_VisorBindless[4];
};
#define VISOR_BINDLESS_IDX(i) (g_VisorBindless[uint(i) >> 2u][uint(i) & 3u])

// Exact 160-byte parity with CVisorRainDX12::SVisorCB
cbuffer SVisorCB : register(b1)
{
    float4 vPaneParams;     // x = paneW (mm), y = paneH (mm), z = cellSize (6.0), w = invCellSize
    float4 vScreenParams;   // x = fullW, y = fullH, z = 1/fullW, w = 1/fullH
    float4 vHalfParams;     // x = halfW, y = halfH, z = 1/halfW, w = 1/halfH
    float4 vSimParams;      // x = substepDt (h), y = totalDt, z = engineTime, w = rainSpawnRate
    float4 vAccelParams;    // x = gx (mm/s^2), y = gy (mm/s^2), z = windPushX (mm/s^2), w = evapRate
    float4 vControlParams;  // x = dropsControl (0..1), y = maskDirt (0..1), z = wiperPrev (0..1), w = wiperCurr (0..1)
    float4 vLightDir;       // xyz = view-space dir toward primary light, w = sunIntensity
    float4 vLightColor;     // rgb = primary light color, w = skyBrightness
    float4 vHemiColor;      // rgb = hemi ambient color, w = isHdr10 (0/1)
    uint4  vGridParams;     // x = gridW, y = gridH, z = frameSeed, w = flags
};

struct VSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint vid : SV_VertexID)
{
    VSOut o;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    o.uv = uv;
    return o;
}

float4 PSMain(VSOut i) : SV_Target0
{
    Texture2D<float4> tSceneColor  = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    Texture2D<float4> tRefractMap  = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    SamplerState      sLinearClamp = SamplerDescriptorHeap[VISOR_BINDLESS_IDX(2)];

    float2 uv = i.uv;
    float4 baseSample = tSceneColor.SampleLevel(sLinearClamp, uv, 0.0f);

    // Light 5-tap smoothing of the half-res refraction map to eliminate half-res stairstepping on tiny beads
    float2 hTexel = vHalfParams.zw * 0.55f;
    float4 rC = tRefractMap.SampleLevel(sLinearClamp, uv, 0.0f);
    float4 rL = tRefractMap.SampleLevel(sLinearClamp, uv + float2(-hTexel.x, 0.0f), 0.0f);
    float4 rR = tRefractMap.SampleLevel(sLinearClamp, uv + float2( hTexel.x, 0.0f), 0.0f);
    float4 rU = tRefractMap.SampleLevel(sLinearClamp, uv + float2(0.0f, -hTexel.y), 0.0f);
    float4 rD = tRefractMap.SampleLevel(sLinearClamp, uv + float2(0.0f,  hTexel.y), 0.0f);
    float4 refData = rC * 0.52f + (rL + rR + rU + rD) * 0.12f;

    float coverage = refData.z;
    float heightMm = refData.w;
    if (coverage <= 0.004f || heightMm <= 0.002f)
        return baseSample;

    // Surface normal from analytical dome gradient (dh/dx, dh/dy)
    float2 grad = refData.xy;
    float3 N = normalize(float3(-grad.x, -grad.y, 1.0f));
    float ci = N.z;

    // Two-interface Snell refraction (water IOR = 1.333)
    static const float kIor = 1.333f;
    static const float kIorSq = kIor * kIor;
    float K = 1.0f - kIorSq * (1.0f - ci * ci);

    // Schlick Fresnel (F0 = 0.02 for water)
    float fresnel = 0.02f + 0.98f * pow(1.0f - saturate(ci), 5.0f);

    // Specular & sky dome reflection from live sun / lightning / hemi
    float3 V = float3(0.0f, 0.0f, 1.0f);
    float3 L = normalize(float3(vLightDir.x, -vLightDir.y, max(vLightDir.z, 0.25f)));
    float3 H = normalize(V + L);
    float ndh = saturate(dot(N, H));
    float specSharp = pow(ndh, 96.0f) * 1.45f + pow(ndh, 18.0f) * 0.18f;
    float3 specGlint = vLightColor.rgb * (specSharp * (0.25f + 0.75f * vLightDir.w));

    // Sky reflection lobe (brighter near top of dome facing sky)
    float skyUp = saturate(-N.y * 0.55f + 0.45f);
    float3 skyRefl = vHemiColor.rgb * (0.45f + 0.75f * skyUp) * (0.35f + 0.65f * vLightColor.w);

    float3 dropColor;
    if (K > 0.0f)
    {
        // Converging convex-lens refraction with physical chromatic dispersion (n_blue > n_red)
        float invSqrtK = rsqrt(max(K, 0.08f));
        float refrMag = (0.016f + 0.011f * min(heightMm, 2.5f)) * min(invSqrtK, 2.6f);
        float aspectScaleX = vScreenParams.y * vScreenParams.z;
        float2 refrOffset = N.xy * refrMag * float2(aspectScaleX, 1.0f);

        float2 uvR = saturate(uv - refrOffset * 0.945f);
        float2 uvG = saturate(uv - refrOffset);
        float2 uvB = saturate(uv - refrOffset * 1.055f);

        float3 refrScene;
        refrScene.r = tSceneColor.SampleLevel(sLinearClamp, uvR, 0.0f).r;
        refrScene.g = tSceneColor.SampleLevel(sLinearClamp, uvG, 0.0f).g;
        refrScene.b = tSceneColor.SampleLevel(sLinearClamp, uvB, 0.0f).b;

        // Subtle lower-rim internal focus / caustic lift (real beads concentrate light toward bottom edge)
        float lowerCaustic = saturate(N.y * 0.85f) * (1.0f - ci) * 0.24f;
        refrScene *= (1.0f + lowerCaustic);

        // Mild grazing edge shadowing approaching the TIR boundary
        float tirApproach = smoothstep(0.0f, 0.28f, K);
        refrScene *= lerp(0.58f, 1.0f, tirApproach);

        dropColor = lerp(refrScene, skyRefl, saturate(fresnel * 0.62f)) + specGlint * (0.45f + 0.55f * fresnel);
    }
    else
    {
        // Total internal reflection (TIR) dark meniscus rim + crisp grazing glint
        float3 tirBase = baseSample.rgb * 0.36f;
        dropColor = tirBase + skyRefl * (fresnel * 0.48f) + specGlint * 0.65f;
    }

    float mask = smoothstep(0.004f, 0.18f, coverage);
    float3 finalRgb = lerp(baseSample.rgb, dropColor, mask);

    // Keep SDR within [0,1] while preserving linear HDR headroom on HDR10 targets
    if (vHemiColor.w < 0.5f)
        finalRgb = saturate(finalRgb);
    else
        finalRgb = max(finalRgb, float3(0.0f, 0.0f, 0.0f));

    return float4(finalRgb, baseSample.a);
}
