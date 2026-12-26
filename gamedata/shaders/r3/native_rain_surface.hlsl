// ============================================================================
// NextRay-Engine — Pass 3b: Full-Res G-Buffer Wetness, Priority-Flood Puddles,
//   Analytical Impact Ripples & Exact Atmospherics Double-LSB Preservation
// ============================================================================
// Bound with EBlendMode::WetnessMrt:
//   - SV_Target0 (rt_Position): write mask R|G ONLY (preserves .z depth & .a mtl!)
//   - SV_Target1 (rt_Color)   : write mask RGBA

#include "native_rain_common.hlsli"

struct VSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

struct PSOut
{
    float4 posRG : SV_Target0;
    float4 col   : SV_Target1;
};

VSOut VSMain(uint vid : SV_VertexID)
{
    VSOut o;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    o.uv = uv;
    return o;
}

PSOut PSMain(VSOut i)
{
    Texture2D<float4>                tPosCopy     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    Texture2D<float4>                tColCopy     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];
    Texture2D<float4>                tMotionVecs  = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    Texture2D<float>                 tShelter     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];
    Texture2D<float4>                tPuddleMap   = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(4)];
    StructuredBuffer<SRainRippleGPU> tRippleCells = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(5)];
    SamplerState                     sLinearClamp = SamplerDescriptorHeap[RAIN_BINDLESS_IDX(6)];

    int2 maxPix = int2(vScreenParams.xy) - 1;
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), maxPix);

    float4 gpos = tPosCopy.Load(int3(px, 0));
    float viewZ = gpos.z;
    if (viewZ <= 0.001f || viewZ > 150.0f || isnan(viewZ) || isinf(viewZ))
        discard;

    float4 mv = tMotionVecs.Load(int3(px, 0));
    if (abs(mv.b) > 0.9f) // Skip HUD / weapon viewmodel
        discard;

    float4 gcol = tColCopy.Load(int3(px, 0));
    float mtl = DxrUnpackMtl(gpos.w);
    float hemi = DxrUnpackHemi(gpos.w, vFlags.w);
    float3 viewN = DxrUnpackViewNormal(gpos.xy, vFlags.z);
    float3 worldN = normalize(mul(float4(viewN, 0.0f), mInvView).xyz);

    float2 uv = (float2(px) + 0.5f) * vScreenParams.zw;
    float3 viewPos = DxrReconstructViewPos(uv, viewZ, vProjParams);
    float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;

    bool isFlora = DxrIsFloraMtl(mtl) || DxrIsFloraTag(mv.b);
    bool isAtmos = (vFlags.y != 0u);
    bool isAtmosPbrTerrain = isAtmos && (abs(mtl * (31.0f / 1.333333f) - 30.0f) < 0.25f);
    bool isAtmosWorldPbr = isAtmos && DxrIsAtmosPbrWorldOrHud(mtl, false);

    // 1. Evaluate sky exposure / rain shelter
    float shelter = 1.0f;
    if (vRainConfig.w > 0.5f)
    {
        // Half-res DXR shelter texture
        shelter = saturate(tShelter.SampleLevel(sLinearClamp, uv, 0.0f));
    }
    else
    {
        // Heightfield / hemi sky-exposure fallback when r5_rt_rain_shelter_dxr == 0
        shelter = smoothstep(0.08f, 0.40f, hemi) * saturate(vSunColor.w * 0.85f + 0.15f);
    }

    float wetness = saturate(vRainParams.y);
    float distFade = 1.0f - smoothstep(95.0f, 145.0f, viewZ);
    float upMask = smoothstep(-0.12f, 0.55f, worldN.y);
    float surfWet = wetness * shelter * upMask * distFade;

    // 2. Priority-Flood Puddle evaluation (r5_rt_rain_puddles: 0=off, 1=blend, 2=pure Priority-Flood)
    uint puddleMode = uint(vRainConfig.y);
    float puddleMask = 0.0f;
    float capillaryWet = 0.0f;

    float existingAtmosPuddle = 0.0f;
    if (isAtmosPbrTerrain)
    {
        uint a = f32tof16(gpos.x) & 0x7FFFu;
        uint span = (uint)clamp(13 - (int)(a >> 10), 1, 4);
        uint mBits = (1u << span) - 1u;
        existingAtmosPuddle = (float)(a & mBits) / (float)mBits;
    }

    if (puddleMode > 0u && !isFlora)
    {
        float4 pud = RainSamplePuddleMap(tPuddleMap, worldPos.xz);
        float wSpill = pud.x;
        float maxDepth = pud.y;
        float capRim = pud.w;
        float puddleFill = saturate(vPuddleGridExtra.y);

        float geomPuddle = 0.0f;
        if (wSpill > RAIN_NO_ELEVATION && shelter > 0.15f && worldN.y > 0.82f)
        {
            float wCur = wSpill - (1.0f - puddleFill) * maxDepth;
            float waterDepth = max(0.0f, wCur - worldPos.y);
            geomPuddle = smoothstep(0.002f, 0.025f, waterDepth)
                * smoothstep(0.82f, 0.94f, worldN.y)
                * smoothstep(0.15f, 0.42f, shelter)
                * distFade;
        }

        capillaryWet = capRim * saturate(puddleFill * 1.4f)
            * smoothstep(0.15f, 0.42f, shelter)
            * smoothstep(0.75f, 0.92f, worldN.y)
            * distFade;

        if (puddleMode == 1u)
        {
            // Blend mode: combine Priority-Flood puddles with shelter-gated Atmos/procedural puddles
            float gatedLegacy = existingAtmosPuddle * smoothstep(0.15f, 0.42f, shelter) * wetness;
            puddleMask = saturate(max(geomPuddle, gatedLegacy * 0.65f));
        }
        else
        {
            // Pure Priority-Flood mode: strictly use baked hydrological depressions
            puddleMask = saturate(geomPuddle);
        }
    }

    surfWet = max(surfWet, capillaryWet);

    // Early discard if pixel is completely dry AND does not need Atmos terrain puddle bit clearing
    if (surfWet <= 0.002f && puddleMask <= 0.002f && !(isAtmosPbrTerrain && puddleMode > 0u))
        discard;

    // 3. Analytical impact ripples on puddles (3x3 spatial-hashed toroidal cells)
    float3 newWorldN = worldN;
    if (puddleMask > 0.04f)
    {
        // Flatten puddle water surface toward horizontal plane (0, 1, 0)
        float3 flatN = float3(0.0f, 1.0f, 0.0f);
        if (vRainConfig.z > 0.5f && viewZ < 32.0f)
        {
            float2 ripGrad = RainEvalRippleGrad(tRippleCells, worldPos.xz, vRainParams.w);
            float ripFade = 1.0f - smoothstep(22.0f, 32.0f, viewZ);
            float2 gXZ = clamp(ripGrad * (0.24f * ripFade), -0.45f, 0.45f);
            flatN = normalize(float3(gXZ.x, 1.0f, gXZ.y));
        }
        newWorldN = normalize(lerp(worldN, flatN, smoothstep(0.04f, 0.35f, puddleMask)));
    }

    float3 newViewN = normalize(mul(float4(newWorldN, 0.0f), mView).xyz);
    float2 encN = RainPackViewNormal(newViewN, vFlags.z);

    // 4. Wet surface darkening & gloss boost (preserve metals & cloth realism)
    float3 newRgb = gcol.rgb;
    float newGloss = gcol.a;

    float metalMask = (isAtmosWorldPbr && !DxrAtmosPbrCloth(gcol)) ? DxrAtmosPbrMetal(gcol) : 0.0f;
    float porous = (1.0f - metalMask) * (isFlora ? 0.55f : 1.0f);
    float darkenW = max(surfWet * 0.85f, puddleMask) * porous;
    newRgb = saturate(newRgb * lerp(1.0f, 0.62f, darkenW));

    float wetGlossTarget = isFlora ? 0.52f : 0.82f;
    newGloss = max(newGloss, lerp(newGloss, wetGlossTarget, surfWet * 0.85f));
    if (puddleMask > 0.04f)
        newGloss = lerp(newGloss, 0.96f, smoothstep(0.04f, 0.35f, puddleMask));

    // 5. Exact Atmospherics Double-LSB Preservation
    if (isAtmos)
    {
        // (a) Preserve rt_Color.rgb 2-bit cloth/metalness LSBs on Atmos PBR world pixels
        if (isAtmosWorldPbr)
        {
            uint3 lsb = ((uint3)round(saturate(gcol.rgb) * 255.0f)) & 3u;
            uint3 qRgb = (((uint3)round(saturate(newRgb) * 255.0f)) & ~3u) | lsb;
            newRgb = float3(qRgb) * (1.0f / 255.0f);
        }

        // (b) Pack rt_Position.x FP16 puddle LSBs on ALL Atmos PBR terrain pixels
        // (explicitly clears q = 0u on dry/sheltered terrain when puddleMode > 0 so Atmos puddles never leak under roofs;
        //  when puddleMode == 0, preserves existingAtmosPuddle bits without flattening normals or adding ripples!)
        if (isAtmosPbrTerrain)
        {
            float atmosPackMask = (puddleMode == 0u) ? existingAtmosPuddle : puddleMask;
            uint h = f32tof16(encN.x);
            uint signBit = h & 0x8000u;
            uint mag = h & 0x7FFFu;
            uint span = (uint)clamp(13 - (int)(mag >> 10), 1, 4);
            uint mBits = (1u << span) - 1u;
            uint q = 0u;
            if (atmosPackMask > 0.04f)
                q = max(1u, (uint)round(saturate(atmosPackMask) * (float)mBits));
            encN.x = f16tof32(signBit | (mag & ~mBits) | q);
        }
    }

    PSOut o;
    o.posRG = float4(encN.x, encN.y, 0.0f, 0.0f);
    o.col   = float4(newRgb, saturate(newGloss));
    return o;
}
