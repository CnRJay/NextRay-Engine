// ============================================================================
// NextRay-Engine — Physical CRT & Psy-Driven 3D PDA Analog Post-Process
// (`r5_crt_analog.hlsl`, SM 6.6 Bindless on RootSig B)
// ============================================================================
// Single-pass <0.15 ms fullscreen shader operating on `rt_ui_pda` via lazy
// scratch texture copy.
//   - Zero-psy (`psy <= 0.01`): 100% razor-sharp PDA text with subtle fine
//     subpixel micro-grille, micro-scanline cadence, and gentle phosphor warmth.
//   - Psy interference (`psy > 0.01`): H-sync tear bands, 3-tap YIQ chroma
//     smear + NTSC RGB separation / color-burst phase drift, rolling V-sync
//     hum bar, fine analog snow grain, and brief high-psy dropouts (`> 0.7`).
//   - HDR10 ST.2084 PQ safe: decodes PQ -> paper-white-normalized linear light
//     (strictly guarding pow on x > 0 so exact black stays 0.0) and re-encodes
//     ST.2084 PQ cleanly when `isHdr10 != 0`.
// ============================================================================

cbuffer CrtAnalogBindlessCB : register(b0)
{
    uint4 g_crtIdx[4];
};
#define CRT_IDX(i) (g_crtIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

cbuffer CrtAnalogCB : register(b1)
{
    float4 vScreenParams; // x = width, y = height, z = 1/width, w = 1/height
    float4 vCrtParams;    // x = psyInfluence [0..1], y = intensity [0..2], z = scanlines [0..1], w = timeSec
    float4 vHdrParams;    // x = isPqRec2020 (0/1), y = paperWhiteNits, z = pdaDisplayFactor, w = frameSeed
};

struct VSCrtOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSCrtOut VSCrtAnalog(uint vid : SV_VertexID)
{
    VSCrtOut o;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    o.uv  = uv;
    return o;
}

float Hash11(float p)
{
    p = frac(p * 0.1031f);
    p *= p + 33.33f;
    p *= p + p;
    return frac(p);
}

float Hash12(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.x + p3.y) * p3.z);
}

// ST.2084 PQ EOTF: PQ [0..1] -> linear [0..1] where 1.0 == 10,000 nits.
// Strictly preserves exact 0.0 black without pow(0, ...) NaN.
float3 ST2084PQToLinear(float3 pq)
{
    static const float m1 = 2610.0f / 4096.0f / 4.0f;
    static const float m2 = 2523.0f / 4096.0f * 128.0f;
    static const float c1 = 3424.0f / 4096.0f;
    static const float c2 = 2413.0f / 4096.0f * 32.0f;
    static const float c3 = 2392.0f / 4096.0f * 32.0f;

    float3 s = saturate(pq);
    float3 p = select(s > 0.0f, pow(max(s, 1e-10f), 1.0f / m2), 0.0f);
    float3 num = max(p - c1, 0.0f);
    float3 den = max(c2 - c3 * p, 1e-6f);
    float3 ratio = num / den;
    return select(ratio > 0.0f, pow(max(ratio, 1e-10f), 1.0f / m1), 0.0f);
}

// ST.2084 PQ OETF: linear [0..1] (1.0 == 10,000 nits) -> PQ [0..1].
// Strictly preserves exact 0.0 black.
float3 LinearToST2084PQ(float3 norm)
{
    static const float m1 = 2610.0f / 4096.0f / 4.0f;
    static const float m2 = 2523.0f / 4096.0f * 128.0f;
    static const float c1 = 3424.0f / 4096.0f;
    static const float c2 = 2413.0f / 4096.0f * 32.0f;
    static const float c3 = 2392.0f / 4096.0f * 32.0f;

    float3 n = saturate(norm);
    float3 cp = select(n > 0.0f, pow(max(n, 1e-10f), m1), 0.0f);
    float3 v = max((c1 + c2 * cp) / (1.0f + c3 * cp), 0.0f);
    return select(n > 0.0f, pow(max(v, 1e-10f), m2), 0.0f);
}

// Linear Rec.2020 <-> Rec.709 gamut transforms (ITU-R BT.2020 / BT.709, D65)
float3 Rec2020To709(float3 c2020)
{
    static const float3x3 kRec2020To709 = {
        {  1.66049100f, -0.58764114f, -0.07284986f },
        { -0.12455047f,  1.13289990f, -0.00834942f },
        { -0.01815076f, -0.10057890f,  1.11872966f }
    };
    return mul(kRec2020To709, c2020);
}

float3 Rec709To2020(float3 c709)
{
    static const float3x3 kRec709To2020 = {
        { 0.62740390f, 0.32928304f, 0.04331307f },
        { 0.06909729f, 0.91954040f, 0.01136232f },
        { 0.01639144f, 0.08801331f, 0.89559525f }
    };
    return mul(kRec709To2020, c709);
}

// Decode encoded buffer sample -> paper-white-normalized linear light (1.0 = white)
float3 DecodeToLinear(float3 encoded, bool isPqRec2020, float paperWhiteNits)
{
    float3 c = max(encoded, 0.0f);
    if (isPqRec2020)
    {
        float3 pqLin = ST2084PQToLinear(c);
        return pqLin * (10000.0f / max(paperWhiteNits, 10.0f));
    }
    return select(c > 0.0f, pow(max(c, 1e-10f), 2.2f), 0.0f);
}

// Re-encode paper-white-normalized linear light -> output buffer encoding
float3 EncodeFromLinear(float3 lin, bool isPqRec2020, float paperWhiteNits)
{
    float3 c = max(lin, 0.0f);
    if (isPqRec2020)
    {
        float3 norm = c * (max(paperWhiteNits, 10.0f) / 10000.0f);
        return LinearToST2084PQ(norm);
    }
    float3 s = saturate(c);
    return select(s > 0.0f, pow(max(s, 1e-10f), 1.0f / 2.2f), 0.0f);
}

// NTSC YIQ color transforms (Rec.709 linear-domain chroma smear & color-burst phase drift)
float3 RgbToYiq(float3 rgb)
{
    float y = dot(rgb, float3( 0.2990f,  0.5870f,  0.1140f));
    float i = dot(rgb, float3( 0.5959f, -0.2746f, -0.3213f));
    float q = dot(rgb, float3( 0.2115f, -0.5227f,  0.3112f));
    return float3(y, i, q);
}

float3 YiqToRgbRaw(float3 yiq)
{
    float r = yiq.x + 0.9563f * yiq.y + 0.6210f * yiq.z;
    float g = yiq.x - 0.2721f * yiq.y - 0.6474f * yiq.z;
    float b = yiq.x - 1.1070f * yiq.y + 1.7046f * yiq.z;
    return float3(r, g, b);
}

float4 PSCrtAnalog(VSCrtOut i) : SV_Target0
{
    Texture2D<float4> tPdaSrc      = ResourceDescriptorHeap[CRT_IDX(0)];
    SamplerState      sLinearClamp = SamplerDescriptorHeap[CRT_IDX(1)];

    const bool  isPqRec2020    = (vHdrParams.x > 0.5f);
    const float paperWhiteNits = max(vHdrParams.y, 80.0f);
    const float psy            = saturate(vCrtParams.x);
    const float intensity      = clamp(vCrtParams.y, 0.0f, 2.0f);
    const float scanStrength   = clamp(vCrtParams.z, 0.0f, 1.0f);
    const float timeSec        = vCrtParams.w;
    const float2 texel         = vScreenParams.zw;

    float2 sampleUv = i.uv;
    float  effPsy   = saturate((psy - 0.01f) / 0.99f) * clamp(intensity, 0.0f, 1.5f);

    // Strictly untouched & sharp PDA when healthy (effPsy <= 0) or intensity is dialed to 0
    if (intensity <= 1e-4f || effPsy <= 0.0f)
        return tPdaSrc.SampleLevel(sLinearClamp, i.uv, 0.0f);

    float  tearMask = 0.0f;
    float  dropout  = 0.0f;

    // ------------------------------------------------------------------------
    // 1. Psy-driven H-sync tear bands, micro line jitter & high-psy dropouts
    // ------------------------------------------------------------------------
    if (effPsy > 0.0f)
    {
        // High-psy intermittent signal dropout bursts (psy > 0.7)
        float highPsy = smoothstep(0.70f, 0.96f, psy);
        float burstSlot = floor(timeSec * 2.4f);
        float burstHash = Hash11(burstSlot * 17.31f + 3.7f);
        float burstFrac = frac(timeSec * 2.4f);
        float burstEnv  = smoothstep(0.0f, 0.08f, burstFrac) * (1.0f - smoothstep(0.18f, 0.32f, burstFrac));
        dropout = highPsy * step(0.55f, burstHash) * burstEnv;

        // Rolling horizontal H-sync tear bands
        float bandSlot = floor(i.uv.y * 44.0f + floor(timeSec * 8.5f) * 0.61f);
        float bandRand = Hash11(bandSlot * 13.73f + floor(timeSec * 11.0f) * 0.29f);
        float bandProb = lerp(0.95f, 0.52f, saturate(effPsy + dropout * 0.4f));
        float bandHit  = step(bandProb, bandRand);

        float bandDir  = (Hash11(bandSlot * 41.19f + 1.3f) - 0.5f) * 2.0f;
        float tearAmp  = (0.008f + 0.032f * effPsy * effPsy + 0.045f * dropout) * effPsy;
        float fineJit  = (Hash11(floor(i.pos.y) * 0.73f + floor(timeSec * 45.0f) * 19.1f) - 0.5f)
                       * 0.0045f * effPsy * effPsy;

        // Subtle V-sync vertical hold wobble at elevated psy
        float vHold = sin(timeSec * 19.0f) * 0.0035f * smoothstep(0.45f, 1.0f, effPsy)
                    + (Hash11(floor(timeSec * 16.0f) * 7.1f) - 0.5f) * 0.012f * dropout;

        sampleUv.x = frac(sampleUv.x + bandHit * bandDir * tearAmp + fineJit + 1.0f);
        sampleUv.y = clamp(sampleUv.y + vHold, 0.0f, 1.0f);
        tearMask   = bandHit;
    }

    // ------------------------------------------------------------------------
    // 2. Sample PDA UI (zero offset & razor-sharp when psy <= 0.01)
    // ------------------------------------------------------------------------
    float4 srcCenter = tPdaSrc.SampleLevel(sLinearClamp, sampleUv, 0.0f);
    float3 linColor  = DecodeToLinear(srcCenter.rgb, isPqRec2020, paperWhiteNits);

    if (effPsy > 0.0f)
    {
        // Horizontal NTSC RGB chromatic separation + 3-tap YIQ chroma smear
        float caPx = (0.75f + 3.75f * effPsy + 2.5f * tearMask + 3.5f * dropout) * effPsy;
        float2 caOffset = float2(caPx * texel.x, 0.0f);

        float3 linL = DecodeToLinear(tPdaSrc.SampleLevel(sLinearClamp, saturate(sampleUv - caOffset), 0.0f).rgb, isPqRec2020, paperWhiteNits);
        float3 linR = DecodeToLinear(tPdaSrc.SampleLevel(sLinearClamp, saturate(sampleUv + caOffset), 0.0f).rgb, isPqRec2020, paperWhiteNits);

        // Convert Rec.2020 -> Rec.709 before NTSC YIQ so wide-gamut PQ colors never hue-shift
        float3 linC709 = isPqRec2020 ? Rec2020To709(linColor) : linColor;
        float3 linL709 = isPqRec2020 ? Rec2020To709(linL)     : linL;
        float3 linR709 = isPqRec2020 ? Rec2020To709(linR)     : linR;

        // Preserve crisp center luminance Y while smearing I/Q chroma across 3 taps
        float3 yiqC = RgbToYiq(linC709);
        float3 yiqL = RgbToYiq(linL709);
        float3 yiqR = RgbToYiq(linR709);
        float2 iqSmear = yiqC.yz * 0.50f + (yiqL.yz + yiqR.yz) * 0.25f;

        // Color-burst phase unlock drift (analog NTSC hue wobble on tear bands / high psy)
        float phaseAngle = (sin(i.uv.y * 160.0f + timeSec * 26.0f) * 0.22f + tearMask * 0.55f) * effPsy * effPsy;
        float cs = cos(phaseAngle);
        float sn = sin(phaseAngle);
        float2 iqRot = float2(iqSmear.x * cs - iqSmear.y * sn, iqSmear.x * sn + iqSmear.y * cs);

        float3 yiqRgb709 = YiqToRgbRaw(float3(yiqC.x, iqRot));
        float3 yiqMerged = isPqRec2020 ? max(Rec709To2020(yiqRgb709), 0.0f) : max(yiqRgb709, 0.0f);
        float3 rgbSplit  = float3(linR.r, linColor.g, linL.b);

        linColor = lerp(yiqMerged, rgbSplit, saturate(0.32f * effPsy + 0.35f * tearMask));
    }

    // ------------------------------------------------------------------------
    // 3. Subtle Fine Subpixel Micro-Grille, Micro-Scanline & Phosphor Warmth
    //    (strictly neutral 1.0 when effPsy <= 0.0; ramps smoothly with psy)
    // ------------------------------------------------------------------------
    const float crtPresence = (effPsy > 0.0f) ? smoothstep(0.0f, 0.15f, effPsy) : 0.0f;

    float subAmt  = 0.032f * scanStrength * min(intensity, 1.25f) * crtPresence;
    float scanAmt = (0.024f + 0.055f * effPsy) * scanStrength * min(intensity, 1.25f) * crtPresence;

    uint subIdx = uint(i.pos.x) % 3u;
    float3 subMask = (subIdx == 0u) ? float3(1.0f + subAmt, 1.0f - 0.5f * subAmt, 1.0f - 0.5f * subAmt)
                   : (subIdx == 1u) ? float3(1.0f - 0.5f * subAmt, 1.0f + subAmt, 1.0f - 0.5f * subAmt)
                                    : float3(1.0f - 0.5f * subAmt, 1.0f - 0.5f * subAmt, 1.0f + subAmt);

    float scanWave = sin(i.pos.y * 3.14159265f);
    float scanMod  = 1.0f - scanAmt * (0.5f - 0.5f * scanWave * scanWave);

    // Gentle warm phosphor balance (neutral 1.0 when effPsy <= 0.0)
    float3 warmth = (effPsy > 0.0f)
        ? lerp(float3(1.0f, 1.0f, 1.0f), float3(1.015f, 1.002f, 0.980f), saturate(0.45f * intensity) * crtPresence)
        : float3(1.0f, 1.0f, 1.0f);

    // Gentle outer edge vignette (neutral 1.0 when effPsy <= 0.0)
    float2 edge = i.uv * 2.0f - 1.0f;
    float  vig  = (effPsy > 0.0f)
        ? (1.0f - 0.055f * saturate(dot(edge, edge) * 0.5f) * min(intensity, 1.2f) * crtPresence)
        : 1.0f;

    linColor *= subMask * scanMod * warmth * vig;

    // ------------------------------------------------------------------------
    // 4. Rolling V-Sync Hum Bar, Analog Snow Grain & High-Psy Signal Dropout
    // ------------------------------------------------------------------------
    if (effPsy > 0.0f)
    {
        // Rolling AC hum bar (bright/dark band sweeping vertically)
        float humPos   = frac(i.uv.y - timeSec * 0.34f);
        float humBand  = exp(-pow((humPos - 0.5f) * 9.5f, 2.0f));
        float humDip   = exp(-pow((frac(humPos + 0.08f) - 0.5f) * 14.0f, 2.0f));
        linColor *= 1.0f + (humBand * 0.22f - humDip * 0.16f) * effPsy;

        // Fine analog snow grain (spatio-temporal)
        float grain = Hash12(floor(i.pos.xy) + float2(frac(timeSec * 37.3f) * 913.0f, vHdrParams.w * 17.0f));
        float snowStrength = (0.045f * effPsy + 0.135f * effPsy * effPsy + 0.28f * dropout);
        float snowSpike = smoothstep(0.72f, 0.99f, grain);
        linColor = lerp(linColor, linColor * (0.85f + 0.30f * grain), saturate(0.35f * effPsy));
        linColor += (snowSpike * 0.45f + grain * 0.12f) * snowStrength;

        // Tear-band static line highlight
        linColor += tearMask * (0.06f * effPsy * grain);

        // High-psy dropout luma dip (keeps screen readable while flashing sync loss)
        linColor *= (1.0f - 0.55f * dropout);
    }

    float3 encodedOut = EncodeFromLinear(max(linColor, 0.0f), isPqRec2020, paperWhiteNits);
    return float4(encodedOut, srcCenter.a);
}
