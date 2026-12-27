// ============================================================================
// NextRay-Engine — Wave 5.4a (Part E.3a): Unified SDR Tonemapper & HDR10
// Visual Calibration Pattern (`r5_native_tonemap.hlsl`, SM 6.6 Bindless)
// ============================================================================
// Modes (r4_tonemap_mode):
//   1 = AgX
//   2 = AgX Punchy
//   3 = Khronos PBR Neutral
//   4 = ACES 2.0
// Also provides PSHdr10Calibrate (r4_hdr10_calibrate 1): split paper-white
// diffuse reference checkerboard (left) vs peak-nit clipping test patch (right)
// in BT.2020 ST.2084 PQ so players can dial r4_hdr10_peak_nits until the right
// test square just vanishes into the surround.
// ============================================================================

cbuffer NativeTonemapBindlessCB : register(b0)
{
    uint4 g_tmIdx[4];
};
#define TM_IDX(i) (g_tmIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

cbuffer NativeTonemapCB : register(b1)
{
    float4 vScreenParams;  // x = width, y = height, z = 1/width, w = 1/height
    float4 vTonemapParams; // x = tonemapMode (1..4), y = paperWhiteNits, z = peakNits, w = frameSeed
};

struct VSTonemapOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSTonemapOut VSNativeTonemap(uint vid : SV_VertexID)
{
    VSTonemapOut o;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    o.uv  = uv;
    return o;
}

float LuminanceRec709(float3 c)
{
    return dot(c, float3(0.2126390f, 0.7151687f, 0.0721923f));
}

float3 ApplyST2084PQ(float3 norm)
{
    static const float m1 = 2610.0f / 4096.0f / 4.0f;
    static const float m2 = 2523.0f / 4096.0f * 128.0f;
    static const float c1 = 3424.0f / 4096.0f;
    static const float c2 = 2413.0f / 4096.0f * 32.0f;
    static const float c3 = 2392.0f / 4096.0f * 32.0f;
    float3 cp = select(norm > 0.0f, pow(max(norm, 1e-10f), m1), 0.0f);
    return select(norm > 0.0f, pow(max((c1 + c2 * cp) / (1.0f + c3 * cp), 1e-6f), m2), 0.0f);
}

float3 AgXDefaultContrastApprox(float3 x)
{
    static const float A =  15.122061f;
    static const float B = -38.901506f;
    static const float C =  30.376821f;
    static const float D =  -5.9293431f;
    static const float E =   0.2078625f;
    static const float F =   0.12410293f;
    return x * (F + x * (E + x * (D + x * (C + x * (B + x * A)))));
}

float3 TonemapAgX(float3 color, bool punchy)
{
    static const float3x3 kAgxInput = {
        { 0.842479062253094f,  0.0784335999999992f, 0.0792237451477643f },
        { 0.0423282422610123f, 0.878468636469772f,  0.0791661274605434f },
        { 0.0423756549057051f, 0.0784336f,          0.879142973793104f  }
    };
    static const float3x3 kAgxOutput = {
        {  1.19687900512017f,   -0.0980208811401368f, -0.0990297440797205f },
        { -0.0528968517574562f,  1.15190312990417f,   -0.0989611768448433f },
        { -0.0529716355144438f, -0.0980434501171241f,  1.15107367264116f   }
    };
    static const float kMinEv = -12.47393f;
    static const float kMaxEv =   4.026069f;

    float3 c = mul(kAgxInput, max(color, 0.0f));
    c = clamp((log2(max(c, 1e-10f)) - kMinEv) / (kMaxEv - kMinEv), 0.0f, 1.0f);
    c = AgXDefaultContrastApprox(c);

    if (punchy)
    {
        float luma = LuminanceRec709(c);
        c = select(c > 0.0f, pow(max(c, 1e-6f), 1.35f), 0.0f);
        c = lerp(luma.xxx, c, 1.4f);
    }

    c = mul(kAgxOutput, c);
    return saturate(select(c > 0.0f, pow(max(c, 1e-6f), 2.2f), 0.0f));
}

float3 TonemapKhronosPBRNeutral(float3 color)
{
    static const float kStartCompression = 0.8f - 0.04f;
    static const float kDesaturation = 0.15f;

    color = max(color, 0.0f);
    float x = min(color.r, min(color.g, color.b));
    float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < kStartCompression)
        return saturate(color);

    static const float d = 1.0f - kStartCompression;
    float newPeak = 1.0f - d * d / (peak + d - kStartCompression);
    color *= newPeak / max(peak, 1e-5f);

    float g = 1.0f - 1.0f / (kDesaturation * (peak - newPeak) + 1.0f);
    return saturate(lerp(color, newPeak.xxx, g));
}

float3 TonemapACES2(float3 color)
{
    static const float3x3 kRec709ToAP1 = {
        { 0.61309740f, 0.33952315f, 0.04737945f },
        { 0.07019372f, 0.91635388f, 0.01345240f },
        { 0.02061559f, 0.10956977f, 0.86981464f }
    };
    static const float3x3 kAP1ToRec709 = {
        {  1.70505099f, -0.62179212f, -0.08325887f },
        { -0.13025642f,  1.14080474f, -0.01054832f },
        { -0.02400336f, -0.12896898f,  1.15297234f }
    };
    static const float3x3 kAces2Inset = {
        { 0.92f, 0.05f, 0.03f },
        { 0.03f, 0.94f, 0.03f },
        { 0.03f, 0.05f, 0.92f }
    };
    static const float3x3 kAces2Outset = {
        {  1.09131f, -0.05647f, -0.03484f },
        { -0.03382f,  1.06794f, -0.03412f },
        { -0.03402f, -0.05656f,  1.09058f }
    };

    float3 ap1 = max(mul(kRec709ToAP1, max(color, 0.0f)), 0.0f);
    ap1 = mul(kAces2Inset, ap1);

    static const float g = 1.18f;
    static const float midGrey = 0.18f;
    float midPow = pow(midGrey, g);
    float s = midPow * (1.0f / midGrey - 1.0f);

    float3 xPow = select(ap1 > 0.0f, pow(max(ap1, 1e-6f), g), 0.0f);
    float3 mapped = xPow / (xPow + s);

    float wPow = pow(2.5f, g);
    float wScale = wPow / (wPow + s);
    mapped = saturate(mapped / max(wScale, 1e-4f));

    float lum = dot(mapped, float3(0.2722287f, 0.6740818f, 0.0536895f));
    float desat = smoothstep(0.65f, 0.98f, lum) * 0.45f;
    mapped = lerp(mapped, lum.xxx, desat);

    mapped = mul(kAces2Outset, mapped);
    return saturate(mul(kAP1ToRec709, mapped));
}

float InterleavedGradientNoise(float2 pos)
{
    float3 magic = float3(0.06711056f, 0.00583715f, 52.9829189f);
    return frac(magic.z * frac(dot(pos, magic.xy)));
}

float4 PSNativeTonemap(VSTonemapOut i) : SV_Target0
{
    Texture2D<float4> tSrc = ResourceDescriptorHeap[TM_IDX(0)];
    SamplerState      sLin = SamplerDescriptorHeap[TM_IDX(1)];

    float4 src = tSrc.SampleLevel(sLin, i.uv, 0.0f);
    float3 lin = select(src.rgb > 0.0f, pow(max(src.rgb, 1e-6f), 2.2f), 0.0f);

    float mode = vTonemapParams.x;
    float3 mapped;
    if (mode < 1.5f)
        mapped = TonemapAgX(lin, false);
    else if (mode < 2.5f)
        mapped = TonemapAgX(lin, true);
    else if (mode < 3.5f)
        mapped = TonemapKhronosPBRNeutral(lin);
    else
        mapped = TonemapACES2(lin);

    float3 srgb = select(mapped > 0.0f, pow(max(saturate(mapped), 1e-6f), 1.0f / 2.2f), 0.0f);

    // Subtle 8-bit TPDF dither to prevent banding in dark Zone interiors
    float n1 = InterleavedGradientNoise(i.pos.xy + vTonemapParams.w * 7.0f);
    float n2 = InterleavedGradientNoise(i.pos.xy + float2(17.0f, 31.0f) + vTonemapParams.w * 13.0f);
    srgb = saturate(srgb + (n1 - n2) / 255.0f);

    return float4(srgb, src.a);
}

// ============================================================================
// HDR10 Visual Calibration Pattern (r4_hdr10_calibrate 1)
// Left half:  Paper-white diffuse checkerboard (r4_hdr10_paper_white_nits)
// Right half: Peak-nit clipping test patch (r4_hdr10_peak_nits vs 10000-nit PQ
//             surround) - raise r4_hdr10_peak_nits until the center square and
//             checkerboard just vanish into the white surround.
// ============================================================================
float4 PSHdr10Calibrate(VSTonemapOut i) : SV_Target0
{
    float paperWhite = clamp(vTonemapParams.y, 10.0f, 10000.0f);
    float peakNits   = clamp(max(vTonemapParams.z, paperWhite), 10.0f, 10000.0f);

    int2 px = int2(i.pos.xy);
    int2 cell = px / 48;
    bool checker = (((cell.x + cell.y) & 1) != 0);

    float nits = paperWhite;

    // 2px neutral center divider
    if (abs(i.uv.x - 0.5f) < vScreenParams.z * 1.5f)
    {
        nits = 18.0f;
    }
    else if (i.uv.x < 0.5f)
    {
        // Left half: Paper-white diffuse reference checkerboard + solid center paper-white patch
        float2 localUv = float2(i.uv.x * 2.0f, i.uv.y);
        float2 d = abs(localUv - 0.5f);
        if (max(d.x, d.y) < 0.22f)
            nits = paperWhite;
        else
            nits = checker ? paperWhite : (paperWhite * 0.55f);
    }
    else
    {
        // Right half: Peak-nit clipping calibration (10000-nit max PQ surround vs peakNits checkerboard & center square)
        float2 localUv = float2((i.uv.x - 0.5f) * 2.0f, i.uv.y);
        float2 d = abs(localUv - 0.5f);
        if (max(d.x, d.y) < 0.24f)
            nits = peakNits;
        else if (max(d.x, d.y) < 0.38f)
            nits = checker ? peakNits : 10000.0f;
        else
            nits = 10000.0f;
    }

    float3 pq = ApplyST2084PQ((nits / 10000.0f).xxx);
    return float4(pq, 1.0f);
}
