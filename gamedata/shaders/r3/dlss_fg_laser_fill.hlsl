// ============================================================================
// NextRay-Engine — Wave 5.3d (Part B.1): Frame Generation Laser / Thin-HUD
// Inpaint Pass (`dlss_fg_laser_fill.hlsl`, SM 6.6 Bindless on RootSig B)
// ============================================================================
// Removes thin weapon laser beams & laser dots from the Frame Generation
// HUDLessColor buffer (`rt_fg_hudless[0] -> rt_fg_hudless[1]`) using the
// shared display-resolution `rt_fg_mask.rgb` mask so DLSS-G and FSR3 FG
// interpolate clean background instead of smearing/duplicating bright lasers.
//
// Zero quality loss on unmasked pixels (exact passthrough when mask < thresh).
// Geometric multi-radius 8-direction search (`fill_reach = {1..64}` px).
// ============================================================================

cbuffer FgLaserFillBindlessCB : register(b0)
{
    uint4 g_fgIdx[4];
};
#define FG_IDX(i) (g_fgIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

cbuffer FgLaserFillCB : register(b1)
{
    float4 vScreenParams; // x = dispW, y = dispH, z = 1/dispW, w = 1/dispH
    float4 vFillParams;   // x = maxReachPx (64.0), y = maskThreshold (0.02), z = isHdr10, w = pad
};

struct VSFgOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSFgOut VSFgLaserFill(uint vid : SV_VertexID)
{
    VSFgOut o;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    o.uv = uv;
    return o;
}

float MaskWeight(float3 maskRgb)
{
    return max(maskRgb.r, max(maskRgb.g, maskRgb.b));
}

float4 PSFgLaserFill(VSFgOut i) : SV_Target0
{
    Texture2D<float4> tHudLessSrc  = ResourceDescriptorHeap[FG_IDX(0)];
    Texture2D<float4> tFgMask      = ResourceDescriptorHeap[FG_IDX(1)];
    SamplerState      sLinearClamp = SamplerDescriptorHeap[FG_IDX(2)];

    int2 dims = max(int2(vScreenParams.xy), int2(1, 1));
    int2 px   = clamp(int2(i.pos.xy), int2(0, 0), dims - 1);

    float4 srcColor = tHudLessSrc.Load(int3(px, 0));
    float  centerMask = MaskWeight(tFgMask.Load(int3(px, 0)).rgb);
    float  thresh = max(vFillParams.y, 0.005f);

    // Check immediate 1-px halo too so anti-aliased laser fringes never leak into FG
    if (centerMask < thresh)
    {
        float mL = MaskWeight(tFgMask.Load(int3(max(px.x - 1, 0), px.y, 0)).rgb);
        float mR = MaskWeight(tFgMask.Load(int3(min(px.x + 1, dims.x - 1), px.y, 0)).rgb);
        float mU = MaskWeight(tFgMask.Load(int3(px.x, max(px.y - 1, 0), 0)).rgb);
        float mD = MaskWeight(tFgMask.Load(int3(px.x, min(px.y + 1, dims.y - 1), 0)).rgb);
        float halo = max(max(mL, mR), max(mU, mD));
        if (halo < thresh * 2.5f)
            return srcColor;
        centerMask = max(centerMask, halo * 0.55f);
    }

    // 8-direction geometric reach search across {1, 2, 4, 8, 16, 32, 64} px
    static const float2 kDirs[8] = {
        float2( 1.0f,  0.0f),
        float2(-1.0f,  0.0f),
        float2( 0.0f,  1.0f),
        float2( 0.0f, -1.0f),
        float2( 0.70710678f,  0.70710678f),
        float2(-0.70710678f,  0.70710678f),
        float2( 0.70710678f, -0.70710678f),
        float2(-0.70710678f, -0.70710678f)
    };
    static const float kReaches[7] = { 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f };

    float  maxReach = clamp(vFillParams.x, 1.0f, 64.0f);
    float2 texel = vScreenParams.zw;

    float3 accumColor = float3(0.0f, 0.0f, 0.0f);
    float  accumWeight = 0.0f;

    [unroll]
    for (uint d = 0u; d < 8u; ++d)
    {
        float2 dirStep = kDirs[d] * texel;
        [unroll]
        for (uint r = 0u; r < 7u; ++r)
        {
            float reach = kReaches[r];
            if (reach > maxReach)
                break;

            float2 sampleUv = saturate(i.uv + dirStep * reach);
            float  sMask = MaskWeight(tFgMask.SampleLevel(sLinearClamp, sampleUv, 0.0f).rgb);
            if (sMask < thresh)
            {
                float3 sCol = tHudLessSrc.SampleLevel(sLinearClamp, sampleUv, 0.0f).rgb;
                float  w = 1.0f / (reach + 0.5f);
                accumColor += sCol * w;
                accumWeight += w;
                break; // First clean background hit along this ray
            }
        }
    }

    if (accumWeight <= 1e-5f)
        return srcColor;

    float3 filled = accumColor / accumWeight;
    float  blend = saturate((centerMask - thresh * 0.5f) / max(thresh * 2.5f, 0.02f));
    return float4(lerp(srcColor.rgb, filled, blend), srcColor.a);
}
