#include "native_common.hlsli"

#ifndef USE_DX12_BINDLESS
Texture2D<float4> g_BloomSrc : register(t0);
// Mip 0 only. Unbound slots read as zero, which leaves the scene highlights untouched.
Texture2D<float4> g_Emissive : register(t1); // self-lit surfaces
Texture2D<float2> g_HiZ      : register(t2); // sky and HUD hold HIZ_SKY_DEPTH
Texture2D<float4> g_MotionVectors : register(t3); // b = HUD tag
SamplerState g_SmpLinear     : register(s0);

RWTexture2D<float4> g_BloomDst : register(u0);
#endif

hfloat3 SanitizeTap(float3 c)
{
    // max(NaN, 0) -> 0 per DXBC/IEEE maxNum, then min clamps +Inf cleanly in FP32 before narrowing to FP16
    c = max(c, 0.0f);
    return hfloat3(min(c, 12.0f));
}

// The scene is already tonemapped and clipped to display range, so white caps at 1.0 and a plain
// threshold never sees a highlight. Undo the shoulder to recover how far above white it was.
hfloat3 ExpandHighlights(hfloat3 c)
{
    c = saturate(max(c, hfloat(0.0)));
#if defined(USE_DX12_DXIL)
    hfloat3 lin = select(c <= hfloat(0.04045), c / hfloat(12.92), pow((c + hfloat(0.055)) / hfloat(1.055), hfloat(2.4)));
#else
    hfloat3 lin = (c <= hfloat(0.04045)) ? (c / hfloat(12.92)) : pow((c + hfloat(0.055)) / hfloat(1.055), hfloat(2.4));
#endif
    hfloat q = max(lin.r, max(lin.g, lin.b));
    if (q <= hfloat(0.8))
        return lin;
    hfloat p = min(hfloat(0.04) / max(hfloat(1.0) - q, hfloat(1e-4)) + hfloat(0.6), hfloat(12.0));
    return lin * (p / q);
}

hfloat KarisWeight(hfloat3 c)
{
    hfloat l = dot(c, hfloat3(0.2126, 0.7152, 0.0722));
    return hfloat(1.0) / (hfloat(1.0) + max(l, hfloat(0.0)));
}

hfloat3 SoftThreshold(hfloat3 c, hfloat threshold, hfloat knee)
{
    c = min(max(c, hfloat(0.0)), hfloat(12.0));
    hfloat br = max(c.r, max(c.g, c.b));
    hfloat rq = clamp(br - threshold + knee, hfloat(0.0), hfloat(2.0) * knee);
    rq = (rq * rq) / max(hfloat(4.0) * knee, hfloat(1e-4));
    hfloat contrib = max(rq, br - threshold) / max(br, hfloat(1e-4));
    return c * max(contrib, hfloat(0.0));
}

// 13-tap Call of Duty / Jimenez downsample with 5-group Karis average on mip 0
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 dstDims = uint2(vBloomPass.zw);
    if (any(id.xy >= dstDims))
        return;

#ifdef USE_DX12_BINDLESS
    Texture2D<float4>   g_BloomSrc  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWTexture2D<float4> g_BloomDst  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    SamplerState        g_SmpLinear = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
#endif

    float2 invSrc = 1.0f / max(vBloomPass.xy, 1.0f);
    float2 uv = (float2(id.xy) + 0.5f) / max(vBloomPass.zw, 1.0f);

    hfloat3 a = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2(-2.0f, -2.0f) * invSrc, 0.0f).rgb);
    hfloat3 b = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2( 0.0f, -2.0f) * invSrc, 0.0f).rgb);
    hfloat3 c = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2( 2.0f, -2.0f) * invSrc, 0.0f).rgb);

    hfloat3 d = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2(-1.0f, -1.0f) * invSrc, 0.0f).rgb);
    hfloat3 e = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2( 1.0f, -1.0f) * invSrc, 0.0f).rgb);

    hfloat3 f = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2(-2.0f,  0.0f) * invSrc, 0.0f).rgb);
    hfloat3 g = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv,                                 0.0f).rgb);
    hfloat3 h = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2( 2.0f,  0.0f) * invSrc, 0.0f).rgb);

    hfloat3 i = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2(-1.0f,  1.0f) * invSrc, 0.0f).rgb);
    hfloat3 j = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2( 1.0f,  1.0f) * invSrc, 0.0f).rgb);

    hfloat3 k = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2(-2.0f,  2.0f) * invSrc, 0.0f).rgb);
    hfloat3 l = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2( 0.0f,  2.0f) * invSrc, 0.0f).rgb);
    hfloat3 m = SanitizeTap(g_BloomSrc.SampleLevel(g_SmpLinear, uv + float2( 2.0f,  2.0f) * invSrc, 0.0f).rgb);

    hfloat3 outColor;
    if (vMisc.z > 0.5f)
    {
        // Mip 0: soft-knee extraction + 5-group Karis average kills sub-pixel specular fireflies
        hfloat thr = hfloat(vBloomParams.x);
        hfloat knee = hfloat(vBloomParams.y);

        a = ExpandHighlights(a); b = ExpandHighlights(b); c = ExpandHighlights(c);
        d = ExpandHighlights(d); e = ExpandHighlights(e);
        f = ExpandHighlights(f); g = ExpandHighlights(g); h = ExpandHighlights(h);
        i = ExpandHighlights(i); j = ExpandHighlights(j);
        k = ExpandHighlights(k); l = ExpandHighlights(l); m = ExpandHighlights(m);

        // Lamps, screens and anomalies glow even when they are dimmer than the threshold
#ifdef USE_DX12_BINDLESS
        Texture2D<float4> g_Emissive      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
        Texture2D<float2> g_HiZ           = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
        Texture2D<float4> g_MotionVectors = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
#endif
        uint2 srcPix = min(uint2(uv * vBloomPass.xy), uint2(vBloomPass.xy) - 1u);
        bool isHud = IsAtmosHudTag(g_MotionVectors.Load(int3(srcPix, 0)).b);
        bool isSky = !isHud && g_HiZ.Load(int3(srcPix, 0)).x >= HIZ_SKY_DEPTH * 0.99f;

        float4 em0 = g_Emissive.SampleLevel(g_SmpLinear, uv + float2(-1.0f, -1.0f) * invSrc, 0.0f);
        float4 em1 = g_Emissive.SampleLevel(g_SmpLinear, uv + float2( 1.0f, -1.0f) * invSrc, 0.0f);
        float4 em2 = g_Emissive.SampleLevel(g_SmpLinear, uv + float2(-1.0f,  1.0f) * invSrc, 0.0f);
        float4 em3 = g_Emissive.SampleLevel(g_SmpLinear, uv + float2( 1.0f,  1.0f) * invSrc, 0.0f);
        em0 = (any(isnan(em0)) || any(isinf(em0))) ? float4(0.0f, 0.0f, 0.0f, 0.0f) : saturate(em0);
        em1 = (any(isnan(em1)) || any(isinf(em1))) ? float4(0.0f, 0.0f, 0.0f, 0.0f) : saturate(em1);
        em2 = (any(isnan(em2)) || any(isinf(em2))) ? float4(0.0f, 0.0f, 0.0f, 0.0f) : saturate(em2);
        em3 = (any(isnan(em3)) || any(isinf(em3))) ? float4(0.0f, 0.0f, 0.0f, 0.0f) : saturate(em3);
        hfloat4 em = hfloat4(em0) + hfloat4(em1) + hfloat4(em2) + hfloat4(em3);
        hfloat emWeight = saturate((max(em.r, max(em.g, em.b)) + em.a) * hfloat(0.25)) * (isHud ? hfloat(0.01) : hfloat(1.0));
        hfloat3 emissive = min((d + e + i + j) * (hfloat(0.25 * 3.0) * emWeight), hfloat(12.0));

        a = SoftThreshold(a, thr, knee); b = SoftThreshold(b, thr, knee); c = SoftThreshold(c, thr, knee);
        d = SoftThreshold(d, thr, knee); e = SoftThreshold(e, thr, knee);
        f = SoftThreshold(f, thr, knee); g = SoftThreshold(g, thr, knee); h = SoftThreshold(h, thr, knee);
        i = SoftThreshold(i, thr, knee); j = SoftThreshold(j, thr, knee);
        k = SoftThreshold(k, thr, knee); l = SoftThreshold(l, thr, knee); m = SoftThreshold(m, thr, knee);

        hfloat3 g0 = (d + e + i + j) * hfloat(0.25);
        hfloat3 g1 = (a + b + f + g) * hfloat(0.25);
        hfloat3 g2 = (b + c + g + h) * hfloat(0.25);
        hfloat3 g3 = (f + g + k + l) * hfloat(0.25);
        hfloat3 g4 = (g + h + l + m) * hfloat(0.25);

        hfloat w0 = KarisWeight(g0) * hfloat(0.500);
        hfloat w1 = KarisWeight(g1) * hfloat(0.125);
        hfloat w2 = KarisWeight(g2) * hfloat(0.125);
        hfloat w3 = KarisWeight(g3) * hfloat(0.125);
        hfloat w4 = KarisWeight(g4) * hfloat(0.125);

        outColor = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, hfloat(1e-4));
        outColor = max(outColor * (isSky ? hfloat(vMisc.w) : hfloat(1.0)), emissive);
    }
    else
    {
        outColor  = (d + e + i + j) * hfloat(0.125);
        outColor += (a + c + k + m) * hfloat(0.03125);
        outColor += (b + f + h + l) * hfloat(0.0625);
        outColor += g * hfloat(0.125);
    }

    float3 outF = float3(outColor);
    if (any(isnan(outF)) || any(isinf(outF)))
        outF = float3(0.0f, 0.0f, 0.0f);

    g_BloomDst[id.xy] = float4(max(outF, 0.0f), 1.0f);
}
