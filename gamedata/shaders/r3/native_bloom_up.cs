#include "native_common.hlsli"

#ifndef USE_DX12_BINDLESS
Texture2D<float4> g_BloomLow  : register(t0);
Texture2D<float4> g_BloomHigh : register(t1);
SamplerState g_SmpLinear      : register(s0);

RWTexture2D<float4> g_BloomOut : register(u0);
#endif

// 9-tap progressive tent filter upsample (energy-conserving Dual-Kawase pyramid)
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 dstDims = uint2(vBloomPass.zw);
    if (any(id.xy >= dstDims))
        return;

#ifdef USE_DX12_BINDLESS
    Texture2D<float4>   g_BloomLow  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture2D<float4>   g_BloomHigh = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture2D<float4> g_BloomOut  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    SamplerState        g_SmpLinear = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
#endif

    float2 invLow = 1.0f / max(vBloomPass.xy, 1.0f);
    float2 uv = (float2(id.xy) + 0.5f) / max(vBloomPass.zw, 1.0f);
    float r = clamp(vBloomParams.w, 0.5f, 2.5f);
    float2 d = invLow * r;

    hfloat3 sum = hfloat3(0.0, 0.0, 0.0);
    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2(-d.x, -d.y), 0.0f).rgb);
    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2( 0.0f, -d.y), 0.0f).rgb) * hfloat(2.0);
    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2( d.x, -d.y), 0.0f).rgb);

    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2(-d.x,  0.0f), 0.0f).rgb) * hfloat(2.0);
    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv,                       0.0f).rgb) * hfloat(4.0);
    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2( d.x,  0.0f), 0.0f).rgb) * hfloat(2.0);

    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2(-d.x,  d.y), 0.0f).rgb);
    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2( 0.0f,  d.y), 0.0f).rgb) * hfloat(2.0);
    sum += hfloat3(g_BloomLow.SampleLevel(g_SmpLinear, uv + float2( d.x,  d.y), 0.0f).rgb);

    hfloat3 upsampled = min(max(sum * hfloat(1.0 / 16.0), hfloat(0.0)), hfloat(12.0));
    hfloat3 high = min(max(hfloat3(g_BloomHigh.Load(int3(id.xy, 0)).rgb), hfloat(0.0)), hfloat(12.0));

    hfloat3 res = min(max(high * hfloat(0.5) + upsampled * hfloat(0.5), hfloat(0.0)), hfloat(12.0));

    g_BloomOut[id.xy] = float4(float3(res), 1.0f);
}
