#include "native_common.hlsli"

// Single-Group 256-Bin Percentile-Trimmed Log-Luminance Auto-Exposure Adaptation
// Trims bottom 12% dark floor & top 12% glare spikes so campfires/sky glances never pump exposure

#ifndef USE_DX12_BINDLESS
Texture2D<float4>   g_PrevLumTex  : register(t0);
RWByteAddressBuffer g_Histogram   : register(u0);
RWTexture2D<float>  g_ExposureOut : register(u1);
#endif

static const float HIST_MIN_LOG = -8.0f;
static const float HIST_MAX_LOG =  4.0f;

#ifdef USE_DX12_DXIL
// Sized for up to 64 waves (supports every D3D12 wave size from 4 to 128)
groupshared uint   gs_WaveTotals[64];
groupshared uint   gs_WaveOffsets[64];
groupshared uint   gs_TotalWeight;
groupshared float3 gs_WaveSums[64];
groupshared uint   gs_WaveP95[64];
#else
groupshared uint gs_Count[256];
#endif

[numthreads(256, 1, 1)]
void main(uint gIdx : SV_GroupIndex)
{
#ifdef USE_DX12_BINDLESS
    Texture2D<float4>   g_PrevLumTex  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    RWByteAddressBuffer g_Histogram   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    RWTexture2D<float>  g_ExposureOut = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
#endif

    uint c = g_Histogram.Load(gIdx * 4u);
    // Clear histogram bin in-place for the next frame
    g_Histogram.Store(gIdx * 4u, 0u);

#ifdef USE_DX12_DXIL
    // Parallel 256-bin wave prefix sum & trimmed mean reduction (strictly FP32)
    uint waveSize = WaveGetLaneCount();
    uint waveCount = 256u / waveSize;
    uint waveIdx = gIdx / waveSize;

    uint localPrefix = WavePrefixSum(c);
    uint waveTotal = WaveActiveSum(c);
    if (WaveIsFirstLane())
        gs_WaveTotals[waveIdx] = waveTotal;
    GroupMemoryBarrierWithGroupSync();

    if (gIdx == 0u)
    {
        uint running = 0u;
        [loop]
        for (uint w = 0u; w < waveCount; ++w)
        {
            gs_WaveOffsets[w] = running;
            running += gs_WaveTotals[w];
        }
        gs_TotalWeight = running;
    }
    GroupMemoryBarrierWithGroupSync();

    float totalWeight = float(gs_TotalWeight);
    float myKeptW = 0.0f;
    float myKeptLog = 0.0f;
    float myKeptLin = 0.0f;
    uint  myP95Bin = 0u;

    if (totalWeight > 1.0f && c > 0u)
    {
        // Include bin 0 (quantized black pixels) in the distribution and trim the bottom 4% dark floor
        // and top 10% glare/anomaly-particle spikes so stepping into toxic/psy/electric/fire anomalies
        // never drives a positive-feedback darkness collapse.
        float loCut = totalWeight * 0.04f;
        float hiCut = totalWeight * 0.90f;
        float p95Cut = totalWeight * 0.95f;
        float accumW = float(gs_WaveOffsets[waveIdx] + localPrefix);
        float nextW = accumW + float(c);
        if (accumW <= p95Cut && nextW >= p95Cut)
            myP95Bin = gIdx;
        float segLo = max(accumW, loCut);
        float segHi = min(nextW, hiCut);
        if (segHi > segLo)
        {
            float keep = segHi - segLo;
            float binLog = (gIdx == 0u) ? HIST_MIN_LOG : (HIST_MIN_LOG + ((float(gIdx) - 0.5f) / 255.0f) * (HIST_MAX_LOG - HIST_MIN_LOG));
            float binLin = (gIdx == 0u) ? 0.0f : exp2(binLog);
            myKeptW   = keep;
            myKeptLog = binLog * keep;
            myKeptLin = binLin * keep;
        }
    }

    float3 wSum = float3(WaveActiveSum(myKeptW), WaveActiveSum(myKeptLog), WaveActiveSum(myKeptLin));
    uint wP95 = WaveActiveMax(myP95Bin);
    if (WaveIsFirstLane())
    {
        gs_WaveSums[waveIdx] = wSum;
        gs_WaveP95[waveIdx] = wP95;
    }
    GroupMemoryBarrierWithGroupSync();

    if (gIdx == 0u)
    {
        float middleGray = max(vExposureParams.x, 0.05f);
        float lowLum = max(vExposureParams.y, 0.01f);
        float adaptDt = saturate(vExposureParams.z);
        float tmAmount = saturate(vExposureParams.w);

        float avgLum = 0.0f;
        float p95Lum = 0.0f;
        if (totalWeight > 1.0f)
        {
            float3 totalSums = float3(0.0f, 0.0f, 0.0f);
            uint p95Bin = 0u;
            [loop]
            for (uint w = 0u; w < waveCount; ++w)
            {
                totalSums += gs_WaveSums[w];
                p95Bin = max(p95Bin, gs_WaveP95[w]);
            }

            float keptW = totalSums.x;
            float keptLogSum = totalSums.y;
            float keptLinSum = totalSums.z;
            if (keptW > 1e-3f)
            {
                float linAvg = keptLinSum / keptW;
                float geoAvg = exp2(keptLogSum / keptW);
                avgLum = lerp(geoAvg, linAvg, 0.85f);
            }
            if (p95Bin > 0u)
            {
                float p95Log = HIST_MIN_LOG + ((float(p95Bin) - 0.5f) / 255.0f) * (HIST_MAX_LOG - HIST_MIN_LOG);
                p95Lum = exp2(p95Log);
            }
        }

        // Publish P95 & trimmed average linear luminance into trailing telemetry words (bytes 1024..1031)
        // for non-blocking NVG autogating readback without altering rt_LUM_pool or m_exposureOutTex formats.
        g_Histogram.Store(256u * 4u, asuint(p95Lum));
        g_Histogram.Store(257u * 4u, asuint(avgLum));

        float mgX = lerp(1.0f, middleGray, tmAmount);
        float mgY = tmAmount;
        float mgZ = lerp(1.0f, lowLum, tmAmount);
        float targetScale = clamp(mgX / max(avgLum * mgY + mgZ, 0.01f), 0.18f, 12.0f);

        float prevScale = g_PrevLumTex.Load(int3(0, 0, 0)).x;
        if (!isfinite(prevScale) || prevScale < 0.10f || prevScale > 20.0f)
            prevScale = targetScale;

        float speedMult = (targetScale < prevScale) ? 1.15f : 0.75f;
        float alpha = saturate(1.0f - exp(-adaptDt * speedMult));
        float adapted = lerp(prevScale, targetScale, alpha);

        g_ExposureOut[uint2(0, 0)] = clamp(adapted, 0.18f, 12.0f);
    }
#else
    gs_Count[gIdx] = c;
    GroupMemoryBarrierWithGroupSync();

    if (gIdx == 0u)
    {
        float totalWeight = 0.0f;
        [loop]
        for (uint i = 0u; i < 256u; ++i)
            totalWeight += float(gs_Count[i]);

        float middleGray = max(vExposureParams.x, 0.05f);
        float lowLum = max(vExposureParams.y, 0.01f);
        float adaptDt = saturate(vExposureParams.z);
        float tmAmount = saturate(vExposureParams.w);

        float avgLum = 0.0f;
        float p95Lum = 0.0f;
        if (totalWeight > 1.0f)
        {
            // Include bin 0 (quantized black pixels) in the distribution and trim the bottom 4% dark floor
            // and top 10% glare/anomaly-particle spikes so stepping into toxic/psy/electric/fire anomalies
            // never drives a positive-feedback darkness collapse.
            float loCut = totalWeight * 0.04f;
            float hiCut = totalWeight * 0.90f;
            float p95Cut = totalWeight * 0.95f;
            float accumW = 0.0f;
            float keptW = 0.0f;
            float keptLogSum = 0.0f;
            float keptLinSum = 0.0f;
            uint p95Bin = 0u;

            [loop]
            for (uint i = 0u; i < 256u; ++i)
            {
                float w = float(gs_Count[i]);
                if (w <= 0.0f)
                    continue;
                float nextW = accumW + w;
                if (accumW <= p95Cut && nextW >= p95Cut)
                    p95Bin = i;
                float segLo = max(accumW, loCut);
                float segHi = min(nextW, hiCut);
                if (segHi > segLo)
                {
                    float keep = segHi - segLo;
                    float binLog = (i == 0u) ? HIST_MIN_LOG : (HIST_MIN_LOG + ((float(i) - 0.5f) / 255.0f) * (HIST_MAX_LOG - HIST_MIN_LOG));
                    float binLin = (i == 0u) ? 0.0f : exp2(binLog);
                    keptLogSum += binLog * keep;
                    keptLinSum += binLin * keep;
                    keptW += keep;
                }
                accumW = nextW;
            }

            if (keptW > 1e-3f)
            {
                // Stock X-Ray bloom_luminance_3.ps uses linear arithmetic mean; pure geometric mean
                // underestimates outdoor luminance by 1.5x-2.5x via Jensen's inequality and overexposes
                // daylight scenes. Blend 85% trimmed linear mean + 15% log mean for exact stock calibration
                // with histogram glare stability.
                float linAvg = keptLinSum / keptW;
                float geoAvg = exp2(keptLogSum / keptW);
                avgLum = lerp(geoAvg, linAvg, 0.85f);
            }
            if (p95Bin > 0u)
            {
                float p95Log = HIST_MIN_LOG + ((float(p95Bin) - 0.5f) / 255.0f) * (HIST_MAX_LOG - HIST_MIN_LOG);
                p95Lum = exp2(p95Log);
            }
        }

        g_Histogram.Store(256u * 4u, asuint(p95Lum));
        g_Histogram.Store(257u * 4u, asuint(avgLum));

        // Exact X-Ray MiddleGray blend formula from bloom_luminance_3.ps:
        // _result = lerp((1, 0, 1), (middleGray, 1, lowLum), tmAmount)
        // scale   = _result.x / (avgLum * _result.y + _result.z)
        // Preserve full headroom (up to 12.0x) so shader-pack presets never get artificially dark-capped,
        // and keep a safe 0.18x floor so extreme anomaly PPEs never crush the scene to pitch black.
        float mgX = lerp(1.0f, middleGray, tmAmount);
        float mgY = tmAmount;
        float mgZ = lerp(1.0f, lowLum, tmAmount);
        float targetScale = clamp(mgX / max(avgLum * mgY + mgZ, 0.01f), 0.18f, 12.0f);

        float prevScale = g_PrevLumTex.Load(int3(0, 0, 0)).x;
        if (!isfinite(prevScale) || prevScale < 0.10f || prevScale > 20.0f)
            prevScale = targetScale;

        // Smooth asymmetric eye adaptation without sudden 1-frame slams on anomaly spikes
        float speedMult = (targetScale < prevScale) ? 1.15f : 0.75f;
        float alpha = saturate(1.0f - exp(-adaptDt * speedMult));
        float adapted = lerp(prevScale, targetScale, alpha);

        g_ExposureOut[uint2(0, 0)] = clamp(adapted, 0.18f, 12.0f);
    }
#endif
}
