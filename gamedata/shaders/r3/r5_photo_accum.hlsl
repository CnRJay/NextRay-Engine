// ============================================================================
// NextRay-Engine — Photo Mode Multi-Frame Converged Accumulation (`r5_photo_accum.hlsl`)
// SM 6.6 Bindless Compute Shader (RootSig B)
// ============================================================================
// Accumulates N converged frames into an R32G32B32A32_FLOAT buffer (both linear
// pre-tonemap radiance for OpenEXR export and linear Rec.709 display output for
// PNG export, with ST.2084 HDR10 PQ -> Rec.709 SDR mapping when HDR10 is active).
// ============================================================================

cbuffer PhotoAccumBindlessCB : register(b0)
{
    uint4 g_paIdx[4];
};
#define PA_IDX(i) (g_paIdx[(uint(i)) >> 2u][(uint(i)) & 3u])

cbuffer PhotoAccumCB : register(b1)
{
    uint4  vDims;      // x = width, y = height, z = sampleIdx (0 resets accum), w = flags
    float4 vHdrParams; // x = paperWhiteNits, y = peakNits, z = hdrTPeakSqInv, w = unused
};

static const uint kFlagDecodeSrgb    = 1u;
static const uint kFlagDecodeHdr10Pq = 2u;

float3 SanitizeColor(float3 c)
{
    return float3(
        (isnan(c.r) || isinf(c.r)) ? 0.0f : max(c.r, 0.0f),
        (isnan(c.g) || isinf(c.g)) ? 0.0f : max(c.g, 0.0f),
        (isnan(c.b) || isinf(c.b)) ? 0.0f : max(c.b, 0.0f)
    );
}

float3 InverseST2084PQToLinearRec709(float3 pq, float paperWhiteNits, float hdrTPeakSqInv)
{
    static const float m1 = 2610.0f / 16384.0f;
    static const float m2 = 2523.0f / 32.0f;
    static const float c1 = 3424.0f / 4096.0f;
    static const float c2 = 2413.0f / 128.0f;
    static const float c3 = 2392.0f / 128.0f;

    float3 clamped = saturate(pq);
    float3 p = pow(max(clamped, 0.0f), 1.0f / m2);
    float3 n = max(p - c1, 0.0f) / max(c2 - c3 * p, 1e-6f);
    float3 rec2020Lin = pow(max(n, 0.0f), 1.0f / m1) * (10000.0f / max(paperWhiteNits, 10.0f));

    // Rec.2020 -> Rec.709 linear
    float3 rec709 = float3(
         1.66049100f * rec2020Lin.r - 0.58764114f * rec2020Lin.g - 0.07284986f * rec2020Lin.b,
        -0.12455047f * rec2020Lin.r + 1.13289990f * rec2020Lin.g - 0.00834942f * rec2020Lin.b,
        -0.01815076f * rec2020Lin.r - 0.10057890f * rec2020Lin.g + 1.11872966f * rec2020Lin.b
    );
    rec709 = max(rec709, 0.0f);

    // Match dx12_rt.cpp HDR10 -> SDR soft knee shoulder so converged PNG matches single-frame F12
    static const float kHdrKnee = 0.8f;
    float3 t = (rec709 - kHdrKnee) / (1.0f - kHdrKnee);
    float3 compressed = kHdrKnee + (1.0f - kHdrKnee) * t * (1.0f + t * hdrTPeakSqInv) / (1.0f + max(t, 0.0f));
    return saturate(select(t > 0.0f, compressed, rec709));
}

[numthreads(8, 8, 1)]
void CSPhotoAccum(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= vDims.x || tid.y >= vDims.y)
        return;

    Texture2D<float4> srcTex = ResourceDescriptorHeap[PA_IDX(0)];
    RWTexture2D<float4> accumTex = ResourceDescriptorHeap[PA_IDX(1)];

    uint2 srcDim = uint2(0, 0);
    srcTex.GetDimensions(srcDim.x, srcDim.y);

    float3 sampleRgb = float3(0.0f, 0.0f, 0.0f);
    if (srcDim.x == vDims.x && srcDim.y == vDims.y)
    {
        sampleRgb = srcTex.Load(int3(tid.xy, 0)).rgb;
    }
    else if (srcDim.x > 0u && srcDim.y > 0u)
    {
        uint2 mapped = uint2(
            min((tid.x * srcDim.x) / max(vDims.x, 1u), srcDim.x - 1u),
            min((tid.y * srcDim.y) / max(vDims.y, 1u), srcDim.y - 1u)
        );
        sampleRgb = srcTex.Load(int3(mapped, 0)).rgb;
    }

    sampleRgb = SanitizeColor(sampleRgb);

    if ((vDims.w & kFlagDecodeHdr10Pq) != 0u)
    {
        sampleRgb = InverseST2084PQToLinearRec709(sampleRgb, vHdrParams.x, vHdrParams.z);
    }
    else if ((vDims.w & kFlagDecodeSrgb) != 0u)
    {
        sampleRgb = select(sampleRgb > 0.0f, pow(max(sampleRgb, 1e-10f), 2.2f), float3(0.0f, 0.0f, 0.0f));
    }

    float4 accumVal = float4(sampleRgb, 1.0f);
    if (vDims.z > 0u)
    {
        accumVal += accumTex[tid.xy];
    }
    accumTex[tid.xy] = accumVal;
}
