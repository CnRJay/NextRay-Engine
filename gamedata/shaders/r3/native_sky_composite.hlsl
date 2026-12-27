// ============================================================================
// NextRay-Engine — Wave 5.3a (Part D.1) Fullscreen Physical Sky & Clouds Composite
// Draws onto rt_Generic_0 BEFORE combine_1 with Hardware Early-Z sky rejection
// (VSMain emits pos.z = 1.0 with DepthFunc = LESS_EQUAL -> skips all solid
// geometry AND SVP circular corner mask automatically!).
// ============================================================================

#include "native_sky_common.hlsli"

struct VSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint vid : SV_VertexID)
{
    VSOut o;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    // z = 1.0 (far plane in NextRay Standard-Z): Hardware Early-Z rejects all foreground geometry & SVP corner mask!
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 1.0f, 1.0f);
    o.uv = uv;
    return o;
}

// Bindless slots:
//   [0] = tTransmittance (Texture2D<float4>)
//   [1] = tSkyView       (Texture2D<float4>)
//   [2] = tCloudColor    (Texture2D<float4>)  -- resolved half/full-res Main or SVP cloud trace
//   [3] = tPos           (Texture2D<float4>)  -- G-buffer rt_Position (.z == viewZ; sky has viewZ <= 0.001)
//   [4] = tTonemap       (Texture2D<float4>)  -- rt_LUM_pool[0] (or Main tonemap under SVP NVG)
//   [5] = sLinearClamp   (SamplerState)
float4 PSMain(VSOut i) : SV_Target0
{
    // Underground levels: never leak sky over black/unrendered voids
    if (vFlags.y != 0u)
        discard;

    Texture2D<float4> tTrans   = ResourceDescriptorHeap[SKY_BINDLESS_IDX(0)];
    Texture2D<float4> tSkyView = ResourceDescriptorHeap[SKY_BINDLESS_IDX(1)];
    Texture2D<float4> tClouds  = ResourceDescriptorHeap[SKY_BINDLESS_IDX(2)];
    Texture2D<float4> tPos     = ResourceDescriptorHeap[SKY_BINDLESS_IDX(3)];
    Texture2D<float4> tTonemap = ResourceDescriptorHeap[SKY_BINDLESS_IDX(4)];
    SamplerState      smpClamp = SamplerDescriptorHeap[SKY_BINDLESS_IDX(5)];

    // Belt-and-suspenders geometry occlusion check (solid terrain/mountains/buildings write viewZ > 0.001)
    int2 maxPix = int2(vScreenParams.xy) - 1;
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), maxPix);
    float viewZ = tPos.Load(int3(px, 0)).z;
    if (viewZ > 0.001f && !isnan(viewZ) && !isinf(viewZ))
        discard;

    // World view ray for this pixel
    float2 ndc = float2(i.uv.x * 2.0f - 1.0f, 1.0f - i.uv.y * 2.0f);
    float4 worldFar = mul(float4(ndc, 1.0f, 1.0f), mInvViewProj);
    float3 farPos = worldFar.xyz / max(abs(worldFar.w), 1e-5f);
    float3 rd = normalize(farPos - vCamPosKm.xyz);

    // 1. Evaluate Hillaire 4-LUT Physical Atmosphere + Solar Disc + Procedural Moon/Stars + WFX/Lightning
    float3 skyLinear = SkyEvaluateFullAtmosphere(rd, tTrans, tSkyView, smpClamp, true);

    // 2. Composite Volumetric 3D Clouds (occluding sky, sun disc, moon & stars via cloud transmittance)
    float4 cloud = tClouds.SampleLevel(smpClamp, i.uv, 0.0f);
    float3 composedLinear = skyLinear * saturate(cloud.a) + max(cloud.rgb, 0.0f);

    // 3. Apply X-Ray adaptive tonemap exposure (matching sky2.ps & combine_1)
    float rawTm = tTonemap.Load(int3(0, 0, 0)).x;
    float tmScale = (isnan(rawTm) || isinf(rawTm)) ? 1.0f : clamp(rawTm, 0.35f, 2.5f);
    float3 outColor = SkyApplyXRayTonemap(composedLinear * vGroundAlbedo.w, tmScale);

    // Alpha controls optional legacy WFX skybox crossfade (r5_sky_wfx_mode == 1):
    //   mode 0 -> alpha = 1.0 (100% physical sky);
    //   mode 1 -> alpha = 1.0 - wfxBlend (smoothly crossfades over legacy WFX skybox drawn underneath)
    float alpha = (vFlags.x == 1u) ? saturate(1.0f - vEnvColorCalib.w) : 1.0f;
    return float4(max(outColor, 0.0f), alpha);
}
