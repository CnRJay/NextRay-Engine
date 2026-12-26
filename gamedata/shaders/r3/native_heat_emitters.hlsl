// ============================================================================
// Native DX12 SM 6.6 Bindless 3DSS-Safe World Thermal Emitters (phase_heat_emitters)
// ============================================================================
// Injects ONLY discrete world hot emitters (campfires, burner/zharka anomalies,
// active explosions, incandescent bulbs) into rt_Heat.rgb using MAX blend.
// Cold background surfaces & sky strictly discard so rt_Heat.rgb stays (0,0,0)
// and 3DSS thermal scopes never run expensive 30x30 normal blur on cold walls.
//
// RootSig B layout:
//   b0 : HeatEmittersRootIndices (g_posSrvIdx in slot 0)
//   b1 : HeatEmittersCB (mInvView, vProjParams, vScreenParams, vMeta, 32 emitters)

static const uint MAX_THERMAL_EMITTERS = 32u;

struct SThermalEmitterGPU
{
    float4 posRadius;    // xyz = world position, w = hot physical radius (m)
    float4 heatParams;   // x = coreHeat (0..1), y = falloffPower, z = verticalStretch (>= 1), w = flickerPhase
};

cbuffer HeatEmittersRootIndices : register(b0)
{
    uint g_posSrvIdx;
    uint g_pad0;
    uint g_pad1;
    uint g_pad2;
    uint g_pad3;
    uint g_pad4;
    uint g_pad5;
    uint g_pad6;
    uint g_pad7;
    uint g_pad8;
    uint g_pad9;
    uint g_pad10;
    uint g_pad11;
    uint g_pad12;
    uint g_pad13;
    uint g_pad14;
};

cbuffer HeatEmittersCB : register(b1)
{
    row_major float4x4 mInvView;
    float4 vProjParams;      // P00, P11, P20, P21
    float4 vScreenParams;    // width, height, 1/width, 1/height
    float4 vMeta;            // x = emitterCount, y = timeSec, z = maxDist, w = 0
    SThermalEmitterGPU g_emitters[MAX_THERMAL_EMITTERS];
};

struct PSIn
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

PSIn VSMain(uint vid : SV_VertexID)
{
    PSIn o;
    o.uv = float2((vid << 1u) & 2u, vid & 2u);
    o.pos = float4(o.uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return o;
}

float4 PSMain(PSIn i) : SV_Target
{
    Texture2D<float4> g_Position = ResourceDescriptorHeap[g_posSrvIdx];
    int2 pix = int2(i.pos.xy);
    float viewZ = g_Position.Load(int3(pix, 0)).z;

    // Sky (viewZ == 0) and geometry beyond emitter max range stay strictly cold (0,0,0)
    if (viewZ <= 0.001f || viewZ > vMeta.z)
        discard;

    // Reconstruct exact view-space position (works identically on Main and magnified SVP)
    float2 ndc = float2(i.uv.x * 2.0f - 1.0f, 1.0f - i.uv.y * 2.0f);
    float vx = viewZ * (ndc.x - vProjParams.z) / max(abs(vProjParams.x), 1e-5f);
    float vy = viewZ * (ndc.y - vProjParams.w) / max(abs(vProjParams.y), 1e-5f);
    float3 worldPos = mul(float4(vx, vy, viewZ, 1.0f), mInvView).xyz;

    uint count = min(uint(vMeta.x + 0.5f), MAX_THERMAL_EMITTERS);
    float maxHeat = 0.0f;

    [loop]
    for (uint e = 0u; e < count; ++e)
    {
        SThermalEmitterGPU em = g_emitters[e];
        float3 d = worldPos - em.posRadius.xyz;

        // Rising convective thermal plume above fire/burner cores
        if (d.y > 0.0f && em.heatParams.z > 1.0f)
            d.y /= em.heatParams.z;

        float r = em.posRadius.w;
        float distSq = dot(d, d);
        if (distSq >= r * r)
            continue;

        float distNorm = sqrt(distSq) / max(r, 1e-3f);
        float atten = pow(saturate(1.0f - distNorm), em.heatParams.y);
        float flicker = 1.0f;
        if (em.heatParams.w > 0.0f)
            flicker = 0.94f + 0.06f * sin(vMeta.y * 7.5f + em.heatParams.w + worldPos.y * 3.1f);

        float heat = saturate(atten * em.heatParams.x * flicker);
        maxHeat = max(maxHeat, heat);
    }

    // HARD INVARIANT: never write nonzero heat to cold surfaces (preserves 3DSS zero-blur fast path)
    if (maxHeat <= 0.004f)
        discard;

    return float4(maxHeat, maxHeat, maxHeat, 0.0f);
}
