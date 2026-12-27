// ============================================================================
// NextRay-Engine — Manifold-Validated Planar Mesh Fracture Shard Renderer
// ============================================================================
// Dual-target HLSL:
//   - DX12 SM 6.6 Bindless RootSig B: -DUSE_DX12_DXIL=1 -DUSE_DX12_BINDLESS=1
//   - DX11 SM 5.0:                    (default, no bindless defines)
//
// Renders opaque manifold-capped fractured debris shards into:
//   - SV_Target0 (rt_Generic_0):           PBR-lit shard surface + fresh cut-cap grain + fog
//   - SV_Target1 (rt_Heat):                0.0 (cold opaque debris occludes thermal targets cleanly)
//   - SV_Target2 (rt_ssfx_motion_vectors): UV-space motion vectors (curUV - prevUV, ssfx_mv_calc convention)

struct SFractureVertexGPU
{
    float3 pos;       // shard-local position (centered at shard centroid)
    uint   shardIdx;  // shard slot index [0..63]
    float3 normal;    // shard-local outward normal
    uint   packedCol; // R8G8B8 albedo tint; A8 bit 7 (0x80) = interior cut face, bits 0..6 = roughness [0..127]
};

struct SFractureShardGPU
{
    float4 row0;      // current world 3x4 row 0: (m11, m21, m31, tx)
    float4 row1;      // current world 3x4 row 1: (m12, m22, m32, ty)
    float4 row2;      // current world 3x4 row 2: (m13, m23, m33, tz)
    float4 prevRow0;  // previous frame world 3x4 row 0
    float4 prevRow1;  // previous frame world 3x4 row 1
    float4 prevRow2;  // previous frame world 3x4 row 2
    float4 params;    // x = fadeScale [0..1], y = metallic [0..1], z = roughness [0..1], w = activeFlag (1/0)
};

#ifdef USE_DX12_BINDLESS
cbuffer FractureRootIndices : register(b0)
{
    uint g_vertsSrvIdx;
    uint g_shardsSrvIdx;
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
};

cbuffer FracturePassCB : register(b1)
#else
cbuffer FracturePassCB : register(b0)
#endif
{
    row_major float4x4 mViewProj;
    row_major float4x4 mPrevViewProj;
    row_major float4x4 mView;
    float4 vCameraPos;     // xyz = world cam pos, w = isSVP (0/1)
    float4 vSunDirWorld;   // xyz = world dir TOWARD sun (normalized), w = sunActive (0/1)
    float4 vSunColor;      // rgb = sun color, w = sunIntensity
    float4 vHemiColor;     // rgb = hemi sky color, w = isUnderground (0/1)
    float4 vAmbientColor;  // rgb = ambient color, w = envExposureScale
    float4 vFogColor;      // rgb = fog color, w = fogNear
    float4 vFogParams;     // x = invFogRange, y = fogFar, z = maxRenderDistSq, w = useObjVel (0/1)
    float4 vJitter;        // xy = ssfx_jitter.xy (clip offset), zw = 0
};

#ifndef USE_DX12_BINDLESS
StructuredBuffer<SFractureVertexGPU> g_FractureVerts  : register(t0);
StructuredBuffer<SFractureShardGPU>  g_FractureShards : register(t1);
#endif

struct VSOut
{
    float4 pos       : SV_Position;
    float3 worldPos  : TEXCOORD0;
    float3 worldNrm  : TEXCOORD1;
    float3 localPos  : TEXCOORD2;
    float4 albedoCap : TEXCOORD3; // rgb = linear-ish base albedo tint, w = isCap (0/1)
    float4 matParams : TEXCOORD4; // x = viewZ, y = metallic, z = roughness, w = shardSeed
    float4 curClip   : TEXCOORD5;
    float4 prevClip  : TEXCOORD6;
};

VSOut VSMain(uint vertexID : SV_VertexID)
{
#ifdef USE_DX12_BINDLESS
    StructuredBuffer<SFractureVertexGPU> g_FractureVerts  = ResourceDescriptorHeap[g_vertsSrvIdx];
    StructuredBuffer<SFractureShardGPU>  g_FractureShards = ResourceDescriptorHeap[g_shardsSrvIdx];
#endif

    SFractureVertexGPU vtx = g_FractureVerts[vertexID];
    uint shardIdx = min(vtx.shardIdx, 63u);
    SFractureShardGPU sh = g_FractureShards[shardIdx];

    VSOut o;
    const float fadeScale = sh.params.x;
    if (sh.params.w < 0.5f || fadeScale <= 1e-4f)
    {
        o.pos       = float4(0.0f, 0.0f, -2.0f, 1.0f);
        o.worldPos  = float3(0.0f, 0.0f, 0.0f);
        o.worldNrm  = float3(0.0f, 1.0f, 0.0f);
        o.localPos  = float3(0.0f, 0.0f, 0.0f);
        o.albedoCap = float4(0.0f, 0.0f, 0.0f, 0.0f);
        o.matParams = float4(0.0f, 0.0f, 0.8f, 0.0f);
        o.curClip   = float4(0.0f, 0.0f, 0.0f, 1.0f);
        o.prevClip  = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return o;
    }

    float3 scaledLocal = vtx.pos * fadeScale;
    float4 lp = float4(scaledLocal, 1.0f);
    float3 worldPos = float3(
        dot(sh.row0, lp),
        dot(sh.row1, lp),
        dot(sh.row2, lp));

    float3 toCam = worldPos - vCameraPos.xyz;
    if (dot(toCam, toCam) > vFogParams.z)
    {
        o.pos       = float4(0.0f, 0.0f, -2.0f, 1.0f);
        o.worldPos  = float3(0.0f, 0.0f, 0.0f);
        o.worldNrm  = float3(0.0f, 1.0f, 0.0f);
        o.localPos  = float3(0.0f, 0.0f, 0.0f);
        o.albedoCap = float4(0.0f, 0.0f, 0.0f, 0.0f);
        o.matParams = float4(0.0f, 0.0f, 0.8f, 0.0f);
        o.curClip   = float4(0.0f, 0.0f, 0.0f, 1.0f);
        o.prevClip  = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return o;
    }

    float3 prevWorldPos = (vFogParams.w > 0.5f)
        ? float3(dot(sh.prevRow0, lp), dot(sh.prevRow1, lp), dot(sh.prevRow2, lp))
        : worldPos;

    float3 nrm = float3(
        dot(sh.row0.xyz, vtx.normal),
        dot(sh.row1.xyz, vtx.normal),
        dot(sh.row2.xyz, vtx.normal));
    float nLenSq = dot(nrm, nrm);
    float3 worldNrm = (nLenSq > 1e-8f) ? (nrm * rsqrt(nLenSq)) : float3(0.0f, 1.0f, 0.0f);

    float4 curClip  = mul(float4(worldPos, 1.0f), mViewProj);
    float4 prevClip = mul(float4(prevWorldPos, 1.0f), mPrevViewProj);

    uint col = vtx.packedCol;
    float3 baseCol = float3(
        float(col & 0xFFu) * (1.0f / 255.0f),
        float((col >> 8u) & 0xFFu) * (1.0f / 255.0f),
        float((col >> 16u) & 0xFFu) * (1.0f / 255.0f));
    uint aByte = (col >> 24u) & 0xFFu;
    float isCap = ((aByte & 0x80u) != 0u) ? 1.0f : 0.0f;
    float vRough = clamp(float(aByte & 0x7Fu) * (1.0f / 127.0f), 0.12f, 0.98f);

    o.pos       = curClip;
    o.pos.xy   += vJitter.xy * o.pos.w;
    o.worldPos  = worldPos;
    o.worldNrm  = worldNrm;
    o.localPos  = vtx.pos;
    o.albedoCap = float4(baseCol, isCap);
    o.matParams = float4(
        mul(float4(worldPos, 1.0f), mView).z,
        saturate(sh.params.y),
        clamp(lerp(sh.params.z, vRough, 0.5f), 0.12f, 0.98f),
        float(shardIdx) * 0.1731f);
    o.curClip   = curClip;
    o.prevClip  = prevClip;
    return o;
}

float DistributionGGX(float NdotH, float roughness)
{
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    return a2 / max(3.14159265f * denom * denom, 1e-5f);
}

float GeometrySchlickGGX(float NdotV, float roughness)
{
    float r = roughness + 1.0f;
    float k = (r * r) * 0.125f;
    return NdotV / max(NdotV * (1.0f - k) + k, 1e-5f);
}

float3 FresnelSchlick(float cosTheta, float3 F0)
{
    return F0 + (1.0f - F0) * pow(saturate(1.0f - cosTheta), 5.0f);
}

float ProceduralGrain(float3 p, float seed, float isCap)
{
    // Subtle triplanar fiber / fracture micro-variation (no external textures required)
    float3 q = p * (isCap > 0.5f ? 34.0f : 22.0f) + float3(seed * 7.3f, seed * 11.7f, seed * 5.1f);
    float g0 = sin(q.x * 1.7f + sin(q.y * 0.6f + q.z * 0.9f) * 2.1f);
    float g1 = sin(q.z * 2.9f - q.y * 1.3f + g0 * 0.8f);
    float micro = frac(sin(dot(floor(p * 80.0f), float3(12.9898f, 78.233f, 37.719f))) * 43758.5453f);
    float grain = (0.55f * g0 + 0.45f * g1) * 0.08f + (micro - 0.5f) * (isCap > 0.5f ? 0.11f : 0.06f);
    return clamp(1.0f + grain, 0.78f, 1.18f);
}

struct PSOut
{
    float4 color : SV_Target0;
    float4 heat  : SV_Target1;
    float4 mv    : SV_Target2;
};

PSOut PSMain(VSOut i)
{
    float3 N = normalize(i.worldNrm);
    float3 V = normalize(vCameraPos.xyz - i.worldPos);
    if (dot(N, V) < 0.0f)
        N = -N;

    float NdotV = max(dot(N, V), 1e-4f);

    float isCap     = i.albedoCap.w;
    float grain     = ProceduralGrain(i.localPos, i.matParams.w, isCap);
    float3 baseCol  = i.albedoCap.rgb * grain;
    // Slight roughness boost on freshly sheared fracture interior caps
    float metallic  = i.matParams.y * lerp(1.0f, 0.55f, isCap);
    float roughness = clamp(i.matParams.z + isCap * 0.12f, 0.12f, 0.98f);

    float3 F0 = lerp(float3(0.04f, 0.04f, 0.04f), baseCol, metallic);
    float3 diffuseColor = baseCol * (1.0f - metallic);

    // Hemisphere + ambient indirect lighting
    float hemiFactor = saturate(N.y * 0.5f + 0.5f);
    float undergroundMul = (vHemiColor.w > 0.5f) ? 0.35f : 1.0f;
    float3 envSky = vHemiColor.rgb * undergroundMul;
    float3 envGround = vAmbientColor.rgb * 0.65f;
    float3 indirectDiffuse = diffuseColor * (lerp(envGround, envSky, hemiFactor) + vAmbientColor.rgb);

    // Subtle analytic environment reflection for metallic / varnished shards
    float3 R = reflect(-V, N);
    float reflSky = smoothstep(-0.2f, 0.85f, R.y);
    float3 envRefl = lerp(envGround * 0.6f, envSky * 1.15f + float3(0.02f, 0.02f, 0.02f), reflSky);
    float3 Fenv = FresnelSchlick(NdotV, F0);
    float3 indirectSpec = envRefl * Fenv * lerp(0.85f, 0.12f, roughness);

    // Direct sunlight GGX specular + Lambert diffuse
    float3 directLit = float3(0.0f, 0.0f, 0.0f);
    if (vSunDirWorld.w > 0.5f)
    {
        float3 L = normalize(vSunDirWorld.xyz);
        float NdotL = saturate(dot(N, L));
        if (NdotL > 0.0f)
        {
            float3 H = normalize(V + L);
            float NdotH = saturate(dot(N, H));
            float HdotV = saturate(dot(H, V));

            float  D = DistributionGGX(NdotH, roughness);
            float  G = GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
            float3 F = FresnelSchlick(HdotV, F0);

            float3 spec = (D * G * F) / max(4.0f * NdotV * NdotL, 1e-4f);
            float3 kD = (1.0f - F) * (1.0f - metallic);
            float3 diff = kD * baseCol * (1.0f / 3.14159265f);

            directLit = (diff + spec) * vSunColor.rgb * NdotL;
        }
    }

    float3 lit = (indirectDiffuse + indirectSpec + directLit) * max(vAmbientColor.w, 0.25f);

    // Distance fog
    float fogT = saturate((max(i.matParams.x, 0.0f) - vFogColor.w) * vFogParams.x);
    lit = lerp(lit, vFogColor.rgb, fogT * fogT);

    PSOut o;
    o.color = float4(max(lit, 0.0f), 1.0f);
    o.heat  = float4(0.0f, 0.0f, 0.0f, 0.0f);

    float2 uvMv = float2(0.0f, 0.0f);
    if (i.curClip.w > 1e-4f && i.prevClip.w > 1e-4f)
    {
        float2 ndcDelta = (i.curClip.xy / i.curClip.w) - (i.prevClip.xy / i.prevClip.w);
        uvMv = float2(ndcDelta.x, -ndcDelta.y) * 0.5f;
    }
    o.mv = float4(uvMv, 0.0f, 0.0f);
    return o;
}
