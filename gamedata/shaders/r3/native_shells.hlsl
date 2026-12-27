// ============================================================================
// NextRay-Engine — Physical Persistent GPU-Instanced Shell Casings
// ============================================================================
// Dual-target HLSL:
//   - DX12 SM 6.6 Bindless RootSig B: -DUSE_DX12_DXIL=1 -DUSE_DX12_BINDLESS=1
//   - DX11 SM 5.0:                    (default, no bindless defines)
//
// Renders opaque metallic brass & shotgun polymer casings into:
//   - SV_Target0 (rt_Generic_0):          PBR-lit casing color with sun GGX + hemi/ambient + fog
//   - SV_Target1 (rt_Heat):               thermal signature ONLY on casing pixels (3DSS-safe)
//   - SV_Target2 (rt_ssfx_motion_vectors): UV-space motion vectors (curUV - prevUV, ssfx_mv_calc convention)

static const uint SHELL_CALIBER_MASK    = 0xFu;
static const uint SHELL_FLAG_ACTOR_HUD  = 0x10u;
static const uint SHELL_FLAG_HIDE_IN_SVP = 0x20u;

struct SShellMeshVertex
{
    float4 posV;     // xyz = local pos (Y in [-0.5, +0.5]), w = vCoord [0..1]
    float4 normPad;  // xyz = local smooth normal, w = 0
};

struct SShellInstanceGPU
{
    float3 pos;
    float  heat;
    float4 quat;
    float3 scale;
    uint   typeAndFlags;
    float3 prevPos;
    float  _pad0;
};

#ifdef USE_DX12_BINDLESS
cbuffer ShellsRootIndices : register(b0)
{
    uint g_vertsSrvIdx;
    uint g_instSrvIdx;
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

cbuffer ShellsPassCB : register(b1)
#else
cbuffer ShellsPassCB : register(b0)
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
StructuredBuffer<SShellMeshVertex>  g_ShellVerts     : register(t0);
StructuredBuffer<SShellInstanceGPU> g_ShellInstances : register(t1);
#endif

struct VSOut
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float  viewZ    : TEXCOORD2;
    float  vCoord   : TEXCOORD3;
    float  heat     : TEXCOORD4;
    nointerpolation uint caliber : TEXCOORD5;
    float4 curClip  : TEXCOORD6;
    float4 prevClip : TEXCOORD7;
};

float3 QuatRotate(float4 q, float3 v)
{
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

VSOut VSMain(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
#ifdef USE_DX12_BINDLESS
    StructuredBuffer<SShellMeshVertex>  g_ShellVerts     = ResourceDescriptorHeap[g_vertsSrvIdx];
    StructuredBuffer<SShellInstanceGPU> g_ShellInstances = ResourceDescriptorHeap[g_instSrvIdx];
#endif

    SShellInstanceGPU inst = g_ShellInstances[instanceID];
    SShellMeshVertex  vtx  = g_ShellVerts[vertexID];

    VSOut o;
    const uint caliber = inst.typeAndFlags & SHELL_CALIBER_MASK;
    const bool isSVP = (vCameraPos.w > 0.5f);
    const bool hideInSvp = isSVP && ((inst.typeAndFlags & SHELL_FLAG_HIDE_IN_SVP) != 0u);

    float3 toCam = inst.pos - vCameraPos.xyz;
    float distSq = dot(toCam, toCam);
    if (hideInSvp || inst.scale.y <= 1e-5f || distSq > vFogParams.z)
    {
        o.pos      = float4(0.0f, 0.0f, -2.0f, 1.0f);
        o.worldPos = float3(0.0f, 0.0f, 0.0f);
        o.worldNrm = float3(0.0f, 1.0f, 0.0f);
        o.viewZ    = 0.0f;
        o.vCoord   = 0.0f;
        o.heat     = 0.0f;
        o.caliber  = caliber;
        o.curClip  = float4(0.0f, 0.0f, 0.0f, 1.0f);
        o.prevClip = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return o;
    }

    // Morph tapered rifle mouth back to a straight cylinder for pistol (1) and shotgun (2) hulls
    float3 localPos = vtx.posV.xyz;
    float3 localNrm = vtx.normPad.xyz;
    if ((caliber == 1u || caliber == 2u) && vtx.posV.w > 0.75f)
    {
        localPos.xz *= (1.0f / 0.72f);
        localNrm = normalize(float3(localNrm.x, 0.05f, localNrm.z));
    }

    float3 scaledPos = localPos * inst.scale;
    float4 q = inst.quat;
    float qLenSq = dot(q, q);
    q = (qLenSq > 1e-6f) ? (q * rsqrt(qLenSq)) : float4(0.0f, 0.0f, 0.0f, 1.0f);

    float3 rotScaled    = QuatRotate(q, scaledPos);
    float3 worldPos     = inst.pos + rotScaled;
    float3 prevInstPos  = (vFogParams.w > 0.5f) ? inst.prevPos : inst.pos;
    float3 prevWorldPos = prevInstPos + rotScaled;

    // Correct non-uniform scale normal transform: scale normal by inverse scale then rotate
    float3 invScale = 1.0f / max(inst.scale, float3(1e-4f, 1e-4f, 1e-4f));
    float3 worldNrm = normalize(QuatRotate(q, normalize(localNrm * invScale)));

    float4 curClip  = mul(float4(worldPos, 1.0f), mViewProj);
    float4 prevClip = mul(float4(prevWorldPos, 1.0f), mPrevViewProj);

    o.pos      = curClip;
    o.pos.xy  += vJitter.xy * o.pos.w;
    o.worldPos = worldPos;
    o.worldNrm = worldNrm;
    o.viewZ    = mul(float4(worldPos, 1.0f), mView).z;
    o.vCoord   = vtx.posV.w;
    o.heat     = inst.heat;
    o.caliber  = caliber;
    o.curClip  = curClip;
    o.prevClip = prevClip;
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
    // Double-sided safety for open mouth interior
    if (dot(N, V) < 0.0f)
        N = -N;

    float NdotV = max(dot(N, V), 1e-4f);

    // Material parameters by caliber & axial vCoord
    float3 baseAlbedo = float3(0.86f, 0.68f, 0.34f); // Rifle brass
    float metallic  = 0.92f;
    float roughness = 0.24f;

    if (i.caliber == 1u)
    {
        // Pistol brass (slightly brighter nickel-brass tint)
        baseAlbedo = float3(0.84f, 0.70f, 0.38f);
        metallic   = 0.92f;
        roughness  = 0.22f;
    }
    else if (i.caliber == 2u)
    {
        // Shotgun hull: brass head (v < 0.30) + dark red ribbed polymer tube (v >= 0.30)
        if (i.vCoord < 0.30f)
        {
            baseAlbedo = float3(0.86f, 0.68f, 0.34f);
            metallic   = 0.92f;
            roughness  = 0.25f;
        }
        else
        {
            baseAlbedo = float3(0.56f, 0.06f, 0.05f);
            metallic   = 0.04f;
            roughness  = 0.42f;
        }
    }
    else if (i.caliber == 3u)
    {
        // Heavy caliber brass (richer warm bronze-brass)
        baseAlbedo = float3(0.88f, 0.64f, 0.29f);
        metallic   = 0.93f;
        roughness  = 0.23f;
    }

    // Subtle carbon soot darkening near open mouth tip
    float soot = 1.0f - 0.35f * smoothstep(0.84f, 1.0f, i.vCoord);
    baseAlbedo *= soot;

    float3 F0 = lerp(float3(0.04f, 0.04f, 0.04f), baseAlbedo, metallic);
    float3 diffuseColor = baseAlbedo * (1.0f - metallic);

    // Hemisphere + ambient indirect lighting
    float hemiFactor = saturate(N.y * 0.5f + 0.5f);
    float undergroundMul = (vHemiColor.w > 0.5f) ? 0.35f : 1.0f;
    float3 envSky = vHemiColor.rgb * undergroundMul;
    float3 envGround = vAmbientColor.rgb * 0.65f;
    float3 indirectDiffuse = diffuseColor * (lerp(envGround, envSky, hemiFactor) + vAmbientColor.rgb);

    // Analytic metallic environment reflection (gives crisp brass glint even in overcast / shade)
    float3 R = reflect(-V, N);
    float reflSky = smoothstep(-0.2f, 0.85f, R.y);
    float3 envRefl = lerp(envGround * 0.7f, envSky * 1.45f + float3(0.04f, 0.04f, 0.04f), reflSky);
    float3 Fenv = FresnelSchlick(NdotV, F0);
    float3 indirectSpec = envRefl * Fenv * lerp(1.0f, 0.45f, roughness);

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
            float3 diff = kD * baseAlbedo * (1.0f / 3.14159265f);

            directLit = (diff + spec) * vSunColor.rgb * NdotL;
        }
    }

    float3 lit = (indirectDiffuse + indirectSpec + directLit) * max(vAmbientColor.w, 0.25f);

    // Subtle distance fog
    float fogT = saturate((max(i.viewZ, 0.0f) - vFogColor.w) * vFogParams.x);
    lit = lerp(lit, vFogColor.rgb, fogT * fogT);

    PSOut o;
    o.color = float4(max(lit, 0.0f), 1.0f);

    // 3DSS-safe thermal output: hot brass glows for ~6s then cools cleanly to 0.0
    float h = saturate(i.heat);
    o.heat = float4(h, h * 0.65f, 0.0f, 0.0f);

    // Engine-native UV-space motion vector (ssfx_mv_calc convention: curUV - prevUV, Y-down, z=0 world, w=0 normal TAA)
    float2 uvMv = float2(0.0f, 0.0f);
    if (i.curClip.w > 1e-4f && i.prevClip.w > 1e-4f)
    {
        float2 ndcDelta = (i.curClip.xy / i.curClip.w) - (i.prevClip.xy / i.prevClip.w);
        uvMv = float2(ndcDelta.x, -ndcDelta.y) * 0.5f;
    }
    o.mv = float4(uvMv, 0.0f, 0.0f);
    return o;
}
