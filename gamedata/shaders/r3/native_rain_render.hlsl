// ============================================================================
// NextRay-Engine — Pass 4: Analytical 3D Optical Raindrop Capsules + Splashes
// ============================================================================
// Entrypoints:
//   - VSDrops / PSDrops     : Closest point on 3D capsule [prevPos, pos],
//                             analytical 3D normal, Snell refraction (IOR=1.333)
//                             sampling rt_Generic_temp, Schlick Fresnel (F0=0.02)
//                             reflecting live sky + DxrSharcQuery, Garg-Nayar /
//                             dual-lobe Mie glints from Sun + AllWeatherJS
//                             multi-restrike lightning + world lights (with
//                             DXR visibility test for close spotlights < 15 m).
//   - VSSplashes / PSSplashes : Normal-aligned water crown / solid mist splashes.

#include "native_rain_common.hlsli"

cbuffer SRainDxrSceneCB : register(b2)
{
    DxrSceneCBData g_scene;
};

// Dual-lobe Mie / Garg-Nayar phase function for water droplets (strong forward scatter + crisp rainbow back-glint)
float EvalRainMiePhase(float cosTheta)
{
    // Forward lobe (g = 0.82)
    float g1 = 0.82f;
    float d1 = max(1.0f + g1 * g1 - 2.0f * g1 * cosTheta, 0.02f);
    float forward = (1.0f - g1 * g1) / (4.0f * DXR_PI * d1 * sqrt(d1));

    // Specular/rainbow back-scatter lobe (g = -0.35 + primary 42-deg rainbow rim)
    float g2 = -0.35f;
    float d2 = max(1.0f + g2 * g2 - 2.0f * g2 * cosTheta, 0.08f);
    float back = (1.0f - g2 * g2) / (4.0f * DXR_PI * d2 * sqrt(d2));

    float rainbowRing = exp(-pow(cosTheta + 0.743f, 2.0f) * 28.0f) * 0.35f;
    return forward * 0.42f + back * 0.55f + rainbowRing;
}

// ============================================================================
// 1. 3D Analytical Optical Raindrop Capsules
// ============================================================================
struct VSDropOut
{
    float4 pos       : SV_Position;
    float3 worldPos  : TEXCOORD0;
    float  viewZ     : TEXCOORD1;
    nointerpolation float3 capA      : TEXCOORD2;
    nointerpolation float3 capB      : TEXCOORD3;
    nointerpolation float  capRadius : TEXCOORD4;
    nointerpolation float  dropPhysR : TEXCOORD5;
    nointerpolation uint   flags     : TEXCOORD6;
};

VSDropOut VSDrops(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    StructuredBuffer<SRainDropGPU> g_Drops   = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    StructuredBuffer<uint>         g_VisList = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];

    uint slot = g_VisList[instanceID];
    SRainDropGPU d = g_Drops[slot];

    float3 seg = d.pos - d.prevPos;
    float segLen = length(seg);
    // Clamp streak length so very long teleports / hitches never span the whole screen
    float maxStreak = ((d.flags & RAIN_DROP_IS_DRIP) != 0u) ? 0.28f : 0.42f;
    if (segLen > maxStreak)
    {
        d.prevPos = d.pos - (seg / segLen) * maxStreak;
        seg = d.pos - d.prevPos;
        segLen = maxStreak;
    }

    float3 center = 0.5f * (d.prevPos + d.pos);
    float3 toCam = vCameraPos.xyz - center;
    float distToCam = max(length(toCam), 0.1f);
    float3 viewDir = toCam / distToCam;

    // Guarantee sub-pixel raindrop capsules stay >= 1.15 screen pixels wide for clean AA/optical shading
    float pixelWorldR = distToCam * vCameraRight.w;
    float visualR = max(d.radius * 2.8f, pixelWorldR * 1.15f);

    float3 axisY = (segLen > 1e-4f) ? (seg / segLen) : float3(0.0f, -1.0f, 0.0f);
    float3 axisX = cross(viewDir, axisY);
    float axLenSq = dot(axisX, axisX);
    axisX = (axLenSq > 1e-6f) ? (axisX * rsqrt(axLenSq)) : vCameraRight.xyz;

    // Static quad IB {0,1,2, 2,1,3} -> 4 corners in [-1, 1]
    float2 corner = float2(
        ((vertexID & 2u) != 0u) ? 1.0f : -1.0f,
        ((vertexID & 1u) != 0u) ? 1.0f : -1.0f);

    float halfLen = segLen * 0.5f + visualR * 1.35f;
    float halfWid = visualR * 1.35f;
    float3 worldPos = center + axisX * (corner.x * halfWid) + axisY * (corner.y * halfLen);

    VSDropOut o;
    o.pos       = mul(float4(worldPos, 1.0f), mViewProj);
    o.worldPos  = worldPos;
    o.viewZ     = mul(float4(worldPos, 1.0f), mView).z;
    o.capA      = d.prevPos;
    o.capB      = d.pos;
    o.capRadius = visualR;
    o.dropPhysR = d.radius;
    o.flags     = d.flags;
    return o;
}

float4 PSDrops(VSDropOut i) : SV_Target0
{
    if (i.viewZ <= 0.06f)
        discard;

    Texture2D<float4>               tSceneRefract = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(2)];
    Texture2D<float4>               tPosition     = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];
    RaytracingAccelerationStructure tlas          = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(4)];
    SamplerState                    sLinearClamp  = SamplerDescriptorHeap[RAIN_BINDLESS_IDX(5)];

    // Soft occlusion against linear scene depth
    int2 maxPix = int2(vScreenParams.xy) - 1;
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), maxPix);
    float sceneZ = tPosition.Load(int3(px, 0)).z;
    bool isSky = (sceneZ <= 0.001f || sceneZ >= (DXR_HIZ_SKY - 1.0f) || isnan(sceneZ) || isinf(sceneZ));
    if (!isSky && i.viewZ > sceneZ + 0.04f)
        discard;

    // Analytical closest point on 3D capsule segment [capA, capB] to camera ray
    float3 ro = vCameraPos.xyz;
    float3 rd = normalize(i.worldPos - ro);
    float3 ab = i.capB - i.capA;
    float abLenSq = dot(ab, ab);
    float3 ao = ro - i.capA;

    // Closest points between ray (ro + t*rd) and segment (capA + s*ab)
    float s = 0.5f;
    float t = length(i.worldPos - ro);
    if (abLenSq > 1e-8f)
    {
        float b = dot(rd, ab);
        float c = dot(rd, ao);
        float f = dot(ab, ao);
        float denom = max(abLenSq - b * b, 1e-6f);
        s = saturate((f - b * c) / denom);
        t = max(0.0f, dot(i.capA + ab * s - ro, rd));
    }
    else
    {
        t = max(0.0f, dot(i.capA - ro, rd));
    }

    float3 segPt = i.capA + ab * s;
    float3 rayPt = ro + rd * t;
    float3 perp = rayPt - segPt;
    float distSq = dot(perp, perp);
    float R = max(i.capRadius, 1e-4f);
    float rNorm2 = distSq / (R * R);
    if (rNorm2 >= 1.0f)
        discard;

    // Analytical 3D normal on the capsule surface facing the viewer
    float zFront = sqrt(max(1.0f - rNorm2, 0.0f));
    float3 N = normalize((perp / R) - rd * zFront);
    float3 V = -rd;
    float nDotV = saturate(dot(N, V));

    // Anti-aliased capsule edge & physical coverage attenuation (small sub-pixel drops fade transparently!)
    float edgeAA = smoothstep(1.0f, 0.48f, rNorm2);
    float physCoverage = saturate((i.dropPhysR * 2.8f) / max(R, 1e-4f));
    float isDripBoost = ((i.flags & RAIN_DROP_IS_DRIP) != 0u) ? 1.45f : 1.0f;
    float alpha = saturate(edgeAA * lerp(0.18f, 0.72f, physCoverage) * isDripBoost);

    // 1. Snell Refraction (IOR = 1.333) sampling rt_Generic_temp
    float2 screenUv = (float2(px) + 0.5f) * vScreenParams.zw;
    float3 viewN = mul(float4(N, 0.0f), mView).xyz;
    float refractScale = clamp(0.014f * (1.0f - nDotV * 0.5f) / max(i.viewZ * 0.35f + 0.5f, 0.5f), 0.001f, 0.018f);
    float2 refrUv = clamp(screenUv + float2(viewN.x, -viewN.y) * refractScale, float2(0.002f, 0.002f), float2(0.998f, 0.998f));
    float3 refrCol = tSceneRefract.SampleLevel(sLinearClamp, refrUv, 0.0f).rgb;

    // 2. Schlick Fresnel (F0 = 0.02 for water) reflecting sky dome + SHaRC multi-bounce cache
    float F0 = 0.02f;
    float fresnel = F0 + (1.0f - F0) * pow(1.0f - nDotV, 5.0f);
    float3 reflDir = reflect(rd, N);
    float3 envRefl = DxrSampleSkyDomeIrradiance(reflDir, g_scene);
    if (vHemiColor.w < 0.5f)
        envRefl = max(envRefl, vHemiColor.rgb * 0.55f);
    float4 sharc = DxrSharcQuery(segPt, N, g_scene);
    if (sharc.w > 0.05f)
        envRefl = lerp(envRefl, sharc.rgb, saturate(sharc.w));

    // 3. Garg-Nayar / Dual-Lobe Mie Glints
    float3 glint = float3(0.0f, 0.0f, 0.0f);

    // 3a. Sun glint
    if (vSunDirColor.w > 0.5f && vHemiColor.w < 0.5f)
    {
        float3 L = normalize(vSunDirColor.xyz);
        float cosTheta = dot(rd, L);
        float mie = EvalRainMiePhase(cosTheta);
        float spec = pow(saturate(dot(N, normalize(L + V))), 64.0f);
        glint += vSunColor.rgb * (mie * 0.38f + spec * 1.85f);
    }

    // 3b. AllWeatherJS multi-restrike lightning flash glint (leader + returnStroke + bolt + afterglow)
    if (vLightningDir.w > 0.5f && vLightningColor.w > 0.005f)
    {
        float3 L = normalize(vLightningDir.xyz);
        float cosTheta = dot(rd, L);
        float mie = EvalRainMiePhase(cosTheta);
        float spec = pow(saturate(dot(N, normalize(L + V))), 48.0f);
        float strokeBoost = vLightningEnv.x * 0.35f + vLightningEnv.y * 1.45f + vLightningEnv.z * 0.90f + vLightningEnv.w * 0.45f;
        glint += vLightningColor.rgb * (strokeBoost * (mie * 0.55f + spec * 2.2f));
    }

    // 3c. Nearby dynamic world lights (flashlights, campfires, streetlamps) with DXR spot visibility < 15 m
    uint lightCount = min(g_scene.vCacheIndices.w, 16u);
    if (lightCount > 0u && g_scene.vCacheIndices.z != DXR_INVALID_SRV)
    {
        StructuredBuffer<DxrWorldLightGPU> lights = ResourceDescriptorHeap[g_scene.vCacheIndices.z];
        bool tracedSpot = false;

        [loop]
        for (uint li = 0u; li < lightCount; ++li)
        {
            DxrWorldLightGPU L = lights[li];
            float3 toL = L.posRange.xyz - segPt;
            float distSq = dot(toL, toL);
            float rangeSq = L.posRange.w * L.posRange.w;
            if (distSq >= rangeSq || distSq < 1e-4f)
                continue;

            float dist = sqrt(distSq);
            float3 lDir = toL / dist;
            float att = saturate(1.0f - distSq / max(rangeSq, 0.1f));
            att *= att;

            bool isSpot = (L.colorType.w > 0.5f);
            if (isSpot)
            {
                float spotCos = dot(-lDir, L.dirCone.xyz);
                float spotAtt = saturate((spotCos - L.dirCone.w) * L.extra.x);
                att *= spotAtt * spotAtt;
            }
            if (att <= 0.004f)
                continue;

            float vis = 1.0f;
            if (isSpot && !tracedSpot && dist < 15.0f && dist > 0.35f)
            {
                tracedSpot = true;
                float dummyT;
                bool occ = DxrTraceShadowOpaque(tlas, segPt, lDir, 0.05f, dist - 0.25f, DXR_LIGHT_RAY_FLAGS, dummyT);
                vis = occ ? 0.0f : 1.0f;
            }

            float cosTheta = dot(rd, lDir);
            float mie = EvalRainMiePhase(cosTheta);
            float spec = pow(saturate(dot(N, normalize(lDir + V))), 40.0f);
            glint += max(L.colorType.rgb, 0.0f) * (att * vis * (mie * 0.65f + spec * 1.9f));
        }
    }

    // Compose refracted background + Fresnel reflection + Mie/specular glints
    float3 finalCol = lerp(refrCol, envRefl, saturate(fresnel * 1.35f)) + glint * (0.45f + 0.55f * fresnel);

    // Distance fog blend
    float fogT = saturate((i.viewZ - vFogColor.w) * vFogParams.x);
    finalCol = lerp(finalCol, vFogColor.rgb, fogT * 0.75f);
    alpha *= (1.0f - smoothstep(14.0f, 18.0f, i.viewZ));

    if (!isSky)
        alpha *= saturate((sceneZ - i.viewZ) * 12.0f);

    return float4(clamp(finalCol, 0.0f, 8.0f), saturate(alpha));
}

// ============================================================================
// 2. Normal-Aligned Impact Splashes (Water Crowns + Solid Surface Micro-Spray)
// ============================================================================
struct VSSplashOut
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float  viewZ    : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    nointerpolation float lifeT   : TEXCOORD3;
    nointerpolation float isWater : TEXCOORD4;
};

VSSplashOut VSSplashes(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    StructuredBuffer<SRainSplashGPU> g_Splashes = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(0)];
    StructuredBuffer<uint>           g_VisList  = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(1)];

    uint idx = g_VisList[instanceID];
    SRainSplashGPU sp = g_Splashes[idx];

    float lifeT = saturate(sp.age / RAIN_SPLASH_LIFE);
    float baseScale = abs(sp.scaleFlags);
    bool isWater = (sp.scaleFlags > 0.0f);

    float2 corner = float2(
        ((vertexID & 2u) != 0u) ? 1.0f : -1.0f,
        ((vertexID & 1u) != 0u) ? 1.0f : -1.0f);
    float2 uv = float2(corner.x * 0.5f + 0.5f, 0.5f - corner.y * 0.5f);

    // Upright billboard rising along surface normal (crown expands horizontally & lifts slightly)
    float3 upAxis = normalize(sp.normal);
    float3 toCam = vCameraPos.xyz - sp.pos;
    float3 sideAxis = cross(upAxis, toCam);
    float sLenSq = dot(sideAxis, sideAxis);
    sideAxis = (sLenSq > 1e-6f) ? (sideAxis * rsqrt(sLenSq)) : vCameraRight.xyz;

    float expandW = baseScale * (0.45f + lifeT * 1.45f);
    float expandH = baseScale * (isWater ? (0.85f * sin(lifeT * DXR_PI)) : (0.55f + 0.65f * lifeT));
    float3 worldPos = sp.pos
        + sideAxis * (corner.x * expandW)
        + upAxis * ((corner.y * 0.5f + 0.5f) * max(expandH, 0.01f));

    VSSplashOut o;
    o.pos      = mul(float4(worldPos, 1.0f), mViewProj);
    o.worldPos = worldPos;
    o.viewZ    = mul(float4(worldPos, 1.0f), mView).z;
    o.uv       = uv;
    o.lifeT    = lifeT;
    o.isWater  = isWater ? 1.0f : 0.0f;
    return o;
}

float4 PSSplashes(VSSplashOut i) : SV_Target0
{
    if (i.viewZ <= 0.06f)
        discard;

    Texture2D<float4> tPosition = ResourceDescriptorHeap[RAIN_BINDLESS_IDX(3)];
    int2 maxPix = int2(vScreenParams.xy) - 1;
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), maxPix);
    float sceneZ = tPosition.Load(int3(px, 0)).z;
    bool isSky = (sceneZ <= 0.001f || sceneZ >= (DXR_HIZ_SKY - 1.0f) || isnan(sceneZ) || isinf(sceneZ));
    if (!isSky && i.viewZ > sceneZ + 0.06f)
        discard;

    // Procedural crown / micro-spray mask
    float2 p = i.uv * 2.0f - 1.0f;
    float arc = 0.0f;
    if (i.isWater > 0.5f)
    {
        // Expanding water crown ring + beaded rim
        float r = length(float2(p.x, (p.y + 0.35f) * 1.25f));
        float ring = exp(-pow((r - 0.62f) * 6.5f, 2.0f));
        float beads = 0.65f + 0.35f * sin(atan2(p.y + 0.35f, p.x) * 7.0f);
        arc = ring * beads * smoothstep(0.95f, 0.25f, abs(p.y));
    }
    else
    {
        // Soft impact mist puff on concrete/metal/asphalt
        float r2 = dot(p, p);
        if (r2 >= 1.0f)
            discard;
        arc = pow(saturate(1.0f - r2), 2.2f);
    }

    float fade = sin(i.lifeT * DXR_PI) * (1.0f - smoothstep(11.0f, 16.0f, i.viewZ));
    float alpha = saturate(arc * fade * (i.isWater > 0.5f ? 0.55f : 0.34f));
    if (alpha < 0.005f)
        discard;

    // Ambient + Sun + Lightning + SHaRC illumination
    float3 lit = vHemiColor.rgb * 0.65f + float3(0.04f, 0.045f, 0.05f);
    if (vSunDirColor.w > 0.5f && vHemiColor.w < 0.5f)
        lit += vSunColor.rgb * 0.35f;
    if (vLightningDir.w > 0.5f && vLightningColor.w > 0.005f)
        lit += vLightningColor.rgb * (vLightningColor.w * 0.85f);

    float4 sharc = DxrSharcQuery(i.worldPos, float3(0.0f, 1.0f, 0.0f), g_scene);
    if (sharc.w > 0.05f)
        lit = max(lit, sharc.rgb * 0.85f);

    float fogT = saturate((i.viewZ - vFogColor.w) * vFogParams.x);
    lit = lerp(lit, vFogColor.rgb, fogT * 0.75f);

    return float4(clamp(lit, 0.0f, 4.0f), alpha);
}
