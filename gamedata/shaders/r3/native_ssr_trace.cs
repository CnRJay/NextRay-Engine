#include "native_common.hlsli"

#ifndef USE_DX12_BINDLESS
Texture2D<float2>   g_HiZ           : register(t0);
#ifdef USE_MSAA
Texture2DMS<float4> g_Position      : register(t1);
Texture2DMS<float4> g_Diffuse       : register(t2);
Texture2DMS<float4> g_SceneColor    : register(t3);
Texture2DMS<float4> g_MotionVectors : register(t5);
#else
Texture2D<float4>   g_Position      : register(t1);
Texture2D<float4>   g_Diffuse       : register(t2);
Texture2D<float4>   g_SceneColor    : register(t3);
Texture2D<float4>   g_MotionVectors : register(t5);
#endif
Texture3D<float4>   g_STBN          : register(t4);
TextureCube<float4> g_Env0          : register(t6);
TextureCube<float4> g_Env1          : register(t7);
Texture2D<float4>   g_Tonemap       : register(t8);
Texture3D<float4>   g_WorldGiClip0  : register(t9);
Texture3D<float4>   g_WorldGiClip1  : register(t10);
#endif

cbuffer NativeWorldGISpecCB : NATIVE_CB_PASS
{
    float4 vWgiClip0Origin; // xyz = origin, w = voxelXZ (0.5)
    float4 vWgiClip0Extra;  // x = voxelY (0.5), y = enabled (0/1), zw = pad
    float4 vWgiClip1Origin; // xyz = origin, w = voxelXZ (2.0)
    float4 vWgiClip1Extra;  // x = voxelY (1.5), y = pad, z = pad, w = pad
};

#ifndef USE_DX12_BINDLESS
SamplerState g_SmpPoint      : register(s0);
SamplerState g_SmpLinear     : register(s1);
SamplerState g_SmpLinearWrap : register(s2);

RWTexture2D<float4> g_SsrRaw  : register(u0); // rgb = reflection color, a = hit viewZ (0 for sky/miss)
RWTexture2D<float4> g_SsrMeta : register(u1); // r = reflectWeight, g = roughness, b = hitConfidence, a = hitDist
#endif

void BuildBasis(float3 n, out float3 t, out float3 b)
{
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float k = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * k, -s * n.x);
    b = float3(k, s + n.y * n.y * a, -n.y);
}

// Heitz 2018 Visible Normal Distribution Function (GGX VNDF) importance sampling
float3 SampleGGXVNDF(float3 Ve, float alpha, float2 u)
{
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = (lensq > 1e-6f) ? (float3(-Vh.y, Vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
    float3 T2 = cross(Vh, T1);

    float r = sqrt(saturate(u.x));
    float phi = 2.0f * NATIVE_PI * u.y;
    float sPhi, cPhi;
    sincos(phi, sPhi, cPhi);
    float t1 = r * cPhi;
    float t2 = r * sPhi;
    float s = 0.5f * (1.0f + Vh.z);
    t2 = (1.0f - s) * sqrt(max(1.0f - t1 * t1, 0.0f)) + s * t2;

    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0f, 1.0f - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0f, Nh.z)));
}

// Exact physical Fresnel for dielectric water (IOR = 1.333)
hfloat FresnelDielectric(hfloat cosI, hfloat ior)
{
    hfloat g2 = ior * ior - hfloat(1.0) + cosI * cosI;
    if (g2 <= hfloat(0.0))
        return hfloat(1.0);
    hfloat g = sqrt(g2);
    hfloat A = (g - cosI) / max(g + cosI, hfloat(1e-4));
    hfloat B = (cosI * (g + cosI) - hfloat(1.0)) / max(cosI * (g - cosI) + hfloat(1.0), hfloat(1e-4));
    return saturate(hfloat(0.5) * A * A * (hfloat(1.0) + B * B));
}

float UnpackMtl(float mtlHemi)
{
    uint packed = asuint(mtlHemi);
    uint packedMtl = ((packed >> 21u) & 15u) + (((packed & 0x80000000u) == 0u) ? 0u : 16u);
    return float(packedMtl) * (1.0f / 31.0f) * 1.333333333f;
}

float3 SampleSceneColorBilinear(float2 uv, uint2 dims)
{
#ifdef USE_DX12_BINDLESS
    Texture2D<float4> g_SceneColor = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    SamplerState      g_SmpLinear  = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(14)];
    return g_SceneColor.SampleLevel(g_SmpLinear, uv, 0.0f).rgb;
#elif defined(USE_MSAA)
    uint2 p = min(uint2(uv * float2(dims)), dims - 1u);
    return g_SceneColor.Load(int2(p), 0).rgb;
#else
    return g_SceneColor.SampleLevel(g_SmpLinear, uv, 0.0f).rgb;
#endif
}

// Live rotated X-Ray upper-hemisphere skybox cubemap fallback (matches sky2.vs / sky2.ps exposure & tone curve!)
hfloat3 SampleSkyFallback(float3 worldReflDir, hfloat roughness, hfloat hemiVis, bool isPuddle)
{
    if (vSsrFog.w > 0.5f)
        return hfloat3(0.0, 0.0, 0.0);

    hfloat upMask = isPuddle ? smoothstep(hfloat(-0.06), hfloat(0.16), hfloat(worldReflDir.y)) : smoothstep(hfloat(-0.02), hfloat(0.36), hfloat(worldReflDir.y));
    hfloat skyVis = (isPuddle ? smoothstep(hfloat(0.04), hfloat(0.35), hemiVis) : smoothstep(hfloat(0.06), hfloat(0.50), hemiVis)) * upMask;
    if (skyVis <= hfloat(0.002))
        return hfloat3(0.0, 0.0, 0.0);

#ifdef USE_DX12_BINDLESS
    TextureCube<float4> g_Env0      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(6)];
    TextureCube<float4> g_Env1      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(7)];
    Texture2D<float4>   g_Tonemap   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(8)];
    SamplerState        g_SmpLinear = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(14)];
#endif

    float3 d = normalize(float3(worldReflDir.x, max(worldReflDir.y, 0.015f), worldReflDir.z));

    // Rotate by sky_rotation and project onto X-Ray's upper-hemisphere skybox cubemap
    // (sky_s0/sky_s1 map y in [0..1] across cube y in [-1..+1]: d.y = d.y * 2 - 1!)
    float sRot, cRot;
    sincos(vSsrExtra.y, sRot, cRot);
    float3 skyDir = float3(d.x * cRot - d.z * sRot, d.y, d.x * sRot + d.z * cRot);
    float3 da = abs(skyDir);
    float3 domeDir = skyDir / max(da.x, max(da.y, da.z));
    domeDir.y = domeDir.y * 2.0f - 1.0f;

    float mip = isPuddle ? clamp(float(roughness) * 2.0f, 0.0f, 1.5f) : clamp(float(roughness) * 4.5f, 0.0f, 4.5f);
    hfloat3 e0 = hfloat3(min(max(g_Env0.SampleLevel(g_SmpLinear, domeDir, mip).rgb, 0.0f), 64.0f));
    hfloat3 e1 = hfloat3(min(max(g_Env1.SampleLevel(g_SmpLinear, domeDir, mip).rgb, 0.0f), 64.0f));
    hfloat3 env = lerp(e0, e1, hfloat(saturate(vSsrConfig.w)));

    // Match sky2.vs / sky2.ps calibration (sky_color * 1.7 + unclamped s_tonemap + Reinhard shoulder)
    // so pitching down (sky exiting top of screen) never drops from bright liveSky into a dark fallback cliff.
    // Note: skyVis is applied once in finalReflectWeight (skyFallbackWeight), NOT multiplied into color here.
    hfloat3 skyTint = max(hfloat3(min(max(vSkyColor.rgb, 0.0f), 64.0f)), hfloat3(0.002, 0.002, 0.002)) * hfloat(1.7);
    hfloat3 cubeSky = env * skyTint;

    // Smoothly blend only the lowest horizon band into live weather fog (never wash out zenith blue sky)
    hfloat horizonBlend = hfloat(1.0) - smoothstep(hfloat(0.0), hfloat(0.14), hfloat(d.y));
    cubeSky = lerp(cubeSky, hfloat3(min(max(vFogColorWorld.rgb, 0.0f), 64.0f)) * hfloat(1.35), horizonBlend * hfloat(0.45));

    float rawTm = g_Tonemap.Load(int3(0, 0, 0)).x;
    hfloat tmScale = hfloat((isnan(rawTm) || isinf(rawTm)) ? 1.0f : clamp(rawTm, 0.35f, 2.5f));
    hfloat3 exposedSky = min(max(cubeSky * tmScale, hfloat(0.0)), hfloat(64.0));
    hfloat3 tonemappedSky = (exposedSky * (hfloat(1.0) + exposedSky * hfloat(1.0 / 2.89))) / (exposedSky + hfloat(1.0));

    // Gently rein in skybox reflection energy only on near-black midnight skies (zero penalty on overcast dusk/twilight)
    hfloat skyLuma = dot(hfloat3(min(max(vSkyColor.rgb, 0.0f), 64.0f)), hfloat3(0.2126, 0.7152, 0.0722));
    hfloat nightSkyDamp = lerp(hfloat(0.55), hfloat(1.0), smoothstep(hfloat(0.008), hfloat(0.055), skyLuma));

    hfloat3 sky = tonemappedSky * (hfloat(vSsrParams.y) * nightSkyDamp);
    return clamp(sky, hfloat(0.0), hfloat(3.0));
}

// World-Space Local Specular IBL from 2-cascade 3D Radiance Clipmap (used for indoor/non-puddle surfaces)
float4 SampleWgiClipmap(float3 worldPos)
{
#ifdef USE_DX12_BINDLESS
    Texture3D<float4> g_WorldGiClip0  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(9)];
    Texture3D<float4> g_WorldGiClip1  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(10)];
    SamplerState      g_SmpLinearWrap = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(15)];
#endif
    float3 vSize0 = float3(vWgiClip0Origin.w, vWgiClip0Extra.x, vWgiClip0Origin.w);
    float3 half0  = float3(32.0f, 16.0f, 32.0f) * vSize0;
    float3 rel0   = abs(worldPos - vWgiClip0Origin.xyz) / half0;
    float  maxR0  = max(rel0.x, max(rel0.y, rel0.z));
    float  w0     = (maxR0 < 0.96f) ? (1.0f - smoothstep(0.78f, 0.96f, maxR0)) : 0.0f;
    float4 c0     = (w0 > 0.01f)
        ? g_WorldGiClip0.SampleLevel(g_SmpLinearWrap, frac(worldPos / (vSize0 * float3(64.0f, 32.0f, 64.0f))), 0.0f)
        : float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (w0 >= 0.99f)
        return c0;

    float3 vSize1 = float3(vWgiClip1Origin.w, vWgiClip1Extra.x, vWgiClip1Origin.w);
    float3 half1  = float3(32.0f, 16.0f, 32.0f) * vSize1;
    float3 rel1   = abs(worldPos - vWgiClip1Origin.xyz) / half1;
    float  maxR1  = max(rel1.x, max(rel1.y, rel1.z));
    float  w1     = (maxR1 < 0.96f) ? (1.0f - smoothstep(0.78f, 0.96f, maxR1)) : 0.0f;
    float4 c1     = (w1 > 0.01f)
        ? g_WorldGiClip1.SampleLevel(g_SmpLinearWrap, frac(worldPos / (vSize1 * float3(64.0f, 32.0f, 64.0f))), 0.0f)
        : float4(0.0f, 0.0f, 0.0f, 0.0f);
    return lerp(c1 * w1, c0, w0);
}

// How much open sky a mirrored ray really sees past the screen edge (1 = open). The clipmap remembers trees and
// buildings for a few seconds after they leave the view, so they keep blocking the sky instead of the ground
// flashing bright. The first metres above the surface are skipped, the ground and grass fill those voxels.
float TraceSkyVisibility(float3 originWorld, float3 worldRefl)
{
    if (vWgiClip0Extra.y < 0.5f || worldRefl.y < 0.02f)
        return 1.0f;

    float3 half0 = float3(32.0f * vWgiClip0Origin.w, 16.0f * vWgiClip0Extra.x, 32.0f * vWgiClip0Origin.w);
    float start = 1.2f / worldRefl.y;
    if (start > 50.0f)
        return 1.0f;
    float ratio = pow(60.0f / start, 1.0f / 9.0f);
    float dist = start;
    float vis = 1.0f;
    [loop]
    for (int s = 0; s < 10; ++s)
    {
        float3 p = originWorld + worldRefl * dist;
        float3 rel0 = abs(p - vWgiClip0Origin.xyz) / half0;
        float coarse = smoothstep(0.70f, 0.90f, max(rel0.x, max(rel0.y, rel0.z)));
        float clearFrom = lerp(1.0f, 2.6f, coarse);
        float clear = smoothstep(clearFrom, clearFrom * 1.6f, worldRefl.y * dist);
        if (clear > 0.0f)
        {
            float occ = smoothstep(0.03f, 0.30f, SampleWgiClipmap(p).a);
            vis *= 1.0f - occ * clear * 0.65f;
            if (vis < 0.05f)
                return 0.0f;
        }
        dist *= ratio;
    }
    return vis;
}

hfloat4 TraceWorldGiSpecular(float3 originWorld, float3 worldRefl)
{
    static const float kSpecDists[4] = { 1.15f, 2.85f, 6.50f, 14.0f };
    hfloat3 accumRad = hfloat3(0.0, 0.0, 0.0);
    hfloat trans = hfloat(1.0);
    [unroll]
    for (int s = 0; s < 4; ++s)
    {
        hfloat4 vox = hfloat4(clamp(SampleWgiClipmap(originWorld + worldRefl * kSpecDists[s]), 0.0f, 16.0f));
        hfloat occ = saturate(vox.a * hfloat(0.78));
        accumRad += trans * vox.rgb * (hfloat(0.35) + hfloat(0.65) * occ);
        trans *= (hfloat(1.0) - occ * hfloat(0.85));
        if (trans < hfloat(0.05))
            break;
    }
    return hfloat4(clamp(accumRad * hfloat(0.42), hfloat(0.0), hfloat(2.5)), saturate(trans));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 dims = uint2(vScreenParams.xy);
    if (any(id.xy >= dims))
        return;

#ifdef USE_DX12_BINDLESS
    Texture2D<float2>   g_HiZ           = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    Texture2D<float4>   g_Position      = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];
    Texture2D<float4>   g_Diffuse       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    Texture2D<float4>   g_SceneColor    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    Texture3D<float4>   g_STBN          = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    Texture2D<float4>   g_MotionVectors = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    RWTexture2D<float4> g_SsrRaw        = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(11)];
    RWTexture2D<float4> g_SsrMeta       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(12)];
    SamplerState        g_SmpPoint      = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(13)];
#endif

#ifdef USE_MSAA
    float4 gpos = g_Position.Load(int2(id.xy), 0);
    float4 gcol = g_Diffuse.Load(int2(id.xy), 0);
    float hudMask = g_MotionVectors.Load(int2(id.xy), 0).b;
#else
    float4 gpos = g_Position.Load(int3(id.xy, 0));
    float4 gcol = g_Diffuse.Load(int3(id.xy, 0));
    float hudMask = g_MotionVectors.Load(int3(id.xy, 0)).b;
#endif
    hfloat gloss = hfloat(saturate(gcol.a));

    float viewZ = gpos.z;
    if (viewZ <= 0.001f || viewZ >= vSsrFog.z || isnan(viewZ) || isinf(viewZ))
    {
        g_SsrRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_SsrMeta[id.xy] = float4(0.0f, 1.0f, 0.0f, 0.0f);
        return;
    }

    hfloat puddleMask = hfloat(0.0);
    hfloat puddleDepth = hfloat(0.0);
    bool isHud = IsAtmosHudTag(hudMask);
    bool isPuddle = false;

    float mtl = UnpackMtl(gpos.w);
    bool isFlora = IsFloraMtl(mtl) || IsAtmosFloraTag(hudMask);
    // Terrain sentinel covers Atmos 2.69 terrain (mtl 1.2903 / 1.3333) AND standalone SSS24 terrain (velocity.b = -0.3)
    bool isTerrain = (abs(mtl - 1.311828f) <= 0.030f) || IsSsfxTerrainTag(hudMask);
    bool isAtmosPbrTerrain = (abs(mtl * (31.0f / 1.333333f) - 30.0f) < 0.25f);
    bool isAtmosCloth = (!isTerrain && !isFlora && IsAtmosPbrWorldOrHud(mtl, isHud) && AtmosPbrCloth(gcol));
    if (isAtmosCloth)
    {
        g_SsrRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_SsrMeta[id.xy] = float4(0.0f, 1.0f, 0.0f, 0.0f);
        return;
    }

    hfloat roughness = clamp(hfloat(1.0) - saturate(gloss * hfloat(1.05)), hfloat(0.02), hfloat(0.98));

    // Decode shader-pack (Atmos 2.69 / SSS 24) terrain puddles accurately and skip SSR on non-puddle
    // wet terrain so bumpy mud/gravel roads never get noisy grazing sky sheen.
    bool needExtTerrainCheck = (!isHud && isTerrain);
    bool maybeExtNonTerrainPuddle = (!isHud && !isTerrain && !isFlora && gloss > hfloat(0.72));

    if (!needExtTerrainCheck && !maybeExtNonTerrainPuddle && (roughness > hfloat(vSsrConfig.y) || gloss < hfloat(0.16)))
    {
        g_SsrRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_SsrMeta[id.xy] = float4(0.0f, float(roughness), 0.0f, 0.0f);
        return;
    }

    float2 uv = (float2(id.xy) + 0.5f) * vScreenParams.zw;
    float3 viewPos = ReconstructViewPos(uv, viewZ);
    float3 viewN = UnpackGBufNormal(gpos.xy);
    if (needExtTerrainCheck)
    {
        hfloat extPuddle = hfloat(0.0);
        if (isAtmosPbrTerrain)
        {
            // Atmos 2.69 PBR terrain packs exact puddle mask into the LSBs of G-Buffer normal.x (strictly FP32!)
            uint a = f32tof16(gpos.x) & 0x7FFFu;
            uint span = (uint)clamp(13 - (int)(a >> 10), 1, 4);
            uint mBits = (1u << span) - 1u;
            extPuddle = hfloat((float)(a & mBits) / (float)mBits);
        }
        else
        {
            // Atmos 2.69 pseudo-PBR & SSS24 terrain encode standing puddles in gloss [0.52 .. 0.80]
            // with normals flattened upward (worldN.y > 0.90), separating them from damp bumpy dirt/mud.
            float3 worldN = normalize(mul(viewN, (float3x3)mInvView));
            extPuddle = smoothstep(hfloat(0.52), hfloat(0.78), gloss) * smoothstep(hfloat(0.90), hfloat(0.98), hfloat(worldN.y));
        }

        if (extPuddle <= hfloat(0.04))
        {
            g_SsrRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            g_SsrMeta[id.xy] = float4(0.0f, float(roughness), 0.0f, 0.0f);
            return;
        }

        puddleMask = extPuddle;
        puddleDepth = extPuddle;
        isPuddle = true;
        roughness = lerp(roughness, hfloat(0.015), smoothstep(hfloat(0.04), hfloat(0.35), puddleMask));
    }
    else if (maybeExtNonTerrainPuddle)
    {
        // Flat standing water on non-terrain surfaces (asphalt/concrete)
        float3 worldN = normalize(mul(viewN, (float3x3)mInvView));
        hfloat extPuddle = smoothstep(hfloat(0.76), hfloat(0.90), gloss) * smoothstep(hfloat(0.94), hfloat(0.99), hfloat(worldN.y));
        if (extPuddle > hfloat(0.04))
        {
            puddleMask = extPuddle;
            puddleDepth = extPuddle;
            isPuddle = true;
            roughness = lerp(roughness, hfloat(0.015), smoothstep(hfloat(0.04), hfloat(0.35), puddleMask));
        }
    }
    float hs = isHud ? max(vSsrExtra.w, 0.15f) : 1.0f;
    float3 viewPosTrue = float3(viewPos.xy * hs, viewPos.z);
    float3 viewDir = normalize(viewPosTrue);
    float3 toCam = -viewDir;

    hfloat nDotV = hfloat(saturate(dot(viewN, toCam)));

    float fogT = saturate((length(viewPos) - vSsrFog.x) * vSsrFog.y);
    hfloat fogFade = hfloat((1.0f - fogT) * (1.0f - fogT));
    hfloat distFade = hfloat(1.0f - smoothstep(vSsrFog.z * 0.72f, vSsrFog.z, viewZ));

    hfloat waterFresnel = FresnelDielectric(nDotV, hfloat(1.333));
    hfloat reflectWeight = hfloat(0.0);
    hfloat steepSceneFloor = hfloat(0.0);
    hfloat puddleSkyFloor = hfloat(0.0);

    if (isPuddle)
    {
        // Depth-graded physical water optics (IOR 1.333):
        //  - Steep lookdown: translucent water so mud/dirt/stones show underneath (no flooded mirror sheet)
        //  - Shallow grazing angles: crisp mirror reflection driven by physical dielectric Fresnel
        steepSceneFloor = lerp(hfloat(0.02), hfloat(0.07), puddleDepth);
        puddleSkyFloor  = lerp(hfloat(0.015), hfloat(0.055), puddleDepth);
        hfloat puddleFresnel = max(waterFresnel, steepSceneFloor);
        hfloat depthWeight = lerp(hfloat(0.35), hfloat(1.0), puddleDepth);
        reflectWeight = clamp(puddleMask * depthWeight * puddleFresnel * hfloat(vSsrParams.x), hfloat(0.0), hfloat(0.94)) * fogFade * distFade;
    }
    else
    {
        // Real grazing-angle Fresnel on genuinely smooth/wet roofs, metal, concrete, and asphalt
        // (attenuate rough bumpy surfaces so rough mud/gravel/plaster never get noisy grazing sky static)
        hfloat f1 = hfloat(1.0) - nDotV;
        hfloat f2 = f1 * f1;
        hfloat schlick = lerp(hfloat(0.03), hfloat(1.0), (f2 * f2) * f1);
        hfloat wetFresnel = lerp(schlick, waterFresnel, saturate(hfloat(vSsrEnv.w) * hfloat(0.5) + hfloat(0.35)));
        hfloat worldSmoothGate = smoothstep(hfloat(0.24), hfloat(0.55), gloss) * smoothstep(hfloat(0.62), hfloat(0.18), roughness);
        hfloat reflGloss = gloss * wetFresnel * (isFlora ? hfloat(0.16) : hfloat(1.0));
        hfloat worldMask = clamp(reflGloss * worldSmoothGate * hfloat(vSsrParams.x) * hfloat(1.05), hfloat(0.0), hfloat(0.84));
        hfloat wpnCap = hfloat(vSsrParams.w) + hfloat(vSsrEnv.w) * hfloat(0.12);
        hfloat wpnSmoothMask = smoothstep(hfloat(0.50), hfloat(0.20), roughness) * smoothstep(hfloat(0.32), hfloat(0.55), gloss);
        hfloat wpnMask = clamp(gloss * schlick * hfloat(vSsrParams.z) * wpnSmoothMask, hfloat(0.0), wpnCap);

        reflectWeight = (isHud ? wpnMask : worldMask) * fogFade * distFade;
        reflectWeight *= smoothstep(hfloat(vSsrConfig.y), max(hfloat(vSsrConfig.y) - hfloat(0.14), hfloat(0.05)), roughness);
    }

    hfloat minReflectWeight = isPuddle ? hfloat(0.012) : hfloat(0.025);
    if (reflectWeight < minReflectWeight)
    {
        g_SsrRaw[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_SsrMeta[id.xy] = float4(0.0f, float(roughness), 0.0f, 0.0f);
        return;
    }

    // Pure zero-jitter mirror ray for standing-water puddles & HUD; GGX VNDF for rough wet/metallic surfaces
    float4 noise = (isHud || isPuddle) ? SampleSTBN(g_STBN, id.xy, 0u) : SampleSTBN(g_STBN, id.xy, uint(vGtaoExtra.w));
    float3 reflDir;
    if (isHud || isPuddle)
    {
        reflDir = reflect(viewDir, viewN);
    }
    else
    {
        float3 T, B;
        BuildBasis(viewN, T, B);
        float3 Ve = float3(dot(toCam, T), dot(toCam, B), max(dot(toCam, viewN), 0.02f));
        float ggxAlpha = clamp(float(roughness) * float(roughness) * 0.55f, 0.001f, 0.42f);
        float3 Hlocal = SampleGGXVNDF(Ve, ggxAlpha, noise.xy);
        float3 Hview = normalize(T * Hlocal.x + B * Hlocal.y + viewN * Hlocal.z);
        reflDir = reflect(viewDir, Hview);

        if (dot(reflDir, viewN) < 0.02f)
            reflDir = reflect(viewDir, viewN);
    }

    float3 worldPos = mul(float4(viewPos, 1.0f), mInvView).xyz;
    float3 worldN = normalize(mul(float4(viewN, 0.0f), mInvView).xyz);
    hfloat hemiVis = hfloat(UnpackGBufHemi(gpos.w));
    float3 worldRefl = normalize(mul(float4(reflDir, 0.0f), mInvView).xyz);

    hfloat3 fallbackSky = SampleSkyFallback(worldRefl, roughness, hemiVis, isPuddle);
    hfloat skyFallbackWeight = isPuddle
        ? (smoothstep(hfloat(0.04), hfloat(0.35), hemiVis) * smoothstep(hfloat(-0.06), hfloat(0.16), hfloat(worldRefl.y)))
        : (smoothstep(hfloat(0.06), hfloat(0.50), hemiVis) * smoothstep(hfloat(-0.02), hfloat(0.36), hfloat(worldRefl.y)));

    // Gentle shadow-sky grounding on sunlit days (keeps blue sky & clouds vivid while avoiding bright white
    // puddles inside deep building shadows; local object reflections are NEVER dimmed!)
    hfloat shadowSkyMod = hfloat(1.0);
    hfloat rainSkyMod = hfloat(1.0);
    if (isPuddle)
    {
#ifdef USE_MSAA
        float3 curSceneRaw = g_SceneColor.Load(int2(id.xy), 0).rgb;
#else
        float3 curSceneRaw = g_SceneColor.Load(int3(id.xy, 0)).rgb;
#endif
        hfloat3 curScene = hfloat3(min(max(curSceneRaw, 0.0f), 16.0f));
        hfloat sceneLum = dot(curScene, hfloat3(0.2126, 0.7152, 0.0722));
        hfloat sunOut = smoothstep(hfloat(0.05), hfloat(0.18), hfloat(vSsrExtra.x));
        hfloat litGround = smoothstep(hfloat(0.02), hfloat(0.16), sceneLum);
        shadowSkyMod = lerp(hfloat(1.0), lerp(hfloat(0.55), hfloat(1.0), litGround), sunOut);
        rainSkyMod = lerp(hfloat(1.0), hfloat(0.85), hfloat(saturate(vSsrEnv.w)));
        fallbackSky *= shadowSkyMod * rainSkyMod;
    }

    // World-Space Local Specular IBL for indoor/sheltered glossy non-puddle surfaces and weapons.
    // On open outdoor upward-facing wet roads (high hemiVis + worldN.y), dark roadside/ground voxels
    // must NOT overwrite sky reflections and darken asphalt below its diffuse color.
    if (!isPuddle && vWgiClip0Extra.y > 0.5f && viewZ < 32.0f && gloss > hfloat(0.30) && reflectWeight > hfloat(0.05))
    {
        hfloat outdoorRoadMask = isHud ? hfloat(0.0) : (smoothstep(hfloat(0.25), hfloat(0.60), hemiVis) * smoothstep(hfloat(0.70), hfloat(0.90), hfloat(worldN.y)));
        hfloat wgiApply = hfloat(1.0) - outdoorRoadMask;
        if (wgiApply > hfloat(0.01))
        {
            float3 wgiStart = isHud
                ? (float3(mInvView._41, mInvView._42, mInvView._43) + worldN * 0.30f)
                : (worldPos + worldN * 0.22f + worldRefl * 0.25f);
            hfloat4 localIbl = TraceWorldGiSpecular(wgiStart, worldRefl);
            hfloat localOcc = saturate(hfloat(1.0) - localIbl.a) * wgiApply;
            hfloat glossGate = smoothstep(hfloat(0.18), hfloat(0.48), gloss);
            hfloat iblLuma = dot(localIbl.rgb, hfloat3(0.2126, 0.7152, 0.0722));
            hfloat iblWeightGate = saturate(iblLuma * hfloat(4.5));
            hfloat skyTrans = lerp(hfloat(1.0), localIbl.a, wgiApply);
            fallbackSky = localIbl.rgb * (glossGate * wgiApply) + fallbackSky * skyTrans;
            skyFallbackWeight = max(skyFallbackWeight * skyTrans, localOcc * hfloat(0.55) * glossGate * iblWeightGate);
        }
    }

    // Puddles and open wet ground only, sheltered surfaces already use the clipmap above
    hfloat skyOpenMask = isHud ? hfloat(0.0) : (isPuddle ? hfloat(1.0)
        : smoothstep(hfloat(0.25), hfloat(0.60), hemiVis) * smoothstep(hfloat(0.70), hfloat(0.90), hfloat(worldN.y)));

    // Rays pointing strongly toward the camera cannot reliably hit on-screen surfaces
    hfloat cameraFade = smoothstep(hfloat(-0.72), hfloat(-0.15), hfloat(reflDir.z));
    if (cameraFade <= hfloat(0.01))
    {
        hfloat missWeight = reflectWeight * skyFallbackWeight;
        if (isPuddle)
        {
            hfloat skyRatio = max(waterFresnel, puddleSkyFloor) / max(max(waterFresnel, steepSceneFloor), hfloat(1e-4));
            missWeight *= skyRatio;
        }
        if (skyOpenMask > hfloat(0.01) && missWeight > hfloat(0.004))
            missWeight *= lerp(hfloat(1.0), hfloat(TraceSkyVisibility(worldPos, worldRefl)), skyOpenMask);
        g_SsrRaw[id.xy] = float4(float3(fallbackSky), 0.0f);
        g_SsrMeta[id.xy] = float4(float(missWeight), float(roughness), 0.0f, 0.0f);
        return;
    }

    // Initialize screen-space ray with PERSPECTIVE-EXACT (uv, 1/z) interpolation!
    // In perspective projection, screen UV and 1/viewZ are strictly linear along any 3D ray.
    float maxRayDist = isHud ? 12.0f : (isPuddle ? 120.0f : 90.0f);
    if (reflDir.z < -1e-4f)
    {
        float maxToNear = max((viewPos.z - 0.12f) / (-reflDir.z), 0.1f);
        maxRayDist = min(maxRayDist, maxToNear * 0.92f);
    }

    float normalBias = isHud ? 0.012f : (isPuddle ? (0.014f + viewZ * 0.0014f) : (0.03f + viewZ * 0.0025f));
    float3 rayOrigin = viewPos + viewN * normalBias;
    float3 rayEnd = rayOrigin + reflDir * maxRayDist;

    float3 startScr = ProjectViewPosToUV(rayOrigin);
    float3 endScr = ProjectViewPosToUV(rayEnd);
    float2 rayDeltaUV = endScr.xy - startScr.xy;

    // Clip screen ray to [0, 1] UV box so every step covers visible screen pixels
    float tMax = 1.0f;
    if (rayDeltaUV.x > 1e-5f)       tMax = min(tMax, (1.0f - startScr.x) / rayDeltaUV.x);
    else if (rayDeltaUV.x < -1e-5f) tMax = min(tMax, (0.0f - startScr.x) / rayDeltaUV.x);
    if (rayDeltaUV.y > 1e-5f)       tMax = min(tMax, (1.0f - startScr.y) / rayDeltaUV.y);
    else if (rayDeltaUV.y < -1e-5f) tMax = min(tMax, (0.0f - startScr.y) / rayDeltaUV.y);
    tMax = saturate(tMax);

    rayDeltaUV *= tMax;
    float startInvZ = 1.0f / max(rayOrigin.z, 0.05f);
    float endInvZ   = 1.0f / max(rayEnd.z, 0.05f);
    float deltaInvZ = (endInvZ - startInvZ) * tMax;

    uint baseSteps = uint(clamp(vSsrConfig.x, 12.0f, 48.0f));
    uint numSteps = isPuddle
        ? min(baseSteps + (baseSteps >> 1), 60u)
        : ((!isHud && (roughness > hfloat(0.30) || viewZ > 40.0f)) ? max(10u, baseSteps >> 1) : baseSteps);
    float invSteps = 1.0f / float(numSteps);
    float maxMip = clamp(vMisc.x - 1.0f, 0.0f, isPuddle ? 2.0f : 3.0f);

    bool hitFound = false;
    float2 hitUV = float2(0.0f, 0.0f);
    float hitZ = 0.0f;
    float hitT = 1.0f;
    float prevT = 0.0f;

    [loop]
    for (uint s = 0; s < numSteps; ++s)
    {
        float jitter = isPuddle ? (0.15f + noise.z * 0.55f) : (0.25f + noise.z * 0.75f);
        float tLin = (float(s) + jitter) * invSteps;
        // Quadratic near-field clustering captures crisp shoreline contact of grass/boots/fences + full distant trees/houses
        float t = lerp(tLin, tLin * tLin, isPuddle ? 0.55f : 0.50f);

        float2 curUV = startScr.xy + rayDeltaUV * t;
        float curInvZ = startInvZ + deltaInvZ * t;
        if (any(curUV < 0.001f) || any(curUV > 0.999f) || curInvZ <= 1e-5f)
            break;
        float curZ = 1.0f / curInvZ;
        if (curZ <= 0.1f)
            break;

        float stepPx = length(rayDeltaUV * vScreenParams.xy) * max(t - prevT, invSteps * 0.5f);
        float mip = (isPuddle && tLin < 0.45f) ? 0.0f
            : ((s > 3u) ? clamp(floor(log2(max(stepPx, 1.0f))) - 1.0f, 0.0f, maxMip) : 0.0f);

        float coarseZ = g_HiZ.SampleLevel(g_SmpPoint, curUV, mip).x;
        if (coarseZ < curZ)
        {
            float sampleZ = g_HiZ.SampleLevel(g_SmpPoint, curUV, 0.0f).x;
            uint2 samplePix = min(uint2(curUV * vScreenParams.xy), dims - 1u);
#ifdef USE_MSAA
            float sampleHud = g_MotionVectors.Load(int2(samplePix), 0).b;
#else
            float sampleHud = g_MotionVectors.Load(int3(samplePix, 0)).b;
#endif
            bool validOccluder = (sampleZ < HIZ_SKY_DEPTH - 1.0f) && !IsAtmosHudTag(sampleHud);
            float prevZ = 1.0f / max(startInvZ + deltaInvZ * prevT, 1e-5f);
            float stepZSpan = abs(curZ - prevZ);
            float thickness = (isPuddle ? 0.20f : 0.16f) + sampleZ * 0.045f + stepZSpan * 0.25f;
            float delta = curZ - sampleZ;

            if (validOccluder && delta > 0.002f && delta < thickness)
            {
                // 5-step perspective-exact binary search on Mip 0 eliminates banding completely
                float lo = prevT;
                float hi = t;
                [unroll]
                for (int b = 0; b < 5; ++b)
                {
                    float mid = 0.5f * (lo + hi);
                    float2 midUV = startScr.xy + rayDeltaUV * mid;
                    float midZRay = 1.0f / max(startInvZ + deltaInvZ * mid, 1e-5f);
                    float midZ = g_HiZ.SampleLevel(g_SmpPoint, midUV, 0.0f).x;
                    uint2 midPix = min(uint2(midUV * vScreenParams.xy), dims - 1u);
#ifdef USE_MSAA
                    float midHud = g_MotionVectors.Load(int2(midPix), 0).b;
#else
                    float midHud = g_MotionVectors.Load(int3(midPix, 0)).b;
#endif
                    if (midZ < midZRay && !IsAtmosHudTag(midHud))
                        hi = mid;
                    else
                        lo = mid;
                }

                float2 refUV = startScr.xy + rayDeltaUV * hi;
                float refZRay = 1.0f / max(startInvZ + deltaInvZ * hi, 1e-5f);
                float refZ = g_HiZ.SampleLevel(g_SmpPoint, refUV, 0.0f).x;
                uint2 refPix = min(uint2(refUV * vScreenParams.xy), dims - 1u);
#ifdef USE_MSAA
                float refHud = g_MotionVectors.Load(int2(refPix), 0).b;
#else
                float refHud = g_MotionVectors.Load(int3(refPix, 0)).b;
#endif
                if (refZ < HIZ_SKY_DEPTH - 1.0f && !IsAtmosHudTag(refHud) && abs(refZRay - refZ) < thickness * 1.4f)
                {
                    // World-Y plane guard on puddles and wet horizontal roads: reject impossible below-surface self-intersections
                    bool aboveWater = true;
                    if (isPuddle || (!isHud && worldN.y > 0.85f))
                    {
                        float3 hitView = ReconstructViewPos(refUV, refZ);
                        float hitWorldY = dot(float4(hitView, 1.0f), float4(mInvView._12, mInvView._22, mInvView._32, mInvView._42));
                        aboveWater = (hitWorldY >= worldPos.y - (isPuddle ? 0.04f : 0.08f));
                    }

                    if (aboveWater)
                    {
                        hitFound = true;
                        hitUV = refUV;
                        hitZ = refZ;
                        hitT = hi;
                        break;
                    }
                }
            }
        }
        prevT = t;
    }

    hfloat3 outColor = fallbackSky;
    hfloat hitConfidence = hfloat(0.0);
    float hitDist = 0.0f;
    hfloat skySeen = hfloat(0.0); // how surely the reflected sky itself is on screen
    hfloat3 hitColor = hfloat3(0.0, 0.0, 0.0);
    bool hitOnScreenSky = false;

    if (hitFound)
    {
        float3 hitSceneRaw = SampleSceneColorBilinear(hitUV, dims);
        hfloat3 hitScene = (!any(isnan(hitSceneRaw)) && !any(isinf(hitSceneRaw)))
            ? hfloat3(clamp(hitSceneRaw, 0.0f, 16.0f))
            : fallbackSky;
        float2 edge = min(hitUV, 1.0f - hitUV);
        hfloat edgeFade = hfloat(saturate(min(edge.x, edge.y) * 14.0f));
        hfloat rayFade = hfloat(1.0f - smoothstep(0.86f, 1.0f, hitT));
        hitConfidence = saturate(edgeFade * rayFade * cameraFade);

        hitColor = hitScene;
        outColor = lerp(fallbackSky, hitScene, hitConfidence);

        float3 hitViewPos = ReconstructViewPos(hitUV, hitZ);
        hitDist = length(hitViewPos - viewPos);
    }
    else if (isPuddle && reflDir.z > 0.04f && vSsrFog.w < 0.5f)
    {
        // Live on-screen sky & 3D volumetric cloud hit test: reflects the actual blue sky & drifting clouds!
        float3 skyProj = ProjectViewPosToUV(viewPos + reflDir * 4000.0f);
        if (all(skyProj.xy > 0.004f) && all(skyProj.xy < 0.996f))
        {
            float skyZ = g_HiZ.SampleLevel(g_SmpPoint, skyProj.xy, 0.0f).x;
            uint2 skyPix = min(uint2(skyProj.xy * vScreenParams.xy), dims - 1u);
#ifdef USE_MSAA
            float skyHud = g_MotionVectors.Load(int2(skyPix), 0).b;
#else
            float skyHud = g_MotionVectors.Load(int3(skyPix, 0)).b;
#endif
            if (skyZ >= HIZ_SKY_DEPTH * 0.5f && !IsAtmosHudTag(skyHud))
            {
                float3 liveSkyRaw = SampleSceneColorBilinear(skyProj.xy, dims);
                if (!any(isnan(liveSkyRaw)) && !any(isinf(liveSkyRaw)))
                {
                    hfloat3 liveSky = hfloat3(clamp(liveSkyRaw, 0.0f, 16.0f));
                    float2 skyEdge = min(skyProj.xy, 1.0f - skyProj.xy);
                    hfloat skyFade = hfloat(smoothstep(0.008f, 0.16f, skyEdge.x) * smoothstep(0.008f, 0.16f, skyEdge.y));
                    // Apply identical shadowSkyMod * rainSkyMod to liveSky and fallbackSky so pitch transitions are seamless
                    outColor = lerp(fallbackSky, liveSky * (shadowSkyMod * rainSkyMod), skyFade * hfloat(0.96));
                    hitOnScreenSky = true;
                    skySeen = skyFade;
                    hitDist = 50.0f;
                }
            }
        }
    }

    hfloat skyVisible = hfloat(1.0);
    if (skyOpenMask > hfloat(0.01) && hitConfidence < hfloat(0.98) && skySeen < hfloat(0.98) && skyFallbackWeight > hfloat(0.01))
    {
        skyVisible = lerp(hfloat(1.0), hfloat(TraceSkyVisibility(worldPos, worldRefl)), skyOpenMask * (hfloat(1.0) - skySeen));
        if (hitFound)
            outColor = lerp(fallbackSky, hitColor, hitConfidence / max(hitConfidence + (hfloat(1.0) - hitConfidence) * skyVisible, hfloat(1e-3)));
    }

    float3 outF = float3(outColor);
    if (any(isnan(outF)) || any(isinf(outF)))
        outColor = fallbackSky;

    if (isHud)
    {
        hfloat peak = max(outColor.r, max(outColor.g, outColor.b));
        outColor *= hfloat(1.0) / (hfloat(1.0) + peak * hfloat(0.45));
        outColor = min(outColor, hfloat3(1.5, 1.5, 1.5));
    }

    hfloat finalReflectWeight;
    if (isPuddle)
    {
        // Keep sky weight consistent across on-screen vs off-screen sky so pitching down never drops reflection alpha
        hfloat skyW = hitOnScreenSky ? max(skyFallbackWeight, smoothstep(hfloat(0.04), hfloat(0.35), hemiVis)) : skyFallbackWeight;
        hfloat skyRatio = max(waterFresnel, puddleSkyFloor) / max(max(waterFresnel, steepSceneFloor), hfloat(1e-4));
        finalReflectWeight = reflectWeight * lerp(skyW * skyRatio * skyVisible, hfloat(1.0), hitConfidence);
    }
    else
    {
        finalReflectWeight = reflectWeight * lerp(skyFallbackWeight * skyVisible, hfloat(1.0), hitConfidence);
    }

    g_SsrRaw[id.xy] = float4(float3(clamp(outColor, hfloat(0.0), hfloat(16.0))), hitZ);
    g_SsrMeta[id.xy] = float4(float(finalReflectWeight), float(roughness), float(hitConfidence), saturate(hitDist * 0.02f));
}
