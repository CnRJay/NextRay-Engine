#ifndef NATIVE_DIRECT_BRDF_HLSLI
#define NATIVE_DIRECT_BRDF_HLSLI

// ============================================================================
// Shared Direct Point/Spot BRDF Evaluator (DX12 R5 Clustered Deferred + ReSTIR DI)
//   - Atmos v2.69 / SSS24 mode: plight_local_att_d, linear color, Atmos PBR
//     metalness/cloth/flora decoding, energy-conserving GGX + diffuse.
//   - Classic / Enhanced Shaders mode: pow(saturate(1 - rsqr * invRangeSq), 2.2)
//     + GGX/gloss specular + Lambert diffuse.
// ============================================================================

#include "native_lighting_common.hlsli"

static const float NDB_PI = 3.14159265359f;

static const uint NDB_FLAG_ATMOS_PBR     = 1u; // Atmos v2.69 / SSS24 attenuation + PBR decoding
static const uint NDB_FLAG_LINEAR_LIGHT  = 2u; // Linearize sRGB light color (Enhanced Shaders / SSS / Atmos)
static const uint NDB_FLAG_STEREO_NORMAL = 4u; // Stereographic G-Buffer normal encoding

struct SDirectSurface
{
    float3 posView;      // View-space surface position
    float3 normalView;   // Unit view-space surface normal
    float3 viewDir;      // Unit view-space vector toward camera: normalize(-posView)
    float4 albedoGloss;  // Raw G-Buffer rt_Color (sRGB rgb + gloss in .a)
    float  mtl;          // Unpacked G-Buffer material ID
    float  mvB;          // G-Buffer motion vector .b tag (Atmos HUD / flora / SSS terrain)
};

struct SDirectMaterial
{
    float3 albedo;
    float3 f0;
    float  roughness;
    float  metalness;
    bool   isFlora;
    bool   isFloraPbr;
    bool   isCloth;
};

struct SDirectParams
{
    uint  flags;         // Bitmask of NDB_FLAG_*
    float specIntensity; // ssfx_lightsetup_1.x
    float specTintBlend; // ssfx_lightsetup_1.y
    float rainWetness;   // Current world wetness (0..1)
};

float3 NDB_UnpackGBufNormal(float2 enc, bool isStereo)
{
    if (isStereo)
    {
        float k = dot(enc, enc);
        float3 n = float3(2.0f * enc, k - 1.0f) / max(1.0f + k, 1e-6f);
        float lenSq = dot(n, n);
        return (lenSq > 1e-6f) ? (n * rsqrt(lenSq)) : float3(0.0f, 0.0f, -1.0f);
    }
    // Non-stereographic Anomaly/CoP gbuffer_stage.h normal decoding:
    float3 n;
    n.z = enc.x;
    n.x = 2.0f * abs(enc.y) - 1.0f;
    n.y = (enc.y < 0.0f ? -1.0f : 1.0f) * sqrt(abs(1.0f - n.x * n.x - n.z * n.z));
    float lenSq = dot(n, n);
    return (lenSq > 1e-6f) ? (n * rsqrt(lenSq)) : float3(0.0f, 0.0f, -1.0f);
}

float NDB_UnpackGBufMtl(float mtlHemi)
{
    uint packed = asuint(mtlHemi);
    uint packedMtl = ((packed >> 21u) & 15u) + (((packed & 0x80000000u) == 0u) ? 0u : 16u);
    return float(packedMtl) * (1.0f / 31.0f) * 1.333333333f;
}

bool NDB_IsHudTag(float mvB)
{
    return abs(abs(mvB) - 1.0f) <= 0.05f;
}

bool NDB_IsFloraMtl(float mtl)
{
    // Supports vanilla Anomaly (0.4745 / 0.15), Enhanced Shaders, SSS, and Atmospherics v2.69
    // (slot 27 = 1.161290 legacy/pseudo-PBR flora AND slot 28 = 1.204301 ATMOS_FLORA_MS_PBR).
    return (abs(mtl - 0.47451f) <= 0.055f) || (abs(mtl - 0.15f) <= 0.045f) || (abs(mtl - 1.182796f) <= 0.032f);
}

bool NDB_IsAtmosFloraTag(float mvB)
{
    return (mvB <= -0.45f && mvB >= -0.58f);
}

bool NDB_IsAtmosFloraPbr(float mtl)
{
    return abs(mtl * (31.0f / 1.333333f) - 28.0f) < 0.25f;
}

bool NDB_IsTerrain(float mtl, float mvB)
{
    // SSS24 writes -0.3 in velocity.b; Atmos 2.69 uses MAT_TERRAIN_SENTINEL (1.311828); SSS uses 0.95
    return (mvB <= -0.25f && mvB >= -0.35f) || (abs(mtl - 1.311828f) <= 0.030f) || (abs(mtl - 0.95f) <= 0.04f);
}

bool NDB_IsAtmosWorldPbr(float mtl)
{
    // Atmos 2.69 encodes true PBR in slot 29 (1.247312) for world surfaces
    return abs(mtl * (31.0f / 1.333333f) - 29.0f) < 0.25f;
}

uint NDB_AtmosPbrCode(float4 gcol)
{
    uint3 k = (uint3)round(saturate(gcol.rgb) * 255.0f);
    return (k.r & 3u) | ((k.g & 3u) << 2u) | ((k.b & 3u) << 4u);
}

bool NDB_AtmosPbrCloth(float4 gcol)
{
    return NDB_AtmosPbrCode(gcol) == 31u;
}

float NDB_AtmosPbrMetal(float4 gcol)
{
    uint c = NDB_AtmosPbrCode(gcol);
    return ((c & 32u) || c == 31u) ? 0.0f : (float)c / 30.0f;
}

SDirectMaterial NDB_DecodeSurfaceMaterial(SDirectSurface surf, SDirectParams params)
{
    SDirectMaterial mat;
    const bool atmosMode = (params.flags & NDB_FLAG_ATMOS_PBR) != 0u;
    const bool linearLight = atmosMode || ((params.flags & NDB_FLAG_LINEAR_LIGHT) != 0u);
    const float gloss = saturate(surf.albedoGloss.a);
    const float3 albedoLin = linearLight
        ? pow(saturate(surf.albedoGloss.rgb), 2.2f)
        : saturate(surf.albedoGloss.rgb);

    mat.albedo = albedoLin;
    mat.f0 = float3(0.04f, 0.04f, 0.04f);
    mat.roughness = 0.7f;
    mat.metalness = 0.0f;
    mat.isFlora = false;
    mat.isFloraPbr = false;
    mat.isCloth = false;

    if (atmosMode)
    {
        const bool isTerrain = NDB_IsTerrain(surf.mtl, surf.mvB);
        const bool isFlora = (!isTerrain) && (NDB_IsFloraMtl(surf.mtl) || NDB_IsAtmosFloraTag(surf.mvB));
        const bool isFloraPbr = isFlora && NDB_IsAtmosFloraPbr(surf.mtl);
        const bool isWorldPbr = (!isTerrain) && (!isFlora) && NDB_IsAtmosWorldPbr(surf.mtl);

        mat.isFlora = isFlora;
        mat.isFloraPbr = isFloraPbr;

        if (isWorldPbr)
        {
            mat.isCloth = NDB_AtmosPbrCloth(surf.albedoGloss);
            mat.metalness = mat.isCloth ? 0.0f : NDB_AtmosPbrMetal(surf.albedoGloss);
            mat.roughness = clamp(1.0f - gloss, 0.04f, 1.0f);
            mat.f0 = mat.isCloth
                ? lerp(float3(0.04f, 0.04f, 0.04f), albedoLin * 0.5f, 0.65f)
                : lerp(float3(0.04f, 0.04f, 0.04f), albedoLin, mat.metalness);
        }
        else if (isTerrain)
        {
            float rough = clamp(lerp(0.92f, 0.22f, gloss), 0.08f, 0.98f);
            float puddle = saturate(params.rainWetness) * smoothstep(0.55f, 0.90f, gloss);
            mat.roughness = lerp(rough, min(rough, 0.14f), puddle);
            mat.f0 = float3(0.04f, 0.04f, 0.04f);
        }
        else if (isFlora)
        {
            float gEff = isFloraPbr ? gloss : (gloss * 0.35f);
            mat.roughness = clamp(lerp(0.88f, 0.35f, gEff), 0.28f, 0.96f);
            mat.f0 = float3(0.03f, 0.03f, 0.03f);
        }
        else
        {
            // Atmos pseudo-PBR world slots (Oren -> Blinn -> Phong -> Metal)
            float t = clamp((surf.mtl - 0.086022f) / 1.032258f, 0.0f, 1.0f) * 4.0f;
            float rLo = (t < 1.0f) ? lerp(0.95f, 0.80f, t)
                      : (t < 2.0f) ? lerp(0.80f, 0.675f, t - 1.0f)
                      : (t < 3.0f) ? lerp(0.675f, 0.725f, t - 2.0f)
                                   : lerp(0.725f, 0.95f, t - 3.0f);
            float rHi = (t < 1.0f) ? lerp(0.50f, 0.225f, t)
                      : (t < 2.0f) ? lerp(0.225f, 0.20f, t - 1.0f)
                      : (t < 3.0f) ? lerp(0.20f, 0.18f, t - 2.0f)
                                   : lerp(0.18f, 0.50f, t - 3.0f);
            float rFloor = (t < 1.0f) ? lerp(0.475f, 0.25f, t)
                         : (t < 2.0f) ? lerp(0.25f, 0.225f, t - 1.0f)
                         : (t < 3.0f) ? lerp(0.225f, 0.205f, t - 2.0f)
                                      : lerp(0.205f, 0.475f, t - 3.0f);
            float rough = max(lerp(rLo, rHi, gloss), rFloor);
            float wet = saturate(params.rainWetness) * smoothstep(0.315f, 0.60f, gloss);
            rough = clamp(lerp(rough, min(rough, 0.24f), wet), 0.04f, 1.0f);

            float lum = dot(surf.albedoGloss.rgb, float3(0.2126f, 0.7152f, 0.0722f));
            float metal = saturate(min(t - 2.0f, 4.0f - t)) * smoothstep(0.06f, 0.22f, lum);
            float f0Base = (t < 1.0f) ? lerp(0.02f, 0.04f, t) : 0.04f;

            // Smooth glass override at very high gloss
            float glass = smoothstep(0.95f, 1.0f, gloss);
            mat.metalness = lerp(metal, 0.0f, glass);
            mat.roughness = lerp(rough, 0.04f, glass);
            mat.f0 = lerp(lerp(float3(f0Base, f0Base, f0Base), albedoLin, metal), float3(0.04f, 0.04f, 0.04f), glass);
        }
    }
    else
    {
        // Classic / Enhanced Shaders pseudo-PBR
        mat.isFlora = NDB_IsFloraMtl(surf.mtl);
        if (!mat.isFlora && surf.mtl > 0.751f)
            mat.metalness = smoothstep(0.15f, 0.65f, gloss);
        mat.roughness = clamp(lerp(0.92f, 0.14f, sqrt(gloss)), 0.08f, 0.98f);
        mat.f0 = mat.isFlora
            ? float3(0.03f, 0.03f, 0.03f)
            : lerp(float3(0.04f, 0.04f, 0.04f), albedoLin, mat.metalness);
    }

    return mat;
}

float NDB_EvalPointSpotAttenuation(
    SNativeClusterLight L,
    float3 surfPosView,
    bool atmosMode,
    out float3 outLDir)
{
    float3 toLight = L.posRange.xyz - surfPosView;
    float distSq = dot(toLight, toLight);

    // Matches CRenderTarget::accum_point / accum_spot L_R = range * 0.95f
    float lRange = max(L.posRange.w * 0.95f, 0.05f);
    float rangeSq = lRange * lRange;
    if (distSq >= rangeSq)
    {
        outLDir = float3(0.0f, 1.0f, 0.0f);
        return 0.0f;
    }

    float invRangeSq = 1.0f / rangeSq;
    float att;
    if (atmosMode)
    {
        // Matches Atmos v2.69 plight_local_att_d
        float rsqr = max(distSq, 0.0025f);
        float r2 = rsqr * invRangeSq;
        float w = saturate(1.0f - r2 * r2);
        w *= w;
        att = w / (1.0f + r2 * 4.0f);
    }
    else
    {
        // Matches Classic / Enhanced Shaders plight_local
        float rsqr = max(distSq, 0.1f);
        float attLin = saturate(1.0f - rsqr * invRangeSq);
        att = pow(attLin, 2.2f);
    }

    if (att <= 1e-5f)
    {
        outLDir = float3(0.0f, 1.0f, 0.0f);
        return 0.0f;
    }

    outLDir = toLight * rsqrt(max(distSq, 1e-6f));

    // Spot cone falloff matching accum_spot: smoothstep(outerCos, innerCos, cosAngle)
    if (L.colorType.w > 0.5f)
    {
        float cosAngle = dot(-outLDir, L.dirCone.xyz);
        if (cosAngle <= L.dirCone.w)
            return 0.0f;
        float t = saturate((cosAngle - L.dirCone.w) * L.spotExtra.x);
        att *= t * t * (3.0f - 2.0f * t);
    }

    return att;
}

float3 EvalDirectPointSpotBRDF(
    SNativeClusterLight L,
    SDirectSurface surf,
    SDirectMaterial mat,
    SDirectParams params)
{
    const bool atmosMode = (params.flags & NDB_FLAG_ATMOS_PBR) != 0u;
    const bool linearLight = atmosMode || ((params.flags & NDB_FLAG_LINEAR_LIGHT) != 0u);

    float3 lDir;
    float att = NDB_EvalPointSpotAttenuation(L, surf.posView, atmosMode, lDir);
    if (att <= 0.0f)
        return float3(0.0f, 0.0f, 0.0f);

    float rawNdotL = dot(surf.normalView, lDir);
    if (!mat.isFlora && rawNdotL <= 0.0f)
        return float3(0.0f, 0.0f, 0.0f);

    float3 rawCol = max(L.colorType.rgb, 0.0f);
    float3 lightCol = linearLight ? pow(rawCol, 2.2f) : rawCol;

    float3 N = surf.normalView;
    float3 V = surf.viewDir;
    float NdotV = max(1e-4f, saturate(abs(dot(N, V))));

    // Specular intensity & tint from ssfx_lightsetup_1 (matches Atmos / SSS24)
    float lsScale = (params.specIntensity > 1e-4f) ? params.specIntensity : 1.0f;
    float3 specScaleRgb = float3(lsScale, lsScale, lsScale) * L.spotExtra.z;
    if (atmosMode && params.specTintBlend > 1e-3f)
    {
        float maxC = max(lightCol.r, max(lightCol.g, lightCol.b));
        float3 lNorm = lightCol / max(maxC, 1e-3f);
        float luma = max(dot(lNorm, float3(0.2126f, 0.7152f, 0.0722f)), 1e-3f);
        specScaleRgb *= lerp(float3(1.0f, 1.0f, 1.0f), lNorm / luma, saturate(params.specTintBlend));
    }

    if (mat.isFlora)
    {
        // Two-sided foliage wrap + subtle transmission + front-facing soft specular
        float frontDiff = mat.isFloraPbr ? max(rawNdotL, 0.0f) : max(rawNdotL * 0.65f + 0.35f, 0.0f);
        float backTrans = max(-rawNdotL, 0.0f) * (mat.isFloraPbr ? 0.35f : 0.25f);
        float3 diffTerm = mat.albedo * (frontDiff + backTrans);

        float3 specTerm = float3(0.0f, 0.0f, 0.0f);
        if (rawNdotL > 0.0f)
        {
            float3 hVec = V + lDir;
            float hLenSq = dot(hVec, hVec);
            float3 H = (hLenSq > 1e-8f) ? (hVec * rsqrt(hLenSq)) : N;
            float NdotH = saturate(dot(N, H));
            float VdotH = saturate(dot(V, H));
            float a = mat.roughness * mat.roughness;
            float a2 = max(a * a, 1e-4f);
            float denom = (NdotH * a2 - NdotH) * NdotH + 1.0f;
            float D = a2 / max(NDB_PI * denom * denom, 1e-7f);
            float vL = rawNdotL * sqrt(a2 + (1.0f - a2) * NdotV * NdotV);
            float vV = NdotV * sqrt(a2 + (1.0f - a2) * rawNdotL * rawNdotL);
            float Vis = 0.5f / max(vL + vV, 1e-5f);
            float omv = 1.0f - VdotH;
            float omv5 = (omv * omv) * (omv * omv) * omv;
            float3 F = mat.f0 + max(0.35f - mat.f0, 0.0f) * omv5;
            specTerm = (D * Vis) * F * specScaleRgb * (NDB_PI * rawNdotL);
        }

        return lightCol * att * (diffTerm + specTerm);
    }

    float NdotL = saturate(rawNdotL);
    float3 hVec = V + lDir;
    float hLenSq = dot(hVec, hVec);
    float3 H = (hLenSq > 1e-8f) ? (hVec * rsqrt(hLenSq)) : N;
    float NdotH = saturate(dot(N, H));
    float VdotH = saturate(dot(V, H));

    float3 diff;
    float3 spec;
    if (mat.isCloth)
    {
        // Charlie-style velvet sheen + energy-conserving diffuse (matches Atmos cloth)
        float alpha = max(mat.roughness * mat.roughness, 0.06f);
        float invA = 1.0f / alpha;
        float sin2H = saturate(1.0f - NdotH * NdotH);
        float D = (2.0f + invA) * pow(max(sin2H, 1e-4f), invA * 0.5f) / (2.0f * NDB_PI);
        float Vis = 1.0f / max(4.0f * (NdotL + NdotV - NdotL * NdotV), 0.1f);
        spec = mat.f0 * (D * Vis) * specScaleRgb;
        float sheenMax = max(mat.f0.r, max(mat.f0.g, mat.f0.b));
        diff = mat.albedo * ((1.0f - saturate(sheenMax * 0.35f)) / NDB_PI);
    }
    else
    {
        // Energy-conserving GGX + Smith-Correlated Visibility + Schlick Fresnel + Lambert
        float a = mat.roughness * mat.roughness;
        float a2 = max(a * a, 1e-5f);
        float denom = (NdotH * a2 - NdotH) * NdotH + 1.0f;
        float D = a2 / max(NDB_PI * denom * denom, 1e-7f);
        float vL = NdotL * sqrt(a2 + (1.0f - a2) * NdotV * NdotV);
        float vV = NdotV * sqrt(a2 + (1.0f - a2) * NdotL * NdotL);
        float Vis = 0.5f / max(vL + vV, 1e-5f);

        float f90 = saturate(1.0f - mat.roughness * 0.65f);
        float omv = 1.0f - VdotH;
        float omv5 = (omv * omv) * (omv * omv) * omv;
        float3 F = mat.f0 + max(f90 - mat.f0, 0.0f) * omv5;

        float horizon = saturate(NdotV * 2.0f);
        spec = (D * Vis) * F * specScaleRgb * (horizon * horizon);

        float3 kD = saturate(1.0f - F) * (1.0f - mat.metalness);
        diff = kD * (mat.albedo * (1.0f / NDB_PI));
    }

    return lightCol * (att * NDB_PI * NdotL) * (diff + spec);
}

// Convenience overload for single-light callers (e.g., Wave 3.1b ReSTIR DI)
float3 EvalDirectPointSpotBRDF(
    SNativeClusterLight L,
    SDirectSurface surf,
    SDirectParams params)
{
    SDirectMaterial mat = NDB_DecodeSurfaceMaterial(surf, params);
    return EvalDirectPointSpotBRDF(L, surf, mat, params);
}

// World-space evaluator for DXR world-space lights (SDxrWorldLightGPU):
// Shares 100% identical Atmos v2.69 / Classic attenuation, spot cone smoothstep,
// GGX, Charlie cloth sheen, and flora transmission with Clustered Deferred.
float3 NDB_EvalWorldPointSpotBRDF(
    float4 lightPosRange,
    float4 lightColorType,
    float4 lightDirCone,
    float  invConeDelta,
    float  specScale,
    float3 worldPos,
    float3 worldNormal,
    float3 worldViewDir,
    SDirectMaterial mat,
    SDirectParams params)
{
    SNativeClusterLight wl;
    wl.posRange  = lightPosRange;
    wl.colorType = lightColorType;
    wl.dirCone   = lightDirCone;
    wl.spotExtra = float4(invConeDelta, 0.0f, specScale, 0.0f);

    SDirectSurface ws;
    ws.posView     = worldPos;
    ws.normalView  = worldNormal;
    ws.viewDir     = worldViewDir;
    ws.albedoGloss = float4(0.0f, 0.0f, 0.0f, 0.0f);
    ws.mtl         = 0.0f;
    ws.mvB         = 0.0f;

    return EvalDirectPointSpotBRDF(wl, ws, mat, params);
}

#endif // NATIVE_DIRECT_BRDF_HLSLI
