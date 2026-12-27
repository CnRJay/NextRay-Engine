#ifndef FLUID_FIRE_COMMON_HLSLI
#define FLUID_FIRE_COMMON_HLSLI

// ============================================================================
// Real-Time 3D Eulerian GPU Fluid Fire Simulation — Shared Constants & Math
// Matches C++ SFluidFireCB 1:1 across DX11 (R4) and DX12 (R5 SM 5.0 + SM 6.6 Bindless).
// ============================================================================

#ifndef NATIVE_BINDLESS_CB_DEFINED
#define NATIVE_BINDLESS_CB_DEFINED
#ifdef USE_DX12_BINDLESS
#define NATIVE_CB_FRAME register(b1)
#define NATIVE_CB_PASS  register(b2)
cbuffer NativeBindlessIndices : register(b0)
{
    uint4 g_Bindless[4];
};
#define NATIVE_BINDLESS_IDX(i) (g_Bindless[uint(i) >> 2u][uint(i) & 3u])
#else
#define NATIVE_CB_FRAME register(b0)
#define NATIVE_CB_PASS  register(b1)
#endif
#endif

cbuffer FluidFireCB : NATIVE_CB_FRAME
{
    row_major float4x4 mInvViewProj;
    row_major float4x4 mViewProj;

    float4 vGridDim;       // xyz = (W, H, D), w = voxelSize (m)
    float4 vInvGridDim;    // xyz = (1/W, 1/H, 1/D), w = invVoxelSize (1/dx)
    float4 vBoxMin;        // xyz = world AABB min, w = emitterIntensity (0..1)
    float4 vBoxMax;        // xyz = world AABB max, w = emitterRadius (m)

    float4 vSimParams;     // x = dt_sim, y = timeGlobal, z = vorticityStrength, w = buoyancyScale
    float4 vCombustParams; // x = burnRate, y = heatRelease, z = radiativeCooling, w = convectiveCooling
    float4 vWindRain;      // xyz = localWindVec (m/s), w = rainDensity (0..1)
    float4 vPassParams;    // x = advectDir/rbParity/isFp16Target, y = isVelocity/sorOmega, z = emitterFlags, w = emitterSeed

    float4 vCameraPos;     // xyz = camera world pos, w = distanceFade (0..1)
    float4 vCameraDir;     // xyz = camera world dir, w = raymarchSteps
    float4 vScreenParams;  // x = W, y = H, z = 1/W, w = 1/H
    float4 vRenderParams;  // x = emissionScale, y = sootAbsorption, z = smokeScatter, w = frameIdxMod64

    float4 vAmbientSun;    // rgb = ambient + sun tint for smoke scattering, w = exposureClampMax
    float4 vDisturbPos;    // xyz = disturbance pos in grid UVW [0..1], w = disturbanceStrength
};

static const float FLUID_PI         = 3.14159265359f;
static const float FLUID_T_AMBIENT  = 300.0f;   // Ambient air temperature (K)
static const float FLUID_T_SCALE    = 1000.0f;  // Normalized temperature scale (1.0 -> +1000 K above ambient)

// Emitter flags packed into vPassParams.z
static const uint FLUID_FLAG_BARREL = 1u;

// NaN / Inf sanitization helpers so a single bad impulse can never poison a 3D grid
float SanitizeFinite1(float v, float fallback)
{
    return (isnan(v) || isinf(v)) ? fallback : v;
}

float4 SanitizeFinite4(float4 v, float4 fallback)
{
    return (any(isnan(v)) || any(isinf(v))) ? fallback : v;
}

// Fast, artifact-free 3D hash and smooth value noise (SM 5.0 / SM 6.6 compatible)
float FluidHash31(float3 p)
{
    p = frac(p * 0.1031f);
    p += dot(p, p.yzx + 33.33f);
    return frac((p.x + p.y) * p.z);
}

float FluidNoise3D(float3 x)
{
    float3 i = floor(x);
    float3 f = frac(x);
    f = f * f * (3.0f - 2.0f * f);

    float n000 = FluidHash31(i + float3(0.0f, 0.0f, 0.0f));
    float n100 = FluidHash31(i + float3(1.0f, 0.0f, 0.0f));
    float n010 = FluidHash31(i + float3(0.0f, 1.0f, 0.0f));
    float n110 = FluidHash31(i + float3(1.0f, 1.0f, 0.0f));
    float n001 = FluidHash31(i + float3(0.0f, 0.0f, 1.0f));
    float n101 = FluidHash31(i + float3(1.0f, 0.0f, 1.0f));
    float n011 = FluidHash31(i + float3(0.0f, 1.0f, 1.0f));
    float n111 = FluidHash31(i + float3(1.0f, 1.0f, 1.0f));

    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);

    float nxy0 = lerp(nx00, nx10, f.y);
    float nxy1 = lerp(nx01, nx11, f.y);

    return lerp(nxy0, nxy1, f.z);
}

float FluidFbm3D(float3 p)
{
    float v = 0.0f;
    float a = 0.55f;
    v += a * FluidNoise3D(p);
    p = p * 2.07f + float3(13.7f, 29.3f, 7.1f);
    a *= 0.5f;
    v += a * FluidNoise3D(p);
    p = p * 2.03f + float3(5.3f, 11.9f, 19.4f);
    a *= 0.5f;
    v += a * FluidNoise3D(p);
    return v / 0.9625f;
}

// Interleaved gradient noise (Jimenez 2014) for band-free raymarch jitter
float FluidIGN(uint2 pix, float frameIdx)
{
    float2 p = float2(pix) + float2(frameIdx * 5.588238f, frameIdx * 17.31f);
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

// Safe clamped integer load from 3D texture
float4 LoadClamped4(Texture3D<float4> tex, int3 coord, int3 dim)
{
    int3 c = clamp(coord, int3(0, 0, 0), dim - int3(1, 1, 1));
    return tex.Load(int4(c, 0));
}

float LoadClamped1(Texture3D<float> tex, int3 coord, int3 dim)
{
    int3 c = clamp(coord, int3(0, 0, 0), dim - int3(1, 1, 1));
    return tex.Load(int4(c, 0));
}

// Physical Planck Blackbody Radiation mapped to linear Rec.709 RGB.
// Evaluates spectral radiance B(lambda, T) at representative RGB wavelengths
// (650 nm red, 550 nm green, 450 nm blue) with smooth low-temperature rolloff
// below incandescent threshold (~650 K) so warm ambient air never glows.
float3 BlackbodyRadiation(float tempK)
{
    // Smooth visibility gate below dull-red incandescence (~650 K)
    float visGate = smoothstep(620.0f, 960.0f, tempK);
    if (visGate <= 1e-4f)
        return float3(0.0f, 0.0f, 0.0f);

    float T = clamp(tempK, 620.0f, 3800.0f);

    // c2 = h*c / k_B = 1.43877688e-2 m*K
    // Evaluated at lambda = (650, 550, 450) nm -> c2 / lambda = (22135.0, 26159.6, 31972.8) K
    // 1 / lambda^5 normalized to red=1 -> (1.0, 2.3076, 6.2996)
    const float3 c2OverLambda = float3(22135.03f, 26159.58f, 31972.82f);
    const float3 invLambda5   = float3(1.0f, 2.3076f, 6.2996f);

    float3 exponent = min(c2OverLambda / T, float3(80.0f, 80.0f, 80.0f));
    float3 spectral = invLambda5 / max(exp(exponent) - 1.0f, 1e-12f);

    // Preserve physically accurate chromaticity while scaling luminance with a
    // well-behaved HDR curve (keeps deep fiery orange tongues vivid alongside
    // bright golden-white filaments without collapsing to flat white).
    float maxComp = max(spectral.r, max(spectral.g, spectral.b));
    float3 chromaticity = spectral / max(maxComp, 1e-12f);

    // Normalized incandescent luminance anchored at T_ref = 1650 K (~yellow-orange flame)
    float tRatio = max((T - 600.0f) / 1050.0f, 1e-6f);
    float luminance = pow(tRatio, 2.65f) * visGate;

    // Slight warm perceptual refinement for wood soot emissivity
    chromaticity *= float3(1.06f, 0.96f, 0.84f);

    return chromaticity * luminance;
}

#endif // FLUID_FIRE_COMMON_HLSLI
