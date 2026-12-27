#ifndef FLUID_FIRE_COMMON_HLSLI
#define FLUID_FIRE_COMMON_HLSLI

// ============================================================================
// Real-Time 3D Eulerian GPU Fluid Fire Simulation — Shared Constants & Math
// Staggered MAC velocity grid, voxelized solid obstacles, CIE 1931 Rec.709
// Planck blackbody, wall-sheltered wind, stateful fuel moisture & gas jet mode.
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

    float4 vSimParams;     // x = dt_sim, y = simTime, z = vorticityStrength, w = buoyancyScale
    float4 vCombustParams; // x = burnRate, y = heatRelease, z = radiativeCooling, w = convectiveCooling
    float4 vWindRain;      // xyz = shelteredLocalWind (m/s), w = fuelMoisture (0=dry .. 1=soaked)
    float4 vPassParams;    // x = phase/advectDir/rbParity/isFp16Target, y = isVelocity/sorOmega, z = emitterFlags, w = emitterSeed

    float4 vCameraPos;     // xyz = camera world pos, w = distanceFade (0..1)
    float4 vCameraDir;     // xyz = camera world dir, w = raymarchSteps
    float4 vScreenParams;  // x = W, y = H, z = 1/W, w = 1/H
    float4 vRenderParams;  // x = emissionScale, y = sootAbsorption, z = smokeScatter, w = frameIdxMod64

    float4 vAmbientSun;    // rgb = ambient + sun tint for smoke scattering, w = exposureClampMax
    float4 vDisturbPos;    // xyz = disturbance pos in grid UVW [0..1], w = disturbanceStrength

    float4 vJetParams;     // xyz = normalized jet direction (world), w = jet nozzle speed (m/s)
    float4 vExtraParams;   // x = expansionScale, y = rainExposure (rain*sky), z = debugView (0..3), w = maxSpeed (m/s)
};

static const float FLUID_PI        = 3.14159265359f;
static const float FLUID_T_AMBIENT = 300.0f;   // Ambient air temperature (K)
static const float FLUID_T_SCALE   = 1000.0f;  // Normalized temperature scale (1.0 -> +1000 K above ambient)

// Emitter flags packed into vPassParams.z
static const uint FLUID_FLAG_BARREL = 1u;
static const uint FLUID_FLAG_JET    = 2u;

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

// Safe clamped integer loads from 3D textures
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

// Solid voxel occupancy query: y <= 0 is always solid ground; sides & top outside domain are open air.
bool IsSolidCell(Texture3D<float> solidTex, int3 coord, int3 dim)
{
    if (coord.y <= 0)
        return true;
    if (coord.x < 0 || coord.z < 0 || coord.x >= dim.x || coord.y >= dim.y || coord.z >= dim.z)
        return false;
    return (solidTex.Load(int4(coord, 0)) > 0.5f);
}

// Staggered MAC velocity helper: cell (i,j,k) owns left face u(i-1/2), bottom face v(j-1/2), back face w(k-1/2).
// Reconstructs cell-centered velocity at (i+0.5, j+0.5, k+0.5) by averaging opposite faces.
float3 SampleCellVelocityMAC(Texture3D<float4> velTex, int3 id, int3 dim)
{
    float3 vNeg = LoadClamped4(velTex, id, dim).xyz;
    float uPos = (id.x + 1 < dim.x) ? velTex.Load(int4(id + int3(1, 0, 0), 0)).x : vNeg.x;
    float vPos = (id.y + 1 < dim.y) ? velTex.Load(int4(id + int3(0, 1, 0), 0)).y : vNeg.y;
    float wPos = (id.z + 1 < dim.z) ? velTex.Load(int4(id + int3(0, 0, 1), 0)).z : vNeg.z;
    return 0.5f * (vNeg + float3(uPos, vPos, wPos));
}

// IEC 61966-2-1 linear Rec.709 -> sRGB transfer for 8-bit UNORM SDR rt_Generic_0 output
float3 LinearToSRGB_Fire(float3 c)
{
    c = max(c, float3(0.0f, 0.0f, 0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(1e-6f, 1e-6f, 1e-6f)), 1.0f / 2.4f) - 0.055f;
    return lerp(lo, hi, step(0.0031308f, c));
}

// Physical Planck Blackbody Radiation integrated against CIE 1931 2-deg CMFs
// and projected directly into Linear Rec.709 RGB via 6-band spectral quadrature
// (445, 495, 540, 585, 625, 670 nm; < 0.025 max chromaticity error across 940-3600 K,
// zero spurious blue leakage below 2000 K).
float3 BlackbodyRadiation(float tempK)
{
    // Strict visibility gate starting at ~940 K so cool rising smoke below ~940 K emits
    // ZERO red glow while 1100-1400 K tips, 1500-1900 K mid-flames, and 2000-2800 K cores
    // transition cleanly from fiery orange-red -> golden orange -> incandescent yellow-white.
    float visGate = smoothstep(940.0f, 1320.0f, tempK);
    if (visGate <= 1e-4f)
        return float3(0.0f, 0.0f, 0.0f);

    float T = clamp(tempK, 940.0f, 3800.0f);

    // Precomputed (c2 / lambda) and CIE XYZ->Rec.709 * (650/lambda)^5 band weights
    float e0 = 1.0f / max(exp(min(32332.06f / T, 80.0f)) - 1.0f, 1e-12f); // 445 nm
    float e1 = 1.0f / max(exp(min(29066.20f / T, 80.0f)) - 1.0f, 1e-12f); // 495 nm
    float e2 = 1.0f / max(exp(min(26644.02f / T, 80.0f)) - 1.0f, 1e-12f); // 540 nm
    float e3 = 1.0f / max(exp(min(24594.48f / T, 80.0f)) - 1.0f, 1e-12f); // 585 nm
    float e4 = 1.0f / max(exp(min(23020.43f / T, 80.0f)) - 1.0f, 1e-12f); // 625 nm
    float e5 = 1.0f / max(exp(min(21474.28f / T, 80.0f)) - 1.0f, 1e-12f); // 670 nm

    float3 rgb = float3(0.0f, 0.0f, 0.0f);
    rgb += e0 * float3( 1.5766f, -1.5029f, 12.5818f);
    rgb += e1 * float3(-2.1279f,  1.9474f,  1.2543f);
    rgb += e2 * float3(-1.4177f,  3.8330f, -0.3982f);
    rgb += e3 * float3( 3.2310f,  1.0019f, -0.1908f);
    rgb += e4 * float3( 2.3981f, -0.1722f, -0.0271f);
    rgb += e5 * float3( 0.1772f, -0.0090f, -0.0025f);
    rgb = max(rgb, float3(0.0f, 0.0f, 0.0f));

    float maxComp = max(rgb.r, max(rgb.g, rgb.b));
    float3 chromaticity = rgb / max(maxComp, 1e-12f);

    float tRatio = max((T - 940.0f) / 1100.0f, 1e-6f);
    float luminance = pow(tRatio, 2.65f) * visGate;

    return chromaticity * luminance;
}

#endif // FLUID_FIRE_COMMON_HLSLI
