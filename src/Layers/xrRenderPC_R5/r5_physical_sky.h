#pragma once

// ============================================================================
// xrRenderPC_R5 — Wave 5.3a (Part D.1): UE5-Style 2-Mode Physical Atmosphere,
//   Volumetric Clouds, Procedural Night Sky & Real-Time SkyLight Cubemap Bake
// ============================================================================
// Strict 2-Mode Contract (r5_sky_mode):
//   0 = legacy_skybox  (100% original Atmospherics skybox & cubemaps, zero cost)
//   1 = physical_ue5   (Hillaire 4-LUT + three-geospatial 1/16 Bayer 3D clouds
//                       + Moon/Starfield night sky + amortized SkyLight cubes)
//
// Gated strictly under (ps_r4_native_graphics != 0 && ps_r5_sky_mode == 1).
// Exposes read-only LUT, weather map, cloud params & cubemap getters for
// Wave 5.3b (Part D.2: Cloud Shadows, Epipolar God Rays, Storm Fronts).

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "r5_native_common.h"

#include <atomic>
#include <cstdint>
#include <memory>

class CEnvironment;

class CR5PhysicalSky
{
public:
	static constexpr u32 kTransW      = 256u;
	static constexpr u32 kTransH      = 64u;
	static constexpr u32 kMultiScatSz = 32u;
	static constexpr u32 kSkyViewW    = 192u;
	static constexpr u32 kSkyViewH    = 108u;
	static constexpr u32 kAerialSz    = 32u;
	static constexpr u32 kShapeNoise    = 64u;
	static constexpr u32 kDetailNoise   = 32u;
	static constexpr u32 kWeatherSz     = 256u;
	static constexpr u32 kCloudShadowSz = 512u;
	static constexpr u32 kSkyCubeSz     = 128u;
	static constexpr u32 kSkyCubeMips = 8u;   // 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
	static constexpr u32 kIrrCubeSz   = 32u;
	static constexpr u32 kIrrCubeMips = 6u;   // 32 -> 16 -> 8 -> 4 -> 2 -> 1

	// Unified envmap resolution result shared across all 4 consumer sites:
	//   1. dxEnvironmentRender::SyncSkyTextures / OnFrame ($user$sky0/1)
	//   2. CRenderTarget::SyncLiveEnvmapsForDxr ($user$env_s0/1 -> DXR GI/SHaRC)
	//   3. CRenderTarget::phase_combine combine_1 (t_envmap_0/1)
	//   4. CRenderTarget::phase_combine SSR & DXR Reflections (ssrEnv0/1)
	struct SResolvedEnvCubemaps
	{
		bool                         useBaked = false;
		xrDX12::SDx12ResourceHandle* sky0 = nullptr;
		xrDX12::SDx12ResourceHandle* sky1 = nullptr;
		xrDX12::SDx12ResourceHandle* irr0 = nullptr;
		xrDX12::SDx12ResourceHandle* irr1 = nullptr;
		xrDX12::NativePass::SSrvBind skySrv0;
		xrDX12::NativePass::SSrvBind skySrv1;
		xrDX12::NativePass::SSrvBind irrSrv0;
		xrDX12::NativePass::SSrvBind irrSrv1;
		float                        envWeight = 0.0f;
		float                        skyRot = 0.0f;
	};

	// Read-only cloud deck parameters exposed for Part D.2 (solstice Cloud Shadows & Epipolar God Rays)
	struct SCloudLayerParams
	{
		float    baseAltKm = 1.2f;
		float    topAltKm = 2.8f;
		float    globalCoverage = 0.45f;
		float    densityScale = 1.0f;
		float    shapeScale = 0.22f;
		float    detailScale = 1.65f;
		float    detailAmount = 0.35f;
		float    cloudType = 0.5f;
		Fvector2 windOffsetKm{ 0.0f, 0.0f };
		Fvector  sunDirToward{ 0.0f, 1.0f, 0.0f };
		Fvector  sunIlluminance{ 1.0f, 1.0f, 1.0f };
		float    rainDensity = 0.0f;
		float    wfxBlend = 0.0f;
	};

	// World-texel-snapped orthographic cloud shadow projection shared across all 4 lighting consumers + Wave 5.3c
	struct SCloudShadowParams
	{
		bool     active = false;
		Fvector4 projU{ 0.f, 0.f, 0.f, 0.f }; // xyz = R * invExtent, w = 0.5 - snappedCx * invExtent
		Fvector4 projV{ 0.f, 0.f, 0.f, 0.f }; // xyz = U * invExtent, w = 0.5 - snappedCy * invExtent
		Fvector  axisR{ 1.f, 0.f, 0.f };
		Fvector  axisU{ 0.f, 0.f, 1.f };
		float    snappedCx = 0.0f;
		float    snappedCy = 0.0f;
		float    extentM = 2048.0f;
		float    strength = 0.78f;
	};

	static CR5PhysicalSky& Instance();

	// Lifecycle hooks
	void Destroy();
	void OnDeviceReset();
	void OnLevelUnload();
	void NotifyCameraCut(bool snapWfx = false);

	// Master gate: true iff ps_r4_native_graphics != 0 && ps_r5_sky_mode == 1 && DX12 SM6.6 ready
	bool IsActive() const;
	bool HasBakedCubemaps() const { return m_cubemapsReady && m_bakedSkyCube[m_cubeReadIdx].IsValid() && m_bakedEnvIrrCube[m_cubeReadIdx].IsValid(); }
	bool ShouldSkipLegacySkybox() const;
	bool ShouldBlendLegacyWfxSkybox() const;
	bool ConsumeNeedsEnvResync();
	float GetWfxBlend() const { return m_wfxBlend; }

	// Unified 4-site cubemap resolver
	bool ResolveActiveEnvCubemaps(SResolvedEnvCubemaps& out) const;

	// Runs ONCE per main frame at the TOP of CRender::RenderSubmit() (BEFORE renderGBuffer & DXR Sun):
	//   - Maps Atmospherics .ltx / Device.m_rt_env -> physical atmosphere + cloud parameters
	//   - Generates one-time 3D cloud shape/detail noise if needed
	//   - Recomputes Transmittance & Multi-Scattering LUTs on parameter change
	//   - Dispatches Sky-View LUT + Aerial Perspective 3D LUT + 2D Cloud Weather Map
	//   - Bakes amortized Sky + Irradiance cubemaps (or immediate 6-face rebuild on init/cut/toggle/lightning)
	bool UpdateAndDispatchPrePass(
		u32 mainRenderW,
		u32 mainRenderH,
		const Fmatrix& prevMainViewProj,
		bool hasPrevMainViewProj);

	// Dispatches volumetric cloud raymarch (+ temporal resolve on Main; direct lightweight trace on SVP)
	// and composites Physical Atmosphere + Moon/Stars + 3D Clouds onto rt_Generic_0 before combine_1.
	bool RenderSkyAndClouds(
		xrDX12::CDx12RenderTarget* gen0Rt,
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* tonemapRt,
		xrDX12::CDx12RenderTarget* dsvRt,
		bool useSwapchainDsv,
		u32 width,
		u32 height,
		bool isSVP);

	// Read-only getters for Wave 5.3b/c (Part D.2: Cloud Shadows, Epipolar God Rays, Storm Fronts)
	bool                         HasCloudShadowsThisFrame() const { return m_cloudShadowActiveThisFrame && m_cloudShadowTex.IsValid(); }
	xrDX12::NativePass::SSrvBind GetCloudShadowSrv() const;
	const SCloudShadowParams&    GetCloudShadowParams() const { return m_cloudShadowParams; }

	// Lightweight fullscreen CS multiply onto rt_Accumulator for raster direct sun (Main non-DXR & SVP).
	// Skipped on Main when DXR Sun Shadows already multiplied cloud shadows into rt_ssfx_sss / m_shadowOutTex!
	bool ApplyCloudShadowsToAccumulator(
		xrDX12::CDx12RenderTarget* accumRt,
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* mvRt,
		u32 width,
		u32 height,
		bool isSVP);

	xrDX12::NativePass::SSrvBind GetTransmittanceSrv() const;
	xrDX12::NativePass::SSrvBind GetMultiScatterSrv() const;
	xrDX12::NativePass::SSrvBind GetSkyViewSrv() const;
	xrDX12::NativePass::SSrvBind GetAerialPerspectiveSrv() const;
	xrDX12::NativePass::SSrvBind GetCloudShapeNoiseSrv() const;
	xrDX12::NativePass::SSrvBind GetCloudDetailNoiseSrv() const;
	xrDX12::NativePass::SSrvBind GetCloudWeatherSrv() const;
	xrDX12::NativePass::SSrvBind GetSkyCubemapSrv() const;
	xrDX12::NativePass::SSrvBind GetIrradianceCubemapSrv() const;
	const SCloudLayerParams&     GetCloudParams() const { return m_cloudParams; }

	void GetTelemetry(
		bool& outActive,
		bool& outShadersReady,
		bool& outCubesReady,
		u32& outCloudW,
		u32& outCloudH,
		float& outCoverage,
		float& outWfxBlend,
		u32& outCubeFlips,
		u32& outPrePasses) const;

private:
	CR5PhysicalSky() = default;
	~CR5PhysicalSky() { Destroy(); }

	CR5PhysicalSky(const CR5PhysicalSky&) = delete;
	CR5PhysicalSky& operator=(const CR5PhysicalSky&) = delete;

	// Must match native_sky_common.hlsli SkyAtmosphereCB (b1) bit-for-bit
	struct alignas(16) SSkyAtmosphereCB
	{
		Fmatrix  mViewProj;
		Fmatrix  mInvViewProj;
		Fmatrix  mPrevViewProj;
		Fmatrix  mInvView;

		Fvector4 vCamPosKm;
		Fvector4 vSunDirElev;
		Fvector4 vSunIlluminance;
		Fvector4 vMoonDirPhase;
		Fvector4 vMoonIlluminance;

		Fvector4 vRayleighScat;
		Fvector4 vMieParams;
		Fvector4 vOzoneAbsorb;
		Fvector4 vGroundAlbedo;

		Fvector4 vFogTintParams;
		Fvector4 vSkyColorCalib;
		Fvector4 vEnvColorCalib;
		Fvector4 vWfxEmission;

		Fvector4 vLightningDirFlash;
		Fvector4 vLightningColor;

		Fvector4 vScreenParams;
		Fvector4 vTimeParams;
		u32      vFlags[4];
	};

	// Must match native_sky_common.hlsli SkyCloudCB (b2) bit-for-bit
	struct alignas(16) SSkyCloudCB
	{
		Fvector4 vCloudLayer;
		Fvector4 vCloudShape;
		Fvector4 vCloudWind;
		Fvector4 vCloudCirrus;
		Fvector4 vCloudDims;
		Fvector4 vCloudLighting;
		u32      vCloudParams[4];
		u32      vCloudExtra[4];
		Fvector4 vCloudExtraF;

		// Wave 5.3b (Part D.2a): ochre Approaching Storm Fronts & solstice Cloud Shadows
		Fvector4 vFrontDirWeight;
		Fvector4 vFrontState0;
		Fvector4 vFrontState1;
		Fvector4 vFrontSquall;
		Fvector4 vCloudShadowU;
		Fvector4 vCloudShadowV;
		Fvector4 vCloudShadowAxisX;
		Fvector4 vCloudShadowAxisY;
		Fvector4 vCloudShadowParams;
	};
	static_assert(sizeof(SSkyCloudCB) == 288 && (sizeof(SSkyCloudCB) % 16) == 0,
		"SSkyCloudCB must match SkyCloudCB HLSL layout");

	bool EnsureShaders();
	bool EnsureStaticResources();
	bool EnsureMainCloudTargets(u32 renderW, u32 renderH);
	bool EnsureSvpCloudTargets(u32 svpW, u32 svpH);
	ID3D12PipelineState* GetComputePso(const xrDX12::CDx12ShaderModule* cs) const;
	ID3D12PipelineState* GetCompositePso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt, bool alphaBlend) const;

	void UnbindBakedCubemapsFromUsers();

	void BuildAtmosphereAndCloudCB(
		u32 renderW,
		u32 renderH,
		const Fmatrix& mView,
		const Fmatrix& mInvView,
		const Fmatrix& mProj,
		const Fmatrix& mPrevViewProj,
		const Fvector& camPos,
		bool hasPrevViewProj,
		SSkyAtmosphereCB& outAtmo,
		SSkyCloudCB& outCloud);

	void DispatchCubeMipChain(
		ID3D12GraphicsCommandList* cmd,
		xrDX12::CDx12NativeTextureCube& cube,
		const xrDX12::NativePass::SCbvSlice& cbAtmo,
		SSkyCloudCB cloudCbCopy);

	void BakeCubemaps(
		ID3D12GraphicsCommandList* cmd,
		const xrDX12::NativePass::SCbvSlice& cbAtmo,
		bool fullRebuild);

	// Shaders (SM 6.6 DXIL on Bindless RootSig B)
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csTransmittance;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csMultiScatter;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSkyView;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csAerialPersp;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csGenShapeNoise;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csGenDetailNoise;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csWeatherMap;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCloudShadowMap;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csApplyCloudShadows;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCloudTrace;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCloudResolve;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csBakeSkyFace;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csDownsampleCubeMip;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csBakeIrrFace;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsComposite;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psComposite;

	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };

	// 4 Hillaire LUTs
	xrDX12::CDx12NativeTexture2D m_transmittanceLut; // 256x64   RGBA16F
	xrDX12::CDx12NativeTexture2D m_multiScatterLut;  // 32x32    RGBA16F
	xrDX12::CDx12NativeTexture2D m_skyViewLut;       // 192x108  RGBA16F
	xrDX12::CDx12NativeTexture3D m_aerialPerspLut;   // 32x32x32 RGBA16F

	// Cloud noise & 2D dynamic weather map
	xrDX12::CDx12NativeTexture3D m_shapeNoise3D;     // 64^3  RGBA8_UNORM
	xrDX12::CDx12NativeTexture3D m_detailNoise3D;    // 32^3  RGBA8_UNORM
	xrDX12::CDx12NativeTexture2D m_weatherMap2D;     // 256^2 RGBA16F
	xrDX12::CDx12NativeTexture2D m_cloudShadowTex;   // 512^2 R16F (solstice world-texel-snapped cloud transmittance)

	// Double-buffered real-time SkyLight cubemaps
	xrDX12::CDx12NativeTextureCube m_bakedSkyCube[2];    // 128^2x6 (8 mips) RGBA16F
	xrDX12::CDx12NativeTextureCube m_bakedEnvIrrCube[2]; // 32^2x6  (6 mips) RGBA16F

	// Main-view cloud temporal reprojection targets (1/16 Bayer)
	xrDX12::CDx12NativeTexture2D m_cloudTraceCol;    // ceil(cloudW/4) x ceil(cloudH/4) RGBA16F
	xrDX12::CDx12NativeTexture2D m_cloudTraceDep;    // ceil(cloudW/4) x ceil(cloudH/4) R16F
	xrDX12::CDx12NativeTexture2D m_cloudHistCol[2];  // cloudW x cloudH RGBA16F
	xrDX12::CDx12NativeTexture2D m_cloudHistDep[2];  // cloudW x cloudH R16F

	// Separate lightweight SVP cloud trace target (never corrupts Main temporal history)
	xrDX12::CDx12NativeTexture2D m_svpCloudCol;      // ceil(svpW/4) x ceil(svpH/4) RGBA16F
	xrDX12::CDx12NativeTexture2D m_svpCloudDep;      // ceil(svpW/4) x ceil(svpH/4) R16F

	bool m_staticResReady = false;
	bool m_noiseBaked = false;
	bool m_transDirty = true;
	bool m_cubemapsReady = false;
	bool m_forceFullCubeBake = true;
	bool m_wasActiveLastFrame = false;
	bool m_prevLightningActive = false;
	bool m_cloudHistValid = false;
	bool m_prePassRanThisFrame = false;
	bool m_cloudShadowActiveThisFrame = false;
	bool m_needsEnvResync = false;
	bool m_mainHasPrevViewProj = false;

	u32  m_cubeReadIdx = 0u;
	u32  m_nextBakeFace = 0u;
	u32  m_cloudHistIdx = 0u;
	u32  m_cloudW = 0u;
	u32  m_cloudH = 0u;
	u32  m_traceW = 0u;
	u32  m_traceH = 0u;
	u32  m_svpCloudW = 0u;
	u32  m_svpCloudH = 0u;
	int  m_lastCloudsResMode = -1;
	u32  m_frameCounter = 0u;
	u32  m_cubeFlipCount = 0u;
	u32  m_prePassCount = 0u;

	// CPU double-precision wind & storm-front accumulators (zero 6.4M m float jitter)
	double m_windOffsetKmX = 0.0;
	double m_windOffsetKmZ = 0.0;
	double m_frontOriginKmX = 0.0;
	double m_frontOriginKmZ = 0.0;
	float  m_lastDeltaWindMX = 0.0f;
	float  m_lastDeltaWindMZ = 0.0f;
	float  m_wfxBlend = 0.0f;
	u32    m_lastWindFrame = u32(-1);

	// Cached atmosphere medium params to skip redundant Transmittance/Multi-Scatter dispatches
	Fvector4 m_cachedRayleigh{ -1.f, -1.f, -1.f, -1.f };
	Fvector4 m_cachedMie{ -1.f, -1.f, -1.f, -1.f };
	Fvector4 m_cachedOzone{ -1.f, -1.f, -1.f, -1.f };
	Fvector4 m_cachedGround{ -1.f, -1.f, -1.f, -1.f };

	SSkyAtmosphereCB   m_atmoCB{};
	SSkyCloudCB        m_cloudCB{};
	SCloudLayerParams  m_cloudParams{};
	SCloudShadowParams m_cloudShadowParams{};
};

#endif // defined(USE_DX12)
