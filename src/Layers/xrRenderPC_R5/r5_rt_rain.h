#pragma once

#if defined(USE_DX12)

// ============================================================================
// xrRenderPC_R5 — 3D Ray-Traced Physical Rain, Priority-Flood Puddles &
//   Roof-Edge Runoff GPU Pipeline (CRainSystemDX12, SM 6.6 DXIL + DXR 1.1)
// ============================================================================
// Passes:
//   Pass 1  (native_rain_runoff.cs)    : Roof-edge catchment reservoirs -> heavy drips
//   Pass 2  (native_rain_sim.cs)       : Toroidal 3D drops + amortized DXR 1.1 TraceRayInline
//                                        + ripple ring + splashes + WavePrefixCountBits cull
//   Pass 3a (native_rain_shelter.cs)   : Half-res DXR wind-tilted sky shelter (temporal Main, raw SVP)
//   Pass 3b (native_rain_surface.hlsl) : Full-res WetnessMrt PS (rt_Position.rg + rt_Color.rgba)
//                                        with Priority-Flood puddles, 3x3 analytical ripples &
//                                        exact Atmospherics double-LSB preservation
//   Pass 4  (native_rain_render.hlsl)  : Analytical 3D optical raindrop capsules (Snell refraction,
//                                        Schlick Fresnel sky + SHaRC, Garg-Nayar/Mie sun +
//                                        AllWeatherJS multi-restrike lightning + world lights) + splashes

#include "r5_native_common.h"
#include "../xrRenderDX12/dx12_buffer.h"

#include <atomic>
#include <cstdint>
#include <memory>

class CNativeWindField;

class CRainSystemDX12
{
public:
	static constexpr u32 kMaxRainDrops    = 65536u;
	static constexpr u32 kDripSlots       = 4096u;
	static constexpr u32 kMaxRainSplashes = 4096u;
	static constexpr u32 kRippleGridDim   = 32u;
	static constexpr u32 kRippleSlots     = 8u;
	static constexpr u32 kRippleTotal     = kRippleGridDim * kRippleGridDim * kRippleSlots; // 8192
	static constexpr u32 kRippleCursors   = kRippleGridDim * kRippleGridDim;                // 1024
	static constexpr u32 kMaxRoofEdges    = 8192u;
	static constexpr u32 kInvalidSrv      = 0xFFFFFFFFu;

	// Exact 48-byte GPU match with HLSL SRainDropGPU
	struct alignas(16) SRainDropGPU
	{
		Fvector pos;
		float   radius;
		Fvector prevPos;
		u32     flags;
		Fvector vel;
		float   hitT;
	};
	static_assert(sizeof(SRainDropGPU) == 48, "SRainDropGPU must be exactly 48 bytes");

	// Exact 32-byte GPU match with HLSL SRainSplashGPU
	struct alignas(16) SRainSplashGPU
	{
		Fvector pos;
		float   age;
		Fvector normal;
		float   scaleFlags;
	};
	static_assert(sizeof(SRainSplashGPU) == 32, "SRainSplashGPU must be exactly 32 bytes");

	// Exact 16-byte GPU match with HLSL SRainRippleGPU
	struct alignas(16) SRainRippleGPU
	{
		Fvector2 posXZ;
		float    birthTime;
		float    energy;
	};
	static_assert(sizeof(SRainRippleGPU) == 16, "SRainRippleGPU must be exactly 16 bytes");

	static CRainSystemDX12& Instance();

	bool IsEnabled() const;
	bool IsShaderReady() const { return m_shadersReady.load(std::memory_order_acquire); }

	// Active on the current Main frame (set by DispatchRunoffAndSim / DispatchSurfaceWetnessAndPuddles)
	bool IsActive() const { return m_activeThisFrame; }
	bool HasActiveDropsToRender() const { return m_simRanThisFrame && (m_lastRainDensity > 0.001f || m_runoffDrainTimer > 0.0f); }
	bool IsReadyToRenderDrops(bool isSVP) const
	{
		return IsEnabled() && m_activeThisFrame && m_buffersReady &&
			m_shadersReady.load(std::memory_order_acquire) &&
			(!isSVP || m_svpCulledThisFrame) &&
			HasActiveDropsToRender();
	}
	void ResetFrameFlags()
	{
		m_activeThisFrame = false;
		m_simRanThisFrame = false;
		m_svpCulledThisFrame = false;
	}

	// Pass 1 & 2 (Main viewport only): Roof-edge runoff + 3D drop/splash sim + DXR TraceRayInline + Main cull
	bool DispatchRunoffAndSim(
		const SR5ViewContext& vc,
		xrDX12::CDx12NativeTexture2D* hizTex,
		u32 hizMipCount,
		CNativeWindField* windField);

	// Lightweight SVP-only visibility cull of already-simulated Main drops & splashes (no physics re-sim!)
	bool DispatchSvpCull(
		const SR5ViewContext& vc,
		xrDX12::CDx12NativeTexture2D* hizTex,
		u32 hizMipCount);

	// Pass 3a + 3b (Main & SVP): Half-res DXR Shelter + Full-res WetnessMrt G-Buffer pass
	// Copies posRt -> posCopyRt (rt_Generic_2) and colRt -> colCopyRt (rt_Generic_temp),
	// writes updated normals into posRt.rg (preserving .z/.a) and wet albedo/gloss into colRt.rgba,
	// then clears posCopyRt back to neutral zero.
	bool DispatchSurfaceWetnessAndPuddles(
		const SR5ViewContext& vc,
		const Fmatrix& prevViewProj,
		bool prevValid,
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* colRt,
		xrDX12::CDx12RenderTarget* mvRt,
		xrDX12::CDx12RenderTarget* posCopyRt,
		xrDX12::CDx12RenderTarget* colCopyRt,
		u32 width,
		u32 height,
		bool isSVP);

	// Pass 4 (Main & SVP, inside phase_combine): Analytical 3D optical raindrop capsules + impact splashes
	// Returns true when drops/splashes were drawn onto sceneRt (caller MUST set gen0_dirty = true!).
	bool RenderDropsAndSplashes(
		const SR5ViewContext& vc,
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* sceneRefractRt,
		xrDX12::CDx12RenderTarget* posRt,
		ID3DDepthStencilView* depthDsv,
		u32 width,
		u32 height,
		bool isSVP);

	// Lifecycle hooks
	void OnLevelUnload();
	void OnResize();
	void OnDeviceReset();
	void Destroy();

	// Public Read-Only Getters for Part A-4 (Water/SSR Ripple & Shelter Integration)
	bool                          IsRipplesEnabled() const;
	xrDX12::SDescriptorIndex      GetRippleCellsSrv() const { return m_rippleCellsBuf.IsValid() ? m_rippleCellsBuf.GetSrv() : xrDX12::SDescriptorIndex{}; }
	xrDX12::CDx12NativeBuffer*    GetRippleCellsBuf() { return m_rippleCellsBuf.IsValid() ? &m_rippleCellsBuf : nullptr; }
	xrDX12::SDescriptorIndex      GetShelterTexSrv() const { return m_rainShelterTex[m_shelterCurIdx].IsValid() ? m_rainShelterTex[m_shelterCurIdx].GetSrv() : xrDX12::SDescriptorIndex{}; }
	xrDX12::CDx12NativeTexture2D* GetShelterTex() { return m_rainShelterTex[m_shelterCurIdx].IsValid() ? &m_rainShelterTex[m_shelterCurIdx] : nullptr; }
	Fvector2                      GetRippleOriginXZ() const { return m_rippleOriginXZ; }

	void GetTelemetry(
		bool& outEnabled,
		bool& outActive,
		bool& outShadersReady,
		bool& outIsAtmos,
		u32&  outDropBudget,
		u32&  outSimDispatches,
		u32&  outSurfacePasses,
		u32&  outRenderDraws) const;

private:
	CRainSystemDX12() = default;
	~CRainSystemDX12() { Destroy(); }

	CRainSystemDX12(const CRainSystemDX12&) = delete;
	CRainSystemDX12& operator=(const CRainSystemDX12&) = delete;

	// Exact 672-byte binary parity with HLSL SRainPassCB (native_rain_common.hlsli)
	struct alignas(16) SRainPassCB
	{
		Fmatrix  mView;
		Fmatrix  mInvView;
		Fmatrix  mProj;
		Fmatrix  mViewProj;
		Fmatrix  mPrevViewProj;

		Fvector4 vCameraPos;
		Fvector4 vCameraRight;
		Fvector4 vCameraUp;
		Fvector4 vScreenParams;
		Fvector4 vHalfScreenParams;
		Fvector4 vProjParams;

		Fvector4 vRainParams;
		Fvector4 vRainConfig;
		Fvector4 vWindGlobal;
		Fvector4 vWindOrigin;
		Fvector4 vPuddleGrid;
		Fvector4 vPuddleGridExtra;

		Fvector4 vSunDirColor;
		Fvector4 vSunColor;
		Fvector4 vHemiColor;
		Fvector4 vFogColor;
		Fvector4 vFogParams;

		Fvector4 vLightningDir;
		Fvector4 vLightningColor;
		Fvector4 vLightningEnv;

		u32      vFlags[4];
		u32      vCounts[4];
	};
	static_assert(sizeof(SRainPassCB) == 672, "SRainPassCB must be exactly 672 bytes");

	void DetectEcosystem();
	bool EnsureShaders();
	bool EnsureBuffers();
	bool EnsureShelterResources(u32 width, u32 height, bool isSVP);
	SRainPassCB BuildPassCB(
		const SR5ViewContext& vc,
		const Fmatrix& prevViewProj,
		bool prevValid,
		u32 width,
		u32 height,
		u32 hizMipCount,
		CNativeWindField* windField,
		bool isSVP,
		bool resetPool) const;

	ID3D12PipelineState* GetSurfacePso(DXGI_FORMAT posFmt, DXGI_FORMAT colFmt);
	ID3D12PipelineState* GetDropsPso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt);
	ID3D12PipelineState* GetSplashesPso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt);

	// Persistent GPU simulation & compaction buffers (lazy-allocated)
	xrDX12::CDx12NativeBuffer m_rainDropsBuf;
	xrDX12::CDx12NativeBuffer m_rainSplashesBuf;
	xrDX12::CDx12NativeBuffer m_rippleCellsBuf;
	xrDX12::CDx12NativeBuffer m_rippleCursorsBuf;
	xrDX12::CDx12NativeBuffer m_edgeReservoirBuf;
	xrDX12::CDx12NativeBuffer m_countersBuf;

	// Main visible lists & indirect draw args
	xrDX12::CDx12NativeBuffer m_visibleDropsBuf;
	xrDX12::CDx12NativeBuffer m_visibleSplashesBuf;
	xrDX12::CDx12NativeBuffer m_dropIndirectArgs;
	xrDX12::CDx12NativeBuffer m_splashIndirectArgs;

	// Dedicated SVP visible lists & indirect draw args (prevents Main/SVP overwrite!)
	xrDX12::CDx12NativeBuffer m_svpVisibleDropsBuf;
	xrDX12::CDx12NativeBuffer m_svpVisibleSplashesBuf;
	xrDX12::CDx12NativeBuffer m_svpDropIndirectArgs;
	xrDX12::CDx12NativeBuffer m_svpSplashIndirectArgs;

	// Static 6-index quad IB {0, 1, 2, 2, 1, 3}
	xrDX12::CDx12Buffer m_quadIb;

	// Half-res DXR shelter masks (ping-ponged on Main; dedicated non-temporal on SVP)
	xrDX12::CDx12NativeTexture2D m_rainShelterTex[2];
	xrDX12::CDx12NativeTexture2D m_svpShelterTex;
	u32  m_shelterHalfW = 0;
	u32  m_shelterHalfH = 0;
	u32  m_svpShelterHalfW = 0;
	u32  m_svpShelterHalfH = 0;
	u32  m_shelterCurIdx = 0;
	bool m_shelterHistValid = false;

	// SM 6.6 DXIL shader modules
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csRunoff;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csClearArgs;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSimDrops;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSimSplashes;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCullSvpDrops;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCullSvpSplashes;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csShelter;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsSurface;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psSurface;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsDrops;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psDrops;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsSplashes;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psSplashes;

	// Ecosystem & state flags
	bool              m_ecosystemDetected = false;
	bool              m_isAtmos = false;
	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };
	bool              m_buffersReady = false;
	bool              m_needReset = true;
	bool              m_activeThisFrame = false;
	bool              m_simRanThisFrame = false;
	bool              m_svpCulledThisFrame = false;
	float             m_runoffDrainTimer = 0.0f;
	float             m_lastRainDensity = 0.0f;

	Fvector           m_prevCamPos{ 0.f, 0.f, 0.f };
	bool              m_prevCamPosValid = false;
	Fvector2          m_rippleOriginXZ{ 0.f, 0.f };

	// Telemetry
	std::atomic<u32>  m_simDispatches{ 0 };
	std::atomic<u32>  m_surfacePasses{ 0 };
	std::atomic<u32>  m_renderDraws{ 0 };
};

#endif // USE_DX12
