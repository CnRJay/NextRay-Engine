#pragma once

// ============================================================================
// xrRenderPC_R5 — Wave 5.3c (Part D.2b): Epipolar Volumetric God Rays
//   Yusov (2013) / three-geospatial 7-Stage SM 6.6 Bindless Compute Pipeline
// ============================================================================
// Gated strictly under:
//   ps_r4_native_graphics != 0 && ps_r5_sunshafts_mode == 3 && !underground &&
//   sunAboveHorizon && DX12 SM 6.6 ready.
//
// Zero VRAM allocated until active. Cleanly modulates Froxel direct sun
// in-scattering (vWindAndJitter.z = 1 - epipolarWeight) for zero double-
// scattering and seamless crossfade through the looking-along-light
// singularity (|dot(camDir, sunDir)| in [0.985 .. 0.998]).

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "r5_native_common.h"

#include <atomic>
#include <cstdint>
#include <memory>

class CR5EpipolarShafts
{
public:
	static CR5EpipolarShafts& Instance();

	// Lifecycle hooks
	void Destroy();
	void OnDeviceReset();
	void OnLevelUnload();

	// True iff cvar + native_graphics + DX12 SM6.6 allow Epipolar God Rays
	bool IsEnabled() const;

	// True when far sun cascade shadow map must be rasterized/retained for Epipolar God Rays
	// (even if r4_volumetric_froxels == 0 or r5_dxr_sun_replace == 1!)
	bool WillNeedFarSunCascade() const;

	// Called once per Main frame BEFORE CVolumetricFroxels::BeginFrame().
	// Computes un-hijacked sun epipole, horizon/underground gating, and singularity crossfade.
	void BeginFrame(const SR5ViewContext& vc, bool sunEnabled);

	// 1.0 when Epipolar is inactive; 0.0 at normal viewing angles when active;
	// smoothly ramps 0.0 -> 1.0 through |dot(camDir, sunDir)| in [0.985 .. 0.998].
	float GetFroxelSunScatterScale() const { return m_froxelSunScatterScale; }

	bool IsFrameActive() const { return m_frameActive; }
	bool WasDispatchedThisFrame() const { return m_dispatchedThisFrame; }

	// Stages 1–6: Runs immediately after draw_sun_cascade_smap(farIdx) while
	// sun_cascade_smap(farIdx) & farCascade.xform are guaranteed live and valid
	// (works for BOTH r4_sun_cascade_cache == 0 and > 0, and BOTH DXR sun replace & raster!).
	bool DispatchTrace(
		xrDX12::CDx12RenderTarget* farSmapRt,
		const Fmatrix& farCascadeXform,
		float smapSize,
		float depthBias,
		xrDX12::CDx12RenderTarget* posRt,
		u32 renderW,
		u32 renderH);

	// Stage 7 (Slot 3d): Runs right after m_froxels->ApplyToScene() on Main view ONLY.
	// Bilaterally unwraps 2 nearest slices and additively blends into rt_Generic_0.
	bool CompositeToScene(
		xrDX12::CDx12RenderTarget* gen0Rt,
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* tonemapRt,
		u32 width,
		u32 height);

	void GetTelemetry(
		bool& outActive,
		bool& outShadersReady,
		u32& outSlices,
		u32& outSamples,
		float& outWeight,
		u32& outDispatches) const;

private:
	CR5EpipolarShafts() = default;
	~CR5EpipolarShafts() { Destroy(); }

	CR5EpipolarShafts(const CR5EpipolarShafts&) = delete;
	CR5EpipolarShafts& operator=(const CR5EpipolarShafts&) = delete;

	// Must match native_epipolar_shafts.hlsl EpipolarFrameCB (b1) bit-for-bit
	struct alignas(16) SEpipolarFrameCB
	{
		Fmatrix  mViewProj;
		Fmatrix  mInvViewProj;
		Fmatrix  mWorldToSunShadow;

		Fvector4 vCameraPos;
		Fvector4 vCameraDir;
		Fvector4 vSunDirToward;
		Fvector4 vSunColor;

		Fvector4 vSunScreenNdc;
		Fvector4 vDensityParams;
		Fvector4 vFogTintParams;
		Fvector4 vShadowParams;

		Fvector4 vScreenParams;
		Fvector4 vCloudShadowU;
		Fvector4 vCloudShadowV;
		Fvector4 vSkyTransParams;

		u32      vDims[4];
	};
	static_assert(sizeof(SEpipolarFrameCB) == 400 && (sizeof(SEpipolarFrameCB) % 16) == 0,
		"SEpipolarFrameCB must match EpipolarFrameCB HLSL layout");

	bool EnsureShaders();
	bool EnsureResources(int quality);
	void ReleaseResources();
	ID3D12PipelineState* GetComputePso(const xrDX12::CDx12ShaderModule* cs) const;
	ID3D12PipelineState* GetCompositePso(DXGI_FORMAT rtvFmt) const;

	// SM 6.6 DXIL shaders on Bindless RootSig B
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSliceEndpoints;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCoordsDepth;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csRefineSamples;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csBuildMinMax;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csRaymarch;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csInterpolate;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsComposite;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psComposite;

	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };

	// Lazy GPU buffers/textures (0 bytes allocated when disabled!)
	xrDX12::CDx12NativeBuffer    m_sliceEndpointsBuf;  // N_slices * float4
	xrDX12::CDx12NativeBuffer    m_sliceShadowSegBuf;  // N_slices * float4
	xrDX12::CDx12NativeTexture2D m_epipolarCoordsDepth;// N_samples x N_slices RGBA16F
	xrDX12::CDx12NativeTexture2D m_interpSourcesTex;   // N_samples x N_slices R16G16_UINT
	xrDX12::CDx12NativeTexture2D m_minMaxTreeTex;      // (2*N_samples) x N_slices R32G32_FLOAT
	xrDX12::CDx12NativeTexture2D m_epipolarInScatter;  // N_samples x N_slices RGBA16F

	int   m_currentQuality = -1;
	u32   m_numSlices = 0u;
	u32   m_numSamples = 0u;
	u32   m_maxTreeLevel = 0u;
	u32   m_frameCounter = 0u;
	u32   m_dispatchCount = 0u;

	bool  m_frameActive = false;
	bool  m_dispatchedThisFrame = false;
	float m_epipolarWeight = 0.0f;
	float m_froxelSunScatterScale = 1.0f;

	SEpipolarFrameCB m_cb{};
};

#endif // defined(USE_DX12)
