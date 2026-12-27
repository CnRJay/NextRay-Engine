#pragma once

// ============================================================================
// xrRenderPC_R5 — Wave 5.3d:
//   - Part D.3: Post-Upscale Gravitational Anomaly Lensing (singularity)
//   - Part B.1: Frame Generation Laser-Fill Pass (dlss_fg_laser_fill)
//               + Anomaly Motion Vector Invalidation
// ============================================================================
// Gated strictly under:
//   ps_r4_native_graphics != 0 && ps_r5_grav_lensing != 0 (and active anomalies)
// Zero VRAM allocated and zero GPU passes executed when inactive or zero
// gravitational anomalies are visible in frustum.

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "r5_native_common.h"
#include "../../xrEngine/IGame_Persistent.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>

class CR5GravLensing
{
public:
	static constexpr u32 kMaxVisibleLenses = 16u;

	static CR5GravLensing& Instance();

	// Lifecycle hooks
	void Destroy();
	void OnDeviceReset();
	void OnResize();
	void OnLevelUnload();

	// True iff cvar + native_graphics + DX12 SM6.6 allow Gravitational Anomaly Lensing
	bool IsEnabled() const;

	// Called on Main Thread during ExtractFrame() before r_dsgraph_capture_dynamic()
	// to cache active gravitational anomaly positions for selective bDistort suppression.
	void PrepareExtractDistortMask();

	// Returns true iff a tagged gravitational anomaly distort particle at worldPos
	// is covered by one of the currently tracked lensed anomalies (up to IGame_Persistent::kMaxGravAnomalies).
	bool ShouldSuppressDistortAt(const Fvector& worldPos) const;

	// Post-Upscale Slot 4d.5 (Main View):
	//   - Projects visible anomalies from Device.m_rt_env.grav_anomalies (up to 16)
	//   - Calls onPrepareScratch() (e.g. BeginSceneFinalAliasedUse()) ONLY if >= 1 visible
	//   - Copies only the padded union AABB rect sceneRt -> scratchRt via CopyTextureRegion
	//   - Draws instanced lens quads into sceneRt (and stamps Einstein-ring into fgMaskTex.a if active)
	bool RenderMain(
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* scratchRt,
		xrDX12::CDx12RenderTarget* posRt,
		u32 width,
		u32 height,
		xrDX12::CDx12NativeTexture2D* fgMaskTex,
		const std::function<void()>& onPrepareScratch);

	// True PIP / SVP View:
	//   - Uses active SVP camera matrices without touching Main's active lens list or FG mask.
	bool RenderSVP(
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* scratchRt,
		xrDX12::CDx12RenderTarget* posRt,
		u32 width,
		u32 height);

	// True iff RenderMain() actually drew >= 1 gravitational lens this frame
	bool HasActiveMainLensesThisFrame() const { return m_mainActiveLensCount > 0u; }

	// Frame Generation MV Invalidation (runs BEFORE phase_svp_lens_motion so PiP scope MVs win):
	// Replaces distorted background MVs inside active Einstein rings with rigid anomaly-sphere MVs.
	bool InvalidateMotionVectors(
		xrDX12::CDx12NativeTexture2D* fgMvTex,
		xrDX12::CDx12RenderTarget* posRt,
		u32 mvWidth,
		u32 mvHeight);

	// Part B.1: Frame Generation Laser-Fill (rt_fg_hudless[0] + rt_fg_mask -> rt_fg_hudless[1])
	// SM 6.6 Bindless PS using dlss_fg_laser_fill.hlsl. Returns false on shader/device fallback.
	bool DispatchFgLaserFill(
		xrDX12::CDx12NativeTexture2D* srcHudLessTex,
		xrDX12::CDx12NativeTexture2D* fgMaskTex,
		xrDX12::CDx12NativeTexture2D* dstHudLessTex,
		u32 width,
		u32 height,
		bool isHdr10);

	void GetTelemetry(
		bool& outEnabled,
		bool& outShadersReady,
		u32& outVisibleLenses,
		u32& outRenderPasses,
		u32& outFgFillPasses) const;

private:
	CR5GravLensing() = default;
	~CR5GravLensing() { Destroy(); }

	CR5GravLensing(const CR5GravLensing&) = delete;
	CR5GravLensing& operator=(const CR5GravLensing&) = delete;

	// Must match native_grav_lensing.hlsl SGravLensGPU bit-for-bit
	struct alignas(16) SGravLensGPU
	{
		Fvector4 localCenterAndOuterR;
		Fvector4 viewCenterAndFrontZ;
		Fvector4 screenRect;
		Fvector4 params;
	};
	static_assert(sizeof(SGravLensGPU) == 64, "SGravLensGPU must be 64 bytes");

	// Must match native_grav_lensing.hlsl GravLensCB bit-for-bit
	struct alignas(16) SGravLensCB
	{
		Fmatrix      mViewProj;
		Fmatrix      mInvViewProj;
		Fmatrix      mPrevViewProj;

		Fvector4     vCameraPos;
		Fvector4     vCameraFwd;
		Fvector4     vScreenParams;
		Fvector4     vCopyUvBounds;
		Fvector4     vLensConfig;
		u32          vLensCounts[4];

		SGravLensGPU lenses[kMaxVisibleLenses];
	};
	static_assert(sizeof(SGravLensCB) == 1312 && (sizeof(SGravLensCB) % 16) == 0,
		"SGravLensCB must match native_grav_lensing.hlsl GravLensCB");

	// Must match dlss_fg_laser_fill.hlsl FgLaserFillCB bit-for-bit
	struct alignas(16) SFgLaserFillCB
	{
		Fvector4 vScreenParams;
		Fvector4 vFillParams;
	};
	static_assert(sizeof(SFgLaserFillCB) == 32, "SFgLaserFillCB must be 32 bytes");

	bool EnsureLensingShaders();
	bool EnsureFgFillShaders();

	ID3D12PipelineState* GetLensPso(DXGI_FORMAT sceneFmt, DXGI_FORMAT fgMaskFmt) const;
	ID3D12PipelineState* GetMvInvalidatePso() const;
	ID3D12PipelineState* GetFgFillPso(DXGI_FORMAT hudLessFmt) const;

	bool RenderInternal(
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* scratchRt,
		xrDX12::CDx12RenderTarget* posRt,
		u32 width,
		u32 height,
		const Fmatrix& mView,
		const Fmatrix& mProj,
		const Fmatrix& mPrevView,
		const Fmatrix& mPrevProj,
		const Fvector& camPos,
		const Fvector& camFwd,
		xrDX12::CDx12NativeTexture2D* fgMaskTex,
		const std::function<void()>& onPrepareScratch,
		bool isMainView);

	// Lensing shaders (lazy)
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsLens;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psLens;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psLensFgMask;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csInvalidateMv;

	bool              m_lensShadersAttempted = false;
	std::atomic<bool> m_lensShadersReady{ false };
	std::atomic<bool> m_lensShaderFailed{ false };

	// FG laser-fill shaders (lazy)
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsFgFill;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psFgFill;

	bool              m_fgFillShadersAttempted = false;
	std::atomic<bool> m_fgFillShadersReady{ false };
	std::atomic<bool> m_fgFillShaderFailed{ false };

	// Main-thread cached anomalies for selective bDistort suppression during ExtractFrame
	struct SExtractSuppressZone
	{
		Fvector pos;
		float   suppressRadiusSq;
	};
	SExtractSuppressZone m_extractSuppress[IGame_Persistent::kMaxGravAnomalies]{};
	u32                  m_extractSuppressCount = 0u;

	// Render-thread cached Main-view lens CB for CSGravLensInvalidateMV
	SGravLensCB m_mainLensCb{};
	u32         m_mainActiveLensCount = 0u;

	// Lock-free telemetry for r5_info
	std::atomic<u32> m_lastVisibleLenses{ 0u };
	std::atomic<u32> m_renderPasses{ 0u };
	std::atomic<u32> m_fgFillPasses{ 0u };
};

#endif // defined(USE_DX12)
