#pragma once

// ============================================================================
// xrRenderPC_R5 — Wave 5.4a (Part E.3a): Unified SDR Tonemapper & HDR10
// Visual Calibration Pass (SM 6.6 Bindless on RootSig B)
// ============================================================================

#if defined(USE_DX12)

#include "r5_native_common.h"

#include <atomic>
#include <memory>

class CR5NativeTonemap
{
public:
	static CR5NativeTonemap& Instance();

	// Scans $game_shaders$/r3/combine_2_naa.ps for `@nextray_linear_out`.
	// Re-evaluated on device reset / shader reload (never a permanent static).
	bool Combine2SupportsLinearOut();
	void InvalidateCombine2Check();

	// Returns true when SM 6.6 bindless tonemapper shaders are compiled and
	// combine_2_naa.ps supports linear/un-tonemapped output for SDR mode.
	bool IsReadyForSdrTonemap();

	// Applies r4_tonemap_mode (1=AgX, 2=AgX Punchy, 3=Khronos PBR Neutral, 4=ACES 2.0)
	// from srcRt directly to the current swapchain backbuffer (when phase_pp is skipped).
	bool ApplySdrTonemapToBackBuffer(xrDX12::CDx12RenderTarget* srcRt, u32 width, u32 height, int tonemapMode);

	// Applies r4_tonemap_mode from srcRt into dstRt (when phase_pp follows).
	bool ApplySdrTonemapToRt(xrDX12::CDx12RenderTarget* srcRt, xrDX12::CDx12RenderTarget* dstRt,
		u32 width, u32 height, int tonemapMode);

	// Renders the split HDR10 visual calibration checkerboard (r4_hdr10_calibrate 1)
	// directly onto the active HDR10 backbuffer in BT.2020 ST.2084 PQ.
	bool RenderHdr10Calibration(u32 width, u32 height);

	void OnDeviceReset();
	void Destroy();

private:
	CR5NativeTonemap() = default;

	bool                 EnsureShaders();
	ID3D12PipelineState* GetTonemapPso(DXGI_FORMAT rtvFmt) const;
	ID3D12PipelineState* GetCalibratePso(DXGI_FORMAT rtvFmt) const;

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsTonemap;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psTonemap;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psCalibrate;

	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shadersFailed{ false };

	bool m_combine2Checked = false;
	bool m_combine2HasLinearOut = false;
	u32  m_frameSeed = 0u;
};

#endif // USE_DX12
