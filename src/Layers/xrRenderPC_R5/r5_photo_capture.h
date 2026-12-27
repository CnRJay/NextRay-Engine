#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_rt.h"
#include "../xrRenderDX12/dx12_shader.h"
#include "../../xrEngine/Render.h"

#include <atomic>
#include <memory>
#include <mutex>

// ============================================================================
// CR5PhotoCapture — DX12 Multi-Frame Converged Photo Mode Accumulation
// & Zero-Dependency Linear HDR OpenEXR 2.0 (.exr) + Converged PNG Exporter
// ============================================================================
// - Zero idle VRAM: FP32 accumulation textures (R32G32B32A32_FLOAT) and the
//   backbuffer copy staging texture are allocated ONLY when a capture starts
//   and immediately released after export or cancellation.
// - Thread-safe Main/Render handoff: paths are resolved on the caller thread
//   and written via Win32 file I/O post-Present (matching r5_screenshot.cpp).
// ============================================================================

class CR5PhotoCapture
{
public:
	static CR5PhotoCapture& Instance();

	bool BeginCapture(u32 sampleCount, IRender_interface::EPhotoCaptureFormat format);
	void CancelCapture();

	bool IsCapturing() const { return m_active.load(std::memory_order_acquire); }
	bool WantsLinearCapture() const;
	bool WantsDisplayCapture() const;
	void GetProgress(u32& outCurrent, u32& outTotal) const;
	bool ConsumeResult(string512& outStatusMsg);

	// Called inside CRenderTarget::phase_combine() before tonemapping (linear HDR scene)
	void AccumulateLinear(xrDX12::CDx12RenderTarget* srcRt, u32 displayW, u32 displayH, bool srcIsGammaEncoded);

	// Called inside CRenderTarget::phase_combine() after tonemapping/phase_pp & BEFORE 2D UI / ImGui
	void AccumulateDisplayFromBackBuffer(u32 displayW, u32 displayH, bool isHdr10Pq);

	// Called in dxRenderDeviceRender::End() right after EndFrameAndPresent()
	void OnPostPresent();

	void OnDeviceResetBegin();
	void OnLevelUnload();
	void Destroy();

private:
	CR5PhotoCapture() = default;
	~CR5PhotoCapture() = default;

	bool EnsureShader();
	ID3D12PipelineState* GetAccumPso() const;
	bool EnsureLinearCaptureTexture(u32 width, u32 height, bool& outResetAccum);
	bool EnsureDisplayCaptureTextures(u32 width, u32 height, DXGI_FORMAT backbufferFmt, bool& outResetAccum);
	void ReleaseCaptureTextures(uint64_t retireFenceValue);
	void DispatchAccum(ID3D12GraphicsCommandList* cmd, u32 srcSrvIdx, xrDX12::CDx12RenderTarget& accumRt,
		u32 width, u32 height, u32 sampleIdx, u32 flags);
	void PublishResult(const char* msg);

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csAccum;
	bool m_shaderAttempted = false;
	std::atomic<bool> m_shaderReady{ false };
	std::atomic<bool> m_shaderFailed{ false };

	mutable std::mutex m_mutex;
	std::atomic<bool> m_active{ false };
	std::atomic<bool> m_exportInFlight{ false };
	std::atomic<u32>  m_capturedSamples{ 0u };
	std::atomic<u32>  m_targetSamples{ 0u };
	std::atomic<u32>  m_format{ 0u };
	u64  m_captureGen = 0u;
	u64  m_frameCaptureGen = 0u;
	bool m_capturedLinearThisFrame = false;
	bool m_capturedDisplayThisFrame = false;
	bool m_cancelRequested = false;

	xr_string m_basePathNoExt;
	u32 m_linearW = 0u;
	u32 m_linearH = 0u;
	u32 m_displayW = 0u;
	u32 m_displayH = 0u;
	DXGI_FORMAT m_allocBackbufferFmt = DXGI_FORMAT_UNKNOWN;

	xrDX12::CDx12RenderTarget m_linearAccumTex;
	xrDX12::CDx12RenderTarget m_displayAccumTex;
	xrDX12::CDx12RenderTarget m_displaySampleTex;

	bool      m_hasResult = false;
	string512 m_resultMsg{};
};

#endif // defined(USE_DX12)
