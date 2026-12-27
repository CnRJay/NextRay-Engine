#pragma once

// ============================================================================
// xrRenderPC_R5 — Physical CRT Monitors & Psy-Driven 3D PDA Glitch
// (`CR5CrtAnalog`, SM 6.6 Bindless on RootSig B)
// ============================================================================
// Gated strictly under:
//   ps_r4_native_graphics != 0 && ps_r5_pda_crt_glitch != 0
// Zero scratch VRAM allocated and zero GPU passes executed when inactive.
// HDR10 ST.2084 PQ & SDR safe (PSO keyed on rt_ui_pda->GetFormat(), scratch
// recreated automatically on resize or SDR <-> HDR10 format transitions).

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "r5_native_common.h"

#include <atomic>
#include <cstdint>
#include <memory>

class CR5CrtAnalog
{
public:
	static CR5CrtAnalog& Instance();

	// True iff native graphics, r5_pda_crt_glitch, and DX12 SM6.6 bindless are ready
	bool IsEnabled() const;

	// True iff CR5CrtAnalog owns 3D PDA psy glitching this frame (suppresses legacy pda_overlay.ps glitch)
	bool IsHandlingPdaGlitch() const;

	// Post-processes rt_ui_pda in-place (rt_ui_pda -> lazy scratch -> rt_ui_pda)
	// immediately after RenderToTarget(rtPDA) finishes copying 3D PDA UI.
	// Always leaves pdaRt in ShaderResourcePS on return.
	bool ApplyToPdaRt(xrDX12::CDx12RenderTarget* pdaRt);

	// Releases scratch texture lazily if feature is toggled off at runtime
	void ReleaseScratchIfDisabled();

	// Lifecycle hooks
	void OnResize();
	void OnDeviceReset();
	void OnLevelUnload();
	void Destroy();

	// Monotonic wall-clock time (seconds, wrapped modulo 3600s for float32 precision)
	static float GetMonotonicClockSeconds();

	void GetTelemetry(
		bool& outEnabled,
		bool& outShadersReady,
		bool& outScratchValid,
		u32& outScratchW,
		u32& outScratchH,
		float& outLastPsy,
		u32& outPasses) const;

private:
	CR5CrtAnalog() = default;
	~CR5CrtAnalog() { Destroy(); }

	CR5CrtAnalog(const CR5CrtAnalog&) = delete;
	CR5CrtAnalog& operator=(const CR5CrtAnalog&) = delete;

	// Must match r5_crt_analog.hlsl CrtAnalogCB bit-for-bit (48 bytes, 16-byte aligned)
	struct alignas(16) SCrtAnalogCB
	{
		float screenParams[4]; // x=width, y=height, z=1/width, w=1/height
		float crtParams[4];    // x=psyInfluence [0..1], y=intensity [0..2], z=scanlines [0..1], w=timeSec
		float hdrParams[4];    // x=isPqRec2020 (0/1), y=paperWhiteNits, z=pdaDisplayFactor, w=frameSeed
	};
	static_assert(sizeof(SCrtAnalogCB) == 48, "SCrtAnalogCB must be 48 bytes");

	bool                 EnsureShaders();
	bool                 EnsureScratch(u32 width, u32 height, DXGI_FORMAT format);
	ID3D12PipelineState* GetPso(DXGI_FORMAT rtvFmt) const;

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vs;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_ps;
	xrDX12::CDx12NativeTexture2D               m_scratch;

	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shadersFailed{ false };
	std::atomic<bool> m_appliedToPdaThisFrame{ false };

	u32                m_frameSeed = 0u;
	std::atomic<u32>   m_passes{ 0u };
	std::atomic<float> m_lastPsy{ 0.0f };
};

#endif // defined(USE_DX12)
