#pragma once

#if defined(USE_DX12)

// ============================================================================
// xrRenderPC_R5 — Physical GPU Gas-Mask / Visor Contact-Angle Droplets
//   (CVisorRainDX12, SM 6.6 Bindless on RootSig B, rallybench physics)
// ============================================================================
// Replaces static looping gas-mask droplet overlays with GPU contact-angle
// hysteresis droplets (up to 8,192 drops in mm pane space), 6 mm spatial
// linked-list grid, larger-claims-smaller merging, head-turn inertial sway,
// analytic wiper-blade sweep, half-res RGBA16F refraction map, and full-res
// two-interface Snell refraction (IOR = 1.333) + TIR rim composite.

#include "r5_native_common.h"

#include <atomic>
#include <cstdint>
#include <memory>

class CVisorRainDX12
{
public:
	static constexpr u32   kMaxVisorDrops = 8192u; // Strictly < 65535 (16-bit owner-packing ceiling)
	static constexpr u32   kMaxGridW      = 64u;
	static constexpr u32   kMaxGridH      = 32u;
	static constexpr u32   kMaxGridCells  = kMaxGridW * kMaxGridH; // 2048
	static constexpr float kPaneHeightMm  = 100.0f;
	static constexpr float kCellSizeMm    = 6.0f;

	// Exact 32-byte GPU match with HLSL SVisorMotionGPU
	struct alignas(16) SVisorMotionGPU
	{
		Fvector4 velTail; // xy = (vx, vy) mm/s, zw = (tailX, tailY) mm
		Fvector4 state;   // x = runDist, y = nextBeadDist, z = kick, w = seed
	};
	static_assert(sizeof(SVisorMotionGPU) == 32, "SVisorMotionGPU must be exactly 32 bytes");

	// Exact 32-byte GPU match with HLSL SVisorExchangeGPU
	struct alignas(16) SVisorExchangeGPU
	{
		u32 ownerClaim;
		u32 receivedVolFixed;
		u32 receivedMomXPos;
		u32 receivedMomXNeg;
		u32 receivedMomYPos;
		u32 receivedMomYNeg;
		u32 receivedCount;
		u32 beadClaimLock;
	};
	static_assert(sizeof(SVisorExchangeGPU) == 32, "SVisorExchangeGPU must be exactly 32 bytes");

	static CVisorRainDX12& Instance();

	// Enabled & hardware/shader capable (returns false if disabled or shader/device error)
	bool IsEnabled() const;
	bool IsShaderReady() const { return m_shadersReady.load(std::memory_order_acquire); }
	bool IsActiveThisFrame() const { return m_activeThisFrame.load(std::memory_order_relaxed); }

	// Run simulation (unless paused) + half-res refraction map + full-res Snell composite
	// onto dstRt from srcRt at display resolution (width x height).
	// Returns true when dstRt was composited and caller MUST call post_commit(dstRt) and skip legacy drops.
	// Returns false when inactive (completely dry) OR on error (check IsEnabled() to distinguish error fallback).
	bool Render(ref_rt& srcRtRef, ref_rt& dstRtRef, u32 width, u32 height);

	// Called when ps_r2_mask_control.x <= 0 (gas mask removed) so old drops never pop back later
	void OnMaskRemoved();

	// Lifecycle hooks
	void OnLevelUnload();
	void OnResize();
	void OnDeviceReset();
	void Destroy();

	void GetTelemetry(
		bool&  outEnabled,
		bool&  outActive,
		bool&  outShadersReady,
		u32&   outLastSubsteps,
		float& outWiperProgress,
		u32&   outRenderPasses) const;

private:
	CVisorRainDX12() = default;
	~CVisorRainDX12() { Destroy(); }

	CVisorRainDX12(const CVisorRainDX12&) = delete;
	CVisorRainDX12& operator=(const CVisorRainDX12&) = delete;

	// Exact 160-byte binary parity with HLSL SVisorCB
	struct alignas(16) SVisorCB
	{
		Fvector4 vPaneParams;
		Fvector4 vScreenParams;
		Fvector4 vHalfParams;
		Fvector4 vSimParams;
		Fvector4 vAccelParams;
		Fvector4 vControlParams;
		Fvector4 vLightDir;
		Fvector4 vLightColor;
		Fvector4 vHemiColor;
		u32      vGridParams[4];
	};
	static_assert(sizeof(SVisorCB) == 160, "SVisorCB must be exactly 160 bytes");

	bool EnsureShaders();
	bool EnsureBuffers();
	bool EnsureRefractMap(u32 width, u32 height);
	ID3D12PipelineState* GetCompositePso(DXGI_FORMAT rtvFmt);
	void ResetSimulationState();

	// Persistent GPU buffers (lazy-allocated on first use)
	xrDX12::CDx12NativeBuffer    m_headBuf;      // 8192 x 16 B (float4)
	xrDX12::CDx12NativeBuffer    m_motionBuf;    // 8192 x 32 B (SVisorMotionGPU)
	xrDX12::CDx12NativeBuffer    m_exchangeBuf;  // 8192 x 32 B (SVisorExchangeGPU)
	xrDX12::CDx12NativeBuffer    m_cellHeadsBuf; // 2048 x 4 B  (int)
	xrDX12::CDx12NativeBuffer    m_cellNextBuf;  // 8192 x 4 B  (int)
	xrDX12::CDx12NativeTexture2D m_refractMapTex;

	u32 m_refractHalfW = 0;
	u32 m_refractHalfH = 0;

	// SM 6.6 DXIL shader modules
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csClear;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csBirths;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csGridInsert;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csTouch;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csDrain;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csMove;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSplatRefract;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsComposite;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psComposite;

	// State flags
	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };
	bool              m_buffersReady = false;
	bool              m_needReset = true;

	// Droplet persistence & analytic wiper sweep tracking
	float             m_activeDropTime = 0.0f;
	float             m_wiperProgress = 1.0f;
	float             m_wiperCooldown = 0.0f;
	float             m_prevDropsControl = 0.0f;
	float             m_wipeDropAccum = 0.0f;
	bool              m_prevDropsValid = false;

	// Camera / head-turn kinematics tracking
	Fvector           m_prevCamPos{ 0.f, 0.f, 0.f };
	Fvector           m_prevCamDir{ 0.f, 0.f, 1.f };
	Fvector           m_prevCamRight{ 1.f, 0.f, 0.f };
	Fvector           m_prevCamUp{ 0.f, 1.f, 0.f };
	Fvector           m_prevCamVel{ 0.f, 0.f, 0.f };
	Fvector2          m_prevAngVel{ 0.f, 0.f };
	bool              m_prevCamValid = false;

	u32               m_substepCounter = 0;

	// Lock-free telemetry (read by r5_info on main/console thread)
	std::atomic<bool>  m_activeThisFrame{ false };
	std::atomic<float> m_wiperProgressTelemetry{ 1.0f };
	std::atomic<u32>   m_lastSubsteps{ 0 };
	std::atomic<u32>   m_renderPasses{ 0 };
};

#endif // USE_DX12
