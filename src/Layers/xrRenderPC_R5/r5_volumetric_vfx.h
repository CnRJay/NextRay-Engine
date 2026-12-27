#pragma once

// ============================================================================
// xrRenderPC_R5 — Wave 5.3e (Part D.4):
//   - HollywoodFX-Safe Volumetric Explosions (Mode 1 `erf` shock-flash,
//     Mode 2 displaced-lobe billowing airburst fireball)
//   - `openember` Blackbody Campfire & Burner Fire Plumes (256x1 Planck LUT)
//   - 60 Hz `FireyJS` Rain-Quenched Spreading Brush Fire (4x 128x128 RGBA16F)
//   - 3DSS-Safe Thermal Signatures into rt_Heat.rgb (MAX blend, 0 when cold)
// ============================================================================
// Gated strictly under:
//   ps_r4_native_graphics != 0 && ps_r5_vfx_volumetric_mode != 0
// Zero VRAM allocated and zero GPU passes executed when disabled or inactive.

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "r5_native_common.h"
#include "../../xrEngine/IGame_Persistent.h"

#include <atomic>
#include <cstdint>
#include <memory>

class CR5VolumetricVfx
{
public:
	static constexpr u32 kMaxProxies     = 32u;
	static constexpr u32 kMaxBrushSimSlots = 4u;

	static CR5VolumetricVfx& Instance();

	// Lifecycle hooks
	void Destroy();
	void OnDeviceReset();
	void OnResize();
	void OnLevelUnload();

	// True iff master native switch, Part D.4 cvars, and DX12 SM6.6 allow volumetric VFX
	bool IsEnabled() const;

	// Slot 3b+ (Main View, pre-upscale HDR linear rt_Generic_0, BEFORE AccumulateUpscalerReactiveDelta):
	//   - Advances 60 Hz FireyJS brush-fire simulation once per frame (when active)
	//   - Renders volumetric explosions, openember campfire/burner plumes, and brush fire patches
	//   - Optionally stamps 3DSS-safe thermal signatures into rt_Heat.rgb via MAX blend
	// Returns true iff at least 1 volumetric draw wrote to sceneRt (caller MUST set gen0_dirty = true!).
	bool RenderMain(
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* heatRt,
		xrDX12::CDx12RenderTarget* posRt,
		u32 width,
		u32 height);

	// Slot 3b+ (True PIP / SVP View):
	//   - Renders using active SVP viewport matrices without stepping FireyJS sim or mutating Main state.
	bool RenderSVP(
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* heatRt,
		xrDX12::CDx12RenderTarget* posRt,
		u32 width,
		u32 height,
		const Fmatrix& mView,
		const Fmatrix& mProj);

	void GetTelemetry(
		bool& outEnabled,
		bool& outShadersReady,
		u32& outLastExplosions,
		u32& outLastFires,
		u32& outLastBrushFires,
		u32& outSimSlotsActive,
		u32& outRenderPasses) const;

private:
	CR5VolumetricVfx() = default;
	~CR5VolumetricVfx() { Destroy(); }

	CR5VolumetricVfx(const CR5VolumetricVfx&) = delete;
	CR5VolumetricVfx& operator=(const CR5VolumetricVfx&) = delete;

	// Must match native_volumetric_vfx.hlsl SVolVfxProxyGPU bit-for-bit
	struct alignas(16) SVolVfxProxyGPU
	{
		Fvector4 worldPosAndRadius;
		Fvector4 normalAndHeight;
		Fvector4 screenRect;
		Fvector4 timingAndEnergy;
		Fvector4 extraParams;
	};
	static_assert(sizeof(SVolVfxProxyGPU) == 80, "SVolVfxProxyGPU must be 80 bytes");

	// Must match native_volumetric_vfx.hlsl VolVfxCB bit-for-bit
	struct alignas(16) SVolVfxCB
	{
		Fmatrix         mViewProj;
		Fmatrix         mInvViewProj;

		Fvector4        vCameraPos;
		Fvector4        vCameraFwd;
		Fvector4        vScreenParams;
		Fvector4        vWindParams;
		Fvector4        vVfxTuning;
		u32             vCounts[4];

		SVolVfxProxyGPU proxies[kMaxProxies];
	};
	static_assert(sizeof(SVolVfxCB) == 2784 && (sizeof(SVolVfxCB) % 16) == 0,
		"SVolVfxCB must match native_volumetric_vfx.hlsl VolVfxCB");

	bool EnsureShaders();
	bool EnsureBlackbodyLut(ID3D12GraphicsCommandList* cmd);
	bool EnsureBrushSimResources(ID3D12GraphicsCommandList* cmd);
	void ResetBrushSimSlots();
	void ReleaseGpuResources();

	ID3D12PipelineState* GetComputePso(const xrDX12::CDx12ShaderModule* cs) const;
	ID3D12PipelineState* GetVfxPso(
		const xrDX12::CDx12ShaderModule* ps,
		DXGI_FORMAT sceneFmt,
		DXGI_FORMAT heatFmt,
		uint64_t salt) const;

	void UpdateBrushFireSimulation(
		ID3D12GraphicsCommandList* cmd,
		const Fvector& camPos,
		const Fvector& camFwd,
		float timeGlobal,
		float dtSec,
		const Fvector4& windParams,
		float quenchScale);

	bool RenderInternal(
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* heatRt,
		xrDX12::CDx12RenderTarget* posRt,
		u32 width,
		u32 height,
		const Fmatrix& mView,
		const Fmatrix& mProj,
		const Fvector& camPos,
		const Fvector& camFwd,
		bool isMainView);

	// Shaders (lazy)
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csBuildLut;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSimBrush;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsQuad;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psExplosion;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psExplosionHeat;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psFire;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psFireHeat;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psBrush;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psBrushHeat;

	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };

	// Lazy GPU textures (0 VRAM when inactive)
	xrDX12::CDx12NativeTexture2D m_blackbodyLutTex; // 256x1 RGBA16F (800K -> 3500K Planckian LUT)
	bool                         m_lutBuilt = false;

	xrDX12::CDx12NativeTexture2D m_brushSimTex[2];  // 256x256 RGBA16F ping-pong (4x 128x128 FireyJS quadrants)
	u32                          m_brushSimIdx = 0u;
	u32                          m_brushSlotSeed[kMaxBrushSimSlots]{ 0u, 0u, 0u, 0u };
	bool                         m_brushSlotNeedsReset[kMaxBrushSimSlots]{ true, true, true, true };
	float                        m_brushAccumSec = 0.0f;

	// Lock-free telemetry for r5_info
	std::atomic<u32> m_lastExplosions{ 0u };
	std::atomic<u32> m_lastFires{ 0u };
	std::atomic<u32> m_lastBrushFires{ 0u };
	std::atomic<u32> m_lastSimSlots{ 0u };
	std::atomic<u32> m_renderPasses{ 0u };
};

#endif // defined(USE_DX12)
