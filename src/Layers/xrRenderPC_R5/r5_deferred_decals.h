#pragma once

// ============================================================================
// xrRenderPC_R5 — Native DX12 Compute Deferred Static Decals (SM 6.6 Bindless)
//   Replaces CPU polygon-clipped static wallmarks (CDB::box_query + RecurseTri)
//   with a 1024-slot GPU ring buffer + 16x16 tiled compute pass writing
//   in-place into rt_Color UAV (typed UAV load/store, preserving gloss &
//   Atmos 2.69 PBR LSB2 material codes).
// ============================================================================

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRender/Shader.h"

#include <atomic>
#include <memory>
#include <vector>

namespace CDB { class TRI; }

class CDeferredDecalsDX12
{
public:
	static constexpr u32 MAX_DEFERRED_DECALS = 1024u;

	static constexpr u32 kFlagBlood        = 1u << 0;
	static constexpr u32 kFlagDitherCutout = 1u << 1;
	static constexpr u32 kFlagSkipFlora    = 1u << 2;

	struct SDecalGPU
	{
		Fvector posWorld;     float radius;
		Fvector normalWorld;  float depthExtent;
		Fvector tangentWorld; u32   texSrvIndex;
		float   timeStart;    float timeEnd;
		u32     flags;        float fadeDistSqr;
	};
	static_assert(sizeof(SDecalGPU) == 64, "SDecalGPU must be exactly 64 bytes");

	static CDeferredDecalsDX12& Instance();

	bool IsEnabled() const;
	bool IsShaderReady() const { return m_shaderReady.load(std::memory_order_acquire); }

	// Thread-safe (may be called from physics / main thread).
	// Returns true if accepted (or intentionally skipped as degenerate/disabled);
	// returns false if texture/SRV is unavailable so caller can fall back to legacy WallmarksEngine.
	bool AddDecal(
		const CDB::TRI* pTri,
		const Fvector* pVerts,
		const Fvector& contact_point,
		ref_shader hShader,
		float sz,
		float ttl,
		bool ignore_opt,
		float rotation);

	void Dispatch(
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* colRt,
		xrDX12::CDx12RenderTarget* mvRt,
		ID3DDepthStencilView* depthDsv,
		u32 width,
		u32 height,
		bool isSVP);

	void Clear();
	void OnDeviceReset();
	void Destroy();

	void GetTelemetry(bool& outEnabled, bool& outShaderReady, bool& outTypedUav, u32& outActiveCount, u32& outDispatches) const;

private:
	CDeferredDecalsDX12() = default;
	~CDeferredDecalsDX12() { Destroy(); }

	CDeferredDecalsDX12(const CDeferredDecalsDX12&) = delete;
	CDeferredDecalsDX12& operator=(const CDeferredDecalsDX12&) = delete;

	struct SDecalSlot
	{
		SDecalGPU   gpu{};
		ref_shader  shader;
		ref_texture tex;
		u64         seq = 0;
		bool        active = false;
	};

	struct SDeferredDecalFrameCB
	{
		Fmatrix  mView;
		Fmatrix  mInvView;
		Fvector4 vProjParams;   // x = P00, y = P11, z = P20, w = P21
		Fvector4 vScreenParams; // x = W, y = H, z = 1/W, w = 1/H
	};
	static_assert(sizeof(SDeferredDecalFrameCB) == 160, "SDeferredDecalFrameCB size mismatch");

	struct SDeferredDecalPassCB
	{
		u32   decalCount;
		float timeNow;
		u32   isSVP;
		u32   isAtmosPbr;
		float bloodScale;
		float bloodAlphaScale;
		float maxRange;
		u32   pad;
	};
	static_assert(sizeof(SDeferredDecalPassCB) == 32, "SDeferredDecalPassCB size mismatch");

	void DetectEcosystem();
	bool EnsureResources();
	u32  ExpireAndCompactLocked(float timeNow, bool& outNeedUpload, u64& outStagedSeq);

	mutable xrCriticalSection                  m_lock;
	SDecalSlot                                 m_slots[MAX_DEFERRED_DECALS]{};
	u32                                        m_writeCursor = 0;
	u64                                        m_nextSeq = 1;
	u32                                        m_activeCount = 0;
	bool                                       m_dirty = false;
	bool                                       m_uploadedOnce = false;
	std::vector<SDecalGPU>                     m_uploadStaging;

	xrDX12::CDx12NativeBuffer                  m_decalBuf;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csDecals;
	bool                                       m_shaderAttempted = false;
	std::atomic<bool>                          m_shaderReady{ false };
	std::atomic<bool>                          m_shaderFailed{ false };
	std::atomic<bool>                          m_ecosystemDetected{ false };
	std::atomic<bool>                          m_isAtmos{ false };
	std::atomic<u32>                           m_dispatchesTotal{ 0 };
};
