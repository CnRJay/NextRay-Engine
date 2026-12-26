#pragma once

#if defined(USE_DX12)

#include "r5_rain_bake_core.h"
#include "../xrRenderDX12/dx12_native_rhi.h"

#include <tbb/task_group.h>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

// ============================================================================
// CRainBakeManagerDX12 — Level-Load Priority-Flood Puddle + Roof-Edge Baker
// ============================================================================
// Lifecycle:
//   1. CMeshletManagerDX12::BuildFromVisuals copies static non-landscape opaque
//      roof-candidate triangles synchronously BEFORE FreeCaptureData() and hands
//      them to SetRoofCandidates(...).
//   2. CRender::level_Load calls BeginLevelBake() right after b_loaded = TRUE,
//      synchronizing CDB::MODEL on the main thread and launching a cancelable
//      background TBB task (.nrrc disk cache or bake) when r5_rt_rain is enabled.
//      If toggled ON mid-level, EnsureBakeStartedIfEnabled() kicks it off safely
//      from CRender::ExtractFrame() on the main thread.
//   3. On the DX12 Render Thread, EnsureGpuResourcesUploaded(cmd) lazily uploads
//      m_puddleMapTex (RGBA16F) and m_roofEdgesBuf (StructuredBuffer) with zero stall.
//   4. CRender::level_Unload (even when !b_loaded) and CRender::destroy ALWAYS call
//      UnloadLevel()/Destroy() which flushes the Render Thread, sets m_cancelBake,
//      waits on m_bakeTasks, and releases GPU resources before ObjectSpace tears down.

class CRainBakeManagerDX12
{
public:
	using SRoofCandidateTri   = nextray::rain_bake::SRoofCandidateTri;
	using SRoofEdgeEmitter    = nextray::rain_bake::SRoofEdgeEmitter;
	using SRainBakeGridHeader = nextray::rain_bake::SRainBakeGridHeader;
	using SRainBakeResult     = nextray::rain_bake::SRainBakeResult;

	static CRainBakeManagerDX12& Instance();

	// Stage owned static non-landscape opaque roof candidates (called synchronously before FreeCaptureData)
	void SetRoofCandidates(std::vector<SRoofCandidateTri>&& candidates);

	// Launch cancelable background TBB bake (or load .nrrc cache).
	// Must be called on the main thread after CObjectSpace::Load and b_loaded = TRUE.
	void BeginLevelBake(bool forceRebake = false);

	// Called on the main thread in CRender::ExtractFrame() so toggling r5_rt_rain 0->1
	// or r4_native_graphics 0->1 mid-level kicks off the bake cleanly.
	void EnsureBakeStartedIfEnabled();

	// Force a fresh rebake for the currently loaded level (bypasses .nrrc cache read)
	void ForceRebakeCurrentLevel();

	// Cancel any in-flight TBB bake, wait for completion, and release GPU resources.
	// Safe to call multiple times; MUST run before CObjectSpace destroys CDB::MODEL.
	void UnloadLevel();
	void Destroy();

	// Lazily upload completed CPU bake result to GPU resources on the DX12 Render Thread.
	bool EnsureGpuResourcesUploaded(ID3D12GraphicsCommandList* cmd);

	// Read-only state & GPU bindings for Part A-3 (3D Ray-Traced Rain & Puddles)
	bool IsReady() const { return m_gpuUploaded.load(std::memory_order_acquire) && m_puddleMapTex.IsValid(); }
	bool IsBaking() const { return m_bakeInFlight.load(std::memory_order_acquire); }
	bool HasPendingUpload() const
	{
		return m_bakeComplete.load(std::memory_order_acquire) && !m_gpuUploaded.load(std::memory_order_acquire);
	}

	xrDX12::SDescriptorIndex       GetPuddleMapSrv() const { return m_puddleMapTex.GetSrv(); }
	xrDX12::SDescriptorIndex       GetRoofEdgesSrv() const { return m_roofEdgesBuf.GetSrv(); }
	xrDX12::CDx12NativeTexture2D&  GetPuddleMapTex() { return m_puddleMapTex; }
	xrDX12::CDx12NativeBuffer&     GetRoofEdgesBuf() { return m_roofEdgesBuf; }
	u32                            GetRoofEdgeCount() const { return m_roofEdgeCount; }
	Fvector2                       GetGridOrigin() const { return Fvector2{ m_grid.originX, m_grid.originZ }; }
	float                          GetGridCellSize() const { return m_grid.cellSize; }
	void                           GetGridSize(u32& outW, u32& outH) const { outW = m_grid.width; outH = m_grid.height; }
	const SRainBakeGridHeader&     GetGridHeader() const { return m_grid; }

	void GetTelemetry(
		bool& outReady,
		bool& outBaking,
		bool& outCacheHit,
		u32&  outWidth,
		u32&  outHeight,
		float& outCellSize,
		u32&  outRoofEdges,
		u32&  outBakeMs) const;

private:
	CRainBakeManagerDX12() = default;
	~CRainBakeManagerDX12() { Destroy(); }

	CRainBakeManagerDX12(const CRainBakeManagerDX12&) = delete;
	CRainBakeManagerDX12& operator=(const CRainBakeManagerDX12&) = delete;

	void CancelAndWaitBake();
	void ReleaseGpuResources();

	// Async task coordination
	tbb::task_group   m_bakeTasks;
	std::atomic<bool> m_cancelBake{ false };
	std::atomic<bool> m_bakeInFlight{ false };
	std::atomic<bool> m_bakeComplete{ false };
	std::atomic<bool> m_gpuUploaded{ false };

	// Staged roof triangles copied before FreeCaptureData() (retained for late toggles & rebake until UnloadLevel)
	std::vector<SRoofCandidateTri> m_stagedRoofCandidates;
	bool                           m_levelLoaded = false;
	bool                           m_bakeStarted = false;

	// Completed CPU result awaiting GPU upload (protected by m_resultMutex)
	std::mutex      m_resultMutex;
	SRainBakeResult m_pendingResult;

	// Active GPU resources & published grid metadata (written on Render Thread before m_gpuUploaded=true)
	SRainBakeGridHeader           m_grid{};
	u32                           m_roofEdgeCount = 0;
	xrDX12::CDx12NativeTexture2D  m_puddleMapTex;
	xrDX12::CDx12NativeBuffer     m_roofEdgesBuf;

	// Telemetry
	std::atomic<bool> m_lastCacheHit{ false };
	std::atomic<u32>  m_lastBakeMs{ 0 };
};

#endif // USE_DX12
