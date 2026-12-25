#pragma once

// ============================================================================
// xrRenderDX12 — Lightweight Per-Worker Static Shadow Recorder
// ============================================================================
// Records depth-only static opaque MT_NORMAL Fvisual shadow geometry directly
// onto an assigned worker ID3D12GraphicsCommandList* (m_workerCmdLists[0..3])
// across TBB threads for disjoint sun cascades & rain SMAP targets.
//
// Thread-safety invariants:
//   - Workers NEVER touch RCache, CDx12Backend, CDx12PsoCache, CDx12Allocator,
//     or CDx12RenderTarget mutable state.
//   - PrewarmPsos() and UploadViewProjCB() run on the Main/Render thread
//     BEFORE spawning TBB workers.
//   - Each worker operates exclusively on its own command list, its own
//     CDSGraphManager (mapStaticPasses[0]), and its own disjoint SMAP DSV.
//   - Eligible packets recorded by a worker are compacted out of
//     mapStaticPasses[0] so the main-thread fallback renders every non-eligible
//     item (aref, trees, tessellated, custom mod shaders) with ZERO double-draw
//     and ZERO missed-draw.

#if defined(USE_DX12)

#include "dx12_rhi_types.h"

#include <d3d12.h>
#include <cstdint>

class CDSGraphManager;

namespace xrDX12
{
	class CDx12ShadowRecorder
	{
	public:
		struct SPsoSet
		{
			ID3D12RootSignature* rootSig  = nullptr;
			ID3D12PipelineState* psoBack  = nullptr;
			ID3D12PipelineState* psoNone  = nullptr;
			ID3D12PipelineState* psoFront = nullptr;

			bool IsValid() const
			{
				return rootSig != nullptr && psoBack != nullptr && psoNone != nullptr && psoFront != nullptr;
			}
		};

		struct SRecordJob
		{
			ID3D12GraphicsCommandList*  cmdList = nullptr;
			D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle{};
			D3D12_VIEWPORT              viewport{};
			D3D12_RECT                  scissor{};
			D3D12_GPU_VIRTUAL_ADDRESS   cbGpuAddr = 0;
			SPsoSet                     psos{};
			CDSGraphManager*            dsGraph = nullptr;
			bool                        skipHwMeshletVisuals = false;
		};

		struct SRecordStats
		{
			uint32_t draws = 0;
			uint32_t primitives = 0;
			uint32_t vertices = 0;
			uint32_t skipped = 0;
		};

		// Main/Render-thread ONLY: compiles the internal depth-only static shadow VS once
		// and fetches/warms the 3 cull-mode PSOs for dsvFormat from CDx12PsoCache.
		static bool PrewarmPsos(DXGI_FORMAT dsvFormat, SPsoSet& outPsos);

		// Main/Render-thread ONLY: allocates a 256B upload slice and writes transposed viewProj rows for b0.
		static bool UploadViewProjCB(uint32_t frameSlot, const Fmatrix& viewProj, D3D12_GPU_VIRTUAL_ADDRESS& outGpuAddr);

		// Releases cached CPU shader bytecode on renderer shutdown.
		static void Shutdown();

		// Per-frame telemetry (rotated at start of RenderSubmit, accumulated on render thread after TBB join).
		static void BeginFrameTelemetry();
		static void AddFrameTelemetry(uint32_t workerLists, uint32_t draws, uint32_t primitives);
		static void GetLastFrameTelemetry(uint32_t& outWorkerLists, uint32_t& outDraws, uint32_t& outPrimitives);

		// Worker-thread safe: records eligible static opaque MT_NORMAL Fvisual draws onto job.cmdList
		// and compacts recorded packets out of job.dsGraph->RGraph.mapStaticPasses[0].
		SRecordStats RecordStaticOpaque(const SRecordJob& job);
	};
}

#endif // USE_DX12
