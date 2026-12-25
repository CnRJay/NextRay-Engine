#include "stdafx.h"

#if defined(USE_DX12)

#include "dx12_shadow_recorder.h"
#include "dx12_allocator.h"
#include "dx12_pso_cache.h"
#include "dx12_shader.h"
#include "dx12_state.h"
#include "dx12_state_compat.h"
#include "../xrRender/r__dsgraph_manager.h"
#include "../xrRender/FVisual.h"
#include "../xrRender/SH_Atomic.h"
#include "../xrRender/Shader.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <vector>

namespace xrDX12
{
	namespace
	{
		// Minimal depth-only static world-space shadow vertex shader using explicit float4 rows
		// (immune to HLSL matrix packing conventions; bound at ModCompat Root Param 0 = VS b0).
		static const char kShadowStaticVsSource[] =
			"cbuffer ShadowPassCB : register(b0)\n"
			"{\n"
			"    float4 m_wvp0;\n"
			"    float4 m_wvp1;\n"
			"    float4 m_wvp2;\n"
			"    float4 m_wvp3;\n"
			"};\n"
			"float4 main(float3 P : POSITION) : SV_Position\n"
			"{\n"
			"    float4 p = float4(P, 1.0f);\n"
			"    return float4(dot(m_wvp0, p), dot(m_wvp1, p), dot(m_wvp2, p), dot(m_wvp3, p));\n"
			"}\n";

		static const D3D12_INPUT_ELEMENT_DESC kPosOnlyInputElem = {
			"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,
			D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0
		};

		std::unique_ptr<CDx12ShaderModule> g_shadowStaticVs;
		bool                               g_shadowStaticVsAttempted = false;

		std::atomic<uint32_t> g_curWorkerLists{ 0 };
		std::atomic<uint32_t> g_curDraws{ 0 };
		std::atomic<uint32_t> g_curPrimitives{ 0 };
		std::atomic<uint32_t> g_lastWorkerLists{ 0 };
		std::atomic<uint32_t> g_lastDraws{ 0 };
		std::atomic<uint32_t> g_lastPrimitives{ 0 };

		struct SShadowCbData
		{
			float r0[4];
			float r1[4];
			float r2[4];
			float r3[4];
		};

		struct SDrawEntry
		{
			uint8_t                   cullSlot = 0; // 0 = BACK, 1 = NONE, 2 = FRONT
			uint32_t                  vbStride = 0;
			D3D12_GPU_VIRTUAL_ADDRESS vbAddr = 0;
			uint32_t                  vbSize = 0;
			D3D12_GPU_VIRTUAL_ADDRESS ibAddr = 0;
			uint32_t                  ibSize = 0;
			uint32_t                  indexCount = 0;
			uint32_t                  startIndex = 0;
			int32_t                   baseVertex = 0;
			uint32_t                  vertexCount = 0;
		};

		bool EnsureShadowStaticVs()
		{
			if (g_shadowStaticVs && g_shadowStaticVs->IsValid())
				return true;
			if (g_shadowStaticVsAttempted)
				return false;
			g_shadowStaticVsAttempted = true;

			auto vs = std::make_unique<CDx12ShaderModule>();
			if (!vs->CompileFXC("dx12_mt_shadow_static.vs", kShadowStaticVsSource,
				sizeof(kShadowStaticVsSource) - 1, "main", EShaderStage::Vertex))
			{
				Msg("! [DX12-MTShadow] Failed to compile internal static shadow VS: %s", vs->GetErrors().c_str());
				return false;
			}
			g_shadowStaticVs = std::move(vs);
			return true;
		}

		ID3D12PipelineState* GetOrBuildShadowPso(ID3D12RootSignature* rootSig, DXGI_FORMAT dsvFormat, D3D12_CULL_MODE cullMode)
		{
			if (!rootSig || !g_shadowStaticVs || !g_shadowStaticVs->IsValid() || dsvFormat == DXGI_FORMAT_UNKNOWN)
				return nullptr;

			SPipelineStateDesc st = SPipelineStateDesc::Default();
			st.rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
			st.rasterizer.CullMode = cullMode;
			st.rasterizer.FrontCounterClockwise = FALSE;
			st.rasterizer.DepthBias = 0;
			st.rasterizer.DepthBiasClamp = 0.0f;
			st.rasterizer.SlopeScaledDepthBias = 0.0f;
			st.rasterizer.DepthClipEnable = TRUE;
			st.depthStencil.DepthEnable = TRUE;
			st.depthStencil.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
			st.depthStencil.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
			st.depthStencil.StencilEnable = FALSE;
			st.blend.AlphaToCoverageEnable = FALSE;
			st.blend.IndependentBlendEnable = FALSE;
			for (int i = 0; i < 8; ++i)
			{
				st.blend.RenderTarget[i].BlendEnable = FALSE;
				st.blend.RenderTarget[i].RenderTargetWriteMask = 0;
			}

			static const uint64_t kInputLayoutHash = CDx12PsoCache::HashBytes("MT_SHADOW_POS0_R32G32B32F_S0_O0", 31);

			SGraphicsPsoKey key{};
			key.vsHash = g_shadowStaticVs->GetHash();
			key.psHash = 0;
			key.gsHash = 0;
			key.hsHash = 0;
			key.dsHash = 0;
			key.inputLayoutHash = kInputLayoutHash;
			key.renderStateHash = st.ComputeHash() ^
				(uint64_t(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE) << 56) ^
				(uint64_t(0u) << 48) ^
				(uint64_t(dsvFormat) << 32);
			key.rootSigKind = 0; // ModCompat

			D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
			desc.pRootSignature = rootSig;
			desc.VS = g_shadowStaticVs->GetBytecode();
			desc.BlendState = st.blend;
			desc.SampleMask = UINT_MAX;
			desc.RasterizerState = st.rasterizer;
			desc.DepthStencilState = st.depthStencil;
			desc.InputLayout.pInputElementDescs = &kPosOnlyInputElem;
			desc.InputLayout.NumElements = 1;
			desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
			desc.NumRenderTargets = 0;
			desc.DSVFormat = dsvFormat;
			desc.SampleDesc.Count = 1;

			return CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc, nullptr);
		}

		bool DeclHasPositionFloat3At0(const SDeclaration* dcl)
		{
			if (!dcl || dcl->dx10_dcl_code.empty())
				return false;
			for (const auto& e : dcl->dx10_dcl_code)
			{
				if (e.SemanticName &&
					_stricmp(e.SemanticName, "POSITION") == 0 &&
					e.SemanticIndex == 0 &&
					e.InputSlot == 0 &&
					e.AlignedByteOffset == 0 &&
					e.Format == DXGI_FORMAT_R32G32B32_FLOAT &&
					e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA)
				{
					return true;
				}
			}
			return false;
		}

		bool ExtractEligibleStaticShadowDraw(
			const R_dsgraph::RenderPacket& packet,
			bool skipHwMeshletVisuals,
			const SDeclaration*& cachedDecl,
			bool& cachedDeclOk,
			SDrawEntry& outDraw)
		{
			const auto& item = packet.item;
			if (!item.pVisual || item.pVisual->Type != MT_NORMAL)
				return false;
			if (item.pMatrix != nullptr || item.fov != 0.0f || item.b_hud_mode)
				return false;

			// Reject tessellated or GS passes
			if (packet.pGS != nullptr || packet.pHS != nullptr || packet.pDS != nullptr)
				return false;

			// Strict shader compatibility gate: only pure static opaque shadow_direct_base
			// with null / dumb / shadow_direct_base PS and zero texture/SRV reads (preserves
			// alpha-test aref cutouts, terrain displacement, wind sway, and all custom mod shaders).
			if (!packet.pVS || !packet.pVS->vs || !packet.pVS->vs->IsValid())
				return false;
			if (packet.pVS->vs->GetRequiredSrvSlots() != 0)
				return false;
			if (!packet.pVS->cName.size() || _stricmp(packet.pVS->cName.c_str(), "shadow_direct_base") != 0)
				return false;

			if (packet.pPS != nullptr)
			{
				if (!packet.pPS->IsValid() || packet.pPS->GetRequiredSrvSlots() != 0)
					return false;
				const char* psName = packet.pPS->GetName().c_str();
				if (_stricmp(psName, "dumb") != 0 && _stricmp(psName, "shadow_direct_base") != 0)
					return false;
			}

			// Verify pipeline state matches our pre-warmed depth-only PSOs
			if (!packet.pState)
				return false;
			const SPipelineStateDesc& st = packet.pState->GetDesc();
			if (st.rasterizer.FillMode != D3D12_FILL_MODE_SOLID ||
				st.rasterizer.FrontCounterClockwise != FALSE ||
				st.rasterizer.DepthBias != 0 ||
				st.rasterizer.DepthBiasClamp != 0.0f ||
				st.rasterizer.SlopeScaledDepthBias != 0.0f ||
				st.rasterizer.DepthClipEnable != TRUE ||
				st.rasterizer.MultisampleEnable != FALSE ||
				st.rasterizer.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF)
				return false;
			if (st.depthStencil.DepthEnable != TRUE ||
				st.depthStencil.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ALL ||
				st.depthStencil.DepthFunc != D3D12_COMPARISON_FUNC_LESS_EQUAL ||
				st.depthStencil.StencilEnable != FALSE)
				return false;
			if (st.blend.AlphaToCoverageEnable != FALSE ||
				st.blend.RenderTarget[0].BlendEnable != FALSE)
				return false;

			uint8_t cullSlot = 0;
			if (st.rasterizer.CullMode == D3D12_CULL_MODE_BACK)
				cullSlot = 0;
			else if (st.rasterizer.CullMode == D3D12_CULL_MODE_NONE)
				cullSlot = 1;
			else if (st.rasterizer.CullMode == D3D12_CULL_MODE_FRONT)
				cullSlot = 2;
			else
				return false;

			const Fvisual* fv = static_cast<const Fvisual*>(item.pVisual);

			// Never duplicate visuals that will be rasterized by the SM 6.6 HW AS/MS Mesh Shader pass
			if (skipHwMeshletVisuals && fv->m_meshletHwShadow)
				return false;

			// Use position-only fastpath shadow mesh when available (matches Fvisual::Render)
			const IRender_Mesh* mesh = (fv->m_fast && fv->m_fast->rm_geom && fv->m_fast->dwPrimitives > 0)
				? fv->m_fast
				: static_cast<const IRender_Mesh*>(fv);
			if (!mesh || mesh->dwPrimitives == 0 || mesh->vBase > 0x7FFFFFFFu)
				return false;

			const SGeometry* geom = mesh->rm_geom._get();
			if (!geom || !geom->vb || !geom->ib || !geom->dcl)
				return false;
			if (!geom->vb->IsValid() || !geom->ib->IsValid() || geom->vb_stride < 12u)
				return false;

			const uint64_t vbBytes = geom->vb->GetSize();
			const uint64_t ibBytes = geom->ib->GetSize();
			if (vbBytes == 0 || vbBytes > 0xFFFFFFFFull || ibBytes == 0 || ibBytes > 0xFFFFFFFFull)
				return false;

			const uint64_t indexCount64 = uint64_t(mesh->dwPrimitives) * 3ull;
			if ((uint64_t(mesh->iBase) + indexCount64) * sizeof(uint16_t) > ibBytes)
				return false;
			if (uint64_t(mesh->vBase) * uint64_t(geom->vb_stride) >= vbBytes)
				return false;

			const SDeclaration* dcl = geom->dcl._get();
			if (dcl != cachedDecl)
			{
				cachedDecl = dcl;
				cachedDeclOk = DeclHasPositionFloat3At0(dcl);
			}
			if (!cachedDeclOk)
				return false;

			outDraw.cullSlot = cullSlot;
			outDraw.vbStride = geom->vb_stride;
			outDraw.vbAddr = geom->vb->GetGpuAddress();
			outDraw.vbSize = static_cast<uint32_t>(vbBytes);
			outDraw.ibAddr = geom->ib->GetGpuAddress();
			outDraw.ibSize = static_cast<uint32_t>(ibBytes);
			outDraw.indexCount = static_cast<uint32_t>(indexCount64);
			outDraw.startIndex = mesh->iBase;
			outDraw.baseVertex = static_cast<int32_t>(mesh->vBase);
			outDraw.vertexCount = mesh->vCount;
			return true;
		}
	} // namespace

	bool CDx12ShadowRecorder::PrewarmPsos(DXGI_FORMAT dsvFormat, SPsoSet& outPsos)
	{
		outPsos = {};
		if (!EnsureShadowStaticVs())
			return false;

		ID3D12RootSignature* rs = CDx12PsoCache::Instance().GetModCompatRootSig();
		if (!rs)
			return false;

		outPsos.rootSig = rs;
		outPsos.psoBack = GetOrBuildShadowPso(rs, dsvFormat, D3D12_CULL_MODE_BACK);
		outPsos.psoNone = GetOrBuildShadowPso(rs, dsvFormat, D3D12_CULL_MODE_NONE);
		outPsos.psoFront = GetOrBuildShadowPso(rs, dsvFormat, D3D12_CULL_MODE_FRONT);
		return outPsos.IsValid();
	}

	bool CDx12ShadowRecorder::UploadViewProjCB(uint32_t frameSlot, const Fmatrix& viewProj, D3D12_GPU_VIRTUAL_ADDRESS& outGpuAddr)
	{
		outGpuAddr = 0;
		const SUploadSlice slice = CDx12Allocator::Instance().AllocateUpload(frameSlot, 256, 256);
		if (!slice.IsValid())
			return false;

		SShadowCbData cb{};
		cb.r0[0] = viewProj._11; cb.r0[1] = viewProj._21; cb.r0[2] = viewProj._31; cb.r0[3] = viewProj._41;
		cb.r1[0] = viewProj._12; cb.r1[1] = viewProj._22; cb.r1[2] = viewProj._32; cb.r1[3] = viewProj._42;
		cb.r2[0] = viewProj._13; cb.r2[1] = viewProj._23; cb.r2[2] = viewProj._33; cb.r2[3] = viewProj._43;
		cb.r3[0] = viewProj._14; cb.r3[1] = viewProj._24; cb.r3[2] = viewProj._34; cb.r3[3] = viewProj._44;

		std::memcpy(slice.cpuPtr, &cb, sizeof(cb));
		outGpuAddr = slice.gpuAddr;
		return true;
	}

	void CDx12ShadowRecorder::Shutdown()
	{
		g_shadowStaticVs.reset();
		g_shadowStaticVsAttempted = false;
		g_curWorkerLists.store(0, std::memory_order_relaxed);
		g_curDraws.store(0, std::memory_order_relaxed);
		g_curPrimitives.store(0, std::memory_order_relaxed);
		g_lastWorkerLists.store(0, std::memory_order_relaxed);
		g_lastDraws.store(0, std::memory_order_relaxed);
		g_lastPrimitives.store(0, std::memory_order_relaxed);
	}

	void CDx12ShadowRecorder::BeginFrameTelemetry()
	{
		g_lastWorkerLists.store(g_curWorkerLists.exchange(0, std::memory_order_relaxed), std::memory_order_relaxed);
		g_lastDraws.store(g_curDraws.exchange(0, std::memory_order_relaxed), std::memory_order_relaxed);
		g_lastPrimitives.store(g_curPrimitives.exchange(0, std::memory_order_relaxed), std::memory_order_relaxed);
	}

	void CDx12ShadowRecorder::AddFrameTelemetry(uint32_t workerLists, uint32_t draws, uint32_t primitives)
	{
		g_curWorkerLists.fetch_add(workerLists, std::memory_order_relaxed);
		g_curDraws.fetch_add(draws, std::memory_order_relaxed);
		g_curPrimitives.fetch_add(primitives, std::memory_order_relaxed);
	}

	void CDx12ShadowRecorder::GetLastFrameTelemetry(uint32_t& outWorkerLists, uint32_t& outDraws, uint32_t& outPrimitives)
	{
		outWorkerLists = g_lastWorkerLists.load(std::memory_order_relaxed);
		outDraws = g_lastDraws.load(std::memory_order_relaxed);
		outPrimitives = g_lastPrimitives.load(std::memory_order_relaxed);
	}

	CDx12ShadowRecorder::SRecordStats CDx12ShadowRecorder::RecordStaticOpaque(const SRecordJob& job)
	{
		SRecordStats stats{};
		if (!job.cmdList || !job.psos.IsValid() || job.cbGpuAddr == 0 || !job.dsGraph)
			return stats;
		if (job.scissor.left >= job.scissor.right || job.scissor.top >= job.scissor.bottom)
			return stats;

		size_t totalStaticPackets = 0;
		for (u32 iPass = 0; iPass < SHADER_PASSES_MAX; ++iPass)
			totalStaticPackets += job.dsGraph->RGraph.mapStaticPasses[0][iPass].size();
		if (totalStaticPackets == 0)
			return stats;

		std::vector<SDrawEntry> draws;
		draws.reserve(totalStaticPackets);

		const SDeclaration* cachedDecl = nullptr;
		bool cachedDeclOk = false;

		// Single-pass extraction + in-place compaction:
		// Every packet is either extracted into `draws` (recorded here) OR retained in
		// `queue[0..writeIdx)` for main-thread fallback -> guaranteed zero double-draw / zero missed-draw.
		for (u32 iPass = 0; iPass < SHADER_PASSES_MAX; ++iPass)
		{
			auto& queue = job.dsGraph->RGraph.mapStaticPasses[0][iPass];
			if (queue.empty())
				continue;

			size_t writeIdx = 0;
			const size_t n = queue.size();
			for (size_t i = 0; i < n; ++i)
			{
				SDrawEntry draw{};
				if (ExtractEligibleStaticShadowDraw(queue[i], job.skipHwMeshletVisuals, cachedDecl, cachedDeclOk, draw))
				{
					draws.push_back(draw);
				}
				else
				{
					if (writeIdx != i)
						queue[writeIdx] = queue[i];
					++writeIdx;
					++stats.skipped;
				}
			}

			if (writeIdx != n)
			{
				queue.erase(queue.begin() + static_cast<ptrdiff_t>(writeIdx), queue.end());
				queue.sorted = false;
			}
		}

		if (draws.empty())
			return stats;

		// Sort by (PSO cull mode, VB, stride, IB) to minimize DX12 state & IA bindings
		if (draws.size() > 1)
		{
			std::sort(draws.begin(), draws.end(), [](const SDrawEntry& a, const SDrawEntry& b)
			{
				if (a.cullSlot != b.cullSlot) return a.cullSlot < b.cullSlot;
				if (a.vbAddr != b.vbAddr)     return a.vbAddr < b.vbAddr;
				if (a.vbStride != b.vbStride) return a.vbStride < b.vbStride;
				if (a.ibAddr != b.ibAddr)     return a.ibAddr < b.ibAddr;
				return a.startIndex < b.startIndex;
			});
		}

		ID3D12GraphicsCommandList* cmd = job.cmdList;
		cmd->OMSetRenderTargets(0, nullptr, FALSE, &job.dsvHandle);
		cmd->RSSetViewports(1, &job.viewport);
		cmd->RSSetScissorRects(1, &job.scissor);
		cmd->SetGraphicsRootSignature(job.psos.rootSig);
		cmd->SetGraphicsRootConstantBufferView(0, job.cbGpuAddr);
		cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

		ID3D12PipelineState* psosByCull[3] = { job.psos.psoBack, job.psos.psoNone, job.psos.psoFront };
		uint8_t curCull = 0xFFu;
		D3D12_GPU_VIRTUAL_ADDRESS curVbAddr = 0;
		uint32_t curVbStride = 0;
		D3D12_GPU_VIRTUAL_ADDRESS curIbAddr = 0;

		for (const SDrawEntry& d : draws)
		{
			if (d.cullSlot != curCull)
			{
				curCull = d.cullSlot;
				cmd->SetPipelineState(psosByCull[curCull]);
			}
			if (d.vbAddr != curVbAddr || d.vbStride != curVbStride)
			{
				curVbAddr = d.vbAddr;
				curVbStride = d.vbStride;
				D3D12_VERTEX_BUFFER_VIEW vbv{};
				vbv.BufferLocation = d.vbAddr;
				vbv.SizeInBytes = d.vbSize;
				vbv.StrideInBytes = d.vbStride;
				cmd->IASetVertexBuffers(0, 1, &vbv);
			}
			if (d.ibAddr != curIbAddr)
			{
				curIbAddr = d.ibAddr;
				D3D12_INDEX_BUFFER_VIEW ibv{};
				ibv.BufferLocation = d.ibAddr;
				ibv.SizeInBytes = d.ibSize;
				ibv.Format = DXGI_FORMAT_R16_UINT;
				cmd->IASetIndexBuffer(&ibv);
			}
			cmd->DrawIndexedInstanced(d.indexCount, 1u, d.startIndex, d.baseVertex, 0u);
			++stats.draws;
			stats.primitives += d.indexCount / 3u;
			stats.vertices += d.vertexCount;
		}

		return stats;
	}
}

#endif // USE_DX12
