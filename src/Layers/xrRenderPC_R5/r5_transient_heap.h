#pragma once

#if defined(USE_DX12)

// ============================================================================
// xrRenderPC_R5 — Declarative Direct-Queue FrameGraph Transient Heap Pool
// ============================================================================
// Aliases strictly disjoint sequential Direct-queue passes on a single DEFAULT
// ID3D12Heap (Heap Tier 2: D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES) or
// split UAV + RT/DS heaps (Heap Tier 1).
//
// Strictly Disjoint Direct-Queue Lifetime Groups (all starting at Offset 0):
//   Group 1a (T2a) : CNativeGraphics::m_contactRawTex
//   Group 1b (T2b) : CDxrManagerDX12::m_shadowRawTex
//   Group 1c (T3a) : CDxrManagerDX12::m_dynLightRawTex
//   Group 1d (T5)  : CDxrManagerDX12::m_giRawTex
//   Group 2a (T6)  : CNativeGraphics::m_ssrRawTex + m_ssrMetaTex
//   Group 2b (T6)  : CDxrManagerDX12::m_reflRawTex + m_reflMetaTex (mutually exclusive with 2a)
//   Group 3  (T8)  : CNativeGraphics::m_bloomDownTex[0..5] + m_bloomUpTex[0..4]
//   Group 4+5(T9)  : CNativeGraphics::m_upscaleReactTex + m_upscaleCompTex +
//                    (when DLSS-RR active) CDxrManagerDX12::m_rrDiffAlbedoTex +
//                    m_rrSpecAlbedoTex + m_rrNormRoughTex [disjoint sub-offsets]
//   Group 6  (T10) : CRenderTarget::rt_scene_final + (when scaled) rt_upscaled_pos_copy
//                    [disjoint sub-offsets; simultaneously live during deferred 3DSS pass]
//
// Mandatory Dedicated Exclusions (NEVER placed in this pool):
//   - CDxrManagerDX12::m_aoRawTex        (MT Worker 0 concurrent with Direct T2a/T2b)
//   - CDxrManagerDX12::m_reflHitDistTex  (read by EvaluateDLSSRR after Bloom/Blur)
//   - CNativeGraphics::m_upscaleDeltaTex (live across Bloom/Blur -> PrepareUpscalerMV)
//   - CNativeGraphics::m_upscaleMvTex    (read by DLSS-G / FSR-FG after combine_2/phase_pp)
//   - All AsyncCompute resources (m_gtaoRawTex, wind, froxels, sharc, clustered lights)
//   - All temporal history buffers & hardware upscaler output

#include "../xrRenderDX12/dx12_allocator.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRenderDX12/dx12_rt.h"

#include <algorithm>
#include <cstdint>

class CR5TransientPool
{
public:
	static constexpr uint32_t kBloomMips = 6;

	CR5TransientPool() = default;
	~CR5TransientPool()
	{
		auto& dev = xrDX12::CDx12Device::Instance();
		Destroy(dev.IsCreated() ? dev.GetCurrentFrameFenceTarget() : 0);
	}

	CR5TransientPool(const CR5TransientPool&) = delete;
	CR5TransientPool& operator=(const CR5TransientPool&) = delete;

	bool Init(
		uint32_t renderW, uint32_t renderH,
		uint32_t dispW, uint32_t dispH,
		DXGI_FORMAT ldrFmt,
		bool isScaled,
		bool includeDlssRR,
		bool aliasingEnabled)
	{
		auto& dev = xrDX12::CDx12Device::Instance();
		Destroy(dev.IsCreated() ? dev.GetCurrentFrameFenceTarget() : 0);

		m_renderW = renderW;
		m_renderH = renderH;
		m_dispW = dispW;
		m_dispH = dispH;
		m_ldrFmt = ldrFmt;
		m_isScaled = isScaled;
		m_includeDlssRR = includeDlssRR;
		m_aliasingEnabled = aliasingEnabled;
		m_isTier2 = dev.GetCaps().supportsHeapTier2;

		if (!aliasingEnabled || renderW < 16 || renderH < 16 || dispW < 16 || dispH < 16 || !dev.IsCreated())
			return true;

		auto alignUp = [](uint64_t v, uint64_t a) -> uint64_t
		{
			const uint64_t mask = (a > 1ull) ? (a - 1ull) : 0ull;
			return (v + mask) & ~mask;
		};

		const uint32_t halfW = std::max(renderW / 2u, 1u);
		const uint32_t halfH = std::max(renderH / 2u, 1u);

		// Group 1a (T2a): Contact Shadows Raw
		uint64_t al = 0;
		offContactRaw = 0;
		szContactRaw = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R8_UNORM, 1, true, al);
		const uint64_t endGroup1a = szContactRaw;

		// Group 1b (T2b): DXR Sun Shadows Raw
		offDxrShadowRaw = 0;
		szDxrShadowRaw = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, al);
		const uint64_t endGroup1b = szDxrShadowRaw;

		// Group 1c (T3a): DXR Dynamic Lights Raw
		offDxrDynLightRaw = 0;
		szDxrDynLightRaw = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, al);
		const uint64_t endGroup1c = szDxrDynLightRaw;

		// Group 1d (T5): DXR GI Raw (half-res)
		offDxrGiRaw = 0;
		szDxrGiRaw = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(halfW, halfH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, al);
		const uint64_t endGroup1d = szDxrGiRaw;

		// Group 2a (T6): Native GGX SSR Raw + Meta
		offSsrRaw = 0;
		szSsrRaw = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, al);
		szSsrMeta = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R8G8B8A8_UNORM, 1, true, al);
		offSsrMeta = alignUp(szSsrRaw, al);
		const uint64_t endGroup2a = offSsrMeta + szSsrMeta;

		// Group 2b (T6): DXR Reflections Raw + Meta (mutually exclusive with 2a; m_reflHitDistTex stays dedicated!)
		offDxrReflRaw = 0;
		szDxrReflRaw = szSsrRaw;
		offDxrReflMeta = offSsrMeta;
		szDxrReflMeta = szSsrMeta;
		const uint64_t endGroup2b = offDxrReflMeta + szDxrReflMeta;

		// Group 3 (T8): Native 6-Mip Karis Bloom Down[0..5] + Up[0..4]
		uint64_t curBloom = 0;
		szBloomTotal = 0;
		{
			uint32_t bw = std::max(1u, renderW / 2u);
			uint32_t bh = std::max(1u, renderH / 2u);
			for (uint32_t m = 0; m < kBloomMips; ++m)
			{
				bloomW[m] = bw;
				bloomH[m] = bh;
				uint64_t bAl = 0;
				const uint64_t sz = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(bw, bh, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, bAl);
				curBloom = alignUp(curBloom, bAl);
				offBloomDown[m] = curBloom;
				curBloom += sz;
				szBloomTotal += sz;
				if (m < kBloomMips - 1)
				{
					curBloom = alignUp(curBloom, bAl);
					offBloomUp[m] = curBloom;
					curBloom += sz;
					szBloomTotal += sz;
				}
				bw = std::max(1u, bw / 2u);
				bh = std::max(1u, bh / 2u);
			}
		}
		const uint64_t endGroup3 = curBloom;

		// Group 4 + 5 (T9a/T9b): Upscaler Reactive/Comp + (when DLSS-RR active) DLSS-RR Guides (ALL disjoint sub-offsets!)
		uint64_t curGroup45 = 0;
		offUpscaleReact = 0;
		szUpscaleReact = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R8_UNORM, 1, true, al);
		curGroup45 = szUpscaleReact;

		szUpscaleComp = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R8_UNORM, 1, true, al);
		offUpscaleComp = alignUp(curGroup45, al);
		curGroup45 = offUpscaleComp + szUpscaleComp;

		offRrDiffAlbedo = offRrSpecAlbedo = offRrNormRough = 0;
		szRrDiffAlbedo = szRrSpecAlbedo = szRrNormRough = 0;
		if (includeDlssRR)
		{
			uint64_t rrAl = 0;
			const uint64_t rrSz = xrDX12::CDx12NativeTexture2D::QueryAllocationInfo(renderW, renderH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, rrAl);
			offRrDiffAlbedo = alignUp(curGroup45, rrAl);
			szRrDiffAlbedo = rrSz;
			curGroup45 = offRrDiffAlbedo + rrSz;

			offRrSpecAlbedo = alignUp(curGroup45, rrAl);
			szRrSpecAlbedo = rrSz;
			curGroup45 = offRrSpecAlbedo + rrSz;

			offRrNormRough = alignUp(curGroup45, rrAl);
			szRrNormRough = rrSz;
			curGroup45 = offRrNormRough + rrSz;
		}
		const uint64_t endGroup45 = curGroup45;

		// Group 6 (T10): Post-Upscale Color RTs (rt_scene_final + rt_upscaled_pos_copy at disjoint sub-offsets)
		uint64_t curGroup6 = 0;
		offSceneFinal = 0;
		szSceneFinal = xrDX12::CDx12RenderTarget::QueryColorAllocationInfo(dispW, dispH, ldrFmt, false, 1, al);
		curGroup6 = szSceneFinal;

		offUpscaledPosCopy = 0;
		szUpscaledPosCopy = 0;
		if (isScaled)
		{
			uint64_t pcAl = 0;
			szUpscaledPosCopy = xrDX12::CDx12RenderTarget::QueryColorAllocationInfo(dispW, dispH, DXGI_FORMAT_R16G16B16A16_FLOAT, false, 1, pcAl);
			offUpscaledPosCopy = alignUp(curGroup6, pcAl);
			curGroup6 = offUpscaledPosCopy + szUpscaledPosCopy;
		}
		const uint64_t endGroup6 = curGroup6;

		const uint64_t maxUavGroupBytes = std::max<uint64_t>({
			endGroup1a, endGroup1b, endGroup1c, endGroup1d,
			endGroup2a, endGroup2b, endGroup3, endGroup45
		});

		if (maxUavGroupBytes == 0 && endGroup6 == 0)
			return false;

		if (m_isTier2)
		{
			const uint64_t unifiedBytes = std::max<uint64_t>(maxUavGroupBytes, endGroup6);
			if (!m_unifiedHeap.Create("R5_FrameGraph_UnifiedTransientHeap", unifiedBytes, D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES))
			{
				Destroy(0);
				return false;
			}
		}
		else
		{
			if (maxUavGroupBytes > 0 &&
				!m_uavHeap.Create("R5_FrameGraph_UavTransientHeap", maxUavGroupBytes, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES))
			{
				Destroy(0);
				return false;
			}
			if (endGroup6 > 0 &&
				!m_rtHeap.Create("R5_FrameGraph_RtTransientHeap", endGroup6, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES))
			{
				// Keep UAV transient heap working even if RT/DS heap creation failed; RTs fall back to committed
				m_rtHeap.Destroy(0);
			}
		}

		Msg("* [DX12 FG_HEAP] Initialized %s transient heap(s) (render=%ux%u, disp=%ux%u, scaled=%d, dlssRR=%d): phys=%.1f MB (UAVPeak=%.1f MB, Group6=%.1f MB)",
			m_isTier2 ? "Tier2-Unified" : "Tier1-Split",
			renderW, renderH, dispW, dispH, int(isScaled), int(includeDlssRR),
			double(GetPhysicalBytes()) / (1024.0 * 1024.0),
			double(maxUavGroupBytes) / (1024.0 * 1024.0),
			double(endGroup6) / (1024.0 * 1024.0));
		return true;
	}

	void Destroy(uint64_t retireFenceValue)
	{
		m_bytesNativeGfx = 0;
		m_bytesUpscaler = 0;
		m_bytesDxr = 0;
		m_bytesDlssRR = 0;
		m_bytesPostRTs = 0;
		m_unifiedHeap.Destroy(retireFenceValue);
		m_uavHeap.Destroy(retireFenceValue);
		m_rtHeap.Destroy(retireFenceValue);
	}

	bool NeedsRebuild(bool aliasingEnabled, bool includeDlssRR) const
	{
		return (m_aliasingEnabled != aliasingEnabled) || (m_includeDlssRR != includeDlssRR);
	}

	xrDX12::CDx12TransientHeap* GetUavHeap()
	{
		if (m_isTier2)
			return m_unifiedHeap.IsValid() ? &m_unifiedHeap : nullptr;
		return m_uavHeap.IsValid() ? &m_uavHeap : nullptr;
	}

	xrDX12::CDx12TransientHeap* GetRtHeap()
	{
		if (m_isTier2)
			return m_unifiedHeap.IsValid() ? &m_unifiedHeap : nullptr;
		return m_rtHeap.IsValid() ? &m_rtHeap : nullptr;
	}

	bool IsValidForUav(uint32_t w, uint32_t h) const
	{
		const bool hasHeap = m_isTier2 ? m_unifiedHeap.IsValid() : m_uavHeap.IsValid();
		return m_aliasingEnabled && hasHeap && m_renderW == w && m_renderH == h;
	}

	bool IsValidForDlssRR(uint32_t w, uint32_t h) const
	{
		return IsValidForUav(w, h) && m_includeDlssRR && szRrDiffAlbedo > 0;
	}

	bool IsValidForRt(uint32_t dispW, uint32_t dispH, DXGI_FORMAT ldrFmt, bool isScaled) const
	{
		const bool hasHeap = m_isTier2 ? m_unifiedHeap.IsValid() : m_rtHeap.IsValid();
		return m_aliasingEnabled && hasHeap && m_dispW == dispW && m_dispH == dispH &&
			m_ldrFmt == ldrFmt && m_isScaled == isScaled;
	}

	void SetNativeGfxLogicalBytes(uint64_t bytes) { m_bytesNativeGfx = bytes; UpdateReportedLogicalBytes(); }
	void SetUpscalerLogicalBytes(uint64_t bytes)  { m_bytesUpscaler = bytes;  UpdateReportedLogicalBytes(); }
	void SetDxrLogicalBytes(uint64_t bytes)       { m_bytesDxr = bytes;       UpdateReportedLogicalBytes(); }
	void SetDlssRRLogicalBytes(uint64_t bytes)    { m_bytesDlssRR = bytes;    UpdateReportedLogicalBytes(); }
	void SetPostRTsLogicalBytes(uint64_t bytes)   { m_bytesPostRTs = bytes;   UpdateReportedLogicalBytes(); }

	uint64_t GetPhysicalBytes() const
	{
		return m_isTier2 ? m_unifiedHeap.GetHeapSizeBytes() : (m_uavHeap.GetHeapSizeBytes() + m_rtHeap.GetHeapSizeBytes());
	}

	uint64_t GetLogicalBytes() const
	{
		return m_bytesNativeGfx + m_bytesUpscaler + m_bytesDxr + m_bytesDlssRR + m_bytesPostRTs;
	}

	// Declarative sub-offsets & allocation sizes (all queried from ID3D12Device::GetResourceAllocationInfo)
	uint64_t offContactRaw = 0,     szContactRaw = 0;
	uint64_t offDxrShadowRaw = 0,   szDxrShadowRaw = 0;
	uint64_t offDxrDynLightRaw = 0, szDxrDynLightRaw = 0;
	uint64_t offDxrGiRaw = 0,       szDxrGiRaw = 0;
	uint64_t offSsrRaw = 0,         szSsrRaw = 0;
	uint64_t offSsrMeta = 0,        szSsrMeta = 0;
	uint64_t offDxrReflRaw = 0,     szDxrReflRaw = 0;
	uint64_t offDxrReflMeta = 0,    szDxrReflMeta = 0;

	uint32_t bloomW[kBloomMips]{};
	uint32_t bloomH[kBloomMips]{};
	uint64_t offBloomDown[kBloomMips]{};
	uint64_t offBloomUp[kBloomMips - 1]{};
	uint64_t szBloomTotal = 0;

	uint64_t offUpscaleReact = 0,   szUpscaleReact = 0;
	uint64_t offUpscaleComp = 0,    szUpscaleComp = 0;
	uint64_t offRrDiffAlbedo = 0,   szRrDiffAlbedo = 0;
	uint64_t offRrSpecAlbedo = 0,   szRrSpecAlbedo = 0;
	uint64_t offRrNormRough = 0,    szRrNormRough = 0;

	uint64_t offSceneFinal = 0,     szSceneFinal = 0;
	uint64_t offUpscaledPosCopy = 0, szUpscaledPosCopy = 0;

private:
	void UpdateReportedLogicalBytes()
	{
		const uint64_t uavLogical = m_bytesNativeGfx + m_bytesUpscaler + m_bytesDxr + m_bytesDlssRR;
		if (m_isTier2)
		{
			if (m_unifiedHeap.IsValid())
				m_unifiedHeap.ReportLogicalBytes(uavLogical + m_bytesPostRTs);
		}
		else
		{
			if (m_uavHeap.IsValid())
				m_uavHeap.ReportLogicalBytes(uavLogical);
			if (m_rtHeap.IsValid())
				m_rtHeap.ReportLogicalBytes(m_bytesPostRTs);
		}
	}

	xrDX12::CDx12TransientHeap m_unifiedHeap;
	xrDX12::CDx12TransientHeap m_uavHeap;
	xrDX12::CDx12TransientHeap m_rtHeap;

	uint32_t    m_renderW = 0;
	uint32_t    m_renderH = 0;
	uint32_t    m_dispW = 0;
	uint32_t    m_dispH = 0;
	DXGI_FORMAT m_ldrFmt = DXGI_FORMAT_UNKNOWN;
	bool        m_isScaled = false;
	bool        m_includeDlssRR = false;
	bool        m_aliasingEnabled = false;
	bool        m_isTier2 = false;

	uint64_t    m_bytesNativeGfx = 0;
	uint64_t    m_bytesUpscaler = 0;
	uint64_t    m_bytesDxr = 0;
	uint64_t    m_bytesDlssRR = 0;
	uint64_t    m_bytesPostRTs = 0;
};

#endif // USE_DX12
