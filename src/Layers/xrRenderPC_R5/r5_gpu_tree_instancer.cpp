#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_gpu_tree_instancer.h"
#include "r5_native_graphics.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRender/xrRender_console.h"
#include <algorithm>

CGpuTreeInstancer& CGpuTreeInstancer::Instance()
{
	static CGpuTreeInstancer s_instance;
	return s_instance;
}

void CGpuTreeInstancer::Destroy()
{
	m_csClearArgs.reset();
	m_csCullTrees.reset();
	m_srcInstBuf.Destroy();
	m_srcBoundsBuf.Destroy();
	m_bucketMetaBuf.Destroy();
	m_culledBuf.Destroy();
	m_indirectArgsBuf.Destroy();

	m_shadersAttempted = false;
	m_shadersReady = false;
	m_ready = false;
	m_hizActive = false;
	m_srcCap = 0;
	m_hizInstCap = 0;
	m_bucketCap = 0;
}

bool CGpuTreeInstancer::EnsureSrcInstanceBuffer(u32 instanceCount)
{
	if (instanceCount <= m_srcCap && m_srcInstBuf.IsValid())
		return true;

	u32 newCap = std::max(4096u, m_srcCap ? (m_srcCap * 2u) : 4096u);
	while (newCap < instanceCount)
		newCap *= 2u;

	const u64 bytes = u64(newCap) * u64(xrTreeInstancing::kTreeInstanceStride);
	if (bytes > 0x7FFFFFFFull)
		return false;

	m_srcCap = 0;
	if (!m_srcInstBuf.CreateStructured("R5_TreeSrcInstances", newCap, xrTreeInstancing::kTreeInstanceStride, false))
		return false;

	m_srcCap = newCap;
	return true;
}

bool CGpuTreeInstancer::EnsureHiZShaders()
{
	if (m_shadersReady)
		return true;
	if (m_shadersAttempted)
		return false;
	m_shadersAttempted = true;

	m_csClearArgs = xrDX12::NativePass::CompileShader(
		"native_tree_cull.cs", xrDX12::EShaderStage::Compute, nullptr, 0, "CSClearTreeArgs");
	m_csCullTrees = xrDX12::NativePass::CompileShader(
		"native_tree_cull.cs", xrDX12::EShaderStage::Compute, nullptr, 0, "CSCullTrees");

	if (!m_csClearArgs || !m_csCullTrees)
	{
		m_csClearArgs.reset();
		m_csCullTrees.reset();
		return false;
	}

	m_shadersReady = true;
	Msg("* [DX12 GpuTreeInstancer] Native DX12 GPU Tree Instancing + Compute Hi-Z Indirect Culler initialized.");
	return true;
}

bool CGpuTreeInstancer::EnsureHiZBuffers(u32 instanceCount, u32 bucketCount)
{
	if (instanceCount > m_hizInstCap || !m_srcBoundsBuf.IsValid() || !m_culledBuf.IsValid())
	{
		u32 newCap = std::max(4096u, m_hizInstCap ? (m_hizInstCap * 2u) : 4096u);
		while (newCap < instanceCount)
			newCap *= 2u;

		const u64 boundsBytes = u64(newCap) * u64(sizeof(xrTreeInstancing::STreeBoundsGPU));
		const u64 culledBytes = u64(newCap) * u64(xrTreeInstancing::kTreeInstanceStride);
		if (boundsBytes > 0x7FFFFFFFull || culledBytes > 0x7FFFFFFFull)
			return false;

		m_hizInstCap = 0;
		if (!m_srcBoundsBuf.CreateStructured("R5_TreeSrcBounds", newCap, sizeof(xrTreeInstancing::STreeBoundsGPU), false))
			return false;
		if (!m_culledBuf.CreateStructured("R5_TreeCulledInstances", newCap, xrTreeInstancing::kTreeInstanceStride, true))
			return false;

		m_hizInstCap = newCap;
	}

	if (bucketCount > m_bucketCap || !m_indirectArgsBuf.IsValid() || !m_bucketMetaBuf.IsValid())
	{
		u32 newBuckets = std::max(256u, m_bucketCap ? (m_bucketCap * 2u) : 256u);
		while (newBuckets < bucketCount)
			newBuckets *= 2u;

		const u64 argBytes = u64(newBuckets) * 20ull;
		const u64 metaBytes = u64(newBuckets) * u64(sizeof(xrTreeInstancing::STreeBucketMetaGPU));
		if (argBytes > 0x7FFFFFFFull || metaBytes > 0x7FFFFFFFull)
			return false;

		m_bucketCap = 0;
		if (!m_indirectArgsBuf.CreateRaw("R5_TreeIndirectArgs", u32(argBytes), true))
			return false;
		if (!m_bucketMetaBuf.CreateStructured("R5_TreeBucketMeta", newBuckets, sizeof(xrTreeInstancing::STreeBucketMetaGPU), false))
			return false;

		m_bucketCap = newBuckets;
	}

	return true;
}

bool CGpuTreeInstancer::PreparePass(
	const xrTreeInstancing::STreeInstanceGPU* instances,
	u32 instanceCount,
	const xrTreeInstancing::STreeBoundsGPU* bounds,
	const xrTreeInstancing::STreeBucketMetaGPU* buckets,
	u32 bucketCount,
	bool enableHiZ)
{
	m_ready = false;
	m_hizActive = false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || !cmd || !instances || instanceCount == 0 || !buckets || bucketCount == 0)
		return false;

	if (!EnsureSrcInstanceBuffer(instanceCount))
		return false;

	PIX_EVENT(TREE_INST_PREPARE);

	const uint32_t frameSlot = dev.GetFrameIndex();
	if (!m_srcInstBuf.UploadData(cmd, frameSlot, instances, uint64_t(instanceCount) * xrTreeInstancing::kTreeInstanceStride))
		return false;

	m_ready = true;

	CNativeGraphics* ng = (enableHiZ && bounds && ps_r4_gpu_tree_hiz && ps_r4_native_graphics && RImplementation.TargetMain)
		? RImplementation.TargetMain->m_native_gfx : nullptr;
	if (ng && ng->HasPrevHiZ())
	{
		const auto prevHiZBind = ng->GetHiZSrvBind();
		const u32 clearGroups = (bucketCount + 63u) / 64u;
		const u32 cullGroups = (instanceCount + 63u) / 64u;
		if (prevHiZBind.srv.IsValid() && clearGroups <= 65535u && cullGroups <= 65535u &&
			EnsureHiZShaders() && EnsureHiZBuffers(instanceCount, bucketCount))
		{
			if (m_srcBoundsBuf.UploadData(cmd, frameSlot, bounds, uint64_t(instanceCount) * sizeof(xrTreeInstancing::STreeBoundsGPU)) &&
				m_bucketMetaBuf.UploadData(cmd, frameSlot, buckets, uint64_t(bucketCount) * sizeof(xrTreeInstancing::STreeBucketMetaGPU)))
			{
				STreeCullCB cb{};
				cb.mPrevView = ng->GetPrevView();
				const u32 hizW = ng->GetWidth();
				const u32 hizH = ng->GetHeight();
				const u32 hizMips = ng->GetHiZMipCount();
				const Fmatrix& prevProj = ng->GetPrevProj();
				cb.vHiZParams.set(float(hizW), float(hizH), float(hizMips > 0 ? (hizMips - 1u) : 0u), 1.0f);
				cb.vPrevProjScale.set(_abs(prevProj._11), _abs(prevProj._22), prevProj._31, prevProj._32);
				cb.vCounts[0] = instanceCount;
				cb.vCounts[1] = bucketCount;
				cb.vCounts[2] = 0u;
				cb.vCounts[3] = 0u;

				const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
				if (cbSlice.IsValid())
				{
					const xrDX12::NativePass::SSrvBind srvs[4] = {
						xrDX12::NativePass::SSrvBind::FromBuffer(m_srcInstBuf),
						xrDX12::NativePass::SSrvBind::FromBuffer(m_srcBoundsBuf),
						xrDX12::NativePass::SSrvBind::FromBuffer(m_bucketMetaBuf),
						prevHiZBind
					};
					const xrDX12::NativePass::SUavBind uavs[2] = {
						xrDX12::NativePass::SUavBind::FromBuffer(m_culledBuf),
						xrDX12::NativePass::SUavBind::FromBuffer(m_indirectArgsBuf)
					};

					xrDX12::NativePass::DispatchCS(
						m_csClearArgs.get(), cbSlice, {},
						srvs, 4, uavs, 2, nullptr, 0,
						clearGroups, 1u, 1u);

					xrDX12::NativePass::DispatchCS(
						m_csCullTrees.get(), cbSlice, {},
						srvs, 4, uavs, 2, nullptr, 0,
						cullGroups, 1u, 1u);

					m_culledBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
					m_indirectArgsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
					dev.FlushBarriers(cmd);

					xrDX12::NativePass::ResetRCacheAfterNativePass();
					m_hizActive = true;
				}
			}
		}
	}

	if (!m_hizActive)
	{
		m_srcInstBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		dev.FlushBarriers(cmd);
	}

	return true;
}

void CGpuTreeInstancer::BindInstanceSRV() const
{
	if (!m_ready)
		return;
	const auto srv = m_hizActive ? m_culledBuf.GetSrv() : m_srcInstBuf.GetSrv();
	xrDX12::CDx12Backend::Instance().SetVsSRV(xrTreeInstancing::kTreeInstanceSrvSlot, srv);
}

void CGpuTreeInstancer::DrawBucket(u32 bucketIdx, u32 instanceCount, u32 baseVertex, u32 vertCount, u32 startIndex, u32 primCount) const
{
	if (!m_ready || instanceCount == 0 || primCount == 0)
		return;

	if (m_hizActive && m_indirectArgsBuf.IsValid())
	{
		RCache.RenderInstancedIndirect(D3DPT_TRIANGLELIST, m_indirectArgsBuf.GetResource(), bucketIdx * 20u);
	}
	else
	{
		RCache.RenderInstanced(D3DPT_TRIANGLELIST, instanceCount, baseVertex, 0, vertCount, startIndex, primCount);
	}
}

void CGpuTreeInstancer::EndPass()
{
	if (m_ready)
		xrDX12::CDx12Backend::Instance().SetVsSRV(xrTreeInstancing::kTreeInstanceSrvSlot, {});
	m_ready = false;
	m_hizActive = false;
}

#endif // USE_DX12
