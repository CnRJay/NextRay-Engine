#include "stdafx.h"

#if defined(USE_DX11)

#include "r4_gpu_tree_instancer.h"
#include "r4_shader_cache.h"
#include "r4_native_graphics.h"
#include "../xrRender/xrRender_console.h"
#include "../xrRenderDX10/StateManager/dx10ShaderResourceStateCache.h"
#include <algorithm>
#include <cstring>

namespace
{
	template <typename T>
	void SafeReleaseTree(T*& p)
	{
		if (p)
		{
			p->Release();
			p = nullptr;
		}
	}
}

CGpuTreeInstancer& CGpuTreeInstancer::Instance()
{
	static CGpuTreeInstancer s_instance;
	return s_instance;
}

void CGpuTreeInstancer::Destroy()
{
	SafeReleaseTree(m_csClearArgs);
	SafeReleaseTree(m_csCullTrees);
	SafeReleaseTree(m_cb);
	SafeReleaseTree(m_srcInstSrv);
	SafeReleaseTree(m_srcInstBuf);
	SafeReleaseTree(m_srcBoundsSrv);
	SafeReleaseTree(m_srcBoundsBuf);
	SafeReleaseTree(m_bucketMetaSrv);
	SafeReleaseTree(m_bucketMetaBuf);
	SafeReleaseTree(m_culledUav);
	SafeReleaseTree(m_culledSrv);
	SafeReleaseTree(m_culledBuf);
	SafeReleaseTree(m_indirectArgsUav);
	SafeReleaseTree(m_indirectArgsBuf);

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
	if (!HW.pDevice)
		return false;
	if (instanceCount <= m_srcCap && m_srcInstBuf && m_srcInstSrv)
		return true;

	u32 newCap = std::max(4096u, m_srcCap ? (m_srcCap * 2u) : 4096u);
	while (newCap < instanceCount)
		newCap *= 2u;

	SafeReleaseTree(m_srcInstSrv);
	SafeReleaseTree(m_srcInstBuf);
	m_srcCap = 0;

	const u64 bytes = u64(newCap) * u64(xrTreeInstancing::kTreeInstanceStride);
	if (bytes > 0x7FFFFFFFull)
		return false;

	D3D11_BUFFER_DESC bd{};
	bd.ByteWidth = u32(bytes);
	bd.Usage = D3D11_USAGE_DYNAMIC;
	bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	bd.StructureByteStride = xrTreeInstancing::kTreeInstanceStride;
	if (FAILED(HW.pDevice->CreateBuffer(&bd, nullptr, &m_srcInstBuf)))
		return false;

	D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
	srvd.Format = DXGI_FORMAT_UNKNOWN;
	srvd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	srvd.Buffer.FirstElement = 0;
	srvd.Buffer.NumElements = newCap;
	if (FAILED(HW.pDevice->CreateShaderResourceView(m_srcInstBuf, &srvd, &m_srcInstSrv)))
	{
		SafeReleaseTree(m_srcInstBuf);
		return false;
	}

	m_srcCap = newCap;
	return true;
}

bool CGpuTreeInstancer::EnsureHiZShaders()
{
	if (m_shadersReady)
		return true;
	if (m_shadersAttempted || !HW.pDevice)
		return false;
	m_shadersAttempted = true;

	ID3DBlob* blobClear = nullptr;
	if (!CDX11ShaderCache::Instance().CompileOrLoadFromFile(
		"r3\\native_tree_cull.cs", "CSClearTreeArgs", "cs_5_0", nullptr, CDX11ShaderCache::kNativeFastFlags, &blobClear, "GpuTreeCull"))
	{
		return false;
	}
	HW.pDevice->CreateComputeShader(blobClear->GetBufferPointer(), blobClear->GetBufferSize(), nullptr, &m_csClearArgs);
	SafeReleaseTree(blobClear);

	ID3DBlob* blobCull = nullptr;
	if (!CDX11ShaderCache::Instance().CompileOrLoadFromFile(
		"r3\\native_tree_cull.cs", "CSCullTrees", "cs_5_0", nullptr, CDX11ShaderCache::kNativeFastFlags, &blobCull, "GpuTreeCull"))
	{
		SafeReleaseTree(m_csClearArgs);
		return false;
	}
	HW.pDevice->CreateComputeShader(blobCull->GetBufferPointer(), blobCull->GetBufferSize(), nullptr, &m_csCullTrees);
	SafeReleaseTree(blobCull);

	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth = (sizeof(STreeCullCB) + 15u) & ~15u;
	cbd.Usage = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(HW.pDevice->CreateBuffer(&cbd, nullptr, &m_cb)) || !m_csClearArgs || !m_csCullTrees)
	{
		SafeReleaseTree(m_csClearArgs);
		SafeReleaseTree(m_csCullTrees);
		SafeReleaseTree(m_cb);
		return false;
	}

	m_shadersReady = true;
	Msg("* [GpuTreeInstancer] DX11 GPU Tree Instancing + Compute Hi-Z Indirect Culler initialized.");
	return true;
}

bool CGpuTreeInstancer::EnsureHiZBuffers(u32 instanceCount, u32 bucketCount)
{
	if (!HW.pDevice)
		return false;

	if (instanceCount > m_hizInstCap || !m_srcBoundsBuf || !m_srcBoundsSrv || !m_culledBuf || !m_culledSrv || !m_culledUav)
	{
		u32 newCap = std::max(4096u, m_hizInstCap ? (m_hizInstCap * 2u) : 4096u);
		while (newCap < instanceCount)
			newCap *= 2u;

		SafeReleaseTree(m_srcBoundsSrv);
		SafeReleaseTree(m_srcBoundsBuf);
		SafeReleaseTree(m_culledUav);
		SafeReleaseTree(m_culledSrv);
		SafeReleaseTree(m_culledBuf);
		m_hizInstCap = 0;

		const u64 boundsBytes = u64(newCap) * u64(sizeof(xrTreeInstancing::STreeBoundsGPU));
		const u64 culledBytes = u64(newCap) * u64(xrTreeInstancing::kTreeInstanceStride);
		if (boundsBytes > 0x7FFFFFFFull || culledBytes > 0x7FFFFFFFull)
			return false;

		D3D11_BUFFER_DESC bbd{};
		bbd.ByteWidth = u32(boundsBytes);
		bbd.Usage = D3D11_USAGE_DYNAMIC;
		bbd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		bbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		bbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		bbd.StructureByteStride = sizeof(xrTreeInstancing::STreeBoundsGPU);
		if (FAILED(HW.pDevice->CreateBuffer(&bbd, nullptr, &m_srcBoundsBuf)))
			return false;

		D3D11_SHADER_RESOURCE_VIEW_DESC bsrv{};
		bsrv.Format = DXGI_FORMAT_UNKNOWN;
		bsrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
		bsrv.Buffer.FirstElement = 0;
		bsrv.Buffer.NumElements = newCap;
		if (FAILED(HW.pDevice->CreateShaderResourceView(m_srcBoundsBuf, &bsrv, &m_srcBoundsSrv)))
		{
			SafeReleaseTree(m_srcBoundsBuf);
			return false;
		}

		D3D11_BUFFER_DESC cbd{};
		cbd.ByteWidth = u32(culledBytes);
		cbd.Usage = D3D11_USAGE_DEFAULT;
		cbd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
		cbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		cbd.StructureByteStride = xrTreeInstancing::kTreeInstanceStride;
		if (FAILED(HW.pDevice->CreateBuffer(&cbd, nullptr, &m_culledBuf)))
		{
			SafeReleaseTree(m_srcBoundsSrv);
			SafeReleaseTree(m_srcBoundsBuf);
			return false;
		}

		D3D11_SHADER_RESOURCE_VIEW_DESC csrv{};
		csrv.Format = DXGI_FORMAT_UNKNOWN;
		csrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
		csrv.Buffer.FirstElement = 0;
		csrv.Buffer.NumElements = newCap;
		if (FAILED(HW.pDevice->CreateShaderResourceView(m_culledBuf, &csrv, &m_culledSrv)))
		{
			SafeReleaseTree(m_culledBuf);
			SafeReleaseTree(m_srcBoundsSrv);
			SafeReleaseTree(m_srcBoundsBuf);
			return false;
		}

		D3D11_UNORDERED_ACCESS_VIEW_DESC cuav{};
		cuav.Format = DXGI_FORMAT_UNKNOWN;
		cuav.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
		cuav.Buffer.FirstElement = 0;
		cuav.Buffer.NumElements = newCap;
		if (FAILED(HW.pDevice->CreateUnorderedAccessView(m_culledBuf, &cuav, &m_culledUav)))
		{
			SafeReleaseTree(m_culledSrv);
			SafeReleaseTree(m_culledBuf);
			SafeReleaseTree(m_srcBoundsSrv);
			SafeReleaseTree(m_srcBoundsBuf);
			return false;
		}

		m_hizInstCap = newCap;
	}

	if (bucketCount > m_bucketCap || !m_indirectArgsBuf || !m_indirectArgsUav || !m_bucketMetaBuf || !m_bucketMetaSrv)
	{
		u32 newBuckets = std::max(256u, m_bucketCap ? (m_bucketCap * 2u) : 256u);
		while (newBuckets < bucketCount)
			newBuckets *= 2u;

		SafeReleaseTree(m_indirectArgsUav);
		SafeReleaseTree(m_indirectArgsBuf);
		SafeReleaseTree(m_bucketMetaSrv);
		SafeReleaseTree(m_bucketMetaBuf);
		m_bucketCap = 0;

		const u64 argBytes = u64(newBuckets) * 20ull;
		const u64 metaBytes = u64(newBuckets) * u64(sizeof(xrTreeInstancing::STreeBucketMetaGPU));
		if (argBytes > 0x7FFFFFFFull || metaBytes > 0x7FFFFFFFull)
			return false;

		D3D11_BUFFER_DESC argDesc{};
		argDesc.ByteWidth = u32(argBytes);
		argDesc.Usage = D3D11_USAGE_DEFAULT;
		argDesc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
		argDesc.MiscFlags = D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS | D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
		if (FAILED(HW.pDevice->CreateBuffer(&argDesc, nullptr, &m_indirectArgsBuf)))
			return false;

		D3D11_UNORDERED_ACCESS_VIEW_DESC argUav{};
		argUav.Format = DXGI_FORMAT_R32_TYPELESS;
		argUav.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
		argUav.Buffer.FirstElement = 0;
		argUav.Buffer.NumElements = newBuckets * 5u;
		argUav.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
		if (FAILED(HW.pDevice->CreateUnorderedAccessView(m_indirectArgsBuf, &argUav, &m_indirectArgsUav)))
		{
			SafeReleaseTree(m_indirectArgsBuf);
			return false;
		}

		D3D11_BUFFER_DESC metaDesc{};
		metaDesc.ByteWidth = u32(metaBytes);
		metaDesc.Usage = D3D11_USAGE_DYNAMIC;
		metaDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		metaDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		metaDesc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		metaDesc.StructureByteStride = sizeof(xrTreeInstancing::STreeBucketMetaGPU);
		if (FAILED(HW.pDevice->CreateBuffer(&metaDesc, nullptr, &m_bucketMetaBuf)))
		{
			SafeReleaseTree(m_indirectArgsUav);
			SafeReleaseTree(m_indirectArgsBuf);
			return false;
		}

		D3D11_SHADER_RESOURCE_VIEW_DESC metaSrv{};
		metaSrv.Format = DXGI_FORMAT_UNKNOWN;
		metaSrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
		metaSrv.Buffer.FirstElement = 0;
		metaSrv.Buffer.NumElements = newBuckets;
		if (FAILED(HW.pDevice->CreateShaderResourceView(m_bucketMetaBuf, &metaSrv, &m_bucketMetaSrv)))
		{
			SafeReleaseTree(m_bucketMetaBuf);
			SafeReleaseTree(m_indirectArgsUav);
			SafeReleaseTree(m_indirectArgsBuf);
			return false;
		}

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

	ID3D11DeviceContext* ctx = HW.pContext;
	if (!ctx || !instances || instanceCount == 0 || !buckets || bucketCount == 0)
		return false;

	if (!EnsureSrcInstanceBuffer(instanceCount))
		return false;

	PROF_EVENT("CGpuTreeInstancer::PreparePass", PROF_CAT(Rendering));

	// Single per-pass upload of all visible tree instances
	D3D11_MAPPED_SUBRESOURCE mapped{};
	if (FAILED(ctx->Map(m_srcInstBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
		return false;
	std::memcpy(mapped.pData, instances, size_t(instanceCount) * xrTreeInstancing::kTreeInstanceStride);
	ctx->Unmap(m_srcInstBuf, 0);

	m_ready = true;

	// Optional GPU compute previous-frame Hi-Z occlusion culling (main G-buffer only)
	CNativeGraphics* ng = (enableHiZ && bounds && ps_r4_gpu_tree_hiz && ps_r4_native_graphics && RImplementation.Target)
		? RImplementation.Target->m_native_gfx : nullptr;
	if (ng && ng->HasPrevHiZ() && ng->GetHiZSrv() != nullptr)
	{
		const u32 clearGroups = (bucketCount + 63u) / 64u;
		const u32 cullGroups = (instanceCount + 63u) / 64u;
		if (clearGroups <= 65535u && cullGroups <= 65535u &&
			EnsureHiZShaders() && EnsureHiZBuffers(instanceCount, bucketCount))
		{
			if (SUCCEEDED(ctx->Map(m_srcBoundsBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
			{
				std::memcpy(mapped.pData, bounds, size_t(instanceCount) * sizeof(xrTreeInstancing::STreeBoundsGPU));
				ctx->Unmap(m_srcBoundsBuf, 0);

				if (SUCCEEDED(ctx->Map(m_bucketMetaBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
				{
					std::memcpy(mapped.pData, buckets, size_t(bucketCount) * sizeof(xrTreeInstancing::STreeBucketMetaGPU));
					ctx->Unmap(m_bucketMetaBuf, 0);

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

					if (SUCCEEDED(ctx->Map(m_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
					{
						std::memcpy(mapped.pData, &cb, sizeof(cb));
						ctx->Unmap(m_cb, 0);

						// Unbind VS SRV slot 4 before binding m_culledUav as compute output
						SRVSManager.SetVSResource(xrTreeInstancing::kTreeInstanceSrvSlot, nullptr);
						SRVSManager.Apply();

						ID3D11ShaderResourceView* csSrvs[4] = { m_srcInstSrv, m_srcBoundsSrv, m_bucketMetaSrv, ng->GetHiZSrv() };
						ID3D11UnorderedAccessView* csUavs[2] = { m_culledUav, m_indirectArgsUav };

						ctx->CSSetConstantBuffers(0, 1, &m_cb);
						ctx->CSSetShaderResources(0, 4, csSrvs);
						ctx->CSSetUnorderedAccessViews(0, 2, csUavs, nullptr);

						ctx->CSSetShader(m_csClearArgs, nullptr, 0);
						ctx->Dispatch(clearGroups, 1u, 1u);

						ctx->CSSetShader(m_csCullTrees, nullptr, 0);
						ctx->Dispatch(cullGroups, 1u, 1u);

						ID3D11UnorderedAccessView* nullUavs[2] = {};
						ID3D11ShaderResourceView* nullSrvs[4] = {};
						ID3D11Buffer* nullCb = nullptr;
						ctx->CSSetShader(nullptr, nullptr, 0);
						ctx->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);
						ctx->CSSetShaderResources(0, 4, nullSrvs);
						ctx->CSSetConstantBuffers(0, 1, &nullCb);
						RCache.InvalidateCSResources(4);

						m_hizActive = true;
					}
				}
			}
		}
	}

	return true;
}

void CGpuTreeInstancer::BindInstanceSRV() const
{
	if (!m_ready)
		return;
	SRVSManager.SetVSResource(xrTreeInstancing::kTreeInstanceSrvSlot, m_hizActive ? m_culledSrv : m_srcInstSrv);
}

void CGpuTreeInstancer::DrawBucket(u32 bucketIdx, u32 instanceCount, u32 baseVertex, u32 vertCount, u32 startIndex, u32 primCount) const
{
	if (!m_ready || instanceCount == 0 || primCount == 0)
		return;

	if (m_hizActive && m_indirectArgsBuf)
	{
		RCache.RenderInstancedIndirect(D3DPT_TRIANGLELIST, m_indirectArgsBuf, bucketIdx * 20u);
	}
	else
	{
		RCache.RenderInstanced(D3DPT_TRIANGLELIST, instanceCount, baseVertex, 0, vertCount, startIndex, primCount);
	}
}

void CGpuTreeInstancer::EndPass()
{
	if (m_ready)
		SRVSManager.SetVSResource(xrTreeInstancing::kTreeInstanceSrvSlot, nullptr);
	m_ready = false;
	m_hizActive = false;
}

#endif // USE_DX11
