#include "stdafx.h"

#if defined(USE_DX11)

#include "r4_grass_trails.h"
#include "r4_shader_cache.h"
#include "../xrRender/xrRender_console.h"
#include <cmath>
#include <cstdlib>

namespace
{
	template <typename T>
	void SafeReleaseTrail(T*& ptr)
	{
		if (ptr)
		{
			ptr->Release();
			ptr = nullptr;
		}
	}
}

CGrassTrails& CGrassTrails::Instance()
{
	static CGrassTrails s_instance;
	return s_instance;
}

void CGrassTrails::Destroy()
{
	for (int i = 0; i < 2; ++i)
	{
		SafeReleaseTrail(m_nearUav[i]);
		SafeReleaseTrail(m_nearSrv[i]);
		SafeReleaseTrail(m_nearTex[i]);
		SafeReleaseTrail(m_farUav[i]);
		SafeReleaseTrail(m_farSrv[i]);
		SafeReleaseTrail(m_farTex[i]);
	}
	SafeReleaseTrail(m_linearWrapSmp);
	SafeReleaseTrail(m_stampsSrv);
	SafeReleaseTrail(m_stampsBuf);
	SafeReleaseTrail(m_cb);
	SafeReleaseTrail(m_csTrails);

	m_attempted = false;
	m_ready = false;
	m_nearCurIdx = 0;
	m_farCurIdx = 0;
	m_nearCenterX = 0;
	m_nearCenterZ = 0;
	m_farCenterX = 0;
	m_farCenterZ = 0;
	m_nearValid = false;
	m_farValid = false;
}

void CGrassTrails::Clear()
{
	m_nearValid = false;
	m_farValid = false;

	if (HW.pContext && m_ready)
	{
		const FLOAT neutral[4] = { 0.0f, 0.5f, 0.5f, 0.0f };
		for (int i = 0; i < 2; ++i)
		{
			if (m_nearUav[i])
				HW.pContext->ClearUnorderedAccessViewFloat(m_nearUav[i], neutral);
			if (m_farUav[i])
				HW.pContext->ClearUnorderedAccessViewFloat(m_farUav[i], neutral);
		}
	}
}

bool CGrassTrails::EnsureResources()
{
	if (m_ready)
		return true;
	if (m_attempted || !HW.pDevice)
		return false;
	m_attempted = true;

	ID3DBlob* blob = nullptr;
	if (!CDX11ShaderCache::Instance().CompileOrLoadFromFile(
		"r3\\native_grass_trails.cs", "main", "cs_5_0", nullptr,
		CDX11ShaderCache::kNativeFastFlags, &blob, "GrassTrails"))
	{
		return false;
	}
	const HRESULT hrCs = HW.pDevice->CreateComputeShader(
		blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &m_csTrails);
	SafeReleaseTrail(blob);
	if (FAILED(hrCs) || !m_csTrails)
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth = (sizeof(SGrassTrailCB) + 15u) & ~15u;
	cbd.Usage = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(HW.pDevice->CreateBuffer(&cbd, nullptr, &m_cb)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_BUFFER_DESC sbd{};
	sbd.ByteWidth = MAX_STAMPS * sizeof(SGrassTrailStamp);
	sbd.Usage = D3D11_USAGE_DYNAMIC;
	sbd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	sbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	sbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	sbd.StructureByteStride = sizeof(SGrassTrailStamp);
	if (FAILED(HW.pDevice->CreateBuffer(&sbd, nullptr, &m_stampsBuf)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_SHADER_RESOURCE_VIEW_DESC ssrv{};
	ssrv.Format = DXGI_FORMAT_UNKNOWN;
	ssrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	ssrv.Buffer.FirstElement = 0;
	ssrv.Buffer.NumElements = MAX_STAMPS;
	if (FAILED(HW.pDevice->CreateShaderResourceView(m_stampsBuf, &ssrv, &m_stampsSrv)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_SAMPLER_DESC sd{};
	sd.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
	sd.AddressU = D3D11_TEXTURE_ADDRESS_WRAP;
	sd.AddressV = D3D11_TEXTURE_ADDRESS_WRAP;
	sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
	sd.MaxAnisotropy = 1;
	sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
	sd.MinLOD = 0.0f;
	sd.MaxLOD = D3D11_FLOAT32_MAX;
	if (FAILED(HW.pDevice->CreateSamplerState(&sd, &m_linearWrapSmp)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	auto createRingPair = [&](u32 res,
	                          ID3D11Texture2D* tex[2],
	                          ID3D11ShaderResourceView* srv[2],
	                          ID3D11UnorderedAccessView* uav[2]) -> bool
	{
		D3D11_TEXTURE2D_DESC td{};
		td.Width = res;
		td.Height = res;
		td.MipLevels = 1;
		td.ArraySize = 1;
		td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		td.SampleDesc.Count = 1;
		td.Usage = D3D11_USAGE_DEFAULT;
		td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

		const FLOAT neutral[4] = { 0.0f, 0.5f, 0.5f, 0.0f };
		for (int i = 0; i < 2; ++i)
		{
			if (FAILED(HW.pDevice->CreateTexture2D(&td, nullptr, &tex[i])))
				return false;
			if (FAILED(HW.pDevice->CreateShaderResourceView(tex[i], nullptr, &srv[i])))
				return false;
			if (FAILED(HW.pDevice->CreateUnorderedAccessView(tex[i], nullptr, &uav[i])))
				return false;
			if (HW.pContext)
				HW.pContext->ClearUnorderedAccessViewFloat(uav[i], neutral);
		}
		return true;
	};

	if (!createRingPair(NEAR_RES, m_nearTex, m_nearSrv, m_nearUav) ||
	    !createRingPair(FAR_RES, m_farTex, m_farSrv, m_farUav))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	m_ready = true;
	m_nearValid = false;
	m_farValid = false;
	Msg("* [GrassTrails] DX11 Toroidal Grass Trail Maps initialized (Near 256x256 @ 0.5m, Far 512x512 @ 2.0m).");
	return true;
}

void CGrassTrails::DispatchRing(ID3D11DeviceContext* ctx,
                                ID3D11ShaderResourceView* prevSrv,
                                ID3D11UnorderedAccessView* nextUav,
                                const SGrassTrailCB& cbData)
{
	D3D11_MAPPED_SUBRESOURCE mapped{};
	if (SUCCEEDED(ctx->Map(m_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
	{
		CopyMemory(mapped.pData, &cbData, sizeof(cbData));
		ctx->Unmap(m_cb, 0);
	}

	ID3D11ShaderResourceView* srvs[2] = { prevSrv, m_stampsSrv };
	ctx->CSSetShader(m_csTrails, nullptr, 0);
	ctx->CSSetConstantBuffers(0, 1, &m_cb);
	ctx->CSSetShaderResources(0, 2, srvs);
	ctx->CSSetUnorderedAccessViews(0, 1, &nextUav, nullptr);

	const u32 groups = (cbData.ringSize + 7u) / 8u;
	ctx->Dispatch(groups, groups, 1);

	ID3D11UnorderedAccessView* nullUav[1] = { nullptr };
	ID3D11ShaderResourceView* nullSrvs[2] = { nullptr, nullptr };
	ID3D11Buffer* nullCb[1] = { nullptr };
	ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
	ctx->CSSetShaderResources(0, 2, nullSrvs);
	ctx->CSSetConstantBuffers(0, 1, nullCb);
	ctx->CSSetShader(nullptr, nullptr, 0);
	RCache.InvalidateCSResources(2);
}

void CGrassTrails::Update(ID3D11DeviceContext* ctx, const Fvector& camPos, float dt,
                          const SGrassTrailStamp* stamps, u32 stampCount)
{
	if (!ps_r4_native_graphics || !ps_r__grass_trails)
	{
		if (m_nearValid || m_farValid)
			Clear();
		return;
	}
	if (!ctx || !EnsureResources())
		return;

	PROF_EVENT("CGrassTrails::Update", PROF_CAT(Rendering));
	PIX_EVENT(NATIVE_GRASS_TRAILS);

	const u32 count = (stamps && stampCount > 0) ? _min(stampCount, MAX_STAMPS) : 0u;
	if (count > 0)
	{
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (SUCCEEDED(ctx->Map(m_stampsBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
		{
			CopyMemory(mapped.pData, stamps, count * sizeof(SGrassTrailStamp));
			ctx->Unmap(m_stampsBuf, 0);
		}
	}

	const float clampedDt = clampr(dt, 0.0f, 0.1f);

	// 1. Near Ring (256x256 @ 0.5m/texel -> 128m x 128m)
	const int nearCX = static_cast<int>(floorf(camPos.x * NEAR_INV_CELL_SIZE));
	const int nearCZ = static_cast<int>(floorf(camPos.z * NEAR_INV_CELL_SIZE));
	const bool nearFullClear = !m_nearValid ||
		(std::abs(nearCX - m_nearCenterX) >= int(NEAR_RES)) ||
		(std::abs(nearCZ - m_nearCenterZ) >= int(NEAR_RES));

	SGrassTrailCB nearCb{};
	nearCb.curCenterX = nearCX;
	nearCb.curCenterZ = nearCZ;
	nearCb.prevCenterX = m_nearValid ? m_nearCenterX : nearCX;
	nearCb.prevCenterZ = m_nearValid ? m_nearCenterZ : nearCZ;
	nearCb.cellSize = NEAR_CELL_SIZE;
	nearCb.dt = clampedDt;
	nearCb.invRecoverySec = INV_RECOVERY_SEC;
	nearCb.ringSize = NEAR_RES;
	nearCb.stampCount = count;
	nearCb.fullClear = nearFullClear ? 1u : 0u;

	const u32 nearPrev = m_nearCurIdx;
	const u32 nearNext = 1u - m_nearCurIdx;
	DispatchRing(ctx, m_nearSrv[nearPrev], m_nearUav[nearNext], nearCb);
	m_nearCurIdx = nearNext;
	m_nearCenterX = nearCX;
	m_nearCenterZ = nearCZ;
	m_nearValid = true;

	// 2. Far Ring (512x512 @ 2.0m/texel -> 1024m x 1024m)
	const int farCX = static_cast<int>(floorf(camPos.x * FAR_INV_CELL_SIZE));
	const int farCZ = static_cast<int>(floorf(camPos.z * FAR_INV_CELL_SIZE));
	const bool farFullClear = !m_farValid ||
		(std::abs(farCX - m_farCenterX) >= int(FAR_RES)) ||
		(std::abs(farCZ - m_farCenterZ) >= int(FAR_RES));

	SGrassTrailCB farCb{};
	farCb.curCenterX = farCX;
	farCb.curCenterZ = farCZ;
	farCb.prevCenterX = m_farValid ? m_farCenterX : farCX;
	farCb.prevCenterZ = m_farValid ? m_farCenterZ : farCZ;
	farCb.cellSize = FAR_CELL_SIZE;
	farCb.dt = clampedDt;
	farCb.invRecoverySec = INV_RECOVERY_SEC;
	farCb.ringSize = FAR_RES;
	farCb.stampCount = count;
	farCb.fullClear = farFullClear ? 1u : 0u;

	const u32 farPrev = m_farCurIdx;
	const u32 farNext = 1u - m_farCurIdx;
	DispatchRing(ctx, m_farSrv[farPrev], m_farUav[farNext], farCb);
	m_farCurIdx = farNext;
	m_farCenterX = farCX;
	m_farCenterZ = farCZ;
	m_farValid = true;

	ctx->CSSetShader(nullptr, nullptr, 0);
}

#endif // USE_DX11
