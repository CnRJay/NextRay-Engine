#include "stdafx.h"

#if defined(USE_DX11)

#include "r4_native_fracture.h"
#include "r4_render_graph.h"
#include "r4_shader_cache.h"
#include "../xrRender/xrRender_console.h"

#include <algorithm>
#include <cmath>

extern int ps_ssfx_is_underground;
extern void ComputeActiveSsfxJitter(float& outJitterX, float& outJitterY, float& outActiveFlag, float& outW);

namespace
{
	template <typename T>
	void SafeReleaseFracture(T*& ptr)
	{
		if (ptr)
		{
			ptr->Release();
			ptr = nullptr;
		}
	}
}

CNativeFractureDX11& CNativeFractureDX11::Instance()
{
	static CNativeFractureDX11 s_instance;
	return s_instance;
}

void CNativeFractureDX11::OnLevelUnload()
{
	m_lastUploadedMeshVer       = u64(-1);
	m_lastUploadedVertCount     = 0u;
	m_lastUploadedDwFrame       = u32(-1);
	m_lastUploadedShardCount    = 0u;
	m_lastUploadedShardsMeshVer = u64(-1);
}

void CNativeFractureDX11::Destroy()
{
	SafeReleaseFracture(m_blendOpaque);
	SafeReleaseFracture(m_dsOpaque);
	SafeReleaseFracture(m_rsBackCull);
	SafeReleaseFracture(m_shardsSrv);
	SafeReleaseFracture(m_shardsBuf);
	SafeReleaseFracture(m_vertsSrv);
	SafeReleaseFracture(m_vertsBuf);
	SafeReleaseFracture(m_cb);
	SafeReleaseFracture(m_psFracture);
	SafeReleaseFracture(m_vsFracture);

	m_attempted                 = false;
	m_ready                     = false;
	m_vertsCapacity             = 0u;
	m_lastUploadedMeshVer       = u64(-1);
	m_lastUploadedVertCount     = 0u;
	m_lastUploadedDwFrame       = u32(-1);
	m_lastUploadedShardCount    = 0u;
	m_lastUploadedShardsMeshVer = u64(-1);
}

bool CNativeFractureDX11::EnsureResources()
{
	if (m_ready)
		return true;
	if (m_attempted || !HW.pDevice)
		return false;
	m_attempted = true;

	ID3DBlob* vsBlob = nullptr;
	ID3DBlob* psBlob = nullptr;
	if (!CDX11ShaderCache::Instance().CompileOrLoadFromFile(
			"r3\\native_fracture.hlsl", "VSMain", "vs_5_0", nullptr,
			CDX11ShaderCache::kNativeFastFlags, &vsBlob, "DX11 NativeFracture") ||
		!CDX11ShaderCache::Instance().CompileOrLoadFromFile(
			"r3\\native_fracture.hlsl", "PSMain", "ps_5_0", nullptr,
			CDX11ShaderCache::kNativeFastFlags, &psBlob, "DX11 NativeFracture"))
	{
		SafeReleaseFracture(vsBlob);
		SafeReleaseFracture(psBlob);
		return false;
	}

	const HRESULT hrVs = HW.pDevice->CreateVertexShader(
		vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &m_vsFracture);
	const HRESULT hrPs = HW.pDevice->CreatePixelShader(
		psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &m_psFracture);
	SafeReleaseFracture(vsBlob);
	SafeReleaseFracture(psBlob);
	if (FAILED(hrVs) || FAILED(hrPs) || !m_vsFracture || !m_psFracture)
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	// Pass CB
	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth = (sizeof(SFracturePassCB) + 15u) & ~15u;
	cbd.Usage = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(HW.pDevice->CreateBuffer(&cbd, nullptr, &m_cb)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	// Dynamic structured buffer for per-frame shard 3x4 transforms (64 * 112B = 7 KB)
	D3D11_BUFFER_DESC sbd{};
	sbd.ByteWidth = kMaxShards * sizeof(SFractureShardGPU);
	sbd.Usage = D3D11_USAGE_DYNAMIC;
	sbd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	sbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	sbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	sbd.StructureByteStride = sizeof(SFractureShardGPU);
	if (FAILED(HW.pDevice->CreateBuffer(&sbd, nullptr, &m_shardsBuf)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_SHADER_RESOURCE_VIEW_DESC ssrv{};
	ssrv.Format = DXGI_FORMAT_UNKNOWN;
	ssrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	ssrv.Buffer.FirstElement = 0;
	ssrv.Buffer.NumElements = kMaxShards;
	if (FAILED(HW.pDevice->CreateShaderResourceView(m_shardsBuf, &ssrv, &m_shardsSrv)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	// Opaque back-face culled (CW front face matches X-Ray CULL_CCW), LESSEQUAL depth test + write
	D3D11_RASTERIZER_DESC rsd{};
	rsd.FillMode = D3D11_FILL_SOLID;
	rsd.CullMode = D3D11_CULL_BACK;
	rsd.FrontCounterClockwise = FALSE;
	rsd.DepthClipEnable = TRUE;
	rsd.MultisampleEnable = RImplementation.o.dx10_msaa ? TRUE : FALSE;
	if (FAILED(HW.pDevice->CreateRasterizerState(&rsd, &m_rsBackCull)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_DEPTH_STENCIL_DESC dsd{};
	dsd.DepthEnable = TRUE;
	dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
	dsd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
	dsd.StencilEnable = FALSE;
	if (FAILED(HW.pDevice->CreateDepthStencilState(&dsd, &m_dsOpaque)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_BLEND_DESC bsd{};
	bsd.AlphaToCoverageEnable = FALSE;
	bsd.IndependentBlendEnable = FALSE;
	bsd.RenderTarget[0].BlendEnable = FALSE;
	bsd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	if (FAILED(HW.pDevice->CreateBlendState(&bsd, &m_blendOpaque)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	m_ready = true;
	return true;
}

bool CNativeFractureDX11::EnsureVertexBufferCapacity(u32 requiredVerts)
{
	if (!HW.pDevice || requiredVerts == 0u)
		return false;

	const u32 clampedReq = _min(requiredVerts, kMaxVertices);
	if (m_vertsBuf && m_vertsSrv && m_vertsCapacity >= clampedReq)
		return true;

	u32 newCap = std::max(m_vertsCapacity * 2u, 4096u);
	while (newCap < clampedReq && newCap < kMaxVertices)
		newCap = _min(newCap * 2u, kMaxVertices);
	newCap = std::max(newCap, clampedReq);

	SafeReleaseFracture(m_vertsSrv);
	SafeReleaseFracture(m_vertsBuf);
	m_vertsCapacity = 0u;
	m_lastUploadedMeshVer = u64(-1);

	D3D11_BUFFER_DESC vbd{};
	vbd.ByteWidth = newCap * sizeof(SFractureVertexGPU);
	vbd.Usage = D3D11_USAGE_DYNAMIC;
	vbd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	vbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	vbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	vbd.StructureByteStride = sizeof(SFractureVertexGPU);
	if (FAILED(HW.pDevice->CreateBuffer(&vbd, nullptr, &m_vertsBuf)))
		return false;

	D3D11_SHADER_RESOURCE_VIEW_DESC vsrv{};
	vsrv.Format = DXGI_FORMAT_UNKNOWN;
	vsrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	vsrv.Buffer.FirstElement = 0;
	vsrv.Buffer.NumElements = newCap;
	if (FAILED(HW.pDevice->CreateShaderResourceView(m_vertsBuf, &vsrv, &m_vertsSrv)))
	{
		SafeReleaseFracture(m_vertsBuf);
		return false;
	}

	m_vertsCapacity = newCap;
	return true;
}

bool CNativeFractureDX11::Render(
	ID3D11RenderTargetView* colorRtv,
	ID3D11RenderTargetView* heatRtv,
	ID3D11RenderTargetView* mvRtv,
	ID3D11DepthStencilView* depthDsv,
	u32 width,
	u32 height,
	bool isSVP,
	const Fmatrix& viewMat,
	const Fmatrix& viewProjMat,
	const Fmatrix& prevViewProjMat,
	const Fvector& camPos,
	bool sunEnabled)
{
	if (!Device.m_rt_env.valid ||
		Device.m_rt_env.fracture_shard_count == 0u ||
		Device.m_rt_env.fracture_verts.empty())
	{
		return false;
	}

	if (!HW.pContext || !colorRtv || width == 0u || height == 0u)
		return false;

	const u32 shardCount = _min(Device.m_rt_env.fracture_shard_count, kMaxShards);
	const u32 vertCount  = _min(static_cast<u32>(Device.m_rt_env.fracture_verts.size()), kMaxVertices);
	if (shardCount == 0u || vertCount < 3u)
		return false;

	if (!EnsureResources() || !EnsureVertexBufferCapacity(vertCount))
		return false;

	PROF_EVENT("DX11 CNativeFractureDX11::Render", PROF_CAT(Rendering));
	PIX_EVENT(NATIVE_MESH_FRACTURE);

	// Upload fractured vertex buffer ONLY when shards spawn or evict
	const u64 meshVer = Device.m_rt_env.fracture_mesh_version;
	if (m_lastUploadedMeshVer != meshVer || m_lastUploadedVertCount != vertCount)
	{
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (FAILED(HW.pContext->Map(m_vertsBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
			return false;
		CopyMemory(mapped.pData, Device.m_rt_env.fracture_verts.data(), vertCount * sizeof(SFractureVertexGPU));
		HW.pContext->Unmap(m_vertsBuf, 0);
		m_lastUploadedMeshVer   = meshVer;
		m_lastUploadedVertCount = vertCount;
	}

	// Upload shard transforms once per rendered frame (reused cleanly across SVP + Main passes;
	// also re-upload if meshVer changed due to same-frame full-pool FIFO eviction + spawn)
	const u32 dwFrame = Device.m_rt_view.dwFrame;
	if (m_lastUploadedDwFrame != dwFrame ||
		m_lastUploadedShardCount != shardCount ||
		m_lastUploadedShardsMeshVer != meshVer)
	{
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (FAILED(HW.pContext->Map(m_shardsBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
			return false;
		CopyMemory(mapped.pData, Device.m_rt_env.fracture_shards, shardCount * sizeof(SFractureShardGPU));
		HW.pContext->Unmap(m_shardsBuf, 0);
		m_lastUploadedDwFrame       = dwFrame;
		m_lastUploadedShardCount    = shardCount;
		m_lastUploadedShardsMeshVer = meshVer;
	}

	// Build RT-safe lighting & camera CB
	const auto& env = Device.m_rt_env;
	Fvector toSun{ -env.sun_dir.x, -env.sun_dir.y, -env.sun_dir.z };
	if (toSun.square_magnitude() > 1e-6f)
		toSun.normalize();
	else
		toSun.set(0.0f, 1.0f, 0.0f);

	const bool sunActive = sunEnabled && (toSun.y > 0.02f) &&
		(env.sun_color.x + env.sun_color.y + env.sun_color.z > 1e-4f);

	const float fogNear = env.fog_near;
	const float fogFar  = std::max(env.fog_far, fogNear + 1.0f);

	const float frameDt = CRenderThread::IsOnRenderThread() ? Device.m_rt_view.fTimeDelta : Device.fTimeDelta;
	const bool useObjVel = !Device.Paused() && (frameDt > EPS_S);

	float jitterX = 0.0f, jitterY = 0.0f, jitterFlag = 0.0f, jitterW = 0.0f;
	if (!isSVP)
		ComputeActiveSsfxJitter(jitterX, jitterY, jitterFlag, jitterW);

	SFracturePassCB cb{};
	cb.mViewProj     = viewProjMat;
	cb.mPrevViewProj = prevViewProjMat;
	cb.mView         = viewMat;
	cb.vCameraPos.set(camPos.x, camPos.y, camPos.z, isSVP ? 1.0f : 0.0f);
	cb.vSunDirWorld.set(toSun.x, toSun.y, toSun.z, sunActive ? 1.0f : 0.0f);
	cb.vSunColor.set(
		env.sun_color.x * ps_r2_sun_lumscale,
		env.sun_color.y * ps_r2_sun_lumscale,
		env.sun_color.z * ps_r2_sun_lumscale,
		ps_r2_sun_lumscale);
	cb.vHemiColor.set(
		env.hemi_color.x * 2.0f * ps_r2_sun_lumscale_hemi,
		env.hemi_color.y * 2.0f * ps_r2_sun_lumscale_hemi,
		env.hemi_color.z * 2.0f * ps_r2_sun_lumscale_hemi,
		ps_ssfx_is_underground ? 1.0f : 0.0f);
	cb.vAmbientColor.set(
		_max(env.ambient.x * 2.0f, 0.015f) * ps_r2_sun_lumscale_amb,
		_max(env.ambient.y * 2.0f, 0.015f) * ps_r2_sun_lumscale_amb,
		_max(env.ambient.z * 2.0f, 0.015f) * ps_r2_sun_lumscale_amb,
		1.0f);
	cb.vFogColor.set(env.fog_color.x, env.fog_color.y, env.fog_color.z, fogNear);
	cb.vFogParams.set(1.0f / (fogFar - fogNear), fogFar, 120.0f * 120.0f, useObjVel ? 1.0f : 0.0f);
	cb.vJitter.set(jitterX, jitterY, 0.0f, 0.0f);

	{
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (FAILED(HW.pContext->Map(m_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
			return false;
		CopyMemory(mapped.pData, &cb, sizeof(cb));
		HW.pContext->Unmap(m_cb, 0);
	}

	{
		SNativePassStateGuard stateGuard(HW.pContext, 0u, true);

		D3D11_VIEWPORT vp{};
		vp.TopLeftX = 0.0f;
		vp.TopLeftY = 0.0f;
		vp.Width = float(width);
		vp.Height = float(height);
		vp.MinDepth = 0.0f;
		vp.MaxDepth = 1.0f;
		HW.pContext->RSSetViewports(1, &vp);

		ID3D11RenderTargetView* rtvs[3] = { colorRtv, heatRtv, mvRtv };
		const UINT numRtvs = mvRtv ? 3u : (heatRtv ? 2u : 1u);
		HW.pContext->OMSetRenderTargets(numRtvs, rtvs, depthDsv);

		const FLOAT blendFactor[4] = { 0.f, 0.f, 0.f, 0.f };
		HW.pContext->OMSetBlendState(m_blendOpaque, blendFactor, 0xffffffff);
		HW.pContext->OMSetDepthStencilState(m_dsOpaque, 0);
		HW.pContext->RSSetState(m_rsBackCull);

		HW.pContext->IASetInputLayout(nullptr);
		HW.pContext->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

		HW.pContext->VSSetShader(m_vsFracture, nullptr, 0);
		HW.pContext->GSSetShader(nullptr, nullptr, 0);
		HW.pContext->HSSetShader(nullptr, nullptr, 0);
		HW.pContext->DSSetShader(nullptr, nullptr, 0);
		HW.pContext->PSSetShader(m_psFracture, nullptr, 0);

		HW.pContext->VSSetConstantBuffers(0, 1, &m_cb);
		HW.pContext->PSSetConstantBuffers(0, 1, &m_cb);

		ID3D11ShaderResourceView* vsSrvs[2] = { m_vertsSrv, m_shardsSrv };
		HW.pContext->VSSetShaderResources(0, 2, vsSrvs);

		HW.pContext->Draw(vertCount, 0u);

		ID3D11ShaderResourceView* nullSrvs[2] = { nullptr, nullptr };
		ID3D11Buffer* nullCb = nullptr;
		HW.pContext->VSSetShaderResources(0, 2, nullSrvs);
		HW.pContext->VSSetConstantBuffers(0, 1, &nullCb);
	}

	return true;
}

#endif // USE_DX11
