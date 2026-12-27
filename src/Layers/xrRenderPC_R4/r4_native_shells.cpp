#include "stdafx.h"

#if defined(USE_DX11)

#include "r4_native_shells.h"
#include "r4_render_graph.h"
#include "r4_shader_cache.h"
#include "../xrRender/native_shells_mesh.h"
#include "../xrRender/xrRender_console.h"

#include <algorithm>
#include <cmath>

extern int ps_ssfx_is_underground;
extern void ComputeActiveSsfxJitter(float& outJitterX, float& outJitterY, float& outActiveFlag, float& outW);

namespace
{
	template <typename T>
	void SafeReleaseShell(T*& ptr)
	{
		if (ptr)
		{
			ptr->Release();
			ptr = nullptr;
		}
	}
}

CNativeShellsDX11& CNativeShellsDX11::Instance()
{
	static CNativeShellsDX11 s_instance;
	return s_instance;
}

void CNativeShellsDX11::OnLevelUnload()
{
	m_lastUploadedDwFrame = u32(-1);
	m_lastUploadedCount = 0u;
}

void CNativeShellsDX11::Destroy()
{
	SafeReleaseShell(m_blendOpaque);
	SafeReleaseShell(m_dsOpaque);
	SafeReleaseShell(m_rsNoCull);
	SafeReleaseShell(m_instancesSrv);
	SafeReleaseShell(m_instancesBuf);
	SafeReleaseShell(m_meshIb);
	SafeReleaseShell(m_meshVertsSrv);
	SafeReleaseShell(m_meshVertsBuf);
	SafeReleaseShell(m_cb);
	SafeReleaseShell(m_psShells);
	SafeReleaseShell(m_vsShells);

	m_attempted = false;
	m_ready = false;
	m_lastUploadedDwFrame = u32(-1);
	m_lastUploadedCount = 0u;
}

bool CNativeShellsDX11::EnsureResources()
{
	if (m_ready)
		return true;
	if (m_attempted || !HW.pDevice)
		return false;
	m_attempted = true;

	ID3DBlob* vsBlob = nullptr;
	ID3DBlob* psBlob = nullptr;
	if (!CDX11ShaderCache::Instance().CompileOrLoadFromFile(
			"r3\\native_shells.hlsl", "VSMain", "vs_5_0", nullptr,
			CDX11ShaderCache::kNativeFastFlags, &vsBlob, "DX11 NativeShells") ||
		!CDX11ShaderCache::Instance().CompileOrLoadFromFile(
			"r3\\native_shells.hlsl", "PSMain", "ps_5_0", nullptr,
			CDX11ShaderCache::kNativeFastFlags, &psBlob, "DX11 NativeShells"))
	{
		SafeReleaseShell(vsBlob);
		SafeReleaseShell(psBlob);
		return false;
	}

	const HRESULT hrVs = HW.pDevice->CreateVertexShader(
		vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &m_vsShells);
	const HRESULT hrPs = HW.pDevice->CreatePixelShader(
		psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &m_psShells);
	SafeReleaseShell(vsBlob);
	SafeReleaseShell(psBlob);
	if (FAILED(hrVs) || FAILED(hrPs) || !m_vsShells || !m_psShells)
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	// Constant buffer
	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth = (sizeof(SShellsPassCB) + 15u) & ~15u;
	cbd.Usage = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(HW.pDevice->CreateBuffer(&cbd, nullptr, &m_cb)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	// Build immutable procedural casing mesh VB (structured) & IB
	NativeShellsMesh::SShellMeshVertex verts[NativeShellsMesh::kVertexCount]{};
	uint16_t indices[NativeShellsMesh::kIndexCount]{};
	NativeShellsMesh::BuildProceduralCasingMesh(verts, indices);

	D3D11_BUFFER_DESC vbd{};
	vbd.ByteWidth = sizeof(verts);
	vbd.Usage = D3D11_USAGE_IMMUTABLE;
	vbd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	vbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	vbd.StructureByteStride = sizeof(NativeShellsMesh::SShellMeshVertex);
	D3D11_SUBRESOURCE_DATA vInit{};
	vInit.pSysMem = verts;
	if (FAILED(HW.pDevice->CreateBuffer(&vbd, &vInit, &m_meshVertsBuf)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_SHADER_RESOURCE_VIEW_DESC vsrv{};
	vsrv.Format = DXGI_FORMAT_UNKNOWN;
	vsrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	vsrv.Buffer.FirstElement = 0;
	vsrv.Buffer.NumElements = NativeShellsMesh::kVertexCount;
	if (FAILED(HW.pDevice->CreateShaderResourceView(m_meshVertsBuf, &vsrv, &m_meshVertsSrv)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_BUFFER_DESC ibd{};
	ibd.ByteWidth = sizeof(indices);
	ibd.Usage = D3D11_USAGE_IMMUTABLE;
	ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
	D3D11_SUBRESOURCE_DATA iInit{};
	iInit.pSysMem = indices;
	if (FAILED(HW.pDevice->CreateBuffer(&ibd, &iInit, &m_meshIb)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	// Dynamic structured instance buffer
	D3D11_BUFFER_DESC instBd{};
	instBd.ByteWidth = kMaxShells * sizeof(SShellInstanceGPU);
	instBd.Usage = D3D11_USAGE_DYNAMIC;
	instBd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	instBd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	instBd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	instBd.StructureByteStride = sizeof(SShellInstanceGPU);
	if (FAILED(HW.pDevice->CreateBuffer(&instBd, nullptr, &m_instancesBuf)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	D3D11_SHADER_RESOURCE_VIEW_DESC instSrv{};
	instSrv.Format = DXGI_FORMAT_UNKNOWN;
	instSrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	instSrv.Buffer.FirstElement = 0;
	instSrv.Buffer.NumElements = kMaxShells;
	if (FAILED(HW.pDevice->CreateShaderResourceView(m_instancesBuf, &instSrv, &m_instancesSrv)))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	// Pipeline state objects (opaque, no cull, LESSEQUAL depth test + write)
	D3D11_RASTERIZER_DESC rsd{};
	rsd.FillMode = D3D11_FILL_SOLID;
	rsd.CullMode = D3D11_CULL_NONE;
	rsd.DepthClipEnable = TRUE;
	rsd.MultisampleEnable = RImplementation.o.dx10_msaa ? TRUE : FALSE;
	if (FAILED(HW.pDevice->CreateRasterizerState(&rsd, &m_rsNoCull)))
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

bool CNativeShellsDX11::Render(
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
	if (!Device.m_rt_env.valid || Device.m_rt_env.physical_shell_count == 0u)
		return false;

	if (!HW.pContext || !colorRtv || width == 0u || height == 0u)
		return false;

	if (!EnsureResources())
		return false;

	const u32 count = _min(Device.m_rt_env.physical_shell_count, kMaxShells);
	if (count == 0u)
		return false;

	PROF_EVENT("DX11 CNativeShellsDX11::Render", PROF_CAT(Rendering));
	PIX_EVENT(NATIVE_PHYSICAL_SHELLS);

	// Upload instances once per frame (reused across SVP + Main passes)
	const u32 dwFrame = Device.m_rt_view.dwFrame;
	if (m_lastUploadedDwFrame != dwFrame || m_lastUploadedCount != count)
	{
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (FAILED(HW.pContext->Map(m_instancesBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
			return false;
		CopyMemory(mapped.pData, Device.m_rt_env.physical_shells, count * sizeof(SShellInstanceGPU));
		HW.pContext->Unmap(m_instancesBuf, 0);
		m_lastUploadedDwFrame = dwFrame;
		m_lastUploadedCount = count;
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

	SShellsPassCB cb{};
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
	cb.vFogParams.set(1.0f / (fogFar - fogNear), fogFar, 35.0f * 35.0f, useObjVel ? 1.0f : 0.0f);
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
		HW.pContext->RSSetState(m_rsNoCull);

		HW.pContext->IASetInputLayout(nullptr);
		HW.pContext->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		HW.pContext->IASetIndexBuffer(m_meshIb, DXGI_FORMAT_R16_UINT, 0);

		HW.pContext->VSSetShader(m_vsShells, nullptr, 0);
		HW.pContext->GSSetShader(nullptr, nullptr, 0);
		HW.pContext->HSSetShader(nullptr, nullptr, 0);
		HW.pContext->DSSetShader(nullptr, nullptr, 0);
		HW.pContext->PSSetShader(m_psShells, nullptr, 0);

		HW.pContext->VSSetConstantBuffers(0, 1, &m_cb);
		HW.pContext->PSSetConstantBuffers(0, 1, &m_cb);

		ID3D11ShaderResourceView* vsSrvs[2] = { m_meshVertsSrv, m_instancesSrv };
		HW.pContext->VSSetShaderResources(0, 2, vsSrvs);

		HW.pContext->DrawIndexedInstanced(NativeShellsMesh::kIndexCount, count, 0u, 0, 0u);

		// Cleanly unbind VS SRVs & CB before SNativePassStateGuard restores engine state
		ID3D11ShaderResourceView* nullSrvs[2] = { nullptr, nullptr };
		ID3D11Buffer* nullCb = nullptr;
		HW.pContext->VSSetShaderResources(0, 2, nullSrvs);
		HW.pContext->VSSetConstantBuffers(0, 1, &nullCb);
		HW.pContext->IASetIndexBuffer(nullptr, DXGI_FORMAT_R16_UINT, 0);
	}

	return true;
}

#endif // USE_DX11
