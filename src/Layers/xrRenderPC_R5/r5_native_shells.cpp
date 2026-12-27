#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_native_shells.h"
#include "../xrRender/native_shells_mesh.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_resource_base.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../xrRender/xrRender_console.h"

#include <algorithm>
#include <cmath>

extern int ps_ssfx_is_underground;
extern void ComputeActiveSsfxJitter(float& outJitterX, float& outJitterY, float& outActiveFlag, float& outW);

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileShellsDxil(
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage,
		const D3D_SHADER_MACRO* macros,
		bool enable16Bit)
	{
		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			"native_shells.hlsl", entryPoint, profile, macros, enable16Bit, dxil, "DX12 NativeShells") || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string("native_shells.hlsl:") + entryPoint;
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), stage, xrDX12::EShaderFormat::DXC_DXIL_SM66, fullName.c_str()))
			return nullptr;
		return mod;
	}

	struct SPipelineResetGuard
	{
		xrDX12::CDx12Backend& backend;
		bool armed = false;
		~SPipelineResetGuard()
		{
			if (armed)
			{
				backend.InvalidateBoundPipeline();
				xrDX12::NativePass::ResetRCacheAfterNativePass();
			}
		}
	};
}

CNativeShellsDX12& CNativeShellsDX12::Instance()
{
	static CNativeShellsDX12 s_instance;
	return s_instance;
}

bool CNativeShellsDX12::EnsureShaders()
{
	if (m_shadersReady.load(std::memory_order_acquire))
		return true;
	if (m_shadersAttempted || m_shaderFailed.load(std::memory_order_acquire))
		return false;
	m_shadersAttempted = true;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!dev.IsCreated() || !dev.GetCaps().supportsShaderModel66 || !bindlessRS || !xrShaderCompiler::IsDxcAvailable())
	{
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	const D3D_SHADER_MACRO macros[] = {
		{ "USE_DX12_DXIL",     "1" },
		{ "USE_DX12_BINDLESS", "1" },
		{ nullptr, nullptr }
	};

	const bool enable16Bit = dev.GetCaps().supportsNative16BitOps;
	m_vsShells = CompileShellsDxil("VSMain", "vs_6_6", xrDX12::EShaderStage::Vertex, macros, enable16Bit);
	m_psShells = CompileShellsDxil("PSMain", "ps_6_6", xrDX12::EShaderStage::Pixel,  macros, enable16Bit);

	if (!m_vsShells || !m_psShells)
	{
		Msg("! [DX12 NativeShells] SM 6.6 DXIL shader compilation failed.");
		m_vsShells.reset();
		m_psShells.reset();
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	m_shadersReady.store(true, std::memory_order_release);
	return true;
}

bool CNativeShellsDX12::EnsureBuffers()
{
	if (m_buffersReady && m_meshVertsBuf.IsValid() && m_meshIb.IsValid() && m_instancesBuf.IsValid())
		return true;

	NativeShellsMesh::SShellMeshVertex verts[NativeShellsMesh::kVertexCount]{};
	uint16_t indices[NativeShellsMesh::kIndexCount]{};
	NativeShellsMesh::BuildProceduralCasingMesh(verts, indices);

	if (!m_meshIb.IsValid())
	{
		if (!m_meshIb.CreateStatic(indices, sizeof(indices), L"R5_ShellMeshIB"))
			return false;
	}

	if (!m_meshVertsBuf.IsValid())
	{
		if (!m_meshVertsBuf.CreateStructured(
			"R5_ShellMeshVerts",
			NativeShellsMesh::kVertexCount,
			sizeof(NativeShellsMesh::SShellMeshVertex),
			false))
		{
			return false;
		}
		m_meshUploaded = false;
	}

	if (!m_instancesBuf.IsValid())
	{
		if (!m_instancesBuf.CreateStructured(
			"R5_ShellInstances",
			kMaxShells,
			sizeof(SShellInstanceGPU),
			false))
		{
			return false;
		}
	}

	m_buffersReady = true;
	return true;
}

ID3D12PipelineState* CNativeShellsDX12::GetPso(DXGI_FORMAT colorFmt, DXGI_FORMAT heatFmt, DXGI_FORMAT mvFmt, DXGI_FORMAT dsvFmt)
{
	if (!m_vsShells || !m_psShells || colorFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	const bool hasHeat = (heatFmt != DXGI_FORMAT_UNKNOWN);
	const bool hasMv   = (mvFmt   != DXGI_FORMAT_UNKNOWN);

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsShells->GetBytecode();
	desc.PS = m_psShells->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = hasMv ? 3u : (hasHeat ? 2u : 1u);
	desc.RTVFormats[0] = colorFmt;
	desc.RTVFormats[1] = heatFmt;
	desc.RTVFormats[2] = mvFmt;
	desc.DSVFormat = dsvFmt;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = TRUE;

	desc.DepthStencilState.DepthEnable = (dsvFmt != DXGI_FORMAT_UNKNOWN) ? TRUE : FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
	desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = FALSE;
	auto& rt0 = desc.BlendState.RenderTarget[0];
	rt0.BlendEnable = FALSE;
	rt0.LogicOpEnable = FALSE;
	rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
	std::fill_n(desc.BlendState.RenderTarget + 1, 7, rt0);

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsShells->GetHash();
	key.psHash = m_psShells->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash =
		(uint64_t(colorFmt) << 0) ^
		(uint64_t(heatFmt)  << 12) ^
		(uint64_t(mvFmt)    << 24) ^
		(uint64_t(dsvFmt)   << 36) ^
		0x5348454C4C533132ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

bool CNativeShellsDX12::Render(
	xrDX12::CDx12RenderTarget* colorRt,
	xrDX12::CDx12RenderTarget* heatRt,
	xrDX12::CDx12RenderTarget* mvRt,
	ID3DDepthStencilView* depthDsv,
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

	if (!colorRt || !colorRt->IsValid() || width == 0u || height == 0u)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsCreated() || dev.IsDeviceRemoved() || !dev.IsFrameActive() || !cmd)
		return false;

	if (!EnsureShaders() || !EnsureBuffers())
		return false;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return false;

	const u32 count = _min(Device.m_rt_env.physical_shell_count, kMaxShells);
	if (count == 0u)
		return false;

	// Upload static mesh vertex buffer once on first valid frame
	if (!m_meshUploaded)
	{
		NativeShellsMesh::SShellMeshVertex verts[NativeShellsMesh::kVertexCount]{};
		uint16_t indices[NativeShellsMesh::kIndexCount]{};
		NativeShellsMesh::BuildProceduralCasingMesh(verts, indices);
		if (!m_meshVertsBuf.UploadData(cmd, dev.GetFrameIndex(), verts, sizeof(verts)))
			return false;
		m_meshUploaded = true;
	}

	// Upload shell instances once per rendered frame (shared cleanly across SVP + Main passes)
	const u32 dwFrame = Device.m_rt_view.dwFrame;
	if (m_lastUploadedDwFrame != dwFrame || m_lastUploadedCount != count)
	{
		if (!m_instancesBuf.UploadData(
			cmd, dev.GetFrameIndex(),
			Device.m_rt_env.physical_shells,
			uint64_t(count) * sizeof(SShellInstanceGPU)))
		{
			return false;
		}
		m_lastUploadedDwFrame = dwFrame;
		m_lastUploadedCount = count;
	}

	// Resolve depth target handle & format (opaque: DepthTest LESSEQUAL + DepthWrite ON)
	DXGI_FORMAT dsvFmt = DXGI_FORMAT_UNKNOWN;
	D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle{};
	bool hasDsv = false;
	if (depthDsv)
	{
		if (depthDsv->isSwapchainDepth)
		{
			dev.EnsureMainDepthWrite();
			dsvFmt = dev.GetDepthFormat();
			dsvHandle = dev.GetMainDepthDsv();
			hasDsv = (dsvHandle.ptr != 0);
		}
		else if (depthDsv->ownerRT && depthDsv->ownerRT->IsValid())
		{
			depthDsv->ownerRT->TransitionTo(cmd, xrDX12::EResourceState::DepthWrite);
			dsvFmt = depthDsv->ownerRT->GetFormat();
			dsvHandle = depthDsv->ownerRT->GetDsvHandle();
			hasDsv = (dsvHandle.ptr != 0);
		}
	}

	auto& be = xrDX12::CDx12Backend::Instance();
	const D3D12_CPU_DESCRIPTOR_HANDLE nullRtv = be.GetNullRtvHandle();
	const bool hasHeat = (heatRt != nullptr && heatRt->IsValid());
	bool hasMv = (mvRt != nullptr && mvRt->IsValid());
	if (hasMv && !hasHeat && nullRtv.ptr == 0)
		hasMv = false;

	const DXGI_FORMAT heatFmt = hasHeat ? heatRt->GetFormat() : DXGI_FORMAT_UNKNOWN;
	const DXGI_FORMAT mvFmt   = hasMv   ? mvRt->GetFormat()   : DXGI_FORMAT_UNKNOWN;
	ID3D12PipelineState* pso = GetPso(colorRt->GetFormat(), heatFmt, mvFmt, hasDsv ? dsvFmt : DXGI_FORMAT_UNKNOWN);
	if (!pso)
		return false;

	// Build RT-safe lighting & camera CB from Device.m_rt_env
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

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return false;

	SPipelineResetGuard resetGuard{ be, true };

	PROF_EVENT("DX12 CNativeShellsDX12::Render", PROF_CAT(Rendering));
	PIX_EVENT(NATIVE_PHYSICAL_SHELLS);

	m_meshVertsBuf.TransitionTo(cmd, kSrvAll);
	m_instancesBuf.TransitionTo(cmd, kSrvAll);
	colorRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	if (hasHeat)
		heatRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	if (hasMv)
		mvRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);

	D3D12_CPU_DESCRIPTOR_HANDLE rtvs[3] = {
		colorRt->GetRtvHandle(),
		hasHeat ? heatRt->GetRtvHandle() : nullRtv,
		hasMv   ? mvRt->GetRtvHandle()   : nullRtv
	};
	const UINT numRtvs = hasMv ? 3u : (hasHeat ? 2u : 1u);
	cmd->OMSetRenderTargets(numRtvs, rtvs, FALSE, hasDsv ? &dsvHandle : nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT scissor{ 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
	cmd->RSSetViewports(1u, &vp);
	cmd->RSSetScissorRects(1u, &scissor);

	D3D12_INDEX_BUFFER_VIEW ibv{};
	ibv.BufferLocation = m_meshIb.GetGpuAddress();
	ibv.SizeInBytes    = static_cast<UINT>(m_meshIb.GetSizeBytes());
	ibv.Format         = DXGI_FORMAT_R16_UINT;

	u32 rc[16]{};
	rc[0] = m_meshVertsBuf.GetSrv().index;
	rc[1] = m_instancesBuf.GetSrv().index;

	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->IASetIndexBuffer(&ibv);
	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->SetGraphicsRootConstantBufferView(2, be.GetNullCbvAddr());

	cmd->DrawIndexedInstanced(NativeShellsMesh::kIndexCount, count, 0u, 0, 0u);
	return true;
}

void CNativeShellsDX12::OnLevelUnload()
{
	m_lastUploadedDwFrame = u32(-1);
	m_lastUploadedCount = 0u;
}

void CNativeShellsDX12::OnDeviceReset()
{
	OnLevelUnload();
	auto& dev = xrDX12::CDx12Device::Instance();
	m_meshVertsBuf.Destroy();
	m_meshIb.Destroy(dev.IsCreated() ? dev.GetCurrentFrameFenceTarget() : 0);
	m_instancesBuf.Destroy();
	m_vsShells.reset();
	m_psShells.reset();

	m_buffersReady     = false;
	m_meshUploaded     = false;
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
}

void CNativeShellsDX12::Destroy()
{
	OnDeviceReset();
}

#endif // USE_DX12
