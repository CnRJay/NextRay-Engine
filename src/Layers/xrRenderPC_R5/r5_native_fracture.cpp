#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_native_fracture.h"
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
	constexpr D3D12_RESOURCE_STATES kFractureSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileFractureDxil(
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage,
		const D3D_SHADER_MACRO* macros,
		bool enable16Bit)
	{
		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			"native_fracture.hlsl", entryPoint, profile, macros, enable16Bit, dxil, "DX12 NativeFracture") || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string("native_fracture.hlsl:") + entryPoint;
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), stage, xrDX12::EShaderFormat::DXC_DXIL_SM66, fullName.c_str()))
			return nullptr;
		return mod;
	}

	struct SFracturePipelineResetGuard
	{
		xrDX12::CDx12Backend& backend;
		bool armed = false;
		~SFracturePipelineResetGuard()
		{
			if (armed)
			{
				backend.InvalidateBoundPipeline();
				xrDX12::NativePass::ResetRCacheAfterNativePass();
			}
		}
	};
}

CNativeFractureDX12& CNativeFractureDX12::Instance()
{
	static CNativeFractureDX12 s_instance;
	return s_instance;
}

bool CNativeFractureDX12::EnsureShaders()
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
	m_vsFracture = CompileFractureDxil("VSMain", "vs_6_6", xrDX12::EShaderStage::Vertex, macros, enable16Bit);
	m_psFracture = CompileFractureDxil("PSMain", "ps_6_6", xrDX12::EShaderStage::Pixel,  macros, enable16Bit);

	if (!m_vsFracture || !m_psFracture)
	{
		Msg("! [DX12 NativeFracture] SM 6.6 DXIL shader compilation failed.");
		m_vsFracture.reset();
		m_psFracture.reset();
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	m_shadersReady.store(true, std::memory_order_release);
	return true;
}

bool CNativeFractureDX12::EnsureBuffers(u32 requiredVerts)
{
	if (!m_shardsBuf.IsValid())
	{
		if (!m_shardsBuf.CreateStructured(
			"R5_FractureShards",
			kMaxShards,
			sizeof(SFractureShardGPU),
			false))
		{
			return false;
		}
	}

	const u32 clampedReq = _min(requiredVerts, kMaxVertices);
	if (!m_vertsBuf.IsValid() || m_vertsCapacity < clampedReq)
	{
		u32 newCap = std::max(m_vertsCapacity * 2u, 4096u);
		while (newCap < clampedReq && newCap < kMaxVertices)
			newCap = _min(newCap * 2u, kMaxVertices);
		newCap = std::max(newCap, clampedReq);

		// CDx12NativeBuffer::Destroy uses deferred frame-fenced release via CDx12Device
		m_vertsBuf.Destroy();
		m_vertsCapacity = 0u;
		m_lastUploadedMeshVer = u64(-1);

		if (!m_vertsBuf.CreateStructured(
			"R5_FractureVerts",
			newCap,
			sizeof(SFractureVertexGPU),
			false))
		{
			return false;
		}
		m_vertsCapacity = newCap;
	}

	return true;
}

ID3D12PipelineState* CNativeFractureDX12::GetPso(DXGI_FORMAT colorFmt, DXGI_FORMAT heatFmt, DXGI_FORMAT mvFmt, DXGI_FORMAT dsvFmt)
{
	if (!m_vsFracture || !m_psFracture || colorFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	const bool hasHeat = (heatFmt != DXGI_FORMAT_UNKNOWN);
	const bool hasMv   = (mvFmt   != DXGI_FORMAT_UNKNOWN);

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsFracture->GetBytecode();
	desc.PS = m_psFracture->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = hasMv ? 3u : (hasHeat ? 2u : 1u);
	desc.RTVFormats[0] = colorFmt;
	desc.RTVFormats[1] = heatFmt;
	desc.RTVFormats[2] = mvFmt;
	desc.DSVFormat = dsvFmt;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
	desc.RasterizerState.FrontCounterClockwise = FALSE;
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
	key.vsHash = m_vsFracture->GetHash();
	key.psHash = m_psFracture->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash =
		(uint64_t(colorFmt) << 0) ^
		(uint64_t(heatFmt)  << 12) ^
		(uint64_t(mvFmt)    << 24) ^
		(uint64_t(dsvFmt)   << 36) ^
		0x4652414354555245ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

bool CNativeFractureDX12::Render(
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
	if (!Device.m_rt_env.valid ||
		Device.m_rt_env.fracture_shard_count == 0u ||
		Device.m_rt_env.fracture_verts.empty())
	{
		return false;
	}

	if (!colorRt || !colorRt->IsValid() || width == 0u || height == 0u)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsCreated() || dev.IsDeviceRemoved() || !dev.IsFrameActive() || !cmd)
		return false;

	const u32 shardCount = _min(Device.m_rt_env.fracture_shard_count, kMaxShards);
	const u32 vertCount  = _min(static_cast<u32>(Device.m_rt_env.fracture_verts.size()), kMaxVertices);
	if (shardCount == 0u || vertCount < 3u)
		return false;

	if (!EnsureShaders() || !EnsureBuffers(vertCount))
		return false;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return false;

	// Upload fractured vertex buffer ONLY when shards spawn or evict
	const u64 meshVer = Device.m_rt_env.fracture_mesh_version;
	if (m_lastUploadedMeshVer != meshVer || m_lastUploadedVertCount != vertCount)
	{
		if (!m_vertsBuf.UploadData(
			cmd, dev.GetFrameIndex(),
			Device.m_rt_env.fracture_verts.data(),
			uint64_t(vertCount) * sizeof(SFractureVertexGPU)))
		{
			return false;
		}
		m_lastUploadedMeshVer   = meshVer;
		m_lastUploadedVertCount = vertCount;
	}

	// Upload shard transforms once per rendered frame (shared cleanly across SVP + Main passes;
	// also re-upload if meshVer changed due to same-frame full-pool FIFO eviction + spawn)
	const u32 dwFrame = Device.m_rt_view.dwFrame;
	if (m_lastUploadedDwFrame != dwFrame ||
		m_lastUploadedShardCount != shardCount ||
		m_lastUploadedShardsMeshVer != meshVer)
	{
		if (!m_shardsBuf.UploadData(
			cmd, dev.GetFrameIndex(),
			Device.m_rt_env.fracture_shards,
			uint64_t(shardCount) * sizeof(SFractureShardGPU)))
		{
			return false;
		}
		m_lastUploadedDwFrame       = dwFrame;
		m_lastUploadedShardCount    = shardCount;
		m_lastUploadedShardsMeshVer = meshVer;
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

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return false;

	SFracturePipelineResetGuard resetGuard{ be, true };

	PROF_EVENT("DX12 CNativeFractureDX12::Render", PROF_CAT(Rendering));
	PIX_EVENT(NATIVE_MESH_FRACTURE);

	m_vertsBuf.TransitionTo(cmd, kFractureSrvAll);
	m_shardsBuf.TransitionTo(cmd, kFractureSrvAll);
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

	u32 rc[16]{};
	rc[0] = m_vertsBuf.GetSrv().index;
	rc[1] = m_shardsBuf.GetSrv().index;

	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->SetGraphicsRootConstantBufferView(2, be.GetNullCbvAddr());

	cmd->DrawInstanced(vertCount, 1u, 0u, 0u);
	return true;
}

void CNativeFractureDX12::OnLevelUnload()
{
	m_lastUploadedMeshVer       = u64(-1);
	m_lastUploadedVertCount     = 0u;
	m_lastUploadedDwFrame       = u32(-1);
	m_lastUploadedShardCount    = 0u;
	m_lastUploadedShardsMeshVer = u64(-1);
}

void CNativeFractureDX12::OnDeviceReset()
{
	OnLevelUnload();
	m_vertsBuf.Destroy();
	m_shardsBuf.Destroy();
	m_vsFracture.reset();
	m_psFracture.reset();

	m_vertsCapacity    = 0u;
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
}

void CNativeFractureDX12::Destroy()
{
	OnDeviceReset();
}

#endif // USE_DX12
