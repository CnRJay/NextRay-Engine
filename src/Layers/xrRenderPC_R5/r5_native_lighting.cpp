#include "stdafx.h"
#include "r5_native_lighting.h"
#include "r5.h"
#include "r5_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRender/xrRender_console.h"
#include "../../xrEngine/igame_persistent.h"
#include "../../xrEngine/environment.h"
#include <algorithm>
#include <cmath>

extern int ps_r4_native_graphics;
extern int ps_r4_clustered_lights;
extern Fvector4 ps_ssfx_lightsetup_1;

void CNativeLighting::Destroy()
{
	m_clusterLightsBuf.Destroy();
	m_clusterGridBuf.Destroy();
	m_clusterIndicesBuf.Destroy();

	m_vsFullscreen.reset();
	m_csLightCull.reset();
	m_csClusterDeferred.reset();
	m_psForwardLights.reset();

	m_shadersAttempted = false;
	m_shadersReady = false;
	m_ecosystemDetected = false;
	m_lastFrameClusterLights = 0;
	m_lastFrameDeferredLights = 0;
	m_clusteredDispatchesTotal = 0;
	BeginFrame();
}

void CNativeLighting::BeginFrame()
{
	m_clustersBuiltThisFrame = false;
	m_clusterLightCount = 0;
	m_deferredLightCount = 0;
}

void CNativeLighting::DetectShaderEcosystem()
{
	if (m_ecosystemDetected)
		return;
	m_ecosystemDetected = true;

	const bool hasAtmos = (FS.exist("$game_shaders$", "r3\\atmos_shared.h") != nullptr) ||
		CDX11ShaderCache::Instance().IsGBufferStereographic();
	const bool hasPbrBrdf = (FS.exist("$game_shaders$", "r3\\pbr_brdf.h") != nullptr) ||
		(FS.exist("$game_shaders$", "r3\\pbr_brdf_character.h") != nullptr);

	m_hasAtmosPbr = hasAtmos;
	m_hasLinearLights = hasAtmos || hasPbrBrdf;
}

float CNativeLighting::QueryActiveCameraFar() const
{
	if (Device.m_rt_env.valid)
		return Device.m_rt_env.far_plane;
	if (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
		return g_pGamePersistent->Environment().CurrentEnv->far_plane;
	return 350.0f;
}

bool CNativeLighting::EnsureShaders()
{
	if (m_shadersReady)
		return true;
	if (m_shadersAttempted)
		return false;
	m_shadersAttempted = true;

	DetectShaderEcosystem();

	using xrDX12::EShaderStage;
	using xrDX12::NativePass::CompileShader;
	m_vsFullscreen      = CompileShader("native_apply.vs", EShaderStage::Vertex);
	m_csLightCull       = CompileShader("native_light_cull.cs", EShaderStage::Compute);
	m_csClusterDeferred = CompileShader("native_clustered_deferred.cs", EShaderStage::Compute);
	m_psForwardLights   = CompileShader("native_forward_lights.ps", EShaderStage::Pixel);

	m_shadersReady = (m_vsFullscreen && m_csLightCull && m_psForwardLights);
	if (m_shadersReady)
	{
		Msg("* [DX12 NativeLighting] Compute Clustered & Forward+ Particle Lighting initialized (ClusteredDeferred=%s, mode=%s).",
			IsClusterDeferredReady() ? "READY" : "FALLBACK_RASTER",
			m_hasAtmosPbr ? "AtmosPBR" : (m_hasLinearLights ? "EnhancedShaders" : "Classic"));
	}
	return m_shadersReady;
}

bool CNativeLighting::EnsureClusterResources()
{
	if (m_clusterLightsBuf.IsValid() && m_clusterGridBuf.IsValid() && m_clusterIndicesBuf.IsValid())
		return true;

	return m_clusterLightsBuf.CreateStructured("r5_cl_lights", MAX_CLUSTER_LIGHTS, sizeof(SNativeClusterLightGPU), false) &&
		m_clusterGridBuf.CreateStructured("r5_cl_grid", CLUSTER_COUNT, sizeof(u32) * 2, true) &&
		m_clusterIndicesBuf.CreateStructured("r5_cl_idx", CLUSTER_COUNT * MAX_LIGHTS_PER_CLUSTER, sizeof(u32), true);
}

u32 CNativeLighting::PrepareAsyncLightClusters(
	ID3D12GraphicsCommandList* directCmd, const SNativeClusterLightGPU* lights, u32 lightCount, u32 deferredLightCount)
{
	m_clustersBuiltThisFrame = false;
	m_clusterLightCount = 0;
	m_deferredLightCount = 0;

	if (!directCmd || !ps_r4_native_graphics || !ps_r4_clustered_lights || !lights || lightCount == 0)
		return 0u;
	if (!EnsureShaders() || !m_csLightCull || !EnsureClusterResources())
		return 0u;

	const u32 count = std::min(lightCount, MAX_CLUSTER_LIGHTS);
	auto& dev = xrDX12::CDx12Device::Instance();
	if (!m_clusterLightsBuf.UploadData(directCmd, dev.GetFrameIndex(), lights, sizeof(SNativeClusterLightGPU) * count))
		return 0u;

	// Transition all cluster buffers to COMMON on Direct before cross-queue handoff to AsyncCompute
	m_clusterLightsBuf.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	m_clusterGridBuf.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	m_clusterIndicesBuf.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	m_deferredLightCount = std::min(deferredLightCount, count);
	return count;
}

void CNativeLighting::BuildLightClusters(
	const SR5ViewContext& vc, const SNativeClusterLightGPU* lights, u32 lightCount, u32 width, u32 height,
	ID3D12GraphicsCommandList* overrideCmd, u32 deferredLightCount)
{
	PIX_EVENT(NATIVE_CLUSTER_LIGHT_CULL);
	m_clustersBuiltThisFrame = false;
	m_clusterLightCount = 0;

	const bool isAsync = (overrideCmd != nullptr);
	if (!ps_r4_native_graphics || !ps_r4_clustered_lights || lightCount == 0 || (!isAsync && !lights))
		return;
	if (!EnsureShaders() || !m_csLightCull || !EnsureClusterResources())
		return;

	const u32 count = std::min(lightCount, MAX_CLUSTER_LIGHTS);
	if (!isAsync)
	{
		auto& dev = xrDX12::CDx12Device::Instance();
		if (!m_clusterLightsBuf.UploadData(dev.GetCommandList(), dev.GetFrameIndex(), lights, sizeof(SNativeClusterLightGPU) * count))
			return;
	}

	const float camFar = QueryActiveCameraFar();
	m_zNear = std::max(vc.zNear, 0.2f);
	m_zFar = ComputeClusterFar(camFar);
	const float logRange = std::log(m_zFar / m_zNear);
	m_logScale = float(CLUSTER_GRID_Z) / logRange;
	m_logBias = -float(CLUSTER_GRID_Z) * std::log(m_zNear) / logRange;

	SNativeLightingCB cb{};
	cb.mView = vc.mView;
	cb.mInvView = vc.mInvView;
	cb.mProj = vc.mProj;
	cb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	cb.vProjParams.set(vc.mProj._11, vc.mProj._22, vc.mProj._31, vc.mProj._32);
	cb.vClusterParams.set(float(CLUSTER_GRID_X), float(CLUSTER_GRID_Y), float(CLUSTER_GRID_Z), float(count));
	cb.vClusterDepth.set(m_zNear, m_zFar, m_logScale, m_logBias);

	using namespace xrDX12::NativePass;
	const auto cbSlice = UploadCB(&cb, sizeof(cb));
	const SSrvBind srvs[1] = { SSrvBind::FromBuffer(m_clusterLightsBuf) };
	const SUavBind uavs[2] = { SUavBind::FromBuffer(m_clusterGridBuf), SUavBind::FromBuffer(m_clusterIndicesBuf) };
	DispatchCS(m_csLightCull.get(), cbSlice, {}, srvs, 1, uavs, 2, nullptr, 0,
		CLUSTER_GRID_X / 4u, (CLUSTER_GRID_Y + 3u) / 4u, CLUSTER_GRID_Z / 4u, overrideCmd);

	if (isAsync)
	{
		// Leave cluster buffers in COMMON on AsyncCompute before handing back to Direct consumers
		m_clusterLightsBuf.TransitionTo(overrideCmd, D3D12_RESOURCE_STATE_COMMON);
		m_clusterGridBuf.TransitionTo(overrideCmd, D3D12_RESOURCE_STATE_COMMON);
		m_clusterIndicesBuf.TransitionTo(overrideCmd, D3D12_RESOURCE_STATE_COMMON);
	}

	m_clusterLightCount = count;
	m_deferredLightCount = std::min(deferredLightCount, count);
	m_lastFrameClusterLights = m_clusterLightCount;
	m_lastFrameDeferredLights = m_deferredLightCount;
	m_clustersBuiltThisFrame = true;
}

void CNativeLighting::DispatchClusteredDeferredDirect(
	const SR5ViewContext& vc,
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* colRt,
	xrDX12::CDx12RenderTarget* mvRt,
	xrDX12::CDx12RenderTarget* accumRt,
	u32 width, u32 height)
{
	PIX_EVENT(NATIVE_CLUSTERED_DEFERRED_DIRECT);
	if (!ps_r4_native_graphics || !ps_r4_clustered_lights || !ps_r5_clustered_deferred ||
		!HasClustersThisFrame() || m_deferredLightCount == 0 || vc.isSVP || !IsClusterDeferredReady())
		return;
	if (!posRt || !colRt || !mvRt || !accumRt || !accumRt->GetUavIndex().IsValid() ||
		width == 0 || height == 0 || !m_clusterLightsBuf.IsValid())
		return;

	DetectShaderEcosystem();

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!cmd)
		return;

	// Ensure G-Buffer inputs are readable without breaking concurrent AsyncCompute GTAO reads
	auto ensureSrvReadable = [&](xrDX12::CDx12RenderTarget* rt)
	{
		const auto st = rt->GetState();
		if (st != xrDX12::EResourceState::ShaderResourceAll && st != xrDX12::EResourceState::ShaderResourceCS)
			rt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
	};
	ensureSrvReadable(posRt);
	ensureSrvReadable(colRt);
	ensureSrvReadable(mvRt);

	const D3D12_RESOURCE_STATES bufSrvState =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	m_clusterLightsBuf.TransitionTo(cmd, bufSrvState);
	m_clusterGridBuf.TransitionTo(cmd, bufSrvState);
	m_clusterIndicesBuf.TransitionTo(cmd, bufSrvState);

	const bool isStereo = CDX11ShaderCache::Instance().IsGBufferStereographic();
	float specInt = ps_ssfx_lightsetup_1.x;
	float specTint = ps_ssfx_lightsetup_1.y;
	if (std::abs(specInt) + std::abs(specTint) < 1e-5f)
	{
		specInt = 1.0f;
		specTint = 1.0f;
	}

	SClusterDeferredCB cb{};
	cb.mInvView = vc.mInvView;
	cb.mView = vc.mView;
	cb.vCameraPos.set(vc.vCameraPos.x, vc.vCameraPos.y, vc.vCameraPos.z, 0.0f);
	cb.vScreenRes.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	cb.vProjParams.set(vc.mProj._11, vc.mProj._22, vc.mProj._31, vc.mProj._32);
	cb.vClusterDims.set(float(CLUSTER_GRID_X), float(CLUSTER_GRID_Y), float(CLUSTER_GRID_Z), float(m_clusterLightCount));
	cb.vClusterDepth.set(m_zNear, m_zFar, m_logScale, m_logBias);
	cb.vFlags.set(m_hasAtmosPbr ? 1.0f : 0.0f, m_hasLinearLights ? 1.0f : 0.0f, isStereo ? 1.0f : 0.0f, 0.0f);
	cb.vAtmosParams.set(specInt, std::clamp(specTint, 0.0f, 1.0f), std::clamp(vc.fWetness, 0.0f, 1.0f), std::clamp(vc.fRainDensity, 0.0f, 1.0f));

	using namespace xrDX12::NativePass;
	const auto cbSlice = UploadCB(&cb, sizeof(cb));
	const SSrvBind srvs[6] = {
		SSrvBind::FromRT(posRt),
		SSrvBind::FromRT(colRt),
		SSrvBind::FromRT(mvRt),
		SSrvBind::FromBuffer(m_clusterLightsBuf),
		SSrvBind::FromBuffer(m_clusterGridBuf),
		SSrvBind::FromBuffer(m_clusterIndicesBuf)
	};
	const SUavBind uavs[1] = { SUavBind::FromRT(accumRt) };

	const u32 groupX = (width + 7u) / 8u;
	const u32 groupY = (height + 7u) / 8u;
	DispatchCS(m_csClusterDeferred.get(), cbSlice, {}, srvs, 6, uavs, 1, nullptr, 0, groupX, groupY, 1u);
	ResetRCacheAfterNativePass();
	++m_clusteredDispatchesTotal;
}

void CNativeLighting::ApplyForwardParticleLighting(
	const SR5ViewContext& vc,
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* preForwardRt,
	xrDX12::CDx12RenderTarget* postForwardRt,
	u32 width, u32 height)
{
	PIX_EVENT(NATIVE_FORWARD_PARTICLE_LIGHTS);
	if (!ps_r4_native_graphics || !ps_r4_clustered_lights || !m_clustersBuiltThisFrame || m_clusterLightCount == 0)
		return;
	if (!sceneRt || !posRt || !preForwardRt || !postForwardRt || !m_psForwardLights || !m_clusterLightsBuf.IsValid())
		return;

	SNativeLightingCB cb{};
	cb.mView = vc.mView;
	cb.mInvView = vc.mInvView;
	cb.mProj = vc.mProj;
	cb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	cb.vProjParams.set(vc.mProj._11, vc.mProj._22, vc.mProj._31, vc.mProj._32);
	cb.vClusterParams.set(float(CLUSTER_GRID_X), float(CLUSTER_GRID_Y), float(CLUSTER_GRID_Z), float(m_clusterLightCount));
	cb.vClusterDepth.set(m_zNear, m_zFar, m_logScale, m_logBias);

	using namespace xrDX12::NativePass;
	const auto cbSlice = UploadCB(&cb, sizeof(cb));
	const SSrvBind srvs[6] = {
		SSrvBind::FromRT(posRt),
		SSrvBind::FromRT(preForwardRt),
		SSrvBind::FromRT(postForwardRt),
		SSrvBind::FromBuffer(m_clusterLightsBuf),
		SSrvBind::FromBuffer(m_clusterGridBuf),
		SSrvBind::FromBuffer(m_clusterIndicesBuf)
	};
	const xrDX12::SDescriptorIndex smps[1] = { SmpPointClamp() };
	xrDX12::CDx12RenderTarget* rts[1] = { sceneRt };
	DrawFullscreenPS(m_vsFullscreen.get(), m_psForwardLights.get(), cbSlice, {}, rts, 1, nullptr,
		width, height, srvs, 6, smps, 1, EBlendMode::Additive);
}

bool CNativeLighting::GetClusterBindings(
	xrDX12::NativePass::SSrvBind& outLights,
	xrDX12::NativePass::SSrvBind& outGrid,
	xrDX12::NativePass::SSrvBind& outIndices,
	Fvector4& outClusterParams,
	Fvector4& outClusterDepth) const
{
	outClusterParams.set(float(CLUSTER_GRID_X), float(CLUSTER_GRID_Y), float(CLUSTER_GRID_Z), 0.0f);
	outClusterDepth.set(m_zNear, m_zFar, m_logScale, m_logBias);

	if (!HasClustersThisFrame() ||
		!m_clusterLightsBuf.IsValid() || !m_clusterGridBuf.IsValid() || !m_clusterIndicesBuf.IsValid())
	{
		outLights  = xrDX12::NativePass::SSrvBind::Null();
		outGrid    = xrDX12::NativePass::SSrvBind::Null();
		outIndices = xrDX12::NativePass::SSrvBind::Null();
		return false;
	}

	outLights = xrDX12::NativePass::SSrvBind::FromSrvOnly(m_clusterLightsBuf.GetSrv());
	outLights.res = m_clusterLightsBuf.GetResource();
	outLights.isBuffer = true;

	outGrid = xrDX12::NativePass::SSrvBind::FromSrvOnly(m_clusterGridBuf.GetSrv());
	outGrid.res = m_clusterGridBuf.GetResource();
	outGrid.isBuffer = true;

	outIndices = xrDX12::NativePass::SSrvBind::FromSrvOnly(m_clusterIndicesBuf.GetSrv());
	outIndices.res = m_clusterIndicesBuf.GetResource();
	outIndices.isBuffer = true;

	outClusterParams.w = float(m_clusterLightCount);
	return true;
}

void CNativeLighting::TransitionClustersToSrv(ID3D12GraphicsCommandList* cmd)
{
	if (!cmd)
		return;
	const D3D12_RESOURCE_STATES srvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	m_clusterLightsBuf.TransitionTo(cmd, srvAll);
	m_clusterGridBuf.TransitionTo(cmd, srvAll);
	m_clusterIndicesBuf.TransitionTo(cmd, srvAll);
}
