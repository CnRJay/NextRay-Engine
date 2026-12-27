#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_grav_lensing.h"
#include "r5_console.h"
#include "r5.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../../xrEngine/IGame_Persistent.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

extern int ps_r4_native_graphics;

namespace
{
	inline u32 DivUp(u32 a, u32 b)
	{
		return (a + b - 1u) / b;
	}

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileBindlessDxil(
		const char* fileName,
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage,
		const char* logTag)
	{
		D3D_SHADER_MACRO macros[3]{};
		macros[0] = { "USE_DX12_DXIL", "1" };
		macros[1] = { "USE_DX12_BINDLESS", "1" };
		macros[2] = { nullptr, nullptr };

		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			fileName, entryPoint, profile, macros, false, dxil, logTag) || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string(fileName) + ":" + entryPoint;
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

	// Project world bounding sphere (center, radius) to screen-space UV rect [minU, minV, maxU, maxV].
	// Returns false when completely behind camera or off-screen.
	bool ProjectSphereToScreenRect(
		const Fvector& worldCenter,
		float radius,
		const Fmatrix& mView,
		const Fmatrix& mProj,
		Fvector& outViewCenter,
		float& outFrontZ,
		Fvector4& outRectUv)
	{
		mView.transform_tiny(outViewCenter, worldCenter);
		const float z = outViewCenter.z;
		const float r = std::max(radius, 0.25f);

		// Completely behind camera
		if (z + r <= 0.05f)
			return false;

		outFrontZ = std::max(z - r * 0.85f, 0.05f);

		// Camera inside or intersecting the lensing sphere -> full-screen quad
		const float distSq = outViewCenter.x * outViewCenter.x +
			outViewCenter.y * outViewCenter.y +
			outViewCenter.z * outViewCenter.z;
		if (distSq <= (r + 0.15f) * (r + 0.15f) || z <= r + 0.10f)
		{
			outRectUv.set(0.0f, 0.0f, 1.0f, 1.0f);
			return true;
		}

		// Conservative projected screen bounds using perspective focal lengths (mProj._11, mProj._22)
		const float projX = std::fabs(mProj._11);
		const float projY = std::fabs(mProj._22);
		const float invZ = 1.0f / std::max(z, 0.05f);
		const float cxNdc = outViewCenter.x * projX * invZ;
		const float cyNdc = outViewCenter.y * projY * invZ;

		// Angular half-extent for sphere of radius r at distance d: sin(theta) = r/d, tan(theta) = r / sqrt(d^2 - r^2)
		const float denom = std::sqrt(std::max(distSq - r * r, 0.01f));
		const float pad = 1.12f; // slight margin for screen-space grazing edges
		const float rxNdc = (r / denom) * projX * pad;
		const float ryNdc = (r / denom) * projY * pad;

		const float minNdcX = cxNdc - rxNdc;
		const float maxNdcX = cxNdc + rxNdc;
		const float minNdcY = cyNdc - ryNdc;
		const float maxNdcY = cyNdc + ryNdc;

		if (maxNdcX < -1.0f || minNdcX > 1.0f || maxNdcY < -1.0f || minNdcY > 1.0f)
			return false;

		const float minU = clampr(minNdcX * 0.5f + 0.5f, 0.0f, 1.0f);
		const float maxU = clampr(maxNdcX * 0.5f + 0.5f, 0.0f, 1.0f);
		const float minV = clampr(0.5f - maxNdcY * 0.5f, 0.0f, 1.0f);
		const float maxV = clampr(0.5f - minNdcY * 0.5f, 0.0f, 1.0f);

		if (maxU - minU < 1e-4f || maxV - minV < 1e-4f)
			return false;

		outRectUv.set(minU, minV, maxU, maxV);
		return true;
	}
}

CR5GravLensing& CR5GravLensing::Instance()
{
	static CR5GravLensing s_instance;
	return s_instance;
}

bool CR5GravLensing::IsEnabled() const
{
	if (!ps_r4_native_graphics || !ps_r5_grav_lensing)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved())
		return false;
	if (!dev.GetCaps().supportsShaderModel66)
		return false;
	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;
	if (m_lensShaderFailed.load(std::memory_order_acquire))
		return false;

	return true;
}

void CR5GravLensing::OnResize()
{
	m_mainActiveLensCount = 0u;
	m_lastVisibleLenses.store(0u, std::memory_order_relaxed);
}

void CR5GravLensing::OnLevelUnload()
{
	m_extractSuppressCount = 0u;
	m_mainActiveLensCount = 0u;
	m_lastVisibleLenses.store(0u, std::memory_order_relaxed);
}

void CR5GravLensing::OnDeviceReset()
{
	m_mainActiveLensCount = 0u;
	m_lastVisibleLenses.store(0u, std::memory_order_relaxed);
}

void CR5GravLensing::Destroy()
{
	m_extractSuppressCount = 0u;
	m_mainActiveLensCount = 0u;
	m_vsLens.reset();
	m_psLens.reset();
	m_psLensFgMask.reset();
	m_csInvalidateMv.reset();
	m_vsFgFill.reset();
	m_psFgFill.reset();
	m_lensShadersAttempted = false;
	m_lensShadersReady.store(false, std::memory_order_release);
	m_lensShaderFailed.store(false, std::memory_order_release);
	m_fgFillShadersAttempted = false;
	m_fgFillShadersReady.store(false, std::memory_order_release);
	m_fgFillShaderFailed.store(false, std::memory_order_release);
	m_lastVisibleLenses.store(0u, std::memory_order_relaxed);
	m_renderPasses.store(0u, std::memory_order_relaxed);
	m_fgFillPasses.store(0u, std::memory_order_relaxed);
}

bool CR5GravLensing::EnsureLensingShaders()
{
	if (m_lensShadersReady.load(std::memory_order_acquire))
		return true;
	if (m_lensShadersAttempted)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig() || !xrShaderCompiler::IsDxcAvailable())
		return false;

	m_lensShadersAttempted = true;
	m_vsLens         = CompileBindlessDxil("native_grav_lensing.hlsl", "VSGravLens", "vs_6_6", xrDX12::EShaderStage::Vertex, "DX12 GravLensing");
	m_psLens         = CompileBindlessDxil("native_grav_lensing.hlsl", "PSGravLens", "ps_6_6", xrDX12::EShaderStage::Pixel, "DX12 GravLensing");
	m_psLensFgMask   = CompileBindlessDxil("native_grav_lensing.hlsl", "PSGravLensWithFgMask", "ps_6_6", xrDX12::EShaderStage::Pixel, "DX12 GravLensing");
	m_csInvalidateMv = CompileBindlessDxil("native_grav_lensing.hlsl", "CSGravLensInvalidateMV", "cs_6_6", xrDX12::EShaderStage::Compute, "DX12 GravLensing");

	if (!m_vsLens || !m_psLens || !m_psLensFgMask || !m_csInvalidateMv)
	{
		m_vsLens.reset();
		m_psLens.reset();
		m_psLensFgMask.reset();
		m_csInvalidateMv.reset();
		m_lensShaderFailed.store(true, std::memory_order_release);
		Msg("! [DX12 GravLensing] Failed to compile native_grav_lensing.hlsl; falling back cleanly to legacy bDistort.");
		return false;
	}

	m_lensShadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 GravLensing] SM 6.6 Bindless singularity lensing shaders ready.");
	return true;
}

bool CR5GravLensing::EnsureFgFillShaders()
{
	if (m_fgFillShadersReady.load(std::memory_order_acquire))
		return true;
	if (m_fgFillShadersAttempted)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig() || !xrShaderCompiler::IsDxcAvailable())
		return false;

	m_fgFillShadersAttempted = true;
	m_vsFgFill = CompileBindlessDxil("dlss_fg_laser_fill.hlsl", "VSFgLaserFill", "vs_6_6", xrDX12::EShaderStage::Vertex, "DX12 FgLaserFill");
	m_psFgFill = CompileBindlessDxil("dlss_fg_laser_fill.hlsl", "PSFgLaserFill", "ps_6_6", xrDX12::EShaderStage::Pixel, "DX12 FgLaserFill");

	if (!m_vsFgFill || !m_psFgFill)
	{
		m_vsFgFill.reset();
		m_psFgFill.reset();
		m_fgFillShaderFailed.store(true, std::memory_order_release);
		Msg("! [DX12 FgLaserFill] Failed to compile dlss_fg_laser_fill.hlsl; falling back to plain HUDLess copy.");
		return false;
	}

	m_fgFillShadersReady.store(true, std::memory_order_release);
	return true;
}

ID3D12PipelineState* CR5GravLensing::GetLensPso(DXGI_FORMAT sceneFmt, DXGI_FORMAT fgMaskFmt) const
{
	const bool writeFgMask = (fgMaskFmt != DXGI_FORMAT_UNKNOWN);
	const auto* ps = writeFgMask ? m_psLensFgMask.get() : m_psLens.get();
	if (!m_vsLens || !ps || sceneFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsLens->GetBytecode();
	desc.PS = ps->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = writeFgMask ? 2u : 1u;
	desc.RTVFormats[0] = sceneFmt;
	desc.RTVFormats[1] = writeFgMask ? fgMaskFmt : DXGI_FORMAT_UNKNOWN;
	desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = FALSE;

	desc.DepthStencilState.DepthEnable = FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = writeFgMask ? TRUE : FALSE;

	// RT0: Smooth alpha-blended lensing composite over scene color
	auto& rt0 = desc.BlendState.RenderTarget[0];
	rt0.BlendEnable = TRUE;
	rt0.LogicOpEnable = FALSE;
	rt0.SrcBlend = D3D12_BLEND_SRC_ALPHA;
	rt0.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
	rt0.BlendOp = D3D12_BLEND_OP_ADD;
	rt0.SrcBlendAlpha = D3D12_BLEND_ZERO;
	rt0.DestBlendAlpha = D3D12_BLEND_ONE;
	rt0.BlendOpAlpha = D3D12_BLEND_OP_ADD;
	rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;

	if (writeFgMask)
	{
		// RT1: Stamp soft Einstein-ring footprint strictly into rt_fg_mask.a (MAX blend; .rgb laser slot untouched)
		auto& rt1 = desc.BlendState.RenderTarget[1];
		rt1.BlendEnable = TRUE;
		rt1.LogicOpEnable = FALSE;
		rt1.SrcBlend = D3D12_BLEND_ONE;
		rt1.DestBlend = D3D12_BLEND_ONE;
		rt1.BlendOp = D3D12_BLEND_OP_MAX;
		rt1.SrcBlendAlpha = D3D12_BLEND_ONE;
		rt1.DestBlendAlpha = D3D12_BLEND_ONE;
		rt1.BlendOpAlpha = D3D12_BLEND_OP_MAX;
		rt1.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALPHA;
	}

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsLens->GetHash();
	key.psHash = ps->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1; // Bindless RootSig B
	key.renderStateHash = (uint64_t(sceneFmt) << 8) ^ uint64_t(fgMaskFmt) ^ 0x475241564C454E53ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

ID3D12PipelineState* CR5GravLensing::GetMvInvalidatePso() const
{
	if (!m_csInvalidateMv)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	xrDX12::SComputePsoKey key{};
	key.csHash = m_csInvalidateMv->GetHash();
	key.usesBindlessRootSig = true;
	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.CS = m_csInvalidateMv->GetBytecode();
	return xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(key, desc);
}

ID3D12PipelineState* CR5GravLensing::GetFgFillPso(DXGI_FORMAT hudLessFmt) const
{
	if (!m_vsFgFill || !m_psFgFill || hudLessFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsFgFill->GetBytecode();
	desc.PS = m_psFgFill->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = 1;
	desc.RTVFormats[0] = hudLessFmt;
	desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = FALSE;

	desc.DepthStencilState.DepthEnable = FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.StencilEnable = FALSE;

	auto& rt0 = desc.BlendState.RenderTarget[0];
	rt0.BlendEnable = FALSE;
	rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsFgFill->GetHash();
	key.psHash = m_psFgFill->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash = uint64_t(hudLessFmt) ^ 0x46474C4153455246ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

void CR5GravLensing::PrepareExtractDistortMask()
{
	m_extractSuppressCount = 0u;
	RImplementation.m_bSuppressDistortForLens = false;

	if (!IsEnabled() || !g_pGamePersistent)
		return;

	SGravAnomalyData tmp[IGame_Persistent::kMaxGravAnomalies];
	const u32 count = g_pGamePersistent->CopyGravAnomalies(tmp, IGame_Persistent::kMaxGravAnomalies);
	if (count == 0u)
		return;

	const u32 capped = std::min(count, IGame_Persistent::kMaxGravAnomalies);
	for (u32 i = 0; i < capped; ++i)
	{
		const float suppressR = tmp[i].radius * 1.85f + 1.5f;
		m_extractSuppress[i].pos = tmp[i].pos;
		m_extractSuppress[i].suppressRadiusSq = suppressR * suppressR;
	}
	m_extractSuppressCount = capped;
	RImplementation.m_bSuppressDistortForLens = (m_extractSuppressCount > 0u);
}

bool CR5GravLensing::ShouldSuppressDistortAt(const Fvector& worldPos) const
{
	for (u32 i = 0; i < m_extractSuppressCount; ++i)
	{
		if (worldPos.distance_to_sqr(m_extractSuppress[i].pos) <= m_extractSuppress[i].suppressRadiusSq)
			return true;
	}
	return false;
}

bool CR5GravLensing::RenderMain(
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* scratchRt,
	xrDX12::CDx12RenderTarget* posRt,
	u32 width,
	u32 height,
	xrDX12::CDx12NativeTexture2D* fgMaskTex,
	const std::function<void()>& onPrepareScratch)
{
	m_mainActiveLensCount = 0u;
	m_lastVisibleLenses.store(0u, std::memory_order_relaxed);

	const auto& RV = Device.m_rt_view;
	// Main lensing runs post-upscale (unjittered display image) and caches m_mainLensCb for
	// CSGravLensInvalidateMV: strip Halton TAA jitter (_31/_32) so neither lensing nor anomaly MVs jitter.
	Fmatrix mProjNoJitter = RV.mProject;
	mProjNoJitter._31 = 0.0f;
	mProjNoJitter._32 = 0.0f;
	Fmatrix mPrevProjNoJitter = RV.mProject_prev;
	mPrevProjNoJitter._31 = 0.0f;
	mPrevProjNoJitter._32 = 0.0f;
	return RenderInternal(
		sceneRt, scratchRt, posRt, width, height,
		RV.mView, mProjNoJitter, RV.mView_prev, mPrevProjNoJitter,
		RV.vCameraPosition, RV.vCameraDirection,
		fgMaskTex, onPrepareScratch, true);
}

bool CR5GravLensing::RenderSVP(
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* scratchRt,
	xrDX12::CDx12RenderTarget* posRt,
	u32 width,
	u32 height)
{
	const auto& RV = Device.m_rt_view;
	const Fmatrix& svpView = RV.matrices[1].mView;
	const Fmatrix& svpProj = RV.matrices[1].mProject;
	Fmatrix svpInvView;
	svpInvView.invert(svpView);
	const Fvector svpCamPos = svpInvView.c;
	Fvector svpCamFwd = svpInvView.k;
	if (svpCamFwd.square_magnitude() > 1e-6f)
		svpCamFwd.normalize();
	else
		svpCamFwd = RV.vCameraDirection;

	return RenderInternal(
		sceneRt, scratchRt, posRt, width, height,
		svpView, svpProj, RV.matrices_previous[1].mView, RV.matrices_previous[1].mProject,
		svpCamPos, svpCamFwd,
		nullptr, nullptr, false);
}

bool CR5GravLensing::RenderInternal(
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* scratchRt,
	xrDX12::CDx12RenderTarget* posRt,
	u32 width,
	u32 height,
	const Fmatrix& mView,
	const Fmatrix& mProj,
	const Fmatrix& mPrevView,
	const Fmatrix& mPrevProj,
	const Fvector& camPos,
	const Fvector& camFwd,
	xrDX12::CDx12NativeTexture2D* fgMaskTex,
	const std::function<void()>& onPrepareScratch,
	bool isMainView)
{
	if (!IsEnabled())
		return false;
	if (!sceneRt || !sceneRt->IsValid() || !scratchRt || !scratchRt->IsValid() || !posRt || !posRt->IsValid())
		return false;
	if (width == 0u || height == 0u)
		return false;
	if (!Device.m_rt_env.valid || Device.m_rt_env.grav_anomaly_count == 0u)
		return false;

	// Project visible anomalies into screen-space rects BEFORE touching any GPU resources or shaders
	SGravLensCB cb{};
	u32 visCount = 0u;
	float unionMinU = 1.0f;
	float unionMinV = 1.0f;
	float unionMaxU = 0.0f;
	float unionMaxV = 0.0f;

	const u32 totalAnoms = std::min(Device.m_rt_env.grav_anomaly_count, CRenderDevice::SRenderEnvSnapshot::kMaxGravAnomalies);
	const double camX = double(camPos.x);
	const double camY = double(camPos.y);
	const double camZ = double(camPos.z);

	for (u32 i = 0; i < totalAnoms && visCount < kMaxVisibleLenses; ++i)
	{
		const SGravAnomalyData& a = Device.m_rt_env.grav_anomalies[i];
		if (a.radius <= 0.1f || a.strength <= 0.01f)
			continue;

		Fvector viewCenter;
		float frontZ = 0.05f;
		Fvector4 rectUv;
		if (!ProjectSphereToScreenRect(a.pos, a.radius, mView, mProj, viewCenter, frontZ, rectUv))
			continue;

		// Double-precision anomaly-local subtraction eliminates float jitter far from world origin
		const float lx = float(double(a.pos.x) - camX);
		const float ly = float(double(a.pos.y) - camY);
		const float lz = float(double(a.pos.z) - camZ);

		// Effective Schwarzschild lensing scale (meters) proportional to radius and state strength
		const float rs = clampr(a.radius * 0.17f * a.strength, 0.08f, a.radius * 0.62f);

		SGravLensGPU& dst = cb.lenses[visCount++];
		dst.localCenterAndOuterR.set(lx, ly, lz, a.radius);
		dst.viewCenterAndFrontZ.set(viewCenter.x, viewCenter.y, viewCenter.z, frontZ);
		dst.screenRect = rectUv;
		dst.params.set(rs, a.strength, a.pulsePhase, float(a.kind));

		unionMinU = std::min(unionMinU, rectUv.x);
		unionMinV = std::min(unionMinV, rectUv.y);
		unionMaxU = std::max(unionMaxU, rectUv.z);
		unionMaxV = std::max(unionMaxV, rectUv.w);
	}

	if (visCount == 0u)
		return false;

	if (!EnsureLensingShaders())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.IsFrameActive() ? dev.GetCommandList() : nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!cmd || !bindlessRS || dev.IsDeviceRemoved())
		return false;

	const bool useFgMask = (isMainView && fgMaskTex && fgMaskTex->IsValid() && fgMaskTex->GetRtvHandle(0).ptr != 0 &&
		fgMaskTex->GetWidth() == width && fgMaskTex->GetHeight() == height);
	ID3D12PipelineState* pso = GetLensPso(sceneRt->GetFormat(), useFgMask ? fgMaskTex->GetFormat() : DXGI_FORMAT_UNKNOWN);
	if (!pso)
		return false;

	// Compute padded copy sub-rect (covers maximum possible deflected sample reach = 0.22 UV)
	// so refracted lookups around Einstein rings NEVER sample uninitialized/aliased texels!
	constexpr float kCopyMarginUv = 0.24f;
	const u32 copyMinX = u32(std::max(0, int(std::floor(clampr(unionMinU - kCopyMarginUv, 0.0f, 1.0f) * float(width)))));
	const u32 copyMinY = u32(std::max(0, int(std::floor(clampr(unionMinV - kCopyMarginUv, 0.0f, 1.0f) * float(height)))));
	const u32 copyMaxX = std::min(width,  u32(std::ceil(clampr(unionMaxU + kCopyMarginUv, 0.0f, 1.0f) * float(width))));
	const u32 copyMaxY = std::min(height, u32(std::ceil(clampr(unionMaxV + kCopyMarginUv, 0.0f, 1.0f) * float(height))));
	if (copyMaxX <= copyMinX || copyMaxY <= copyMinY)
		return false;

	// Build frame matrices & CB
	cb.mViewProj.mul(mProj, mView);
	cb.mInvViewProj.invert(cb.mViewProj);
	if (std::fabs(mPrevProj._11) > 1e-5f && std::fabs(mPrevProj._22) > 1e-5f)
		cb.mPrevViewProj.mul(mPrevProj, mPrevView);
	else
		cb.mPrevViewProj = cb.mViewProj;

	cb.vCameraPos.set(camPos.x, camPos.y, camPos.z, Device.m_rt_view.fTimeGlobal);
	cb.vCameraFwd.set(camFwd.x, camFwd.y, camFwd.z, VIEWPORT_NEAR);
	cb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	// Safe half-texel-inset UV clamp inside the actually copied sub-rect
	cb.vCopyUvBounds.set(
		(float(copyMinX) + 0.5f) / float(width),
		(float(copyMinY) + 0.5f) / float(height),
		(float(copyMaxX) - 0.5f) / float(width),
		(float(copyMaxY) - 0.5f) / float(height));
	cb.vLensConfig.set(
		clampr(ps_r5_grav_lensing_strength, 0.25f, 2.5f),
		clampr(ps_r5_grav_lensing_chroma, 0.0f, 2.0f),
		RImplementation.o.dx11_hdr10 ? 1.0f : 0.0f,
		1.0f);
	cb.vLensCounts[0] = visCount;
	cb.vLensCounts[1] = u32(clampr(ps_r5_anomaly_lens_steps, 16, 32));
	cb.vLensCounts[2] = posRt->GetWidth();
	cb.vLensCounts[3] = posRt->GetHeight();

	if (sceneRt->GetFormat() != scratchRt->GetFormat())
		return false;

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(GRAV_ANOMALY_LENSING);

	// Prepare transient aliased scratch RT (BeginSceneFinalAliasedUse) ONLY now that we know we will draw
	if (onPrepareScratch)
		onPrepareScratch();

	// Copy only the padded union AABB sub-rect from sceneRt -> scratchRt
	sceneRt->TransitionTo(cmd, xrDX12::EResourceState::CopySrc);
	scratchRt->TransitionTo(cmd, xrDX12::EResourceState::CopyDst);
	dev.FlushBarriers(cmd);

	const bool fullCopy = (copyMinX == 0u && copyMinY == 0u && copyMaxX == width && copyMaxY == height);
	if (fullCopy &&
		sceneRt->GetWidth() == scratchRt->GetWidth() && sceneRt->GetHeight() == scratchRt->GetHeight())
	{
		cmd->CopyResource(scratchRt->GetResource(), sceneRt->GetResource());
	}
	else
	{
		D3D12_TEXTURE_COPY_LOCATION dstLoc{};
		dstLoc.pResource = scratchRt->GetResource();
		dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		dstLoc.SubresourceIndex = 0;

		D3D12_TEXTURE_COPY_LOCATION srcLoc{};
		srcLoc.pResource = sceneRt->GetResource();
		srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		srcLoc.SubresourceIndex = 0;

		D3D12_BOX srcBox{};
		srcBox.left   = copyMinX;
		srcBox.top    = copyMinY;
		srcBox.front  = 0;
		srcBox.right  = copyMaxX;
		srcBox.bottom = copyMaxY;
		srcBox.back   = 1;

		cmd->CopyTextureRegion(&dstLoc, copyMinX, copyMinY, 0, &srcLoc, &srcBox);
	}

	// Transition for instanced lensing draw back into sceneRt (+ optional rt_fg_mask.a)
	scratchRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	sceneRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	if (useFgMask)
		fgMaskTex->TransitionTo(cmd, D3D12_RESOURCE_STATE_RENDER_TARGET);
	dev.FlushBarriers(cmd);

	D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = {
		sceneRt->GetRtvHandle(),
		useFgMask ? fgMaskTex->GetRtvHandle(0) : D3D12_CPU_DESCRIPTOR_HANDLE{}
	};
	cmd->OMSetRenderTargets(useFgMask ? 2u : 1u, rtvs, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);

	u32 rc[16]{};
	rc[0] = scratchRt->GetSrvIndex().index;
	rc[1] = posRt->GetSrvIndex().index;
	rc[2] = xrDX12::NativePass::SmpLinearClamp().index;

	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->DrawInstanced(6u, visCount, 0u, 0u);

	if (isMainView)
	{
		m_mainLensCb = cb;
		m_mainActiveLensCount = visCount;
		m_lastVisibleLenses.store(visCount, std::memory_order_relaxed);
		m_renderPasses.fetch_add(1u, std::memory_order_relaxed);
	}
	return true;
}

bool CR5GravLensing::InvalidateMotionVectors(
	xrDX12::CDx12NativeTexture2D* fgMvTex,
	xrDX12::CDx12RenderTarget* posRt,
	u32 mvWidth,
	u32 mvHeight)
{
	if (m_mainActiveLensCount == 0u || !IsEnabled())
		return false;
	if (!fgMvTex || !fgMvTex->IsValid() || !fgMvTex->GetMipUav(0).IsValid())
		return false;
	if (!posRt || !posRt->IsValid() || mvWidth == 0u || mvHeight == 0u)
		return false;
	if (!EnsureLensingShaders())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.IsFrameActive() ? dev.GetCommandList() : nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* pso = GetMvInvalidatePso();
	if (!cmd || !bindlessRS || !pso || dev.IsDeviceRemoved())
		return false;

	SGravLensCB mvCb = m_mainLensCb;
	mvCb.vScreenParams.set(float(mvWidth), float(mvHeight), 1.0f / float(mvWidth), 1.0f / float(mvHeight));
	mvCb.vLensCounts[2] = posRt->GetWidth();
	mvCb.vLensCounts[3] = posRt->GetHeight();

	const auto cbSlice = xrDX12::NativePass::UploadCB(&mvCb, sizeof(mvCb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(GRAV_LENS_FG_MV_INVALIDATE);

	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceCS);
	fgMvTex->TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	dev.FlushBarriers(cmd);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetComputeRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);

	u32 rc[16]{};
	rc[0] = posRt->GetSrvIndex().index;
	rc[1] = fgMvTex->GetMipUav(0).index;

	cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
	cmd->SetComputeRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->Dispatch(DivUp(mvWidth, 8u), DivUp(mvHeight, 8u), 1u);

	dev.QueueUavBarrier(cmd, fgMvTex->GetResource());
	dev.FlushBarriers(cmd);
	return true;
}

bool CR5GravLensing::DispatchFgLaserFill(
	xrDX12::CDx12NativeTexture2D* srcHudLessTex,
	xrDX12::CDx12NativeTexture2D* fgMaskTex,
	xrDX12::CDx12NativeTexture2D* dstHudLessTex,
	u32 width,
	u32 height,
	bool isHdr10)
{
	if (!srcHudLessTex || !srcHudLessTex->IsValid() ||
		!fgMaskTex || !fgMaskTex->IsValid() ||
		!dstHudLessTex || !dstHudLessTex->IsValid() ||
		dstHudLessTex->GetRtvHandle(0).ptr == 0 ||
		width == 0u || height == 0u)
	{
		return false;
	}
	if (m_fgFillShaderFailed.load(std::memory_order_acquire))
		return false;
	if (!EnsureFgFillShaders())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.IsFrameActive() ? dev.GetCommandList() : nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* pso = GetFgFillPso(dstHudLessTex->GetFormat());
	if (!cmd || !bindlessRS || !pso || dev.IsDeviceRemoved())
		return false;

	SFgLaserFillCB cb{};
	cb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	cb.vFillParams.set(64.0f, 0.02f, isHdr10 ? 1.0f : 0.0f, 0.0f);

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(FG_LASER_FILL);

	srcHudLessTex->TransitionTo(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	fgMaskTex->TransitionTo(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	dstHudLessTex->TransitionTo(cmd, D3D12_RESOURCE_STATE_RENDER_TARGET);
	dev.FlushBarriers(cmd);

	D3D12_CPU_DESCRIPTOR_HANDLE rtv = dstHudLessTex->GetRtvHandle(0);
	cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);

	u32 rc[16]{};
	rc[0] = srcHudLessTex->GetSrv().index;
	rc[1] = fgMaskTex->GetSrv().index;
	rc[2] = xrDX12::NativePass::SmpLinearClamp().index;

	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->DrawInstanced(3u, 1u, 0u, 0u);

	m_fgFillPasses.fetch_add(1u, std::memory_order_relaxed);
	return true;
}

void CR5GravLensing::GetTelemetry(
	bool& outEnabled,
	bool& outShadersReady,
	u32& outVisibleLenses,
	u32& outRenderPasses,
	u32& outFgFillPasses) const
{
	outEnabled = IsEnabled();
	outShadersReady = m_lensShadersReady.load(std::memory_order_acquire);
	outVisibleLenses = m_lastVisibleLenses.load(std::memory_order_relaxed);
	outRenderPasses = m_renderPasses.load(std::memory_order_relaxed);
	outFgFillPasses = m_fgFillPasses.load(std::memory_order_relaxed);
}

#endif // defined(USE_DX12)
