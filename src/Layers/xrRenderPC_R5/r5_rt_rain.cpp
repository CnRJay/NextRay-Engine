#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_rt_rain.h"
#include "r5_rain_bake.h"
#include "r5_dxr.h"
#include "r5_native_wind.h"
#include "r5_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_resource_base.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../xrRender/xrRender_console.h"

#include <algorithm>
#include <cmath>
#include <cstring>

extern int ps_r4_native_graphics;
extern int ps_ssfx_is_underground;

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileRainDxil(
		const char* relPath,
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage,
		const D3D_SHADER_MACRO* macros,
		bool enable16Bit)
	{
		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			relPath, entryPoint, profile, macros, enable16Bit, dxil, "DX12 RtRain") || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string(relPath) + ":" + entryPoint;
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

CRainSystemDX12& CRainSystemDX12::Instance()
{
	static CRainSystemDX12 s_instance;
	return s_instance;
}

bool CRainSystemDX12::IsEnabled() const
{
	if (!ps_r4_native_graphics || !ps_r5_rt_rain)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved())
		return false;

	const auto& caps = dev.GetCaps();
	if (!caps.supportsShaderModel66 || !caps.supportsRaytracing11)
		return false;

	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;

	if (m_shaderFailed.load(std::memory_order_acquire))
		return false;

	return true;
}

bool CRainSystemDX12::IsRipplesEnabled() const
{
	return m_activeThisFrame && ps_r5_rt_rain_ripples != 0 && m_rippleCellsBuf.IsValid();
}

void CRainSystemDX12::DetectEcosystem()
{
	if (m_ecosystemDetected)
		return;
	m_isAtmos = (FS.exist("$game_shaders$", "r3\\atmos_shared.h") != nullptr);
	m_ecosystemDetected = true;
}

bool CRainSystemDX12::EnsureShaders()
{
	if (m_shadersReady.load(std::memory_order_acquire))
		return true;
	if (m_shadersAttempted)
		return false;
	m_shadersAttempted = true;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!dev.IsCreated() || !bindlessRS || !xrShaderCompiler::IsDxcAvailable())
	{
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	DetectEcosystem();

	D3D_SHADER_MACRO macros[6]{};
	u32 mc = 0;
	macros[mc++] = { "USE_DX12_DXIL", "1" };
	macros[mc++] = { "USE_DX12_BINDLESS", "1" };
	if (CDX11ShaderCache::Instance().IsGBufferStereographic())
		macros[mc++] = { "GBUF_NORMAL_STEREOGRAPHIC", "1" };
	if (CDX11ShaderCache::Instance().IsGBufferHemiSq())
		macros[mc++] = { "GBUF_HEMI_SQRT", "1" };
	macros[mc] = { nullptr, nullptr };

	const bool enable16Bit = dev.GetCaps().supportsNative16BitOps;
	m_csRunoff          = CompileRainDxil("native_rain_runoff.cs",  "CSRunoff",          "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csClearArgs       = CompileRainDxil("native_rain_sim.cs",     "CSClearArgs",       "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csSimDrops        = CompileRainDxil("native_rain_sim.cs",     "CSSimulateDrops",   "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csSimSplashes     = CompileRainDxil("native_rain_sim.cs",     "CSSimulateSplashes","cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csCullSvpDrops    = CompileRainDxil("native_rain_sim.cs",     "CSCullSvpDrops",    "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csCullSvpSplashes = CompileRainDxil("native_rain_sim.cs",     "CSCullSvpSplashes", "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csShelter         = CompileRainDxil("native_rain_shelter.cs", "CSShelter",         "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_vsSurface         = CompileRainDxil("native_rain_surface.hlsl","VSMain",           "vs_6_6", xrDX12::EShaderStage::Vertex,  macros, enable16Bit);
	m_psSurface         = CompileRainDxil("native_rain_surface.hlsl","PSMain",           "ps_6_6", xrDX12::EShaderStage::Pixel,   macros, enable16Bit);
	m_vsDrops           = CompileRainDxil("native_rain_render.hlsl", "VSDrops",          "vs_6_6", xrDX12::EShaderStage::Vertex,  macros, enable16Bit);
	m_psDrops           = CompileRainDxil("native_rain_render.hlsl", "PSDrops",          "ps_6_6", xrDX12::EShaderStage::Pixel,   macros, enable16Bit);
	m_vsSplashes        = CompileRainDxil("native_rain_render.hlsl", "VSSplashes",       "vs_6_6", xrDX12::EShaderStage::Vertex,  macros, enable16Bit);
	m_psSplashes        = CompileRainDxil("native_rain_render.hlsl", "PSSplashes",       "ps_6_6", xrDX12::EShaderStage::Pixel,   macros, enable16Bit);

	if (!m_csRunoff || !m_csClearArgs || !m_csSimDrops || !m_csSimSplashes ||
		!m_csCullSvpDrops || !m_csCullSvpSplashes || !m_csShelter ||
		!m_vsSurface || !m_psSurface || !m_vsDrops || !m_psDrops || !m_vsSplashes || !m_psSplashes)
	{
		Msg("! [DX12 RtRain] SM 6.6 DXIL shader compilation failed — falling back to legacy rain.");
		m_csRunoff.reset();
		m_csClearArgs.reset();
		m_csSimDrops.reset();
		m_csSimSplashes.reset();
		m_csCullSvpDrops.reset();
		m_csCullSvpSplashes.reset();
		m_csShelter.reset();
		m_vsSurface.reset();
		m_psSurface.reset();
		m_vsDrops.reset();
		m_psDrops.reset();
		m_vsSplashes.reset();
		m_psSplashes.reset();
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	// Pre-create all compute PSOs up front to avoid first-rain stutter
	const xrDX12::CDx12ShaderModule* csList[7] = {
		m_csRunoff.get(), m_csClearArgs.get(), m_csSimDrops.get(), m_csSimSplashes.get(),
		m_csCullSvpDrops.get(), m_csCullSvpSplashes.get(), m_csShelter.get()
	};
	for (const xrDX12::CDx12ShaderModule* cs : csList)
	{
		xrDX12::SComputePsoKey key{};
		key.csHash = cs->GetHash();
		key.usesBindlessRootSig = true;
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
		desc.pRootSignature = bindlessRS;
		desc.CS = cs->GetBytecode();
		if (!xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(key, desc))
		{
			Msg("! [DX12 RtRain] Compute PSO creation failed for %s.", cs->GetName().c_str());
			m_shaderFailed.store(true, std::memory_order_release);
			return false;
		}
	}

	m_shaderFailed.store(false, std::memory_order_release);
	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 RtRain] SM 6.6 + DXR 1.1 Physical Rain initialized (Atmos=%d, stereo=%d, hemiSq=%d).",
		int(m_isAtmos),
		int(CDX11ShaderCache::Instance().IsGBufferStereographic()),
		int(CDX11ShaderCache::Instance().IsGBufferHemiSq()));
	return true;
}

bool CRainSystemDX12::EnsureBuffers()
{
	if (m_buffersReady && m_rainDropsBuf.IsValid() && m_rainSplashesBuf.IsValid() &&
		m_rippleCellsBuf.IsValid() && m_rippleCursorsBuf.IsValid() &&
		m_edgeReservoirBuf.IsValid() && m_countersBuf.IsValid() &&
		m_visibleDropsBuf.IsValid() && m_visibleSplashesBuf.IsValid() &&
		m_dropIndirectArgs.IsValid() && m_splashIndirectArgs.IsValid() &&
		m_svpVisibleDropsBuf.IsValid() && m_svpVisibleSplashesBuf.IsValid() &&
		m_svpDropIndirectArgs.IsValid() && m_svpSplashIndirectArgs.IsValid() &&
		m_quadIb.IsValid())
	{
		return true;
	}

	if (!m_quadIb.IsValid())
	{
		static const uint16_t kQuadIndices[6] = { 0, 1, 2, 2, 1, 3 };
		if (!m_quadIb.CreateStatic(kQuadIndices, sizeof(kQuadIndices), L"R5_RtRain_QuadIB"))
			return false;
	}

	const bool ok =
		m_rainDropsBuf.CreateStructured("R5_RtRain_Drops", kMaxRainDrops, sizeof(SRainDropGPU), true) &&
		m_rainSplashesBuf.CreateStructured("R5_RtRain_Splashes", kMaxRainSplashes, sizeof(SRainSplashGPU), true) &&
		m_rippleCellsBuf.CreateStructured("R5_RtRain_RippleCells", kRippleTotal, sizeof(SRainRippleGPU), true) &&
		m_rippleCursorsBuf.CreateStructured("R5_RtRain_RippleCursors", kRippleCursors, sizeof(u32), true) &&
		m_edgeReservoirBuf.CreateStructured("R5_RtRain_EdgeReservoir", kMaxRoofEdges, sizeof(float), true) &&
		m_countersBuf.CreateStructured("R5_RtRain_Counters", 8u, sizeof(u32), true) &&
		m_visibleDropsBuf.CreateStructured("R5_RtRain_VisDrops", kMaxRainDrops, sizeof(u32), true) &&
		m_visibleSplashesBuf.CreateStructured("R5_RtRain_VisSplashes", kMaxRainSplashes, sizeof(u32), true) &&
		m_dropIndirectArgs.CreateRaw("R5_RtRain_DropArgs", 32u, true) &&
		m_splashIndirectArgs.CreateRaw("R5_RtRain_SplashArgs", 32u, true) &&
		m_svpVisibleDropsBuf.CreateStructured("R5_RtRain_SvpVisDrops", kMaxRainDrops, sizeof(u32), true) &&
		m_svpVisibleSplashesBuf.CreateStructured("R5_RtRain_SvpVisSplashes", kMaxRainSplashes, sizeof(u32), true) &&
		m_svpDropIndirectArgs.CreateRaw("R5_RtRain_SvpDropArgs", 32u, true) &&
		m_svpSplashIndirectArgs.CreateRaw("R5_RtRain_SvpSplashArgs", 32u, true);

	if (!ok)
		return false;

	m_buffersReady = true;
	m_needReset = true;
	return true;
}

bool CRainSystemDX12::EnsureShelterResources(u32 width, u32 height, bool isSVP)
{
	const u32 halfW = std::max(width / 2u, 1u);
	const u32 halfH = std::max(height / 2u, 1u);

	if (isSVP)
	{
		if (m_svpShelterTex.IsValid() && m_svpShelterHalfW == halfW && m_svpShelterHalfH == halfH)
			return true;
		m_svpShelterTex.Destroy();
		if (!m_svpShelterTex.Create("R5_RtRain_SvpShelter", halfW, halfH, DXGI_FORMAT_R8_UNORM, 1, true))
			return false;
		m_svpShelterHalfW = halfW;
		m_svpShelterHalfH = halfH;
		return true;
	}

	if (m_rainShelterTex[0].IsValid() && m_rainShelterTex[1].IsValid() &&
		m_shelterHalfW == halfW && m_shelterHalfH == halfH)
	{
		return true;
	}

	m_rainShelterTex[0].Destroy();
	m_rainShelterTex[1].Destroy();
	if (!m_rainShelterTex[0].Create("R5_RtRain_Shelter0", halfW, halfH, DXGI_FORMAT_R8_UNORM, 1, true) ||
		!m_rainShelterTex[1].Create("R5_RtRain_Shelter1", halfW, halfH, DXGI_FORMAT_R8_UNORM, 1, true))
	{
		m_shelterHalfW = 0;
		m_shelterHalfH = 0;
		return false;
	}

	m_shelterHalfW = halfW;
	m_shelterHalfH = halfH;
	m_shelterCurIdx = 0;
	m_shelterHistValid = false;
	return true;
}

CRainSystemDX12::SRainPassCB CRainSystemDX12::BuildPassCB(
	const SR5ViewContext& vc,
	const Fmatrix& prevViewProj,
	bool prevValid,
	u32 width,
	u32 height,
	u32 hizMipCount,
	CNativeWindField* windField,
	bool isSVP,
	bool resetPool) const
{
	SRainPassCB cb{};
	cb.mView         = vc.mView;
	cb.mInvView      = vc.mInvView;
	cb.mProj         = vc.mProj;
	cb.mViewProj     = vc.mViewProj;
	cb.mPrevViewProj = prevViewProj;

	Fvector camRight{ vc.mInvView._11, vc.mInvView._12, vc.mInvView._13 };
	Fvector camUp{ vc.mInvView._21, vc.mInvView._22, vc.mInvView._23 };
	camRight.normalize_safe();
	camUp.normalize_safe();

	const float p11 = std::max(std::abs(vc.mProj._22), 0.1f);
	const float pixelWorldScale = 2.0f / (std::max(float(height), 1.0f) * p11);
	const u32 halfW = std::max(width / 2u, 1u);
	const u32 halfH = std::max(height / 2u, 1u);

	cb.vCameraPos.set(vc.vCameraPos.x, vc.vCameraPos.y, vc.vCameraPos.z, vc.zNear);
	cb.vCameraRight.set(camRight.x, camRight.y, camRight.z, pixelWorldScale);
	cb.vCameraUp.set(camUp.x, camUp.y, camUp.z, isSVP ? 1.0f : 0.0f);
	cb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	cb.vHalfScreenParams.set(float(halfW), float(halfH), 1.0f / float(halfW), 1.0f / float(halfH));
	cb.vProjParams.set(vc.mProj._11, vc.mProj._22, vc.mProj._31, vc.mProj._32);

	const u32 dropBudget = static_cast<u32>(std::clamp(ps_r5_rt_rain_drops, 8192, int(kMaxRainDrops)));
	const u32 activeSky = std::min(dropBudget, kMaxRainDrops - kDripSlots);
	const float rainDensity = clampr(vc.fRainDensity, 0.0f, 1.0f);
	const float wetness = clampr(vc.fWetness, 0.0f, 1.0f);
	// Smooth puddle fill level driven by wetness (builds up smoothly & dries cleanly)
	const float puddleFill = clampr((wetness - 0.08f) / 0.85f, 0.0f, 1.0f);

	cb.vRainParams.set(rainDensity, wetness, std::clamp(vc.fDeltaTime, 0.0005f, 0.05f), vc.fTimeSec);
	cb.vRainConfig.set(
		float(activeSky),
		float(std::clamp(ps_r5_rt_rain_puddles, 0, 2)),
		ps_r5_rt_rain_ripples ? 1.0f : 0.0f,
		ps_r5_rt_rain_shelter_dxr ? 1.0f : 0.0f);

	const bool hasWind = (windField != nullptr && windField->IsReady());
	cb.vWindGlobal.set(_sin(vc.fWindDirection), _cos(vc.fWindDirection), vc.fWindStrength, hasWind ? 1.0f : 0.0f);
	if (hasWind)
		cb.vWindOrigin = windField->GetFieldOriginParams();
	else
		cb.vWindOrigin.set(0.0f, 0.0f, CNativeWindField::FIELD_WORLD_SIZE, 1.0f / float(CNativeWindField::FIELD_RES));

	const auto& bake = CRainBakeManagerDX12::Instance();
	const bool bakeReady = bake.IsReady();
	u32 gW = 0, gH = 0;
	u32 roofEdges = 0;
	if (bakeReady)
	{
		bake.GetGridSize(gW, gH);
		const Fvector2 gOrig = bake.GetGridOrigin();
		const float cell = std::max(bake.GetGridCellSize(), 0.05f);
		const float spanX = std::max(float(gW) * cell, 1.0f);
		const float spanZ = std::max(float(gH) * cell, 1.0f);
		roofEdges = std::min(bake.GetRoofEdgeCount(), kMaxRoofEdges);
		cb.vPuddleGrid.set(gOrig.x, gOrig.y, 1.0f / spanX, 1.0f / spanZ);
		cb.vPuddleGridExtra.set(cell, puddleFill, 1.0f, float(gW));
	}
	else
	{
		cb.vPuddleGrid.set(0.0f, 0.0f, 0.0f, 0.0f);
		cb.vPuddleGridExtra.set(0.25f, puddleFill, 0.0f, 0.0f);
	}

	Fvector toSun{ -vc.vSunDir.x, -vc.vSunDir.y, -vc.vSunDir.z };
	toSun.normalize_safe();
	cb.vSunDirColor.set(toSun.x, toSun.y, toSun.z, vc.sunActive ? 1.0f : 0.0f);
	cb.vSunColor.set(vc.vSunColor.x, vc.vSunColor.y, vc.vSunColor.z, clampr(vc.fSkyOpen, 0.0f, 1.0f));
	cb.vHemiColor.set(vc.vHemiColor.x, vc.vHemiColor.y, vc.vHemiColor.z, (vc.isUnderground || ps_ssfx_is_underground) ? 1.0f : 0.0f);

	const float fogNear = vc.fFogNear;
	const float fogFar  = std::max(vc.fFogFar, fogNear + 1.0f);
	cb.vFogColor.set(vc.vFogColor.x, vc.vFogColor.y, vc.vFogColor.z, fogNear);
	cb.vFogParams.set(1.0f / (fogFar - fogNear), fogFar, float(hizMipCount), prevValid ? 1.0f : 0.0f);

	const float lightningTotal = vc.bLightningActive
		? (vc.vLightningEnvelope.x * 0.35f + vc.vLightningEnvelope.y + vc.vLightningEnvelope.z * 0.7f + vc.vLightningEnvelope.w * 0.4f)
		: 0.0f;
	cb.vLightningDir.set(vc.vLightningDir.x, vc.vLightningDir.y, vc.vLightningDir.z, vc.bLightningActive ? 1.0f : 0.0f);
	cb.vLightningColor.set(vc.vLightningColor.x, vc.vLightningColor.y, vc.vLightningColor.z, lightningTotal);
	cb.vLightningEnv = vc.vLightningEnvelope;

	cb.vFlags[0] = vc.frameIndex;
	cb.vFlags[1] = m_isAtmos ? 1u : 0u;
	cb.vFlags[2] = CDX11ShaderCache::Instance().IsGBufferStereographic() ? 1u : 0u;
	cb.vFlags[3] = CDX11ShaderCache::Instance().IsGBufferHemiSq() ? 1u : 0u;

	cb.vCounts[0] = kMaxRainDrops;
	cb.vCounts[1] = kMaxRainSplashes;
	cb.vCounts[2] = roofEdges;
	cb.vCounts[3] = resetPool ? 1u : 0u;
	return cb;
}

ID3D12PipelineState* CRainSystemDX12::GetSurfacePso(DXGI_FORMAT posFmt, DXGI_FORMAT colFmt)
{
	if (!m_vsSurface || !m_psSurface || posFmt == DXGI_FORMAT_UNKNOWN || colFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsSurface->GetBytecode();
	desc.PS = m_psSurface->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = 2;
	desc.RTVFormats[0] = posFmt;
	desc.RTVFormats[1] = colFmt;
	desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = FALSE;

	desc.DepthStencilState.DepthEnable = FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.StencilEnable = FALSE;

	// EBlendMode::WetnessMrt — RT0 (rt_Position) writes ONLY R|G (preserving .z depth & .a mtl!),
	// RT1 (rt_Color) writes RGBA, blending OFF.
	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = TRUE;
	for (int i = 0; i < 8; ++i)
	{
		auto& rt = desc.BlendState.RenderTarget[i];
		rt.BlendEnable = FALSE;
		rt.LogicOpEnable = FALSE;
		rt.SrcBlend = D3D12_BLEND_ONE;
		rt.DestBlend = D3D12_BLEND_ZERO;
		rt.BlendOp = D3D12_BLEND_OP_ADD;
		rt.SrcBlendAlpha = D3D12_BLEND_ONE;
		rt.DestBlendAlpha = D3D12_BLEND_ZERO;
		rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
		rt.RenderTargetWriteMask = (i == 0)
			? (D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN)
			: D3D12_COLOR_WRITE_ENABLE_ALL;
	}

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsSurface->GetHash();
	key.psHash = m_psSurface->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1; // Bindless RootSig B
	key.renderStateHash =
		(uint64_t(posFmt) << 0) ^
		(uint64_t(colFmt) << 16) ^
		0x5241494E53555246ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

ID3D12PipelineState* CRainSystemDX12::GetDropsPso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt)
{
	if (!m_vsDrops || !m_psDrops || rtvFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsDrops->GetBytecode();
	desc.PS = m_psDrops->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = 1;
	desc.RTVFormats[0] = rtvFmt;
	desc.DSVFormat = dsvFmt;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = TRUE;

	desc.DepthStencilState.DepthEnable = (dsvFmt != DXGI_FORMAT_UNKNOWN) ? TRUE : FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = FALSE;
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
	std::fill_n(desc.BlendState.RenderTarget + 1, 7, rt0);

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsDrops->GetHash();
	key.psHash = m_psDrops->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash =
		(uint64_t(rtvFmt) << 0) ^
		(uint64_t(dsvFmt) << 16) ^
		0x5241494E44524F50ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

ID3D12PipelineState* CRainSystemDX12::GetSplashesPso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt)
{
	if (!m_vsSplashes || !m_psSplashes || rtvFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsSplashes->GetBytecode();
	desc.PS = m_psSplashes->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = 1;
	desc.RTVFormats[0] = rtvFmt;
	desc.DSVFormat = dsvFmt;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = TRUE;

	desc.DepthStencilState.DepthEnable = (dsvFmt != DXGI_FORMAT_UNKNOWN) ? TRUE : FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = FALSE;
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
	std::fill_n(desc.BlendState.RenderTarget + 1, 7, rt0);

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsSplashes->GetHash();
	key.psHash = m_psSplashes->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash =
		(uint64_t(rtvFmt) << 0) ^
		(uint64_t(dsvFmt) << 16) ^
		0x5241494E53504C53ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

bool CRainSystemDX12::DispatchRunoffAndSim(
	const SR5ViewContext& vc,
	xrDX12::CDx12NativeTexture2D* hizTex,
	u32 hizMipCount,
	CNativeWindField* windField)
{
	if (!IsEnabled() || vc.isSVP)
		return false;

	auto& dxr = CDxrManagerDX12::Instance();
	if (!dxr.IsAccelerationStructureReady())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd)
		return false;

	if (!EnsureShaders() || !EnsureBuffers())
		return false;

	// Detect camera teleport (> 25 m jump) to cleanly reset drop/splash/ripple buffers & shelter history
	if (m_prevCamPosValid)
	{
		if (vc.vCameraPos.distance_to_sqr(m_prevCamPos) > (25.0f * 25.0f))
		{
			m_needReset = true;
			m_shelterHistValid = false;
		}
	}
	m_prevCamPos = vc.vCameraPos;
	m_prevCamPosValid = true;
	m_rippleOriginXZ.set(std::floor(vc.vCameraPos.x), std::floor(vc.vCameraPos.z));

	const bool doReset = m_needReset;
	const bool hasHiZ = (hizTex != nullptr && hizTex->IsValid() && hizTex->GetSrv().IsValid() && hizMipCount > 0u);

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(NATIVE_RT_RAIN_SIM);

	// Clear ripple & reservoir buffers cleanly on startup / level load / camera teleport
	if (doReset)
	{
		m_rippleCellsBuf.ClearUavUint(cmd, 0u);
		m_rippleCursorsBuf.ClearUavUint(cmd, 0u);
		m_edgeReservoirBuf.ClearUavUint(cmd, 0u);
		dev.QueueUavBarrier(cmd, m_rippleCellsBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_rippleCursorsBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_edgeReservoirBuf.GetResource());
		m_runoffDrainTimer = 0.0f;
	}

	m_lastRainDensity = clampr(vc.fRainDensity, 0.0f, 1.0f);
	if (m_lastRainDensity > 0.001f)
		m_runoffDrainTimer = 12.0f;
	else
		m_runoffDrainTimer = std::max(0.0f, m_runoffDrainTimer - std::clamp(vc.fDeltaTime, 0.0f, 0.1f));

	const SRainPassCB passCb = BuildPassCB(
		vc, Fidentity, false, vc.width, vc.height, hasHiZ ? hizMipCount : 0u, windField, false, doReset);
	const CDxrManagerDX12::SDxrSceneCB sceneCb = dxr.BuildSceneCB(vc, nullptr);

	const auto passCbSlice  = xrDX12::NativePass::UploadCB(&passCb, sizeof(passCb));
	const auto sceneCbSlice = xrDX12::NativePass::UploadCB(&sceneCb, sizeof(sceneCb));
	if (!passCbSlice.IsValid() || !sceneCbSlice.IsValid())
		return false;

	// 1. Reset Main indirect draw args (and counters on reset)
	m_dropIndirectArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_splashIndirectArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_countersBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	{
		u32 rc[16]{};
		rc[0] = m_dropIndirectArgs.GetUav().index;
		rc[1] = m_splashIndirectArgs.GetUav().index;
		rc[2] = m_countersBuf.GetUav().index;
		be.DispatchBindless(m_csClearArgs.get(), 1u, 1u, 1u, rc, passCbSlice.gpuAddr, 0);
	}
	dev.QueueUavBarrier(cmd, m_dropIndirectArgs.GetResource());
	dev.QueueUavBarrier(cmd, m_splashIndirectArgs.GetResource());
	dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());

	// 2. Pass 1: Roof-Edge Runoff Emitter Simulation
	auto& bake = CRainBakeManagerDX12::Instance();
	const u32 roofEdgeCount = (ps_r5_rt_rain_runoff != 0 && bake.IsReady())
		? std::min(bake.GetRoofEdgeCount(), kMaxRoofEdges) : 0u;
	if (roofEdgeCount > 0u && (m_lastRainDensity > 0.001f || m_runoffDrainTimer > 0.0f || doReset))
	{
		bake.GetRoofEdgesBuf().TransitionTo(cmd, kSrvAll);
		m_edgeReservoirBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_rainDropsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_countersBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

		u32 rc[16]{};
		rc[0] = bake.GetRoofEdgesSrv().index;
		rc[1] = m_edgeReservoirBuf.GetUav().index;
		rc[2] = m_rainDropsBuf.GetUav().index;
		rc[3] = m_countersBuf.GetUav().index;
		be.DispatchBindless(m_csRunoff.get(), (roofEdgeCount + 63u) / 64u, 1u, 1u, rc, passCbSlice.gpuAddr, 0);

		dev.QueueUavBarrier(cmd, m_edgeReservoirBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_rainDropsBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());
	}

	// 3. Pass 2a: 3D Raindrop + Roof Drip Sim, Amortized DXR TraceRayInline, Ripple/Splash Writes & Wave Cull
	m_rainDropsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_rainSplashesBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_rippleCellsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_rippleCursorsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_visibleDropsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_dropIndirectArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_countersBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

	u32 puddleSrvIdx = be.GetNullSrv().index;
	if (bake.IsReady() && bake.GetPuddleMapSrv().IsValid())
	{
		bake.GetPuddleMapTex().TransitionTo(cmd, kSrvAll);
		puddleSrvIdx = bake.GetPuddleMapSrv().index;
	}

	u32 windSrvIdx = be.GetNullSrv().index;
	if (windField && windField->IsReady())
	{
		auto wb = windField->GetWindFieldSrvBind();
		if (wb.srv.IsValid())
		{
			if (wb.res && wb.statePtr && *wb.statePtr != kSrvAll)
			{
				dev.QueueTransition(cmd, wb.res, *wb.statePtr, kSrvAll, false, false);
				*wb.statePtr = kSrvAll;
			}
			windSrvIdx = wb.srv.index;
		}
	}

	u32 hizSrvIdx = be.GetNullSrv().index;
	if (hasHiZ)
	{
		hizTex->TransitionTo(cmd, kSrvAll);
		hizSrvIdx = hizTex->GetSrv().index;
	}

	const xrDX12::SDescriptorIndex smpLinearClamp = xrDX12::NativePass::SmpLinearClamp();
	const xrDX12::SDescriptorIndex smpLinearWrap  = xrDX12::NativePass::SmpLinearWrap();
	const u32 activeSkyCount = std::min(
		static_cast<u32>(std::clamp(ps_r5_rt_rain_drops, 8192, int(kMaxRainDrops))),
		kMaxRainDrops - kDripSlots);
	const u32 totalDropThreads = activeSkyCount + kDripSlots;

	{
		u32 rc[16]{};
		rc[0]  = m_rainDropsBuf.GetUav().index;
		rc[1]  = m_rainSplashesBuf.GetUav().index;
		rc[2]  = m_rippleCellsBuf.GetUav().index;
		rc[3]  = m_rippleCursorsBuf.GetUav().index;
		rc[4]  = m_visibleDropsBuf.GetUav().index;
		rc[5]  = m_dropIndirectArgs.GetUav().index;
		rc[6]  = m_countersBuf.GetUav().index;
		rc[7]  = dxr.GetActiveTlasSrv().index;
		rc[8]  = puddleSrvIdx;
		rc[9]  = windSrvIdx;
		rc[10] = hizSrvIdx;
		rc[11] = smpLinearClamp.IsValid() ? smpLinearClamp.index : xrDX12::kSamplerLinearClamp;
		rc[12] = smpLinearWrap.IsValid()  ? smpLinearWrap.index  : xrDX12::kSamplerLinearWrap;
		be.DispatchBindless(
			m_csSimDrops.get(),
			(totalDropThreads + 63u) / 64u, 1u, 1u,
			rc, passCbSlice.gpuAddr, sceneCbSlice.gpuAddr);
	}

	dev.QueueUavBarrier(cmd, m_rainDropsBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_rainSplashesBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_rippleCellsBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_rippleCursorsBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_visibleDropsBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_dropIndirectArgs.GetResource());
	dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());

	// 4. Pass 2b: Splash aging + Frustum/Hi-Z wave compaction
	m_visibleSplashesBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_splashIndirectArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	{
		u32 rc[16]{};
		rc[0] = m_rainSplashesBuf.GetUav().index;
		rc[1] = m_visibleSplashesBuf.GetUav().index;
		rc[2] = m_splashIndirectArgs.GetUav().index;
		rc[3] = hizSrvIdx;
		be.DispatchBindless(
			m_csSimSplashes.get(),
			(kMaxRainSplashes + 63u) / 64u, 1u, 1u,
			rc, passCbSlice.gpuAddr, 0);
	}
	dev.QueueUavBarrier(cmd, m_rainSplashesBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_visibleSplashesBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_splashIndirectArgs.GetResource());

	m_needReset = false;
	m_simRanThisFrame = true;
	m_activeThisFrame = true;
	m_simDispatches.fetch_add(1u, std::memory_order_relaxed);
	return true;
}

bool CRainSystemDX12::DispatchSvpCull(
	const SR5ViewContext& vc,
	xrDX12::CDx12NativeTexture2D* hizTex,
	u32 hizMipCount)
{
	if (!IsEnabled() || !m_simRanThisFrame || !m_buffersReady || !m_shadersReady.load(std::memory_order_acquire))
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd)
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(NATIVE_RT_RAIN_SVP_CULL);

	const bool hasHiZ = (hizTex != nullptr && hizTex->IsValid() && hizTex->GetSrv().IsValid() && hizMipCount > 0u);
	const SRainPassCB passCb = BuildPassCB(
		vc, Fidentity, false, vc.width, vc.height, hasHiZ ? hizMipCount : 0u, nullptr, true, false);
	const auto passCbSlice = xrDX12::NativePass::UploadCB(&passCb, sizeof(passCb));
	if (!passCbSlice.IsValid())
		return false;

	// Clear SVP indirect args
	m_svpDropIndirectArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_svpSplashIndirectArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_countersBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	{
		u32 rc[16]{};
		rc[0] = m_svpDropIndirectArgs.GetUav().index;
		rc[1] = m_svpSplashIndirectArgs.GetUav().index;
		rc[2] = m_countersBuf.GetUav().index;
		be.DispatchBindless(m_csClearArgs.get(), 1u, 1u, 1u, rc, passCbSlice.gpuAddr, 0);
	}
	dev.QueueUavBarrier(cmd, m_svpDropIndirectArgs.GetResource());
	dev.QueueUavBarrier(cmd, m_svpSplashIndirectArgs.GetResource());

	u32 hizSrvIdx = be.GetNullSrv().index;
	if (hasHiZ)
	{
		hizTex->TransitionTo(cmd, kSrvAll);
		hizSrvIdx = hizTex->GetSrv().index;
	}

	m_rainDropsBuf.TransitionTo(cmd, kSrvAll);
	m_rainSplashesBuf.TransitionTo(cmd, kSrvAll);
	m_svpVisibleDropsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_svpVisibleSplashesBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

	const u32 activeSkyCount = std::min(
		static_cast<u32>(std::clamp(ps_r5_rt_rain_drops, 8192, int(kMaxRainDrops))),
		kMaxRainDrops - kDripSlots);
	const u32 totalDropThreads = activeSkyCount + kDripSlots;

	{
		u32 rc[16]{};
		rc[0] = m_rainDropsBuf.GetSrv().index;
		rc[1] = m_svpVisibleDropsBuf.GetUav().index;
		rc[2] = m_svpDropIndirectArgs.GetUav().index;
		rc[3] = hizSrvIdx;
		be.DispatchBindless(m_csCullSvpDrops.get(), (totalDropThreads + 63u) / 64u, 1u, 1u, rc, passCbSlice.gpuAddr, 0);
	}
	{
		u32 rc[16]{};
		rc[0] = m_rainSplashesBuf.GetSrv().index;
		rc[1] = m_svpVisibleSplashesBuf.GetUav().index;
		rc[2] = m_svpSplashIndirectArgs.GetUav().index;
		rc[3] = hizSrvIdx;
		be.DispatchBindless(m_csCullSvpSplashes.get(), (kMaxRainSplashes + 63u) / 64u, 1u, 1u, rc, passCbSlice.gpuAddr, 0);
	}

	dev.QueueUavBarrier(cmd, m_svpVisibleDropsBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_svpVisibleSplashesBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_svpDropIndirectArgs.GetResource());
	dev.QueueUavBarrier(cmd, m_svpSplashIndirectArgs.GetResource());

	m_svpCulledThisFrame = true;
	return true;
}

bool CRainSystemDX12::DispatchSurfaceWetnessAndPuddles(
	const SR5ViewContext& vc,
	const Fmatrix& prevViewProj,
	bool prevValid,
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* colRt,
	xrDX12::CDx12RenderTarget* mvRt,
	xrDX12::CDx12RenderTarget* posCopyRt,
	xrDX12::CDx12RenderTarget* colCopyRt,
	u32 width,
	u32 height,
	bool isSVP)
{
	if (!IsEnabled())
		return false;
	if (!posRt || !posRt->IsValid() || !colRt || !colRt->IsValid() ||
		!posCopyRt || !posCopyRt->IsValid() || !colCopyRt || !colCopyRt->IsValid() ||
		width == 0u || height == 0u)
	{
		return false;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd)
		return false;

	if (!EnsureShaders() || !EnsureBuffers())
		return false;

	auto& dxr = CDxrManagerDX12::Instance();
	const bool useDxrShelter = (ps_r5_rt_rain_shelter_dxr != 0 && dxr.IsAccelerationStructureReady());
	if (useDxrShelter && !EnsureShelterResources(width, height, isSVP))
		return false;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* surfPso = GetSurfacePso(posRt->GetFormat(), colRt->GetFormat());
	if (!bindlessRS || !surfPso)
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(NATIVE_RT_RAIN_SURFACE);

	const bool shelterPrevValid = (!isSVP && prevValid && m_shelterHistValid);
	SRainPassCB passCb = BuildPassCB(
		vc, prevViewProj, shelterPrevValid, width, height, 0u, nullptr, isSVP, false);
	passCb.vRainConfig.w = useDxrShelter ? 1.0f : 0.0f;

	const auto passCbSlice = xrDX12::NativePass::UploadCB(&passCb, sizeof(passCb));
	if (!passCbSlice.IsValid())
		return false;

	const bool hasMv = (mvRt != nullptr && mvRt->IsValid() && mvRt->GetSrvIndex().IsValid());
	const xrDX12::SDescriptorIndex smpLinearClamp = xrDX12::NativePass::SmpLinearClamp();
	const xrDX12::SDescriptorIndex smpLinearWrap  = xrDX12::NativePass::SmpLinearWrap();

	// ------------------------------------------------------------------------
	// Step 3a: Half-Res DXR Rain Shelter Raycast (Main ping-pong; SVP non-temporal)
	// ------------------------------------------------------------------------
	u32 shelterSrvIdx = be.GetNullSrv().index;
	if (useDxrShelter)
	{
		const CDxrManagerDX12::SDxrSceneCB sceneCb = dxr.BuildSceneCB(vc, nullptr);
		const auto sceneCbSlice = xrDX12::NativePass::UploadCB(&sceneCb, sizeof(sceneCb));
		if (!sceneCbSlice.IsValid())
			return false;

		xrDX12::CDx12NativeTexture2D* dstShelter = nullptr;
		u32 prevShelterSrvIdx = be.GetNullSrv().index;
		if (isSVP)
		{
			dstShelter = &m_svpShelterTex;
		}
		else
		{
			const u32 nextIdx = 1u - m_shelterCurIdx;
			dstShelter = &m_rainShelterTex[nextIdx];
			m_rainShelterTex[m_shelterCurIdx].TransitionTo(cmd, kSrvAll);
			prevShelterSrvIdx = m_rainShelterTex[m_shelterCurIdx].GetSrv().index;
		}

		posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceCS);
		if (hasMv)
			mvRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceCS);
		dstShelter->TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

		const u32 halfW = std::max(width / 2u, 1u);
		const u32 halfH = std::max(height / 2u, 1u);

		u32 rc[16]{};
		rc[0] = dxr.GetActiveTlasSrv().index;
		rc[1] = posRt->GetSrvIndex().index;
		rc[2] = hasMv ? mvRt->GetSrvIndex().index : be.GetNullSrv().index;
		rc[3] = prevShelterSrvIdx;
		rc[4] = dstShelter->GetMipUav(0).index;
		rc[5] = smpLinearClamp.IsValid() ? smpLinearClamp.index : xrDX12::kSamplerLinearClamp;
		rc[6] = smpLinearWrap.IsValid()  ? smpLinearWrap.index  : xrDX12::kSamplerLinearWrap;
		be.DispatchBindless(
			m_csShelter.get(),
			(halfW + 7u) / 8u, (halfH + 7u) / 8u, 1u,
			rc, passCbSlice.gpuAddr, sceneCbSlice.gpuAddr);

		dev.QueueUavBarrier(cmd, dstShelter->GetResource());
		dstShelter->TransitionTo(cmd, kSrvAll);
		shelterSrvIdx = dstShelter->GetSrv().index;

		if (!isSVP)
		{
			m_shelterCurIdx = 1u - m_shelterCurIdx;
			m_shelterHistValid = true;
		}
	}

	// ------------------------------------------------------------------------
	// Step 3b: Copy rt_Position -> rt_Generic_2 & rt_Color -> rt_Generic_temp,
	//          then run WetnessMrt fullscreen PS updating rt_Position.rg + rt_Color.rgba
	// ------------------------------------------------------------------------
	posCopyRt->CopyFrom(cmd, *posRt);
	colCopyRt->CopyFrom(cmd, *colRt);

	posCopyRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	colCopyRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	if (hasMv)
		mvRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);

	auto& bake = CRainBakeManagerDX12::Instance();
	u32 puddleSrvIdx = be.GetNullSrv().index;
	if (bake.IsReady() && bake.GetPuddleMapSrv().IsValid())
	{
		bake.GetPuddleMapTex().TransitionTo(cmd, kSrvAll);
		puddleSrvIdx = bake.GetPuddleMapSrv().index;
	}

	m_rippleCellsBuf.TransitionTo(cmd, kSrvAll);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	colRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);

	const D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = { posRt->GetRtvHandle(), colRt->GetRtvHandle() };
	cmd->OMSetRenderTargets(2u, rtvs, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT scissor{ 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
	cmd->RSSetViewports(1u, &vp);
	cmd->RSSetScissorRects(1u, &scissor);

	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(surfPso);

	u32 rc[16]{};
	rc[0] = posCopyRt->GetSrvIndex().index;
	rc[1] = colCopyRt->GetSrvIndex().index;
	rc[2] = hasMv ? mvRt->GetSrvIndex().index : be.GetNullSrv().index;
	rc[3] = shelterSrvIdx;
	rc[4] = puddleSrvIdx;
	rc[5] = m_rippleCellsBuf.GetSrv().index;
	rc[6] = smpLinearClamp.IsValid() ? smpLinearClamp.index : xrDX12::kSamplerLinearClamp;

	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, passCbSlice.gpuAddr);
	cmd->SetGraphicsRootConstantBufferView(2, be.GetNullCbvAddr());
	cmd->DrawInstanced(3u, 1u, 0u, 0u);

	// Restore rt_Generic_2 (posCopyRt) to neutral zero so downstream passes never read stale rt_Position
	// when no volumetric lights run on this frame.
	static constexpr float kZeroRgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	posCopyRt->ClearColor(cmd, kZeroRgba);

	if (!isSVP)
		m_activeThisFrame = true;
	m_surfacePasses.fetch_add(1u, std::memory_order_relaxed);
	return true;
}

bool CRainSystemDX12::RenderDropsAndSplashes(
	const SR5ViewContext& vc,
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* sceneRefractRt,
	xrDX12::CDx12RenderTarget* posRt,
	ID3DDepthStencilView* depthDsv,
	u32 width,
	u32 height,
	bool isSVP)
{
	if (!IsEnabled() || !m_simRanThisFrame || !m_buffersReady || !m_shadersReady.load(std::memory_order_acquire))
		return false;
	if (isSVP && !m_svpCulledThisFrame)
		return false;
	if (vc.fRainDensity <= 0.001f && m_runoffDrainTimer <= 0.0f)
		return false;
	if (!sceneRt || !sceneRt->IsValid() || !sceneRefractRt || !sceneRefractRt->IsValid() ||
		!posRt || !posRt->IsValid() || !m_quadIb.IsValid() || width == 0u || height == 0u)
	{
		return false;
	}

	auto& dxr = CDxrManagerDX12::Instance();
	if (!dxr.IsAccelerationStructureReady())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd)
		return false;

	// Resolve DSV (depth test LESS_EQUAL, depth write OFF)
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

	ID3D12PipelineState* dropsPso   = GetDropsPso(sceneRt->GetFormat(), hasDsv ? dsvFmt : DXGI_FORMAT_UNKNOWN);
	ID3D12PipelineState* splashesPso = GetSplashesPso(sceneRt->GetFormat(), hasDsv ? dsvFmt : DXGI_FORMAT_UNKNOWN);
	if (!dropsPso || !splashesPso)
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };

	PIX_EVENT(NATIVE_RT_RAIN_RENDER);

	const SRainPassCB passCb = BuildPassCB(vc, Fidentity, false, width, height, 0u, nullptr, isSVP, false);
	const CDxrManagerDX12::SDxrSceneCB sceneCb = dxr.BuildSceneCB(vc, nullptr);

	const auto passCbSlice  = xrDX12::NativePass::UploadCB(&passCb, sizeof(passCb));
	const auto sceneCbSlice = xrDX12::NativePass::UploadCB(&sceneCb, sizeof(sceneCb));
	if (!passCbSlice.IsValid() || !sceneCbSlice.IsValid())
		return false;

	xrDX12::CDx12NativeBuffer& visDrops    = isSVP ? m_svpVisibleDropsBuf    : m_visibleDropsBuf;
	xrDX12::CDx12NativeBuffer& visSplashes = isSVP ? m_svpVisibleSplashesBuf : m_visibleSplashesBuf;
	xrDX12::CDx12NativeBuffer& dropArgs    = isSVP ? m_svpDropIndirectArgs   : m_dropIndirectArgs;
	xrDX12::CDx12NativeBuffer& splashArgs  = isSVP ? m_svpSplashIndirectArgs : m_splashIndirectArgs;

	m_rainDropsBuf.TransitionTo(cmd, kSrvAll);
	m_rainSplashesBuf.TransitionTo(cmd, kSrvAll);
	visDrops.TransitionTo(cmd, kSrvAll);
	visSplashes.TransitionTo(cmd, kSrvAll);
	dropArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
	splashArgs.TransitionTo(cmd, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
	sceneRefractRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	sceneRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);

	const D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = sceneRt->GetRtvHandle();
	cmd->OMSetRenderTargets(1u, &rtvHandle, FALSE, hasDsv ? &dsvHandle : nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT scissor{ 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
	cmd->RSSetViewports(1u, &vp);
	cmd->RSSetScissorRects(1u, &scissor);

	D3D12_INDEX_BUFFER_VIEW ibv{};
	ibv.BufferLocation = m_quadIb.GetGpuAddress();
	ibv.SizeInBytes    = static_cast<UINT>(m_quadIb.GetSizeBytes());
	ibv.Format         = DXGI_FORMAT_R16_UINT;

	const xrDX12::SDescriptorIndex smpLinearClamp = xrDX12::NativePass::SmpLinearClamp();
	u32 rc[16]{};
	rc[0] = m_rainDropsBuf.GetSrv().index;
	rc[1] = visDrops.GetSrv().index;
	rc[2] = sceneRefractRt->GetSrvIndex().index;
	rc[3] = posRt->GetSrvIndex().index;
	rc[4] = dxr.GetActiveTlasSrv().index;
	rc[5] = smpLinearClamp.IsValid() ? smpLinearClamp.index : xrDX12::kSamplerLinearClamp;

	// 1. Analytical 3D optical raindrop capsules (ExecuteIndirect)
	be.DrawIndexedBindlessIndirect(
		dropsPso, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ibv,
		dropArgs.GetResource(), 0u, rc, passCbSlice.gpuAddr, sceneCbSlice.gpuAddr);

	// 2. Normal-aligned impact splashes (ExecuteIndirect)
	rc[0] = m_rainSplashesBuf.GetSrv().index;
	rc[1] = visSplashes.GetSrv().index;
	be.DrawIndexedBindlessIndirect(
		splashesPso, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ibv,
		splashArgs.GetResource(), 0u, rc, passCbSlice.gpuAddr, sceneCbSlice.gpuAddr);

	m_renderDraws.fetch_add(2u, std::memory_order_relaxed);
	return true;
}

void CRainSystemDX12::OnLevelUnload()
{
	m_needReset = true;
	m_shelterHistValid = false;
	m_prevCamPosValid = false;
	m_activeThisFrame = false;
	m_simRanThisFrame = false;
	m_svpCulledThisFrame = false;
	m_runoffDrainTimer = 0.0f;
	m_lastRainDensity = 0.0f;
}

void CRainSystemDX12::OnResize()
{
	m_rainShelterTex[0].Destroy();
	m_rainShelterTex[1].Destroy();
	m_svpShelterTex.Destroy();
	m_shelterHalfW = 0;
	m_shelterHalfH = 0;
	m_svpShelterHalfW = 0;
	m_svpShelterHalfH = 0;
	m_shelterCurIdx = 0;
	m_shelterHistValid = false;
}

void CRainSystemDX12::OnDeviceReset()
{
	OnLevelUnload();
	OnResize();

	m_rainDropsBuf.Destroy();
	m_rainSplashesBuf.Destroy();
	m_rippleCellsBuf.Destroy();
	m_rippleCursorsBuf.Destroy();
	m_edgeReservoirBuf.Destroy();
	m_countersBuf.Destroy();
	m_visibleDropsBuf.Destroy();
	m_visibleSplashesBuf.Destroy();
	m_dropIndirectArgs.Destroy();
	m_splashIndirectArgs.Destroy();
	m_svpVisibleDropsBuf.Destroy();
	m_svpVisibleSplashesBuf.Destroy();
	m_svpDropIndirectArgs.Destroy();
	m_svpSplashIndirectArgs.Destroy();
	m_quadIb.Destroy(0);

	m_csRunoff.reset();
	m_csClearArgs.reset();
	m_csSimDrops.reset();
	m_csSimSplashes.reset();
	m_csCullSvpDrops.reset();
	m_csCullSvpSplashes.reset();
	m_csShelter.reset();
	m_vsSurface.reset();
	m_psSurface.reset();
	m_vsDrops.reset();
	m_psDrops.reset();
	m_vsSplashes.reset();
	m_psSplashes.reset();

	m_buffersReady = false;
	m_ecosystemDetected = false;
	m_isAtmos = false;
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
}

void CRainSystemDX12::Destroy()
{
	OnDeviceReset();
	m_simDispatches.store(0u, std::memory_order_relaxed);
	m_surfacePasses.store(0u, std::memory_order_relaxed);
	m_renderDraws.store(0u, std::memory_order_relaxed);
}

void CRainSystemDX12::GetTelemetry(
	bool& outEnabled,
	bool& outActive,
	bool& outShadersReady,
	bool& outIsAtmos,
	u32&  outDropBudget,
	u32&  outSimDispatches,
	u32&  outSurfacePasses,
	u32&  outRenderDraws) const
{
	outEnabled       = IsEnabled();
	outActive        = m_activeThisFrame;
	outShadersReady  = IsShaderReady();
	outIsAtmos       = m_isAtmos;
	outDropBudget    = static_cast<u32>(std::clamp(ps_r5_rt_rain_drops, 8192, int(kMaxRainDrops)));
	outSimDispatches = m_simDispatches.load(std::memory_order_relaxed);
	outSurfacePasses = m_surfacePasses.load(std::memory_order_relaxed);
	outRenderDraws   = m_renderDraws.load(std::memory_order_relaxed);
}

#endif // USE_DX12
