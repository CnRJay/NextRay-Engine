#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_physical_sky.h"
#include "r5.h"
#include "r5_console.h"
#include "../xrRender/dxEnvironmentRender.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "../xrRender/ResourceManager.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_resource_base.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../../xrEngine/IGame_Persistent.h"
#include "../../xrEngine/Environment.h"
#include "../../xrEngine/thunderbolt.h"

#include <algorithm>
#include <cmath>
#include <cstring>

extern int ps_r4_native_graphics;
extern int ps_ssfx_is_underground;

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	constexpr u32 kInvalidSrv = 0xFFFFFFFFu;
	constexpr float kAtmosCubeLevel = 1.75f;

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileSkyDxil(
		const char* relPath,
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage,
		bool enable16Bit)
	{
		D3D_SHADER_MACRO macros[3]{};
		macros[0] = { "USE_DX12_DXIL", "1" };
		macros[1] = { "USE_DX12_BINDLESS", "1" };
		macros[2] = { nullptr, nullptr };

		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			relPath, entryPoint, profile, macros, enable16Bit, dxil, "DX12 PhysicalSky") || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string(relPath) + ":" + entryPoint;
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), stage, xrDX12::EShaderFormat::DXC_DXIL_SM66, fullName.c_str()))
			return nullptr;
		return mod;
	}

	inline float Vec4MaxAbsDiff(const Fvector4& a, const Fvector4& b)
	{
		return std::max({ std::fabs(a.x - b.x), std::fabs(a.y - b.y), std::fabs(a.z - b.z), std::fabs(a.w - b.w) });
	}

	inline float SmoothStepF(float edge0, float edge1, float x)
	{
		const float denom = edge1 - edge0;
		if (std::fabs(denom) < 1e-6f)
			return (x >= edge1) ? 1.0f : 0.0f;
		const float t = clampr((x - edge0) / denom, 0.0f, 1.0f);
		return t * t * (3.0f - 2.0f * t);
	}

	inline float LerpF(float a, float b, float t)
	{
		return a + (b - a) * t;
	}

	inline u32 DivUp(u32 a, u32 b)
	{
		return (a + b - 1u) / b;
	}

	u32 GetSafeLegacyCubeSrvIndex(const ref_texture& tex)
	{
		if (!tex || !tex->IsLoaded())
			return kInvalidSrv;
		xrDX12::SDx12SrvView* view = tex->get_SRView();
		if (!view || !view->ownerTex)
			return kInvalidSrv;
		// Non-blocking on-demand sky request: never bind unloaded or 2D fallback placeholders as TextureCube!
		if (!xrDX12::CDx12Texture::RequestOnDemand(view->ownerTex))
			return kInvalidSrv;
		if (!view->ownerTex->IsCubemap())
			return kInvalidSrv;
		const auto idx = view->GetLiveSrvIndex();
		return idx.IsValid() ? idx.index : kInvalidSrv;
	}

	void ResolveLegacyCubePair(const STextureList& list, u32& outIdx0, u32& outIdx1)
	{
		outIdx0 = (list.size() >= 1) ? GetSafeLegacyCubeSrvIndex(list[0].second) : kInvalidSrv;
		outIdx1 = (list.size() >= 2) ? GetSafeLegacyCubeSrvIndex(list[1].second) : kInvalidSrv;
		// Mirror HoldSkyUntilLoaded semantics: if one cube is loaded and the other is still streaming, hold the loaded one
		if (outIdx0 != kInvalidSrv && outIdx1 == kInvalidSrv)
			outIdx1 = outIdx0;
		else if (outIdx1 != kInvalidSrv && outIdx0 == kInvalidSrv)
			outIdx0 = outIdx1;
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

CR5PhysicalSky& CR5PhysicalSky::Instance()
{
	static CR5PhysicalSky s_instance;
	return s_instance;
}

bool CR5PhysicalSky::IsActive() const
{
	if (!ps_r4_native_graphics || ps_r5_sky_mode != 1)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved())
		return false;

	if (!dev.GetCaps().supportsShaderModel66)
		return false;

	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;

	if (m_shaderFailed.load(std::memory_order_acquire))
		return false;

	return true;
}

bool CR5PhysicalSky::ShouldSkipLegacySkybox() const
{
	if (!IsActive() || !m_prePassRanThisFrame)
		return false;
	if (ps_ssfx_is_underground != 0)
		return false;
	// Mode 0 (physical_emission) always skips legacy skybox.
	// Mode 1 (legacy_wfx_skybox_blend) only draws legacy skybox while WFX blend > 0.001.
	if (ps_r5_sky_wfx_mode == 1 && m_wfxBlend > 0.001f)
		return false;
	return true;
}

bool CR5PhysicalSky::ShouldBlendLegacyWfxSkybox() const
{
	return IsActive() && m_prePassRanThisFrame && (ps_ssfx_is_underground == 0) &&
		(ps_r5_sky_wfx_mode == 1) && (m_wfxBlend > 0.001f);
}

bool CR5PhysicalSky::ConsumeNeedsEnvResync()
{
	const bool v = m_needsEnvResync;
	m_needsEnvResync = false;
	return v;
}

void CR5PhysicalSky::UnbindBakedCubemapsFromUsers()
{
	if (!DEV)
		return;

	xrDX12::SDx12ResourceHandle* ownedHandles[4] = {
		m_bakedSkyCube[0].GetResourceHandle(),
		m_bakedSkyCube[1].GetResourceHandle(),
		m_bakedEnvIrrCube[0].GetResourceHandle(),
		m_bakedEnvIrrCube[1].GetResourceHandle()
	};

	auto isOwned = [&](ID3DBaseTexture* surf) -> bool
	{
		if (!surf)
			return false;
		for (auto* h : ownedHandles)
		{
			if (h && h == surf)
				return true;
		}
		return false;
	};

	static const char* const kUserTexNames[4] = {
		"$user$sky0",
		"$user$sky1",
		r2_T_envs0,
		r2_T_envs1
	};

	for (const char* name : kUserTexNames)
	{
		CTexture* tex = DEV->_FindTexture(name);
		if (!tex)
			continue;
		ID3DBaseTexture* cur = tex->surface_get();
		const bool owned = isOwned(cur);
		_RELEASE(cur);
		if (owned)
			tex->surface_set(nullptr);
	}
}

bool CR5PhysicalSky::ResolveActiveEnvCubemaps(SResolvedEnvCubemaps& out) const
{
	out = SResolvedEnvCubemaps{};
	if (!IsActive() || !HasBakedCubemaps())
		return false;

	const auto& skyCube = m_bakedSkyCube[m_cubeReadIdx];
	const auto& irrCube = m_bakedEnvIrrCube[m_cubeReadIdx];
	if (!skyCube.IsValid() || !irrCube.IsValid() ||
		!skyCube.GetResourceHandle() || !irrCube.GetResourceHandle())
		return false;

	out.useBaked = true;
	out.sky0 = skyCube.GetResourceHandle();
	out.sky1 = skyCube.GetResourceHandle();
	out.irr0 = irrCube.GetResourceHandle();
	out.irr1 = irrCube.GetResourceHandle();
	out.skySrv0 = xrDX12::NativePass::SSrvBind::FromTexCubeConst(skyCube);
	out.skySrv1 = out.skySrv0;
	out.irrSrv0 = xrDX12::NativePass::SSrvBind::FromTexCubeConst(irrCube);
	out.irrSrv1 = out.irrSrv0;
	out.envWeight = 0.0f;
	out.skyRot = 0.0f; // Baked cubes are world-space (legacy WFX cube pre-rotated inside bake shader)
	return true;
}

void CR5PhysicalSky::NotifyCameraCut(bool snapWfx)
{
	m_cloudHistValid = false;
	m_forceFullCubeBake = true;
	m_nextBakeFace = 0u;
	if (snapWfx)
		m_wfxBlend = 0.0f;
}

void CR5PhysicalSky::OnLevelUnload()
{
	m_cloudHistValid = false;
	m_forceFullCubeBake = true;
	m_cubemapsReady = false;
	m_prePassRanThisFrame = false;
	m_cloudShadowActiveThisFrame = false;
	m_cloudShadowParams = SCloudShadowParams{};
	m_nextBakeFace = 0u;
	m_wfxBlend = 0.0f;
	m_prevLightningActive = false;
	m_lastWindFrame = u32(-1);
}

void CR5PhysicalSky::OnDeviceReset()
{
	// Detach any $user$sky0/1 or $user$env_s0/1 textures referencing our baked handles BEFORE destroying them
	UnbindBakedCubemapsFromUsers();

	m_transmittanceLut.Destroy();
	m_multiScatterLut.Destroy();
	m_skyViewLut.Destroy();
	m_aerialPerspLut.Destroy();
	m_shapeNoise3D.Destroy();
	m_detailNoise3D.Destroy();
	m_weatherMap2D.Destroy();
	m_cloudShadowTex.Destroy();
	for (int i = 0; i < 2; ++i)
	{
		m_bakedSkyCube[i].Destroy();
		m_bakedEnvIrrCube[i].Destroy();
		m_cloudHistCol[i].Destroy();
		m_cloudHistDep[i].Destroy();
	}
	m_cloudTraceCol.Destroy();
	m_cloudTraceDep.Destroy();
	m_svpCloudCol.Destroy();
	m_svpCloudDep.Destroy();

	m_staticResReady = false;
	m_noiseBaked = false;
	m_transDirty = true;
	m_cubemapsReady = false;
	m_forceFullCubeBake = true;
	m_cloudHistValid = false;
	m_prePassRanThisFrame = false;
	m_cloudShadowActiveThisFrame = false;
	m_cloudShadowParams = SCloudShadowParams{};
	m_cubeReadIdx = 0u;
	m_nextBakeFace = 0u;
	m_cloudHistIdx = 0u;
	m_cloudW = m_cloudH = m_traceW = m_traceH = 0u;
	m_svpCloudW = m_svpCloudH = 0u;
	m_lastCloudsResMode = -1;
	m_cachedRayleigh.set(-1.f, -1.f, -1.f, -1.f);
}

void CR5PhysicalSky::Destroy()
{
	OnDeviceReset();
	m_csTransmittance.reset();
	m_csMultiScatter.reset();
	m_csSkyView.reset();
	m_csAerialPersp.reset();
	m_csGenShapeNoise.reset();
	m_csGenDetailNoise.reset();
	m_csWeatherMap.reset();
	m_csCloudShadowMap.reset();
	m_csApplyCloudShadows.reset();
	m_csCloudTrace.reset();
	m_csCloudResolve.reset();
	m_csBakeSkyFace.reset();
	m_csDownsampleCubeMip.reset();
	m_csBakeIrrFace.reset();
	m_vsComposite.reset();
	m_psComposite.reset();
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
	m_wasActiveLastFrame = false;
}

bool CR5PhysicalSky::EnsureShaders()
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

	const bool enable16Bit = dev.GetCaps().supportsNative16BitOps;
	m_csTransmittance     = CompileSkyDxil("native_sky_lut.hlsl",       "CSTransmittance",      "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csMultiScatter      = CompileSkyDxil("native_sky_lut.hlsl",       "CSMultiScattering",    "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csSkyView           = CompileSkyDxil("native_sky_lut.hlsl",       "CSSkyView",            "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csAerialPersp       = CompileSkyDxil("native_sky_lut.hlsl",       "CSAerialPerspective",  "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csGenShapeNoise     = CompileSkyDxil("native_clouds.hlsl",        "CSGenShapeNoise3D",    "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csGenDetailNoise    = CompileSkyDxil("native_clouds.hlsl",        "CSGenDetailNoise3D",   "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csWeatherMap        = CompileSkyDxil("native_clouds.hlsl",        "CSCloudWeatherMap",    "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csCloudShadowMap    = CompileSkyDxil("native_clouds.hlsl",        "CSCloudShadowMap",     "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csApplyCloudShadows = CompileSkyDxil("native_clouds.hlsl",        "CSApplyCloudShadows",  "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csCloudTrace        = CompileSkyDxil("native_clouds.hlsl",        "CSCloudTrace",         "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csCloudResolve      = CompileSkyDxil("native_clouds.hlsl",        "CSCloudResolve",       "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csBakeSkyFace       = CompileSkyDxil("native_sky_cubemap.hlsl",   "CSBakeSkyFace",        "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csDownsampleCubeMip = CompileSkyDxil("native_sky_cubemap.hlsl",   "CSDownsampleCubeMip",  "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csBakeIrrFace       = CompileSkyDxil("native_sky_cubemap.hlsl",   "CSBakeIrradianceFace", "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_vsComposite         = CompileSkyDxil("native_sky_composite.hlsl", "VSMain",               "vs_6_6", xrDX12::EShaderStage::Vertex,  enable16Bit);
	m_psComposite         = CompileSkyDxil("native_sky_composite.hlsl", "PSMain",               "ps_6_6", xrDX12::EShaderStage::Pixel,   enable16Bit);

	if (!m_csTransmittance || !m_csMultiScatter || !m_csSkyView || !m_csAerialPersp ||
		!m_csGenShapeNoise || !m_csGenDetailNoise || !m_csWeatherMap ||
		!m_csCloudShadowMap || !m_csApplyCloudShadows || !m_csCloudTrace ||
		!m_csCloudResolve || !m_csBakeSkyFace || !m_csDownsampleCubeMip || !m_csBakeIrrFace ||
		!m_vsComposite || !m_psComposite)
	{
		Msg("! [DX12 PhysicalSky] SM 6.6 DXIL shader compilation failed — falling back to legacy skybox.");
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	// Pre-create compute PSOs up front to avoid first-frame stutter
	const xrDX12::CDx12ShaderModule* csList[14] = {
		m_csTransmittance.get(), m_csMultiScatter.get(), m_csSkyView.get(), m_csAerialPersp.get(),
		m_csGenShapeNoise.get(), m_csGenDetailNoise.get(), m_csWeatherMap.get(),
		m_csCloudShadowMap.get(), m_csApplyCloudShadows.get(), m_csCloudTrace.get(),
		m_csCloudResolve.get(), m_csBakeSkyFace.get(), m_csDownsampleCubeMip.get(), m_csBakeIrrFace.get()
	};
	for (const xrDX12::CDx12ShaderModule* cs : csList)
	{
		if (!GetComputePso(cs))
		{
			Msg("! [DX12 PhysicalSky] Compute PSO creation failed for %s.", cs->GetName().c_str());
			m_shaderFailed.store(true, std::memory_order_release);
			return false;
		}
	}

	m_shaderFailed.store(false, std::memory_order_release);
	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 PhysicalSky] UE5-Style 4-LUT Physical Atmosphere + Volumetric Clouds + SkyLight Cubemap Bake ready.");
	return true;
}

bool CR5PhysicalSky::EnsureStaticResources()
{
	if (m_staticResReady && m_transmittanceLut.IsValid() && m_multiScatterLut.IsValid() &&
		m_skyViewLut.IsValid() && m_aerialPerspLut.IsValid() &&
		m_shapeNoise3D.IsValid() && m_detailNoise3D.IsValid() && m_weatherMap2D.IsValid() &&
		m_cloudShadowTex.IsValid() &&
		m_bakedSkyCube[0].IsValid() && m_bakedSkyCube[1].IsValid() &&
		m_bakedEnvIrrCube[0].IsValid() && m_bakedEnvIrrCube[1].IsValid())
	{
		return true;
	}

	const bool ok =
		m_transmittanceLut.Create("R5_Sky_TransLUT", kTransW, kTransH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_multiScatterLut.Create("R5_Sky_MultiScatLUT", kMultiScatSz, kMultiScatSz, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_skyViewLut.Create("R5_Sky_SkyViewLUT", kSkyViewW, kSkyViewH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_aerialPerspLut.Create("R5_Sky_AerialPersp3D", kAerialSz, kAerialSz, kAerialSz, DXGI_FORMAT_R16G16B16A16_FLOAT, true) &&
		m_shapeNoise3D.Create("R5_Sky_CloudShape3D", kShapeNoise, kShapeNoise, kShapeNoise, DXGI_FORMAT_R8G8B8A8_UNORM, true) &&
		m_detailNoise3D.Create("R5_Sky_CloudDetail3D", kDetailNoise, kDetailNoise, kDetailNoise, DXGI_FORMAT_R8G8B8A8_UNORM, true) &&
		m_weatherMap2D.Create("R5_Sky_CloudWeather2D", kWeatherSz, kWeatherSz, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_cloudShadowTex.Create("R5_Sky_CloudShadow2D", kCloudShadowSz, kCloudShadowSz, DXGI_FORMAT_R16_FLOAT, 1, true, false, false) &&
		m_bakedSkyCube[0].Create("R5_Sky_BakedCube0", kSkyCubeSz, DXGI_FORMAT_R16G16B16A16_FLOAT, kSkyCubeMips, true) &&
		m_bakedSkyCube[1].Create("R5_Sky_BakedCube1", kSkyCubeSz, DXGI_FORMAT_R16G16B16A16_FLOAT, kSkyCubeMips, true) &&
		m_bakedEnvIrrCube[0].Create("R5_Sky_BakedIrr0", kIrrCubeSz, DXGI_FORMAT_R16G16B16A16_FLOAT, kIrrCubeMips, true) &&
		m_bakedEnvIrrCube[1].Create("R5_Sky_BakedIrr1", kIrrCubeSz, DXGI_FORMAT_R16G16B16A16_FLOAT, kIrrCubeMips, true);

	if (!ok)
		return false;

	m_staticResReady = true;
	m_noiseBaked = false;
	m_transDirty = true;
	m_forceFullCubeBake = true;
	m_cubemapsReady = false;
	m_nextBakeFace = 0u;
	return true;
}

bool CR5PhysicalSky::EnsureMainCloudTargets(u32 renderW, u32 renderH)
{
	const int resMode = clampr(ps_r5_clouds_res, 0, 1);
	const u32 wantCloudW = (resMode == 0) ? std::max(DivUp(renderW, 2u), 16u) : std::max(renderW, 16u);
	const u32 wantCloudH = (resMode == 0) ? std::max(DivUp(renderH, 2u), 16u) : std::max(renderH, 16u);
	const u32 wantTraceW = std::max(DivUp(wantCloudW, 4u), 4u);
	const u32 wantTraceH = std::max(DivUp(wantCloudH, 4u), 4u);

	if (m_cloudW == wantCloudW && m_cloudH == wantCloudH &&
		m_lastCloudsResMode == resMode &&
		m_cloudTraceCol.IsValid() && m_cloudTraceDep.IsValid() &&
		m_cloudHistCol[0].IsValid() && m_cloudHistCol[1].IsValid() &&
		m_cloudHistDep[0].IsValid() && m_cloudHistDep[1].IsValid())
	{
		return true;
	}

	const bool ok =
		m_cloudTraceCol.Create("R5_Sky_CloudTraceCol", wantTraceW, wantTraceH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_cloudTraceDep.Create("R5_Sky_CloudTraceDep", wantTraceW, wantTraceH, DXGI_FORMAT_R16_FLOAT, 1, true, false, false) &&
		m_cloudHistCol[0].Create("R5_Sky_CloudHistCol0", wantCloudW, wantCloudH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_cloudHistCol[1].Create("R5_Sky_CloudHistCol1", wantCloudW, wantCloudH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_cloudHistDep[0].Create("R5_Sky_CloudHistDep0", wantCloudW, wantCloudH, DXGI_FORMAT_R16_FLOAT, 1, true, false, false) &&
		m_cloudHistDep[1].Create("R5_Sky_CloudHistDep1", wantCloudW, wantCloudH, DXGI_FORMAT_R16_FLOAT, 1, true, false, false);

	if (!ok)
		return false;

	m_cloudW = wantCloudW;
	m_cloudH = wantCloudH;
	m_traceW = wantTraceW;
	m_traceH = wantTraceH;
	m_lastCloudsResMode = resMode;
	m_cloudHistValid = false;
	return true;
}

bool CR5PhysicalSky::EnsureSvpCloudTargets(u32 svpW, u32 svpH)
{
	const u32 wantW = std::max(DivUp(svpW, 4u), 8u);
	const u32 wantH = std::max(DivUp(svpH, 4u), 8u);
	if (m_svpCloudW == wantW && m_svpCloudH == wantH && m_svpCloudCol.IsValid() && m_svpCloudDep.IsValid())
		return true;

	const bool ok =
		m_svpCloudCol.Create("R5_Sky_SvpCloudCol", wantW, wantH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_svpCloudDep.Create("R5_Sky_SvpCloudDep", wantW, wantH, DXGI_FORMAT_R16_FLOAT, 1, true, false, false);

	if (!ok)
		return false;

	m_svpCloudW = wantW;
	m_svpCloudH = wantH;
	return true;
}

ID3D12PipelineState* CR5PhysicalSky::GetComputePso(const xrDX12::CDx12ShaderModule* cs) const
{
	if (!cs)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	xrDX12::SComputePsoKey key{};
	key.csHash = cs->GetHash();
	key.usesBindlessRootSig = true;
	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.CS = cs->GetBytecode();
	return xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(key, desc);
}

ID3D12PipelineState* CR5PhysicalSky::GetCompositePso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt, bool alphaBlend) const
{
	if (!m_vsComposite || !m_psComposite || rtvFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsComposite->GetBytecode();
	desc.PS = m_psComposite->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = 1;
	desc.RTVFormats[0] = rtvFmt;
	desc.DSVFormat = dsvFmt;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = FALSE;

	// VSMain emits pos.z = 1.0: with DepthFunc = LESS_EQUAL and DepthWrite = ZERO,
	// Hardware Early-Z automatically rejects ALL solid geometry (depth < 1.0) AND SVP corner mask (depth == 0.0)!
	desc.DepthStencilState.DepthEnable = (dsvFmt != DXGI_FORMAT_UNKNOWN) ? TRUE : FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = FALSE;
	auto& rt0 = desc.BlendState.RenderTarget[0];
	rt0.BlendEnable = alphaBlend ? TRUE : FALSE;
	rt0.LogicOpEnable = FALSE;
	rt0.SrcBlend = D3D12_BLEND_SRC_ALPHA;
	rt0.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
	rt0.BlendOp = D3D12_BLEND_OP_ADD;
	rt0.SrcBlendAlpha = D3D12_BLEND_ONE;
	rt0.DestBlendAlpha = D3D12_BLEND_ZERO;
	rt0.BlendOpAlpha = D3D12_BLEND_OP_ADD;
	rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
	std::fill_n(desc.BlendState.RenderTarget + 1, 7, rt0);

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsComposite->GetHash();
	key.psHash = m_psComposite->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash =
		(uint64_t(rtvFmt) << 0) ^
		(uint64_t(dsvFmt) << 16) ^
		(alphaBlend ? 0x534B59424C454E44ull : 0x534B595245504C41ull);

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

void CR5PhysicalSky::BuildAtmosphereAndCloudCB(
	u32 renderW,
	u32 renderH,
	const Fmatrix& mView,
	const Fmatrix& mInvView,
	const Fmatrix& mProj,
	const Fmatrix& mPrevViewProj,
	const Fvector& camPos,
	bool hasPrevViewProj,
	SSkyAtmosphereCB& outAtmo,
	SSkyCloudCB& outCloud)
{
	const bool onRT = CRenderThread::IsOnRenderThread();
	const u32 frameIdx = onRT ? Device.m_rt_view.dwFrame : Device.dwFrame;
	const float dt = Device.Paused() ? 0.0f : clampr(onRT ? Device.m_rt_view.fTimeDelta : Device.fTimeDelta, 0.0f, 0.1f);
	const float timeSec = onRT ? Device.m_rt_view.fTimeGlobal : Device.fTimeGlobal;

	Fmatrix mVP;
	mVP.mul(mProj, mView);
	Fmatrix mInvVP = Fidentity;
	D3DXMatrixInverse(reinterpret_cast<D3DXMATRIX*>(&mInvVP), nullptr, reinterpret_cast<const D3DXMATRIX*>(&mVP));

	// Pull live post-override environment snapshot (immune to thunderbolt sun_dir hijacking!)
	Fvector3 baseSunDir{ 0.3f, -0.6f, 0.5f };
	Fvector3 baseSunCol{ 0.9f, 0.85f, 0.78f };
	Fvector3 baseSkyCol{ 0.5f, 0.55f, 0.65f };
	Fvector3 baseFogCol{ 0.45f, 0.48f, 0.52f };
	Fvector4 cloudsCol{ 1.f, 1.f, 1.f, 0.45f };
	Fvector4 hemiCol{ 0.35f, 0.38f, 0.42f, 1.f };
	float fogDens = 0.25f;
	float rainDens = 0.0f;
	float windDir = 0.0f;
	float windVel = 200.0f;
	float gameTimeSec = 43200.0f; // 12:00 default
	float skyRot = 0.0f;
	float envWeight = 0.0f;
	bool  envPaused = false;
	bool  wfxActive = false;
	float wfxTime = 0.0f;
	float wfxTotal = 0.0f;
	float wfxTrans = 60.0f;
	float ltxCloudCov = -1.0f;
	float ltxMieTurb = -1.0f;
	Fvector3 ltxOzoneTint{ -1.f, -1.f, -1.f };
	float env0Rain = 0.0f, env1Rain = 0.0f;
	float env0CloudsA = 0.45f, env1CloudsA = 0.45f;
	bool  envPairValid = false;
	SLightningFlashState lightning{};

	if (Device.m_rt_env.valid)
	{
		const auto& snap = Device.m_rt_env;
		baseSunDir = snap.base_sun_dir;
		baseSunCol = snap.base_sun_color;
		baseSkyCol = snap.base_sky_color;
		baseFogCol = snap.base_fog_color;
		cloudsCol = snap.clouds_color;
		hemiCol = snap.hemi_color;
		fogDens = snap.fog_density;
		rainDens = snap.rain_density;
		windDir = snap.wind_direction;
		windVel = snap.wind_velocity;
		gameTimeSec = snap.game_time;
		skyRot = snap.sky_rotation;
		envWeight = snap.weight;
		envPaused = snap.env_paused;
		wfxActive = snap.wfx_active;
		wfxTime = snap.wfx_time;
		wfxTotal = snap.wfx_total_time;
		wfxTrans = snap.wfx_trans_time;
		ltxCloudCov = snap.phys_cloud_coverage;
		ltxMieTurb = snap.phys_mie_turbidity;
		ltxOzoneTint = snap.phys_ozone_tint;
		env0Rain = snap.env0_rain_density;
		env1Rain = snap.env1_rain_density;
		env0CloudsA = snap.env0_clouds_alpha;
		env1CloudsA = snap.env1_clouds_alpha;
		envPairValid = snap.env_pair_valid;
		lightning = snap.lightning;
	}
	else if (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
	{
		auto& env = g_pGamePersistent->Environment();
		const auto& desc = *env.CurrentEnv;
		if (env.eff_Thunderbolt && env.eff_Thunderbolt->IsFlashApplied())
		{
			baseSunDir = env.eff_Thunderbolt->GetBaseSunDir();
			baseSunCol = env.eff_Thunderbolt->GetBaseSunColor();
			baseSkyCol = env.eff_Thunderbolt->GetBaseSkyColor();
			baseFogCol = env.eff_Thunderbolt->GetBaseFogColor();
		}
		else
		{
			baseSunDir = desc.sun_dir;
			baseSunCol = desc.sun_color;
			baseSkyCol = desc.sky_color;
			baseFogCol = desc.fog_color;
		}
		cloudsCol = desc.clouds_color;
		hemiCol = desc.hemi_color;
		fogDens = desc.fog_density;
		rainDens = desc.rain_density;
		windDir = desc.wind_direction;
		windVel = desc.wind_velocity;
		gameTimeSec = env.GetGameTime();
		skyRot = desc.sky_rotation;
		envWeight = desc.weight;
		envPaused = env.m_paused;
		wfxActive = env.bWFX;
		wfxTime = env.wfx_time;
		wfxTotal = env.wfx_total_time;
		wfxTrans = 5.0f * _max(env.fTimeFactor, 1e-3f);
		ltxCloudCov = desc.phys_cloud_coverage;
		ltxMieTurb = desc.phys_mie_turbidity;
		ltxOzoneTint = desc.phys_ozone_tint;
		if (env.Current[0] && env.Current[1])
		{
			env0Rain = env.Current[0]->rain_density;
			env1Rain = env.Current[1]->rain_density;
			env0CloudsA = env.Current[0]->clouds_color.w;
			env1CloudsA = env.Current[1]->clouds_color.w;
			envPairValid = true;
		}
		if (env.eff_Thunderbolt)
			env.eff_Thunderbolt->GetFlashState(lightning);
	}

	const float envDt = envPaused ? 0.0f : dt;

	// Update smooth WFX blend over WFX_TRANS_TIME * fTimeFactor game-time units (once per main frame)
	{
		float targetWfx = 0.0f;
		if (wfxActive && wfxTrans > 1e-3f)
		{
			const float outFade = clampr(wfxTime / wfxTrans, 0.0f, 1.0f);
			const float elapsed = std::max(0.0f, wfxTotal - wfxTime);
			const float inFade = (wfxTotal > wfxTrans) ? clampr(elapsed / wfxTrans, 0.0f, 1.0f) : 1.0f;
			targetWfx = std::min(inFade, outFade);
		}
		const float step = (envDt > 0.0f) ? clampr(envDt / 5.0f, 0.0f, 1.0f) : 0.0f;
		if (step > 0.0f)
		{
			if (m_wfxBlend < targetWfx) m_wfxBlend = std::min(targetWfx, m_wfxBlend + step);
			else                        m_wfxBlend = std::max(targetWfx, m_wfxBlend - step);
		}
		else if (!wfxActive && !envPaused)
		{
			m_wfxBlend = targetWfx;
		}

		// Trigger immediate 6-face cubemap rebuild on lightning strike onset
		if (lightning.active && !m_prevLightningActive)
			m_forceFullCubeBake = true;
		m_prevLightningActive = lightning.active;

		// CPU double-precision wind drift (wrapped mod 48 km — zero 6.4M m float jitter!)
		if (m_lastWindFrame != frameIdx)
		{
			m_lastWindFrame = frameIdx;
			const float speedMul = clampr(ps_r5_clouds_speed, 0.0f, 4.0f);
			const float windMs = std::max(windVel * 0.015f, 3.5f) * speedMul; // m/s at cloud altitude
			const float windRad = -windDir + PI_DIV_2;
			const float dxM = std::cos(windRad) * windMs * envDt;
			const float dzM = std::sin(windRad) * windMs * envDt;
			m_lastDeltaWindMX = dxM;
			m_lastDeltaWindMZ = dzM;
			m_windOffsetKmX = std::fmod(m_windOffsetKmX + double(dxM) * 0.001, 48.0);
			m_windOffsetKmZ = std::fmod(m_windOffsetKmZ + double(dzM) * 0.001, 48.0);
			if (m_windOffsetKmX < 0.0) m_windOffsetKmX += 48.0;
			if (m_windOffsetKmZ < 0.0) m_windOffsetKmZ += 48.0;

			// Authoritative CPU double2 storm-front squall origin (16 km toroidal grid)
			m_frontOriginKmX = std::fmod(m_frontOriginKmX + double(dxM) * 0.001 * 1.15, 16.0);
			m_frontOriginKmZ = std::fmod(m_frontOriginKmZ + double(dzM) * 0.001 * 1.15, 16.0);
			if (m_frontOriginKmX < 0.0) m_frontOriginKmX += 16.0;
			if (m_frontOriginKmZ < 0.0) m_frontOriginKmZ += 16.0;
		}
	}

	// =========================================================================
	// Atmospherics .ltx -> Physical Sun / Moon / Atmosphere / Cloud Mapper
	// =========================================================================
	const float gameHour = std::fmod(std::max(gameTimeSec, 0.0f) / 3600.0f, 24.0f);
	// Continuous 24h solar elevation arc (Chernobyl latitude ~51.4°N: sunrise ~05:30, noon ~13:00, sunset ~20:30)
	const float solarPhase = (gameHour - 13.0f) * (PI / 12.0f);
	const float clockSunSin = std::cos(solarPhase) * 0.72f - 0.14f; // [-0.86 .. +0.58]

	// Un-hijacked X-Ray light direction pointing TOWARD light source (base_sun_dir points down -> invert)
	Fvector3 xRayToLight{ -baseSunDir.x, -baseSunDir.y, -baseSunDir.z };
	if (xRayToLight.square_magnitude() < 1e-6f)
		xRayToLight.set(0.3f, 0.7f, 0.5f);
	xRayToLight.normalize();

	const float sunColLuma = baseSunCol.x * 0.2126f + baseSunCol.y * 0.7152f + baseSunCol.z * 0.0722f;
	const float skyColLuma = baseSkyCol.x * 0.2126f + baseSkyCol.y * 0.7152f + baseSkyCol.z * 0.0722f;

	// Blend smoothly between X-Ray's sun_dir during day and sub-horizon sun at night (since Anomaly repurposes sun_dir for moon at night)
	const float dayArcMask = SmoothStepF(-0.08f, 0.08f, clockSunSin);
	Fvector3 sunDirToward = xRayToLight;
	if (dayArcMask < 0.999f)
	{
		// Push physical sun smoothly below horizon along its twilight azimuth
		Fvector2 horiz{ xRayToLight.x, xRayToLight.z };
		const float hLen = horiz.magnitude();
		if (hLen > 1e-4f) { horiz.x /= hLen; horiz.y /= hLen; }
		else              { horiz.set(0.0f, 1.0f); }
		const float targetSin = LerpF(std::min(clockSunSin, -0.05f), xRayToLight.y, dayArcMask);
		const float targetCos = std::sqrt(std::max(1.0f - targetSin * targetSin, 0.0f));
		sunDirToward.set(horiz.x * targetCos, targetSin, horiz.y * targetCos);
		sunDirToward.normalize();
	}

	// Procedural Moon direction: at night align with X-Ray's nocturnal light dir (so moon disc matches moon shadows!)
	Fvector3 moonDirToward;
	if (dayArcMask < 0.35f && xRayToLight.y > 0.08f)
	{
		moonDirToward = xRayToLight;
	}
	else
	{
		// Inclined anti-solar lunar orbit
		const float moonAz = solarPhase + PI + 0.45f;
		const float moonEl = clampr(-clockSunSin * 0.85f + 0.18f, -0.4f, 0.75f);
		const float cEl = std::sqrt(std::max(1.0f - moonEl * moonEl, 0.0f));
		moonDirToward.set(std::sin(moonAz) * cEl, moonEl, std::cos(moonAz) * cEl);
		moonDirToward.normalize();
	}

	// Night transition (sun elevation < -4° -> sin < -0.0698)
	const float nightBlend = SmoothStepF(0.06f, -0.07f, sunDirToward.y);
	const float starVis = SmoothStepF(-0.02f, -0.14f, sunDirToward.y) * (1.0f - clampr(rainDens * 0.75f + m_wfxBlend * 0.8f, 0.0f, 0.95f));

	// Calibrated physical solar & lunar illuminance matched to X-Ray / Atmospherics mood
	const float sunDayFade = SmoothStepF(-0.08f, 0.04f, sunDirToward.y);
	const float sunEnergy = std::max(sunColLuma * 1.45f, skyColLuma * 1.10f) * sunDayFade;
	const float sunScale = clampr(sunEnergy * 3.2f, 0.0f, 8.0f);
	Fvector3 sunTint{
		LerpF(1.0f, baseSunCol.x / std::max(sunColLuma, 0.05f), 0.35f),
		LerpF(0.97f, baseSunCol.y / std::max(sunColLuma, 0.05f), 0.35f),
		LerpF(0.94f, baseSunCol.z / std::max(sunColLuma, 0.05f), 0.35f)
	};
	const Fvector3 sunIllum{
		clampr(sunTint.x * sunScale, 0.0f, 10.0f),
		clampr(sunTint.y * sunScale, 0.0f, 10.0f),
		clampr(sunTint.z * sunScale, 0.0f, 10.0f)
	};
	const float sunDiscMult = SmoothStepF(-0.01f, 0.06f, sunDirToward.y) *
		clampr(1.0f - rainDens * 0.85f - fogDens * 0.65f, 0.08f, 1.0f);

	// Cool moonlight scattering (~0.03..0.08x sun luminance) so nights are atmospheric & never pitch-black voids
	const float moonPhase = 0.65f + 0.30f * std::sin(gameTimeSec * 0.00004f + 1.1f);
	const float moonBaseLum = LerpF(0.012f, 0.14f, nightBlend) * (0.45f + 0.55f * moonPhase) *
		std::max(0.45f, skyColLuma * 2.2f);
	const Fvector3 moonIllum{
		moonBaseLum * 0.68f,
		moonBaseLum * 0.82f,
		moonBaseLum * 1.15f
	};

	// Rayleigh / Mie / Ozone physical parameters mapped from Atmospherics fog/rain/WFX
	const float fogClamped = clampr(fogDens, 0.0f, 1.0f);
	const float rainClamped = clampr(rainDens, 0.0f, 1.0f);
	const float cloudsAlpha = clampr(cloudsCol.w, 0.0f, 1.0f);

	const float mieTurbidity = (ltxMieTurb >= 0.0f)
		? ltxMieTurb
		: LerpF(1.0f, 4.5f, clampr(fogClamped * 0.78f + rainClamped * 0.45f, 0.0f, 1.0f));
	const float wfxMieBoost = (ps_r5_sky_wfx_mode == 0) ? (1.0f + 2.8f * m_wfxBlend) : 1.0f;

	const Fvector4 rayleighScat{ 5.802e-3f, 13.558e-3f, 33.1e-3f, 8.0f };
	const Fvector4 mieParams{
		3.996e-3f * mieTurbidity * wfxMieBoost,
		0.440e-3f * mieTurbidity * (1.0f + 1.8f * rainClamped + (ps_r5_sky_wfx_mode == 0 ? 3.5f * m_wfxBlend : 0.0f)),
		1.2f,
		LerpF(0.80f, 0.62f, clampr(fogClamped * 0.6f + rainClamped * 0.4f, 0.0f, 1.0f))
	};
	Fvector3 ozoneRgb{ 0.650e-3f, 1.881e-3f, 0.085e-3f };
	if (ltxOzoneTint.x >= 0.0f && ltxOzoneTint.y >= 0.0f && ltxOzoneTint.z >= 0.0f)
	{
		ozoneRgb.x *= clampr(ltxOzoneTint.x, 0.1f, 5.0f);
		ozoneRgb.y *= clampr(ltxOzoneTint.y, 0.1f, 5.0f);
		ozoneRgb.z *= clampr(ltxOzoneTint.z, 0.1f, 5.0f);
	}
	if (ps_r5_sky_wfx_mode == 0 && m_wfxBlend > 1e-4f)
	{
		// Emission shifts ozone absorption heavily into green/blue -> ominous crimson/violet Zone sky
		ozoneRgb.x = LerpF(ozoneRgb.x, 0.35e-3f, m_wfxBlend);
		ozoneRgb.y = LerpF(ozoneRgb.y, 4.80e-3f, m_wfxBlend);
		ozoneRgb.z = LerpF(ozoneRgb.z, 2.20e-3f, m_wfxBlend);
	}
	const Fvector4 ozoneAbsorb{ ozoneRgb.x, ozoneRgb.y, ozoneRgb.z, 32.0f };
	const Fvector4 groundAlbedo{ 0.18f, 0.20f, 0.16f, 1.0f };

	// Check if Transmittance / Multi-Scattering LUTs need recomputing
	if (Vec4MaxAbsDiff(rayleighScat, m_cachedRayleigh) > 1e-5f ||
		Vec4MaxAbsDiff(mieParams, m_cachedMie) > 1e-5f ||
		Vec4MaxAbsDiff(ozoneAbsorb, m_cachedOzone) > 1e-5f ||
		Vec4MaxAbsDiff(groundAlbedo, m_cachedGround) > 1e-5f)
	{
		m_transDirty = true;
		m_cachedRayleigh = rayleighScat;
		m_cachedMie = mieParams;
		m_cachedOzone = ozoneAbsorb;
		m_cachedGround = groundAlbedo;
	}

	// Cloud deck parameters mapped from Atmospherics .ltx + cvars
	float globalCoverage = clampr(0.15f + 0.70f * cloudsAlpha + 0.35f * rainClamped, 0.0f, 1.0f);
	if (ltxCloudCov >= 0.0f)
		globalCoverage = clampr(ltxCloudCov, 0.0f, 1.0f);
	if (ps_r5_clouds_coverage >= 0.0f)
		globalCoverage = clampr(ps_r5_clouds_coverage, 0.0f, 1.0f);
	if (ps_r5_sky_wfx_mode == 0 && m_wfxBlend > 1e-4f)
		globalCoverage = LerpF(globalCoverage, std::max(globalCoverage, 0.88f), m_wfxBlend);

	const float baseAltM = clampr(ps_r5_clouds_altitude, 300.0f, 4000.0f);
	const float baseAltKm = std::max(0.30f, (baseAltM * 0.001f) * LerpF(1.0f, 0.60f, rainClamped));
	const float thicknessKm = LerpF(1.35f, 3.10f, clampr(rainClamped * 0.70f + m_wfxBlend * 0.65f, 0.0f, 1.0f));
	const float topAltKm = baseAltKm + thicknessKm;
	const float cloudType = clampr(0.25f + 0.45f * cloudsAlpha + 0.45f * rainClamped + 0.35f * m_wfxBlend, 0.0f, 1.0f);
	const float densityScale = LerpF(0.65f, 1.75f, clampr(rainClamped * 0.65f + cloudsAlpha * 0.35f + m_wfxBlend * 0.5f, 0.0f, 1.0f));
	const float cirrusCov = clampr((1.0f - rainClamped * 0.7f) * (0.20f + 0.45f * cloudsAlpha), 0.0f, 0.85f);

	// Calibrated Atmospherics cube normalization terms (matches native_ssr_trace.cs & native_dxr_reflections.hlsl: max(sky, 0.002) * 1.7)
	const Fvector3 skyCalib{
		std::max(baseSkyCol.x, 0.002f) * 1.7f,
		std::max(baseSkyCol.y, 0.002f) * 1.7f,
		std::max(baseSkyCol.z, 0.002f) * 1.7f
	};
	const float lumHemi = ps_r2_sun_lumscale_hemi;
	const Fvector3 envPrev{
		(hemiCol.x * 2.0f + EPS) * 2.0f * lumHemi,
		(hemiCol.y * 2.0f + EPS) * 2.0f * lumHemi,
		(hemiCol.z * 2.0f + EPS) * 2.0f * lumHemi
	};
	const Fvector3 envTint{
		std::pow(std::max(hemiCol.x, 0.0f), 2.2f),
		std::pow(std::max(hemiCol.y, 0.0f), 2.2f),
		std::pow(std::max(hemiCol.z, 0.0f), 2.2f)
	};
	const float lPrev = envPrev.x * 0.2126f + envPrev.y * 0.7152f + envPrev.z * 0.0722f;
	const float lTint = std::max(envTint.x * 0.2126f + envTint.y * 0.7152f + envTint.z * 0.0722f, 1e-6f);
	const float envScale = (lPrev / lTint) * kAtmosCubeLevel;

	// Emission crimson/violet pulse (driven by live WFX sky/fog colors when r5_sky_wfx_mode == 0)
	const Fvector3 wfxEmTint{
		std::max(baseSkyCol.x * 1.4f + baseFogCol.x * 0.6f, 0.65f),
		std::min(baseSkyCol.y * 0.45f + baseFogCol.y * 0.25f, 0.22f),
		std::max(baseSkyCol.z * 0.65f + 0.18f, 0.18f)
	};
	const float wfxPulse = m_wfxBlend * (0.35f + 0.65f * std::pow(0.5f + 0.5f * std::sin(timeSec * 2.3f) * std::cos(timeSec * 0.87f), 2.0f));

	// Lightning flash envelope (AllWeatherJS)
	const float boltSkyFlash = lightning.active
		? clampr(lightning.returnStroke * 1.15f + lightning.bolt * 0.75f + lightning.afterglow * 0.35f + lightning.leader * 0.2f, 0.0f, 3.0f)
		: 0.0f;

	// Populate b1: SSkyAtmosphereCB
	outAtmo = {};
	outAtmo.mViewProj = mVP;
	outAtmo.mInvViewProj = mInvVP;
	outAtmo.mPrevViewProj = hasPrevViewProj ? mPrevViewProj : mVP;
	outAtmo.mInvView = mInvView;

	const float camAltKm = std::max(camPos.y * 0.001f + 0.08f, 0.011f);
	outAtmo.vCamPosKm.set(camPos.x, camPos.y, camPos.z, camAltKm);
	outAtmo.vSunDirElev.set(sunDirToward.x, sunDirToward.y, sunDirToward.z, sunDirToward.y);
	outAtmo.vSunIlluminance.set(sunIllum.x, sunIllum.y, sunIllum.z, sunDiscMult);
	outAtmo.vMoonDirPhase.set(moonDirToward.x, moonDirToward.y, moonDirToward.z, moonPhase * nightBlend);
	outAtmo.vMoonIlluminance.set(moonIllum.x, moonIllum.y, moonIllum.z, starVis);

	outAtmo.vRayleighScat = rayleighScat;
	outAtmo.vMieParams = mieParams;
	outAtmo.vOzoneAbsorb = ozoneAbsorb;
	outAtmo.vGroundAlbedo = groundAlbedo;

	outAtmo.vFogTintParams.set(baseFogCol.x, baseFogCol.y, baseFogCol.z, clampr(fogClamped * 0.85f + rainClamped * 0.35f, 0.0f, 1.0f));
	outAtmo.vSkyColorCalib.set(skyCalib.x, skyCalib.y, skyCalib.z, kAtmosCubeLevel);
	outAtmo.vEnvColorCalib.set(envTint.x * envScale, envTint.y * envScale, envTint.z * envScale, m_wfxBlend);
	outAtmo.vWfxEmission.set(wfxEmTint.x, wfxEmTint.y, wfxEmTint.z, wfxPulse);

	outAtmo.vLightningDirFlash.set(lightning.dirToBolt.x, std::max(lightning.dirToBolt.y, 0.1f), lightning.dirToBolt.z, boltSkyFlash);
	outAtmo.vLightningColor.set(lightning.flashColor.x, lightning.flashColor.y, lightning.flashColor.z, skyRot);

	outAtmo.vScreenParams.set(float(renderW), float(renderH), 1.0f / float(std::max(renderW, 1u)), 1.0f / float(std::max(renderH, 1u)));
	outAtmo.vTimeParams.set(timeSec, envDt, float(frameIdx & 0xFFFFu), gameHour);
	outAtmo.vFlags[0] = (ps_r5_sky_wfx_mode == 1) ? 1u : 0u;
	outAtmo.vFlags[1] = (ps_ssfx_is_underground != 0) ? 1u : 0u;
	outAtmo.vFlags[2] = 0u;
	outAtmo.vFlags[3] = 0u;

	// Populate b2: SSkyCloudCB
	const u32 quality = static_cast<u32>(clampr(ps_r5_clouds_quality, 0, 2));
	static const u32 kStepCounts[3] = { 24u, 36u, 48u };
	static const u32 kSunSteps[3]   = { 3u,  4u,  6u  };
	static const float kDetailAmt[3] = { 0.22f, 0.36f, 0.48f };

	// Lookup optional legacy WFX skybox SRVs for mode 1 cubemap crossfade (strictly loaded TextureCube only)
	u32 legSky0Idx = kInvalidSrv;
	u32 legSky1Idx = kInvalidSrv;
	if (ps_r5_sky_wfx_mode == 1 && m_wfxBlend > 1e-4f && g_pGamePersistent &&
		g_pGamePersistent->Environment().CurrentEnv &&
		g_pGamePersistent->Environment().CurrentEnv->m_pDescriptorMixer)
	{
		auto& mixRen = *reinterpret_cast<dxEnvDescriptorMixerRender*>(&*g_pGamePersistent->Environment().CurrentEnv->m_pDescriptorMixer);
		const STextureList& skyList = (onRT && mixRen.rt_snapshot_valid) ? mixRen.rt_sky_r_textures : mixRen.sky_r_textures;
		ResolveLegacyCubePair(skyList, legSky0Idx, legSky1Idx);
	}

	const Fvector3 cloudAmb{
		std::max(hemiCol.x * 0.65f + baseSkyCol.x * 0.35f, 0.008f),
		std::max(hemiCol.y * 0.65f + baseSkyCol.y * 0.35f, 0.010f),
		std::max(hemiCol.z * 0.65f + baseSkyCol.z * 0.35f, 0.014f)
	};

	outCloud = {};
	outCloud.vCloudLayer.set(baseAltKm, topAltKm, globalCoverage, densityScale);
	outCloud.vCloudShape.set(0.22f, 1.65f, kDetailAmt[quality], cloudType);
	outCloud.vCloudWind.set(float(m_windOffsetKmX), float(m_windOffsetKmZ), m_lastDeltaWindMX, m_lastDeltaWindMZ);
	outCloud.vCloudCirrus.set(9.2f, cirrusCov, 0.65f, 1.0f);
	outCloud.vCloudDims.set(float(m_cloudW), float(m_cloudH), float(m_traceW), float(m_traceH));
	outCloud.vCloudLighting.set(cloudAmb.x, cloudAmb.y, cloudAmb.z, (m_cloudHistValid && hasPrevViewProj) ? 1.0f : 0.0f);
	outCloud.vCloudParams[0] = m_frameCounter & 15u;
	outCloud.vCloudParams[1] = quality;
	outCloud.vCloudParams[2] = 0u;
	outCloud.vCloudParams[3] = kSkyCubeSz;
	outCloud.vCloudExtra[0] = kStepCounts[quality];
	outCloud.vCloudExtra[1] = kSunSteps[quality];
	outCloud.vCloudExtra[2] = legSky0Idx;
	outCloud.vCloudExtra[3] = legSky1Idx;
	outCloud.vCloudExtraF.set(envWeight, (ps_r5_sky_wfx_mode == 0) ? m_wfxBlend : 0.0f, rainClamped, 1.0f);

	// Wave 5.3b (Part D.2a): ochre Approaching Storm Fronts (yields by 1 - m_wfxBlend during Blowouts)
	{
		const float windRad = -windDir + PI_DIV_2;
		const float fDirX = std::cos(windRad);
		const float fDirZ = std::sin(windRad);
		const float wfxYield = clampr(1.0f - m_wfxBlend, 0.0f, 1.0f);
		const bool frontsEnabled = (ps_r5_weather_fronts != 0) && (ps_ssfx_is_underground == 0) &&
			(ps_r5_clouds_coverage < 0.0f) && (ltxCloudCov < 0.0f) && (wfxYield > 1e-3f);

		float frontBlend = 0.0f;
		float frontPosKm = 0.0f;
		float wallAnvilBoost = 0.0f;
		float squallStrength = 0.0f;
		float cov0 = globalCoverage, type0 = cloudType, r0 = rainClamped, dens0 = densityScale;
		float cov1 = globalCoverage, type1 = cloudType, r1 = rainClamped, dens1 = densityScale;

		if (frontsEnabled)
		{
			if (envPairValid)
			{
				const float cA0 = clampr(env0CloudsA, 0.0f, 1.0f);
				const float cA1 = clampr(env1CloudsA, 0.0f, 1.0f);
				r0 = clampr(env0Rain, 0.0f, 1.0f);
				r1 = clampr(env1Rain, 0.0f, 1.0f);
				cov0  = clampr(0.15f + 0.70f * cA0 + 0.35f * r0, 0.0f, 1.0f);
				cov1  = clampr(0.15f + 0.70f * cA1 + 0.35f * r1, 0.0f, 1.0f);
				type0 = clampr(0.25f + 0.45f * cA0 + 0.45f * r0, 0.0f, 1.0f);
				type1 = clampr(0.25f + 0.45f * cA1 + 0.45f * r1, 0.0f, 1.0f);
				dens0 = LerpF(0.65f, 1.75f, clampr(r0 * 0.65f + cA0 * 0.35f, 0.0f, 1.0f));
				dens1 = LerpF(0.65f, 1.75f, clampr(r1 * 0.65f + cA1 * 0.35f, 0.0f, 1.0f));

				const float deltaCov = std::fabs(cov1 - cov0);
				const float deltaRain = std::fabs(r1 - r0);
				const float transitionMag = std::max(deltaCov, deltaRain * 1.25f);
				if (transitionMag > 0.04f)
				{
					// Advance front across [-18 km .. +18 km] along wind direction as envWeight progresses 0 -> 1
					frontPosKm = LerpF(-18.0f, 18.0f, clampr(envWeight, 0.0f, 1.0f));
					frontBlend = SmoothStepF(0.04f, 0.22f, transitionMag) * wfxYield;
					// Leading-edge cumulonimbus anvil wall strengthens when stormier weather approaches
					const float stormAdvance = clampr((cov1 - cov0) * 1.2f + (r1 - r0) * 1.8f, 0.0f, 1.0f);
					wallAnvilBoost = clampr(stormAdvance * 0.85f + std::max(r0, r1) * 0.35f, 0.0f, 1.0f) * frontBlend;
				}
			}

			// Mesoscale moving squall bands roll across partly-cloudy and rainy skies even between keyframes
			const float midCovActivity = SmoothStepF(0.12f, 0.35f, globalCoverage) * (1.0f - SmoothStepF(0.88f, 0.99f, globalCoverage) * 0.45f);
			squallStrength = clampr(midCovActivity * 0.45f + rainClamped * 0.65f, 0.0f, 1.0f) * wfxYield;
		}

		outCloud.vFrontDirWeight.set(fDirX, fDirZ, frontPosKm, frontBlend);
		outCloud.vFrontState0.set(cov0, type0, r0, dens0);
		outCloud.vFrontState1.set(cov1, type1, r1, dens1);
		outCloud.vFrontSquall.set(float(m_frontOriginKmX), float(m_frontOriginKmZ), squallStrength, wallAnvilBoost);
	}

	// Wave 5.3b (Part D.2a): solstice World-Texel-Snapped Light-Ortho Cloud Shadow Projection
	m_cloudShadowParams = SCloudShadowParams{};
	{
		const float shadowStrength = clampr(ps_r5_cloud_shadow_strength, 0.0f, 1.0f);
		const float shadowExtentM = clampr(ps_r5_cloud_shadow_extent, 512.0f, 4096.0f);
		const bool wantShadow = (ps_r5_cloud_shadows != 0) && (ps_ssfx_is_underground == 0) &&
			(sunDirToward.y > 0.015f) && (globalCoverage > 0.005f) && (shadowStrength > 0.001f);

		if (wantShadow)
		{
			// Camera-rotation-independent orthonormal basis (R, U, L) from un-hijacked base_sun_dir
			Fvector refAxis = (std::fabs(sunDirToward.y) < 0.98f) ? Fvector{ 0.f, 1.f, 0.f } : Fvector{ 0.f, 0.f, 1.f };
			Fvector axisR;
			axisR.crossproduct(refAxis, sunDirToward);
			axisR.normalize_safe();
			Fvector axisU;
			axisU.crossproduct(sunDirToward, axisR);
			axisU.normalize_safe();

			// Snap camera projection in (R, U) plane to exact integer multiples of world texel size (double precision!)
			const double texelM = double(shadowExtentM) / double(kCloudShadowSz);
			const double camR = double(camPos.x) * double(axisR.x) + double(camPos.y) * double(axisR.y) + double(camPos.z) * double(axisR.z);
			const double camU = double(camPos.x) * double(axisU.x) + double(camPos.y) * double(axisU.y) + double(camPos.z) * double(axisU.z);
			const double snappedCx = std::floor(camR / texelM) * texelM;
			const double snappedCy = std::floor(camU / texelM) * texelM;
			const double invExt = 1.0 / double(shadowExtentM);

			m_cloudShadowParams.active = true;
			m_cloudShadowParams.axisR = axisR;
			m_cloudShadowParams.axisU = axisU;
			m_cloudShadowParams.snappedCx = float(snappedCx);
			m_cloudShadowParams.snappedCy = float(snappedCy);
			m_cloudShadowParams.extentM = shadowExtentM;
			m_cloudShadowParams.strength = shadowStrength;
			m_cloudShadowParams.projU.set(
				float(double(axisR.x) * invExt),
				float(double(axisR.y) * invExt),
				float(double(axisR.z) * invExt),
				float(0.5 - snappedCx * invExt));
			m_cloudShadowParams.projV.set(
				float(double(axisU.x) * invExt),
				float(double(axisU.y) * invExt),
				float(double(axisU.z) * invExt),
				float(0.5 - snappedCy * invExt));

			outCloud.vCloudShadowU = m_cloudShadowParams.projU;
			outCloud.vCloudShadowV = m_cloudShadowParams.projV;
			outCloud.vCloudShadowAxisX.set(axisR.x, axisR.y, axisR.z, m_cloudShadowParams.snappedCx);
			outCloud.vCloudShadowAxisY.set(axisU.x, axisU.y, axisU.z, m_cloudShadowParams.snappedCy);
			outCloud.vCloudShadowParams.set(shadowExtentM, shadowStrength, 1.0f / float(kCloudShadowSz), 1.0f);
		}
		else
		{
			outCloud.vCloudShadowU.set(0.f, 0.f, 0.f, 0.f);
			outCloud.vCloudShadowV.set(0.f, 0.f, 0.f, 0.f);
			outCloud.vCloudShadowAxisX.set(1.f, 0.f, 0.f, 0.f);
			outCloud.vCloudShadowAxisY.set(0.f, 0.f, 1.f, 0.f);
			outCloud.vCloudShadowParams.set(shadowExtentM, 0.0f, 1.0f / float(kCloudShadowSz), 0.0f);
		}
	}

	// Publish read-only cloud params for Part D.2
	m_cloudParams.baseAltKm = baseAltKm;
	m_cloudParams.topAltKm = topAltKm;
	m_cloudParams.globalCoverage = globalCoverage;
	m_cloudParams.densityScale = densityScale;
	m_cloudParams.shapeScale = outCloud.vCloudShape.x;
	m_cloudParams.detailScale = outCloud.vCloudShape.y;
	m_cloudParams.detailAmount = outCloud.vCloudShape.z;
	m_cloudParams.cloudType = cloudType;
	m_cloudParams.windOffsetKm.set(float(m_windOffsetKmX), float(m_windOffsetKmZ));
	m_cloudParams.sunDirToward = sunDirToward;
	m_cloudParams.sunIlluminance = sunIllum;
	m_cloudParams.rainDensity = rainClamped;
	m_cloudParams.wfxBlend = m_wfxBlend;
}

void CR5PhysicalSky::DispatchCubeMipChain(
	ID3D12GraphicsCommandList* cmd,
	xrDX12::CDx12NativeTextureCube& cube,
	const xrDX12::NativePass::SCbvSlice& cbAtmo,
	SSkyCloudCB cloudCbCopy)
{
	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12Resource* res = cube.GetResource();
	const u32 mips = cube.GetMipLevels();
	if (!cmd || !res || mips <= 1u)
	{
		cube.TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);
		return;
	}

	ID3D12PipelineState* psoDown = GetComputePso(m_csDownsampleCubeMip.get());
	if (!psoDown || !cbAtmo.IsValid())
	{
		cube.TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);
		return;
	}

	cmd->SetPipelineState(psoDown);
	cmd->SetComputeRootConstantBufferView(1, cbAtmo.gpuAddr);

	// All subresources start in UNORDERED_ACCESS; transition mip m -> SRV before downsampling to mip m+1
	for (u32 m = 0u; m + 1u < mips; ++m)
	{
		for (u32 f = 0u; f < 6u; ++f)
		{
			const u32 sub = m + f * mips;
			dev.QueueTransition(cmd, res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSrvAll, false, false, sub);
		}
		dev.FlushBarriers(cmd);

		const u32 dstSize = std::max(cube.GetFaceSize() >> (m + 1u), 1u);
		cloudCbCopy.vCloudParams[2] = 0u;
		cloudCbCopy.vCloudParams[3] = dstSize;
		const auto cbCloud = xrDX12::NativePass::UploadCB(&cloudCbCopy, sizeof(cloudCbCopy));
		if (!cbCloud.IsValid())
		{
			for (u32 remM = m + 1u; remM < mips; ++remM)
			{
				for (u32 f = 0u; f < 6u; ++f)
					dev.QueueTransition(cmd, res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSrvAll, false, false, remM + f * mips);
			}
			dev.FlushBarriers(cmd);
			cube.SetTrackedState(kSrvAll);
			return;
		}
		cmd->SetComputeRootConstantBufferView(2, cbCloud.gpuAddr);

		u32 idx[16]{};
		idx[0] = cube.GetMipArraySrv(m).index;
		idx[1] = cube.GetMipArrayUav(m + 1u).index;
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(dstSize, 8u), DivUp(dstSize, 8u), 6u);
	}

	// Transition final 1x1 mip from UNORDERED_ACCESS -> kSrvAll so ALL subresources are uniformly in kSrvAll
	const u32 lastMip = mips - 1u;
	for (u32 f = 0u; f < 6u; ++f)
	{
		const u32 sub = lastMip + f * mips;
		dev.QueueTransition(cmd, res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSrvAll, false, false, sub);
	}
	dev.FlushBarriers(cmd);
	cube.SetTrackedState(kSrvAll);
}

void CR5PhysicalSky::BakeCubemaps(
	ID3D12GraphicsCommandList* cmd,
	const xrDX12::NativePass::SCbvSlice& cbAtmo,
	bool fullRebuild)
{
	auto& dev = xrDX12::CDx12Device::Instance();
	const u32 writeIdx = 1u - m_cubeReadIdx;
	auto& skyCube = m_bakedSkyCube[writeIdx];
	auto& irrCube = m_bakedEnvIrrCube[writeIdx];

	ID3D12PipelineState* psoSky = GetComputePso(m_csBakeSkyFace.get());
	ID3D12PipelineState* psoIrr = GetComputePso(m_csBakeIrrFace.get());
	if (!psoSky || !psoIrr || !skyCube.IsValid() || !irrCube.IsValid() || !cbAtmo.IsValid())
		return;

	const u32 startFace = fullRebuild ? 0u : m_nextBakeFace;
	const u32 facesPerFrame = fullRebuild ? 6u : static_cast<u32>(clampr(ps_r5_sky_bake_faces, 1, 6));
	const u32 endFace = std::min(startFace + facesPerFrame, 6u);
	const u32 faceCount = endFace - startFace;
	if (faceCount == 0u)
		return;

	// Ensure write-buffer cubes are uniformly in UNORDERED_ACCESS at the start of a bake cycle
	if (startFace == 0u || skyCube.GetState() != D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
		skyCube.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	if (startFace == 0u || irrCube.GetState() != D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
		irrCube.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	dev.FlushBarriers(cmd);

	const u32 smpClamp = xrDX12::NativePass::SmpLinearClamp().index;
	const u32 smpWrap = xrDX12::NativePass::SmpLinearWrap().index;

	// 1. Bake Sky Radiance Mip 0 for [startFace .. endFace)
	{
		SSkyCloudCB skyBakeCb = m_cloudCB;
		skyBakeCb.vCloudParams[2] = startFace;
		skyBakeCb.vCloudParams[3] = kSkyCubeSz;
		const auto cbCloud = xrDX12::NativePass::UploadCB(&skyBakeCb, sizeof(skyBakeCb));
		if (!cbCloud.IsValid())
			return;

		u32 idx[16]{};
		idx[0] = m_transmittanceLut.GetSrv().index;
		idx[1] = m_skyViewLut.GetSrv().index;
		idx[2] = m_weatherMap2D.GetSrv().index;
		idx[3] = skyCube.GetMipArrayUav(0u).index;
		idx[4] = smpClamp;
		idx[5] = smpWrap;

		cmd->SetPipelineState(psoSky);
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->SetComputeRootConstantBufferView(1, cbAtmo.gpuAddr);
		cmd->SetComputeRootConstantBufferView(2, cbCloud.gpuAddr);
		cmd->Dispatch(DivUp(kSkyCubeSz, 8u), DivUp(kSkyCubeSz, 8u), faceCount);
	}

	// 2. Bake Irradiance Cubemap Mip 0 for [startFace .. endFace)
	{
		SSkyCloudCB irrBakeCb = m_cloudCB;
		irrBakeCb.vCloudParams[2] = startFace;
		irrBakeCb.vCloudParams[3] = kIrrCubeSz;
		irrBakeCb.vCloudExtra[2] = kInvalidSrv;
		irrBakeCb.vCloudExtra[3] = kInvalidSrv;
		// For mode 1 legacy irradiance blend, look up env_s0/1 instead of sky_r_textures (strictly loaded TextureCube only)
		if (ps_r5_sky_wfx_mode == 1 && m_wfxBlend > 1e-4f && g_pGamePersistent &&
			g_pGamePersistent->Environment().CurrentEnv &&
			g_pGamePersistent->Environment().CurrentEnv->m_pDescriptorMixer)
		{
			auto& mixRen = *reinterpret_cast<dxEnvDescriptorMixerRender*>(&*g_pGamePersistent->Environment().CurrentEnv->m_pDescriptorMixer);
			const bool onRT = CRenderThread::IsOnRenderThread();
			const STextureList& envList = (onRT && mixRen.rt_snapshot_valid) ? mixRen.rt_sky_r_textures_env : mixRen.sky_r_textures_env;
			ResolveLegacyCubePair(envList, irrBakeCb.vCloudExtra[2], irrBakeCb.vCloudExtra[3]);
		}
		const auto cbCloud = xrDX12::NativePass::UploadCB(&irrBakeCb, sizeof(irrBakeCb));
		if (!cbCloud.IsValid())
			return;

		u32 idx[16]{};
		idx[0] = m_transmittanceLut.GetSrv().index;
		idx[1] = m_skyViewLut.GetSrv().index;
		idx[2] = m_weatherMap2D.GetSrv().index;
		idx[3] = irrCube.GetMipArrayUav(0u).index;
		idx[4] = smpClamp;
		idx[5] = smpWrap;

		cmd->SetPipelineState(psoIrr);
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->SetComputeRootConstantBufferView(1, cbAtmo.gpuAddr);
		cmd->SetComputeRootConstantBufferView(2, cbCloud.gpuAddr);
		cmd->Dispatch(DivUp(kIrrCubeSz, 8u), DivUp(kIrrCubeSz, 8u), faceCount);
	}

	dev.QueueUavBarrier(cmd, skyCube.GetResource());
	dev.QueueUavBarrier(cmd, irrCube.GetResource());
	dev.FlushBarriers(cmd);

	m_nextBakeFace = endFace;
	if (m_nextBakeFace >= 6u)
	{
		// All 6 faces complete: generate full mip chains, transition uniformly to kSrvAll, and atomically swap!
		DispatchCubeMipChain(cmd, skyCube, cbAtmo, m_cloudCB);
		DispatchCubeMipChain(cmd, irrCube, cbAtmo, m_cloudCB);
		m_cubeReadIdx = writeIdx;
		m_cubemapsReady = true;
		m_nextBakeFace = 0u;
		m_forceFullCubeBake = false;
		++m_cubeFlipCount;
	}
}

bool CR5PhysicalSky::UpdateAndDispatchPrePass(
	u32 mainRenderW,
	u32 mainRenderH,
	const Fmatrix& prevMainViewProj,
	bool hasPrevMainViewProj)
{
	m_prePassRanThisFrame = false;
	m_cloudShadowActiveThisFrame = false;

	if (!IsActive())
	{
		if (m_wasActiveLastFrame)
		{
			// Clean toggle off -> unbind baked handles and trigger immediate legacy env/sky resync
			UnbindBakedCubemapsFromUsers();
			m_cloudHistValid = false;
			m_forceFullCubeBake = true;
			m_nextBakeFace = 0u;
			m_wasActiveLastFrame = false;
			m_needsEnvResync = true;
		}
		return false;
	}

	if (!m_wasActiveLastFrame)
	{
		// Fresh toggle ON -> force full 6-face cubemap rebuild and invalidate cloud history
		m_forceFullCubeBake = true;
		m_cloudHistValid = false;
		m_nextBakeFace = 0u;
		m_wasActiveLastFrame = true;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd || !bindlessRS)
		return false;

	if (!EnsureShaders() || !EnsureStaticResources() || !EnsureMainCloudTargets(mainRenderW, mainRenderH))
		return false;

	const bool onRT = CRenderThread::IsOnRenderThread();
	const Fmatrix& mView = onRT ? Device.m_rt_view.mView : Device.mView;
	const Fmatrix& mInvView = onRT ? Device.m_rt_view.mInvView : Device.mInvView;
	const Fmatrix& mProj = onRT ? Device.m_rt_view.mProject : Device.mProject;
	const Fvector& camPos = onRT ? Device.m_rt_view.vCameraPosition : Device.vCameraPosition;

	++m_frameCounter;
	m_mainHasPrevViewProj = hasPrevMainViewProj;
	BuildAtmosphereAndCloudCB(mainRenderW, mainRenderH, mView, mInvView, mProj, prevMainViewProj, camPos, hasPrevMainViewProj, m_atmoCB, m_cloudCB);

	const auto cbAtmo = xrDX12::NativePass::UploadCB(&m_atmoCB, sizeof(m_atmoCB));
	const auto cbCloud = xrDX12::NativePass::UploadCB(&m_cloudCB, sizeof(m_cloudCB));
	if (!cbAtmo.IsValid() || !cbCloud.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(NATIVE_PHYSICAL_SKY_PREPASS);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetComputeRootSignature(bindlessRS);
	cmd->SetComputeRootConstantBufferView(1, cbAtmo.gpuAddr);
	cmd->SetComputeRootConstantBufferView(2, cbCloud.gpuAddr);

	const u32 smpClamp = xrDX12::NativePass::SmpLinearClamp().index;

	// 1. One-Time GPU Bake of 3D Cloud Shape (64^3) & Detail (32^3) Noise
	if (!m_noiseBaked)
	{
		m_shapeNoise3D.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_detailNoise3D.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		u32 idx[16]{};
		idx[0] = m_shapeNoise3D.GetUav().index;
		cmd->SetPipelineState(GetComputePso(m_csGenShapeNoise.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(kShapeNoise, 4u), DivUp(kShapeNoise, 4u), DivUp(kShapeNoise, 4u));

		idx[0] = m_detailNoise3D.GetUav().index;
		cmd->SetPipelineState(GetComputePso(m_csGenDetailNoise.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(kDetailNoise, 4u), DivUp(kDetailNoise, 4u), DivUp(kDetailNoise, 4u));

		m_shapeNoise3D.TransitionTo(cmd, kSrvAll);
		m_detailNoise3D.TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);
		m_noiseBaked = true;
	}

	// 2. Transmittance (256x64) & Multi-Scattering (32x32) LUTs (only on init or medium change)
	if (m_transDirty)
	{
		m_transmittanceLut.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		u32 idx[16]{};
		idx[0] = m_transmittanceLut.GetMipUav(0u).index;
		cmd->SetPipelineState(GetComputePso(m_csTransmittance.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(kTransW, 8u), DivUp(kTransH, 8u), 1u);

		m_transmittanceLut.TransitionTo(cmd, kSrvAll);
		m_multiScatterLut.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		idx[0] = m_transmittanceLut.GetSrv().index;
		idx[1] = m_multiScatterLut.GetMipUav(0u).index;
		idx[2] = smpClamp;
		cmd->SetPipelineState(GetComputePso(m_csMultiScatter.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(kMultiScatSz, 8u), DivUp(kMultiScatSz, 8u), 1u);

		m_multiScatterLut.TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);
		m_transDirty = false;
	}

	// 3. Per-Frame Sky-View LUT (192x108), Aerial Perspective 3D LUT (32^3), and 2D Weather Map (256^2)
	m_skyViewLut.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_aerialPerspLut.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_weatherMap2D.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	dev.FlushBarriers(cmd);

	{
		u32 idx[16]{};
		idx[0] = m_transmittanceLut.GetSrv().index;
		idx[1] = m_multiScatterLut.GetSrv().index;
		idx[2] = m_skyViewLut.GetMipUav(0u).index;
		idx[3] = smpClamp;
		cmd->SetPipelineState(GetComputePso(m_csSkyView.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(kSkyViewW, 8u), DivUp(kSkyViewH, 8u), 1u);
	}
	{
		u32 idx[16]{};
		idx[0] = m_transmittanceLut.GetSrv().index;
		idx[1] = m_multiScatterLut.GetSrv().index;
		idx[2] = m_aerialPerspLut.GetUav().index;
		idx[3] = smpClamp;
		cmd->SetPipelineState(GetComputePso(m_csAerialPersp.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(kAerialSz, 4u), DivUp(kAerialSz, 4u), DivUp(kAerialSz, 4u));
	}
	{
		u32 idx[16]{};
		idx[0] = m_weatherMap2D.GetMipUav(0u).index;
		cmd->SetPipelineState(GetComputePso(m_csWeatherMap.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(kWeatherSz, 8u), DivUp(kWeatherSz, 8u), 1u);
	}

	m_skyViewLut.TransitionTo(cmd, kSrvAll);
	m_aerialPerspLut.TransitionTo(cmd, kSrvAll);
	m_weatherMap2D.TransitionTo(cmd, kSrvAll);
	dev.FlushBarriers(cmd);

	// 3b. Wave 5.3b (Part D.2a): solstice World-Texel-Snapped Moving Cloud Shadow Map (512x512 R16F)
	// Runs right after CSCloudWeatherMap so DXR Sun Shadows, Raster Sun, DXR GI/SHaRC & Froxels read fresh transmittance!
	if (m_cloudShadowParams.active && m_cloudShadowTex.IsValid() && m_csCloudShadowMap)
	{
		if (ID3D12PipelineState* psoSh = GetComputePso(m_csCloudShadowMap.get()))
		{
			m_cloudShadowTex.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			dev.FlushBarriers(cmd);

			u32 shIdx[16]{};
			shIdx[0] = m_shapeNoise3D.GetSrv().index;
			shIdx[1] = m_detailNoise3D.GetSrv().index;
			shIdx[2] = m_weatherMap2D.GetSrv().index;
			shIdx[3] = m_cloudShadowTex.GetMipUav(0u).index;
			shIdx[4] = xrDX12::NativePass::SmpLinearWrap().index;

			cmd->SetPipelineState(psoSh);
			cmd->SetComputeRoot32BitConstants(0, 16, shIdx, 0);
			cmd->Dispatch(DivUp(kCloudShadowSz, 8u), DivUp(kCloudShadowSz, 8u), 1u);

			m_cloudShadowTex.TransitionTo(cmd, kSrvAll);
			dev.FlushBarriers(cmd);
			m_cloudShadowActiveThisFrame = true;
		}
	}

	// 4. Amortized Real-Time SkyLight Radiance & Irradiance Cubemap Bake
	BakeCubemaps(cmd, cbAtmo, m_forceFullCubeBake || !m_cubemapsReady);

	m_prePassRanThisFrame = true;
	++m_prePassCount;
	return true;
}

bool CR5PhysicalSky::RenderSkyAndClouds(
	xrDX12::CDx12RenderTarget* gen0Rt,
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* tonemapRt,
	xrDX12::CDx12RenderTarget* dsvRt,
	bool useSwapchainDsv,
	u32 width,
	u32 height,
	bool isSVP)
{
	if (!IsActive() || !m_prePassRanThisFrame || !gen0Rt || !posRt || !tonemapRt)
		return false;
	if (ps_ssfx_is_underground != 0)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd || !bindlessRS)
		return false;

	xrDX12::NativePass::SCbvSlice cbAtmo{};
	xrDX12::NativePass::SCbvSlice cbCloud{};

	if (isSVP)
	{
		if (!EnsureSvpCloudTargets(width, height))
			return false;
		const bool onRT = CRenderThread::IsOnRenderThread();
		const auto& svpMat = onRT ? Device.m_rt_view.matrices[1] : Device.matrices[1];
		Fmatrix mInvView;
		mInvView.invert(svpMat.mView);
		const Fvector svpCamPos = mInvView.c;

		Fmatrix mVP;
		mVP.mul(svpMat.mProject, svpMat.mView);
		Fmatrix mInvVP = Fidentity;
		D3DXMatrixInverse(reinterpret_cast<D3DXMATRIX*>(&mInvVP), nullptr, reinterpret_cast<const D3DXMATRIX*>(&mVP));

		// Local stack copies for SVP — NEVER mutate Main view's m_atmoCB / m_cloudCB!
		SSkyAtmosphereCB svpAtmoCB = m_atmoCB;
		SSkyCloudCB svpCloudCB = m_cloudCB;

		svpAtmoCB.mViewProj = mVP;
		svpAtmoCB.mInvViewProj = mInvVP;
		svpAtmoCB.mPrevViewProj = mVP;
		svpAtmoCB.mInvView = mInvView;
		const float svpCamAltKm = std::max(svpCamPos.y * 0.001f + 0.08f, 0.011f);
		svpAtmoCB.vCamPosKm.set(svpCamPos.x, svpCamPos.y, svpCamPos.z, svpCamAltKm);
		svpAtmoCB.vScreenParams.set(float(width), float(height), 1.0f / float(std::max(width, 1u)), 1.0f / float(std::max(height, 1u)));
		svpAtmoCB.vFlags[2] = 1u;

		svpCloudCB.vCloudDims.set(float(m_svpCloudW * 4u), float(m_svpCloudH * 4u), float(m_svpCloudW), float(m_svpCloudH));
		svpCloudCB.vCloudLighting.w = 0.0f;

		cbAtmo = xrDX12::NativePass::UploadCB(&svpAtmoCB, sizeof(svpAtmoCB));
		cbCloud = xrDX12::NativePass::UploadCB(&svpCloudCB, sizeof(svpCloudCB));
	}
	else
	{
		if (!EnsureMainCloudTargets(width, height))
			return false;
		// Update screen/cloud dimensions in case render target differs slightly from pre-pass
		m_atmoCB.vScreenParams.set(float(width), float(height), 1.0f / float(std::max(width, 1u)), 1.0f / float(std::max(height, 1u)));
		m_atmoCB.vFlags[2] = 0u;
		m_cloudCB.vCloudDims.set(float(m_cloudW), float(m_cloudH), float(m_traceW), float(m_traceH));
		m_cloudCB.vCloudLighting.w = (m_cloudHistValid && m_mainHasPrevViewProj) ? 1.0f : 0.0f;

		cbAtmo = xrDX12::NativePass::UploadCB(&m_atmoCB, sizeof(m_atmoCB));
		cbCloud = xrDX12::NativePass::UploadCB(&m_cloudCB, sizeof(m_cloudCB));
	}

	if (!cbAtmo.IsValid() || !cbCloud.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(NATIVE_PHYSICAL_SKY_COMPOSITE);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetComputeRootSignature(bindlessRS);
	cmd->SetComputeRootConstantBufferView(1, cbAtmo.gpuAddr);
	cmd->SetComputeRootConstantBufferView(2, cbCloud.gpuAddr);

	const u32 smpClamp = xrDX12::NativePass::SmpLinearClamp().index;
	const u32 smpWrap = xrDX12::NativePass::SmpLinearWrap().index;

	u32 activeCloudSrvIdx = kInvalidSrv;

	if (isSVP)
	{
		// Lightweight non-temporal quarter-res cloud trace for SVP (never touches Main cloud history!)
		m_svpCloudCol.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_svpCloudDep.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		u32 idx[16]{};
		idx[0] = m_transmittanceLut.GetSrv().index;
		idx[1] = m_skyViewLut.GetSrv().index;
		idx[2] = m_shapeNoise3D.GetSrv().index;
		idx[3] = m_detailNoise3D.GetSrv().index;
		idx[4] = m_weatherMap2D.GetSrv().index;
		idx[5] = m_svpCloudCol.GetMipUav(0u).index;
		idx[6] = m_svpCloudDep.GetMipUav(0u).index;
		idx[7] = smpClamp;
		idx[8] = smpWrap;

		cmd->SetPipelineState(GetComputePso(m_csCloudTrace.get()));
		cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
		cmd->Dispatch(DivUp(m_svpCloudW, 8u), DivUp(m_svpCloudH, 8u), 1u);

		m_svpCloudCol.TransitionTo(cmd, kSrvAll);
		m_svpCloudDep.TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);
		activeCloudSrvIdx = m_svpCloudCol.GetSrv().index;
	}
	else
	{
		// 1. Main view 1/16 Bayer quarter-rate cloud raymarch
		m_cloudTraceCol.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_cloudTraceDep.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		{
			u32 idx[16]{};
			idx[0] = m_transmittanceLut.GetSrv().index;
			idx[1] = m_skyViewLut.GetSrv().index;
			idx[2] = m_shapeNoise3D.GetSrv().index;
			idx[3] = m_detailNoise3D.GetSrv().index;
			idx[4] = m_weatherMap2D.GetSrv().index;
			idx[5] = m_cloudTraceCol.GetMipUav(0u).index;
			idx[6] = m_cloudTraceDep.GetMipUav(0u).index;
			idx[7] = smpClamp;
			idx[8] = smpWrap;

			cmd->SetPipelineState(GetComputePso(m_csCloudTrace.get()));
			cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
			cmd->Dispatch(DivUp(m_traceW, 8u), DivUp(m_traceH, 8u), 1u);
		}

		// 2. Wind-compensated temporal reprojection + 3x3 neighborhood clamp
		const u32 prevIdx = m_cloudHistIdx;
		const u32 currIdx = 1u - prevIdx;
		m_cloudTraceCol.TransitionTo(cmd, kSrvAll);
		m_cloudTraceDep.TransitionTo(cmd, kSrvAll);
		m_cloudHistCol[prevIdx].TransitionTo(cmd, kSrvAll);
		m_cloudHistDep[prevIdx].TransitionTo(cmd, kSrvAll);
		m_cloudHistCol[currIdx].TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_cloudHistDep[currIdx].TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		{
			u32 idx[16]{};
			idx[0] = m_cloudTraceCol.GetSrv().index;
			idx[1] = m_cloudTraceDep.GetSrv().index;
			idx[2] = m_cloudHistCol[prevIdx].GetSrv().index;
			idx[3] = m_cloudHistDep[prevIdx].GetSrv().index;
			idx[4] = m_cloudHistCol[currIdx].GetMipUav(0u).index;
			idx[5] = m_cloudHistDep[currIdx].GetMipUav(0u).index;
			idx[6] = smpClamp;

			cmd->SetPipelineState(GetComputePso(m_csCloudResolve.get()));
			cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
			cmd->Dispatch(DivUp(m_cloudW, 8u), DivUp(m_cloudH, 8u), 1u);
		}

		m_cloudHistCol[currIdx].TransitionTo(cmd, kSrvAll);
		m_cloudHistDep[currIdx].TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);

		m_cloudHistIdx = currIdx;
		m_cloudHistValid = true;
		activeCloudSrvIdx = m_cloudHistCol[currIdx].GetSrv().index;
	}

	// 3. Fullscreen Composite PS onto rt_Generic_0 (with Hardware Early-Z sky rejection)
	const bool alphaBlend = ShouldBlendLegacyWfxSkybox();
	const DXGI_FORMAT rtvFmt = gen0Rt->GetFormat();
	DXGI_FORMAT dsvFmt = DXGI_FORMAT_UNKNOWN;
	D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle{};
	bool hasDsv = false;

	if (dsvRt && dsvRt->IsValid())
	{
		dsvRt->TransitionTo(cmd, xrDX12::EResourceState::DepthWrite);
		dsvHandle = dsvRt->GetDsvHandle();
		dsvFmt = dsvRt->GetFormat();
		hasDsv = true;
	}
	else if (useSwapchainDsv && dev.GetMainDepthResource())
	{
		dsvHandle = dev.GetMainDepthDsv();
		dsvFmt = dev.GetDepthFormat();
		hasDsv = true;
	}

	ID3D12PipelineState* psoComp = GetCompositePso(rtvFmt, hasDsv ? dsvFmt : DXGI_FORMAT_UNKNOWN, alphaBlend);
	if (!psoComp)
		return false;

	gen0Rt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	tonemapRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	dev.FlushBarriers(cmd);

	D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = gen0Rt->GetRtvHandle();
	cmd->OMSetRenderTargets(1, &rtvHandle, FALSE, hasDsv ? &dsvHandle : nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(psoComp);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

	u32 compIdx[16]{};
	compIdx[0] = m_transmittanceLut.GetSrv().index;
	compIdx[1] = m_skyViewLut.GetSrv().index;
	compIdx[2] = activeCloudSrvIdx;
	compIdx[3] = posRt->GetSrvIndex().index;
	compIdx[4] = tonemapRt->GetSrvIndex().index;
	compIdx[5] = smpClamp;

	cmd->SetGraphicsRoot32BitConstants(0, 16, compIdx, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbAtmo.gpuAddr);
	cmd->SetGraphicsRootConstantBufferView(2, cbCloud.gpuAddr);
	cmd->DrawInstanced(3, 1, 0, 0);

	return true;
}

bool CR5PhysicalSky::ApplyCloudShadowsToAccumulator(
	xrDX12::CDx12RenderTarget* accumRt,
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* mvRt,
	u32 width,
	u32 height,
	bool isSVP)
{
	if (!HasCloudShadowsThisFrame() || !accumRt || !accumRt->IsValid() || !accumRt->GetUavIndex().IsValid() ||
		!posRt || !posRt->IsValid() || !m_csApplyCloudShadows || width == 0u || height == 0u)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* psoApply = GetComputePso(m_csApplyCloudShadows.get());
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd || !bindlessRS || !psoApply)
		return false;

	// Build local CB copies (SVP uses its own camera matrices without mutating Main m_atmoCB!)
	SSkyAtmosphereCB applyAtmo = m_atmoCB;
	if (isSVP)
	{
		const bool onRT = CRenderThread::IsOnRenderThread();
		const auto& svpMat = onRT ? Device.m_rt_view.matrices[1] : Device.matrices[1];
		Fmatrix mInvView;
		mInvView.invert(svpMat.mView);
		const Fvector svpCamPos = mInvView.c;

		Fmatrix mVP;
		mVP.mul(svpMat.mProject, svpMat.mView);
		Fmatrix mInvVP = Fidentity;
		D3DXMatrixInverse(reinterpret_cast<D3DXMATRIX*>(&mInvVP), nullptr, reinterpret_cast<const D3DXMATRIX*>(&mVP));

		applyAtmo.mViewProj = mVP;
		applyAtmo.mInvViewProj = mInvVP;
		applyAtmo.mInvView = mInvView;
		applyAtmo.vCamPosKm.set(svpCamPos.x, svpCamPos.y, svpCamPos.z, std::max(svpCamPos.y * 0.001f + 0.08f, 0.011f));
		applyAtmo.vFlags[2] = 1u;
	}
	applyAtmo.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));

	const auto cbAtmo = xrDX12::NativePass::UploadCB(&applyAtmo, sizeof(applyAtmo));
	const auto cbCloud = xrDX12::NativePass::UploadCB(&m_cloudCB, sizeof(m_cloudCB));
	if (!cbAtmo.IsValid() || !cbCloud.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(NATIVE_CLOUD_SHADOW_ACCUM_APPLY);

	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
	if (mvRt && mvRt->IsValid())
		mvRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
	m_cloudShadowTex.TransitionTo(cmd, kSrvAll);
	accumRt->TransitionTo(cmd, xrDX12::EResourceState::UnorderedAccess);
	dev.FlushBarriers(cmd);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetComputeRootSignature(bindlessRS);
	cmd->SetPipelineState(psoApply);

	u32 idx[16]{};
	idx[0] = posRt->GetSrvIndex().index;
	idx[1] = m_cloudShadowTex.GetSrv().index;
	idx[2] = (mvRt && mvRt->IsValid()) ? mvRt->GetSrvIndex().index : kInvalidSrv;
	idx[3] = accumRt->GetUavIndex().index;
	idx[4] = xrDX12::NativePass::SmpLinearClamp().index;

	cmd->SetComputeRoot32BitConstants(0, 16, idx, 0);
	cmd->SetComputeRootConstantBufferView(1, cbAtmo.gpuAddr);
	cmd->SetComputeRootConstantBufferView(2, cbCloud.gpuAddr);
	cmd->Dispatch(DivUp(width, 8u), DivUp(height, 8u), 1u);

	accumRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);
	return true;
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetCloudShadowSrv() const
{
	return HasCloudShadowsThisFrame()
		? xrDX12::NativePass::SSrvBind::FromTex2DConst(m_cloudShadowTex)
		: xrDX12::NativePass::SSrvBind::Null();
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetTransmittanceSrv() const
{
	return xrDX12::NativePass::SSrvBind::FromTex2DConst(m_transmittanceLut);
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetMultiScatterSrv() const
{
	return xrDX12::NativePass::SSrvBind::FromTex2DConst(m_multiScatterLut);
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetSkyViewSrv() const
{
	return xrDX12::NativePass::SSrvBind::FromTex2DConst(m_skyViewLut);
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetAerialPerspectiveSrv() const
{
	return xrDX12::NativePass::SSrvBind::FromTex3DConst(m_aerialPerspLut);
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetCloudShapeNoiseSrv() const
{
	return xrDX12::NativePass::SSrvBind::FromTex3DConst(m_shapeNoise3D);
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetCloudDetailNoiseSrv() const
{
	return xrDX12::NativePass::SSrvBind::FromTex3DConst(m_detailNoise3D);
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetCloudWeatherSrv() const
{
	return xrDX12::NativePass::SSrvBind::FromTex2DConst(m_weatherMap2D);
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetSkyCubemapSrv() const
{
	return m_cubemapsReady ? xrDX12::NativePass::SSrvBind::FromTexCubeConst(m_bakedSkyCube[m_cubeReadIdx]) : xrDX12::NativePass::SSrvBind::Null();
}

xrDX12::NativePass::SSrvBind CR5PhysicalSky::GetIrradianceCubemapSrv() const
{
	return m_cubemapsReady ? xrDX12::NativePass::SSrvBind::FromTexCubeConst(m_bakedEnvIrrCube[m_cubeReadIdx]) : xrDX12::NativePass::SSrvBind::Null();
}

void CR5PhysicalSky::GetTelemetry(
	bool& outActive,
	bool& outShadersReady,
	bool& outCubesReady,
	u32& outCloudW,
	u32& outCloudH,
	float& outCoverage,
	float& outWfxBlend,
	u32& outCubeFlips,
	u32& outPrePasses) const
{
	outActive = IsActive();
	outShadersReady = m_shadersReady.load(std::memory_order_acquire);
	outCubesReady = m_cubemapsReady;
	outCloudW = m_cloudW;
	outCloudH = m_cloudH;
	outCoverage = m_cloudParams.globalCoverage;
	outWfxBlend = m_wfxBlend;
	outCubeFlips = m_cubeFlipCount;
	outPrePasses = m_prePassCount;
}

#endif // defined(USE_DX12)
