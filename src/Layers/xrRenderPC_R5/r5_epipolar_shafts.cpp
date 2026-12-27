#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_epipolar_shafts.h"
#include "r5_physical_sky.h"
#include "r5_console.h"
#include "r5.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../../xrEngine/IGame_Persistent.h"
#include "../../xrEngine/Environment.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

extern int   ps_r4_native_graphics;
extern int   ps_ssfx_is_underground;
extern float ps_r4_volumetric_range;
extern float ps_r4_volumetric_density;
extern float ps_r4_volumetric_anisotropy;

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	constexpr D3D12_RESOURCE_STATES kSrvCs = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr D3D12_RESOURCE_STATES kUav   = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	constexpr u32 kInvalidSrv = 0xFFFFFFFFu;

	inline u32 DivUp(u32 a, u32 b)
	{
		return (a + b - 1u) / b;
	}

	inline float SmoothStepF(float e0, float e1, float x)
	{
		const float d = e1 - e0;
		if (std::fabs(d) < 1e-6f)
			return (x >= e1) ? 1.0f : 0.0f;
		const float t = clampr((x - e0) / d, 0.0f, 1.0f);
		return t * t * (3.0f - 2.0f * t);
	}

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileEpipolarDxil(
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
			"native_epipolar_shafts.hlsl", entryPoint, profile, macros, enable16Bit, dxil, "DX12 EpipolarShafts") || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string("native_epipolar_shafts.hlsl:") + entryPoint;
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

CR5EpipolarShafts& CR5EpipolarShafts::Instance()
{
	static CR5EpipolarShafts s_instance;
	return s_instance;
}

bool CR5EpipolarShafts::IsEnabled() const
{
	if (!ps_r4_native_graphics || ps_r5_sunshafts_mode != 3)
		return false;
	if (ps_ssfx_is_underground != 0)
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

bool CR5EpipolarShafts::WillNeedFarSunCascade() const
{
	return IsEnabled();
}

void CR5EpipolarShafts::ReleaseResources()
{
	m_sliceEndpointsBuf.Destroy();
	m_sliceShadowSegBuf.Destroy();
	m_epipolarCoordsDepth.Destroy();
	m_interpSourcesTex.Destroy();
	m_minMaxTreeTex.Destroy();
	m_epipolarInScatter.Destroy();
	m_currentQuality = -1;
	m_numSlices = 0u;
	m_numSamples = 0u;
	m_maxTreeLevel = 0u;
	m_frameActive = false;
	m_dispatchedThisFrame = false;
}

void CR5EpipolarShafts::OnLevelUnload()
{
	m_frameActive = false;
	m_dispatchedThisFrame = false;
	m_epipolarWeight = 0.0f;
	m_froxelSunScatterScale = 1.0f;
}

void CR5EpipolarShafts::OnDeviceReset()
{
	ReleaseResources();
	m_epipolarWeight = 0.0f;
	m_froxelSunScatterScale = 1.0f;
}

void CR5EpipolarShafts::Destroy()
{
	ReleaseResources();
	m_csSliceEndpoints.reset();
	m_csCoordsDepth.reset();
	m_csRefineSamples.reset();
	m_csBuildMinMax.reset();
	m_csRaymarch.reset();
	m_csInterpolate.reset();
	m_vsComposite.reset();
	m_psComposite.reset();
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
	m_epipolarWeight = 0.0f;
	m_froxelSunScatterScale = 1.0f;
}

bool CR5EpipolarShafts::EnsureShaders()
{
	if (m_shadersReady.load(std::memory_order_acquire))
		return true;
	if (m_shadersAttempted)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!dev.IsCreated() || !bindlessRS || !xrShaderCompiler::IsDxcAvailable())
		return false;

	m_shadersAttempted = true;

	const bool enable16Bit = dev.GetCaps().supportsNative16BitOps;
	m_csSliceEndpoints = CompileEpipolarDxil("CSComputeSliceEndpoints",  "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csCoordsDepth    = CompileEpipolarDxil("CSGenerateCoordsAndDepth", "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csRefineSamples  = CompileEpipolarDxil("CSRefineSampleLocations",  "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csBuildMinMax    = CompileEpipolarDxil("CSBuildMinMaxShadowMap",   "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csRaymarch       = CompileEpipolarDxil("CSRaymarchEpipolar",       "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_csInterpolate    = CompileEpipolarDxil("CSInterpolateEpipolar",    "cs_6_6", xrDX12::EShaderStage::Compute, enable16Bit);
	m_vsComposite      = CompileEpipolarDxil("VSEpipolarComposite",      "vs_6_6", xrDX12::EShaderStage::Vertex,  enable16Bit);
	m_psComposite      = CompileEpipolarDxil("PSEpipolarComposite",      "ps_6_6", xrDX12::EShaderStage::Pixel,   enable16Bit);

	if (!m_csSliceEndpoints || !m_csCoordsDepth || !m_csRefineSamples ||
		!m_csBuildMinMax || !m_csRaymarch || !m_csInterpolate ||
		!m_vsComposite || !m_psComposite)
	{
		Msg("! [DX12 EpipolarShafts] SM 6.6 DXIL shader compilation failed — falling back to Froxel sunshafts.");
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	const xrDX12::CDx12ShaderModule* csList[6] = {
		m_csSliceEndpoints.get(), m_csCoordsDepth.get(), m_csRefineSamples.get(),
		m_csBuildMinMax.get(), m_csRaymarch.get(), m_csInterpolate.get()
	};
	for (const xrDX12::CDx12ShaderModule* cs : csList)
	{
		if (!GetComputePso(cs))
		{
			Msg("! [DX12 EpipolarShafts] Compute PSO creation failed for %s.", cs->GetName().c_str());
			m_shaderFailed.store(true, std::memory_order_release);
			return false;
		}
	}

	m_shaderFailed.store(false, std::memory_order_release);
	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 EpipolarShafts] SM 6.6 Epipolar Volumetric God Rays initialized.");
	return true;
}

bool CR5EpipolarShafts::EnsureResources(int quality)
{
	quality = clampr(quality, 0, 2);
	if (m_currentQuality == quality && m_numSlices > 0u &&
		m_sliceEndpointsBuf.IsValid() && m_sliceShadowSegBuf.IsValid() &&
		m_epipolarCoordsDepth.IsValid() && m_interpSourcesTex.IsValid() &&
		m_minMaxTreeTex.IsValid() && m_epipolarInScatter.IsValid())
	{
		return true;
	}

	ReleaseResources();

	// Quality tiers: (slices, samples, maxTreeLevel = log2(samples))
	static constexpr u32 kTiers[3][3] = {
		{ 256u, 256u, 8u }, // Q0 Low    (~2.1 MB)
		{ 256u, 512u, 9u }, // Q1 Medium (~4.2 MB, default)
		{ 512u, 512u, 9u }, // Q2 High   (~8.3 MB)
	};

	const u32 numSlices  = kTiers[quality][0];
	const u32 numSamples = kTiers[quality][1];
	const u32 maxLevel   = kTiers[quality][2];

	const bool ok =
		m_sliceEndpointsBuf.CreateStructured("R5_Epi_SliceEndpoints", numSlices, sizeof(Fvector4), true) &&
		m_sliceShadowSegBuf.CreateStructured("R5_Epi_SliceShadowSeg", numSlices, sizeof(Fvector4), true) &&
		m_epipolarCoordsDepth.Create("R5_Epi_CoordsDepth", numSamples, numSlices, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false) &&
		m_interpSourcesTex.Create("R5_Epi_InterpSources", numSamples, numSlices, DXGI_FORMAT_R16G16_UINT, 1, true, false, false) &&
		m_minMaxTreeTex.Create("R5_Epi_MinMaxTree", numSamples * 2u, numSlices, DXGI_FORMAT_R32G32_FLOAT, 1, true, false, false) &&
		m_epipolarInScatter.Create("R5_Epi_InScatter", numSamples, numSlices, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true, false, false);

	if (!ok)
	{
		ReleaseResources();
		return false;
	}

	m_currentQuality = quality;
	m_numSlices = numSlices;
	m_numSamples = numSamples;
	m_maxTreeLevel = maxLevel;
	Msg("* [DX12 EpipolarShafts] Allocated epipolar buffers: %u slices x %u samples (quality=%d).",
		numSlices, numSamples, quality);
	return true;
}

ID3D12PipelineState* CR5EpipolarShafts::GetComputePso(const xrDX12::CDx12ShaderModule* cs) const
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

ID3D12PipelineState* CR5EpipolarShafts::GetCompositePso(DXGI_FORMAT rtvFmt) const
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
	desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = FALSE;

	desc.DepthStencilState.DepthEnable = FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = FALSE;
	auto& rt0 = desc.BlendState.RenderTarget[0];
	rt0.BlendEnable = TRUE;
	rt0.LogicOpEnable = FALSE;
	rt0.SrcBlend = D3D12_BLEND_ONE;
	rt0.DestBlend = D3D12_BLEND_ONE;
	rt0.BlendOp = D3D12_BLEND_OP_ADD;
	rt0.SrcBlendAlpha = D3D12_BLEND_ZERO;
	rt0.DestBlendAlpha = D3D12_BLEND_ONE;
	rt0.BlendOpAlpha = D3D12_BLEND_OP_ADD;
	rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;
	std::fill_n(desc.BlendState.RenderTarget + 1, 7, rt0);

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsComposite->GetHash();
	key.psHash = m_psComposite->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash = uint64_t(rtvFmt) ^ 0x4550494144444954ull; // "EPIADDIT"

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

void CR5EpipolarShafts::BeginFrame(const SR5ViewContext& vc, bool sunEnabled)
{
	m_frameActive = false;
	m_dispatchedThisFrame = false;
	m_epipolarWeight = 0.0f;
	m_froxelSunScatterScale = 1.0f;

	if (vc.isSVP || vc.isUnderground || !sunEnabled || !IsEnabled())
		return;
	if (ps_r5_sunshafts_intensity <= 0.001f || ps_r5_sunshafts_density <= 0.001f)
		return;

	// Pull un-hijacked base_sun_dir & base_sun_color from Device.m_rt_env so lightning bolts
	// never yank the epipole across the screen!
	Fvector sunDirTravel = vc.vSunDir;
	Fvector sunCol = vc.vSunColor;
	float fogDens = 0.2f;
	float fogFar = _max(vc.fFogFar, 50.0f);
	float rainDens = vc.fRainDensity;
	Fvector fogCol = vc.vFogColor;

	if (Device.m_rt_env.valid)
	{
		const auto& snap = Device.m_rt_env;
		sunDirTravel = snap.base_sun_dir;
		sunCol = snap.base_sun_color;
		fogDens = snap.fog_density;
		fogFar = _max(snap.fog_far, 50.0f);
		rainDens = snap.rain_density;
		fogCol = snap.base_fog_color;
	}
	else if (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
	{
		const CEnvDescriptorMixer& desc = *g_pGamePersistent->Environment().CurrentEnv;
		fogDens = desc.fog_density;
		fogFar = _max(desc.fog_far, 50.0f);
		rainDens = desc.rain_density;
	}

	// Invert travel direction (sun -> scene) to direction TOWARD sun (y > 0 above horizon)
	Fvector sunDirToward{ -sunDirTravel.x, -sunDirTravel.y, -sunDirTravel.z };
	if (sunDirToward.square_magnitude() < 1e-6f)
		return;
	sunDirToward.normalize();

	// Horizon & luminance gate (zero work when sun/moon is below horizon or extinguished)
	const float horizonFade = SmoothStepF(0.01f, 0.09f, sunDirToward.y);
	const float sunLum = sunCol.x * 0.2126f + sunCol.y * 0.7152f + sunCol.z * 0.0722f;
	if (horizonFade <= 0.001f || sunLum <= 0.003f)
		return;

	// Soft-compress ultra-bright sun colors (matches froxel_light.cs energy calibration)
	if (sunLum > 1.6f)
	{
		const float excess = sunLum - 1.6f;
		const float compLum = 1.6f + excess / (1.0f + excess * 0.65f);
		sunCol.mul(compLum / sunLum);
	}

	// Part D.2 fix #4: looking-along-light singularity (|dot(camDir, sunDir)| in [0.985..0.998])
	// Smoothly crossfade epipolar -> froxel sun scattering near exact collinearity!
	Fvector camFwd = vc.vCameraDir;
	camFwd.normalize_safe();
	const float absDot = std::fabs(camFwd.dotproduct(sunDirToward));
	const float singularityFade = 1.0f - SmoothStepF(0.985f, 0.998f, absDot);
	const float epipolarWeight = horizonFade * singularityFade;
	if (epipolarWeight <= 0.001f)
		return;

	// Lazy shader & resource allocation (only after passing all active/sun/horizon gates!)
	if (!EnsureShaders() || !EnsureResources(ps_r5_sunshafts_quality))
		return;

	// Project distant sun point into clip space to determine finite epipole vs parallel ray mode
	const double farScale = 10000.0;
	const double sx = double(vc.vCameraPos.x) + double(sunDirToward.x) * farScale;
	const double sy = double(vc.vCameraPos.y) + double(sunDirToward.y) * farScale;
	const double sz = double(vc.vCameraPos.z) + double(sunDirToward.z) * farScale;
	const Fmatrix& vp = vc.mViewProj;
	const double cx = sx * vp._11 + sy * vp._21 + sz * vp._31 + vp._41;
	const double cy = sx * vp._12 + sy * vp._22 + sz * vp._32 + vp._42;
	const double cw = sx * vp._14 + sy * vp._24 + sz * vp._34 + vp._44;

	float epiX = 0.0f, epiY = 0.0f, isParallel = 0.0f;
	if (std::fabs(cw) > 1e-3)
	{
		const double nx = cx / cw;
		const double ny = cy / cw;
		if (std::max(std::fabs(nx), std::fabs(ny)) < 500.0)
		{
			epiX = float(nx);
			epiY = float(ny);
			isParallel = 0.0f;
		}
		else
		{
			// Transition seamlessly to parallel epipolar rays along direction away from sun
			const double sgn = (cw >= 0.0) ? -1.0 : 1.0;
			const double dx = nx * sgn;
			const double dy = ny * sgn;
			const double invLen = 1.0 / std::max(std::sqrt(dx * dx + dy * dy), 1e-8);
			epiX = float(dx * invLen);
			epiY = float(dy * invLen);
			isParallel = 1.0f;
		}
	}
	else
	{
		// Exact 90-deg perpendicular plane (cw ~ 0): parallel screen rays away from projected sun vector
		const double dx = -cx;
		const double dy = -cy;
		const double invLen = 1.0 / std::max(std::sqrt(dx * dx + dy * dy), 1e-8);
		epiX = float(dx * invLen);
		epiY = float(dy * invLen);
		isParallel = 1.0f;
	}

	const float maxRayDist = clampr(ps_r4_volumetric_range, 40.0f, 250.0f);
	const float weatherFogRate = clampr(fogDens / fogFar, 0.0f, 0.015f);
	const float rainClamped = clampr(rainDens, 0.0f, 1.0f);
	const float volDensScale = clampr(ps_r4_volumetric_density, 0.1f, 4.0f) * clampr(ps_r5_sunshafts_density, 0.0f, 3.0f);
	const float ssfxVolMult = (ps_ssfx_volumetric.x > 0.01f) ? clampr(ps_ssfx_volumetric.x, 0.35f, 2.5f) : 1.0f;
	const float baseExt = (0.00028f + weatherFogRate * 0.38f + rainClamped * 0.0018f) * volDensScale;
	const float skyScale = clampr(0.22f + weatherFogRate * 16.0f + rainClamped * 0.15f, 0.22f, 0.55f);

	Fvector scatTint{
		0.88f + (clampr(fogCol.x * 1.15f + 0.15f, 0.0f, 1.0f) - 0.88f) * 0.35f,
		0.90f + (clampr(fogCol.y * 1.15f + 0.15f, 0.0f, 1.0f) - 0.90f) * 0.35f,
		0.92f + (clampr(fogCol.z * 1.15f + 0.15f, 0.0f, 1.0f) - 0.92f) * 0.35f
	};

	const float anisotropy = clampr(ps_r4_volumetric_anisotropy, 0.25f, 0.90f);
	const float intensity = clampr(ps_r5_sunshafts_intensity, 0.0f, 3.0f) * (0.65f + 0.35f * ssfxVolMult);
	const int q = clampr(ps_r5_sunshafts_quality, 0, 2);
	const float maxSteps = (q == 0) ? 96.0f : ((q == 1) ? 128.0f : 160.0f);
	const float initStep = 16.0f;

	m_cb.mViewProj = vc.mViewProj;
	m_cb.mInvViewProj = vc.mInvViewProj;
	m_cb.mWorldToSunShadow = Fidentity;

	m_cb.vCameraPos.set(vc.vCameraPos.x, vc.vCameraPos.y, vc.vCameraPos.z, _max(vc.zNear, 0.65f));
	m_cb.vCameraDir.set(camFwd.x, camFwd.y, camFwd.z, maxRayDist);
	m_cb.vSunDirToward.set(sunDirToward.x, sunDirToward.y, sunDirToward.z, sunDirToward.y);
	m_cb.vSunColor.set(sunCol.x, sunCol.y, sunCol.z, anisotropy);

	m_cb.vSunScreenNdc.set(epiX, epiY, isParallel, epipolarWeight);
	m_cb.vDensityParams.set(baseExt, 0.045f, intensity, skyScale);
	m_cb.vFogTintParams.set(scatTint.x, scatTint.y, scatTint.z, 0.03f);
	m_cb.vShadowParams.set(1.0f / 2048.0f, 0.0008f, maxSteps, initStep);

	m_cb.vScreenParams.set(float(vc.width), float(vc.height),
		vc.width ? 1.0f / float(vc.width) : 0.0f,
		vc.height ? 1.0f / float(vc.height) : 0.0f);
	m_cb.vCloudShadowU.set(0.0f, 0.0f, 0.0f, 0.0f);
	m_cb.vCloudShadowV.set(0.0f, 0.0f, 0.0f, 0.0f);

	const float camAltKm = std::max(vc.vCameraPos.y * 0.001f + 0.08f, 0.011f);
	m_cb.vSkyTransParams.set(camAltKm, 0.0f, 0.0f, float(m_frameCounter & 63u));
	m_cb.vDims[0] = m_numSlices;
	m_cb.vDims[1] = m_numSamples;
	m_cb.vDims[2] = m_maxTreeLevel;
	m_cb.vDims[3] = 0u;

	m_epipolarWeight = epipolarWeight;
	// Modulate Froxel direct sun in-scattering inversely with epipolarWeight so there is ZERO double-scattering!
	m_froxelSunScatterScale = clampr(1.0f - epipolarWeight, 0.0f, 1.0f);
	m_frameActive = true;
	++m_frameCounter;
}

bool CR5EpipolarShafts::DispatchTrace(
	xrDX12::CDx12RenderTarget* farSmapRt,
	const Fmatrix& farCascadeXform,
	float smapSize,
	float depthBias,
	xrDX12::CDx12RenderTarget* posRt,
	u32 renderW,
	u32 renderH)
{
	if (!m_frameActive || !farSmapRt || !farSmapRt->IsValid() || !posRt || !posRt->IsValid() ||
		renderW == 0u || renderH == 0u)
	{
		return false;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd || !bindlessRS)
		return false;

	ID3D12PipelineState* psoEndpoints = GetComputePso(m_csSliceEndpoints.get());
	ID3D12PipelineState* psoCoords    = GetComputePso(m_csCoordsDepth.get());
	ID3D12PipelineState* psoRefine    = GetComputePso(m_csRefineSamples.get());
	ID3D12PipelineState* psoMinMax    = GetComputePso(m_csBuildMinMax.get());
	ID3D12PipelineState* psoRaymarch  = GetComputePso(m_csRaymarch.get());
	ID3D12PipelineState* psoInterp    = GetComputePso(m_csInterpolate.get());
	if (!psoEndpoints || !psoCoords || !psoRefine || !psoMinMax || !psoRaymarch || !psoInterp)
		return false;

	// Build world-to-far-cascade-UV matrix (identical to CVolumetricFroxels::EvaluateSunCascade)
	const Fmatrix mTexelAdjust = {
		0.5f,  0.0f, 0.0f, 0.0f,
		0.0f, -0.5f, 0.0f, 0.0f,
		0.0f,  0.0f, 1.0f, 0.0f,
		0.5f,  0.5f, 0.0f, 1.0f
	};
	m_cb.mWorldToSunShadow.mul(mTexelAdjust, farCascadeXform);
	m_cb.vShadowParams.x = 1.0f / _max(smapSize, 256.0f);
	m_cb.vShadowParams.y = _max(std::fabs(depthBias), 0.0008f);
	m_cb.vScreenParams.set(float(renderW), float(renderH),
		1.0f / float(renderW), 1.0f / float(renderH));

	// Wire optional solstice cloud shadows & Hillaire Transmittance LUT from CR5PhysicalSky
	const auto& physSky = CR5PhysicalSky::Instance();
	u32 cloudSrvIdx = kInvalidSrv;
	if (physSky.HasCloudShadowsThisFrame())
	{
		const auto cSrv = physSky.GetCloudShadowSrv();
		if (cSrv.srv.IsValid())
		{
			const auto& cs = physSky.GetCloudShadowParams();
			m_cb.vCloudShadowU = cs.projU;
			m_cb.vCloudShadowV = cs.projV;
			m_cb.vSkyTransParams.z = 1.0f;
			cloudSrvIdx = cSrv.srv.index;
		}
	}
	if (cloudSrvIdx == kInvalidSrv)
	{
		m_cb.vCloudShadowU.set(0.0f, 0.0f, 0.0f, 0.0f);
		m_cb.vCloudShadowV.set(0.0f, 0.0f, 0.0f, 0.0f);
		m_cb.vSkyTransParams.z = 0.0f;
	}

	u32 transSrvIdx = kInvalidSrv;
	if (physSky.IsActive())
	{
		const auto tSrv = physSky.GetTransmittanceSrv();
		if (tSrv.srv.IsValid())
		{
			m_cb.vSkyTransParams.y = 1.0f;
			transSrvIdx = tSrv.srv.index;
		}
	}
	if (transSrvIdx == kInvalidSrv)
		m_cb.vSkyTransParams.y = 0.0f;

	const auto cbSlice = xrDX12::NativePass::UploadCB(&m_cb, sizeof(m_cb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(EPIPOLAR_GODRAYS_TRACE);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetComputeRootSignature(bindlessRS);
	cmd->SetComputeRootConstantBufferView(1, cbSlice.gpuAddr);

	// ------------------------------------------------------------------------
	// Stage 1: CSComputeSliceEndpoints
	// ------------------------------------------------------------------------
	{
		m_sliceEndpointsBuf.TransitionTo(cmd, kUav);
		dev.FlushBarriers(cmd);

		u32 rc[16]{};
		rc[0] = m_sliceEndpointsBuf.GetUav().index;
		cmd->SetPipelineState(psoEndpoints);
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch(DivUp(m_numSlices, 64u), 1u, 1u);
	}

	// ------------------------------------------------------------------------
	// Stage 2: CSGenerateCoordsAndDepth
	// ------------------------------------------------------------------------
	{
		m_sliceEndpointsBuf.TransitionTo(cmd, kSrvAll);
		posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
		m_epipolarCoordsDepth.TransitionTo(cmd, kUav);
		dev.FlushBarriers(cmd);

		u32 rc[16]{};
		rc[0] = m_sliceEndpointsBuf.GetSrv().index;
		rc[1] = posRt->GetSrvIndex().index;
		rc[2] = m_epipolarCoordsDepth.GetMipUav(0).index;
		cmd->SetPipelineState(psoCoords);
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch(DivUp(m_numSamples, 64u), m_numSlices, 1u);
	}

	// ------------------------------------------------------------------------
	// Stage 3: CSRefineSampleLocations (1 group of 256 threads per slice)
	// ------------------------------------------------------------------------
	{
		m_epipolarCoordsDepth.TransitionTo(cmd, kSrvAll);
		m_interpSourcesTex.TransitionTo(cmd, kUav);
		dev.FlushBarriers(cmd);

		u32 rc[16]{};
		rc[0] = m_epipolarCoordsDepth.GetSrv().index;
		rc[1] = m_interpSourcesTex.GetMipUav(0).index;
		cmd->SetPipelineState(psoRefine);
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch(1u, m_numSlices, 1u);
	}

	// ------------------------------------------------------------------------
	// Stage 4: CSBuildMinMaxShadowMap (all 1D mip levels in 1 dispatch!)
	// ------------------------------------------------------------------------
	{
		farSmapRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
		m_sliceShadowSegBuf.TransitionTo(cmd, kUav);
		m_minMaxTreeTex.TransitionTo(cmd, kUav);
		dev.FlushBarriers(cmd);

		u32 rc[16]{};
		rc[0] = m_sliceEndpointsBuf.GetSrv().index;
		rc[1] = farSmapRt->GetSrvIndex().index;
		rc[2] = m_sliceShadowSegBuf.GetUav().index;
		rc[3] = m_minMaxTreeTex.GetMipUav(0).index;
		rc[4] = xrDX12::NativePass::SmpPointClamp().index;
		cmd->SetPipelineState(psoMinMax);
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch(1u, m_numSlices, 1u);
	}

	// ------------------------------------------------------------------------
	// Stage 5: CSRaymarchEpipolar (refined samples only)
	// ------------------------------------------------------------------------
	{
		m_interpSourcesTex.TransitionTo(cmd, kSrvCs);
		m_sliceShadowSegBuf.TransitionTo(cmd, kSrvCs);
		m_minMaxTreeTex.TransitionTo(cmd, kSrvCs);
		m_epipolarInScatter.TransitionTo(cmd, kUav);
		dev.FlushBarriers(cmd);

		u32 rc[16]{};
		rc[0] = m_epipolarCoordsDepth.GetSrv().index;
		rc[1] = m_interpSourcesTex.GetSrv().index;
		rc[2] = m_sliceShadowSegBuf.GetSrv().index;
		rc[3] = m_minMaxTreeTex.GetSrv().index;
		rc[4] = farSmapRt->GetSrvIndex().index;
		rc[5] = cloudSrvIdx;
		rc[6] = transSrvIdx;
		rc[7] = m_epipolarInScatter.GetMipUav(0).index;
		rc[8] = xrDX12::NativePass::SmpShadowCmp().index;
		rc[9] = xrDX12::NativePass::SmpLinearClamp().index;
		cmd->SetPipelineState(psoRaymarch);
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch(DivUp(m_numSamples, 64u), m_numSlices, 1u);
	}

	// ------------------------------------------------------------------------
	// Stage 6: CSInterpolateEpipolar (lock-free in-place fill of non-refined samples)
	// ------------------------------------------------------------------------
	{
		dev.QueueUavBarrier(cmd, m_epipolarInScatter.GetResource());
		dev.FlushBarriers(cmd);

		u32 rc[16]{};
		rc[0] = m_interpSourcesTex.GetSrv().index;
		rc[1] = m_epipolarInScatter.GetMipUav(0).index;
		cmd->SetPipelineState(psoInterp);
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch(DivUp(m_numSamples, 64u), m_numSlices, 1u);

		// Leave final epipolar in-scattering ready for Slot 3d Pixel Shader composite
		m_epipolarInScatter.TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);
	}

	m_dispatchedThisFrame = true;
	++m_dispatchCount;
	return true;
}

bool CR5EpipolarShafts::CompositeToScene(
	xrDX12::CDx12RenderTarget* gen0Rt,
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* tonemapRt,
	u32 width,
	u32 height)
{
	if (!m_dispatchedThisFrame || !gen0Rt || !gen0Rt->IsValid() ||
		!posRt || !posRt->IsValid() || !tonemapRt || !tonemapRt->IsValid() ||
		width == 0u || height == 0u)
	{
		return false;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* psoComp = GetCompositePso(gen0Rt->GetFormat());
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd || !bindlessRS || !psoComp)
		return false;

	SEpipolarFrameCB compCb = m_cb;
	compCb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	const auto cbSlice = xrDX12::NativePass::UploadCB(&compCb, sizeof(compCb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(EPIPOLAR_GODRAYS_COMPOSITE);

	m_sliceEndpointsBuf.TransitionTo(cmd, kSrvAll);
	m_epipolarCoordsDepth.TransitionTo(cmd, kSrvAll);
	m_epipolarInScatter.TransitionTo(cmd, kSrvAll);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
	tonemapRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
	gen0Rt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);

	D3D12_CPU_DESCRIPTOR_HANDLE rtv = gen0Rt->GetRtvHandle();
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
	cmd->SetPipelineState(psoComp);

	u32 rc[16]{};
	rc[0] = m_sliceEndpointsBuf.GetSrv().index;
	rc[1] = m_epipolarCoordsDepth.GetSrv().index;
	rc[2] = m_epipolarInScatter.GetSrv().index;
	rc[3] = posRt->GetSrvIndex().index;
	rc[4] = tonemapRt->GetSrvIndex().index;

	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->DrawInstanced(3, 1, 0, 0);
	return true;
}

void CR5EpipolarShafts::GetTelemetry(
	bool& outActive,
	bool& outShadersReady,
	u32& outSlices,
	u32& outSamples,
	float& outWeight,
	u32& outDispatches) const
{
	outActive = m_dispatchedThisFrame;
	outShadersReady = m_shadersReady.load(std::memory_order_acquire);
	outSlices = m_numSlices;
	outSamples = m_numSamples;
	outWeight = m_epipolarWeight;
	outDispatches = m_dispatchCount;
}

#endif // defined(USE_DX12)
