#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_visor_rain.h"
#include "r5.h"
#include "r5_console.h"
#include "r5_rt_rain.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../xrRender/xrRender_console.h"
#include "../../xrEngine/IGame_Persistent.h"
#include "../../xrEngine/Environment.h"

#include <algorithm>
#include <cmath>

extern int      ps_r4_native_graphics;
extern Fvector4 ps_r2_mask_control;
extern Fvector  ps_r2_drops_control;

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileVisorDxil(
		const char* relPath,
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage,
		const D3D_SHADER_MACRO* macros,
		bool enable16Bit)
	{
		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			relPath, entryPoint, profile, macros, enable16Bit, dxil, "DX12 VisorRain") || dxil.empty())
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

CVisorRainDX12& CVisorRainDX12::Instance()
{
	static CVisorRainDX12 s_instance;
	return s_instance;
}

bool CVisorRainDX12::IsEnabled() const
{
	if (!ps_r4_native_graphics || !ps_r5_rt_rain_visor_sim)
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

bool CVisorRainDX12::EnsureShaders()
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

	const D3D_SHADER_MACRO macros[] = {
		{ "USE_DX12_DXIL", "1" },
		{ "USE_DX12_BINDLESS", "1" },
		{ nullptr, nullptr }
	};

	const bool enable16Bit = dev.GetCaps().supportsNative16BitOps;
	m_csClear        = CompileVisorDxil("native_visor_droplets.cs",          "CSClear",           "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csBirths       = CompileVisorDxil("native_visor_droplets.cs",          "CSBirths",          "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csGridInsert   = CompileVisorDxil("native_visor_droplets.cs",          "CSGridInsert",      "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csTouch        = CompileVisorDxil("native_visor_droplets.cs",          "CSTouch",           "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csDrain        = CompileVisorDxil("native_visor_droplets.cs",          "CSDrain",           "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csMove         = CompileVisorDxil("native_visor_droplets.cs",          "CSMove",            "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_csSplatRefract = CompileVisorDxil("native_visor_droplets.cs",          "CSSplatRefraction", "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit);
	m_vsComposite    = CompileVisorDxil("native_visor_droplets_render.hlsl", "VSMain",            "vs_6_6", xrDX12::EShaderStage::Vertex,  macros, enable16Bit);
	m_psComposite    = CompileVisorDxil("native_visor_droplets_render.hlsl", "PSMain",            "ps_6_6", xrDX12::EShaderStage::Pixel,   macros, enable16Bit);

	if (!m_csClear || !m_csBirths || !m_csGridInsert || !m_csTouch ||
		!m_csDrain || !m_csMove || !m_csSplatRefract ||
		!m_vsComposite || !m_psComposite)
	{
		Msg("! [DX12 VisorRain] SM 6.6 DXIL shader compilation failed — falling back to legacy gas-mask drops.");
		m_csClear.reset();
		m_csBirths.reset();
		m_csGridInsert.reset();
		m_csTouch.reset();
		m_csDrain.reset();
		m_csMove.reset();
		m_csSplatRefract.reset();
		m_vsComposite.reset();
		m_psComposite.reset();
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	const xrDX12::CDx12ShaderModule* csList[7] = {
		m_csClear.get(), m_csBirths.get(), m_csGridInsert.get(), m_csTouch.get(),
		m_csDrain.get(), m_csMove.get(), m_csSplatRefract.get()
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
			Msg("! [DX12 VisorRain] Compute PSO creation failed for %s.", cs->GetName().c_str());
			m_shaderFailed.store(true, std::memory_order_release);
			return false;
		}
	}

	m_shaderFailed.store(false, std::memory_order_release);
	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 VisorRain] SM 6.6 Physical Gas-Mask Contact-Angle Droplets initialized (maxDrops=%u).", kMaxVisorDrops);
	return true;
}

bool CVisorRainDX12::EnsureBuffers()
{
	if (m_buffersReady && m_headBuf.IsValid() && m_motionBuf.IsValid() &&
		m_exchangeBuf.IsValid() && m_cellHeadsBuf.IsValid() && m_cellNextBuf.IsValid())
	{
		return true;
	}

	const bool ok =
		m_headBuf.CreateStructured("R5_VisorRain_Head", kMaxVisorDrops, sizeof(Fvector4), true) &&
		m_motionBuf.CreateStructured("R5_VisorRain_Motion", kMaxVisorDrops, sizeof(SVisorMotionGPU), true) &&
		m_exchangeBuf.CreateStructured("R5_VisorRain_Exchange", kMaxVisorDrops, sizeof(SVisorExchangeGPU), true) &&
		m_cellHeadsBuf.CreateStructured("R5_VisorRain_CellHeads", kMaxGridCells, sizeof(s32), true) &&
		m_cellNextBuf.CreateStructured("R5_VisorRain_CellNext", kMaxVisorDrops, sizeof(s32), true);

	if (!ok)
		return false;

	m_buffersReady = true;
	m_needReset = true;
	return true;
}

bool CVisorRainDX12::EnsureRefractMap(u32 width, u32 height)
{
	const u32 halfW = std::max(width / 2u, 1u);
	const u32 halfH = std::max(height / 2u, 1u);
	if (m_refractMapTex.IsValid() && m_refractHalfW == halfW && m_refractHalfH == halfH)
		return true;

	m_refractMapTex.Destroy();
	if (!m_refractMapTex.Create("R5_VisorRain_RefractMap", halfW, halfH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, true))
	{
		m_refractHalfW = 0;
		m_refractHalfH = 0;
		return false;
	}
	m_refractHalfW = halfW;
	m_refractHalfH = halfH;
	return true;
}

ID3D12PipelineState* CVisorRainDX12::GetCompositePso(DXGI_FORMAT rtvFmt)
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
	rt0.BlendEnable = FALSE;
	rt0.LogicOpEnable = FALSE;
	rt0.SrcBlend = D3D12_BLEND_ONE;
	rt0.DestBlend = D3D12_BLEND_ZERO;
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
	key.rootSigKind = 1; // Bindless RootSig B
	key.renderStateHash = uint64_t(rtvFmt) ^ 0x5649534F52434F4Dull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

void CVisorRainDX12::ResetSimulationState()
{
	m_needReset = true;
	m_activeThisFrame.store(false, std::memory_order_relaxed);
	m_activeDropTime = 0.0f;
	m_wiperProgress = 1.0f;
	m_wiperProgressTelemetry.store(1.0f, std::memory_order_relaxed);
	m_wiperCooldown = 0.0f;
	m_prevDropsControl = 0.0f;
	m_wipeDropAccum = 0.0f;
	m_prevDropsValid = false;
	m_prevCamValid = false;
	m_prevCamVel.set(0.f, 0.f, 0.f);
	m_prevAngVel.set(0.f, 0.f);
	m_lastSubsteps.store(0u, std::memory_order_relaxed);
}

bool CVisorRainDX12::Render(ref_rt& srcRtRef, ref_rt& dstRtRef, u32 width, u32 height)
{
	m_activeThisFrame.store(false, std::memory_order_relaxed);

	if (!IsEnabled())
		return false;

	if (ps_r2_mask_control.x <= 0.0f)
	{
		OnMaskRemoved();
		return false;
	}

	const bool onRT = CRenderThread::IsOnRenderThread();
	const bool paused = (Device.Paused() != FALSE);
	const float rawDt = onRT ? Device.m_rt_view.fTimeDelta : Device.fTimeDelta;
	const float dt = paused ? 0.0f : std::clamp(rawDt, 0.0f, 0.05f);
	const float engineTime = onRT ? Device.m_rt_view.fTimeGlobal : Device.fTimeGlobal;

	const float curDrops = clampr(ps_r2_drops_control.x, 0.0f, 1.0f);

	// Framerate-independent analytic wiper-blade sweep detection:
	// Anomaly/GAMMA's actor_effects.script wipes the visor by rapidly driving ps_r2_drops_control.x down.
	if (!paused && dt > 0.0f)
	{
		m_wiperCooldown = std::max(0.0f, m_wiperCooldown - dt);
		m_wipeDropAccum *= std::exp(-dt / 0.12f);

		if (m_prevDropsValid)
		{
			const float deltaDrop = m_prevDropsControl - curDrops;
			if (deltaDrop > 0.0f)
				m_wipeDropAccum += deltaDrop;

			if (m_wiperProgress >= 1.0f && m_wiperCooldown <= 0.0f && curDrops < m_prevDropsControl)
			{
				const float dropRate = (dt > 1e-4f) ? (deltaDrop / dt) : 0.0f;
				const bool fastRate = (dropRate > 1.4f);
				const bool floorWipe = (m_prevDropsControl > 0.15f && curDrops <= 0.02f && dropRate > 0.8f);
				const bool accumWipe = (m_wipeDropAccum > 0.16f && dropRate > 0.6f);
				if (fastRate || floorWipe || accumWipe)
				{
					m_wiperProgress = 0.0f;
					m_wiperProgressTelemetry.store(0.0f, std::memory_order_relaxed);
					m_wiperCooldown = 1.25f;
					m_wipeDropAccum = 0.0f;
				}
			}
		}
		m_prevDropsControl = curDrops;
		m_prevDropsValid = true;
	}

	// Maintain natural drying persistence when stepping out of the rain
	if (curDrops > 0.001f)
	{
		m_activeDropTime = 10.0f;
	}
	else if (!paused && dt > 0.0f && m_activeDropTime > 0.0f)
	{
		m_activeDropTime = std::max(0.0f, m_activeDropTime - dt);
	}

	// Activation contract: skip all GPU work when visor is dry and wiper finished
	if (curDrops <= 0.001f && m_activeDropTime <= 0.0f && m_wiperProgress >= 1.0f)
	{
		m_lastSubsteps.store(0u, std::memory_order_relaxed);
		return false;
	}

	xrDX12::CDx12RenderTarget* srcRt = (srcRtRef && srcRtRef->pSurface) ? srcRtRef->pSurface->renderTarget : nullptr;
	xrDX12::CDx12RenderTarget* dstRt = (dstRtRef && dstRtRef->pSurface) ? dstRtRef->pSurface->renderTarget : nullptr;
	if (!srcRt || !srcRt->IsValid() || !dstRt || !dstRt->IsValid() || srcRt == dstRt)
		return false;

	const u32 targetW = (width > 0u) ? width : dstRt->GetWidth();
	const u32 targetH = (height > 0u) ? height : dstRt->GetHeight();
	if (targetW == 0u || targetH == 0u)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd)
		return false;

	if (!EnsureShaders() || !EnsureBuffers() || !EnsureRefractMap(targetW, targetH))
		return false;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* compPso = GetCompositePso(dstRt->GetFormat());
	if (!bindlessRS || !compPso)
		return false;

	// Extract camera basis for gravity projection + head-turn inertial acceleration (mm/s^2)
	const Fvector camPos   = onRT ? Device.m_rt_view.vCameraPosition  : Device.vCameraPosition;
	const Fvector camDir   = onRT ? Device.m_rt_view.vCameraDirection : Device.vCameraDirection;
	const Fvector camRight = onRT ? Device.m_rt_view.vCameraRight     : Device.vCameraRight;
	const Fvector camUp    = onRT ? Device.m_rt_view.vCameraTop       : Device.vCameraTop;
	const Fmatrix mView    = onRT ? Device.m_rt_view.mView            : Device.mView;

	// World gravity g = (0, -9810, 0) mm/s^2 projected onto pane axes (+x = camRight, +y = -camUp)
	float gx = -9810.0f * camRight.y;
	float gy =  9810.0f * camUp.y;

	if (!paused && dt > 1e-4f)
	{
		if (m_prevCamValid)
		{
			const float jumpDistSq = camPos.distance_to_sqr(m_prevCamPos);
			if (jumpDistSq > (25.0f * 25.0f))
			{
				// Camera teleport: reset velocity/history without flinging droplets
				m_prevCamVel.set(0.f, 0.f, 0.f);
				m_prevAngVel.set(0.f, 0.f);
			}
			else
			{
				// Angular velocity of head turn (rad/s)
				Fvector dDir;
				dDir.sub(camDir, m_prevCamDir);
				const float yawRate   = std::clamp(dDir.dotproduct(camRight) / dt, -8.0f, 8.0f);
				const float pitchRate = std::clamp(dDir.dotproduct(camUp) / dt, -8.0f, 8.0f);

				const float yawAcc   = std::clamp((yawRate   - m_prevAngVel.x) / dt, -40.0f, 40.0f);
				const float pitchAcc = std::clamp((pitchRate - m_prevAngVel.y) / dt, -40.0f, 40.0f);

				// Inertial sway from head rotation at ~120 mm visor lever arm
				gx += (-yawAcc * 120.0f - yawRate * 460.0f);
				gy += ( pitchAcc * 120.0f + pitchRate * 460.0f);

				m_prevAngVel.set(yawRate, pitchRate);

				// Linear player acceleration (sprinting / jumping / landing jolt)
				Fvector curVel;
				curVel.sub(camPos, m_prevCamPos).div(dt);
				Fvector linAcc;
				linAcc.sub(curVel, m_prevCamVel).div(dt);
				const float linMag = linAcc.magnitude();
				if (linMag > 15.0f)
					linAcc.mul(15.0f / linMag);

				gx += (-linAcc.dotproduct(camRight)) * 350.0f;
				gy += ( linAcc.dotproduct(camUp)) * 350.0f;
				m_prevCamVel = curVel;
			}
		}
		m_prevCamPos   = camPos;
		m_prevCamDir   = camDir;
		m_prevCamRight = camRight;
		m_prevCamUp    = camUp;
		m_prevCamValid = true;
	}

	gx = std::clamp(gx, -28000.0f, 28000.0f);
	gy = std::clamp(gy, -28000.0f, 28000.0f);

	// Environment snapshot for rain intensity, wind push, sun/lightning specular & sky reflections
	float rainDensity = 0.0f;
	float windPushX = 0.0f;
	Fvector lightDirView{ 0.25f, 0.70f, 0.66f };
	Fvector lightColor{ 0.85f, 0.90f, 0.96f };
	Fvector hemiColor{ 0.35f, 0.38f, 0.42f };
	float sunIntensity = 0.35f;
	float skyBrightness = 0.65f;

	if (onRT && Device.m_rt_env.valid)
	{
		const auto& snap = Device.m_rt_env;
		rainDensity = clampr(snap.rain_density, 0.0f, 1.0f);
		hemiColor.set(snap.hemi_color.x, snap.hemi_color.y, snap.hemi_color.z);
		skyBrightness = clampr(snap.sky_open, 0.15f, 1.0f);

		// Subtle lateral wind push across the visor glass
		const Fvector windWorld{ _sin(snap.wind_direction), 0.0f, _cos(snap.wind_direction) };
		const float windSpeed = clampr(snap.wind_velocity * 0.001f, 0.0f, 1.0f);
		windPushX = windWorld.dotproduct(camRight) * windSpeed * 1800.0f;

		Fvector toLightWorld{ -snap.sun_dir.x, -snap.sun_dir.y, -snap.sun_dir.z };
		toLightWorld.normalize_safe();
		lightColor.set(snap.sun_color.x, snap.sun_color.y, snap.sun_color.z);
		sunIntensity = clampr(lightColor.x * 0.2126f + lightColor.y * 0.7152f + lightColor.z * 0.0722f, 0.0f, 2.0f);

		if (snap.lightning.active)
		{
			const float flash = snap.lightning.leader * 0.35f + snap.lightning.returnStroke
				+ snap.lightning.bolt * 0.7f + snap.lightning.afterglow * 0.4f;
			if (flash > 0.05f)
			{
				toLightWorld = snap.lightning.dirToBolt;
				toLightWorld.normalize_safe();
				lightColor.mad(snap.lightning.flashColor, flash * 1.35f);
				sunIntensity = std::max(sunIntensity, clampr(flash, 0.0f, 2.0f));
			}
		}

		mView.transform_dir(lightDirView, toLightWorld);
		lightDirView.normalize_safe();
	}
	else if (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
	{
		const auto* env = g_pGamePersistent->Environment().CurrentEnv;
		rainDensity = clampr(env->rain_density, 0.0f, 1.0f);
		hemiColor.set(env->hemi_color.x, env->hemi_color.y, env->hemi_color.z);
		Fvector toSun{ -env->sun_dir.x, -env->sun_dir.y, -env->sun_dir.z };
		toSun.normalize_safe();
		mView.transform_dir(lightDirView, toSun);
		lightDirView.normalize_safe();
		lightColor.set(env->sun_color.x, env->sun_color.y, env->sun_color.z);
		sunIntensity = clampr(lightColor.x * 0.2126f + lightColor.y * 0.7152f + lightColor.z * 0.0722f, 0.0f, 2.0f);
	}

	// Ensure soft ambient glint even at night / overcast so beads remain legible
	const float hemiLuma = hemiColor.x * 0.2126f + hemiColor.y * 0.7152f + hemiColor.z * 0.0722f;
	if (hemiLuma < 0.08f)
		hemiColor.set(0.08f, 0.09f, 0.11f);
	if (sunIntensity < 0.12f)
	{
		lightColor.max(hemiColor);
		sunIntensity = std::max(sunIntensity, 0.18f);
	}

	// Advance analytic wiper-blade sweep (0 -> 1 over ~0.42 s)
	const float wiperPrevFrame = m_wiperProgress;
	const bool wiperActiveThisFrame = (m_wiperProgress < 1.0f);
	if (wiperActiveThisFrame && !paused && dt > 0.0f)
	{
		m_wiperProgress = std::min(1.0f, m_wiperProgress + dt / 0.42f);
		m_wiperProgressTelemetry.store(m_wiperProgress, std::memory_order_relaxed);
		if (m_wiperProgress >= 1.0f && curDrops <= 0.001f)
			m_activeDropTime = 0.0f;
	}
	const float wiperCurrFrame = m_wiperProgress;

	// Compute pane dimensions & 6 mm spatial grid
	const float aspect = std::clamp(float(targetW) / float(targetH), 0.5f, 3.8f);
	const float paneW  = kPaneHeightMm * aspect;
	const float paneH  = kPaneHeightMm;
	const u32 gridW    = std::min(kMaxGridW, std::max(1u, static_cast<u32>(std::ceil(paneW / kCellSizeMm))));
	const u32 gridH    = std::min(kMaxGridH, std::max(1u, static_cast<u32>(std::ceil(paneH / kCellSizeMm))));

	// Spawn probability per dead primary slot per second (calibrated for 6144 primary slots):
	// Heavy rain (dropsControl = 1.0, rainDensity = 1.0) -> ~220 drops/s across pane;
	// Looking upward increases visor exposure slightly.
	const float pitchExposure = std::clamp(0.85f + camDir.y * 0.45f, 0.40f, 1.35f);
	const float effectiveRain = (curDrops > 0.001f)
		? (curDrops * std::max(0.55f + 0.45f * rainDensity, 0.65f) * pitchExposure)
		: 0.0f;
	const float rainSpawnRate = effectiveRain * 0.036f;

	// Smooth continuous evaporation rate (mm^3 / (mm^2 * s)) from 0.02 at curDrops=0 down to 0 at curDrops>=0.08
	const float evapRate = (curDrops < 0.08f)
		? (0.02f * (1.0f - curDrops / 0.08f))
		: 0.0f;

	// Visor dirt/wear from ps_r2_mask_control.z (if available) + baseline polycarbonate roughness
	const float maskDirt = clampr(0.18f + ps_r2_mask_control.z * 0.25f, 0.12f, 0.75f);

	// Substeps: clamp(ceil(110 * dt), 1, 8), or 0 when paused / dt <= 0
	const u32 substeps = (paused || dt <= 0.0f)
		? 0u
		: std::clamp(static_cast<u32>(std::ceil(110.0f * dt)), 1u, 8u);
	const float h = (substeps > 0u) ? (dt / float(substeps)) : 0.0f;
	m_lastSubsteps.store(substeps, std::memory_order_relaxed);

	const u32 halfW = m_refractHalfW;
	const u32 halfH = m_refractHalfH;
	const bool isHdr10 = (dstRt->GetFormat() == DXGI_FORMAT_R16G16B16A16_FLOAT ||
		dstRt->GetFormat() == DXGI_FORMAT_R10G10B10A2_UNORM);

	SVisorCB baseCb{};
	baseCb.vPaneParams.set(paneW, paneH, kCellSizeMm, 1.0f / kCellSizeMm);
	baseCb.vScreenParams.set(float(targetW), float(targetH), 1.0f / float(targetW), 1.0f / float(targetH));
	baseCb.vHalfParams.set(float(halfW), float(halfH), 1.0f / float(halfW), 1.0f / float(halfH));
	baseCb.vSimParams.set(h, dt, engineTime, rainSpawnRate);
	baseCb.vAccelParams.set(gx, gy, windPushX, evapRate);
	baseCb.vControlParams.set(curDrops, maskDirt, wiperPrevFrame, wiperCurrFrame);
	baseCb.vLightDir.set(lightDirView.x, lightDirView.y, lightDirView.z, sunIntensity);
	baseCb.vLightColor.set(lightColor.x, lightColor.y, lightColor.z, skyBrightness);
	baseCb.vHemiColor.set(hemiColor.x, hemiColor.y, hemiColor.z, isHdr10 ? 1.0f : 0.0f);
	baseCb.vGridParams[0] = gridW;
	baseCb.vGridParams[1] = gridH;
	baseCb.vGridParams[2] = m_substepCounter;
	baseCb.vGridParams[3] = 0u;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be, true };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(NATIVE_VISOR_DROPLETS);

	const u32 dropGroups = (kMaxVisorDrops + 63u) / 64u;
	const u32 primaryGroups = (6144u + 63u) / 64u;

	// If buffers were freshly allocated/reset while paused, run one clear so refraction map reads clean zeros
	if (m_needReset && substeps == 0u)
	{
		SVisorCB clearCb = baseCb;
		clearCb.vGridParams[3] = 1u; // resetPool
		const auto cbSlice = xrDX12::NativePass::UploadCB(&clearCb, sizeof(clearCb));
		if (!cbSlice.IsValid())
			return false;

		m_headBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_motionBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_exchangeBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_cellHeadsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_cellNextBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

		u32 rc[16]{};
		rc[0] = m_headBuf.GetUav().index;
		rc[1] = m_motionBuf.GetUav().index;
		rc[2] = m_exchangeBuf.GetUav().index;
		rc[3] = m_cellHeadsBuf.GetUav().index;
		rc[4] = m_cellNextBuf.GetUav().index;
		be.DispatchBindless(m_csClear.get(), dropGroups, 1u, 1u, rc, cbSlice.gpuAddr, 0);

		dev.QueueUavBarrier(cmd, m_headBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_motionBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_exchangeBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_cellHeadsBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_cellNextBuf.GetResource());
		m_needReset = false;
	}

	// ========================================================================
	// 1. Substep GPU Simulation Loop (clear -> births -> grid -> touch -> drain -> move)
	// ========================================================================
	if (substeps > 0u)
	{
		for (u32 s = 0u; s < substeps; ++s)
		{
			SVisorCB stepCb = baseCb;
			const float t0 = float(s) / float(substeps);
			const float t1 = float(s + 1u) / float(substeps);
			stepCb.vControlParams.z = wiperPrevFrame + (wiperCurrFrame - wiperPrevFrame) * t0;
			stepCb.vControlParams.w = wiperPrevFrame + (wiperCurrFrame - wiperPrevFrame) * t1;
			stepCb.vGridParams[2] = ++m_substepCounter;
			stepCb.vGridParams[3] = ((s == 0u && m_needReset) ? 1u : 0u) | (wiperActiveThisFrame ? 2u : 0u);

			const auto cbSlice = xrDX12::NativePass::UploadCB(&stepCb, sizeof(stepCb));
			if (!cbSlice.IsValid())
				return false;

			// 1a. CSClear
			m_headBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			m_motionBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			m_exchangeBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			m_cellHeadsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			m_cellNextBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			{
				u32 rc[16]{};
				rc[0] = m_headBuf.GetUav().index;
				rc[1] = m_motionBuf.GetUav().index;
				rc[2] = m_exchangeBuf.GetUav().index;
				rc[3] = m_cellHeadsBuf.GetUav().index;
				rc[4] = m_cellNextBuf.GetUav().index;
				be.DispatchBindless(m_csClear.get(), dropGroups, 1u, 1u, rc, cbSlice.gpuAddr, 0);
			}
			dev.QueueUavBarrier(cmd, m_headBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_motionBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_exchangeBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_cellHeadsBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_cellNextBuf.GetResource());

			// 1b. CSBirths
			{
				u32 rc[16]{};
				rc[0] = m_headBuf.GetUav().index;
				rc[1] = m_motionBuf.GetUav().index;
				rc[2] = m_exchangeBuf.GetUav().index;
				be.DispatchBindless(m_csBirths.get(), primaryGroups, 1u, 1u, rc, cbSlice.gpuAddr, 0);
			}
			dev.QueueUavBarrier(cmd, m_headBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_motionBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_exchangeBuf.GetResource());

			// 1c. CSGridInsert
			m_headBuf.TransitionTo(cmd, kSrvAll);
			{
				u32 rc[16]{};
				rc[0] = m_headBuf.GetSrv().index;
				rc[1] = m_cellHeadsBuf.GetUav().index;
				rc[2] = m_cellNextBuf.GetUav().index;
				be.DispatchBindless(m_csGridInsert.get(), dropGroups, 1u, 1u, rc, cbSlice.gpuAddr, 0);
			}
			dev.QueueUavBarrier(cmd, m_cellHeadsBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_cellNextBuf.GetResource());

			// 1d. CSTouch
			m_cellHeadsBuf.TransitionTo(cmd, kSrvAll);
			m_cellNextBuf.TransitionTo(cmd, kSrvAll);
			{
				u32 rc[16]{};
				rc[0] = m_headBuf.GetSrv().index;
				rc[1] = m_cellHeadsBuf.GetSrv().index;
				rc[2] = m_cellNextBuf.GetSrv().index;
				rc[3] = m_exchangeBuf.GetUav().index;
				be.DispatchBindless(m_csTouch.get(), dropGroups, 1u, 1u, rc, cbSlice.gpuAddr, 0);
			}
			dev.QueueUavBarrier(cmd, m_exchangeBuf.GetResource());

			// 1e. CSDrain
			m_headBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			m_motionBuf.TransitionTo(cmd, kSrvAll);
			{
				u32 rc[16]{};
				rc[0] = m_headBuf.GetUav().index;
				rc[1] = m_motionBuf.GetSrv().index;
				rc[2] = m_exchangeBuf.GetUav().index;
				be.DispatchBindless(m_csDrain.get(), dropGroups, 1u, 1u, rc, cbSlice.gpuAddr, 0);
			}
			dev.QueueUavBarrier(cmd, m_headBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_exchangeBuf.GetResource());

			// 1f. CSMove
			m_motionBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			m_exchangeBuf.TransitionTo(cmd, kSrvAll);
			{
				u32 rc[16]{};
				rc[0] = m_headBuf.GetUav().index;
				rc[1] = m_motionBuf.GetUav().index;
				rc[2] = m_exchangeBuf.GetSrv().index;
				be.DispatchBindless(m_csMove.get(), dropGroups, 1u, 1u, rc, cbSlice.gpuAddr, 0);
			}
			dev.QueueUavBarrier(cmd, m_headBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_motionBuf.GetResource());
		}

		m_needReset = false;

		// Rebuild 6 mm spatial grid once after final CSMove using grid-only clear (flag bit 2 = 4u)
		// so CSSplatRefraction sees exact post-move cell positions without touching exchange/head/motion UAVs.
		SVisorCB postCb = baseCb;
		postCb.vGridParams[3] = 4u; // clearGridOnly
		const auto postCbSlice = xrDX12::NativePass::UploadCB(&postCb, sizeof(postCb));
		if (!postCbSlice.IsValid())
			return false;

		m_headBuf.TransitionTo(cmd, kSrvAll);
		m_motionBuf.TransitionTo(cmd, kSrvAll);
		m_cellHeadsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_cellNextBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		{
			u32 rc[16]{};
			rc[3] = m_cellHeadsBuf.GetUav().index;
			rc[4] = m_cellNextBuf.GetUav().index;
			be.DispatchBindless(m_csClear.get(), dropGroups, 1u, 1u, rc, postCbSlice.gpuAddr, 0);
		}
		dev.QueueUavBarrier(cmd, m_cellHeadsBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_cellNextBuf.GetResource());

		{
			u32 rc[16]{};
			rc[0] = m_headBuf.GetSrv().index;
			rc[1] = m_cellHeadsBuf.GetUav().index;
			rc[2] = m_cellNextBuf.GetUav().index;
			be.DispatchBindless(m_csGridInsert.get(), dropGroups, 1u, 1u, rc, postCbSlice.gpuAddr, 0);
		}
		dev.QueueUavBarrier(cmd, m_cellHeadsBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_cellNextBuf.GetResource());
	}

	// ========================================================================
	// 2. Half-Res Analytical Refraction Map Splat (CSSplatRefraction)
	// ========================================================================
	const auto renderCbSlice = xrDX12::NativePass::UploadCB(&baseCb, sizeof(baseCb));
	if (!renderCbSlice.IsValid())
		return false;

	m_headBuf.TransitionTo(cmd, kSrvAll);
	m_motionBuf.TransitionTo(cmd, kSrvAll);
	m_cellHeadsBuf.TransitionTo(cmd, kSrvAll);
	m_cellNextBuf.TransitionTo(cmd, kSrvAll);
	m_refractMapTex.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	{
		u32 rc[16]{};
		rc[0] = m_headBuf.GetSrv().index;
		rc[1] = m_motionBuf.GetSrv().index;
		rc[2] = m_cellHeadsBuf.GetSrv().index;
		rc[3] = m_cellNextBuf.GetSrv().index;
		rc[4] = m_refractMapTex.GetMipUav(0).index;
		be.DispatchBindless(
			m_csSplatRefract.get(),
			(halfW + 7u) / 8u, (halfH + 7u) / 8u, 1u,
			rc, renderCbSlice.gpuAddr, 0);
	}
	dev.QueueUavBarrier(cmd, m_refractMapTex.GetResource());
	m_refractMapTex.TransitionTo(cmd, kSrvAll);

	// ========================================================================
	// 3. Full-Res Two-Interface Snell Refraction Composite (VSMain / PSMain)
	// ========================================================================
	srcRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	dstRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);

	const D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = dstRt->GetRtvHandle();
	cmd->OMSetRenderTargets(1u, &rtvHandle, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(targetW), float(targetH), 0.0f, 1.0f };
	D3D12_RECT scissor{ 0, 0, static_cast<LONG>(targetW), static_cast<LONG>(targetH) };
	cmd->RSSetViewports(1u, &vp);
	cmd->RSSetScissorRects(1u, &scissor);

	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(compPso);

	const xrDX12::SDescriptorIndex smpLinearClamp = xrDX12::NativePass::SmpLinearClamp();
	u32 rc[16]{};
	rc[0] = srcRt->GetSrvIndex().index;
	rc[1] = m_refractMapTex.GetSrv().index;
	rc[2] = smpLinearClamp.IsValid() ? smpLinearClamp.index : xrDX12::kSamplerLinearClamp;

	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, renderCbSlice.gpuAddr);
	cmd->SetGraphicsRootConstantBufferView(2, be.GetNullCbvAddr());
	cmd->DrawInstanced(3u, 1u, 0u, 0u);

	m_activeThisFrame.store(true, std::memory_order_relaxed);
	m_renderPasses.fetch_add(1u, std::memory_order_relaxed);
	return true;
}

void CVisorRainDX12::OnMaskRemoved()
{
	if (!m_needReset || m_activeDropTime > 0.0f || m_wiperProgress < 1.0f || m_prevDropsValid)
		ResetSimulationState();
}

void CVisorRainDX12::OnLevelUnload()
{
	ResetSimulationState();
}

void CVisorRainDX12::OnResize()
{
	m_refractMapTex.Destroy();
	m_refractHalfW = 0;
	m_refractHalfH = 0;
}

void CVisorRainDX12::OnDeviceReset()
{
	ResetSimulationState();
	OnResize();

	m_headBuf.Destroy();
	m_motionBuf.Destroy();
	m_exchangeBuf.Destroy();
	m_cellHeadsBuf.Destroy();
	m_cellNextBuf.Destroy();

	m_csClear.reset();
	m_csBirths.reset();
	m_csGridInsert.reset();
	m_csTouch.reset();
	m_csDrain.reset();
	m_csMove.reset();
	m_csSplatRefract.reset();
	m_vsComposite.reset();
	m_psComposite.reset();

	m_buffersReady = false;
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
}

void CVisorRainDX12::Destroy()
{
	OnDeviceReset();
	m_renderPasses.store(0u, std::memory_order_relaxed);
}

void CVisorRainDX12::GetTelemetry(
	bool&  outEnabled,
	bool&  outActive,
	bool&  outShadersReady,
	u32&   outLastSubsteps,
	float& outWiperProgress,
	u32&   outRenderPasses) const
{
	outEnabled       = IsEnabled();
	outActive        = m_activeThisFrame.load(std::memory_order_relaxed);
	outShadersReady  = IsShaderReady();
	outLastSubsteps  = m_lastSubsteps.load(std::memory_order_relaxed);
	outWiperProgress = m_wiperProgressTelemetry.load(std::memory_order_relaxed);
	outRenderPasses  = m_renderPasses.load(std::memory_order_relaxed);
}

#endif // USE_DX12
