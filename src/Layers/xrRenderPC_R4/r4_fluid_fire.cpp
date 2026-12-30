#include "stdafx.h"
#include "r4_fluid_fire.h"
#include "r4.h"
#include "r4_render_graph.h"
#include "r4_shader_cache.h"
#include "../../xrEngine/igame_persistent.h"
#include "../../xrEngine/environment.h"
#include "../xrRender/xrRender_console.h"
#include "../xrRender/fluid_fire_cdb_util.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>

namespace
{
	struct SFluidQualityPreset
	{
		u32   w, h, d;
		float voxelSize;
		float simHz;
		u32   pressureIters;
		u32   raymarchSteps;
		u32   maxSlots;
	};

	static constexpr SFluidQualityPreset kFluidPresets[3] = {
		{ 48u,  80u, 48u, 0.02500f, 60.0f,  8u,  72u, 2u },
		{ 64u, 112u, 64u, 0.01875f, 75.0f, 12u, 104u, 3u },
		{ 80u, 144u, 80u, 0.01500f, 90.0f, 16u, 152u, 4u },
	};

	static constexpr u64 kTestJetEmitterId = 0xFFFFFFFFFFFF0001ULL;

	bool CompileFireShader(LPCSTR fileName, LPCSTR target, const D3D_SHADER_MACRO* defines, ID3DBlob** outBlob)
	{
		return CDX11ShaderCache::Instance().CompileOrLoadFromFile(
			fileName, "main", target, defines, CDX11ShaderCache::kNativeStrictFlags, outBlob, "FLUID_FIRE");
	}

	bool CreateTex3D(u32 w, u32 h, u32 d, DXGI_FORMAT fmt,
		ID3D11Texture3D** tex, ID3D11ShaderResourceView** srv, ID3D11UnorderedAccessView** uav)
	{
		*tex = nullptr;
		*srv = nullptr;
		*uav = nullptr;

		D3D11_TEXTURE3D_DESC td{};
		td.Width = w;
		td.Height = h;
		td.Depth = d;
		td.MipLevels = 1;
		td.Format = fmt;
		td.Usage = D3D11_USAGE_DEFAULT;
		td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

		if (FAILED(HW.pDevice->CreateTexture3D(&td, nullptr, tex)))
			return false;

		D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
		sd.Format = fmt;
		sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
		sd.Texture3D.MipLevels = 1;
		if (FAILED(HW.pDevice->CreateShaderResourceView(*tex, &sd, srv)))
		{
			_RELEASE(*tex);
			return false;
		}

		D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
		ud.Format = fmt;
		ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE3D;
		ud.Texture3D.MipSlice = 0;
		ud.Texture3D.FirstWSlice = 0;
		ud.Texture3D.WSize = d;
		if (FAILED(HW.pDevice->CreateUnorderedAccessView(*tex, &ud, uav)))
		{
			_RELEASE(*srv);
			_RELEASE(*tex);
			return false;
		}

		return true;
	}

	bool CreateSrvTex3D(u32 w, u32 h, u32 d, DXGI_FORMAT fmt,
		ID3D11Texture3D** tex, ID3D11ShaderResourceView** srv)
	{
		*tex = nullptr;
		*srv = nullptr;

		D3D11_TEXTURE3D_DESC td{};
		td.Width = w;
		td.Height = h;
		td.Depth = d;
		td.MipLevels = 1;
		td.Format = fmt;
		td.Usage = D3D11_USAGE_DEFAULT;
		td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

		if (FAILED(HW.pDevice->CreateTexture3D(&td, nullptr, tex)))
			return false;

		D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
		sd.Format = fmt;
		sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
		sd.Texture3D.MipLevels = 1;
		if (FAILED(HW.pDevice->CreateShaderResourceView(*tex, &sd, srv)))
		{
			_RELEASE(*tex);
			return false;
		}

		return true;
	}

	void UnbindComputeSlots()
	{
		ID3D11UnorderedAccessView* nullUavs[2] = { nullptr, nullptr };
		ID3D11ShaderResourceView* nullSrvs[6] = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
		ID3D11SamplerState* nullSmp = nullptr;
		ID3D11Buffer* nullCb = nullptr;
		HW.pContext->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);
		HW.pContext->CSSetShaderResources(0, 6, nullSrvs);
		HW.pContext->CSSetSamplers(0, 1, &nullSmp);
		HW.pContext->CSSetConstantBuffers(0, 1, &nullCb);
		HW.pContext->CSSetShader(nullptr, nullptr, 0);
		RCache.InvalidateCSResources(6);
	}

	inline float HashIdToSeed(u64 id)
	{
		u64 h = id ^ (id >> 33);
		h *= 0xff51afd7ed558ccdULL;
		h ^= (h >> 33);
		return float(h & 0xFFFFu) / 65535.0f;
	}

	inline Fvector ComputeLinearSmokeAmbient(float ax, float ay, float az, float hx, float hy, float hz)
	{
		auto srgbToLin = [](float v) -> float {
			return std::pow(clampr(v, 0.0f, 1.5f), 2.2f);
		};
		float r = srgbToLin(ax) + srgbToLin(hx) * 0.60f;
		float g = srgbToLin(ay) + srgbToLin(hy) * 0.60f;
		float b = srgbToLin(az) + srgbToLin(hz) * 0.60f;
		const float lum = r * 0.2126f + g * 0.7152f + b * 0.0722f;
		// Gentle desaturation keeps wood smoke natural charcoal under heavily tinted weather
		r = clampr(r * 0.75f + lum * 0.25f, 0.008f, 0.65f);
		g = clampr(g * 0.75f + lum * 0.25f, 0.008f, 0.65f);
		b = clampr(b * 0.75f + lum * 0.25f, 0.008f, 0.65f);
		return { r, g, b };
	}

	inline bool IsAabbPotentiallyVisible(const Fvector& bMin, const Fvector& bMax, const Fmatrix& vp)
	{
		u32 outLeft = 0, outRight = 0, outBottom = 0, outTop = 0, outNear = 0, outFar = 0;
		bool straddlesNear = false;

		for (int c = 0; c < 8; ++c)
		{
			const float x = (c & 1) ? bMax.x : bMin.x;
			const float y = (c & 2) ? bMax.y : bMin.y;
			const float z = (c & 4) ? bMax.z : bMin.z;

			const float cx = x * vp._11 + y * vp._21 + z * vp._31 + vp._41;
			const float cy = x * vp._12 + y * vp._22 + z * vp._32 + vp._42;
			const float cz = x * vp._13 + y * vp._23 + z * vp._33 + vp._43;
			const float cw = x * vp._14 + y * vp._24 + z * vp._34 + vp._44;

			if (cw <= 0.05f)
				straddlesNear = true;
			if (cz < 0.0f) ++outNear;
			if (cz > cw)   ++outFar;

			const float lim = cw * 1.06f;
			if (cx + lim < 0.0f) ++outLeft;
			if (lim - cx < 0.0f) ++outRight;
			if (cy + lim < 0.0f) ++outBottom;
			if (lim - cy < 0.0f) ++outTop;
		}
		if (outNear == 8 || outFar == 8)
			return false;
		if (straddlesNear)
			return true;
		return !(outLeft == 8 || outRight == 8 || outBottom == 8 || outTop == 8);
	}
}

void CNativeFluidFire::ReleaseVolumeResources()
{
	for (u32 i = 0; i < MAX_SLOTS; ++i)
	{
		m_slots[i].DestroyTextures();
		m_slots[i].active = false;
		m_slots[i].emitterId = 0;
	}
	m_phiHatTex.Destroy();
	m_phiHat2Tex.Destroy();
	m_curlTex.Destroy();
	m_divergenceTex.Destroy();
	ReleaseFlameMask();
	m_voxelScratch.clear();

	m_gridW = m_gridH = m_gridD = 0;
	m_currentQuality = -1;
	m_activeSlotCount = 0;
	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_ownedCount = 0;
	}
	m_readyAtomic.store(false, std::memory_order_relaxed);
}

void CNativeFluidFire::Destroy()
{
	ReleaseVolumeResources();

	_RELEASE(m_csSources);
	_RELEASE(m_csVorticity);
	_RELEASE(m_csConfinement);
	_RELEASE(m_csAdvectSL);
	_RELEASE(m_csMacCormack);
	_RELEASE(m_csDivergence);
	_RELEASE(m_csPressureRB);
	_RELEASE(m_csProject);
	_RELEASE(m_vsRaymarch);
	_RELEASE(m_psRaymarch);
	_RELEASE(m_psRaymarchMsaa);

	_RELEASE(m_cbFrame);
	_RELEASE(m_smpLinearClamp);
	_RELEASE(m_blendApply);
	_RELEASE(m_dsDisabled);
	_RELEASE(m_rsNoCull);

	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_submittedEmitters.clear();
		m_ownedCount = 0;
		m_shockwave.active = false;
	}

	m_shadersReady = false;
	m_initAttempted = false;
	m_readyAtomic.store(false, std::memory_order_relaxed);
}

void CNativeFluidFire::ResetSimulation()
{
	for (u32 i = 0; i < MAX_SLOTS; ++i)
	{
		m_slots[i].active = false;
		m_slots[i].emitterId = 0;
		m_slots[i].needsClear = true;
		m_slots[i].needsVoxelize = true;
		m_slots[i].simAccum = 0.0f;
		m_slots[i].simTime = 0.0f;
		m_slots[i].fuelMoisture = 0.0f;
		m_slots[i].skyExposure = 1.0f;
		m_slots[i].windShelter = 1.0f;
		m_slots[i].envProbeTimer = 0.0f;
	}
	m_activeSlotCount = 0;
	std::lock_guard<std::mutex> lock(m_emitterMtx);
	m_submittedEmitters.clear();
	m_ownedCount = 0;
	m_shockwave.active = false;
}

bool CNativeFluidFire::SubmitEmitter(u64 emitterId, const Fvector& worldPos, float radius, float intensity, u32 flags)
{
	if (emitterId == 0 || intensity <= 0.005f)
		return false;

	const float now = Device.fTimeGlobal;
	std::lock_guard<std::mutex> lock(m_emitterMtx);

	bool found = false;
	for (auto& e : m_submittedEmitters)
	{
		if (e.id == emitterId)
		{
			e.worldPos = worldPos;
			e.radius = radius;
			e.intensity = intensity;
			e.flags = flags;
			e.lastSubmitTime = now;
			found = true;
			break;
		}
	}
	if (!found && m_submittedEmitters.size() < 64)
	{
		SSubmittedEmitter e{};
		e.id = emitterId;
		e.worldPos = worldPos;
		e.jetDir.set(1.f, 0.f, 0.f);
		e.radius = radius;
		e.jetSpeed = 0.0f;
		e.intensity = intensity;
		e.flags = flags;
		e.lastSubmitTime = now;
		m_submittedEmitters.push_back(e);
	}

	if (!ps_r4_native_graphics || !ps_r4_fluid_fire || !ps_r4_fluid_fire_replace ||
		!m_readyAtomic.load(std::memory_order_relaxed))
	{
		return false;
	}

	for (u32 i = 0; i < m_ownedCount && i < MAX_SLOTS; ++i)
	{
		if (m_ownedIds[i] == emitterId)
			return true;
	}
	return false;
}

bool CNativeFluidFire::SubmitJetEmitter(u64 emitterId, const Fvector& worldPos, const Fvector& jetDir,
	float nozzleRadius, float nozzleSpeed, float intensity)
{
	if (emitterId == 0 || intensity <= 0.005f)
		return false;

	Fvector dir = jetDir;
	const float len = dir.magnitude();
	if (len > 1e-4f) dir.div(len);
	else dir.set(1.f, 0.f, 0.f);

	const float now = Device.fTimeGlobal;
	std::lock_guard<std::mutex> lock(m_emitterMtx);

	bool found = false;
	for (auto& e : m_submittedEmitters)
	{
		if (e.id == emitterId)
		{
			e.worldPos = worldPos;
			e.jetDir = dir;
			e.radius = clampr(nozzleRadius, 0.035f, 0.12f);
			e.jetSpeed = clampr(nozzleSpeed, 4.0f, 14.0f);
			e.intensity = intensity;
			e.flags = 2u;
			e.lastSubmitTime = now;
			found = true;
			break;
		}
	}
	if (!found && m_submittedEmitters.size() < 64)
	{
		SSubmittedEmitter e{};
		e.id = emitterId;
		e.worldPos = worldPos;
		e.jetDir = dir;
		e.radius = clampr(nozzleRadius, 0.035f, 0.12f);
		e.jetSpeed = clampr(nozzleSpeed, 4.0f, 14.0f);
		e.intensity = intensity;
		e.flags = 2u;
		e.lastSubmitTime = now;
		m_submittedEmitters.push_back(e);
	}

	if (!ps_r4_native_graphics || !ps_r4_fluid_fire ||
		!m_readyAtomic.load(std::memory_order_relaxed))
	{
		return false;
	}

	for (u32 i = 0; i < m_ownedCount && i < MAX_SLOTS; ++i)
	{
		if (m_ownedIds[i] == emitterId)
			return true;
	}
	return false;
}

void CNativeFluidFire::RemoveEmitter(u64 emitterId)
{
	if (emitterId == 0)
		return;

	std::lock_guard<std::mutex> lock(m_emitterMtx);
	for (size_t i = 0; i < m_submittedEmitters.size(); ++i)
	{
		if (m_submittedEmitters[i].id == emitterId)
		{
			m_submittedEmitters[i] = m_submittedEmitters.back();
			m_submittedEmitters.pop_back();
			break;
		}
	}
}

void CNativeFluidFire::PushShockwave(const Fvector& worldPos, float maxRadius, float strength)
{
	if (strength <= 0.01f)
		return;
	std::lock_guard<std::mutex> lock(m_emitterMtx);
	m_shockwave.worldPos = worldPos;
	m_shockwave.maxRadius = std::max(maxRadius, 3.0f);
	m_shockwave.strength = clampr(strength, 0.1f, 3.0f);
	m_shockwave.age = 0.0f;
	m_shockwave.active = true;
}

bool CNativeFluidFire::EnsureShaders()
{
	if (m_shadersReady)
		return true;
	if (m_initAttempted)
		return false;
	m_initAttempted = true;

	auto loadCS = [](LPCSTR fn, ID3D11ComputeShader** outCS) -> bool
	{
		ID3DBlob* blob = nullptr;
		if (!CompileFireShader(fn, "cs_5_0", nullptr, &blob))
			return false;
		const HRESULT hr = HW.pDevice->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, outCS);
		_RELEASE(blob);
		return SUCCEEDED(hr);
	};

	if (!loadCS("fluid_fire_sources.cs",     &m_csSources) ||
		!loadCS("fluid_fire_vorticity.cs",   &m_csVorticity) ||
		!loadCS("fluid_fire_confinement.cs", &m_csConfinement) ||
		!loadCS("fluid_fire_advect_sl.cs",   &m_csAdvectSL) ||
		!loadCS("fluid_fire_maccormack.cs",  &m_csMacCormack) ||
		!loadCS("fluid_fire_divergence.cs",  &m_csDivergence) ||
		!loadCS("fluid_fire_pressure_rb.cs", &m_csPressureRB) ||
		!loadCS("fluid_fire_project.cs",     &m_csProject))
	{
		Destroy();
		m_initAttempted = true;
		return false;
	}

	{
		ID3DBlob* vsBlob = nullptr;
		if (!CompileFireShader("fluid_fire_raymarch.vs", "vs_5_0", nullptr, &vsBlob) ||
			FAILED(HW.pDevice->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &m_vsRaymarch)))
		{
			_RELEASE(vsBlob);
			Destroy();
			m_initAttempted = true;
			return false;
		}
		_RELEASE(vsBlob);
	}

	{
		ID3DBlob* psBlob = nullptr;
		if (!CompileFireShader("fluid_fire_raymarch.ps", "ps_5_0", nullptr, &psBlob) ||
			FAILED(HW.pDevice->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &m_psRaymarch)))
		{
			_RELEASE(psBlob);
			Destroy();
			m_initAttempted = true;
			return false;
		}
		_RELEASE(psBlob);

		D3D_SHADER_MACRO msaaMacros[] = { { "USE_MSAA", "1" }, { nullptr, nullptr } };
		ID3DBlob* psMsaaBlob = nullptr;
		if (!CompileFireShader("fluid_fire_raymarch.ps", "ps_5_0", msaaMacros, &psMsaaBlob) ||
			FAILED(HW.pDevice->CreatePixelShader(psMsaaBlob->GetBufferPointer(), psMsaaBlob->GetBufferSize(), nullptr, &m_psRaymarchMsaa)))
		{
			_RELEASE(psMsaaBlob);
			Destroy();
			m_initAttempted = true;
			return false;
		}
		_RELEASE(psMsaaBlob);
	}

	// Constant buffer
	{
		D3D11_BUFFER_DESC bd{};
		bd.ByteWidth = (sizeof(SFluidFireCB) + 15u) & ~15u;
		bd.Usage = D3D11_USAGE_DYNAMIC;
		bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
		bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		if (FAILED(HW.pDevice->CreateBuffer(&bd, nullptr, &m_cbFrame)))
		{
			Destroy();
			m_initAttempted = true;
			return false;
		}
	}

	// Linear clamp sampler
	{
		D3D11_SAMPLER_DESC sd{};
		sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
		sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
		sd.MaxLOD = D3D11_FLOAT32_MAX;
		if (FAILED(HW.pDevice->CreateSamplerState(&sd, &m_smpLinearClamp)))
		{
			Destroy();
			m_initAttempted = true;
			return false;
		}
	}

	// Fixed-function Beer-Lambert apply states: OutRGB = Radiance + SceneRGB * Transmittance
	{
		D3D11_BLEND_DESC bd{};
		bd.RenderTarget[0].BlendEnable = TRUE;
		bd.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
		bd.RenderTarget[0].DestBlend = D3D11_BLEND_SRC_ALPHA;
		bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
		bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO;
		bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
		bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
		bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;

		D3D11_DEPTH_STENCIL_DESC dsd{};
		dsd.DepthEnable = FALSE;
		dsd.StencilEnable = FALSE;

		D3D11_RASTERIZER_DESC rsd{};
		rsd.FillMode = D3D11_FILL_SOLID;
		rsd.CullMode = D3D11_CULL_NONE;
		rsd.DepthClipEnable = FALSE;

		if (FAILED(HW.pDevice->CreateBlendState(&bd, &m_blendApply)) ||
			FAILED(HW.pDevice->CreateDepthStencilState(&dsd, &m_dsDisabled)) ||
			FAILED(HW.pDevice->CreateRasterizerState(&rsd, &m_rsNoCull)))
		{
			Destroy();
			m_initAttempted = true;
			return false;
		}
	}

	m_shadersReady = true;
	Msg("* [FLUID FIRE] Native DX11 3D Eulerian MAC Fluid Fire shaders initialized.");
	return true;
}

bool CNativeFluidFire::EnsureQualityResources(int quality)
{
	quality = clampr(quality, 0, 2);
	if (m_currentQuality == quality && m_gridW > 0)
		return true;

	ReleaseVolumeResources();

	const auto& p = kFluidPresets[quality];
	if (!CreateTex3D(p.w, p.h, p.d, DXGI_FORMAT_R16G16B16A16_FLOAT, &m_phiHatTex.tex,     &m_phiHatTex.srv,     &m_phiHatTex.uav) ||
		!CreateTex3D(p.w, p.h, p.d, DXGI_FORMAT_R16G16B16A16_FLOAT, &m_phiHat2Tex.tex,    &m_phiHat2Tex.srv,    &m_phiHat2Tex.uav) ||
		!CreateTex3D(p.w, p.h, p.d, DXGI_FORMAT_R16G16B16A16_FLOAT, &m_curlTex.tex,       &m_curlTex.srv,       &m_curlTex.uav) ||
		!CreateTex3D(p.w, p.h, p.d, DXGI_FORMAT_R16_FLOAT,          &m_divergenceTex.tex, &m_divergenceTex.srv, &m_divergenceTex.uav))
	{
		ReleaseVolumeResources();
		return false;
	}

	m_gridW = p.w;
	m_gridH = p.h;
	m_gridD = p.d;
	m_voxelSize = p.voxelSize;
	m_simHz = p.simHz;
	m_pressureIters = p.pressureIters;
	m_raymarchSteps = p.raymarchSteps;
	m_currentQuality = quality;
	m_readyAtomic.store(true, std::memory_order_relaxed);

	Msg("* [FLUID FIRE] Allocated MAC Eulerian grid %ux%ux%u (%.2f cm voxels, %.0f Hz, %u RB-GS iters, %u max steps).",
		m_gridW, m_gridH, m_gridD, m_voxelSize * 100.0f, m_simHz, m_pressureIters, m_raymarchSteps);
	return true;
}

bool CNativeFluidFire::EnsureSlotTextures(u32 slotIdx)
{
	SFluidSlot& s = m_slots[slotIdx];
	if (s.resourcesAllocated)
		return true;

	if (!CreateTex3D(m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, &s.velTex[0].tex,    &s.velTex[0].srv,    &s.velTex[0].uav) ||
		!CreateTex3D(m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, &s.velTex[1].tex,    &s.velTex[1].srv,    &s.velTex[1].uav) ||
		!CreateTex3D(m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, &s.scalarTex[0].tex, &s.scalarTex[0].srv, &s.scalarTex[0].uav) ||
		!CreateTex3D(m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, &s.scalarTex[1].tex, &s.scalarTex[1].srv, &s.scalarTex[1].uav) ||
		!CreateTex3D(m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R32_FLOAT,          &s.pressureTex.tex,  &s.pressureTex.srv,  &s.pressureTex.uav) ||
		!CreateSrvTex3D(m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R8_UNORM,        &s.solidTex.tex,     &s.solidTex.srv))
	{
		s.DestroyTextures();
		return false;
	}

	s.resourcesAllocated = true;
	s.needsClear = true;
	s.needsVoxelize = true;
	return true;
}

void CNativeFluidFire::ClearSlotTextures(SFluidSlot& slot)
{
	if (!slot.resourcesAllocated)
		return;

	const FLOAT zero4[4] = { 0.f, 0.f, 0.f, 0.f };
	const FLOAT ambient4[4] = { 0.f, 0.f, 1.f, 0.f };
	HW.pContext->ClearUnorderedAccessViewFloat(slot.velTex[0].uav, zero4);
	HW.pContext->ClearUnorderedAccessViewFloat(slot.velTex[1].uav, zero4);
	HW.pContext->ClearUnorderedAccessViewFloat(slot.scalarTex[0].uav, ambient4);
	HW.pContext->ClearUnorderedAccessViewFloat(slot.scalarTex[1].uav, ambient4);
	HW.pContext->ClearUnorderedAccessViewFloat(slot.pressureTex.uav, zero4);
	slot.velCur = 0;
	slot.scalarCur = 0;
	slot.needsClear = false;
}

void CNativeFluidFire::UploadSlotSolidVoxels(SFluidSlot& slot)
{
	if (!slot.resourcesAllocated || !slot.solidTex.tex)
		return;

	FluidFireCdb::VoxelizeSolidObstacles(
		slot.boxMin, slot.boxMax, slot.worldPos, slot.radius, slot.flags,
		m_gridW, m_gridH, m_gridD, m_voxelSize, RImplementation.b_loaded != FALSE, m_voxelScratch);

	HW.pContext->UpdateSubresource(slot.solidTex.tex, 0, nullptr, m_voxelScratch.data(), m_gridW, m_gridW * m_gridH);
	slot.needsVoxelize = false;
}

void CNativeFluidFire::UploadCB(const SFluidFireCB& cb)
{
	D3D11_MAPPED_SUBRESOURCE mapped{};
	if (SUCCEEDED(HW.pContext->Map(m_cbFrame, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
	{
		CopyMemory(mapped.pData, &cb, sizeof(cb));
		HW.pContext->Unmap(m_cbFrame, 0);
	}
}

void CNativeFluidFire::StepSlotSubstep(SFluidSlot& slot, SFluidFireCB& cb, u32 pressureIters)
{
	const u32 gx = (m_gridW + 7u) / 8u;
	const u32 gy = (m_gridH + 7u) / 8u;
	const u32 gz = (m_gridD + 3u) / 4u;
	const u32 halfW = (m_gridW + 1u) / 2u;
	const u32 gxHalf = (halfW + 7u) / 8u;
	ID3D11ShaderResourceView* solidSrv = slot.solidTex.srv;

	// Pass 1 (Phase 0): Pre-Advection Fuel/Jet Injection, Buoyancy, Sheltered Wind & Shockwave
	{
		const u32 vCur = slot.velCur;
		const u32 vNxt = 1u - vCur;
		const u32 sCur = slot.scalarCur;
		const u32 sNxt = 1u - sCur;

		cb.vPassParams.x = 0.0f;
		cb.vPassParams.y = 0.0f;
		UploadCB(cb);
		ID3D11ShaderResourceView* srvs[3] = { slot.velTex[vCur].srv, slot.scalarTex[sCur].srv, solidSrv };
		ID3D11UnorderedAccessView* uavs[2] = { slot.velTex[vNxt].uav, slot.scalarTex[sNxt].uav };
		HW.pContext->CSSetShader(m_csSources, nullptr, 0);
		HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
		HW.pContext->CSSetShaderResources(0, 3, srvs);
		HW.pContext->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
		HW.pContext->Dispatch(gx, gy, gz);
		UnbindComputeSlots();
		slot.velCur = vNxt;
		slot.scalarCur = sNxt;
	}

	// Pass 2 & 3: Vorticity curl(u) + Confinement (skipped entirely when vorticity <= 0.01)
	if (ps_r4_fluid_fire_vorticity > 0.01f)
	{
		{
			UploadCB(cb);
			ID3D11ShaderResourceView* srvs[2] = { slot.velTex[slot.velCur].srv, solidSrv };
			ID3D11UnorderedAccessView* uavs[1] = { m_curlTex.uav };
			HW.pContext->CSSetShader(m_csVorticity, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 2, srvs);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
		}
		{
			const u32 vc = slot.velCur;
			const u32 vn = 1u - vc;
			UploadCB(cb);
			ID3D11ShaderResourceView* srvs[3] = { slot.velTex[vc].srv, m_curlTex.srv, solidSrv };
			ID3D11UnorderedAccessView* uavs[1] = { slot.velTex[vn].uav };
			HW.pContext->CSSetShader(m_csConfinement, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 3, srvs);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
			slot.velCur = vn;
		}
	}

	// Pass 4A: MacCormack Advection of Scalars
	{
		const u32 sc = slot.scalarCur;
		const u32 sn = 1u - sc;

		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 0.0f;
		UploadCB(cb);
		{
			ID3D11ShaderResourceView* srvs[3] = { slot.velTex[slot.velCur].srv, slot.scalarTex[sc].srv, solidSrv };
			ID3D11UnorderedAccessView* uavs[1] = { m_phiHatTex.uav };
			HW.pContext->CSSetShader(m_csAdvectSL, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 3, srvs);
			HW.pContext->CSSetSamplers(0, 1, &m_smpLinearClamp);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
		}

		cb.vPassParams.x = -1.0f;
		cb.vPassParams.y = 0.0f;
		UploadCB(cb);
		{
			ID3D11ShaderResourceView* srvs[3] = { slot.velTex[slot.velCur].srv, m_phiHatTex.srv, solidSrv };
			ID3D11UnorderedAccessView* uavs[1] = { m_phiHat2Tex.uav };
			HW.pContext->CSSetShader(m_csAdvectSL, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 3, srvs);
			HW.pContext->CSSetSamplers(0, 1, &m_smpLinearClamp);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
		}

		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 0.0f;
		UploadCB(cb);
		{
			ID3D11ShaderResourceView* srvs[5] = {
				slot.velTex[slot.velCur].srv, slot.scalarTex[sc].srv, m_phiHatTex.srv, m_phiHat2Tex.srv, solidSrv
			};
			ID3D11UnorderedAccessView* uavs[1] = { slot.scalarTex[sn].uav };
			HW.pContext->CSSetShader(m_csMacCormack, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 5, srvs);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
		}
		slot.scalarCur = sn;
	}

	// Pass 4B: MacCormack Self-Advection of Staggered MAC Velocity
	{
		const u32 vc = slot.velCur;
		const u32 vn = 1u - vc;

		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 1.0f;
		UploadCB(cb);
		{
			ID3D11ShaderResourceView* srvs[3] = { slot.velTex[vc].srv, slot.velTex[vc].srv, solidSrv };
			ID3D11UnorderedAccessView* uavs[1] = { m_phiHatTex.uav };
			HW.pContext->CSSetShader(m_csAdvectSL, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 3, srvs);
			HW.pContext->CSSetSamplers(0, 1, &m_smpLinearClamp);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
		}

		cb.vPassParams.x = -1.0f;
		cb.vPassParams.y = 1.0f;
		UploadCB(cb);
		{
			ID3D11ShaderResourceView* srvs[3] = { slot.velTex[vc].srv, m_phiHatTex.srv, solidSrv };
			ID3D11UnorderedAccessView* uavs[1] = { m_phiHat2Tex.uav };
			HW.pContext->CSSetShader(m_csAdvectSL, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 3, srvs);
			HW.pContext->CSSetSamplers(0, 1, &m_smpLinearClamp);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
		}

		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 1.0f;
		UploadCB(cb);
		{
			ID3D11ShaderResourceView* srvs[5] = {
				slot.velTex[vc].srv, slot.velTex[vc].srv, m_phiHatTex.srv, m_phiHat2Tex.srv, solidSrv
			};
			ID3D11UnorderedAccessView* uavs[1] = { slot.velTex[vn].uav };
			HW.pContext->CSSetShader(m_csMacCormack, nullptr, 0);
			HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
			HW.pContext->CSSetShaderResources(0, 5, srvs);
			HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			HW.pContext->Dispatch(gx, gy, gz);
			UnbindComputeSlots();
		}
		slot.velCur = vn;
	}

	// Pass 5 (Phase 1): Post-Advection Oxygen-Limited Combustion, Cooling & Zero-Lag Thermal Expansion
	{
		const u32 vCur = slot.velCur;
		const u32 vNxt = 1u - vCur;
		const u32 sCur = slot.scalarCur;
		const u32 sNxt = 1u - sCur;

		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 0.0f;
		UploadCB(cb);
		ID3D11ShaderResourceView* srvs[3] = { slot.velTex[vCur].srv, slot.scalarTex[sCur].srv, solidSrv };
		ID3D11UnorderedAccessView* uavs[2] = { slot.velTex[vNxt].uav, slot.scalarTex[sNxt].uav };
		HW.pContext->CSSetShader(m_csSources, nullptr, 0);
		HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
		HW.pContext->CSSetShaderResources(0, 3, srvs);
		HW.pContext->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
		HW.pContext->Dispatch(gx, gy, gz);
		UnbindComputeSlots();
		slot.velCur = vNxt;
		slot.scalarCur = sNxt;
	}

	// Pass 6: Compact MAC Divergence minus Zero-Lag Thermal Expansion
	{
		UploadCB(cb);
		ID3D11ShaderResourceView* srvs[2] = { slot.velTex[slot.velCur].srv, solidSrv };
		ID3D11UnorderedAccessView* uavs[1] = { m_divergenceTex.uav };
		HW.pContext->CSSetShader(m_csDivergence, nullptr, 0);
		HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
		HW.pContext->CSSetShaderResources(0, 2, srvs);
		HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
		HW.pContext->Dispatch(gx, gy, gz);
		UnbindComputeSlots();
	}

	// Pass 7: In-Place Red-Black Gauss-Seidel SOR Pressure Solver (MAC + exact Neumann solid divisor)
	{
		ID3D11ShaderResourceView* srvs[2] = { m_divergenceTex.srv, solidSrv };
		ID3D11UnorderedAccessView* uavs[1] = { slot.pressureTex.uav };
		HW.pContext->CSSetShader(m_csPressureRB, nullptr, 0);
		HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
		HW.pContext->CSSetShaderResources(0, 2, srvs);
		HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
		cb.vPassParams.y = 1.35f;

		for (u32 iter = 0; iter < pressureIters; ++iter)
		{
			cb.vPassParams.x = 0.0f;
			UploadCB(cb);
			HW.pContext->Dispatch(gxHalf, gy, gz);

			cb.vPassParams.x = 1.0f;
			UploadCB(cb);
			HW.pContext->Dispatch(gxHalf, gy, gz);
		}
		UnbindComputeSlots();
	}

	// Pass 8: Compact MAC Face Pressure Gradient Subtraction -> vel[next]
	{
		const u32 vc = slot.velCur;
		const u32 vn = 1u - vc;
		UploadCB(cb);
		ID3D11ShaderResourceView* srvs[3] = { slot.velTex[vc].srv, slot.pressureTex.srv, solidSrv };
		ID3D11UnorderedAccessView* uavs[1] = { slot.velTex[vn].uav };
		HW.pContext->CSSetShader(m_csProject, nullptr, 0);
		HW.pContext->CSSetConstantBuffers(0, 1, &m_cbFrame);
		HW.pContext->CSSetShaderResources(0, 3, srvs);
		HW.pContext->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
		HW.pContext->Dispatch(gx, gy, gz);
		UnbindComputeSlots();
		slot.velCur = vn;
	}
}

void CNativeFluidFire::UpdateSimulation(const Fvector& camPos, float frameDt)
{
	m_activeSlotCount = 0;

	if (!ps_r4_native_graphics || !ps_r4_fluid_fire)
	{
		if (m_gridW > 0 || m_currentQuality >= 0)
		{
			ReleaseVolumeResources();
		}
		else
		{
			std::lock_guard<std::mutex> lock(m_emitterMtx);
			m_ownedCount = 0;
		}
		return;
	}

	if (!EnsureShaders() || !EnsureQualityResources(ps_r4_fluid_fire_quality))
		return;

	const bool onRT = CRenderThread::IsOnRenderThread();
	const float gameNow = Device.fTimeGlobal;
	const float dtClamped = clampr(frameDt, 0.0f, 0.05f);
	const float maxRange = clampr(ps_r4_fluid_fire_range, 10.0f, 80.0f);
	const float maxRangeSq = maxRange * maxRange;

	// Capture RT-safe wind, rain & smoke ambient from frozen Device.m_rt_env (avoids CurrentEnv TOCTOU)
	Fvector worldWind{ 0.f, 0.f, 0.f };
	float rainDensity = 0.0f;
	if (Device.m_rt_env.valid)
	{
		const auto& rtEnv = Device.m_rt_env;
		const float windStr = clampr(rtEnv.wind_velocity * 0.0022f, 0.0f, 2.2f);
		worldWind.set(std::sin(rtEnv.wind_direction) * windStr, 0.0f, std::cos(rtEnv.wind_direction) * windStr);
		rainDensity = clampr(rtEnv.rain_density, 0.0f, 1.0f);
		m_cachedSmokeAmbient = ComputeLinearSmokeAmbient(
			rtEnv.ambient.x, rtEnv.ambient.y, rtEnv.ambient.z,
			rtEnv.hemi_color.x, rtEnv.hemi_color.y, rtEnv.hemi_color.z);
	}
	else if (g_pGamePersistent)
	{
		const auto& env = g_pGamePersistent->Environment();
		if (const auto* desc = env.CurrentEnv)
		{
			const float windStr = clampr(desc->wind_velocity * 0.0022f, 0.0f, 2.2f);
			worldWind.set(std::sin(desc->wind_direction) * windStr, 0.0f, std::cos(desc->wind_direction) * windStr);
			rainDensity = clampr(desc->rain_density, 0.0f, 1.0f);
			m_cachedSmokeAmbient = ComputeLinearSmokeAmbient(
				desc->ambient.x, desc->ambient.y, desc->ambient.z,
				desc->hemi_color.x, desc->hemi_color.y, desc->hemi_color.z);
		}
	}
	m_cachedRainDensity = rainDensity;

	const u32 presetMax = kFluidPresets[m_currentQuality].maxSlots;
	const u32 maxAllowed = std::min<u32>(MAX_SLOTS, std::min<u32>(presetMax, u32(clampr(ps_r4_fluid_fire_max_volumes, 1, int(MAX_SLOTS)))));

	struct SCandidate
	{
		SSubmittedEmitter em;
		float distSq;
		bool  alreadyOwned;
	};
	std::vector<SCandidate> candidates;
	SShockwaveEvent shock{};

	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_submittedEmitters.erase(
			std::remove_if(m_submittedEmitters.begin(), m_submittedEmitters.end(),
				[gameNow](const SSubmittedEmitter& e) { return (gameNow - e.lastSubmitTime) > 1.25f || e.lastSubmitTime > gameNow + 1.0f; }),
			m_submittedEmitters.end());

		candidates.reserve(m_submittedEmitters.size() + 1u);
		for (const auto& e : m_submittedEmitters)
		{
			const float dSq = camPos.distance_to_sqr(e.worldPos);
			if (dSq <= maxRangeSq)
			{
				bool owned = false;
				for (u32 s = 0; s < MAX_SLOTS; ++s)
				{
					if (m_slots[s].active && m_slots[s].emitterId == e.id)
					{
						owned = true;
						break;
					}
				}
				candidates.push_back({ e, dSq, owned });
			}
		}

		if (m_shockwave.active)
		{
			m_shockwave.age += dtClamped;
			if (m_shockwave.age > 0.35f)
				m_shockwave.active = false;
			else
				shock = m_shockwave;
		}
	}

	// Optional debug pressurized gas jet spawned 3.2 m in front of camera
	if (ps_r4_fluid_fire_test_jet != 0)
	{
		Fvector fwd = onRT ? Device.m_rt_view.vCameraDirection : Device.vCameraDirection;
		fwd.y = 0.0f;
		if (fwd.magnitude() > 1e-4f) fwd.normalize();
		else fwd.set(0.f, 0.f, 1.f);
		Fvector right{ fwd.z, 0.0f, -fwd.x };
		if (right.magnitude() > 1e-4f) right.normalize();
		else right.set(1.f, 0.f, 0.f);

		SSubmittedEmitter jet{};
		jet.id = kTestJetEmitterId;
		jet.worldPos.mad(camPos, fwd, 3.2f);
		jet.worldPos.y -= 0.45f;
		jet.jetDir = right;
		jet.radius = 0.055f;
		jet.jetSpeed = 8.5f;
		jet.intensity = 1.0f;
		jet.flags = 2u;
		candidates.push_back({ jet, 0.01f, true });
	}

	if (candidates.empty())
	{
		for (u32 s = 0; s < MAX_SLOTS; ++s)
		{
			m_slots[s].active = false;
			m_slots[s].emitterId = 0;
		}
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_ownedCount = 0;
		return;
	}

	std::sort(candidates.begin(), candidates.end(), [](const SCandidate& a, const SCandidate& b)
	{
		const float scoreA = a.distSq * (a.alreadyOwned ? 0.85f : 1.0f);
		const float scoreB = b.distSq * (b.alreadyOwned ? 0.85f : 1.0f);
		return scoreA < scoreB;
	});
	if (candidates.size() > maxAllowed)
		candidates.resize(maxAllowed);

	bool slotKept[MAX_SLOTS]{};
	bool candAssigned[MAX_SLOTS]{};
	for (size_t ci = 0; ci < candidates.size(); ++ci)
	{
		for (u32 s = 0; s < maxAllowed; ++s)
		{
			if (m_slots[s].active && m_slots[s].emitterId == candidates[ci].em.id)
			{
				slotKept[s] = true;
				candAssigned[ci] = true;
				break;
			}
		}
	}
	for (u32 s = 0; s < MAX_SLOTS; ++s)
	{
		if (s >= maxAllowed || !slotKept[s])
		{
			m_slots[s].active = false;
			m_slots[s].emitterId = 0;
			m_slots[s].needsClear = true;
			m_slots[s].needsVoxelize = true;
			m_slots[s].simAccum = 0.0f;
		}
	}

	const float boxW = float(m_gridW) * m_voxelSize;
	const float boxH = float(m_gridH) * m_voxelSize;
	const float boxD = float(m_gridD) * m_voxelSize;

	for (size_t ci = 0; ci < candidates.size(); ++ci)
	{
		u32 slotIdx = u32(-1);
		if (candAssigned[ci])
		{
			for (u32 s = 0; s < maxAllowed; ++s)
			{
				if (m_slots[s].active && m_slots[s].emitterId == candidates[ci].em.id)
				{
					slotIdx = s;
					break;
				}
			}
		}
		else
		{
			for (u32 s = 0; s < maxAllowed; ++s)
			{
				if (!m_slots[s].active)
				{
					slotIdx = s;
					break;
				}
			}
		}
		if (slotIdx == u32(-1))
			continue;
		if (!EnsureSlotTextures(slotIdx))
			continue;

		SFluidSlot& sl = m_slots[slotIdx];
		const auto& em = candidates[ci].em;
		const bool isJet = ((em.flags & 2u) != 0u);
		const bool movedFar = sl.active && sl.worldPos.distance_to_sqr(em.worldPos) > (isJet ? 1.5f : 0.25f);
		const bool newlyAssigned = (!sl.active || sl.emitterId != em.id || movedFar);
		if (newlyAssigned)
		{
			sl.needsClear = true;
			sl.needsVoxelize = true;
			sl.simAccum = 0.0f;
			sl.simTime = 0.0f;
			sl.envProbeTimer = 0.0f;
			sl.barrelProbed = false;
			sl.barrelWallRadius = 0.0f;
			if (!sl.active || sl.emitterId != em.id)
				sl.fuelMoisture = 0.0f;
		}

		sl.active = true;
		sl.emitterId = em.id;
		sl.worldPos = em.worldPos;
		sl.jetDir = em.jetDir;
		sl.radius = em.radius;
		sl.jetSpeed = em.jetSpeed;
		sl.intensity = em.intensity;
		sl.flags = em.flags;
		sl.distSq = candidates[ci].distSq;
		sl.seed = HashIdToSeed(em.id);

		if (!isJet && !sl.barrelProbed)
		{
			sl.barrelProbed = FluidFireCdb::DetectBarrelWall(
				sl.worldPos, RImplementation.b_loaded != FALSE, sl.barrelWallRadius);
			if (sl.barrelWallRadius > 0.0f)
			{
				// The barrel flag moves the grid, so restart this fire on it
				sl.needsClear = true;
				sl.needsVoxelize = true;
				Msg("* [FLUID FIRE] Drum detected at [%.1f %.1f %.1f], wall radius %.2f m.",
					sl.worldPos.x, sl.worldPos.y, sl.worldPos.z, sl.barrelWallRadius);
			}
		}
		if (!isJet && sl.barrelWallRadius > 0.0f)
		{
			// The shader fire bed is 0.70 * radius for barrels, which keeps it clear of the drum wall
			sl.flags |= 1u;
			sl.radius = clampr((sl.barrelWallRadius - 0.05f) / 0.80f, 0.22f, 0.55f);
		}

		const float ySink = isJet ? (0.24f * boxH) : ((sl.flags & 1u) ? 0.16f : 0.10f);
		sl.boxMin.set(em.worldPos.x - boxW * 0.5f, em.worldPos.y - ySink, em.worldPos.z - boxD * 0.5f);
		sl.boxMax.set(em.worldPos.x + boxW * 0.5f, sl.boxMin.y + boxH, em.worldPos.z + boxD * 0.5f);

		const float dist = std::sqrt(sl.distSq);
		const float fadeStart = maxRange * 0.78f;
		sl.distanceFade = 1.0f - clampr((dist - fadeStart) / std::max(maxRange - fadeStart, 1.0f), 0.0f, 1.0f);

		sl.envProbeTimer -= dtClamped;
		if (newlyAssigned || sl.envProbeTimer <= 0.0f)
		{
			FluidFireCdb::ProbeEnvironmentShelter(
				sl.worldPos, worldWind, RImplementation.b_loaded != FALSE,
				sl.skyExposure, sl.windShelter);
			sl.envProbeTimer = 0.50f;
		}

		if (!isJet)
		{
			const float barrelLip = (sl.flags & 1u) ? 0.85f : 1.0f;
			const float effRain = rainDensity * sl.skyExposure * barrelLip;
			const float wetRate = effRain * 0.042f;
			const float dryRate = (0.014f + 0.032f * sl.intensity) * (1.0f - effRain * 0.85f);
			sl.fuelMoisture = clampr(sl.fuelMoisture + (wetRate - dryRate) * dtClamped, 0.0f, 1.0f);
		}
		else
		{
			sl.fuelMoisture = 0.0f;
		}
	}

	u32 ownedN = 0;
	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		for (u32 s = 0; s < maxAllowed; ++s)
		{
			if (m_slots[s].active && m_slots[s].resourcesAllocated)
				m_ownedIds[ownedN++] = m_slots[s].emitterId;
		}
		m_ownedCount = ownedN;
	}
	m_activeSlotCount = ownedN;

	if (m_activeSlotCount == 0)
		return;

	const float baseDtSim = 1.0f / std::max(m_simHz, 30.0f);
	u32 slotSubsteps[MAX_SLOTS]{};
	u32 totalSubsteps = 0;
	bool anyNeedsPrep = false;

	for (u32 s = 0; s < maxAllowed; ++s)
	{
		SFluidSlot& slot = m_slots[s];
		if (!slot.active || !slot.resourcesAllocated)
			continue;

		const bool isDistant = (slot.distSq > 484.0f);
		const float slotDt = isDistant ? (baseDtSim * 2.0f) : baseDtSim;
		const u32 slotCap  = isDistant ? 2u : 3u;
		slot.stepDt = slotDt;

		if (slot.needsClear || slot.needsVoxelize)
			anyNeedsPrep = true;

		if (slot.needsClear)
			slot.simAccum = std::max(slot.simAccum, slotDt * 2.0f);
		else
			slot.simAccum += dtClamped;

		u32 substeps = 0;
		while (slot.simAccum >= slotDt && substeps < slotCap)
		{
			slot.simAccum -= slotDt;
			++substeps;
		}
		if (slot.simAccum > slotDt * 2.0f)
			slot.simAccum = slotDt;

		slotSubsteps[s] = substeps;
		totalSubsteps += substeps;
	}

	if (totalSubsteps == 0 && !anyNeedsPrep)
	{
		m_frameCounter++;
		return;
	}

	PIX_EVENT(FLUID_FIRE_SIM);

	ID3D11RenderTargetView* nullRtv = nullptr;
	HW.pContext->OMSetRenderTargets(1, &nullRtv, nullptr);

	const float buoyancyScale  = clampr(ps_r4_fluid_fire_buoyancy, 0.0f, 15.0f);
	const float expansionScale = clampr(ps_r4_fluid_fire_expansion, 0.0f, 4.0f);

	for (u32 s = 0; s < maxAllowed; ++s)
	{
		SFluidSlot& slot = m_slots[s];
		if (!slot.active || !slot.resourcesAllocated)
			continue;

		if (slot.needsClear)
			ClearSlotTextures(slot);
		if (slot.needsVoxelize)
			UploadSlotSolidVoxels(slot);

		const u32 substeps = slotSubsteps[s];
		if (substeps == 0)
			continue;

		const bool isJet = ((slot.flags & 2u) != 0u);
		const Fvector shelteredWind{
			worldWind.x * slot.windShelter,
			0.0f,
			worldWind.z * slot.windShelter
		};

		SFluidFireCB cb{};
		cb.mInvViewProj = Fidentity;
		cb.mViewProj = Fidentity;
		cb.vGridDim.set(float(m_gridW), float(m_gridH), float(m_gridD), m_voxelSize);
		cb.vInvGridDim.set(1.0f / float(m_gridW), 1.0f / float(m_gridH), 1.0f / float(m_gridD), 1.0f / m_voxelSize);
		cb.vBoxMin.set(slot.boxMin.x, slot.boxMin.y, slot.boxMin.z, slot.intensity);
		cb.vBoxMax.set(slot.boxMax.x, slot.boxMax.y, slot.boxMax.z, slot.radius);
		cb.vSimParams.set(slot.stepDt, slot.simTime, clampr(ps_r4_fluid_fire_vorticity, 0.0f, 12.0f), buoyancyScale);
		cb.vCombustParams.set(5.6f, 3.15f, 0.42f, 0.78f);
		cb.vWindRain.set(shelteredWind.x, shelteredWind.y, shelteredWind.z, slot.fuelMoisture);
		cb.vPassParams.set(0.0f, 0.0f, float(slot.flags), slot.seed);
		cb.vJetParams.set(slot.jetDir.x, slot.jetDir.y, slot.jetDir.z, slot.jetSpeed);
		cb.vExtraParams.set(
			expansionScale,
			rainDensity * slot.skyExposure,
			float(ps_r4_fluid_fire_debug),
			isJet ? 18.0f : 12.0f);

		if (shock.active)
		{
			const float d2 = slot.worldPos.distance_to_sqr(shock.worldPos);
			if (d2 < shock.maxRadius * shock.maxRadius)
			{
				const float falloff = 1.0f - std::sqrt(d2) / shock.maxRadius;
				const Fvector uvw{
					(shock.worldPos.x - slot.boxMin.x) / std::max(boxW, 1e-3f),
					(shock.worldPos.y - slot.boxMin.y) / std::max(boxH, 1e-3f),
					(shock.worldPos.z - slot.boxMin.z) / std::max(boxD, 1e-3f)
				};
				cb.vDisturbPos.set(uvw.x, uvw.y, uvw.z, shock.strength * falloff);
			}
		}

		const u32 slotPressureIters = (slot.distSq > 484.0f) ? std::max(m_pressureIters / 2u, 4u) : m_pressureIters;

		for (u32 step = 0; step < substeps; ++step)
		{
			slot.simTime += slot.stepDt;
			cb.vSimParams.y = slot.simTime;
			StepSlotSubstep(slot, cb, slotPressureIters);
		}
	}

	RCache.MarkRTDirty();
	m_frameCounter++;
}

void CNativeFluidFire::ReleaseFlameMask()
{
	_RELEASE(m_flameMaskSrv);
	_RELEASE(m_flameMaskRtv);
	_RELEASE(m_flameMaskTex);
	m_flameMaskW = m_flameMaskH = 0;
	m_flameMaskValid = false;
}

bool CNativeFluidFire::EnsureFlameMask(u32 width, u32 height)
{
	if (m_flameMaskTex && m_flameMaskW == width && m_flameMaskH == height)
		return true;
	ReleaseFlameMask();
	if (!width || !height)
		return false;

	D3D11_TEXTURE2D_DESC td{};
	td.Width = width;
	td.Height = height;
	td.MipLevels = 1;
	td.ArraySize = 1;
	td.Format = DXGI_FORMAT_R8_UNORM;
	td.SampleDesc.Count = 1;
	td.Usage = D3D11_USAGE_DEFAULT;
	td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
	if (FAILED(HW.pDevice->CreateTexture2D(&td, nullptr, &m_flameMaskTex)) ||
		FAILED(HW.pDevice->CreateRenderTargetView(m_flameMaskTex, nullptr, &m_flameMaskRtv)) ||
		FAILED(HW.pDevice->CreateShaderResourceView(m_flameMaskTex, nullptr, &m_flameMaskSrv)))
	{
		ReleaseFlameMask();
		return false;
	}
	m_flameMaskW = width;
	m_flameMaskH = height;
	return true;
}

void CNativeFluidFire::RenderToScene(
	ID3D11RenderTargetView* targetRtv,
	ID3D11ShaderResourceView* posSrv,
	ID3D11ShaderResourceView* tonemapSrv,
	u32 width, u32 height,
	bool msaa,
	bool isFp16Target,
	const Fmatrix& invViewProj,
	const Fmatrix& viewProj,
	const Fvector& camPos,
	const Fvector& camDir,
	bool writeFlameMask)
{
	if (writeFlameMask)
		m_flameMaskValid = false;

	if (!ps_r4_native_graphics || !ps_r4_fluid_fire || m_activeSlotCount == 0 ||
		!targetRtv || !posSrv || !tonemapSrv || !m_vsRaymarch || !m_psRaymarch)
	{
		return;
	}

	u32 drawOrder[MAX_SLOTS];
	float drawDistSq[MAX_SLOTS];
	u32 drawCount = 0;

	for (u32 s = 0; s < MAX_SLOTS; ++s)
	{
		const SFluidSlot& slot = m_slots[s];
		if (!slot.active || !slot.resourcesAllocated || slot.distanceFade <= 0.001f)
			continue;
		if (!IsAabbPotentiallyVisible(slot.boxMin, slot.boxMax, viewProj))
			continue;

		drawOrder[drawCount] = s;
		drawDistSq[drawCount] = camPos.distance_to_sqr(slot.worldPos);
		++drawCount;
	}

	if (drawCount == 0)
		return;

	for (u32 i = 1; i < drawCount; ++i)
	{
		const u32 keyIdx = drawOrder[i];
		const float keyDist = drawDistSq[i];
		u32 j = i;
		while (j > 0 && drawDistSq[j - 1] < keyDist)
		{
			drawOrder[j] = drawOrder[j - 1];
			drawDistSq[j] = drawDistSq[j - 1];
			--j;
		}
		drawOrder[j] = keyIdx;
		drawDistSq[j] = keyDist;
	}

	PIX_EVENT(FLUID_FIRE_RAYMARCH);

	SNativePassStateGuard stateGuard(HW.pContext, 4u, true);

	D3D11_VIEWPORT vp{};
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = float(width);
	vp.Height = float(height);
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	HW.pContext->RSSetViewports(1, &vp);

	// The mask must match the scene target's size and sample count, so MSAA goes without it
	ID3D11RenderTargetView* rtvs[2] = { targetRtv, nullptr };
	if (writeFlameMask && !msaa && EnsureFlameMask(width, height))
	{
		const FLOAT zero[4] = { 0.f, 0.f, 0.f, 0.f };
		HW.pContext->ClearRenderTargetView(m_flameMaskRtv, zero);
		rtvs[1] = m_flameMaskRtv;
		m_flameMaskValid = true;
	}
	HW.pContext->OMSetRenderTargets(rtvs[1] ? 2 : 1, rtvs, nullptr);
	const FLOAT blendFactor[4] = { 0.f, 0.f, 0.f, 0.f };
	HW.pContext->OMSetBlendState(m_blendApply, blendFactor, 0xffffffff);
	HW.pContext->OMSetDepthStencilState(m_dsDisabled, 0);
	HW.pContext->RSSetState(m_rsNoCull);

	HW.pContext->IASetInputLayout(nullptr);
	HW.pContext->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

	HW.pContext->VSSetShader(m_vsRaymarch, nullptr, 0);
	HW.pContext->GSSetShader(nullptr, nullptr, 0);
	HW.pContext->HSSetShader(nullptr, nullptr, 0);
	HW.pContext->DSSetShader(nullptr, nullptr, 0);
	HW.pContext->PSSetShader(msaa ? m_psRaymarchMsaa : m_psRaymarch, nullptr, 0);
	HW.pContext->PSSetConstantBuffers(0, 1, &m_cbFrame);
	HW.pContext->PSSetSamplers(0, 1, &m_smpLinearClamp);

	const float emisScale = 3.8f * clampr(ps_r4_fluid_fire_intensity, 0.25f, 3.0f);

	for (u32 di = 0; di < drawCount; ++di)
	{
		SFluidSlot& slot = m_slots[drawOrder[di]];

		SFluidFireCB cb{};
		cb.mInvViewProj = invViewProj;
		cb.mViewProj = viewProj;
		cb.vGridDim.set(float(m_gridW), float(m_gridH), float(m_gridD), m_voxelSize);
		cb.vInvGridDim.set(1.0f / float(m_gridW), 1.0f / float(m_gridH), 1.0f / float(m_gridD), 1.0f / m_voxelSize);
		cb.vBoxMin.set(slot.boxMin.x, slot.boxMin.y, slot.boxMin.z, slot.intensity);
		cb.vBoxMax.set(slot.boxMax.x, slot.boxMax.y, slot.boxMax.z, slot.radius);
		cb.vSimParams.set(slot.stepDt, slot.simTime,
			clampr(ps_r4_fluid_fire_vorticity, 0.0f, 12.0f),
			clampr(ps_r4_fluid_fire_buoyancy, 0.0f, 15.0f));
		cb.vPassParams.set(isFp16Target ? 1.0f : 0.0f, 0.0f, float(slot.flags), slot.seed);
		cb.vCameraPos.set(camPos.x, camPos.y, camPos.z, slot.distanceFade);
		cb.vCameraDir.set(camDir.x, camDir.y, camDir.z, float(m_raymarchSteps));
		cb.vScreenParams.set(float(width), float(height),
			width ? (1.0f / float(width)) : 0.0f, height ? (1.0f / float(height)) : 0.0f);
		cb.vRenderParams.set(emisScale, 4.6f, 1.65f, float(m_frameCounter & 63u));
		cb.vAmbientSun.set(m_cachedSmokeAmbient.x, m_cachedSmokeAmbient.y, m_cachedSmokeAmbient.z, 2.0f);
		cb.vJetParams.set(slot.jetDir.x, slot.jetDir.y, slot.jetDir.z, slot.jetSpeed);
		cb.vExtraParams.set(
			clampr(ps_r4_fluid_fire_expansion, 0.0f, 4.0f),
			m_cachedRainDensity * slot.skyExposure,
			float(ps_r4_fluid_fire_debug),
			(slot.flags & 2u) ? 18.0f : 12.0f);

		UploadCB(cb);

		ID3D11ShaderResourceView* srvs[4] = {
			slot.scalarTex[slot.scalarCur].srv, posSrv, tonemapSrv, slot.solidTex.srv
		};
		HW.pContext->PSSetShaderResources(0, 4, srvs);
		HW.pContext->Draw(3, 0);
	}
}
