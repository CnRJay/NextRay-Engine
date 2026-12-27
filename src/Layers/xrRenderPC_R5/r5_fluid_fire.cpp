#include "stdafx.h"
#include "r5_fluid_fire.h"
#include "r5.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRender/xrRender_console.h"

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

	// Quality tiers:
	//   Low    (0): 48 x 80  x 48 (184,320 cells, 2.50 cm)  @ 60 Hz, 8  RB-GS iters
	//   Medium (1): 64 x 112 x 64 (458,752 cells, 1.875 cm) @ 75 Hz, 12 RB-GS iters
	//   High   (2): 80 x 144 x 80 (921,600 cells, 1.50 cm)  @ 90 Hz, 16 RB-GS iters
	static constexpr SFluidQualityPreset kFluidPresets[3] = {
		{ 48u,  80u, 48u, 0.02500f, 60.0f,  8u, 56u, 2u },
		{ 64u, 112u, 64u, 0.01875f, 75.0f, 12u, 72u, 3u },
		{ 80u, 144u, 80u, 0.01500f, 90.0f, 16u, 96u, 4u },
	};

	inline float HashIdToSeed(u64 id)
	{
		u64 h = id ^ (id >> 33);
		h *= 0xff51afd7ed558ccdULL;
		h ^= (h >> 33);
		return float(h & 0xFFFFu) / 65535.0f;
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
		// Never side-cull a campfire straddling or immediately beside the camera near plane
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
	m_gridW = m_gridH = m_gridD = 0;
	m_currentQuality = -1;
	m_activeSlotCount = 0;
	m_totalSubsteps = 0;
	m_anyNeedsClear = false;
	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_ownedCount = 0;
	}
	m_readyAtomic.store(false, std::memory_order_relaxed);
}

void CNativeFluidFire::Destroy()
{
	ReleaseVolumeResources();

	m_csSources.reset();
	m_csVorticity.reset();
	m_csConfinement.reset();
	m_csAdvectSL.reset();
	m_csMacCormack.reset();
	m_csDivergence.reset();
	m_csPressureRB.reset();
	m_csProject.reset();
	m_vsRaymarch.reset();
	m_psRaymarch.reset();

	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_submittedEmitters.clear();
		m_ownedCount = 0;
		m_shockwave.active = false;
	}

	m_shadersReady = false;
	m_initAttempted = false;
	m_preparedFrameId = u32(-1);
	m_readyAtomic.store(false, std::memory_order_relaxed);
}

void CNativeFluidFire::ResetSimulation()
{
	for (u32 i = 0; i < MAX_SLOTS; ++i)
	{
		m_slots[i].active = false;
		m_slots[i].emitterId = 0;
		m_slots[i].needsClear = true;
		m_slots[i].simAccum = 0.0f;
		m_slotSubsteps[i] = 0;
	}
	m_activeSlotCount = 0;
	m_totalSubsteps = 0;
	m_anyNeedsClear = false;
	m_preparedFrameId = u32(-1);
	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_submittedEmitters.clear();
		m_ownedCount = 0;
		m_shockwave.active = false;
	}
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
		e.radius = radius;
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

	using xrDX12::EShaderStage;
	using xrDX12::NativePass::CompileShader;

	m_csSources     = CompileShader("fluid_fire_sources.cs",     EShaderStage::Compute);
	m_csVorticity   = CompileShader("fluid_fire_vorticity.cs",   EShaderStage::Compute);
	m_csConfinement = CompileShader("fluid_fire_confinement.cs", EShaderStage::Compute);
	m_csAdvectSL    = CompileShader("fluid_fire_advect_sl.cs",   EShaderStage::Compute);
	m_csMacCormack  = CompileShader("fluid_fire_maccormack.cs",  EShaderStage::Compute);
	m_csDivergence  = CompileShader("fluid_fire_divergence.cs",  EShaderStage::Compute);
	m_csPressureRB  = CompileShader("fluid_fire_pressure_rb.cs", EShaderStage::Compute);
	m_csProject     = CompileShader("fluid_fire_project.cs",     EShaderStage::Compute);
	m_vsRaymarch    = CompileShader("fluid_fire_raymarch.vs",    EShaderStage::Vertex);
	m_psRaymarch    = CompileShader("fluid_fire_raymarch.ps",    EShaderStage::Pixel);

	if (!m_csSources || !m_csVorticity || !m_csConfinement || !m_csAdvectSL ||
		!m_csMacCormack || !m_csDivergence || !m_csPressureRB || !m_csProject ||
		!m_vsRaymarch || !m_psRaymarch)
	{
		Msg("! [DX12 FLUID FIRE] Failed to compile one or more Eulerian fire shaders.");
		return false;
	}

	m_shadersReady = true;
	Msg("* [DX12 FLUID FIRE] 3D Eulerian GPU Fluid Fire shaders compiled.");
	return true;
}

bool CNativeFluidFire::EnsureQualityResources(int quality)
{
	quality = clampr(quality, 0, 2);
	if (m_currentQuality == quality && m_gridW > 0)
		return true;

	ReleaseVolumeResources();

	const auto& p = kFluidPresets[quality];
	if (!m_phiHatTex.Create("r5_ff_phihat",     p.w, p.h, p.d, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
		!m_phiHat2Tex.Create("r5_ff_phihat2",   p.w, p.h, p.d, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
		!m_curlTex.Create("r5_ff_curl",         p.w, p.h, p.d, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
		!m_divergenceTex.Create("r5_ff_div",    p.w, p.h, p.d, DXGI_FORMAT_R16_FLOAT,          true))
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

	Msg("* [DX12 FLUID FIRE] Initialized Eulerian grid %ux%ux%u (%.1f cm voxels, %.0f Hz, %u RB-GS iters).",
		m_gridW, m_gridH, m_gridD, m_voxelSize * 100.0f, m_simHz, m_pressureIters);
	return true;
}

bool CNativeFluidFire::EnsureSlotTextures(u32 slotIdx)
{
	SFluidSlot& s = m_slots[slotIdx];
	if (s.resourcesAllocated)
		return true;

	char nameBuf[64];
	xr_sprintf(nameBuf, "r5_ff_vel0_%u", slotIdx);
	if (!s.velTex[0].Create(nameBuf, m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, true))
		return false;
	xr_sprintf(nameBuf, "r5_ff_vel1_%u", slotIdx);
	if (!s.velTex[1].Create(nameBuf, m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, true))
	{
		s.DestroyTextures();
		return false;
	}
	xr_sprintf(nameBuf, "r5_ff_sc0_%u", slotIdx);
	if (!s.scalarTex[0].Create(nameBuf, m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, true))
	{
		s.DestroyTextures();
		return false;
	}
	xr_sprintf(nameBuf, "r5_ff_sc1_%u", slotIdx);
	if (!s.scalarTex[1].Create(nameBuf, m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R16G16B16A16_FLOAT, true))
	{
		s.DestroyTextures();
		return false;
	}
	// R32_FLOAT is universally guaranteed for in-place typed UAV load+store in Red-Black Gauss-Seidel
	xr_sprintf(nameBuf, "r5_ff_pres_%u", slotIdx);
	if (!s.pressureTex.Create(nameBuf, m_gridW, m_gridH, m_gridD, DXGI_FORMAT_R32_FLOAT, true))
	{
		s.DestroyTextures();
		return false;
	}

	s.resourcesAllocated = true;
	s.needsClear = true;
	return true;
}

void CNativeFluidFire::ClearSlotTextures(SFluidSlot& slot, ID3D12GraphicsCommandList* cmd)
{
	if (!cmd || !slot.resourcesAllocated)
		return;

	slot.velTex[0].ClearUavFloat(cmd, 0.f, 0.f, 0.f, 0.f);
	slot.velTex[1].ClearUavFloat(cmd, 0.f, 0.f, 0.f, 0.f);
	// Ambient air initialization: T = 0, fuel = 0, oxygen = 1.0, soot = 0
	slot.scalarTex[0].ClearUavFloat(cmd, 0.f, 0.f, 1.f, 0.f);
	slot.scalarTex[1].ClearUavFloat(cmd, 0.f, 0.f, 1.f, 0.f);
	slot.pressureTex.ClearUavFloat(cmd, 0.f, 0.f, 0.f, 0.f);
	slot.velCur = 0;
	slot.scalarCur = 0;
	slot.needsClear = false;
}

void CNativeFluidFire::StepSlotSubstep(SFluidSlot& slot, SFluidFireCB& cb, u32 pressureIters, ID3D12GraphicsCommandList* execCmd)
{
	using namespace xrDX12::NativePass;
	const xrDX12::SDescriptorIndex smp[1] = { SmpLinearClamp() };

	const u32 gx = (m_gridW + 7u) / 8u;
	const u32 gy = (m_gridH + 7u) / 8u;
	const u32 gz = (m_gridD + 3u) / 4u;
	const u32 halfW = (m_gridW + 1u) / 2u;
	const u32 gxHalf = (halfW + 7u) / 8u;

	const u32 vCur = slot.velCur;
	const u32 vNxt = 1u - vCur;
	const u32 sCur = slot.scalarCur;
	const u32 sNxt = 1u - sCur;

	// Pass 1: Source injection, oxygen-limited combustion, cooling, buoyancy & wind forces
	{
		const auto cbSlice = UploadCB(&cb, sizeof(cb));
		const SSrvBind srvs[2] = {
			SSrvBind::FromTex3D(slot.velTex[vCur]),
			SSrvBind::FromTex3D(slot.scalarTex[sCur])
		};
		const SUavBind uavs[2] = {
			SUavBind::FromTex3D(slot.velTex[vNxt]),
			SUavBind::FromTex3D(slot.scalarTex[sNxt])
		};
		DispatchCS(m_csSources.get(), cbSlice, {}, srvs, 2, uavs, 2, nullptr, 0, gx, gy, gz, execCmd);
	}
	slot.velCur = vNxt;
	slot.scalarCur = sNxt;

	// Pass 2: Vorticity curl(u) -> m_curlTex
	{
		const auto cbSlice = UploadCB(&cb, sizeof(cb));
		const SSrvBind srvs[1] = { SSrvBind::FromTex3D(slot.velTex[slot.velCur]) };
		const SUavBind uavs[1] = { SUavBind::FromTex3D(m_curlTex) };
		DispatchCS(m_csVorticity.get(), cbSlice, {}, srvs, 1, uavs, 1, nullptr, 0, gx, gy, gz, execCmd);
	}

	// Pass 3: Vorticity Confinement -> vel[next]
	if (ps_r4_fluid_fire_vorticity > 0.01f)
	{
		const u32 vc = slot.velCur;
		const u32 vn = 1u - vc;
		const auto cbSlice = UploadCB(&cb, sizeof(cb));
		const SSrvBind srvs[2] = {
			SSrvBind::FromTex3D(slot.velTex[vc]),
			SSrvBind::FromTex3D(m_curlTex)
		};
		const SUavBind uavs[1] = { SUavBind::FromTex3D(slot.velTex[vn]) };
		DispatchCS(m_csConfinement.get(), cbSlice, {}, srvs, 2, uavs, 1, nullptr, 0, gx, gy, gz, execCmd);
		slot.velCur = vn;
	}

	// Pass 4A: MacCormack Advection of Scalars (Temperature, Fuel, Oxygen, Soot)
	{
		const u32 sc = slot.scalarCur;
		const u32 sn = 1u - sc;

		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 0.0f;
		{
			const auto cbSlice = UploadCB(&cb, sizeof(cb));
			const SSrvBind srvs[2] = {
				SSrvBind::FromTex3D(slot.velTex[slot.velCur]),
				SSrvBind::FromTex3D(slot.scalarTex[sc])
			};
			const SUavBind uavs[1] = { SUavBind::FromTex3D(m_phiHatTex) };
			DispatchCS(m_csAdvectSL.get(), cbSlice, {}, srvs, 2, uavs, 1, smp, 1, gx, gy, gz, execCmd);
		}
		cb.vPassParams.x = -1.0f;
		cb.vPassParams.y = 0.0f;
		{
			const auto cbSlice = UploadCB(&cb, sizeof(cb));
			const SSrvBind srvs[2] = {
				SSrvBind::FromTex3D(slot.velTex[slot.velCur]),
				SSrvBind::FromTex3D(m_phiHatTex)
			};
			const SUavBind uavs[1] = { SUavBind::FromTex3D(m_phiHat2Tex) };
			DispatchCS(m_csAdvectSL.get(), cbSlice, {}, srvs, 2, uavs, 1, smp, 1, gx, gy, gz, execCmd);
		}
		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 0.0f;
		{
			const auto cbSlice = UploadCB(&cb, sizeof(cb));
			const SSrvBind srvs[4] = {
				SSrvBind::FromTex3D(slot.velTex[slot.velCur]),
				SSrvBind::FromTex3D(slot.scalarTex[sc]),
				SSrvBind::FromTex3D(m_phiHatTex),
				SSrvBind::FromTex3D(m_phiHat2Tex)
			};
			const SUavBind uavs[1] = { SUavBind::FromTex3D(slot.scalarTex[sn]) };
			DispatchCS(m_csMacCormack.get(), cbSlice, {}, srvs, 4, uavs, 1, nullptr, 0, gx, gy, gz, execCmd);
		}
		slot.scalarCur = sn;
	}

	// Pass 4B: MacCormack Self-Advection of Velocity
	{
		const u32 vc = slot.velCur;
		const u32 vn = 1u - vc;

		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 1.0f;
		{
			const auto cbSlice = UploadCB(&cb, sizeof(cb));
			const SSrvBind srvs[2] = {
				SSrvBind::FromTex3D(slot.velTex[vc]),
				SSrvBind::FromTex3D(slot.velTex[vc])
			};
			const SUavBind uavs[1] = { SUavBind::FromTex3D(m_phiHatTex) };
			DispatchCS(m_csAdvectSL.get(), cbSlice, {}, srvs, 2, uavs, 1, smp, 1, gx, gy, gz, execCmd);
		}
		cb.vPassParams.x = -1.0f;
		cb.vPassParams.y = 1.0f;
		{
			const auto cbSlice = UploadCB(&cb, sizeof(cb));
			const SSrvBind srvs[2] = {
				SSrvBind::FromTex3D(slot.velTex[vc]),
				SSrvBind::FromTex3D(m_phiHatTex)
			};
			const SUavBind uavs[1] = { SUavBind::FromTex3D(m_phiHat2Tex) };
			DispatchCS(m_csAdvectSL.get(), cbSlice, {}, srvs, 2, uavs, 1, smp, 1, gx, gy, gz, execCmd);
		}
		cb.vPassParams.x = 1.0f;
		cb.vPassParams.y = 1.0f;
		{
			const auto cbSlice = UploadCB(&cb, sizeof(cb));
			const SSrvBind srvs[4] = {
				SSrvBind::FromTex3D(slot.velTex[vc]),
				SSrvBind::FromTex3D(slot.velTex[vc]),
				SSrvBind::FromTex3D(m_phiHatTex),
				SSrvBind::FromTex3D(m_phiHat2Tex)
			};
			const SUavBind uavs[1] = { SUavBind::FromTex3D(slot.velTex[vn]) };
			DispatchCS(m_csMacCormack.get(), cbSlice, {}, srvs, 4, uavs, 1, nullptr, 0, gx, gy, gz, execCmd);
		}
		slot.velCur = vn;
	}

	// Pass 5: Divergence minus combustion thermal expansion -> m_divergenceTex
	{
		const auto cbSlice = UploadCB(&cb, sizeof(cb));
		const SSrvBind srvs[1] = { SSrvBind::FromTex3D(slot.velTex[slot.velCur]) };
		const SUavBind uavs[1] = { SUavBind::FromTex3D(m_divergenceTex) };
		DispatchCS(m_csDivergence.get(), cbSlice, {}, srvs, 1, uavs, 1, nullptr, 0, gx, gy, gz, execCmd);
	}

	// Pass 6: In-Place Red-Black Gauss-Seidel SOR Pressure Solver (warm-started)
	{
		const SSrvBind srvs[1] = { SSrvBind::FromTex3D(m_divergenceTex) };
		const SUavBind uavs[1] = { SUavBind::FromTex3D(slot.pressureTex) };
		cb.vPassParams.y = 1.32f; // Tuned SOR relaxation for faster pressure convergence

		for (u32 iter = 0; iter < pressureIters; ++iter)
		{
			cb.vPassParams.x = 0.0f;
			const auto cbRed = UploadCB(&cb, sizeof(cb));
			DispatchCS(m_csPressureRB.get(), cbRed, {}, srvs, 1, uavs, 1, nullptr, 0, gxHalf, gy, gz, execCmd);

			cb.vPassParams.x = 1.0f;
			const auto cbBlk = UploadCB(&cb, sizeof(cb));
			DispatchCS(m_csPressureRB.get(), cbBlk, {}, srvs, 1, uavs, 1, nullptr, 0, gxHalf, gy, gz, execCmd);
		}
	}

	// Pass 7: Subtract Pressure Gradient -> vel[next]
	{
		const u32 vc = slot.velCur;
		const u32 vn = 1u - vc;
		const auto cbSlice = UploadCB(&cb, sizeof(cb));
		const SSrvBind srvs[2] = {
			SSrvBind::FromTex3D(slot.velTex[vc]),
			SSrvBind::FromTex3D(slot.pressureTex)
		};
		const SUavBind uavs[1] = { SUavBind::FromTex3D(slot.velTex[vn]) };
		DispatchCS(m_csProject.get(), cbSlice, {}, srvs, 2, uavs, 1, nullptr, 0, gx, gy, gz, execCmd);
		slot.velCur = vn;
	}
}

void CNativeFluidFire::PrepareFrame(const SR5ViewContext& vc)
{
	if (vc.isSVP)
		return;
	if (m_preparedFrameId == vc.frameIndex)
		return;
	m_preparedFrameId = vc.frameIndex;

	m_activeSlotCount = 0;
	m_totalSubsteps = 0;
	m_anyNeedsClear = false;
	for (u32 s = 0; s < MAX_SLOTS; ++s)
		m_slotSubsteps[s] = 0;

	if (!ps_r4_native_graphics || !ps_r4_fluid_fire)
	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		m_ownedCount = 0;
		return;
	}

	if (!EnsureShaders() || !EnsureQualityResources(ps_r4_fluid_fire_quality))
		return;

	const float now = vc.fTimeSec > 0.0f ? vc.fTimeSec : Device.fTimeGlobal;
	m_preparedTimeSec = now;
	const float dtClamped = clampr(vc.fDeltaTime, 0.0f, 0.05f);
	const float maxRange = clampr(ps_r4_fluid_fire_range, 10.0f, 80.0f);
	const float maxRangeSq = maxRange * maxRange;

	const u32 presetMax = kFluidPresets[m_currentQuality].maxSlots;
	const u32 maxAllowed = std::min<u32>(MAX_SLOTS, std::min<u32>(presetMax, u32(clampr(ps_r4_fluid_fire_max_volumes, 1, int(MAX_SLOTS)))));

	// 1. Snapshot and prune live campfire emitters from Game Thread
	struct SCandidate
	{
		SSubmittedEmitter em;
		float distSq;
		bool  alreadyOwned;
	};
	std::vector<SCandidate> candidates;
	m_frameShock = {};

	{
		std::lock_guard<std::mutex> lock(m_emitterMtx);
		const float gameNow = Device.fTimeGlobal;
		m_submittedEmitters.erase(
			std::remove_if(m_submittedEmitters.begin(), m_submittedEmitters.end(),
				[gameNow](const SSubmittedEmitter& e) { return (gameNow - e.lastSubmitTime) > 1.25f || e.lastSubmitTime > gameNow + 1.0f; }),
			m_submittedEmitters.end());

		candidates.reserve(m_submittedEmitters.size());
		for (const auto& e : m_submittedEmitters)
		{
			const float dSq = vc.vCameraPos.distance_to_sqr(e.worldPos);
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
				m_frameShock = m_shockwave;
		}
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

	// 2. Sticky slot assignment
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
		const bool movedFar = sl.active && sl.worldPos.distance_to_sqr(em.worldPos) > 0.25f;
		if (!sl.active || sl.emitterId != em.id || movedFar)
		{
			sl.needsClear = true;
			sl.simAccum = 0.0f;
		}

		sl.active = true;
		sl.emitterId = em.id;
		sl.worldPos = em.worldPos;
		sl.radius = em.radius;
		sl.intensity = em.intensity;
		sl.flags = em.flags;
		sl.distSq = candidates[ci].distSq;
		sl.seed = HashIdToSeed(em.id);

		const float ySink = (em.flags & 1u) ? 0.16f : 0.10f;
		sl.boxMin.set(em.worldPos.x - boxW * 0.5f, em.worldPos.y - ySink, em.worldPos.z - boxD * 0.5f);
		sl.boxMax.set(em.worldPos.x + boxW * 0.5f, sl.boxMin.y + boxH, em.worldPos.z + boxD * 0.5f);

		const float dist = std::sqrt(sl.distSq);
		const float fadeStart = maxRange * 0.78f;
		sl.distanceFade = 1.0f - clampr((dist - fadeStart) / std::max(maxRange - fadeStart, 1.0f), 0.0f, 1.0f);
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

	// 3. Pre-compute decoupled fixed-timestep substeps (capped warm-start to 2 substeps)
	const float dtSim = 1.0f / std::max(m_simHz, 30.0f);
	const u32 maxSubstepsPerFrame = 3u;
	for (u32 s = 0; s < maxAllowed; ++s)
	{
		SFluidSlot& slot = m_slots[s];
		if (!slot.active || !slot.resourcesAllocated)
			continue;

		if (slot.needsClear)
		{
			m_anyNeedsClear = true;
			slot.simAccum = std::max(slot.simAccum, dtSim * 2.0f);
		}
		else
		{
			slot.simAccum += dtClamped;
		}

		u32 substeps = 0;
		const u32 slotCap = (slot.distSq > 484.0f) ? 1u : maxSubstepsPerFrame;
		while (slot.simAccum >= dtSim && substeps < slotCap)
		{
			slot.simAccum -= dtSim;
			++substeps;
		}
		if (slot.simAccum > dtSim * 2.0f)
			slot.simAccum = dtSim;

		m_slotSubsteps[s] = substeps;
		m_totalSubsteps += substeps;
	}

	// 4. Capture RT-safe weather/wind/ambient purely from SR5ViewContext (zero CurrentEnv TOCTOU)
	const float windStr = clampr(vc.fWindStrength * 2.2f, 0.0f, 2.2f);
	m_cachedWorldWind.set(std::sin(vc.fWindDirection) * windStr, 0.0f, std::cos(vc.fWindDirection) * windStr);
	m_cachedRainDensity = clampr(vc.fRainDensity, 0.0f, 1.0f);
	m_cachedSmokeAmbient.set(
		clampr((vc.vAmbientColor.x + vc.vHemiColor.x * 0.45f) * 0.65f, 0.03f, 0.85f),
		clampr((vc.vAmbientColor.y + vc.vHemiColor.y * 0.45f) * 0.65f, 0.03f, 0.85f),
		clampr((vc.vAmbientColor.z + vc.vHemiColor.z * 0.45f) * 0.65f, 0.03f, 0.85f));
}

bool CNativeFluidFire::PrepareAsyncSimulation(ID3D12GraphicsCommandList* directCmd, const SR5ViewContext& vc)
{
	PrepareFrame(vc);
	if (!directCmd || m_activeSlotCount == 0 || (m_totalSubsteps == 0 && !m_anyNeedsClear))
		return false;

	// Clear newly assigned slots on Direct queue before handing off to AsyncCompute
	for (u32 s = 0; s < MAX_SLOTS; ++s)
	{
		if (m_slots[s].active && m_slots[s].resourcesAllocated && m_slots[s].needsClear)
			ClearSlotTextures(m_slots[s], directCmd);
	}
	m_anyNeedsClear = false;

	if (m_totalSubsteps == 0)
		return false;

	// Transition all resources touched by AsyncCompute into COMMON before BeginAsyncComputeFromDirect
	m_phiHatTex.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	m_phiHat2Tex.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	m_curlTex.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	m_divergenceTex.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	for (u32 s = 0; s < MAX_SLOTS; ++s)
	{
		if (!m_slots[s].active || !m_slots[s].resourcesAllocated || m_slotSubsteps[s] == 0)
			continue;
		m_slots[s].velTex[0].TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
		m_slots[s].velTex[1].TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
		m_slots[s].scalarTex[0].TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
		m_slots[s].scalarTex[1].TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
		m_slots[s].pressureTex.TransitionTo(directCmd, D3D12_RESOURCE_STATE_COMMON);
	}
	return true;
}

void CNativeFluidFire::DispatchSimulation(const SR5ViewContext& vc, ID3D12GraphicsCommandList* asyncCmd)
{
	PrepareFrame(vc);
	if (m_activeSlotCount == 0)
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive())
		return;

	if (!asyncCmd && m_anyNeedsClear)
	{
		if (ID3D12GraphicsCommandList* directCmd = dev.GetCommandList())
		{
			for (u32 s = 0; s < MAX_SLOTS; ++s)
			{
				if (m_slots[s].active && m_slots[s].resourcesAllocated && m_slots[s].needsClear)
					ClearSlotTextures(m_slots[s], directCmd);
			}
		}
		m_anyNeedsClear = false;
	}

	if (m_totalSubsteps == 0)
	{
		m_frameCounter++;
		return;
	}

	PIX_EVENT(FLUID_FIRE_SIM);

	const float dtSim = 1.0f / std::max(m_simHz, 30.0f);
	const float boxW = float(m_gridW) * m_voxelSize;
	const float boxH = float(m_gridH) * m_voxelSize;
	const float boxD = float(m_gridD) * m_voxelSize;

	for (u32 s = 0; s < MAX_SLOTS; ++s)
	{
		SFluidSlot& slot = m_slots[s];
		const u32 substeps = m_slotSubsteps[s];
		if (!slot.active || !slot.resourcesAllocated || substeps == 0)
			continue;

		SFluidFireCB cb{};
		cb.mInvViewProj = Fidentity;
		cb.mViewProj = Fidentity;
		cb.vGridDim.set(float(m_gridW), float(m_gridH), float(m_gridD), m_voxelSize);
		cb.vInvGridDim.set(1.0f / float(m_gridW), 1.0f / float(m_gridH), 1.0f / float(m_gridD), 1.0f / m_voxelSize);
		cb.vBoxMin.set(slot.boxMin.x, slot.boxMin.y, slot.boxMin.z, slot.intensity);
		cb.vBoxMax.set(slot.boxMax.x, slot.boxMax.y, slot.boxMax.z, slot.radius);
		cb.vSimParams.set(dtSim, m_preparedTimeSec, clampr(ps_r4_fluid_fire_vorticity, 0.0f, 12.0f), 6.2f);
		cb.vCombustParams.set(8.2f, 2.65f, 0.54f, 0.82f);
		cb.vWindRain.set(m_cachedWorldWind.x, m_cachedWorldWind.y, m_cachedWorldWind.z, m_cachedRainDensity);
		cb.vPassParams.set(0.0f, 0.0f, float(slot.flags), slot.seed);

		if (m_frameShock.active)
		{
			const float d2 = slot.worldPos.distance_to_sqr(m_frameShock.worldPos);
			if (d2 < m_frameShock.maxRadius * m_frameShock.maxRadius)
			{
				const float falloff = 1.0f - std::sqrt(d2) / m_frameShock.maxRadius;
				const Fvector uvw{
					(m_frameShock.worldPos.x - slot.boxMin.x) / std::max(boxW, 1e-3f),
					(m_frameShock.worldPos.y - slot.boxMin.y) / std::max(boxH, 1e-3f),
					(m_frameShock.worldPos.z - slot.boxMin.z) / std::max(boxD, 1e-3f)
				};
				cb.vDisturbPos.set(uvw.x, uvw.y, uvw.z, m_frameShock.strength * falloff);
			}
		}

		// Halve pressure iterations for distant campfires (> 22 m) to keep GPU time lean
		const u32 slotPressureIters = (slot.distSq > 484.0f) ? std::max(m_pressureIters / 2u, 4u) : m_pressureIters;

		for (u32 step = 0; step < substeps; ++step)
		{
			cb.vSimParams.y = m_preparedTimeSec - float(substeps - 1u - step) * dtSim;
			StepSlotSubstep(slot, cb, slotPressureIters, asyncCmd);
		}
	}

	if (asyncCmd)
	{
		m_phiHatTex.TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
		m_phiHat2Tex.TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
		m_curlTex.TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
		m_divergenceTex.TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
		for (u32 s = 0; s < MAX_SLOTS; ++s)
		{
			if (!m_slots[s].active || !m_slots[s].resourcesAllocated || m_slotSubsteps[s] == 0)
				continue;
			m_slots[s].velTex[0].TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
			m_slots[s].velTex[1].TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
			m_slots[s].scalarTex[0].TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
			m_slots[s].scalarTex[1].TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
			m_slots[s].pressureTex.TransitionTo(asyncCmd, D3D12_RESOURCE_STATE_COMMON);
		}
	}

	m_totalSubsteps = 0;
	m_frameCounter++;
}

bool CNativeFluidFire::TryMatchCampfireAreaRadius(const Fvector& lightPos, float& outRadius) const
{
	if (!ps_r4_native_graphics || !ps_r4_fluid_fire || m_activeSlotCount == 0)
		return false;

	for (u32 s = 0; s < MAX_SLOTS; ++s)
	{
		const SFluidSlot& slot = m_slots[s];
		if (!slot.active || !slot.resourcesAllocated)
			continue;
		const float dx = lightPos.x - slot.worldPos.x;
		const float dz = lightPos.z - slot.worldPos.z;
		const float dy = lightPos.y - slot.worldPos.y;
		if ((dx * dx + dz * dz) < 1.25f && dy > -0.6f && dy < 1.8f)
		{
			outRadius = clampr(slot.radius * 0.95f, 0.24f, 0.34f);
			return true;
		}
	}
	return false;
}

void CNativeFluidFire::AppendDxrFireLights(std::vector<CDxrManagerDX12::SDxrWorldLightGPU>& outLights) const
{
	if (!ps_r4_native_graphics || !ps_r4_fluid_fire || m_activeSlotCount == 0)
		return;

	const float now = m_preparedTimeSec;
	const float intScale = clampr(ps_r4_fluid_fire_intensity, 0.25f, 3.0f);
	// Convert linear intensity slider into sRGB-encoded scale expected by native_dxr_common.hlsli's pow(c, 2.2)
	const float srgbIntScale = std::pow(intScale, 1.0f / 2.2f);

	u32 matchedMask[2]{ 0u, 0u };
	std::vector<CDxrManagerDX12::SDxrWorldLightGPU> priorityPlumes;
	priorityPlumes.reserve(MAX_SLOTS);

	for (u32 s = 0; s < MAX_SLOTS; ++s)
	{
		const SFluidSlot& slot = m_slots[s];
		if (!slot.active || !slot.resourcesAllocated || slot.intensity <= 0.05f)
			continue;

		const float ph = slot.seed * 37.13f;
		const float flick = 0.88f
			+ 0.12f * std::sin(now * 11.3f + ph)
			+ 0.08f * std::sin(now * 19.7f + ph * 1.7f)
			+ 0.05f * std::cos(now * 7.1f  - ph * 0.6f);
		const float swayX = 0.045f * std::sin(now * 6.4f + ph);
		const float swayZ = 0.045f * std::cos(now * 5.8f + ph * 1.3f);
		const float areaRad = clampr(slot.radius * 0.95f, 0.24f, 0.34f);

		// 1. Widen area-light sourceRadius on the matching campfire light (without shifting its position
		//    so outDxrWorldLights stays synchronized with s_frameDxrRtLights and clustered lighting).
		for (size_t li = 0; li < outLights.size() && li < 64u; ++li)
		{
			if (matchedMask[li >> 5] & (1u << (li & 31u)))
				continue;
			auto& L = outLights[li];
			if (L.colorType.w > 0.5f)
				continue;
			const float dx = L.posRange.x - slot.worldPos.x;
			const float dz = L.posRange.z - slot.worldPos.z;
			const float dy = L.posRange.y - slot.worldPos.y;
			if ((dx * dx + dz * dz) < 1.25f && dy > -0.6f && dy < 1.8f)
			{
				L.extra.y = std::max(L.extra.y, areaRad);
				matchedMask[li >> 5] |= (1u << (li & 31u));
				break;
			}
		}

		// 2. Build upper-plume warm blackbody bounce emitter (sRGB-encoded for native_dxr_common.hlsli pow(rgb, 2.2))
		//    Linear target at intensity=1.0: ~(0.95, 0.30, 0.045) -> sRGB ~(0.98, 0.58, 0.24)
		CDxrManagerDX12::SDxrWorldLightGPU plume{};
		const float plumeY = slot.worldPos.y + ((slot.flags & 1u) ? 0.52f : 0.44f);
		const float radPower = clampr(std::pow(slot.intensity * flick, 1.0f / 2.2f) * srgbIntScale, 0.05f, 1.35f);
		plume.posRange.set(slot.worldPos.x + swayX, plumeY, slot.worldPos.z + swayZ, 9.0f);
		plume.colorType.set(0.98f * radPower, 0.58f * radPower, 0.24f * radPower, 0.0f);
		plume.dirCone.set(0.0f, -1.0f, 0.0f, -2.0f);
		plume.extra.set(1.0f, areaRad * 1.2f, 1.0f, 1.0f);
		priorityPlumes.push_back(plume);
	}

	if (priorityPlumes.empty())
		return;

	// Insert active nearby fire plumes at the front of outLights so native_dxr_common.hlsli (32-light cap)
	// and native_dxr_reflections.hlsl (16-light cap) never truncate campfire multi-bounce GI.
	const size_t keepExisting = (outLights.size() + priorityPlumes.size() > CDxrManagerDX12::kMaxWorldLights)
		? (CDxrManagerDX12::kMaxWorldLights - priorityPlumes.size())
		: outLights.size();
	if (outLights.size() > keepExisting)
		outLights.resize(keepExisting);
	outLights.insert(outLights.begin(), priorityPlumes.begin(), priorityPlumes.end());
}

void CNativeFluidFire::RenderToScene(
	xrDX12::CDx12RenderTarget* targetRt,
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* tonemapRt,
	u32 width, u32 height,
	const Fmatrix& invViewProj,
	const Fmatrix& viewProj,
	const Fvector& camPos,
	const Fvector& camDir)
{
	if (!ps_r4_native_graphics || !ps_r4_fluid_fire || m_activeSlotCount == 0 ||
		!targetRt || !posRt || !tonemapRt || !m_vsRaymarch || !m_psRaymarch)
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

	using namespace xrDX12::NativePass;
	const xrDX12::SDescriptorIndex smp[1] = { SmpLinearClamp() };
	xrDX12::CDx12RenderTarget* rts[1] = { targetRt };

	// Detect FP16/linear HDR target vs 8-bit UNORM SDR target directly from targetRt's DXGI format
	const DXGI_FORMAT rtFmt = targetRt->GetFormat();
	const bool isFp16Target = (rtFmt == DXGI_FORMAT_R16G16B16A16_FLOAT || rtFmt == DXGI_FORMAT_R11G11B10_FLOAT);
	const float emisScale = 6.2f * clampr(ps_r4_fluid_fire_intensity, 0.25f, 3.0f);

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
		cb.vPassParams.set(isFp16Target ? 1.0f : 0.0f, 0.0f, float(slot.flags), slot.seed);
		cb.vCameraPos.set(camPos.x, camPos.y, camPos.z, slot.distanceFade);
		cb.vCameraDir.set(camDir.x, camDir.y, camDir.z, float(m_raymarchSteps));
		cb.vScreenParams.set(float(width), float(height),
			width ? (1.0f / float(width)) : 0.0f, height ? (1.0f / float(height)) : 0.0f);
		cb.vRenderParams.set(emisScale, 1.85f, 1.15f, float(m_frameCounter & 63u));
		cb.vAmbientSun.set(m_cachedSmokeAmbient.x, m_cachedSmokeAmbient.y, m_cachedSmokeAmbient.z, 2.0f);

		const auto cbSlice = UploadCB(&cb, sizeof(cb));
		const SSrvBind srvs[3] = {
			SSrvBind::FromTex3D(slot.scalarTex[slot.scalarCur]),
			SSrvBind::FromRT(posRt),
			SSrvBind::FromRT(tonemapRt)
		};
		DrawFullscreenPS(m_vsRaymarch.get(), m_psRaymarch.get(), cbSlice, {}, rts, 1, nullptr,
			width, height, srvs, 3, smp, 1, EBlendMode::BeerLambert);
	}
}
