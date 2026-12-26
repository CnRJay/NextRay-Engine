#include "stdafx.h"
#include "r5_gpu_particles.h"
#include "r5_console.h"
#include "r5_native_wind.h"
#include "r5_native_lighting.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_resource_base.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../xrRender/xrRender_console.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

extern int ps_r4_native_graphics;

namespace
{
	constexpr float kTwoPi = 6.28318530718f;

	u32 XorShift32(u32& state)
	{
		u32 x = state ? state : 0x9E3779B9u;
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		state = x;
		return x;
	}

	float Rand01(u32& state)
	{
		return float(XorShift32(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
	}

	float RandRange(u32& state, float lo, float hi)
	{
		return lo + (hi - lo) * Rand01(state);
	}

	bool ContainsNoCase(const char* haystack, const char* needle)
	{
		if (!haystack || !needle || !needle[0])
			return false;
		const size_t nlen = std::strlen(needle);
		for (const char* p = haystack; *p; ++p)
		{
			size_t i = 0;
			while (i < nlen && p[i] &&
				std::tolower(static_cast<unsigned char>(p[i])) == std::tolower(static_cast<unsigned char>(needle[i])))
			{
				++i;
			}
			if (i == nlen)
				return true;
		}
		return false;
	}

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileBindlessDxil(
		const char* relPath,
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage,
		const D3D_SHADER_MACRO* macros,
		bool enable16Bit,
		const char* debugLabel)
	{
		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			relPath, entryPoint, profile, macros, enable16Bit, dxil, debugLabel) || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string(relPath) + ":" + entryPoint;
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), stage, xrDX12::EShaderFormat::DXC_DXIL_SM66, fullName.c_str()))
			return nullptr;
		return mod;
	}
}

u32 CGpuParticlesDX12::PackRGBA8(float r, float g, float b, float a)
{
	const u32 rb = static_cast<u32>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
	const u32 gb = static_cast<u32>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
	const u32 bb = static_cast<u32>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
	const u32 ab = static_cast<u32>(std::clamp(a, 0.0f, 1.0f) * 255.0f + 0.5f);
	return (rb & 0xFFu) | ((gb & 0xFFu) << 8u) | ((bb & 0xFFu) << 16u) | ((ab & 0xFFu) << 24u);
}

u32 CGpuParticlesDX12::EncodeFlags(u32 baseFlags, float hdrIntensity, float spinRadPerSec)
{
	u32 out = baseFlags & 0xFFu;
	const float clampedHdr = std::clamp(hdrIntensity, 0.05f, 8.0f);
	const u32 hdrByte = std::clamp<u32>(static_cast<u32>(clampedHdr * (255.0f / 8.0f) + 0.5f), 1u, 255u);
	out |= (hdrByte << 8u);

	if (std::abs(spinRadPerSec) > 1e-3f)
	{
		const float clampedSpin = std::clamp(spinRadPerSec, -4.0f, 4.0f);
		const int enc = std::clamp<int>(128 + static_cast<int>(std::round(clampedSpin * (127.0f / 4.0f))), 1, 255);
		out |= (static_cast<u32>(enc) << 16u);
	}
	return out;
}

CGpuParticlesDX12& CGpuParticlesDX12::Instance()
{
	static CGpuParticlesDX12 s_instance;
	return s_instance;
}

bool CGpuParticlesDX12::IsEnabled() const
{
	if (!ps_r4_native_graphics || !ps_r5_gpu_particles)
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

void CGpuParticlesDX12::QueueSpawn(const SGpuParticleSpawn& p)
{
	xrCriticalSectionGuard guard(&m_queueLock);
	if (m_spawnQueue.size() < kMaxSpawnsPerFrame)
		m_spawnQueue.push_back(p);
}

void CGpuParticlesDX12::QueueSpawnBatch(const SGpuParticleSpawn* particles, u32 count)
{
	if (!particles || count == 0)
		return;
	xrCriticalSectionGuard guard(&m_queueLock);
	const size_t avail = (m_spawnQueue.size() < kMaxSpawnsPerFrame)
		? (kMaxSpawnsPerFrame - m_spawnQueue.size())
		: 0;
	const size_t take = std::min<size_t>(count, avail);
	if (take > 0)
		m_spawnQueue.insert(m_spawnQueue.end(), particles, particles + take);
}

void CGpuParticlesDX12::SpawnTestBurst(const Fvector& worldPos, u32 count, u32 mode)
{
	const u32 n = std::clamp(count, 1u, kMaxSpawnsPerFrame);
	std::vector<SGpuParticleSpawn> batch;
	batch.reserve(n);

	u32 rng = 0xA341316Cu ^ (Device.dwFrame * 2654435761u) ^ (mode * 97u);

	for (u32 i = 0; i < n; ++i)
	{
		SGpuParticleSpawn sp{};
		sp.initAge = 0.0f;
		sp.texSrvIdx = kInvalidSrv;
		sp.rot = RandRange(rng, 0.0f, kTwoPi);

		const float az = RandRange(rng, 0.0f, kTwoPi);
		const float ca = std::cos(az);
		const float sa = std::sin(az);

		if (mode == 1u)
		{
			// Mode 1: Hot velocity-stretched bouncing sparks
			const float spreadR = RandRange(rng, 0.02f, 0.25f);
			sp.pos.set(
				worldPos.x + ca * spreadR,
				worldPos.y + RandRange(rng, -0.15f, 0.25f),
				worldPos.z + sa * spreadR);
			const float hSpd = RandRange(rng, 1.5f, 6.5f);
			sp.vel.set(ca * hSpd, RandRange(rng, 1.2f, 5.5f), sa * hSpd);
			sp.lifetime = RandRange(rng, 0.9f, 2.4f);
			sp.colorStartRGBA = PackRGBA8(1.0f, 0.88f, 0.55f, 1.0f);
			sp.colorEndRGBA   = PackRGBA8(1.0f, 0.28f, 0.04f, 0.0f);
			sp.sizeStartEnd.set(RandRange(rng, 0.018f, 0.032f), 0.008f);
			sp.drag = 0.35f;
			sp.flags = EncodeFlags(kFlagAdditive | kFlagVelStretch | kFlagGravity | kFlagCollide, 3.8f, 0.0f);
		}
		else if (mode == 2u)
		{
			// Mode 2: Lit curling volumetric smoke plume (reacts to sun + clustered lights!)
			const float spreadR = RandRange(rng, 0.05f, 0.85f);
			sp.pos.set(
				worldPos.x + ca * spreadR,
				worldPos.y + RandRange(rng, -0.3f, 0.3f),
				worldPos.z + sa * spreadR);
			const float hSpd = RandRange(rng, 0.2f, 1.1f);
			sp.vel.set(ca * hSpd, RandRange(rng, 0.6f, 1.8f), sa * hSpd);
			sp.lifetime = RandRange(rng, 2.8f, 5.5f);
			sp.colorStartRGBA = PackRGBA8(0.76f, 0.75f, 0.72f, 0.42f);
			sp.colorEndRGBA   = PackRGBA8(0.45f, 0.46f, 0.48f, 0.0f);
			const float s0 = RandRange(rng, 0.22f, 0.45f);
			sp.sizeStartEnd.set(s0, s0 * RandRange(rng, 2.2f, 3.4f));
			sp.drag = 0.85f;
			sp.flags = EncodeFlags(kFlagLitSmoke | kFlagCurlNoise | kFlagBuoyant, 1.0f, RandRange(rng, -1.2f, 1.2f));
		}
		else if (mode == 3u)
		{
			// Mode 3: Anomaly vortex (swirling glowing motes + dust)
			const float r = RandRange(rng, 0.25f, 1.8f);
			sp.pos.set(
				worldPos.x + ca * r,
				worldPos.y + RandRange(rng, -0.5f, 1.4f),
				worldPos.z + sa * r);
			const float tangSpd = RandRange(rng, 2.0f, 4.5f);
			sp.vel.set(-sa * tangSpd, RandRange(rng, 0.5f, 2.2f), ca * tangSpd);
			sp.lifetime = RandRange(rng, 2.0f, 4.2f);
			const bool isDust = ((i & 3u) == 0u);
			if (isDust)
			{
				sp.colorStartRGBA = PackRGBA8(0.68f, 0.72f, 0.65f, 0.35f);
				sp.colorEndRGBA   = PackRGBA8(0.40f, 0.44f, 0.38f, 0.0f);
				sp.sizeStartEnd.set(0.14f, 0.42f);
				sp.drag = 0.6f;
				sp.flags = EncodeFlags(kFlagLitSmoke | kFlagCurlNoise | kFlagCollide, 1.0f, RandRange(rng, -2.5f, 2.5f));
			}
			else
			{
				sp.colorStartRGBA = PackRGBA8(0.48f, 0.95f, 1.0f, 0.95f);
				sp.colorEndRGBA   = PackRGBA8(0.15f, 0.55f, 1.0f, 0.0f);
				sp.sizeStartEnd.set(RandRange(rng, 0.025f, 0.055f), 0.01f);
				sp.drag = 0.45f;
				sp.flags = EncodeFlags(kFlagAdditive | kFlagVelStretch | kFlagCurlNoise | kFlagCollide, 3.0f, 0.0f);
			}
		}
		else
		{
			// Mode 0: Rising glowing fire embers with curl turbulence & bounce
			const float r = RandRange(rng, 0.05f, 0.75f);
			sp.pos.set(
				worldPos.x + ca * r,
				worldPos.y + RandRange(rng, -0.2f, 0.25f),
				worldPos.z + sa * r);
			const float hSpd = RandRange(rng, 0.25f, 1.35f);
			sp.vel.set(ca * hSpd, RandRange(rng, 0.8f, 2.8f), sa * hSpd);
			sp.lifetime = RandRange(rng, 1.8f, 4.2f);
			sp.colorStartRGBA = PackRGBA8(1.0f, 0.72f, 0.22f, 1.0f);
			sp.colorEndRGBA   = PackRGBA8(0.95f, 0.16f, 0.02f, 0.0f);
			sp.sizeStartEnd.set(RandRange(rng, 0.022f, 0.048f), 0.008f);
			sp.drag = 0.55f;
			sp.flags = EncodeFlags(kFlagAdditive | kFlagCurlNoise | kFlagBuoyant | kFlagCollide, 3.2f, RandRange(rng, -2.0f, 2.0f));
		}

		batch.push_back(sp);
	}

	QueueSpawnBatch(batch.data(), static_cast<u32>(batch.size()));
}

void CGpuParticlesDX12::EmitCompanionForPAPI(const char* defName, const Fvector& worldPos, float dt, u32 effectKey)
{
	if (!defName || !defName[0] || dt <= 0.0f || !IsEnabled())
		return;

	// Fast substring classification of high-payoff world PAPI effects
	enum class EClass : u8 { None = 0, FireEmber, Spark, Electra, AnomalyVortex };
	EClass cls = EClass::None;

	if (ContainsNoCase(defName, "electra"))
		cls = EClass::Electra;
	else if (ContainsNoCase(defName, "spark") || ContainsNoCase(defName, "ricochet") || ContainsNoCase(defName, "hit_metal"))
		cls = EClass::Spark;
	else if (ContainsNoCase(defName, "campfire") || ContainsNoCase(defName, "pfx_fire") ||
		ContainsNoCase(defName, "ember") || ContainsNoCase(defName, "burner"))
		cls = EClass::FireEmber;
	else if (ContainsNoCase(defName, "vortex") || ContainsNoCase(defName, "anomaly"))
		cls = EClass::AnomalyVortex;

	if (cls == EClass::None)
		return;

	constexpr u32 kMaxCompanionPerFrame = 512u;
	float emitInterval = 0.10f;
	u32 burstCount = 1u;
	switch (cls)
	{
	case EClass::FireEmber:     emitInterval = 0.085f; burstCount = 1u; break;
	case EClass::Spark:         emitInterval = 0.055f; burstCount = 2u; break;
	case EClass::Electra:       emitInterval = 0.065f; burstCount = 2u; break;
	case EClass::AnomalyVortex: emitInterval = 0.110f; burstCount = 1u; break;
	default: return;
	}

	u32 rng = 0u;
	{
		xrCriticalSectionGuard guard(&m_companionLock);
		const u32 curFrame = Device.dwFrame;
		if (m_companionFrameId != curFrame)
		{
			m_companionFrameId = curFrame;
			m_companionFrameBudget = 0u;
		}
		if (m_companionFrameBudget >= kMaxCompanionPerFrame)
			return;

		u64 k = effectKey;
		k ^= k >> 16;
		k *= 0x7feb352du;
		k ^= k >> 15;
		SCompanionThrottleSlot& slot = m_companionSlots[k & 255u];
		if (slot.key != effectKey)
		{
			slot.key = effectKey;
			slot.accum = emitInterval * 0.5f;
			slot.lastFrame = curFrame;
		}
		slot.accum += std::min(dt, 0.05f);
		if (slot.accum < emitInterval)
			return;
		slot.accum -= emitInterval;
		if (slot.accum > emitInterval)
			slot.accum = 0.0f;
		slot.lastFrame = curFrame;

		const u32 avail = kMaxCompanionPerFrame - m_companionFrameBudget;
		burstCount = std::min(burstCount, avail);
		m_companionFrameBudget += burstCount;
		rng = XorShift32(m_rngState) ^ (effectKey * 747796405u);
	}

	SGpuParticleSpawn spawns[4]{};
	for (u32 i = 0; i < burstCount; ++i)
	{
		SGpuParticleSpawn& sp = spawns[i];
		sp.initAge = 0.0f;
		sp.texSrvIdx = kInvalidSrv;
		sp.rot = RandRange(rng, 0.0f, kTwoPi);

		const float az = RandRange(rng, 0.0f, kTwoPi);
		const float ca = std::cos(az);
		const float sa = std::sin(az);

		if (cls == EClass::FireEmber)
		{
			const float r = RandRange(rng, 0.04f, 0.35f);
			sp.pos.set(worldPos.x + ca * r, worldPos.y + RandRange(rng, 0.05f, 0.35f), worldPos.z + sa * r);
			sp.vel.set(ca * RandRange(rng, 0.15f, 0.65f), RandRange(rng, 0.75f, 1.9f), sa * RandRange(rng, 0.15f, 0.65f));
			sp.lifetime = RandRange(rng, 1.4f, 3.0f);
			sp.colorStartRGBA = PackRGBA8(1.0f, 0.68f, 0.18f, 0.95f);
			sp.colorEndRGBA   = PackRGBA8(0.90f, 0.14f, 0.02f, 0.0f);
			sp.sizeStartEnd.set(RandRange(rng, 0.015f, 0.032f), 0.006f);
			sp.drag = 0.55f;
			sp.flags = EncodeFlags(kFlagAdditive | kFlagCurlNoise | kFlagBuoyant | kFlagCollide, 2.8f, RandRange(rng, -1.5f, 1.5f));
		}
		else if (cls == EClass::Spark)
		{
			const float r = RandRange(rng, 0.01f, 0.12f);
			sp.pos.set(worldPos.x + ca * r, worldPos.y + RandRange(rng, -0.05f, 0.15f), worldPos.z + sa * r);
			const float hSpd = RandRange(rng, 1.2f, 4.8f);
			sp.vel.set(ca * hSpd, RandRange(rng, 0.8f, 3.8f), sa * hSpd);
			sp.lifetime = RandRange(rng, 0.45f, 1.25f);
			sp.colorStartRGBA = PackRGBA8(1.0f, 0.85f, 0.48f, 1.0f);
			sp.colorEndRGBA   = PackRGBA8(1.0f, 0.25f, 0.03f, 0.0f);
			sp.sizeStartEnd.set(RandRange(rng, 0.012f, 0.024f), 0.005f);
			sp.drag = 0.35f;
			sp.flags = EncodeFlags(kFlagAdditive | kFlagVelStretch | kFlagGravity | kFlagCollide, 3.6f, 0.0f);
		}
		else if (cls == EClass::Electra)
		{
			const float r = RandRange(rng, 0.05f, 0.55f);
			sp.pos.set(worldPos.x + ca * r, worldPos.y + RandRange(rng, 0.0f, 0.7f), worldPos.z + sa * r);
			const float hSpd = RandRange(rng, 1.4f, 4.5f);
			sp.vel.set(ca * hSpd, RandRange(rng, 0.5f, 3.2f), sa * hSpd);
			sp.lifetime = RandRange(rng, 0.35f, 0.95f);
			sp.colorStartRGBA = PackRGBA8(0.65f, 0.92f, 1.0f, 1.0f);
			sp.colorEndRGBA   = PackRGBA8(0.18f, 0.48f, 1.0f, 0.0f);
			sp.sizeStartEnd.set(RandRange(rng, 0.014f, 0.028f), 0.006f);
			sp.drag = 0.45f;
			sp.flags = EncodeFlags(kFlagAdditive | kFlagVelStretch | kFlagCurlNoise | kFlagGravity | kFlagCollide, 3.8f, 0.0f);
		}
		else // AnomalyVortex
		{
			const float r = RandRange(rng, 0.25f, 1.35f);
			sp.pos.set(worldPos.x + ca * r, worldPos.y + RandRange(rng, 0.05f, 0.95f), worldPos.z + sa * r);
			const float tang = RandRange(rng, 1.4f, 3.2f);
			sp.vel.set(-sa * tang, RandRange(rng, 0.35f, 1.45f), ca * tang);
			sp.lifetime = RandRange(rng, 1.4f, 2.8f);
			sp.colorStartRGBA = PackRGBA8(0.88f, 0.82f, 0.58f, 0.72f);
			sp.colorEndRGBA   = PackRGBA8(0.55f, 0.50f, 0.32f, 0.0f);
			sp.sizeStartEnd.set(RandRange(rng, 0.018f, 0.036f), 0.008f);
			sp.drag = 0.5f;
			sp.flags = EncodeFlags(kFlagAdditive | kFlagCurlNoise | kFlagCollide, 2.0f, RandRange(rng, -2.0f, 2.0f));
		}
	}

	QueueSpawnBatch(spawns, burstCount);
}

bool CGpuParticlesDX12::EnsureShaders()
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
	m_csInitPool     = CompileBindlessDxil("native_particles_sim.cs",     "CSInitPool",          "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit, "DX12 GpuParticles");
	m_csPrepareFrame = CompileBindlessDxil("native_particles_sim.cs",     "CSPrepareFrame",      "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit, "DX12 GpuParticles");
	m_csSpawn        = CompileBindlessDxil("native_particles_sim.cs",     "CSSpawnParticles",    "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit, "DX12 GpuParticles");
	m_csSimulate     = CompileBindlessDxil("native_particles_sim.cs",     "CSSimulateParticles", "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit, "DX12 GpuParticles");
	m_csFinalizeArgs = CompileBindlessDxil("native_particles_sim.cs",     "CSFinalizeArgs",      "cs_6_6", xrDX12::EShaderStage::Compute, macros, enable16Bit, "DX12 GpuParticles");
	m_vsRender       = CompileBindlessDxil("native_particles_render.hlsl", "VSMain",             "vs_6_6", xrDX12::EShaderStage::Vertex,  macros, enable16Bit, "DX12 GpuParticles");
	m_psRender       = CompileBindlessDxil("native_particles_render.hlsl", "PSMain",             "ps_6_6", xrDX12::EShaderStage::Pixel,   macros, enable16Bit, "DX12 GpuParticles");

	if (!m_csInitPool || !m_csPrepareFrame || !m_csSpawn || !m_csSimulate || !m_csFinalizeArgs || !m_vsRender || !m_psRender)
	{
		Msg("! [DX12 GpuParticles] SM 6.6 DXIL shader compilation failed — disabling GPU particles cleanly.");
		m_csInitPool.reset();
		m_csPrepareFrame.reset();
		m_csSpawn.reset();
		m_csSimulate.reset();
		m_csFinalizeArgs.reset();
		m_vsRender.reset();
		m_psRender.reset();
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	// Pre-create compute PSOs so first dispatch has zero hitch
	const xrDX12::CDx12ShaderModule* csList[5] = {
		m_csInitPool.get(), m_csPrepareFrame.get(), m_csSpawn.get(), m_csSimulate.get(), m_csFinalizeArgs.get()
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
			Msg("! [DX12 GpuParticles] Compute PSO creation failed for %s.", cs->GetName().c_str());
			m_shaderFailed.store(true, std::memory_order_release);
			return false;
		}
	}

	m_shaderFailed.store(false, std::memory_order_release);
	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 GpuParticles] SM 6.6 Bindless Compute Particles initialized (stereo=%d, hemiSq=%d).",
		int(CDX11ShaderCache::Instance().IsGBufferStereographic()),
		int(CDX11ShaderCache::Instance().IsGBufferHemiSq()));
	return true;
}

bool CGpuParticlesDX12::EnsureBuffers(u32 desiredCap)
{
	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12Device* d3d = dev.GetDevice();
	if (!d3d)
		return false;

	const u32 cap = std::clamp(desiredCap, kMinCapacity, kMaxCapacity);

	if (!m_drawIndexedSig)
	{
		D3D12_INDIRECT_ARGUMENT_DESC arg{};
		arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
		D3D12_COMMAND_SIGNATURE_DESC sigDesc{};
		sigDesc.ByteStride = sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
		sigDesc.NumArgumentDescs = 1;
		sigDesc.pArgumentDescs = &arg;
		if (FAILED(d3d->CreateCommandSignature(&sigDesc, nullptr, IID_PPV_ARGS(&m_drawIndexedSig))))
			return false;
	}
	if (!m_dispatchSig)
	{
		D3D12_INDIRECT_ARGUMENT_DESC arg{};
		arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
		D3D12_COMMAND_SIGNATURE_DESC sigDesc{};
		sigDesc.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
		sigDesc.NumArgumentDescs = 1;
		sigDesc.pArgumentDescs = &arg;
		if (FAILED(d3d->CreateCommandSignature(&sigDesc, nullptr, IID_PPV_ARGS(&m_dispatchSig))))
			return false;
	}

	if (!m_quadIb.IsValid())
	{
		static const uint16_t kQuadIndices[6] = { 0, 1, 2, 2, 1, 3 };
		if (!m_quadIb.CreateStatic(kQuadIndices, sizeof(kQuadIndices), L"R5_GpuParticles_QuadIB"))
			return false;
	}

	if (m_capacity == cap && m_particlePoolBuf.IsValid() && m_deadListBuf.IsValid() &&
		m_aliveListBuf[0].IsValid() && m_aliveListBuf[1].IsValid() &&
		m_aliveAlphaBuf.IsValid() && m_aliveAddBuf.IsValid() &&
		m_countersBuf.IsValid() && m_indirectArgsBuf.IsValid() && m_spawnBuf.IsValid())
	{
		return true;
	}

	const bool ok =
		m_particlePoolBuf.CreateStructured("R5_GpuParticles_Pool", cap, sizeof(SGpuParticle), true) &&
		m_deadListBuf.CreateStructured("R5_GpuParticles_Dead", cap, sizeof(u32), true) &&
		m_aliveListBuf[0].CreateStructured("R5_GpuParticles_Alive0", cap, sizeof(u32), true) &&
		m_aliveListBuf[1].CreateStructured("R5_GpuParticles_Alive1", cap, sizeof(u32), true) &&
		m_aliveAlphaBuf.CreateStructured("R5_GpuParticles_Alpha", cap, sizeof(u32), true) &&
		m_aliveAddBuf.CreateStructured("R5_GpuParticles_Add", cap, sizeof(u32), true) &&
		m_countersBuf.CreateStructured("R5_GpuParticles_Counters", 8u, sizeof(u32), true) &&
		m_indirectArgsBuf.CreateRaw("R5_GpuParticles_IndirectArgs", 64u, true) &&
		m_spawnBuf.CreateStructured("R5_GpuParticles_Spawns", kMaxSpawnsPerFrame, sizeof(SGpuParticleSpawn), false);

	if (!ok)
	{
		m_capacity = 0;
		return false;
	}

	m_capacity = cap;
	m_alivePing = 0;
	m_poolInitialized = false;
	m_needPoolInit = true;
	return true;
}

ID3D12PipelineState* CGpuParticlesDX12::GetRenderPso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt, bool isAdditive)
{
	if (!m_vsRender || !m_psRender || rtvFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsRender->GetBytecode();
	desc.PS = m_psRender->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = 1;
	desc.RTVFormats[0] = rtvFmt;
	desc.DSVFormat = dsvFmt;
	desc.SampleDesc.Count = 1;

	// Rasterizer: no cull (double-sided quads)
	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.FrontCounterClockwise = FALSE;
	desc.RasterizerState.DepthClipEnable = TRUE;

	// Depth: test against scene depth (LESS_EQUAL), depth write OFF
	desc.DepthStencilState.DepthEnable = (dsvFmt != DXGI_FORMAT_UNKNOWN) ? TRUE : FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
	desc.DepthStencilState.StencilEnable = FALSE;

	// Blend: Alpha (SRC_ALPHA, INV_SRC_ALPHA) or Additive (SRC_ALPHA, ONE), preserve scene alpha
	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = FALSE;
	auto& rt0 = desc.BlendState.RenderTarget[0];
	rt0.BlendEnable = TRUE;
	rt0.LogicOpEnable = FALSE;
	rt0.SrcBlend = D3D12_BLEND_SRC_ALPHA;
	rt0.DestBlend = isAdditive ? D3D12_BLEND_ONE : D3D12_BLEND_INV_SRC_ALPHA;
	rt0.BlendOp = D3D12_BLEND_OP_ADD;
	rt0.SrcBlendAlpha = D3D12_BLEND_ZERO;
	rt0.DestBlendAlpha = D3D12_BLEND_ONE;
	rt0.BlendOpAlpha = D3D12_BLEND_OP_ADD;
	rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;
	std::fill_n(desc.BlendState.RenderTarget + 1, 7, rt0);

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsRender->GetHash();
	key.psHash = m_psRender->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1; // Bindless RootSig B
	key.renderStateHash =
		(uint64_t(rtvFmt) << 0) ^
		(uint64_t(dsvFmt) << 16) ^
		(uint64_t(isAdditive ? 1u : 0u) << 32) ^
		0x5041525449434C45ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

void CGpuParticlesDX12::DispatchInitPool(ID3D12GraphicsCommandList* cmd)
{
	auto& dev = xrDX12::CDx12Device::Instance();
	auto& be = xrDX12::CDx12Backend::Instance();

	m_deadListBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_countersBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	m_indirectArgsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

	SGpuParticleSimCB initCb{};
	initCb.vCounts[0] = m_capacity;
	const auto cbSlice = xrDX12::NativePass::UploadCB(&initCb, sizeof(initCb));
	if (!cbSlice.IsValid())
		return;

	u32 rc[16]{};
	rc[0] = m_deadListBuf.GetUav().index;
	rc[1] = m_countersBuf.GetUav().index;
	rc[2] = m_indirectArgsBuf.GetUav().index;

	be.DispatchBindless(m_csInitPool.get(), (m_capacity + 63u) / 64u, 1u, 1u, rc, cbSlice.gpuAddr, 0);
	dev.QueueUavBarrier(cmd, m_deadListBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());
	dev.QueueUavBarrier(cmd, m_indirectArgsBuf.GetResource());

	m_alivePing = 0;
	m_poolInitialized = true;
	m_needPoolInit = false;
}

bool CGpuParticlesDX12::SimulateAndRender(
	const SR5ViewContext& vc,
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* posRt,
	ID3DDepthStencilView* depthDsv,
	xrDX12::CDx12NativeTexture2D* hizTex,
	CNativeWindField* windField,
	CNativeLighting* lighting,
	u32 width,
	u32 height,
	bool isSVP)
{
	if (!IsEnabled())
		return false;
	if (!sceneRt || !sceneRt->IsValid() || !posRt || !posRt->IsValid() || width == 0 || height == 0)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved() || !cmd)
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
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
	} resetGuard{ be, false };

	// SVP path: never simulate — only re-render already-simulated Main buckets with SVP camera
	if (isSVP)
	{
		if (!m_poolInitialized || !m_everSpawned || !m_shadersReady.load(std::memory_order_acquire) || !m_drawIndexedSig)
			return false;
	}
	else
	{
		// Drain CPU spawn queue once per Main frame
		m_spawnDrain.clear();
		{
			xrCriticalSectionGuard guard(&m_queueLock);
			if (!m_spawnQueue.empty())
				m_spawnDrain.swap(m_spawnQueue);
		}
		const u32 spawnCount = static_cast<u32>(std::min<size_t>(m_spawnDrain.size(), kMaxSpawnsPerFrame));
		m_lastSpawned.store(spawnCount, std::memory_order_relaxed);
		if (spawnCount > 0)
			m_totalSpawned.fetch_add(spawnCount, std::memory_order_relaxed);

		// Fast zero-cost early-out if no particle has ever been spawned since startup / level load
		if (spawnCount == 0 && !m_everSpawned)
			return false;

		if (!EnsureShaders())
			return false;
		if (!EnsureBuffers(static_cast<u32>(ps_r5_gpu_particles_max)))
			return false;

		PIX_EVENT(NATIVE_GPU_PARTICLES_SIM);

		be.SetRenderTargets(0, nullptr, nullptr);
		resetGuard.armed = true;

		if (m_needPoolInit || !m_poolInitialized)
			DispatchInitPool(cmd);

		if (spawnCount > 0)
		{
			if (!m_spawnBuf.UploadData(cmd, dev.GetFrameIndex(), m_spawnDrain.data(), sizeof(SGpuParticleSpawn) * spawnCount))
				return false;
			m_everSpawned = true;
		}

		// Build simulation CB
		const bool hasHiZ = (hizTex && hizTex->IsValid() && hizTex->GetSrv().IsValid());
		const bool hasWind = (windField && windField->IsReady());
		const float windAngle = vc.fWindDirection;

		SGpuParticleSimCB simCb{};
		simCb.mView     = vc.mView;
		simCb.mInvView  = vc.mInvView;
		simCb.mViewProj = vc.mViewProj;
		simCb.vProjParams.set(vc.mProj._11, vc.mProj._22, vc.mProj._31, vc.mProj._32);
		simCb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
		simCb.vSimParams.set(
			std::clamp(vc.fDeltaTime, 0.0f, 0.05f),
			vc.fTimeSec,
			1.0f,
			(ps_r5_gpu_particles_collide != 0 && hasHiZ) ? 1.0f : 0.0f);
		if (hasWind)
			simCb.vWindOrigin = windField->GetFieldOriginParams();
		else
			simCb.vWindOrigin.set(0.0f, 0.0f, CNativeWindField::FIELD_WORLD_SIZE, 1.0f / float(CNativeWindField::FIELD_RES));
		simCb.vWindGlobal.set(std::sin(windAngle), std::cos(windAngle), vc.fWindStrength, hasWind ? 1.0f : 0.0f);
		simCb.vCameraPos.set(vc.vCameraPos.x, vc.vCameraPos.y, vc.vCameraPos.z, hasHiZ ? 1.0f : 0.0f);
		simCb.vCounts[0] = m_capacity;
		simCb.vCounts[1] = spawnCount;
		simCb.vCounts[2] = vc.frameIndex;
		simCb.vCounts[3] = 0u;

		const auto simCbSlice = xrDX12::NativePass::UploadCB(&simCb, sizeof(simCb));
		if (!simCbSlice.IsValid())
			return false;

		xrDX12::CDx12NativeBuffer& aliveIn  = m_aliveListBuf[m_alivePing];
		xrDX12::CDx12NativeBuffer& aliveOut = m_aliveListBuf[m_alivePing ^ 1u];

		// 1. CSPrepareFrame (1 thread): reserve spawn slots & write Simulate DispatchIndirect args
		m_countersBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_indirectArgsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		{
			u32 rc[16]{};
			rc[0] = m_countersBuf.GetUav().index;
			rc[1] = m_indirectArgsBuf.GetUav().index;
			be.DispatchBindless(m_csPrepareFrame.get(), 1u, 1u, 1u, rc, simCbSlice.gpuAddr, 0);
		}
		dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_indirectArgsBuf.GetResource());

		// 2. CSSpawnParticles (only if spawnCount > 0)
		if (spawnCount > 0)
		{
			m_spawnBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			m_deadListBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			m_particlePoolBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			aliveIn.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

			u32 rc[16]{};
			rc[0] = m_spawnBuf.GetSrv().index;
			rc[1] = m_deadListBuf.GetUav().index;
			rc[2] = m_particlePoolBuf.GetUav().index;
			rc[3] = aliveIn.GetUav().index;
			rc[4] = m_countersBuf.GetUav().index;
			be.DispatchBindless(m_csSpawn.get(), (spawnCount + 63u) / 64u, 1u, 1u, rc, simCbSlice.gpuAddr, 0);

			// Order CSSpawnParticles reads/writes before CSSimulateParticles writes g_DeadList & g_Counters
			dev.QueueUavBarrier(cmd, m_particlePoolBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_deadListBuf.GetResource());
			dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());
		}

		// 3. CSSimulateParticles via ExecuteIndirect(m_dispatchSig, offset 40)
		m_particlePoolBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		aliveIn.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		aliveOut.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_aliveAlphaBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_aliveAddBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_deadListBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_countersBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_indirectArgsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

		if (hasHiZ)
			hizTex->TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
		posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);

		u32 windSrvIdx = be.GetNullSrv().index;
		if (hasWind)
		{
			auto wb = windField->GetWindFieldSrvBind();
			if (wb.srv.IsValid())
			{
				if (wb.res && wb.statePtr)
				{
					const D3D12_RESOURCE_STATES target = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
					if (*wb.statePtr != target)
					{
						dev.QueueTransition(cmd, wb.res, *wb.statePtr, target, false, false);
						*wb.statePtr = target;
					}
				}
				windSrvIdx = wb.srv.index;
			}
		}

		{
			ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
			xrDX12::SComputePsoKey psoKey{};
			psoKey.csHash = m_csSimulate->GetHash();
			psoKey.usesBindlessRootSig = true;
			D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
			psoDesc.pRootSignature = bindlessRS;
			psoDesc.CS = m_csSimulate->GetBytecode();
			ID3D12PipelineState* simPso = xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(psoKey, psoDesc);
			if (!simPso)
				return false;

			const xrDX12::SDescriptorIndex smpLinear = xrDX12::NativePass::SmpLinearClamp();
			u32 rc[16]{};
			rc[0]  = m_particlePoolBuf.GetUav().index;
			rc[1]  = aliveIn.GetSrv().index;
			rc[2]  = aliveOut.GetUav().index;
			rc[3]  = m_aliveAlphaBuf.GetUav().index;
			rc[4]  = m_aliveAddBuf.GetUav().index;
			rc[5]  = m_deadListBuf.GetUav().index;
			rc[6]  = m_countersBuf.GetUav().index;
			rc[7]  = hasHiZ ? hizTex->GetSrv().index : be.GetNullSrv().index;
			rc[8]  = posRt->GetSrvIndex().index;
			rc[9]  = windSrvIdx;
			rc[10] = smpLinear.IsValid() ? smpLinear.index : xrDX12::kSamplerLinearClamp;

			dev.FlushBarriers(cmd);
			cmd->SetComputeRootSignature(bindlessRS);
			cmd->SetPipelineState(simPso);
			cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
			cmd->SetComputeRootConstantBufferView(1, simCbSlice.gpuAddr);
			cmd->SetComputeRootConstantBufferView(2, be.GetNullCbvAddr());
			cmd->ExecuteIndirect(m_dispatchSig.Get(), 1u, m_indirectArgsBuf.GetResource(), 40u, nullptr, 0);
		}

		dev.QueueUavBarrier(cmd, m_particlePoolBuf.GetResource());
		dev.QueueUavBarrier(cmd, aliveOut.GetResource());
		dev.QueueUavBarrier(cmd, m_aliveAlphaBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_aliveAddBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_deadListBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());

		// 4. CSFinalizeArgs (1 thread): commit aliveNext -> aliveCurr & populate DrawIndexedIndirect args
		m_indirectArgsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		{
			u32 rc[16]{};
			rc[0] = m_countersBuf.GetUav().index;
			rc[1] = m_indirectArgsBuf.GetUav().index;
			be.DispatchBindless(m_csFinalizeArgs.get(), 1u, 1u, 1u, rc, simCbSlice.gpuAddr, 0);
		}
		dev.QueueUavBarrier(cmd, m_countersBuf.GetResource());
		dev.QueueUavBarrier(cmd, m_indirectArgsBuf.GetResource());

		// Flip ping-pong alive buffer index for next frame
		m_alivePing ^= 1u;
		m_simDispatches.fetch_add(1u, std::memory_order_relaxed);
	}

	// ========================================================================
	// Render Phase: Alpha-Blended Bucket (offset 0) -> Additive Bucket (offset 20)
	// ========================================================================
	PIX_EVENT(NATIVE_GPU_PARTICLES_RENDER);

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS || !m_drawIndexedSig || !m_quadIb.IsValid())
		return false;

	// Resolve DSV handle & format (depth test ON, depth write OFF)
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

	ID3D12PipelineState* alphaPso = GetRenderPso(sceneRt->GetFormat(), hasDsv ? dsvFmt : DXGI_FORMAT_UNKNOWN, false);
	ID3D12PipelineState* addPso   = GetRenderPso(sceneRt->GetFormat(), hasDsv ? dsvFmt : DXGI_FORMAT_UNKNOWN, true);
	if (!alphaPso || !addPso)
		return false;

	// Transition render inputs/outputs
	const D3D12_RESOURCE_STATES srvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	m_particlePoolBuf.TransitionTo(cmd, srvAll);
	m_aliveAlphaBuf.TransitionTo(cmd, srvAll);
	m_aliveAddBuf.TransitionTo(cmd, srvAll);
	m_indirectArgsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	sceneRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);

	// Clustered lighting bindings (Main view only — cluster grid is in Main view space)
	xrDX12::NativePass::SSrvBind clLights{}, clGrid{}, clIndices{};
	Fvector4 clParams{ 16.0f, 9.0f, 24.0f, 0.0f };
	Fvector4 clDepth{ 0.2f, 350.0f, 1.0f, 0.0f };
	bool hasClusters = false;
	if (!isSVP && lighting && lighting->HasClustersThisFrame())
	{
		if (lighting->GetClusterBindings(clLights, clGrid, clIndices, clParams, clDepth))
		{
			lighting->TransitionClustersToSrv(cmd);
			hasClusters = true;
		}
	}

	dev.FlushBarriers(cmd);

	// Camera world right & up from mInvView rows 0 and 1 (X-Ray row-vector convention)
	Fvector camRight{ vc.mInvView._11, vc.mInvView._12, vc.mInvView._13 };
	Fvector camUp{ vc.mInvView._21, vc.mInvView._22, vc.mInvView._23 };
	camRight.normalize_safe();
	camUp.normalize_safe();

	const float fogNear = vc.fFogNear;
	const float fogFar  = std::max(vc.fFogFar, fogNear + 1.0f);

	SGpuParticleRenderCB rcb{};
	rcb.mView     = vc.mView;
	rcb.mViewProj = vc.mViewProj;
	rcb.vProjParams.set(vc.mProj._11, vc.mProj._22, vc.mProj._31, vc.mProj._32);
	rcb.vCameraRight.set(camRight.x, camRight.y, camRight.z, 0.35f);
	rcb.vCameraUp.set(camUp.x, camUp.y, camUp.z, isSVP ? 1.0f : 0.0f);
	rcb.vCameraPos.set(vc.vCameraPos.x, vc.vCameraPos.y, vc.vCameraPos.z, 0.0f);
	rcb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	rcb.vSunDirWorld.set(vc.vSunDir.x, vc.vSunDir.y, vc.vSunDir.z, vc.sunActive ? 1.0f : 0.0f);
	rcb.vSunColor.set(vc.vSunColor.x, vc.vSunColor.y, vc.vSunColor.z, vc.fSunIntensity);
	rcb.vHemiColor.set(vc.vHemiColor.x, vc.vHemiColor.y, vc.vHemiColor.z, vc.isUnderground ? 1.0f : 0.0f);
	rcb.vAmbientColor.set(vc.vAmbientColor.x, vc.vAmbientColor.y, vc.vAmbientColor.z, hasClusters ? 1.0f : 0.0f);
	rcb.vFogColor.set(vc.vFogColor.x, vc.vFogColor.y, vc.vFogColor.z, fogNear);
	rcb.vFogParams.set(1.0f / (fogFar - fogNear), fogFar, vc.fTimeSec, 0.0f);
	rcb.vClusterParams = clParams;
	rcb.vClusterDepth  = clDepth;

	const auto cbAlpha = xrDX12::NativePass::UploadCB(&rcb, sizeof(rcb));
	rcb.vCameraPos.w = 1.0f; // isAdditivePass
	const auto cbAdd   = xrDX12::NativePass::UploadCB(&rcb, sizeof(rcb));
	if (!cbAlpha.IsValid() || !cbAdd.IsValid())
		return false;

	resetGuard.armed = true;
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
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->IASetIndexBuffer(&ibv);

	cmd->SetGraphicsRootSignature(bindlessRS);

	const xrDX12::SDescriptorIndex smpLinear = xrDX12::NativePass::SmpLinearClamp();
	u32 rc[16]{};
	rc[0] = m_particlePoolBuf.GetSrv().index;
	rc[1] = m_aliveAlphaBuf.GetSrv().index;
	rc[2] = posRt->GetSrvIndex().index;
	rc[3] = hasClusters ? clLights.srv.index  : be.GetNullSrv().index;
	rc[4] = hasClusters ? clGrid.srv.index    : be.GetNullSrv().index;
	rc[5] = hasClusters ? clIndices.srv.index : be.GetNullSrv().index;
	rc[6] = smpLinear.IsValid() ? smpLinear.index : xrDX12::kSamplerLinearClamp;

	// Bucket 1: Alpha-blended particles (lit smoke / dust)
	cmd->SetPipelineState(alphaPso);
	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbAlpha.gpuAddr);
	cmd->SetGraphicsRootConstantBufferView(2, be.GetNullCbvAddr());
	cmd->ExecuteIndirect(m_drawIndexedSig.Get(), 1u, m_indirectArgsBuf.GetResource(), 0u, nullptr, 0);

	// Bucket 2: Additive particles (embers / sparks / anomaly motes)
	rc[1] = m_aliveAddBuf.GetSrv().index;
	cmd->SetPipelineState(addPso);
	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbAdd.gpuAddr);
	cmd->SetGraphicsRootConstantBufferView(2, be.GetNullCbvAddr());
	cmd->ExecuteIndirect(m_drawIndexedSig.Get(), 1u, m_indirectArgsBuf.GetResource(), 20u, nullptr, 0);

	// resetGuard destructor restores backend & RCache dirty state cleanly on all exit paths
	m_renderDraws.fetch_add(2u, std::memory_order_relaxed);
	return true;
}

void CGpuParticlesDX12::Clear()
{
	{
		xrCriticalSectionGuard guard(&m_queueLock);
		m_spawnQueue.clear();
		m_spawnDrain.clear();
	}
	{
		xrCriticalSectionGuard guard(&m_companionLock);
		std::memset(m_companionSlots, 0, sizeof(m_companionSlots));
		m_companionFrameBudget = 0;
	}
	m_alivePing = 0;
	m_needPoolInit = true;
	m_everSpawned = false;
	m_lastSpawned.store(0u, std::memory_order_relaxed);
}

void CGpuParticlesDX12::OnDeviceReset()
{
	Clear();
	m_particlePoolBuf.Destroy();
	m_deadListBuf.Destroy();
	m_aliveListBuf[0].Destroy();
	m_aliveListBuf[1].Destroy();
	m_aliveAlphaBuf.Destroy();
	m_aliveAddBuf.Destroy();
	m_countersBuf.Destroy();
	m_indirectArgsBuf.Destroy();
	m_spawnBuf.Destroy();
	m_quadIb.Destroy(0);
	m_drawIndexedSig.Reset();
	m_dispatchSig.Reset();

	m_csInitPool.reset();
	m_csPrepareFrame.reset();
	m_csSpawn.reset();
	m_csSimulate.reset();
	m_csFinalizeArgs.reset();
	m_vsRender.reset();
	m_psRender.reset();

	m_capacity = 0;
	m_poolInitialized = false;
	m_needPoolInit = true;
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
}

void CGpuParticlesDX12::Destroy()
{
	OnDeviceReset();
	m_totalSpawned.store(0u, std::memory_order_relaxed);
	m_simDispatches.store(0u, std::memory_order_relaxed);
	m_renderDraws.store(0u, std::memory_order_relaxed);
}

void CGpuParticlesDX12::GetTelemetry(
	bool& outEnabled,
	bool& outShadersReady,
	u32& outCapacity,
	bool& outCollide,
	u32& outLastSpawned,
	u64& outTotalSpawned,
	u32& outSimDispatches,
	u32& outRenderDraws) const
{
	outEnabled       = IsEnabled();
	outShadersReady  = IsShaderReady();
	outCapacity      = (m_capacity > 0) ? m_capacity : static_cast<u32>(std::clamp(ps_r5_gpu_particles_max, int(kMinCapacity), int(kMaxCapacity)));
	outCollide       = (ps_r5_gpu_particles_collide != 0);
	outLastSpawned   = m_lastSpawned.load(std::memory_order_relaxed);
	outTotalSpawned  = m_totalSpawned.load(std::memory_order_relaxed);
	outSimDispatches = m_simDispatches.load(std::memory_order_relaxed);
	outRenderDraws   = m_renderDraws.load(std::memory_order_relaxed);
}
