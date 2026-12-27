#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_cloth_sim.h"
#include "r5_console.h"
#include "r5_unified_skin.h"
#include "r5_dxr.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_allocator.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../xrRender/FSkinned.h"
#include "../xrRender/SkeletonX.h"
#include "../xrRender/SkeletonCustom.h"
#include "../xrRender/xrRender_console.h"
#include "../../xrCore/profiler.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	constexpr D3D12_RESOURCE_STATES kVbAndSrvAll =
		D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | kSrvAll;
	constexpr u32 kClothKeepNormal = 0xFFFFFFFFu;

	bool CompileBindlessComputePso(
		const char* file,
		const char* entry,
		std::unique_ptr<xrDX12::CDx12ShaderModule>& outMod,
		ID3D12PipelineState*& outPso)
	{
		ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
		if (!bindlessRS)
			return false;

		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		if (!mod->CompileFileDXIL(file, entry, xrDX12::EShaderStage::Compute))
			return false;

		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
		desc.pRootSignature = bindlessRS;
		desc.CS = mod->GetBytecode();
		xrDX12::SComputePsoKey key{};
		key.csHash = mod->GetHash();
		key.usesBindlessRootSig = true;
		ID3D12PipelineState* pso = xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(key, desc);
		if (!pso)
			return false;

		outMod = std::move(mod);
		outPso = pso;
		return true;
	}

	u64 HashMix64(u64 h, u64 v)
	{
		h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
		return h;
	}

	u64 HashString64(u64 h, const std::string& s)
	{
		for (unsigned char c : s)
			h = (h ^ u64(c)) * 1099511628211ull;
		return h;
	}

	u64 HashFloat64(u64 h, float f)
	{
		u32 bits = 0u;
		std::memcpy(&bits, &f, sizeof(bits));
		return HashMix64(h, u64(bits));
	}

	std::vector<std::string> SplitCsv(const char* raw)
	{
		std::vector<std::string> out;
		if (!raw || !raw[0])
			return out;

		const char* p = raw;
		while (*p)
		{
			while (*p && (*p == ',' || *p == ';' || std::isspace(static_cast<unsigned char>(*p))))
				++p;
			if (!*p)
				break;
			const char* start = p;
			while (*p && *p != ',' && *p != ';')
				++p;
			const char* end = p;
			while (end > start && std::isspace(static_cast<unsigned char>(end[-1])))
				--end;
			if (end > start)
				out.emplace_back(start, static_cast<size_t>(end - start));
		}
		return out;
	}

	void TransformPoint3x4(const Fmatrix& m, const Fvector& src, Fvector& dst)
	{
		dst.x = m._11 * src.x + m._21 * src.y + m._31 * src.z + m._41;
		dst.y = m._12 * src.x + m._22 * src.y + m._32 * src.z + m._42;
		dst.z = m._13 * src.x + m._23 * src.y + m._33 * src.z + m._43;
	}

	struct SVec3QuantKey
	{
		s32 x, y, z;
		bool operator==(const SVec3QuantKey& o) const noexcept
		{
			return x == o.x && y == o.y && z == o.z;
		}
	};

	struct SVec3QuantHash
	{
		size_t operator()(const SVec3QuantKey& k) const noexcept
		{
			u64 h = 14695981039346656037ull;
			h = (h ^ u64(u32(k.x))) * 1099511628211ull;
			h = (h ^ u64(u32(k.y))) * 1099511628211ull;
			h = (h ^ u64(u32(k.z))) * 1099511628211ull;
			return static_cast<size_t>(h);
		}
	};

	u64 PackEdgeKey(u32 a, u32 b)
	{
		const u32 lo = (a < b) ? a : b;
		const u32 hi = (a < b) ? b : a;
		return (u64(lo) << 32) | u64(hi);
	}

	bool ExtractObbCapsuleLocal(const Fobb& obb, Fvector& outP0, Fvector& outP1, float& outRadius)
	{
		const float hx = _abs(obb.m_halfsize.x);
		const float hy = _abs(obb.m_halfsize.y);
		const float hz = _abs(obb.m_halfsize.z);
		if (hx < 1e-4f && hy < 1e-4f && hz < 1e-4f)
			return false;

		Fvector axis;
		float majorHalf = 0.0f;
		float r1 = 0.0f, r2 = 0.0f;
		if (hx >= hy && hx >= hz)
		{
			axis.set(obb.m_rotate.i);
			majorHalf = hx;
			r1 = hy;
			r2 = hz;
		}
		else if (hy >= hx && hy >= hz)
		{
			axis.set(obb.m_rotate.j);
			majorHalf = hy;
			r1 = hx;
			r2 = hz;
		}
		else
		{
			axis.set(obb.m_rotate.k);
			majorHalf = hz;
			r1 = hx;
			r2 = hy;
		}

		const float axisLenSq = axis.square_magnitude();
		if (axisLenSq > 1e-8f)
			axis.mul(1.0f / _sqrt(axisLenSq));
		else
			axis.set(0.0f, 1.0f, 0.0f);

		const float radius = std::max(0.5f * (r1 + r2), 0.015f);
		const float segHalf = std::max(majorHalf - radius * 0.65f, 0.0f);
		outP0.mad(obb.m_translate, axis, -segHalf);
		outP1.mad(obb.m_translate, axis,  segHalf);
		outRadius = radius;
		return true;
	}

	bool ExtractBoneShapeCapsuleLocal(const CBoneData& bd, Fvector& outP0, Fvector& outP1, float& outRadius)
	{
		const SBoneShape& sh = bd.shape;
		switch (sh.type)
		{
		case SBoneShape::stCylinder:
			if (!fis_zero(sh.cylinder.m_height) && !fis_zero(sh.cylinder.m_radius) &&
				sh.cylinder.m_direction.square_magnitude() > 1e-8f)
			{
				Fvector dir = sh.cylinder.m_direction;
				dir.normalize_safe();
				const float r = _abs(sh.cylinder.m_radius);
				const float segHalf = std::max(_abs(sh.cylinder.m_height) * 0.5f - r * 0.5f, 0.0f);
				outP0.mad(sh.cylinder.m_center, dir, -segHalf);
				outP1.mad(sh.cylinder.m_center, dir,  segHalf);
				outRadius = r;
				return true;
			}
			break;
		case SBoneShape::stSphere:
			if (!fis_zero(sh.sphere.R))
			{
				outP0 = sh.sphere.P;
				outP1 = sh.sphere.P;
				outRadius = _abs(sh.sphere.R);
				return true;
			}
			break;
		case SBoneShape::stBox:
			if (ExtractObbCapsuleLocal(sh.box, outP0, outP1, outRadius))
				return true;
			break;
		default:
			break;
		}
		return ExtractObbCapsuleLocal(bd.obb, outP0, outP1, outRadius);
	}
} // namespace

CR5ClothSim& CR5ClothSim::Instance()
{
	static CR5ClothSim s_instance;
	return s_instance;
}

std::string CR5ClothSim::ToLowerTrimmed(const std::string& s)
{
	size_t a = 0;
	while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])))
		++a;
	size_t b = s.size();
	while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
		--b;
	std::string out;
	out.reserve(b - a);
	for (size_t i = a; i < b; ++i)
		out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
	return out;
}

std::string CR5ClothSim::NormalizePath(const char* raw)
{
	if (!raw || !raw[0])
		return {};
	std::string s = ToLowerTrimmed(raw);
	for (char& c : s)
	{
		if (c == '/')
			c = '\\';
	}
	while (!s.empty() && s.front() == '\\')
		s.erase(s.begin());
	if (s.size() >= 4 && s.compare(s.size() - 4, 4, ".ogf") == 0)
		s.resize(s.size() - 4);
	return s;
}

bool CR5ClothSim::MatchWildcard(const std::string& pattern, const std::string& text)
{
	if (pattern.empty())
		return false;
	size_t p = 0, t = 0;
	size_t starP = std::string::npos, starT = 0;
	while (t < text.size())
	{
		if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t]))
		{
			++p;
			++t;
		}
		else if (p < pattern.size() && pattern[p] == '*')
		{
			starP = p++;
			starT = t;
		}
		else if (starP != std::string::npos)
		{
			p = starP + 1;
			t = ++starT;
		}
		else
		{
			return false;
		}
	}
	while (p < pattern.size() && pattern[p] == '*')
		++p;
	return p == pattern.size();
}

bool CR5ClothSim::ParseProfileFromIni(
	const CInifile& ini,
	const char* section,
	bool requireVisuals,
	SClothProfile& outProfile)
{
	if (!section || !section[0] || !ini.section_exist(section))
		return false;

	if (ini.line_exist(section, "enabled") && !ini.r_bool(section, "enabled"))
		return false;

	SClothProfile prof;

	// Visual path patterns (required for configs/cloth_sim/*.ltx, unused for .ogf [cloth_sim] userdata)
	auto parseVisualKey = [&](const char* key)
	{
		if (!ini.line_exist(section, key))
			return;
		LPCSTR val = ini.r_string(section, key);
		for (const std::string& tok : SplitCsv(val))
		{
			std::string norm = NormalizePath(tok.c_str());
			if (!norm.empty())
				prof.visualPatterns.push_back(std::move(norm));
		}
	};
	parseVisualKey("visuals");
	parseVisualKey("visual");
	parseVisualKey("models");
	parseVisualKey("model");
	if (requireVisuals && prof.visualPatterns.empty())
		return false;

	// Cloth bone names (default weight 1.0)
	if (ini.line_exist(section, "bones"))
	{
		for (const std::string& tok : SplitCsv(ini.r_string(section, "bones")))
		{
			std::string pat = ToLowerTrimmed(tok);
			if (!pat.empty())
				prof.clothBones.push_back({ std::move(pat), 1.0f });
		}
	}

	// Explicit per-bone weights: bone_name:0.65, coat_hem*:1.0
	if (ini.line_exist(section, "bone_weights"))
	{
		for (const std::string& tok : SplitCsv(ini.r_string(section, "bone_weights")))
		{
			const size_t colon = tok.find(':');
			if (colon == std::string::npos)
			{
				std::string pat = ToLowerTrimmed(tok);
				if (!pat.empty())
					prof.clothBones.push_back({ std::move(pat), 1.0f });
				continue;
			}
			std::string pat = ToLowerTrimmed(tok.substr(0, colon));
			const float w = clampr(static_cast<float>(std::atof(tok.c_str() + colon + 1)), 0.0f, 1.0f);
			if (pat.empty())
				continue;
			bool updated = false;
			for (auto& bw : prof.clothBones)
			{
				if (bw.pattern == pat)
				{
					bw.weight = w;
					updated = true;
					break;
				}
			}
			if (!updated)
				prof.clothBones.push_back({ std::move(pat), w });
		}
	}

	if (prof.clothBones.empty())
		return false;

	// Optional explicit collider bone list
	if (ini.line_exist(section, "collider_bones"))
	{
		for (const std::string& tok : SplitCsv(ini.r_string(section, "collider_bones")))
		{
			std::string pat = ToLowerTrimmed(tok);
			if (!pat.empty())
				prof.colliderBones.push_back(std::move(pat));
		}
	}

	// Optional per-bone capsule radius overrides: bip01_l_thigh:0.095
	if (ini.line_exist(section, "capsule_radii"))
	{
		for (const std::string& tok : SplitCsv(ini.r_string(section, "capsule_radii")))
		{
			const size_t colon = tok.find(':');
			if (colon == std::string::npos)
				continue;
			std::string pat = ToLowerTrimmed(tok.substr(0, colon));
			const float r = clampr(static_cast<float>(std::atof(tok.c_str() + colon + 1)), 0.01f, 0.60f);
			if (!pat.empty())
				prof.capsuleRadiusOverrides.push_back({ std::move(pat), r });
		}
	}

	// Optional submesh child index filter
	if (ini.line_exist(section, "meshes"))
	{
		for (const std::string& tok : SplitCsv(ini.r_string(section, "meshes")))
		{
			const int idx = std::atoi(tok.c_str());
			if (idx >= 0 && idx < 65535)
				prof.allowedChildIndices.push_back(static_cast<u16>(idx));
		}
	}

	auto readFloatClamped = [&](const char* key, float defVal, float lo, float hi) -> float
	{
		if (!ini.line_exist(section, key))
			return defVal;
		return clampr(ini.r_float(section, key), lo, hi);
	};

	prof.stiffness      = readFloatClamped("stiffness",       0.85f, 0.05f, 1.0f);
	prof.bendStiffness  = readFloatClamped("bend_stiffness",  0.35f, 0.0f,  1.0f);
	prof.damping        = readFloatClamped("damping",         0.06f, 0.0f,  0.50f);
	prof.gravity        = readFloatClamped("gravity",         9.81f, 0.0f,  25.0f);
	prof.windScale      = readFloatClamped("wind_scale",      1.0f,  0.0f,  5.0f);
	prof.maxTether      = readFloatClamped("max_tether",      0.18f, 0.01f, 1.0f);
	prof.minWeight      = readFloatClamped("min_weight",      0.05f, 0.01f, 0.99f);
	prof.capsuleScale   = readFloatClamped("capsule_scale",   1.0f,  0.25f, 2.5f);
	prof.capsulePadding = readFloatClamped("capsule_padding", 0.012f, 0.0f, 0.15f);
	if (ini.line_exist(section, "iterations"))
		prof.iterations = clampr(ini.r_u32(section, "iterations"), 1u, 6u);

	u64 h = 0x434C4F544853494Dull; // "CLOTHSIM"
	for (const auto& bw : prof.clothBones)
	{
		h = HashString64(h, bw.pattern);
		h = HashFloat64(h, bw.weight);
	}
	h = HashFloat64(h, prof.stiffness);
	h = HashFloat64(h, prof.bendStiffness);
	h = HashFloat64(h, prof.minWeight);
	for (u16 idx : prof.allowedChildIndices)
		h = HashMix64(h, u64(idx));
	prof.profileHash = h;

	outProfile = std::move(prof);
	return true;
}

void CR5ClothSim::ReloadAllowlist()
{
	std::vector<SClothProfile> loaded;

	xr_vector<char*>* files = FS.file_list_open("$game_config$", "cloth_sim\\", FS_ListFiles);
	if (files)
	{
		for (u32 i = 0; i < files->size(); ++i)
		{
			const char* relFile = (*files)[i];
			if (!relFile || !relFile[0])
				continue;
			const char* ext = strext(relFile);
			if (!ext || _stricmp(ext, ".ltx") != 0)
				continue;

			string_path relPath, fullPath;
			strconcat(sizeof(relPath), relPath, "cloth_sim\\", relFile);
			FS.update_path(fullPath, "$game_config$", relPath);

			IReader* R = FS.r_open("$game_config$", relPath);
			if (!R)
				continue;

			CInifile ini(R, fullPath);
			FS.r_close(R);

			for (const CInifile::Sect& sect : ini.sections())
			{
				SClothProfile prof;
				if (ParseProfileFromIni(ini, *sect.Name, /*requireVisuals=*/true, prof))
					loaded.push_back(std::move(prof));
			}
		}
		FS.file_list_close(files);
	}

	u32 loadedCount = 0u;
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_allowlistProfiles = std::move(loaded);
		m_allowlistCache.clear();
		m_meshTemplates.clear();
		loadedCount = static_cast<u32>(m_allowlistProfiles.size());
		m_allowlistLoaded.store(true, std::memory_order_release);
	}

	if (loadedCount > 0u)
	{
		Msg("* [DX12 ClothSim] Loaded %u allowlist cloth profile(s) from configs/cloth_sim/*.ltx.",
			loadedCount);
	}
}

bool CR5ClothSim::EnsureShaders()
{
	if (m_shadersReady.load(std::memory_order_acquire))
		return true;
	if (m_shadersAttempted)
		return false;
	m_shadersAttempted = true;

	auto& dev = xrDX12::CDx12Device::Instance();
	const auto& caps = dev.GetCaps();
	if (!dev.IsCreated() || !caps.supportsShaderModel66 || !xrShaderCompiler::IsDxcAvailable())
		return false;

	if (CompileBindlessComputePso("native_cloth_patch.hlsl", "CSPatchUnifiedCloth", m_csPatchUnified, m_psoPatchUnified) &&
		CompileBindlessComputePso("native_cloth_patch.hlsl", "CSPatchLegacyDxrCloth", m_csPatchLegacyDxr, m_psoPatchLegacyDxr))
	{
		m_shadersReady.store(true, std::memory_order_release);
		Msg("* [DX12 ClothSim] SM 6.6 Bindless cloth patch shaders compiled & READY.");
		return true;
	}

	m_csPatchUnified.reset();
	m_csPatchLegacyDxr.reset();
	m_psoPatchUnified = nullptr;
	m_psoPatchLegacyDxr = nullptr;
	Msg("~ [DX12 ClothSim] Failed to compile native_cloth_patch.hlsl; cloth GPU patching disabled.");
	return false;
}

void CR5ClothSim::DrainRetiredBuffers(u64 safeFence)
{
	if (m_retiredBuffers.empty())
		return;
	size_t writeIdx = 0;
	for (size_t i = 0; i < m_retiredBuffers.size(); ++i)
	{
		if (m_retiredBuffers[i].retireFence == 0ull || safeFence >= m_retiredBuffers[i].retireFence)
		{
			if (m_retiredBuffers[i].buf)
				m_retiredBuffers[i].buf->Destroy();
			m_retiredBuffers[i].buf.reset();
		}
		else
		{
			if (writeIdx != i)
				m_retiredBuffers[writeIdx] = std::move(m_retiredBuffers[i]);
			++writeIdx;
		}
	}
	m_retiredBuffers.resize(writeIdx);
}

bool CR5ClothSim::EnsurePatchBufferForSlot(u32 frameSlot, u32 requiredVerts, u64 curFrameFence)
{
	if (requiredVerts == 0u || requiredVerts > kMaxPatchCap)
		return false;
	const u32 slot = frameSlot % xrDX12::kMaxFramesInFlight;
	if (m_patchBuf[slot] && m_patchBuf[slot]->IsValid() && m_patchBufCap[slot] >= requiredVerts)
		return true;

	u32 newCap = std::max(kInitialPatchCap, m_patchBufCap[slot]);
	while (newCap < requiredVerts && newCap < kMaxPatchCap)
		newCap = std::min(newCap * 2u, kMaxPatchCap);
	if (newCap < requiredVerts)
		return false;

	// Fence-deferred retirement of previous buffer so in-flight GPU work never hits UAF (zero stall!)
	if (m_patchBuf[slot] && m_patchBuf[slot]->IsValid())
	{
		const u64 retireFence = std::max(m_patchBufLastFence[slot], curFrameFence);
		m_retiredBuffers.push_back({ std::move(m_patchBuf[slot]), retireFence });
		m_patchBufCap[slot] = 0u;
		m_patchBufLastFence[slot] = 0ull;
	}

	auto newBuf = std::make_unique<xrDX12::CDx12NativeBuffer>();
	char dbgName[48];
	xr_sprintf(dbgName, "R5_ClothPatch_%u", slot);
	if (!newBuf->CreateStructured(dbgName, newCap, sizeof(SClothPatchVertexGPU), false))
		return false;

	m_patchBuf[slot] = std::move(newBuf);
	m_patchBufCap[slot] = newCap;
	m_patchBufLastFence[slot] = 0ull;
	return true;
}

void CR5ClothSim::ReleaseGpuResources()
{
	for (u32 i = 0; i < xrDX12::kMaxFramesInFlight; ++i)
	{
		if (m_patchBuf[i])
		{
			m_patchBuf[i]->Destroy();
			m_patchBuf[i].reset();
		}
		m_patchBufCap[i] = 0u;
		m_patchBufLastFence[i] = 0ull;
	}
	for (auto& r : m_retiredBuffers)
	{
		if (r.buf)
			r.buf->Destroy();
	}
	m_retiredBuffers.clear();
	m_framePatchCpu.clear();
	m_framePatchUploaded = false;
	m_frameUploadedId = kInvalidU32;
}

void CR5ClothSim::ClearAllInstancesLocked()
{
	m_actors.clear();
	m_allowlistCache.clear();
	m_meshTemplates.clear();
	m_activeFrameSkeletons.clear();
	m_activeFrameId = kInvalidU32;
	m_lastActiveActors.store(0u, std::memory_order_relaxed);
	m_lastSimulatedVerts.store(0u, std::memory_order_relaxed);
	m_lastActiveCapsules.store(0u, std::memory_order_relaxed);
	m_lastUnifiedPatches.store(0u, std::memory_order_relaxed);
	m_lastLegacyDxrPatches.store(0u, std::memory_order_relaxed);
}

void CR5ClothSim::PruneExpiredMeshTemplatesLocked()
{
	for (auto it = m_meshTemplates.begin(); it != m_meshTemplates.end(); )
	{
		if (it->second.expired())
			it = m_meshTemplates.erase(it);
		else
			++it;
	}
}

void CR5ClothSim::OnLevelUnload()
{
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		ClearAllInstancesLocked();
		m_allowlistLoaded.store(false, std::memory_order_release);
	}
	ReleaseGpuResources();
	m_wasActiveLastFrame = false;
}

void CR5ClothSim::OnDeviceReset()
{
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		ClearAllInstancesLocked();
		m_allowlistLoaded.store(false, std::memory_order_release);
	}
	ReleaseGpuResources();
	m_wasActiveLastFrame = false;
}

void CR5ClothSim::Destroy()
{
	OnLevelUnload();
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_allowlistProfiles.clear();
	}
	m_csPatchUnified.reset();
	m_csPatchLegacyDxr.reset();
	m_psoPatchUnified = nullptr;
	m_psoPatchLegacyDxr = nullptr;
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
}

void CR5ClothSim::OnDeleteSkeleton(const CKinematics* skeleton)
{
	if (!skeleton)
		return;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	m_actors.erase(skeleton);
	m_allowlistCache.erase(skeleton);
	PruneExpiredMeshTemplatesLocked();
	if (!m_activeFrameSkeletons.empty())
	{
		m_activeFrameSkeletons.erase(
			std::remove(m_activeFrameSkeletons.begin(), m_activeFrameSkeletons.end(), skeleton),
			m_activeFrameSkeletons.end());
	}
}

bool CR5ClothSim::ResolveSkeletonProfileLocked(CKinematics* skeleton, SClothProfile& outProfile)
{
	if (!skeleton)
		return false;

	if (auto it = m_allowlistCache.find(skeleton); it != m_allowlistCache.end())
	{
		if (!it->second.eligible)
			return false;
		outProfile = it->second.profile;
		return true;
	}

	SAllowlistCacheEntry entry{};

	// Priority 1: .ogf userdata [cloth_sim] section (strict explicit opt-in)
	if (CInifile* ud = skeleton->LL_UserData())
	{
		if (ud->section_exist("cloth_sim"))
		{
			SClothProfile prof;
			if (ParseProfileFromIni(*ud, "cloth_sim", /*requireVisuals=*/false, prof))
			{
				entry.eligible = true;
				entry.profile = std::move(prof);
			}
		}
	}

	// Priority 2: visual path match in configs/cloth_sim/*.ltx (strict explicit allowlist)
	if (!entry.eligible && !m_allowlistProfiles.empty())
	{
		const shared_str dbgName = skeleton->dbg_name;
		const std::string normPath = NormalizePath(dbgName.c_str());
		if (!normPath.empty())
		{
			for (const SClothProfile& prof : m_allowlistProfiles)
			{
				for (const std::string& pat : prof.visualPatterns)
				{
					if (MatchWildcard(pat, normPath))
					{
						entry.eligible = true;
						entry.profile = prof;
						break;
					}
				}
				if (entry.eligible)
					break;
			}
		}
	}

	auto [it, _] = m_allowlistCache.emplace(skeleton, std::move(entry));
	if (!it->second.eligible)
		return false;
	outProfile = it->second.profile;
	return true;
}

void CR5ClothSim::BuildActorCapsuleTemplates(
	CKinematics* skeleton,
	const SClothProfile& profile,
	std::vector<SBoneCapsuleTemplate>& outCapsules)
{
	outCapsules.clear();
	if (!skeleton)
		return;

	const u32 boneCount = skeleton->LL_BoneCount();
	if (boneCount == 0u)
		return;

	struct SCandidateCap
	{
		SBoneCapsuleTemplate cap;
		float                volumeScore = 0.0f;
	};
	std::vector<SCandidateCap> candidates;
	candidates.reserve(std::min(boneCount, 128u));

	const bool explicitColliders = !profile.colliderBones.empty();

	for (u32 b = 0; b < boneCount; ++b)
	{
		const char* rawName = skeleton->LL_BoneName_dbg(static_cast<u16>(b));
		const std::string bName = rawName ? ToLowerTrimmed(rawName) : std::string();

		if (explicitColliders)
		{
			bool matched = false;
			for (const std::string& pat : profile.colliderBones)
			{
				if (MatchWildcard(pat, bName))
				{
					matched = true;
					break;
				}
			}
			if (!matched)
				continue;
		}
		else
		{
			// Skip pure cloth bones as solid body colliders
			bool isClothBone = false;
			for (const auto& bw : profile.clothBones)
			{
				if (bw.weight >= profile.minWeight && MatchWildcard(bw.pattern, bName))
				{
					isClothBone = true;
					break;
				}
			}
			if (isClothBone)
				continue;
		}

		CBoneData& bd = skeleton->LL_GetData(static_cast<u16>(b));
		Fvector p0Local, p1Local;
		float radius = 0.0f;
		if (!ExtractBoneShapeCapsuleLocal(bd, p0Local, p1Local, radius))
			continue;

		radius = radius * profile.capsuleScale;
		for (const auto& ov : profile.capsuleRadiusOverrides)
		{
			if (MatchWildcard(ov.pattern, bName))
			{
				radius = ov.weight;
				break;
			}
		}
		radius = clampr(radius + profile.capsulePadding, 0.01f, 0.60f);

		// Convert bone-local capsule endpoints into model bind-pose space ONCE using inverse(m2b_transform)
		const Fmatrix& m2b = bd.m2b_transform;
		const float det =
			m2b._11 * (m2b._22 * m2b._33 - m2b._23 * m2b._32) -
			m2b._12 * (m2b._21 * m2b._33 - m2b._23 * m2b._31) +
			m2b._13 * (m2b._21 * m2b._32 - m2b._22 * m2b._31);
		if (!std::isfinite(det) || fabsf(det) <= 1e-8f)
			continue;

		Fmatrix b2m;
		b2m.invert(m2b);
		SBoneCapsuleTemplate ct;
		ct.boneIdx = static_cast<u16>(b);
		b2m.transform_tiny(ct.p0Bind, p0Local);
		b2m.transform_tiny(ct.p1Bind, p1Local);
		ct.radius = radius;

		if (!_valid(ct.p0Bind) || !_valid(ct.p1Bind))
			continue;

		const float segLen = ct.p0Bind.distance_to(ct.p1Bind);
		const float score = radius * radius * (segLen + radius);
		candidates.push_back({ ct, score });
	}

	// Enforce hard <= 64 bone capsule cap (keeping largest body/limb colliders on 256-bone rigs!)
	const u32 maxCaps = std::min(std::min(boneCount, kMaxBoneColliders), static_cast<u32>(candidates.size()));
	if (candidates.size() > maxCaps)
	{
		std::partial_sort(candidates.begin(), candidates.begin() + maxCaps, candidates.end(),
			[](const SCandidateCap& a, const SCandidateCap& b) { return a.volumeScore > b.volumeScore; });
		candidates.resize(maxCaps);
	}

	outCapsules.reserve(candidates.size());
	for (const SCandidateCap& c : candidates)
		outCapsules.push_back(c.cap);
}

std::shared_ptr<CR5ClothSim::SClothMeshTemplate> CR5ClothSim::GetOrBuildMeshTemplate(
	CKinematics* skeleton,
	CSkeletonX* mesh,
	dxRender_Visual* visual,
	const SClothProfile& profile)
{
	if (!skeleton || !mesh || !visual)
		return nullptr;

	// Optional child index filter
	if (!profile.allowedChildIndices.empty())
	{
		if (std::find(profile.allowedChildIndices.begin(), profile.allowedChildIndices.end(), mesh->ChildIDX) ==
			profile.allowedChildIndices.end())
		{
			return nullptr;
		}
	}

	const void* srcData = nullptr;
	u32 vertCount = 0u;
	u32 vertFmt = 0u;
	if (*mesh->Vertices1W)      { srcData = *mesh->Vertices1W; vertCount = mesh->Vertices1W.size(); vertFmt = 1u; }
	else if (*mesh->Vertices2W) { srcData = *mesh->Vertices2W; vertCount = mesh->Vertices2W.size(); vertFmt = 2u; }
	else if (*mesh->Vertices3W) { srcData = *mesh->Vertices3W; vertCount = mesh->Vertices3W.size(); vertFmt = 3u; }
	else if (*mesh->Vertices4W) { srcData = *mesh->Vertices4W; vertCount = mesh->Vertices4W.size(); vertFmt = 4u; }

	const u32 boneCount = skeleton->LL_BoneCount();
	if (!srcData || vertCount == 0u || boneCount == 0u || boneCount > 256u)
		return nullptr;

	// Extract LOD-0 triangle index range up front (used both for template identity and cloth building)
	const u16* indices = *mesh->m_Indices;
	u32 indexCount = mesh->m_Indices.size();
	if (visual->Type == MT_SKELETON_GEOMDEF_PM)
	{
		const FSlideWindowItem& swi = static_cast<CSkeletonX_PM*>(visual)->GetSWI();
		if (!swi.sw || swi.count == 0u || swi.sw[0].offset + swi.sw[0].num_tris * 3u > indexCount)
			return nullptr;
		indices += swi.sw[0].offset;
		indexCount = swi.sw[0].num_tris * 3u;
	}
	const u32 triCount = indexCount / 3u;
	if (!indices || triCount == 0u)
		return nullptr;

	// Fast rest-pose checksum (first/middle/last vertices + format) to prevent ref_smem pointer aliasing
	auto getRestPos = [&](u32 idx) -> const Fvector&
	{
		if (vertFmt == 1u) return (*mesh->Vertices1W)[idx].P;
		if (vertFmt == 2u) return (*mesh->Vertices2W)[idx].P;
		if (vertFmt == 3u) return (*mesh->Vertices3W)[idx].P;
		return (*mesh->Vertices4W)[idx].P;
	};
	auto hashVec3 = [](u64 h, const Fvector& p) -> u64
	{
		h = HashFloat64(h, p.x);
		h = HashFloat64(h, p.y);
		h = HashFloat64(h, p.z);
		return h;
	};
	u64 posChecksum = HashMix64(0x504F5343484B3634ull, u64(vertFmt));
	posChecksum = hashVec3(posChecksum, getRestPos(0u));
	posChecksum = hashVec3(posChecksum, getRestPos(vertCount / 2u));
	posChecksum = hashVec3(posChecksum, getRestPos(vertCount - 1u));

	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		if (auto it = m_meshTemplates.find(srcData); it != m_meshTemplates.end())
		{
			if (auto cached = it->second.lock())
			{
				if (cached->profileHash == profile.profileHash &&
					cached->vertCount == vertCount &&
					cached->boneCount == boneCount &&
					cached->indexCount == indexCount &&
					cached->posChecksum == posChecksum)
				{
					return cached;
				}
			}
			else
			{
				m_meshTemplates.erase(it);
			}
		}
	}

	// Build per-bone cloth weight LUT from profile bone patterns
	std::vector<float> boneClothWeight(boneCount, 0.0f);
	bool anyClothBone = false;
	for (u32 b = 0; b < boneCount; ++b)
	{
		const char* rawName = skeleton->LL_BoneName_dbg(static_cast<u16>(b));
		if (!rawName || !rawName[0])
			continue;
		const std::string bName = ToLowerTrimmed(rawName);
		float bestW = 0.0f;
		for (const auto& bw : profile.clothBones)
		{
			if (MatchWildcard(bw.pattern, bName))
				bestW = std::max(bestW, bw.weight);
		}
		boneClothWeight[b] = bestW;
		if (bestW >= profile.minWeight)
			anyClothBone = true;
	}

	if (!anyClothBone)
		return nullptr;

	auto tmpl = std::make_shared<SClothMeshTemplate>();
	tmpl->srcDataPtr  = srcData;
	tmpl->vertCount   = vertCount;
	tmpl->boneCount   = boneCount;
	tmpl->indexCount  = indexCount;
	tmpl->posChecksum = posChecksum;
	tmpl->profileHash = profile.profileHash;
	tmpl->hasCloth    = false;

	// 1. Read rest-pose vertices & evaluate cloth weight per vertex (read-only on CSkeletonX!)
	std::vector<SSkinnedVertRef> allVerts(vertCount);
	u32 clothVertFound = 0u;

	auto finalizeVertWeight = [&](SSkinnedVertRef& v)
	{
		float cw = 0.0f;
		for (u8 k = 0; k < v.boneCount; ++k)
		{
			if (v.bones[k] >= boneCount)
				v.bones[k] = 0u;
			cw += v.weights[k] * boneClothWeight[v.bones[k]];
		}
		v.clothWeight = (cw >= profile.minWeight) ? clampr(cw, 0.0f, 1.0f) : 0.0f;
		if (v.clothWeight > 0.0f)
			++clothVertFound;
	};

	if (const vertBoned1W* v1 = *mesh->Vertices1W)
	{
		for (u32 i = 0; i < vertCount; ++i)
		{
			SSkinnedVertRef& dst = allVerts[i];
			dst.restPos = v1[i].P;
			dst.bones[0] = static_cast<u16>(v1[i].matrix);
			dst.weights[0] = 1.0f;
			dst.boneCount = 1u;
			finalizeVertWeight(dst);
		}
	}
	else if (const vertBoned2W* v2 = *mesh->Vertices2W)
	{
		for (u32 i = 0; i < vertCount; ++i)
		{
			SSkinnedVertRef& dst = allVerts[i];
			dst.restPos = v2[i].P;
			dst.bones[0] = v2[i].matrix0;
			dst.bones[1] = v2[i].matrix1;
			dst.weights[0] = 1.0f - v2[i].w;
			dst.weights[1] = v2[i].w;
			dst.boneCount = 2u;
			finalizeVertWeight(dst);
		}
	}
	else if (const vertBoned3W* v3 = *mesh->Vertices3W)
	{
		for (u32 i = 0; i < vertCount; ++i)
		{
			SSkinnedVertRef& dst = allVerts[i];
			dst.restPos = v3[i].P;
			dst.bones[0] = v3[i].m[0];
			dst.bones[1] = v3[i].m[1];
			dst.bones[2] = v3[i].m[2];
			dst.weights[0] = v3[i].w[0];
			dst.weights[1] = v3[i].w[1];
			dst.weights[2] = std::max(0.0f, 1.0f - v3[i].w[0] - v3[i].w[1]);
			dst.boneCount = 3u;
			finalizeVertWeight(dst);
		}
	}
	else
	{
		const vertBoned4W* v4 = *mesh->Vertices4W;
		for (u32 i = 0; i < vertCount; ++i)
		{
			SSkinnedVertRef& dst = allVerts[i];
			dst.restPos = v4[i].P;
			dst.bones[0] = v4[i].m[0];
			dst.bones[1] = v4[i].m[1];
			dst.bones[2] = v4[i].m[2];
			dst.bones[3] = v4[i].m[3];
			dst.weights[0] = v4[i].w[0];
			dst.weights[1] = v4[i].w[1];
			dst.weights[2] = v4[i].w[2];
			dst.weights[3] = std::max(0.0f, 1.0f - v4[i].w[0] - v4[i].w[1] - v4[i].w[2]);
			dst.boneCount = 4u;
			finalizeVertWeight(dst);
		}
	}

	if (clothVertFound == 0u)
		return nullptr;

	// 2. Weld UV-seam coincident vertices (quantized to 0.5 mm) so cloth NEVER tears along UV seams!
	std::unordered_map<SVec3QuantKey, u32, SVec3QuantHash> posToWeld;
	posToWeld.reserve(vertCount);
	std::vector<u32> vertToWeld(vertCount, kInvalidU32);
	std::vector<SSkinnedVertRef> weldVerts;
	weldVerts.reserve(vertCount);

	for (u32 i = 0; i < vertCount; ++i)
	{
		const Fvector& p = allVerts[i].restPos;
		const SVec3QuantKey key{
			static_cast<s32>(std::lround(p.x * 2000.0f)),
			static_cast<s32>(std::lround(p.y * 2000.0f)),
			static_cast<s32>(std::lround(p.z * 2000.0f))
		};
		auto [it, inserted] = posToWeld.emplace(key, static_cast<u32>(weldVerts.size()));
		if (inserted)
		{
			weldVerts.push_back(allVerts[i]);
		}
		else
		{
			// Conservative seam pinning: if any split vertex on a seam is pinned, keep seam pinned
			weldVerts[it->second].clothWeight = std::min(weldVerts[it->second].clothWeight, allVerts[i].clothWeight);
		}
		vertToWeld[i] = it->second;
	}

	// 3. Identify triangles touching at least one dynamic cloth weld vertex
	const u32 numWelds = static_cast<u32>(weldVerts.size());
	std::vector<u8> weldActive(numWelds, 0u);
	std::vector<SClothTriangle> rawClothTris;
	rawClothTris.reserve(triCount / 2u);

	for (u32 t = 0; t < triCount; ++t)
	{
		const u16 i0 = indices[t * 3u + 0u];
		const u16 i1 = indices[t * 3u + 1u];
		const u16 i2 = indices[t * 3u + 2u];
		if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount)
			continue;
		const u32 w0 = vertToWeld[i0];
		const u32 w1 = vertToWeld[i1];
		const u32 w2 = vertToWeld[i2];
		if (w0 == w1 || w1 == w2 || w2 == w0)
			continue;
		if (weldVerts[w0].clothWeight > 0.0f || weldVerts[w1].clothWeight > 0.0f || weldVerts[w2].clothWeight > 0.0f)
		{
			weldActive[w0] = 1u;
			weldActive[w1] = 1u;
			weldActive[w2] = 1u;
			rawClothTris.push_back({ w0, w1, w2 });
		}
	}

	if (rawClothTris.empty())
		return nullptr;

	// 4. Compact particles: [0 .. numFree-1] dynamic cloth, [numFree .. total-1] pinned anchors
	std::vector<u32> weldToParticle(numWelds, kInvalidU32);
	for (u32 w = 0; w < numWelds; ++w)
	{
		if (weldActive[w] && weldVerts[w].clothWeight > 0.0f)
		{
			weldToParticle[w] = static_cast<u32>(tmpl->particles.size());
			tmpl->particles.push_back(weldVerts[w]);
			tmpl->invMass.push_back(weldVerts[w].clothWeight);
		}
	}
	tmpl->numFreeParticles = static_cast<u32>(tmpl->particles.size());
	if (tmpl->numFreeParticles == 0u)
		return nullptr;

	for (u32 w = 0; w < numWelds; ++w)
	{
		if (weldActive[w] && weldVerts[w].clothWeight <= 0.0f)
		{
			weldToParticle[w] = static_cast<u32>(tmpl->particles.size());
			tmpl->particles.push_back(weldVerts[w]);
			tmpl->invMass.push_back(0.0f);
		}
	}

	// Remap cloth triangles & build deduplicated structural + bend constraints
	tmpl->clothTriangles.reserve(rawClothTris.size());
	std::unordered_map<u64, u32> edgeOppVert;
	edgeOppVert.reserve(rawClothTris.size() * 2u);
	std::unordered_set<u64> addedConstraints;
	addedConstraints.reserve(rawClothTris.size() * 3u);

	auto addConstraint = [&](u32 pa, u32 pb, float stiff)
	{
		if (pa == pb)
			return;
		if (tmpl->invMass[pa] <= 0.0f && tmpl->invMass[pb] <= 0.0f)
			return;
		const u64 ek = PackEdgeKey(pa, pb);
		if (!addedConstraints.insert(ek).second)
			return;
		const float restLen = tmpl->particles[pa].restPos.distance_to(tmpl->particles[pb].restPos);
		if (restLen < 1e-5f)
			return;
		tmpl->constraints.push_back({ pa, pb, restLen, stiff });
	};

	for (const SClothTriangle& rt : rawClothTris)
	{
		const u32 p0 = weldToParticle[rt.p0];
		const u32 p1 = weldToParticle[rt.p1];
		const u32 p2 = weldToParticle[rt.p2];
		if (p0 == kInvalidU32 || p1 == kInvalidU32 || p2 == kInvalidU32)
			continue;
		tmpl->clothTriangles.push_back({ p0, p1, p2 });

		const u32 triVerts[3] = { p0, p1, p2 };
		for (int e = 0; e < 3; ++e)
		{
			const u32 ea = triVerts[e];
			const u32 eb = triVerts[(e + 1) % 3];
			const u32 opp = triVerts[(e + 2) % 3];
			addConstraint(ea, eb, profile.stiffness);

			if (profile.bendStiffness > 1e-4f)
			{
				const u64 ek = PackEdgeKey(ea, eb);
				auto [it, inserted] = edgeOppVert.emplace(ek, opp);
				if (!inserted && it->second != opp)
					addConstraint(it->second, opp, profile.bendStiffness);
			}
		}
	}

	// Build scatter map for all mesh vertices belonging to a dynamic cloth particle
	tmpl->patchVertToParticle.reserve(vertCount);
	for (u32 v = 0; v < vertCount; ++v)
	{
		const u32 w = vertToWeld[v];
		const u32 p = (w < numWelds) ? weldToParticle[w] : kInvalidU32;
		if (p < tmpl->numFreeParticles)
			tmpl->patchVertToParticle.emplace_back(v, p);
	}

	tmpl->hasCloth = !tmpl->patchVertToParticle.empty();
	if (tmpl->hasCloth)
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_meshTemplates[srcData] = tmpl;
	}
	return tmpl;
}

bool CR5ClothSim::CaptureBoneMatrices(CKinematics* K, std::vector<Fmatrix>& outMats)
{
	if (!K)
		return false;
	const u32 boneCount = K->LL_BoneCount();
	if (boneCount == 0u || boneCount > 256u)
		return false;

	outMats.resize(boneCount);

	const bool hasArena = g_rt_bone_arena.active &&
		K->m_rt_bone_frame == g_rt_bone_arena.frame_id &&
		K->m_rt_bone_count == boneCount;
	if (hasArena)
	{
		xrCriticalSectionGuard guard(&g_rt_bone_arena.lock);
		if (size_t(K->m_rt_bone_offset) + size_t(boneCount) <= g_rt_bone_arena.matrices.size())
		{
			for (u32 b = 0; b < boneCount; ++b)
				outMats[b] = g_rt_bone_arena.matrices[K->m_rt_bone_offset + b];
			return true;
		}
	}

	xrCriticalSectionGuard guard(&K->UCalc_Mutex);
	for (u32 b = 0; b < boneCount; ++b)
		outMats[b] = K->LL_GetBoneInstance(static_cast<u16>(b)).mRenderTransform;
	return true;
}

void CR5ClothSim::SimulateActor(
	SClothActorInstance& actor,
	float dt,
	bool paused,
	const Fvector& worldWindVel,
	float simTime)
{
	if (actor.poseTransforms.empty() || actor.meshes.empty())
		return;

	const u32 boneCount = static_cast<u32>(actor.poseTransforms.size());
	const Fmatrix& worldXform = actor.curWorldXform;

	// Compute world-to-model inverse once per actor
	Fmatrix invWorldXform;
	invWorldXform.invert(worldXform);

	// Approximate uniform world scale for capsule radii
	const float sx = worldXform.i.magnitude();
	const float sy = worldXform.j.magnitude();
	const float sz = worldXform.k.magnitude();
	const float worldScale = clampr((sx + sy + sz) * (1.0f / 3.0f), 0.1f, 10.0f);

	// Detect actor teleport (> 2.5 m single-frame jump) and non-consecutive frame re-entry
	const bool consecutive = actor.isConsecutiveFrame;
	const bool teleported = !actor.hasPrevXform ||
		(worldXform.c.distance_to_sqr(actor.prevWorldXform.c) > kTeleportThreshold * kTeleportThreshold);

	// Build world-space bone capsules (<= 64)
	SBoneCapsuleWorld capsules[kMaxBoneColliders];
	u32 capsuleCount = 0u;
	for (const SBoneCapsuleTemplate& ct : actor.capsuleTemplates)
	{
		if (capsuleCount >= kMaxBoneColliders || ct.boneIdx >= boneCount)
			continue;
		Fvector p0Model, p1Model;
		TransformPoint3x4(actor.poseTransforms[ct.boneIdx], ct.p0Bind, p0Model);
		TransformPoint3x4(actor.poseTransforms[ct.boneIdx], ct.p1Bind, p1Model);
		SBoneCapsuleWorld& cw = capsules[capsuleCount];
		TransformPoint3x4(worldXform, p0Model, cw.p0);
		TransformPoint3x4(worldXform, p1Model, cw.p1);
		cw.radius = ct.radius * worldScale;
		if (_valid(cw.p0) && _valid(cw.p1))
			++capsuleCount;
	}

	const SClothProfile& cfg = actor.profile;
	const float dampingKeep = clampr(std::pow(clampr(1.0f - cfg.damping, 0.01f, 0.999f), dt * 60.0f), 0.5f, 1.0f);
	const float dtSq = dt * dt;
	const float maxStepVel = 12.0f * std::max(dt, 1.0f / 240.0f);
	const float maxStepVelSq = maxStepVel * maxStepVel;
	const Fvector gravityAccel{ 0.0f, -cfg.gravity, 0.0f };

	for (SClothMeshState& ms : actor.meshes)
	{
		if (!ms.tmpl || !ms.tmpl->hasCloth)
			continue;

		const SClothMeshTemplate& T = *ms.tmpl;
		const u32 numParts = static_cast<u32>(T.particles.size());
		const u32 numFree = T.numFreeParticles;

		if (ms.currWorld.size() != numParts)
		{
			ms.currWorld.resize(numParts);
			ms.prevWorld.resize(numParts);
			ms.targetModel.resize(numParts);
			ms.targetWorld.resize(numParts);
			ms.currModel.resize(numParts);
			ms.prevModel.resize(numParts);
			ms.normalAccum.resize(numParts);
			ms.packedNormals.assign(numParts, kClothKeepNormal);
			ms.initialized = false;
		}

		// 1. Evaluate exact skinned animation target in model-local & world space
		for (u32 i = 0; i < numParts; ++i)
		{
			const SSkinnedVertRef& v = T.particles[i];
			Fvector posed{ 0.0f, 0.0f, 0.0f };
			for (u8 k = 0; k < v.boneCount; ++k)
			{
				const float w = v.weights[k];
				if (w <= 0.0f)
					continue;
				const u16 b = (v.bones[k] < boneCount) ? v.bones[k] : 0u;
				Fvector tp;
				TransformPoint3x4(actor.poseTransforms[b], v.restPos, tp);
				posed.mad(tp, w);
			}
			ms.targetModel[i] = posed;
			TransformPoint3x4(worldXform, posed, ms.targetWorld[i]);
		}

		if (!ms.initialized || teleported)
		{
			for (u32 i = 0; i < numParts; ++i)
			{
				ms.currWorld[i] = ms.targetWorld[i];
				ms.prevWorld[i] = ms.targetWorld[i];
				ms.currModel[i] = ms.targetModel[i];
				ms.prevModel[i] = ms.targetModel[i];
			}
			ms.initialized = true;
		}
		else if (paused || dt <= 1e-6f)
		{
			// Freeze simulation cleanly during pause / Photo Mode (zero motion vectors!)
			for (u32 i = 0; i < numParts; ++i)
				ms.prevModel[i] = ms.currModel[i];
		}
		else
		{
			// Save previous frame's model-local position for exact 1-frame TAA/DLSS/FSR motion vectors
			for (u32 i = 0; i < numParts; ++i)
				ms.prevModel[i] = ms.currModel[i];

			// 2. Verlet integration with gravity + spatially varying weather wind
			const bool hasWind = (cfg.windScale > 1e-4f) && (worldWindVel.square_magnitude() > 1e-4f);
			for (u32 i = 0; i < numFree; ++i)
			{
				Fvector vel;
				vel.sub(ms.currWorld[i], ms.prevWorld[i]);
				vel.mul(dampingKeep);
				const float vSq = vel.square_magnitude();
				if (vSq > maxStepVelSq)
					vel.mul(maxStepVel / _sqrt(vSq));

				Fvector accel = gravityAccel;
				if (hasWind)
				{
					const Fvector& wp = ms.currWorld[i];
					const float gust = 0.65f + 0.35f * _sin(simTime * 2.7f + wp.x * 1.9f + wp.z * 1.3f + wp.y * 0.7f);
					const float flutter = 0.20f * _cos(simTime * 5.3f + wp.x * 3.7f - wp.z * 2.9f);
					// Relative aerodynamic drag toward wind velocity
					Fvector windForce;
					windForce.set(
						worldWindVel.x * gust - worldWindVel.z * flutter,
						worldWindVel.y * 0.25f + flutter * 0.35f,
						worldWindVel.z * gust + worldWindVel.x * flutter);
					accel.mad(windForce, cfg.windScale * 2.4f);
				}

				ms.prevWorld[i] = ms.currWorld[i];
				ms.currWorld[i].add(vel);
				ms.currWorld[i].mad(accel, dtSq);
			}
			for (u32 i = numFree; i < numParts; ++i)
			{
				ms.prevWorld[i] = ms.targetWorld[i];
				ms.currWorld[i] = ms.targetWorld[i];
			}

			// 3. Gauss-Seidel PBD constraint + tether + bone-capsule projection iterations
			const u32 iters = clampr(cfg.iterations, 1u, 6u);
			for (u32 iter = 0; iter < iters; ++iter)
			{
				// 3a. Distance constraints (structural + bend)
				for (const SDistConstraint& c : T.constraints)
				{
					const float wA = T.invMass[c.a];
					const float wB = T.invMass[c.b];
					const float wSum = wA + wB;
					if (wSum <= 1e-6f)
						continue;

					Fvector diff;
					diff.sub(ms.currWorld[c.b], ms.currWorld[c.a]);
					const float distSq = diff.square_magnitude();
					if (distSq < 1e-10f)
						continue;
					const float dist = _sqrt(distSq);
					const float corr = ((dist - c.restLen * worldScale) / dist) * (c.stiffness / wSum);
					if (wA > 0.0f)
						ms.currWorld[c.a].mad(diff,  corr * wA);
					if (wB > 0.0f)
						ms.currWorld[c.b].mad(diff, -corr * wB);
				}

				// 3b. Smooth max-distance tether to skinned pose (prevents detachment / explosion)
				for (u32 i = 0; i < numFree; ++i)
				{
					const float maxDist = cfg.maxTether * worldScale * T.particles[i].clothWeight;
					Fvector delta;
					delta.sub(ms.currWorld[i], ms.targetWorld[i]);
					const float dSq = delta.square_magnitude();
					if (dSq > maxDist * maxDist && dSq > 1e-10f)
					{
						ms.currWorld[i].mad(ms.targetWorld[i], delta, maxDist / _sqrt(dSq));
					}
				}

				// 3c. Bone-hull capsule collision projection (<= 64 capsules)
				for (u32 i = 0; i < numFree; ++i)
				{
					Fvector& p = ms.currWorld[i];
					for (u32 ci = 0; ci < capsuleCount; ++ci)
					{
						const SBoneCapsuleWorld& cap = capsules[ci];
						Fvector ab;
						ab.sub(cap.p1, cap.p0);
						const float abLenSq = ab.square_magnitude();
						float t = 0.0f;
						if (abLenSq > 1e-8f)
						{
							Fvector ap;
							ap.sub(p, cap.p0);
							t = clampr(ap.dotproduct(ab) / abLenSq, 0.0f, 1.0f);
						}
						Fvector closest;
						closest.mad(cap.p0, ab, t);

						Fvector d;
						d.sub(p, closest);
						const float dSq = d.square_magnitude();
						const float rSq = cap.radius * cap.radius;
						if (dSq < rSq)
						{
							if (dSq > 1e-10f)
							{
								p.mad(closest, d, cap.radius / _sqrt(dSq));
							}
							else
							{
								// Fallback push along skinned target direction
								Fvector fallbackDir;
								fallbackDir.sub(ms.targetWorld[i], closest);
								const float fbSq = fallbackDir.square_magnitude();
								if (fbSq > 1e-8f)
									p.mad(closest, fallbackDir, cap.radius / _sqrt(fbSq));
								else
									p.set(closest.x, closest.y, closest.z + cap.radius);
							}
						}
					}
				}
			}

			// 4. NaN / Inf safety guard + transform back to model-local space
			bool anyNan = false;
			for (u32 i = 0; i < numFree; ++i)
			{
				if (!_valid(ms.currWorld[i]))
				{
					anyNan = true;
					break;
				}
			}
			if (anyNan)
			{
				for (u32 i = 0; i < numParts; ++i)
				{
					ms.currWorld[i] = ms.targetWorld[i];
					ms.prevWorld[i] = ms.targetWorld[i];
					ms.currModel[i] = ms.targetModel[i];
					ms.prevModel[i] = ms.targetModel[i];
				}
			}
			else
			{
				for (u32 i = 0; i < numFree; ++i)
					TransformPoint3x4(invWorldXform, ms.currWorld[i], ms.currModel[i]);
				for (u32 i = numFree; i < numParts; ++i)
					ms.currModel[i] = ms.targetModel[i];
			}
		}

		// Reset previous-frame model positions on non-consecutive frames (matches SkeletonX Matrix_Prev reset)
		if (!consecutive)
		{
			for (u32 i = 0; i < numParts; ++i)
				ms.prevModel[i] = ms.currModel[i];
		}

		// 5. Recompute smooth area-weighted normals in model-local space for dynamic cloth vertices
		for (u32 i = 0; i < numFree; ++i)
			ms.normalAccum[i].set(0.0f, 0.0f, 0.0f);

		for (const SClothTriangle& tri : T.clothTriangles)
		{
			const Fvector& p0 = ms.currModel[tri.p0];
			const Fvector& p1 = ms.currModel[tri.p1];
			const Fvector& p2 = ms.currModel[tri.p2];
			Fvector e1, e2, fn;
			e1.sub(p1, p0);
			e2.sub(p2, p0);
			fn.crossproduct(e1, e2);
			if (tri.p0 < numFree) ms.normalAccum[tri.p0].add(fn);
			if (tri.p1 < numFree) ms.normalAccum[tri.p1].add(fn);
			if (tri.p2 < numFree) ms.normalAccum[tri.p2].add(fn);
		}

		for (u32 i = 0; i < numFree; ++i)
		{
			const float lenSq = ms.normalAccum[i].square_magnitude();
			if (lenSq > 1e-10f)
				ms.packedNormals[i] = CUnifiedSkinManager::PackOctNormal(ms.normalAccum[i]);
			else
				ms.packedNormals[i] = kClothKeepNormal;
		}
	}

	actor.prevWorldXform = worldXform;
	actor.hasPrevXform = true;
}

bool CR5ClothSim::UploadFramePatchBuffer(ID3D12GraphicsCommandList* cmd, u32 frameSlot, u64 curFrameFence)
{
	if (m_framePatchCpu.empty())
		return false;
	if (m_framePatchUploaded && m_frameUploadedId == m_activeFrameId)
		return true;

	const u32 totalVerts = static_cast<u32>(m_framePatchCpu.size());
	if (!EnsurePatchBufferForSlot(frameSlot, totalVerts, curFrameFence))
		return false;

	const u32 slot = frameSlot % xrDX12::kMaxFramesInFlight;
	auto& buf = *m_patchBuf[slot];
	if (!buf.UploadData(cmd, frameSlot, m_framePatchCpu.data(), u64(totalVerts) * sizeof(SClothPatchVertexGPU)))
		return false;

	buf.TransitionTo(cmd, kSrvAll);
	xrDX12::CDx12Device::Instance().FlushBarriers(cmd);

	m_patchBufLastFence[slot] = std::max(m_patchBufLastFence[slot], curFrameFence);
	m_framePatchUploaded = true;
	m_frameUploadedId = m_activeFrameId;
	m_frameUploadedSlot = slot;
	return true;
}

void CR5ClothSim::UpdateAndPatchUnified(
	const R_dsgraph::RenderQueueArray& dynPasses,
	const R_dsgraph::mapDSGraphItems<float, true>& dynSorted,
	const Fvector& camPos,
	u32 frameIndex)
{
	m_lastActiveActors.store(0u, std::memory_order_relaxed);
	m_lastSimulatedVerts.store(0u, std::memory_order_relaxed);
	m_lastActiveCapsules.store(0u, std::memory_order_relaxed);
	m_lastUnifiedPatches.store(0u, std::memory_order_relaxed);
	m_lastLegacyDxrPatches.store(0u, std::memory_order_relaxed);
	m_framePatchCpu.clear();
	m_framePatchUploaded = false;

	auto retireActiveState = [&]()
	{
		bool anyPatchBuf = false;
		for (u32 i = 0; i < xrDX12::kMaxFramesInFlight; ++i)
		{
			if (m_patchBuf[i] && m_patchBuf[i]->IsValid())
			{
				anyPatchBuf = true;
				break;
			}
		}
		if (m_wasActiveLastFrame || anyPatchBuf || !m_retiredBuffers.empty())
		{
			auto& dev = xrDX12::CDx12Device::Instance();
			const u64 curFence = dev.IsCreated() ? dev.GetCurrentFrameFenceTarget() : 0ull;
			const u64 safeFence = dev.IsCreated() ? dev.GetSafeReclaimFence() : u64(-1);
			if (m_wasActiveLastFrame || anyPatchBuf)
			{
				{
					std::lock_guard<std::mutex> lock(m_stateMutex);
					m_actors.clear();
					PruneExpiredMeshTemplatesLocked();
					m_activeFrameSkeletons.clear();
					m_activeFrameId = kInvalidU32;
				}
				for (u32 i = 0; i < xrDX12::kMaxFramesInFlight; ++i)
				{
					if (m_patchBuf[i] && m_patchBuf[i]->IsValid())
					{
						m_retiredBuffers.push_back({ std::move(m_patchBuf[i]), std::max(m_patchBufLastFence[i], curFence) });
						m_patchBufCap[i] = 0u;
						m_patchBufLastFence[i] = 0ull;
					}
				}
				m_wasActiveLastFrame = false;
			}
			DrainRetiredBuffers(safeFence);
		}
	};

	// Strictly opt-in: ZERO VRAM, ZERO TBB work, ZERO GPU dispatches when off!
	if (!ps_r4_native_graphics || !ps_r5_cloth_sim)
	{
		retireActiveState();
		return;
	}

	auto& uni = CUnifiedSkinManager::Instance();
	const bool wantUnified = (ps_r5_unified_skin != 0 && uni.IsFrameActive());
	const bool wantLegacyDxr = ((ps_r5_dxr != 0 || (ps_r5_rt_rain != 0 && ps_r5_rt_rain_shelter_dxr != 0) || ps_r5_stealth_dynamic_lights != 0) &&
		ps_r5_dxr_dynamic_tlas != 0);
	if (!wantUnified && !wantLegacyDxr)
	{
		retireActiveState();
		return;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || !cmd)
		return;

	if (!m_allowlistLoaded.load(std::memory_order_acquire))
		ReloadAllowlist();

	PROF_EVENT("CR5ClothSim::UpdateAndPatchUnified", PROF_CAT(Rendering));
	PIX_EVENT(R5_CLOTH_SIM);

	const u64 safeFence = dev.GetSafeReclaimFence();
	const u64 curFrameFence = dev.GetCurrentFrameFenceTarget();
	DrainRetiredBuffers(safeFence);

	// 1. Collect allowlisted dynamic skeletons within r5_cloth_max_dist
	const float maxDist = clampr(ps_r5_cloth_max_dist, 5.0f, 100.0f);
	const float maxDistSq = maxDist * maxDist;
	const u32 maxActors = static_cast<u32>(clampr(ps_r5_cloth_max_actors, 1, int(kMaxActorsCap)));

	struct SClothCandidate
	{
		CKinematics* skeleton = nullptr;
		Fmatrix      xform = Fidentity;
		float        distSq = 0.0f;
		SClothProfile profile;
		std::vector<std::pair<CSkeletonX*, dxRender_Visual*>> meshes;
	};

	static std::vector<SClothCandidate> s_candidates;
	static std::unordered_map<const CKinematics*, u32> s_candMap;
	s_candidates.clear();
	s_candMap.clear();

	{
		std::lock_guard<std::mutex> lock(m_stateMutex);

		auto visitItem = [&](const R_dsgraph::DSGraphItem<u32, false>* itemU32,
			const R_dsgraph::DSGraphItem<float, true>* itemF)
		{
			dxRender_Visual* visual = itemU32 ? itemU32->pVisual : itemF->pVisual;
			const Fmatrix* mat = itemU32 ? itemU32->pMatrix : itemF->pMatrix;
			const bool isHud = itemU32 ? itemU32->b_hud_mode : itemF->b_hud_mode;
			if (!visual || !mat || isHud)
				return;
			if (visual->Type != MT_SKELETON_GEOMDEF_ST && visual->Type != MT_SKELETON_GEOMDEF_PM)
				return;

			CSkeletonX* skelMesh = (visual->Type == MT_SKELETON_GEOMDEF_ST)
				? static_cast<CSkeletonX*>(static_cast<CSkeletonX_ST*>(visual))
				: static_cast<CSkeletonX*>(static_cast<CSkeletonX_PM*>(visual));
			if (!skelMesh || !skelMesh->Parent || skelMesh->uses_single_bone_transform())
				return;

			CKinematics* K = skelMesh->Parent;
			if (auto it = s_candMap.find(K); it != s_candMap.end())
			{
				auto& ml = s_candidates[it->second].meshes;
				for (const auto& pair : ml)
				{
					if (pair.first == skelMesh)
						return;
				}
				ml.emplace_back(skelMesh, visual);
				return;
			}

			// Distance cull BEFORE allowlist lookup on far actors
			Fvector center;
			mat->transform_tiny(center, K->vis.sphere.P);
			const float d2 = center.distance_to_sqr(camPos);
			if (d2 > maxDistSq)
				return;

			SClothProfile prof;
			if (!ResolveSkeletonProfileLocked(K, prof))
				return;

			const u32 idx = static_cast<u32>(s_candidates.size());
			s_candMap.emplace(K, idx);
			SClothCandidate cand;
			cand.skeleton = K;
			cand.xform = *mat;
			cand.distSq = d2;
			cand.profile = std::move(prof);
			cand.meshes.emplace_back(skelMesh, visual);
			s_candidates.push_back(std::move(cand));
		};

		for (u32 prio = 0; prio < 2u; ++prio)
		{
			for (u32 p = 0; p < SHADER_PASSES_MAX; ++p)
			{
				for (const auto& pkt : dynPasses[prio][p])
					visitItem(&pkt.item, nullptr);
			}
		}
		for (const auto& item : dynSorted)
			visitItem(nullptr, &item);
	}

	if (s_candidates.empty())
	{
		// Evict unused actors once fence-safe & >= kMaxFramesInFlight frames old
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_activeFrameSkeletons.clear();
		m_activeFrameId = frameIndex;
		bool evictedAny = false;
		for (auto it = m_actors.begin(); it != m_actors.end(); )
		{
			const auto& a = *it->second;
			const bool frameSafe = (frameIndex > a.lastUsedFrame) &&
				((frameIndex - a.lastUsedFrame) >= xrDX12::kMaxFramesInFlight);
			const bool fenceSafe = (a.lastUsedFence == 0ull) || (safeFence >= a.lastUsedFence);
			if (frameSafe && fenceSafe)
			{
				it = m_actors.erase(it);
				evictedAny = true;
			}
			else
				++it;
		}
		if (evictedAny || (frameIndex & 63u) == 0u)
			PruneExpiredMeshTemplatesLocked();
		m_wasActiveLastFrame = !m_actors.empty();
		return;
	}

	// Sort closest-first and cap to <= maxActors (<= 16)
	if (s_candidates.size() > maxActors)
	{
		std::partial_sort(s_candidates.begin(), s_candidates.begin() + maxActors, s_candidates.end(),
			[](const SClothCandidate& a, const SClothCandidate& b) { return a.distSq < b.distSq; });
		s_candidates.resize(maxActors);
	}
	else
	{
		std::sort(s_candidates.begin(), s_candidates.end(),
			[](const SClothCandidate& a, const SClothCandidate& b) { return a.distSq < b.distSq; });
	}

	// 2. Build/acquire actor instances & mesh templates (outside m_stateMutex for bone/mesh reads!)
	struct SActiveActorEntry
	{
		CKinematics*                         skeleton = nullptr;
		std::shared_ptr<SClothActorInstance> inst;
	};
	static std::vector<SActiveActorEntry> s_activeBatch;
	s_activeBatch.clear();
	s_activeBatch.reserve(s_candidates.size());

	for (const SClothCandidate& cand : s_candidates)
	{
		std::shared_ptr<SClothActorInstance> inst;
		bool isNew = false;
		{
			std::lock_guard<std::mutex> lock(m_stateMutex);
			auto it = m_actors.find(cand.skeleton);
			if (it != m_actors.end())
			{
				inst = it->second;
			}
			else
			{
				inst = std::make_shared<SClothActorInstance>();
				inst->skeleton = cand.skeleton;
				inst->profile = cand.profile;
				m_actors.emplace(cand.skeleton, inst);
				isNew = true;
			}
		}

		if (isNew || inst->profile.profileHash != cand.profile.profileHash)
		{
			inst->profile = cand.profile;
			BuildActorCapsuleTemplates(cand.skeleton, inst->profile, inst->capsuleTemplates);
			inst->meshes.clear();
			inst->hasPrevXform = false;
		}

		// Ensure each visible cloth-bearing submesh has a state entry
		bool anyClothMesh = false;
		for (const auto& [skelMesh, visual] : cand.meshes)
		{
			auto tmpl = GetOrBuildMeshTemplate(cand.skeleton, skelMesh, visual, inst->profile);
			if (!tmpl || !tmpl->hasCloth)
				continue;
			anyClothMesh = true;

			bool found = false;
			for (SClothMeshState& ms : inst->meshes)
			{
				if (ms.mesh == skelMesh)
				{
					if (ms.tmpl != tmpl)
					{
						ms.tmpl = tmpl;
						ms.initialized = false;
					}
					found = true;
					break;
				}
			}
			if (!found)
			{
				SClothMeshState ms;
				ms.mesh = skelMesh;
				ms.tmpl = tmpl;
				inst->meshes.push_back(std::move(ms));
			}
		}

		if (!anyClothMesh)
			continue;

		// Capture skeleton bone pose snapshot OUTSIDE m_stateMutex (g_rt_bone_arena or UCalc_Mutex)
		if (!CaptureBoneMatrices(cand.skeleton, inst->poseTransforms))
			continue;
		inst->poseBoneCount = static_cast<u32>(inst->poseTransforms.size());
		inst->curWorldXform = cand.xform;
		inst->isConsecutiveFrame = inst->hasPrevXform && (frameIndex == inst->lastUsedFrame + 1u);
		inst->lastUsedFrame = frameIndex;
		inst->lastUsedFence = std::max(inst->lastUsedFence, curFrameFence);
		inst->activeFrame = frameIndex;
		s_activeBatch.push_back({ cand.skeleton, std::move(inst) });
	}

	// Evict unused actors (frameIndex - lastUsedFrame >= kMaxFramesInFlight AND fence-safe)
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_activeFrameSkeletons.clear();
		m_activeFrameId = frameIndex;

		bool evictedAny = false;
		for (auto it = m_actors.begin(); it != m_actors.end(); )
		{
			const auto& a = *it->second;
			const bool frameSafe = (frameIndex > a.lastUsedFrame) &&
				((frameIndex - a.lastUsedFrame) >= xrDX12::kMaxFramesInFlight);
			const bool fenceSafe = (a.lastUsedFence == 0ull) || (safeFence >= a.lastUsedFence);
			if (frameSafe && fenceSafe)
			{
				it = m_actors.erase(it);
				evictedAny = true;
			}
			else
				++it;
		}
		if (evictedAny || (frameIndex & 63u) == 0u)
			PruneExpiredMeshTemplatesLocked();
	}

	m_wasActiveLastFrame = !s_activeBatch.empty();
	if (s_activeBatch.empty())
		return;

	// 3. Compute fixed-clamped dt & world wind velocity from Device.m_rt_env (zeroed underground)
	const bool onRT = CRenderThread::IsOnRenderThread();
	const bool paused = (Device.Paused() != FALSE);
	const float rawDt = onRT ? Device.m_rt_view.fTimeDelta : Device.fTimeDelta;
	const float dt = paused ? 0.0f : clampr(rawDt, 0.0f, 1.0f / 30.0f);
	if (!paused)
		m_simTimeAccum += dt;

	Fvector worldWindVel{ 0.0f, 0.0f, 0.0f };
	if (!ps_ssfx_is_underground && Device.m_rt_env.valid)
	{
		const float windDir = Device.m_rt_env.wind_direction;
		const float windSpeed = std::max(Device.m_rt_env.wind_velocity * 0.004f,
			Device.m_rt_env.wind_strength_factor * 4.5f);
		const float clampedSpeed = clampr(windSpeed, 0.0f, 12.0f);
		worldWindVel.set(_sin(windDir) * clampedSpeed, 0.0f, _cos(windDir) * clampedSpeed);
	}

	// 4. Run PBD Bone-Hull Cloth solver in parallel across <= 16 actors via TBB
	const float simTime = m_simTimeAccum;
	if (s_activeBatch.size() > 1u)
	{
		tbb::parallel_for(tbb::blocked_range<size_t>(0, s_activeBatch.size()),
			[&](const tbb::blocked_range<size_t>& r)
			{
				for (size_t i = r.begin(); i < r.end(); ++i)
					SimulateActor(*s_activeBatch[i].inst, dt, paused, worldWindVel, simTime);
			});
	}
	else
	{
		SimulateActor(*s_activeBatch[0].inst, dt, paused, worldWindVel, simTime);
	}

	// 5. Pack simulated cloth vertices into contiguous CPU staging array for GPU patch dispatch
	u32 totalVerts = 0u;
	u32 totalCapsules = 0u;
	u32 activePatchedActors = 0u;
	static std::vector<const CKinematics*> s_patchedSkeletons;
	s_patchedSkeletons.clear();
	s_patchedSkeletons.reserve(s_activeBatch.size());

	for (const auto& entry : s_activeBatch)
	{
		SClothActorInstance& actor = *entry.inst;
		bool actorHasPatch = false;
		for (SClothMeshState& ms : actor.meshes)
		{
			if (!ms.tmpl || !ms.tmpl->hasCloth)
			{
				ms.patchOffset = kInvalidU32;
				ms.patchCount = 0u;
				continue;
			}
			const u32 cnt = static_cast<u32>(ms.tmpl->patchVertToParticle.size());
			if (cnt == 0u || totalVerts + cnt > kMaxPatchCap)
			{
				ms.patchOffset = kInvalidU32;
				ms.patchCount = 0u;
				continue;
			}
			ms.patchOffset = totalVerts;
			ms.patchCount = cnt;
			totalVerts += cnt;
			actorHasPatch = true;
		}
		if (actorHasPatch)
		{
			++activePatchedActors;
			totalCapsules += static_cast<u32>(actor.capsuleTemplates.size());
			s_patchedSkeletons.push_back(entry.skeleton);
		}
	}

	if (!s_patchedSkeletons.empty())
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_activeFrameSkeletons.clear();
		m_activeFrameSkeletons.reserve(s_patchedSkeletons.size());
		for (const CKinematics* sk : s_patchedSkeletons)
		{
			if (m_actors.find(sk) != m_actors.end())
				m_activeFrameSkeletons.push_back(sk);
		}
	}

	m_lastActiveActors.store(activePatchedActors, std::memory_order_relaxed);
	m_lastSimulatedVerts.store(totalVerts, std::memory_order_relaxed);
	m_lastActiveCapsules.store(totalCapsules, std::memory_order_relaxed);

	if (totalVerts == 0u)
		return;

	m_framePatchCpu.resize(totalVerts);
	for (const auto& entry : s_activeBatch)
	{
		const SClothActorInstance& actor = *entry.inst;
		for (const SClothMeshState& ms : actor.meshes)
		{
			if (ms.patchOffset == kInvalidU32 || ms.patchCount == 0u || !ms.tmpl)
				continue;
			const auto& map = ms.tmpl->patchVertToParticle;
			SClothPatchVertexGPU* dst = m_framePatchCpu.data() + ms.patchOffset;
			for (u32 k = 0; k < ms.patchCount; ++k)
			{
				const u32 meshVertIdx = map[k].first;
				const u32 partIdx = map[k].second;
				dst[k].currPos = ms.currModel[partIdx];
				dst[k].vertIdx = meshVertIdx;
				dst[k].prevPos = ms.prevModel[partIdx];
				dst[k].packedNormal = ms.packedNormals[partIdx];
			}
		}
	}

	// 6. Unified Compute Skinning path (DEFAULT): patch SkinnedPos, SkinnedPosPrev, SkinnedAttrs + DXR mirror!
	if (!wantUnified)
		return;

	if (!EnsureShaders())
		return;

	struct SUnifiedPatchJob
	{
		u32 patchFirst   = 0u;
		u32 patchCount   = 0u;
		u32 uniFirstVert = 0u;
		u32 uniVertCount = 0u;
		u32 dxrVertBase  = kInvalidU32;
		bool hasDxrMirror = false;
	};
	static std::vector<SUnifiedPatchJob> s_uniJobs;
	s_uniJobs.clear();

	xrDX12::CDx12NativeBuffer* dxrVertsBuf = CDxrManagerDX12::Instance().GetDxrVertsBuffer();
	const bool dxrMirrorCapable = (wantLegacyDxr &&
		CDxrManagerDX12::Instance().IsReady() && dxrVertsBuf && dxrVertsBuf->IsValid() && dxrVertsBuf->GetUav().IsValid());
	bool anyDxrMirrorPatch = false;

	for (const auto& entry : s_activeBatch)
	{
		const SClothActorInstance& actor = *entry.inst;
		for (const SClothMeshState& ms : actor.meshes)
		{
			if (ms.patchOffset == kInvalidU32 || ms.patchCount == 0u)
				continue;
			u32 uFirst = 0u, uVerts = 0u, dxrBase = kInvalidU32;
			bool hasMirror = false;
			if (!uni.LookupActiveMeshForCloth(actor.skeleton, ms.mesh, uFirst, uVerts, dxrBase, hasMirror))
				continue;
			const bool patchDxr = dxrMirrorCapable && hasMirror && (dxrBase != kInvalidU32);
			s_uniJobs.push_back({ ms.patchOffset, ms.patchCount, uFirst, uVerts, patchDxr ? dxrBase : kInvalidU32, patchDxr });
			if (patchDxr)
				anyDxrMirrorPatch = true;
		}
	}

	if (s_uniJobs.empty())
		return;

	if (!UploadFramePatchBuffer(cmd, dev.GetFrameIndex(), curFrameFence))
		return;

	auto& posBuf   = uni.GetSkinnedPosBufferMut();
	auto& prevBuf  = uni.GetSkinnedPosPrevBufferMut();
	auto& attrsBuf = uni.GetSkinnedAttrsBufferMut();
	if (!posBuf.IsValid() || !prevBuf.IsValid() || !attrsBuf.IsValid())
		return;

	posBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	prevBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	attrsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	if (anyDxrMirrorPatch && dxrVertsBuf)
		dxrVertsBuf->TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	dev.FlushBarriers(cmd);

	cmd->SetComputeRootSignature(xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig());
	cmd->SetPipelineState(m_psoPatchUnified);

	const u32 patchSrvIdx = m_patchBuf[m_frameUploadedSlot]->GetSrv().index;
	const u32 posUavIdx   = posBuf.GetUav().index;
	const u32 prevUavIdx  = prevBuf.GetUav().index;
	const u32 attrsUavIdx = attrsBuf.GetUav().index;
	const u32 dxrUavIdx   = (anyDxrMirrorPatch && dxrVertsBuf) ? dxrVertsBuf->GetUav().index : kInvalidU32;

	for (const SUnifiedPatchJob& job : s_uniJobs)
	{
		u32 rc[16]{};
		rc[0] = patchSrvIdx;
		rc[1] = posUavIdx;
		rc[2] = prevUavIdx;
		rc[3] = attrsUavIdx;
		rc[4] = job.hasDxrMirror ? dxrUavIdx : kInvalidU32;
		rc[5] = job.patchFirst;
		rc[6] = job.patchCount;
		rc[7] = job.uniFirstVert;
		rc[8] = job.uniVertCount;
		rc[9] = job.hasDxrMirror ? job.dxrVertBase : kInvalidU32;
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch((job.patchCount + 63u) / 64u, 1u, 1u);
	}

	// UAV barriers + transition back to Raster IA + DXR BLAS / SRV
	dev.QueueUavBarrier(cmd, posBuf.GetResource());
	dev.QueueUavBarrier(cmd, prevBuf.GetResource());
	dev.QueueUavBarrier(cmd, attrsBuf.GetResource());
	if (anyDxrMirrorPatch && dxrVertsBuf)
		dev.QueueUavBarrier(cmd, dxrVertsBuf->GetResource());
	dev.FlushBarriers(cmd);

	posBuf.TransitionTo(cmd, kVbAndSrvAll);
	prevBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
	attrsBuf.TransitionTo(cmd, kVbAndSrvAll);
	if (anyDxrMirrorPatch && dxrVertsBuf)
		dxrVertsBuf->TransitionTo(cmd, kSrvAll);
	dev.FlushBarriers(cmd);

	xrDX12::CDx12Backend::Instance().InvalidateBoundPipeline();
	m_lastUnifiedPatches.store(static_cast<u32>(s_uniJobs.size()), std::memory_order_relaxed);
}

void CR5ClothSim::PatchLegacyDxrBuffers(
	ID3D12GraphicsCommandList* cmd,
	xrDX12::CDx12NativeBuffer& dxrVertsBuf,
	const std::vector<SLegacyDxrClothTarget>& targets)
{
	if (!ps_r4_native_graphics || !ps_r5_cloth_sim || !cmd || !dxrVertsBuf.IsValid() ||
		!dxrVertsBuf.GetUav().IsValid() || targets.empty() || m_framePatchCpu.empty())
	{
		return;
	}
	if (!EnsureShaders())
		return;

	struct SLegacyPatchJob
	{
		u32 patchFirst  = 0u;
		u32 patchCount  = 0u;
		u32 dxrVertBase = kInvalidU32;
		u32 vertCount   = 0u;
	};
	static std::vector<SLegacyPatchJob> s_legacyJobs;
	s_legacyJobs.clear();

	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		for (const SLegacyDxrClothTarget& t : targets)
		{
			if (!t.skeleton || !t.mesh || t.dxrVertBase == kInvalidU32 || t.vertCount == 0u)
				continue;
			auto it = m_actors.find(t.skeleton);
			if (it == m_actors.end() || it->second->activeFrame != m_activeFrameId)
				continue;
			for (const SClothMeshState& ms : it->second->meshes)
			{
				if (ms.mesh == t.mesh && ms.patchOffset != kInvalidU32 && ms.patchCount > 0u)
				{
					s_legacyJobs.push_back({ ms.patchOffset, ms.patchCount, t.dxrVertBase, t.vertCount });
					break;
				}
			}
		}
	}

	if (s_legacyJobs.empty())
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	const u64 curFrameFence = dev.GetCurrentFrameFenceTarget();
	if (!UploadFramePatchBuffer(cmd, dev.GetFrameIndex(), curFrameFence))
		return;

	// Ensure prior Step-3 legacy skinning writes to dxrVertsBuf are visible before cloth patching
	dev.QueueUavBarrier(cmd, dxrVertsBuf.GetResource());
	dev.FlushBarriers(cmd);

	cmd->SetComputeRootSignature(xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig());
	cmd->SetPipelineState(m_psoPatchLegacyDxr);

	const u32 patchSrvIdx = m_patchBuf[m_frameUploadedSlot]->GetSrv().index;
	const u32 dxrUavIdx   = dxrVertsBuf.GetUav().index;

	for (const SLegacyPatchJob& job : s_legacyJobs)
	{
		u32 rc[16]{};
		rc[0] = patchSrvIdx;
		rc[1] = kInvalidU32;
		rc[2] = kInvalidU32;
		rc[3] = kInvalidU32;
		rc[4] = dxrUavIdx;
		rc[5] = job.patchFirst;
		rc[6] = job.patchCount;
		rc[7] = 0u;
		rc[8] = job.vertCount;
		rc[9] = job.dxrVertBase;
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->Dispatch((job.patchCount + 63u) / 64u, 1u, 1u);
	}

	dev.QueueUavBarrier(cmd, dxrVertsBuf.GetResource());
	dev.FlushBarriers(cmd);

	m_lastLegacyDxrPatches.fetch_add(static_cast<u32>(s_legacyJobs.size()), std::memory_order_relaxed);
}

bool CR5ClothSim::IsSkeletonActiveThisFrame(const CKinematics* skeleton) const
{
	if (!ps_r4_native_graphics || !ps_r5_cloth_sim || !skeleton)
		return false;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	for (const CKinematics* k : m_activeFrameSkeletons)
	{
		if (k == skeleton)
			return true;
	}
	return false;
}

void CR5ClothSim::GetTelemetry(
	bool& outEnabled,
	bool& outShaderReady,
	u32& outAllowlistEntries,
	u32& outActiveActors,
	u32& outSimulatedVerts,
	u32& outActiveCapsules,
	u32& outUnifiedPatches,
	u32& outLegacyDxrPatches) const
{
	std::lock_guard<std::mutex> lock(m_stateMutex);
	outEnabled = (ps_r4_native_graphics != 0 && ps_r5_cloth_sim != 0);
	outShaderReady = m_shadersReady.load(std::memory_order_acquire);
	outAllowlistEntries = static_cast<u32>(m_allowlistProfiles.size());
	outActiveActors = m_lastActiveActors.load(std::memory_order_relaxed);
	outSimulatedVerts = m_lastSimulatedVerts.load(std::memory_order_relaxed);
	outActiveCapsules = m_lastActiveCapsules.load(std::memory_order_relaxed);
	outUnifiedPatches = m_lastUnifiedPatches.load(std::memory_order_relaxed);
	outLegacyDxrPatches = m_lastLegacyDxrPatches.load(std::memory_order_relaxed);
}

#endif // USE_DX12
