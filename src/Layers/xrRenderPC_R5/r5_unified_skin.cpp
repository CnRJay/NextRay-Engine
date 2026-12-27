#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_unified_skin.h"
#include "r5.h"
#include "r5_console.h"
#include "r5_dxr.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_allocator.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRender/FSkinned.h"
#include "../xrRender/SkeletonX.h"
#include "../xrRender/SkeletonCustom.h"
#include "../xrRender/ResourceManager.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "../xrRender/xrRender_console.h"
#include "../../xrCore/profiler.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	constexpr D3D12_RESOURCE_STATES kVbAndSrvAll =
		D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | kSrvAll;

	class CModelVsIncluder final : public ID3DInclude
	{
	public:
		HRESULT __stdcall Open(D3D_INCLUDE_TYPE /*IncludeType*/, LPCSTR pFileName, LPCVOID /*pParentData*/, LPCVOID* ppData, UINT* pBytes) override
		{
			string_path pname;
			strconcat(sizeof(pname), pname, ::Render->getShaderPath(), pFileName);
			IReader* R = FS.r_open("$game_shaders$", pname);
			if (!R)
			{
				R = FS.r_open("$game_shaders$", pFileName);
				if (!R)
					return E_FAIL;
			}
			const UINT sz = static_cast<UINT>(R->length());
			void* buf = xr_malloc_raw(sz + 1);
			CopyMemory(buf, R->pointer(), sz);
			static_cast<char*>(buf)[sz] = '\0';
			FS.r_close(R);

			*ppData = buf;
			*pBytes = sz;
			return S_OK;
		}

		HRESULT __stdcall Close(LPCVOID pData) override
		{
			if (pData)
			{
				void* p = const_cast<void*>(pData);
				xr_free(p);
			}
			return S_OK;
		}
	};

	bool StartsWithNoCase(const char* str, const char* prefix)
	{
		if (!str || !prefix)
			return false;
		while (*prefix)
		{
			if (!*str)
				return false;
			if (std::tolower(static_cast<unsigned char>(*str)) != std::tolower(static_cast<unsigned char>(*prefix)))
				return false;
			++str;
			++prefix;
		}
		return true;
	}

	bool ContainsNoCase(const char* str, const char* needle)
	{
		if (!str || !needle || !needle[0])
			return false;
		const size_t nlen = std::strlen(needle);
		for (const char* p = str; *p; ++p)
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

	bool EndsWithNoCase(const std::string& s, const char* suffix)
	{
		const size_t slen = std::strlen(suffix);
		if (s.size() < slen)
			return false;
		const size_t off = s.size() - slen;
		for (size_t i = 0; i < slen; ++i)
		{
			if (std::tolower(static_cast<unsigned char>(s[off + i])) != std::tolower(static_cast<unsigned char>(suffix[i])))
				return false;
		}
		return true;
	}

	bool IsIdentChar(char c)
	{
		return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
	}

	bool IsIdentStart(char c)
	{
		return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
	}

	std::string TrimWhitespace(const std::string& s)
	{
		size_t a = 0;
		while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])))
			++a;
		size_t b = s.size();
		while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
			--b;
		return s.substr(a, b - a);
	}

	// Recursively inline #include "<name>.vs" wrapper directives while keeping #include "*.h" intact for FXC
	bool ExpandLocalVsIncludes(const std::string& src, int depth, std::string& outExpanded)
	{
		if (depth > 4)
			return false;

		outExpanded.clear();
		outExpanded.reserve(src.size() + 512);

		bool inBlockComment = false;
		size_t pos = 0;
		const size_t len = src.size();
		while (pos < len)
		{
			const size_t lineStart = pos;
			while (pos < len && src[pos] != '\n')
				++pos;
			const size_t lineEnd = pos;
			if (pos < len && src[pos] == '\n')
				++pos;

			size_t p = lineStart;
			bool lineBlockComment = inBlockComment;
			while (p < lineEnd)
			{
				if (lineBlockComment)
				{
					if (p + 1 < lineEnd && src[p] == '*' && src[p + 1] == '/')
					{
						lineBlockComment = false;
						p += 2;
					}
					else
						++p;
					continue;
				}
				if (src[p] == ' ' || src[p] == '\t' || src[p] == '\r')
				{
					++p;
					continue;
				}
				if (p + 1 < lineEnd && src[p] == '/' && src[p + 1] == '*')
				{
					lineBlockComment = true;
					p += 2;
					continue;
				}
				break;
			}

			bool inlined = false;
			if (!lineBlockComment && p < lineEnd && src[p] == '#')
			{
				size_t q = p + 1;
				while (q < lineEnd && (src[q] == ' ' || src[q] == '\t'))
					++q;
				if (lineEnd - q >= 7 && std::memcmp(src.data() + q, "include", 7) == 0)
				{
					q += 7;
					while (q < lineEnd && (src[q] == ' ' || src[q] == '\t'))
						++q;
					if (q < lineEnd && (src[q] == '"' || src[q] == '<'))
					{
						const char closeCh = (src[q] == '"') ? '"' : '>';
						++q;
						const size_t nameStart = q;
						while (q < lineEnd && src[q] != closeCh)
							++q;
						if (q < lineEnd && q > nameStart)
						{
							const std::string incFile(src.data() + nameStart, q - nameStart);
							if (EndsWithNoCase(incFile, ".vs"))
							{
								string_path relPath;
								strconcat(sizeof(relPath), relPath, ::Render->getShaderPath(), incFile.c_str());
								IReader* R = FS.r_open("$game_shaders$", relPath);
								if (!R)
									R = FS.r_open("$game_shaders$", incFile.c_str());
								if (!R)
									return false;

								std::string incRaw(static_cast<const char*>(R->pointer()), R->length());
								FS.r_close(R);

								std::string incExpanded;
								if (!ExpandLocalVsIncludes(incRaw, depth + 1, incExpanded))
									return false;

								outExpanded.append(incExpanded);
								if (outExpanded.empty() || outExpanded.back() != '\n')
									outExpanded.push_back('\n');
								inlined = true;
							}
						}
					}
				}
			}

			if (!inlined)
			{
				bool inLineComment = false;
				for (size_t k = lineStart; k < lineEnd; ++k)
				{
					if (inBlockComment)
					{
						if (k + 1 < lineEnd && src[k] == '*' && src[k + 1] == '/')
						{
							inBlockComment = false;
							++k;
						}
					}
					else if (!inLineComment)
					{
						if (k + 1 < lineEnd && src[k] == '/' && src[k + 1] == '/')
							inLineComment = true;
						else if (k + 1 < lineEnd && src[k] == '/' && src[k + 1] == '*')
						{
							inBlockComment = true;
							++k;
						}
					}
				}
				outExpanded.append(src.data() + lineStart, pos - lineStart);
			}
		}
		return true;
	}

	std::string StripCommentsPreserveOffsets(const std::string& src)
	{
		std::string out = src;
		const size_t n = out.size();
		bool inLine = false;
		bool inBlock = false;
		bool inStr = false;
		for (size_t i = 0; i < n; ++i)
		{
			const char c = out[i];
			if (inLine)
			{
				if (c == '\n')
					inLine = false;
				else if (c != '\r')
					out[i] = ' ';
				continue;
			}
			if (inBlock)
			{
				if (c == '*' && i + 1 < n && out[i + 1] == '/')
				{
					out[i] = ' ';
					out[i + 1] = ' ';
					inBlock = false;
					++i;
				}
				else if (c != '\n' && c != '\r')
					out[i] = ' ';
				continue;
			}
			if (inStr)
			{
				if (c == '\\' && i + 1 < n)
					++i;
				else if (c == '"')
					inStr = false;
				continue;
			}
			if (c == '"')
				inStr = true;
			else if (c == '/' && i + 1 < n && out[i + 1] == '/')
			{
				out[i] = ' ';
				out[i + 1] = ' ';
				inLine = true;
				++i;
			}
			else if (c == '/' && i + 1 < n && out[i + 1] == '*')
			{
				out[i] = ' ';
				out[i + 1] = ' ';
				inBlock = true;
				++i;
			}
		}
		return out;
	}

	bool CompileBindlessComputePso(const char* file, const char* entry,
		std::unique_ptr<xrDX12::CDx12ShaderModule>& outMod, ID3D12PipelineState*& outPso)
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

	void CopyFmatrixTo3x4(const Fmatrix& m, float dst[12])
	{
		dst[0]  = m._11; dst[1]  = m._21; dst[2]  = m._31; dst[3]  = m._41;
		dst[4]  = m._12; dst[5]  = m._22; dst[6]  = m._32; dst[7]  = m._42;
		dst[8]  = m._13; dst[9]  = m._23; dst[10] = m._33; dst[11] = m._43;
	}

	void PackUnifiedSrcVertex(
		SSkinnedSrcVertexGPU& out,
		const Fvector& pos,
		const Fvector& n,
		const Fvector& t,
		const Fvector& b,
		float u,
		float v,
		const u16* bones,
		const float* weights,
		u32 count,
		u32 maxBoneCount)
	{
		out.pos = pos;
		out.uv.set(u, v);
		out.packedN = CUnifiedSkinManager::PackOctNormal(n);
		out.packedT = CUnifiedSkinManager::PackOctNormal(t);
		out.packedB = CUnifiedSkinManager::PackOctNormal(b);

		u16 bIdx[4] = { 0, 0, 0, 0 };
		u32 wPacked = 0u;
		int left = 255;
		for (u32 i = 0; i < count && i < 4u; ++i)
		{
			const int w = (i + 1u == count) ? left : clampr(int(weights[i] * 255.0f + 0.5f), 0, left);
			left -= w;
			bIdx[i] = (bones[i] < maxBoneCount) ? bones[i] : 0u;
			wPacked |= u32(w) << (i * 8u);
		}
		out.boneIdx01 = u32(bIdx[0]) | (u32(bIdx[1]) << 16u);
		out.boneIdx23 = u32(bIdx[2]) | (u32(bIdx[3]) << 16u);
		out.weights = wPacked;
		out.matId = 0u;
	}

	struct STextEdit
	{
		size_t      start = 0;
		size_t      end = 0;
		std::string replacement;
	};
} // namespace

CUnifiedSkinManager& CUnifiedSkinManager::Instance()
{
	static CUnifiedSkinManager s_instance;
	return s_instance;
}

u32 CUnifiedSkinManager::PackOctNormal(const Fvector& inN)
{
	Fvector n = inN;
	const float l2 = n.square_magnitude();
	if (l2 > 1e-8f)
		n.mul(1.0f / _sqrt(l2));
	else
		n.set(0.0f, 1.0f, 0.0f);

	const float l1 = _abs(n.x) + _abs(n.y) + _abs(n.z);
	float ox = n.x / _max(l1, 1e-6f);
	float oy = n.y / _max(l1, 1e-6f);
	if (n.z < 0.0f)
	{
		const float tx = (1.0f - _abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
		const float ty = (1.0f - _abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
		ox = tx;
		oy = ty;
	}
	const int16_t ix = static_cast<int16_t>(clampr(int(std::lround(ox * 32767.0f)), -32767, 32767));
	const int16_t iy = static_cast<int16_t>(clampr(int(std::lround(oy * 32767.0f)), -32767, 32767));
	return (u32(uint16_t(ix))) | (u32(uint16_t(iy)) << 16u);
}

bool CUnifiedSkinManager::IsEligibleModelVsName(const char* name)
{
	if (!name || !name[0])
		return false;
	if (StartsWithNoCase(name, "__"))
		return false;
	// Never rewrite HUD model shaders (preserves SSS17 bind-pose HUD raindrops & SVP weapon continuity)
	if (ContainsNoCase(name, "hud"))
		return false;
	return StartsWithNoCase(name, "deffer_model_") ||
		StartsWithNoCase(name, "shadow_direct_model") ||
		StartsWithNoCase(name, "model_def_") ||
		StartsWithNoCase(name, "model_env_") ||
		StartsWithNoCase(name, "models_selflight");
}

bool CUnifiedSkinManager::DetectVModelHasPrev()
{
	if (m_vModelPrevChecked)
		return m_vModelHasPrev;
	m_vModelPrevChecked = true;
	m_vModelHasPrev = false;

	string_path ioPath;
	strconcat(sizeof(ioPath), ioPath, ::Render->getShaderPath(), "common_iostructs.h");
	IReader* R = FS.r_open("$game_shaders$", ioPath);
	if (!R)
		return false;

	std::string raw(static_cast<const char*>(R->pointer()), R->length());
	FS.r_close(R);

	const std::string stripped = StripCommentsPreserveOffsets(raw);
	const size_t n = stripped.size();
	size_t pos = 0;
	while ((pos = stripped.find("struct", pos)) != std::string::npos)
	{
		if (pos > 0 && IsIdentChar(stripped[pos - 1])) { pos += 6; continue; }
		size_t p = pos + 6;
		if (p < n && IsIdentChar(stripped[p])) { pos = p; continue; }
		while (p < n && std::isspace(static_cast<unsigned char>(stripped[p])))
			++p;
		const size_t nameStart = p;
		while (p < n && IsIdentChar(stripped[p]))
			++p;
		if (p - nameStart == 7 && std::memcmp(stripped.data() + nameStart, "v_model", 7) == 0)
		{
			while (p < n && std::isspace(static_cast<unsigned char>(stripped[p])))
				++p;
			if (p < n && stripped[p] == '{')
			{
				const size_t closeBrace = stripped.find('}', p + 1);
				if (closeBrace != std::string::npos)
				{
					const std::string body = stripped.substr(p + 1, closeBrace - p - 1);
					if (body.find("P_prev") != std::string::npos)
						m_vModelHasPrev = true;
				}
				break;
			}
		}
		pos = p;
	}
	return m_vModelHasPrev;
}

void CUnifiedSkinManager::RecordModelVsSource(
	const SVS* vs,
	const char* name,
	const char* sourceCode,
	size_t sourceLen,
	const char* entryPoint,
	const D3D_SHADER_MACRO* defines)
{
	if (!vs || !name || !sourceCode || sourceLen == 0 || !IsEligibleModelVsName(name))
		return;

	SRecordedModelVsSource rec;
	rec.name = name;
	rec.source.assign(sourceCode, sourceLen);
	rec.entryPoint = (entryPoint && entryPoint[0]) ? entryPoint : "main";
	if (defines)
	{
		for (int i = 0; defines[i].Name != nullptr; ++i)
		{
			rec.defines.emplace_back(
				defines[i].Name,
				defines[i].Definition ? defines[i].Definition : "");
		}
	}

	SPassthroughVsEntry oldEntry;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		m_vsSources[vs] = std::move(rec);
		if (auto it = m_passVsCache.find(vs); it != m_passVsCache.end())
		{
			oldEntry = std::move(it->second);
			m_passVsCache.erase(it);
		}
	}
	oldEntry.passVs = nullptr;
}

void CUnifiedSkinManager::OnDeleteVS(const SVS* vs)
{
	if (!vs)
		return;

	SPassthroughVsEntry deadVsEntry;
	std::vector<SPassthroughCTableEntry> deadCTables;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		m_vsSources.erase(vs);

		SVS* deadPassVs = nullptr;
		if (auto it = m_passVsCache.find(vs); it != m_passVsCache.end())
		{
			deadPassVs = it->second.passVs._get();
			deadVsEntry = std::move(it->second);
			m_passVsCache.erase(it);
		}
		if (deadPassVs)
		{
			for (auto it = m_passCTableCache.begin(); it != m_passCTableCache.end(); )
			{
				if (it->first.second == deadPassVs)
				{
					deadCTables.push_back(std::move(it->second));
					it = m_passCTableCache.erase(it);
				}
				else
					++it;
			}
		}
	}
	// Release ref_ctable / ref_vs OUTSIDE m_cacheMutex so destructors can never re-enter lock.
	deadCTables.clear();
	deadVsEntry.passVs = nullptr;
}

void CUnifiedSkinManager::OnDeleteCTable(const R_constant_table* ct)
{
	if (!ct)
		return;
	std::vector<SPassthroughCTableEntry> deadCTables;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		for (auto it = m_passCTableCache.begin(); it != m_passCTableCache.end(); )
		{
			if (it->first.first == ct)
			{
				deadCTables.push_back(std::move(it->second));
				it = m_passCTableCache.erase(it);
			}
			else
				++it;
		}
	}
	deadCTables.clear();
}

bool CUnifiedSkinManager::EnsureShaders()
{
	if (m_shadersReady)
		return true;
	if (m_shadersAttempted)
		return false;
	m_shadersAttempted = true;

	auto& dev = xrDX12::CDx12Device::Instance();
	const auto& caps = dev.GetCaps();
	if (!dev.IsCreated() || !caps.supportsShaderModel66 || !xrShaderCompiler::IsDxcAvailable())
		return false;

	if (CompileBindlessComputePso("native_unified_skin.hlsl", "CSUnifiedSkin", m_csUnifiedSkin, m_psoUnifiedSkin) &&
		CompileBindlessComputePso("native_unified_skin.hlsl", "CSPackUnifiedToDxr", m_csPackToDxr, m_psoPackToDxr))
	{
		m_shadersReady = true;
		Msg("* [DX12 UnifiedSkin] SM 6.6 Bindless Compute Skinning shaders compiled & READY.");
		return true;
	}

	m_csUnifiedSkin.reset();
	m_csPackToDxr.reset();
	m_psoUnifiedSkin = nullptr;
	m_psoPackToDxr = nullptr;
	Msg("~ [DX12 UnifiedSkin] Compute skinning shader compile failed; falling back to legacy VS skinning.");
	return false;
}

bool CUnifiedSkinManager::EnsureInputDeclaration()
{
	if (m_unifiedDecl)
		return true;

	static const D3D12_INPUT_ELEMENT_DESC kElems[6] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,    1,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 1, DXGI_FORMAT_R32_UINT,        1,  8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 2, DXGI_FORMAT_R32_UINT,        1, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 3, DXGI_FORMAT_R32_UINT,        1, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "POSITION", 1, DXGI_FORMAT_R32G32B32_FLOAT, 2,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
	};

	SDeclaration* decl = xr_new<SDeclaration>();
	decl->dx10_dcl_code.assign(kElems, kElems + 6);
	uint64_t h = 0x554E49534B494E31ull; // "UNISKIN1"
	for (const auto& e : kElems)
	{
		h ^= xrDX12::CDx12PsoCache::HashBytes(e.SemanticName, std::strlen(e.SemanticName)) * 0x9E3779B97F4A7C15ull;
		h ^= (uint64_t(e.SemanticIndex) << 48) ^ (uint64_t(e.Format) << 32) ^
			(uint64_t(e.InputSlot) << 16) ^ uint64_t(e.AlignedByteOffset);
		h *= 1099511628211ull;
	}
	decl->layout_hash = h;
	m_unifiedDecl = decl;
	return true;
}

bool CUnifiedSkinManager::EnsurePoolResources()
{
	if (m_poolReady)
		return true;
	if (!EnsureShaders() || !EnsureInputDeclaration())
		return false;

	D3D12MA::VIRTUAL_BLOCK_DESC vbDesc{};
	vbDesc.Size = kMaxPoolVerts;
	if (FAILED(D3D12MA::CreateVirtualBlock(&vbDesc, m_vertBlock.ReleaseAndGetAddressOf())))
		return false;

	if (!m_srcVertsBuf.CreateStructured("R5_UnifiedSkinSrc", kMaxPoolVerts, sizeof(SSkinnedSrcVertexGPU), false) ||
		!m_skinnedPosBuf.CreateStructured("R5_UnifiedSkinPos", kMaxPoolVerts, sizeof(Fvector), true) ||
		!m_skinnedPosPrevBuf.CreateStructured("R5_UnifiedSkinPosPrev", kMaxPoolVerts, sizeof(Fvector), true) ||
		!m_skinnedAttrsBuf.CreateStructured("R5_UnifiedSkinAttrs", kMaxPoolVerts, sizeof(SSkinnedAttrsGPU), true))
	{
		ReleasePoolResources();
		return false;
	}

	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_slots.assign(kMaxUnifiedSkins, SUnifiedSkinMeshSlot{});
		m_meshToSlot.clear();
		m_skelHistory.clear();
		m_deferredVertFrees.clear();
		m_activeSlotsCount = 0;
		++m_poolEpoch;
		m_poolReady = true;
	}

	Msg("* [DX12 UnifiedSkin] Allocated split-stream skinning pool (%u slots, %u verts, %.1f MB: 48B src + 12B pos + 12B prev + 24B attrs).",
		kMaxUnifiedSkins, kMaxPoolVerts,
		double(m_srcVertsBuf.GetSizeBytes() + m_skinnedPosBuf.GetSizeBytes() +
			m_skinnedPosPrevBuf.GetSizeBytes() + m_skinnedAttrsBuf.GetSizeBytes()) / (1024.0 * 1024.0));
	return true;
}

void CUnifiedSkinManager::ReleasePoolResources()
{
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		m_frameActive = false;
		m_currentDrawArmed = false;
		m_poolReady = false;
		m_activeSlotsCount = 0;
		m_slots.clear();
		m_meshToSlot.clear();
		m_skelHistory.clear();
		m_frameCollected.clear();
		m_frameSeenMesh.clear();
		m_deferredVertFrees.clear();
		if (m_vertBlock)
		{
			m_vertBlock->Clear();
			m_vertBlock.Reset();
		}
		++m_poolEpoch;
	}
	m_srcVertsBuf.Destroy();
	m_skinnedPosBuf.Destroy();
	m_skinnedPosPrevBuf.Destroy();
	m_skinnedAttrsBuf.Destroy();
}

void CUnifiedSkinManager::UnloadLevel()
{
	ReleasePoolResources();
	m_lastFrameDispatches = 0;
	m_lastFrameSkipped = 0;
	m_curFrameDraws = 0;
	m_lastFrameDraws = 0;
	m_curFrameHighBoneDraws = 0;
	m_lastFrameHighBoneDraws = 0;
}

void CUnifiedSkinManager::OnDeviceResetBegin()
{
	ReleasePoolResources();
}

void CUnifiedSkinManager::Destroy()
{
	UnloadLevel();
	m_unifiedDecl = nullptr;
	m_csUnifiedSkin.reset();
	m_csPackToDxr.reset();
	m_psoUnifiedSkin = nullptr;
	m_psoPackToDxr = nullptr;
	m_shadersAttempted = false;
	m_shadersReady = false;
	m_vModelPrevChecked = false;
	m_vModelHasPrev = false;

	decltype(m_passCTableCache) deadCTables;
	decltype(m_passVsCache) deadVs;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		deadCTables = std::move(m_passCTableCache);
		deadVs = std::move(m_passVsCache);
		m_vsSources.clear();
	}
	// Release ref_ctable before ref_vs outside m_cacheMutex to avoid self-deadlock.
	deadCTables.clear();
	deadVs.clear();

	m_vsCompiledCount = 0;
	m_vsFallbackCount = 0;
}

void CUnifiedSkinManager::OnDeleteSkeleton(const CKinematics* skeleton)
{
	if (!skeleton)
		return;

	std::lock_guard<std::mutex> lock(m_stateMutex);
	m_skelHistory.erase(skeleton);

	if (!m_frameCollected.empty())
	{
		size_t writeIdx = 0;
		for (size_t i = 0; i < m_frameCollected.size(); ++i)
		{
			if (m_frameCollected[i].skeleton == skeleton)
			{
				m_frameSeenMesh.erase(m_frameCollected[i].mesh);
			}
			else
			{
				if (writeIdx != i)
					m_frameCollected[writeIdx] = m_frameCollected[i];
				++writeIdx;
			}
		}
		m_frameCollected.resize(writeIdx);
	}

	if (m_slots.empty())
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	const u64 curFence = dev.IsCreated() ? dev.GetCurrentFrameFenceTarget() : 0ull;

	for (u32 i = 0; i < m_slots.size(); ++i)
	{
		SUnifiedSkinMeshSlot& slot = m_slots[i];
		if (slot.skeleton != skeleton)
			continue;

		if (slot.mesh)
		{
			auto it = m_meshToSlot.find(slot.mesh);
			if (it != m_meshToSlot.end() && it->second == i)
				m_meshToSlot.erase(it);
			if (m_activeSlotsCount > 0)
				--m_activeSlotsCount;
		}

		// Always defer vertAlloc free to Render Thread after GPU fence completion so in-flight
		// frames never hit UAF and D3D12MA::VirtualBlock is never mutated from Game Thread.
		if (slot.vertAlloc.AllocHandle)
		{
			const u64 retireFence = std::max(slot.lastUsedFence, curFence);
			m_deferredVertFrees.push_back({ slot.vertAlloc, retireFence });
		}

		slot = SUnifiedSkinMeshSlot{};
	}
}

void CUnifiedSkinManager::DrainDeferredVertFreesLocked(u64 safeFence)
{
	if (m_deferredVertFrees.empty() || !m_vertBlock)
		return;

	size_t writeIdx = 0;
	for (size_t i = 0; i < m_deferredVertFrees.size(); ++i)
	{
		const SDeferredVertFree& entry = m_deferredVertFrees[i];
		if (entry.retireFence == 0ull || safeFence >= entry.retireFence)
		{
			if (entry.alloc.AllocHandle)
				m_vertBlock->FreeAllocation(entry.alloc);
		}
		else
		{
			if (writeIdx != i)
				m_deferredVertFrees[writeIdx] = entry;
			++writeIdx;
		}
	}
	m_deferredVertFrees.resize(writeIdx);
}

void CUnifiedSkinManager::ReleaseSlotLocked(u32 slotIdx, bool forceImmediate)
{
	if (slotIdx >= m_slots.size())
		return;
	SUnifiedSkinMeshSlot& slot = m_slots[slotIdx];
	if (slot.mesh)
	{
		auto it = m_meshToSlot.find(slot.mesh);
		if (it != m_meshToSlot.end() && it->second == slotIdx)
			m_meshToSlot.erase(it);
		if (m_activeSlotsCount > 0)
			--m_activeSlotsCount;
	}
	if (slot.vertAlloc.AllocHandle && m_vertBlock)
	{
		auto& dev = xrDX12::CDx12Device::Instance();
		const u64 safeFence = dev.IsCreated() ? dev.GetSafeReclaimFence() : u64(-1);
		if (forceImmediate || slot.lastUsedFence == 0ull || safeFence >= slot.lastUsedFence)
		{
			m_vertBlock->FreeAllocation(slot.vertAlloc);
		}
		else
		{
			const u64 curFence = dev.IsCreated() ? dev.GetCurrentFrameFenceTarget() : slot.lastUsedFence;
			m_deferredVertFrees.push_back({ slot.vertAlloc, std::max(slot.lastUsedFence, curFence) });
		}
	}
	slot = SUnifiedSkinMeshSlot{};
}

void CUnifiedSkinManager::BeginFrameCollect(u32 frameIndex)
{
	m_lastFrameDraws = m_curFrameDraws;
	m_lastFrameHighBoneDraws = m_curFrameHighBoneDraws;
	m_curFrameDraws = 0;
	m_curFrameHighBoneDraws = 0;
	m_lastFrameDispatches = 0;
	m_lastFrameSkipped = 0;
	m_currentDrawArmed = false;

	auto& dev = xrDX12::CDx12Device::Instance();
	const u64 safeFence = dev.IsCreated() ? dev.GetSafeReclaimFence() : 0ull;

	std::lock_guard<std::mutex> lock(m_stateMutex);
	m_frameActive = false;
	m_activeFrameId = frameIndex;
	m_frameCollected.clear();
	m_frameSeenMesh.clear();
	if (m_poolReady && m_vertBlock)
		DrainDeferredVertFreesLocked(safeFence);
}

void CUnifiedSkinManager::CollectVisualLocked(dxRender_Visual* visual, bool isHud)
{
	if (!ps_r5_unified_skin || isHud || !visual)
		return;
	if (visual->Type != MT_SKELETON_GEOMDEF_ST && visual->Type != MT_SKELETON_GEOMDEF_PM)
		return;

	CSkeletonX* skel = (visual->Type == MT_SKELETON_GEOMDEF_ST)
		? static_cast<CSkeletonX*>(static_cast<CSkeletonX_ST*>(visual))
		: static_cast<CSkeletonX*>(static_cast<CSkeletonX_PM*>(visual));
	if (!skel || !skel->Parent || skel->uses_single_bone_transform())
		return;

	const u32 boneCount = skel->Parent->LL_BoneCount();
	if (boneCount == 0u || boneCount > 256u)
		return;

	if (m_frameSeenMesh.find(skel) != m_frameSeenMesh.end())
		return;

	const void* srcData = nullptr;
	u32 vertCount = 0u;
	if (*skel->Vertices1W)      { srcData = *skel->Vertices1W; vertCount = skel->Vertices1W.size(); }
	else if (*skel->Vertices2W) { srcData = *skel->Vertices2W; vertCount = skel->Vertices2W.size(); }
	else if (*skel->Vertices3W) { srcData = *skel->Vertices3W; vertCount = skel->Vertices3W.size(); }
	else if (*skel->Vertices4W) { srcData = *skel->Vertices4W; vertCount = skel->Vertices4W.size(); }
	if (!srcData || vertCount == 0u || vertCount > kMaxPoolVerts || skel->m_Indices.size() < 3u)
		return;

	m_frameSeenMesh.emplace(skel, static_cast<u32>(m_frameCollected.size()));
	m_frameCollected.push_back({ skel->Parent, skel, srcData, vertCount, boneCount });
}

void CUnifiedSkinManager::CollectDynamicQueue(const R_dsgraph::RenderQueue& queue)
{
	if (!ps_r5_unified_skin || queue.empty())
		return;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	for (const auto& pkt : queue)
		CollectVisualLocked(pkt.item.pVisual, pkt.item.b_hud_mode);
}

void CUnifiedSkinManager::CollectDynamicSorted(const R_dsgraph::mapDSGraphItems<float, true>& sorted)
{
	if (!ps_r5_unified_skin || sorted.empty())
		return;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	for (const auto& item : sorted)
		CollectVisualLocked(item.pVisual, item.b_hud_mode);
}

u32 CUnifiedSkinManager::AcquireMeshSlotLocked(
	const SCollectedMesh& cm,
	u32 frameIndex,
	u64 safeFence,
	u64 curFrameFence,
	u32& uploadedVerts,
	std::vector<SSkinUploadCopy>& copies)
{
	if (auto it = m_meshToSlot.find(cm.mesh); it != m_meshToSlot.end())
	{
		SUnifiedSkinMeshSlot& existing = m_slots[it->second];
		if (existing.skeleton == cm.skeleton &&
			existing.srcDataPtr == cm.srcDataPtr &&
			existing.vertCount == cm.vertCount &&
			existing.boneCount == cm.boneCount)
		{
			existing.lastUsedFrame = frameIndex;
			existing.lastUsedFence = std::max(existing.lastUsedFence, curFrameFence);
			return it->second;
		}
		ReleaseSlotLocked(it->second, false);
	}

	// Spread massive first-frame spawns across frames to avoid upload ring stalls
	if (uploadedVerts > 0u && uploadedVerts + cm.vertCount > kMaxUploadPerFrm)
		return kInvalidU32;

	// Find a free slot or evict a fence-safe + multi-frame-safe LRU slot
	u32 targetSlot = kInvalidU32;
	for (u32 i = 0; i < kMaxUnifiedSkins; ++i)
	{
		if (!m_slots[i].mesh)
		{
			targetSlot = i;
			break;
		}
	}

	auto tryAllocVerts = [&](D3D12MA::VirtualAllocation& alloc, u64& offset) -> bool
	{
		D3D12MA::VIRTUAL_ALLOCATION_DESC vd{};
		vd.Size = cm.vertCount;
		vd.Alignment = 1u;
		return SUCCEEDED(m_vertBlock->Allocate(&vd, &alloc, &offset));
	};

	D3D12MA::VirtualAllocation vertAlloc{};
	u64 firstVert = 0;
	for (;;)
	{
		if (targetSlot != kInvalidU32 && tryAllocVerts(vertAlloc, firstVert))
			break;

		// Evict oldest slot that is guaranteed finished on ALL in-flight GPU frames
		// (both >= kMaxFramesInFlight frames old AND Direct fence completed).
		u32 oldestIdx = kInvalidU32;
		u32 oldestFrame = u32(-1);
		for (u32 i = 0; i < kMaxUnifiedSkins; ++i)
		{
			const SUnifiedSkinMeshSlot& s = m_slots[i];
			if (!s.mesh)
				continue;
			const bool frameSafe = (frameIndex > s.lastUsedFrame) &&
				((frameIndex - s.lastUsedFrame) >= xrDX12::kMaxFramesInFlight);
			const bool fenceSafe = (s.lastUsedFence == 0ull) || (safeFence >= s.lastUsedFence);
			if (!frameSafe || !fenceSafe)
				continue;
			if (oldestIdx == kInvalidU32 || s.lastUsedFrame < oldestFrame)
			{
				oldestIdx = i;
				oldestFrame = s.lastUsedFrame;
			}
		}
		if (oldestIdx == kInvalidU32)
			return kInvalidU32;
		ReleaseSlotLocked(oldestIdx, /*forceImmediate=*/true);
		if (targetSlot == kInvalidU32)
			targetSlot = oldestIdx;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	auto& allocator = xrDX12::CDx12Allocator::Instance();
	const u64 uploadBytes = u64(cm.vertCount) * sizeof(SSkinnedSrcVertexGPU);
	const auto uploadSlice = allocator.AllocateUpload(dev.GetFrameIndex(), uploadBytes, 16u);
	if (!uploadSlice.IsValid())
	{
		m_vertBlock->FreeAllocation(vertAlloc);
		return kInvalidU32;
	}

	auto* outVert = reinterpret_cast<SSkinnedSrcVertexGPU*>(uploadSlice.cpuPtr);
	if (const vertBoned1W* v1 = *cm.mesh->Vertices1W)
	{
		for (u32 i = 0; i < cm.vertCount; ++i)
		{
			const u16 bone = u16(v1[i].matrix);
			PackUnifiedSrcVertex(outVert[i], v1[i].P, v1[i].N, v1[i].T, v1[i].B,
				v1[i].u, v1[i].v, &bone, nullptr, 1u, cm.boneCount);
		}
	}
	else if (const vertBoned2W* v2 = *cm.mesh->Vertices2W)
	{
		for (u32 i = 0; i < cm.vertCount; ++i)
		{
			const u16 bones[2] = { v2[i].matrix0, v2[i].matrix1 };
			const float w0 = 1.0f - v2[i].w;
			PackUnifiedSrcVertex(outVert[i], v2[i].P, v2[i].N, v2[i].T, v2[i].B,
				v2[i].u, v2[i].v, bones, &w0, 2u, cm.boneCount);
		}
	}
	else if (const vertBoned3W* v3 = *cm.mesh->Vertices3W)
	{
		for (u32 i = 0; i < cm.vertCount; ++i)
		{
			const u16 bones[3] = { v3[i].m[0], v3[i].m[1], v3[i].m[2] };
			const float w[2] = { v3[i].w[0], v3[i].w[1] };
			PackUnifiedSrcVertex(outVert[i], v3[i].P, v3[i].N, v3[i].T, v3[i].B,
				v3[i].u, v3[i].v, bones, w, 3u, cm.boneCount);
		}
	}
	else
	{
		const vertBoned4W* v4 = *cm.mesh->Vertices4W;
		for (u32 i = 0; i < cm.vertCount; ++i)
		{
			const u16 bones[4] = { v4[i].m[0], v4[i].m[1], v4[i].m[2], v4[i].m[3] };
			const float w[3] = { v4[i].w[0], v4[i].w[1], v4[i].w[2] };
			PackUnifiedSrcVertex(outVert[i], v4[i].P, v4[i].N, v4[i].T, v4[i].B,
				v4[i].u, v4[i].v, bones, w, 4u, cm.boneCount);
		}
	}

	copies.push_back({ firstVert * sizeof(SSkinnedSrcVertexGPU), uploadSlice });
	uploadedVerts += cm.vertCount;

	SUnifiedSkinMeshSlot& slot = m_slots[targetSlot];
	slot = SUnifiedSkinMeshSlot{};
	slot.skeleton = cm.skeleton;
	slot.mesh = cm.mesh;
	slot.srcDataPtr = cm.srcDataPtr;
	slot.vertAlloc = vertAlloc;
	slot.firstVert = firstVert;
	slot.slotGen = ++m_nextSlotGen;
	slot.vertCount = cm.vertCount;
	slot.boneCount = cm.boneCount;
	slot.lastUsedFrame = frameIndex;
	slot.lastUsedFence = curFrameFence;
	m_meshToSlot[cm.mesh] = targetSlot;
	++m_activeSlotsCount;
	return targetSlot;
}

bool CUnifiedSkinManager::CaptureSkeletonPoseSnapshot(CKinematics* K, u32 frameIndex, SPoseSnapshot& outSnap)
{
	if (!K)
		return false;
	const u32 boneCount = K->LL_BoneCount();
	if (boneCount == 0u || boneCount > 256u)
		return false;

	outSnap.skeleton = K;
	outSnap.boneCount = boneCount;
	outSnap.pose.resize(boneCount * 12u);

	const bool hasArena = g_rt_bone_arena.active &&
		K->m_rt_bone_frame == g_rt_bone_arena.frame_id &&
		K->m_rt_bone_count == boneCount;
	u32 curGen = 0u;
	u32 boneGap = 1u;
	bool usedArena = false;
	if (hasArena)
	{
		xrCriticalSectionGuard guard(&g_rt_bone_arena.lock);
		if (size_t(K->m_rt_bone_offset) + size_t(boneCount) <= g_rt_bone_arena.matrices.size())
		{
			for (u32 b = 0; b < boneCount; ++b)
				CopyFmatrixTo3x4(g_rt_bone_arena.matrices[K->m_rt_bone_offset + b], &outSnap.pose[b * 12u]);
			curGen = K->m_rt_bone_pose_gen;
			boneGap = K->m_rt_bone_gap;
			usedArena = true;
		}
	}
	if (!usedArena)
	{
		xrCriticalSectionGuard guard(&K->UCalc_Mutex);
		curGen = K->GetBonePoseGen();
		boneGap = (K->GetBoneUpdateFrame() == frameIndex) ? K->GetBoneUpdateGap() : 1u;
		for (u32 b = 0; b < boneCount; ++b)
			CopyFmatrixTo3x4(K->LL_GetBoneInstance(u16(b)).mRenderTransform, &outSnap.pose[b * 12u]);
	}

	outSnap.curGen = curGen;
	outSnap.boneGap = boneGap;
	return true;
}

CUnifiedSkinManager::SUnifiedSkeletonHistory* CUnifiedSkinManager::UpdateSkeletonHistoryLocked(
	const SPoseSnapshot& snap, u32 frameIndex)
{
	if (!snap.skeleton || snap.boneCount == 0u)
		return nullptr;

	SUnifiedSkeletonHistory& hist = m_skelHistory[snap.skeleton];
	if (hist.skeleton == snap.skeleton && hist.lastFrame == frameIndex && hist.boneCount == snap.boneCount)
		return &hist;

	const bool consecutive = (hist.skeleton == snap.skeleton && hist.boneCount == snap.boneCount &&
		hist.lastFrame != 0u && frameIndex == hist.lastFrame + 1u &&
		hist.tempPose.size() == snap.pose.size());

	hist.skeleton = snap.skeleton;
	hist.boneCount = snap.boneCount;
	hist.lastFrame = frameIndex;
	hist.lastPoseGen = snap.curGen;
	hist.currCbAddr = 0;
	hist.prevCbAddr = 0;
	hist.cbFrame = u32(-1);

	if (consecutive)
	{
		if (snap.boneGap <= 1u)
		{
			hist.prevPose.swap(hist.tempPose);
			hist.tempPose = snap.pose;
		}
		else if (snap.boneGap > 16u)
		{
			hist.prevPose = snap.pose;
			hist.tempPose = snap.pose;
		}
		else
		{
			// Exact 1-frame gap scaling matching SkeletonX.cpp:277-294
			const float t = 1.0f - (1.0f / float(snap.boneGap));
			const float omt = 1.0f - t;
			hist.prevPose.resize(snap.pose.size());
			for (size_t k = 0; k < snap.pose.size(); ++k)
				hist.prevPose[k] = hist.tempPose[k] * omt + snap.pose[k] * t;
			hist.tempPose = snap.pose;
		}
	}
	else
	{
		hist.prevPose = snap.pose;
		hist.tempPose = snap.pose;
	}

	hist.prevEqualsCurr = (hist.prevPose.size() == hist.tempPose.size()) &&
		(std::memcmp(hist.prevPose.data(), hist.tempPose.data(), hist.tempPose.size() * sizeof(float)) == 0);
	return &hist;
}

void CUnifiedSkinManager::DispatchCollectedSkins()
{
	if (!ps_r5_unified_skin)
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || !cmd)
		return;

	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		if (m_frameCollected.empty())
			return;
	}

	if (!EnsurePoolResources())
		return;

	PROF_EVENT("CUnifiedSkinManager::DispatchCollectedSkins", PROF_CAT(Rendering));
	PIX_EVENT(UNIFIED_COMPUTE_SKIN);

	const u32 frameIndex = m_activeFrameId;
	const u64 safeFence = dev.GetSafeReclaimFence();
	const u64 curFrameFence = dev.GetCurrentFrameFenceTarget();

	struct SAcquiredRef
	{
		u32          slotIdx = kInvalidU32;
		u64          slotGen = 0;
		CKinematics* skeleton = nullptr;
		u32          poseIdx = kInvalidU32;
	};

	static std::vector<SSkinUploadCopy> s_copies;
	static std::vector<SAcquiredRef> s_acquired;
	static std::vector<CKinematics*> s_uniqueSkels;
	static std::unordered_map<const CKinematics*, u32> s_skelToPoseIdx;
	static std::vector<SPoseSnapshot> s_poseSnaps;
	s_copies.clear();
	s_acquired.clear();
	s_uniqueSkels.clear();
	s_skelToPoseIdx.clear();
	s_poseSnaps.clear();

	// 1. Under leaf lock m_stateMutex: drain deferred frees, sweep stale slots, acquire slots & stage uploads
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		DrainDeferredVertFreesLocked(safeFence);

		// Evict stale slots & skeleton histories unused for >120 frames (fence-gated)
		for (u32 i = 0; i < kMaxUnifiedSkins; ++i)
		{
			const SUnifiedSkinMeshSlot& s = m_slots[i];
			if (s.mesh && frameIndex > s.lastUsedFrame && (frameIndex - s.lastUsedFrame) > 120u &&
				(s.lastUsedFence == 0ull || safeFence >= s.lastUsedFence))
			{
				ReleaseSlotLocked(i, /*forceImmediate=*/true);
			}
		}
		for (auto it = m_skelHistory.begin(); it != m_skelHistory.end(); )
		{
			if (frameIndex > it->second.lastFrame && (frameIndex - it->second.lastFrame) > 120u)
				it = m_skelHistory.erase(it);
			else
				++it;
		}

		s_acquired.reserve(m_frameCollected.size());
		u32 uploadedVerts = 0u;
		for (const SCollectedMesh& cm : m_frameCollected)
		{
			const u32 slotIdx = AcquireMeshSlotLocked(cm, frameIndex, safeFence, curFrameFence, uploadedVerts, s_copies);
			if (slotIdx == kInvalidU32)
				continue;

			auto [it, inserted] = s_skelToPoseIdx.emplace(cm.skeleton, static_cast<u32>(s_uniqueSkels.size()));
			if (inserted)
				s_uniqueSkels.push_back(cm.skeleton);
			s_acquired.push_back({ slotIdx, m_slots[slotIdx].slotGen, cm.skeleton, it->second });
		}
	}

	if (!s_copies.empty())
	{
		m_srcVertsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
		dev.FlushBarriers(cmd);
		for (const SSkinUploadCopy& c : s_copies)
			cmd->CopyBufferRegion(m_srcVertsBuf.GetResource(), c.dstOffset, c.src.resource, c.src.offset, c.src.size);
		m_srcVertsBuf.TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);
	}

	// 2. Capture skeleton poses OUTSIDE m_stateMutex (keeps m_stateMutex a strict leaf lock — never nests UCalc_Mutex)
	s_poseSnaps.resize(s_uniqueSkels.size());
	static std::vector<u8> s_poseValid;
	s_poseValid.assign(s_uniqueSkels.size(), 0u);
	for (size_t i = 0; i < s_uniqueSkels.size(); ++i)
	{
		if (CaptureSkeletonPoseSnapshot(s_uniqueSkels[i], frameIndex, s_poseSnaps[i]))
			s_poseValid[i] = 1u;
	}

	// 3. Under leaf lock m_stateMutex: update skeleton histories, upload bone CBVs once per skeleton, build compute jobs
	struct SSkinJob
	{
		u32                       firstVert = 0;
		u32                       vertCount = 0;
		u32                       dxrVertBase = kInvalidU32;
		u32                       dxrMatId = 0;
		D3D12_GPU_VIRTUAL_ADDRESS currCb = 0;
		D3D12_GPU_VIRTUAL_ADDRESS prevCb = 0;
		bool                      copyCurrToPrev = false;
		bool                      writeDxrMirror = false;
	};
	static std::vector<SSkinJob> s_jobs;
	s_jobs.clear();

	xrDX12::CDx12NativeBuffer* dxrVertsBuf = CDxrManagerDX12::Instance().GetDxrVertsBuffer();
	const bool dxrMirrorCapable = (ps_r4_native_graphics != 0 && ps_r5_dxr != 0 && ps_r5_dxr_dynamic_tlas != 0 &&
		CDxrManagerDX12::Instance().IsReady() && dxrVertsBuf && dxrVertsBuf->IsValid() && dxrVertsBuf->GetUav().IsValid());
	bool anyDxrMirrorWrite = false;

	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		for (const SAcquiredRef& acq : s_acquired)
		{
			if (acq.slotIdx >= m_slots.size() || acq.poseIdx >= s_poseSnaps.size() || !s_poseValid[acq.poseIdx])
				continue;
			SUnifiedSkinMeshSlot& slot = m_slots[acq.slotIdx];
			if (!slot.mesh || slot.slotGen != acq.slotGen || slot.skeleton != acq.skeleton)
				continue;

			const SPoseSnapshot& snap = s_poseSnaps[acq.poseIdx];
			SUnifiedSkeletonHistory* hist = UpdateSkeletonHistoryLocked(snap, frameIndex);
			if (!hist)
				continue;

			const u32 curGen = snap.curGen;
			const bool wantDxrMirror = dxrMirrorCapable && (slot.dxrVertBase != kInvalidU32);
			const bool needDxrMirrorUpdate = wantDxrMirror && (slot.dxrMirrorDirty || slot.dxrMirroredGen != curGen);

			// Skip dispatch when already skinned at this poseGen AND prevPose already converged to currPose
			// (unless a newly attached DXR mirror or prior-frame cloth patch needs a clean rigid re-skin).
			if (slot.everSkinned &&
				slot.lastSkinnedGen == curGen &&
				slot.lastSkinnedPrevConverged &&
				hist->prevEqualsCurr &&
				!needDxrMirrorUpdate &&
				!slot.clothPatched)
			{
				slot.activeFrame = frameIndex;
				slot.lastUsedFence = std::max(slot.lastUsedFence, curFrameFence);
				if (wantDxrMirror)
					slot.dxrMirroredFrame = frameIndex;
				++m_lastFrameSkipped;
				continue;
			}

			// Upload bone palettes ONCE per unique skeleton per frame
			if (hist->cbFrame != frameIndex)
			{
				const auto currSlice = xrDX12::NativePass::UploadCB(hist->tempPose.data(), hist->tempPose.size() * sizeof(float));
				if (!currSlice.IsValid())
					continue;
				hist->currCbAddr = currSlice.gpuAddr;
				if (hist->prevEqualsCurr)
				{
					hist->prevCbAddr = currSlice.gpuAddr;
				}
				else
				{
					const auto prevSlice = xrDX12::NativePass::UploadCB(hist->prevPose.data(), hist->prevPose.size() * sizeof(float));
					if (!prevSlice.IsValid())
						continue;
					hist->prevCbAddr = prevSlice.gpuAddr;
				}
				hist->cbFrame = frameIndex;
			}

			s_jobs.push_back({
				u32(slot.firstVert),
				slot.vertCount,
				wantDxrMirror ? slot.dxrVertBase : kInvalidU32,
				slot.dxrMatId,
				hist->currCbAddr,
				hist->prevCbAddr,
				hist->prevEqualsCurr,
				wantDxrMirror
			});

			slot.everSkinned = true;
			slot.lastSkinnedGen = curGen;
			slot.lastSkinnedPrevConverged = hist->prevEqualsCurr;
			slot.clothPatched = false;
			slot.activeFrame = frameIndex;
			slot.lastUsedFence = std::max(slot.lastUsedFence, curFrameFence);
			if (wantDxrMirror)
			{
				slot.dxrMirrorDirty = false;
				slot.dxrMirroredFrame = frameIndex;
				slot.dxrMirroredGen = curGen;
				anyDxrMirrorWrite = true;
			}
		}
		m_frameActive = true;
	}

	// 4. Dispatch CSUnifiedSkin for all dirty meshes, then emit ONE coalesced barrier to IA + SRV
	if (!s_jobs.empty())
	{
		m_skinnedPosBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_skinnedPosPrevBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		m_skinnedAttrsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		if (anyDxrMirrorWrite && dxrVertsBuf)
			dxrVertsBuf->TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		cmd->SetComputeRootSignature(xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig());
		cmd->SetPipelineState(m_psoUnifiedSkin);

		const u32 srcSrvIdx = m_srcVertsBuf.GetSrv().index;
		const u32 posUavIdx = m_skinnedPosBuf.GetUav().index;
		const u32 prevUavIdx = m_skinnedPosPrevBuf.GetUav().index;
		const u32 attrsUavIdx = m_skinnedAttrsBuf.GetUav().index;
		const u32 dxrUavIdx = (anyDxrMirrorWrite && dxrVertsBuf) ? dxrVertsBuf->GetUav().index : kInvalidU32;

		D3D12_GPU_VIRTUAL_ADDRESS boundCurrCb = 0;
		D3D12_GPU_VIRTUAL_ADDRESS boundPrevCb = 0;

		for (const SSkinJob& job : s_jobs)
		{
			if (job.currCb != boundCurrCb)
			{
				cmd->SetComputeRootConstantBufferView(1, job.currCb);
				boundCurrCb = job.currCb;
			}
			if (job.prevCb != boundPrevCb)
			{
				cmd->SetComputeRootConstantBufferView(2, job.prevCb);
				boundPrevCb = job.prevCb;
			}

			u32 rc[16]{};
			rc[0]  = srcSrvIdx;
			rc[1]  = posUavIdx;
			rc[2]  = prevUavIdx;
			rc[3]  = attrsUavIdx;
			rc[4]  = job.writeDxrMirror ? dxrUavIdx : kInvalidU32;
			rc[5]  = job.firstVert;
			rc[6]  = job.firstVert;
			rc[7]  = job.vertCount;
			rc[8]  = job.writeDxrMirror ? job.dxrVertBase : kInvalidU32;
			rc[9]  = job.dxrMatId;
			rc[10] = job.copyCurrToPrev ? 1u : 0u;

			cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
			cmd->Dispatch((job.vertCount + 63u) / 64u, 1u, 1u);
		}

		// ONE barrier transitioning all 3 split streams to Raster IA + DXR BLAS / SRV
		m_skinnedPosBuf.TransitionTo(cmd, kVbAndSrvAll);
		m_skinnedPosPrevBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
		m_skinnedAttrsBuf.TransitionTo(cmd, kVbAndSrvAll);
		if (anyDxrMirrorWrite && dxrVertsBuf)
			dxrVertsBuf->TransitionTo(cmd, kSrvAll);
		dev.FlushBarriers(cmd);

		xrDX12::CDx12Backend::Instance().InvalidateBoundPipeline();
		m_lastFrameDispatches = static_cast<u32>(s_jobs.size());
	}
}

bool CUnifiedSkinManager::HasActiveSlotForMesh(const CSkeletonX* mesh) const
{
	if (!mesh || !m_unifiedDecl)
		return false;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	if (!m_frameActive || !m_poolReady || !m_skinnedPosBuf.GetResource())
		return false;
	auto it = m_meshToSlot.find(mesh);
	if (it == m_meshToSlot.end())
		return false;
	const SUnifiedSkinMeshSlot& slot = m_slots[it->second];
	return slot.everSkinned && slot.activeFrame == m_activeFrameId;
}

bool CUnifiedSkinManager::DrawMesh(
	const CSkeletonX* mesh,
	ID3DIndexBuffer* ib,
	u32 vCount,
	u32 iOffset,
	u32 pCount,
	bool isHighBoneSoft)
{
	if (!m_unifiedDecl || !mesh || !ib || pCount == 0u)
		return false;

	u64 fv = 0;
	u32 vc = 0;
	ID3D12Resource* posRes = nullptr;
	ID3D12Resource* attrsRes = nullptr;
	ID3D12Resource* prevRes = nullptr;
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		if (!m_frameActive || !m_poolReady)
			return false;

		auto it = m_meshToSlot.find(mesh);
		if (it == m_meshToSlot.end())
			return false;
		SUnifiedSkinMeshSlot& slot = m_slots[it->second];
		if (!slot.everSkinned || slot.activeFrame != m_activeFrameId)
			return false;

		posRes = m_skinnedPosBuf.GetResource();
		attrsRes = m_skinnedAttrsBuf.GetResource();
		prevRes = m_skinnedPosPrevBuf.GetResource();
		if (!posRes || !attrsRes || !prevRes)
			return false;

		fv = slot.firstVert;
		vc = slot.vertCount;
		auto& dev = xrDX12::CDx12Device::Instance();
		slot.lastUsedFence = std::max(slot.lastUsedFence, dev.GetCurrentFrameFenceTarget());
	}

	const u32 drawVCount = std::min(vCount, vc);

	RCache.set_Format(m_unifiedDecl._get());

	auto& be = xrDX12::CDx12Backend::Instance();
	be.SetVertexBuffer(0, posRes->GetGPUVirtualAddress()   + fv * sizeof(Fvector),          vc * sizeof(Fvector),          sizeof(Fvector));
	be.SetVertexBuffer(1, attrsRes->GetGPUVirtualAddress() + fv * sizeof(SSkinnedAttrsGPU), vc * sizeof(SSkinnedAttrsGPU), sizeof(SSkinnedAttrsGPU));
	be.SetVertexBuffer(2, prevRes->GetGPUVirtualAddress()  + fv * sizeof(Fvector),          vc * sizeof(Fvector),          sizeof(Fvector));
	RCache.ResetCachedVB();

	RCache.set_Indices(ib);
	RCache.Render(D3DPT_TRIANGLELIST, 0, 0, drawVCount, iOffset, pCount);

	++m_curFrameDraws;
	if (isHighBoneSoft)
		++m_curFrameHighBoneDraws;
	return true;
}

ID3D12PipelineState* CUnifiedSkinManager::GetPackToDxrPso()
{
	if (!EnsureShaders())
		return nullptr;
	return m_psoPackToDxr;
}

bool CUnifiedSkinManager::LookupActiveMeshForDxr(
	const CKinematics* skeleton,
	const CSkeletonX* mesh,
	u32& outFirstVert,
	u32& outVertCount,
	u64& outSlotGen,
	bool& outMirroredThisFrame)
{
	if (!skeleton || !mesh)
		return false;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	if (!m_frameActive || !m_poolReady)
		return false;
	auto it = m_meshToSlot.find(mesh);
	if (it == m_meshToSlot.end())
		return false;
	SUnifiedSkinMeshSlot& slot = m_slots[it->second];
	if (slot.skeleton != skeleton || !slot.everSkinned || slot.activeFrame != m_activeFrameId)
		return false;
	slot.lastUsedFence = std::max(slot.lastUsedFence, xrDX12::CDx12Device::Instance().GetCurrentFrameFenceTarget());
	outFirstVert = u32(slot.firstVert);
	outVertCount = slot.vertCount;
	outSlotGen = slot.slotGen;
	outMirroredThisFrame = (slot.dxrVertBase != kInvalidU32 && slot.dxrMirroredFrame == m_activeFrameId && !slot.dxrMirrorDirty);
	return true;
}

bool CUnifiedSkinManager::LookupActiveMeshForCloth(
	const CKinematics* skeleton,
	const CSkeletonX* mesh,
	u32& outFirstVert,
	u32& outVertCount,
	u32& outDxrVertBase,
	bool& outHasDxrMirror)
{
	if (!skeleton || !mesh)
		return false;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	if (!m_frameActive || !m_poolReady)
		return false;
	auto it = m_meshToSlot.find(mesh);
	if (it == m_meshToSlot.end())
		return false;
	SUnifiedSkinMeshSlot& slot = m_slots[it->second];
	if (slot.skeleton != skeleton || !slot.everSkinned || slot.activeFrame != m_activeFrameId)
		return false;
	slot.lastUsedFence = std::max(slot.lastUsedFence, xrDX12::CDx12Device::Instance().GetCurrentFrameFenceTarget());
	slot.clothPatched = true;
	outFirstVert = u32(slot.firstVert);
	outVertCount = slot.vertCount;
	outDxrVertBase = slot.dxrVertBase;
	outHasDxrMirror = (slot.dxrVertBase != kInvalidU32 && slot.dxrMirroredFrame == m_activeFrameId && !slot.dxrMirrorDirty);
	return true;
}

void CUnifiedSkinManager::RegisterDxrMirror(
	const CKinematics* skeleton,
	const CSkeletonX* mesh,
	u32 dxrVertBase,
	u32 dxrMatId)
{
	if (!skeleton || !mesh)
		return;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	if (!m_poolReady)
		return;
	auto it = m_meshToSlot.find(mesh);
	if (it == m_meshToSlot.end())
		return;
	SUnifiedSkinMeshSlot& slot = m_slots[it->second];
	if (slot.skeleton != skeleton)
		return;
	if (slot.dxrVertBase != dxrVertBase || slot.dxrMatId != dxrMatId)
	{
		slot.dxrVertBase = dxrVertBase;
		slot.dxrMatId = dxrMatId;
		slot.dxrMirrorDirty = true;
		slot.dxrMirroredFrame = u32(-1);
		slot.dxrMirroredGen = 0u;
	}
}

void CUnifiedSkinManager::ClearDxrMirrorForSkeleton(const CKinematics* skeleton)
{
	if (!skeleton)
		return;
	std::lock_guard<std::mutex> lock(m_stateMutex);
	for (SUnifiedSkinMeshSlot& slot : m_slots)
	{
		if (slot.skeleton == skeleton)
		{
			slot.dxrVertBase = kInvalidU32;
			slot.dxrMatId = 0u;
			slot.dxrMirrorDirty = false;
			slot.dxrMirroredFrame = u32(-1);
			slot.dxrMirroredGen = 0u;
		}
	}
}

void CUnifiedSkinManager::ClearAllDxrMirrors()
{
	std::lock_guard<std::mutex> lock(m_stateMutex);
	for (SUnifiedSkinMeshSlot& slot : m_slots)
	{
		slot.dxrVertBase = kInvalidU32;
		slot.dxrMatId = 0u;
		slot.dxrMirrorDirty = false;
		slot.dxrMirroredFrame = u32(-1);
		slot.dxrMirroredGen = 0u;
	}
}

void CUnifiedSkinManager::GetTelemetry(
	bool& outReady,
	u32& outActiveSlots,
	u32& outDispatchesFrame,
	u32& outSkippedFrame,
	u32& outDrawsFrame,
	u32& outVsCompiled,
	u32& outVsFallbacks,
	u32& outHighBoneDraws) const
{
	std::lock_guard<std::mutex> lock(m_stateMutex);
	outReady = m_shadersReady;
	outActiveSlots = m_activeSlotsCount;
	outDispatchesFrame = m_lastFrameDispatches;
	outSkippedFrame = m_lastFrameSkipped;
	outDrawsFrame = m_lastFrameDraws;
	outVsCompiled = m_vsCompiledCount;
	outVsFallbacks = m_vsFallbackCount;
	outHighBoneDraws = m_lastFrameHighBoneDraws;
}

// ============================================================================
// Automated Mod-Safe Passthrough Model VS Rewriter + D3DReflect Parity Check
// ============================================================================

bool CUnifiedSkinManager::RewriteModelVsSource(
	const std::string& rawSource,
	const std::string& entryPoint,
	int skinMode,
	bool vModelHasPrev,
	std::string& outRewritten)
{
	outRewritten.clear();
	if (skinMode != -1 && (skinMode < 1 || skinMode > 4))
		return false;

	std::string expanded;
	if (!ExpandLocalVsIncludes(rawSource, 0, expanded))
		return false;

	const std::string stripped = StripCommentsPreserveOffsets(expanded);
	const size_t n = stripped.size();
	const size_t epLen = entryPoint.size();
	if (epLen == 0)
		return false;

	const std::string expectedSkinType = (skinMode >= 1) ? ("v_model_skinned_" + std::to_string(skinMode)) : "";
	const std::string expectedSkinCall = (skinMode >= 1) ? ("skinning_" + std::to_string(skinMode)) : "";

	std::vector<STextEdit> edits;
	bool helperInjected = false;
	u32 patchedEntries = 0u;
	std::string matchedParamType;

	int braceDepth = 0;
	for (size_t i = 0; i < n; ++i)
	{
		const char c = stripped[i];
		if (c == '{') { ++braceDepth; continue; }
		if (c == '}') { if (braceDepth > 0) --braceDepth; continue; }
		if (braceDepth != 0)
			continue;
		if (c == '#' && (i == 0 || stripped[i - 1] == '\n'))
		{
			while (i < n && stripped[i] != '\n')
				++i;
			continue;
		}

		if (i + epLen <= n &&
			std::memcmp(stripped.data() + i, entryPoint.data(), epLen) == 0 &&
			(i == 0 || !IsIdentChar(stripped[i - 1])) &&
			(i + epLen == n || !IsIdentChar(stripped[i + epLen])))
		{
			// Preceding token must be the return type identifier
			size_t retEnd = i;
			while (retEnd > 0 && std::isspace(static_cast<unsigned char>(stripped[retEnd - 1])))
				--retEnd;
			if (retEnd == 0 || !IsIdentChar(stripped[retEnd - 1]))
				continue;
			size_t retStart = retEnd;
			while (retStart > 0 && IsIdentChar(stripped[retStart - 1]))
				--retStart;

			size_t openParen = i + epLen;
			while (openParen < n && std::isspace(static_cast<unsigned char>(stripped[openParen])))
				++openParen;
			if (openParen >= n || stripped[openParen] != '(')
				continue;

			int parenDepth = 1;
			size_t closeParen = openParen + 1;
			while (closeParen < n && parenDepth > 0)
			{
				if (stripped[closeParen] == '(') ++parenDepth;
				else if (stripped[closeParen] == ')') --parenDepth;
				if (parenDepth > 0) ++closeParen;
			}
			if (parenDepth != 0)
				return false;

			// Parse single parameter: `<type> <paramName>`
			const size_t pBase = openParen + 1;
			size_t p = pBase;
			while (p < closeParen && std::isspace(static_cast<unsigned char>(stripped[p])))
				++p;
			const size_t typeStart = p;
			while (p < closeParen && IsIdentChar(stripped[p]))
				++p;
			const size_t typeEnd = p;
			if (typeEnd <= typeStart)
				continue;
			const std::string paramType = stripped.substr(typeStart, typeEnd - typeStart);

			while (p < closeParen && std::isspace(static_cast<unsigned char>(stripped[p])))
				++p;
			const size_t nameStart = p;
			while (p < closeParen && IsIdentChar(stripped[p]))
				++p;
			const size_t nameEnd = p;
			if (nameEnd <= nameStart)
				continue;
			const std::string paramName = stripped.substr(nameStart, nameEnd - nameStart);

			// Ensure no extra parameters (e.g. SV_VertexID / custom params)
			while (p < closeParen && std::isspace(static_cast<unsigned char>(stripped[p])))
				++p;
			if (p != closeParen)
				continue;

			// Match target input struct type for this skinMode
			bool matchesThisSkin = false;
			if (skinMode >= 1)
				matchesThisSkin = (paramType == expectedSkinType);
			else
				matchesThisSkin = (paramType == "v_model" || paramType == "v_model_");
			if (!matchesThisSkin)
				continue;

			// Locate body `{ ... }`
			size_t bodyOpen = closeParen + 1;
			while (bodyOpen < n && std::isspace(static_cast<unsigned char>(stripped[bodyOpen])))
				++bodyOpen;
			if (bodyOpen >= n || stripped[bodyOpen] != '{')
				return false;

			int bodyDepth = 1;
			size_t bodyClose = bodyOpen + 1;
			while (bodyClose < n && bodyDepth > 0)
			{
				if (stripped[bodyClose] == '{') ++bodyDepth;
				else if (stripped[bodyClose] == '}') --bodyDepth;
				if (bodyDepth > 0) ++bodyClose;
			}
			if (bodyDepth != 0)
				return false;

			const std::string bodyStr = stripped.substr(bodyOpen + 1, bodyClose - bodyOpen - 1);

			// Reject if main's body accesses any bind-pose member `<paramName>.` directly (e.g. HUD rain v.P)
			for (size_t k = 0; k < bodyStr.size(); ++k)
			{
				if (k + paramName.size() <= bodyStr.size() &&
					std::memcmp(bodyStr.data() + k, paramName.data(), paramName.size()) == 0 &&
					(k == 0 || !IsIdentChar(bodyStr[k - 1])) &&
					(k + paramName.size() == bodyStr.size() || !IsIdentChar(bodyStr[k + paramName.size()])))
				{
					size_t after = k + paramName.size();
					while (after < bodyStr.size() && std::isspace(static_cast<unsigned char>(bodyStr[after])))
						++after;
					if (after < bodyStr.size() && bodyStr[after] == '.')
						return false;
					k += paramName.size() - 1;
				}
			}

			if (skinMode >= 1)
			{
				// Find exact `skinning_<N>(<paramName>)` call inside body
				bool foundSkinCall = false;
				for (size_t k = 0; k < bodyStr.size(); ++k)
				{
					if (k + expectedSkinCall.size() <= bodyStr.size() &&
						std::memcmp(bodyStr.data() + k, expectedSkinCall.data(), expectedSkinCall.size()) == 0 &&
						(k == 0 || !IsIdentChar(bodyStr[k - 1])) &&
						(k + expectedSkinCall.size() == bodyStr.size() || !IsIdentChar(bodyStr[k + expectedSkinCall.size()])))
					{
						size_t callOpen = k + expectedSkinCall.size();
						while (callOpen < bodyStr.size() && std::isspace(static_cast<unsigned char>(bodyStr[callOpen])))
							++callOpen;
						if (callOpen < bodyStr.size() && bodyStr[callOpen] == '(')
						{
							size_t callClose = bodyStr.find(')', callOpen + 1);
							if (callClose != std::string::npos &&
								TrimWhitespace(bodyStr.substr(callOpen + 1, callClose - callOpen - 1)) == paramName)
							{
								edits.push_back({ bodyOpen + 1 + k, bodyOpen + 1 + callClose + 1,
									"UnpackUnifiedSkinned(" + paramName + ")" });
								foundSkinCall = true;
								break;
							}
						}
					}
				}
				if (!foundSkinCall)
					return false;
				matchedParamType = "v_model";
			}
			else
			{
				// SKIN_NONE: find `_main(<paramName>)` inside body
				bool foundMainCall = false;
				for (size_t k = 0; k < bodyStr.size(); ++k)
				{
					if (k + 5 <= bodyStr.size() &&
						std::memcmp(bodyStr.data() + k, "_main", 5) == 0 &&
						(k == 0 || !IsIdentChar(bodyStr[k - 1])) &&
						(k + 5 == bodyStr.size() || !IsIdentChar(bodyStr[k + 5])))
					{
						size_t callOpen = k + 5;
						while (callOpen < bodyStr.size() && std::isspace(static_cast<unsigned char>(bodyStr[callOpen])))
							++callOpen;
						if (callOpen < bodyStr.size() && bodyStr[callOpen] == '(')
						{
							size_t callClose = bodyStr.find(')', callOpen + 1);
							if (callClose != std::string::npos &&
								TrimWhitespace(bodyStr.substr(callOpen + 1, callClose - callOpen - 1)) == paramName)
							{
								edits.push_back({ bodyOpen + 1 + callOpen + 1, bodyOpen + 1 + callClose,
									"UnpackUnifiedSkinned(" + paramName + ")" });
								foundMainCall = true;
								break;
							}
						}
					}
				}
				if (!foundMainCall)
					return false;
				matchedParamType = paramType;
			}

			// Replace parameter type with v_unified_skinned
			edits.push_back({ typeStart, typeEnd, "v_unified_skinned" });

			// Inject helper struct & unpacker right before main's return type (guaranteed after v_model/v_model_ decl)
			if (!helperInjected)
			{
				const bool emitPPrev = vModelHasPrev && (matchedParamType == "v_model");
				std::string helper;
				helper.reserve(1024);
				helper += "\n// [DX12 Unified Compute Skinning Passthrough]\n";
				helper += "struct v_unified_skinned\n{\n";
				helper += "\tfloat3 P      : POSITION0;\n";
				helper += "\tfloat2 tc     : TEXCOORD0;\n";
				helper += "\tuint   packN  : TEXCOORD1;\n";
				helper += "\tuint   packT  : TEXCOORD2;\n";
				helper += "\tuint   packB  : TEXCOORD3;\n";
				helper += "\tfloat3 P_prev : POSITION1;\n";
				helper += "};\n";
				helper += "float3 UnpackUnifiedOctNormal(uint packed)\n{\n";
				helper += "\tint ix = int(packed << 16u) >> 16;\n";
				helper += "\tint iy = int(packed) >> 16;\n";
				helper += "\tfloat2 f = clamp(float2(ix, iy) * (1.0f / 32767.0f), -1.0f, 1.0f);\n";
				helper += "\tfloat3 n = float3(f.x, f.y, 1.0f - abs(f.x) - abs(f.y));\n";
				helper += "\tfloat t = saturate(-n.z);\n";
				helper += "\tn.x += (n.x >= 0.0f) ? -t : t;\n";
				helper += "\tn.y += (n.y >= 0.0f) ? -t : t;\n";
				helper += "\tfloat lenSq = dot(n, n);\n";
				helper += "\treturn (lenSq > 1e-6f) ? (n * rsqrt(lenSq)) : float3(0.0f, 1.0f, 0.0f);\n";
				helper += "}\n";
				helper += matchedParamType + " UnpackUnifiedSkinned(v_unified_skinned v)\n{\n";
				helper += "\t" + matchedParamType + " o = (" + matchedParamType + ")0;\n";
				helper += "\to.P  = float4(v.P, 1.0f);\n";
				helper += "\to.N  = UnpackUnifiedOctNormal(v.packN);\n";
				helper += "\to.T  = UnpackUnifiedOctNormal(v.packT);\n";
				helper += "\to.B  = UnpackUnifiedOctNormal(v.packB);\n";
				helper += "\to.tc = v.tc;\n";
				if (emitPPrev)
					helper += "\to.P_prev = float4(v.P_prev, 1.0f);\n";
				helper += "\treturn o;\n}\n";

				edits.push_back({ retStart, retStart, std::move(helper) });
				helperInjected = true;
			}

			++patchedEntries;
			i = bodyClose;
		}
	}

	if (patchedEntries != 1u || !helperInjected)
		return false;

	// Omit top-level `#include "skin.h"` so sbones_array[234] & sbones_array_prev[234]
	// are completely eliminated from the $Globals constant buffer (shrinks VS CBV from ~7.6 KB -> ~96 B!).
	for (size_t pos = 0; pos < n; )
	{
		const size_t lineStart = pos;
		while (pos < n && stripped[pos] != '\n')
			++pos;
		const size_t lineEnd = pos;
		if (pos < n && stripped[pos] == '\n')
			++pos;

		size_t q = lineStart;
		while (q < lineEnd && (stripped[q] == ' ' || stripped[q] == '\t'))
			++q;
		if (q < lineEnd && stripped[q] == '#')
		{
			++q;
			while (q < lineEnd && (stripped[q] == ' ' || stripped[q] == '\t'))
				++q;
			if (lineEnd - q >= 7 && std::memcmp(stripped.data() + q, "include", 7) == 0)
			{
				q += 7;
				while (q < lineEnd && (stripped[q] == ' ' || stripped[q] == '\t'))
					++q;
				if (q < lineEnd && (stripped[q] == '"' || stripped[q] == '<'))
				{
					const char closeCh = (stripped[q] == '"') ? '"' : '>';
					++q;
					const size_t ns = q;
					while (q < lineEnd && stripped[q] != closeCh)
						++q;
					if (q < lineEnd && (q - ns) == 6 && _strnicmp(stripped.data() + ns, "skin.h", 6) == 0)
						edits.push_back({ lineStart, lineEnd, "// [DX12 UnifiedSkin: skin.h omitted]" });
				}
			}
		}
	}

	std::stable_sort(edits.begin(), edits.end(), [](const STextEdit& a, const STextEdit& b)
	{
		if (a.start != b.start) return a.start > b.start;
		return a.end > b.end;
	});

	outRewritten = expanded;
	for (const auto& e : edits)
		outRewritten.replace(e.start, e.end - e.start, e.replacement);

	return true;
}

bool CUnifiedSkinManager::VerifyPassthroughSignatureParity(
	const void* origBytecode,
	size_t origSize,
	const void* newBytecode,
	size_t newSize)
{
	if (!origBytecode || origSize == 0 || !newBytecode || newSize == 0)
		return false;

	Microsoft::WRL::ComPtr<ID3D12ShaderReflection> origRefl;
	Microsoft::WRL::ComPtr<ID3D12ShaderReflection> newRefl;
	if (FAILED(D3DReflect(origBytecode, origSize, IID_PPV_ARGS(&origRefl))) || !origRefl)
		return false;
	if (FAILED(D3DReflect(newBytecode, newSize, IID_PPV_ARGS(&newRefl))) || !newRefl)
		return false;

	D3D12_SHADER_DESC od{}, nd{};
	if (FAILED(origRefl->GetDesc(&od)) || FAILED(newRefl->GetDesc(&nd)))
		return false;

	// 1. Exact 1:1 Output Signature parity (every PS input interpolator & SV_Position must match!)
	if (od.OutputParameters != nd.OutputParameters)
		return false;

	for (UINT i = 0; i < od.OutputParameters; ++i)
	{
		D3D12_SIGNATURE_PARAMETER_DESC op{}, np{};
		if (FAILED(origRefl->GetOutputParameterDesc(i, &op)) ||
			FAILED(newRefl->GetOutputParameterDesc(i, &np)))
			return false;
		if (!op.SemanticName || !np.SemanticName || _stricmp(op.SemanticName, np.SemanticName) != 0)
			return false;
		if (op.SemanticIndex != np.SemanticIndex ||
			op.Register != np.Register ||
			op.SystemValueType != np.SystemValueType ||
			op.ComponentType != np.ComponentType ||
			op.Mask != np.Mask)
			return false;
	}

	// 2. Verify EVERY input parameter is provided by our 3-stream unified IA declaration
	for (UINT i = 0; i < nd.InputParameters; ++i)
	{
		D3D12_SIGNATURE_PARAMETER_DESC ip{};
		if (FAILED(newRefl->GetInputParameterDesc(i, &ip)) || !ip.SemanticName)
			return false;
		if (ip.SystemValueType != D3D_NAME_UNDEFINED)
			return false;

		const bool okPos0 = (_stricmp(ip.SemanticName, "POSITION") == 0 && ip.SemanticIndex == 0 &&
			ip.ComponentType == D3D_REGISTER_COMPONENT_FLOAT32);
		const bool okPos1 = (_stricmp(ip.SemanticName, "POSITION") == 0 && ip.SemanticIndex == 1 &&
			ip.ComponentType == D3D_REGISTER_COMPONENT_FLOAT32);
		const bool okTc0  = (_stricmp(ip.SemanticName, "TEXCOORD") == 0 && ip.SemanticIndex == 0 &&
			ip.ComponentType == D3D_REGISTER_COMPONENT_FLOAT32);
		const bool okTc13 = (_stricmp(ip.SemanticName, "TEXCOORD") == 0 && ip.SemanticIndex >= 1 && ip.SemanticIndex <= 3 &&
			ip.ComponentType == D3D_REGISTER_COMPONENT_UINT32);
		if (!okPos0 && !okPos1 && !okTc0 && !okTc13)
			return false;
	}

	// 3. Verify sbones_array / sbones_array_prev were completely dead-code-eliminated
	for (UINT cb = 0; cb < nd.ConstantBuffers; ++cb)
	{
		ID3D12ShaderReflectionConstantBuffer* cbuf = newRefl->GetConstantBufferByIndex(cb);
		if (!cbuf) continue;
		D3D12_SHADER_BUFFER_DESC cbd{};
		if (FAILED(cbuf->GetDesc(&cbd))) continue;
		for (UINT v = 0; v < cbd.Variables; ++v)
		{
			ID3D12ShaderReflectionVariable* var = cbuf->GetVariableByIndex(v);
			if (!var) continue;
			D3D12_SHADER_VARIABLE_DESC vd{};
			if (SUCCEEDED(var->GetDesc(&vd)) && vd.Name)
			{
				if (0 == _stricmp(vd.Name, "sbones_array") || 0 == _stricmp(vd.Name, "sbones_array_prev"))
					return false;
			}
		}
	}

	return true;
}

SVS* CUnifiedSkinManager::GetOrCreatePassthroughVS(SVS* origVs)
{
	if (!origVs || !origVs->vs || !origVs->vs->IsValid() || !origVs->cName.size())
		return nullptr;

	SRecordedModelVsSource rec;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		if (auto it = m_passVsCache.find(origVs); it != m_passVsCache.end())
			return it->second.passVs._get();

		auto srcIt = m_vsSources.find(origVs);
		if (srcIt == m_vsSources.end())
		{
			SPassthroughVsEntry miss{};
			miss.attempted = true;
			m_passVsCache.emplace(origVs, std::move(miss));
			++m_vsFallbackCount;
			return nullptr;
		}
		rec = srcIt->second;
	}

	auto recordFallback = [&](const char* reason) -> SVS*
	{
		Msg("~ [DX12 UnifiedSkin] Fallback to legacy VS skinning for '%s': %s", rec.name.c_str(), reason);
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		SPassthroughVsEntry miss{};
		miss.attempted = true;
		m_passVsCache[origVs] = std::move(miss);
		++m_vsFallbackCount;
		return nullptr;
	};

	if (!IsEligibleModelVsName(rec.name.c_str()))
		return recordFallback("ineligible VS name");

	// Determine skinning macro active in original compilation
	int skinMode = 0; // 0 = unsupported/SKIN_0
	bool foundSkinMacro = false;
	for (const auto& kv : rec.defines)
	{
		if (kv.first == "SKIN_1")      { skinMode = 1; foundSkinMacro = true; break; }
		if (kv.first == "SKIN_2")      { skinMode = 2; foundSkinMacro = true; break; }
		if (kv.first == "SKIN_3")      { skinMode = 3; foundSkinMacro = true; break; }
		if (kv.first == "SKIN_4")      { skinMode = 4; foundSkinMacro = true; break; }
		if (kv.first == "SKIN_NONE")   { skinMode = -1; foundSkinMacro = true; break; }
		if (kv.first == "SKIN_0")      { return recordFallback("SKIN_0 single-bone shader"); }
	}
	if (!foundSkinMacro)
		return recordFallback("no SKIN_1..4/SKIN_NONE macro");

	const bool hasVModelPPrev = DetectVModelHasPrev();
	std::string rewritten;
	if (!RewriteModelVsSource(rec.source, rec.entryPoint, skinMode, hasVModelPPrev, rewritten))
		return recordFallback("source rewrite unsupported (custom mod syntax)");

	std::vector<D3D_SHADER_MACRO> macros;
	macros.reserve(rec.defines.size() + 1);
	for (const auto& kv : rec.defines)
		macros.push_back({ kv.first.c_str(), kv.second.c_str() });
	macros.push_back({ nullptr, nullptr });

	const std::string passName = "__unified_skin__" + rec.name;
	const DWORD compileFlags = D3DCOMPILE_PACK_MATRIX_ROW_MAJOR | D3DCOMPILE_OPTIMIZATION_LEVEL3;

	std::vector<u8> bytecode;
	if (ps_r4_shader_cache && !r__shader_debug)
	{
		ID3DBlob* errBlob = nullptr;
		const HRESULT hrCache = CDX11ShaderCache::Instance().CompileOrLoadFromSource(
			passName.c_str(),
			reinterpret_cast<const DWORD*>(rewritten.data()),
			static_cast<UINT>(rewritten.size()),
			rec.entryPoint.c_str(),
			"vs_5_0",
			macros.data(),
			compileFlags,
			RImplementation.ComputeShaderSettingsSignature(),
			true,
			bytecode,
			&errBlob);
		_RELEASE(errBlob);
		if (FAILED(hrCache) || bytecode.empty())
			return recordFallback("FXC compile failed (cached path)");
	}
	else
	{
		CModelVsIncluder includer;
		Microsoft::WRL::ComPtr<ID3DBlob> codeBlob, errBlob;
		HRESULT hr = D3DCompile(
			rewritten.data(), rewritten.size(), passName.c_str(),
			macros.data(), &includer, rec.entryPoint.c_str(), "vs_5_0",
			compileFlags, 0, &codeBlob, &errBlob);
		if (FAILED(hr) || !codeBlob)
		{
			Microsoft::WRL::ComPtr<ID3DBlob> compatCode, compatErr;
			hr = D3DCompile(
				rewritten.data(), rewritten.size(), passName.c_str(),
				macros.data(), &includer, rec.entryPoint.c_str(), "vs_5_0",
				compileFlags | D3DCOMPILE_ENABLE_BACKWARDS_COMPATIBILITY, 0, &compatCode, &compatErr);
			if (SUCCEEDED(hr) && compatCode)
				codeBlob = compatCode;
		}
		if (FAILED(hr) || !codeBlob)
			return recordFallback("FXC compile failed");
		const u8* ptr = static_cast<const u8*>(codeBlob->GetBufferPointer());
		bytecode.assign(ptr, ptr + codeBlob->GetBufferSize());
	}

	if (!VerifyPassthroughSignatureParity(origVs->vs->GetData(), origVs->vs->GetSize(), bytecode.data(), bytecode.size()))
		return recordFallback("DXBC output/input signature parity check failed");

	auto* mod = new xrDX12::CDx12ShaderModule();
	if (!mod->LoadFromBytecode(bytecode.data(), bytecode.size(), xrDX12::EShaderStage::Vertex,
			xrDX12::EShaderFormat::FXC_DXBC_SM50, passName.c_str()))
	{
		mod->Release();
		return recordFallback("shader module creation failed");
	}

	Microsoft::WRL::ComPtr<ID3D12ShaderReflection> refl;
	if (FAILED(D3DReflect(bytecode.data(), bytecode.size(), IID_PPV_ARGS(&refl))) || !refl)
	{
		mod->Release();
		return recordFallback("D3DReflect failed");
	}

	ref_vs passVs;
	SVS* sh = xr_new<SVS>();
	sh->set_name(passName.c_str());
	sh->vs = mod;
	sh->skinning = origVs->skinning;
	sh->constants.parse(refl.Get(), RC_dest_vertex);
	sh->bus_uv_first = origVs->bus_uv_first;

	Microsoft::WRL::ComPtr<ID3DBlob> sigBlob;
	if (SUCCEEDED(D3DGetInputSignatureBlob(bytecode.data(), bytecode.size(), &sigBlob)) && sigBlob && DEV)
		sh->signature = DEV->_CreateInputSignature(sigBlob.Get());
	passVs = sh;

	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		SPassthroughVsEntry entry{};
		entry.attempted = true;
		entry.passVs = passVs;
		m_passVsCache[origVs] = std::move(entry);
		++m_vsCompiledCount;
	}

	Msg("* [DX12 UnifiedSkin] Compiled mod-safe passthrough VS '%s' (skin=%d, P_prev=%d, CBVs=%u)",
		rec.name.c_str(), skinMode, int(hasVModelPPrev), mod->GetRequiredCbvSlots());
	return passVs._get();
}

R_constant_table* CUnifiedSkinManager::GetOrCreatePassthroughCTable(
	R_constant_table* origCs,
	SVS* passVs)
{
	if (!origCs || !passVs)
		return nullptr;

	const std::pair<const void*, const void*> key{ origCs, passVs };
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		if (auto it = m_passCTableCache.find(key); it != m_passCTableCache.end())
			return it->second.ctable._get();
	}

	ref_ctable ct;
	R_constant_table* rawCt = xr_new<R_constant_table>();
	ct = rawCt;

	rawCt->dt_instance_size = origCs->dt_instance_size;
	for (const auto& cbRec : origCs->m_CBTable)
	{
		if ((cbRec.first & CB_BufferTypeMask) != CB_BufferVertexShader)
			rawCt->m_CBTable.push_back(cbRec);
	}
	for (const auto& cbRec : passVs->constants.m_CBTable)
		rawCt->m_CBTable.push_back(cbRec);

	auto findInRaw = [&](const shared_str& name) -> R_constant*
	{
		for (const auto& c : rawCt->table)
		{
			if (c && c->name.equal(name))
				return c._get();
		}
		return nullptr;
	};

	// Copy non-VS constants & PS/GS/HS/DS samplers from origCs
	for (const auto& src : origCs->table)
	{
		if (!src) continue;
		if (src->destination & RC_dest_sampler)
		{
			if (src->type == RC_dx10texture &&
				src->samp.index >= CTexture::rstVertex && src->samp.index < CTexture::rstGeometry)
				continue;
			if (passVs->constants.get(src->name.c_str()) != nullptr)
				continue;

			ref_constant c = xr_new<R_constant>(*src);
			rawCt->table.push_back(c);
			continue;
		}

		const u32 strippedDest = src->destination & ~(u32(RC_dest_vertex) | u32(RC_dest_vertex_cb_index_mask));
		if ((strippedDest & 0xFFu) == 0u)
			continue;

		ref_constant c = xr_new<R_constant>(*src);
		c->destination = strippedDest;
		c->vs = R_constant_load{};
		rawCt->table.push_back(c);
	}

	// Merge VS constants & resources from passVs->constants (inheriting handlers from origCs)
	for (const auto& src : passVs->constants.table)
	{
		if (!src) continue;
		R_constant* origEntry = origCs->get(src->name.c_str());

		if (src->destination & RC_dest_sampler)
		{
			if (!findInRaw(src->name))
			{
				ref_constant c = xr_new<R_constant>(*src);
				rawCt->table.push_back(c);
			}
			continue;
		}

		if (R_constant* existing = findInRaw(src->name))
		{
			existing->destination |= src->destination;
			existing->vs = src->vs;
			existing->used |= src->used;
			if (!existing->handler && origEntry)
				existing->handler = origEntry->handler;
		}
		else
		{
			ref_constant c = xr_new<R_constant>(*src);
			c->handler = origEntry ? origEntry->handler : nullptr;
			rawCt->table.push_back(c);
		}
	}

	std::sort(rawCt->table.begin(), rawCt->table.end(), [](const ref_constant& a, const ref_constant& b) noexcept
	{
		return a->name < b->name;
	});

	std::lock_guard<std::mutex> lock(m_cacheMutex);
	SPassthroughCTableEntry entry{};
	entry.attempted = true;
	entry.ctable = ct;
	m_passCTableCache[key] = entry;
	return entry.ctable._get();
}

#endif // USE_DX12
