#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_gpu_tree_cull.h"
#include "r5_unified_skin.h"
#include "r5.h"
#include "r5_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_allocator.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRender/FTreeVisual.h"
#include "../xrRender/r__dsgraph_manager.h"
#include "../xrRender/ResourceManager.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "../xrRender/xrRender_console.h"
#include "../../xrCore/profiler.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

extern float r_ssaGLOD_start, r_ssaGLOD_end;

// Lifetime hooks called from dx12_resourcemanager_resources.cpp
void R5_OnDeleteVS(const SVS* vs)
{
	CGpuTreeCuller::Instance().OnDeleteVS(vs);
	CUnifiedSkinManager::Instance().OnDeleteVS(vs);
}

void R5_OnDeleteCTable(const R_constant_table* ct)
{
	CGpuTreeCuller::Instance().OnDeleteCTable(ct);
	CUnifiedSkinManager::Instance().OnDeleteCTable(ct);
}

namespace
{
	class CTreeVsIncluder final : public ID3DInclude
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

	// Upload static structured buffer via immediate staging (safe during level_Load when !IsFrameActive)
	bool UploadStaticStructuredBuffer(
		xrDX12::CDx12NativeBuffer& buf,
		const char* name,
		const void* data,
		u32 elemCount,
		u32 strideBytes)
	{
		if (!data || elemCount == 0 || strideBytes == 0)
			return false;
		if (!buf.CreateStructured(name, elemCount, strideBytes, false))
			return false;

		const uint64_t totalBytes = uint64_t(elemCount) * strideBytes;
		xrDX12::SGpuAllocation staging;
		void* mapped = nullptr;
		if (!xrDX12::CDx12Allocator::Instance().CreateStagingBuffer(totalBytes, staging, &mapped) || !mapped)
		{
			buf.Destroy();
			return false;
		}
		std::memcpy(mapped, data, static_cast<size_t>(totalBytes));
		staging.resource->Unmap(0, nullptr);

		auto& dev = xrDX12::CDx12Device::Instance();
		bool inlineOnFrame = false;
		ID3D12GraphicsCommandList* cmd = dev.BeginUploadCommands(inlineOnFrame);
		if (!cmd)
		{
			staging.Reset();
			buf.Destroy();
			return false;
		}

		buf.TransitionTo(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
		dev.FlushBarriers(cmd);
		cmd->CopyBufferRegion(buf.GetResource(), 0, staging.resource, 0, totalBytes);
		buf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
		dev.FlushBarriers(cmd);

		dev.EndUploadCommands(inlineOnFrame, staging, totalBytes);
		return true;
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

			// Scan leading whitespace/block comments on this line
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
					{
						++p;
					}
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

			// Update persistent block-comment state across the full line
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

	// Build a comment-stripped copy of identical byte length (replacing comment chars with spaces, preserving \n)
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
				{
					out[i] = ' ';
				}
				continue;
			}
			if (inStr)
			{
				if (c == '\\' && i + 1 < n)
				{
					++i;
				}
				else if (c == '"')
				{
					inStr = false;
				}
				continue;
			}
			if (c == '"')
			{
				inStr = true;
			}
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

	struct STextEdit
	{
		size_t      start = 0;
		size_t      end = 0;
		std::string replacement;
	};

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

	bool IsTargetInstVar(const std::string& name)
	{
		return name == "m_xform" || name == "m_xform_v" ||
			name == "c_scale" || name == "c_bias" || name == "c_sun";
	}

	struct SArchKey
	{
		SGeometry* geom = nullptr;
		u32        vBase = 0;
		u32        lodCount = 0;
		u32        indexCount[CGpuTreeCuller::kMaxLodBuckets]{};
		u32        startIndex[CGpuTreeCuller::kMaxLodBuckets]{};

		bool operator==(const SArchKey& o) const noexcept
		{
			if (geom != o.geom || vBase != o.vBase || lodCount != o.lodCount)
				return false;
			for (u32 i = 0; i < lodCount; ++i)
			{
				if (indexCount[i] != o.indexCount[i] || startIndex[i] != o.startIndex[i])
					return false;
			}
			return true;
		}
	};

	struct SArchKeyHash
	{
		size_t operator()(const SArchKey& k) const noexcept
		{
			uint64_t h = 14695981039346656037ull;
			auto mix = [&](uint64_t v)
			{
				h ^= v;
				h *= 1099511628211ull;
			};
			mix(reinterpret_cast<uintptr_t>(k.geom));
			mix(k.vBase);
			mix(k.lodCount);
			for (u32 i = 0; i < k.lodCount; ++i)
			{
				mix(k.indexCount[i]);
				mix(k.startIndex[i]);
			}
			return static_cast<size_t>(h);
		}
	};

	bool PacketsHaveSameState(const R_dsgraph::RenderPacket& a, const R_dsgraph::RenderPacket& b) noexcept
	{
		return a.pState == b.pState &&
			a.pGS == b.pGS &&
			a.pHS == b.pHS &&
			a.pDS == b.pDS &&
			a.pVS == b.pVS &&
			a.pPS == b.pPS &&
			a.pCS == b.pCS &&
			a.pTextures == b.pTextures;
	}

	bool ComparePacketStateAndTreeArch(const R_dsgraph::RenderPacket& a, const R_dsgraph::RenderPacket& b) noexcept
	{
		if (a.pState != b.pState) return a.pState < b.pState;
		if (a.pGS != b.pGS) return a.pGS < b.pGS;
		if (a.pHS != b.pHS) return a.pHS < b.pHS;
		if (a.pDS != b.pDS) return a.pDS < b.pDS;
		if (a.pVS != b.pVS) return a.pVS < b.pVS;
		if (a.pPS != b.pPS) return a.pPS < b.pPS;
		if (a.pCS != b.pCS) return a.pCS < b.pCS;
		if (a.pTextures != b.pTextures) return a.pTextures < b.pTextures;

		const auto getArch = [](const R_dsgraph::RenderPacket& p) -> u32
		{
			if (p.item.fov != 0.f || p.pHS != nullptr || p.pDS != nullptr || !p.item.pVisual)
				return u32(-1);
			const u32 t = p.item.pVisual->Type;
			if (t != MT_TREE_ST && t != MT_TREE_PM)
				return u32(-1);
			const auto* tv = static_cast<const FTreeVisual*>(p.item.pVisual);
			return (tv->m_gpuTreeId != u32(-1)) ? tv->m_gpuTreeArchId : u32(-1);
		};
		return getArch(a) < getArch(b);
	}
} // namespace

CGpuTreeCuller& CGpuTreeCuller::Instance()
{
	static CGpuTreeCuller s_instance;
	return s_instance;
}

bool CGpuTreeCuller::IsEligibleTreeVsName(const char* name)
{
	if (!name || !name[0])
		return false;
	return StartsWithNoCase(name, "deffer_tree_") || StartsWithNoCase(name, "shadow_direct_tree");
}

void CGpuTreeCuller::RecordTreeVsSource(
	const SVS* vs,
	const char* name,
	const char* sourceCode,
	size_t sourceLen,
	const char* entryPoint,
	const D3D_SHADER_MACRO* defines)
{
	if (!vs || !name || !sourceCode || sourceLen == 0 || !IsEligibleTreeVsName(name))
		return;

	SRecordedVsSource rec;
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

	SInstVsEntry oldVsEntry;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		m_vsSources[vs] = std::move(rec);
		if (auto it = m_instVsCache.find(vs); it != m_instVsCache.end())
		{
			oldVsEntry = std::move(it->second);
			m_instVsCache.erase(it);
		}
	}
}

void CGpuTreeCuller::OnDeleteVS(const SVS* vs)
{
	if (!vs)
		return;
	SInstVsEntry deadVsEntry;
	std::vector<SInstCTableEntry> deadCTables;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		m_vsSources.erase(vs);

		SVS* deadInstVs = nullptr;
		if (auto it = m_instVsCache.find(vs); it != m_instVsCache.end())
		{
			deadInstVs = it->second.instVs._get();
			deadVsEntry = std::move(it->second);
			m_instVsCache.erase(it);
		}
		if (deadInstVs)
		{
			for (auto it = m_instCTableCache.begin(); it != m_instCTableCache.end(); )
			{
				if (it->first.second == deadInstVs)
				{
					deadCTables.push_back(std::move(it->second));
					it = m_instCTableCache.erase(it);
				}
				else
					++it;
			}
		}
	}
	// Destroy ref_ctable / ref_vs outside m_cacheMutex so destructors can never re-enter lock.
	deadCTables.clear();
	deadVsEntry.instVs = nullptr;
}

void CGpuTreeCuller::OnDeleteCTable(const R_constant_table* ct)
{
	if (!ct)
		return;
	std::vector<SInstCTableEntry> deadCTables;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		for (auto it = m_instCTableCache.begin(); it != m_instCTableCache.end(); )
		{
			if (it->first.first == ct)
			{
				deadCTables.push_back(std::move(it->second));
				it = m_instCTableCache.erase(it);
			}
			else
				++it;
		}
	}
	deadCTables.clear();
}

void CGpuTreeCuller::UnloadLevel()
{
	EndPass();
	m_levelReady = false;
	m_archetypeCount = 0;
	m_treeCount = 0;
	m_archetypes.clear();
	m_instanceBuf.Destroy();
	m_cullMetaBuf.Destroy();
	m_swiSlicesBuf.Destroy();
}

void CGpuTreeCuller::Destroy()
{
	UnloadLevel();
	m_csClearArgs.reset();
	m_csCullTrees.reset();
	m_visTreesBuf.Destroy();
	m_slotInitBuf.Destroy();
	m_batchMetaBuf.Destroy();
	m_culledTreeIdsBuf.Destroy();
	m_indirectArgsBuf.Destroy();

	m_cpuVisTrees.clear();
	m_cpuSlotInit.clear();
	m_cpuBatchMeta.clear();
	for (u32 p = 0; p < SHADER_PASSES_MAX; ++p)
	{
		m_activeQueues[p] = nullptr;
		m_preparedBatches[p].clear();
		m_batchCursor[p] = 0;
	}

	decltype(m_instCTableCache) deadCTables;
	decltype(m_instVsCache) deadVs;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		deadCTables = std::move(m_instCTableCache);
		deadVs = std::move(m_instVsCache);
		m_vsSources.clear();
	}
	// Destroy ref_ctable before ref_vs outside m_cacheMutex to avoid self-deadlock on ~SVS/~R_constant_table.
	deadCTables.clear();
	deadVs.clear();

	m_shadersAttempted = false;
	m_shadersReady = false;
	m_visCap = 0;
	m_culledCap = 0;
	m_slotCap = 0;
	m_batchCap = 0;
	m_vsCompiledCount = 0;
	m_vsFallbackCount = 0;
	m_indirectBatchesSubmitted = 0;
	m_indirectDrawsMerged = 0;
}

void CGpuTreeCuller::EndPass()
{
	m_passActive = false;
	for (u32 p = 0; p < SHADER_PASSES_MAX; ++p)
	{
		m_activeQueues[p] = nullptr;
		m_preparedBatches[p].clear();
		m_batchCursor[p] = 0;
	}
}

bool CGpuTreeCuller::IsPassActiveForQueue(const R_dsgraph::RenderQueue* queue) const
{
	if (!m_passActive || !queue)
		return false;
	for (u32 p = 0; p < SHADER_PASSES_MAX; ++p)
	{
		if (m_activeQueues[p] == queue && !m_preparedBatches[p].empty())
			return true;
	}
	return false;
}

const CGpuTreeCuller::SPreparedBatch* CGpuTreeCuller::MatchPreparedBatch(u32 iPass, size_t pktIdx)
{
	if (!m_passActive || iPass >= SHADER_PASSES_MAX)
		return nullptr;

	auto& batches = m_preparedBatches[iPass];
	size_t& cur = m_batchCursor[iPass];
	while (cur < batches.size() && batches[cur].startPkt < pktIdx)
		++cur;
	if (cur < batches.size() && batches[cur].startPkt == pktIdx)
	{
		const SPreparedBatch* out = &batches[cur];
		++cur;
		return out;
	}
	return nullptr;
}

void CGpuTreeCuller::BuildFromVisuals(const xr_vector<dxRender_Visual*>& visuals)
{
	UnloadLevel();

	if (!xrDX12::CDx12Device::Instance().IsCreated() || visuals.empty())
		return;

	CTimer buildTimer;
	buildTimer.Start();

	std::unordered_map<SArchKey, u32, SArchKeyHash> archLookup;
	std::vector<STreeArchetype> archetypes;
	std::vector<STreeInstanceDataGPU> instances;
	std::vector<STreeCullMetaGPU> cullMetas;
	std::vector<STreeSwiSliceGPU> swiSlices;

	instances.reserve(4096);
	cullMetas.reserve(4096);

	for (dxRender_Visual* baseV : visuals)
	{
		if (!baseV || (baseV->Type != MT_TREE_ST && baseV->Type != MT_TREE_PM))
			continue;

		FTreeVisual* tv = static_cast<FTreeVisual*>(baseV);
		tv->m_gpuTreeId = u32(-1);
		tv->m_gpuTreeArchId = u32(-1);

		if (!tv->rm_geom._get() || !tv->p_rm_Vertices || !tv->p_rm_Indices)
			continue;

		STreeSwiSliceGPU localSlices[kMaxLodBuckets]{};
		u32 lodCount = 0;
		bool isPM = false;

		if (baseV->Type == MT_TREE_PM)
		{
			auto* pm = static_cast<FTreeVisual_PM*>(tv);
			const FSlideWindowItem* swi = pm->GetSWI();
			if (!swi || swi->count == 0 || !swi->sw)
				continue;

			isPM = true;
			u32 sampleIndices[kMaxLodBuckets]{};
			u32 sampleCount = 0;
			if (swi->count <= kMaxLodBuckets)
			{
				sampleCount = swi->count;
				for (u32 i = 0; i < sampleCount; ++i)
					sampleIndices[i] = i;
			}
			else
			{
				sampleCount = kMaxLodBuckets;
				sampleIndices[0] = 0;
				sampleIndices[1] = swi->count / 3u;
				sampleIndices[2] = (2u * swi->count) / 3u;
				sampleIndices[3] = swi->count - 1u;
			}

			for (u32 i = 0; i < sampleCount; ++i)
			{
				const FSlideWindow& sw = swi->sw[sampleIndices[i]];
				if (sw.num_tris == 0)
					continue;
				const u32 idxCount = u32(sw.num_tris) * 3u;
				const u32 startIdx = tv->iBase + sw.offset;
				// Deduplicate identical consecutive LOD slices
				if (lodCount > 0 &&
					localSlices[lodCount - 1].indexCount == idxCount &&
					localSlices[lodCount - 1].startIndex == startIdx)
					continue;
				localSlices[lodCount].indexCount = idxCount;
				localSlices[lodCount].startIndex = startIdx;
				localSlices[lodCount].baseVertex = tv->vBase;
				localSlices[lodCount].pad = 0;
				++lodCount;
			}
			if (lodCount == 0)
				continue;
		}
		else
		{
			if (tv->dwPrimitives == 0 || tv->iCount == 0)
				continue;
			lodCount = 1;
			localSlices[0].indexCount = tv->dwPrimitives * 3u;
			localSlices[0].startIndex = tv->iBase;
			localSlices[0].baseVertex = tv->vBase;
			localSlices[0].pad = 0;
		}

		SArchKey key{};
		key.geom = tv->rm_geom._get();
		key.vBase = tv->vBase;
		key.lodCount = lodCount;
		for (u32 i = 0; i < lodCount; ++i)
		{
			key.indexCount[i] = localSlices[i].indexCount;
			key.startIndex[i] = localSlices[i].startIndex;
		}

		u32 archId = 0;
		auto it = archLookup.find(key);
		if (it != archLookup.end())
		{
			archId = it->second;
		}
		else
		{
			archId = static_cast<u32>(archetypes.size());
			archLookup.emplace(key, archId);
			STreeArchetype arch{};
			arch.geom = key.geom;
			arch.vBase = key.vBase;
			arch.lodCount = lodCount;
			for (u32 i = 0; i < lodCount; ++i)
				arch.slices[i] = localSlices[i];
			archetypes.push_back(arch);

			for (u32 i = 0; i < kMaxLodBuckets; ++i)
				swiSlices.push_back(i < lodCount ? localSlices[i] : localSlices[lodCount - 1]);
		}

		const u32 treeId = static_cast<u32>(instances.size());
		const Fmatrix& xf = tv->GetXform();
		const auto& cs = tv->GetCScale();
		const auto& cb = tv->GetCBias();

		STreeInstanceDataGPU inst{};
		inst.m0.set(xf._11, xf._21, xf._31, xf._41);
		inst.m1.set(xf._12, xf._22, xf._32, xf._42);
		inst.m2.set(xf._13, xf._23, xf._33, xf._43);
		inst.hemiSun.set(cs.hemi, cb.hemi, cs.sun, cb.sun);
		instances.push_back(inst);

		STreeCullMetaGPU meta{};
		meta.sphere.set(tv->vis.sphere.P.x, tv->vis.sphere.P.y, tv->vis.sphere.P.z, tv->vis.sphere.R);
		meta.archetypeId = archId;
		meta.visualFlags = (isPM ? 1u : 0u) | ((lodCount & 7u) << 1u);
		meta.lodScale = tv->vis.sphere.R;
		meta.pad = 0;
		cullMetas.push_back(meta);

		tv->m_gpuTreeId = treeId;
		tv->m_gpuTreeArchId = archId;
	}

	if (instances.empty() || archetypes.empty())
		return;

	if (!UploadStaticStructuredBuffer(m_instanceBuf, "R5_TreeInstances", instances.data(),
			static_cast<u32>(instances.size()), sizeof(STreeInstanceDataGPU)) ||
		!UploadStaticStructuredBuffer(m_cullMetaBuf, "R5_TreeCullMeta", cullMetas.data(),
			static_cast<u32>(cullMetas.size()), sizeof(STreeCullMetaGPU)) ||
		!UploadStaticStructuredBuffer(m_swiSlicesBuf, "R5_TreeSwiSlices", swiSlices.data(),
			static_cast<u32>(swiSlices.size()), sizeof(STreeSwiSliceGPU)))
	{
		// Clear visual IDs so legacy path runs cleanly
		for (dxRender_Visual* baseV : visuals)
		{
			if (baseV && (baseV->Type == MT_TREE_ST || baseV->Type == MT_TREE_PM))
			{
				auto* tv = static_cast<FTreeVisual*>(baseV);
				tv->m_gpuTreeId = u32(-1);
				tv->m_gpuTreeArchId = u32(-1);
			}
		}
		UnloadLevel();
		return;
	}

	m_archetypes = std::move(archetypes);
	m_archetypeCount = static_cast<u32>(m_archetypes.size());
	m_treeCount = static_cast<u32>(instances.size());
	m_levelReady = true;

	Msg("* [DX12 GpuTrees] Built %u tree instances across %u archetypes in %u ms (%.2f MB GPU)",
		m_treeCount, m_archetypeCount, buildTimer.GetElapsed_ms(),
		double(m_instanceBuf.GetSizeBytes() + m_cullMetaBuf.GetSizeBytes() + m_swiSlicesBuf.GetSizeBytes()) / (1024.0 * 1024.0));
}

bool CGpuTreeCuller::RewriteTreeVsSource(
	const std::string& rawSource,
	const std::string& entryPoint,
	std::string& outRewritten,
	bool& outHasXformV)
{
	outRewritten.clear();
	outHasXformV = false;

	std::string expanded;
	if (!ExpandLocalVsIncludes(rawSource, 0, expanded))
		return false;

	const std::string stripped = StripCommentsPreserveOffsets(expanded);
	const size_t n = stripped.size();

	// Reject if shader already declares SV_InstanceID
	if (stripped.find("SV_InstanceID") != std::string::npos)
		return false;

	// Step 1: Verify c_scale / c_bias never access .rgb/.xyz inside function bodies
	{
		int braceDepth = 0;
		for (size_t i = 0; i < n; ++i)
		{
			const char c = stripped[i];
			if (c == '{') { ++braceDepth; continue; }
			if (c == '}') { if (braceDepth > 0) --braceDepth; continue; }
			if (braceDepth <= 0)
				continue;

			if (IsIdentStart(c) && (i == 0 || !IsIdentChar(stripped[i - 1])))
			{
				size_t j = i + 1;
				while (j < n && IsIdentChar(stripped[j]))
					++j;
				const size_t idLen = j - i;
				const bool isScale = (idLen == 7 && std::memcmp(stripped.data() + i, "c_scale", 7) == 0);
				const bool isBias = (idLen == 6 && std::memcmp(stripped.data() + i, "c_bias", 6) == 0);
				if (isScale || isBias)
				{
					size_t k = j;
					while (k < n && std::isspace(static_cast<unsigned char>(stripped[k])))
						++k;
					if (k >= n || stripped[k] != '.')
						return false;
					++k;
					while (k < n && std::isspace(static_cast<unsigned char>(stripped[k])))
						++k;
					size_t swStart = k;
					while (k < n && IsIdentChar(stripped[k]))
						++k;
					if (k == swStart)
						return false;
					for (size_t s = swStart; s < k; ++s)
					{
						if (stripped[s] != 'w' && stripped[s] != 'a')
							return false;
					}
				}
				i = j - 1;
			}
		}
	}

	// Step 2: Scan top-level declarations for m_xform, m_xform_v, c_scale, c_bias, c_sun
	std::vector<STextEdit> edits;
	bool hasXform = false;
	bool hasXformV = false;
	bool hasCScale = false;
	bool hasCBias = false;
	bool hasCSun = false;
	std::string cSunType = "float2";
	size_t lastTargetDeclEnd = 0;

	{
		int braceDepth = 0;
		size_t i = 0;
		while (i < n)
		{
			while (i < n && std::isspace(static_cast<unsigned char>(stripped[i])))
				++i;
			if (i >= n)
				break;

			if (stripped[i] == '#' && braceDepth == 0)
			{
				while (i < n && stripped[i] != '\n')
					++i;
				continue;
			}
			if (stripped[i] == '{')
			{
				++braceDepth;
				++i;
				continue;
			}
			if (stripped[i] == '}')
			{
				if (braceDepth > 0) --braceDepth;
				++i;
				continue;
			}

			if (braceDepth > 0)
			{
				++i;
				continue;
			}

			// Top-level statement starting at i: scan up to ';', '{', or newline preprocessor '#'
			const size_t stmtStart = i;
			bool hitBrace = false;
			bool hitSemi = false;
			while (i < n)
			{
				if (stripped[i] == ';')
				{
					hitSemi = true;
					++i;
					break;
				}
				if (stripped[i] == '{')
				{
					hitBrace = true;
					++braceDepth;
					++i;
					break;
				}
				if (stripped[i] == '#' && (i == 0 || stripped[i - 1] == '\n'))
				{
					break;
				}
				++i;
			}

			if (!hitSemi || hitBrace)
				continue;

			const size_t stmtEnd = i; // right after ';'
			const std::string stmt = TrimWhitespace(stripped.substr(stmtStart, stmtEnd - stmtStart - 1));
			if (stmt.empty())
				continue;

			// Parse optional storage qualifiers + type token + comma-separated declarators
			size_t p = 0;
			auto nextWord = [&](std::string& out) -> bool
			{
				while (p < stmt.size() && std::isspace(static_cast<unsigned char>(stmt[p])))
					++p;
				if (p >= stmt.size() || !IsIdentStart(stmt[p]))
					return false;
				const size_t s = p;
				while (p < stmt.size() && IsIdentChar(stmt[p]))
					++p;
				out = stmt.substr(s, p - s);
				return true;
			};

			std::string tok;
			if (!nextWord(tok))
				continue;
			while (tok == "uniform" || tok == "row_major" || tok == "column_major" || tok == "static" || tok == "extern")
			{
				if (!nextWord(tok))
				{
					tok.clear();
					break;
				}
			}
			const std::string typeTok = tok;
			if (typeTok != "float3x4" && typeTok != "float4x3" && typeTok != "float4" &&
				typeTok != "float3" && typeTok != "float2" && typeTok != "float")
				continue;

			const std::string rest = TrimWhitespace(stmt.substr(p));
			if (rest.empty())
				continue;

			// Split comma-separated declarators
			std::vector<std::string> keptVars;
			std::vector<std::string> targetVars;
			bool hasUnsupportedSyntax = false;
			size_t cpos = 0;
			while (cpos < rest.size())
			{
				size_t comma = rest.find(',', cpos);
				std::string part = (comma == std::string::npos) ? rest.substr(cpos) : rest.substr(cpos, comma - cpos);
				part = TrimWhitespace(part);
				cpos = (comma == std::string::npos) ? rest.size() : (comma + 1);
				if (part.empty())
					continue;

				// Extract bare identifier name of this declarator
				size_t idEnd = 0;
				while (idEnd < part.size() && IsIdentChar(part[idEnd]))
					++idEnd;
				const std::string varName = part.substr(0, idEnd);
				if (IsTargetInstVar(varName))
				{
					// Reject if target variable has array brackets, initializer, or semantic/register
					if (idEnd != part.size())
					{
						hasUnsupportedSyntax = true;
						break;
					}
					targetVars.push_back(varName);
				}
				else
				{
					keptVars.push_back(part);
				}
			}
			if (hasUnsupportedSyntax)
				return false;
			if (targetVars.empty())
				continue;

			// Validate types and record flags
			for (const std::string& v : targetVars)
			{
				if (v == "m_xform")
				{
					if (typeTok != "float3x4")
						return false;
					hasXform = true;
				}
				else if (v == "m_xform_v")
				{
					if (typeTok != "float3x4")
						return false;
					hasXformV = true;
				}
				else if (v == "c_scale")
				{
					if (typeTok != "float4")
						return false;
					hasCScale = true;
				}
				else if (v == "c_bias")
				{
					if (typeTok != "float4")
						return false;
					hasCBias = true;
				}
				else if (v == "c_sun")
				{
					if (typeTok != "float2" && typeTok != "float4")
						return false;
					hasCSun = true;
					cSunType = typeTok;
				}
			}

			std::string repl;
			if (!keptVars.empty())
			{
				repl += "uniform " + typeTok + " ";
				for (size_t k = 0; k < keptVars.size(); ++k)
				{
					if (k > 0) repl += ", ";
					repl += keptVars[k];
				}
				repl += ";\n";
			}
			for (const std::string& v : targetVars)
				repl += "static " + typeTok + " " + v + ";\n";

			edits.push_back({ stmtStart, stmtEnd, std::move(repl) });
			lastTargetDeclEnd = std::max(lastTargetDeclEnd, stmtEnd);
		}
	}

	if (!hasXform || lastTargetDeclEnd == 0)
		return false;

	// Step 3: Inject STreeInstanceDataGPU, SRVs t12/t13, tree_inst_base, and InitTreeInstance() right after last rewritten decl
	{
		std::string helper;
		helper.reserve(1024);
		helper += "\n// [DX12 GPU-Driven Instanced Trees]\n";
		helper += "struct STreeInstanceDataGPU\n{\n";
		helper += "\tfloat4 m0;\n\tfloat4 m1;\n\tfloat4 m2;\n\tfloat4 hemiSun;\n};\n";
		helper += "StructuredBuffer<STreeInstanceDataGPU> g_TreeInstances : register(t12);\n";
		helper += "StructuredBuffer<uint>                 g_CulledTreeIds : register(t13);\n";
		helper += "uniform float4 tree_inst_base;\n";
		helper += "void InitTreeInstance(uint tree_inst_id)\n{\n";
		helper += "\tuint treeId = g_CulledTreeIds[uint(tree_inst_base.x + 0.5f) + tree_inst_id];\n";
		helper += "\tSTreeInstanceDataGPU inst = g_TreeInstances[treeId];\n";
		helper += "\tm_xform = float3x4(inst.m0, inst.m1, inst.m2);\n";
		if (hasXformV)
		{
			helper += "\tfloat3x3 v3 = mul((float3x3)m_V, (float3x3)m_xform);\n";
			helper += "\tfloat3 vt = mul(m_V, float4(m_xform._14_24_34, 1.0f)).xyz;\n";
			helper += "\tm_xform_v = float3x4(float4(v3[0], vt.x), float4(v3[1], vt.y), float4(v3[2], vt.z));\n";
		}
		if (hasCScale)
			helper += "\tc_scale = float4(0.0f, 0.0f, 0.0f, inst.hemiSun.x * tree_inst_base.y);\n";
		if (hasCBias)
			helper += "\tc_bias = float4(0.0f, 0.0f, 0.0f, inst.hemiSun.y * tree_inst_base.y);\n";
		if (hasCSun)
		{
			if (cSunType == "float4")
				helper += "\tc_sun = float4(inst.hemiSun.z * tree_inst_base.y, inst.hemiSun.w * tree_inst_base.y, 0.0f, 0.0f);\n";
			else
				helper += "\tc_sun = float2(inst.hemiSun.z * tree_inst_base.y, inst.hemiSun.w * tree_inst_base.y);\n";
		}
		helper += "}\n";

		edits.push_back({ lastTargetDeclEnd, lastTargetDeclEnd, std::move(helper) });
	}

	// Step 4: Patch EVERY top-level <entryPoint>(...) signature (handles #ifdef USE_AREF ... #else ... #endif)
	//         and inject InitTreeInstance(tree_inst_id); right after its opening '{'
	size_t lastCloseParen = 0;
	u32 patchedSigs = 0;
	{
		int braceDepth = 0;
		const size_t epLen = entryPoint.size();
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
				// Check preceding non-whitespace char is an identifier char (return type)
				size_t prev = i;
				while (prev > 0 && std::isspace(static_cast<unsigned char>(stripped[prev - 1])))
					--prev;
				if (prev == 0 || !IsIdentChar(stripped[prev - 1]))
					continue;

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

				const std::string params = TrimWhitespace(stripped.substr(openParen + 1, closeParen - openParen - 1));
				std::string paramAdd = params.empty()
					? "uint tree_inst_id : SV_InstanceID"
					: ", uint tree_inst_id : SV_InstanceID";
				edits.push_back({ closeParen, closeParen, std::move(paramAdd) });
				lastCloseParen = closeParen;
				++patchedSigs;
				i = closeParen;
			}
		}
	}

	if (patchedSigs == 0 || lastCloseParen == 0)
		return false;

	// Find the opening '{' of entryPoint's body after lastCloseParen (skipping #else/#endif/whitespace)
	size_t bodyOpenBrace = std::string::npos;
	{
		size_t k = lastCloseParen + 1;
		while (k < n)
		{
			if (std::isspace(static_cast<unsigned char>(stripped[k])))
			{
				++k;
				continue;
			}
			if (stripped[k] == '#')
			{
				while (k < n && stripped[k] != '\n')
					++k;
				continue;
			}
			if (stripped[k] == '{')
			{
				bodyOpenBrace = k;
				break;
			}
			// Allow optional return semantic like `: SV_Position` before '{'
			if (stripped[k] == ':')
			{
				++k;
				while (k < n && (std::isspace(static_cast<unsigned char>(stripped[k])) || IsIdentChar(stripped[k])))
					++k;
				continue;
			}
			return false;
		}
	}
	if (bodyOpenBrace == std::string::npos)
		return false;

	edits.push_back({ bodyOpenBrace + 1, bodyOpenBrace + 1, "\n\tInitTreeInstance(tree_inst_id);\n" });

	// Sort edits in descending order of offset (stable so same-point edits stay ordered) and apply
	std::stable_sort(edits.begin(), edits.end(), [](const STextEdit& a, const STextEdit& b)
	{
		if (a.start != b.start) return a.start > b.start;
		return a.end > b.end;
	});

	outRewritten = expanded;
	for (const auto& e : edits)
		outRewritten.replace(e.start, e.end - e.start, e.replacement);

	outHasXformV = hasXformV;
	return true;
}

bool CGpuTreeCuller::VerifySignatureParity(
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

	// 1. Exact Output Signature parity (every PS input interpolator & SV_Position must match 1:1)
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

	// 2. Exact Input Signature parity (excluding the injected SV_InstanceID)
	std::vector<D3D12_SIGNATURE_PARAMETER_DESC> origIn, newIn;
	for (UINT i = 0; i < od.InputParameters; ++i)
	{
		D3D12_SIGNATURE_PARAMETER_DESC p{};
		if (FAILED(origRefl->GetInputParameterDesc(i, &p)))
			return false;
		if (p.SystemValueType != D3D_NAME_INSTANCE_ID)
			origIn.push_back(p);
	}
	for (UINT i = 0; i < nd.InputParameters; ++i)
	{
		D3D12_SIGNATURE_PARAMETER_DESC p{};
		if (FAILED(newRefl->GetInputParameterDesc(i, &p)))
			return false;
		if (p.SystemValueType != D3D_NAME_INSTANCE_ID)
			newIn.push_back(p);
	}
	if (origIn.size() != newIn.size())
		return false;
	for (size_t i = 0; i < origIn.size(); ++i)
	{
		const auto& a = origIn[i];
		const auto& b = newIn[i];
		if (!a.SemanticName || !b.SemanticName || _stricmp(a.SemanticName, b.SemanticName) != 0)
			return false;
		if (a.SemanticIndex != b.SemanticIndex ||
			a.Register != b.Register ||
			a.ComponentType != b.ComponentType ||
			a.Mask != b.Mask)
			return false;
	}

	return true;
}

SVS* CGpuTreeCuller::GetOrCreateInstancedVS(SVS* origVs)
{
	if (!origVs || !origVs->vs || !origVs->vs->IsValid() || !origVs->cName.size())
		return nullptr;

	SRecordedVsSource rec;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		if (auto it = m_instVsCache.find(origVs); it != m_instVsCache.end())
			return it->second.instVs._get();

		auto srcIt = m_vsSources.find(origVs);
		if (srcIt == m_vsSources.end())
		{
			SInstVsEntry miss{};
			miss.attempted = true;
			m_instVsCache.emplace(origVs, std::move(miss));
			++m_vsFallbackCount;
			return nullptr;
		}
		rec = srcIt->second;
	}

	auto recordFallback = [&](const char* reason) -> SVS*
	{
		Msg("~ [DX12 GpuTrees] Fallback to legacy draws for VS '%s': %s", rec.name.c_str(), reason);
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		SInstVsEntry miss{};
		miss.attempted = true;
		m_instVsCache[origVs] = std::move(miss);
		++m_vsFallbackCount;
		return nullptr;
	};

	if (!IsEligibleTreeVsName(rec.name.c_str()))
		return recordFallback("ineligible VS name");

	// Reject if original VS already binds VS SRV slot t12 or t13
	for (const auto& tex : origVs->vs->GetTextures())
	{
		const uint32_t endSlot = tex.bindPoint + std::max(tex.bindCount, 1u);
		if ((tex.bindPoint <= 12u && endSlot > 12u) || (tex.bindPoint <= 13u && endSlot > 13u))
			return recordFallback("VS SRV slot t12/t13 conflict");
	}

	std::string rewritten;
	bool hasXformV = false;
	if (!RewriteTreeVsSource(rec.source, rec.entryPoint, rewritten, hasXformV))
		return recordFallback("source rewrite unsupported (custom mod syntax)");

	// Reconstruct exact macro defines from original compilation
	std::vector<D3D_SHADER_MACRO> macros;
	macros.reserve(rec.defines.size() + 1);
	for (const auto& kv : rec.defines)
		macros.push_back({ kv.first.c_str(), kv.second.c_str() });
	macros.push_back({ nullptr, nullptr });

	const std::string instName = "__gpu_tree_inst__" + rec.name;
	const DWORD compileFlags = D3DCOMPILE_PACK_MATRIX_ROW_MAJOR | D3DCOMPILE_OPTIMIZATION_LEVEL3;

	std::vector<u8> bytecode;
	if (ps_r4_shader_cache && !r__shader_debug)
	{
		ID3DBlob* errBlob = nullptr;
		const HRESULT hrCache = CDX11ShaderCache::Instance().CompileOrLoadFromSource(
			instName.c_str(),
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
		CTreeVsIncluder includer;
		Microsoft::WRL::ComPtr<ID3DBlob> codeBlob, errBlob;
		HRESULT hr = D3DCompile(
			rewritten.data(), rewritten.size(), instName.c_str(),
			macros.data(), &includer, rec.entryPoint.c_str(), "vs_5_0",
			compileFlags, 0, &codeBlob, &errBlob);
		if (FAILED(hr) || !codeBlob)
		{
			Microsoft::WRL::ComPtr<ID3DBlob> compatCode, compatErr;
			hr = D3DCompile(
				rewritten.data(), rewritten.size(), instName.c_str(),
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

	// Post-compile DXBC Output + Input signature parity verification
	if (!VerifySignatureParity(origVs->vs->GetData(), origVs->vs->GetSize(), bytecode.data(), bytecode.size()))
		return recordFallback("DXBC input/output signature parity mismatch");

	auto* mod = new xrDX12::CDx12ShaderModule();
	if (!mod->LoadFromBytecode(bytecode.data(), bytecode.size(), xrDX12::EShaderStage::Vertex,
			xrDX12::EShaderFormat::FXC_DXBC_SM50, instName.c_str()))
	{
		mod->Release();
		return recordFallback("shader module creation failed");
	}

	// Verify t12/t13 are bound cleanly and no other VS SRV slots collided
	bool hasT12 = false;
	bool hasT13 = false;
	for (const auto& tex : mod->GetTextures())
	{
		if (tex.bindPoint == 12u) hasT12 = true;
		if (tex.bindPoint == 13u) hasT13 = true;
	}
	if (!hasT12 || !hasT13 || mod->GetRequiredSrvSlots() > xrDX12::CDx12Backend::kMaxStageSrvs)
	{
		mod->Release();
		return recordFallback("instanced SRV slot t12/t13 reflection mismatch");
	}

	Microsoft::WRL::ComPtr<ID3D12ShaderReflection> refl;
	if (FAILED(D3DReflect(bytecode.data(), bytecode.size(), IID_PPV_ARGS(&refl))) || !refl)
	{
		mod->Release();
		return recordFallback("D3DReflect failed");
	}

	// Build unregistered SVS owned by CGpuTreeCuller
	ref_vs instVs;
	SVS* sh = xr_new<SVS>();
	sh->set_name(instName.c_str());
	sh->vs = mod;
	sh->constants.parse(refl.Get(), RC_dest_vertex);
	sh->bus_uv_first = origVs->bus_uv_first;

	Microsoft::WRL::ComPtr<ID3DBlob> sigBlob;
	if (SUCCEEDED(D3DGetInputSignatureBlob(bytecode.data(), bytecode.size(), &sigBlob)) && sigBlob && DEV)
		sh->signature = DEV->_CreateInputSignature(sigBlob.Get());
	instVs = sh;

	if (!sh->constants.get("tree_inst_base"))
		return recordFallback("tree_inst_base constant optimized out");

	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		SInstVsEntry entry{};
		entry.attempted = true;
		entry.hasXformV = hasXformV;
		entry.instVs = instVs;
		m_instVsCache[origVs] = std::move(entry);
		++m_vsCompiledCount;
	}

	Msg("* [DX12 GpuTrees] Auto-instanced VS '%s' (hasXformV=%d, SRVs=%u, CBVs=%u)",
		rec.name.c_str(), int(hasXformV), mod->GetRequiredSrvSlots(), mod->GetRequiredCbvSlots());
	return instVs._get();
}

R_constant_table* CGpuTreeCuller::GetOrCreateInstancedCTable(
	R_constant_table* origCs,
	SVS* instVs,
	R_constant** outBaseConst)
{
	if (outBaseConst) *outBaseConst = nullptr;
	if (!origCs || !instVs)
		return nullptr;

	const std::pair<const void*, const void*> key{ origCs, instVs };
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		if (auto it = m_instCTableCache.find(key); it != m_instCTableCache.end())
		{
			if (outBaseConst) *outBaseConst = it->second.cTreeInstBase;
			return it->second.ctable._get();
		}
	}

	// Check if this instVs requires m_V (i.e. hasXformV)
	bool needsMV = false;
	{
		std::lock_guard<std::mutex> lock(m_cacheMutex);
		for (const auto& kv : m_instVsCache)
		{
			if (kv.second.instVs._get() == instVs)
			{
				needsMV = kv.second.hasXformV;
				break;
			}
		}
	}

	// Build a merged unregistered R_constant_table:
	//   - All non-VS CBs and non-VS constant loads/handlers from origCs
	//   - All VS CBs and VS constant loads from instVs->constants, inheriting handlers from origCs
	ref_ctable ct;
	R_constant_table* rawCt = xr_new<R_constant_table>();
	ct = rawCt;

	rawCt->dt_instance_size = origCs->dt_instance_size;
	for (const auto& cbRec : origCs->m_CBTable)
	{
		if ((cbRec.first & CB_BufferTypeMask) != CB_BufferVertexShader)
			rawCt->m_CBTable.push_back(cbRec);
	}
	for (const auto& cbRec : instVs->constants.m_CBTable)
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
			// Skip VS textures/samplers that will come from instVs->constants
			if (src->type == RC_dx10texture &&
				src->samp.index >= CTexture::rstVertex && src->samp.index < CTexture::rstGeometry)
				continue;
			if (instVs->constants.get(src->name.c_str()) != nullptr)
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

	// Merge VS constants & resources from instVs->constants
	for (const auto& src : instVs->constants.table)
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

	R_constant* cBase = rawCt->get("tree_inst_base");
	bool ok = (cBase != nullptr);
	if (ok && needsMV)
	{
		R_constant* cMV = rawCt->get("m_V");
		if (!cMV || !cMV->handler)
			ok = false;
	}

	std::lock_guard<std::mutex> lock(m_cacheMutex);
	SInstCTableEntry entry{};
	entry.attempted = true;
	if (ok)
	{
		entry.ctable = ct;
		entry.cTreeInstBase = cBase;
	}
	m_instCTableCache[key] = entry;
	if (outBaseConst) *outBaseConst = entry.cTreeInstBase;
	return entry.ctable._get();
}

bool CGpuTreeCuller::EnsureShaders()
{
	if (m_shadersReady)
		return true;
	if (m_shadersAttempted)
		return false;
	m_shadersAttempted = true;

	m_csClearArgs = xrDX12::NativePass::CompileShader(
		"native_tree_cull.cs", xrDX12::EShaderStage::Compute, nullptr, 0, "CSClearArgs");
	m_csCullTrees = xrDX12::NativePass::CompileShader(
		"native_tree_cull.cs", xrDX12::EShaderStage::Compute, nullptr, 0, "CSCullTrees");

	if (!m_csClearArgs || !m_csCullTrees)
	{
		m_csClearArgs.reset();
		m_csCullTrees.reset();
		return false;
	}

	m_shadersReady = true;
	Msg("* [DX12 GpuTrees] Native DX12 Compute Frustum + Hi-Z + LOD Indirect Tree Culler initialized.");
	return true;
}

bool CGpuTreeCuller::EnsureDynamicBuffers(u32 visCount, u32 culledCap, u32 slotCount, u32 batchCount)
{
	if (visCount > m_visCap || !m_visTreesBuf.IsValid())
	{
		m_visCap = 0;
		const u32 newCap = std::max(visCount, 2048u);
		if (!m_visTreesBuf.CreateStructured("R5_TreeVisEntries", newCap, sizeof(STreeVisEntryGPU), false))
			return false;
		m_visCap = newCap;
	}

	if (culledCap > m_culledCap || !m_culledTreeIdsBuf.IsValid())
	{
		m_culledCap = 0;
		const u32 newCap = std::max(culledCap, 4096u);
		if (!m_culledTreeIdsBuf.CreateStructured("R5_TreeCulledIds", newCap, sizeof(u32), true))
			return false;
		m_culledCap = newCap;
	}

	if (slotCount > m_slotCap || !m_slotInitBuf.IsValid() || !m_indirectArgsBuf.IsValid())
	{
		m_slotCap = 0;
		const u32 newCap = std::max(slotCount, 256u);
		if (!m_slotInitBuf.CreateStructured("R5_TreeSlotInit", newCap, sizeof(STreeBatchSlotInitGPU), false))
			return false;
		if (!m_indirectArgsBuf.CreateRaw("R5_TreeIndirectArgs", newCap * 20u, true))
			return false;
		m_slotCap = newCap;
	}

	if (batchCount > m_batchCap || !m_batchMetaBuf.IsValid())
	{
		m_batchCap = 0;
		const u32 newCap = std::max(batchCount, 128u);
		if (!m_batchMetaBuf.CreateStructured("R5_TreeBatchMeta", newCap, sizeof(STreeBatchMetaGPU), false))
			return false;
		m_batchCap = newCap;
	}

	return true;
}

void CGpuTreeCuller::ExtractFrustumPlanes(const Fmatrix& vp, Fvector4 outPlanes[6])
{
	outPlanes[0].set(vp._14 + vp._11, vp._24 + vp._21, vp._34 + vp._31, vp._44 + vp._41);
	outPlanes[1].set(vp._14 - vp._11, vp._24 - vp._21, vp._34 - vp._31, vp._44 - vp._41);
	outPlanes[2].set(vp._14 + vp._12, vp._24 + vp._22, vp._34 + vp._32, vp._44 + vp._42);
	outPlanes[3].set(vp._14 - vp._12, vp._24 - vp._22, vp._34 - vp._32, vp._44 - vp._42);
	outPlanes[4].set(vp._13,          vp._23,          vp._33,          vp._43);
	outPlanes[5].set(vp._14 - vp._13, vp._24 - vp._23, vp._34 - vp._33, vp._44 - vp._43);

	for (int i = 0; i < 6; ++i)
	{
		const float len = _sqrt(outPlanes[i].x * outPlanes[i].x + outPlanes[i].y * outPlanes[i].y + outPlanes[i].z * outPlanes[i].z);
		if (len > 1e-6f)
		{
			const float inv = 1.0f / len;
			outPlanes[i].x *= inv;
			outPlanes[i].y *= inv;
			outPlanes[i].z *= inv;
			outPlanes[i].w *= inv;
		}
	}
}

bool CGpuTreeCuller::PrepareAndDispatchPass(
	xr_array<R_dsgraph::RenderQueue, SHADER_PASSES_MAX>& passQueues,
	u8 treeFilter,
	bool /*isSmap*/,
	bool isOrtho,
	bool isSvp,
	const Fmatrix& viewProj,
	const Fvector& camPos,
	float svpSsaScale,
	float svpSsaCull,
	const xrDX12::NativePass::SSrvBind& prevHiZBind,
	const Fmatrix& prevView,
	const Fmatrix& prevProj,
	const Fmatrix& prevViewProj,
	u32 hizWidth,
	u32 hizHeight,
	u32 hizMipCount,
	bool enableHiZ)
{
	EndPass();

	if (!ps_r5_gpu_trees || !m_levelReady || m_treeCount == 0 || treeFilter == 1)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || !cmd)
		return false;

	if (!EnsureShaders())
		return false;

	PROF_EVENT("CGpuTreeCuller::PrepareAndDispatchPass", PROF_CAT(Rendering));

	m_cpuVisTrees.clear();
	m_cpuSlotInit.clear();
	m_cpuBatchMeta.clear();

	u32 runningCulledOffset = 0;
	const bool applySvpSsaScale = (isSvp && svpSsaScale < 0.999f);

	for (u32 iPass = 0; iPass < SHADER_PASSES_MAX; ++iPass)
	{
		auto& queue = passQueues[iPass];
		m_activeQueues[iPass] = &queue;
		m_preparedBatches[iPass].clear();
		m_batchCursor[iPass] = 0;

		if (queue.size() < 2)
			continue;

		// Ensure queue is sorted by sortKey before grouping equal-state tree runs
		if (!queue.sorted)
		{
			if (queue.size() < 4096)
				std::sort(queue.begin(), queue.end());
			else
				xr_parallel_sort(queue.begin(), queue.end());
			queue.sorted = true;
		}

		size_t runStart = 0;
		while (runStart < queue.size())
		{
			const auto& k0 = queue[runStart].sortKey;
			size_t runEnd = runStart + 1;
			while (runEnd < queue.size() && queue[runEnd].sortKey == k0)
				++runEnd;

			if (runEnd - runStart >= 2)
			{
				// Quick scan: does this equal-sortKey run contain >= 2 eligible trees?
				u32 eligibleTrees = 0;
				for (size_t i = runStart; i < runEnd; ++i)
				{
					const auto& p = queue[i];
					if (p.item.fov == 0.f && !p.pHS && !p.pDS && p.item.pVisual &&
						(p.item.pVisual->Type == MT_TREE_ST || p.item.pVisual->Type == MT_TREE_PM) &&
						static_cast<const FTreeVisual*>(p.item.pVisual)->m_gpuTreeId != u32(-1))
					{
						++eligibleTrees;
						if (eligibleTrees >= 2)
							break;
					}
				}

				if (eligibleTrees >= 2)
				{
					// Sort within equal-sortKey run by exact state pointers + tree archetype ID
					std::sort(queue.begin() + runStart, queue.begin() + runEnd, ComparePacketStateAndTreeArch);

					size_t subStart = runStart;
					while (subStart < runEnd)
					{
						const auto& p0 = queue[subStart];
						if (p0.item.fov != 0.f || p0.pHS != nullptr || p0.pDS != nullptr || !p0.item.pVisual ||
							(p0.item.pVisual->Type != MT_TREE_ST && p0.item.pVisual->Type != MT_TREE_PM))
						{
							++subStart;
							continue;
						}
						const auto* tv0 = static_cast<const FTreeVisual*>(p0.item.pVisual);
						if (tv0->m_gpuTreeId == u32(-1) || tv0->m_gpuTreeArchId >= m_archetypeCount)
						{
							++subStart;
							continue;
						}
						const u32 archId = tv0->m_gpuTreeArchId;

						size_t subEnd = subStart + 1;
						while (subEnd < runEnd)
						{
							const auto& pn = queue[subEnd];
							if (!PacketsHaveSameState(p0, pn))
								break;
							if (pn.item.fov != 0.f || !pn.item.pVisual ||
								(pn.item.pVisual->Type != MT_TREE_ST && pn.item.pVisual->Type != MT_TREE_PM))
								break;
							const auto* tvN = static_cast<const FTreeVisual*>(pn.item.pVisual);
							if (tvN->m_gpuTreeId == u32(-1) || tvN->m_gpuTreeArchId != archId)
								break;
							++subEnd;
						}

						if (subEnd - subStart >= 2 && p0.pVS && p0.pCS)
						{
							SVS* instVs = GetOrCreateInstancedVS(p0.pVS);
							R_constant* cBase = nullptr;
							R_constant_table* instCs = instVs ? GetOrCreateInstancedCTable(p0.pCS, instVs, &cBase) : nullptr;
							if (instVs && instCs && cBase)
							{
								const u32 visStartIdx = static_cast<u32>(m_cpuVisTrees.size());
								const u32 batchIdx = static_cast<u32>(m_cpuBatchMeta.size());
								u32 totalVerts = 0;

								for (size_t k = subStart; k < subEnd; ++k)
								{
									const auto& item = queue[k].item;
									if (isSvp)
									{
										if (CDSGraphManager::svp_cull_reject(item.pVisual, item.pMatrix))
											continue;
										if (svpSsaCull > 0.f && !item.pMatrix && item.ssa < svpSsaCull)
											continue;
									}
									const auto* tv = static_cast<const FTreeVisual*>(item.pVisual);
									STreeVisEntryGPU ve{};
									ve.treeId = tv->m_gpuTreeId;
									ve.batchIdx = batchIdx;
									ve.ssa = applySvpSsaScale ? (item.ssa * svpSsaScale) : item.ssa;
									ve.pad = 0;
									m_cpuVisTrees.push_back(ve);
									totalVerts += tv->vCount;
								}

								const u32 visCount = static_cast<u32>(m_cpuVisTrees.size()) - visStartIdx;
								if (visCount >= 2u)
								{
									const STreeArchetype& arch = m_archetypes[archId];
									const u32 slotBase = static_cast<u32>(m_cpuSlotInit.size());

									STreeBatchMetaGPU bm{};
									bm.slotBase = slotBase;
									bm.lodCount = arch.lodCount;
									bm.pad0 = 0;
									bm.pad1 = 0;

									SPreparedBatch pb{};
									pb.startPkt = static_cast<u32>(subStart);
									pb.endPkt = static_cast<u32>(subEnd);
									pb.slotBase = slotBase;
									pb.lodCount = arch.lodCount;
									pb.visCount = visCount;
									pb.totalVerts = totalVerts;
									pb.instVs = instVs;
									pb.instCs = instCs;
									pb.cTreeInstBase = cBase;
									pb.geom = arch.geom;

									for (u32 l = 0; l < arch.lodCount; ++l)
									{
										STreeBatchSlotInitGPU si{};
										si.indexCount = arch.slices[l].indexCount;
										si.startIndex = arch.slices[l].startIndex;
										si.baseVertex = arch.slices[l].baseVertex;
										si.pad = 0;
										m_cpuSlotInit.push_back(si);

										bm.dstBase[l] = runningCulledOffset;
										pb.dstBase[l] = runningCulledOffset;
										runningCulledOffset += visCount;
									}
									for (u32 l = arch.lodCount; l < kMaxLodBuckets; ++l)
										bm.dstBase[l] = 0u;

									m_cpuBatchMeta.push_back(bm);
									m_preparedBatches[iPass].push_back(pb);
								}
								else
								{
									// Fewer than 2 surviving trees after SVP reject: roll back and let legacy draw them
									m_cpuVisTrees.resize(visStartIdx);
								}
							}
						}

						subStart = subEnd;
					}
				}
			}

			runStart = runEnd;
		}
	}

	if (m_cpuVisTrees.empty() || m_cpuSlotInit.empty() || m_cpuBatchMeta.empty())
	{
		EndPass();
		return false;
	}

	const u32 visCount = static_cast<u32>(m_cpuVisTrees.size());
	const u32 slotCount = static_cast<u32>(m_cpuSlotInit.size());
	const u32 batchCount = static_cast<u32>(m_cpuBatchMeta.size());

	if (!EnsureDynamicBuffers(visCount, runningCulledOffset, slotCount, batchCount))
	{
		EndPass();
		return false;
	}

	PIX_EVENT(GPU_TREE_CULL);

	const uint32_t frameSlot = dev.GetFrameIndex();
	if (!m_visTreesBuf.UploadData(cmd, frameSlot, m_cpuVisTrees.data(), uint64_t(visCount) * sizeof(STreeVisEntryGPU)) ||
		!m_slotInitBuf.UploadData(cmd, frameSlot, m_cpuSlotInit.data(), uint64_t(slotCount) * sizeof(STreeBatchSlotInitGPU)) ||
		!m_batchMetaBuf.UploadData(cmd, frameSlot, m_cpuBatchMeta.data(), uint64_t(batchCount) * sizeof(STreeBatchMetaGPU)))
	{
		EndPass();
		return false;
	}

	STreeCullCB cb{};
	cb.mViewProj = viewProj;
	cb.mPrevView = prevView;
	cb.mPrevViewProj = prevViewProj;
	ExtractFrustumPlanes(viewProj, cb.vFrustumPlanes);
	cb.vCameraPos.set(camPos.x, camPos.y, camPos.z, 0.0f);
	const bool useHiZ = (!isOrtho && !isSvp && enableHiZ && ps_r5_gpu_trees_hiz != 0 &&
		prevHiZBind.srv.IsValid() && hizWidth > 0 && hizHeight > 0 && hizMipCount > 0);
	cb.vHiZParams.set(float(hizWidth), float(hizHeight), float(hizMipCount > 0 ? (hizMipCount - 1u) : 0u), useHiZ ? 1.0f : 0.0f);
	cb.vPrevProjScale.set(_abs(prevProj._11), _abs(prevProj._22), prevProj._31, prevProj._32);
	cb.vLodParams.set(r_ssaGLOD_start, r_ssaGLOD_end, 0.08f, 0.35f);
	cb.vCounts[0] = visCount;
	cb.vCounts[1] = slotCount;
	cb.vCounts[2] = isOrtho ? 1u : 0u;
	cb.vCounts[3] = batchCount;

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
	{
		EndPass();
		return false;
	}

	const xrDX12::NativePass::SSrvBind srvs[5] = {
		xrDX12::NativePass::SSrvBind::FromBuffer(m_cullMetaBuf),
		xrDX12::NativePass::SSrvBind::FromBuffer(m_visTreesBuf),
		xrDX12::NativePass::SSrvBind::FromBuffer(m_slotInitBuf),
		xrDX12::NativePass::SSrvBind::FromBuffer(m_batchMetaBuf),
		useHiZ ? prevHiZBind : xrDX12::NativePass::SSrvBind::Null()
	};
	const xrDX12::NativePass::SUavBind uavs[2] = {
		xrDX12::NativePass::SUavBind::FromBuffer(m_culledTreeIdsBuf),
		xrDX12::NativePass::SUavBind::FromBuffer(m_indirectArgsBuf)
	};

	// Pass 1: Clear indirect arguments for all (batch, lodBucket) slots
	xrDX12::NativePass::DispatchCS(
		m_csClearArgs.get(), cbSlice, {},
		srvs, 5, uavs, 2, nullptr, 0,
		(slotCount + 63u) / 64u, 1u, 1u);

	// Pass 2: Parallel frustum + optional Hi-Z cull + LOD bucket compaction
	xrDX12::NativePass::DispatchCS(
		m_csCullTrees.get(), cbSlice, {},
		srvs, 5, uavs, 2, nullptr, 0,
		(visCount + 63u) / 64u, 1u, 1u);

	// Transition outputs for graphics VS (t12/t13) and ExecuteIndirect
	m_instanceBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	m_culledTreeIdsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	m_indirectArgsBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
	dev.FlushBarriers(cmd);

	xrDX12::NativePass::ResetRCacheAfterNativePass();
	m_passActive = true;
	return true;
}

void CGpuTreeCuller::EmitBatch(const SPreparedBatch& batch, bool isSmap)
{
	if (!m_passActive || !batch.instVs || !batch.instCs || !batch.cTreeInstBase || !batch.geom)
		return;

	RCache.set_VS(batch.instVs);
	RCache.set_Constants(batch.instCs);
	RImplementation.apply_lmaterial();
	FTreeVisual::SetupViewportWindAndBenders(isSmap);
	RCache.set_Geometry(batch.geom);

	auto& be = xrDX12::CDx12Backend::Instance();
	be.SetVsSRV(12, m_instanceBuf.GetSrv(), nullptr);
	be.SetVsSRV(13, m_culledTreeIdsBuf.GetSrv(), nullptr);

	const float sbcScale = ps_r__Tree_SBC * 1.3333f;
	ID3D12Resource* argsRes = m_indirectArgsBuf.GetResource();
	for (u32 lod = 0; lod < batch.lodCount; ++lod)
	{
		RCache.set_c(batch.cTreeInstBase, float(batch.dstBase[lod]), sbcScale, 0.0f, 0.0f);
		RCache.RenderInstancedIndirect(D3DPT_TRIANGLELIST, argsRes, (batch.slotBase + lod) * 20u);
	}

	// Clear VS SRVs t12/t13 so subsequent non-instanced draws never inherit tree buffers
	be.SetVsSRV(12, {}, nullptr);
	be.SetVsSRV(13, {}, nullptr);

	RCache.stat.r.s_flora.add(batch.totalVerts);
	++m_indirectBatchesSubmitted;
	m_indirectDrawsMerged += batch.visCount;
}

#endif // USE_DX12
