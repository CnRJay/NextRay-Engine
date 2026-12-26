#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRender/r__dsgraph_types.h"
#include "../xrRender/Shader.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class dxRender_Visual;
struct SVS;
struct SGeometry;
class R_constant_table;
struct R_constant;

// ============================================================================
// xrRenderPC_R5 — DX12 GPU-Driven Instanced Trees (FTreeVisual)
// ============================================================================
// Deduplicates level FTreeVisual_ST / FTreeVisual_PM meshes into archetypes,
// uploads persistent 64-byte per-tree instance records + 32-byte cull metadata,
// automatically rewrites active VFS mod tree vertex shaders (deffer_tree_* /
// shadow_direct_tree*) for SV_InstanceID with DXBC output-signature parity
// verification and silent fallback, and dispatches native_tree_cull.cs +
// D3D12 ExecuteIndirect across G-Buffer (Main/SVP), Sun, Spot, and Rain passes.

struct alignas(16) STreeInstanceDataGPU
{
	Fvector4 m0;      // (xform._11, xform._21, xform._31, xform._41)
	Fvector4 m1;      // (xform._12, xform._22, xform._32, xform._42) -> m1.w == m_xform._24
	Fvector4 m2;      // (xform._13, xform._23, xform._33, xform._43)
	Fvector4 hemiSun; // (c_scale.hemi, c_bias.hemi, c_scale.sun, c_bias.sun)
};
static_assert(sizeof(STreeInstanceDataGPU) == 64, "STreeInstanceDataGPU must be 64 bytes");

struct alignas(16) STreeCullMetaGPU
{
	Fvector4 sphere;      // world-space bounding sphere: xyz = center, w = radius
	u32      archetypeId; // index into CGpuTreeCuller archetypes
	u32      visualFlags; // bit0 = isPM, bits 1..3 = lodCount (1..4)
	float    lodScale;    // vis.sphere.R
	u32      pad;
};
static_assert(sizeof(STreeCullMetaGPU) == 32, "STreeCullMetaGPU must be 32 bytes");

struct alignas(16) STreeSwiSliceGPU
{
	u32 indexCount;
	u32 startIndex;
	u32 baseVertex;
	u32 pad;
};
static_assert(sizeof(STreeSwiSliceGPU) == 16, "STreeSwiSliceGPU must be 16 bytes");

class CGpuTreeCuller
{
public:
	static constexpr u32 kMaxLodBuckets = 4u;

	struct SPreparedBatch
	{
		u32               startPkt = 0;
		u32               endPkt = 0;
		u32               slotBase = 0;
		u32               lodCount = 1;
		u32               visCount = 0;
		u32               dstBase[kMaxLodBuckets]{};
		u32               totalVerts = 0;
		SVS*              instVs = nullptr;
		R_constant_table* instCs = nullptr;
		R_constant*       cTreeInstBase = nullptr;
		SGeometry*        geom = nullptr;
	};

	static CGpuTreeCuller& Instance();

	// Lifecycle
	void BuildFromVisuals(const xr_vector<dxRender_Visual*>& visuals);
	void UnloadLevel();
	void Destroy();

	// Shader compile capture & lifetime hooks (called from r5_shaders.cpp / dx12_resourcemanager_resources.cpp)
	void RecordTreeVsSource(
		const SVS* vs,
		const char* name,
		const char* sourceCode,
		size_t sourceLen,
		const char* entryPoint,
		const D3D_SHADER_MACRO* defines);
	void OnDeleteVS(const SVS* vs);
	void OnDeleteCTable(const R_constant_table* ct);

	// Automated mod-safe source-level instanced VS generator (returns nullptr on fallback)
	SVS* GetOrCreateInstancedVS(SVS* origVs);
	R_constant_table* GetOrCreateInstancedCTable(R_constant_table* origCs, SVS* instVs, R_constant** outBaseConst = nullptr);

	// Per-pass compute cull & indirect draw preparation (call BEFORE phase_scene_begin / phase_smap_direct / phase_smap_spot)
	bool PrepareAndDispatchPass(
		xr_array<R_dsgraph::RenderQueue, SHADER_PASSES_MAX>& passQueues,
		u8 treeFilter,
		bool isSmap,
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
		bool enableHiZ);

	void EndPass();

	bool IsReady() const { return m_levelReady && m_treeCount > 0; }
	bool IsPassActive() const { return m_passActive && m_culledTreeIdsBuf.IsValid() && m_indirectArgsBuf.IsValid(); }
	bool IsPassActiveForQueue(const R_dsgraph::RenderQueue* queue) const;

	// Called inside r__dsgraph_render.cpp when IsPassActiveForQueue(&queue) is true
	const SPreparedBatch* MatchPreparedBatch(u32 iPass, size_t pktIdx);
	void EmitBatch(const SPreparedBatch& batch, bool isSmap);

	void GetTelemetry(
		u32& outArchetypes,
		u32& outInstances,
		u32& outVsCompiled,
		u32& outVsFallbacks,
		u32& outIndirectBatches,
		u32& outDrawsMerged) const
	{
		outArchetypes = m_archetypeCount;
		outInstances = m_treeCount;
		outVsCompiled = m_vsCompiledCount;
		outVsFallbacks = m_vsFallbackCount;
		outIndirectBatches = m_indirectBatchesSubmitted;
		outDrawsMerged = m_indirectDrawsMerged;
	}

private:
	CGpuTreeCuller() = default;
	~CGpuTreeCuller() { Destroy(); }

	struct STreeArchetype
	{
		SGeometry*       geom = nullptr;
		u32              vBase = 0;
		u32              lodCount = 1;
		STreeSwiSliceGPU slices[kMaxLodBuckets]{};
	};

	struct STreeVisEntryGPU
	{
		u32   treeId;
		u32   batchIdx;
		float ssa;
		u32   pad;
	};
	static_assert(sizeof(STreeVisEntryGPU) == 16, "16-byte STreeVisEntryGPU");

	struct STreeBatchSlotInitGPU
	{
		u32 indexCount;
		u32 startIndex;
		u32 baseVertex;
		u32 pad;
	};
	static_assert(sizeof(STreeBatchSlotInitGPU) == 16, "16-byte STreeBatchSlotInitGPU");

	struct STreeBatchMetaGPU
	{
		u32 slotBase;
		u32 lodCount;
		u32 pad0;
		u32 pad1;
		u32 dstBase[4];
	};
	static_assert(sizeof(STreeBatchMetaGPU) == 32, "32-byte STreeBatchMetaGPU");

	struct alignas(16) STreeCullCB
	{
		Fmatrix  mViewProj;
		Fmatrix  mPrevView;
		Fmatrix  mPrevViewProj;
		Fvector4 vFrustumPlanes[6];
		Fvector4 vCameraPos;
		Fvector4 vHiZParams;
		Fvector4 vPrevProjScale;
		Fvector4 vLodParams;
		u32      vCounts[4];
	};

	struct SRecordedVsSource
	{
		std::string name;
		std::string source;
		std::string entryPoint;
		std::vector<std::pair<std::string, std::string>> defines;
	};

	struct SInstVsEntry
	{
		bool   attempted = false;
		bool   hasXformV = false;
		ref_vs instVs;
	};

	struct SInstCTableEntry
	{
		bool        attempted = false;
		ref_ctable  ctable;
		R_constant* cTreeInstBase = nullptr;
	};

	struct PairPtrHash
	{
		size_t operator()(const std::pair<const void*, const void*>& p) const noexcept
		{
			const uint64_t a = reinterpret_cast<uintptr_t>(p.first);
			const uint64_t b = reinterpret_cast<uintptr_t>(p.second);
			uint64_t h = a * 0x9E3779B97F4A7C15ull;
			h ^= b + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
			return static_cast<size_t>(h);
		}
	};

	bool EnsureShaders();
	bool EnsureDynamicBuffers(u32 visCount, u32 culledCap, u32 slotCount, u32 batchCount);
	static void ExtractFrustumPlanes(const Fmatrix& vp, Fvector4 outPlanes[6]);

	// Source-level rewriter helpers
	static bool IsEligibleTreeVsName(const char* name);
	static bool RewriteTreeVsSource(
		const std::string& rawSource,
		const std::string& entryPoint,
		std::string& outRewritten,
		bool& outHasXformV);
	static bool VerifySignatureParity(
		const void* origBytecode,
		size_t origSize,
		const void* newBytecode,
		size_t newSize);

	bool m_shadersAttempted = false;
	bool m_shadersReady = false;
	bool m_levelReady = false;
	bool m_passActive = false;

	u32 m_archetypeCount = 0;
	u32 m_treeCount = 0;
	u32 m_vsCompiledCount = 0;
	u32 m_vsFallbackCount = 0;
	u32 m_indirectBatchesSubmitted = 0;
	u32 m_indirectDrawsMerged = 0;

	u32 m_visCap = 0;
	u32 m_culledCap = 0;
	u32 m_slotCap = 0;
	u32 m_batchCap = 0;

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csClearArgs;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCullTrees;

	// Persistent level GPU buffers
	std::vector<STreeArchetype> m_archetypes;
	xrDX12::CDx12NativeBuffer   m_instanceBuf;
	xrDX12::CDx12NativeBuffer   m_cullMetaBuf;
	xrDX12::CDx12NativeBuffer   m_swiSlicesBuf;

	// Per-pass dynamic GPU buffers
	xrDX12::CDx12NativeBuffer   m_visTreesBuf;
	xrDX12::CDx12NativeBuffer   m_slotInitBuf;
	xrDX12::CDx12NativeBuffer   m_batchMetaBuf;
	xrDX12::CDx12NativeBuffer   m_culledTreeIdsBuf;
	xrDX12::CDx12NativeBuffer   m_indirectArgsBuf;

	// CPU scratch staging per pass
	std::vector<STreeVisEntryGPU>      m_cpuVisTrees;
	std::vector<STreeBatchSlotInitGPU> m_cpuSlotInit;
	std::vector<STreeBatchMetaGPU>     m_cpuBatchMeta;
	const R_dsgraph::RenderQueue*      m_activeQueues[SHADER_PASSES_MAX]{};
	std::vector<SPreparedBatch>        m_preparedBatches[SHADER_PASSES_MAX];
	size_t                             m_batchCursor[SHADER_PASSES_MAX]{};

	// Shader source & instanced variant caches (guarded for thread-safe _CreateVS / _DeleteVS)
	std::mutex m_cacheMutex;
	std::unordered_map<const SVS*, SRecordedVsSource> m_vsSources;
	std::unordered_map<const SVS*, SInstVsEntry>      m_instVsCache;
	std::unordered_map<std::pair<const void*, const void*>, SInstCTableEntry, PairPtrHash> m_instCTableCache;
};

#endif // USE_DX12
