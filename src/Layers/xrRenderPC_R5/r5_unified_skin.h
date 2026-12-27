#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRender/r__dsgraph_types.h"
#include "../xrRender/Shader.h"

#include <wrl/client.h>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class CKinematics;
class CSkeletonX;
class dxRender_Visual;
struct SVS;
class R_constant_table;

// ============================================================================
// xrRenderPC_R5 — Unified Compute Skinning Manager (CUnifiedSkinManager)
// ============================================================================
// Skins each visible skeleton mesh ONCE per frame on the GPU into tightly
// packed split streams shared by BOTH Raster IA and DXR 1.1 BLAS:
//   - Stream 0: SkinnedPos     (12 B/vert, float3) -> Raster POSITION0 + DXR BLAS VB
//   - Stream 1: SkinnedAttrs   (24 B/vert)         -> Raster TEXCOORD0..3 (UV + Oct N/T/B)
//   - Stream 2: SkinnedPosPrev (12 B/vert, float3) -> Raster POSITION1 (exact 1-frame MV)
//   - Optional DxrVertexGPU mirror (32 B/vert) into CDxrManagerDX12::m_dxrVertsBuf
//     in the exact same compute dispatch when DXR dynamic TLAS is active.
//
// Features:
//   - Full 16-bit bone indices supporting 1..256 bones (GPU-skins >77-bone
//     RM_SKINNING_SOFT meshes as well as RM_SKINNING_1B..4B).
//   - Automated mod-safe source-level passthrough VS rewriter with D3DReflect
//     1:1 output-signature parity verification and silent legacy fallback.
//   - 512 active mesh slots (independent of DXR's 128-BLAS limit).

struct alignas(16) SSkinnedSrcVertexGPU
{
	Fvector  pos;       // 0..11
	Fvector2 uv;        // 12..19
	u32      packedN;   // 20..23 (Oct SNORM16x2)
	u32      packedT;   // 24..27 (Oct SNORM16x2)
	u32      packedB;   // 28..31 (Oct SNORM16x2)
	u32      boneIdx01; // 32..35 (lo16 = b0, hi16 = b1)
	u32      boneIdx23; // 36..39 (lo16 = b2, hi16 = b3)
	u32      weights;   // 40..43 (4 x UNORM8, last = 255 - sum)
	u32      matId;     // 44..47
};
static_assert(sizeof(SSkinnedSrcVertexGPU) == 48, "SSkinnedSrcVertexGPU must be 48 bytes");

struct SSkinnedAttrsGPU
{
	Fvector2 uv;      // 0..7
	u32      packedN; // 8..11
	u32      packedT; // 12..15
	u32      packedB; // 16..19
	u32      matId;   // 20..23
};
static_assert(sizeof(SSkinnedAttrsGPU) == 24, "SSkinnedAttrsGPU must be 24 bytes");

class CUnifiedSkinManager
{
public:
	static constexpr u32 kMaxUnifiedSkins = 512u;
	static constexpr u32 kMaxPoolVerts    = 1048576u; // 1M verts (~96 MB total across all 4 buffers, allocated lazily)
	static constexpr u32 kMaxUploadPerFrm = 200000u;
	static constexpr u32 kInvalidU32      = 0xFFFFFFFFu;

	static CUnifiedSkinManager& Instance();

	// Lifecycle
	void UnloadLevel();
	void OnDeviceResetBegin();
	void Destroy();
	void OnDeleteSkeleton(const CKinematics* skeleton);

	// Shader compile capture & lifetime hooks (called from r5_shaders.cpp / R5_OnDeleteVS / R5_OnDeleteCTable)
	void RecordModelVsSource(
		const SVS* vs,
		const char* name,
		const char* sourceCode,
		size_t sourceLen,
		const char* entryPoint,
		const D3D_SHADER_MACRO* defines);
	void OnDeleteVS(const SVS* vs);
	void OnDeleteCTable(const R_constant_table* ct);

	// Automated mod-safe passthrough VS + merged constant table (returns nullptr on fallback)
	SVS* GetOrCreatePassthroughVS(SVS* origVs);
	R_constant_table* GetOrCreatePassthroughCTable(R_constant_table* origCs, SVS* passVs);

	// Per-frame collection & single compute skinning dispatch (call at start of RenderSubmit before renderGBuffer)
	void BeginFrameCollect(u32 frameIndex);
	void CollectDynamicQueue(const R_dsgraph::RenderQueue& queue);
	void CollectDynamicSorted(const R_dsgraph::mapDSGraphItems<float, true>& sorted);
	void DispatchCollectedSkins();

	// Hot draw path (called from r__dsgraph_render.cpp and SkeletonX.cpp)
	bool IsFrameActive() const { return m_frameActive && m_poolReady; }
	bool HasActiveSlotForMesh(const CSkeletonX* mesh) const;
	void SetCurrentDrawArmed(bool armed) { m_currentDrawArmed = armed; }
	bool IsCurrentDrawArmed() const { return m_currentDrawArmed; }
	bool DrawMesh(const CSkeletonX* mesh, ID3DIndexBuffer* ib, u32 vCount, u32 iOffset, u32 pCount, bool isHighBoneSoft);

	// DXR 1.1 BLAS interop (shares SkinnedPos 12B/vert directly & mirrors DxrVertexGPU in one dispatch)
	u64  GetPoolEpoch() const { return m_poolEpoch; }
	const xrDX12::CDx12NativeBuffer& GetSkinnedPosBuffer() const { return m_skinnedPosBuf; }
	const xrDX12::CDx12NativeBuffer& GetSkinnedAttrsBuffer() const { return m_skinnedAttrsBuf; }
	xrDX12::CDx12NativeBuffer& GetSkinnedPosBufferMut() { return m_skinnedPosBuf; }
	xrDX12::CDx12NativeBuffer& GetSkinnedPosPrevBufferMut() { return m_skinnedPosPrevBuf; }
	xrDX12::CDx12NativeBuffer& GetSkinnedAttrsBufferMut() { return m_skinnedAttrsBuf; }
	ID3D12PipelineState* GetPackToDxrPso();
	bool LookupActiveMeshForDxr(
		const CKinematics* skeleton,
		const CSkeletonX* mesh,
		u32& outFirstVert,
		u32& outVertCount,
		u64& outSlotGen,
		bool& outMirroredThisFrame);
	bool LookupActiveMeshForCloth(
		const CKinematics* skeleton,
		const CSkeletonX* mesh,
		u32& outFirstVert,
		u32& outVertCount,
		u32& outDxrVertBase,
		bool& outHasDxrMirror);
	void RegisterDxrMirror(const CKinematics* skeleton, const CSkeletonX* mesh, u32 dxrVertBase, u32 dxrMatId);
	void ClearDxrMirrorForSkeleton(const CKinematics* skeleton);
	void ClearAllDxrMirrors();

	void GetTelemetry(
		bool& outReady,
		u32& outActiveSlots,
		u32& outDispatchesFrame,
		u32& outSkippedFrame,
		u32& outDrawsFrame,
		u32& outVsCompiled,
		u32& outVsFallbacks,
		u32& outHighBoneDraws) const;

	// Helper: pack unit vector to octahedral SNORM16x2 (matches DxrPackOctNormal / UnpackUnifiedOctNormal)
	static u32 PackOctNormal(const Fvector& n);

private:
	CUnifiedSkinManager() = default;
	~CUnifiedSkinManager() { Destroy(); }

	struct SUnifiedSkinMeshSlot
	{
		const CKinematics*          skeleton = nullptr;
		const CSkeletonX*           mesh = nullptr;
		const void*                 srcDataPtr = nullptr;
		D3D12MA::VirtualAllocation  vertAlloc{};
		u64                         firstVert = 0;
		u64                         slotGen = 0;
		u32                         vertCount = 0;
		u32                         boneCount = 0;
		u32                         lastUsedFrame = 0;
		u64                         lastUsedFence = 0;
		u32                         activeFrame = u32(-1);
		u32                         lastSkinnedGen = 0;
		bool                        everSkinned = false;
		bool                        lastSkinnedPrevConverged = false;
		bool                        clothPatched = false;

		// Optional DXR hit-surface mirror (written in the same CSUnifiedSkin dispatch)
		u32                         dxrVertBase = kInvalidU32;
		u32                         dxrMatId = 0;
		u32                         dxrMirroredFrame = u32(-1);
		u32                         dxrMirroredGen = 0;
		bool                        dxrMirrorDirty = false;
	};

	struct SUnifiedSkeletonHistory
	{
		const CKinematics*          skeleton = nullptr;
		u32                         boneCount = 0;
		u32                         lastFrame = 0;
		u32                         lastPoseGen = 0;
		std::vector<float>          tempPose;
		std::vector<float>          prevPose;
		bool                        prevEqualsCurr = true;
		D3D12_GPU_VIRTUAL_ADDRESS   currCbAddr = 0;
		D3D12_GPU_VIRTUAL_ADDRESS   prevCbAddr = 0;
		u32                         cbFrame = u32(-1);
	};

	struct SCollectedMesh
	{
		CKinematics*                skeleton = nullptr;
		CSkeletonX*                 mesh = nullptr;
		const void*                 srcDataPtr = nullptr;
		u32                         vertCount = 0;
		u32                         boneCount = 0;
	};

	struct SSkinUploadCopy
	{
		u64                         dstOffset = 0;
		xrDX12::SUploadSlice        src{};
	};

	struct SDeferredVertFree
	{
		D3D12MA::VirtualAllocation  alloc{};
		u64                         retireFence = 0;
	};

	struct SPoseSnapshot
	{
		CKinematics*                skeleton = nullptr;
		u32                         boneCount = 0;
		u32                         curGen = 0;
		u32                         boneGap = 1;
		std::vector<float>          pose;
	};

	struct SRecordedModelVsSource
	{
		std::string name;
		std::string source;
		std::string entryPoint;
		std::vector<std::pair<std::string, std::string>> defines;
	};

	struct SPassthroughVsEntry
	{
		bool   attempted = false;
		ref_vs passVs;
	};

	struct SPassthroughCTableEntry
	{
		bool       attempted = false;
		ref_ctable ctable;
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
	bool EnsurePoolResources();
	bool EnsureInputDeclaration();
	void ReleasePoolResources();
	void DrainDeferredVertFreesLocked(u64 safeFence);
	void ReleaseSlotLocked(u32 slotIdx, bool forceImmediate);
	u32  AcquireMeshSlotLocked(
		const SCollectedMesh& cm,
		u32 frameIndex,
		u64 safeFence,
		u64 curFrameFence,
		u32& uploadedVerts,
		std::vector<SSkinUploadCopy>& copies);
	SUnifiedSkeletonHistory* UpdateSkeletonHistoryLocked(
		const SPoseSnapshot& snap,
		u32 frameIndex);
	static bool CaptureSkeletonPoseSnapshot(CKinematics* K, u32 frameIndex, SPoseSnapshot& outSnap);
	void CollectVisualLocked(dxRender_Visual* visual, bool isHud);

	// Mod-safe model VS rewriter helpers
	bool DetectVModelHasPrev();
	static bool IsEligibleModelVsName(const char* name);
	static bool RewriteModelVsSource(
		const std::string& rawSource,
		const std::string& entryPoint,
		int skinMode,
		bool vModelHasPrev,
		std::string& outRewritten);
	static bool VerifyPassthroughSignatureParity(
		const void* origBytecode,
		size_t origSize,
		const void* newBytecode,
		size_t newSize);

	bool m_shadersAttempted = false;
	bool m_shadersReady = false;
	bool m_poolReady = false;
	bool m_frameActive = false;
	bool m_currentDrawArmed = false;
	bool m_vModelPrevChecked = false;
	bool m_vModelHasPrev = false;

	u32 m_activeFrameId = u32(-1);
	u64 m_poolEpoch = 1;
	u64 m_nextSlotGen = 1;

	// Telemetry
	u32 m_activeSlotsCount = 0;
	u32 m_lastFrameDispatches = 0;
	u32 m_lastFrameSkipped = 0;
	u32 m_curFrameDraws = 0;
	u32 m_lastFrameDraws = 0;
	u32 m_curFrameHighBoneDraws = 0;
	u32 m_lastFrameHighBoneDraws = 0;
	u32 m_vsCompiledCount = 0;
	u32 m_vsFallbackCount = 0;

	// Compute shaders & PSOs (SM 6.6 Bindless RootSig B)
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csUnifiedSkin;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csPackToDxr;
	ID3D12PipelineState* m_psoUnifiedSkin = nullptr;
	ID3D12PipelineState* m_psoPackToDxr = nullptr;

	// Unregistered 3-stream IA declaration for passthrough VS draws
	ref_declaration m_unifiedDecl;

	// Lazy-allocated GPU vertex pools
	Microsoft::WRL::ComPtr<D3D12MA::VirtualBlock> m_vertBlock;
	xrDX12::CDx12NativeBuffer m_srcVertsBuf;       // 48 B/vert (rest pose + 16-bit bone indices)
	xrDX12::CDx12NativeBuffer m_skinnedPosBuf;     // 12 B/vert (Stream 0 + DXR BLAS VB)
	xrDX12::CDx12NativeBuffer m_skinnedPosPrevBuf; // 12 B/vert (Stream 2 prev pose)
	xrDX12::CDx12NativeBuffer m_skinnedAttrsBuf;   // 24 B/vert (Stream 1 UV + Oct N/T/B)

	// Slots & per-frame staging (protected by leaf lock m_stateMutex against ~CKinematics())
	mutable std::mutex m_stateMutex;
	std::vector<SUnifiedSkinMeshSlot> m_slots;
	std::unordered_map<const CSkeletonX*, u32> m_meshToSlot;
	std::unordered_map<const CKinematics*, SUnifiedSkeletonHistory> m_skelHistory;
	std::vector<SCollectedMesh> m_frameCollected;
	std::unordered_map<const CSkeletonX*, u32> m_frameSeenMesh;
	std::vector<SDeferredVertFree> m_deferredVertFrees;

	// Shader source & passthrough variant caches
	std::mutex m_cacheMutex;
	std::unordered_map<const SVS*, SRecordedModelVsSource> m_vsSources;
	std::unordered_map<const SVS*, SPassthroughVsEntry>    m_passVsCache;
	std::unordered_map<std::pair<const void*, const void*>, SPassthroughCTableEntry, PairPtrHash> m_passCTableCache;
};

#endif // USE_DX12
