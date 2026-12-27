#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRender/r__dsgraph_types.h"

#include <atomic>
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
class CInifile;

// ============================================================================
// xrRenderPC_R5 — Opt-In Bone-Hull Cloth Simulation (CR5ClothSim)
// ============================================================================
// Strictly opt-in PBD cloth solver constrained by <= 64 existing skeleton bone
// capsules (<= 35 m default distance, <= 16 active actors closest-first, TBB
// parallel_for worker).
//
// Strict Allowlist Only (NEVER auto-detects on HD Models / D.I.C.K.):
//   - Actor skeleton opts in ONLY if its .ogf userdata (CKinematics::LL_UserData())
//     has a [cloth_sim] section, OR its normalized visual path (dbg_name) matches
//     an entry in configs/cloth_sim/*.ltx.
//   - Zero VRAM allocated, zero TBB tasks, zero GPU dispatches when
//     ps_r4_native_graphics == 0 || ps_r5_cloth_sim == 0.
//   - Never mutates CPU CSkeletonX::Vertices1W..4W (PickBone hitboxes & shared
//     visuals stay 100% untouched).
//   - Patches simulated cloth positions, previous-frame positions (exact MVs),
//     and smooth recomputed normals directly into:
//       * CUnifiedSkinManager split streams (SkinnedPos, SkinnedPosPrev, SkinnedAttrs)
//         + optional DXR mirror right after DispatchCollectedSkins(), AND
//       * CDxrManagerDX12::m_dxrVertsBuf right before legacy BLAS refit.

class CR5ClothSim
{
public:
	static constexpr u32   kMaxActorsCap      = 16u;
	static constexpr u32   kMaxBoneColliders  = 64u;
	static constexpr u32   kInvalidU32        = 0xFFFFFFFFu;
	static constexpr u32   kInitialPatchCap   = 32768u;
	static constexpr u32   kMaxPatchCap       = 262144u;
	static constexpr float kTeleportThreshold = 2.5f;

	// Matches ClothPatchVertexGPU in native_cloth_patch.hlsl (32 bytes)
	struct alignas(16) SClothPatchVertexGPU
	{
		Fvector currPos;      // 0..11  model-space simulated position
		u32     vertIdx;      // 12..15 mesh-local vertex index
		Fvector prevPos;      // 16..27 model-space previous-frame simulated position
		u32     packedNormal; // 28..31 Oct SNORM16x2 simulated normal (0xFFFFFFFFu = keep skinned)
	};
	static_assert(sizeof(SClothPatchVertexGPU) == 32, "SClothPatchVertexGPU must be 32 bytes");

	struct SLegacyDxrClothTarget
	{
		const CKinematics* skeleton    = nullptr;
		const CSkeletonX*  mesh        = nullptr;
		u32                dxrVertBase = kInvalidU32;
		u32                vertCount   = 0u;
	};

	static CR5ClothSim& Instance();

	// Lifecycle
	void OnLevelUnload();
	void OnDeviceReset();
	void Destroy();
	void OnDeleteSkeleton(const CKinematics* skeleton);

	// Reloads configs/cloth_sim/*.ltx allowlist profiles (called lazily on first enable / after reset)
	void ReloadAllowlist();

	// Runs collection, TBB PBD simulation for <= 16 closest allowlisted actors within max distance,
	// and (when ps_r5_unified_skin != 0) patches CUnifiedSkinManager split streams + DXR mirror.
	// Must be called on Direct queue right AFTER CUnifiedSkinManager::DispatchCollectedSkins()
	// and BEFORE renderGBuffer / UpdateDynamicTLAS.
	void UpdateAndPatchUnified(
		const R_dsgraph::RenderQueueArray& dynPasses,
		const R_dsgraph::mapDSGraphItems<float, true>& dynSorted,
		const Fvector& camPos,
		u32 frameIndex);

	// Patches legacy (non-unified) DXR skinning buffer right after Step 3 and BEFORE Step 4 BLAS refit.
	// Expects dxrVertsBuf to already be in D3D12_RESOURCE_STATE_UNORDERED_ACCESS and leaves it there.
	void PatchLegacyDxrBuffers(
		ID3D12GraphicsCommandList* cmd,
		xrDX12::CDx12NativeBuffer& dxrVertsBuf,
		const std::vector<SLegacyDxrClothTarget>& targets);

	// True if this skeleton had active cloth simulation on the current frame.
	bool IsSkeletonActiveThisFrame(const CKinematics* skeleton) const;

	void GetTelemetry(
		bool& outEnabled,
		bool& outShaderReady,
		u32& outAllowlistEntries,
		u32& outActiveActors,
		u32& outSimulatedVerts,
		u32& outActiveCapsules,
		u32& outUnifiedPatches,
		u32& outLegacyDxrPatches) const;

private:
	CR5ClothSim() = default;
	~CR5ClothSim() { Destroy(); }

	struct SBonePatternWeight
	{
		std::string pattern; // lowercase, optional trailing '*' wildcard
		float       weight = 1.0f;
	};

	struct SClothProfile
	{
		std::vector<std::string>        visualPatterns; // lowercase normalized paths (only for .ltx allowlist)
		std::vector<SBonePatternWeight> clothBones;
		std::vector<std::string>        colliderBones;  // empty = all non-cloth bones (up to 64)
		std::vector<SBonePatternWeight> capsuleRadiusOverrides;
		std::vector<u16>                allowedChildIndices; // empty = all submeshes with cloth verts
		float stiffness       = 0.85f;
		float bendStiffness   = 0.35f;
		float damping         = 0.06f;
		float gravity         = 9.81f;
		float windScale       = 1.0f;
		float maxTether       = 0.18f;
		float minWeight       = 0.05f;
		float capsuleScale    = 1.0f;
		float capsulePadding  = 0.012f;
		u32   iterations      = 3u;
		u64   profileHash     = 0ull;
	};

	struct SSkinnedVertRef
	{
		Fvector restPos{ 0.f, 0.f, 0.f };
		u16     bones[4]{ 0, 0, 0, 0 };
		float   weights[4]{ 1.f, 0.f, 0.f, 0.f };
		u8      boneCount = 1u;
		float   clothWeight = 0.0f;
	};

	struct SDistConstraint
	{
		u32   a = 0u;
		u32   b = 0u;
		float restLen = 0.0f;
		float stiffness = 0.85f;
	};

	struct SClothTriangle
	{
		u32 p0 = 0u; // particle index (or rigid neighbor index in particles[])
		u32 p1 = 0u;
		u32 p2 = 0u;
	};

	struct SClothMeshTemplate
	{
		const void* srcDataPtr  = nullptr;
		u32         vertCount   = 0u;
		u32         boneCount   = 0u;
		u32         indexCount  = 0u;
		u64         posChecksum = 0ull;
		u64         profileHash = 0ull;
		bool        hasCloth    = false;

		// Welded particles: [0 .. numFreeParticles-1] are dynamic cloth (invMass > 0),
		// [numFreeParticles .. particles.size()-1] are pinned boundary/neighbor anchors (invMass == 0).
		u32                          numFreeParticles = 0u;
		std::vector<SSkinnedVertRef> particles;
		std::vector<float>           invMass;
		std::vector<SDistConstraint> constraints;
		std::vector<SClothTriangle>  clothTriangles;

		// Scatter mapping from mesh vertex indices (only vertices mapped to a dynamic particle) -> particle index
		std::vector<std::pair<u32, u32>> patchVertToParticle; // { meshVertIdx, particleIdx }
	};

	struct SBoneCapsuleTemplate
	{
		u16     boneIdx = 0u;
		Fvector p0Bind{ 0.f, 0.f, 0.f };
		Fvector p1Bind{ 0.f, 0.f, 0.f };
		float   radius = 0.06f;
	};

	struct SBoneCapsuleWorld
	{
		Fvector p0{ 0.f, 0.f, 0.f };
		Fvector p1{ 0.f, 0.f, 0.f };
		float   radius = 0.06f;
	};

	struct SClothMeshState
	{
		const CSkeletonX*                   mesh = nullptr;
		std::shared_ptr<SClothMeshTemplate> tmpl;
		std::vector<Fvector>                currWorld;
		std::vector<Fvector>                prevWorld;
		std::vector<Fvector>                targetModel;
		std::vector<Fvector>                targetWorld;
		std::vector<Fvector>                currModel;
		std::vector<Fvector>                prevModel;
		std::vector<Fvector>                normalAccum;
		std::vector<u32>                    packedNormals;
		bool                                initialized = false;
		u32                                 patchOffset = kInvalidU32; // offset in frame's packed SClothPatchVertexGPU array
		u32                                 patchCount  = 0u;
	};

	struct SClothActorInstance
	{
		const CKinematics*                skeleton = nullptr;
		SClothProfile                     profile;
		std::vector<SBoneCapsuleTemplate> capsuleTemplates; // clamped <= kMaxBoneColliders (64)
		std::vector<SClothMeshState>      meshes;
		Fmatrix                           curWorldXform      = Fidentity;
		Fmatrix                           prevWorldXform     = Fidentity;
		bool                              hasPrevXform       = false;
		bool                              isConsecutiveFrame = false;
		u32                               lastUsedFrame      = 0u;
		u64                               lastUsedFence  = 0ull;
		u32                               activeFrame    = kInvalidU32;
		u32                               poseBoneCount  = 0u;
		std::vector<Fmatrix>              poseTransforms;
	};

	struct SAllowlistCacheEntry
	{
		bool          eligible = false;
		SClothProfile profile;
	};

	struct SRetiredBuffer
	{
		std::unique_ptr<xrDX12::CDx12NativeBuffer> buf;
		u64                                        retireFence = 0ull;
	};

	bool EnsureShaders();
	bool EnsurePatchBufferForSlot(u32 frameSlot, u32 requiredVerts, u64 curFrameFence);
	void DrainRetiredBuffers(u64 safeFence);
	void ReleaseGpuResources();
	void ClearAllInstancesLocked();
	void PruneExpiredMeshTemplatesLocked();

	static std::string NormalizePath(const char* raw);
	static std::string ToLowerTrimmed(const std::string& s);
	static bool MatchWildcard(const std::string& pattern, const std::string& text);
	static bool ParseProfileFromIni(const CInifile& ini, const char* section, bool requireVisuals, SClothProfile& outProfile);

	bool ResolveSkeletonProfileLocked(CKinematics* skeleton, SClothProfile& outProfile);
	void BuildActorCapsuleTemplates(CKinematics* skeleton, const SClothProfile& profile, std::vector<SBoneCapsuleTemplate>& outCapsules);
	std::shared_ptr<SClothMeshTemplate> GetOrBuildMeshTemplate(
		CKinematics* skeleton,
		CSkeletonX* mesh,
		dxRender_Visual* visual,
		const SClothProfile& profile);

	static bool CaptureBoneMatrices(CKinematics* K, std::vector<Fmatrix>& outMats);
	static void SimulateActor(
		SClothActorInstance& actor,
		float dt,
		bool paused,
		const Fvector& worldWindVel,
		float simTime);

	bool UploadFramePatchBuffer(ID3D12GraphicsCommandList* cmd, u32 frameSlot, u64 curFrameFence);

	bool              m_shadersAttempted   = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_allowlistLoaded{ false };
	bool              m_wasActiveLastFrame = false;

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csPatchUnified;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csPatchLegacyDxr;
	ID3D12PipelineState* m_psoPatchUnified   = nullptr;
	ID3D12PipelineState* m_psoPatchLegacyDxr = nullptr;

	// Triple-buffered per-frame-slot GPU patch staging buffers (lazy allocated ONLY when active!)
	std::unique_ptr<xrDX12::CDx12NativeBuffer> m_patchBuf[xrDX12::kMaxFramesInFlight];
	u32                                        m_patchBufCap[xrDX12::kMaxFramesInFlight]{};
	u64                                        m_patchBufLastFence[xrDX12::kMaxFramesInFlight]{};
	std::vector<SRetiredBuffer>                m_retiredBuffers;

	// Frame-packed CPU cloth patch buffer uploaded once per frame (reused by unified + legacy DXR if both run)
	std::vector<SClothPatchVertexGPU> m_framePatchCpu;
	u32                               m_frameUploadedId   = kInvalidU32;
	u32                               m_frameUploadedSlot = 0u;
	bool                              m_framePatchUploaded = false;
	u32                               m_activeFrameId     = kInvalidU32;
	float                             m_simTimeAccum      = 0.0f;

	// Strict allowlist profiles loaded from configs/cloth_sim/*.ltx
	std::vector<SClothProfile> m_allowlistProfiles;

	// Leaf-locked state (NEVER nest UCalc_Mutex or g_rt_bone_arena.lock inside m_stateMutex!)
	mutable std::mutex m_stateMutex;
	std::unordered_map<const CKinematics*, SAllowlistCacheEntry>                 m_allowlistCache;
	std::unordered_map<const CKinematics*, std::shared_ptr<SClothActorInstance>> m_actors;
	std::unordered_map<const void*, std::weak_ptr<SClothMeshTemplate>>           m_meshTemplates;
	std::vector<const CKinematics*>                                              m_activeFrameSkeletons;

	// Telemetry
	std::atomic<u32> m_lastActiveActors{ 0u };
	std::atomic<u32> m_lastSimulatedVerts{ 0u };
	std::atomic<u32> m_lastActiveCapsules{ 0u };
	std::atomic<u32> m_lastUnifiedPatches{ 0u };
	std::atomic<u32> m_lastLegacyDxrPatches{ 0u };
};

#endif // USE_DX12
