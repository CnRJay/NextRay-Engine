#pragma once

#include "../xrEngine/IGame_Persistent.h"

class CDestroyablePhysicsObject;
class CPhysicsShell;
struct SHit;

extern BOOL g_mesh_fracture;

// ============================================================================
// Opt-In Manifold-Validated Planar Mesh Fracture Manager (OpenFracture-style)
// ============================================================================
// - Strictly opt-in via `g_mesh_fracture` (default 0: 0.00 ms CPU/GPU, 0 VRAM).
// - Enforces pre-cut spatial welding (eps = 1e-6 * bbox_diag), strict closed
//   2-manifold edge incidence-2 + opposite-winding validation, positive enclosed
//   volume check, general-position planar cutting, degree-2 cut-loop validation,
//   2D hole-bridging + ear-clipping cap triangulation, and transactional abort
//   back to vanilla `[destroyed]` spawn on any open/double-sided/non-manifold OGF.
// - Hard budgets: recursion depth <= 2, <= 8 shards/object, <= 64 world shards
//   with FIFO oldest-shard eviction and smooth shrink-out lifetime.

class CMeshFractureManager
{
public:
	static constexpr u32 kMaxWorldShards      = IGame_Persistent::kMaxFractureShards;
	static constexpr u32 kMaxWorldVertices    = IGame_Persistent::kMaxFractureVertices;
	static constexpr u32 kMaxShardsPerObject  = 8u;
	static constexpr u32 kMaxRecursionDepth   = 2u;

	static CMeshFractureManager& Instance();

	// Attempts transactional planar fracture of a destroyable physics object.
	// MUST be called ONLY AFTER callback(GameObject::eDeath) has already fired.
	// Returns true ONLY if >= 2 manifold-valid closed shards were created and
	// activated as ODE rigid bodies. On any failure, mutates ZERO object/world
	// state and returns false so vanilla CPHDestroyable::Destroy() runs cleanly.
	bool TryFractureDestroyable(CDestroyablePhysicsObject* obj, const SHit& fatalHit);

	void Update(float dt);
	void Clear();

	u32 ActiveShardCount() const { return m_activeCount; }

private:
	struct SActiveShard
	{
		bool                          active       = false;
		u64                           spawnSeq     = 0;
		float                         ageSec       = 0.0f;
		float                         maxLifeSec   = 20.0f;
		float                         metallic     = 0.05f;
		float                         roughness    = 0.76f;
		CPhysicsShell*                shell        = nullptr;
		Fmatrix                       curXform     = Fidentity;
		Fmatrix                       prevXform    = Fidentity;
		xr_vector<SFractureVertexGPU> verts;
	};

	CMeshFractureManager() = default;
	~CMeshFractureManager() { Clear(); }

	CMeshFractureManager(const CMeshFractureManager&) = delete;
	CMeshFractureManager& operator=(const CMeshFractureManager&) = delete;

	u32  AllocateOrEvictSlot();
	void DestroySlotPhysics(SActiveShard& slot);
	void DrainPendingDestroyShells();
	void PublishMeshAndShards();
	void PublishShardsOnly();

	SActiveShard                  m_pool[kMaxWorldShards]{};
	u32                           m_activeCount = 0u;
	u64                           m_nextSeq     = 1u;
	bool                          m_meshDirty   = false;
	xr_vector<CPhysicsShell*>     m_pendingDestroyShells;
	SFractureShardGPU             m_publishShardsScratch[kMaxWorldShards]{};
	xr_vector<SFractureVertexGPU> m_publishVertsScratch;
};
