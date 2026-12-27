#pragma once

#include "alife_space.h"

class CAI_Stalker;
class CCustomMonster;
class CEntityAlive;
class CObject;
struct SHit;

// Strictly opt-in witness stealth cvar (default 0: 0.00 ms overhead, 100% vanilla AI).
extern BOOL g_witness_stealth;

// ============================================================================
// Opt-In Safe-Zone & Quest-Safe Witness Stealth Manager (leonida-style)
// ============================================================================
// - Strictly opt-in via `g_witness_stealth` (0..1, default 0). Every hook
//   short-circuits immediately on `if (!g_witness_stealth) return;`.
// - Layered over CDangerManager::add(CDangerObject) so CDangerManager::is_useful()
//   and xr_danger Lua suppression are NEVER bypassed.
// - Event radii: 18 m (quiet/close hit/stealth kill), 45 m (loud gunshot /
//   unsuppressed lethal assault / explosion), 14 m (corpse discovery).
// - Enforces a strict 3.0 m vertical floor filter on BOTH witness recruitment
//   and expanding search-ring (4 -> 22 m) CLevelGraph point queries.
// - Tracks up to 4 active hot crime scenes with true LRU eviction (oldest
//   lastRefreshedTime) and witness occupancy resampling on expiry/eviction/clear.
// - Strictly skips dead/destroyed/wounded/invulnerable/story NPCs, NPCs failing
//   memory().enemy().useful(suspect) / m_useful_callback (combat_ignore_cond),
//   and NPCs assigned to safe-zone smart terrains (built-in defaults + optional
//   configs/witness_safe_zones.ltx reloaded per level).

class CWitnessStealthManager
{
public:
	enum class ECrimeEventType : u8
	{
		QuietAttack     = 0, // 18.0 m radius
		LoudGunshot     = 1, // 45.0 m radius
		CorpseDiscovery = 2, // 14.0 m radius
	};

	static constexpr u32   kMaxCrimeScenes         = 4u;
	static constexpr u32   kMaxWitnessesPerScene   = 6u;
	static constexpr float kRadiusQuietAttack      = 18.0f;
	static constexpr float kRadiusLoudGunshot      = 45.0f;
	static constexpr float kRadiusCorpseDiscovery  = 14.0f;
	static constexpr float kCloseWitnessAttributionRadius = 10.0f;
	static constexpr float kMaxVerticalDiff        = 3.0f;
	static constexpr float kSearchRingMinRadius    = 4.0f;
	static constexpr float kSearchRingMaxRadius    = 22.0f;
	static constexpr float kSceneCoalesceRadius    = 12.0f;
	static constexpr u32   kSceneLifetimeMs        = 35000u;
	static constexpr u32   kSearchExpandDurationMs = 24000u;
	static constexpr u32   kBroadcastCooldownMs    = 1500u;
	static constexpr u32   kSearchTickIntervalMs   = 1000u;
	static constexpr u32   kCorpseReportCooldownMs = 15000u;
	static constexpr u32   kMaxPendingEvents       = 64u;
	static constexpr u32   kMaxCorpseCooldowns     = 16u;

	static CWitnessStealthManager& Instance();

	// Thread-safe event ingestion seams (store IDs only; drained on main thread in Update()).
	void OnSoundEvent(CObject* who, int soundType, const Fvector& position, float range, float volume);
	void OnEntityHit(const CAI_Stalker* victim, const SHit& hit);
	void OnEntityKilled(const CAI_Stalker* victim, CObject* who);
	void OnCorpseDiscovered(const CCustomMonster* discoverer, const CEntityAlive* corpse);

	// Main-thread frame tick (called from CLevel::OnFrame after Device.secondary_tasks.wait()).
	void Update();

	// Clears all crime scenes, witness bindings, pending events, and marks safe-zone config for reload.
	void Clear();

	u32 ActiveSceneCount() const;

private:
	struct SPendingEvent
	{
		ECrimeEventType   type         = ECrimeEventType::QuietAttack;
		Fvector           position     = Fvector().set(0.f, 0.f, 0.f);
		float             radius       = kRadiusQuietAttack;
		ALife::_OBJECT_ID suspectId    = ALife::INVALID_OBJECT_ID;
		ALife::_OBJECT_ID victimId     = ALife::INVALID_OBJECT_ID;
		ALife::_OBJECT_ID discovererId = ALife::INVALID_OBJECT_ID;
		u32               timeMs       = 0u;
		bool              isOriginOnly = false;
	};

	struct SWitnessBinding
	{
		ALife::_OBJECT_ID npcId          = ALife::INVALID_OBJECT_ID;
		Fvector           searchPoint    = Fvector().set(0.f, 0.f, 0.f);
		float             sectorAngleRad = 0.0f;
		u32               lastDispatchMs = 0u;
	};

	struct SCrimeScene
	{
		bool              active              = false;
		u64               sceneSeq            = 0ull;
		ECrimeEventType   type                = ECrimeEventType::QuietAttack;
		Fvector           origin              = Fvector().set(0.f, 0.f, 0.f);
		float             eventRadius         = kRadiusQuietAttack;
		float             currentSearchRadius = kSearchRingMinRadius;
		ALife::_OBJECT_ID suspectId           = ALife::INVALID_OBJECT_ID;
		ALife::_OBJECT_ID victimId            = ALife::INVALID_OBJECT_ID;
		bool              isOriginOnly        = false;
		u32               createdTimeMs       = 0u;
		u32               lastRefreshedTime   = 0u;
		u32               lastBroadcastTime   = 0u;
		u32               lastRingUpdateTime  = 0u;
		u32               witnessCount        = 0u;
		SWitnessBinding   witnesses[kMaxWitnessesPerScene]{};
	};

	struct SCorpseCooldown
	{
		ALife::_OBJECT_ID corpseId       = ALife::INVALID_OBJECT_ID;
		u32               lastReportedMs = 0u;
	};

	CWitnessStealthManager() = default;
	~CWitnessStealthManager() { Clear(); }

	CWitnessStealthManager(const CWitnessStealthManager&) = delete;
	CWitnessStealthManager& operator=(const CWitnessStealthManager&) = delete;

	void EnqueueEvent(const SPendingEvent& ev);
	void ProcessEvent(const SPendingEvent& ev, u32 nowMs);

	u32  FindCoalesceScene(const Fvector& pos) const;
	u32  AllocateOrEvictSceneSlot(u32 nowMs, bool& outEvicted);
	void ClearSceneSlot(u32 slotIdx);
	void RebuildWitnessOccupancy();
	void ResampleWitnessOccupancy(u32 nowMs);

	void RecruitWitnessesForScene(u32 slotIdx, u32 nowMs, ALife::_OBJECT_ID excludeNpcId);
	void UpdateSceneSearchRing(u32 slotIdx, u32 nowMs);

	bool SampleSearchRingPoint(const Fvector& origin, float radius, float baseAngleRad, Fvector& outPoint) const;
	bool DispatchWitnessDanger(CAI_Stalker* npc, const SCrimeScene& scene, const Fvector& searchPoint,
	                           const CEntityAlive* suspect, const CEntityAlive* victim, u32 nowMs);

	bool IsEligibleWitness(CAI_Stalker* npc, const CEntityAlive* suspect, const CEntityAlive* victim,
	                       ECrimeEventType eventType, bool isOriginOnly) const;
	bool IsNpcInSafeZone(const CAI_Stalker* npc) const;
	bool MatchesSafeZoneName(LPCSTR name) const;
	void EnsureSafeZonesLoaded();

	static const CEntityAlive* ResolveEntityAlive(ALife::_OBJECT_ID id);
	static CAI_Stalker*        ResolveStalker(ALife::_OBJECT_ID id);
	static u8                  EventSeverity(ECrimeEventType type);

	xrCriticalSection                              m_eventLock;
	xr_vector<SPendingEvent>                       m_pendingEvents;
	xr_vector<SPendingEvent>                       m_drainScratch;

	SCrimeScene                                    m_scenes[kMaxCrimeScenes]{};
	u64                                            m_nextSceneSeq       = 1ull;
	xr_unordered_flat_map<ALife::_OBJECT_ID, u32>  m_witnessToScene;

	SCorpseCooldown                                m_corpseCooldowns[kMaxCorpseCooldowns]{};
	u32                                            m_corpseCooldownCursor = 0u;

	xr_vector<xr_string>                           m_safeZoneNames;
	bool                                           m_safeZonesLoaded    = false;
	bool                                           m_wasEnabled         = false;
	bool                                           m_isBroadcasting     = false;

	xr_vector<ISpatialShared>                      m_spatialScratch;
};
