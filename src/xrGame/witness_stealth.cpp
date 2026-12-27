#include "pch_script.h"
#include "witness_stealth.h"

#include "Level.h"
#include "ai_space.h"
#include "level_graph.h"
#include "alife_simulator.h"
#include "alife_object_registry.h"
#include "alife_smart_terrain_registry.h"
#include "xrServer_Objects_ALife.h"
#include "xrServer_Objects_ALife_Monsters.h"
#include "ai/stalker/ai_stalker.h"
#include "CustomMonster.h"
#include "entity_alive.h"
#include "memory_manager.h"
#include "visual_memory_manager.h"
#include "danger_manager.h"
#include "danger_object.h"
#include "enemy_manager.h"
#include "ai_object_location.h"
#include "script_game_object.h"
#include "Hit.h"
#include "InventoryOwner.h"
#include "Inventory.h"
#include "Weapon.h"
#include "WeaponKnife.h"
#include "Explosive.h"
#include "ai_sounds.h"
#include "profiler.h"

#include <algorithm>
#include <cctype>
#include <cmath>

// Strictly opt-in OFF by default (0.00 ms overhead, 100% vanilla AI).
BOOL g_witness_stealth = FALSE;

namespace
{
	constexpr const char* kDefaultSafeZones[] = {
		"bar_visitors",
		"zat_stalker_base_smart",
		"esc_smart_terrain_2_12",
		"bar_arena",
	};

	xr_string ToLowerTrimmed(LPCSTR raw)
	{
		xr_string out;
		if (!raw)
			return out;

		while (*raw && std::isspace(static_cast<unsigned char>(*raw)))
			++raw;

		size_t len = xr_strlen(raw);
		while (len > 0 && std::isspace(static_cast<unsigned char>(raw[len - 1])))
			--len;

		out.reserve(len);
		for (size_t i = 0; i < len; ++i)
			out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
		return out;
	}

	bool ParseBoolValue(LPCSTR val)
	{
		if (!val || !val[0])
			return true; // Bare key in [safe_zones] enables it.
		const xr_string lower = ToLowerTrimmed(val);
		if (lower == "false" || lower == "0" || lower == "off" || lower == "no")
			return false;
		return true;
	}

	float HorizontalDistSqr(const Fvector& a, const Fvector& b)
	{
		const float dx = a.x - b.x;
		const float dz = a.z - b.z;
		return dx * dx + dz * dz;
	}

	struct SBroadcastGuard
	{
		bool& flag;
		explicit SBroadcastGuard(bool& f) : flag(f) { flag = true; }
		~SBroadcastGuard() { flag = false; }
	};
}

CWitnessStealthManager& CWitnessStealthManager::Instance()
{
	static CWitnessStealthManager s_instance;
	return s_instance;
}

u8 CWitnessStealthManager::EventSeverity(ECrimeEventType type)
{
	switch (type)
	{
	case ECrimeEventType::CorpseDiscovery: return 1u;
	case ECrimeEventType::QuietAttack:     return 2u;
	case ECrimeEventType::LoudGunshot:     return 3u;
	default:                               return 0u;
	}
}

u32 CWitnessStealthManager::ActiveSceneCount() const
{
	u32 count = 0u;
	for (u32 i = 0u; i < kMaxCrimeScenes; ++i)
	{
		if (m_scenes[i].active)
			++count;
	}
	return count;
}

void CWitnessStealthManager::Clear()
{
	{
		xrCriticalSectionGuard guard(m_eventLock);
		m_pendingEvents.clear();
	}
	m_drainScratch.clear();

	for (u32 i = 0u; i < kMaxCrimeScenes; ++i)
		m_scenes[i] = SCrimeScene{};

	m_witnessToScene.clear();

	for (u32 i = 0u; i < kMaxCorpseCooldowns; ++i)
		m_corpseCooldowns[i] = SCorpseCooldown{};
	m_corpseCooldownCursor = 0u;

	m_safeZoneNames.clear();
	m_safeZonesLoaded = false;
	m_wasEnabled = false;
	m_isBroadcasting = false;
	m_spatialScratch.clear();
}

void CWitnessStealthManager::EnqueueEvent(const SPendingEvent& ev)
{
	if (!g_pGameLevel || !g_pGameLevel->bReady || Device.Paused() || Device.dwPrecacheFrame > 0)
		return;
	if (!_valid(ev.position))
		return;

	xrCriticalSectionGuard guard(m_eventLock);
	if (m_pendingEvents.size() >= kMaxPendingEvents)
	{
		const u8 evSeverity = EventSeverity(ev.type);
		size_t lowestIdx = 0u;
		u8 lowestSeverity = EventSeverity(m_pendingEvents[0].type);
		for (size_t i = 1u; i < m_pendingEvents.size(); ++i)
		{
			const u8 sev = EventSeverity(m_pendingEvents[i].type);
			if (sev < lowestSeverity)
			{
				lowestSeverity = sev;
				lowestIdx = i;
			}
		}
		if (evSeverity <= lowestSeverity)
			return;
		m_pendingEvents[lowestIdx] = ev;
		return;
	}
	m_pendingEvents.push_back(ev);
}

void CWitnessStealthManager::OnSoundEvent(CObject* who, int soundType, const Fvector& position, float range, float volume)
{
	if (!g_witness_stealth)
		return;
	if (!who || who->getDestroy() || !_valid(position) || volume <= 0.05f || range <= 1.0f)
		return;

	const u32 stype = static_cast<u32>(soundType);
	const bool isGunshot = ((stype & SOUND_TYPE_WEAPON_SHOOTING) == SOUND_TYPE_WEAPON_SHOOTING);
	const bool isExplosion = ((stype & SOUND_TYPE_OBJECT_EXPLODING) == SOUND_TYPE_OBJECT_EXPLODING) ||
	                         (smart_cast<CExplosive*>(who) != nullptr);
	if (!isGunshot && !isExplosion)
		return;

	CObject* rootObj = who->H_Root();
	if (rootObj && !rootObj->getDestroy())
		who = rootObj;

	const CEntityAlive* shooter = smart_cast<const CEntityAlive*>(who);
	const bool hasLiveShooter = (shooter && shooter->g_Alive());
	if (!hasLiveShooter && !isExplosion)
		return;

	// Distinguish loud gunfire/explosions (45 m) from suppressed/close shots (<= 18 m).
	// Tiny ranges (< 10 m, e.g., empty clicks / knife swings / shell drops) are skipped here;
	// actual melee/close hits are handled directly by OnEntityHit / OnEntityKilled.
	ECrimeEventType evType = ECrimeEventType::LoudGunshot;
	float evRadius = kRadiusLoudGunshot;
	if (!isExplosion)
	{
		if (range < 10.0f)
			return;
		if (range < 40.0f)
		{
			evType = ECrimeEventType::QuietAttack;
			evRadius = _min(kRadiusQuietAttack, range);
		}
	}

	SPendingEvent ev;
	ev.type         = evType;
	ev.position     = position;
	ev.radius       = evRadius;
	ev.suspectId    = hasLiveShooter ? shooter->ID() : ALife::INVALID_OBJECT_ID;
	ev.victimId     = ALife::INVALID_OBJECT_ID;
	ev.discovererId = ALife::INVALID_OBJECT_ID;
	ev.timeMs       = Device.dwTimeGlobal;
	ev.isOriginOnly = !hasLiveShooter;
	EnqueueEvent(ev);
}

void CWitnessStealthManager::OnEntityHit(const CAI_Stalker* victim, const SHit& hit)
{
	if (!g_witness_stealth)
		return;
	if (!victim || victim->getDestroy() || !victim->g_Alive())
		return;
	if (fis_zero(hit.damage()))
		return;

	const bool isExplosionHit = (hit.hit_type == ALife::eHitTypeExplosion) ||
	                            (hit.initiator() && !hit.initiator()->getDestroy() &&
	                             smart_cast<const CExplosive*>(hit.initiator()) != nullptr);

	const CEntityAlive* suspect = nullptr;
	if (hit.initiator() && !hit.initiator()->getDestroy())
	{
		const CObject* initiator = hit.initiator();
		const CObject* rootObj = initiator->H_Root();
		if (rootObj && !rootObj->getDestroy())
			initiator = rootObj;

		if (initiator->ID() == victim->ID())
		{
			if (!isExplosionHit)
				return;
		}
		else
		{
			const CEntityAlive* cand = smart_cast<const CEntityAlive*>(initiator);
			if (cand && cand->g_Alive())
				suspect = cand;
		}
	}

	if (!suspect && !isExplosionHit)
		return;

	SPendingEvent ev;
	if (isExplosionHit)
	{
		ev.type   = ECrimeEventType::LoudGunshot;
		ev.radius = kRadiusLoudGunshot;
	}
	else
	{
		ev.type   = ECrimeEventType::QuietAttack;
		ev.radius = kRadiusQuietAttack;
	}
	ev.position     = victim->Position();
	ev.suspectId    = suspect ? suspect->ID() : ALife::INVALID_OBJECT_ID;
	ev.victimId     = victim->ID();
	ev.discovererId = ALife::INVALID_OBJECT_ID;
	ev.timeMs       = Device.dwTimeGlobal;
	ev.isOriginOnly = (suspect == nullptr);
	EnqueueEvent(ev);
}

void CWitnessStealthManager::OnEntityKilled(const CAI_Stalker* victim, CObject* who)
{
	if (!g_witness_stealth)
		return;
	if (!victim || victim->getDestroy() || !who || who->getDestroy())
		return;

	bool isExplosion = (smart_cast<CExplosive*>(who) != nullptr);

	CObject* rootObj = who->H_Root();
	if (rootObj && !rootObj->getDestroy())
		who = rootObj;

	if (!isExplosion)
		isExplosion = (smart_cast<CExplosive*>(who) != nullptr);

	const CEntityAlive* killer = nullptr;
	if (who->ID() == victim->ID())
	{
		if (!isExplosion)
			return;
	}
	else
	{
		const CEntityAlive* cand = smart_cast<const CEntityAlive*>(who);
		if (cand && cand->g_Alive())
			killer = cand;
	}

	if (!killer && !isExplosion)
		return;

	// Determine whether the lethal assault was loud (explosion or unsuppressed firearm -> 45 m)
	// or quiet/stealth (knife, suppressed firearm, or non-firearm -> 18 m).
	bool isLoudLethal = isExplosion;
	if (!isLoudLethal && killer)
	{
		if (const CInventoryOwner* io = smart_cast<const CInventoryOwner*>(killer))
		{
			if (CInventoryItem* activeItem = const_cast<CInventoryOwner*>(io)->inventory().ActiveItem())
			{
				if (smart_cast<CWeaponKnife*>(activeItem) != nullptr)
				{
					isLoudLethal = false;
				}
				else if (const CWeapon* wpn = smart_cast<const CWeapon*>(activeItem))
				{
					isLoudLethal = !wpn->IsSilencerAttached();
				}
			}
		}
	}

	SPendingEvent ev;
	ev.type         = isLoudLethal ? ECrimeEventType::LoudGunshot : ECrimeEventType::QuietAttack;
	ev.position     = victim->Position();
	ev.radius       = isLoudLethal ? kRadiusLoudGunshot : kRadiusQuietAttack;
	ev.suspectId    = killer ? killer->ID() : ALife::INVALID_OBJECT_ID;
	ev.victimId     = victim->ID();
	ev.discovererId = ALife::INVALID_OBJECT_ID;
	ev.timeMs       = Device.dwTimeGlobal;
	ev.isOriginOnly = (killer == nullptr);
	EnqueueEvent(ev);
}

void CWitnessStealthManager::OnCorpseDiscovered(const CCustomMonster* discoverer, const CEntityAlive* corpse)
{
	if (!g_witness_stealth)
		return;
	if (m_isBroadcasting)
		return;
	if (!discoverer || discoverer->getDestroy() || !discoverer->g_Alive())
		return;
	if (!corpse || corpse->getDestroy() || corpse->g_Alive())
		return;
	if (corpse->killer_id() == ALife::INVALID_OBJECT_ID)
		return;

	// Only stalker discoveries propagate witness alerts.
	const CAI_Stalker* stalker = smart_cast<const CAI_Stalker*>(discoverer);
	if (!stalker || stalker->wounded() || stalker->invulnerable() || stalker->story_id() != INVALID_STORY_ID)
		return;

	// Same-floor guard on corpse discovery itself.
	if (fabsf(stalker->Position().y - corpse->Position().y) > kMaxVerticalDiff)
		return;

	// Never attribute an unwitnessed killer on corpse discovery; witnesses react strictly to the corpse.
	SPendingEvent ev;
	ev.type         = ECrimeEventType::CorpseDiscovery;
	ev.position     = corpse->Position();
	ev.radius       = kRadiusCorpseDiscovery;
	ev.suspectId    = ALife::INVALID_OBJECT_ID;
	ev.victimId     = corpse->ID();
	ev.discovererId = stalker->ID();
	ev.timeMs       = Device.dwTimeGlobal;
	ev.isOriginOnly = false;
	EnqueueEvent(ev);
}

void CWitnessStealthManager::EnsureSafeZonesLoaded()
{
	if (m_safeZonesLoaded)
		return;

	m_safeZoneNames.clear();
	for (const char* defName : kDefaultSafeZones)
		m_safeZoneNames.push_back(ToLowerTrimmed(defName));

	string_path cfgPath{};
	if (FS.exist(cfgPath, "$game_config$", "witness_safe_zones.ltx"))
	{
		CInifile ini(cfgPath, TRUE, TRUE, FALSE);
		const char* sectionNames[] = { "safe_zones", "witness_safe_zones" };
		for (const char* secName : sectionNames)
		{
			if (!ini.section_exist(secName))
				continue;

			const CInifile::Sect& sect = ini.r_section(secName);
			for (const auto& item : sect.Data)
			{
				const xr_string key = ToLowerTrimmed(item.first.c_str());
				if (key.empty())
					continue;

				const bool enable = ParseBoolValue(item.second.c_str());
				auto it = std::find(m_safeZoneNames.begin(), m_safeZoneNames.end(), key);
				if (enable)
				{
					if (it == m_safeZoneNames.end())
						m_safeZoneNames.push_back(key);
				}
				else if (it != m_safeZoneNames.end())
				{
					m_safeZoneNames.erase(it);
				}
			}
		}
	}

	m_safeZonesLoaded = true;
}

bool CWitnessStealthManager::MatchesSafeZoneName(LPCSTR name) const
{
	if (!name || !name[0])
		return false;
	const xr_string lower = ToLowerTrimmed(name);
	if (lower.empty())
		return false;
	return std::find(m_safeZoneNames.begin(), m_safeZoneNames.end(), lower) != m_safeZoneNames.end();
}

bool CWitnessStealthManager::IsNpcInSafeZone(const CAI_Stalker* npc) const
{
	if (!npc)
		return true;

	const CALifeSimulator* sim = ai().get_alife();
	if (!sim || !sim->initialized())
		return false;

	const CSE_ALifeDynamicObject* seObj = sim->objects().object(npc->ID(), true);
	if (!seObj)
		return false;

	const CSE_ALifeMonsterAbstract* seMonster = smart_cast<const CSE_ALifeMonsterAbstract*>(seObj);
	if (!seMonster)
		return false;

	const ALife::_OBJECT_ID smartId = seMonster->m_smart_terrain_id;
	if (smartId == ALife::INVALID_OBJECT_ID || smartId == 0xffff)
		return false;

	const auto& terrains = sim->smart_terrains().objects();
	const auto it = terrains.find(smartId);
	if (it == terrains.end() || !it->second)
		return false;

	const CSE_ALifeSmartZone* smartZone = it->second;
	if (MatchesSafeZoneName(smartZone->name_replace()))
		return true;
	if (MatchesSafeZoneName(smartZone->name()))
		return true;
	return false;
}

const CEntityAlive* CWitnessStealthManager::ResolveEntityAlive(ALife::_OBJECT_ID id)
{
	if (id == ALife::INVALID_OBJECT_ID || !g_pGameLevel)
		return nullptr;
	CObject* obj = Level().Objects.net_Find(id);
	if (!obj || obj->getDestroy())
		return nullptr;
	return smart_cast<const CEntityAlive*>(obj);
}

CAI_Stalker* CWitnessStealthManager::ResolveStalker(ALife::_OBJECT_ID id)
{
	if (id == ALife::INVALID_OBJECT_ID || !g_pGameLevel)
		return nullptr;
	CObject* obj = Level().Objects.net_Find(id);
	if (!obj || obj->getDestroy())
		return nullptr;
	return smart_cast<CAI_Stalker*>(obj);
}

bool CWitnessStealthManager::IsEligibleWitness(
	CAI_Stalker* npc,
	const CEntityAlive* suspect,
	const CEntityAlive* victim,
	ECrimeEventType eventType,
	bool isOriginOnly) const
{
	if (!npc || npc->getDestroy() || !npc->g_Alive())
		return false;

	if (suspect && npc->ID() == suspect->ID())
		return false;
	if (victim && npc->ID() == victim->ID())
		return false;

	// Never disturb wounded, invulnerable, or story/quest NPCs.
	if (npc->wounded() || npc->critically_wounded())
		return false;
	if (npc->invulnerable())
		return false;
	if (npc->story_id() != INVALID_STORY_ID)
		return false;

	// Never recruit NPCs belonging to hub safe-zone smart terrains.
	if (IsNpcInSafeZone(npc))
		return false;

	// Never interfere with an NPC already in active direct combat (also avoids
	// CDangerManager::add adding the suspect to m_ignored when enemy().selected() != nullptr).
	if (npc->memory().enemy().selected() != nullptr)
		return false;

	const CLevelGraph* lg = ai().get_level_graph();
	if (!lg || !lg->valid_vertex_id(npc->ai_location().level_vertex_id()))
		return false;

	// Corpse discovery never attributes an unwitnessed killer; only non-enemy buddies care about the corpse.
	if (eventType == ECrimeEventType::CorpseDiscovery)
	{
		return (victim && !victim->getDestroy() && !victim->g_Alive() && !npc->is_relation_enemy(victim));
	}

	// Strict enemy / combat_ignore_cond (m_useful_callback) safety gate when a live suspect is known.
	const bool hasLiveSuspect = (suspect && !suspect->getDestroy() && suspect->g_Alive());
	if (hasLiveSuspect)
	{
		if (npc->is_relation_enemy(suspect))
		{
			// Guard against null lua_game_object() before CEnemyManager::useful() invokes m_useful_callback.
			if (npc->memory().enemy().useful_callback())
			{
				if (!npc->lua_game_object() || !suspect->lua_game_object())
					return false;
			}
			// Match ai_stalker_misc.cpp:82 so agent_manager().enemy().useful_enemy() is also respected.
			return npc->useful(&npc->memory().enemy(), suspect);
		}

		// Witness is neutral/friendly toward suspect:
		// Only care if a non-enemy buddy was attacked/killed,
		// AND enforce AI visibility, valid level vertex, and m_useful_callback (combat_ignore_cond / disguise / bribe / companion).
		const bool buddyAffected = (victim && !victim->getDestroy() && !npc->is_relation_enemy(victim));
		if (!buddyAffected)
			return false;

		if (!suspect->SpatialComponent ||
			(suspect->SpatialComponent->spatial.type & STYPE_VISIBLEFORAI) != STYPE_VISIBLEFORAI)
			return false;

		if (!lg->valid_vertex_id(suspect->ai_location().level_vertex_id()))
			return false;

		auto& cb = npc->memory().enemy().useful_callback();
		if (cb)
		{
			CScriptGameObject* npcLua     = npc->lua_game_object();
			CScriptGameObject* suspectLua = suspect->lua_game_object();
			if (!npcLua || !suspectLua)
				return false;
			if (!cb(npcLua, suspectLua))
				return false;
		}
		return true;
	}

	// Origin-only explosion / thrown grenade / barrel blast (suspect == nullptr):
	// All NPC safety gates above passed; DispatchWitnessDanger still enforces dm.is_useful(dangerObj).
	if (!suspect && isOriginOnly)
		return true;

	return false;
}

u32 CWitnessStealthManager::FindCoalesceScene(const Fvector& pos) const
{
	const float maxHorizSqr = kSceneCoalesceRadius * kSceneCoalesceRadius;
	u32 bestIdx = u32(-1);
	float bestDistSqr = flt_max;

	for (u32 i = 0u; i < kMaxCrimeScenes; ++i)
	{
		const SCrimeScene& s = m_scenes[i];
		if (!s.active)
			continue;

		// Strict 3.0 m vertical floor separation prevents multi-floor coalescing.
		if (fabsf(s.origin.y - pos.y) > kMaxVerticalDiff)
			continue;

		const float d2 = HorizontalDistSqr(s.origin, pos);
		if (d2 <= maxHorizSqr && d2 < bestDistSqr)
		{
			bestDistSqr = d2;
			bestIdx = i;
		}
	}

	return bestIdx;
}

u32 CWitnessStealthManager::AllocateOrEvictSceneSlot(u32 nowMs, bool& outEvicted)
{
	outEvicted = false;
	for (u32 i = 0u; i < kMaxCrimeScenes; ++i)
	{
		if (!m_scenes[i].active)
			return i;
	}

	// True LRU eviction: evict the slot with the oldest lastRefreshedTime
	// (fixes upstream slot-0 swap-remove bug).
	u32 lruIdx = 0u;
	for (u32 i = 1u; i < kMaxCrimeScenes; ++i)
	{
		const SCrimeScene& cur  = m_scenes[i];
		const SCrimeScene& best = m_scenes[lruIdx];
		const s32 delta = static_cast<s32>(cur.lastRefreshedTime - best.lastRefreshedTime);
		if (delta < 0 || (delta == 0 && cur.sceneSeq < best.sceneSeq))
			lruIdx = i;
	}

	ClearSceneSlot(lruIdx);
	outEvicted = true;
	return lruIdx;
}

void CWitnessStealthManager::ClearSceneSlot(u32 slotIdx)
{
	if (slotIdx >= kMaxCrimeScenes)
		return;
	m_scenes[slotIdx] = SCrimeScene{};
	RebuildWitnessOccupancy();
}

void CWitnessStealthManager::RebuildWitnessOccupancy()
{
	m_witnessToScene.clear();
	for (u32 i = 0u; i < kMaxCrimeScenes; ++i)
	{
		const SCrimeScene& s = m_scenes[i];
		if (!s.active)
			continue;
		for (u32 w = 0u; w < s.witnessCount && w < kMaxWitnessesPerScene; ++w)
		{
			const ALife::_OBJECT_ID npcId = s.witnesses[w].npcId;
			if (npcId != ALife::INVALID_OBJECT_ID)
				m_witnessToScene[npcId] = i;
		}
	}
}

void CWitnessStealthManager::ResampleWitnessOccupancy(u32 nowMs)
{
	RebuildWitnessOccupancy();

	// After a scene expires/evicts/clears, allow any surviving active scenes with
	// open capacity to recruit newly freed witnesses on the same floor.
	for (u32 i = 0u; i < kMaxCrimeScenes; ++i)
	{
		SCrimeScene& s = m_scenes[i];
		if (!s.active || s.witnessCount >= kMaxWitnessesPerScene)
			continue;
		if (s.lastBroadcastTime != 0u && static_cast<s32>(nowMs - s.lastBroadcastTime) < static_cast<s32>(kBroadcastCooldownMs))
			continue;
		RecruitWitnessesForScene(i, nowMs, ALife::INVALID_OBJECT_ID);
	}
}

bool CWitnessStealthManager::SampleSearchRingPoint(
	const Fvector& origin,
	float radius,
	float baseAngleRad,
	Fvector& outPoint) const
{
	const CLevelGraph* lg = ai().get_level_graph();
	if (!lg)
		return false;

	const float clampedRadius = clampr(radius, kSearchRingMinRadius, kSearchRingMaxRadius);
	static constexpr float kAngleOffsets[] = { 0.0f, 0.45f, -0.45f, 1.05f, -1.05f, PI };

	for (float offset : kAngleOffsets)
	{
		const float angle = baseAngleRad + offset;
		Fvector candidate;
		candidate.x = origin.x + _cos(angle) * clampedRadius;
		candidate.y = origin.y;
		candidate.z = origin.z + _sin(angle) * clampedRadius;

		if (!lg->valid_vertex_position(candidate))
			continue;

		const u32 vid = lg->vertex_id(candidate);
		if (!lg->valid_vertex_id(vid) || !lg->is_accessible(vid))
			continue;

		const Fvector vpos = lg->vertex_position(vid);

		// Strict 3.0 m vertical floor filter on expanding search-ring point queries.
		if (fabsf(vpos.y - origin.y) > kMaxVerticalDiff)
			continue;

		// Reject vertices snapped too far away across geometry gaps.
		const float maxOriginDist = kSearchRingMaxRadius + 3.0f;
		if (HorizontalDistSqr(vpos, origin) > maxOriginDist * maxOriginDist)
			continue;

		outPoint = vpos;
		return true;
	}

	// Fallback: anchor to origin's own same-floor AI vertex if valid.
	if (lg->valid_vertex_position(origin))
	{
		const u32 originVid = lg->vertex_id(origin);
		if (lg->valid_vertex_id(originVid) && lg->is_accessible(originVid))
		{
			const Fvector vpos = lg->vertex_position(originVid);
			if (fabsf(vpos.y - origin.y) <= kMaxVerticalDiff)
			{
				outPoint = vpos;
				return true;
			}
		}
	}

	return false;
}

bool CWitnessStealthManager::DispatchWitnessDanger(
	CAI_Stalker* npc,
	const SCrimeScene& scene,
	const Fvector& searchPoint,
	const CEntityAlive* suspect,
	const CEntityAlive* victim,
	u32 nowMs)
{
	if (!npc || npc->getDestroy() || !npc->g_Alive())
		return false;

	const bool hasLiveSuspect = (suspect && !suspect->getDestroy() && suspect->g_Alive());
	const CEntityAlive* dangerEntity = nullptr;
	CDangerObject::EDangerType dangerType = CDangerObject::eDangerTypeAttackSound;
	CDangerObject::EDangerPerceiveType perceiveType = CDangerObject::eDangerPerceiveTypeSound;

	switch (scene.type)
	{
	case ECrimeEventType::CorpseDiscovery:
		// Always attribute the corpse itself (matching vanilla CDangerManager::add(CVisibleObject));
		// never hand an unwitnessed killer's CEntityAlive* to danger:object().
		if (victim && !victim->getDestroy() && !victim->g_Alive())
		{
			dangerEntity = victim;
			dangerType   = CDangerObject::eDangerTypeFreshEntityCorpse;
			perceiveType = CDangerObject::eDangerPerceiveTypeVisual;
		}
		else
		{
			return false;
		}
		break;

	case ECrimeEventType::QuietAttack:
	{
		// Only attribute suspect if witness directly sees them or is within immediate close range
		// on the same floor; otherwise emit an unattributed attack-sound danger at searchPoint.
		bool directlyWitnessed = false;
		if (hasLiveSuspect)
		{
			const bool seesSuspect = npc->memory().visual().visible_now(suspect);
			const Fvector& npcPos  = npc->Position();
			const Fvector& susPos  = suspect->Position();
			const bool withinCloseRange =
				(fabsf(npcPos.y - susPos.y) <= kMaxVerticalDiff) &&
				(npcPos.distance_to_sqr(susPos) <= (kCloseWitnessAttributionRadius * kCloseWitnessAttributionRadius));
			directlyWitnessed = seesSuspect || withinCloseRange;
		}
		else if (!scene.isOriginOnly)
		{
			return false;
		}

		if (directlyWitnessed)
		{
			dangerEntity = suspect;
			dangerType   = CDangerObject::eDangerTypeEntityAttacked;
			perceiveType = CDangerObject::eDangerPerceiveTypeSound;
		}
		else
		{
			dangerEntity = nullptr;
			dangerType   = CDangerObject::eDangerTypeAttackSound;
			perceiveType = CDangerObject::eDangerPerceiveTypeSound;
		}
		break;
	}

	case ECrimeEventType::LoudGunshot:
	default:
		if (hasLiveSuspect)
		{
			dangerEntity = suspect;
			dangerType   = CDangerObject::eDangerTypeAttackSound;
			perceiveType = CDangerObject::eDangerPerceiveTypeSound;
		}
		else if (scene.isOriginOnly)
		{
			dangerEntity = nullptr;
			dangerType   = CDangerObject::eDangerTypeAttackSound;
			perceiveType = CDangerObject::eDangerPerceiveTypeSound;
		}
		else
		{
			return false;
		}
		break;
	}

	const CDangerObject dangerObj(dangerEntity, searchPoint, nowMs, dangerType, perceiveType);

	// ALWAYS funnel through CDangerManager::is_useful + CDangerManager::add so
	// m_object->useful(this, object) and xr_danger Lua suppression are NEVER bypassed.
	SBroadcastGuard guard(m_isBroadcasting);
	CDangerManager& dm = npc->memory().danger();
	if (!dm.is_useful(dangerObj))
		return false;

	dm.add(dangerObj);
	return true;
}

void CWitnessStealthManager::RecruitWitnessesForScene(u32 slotIdx, u32 nowMs, ALife::_OBJECT_ID excludeNpcId)
{
	if (slotIdx >= kMaxCrimeScenes || !g_SpatialSpace || !g_pGameLevel)
		return;

	SCrimeScene& scene = m_scenes[slotIdx];
	if (!scene.active)
		return;

	const CEntityAlive* suspect = ResolveEntityAlive(scene.suspectId);
	const CEntityAlive* victim  = ResolveEntityAlive(scene.victimId);

	m_spatialScratch.clear();
	g_SpatialSpace->q_sphere(m_spatialScratch, 0, STYPE_REACTTOSOUND, scene.origin, scene.eventRadius);
	if (m_spatialScratch.empty())
		return;

	struct SCandidate
	{
		CAI_Stalker* npc;
		float        distSqr;
	};
	xr_vector<SCandidate> candidates;
	candidates.reserve(_min<size_t>(m_spatialScratch.size(), 32u));

	const float radiusSqr = scene.eventRadius * scene.eventRadius;

	for (const ISpatialShared& sp : m_spatialScratch)
	{
		if (!sp)
			continue;
		CObject* obj = sp->dcast_CObject();
		if (!obj || obj->getDestroy())
			continue;

		CAI_Stalker* npc = smart_cast<CAI_Stalker*>(obj);
		if (!npc)
			continue;
		if (excludeNpcId != ALife::INVALID_OBJECT_ID && npc->ID() == excludeNpcId)
			continue;

		// Strict 3.0 m vertical floor filter on initial witness recruitment.
		const Fvector& npcPos = npc->Position();
		if (fabsf(npcPos.y - scene.origin.y) > kMaxVerticalDiff)
			continue;

		const float distSqr = npcPos.distance_to_sqr(scene.origin);
		if (distSqr > radiusSqr)
			continue;

		// Check occupancy: skip if already assigned to another active crime scene.
		auto occIt = m_witnessToScene.find(npc->ID());
		if (occIt != m_witnessToScene.end())
		{
			if (occIt->second == slotIdx)
				continue; // Already bound to this scene.
			if (occIt->second < kMaxCrimeScenes && m_scenes[occIt->second].active)
				continue; // Occupied by another active scene.
		}

		if (!IsEligibleWitness(npc, suspect, victim, scene.type, scene.isOriginOnly))
			continue;

		candidates.push_back({ npc, distSqr });
	}

	if (candidates.empty())
		return;

	std::sort(candidates.begin(), candidates.end(),
		[](const SCandidate& a, const SCandidate& b) { return a.distSqr < b.distSqr; });

	const float angleBase = static_cast<float>(scene.sceneSeq % 13ull) * (PI_MUL_2 / 13.0f);
	bool dispatchedAny = false;

	for (const SCandidate& cand : candidates)
	{
		if (scene.witnessCount >= kMaxWitnessesPerScene)
			break;

		const u32 wIdx = scene.witnessCount;
		const float sectorAngle = angleBase + (PI_MUL_2 * static_cast<float>(wIdx)) / static_cast<float>(kMaxWitnessesPerScene);

		Fvector searchPoint;
		if (!SampleSearchRingPoint(scene.origin, scene.currentSearchRadius, sectorAngle, searchPoint))
			continue;

		if (!DispatchWitnessDanger(cand.npc, scene, searchPoint, suspect, victim, nowMs))
			continue;

		SWitnessBinding& binding = scene.witnesses[wIdx];
		binding.npcId          = cand.npc->ID();
		binding.searchPoint    = searchPoint;
		binding.sectorAngleRad = sectorAngle;
		binding.lastDispatchMs = nowMs;

		++scene.witnessCount;
		m_witnessToScene[binding.npcId] = slotIdx;
		dispatchedAny = true;
	}

	if (dispatchedAny)
		scene.lastBroadcastTime = nowMs;
}

void CWitnessStealthManager::UpdateSceneSearchRing(u32 slotIdx, u32 nowMs)
{
	if (slotIdx >= kMaxCrimeScenes)
		return;

	SCrimeScene& scene = m_scenes[slotIdx];
	if (!scene.active)
		return;

	// Smoothly expand search ring from 4.0 m -> 22.0 m over kSearchExpandDurationMs (wrap-safe).
	const s32 elapsedMs = static_cast<s32>(nowMs - scene.lastRefreshedTime);
	if (elapsedMs < 0)
	{
		scene.lastRingUpdateTime = nowMs;
		return;
	}

	const float t = clampr(static_cast<float>(elapsedMs) / static_cast<float>(kSearchExpandDurationMs), 0.0f, 1.0f);
	const float targetRadius = kSearchRingMinRadius + (kSearchRingMaxRadius - kSearchRingMinRadius) * t;
	scene.currentSearchRadius = _max(scene.currentSearchRadius, targetRadius);
	scene.lastRingUpdateTime = nowMs;

	// Stop refreshing CDangerManager::add once elapsed exceeds kSearchExpandDurationMs so
	// CDangerManager::time_line() can expire witness alerts naturally.
	const bool allowDangerRefresh = (static_cast<u32>(elapsedMs) <= kSearchExpandDurationMs);

	const CEntityAlive* suspect = ResolveEntityAlive(scene.suspectId);
	const CEntityAlive* victim  = ResolveEntityAlive(scene.victimId);

	bool prunedAny = false;
	u32 writeIdx = 0u;
	const float maxKeepDistSqr = _sqr(scene.eventRadius + kSearchRingMaxRadius);

	for (u32 i = 0u; i < scene.witnessCount && i < kMaxWitnessesPerScene; ++i)
	{
		SWitnessBinding binding = scene.witnesses[i];
		CAI_Stalker* npc = ResolveStalker(binding.npcId);

		// Prune dead, destroyed, off-floor, far, in-combat, or ineligible witnesses.
		if (!npc ||
			fabsf(npc->Position().y - scene.origin.y) > kMaxVerticalDiff ||
			npc->Position().distance_to_sqr(scene.origin) > maxKeepDistSqr ||
			!IsEligibleWitness(npc, suspect, victim, scene.type, scene.isOriginOnly))
		{
			prunedAny = true;
			continue;
		}

		// Skip same-frame double-dispatch (e.g. witness just recruited on a coalesced scene)
		// and stop refreshing danger after kSearchExpandDurationMs.
		if (allowDangerRefresh && binding.lastDispatchMs != nowMs)
		{
			// Sweep witness sector smoothly around the expanding search ring.
			binding.sectorAngleRad += 0.35f;
			if (binding.sectorAngleRad > PI_MUL_2)
				binding.sectorAngleRad -= PI_MUL_2;

			Fvector nextPoint;
			if (SampleSearchRingPoint(scene.origin, scene.currentSearchRadius, binding.sectorAngleRad, nextPoint))
			{
				if (DispatchWitnessDanger(npc, scene, nextPoint, suspect, victim, nowMs))
				{
					binding.searchPoint    = nextPoint;
					binding.lastDispatchMs = nowMs;
				}
			}
		}

		scene.witnesses[writeIdx++] = binding;
	}

	for (u32 i = writeIdx; i < kMaxWitnessesPerScene; ++i)
		scene.witnesses[i] = SWitnessBinding{};
	scene.witnessCount = writeIdx;

	if (prunedAny)
		RebuildWitnessOccupancy();
}

void CWitnessStealthManager::ProcessEvent(const SPendingEvent& ev, u32 nowMs)
{
	// Skip dead/destroyed suspect events before allocating or evicting a crime scene slot.
	if (ev.type != ECrimeEventType::CorpseDiscovery)
	{
		if (ev.suspectId != ALife::INVALID_OBJECT_ID)
		{
			const CEntityAlive* liveSuspect = ResolveEntityAlive(ev.suspectId);
			if (!liveSuspect || !liveSuspect->g_Alive())
				return;
		}
		else if (!ev.isOriginOnly)
		{
			return;
		}
	}

	// Deduplicate repeated corpse discoveries for the same corpse within cooldown.
	if (ev.type == ECrimeEventType::CorpseDiscovery && ev.victimId != ALife::INVALID_OBJECT_ID)
	{
		const CEntityAlive* corpse = ResolveEntityAlive(ev.victimId);
		if (!corpse || corpse->g_Alive())
			return;

		// Verify discoverer is not in a safe zone before propagating corpse discovery.
		if (ev.discovererId != ALife::INVALID_OBJECT_ID)
		{
			const CAI_Stalker* disc = ResolveStalker(ev.discovererId);
			if (!disc || IsNpcInSafeZone(disc))
				return;
		}

		for (u32 i = 0u; i < kMaxCorpseCooldowns; ++i)
		{
			const SCorpseCooldown& cd = m_corpseCooldowns[i];
			const s32 cdElapsed = static_cast<s32>(nowMs - cd.lastReportedMs);
			if (cd.corpseId == ev.victimId &&
				cdElapsed >= 0 &&
				static_cast<u32>(cdElapsed) < kCorpseReportCooldownMs)
			{
				return;
			}
		}

		m_corpseCooldowns[m_corpseCooldownCursor].corpseId       = ev.victimId;
		m_corpseCooldowns[m_corpseCooldownCursor].lastReportedMs = nowMs;
		m_corpseCooldownCursor = (m_corpseCooldownCursor + 1u) % kMaxCorpseCooldowns;
	}

	u32 slotIdx = FindCoalesceScene(ev.position);
	bool isNewScene = false;
	bool evictedOld = false;

	if (slotIdx != u32(-1))
	{
		SCrimeScene& s = m_scenes[slotIdx];
		const bool escalatesOrMatches = (EventSeverity(ev.type) >= EventSeverity(s.type));
		s.lastRefreshedTime = nowMs;
		if (escalatesOrMatches)
		{
			s.type   = ev.type;
			s.origin = ev.position;
			if (ev.suspectId != ALife::INVALID_OBJECT_ID)
			{
				s.suspectId    = ev.suspectId;
				s.isOriginOnly = false;
			}
			else if (ev.isOriginOnly && s.suspectId == ALife::INVALID_OBJECT_ID)
			{
				s.isOriginOnly = true;
			}
			if (ev.victimId != ALife::INVALID_OBJECT_ID)
				s.victimId = ev.victimId;
			// Re-pin expanding search ring toward inner ring on same-or-higher severity activity.
			s.currentSearchRadius = kSearchRingMinRadius;
		}
		else
		{
			// Gently shift horizontal epicenter toward fresh same-floor activity while keeping y anchored.
			s.origin.x += (ev.position.x - s.origin.x) * 0.35f;
			s.origin.z += (ev.position.z - s.origin.z) * 0.35f;
			if (s.suspectId == ALife::INVALID_OBJECT_ID && ev.suspectId != ALife::INVALID_OBJECT_ID)
			{
				s.suspectId    = ev.suspectId;
				s.isOriginOnly = false;
			}
			if (s.victimId == ALife::INVALID_OBJECT_ID && ev.victimId != ALife::INVALID_OBJECT_ID)
				s.victimId = ev.victimId;
		}
		s.eventRadius = _max(s.eventRadius, ev.radius);
	}
	else
	{
		slotIdx = AllocateOrEvictSceneSlot(nowMs, evictedOld);
		SCrimeScene& s = m_scenes[slotIdx];
		s = SCrimeScene{};
		s.active              = true;
		s.sceneSeq            = m_nextSceneSeq++;
		s.type                = ev.type;
		s.origin              = ev.position;
		s.eventRadius         = ev.radius;
		s.currentSearchRadius = kSearchRingMinRadius;
		s.suspectId           = ev.suspectId;
		s.victimId            = ev.victimId;
		s.isOriginOnly        = ev.isOriginOnly;
		s.createdTimeMs       = nowMs;
		s.lastRefreshedTime   = nowMs;
		s.lastBroadcastTime   = 0u;
		s.lastRingUpdateTime  = nowMs;
		isNewScene            = true;
	}

	SCrimeScene& scene = m_scenes[slotIdx];
	const bool canBroadcast = isNewScene ||
		scene.lastBroadcastTime == 0u ||
		static_cast<s32>(nowMs - scene.lastBroadcastTime) >= static_cast<s32>(kBroadcastCooldownMs);

	if (canBroadcast)
	{
		RecruitWitnessesForScene(slotIdx, nowMs, ev.discovererId);
		// Also re-notify existing witnesses on coalesced hot crime scene with updated origin.
		if (!isNewScene && scene.witnessCount > 0u)
			UpdateSceneSearchRing(slotIdx, nowMs);
		scene.lastBroadcastTime = nowMs;
	}

	if (evictedOld)
		ResampleWitnessOccupancy(nowMs);
}

void CWitnessStealthManager::Update()
{
	if (!g_witness_stealth)
	{
		if (m_wasEnabled)
			Clear();
		return;
	}

	PROF_EVENT("CWitnessStealthManager::Update", PROF_CAT(AI));

	if (!g_pGameLevel || !g_pGameLevel->bReady || Device.Paused() || Device.dwPrecacheFrame > 0)
		return;
	if (!ai().get_level_graph() || !g_SpatialSpace)
		return;

	m_wasEnabled = true;
	EnsureSafeZonesLoaded();

	const u32 nowMs = Device.dwTimeGlobal;

	// 1. Drain pending events reported from sound / hit / death / corpse hooks.
	m_drainScratch.clear();
	{
		xrCriticalSectionGuard guard(m_eventLock);
		if (!m_pendingEvents.empty())
			m_drainScratch.swap(m_pendingEvents);
	}

	for (const SPendingEvent& ev : m_drainScratch)
		ProcessEvent(ev, nowMs);
	m_drainScratch.clear();

	// 2. Expire stale crime scenes and tick active expanding search rings (4 -> 22 m).
	bool anyExpired = false;
	for (u32 i = 0u; i < kMaxCrimeScenes; ++i)
	{
		SCrimeScene& s = m_scenes[i];
		if (!s.active)
			continue;

		const s32 ageMs = static_cast<s32>(nowMs - s.lastRefreshedTime);
		if (ageMs < 0 || static_cast<u32>(ageMs) >= kSceneLifetimeMs)
		{
			ClearSceneSlot(i);
			anyExpired = true;
			continue;
		}

		if (static_cast<s32>(nowMs - s.lastRingUpdateTime) >= static_cast<s32>(kSearchTickIntervalMs))
			UpdateSceneSearchRing(i, nowMs);
	}

	if (anyExpired)
		ResampleWitnessOccupancy(nowMs);
}
