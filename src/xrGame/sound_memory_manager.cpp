////////////////////////////////////////////////////////////////////////////
//	Module 		: sound_memory_manager.cpp
//	Created 	: 02.10.2001
//  Modified 	: 19.11.2003
//	Author		: Dmitriy Iassenev
//	Description : Sound memory manager
////////////////////////////////////////////////////////////////////////////

#include "pch_script.h"
#include "sound_memory_manager.h"
#include "memory_manager.h"
#include "hit_memory_manager.h"
#include "visual_memory_manager.h"
#include "enemy_manager.h"
#include "memory_space_impl.h"
#include "custommonster.h"
#include "ai_object_location.h"
#include "ai_space.h"
#include "level_graph.h"
#include "../xrEngine/IGame_Level.h"
#include "sound_user_data_visitor.h"
#include "agent_manager.h"
#include "agent_member_manager.h"
#include "ai/stalker/ai_stalker.h"
#include "profiler.h"
#include "client_spawn_manager.h"
#include "../xrEngine/IGame_Persistent.h"

#include "stalker_movement_manager_smart_cover.h"
#include "movement_manager_space.h"
#include "stalker_planner.h"
#include "ai_sounds.h"

#ifndef MASTER_GOLD
#	include "actor.h"
#	include "ai_debug.h"
#endif // MASTER_GOLD

#define SILENCE
//#define SAVE_OWN_SOUNDS
//#define SAVE_OWN_ITEM_SOUNDS
// #define SAVE_NON_ALIVE_OBJECT_SOUNDS
// #define SAVE_FRIEND_ITEM_SOUNDS
// #define SAVE_FRIEND_SOUNDS
//#define SAVE_VISIBLE_OBJECT_SOUNDS

const float COMBAT_SOUND_PERCEIVE_RADIUS_SQR = _sqr(5.f);

BOOL g_ai_stealth_doorway_sound = TRUE;

namespace
{
	// Loud combat/explosion/injury/anomaly sounds are never attenuated through walls.
	constexpr u32 kLoudCombatSoundMask =
		u32(SOUND_TYPE_SHOOTING) |
		u32(SOUND_TYPE_BULLET_HIT) |
		u32(SOUND_TYPE_OBJECT_EXPLODING) |
		u32(SOUND_TYPE_ATTACKING) |
		u32(SOUND_TYPE_INJURING) |
		u32(SOUND_TYPE_DYING) |
		u32(SOUND_TYPE_ANOMALY);

	// Only quiet/stealth sounds (footsteps, reloads, dry clicks, item/weapon handling)
	// receive doorway detour attenuation.
	constexpr u32 kStealthQuietSoundMask =
		u32(SOUND_TYPE_STEP) |
		u32(SOUND_TYPE_RECHARGING) |
		u32(SOUND_TYPE_EMPTY_CLICKING) |
		u32(SOUND_TYPE_USING) |
		u32(SOUND_TYPE_TAKING) |
		u32(SOUND_TYPE_HIDING) |
		u32(SOUND_TYPE_PICKING_UP) |
		u32(SOUND_TYPE_DROPPING);

	IC bool is_stealth_attenuable_sound(int sound_type)
	{
		const u32 st = static_cast<u32>(sound_type);
		return ((st & kLoudCombatSoundMask) == 0u) && ((st & kStealthQuietSoundMask) != 0u);
	}

	IC bool is_close_to_level_vertex(const Fvector& pos, const Fvector& vpos)
	{
		const float dx = pos.x - vpos.x;
		const float dz = pos.z - vpos.z;
		const float dy = _abs(pos.y - vpos.y);
		return (dx * dx + dz * dz) <= (4.0f * 4.0f) && dy <= 3.0f;
	}

	// Admissible & consistent heuristic for X-Ray's 4-connected cardinal CLevelGraph
	// with 3D Euclidean edge lengths: every edge moves along X or Z (plus dY), so
	// both 3D Euclidean distance and horizontal L1 Manhattan distance lower-bound path length.
	IC float heuristic_4conn(const Fvector& a, const Fvector& b)
	{
		const float dx = _abs(b.x - a.x);
		const float dy = _abs(b.y - a.y);
		const float dz = _abs(b.z - a.z);
		const float euclid = _sqrt(dx * dx + dy * dy + dz * dz);
		const float manhattan_xz = dx + dz;
		return _max(euclid, manhattan_xz);
	}

	IC float excess_meters_to_attenuation(float excess_m)
	{
		if (excess_m <= 1.0f)
			return 1.0f;
		float atten = 1.0f / (1.0f + (excess_m - 1.0f) * 0.28f);
		clamp(atten, 0.15f, 1.0f);
		return atten;
	}

	float compute_doorway_sound_attenuation(const CObject* listener, const CObject* source,
	                                        int sound_type, const Fvector& sound_pos, float sound_power)
	{
		if (!g_ai_stealth_doorway_sound || !listener || sound_power <= 0.f)
			return 1.0f;

		if (source && (source == listener || source->H_Parent() == listener))
			return 1.0f;

		if (!is_stealth_attenuable_sound(sound_type))
			return 1.0f;

		const CLevelGraph* level_graph = ai().get_level_graph();
		if (!level_graph)
			return 1.0f;

		const Fvector& dst_pos = listener->Position();
		const float straight_dist_sq = sound_pos.distance_to_sqr(dst_pos);
		if (!_valid(straight_dist_sq) || straight_dist_sq < (1.5f * 1.5f))
			return 1.0f;

		const CGameObject* listener_go = smart_cast<const CGameObject*>(listener);
		if (!listener_go)
			return 1.0f;

		const u32 dst_vid = listener_go->ai_location().level_vertex_id();
		if (!level_graph->valid_vertex_id(dst_vid))
			return 1.0f;

		const Fvector dst_vpos = level_graph->vertex_position(dst_vid);
		if (!is_close_to_level_vertex(dst_pos, dst_vpos))
			return 1.0f;

		// Resolve source vertex: prefer owner's live AI vertex when close to sound_pos,
		// else fall back to spatial lookup on CLevelGraph.
		u32 src_vid = u32(-1);
		Fvector src_vpos = { 0.f, 0.f, 0.f };
		const CObject* src_owner = (source && source->H_Parent()) ? source->H_Parent() : source;
		if (const CGameObject* src_go = smart_cast<const CGameObject*>(src_owner))
		{
			const u32 cand = src_go->ai_location().level_vertex_id();
			if (level_graph->valid_vertex_id(cand))
			{
				const Fvector cand_pos = level_graph->vertex_position(cand);
				if (is_close_to_level_vertex(sound_pos, cand_pos))
				{
					src_vid = cand;
					src_vpos = cand_pos;
				}
			}
		}

		if (src_vid == u32(-1) && level_graph->valid_vertex_position(sound_pos))
		{
			const u32 cand = level_graph->vertex_id(sound_pos);
			if (level_graph->valid_vertex_id(cand))
			{
				const Fvector cand_pos = level_graph->vertex_position(cand);
				if (is_close_to_level_vertex(sound_pos, cand_pos))
				{
					src_vid = cand;
					src_vpos = cand_pos;
				}
			}
		}

		if (src_vid == u32(-1) || src_vid == dst_vid)
			return 1.0f;

		// Short-TTL per-vertex-pair cache (256 entries, 500 ms TTL, invalidated on level/reload).
		struct SDoorwayCacheEntry
		{
			u32 v0;
			u32 v1;
			u32 epoch;
			u32 time_ms;
			float atten;
		};
		constexpr u32 kCacheSize = 256u;
		constexpr u32 kCacheMask = kCacheSize - 1u;
		constexpr u32 kCacheTtlMs = 500u;

		static SDoorwayCacheEntry s_cache[kCacheSize] = {};
		static u32 s_cache_epoch = 0u;
		static const CLevelGraph* s_cached_graph = nullptr;
		static const IGame_Level* s_cached_level = nullptr;
		static xrGUID s_cached_guid = {};
		static u32 s_last_time_ms = 0u;

		const u32 now_ms = Device.dwTimeGlobal;
		const xrGUID& cur_guid = level_graph->header().guid();
		if (s_cache_epoch == 0u ||
			s_cached_graph != level_graph ||
			s_cached_level != g_pGameLevel ||
			s_cached_guid != cur_guid ||
			now_ms < s_last_time_ms)
		{
			++s_cache_epoch;
			if (s_cache_epoch == 0u)
			{
				ZeroMemory(s_cache, sizeof(s_cache));
				s_cache_epoch = 1u;
			}
			s_cached_graph = level_graph;
			s_cached_level = g_pGameLevel;
			s_cached_guid = cur_guid;
		}
		s_last_time_ms = now_ms;

		const u32 v0 = src_vid;
		const u32 v1 = dst_vid;
		const u32 h = (v0 * 2654435761u) ^ (v1 * 2246822519u);
		const u32 slot = ((h ^ (h >> 16u)) >> 8u) & kCacheMask;
		SDoorwayCacheEntry& entry = s_cache[slot];
		if (entry.epoch == s_cache_epoch &&
			entry.v0 == v0 &&
			entry.v1 == v1 &&
			now_ms >= entry.time_ms &&
			(now_ms - entry.time_ms) <= kCacheTtlMs)
		{
			return entry.atten;
		}

		// Fast path: unbroken straight walkable line across CLevelGraph => open room/field.
		if (level_graph->check_vertex_in_direction(src_vid, src_vpos, dst_vid))
		{
			entry.v0 = v0;
			entry.v1 = v1;
			entry.epoch = s_cache_epoch;
			entry.time_ms = now_ms;
			entry.atten = 1.0f;
			return 1.0f;
		}

		// Bounded zero-allocation A* on CLevelGraph (stack-allocated heap + visited table).
		// With kMaxNodes = 96 and 4 neighbors per node, at most 1 + 96*4 = 385 pushes/inserts
		// can occur, keeping load factor <= 0.75 in the 512-slot table and preventing heap overflow.
		constexpr u32 kMaxNodes = 96u;
		constexpr u32 kTableSize = 512u;
		constexpr u32 kTableMask = kTableSize - 1u;
		constexpr u32 kHeapCap = 512u;
		constexpr float kMaxExcessSearch = 24.0f;
		constexpr float kMaxExcessCap = 16.0f;
		constexpr float kSealedExcess = 12.0f;

		struct SAStarNode
		{
			u32 vid;
			float g;
			float f;
		};
		struct SVisitedSlot
		{
			u32 vid;
			float best_g;
		};

		SVisitedSlot visited[kTableSize];
		for (u32 i = 0u; i < kTableSize; ++i)
			visited[i].vid = u32(-1);

		SAStarNode heap[kHeapCap];
		u32 heap_size = 0u;

		auto node_better = [](const SAStarNode& a, const SAStarNode& b) -> bool
		{
			return (a.f < b.f - 1e-4f) || (_abs(a.f - b.f) <= 1e-4f && a.g > b.g);
		};

		auto heap_push = [&](u32 vid, float g, float f)
		{
			if (heap_size >= kHeapCap)
				return;
			u32 idx = heap_size++;
			SAStarNode item = { vid, g, f };
			while (idx > 0u)
			{
				const u32 parent = (idx - 1u) >> 1u;
				if (!node_better(item, heap[parent]))
					break;
				heap[idx] = heap[parent];
				idx = parent;
			}
			heap[idx] = item;
		};

		auto heap_pop = [&]() -> SAStarNode
		{
			const SAStarNode top = heap[0];
			const SAStarNode last = heap[--heap_size];
			u32 idx = 0u;
			while (true)
			{
				const u32 left = (idx << 1u) + 1u;
				if (left >= heap_size)
					break;
				const u32 right = left + 1u;
				u32 best = (right < heap_size && node_better(heap[right], heap[left])) ? right : left;
				if (!node_better(heap[best], last))
					break;
				heap[idx] = heap[best];
				idx = best;
			}
			if (heap_size > 0u)
				heap[idx] = last;
			return top;
		};

		auto find_or_relax = [&](u32 vid, float new_g) -> bool
		{
			u32 idx = ((vid * 2654435761u) ^ (vid >> 16u)) & kTableMask;
			for (u32 probe = 0u; probe < kTableSize; ++probe)
			{
				if (visited[idx].vid == u32(-1))
				{
					visited[idx].vid = vid;
					visited[idx].best_g = new_g;
					return true;
				}
				if (visited[idx].vid == vid)
				{
					if (new_g + 1e-4f < visited[idx].best_g)
					{
						visited[idx].best_g = new_g;
						return true;
					}
					return false;
				}
				idx = (idx + 1u) & kTableMask;
			}
			return false;
		};

		auto lookup_best_g = [&](u32 vid) -> float
		{
			u32 idx = ((vid * 2654435761u) ^ (vid >> 16u)) & kTableMask;
			for (u32 probe = 0u; probe < kTableSize; ++probe)
			{
				if (visited[idx].vid == u32(-1))
					return flt_max;
				if (visited[idx].vid == vid)
					return visited[idx].best_g;
				idx = (idx + 1u) & kTableMask;
			}
			return flt_max;
		};

		const float baseline_dist = heuristic_4conn(src_vpos, dst_vpos);
		const float max_path_dist = baseline_dist + kMaxExcessSearch;

		find_or_relax(src_vid, 0.0f);
		heap_push(src_vid, 0.0f, baseline_dist);

		bool reached = false;
		bool pruned_by_dist = false;
		float found_g = 0.0f;
		u32 expanded = 0u;

		while (heap_size > 0u && expanded < kMaxNodes)
		{
			const SAStarNode cur = heap_pop();
			if (cur.g > lookup_best_g(cur.vid) + 1e-4f)
				continue;

			if (cur.vid == dst_vid)
			{
				reached = true;
				found_g = cur.g;
				break;
			}

			++expanded;
			const Fvector cur_pos = level_graph->vertex_position(cur.vid);
			CLevelGraph::const_iterator it, it_end;
			level_graph->begin(cur.vid, it, it_end);
			for (; it != it_end; ++it)
			{
				const u32 nvid = level_graph->value(cur.vid, it);
				if (!level_graph->valid_vertex_id(nvid))
					continue;

				const Fvector npos = level_graph->vertex_position(nvid);
				const float new_g = cur.g + cur_pos.distance_to(npos);
				const float new_f = new_g + heuristic_4conn(npos, dst_vpos);
				if (new_f > max_path_dist)
				{
					pruned_by_dist = true;
					continue;
				}

				if (find_or_relax(nvid, new_g))
					heap_push(nvid, new_g, new_f);
			}
		}

		float excess_m = 0.0f;
		if (reached)
		{
			excess_m = _max(0.0f, found_g - baseline_dist);
		}
		else
		{
			// Discard any stale duplicates at the top of the open heap before reading lower bound.
			while (heap_size > 0u && heap[0].g > lookup_best_g(heap[0].vid) + 1e-4f)
				heap_pop();

			if (heap_size > 0u)
			{
				// Node budget reached: heap[0].f is an admissible lower bound on true path length.
				excess_m = _min(_max(0.0f, heap[0].f - baseline_dist), kMaxExcessCap);
			}
			else if (pruned_by_dist)
			{
				excess_m = kMaxExcessCap;
			}
			else
			{
				// Disconnected / sealed room with no connected AI-mesh path.
				excess_m = kSealedExcess;
			}
		}

		const float atten = excess_meters_to_attenuation(excess_m);
		entry.v0 = v0;
		entry.v1 = v1;
		entry.epoch = s_cache_epoch;
		entry.time_ms = now_ms;
		entry.atten = atten;
		return atten;
	}
} // anonymous namespace

CSoundMemoryManager::~CSoundMemoryManager()
{
	clear_delayed_objects();
#ifdef USE_SELECTED_SOUND
	xr_delete				(m_selected_sound);
#endif
}

void CSoundMemoryManager::Load(LPCSTR section)
{
}

void CSoundMemoryManager::reinit()
{
	m_sounds = 0;
	m_priorities.clear();
	m_last_sound_time = 0;
	m_sound_threshold = m_min_sound_threshold;
	VERIFY(_valid(m_sound_threshold));
#ifdef USE_SELECTED_SOUND
	xr_delete				(m_selected_sound);
#endif
}

void CSoundMemoryManager::reload(LPCSTR section)
{
	m_max_sound_count = READ_IF_EXISTS(pSettings, r_s32, section, "DynamicSoundsCount", 1);
	m_min_sound_threshold = READ_IF_EXISTS(pSettings, r_float, section, "sound_threshold", 0.05f);
	m_self_sound_factor = READ_IF_EXISTS(pSettings, r_float, section, "self_sound_factor", 0.f);
	m_sound_decrease_quant = READ_IF_EXISTS(pSettings, r_u32, section, "self_decrease_quant", 250);
	m_decrease_factor = READ_IF_EXISTS(pSettings, r_float, section, "self_decrease_factor", .95f);

	LPCSTR sound_perceive_section = READ_IF_EXISTS(pSettings, r_string, section, "sound_perceive_section", section);
	m_weapon_factor = READ_IF_EXISTS(pSettings, r_float, sound_perceive_section, "weapon", 10.f);
	m_item_factor = READ_IF_EXISTS(pSettings, r_float, sound_perceive_section, "item", 1.f);
	m_npc_factor = READ_IF_EXISTS(pSettings, r_float, sound_perceive_section, "npc", 1.f);
	m_anomaly_factor = READ_IF_EXISTS(pSettings, r_float, sound_perceive_section, "anomaly", 1.f);
	m_world_factor = READ_IF_EXISTS(pSettings, r_float, sound_perceive_section, "world", 1.f);
}

IC void CSoundMemoryManager::update_sound_threshold()
{
	VERIFY(_valid(m_self_sound_factor));
	VERIFY(_valid(m_sound_threshold));
	VERIFY(_valid(m_min_sound_threshold));
	VERIFY(!fis_zero(m_decrease_factor));
	VERIFY(m_sound_decrease_quant);
	// t = max(t*f^((tc - tl)/tq),min_threshold)
	const u32 elapsed = Device.dwTimeGlobal - m_last_sound_time;
	if (elapsed == 0)
	{
		m_sound_threshold = _max(m_self_sound_factor * m_sound_threshold, m_min_sound_threshold);
	}
	else
	{
		m_sound_threshold = _max(
			m_self_sound_factor *
			m_sound_threshold *
			exp(
				float(elapsed) /
				float(m_sound_decrease_quant) *
				log(m_decrease_factor)
			),
			m_min_sound_threshold
		);
	}
	VERIFY(_valid(m_sound_threshold));
}

IC u32 CSoundMemoryManager::priority(const MemorySpace::CSoundObject& sound) const
{
	u32 priority = u32(-1);
	xr_map<ESoundTypes, u32>::const_iterator I = m_priorities.begin();
	xr_map<ESoundTypes, u32>::const_iterator E = m_priorities.end();
	for (; I != E; ++I)
		if (((*I).second < priority) && ((*I).first & sound.m_sound_type) == (*I).first)
			priority = (*I).second;
	return (priority);
}

u32 CSoundMemoryManager::find_object_index(ALife::_OBJECT_ID id) const
{
	if (!m_sounds)
		return u32(-1);
	return m_object_index.find(*m_sounds, id, [](const CSoundObject& obj) { return object_id(obj.m_object); });
}

const CSoundMemoryManager::CSoundObject* CSoundMemoryManager::object_by_id(ALife::_OBJECT_ID id) const
{
	const u32 idx = find_object_index(id);
	return idx != u32(-1) ? &(*m_sounds)[idx] : nullptr;
}

void CSoundMemoryManager::enable(const CObject* object, bool enable)
{
	const u32 idx = find_object_index(object_id(object));
	if (idx == u32(-1))
		return;
	(*m_sounds)[idx].m_enabled = enable;
}

IC bool is_sound_type(int s, const ESoundTypes& t)
{
	return ((s & t) == t);
}

void CSoundMemoryManager::feel_sound_new(CObject* object, int sound_type, CSound_UserDataPtr user_data,
                                         const Fvector& position, float sound_power)
{
	PROF_EVENT("CSoundMemoryManager::feel_sound_new", PROF_CAT(AI));
#ifndef MASTER_GOLD
	if (object && smart_cast<CActor*>(object) && psAI_Flags.test(aiIgnoreActor))
		return;
#endif // MASTER_GOLD

	VERIFY(_valid(sound_power));
	if (!m_sounds)
		return;

	if (user_data)
		user_data->accept(m_visitor);

	CObject* self = m_object;
	VERIFY(self);

	// Wave 4.4b: Hauberk excess_m doorway attenuation for quiet/stealth sounds.
	// Applied before Lua eSound callback & threshold check so both script hearing
	// (xr_hear / stealth mods) and C++ sound memory observe consistent doorway occlusion.
	if (m_object->g_Alive())
	{
		const float doorway_atten = compute_doorway_sound_attenuation(self, object, sound_type, position, sound_power);
		sound_power *= doorway_atten;
	}
#ifndef SILENCE
	Msg						("%s (%d) - sound type %x from %s at %d in (%.2f,%.2f,%.2f) with power %.2f",*self->cName(),Device.dwTimeGlobal,sound_type,object ? *object->cName() : "world",Device.dwTimeGlobal,position.x,position.y,position.z,sound_power);
#endif

	VERIFY(_valid(m_sound_threshold));
	{
		PROF_EVENT("Sound: NPC hearing callback", PROF_CAT(AI));
		m_object->sound_callback(object, sound_type, position, sound_power);
	}
	VERIFY(_valid(m_sound_threshold));

	update_sound_threshold();

	CEntityAlive* entity_alive = m_object;
	if (!entity_alive->g_Alive())
		return;

	VERIFY(_valid(sound_power));
	if (is_sound_type(sound_type, SOUND_TYPE_WEAPON))
		sound_power *= m_weapon_factor;

	VERIFY(_valid(sound_power));
	if (is_sound_type(sound_type, SOUND_TYPE_ITEM))
		sound_power *= m_item_factor;

	VERIFY(_valid(sound_power));
	if (is_sound_type(sound_type, SOUND_TYPE_MONSTER))
		sound_power *= m_npc_factor;

	VERIFY(_valid(sound_power));
	if (is_sound_type(sound_type, SOUND_TYPE_ANOMALY))
		sound_power *= m_anomaly_factor;

	VERIFY(_valid(sound_power));
	if (is_sound_type(sound_type, SOUND_TYPE_WORLD))
		sound_power *= m_world_factor;

	VERIFY(_valid(sound_power));
	if (sound_power >= m_sound_threshold)
	{
		if (is_sound_type(sound_type, SOUND_TYPE_WEAPON_SHOOTING))
		{
			// this is fake!
			CEntityAlive* _entity_alive = smart_cast<CEntityAlive*>(object);
			if (_entity_alive && (self->ID() != _entity_alive->ID()) && (_entity_alive->g_Team() != entity_alive->
				g_Team()))
				m_object->memory().hit().add(_entity_alive);
		}
		if (!m_stalker || !m_stalker->memory().enemy().selected())
			add(object, sound_type, position, sound_power);
		else
		{
			if (object)
			{
				//				bool		is_shooting = is_sound_type(sound_type,SOUND_TYPE_WEAPON_SHOOTING);
				//				bool		is_colliding = is_sound_type(sound_type,SOUND_TYPE_WORLD_OBJECT_COLLIDING);
				//				bool		very_close = m_stalker->Position().distance_to_sqr(object->Position()) <= COMBAT_SOUND_PERCEIVE_RADIUS_SQR;
				//				if (is_shooting || is_colliding || very_close)
				add(object, sound_type, position, sound_power);
			}
		}
	}

	m_last_sound_time = Device.dwTimeGlobal;
	VERIFY(_valid(m_sound_threshold));
	m_sound_threshold = _max(m_sound_threshold, sound_power);
	VERIFY(_valid(m_sound_threshold));
}

void CSoundMemoryManager::add(const CSoundObject& sound_object, bool check_for_existance)
{
	const ALife::_OBJECT_ID sid = object_id(sound_object.m_object);
	if (check_for_existance)
	{
		if (find_object_index(sid) != u32(-1))
			return;
	}

	VERIFY(m_max_sound_count);
	if (m_max_sound_count <= m_sounds->size())
	{
		xr_vector<CSoundObject>::iterator I = std::min_element(m_sounds->begin(), m_sounds->end(),
		                                                       SLevelTimePredicate<CGameObject>());
		VERIFY(m_sounds->end() != I);
		m_object_index.erase(object_id(I->m_object));
		*I = sound_object;
		m_object_index.record(m_sounds, sid, static_cast<u32>(I - m_sounds->begin()));
	}
	else
	{
		m_sounds->push_back(sound_object);
		m_object_index.record(m_sounds, sid, static_cast<u32>(m_sounds->size() - 1));
	}
}

void CSoundMemoryManager::add(const CObject* object, int sound_type, const Fvector& position, float sound_power)
{
	PROF_EVENT("SoundMemory::add", PROF_CAT(AI));
#ifndef SAVE_OWN_SOUNDS
	// we do not want to save our own sounds
	if (object && (m_object->ID() == object->ID()))
		return;
#endif

#ifndef SAVE_OWN_ITEM_SOUNDS
	// we do not want to save the sounds which was from the items we own
	if (object && object->H_Parent() && (object->H_Parent()->ID() == m_object->ID()))
		return;
#endif

#ifndef SAVE_NON_ALIVE_OBJECT_SOUNDS
	// we do not want to save sounds from the non-alive objects (?!)
	if (object && !m_object->memory().enemy().selected() && !smart_cast<const CEntityAlive*>(object))
		return;
#endif

	// we do not want to save sounds from the teammates and neutrals items
	CEntityAlive *me_entity_alive = m_object;
	if (object && object->H_Parent() && smart_cast<const CEntityAlive*>(object->H_Parent()) && (me_entity_alive->tfGetRelationType(smart_cast<const CEntityAlive*>(object->H_Parent())) == ALife::eRelationTypeFriend || me_entity_alive->tfGetRelationType(smart_cast<const CEntityAlive*>(object->H_Parent())) == ALife::eRelationTypeNeutral))
		return;

	const CEntityAlive *who_entity_alive = smart_cast<const CEntityAlive*>(object);
	// we do not want to save sounds from the teammates and neutrals
	if (who_entity_alive && me_entity_alive && (me_entity_alive->tfGetRelationType(who_entity_alive) == ALife::eRelationTypeFriend || me_entity_alive->tfGetRelationType(who_entity_alive) == ALife::eRelationTypeNeutral))
		return;

	if(who_entity_alive && !m_object->memory().enemy().is_useful(who_entity_alive))
		return;

	const CGameObject* game_object = smart_cast<const CGameObject*>(object);
	if (!game_object && object)
		return;

	bool heavy_sound = ((sound_type&SOUND_TYPE_WEAPON_SHOOTING) == SOUND_TYPE_WEAPON_SHOOTING ||
					(sound_type&SOUND_TYPE_WEAPON_BULLET_HIT) == SOUND_TYPE_WEAPON_BULLET_HIT ||
					(sound_type&SOUND_TYPE_WEAPON_EMPTY_CLICKING) == SOUND_TYPE_WEAPON_EMPTY_CLICKING || 
					(sound_type&SOUND_TYPE_STEP) == SOUND_TYPE_STEP);

	if(heavy_sound && sound_power >= 4.f)
	{
		if(CAI_Stalker *stalker = smart_cast<CAI_Stalker*>(m_object))
		{
			if(who_entity_alive && who_entity_alive->g_Alive() && !m_object->memory().visual().visible_now(who_entity_alive))
			{
				stalker->movement().set_mental_state(eMentalStateDanger);
				CNotYetVisibleObject        new_object;
				new_object.m_object         = smart_cast<const CGameObject*>(object);
				new_object.m_value          = 1.0f;
				new_object.m_prev_time      = Device.dwTimeGlobal-1;
				new_object.m_update_time    = Device.dwTimeGlobal;
				m_object->memory().visual().add_not_yet_visible_object(new_object);
				m_object->memory().visual().add_visible_object(object, Device.fTimeDelta);
				//Msg("sound_power %f", sound_power);
			}
		}
	}

	const CGameObject* self = m_object;

	const u32 existing_idx = find_object_index(object_id(object));
	xr_vector<CSoundObject>::iterator J = (existing_idx != u32(-1)) ? (m_sounds->begin() + existing_idx) : m_sounds->end();
	if (m_sounds->end() == J)
	{
		CSoundObject sound_object;

		sound_object.fill(game_object, self, ESoundTypes(sound_type), sound_power,
		                  !m_stalker ? squad_mask_type(-1) : m_stalker->agent_manager().member().mask(m_stalker));
		if (!game_object)
			sound_object.m_object_params.m_position = position;
#ifdef USE_FIRST_GAME_TIME
		sound_object.m_first_game_time	= Level().GetGameTime();
#endif
#ifdef USE_FIRST_LEVEL_TIME
		sound_object.m_first_level_time	= Device.dwTimeGlobal;
#endif
		add(sound_object);
	}
	else
	{
		(*J).fill(game_object, self, ESoundTypes(sound_type), sound_power,
		          (!m_stalker
			           ? (*J).m_squad_mask.get()
			           : ((*J).m_squad_mask.get() | m_stalker->agent_manager().member().mask(m_stalker))));
		if (!game_object)
			(*J).m_object_params.m_position = position;
	}
}

struct CRemoveOfflinePredicate
{
	bool operator()(const CSoundObject& object) const
	{
		if (!object.m_object)
			return (false);

		return (!!object.m_object->H_Parent());
	}
};

void CSoundMemoryManager::update()
{
	START_PROFILE("Memory Manager/sounds::update", PROF_CAT(AI))
		clear_delayed_objects();

		if (m_sounds)
		    m_sounds->erase(
			    std::remove_if(
				    m_sounds->begin(),
				    m_sounds->end(),
				    CRemoveOfflinePredicate()
			    ),
			    m_sounds->end()
		    );

#ifdef USE_SELECTED_SOUND
	xr_delete					(m_selected_sound);
	u32							priority = u32(-1);
	xr_vector<CSoundObject>::const_iterator	I = m_sounds->begin();
	xr_vector<CSoundObject>::const_iterator	E = m_sounds->end();
	for ( ; I != E; ++I) {
		u32						cur_priority = this->priority(*I);
		if (cur_priority < priority) {
			m_selected_sound	= xr_new<CSoundObject>(*I);
			priority			= cur_priority;
		}
	}
#endif

	STOP_PROFILE
}

struct CSoundObjectPredicate
{
	const CObject* m_object;

	CSoundObjectPredicate(const CObject* object) :
		m_object(object)
	{
	}

	bool operator()(const MemorySpace::CSoundObject& sound_object) const
	{
		if (!m_object)
			return (!sound_object.m_object);

		if (!sound_object.m_object)
			return (false);

		return (m_object->ID() == sound_object.m_object->ID());
	}
};

void CSoundMemoryManager::remove_links(CObject* object)
{
	if (m_sounds)
	{
		SOUNDS::iterator I = std::find_if(m_sounds->begin(), m_sounds->end(), CSoundObjectPredicate(object));
		if (I != m_sounds->end())
			m_sounds->erase(I);
	}

#ifdef USE_SELECTED_SOUND
	if (!m_selected_sound)
		return;
	
	if (!m_selected_sound->m_object)
		return;
	
	if (m_selected_sound->m_object->ID() != object->ID())
		return;

	xr_delete				(m_selected_sound);
#endif
}

void CSoundMemoryManager::save(NET_Packet& packet) const
{
	if (!m_object->g_Alive())
		return;

	packet.w_u8((u8)objects().size());

	SOUNDS::const_iterator I = objects().begin();
	SOUNDS::const_iterator E = objects().end();
	for (; I != E; ++I)
	{
		packet.w_object_id((*I).m_object ? (*I).m_object->ID() : ALife::INVALID_OBJECT_ID);
		// object params
		packet.w_u32((*I).m_object_params.m_level_vertex_id);
		packet.w_vec3((*I).m_object_params.m_position);
#ifdef USE_ORIENTATION
		packet.w_float			((*I).m_object_params.m_orientation.yaw);
		packet.w_float			((*I).m_object_params.m_orientation.pitch);
		packet.w_float			((*I).m_object_params.m_orientation.roll);
#endif // USE_ORIENTATION
		// self params
		packet.w_u32((*I).m_self_params.m_level_vertex_id);
		packet.w_vec3((*I).m_self_params.m_position);
#ifdef USE_ORIENTATION
		packet.w_float			((*I).m_self_params.m_orientation.yaw);
		packet.w_float			((*I).m_self_params.m_orientation.pitch);
		packet.w_float			((*I).m_self_params.m_orientation.roll);
#endif // USE_ORIENTATION
#ifdef USE_LEVEL_TIME
		packet.w_u32((Device.dwTimeGlobal > (*I).m_level_time) ? (Device.dwTimeGlobal - (*I).m_level_time) : 0);
#endif // USE_LAST_LEVEL_TIME
#ifdef USE_LEVEL_TIME
		packet.w_u32((Device.dwTimeGlobal > (*I).m_level_time) ? (Device.dwTimeGlobal - (*I).m_last_level_time) : 0);
#endif // USE_LAST_LEVEL_TIME
#ifdef USE_FIRST_LEVEL_TIME
		packet.w_u32			((Device.dwTimeGlobal >= (*I).m_level_time) ? (Device.dwTimeGlobal - (*I).m_first_level_time) : 0);
#endif // USE_FIRST_LEVEL_TIME
		packet.w_u32((*I).m_sound_type);
		packet.w_float((*I).m_power);
	}
}

void CSoundMemoryManager::load(IReader& packet)
{
	if (!m_object->g_Alive())
		return;

	typedef CClientSpawnManager::CALLBACK_TYPE CALLBACK_TYPE;
	CALLBACK_TYPE callback;
	callback.bind(&m_object->memory(), &CMemoryManager::on_requested_spawn);

	int count = packet.r_u8();
	for (int i = 0; i < count; ++i)
	{
		CDelayedSoundObject delayed_object;
		delayed_object.m_object_id = packet.r_object_id();

		CSoundObject& object = delayed_object.m_sound_object;
		if (delayed_object.m_object_id != ALife::INVALID_OBJECT_ID)
			object.m_object = smart_cast<CGameObject*>(Level().Objects.net_Find(delayed_object.m_object_id));
		else
			object.m_object = 0;

		// object params
		object.m_object_params.m_level_vertex_id = packet.r_u32();
		packet.r_fvector3(object.m_object_params.m_position);
#ifdef USE_ORIENTATION
		packet.r_float				(object.m_object_params.m_orientation.yaw);
		packet.r_float				(object.m_object_params.m_orientation.pitch);
		packet.r_float				(object.m_object_params.m_orientation.roll);
#endif
		// self params
		object.m_self_params.m_level_vertex_id = packet.r_u32();
		packet.r_fvector3(object.m_self_params.m_position);
#ifdef USE_ORIENTATION
		packet.r_float				(object.m_self_params.m_orientation.yaw);
		packet.r_float				(object.m_self_params.m_orientation.pitch);
		packet.r_float				(object.m_self_params.m_orientation.roll);
#endif
#ifdef USE_LEVEL_TIME
		VERIFY(Device.dwTimeGlobal >= object.m_level_time);
		object.m_level_time = Device.dwTimeGlobal - packet.r_u32();
		if (object.m_level_time > Device.dwTimeGlobal)
			object.m_level_time = Device.dwTimeGlobal;
#endif // USE_LEVEL_TIME
#ifdef USE_LAST_LEVEL_TIME
		VERIFY(Device.dwTimeGlobal >= object.m_last_level_time);
		object.m_last_level_time = Device.dwTimeGlobal - packet.r_u32();
		if (object.m_last_level_time > Device.dwTimeGlobal)
			object.m_last_level_time = Device.dwTimeGlobal;
#endif // USE_LAST_LEVEL_TIME
#ifdef USE_FIRST_LEVEL_TIME
		VERIFY						(Device.dwTimeGlobal >= (*I).m_first_level_time);
		object.m_first_level_time	= packet.r_u32();
		object.m_first_level_time	+= Device.dwTimeGlobal;
#endif // USE_FIRST_LEVEL_TIME
		object.m_sound_type = (ESoundTypes)packet.r_u32();
		object.m_power = packet.r_float();

		if (object.m_object || (delayed_object.m_object_id == ALife::INVALID_OBJECT_ID))
		{
			add(object, true);
			continue;
		}

		m_delayed_objects.push_back(delayed_object);

		const CClientSpawnManager::CSpawnCallback* spawn_callback = Level().client_spawn_manager().callback(
			delayed_object.m_object_id,
			m_object->ID());
		if (!spawn_callback || !spawn_callback->m_object_callback)
			if (!g_dedicated_server)
				Level().client_spawn_manager().add(delayed_object.m_object_id, m_object->ID(), callback);
#ifdef DEBUG
		else {
			if (spawn_callback && spawn_callback->m_object_callback) {
				VERIFY				(spawn_callback->m_object_callback == callback);
			}
		}
#endif // DEBUG
	}
}

void CSoundMemoryManager::clear_delayed_objects()
{
	if (m_delayed_objects.empty())
		return;

	CClientSpawnManager& manager = Level().client_spawn_manager();
	DELAYED_SOUND_OBJECTS::const_iterator I = m_delayed_objects.begin();
	DELAYED_SOUND_OBJECTS::const_iterator E = m_delayed_objects.end();
	for (; I != E; ++I)
		if (manager.callback((*I).m_object_id, m_object->ID()))
			manager.remove((*I).m_object_id, m_object->ID());

	m_delayed_objects.clear();
}

void CSoundMemoryManager::on_requested_spawn(CObject* object)
{
	DELAYED_SOUND_OBJECTS::iterator I = m_delayed_objects.begin();
	DELAYED_SOUND_OBJECTS::iterator E = m_delayed_objects.end();
	for (; I != E; ++I)
	{
		if ((*I).m_object_id != object->ID())
			continue;

		if (m_object->g_Alive())
		{
			(*I).m_sound_object.m_object = smart_cast<CGameObject*>(object);
			VERIFY((*I).m_sound_object.m_object);
			add((*I).m_sound_object, true);
		}

		m_delayed_objects.erase(I);
		return;
	}
}
