////////////////////////////////////////////////////////////////////////////
//	Module 		: movement_manager_physic.cpp
//	Created 	: 03.12.2003
//  Modified 	: 03.12.2003
//	Author		: Dmitriy Iassenev
//	Description : Movement manager : physic character movement
////////////////////////////////////////////////////////////////////////////

#include "stdafx.h"
#include "movement_manager.h"
#include "PHMovementControl.h"
#include "detail_path_manager.h"
#include "level.h"
#include "custommonster.h"
#include "../xrphysics/IColisiondamageInfo.h"
#include "ai_space.h"
#include "level_graph.h"
#include "restricted_object.h"
#include "ai_object_location.h"
#include "moving_object.h"
#include "moving_objects.h"
#include "actor.h"
#include "CharacterPhysicsSupport.h"
#include "ai/stalker/ai_stalker.h"
#include "stalker_movement_manager_smart_cover.h"
#include "orca_steering.h"

#include "profiler.h"

// Lain: added 
#include "steering_behaviour.h"

#ifdef DEBUG
#	include "PHDebug.h"

#	define	DBG_PH_MOVE_CONDITIONS(c)				c
#else // DEBUG
#	define	DBG_PH_MOVE_CONDITIONS(c)					
#endif // DEBUG

#define DISTANCE_PHISICS_ENABLE_CHARACTERS 2.f

float CMovementManager::speed(CPHMovementControl* movement_control) const
{
	VERIFY(movement_control);
	if (fis_zero(m_speed))
		return (0.f);

	if (movement_control->IsCharacterEnabled())
		return (movement_control->GetXZActVelInGoingDir());

	return (m_speed);
}
#ifdef	DEBUG
BOOL dbg_dump_collision_hit =FALSE;
void dump_collision_hit(CPHMovementControl *movement_control)
{
	if( !dbg_dump_collision_hit )
		return;
	VERIFY( movement_control );
	//CPHCharacter * phch = movement_control->PHCharacter();
	//VERIFY( phch );

	IPhysicsShellHolder  *iobj = movement_control->PhysicsRefObject();
	VERIFY( iobj );
	VERIFY( smart_cast<CPhysicsShellHolder*>(iobj) );
	CPhysicsShellHolder	*obj = static_cast<CPhysicsShellHolder	*>(iobj);
	Msg( "ai unit: %s hited by collision; power: %f, spawn frame %d, current frame %d ", obj->cName().c_str(), movement_control->gcontact_HealthLost, obj->spawn_time(), Device.dwFrame ); 
	//CPhysicsShellHolder* object =static_cast<CPhysicsShellHolder*>(Level().Objects.net_Find(m_collision_damage_info.m_obj_id));
//const ICollisionDamageInfo * di=movement_control->CollisionDamageInfo();
//VERIFY( di );
	//di->
}
#endif
void CMovementManager::apply_collision_hit(CPHMovementControl* movement_control)
{
	VERIFY(movement_control);
	if (object().g_Alive() && !fsimilar(0.f, movement_control->gcontact_HealthLost))
	{
#ifdef	DEBUG
		dump_collision_hit( movement_control );
#endif
		const ICollisionDamageInfo* di = movement_control->CollisionDamageInfo();
		VERIFY(di);
		Fvector dir;
		di->HitDir(dir);

		SHit HDS = SHit(movement_control->gcontact_HealthLost,
		                dir,
		                di->DamageInitiator(),
		                movement_control->ContactBone(),
		                di->HitPos(),
		                0.f,
		                di->HitType(),
		                0.0f,
		                false);
		object().Hit(&HDS);
	}
}

bool CMovementManager::move_along_path() const
{
	if (!enabled())
		return (false);

	if (!actual() && !m_allow_rebuild_smoothing)
		return (false);

	//	if (path_completed())
	//		return			(true);

	if (detail().path().empty())
		return (false);

	if (detail().completed(object().Position(), true))
		return (false);

	if (detail().curr_travel_point_index() >= detail().path().size() - 1)
		return (false);

	if (fis_zero(old_desirable_speed()))
		return (false);

	return (true);
}

Fvector CMovementManager::path_position(const float& velocity, const Fvector& position, const float& time_delta,
                                        u32& current_travel_point, float& dist, float& dist_to_target,
                                        Fvector& dir_to_target)
{
	VERIFY(current_travel_point < (detail().path().size() - 1));

	Fvector dest_position = position;

	// Вычислить пройденную дистанцию, определить целевую позицию на маршруте, 
	//			 изменить detail().m_current_travel_point

	float desirable_speed = velocity; // желаемая скорость объекта
	dist = desirable_speed * time_delta; // пройденное расстояние в соостветствие с желаемой скоростью 

	// определить целевую точку
	Fvector target;

	// обновить detail().m_current_travel_point в соответствие с текущей позицией
	while (current_travel_point < detail().path().size() - 2)
	{
		float pos_dist_to_cur_point = dest_position.distance_to(detail().path()[current_travel_point].position);
		float pos_dist_to_next_point = dest_position.distance_to(detail().path()[current_travel_point + 1].position);
		float cur_point_dist_to_next_point = detail().path()[current_travel_point].position.distance_to(
			detail().path()[
				current_travel_point + 1].
			position);

		if ((pos_dist_to_cur_point > cur_point_dist_to_next_point) && (pos_dist_to_cur_point > pos_dist_to_next_point))
		{
			++current_travel_point;
		}
		else break;
	}

	target.set(detail().path()[current_travel_point + 1].position);
	// определить направление к целевой точке
	dir_to_target.sub(target, dest_position);

	// дистанция до целевой точки
	dist_to_target = dir_to_target.magnitude();

	while (dist > dist_to_target)
	{
		dest_position.set(target);
		dist -= dist_to_target;

		if (current_travel_point + 1 >= detail().path().size())
		{
			//			VERIFY				(dist <= dist_to_target);
			return (dest_position);
		}

		++current_travel_point;
		if ((current_travel_point + 1) >= detail().path().size())
		{
			//			VERIFY				(dist <= dist_to_target);
			dist = 0.f;
			return (dest_position);
		}

		target.set(detail().path()[current_travel_point + 1].position);
		dir_to_target.sub(target, dest_position);
		dist_to_target = dir_to_target.magnitude();
	}

	VERIFY(dist <= dist_to_target);
	return (dest_position);
}

Fvector CMovementManager::path_position(const float& time_to_check)
{
	if (path_completed())
		return (object().Position());

	if (detail().path().empty())
		return (object().Position());

	if (detail().completed(object().Position(), true))
		return (object().Position());

	Fvector dir_to_target;
	float dist_to_target;
	float dist;
	u32 current_travel_point = detail().m_current_travel_point;
	return (
		path_position(
			old_desirable_speed(),
			object().Position(),
			time_to_check,
			current_travel_point,
			dist,
			dist_to_target,
			dir_to_target
		)
	);
}

float movement_manager_move_along_path_query_pos_threshold = 0.25f;
float movement_manager_move_along_path_query_pos_threshold_sqr = 0.25f * 0.25f;

static bool validate_orca_candidate(
	const CLevelGraph& graph,
	const CRestrictedObject& restr,
	u32 cur_vid,
	const Fvector& start_pos,
	float max_dy,
	Fvector& cand_pos)
{
	if (!graph.valid_vertex_position(cand_pos))
		return false;

	const u32 vid = graph.vertex(cur_vid, cand_pos);
	if (!graph.valid_vertex_id(vid))
		return false;

	if (!graph.inside(vid, cand_pos))
		return false;

	if (!restr.accessible(vid))
		return false;

	// Reject diagonal/wall-jumping steps into unlinked cells (require direct link or 2-step accessible corner)
	if (vid != cur_vid)
	{
		bool linked = false;
		if (graph.valid_vertex_id(cur_vid))
		{
			const CLevelGraph::CVertex* cur_v = graph.vertex(cur_vid);
			for (int d = 0; d < 4 && !linked; ++d)
			{
				const u32 mid = cur_v->link(d);
				if (mid == vid)
				{
					linked = true;
					break;
				}
				if (graph.valid_vertex_id(mid) && restr.accessible(mid))
				{
					const CLevelGraph::CVertex* mid_v = graph.vertex(mid);
					for (int d2 = 0; d2 < 4; ++d2)
					{
						if (mid_v->link(d2) == vid)
						{
							linked = true;
							break;
						}
					}
				}
			}
		}
		if (!linked)
			return false;
	}

	cand_pos.y = graph.vertex_plane_y(vid, cand_pos.x, cand_pos.z);
	if (!_valid(cand_pos.y))
		return false;

	if (!restr.accessible(cand_pos))
		return false;

	if (_abs(cand_pos.y - start_pos.y) > max_dy)
		return false;

	return true;
}

static void insert_orca_neighbor(
	orca::SOrcaNeighbor* neighbors,
	float* dists_sq,
	int& count,
	int max_count,
	const orca::SOrcaNeighbor& cand,
	float d2)
{
	if (count < max_count)
	{
		neighbors[count] = cand;
		dists_sq[count] = d2;
		++count;
		return;
	}

	int worst_idx = 0;
	float worst_d2 = dists_sq[0];
	for (int i = 1; i < count; ++i)
	{
		if (dists_sq[i] > worst_d2)
		{
			worst_d2 = dists_sq[i];
			worst_idx = i;
		}
	}

	if (d2 < worst_d2)
	{
		neighbors[worst_idx] = cand;
		dists_sq[worst_idx] = d2;
	}
}

void CMovementManager::move_along_path(CPHMovementControl* movement_control, Fvector& dest_position, float time_delta)
{
	START_PROFILE("Build Path/Move Along Path", PROF_CAT(Navigation))
		VERIFY(movement_control);

		Fvector motion;
		dest_position = object().Position();
		const Fvector start_pos = dest_position;

		float precision = 0.5f;

		// Если нет движения по пути
		if (!move_along_path())
		{
			m_speed = 0.f;
			m_orca_active = false;
			m_orca_yaw_active = false;
			m_orca_prev_vel.set(0.f, 0.f);
			if (moving_object* mo = object().get_moving_object())
				mo->set_orca_velocity(Fvector2().set(0.f, 0.f), g_ai_orca_steering ? Device.dwFrame : 0u);


			DBG_PH_MOVE_CONDITIONS(
				if(ph_dbg_draw_mask.test(phDbgNeverUseAiPhMove)){movement_control->SetPosition(dest_position);if(
					movement_control->CharacterExist( ) )movement_control->DisableCharacter();})
			if (movement_control->IsCharacterEnabled())
			{
				movement_control->Calculate(detail().path(), 0.f, detail().m_current_travel_point, precision);
				movement_control->GetPosition(dest_position);
			}

			// проверка на хит
			apply_collision_hit(movement_control);
			//		Msg				("[%6d][%s] no move, curr_tp=%d",Device.dwFrame,*object().cName(),detail().m_current_travel_point);
			return;
		}

		//. 	VERIFY2(movement_control->CharacterExist() || object().animation_movement_controlled() , "! Can not move - physics movement shell does not exist. Try to move in wonded state?" );
		if (!movement_control->CharacterExist())
		{
			m_orca_active = false;
			m_orca_yaw_active = false;
			m_orca_prev_vel.set(0.f, 0.f);
			if (moving_object* mo = object().get_moving_object())
				mo->set_orca_velocity(Fvector2().set(0.f, 0.f), g_ai_orca_steering ? Device.dwFrame : 0u);
			return;
		}

		if (time_delta < EPS) return;

		float desirable_speed = old_desirable_speed(); // желаемая скорость объекта
		float desirable_dist = desirable_speed * time_delta;
		float dist;

		// position_computation
		Fvector dir_to_target;
		float dist_to_target;
		const u32 prev_tp = detail().m_current_travel_point;
		u32 current_travel_point = prev_tp;
		dest_position = path_position(old_desirable_speed(), object().Position(), time_delta, current_travel_point,
		                              dist, dist_to_target, dir_to_target);

		// Lain: added steering behaviour
		// 	Fvector target; 
		// 	target.add(dest_position, dir_to_target);
		// 	Fvector steer_offs = m_steer_manager->calc_acceleration();
		// 	steer_offs.mul(time_delta*10.f);
		// 	target.add(steer_offs);
		// 	dir_to_target.sub(target, dest_position);
		// 	dist_to_target = dir_to_target.magnitude();
		// 	Fvector steer_offs = m_steer_manager->calc_acceleration();
		// 	steer_offs.mul(time_delta*1000.f);
		// 	movement_control->AddControlVel(steer_offs);

		if (dist_to_target < EPS_L)
		{
			if (prev_tp != current_travel_point)
				on_travel_point_change(prev_tp);
#pragma todo("Dima to ? : is this correct?")
			if (current_travel_point + 1 < detail().path().size())
				detail().m_current_travel_point = current_travel_point + 1;
			else
				detail().m_current_travel_point = detail().path().size() - 1;
			m_speed = 0.f;
			m_orca_active = false;
			m_orca_yaw_active = false;
			m_orca_prev_vel.set(0.f, 0.f);
			if (moving_object* mo = object().get_moving_object())
				mo->set_orca_velocity(Fvector2().set(0.f, 0.f), g_ai_orca_steering ? Device.dwFrame : 0u);
			//Msg				("[%6d][%s] strange exit, curr_tp=%d",Device.dwFrame,*object().cName(),detail().m_current_travel_point);
			return;
		}
		//	Msg					("[%6d][%s] curr_tp=%d",Device.dwFrame,*object().cName(),detail().m_current_travel_point);

		// Физика устанавливает новую позицию
		Device.Statistic->Physics.Begin();

		// получить физ. объекты в радиусе
        if (m_nearest_objects_query_pos.distance_to_sqr(dest_position) > movement_manager_move_along_path_query_pos_threshold_sqr)
        {
            m_nearest_objects.clear_not_free();
            Level().ObjectSpace.GetNearest(m_nearest_objects, dest_position,
                DISTANCE_PHISICS_ENABLE_CHARACTERS + movement_manager_move_along_path_query_pos_threshold + (movement_control->IsCharacterEnabled()
                    ? 0.5f
                    : 0.f), &object());
            m_nearest_objects_query_pos = dest_position;
        }

		// установить позицию
		VERIFY(dist >= 0.f);
		VERIFY(dist_to_target >= 0.f);
		//	VERIFY				(dist <= dist_to_target);
		motion.mul(dir_to_target, dist / dist_to_target);
		dest_position.add(motion);

		bool orca_steered = false;
		Fvector velocity;

		const bool orca_eligible =
			g_ai_orca_steering &&
			(ai().get_level_graph() != nullptr) &&
			!object().animation_movement_controlled() &&
			!movement_control->PhysicsOnlyMode() &&
			!fis_zero(desirable_speed);

		if (orca_eligible)
		{
			static constexpr int kMaxLocalNeighbors = 12;
			static constexpr float kNeighborRadius = 4.0f;
			static constexpr float kNeighborRadiusSq = kNeighborRadius * kNeighborRadius;

			Fvector vanilla_step;
			vanilla_step.sub(dest_position, start_pos);
			Fvector2 pref_vel;
			pref_vel.set(vanilla_step.x / time_delta, vanilla_step.z / time_delta);
			const float pref_sq = pref_vel.square_magnitude();
			if (pref_sq > desirable_speed * desirable_speed && pref_sq > EPS_L)
			{
				const float inv_p = desirable_speed / _sqrt(pref_sq);
				pref_vel.x *= inv_p;
				pref_vel.y *= inv_p;
			}

			moving_object* self_mo = object().get_moving_object();
			const float self_radius = self_mo ? self_mo->orca_radius() : 0.35f;
			const u32 self_id = object().ID();

			thread_local moving_objects::NEAREST_MOVING s_orca_nearest_scratch;
			ai().moving_objects().nearest_moving(start_pos, kNeighborRadius, s_orca_nearest_scratch);

			orca::SOrcaNeighbor neighbors[kMaxLocalNeighbors];
			float nb_dists_sq[kMaxLocalNeighbors];
			int num_neighbors = 0;

			for (moving_object* mo : s_orca_nearest_scratch)
			{
				if (!mo || mo == self_mo)
					continue;

				const CEntityAlive& other_ea = mo->object();
				if (other_ea.ID() == self_id || other_ea.getDestroy())
					continue;

				const Fvector& other_pos3 = other_ea.Position();
				if (!orca::PassesVerticalFilter(start_pos.y, other_pos3.y))
					continue;

				const float dx = other_pos3.x - start_pos.x;
				const float dz = other_pos3.z - start_pos.z;
				const float d2 = dx * dx + dz * dz;
				if (d2 > kNeighborRadiusSq)
					continue;

				Fvector2 nb_vel = { 0.f, 0.f };
				float weight = 0.5f;

				if (!other_ea.g_Alive())
				{
					weight = 1.0f;
				}
				else
				{
					if (mo->orca_velocity_frame() + 2u >= Device.dwFrame)
					{
						nb_vel = mo->orca_velocity();
					}
					else
					{
						Fvector v3 = { 0.f, 0.f, 0.f };
						const_cast<CEntityAlive&>(other_ea).PHGetLinearVell(v3);
						if (_valid(v3.x) && _valid(v3.z))
							nb_vel.set(v3.x, v3.z);
					}

					CEntityAlive* other_mut = const_cast<CEntityAlive*>(&other_ea);
					const CAI_Stalker* other_st = other_mut->cast_stalker();
					const bool in_cover = other_st && other_st->movement().in_smart_cover();
					if (other_mut->cast_actor() ||
						nb_vel.square_magnitude() < 0.04f ||
						other_ea.animation_movement_controlled() ||
						in_cover ||
						mo->action() == moving_object::action_wait)
					{
						weight = 1.0f;
					}
				}

				orca::SOrcaNeighbor nb;
				nb.pos.set(other_pos3.x, other_pos3.z);
				nb.vel = nb_vel;
				nb.radius = mo->orca_radius();
				nb.weight = weight;
				nb.id = other_ea.ID();
				insert_orca_neighbor(neighbors, nb_dists_sq, num_neighbors, kMaxLocalNeighbors, nb, d2);
			}

			// Explicitly include Actor for stalkers only (never melee monsters so mutants can enter bite range)
			if (object().cast_stalker() != nullptr)
			{
				if (CActor* actor = Actor())
				{
					if (actor->g_Alive() && !actor->getDestroy() && actor->ID() != self_id)
					{
						const Fvector& a_pos = actor->Position();
						if (orca::PassesVerticalFilter(start_pos.y, a_pos.y))
						{
							const float dx = a_pos.x - start_pos.x;
							const float dz = a_pos.z - start_pos.z;
							const float d2 = dx * dx + dz * dz;
							if (d2 <= kNeighborRadiusSq)
							{
								Fvector a_vel3 = { 0.f, 0.f, 0.f };
								float a_radius = 0.35f;
								if (CCharacterPhysicsSupport* cps = actor->character_physics_support())
								{
									if (CPHMovementControl* amc = cps->movement())
									{
										a_vel3 = amc->GetVelocity();
										const Fbox& bb = amc->Box();
										float r = 0.5f * _max(bb.max.x - bb.min.x, bb.max.z - bb.min.z);
										if (_valid(r) && r > EPS_L)
										{
											clamp(r, 0.25f, 1.5f);
											a_radius = r;
										}
									}
								}

								orca::SOrcaNeighbor nb;
								nb.pos.set(a_pos.x, a_pos.z);
								nb.vel.set(_valid(a_vel3.x) ? a_vel3.x : 0.f, _valid(a_vel3.z) ? a_vel3.z : 0.f);
								nb.radius = a_radius;
								nb.weight = 1.0f; // Never shove player
								nb.id = actor->ID();
								insert_orca_neighbor(neighbors, nb_dists_sq, num_neighbors, kMaxLocalNeighbors, nb, d2);
							}
						}
					}
				}
			}

			if (num_neighbors > 0)
			{
				const CLevelGraph& graph = ai().level_graph();
				const u32 cur_vid = object().ai_location().level_vertex_id();

				orca::SOrcaLine wall_lines[orca::MAX_WALL_LINES];
				const int num_walls = orca::CollectWallHalfPlanes(
					graph, restrictions(), cur_vid, start_pos,
					self_radius, desirable_speed, wall_lines, orca::MAX_WALL_LINES);

				const Fvector2 self_pos = { start_pos.x, start_pos.z };
				const Fvector2 self_vel = m_orca_active ? m_orca_prev_vel : pref_vel;
				const Fvector2 v_raw = orca::ComputeOrcaVelocity(
					self_pos, self_vel, self_radius, self_id,
					pref_vel, desirable_speed,
					wall_lines, num_walls,
					neighbors, num_neighbors,
					time_delta);

				const float alpha = 1.f - expf(-time_delta * 12.f);
				Fvector2 v_out;
				if (m_orca_active)
				{
					v_out.x = m_orca_prev_vel.x + (v_raw.x - m_orca_prev_vel.x) * alpha;
					v_out.y = m_orca_prev_vel.y + (v_raw.y - m_orca_prev_vel.y) * alpha;
				}
				else
				{
					v_out = v_raw;
				}

				const float v_mag_sq = v_out.square_magnitude();
				if (v_mag_sq > desirable_speed * desirable_speed && v_mag_sq > EPS_L)
				{
					const float inv_v = desirable_speed / _sqrt(v_mag_sq);
					v_out.x *= inv_v;
					v_out.y *= inv_v;
				}

				const float max_dy = _max(0.75f, desirable_speed * time_delta * 1.5f + 0.35f);
				Fvector accepted_pos = start_pos;

				Fvector cand_full;
				cand_full.set(start_pos.x + v_out.x * time_delta, start_pos.y, start_pos.z + v_out.y * time_delta);
				if (validate_orca_candidate(graph, restrictions(), cur_vid, start_pos, max_dy, cand_full))
				{
					accepted_pos = cand_full;
				}
				else
				{
					Fvector cand_x;
					cand_x.set(start_pos.x + v_out.x * time_delta, start_pos.y, start_pos.z);
					Fvector cand_z;
					cand_z.set(start_pos.x, start_pos.y, start_pos.z + v_out.y * time_delta);

					const bool x_ok = !fis_zero(v_out.x) &&
						validate_orca_candidate(graph, restrictions(), cur_vid, start_pos, max_dy, cand_x);
					const bool z_ok = !fis_zero(v_out.y) &&
						validate_orca_candidate(graph, restrictions(), cur_vid, start_pos, max_dy, cand_z);

					if (x_ok && (!z_ok || _abs(v_out.x) >= _abs(v_out.y)))
					{
						accepted_pos = cand_x;
					}
					else if (z_ok)
					{
						accepted_pos = cand_z;
					}
					else
					{
						Fvector cand_vanilla = dest_position;
						if (validate_orca_candidate(graph, restrictions(), cur_vid, start_pos, max_dy, cand_vanilla))
							accepted_pos = cand_vanilla;
						else
							accepted_pos = start_pos;
					}
				}

				dest_position = accepted_pos;
				motion.sub(accepted_pos, start_pos);

				velocity.div(motion, time_delta);
				const float vel_mag = velocity.magnitude();
				if (vel_mag > desirable_speed && vel_mag > EPS_L)
					velocity.mul(desirable_speed / vel_mag);
				orca_steered = true;
			}
			else
			{
				m_orca_active = false;
				m_orca_yaw_active = false;
				m_orca_prev_vel = pref_vel;
				if (self_mo)
					self_mo->set_orca_velocity(pref_vel, Device.dwFrame);
			}
		}
		else
		{
			m_orca_active = false;
			m_orca_yaw_active = false;
			m_orca_prev_vel.set(0.f, 0.f);
			if (moving_object* mo = object().get_moving_object())
				mo->set_orca_velocity(Fvector2().set(0.f, 0.f), g_ai_orca_steering ? Device.dwFrame : 0u);
		}

		// Commit travel point AFTER ORCA decides accepted_pos so halted/deflected NPCs
		// never prematurely skip waypoints or falsely trigger detail().completed().
		if (!orca_steered)
		{
			if (prev_tp != current_travel_point)
				on_travel_point_change(prev_tp);
			detail().m_current_travel_point = current_travel_point;
		}
		else
		{
			const xr_vector<DetailPathManager::STravelPathPoint>& dpath = detail().path();
			u32 new_tp = prev_tp;
			const float actual_step_dist = motion.magnitude();
			if (actual_step_dist > EPS_L)
			{
				const float arrive_radius = _max(0.35f, actual_step_dist + 0.1f);
				while (new_tp + 1 < dpath.size())
				{
					const Fvector& p_cur = dpath[new_tp].position;
					const Fvector& p_next = dpath[new_tp + 1].position;
					const float dist_to_next = dest_position.distance_to(p_next);
					if (dist_to_next <= arrive_radius)
					{
						++new_tp;
						continue;
					}
					if (actual_step_dist >= dist * 0.5f && new_tp + 2 < dpath.size())
					{
						Fvector seg;
						seg.sub(p_next, p_cur);
						const float seg_len_sq = seg.square_magnitude();
						if (seg_len_sq > EPS_L)
						{
							Fvector rel;
							rel.sub(dest_position, p_cur);
							if (rel.dotproduct(seg) >= seg_len_sq &&
								dest_position.distance_to_sqr(p_cur) > seg_len_sq &&
								dest_position.distance_to_sqr(p_cur) > dist_to_next * dist_to_next)
							{
								++new_tp;
								continue;
							}
						}
					}
					break;
				}
			}
			if (prev_tp != new_tp)
				on_travel_point_change(prev_tp);
			detail().m_current_travel_point = new_tp;
		}

		if (!orca_steered)
		{
			velocity = dir_to_target;
			velocity.normalize_safe();
			if (velocity.y > 0.9f)
				velocity.y = 0.8f;
			if (velocity.y < -0.9f)
				velocity.y = -0.8f;
			velocity.normalize_safe(); //как не странно, mdir - не нормирован
			velocity.mul(desirable_speed); //*1.25f
		}

		if (!movement_control->PhysicsOnlyMode())
			movement_control->SetCharacterVelocity(velocity);

		if (DBG_PH_MOVE_CONDITIONS(
			ph_dbg_draw_mask.test(phDbgNeverUseAiPhMove)||!ph_dbg_draw_mask.test(phDbgAlwaysUseAiPhMove)&&)!(
			m_nearest_objects.empty()))
		{
			//  физ. объект

			if (DBG_PH_MOVE_CONDITIONS(!ph_dbg_draw_mask.test(phDbgNeverUseAiPhMove)&&) !movement_control->TryPosition(
				dest_position))
			{
				movement_control->GetPosition(dest_position);
				movement_control->Calculate(detail().path(), desirable_speed, detail().m_current_travel_point,
				                            precision);

				// проверка на хит
				apply_collision_hit(movement_control);
			}
			else
			{
				DBG_PH_MOVE_CONDITIONS(
					if(ph_dbg_draw_mask.test(phDbgNeverUseAiPhMove)){movement_control->SetPosition(dest_position);
					movement_control->DisableCharacter();})
				movement_control->b_exect_position = true;
			}
			movement_control->GetPosition(dest_position);
		}
		else
		{
			//DBG_PH_MOVE_CONDITIONS( if(ph_dbg_draw_mask.test(phDbgNeverUseAiPhMove)){movement_control->SetPosition(dest_position);movement_control->DisableCharacter();})
			movement_control->SetPosition(dest_position);
			movement_control->DisableCharacter();
			movement_control->b_exect_position = true;
		}
		/*
		} else { // есть физ. объекты
	
			movement_control->Calculate				(detail().path(), desirable_speed, detail().m_current_travel_point, precision);
			movement_control->GetPosition			(dest_position);
			
			// проверка на хит
			apply_collision_hit						(movement_control);
		}
			*/

		// установить скорость & record post-physics ORCA state
		if (orca_steered)
		{
			Fvector actual_disp;
			actual_disp.sub(dest_position, start_pos);
			const float real_speed = actual_disp.magnitude() / time_delta;
			m_speed = _min(desirable_speed, real_speed);

			Fvector2 actual_vel;
			actual_vel.set(actual_disp.x / time_delta, actual_disp.z / time_delta);
			const float av_sq = actual_vel.square_magnitude();
			if (av_sq > desirable_speed * desirable_speed && av_sq > EPS_L)
			{
				const float inv_av = desirable_speed / _sqrt(av_sq);
				actual_vel.x *= inv_av;
				actual_vel.y *= inv_av;
			}

			m_orca_prev_vel = actual_vel;
			m_orca_active = true;
			if (moving_object* mo = object().get_moving_object())
				mo->set_orca_velocity(actual_vel, Device.dwFrame);

			m_orca_yaw_active = false;
			const float acc_speed = actual_vel.magnitude();
			if (acc_speed > 0.25f)
			{
				Fvector2 steer_n = { actual_vel.x / acc_speed, actual_vel.y / acc_speed };
				Fvector2 path_n = { dir_to_target.x, dir_to_target.z };
				const float path_mag = path_n.magnitude();
				if (path_mag > EPS_L)
				{
					path_n.x /= path_mag;
					path_n.y /= path_mag;
					// cos(5 deg ~= 0.08727 rad) ~= 0.99619f
					if (steer_n.dotproduct(path_n) < 0.99619f)
					{
						m_orca_steer_dir = steer_n;
						m_orca_yaw_active = true;
					}
				}
			}
		}
		else
		{
			float real_motion = motion.magnitude() + desirable_dist - dist;
			float real_speed = real_motion / time_delta;

			m_speed = 0.5f * desirable_speed + 0.5f * real_speed;
		}


		// Физика устанавливает позицию в соответствии с нулевой скоростью 
		if (detail().completed(dest_position, true))
		{
			if (!movement_control->PhysicsOnlyMode())
			{
				Fvector velocity = {0.f, 0.f, 0.f};
				movement_control->SetVelocity(velocity);
				m_speed = 0.f;
				m_orca_active = false;
				m_orca_yaw_active = false;
				m_orca_prev_vel.set(0.f, 0.f);
				if (moving_object* mo = object().get_moving_object())
					mo->set_orca_velocity(Fvector2().set(0.f, 0.f), g_ai_orca_steering ? Device.dwFrame : 0u);
			}
		}

		Device.Statistic->Physics.End();

	STOP_PROFILE
}
