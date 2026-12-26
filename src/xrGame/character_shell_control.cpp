#include "stdafx.h"

#include "character_shell_control.h"

#include "../Include/xrRender/Kinematics.h"
#include "../xrEngine/bone.h"

//#include "Physics.h"
#include "../xrphysics/ExtendedGeom.h"
#include "../3rd party/ode/include/ode/mass.h"
#include "../xrphysics/PhysicsShell.h"
//#include "hit.h"
#include "level.h"
#include "CustomZone.h"

#ifdef DEBUG
extern	BOOL death_anim_debug;
#endif // DEBUG

BOOL g_ph_active_ragdoll = TRUE;

namespace
{
	// Convert X-Ray Fmatrix (row-vector basis: v_world = M.transform_dir(v_local))
	// to a unit right-handed quaternion matching ODE's dQfromR / dBodyGetAngularVel convention.
	// Uses Shepperd's method directly on R = M^T to avoid X-Ray Fquaternion::set(M) transpose & branch bugs.
	IC Fquaternion QuatFromXFormRH(const Fmatrix& M)
	{
		const float r00 = M._11, r01 = M._21, r02 = M._31;
		const float r10 = M._12, r11 = M._22, r12 = M._32;
		const float r20 = M._13, r21 = M._23, r22 = M._33;

		Fquaternion q;
		const float trace = r00 + r11 + r22;
		if (trace > 0.f)
		{
			const float s = _sqrt(trace + 1.f) * 2.f;
			const float inv_s = 1.f / s;
			q.w = 0.25f * s;
			q.x = (r21 - r12) * inv_s;
			q.y = (r02 - r20) * inv_s;
			q.z = (r10 - r01) * inv_s;
		}
		else if (r00 > r11 && r00 > r22)
		{
			const float s = _sqrt(_max(1.f + r00 - r11 - r22, EPS_S)) * 2.f;
			const float inv_s = 1.f / s;
			q.w = (r21 - r12) * inv_s;
			q.x = 0.25f * s;
			q.y = (r01 + r10) * inv_s;
			q.z = (r02 + r20) * inv_s;
		}
		else if (r11 > r22)
		{
			const float s = _sqrt(_max(1.f + r11 - r00 - r22, EPS_S)) * 2.f;
			const float inv_s = 1.f / s;
			q.w = (r02 - r20) * inv_s;
			q.x = (r01 + r10) * inv_s;
			q.y = 0.25f * s;
			q.z = (r12 + r21) * inv_s;
		}
		else
		{
			const float s = _sqrt(_max(1.f + r22 - r00 - r11, EPS_S)) * 2.f;
			const float inv_s = 1.f / s;
			q.w = (r10 - r01) * inv_s;
			q.x = (r02 + r20) * inv_s;
			q.y = (r12 + r21) * inv_s;
			q.z = 0.25f * s;
		}

		const float mag_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
		if (!_valid(mag_sq) || mag_sq <= EPS_S)
		{
			q.identity();
			return q;
		}
		const float inv_mag = 1.f / _sqrt(mag_sq);
		q.w *= inv_mag;
		q.x *= inv_mag;
		q.y *= inv_mag;
		q.z *= inv_mag;
		return q;
	}

	IC void ClampVectorLen(Fvector& v, float max_len)
	{
		const float sq = v.square_magnitude();
		if (sq > max_len * max_len)
		{
			const float len = _sqrt(sq);
			if (len > EPS_S)
				v.mul(max_len / len);
		}
	}

	IC float ComputeInertiaRatio(CPhysicsElement* P, CPhysicsElement* C)
	{
		dMass* dmP = P->getMassTensor();
		dMass* dmC = C->getMassTensor();
		if (dmP && dmC)
		{
			const float trP = dmP->I[0] + dmP->I[5] + dmP->I[10];
			const float trC = dmC->I[0] + dmC->I[5] + dmC->I[10];
			if (_valid(trP) && _valid(trC) && trP > 1e-4f && trC > 1e-4f)
				return clampr(trC / trP, 0.05f, 1.0f);
		}
		const float mP = P->getMass();
		const float mC = C->getMass();
		if (_valid(mP) && _valid(mC) && mC > 0.f)
			return clampr(mC / _max(mP, 0.5f), 0.05f, 1.0f);
		return 0.5f;
	}

	IC bool ContainsTokenCI(const char* haystack, const char* needle)
	{
		if (!haystack || !needle || !*needle)
			return false;
		for (const char* h = haystack; *h; ++h)
		{
			const char* p = h;
			const char* n = needle;
			while (*p && *n)
			{
				char ch = *p;
				if (ch >= 'A' && ch <= 'Z')
					ch = char(ch - 'A' + 'a');
				if (ch != *n)
					break;
				++p;
				++n;
			}
			if (!*n)
				return true;
		}
		return false;
	}

	IC float ComputeJointMotorStrength(IKinematics* K, u16 bone_id)
	{
		if (!K || bone_id == BI_NONE || bone_id >= K->LL_BoneCount())
			return 1.0f;
		const char* bname = K->LL_GetData(bone_id).name.c_str();
		if (!bname)
			return 1.0f;
		if (ContainsTokenCI(bname, "head") ||
			ContainsTokenCI(bname, "neck") ||
			ContainsTokenCI(bname, "hand") ||
			ContainsTokenCI(bname, "forearm") ||
			ContainsTokenCI(bname, "foot"))
		{
			return 0.75f;
		}
		if (ContainsTokenCI(bname, "spine") ||
			ContainsTokenCI(bname, "pelvis") ||
			ContainsTokenCI(bname, "thigh") ||
			ContainsTokenCI(bname, "calf"))
		{
			return 1.15f;
		}
		return 1.0f;
	}
}

character_shell_control::character_shell_control():
	m_shot_up_factor(0.f),
	m_after_death_velocity_factor(1.f),
	m_was_wounded(false),
	m_Pred_Time(0.0),
	m_stuck_time(0.f),
	m_stuck_anchor_init(false),
	m_stuck_damped(false),
	m_death_elapsed(kMuscleDecaySec),
	m_ragdoll_started(false),
	m_pose_captured(false),
	m_fatal_bone(BI_NONE),
	m_fatal_impulse(0.f)
{
	m_stuck_anchor.set(0.f, 0.f, 0.f);
}

void character_shell_control::reset_active_ragdoll()
{
	m_death_elapsed = 0.f;
	m_ragdoll_started = false;
	m_pose_captured = false;
	m_fatal_bone = BI_NONE;
	m_fatal_impulse = 0.f;
	m_active_joints.clear();
}

void character_shell_control::expire_active_ragdoll()
{
	m_death_elapsed = kMuscleDecaySec;
	m_ragdoll_started = false;
	m_pose_captured = false;
	m_fatal_bone = BI_NONE;
	m_fatal_impulse = 0.f;
	m_active_joints.clear();
}

void character_shell_control::CaptureTargetPose(CPhysicsShell* sh, IKinematics* K)
{
	m_active_joints.clear();
	m_pose_captured = false;
	if (!sh || !sh->isActive())
		return;

	IKinematics* kin = K ? K : sh->PKinematics();
	const u16 joint_count = sh->get_JointsNumber();
	m_active_joints.resize(joint_count);

	for (u16 j = 0; j < joint_count; ++j)
	{
		SActiveRagdollJoint& entry = m_active_joints[j];
		entry.q_target.identity();
		entry.bone_id = BI_NONE;
		entry.weakness = 0.f;
		entry.hold_time = 0.f;
		entry.strength = 1.0f;
		entry.valid = false;

		CPhysicsJoint* joint = sh->get_JointByStoreOrder(j);
		if (!joint)
			continue;

		entry.bone_id = joint->BoneID();
		entry.strength = ComputeJointMotorStrength(kin, entry.bone_id);

		CPhysicsElement* P = joint->PFirst_element();
		CPhysicsElement* C = joint->PSecond_element();
		if (!P || !C || !P->isActive() || !C->isActive())
			continue;

		Fmatrix mP, mC;
		P->GetGlobalTransformDynamic(&mP);
		C->GetGlobalTransformDynamic(&mC);
		if (!_valid(mP) || !_valid(mC))
			continue;

		const Fquaternion qP = QuatFromXFormRH(mP);
		const Fquaternion qC = QuatFromXFormRH(mC);
		Fquaternion qP_inv;
		qP_inv.inverse(qP);

		Fquaternion q_rel;
		q_rel.mul(qP_inv, qC);
		q_rel.normalize();
		if (!_valid(q_rel))
			continue;

		entry.q_target = q_rel;
		entry.valid = true;
	}

	m_pose_captured = true;

	if (m_fatal_bone != BI_NONE)
		ApplyHitWeakening(kin, m_fatal_bone, m_fatal_impulse);
}

void character_shell_control::ApplyHitWeakening(IKinematics* K, u16 hit_bone, float hit_impulse)
{
	if (!K || hit_bone == BI_NONE || m_active_joints.empty())
		return;

	const u16 bone_count = K->LL_BoneCount();
	if (bone_count == 0 || hit_bone >= bone_count)
		return;

	const float clamped_impulse = (_valid(hit_impulse) && hit_impulse > 0.f) ? hit_impulse : 0.f;
	const float hold = clampr(clamped_impulse / 160.f, 0.f, 0.7f);

	xr_vector<float> bone_weak;
	bone_weak.assign(bone_count, 0.f);
	xr_vector<u8> visited;
	visited.assign(bone_count, 0);
	xr_vector<u16> stack;
	stack.reserve(16);

	// 1. Struck bone and all descendants go limp (u = 0.95 -> strength multiplier 0.05)
	stack.push_back(hit_bone);
	visited[hit_bone] = 1;
	while (!stack.empty())
	{
		const u16 b = stack.back();
		stack.pop_back();
		bone_weak[b] = 0.95f;

		const IBoneData& bd = K->GetBoneData(b);
		const u16 num_children = bd.GetNumChildren();
		for (u16 i = 0; i < num_children; ++i)
		{
			const u16 ch = bd.GetChild(i).GetSelfID();
			if (ch < bone_count && !visited[ch])
			{
				visited[ch] = 1;
				stack.push_back(ch);
			}
		}
	}

	// 2. Non-root ancestors up the chain decay by 0.6^depth
	const u16 root_bone = K->LL_GetBoneRoot();
	u16 anc = K->GetBoneData(hit_bone).GetParentID();
	u32 depth = 1;
	while (anc != BI_NONE && anc < bone_count && depth <= bone_count)
	{
		const u16 anc_parent = K->GetBoneData(anc).GetParentID();
		if (anc == root_bone || anc_parent == BI_NONE)
			break;
		const float w = clampr(powf(0.6f, float(depth)), 0.f, 0.95f);
		if (w > bone_weak[anc])
			bone_weak[anc] = w;
		anc = anc_parent;
		++depth;
	}

	// 3. Apply weakening and hold duration to active joints
	for (SActiveRagdollJoint& j : m_active_joints)
	{
		if (!j.valid || j.bone_id >= bone_count)
			continue;
		const float w = bone_weak[j.bone_id];
		if (w > 0.f)
		{
			if (w > j.weakness)
				j.weakness = w;
			if (hold > j.hold_time)
				j.hold_time = hold;
		}
	}
}

void character_shell_control::OnShellActivated(CPhysicsShell* sh, IKinematics* K, u16 fatal_bone, float hit_impulse)
{
	m_fatal_bone = fatal_bone;
	m_fatal_impulse = (_valid(hit_impulse) && hit_impulse > 0.f) ? hit_impulse : 0.f;
	m_pose_captured = false;
	m_active_joints.clear();

	if (!g_ph_active_ragdoll || !sh || m_death_elapsed >= kMuscleDecaySec)
		return;

	if (sh->isActive() && sh->isEnabled())
		CaptureTargetPose(sh, K);
}

void character_shell_control::OnPostDeathHit(IKinematics* K, u16 hit_bone, float hit_impulse)
{
	if (!g_ph_active_ragdoll || hit_bone == BI_NONE || m_death_elapsed >= kMuscleDecaySec)
		return;

	const float clamped_impulse = (_valid(hit_impulse) && hit_impulse > 0.f) ? hit_impulse : 0.f;
	if (m_pose_captured)
	{
		ApplyHitWeakening(K, hit_bone, clamped_impulse);
	}
	else
	{
		if (m_fatal_bone == BI_NONE || clamped_impulse >= m_fatal_impulse)
			m_fatal_bone = hit_bone;
		m_fatal_impulse = _max(m_fatal_impulse, clamped_impulse);
	}
}

void character_shell_control::ApplyActiveRagdollMotors(CPhysicsShell* sh, float tone, float dt)
{
	if (!sh || m_active_joints.empty() || tone <= 0.01f || dt <= 0.f)
		return;

	const u16 joint_count = sh->get_JointsNumber();
	if (joint_count != m_active_joints.size())
	{
		// Shell topology changed (e.g. breakable fracture); discard stale joint table safely
		m_active_joints.clear();
		m_pose_captured = false;
		return;
	}

	// CPHElement's default_w_limit is 9.8174770f rad/s for character ragdolls; keep angular motor
	// impulses strictly inside it via a shared scale t in [0,1] so both bodies preserve exact 1:ratio
	// Newton 3rd-law counter-reaction without per-body clipping or DEBUG log spam.
	constexpr float kRagdollWCap = 9.81f;
	constexpr float kRagdollWCapSq = kRagdollWCap * kRagdollWCap;
	auto maxScaleWithinCap = [&](const Fvector& v0, const Fvector& dv) -> float
	{
		Fvector v1;
		v1.add(v0, dv);
		if (v1.square_magnitude() <= kRagdollWCapSq)
			return 1.f;
		const float a = dv.square_magnitude();
		if (a <= EPS_S)
			return 1.f;
		const float b = v0.dotproduct(dv);
		const float c = v0.square_magnitude() - kRagdollWCapSq;
		if (c <= 0.f)
		{
			const float disc = _max(0.f, b * b - a * c);
			return clampr((-b + _sqrt(disc)) / a, 0.f, 1.f);
		}
		return (b < 0.f) ? clampr(-b / a, 0.f, 1.f) : 0.f;
	};

	for (u16 j = 0; j < joint_count; ++j)
	{
		SActiveRagdollJoint& entry = m_active_joints[j];

		// Advance hit-weakening hold timer and linear recovery (0.7 / s)
		float rec_dt = dt;
		if (entry.hold_time > 0.f)
		{
			if (rec_dt <= entry.hold_time)
			{
				entry.hold_time -= rec_dt;
				rec_dt = 0.f;
			}
			else
			{
				rec_dt -= entry.hold_time;
				entry.hold_time = 0.f;
			}
		}
		if (rec_dt > 0.f && entry.weakness > 0.f)
			entry.weakness = _max(0.f, entry.weakness - 0.7f * rec_dt);

		if (!entry.valid)
			continue;

		CPhysicsJoint* joint = sh->get_JointByStoreOrder(j);
		if (!joint || !joint->bActive || joint->BoneID() != entry.bone_id)
			continue;

		CPhysicsElement* P = joint->PFirst_element();
		CPhysicsElement* C = joint->PSecond_element();
		if (!P || !C || !P->isActive() || !C->isActive() || !P->isEnabled() || !C->isEnabled() || P->isFixed() || C->isFixed())
			continue;

		Fmatrix mP, mC;
		P->GetGlobalTransformDynamic(&mP);
		C->GetGlobalTransformDynamic(&mC);
		if (!_valid(mP) || !_valid(mC))
			continue;

		const Fquaternion qP = QuatFromXFormRH(mP);
		const Fquaternion qC = QuatFromXFormRH(mC);
		Fquaternion qP_inv;
		qP_inv.inverse(qP);

		Fquaternion q_cur;
		q_cur.mul(qP_inv, qC);
		q_cur.normalize();
		if (!_valid(q_cur))
			continue;

		Fquaternion q_cur_inv;
		q_cur_inv.inverse(q_cur);
		Fquaternion q_err;
		q_err.mul(entry.q_target, q_cur_inv);
		if (!_valid(q_err))
			continue;

		// Enforce shortest-arc rotation
		if (q_err.w < 0.f)
		{
			q_err.w = -q_err.w;
			q_err.x = -q_err.x;
			q_err.y = -q_err.y;
			q_err.z = -q_err.z;
		}

		const float v_sq = q_err.x * q_err.x + q_err.y * q_err.y + q_err.z * q_err.z;
		const float v_len = _sqrt(v_sq);
		if (!_valid(v_len) || v_len <= 1e-5f)
			continue;

		const float theta = 2.f * atan2f(v_len, q_err.w);
		if (!_valid(theta) || theta < 0.01f)
			continue;

		Fvector axis_local;
		const float inv_v = 1.f / v_len;
		axis_local.set(q_err.x * inv_v, q_err.y * inv_v, q_err.z * inv_v);

		Fvector axis_world;
		mP.transform_dir(axis_world, axis_local);
		const float ax_sq = axis_world.square_magnitude();
		if (!_valid(ax_sq) || ax_sq <= EPS_S)
			continue;
		axis_world.mul(1.f / _sqrt(ax_sq));

		const float m = clampr(1.f - entry.weakness, 0.f, 1.f);
		if (m <= EPS_S)
			continue;

		Fvector omega_parent, omega_child;
		P->get_AngularVel(omega_parent);
		C->get_AngularVel(omega_child);
		if (!_valid(omega_parent) || !_valid(omega_child))
			continue;

		const float ratio = ComputeInertiaRatio(P, C);
		// Exact shared-impulse analytical damping: (1 + ratio) * k_eff = 1 - exp(-dt * 12 * (1 + ratio)) in (0, 1),
		// eliminating single-step overshoot/ringing on equal-inertia joints even at low-FPS dt = 0.1s hitches.
		const float k_eff = (1.f - expf(-dt * 12.f * (1.f + ratio))) / (1.f + ratio);
		if (!_valid(k_eff) || k_eff <= 0.f)
			continue;

		Fvector omega_want;
		omega_want.mad(omega_parent, axis_world, theta * 13.0f * tone * entry.strength * m);

		Fvector d_omega;
		d_omega.sub(omega_want, omega_child);
		d_omega.mul(k_eff);
		ClampVectorLen(d_omega, 25.0f);

		Fvector d_omega_parent;
		d_omega_parent.mul(d_omega, -ratio);
		const float shared_t = _min(
			maxScaleWithinCap(omega_child, d_omega),
			maxScaleWithinCap(omega_parent, d_omega_parent));
		if (shared_t <= EPS_S)
			continue;

		Fvector omega_child_new, omega_parent_new;
		omega_child_new.mad(omega_child, d_omega, shared_t);
		omega_parent_new.mad(omega_parent, d_omega_parent, shared_t);

		ClampVectorLen(omega_child_new, kRagdollWCap);
		ClampVectorLen(omega_parent_new, kRagdollWCap);

		if (_valid(omega_child_new) && _valid(omega_parent_new))
		{
			C->set_AngularVel(omega_child_new);
			P->set_AngularVel(omega_parent_new);
		}
	}
}

void character_shell_control::Load(LPCSTR section)
{
	expire_active_ragdoll();
	skel_airr_ang_factor = pSettings->r_float(section, "ph_skeleton_airr_ang_factor");
	skel_airr_lin_factor = pSettings->r_float(section, "ph_skeleton_airr_lin_factor");
	hinge_force_factor1 = pSettings->r_float(section, "ph_skeleton_hinger_factor1");
	skel_ddelay = pSettings->r_float(section, "ph_skeleton_ddelay");
	skel_remain_time = skel_ddelay;
	skel_fatal_impulse_factor = pSettings->r_float(section, "ph_skel_fatal_impulse_factor");
	skeleton_skin_ddelay = pSettings->r_float(section, "ph_skeleton_skin_ddelay");
	skeleton_skin_remain_time = skeleton_skin_ddelay;
	//gray_wolf>Читаем из ltx параметры для поддержки изменяющегося трения у персонажей во время смерти
	//gray_wolf<
	skeleton_skin_friction_start = pSettings->r_float(section, "ph_skeleton_skin_friction_start");
	skeleton_skin_friction_end = pSettings->r_float(section, "ph_skeleton_skin_friction_end");
	character_have_wounded_state = pSettings->r_bool(section, "ph_character_have_wounded_state");
	skeleton_skin_ddelay_after_wound = pSettings->r_float(section, "ph_skeleton_skin_ddelay_after_wound");
	skeleton_skin_remain_time_after_wound = skeleton_skin_ddelay_after_wound;
	pelvis_factor_low_pose_detect = pSettings->r_float(section, "ph_pelvis_factor_low_pose_detect");
	if (pSettings->line_exist(section, "ph_skel_shot_up_factor")) m_shot_up_factor = pSettings->r_float(
		section, "ph_skel_shot_up_factor");
	if (pSettings->line_exist(section, "ph_after_death_velocity_factor")) m_after_death_velocity_factor = pSettings->
		r_float(section, "ph_after_death_velocity_factor");
}

void character_shell_control::set_kill_hit(SHit& H) const
{
	Fvector& dir = H.dir;
	if (!fis_zero(m_shot_up_factor) && H.type() != ALife::eHitTypeExplosion)
	{
		dir.y += m_shot_up_factor;
		dir.normalize();
	}
}

void character_shell_control::set_fatal_impulse(SHit& H) const
{
	if (!m_was_wounded)
	{
		H.impulse *= (H.type() == ALife::eHitTypeExplosion ? 1.f : skel_fatal_impulse_factor);
	}
}

void OnCharacterContactInDeath(bool& do_colide, bool bo1, dContact& c, SGameMtl* /*material_1*/,
                               SGameMtl* /*material_2*/)
{
	dSurfaceParameters& surface = c.surface;
	character_shell_control* l_character_physic_support = 0;
	if (bo1)
	{
		l_character_physic_support = (character_shell_control*)PHRetrieveGeomUserData(c.geom.g1)->callback_data;
	}
	else
	{
		l_character_physic_support = (character_shell_control*)PHRetrieveGeomUserData(c.geom.g2)->callback_data;
	}

	surface.mu = l_character_physic_support->curr_skin_friction_in_death();
}

void character_shell_control::set_start_shell_params(CPhysicsShell* sh) const
{
	sh->SetAirResistance(skel_airr_lin_factor, skel_airr_ang_factor);
	sh->add_ObjectContactCallback(OnCharacterContactInDeath);
	sh->set_CallbackData((void*)this);
}

void character_shell_control::apply_start_velocity_factor(CObject* who, Fvector& velocity) const
{
	velocity.mul(1.3f);
	velocity.mul(1.25f * m_after_death_velocity_factor);
	//set shell params
	if (!smart_cast<CCustomZone*>(who))
	{
		velocity.mul(1.25f * m_after_death_velocity_factor);
	}
}

void character_shell_control::TestForWounded(const Fmatrix& xform, IKinematics* CKA)
{
	m_was_wounded = false;
	if (!character_have_wounded_state)
	{
		return;
	}

	//IKinematics* CKA=smart_cast<IKinematics*>(m_EntityAlife.Visual());
	CKA->CalculateBones();
	CBoneInstance CBI = CKA->LL_GetBoneInstance(CKA->LL_BoneID("bip01_pelvis"));
	Fmatrix position_matrix;
	position_matrix.mul(xform, CBI.mTransform);

	xrXRC xrc;
	xrc.ray_options(0);
	xrc.ray_query(Level().ObjectSpace.GetStaticModel(), position_matrix.c, Fvector().set(0.0f, -1.0f, 0.0f),
	              pelvis_factor_low_pose_detect);

	if (xrc.r_count())
	{
		m_was_wounded = true;
	}
#ifdef	DEBUG
		if( death_anim_debug )
		{
			Msg( "death anim: test for wounded %s ", m_was_wounded ? "true" : "false" );
			
		}
#endif
};

void character_shell_control::CalculateTimeDelta()
{
	if (m_Pred_Time == 0.0)
	{
		m_time_delta = 0;
	}
	else
	{
		m_time_delta = Device.fTimeGlobal - m_Pred_Time;
	}
	m_Pred_Time = Device.fTimeGlobal;
};

void character_shell_control::UpdateFrictionAndJointResistanse(CPhysicsShell* sh)
{
	if (!sh)
		return;

	//Преобразование skel_ddelay из кадров в секунды и линейное нарастание сопротивления в джоинтах со временем от момента смерти 

	if (skel_remain_time != 0)
	{
		skel_remain_time -= m_time_delta;
	};
	if (skel_remain_time < 0)
	{
		skel_remain_time = 0;
	};

	float curr_joint_resistance = (skel_ddelay > EPS)
		? (hinge_force_factor1 - (skel_remain_time * hinge_force_factor1) / skel_ddelay)
		: hinge_force_factor1;

	float active_tone = 0.f;
	float motor_dt = 0.f;

	if (m_death_elapsed < kMuscleDecaySec)
	{
		const bool shell_active_enabled = sh->isActive() && sh->isEnabled();
		if (shell_active_enabled)
			m_ragdoll_started = true;

		if (m_ragdoll_started && m_time_delta > 0.f && m_time_delta < 0.5f)
		{
			motor_dt = _min(m_time_delta, 0.1f);
			m_death_elapsed += m_time_delta;
		}

		if (g_ph_active_ragdoll && shell_active_enabled && m_death_elapsed < kMuscleDecaySec)
		{
			if (!m_pose_captured)
				CaptureTargetPose(sh, sh->PKinematics());

			const float s = clampr(1.f - (m_death_elapsed / kMuscleDecaySec), 0.f, 1.f);
			active_tone = s * s * (3.f - 2.f * s) * (m_was_wounded ? 0.45f : 1.0f);
			// Moderated joint resistance boost so hinge damping supports angular motors without locking hinges
			const float active_resist = _max(hinge_force_factor1, 1.0f) * 1.75f * active_tone;
			curr_joint_resistance += active_resist;
		}
		else if ((!g_ph_active_ragdoll || m_death_elapsed >= kMuscleDecaySec) && !m_active_joints.empty())
		{
			m_active_joints.clear();
			m_pose_captured = false;
		}
	}
	else if (!m_active_joints.empty())
	{
		m_active_joints.clear();
		m_pose_captured = false;
	}

	sh->set_JointResistance(curr_joint_resistance);

	if (g_ph_active_ragdoll && active_tone > 0.01f && motor_dt > 0.f && sh->isActive() && sh->isEnabled())
	{
		ApplyActiveRagdollMotors(sh, active_tone, motor_dt);
	}


	if (skeleton_skin_remain_time != 0)
	{
		skeleton_skin_remain_time -= m_time_delta;
	}
	if (skeleton_skin_remain_time < 0)
	{
		skeleton_skin_remain_time = 0;
	}

	if (skeleton_skin_remain_time_after_wound != 0)
	{
		skeleton_skin_remain_time_after_wound -= m_time_delta;
	};
	if (skeleton_skin_remain_time_after_wound < 0)
	{
		skeleton_skin_remain_time_after_wound = 0;
	};

	float ddelay, remain;
	if (m_was_wounded)
	{
		ddelay = skeleton_skin_ddelay_after_wound;
		remain = skeleton_skin_remain_time_after_wound;
	}
	else
	{
		ddelay = skeleton_skin_ddelay;
		remain = skeleton_skin_remain_time;
	}

	m_curr_skin_friction_in_death = skeleton_skin_friction_end +
		(remain / ddelay) * (skeleton_skin_friction_start - skeleton_skin_friction_end);

	// Stuck ragdoll watchdog: if an active corpse shell stays trapped in roughly the same spot
	// (e.g. wedged in a room corner on reload) for >3.5s, boost damping, and force-sleep after 6s.
	if (sh && sh->isActive() && sh->isEnabled() && m_time_delta > 0.f && m_time_delta < 0.5f)
	{
		Fvector pos;
		sh->GetGlobalPositionDynamic(&pos);
		if (!m_stuck_anchor_init || pos.distance_to_sqr(m_stuck_anchor) > 0.25f * 0.25f)
		{
			m_stuck_anchor = pos;
			m_stuck_anchor_init = true;
			m_stuck_time = 0.f;
			if (m_stuck_damped)
			{
				sh->SetAirResistance(skel_airr_lin_factor, skel_airr_ang_factor);
				m_stuck_damped = false;
			}
		}
		else
		{
			m_stuck_time += m_time_delta;
			if (m_stuck_time > 6.0f)
			{
				const Fvector zero = { 0.f, 0.f, 0.f };
				sh->set_LinearVel(zero);
				sh->set_AngularVel(zero);
				sh->Disable();
				expire_active_ragdoll();
				m_stuck_time = 0.f;
				m_stuck_anchor_init = false;
			}
			else if (m_stuck_time > 3.5f && !m_stuck_damped)
			{
				sh->SetAirResistance(_max(skel_airr_lin_factor, 0.5f) * 8.f, _max(skel_airr_ang_factor, 0.5f) * 8.f);
				m_stuck_damped = true;
			}
		}
	}
	else
	{
		m_stuck_time = 0.f;
		m_stuck_anchor_init = false;
		if (m_stuck_damped && sh && sh->isActive())
		{
			sh->SetAirResistance(skel_airr_lin_factor, skel_airr_ang_factor);
			m_stuck_damped = false;
		}
	}
};
