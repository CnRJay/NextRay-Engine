//---------------------------------------------------------------------------
#include 	"stdafx.h"
#pragma hdrstop

#include 	"SkeletonCustom.h"

#include "../../xrCore/profiler.h"
#include "../../xrCore/xrSIMD.h"

extern int psSkeletonUpdate;

#ifdef DEBUG
void check_kinematics(CKinematics* _k, LPCSTR s);
#endif

extern float IK_CALC_DIST;
extern float IK_ALWAYS_CALC_DIST;
extern float IK_CALC_SSA;
extern ENGINE_API BOOL g_bootComplete;
extern int ps_r__anim_lod;
BOOL r_optimize_calculate_bones = TRUE;

class IRenderable;

// skeleton updates running on this thread, bone callbacks can query other skeletons
static thread_local u32 s_calc_depth = 0;

void CKinematics::CalculateBones(BOOL bForceExact)
{
	PROF_EVENT("CKinematics::CalculateBones", PROF_CAT(Animation));
	// early out.
	// check if the info is still relevant
	// skip all the computations - assume nothing changes in a small period of time :)
	if (RDEVICE.dwTimeGlobal == UCalc_Time) // early out for "fast" update
	{
		// another thread is still writing this pose, wait for it
		// never wait from inside another skeleton's update, two of them could wait on each other
		if (UCalc_Busy.load(std::memory_order_acquire) && !s_calc_depth)
			xrCriticalSectionGuard g(UCalc_Mutex);
		return;
	}

	// Fast-path when this frame was already deferred by LOD/offscreen throttling.
	// Avoids re-entering OnCalculateBones() or taking UCalc_Mutex on repeat calls within the same frame.
	if (!bForceExact && r_optimize_calculate_bones && UCalc_SkipFrame.load(std::memory_order_relaxed) == RDEVICE.dwFrame)
		return;

	// Reduce calculate bones updates when the object is far away, tiny on screen, or outside frustum.
	// Explicit bForceExact callers (ragdolls, CopyBonesFrom, attachments, scripts, hitreg) are NEVER throttled.
	float update_rate_k = 1.f;
	bool throttle = false;

#ifdef OPTIMIZE_CALCULATE_BONES
	if (!bForceExact && g_bootComplete && r_optimize_calculate_bones)
	{
		ISpatialShared sp;
		{
			xrCriticalSectionGuard g(UCalc_Mutex);
			sp = spatialParent;
		}

		if (sp && sp->canOptimizeCalculateBones)
		{
			const Fsphere sphere = sp->spatial.sphere;
			const auto& bv = RDEVICE.m_bones_view;

			const float dist = bv.cam_pos.distance_to(sphere.P);
			const float perceived_dist = dist * bv.tan_half_fov;

			Fvector4 v_res1, v_res2;
			bv.full_transform.transform(v_res1, sphere.P);
			bv.full_transform.transform(v_res2, Fvector(sphere.P).mad(bv.cam_right, sphere.R));
			const float ssa = v_res1.sub(v_res2).magnitude();

			const float ssa_k = (ssa > EPS_S) ? (IK_CALC_SSA / ssa) : 10.f;
			update_rate_k = clampr(ssa_k, 1.f, 10.f);

			// Visibility check against snapshotted main frustum
			bool visibleCheck = (perceived_dist < IK_ALWAYS_CALC_DIST) || bv.frustum.testSphere_dirty(sphere.P, sphere.R);

			// Screen space area check
			bool lowSSA = (ssa < IK_CALC_SSA);

			// Check True PIP scope viewport when active so scoped targets stay smooth at full rate
			bool svp_visible = false;
			if (bv.svp_valid)
			{
				const float svp_perceived_dist = bv.svp_cam_pos.distance_to(sphere.P) * bv.svp_tan_half_fov;
				svp_visible = (svp_perceived_dist < IK_ALWAYS_CALC_DIST) || bv.svp_frustum.testSphere_dirty(sphere.P, sphere.R);
				if (svp_visible)
				{
					visibleCheck = true;
					Fvector4 svp_res1, svp_res2;
					bv.svp_full_transform.transform(svp_res1, sphere.P);
					bv.svp_full_transform.transform(svp_res2, Fvector(sphere.P).mad(bv.svp_cam_right, sphere.R));
					const float svp_ssa = svp_res1.sub(svp_res2).magnitude();

					if (svp_ssa >= IK_CALC_SSA)
					{
						lowSSA = false;
						update_rate_k = 1.f;
					}
					else
					{
						const float svp_ssa_k = (svp_ssa > EPS_S) ? (IK_CALC_SSA / svp_ssa) : 10.f;
						update_rate_k = _min(update_rate_k, clampr(svp_ssa_k, 1.f, 10.f));
					}
				}
			}

			if (!visibleCheck)
			{
				throttle = true;
				update_rate_k = _max(2.f, update_rate_k);
				if (ps_r__anim_lod && perceived_dist > 40.f)
					update_rate_k = _max(6.f, update_rate_k);
			}
			else if (lowSSA)
			{
				throttle = true;
			}
			else if (ps_r__anim_lod && !svp_visible)
			{
				// Distance-tiered animation LOD for far NPCs/mutants (keeps close & scoped targets at full FPS)
				if (perceived_dist > 100.f)
				{
					throttle = true;
					update_rate_k = _max(4.f, update_rate_k);
				}
				else if (perceived_dist > 55.f)
				{
					throttle = true;
					update_rate_k = _max(2.f, update_rate_k);
				}
			}
		}
	}
#endif

	// Run track updates outside UCalc_Mutex so animation callbacks never execute while holding it.
	OnCalculateBones();

	{
		xrCriticalSectionGuard g(UCalc_Mutex);
		if (RDEVICE.dwTimeGlobal == UCalc_Time) return; // another thread finished it while we waited
		if (throttle && UCalc_Time != 0 && RDEVICE.dwTimeGlobal >= UCalc_Time &&
			(RDEVICE.dwTimeGlobal - UCalc_Time) < u32(UCalc_Interval * update_rate_k))
		{
			UCalc_ThisFrame = false;
			UCalc_SkipFrame.store(RDEVICE.dwFrame, std::memory_order_relaxed);
			return; // early out for throttled LOD/offscreen update
		}
		if (Update_Visibility) Visibility_Update();

		_DBG_SINGLE_USE_MARKER;
		// here we have either:
		//	1:	timeout elapsed / full-rate object
		//	2:	exact computation required
		struct SCalcScopeGuard
		{
			std::atomic<bool>& busy;
			SCalcScopeGuard(std::atomic<bool>& b) : busy(b)
			{
				++s_calc_depth;
				busy.store(true, std::memory_order_release);
			}
			~SCalcScopeGuard()
			{
				busy.store(false, std::memory_order_release);
				--s_calc_depth;
			}
		} calc_guard(UCalc_Busy);

		UCalc_SkipFrame.store(u32(-1), std::memory_order_relaxed);
		const u32 cur_frame = RDEVICE.dwFrame;
		const u32 prev_update = UCalc_UpdateFrame.load(std::memory_order_relaxed);
		const u32 gap = (prev_update != u32(-1) && cur_frame > prev_update) ? (cur_frame - prev_update) : 1u;
		UCalc_UpdateGap.store(gap, std::memory_order_relaxed);
		UCalc_UpdateFrame.store(cur_frame, std::memory_order_relaxed);
		UCalc_Time = RDEVICE.dwTimeGlobal;

		// exact computation
		// Calculate bones
#ifdef DEBUG
		RDEVICE.Statistic->Animation.Begin();
#endif

		Bone_Calculate_Impl(bones->at(iRoot), &Fidentity);
#ifdef DEBUG
		check_kinematics				(this, dbg_name.c_str() );
		RDEVICE.Statistic->Animation.End	();
#endif
		VERIFY(LL_GetBonesVisibleMask().any());
		// Calculate BOXes/Spheres if needed
		UCalc_Visibox++;
		if (UCalc_Visibox >= psSkeletonUpdate)
		{
			// mark
			UCalc_Visibox = (psSkeletonUpdate > 1)
				? -int((u32(uintptr_t(this) >> 4) ^ RDEVICE.dwFrame) % u32(psSkeletonUpdate - 1))
				: 0;
			UCalc_ThisFrame = true;
			CalculateBBox();
#ifdef DEBUG
			// Validate
			VERIFY3(_valid(vis.box.min) && _valid(vis.box.max), "Invalid bones-xform in model", dbg_name.c_str());
			if (vis.sphere.R > 1000.f)
			{
				for (u16 ii = 0; ii < LL_BoneCount(); ++ii) {
					Fmatrix tr;
					tr = LL_GetTransform(ii);
					Log("bone ", LL_BoneName_dbg(ii));
					Log("bone_matrix", tr);
				}
				Log("end-------");
			}
			VERIFY3(vis.sphere.R < 1000.f, "Invalid bones-xform in model", dbg_name.c_str());
#endif
		}
		else
			UCalc_ThisFrame = false;

		// Keep UCalc_Mutex held and UCalc_Busy set across Update_Callback (e.g., IKVisualCallback)
		// so concurrent threads never observe half-mutated bone transforms or stack-local bone
		// callbacks. Same-thread re-entry succeeds via recursive CRITICAL_SECTION, and s_calc_depth
		// prevents cross-skeleton AB-BA waits.
		if (Update_Callback)
			Update_Callback(this);

		m_bone_pose_gen.fetch_add(1, std::memory_order_release);
	}
}

#ifdef DEBUG
void check_kinematics(CKinematics* _k, LPCSTR s)
{
	CKinematics* K = _k;
	Fmatrix& MrootBone = K->LL_GetBoneInstance(K->LL_GetBoneRoot()).mTransform;
	if (MrootBone.c.y > 10000)
	{
		Msg("all bones transform:--------[%s]", s);

		for (u16 ii = 0; ii < K->LL_BoneCount(); ++ii) {
			Fmatrix tr;

			tr = K->LL_GetTransform(ii);
			Log("bone ", K->LL_BoneName_dbg(ii));
			Log("bone_matrix", tr);
		}
		Log("end-------");
		VERIFY3(0, "check_kinematics failed for ", s);
	}
}
#endif

void CKinematics::BuildBoneMatrix(const CBoneData* bd, CBoneInstance& bi, const Fmatrix* parent,
	u8 channel_mask/* = (1<<0)*/)
{
	if (LL_GetBoneVisible(bd->GetSelfID()))
	{
		bi.mTransform.mul_43(*parent, bd->bind_transform);
		bi.mTransformHidden.set(bi.mTransform);
	}
	else
	{
		bi.mTransform.c = (*parent).c;
		bi.mTransformHidden.mul_43(*parent, bd->bind_transform);
	}
}

void CKinematics::CLBone(const CBoneData* bd, CBoneInstance& bi, const Fmatrix* parent, u8 channel_mask /*= (1<<0)*/)
{
	if (!bi.callback_overwrite())
		BuildBoneMatrix(bd, bi, parent, channel_mask);

	if (bi.callback())
		bi.callback()(&bi);

	xrSIMD::Dispatch.Mul43(bi.mRenderTransform, bi.mTransform, bd->m2b_transform);
}

void CKinematics::Bone_GetAnimPos(Fmatrix& pos, u16 id, u8 mask_channel, bool ignore_callbacks)
{
	R_ASSERT(id < LL_BoneCount());
	xrCriticalSectionGuard guard(&UCalc_Mutex);
	CBoneInstance bi = LL_GetBoneInstance(id);
	BoneChain_Calculate(&LL_GetData(id), bi, mask_channel, ignore_callbacks);
#ifndef MASTER_GOLD
	R_ASSERT(_valid(bi.mTransform));
#endif
	pos.set(bi.mTransform);
}

void CKinematics::Bone_Calculate_Impl(CBoneData* bd, Fmatrix* parent)
{
	u16 SelfID = bd->GetSelfID();
	CBoneInstance& BONE_INST = LL_GetBoneInstance(SelfID);
	CLBone(bd, BONE_INST, parent, u8(-1));
	// Calculate children
	for (CBoneData* child : bd->children)
		Bone_Calculate_Impl(child, &BONE_INST.mTransform);
}

void CKinematics::Bone_Calculate(CBoneData* bd, Fmatrix* parent)
{
	xrCriticalSectionGuard guard(&UCalc_Mutex);
	Bone_Calculate_Impl(bd, parent);
	m_bone_pose_gen.fetch_add(1, std::memory_order_release);
}

void CKinematics::BoneChain_Calculate(const CBoneData* bd, CBoneInstance& bi, u8 mask_channel, bool ignore_callbacks)
{
	u16 SelfID = bd->GetSelfID();
	//CBlendInstance& BLEND_INST	= LL_GetBlendInstance(SelfID);
	//CBlendInstance::BlendSVec &Blend = BLEND_INST.blend_vector();
	//ignore callbacks
	BoneCallback bc = bi.callback();
	BOOL ow = bi.callback_overwrite();
	if (ignore_callbacks)
	{
		bi.set_callback(bi.callback_type(), 0, bi.callback_param(), 0);
	}
	if (SelfID == LL_GetBoneRoot())
	{
		CLBone(bd, bi, &Fidentity, mask_channel);
		//restore callback	
		bi.set_callback(bi.callback_type(), bc, bi.callback_param(), ow);
		return;
	}
	u16 ParentID = bd->GetParentID();
	R_ASSERT(ParentID != BI_NONE);
	CBoneData* ParrentDT = &LL_GetData(ParentID);
	CBoneInstance parrent_bi = LL_GetBoneInstance(ParentID);
	BoneChain_Calculate(ParrentDT, parrent_bi, mask_channel, ignore_callbacks);
	CLBone(bd, bi, &parrent_bi.mTransform, mask_channel);
	//restore callback
	bi.set_callback(bi.callback_type(), bc, bi.callback_param(), ow);
}
