#include "stdafx.h"
#pragma hdrstop

#include "xrCDB.h"
#include "xrCDB_bvh4.h"

using namespace CDB;

namespace
{
	struct RayEmitContext
	{
		COLLIDER*      dest;
		const Fvector* verts;
		const TRI*     tris;
	};

	void ray_emit_hit(void* rawCtx, uint32_t prim, float range, float u, float v)
	{
		RayEmitContext* ctx = static_cast<RayEmitContext*>(rawCtx);
		const TRI& T = ctx->tris[prim];
		RESULT& R = ctx->dest->r_add();
		R.id       = static_cast<int>(prim);
		R.range    = range;
		R.u        = u;
		R.v        = v;
		R.verts[0] = ctx->verts[T.verts[0]];
		R.verts[1] = ctx->verts[T.verts[1]];
		R.verts[2] = ctx->verts[T.verts[2]];
		R.dummy    = T.dummy;
	}
}

void COLLIDER::ray_query(const MODEL* m_def, const Fvector& r_start, const Fvector& r_dir, float r_range)
{
	PROF_EVENT("COLLIDER::ray_query", PROF_CAT(Physics));
	if (!m_def)
		return;

	if (!_finite(r_start.x) || !_finite(r_start.y) || !_finite(r_start.z))
	{
		VERIFY("![COLLIDER::ray_query] r_start has NaN members, abort ray_query");
		return;
	}

	const_cast<MODEL*>(m_def)->syncronize();
	r_clear();

	if (m_def->status.load(std::memory_order_acquire) != MODEL::S_READY || !m_def->tree)
		return;

	if (!_finite(r_dir.x) || !_finite(r_dir.y) || !_finite(r_dir.z) || !_finite(r_range) || r_range <= 0.f)
		return;
	if (r_dir.x == 0.f && r_dir.y == 0.f && r_dir.z == 0.f)
		return;

	const bool optCull    = (ray_mode & OPT_CULL) != 0;
	const bool optFirst   = (ray_mode & OPT_ONLYFIRST) != 0;
	const bool optNearest = (ray_mode & OPT_ONLYNEAREST) != 0;

	RayEmitContext ctx{ this, m_def->verts, m_def->tris };
	const BVH4Vec3 orig{ r_start.x, r_start.y, r_start.z };
	const BVH4Vec3 dir{ r_dir.x, r_dir.y, r_dir.z };

	bvh4_ray_query(
		m_def->tree,
		reinterpret_cast<const BVH4Vec3*>(m_def->verts),
		reinterpret_cast<const BVH4Tri*>(m_def->tris),
		orig,
		dir,
		r_range,
		optCull,
		optFirst,
		optNearest,
		&ray_emit_hit,
		&ctx);
}
