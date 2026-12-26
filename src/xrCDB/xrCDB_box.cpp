#include "stdafx.h"
#pragma hdrstop

#include "xrCDB.h"
#include "xrCDB_bvh4.h"

using namespace CDB;

namespace
{
	struct BoxEmitContext
	{
		COLLIDER*      dest;
		const Fvector* verts;
		const TRI*     tris;
	};

	void box_emit_prim(void* rawCtx, uint32_t prim)
	{
		BoxEmitContext* ctx = static_cast<BoxEmitContext*>(rawCtx);
		const TRI& T = ctx->tris[prim];
		RESULT& R = ctx->dest->r_add();
		R.id       = static_cast<int>(prim);
		R.verts[0] = ctx->verts[T.verts[0]];
		R.verts[1] = ctx->verts[T.verts[1]];
		R.verts[2] = ctx->verts[T.verts[2]];
		R.dummy    = T.dummy;
	}

	struct ObbEmitContext
	{
		COLLIDER*      dest;
		const Fvector* verts;
		const TRI*     tris;
		Fobb           obb;
		bool           fullTest;
	};

	bool obb_filter_emit_prim(void* rawCtx, uint32_t prim)
	{
		ObbEmitContext* ctx = static_cast<ObbEmitContext*>(rawCtx);
		const TRI& T = ctx->tris[prim];
		Fvector leafVerts[3];
		leafVerts[0] = ctx->verts[T.verts[0]];
		leafVerts[1] = ctx->verts[T.verts[1]];
		leafVerts[2] = ctx->verts[T.verts[2]];

		if (!ctx->obb.intersectTri(leafVerts, ctx->fullTest))
			return false;

		RESULT& R = ctx->dest->r_add();
		R.id       = static_cast<int>(prim);
		R.verts[0] = leafVerts[0];
		R.verts[1] = leafVerts[1];
		R.verts[2] = leafVerts[2];
		R.dummy    = T.dummy;
		return true;
	}
}

void COLLIDER::box_query(const MODEL* m_def, const Fvector& b_center, const Fvector& b_dim)
{
	PROF_EVENT("COLLIDER::box_query", PROF_CAT(Physics));
	if (!m_def)
		return;

	const_cast<MODEL*>(m_def)->syncronize();
	r_clear();

	if (m_def->status.load(std::memory_order_acquire) != MODEL::S_READY || !m_def->tree)
		return;

	BoxEmitContext ctx{ this, m_def->verts, m_def->tris };
	const BVH4Vec3 center{ b_center.x, b_center.y, b_center.z };
	const BVH4Vec3 halfExtents{ b_dim.x, b_dim.y, b_dim.z };

	bvh4_box_query(
		m_def->tree,
		reinterpret_cast<const BVH4Vec3*>(m_def->verts),
		reinterpret_cast<const BVH4Tri*>(m_def->tris),
		center,
		halfExtents,
		(box_mode & OPT_FULL_TEST) != 0,
		(box_mode & OPT_ONLYFIRST) != 0,
		&box_emit_prim,
		&ctx);
}

void COLLIDER::obb_query(const MODEL* m_def, const Fobb& obb)
{
	PROF_EVENT("COLLIDER::obb_query", PROF_CAT(Physics));
	if (!m_def)
		return;

	const_cast<MODEL*>(m_def)->syncronize();
	r_clear();

	if (m_def->status.load(std::memory_order_acquire) != MODEL::S_READY || !m_def->tree)
		return;

	BVH4OBB podObb;
	podObb.rot[0][0] = obb.m_rotate.i.x; podObb.rot[0][1] = obb.m_rotate.i.y; podObb.rot[0][2] = obb.m_rotate.i.z;
	podObb.rot[1][0] = obb.m_rotate.j.x; podObb.rot[1][1] = obb.m_rotate.j.y; podObb.rot[1][2] = obb.m_rotate.j.z;
	podObb.rot[2][0] = obb.m_rotate.k.x; podObb.rot[2][1] = obb.m_rotate.k.y; podObb.rot[2][2] = obb.m_rotate.k.z;
	podObb.translate[0] = obb.m_translate.x; podObb.translate[1] = obb.m_translate.y; podObb.translate[2] = obb.m_translate.z;
	podObb.halfsize[0]  = obb.m_halfsize.x;  podObb.halfsize[1]  = obb.m_halfsize.y;  podObb.halfsize[2]  = obb.m_halfsize.z;

	ObbEmitContext ctx{ this, m_def->verts, m_def->tris, obb, (obb_mode & OPT_FULL_TEST) != 0 };

	bvh4_obb_query(
		m_def->tree,
		podObb,
		(obb_mode & OPT_ONLYFIRST) != 0,
		&obb_filter_emit_prim,
		&ctx);
}
