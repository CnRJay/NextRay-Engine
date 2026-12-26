#include "stdafx.h"
#pragma hdrstop

#include "xrCDB.h"
#include "xrCDB_bvh4.h"
#include "Frustum.h"

using namespace CDB;

namespace
{
	struct FrustumEmitContext
	{
		COLLIDER*       dest;
		const Fvector*  verts;
		const TRI*      tris;
		const CFrustum* F;
		sPoly           Src;
		sPoly           Dst;
		bool            fullTest;
	};

	bool frustum_filter_emit_prim(void* rawCtx, uint32_t prim)
	{
		FrustumEmitContext* ctx = static_cast<FrustumEmitContext*>(rawCtx);
		const TRI& T = ctx->tris[prim];
		const Fvector& v0 = ctx->verts[T.verts[0]];
		const Fvector& v1 = ctx->verts[T.verts[1]];
		const Fvector& v2 = ctx->verts[T.verts[2]];

		if (ctx->fullTest)
		{
			ctx->Src.resize(3);
			Fvector* p = ctx->Src.begin();
			p[0] = v0;
			p[1] = v1;
			p[2] = v2;
			if (!ctx->F->ClipPoly(ctx->Src, ctx->Dst))
				return false;
		}

		RESULT& R = ctx->dest->r_add();
		R.id       = static_cast<int>(prim);
		R.verts[0] = v0;
		R.verts[1] = v1;
		R.verts[2] = v2;
		R.dummy    = T.dummy;
		return true;
	}
}

void COLLIDER::frustum_query(const MODEL* m_def, const CFrustum& F)
{
	PROF_EVENT("COLLIDER::frustum_query", PROF_CAT(Physics));
	if (!m_def)
		return;

	const_cast<MODEL*>(m_def)->syncronize();
	r_clear();

	if (m_def->status.load(std::memory_order_acquire) != MODEL::S_READY || !m_def->tree)
		return;

	const uint32_t planeCount = (F.p_count > 0)
		? ((F.p_count <= FRUSTUM_MAXPLANES) ? static_cast<uint32_t>(F.p_count) : static_cast<uint32_t>(FRUSTUM_MAXPLANES))
		: 0u;

	BVH4Plane planes[FRUSTUM_MAXPLANES];
	for (uint32_t i = 0; i < planeCount; ++i)
	{
		planes[i].nx = F.planes[i].n.x;
		planes[i].ny = F.planes[i].n.y;
		planes[i].nz = F.planes[i].n.z;
		planes[i].d  = F.planes[i].d;
	}

	FrustumEmitContext ctx;
	ctx.dest     = this;
	ctx.verts    = m_def->verts;
	ctx.tris     = m_def->tris;
	ctx.F        = &F;
	ctx.fullTest = (frustum_mode & OPT_FULL_TEST) != 0;

	bvh4_frustum_query(
		m_def->tree,
		planes,
		planeCount,
		F.getMask(),
		(frustum_mode & OPT_ONLYFIRST) != 0,
		&frustum_filter_emit_prim,
		&ctx);
}
