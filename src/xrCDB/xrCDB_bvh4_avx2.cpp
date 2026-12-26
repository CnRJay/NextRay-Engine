// ============================================================================
// xrCDB Wide BVH4 — AVX2 + FMA3 Traversal Kernels
// ============================================================================
// Compiled individually with /arch:AVX2 and WITHOUT precompiled header!
// ONLY dispatched after xrSIMD::IsAVX2Active() (CPUID + XGETBV verified).

#include "xrCDB_bvh4.h"

#include <immintrin.h>
#include <intrin.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace CDB
{
	namespace bvh4_avx2
	{
		static inline uint32_t valid_child_mask_avx2(const BVH4Node& node)
		{
			const __m128i vc = _mm_load_si128(reinterpret_cast<const __m128i*>(node.child));
			const __m128i ve = _mm_set1_epi32(static_cast<int>(BVH4_EMPTY));
			const int eqBits = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vc, ve)));
			return static_cast<uint32_t>((~eqBits) & 0xF);
		}

		template <bool UseFMA, bool SortFrontToBack>
		static void ray_query_impl(
			const BVH4Tree* tree,
			const BVH4Vec3* verts,
			const BVH4Tri*  tris,
			const BVH4Vec3& orig,
			const BVH4Vec3& dir,
			float           rRange,
			bool            cull,
			bool            onlyFirst,
			bool            onlyNearest,
			BVH4RayEmitFn   emitFn,
			void*           ctx)
		{
			const BVH4Node* nodes       = tree->nodes;
			const uint32_t* primIndices = tree->primIndices;

			float invDir[3];
			float negLo[3], negHi[3];
			bool  negSign[3];

			if constexpr (UseFMA)
			{
				for (int k = 0; k < 3; ++k)
				{
					const float d = (k == 0) ? dir.x : ((k == 1) ? dir.y : dir.z);
					const float o = (k == 0) ? orig.x : ((k == 1) ? orig.y : orig.z);
					invDir[k]  = 1.0f / d;
					negSign[k] = invDir[k] < 0.0f;
					// Exact double-precision product bounded +/- 2 ULPs guarantees FMA slab is 100% conservative
					const double negExact = -static_cast<double>(o) * static_cast<double>(invDir[k]);
					const double err      = 2.0 * static_cast<double>(FLT_EPSILON) * std::fabs(negExact);
					negLo[k] = static_cast<float>(negExact - err);
					negHi[k] = static_cast<float>(negExact + err);
				}
			}
			else
			{
				const float inf = std::numeric_limits<float>::infinity();
				for (int k = 0; k < 3; ++k)
				{
					const float d = (k == 0) ? dir.x : ((k == 1) ? dir.y : dir.z);
					const float inv = (d != 0.0f) ? (1.0f / d) : inf;
					if (d == 0.0f || !std::isfinite(inv))
					{
						invDir[k]  = inf;
						negSign[k] = false;
					}
					else
					{
						invDir[k]  = inv;
						negSign[k] = inv < 0.0f;
					}
					negLo[k] = negHi[k] = 0.0f;
				}
			}

			const __m128 vOrigX  = _mm_set1_ps(orig.x);
			const __m128 vOrigY  = _mm_set1_ps(orig.y);
			const __m128 vOrigZ  = _mm_set1_ps(orig.z);
			const __m128 vInvX   = _mm_set1_ps(invDir[0]);
			const __m128 vInvY   = _mm_set1_ps(invDir[1]);
			const __m128 vInvZ   = _mm_set1_ps(invDir[2]);
			const __m128 vNegLoX = _mm_set1_ps(negLo[0]);
			const __m128 vNegHiX = _mm_set1_ps(negHi[0]);
			const __m128 vNegLoY = _mm_set1_ps(negLo[1]);
			const __m128 vNegHiY = _mm_set1_ps(negHi[1]);
			const __m128 vNegLoZ = _mm_set1_ps(negLo[2]);
			const __m128 vNegHiZ = _mm_set1_ps(negHi[2]);
			const __m128 vZero   = _mm_setzero_ps();
			const __m128 vRob    = _mm_set1_ps(1.000002f);

			struct StackEntry
			{
				uint32_t node;
				float    t;
			};

			StackEntry stack[BVH4_STACK_CAP];
			uint32_t sp = 0u;
			stack[sp++] = { 0u, 0.0f };

			bool       hasBest = false;
			BVH4RayHit bestHit = { 0u, rRange, 0.0f, 0.0f };

			auto testLeaf = [&](uint32_t encodedLeaf) -> bool
			{
				const uint32_t start = bvh4_leaf_start(encodedLeaf);
				const uint32_t count = bvh4_leaf_count(encodedLeaf);
				for (uint32_t i = 0; i < count; ++i)
				{
					const uint32_t prim = primIndices[start + i];
					const BVH4Tri& t    = tris[prim];
					float u, v, r;
					if (!bvh4_ray_tri(orig, dir, verts[t.verts[0]], verts[t.verts[1]], verts[t.verts[2]], cull, u, v, r))
						continue;
					if (!(r > 0.0f && r <= rRange))
						continue;

					if (onlyFirst)
					{
						emitFn(ctx, prim, r, u, v);
						return true;
					}
					if (onlyNearest)
					{
						if (!hasBest || r < bestHit.range)
						{
							hasBest       = true;
							bestHit.id    = prim;
							bestHit.range = r;
							bestHit.u     = u;
							bestHit.v     = v;
							rRange        = r;
						}
					}
					else
					{
						emitFn(ctx, prim, r, u, v);
					}
				}
				return false;
			};

			while (sp > 0u)
			{
				const StackEntry entry = stack[--sp];
				if constexpr (SortFrontToBack)
				{
					if (entry.t > rRange)
						continue;
					if (bvh4_is_leaf(entry.node))
					{
						if (testLeaf(entry.node))
							return;
						continue;
					}
				}

				const BVH4Node& node = nodes[entry.node];
				const __m128 minX = _mm_load_ps(node.minX);
				const __m128 maxX = _mm_load_ps(node.maxX);
				const __m128 minY = _mm_load_ps(node.minY);
				const __m128 maxY = _mm_load_ps(node.maxY);
				const __m128 minZ = _mm_load_ps(node.minZ);
				const __m128 maxZ = _mm_load_ps(node.maxZ);

				const __m128 nearX = negSign[0] ? maxX : minX;
				const __m128 farX  = negSign[0] ? minX : maxX;
				const __m128 nearY = negSign[1] ? maxY : minY;
				const __m128 farY  = negSign[1] ? minY : maxY;
				const __m128 nearZ = negSign[2] ? maxZ : minZ;
				const __m128 farZ  = negSign[2] ? minZ : maxZ;

				__m128 txMin, txMax, tyMin, tyMax, tzMin, tzMax;
				if constexpr (UseFMA)
				{
					txMin = _mm_fmadd_ps(nearX, vInvX, vNegLoX);
					txMax = _mm_fmadd_ps(farX,  vInvX, vNegHiX);
					tyMin = _mm_fmadd_ps(nearY, vInvY, vNegLoY);
					tyMax = _mm_fmadd_ps(farY,  vInvY, vNegHiY);
					tzMin = _mm_fmadd_ps(nearZ, vInvZ, vNegLoZ);
					tzMax = _mm_fmadd_ps(farZ,  vInvZ, vNegHiZ);
				}
				else
				{
					txMin = _mm_mul_ps(_mm_sub_ps(nearX, vOrigX), vInvX);
					txMax = _mm_mul_ps(_mm_sub_ps(farX,  vOrigX), vInvX);
					tyMin = _mm_mul_ps(_mm_sub_ps(nearY, vOrigY), vInvY);
					tyMax = _mm_mul_ps(_mm_sub_ps(farY,  vOrigY), vInvY);
					tzMin = _mm_mul_ps(_mm_sub_ps(nearZ, vOrigZ), vInvZ);
					tzMax = _mm_mul_ps(_mm_sub_ps(farZ,  vOrigZ), vInvZ);
				}

				const __m128 vRange = _mm_set1_ps(rRange);
				// Strict operand order: vZero / vRange as second arg preserves non-NaN if slab produces 0 * INF = NaN
				__m128 tNear = _mm_max_ps(txMin, vZero);
				tNear        = _mm_max_ps(tyMin, tNear);
				tNear        = _mm_max_ps(tzMin, tNear);

				__m128 tFar  = _mm_min_ps(txMax, vRange);
				tFar         = _mm_min_ps(tyMax, tFar);
				tFar         = _mm_min_ps(tzMax, tFar);

				const __m128 tFarSafe = _mm_mul_ps(tFar, vRob);
				const __m128 cmpHit   = _mm_and_ps(_mm_cmple_ps(tNear, tFarSafe), _mm_cmple_ps(tNear, vRange));
				uint32_t hitMask      = static_cast<uint32_t>(_mm_movemask_ps(cmpHit)) & valid_child_mask_avx2(node);
				if (!hitMask)
					continue;

				if constexpr (SortFrontToBack)
				{
					alignas(16) float tNearArr[4];
					_mm_store_ps(tNearArr, tNear);

					uint32_t hitChild[4];
					float    hitT[4];
					uint32_t n = 0u;
					while (hitMask)
					{
						const uint32_t lane = _tzcnt_u32(hitMask);
						hitMask &= hitMask - 1u;
						hitChild[n] = node.child[lane];
						hitT[n]     = tNearArr[lane];
						++n;
					}

					// Sort descending so farthest is pushed first, nearest popped first
					auto swapIf = [&](uint32_t a, uint32_t b)
					{
						if (hitT[a] < hitT[b])
						{
							const float ft    = hitT[a];     hitT[a]     = hitT[b];     hitT[b]     = ft;
							const uint32_t ct = hitChild[a]; hitChild[a] = hitChild[b]; hitChild[b] = ct;
						}
					};
					if (n == 2u)
					{
						swapIf(0u, 1u);
					}
					else if (n == 3u)
					{
						swapIf(0u, 1u); swapIf(1u, 2u); swapIf(0u, 1u);
					}
					else if (n == 4u)
					{
						swapIf(0u, 1u); swapIf(2u, 3u);
						swapIf(0u, 2u); swapIf(1u, 3u);
						swapIf(1u, 2u);
					}

					for (uint32_t i = 0; i < n; ++i)
					{
						if (sp < BVH4_STACK_CAP)
							stack[sp++] = { hitChild[i], hitT[i] };
					}
				}
				else
				{
					while (hitMask)
					{
						const uint32_t lane = _tzcnt_u32(hitMask);
						hitMask &= hitMask - 1u;
						const uint32_t ch = node.child[lane];
						if (bvh4_is_leaf(ch))
						{
							testLeaf(ch);
						}
						else if (sp < BVH4_STACK_CAP)
						{
							stack[sp++] = { ch, 0.0f };
						}
					}
				}
			}

			if (onlyNearest && hasBest)
				emitFn(ctx, bestHit.id, bestHit.range, bestHit.u, bestHit.v);
		}

		void ray_query(
			const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
			const BVH4Vec3& orig, const BVH4Vec3& dir, float range,
			bool cull, bool onlyFirst, bool onlyNearest,
			BVH4RayEmitFn emitFn, void* ctx)
		{
			if (!tree || !tree->nodes || tree->nodeCount == 0u)
				return;

			const double maxSafe = 1e30;
			const bool allFiniteAxis =
				std::fabs(dir.x) >= 1e-20f &&
				std::fabs(dir.y) >= 1e-20f &&
				std::fabs(dir.z) >= 1e-20f &&
				std::fabs(static_cast<double>(orig.x) / static_cast<double>(dir.x)) < maxSafe &&
				std::fabs(static_cast<double>(orig.y) / static_cast<double>(dir.y)) < maxSafe &&
				std::fabs(static_cast<double>(orig.z) / static_cast<double>(dir.z)) < maxSafe;

			const bool sortFTB = onlyFirst || onlyNearest;

			if (allFiniteAxis)
			{
				if (sortFTB)
					ray_query_impl<true, true>(tree, verts, tris, orig, dir, range, cull, onlyFirst, onlyNearest, emitFn, ctx);
				else
					ray_query_impl<true, false>(tree, verts, tris, orig, dir, range, cull, onlyFirst, onlyNearest, emitFn, ctx);
			}
			else
			{
				if (sortFTB)
					ray_query_impl<false, true>(tree, verts, tris, orig, dir, range, cull, onlyFirst, onlyNearest, emitFn, ctx);
				else
					ray_query_impl<false, false>(tree, verts, tris, orig, dir, range, cull, onlyFirst, onlyNearest, emitFn, ctx);
			}
		}

		void box_query(
			const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
			const BVH4Vec3& center, const BVH4Vec3& halfExtents,
			bool fullTest, bool onlyFirst,
			BVH4PrimEmitFn emitFn, void* ctx)
		{
			if (!tree || !tree->nodes || tree->nodeCount == 0u)
				return;

			const BVH4Node* nodes       = tree->nodes;
			const uint32_t* primIndices = tree->primIndices;

			const __m128 qMinX = _mm_set1_ps(center.x - halfExtents.x);
			const __m128 qMaxX = _mm_set1_ps(center.x + halfExtents.x);
			const __m128 qMinY = _mm_set1_ps(center.y - halfExtents.y);
			const __m128 qMaxY = _mm_set1_ps(center.y + halfExtents.y);
			const __m128 qMinZ = _mm_set1_ps(center.z - halfExtents.z);
			const __m128 qMaxZ = _mm_set1_ps(center.z + halfExtents.z);

			uint32_t stack[BVH4_STACK_CAP];
			uint32_t sp = 0u;
			stack[sp++] = 0u;

			while (sp > 0u)
			{
				const BVH4Node& node = nodes[stack[--sp]];

				const __m128 minX = _mm_load_ps(node.minX);
				const __m128 maxX = _mm_load_ps(node.maxX);
				const __m128 minY = _mm_load_ps(node.minY);
				const __m128 maxY = _mm_load_ps(node.maxY);
				const __m128 minZ = _mm_load_ps(node.minZ);
				const __m128 maxZ = _mm_load_ps(node.maxZ);

				__m128 overlap = _mm_and_ps(_mm_cmpge_ps(qMaxX, minX), _mm_cmple_ps(qMinX, maxX));
				overlap = _mm_and_ps(overlap, _mm_and_ps(_mm_cmpge_ps(qMaxY, minY), _mm_cmple_ps(qMinY, maxY)));
				overlap = _mm_and_ps(overlap, _mm_and_ps(_mm_cmpge_ps(qMaxZ, minZ), _mm_cmple_ps(qMinZ, maxZ)));

				uint32_t hitMask = static_cast<uint32_t>(_mm_movemask_ps(overlap)) & valid_child_mask_avx2(node);
				while (hitMask)
				{
					const uint32_t lane = _tzcnt_u32(hitMask);
					hitMask &= hitMask - 1u;

					const uint32_t ch = node.child[lane];
					if (bvh4_is_leaf(ch))
					{
						const uint32_t start = bvh4_leaf_start(ch);
						const uint32_t count = bvh4_leaf_count(ch);
						for (uint32_t i = 0; i < count; ++i)
						{
							const uint32_t prim = primIndices[start + i];
							const BVH4Tri& t    = tris[prim];
							if (bvh4_box_tri(center, halfExtents, verts[t.verts[0]], verts[t.verts[1]], verts[t.verts[2]], fullTest))
							{
								emitFn(ctx, prim);
								if (onlyFirst)
									return;
							}
						}
					}
					else if (sp < BVH4_STACK_CAP)
					{
						stack[sp++] = ch;
					}
				}
			}
		}

		void frustum_query(
			const BVH4Tree* tree, const BVH4Plane* planes, uint32_t planeCount, uint32_t initMask,
			bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx)
		{
			if (!tree || !tree->nodes || tree->nodeCount == 0u)
				return;

			const BVH4Node* nodes        = tree->nodes;
			const uint32_t* primIndices  = tree->primIndices;
			const __m128    vZero        = _mm_setzero_ps();
			const uint32_t  planeMaskAll = (planeCount >= 32u) ? 0xFFFFFFFFu : ((1u << planeCount) - 1u);

			struct StackEntry
			{
				uint32_t node;
				uint32_t mask;
			};

			StackEntry stack[BVH4_STACK_CAP];
			uint32_t sp = 0u;
			stack[sp++] = { 0u, initMask & planeMaskAll };

			while (sp > 0u)
			{
				const StackEntry entry = stack[--sp];
				const BVH4Node&  node  = nodes[entry.node];

				uint32_t aliveMask    = valid_child_mask_avx2(node);
				uint32_t childMask[4] = { entry.mask, entry.mask, entry.mask, entry.mask };
				uint32_t activePlanes = entry.mask;

				if (activePlanes != 0u && aliveMask != 0u)
				{
					const __m128 minX = _mm_load_ps(node.minX);
					const __m128 maxX = _mm_load_ps(node.maxX);
					const __m128 minY = _mm_load_ps(node.minY);
					const __m128 maxY = _mm_load_ps(node.maxY);
					const __m128 minZ = _mm_load_ps(node.minZ);
					const __m128 maxZ = _mm_load_ps(node.maxZ);

					while (activePlanes && aliveMask)
					{
						const uint32_t p   = _tzcnt_u32(activePlanes);
						const uint32_t bit = 1u << p;
						activePlanes &= activePlanes - 1u;

						const BVH4Plane& pl = planes[p];
						const __m128 vnx = _mm_set1_ps(pl.nx);
						const __m128 vny = _mm_set1_ps(pl.ny);
						const __m128 vnz = _mm_set1_ps(pl.nz);
						const __m128 vd  = _mm_set1_ps(pl.d);

						const __m128 nearX = (pl.nx < 0.0f) ? maxX : minX;
						const __m128 farX  = (pl.nx < 0.0f) ? minX : maxX;
						const __m128 nearY = (pl.ny < 0.0f) ? maxY : minY;
						const __m128 farY  = (pl.ny < 0.0f) ? minY : maxY;
						const __m128 nearZ = (pl.nz < 0.0f) ? maxZ : minZ;
						const __m128 farZ  = (pl.nz < 0.0f) ? minZ : maxZ;

						__m128 nearCls = _mm_fmadd_ps(vnx, nearX, vd);
						nearCls        = _mm_fmadd_ps(vny, nearY, nearCls);
						nearCls        = _mm_fmadd_ps(vnz, nearZ, nearCls);

						const int outBits = _mm_movemask_ps(_mm_cmpgt_ps(nearCls, vZero));
						aliveMask &= ~static_cast<uint32_t>(outBits);
						if (!aliveMask)
							break;

						__m128 farCls = _mm_fmadd_ps(vnx, farX, vd);
						farCls        = _mm_fmadd_ps(vny, farY, farCls);
						farCls        = _mm_fmadd_ps(vnz, farZ, farCls);

						const uint32_t fullBits = static_cast<uint32_t>(_mm_movemask_ps(_mm_cmple_ps(farCls, vZero))) & aliveMask;
						if (fullBits)
						{
							if (fullBits & 1u) childMask[0] &= ~bit;
							if (fullBits & 2u) childMask[1] &= ~bit;
							if (fullBits & 4u) childMask[2] &= ~bit;
							if (fullBits & 8u) childMask[3] &= ~bit;
						}
					}
				}

				while (aliveMask)
				{
					const uint32_t lane = _tzcnt_u32(aliveMask);
					aliveMask &= aliveMask - 1u;

					const uint32_t ch = node.child[lane];
					if (bvh4_is_leaf(ch))
					{
						const uint32_t start = bvh4_leaf_start(ch);
						const uint32_t count = bvh4_leaf_count(ch);
						for (uint32_t i = 0; i < count; ++i)
						{
							const uint32_t prim = primIndices[start + i];
							if (emitFn(ctx, prim) && onlyFirst)
								return;
						}
					}
					else if (sp < BVH4_STACK_CAP)
					{
						stack[sp++] = { ch, childMask[lane] };
					}
				}
			}
		}

		void obb_query(
			const BVH4Tree* tree, const BVH4OBB& obb,
			bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx)
		{
			if (!tree || !tree->nodes || tree->nodeCount == 0u)
				return;

			const BVH4Node* nodes       = tree->nodes;
			const uint32_t* primIndices = tree->primIndices;

			float absR[3][3];
			for (int r = 0; r < 3; ++r)
				for (int c = 0; c < 3; ++c)
					absR[r][c] = std::fabs(obb.rot[r][c]);

			const __m128 vHalf    = _mm_set1_ps(0.5f);
			const __m128 vAbsMask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));

			const __m128 vTx = _mm_set1_ps(obb.translate[0]);
			const __m128 vTy = _mm_set1_ps(obb.translate[1]);
			const __m128 vTz = _mm_set1_ps(obb.translate[2]);

			const __m128 vHx = _mm_set1_ps(obb.halfsize[0]);
			const __m128 vHy = _mm_set1_ps(obb.halfsize[1]);
			const __m128 vHz = _mm_set1_ps(obb.halfsize[2]);

			const __m128 vRWx = _mm_set1_ps(obb.halfsize[0] * absR[0][0] + obb.halfsize[1] * absR[1][0] + obb.halfsize[2] * absR[2][0]);
			const __m128 vRWy = _mm_set1_ps(obb.halfsize[0] * absR[0][1] + obb.halfsize[1] * absR[1][1] + obb.halfsize[2] * absR[2][1]);
			const __m128 vRWz = _mm_set1_ps(obb.halfsize[0] * absR[0][2] + obb.halfsize[1] * absR[1][2] + obb.halfsize[2] * absR[2][2]);

			const __m128 vR00 = _mm_set1_ps(obb.rot[0][0]), vR01 = _mm_set1_ps(obb.rot[0][1]), vR02 = _mm_set1_ps(obb.rot[0][2]);
			const __m128 vR10 = _mm_set1_ps(obb.rot[1][0]), vR11 = _mm_set1_ps(obb.rot[1][1]), vR12 = _mm_set1_ps(obb.rot[1][2]);
			const __m128 vR20 = _mm_set1_ps(obb.rot[2][0]), vR21 = _mm_set1_ps(obb.rot[2][1]), vR22 = _mm_set1_ps(obb.rot[2][2]);

			const __m128 vA00 = _mm_set1_ps(absR[0][0]), vA01 = _mm_set1_ps(absR[0][1]), vA02 = _mm_set1_ps(absR[0][2]);
			const __m128 vA10 = _mm_set1_ps(absR[1][0]), vA11 = _mm_set1_ps(absR[1][1]), vA12 = _mm_set1_ps(absR[1][2]);
			const __m128 vA20 = _mm_set1_ps(absR[2][0]), vA21 = _mm_set1_ps(absR[2][1]), vA22 = _mm_set1_ps(absR[2][2]);

			uint32_t stack[BVH4_STACK_CAP];
			uint32_t sp = 0u;
			stack[sp++] = 0u;

			while (sp > 0u)
			{
				const BVH4Node& node = nodes[stack[--sp]];

				const __m128 minX = _mm_load_ps(node.minX);
				const __m128 maxX = _mm_load_ps(node.maxX);
				const __m128 minY = _mm_load_ps(node.minY);
				const __m128 maxY = _mm_load_ps(node.maxY);
				const __m128 minZ = _mm_load_ps(node.minZ);
				const __m128 maxZ = _mm_load_ps(node.maxZ);

				const __m128 cx = _mm_mul_ps(_mm_add_ps(minX, maxX), vHalf);
				const __m128 cy = _mm_mul_ps(_mm_add_ps(minY, maxY), vHalf);
				const __m128 cz = _mm_mul_ps(_mm_add_ps(minZ, maxZ), vHalf);

				const __m128 ex = _mm_mul_ps(_mm_sub_ps(maxX, minX), vHalf);
				const __m128 ey = _mm_mul_ps(_mm_sub_ps(maxY, minY), vHalf);
				const __m128 ez = _mm_mul_ps(_mm_sub_ps(maxZ, minZ), vHalf);

				const __m128 dx = _mm_sub_ps(vTx, cx);
				const __m128 dy = _mm_sub_ps(vTy, cy);
				const __m128 dz = _mm_sub_ps(vTz, cz);

				// 3 world axes
				__m128 ok = _mm_cmple_ps(_mm_and_ps(dx, vAbsMask), _mm_add_ps(ex, vRWx));
				ok = _mm_and_ps(ok, _mm_cmple_ps(_mm_and_ps(dy, vAbsMask), _mm_add_ps(ey, vRWy)));
				ok = _mm_and_ps(ok, _mm_cmple_ps(_mm_and_ps(dz, vAbsMask), _mm_add_ps(ez, vRWz)));

				uint32_t hitMask = static_cast<uint32_t>(_mm_movemask_ps(ok)) & valid_child_mask_avx2(node);
				if (!hitMask)
					continue;

				// 3 OBB axes with FMA3
				const __m128 p0 = _mm_and_ps(_mm_fmadd_ps(dz, vR02, _mm_fmadd_ps(dy, vR01, _mm_mul_ps(dx, vR00))), vAbsMask);
				const __m128 r0 = _mm_fmadd_ps(ez, vA02, _mm_fmadd_ps(ey, vA01, _mm_fmadd_ps(ex, vA00, vHx)));
				__m128 obbOk = _mm_cmple_ps(p0, r0);

				const __m128 p1 = _mm_and_ps(_mm_fmadd_ps(dz, vR12, _mm_fmadd_ps(dy, vR11, _mm_mul_ps(dx, vR10))), vAbsMask);
				const __m128 r1 = _mm_fmadd_ps(ez, vA12, _mm_fmadd_ps(ey, vA11, _mm_fmadd_ps(ex, vA10, vHy)));
				obbOk = _mm_and_ps(obbOk, _mm_cmple_ps(p1, r1));

				const __m128 p2 = _mm_and_ps(_mm_fmadd_ps(dz, vR22, _mm_fmadd_ps(dy, vR21, _mm_mul_ps(dx, vR20))), vAbsMask);
				const __m128 r2 = _mm_fmadd_ps(ez, vA22, _mm_fmadd_ps(ey, vA21, _mm_fmadd_ps(ex, vA20, vHz)));
				obbOk = _mm_and_ps(obbOk, _mm_cmple_ps(p2, r2));

				hitMask &= static_cast<uint32_t>(_mm_movemask_ps(obbOk));
				while (hitMask)
				{
					const uint32_t lane = _tzcnt_u32(hitMask);
					hitMask &= hitMask - 1u;

					const uint32_t ch = node.child[lane];
					if (bvh4_is_leaf(ch))
					{
						const uint32_t start = bvh4_leaf_start(ch);
						const uint32_t count = bvh4_leaf_count(ch);
						for (uint32_t i = 0; i < count; ++i)
						{
							const uint32_t prim = primIndices[start + i];
							if (emitFn(ctx, prim) && onlyFirst)
								return;
						}
					}
					else if (sp < BVH4_STACK_CAP)
					{
						stack[sp++] = ch;
					}
				}
			}
		}
	} // namespace bvh4_avx2
}
