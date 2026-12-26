#include "stdafx.h"
#pragma hdrstop

#include "xrCDB.h"
#include "xrCDB_bvh4.h"
#include "Frustum.h"
#include "../xrCore/xrSIMD.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <malloc.h>
#include <emmintrin.h>
#include <intrin.h>

#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_group.h>
#pragma pop_macro("max")
#pragma pop_macro("min")

// Layout compatibility assertions between xrCore/xrCDB types and POD mirrors
static_assert(sizeof(CDB::BVH4Vec3) == sizeof(Fvector), "BVH4Vec3 must match Fvector size");
static_assert(offsetof(CDB::BVH4Vec3, x) == offsetof(Fvector, x) &&
              offsetof(CDB::BVH4Vec3, y) == offsetof(Fvector, y) &&
              offsetof(CDB::BVH4Vec3, z) == offsetof(Fvector, z),
              "BVH4Vec3 layout must match Fvector");
static_assert(sizeof(CDB::BVH4Tri) == sizeof(CDB::TRI), "BVH4Tri must match CDB::TRI size");
static_assert(offsetof(CDB::BVH4Tri, verts) == offsetof(CDB::TRI, verts) &&
              offsetof(CDB::BVH4Tri, dummy) == offsetof(CDB::TRI, dummy),
              "BVH4Tri layout must match CDB::TRI");

namespace CDB
{
	namespace
	{
		constexpr uint32_t NUM_SAH_BINS          = 16u;
		constexpr uint32_t PARALLEL_PRIM_THRESH  = 8192u;
		constexpr uint32_t PARALLEL_BUILD_THRESH = 4096u;
		constexpr uint32_t MAX_SAH_DEPTH         = 36u;

		struct AABB
		{
			float min[3];
			float max[3];

			void reset()
			{
				min[0] = min[1] = min[2] =  FLT_MAX;
				max[0] = max[1] = max[2] = -FLT_MAX;
			}

			void expand(float x, float y, float z)
			{
				if (x < min[0]) min[0] = x;
				if (y < min[1]) min[1] = y;
				if (z < min[2]) min[2] = z;
				if (x > max[0]) max[0] = x;
				if (y > max[1]) max[1] = y;
				if (z > max[2]) max[2] = z;
			}

			void expand(const AABB& o)
			{
				if (o.min[0] < min[0]) min[0] = o.min[0];
				if (o.min[1] < min[1]) min[1] = o.min[1];
				if (o.min[2] < min[2]) min[2] = o.min[2];
				if (o.max[0] > max[0]) max[0] = o.max[0];
				if (o.max[1] > max[1]) max[1] = o.max[1];
				if (o.max[2] > max[2]) max[2] = o.max[2];
			}

			float half_area() const
			{
				const float dx = max[0] - min[0];
				const float dy = max[1] - min[1];
				const float dz = max[2] - min[2];
				if (dx < 0.0f || dy < 0.0f || dz < 0.0f)
					return 0.0f;
				return dx * dy + dy * dz + dz * dx;
			}
		};

		struct PrimInfo
		{
			AABB  bounds;
			float cent[3];
		};

		struct BVH2Node
		{
			AABB     bounds;
			uint32_t left;     // internal: left child index; leaf: triStart
			uint32_t right;    // internal: right child index; leaf: unused
			uint32_t triCount; // 0 = internal, >0 = leaf
		};

		struct SAHBin
		{
			AABB     bounds;
			uint32_t count;
		};

		struct BVH2BuildCtx
		{
			const PrimInfo*        prims;
			uint32_t*              primIndices;
			BVH2Node*              nodes;
			std::atomic<uint32_t>  nextNode;
			uint32_t               maxNodes;
		};

		void build_bvh2_recursive(BVH2BuildCtx& ctx, uint32_t nodeIdx, uint32_t begin, uint32_t end, uint32_t depth)
		{
			const uint32_t count = end - begin;

			AABB bounds, centBounds;
			bounds.reset();
			centBounds.reset();
			for (uint32_t i = begin; i < end; ++i)
			{
				const PrimInfo& p = ctx.prims[ctx.primIndices[i]];
				bounds.expand(p.bounds);
				centBounds.expand(p.cent[0], p.cent[1], p.cent[2]);
			}

			if (count <= BVH4_MAX_LEAF)
			{
				BVH2Node& leaf = ctx.nodes[nodeIdx];
				leaf.bounds   = bounds;
				leaf.left     = begin;
				leaf.right    = 0u;
				leaf.triCount = count;
				return;
			}

			uint32_t mid = begin + (count >> 1);
			bool partitioned = false;

			if (depth < MAX_SAH_DEPTH)
			{
				int   bestAxis     = -1;
				int   bestSplitBin = -1;
				float bestCost     = FLT_MAX;
				float bestMin      = 0.0f;
				float bestScale    = 0.0f;

				for (int axis = 0; axis < 3; ++axis)
				{
					const float cMin    = centBounds.min[axis];
					const float cExtent = centBounds.max[axis] - cMin;
					if (cExtent <= 1e-7f || !std::isfinite(cExtent) || !std::isfinite(cMin))
						continue;

					SAHBin bins[NUM_SAH_BINS];
					for (uint32_t b = 0; b < NUM_SAH_BINS; ++b)
					{
						bins[b].bounds.reset();
						bins[b].count = 0u;
					}

					const float scale = static_cast<float>(NUM_SAH_BINS) / cExtent;
					for (uint32_t i = begin; i < end; ++i)
					{
						const PrimInfo& p = ctx.prims[ctx.primIndices[i]];
						const float cv = p.cent[axis];
						int b = 0;
						if (std::isfinite(cv))
						{
							const float f = (cv - cMin) * scale;
							if (f >= static_cast<float>(NUM_SAH_BINS - 1u))
								b = static_cast<int>(NUM_SAH_BINS) - 1;
							else if (f > 0.0f)
								b = static_cast<int>(f);
						}
						bins[b].bounds.expand(p.bounds);
						bins[b].count++;
					}

					float    leftArea[NUM_SAH_BINS - 1];
					uint32_t leftCount[NUM_SAH_BINS - 1];
					AABB     acc;
					acc.reset();
					uint32_t accCount = 0u;
					for (uint32_t s = 0; s < NUM_SAH_BINS - 1; ++s)
					{
						acc.expand(bins[s].bounds);
						accCount += bins[s].count;
						leftArea[s]  = acc.half_area();
						leftCount[s] = accCount;
					}

					acc.reset();
					accCount = 0u;
					for (int s = static_cast<int>(NUM_SAH_BINS) - 2; s >= 0; --s)
					{
						acc.expand(bins[s + 1].bounds);
						accCount += bins[s + 1].count;
						const uint32_t lc = leftCount[s];
						if (lc == 0u || accCount == 0u)
							continue;
						const float cost =
							static_cast<float>(lc) * leftArea[s] +
							static_cast<float>(accCount) * acc.half_area();
						if (cost < bestCost)
						{
							bestCost     = cost;
							bestAxis     = axis;
							bestSplitBin = s;
							bestMin      = cMin;
							bestScale    = scale;
						}
					}
				}

				if (bestAxis >= 0)
				{
					uint32_t i = begin;
					uint32_t j = end;
					while (i < j)
					{
						const PrimInfo& p = ctx.prims[ctx.primIndices[i]];
						const float cv = p.cent[bestAxis];
						int b = 0;
						if (std::isfinite(cv))
						{
							const float f = (cv - bestMin) * bestScale;
							if (f >= static_cast<float>(NUM_SAH_BINS - 1u))
								b = static_cast<int>(NUM_SAH_BINS) - 1;
							else if (f > 0.0f)
								b = static_cast<int>(f);
						}
						if (b <= bestSplitBin)
						{
							++i;
						}
						else
						{
							--j;
							const uint32_t tmp = ctx.primIndices[i];
							ctx.primIndices[i] = ctx.primIndices[j];
							ctx.primIndices[j] = tmp;
						}
					}
					if (i > begin && i < end)
					{
						mid = i;
						partitioned = true;
					}
				}
			}

			// When SAH finds no split or max SAH depth is reached, use a guaranteed
			// balanced median split so BVH depth stays strictly logarithmic (< BVH4_STACK_CAP).
			if (!partitioned)
			{
				mid = begin + (count >> 1);
			}

			const uint32_t leftIdx  = ctx.nextNode.fetch_add(2u, std::memory_order_relaxed);
			const uint32_t rightIdx = leftIdx + 1u;

			BVH2Node& node = ctx.nodes[nodeIdx];
			node.bounds   = bounds;
			node.left     = leftIdx;
			node.right    = rightIdx;
			node.triCount = 0u;

			if (count >= PARALLEL_BUILD_THRESH)
			{
				tbb::task_group tg;
				tg.run([&ctx, leftIdx, begin, mid, depth]()
				{
					build_bvh2_recursive(ctx, leftIdx, begin, mid, depth + 1u);
				});
				build_bvh2_recursive(ctx, rightIdx, mid, end, depth + 1u);
				tg.wait();
			}
			else
			{
				build_bvh2_recursive(ctx, leftIdx, begin, mid, depth + 1u);
				build_bvh2_recursive(ctx, rightIdx, mid, end, depth + 1u);
			}
		}

		void collapse_bvh2_to_bvh4(
			const BVH2Node* bvh2,
			uint32_t        bvh2Idx,
			BVH4Node*       bvh4Nodes,
			uint32_t&       bvh4Count,
			uint32_t        outIdx)
		{
			uint32_t children[4];
			uint32_t numChildren = 2u;
			children[0] = bvh2[bvh2Idx].left;
			children[1] = bvh2[bvh2Idx].right;

			while (numChildren < 4u)
			{
				int   bestSlot = -1;
				float bestArea = -1.0f;
				for (uint32_t i = 0; i < numChildren; ++i)
				{
					const BVH2Node& ch = bvh2[children[i]];
					if (ch.triCount == 0u)
					{
						const float area = ch.bounds.half_area();
						if (area > bestArea)
						{
							bestArea = area;
							bestSlot = static_cast<int>(i);
						}
					}
				}
				if (bestSlot < 0)
					break;

				const BVH2Node& expand = bvh2[children[bestSlot]];
				children[bestSlot]     = expand.left;
				children[numChildren++] = expand.right;
			}

			// Allocate child BVH4 nodes in preorder for cache locality, then populate outIdx
			uint32_t childOutIndices[4] = { 0u, 0u, 0u, 0u };
			BVH4Node& dst = bvh4Nodes[outIdx];
			for (uint32_t i = 0; i < numChildren; ++i)
			{
				const BVH2Node& ch = bvh2[children[i]];
				dst.minX[i] = ch.bounds.min[0];
				dst.maxX[i] = ch.bounds.max[0];
				dst.minY[i] = ch.bounds.min[1];
				dst.maxY[i] = ch.bounds.max[1];
				dst.minZ[i] = ch.bounds.min[2];
				dst.maxZ[i] = ch.bounds.max[2];
				if (ch.triCount > 0u)
				{
					dst.child[i] = bvh4_encode_leaf(ch.left, ch.triCount);
				}
				else
				{
					const uint32_t cIdx = bvh4Count++;
					dst.child[i]        = cIdx;
					childOutIndices[i]  = cIdx;
				}
			}
			for (uint32_t i = numChildren; i < 4u; ++i)
			{
				dst.minX[i]  =  FLT_MAX;
				dst.maxX[i]  = -FLT_MAX;
				dst.minY[i]  =  FLT_MAX;
				dst.maxY[i]  = -FLT_MAX;
				dst.minZ[i]  =  FLT_MAX;
				dst.maxZ[i]  = -FLT_MAX;
				dst.child[i] = BVH4_EMPTY;
			}
			dst._pad[0] = dst._pad[1] = dst._pad[2] = dst._pad[3] = 0u;

			for (uint32_t i = 0; i < numChildren; ++i)
			{
				if (bvh2[children[i]].triCount == 0u)
				{
					collapse_bvh2_to_bvh4(bvh2, children[i], bvh4Nodes, bvh4Count, childOutIndices[i]);
				}
			}
		}

		// Compute valid-child bitmask (bits 0..3 set where child[c] != BVH4_EMPTY)
		inline uint32_t valid_child_mask_sse2(const BVH4Node& node)
		{
			const __m128i vc  = _mm_load_si128(reinterpret_cast<const __m128i*>(node.child));
			const __m128i ve  = _mm_set1_epi32(static_cast<int>(BVH4_EMPTY));
			const int eqBits  = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vc, ve)));
			return static_cast<uint32_t>((~eqBits) & 0xF);
		}
	} // anonymous namespace

	// =========================================================================
	// Build & Destroy
	// =========================================================================

	BVH4Tree* bvh4_build(const BVH4Vec3* verts, uint32_t vertsCount, const BVH4Tri* tris, uint32_t trisCount)
	{
		if (!verts || !tris || vertsCount == 0u || trisCount == 0u || trisCount > BVH4_MAX_TRIS)
			return nullptr;

		BVH4Tree* tree = static_cast<BVH4Tree*>(std::malloc(sizeof(BVH4Tree)));
		if (!tree)
			return nullptr;
		new (tree) BVH4Tree();

		uint32_t* primIndices = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(trisCount) * sizeof(uint32_t)));
		if (!primIndices)
		{
			std::free(tree);
			return nullptr;
		}
		tree->primIndices = primIndices;
		tree->primCount   = trisCount;

		// Tiny mesh fast path: 1..BVH4_MAX_LEAF triangles -> single root node with child[0] = leaf
		if (trisCount <= BVH4_MAX_LEAF)
		{
			BVH4Node* rootNode = static_cast<BVH4Node*>(_aligned_malloc(sizeof(BVH4Node), 64));
			if (!rootNode)
			{
				bvh4_destroy(tree);
				return nullptr;
			}
			AABB rootBox;
			rootBox.reset();
			for (uint32_t i = 0; i < trisCount; ++i)
			{
				primIndices[i] = i;
				const BVH4Tri& t = tris[i];
				const BVH4Vec3& v0 = verts[t.verts[0]];
				const BVH4Vec3& v1 = verts[t.verts[1]];
				const BVH4Vec3& v2 = verts[t.verts[2]];
				rootBox.expand(v0.x, v0.y, v0.z);
				rootBox.expand(v1.x, v1.y, v1.z);
				rootBox.expand(v2.x, v2.y, v2.z);
			}

			rootNode->minX[0]  = rootBox.min[0];
			rootNode->maxX[0]  = rootBox.max[0];
			rootNode->minY[0]  = rootBox.min[1];
			rootNode->maxY[0]  = rootBox.max[1];
			rootNode->minZ[0]  = rootBox.min[2];
			rootNode->maxZ[0]  = rootBox.max[2];
			rootNode->child[0] = bvh4_encode_leaf(0u, trisCount);
			for (uint32_t c = 1u; c < 4u; ++c)
			{
				rootNode->minX[c]  =  FLT_MAX;
				rootNode->maxX[c]  = -FLT_MAX;
				rootNode->minY[c]  =  FLT_MAX;
				rootNode->maxY[c]  = -FLT_MAX;
				rootNode->minZ[c]  =  FLT_MAX;
				rootNode->maxZ[c]  = -FLT_MAX;
				rootNode->child[c] = BVH4_EMPTY;
			}
			rootNode->_pad[0] = rootNode->_pad[1] = rootNode->_pad[2] = rootNode->_pad[3] = 0u;

			tree->nodes      = rootNode;
			tree->nodeCount  = 1u;
			tree->rootMin[0] = rootBox.min[0]; tree->rootMin[1] = rootBox.min[1]; tree->rootMin[2] = rootBox.min[2];
			tree->rootMax[0] = rootBox.max[0]; tree->rootMax[1] = rootBox.max[1]; tree->rootMax[2] = rootBox.max[2];
			return tree;
		}

		// Allocate temporary per-primitive info & BVH2 node buffer (strict upper bound: 2 * trisCount)
		PrimInfo* prims = static_cast<PrimInfo*>(std::malloc(static_cast<size_t>(trisCount) * sizeof(PrimInfo)));
		const uint32_t maxBvh2Nodes = trisCount * 2u;
		BVH2Node* bvh2Nodes = static_cast<BVH2Node*>(std::malloc(static_cast<size_t>(maxBvh2Nodes) * sizeof(BVH2Node)));
		if (!prims || !bvh2Nodes)
		{
			std::free(prims);
			std::free(bvh2Nodes);
			bvh4_destroy(tree);
			return nullptr;
		}

		auto computePrim = [verts, tris, prims, primIndices](uint32_t i)
		{
			primIndices[i] = i;
			const BVH4Tri&  t  = tris[i];
			const BVH4Vec3& v0 = verts[t.verts[0]];
			const BVH4Vec3& v1 = verts[t.verts[1]];
			const BVH4Vec3& v2 = verts[t.verts[2]];

			float minX = v0.x, maxX = v0.x;
			if (v1.x < minX) minX = v1.x; if (v1.x > maxX) maxX = v1.x;
			if (v2.x < minX) minX = v2.x; if (v2.x > maxX) maxX = v2.x;

			float minY = v0.y, maxY = v0.y;
			if (v1.y < minY) minY = v1.y; if (v1.y > maxY) maxY = v1.y;
			if (v2.y < minY) minY = v2.y; if (v2.y > maxY) maxY = v2.y;

			float minZ = v0.z, maxZ = v0.z;
			if (v1.z < minZ) minZ = v1.z; if (v1.z > maxZ) maxZ = v1.z;
			if (v2.z < minZ) minZ = v2.z; if (v2.z > maxZ) maxZ = v2.z;

			PrimInfo& p = prims[i];
			p.bounds.min[0] = minX; p.bounds.max[0] = maxX;
			p.bounds.min[1] = minY; p.bounds.max[1] = maxY;
			p.bounds.min[2] = minZ; p.bounds.max[2] = maxZ;
			p.cent[0] = 0.5f * (minX + maxX);
			p.cent[1] = 0.5f * (minY + maxY);
			p.cent[2] = 0.5f * (minZ + maxZ);
		};

		if (trisCount >= PARALLEL_PRIM_THRESH)
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, trisCount, 2048u),
				[&computePrim](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t i = r.begin(); i < r.end(); ++i)
						computePrim(i);
				});
		}
		else
		{
			for (uint32_t i = 0; i < trisCount; ++i)
				computePrim(i);
		}

		BVH2BuildCtx ctx;
		ctx.prims       = prims;
		ctx.primIndices = primIndices;
		ctx.nodes       = bvh2Nodes;
		ctx.nextNode.store(1u, std::memory_order_relaxed);
		ctx.maxNodes    = maxBvh2Nodes;

		build_bvh2_recursive(ctx, 0u, 0u, trisCount, 0u);
		std::free(prims);
		prims = nullptr;

		const uint32_t bvh2Used     = ctx.nextNode.load(std::memory_order_relaxed);
		const uint32_t maxBvh4Nodes = (bvh2Used >> 1) + 2u;
		BVH4Node* tempBvh4 = static_cast<BVH4Node*>(_aligned_malloc(static_cast<size_t>(maxBvh4Nodes) * sizeof(BVH4Node), 64));
		if (!tempBvh4)
		{
			std::free(bvh2Nodes);
			bvh4_destroy(tree);
			return nullptr;
		}

		uint32_t bvh4Count = 1u;
		collapse_bvh2_to_bvh4(bvh2Nodes, 0u, tempBvh4, bvh4Count, 0u);

		tree->rootMin[0] = bvh2Nodes[0].bounds.min[0];
		tree->rootMin[1] = bvh2Nodes[0].bounds.min[1];
		tree->rootMin[2] = bvh2Nodes[0].bounds.min[2];
		tree->rootMax[0] = bvh2Nodes[0].bounds.max[0];
		tree->rootMax[1] = bvh2Nodes[0].bounds.max[1];
		tree->rootMax[2] = bvh2Nodes[0].bounds.max[2];

		std::free(bvh2Nodes);
		bvh2Nodes = nullptr;

		// Shrink to exact 64-byte aligned node count
		BVH4Node* finalNodes = static_cast<BVH4Node*>(_aligned_malloc(static_cast<size_t>(bvh4Count) * sizeof(BVH4Node), 64));
		if (!finalNodes)
		{
			_aligned_free(tempBvh4);
			bvh4_destroy(tree);
			return nullptr;
		}
		std::memcpy(finalNodes, tempBvh4, static_cast<size_t>(bvh4Count) * sizeof(BVH4Node));
		_aligned_free(tempBvh4);

		tree->nodes     = finalNodes;
		tree->nodeCount = bvh4Count;
		return tree;
	}

	void bvh4_destroy(BVH4Tree*& tree)
	{
		if (!tree)
			return;
		if (tree->nodes)
		{
			_aligned_free(tree->nodes);
			tree->nodes = nullptr;
		}
		if (tree->primIndices)
		{
			std::free(tree->primIndices);
			tree->primIndices = nullptr;
		}
		tree->nodeCount = 0u;
		tree->primCount = 0u;
		std::free(tree);
		tree = nullptr;
	}

	// =========================================================================
	// SSE2 / Scalar Fallback Traversal Kernels (safe on all x64 CPUs)
	// =========================================================================

	namespace bvh4_scalar
	{
		template <bool UsePrecomputedMulAdd, bool SortFrontToBack>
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

			if constexpr (UsePrecomputedMulAdd)
			{
				for (int k = 0; k < 3; ++k)
				{
					const float d = (k == 0) ? dir.x : ((k == 1) ? dir.y : dir.z);
					const float o = (k == 0) ? orig.x : ((k == 1) ? orig.y : orig.z);
					invDir[k]  = 1.0f / d;
					negSign[k] = invDir[k] < 0.0f;
					const double negExact = -static_cast<double>(o) * static_cast<double>(invDir[k]);
					const double err      = 4.0 * static_cast<double>(FLT_EPSILON) * std::fabs(negExact);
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

			const __m128 vOrigX   = _mm_set1_ps(orig.x);
			const __m128 vOrigY   = _mm_set1_ps(orig.y);
			const __m128 vOrigZ   = _mm_set1_ps(orig.z);
			const __m128 vInvX    = _mm_set1_ps(invDir[0]);
			const __m128 vInvY    = _mm_set1_ps(invDir[1]);
			const __m128 vInvZ    = _mm_set1_ps(invDir[2]);
			const __m128 vNegLoX  = _mm_set1_ps(negLo[0]);
			const __m128 vNegHiX  = _mm_set1_ps(negHi[0]);
			const __m128 vNegLoY  = _mm_set1_ps(negLo[1]);
			const __m128 vNegHiY  = _mm_set1_ps(negHi[1]);
			const __m128 vNegLoZ  = _mm_set1_ps(negLo[2]);
			const __m128 vNegHiZ  = _mm_set1_ps(negHi[2]);
			const __m128 vZero    = _mm_setzero_ps();
			const __m128 vRob     = _mm_set1_ps(1.000002f);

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
				if constexpr (UsePrecomputedMulAdd)
				{
					txMin = _mm_add_ps(_mm_mul_ps(nearX, vInvX), vNegLoX);
					txMax = _mm_add_ps(_mm_mul_ps(farX,  vInvX), vNegHiX);
					tyMin = _mm_add_ps(_mm_mul_ps(nearY, vInvY), vNegLoY);
					tyMax = _mm_add_ps(_mm_mul_ps(farY,  vInvY), vNegHiY);
					tzMin = _mm_add_ps(_mm_mul_ps(nearZ, vInvZ), vNegLoZ);
					tzMax = _mm_add_ps(_mm_mul_ps(farZ,  vInvZ), vNegHiZ);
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
				// Strict operand order: vZero / vRange as second arg keeps non-NaN if tx/ty/tz is NaN (0 * INF)
				__m128 tNear = _mm_max_ps(txMin, vZero);
				tNear        = _mm_max_ps(tyMin, tNear);
				tNear        = _mm_max_ps(tzMin, tNear);

				__m128 tFar  = _mm_min_ps(txMax, vRange);
				tFar         = _mm_min_ps(tyMax, tFar);
				tFar         = _mm_min_ps(tzMax, tFar);

				const __m128 tFarSafe = _mm_mul_ps(tFar, vRob);
				const __m128 cmpHit   = _mm_and_ps(_mm_cmple_ps(tNear, tFarSafe), _mm_cmple_ps(tNear, vRange));
				uint32_t hitMask      = static_cast<uint32_t>(_mm_movemask_ps(cmpHit)) & valid_child_mask_sse2(node);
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
						unsigned long lane;
						_BitScanForward(&lane, hitMask);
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
						unsigned long lane;
						_BitScanForward(&lane, hitMask);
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

				uint32_t hitMask = static_cast<uint32_t>(_mm_movemask_ps(overlap)) & valid_child_mask_sse2(node);
				while (hitMask)
				{
					unsigned long lane;
					_BitScanForward(&lane, hitMask);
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

			const BVH4Node* nodes       = tree->nodes;
			const uint32_t* primIndices = tree->primIndices;
			const __m128    vZero       = _mm_setzero_ps();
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

				uint32_t aliveMask = valid_child_mask_sse2(node);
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
						unsigned long p;
						_BitScanForward(&p, activePlanes);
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

						const __m128 nearCls = _mm_add_ps(
							_mm_add_ps(_mm_mul_ps(vnx, nearX), _mm_mul_ps(vny, nearY)),
							_mm_add_ps(_mm_mul_ps(vnz, nearZ), vd));
						const int outBits = _mm_movemask_ps(_mm_cmpgt_ps(nearCls, vZero));
						aliveMask &= ~static_cast<uint32_t>(outBits);
						if (!aliveMask)
							break;

						const __m128 farCls = _mm_add_ps(
							_mm_add_ps(_mm_mul_ps(vnx, farX), _mm_mul_ps(vny, farY)),
							_mm_add_ps(_mm_mul_ps(vnz, farZ), vd));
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
					unsigned long lane;
					_BitScanForward(&lane, aliveMask);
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

			const __m128 vHalf = _mm_set1_ps(0.5f);
			const __m128 vAbsMask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));

			const __m128 vTx = _mm_set1_ps(obb.translate[0]);
			const __m128 vTy = _mm_set1_ps(obb.translate[1]);
			const __m128 vTz = _mm_set1_ps(obb.translate[2]);

			const __m128 vHx = _mm_set1_ps(obb.halfsize[0]);
			const __m128 vHy = _mm_set1_ps(obb.halfsize[1]);
			const __m128 vHz = _mm_set1_ps(obb.halfsize[2]);

			// World-axis OBB projection radii (constant per query)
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

				uint32_t hitMask = static_cast<uint32_t>(_mm_movemask_ps(ok)) & valid_child_mask_sse2(node);
				if (!hitMask)
					continue;

				// 3 OBB axes
				const __m128 p0 = _mm_and_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, vR00), _mm_mul_ps(dy, vR01)), _mm_mul_ps(dz, vR02)), vAbsMask);
				const __m128 r0 = _mm_add_ps(vHx, _mm_add_ps(_mm_add_ps(_mm_mul_ps(ex, vA00), _mm_mul_ps(ey, vA01)), _mm_mul_ps(ez, vA02)));
				__m128 obbOk = _mm_cmple_ps(p0, r0);

				const __m128 p1 = _mm_and_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, vR10), _mm_mul_ps(dy, vR11)), _mm_mul_ps(dz, vR12)), vAbsMask);
				const __m128 r1 = _mm_add_ps(vHy, _mm_add_ps(_mm_add_ps(_mm_mul_ps(ex, vA10), _mm_mul_ps(ey, vA11)), _mm_mul_ps(ez, vA12)));
				obbOk = _mm_and_ps(obbOk, _mm_cmple_ps(p1, r1));

				const __m128 p2 = _mm_and_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, vR20), _mm_mul_ps(dy, vR21)), _mm_mul_ps(dz, vR22)), vAbsMask);
				const __m128 r2 = _mm_add_ps(vHz, _mm_add_ps(_mm_add_ps(_mm_mul_ps(ex, vA20), _mm_mul_ps(ey, vA21)), _mm_mul_ps(ez, vA22)));
				obbOk = _mm_and_ps(obbOk, _mm_cmple_ps(p2, r2));

				hitMask &= static_cast<uint32_t>(_mm_movemask_ps(obbOk));
				while (hitMask)
				{
					unsigned long lane;
					_BitScanForward(&lane, hitMask);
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
	} // namespace bvh4_scalar

	// =========================================================================
	// Runtime CPUID Dispatch Entry Points
	// =========================================================================

	void bvh4_ray_query(
		const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
		const BVH4Vec3& orig, const BVH4Vec3& dir, float range,
		bool cull, bool onlyFirst, bool onlyNearest,
		BVH4RayEmitFn emitFn, void* ctx)
	{
		if (xrSIMD::IsAVX2Active())
			bvh4_avx2::ray_query(tree, verts, tris, orig, dir, range, cull, onlyFirst, onlyNearest, emitFn, ctx);
		else
			bvh4_scalar::ray_query(tree, verts, tris, orig, dir, range, cull, onlyFirst, onlyNearest, emitFn, ctx);
	}

	void bvh4_box_query(
		const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
		const BVH4Vec3& center, const BVH4Vec3& halfExtents,
		bool fullTest, bool onlyFirst,
		BVH4PrimEmitFn emitFn, void* ctx)
	{
		if (xrSIMD::IsAVX2Active())
			bvh4_avx2::box_query(tree, verts, tris, center, halfExtents, fullTest, onlyFirst, emitFn, ctx);
		else
			bvh4_scalar::box_query(tree, verts, tris, center, halfExtents, fullTest, onlyFirst, emitFn, ctx);
	}

	void bvh4_frustum_query(
		const BVH4Tree* tree, const BVH4Plane* planes, uint32_t planeCount, uint32_t initMask,
		bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx)
	{
		if (xrSIMD::IsAVX2Active())
			bvh4_avx2::frustum_query(tree, planes, planeCount, initMask, onlyFirst, emitFn, ctx);
		else
			bvh4_scalar::frustum_query(tree, planes, planeCount, initMask, onlyFirst, emitFn, ctx);
	}

	void bvh4_obb_query(
		const BVH4Tree* tree, const BVH4OBB& obb,
		bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx)
	{
		if (xrSIMD::IsAVX2Active())
			bvh4_avx2::obb_query(tree, obb, onlyFirst, emitFn, ctx);
		else
			bvh4_scalar::obb_query(tree, obb, onlyFirst, emitFn, ctx);
	}
}
