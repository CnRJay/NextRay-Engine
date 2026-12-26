#pragma once

// ============================================================================
// xrCDB Wide BVH4 (4-wide SIMD / AVX2+FMA3 with SSE2 Fallback)
// ============================================================================
// Self-contained header (no stdafx.h / xrCore.h / Opcode.h dependency) so the
// per-TU /arch:AVX2 translation unit (xrCDB_bvh4_avx2.cpp) compiles cleanly
// without PCH and without leaking AVX2 codegen into non-AVX2 engine code.

#include <cstdint>
#include <cstddef>
#include <cfloat>
#include <cmath>

namespace CDB
{
	static constexpr uint32_t BVH4_EMPTY       = 0xFFFFFFFFu;
	static constexpr uint32_t BVH4_LEAF_BIT    = 0x80000000u;
	static constexpr uint32_t BVH4_COUNT_SHIFT = 27u;
	static constexpr uint32_t BVH4_START_MASK  = (1u << BVH4_COUNT_SHIFT) - 1u; // 0x07FFFFFFu
	static constexpr uint32_t BVH4_MAX_LEAF    = 4u;
	static constexpr uint32_t BVH4_MAX_TRIS    = BVH4_START_MASK - 16u;
	static constexpr uint32_t BVH4_STACK_CAP   = 256u;
	static constexpr float    BVH4_RAY_EPS     = 0.0000100f; // matches xrCore EPS

	// POD mirrors of Fvector, CDB::TRI, CFrustum plane, Fobb (verified by static_assert in xrCDB_bvh4.cpp)
	struct BVH4Vec3
	{
		float x, y, z;
	};

	struct BVH4Tri
	{
		uint32_t verts[3];
		uint32_t dummy;
	};

	struct BVH4Plane
	{
		float nx, ny, nz, d;
	};

	struct BVH4OBB
	{
		float rot[3][3];    // row 0 = i, row 1 = j, row 2 = k
		float translate[3];
		float halfsize[3];
	};

	struct BVH4RayHit
	{
		uint32_t id;
		float    range;
		float    u;
		float    v;
	};

	using BVH4RayEmitFn        = void (*)(void* ctx, uint32_t prim, float range, float u, float v);
	using BVH4PrimEmitFn       = void (*)(void* ctx, uint32_t prim);
	using BVH4PrimFilterEmitFn = bool (*)(void* ctx, uint32_t prim);

	struct alignas(64) BVH4Node
	{
		float    minX[4], maxX[4]; // 32B
		float    minY[4], maxY[4]; // 32B
		float    minZ[4], maxZ[4]; // 32B
		uint32_t child[4];         // 16B: 0xFFFFFFFF = empty; bit31==0 -> internal node idx; bit31==1 -> leaf: bits[30:27]=(count-1) [1..16], bits[26:0]=triStart
		uint32_t _pad[4];          // 16B
	};
	static_assert(sizeof(BVH4Node) == 128, "BVH4Node must be exactly 128 bytes");
	static_assert(alignof(BVH4Node) == 64, "BVH4Node must be 64-byte aligned");

	struct BVH4Tree
	{
		BVH4Node* nodes       = nullptr;
		uint32_t* primIndices = nullptr;
		uint32_t  nodeCount   = 0;
		uint32_t  primCount   = 0;
		float     rootMin[3]  = { 0.0f, 0.0f, 0.0f };
		float     rootMax[3]  = { 0.0f, 0.0f, 0.0f };

		uint32_t memory_bytes() const
		{
			const size_t total =
				sizeof(BVH4Tree) +
				static_cast<size_t>(nodeCount) * sizeof(BVH4Node) +
				static_cast<size_t>(primCount) * sizeof(uint32_t);
			return static_cast<uint32_t>(total);
		}
	};

	// Leaf encoding helpers (static inline to prevent COMDAT / ODR AVX2 ISA contamination across TUs)
	static inline uint32_t bvh4_encode_leaf(uint32_t triStart, uint32_t triCount)
	{
		return BVH4_LEAF_BIT | ((triCount - 1u) << BVH4_COUNT_SHIFT) | (triStart & BVH4_START_MASK);
	}

	static inline bool bvh4_is_empty(uint32_t c)
	{
		return c == BVH4_EMPTY;
	}

	static inline bool bvh4_is_leaf(uint32_t c)
	{
		return (c != BVH4_EMPTY) && ((c & BVH4_LEAF_BIT) != 0u);
	}

	static inline uint32_t bvh4_leaf_start(uint32_t c)
	{
		return c & BVH4_START_MASK;
	}

	static inline uint32_t bvh4_leaf_count(uint32_t c)
	{
		return ((c >> BVH4_COUNT_SHIFT) & 0xFu) + 1u;
	}

	// =========================================================================
	// Exact Legacy Leaf Intersection Helpers (shared by SSE2 and AVX2 kernels)
	// =========================================================================

	// Exact Moller-Trumbore matching legacy xrCDB_ray.cpp:89-139
	static inline bool bvh4_ray_tri(
		const BVH4Vec3& orig,
		const BVH4Vec3& dir,
		const BVH4Vec3& p0,
		const BVH4Vec3& p1,
		const BVH4Vec3& p2,
		bool cull,
		float& outU,
		float& outV,
		float& outRange)
	{
		const float e1x = p1.x - p0.x, e1y = p1.y - p0.y, e1z = p1.z - p0.z;
		const float e2x = p2.x - p0.x, e2y = p2.y - p0.y, e2z = p2.z - p0.z;

		// pvec = cross(dir, edge2)
		const float pvx = dir.y * e2z - dir.z * e2y;
		const float pvy = dir.z * e2x - dir.x * e2z;
		const float pvz = dir.x * e2y - dir.y * e2x;

		const float det = e1x * pvx + e1y * pvy + e1z * pvz;
		if (cull)
		{
			if (det < BVH4_RAY_EPS)
				return false;
			const float tvx = orig.x - p0.x, tvy = orig.y - p0.y, tvz = orig.z - p0.z;
			float u = tvx * pvx + tvy * pvy + tvz * pvz;
			if (u < 0.0f || u > det)
				return false;
			// qvec = cross(tvec, edge1)
			const float qvx = tvy * e1z - tvz * e1y;
			const float qvy = tvz * e1x - tvx * e1z;
			const float qvz = tvx * e1y - tvy * e1x;
			float v = dir.x * qvx + dir.y * qvy + dir.z * qvz;
			if (v < 0.0f || u + v > det)
				return false;
			float r = e2x * qvx + e2y * qvy + e2z * qvz;
			const float invDet = 1.0f / det;
			outRange = r * invDet;
			outU     = u * invDet;
			outV     = v * invDet;
		}
		else
		{
			if (det > -BVH4_RAY_EPS && det < BVH4_RAY_EPS)
				return false;
			const float invDet = 1.0f / det;
			const float tvx = orig.x - p0.x, tvy = orig.y - p0.y, tvz = orig.z - p0.z;
			const float u = (tvx * pvx + tvy * pvy + tvz * pvz) * invDet;
			if (u < 0.0f || u > 1.0f)
				return false;
			// qvec = cross(tvec, edge1)
			const float qvx = tvy * e1z - tvz * e1y;
			const float qvy = tvz * e1x - tvx * e1z;
			const float qvz = tvx * e1y - tvy * e1x;
			const float v = (dir.x * qvx + dir.y * qvy + dir.z * qvz) * invDet;
			if (v < 0.0f || u + v > 1.0f)
				return false;
			outRange = (e2x * qvx + e2y * qvy + e2z * qvz) * invDet;
			outU     = u;
			outV     = v;
		}
		return true;
	}

	// Exact AABB-vs-Triangle Class-II / Class-III test matching legacy xrCDB_box.cpp:19-201
	static inline bool bvh4_box_tri(
		const BVH4Vec3& center,
		const BVH4Vec3& extents,
		const BVH4Vec3& p0,
		const BVH4Vec3& p1,
		const BVH4Vec3& p2,
		bool fullTest)
	{
		float mn, mx;

		// X axis
		const float v0x = p0.x - center.x;
		const float v1x = p1.x - center.x;
		const float v2x = p2.x - center.x;
		mn = mx = v0x;
		if (v1x < mn) mn = v1x;
		if (v1x > mx) mx = v1x;
		if (v2x < mn) mn = v2x;
		if (v2x > mx) mx = v2x;
		if (mn > extents.x || mx < -extents.x)
			return false;

		// Y axis
		const float v0y = p0.y - center.y;
		const float v1y = p1.y - center.y;
		const float v2y = p2.y - center.y;
		mn = mx = v0y;
		if (v1y < mn) mn = v1y;
		if (v1y > mx) mx = v1y;
		if (v2y < mn) mn = v2y;
		if (v2y > mx) mx = v2y;
		if (mn > extents.y || mx < -extents.y)
			return false;

		// Z axis
		const float v0z = p0.z - center.z;
		const float v1z = p1.z - center.z;
		const float v2z = p2.z - center.z;
		mn = mx = v0z;
		if (v1z < mn) mn = v1z;
		if (v1z > mx) mx = v1z;
		if (v2z < mn) mn = v2z;
		if (v2z > mx) mx = v2z;
		if (mn > extents.z || mx < -extents.z)
			return false;

		// Plane-box overlap
		const float e0x = v1x - v0x, e0y = v1y - v0y, e0z = v1z - v0z;
		const float e1x = v2x - v1x, e1y = v2y - v1y, e1z = v2z - v1z;
		const float nx = e0y * e1z - e0z * e1y;
		const float ny = e0z * e1x - e0x * e1z;
		const float nz = e0x * e1y - e0y * e1x;
		const float d  = -(nx * v0x + ny * v0y + nz * v0z);

		const float vminX = (nx > 0.0f) ? -extents.x :  extents.x;
		const float vmaxX = (nx > 0.0f) ?  extents.x : -extents.x;
		const float vminY = (ny > 0.0f) ? -extents.y :  extents.y;
		const float vmaxY = (ny > 0.0f) ?  extents.y : -extents.y;
		const float vminZ = (nz > 0.0f) ? -extents.z :  extents.z;
		const float vmaxZ = (nz > 0.0f) ?  extents.z : -extents.z;

		if ((nx * vminX + ny * vminY + nz * vminZ) + d > 0.0f)
			return false;
		if (!((nx * vmaxX + ny * vmaxY + nz * vmaxZ) + d >= 0.0f))
			return false;

		if (fullTest)
		{
			auto axisTestX = [&](float a, float b, float fa, float fb, float yA, float zA, float yB, float zB) -> bool
			{
				float lo = a * yA - b * zA;
				float hi = a * yB - b * zB;
				if (lo > hi) { const float t = hi; hi = lo; lo = t; }
				const float rad = fa * extents.y + fb * extents.z;
				return !(lo > rad || hi < -rad);
			};
			auto axisTestY = [&](float a, float b, float fa, float fb, float xA, float zA, float xB, float zB) -> bool
			{
				float lo = b * zA - a * xA;
				float hi = b * zB - a * xB;
				if (lo > hi) { const float t = hi; hi = lo; lo = t; }
				const float rad = fa * extents.x + fb * extents.z;
				return !(lo > rad || hi < -rad);
			};
			auto axisTestZ = [&](float a, float b, float fa, float fb, float xA, float yA, float xB, float yB) -> bool
			{
				float lo = a * xA - b * yA;
				float hi = a * xB - b * yB;
				if (lo > hi) { const float t = hi; hi = lo; lo = t; }
				const float rad = fa * extents.x + fb * extents.y;
				return !(lo > rad || hi < -rad);
			};

			const float fey0 = std::fabs(e0y);
			const float fez0 = std::fabs(e0z);
			if (!axisTestX(e0z, e0y, fez0, fey0, v0y, v0z, v2y, v2z)) return false;
			const float fex0 = std::fabs(e0x);
			if (!axisTestY(e0z, e0x, fez0, fex0, v0x, v0z, v2x, v2z)) return false;
			if (!axisTestZ(e0y, e0x, fey0, fex0, v1x, v1y, v2x, v2y)) return false;

			const float fey1 = std::fabs(e1y);
			const float fez1 = std::fabs(e1z);
			if (!axisTestX(e1z, e1y, fez1, fey1, v0y, v0z, v2y, v2z)) return false;
			const float fex1 = std::fabs(e1x);
			if (!axisTestY(e1z, e1x, fez1, fex1, v0x, v0z, v2x, v2z)) return false;
			if (!axisTestZ(e1y, e1x, fey1, fex1, v0x, v0y, v1x, v1y)) return false;

			const float e2x = p0.x - p2.x, e2y = p0.y - p2.y, e2z = p0.z - p2.z;
			const float fey2 = std::fabs(e2y);
			const float fez2 = std::fabs(e2z);
			if (!axisTestX(e2z, e2y, fez2, fey2, v0y, v0z, v1y, v1z)) return false;
			const float fex2 = std::fabs(e2x);
			if (!axisTestY(e2z, e2x, fez2, fex2, v0x, v0z, v1x, v1z)) return false;
			if (!axisTestZ(e2y, e2x, fey2, fex2, v1x, v1y, v2x, v2y)) return false;
		}
		return true;
	}

	// Build & Destroy
	BVH4Tree* bvh4_build(const BVH4Vec3* verts, uint32_t vertsCount, const BVH4Tri* tris, uint32_t trisCount);
	void      bvh4_destroy(BVH4Tree*& tree);

	// Runtime CPUID-dispatched query entry points (xrSIMD::IsAVX2Active())
	void bvh4_ray_query(
		const BVH4Tree* tree,
		const BVH4Vec3* verts,
		const BVH4Tri*  tris,
		const BVH4Vec3& orig,
		const BVH4Vec3& dir,
		float           range,
		bool            cull,
		bool            onlyFirst,
		bool            onlyNearest,
		BVH4RayEmitFn   emitFn,
		void*           ctx);

	void bvh4_box_query(
		const BVH4Tree* tree,
		const BVH4Vec3* verts,
		const BVH4Tri*  tris,
		const BVH4Vec3& center,
		const BVH4Vec3& halfExtents,
		bool            fullTest,
		bool            onlyFirst,
		BVH4PrimEmitFn  emitFn,
		void*           ctx);

	void bvh4_frustum_query(
		const BVH4Tree*      tree,
		const BVH4Plane*     planes,
		uint32_t             planeCount,
		uint32_t             initMask,
		bool                 onlyFirst,
		BVH4PrimFilterEmitFn emitFn,
		void*                ctx);

	void bvh4_obb_query(
		const BVH4Tree*      tree,
		const BVH4OBB&       obb,
		bool                 onlyFirst,
		BVH4PrimFilterEmitFn emitFn,
		void*                ctx);

	// Direct backend entry points (SSE2/Scalar fallback & AVX2+FMA3)
	namespace bvh4_scalar
	{
		void ray_query(
			const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
			const BVH4Vec3& orig, const BVH4Vec3& dir, float range,
			bool cull, bool onlyFirst, bool onlyNearest,
			BVH4RayEmitFn emitFn, void* ctx);

		void box_query(
			const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
			const BVH4Vec3& center, const BVH4Vec3& halfExtents,
			bool fullTest, bool onlyFirst,
			BVH4PrimEmitFn emitFn, void* ctx);

		void frustum_query(
			const BVH4Tree* tree, const BVH4Plane* planes, uint32_t planeCount, uint32_t initMask,
			bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx);

		void obb_query(
			const BVH4Tree* tree, const BVH4OBB& obb,
			bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx);
	}

	namespace bvh4_avx2
	{
		void ray_query(
			const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
			const BVH4Vec3& orig, const BVH4Vec3& dir, float range,
			bool cull, bool onlyFirst, bool onlyNearest,
			BVH4RayEmitFn emitFn, void* ctx);

		void box_query(
			const BVH4Tree* tree, const BVH4Vec3* verts, const BVH4Tri* tris,
			const BVH4Vec3& center, const BVH4Vec3& halfExtents,
			bool fullTest, bool onlyFirst,
			BVH4PrimEmitFn emitFn, void* ctx);

		void frustum_query(
			const BVH4Tree* tree, const BVH4Plane* planes, uint32_t planeCount, uint32_t initMask,
			bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx);

		void obb_query(
			const BVH4Tree* tree, const BVH4OBB& obb,
			bool onlyFirst, BVH4PrimFilterEmitFn emitFn, void* ctx);
	}
}
