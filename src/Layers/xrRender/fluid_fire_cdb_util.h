#pragma once

// ============================================================================
// Shared CDB Solid Geometry Voxelizer & Wind/Rain Shelter Probes
// Used by both DX12 R5 (r5_fluid_fire.cpp) and DX11 R4 (r4_fluid_fire.cpp).
// ============================================================================

#include "../../xrEngine/IGame_Level.h"
#include "../../xrEngine/GameMtlLib.h"
#include "../../xrCDB/xrCDB.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace FluidFireCdb
{
	inline bool IsPassableMaterial(u32 matIdx, u32 matCount)
	{
		if (matIdx >= matCount)
			return false;
		const SGameMtl* mtl = GMLib.GetMaterialByIdx(static_cast<u16>(matIdx));
		if (!mtl)
			return false;
		return mtl->Flags.is(SGameMtl::flPassable) || mtl->Flags.is(SGameMtl::flLiquid);
	}

	// Exact Akenine-Moller 3D Triangle-AABB Separating Axis Theorem overlap test.
	// Conservative voxelization guarantees thin crates, walls, and metal barrel rims
	// produce watertight solid boundaries without pinhole gas leaks.
	inline bool TriIntersectsBox(
		const Fvector& boxCenter,
		const Fvector& boxHalf,
		const Fvector& tv0,
		const Fvector& tv1,
		const Fvector& tv2)
	{
		const Fvector v0{ tv0.x - boxCenter.x, tv0.y - boxCenter.y, tv0.z - boxCenter.z };
		const Fvector v1{ tv1.x - boxCenter.x, tv1.y - boxCenter.y, tv1.z - boxCenter.z };
		const Fvector v2{ tv2.x - boxCenter.x, tv2.y - boxCenter.y, tv2.z - boxCenter.z };

		// 1. Test AABB face normals (X, Y, Z)
		if (std::min({ v0.x, v1.x, v2.x }) > boxHalf.x || std::max({ v0.x, v1.x, v2.x }) < -boxHalf.x) return false;
		if (std::min({ v0.y, v1.y, v2.y }) > boxHalf.y || std::max({ v0.y, v1.y, v2.y }) < -boxHalf.y) return false;
		if (std::min({ v0.z, v1.z, v2.z }) > boxHalf.z || std::max({ v0.z, v1.z, v2.z }) < -boxHalf.z) return false;

		const Fvector e0{ v1.x - v0.x, v1.y - v0.y, v1.z - v0.z };
		const Fvector e1{ v2.x - v1.x, v2.y - v1.y, v2.z - v1.z };
		const Fvector e2{ v0.x - v2.x, v0.y - v2.y, v0.z - v2.z };

		// 2. Test triangle plane normal
		const Fvector normal{
			e0.y * e1.z - e0.z * e1.y,
			e0.z * e1.x - e0.x * e1.z,
			e0.x * e1.y - e0.y * e1.x
		};
		const float planeD = normal.x * v0.x + normal.y * v0.y + normal.z * v0.z;
		const float rPlane = boxHalf.x * std::fabs(normal.x) + boxHalf.y * std::fabs(normal.y) + boxHalf.z * std::fabs(normal.z);
		if (std::fabs(planeD) > rPlane)
			return false;

		// 3. Test 9 edge cross-product axes
		auto testAxis = [&](float ax, float ay, float az) -> bool
		{
			const float p0 = ax * v0.x + ay * v0.y + az * v0.z;
			const float p1 = ax * v1.x + ay * v1.y + az * v1.z;
			const float p2 = ax * v2.x + ay * v2.y + az * v2.z;
			const float r = boxHalf.x * std::fabs(ax) + boxHalf.y * std::fabs(ay) + boxHalf.z * std::fabs(az);
			return !(std::min({ p0, p1, p2 }) > r || std::max({ p0, p1, p2 }) < -r);
		};

		const Fvector edges[3] = { e0, e1, e2 };
		for (int i = 0; i < 3; ++i)
		{
			const Fvector& e = edges[i];
			if (!testAxis(0.0f, -e.z, e.y)) return false;
			if (!testAxis(e.z, 0.0f, -e.x)) return false;
			if (!testAxis(-e.y, e.x, 0.0f)) return false;
		}
		return true;
	}

	// Detect a fire burning inside a drum: campfire zones carry no barrel tag, but a drum is a closed
	// ring of wall around the emitter while an open campfire is not. Returns false while level
	// collision is still loading (try again later); outWallRadius is 0 when there is no drum.
	inline bool DetectBarrelWall(const Fvector& worldPos, bool levelLoaded, float& outWallRadius)
	{
		outWallRadius = 0.0f;
		if (!levelLoaded || !g_pGameLevel)
			return false;
		CDB::MODEL* cform = g_pGameLevel->ObjectSpace.GetStaticModel();
		if (!cform || !cform->is_ready() || !cform->get_tris() || !cform->get_verts())
			return false;

		constexpr u32 kRays = 16;
		constexpr u32 kMinHits = 14;
		constexpr float kHeights[2] = { -0.20f, -0.10f };
		const u32 matCount = GMLib.CountMaterial();
		CDB::COLLIDER xrc;
		xrc.ray_options(0);

		float wall = 0.0f;
		for (const float h : kHeights)
		{
			const Fvector orig{ worldPos.x, worldPos.y + h, worldPos.z };
			float dist[kRays];
			u32 hitN = 0;
			for (u32 i = 0; i < kRays; ++i)
			{
				const float a = float(i) * (PI_MUL_2 / float(kRays));
				const Fvector dir{ std::cos(a), 0.0f, std::sin(a) };
				xrc.ray_query(cform, orig, dir, 0.80f);
				const int n = xrc.r_count();
				if (n <= 0)
					continue;
				const CDB::RESULT* hits = xrc.r_begin();
				float nearest = 1.0f;
				for (int k = 0; k < n; ++k)
				{
					if (!IsPassableMaterial(hits[k].material, matCount) && hits[k].range > 0.02f)
						nearest = std::min(nearest, hits[k].range);
				}
				if (nearest < 0.80f)
					dist[hitN++] = nearest;
			}
			if (hitN < kMinHits)
				return true;
			std::nth_element(dist, dist + hitN / 2u, dist + hitN);
			const float median = dist[hitN / 2u];
			if (median < 0.25f || median > 0.50f)
				return true;
			wall = std::max(wall, median); // logs leaning on the wall only shorten the lower ring
		}
		outWallRadius = wall;
		return true;
	}

	// Voxelize nearby static level solid geometry (crates, walls, ceilings, barrels, wreckage)
	// into an R8_UNORM-compatible byte grid (0 = fluid, 255 = solid).
	inline void VoxelizeSolidObstacles(
		const Fvector& boxMin,
		const Fvector& boxMax,
		const Fvector& emitterWorldPos,
		float emitterRadius,
		u32 flags,
		u32 gridW, u32 gridH, u32 gridD,
		float voxelSize,
		bool levelLoaded,
		std::vector<u8>& outVoxels)
	{
		const size_t totalVoxels = size_t(gridW) * size_t(gridH) * size_t(gridD);
		outVoxels.assign(totalVoxels, 0u);
		if (totalVoxels == 0 || voxelSize <= 1e-4f)
			return;

		const auto idx3 = [gridW, gridH](u32 x, u32 y, u32 z) -> size_t
		{
			return (size_t(z) * size_t(gridH) + size_t(y)) * size_t(gridW) + size_t(x);
		};

		// Solid ground plane at y == 0
		for (u32 z = 0; z < gridD; ++z)
		{
			for (u32 x = 0; x < gridW; ++x)
				outVoxels[idx3(x, 0u, z)] = 255u;
		}

		const bool isBarrel = ((flags & 1u) != 0u);
		const bool isJet    = ((flags & 2u) != 0u);
		const float invDx   = 1.0f / voxelSize;
		// Slight inflation (0.58 * dx) ensures watertight 26-connected voxelization for thin crate/barrel walls
		const Fvector voxHalf{ voxelSize * 0.58f, voxelSize * 0.58f, voxelSize * 0.58f };

		bool barrelHasGeometryRim = false;
		const float bedRadius  = isBarrel ? (emitterRadius * 0.80f) : emitterRadius;
		const float bedCenterY = isBarrel ? 0.16f : 0.10f;

		if (levelLoaded && g_pGameLevel)
		{
			CDB::MODEL* cform = g_pGameLevel->ObjectSpace.GetStaticModel();
			if (cform && cform->is_ready() &&
				cform->get_tris() && cform->get_verts())
			{
				const Fvector center{
					0.5f * (boxMin.x + boxMax.x),
					0.5f * (boxMin.y + boxMax.y),
					0.5f * (boxMin.z + boxMax.z)
				};
				const Fvector halfExt{
					0.5f * (boxMax.x - boxMin.x) + voxelSize,
					0.5f * (boxMax.y - boxMin.y) + voxelSize,
					0.5f * (boxMax.z - boxMin.z) + voxelSize
				};

				CDB::COLLIDER xrc;
				xrc.box_options(0);
				xrc.box_query(cform, center, halfExt);

				const int hitCount = xrc.r_count();
				const CDB::RESULT* hits = xrc.r_begin();
				const u32 matCount = GMLib.CountMaterial();

				for (int hi = 0; hi < hitCount; ++hi)
				{
					const CDB::RESULT& R = hits[hi];
					if (IsPassableMaterial(R.material, matCount))
						continue;

					const Fvector& a = R.verts[0];
					const Fvector& b = R.verts[1];
					const Fvector& c = R.verts[2];

					const float triMinX = std::min({ a.x, b.x, c.x });
					const float triMinY = std::min({ a.y, b.y, c.y });
					const float triMinZ = std::min({ a.z, b.z, c.z });
					const float triMaxX = std::max({ a.x, b.x, c.x });
					const float triMaxY = std::max({ a.y, b.y, c.y });
					const float triMaxZ = std::max({ a.z, b.z, c.z });

					const int x0 = std::max(0, int(std::floor((triMinX - boxMin.x) * invDx)));
					const int y0 = std::max(1, int(std::floor((triMinY - boxMin.y) * invDx)));
					const int z0 = std::max(0, int(std::floor((triMinZ - boxMin.z) * invDx)));
					const int x1 = std::min(int(gridW) - 1, int(std::floor((triMaxX - boxMin.x) * invDx)));
					const int y1 = std::min(int(gridH) - 1, int(std::floor((triMaxY - boxMin.y) * invDx)));
					const int z1 = std::min(int(gridD) - 1, int(std::floor((triMaxZ - boxMin.z) * invDx)));

					if (x0 > x1 || y0 > y1 || z0 > z1)
						continue;

					for (int z = z0; z <= z1; ++z)
					{
						const float cz = boxMin.z + (float(z) + 0.5f) * voxelSize;
						for (int y = y0; y <= y1; ++y)
						{
							const float cy = boxMin.y + (float(y) + 0.5f) * voxelSize;
							const float localY = cy - boxMin.y;
							for (int x = x0; x <= x1; ++x)
							{
								const size_t cell = idx3(u32(x), u32(y), u32(z));
								if (outVoxels[cell] != 0u)
									continue;

								const float cx = boxMin.x + (float(x) + 0.5f) * voxelSize;
								const Fvector voxC{ cx, cy, cz };
								if (!TriIntersectsBox(voxC, voxHalf, a, b, c))
									continue;

								// Keep the immediate fuel-injection core open so campfire log CDB never smothers the burner
								if (!isJet)
								{
									const float dxE = cx - emitterWorldPos.x;
									const float dzE = cz - emitterWorldPos.z;
									const float rXZ = std::sqrt(dxE * dxE + dzE * dzE);
									if (rXZ < bedRadius * 0.62f && localY < bedCenterY + 0.10f)
										continue;
									if (isBarrel && localY < 0.34f && rXZ >= bedRadius * 0.90f && rXZ <= bedRadius * 1.45f)
										barrelHasGeometryRim = true;
								}

								outVoxels[cell] = 255u;
							}
						}
					}
				}
			}
		}

		// Analytical barrel rim fallback if a burning barrel prop has simplified/missing CDB collision:
		// guarantees lower barrel gas is physically contained by a real solid wall (Neumann pressure + no-penetration)
		if (isBarrel && !barrelHasGeometryRim)
		{
			const float innerR = std::max(bedRadius * 1.04f, 0.20f);
			const float outerR = innerR + std::max(voxelSize * 2.2f, 0.04f);
			const u32 rimMaxY  = std::min<u32>(gridH - 1u, u32(std::ceil(0.32f * invDx)));

			for (u32 z = 0; z < gridD; ++z)
			{
				const float dzE = (boxMin.z + (float(z) + 0.5f) * voxelSize) - emitterWorldPos.z;
				for (u32 x = 0; x < gridW; ++x)
				{
					const float dxE = (boxMin.x + (float(x) + 0.5f) * voxelSize) - emitterWorldPos.x;
					const float rXZ = std::sqrt(dxE * dxE + dzE * dzE);
					if (rXZ >= innerR && rXZ <= outerR)
					{
						for (u32 y = 1u; y <= rimMaxY; ++y)
							outVoxels[idx3(x, y, z)] = 255u;
					}
				}
			}
		}
	}

	// Probe overhead sky exposure [0 = indoors/under roof .. 1 = open sky] and
	// upwind wall sheltering [0.08 = tightly sheltered by wall .. 1 = fully wind-exposed].
	inline void ProbeEnvironmentShelter(
		const Fvector& worldPos,
		const Fvector& globalWind,
		bool levelLoaded,
		float& outSkyExposure,
		float& outWindShelter)
	{
		outSkyExposure = 1.0f;
		outWindShelter = 1.0f;

		if (!levelLoaded || !g_pGameLevel)
			return;

		CDB::MODEL* cform = g_pGameLevel->ObjectSpace.GetStaticModel();
		if (!cform || !cform->is_ready() ||
			!cform->get_tris() || !cform->get_verts())
		{
			return;
		}

		const u32 matCount = GMLib.CountMaterial();
		CDB::COLLIDER xrc;
		xrc.ray_options(0); // multi-hit so we can ignore passable foliage/triggers

		auto traceSolidHitDist = [&](const Fvector& origin, const Fvector& dir, float maxRange) -> float
		{
			xrc.ray_query(cform, origin, dir, maxRange);
			const int n = xrc.r_count();
			if (n <= 0)
				return -1.0f;
			const CDB::RESULT* hits = xrc.r_begin();
			float nearest = maxRange + 1.0f;
			for (int i = 0; i < n; ++i)
			{
				if (IsPassableMaterial(hits[i].material, matCount))
					continue;
				if (hits[i].range > 0.12f && hits[i].range < nearest)
					nearest = hits[i].range;
			}
			return (nearest <= maxRange) ? nearest : -1.0f;
		};

		// 1. Overhead shelter probe (5-ray upward cone from just above the fire bed)
		const Fvector skyOrig{ worldPos.x, worldPos.y + 0.35f, worldPos.z };
		static constexpr Fvector kSkyDirs[5] = {
			{  0.000f, 1.000f,  0.000f },
			{  0.309f, 0.951f,  0.000f },
			{ -0.309f, 0.951f,  0.000f },
			{  0.000f, 0.951f,  0.309f },
			{  0.000f, 0.951f, -0.309f }
		};
		float openRays = 0.0f;
		for (int i = 0; i < 5; ++i)
		{
			if (traceSolidHitDist(skyOrig, kSkyDirs[i], 45.0f) < 0.0f)
				openRays += 1.0f;
		}
		outSkyExposure = openRays * 0.2f;

		// 2. Upwind wall-shelter probe (5 rays cast upwind against nearby walls/crates/buildings)
		const float windLen = std::sqrt(globalWind.x * globalWind.x + globalWind.z * globalWind.z);
		if (windLen > 0.04f)
		{
			const float ux = -globalWind.x / windLen;
			const float uz = -globalWind.z / windLen;
			const float rx = -uz;
			const float rz =  ux;

			static constexpr float kSideOffsets[5] = { 0.0f, -0.38f, 0.38f, -0.20f, 0.20f };
			static constexpr float kHeightOffsets[5] = { 0.45f, 0.45f, 0.45f, 0.95f, 0.95f };

			float shelterAccum = 0.0f;
			for (int i = 0; i < 5; ++i)
			{
				const float s = kSideOffsets[i];
				Fvector dir{ ux + rx * s, 0.08f, uz + rz * s };
				const float dLen = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
				dir.x /= dLen; dir.y /= dLen; dir.z /= dLen;

				const Fvector orig{ worldPos.x, worldPos.y + kHeightOffsets[i], worldPos.z };
				const float hitDist = traceSolidHitDist(orig, dir, 12.0f);
				if (hitDist < 0.0f)
					shelterAccum += 1.0f;
				else
					shelterAccum += clampr((hitDist - 0.8f) / 10.0f, 0.06f, 0.95f);
			}
			// Indoor fires (skyExposure == 0) also receive extra wind attenuation from enclosed rooms
			outWindShelter = (shelterAccum * 0.2f) * (0.25f + 0.75f * outSkyExposure);
		}
		else
		{
			outWindShelter = 0.25f + 0.75f * outSkyExposure;
		}
	}
}
