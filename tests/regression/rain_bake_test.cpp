// ============================================================================
// NextRay Standalone CPU Unit Test — Rain Hydrology & Roof-Edge Runoff Baker
// Compile: cl.exe /nologo /W4 /WX /EHsc /O2 /std:c++17 tests\regression\rain_bake_test.cpp
//
// Tests the exact production core header (r5_rain_bake_core.h) without GPU/DX12:
//   1. Priority-Flood + O(1) FIFO hydrology:
//      a) Bowl depression: exact W_spill, maxDepth, capillary rim, and 4-connected
//         cardinal growth not leaking diagonally across a 1-cell diagonal curb.
//      b) Flat road + raised curb depression (verifies curb base doesn't falsely drain).
//      c) Micro-noise depression (< 8 mm) rejected.
//      d) Giant map-seam depression (> 120 m^2) rejected.
//      e) Permanent water (kCellPermanentWater) excluded from puddles & stored in .b.
//      f) Deep crater (> 0.15 m) clamped to maxDepth <= 0.15 m with consistent W_spill.
//   2. Automatic Roof-Edge & Overhang Runoff Baker:
//      a) Pitched gable roof: downhill catchment propagation to eaves (none off ridge),
//         outward horizontal normal direction, clearance filter, and total mass check.
//      b) Flat overhang roof: interior-to-perimeter flow routing & clearance rejection
//         for low (< 1.0 m) slabs.
//      c) Sorting descending by (flowRate * length) and capping at kMaxRoofEdges = 8192.
//   3. Binary .nrrc serialization round-trip + corrupted checksum / bad key detection.
//   4. Cancellation flag aborts cleanly mid-bake.
// ============================================================================

#include "../../src/Layers/xrRenderPC_R5/r5_rain_bake_core.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace nextray::rain_bake;

namespace
{
	int g_failures = 0;

	void Check(bool cond, const char* suite, const char* msg)
	{
		if (!cond)
		{
			std::fprintf(stderr, "[FAIL] %s: %s\n", suite, msg);
			++g_failures;
		}
	}

	SRainHeightfieldInput MakeFlatGrid(uint32_t w, uint32_t h, float cellSize, float baseY)
	{
		SRainHeightfieldInput hf;
		hf.grid.width = w;
		hf.grid.height = h;
		hf.grid.originX = 0.0f;
		hf.grid.originZ = 0.0f;
		hf.grid.cellSize = cellSize;
		const size_t n = size_t(w) * size_t(h);
		hf.height.assign(n, baseY);
		hf.flags.assign(n, kCellSkyGround);
		hf.waterY.assign(n, kRainNoElevation);
		hf.groundRefY.assign(n, baseY);
		return hf;
	}

	void ReadPuddleTexel(const SRainBakeResult& res, uint32_t x, uint32_t z, float outRgba[4])
	{
		const size_t idx = (size_t(z) * size_t(res.grid.width) + size_t(x)) * 4u;
		outRgba[0] = HalfToFloat(res.puddleRgba16f[idx + 0u]);
		outRgba[1] = HalfToFloat(res.puddleRgba16f[idx + 1u]);
		outRgba[2] = HalfToFloat(res.puddleRgba16f[idx + 2u]);
		outRgba[3] = HalfToFloat(res.puddleRgba16f[idx + 3u]);
	}

	// ------------------------------------------------------------------------
	// Test 1a: Bowl depression + exact W_spill + capillary rim + diagonal curb non-leak
	// ------------------------------------------------------------------------
	void TestBowlAndDiagonalCurb()
	{
		const char* S = "Hydrology.BowlAndDiagonalCurb";
		// 48x48 grid @ 0.25m (12m x 12m), base plane y = 2.00m
		auto hf = MakeFlatGrid(48, 48, 0.25f, 2.00f);

		// Main bowl centered at (20, 20), 9x9 interior depressed smoothly down to 1.90m (depth 0.10m)
		// Rim sits at 2.00m (exact spill level = 2.00m).
		for (uint32_t z = 16; z <= 24; ++z)
		{
			for (uint32_t x = 16; x <= 24; ++x)
			{
				const float dx = (float(x) - 20.0f) / 4.5f;
				const float dz = (float(z) - 20.0f) / 4.5f;
				const float r2 = dx * dx + dz * dz;
				if (r2 < 1.0f)
					hf.height[z * 48 + x] = 1.90f + 0.10f * r2;
			}
		}

		// Create a 1-cell diagonal curb separating corner (23,23) of the bowl from a pocket at (24,24):
		// Put a raised curb (y = 2.05m) at (23,24) and (24,23), and depress (24,24) to 1.95m,
		// enclosed on its outer sides (25,24), (24,25), (25,25) at y = 2.05m so Priority-Flood fills
		// (24,24) to the same spill level 2.00m (8-connected to (23,23))!
		// 4-connected cardinal growth from pit (20,20) MUST NOT leak diagonally into (24,24)!
		hf.height[23 * 48 + 23] = 1.96f; // corner inside main bowl (cardinally connected via (22,23) and (23,22))
		hf.height[24 * 48 + 23] = 2.05f; // diagonal curb cell A
		hf.height[23 * 48 + 24] = 2.05f; // diagonal curb cell B
		hf.height[24 * 48 + 24] = 1.95f; // isolated pocket touching only diagonally
		hf.height[24 * 48 + 25] = 2.05f;
		hf.height[25 * 48 + 24] = 2.05f;
		hf.height[25 * 48 + 25] = 2.05f;

		SRainBakeResult res;
		SRainBakeStats stats{};
		Check(BakePuddleMap(hf, res, nullptr, &stats), S, "BakePuddleMap succeeded");
		Check(stats.basinsAccepted == 1u, S, "Exactly 1 bowl basin accepted");

		// Verify pit center (20, 20)
		float center[4]{};
		ReadPuddleTexel(res, 20, 20, center);
		Check(std::fabs(center[0] - 2.00f) < 0.01f, S, "Exact W_spill == 2.00m at bowl center");
		Check(std::fabs(center[1] - 0.10f) < 0.01f, S, "Exact maxDepth == 0.10m at bowl center");
		Check(center[2] < -9000.0f, S, "No permanent water in bowl");
		Check(center[3] > 0.99f, S, "Capillary rim == 1.0 inside puddle");

		// Verify 4-connected growth did NOT leak diagonally across the 1-cell diagonal curb into (24,24)
		float diagLeak[4]{};
		ReadPuddleTexel(res, 24, 24, diagLeak);
		Check(diagLeak[0] < -9000.0f && diagLeak[1] == 0.0f, S, "4-connected growth did NOT leak diagonally through 1-cell curb");

		// Verify capillary rim exists on dry shoreline right next to puddle and fades to 0 far away
		bool foundPartialRim = false;
		for (uint32_t z = 14; z <= 26; ++z)
		{
			for (uint32_t x = 14; x <= 26; ++x)
			{
				float t[4]{};
				ReadPuddleTexel(res, x, z, t);
				if (t[0] < -9000.0f && t[3] > 0.05f && t[3] < 0.99f)
					foundPartialRim = true;
			}
		}
		Check(foundPartialRim, S, "Capillary rim (0 < a < 1) surrounds dry shoreline");

		float farDry[4]{};
		ReadPuddleTexel(res, 4, 4, farDry);
		Check(farDry[0] < -9000.0f && farDry[1] == 0.0f && farDry[3] == 0.0f, S, "Far dry ground has zero puddle & zero rim");
	}

	// ------------------------------------------------------------------------
	// Test 1b: Flat road + sharp curb (verifies road next to curb does NOT falsely drain)
	// ------------------------------------------------------------------------
	void TestFlatRoadAndCurb()
	{
		const char* S = "Hydrology.FlatRoadAndCurb";
		// 32x32 grid @ 0.25m, sidewalk/curb rim = 1.12m, sunken road pocket = 1.00m (step = 0.12m over 0.25m -> 25.6 deg > 15 deg!)
		auto hf = MakeFlatGrid(32, 32, 0.25f, 1.00f);

		// Raise rectangular curb frame around [10..20, 10..16] to 1.12m, with a lower drain notch at 1.06m
		for (uint32_t z = 9; z <= 17; ++z)
		{
			for (uint32_t x = 9; x <= 21; ++x)
			{
				if (x == 9 || x == 21 || z == 9 || z == 17)
					hf.height[z * 32 + x] = 1.12f;
			}
		}
		hf.height[9 * 32 + 15] = 1.06f; // curb spill notch at 1.06m

		SRainBakeResult res;
		SRainBakeStats stats{};
		Check(BakePuddleMap(hf, res, nullptr, &stats), S, "BakePuddleMap succeeded");
		Check(stats.basinsAccepted == 1u, S, "Road depression bounded by steep curb accepted");

		float road[4]{};
		ReadPuddleTexel(res, 15, 13, road);
		Check(std::fabs(road[0] - 1.06f) < 0.01f, S, "Curb notch controls exact W_spill == 1.06m");
		Check(std::fabs(road[1] - 0.06f) < 0.01f, S, "Exact maxDepth == 0.06m");
	}

	// ------------------------------------------------------------------------
	// Test 1c, 1d, 1e, 1f: Micro-noise rejected, giant basin rejected, permanent water, depth clamp
	// ------------------------------------------------------------------------
	void TestHydrologyGatesAndPermanentWater()
	{
		const char* S = "Hydrology.GatesAndWater";

		// 1c: Micro-noise depression (< 8 mm) rejected
		{
			auto hf = MakeFlatGrid(32, 32, 0.25f, 5.00f);
			for (uint32_t z = 12; z <= 18; ++z)
				for (uint32_t x = 12; x <= 18; ++x)
					hf.height[z * 32 + x] = 4.995f; // only 5 mm deep (< 8 mm)
			SRainBakeResult res;
			SRainBakeStats stats{};
			Check(BakePuddleMap(hf, res, nullptr, &stats), S, "Micro-noise bake ran");
			Check(stats.basinsAccepted == 0u && stats.basinsRejectedDepth >= 1u, S, "5mm micro-noise depression rejected");
		}

		// 1d: Giant map-seam depression (> 120 m^2) rejected
		{
			// 64x64 @ 0.50m = 32m x 32m. Depress 26x26 = 676 cells = 169 m^2 (> 120 m^2)
			auto hf = MakeFlatGrid(64, 64, 0.50f, 1.00f);
			for (uint32_t z = 18; z < 44; ++z)
				for (uint32_t x = 18; x < 44; ++x)
					hf.height[z * 64 + x] = 0.94f;
			SRainBakeResult res;
			SRainBakeStats stats{};
			Check(BakePuddleMap(hf, res, nullptr, &stats), S, "Giant lake bake ran");
			Check(stats.basinsAccepted == 0u && stats.basinsRejectedArea >= 1u, S, "169 m^2 giant basin rejected");
		}

		// 1e: Permanent water (flLiquid) excluded from puddles and stored in .b
		{
			auto hf = MakeFlatGrid(32, 32, 0.25f, 3.00f);
			for (uint32_t z = 10; z <= 20; ++z)
			{
				for (uint32_t x = 10; x <= 20; ++x)
				{
					const size_t idx = z * 32 + x;
					hf.flags[idx] = kCellPermanentWater;
					hf.height[idx] = -FLT_MAX;
					hf.waterY[idx] = 2.75f;
				}
			}
			SRainBakeResult res;
			SRainBakeStats stats{};
			Check(BakePuddleMap(hf, res, nullptr, &stats), S, "Permanent water bake ran");
			Check(stats.basinsAccepted == 0u, S, "Permanent water creates zero puddles");
			Check(stats.permanentWaterCells == 121u, S, "All 121 permanent water cells recorded");

			float lake[4]{};
			ReadPuddleTexel(res, 15, 15, lake);
			Check(lake[0] < -9000.0f && lake[1] == 0.0f, S, "Permanent water cell has no puddle .r/.g");
			Check(std::fabs(lake[2] - 2.75f) < 0.01f, S, "Permanent water elevation stored accurately in .b");
		}

		// 1f: Deep crater (> 0.15 m) clamped to maxDepth <= 0.15 m
		{
			auto hf = MakeFlatGrid(32, 32, 0.25f, 4.00f);
			for (uint32_t z = 12; z <= 18; ++z)
				for (uint32_t x = 12; x <= 18; ++x)
					hf.height[z * 32 + x] = 3.50f; // 0.50m deep crater
			SRainBakeResult res;
			SRainBakeStats stats{};
			Check(BakePuddleMap(hf, res, nullptr, &stats), S, "Crater bake ran");
			Check(stats.basinsAccepted == 1u, S, "Crater puddle accepted");
			float pit[4]{};
			ReadPuddleTexel(res, 15, 15, pit);
			Check(std::fabs(pit[1] - 0.15f) < 0.005f, S, "Crater maxDepth clamped to 0.15m");
			Check(std::fabs(pit[0] - 3.65f) < 0.01f, S, "Crater W_spill clamped to pitMinH + 0.15m (3.65m)");
		}
	}

	// ------------------------------------------------------------------------
	// Test 2: Roof-Edge Runoff Baker (Pitched Gable Roof + Flat Overhang + Capping)
	// ------------------------------------------------------------------------
	void AddQuad(std::vector<SRoofCandidateTri>& tris,
		const float p0[3], const float p1[3], const float p2[3], const float p3[3])
	{
		auto pushTri = [&](const float a[3], const float b[3], const float c[3])
		{
			SRoofCandidateTri t{};
			std::memcpy(t.v0, a, 12);
			std::memcpy(t.v1, b, 12);
			std::memcpy(t.v2, c, 12);
			const float e1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
			const float e2[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
			float nx = e1[1] * e2[2] - e1[2] * e2[1];
			float ny = e1[2] * e2[0] - e1[0] * e2[2];
			float nz = e1[0] * e2[1] - e1[1] * e2[0];
			const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
			if (len > 1e-6f) { nx /= len; ny /= len; nz /= len; }
			if (ny < 0.0f) { nx = -nx; ny = -ny; nz = -nz; } // ensure upward roof normal
			t.normal[0] = nx; t.normal[1] = ny; t.normal[2] = nz;
			tris.push_back(t);
		};
		pushTri(p0, p1, p2);
		pushTri(p0, p2, p3);
	}

	void TestRoofEdgeRunoff()
	{
		const char* S = "RoofRunoff.GableAndFlat";
		auto hf = MakeFlatGrid(64, 64, 0.50f, 0.0f);

		// 2a: Pitched gable roof:
		//   Ridge along x = 10, z in [6..14], y = 6.0m
		//   Left eave at x = 6, z in [6..14], y = 4.0m (outwardDir = (-1, 0, 0))
		//   Right eave at x = 14, z in [6..14], y = 4.0m (outwardDir = (+1, 0, 0))
		//   Split each slope into 2 upper+lower tiers to test downhill catchment propagation across shared edges!
		std::vector<SRoofCandidateTri> gableTris;
		// Left slope: upper tier x in [8..10], lower tier x in [6..8]
		{
			const float r0[3] = { 10, 6, 6 }, r1[3] = { 10, 6, 14 };
			const float m0[3] = {  8, 5, 6 }, m1[3] = {  8, 5, 14 };
			const float e0[3] = {  6, 4, 6 }, e1[3] = {  6, 4, 14 };
			AddQuad(gableTris, r0, r1, m1, m0);
			AddQuad(gableTris, m0, m1, e1, e0);
		}
		// Right slope: upper tier x in [10..12], lower tier x in [12..14]
		{
			const float r0[3] = { 10, 6, 6 }, r1[3] = { 10, 6, 14 };
			const float m0[3] = { 12, 5, 6 }, m1[3] = { 12, 5, 14 };
			const float e0[3] = { 14, 4, 6 }, e1[3] = { 14, 4, 14 };
			AddQuad(gableTris, r0, m0, m1, r1);
			AddQuad(gableTris, m0, e0, e1, m1);
		}

		// Also add a low ground-level concrete slab at y = 0.5m (< groundY + 1.4m) that MUST be ignored
		{
			const float s0[3] = { 20, 0.5f, 6 }, s1[3] = { 24, 0.5f, 6 };
			const float s2[3] = { 24, 0.5f, 10 }, s3[3] = { 20, 0.5f, 10 };
			AddQuad(gableTris, s0, s1, s2, s3);
		}

		auto skyClear = [](float, float, float) { return true; };
		auto clearanceFromGround = [](float, float y, float) { return y; }; // ground at y=0

		std::vector<SRoofEdgeEmitter> edges;
		uint32_t trisKept = 0;
		Check(BakeRoofEdges(gableTris, hf, skyClear, clearanceFromGround, edges, nullptr, &trisKept), S, "Gable bake succeeded");
		Check(trisKept == 8u, S, "Low ground slab filtered out (8 roof tris kept)");
		Check(edges.size() == 2u, S, "Gable roof produces exactly 2 eave lip edges (no ridge/rake leaks)");

		float totalFlow = 0.0f;
		bool sawLeftOutward = false;
		bool sawRightOutward = false;
		for (const auto& e : edges)
		{
			totalFlow += e.flowRate * e.length;
			Check(std::fabs(e.length - 8.0f) < 0.02f, S, "Eave edge length == 8.0m");
			Check(std::fabs(e.clearance - 4.0f) < 0.05f, S, "Eave clearance == 4.0m");
			Check(std::fabs(e.outwardDir[1]) < 1e-4f, S, "Outward direction is horizontal");
			const float midX = 0.5f * (e.p0[0] + e.p1[0]);
			if (midX < 7.0f && e.outwardDir[0] < -0.99f) sawLeftOutward = true;
			if (midX > 13.0f && e.outwardDir[0] > 0.99f) sawRightOutward = true;
		}
		Check(sawLeftOutward && sawRightOutward, S, "Outward normals point strictly away from gable eaves");
		// Total projected horizontal area = 8m (span X: 6..14) * 8m (span Z: 6..14) = 64 m^2
		Check(std::fabs(totalFlow - 64.0f) < 0.5f, S, "Total eave catchment flow conserves 64 m^2 projected roof area");

		// 2b: Flat 4m x 4m overhang at y = 3.0m split into 2x2 grid (interior edges + 4 outer sides)
		std::vector<SRoofCandidateTri> flatTris;
		for (int gz = 0; gz < 2; ++gz)
		{
			for (int gx = 0; gx < 2; ++gx)
			{
				const float x0 = 2.0f + float(gx) * 2.0f;
				const float z0 = 2.0f + float(gz) * 2.0f;
				const float p0[3] = { x0, 3.0f, z0 };
				const float p1[3] = { x0 + 2.0f, 3.0f, z0 };
				const float p2[3] = { x0 + 2.0f, 3.0f, z0 + 2.0f };
				const float p3[3] = { x0, 3.0f, z0 + 2.0f };
				AddQuad(flatTris, p0, p1, p2, p3);
			}
		}
		std::vector<SRoofEdgeEmitter> flatEdges;
		Check(BakeRoofEdges(flatTris, hf, skyClear, clearanceFromGround, flatEdges), S, "Flat overhang bake succeeded");
		Check(flatEdges.size() == 8u, S, "Flat 2x2 overhang yields 8 perimeter lip edges");
		float flatFlow = 0.0f;
		for (const auto& e : flatEdges)
			flatFlow += e.flowRate * e.length;
		Check(std::fabs(flatFlow - 16.0f) < 0.25f, S, "Flat overhang conserves 16 m^2 total flow");

		// Low clearance filter (< 1.0m below lip rejected)
		std::vector<SRoofEdgeEmitter> blockedEdges;
		auto lowClearance = [](float, float, float) { return 0.6f; };
		Check(BakeRoofEdges(flatTris, hf, skyClear, lowClearance, blockedEdges), S, "Low-clearance bake ran");
		Check(blockedEdges.empty(), S, "Edges with < 1.0m clearance rejected");

		// 2c: Sort descending by (flowRate * length) and cap at kMaxRoofEdges = 8192
		std::vector<SRoofCandidateTri> manyTris;
		manyTris.reserve(5000u);
		// Build 2500 disjoint elevated 2m x 2m flat roofs -> 2500 * 4 = 10,000 lip edges (> 8192)
		for (int i = 0; i < 2500; ++i)
		{
			const float ox = float((i % 50) * 4);
			const float oz = float((i / 50) * 4);
			const float sz = 1.5f + float(i % 5) * 0.25f; // varied catchment sizes
			const float p0[3] = { ox, 5.0f, oz };
			const float p1[3] = { ox + sz, 5.0f, oz };
			const float p2[3] = { ox + sz, 5.0f, oz + sz };
			const float p3[3] = { ox, 5.0f, oz + sz };
			AddQuad(manyTris, p0, p1, p2, p3);
		}
		std::vector<SRoofEdgeEmitter> cappedEdges;
		Check(BakeRoofEdges(manyTris, hf, skyClear, clearanceFromGround, cappedEdges), S, "Cap bake succeeded");
		Check(cappedEdges.size() == kMaxRoofEdges, S, "Roof edges capped at kMaxRoofEdges (8192)");
		bool sortedDesc = true;
		for (size_t i = 1; i < cappedEdges.size(); ++i)
		{
			if ((cappedEdges[i - 1].flowRate * cappedEdges[i - 1].length) + 1e-5f <
				(cappedEdges[i].flowRate * cappedEdges[i].length))
			{
				sortedDesc = false;
				break;
			}
		}
		Check(sortedDesc, S, "Roof edges sorted descending by flowRate * length");

		// 2d: Thin double-sided roof sheet (< 1 cm) & thick 4 cm slab deduplication / sky-occlusion test
		{
			const char* ST = "RoofRunoff.ThinAndThickSlabs";
			// 0.5 cm thin double-sided flat roof (4m x 4m at y = 4.000m and flipped underside at y = 3.995m)
			// Both weld onto the same 1 cm grid: deduplication must preserve all 4 lip edges & 1x area (16 m^2).
			std::vector<SRoofCandidateTri> thinDoubleTris;
			const float top0[3] = { 4.0f, 4.000f, 4.0f }, top1[3] = { 8.0f, 4.000f, 4.0f };
			const float top2[3] = { 8.0f, 4.000f, 8.0f }, top3[3] = { 4.0f, 4.000f, 8.0f };
			const float bot0[3] = { 4.0f, 3.996f, 4.0f }, bot1[3] = { 8.0f, 3.996f, 4.0f };
			const float bot2[3] = { 8.0f, 3.996f, 8.0f }, bot3[3] = { 4.0f, 3.996f, 8.0f };
			AddQuad(thinDoubleTris, top0, top1, top2, top3);
			AddQuad(thinDoubleTris, bot0, bot3, bot2, bot1); // opposing winding (flipped upward by AddQuad)

			std::vector<SRoofEdgeEmitter> thinEdges;
			uint32_t thinTrisKept = 0u;
			Check(BakeRoofEdges(thinDoubleTris, hf, skyClear, clearanceFromGround, thinEdges, nullptr, &thinTrisKept),
				ST, "0.5 cm thin double-sided roof bake succeeded");
			Check(thinTrisKept == 2u, ST, "0.5 cm opposing twin faces deduplicated to 2 tris (not 4)");
			Check(thinEdges.size() == 4u, ST, "0.5 cm thin double-sided roof preserves all 4 lip edges");
			float thinFlow = 0.0f;
			for (const auto& e : thinEdges) thinFlow += e.flowRate * e.length;
			Check(std::fabs(thinFlow - 16.0f) < 0.25f, ST, "0.5 cm thin double-sided roof conserves 1x area (16 m^2)");

			// 4 cm thick roof slab (top at y = 4.04m, bottom at y = 4.00m):
			// Simulate 8 mm upward sky ray hitting top face at y = 4.04m -> bottom face must be rejected!
			std::vector<SRoofCandidateTri> thickSlabTris;
			const float st0[3] = { 4.0f, 4.04f, 4.0f }, st1[3] = { 8.0f, 4.04f, 4.0f };
			const float st2[3] = { 8.0f, 4.04f, 8.0f }, st3[3] = { 4.0f, 4.04f, 8.0f };
			const float sb0[3] = { 4.0f, 4.00f, 4.0f }, sb1[3] = { 8.0f, 4.00f, 4.0f };
			const float sb2[3] = { 8.0f, 4.00f, 8.0f }, sb3[3] = { 4.0f, 4.00f, 8.0f };
			AddQuad(thickSlabTris, st0, st1, st2, st3);
			AddQuad(thickSlabTris, sb0, sb3, sb2, sb1);

			auto slabSkyClear = [](float x, float y, float z) -> bool
			{
				// Ray starts at y + 0.008f upward; hits top slab plane at y = 4.04f inside [4..8] x [4..8]
				const bool underTop = (x >= 4.0f && x <= 8.0f && z >= 4.0f && z <= 8.0f && (y + 0.008f) < 4.04f);
				return !underTop;
			};

			std::vector<SRoofEdgeEmitter> thickEdges;
			uint32_t thickTrisKept = 0u;
			Check(BakeRoofEdges(thickSlabTris, hf, slabSkyClear, clearanceFromGround, thickEdges, nullptr, &thickTrisKept),
				ST, "4 cm thick roof slab bake succeeded");
			Check(thickTrisKept == 2u, ST, "4 cm slab bottom face rejected by 8 mm sky ray (2 top tris kept)");
			Check(thickEdges.size() == 4u, ST, "4 cm slab produces 4 non-duplicated top lip edges");
			float thickFlow = 0.0f;
			for (const auto& e : thickEdges) thickFlow += e.flowRate * e.length;
			Check(std::fabs(thickFlow - 16.0f) < 0.25f, ST, "4 cm slab conserves 1x area (16 m^2)");
		}

		// 2e: Token-boundary roof material name classifier
		{
			const char* SM = "Materials.RoofClassifier";
			Check(IsRoofLikeMaterialName("materials\\tin"), SM, "Matches materials\\tin");
			Check(IsRoofLikeMaterialName("materials\\roofing_slate"), SM, "Matches roofing_slate");
			Check(IsRoofLikeMaterialName("materials\\shifer"), SM, "Matches shifer");
			Check(IsRoofLikeMaterialName("metal_tin_sheet"), SM, "Matches metal_tin_sheet");
			Check(!IsRoofLikeMaterialName("materials\\metal_container"), SM, "Does not false-match container");
			Check(!IsRoofLikeMaterialName("materials\\tinted_glass"), SM, "Does not false-match tinted");
			Check(!IsRoofLikeMaterialName("materials\\asphalt_coating"), SM, "Does not false-match coating");
			Check(!IsRoofLikeMaterialName("materials\\casting_concrete"), SM, "Does not false-match casting");
		}
	}

	// ------------------------------------------------------------------------
	// Test 3: Binary .nrrc Cache Round-Trip & Corruption Detection
	// ------------------------------------------------------------------------
	void TestNrrcSerialization()
	{
		const char* S = "Cache.NrrcRoundTrip";

		SRainCacheKeyInput keyIn{};
		keyIn.levelName = "l01_escape";
		keyIn.cformVertCount = 123456;
		keyIn.cformFaceCount = 234567;
		keyIn.aabbMin[0] = -250.0f; keyIn.aabbMin[1] = -20.0f; keyIn.aabbMin[2] = -300.0f;
		keyIn.aabbMax[0] =  250.0f; keyIn.aabbMax[1] =  60.0f; keyIn.aabbMax[2] =  300.0f;
		keyIn.cformSizeReal = 9876543;
		keyIn.cformModif = 1700000000;
		keyIn.cformCrc = 0xDEADBEEFu;
		keyIn.geomSizeReal = 45678901;
		keyIn.geomModif = 1700000001;
		keyIn.geomCrc = 0xCAFEBABEu;
		const uint64_t key64 = ComputeRainCacheKey64(keyIn);
		Check(key64 != 0ull, S, "Cache key non-zero");

		SRainBakeResult src{};
		src.grid.width = 16;
		src.grid.height = 12;
		src.grid.originX = -10.5f;
		src.grid.originZ = 22.25f;
		src.grid.cellSize = 0.25f;
		src.puddleRgba16f.resize(16 * 12 * 4);
		for (size_t i = 0; i < src.puddleRgba16f.size(); ++i)
			src.puddleRgba16f[i] = FloatToHalf(float(i % 17) * 0.05f);

		SRoofEdgeEmitter e{};
		e.p0[0] = 1.0f; e.p0[1] = 4.0f; e.p0[2] = 2.0f; e.length = 3.5f;
		e.p1[0] = 4.5f; e.p1[1] = 4.0f; e.p1[2] = 2.0f; e.flowRate = 2.25f;
		e.outwardDir[0] = 0.0f; e.outwardDir[1] = 0.0f; e.outwardDir[2] = -1.0f; e.clearance = 3.8f;
		src.roofEdges.push_back(e);

		std::vector<uint8_t> bytes;
		Check(SerializeRainCache(key64, src, bytes), S, "SerializeRainCache succeeded");

		SRainBakeResult dst{};
		Check(DeserializeRainCache(bytes.data(), bytes.size(), key64, dst), S, "DeserializeRainCache round-trip succeeded");
		Check(dst.grid.width == src.grid.width && dst.grid.height == src.grid.height &&
			dst.grid.originX == src.grid.originX && dst.grid.originZ == src.grid.originZ &&
			dst.grid.cellSize == src.grid.cellSize, S, "Grid header preserved");
		Check(dst.puddleRgba16f == src.puddleRgba16f, S, "Puddle RGBA16F payload bit-exact");
		Check(dst.roofEdges.size() == 1u && std::memcmp(&dst.roofEdges[0], &e, sizeof(e)) == 0, S, "Roof edges payload bit-exact");

		// Wrong cache key must fail
		SRainBakeResult badDst{};
		Check(!DeserializeRainCache(bytes.data(), bytes.size(), key64 ^ 1ull, badDst), S, "Mismatched cacheKey64 rejected");

		// Single bit flip in payload must fail checksum
		std::vector<uint8_t> corrupted = bytes;
		corrupted[corrupted.size() - 5u] ^= 0x04u;
		Check(!DeserializeRainCache(corrupted.data(), corrupted.size(), key64, badDst), S, "Corrupted payload rejected by checksum");

		// Truncated buffer must fail
		Check(!DeserializeRainCache(bytes.data(), bytes.size() - 1u, key64, badDst), S, "Truncated buffer rejected");
	}

	// ------------------------------------------------------------------------
	// Test 4: Cancellation Flag Aborts Cleanly
	// ------------------------------------------------------------------------
	void TestCancellation()
	{
		const char* S = "Lifecycle.CancelFlag";
		auto hf = MakeFlatGrid(128, 128, 0.25f, 1.0f);
		std::atomic<bool> cancel{ true };
		SRainBakeResult res;
		Check(!BakePuddleMap(hf, res, &cancel), S, "BakePuddleMap aborts immediately when cancelFlag is set");

		std::vector<SRoofCandidateTri> tris(16);
		for (auto& t : tris)
		{
			t.v0[0] = 0; t.v0[1] = 5; t.v0[2] = 0;
			t.v1[0] = 2; t.v1[1] = 5; t.v1[2] = 0;
			t.v2[0] = 2; t.v2[1] = 5; t.v2[2] = 2;
			t.normal[0] = 0; t.normal[1] = 1; t.normal[2] = 0;
		}
		std::vector<SRoofEdgeEmitter> edges;
		Check(!BakeRoofEdges(tris, hf, [](float, float, float) { return true; },
			[](float, float y, float) { return y; }, edges, &cancel), S, "BakeRoofEdges aborts cleanly when cancelFlag is set");
	}
} // namespace

int main()
{
	TestBowlAndDiagonalCurb();
	TestFlatRoadAndCurb();
	TestHydrologyGatesAndPermanentWater();
	TestRoofEdgeRunoff();
	TestNrrcSerialization();
	TestCancellation();

	if (g_failures == 0)
	{
		std::printf("[PASS] All NextRay rain_bake_test suites passed (0 failures).\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] rain_bake_test finished with %d failure(s).\n", g_failures);
	return 1;
}
