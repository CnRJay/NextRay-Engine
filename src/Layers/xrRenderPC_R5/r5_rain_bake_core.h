#pragma once

// ============================================================================
// NextRay-Engine — Pure CPU Level-Load Rain Hydrology & Roof-Edge Runoff Baker
// ============================================================================
// Zero engine / DX12 / Windows dependencies: directly included by both
// r5_rain_bake.cpp (xrRender_R5) and tests/regression/rain_bake_test.cpp.
// Compiles cleanly under both /EHs-c- (no exceptions) and /EHsc with /W4 /WX.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nextray
{
namespace rain_bake
{
	static constexpr uint32_t kRainCacheMagic         = 0x4352524Eu; // 'NRRC'
	static constexpr uint32_t kRainCacheFormatVersion = 1u;
	static constexpr uint32_t kMaxRoofEdges           = 8192u;
	static constexpr uint32_t kMaxRainGridDim         = 2048u;
	static constexpr float    kRainNoElevation        = -10000.0f;

	static constexpr float    kSteepSlopeTan          = 0.2679491924f; // tan(15 deg)
	static constexpr float    kBasinLevelTol          = 0.005f;        // 5 mm
	static constexpr float    kMinPuddleDepth         = 0.008f;        // 8 mm
	static constexpr float    kMaxPuddleDepth         = 0.15f;         // 15 cm
	static constexpr float    kMaxBasinAreaM2         = 120.0f;        // reject giant map-seam lakes

	enum EHeightfieldCellFlags : uint8_t
	{
		kCellSkyGround      = 1u << 0,
		kCellPermanentWater = 1u << 1,
	};

	struct SRoofCandidateTri
	{
		float v0[3];
		float v1[3];
		float v2[3];
		float normal[3];
	};

	// Exact 48-byte GPU layout matching HLSL StructuredBuffer<SRoofEdgeEmitter>
	struct SRoofEdgeEmitter
	{
		float p0[3];
		float length;
		float p1[3];
		float flowRate;
		float outwardDir[3];
		float clearance;
	};
	static_assert(sizeof(SRoofEdgeEmitter) == 48, "SRoofEdgeEmitter must match 48-byte HLSL layout");

	struct SRainBakeGridHeader
	{
		uint32_t width    = 0;
		uint32_t height   = 0;
		float    originX  = 0.0f;
		float    originZ  = 0.0f;
		float    cellSize = 0.25f;
	};

	struct SRainHeightfieldInput
	{
		SRainBakeGridHeader  grid;
		std::vector<float>   height;     // width * height; world Y if kCellSkyGround, else -FLT_MAX
		std::vector<uint8_t> flags;      // width * height; EHeightfieldCellFlags bitmask
		std::vector<float>   waterY;     // width * height; world Y if kCellPermanentWater, else kRainNoElevation
		std::vector<float>   groundRefY; // optional width * height; lowest upward solid Y (for roof elevation check)
	};

	struct SRainBakeResult
	{
		SRainBakeGridHeader           grid;
		// width * height * 4 IEEE 754 binary16 (FP16) values:
		//   .r = W_spill (-10000.0f if none)
		//   .g = maxDepth (0..0.15f)
		//   .b = permanentWaterY (-10000.0f if none)
		//   .a = capillaryRim (0..1)
		std::vector<uint16_t>         puddleRgba16f;
		std::vector<SRoofEdgeEmitter> roofEdges;
	};

	struct SRainBakeStats
	{
		uint32_t totalBasinsFound      = 0;
		uint32_t basinsAccepted        = 0;
		uint32_t basinsRejectedArea    = 0;
		uint32_t basinsRejectedErosion = 0;
		uint32_t basinsRejectedDepth   = 0;
		uint32_t acceptedPuddleCells   = 0;
		uint32_t permanentWaterCells   = 0;
		uint32_t roofTrisKept          = 0;
	};

	// ------------------------------------------------------------------------
	// IEEE 754 binary16 (FP16) conversion (round-to-nearest-even, finite clamp)
	// ------------------------------------------------------------------------
	inline uint16_t FloatToHalf(float f)
	{
		if (!std::isfinite(f))
			f = 0.0f;
		else if (f > 65504.0f)
			f = 65504.0f;
		else if (f < -65504.0f)
			f = -65504.0f;

		uint32_t bits = 0;
		std::memcpy(&bits, &f, sizeof(bits));
		const uint32_t sign = (bits >> 16) & 0x8000u;
		const int exp = int((bits >> 23) & 0xFFu) - 127;
		uint32_t mant = bits & 0x007FFFFFu;

		if (exp >= -14)
		{
			uint32_t hExp = uint32_t(exp + 15);
			const uint32_t roundBit = mant & 0x00001000u;
			const uint32_t sticky = mant & 0x00000FFFu;
			uint32_t hMant = mant >> 13;
			if (roundBit && (sticky != 0u || (hMant & 1u) != 0u))
			{
				++hMant;
				if (hMant == 0x0400u)
				{
					hMant = 0u;
					++hExp;
					if (hExp >= 31u)
						return uint16_t(sign | 0x7BFFu);
				}
			}
			return uint16_t(sign | (hExp << 10) | hMant);
		}
		if (exp >= -24)
		{
			mant |= 0x00800000u;
			const uint32_t shift = uint32_t(-14 - exp);
			const uint32_t roundPos = 12u + shift;
			const uint32_t roundBit = mant & (1u << roundPos);
			const uint32_t sticky = mant & ((1u << roundPos) - 1u);
			uint32_t hMant = mant >> (13u + shift);
			if (roundBit && (sticky != 0u || (hMant & 1u) != 0u))
				++hMant;
			return uint16_t(sign | hMant);
		}
		return uint16_t(sign);
	}

	inline float HalfToFloat(uint16_t h)
	{
		const uint32_t sign = uint32_t(h & 0x8000u) << 16;
		const uint32_t exp = (h >> 10) & 0x1Fu;
		const uint32_t mant = h & 0x03FFu;
		uint32_t bits = 0;

		if (exp == 0u)
		{
			if (mant == 0u)
			{
				bits = sign;
			}
			else
			{
				uint32_t m = mant;
				int e = -14;
				while ((m & 0x0400u) == 0u)
				{
					m <<= 1;
					--e;
				}
				m &= 0x03FFu;
				bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
			}
		}
		else if (exp == 31u)
		{
			bits = sign | 0x7F800000u | (mant << 13);
		}
		else
		{
			bits = sign | ((exp + 112u) << 23) | (mant << 13);
		}

		float f = 0.0f;
		std::memcpy(&f, &bits, sizeof(f));
		return f;
	}

	// ------------------------------------------------------------------------
	// FNV-1a 64-bit Hashing & Cache Key
	// ------------------------------------------------------------------------
	inline uint64_t Fnv1a64Update(uint64_t h, const void* data, size_t sizeBytes)
	{
		const uint8_t* p = static_cast<const uint8_t*>(data);
		for (size_t i = 0; i < sizeBytes; ++i)
		{
			h ^= uint64_t(p[i]);
			h *= 1099511628211ull;
		}
		return h;
	}

	inline uint64_t Fnv1a64String(uint64_t h, const char* s)
	{
		if (s)
			h = Fnv1a64Update(h, s, std::strlen(s));
		const uint8_t sep = 0xFFu;
		return Fnv1a64Update(h, &sep, 1u);
	}

	struct SRainCacheKeyInput
	{
		const char* levelName       = nullptr;
		uint32_t    cformVertCount  = 0;
		uint32_t    cformFaceCount  = 0;
		float       aabbMin[3]      = { 0.0f, 0.0f, 0.0f };
		float       aabbMax[3]      = { 0.0f, 0.0f, 0.0f };
		uint32_t    cformSizeReal   = 0;
		uint32_t    cformModif      = 0;
		uint32_t    cformCrc        = 0;
		uint32_t    geomSizeReal    = 0;
		uint32_t    geomModif       = 0;
		uint32_t    geomCrc         = 0;
		uint32_t    geomxSizeReal   = 0;
		uint32_t    geomxModif      = 0;
		uint32_t    geomxCrc        = 0;
		uint32_t    gamemtlSizeReal = 0;
		uint32_t    gamemtlModif    = 0;
		uint32_t    gamemtlCrc      = 0;
		uint32_t    formatVersion   = kRainCacheFormatVersion;
	};

	inline uint64_t ComputeRainCacheKey64(const SRainCacheKeyInput& in)
	{
		uint64_t h = 14695981039346656037ull;
		h = Fnv1a64String(h, "NEXTRAY_RAIN_CACHE_V1");
		h = Fnv1a64String(h, in.levelName ? in.levelName : "");
		h = Fnv1a64Update(h, &in.cformVertCount, sizeof(in.cformVertCount));
		h = Fnv1a64Update(h, &in.cformFaceCount, sizeof(in.cformFaceCount));
		h = Fnv1a64Update(h, in.aabbMin, sizeof(in.aabbMin));
		h = Fnv1a64Update(h, in.aabbMax, sizeof(in.aabbMax));
		h = Fnv1a64Update(h, &in.cformSizeReal, sizeof(in.cformSizeReal));
		h = Fnv1a64Update(h, &in.cformModif, sizeof(in.cformModif));
		h = Fnv1a64Update(h, &in.cformCrc, sizeof(in.cformCrc));
		h = Fnv1a64Update(h, &in.geomSizeReal, sizeof(in.geomSizeReal));
		h = Fnv1a64Update(h, &in.geomModif, sizeof(in.geomModif));
		h = Fnv1a64Update(h, &in.geomCrc, sizeof(in.geomCrc));
		h = Fnv1a64Update(h, &in.geomxSizeReal, sizeof(in.geomxSizeReal));
		h = Fnv1a64Update(h, &in.geomxModif, sizeof(in.geomxModif));
		h = Fnv1a64Update(h, &in.geomxCrc, sizeof(in.geomxCrc));
		h = Fnv1a64Update(h, &in.gamemtlSizeReal, sizeof(in.gamemtlSizeReal));
		h = Fnv1a64Update(h, &in.gamemtlModif, sizeof(in.gamemtlModif));
		h = Fnv1a64Update(h, &in.gamemtlCrc, sizeof(in.gamemtlCrc));
		h = Fnv1a64Update(h, &in.formatVersion, sizeof(in.formatVersion));
		return h;
	}

	// Token-boundary roof material classifier (avoids false positives like "tint"/"container"/"coating")
	inline bool IsRoofLikeMaterialName(const char* name)
	{
		if (!name || !name[0])
			return false;
		auto isSep = [](unsigned char c) -> bool
		{
			return c == '\\' || c == '/' || c == '_' || c == '-' || c == '.' || c == ' ';
		};
		auto matchToken = [](const char* start, size_t len, const char* target) -> bool
		{
			if (std::strlen(target) != len)
				return false;
			for (size_t i = 0; i < len; ++i)
			{
				if (std::tolower(static_cast<unsigned char>(start[i])) != static_cast<unsigned char>(target[i]))
					return false;
			}
			return true;
		};

		const char* p = name;
		while (*p)
		{
			while (*p && isSep(static_cast<unsigned char>(*p)))
				++p;
			const char* tokStart = p;
			while (*p && !isSep(static_cast<unsigned char>(*p)))
				++p;
			const size_t tokLen = size_t(p - tokStart);
			if (tokLen == 0u)
				continue;
			if (matchToken(tokStart, tokLen, "roof") ||
				matchToken(tokStart, tokLen, "roofing") ||
				matchToken(tokStart, tokLen, "slate") ||
				matchToken(tokStart, tokLen, "shifer") ||
				matchToken(tokStart, tokLen, "shingle") ||
				matchToken(tokStart, tokLen, "shingles") ||
				matchToken(tokStart, tokLen, "asbest") ||
				matchToken(tokStart, tokLen, "asbestos") ||
				matchToken(tokStart, tokLen, "tin"))
			{
				return true;
			}
		}
		return false;
	}

	// ------------------------------------------------------------------------
	// Playable XZ Grid Computation
	// ------------------------------------------------------------------------
	inline SRainBakeGridHeader ComputeRainBakeGrid(float minX, float minZ, float maxX, float maxZ)
	{
		SRainBakeGridHeader g{};
		const float spanX = (std::max)(maxX - minX, 1.0f);
		const float spanZ = (std::max)(maxZ - minZ, 1.0f);
		const float maxSpan = (std::max)(spanX, spanZ);

		float h = maxSpan / float(kMaxRainGridDim);
		h = (std::max)(0.25f, (std::min)(0.50f, h));

		uint32_t w = static_cast<uint32_t>(std::ceil(spanX / h));
		uint32_t d = static_cast<uint32_t>(std::ceil(spanZ / h));
		w = (std::max)(1u, (std::min)(w, kMaxRainGridDim));
		d = (std::max)(1u, (std::min)(d, kMaxRainGridDim));

		g.width = w;
		g.height = d;
		g.cellSize = h;
		g.originX = (spanX > float(w) * h) ? (0.5f * (minX + maxX) - 0.5f * float(w) * h) : minX;
		g.originZ = (spanZ > float(d) * h) ? (0.5f * (minZ + maxZ) - 0.5f * float(d) * h) : minZ;
		return g;
	}

	// ------------------------------------------------------------------------
	// Algorithm 1: Priority-Flood + O(1) FIFO Flat-Cell Hydrology
	// ------------------------------------------------------------------------
	inline bool BakePuddleMap(
		const SRainHeightfieldInput& in,
		SRainBakeResult& out,
		const std::atomic<bool>* cancelFlag = nullptr,
		SRainBakeStats* outStats = nullptr)
	{
		auto isCancelled = [cancelFlag]() -> bool
		{
			return cancelFlag && cancelFlag->load(std::memory_order_acquire);
		};

		const uint32_t W = in.grid.width;
		const uint32_t H = in.grid.height;
		const float cellSize = in.grid.cellSize;
		const size_t N = size_t(W) * size_t(H);

		if (W == 0u || H == 0u || W > kMaxRainGridDim || H > kMaxRainGridDim || cellSize <= 0.0f)
			return false;
		if (in.height.size() != N || in.flags.size() != N || in.waterY.size() != N)
			return false;

		out.grid = in.grid;
		SRainBakeStats stats{};

		// Identify valid sky-exposed ground cells (permanent water is excluded from puddles)
		std::vector<uint8_t> isSkyGround(N, 0u);
		for (size_t i = 0; i < N; ++i)
		{
			const uint8_t f = in.flags[i];
			if ((f & kCellPermanentWater) != 0u)
			{
				++stats.permanentWaterCells;
				continue;
			}
			if ((f & kCellSkyGround) != 0u && std::isfinite(in.height[i]) && in.height[i] > -1e30f)
				isSkyGround[i] = 1u;
		}

		if (isCancelled())
			return false;

		// Priority-Flood with O(1) FIFO equal-level flat queue
		std::vector<float> filled(N, -FLT_MAX);
		std::vector<uint8_t> visited(N, 0u);

		struct PqNode
		{
			float    elev;
			uint32_t idx;
			bool operator>(const PqNode& o) const { return elev > o.elev; }
		};
		std::priority_queue<PqNode, std::vector<PqNode>, std::greater<PqNode>> pq;
		std::vector<uint32_t> pitQueue;
		pitQueue.reserve(N / 4u + 64u);
		size_t pitHead = 0;

		const float invH = 1.0f / cellSize;
		const float invDiagH = 0.7071067812f / cellSize;

		for (uint32_t z = 0; z < H; ++z)
		{
			if ((z & 63u) == 0u && isCancelled())
				return false;
			for (uint32_t x = 0; x < W; ++x)
			{
				const uint32_t idx = z * W + x;
				const bool isBorder = (x == 0u || z == 0u || x + 1u == W || z + 1u == H);
				bool isDrainage = isBorder || (isSkyGround[idx] == 0u);

				if (!isDrainage)
				{
					// Steep downhill slope drainage sink (|grad_down H| > tan(15 deg)):
					// Only downhill drops drain a cell, so road cells at the foot of a curb never falsely drain.
					const float h0 = in.height[idx];
					float maxDownSlope = 0.0f;
					for (int dz = -1; dz <= 1; ++dz)
					{
						const uint32_t nz = uint32_t(int(z) + dz);
						for (int dx = -1; dx <= 1; ++dx)
						{
							if (dx == 0 && dz == 0)
								continue;
							const uint32_t nx = uint32_t(int(x) + dx);
							const uint32_t nIdx = nz * W + nx;
							if (isSkyGround[nIdx] == 0u)
								continue;
							const float drop = h0 - in.height[nIdx];
							if (drop > 0.0f)
							{
								const float slope = drop * ((dx != 0 && dz != 0) ? invDiagH : invH);
								if (slope > maxDownSlope)
									maxDownSlope = slope;
							}
						}
					}
					if (maxDownSlope > kSteepSlopeTan)
						isDrainage = true;
				}

				if (isDrainage)
				{
					visited[idx] = 1u;
					filled[idx] = isSkyGround[idx] ? in.height[idx] : -FLT_MAX;
					pq.push(PqNode{ filled[idx], idx });
				}
			}
		}

		uint32_t popCounter = 0u;
		while (pitHead < pitQueue.size() || !pq.empty())
		{
			if ((++popCounter & 8191u) == 0u && isCancelled())
				return false;

			uint32_t curIdx = 0u;
			float curElev = -FLT_MAX;
			if (pitHead < pitQueue.size())
			{
				curIdx = pitQueue[pitHead++];
				curElev = filled[curIdx];
			}
			else
			{
				curIdx = pq.top().idx;
				curElev = pq.top().elev;
				pq.pop();
			}

			const uint32_t cx = curIdx % W;
			const uint32_t cz = curIdx / W;
			const int zLo = (cz > 0u) ? -1 : 0;
			const int zHi = (cz + 1u < H) ? 1 : 0;
			const int xLo = (cx > 0u) ? -1 : 0;
			const int xHi = (cx + 1u < W) ? 1 : 0;

			for (int dz = zLo; dz <= zHi; ++dz)
			{
				const uint32_t rowBase = uint32_t(int(cz) + dz) * W;
				for (int dx = xLo; dx <= xHi; ++dx)
				{
					if (dx == 0 && dz == 0)
						continue;
					const uint32_t nIdx = rowBase + uint32_t(int(cx) + dx);
					if (visited[nIdx] != 0u)
						continue;
					visited[nIdx] = 1u;
					const float nH = in.height[nIdx];
					if (nH <= curElev)
					{
						filled[nIdx] = curElev;
						pitQueue.push_back(nIdx);
					}
					else
					{
						filled[nIdx] = nH;
						pq.push(PqNode{ nH, nIdx });
					}
				}
			}
		}

		// Free Priority-Flood temporaries before smoothing & basin analysis
		std::vector<uint8_t>().swap(visited);
		std::vector<uint32_t>().swap(pitQueue);

		if (isCancelled())
			return false;

		// Separable 1D uniform cubic B-spline (1/6, 2/3, 1/6) smoothing of H over sky-exposed ground
		std::vector<float> smoothTemp(N, 0.0f);
		std::vector<float> smoothH(N, 0.0f);
		constexpr float kW0 = 1.0f / 6.0f;
		constexpr float kW1 = 4.0f / 6.0f;

		for (uint32_t z = 0; z < H; ++z)
		{
			const uint32_t row = z * W;
			for (uint32_t x = 0; x < W; ++x)
			{
				const uint32_t idx = row + x;
				if (isSkyGround[idx] == 0u)
					continue;
				float sum = in.height[idx] * kW1;
				float wSum = kW1;
				if (x > 0u && isSkyGround[idx - 1u] != 0u) { sum += in.height[idx - 1u] * kW0; wSum += kW0; }
				if (x + 1u < W && isSkyGround[idx + 1u] != 0u) { sum += in.height[idx + 1u] * kW0; wSum += kW0; }
				smoothTemp[idx] = sum / wSum;
			}
		}
		for (uint32_t z = 0; z < H; ++z)
		{
			const uint32_t row = z * W;
			for (uint32_t x = 0; x < W; ++x)
			{
				const uint32_t idx = row + x;
				if (isSkyGround[idx] == 0u)
					continue;
				float sum = smoothTemp[idx] * kW1;
				float wSum = kW1;
				if (z > 0u && isSkyGround[idx - W] != 0u) { sum += smoothTemp[idx - W] * kW0; wSum += kW0; }
				if (z + 1u < H && isSkyGround[idx + W] != 0u) { sum += smoothTemp[idx + W] * kW0; wSum += kW0; }
				smoothH[idx] = sum / wSum;
			}
		}
		std::vector<float>().swap(smoothTemp);

		if (isCancelled())
			return false;

		// Label 8-connected depressions where filled > H and |filled[a] - filled[b]| < 5 mm
		std::vector<uint32_t> basinLabel(N, 0u);
		std::vector<uint32_t> bfsQueue;
		std::vector<uint32_t> basinCells;
		std::vector<uint32_t> coreCells1;
		std::vector<uint32_t> coreCells2;
		std::vector<uint8_t>  coreMask(N, 0u);
		std::vector<uint8_t>  cardinalVisited(N, 0u);

		std::vector<float>   outSpill(N, kRainNoElevation);
		std::vector<float>   outMaxDepth(N, 0.0f);
		std::vector<uint8_t> acceptedMask(N, 0u);

		uint32_t nextBasinId = 0u;
		const float cellArea = cellSize * cellSize;

		for (uint32_t seedIdx = 0; seedIdx < N; ++seedIdx)
		{
			if ((seedIdx & 16383u) == 0u && isCancelled())
				return false;

			if (basinLabel[seedIdx] != 0u || isSkyGround[seedIdx] == 0u)
				continue;
			if (!(filled[seedIdx] > in.height[seedIdx] + 1e-5f))
				continue;

			const uint32_t curBasin = ++nextBasinId;
			++stats.totalBasinsFound;

			basinCells.clear();
			bfsQueue.clear();
			basinLabel[seedIdx] = curBasin;
			bfsQueue.push_back(seedIdx);

			for (size_t qh = 0; qh < bfsQueue.size(); ++qh)
			{
				const uint32_t u = bfsQueue[qh];
				basinCells.push_back(u);
				const float uFill = filled[u];
				const uint32_t ux = u % W;
				const uint32_t uz = u / W;

				const int zLo = (uz > 0u) ? -1 : 0;
				const int zHi = (uz + 1u < H) ? 1 : 0;
				const int xLo = (ux > 0u) ? -1 : 0;
				const int xHi = (ux + 1u < W) ? 1 : 0;

				for (int dz = zLo; dz <= zHi; ++dz)
				{
					const uint32_t rowBase = uint32_t(int(uz) + dz) * W;
					for (int dx = xLo; dx <= xHi; ++dx)
					{
						if (dx == 0 && dz == 0)
							continue;
						const uint32_t v = rowBase + uint32_t(int(ux) + dx);
						if (basinLabel[v] != 0u || isSkyGround[v] == 0u)
							continue;
						if (!(filled[v] > in.height[v] + 1e-5f))
							continue;
						if (std::fabs(filled[v] - uFill) >= kBasinLevelTol)
							continue;
						basinLabel[v] = curBasin;
						bfsQueue.push_back(v);
					}
				}
			}

			// Gate 1: Reject giant flat map-seam lakes (> 120 m^2)
			const float areaM2 = float(basinCells.size()) * cellArea;
			if (areaM2 > kMaxBasinAreaM2)
			{
				++stats.basinsRejectedArea;
				continue;
			}

			// Gate 2: Morphological erosion core test (4-connected).
			// 1-pass always rejects 1-texel and 2-texel seam cracks while preserving >= 3x3 street puddles.
			// Macro basins (> 16 m^2) additionally require a 2-pass core to reject narrow 3-texel trenches.
			coreCells1.clear();
			for (uint32_t u : basinCells)
			{
				const uint32_t ux = u % W;
				const uint32_t uz = u / W;
				if (ux == 0u || uz == 0u || ux + 1u >= W || uz + 1u >= H)
					continue;
				if (basinLabel[u - 1u] == curBasin &&
					basinLabel[u + 1u] == curBasin &&
					basinLabel[u - W]  == curBasin &&
					basinLabel[u + W]  == curBasin)
				{
					coreCells1.push_back(u);
				}
			}

			if (coreCells1.empty())
			{
				++stats.basinsRejectedErosion;
				continue;
			}

			const std::vector<uint32_t>* activeCore = &coreCells1;
			if (areaM2 > 16.0f)
			{
				for (uint32_t u : coreCells1)
					coreMask[u] = 1u;

				coreCells2.clear();
				for (uint32_t u : coreCells1)
				{
					const uint32_t ux = u % W;
					const uint32_t uz = u / W;
					if (ux == 0u || uz == 0u || ux + 1u >= W || uz + 1u >= H)
						continue;
					if (coreMask[u - 1u] && coreMask[u + 1u] && coreMask[u - W] && coreMask[u + W])
						coreCells2.push_back(u);
				}

				for (uint32_t u : coreCells1)
					coreMask[u] = 0u;

				if (coreCells2.empty())
				{
					++stats.basinsRejectedErosion;
					continue;
				}
				activeCore = &coreCells2;
			}

			// Gate 3: Noise-free smoothed ground depth check & depth clamp (<= 0.15 m)
			float spillLevel = FLT_MAX;
			for (uint32_t u : basinCells)
				spillLevel = (std::min)(spillLevel, filled[u]);

			float minCoreSmoothH = FLT_MAX;
			uint32_t pitIdx = (*activeCore)[0];
			float pitMinH = FLT_MAX;
			for (uint32_t u : *activeCore)
			{
				if (smoothH[u] < minCoreSmoothH)
					minCoreSmoothH = smoothH[u];
				if (in.height[u] < pitMinH)
				{
					pitMinH = in.height[u];
					pitIdx = u;
				}
			}

			const float smoothedDepth = spillLevel - minCoreSmoothH;
			if (smoothedDepth < kMinPuddleDepth)
			{
				++stats.basinsRejectedDepth;
				continue;
			}

			// Clamp W_spill to pitMinH + 0.15 m so runtime drying (W_cur = W_spill - (1-fill)*maxDepth)
			// always reaches 0 depth cleanly at fill=0 and never exceeds 0.15 m at fill=1.
			const float clampedSpill = (std::min)(spillLevel, pitMinH + kMaxPuddleDepth);
			const float clampedMaxDepth = (std::max)(kMinPuddleDepth, (std::min)(kMaxPuddleDepth, clampedSpill - pitMinH));

			// Gate 4: 4-connected cardinal growth from basin pit minimum (prevents diagonal curb leaks)
			bfsQueue.clear();
			cardinalVisited[pitIdx] = 1u;
			bfsQueue.push_back(pitIdx);

			for (size_t qh = 0; qh < bfsQueue.size(); ++qh)
			{
				const uint32_t u = bfsQueue[qh];
				const uint32_t ux = u % W;
				const uint32_t uz = u / W;
				const uint32_t nbrs[4] =
				{
					(ux > 0u)      ? (u - 1u) : u,
					(ux + 1u < W)  ? (u + 1u) : u,
					(uz > 0u)      ? (u - W)  : u,
					(uz + 1u < H)  ? (u + W)  : u,
				};
				for (uint32_t v : nbrs)
				{
					if (v == u || cardinalVisited[v] != 0u)
						continue;
					if (basinLabel[v] != curBasin)
						continue;
					if (!(in.height[v] < clampedSpill - 1e-5f))
						continue;
					cardinalVisited[v] = 1u;
					bfsQueue.push_back(v);
				}
			}

			// Commit cardinally-grown basin cells
			++stats.basinsAccepted;
			for (uint32_t u : bfsQueue)
			{
				outSpill[u] = clampedSpill;
				outMaxDepth[u] = clampedMaxDepth;
				acceptedMask[u] = 1u;
				cardinalVisited[u] = 0u;
				++stats.acceptedPuddleCells;
			}
		}

		// Free labeling buffers before chamfer rim pass
		std::vector<uint32_t>().swap(basinLabel);
		std::vector<float>().swap(filled);
		std::vector<float>().swap(smoothH);
		std::vector<uint8_t>().swap(coreMask);
		std::vector<uint8_t>().swap(cardinalVisited);

		if (isCancelled())
			return false;

		// 3x3 Chamfer distance transform for capillary wet shoreline ring (15-25 cm)
		constexpr float kInfDist = 1e9f;
		constexpr float kMaxRimStepElev = 0.12f; // capillary wicking does not climb tall vertical curbs
		std::vector<float> rimDist(N, kInfDist);
		for (size_t i = 0; i < N; ++i)
		{
			if (acceptedMask[i] != 0u)
				rimDist[i] = 0.0f;
		}

		const float stepCard = cellSize;
		const float stepDiag = cellSize * 1.41421356f;

		auto relaxChamfer = [&](uint32_t dstIdx, uint32_t srcIdx, float step)
		{
			const float cand = rimDist[srcIdx] + step;
			if (cand >= rimDist[dstIdx])
				return;
			if (isSkyGround[dstIdx] == 0u || isSkyGround[srcIdx] == 0u)
				return;
			if (std::fabs(in.height[dstIdx] - in.height[srcIdx]) > kMaxRimStepElev)
				return;
			rimDist[dstIdx] = cand;
		};

		// Forward scan
		for (uint32_t z = 0; z < H; ++z)
		{
			const uint32_t row = z * W;
			for (uint32_t x = 0; x < W; ++x)
			{
				const uint32_t idx = row + x;
				if (x > 0u) relaxChamfer(idx, idx - 1u, stepCard);
				if (z > 0u)
				{
					relaxChamfer(idx, idx - W, stepCard);
					if (x > 0u) relaxChamfer(idx, idx - W - 1u, stepDiag);
					if (x + 1u < W) relaxChamfer(idx, idx - W + 1u, stepDiag);
				}
			}
		}
		// Backward scan
		for (uint32_t z = H; z-- > 0u; )
		{
			const uint32_t row = z * W;
			for (uint32_t x = W; x-- > 0u; )
			{
				const uint32_t idx = row + x;
				if (x + 1u < W) relaxChamfer(idx, idx + 1u, stepCard);
				if (z + 1u < H)
				{
					relaxChamfer(idx, idx + W, stepCard);
					if (x + 1u < W) relaxChamfer(idx, idx + W + 1u, stepDiag);
					if (x > 0u) relaxChamfer(idx, idx + W - 1u, stepDiag);
				}
			}
		}

		// Pack RGBA16F output payload
		const float maxRimDist = (std::max)(0.25f, 1.45f * cellSize);
		out.puddleRgba16f.resize(N * 4u);
		for (size_t i = 0; i < N; ++i)
		{
			const bool hasPuddle = (acceptedMask[i] != 0u);
			const bool hasPermWater = ((in.flags[i] & kCellPermanentWater) != 0u) && std::isfinite(in.waterY[i]);

			float rim = 0.0f;
			if (hasPuddle)
				rim = 1.0f;
			else if (rimDist[i] < maxRimDist)
				rim = (std::max)(0.0f, (std::min)(1.0f, 1.0f - (rimDist[i] / maxRimDist)));

			out.puddleRgba16f[i * 4u + 0u] = FloatToHalf(hasPuddle ? outSpill[i] : kRainNoElevation);
			out.puddleRgba16f[i * 4u + 1u] = FloatToHalf(hasPuddle ? outMaxDepth[i] : 0.0f);
			out.puddleRgba16f[i * 4u + 2u] = FloatToHalf(hasPermWater ? in.waterY[i] : kRainNoElevation);
			out.puddleRgba16f[i * 4u + 3u] = FloatToHalf(rim);
		}

		if (outStats)
			*outStats = stats;

		return !isCancelled();
	}

	// ------------------------------------------------------------------------
	// Helper: Sample Ground Elevation from Heightfield Input (with Ring Fallback)
	// ------------------------------------------------------------------------
	inline bool SampleHeightfieldGroundY(const SRainHeightfieldInput& hf, float wx, float wz, float& outY)
	{
		const uint32_t W = hf.grid.width;
		const uint32_t H = hf.grid.height;
		if (W == 0u || H == 0u || hf.grid.cellSize <= 0.0f)
			return false;

		const int cx = int(std::floor((wx - hf.grid.originX) / hf.grid.cellSize));
		const int cz = int(std::floor((wz - hf.grid.originZ) / hf.grid.cellSize));
		if (cx < 0 || cz < 0 || cx >= int(W) || cz >= int(H))
			return false;

		const size_t idx = size_t(cz) * W + size_t(cx);
		if (hf.groundRefY.size() == size_t(W) * H && std::isfinite(hf.groundRefY[idx]) && hf.groundRefY[idx] > -9000.0f)
		{
			outY = hf.groundRefY[idx];
			return true;
		}
		if (hf.flags.size() == size_t(W) * H && hf.height.size() == size_t(W) * H)
		{
			if ((hf.flags[idx] & kCellSkyGround) != 0u && std::isfinite(hf.height[idx]) && hf.height[idx] > -9000.0f)
			{
				outY = hf.height[idx];
				return true;
			}
			// Under a roof footprint where SkyMask == 0 and no groundRefY was recorded,
			// search expanding rings up to 16 cells (~4-8 m) for surrounding outdoor ground.
			for (int r = 1; r <= 16; ++r)
			{
				float bestY = FLT_MAX;
				bool found = false;
				for (int dz = -r; dz <= r; ++dz)
				{
					const int nz = cz + dz;
					if (nz < 0 || nz >= int(H)) continue;
					for (int dx = -r; dx <= r; ++dx)
					{
						if (std::abs(dx) != r && std::abs(dz) != r)
							continue;
						const int nx = cx + dx;
						if (nx < 0 || nx >= int(W)) continue;
						const size_t nIdx = size_t(nz) * W + size_t(nx);
						if ((hf.flags[nIdx] & kCellSkyGround) != 0u &&
							std::isfinite(hf.height[nIdx]) && hf.height[nIdx] > -9000.0f)
						{
							if (hf.height[nIdx] < bestY)
							{
								bestY = hf.height[nIdx];
								found = true;
							}
						}
					}
				}
				if (found)
				{
					outY = bestY;
					return true;
				}
			}
		}
		return false;
	}

	// ------------------------------------------------------------------------
	// Algorithm 2: Automatic Roof-Edge & Overhang Runoff Bake
	// ------------------------------------------------------------------------
	// Callbacks:
	//   isSkyClear(x, y, z)      -> true if upward sky ray from (x, y, z) hits nothing
	//   queryClearance(x, y, z)  -> vertical drop distance below (x, y, z) to nearest solid/ground
	template <typename SkyClearFn, typename DownClearanceFn>
	inline bool BakeRoofEdges(
		const std::vector<SRoofCandidateTri>& candidates,
		const SRainHeightfieldInput& heightfield,
		SkyClearFn&& isSkyClear,
		DownClearanceFn&& queryClearance,
		std::vector<SRoofEdgeEmitter>& outEdges,
		const std::atomic<bool>* cancelFlag = nullptr,
		uint32_t* outRoofTrisKept = nullptr)
	{
		auto isCancelled = [cancelFlag]() -> bool
		{
			return cancelFlag && cancelFlag->load(std::memory_order_acquire);
		};

		outEdges.clear();
		if (outRoofTrisKept)
			*outRoofTrisKept = 0u;
		if (candidates.empty())
			return true;

		struct WeldedPosKey
		{
			int32_t x, y, z;
			bool operator==(const WeldedPosKey& o) const { return x == o.x && y == o.y && z == o.z; }
		};
		struct WeldedPosHash
		{
			size_t operator()(const WeldedPosKey& k) const
			{
				uint64_t h = 14695981039346656037ull;
				h = (h ^ uint64_t(uint32_t(k.x))) * 1099511628211ull;
				h = (h ^ uint64_t(uint32_t(k.y))) * 1099511628211ull;
				h = (h ^ uint64_t(uint32_t(k.z))) * 1099511628211ull;
				return size_t(h);
			}
		};

		struct EdgeKey
		{
			uint32_t a, b;
			bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
		};
		struct EdgeHash
		{
			size_t operator()(const EdgeKey& k) const
			{
				uint64_t v = (uint64_t(k.a) << 32) | uint64_t(k.b);
				v ^= v >> 33;
				v *= 0xff51afd7ed558ccdull;
				v ^= v >> 33;
				return size_t(v);
			}
		};

		struct Vec3 { float x, y, z; };
		struct RoofTri
		{
			uint32_t v[3];
			Vec3     normal;
			float    centroidY;
			float    area;
		};

		struct TriKey
		{
			uint32_t a, b, c;
			bool operator==(const TriKey& o) const { return a == o.a && b == o.b && c == o.c; }
		};
		struct TriKeyHash
		{
			size_t operator()(const TriKey& k) const
			{
				uint64_t h = 14695981039346656037ull;
				h = (h ^ uint64_t(k.a)) * 1099511628211ull;
				h = (h ^ uint64_t(k.b)) * 1099511628211ull;
				h = (h ^ uint64_t(k.c)) * 1099511628211ull;
				return size_t(h);
			}
		};

		std::unordered_map<WeldedPosKey, uint32_t, WeldedPosHash> vertMap;
		std::unordered_set<TriKey, TriKeyHash> seenWeldedTris;
		std::vector<Vec3> weldedPos;
		vertMap.reserve(candidates.size());
		seenWeldedTris.reserve(candidates.size() / 2u + 64u);
		weldedPos.reserve(candidates.size());

		auto weldVertex = [&](const float p[3]) -> uint32_t
		{
			const WeldedPosKey key{
				int32_t(std::lround(p[0] * 100.0f)),
				int32_t(std::lround(p[1] * 100.0f)),
				int32_t(std::lround(p[2] * 100.0f))
			};
			auto it = vertMap.find(key);
			if (it != vertMap.end())
				return it->second;
			const uint32_t id = uint32_t(weldedPos.size());
			weldedPos.push_back(Vec3{ p[0], p[1], p[2] });
			vertMap.emplace(key, id);
			return id;
		};

		std::vector<RoofTri> roofTris;
		roofTris.reserve(candidates.size() / 4u + 64u);

		// Step 1: Filter sky-exposed elevated roof triangles
		for (size_t i = 0; i < candidates.size(); ++i)
		{
			if ((i & 4095u) == 0u && isCancelled())
				return false;

			const SRoofCandidateTri& c = candidates[i];
			const float e1x = c.v1[0] - c.v0[0], e1y = c.v1[1] - c.v0[1], e1z = c.v1[2] - c.v0[2];
			const float e2x = c.v2[0] - c.v0[0], e2y = c.v2[1] - c.v0[1], e2z = c.v2[2] - c.v0[2];
			const float cx = e1y * e2z - e1z * e2y;
			const float cy = e1z * e2x - e1x * e2z;
			const float cz = e1x * e2y - e1y * e2x;
			const float dblArea = std::sqrt(cx * cx + cy * cy + cz * cz);
			if (dblArea < 2e-4f)
				continue;

			Vec3 n{ c.normal[0], c.normal[1], c.normal[2] };
			const float nLen = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
			if (nLen > 1e-4f)
			{
				n.x /= nLen; n.y /= nLen; n.z /= nLen;
			}
			else
			{
				n.x = cx / dblArea; n.y = cy / dblArea; n.z = cz / dblArea;
			}

			if (n.y <= 0.30f)
				continue;

			const float centX = (c.v0[0] + c.v1[0] + c.v2[0]) * (1.0f / 3.0f);
			const float centY = (c.v0[1] + c.v1[1] + c.v2[1]) * (1.0f / 3.0f);
			const float centZ = (c.v0[2] + c.v1[2] + c.v2[2]) * (1.0f / 3.0f);

			float groundY = 0.0f;
			if (SampleHeightfieldGroundY(heightfield, centX, centZ, groundY))
			{
				if (centY <= groundY + 1.4f)
					continue;
			}

			if (!isSkyClear(centX, centY, centZ))
				continue;

			const uint32_t v0 = weldVertex(c.v0);
			const uint32_t v1 = weldVertex(c.v1);
			const uint32_t v2 = weldVertex(c.v2);
			if (v0 == v1 || v1 == v2 || v2 == v0)
				continue;

			// Deduplicate coplanar / opposing twin faces within 1 cm welding tolerance
			// (prevents thin < 1 cm two-sided roof sheets from suppressing all boundary lip edges
			//  or double-counting catchment area).
			uint32_t sv[3] = { v0, v1, v2 };
			if (sv[0] > sv[1]) std::swap(sv[0], sv[1]);
			if (sv[1] > sv[2]) std::swap(sv[1], sv[2]);
			if (sv[0] > sv[1]) std::swap(sv[0], sv[1]);
			if (!seenWeldedTris.emplace(TriKey{ sv[0], sv[1], sv[2] }).second)
				continue;

			RoofTri rt{};
			rt.v[0] = v0;
			rt.v[1] = v1;
			rt.v[2] = v2;
			rt.normal = n;
			rt.centroidY = centY;
			rt.area = 0.5f * dblArea;
			roofTris.push_back(rt);
		}

		if (outRoofTrisKept)
			*outRoofTrisKept = uint32_t(roofTris.size());

		if (roofTris.empty() || isCancelled())
			return !isCancelled();

		// Step 2: Build undirected welded edge map
		struct EdgeIncident
		{
			uint32_t tris[4];
			uint8_t  count = 0;
		};
		std::unordered_map<EdgeKey, EdgeIncident, EdgeHash> edgeMap;
		edgeMap.reserve(roofTris.size() * 2u);

		auto makeEdgeKey = [](uint32_t a, uint32_t b) -> EdgeKey
		{
			return (a < b) ? EdgeKey{ a, b } : EdgeKey{ b, a };
		};

		for (uint32_t t = 0; t < uint32_t(roofTris.size()); ++t)
		{
			const RoofTri& rt = roofTris[t];
			for (uint32_t e = 0; e < 3u; ++e)
			{
				const EdgeKey ek = makeEdgeKey(rt.v[e], rt.v[(e + 1u) % 3u]);
				EdgeIncident& inc = edgeMap[ek];
				if (inc.count < 4u)
					inc.tris[inc.count++] = t;
			}
		}

		// Compute graph distance to nearest lip edge (used as tie-breaker on perfectly flat roofs)
		const uint32_t numRoof = uint32_t(roofTris.size());
		std::vector<uint32_t> distToLip(numRoof, UINT32_MAX);
		std::vector<uint32_t> lipBfs;
		lipBfs.reserve(numRoof);

		// All entries in roofTris are pre-filtered to normal.y > 0.30f (steep walls/fascias are excluded),
		// so any edge with <= 1 incident roof triangle is either an open boundary or a sharp wall/drop lip.
		auto isLipEdgeForTri = [&](uint32_t /*triIdx*/, const EdgeIncident& inc) -> bool
		{
			return inc.count <= 1u;
		};

		for (uint32_t t = 0; t < numRoof; ++t)
		{
			const RoofTri& rt = roofTris[t];
			for (uint32_t e = 0; e < 3u; ++e)
			{
				const EdgeKey ek = makeEdgeKey(rt.v[e], rt.v[(e + 1u) % 3u]);
				if (isLipEdgeForTri(t, edgeMap[ek]))
				{
					distToLip[t] = 0u;
					lipBfs.push_back(t);
					break;
				}
			}
		}
		for (size_t qh = 0; qh < lipBfs.size(); ++qh)
		{
			const uint32_t t = lipBfs[qh];
			const RoofTri& rt = roofTris[t];
			for (uint32_t e = 0; e < 3u; ++e)
			{
				const EdgeKey ek = makeEdgeKey(rt.v[e], rt.v[(e + 1u) % 3u]);
				const EdgeIncident& inc = edgeMap[ek];
				for (uint8_t k = 0; k < inc.count; ++k)
				{
					const uint32_t nbr = inc.tris[k];
					if (distToLip[nbr] == UINT32_MAX)
					{
						distToLip[nbr] = distToLip[t] + 1u;
						lipBfs.push_back(nbr);
					}
				}
			}
		}

		// Step 3: Sort roof tris highest-to-lowest centroid.y (tie-break: farthest from lip first for flat roofs)
		std::vector<uint32_t> order(numRoof);
		for (uint32_t i = 0; i < numRoof; ++i)
			order[i] = i;

		std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b)
		{
			const float dy = roofTris[a].centroidY - roofTris[b].centroidY;
			if (std::fabs(dy) > 1e-4f)
				return dy > 0.0f;
			return distToLip[a] > distToLip[b];
		});

		// Seed catchment flow = area * N.y (projected horizontal area in m^2)
		std::vector<float> triFlow(numRoof, 0.0f);
		for (uint32_t i = 0; i < numRoof; ++i)
			triFlow[i] = roofTris[i].area * roofTris[i].normal.y;

		struct LipAccum
		{
			float    flow = 0.0f;
			uint32_t vA = 0u;
			uint32_t vB = 0u;
			uint32_t vOpp = 0u;
		};
		std::unordered_map<EdgeKey, LipAccum, EdgeHash> lipEdges;
		lipEdges.reserve(numRoof / 2u + 32u);

		// Propagate downhill across shared roof edges & accumulate into runoff lips
		for (size_t oi = 0; oi < order.size(); ++oi)
		{
			if ((oi & 4095u) == 0u && isCancelled())
				return false;

			const uint32_t t = order[oi];
			const float curFlow = triFlow[t];
			if (curFlow <= 0.0f)
				continue;

			const RoofTri& rt = roofTris[t];
			const float slopeXZLen = std::sqrt(rt.normal.x * rt.normal.x + rt.normal.z * rt.normal.z);
			const bool isPitched = (slopeXZLen > 0.05f);

			struct OutTarget
			{
				bool     isLip;
				uint32_t nbrTri;
				EdgeKey  ek;
				uint32_t vA, vB, vOpp;
				float    weight;
			};
			OutTarget targets[12]{};
			uint32_t targetCount = 0u;
			float totalWeight = 0.0f;

			// Primary pass: strict positive downhill drops (to lower neighbors or downhill lip edges)
			for (uint32_t e = 0; e < 3u; ++e)
			{
				const uint32_t vA = rt.v[e];
				const uint32_t vB = rt.v[(e + 1u) % 3u];
				const uint32_t vOpp = rt.v[(e + 2u) % 3u];
				const EdgeKey ek = makeEdgeKey(vA, vB);
				const EdgeIncident& inc = edgeMap[ek];

				const Vec3& pA = weldedPos[vA];
				const Vec3& pB = weldedPos[vB];
				const float dx = pB.x - pA.x, dy = pB.y - pA.y, dz = pB.z - pA.z;
				const float edgeLen = std::sqrt(dx * dx + dy * dy + dz * dz);
				if (edgeLen < 1e-4f)
					continue;

				if (isLipEdgeForTri(t, inc))
				{
					const float midY = 0.5f * (pA.y + pB.y);
					float w = 0.0f;
					if (isPitched)
					{
						// Outward horizontal normal of edge relative to opposite vertex
						const float hLen = std::sqrt(dx * dx + dz * dz);
						if (hLen > 1e-4f)
						{
							float ox = -dz / hLen;
							float oz =  dx / hLen;
							const Vec3& pOpp = weldedPos[vOpp];
							const float fx = 0.5f * (pA.x + pB.x) - pOpp.x;
							const float fz = 0.5f * (pA.z + pB.z) - pOpp.z;
							if (ox * fx + oz * fz < 0.0f) { ox = -ox; oz = -oz; }
							// Steepest descent in XZ is along (+normal.x, +normal.z)
							const float align = (ox * rt.normal.x + oz * rt.normal.z) / slopeXZLen;
							if (align > 0.15f && midY <= rt.centroidY + 0.05f)
								w = align * edgeLen * (std::max)(0.05f, rt.centroidY - midY + 0.05f);
						}
					}
					else
					{
						w = edgeLen;
					}
					if (w > 0.0f && targetCount < 12u)
					{
						targets[targetCount++] = OutTarget{ true, 0u, ek, vA, vB, vOpp, w };
						totalWeight += w;
					}
				}
				else
				{
					for (uint8_t k = 0; k < inc.count; ++k)
					{
						const uint32_t nbr = inc.tris[k];
						if (nbr == t || roofTris[nbr].normal.y < 0.15f)
							continue;
						const float drop = rt.centroidY - roofTris[nbr].centroidY;
						if (drop > 1e-4f && targetCount < 12u)
						{
							const float w = drop * edgeLen;
							targets[targetCount++] = OutTarget{ false, nbr, ek, vA, vB, vOpp, w };
							totalWeight += w;
						}
					}
				}
			}

			// Fallback pass for perfectly flat roofs (no elevation drop): route toward nearest lip edge
			if (totalWeight <= 0.0f)
			{
				for (uint32_t e = 0; e < 3u; ++e)
				{
					const uint32_t vA = rt.v[e];
					const uint32_t vB = rt.v[(e + 1u) % 3u];
					const uint32_t vOpp = rt.v[(e + 2u) % 3u];
					const EdgeKey ek = makeEdgeKey(vA, vB);
					const EdgeIncident& inc = edgeMap[ek];
					const Vec3& pA = weldedPos[vA];
					const Vec3& pB = weldedPos[vB];
					const float dx = pB.x - pA.x, dy = pB.y - pA.y, dz = pB.z - pA.z;
					const float edgeLen = std::sqrt(dx * dx + dy * dy + dz * dz);
					if (edgeLen < 1e-4f)
						continue;

					if (isLipEdgeForTri(t, inc))
					{
						if (targetCount < 12u)
						{
							targets[targetCount++] = OutTarget{ true, 0u, ek, vA, vB, vOpp, edgeLen };
							totalWeight += edgeLen;
						}
					}
					else
					{
						for (uint8_t k = 0; k < inc.count; ++k)
						{
							const uint32_t nbr = inc.tris[k];
							if (nbr == t || roofTris[nbr].normal.y < 0.15f)
								continue;
							if (distToLip[nbr] < distToLip[t] && targetCount < 12u)
							{
								targets[targetCount++] = OutTarget{ false, nbr, ek, vA, vB, vOpp, edgeLen };
								totalWeight += edgeLen;
							}
						}
					}
				}
			}

			if (totalWeight > 0.0f)
			{
				const float invW = curFlow / totalWeight;
				for (uint32_t k = 0; k < targetCount; ++k)
				{
					const OutTarget& tgt = targets[k];
					const float portion = tgt.weight * invW;
					if (tgt.isLip)
					{
						LipAccum& la = lipEdges[tgt.ek];
						if (la.flow <= 0.0f)
						{
							la.vA = tgt.vA;
							la.vB = tgt.vB;
							la.vOpp = tgt.vOpp;
						}
						la.flow += portion;
					}
					else
					{
						triFlow[tgt.nbrTri] += portion;
					}
				}
			}
		}

		if (isCancelled())
			return false;

		// Step 4: Filter lip edges, compute outward horizontal normal & clearance, sort and cap
		outEdges.reserve((std::min)(lipEdges.size(), size_t(kMaxRoofEdges)));
		size_t edgeCounter = 0u;
		for (const auto& kv : lipEdges)
		{
			if ((++edgeCounter & 1023u) == 0u && isCancelled())
				return false;

			const LipAccum& la = kv.second;
			if (la.flow < 0.35f)
				continue;

			const Vec3& p0 = weldedPos[la.vA];
			const Vec3& p1 = weldedPos[la.vB];
			const float dx = p1.x - p0.x;
			const float dy = p1.y - p0.y;
			const float dz = p1.z - p0.z;
			const float length = std::sqrt(dx * dx + dy * dy + dz * dz);
			if (length < 0.25f)
				continue;

			const float hLen = std::sqrt(dx * dx + dz * dz);
			if (hLen < 1e-4f)
				continue;

			// Outward horizontal unit vector perpendicular to the lip edge, pointing away from roof interior
			float ox = -dz / hLen;
			float oz =  dx / hLen;
			const float midX = 0.5f * (p0.x + p1.x);
			const float midY = 0.5f * (p0.y + p1.y);
			const float midZ = 0.5f * (p0.z + p1.z);
			const Vec3& pOpp = weldedPos[la.vOpp];
			const float fx = midX - pOpp.x;
			const float fz = midZ - pOpp.z;
			if (ox * fx + oz * fz < 0.0f)
			{
				ox = -ox;
				oz = -oz;
			}

			// Probe slightly outside the roof lip for vertical drop clearance (>= 1.0 m)
			const float probeX = midX + ox * 0.15f;
			const float probeZ = midZ + oz * 0.15f;
			const float clearance = queryClearance(probeX, midY, probeZ);
			if (clearance < 1.0f)
				continue;

			SRoofEdgeEmitter em{};
			em.p0[0] = p0.x; em.p0[1] = p0.y; em.p0[2] = p0.z;
			em.length = length;
			em.p1[0] = p1.x; em.p1[1] = p1.y; em.p1[2] = p1.z;
			em.flowRate = la.flow / length; // m^2 catchment per linear meter (flowRate * length == total edgeFlow)
			em.outwardDir[0] = ox; em.outwardDir[1] = 0.0f; em.outwardDir[2] = oz;
			em.clearance = clearance;
			outEdges.push_back(em);
		}

		// Sort descending by total catchment (flowRate * length) and cap at kMaxRoofEdges
		std::sort(outEdges.begin(), outEdges.end(), [](const SRoofEdgeEmitter& a, const SRoofEdgeEmitter& b)
		{
			return (a.flowRate * a.length) > (b.flowRate * b.length);
		});
		if (outEdges.size() > kMaxRoofEdges)
			outEdges.resize(kMaxRoofEdges);

		return !isCancelled();
	}

	// ------------------------------------------------------------------------
	// Binary .nrrc Disk Cache Serialization & Deserialization (with FNV-1a Checksum)
	// ------------------------------------------------------------------------
#pragma pack(push, 1)
	struct SRainCacheFileHeader
	{
		uint32_t magic;
		uint32_t version;
		uint64_t cacheKey64;
		uint32_t gridWidth;
		uint32_t gridHeight;
		float    originX;
		float    originZ;
		float    cellSize;
		uint32_t roofEdgeCount;
		uint32_t payloadBytes;
		uint64_t checksum64;
	};
#pragma pack(pop)
	static_assert(sizeof(SRainCacheFileHeader) == 52, "SRainCacheFileHeader must be tightly packed (52 bytes)");

	inline uint64_t ComputeCacheChecksum64(SRainCacheFileHeader hdr, const void* payload, size_t payloadBytes)
	{
		hdr.checksum64 = 0ull;
		uint64_t h = 14695981039346656037ull;
		h = Fnv1a64Update(h, &hdr, sizeof(hdr));
		if (payload && payloadBytes > 0u)
			h = Fnv1a64Update(h, payload, payloadBytes);
		return h;
	}

	inline bool SerializeRainCache(uint64_t cacheKey64, const SRainBakeResult& result, std::vector<uint8_t>& outBytes)
	{
		outBytes.clear();
		const uint32_t w = result.grid.width;
		const uint32_t h = result.grid.height;
		if (w == 0u || h == 0u || w > kMaxRainGridDim || h > kMaxRainGridDim || result.grid.cellSize <= 0.0f)
			return false;
		if (result.puddleRgba16f.size() != size_t(w) * size_t(h) * 4u)
			return false;
		if (result.roofEdges.size() > kMaxRoofEdges)
			return false;

		const uint64_t puddleBytes = uint64_t(result.puddleRgba16f.size()) * sizeof(uint16_t);
		const uint64_t roofBytes = uint64_t(result.roofEdges.size()) * sizeof(SRoofEdgeEmitter);
		const uint64_t totalPayload = puddleBytes + roofBytes;
		if (totalPayload > UINT32_MAX)
			return false;

		SRainCacheFileHeader hdr{};
		hdr.magic = kRainCacheMagic;
		hdr.version = kRainCacheFormatVersion;
		hdr.cacheKey64 = cacheKey64;
		hdr.gridWidth = w;
		hdr.gridHeight = h;
		hdr.originX = result.grid.originX;
		hdr.originZ = result.grid.originZ;
		hdr.cellSize = result.grid.cellSize;
		hdr.roofEdgeCount = uint32_t(result.roofEdges.size());
		hdr.payloadBytes = uint32_t(totalPayload);
		hdr.checksum64 = 0ull;

		outBytes.resize(sizeof(SRainCacheFileHeader) + size_t(totalPayload));
		uint8_t* payloadDst = outBytes.data() + sizeof(SRainCacheFileHeader);
		if (puddleBytes > 0u)
			std::memcpy(payloadDst, result.puddleRgba16f.data(), size_t(puddleBytes));
		if (roofBytes > 0u)
			std::memcpy(payloadDst + puddleBytes, result.roofEdges.data(), size_t(roofBytes));

		hdr.checksum64 = ComputeCacheChecksum64(hdr, payloadDst, size_t(totalPayload));
		std::memcpy(outBytes.data(), &hdr, sizeof(hdr));
		return true;
	}

	inline bool DeserializeRainCache(
		const uint8_t* data,
		size_t sizeBytes,
		uint64_t expectedCacheKey64,
		SRainBakeResult& outResult)
	{
		if (!data || sizeBytes < sizeof(SRainCacheFileHeader))
			return false;

		SRainCacheFileHeader hdr{};
		std::memcpy(&hdr, data, sizeof(hdr));

		if (hdr.magic != kRainCacheMagic || hdr.version != kRainCacheFormatVersion)
			return false;
		if (hdr.cacheKey64 != expectedCacheKey64)
			return false;
		if (hdr.gridWidth == 0u || hdr.gridWidth > kMaxRainGridDim ||
			hdr.gridHeight == 0u || hdr.gridHeight > kMaxRainGridDim)
			return false;
		if (!std::isfinite(hdr.originX) || !std::isfinite(hdr.originZ) ||
			!std::isfinite(hdr.cellSize) || hdr.cellSize <= 0.0f)
			return false;
		if (hdr.roofEdgeCount > kMaxRoofEdges)
			return false;

		const uint64_t puddleBytes = uint64_t(hdr.gridWidth) * uint64_t(hdr.gridHeight) * 4ull * sizeof(uint16_t);
		const uint64_t roofBytes = uint64_t(hdr.roofEdgeCount) * sizeof(SRoofEdgeEmitter);
		const uint64_t expectedPayload = puddleBytes + roofBytes;
		if (expectedPayload != uint64_t(hdr.payloadBytes))
			return false;
		if (sizeBytes != sizeof(SRainCacheFileHeader) + size_t(expectedPayload))
			return false;

		const uint8_t* payloadSrc = data + sizeof(SRainCacheFileHeader);
		const uint64_t computedChecksum = ComputeCacheChecksum64(hdr, payloadSrc, size_t(expectedPayload));
		if (computedChecksum != hdr.checksum64)
			return false;

		outResult.grid.width = hdr.gridWidth;
		outResult.grid.height = hdr.gridHeight;
		outResult.grid.originX = hdr.originX;
		outResult.grid.originZ = hdr.originZ;
		outResult.grid.cellSize = hdr.cellSize;

		outResult.puddleRgba16f.resize(size_t(hdr.gridWidth) * size_t(hdr.gridHeight) * 4u);
		if (puddleBytes > 0u)
			std::memcpy(outResult.puddleRgba16f.data(), payloadSrc, size_t(puddleBytes));

		outResult.roofEdges.resize(hdr.roofEdgeCount);
		if (roofBytes > 0u)
			std::memcpy(outResult.roofEdges.data(), payloadSrc + puddleBytes, size_t(roofBytes));

		return true;
	}

} // namespace rain_bake
} // namespace nextray
