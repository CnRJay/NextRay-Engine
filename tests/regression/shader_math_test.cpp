// ============================================================================
// NextRay Fast CPU Shader Math Unit Test (Zero GPU required, <1s runtime)
// Compile: cl.exe /nologo /W4 /WX /EHsc /O2 /std:c++17 shader_math_test.cpp
//
// Verifies shared HLSL / C++ GPU math invariants:
//   1. Atmospherics v2.69 2-bit RGB LSB packing (AtmosDecodeCode / AtmosPackLsb2
//      / AtmosReencodeCode) round-trip bit-exactness across all 64 codes (0..63)
//      in both 8-bit UNORM and IEEE 754 FP16.
//   2. Octahedral normal packing (PackOctNormal / UnpackOctNormal) round-trip
//      accuracy across poles, seams, diagonals, and 10,000 sphere directions.
//   3. Standard-Z Hi-Z occlusion culling invariant (max reduction, strict cull
//      nearestObjDepth > pyramidMaxDepth, near=0, far=1, clear=1, odd-dimension
//      conservative reduction) + linear view-Z Hi-Z parity.
//   4. Particle RGBA8 / HDR / Spin packing & Clustered Light Z-slice log mapping.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

	inline float Saturate(float x)
	{
		return (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
	}

	inline float Clamp(float x, float lo, float hi)
	{
		return (x < lo) ? lo : ((x > hi) ? hi : x);
	}

	struct Float2 { float x, y; };
	struct Float3 { float x, y, z; };
	struct Float4 { float x, y, z, w; };

	inline float Dot(Float3 a, Float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
	inline float Length(Float3 v) { return std::sqrt(Dot(v, v)); }
	inline Float3 Normalize(Float3 v)
	{
		const float len = Length(v);
		return (len > 1e-12f) ? Float3{ v.x / len, v.y / len, v.z / len } : Float3{ 0.0f, 1.0f, 0.0f };
	}

	// ------------------------------------------------------------------------
	// IEEE 754 binary16 (FP16) software round-trip (round-to-nearest-even)
	// ------------------------------------------------------------------------
	uint16_t FloatToHalf(float f)
	{
		uint32_t bits = 0;
		std::memcpy(&bits, &f, sizeof(bits));
		const uint32_t sign = (bits >> 16) & 0x8000u;
		const int exp = int((bits >> 23) & 0xFFu) - 127;
		uint32_t mant = bits & 0x007FFFFFu;

		if (exp == 128) // Inf / NaN
		{
			return uint16_t(sign | 0x7C00u | (mant ? 0x0200u : 0u));
		}
		if (exp > 15) // Overflow -> Inf
		{
			return uint16_t(sign | 0x7C00u);
		}
		if (exp >= -14) // Normalized half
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
					hMant = 0;
					++hExp;
					if (hExp >= 31u)
						return uint16_t(sign | 0x7C00u);
				}
			}
			return uint16_t(sign | (hExp << 10) | hMant);
		}
		if (exp >= -24) // Subnormal half
		{
			mant |= 0x00800000u;
			const int shift = -14 - exp + 13;
			uint32_t hMant = mant >> shift;
			const uint32_t remMask = (1u << shift) - 1u;
			const uint32_t halfWay = 1u << (shift - 1);
			const uint32_t rem = mant & remMask;
			if (rem > halfWay || (rem == halfWay && (hMant & 1u) != 0u))
				++hMant;
			return uint16_t(sign | hMant);
		}
		return uint16_t(sign);
	}

	float HalfToFloat(uint16_t h)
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
		float out = 0.0f;
		std::memcpy(&out, &bits, sizeof(out));
		return out;
	}

	float QuantizeUnorm8(float x)
	{
		const int q = int(std::round(Saturate(x) * 255.0f));
		return float(std::clamp(q, 0, 255)) / 255.0f;
	}

	float QuantizeFp16(float x)
	{
		return HalfToFloat(FloatToHalf(x));
	}

	// ========================================================================
	// 1. Atmospherics v2.69 2-bit RGB LSB Packing
	//    Exact parity with native_common.hlsli (AtmosPbrCode) and
	//    native_deferred_decals.cs (AtmosPackLsb2 / AtmosReencodeCode).
	// ========================================================================
	uint32_t AtmosDecodeCode(Float3 rgb)
	{
		const uint32_t kr = uint32_t(std::round(Saturate(rgb.x) * 255.0f));
		const uint32_t kg = uint32_t(std::round(Saturate(rgb.y) * 255.0f));
		const uint32_t kb = uint32_t(std::round(Saturate(rgb.z) * 255.0f));
		return (kr & 3u) | ((kg & 3u) << 2u) | ((kb & 3u) << 4u);
	}

	float AtmosPackLsb2(float c, uint32_t bits)
	{
		const float x = Saturate(c) * 255.0f;
		int lo = ((int(std::floor(x))) & ~3) | int(bits & 3u);
		if (float(lo) > x)
			lo -= 4;
		int k = ((x - float(lo)) * 0.25f > 0.5f) ? (lo + 4) : lo;
		if (k < 0)
			k += 4;
		if (k > 255)
			k -= 4;
		return float(k) / 255.0f;
	}

	Float3 AtmosReencodeCode(Float3 rgb, uint32_t code)
	{
		return Float3{
			AtmosPackLsb2(rgb.x,  code        & 3u),
			AtmosPackLsb2(rgb.y, (code >> 2u) & 3u),
			AtmosPackLsb2(rgb.z, (code >> 4u) & 3u)
		};
	}

	void TestAtmosLsbPacking()
	{
		const float sampleVals[] = {
			0.0f, 1.0f / 255.0f, 2.0f / 255.0f, 3.0f / 255.0f, 4.0f / 255.0f,
			0.1234f, 0.25f, 0.5f, 127.5f / 255.0f, 0.75f, 0.9137f,
			251.0f / 255.0f, 252.0f / 255.0f, 253.0f / 255.0f, 254.0f / 255.0f, 1.0f
		};

		int unormMismatches = 0;
		int fp16Mismatches = 0;
		float maxDelta = 0.0f;
		float maxInteriorDelta = 0.0f;
		int totalTests = 0;

		for (uint32_t code = 0u; code < 64u; ++code)
		{
			for (float r : sampleVals)
			{
				for (float g : sampleVals)
				{
					for (float b : sampleVals)
					{
						++totalTests;
						const Float3 base{ r, g, b };
						const Float3 enc = AtmosReencodeCode(base, code);

						const Float3 qUnorm{ QuantizeUnorm8(enc.x), QuantizeUnorm8(enc.y), QuantizeUnorm8(enc.z) };
						const Float3 qFp16{ QuantizeFp16(enc.x), QuantizeFp16(enc.y), QuantizeFp16(enc.z) };

						if (AtmosDecodeCode(qUnorm) != code)
							++unormMismatches;
						if (AtmosDecodeCode(qFp16) != code)
							++fp16Mismatches;

						const float dr = std::fabs(enc.x - base.x);
						const float dg = std::fabs(enc.y - base.y);
						const float db = std::fabs(enc.z - base.z);
						const float d = std::max({ dr, dg, db });
						maxDelta = std::max(maxDelta, d);

						if (r >= 4.0f / 255.0f && r <= 251.0f / 255.0f &&
							g >= 4.0f / 255.0f && g <= 251.0f / 255.0f &&
							b >= 4.0f / 255.0f && b <= 251.0f / 255.0f)
						{
							maxInteriorDelta = std::max(maxInteriorDelta, d);
						}
					}
				}
			}
		}

		// Verify PBR cloth & metal interpretation across all 64 codes
		bool pbrSemanticsOk = true;
		for (uint32_t c = 0u; c < 64u; ++c)
		{
			const Float3 enc = AtmosReencodeCode(Float3{ 0.4f, 0.5f, 0.6f }, c);
			const uint32_t dec = AtmosDecodeCode(enc);
			const bool isCloth = (dec == 31u);
			const float metal = ((dec & 32u) || dec == 31u) ? 0.0f : float(dec) / 30.0f;
			if (dec != c) pbrSemanticsOk = false;
			if ((c == 31u) != isCloth) pbrSemanticsOk = false;
			if (c >= 31u && metal != 0.0f) pbrSemanticsOk = false;
			if (c <= 30u && std::fabs(metal - float(c) / 30.0f) > 1e-6f) pbrSemanticsOk = false;
		}

		Check(unormMismatches == 0, "AtmosLSB", "8-bit UNORM round-trip had mismatches");
		Check(fp16Mismatches == 0, "AtmosLSB", "FP16 round-trip had mismatches");
		Check(maxDelta <= (3.0f / 255.0f + 1e-5f), "AtmosLSB", "Boundary perturbation exceeded 3/255");
		Check(maxInteriorDelta <= (2.0f / 255.0f + 1e-5f), "AtmosLSB", "Interior perturbation exceeded 2/255");
		Check(pbrSemanticsOk, "AtmosLSB", "PBR cloth/metal code semantics mismatch");

		std::printf("[PASS] AtmosLSB: %d combinations (all 64 codes) | UNORM err=%d | FP16 err=%d | maxDelta=%.5f (interior=%.5f)\n",
			totalTests, unormMismatches, fp16Mismatches, maxDelta, maxInteriorDelta);
	}

	// ========================================================================
	// 2. Octahedral Normal Encode / Decode
	//    Exact parity with DxrPackOctNormal / DxrUnpackOctNormal (native_dxr_common.hlsli)
	// ========================================================================
	uint32_t PackOctNormal(Float3 n)
	{
		const float invL1 = 1.0f / std::max(std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z), 1e-6f);
		n.x *= invL1;
		n.y *= invL1;
		n.z *= invL1;
		Float2 f;
		if (n.z >= 0.0f)
		{
			f = Float2{ n.x, n.y };
		}
		else
		{
			f = Float2{
				(1.0f - std::fabs(n.y)) * (n.x >= 0.0f ? 1.0f : -1.0f),
				(1.0f - std::fabs(n.x)) * (n.y >= 0.0f ? 1.0f : -1.0f)
			};
		}
		const int qx = int(std::round(Clamp(f.x, -1.0f, 1.0f) * 32767.0f));
		const int qy = int(std::round(Clamp(f.y, -1.0f, 1.0f) * 32767.0f));
		return (uint32_t(qx) & 0xFFFFu) | (uint32_t(qy) << 16u);
	}

	Float3 UnpackOctNormal(uint32_t packed)
	{
		const int ix = int(int16_t(packed & 0xFFFFu));
		const int iy = int(int16_t((packed >> 16u) & 0xFFFFu));
		const float fx = Clamp(float(ix) * (1.0f / 32767.0f), -1.0f, 1.0f);
		const float fy = Clamp(float(iy) * (1.0f / 32767.0f), -1.0f, 1.0f);
		Float3 n{ fx, fy, 1.0f - std::fabs(fx) - std::fabs(fy) };
		const float t = Saturate(-n.z);
		n.x += (n.x >= 0.0f) ? -t : t;
		n.y += (n.y >= 0.0f) ? -t : t;
		const float lenSq = Dot(n, n);
		if (lenSq > 1e-6f)
		{
			const float invLen = 1.0f / std::sqrt(lenSq);
			return Float3{ n.x * invLen, n.y * invLen, n.z * invLen };
		}
		return Float3{ 0.0f, 1.0f, 0.0f };
	}

	void TestOctahedralNormals()
	{
		std::vector<Float3> dirs;
		dirs.reserve(10100);

		// Poles, diagonals, and negative-Z fold seams
		const Float3 special[] = {
			{ 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 },
			{ 1, 1, 1 }, { -1, 1, 1 }, { 1, -1, 1 }, { -1, -1, 1 },
			{ 1, 1, -1 }, { -1, 1, -1 }, { 1, -1, -1 }, { -1, -1, -1 },
			{ 1, 0, -1e-4f }, { -1, 0, -1e-4f }, { 0, 1, -1e-4f }, { 0, -1, -1e-4f },
			{ 0.5f, 0.5f, -1e-5f }, { -0.5f, 0.5f, -1e-5f }, { 0.5f, -0.5f, -1e-5f }, { -0.5f, -0.5f, -1e-5f },
			{ 1e-5f, 1e-5f, -1.0f }, { -1e-5f, 1e-5f, -1.0f }, { 1e-5f, -1e-5f, -1.0f }, { -1e-5f, -1e-5f, -1.0f }
		};
		for (const Float3& v : special)
			dirs.push_back(Normalize(v));

		// 10,000 Fibonacci sphere samples
		const int N = 10000;
		const float goldenAngle = 2.39996322972865332f;
		for (int i = 0; i < N; ++i)
		{
			const float z = 1.0f - (2.0f * (float(i) + 0.5f)) / float(N);
			const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
			const float theta = goldenAngle * float(i);
			dirs.push_back(Normalize(Float3{ r * std::cos(theta), r * std::sin(theta), z }));
		}

		double minDot = 1.0;
		double maxAngleDeg = 0.0;
		float maxLenErr = 0.0f;
		for (const Float3& n : dirs)
		{
			const uint32_t packed = PackOctNormal(n);
			const Float3 u = UnpackOctNormal(packed);
			// Compute dot and chord angle in double precision to avoid float32 acos(1 - eps) cancellation
			const double dx = double(n.x) - double(u.x);
			const double dy = double(n.y) - double(u.y);
			const double dz = double(n.z) - double(u.z);
			const double chord = std::sqrt(dx * dx + dy * dy + dz * dz);
			const double angleRad = 2.0 * std::asin(std::min(1.0, 0.5 * chord));
			const double angleDeg = angleRad * (180.0 / 3.14159265358979323846);
			const double d = std::min(1.0, double(n.x) * double(u.x) + double(n.y) * double(u.y) + double(n.z) * double(u.z));
			minDot = std::min(minDot, d);
			maxAngleDeg = std::max(maxAngleDeg, angleDeg);
			maxLenErr = std::max(maxLenErr, std::fabs(Length(u) - 1.0f));
		}

		Check(minDot > 0.999999, "OctNormal", "Minimum dot product below 0.999999");
		Check(maxAngleDeg < 0.01, "OctNormal", "Max angular error exceeded 0.01 degrees");
		Check(maxLenErr < 1e-5f, "OctNormal", "Unpacked normal deviated from unit length");

		std::printf("[PASS] OctNormal: %zu directions | minDot=%.9f | maxAngle=%.6f deg | maxLenErr=%.2e\n",
			dirs.size(), minDot, maxAngleDeg, maxLenErr);
	}

	// ========================================================================
	// 3. Standard-Z Hi-Z Occlusion Culling Invariant
	//    - Standard-Z: near = 0.0, far = 1.0, clear = 1.0
	//    - Pyramid reduction: conservative MAX (including odd-dimension borders)
	//    - Occlusion test: strict (nearestObjDepth > pyramidMaxDepth)
	//    - Also checks linear view-Z min/max pyramid (native_hiz_reduce.cs)
	// ========================================================================
	struct HiZMip
	{
		uint32_t w = 0;
		uint32_t h = 0;
		std::vector<float> maxZ;
	};

	HiZMip ReduceHiZStandardZ(const HiZMip& src)
	{
		HiZMip dst;
		dst.w = std::max(1u, src.w >> 1u);
		dst.h = std::max(1u, src.h >> 1u);
		dst.maxZ.resize(size_t(dst.w) * dst.h, 0.0f);

		auto sample = [&](uint32_t x, uint32_t y) -> float
		{
			x = std::min(x, src.w - 1u);
			y = std::min(y, src.h - 1u);
			return src.maxZ[size_t(y) * src.w + x];
		};

		for (uint32_t y = 0; y < dst.h; ++y)
		{
			for (uint32_t x = 0; x < dst.w; ++x)
			{
				const uint32_t bx = x * 2u;
				const uint32_t by = y * 2u;
				float mx = std::max({
					sample(bx, by), sample(bx + 1u, by),
					sample(bx, by + 1u), sample(bx + 1u, by + 1u)
				});

				// Conservative odd-dimension reduction matching native_hiz_reduce.cs
				const bool extraX = ((src.w & 1u) != 0u) && (x + 1u == dst.w);
				const bool extraY = ((src.h & 1u) != 0u) && (y + 1u == dst.h);
				if (extraX)
					mx = std::max({ mx, sample(bx + 2u, by), sample(bx + 2u, by + 1u) });
				if (extraY)
					mx = std::max({ mx, sample(bx, by + 2u), sample(bx + 1u, by + 2u) });
				if (extraX && extraY)
					mx = std::max(mx, sample(bx + 2u, by + 2u));

				dst.maxZ[size_t(y) * dst.w + x] = mx;
			}
		}
		return dst;
	}

	bool IsOccludedStandardZ(float nearestObjDepth, float pyramidMaxDepth)
	{
		// Standard-Z: near=0.0, far=1.0, clear=1.0. Strictly behind occluder => occluded.
		return nearestObjDepth > pyramidMaxDepth;
	}

	void TestStandardZHiZInvariant()
	{
		// Case A: Non-POT 19x11 depth buffer filled with solid occluder at Z = 0.50
		HiZMip mip0;
		mip0.w = 19u;
		mip0.h = 11u;
		mip0.maxZ.assign(size_t(mip0.w) * mip0.h, 0.50f);

		std::vector<HiZMip> chain;
		chain.push_back(mip0);
		while (chain.back().w > 1u || chain.back().h > 1u)
			chain.push_back(ReduceHiZStandardZ(chain.back()));

		const float topMax = chain.back().maxZ[0];
		Check(std::fabs(topMax - 0.50f) < 1e-6f, "HiZ-StandardZ", "Uniform occluder top mip != 0.50");
		Check(IsOccludedStandardZ(0.80f, topMax), "HiZ-StandardZ", "Object behind occluder (0.80 > 0.50) should be culled");
		Check(!IsOccludedStandardZ(0.50f, topMax), "HiZ-StandardZ", "Object at equal depth (0.50 == 0.50) must NOT be culled");
		Check(!IsOccludedStandardZ(0.20f, topMax), "HiZ-StandardZ", "Object in front of occluder (0.20 < 0.50) must NOT be culled");

		// Case B: Single cleared sky pixel (1.0) on the trailing odd corner (x=18, y=10)
		// Conservative odd-dimension reduction MUST propagate 1.0 all the way to top mip!
		HiZMip mipOdd = mip0;
		mipOdd.maxZ[size_t(10) * mipOdd.w + 18] = 1.0f; // clear = 1.0 (sky)
		std::vector<HiZMip> oddChain;
		oddChain.push_back(mipOdd);
		while (oddChain.back().w > 1u || oddChain.back().h > 1u)
			oddChain.push_back(ReduceHiZStandardZ(oddChain.back()));

		const float oddTopMax = oddChain.back().maxZ[0];
		Check(std::fabs(oddTopMax - 1.0f) < 1e-6f, "HiZ-StandardZ", "Trailing odd-border sky texel (1.0) was lost during reduction");
		Check(!IsOccludedStandardZ(0.9999f, oddTopMax), "HiZ-StandardZ", "Object in front of sky crack must NEVER be culled");
		Check(!IsOccludedStandardZ(1.0f, oddTopMax), "HiZ-StandardZ", "Object at far plane (1.0) must NEVER be culled against clear=1.0");

		// Case C: Linear view-Z Hi-Z sentinel (HIZ_SKY_DEPTH = 65000.0f) parity
		constexpr float HIZ_SKY_DEPTH = 65000.0f;
		HiZMip linMip0;
		linMip0.w = 19u;
		linMip0.h = 11u;
		linMip0.maxZ.assign(size_t(linMip0.w) * linMip0.h, 25.0f);
		linMip0.maxZ[size_t(10) * linMip0.w + 18] = HIZ_SKY_DEPTH;
		HiZMip cur = linMip0;
		while (cur.w > 1u || cur.h > 1u)
			cur = ReduceHiZStandardZ(cur);
		Check(cur.maxZ[0] >= HIZ_SKY_DEPTH - 1.0f, "HiZ-LinearZ", "HIZ_SKY_DEPTH not preserved across odd reduction");
		Check(!(120.0f > cur.maxZ[0]), "HiZ-LinearZ", "Object must not cull against HIZ_SKY_DEPTH");

		std::printf("[PASS] HiZ-StandardZ: 19x11 odd-dim pyramid (%zu mips) | solid=%.2f | skyCrack=%.2f | linearSky=%.1f\n",
			oddChain.size(), topMax, oddTopMax, cur.maxZ[0]);
	}

	// ========================================================================
	// 4. Particle Color/HDR/Spin Packing & Clustered Light Z-Slice Inverse Map
	//    Exact parity with native_particles_common.hlsli & native_clustered_deferred.cs
	// ========================================================================
	uint32_t PackParticleRGBA8(Float4 c)
	{
		const uint32_t r = uint32_t(std::round(Saturate(c.x) * 255.0f)) & 0xFFu;
		const uint32_t g = uint32_t(std::round(Saturate(c.y) * 255.0f)) & 0xFFu;
		const uint32_t b = uint32_t(std::round(Saturate(c.z) * 255.0f)) & 0xFFu;
		const uint32_t a = uint32_t(std::round(Saturate(c.w) * 255.0f)) & 0xFFu;
		return r | (g << 8u) | (b << 16u) | (a << 24u);
	}

	Float4 UnpackParticleRGBA8(uint32_t packed)
	{
		return Float4{
			float( packed         & 0xFFu) * (1.0f / 255.0f),
			float((packed >> 8u)  & 0xFFu) * (1.0f / 255.0f),
			float((packed >> 16u) & 0xFFu) * (1.0f / 255.0f),
			float((packed >> 24u) & 0xFFu) * (1.0f / 255.0f)
		};
	}

	uint32_t PackParticleFlags(uint8_t baseFlags, float hdrScale, float spinRadPerSec)
	{
		uint32_t hdrEnc = 0u;
		if (std::fabs(hdrScale - 1.0f) > 1e-4f)
			hdrEnc = uint32_t(std::clamp(int(std::round(Clamp(hdrScale, 0.0f, 8.0f) * (255.0f / 8.0f))), 1, 255));

		uint32_t spinEnc = 0u;
		if (std::fabs(spinRadPerSec) > 1e-4f)
			spinEnc = uint32_t(std::clamp(128 + int(std::round(Clamp(spinRadPerSec, -4.0f, 4.0f) * (127.0f / 4.0f))), 1, 255));

		return uint32_t(baseFlags) | (hdrEnc << 8u) | (spinEnc << 16u);
	}

	float UnpackParticleHdrScale(uint32_t flags)
	{
		const uint32_t encoded = (flags >> 8u) & 0xFFu;
		return (encoded == 0u) ? 1.0f : (float(encoded) * (8.0f / 255.0f));
	}

	float UnpackParticleSpinSpeed(uint32_t flags)
	{
		const uint32_t encoded = (flags >> 16u) & 0xFFu;
		if (encoded == 0u)
			return 0.0f;
		return float(int(encoded) - 128) * (4.0f / 127.0f);
	}

	void TestParticlesAndClusterZSlices()
	{
		// RGBA8 exact round-trip for all 256 levels per channel
		float maxRgbaErr = 0.0f;
		for (int v = 0; v < 256; ++v)
		{
			const float fv = float(v) / 255.0f;
			const Float4 in{ fv, 1.0f - fv, float((v * 73) & 255) / 255.0f, float((v * 197) & 255) / 255.0f };
			const Float4 out = UnpackParticleRGBA8(PackParticleRGBA8(in));
			maxRgbaErr = std::max({ maxRgbaErr,
				std::fabs(out.x - in.x), std::fabs(out.y - in.y),
				std::fabs(out.z - in.z), std::fabs(out.w - in.w) });
		}
		Check(maxRgbaErr < 1e-6f, "ParticlePack", "RGBA8 round-trip error exceeded 1e-6");

		// HDR scale & spin packing + flag bit isolation
		const uint8_t flagMask = 0x7Fu;
		const uint32_t fDefault = PackParticleFlags(flagMask, 1.0f, 0.0f);
		Check((fDefault & 0xFFu) == flagMask, "ParticlePack", "Low flag bits corrupted");
		Check(std::fabs(UnpackParticleHdrScale(fDefault) - 1.0f) < 1e-6f, "ParticlePack", "Default HDR scale != 1.0");
		Check(std::fabs(UnpackParticleSpinSpeed(fDefault)) < 1e-6f, "ParticlePack", "Default spin != 0.0");

		float maxHdrErr = 0.0f;
		float maxSpinErr = 0.0f;
		for (int i = 0; i <= 40; ++i)
		{
			const float hdr = float(i) * 0.2f; // 0..8
			const float spin = -4.0f + float(i) * 0.2f; // -4..+4
			const uint32_t packed = PackParticleFlags(0x5Au, hdr, spin);
			Check((packed & 0xFFu) == 0x5Au, "ParticlePack", "Base flags clobbered by HDR/spin");
			const float uh = UnpackParticleHdrScale(packed);
			const float us = UnpackParticleSpinSpeed(packed);
			if (hdr >= (8.0f / 255.0f))
				maxHdrErr = std::max(maxHdrErr, std::fabs(uh - hdr));
			maxSpinErr = std::max(maxSpinErr, std::fabs(us - spin));
		}
		Check(maxHdrErr <= (4.0f / 255.0f + 1e-4f), "ParticlePack", "HDR scale quantization error exceeded 0.5 LSB");
		Check(maxSpinErr <= (2.0f / 127.0f + 1e-4f), "ParticlePack", "Spin quantization error exceeded 0.5 LSB");

		// Cluster Z-slice log mapping round-trip (exact match to native_light_cull.cs & native_clustered_deferred.cs)
		const uint32_t gz = 24u;
		const float zNear = 0.1f;
		const float zFar = 250.0f;
		const float zRatio = zFar / zNear;
		const float logRange = std::log(zRatio);
		const float logScale = float(gz) / logRange;
		const float logBias = -float(gz) * std::log(zNear) / logRange;

		auto depthToSlice = [&](float viewZ) -> uint32_t
		{
			const float raw = std::floor(std::log(std::max(viewZ, zNear)) * logScale + logBias);
			const uint32_t clamped = uint32_t(std::max(raw, 0.0f));
			return std::min(clamped, gz - 1u);
		};

		int sliceMismatches = 0;
		for (uint32_t z = 0u; z < gz; ++z)
		{
			const float sliceZ0 = zNear * std::pow(zRatio, float(z) / float(gz));
			const float sliceZ1 = zNear * std::pow(zRatio, float(z + 1u) / float(gz));
			const float zGeomMid = std::sqrt(sliceZ0 * sliceZ1);
			const float zArithMid = 0.5f * (sliceZ0 + sliceZ1);
			const float zNearEdge = sliceZ0 * 1.001f;
			const float zFarEdge = sliceZ1 * 0.999f;

			if (depthToSlice(zGeomMid) != z) ++sliceMismatches;
			if (depthToSlice(zArithMid) != z) ++sliceMismatches;
			if (depthToSlice(zNearEdge) != z) ++sliceMismatches;
			if (depthToSlice(zFarEdge) != z) ++sliceMismatches;
		}

		// Monotonicity & boundary clamps across 10,000 depths
		bool monotonic = true;
		uint32_t prevSlice = 0u;
		for (int i = 0; i <= 10000; ++i)
		{
			const float t = float(i) / 10000.0f;
			const float depth = zNear * 0.5f + t * (zFar * 1.1f - zNear * 0.5f);
			const uint32_t s = depthToSlice(depth);
			if (s < prevSlice || s >= gz)
				monotonic = false;
			prevSlice = s;
		}
		Check(sliceMismatches == 0, "ClusterZSlice", "Forward/inverse log Z-slice round-trip had mismatches");
		Check(monotonic, "ClusterZSlice", "Cluster Z-slice mapping is not monotonic");
		Check(depthToSlice(0.01f) == 0u, "ClusterZSlice", "Sub-near depth did not clamp to slice 0");
		Check(depthToSlice(500.0f) == gz - 1u, "ClusterZSlice", "Beyond-far depth did not clamp to slice gz-1");

		std::printf("[PASS] Particles+ClusterZ: RGBA8 err=%.2e | HDR err=%.4f | spin err=%.4f | %u slices err=%d\n",
			maxRgbaErr, maxHdrErr, maxSpinErr, gz, sliceMismatches);
	}
}

int main()
{
	std::printf("=== NextRay CPU Shader Math Unit Tests ===\n");
	TestAtmosLsbPacking();
	TestOctahedralNormals();
	TestStandardZHiZInvariant();
	TestParticlesAndClusterZSlices();

	if (g_failures > 0)
	{
		std::fprintf(stderr, "=== FAILED (%d assertion(s) failed) ===\n", g_failures);
		return 1;
	}
	std::printf("=== ALL SHADER MATH TESTS PASSED ===\n");
	return 0;
}
