#pragma once

// ============================================================================
// Shared Procedural Low-Poly Shell Casing Mesh (DX11 R4 & DX12 R5 Parity)
// ============================================================================
// Local Y axis = casing length in [-0.5, +0.5], unit nominal radius = 1.0.
// vCoord in [0.0, 1.0]: 0.0 = rimmed brass base, 0.30 = shotgun brass head top,
// 0.70 = rifle shoulder, 1.0 = open neck mouth.
// Geometry: 6-sided radial profile (25 vertices, 42 triangles -> 126 indices).
// Rendered via vertex-pulling (StructuredBuffer<SShellMeshVertex> + static IB)
// so BOTH DX12 Bindless RootSig B and DX11 SM 5.0 need zero input layout.

#include <cmath>
#include <cstdint>

namespace NativeShellsMesh
{
	struct alignas(16) SShellMeshVertex
	{
		float px, py, pz, vCoord;
		float nx, ny, nz, pad;
	};
	static_assert(sizeof(SShellMeshVertex) == 32, "SShellMeshVertex must be 32 bytes");

	static constexpr uint32_t kRadialSegments = 6u;
	static constexpr uint32_t kProfileRings   = 4u; // 0: rim base, 1: lower body, 2: shoulder, 3: mouth
	static constexpr uint32_t kVertexCount    = 1u + kProfileRings * kRadialSegments; // 25 verts
	static constexpr uint32_t kTriangleCount  = kRadialSegments + (kProfileRings - 1u) * kRadialSegments * 2u; // 6 + 36 = 42 tris
	static constexpr uint32_t kIndexCount     = kTriangleCount * 3u; // 126 indices

	inline void BuildProceduralCasingMesh(
		SShellMeshVertex outVerts[kVertexCount],
		uint16_t outIndices[kIndexCount])
	{
		// Base center vertex (index 0) closes the brass primer end
		outVerts[0] = { 0.0f, -0.50f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f };

		// Profile rings along local Y: { y, radius, vCoord, normalY }
		struct SRingSpec
		{
			float y;
			float r;
			float v;
			float ny;
		};
		static constexpr SRingSpec kRings[kProfileRings] = {
			{ -0.50f, 1.08f, 0.00f, -0.25f }, // Extractor rim
			{ -0.20f, 1.00f, 0.30f,  0.00f }, // Lower body / shotgun brass base top
			{  0.20f, 1.00f, 0.70f,  0.12f }, // Upper body / shoulder start
			{  0.50f, 0.72f, 1.00f,  0.32f }, // Tapered neck / mouth (straightened in VS for pistol & shotgun)
		};

		constexpr float kTwoPi = 6.28318530717958647692f;
		for (uint32_t ring = 0; ring < kProfileRings; ++ring)
		{
			const SRingSpec& spec = kRings[ring];
			const float ny = spec.ny;
			const float nRad = std::sqrt(1.0f - ny * ny);
			for (uint32_t s = 0; s < kRadialSegments; ++s)
			{
				const float ang = kTwoPi * (float(s) / float(kRadialSegments));
				const float ca = std::cos(ang);
				const float sa = std::sin(ang);

				const uint32_t vi = 1u + ring * kRadialSegments + s;
				outVerts[vi] = {
					ca * spec.r, spec.y, sa * spec.r, spec.v,
					ca * nRad,   ny,     sa * nRad,   0.0f
				};
			}
		}

		uint32_t idx = 0;

		// Base cap (outward normal = -Y; CW/CCW handedness in X-Ray left-handed coords:
		// looking from -Y toward +Y, (0, next, curr) gives outward normal -Y)
		for (uint32_t s = 0; s < kRadialSegments; ++s)
		{
			const uint16_t curr = static_cast<uint16_t>(1u + s);
			const uint16_t next = static_cast<uint16_t>(1u + ((s + 1u) % kRadialSegments));
			outIndices[idx++] = 0u;
			outIndices[idx++] = curr;
			outIndices[idx++] = next;
		}

		// Side quads connecting ring r -> r+1
		for (uint32_t r = 0; r < kProfileRings - 1u; ++r)
		{
			const uint16_t base0 = static_cast<uint16_t>(1u + r * kRadialSegments);
			const uint16_t base1 = static_cast<uint16_t>(1u + (r + 1u) * kRadialSegments);
			for (uint32_t s = 0; s < kRadialSegments; ++s)
			{
				const uint16_t sNext = static_cast<uint16_t>((s + 1u) % kRadialSegments);
				const uint16_t v00 = base0 + static_cast<uint16_t>(s);
				const uint16_t v01 = base0 + sNext;
				const uint16_t v10 = base1 + static_cast<uint16_t>(s);
				const uint16_t v11 = base1 + sNext;

				// Two triangles per quad
				outIndices[idx++] = v00;
				outIndices[idx++] = v10;
				outIndices[idx++] = v11;

				outIndices[idx++] = v00;
				outIndices[idx++] = v11;
				outIndices[idx++] = v01;
			}
		}
	}
}
