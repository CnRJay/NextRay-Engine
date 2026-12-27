#include "pch_script.h"
#include "mesh_fracture.h"

#include "PHCollisionDamageReceiver.h"
#include "PhysicObject.h"
#include "hit.h"
#include "PHDestroyable.h"
#include "hit_immunity.h"
#include "damage_manager.h"
#include "DestroyablePhysicsObject.h"
#include "../xrEngine/fmesh.h"
#include "../xrEngine/bone.h"
#include "../xrEngine/gamemtllib.h"
#include "../Include/xrRender/Kinematics.h"
#include "../xrPhysics/PhysicsShell.h"
#include "../xrPhysics/IPHWorld.h"
#include "../xrPhysics/PHCollideValidator.h"
#include "../xrPhysics/phvalide.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cctype>
#include <unordered_map>
#include <vector>

// Strictly opt-in OFF by default: 0.00 ms CPU/GPU cost, 0 VRAM, 100% vanilla destructibles.
BOOL g_mesh_fracture = FALSE;

namespace
{
	constexpr u32 kMaxInputTris        = 4096u;
	constexpr u32 kMaxShardTris        = 2048u;
	constexpr u32 kMaxOgfRecurseDepth  = 8u;
	constexpr float kFadeDurationSec   = 1.5f;

	struct SMatPreset
	{
		u8    extR, extG, extB;
		u8    capR, capG, capB;
		float metallic;
		float roughness;
		const char* gameMtl;
	};

	u32 PackColor(u8 r, u8 g, u8 b, float roughness, bool isCap)
	{
		const u32 r7 = static_cast<u32>(clampr(static_cast<int>(roughness * 127.0f + 0.5f), 0, 127));
		const u32 a  = r7 | (isCap ? 0x80u : 0x00u);
		return u32(r) | (u32(g) << 8u) | (u32(b) << 16u) | (a << 24u);
	}

	bool ContainsLower(const std::string& hay, const char* needle)
	{
		return hay.find(needle) != std::string::npos;
	}

	SMatPreset ClassifyMaterial(const std::string& texAndVisLower)
	{
		if (ContainsLower(texAndVisLower, "glass") ||
			ContainsLower(texAndVisLower, "bottle") ||
			ContainsLower(texAndVisLower, "steklo") ||
			ContainsLower(texAndVisLower, "lamp") ||
			ContainsLower(texAndVisLower, "bulb"))
		{
			return { 96, 118, 102, 140, 164, 148, 0.10f, 0.20f, "materials\\glass" };
		}
		if (ContainsLower(texAndVisLower, "metall") ||
			ContainsLower(texAndVisLower, "metal") ||
			ContainsLower(texAndVisLower, "iron") ||
			ContainsLower(texAndVisLower, "steel") ||
			ContainsLower(texAndVisLower, "ammo") ||
			ContainsLower(texAndVisLower, "fuel") ||
			ContainsLower(texAndVisLower, "canister") ||
			ContainsLower(texAndVisLower, "zhelez") ||
			ContainsLower(texAndVisLower, "tin"))
		{
			return { 76, 84, 70, 152, 156, 162, 0.78f, 0.42f, "materials\\metal" };
		}
		if (ContainsLower(texAndVisLower, "paper") ||
			ContainsLower(texAndVisLower, "carton") ||
			ContainsLower(texAndVisLower, "karton") ||
			ContainsLower(texAndVisLower, "cardboard"))
		{
			return { 126, 106, 80, 150, 128, 98, 0.00f, 0.92f, "materials\\wood" };
		}
		if (ContainsLower(texAndVisLower, "pot") ||
			ContainsLower(texAndVisLower, "clay") ||
			ContainsLower(texAndVisLower, "ceramic") ||
			ContainsLower(texAndVisLower, "brick") ||
			ContainsLower(texAndVisLower, "beton") ||
			ContainsLower(texAndVisLower, "concrete") ||
			ContainsLower(texAndVisLower, "stone") ||
			ContainsLower(texAndVisLower, "plaster"))
		{
			return { 120, 108, 96, 146, 134, 120, 0.02f, 0.86f, "materials\\concrete" };
		}
		if (ContainsLower(texAndVisLower, "wood") ||
			ContainsLower(texAndVisLower, "crate") ||
			ContainsLower(texAndVisLower, "plank") ||
			ContainsLower(texAndVisLower, "board") ||
			ContainsLower(texAndVisLower, "derev") ||
			ContainsLower(texAndVisLower, "dosk") ||
			ContainsLower(texAndVisLower, "yashik") ||
			ContainsLower(texAndVisLower, "box"))
		{
			return { 124, 94, 62, 166, 130, 86, 0.02f, 0.78f, "materials\\wood" };
		}
		return { 112, 96, 74, 146, 126, 98, 0.05f, 0.76f, "materials\\wood" };
	}

	std::string ToLowerStr(LPCSTR s)
	{
		std::string out;
		if (!s)
			return out;
		out.reserve(strlen(s));
		for (; *s; ++s)
			out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*s))));
		return out;
	}

	// ========================================================================
	// Intermediate Mesh Representation (welded topology + per-corner shading)
	// ========================================================================
	struct SRawTri
	{
		Fvector p[3];
		Fvector n[3];
		u32     packedCol;
	};

	struct SManifoldTri
	{
		u32     w[3];      // welded vertex indices into SManifoldMesh::verts
		Fvector n[3];      // per-corner shading normal (preserves sharp crate edges!)
		u32     packedCol; // per-face packed RGBA8 + cap bit
	};

	struct SManifoldMesh
	{
		std::vector<Fvector>      verts; // welded unique 3D positions (model-local)
		std::vector<SManifoldTri> tris;
		Fbox                      bbox{};
		float                     diag = 0.0f;
		float                     volume = 0.0f;
		Fvector                   centroid{ 0.0f, 0.0f, 0.0f };
	};

	bool IsFiniteVec(const Fvector& v)
	{
		return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
	}

	void SafeNormalize(Fvector& n, const Fvector& fallback)
	{
		const float lenSq = n.square_magnitude();
		if (std::isfinite(lenSq) && lenSq > 1e-12f)
			n.mul(1.0f / std::sqrt(lenSq));
		else
			n = fallback;
	}

	// Orthonormalize 3x3 rotation part of an Fmatrix for ODE rigid-body activation.
	// Falls back to Fidentity rotation if axes are degenerate, non-finite, or reflected (det <= 1e-6).
	void OrthonormalizeRotation(Fmatrix& m)
	{
		Fvector i = m.i;
		Fvector j = m.j;
		Fvector k = m.k;
		if (!IsFiniteVec(i) || !IsFiniteVec(j) || !IsFiniteVec(k))
		{
			m.i.set(1.f, 0.f, 0.f); m._14 = 0.f;
			m.j.set(0.f, 1.f, 0.f); m._24 = 0.f;
			m.k.set(0.f, 0.f, 1.f); m._34 = 0.f;
			m._44 = 1.f;
			return;
		}
		Fvector jCrossK;
		jCrossK.crossproduct(j, k);
		const float det = i.dotproduct(jCrossK);
		const float iLenSq = i.square_magnitude();
		if (!std::isfinite(det) || det <= 1e-6f || iLenSq <= 1e-10f)
		{
			m.i.set(1.f, 0.f, 0.f); m._14 = 0.f;
			m.j.set(0.f, 1.f, 0.f); m._24 = 0.f;
			m.k.set(0.f, 0.f, 1.f); m._34 = 0.f;
			m._44 = 1.f;
			return;
		}
		i.mul(1.0f / std::sqrt(iLenSq));
		j.mad(i, -j.dotproduct(i));
		const float jLenSq = j.square_magnitude();
		if (!std::isfinite(jLenSq) || jLenSq <= 1e-10f)
		{
			m.i.set(1.f, 0.f, 0.f); m._14 = 0.f;
			m.j.set(0.f, 1.f, 0.f); m._24 = 0.f;
			m.k.set(0.f, 0.f, 1.f); m._34 = 0.f;
			m._44 = 1.f;
			return;
		}
		j.mul(1.0f / std::sqrt(jLenSq));
		k.crossproduct(i, j);
		const float kLenSq = k.square_magnitude();
		if (!std::isfinite(kLenSq) || kLenSq <= 1e-10f)
		{
			m.i.set(1.f, 0.f, 0.f); m._14 = 0.f;
			m.j.set(0.f, 1.f, 0.f); m._24 = 0.f;
			m.k.set(0.f, 0.f, 1.f); m._34 = 0.f;
			m._44 = 1.f;
			return;
		}
		k.mul(1.0f / std::sqrt(kLenSq));
		m.i = i; m._14 = 0.f;
		m.j = j; m._24 = 0.f;
		m.k = k; m._34 = 0.f;
		m._44 = 1.f;
	}

	// ========================================================================
	// On-Demand OGF Parser (0 RAM/VRAM overhead when fracture is OFF/unbroken)
	// ========================================================================
	void SkinVertex1W(const vertBoned1W& v, IKinematics* K, Fvector& outP, Fvector& outN, bool& outVisible)
	{
		outVisible = true;
		if (K && v.matrix < K->LL_BoneCount())
		{
			const u16 bid = static_cast<u16>(v.matrix);
			if (!K->LL_GetBoneVisible(bid))
			{
				outVisible = false;
				return;
			}
			const Fmatrix& m = K->LL_GetBoneInstance(bid).mRenderTransform;
			m.transform_tiny(outP, v.P);
			m.transform_dir(outN, v.N);
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
		else
		{
			outP = v.P;
			outN = v.N;
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
	}

	void SkinVertex2W(const vertBoned2W& v, IKinematics* K, Fvector& outP, Fvector& outN, bool& outVisible)
	{
		outVisible = true;
		if (K && v.matrix0 < K->LL_BoneCount() && v.matrix1 < K->LL_BoneCount())
		{
			if (!K->LL_GetBoneVisible(v.matrix0) && !K->LL_GetBoneVisible(v.matrix1))
			{
				outVisible = false;
				return;
			}
			const Fmatrix& m0 = K->LL_GetBoneInstance(v.matrix0).mRenderTransform;
			const Fmatrix& m1 = K->LL_GetBoneInstance(v.matrix1).mRenderTransform;
			Fvector p0, p1, n0, n1;
			m0.transform_tiny(p0, v.P);
			m1.transform_tiny(p1, v.P);
			m0.transform_dir(n0, v.N);
			m1.transform_dir(n1, v.N);
			outP.lerp(p0, p1, v.w);
			outN.lerp(n0, n1, v.w);
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
		else
		{
			outP = v.P;
			outN = v.N;
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
	}

	void SkinVertex3W(const vertBoned3W& v, IKinematics* K, Fvector& outP, Fvector& outN, bool& outVisible)
	{
		outVisible = true;
		if (K && v.m[0] < K->LL_BoneCount() && v.m[1] < K->LL_BoneCount() && v.m[2] < K->LL_BoneCount())
		{
			const float w0 = v.w[0];
			const float w1 = v.w[1];
			const float w2 = 1.0f - w0 - w1;
			const bool anyVis =
				(w0 > 1e-4f && K->LL_GetBoneVisible(v.m[0])) ||
				(w1 > 1e-4f && K->LL_GetBoneVisible(v.m[1])) ||
				(w2 > 1e-4f && K->LL_GetBoneVisible(v.m[2]));
			if (!anyVis)
			{
				outVisible = false;
				return;
			}
			Fvector p0, p1, p2, n0, n1, n2;
			const Fmatrix& m0 = K->LL_GetBoneInstance(v.m[0]).mRenderTransform;
			const Fmatrix& m1 = K->LL_GetBoneInstance(v.m[1]).mRenderTransform;
			const Fmatrix& m2 = K->LL_GetBoneInstance(v.m[2]).mRenderTransform;
			m0.transform_tiny(p0, v.P); m0.transform_dir(n0, v.N);
			m1.transform_tiny(p1, v.P); m1.transform_dir(n1, v.N);
			m2.transform_tiny(p2, v.P); m2.transform_dir(n2, v.N);
			outP.set(p0.x * w0 + p1.x * w1 + p2.x * w2,
			         p0.y * w0 + p1.y * w1 + p2.y * w2,
			         p0.z * w0 + p1.z * w1 + p2.z * w2);
			outN.set(n0.x * w0 + n1.x * w1 + n2.x * w2,
			         n0.y * w0 + n1.y * w1 + n2.y * w2,
			         n0.z * w0 + n1.z * w1 + n2.z * w2);
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
		else
		{
			outP = v.P;
			outN = v.N;
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
	}

	void SkinVertex4W(const vertBoned4W& v, IKinematics* K, Fvector& outP, Fvector& outN, bool& outVisible)
	{
		outVisible = true;
		if (K &&
			v.m[0] < K->LL_BoneCount() && v.m[1] < K->LL_BoneCount() &&
			v.m[2] < K->LL_BoneCount() && v.m[3] < K->LL_BoneCount())
		{
			const float w0 = v.w[0];
			const float w1 = v.w[1];
			const float w2 = v.w[2];
			const float w3 = 1.0f - w0 - w1 - w2;
			const bool anyVis =
				(w0 > 1e-4f && K->LL_GetBoneVisible(v.m[0])) ||
				(w1 > 1e-4f && K->LL_GetBoneVisible(v.m[1])) ||
				(w2 > 1e-4f && K->LL_GetBoneVisible(v.m[2])) ||
				(w3 > 1e-4f && K->LL_GetBoneVisible(v.m[3]));
			if (!anyVis)
			{
				outVisible = false;
				return;
			}
			Fvector p0, p1, p2, p3, n0, n1, n2, n3;
			const Fmatrix& m0 = K->LL_GetBoneInstance(v.m[0]).mRenderTransform;
			const Fmatrix& m1 = K->LL_GetBoneInstance(v.m[1]).mRenderTransform;
			const Fmatrix& m2 = K->LL_GetBoneInstance(v.m[2]).mRenderTransform;
			const Fmatrix& m3 = K->LL_GetBoneInstance(v.m[3]).mRenderTransform;
			m0.transform_tiny(p0, v.P); m0.transform_dir(n0, v.N);
			m1.transform_tiny(p1, v.P); m1.transform_dir(n1, v.N);
			m2.transform_tiny(p2, v.P); m2.transform_dir(n2, v.N);
			m3.transform_tiny(p3, v.P); m3.transform_dir(n3, v.N);
			outP.set(p0.x * w0 + p1.x * w1 + p2.x * w2 + p3.x * w3,
			         p0.y * w0 + p1.y * w1 + p2.y * w2 + p3.y * w3,
			         p0.z * w0 + p1.z * w1 + p2.z * w2 + p3.z * w3);
			outN.set(n0.x * w0 + n1.x * w1 + n2.x * w2 + n3.x * w3,
			         n0.y * w0 + n1.y * w1 + n2.y * w2 + n3.y * w3,
			         n0.z * w0 + n1.z * w1 + n2.z * w2 + n3.z * w3);
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
		else
		{
			outP = v.P;
			outN = v.N;
			SafeNormalize(outN, Fvector().set(0.f, 1.f, 0.f));
		}
	}

	bool ComputeStandardFvfLayout(u32 fvf, u32& outStride, u32& outNormalOfs, bool& outHasNormal)
	{
		// Minimal D3DFVF bit constants (avoid D3D9 header dependency in xrGame)
		constexpr u32 kFvfPositionMask = 0x0000400Eu;
		constexpr u32 kFvfXyz          = 0x00000002u;
		constexpr u32 kFvfNormal       = 0x00000010u;
		constexpr u32 kFvfPsize        = 0x00000020u;
		constexpr u32 kFvfDiffuse      = 0x00000040u;
		constexpr u32 kFvfSpecular     = 0x00000080u;
		constexpr u32 kFvfTexCountMask = 0x00000F00u;
		constexpr u32 kFvfTexCountSh   = 8u;

		if ((fvf & kFvfPositionMask) != kFvfXyz)
			return false;

		u32 ofs = 12u; // XYZ float3
		outHasNormal = (fvf & kFvfNormal) != 0u;
		outNormalOfs = outHasNormal ? ofs : 0u;
		if (outHasNormal)
			ofs += 12u;
		if (fvf & kFvfPsize)
			ofs += 4u;
		if (fvf & kFvfDiffuse)
			ofs += 4u;
		if (fvf & kFvfSpecular)
			ofs += 4u;

		const u32 texCount = (fvf & kFvfTexCountMask) >> kFvfTexCountSh;
		if (texCount > 8u)
			return false;

		for (u32 t = 0; t < texCount; ++t)
		{
			const u32 szBits = (fvf >> (16u + t * 2u)) & 0x3u;
			// D3DFVF_TEXCOORDSIZE2=0 (8B), SIZE3=1 (12B), SIZE4=2 (16B), SIZE1=3 (4B)
			switch (szBits)
			{
			case 0u: ofs += 8u;  break;
			case 1u: ofs += 12u; break;
			case 2u: ofs += 16u; break;
			case 3u: ofs += 4u;  break;
			}
		}

		outStride = ofs;
		return (outStride >= 12u && outStride <= 256u);
	}

	bool ExtractOgfChunkRecursive(
		IReader* data,
		IKinematics* K,
		const std::string& visualLower,
		std::vector<SRawTri>& outTris,
		std::string& outTextureHints,
		u32 depth)
	{
		if (!data || depth > kMaxOgfRecurseDepth)
			return false;

		const u32 hdrSize = data->find_chunk(OGF_HEADER);
		if (hdrSize < sizeof(ogf_header))
			return false;

		ogf_header H{};
		data->r(&H, sizeof(H));
		if (H.format_version != xrOGF_FormatVersion)
			return false;

		// Container visuals (skeletons / hierarchies) hold child submeshes in OGF_CHILDREN
		if (H.type == MT_SKELETON_RIGID || H.type == MT_SKELETON_ANIM || H.type == MT_HIERRARHY)
		{
			if (data->find_chunk(OGF_CHILDREN_L))
				return false; // Level-linked visual, not standalone

			IReader* children = data->open_chunk(OGF_CHILDREN);
			if (!children)
				return false;

			bool ok = true;
			IReader* child = children->open_chunk(0);
			for (u32 idx = 1; child; ++idx)
			{
				if (!ExtractOgfChunkRecursive(child, K, visualLower, outTris, outTextureHints, depth + 1u))
				{
					child->close();
					ok = false;
					break;
				}
				child->close();
				child = children->open_chunk(idx);
			}
			children->close();
			return ok;
		}

		if (H.type != MT_SKELETON_GEOMDEF_ST &&
			H.type != MT_SKELETON_GEOMDEF_PM &&
			H.type != MT_NORMAL &&
			H.type != MT_PROGRESSIVE)
		{
			return false;
		}

		// Reject level-container meshes (only standalone prop OGFs carry inline OGF_VERTICES + OGF_INDICES)
		if (data->find_chunk(OGF_GCONTAINER) || data->find_chunk(OGF_VCONTAINER) || data->find_chunk(OGF_ICONTAINER))
			return false;

		std::string texNameLower;
		if (data->find_chunk(OGF_TEXTURE))
		{
			string256 fnT{};
			data->r_stringZ(fnT, sizeof(fnT));
			texNameLower = ToLowerStr(fnT);
			if (!texNameLower.empty())
			{
				if (!outTextureHints.empty())
					outTextureHints.push_back(' ');
				outTextureHints += texNameLower;
			}
		}

		const SMatPreset mat = ClassifyMaterial(texNameLower + " " + visualLower);
		const u32 extCol = PackColor(mat.extR, mat.extG, mat.extB, mat.roughness, false);

		// Parse OGF_VERTICES
		const u32 vertChunkSize = data->find_chunk(OGF_VERTICES);
		if (vertChunkSize < 8u)
			return false;

		const u32 vType  = data->r_u32();
		const u32 vCount = data->r_u32();
		if (vCount < 3u || vCount > 65535u)
			return false;

		const u8* vBytes = static_cast<const u8*>(data->pointer());
		const u32 vPayloadBytes = vertChunkSize - 8u;

		std::vector<Fvector> positions(vCount);
		std::vector<Fvector> normals(vCount);
		std::vector<u8>      visible(vCount, 1u);
		bool                 hasVertexNormals = true;

		switch (vType)
		{
		case OGF_VERTEXFORMAT_FVF_1L:
		case 1u:
			if (u64(vCount) * sizeof(vertBoned1W) > vPayloadBytes)
				return false;
			{
				const auto* src = reinterpret_cast<const vertBoned1W*>(vBytes);
				for (u32 i = 0; i < vCount; ++i)
				{
					bool vis = true;
					SkinVertex1W(src[i], K, positions[i], normals[i], vis);
					visible[i] = vis ? 1u : 0u;
				}
			}
			break;
		case OGF_VERTEXFORMAT_FVF_2L:
		case 2u:
			if (u64(vCount) * sizeof(vertBoned2W) > vPayloadBytes)
				return false;
			{
				const auto* src = reinterpret_cast<const vertBoned2W*>(vBytes);
				for (u32 i = 0; i < vCount; ++i)
				{
					bool vis = true;
					SkinVertex2W(src[i], K, positions[i], normals[i], vis);
					visible[i] = vis ? 1u : 0u;
				}
			}
			break;
		case OGF_VERTEXFORMAT_FVF_3L:
		case 3u:
			if (u64(vCount) * sizeof(vertBoned3W) > vPayloadBytes)
				return false;
			{
				const auto* src = reinterpret_cast<const vertBoned3W*>(vBytes);
				for (u32 i = 0; i < vCount; ++i)
				{
					bool vis = true;
					SkinVertex3W(src[i], K, positions[i], normals[i], vis);
					visible[i] = vis ? 1u : 0u;
				}
			}
			break;
		case OGF_VERTEXFORMAT_FVF_4L:
		case 4u:
			if (u64(vCount) * sizeof(vertBoned4W) > vPayloadBytes)
				return false;
			{
				const auto* src = reinterpret_cast<const vertBoned4W*>(vBytes);
				for (u32 i = 0; i < vCount; ++i)
				{
					bool vis = true;
					SkinVertex4W(src[i], K, positions[i], normals[i], vis);
					visible[i] = vis ? 1u : 0u;
				}
			}
			break;
		default:
			{
				u32 stride = 0u, nrmOfs = 0u;
				bool hasNrm = false;
				if (!ComputeStandardFvfLayout(vType, stride, nrmOfs, hasNrm))
					return false;
				if (u64(vCount) * stride > vPayloadBytes)
					return false;
				hasVertexNormals = hasNrm;
				for (u32 i = 0; i < vCount; ++i)
				{
					const u8* vp = vBytes + size_t(i) * stride;
					std::memcpy(&positions[i], vp, sizeof(Fvector));
					if (hasNrm)
					{
						std::memcpy(&normals[i], vp + nrmOfs, sizeof(Fvector));
						SafeNormalize(normals[i], Fvector().set(0.f, 1.f, 0.f));
					}
					else
					{
						normals[i].set(0.f, 1.f, 0.f);
					}
				}
			}
			break;
		}

		// Parse OGF_INDICES
		const u32 idxChunkSize = data->find_chunk(OGF_INDICES);
		if (idxChunkSize < 4u)
			return false;
		const u32 totalIndices = data->r_u32();
		if (totalIndices < 3u || u64(totalIndices) * sizeof(u16) > (idxChunkSize - 4u))
			return false;

		const u16* indices = static_cast<const u16*>(data->pointer());

		// For progressive meshes, use ONLY LOD 0 slice from OGF_SWIDATA (never concatenate all LODs!)
		u32 idxOffset = 0u;
		u32 idxCount  = totalIndices;
		if (H.type == MT_PROGRESSIVE || H.type == MT_SKELETON_GEOMDEF_PM)
		{
			const u32 swiSize = data->find_chunk(OGF_SWIDATA);
			if (swiSize < 20u + sizeof(FSlideWindow))
				return false;
			data->advance(16); // reserved[4]
			const u32 swCount = data->r_u32();
			if (swCount == 0u || swiSize < 20u + sizeof(FSlideWindow))
				return false;
			FSlideWindow sw0{};
			data->r(&sw0, sizeof(sw0));
			idxOffset = sw0.offset;
			idxCount  = u32(sw0.num_tris) * 3u;
			if (idxCount < 3u || u64(idxOffset) + u64(idxCount) > u64(totalIndices))
				return false;
		}

		const u32 triCount = idxCount / 3u;
		if (outTris.size() + triCount > kMaxInputTris)
			return false;

		outTris.reserve(outTris.size() + triCount);
		for (u32 t = 0; t < triCount; ++t)
		{
			const u16 i0 = indices[idxOffset + t * 3u + 0u];
			const u16 i1 = indices[idxOffset + t * 3u + 1u];
			const u16 i2 = indices[idxOffset + t * 3u + 2u];
			if (i0 >= vCount || i1 >= vCount || i2 >= vCount)
				return false;
			if (!visible[i0] || !visible[i1] || !visible[i2])
				continue;

			const Fvector& p0 = positions[i0];
			const Fvector& p1 = positions[i1];
			const Fvector& p2 = positions[i2];
			if (!IsFiniteVec(p0) || !IsFiniteVec(p1) || !IsFiniteVec(p2))
				return false;

			SRawTri tri{};
			tri.p[0] = p0;
			tri.p[1] = p1;
			tri.p[2] = p2;
			if (hasVertexNormals)
			{
				tri.n[0] = normals[i0];
				tri.n[1] = normals[i1];
				tri.n[2] = normals[i2];
			}
			else
			{
				Fvector fn;
				fn.mknormal(p0, p1, p2);
				SafeNormalize(fn, Fvector().set(0.f, 1.f, 0.f));
				tri.n[0] = tri.n[1] = tri.n[2] = fn;
			}
			tri.packedCol = extCol;
			outTris.push_back(tri);
		}
		return true;
	}

	bool ExtractVisualOgfTriangles(
		CDestroyablePhysicsObject* obj,
		std::vector<SRawTri>& outTris,
		SMatPreset& outMat)
	{
		if (!obj)
			return false;
		LPCSTR visName = obj->cNameVisual().c_str();
		if (!visName || !visName[0])
			return false;

		string_path name{};
		if (!strext(visName))
			strconcat(sizeof(name), name, visName, ".ogf");
		else
			xr_strcpy(name, sizeof(name), visName);

		string_path fn{};
		if (FS.exist(visName))
		{
			xr_strcpy(fn, sizeof(fn), visName);
		}
		else if (!FS.exist(fn, "$level$", name))
		{
			if (!FS.exist(fn, "$game_meshes$", name))
				return false;
		}

		IReader* reader = FS.r_open(fn);
		if (!reader)
			return false;

		struct SReaderCloser
		{
			IReader*& r;
			~SReaderCloser() { if (r) FS.r_close(r); }
		} closer{ reader };

		IKinematics* K = smart_cast<IKinematics*>(obj->Visual());
		const std::string visualLower = ToLowerStr(visName);
		std::string texHints;
		outTris.clear();

		if (!ExtractOgfChunkRecursive(reader, K, visualLower, outTris, texHints, 0u))
			return false;

		if (outTris.size() < 4u || outTris.size() > kMaxInputTris)
			return false;

		outMat = ClassifyMaterial(texHints + " " + visualLower);
		return true;
	}

	// ========================================================================
	// Spatial Vertex Welding (eps = 1e-6 * bbox_diag) & Strict 2-Manifold Check
	// ========================================================================
	struct SGridKey
	{
		int64_t x, y, z;
		bool operator==(const SGridKey& o) const { return x == o.x && y == o.y && z == o.z; }
	};

	struct SGridKeyHash
	{
		size_t operator()(const SGridKey& k) const noexcept
		{
			uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull;
			h ^= static_cast<uint64_t>(k.y) * 19349663ull;
			h ^= static_cast<uint64_t>(k.z) * 83492791ull;
			return static_cast<size_t>(h ^ (h >> 33u));
		}
	};

	u64 MakeUndirectedEdgeKey(u32 a, u32 b)
	{
		const u32 lo = (a < b) ? a : b;
		const u32 hi = (a < b) ? b : a;
		return (u64(lo) << 32u) | u64(hi);
	}

	bool WeldAndValidateClosed2Manifold(
		const std::vector<SRawTri>& rawTris,
		SManifoldMesh& outMesh,
		float minVolumeFloor = 0.0f)
	{
		if (rawTris.size() < 4u || rawTris.size() > kMaxInputTris)
			return false;

		// 1. Compute bounding box & diagonal
		Fbox bb;
		bb.invalidate();
		for (const auto& t : rawTris)
		{
			for (int k = 0; k < 3; ++k)
			{
				if (!IsFiniteVec(t.p[k]))
					return false;
				bb.modify(t.p[k]);
			}
		}

		const float diag = bb.min.distance_to(bb.max);
		if (!std::isfinite(diag) || diag < 1e-3f || diag > 50.0f)
			return false;

		// 2. Spatial vertex welding at exact eps = 1e-6 * bbox_diag (3x3x3 neighbor probe)
		const float eps      = 1e-6f * diag;
		const float epsSq    = eps * eps;
		const float cellSize = std::max(eps * 2.0f, 1e-7f);
		const float invCell  = 1.0f / cellSize;

		std::unordered_map<SGridKey, std::vector<u32>, SGridKeyHash> grid;
		grid.reserve(rawTris.size() * 2u);

		outMesh.verts.clear();
		outMesh.verts.reserve(rawTris.size());
		outMesh.tris.clear();
		outMesh.tris.reserve(rawTris.size());

		auto weldVertex = [&](const Fvector& p) -> u32
		{
			const int64_t gx = static_cast<int64_t>(std::floor((p.x - bb.min.x) * invCell));
			const int64_t gy = static_cast<int64_t>(std::floor((p.y - bb.min.y) * invCell));
			const int64_t gz = static_cast<int64_t>(std::floor((p.z - bb.min.z) * invCell));

			for (int64_t dx = -1; dx <= 1; ++dx)
			{
				for (int64_t dy = -1; dy <= 1; ++dy)
				{
					for (int64_t dz = -1; dz <= 1; ++dz)
					{
						auto it = grid.find(SGridKey{ gx + dx, gy + dy, gz + dz });
						if (it == grid.end())
							continue;
						for (u32 idx : it->second)
						{
							if (outMesh.verts[idx].distance_to_sqr(p) <= epsSq)
								return idx;
						}
					}
				}
			}

			const u32 newIdx = static_cast<u32>(outMesh.verts.size());
			outMesh.verts.push_back(p);
			grid[SGridKey{ gx, gy, gz }].push_back(newIdx);
			return newIdx;
		};

		// 3. Build welded triangles & accumulate directed half-edge incidence
		//    Pack fwdCount (u < v) in low 16 bits, revCount (u > v) in high 16 bits.
		std::unordered_map<u64, u32> edgeIncidence;
		edgeIncidence.reserve(rawTris.size() * 2u);

		for (const auto& rt : rawTris)
		{
			const u32 w0 = weldVertex(rt.p[0]);
			const u32 w1 = weldVertex(rt.p[1]);
			const u32 w2 = weldVertex(rt.p[2]);
			if (w0 == w1 || w1 == w2 || w2 == w0)
				continue;

			SManifoldTri mt{};
			mt.w[0]      = w0;
			mt.w[1]      = w1;
			mt.w[2]      = w2;
			mt.n[0]      = rt.n[0];
			mt.n[1]      = rt.n[1];
			mt.n[2]      = rt.n[2];
			mt.packedCol = rt.packedCol;
			outMesh.tris.push_back(mt);

			const u32 edges[3][2] = { { w0, w1 }, { w1, w2 }, { w2, w0 } };
			for (int e = 0; e < 3; ++e)
			{
				const u32 u = edges[e][0];
				const u32 v = edges[e][1];
				const u64 key = MakeUndirectedEdgeKey(u, v);
				u32& entry = edgeIncidence[key];
				if (u < v)
					entry += 1u;
				else
					entry += (1u << 16u);
			}
		}

		if (outMesh.tris.size() < 4u || edgeIncidence.empty())
			return false;

		// 4. STRICT 2-manifold incidence-2 + consistent opposite winding validation:
		//    Rejects open shells (inc==1), double-sided zero-thickness planks (inc==4
		//    or duplicate directed edge), T-junctions (inc>=3), and flipped faces!
		for (const auto& kv : edgeIncidence)
		{
			const u32 fwd = kv.second & 0xFFFFu;
			const u32 rev = kv.second >> 16u;
			if (fwd != 1u || rev != 1u)
				return false;
		}

		// 5. Compute signed enclosed volume & volume-weighted centroid (shifted by bb center for precision)
		Fvector bbCenter;
		bb.getcenter(bbCenter);
		double vol6Sum = 0.0;
		double cxSum = 0.0, cySum = 0.0, czSum = 0.0;
		for (const auto& t : outMesh.tris)
		{
			const Fvector a = Fvector().sub(outMesh.verts[t.w[0]], bbCenter);
			const Fvector b = Fvector().sub(outMesh.verts[t.w[1]], bbCenter);
			const Fvector c = Fvector().sub(outMesh.verts[t.w[2]], bbCenter);

			// X-Ray LH CW front-face: cross(b - a, c - a) points outward -> dot(a, cross(b, c)) > 0
			const double bxcX = double(b.y) * double(c.z) - double(b.z) * double(c.y);
			const double bxcY = double(b.z) * double(c.x) - double(b.x) * double(c.z);
			const double bxcZ = double(b.x) * double(c.y) - double(b.y) * double(c.x);
			const double v6   = double(a.x) * bxcX + double(a.y) * bxcY + double(a.z) * bxcZ;

			vol6Sum += v6;
			cxSum += v6 * (double(a.x) + double(b.x) + double(c.x));
			cySum += v6 * (double(a.y) + double(b.y) + double(c.y));
			czSum += v6 * (double(a.z) + double(b.z) + double(c.z));
		}

		const double vol = vol6Sum / 6.0;
		const double minAllowedVol = std::max(double(minVolumeFloor), 1e-5 * double(diag) * double(diag) * double(diag));
		if (!std::isfinite(vol) || vol < minAllowedVol)
			return false;

		outMesh.bbox   = bb;
		outMesh.diag   = diag;
		outMesh.volume = static_cast<float>(vol);
		const double inv4Vol6 = 1.0 / (4.0 * vol6Sum);
		outMesh.centroid.set(
			static_cast<float>(bbCenter.x + cxSum * inv4Vol6),
			static_cast<float>(bbCenter.y + cySum * inv4Vol6),
			static_cast<float>(bbCenter.z + czSum * inv4Vol6));

		if (!IsFiniteVec(outMesh.centroid))
			outMesh.centroid = bbCenter;

		return true;
	}

	// ========================================================================
	// 2D Cap Triangulation (Hole Bridging + Concave Ear-Clipping)
	// ========================================================================
	struct SPoint2D
	{
		double x, y;
	};

	double Cross2D(const SPoint2D& a, const SPoint2D& b, const SPoint2D& c)
	{
		return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
	}

	double LoopSignedArea2D(const std::vector<u32>& loop, const std::vector<SPoint2D>& pts)
	{
		double area2 = 0.0;
		const size_t n = loop.size();
		for (size_t i = 0; i < n; ++i)
		{
			const SPoint2D& a = pts[loop[i]];
			const SPoint2D& b = pts[loop[(i + 1u) % n]];
			area2 += (a.x * b.y - b.x * a.y);
		}
		return 0.5 * area2;
	}

	bool PointInPolygon2D(const SPoint2D& p, const std::vector<u32>& poly, const std::vector<SPoint2D>& pts)
	{
		bool inside = false;
		const size_t n = poly.size();
		for (size_t i = 0, j = n - 1u; i < n; j = i++)
		{
			const SPoint2D& a = pts[poly[i]];
			const SPoint2D& b = pts[poly[j]];
			const bool intersect = ((a.y > p.y) != (b.y > p.y)) &&
				(p.x < (b.x - a.x) * (p.y - a.y) / ((b.y - a.y) + 1e-30) + a.x);
			if (intersect)
				inside = !inside;
		}
		return inside;
	}

	bool PointInTriangle2D(const SPoint2D& p, const SPoint2D& a, const SPoint2D& b, const SPoint2D& c, double eps)
	{
		const double c0 = Cross2D(a, b, p);
		const double c1 = Cross2D(b, c, p);
		const double c2 = Cross2D(c, a, p);
		return (c0 >= -eps) && (c1 >= -eps) && (c2 >= -eps);
	}

	bool SegmentsProperlyIntersect2D(
		const SPoint2D& a, const SPoint2D& b,
		const SPoint2D& c, const SPoint2D& d,
		double eps)
	{
		const double d1 = Cross2D(a, b, c);
		const double d2 = Cross2D(a, b, d);
		const double d3 = Cross2D(c, d, a);
		const double d4 = Cross2D(c, d, b);
		return (((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps)) &&
		        ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps)));
	}

	bool BridgeHoleIntoOuter(
		std::vector<u32>& outer,
		const std::vector<u32>& hole,
		const std::vector<SPoint2D>& pts,
		double areaEps)
	{
		if (outer.size() < 3u || hole.size() < 3u)
			return false;

		// Find rightmost vertex M of hole
		size_t holeIdx = 0;
		for (size_t i = 1; i < hole.size(); ++i)
		{
			if (pts[hole[i]].x > pts[hole[holeIdx]].x)
				holeIdx = i;
		}
		const SPoint2D& M = pts[hole[holeIdx]];

		// Find closest visible vertex on outer polygon (direct visibility check against all outer & hole edges)
		size_t bestOuterIdx = size_t(-1);
		double bestDistSq   = 1e30;

		for (size_t oi = 0; oi < outer.size(); ++oi)
		{
			const u32 ovId = outer[oi];
			const SPoint2D& O = pts[ovId];
			const double dx = O.x - M.x;
			const double dy = O.y - M.y;
			const double distSq = dx * dx + dy * dy;
			if (distSq >= bestDistSq || distSq <= 1e-18)
				continue;

			// Segment M -> O must not cross any outer edge or hole edge
			bool blocked = false;
			for (size_t e = 0; e < outer.size(); ++e)
			{
				const size_t eNext = (e + 1u) % outer.size();
				if (e == oi || eNext == oi)
					continue;
				if (SegmentsProperlyIntersect2D(M, O, pts[outer[e]], pts[outer[eNext]], areaEps))
				{
					blocked = true;
					break;
				}
			}
			if (blocked)
				continue;

			for (size_t e = 0; e < hole.size(); ++e)
			{
				const size_t eNext = (e + 1u) % hole.size();
				if (e == holeIdx || eNext == holeIdx)
					continue;
				if (SegmentsProperlyIntersect2D(M, O, pts[hole[e]], pts[hole[eNext]], areaEps))
				{
					blocked = true;
					break;
				}
			}
			if (blocked)
				continue;

			// Midpoint of bridge must lie inside outer and outside hole
			const SPoint2D mid{ 0.5 * (M.x + O.x), 0.5 * (M.y + O.y) };
			if (!PointInPolygon2D(mid, outer, pts))
				continue;
			if (PointInPolygon2D(mid, hole, pts))
				continue;

			bestDistSq   = distSq;
			bestOuterIdx = oi;
		}

		if (bestOuterIdx == size_t(-1))
			return false;

		// Splice hole into outer via two coincident bridge edges:
		// outer[0..bestOuterIdx], hole[holeIdx..holeIdx], outer[bestOuterIdx..end]
		std::vector<u32> merged;
		merged.reserve(outer.size() + hole.size() + 2u);
		for (size_t i = 0; i <= bestOuterIdx; ++i)
			merged.push_back(outer[i]);
		for (size_t i = 0; i < hole.size(); ++i)
			merged.push_back(hole[(holeIdx + i) % hole.size()]);
		merged.push_back(hole[holeIdx]);
		for (size_t i = bestOuterIdx; i < outer.size(); ++i)
			merged.push_back(outer[i]);

		outer.swap(merged);
		return true;
	}

	bool EarClipSimplePolygon2D(
		std::vector<u32> poly,
		const std::vector<SPoint2D>& pts,
		double diag,
		std::vector<u32>& outTriIndices)
	{
		if (poly.size() < 3u)
			return false;

		const double areaEps = 1e-11 * diag * diag;
		const size_t maxSteps = poly.size() * poly.size() + 32u;
		size_t steps = 0;

		while (poly.size() > 3u && steps++ < maxSteps)
		{
			const size_t n = poly.size();
			bool earFound = false;

			for (size_t i = 0; i < n; ++i)
			{
				const u32 iPrev = poly[(i + n - 1u) % n];
				const u32 iCurr = poly[i];
				const u32 iNext = poly[(i + 1u) % n];

				// Skip zero-area bridge folds if consecutive vertices are identical
				if (iPrev == iCurr || iCurr == iNext || iPrev == iNext)
				{
					poly.erase(poly.begin() + static_cast<ptrdiff_t>(i));
					earFound = true;
					break;
				}

				const SPoint2D& A = pts[iPrev];
				const SPoint2D& B = pts[iCurr];
				const SPoint2D& C = pts[iNext];

				const double area2 = Cross2D(A, B, C);
				if (area2 <= areaEps)
					continue; // Reflex or collinear

				bool containsOther = false;
				for (size_t j = 0; j < n; ++j)
				{
					const u32 vj = poly[j];
					if (vj == iPrev || vj == iCurr || vj == iNext)
						continue;
					if (PointInTriangle2D(pts[vj], A, B, C, areaEps))
					{
						containsOther = true;
						break;
					}
				}
				if (containsOther)
					continue;

				outTriIndices.push_back(iPrev);
				outTriIndices.push_back(iCurr);
				outTriIndices.push_back(iNext);
				poly.erase(poly.begin() + static_cast<ptrdiff_t>(i));
				earFound = true;
				break;
			}

			if (!earFound)
			{
				// Second pass: remove strictly collinear vertices (|area2| <= areaEps)
				bool removedCollinear = false;
				for (size_t i = 0; i < n; ++i)
				{
					const u32 iPrev = poly[(i + n - 1u) % n];
					const u32 iCurr = poly[i];
					const u32 iNext = poly[(i + 1u) % n];
					if (std::fabs(Cross2D(pts[iPrev], pts[iCurr], pts[iNext])) <= areaEps)
					{
						poly.erase(poly.begin() + static_cast<ptrdiff_t>(i));
						removedCollinear = true;
						break;
					}
				}
				if (!removedCollinear)
					return false; // Self-intersecting or degenerate loop -> transactional abort!
			}
		}

		if (poly.size() == 3u)
		{
			const u32 i0 = poly[0], i1 = poly[1], i2 = poly[2];
			if (i0 != i1 && i1 != i2 && i2 != i0 && Cross2D(pts[i0], pts[i1], pts[i2]) > -areaEps)
			{
				outTriIndices.push_back(i0);
				outTriIndices.push_back(i1);
				outTriIndices.push_back(i2);
			}
			return true;
		}
		return poly.size() < 3u;
	}

	// ========================================================================
	// Transactional Planar Slicer with Strict Degree-2 Cut-Loop Validation
	// ========================================================================
	bool SliceManifoldByPlane(
		const SManifoldMesh& inMesh,
		const Fvector& planeOriginInit,
		const Fvector& planeNormalUnit,
		u32 capPackedCol,
		float minHalfVolFloor,
		SManifoldMesh& outPos,
		SManifoldMesh& outNeg)
	{
		if (inMesh.verts.size() < 4u || inMesh.tris.size() < 4u)
			return false;

		const float planeEps = 1e-5f * inMesh.diag;
		const float nudgeMultipliers[6] = { 0.0f, 3.7f, -3.7f, 8.3f, -8.3f, 14.1f };

		Fvector planeOrigin = planeOriginInit;
		std::vector<float> signedDist(inMesh.verts.size());
		bool foundGeneralPos = false;

		for (float mult : nudgeMultipliers)
		{
			planeOrigin.mad(planeOriginInit, planeNormalUnit, mult * planeEps);
			bool hasPos = false, hasNeg = false, hasOnPlane = false;

			for (size_t i = 0; i < inMesh.verts.size(); ++i)
			{
				Fvector d;
				d.sub(inMesh.verts[i], planeOrigin);
				const float sd = d.dotproduct(planeNormalUnit);
				if (!std::isfinite(sd))
					return false;
				signedDist[i] = sd;
				if (std::fabs(sd) <= planeEps)
				{
					hasOnPlane = true;
					break;
				}
				if (sd > 0.0f) hasPos = true;
				else           hasNeg = true;
			}

			if (!hasOnPlane && hasPos && hasNeg)
			{
				foundGeneralPos = true;
				break;
			}
		}

		if (!foundGeneralPos)
			return false;

		// Partition triangles & cache exact edge-plane intersections by undirected welded edge
		std::vector<SRawTri> posRaw;
		std::vector<SRawTri> negRaw;
		posRaw.reserve(inMesh.tris.size());
		negRaw.reserve(inMesh.tris.size());

		std::vector<Fvector> cutPts;
		std::unordered_map<u64, u32> edgeToCutVert;
		std::vector<std::pair<u32, u32>> posCapEdges; // directed edges for posMesh cap (outward normal = -planeNormal)

		auto getOrCreateCutVert = [&](u32 wa, u32 wb, float& outT) -> u32
		{
			const float da = signedDist[wa];
			const float db = signedDist[wb];
			outT = clampr(da / (da - db), 1e-5f, 1.0f - 1e-5f);

			const u64 key = MakeUndirectedEdgeKey(wa, wb);
			auto it = edgeToCutVert.find(key);
			if (it != edgeToCutVert.end())
				return it->second;

			// Compute intersection deterministically using canonical (lo -> hi) ordering so both adjacent tris agree bit-for-bit
			const u32 lo = (wa < wb) ? wa : wb;
			const u32 hi = (wa < wb) ? wb : wa;
			const float dLo = signedDist[lo];
			const float dHi = signedDist[hi];
			const float tCan = clampr(dLo / (dLo - dHi), 1e-5f, 1.0f - 1e-5f);

			Fvector pt;
			pt.lerp(inMesh.verts[lo], inMesh.verts[hi], tCan);
			const u32 idx = static_cast<u32>(cutPts.size());
			cutPts.push_back(pt);
			edgeToCutVert.emplace(key, idx);
			return idx;
		};

		for (const auto& t : inMesh.tris)
		{
			const u32 w0 = t.w[0], w1 = t.w[1], w2 = t.w[2];
			const bool s0 = signedDist[w0] > 0.0f;
			const bool s1 = signedDist[w1] > 0.0f;
			const bool s2 = signedDist[w2] > 0.0f;

			if (s0 && s1 && s2)
			{
				SRawTri rt{};
				rt.p[0] = inMesh.verts[w0]; rt.p[1] = inMesh.verts[w1]; rt.p[2] = inMesh.verts[w2];
				rt.n[0] = t.n[0];           rt.n[1] = t.n[1];           rt.n[2] = t.n[2];
				rt.packedCol = t.packedCol;
				posRaw.push_back(rt);
			}
			else if (!s0 && !s1 && !s2)
			{
				SRawTri rt{};
				rt.p[0] = inMesh.verts[w0]; rt.p[1] = inMesh.verts[w1]; rt.p[2] = inMesh.verts[w2];
				rt.n[0] = t.n[0];           rt.n[1] = t.n[1];           rt.n[2] = t.n[2];
				rt.packedCol = t.packedCol;
				negRaw.push_back(rt);
			}
			else
			{
				// Rotate so index A is alone on its side (preserving CW winding A -> B -> C)
				int iA = 0, iB = 1, iC = 2;
				if (s0 != s1 && s0 != s2)      { iA = 0; iB = 1; iC = 2; }
				else if (s1 != s0 && s1 != s2) { iA = 1; iB = 2; iC = 0; }
				else                           { iA = 2; iB = 0; iC = 1; }

				const u32 wA = t.w[iA], wB = t.w[iB], wC = t.w[iC];
				const bool sideA = signedDist[wA] > 0.0f;

				float tAB = 0.5f, tAC = 0.5f;
				const u32 cutAB = getOrCreateCutVert(wA, wB, tAB);
				const u32 cutAC = getOrCreateCutVert(wA, wC, tAC);
				if (cutAB == cutAC)
					return false;

				const Fvector& pA  = inMesh.verts[wA];
				const Fvector& pB  = inMesh.verts[wB];
				const Fvector& pC  = inMesh.verts[wC];
				const Fvector& pAB = cutPts[cutAB];
				const Fvector& pAC = cutPts[cutAC];

				Fvector nAB, nAC;
				nAB.lerp(t.n[iA], t.n[iB], tAB);
				SafeNormalize(nAB, t.n[iA]);
				nAC.lerp(t.n[iA], t.n[iC], tAC);
				SafeNormalize(nAC, t.n[iA]);

				SRawTri lone{};
				lone.p[0] = pA;       lone.p[1] = pAB;      lone.p[2] = pAC;
				lone.n[0] = t.n[iA];  lone.n[1] = nAB;      lone.n[2] = nAC;
				lone.packedCol = t.packedCol;

				SRawTri quad0{};
				quad0.p[0] = pAB;     quad0.p[1] = pB;      quad0.p[2] = pC;
				quad0.n[0] = nAB;     quad0.n[1] = t.n[iB]; quad0.n[2] = t.n[iC];
				quad0.packedCol = t.packedCol;

				SRawTri quad1{};
				quad1.p[0] = pAB;     quad1.p[1] = pC;      quad1.p[2] = pAC;
				quad1.n[0] = nAB;     quad1.n[1] = t.n[iC]; quad1.n[2] = nAC;
				quad1.packedCol = t.packedCol;

				if (sideA)
				{
					posRaw.push_back(lone);
					negRaw.push_back(quad0);
					negRaw.push_back(quad1);
					// posMesh open boundary is AB -> AC => pos cap edge must be AC -> AB
					posCapEdges.emplace_back(cutAC, cutAB);
				}
				else
				{
					negRaw.push_back(lone);
					posRaw.push_back(quad0);
					posRaw.push_back(quad1);
					// posMesh open boundary is AC -> AB => pos cap edge must be AB -> AC
					posCapEdges.emplace_back(cutAB, cutAC);
				}
			}
		}

		// STRICT degree-2 cut-loop validation: every cut vertex MUST have in-degree == 1 && out-degree == 1
		const size_t numCutVerts = cutPts.size();
		if (numCutVerts < 3u || posCapEdges.size() != numCutVerts)
			return false;

		std::vector<u32> outNext(numCutVerts, u32(-1));
		std::vector<u32> inDeg(numCutVerts, 0u);
		std::vector<u32> outDeg(numCutVerts, 0u);

		for (const auto& e : posCapEdges)
		{
			if (e.first >= numCutVerts || e.second >= numCutVerts || e.first == e.second)
				return false;
			outDeg[e.first]++;
			inDeg[e.second]++;
			if (outDeg[e.first] > 1u || inDeg[e.second] > 1u)
				return false; // Branching / non-manifold cut loop -> transactional abort!
			outNext[e.first] = e.second;
		}

		for (size_t i = 0; i < numCutVerts; ++i)
		{
			if (inDeg[i] != 1u || outDeg[i] != 1u)
				return false; // Open / dangling cut loop -> transactional abort!
		}

		// Trace disjoint simple closed cut loops
		std::vector<u8> visited(numCutVerts, 0u);
		std::vector<std::vector<u32>> loops;
		for (size_t start = 0; start < numCutVerts; ++start)
		{
			if (visited[start])
				continue;

			std::vector<u32> loop;
			u32 cur = static_cast<u32>(start);
			while (!visited[cur])
			{
				visited[cur] = 1u;
				loop.push_back(cur);
				cur = outNext[cur];
				if (loop.size() > numCutVerts)
					return false;
			}
			if (cur != static_cast<u32>(start) || loop.size() < 3u)
				return false;
			loops.push_back(std::move(loop));
		}

		if (loops.empty())
			return false;

		// Build orthonormal 2D basis (U, V) on cut plane with cross(U, V) == Ncap == -planeNormalUnit
		Fvector nCapPos;
		nCapPos.invert(planeNormalUnit);
		Fvector nCapNeg = planeNormalUnit;

		Fvector ref;
		if (std::fabs(nCapPos.y) < 0.9f)
			ref.set(0.0f, 1.0f, 0.0f);
		else
			ref.set(1.0f, 0.0f, 0.0f);

		Fvector axisU, axisV;
		axisU.crossproduct(ref, nCapPos);
		SafeNormalize(axisU, Fvector().set(1.0f, 0.0f, 0.0f));
		axisV.crossproduct(nCapPos, axisU);
		SafeNormalize(axisV, Fvector().set(0.0f, 0.0f, 1.0f));

		std::vector<SPoint2D> pts2D(numCutVerts);
		for (size_t i = 0; i < numCutVerts; ++i)
		{
			Fvector rel;
			rel.sub(cutPts[i], planeOrigin);
			pts2D[i].x = double(rel.dotproduct(axisU));
			pts2D[i].y = double(rel.dotproduct(axisV));
		}

		// Classify outer loops (area > 0) vs hole loops (area < 0)
		const double loopAreaEps = 1e-9 * double(inMesh.diag) * double(inMesh.diag);
		struct SLoopInfo
		{
			std::vector<u32> verts;
			double           area;
			double           maxX;
		};
		std::vector<SLoopInfo> outers;
		std::vector<SLoopInfo> holes;

		for (auto& lp : loops)
		{
			const double area = LoopSignedArea2D(lp, pts2D);
			if (std::fabs(area) <= loopAreaEps)
				return false;

			double maxX = -1e30;
			for (u32 vid : lp)
				maxX = std::max(maxX, pts2D[vid].x);

			if (area > 0.0)
				outers.push_back(SLoopInfo{ std::move(lp), area, maxX });
			else
				holes.push_back(SLoopInfo{ std::move(lp), area, maxX });
		}

		if (outers.empty())
			return false;

		// Sort holes by descending maxX (rightmost first) and bridge each into its tightest enclosing outer loop
		std::sort(holes.begin(), holes.end(), [](const SLoopInfo& a, const SLoopInfo& b)
		{
			return a.maxX > b.maxX;
		});

		for (const auto& h : holes)
		{
			size_t hostIdx = size_t(-1);
			double hostArea = 1e30;
			const SPoint2D& probe = pts2D[h.verts[0]];
			for (size_t oi = 0; oi < outers.size(); ++oi)
			{
				if (outers[oi].area < hostArea && PointInPolygon2D(probe, outers[oi].verts, pts2D))
				{
					hostArea = outers[oi].area;
					hostIdx  = oi;
				}
			}
			if (hostIdx == size_t(-1))
				return false;
			if (!BridgeHoleIntoOuter(outers[hostIdx].verts, h.verts, pts2D, loopAreaEps))
				return false;
		}

		// Ear-clip every resulting simple outer polygon into cap triangles
		std::vector<u32> capTriIndices;
		capTriIndices.reserve(numCutVerts * 3u);
		for (auto& o : outers)
		{
			if (!EarClipSimplePolygon2D(std::move(o.verts), pts2D, double(inMesh.diag), capTriIndices))
				return false;
		}
		if (capTriIndices.size() < 3u || (capTriIndices.size() % 3u) != 0u)
			return false;

		// Emit cap triangles with exact opposite winding onto posMesh (-planeNormal) and negMesh (+planeNormal)
		for (size_t i = 0; i < capTriIndices.size(); i += 3u)
		{
			const Fvector& p0 = cutPts[capTriIndices[i + 0u]];
			const Fvector& p1 = cutPts[capTriIndices[i + 1u]];
			const Fvector& p2 = cutPts[capTriIndices[i + 2u]];

			Fvector e01, e02, fn;
			e01.sub(p1, p0);
			e02.sub(p2, p0);
			fn.crossproduct(e01, e02);
			const bool flip = (fn.dotproduct(nCapPos) < 0.0f);

			SRawTri capPos{};
			capPos.p[0] = p0;
			capPos.p[1] = flip ? p2 : p1;
			capPos.p[2] = flip ? p1 : p2;
			capPos.n[0] = capPos.n[1] = capPos.n[2] = nCapPos;
			capPos.packedCol = capPackedCol;
			posRaw.push_back(capPos);

			SRawTri capNeg{};
			capNeg.p[0] = capPos.p[0];
			capNeg.p[1] = capPos.p[2]; // exact reversed winding for negMesh cap
			capNeg.p[2] = capPos.p[1];
			capNeg.n[0] = capNeg.n[1] = capNeg.n[2] = nCapNeg;
			capNeg.packedCol = capPackedCol;
			negRaw.push_back(capNeg);
		}

		if (posRaw.size() > kMaxShardTris || negRaw.size() > kMaxShardTris)
			return false;

		// Re-validate BOTH resulting halves as closed 2-manifolds before committing the cut!
		SManifoldMesh candidatePos;
		SManifoldMesh candidateNeg;
		if (!WeldAndValidateClosed2Manifold(posRaw, candidatePos, minHalfVolFloor))
			return false;
		if (!WeldAndValidateClosed2Manifold(negRaw, candidateNeg, minHalfVolFloor))
			return false;

		outPos = std::move(candidatePos);
		outNeg = std::move(candidateNeg);
		return true;
	}

	// Deterministic fast PRNG for cut-plane jitter & debris impulses
	u32 NextRand(u32& state)
	{
		state ^= state << 13u;
		state ^= state >> 17u;
		state ^= state << 5u;
		return state;
	}

	float RandRange(u32& state, float lo, float hi)
	{
		const float t = static_cast<float>(NextRand(state) & 0xFFFFu) * (1.0f / 65535.0f);
		return lo + (hi - lo) * t;
	}

	Fvector MakePerturbedNormal(const Fvector& baseDir, float spread, u32& rng)
	{
		Fvector n = baseDir;
		n.x += RandRange(rng, -spread, spread);
		n.y += RandRange(rng, -spread, spread);
		n.z += RandRange(rng, -spread, spread);
		SafeNormalize(n, Fvector().set(1.0f, 0.0f, 0.0f));
		return n;
	}

	void FillAffineRows(const Fmatrix& m, Fvector4& r0, Fvector4& r1, Fvector4& r2)
	{
		// X-Ray Fmatrix transforms row-vector p as:
		//   wx = p.x * m._11 + p.y * m._21 + p.z * m._31 + m._41
		//   wy = p.x * m._12 + p.y * m._22 + p.z * m._32 + m._42
		//   wz = p.x * m._13 + p.y * m._23 + p.z * m._33 + m._43
		r0.set(m._11, m._21, m._31, m._41);
		r1.set(m._12, m._22, m._32, m._42);
		r2.set(m._13, m._23, m._33, m._43);
	}
} // namespace

// ============================================================================
// CMeshFractureManager Implementation
// ============================================================================

CMeshFractureManager& CMeshFractureManager::Instance()
{
	static CMeshFractureManager s_instance;
	return s_instance;
}

void CMeshFractureManager::DestroySlotPhysics(SActiveShard& slot)
{
	if (!slot.shell)
		return;

	if (physics_world() && !physics_world()->Processing())
	{
		destroy_physics_shell(slot.shell);
	}
	else if (physics_world() && physics_world()->Processing())
	{
		m_pendingDestroyShells.push_back(slot.shell);
		slot.shell = nullptr;
	}
	else
	{
		slot.shell = nullptr;
	}
}

void CMeshFractureManager::DrainPendingDestroyShells()
{
	if (m_pendingDestroyShells.empty())
		return;
	if (!physics_world())
	{
		m_pendingDestroyShells.clear();
		return;
	}
	if (physics_world()->Processing())
		return;

	for (CPhysicsShell*& shell : m_pendingDestroyShells)
	{
		if (shell)
			destroy_physics_shell(shell);
	}
	m_pendingDestroyShells.clear();
}

u32 CMeshFractureManager::AllocateOrEvictSlot()
{
	for (u32 i = 0; i < kMaxWorldShards; ++i)
	{
		if (!m_pool[i].active)
			return i;
	}

	// Strict FIFO oldest-shard eviction when world pool is at capacity (64 shards)
	u32 oldestIdx = 0u;
	u64 oldestSeq = m_pool[0].spawnSeq;
	for (u32 i = 1; i < kMaxWorldShards; ++i)
	{
		if (m_pool[i].spawnSeq < oldestSeq)
		{
			oldestSeq = m_pool[i].spawnSeq;
			oldestIdx = i;
		}
	}

	DestroySlotPhysics(m_pool[oldestIdx]);
	m_pool[oldestIdx].verts.clear();
	m_pool[oldestIdx].active = false;
	if (m_activeCount > 0u)
		--m_activeCount;
	m_meshDirty = true;
	return oldestIdx;
}

bool CMeshFractureManager::TryFractureDestroyable(CDestroyablePhysicsObject* obj, const SHit& fatalHit)
{
	if (!g_mesh_fracture || !obj)
		return false;

	// Never create ODE physics shells while ODE world is stepping
	if (!physics_world() || physics_world()->Processing())
		return false;

	DrainPendingDestroyShells();

	// 1. Extract CPU triangles on-demand from the object's OGF visual
	std::vector<SRawTri> rawTris;
	SMatPreset mat{};
	if (!ExtractVisualOgfTriangles(obj, rawTris, mat))
		return false;

	// 2. Strict pre-cut spatial vertex welding (eps = 1e-6 * diag) & closed 2-manifold validation
	SManifoldMesh baseMesh;
	if (!WeldAndValidateClosed2Manifold(rawTris, baseMesh))
		return false;

	const u32 capPackedCol = PackColor(mat.capR, mat.capG, mat.capB, mat.roughness, true);
	const float minShardVol = std::max(baseMesh.volume * 0.025f, 1e-5f * baseMesh.diag * baseMesh.diag * baseMesh.diag);

	// 3. Determine impact anchor in model-local space & seed deterministic RNG
	const Fmatrix parentXform = obj->XFORM();
	Fmatrix invParent;
	invParent.invert(parentXform);

	u32 rng = u32(obj->ID()) * 2654435761u ^ u32(Device.dwFrame) * 2246822519u ^ 0x9E3779B9u;
	if (rng == 0u)
		rng = 0x13579BDFu;

	Fvector localAnchor = baseMesh.centroid;
	Fvector localHitDir{ 0.0f, 0.0f, 1.0f };
	if (fatalHit.is_valide())
	{
		invParent.transform_dir(localHitDir, fatalHit.direction());
		SafeNormalize(localHitDir, Fvector().set(1.0f, 0.25f, 0.35f));

		if (fatalHit.bone() != BI_NONE)
		{
			if (IKinematics* K = smart_cast<IKinematics*>(obj->Visual()))
			{
				if (fatalHit.bone() < K->LL_BoneCount())
				{
					Fvector hitLocal;
					K->LL_GetTransform(fatalHit.bone()).transform_tiny(hitLocal, fatalHit.bone_space_position());
					if (IsFiniteVec(hitLocal))
					{
						// Blend 45% toward impact point and clamp inside inner 60% of AABB so cut never skims a corner
						Fvector bbC, bbR;
						baseMesh.bbox.get_CD(bbC, bbR);
						localAnchor.lerp(baseMesh.centroid, hitLocal, 0.45f);
						localAnchor.x = clampr(localAnchor.x, bbC.x - bbR.x * 0.6f, bbC.x + bbR.x * 0.6f);
						localAnchor.y = clampr(localAnchor.y, bbC.y - bbR.y * 0.6f, bbC.y + bbR.y * 0.6f);
						localAnchor.z = clampr(localAnchor.z, bbC.z - bbR.z * 0.6f, bbC.z + bbR.z * 0.6f);
					}
				}
			}
		}
	}

	// Build 3 roughly orthogonal candidate plane normals biased from hit direction & longest AABB axis
	Fvector bbSize;
	baseMesh.bbox.getsize(bbSize);
	Fvector primaryAxis;
	if (bbSize.x >= bbSize.y && bbSize.x >= bbSize.z)
		primaryAxis.set(1.0f, 0.0f, 0.0f);
	else if (bbSize.y >= bbSize.x && bbSize.y >= bbSize.z)
		primaryAxis.set(0.0f, 1.0f, 0.0f);
	else
		primaryAxis.set(0.0f, 0.0f, 1.0f);

	Fvector cand0 = MakePerturbedNormal(primaryAxis, 0.45f, rng);
	Fvector cand1;
	cand1.crossproduct(cand0, localHitDir);
	if (cand1.square_magnitude() < 1e-4f)
		cand1.set(0.0f, 1.0f, 0.0f);
	cand1 = MakePerturbedNormal(cand1, 0.35f, rng);
	Fvector cand2;
	cand2.crossproduct(cand0, cand1);
	SafeNormalize(cand2, Fvector().set(0.0f, 0.0f, 1.0f));
	Fvector cand3 = MakePerturbedNormal(Fvector().set(0.577f, 0.577f, 0.577f), 0.5f, rng);
	const Fvector depth0Normals[4] = { cand0, cand1, cand2, cand3 };

	// 4. Depth 0 cut (MANDATORY: if depth 0 fails, abort transactionally with ZERO state mutated!)
	SManifoldMesh h0, h1;
	bool depth0Ok = false;
	Fvector usedN0 = cand0;
	for (int attempt = 0; attempt < 4; ++attempt)
	{
		if (SliceManifoldByPlane(baseMesh, localAnchor, depth0Normals[attempt], capPackedCol, minShardVol, h0, h1))
		{
			usedN0 = depth0Normals[attempt];
			depth0Ok = true;
			break;
		}
	}
	if (!depth0Ok)
		return false;

	std::vector<SManifoldMesh> shards;
	shards.reserve(kMaxShardsPerObject);
	shards.push_back(std::move(h0));
	shards.push_back(std::move(h1));

	// 5. Recursive splits up to depth <= 2 (strictly capped at <= 8 shards/object)
	Fvector ortho1, ortho2;
	ortho1.crossproduct(usedN0, (std::fabs(usedN0.y) < 0.85f) ? Fvector().set(0.f, 1.f, 0.f) : Fvector().set(1.f, 0.f, 0.f));
	SafeNormalize(ortho1, Fvector().set(0.f, 1.f, 0.f));
	ortho2.crossproduct(usedN0, ortho1);
	SafeNormalize(ortho2, Fvector().set(0.f, 0.f, 1.f));

	const Fvector depthAxes[2] = { ortho1, ortho2 };
	for (u32 depth = 1u; depth <= kMaxRecursionDepth; ++depth)
	{
		const size_t currentCount = shards.size();
		std::vector<SManifoldMesh> nextShards;
		nextShards.reserve(kMaxShardsPerObject);

		for (size_t i = 0; i < currentCount; ++i)
		{
			SManifoldMesh& piece = shards[i];
			const size_t remainingUnprocessed = currentCount - 1u - i;
			const bool canAddSplit = (nextShards.size() + 2u + remainingUnprocessed) <= kMaxShardsPerObject;
			const bool worthSplitting = (depth == 1u) || (piece.volume >= baseMesh.volume * 0.16f);

			if (canAddSplit && worthSplitting)
			{
				Fvector pCenter, pHalf;
				piece.bbox.get_CD(pCenter, pHalf);
				Fvector origin = piece.centroid;
				origin.x += RandRange(rng, -0.22f, 0.22f) * pHalf.x;
				origin.y += RandRange(rng, -0.22f, 0.22f) * pHalf.y;
				origin.z += RandRange(rng, -0.22f, 0.22f) * pHalf.z;

				const Fvector baseAxis = depthAxes[(depth - 1u) & 1u];
				const Fvector nCut = MakePerturbedNormal(baseAxis, 0.42f, rng);

				SManifoldMesh a, b;
				if (SliceManifoldByPlane(piece, origin, nCut, capPackedCol, minShardVol, a, b))
				{
					nextShards.push_back(std::move(a));
					nextShards.push_back(std::move(b));
					continue;
				}
			}

			nextShards.push_back(std::move(piece));
		}

		shards.swap(nextShards);
		if (shards.size() >= kMaxShardsPerObject)
			break;
	}

	if (shards.size() < 2u || shards.size() > kMaxShardsPerObject)
		return false;

	// Verify total vertex budget fits comfortably
	u32 newVertsTotal = 0u;
	for (const auto& sh : shards)
		newVertsTotal += static_cast<u32>(sh.tris.size()) * 3u;
	if (newVertsTotal == 0u || newVertsTotal > kMaxWorldVertices)
		return false;

	// 6. Query parent ODE physics state (velocity & mass) BEFORE spawning shards
	Fvector parentLinVel{ 0.0f, 0.0f, 0.0f };
	Fvector parentAngVel{ 0.0f, 0.0f, 0.0f };
	float parentMass = 12.0f;
	if (CPhysicsShell* parentShell = obj->PPhysicsShell())
	{
		parentShell->get_LinearVel(parentLinVel);
		parentShell->get_AngularVel(parentAngVel);
		const float m = parentShell->getMass();
		if (std::isfinite(m) && m > 0.2f)
			parentMass = clampr(m, 1.0f, 180.0f);
		if (!IsFiniteVec(parentLinVel)) parentLinVel.set(0.f, 0.f, 0.f);
		if (!IsFiniteVec(parentAngVel)) parentAngVel.set(0.f, 0.f, 0.f);
	}

	Fvector worldCenter;
	parentXform.transform_tiny(worldCenter, localAnchor);

	Fvector worldHitDir{ 0.0f, 0.2f, 0.0f };
	float hitImpulseScale = 1.5f;
	if (fatalHit.is_valide())
	{
		worldHitDir = fatalHit.direction();
		SafeNormalize(worldHitDir, Fvector().set(0.f, 0.2f, 0.f));
		hitImpulseScale = clampr(fatalHit.phys_impulse() / std::max(parentMass, 2.0f), 0.8f, 6.5f);
	}

	u16 gameMtlIdx = GMLib.GetMaterialIdx(mat.gameMtl);
	if (gameMtlIdx == GAMEMTL_NONE_IDX)
		gameMtlIdx = GMLib.GetMaterialIdx("default");

	// 7. Commit: spawn ODE rigid body + centered vertex buffer for each shard
	u32 spawnedCount = 0u;
	const float invOrigVol = 1.0f / std::max(baseMesh.volume, 1e-6f);
	const Fbox& worldBounds = ph_boundaries();

	Fmatrix orthoParentRot = parentXform;
	OrthonormalizeRotation(orthoParentRot);

	for (const auto& sh : shards)
	{
		// Compute centroid-centered shard-local AABB for convex/box ODE inertia
		Fbox localBb;
		localBb.invalidate();
		for (const auto& v : sh.verts)
		{
			Fvector rel;
			rel.sub(v, sh.centroid);
			localBb.modify(rel);
		}
		Fvector boxCenter, boxHalf;
		localBb.get_CD(boxCenter, boxHalf);

		// Initial world transform placed at exact shard centroid world position (orthonormalized for ODE)
		Fmatrix initXform = orthoParentRot;
		Fvector worldShardCenter;
		parentXform.transform_tiny(worldShardCenter, sh.centroid);
		initXform.c = worldShardCenter;

		Fvector worldMassCenter;
		initXform.transform_tiny(worldMassCenter, boxCenter);
		if (!IsFiniteVec(worldShardCenter) || !worldBounds.contains(worldShardCenter) ||
			!IsFiniteVec(worldMassCenter)  || !worldBounds.contains(worldMassCenter))
		{
			continue;
		}

		Fobb obb{};
		obb.m_rotate.identity();
		obb.m_translate.set(boxCenter);
		obb.m_halfsize.set(
			std::max(boxHalf.x, 0.025f),
			std::max(boxHalf.y, 0.025f),
			std::max(boxHalf.z, 0.025f));

		const float volFrac = clampr(sh.volume * invOrigVol, 0.04f, 0.95f);
		const float shardMass = clampr(parentMass * volFrac, 0.35f, 40.0f);

		CPhysicsElement* elem = P_create_Element();
		if (!elem)
			continue;
		elem->add_Box(obb);
		elem->set_BoxMass(obb, shardMass);

		CPhysicsShell* shell = P_create_Shell();
		if (!shell)
		{
			xr_delete(elem);
			continue;
		}
		shell->add_Element(elem);
		shell->SetSmall();
		shell->SetIgnoreSmall();
		shell->collide_class_bits().set(CPHCollideValidator::cbNCClassCharacter, TRUE);
		shell->SetAirResistance();
		if (gameMtlIdx != GAMEMTL_NONE_IDX)
			shell->SetMaterial(gameMtlIdx);

		const u32 slotIdx = AllocateOrEvictSlot();
		SActiveShard& dst = m_pool[slotIdx];

		// Outward radial velocity + fatal-hit momentum + lively tumble spin
		Fvector radial;
		radial.sub(worldShardCenter, worldCenter);
		if (radial.square_magnitude() > 1e-6f)
			radial.normalize();
		else
			radial = MakePerturbedNormal(Fvector().set(0.f, 1.f, 0.f), 1.0f, rng);

		Fvector linVel = parentLinVel;
		linVel.mad(radial, RandRange(rng, 1.1f, 2.6f));
		linVel.mad(worldHitDir, hitImpulseScale * RandRange(rng, 0.45f, 1.15f));
		linVel.y += RandRange(rng, 0.4f, 1.6f);

		Fvector angVel = parentAngVel;
		angVel.x += RandRange(rng, -6.5f, 6.5f);
		angVel.y += RandRange(rng, -6.5f, 6.5f);
		angVel.z += RandRange(rng, -6.5f, 6.5f);

		shell->Activate(initXform, linVel, angVel, false);

		// Build centroid-centered shard-local GPU vertices
		dst.verts.clear();
		dst.verts.reserve(sh.tris.size() * 3u);
		for (const auto& t : sh.tris)
		{
			for (int k = 0; k < 3; ++k)
			{
				SFractureVertexGPU gv{};
				gv.pos.sub(sh.verts[t.w[k]], sh.centroid);
				gv.shardIdx  = 0u; // Assigned cleanly during PublishMeshAndShards()
				gv.normal    = t.n[k];
				gv.packedCol = t.packedCol;
				dst.verts.push_back(gv);
			}
		}

		dst.active     = true;
		dst.spawnSeq   = m_nextSeq++;
		dst.ageSec     = 0.0f;
		dst.maxLifeSec = RandRange(rng, 18.0f, 25.0f);
		dst.metallic   = mat.metallic;
		dst.roughness  = mat.roughness;
		dst.shell      = shell;
		dst.curXform   = initXform;
		dst.prevXform  = initXform;

		++m_activeCount;
		++spawnedCount;
	}

	if (spawnedCount == 0u)
		return false;

	m_meshDirty = true;
	PublishMeshAndShards();
	return true;
}

void CMeshFractureManager::Update(float dt)
{
	DrainPendingDestroyShells();

	if (!g_mesh_fracture)
	{
		if (m_activeCount > 0u && physics_world() && !physics_world()->Processing())
			Clear();
		return;
	}

	if (m_activeCount == 0u)
		return;

	if (Device.Paused() || dt <= 0.0f)
		return;

	const float clampedDt = clampr(dt, 0.0f, 0.1f);
	const bool canDestroyPhysics = (physics_world() && !physics_world()->Processing());

	for (u32 i = 0; i < kMaxWorldShards; ++i)
	{
		SActiveShard& s = m_pool[i];
		if (!s.active)
			continue;

		s.ageSec += clampedDt;
		bool expired = (s.ageSec >= s.maxLifeSec) || (!s.shell);

		if (!expired && s.shell)
		{
			s.prevXform = s.curXform;
			if (s.shell->isActive())
			{
				Fmatrix xform;
				s.shell->InterpolateGlobalTransform(&xform);
				if (IsFiniteVec(xform.c) && xform.c.y > -5000.0f && xform.c.y < 10000.0f)
					s.curXform = xform;
				else
					expired = true;
			}
		}

		if (expired)
		{
			if (canDestroyPhysics)
			{
				DestroySlotPhysics(s);
				s.verts.clear();
				s.active = false;
				if (m_activeCount > 0u)
					--m_activeCount;
				m_meshDirty = true;
			}
		}
	}

	if (m_activeCount == 0u)
	{
		if (g_pGamePersistent)
			g_pGamePersistent->ClearFractureShards();
		m_meshDirty = false;
		return;
	}

	if (m_meshDirty)
		PublishMeshAndShards();
	else
		PublishShardsOnly();
}

void CMeshFractureManager::PublishMeshAndShards()
{
	if (!g_pGamePersistent)
		return;

	m_publishVertsScratch.clear();
	u32 outShardIdx = 0u;

	for (u32 i = 0; i < kMaxWorldShards && outShardIdx < kMaxWorldShards; ++i)
	{
		SActiveShard& s = m_pool[i];
		if (!s.active || s.verts.empty())
			continue;

		const u32 room = (m_publishVertsScratch.size() < kMaxWorldVertices)
			? (kMaxWorldVertices - static_cast<u32>(m_publishVertsScratch.size()))
			: 0u;
		if (room < s.verts.size())
			continue;

		SFractureShardGPU& gpu = m_publishShardsScratch[outShardIdx];
		FillAffineRows(s.curXform,  gpu.row0,     gpu.row1,     gpu.row2);
		FillAffineRows(s.prevXform, gpu.prevRow0, gpu.prevRow1, gpu.prevRow2);

		const float rem = std::max(s.maxLifeSec - s.ageSec, 0.0f);
		const float fadeT = (rem < kFadeDurationSec) ? clampr(rem / kFadeDurationSec, 0.0f, 1.0f) : 1.0f;
		const float fadeScale = fadeT * fadeT * (3.0f - 2.0f * fadeT);
		gpu.params.set(fadeScale, s.metallic, s.roughness, 1.0f);

		const size_t baseOfs = m_publishVertsScratch.size();
		m_publishVertsScratch.insert(m_publishVertsScratch.end(), s.verts.begin(), s.verts.end());
		for (size_t v = baseOfs; v < m_publishVertsScratch.size(); ++v)
			m_publishVertsScratch[v].shardIdx = outShardIdx;

		++outShardIdx;
	}

	if (outShardIdx == 0u || m_publishVertsScratch.empty())
	{
		g_pGamePersistent->ClearFractureShards();
	}
	else
	{
		g_pGamePersistent->PublishFractureMeshAndShards(
			m_publishVertsScratch.data(),
			static_cast<u32>(m_publishVertsScratch.size()),
			m_publishShardsScratch,
			outShardIdx);
	}
	m_meshDirty = false;
}

void CMeshFractureManager::PublishShardsOnly()
{
	if (!g_pGamePersistent)
		return;

	u32 outShardIdx = 0u;
	u32 totalVerts = 0u;

	for (u32 i = 0; i < kMaxWorldShards && outShardIdx < kMaxWorldShards; ++i)
	{
		SActiveShard& s = m_pool[i];
		if (!s.active || s.verts.empty())
			continue;

		if (totalVerts + static_cast<u32>(s.verts.size()) > kMaxWorldVertices)
			continue;
		totalVerts += static_cast<u32>(s.verts.size());

		SFractureShardGPU& gpu = m_publishShardsScratch[outShardIdx];
		FillAffineRows(s.curXform,  gpu.row0,     gpu.row1,     gpu.row2);
		FillAffineRows(s.prevXform, gpu.prevRow0, gpu.prevRow1, gpu.prevRow2);

		const float rem = std::max(s.maxLifeSec - s.ageSec, 0.0f);
		const float fadeT = (rem < kFadeDurationSec) ? clampr(rem / kFadeDurationSec, 0.0f, 1.0f) : 1.0f;
		const float fadeScale = fadeT * fadeT * (3.0f - 2.0f * fadeT);
		gpu.params.set(fadeScale, s.metallic, s.roughness, 1.0f);

		++outShardIdx;
	}

	g_pGamePersistent->PublishFractureShardsOnly(m_publishShardsScratch, outShardIdx);
}

void CMeshFractureManager::Clear()
{
	for (u32 i = 0; i < kMaxWorldShards; ++i)
	{
		DestroySlotPhysics(m_pool[i]);
		m_pool[i].verts.clear();
		m_pool[i].verts.shrink_to_fit();
		m_pool[i].active = false;
		m_pool[i].ageSec = 0.0f;
		m_pool[i].spawnSeq = 0;
	}
	DrainPendingDestroyShells();
	m_activeCount = 0u;
	m_meshDirty   = false;
	m_publishVertsScratch.clear();
	m_publishVertsScratch.shrink_to_fit();

	if (g_pGamePersistent)
		g_pGamePersistent->ClearFractureShards();
}
