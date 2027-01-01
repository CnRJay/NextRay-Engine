#pragma once

#if defined(USE_DX11) || defined(USE_DX12)

#include <d3dcompiler.h>
#include <cctype>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

// ============================================================================
// Automatic Zero-Mod-Breakage Tree Vertex Shader Instancing Instrumentor
// ============================================================================
// Instruments any vanilla or mod-overridden deffer_tree* / shadow_direct_tree*
// vertex shader at compile time (and caches the resulting DXBC in the unified
// shader cache) so per-tree m_xform / m_xform_v / c_scale / c_bias / c_sun are
// fetched from StructuredBuffer<_TreeInstanceGPU> at VS slot t4 via SV_InstanceID.
//
// Uses file-scope `static` thread-private variables initialized at the top of
// main() and rewrites references across ALL function bodies (including helper
// functions such as SSS 24 / Atmospherics `ssfx_wind_tree_trunk()` in
// `screenspace_wind.h`), leaving the original global `uniform` declarations
// unreferenced so FXC dead-strips them cleanly.
//
// Preserves 100% of mod shader logic (Enhanced Shaders, SSS 24, Atmospherics,
// custom wind, interactive bush bending, motion vectors, TAA jitter, flora
// variation). If any exotic shader cannot be safely instrumented, returns false
// so the shader compiles unmodified and renders via the classic FTreeVisual path.

namespace xrTreeInstancing
{
	static constexpr u32 kTreeInstancingAbiVersion = 2u;
	static constexpr const char* kTreeInstancingAbiVersionStr = "2";
	static constexpr u32 kTreeInstanceSrvSlot = 4u;
	static constexpr u32 kTreeInstanceStride = 64u;

	struct STreeInstanceGPU
	{
		Fvector4 m0;       // transposed xform row 0: (xform._11, _21, _31, _41)
		Fvector4 m1;       // transposed xform row 1: (xform._12, _22, _32, _42)
		Fvector4 m2;       // transposed xform row 2: (xform._13, _23, _33, _43)
		Fvector4 lighting; // x = s*c_scale.hemi, y = s*c_bias.hemi, z = s*c_scale.sun, w = s*c_bias.sun
	};
	static_assert(sizeof(STreeInstanceGPU) == kTreeInstanceStride, "STreeInstanceGPU must be 64 bytes");

	struct STreeBoundsGPU
	{
		Fvector center;    // world-space bounding sphere center
		float   radius;    // conservative world-space bounding sphere radius
	};
	static_assert(sizeof(STreeBoundsGPU) == 16u, "STreeBoundsGPU must be 16 bytes");

	struct STreeBucketMetaGPU
	{
		u32 srcBase;
		u32 srcCount;
		u32 dstBase;
		u32 indexCount;
		u32 startIndex;
		u32 baseVertex;
		u32 pad0;
		u32 pad1;
	};
	static_assert(sizeof(STreeBucketMetaGPU) == 32u, "STreeBucketMetaGPU must be 32 bytes");

	inline bool IsIdentStart(char c)
	{
		return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
	}

	inline bool IsIdentChar(char c)
	{
		return IsIdentStart(c) || (c >= '0' && c <= '9');
	}

	inline bool StartsWithNoCase(std::string_view s, std::string_view prefix)
	{
		if (s.size() < prefix.size())
			return false;
		for (size_t i = 0; i < prefix.size(); ++i)
		{
			if (std::tolower(static_cast<unsigned char>(s[i])) != std::tolower(static_cast<unsigned char>(prefix[i])))
				return false;
		}
		return true;
	}

	inline bool HasTreeInstancingDefine(const D3D_SHADER_MACRO* defines)
	{
		if (!defines)
			return false;
		for (const D3D_SHADER_MACRO* m = defines; m->Name != nullptr; ++m)
		{
			if (_stricmp(m->Name, "TREE_INSTANCING") == 0)
				return m->Definition != nullptr && m->Definition[0] != '\0' && strcmp(m->Definition, "0") != 0;
		}
		return false;
	}

	inline bool IsTreeInstancingCandidateVS(LPCSTR shaderName, LPCSTR target)
	{
		if (!shaderName || !shaderName[0] || !target || (target[0] != 'v' && target[0] != 'V'))
			return false;

		std::string_view sv(shaderName);
		const size_t slash = sv.find_last_of("\\/");
		if (slash != std::string_view::npos)
			sv = sv.substr(slash + 1);

		return StartsWithNoCase(sv, "deffer_tree") || StartsWithNoCase(sv, "shadow_direct_tree");
	}

	inline size_t SkipWsAndNoise(std::string_view s, size_t i)
	{
		const size_t n = s.size();
		while (i < n)
		{
			const char c = s[i];
			if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
			{
				++i;
			}
			else if (c == '/' && i + 1 < n && s[i + 1] == '/')
			{
				i += 2;
				while (i < n && s[i] != '\n') ++i;
			}
			else if (c == '/' && i + 1 < n && s[i + 1] == '*')
			{
				i += 2;
				while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) ++i;
				i = (i + 1 < n) ? (i + 2) : n;
			}
			else if (c == '#')
			{
				while (i < n && s[i] != '\n') ++i;
			}
			else
			{
				break;
			}
		}
		return i;
	}

	inline bool TryInstrumentTreeVS(
		const void* srcData,
		size_t srcLen,
		LPCSTR shaderName,
		const D3D_SHADER_MACRO* defines,
		ID3DInclude* includer,
		LPCSTR entryPoint,
		LPCSTR target,
		std::string& outInstrumented)
	{
		outInstrumented.clear();
		if (!srcData || srcLen == 0 || !entryPoint || !entryPoint[0])
			return false;
		if (!HasTreeInstancingDefine(defines) || !IsTreeInstancingCandidateVS(shaderName, target))
			return false;

		ID3DBlob* ppBlob = nullptr;
		ID3DBlob* ppErr = nullptr;
		const HRESULT hr = D3DPreprocess(
			srcData,
			srcLen,
			"",
			defines,
			includer,
			&ppBlob,
			&ppErr);
		if (ppErr) ppErr->Release();
		if (FAILED(hr) || !ppBlob || !ppBlob->GetBufferPointer() || ppBlob->GetBufferSize() == 0)
		{
			if (ppBlob) ppBlob->Release();
			return false;
		}

		const char* ppPtr = static_cast<const char*>(ppBlob->GetBufferPointer());
		size_t ppLen = ppBlob->GetBufferSize();
		while (ppLen > 0 && ppPtr[ppLen - 1] == '\0')
			--ppLen;
		const std::string_view text(ppPtr, ppLen);
		const std::string_view entry(entryPoint);

		enum class EBraceKind : u8
		{
			FunctionBody = 0,
			CBuffer      = 1,
			StructOrType = 2,
			Other        = 3
		};

		struct SRewrite
		{
			size_t pos;
			size_t len;
			const char* replacement;
		};

		std::vector<EBraceKind> braceStack;
		braceStack.reserve(16);

		auto inCBuffer = [&]() -> bool
		{
			return !braceStack.empty() && braceStack.back() == EBraceKind::CBuffer;
		};
		auto inFunctionBody = [&]() -> bool
		{
			for (EBraceKind k : braceStack)
			{
				if (k == EBraceKind::FunctionBody)
					return true;
				if (k == EBraceKind::CBuffer || k == EBraceKind::StructOrType)
					return false;
			}
			return false;
		};

		size_t mainParamOpen = std::string_view::npos;
		size_t mainParamClose = std::string_view::npos;
		size_t mainBodyOpen = std::string_view::npos;
		int mainCount = 0;
		bool hasMVDecl = false;

		bool usesXform = false;
		bool usesXformV = false;
		bool usesCScale = false;
		bool usesCBias = false;
		bool usesCSun = false;

		// Track pending block keyword at top level (cbuffer/tbuffer/struct/class/interface/technique)
		EBraceKind pendingTopBlock = EBraceKind::Other;
		int parenDepth = 0;
		bool sawParenAtTopLevel = false;

		std::vector<SRewrite> rewrites;
		rewrites.reserve(64);

		for (size_t i = 0; i < ppLen; )
		{
			const char c = text[i];
			if (c == '#')
			{
				while (i < ppLen && text[i] != '\n') ++i;
				continue;
			}
			if (c == '/' && i + 1 < ppLen && text[i + 1] == '/')
			{
				i += 2;
				while (i < ppLen && text[i] != '\n') ++i;
				continue;
			}
			if (c == '/' && i + 1 < ppLen && text[i + 1] == '*')
			{
				i += 2;
				while (i + 1 < ppLen && !(text[i] == '*' && text[i + 1] == '/')) ++i;
				i = (i + 1 < ppLen) ? (i + 2) : ppLen;
				continue;
			}
			if (c == '"' || c == '\'')
			{
				const char q = c;
				++i;
				while (i < ppLen && text[i] != q)
				{
					if (text[i] == '\\' && i + 1 < ppLen) ++i;
					++i;
				}
				if (i < ppLen) ++i;
				continue;
			}
			if (c == '(')
			{
				++parenDepth;
				if (braceStack.empty())
					sawParenAtTopLevel = true;
				++i;
				continue;
			}
			if (c == ')')
			{
				if (parenDepth > 0) --parenDepth;
				++i;
				continue;
			}
			if (c == ';')
			{
				if (braceStack.empty())
				{
					pendingTopBlock = EBraceKind::Other;
					sawParenAtTopLevel = false;
				}
				++i;
				continue;
			}
			if (c == '{')
			{
				EBraceKind kind = EBraceKind::Other;
				if (braceStack.empty())
				{
					if (pendingTopBlock == EBraceKind::CBuffer || pendingTopBlock == EBraceKind::StructOrType)
						kind = pendingTopBlock;
					else if (sawParenAtTopLevel)
						kind = EBraceKind::FunctionBody;
					pendingTopBlock = EBraceKind::Other;
					sawParenAtTopLevel = false;
				}
				else
				{
					kind = braceStack.back();
				}
				braceStack.push_back(kind);
				++i;
				continue;
			}
			if (c == '}')
			{
				if (!braceStack.empty())
					braceStack.pop_back();
				++i;
				continue;
			}

			if (IsIdentStart(c))
			{
				const size_t start = i++;
				while (i < ppLen && IsIdentChar(text[i])) ++i;
				const std::string_view ident = text.substr(start, i - start);

				if (ident == "SV_InstanceID" || ident == "tree_instances" || ident == "tree_instance_base" ||
					ident == "_ti_m_xform" || ident == "_ti_m_xform_v")
				{
					ppBlob->Release();
					return false;
				}

				if (braceStack.empty())
				{
					if (ident == "cbuffer" || ident == "tbuffer")
						pendingTopBlock = EBraceKind::CBuffer;
					else if (ident == "struct" || ident == "class" || ident == "interface" ||
						ident == "technique" || ident == "technique10" || ident == "technique11")
						pendingTopBlock = EBraceKind::StructOrType;

					if (ident == "m_V")
						hasMVDecl = true;

					// Reject if a non-main function declares a parameter with the same name as a tree uniform
					if (parenDepth > 0 && (ident == "m_xform" || ident == "m_xform_v" ||
						ident == "c_scale" || ident == "c_bias" || ident == "c_sun"))
					{
						ppBlob->Release();
						return false;
					}

					if (parenDepth == 0 && ident == entry)
					{
						const size_t afterName = SkipWsAndNoise(text, i);
						if (afterName < ppLen && text[afterName] == '(')
						{
							int pDepth = 0;
							size_t p = afterName;
							for (; p < ppLen; ++p)
							{
								if (text[p] == '(') ++pDepth;
								else if (text[p] == ')')
								{
									--pDepth;
									if (pDepth == 0) break;
								}
							}
							if (p < ppLen && text[p] == ')')
							{
								size_t q = SkipWsAndNoise(text, p + 1);
								if (q < ppLen && text[q] == ':')
								{
									q = SkipWsAndNoise(text, q + 1);
									while (q < ppLen && IsIdentChar(text[q])) ++q;
									q = SkipWsAndNoise(text, q);
								}
								if (q < ppLen && text[q] == '{')
								{
									++mainCount;
									mainParamOpen = afterName;
									mainParamClose = p;
									mainBodyOpen = q;
									pendingTopBlock = EBraceKind::Other;
									sawParenAtTopLevel = false;
									braceStack.push_back(EBraceKind::FunctionBody);
									i = q + 1;
									continue;
								}
							}
						}
					}
					continue;
				}

				// Inside cbuffer/tbuffer: record m_V declaration (e.g. `cbuffer static_globals { uniform float3x4 m_V; }`)
				if (inCBuffer())
				{
					if (ident == "m_V")
						hasMVDecl = true;
					continue;
				}

				// Inside any function body (main() or helper functions like ssfx_wind_tree_trunk()):
				if (inFunctionBody())
				{
					const bool isTreeUniform = (ident == "m_xform" || ident == "m_xform_v" ||
						ident == "c_scale" || ident == "c_bias" || ident == "c_sun");
					if (!isTreeUniform)
						continue;

					// Ignore struct member access like foo.c_scale
					size_t prev = start;
					while (prev > 0 && (text[prev - 1] == ' ' || text[prev - 1] == '\t')) --prev;
					if (prev > 0 && text[prev - 1] == '.')
						continue;

					if (ident == "m_xform")
					{
						usesXform = true;
						rewrites.push_back({ start, ident.size(), "_ti_m_xform" });
					}
					else if (ident == "m_xform_v")
					{
						usesXformV = true;
						rewrites.push_back({ start, ident.size(), "_ti_m_xform_v" });
					}
					else if (ident == "c_sun")
					{
						usesCSun = true;
						rewrites.push_back({ start, ident.size(), "_ti_c_sun" });
					}
					else if (ident == "c_scale" || ident == "c_bias")
					{
						// Verify only .w / .a channel is accessed (R3/R4/R5 deferred trees only store hemi in .w)
						const size_t dotPos = SkipWsAndNoise(text, i);
						if (dotPos >= ppLen || text[dotPos] != '.')
						{
							ppBlob->Release();
							return false;
						}
						const size_t swStart = SkipWsAndNoise(text, dotPos + 1);
						size_t swEnd = swStart;
						while (swEnd < ppLen && IsIdentChar(text[swEnd])) ++swEnd;
						if (swEnd == swStart)
						{
							ppBlob->Release();
							return false;
						}
						for (size_t k = swStart; k < swEnd; ++k)
						{
							if (text[k] != 'w' && text[k] != 'a')
							{
								ppBlob->Release();
								return false;
							}
						}

						if (ident == "c_scale")
						{
							usesCScale = true;
							rewrites.push_back({ start, ident.size(), "_ti_c_scale" });
						}
						else
						{
							usesCBias = true;
							rewrites.push_back({ start, ident.size(), "_ti_c_bias" });
						}
					}
				}
				continue;
			}
			++i;
		}

		if (mainCount != 1 || mainParamOpen == std::string_view::npos ||
			mainParamClose == std::string_view::npos || mainBodyOpen == std::string_view::npos ||
			!usesXform || (usesXformV && !hasMVDecl))
		{
			ppBlob->Release();
			return false;
		}

		// Determine if main parameter list is empty or "void"
		std::string_view rawParams = text.substr(mainParamOpen + 1, mainParamClose - (mainParamOpen + 1));
		size_t pFirst = SkipWsAndNoise(rawParams, 0);
		size_t pLast = rawParams.size();
		while (pLast > pFirst && (rawParams[pLast - 1] == ' ' || rawParams[pLast - 1] == '\t' || rawParams[pLast - 1] == '\r' || rawParams[pLast - 1] == '\n'))
			--pLast;
		const std::string_view trimmedParams = rawParams.substr(pFirst, pLast - pFirst);
		const bool emptyParams = trimmedParams.empty() || trimmedParams == "void";

		// Build file-scope header (StructuredBuffer at t4 + thread-private static mirrors)
		std::string header =
			"struct _TreeInstanceGPU {\n"
			"    float4 m0;\n"
			"    float4 m1;\n"
			"    float4 m2;\n"
			"    float4 lighting;\n"
			"};\n"
			"StructuredBuffer<_TreeInstanceGPU> tree_instances : register(t4);\n"
			"uniform float4 tree_instance_base;\n"
			"static float3x4 _ti_m_xform;\n";
		if (usesXformV) header += "static float3x4 _ti_m_xform_v;\n";
		if (usesCScale) header += "static float4   _ti_c_scale;\n";
		if (usesCBias)  header += "static float4   _ti_c_bias;\n";
		if (usesCSun)   header += "static float2   _ti_c_sun;\n";
		header += "\n";

		std::string bodyPrelude =
			"\n    _TreeInstanceGPU _ti = tree_instances[uint(tree_instance_base.x) + _ti_id];\n"
			"    _ti_m_xform = float3x4(_ti.m0, _ti.m1, _ti.m2);\n";

		if (usesXformV)
		{
			bodyPrelude +=
				"    float3x3 _ti_xv3 = mul((float3x3)m_V, (float3x3)_ti_m_xform);\n"
				"    float3 _ti_xvt = mul(m_V, float4(_ti_m_xform._14, _ti_m_xform._24, _ti_m_xform._34, 1.0f)).xyz;\n"
				"    _ti_m_xform_v = float3x4(float4(_ti_xv3[0], _ti_xvt.x), float4(_ti_xv3[1], _ti_xvt.y), float4(_ti_xv3[2], _ti_xvt.z));\n";
		}
		if (usesCScale)
			bodyPrelude += "    _ti_c_scale = float4(0.0f, 0.0f, 0.0f, _ti.lighting.x);\n";
		if (usesCBias)
			bodyPrelude += "    _ti_c_bias = float4(0.0f, 0.0f, 0.0f, _ti.lighting.y);\n";
		if (usesCSun)
			bodyPrelude += "    _ti_c_sun = _ti.lighting.zw;\n";

		// Emit rewritten source in a single linear pass (rewrites are strictly ordered by pos)
		outInstrumented.reserve(ppLen + header.size() + bodyPrelude.size() + rewrites.size() * 6 + 64);
		outInstrumented.append(header);

		size_t cursor = 0;
		auto emitRangeWithRewrites = [&](size_t rangeEnd, size_t& rwIdx)
		{
			while (rwIdx < rewrites.size() && rewrites[rwIdx].pos < rangeEnd)
			{
				const SRewrite& rw = rewrites[rwIdx++];
				outInstrumented.append(text.data() + cursor, rw.pos - cursor);
				outInstrumented.append(rw.replacement);
				cursor = rw.pos + rw.len;
			}
			if (cursor < rangeEnd)
			{
				outInstrumented.append(text.data() + cursor, rangeEnd - cursor);
				cursor = rangeEnd;
			}
		};

		size_t rwIdx = 0;
		if (emptyParams)
		{
			emitRangeWithRewrites(mainParamOpen + 1, rwIdx);
			outInstrumented.append("uint _ti_id : SV_InstanceID");
			cursor = mainParamClose;
		}
		else
		{
			emitRangeWithRewrites(mainParamClose, rwIdx);
			outInstrumented.append(", uint _ti_id : SV_InstanceID");
		}
		emitRangeWithRewrites(mainBodyOpen + 1, rwIdx);
		outInstrumented.append(bodyPrelude);
		emitRangeWithRewrites(ppLen, rwIdx);

		ppBlob->Release();
		return true;
	}
} // namespace xrTreeInstancing

#endif // USE_DX11 || USE_DX12
