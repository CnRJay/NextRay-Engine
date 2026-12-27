#include "stdafx.h"
#pragma hdrstop

#include "GameFont.h"
#ifndef _EDITOR
#include "Render.h"
#endif
#ifdef _EDITOR
unsigned short int mbhMulti2Wide
( wide_char* WideStr , wide_char* WidePos , const unsigned short int WideStrSize , const char* MultiStr ) {return 0;};
#endif

extern ENGINE_API BOOL g_bRendering;
ENGINE_API Fvector2 g_current_font_scale = {1.0f, 1.0f};

#include "../Include/xrAPI/xrAPI.h"
#include "../Include/xrRender/RenderFactory.h"
#include "../Include/xrRender/FontRender.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

ENGINE_API int ps_r_msdf_fonts = 1;

// =============================================================================
// Mod-Safe Opt-In MSDF GPU Font Support (Chlumsky/msdf-atlas-gen JSON)
// =============================================================================

namespace
{
	// Exact Windows-1251 (CP1251) 0x80..0xFF -> Unicode BMP table (Cyrillic + punctuation)
	static const u16 s_cp1251_to_unicode[128] = {
		// 0x80..0x8F
		0x0402, 0x0403, 0x201A, 0x0453, 0x201E, 0x2026, 0x2020, 0x2021,
		0x20AC, 0x2030, 0x0409, 0x2039, 0x040A, 0x040C, 0x040B, 0x040F,
		// 0x90..0x9F
		0x0452, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
		0x0000, 0x2122, 0x0459, 0x203A, 0x045A, 0x045C, 0x045B, 0x045F,
		// 0xA0..0xAF
		0x00A0, 0x040E, 0x045E, 0x0408, 0x00A4, 0x0490, 0x00A6, 0x00A7,
		0x0401, 0x00A9, 0x0404, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x0407,
		// 0xB0..0xBF
		0x00B0, 0x00B1, 0x0406, 0x0456, 0x0491, 0x00B5, 0x00B6, 0x00B7,
		0x0451, 0x2116, 0x0454, 0x00BB, 0x0458, 0x0405, 0x0455, 0x0457,
		// 0xC0..0xCF (А..П)
		0x0410, 0x0411, 0x0412, 0x0413, 0x0414, 0x0415, 0x0416, 0x0417,
		0x0418, 0x0419, 0x041A, 0x041B, 0x041C, 0x041D, 0x041E, 0x041F,
		// 0xD0..0xDF (Р..Я)
		0x0420, 0x0421, 0x0422, 0x0423, 0x0424, 0x0425, 0x0426, 0x0427,
		0x0428, 0x0429, 0x042A, 0x042B, 0x042C, 0x042D, 0x042E, 0x042F,
		// 0xE0..0xEF (а..п)
		0x0430, 0x0431, 0x0432, 0x0433, 0x0434, 0x0435, 0x0436, 0x0437,
		0x0438, 0x0439, 0x043A, 0x043B, 0x043C, 0x043D, 0x043E, 0x043F,
		// 0xF0..0xFF (р..я)
		0x0440, 0x0441, 0x0442, 0x0443, 0x0444, 0x0445, 0x0446, 0x0447,
		0x0448, 0x0449, 0x044A, 0x044B, 0x044C, 0x044D, 0x044E, 0x044F,
	};

	// Windows-1252 (CP1252) 0x80..0x9F -> Unicode BMP table (0xA0..0xFF is identity Latin-1)
	static const u16 s_cp1252_80_9f[32] = {
		0x20AC, 0x0000, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
		0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x0000, 0x017D, 0x0000,
		0x0000, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
		0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x0000, 0x017E, 0x0178,
	};

	static u32 decode_byte_to_unicode(u8 b, bool isWest)
	{
		if (b < 0x80u)
			return b;
		if (isWest)
			return (b < 0xA0u) ? s_cp1252_80_9f[b - 0x80u] : u32(b);
		return s_cp1251_to_unicode[b - 0x80u];
	}

	static bool is_west_font_prefix()
	{
		if (!pSettings || !pSettings->section_exist("string_table") || !pSettings->line_exist("string_table", "font_prefix"))
			return false;
		LPCSTR prefix = pSettings->r_string("string_table", "font_prefix");
		return prefix && (strstr(prefix, "west") != nullptr);
	}

	static bool renderer_supports_msdf()
	{
		if (!ps_r_msdf_fonts || !RenderFactory)
			return false;
		static const void* s_cachedFactory = nullptr;
		static bool s_cachedSupport = false;
		if (s_cachedFactory != RenderFactory)
		{
			IFontRender* probe = RenderFactory->CreateFontRender();
			s_cachedSupport = (probe != nullptr) && probe->SupportsMsdf();
			if (probe)
				RenderFactory->DestroyFontRender(probe);
			s_cachedFactory = RenderFactory;
		}
		return s_cachedSupport;
	}

	// Validates that the paired .dds (or PNG-in-DDS) exists, is uncompressed linear RGB/RGBA,
	// and matches the atlas dimensions declared in .msdf.json.
	// If an MO2 mod overrides a font .dds with a DXT5/BC3/A8 bitmap atlas without touching .msdf.json,
	// this catches the mismatch cleanly so CGameFont falls back to classic bitmap rendering.
	static bool validate_msdf_texture_file(LPCSTR resolvedBase, u32 expectedW, u32 expectedH)
	{
		string_path fn{};
		if (!FS.exist(fn, "$game_textures$", resolvedBase, ".dds"))
			return false;

		IReader* r = FS.r_open(fn);
		if (!r)
			return false;

		const size_t sz = static_cast<size_t>(r->length());
		const u8* bytes = static_cast<const u8*>(r->pointer());
		bool ok = false;

		if (sz >= 128 && bytes[0] == 'D' && bytes[1] == 'D' && bytes[2] == 'S' && bytes[3] == ' ')
		{
			auto readU32 = [&](size_t off) -> u32
			{
				u32 v = 0;
				memcpy(&v, bytes + off, sizeof(u32));
				return v;
			};
			const u32 hdrSize = readU32(4);
			const u32 height  = readU32(12);
			const u32 width   = readU32(16);
			const u32 pfFlags = readU32(80);
			const u32 fourCC  = readU32(84);
			const u32 rgbBits = readU32(88);
			const u32 rMask   = readU32(92);
			const u32 gMask   = readU32(96);
			const u32 bMask   = readU32(100);

			if (hdrSize == 124 && width == expectedW && height == expectedH)
			{
				constexpr u32 kDdpfFourCC = 0x00000004u;
				constexpr u32 kDdpfRgb    = 0x00000040u;
				constexpr u32 kFourCcDx10 = 0x30315844u; // "DX10"

				if (pfFlags & kDdpfFourCC)
				{
					if (fourCC == kFourCcDx10 && sz >= 148)
					{
						const u32 dxgiFmt = readU32(128);
						// Uncompressed linear RGBA/BGRA/RGBA16 only (rejects *_SRGB, BC1..BC7, A8/R8)
						ok = (dxgiFmt == 28u || // DXGI_FORMAT_R8G8B8A8_UNORM
						      dxgiFmt == 87u || // DXGI_FORMAT_B8G8R8A8_UNORM
						      dxgiFmt == 88u || // DXGI_FORMAT_B8G8R8X8_UNORM
						      dxgiFmt == 11u || // DXGI_FORMAT_R16G16B16A16_UNORM
						      dxgiFmt == 10u);  // DXGI_FORMAT_R16G16B16A16_FLOAT
					}
					else
					{
						// Legacy D3DFMT_A16B16G16R16 (36) or D3DFMT_A16B16G16R16F (113)
						ok = (fourCC == 36u || fourCC == 113u);
					}
				}
				else if (pfFlags & kDdpfRgb)
				{
					if (rgbBits == 32u)
					{
						ok = (rMask == 0x000000FFu && gMask == 0x0000FF00u && bMask == 0x00FF0000u) ||
						     (rMask == 0x00FF0000u && gMask == 0x0000FF00u && bMask == 0x000000FFu);
					}
					else if (rgbBits == 24u)
					{
						ok = true;
					}
				}
			}
		}
		else if (sz >= 26 && bytes[0] == 0x89u && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G' &&
		         bytes[4] == 0x0Du && bytes[5] == 0x0Au && bytes[6] == 0x1Au && bytes[7] == 0x0Au)
		{
			// PNG stored with .dds extension (supported by CDx12Texture WIC fallback)
			const u32 w = (u32(bytes[16]) << 24) | (u32(bytes[17]) << 16) | (u32(bytes[18]) << 8) | u32(bytes[19]);
			const u32 h = (u32(bytes[20]) << 24) | (u32(bytes[21]) << 16) | (u32(bytes[22]) << 8) | u32(bytes[23]);
			const u8 bitDepth = bytes[24];
			const u8 colorType = bytes[25];
			ok = (w == expectedW && h == expectedH && bitDepth == 8 && (colorType == 2 || colorType == 6));
		}

		FS.r_close(r);
		return ok;
	}

	struct SParsedMsdfMeta
	{
		float baseHeight = 0.0f;
		float refHeight = 768.0f;
		bool  multibyte = false;
	};

	// Compact zero-dependency recursive-descent parser for Chlumsky/msdf-atlas-gen JSON
	class CMsdfJsonParser
	{
	public:
		CMsdfJsonParser(const char* data, size_t len) : m_cur(data), m_end(data + len)
		{
			// Skip UTF-8 BOM if present
			if (len >= 3 && u8(data[0]) == 0xEFu && u8(data[1]) == 0xBBu && u8(data[2]) == 0xBFu)
				m_cur += 3;
		}

		bool Parse(SMsdfFontData& outData, SParsedMsdfMeta& outMeta)
		{
			outData.Clear();
			outMeta = {};

			bool hasAtlas = false;
			bool yOriginTop = false;
			bool validType = true;

			struct SRawGlyph
			{
				u32   unicode = 0;
				float advance = 0.0f;
				bool  hasPlane = false;
				bool  hasAtlas = false;
				float pL = 0, pB = 0, pR = 0, pT = 0;
				float aL = 0, aB = 0, aR = 0, aT = 0;
			};
			xr_vector<SRawGlyph> rawGlyphs;

			SkipWs();
			if (!Consume('{'))
				return false;

			SkipWs();
			if (!Peek('}'))
			{
				for (;;)
				{
					string128 key{};
					if (!ParseString(key, sizeof(key)) || !Consume(':'))
						return false;

					if (0 == xr_strcmp(key, "atlas"))
					{
						if (!ParseAtlasObj(outData, outMeta, yOriginTop, validType))
							return false;
						hasAtlas = true;
					}
					else if (0 == xr_strcmp(key, "metrics"))
					{
						if (!ParseMetricsObj(outData, outMeta))
							return false;
					}
					else if (0 == xr_strcmp(key, "glyphs"))
					{
						if (!ParseGlyphsArray(rawGlyphs))
							return false;
					}
					else if (0 == xr_strcmp(key, "kerning"))
					{
						if (!ParseKerningArray(outData.kerning))
							return false;
					}
					else
					{
						if (!SkipValue(0))
							return false;
					}

					SkipWs();
					if (Consume(','))
						continue;
					if (Consume('}'))
						break;
					return false;
				}
			}
			else
			{
				++m_cur;
			}

			if (!hasAtlas || !validType || rawGlyphs.empty())
				return false;
			if (!std::isfinite(outData.atlasWidth) || !std::isfinite(outData.atlasHeight) ||
			    outData.atlasWidth < 16.0f || outData.atlasWidth > 16384.0f ||
			    outData.atlasHeight < 16.0f || outData.atlasHeight > 16384.0f)
				return false;
			if (!std::isfinite(outData.pxRange) || outData.pxRange <= 0.0f || outData.pxRange > 128.0f)
				outData.pxRange = 4.0f;
			if (!std::isfinite(outData.atlasSize) || outData.atlasSize <= 0.0f)
				outData.atlasSize = 32.0f;
			if (!std::isfinite(outData.lineHeight) || outData.lineHeight <= 0.0f)
				outData.lineHeight = 1.2f;
			if (!std::isfinite(outData.ascender) || outData.ascender <= 0.0f)
				outData.ascender = outData.lineHeight * 0.8f;
			if (!std::isfinite(outData.descender))
				outData.descender = outData.ascender - outData.lineHeight;

			const float glyphSpan = outData.ascender - outData.descender;
			const float extraLeading = std::max(0.0f, outData.lineHeight - glyphSpan);
			outData.baselineOffsetEm = outData.ascender + 0.5f * extraLeading;

			const float invW = 1.0f / outData.atlasWidth;
			const float invH = 1.0f / outData.atlasHeight;

			outData.glyphs.reserve(rawGlyphs.size() + 1);
			outData.unicodeMap.reserve(rawGlyphs.size() + 1);

			for (const SRawGlyph& rg : rawGlyphs)
			{
				if (!std::isfinite(rg.advance))
					continue;
				SMsdfGlyph g{};
				g.unicode = rg.unicode;
				g.advance = std::max(0.0f, rg.advance);

				if (rg.hasPlane && rg.hasAtlas &&
				    std::isfinite(rg.pL) && std::isfinite(rg.pB) && std::isfinite(rg.pR) && std::isfinite(rg.pT) &&
				    std::isfinite(rg.aL) && std::isfinite(rg.aB) && std::isfinite(rg.aR) && std::isfinite(rg.aT))
				{
					g.planeLeft  = rg.pL;
					g.planeRight = rg.pR;
					if (yOriginTop)
					{
						// msdf-atlas-gen -yorigin top: planeBounds Y points downward (top <= bottom)
						g.planeTop    = -rg.pT;
						g.planeBottom = -rg.pB;
						g.uvLeft      = rg.aL * invW;
						g.uvRight     = rg.aR * invW;
						g.uvTop       = rg.aT * invH;
						g.uvBottom    = rg.aB * invH;
					}
					else
					{
						// msdf-atlas-gen default -yorigin bottom: Y points upward (bottom <= top)
						g.planeTop    = rg.pT;
						g.planeBottom = rg.pB;
						g.uvLeft      = rg.aL * invW;
						g.uvRight     = rg.aR * invW;
						g.uvTop       = 1.0f - (rg.aT * invH);
						g.uvBottom    = 1.0f - (rg.aB * invH);
					}

					if (g.planeRight > g.planeLeft && g.planeTop > g.planeBottom &&
					    g.uvRight > g.uvLeft && g.uvBottom > g.uvTop)
					{
						g.hasQuad = true;
					}
				}

				const int idx = static_cast<int>(outData.glyphs.size());
				outData.glyphs.push_back(g);
				outData.unicodeMap.push_back({ g.unicode, idx });
			}

			if (outData.glyphs.empty())
				return false;

			std::sort(outData.unicodeMap.begin(), outData.unicodeMap.end(),
				[](const SMsdfFontData::SUnicodeEntry& a, const SMsdfFontData::SUnicodeEntry& b)
				{
					return a.unicode < b.unicode;
				});

			if (!outData.kerning.empty())
			{
				std::sort(outData.kerning.begin(), outData.kerning.end(),
					[](const SMsdfFontData::SKerningEntry& a, const SMsdfFontData::SKerningEntry& b)
					{
						return a.pairKey < b.pairKey;
					});
			}

			// Synthesize space (U+0020) if the atlas generator omitted whitespace
			if (!outData.FindByUnicode(0x0020u))
			{
				SMsdfGlyph sp{};
				sp.unicode = 0x0020u;
				sp.advance = 0.25f;
				sp.hasQuad = false;
				const int idx = static_cast<int>(outData.glyphs.size());
				outData.glyphs.push_back(sp);
				outData.unicodeMap.push_back({ sp.unicode, idx });
				std::sort(outData.unicodeMap.begin(), outData.unicodeMap.end(),
					[](const SMsdfFontData::SUnicodeEntry& a, const SMsdfFontData::SUnicodeEntry& b)
					{
						return a.unicode < b.unicode;
					});
			}

			// Pick fallback glyph for unmapped printable codepoints ('?' -> U+FFFD -> space -> first)
			auto findIdx = [&](u32 cp) -> int
			{
				const auto it = std::lower_bound(outData.unicodeMap.begin(), outData.unicodeMap.end(), cp,
					[](const SMsdfFontData::SUnicodeEntry& e, u32 val) { return e.unicode < val; });
				return (it != outData.unicodeMap.end() && it->unicode == cp) ? it->index : -1;
			};

			outData.fallbackGlyph = findIdx(u32('?'));
			if (outData.fallbackGlyph < 0) outData.fallbackGlyph = findIdx(0xFFFDu);
			if (outData.fallbackGlyph < 0) outData.fallbackGlyph = findIdx(0x0020u);
			if (outData.fallbackGlyph < 0) outData.fallbackGlyph = 0;

			// Build O(1) single-byte lookup table (CP1251 default, CP1252 when font_prefix contains "west")
			outData.isWestCodepage = is_west_font_prefix();
			for (u32 b = 0; b < 256u; ++b)
			{
				const u32 cp = decode_byte_to_unicode(static_cast<u8>(b), outData.isWestCodepage);
				outData.byteToGlyph[b] = (cp != 0u) ? findIdx(cp) : -1;
			}

			return true;
		}

	private:
		const char* m_cur;
		const char* m_end;

		void SkipWs()
		{
			while (m_cur < m_end)
			{
				const char c = *m_cur;
				if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
					++m_cur;
				else
					break;
			}
		}

		bool Peek(char ch) const { return m_cur < m_end && *m_cur == ch; }

		bool Consume(char ch)
		{
			SkipWs();
			if (m_cur < m_end && *m_cur == ch)
			{
				++m_cur;
				return true;
			}
			return false;
		}

		bool ParseString(char* dst, size_t dstSize)
		{
			SkipWs();
			if (m_cur >= m_end || *m_cur != '"')
				return false;
			++m_cur;

			size_t outLen = 0;
			while (m_cur < m_end)
			{
				char c = *m_cur++;
				if (c == '"')
				{
					if (dst && dstSize > 0)
						dst[outLen] = '\0';
					return true;
				}
				if (c == '\\')
				{
					if (m_cur >= m_end)
						return false;
					const char esc = *m_cur++;
					if (esc == 'u')
					{
						if (m_end - m_cur < 4)
							return false;
						m_cur += 4;
						c = '?';
					}
					else
					{
						switch (esc)
						{
						case '"':  c = '"';  break;
						case '\\': c = '\\'; break;
						case '/':  c = '/';  break;
						case 'b':  c = '\b'; break;
						case 'f':  c = '\f'; break;
						case 'n':  c = '\n'; break;
						case 'r':  c = '\r'; break;
						case 't':  c = '\t'; break;
						default:   c = esc;  break;
						}
					}
				}
				if (dst && outLen + 1 < dstSize)
					dst[outLen++] = c;
			}
			return false;
		}

		bool ParseNumber(double& outVal)
		{
			SkipWs();
			if (m_cur >= m_end)
				return false;
			const char* start = m_cur;
			if (*m_cur == '-') ++m_cur;
			bool hasDigit = false;
			while (m_cur < m_end && *m_cur >= '0' && *m_cur <= '9') { hasDigit = true; ++m_cur; }
			if (m_cur < m_end && *m_cur == '.')
			{
				++m_cur;
				while (m_cur < m_end && *m_cur >= '0' && *m_cur <= '9') { hasDigit = true; ++m_cur; }
			}
			if (!hasDigit)
				return false;
			if (m_cur < m_end && (*m_cur == 'e' || *m_cur == 'E'))
			{
				++m_cur;
				if (m_cur < m_end && (*m_cur == '+' || *m_cur == '-')) ++m_cur;
				bool expDigit = false;
				while (m_cur < m_end && *m_cur >= '0' && *m_cur <= '9') { expDigit = true; ++m_cur; }
				if (!expDigit)
					return false;
			}
			char buf[64]{};
			const size_t n = std::min<size_t>(static_cast<size_t>(m_cur - start), sizeof(buf) - 1);
			memcpy(buf, start, n);
			buf[n] = '\0';
			outVal = strtod(buf, nullptr);
			return true;
		}

		bool ParseBool(bool& outVal)
		{
			SkipWs();
			if (m_end - m_cur >= 4 && memcmp(m_cur, "true", 4) == 0)
			{
				m_cur += 4;
				outVal = true;
				return true;
			}
			if (m_end - m_cur >= 5 && memcmp(m_cur, "false", 5) == 0)
			{
				m_cur += 5;
				outVal = false;
				return true;
			}
			return false;
		}

		bool SkipValue(int depth)
		{
			if (depth > 32)
				return false;
			SkipWs();
			if (m_cur >= m_end)
				return false;

			const char c = *m_cur;
			if (c == '"')
				return ParseString(nullptr, 0);
			if (c == '{')
			{
				++m_cur;
				SkipWs();
				if (Consume('}'))
					return true;
				for (;;)
				{
					if (!ParseString(nullptr, 0) || !Consume(':') || !SkipValue(depth + 1))
						return false;
					SkipWs();
					if (Consume(','))
						continue;
					return Consume('}');
				}
			}
			if (c == '[')
			{
				++m_cur;
				SkipWs();
				if (Consume(']'))
					return true;
				for (;;)
				{
					if (!SkipValue(depth + 1))
						return false;
					SkipWs();
					if (Consume(','))
						continue;
					return Consume(']');
				}
			}
			if (c == 't' && m_end - m_cur >= 4 && memcmp(m_cur, "true", 4) == 0) { m_cur += 4; return true; }
			if (c == 'f' && m_end - m_cur >= 5 && memcmp(m_cur, "false", 5) == 0) { m_cur += 5; return true; }
			if (c == 'n' && m_end - m_cur >= 4 && memcmp(m_cur, "null", 4) == 0) { m_cur += 4; return true; }
			double dummy = 0.0;
			return ParseNumber(dummy);
		}

		bool ParseBoundsObj(float& l, float& b, float& r, float& t)
		{
			if (!Consume('{'))
				return false;
			SkipWs();
			if (Consume('}'))
				return true;
			for (;;)
			{
				string64 key{};
				if (!ParseString(key, sizeof(key)) || !Consume(':'))
					return false;
				double val = 0.0;
				if (0 == xr_strcmp(key, "left"))        { if (!ParseNumber(val)) return false; l = float(val); }
				else if (0 == xr_strcmp(key, "bottom")) { if (!ParseNumber(val)) return false; b = float(val); }
				else if (0 == xr_strcmp(key, "right"))  { if (!ParseNumber(val)) return false; r = float(val); }
				else if (0 == xr_strcmp(key, "top"))    { if (!ParseNumber(val)) return false; t = float(val); }
				else if (!SkipValue(1)) return false;

				SkipWs();
				if (Consume(','))
					continue;
				return Consume('}');
			}
		}

		bool ParseAtlasObj(SMsdfFontData& outData, SParsedMsdfMeta& outMeta, bool& yOriginTop, bool& validType)
		{
			if (!Consume('{'))
				return false;
			SkipWs();
			if (Consume('}'))
				return true;
			for (;;)
			{
				string64 key{};
				if (!ParseString(key, sizeof(key)) || !Consume(':'))
					return false;
				double num = 0.0;
				string64 str{};
				bool bv = false;

				if (0 == xr_strcmp(key, "type"))
				{
					if (!ParseString(str, sizeof(str))) return false;
					if (0 == _stricmp(str, "mtsdf"))
					{
						outData.isMtsdf = true;
						validType = true;
					}
					else if (0 == _stricmp(str, "msdf"))
					{
						outData.isMtsdf = false;
						validType = true;
					}
					else
					{
						// Reject single-channel ("sdf"/"psdf") and non-SDF ("hardmask"/"softmask") atlas types
						validType = false;
					}
				}
				else if (0 == xr_strcmp(key, "distanceRange"))
				{
					if (!ParseNumber(num)) return false;
					outData.pxRange = float(num);
				}
				else if (0 == xr_strcmp(key, "size"))
				{
					if (!ParseNumber(num)) return false;
					outData.atlasSize = float(num);
				}
				else if (0 == xr_strcmp(key, "width"))
				{
					if (!ParseNumber(num)) return false;
					outData.atlasWidth = float(num);
				}
				else if (0 == xr_strcmp(key, "height"))
				{
					if (!ParseNumber(num)) return false;
					outData.atlasHeight = float(num);
				}
				else if (0 == xr_strcmp(key, "yOrigin"))
				{
					if (!ParseString(str, sizeof(str))) return false;
					yOriginTop = (0 == _stricmp(str, "top"));
				}
				else if (0 == xr_strcmp(key, "baseHeight"))
				{
					if (!ParseNumber(num)) return false;
					outMeta.baseHeight = float(num);
				}
				else if (0 == xr_strcmp(key, "referenceHeight"))
				{
					if (!ParseNumber(num)) return false;
					if (num > 0.0) outMeta.refHeight = float(num);
				}
				else if (0 == xr_strcmp(key, "multibyte"))
				{
					if (!ParseBool(bv)) return false;
					outMeta.multibyte = bv;
				}
				else if (!SkipValue(1))
				{
					return false;
				}

				SkipWs();
				if (Consume(','))
					continue;
				return Consume('}');
			}
		}

		bool ParseMetricsObj(SMsdfFontData& outData, SParsedMsdfMeta& outMeta)
		{
			if (!Consume('{'))
				return false;
			SkipWs();
			if (Consume('}'))
				return true;
			for (;;)
			{
				string64 key{};
				if (!ParseString(key, sizeof(key)) || !Consume(':'))
					return false;
				double num = 0.0;
				if (0 == xr_strcmp(key, "lineHeight"))
				{
					if (!ParseNumber(num)) return false;
					outData.lineHeight = float(num);
				}
				else if (0 == xr_strcmp(key, "ascender"))
				{
					if (!ParseNumber(num)) return false;
					outData.ascender = float(num);
				}
				else if (0 == xr_strcmp(key, "descender"))
				{
					if (!ParseNumber(num)) return false;
					outData.descender = float(num);
				}
				else if (0 == xr_strcmp(key, "baseHeight"))
				{
					if (!ParseNumber(num)) return false;
					outMeta.baseHeight = float(num);
				}
				else if (0 == xr_strcmp(key, "referenceHeight"))
				{
					if (!ParseNumber(num)) return false;
					if (num > 0.0) outMeta.refHeight = float(num);
				}
				else if (!SkipValue(1))
				{
					return false;
				}

				SkipWs();
				if (Consume(','))
					continue;
				return Consume('}');
			}
		}

		template <typename RawGlyphVec>
		bool ParseGlyphsArray(RawGlyphVec& outGlyphs)
		{
			if (!Consume('['))
				return false;
			SkipWs();
			if (Consume(']'))
				return true;
			for (;;)
			{
				if (!Consume('{'))
					return false;
				typename RawGlyphVec::value_type rg{};
				bool hasUnicode = false;
				SkipWs();
				if (!Consume('}'))
				{
					for (;;)
					{
						string64 key{};
						if (!ParseString(key, sizeof(key)) || !Consume(':'))
							return false;
						double num = 0.0;
						if (0 == xr_strcmp(key, "unicode"))
						{
							if (!ParseNumber(num)) return false;
							if (num >= 0.0 && num <= double(0x10FFFFu))
							{
								rg.unicode = static_cast<u32>(num + 0.5);
								hasUnicode = true;
							}
						}
						else if (0 == xr_strcmp(key, "advance"))
						{
							if (!ParseNumber(num)) return false;
							rg.advance = float(num);
						}
						else if (0 == xr_strcmp(key, "planeBounds"))
						{
							if (!ParseBoundsObj(rg.pL, rg.pB, rg.pR, rg.pT)) return false;
							rg.hasPlane = true;
						}
						else if (0 == xr_strcmp(key, "atlasBounds"))
						{
							if (!ParseBoundsObj(rg.aL, rg.aB, rg.aR, rg.aT)) return false;
							rg.hasAtlas = true;
						}
						else if (!SkipValue(2))
						{
							return false;
						}

						SkipWs();
						if (Consume(','))
							continue;
						if (Consume('}'))
							break;
						return false;
					}
				}
				if (hasUnicode)
					outGlyphs.push_back(rg);

				SkipWs();
				if (Consume(','))
					continue;
				return Consume(']');
			}
		}

		bool ParseKerningArray(xr_vector<SMsdfFontData::SKerningEntry>& outKerning)
		{
			if (!Consume('['))
				return false;
			SkipWs();
			if (Consume(']'))
				return true;
			for (;;)
			{
				if (!Consume('{'))
					return false;
				u32 u1 = 0, u2 = 0;
				float adv = 0.0f;
				bool has1 = false, has2 = false, hasA = false;
				SkipWs();
				if (!Consume('}'))
				{
					for (;;)
					{
						string64 key{};
						if (!ParseString(key, sizeof(key)) || !Consume(':'))
							return false;
						double num = 0.0;
						if (0 == xr_strcmp(key, "unicode1"))
						{
							if (!ParseNumber(num)) return false;
							if (std::isfinite(num) && num >= 0.0 && num <= double(0x10FFFFu))
							{
								u1 = static_cast<u32>(num + 0.5);
								has1 = true;
							}
						}
						else if (0 == xr_strcmp(key, "unicode2"))
						{
							if (!ParseNumber(num)) return false;
							if (std::isfinite(num) && num >= 0.0 && num <= double(0x10FFFFu))
							{
								u2 = static_cast<u32>(num + 0.5);
								has2 = true;
							}
						}
						else if (0 == xr_strcmp(key, "advance"))  { if (!ParseNumber(num)) return false; adv = float(num); hasA = true; }
						else if (!SkipValue(2)) return false;

						SkipWs();
						if (Consume(','))
							continue;
						if (Consume('}'))
							break;
						return false;
					}
				}
				if (has1 && has2 && hasA && std::isfinite(adv))
					outKerning.push_back({ (u64(u1) << 32) | u64(u2), adv });

				SkipWs();
				if (Consume(','))
					continue;
				return Consume(']');
			}
		}
	};

	static bool load_msdf_sidecar(LPCSTR resolvedBase, SMsdfFontData& outData, SParsedMsdfMeta& outMeta, string_path* outJsonPath = nullptr)
	{
		string_path jsonFn{};
		if (!FS.exist(jsonFn, "$game_textures$", resolvedBase, ".msdf.json"))
			return false;
		if (outJsonPath)
			xr_strcpy(*outJsonPath, sizeof(*outJsonPath), jsonFn);

		IReader* r = FS.r_open(jsonFn);
		if (!r)
			return false;

		const size_t len = static_cast<size_t>(r->length());
		bool parsed = false;
		if (len > 0 && len <= (16u * 1024u * 1024u))
		{
			CMsdfJsonParser parser(static_cast<const char*>(r->pointer()), len);
			parsed = parser.Parse(outData, outMeta);
		}
		FS.r_close(r);

		if (!parsed)
		{
			Msg("~[font] MSDF sidecar '%s' failed JSON validation; falling back to bitmap font", jsonFn);
			outData.Clear();
			return false;
		}

		const u32 w = static_cast<u32>(outData.atlasWidth + 0.5f);
		const u32 h = static_cast<u32>(outData.atlasHeight + 0.5f);
		if (!validate_msdf_texture_file(resolvedBase, w, h))
		{
			Msg("~[font] MSDF texture '%s.dds' missing or not uncompressed linear %ux%u; falling back to bitmap font",
			    resolvedBase, w, h);
			outData.Clear();
			return false;
		}

		return true;
	}

	static float read_ini_font_height(LPCSTR resolvedBase, bool* outIsMultibyte = nullptr)
	{
		string_path fn{};
		if (!FS.exist(fn, "$game_textures$", resolvedBase, ".ini"))
			return 0.0f;
		CInifile* ini = CInifile::Create(fn);
		if (!ini)
			return 0.0f;
		float h = 0.0f;
		if (ini->section_exist("mb_symbol_coords"))
		{
			h = ini->r_float("mb_symbol_coords", "height");
			if (outIsMultibyte) *outIsMultibyte = true;
		}
		else if (ini->section_exist("symbol_coords"))
			h = ini->r_float("symbol_coords", "height");
		else if (ini->section_exist("char widths"))
			h = ini->r_float("char widths", "height");
		else if (ini->section_exist("font_size"))
			h = ini->r_float("font_size", "height");
		CInifile::Destroy(ini);
		return h;
	}
} // namespace

void SMsdfFontData::Clear()
{
	pxRange = 4.0f;
	atlasWidth = 0.0f;
	atlasHeight = 0.0f;
	atlasSize = 32.0f;
	lineHeight = 1.2f;
	ascender = 0.9f;
	descender = -0.25f;
	baselineOffsetEm = 0.9f;
	isMtsdf = false;
	isWestCodepage = false;
	for (int i = 0; i < 256; ++i)
		byteToGlyph[i] = -1;
	glyphs.clear();
	unicodeMap.clear();
	kerning.clear();
	fallbackGlyph = -1;
}

const SMsdfGlyph* SMsdfFontData::FindByUnicode(u32 cp) const
{
	if (glyphs.empty())
		return nullptr;
	const auto it = std::lower_bound(unicodeMap.begin(), unicodeMap.end(), cp,
		[](const SUnicodeEntry& e, u32 val) { return e.unicode < val; });
	if (it != unicodeMap.end() && it->unicode == cp)
		return &glyphs[it->index];
	if (cp < 0x20u)
		return nullptr;
	return (fallbackGlyph >= 0 && fallbackGlyph < int(glyphs.size())) ? &glyphs[fallbackGlyph] : nullptr;
}

const SMsdfGlyph* SMsdfFontData::FindByByte(u8 b) const
{
	if (glyphs.empty())
		return nullptr;
	const int idx = byteToGlyph[b];
	if (idx >= 0 && idx < int(glyphs.size()))
		return &glyphs[idx];
	if (b < 0x20u)
		return nullptr;
	return (fallbackGlyph >= 0 && fallbackGlyph < int(glyphs.size())) ? &glyphs[fallbackGlyph] : nullptr;
}

float SMsdfFontData::GetKerning(u32 leftCp, u32 rightCp) const
{
	if (kerning.empty())
		return 0.0f;
	const u64 key = (u64(leftCp) << 32) | u64(rightCp);
	const auto it = std::lower_bound(kerning.begin(), kerning.end(), key,
		[](const SKerningEntry& e, u64 val) { return e.pairKey < val; });
	return (it != kerning.end() && it->pairKey == key) ? it->advance : 0.0f;
}

struct FontRung
{
	LPCSTR key;
	u32 lo, hi;
	u32 authored;
};

static const FontRung s_legacy_rungs[] = {
	{"texture800", 0, 601, 600},
	{"texture", 601, 1024, 768},
	{"texture1600", 1024, 1440, 1200},
	{"texture2160", 1440, 0, 2160},
};

static const int LEGACY_DEFAULT_IDX = 1;

static const char RUNG_PREFIX[] = "texture_h";

IC bool rung_claims(const FontRung& r, u32 h) { return h >= r.lo && (r.hi == 0 || h < r.hi); }

static u32 parse_rung_height(LPCSTR key)
{
	const size_t n = sizeof(RUNG_PREFIX) - 1;
	if (0 != strncmp(key, RUNG_PREFIX, n))
		return 0;

	u32 v = 0;
	for (LPCSTR d = key + n; *d; ++d)
	{
		if (*d < '0' || *d > '9')
			return 0;
		v = v * 10 + u32(*d - '0');
	}
	return v;
}

static void resolve_font_texture(LPCSTR base, string_path& out)
{
	LPCSTR _lang = pSettings->r_string("string_table", "font_prefix");
	const bool is_di = strstr(base, "ui_font_hud_01") || strstr(base, "ui_font_hud_02") ||
		strstr(base, "ui_font_console_02");

	if (_lang && !is_di)
		strconcat(sizeof(out), out, base, _lang);
	else
		xr_strcpy(out, sizeof(out), base);
}

static bool font_atlas_exists(LPCSTR base)
{
	string_path resolved, buf, fn;
	resolve_font_texture(base, resolved);
	xr_strcpy(buf, sizeof(buf), resolved);
	if (strext(buf))
		*strext(buf) = 0;
	return !!FS.exist(fn, "$game_textures$", buf, ".ini");
}

static int legacy_winner_idx(LPCSTR section, u32 h)
{
	int idx = LEGACY_DEFAULT_IDX;
	for (int i = 0; i < int(sizeof(s_legacy_rungs) / sizeof(s_legacy_rungs[0])); ++i)
	{
		if (rung_claims(s_legacy_rungs[i], h))
		{
			idx = i;
			break;
		}
	}
	while (idx >= 0)
	{
		if (pSettings->line_exist(section, s_legacy_rungs[idx].key))
			return idx;
		--idx;
	}
	return -1;
}

struct FontCandidate
{
	LPCSTR key;
	u32 authored;
	float dist;
	bool explicit_rung;
	bool tried;
};

IC bool candidate_better(const FontCandidate& a, const FontCandidate& b)
{
	if (fabsf(a.dist - b.dist) > EPS_S)
		return a.dist < b.dist;
	if (a.explicit_rung != b.explicit_rung)
		return a.explicit_rung;
	return a.authored > b.authored;
}

ENGINE_API LPCSTR GetFontTextureName(LPCSTR section)
{
	const u32 h = Device.dwHeight ? Device.dwHeight : 1;

	// Opt-in MSDF GPU font atlas (DX12 only, gated by r_msdf_fonts).
	// Bypasses texture800..2160 / texture_h* resolution rungs to avoid double scaling,
	// and falls back seamlessly to bitmap rungs if .msdf.json or uncompressed .dds is absent/invalid.
	if (renderer_supports_msdf() && pSettings->line_exist(section, "msdf_atlas"))
	{
		LPCSTR msdfTex = pSettings->r_string(section, "msdf_atlas");
		if (msdfTex && msdfTex[0])
		{
			string_path resolved{}, base{};
			resolve_font_texture(msdfTex, resolved);
			xr_strcpy(base, sizeof(base), resolved);
			if (strext(base))
				*strext(base) = 0;

			SMsdfFontData probeData;
			SParsedMsdfMeta probeMeta;
			if (load_msdf_sidecar(base, probeData, probeMeta))
			{
				Msg("* [font] h=%u [%s] msdf_atlas = %s (%ux%u, pxRange=%.1f, %u glyphs)",
				    h, section, msdfTex,
				    u32(probeData.atlasWidth + 0.5f), u32(probeData.atlasHeight + 0.5f),
				    probeData.pxRange, u32(probeData.glyphs.size()));
				return msdfTex;
			}
			Msg("~[font] h=%u [%s] msdf_atlas -> %s unavailable/invalid, falling back to bitmap rungs",
			    h, section, msdfTex);
		}
	}

	xr_vector<FontCandidate> cands;
	const CInifile::Sect& S = pSettings->r_section(section);
	for (const CInifile::Item& it : S.Data)
	{
		const u32 n = parse_rung_height(*it.first);
		if (n)
			cands.push_back({*it.first, n, 0.f, true, false});
	}

	const int lw = legacy_winner_idx(section, h);
	if (lw >= 0)
		cands.push_back({s_legacy_rungs[lw].key, s_legacy_rungs[lw].authored, 0.f, false, false});

	for (FontCandidate& c : cands)
		c.dist = fabsf(logf(float(c.authored) / float(h)));

	for (u32 n = 0; n < cands.size(); ++n)
	{
		int best = -1;
		for (u32 i = 0; i < cands.size(); ++i)
		{
			if (cands[i].tried)
				continue;
			if (best < 0 || candidate_better(cands[i], cands[best]))
				best = int(i);
		}
		cands[best].tried = true;

		LPCSTR tex = pSettings->r_string(section, cands[best].key);
		if (font_atlas_exists(tex))
		{
			Msg("* [font] h=%u [%s] %s = %s (authored %u, %+.1f%%)", h, section, cands[best].key, tex,
			    cands[best].authored, 100.f * (float(cands[best].authored) / float(h) - 1.f));
			return tex;
		}
		Msg("~[font] h=%u [%s] %s -> %s has no atlas, skipped", h, section, cands[best].key, tex);
	}

	Msg("~[font] h=%u [%s] no usable rung, forcing %s", h, section, s_legacy_rungs[LEGACY_DEFAULT_IDX].key);
	return pSettings->r_string(section, s_legacy_rungs[LEGACY_DEFAULT_IDX].key);
}

CGameFont::CGameFont(LPCSTR section, u32 flags)
{
	pFontRender = RenderFactory->CreateFontRender();
	m_msdf = nullptr;
	m_bMsdfExplicitHeight = false;
	fCurrentHeight = 0.0f;
	fXStep = 0.0f;
	fYStep = 0.0f;
	uFlags = flags;
	nNumChars = 0x100;
	TCMap = NULL;

	Initialize(pSettings->r_string(section, "shader"), GetFontTextureName(section));
	ApplyMsdfSectionOverrides(section);
	if (pSettings->line_exist(section, "size"))
	{
		float sz = pSettings->r_float(section, "size");
		if (uFlags & fsDeviceIndependent) SetHeightI(sz);
		else SetHeight(sz);
	}
	if (pSettings->line_exist(section, "interval"))
		SetInterval(pSettings->r_fvector2(section, "interval"));
}

CGameFont::CGameFont(LPCSTR shader, LPCSTR texture, u32 flags)
{
	pFontRender = RenderFactory->CreateFontRender();
	m_msdf = nullptr;
	m_bMsdfExplicitHeight = false;
	fCurrentHeight = 0.0f;
	fXStep = 0.0f;
	fYStep = 0.0f;
	uFlags = flags;
	nNumChars = 0x100;
	TCMap = NULL;
	Initialize(shader, texture);
}

void CGameFont::SetMsdfHeightMetrics(float newHeight)
{
	if (!m_msdf)
		return;

	fHeight = std::max(newHeight, 1.0f);
	fCurrentHeight = fHeight;
	fXStep = ceilf(fHeight / 2.0f);
	fTCHeight = (vTS.y > 0) ? (fHeight / float(vTS.y)) : 0.0f;

	const float emToPx = fHeight / std::max(m_msdf->lineHeight, EPS_S);
	if (IsMultibyte())
	{
		for (u32 i = 0; i < nNumChars; ++i)
		{
			const SMsdfGlyph* g = m_msdf->FindByUnicode(i);
			TCMap[i].set(0.0f, 0.0f, g ? (g->advance * emToPx) : 0.0f);
		}
	}
	else
	{
		for (u32 i = 0; i < nNumChars; ++i)
		{
			const SMsdfGlyph* g = m_msdf->FindByByte(static_cast<u8>(i));
			TCMap[i].set(0.0f, 0.0f, g ? (g->advance * emToPx) : 0.0f);
		}
	}
}

bool CGameFont::TryLoadMsdf(LPCSTR cTexture)
{
	if (!ps_r_msdf_fonts || !pFontRender || !pFontRender->SupportsMsdf())
		return false;

	string_path buf{};
	xr_strcpy(buf, sizeof(buf), cTexture);
	if (strext(buf))
		*strext(buf) = 0;

	SMsdfFontData* msdf = xr_new<SMsdfFontData>();
	SParsedMsdfMeta meta{};
	if (!load_msdf_sidecar(buf, *msdf, meta))
	{
		xr_delete(msdf);
		return false;
	}

	bool iniMultibyte = false;
	const float sidecarIniHeight = read_ini_font_height(buf, &iniMultibyte);

	if (meta.multibyte || iniMultibyte)
		uFlags |= fsMultibyte;

	nNumChars = IsMultibyte() ? 0x10000u : 0x100u;
	TCMap = (Fvector*)xr_realloc((void*)TCMap, nNumChars * sizeof(Fvector));

	m_msdf = msdf;
	vTS.set(int(msdf->atlasWidth + 0.5f), int(msdf->atlasHeight + 0.5f));

	float targetHeight = 0.0f;
	m_bMsdfExplicitHeight = false;
	if (meta.baseHeight > 0.0f)
	{
		const float screenH = float(Device.dwHeight ? Device.dwHeight : 768u);
		const float refH = (meta.refHeight > 0.0f) ? meta.refHeight : 768.0f;
		targetHeight = meta.baseHeight * (screenH / refH);
		m_bMsdfExplicitHeight = true;
	}
	else if (sidecarIniHeight > 0.0f)
	{
		targetHeight = sidecarIniHeight;
		m_bMsdfExplicitHeight = true;
	}
	else
	{
		targetHeight = std::max(msdf->atlasSize * msdf->lineHeight, 1.0f);
	}

	SetMsdfHeightMetrics(targetHeight);
	return true;
}

void CGameFont::ApplyMsdfSectionOverrides(LPCSTR section)
{
	if (!m_msdf || !section || !pSettings || !pSettings->section_exist(section))
		return;

	const float screenH = float(Device.dwHeight ? Device.dwHeight : 768u);

	if (pSettings->line_exist(section, "msdf_height"))
	{
		const float baseH = pSettings->r_float(section, "msdf_height");
		if (baseH > 0.0f)
		{
			const float refH = pSettings->line_exist(section, "msdf_ref_height")
				? std::max(pSettings->r_float(section, "msdf_ref_height"), 1.0f)
				: 768.0f;
			SetMsdfHeightMetrics(baseH * (screenH / refH));
			m_bMsdfExplicitHeight = true;
			return;
		}
	}

	// If neither JSON baseHeight, sidecar .ini, nor fonts.ltx msdf_height/size was authored,
	// match the vanilla bitmap rung's scaled pixel height so raw msdf-atlas-gen outputs fit existing UI boxes.
	if (!m_bMsdfExplicitHeight && !pSettings->line_exist(section, "size"))
	{
		const int lw = legacy_winner_idx(section, u32(screenH));
		if (lw >= 0)
		{
			LPCSTR refTex = pSettings->r_string(section, s_legacy_rungs[lw].key);
			if (refTex && refTex[0])
			{
				string_path resolved{}, buf{};
				resolve_font_texture(refTex, resolved);
				xr_strcpy(buf, sizeof(buf), resolved);
				if (strext(buf))
					*strext(buf) = 0;
				const float refIniH = read_ini_font_height(buf);
				if (refIniH > 0.0f && s_legacy_rungs[lw].authored > 0)
				{
					const float scaledH = refIniH * (screenH / float(s_legacy_rungs[lw].authored));
					SetMsdfHeightMetrics(scaledH);
					m_bMsdfExplicitHeight = true;
				}
			}
		}
	}
}

void CGameFont::Initialize(LPCSTR cShader, LPCSTR cTextureName)
{
	string_path cTexture;

	resolve_font_texture(cTextureName, cTexture);

	xr_delete(m_msdf);
	m_bMsdfExplicitHeight = false;

	uFlags &= ~(fsValid | fsMultibyte);
	vTS.set(1.f, 1.f); // обязательно !!!

	eCurrentAlignment = alLeft;
	vInterval.set(1.f, 1.f);

	strings.reserve(128);

	// Opt-in MSDF GPU font path (DX12 only). Falls through seamlessly to bitmap .ini if absent/invalid.
	if (TryLoadMsdf(cTexture))
	{
		pFontRender->InitializeMsdf(cShader, cTexture);
		return;
	}

	// check ini exist
	string_path fn, buf;
	xr_strcpy(buf, cTexture);
	if (strext(buf)) *strext(buf) = 0;
	R_ASSERT2(FS.exist(fn, "$game_textures$", buf, ".ini"), fn);
	CInifile* ini = CInifile::Create(fn);

	nNumChars = 0x100;
	TCMap = (Fvector*)xr_realloc((void*)TCMap, nNumChars * sizeof(Fvector));

	if (ini->section_exist("mb_symbol_coords"))
	{
		nNumChars = 0x10000;
		TCMap = (Fvector*)xr_realloc((void*)TCMap, nNumChars * sizeof(Fvector));
		uFlags |= fsMultibyte;
		fHeight = ini->r_float("mb_symbol_coords", "height");

		fXStep = ceil(fHeight / 2.0f);

		// Searching for the first valid character

		Fvector vFirstValid = {0, 0, 0};

		if (ini->line_exist("mb_symbol_coords", "09608"))
		{
			Fvector v = ini->r_fvector3("mb_symbol_coords", "09608");
			vFirstValid.set(v.x, v.y, 1 + v[2] - v[0]);
		}
		else
			for (u32 i = 0; i < nNumChars; i++)
			{
				xr_sprintf(buf, sizeof(buf), "%05d", i);
				if (ini->line_exist("mb_symbol_coords", buf))
				{
					Fvector v = ini->r_fvector3("mb_symbol_coords", buf);
					vFirstValid.set(v.x, v.y, 1 + v[2] - v[0]);
					break;
				}
			}

		// Filling entire character table

		for (u32 i = 0; i < nNumChars; i++)
		{
			xr_sprintf(buf, sizeof(buf), "%05d", i);
			if (ini->line_exist("mb_symbol_coords", buf))
			{
				Fvector v = ini->r_fvector3("mb_symbol_coords", buf);
				TCMap[i].set(v.x, v.y, 1 + v[2] - v[0]);
			}
			else
				TCMap[i] = vFirstValid; // "unassigned" unprintable characters
		}

		// Special case for space
		TCMap[0x0020].set(0, 0, 0);
		// Special case for ideographic space
		TCMap[0x3000].set(0, 0, 0);
	}
	else if (ini->section_exist("symbol_coords"))
	{
		float d = 0.0f;
		//. if(ini->section_exist("width_correction"))
		//. d = ini->r_float("width_correction", "value");

		fHeight = ini->r_float("symbol_coords", "height");
		for (u32 i = 0; i < nNumChars; i++)
		{
			xr_sprintf(buf, sizeof(buf), "%03d", i);
			Fvector v = ini->r_fvector3("symbol_coords", buf);
			TCMap[i].set(v.x, v.y, v[2] - v[0] + d);
		}
	}
	else
	{
		if (ini->section_exist("char widths"))
		{
			fHeight = ini->r_float("char widths", "height");
			int cpl = 16;
			for (u32 i = 0; i < nNumChars; i++)
			{
				xr_sprintf(buf, sizeof(buf), "%d", i);
				float w = ini->r_float("char widths", buf);
				TCMap[i].set((i % cpl) * fHeight, (i / cpl) * fHeight, w);
			}
		}
		else
		{
			R_ASSERT(ini->section_exist("font_size"));
			fHeight = ini->r_float("font_size", "height");
			float width = ini->r_float("font_size", "width");
			const int cpl = ini->r_s32("font_size", "cpl");
			for (u32 i = 0; i < nNumChars; i++)
				TCMap[i].set((i % cpl) * width, (i / cpl) * fHeight, width);
		}
	}

	fCurrentHeight = fHeight;

	CInifile::Destroy(ini);

	// Shading
	pFontRender->Initialize(cShader, cTexture);
}

CGameFont::~CGameFont()
{
	xr_delete(m_msdf);
	if (TCMap)
		xr_free(TCMap);

	// Shading
	RenderFactory->DestroyFontRender(pFontRender);
}

#define DI2PX(x) float(iFloor((x+1)*float(::Render->getTarget()->get_width())*0.5f))
#define DI2PY(y) float(iFloor((y+1)*float(::Render->getTarget()->get_height())*0.5f))

void CGameFont::OutSet(float x, float y)
{
	fCurrentX = x;
	fCurrentY = y;
}

void CGameFont::OutSetI(float x, float y)
{
	OutSet(DI2PX(x), DI2PY(y));
}

u32 CGameFont::smart_strlen(const char* S)
{
	return (IsMultibyte() ? mbhMulti2Wide(NULL, NULL, 0, S) : xr_strlen(S));
}

void CGameFont::OnRender()
{
	PROF_EVENT("Render Font", PROF_CAT(UI));
	pFontRender->OnRender(*this);
	strings.clear_not_free();
}

u16 CGameFont::GetCutLengthPos(float fTargetWidth, const char* pszText)
{
	VERIFY(pszText);

	wide_char wsStr[MAX_MB_CHARS], wsPos[MAX_MB_CHARS];
	float fCurWidth = 0.0f, fDelta = 0.0f;

	u16 len = mbhMulti2Wide(wsStr, wsPos, MAX_MB_CHARS, pszText);
	if (len == 0)
		return 0;
	u16 i = 1;
	u32 prevCp = 0;
	const float msdfEmToPx = m_msdf ? (fHeight / std::max(m_msdf->lineHeight, EPS_S)) : 0.0f;

	for (; i <= len; i++)
	{
		if (m_msdf)
		{
			const SMsdfGlyph* g = IsMultibyte()
				? m_msdf->FindByUnicode(wsStr[i])
				: m_msdf->FindByByte(static_cast<u8>(wsStr[i]));
			fDelta = g ? (g->advance * msdfEmToPx) : 0.0f;
			if (g && prevCp != 0 && !m_msdf->kerning.empty())
				fDelta += m_msdf->GetKerning(prevCp, g->unicode) * msdfEmToPx;
			prevCp = g ? g->unicode : 0u;
		}
		else
		{
			fDelta = GetCharTC(wsStr[i]).z - 2;

			if (IsNeedSpaceCharacter(wsStr[i]))
				fDelta += fXStep;
		}

		if ((fCurWidth + fDelta) > fTargetWidth)
			break;
		else
			fCurWidth += fDelta;
	}

	return wsPos[i - 1];
}

u16 CGameFont::SplitByWidth(u16* puBuffer, u16 uBufferSize, float fTargetWidth, const char* pszText)
{
	VERIFY(puBuffer && uBufferSize && pszText);

	wide_char wsStr[MAX_MB_CHARS], wsPos[MAX_MB_CHARS];
	float fCurWidth = 0.0f, fDelta = 0.0f;
	u16 nLines = 0;

	u16 len = mbhMulti2Wide(wsStr, wsPos, MAX_MB_CHARS, pszText);
	u32 prevCp = 0;
	const float msdfEmToPx = m_msdf ? (fHeight / std::max(m_msdf->lineHeight, EPS_S)) : 0.0f;

	for (u16 i = 1; i <= len; i++)
	{
		const SMsdfGlyph* g = nullptr;
		if (m_msdf)
		{
			g = IsMultibyte()
				? m_msdf->FindByUnicode(wsStr[i])
				: m_msdf->FindByByte(static_cast<u8>(wsStr[i]));
			fDelta = g ? (g->advance * msdfEmToPx) : 0.0f;
			if (g && prevCp != 0 && !m_msdf->kerning.empty())
				fDelta += m_msdf->GetKerning(prevCp, g->unicode) * msdfEmToPx;
			prevCp = g ? g->unicode : 0u;
		}
		else
		{
			fDelta = GetCharTC(wsStr[i]).z - 2;

			if (IsNeedSpaceCharacter(wsStr[i]))
				fDelta += fXStep;
		}

		if (
			((fCurWidth + fDelta) > fTargetWidth) && // overlength
			(!IsBadStartCharacter(wsStr[i])) && // can start with this character
			(i < len) && // is not the last character
			((i > 1) && (!IsBadEndCharacter(wsStr[i - 1]))) // && // do not stop the string on a "bad" character
				// ( ( i > 1 ) && ( ! ( ( IsAlphaCharacter( wsStr[ i - 1 ] ) ) && ( IsAlphaCharacter( wsStr[ i ] ) ) ) ) ) // do not split numbers or words
		)
		{
			fCurWidth = m_msdf ? (g ? (g->advance * msdfEmToPx) : 0.0f) : fDelta;
			prevCp = g ? g->unicode : 0u;
			VERIFY(nLines < uBufferSize);
			puBuffer[nLines++] = wsPos[i - 1];
		}
		else
			fCurWidth += fDelta;
	}

	return nLines;
}

void CGameFont::MasterOut(
	BOOL bCheckDevice, BOOL bUseCoords, BOOL bScaleCoords, BOOL bUseSkip,
	float _x, float _y, float _skip, LPCSTR fmt, va_list p)
{
	if (bCheckDevice && (!RDEVICE.b_is_Active))
		return;

	String rs;

	rs.x = (bUseCoords ? (bScaleCoords ? (DI2PX(_x)) : _x) : fCurrentX);
	rs.y = (bUseCoords ? (bScaleCoords ? (DI2PY(_y)) : _y) : fCurrentY);
	rs.c = dwCurrentColor;
	rs.height = fCurrentHeight;
	rs.align = eCurrentAlignment;
#ifndef _EDITOR
	rs.string[0] = 0;
	int vs_sz = _vsnprintf_s(rs.string, sizeof(rs.string), _TRUNCATE, fmt, p);
#else
    int vs_sz = vsprintf(rs.string, fmt, p);
#endif
	//VERIFY( ( vs_sz != -1 ) && ( rs.string[ vs_sz ] == '\0' ) );

	rs.string[sizeof(rs.string) - 1] = 0;
	if (vs_sz == -1 && rs.string[0] == 0)
	{
		return;
	}

	if (vs_sz != 0)
		strings.push_back(rs);

	if (bUseSkip)
		OutSkip(_skip);
}

#define MASTER_OUT(CHECK_DEVICE,USE_COORDS,SCALE_COORDS,USE_SKIP,X,Y,SKIP,FMT) \
 { va_list p; va_start ( p , fmt ); \
 MasterOut( CHECK_DEVICE , USE_COORDS , SCALE_COORDS , USE_SKIP , X , Y , SKIP , FMT, p ); \
 va_end( p ); }

void __cdecl CGameFont::OutI(float _x, float _y, LPCSTR fmt, ...)
{
	MASTER_OUT(FALSE, TRUE, TRUE, FALSE, _x, _y, 0.0f, fmt);
};

void __cdecl CGameFont::Out(float _x, float _y, LPCSTR fmt, ...)
{
	MASTER_OUT(TRUE, TRUE, FALSE, FALSE, _x, _y, 0.0f, fmt);
};

void __cdecl CGameFont::OutNext(LPCSTR fmt, ...)
{
	MASTER_OUT(TRUE, FALSE, FALSE, TRUE, 0.0f, 0.0f, 1.0f, fmt);
};


void CGameFont::OutSkip(float val)
{
	fCurrentY += val * CurrentHeight_();
}

float CGameFont::SizeOf_(const char cChar)
{
	return (GetCharTC((u16)(u8)(((IsMultibyte() && cChar == ' ')) ? 0 : cChar)).z * WidthScale() * vInterval.x);
}

float CGameFont::SizeOf_(LPCSTR s)
{
	if (!(s && s[0]))
		return 0;

	if (IsMultibyte())
	{
		wide_char wsStr[MAX_MB_CHARS];

		mbhMulti2Wide(wsStr, NULL, MAX_MB_CHARS, s);

		return SizeOf_(wsStr);
	}

	if (m_msdf)
	{
		const float emToPx = fCurrentHeight / std::max(m_msdf->lineHeight, EPS_S);
		float advEm = 0.0f;
		u32 prevCp = 0;
		for (int j = 0; s[j]; ++j)
		{
			const SMsdfGlyph* g = m_msdf->FindByByte(static_cast<u8>(s[j]));
			if (!g)
			{
				prevCp = 0;
				continue;
			}
			if (prevCp != 0 && !m_msdf->kerning.empty())
				advEm += m_msdf->GetKerning(prevCp, g->unicode);
			advEm += g->advance;
			prevCp = g->unicode;
		}
		return advEm * emToPx * vInterval.x;
	}

	int len = xr_strlen(s);
	float X = 0;
	if (len)
		for (int j = 0; j < len; j++)
			X += GetCharTC((u16)(u8)s[j]).z;

	return (X * WidthScale() * vInterval.x);
}

float CGameFont::SizeOf_(const wide_char* wsStr)
{
	if (!(wsStr && wsStr[0]))
		return 0;

	unsigned int len = wsStr[0];
	if (m_msdf)
	{
		const float emToPx = fCurrentHeight / std::max(m_msdf->lineHeight, EPS_S);
		float advEm = 0.0f;
		u32 prevCp = 0;
		for (unsigned int j = 1; j <= len; ++j)
		{
			const SMsdfGlyph* g = m_msdf->FindByUnicode(wsStr[j]);
			if (!g)
			{
				prevCp = 0;
				continue;
			}
			if (prevCp != 0 && !m_msdf->kerning.empty())
				advEm += m_msdf->GetKerning(prevCp, g->unicode);
			advEm += g->advance;
			prevCp = g->unicode;
		}
		return advEm * emToPx * vInterval.x;
	}

	float X = 0.0f, fDelta = 0.0f;

	if (len)
		for (unsigned int j = 1; j <= len; j++)
		{
			fDelta = GetCharTC(wsStr[j]).z - 2;
			if (IsNeedSpaceCharacter(wsStr[j]))
				fDelta += fXStep;
			X += fDelta;
		}

	return (X * WidthScale() * vInterval.x);
}

float CGameFont::CurrentHeight_()
{
	return fCurrentHeight * vInterval.y;
}

void CGameFont::SetHeightI(float S)
{
	VERIFY(uFlags&fsDeviceIndependent);
	fCurrentHeight = S * RDEVICE.dwHeight;
};

void CGameFont::SetHeight(float S)
{
	VERIFY(uFlags&fsDeviceIndependent);
	fCurrentHeight = S;
};
