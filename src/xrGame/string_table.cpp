#include "stdafx.h"
#include "string_table.h"

#include "ui/xrUIXmlParser.h"
#include "xr_level_controller.h"
#include "..\..\xrEngine\x_ray.h"
#include "..\..\xrEngine\xr_ioconsole.h"
#include "MainMenu.h"
#include "UIGameCustom.h"
#include <atomic>
#include <regex>

STRING_TABLE_DATA* CStringTable::pData = NULL;
BOOL CStringTable::m_bWriteErrorsToLog = FALSE;
BOOL g_string_table_cache = TRUE;

namespace
{
	static constexpr u32 STRTBL_CACHE_MAGIC = 0x42545253u; // 'SRTB'
	static constexpr u32 STRTBL_CACHE_VERSION = 1u;
	static constexpr u32 STRTBL_NULL_STRING = 0xFFFFFFFFu;
	static constexpr u64 STRTBL_CACHE_MAX_BYTES = 256ULL * 1024ULL * 1024ULL;

#pragma pack(push, 1)
	struct SStringTableCacheHeader
	{
		u32 magic;
		u32 version;
		u64 fingerprint;
		u32 tableCount;
		u32 keybindCount;
		u32 stringCount;
		u32 stringPoolBytes;
		u64 payloadCrc64;
	};
#pragma pack(pop)

	static inline u64 Fnv1a64(const void* data, size_t len, u64 h = 14695981039346656037ULL) noexcept
	{
		const u8* p = static_cast<const u8*>(data);
		for (size_t i = 0; i < len; ++i)
		{
			h ^= p[i];
			h *= 1099511628211ULL;
		}
		return h;
	}

	template <typename T>
	static inline void MixVal(u64& h, const T& v) noexcept
	{
		h = Fnv1a64(&v, sizeof(v), h);
	}

	static inline void MixStr(u64& h, LPCSTR s) noexcept
	{
		const u32 len = s ? static_cast<u32>(xr_strlen(s)) : 0u;
		MixVal(h, len);
		if (len)
			h = Fnv1a64(s, len, h);
	}

#ifndef NO_FS_SCAN
	static void MixStamps(u64& h, const xr_vector<CLocatorAPI::SFileStamp>& stamps) noexcept
	{
		const u32 count = static_cast<u32>(stamps.size());
		MixVal(h, count);
		for (const auto& s : stamps)
		{
			const u32 nameLen = static_cast<u32>(s.name.size());
			MixVal(h, nameLen);
			if (nameLen)
				h = Fnv1a64(s.name.data(), nameLen, h);
			MixVal(h, s.vfs);
			MixVal(h, s.size_real);
			MixVal(h, s.size_compressed);
			MixVal(h, s.crc);
			MixVal(h, s.modif64);
		}
	}

	static void MixDiskFileMeta(u64& h, LPCSTR path) noexcept
	{
		WIN32_FILE_ATTRIBUTE_DATA fad;
		if (path && path[0] && GetFileAttributesExA(path, GetFileExInfoStandard, &fad))
		{
			const u8 present = 1;
			MixVal(h, present);
			MixVal(h, fad.nFileSizeHigh);
			MixVal(h, fad.nFileSizeLow);
			MixVal(h, fad.ftLastWriteTime.dwHighDateTime);
			MixVal(h, fad.ftLastWriteTime.dwLowDateTime);
		}
		else
		{
			const u8 present = 0;
			MixVal(h, present);
		}
	}

	static void BuildStringTableCachePath(LPCSTR lang, string_path& outPath)
	{
		char safeLang[64];
		size_t n = 0;
		if (lang)
		{
			for (const char* p = lang; *p && n + 1 < sizeof(safeLang); ++p)
			{
				const unsigned char c = static_cast<unsigned char>(*p);
				if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-')
					safeLang[n++] = static_cast<char>(c);
				else if (c >= 'A' && c <= 'Z')
					safeLang[n++] = static_cast<char>(c + ('a' - 'A'));
				else
					safeLang[n++] = '_';
			}
		}
		if (n == 0)
			xr_strcpy(safeLang, sizeof(safeLang), "default");
		else
			safeLang[n] = 0;

		string128 rel;
		xr_sprintf(rel, sizeof(rel), "cache\\strtbl_%s.bin", safeLang);
		FS.update_path(outPath, "$app_data_root$", rel);
	}

	static u64 ComputeStringTableFingerprint(LPCSTR lang, BOOL useEnglishFallback)
	{
		u64 h = 14695981039346656037ULL;
		MixVal(h, STRTBL_CACHE_MAGIC);
		MixVal(h, STRTBL_CACHE_VERSION);
		MixVal(h, FS.get_archive_signature());

		const u8 april1Flag = Core.april1 ? 1u : 0u;
		const u8 engFallbackFlag = useEnglishFallback ? 1u : 0u;
		MixVal(h, april1Flag);
		MixVal(h, engFallbackFlag);
		MixStr(h, lang ? lang : "");

		// Active renderer identity
		LPCSTR rendToken = (Console && Console->GetCommand("renderer")) ? Console->GetToken("renderer") : "";
		MixStr(h, rendToken ? rendToken : "");
		const u32 rendGen = ::Render ? static_cast<u32>(::Render->get_generation()) : 0u;
		const u32 rendDx = ::Render ? static_cast<u32>(::Render->get_dx_level()) : 0u;
		const u32 devRendFlags = psDeviceFlags.get() & (rsR2 | rsR3 | rsR4);
		MixVal(h, rendGen);
		MixVal(h, rendDx);
		MixVal(h, devRendFlags);

		xr_vector<CLocatorAPI::SFileStamp> stamps;

		// English text XMLs (covers subfolders and #include'd XMLs)
		if (useEnglishFallback || (lang && _stricmp(lang, "eng") == 0))
		{
			const u8 tagEng = 0x11;
			MixVal(h, tagEng);
			string_path engDir;
			FS.update_path(engDir, "$game_config$", "text\\eng\\");
			FS.collect_file_stamps(engDir, FS_ListFiles, nullptr, stamps);
			MixStamps(h, stamps);
		}

		// Active language text XMLs
		if (lang && lang[0] && _stricmp(lang, "eng") != 0)
		{
			const u8 tagLang = 0x22;
			MixVal(h, tagLang);
			string_path langSub, langDir;
			xr_sprintf(langSub, sizeof(langSub), "text\\%s\\", lang);
			FS.update_path(langDir, "$game_config$", langSub);
			FS.collect_file_stamps(langDir, FS_ListFiles, nullptr, stamps);
			MixStamps(h, stamps);
		}

		// All game scripts (covers modxml_*.script and any script hooking on_xml_read)
		{
			const u8 tagScripts = 0x33;
			MixVal(h, tagScripts);
			FS.collect_file_stamps("$game_scripts$", FS_ListFiles, "*.script", stamps);
			MixStamps(h, stamps);
		}

		// axr_options.ltx metadata (both FS index and live disk stat because MCM updates it at runtime)
		{
			const u8 tagAxr = 0x44;
			MixVal(h, tagAxr);
			string_path cfgAxr;
			FS.update_path(cfgAxr, "$game_config$", "axr_options.ltx");
			CLocatorAPI::SFileStamp axrStamp;
			if (FS.get_file_stamp(cfgAxr, axrStamp))
			{
				const u8 found = 1;
				MixVal(h, found);
				MixVal(h, axrStamp.vfs);
				MixVal(h, axrStamp.size_real);
				MixVal(h, axrStamp.size_compressed);
				MixVal(h, axrStamp.crc);
				MixVal(h, axrStamp.modif64);
			}
			else
			{
				const u8 found = 0;
				MixVal(h, found);
			}
			MixDiskFileMeta(h, cfgAxr);

			string_path appAxr;
			FS.update_path(appAxr, "$app_data_root$", "axr_options.ltx");
			MixDiskFileMeta(h, appAxr);
		}

		return h;
	}

	static bool ReadWholeFile(LPCSTR path, xr_vector<u8>& out, u64 maxBytes)
	{
		out.clear();
		HANDLE hFile = CreateFileA(
			path,
			GENERIC_READ,
			FILE_SHARE_READ | FILE_SHARE_DELETE,
			nullptr,
			OPEN_EXISTING,
			FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
			nullptr);
		if (hFile == INVALID_HANDLE_VALUE)
			return false;

		LARGE_INTEGER liSize{};
		if (!GetFileSizeEx(hFile, &liSize) || liSize.QuadPart <= 0 || static_cast<u64>(liSize.QuadPart) > maxBytes)
		{
			CloseHandle(hFile);
			return false;
		}

		const size_t totalSize = static_cast<size_t>(liSize.QuadPart);
		out.resize(totalSize);

		size_t offset = 0;
		while (offset < totalSize)
		{
			const DWORD toRead = static_cast<DWORD>(std::min<size_t>(totalSize - offset, 64u * 1024u * 1024u));
			DWORD bytesRead = 0;
			if (!ReadFile(hFile, out.data() + offset, toRead, &bytesRead, nullptr) || bytesRead == 0)
			{
				CloseHandle(hFile);
				out.clear();
				return false;
			}
			offset += bytesRead;
		}

		CloseHandle(hFile);
		return true;
	}

	static bool WriteFileAtomic(LPCSTR finalPath, const void* data, size_t size)
	{
		VerifyPath(finalPath);

		static std::atomic<u32> s_tmpSeq{ 0 };
		const u32 seq = s_tmpSeq.fetch_add(1, std::memory_order_relaxed);
		string_path tmpPath;
		xr_sprintf(tmpPath, sizeof(tmpPath), "%s.%lu.%lu.%u.tmp",
			finalPath,
			static_cast<unsigned long>(GetCurrentProcessId()),
			static_cast<unsigned long>(GetCurrentThreadId()),
			seq);

		HANDLE hFile = CreateFileA(
			tmpPath,
			GENERIC_WRITE,
			0,
			nullptr,
			CREATE_ALWAYS,
			FILE_ATTRIBUTE_NORMAL,
			nullptr);
		if (hFile == INVALID_HANDLE_VALUE)
			return false;

		const u8* ptr = static_cast<const u8*>(data);
		size_t offset = 0;
		bool ok = true;
		while (offset < size)
		{
			const DWORD toWrite = static_cast<DWORD>(std::min<size_t>(size - offset, 64u * 1024u * 1024u));
			DWORD written = 0;
			if (!WriteFile(hFile, ptr + offset, toWrite, &written, nullptr) || written != toWrite)
			{
				ok = false;
				break;
			}
			offset += written;
		}
		CloseHandle(hFile);

		if (!ok)
		{
			DeleteFileA(tmpPath);
			return false;
		}

		if (!MoveFileExA(tmpPath, finalPath, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
		{
			DeleteFileA(tmpPath);
			return false;
		}

		return true;
	}

	static bool TryLoadStringTableCache(LPCSTR lang, u64 expectedFingerprint, STRING_TABLE_DATA& outData)
	{
		PROF_EVENT("CStringTable::TryLoadCache", PROF_CAT(IO));
		CTimer timer;
		timer.Start();

		string_path cachePath;
		BuildStringTableCachePath(lang, cachePath);

		xr_vector<u8> buf;
		if (!ReadWholeFile(cachePath, buf, STRTBL_CACHE_MAX_BYTES))
			return false;

		if (buf.size() < sizeof(SStringTableCacheHeader))
			return false;

		SStringTableCacheHeader hdr{};
		CopyMemory(&hdr, buf.data(), sizeof(hdr));
		if (hdr.magic != STRTBL_CACHE_MAGIC ||
			hdr.version != STRTBL_CACHE_VERSION ||
			hdr.fingerprint != expectedFingerprint)
		{
			return false;
		}

		if (hdr.tableCount > 5000000u || hdr.keybindCount > 1000000u || hdr.stringCount > 10000000u)
			return false;

		const u64 expectedPayloadSize =
			static_cast<u64>(hdr.stringPoolBytes) +
			static_cast<u64>(hdr.tableCount) * 8ULL +
			static_cast<u64>(hdr.keybindCount) * 8ULL;
		const size_t payloadSize = buf.size() - sizeof(SStringTableCacheHeader);
		if (expectedPayloadSize != static_cast<u64>(payloadSize))
			return false;

		const u8* payload = buf.data() + sizeof(SStringTableCacheHeader);
		if (Fnv1a64(payload, payloadSize) != hdr.payloadCrc64)
			return false;

		if (hdr.stringCount > hdr.stringPoolBytes)
			return false;

		const char* poolCur = reinterpret_cast<const char*>(payload);
		const char* const poolEnd = poolCur + hdr.stringPoolBytes;

		xr_vector<shared_str> strTable;
		strTable.reserve(hdr.stringCount);
		for (u32 i = 0; i < hdr.stringCount; ++i)
		{
			if (poolCur >= poolEnd)
				return false;
			const void* nul = memchr(poolCur, '\0', static_cast<size_t>(poolEnd - poolCur));
			if (!nul)
				return false;
			strTable.emplace_back(poolCur);
			poolCur = static_cast<const char*>(nul) + 1;
		}
		if (poolCur != poolEnd)
			return false;

		auto resolveStr = [&strTable](u32 idx, shared_str& out) noexcept -> bool {
			if (idx == STRTBL_NULL_STRING)
			{
				out = shared_str(0);
				return true;
			}
			if (idx >= strTable.size())
				return false;
			out = strTable[idx];
			return true;
		};

		const u8* cur = payload + hdr.stringPoolBytes;
		auto readPair = [&cur](u32& k, u32& v) noexcept {
			CopyMemory(&k, cur, sizeof(u32));
			cur += sizeof(u32);
			CopyMemory(&v, cur, sizeof(u32));
			cur += sizeof(u32);
		};

		outData.m_StringTable.clear();
		outData.m_string_key_binding.clear();

		for (u32 i = 0; i < hdr.tableCount; ++i)
		{
			u32 kIdx = 0, vIdx = 0;
			readPair(kIdx, vIdx);
			shared_str k, v;
			if (!resolveStr(kIdx, k) || !resolveStr(vIdx, v))
			{
				outData.m_StringTable.clear();
				outData.m_string_key_binding.clear();
				return false;
			}
			outData.m_StringTable.emplace(std::move(k), std::move(v));
		}

		for (u32 i = 0; i < hdr.keybindCount; ++i)
		{
			u32 kIdx = 0, vIdx = 0;
			readPair(kIdx, vIdx);
			shared_str k, v;
			if (!resolveStr(kIdx, k) || !resolveStr(vIdx, v))
			{
				outData.m_StringTable.clear();
				outData.m_string_key_binding.clear();
				return false;
			}
			outData.m_string_key_binding.emplace(std::move(k), std::move(v));
		}

		Msg("[StringTable Cache] Loaded %u entries (%u keybinds) for '%s' in %.1f ms",
			static_cast<u32>(outData.m_StringTable.size()),
			static_cast<u32>(outData.m_string_key_binding.size()),
			lang ? lang : "",
			timer.GetElapsed_sec() * 1000.f);
		return true;
	}

	static void SaveStringTableCache(LPCSTR lang, u64 fingerprint, const STRING_TABLE_DATA& data)
	{
		PROF_EVENT("CStringTable::SaveCache", PROF_CAT(IO));
		string_path cachePath;
		BuildStringTableCachePath(lang, cachePath);

		xr_unordered_flat_map<const str_value*, u32> strToIdx;
		strToIdx.reserve((data.m_StringTable.size() + data.m_string_key_binding.size()) * 2 + 64);
		xr_vector<u8> stringPool;
		stringPool.reserve(data.m_StringTable.size() * 64 + 4096);
		u32 stringCount = 0;

		auto internStr = [&](const shared_str& s) -> u32 {
			const str_value* sv = s._get();
			if (!sv)
				return STRTBL_NULL_STRING;
			auto it = strToIdx.find(sv);
			if (it != strToIdx.end())
				return it->second;
			const u32 idx = stringCount++;
			strToIdx.emplace(sv, idx);
			const char* cstr = sv->value ? sv->value : "";
			const size_t len = sv->value ? (static_cast<size_t>(sv->length) + 1) : 1; // include NUL terminator
			const size_t pos = stringPool.size();
			stringPool.resize(pos + len);
			CopyMemory(stringPool.data() + pos, cstr, len);
			return idx;
		};

		xr_vector<u32> pairs;
		pairs.reserve((data.m_StringTable.size() + data.m_string_key_binding.size()) * 2);
		for (const auto& kv : data.m_StringTable)
		{
			pairs.push_back(internStr(kv.first));
			pairs.push_back(internStr(kv.second));
		}
		for (const auto& kv : data.m_string_key_binding)
		{
			pairs.push_back(internStr(kv.first));
			pairs.push_back(internStr(kv.second));
		}

		const size_t pairsBytes = pairs.size() * sizeof(u32);
		const size_t totalBytes = sizeof(SStringTableCacheHeader) + stringPool.size() + pairsBytes;
		xr_vector<u8> fileBuf(totalBytes);

		u8* dst = fileBuf.data() + sizeof(SStringTableCacheHeader);
		if (!stringPool.empty())
		{
			CopyMemory(dst, stringPool.data(), stringPool.size());
			dst += stringPool.size();
		}
		if (pairsBytes)
		{
			CopyMemory(dst, pairs.data(), pairsBytes);
		}

		SStringTableCacheHeader hdr{};
		hdr.magic = STRTBL_CACHE_MAGIC;
		hdr.version = STRTBL_CACHE_VERSION;
		hdr.fingerprint = fingerprint;
		hdr.tableCount = static_cast<u32>(data.m_StringTable.size());
		hdr.keybindCount = static_cast<u32>(data.m_string_key_binding.size());
		hdr.stringCount = stringCount;
		hdr.stringPoolBytes = static_cast<u32>(stringPool.size());
		hdr.payloadCrc64 = Fnv1a64(fileBuf.data() + sizeof(SStringTableCacheHeader), totalBytes - sizeof(SStringTableCacheHeader));
		CopyMemory(fileBuf.data(), &hdr, sizeof(hdr));

		if (WriteFileAtomic(cachePath, fileBuf.data(), fileBuf.size()))
		{
			Msg("[StringTable Cache] Saved %u entries (%u keybinds) for '%s' (%u KB)",
				hdr.tableCount,
				hdr.keybindCount,
				lang ? lang : "",
				static_cast<u32>((totalBytes + 1023) / 1024));
		}
	}
#endif // !NO_FS_SCAN
}

CStringTable::CStringTable()
{
	Init();
}

void CStringTable::Destroy()
{
	xr_delete(pData);
}

void CStringTable::rescan()
{
	if (NULL != pData) return;
	Destroy();
	Init();
}

STRING_TABLE_DATA* CStringTable::getPData()
{
	return pData;
}

extern void refresh_npc_names();

// demonized: use english text if locale text string is missing
BOOL use_english_text_for_missing_translations = TRUE;
void CStringTable::Init()
{
	if (NULL != pData) return;

	pData = xr_new<STRING_TABLE_DATA>();

	//имя языка, если не задано (NULL), то первый <text> в <string> в XML
	pData->m_sLanguage = READ_IF_EXISTS(pSettings, r_string, "string_table", "language", "eng");

	bool loadedFromCache = false;
#ifndef NO_FS_SCAN
	const bool useCache = g_string_table_cache &&
		!Core.ParamsData.test(ECoreParams::no_string_cache) &&
		xr_FS != nullptr &&
		FS.path_exist("$app_data_root$");
	u64 cacheFingerprint = 0;
	if (useCache)
	{
		cacheFingerprint = ComputeStringTableFingerprint(pData->m_sLanguage.c_str(), use_english_text_for_missing_translations);
		loadedFromCache = TryLoadStringTableCache(pData->m_sLanguage.c_str(), cacheFingerprint, *pData);
	}
#endif

	if (!loadedFromCache)
	{
		// demonized: parse english files first, then they will be replaced by current locale
		if (use_english_text_for_missing_translations && xr_strcmp(pData->m_sLanguage, "eng") != 0) {
			FS_FileSet fset;
			string_path files_mask;
			xr_sprintf(files_mask, "text\\%s\\*.xml", "eng");
			FS.file_list(fset, "$game_config$", FS_ListFiles, files_mask);
			FS_FileSetIt fit = fset.begin();
			FS_FileSetIt fit_e = fset.end();

			for (; fit != fit_e; ++fit)
			{
				string_path fn, ext;
				_splitpath((*fit).name.c_str(), 0, 0, fn, ext);
				xr_strcat(fn, ext);

				Load(fn, "eng");
			}
		}

		//---
		FS_FileSet fset;
		string_path files_mask;
		xr_sprintf(files_mask, "text\\%s\\*.xml", pData->m_sLanguage.c_str());
		FS.file_list(fset, "$game_config$", FS_ListFiles, files_mask);
		FS_FileSetIt fit = fset.begin();
		FS_FileSetIt fit_e = fset.end();

		for (; fit != fit_e; ++fit)
		{
			string_path fn, ext;
			_splitpath((*fit).name.c_str(), 0, 0, fn, ext);
			xr_strcat(fn, ext);

			Load(fn);
		}
#ifdef DEBUG
		Msg("StringTable: loaded %d files", fset.size());
#endif // #ifdef DEBUG

#ifndef NO_FS_SCAN
		if (useCache && !pData->m_StringTable.empty())
		{
			SaveStringTableCache(pData->m_sLanguage.c_str(), cacheFingerprint, *pData);
		}
#endif
	}
	//---
	ReparseKeyBindings();

	//Discord
	snprintf(discord_strings.mainmenu, 128, xr_ToUTF8(*CStringTable().translate("st_main_menu")));
	snprintf(discord_strings.paused, 128, xr_ToUTF8(*CStringTable().translate("st_pause_menu")));
	snprintf(discord_strings.loading, 128, xr_ToUTF8(*CStringTable().translate("st_loading")));
	snprintf(discord_strings.health, 128, xr_ToUTF8(*CStringTable().translate("st_ui_health_sensor")));
	snprintf(discord_strings.dead, 128, xr_ToUTF8(*CStringTable().translate("st_player_dead")));
	snprintf(discord_strings.livesleft, 128, xr_ToUTF8(*CStringTable().translate("st_hardcore_lives_left")));
	snprintf(discord_strings.livesleftsingle, 128, xr_ToUTF8(*CStringTable().translate("st_hardcore_lives_left_single")));
	snprintf(discord_strings.livespossessed, 128, xr_ToUTF8(*CStringTable().translate("st_azazel_lives_possessed")));
	snprintf(discord_strings.livespossessedsingle, 128, xr_ToUTF8(*CStringTable().translate("st_azazel_lives_possessed_single")));
	snprintf(discord_strings.godmode, 128, xr_ToUTF8(*CStringTable().translate("st_godmode")));

	discord_gameinfo.ex_update = true;
}

void CStringTable::Load(LPCSTR xml_file_full, LPCSTR lang_in)
{
	LPCSTR lang = lang_in ? lang_in : pData->m_sLanguage.c_str();
	CUIXml uiXml;
	string_path _s;
	strconcat(sizeof(_s), _s, "text\\", lang);

	uiXml.Load(CONFIG_PATH, _s, xml_file_full);

	//общий список всех записей таблицы в файле
	int string_num = uiXml.GetNodesNum(uiXml.GetRoot(), "string");

	//walk the string nodes once instead of searching node i from the first child every time
	XML_NODE* string_node = NULL;
	for (int i = 0; i < string_num; ++i)
	{
		string_node = i ? string_node->NextSibling("string") : uiXml.GetRoot()->FirstChild("string");
		LPCSTR string_name = uiXml.ReadAttrib(string_node, "id", NULL);

		VERIFY3(pData->m_StringTable.find(string_name) == pData->m_StringTable.end(), "duplicate string table id",
		        string_name);

		LPCSTR string_text = uiXml.Read(string_node->FirstChild("text"), NULL);

		if (m_bWriteErrorsToLog && string_text)
			Msg("[string table] '%s' no translation in '%s'", string_name, lang);

		R_ASSERT3(string_text, "string table entry does not have a text", string_name);

		STRING_VALUE str_val = ParseLine(string_text, string_name, true);

		pData->m_StringTable[string_name] = str_val;
	}
}

void CStringTable::ReparseKeyBindings()
{
	if (!pData) return;
	STRING_TABLE_MAP_IT it = pData->m_string_key_binding.begin();
	STRING_TABLE_MAP_IT it_e = pData->m_string_key_binding.end();

	for (; it != it_e; ++it)
	{
		pData->m_StringTable[it->first] = ParseLine(*it->second, *it->first, false);
	}
}

void CStringTable::ReloadLanguage()
{
	if (0 == xr_strcmp(READ_IF_EXISTS(pSettings, r_string, "string_table", "language", "eng"), *(pData->m_sLanguage)))
		return;

	//reload language
	Destroy();
	Init();

	// Defer main menu UI reload to the next frame so active option/menu scripts
	// finish closing before m_startDialog is replaced (prevents ShowDialog UAF).
	if (MainMenu() && MainMenu()->IsActive())
	{
		MainMenu()->SetNeedReloadUI();
	}

	if (!g_pGameLevel)
		return;

	//refresh npc names
	refresh_npc_names();

	//reload language in other UIs
	if (g_hud)
		g_hud->OnScreenResolutionChanged();
}

STRING_VALUE CStringTable::ParseLine(LPCSTR str, LPCSTR skey, bool bFirst)
{
	//	LPCSTR str = "1 $$action_left$$ 2 $$action_right$$ 3 $$action_left$$ 4";
	xr_string res;
	int k = 0;
	const char* b;
#define ACTION_STR "$$ACTION_"

	//.	int LEN				= (int)xr_strlen(ACTION_STR);
#define LEN			9

	string256 buff;
	string256 srcbuff;
	bool b_hit = false;

	while ((b = strstr(str + k,ACTION_STR)) != 0)
	{
		buff[0] = 0;
		srcbuff[0] = 0;
		const char* e = strstr(b + LEN, "$$");
		if (!e)
			break;

		int len = (int)(e - b - LEN);
		res.append(str + k, b - str - k);
		if (len < 0 || len >= (int)sizeof(srcbuff))
		{
			res.append(b, (e + 2) - b);
			k = (int)((e + 2) - str);
			continue;
		}

		strncpy_s(srcbuff, b + LEN, len);
		srcbuff[len] = 0;
		GetActionAllBinding(srcbuff, buff, sizeof(buff));
		res.append(buff, xr_strlen(buff));

		k = (int)(b - str);
		k += len;
		k += LEN;
		k += 2;
		b_hit = true;
	};

	if (k < (int)xr_strlen(str))
	{
		res.append(str + k);
	}

	if (b_hit && bFirst) pData->m_string_key_binding[skey] = str;

	if (Core.april1)
	{
		res = std::regex_replace(res, std::regex("Anomal"), "Amomaw");
		res = std::regex_replace(res, std::regex("anomal"), "amomaw");
	}
	return STRING_VALUE(res.c_str());
}

STRING_VALUE CStringTable::translate(const STRING_ID& str_id) const
{
	VERIFY(pData);

	if (pData->m_StringTable.find(str_id) != pData->m_StringTable.end())
		return pData->m_StringTable[str_id];
	else
		return str_id;
}
