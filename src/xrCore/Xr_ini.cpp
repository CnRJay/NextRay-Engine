#include "stdafx.h"
#pragma hdrstop

#include "fs_internal.h"

#include <atomic>
#include <functional>
#include <regex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <algorithm>
#include <sstream>
#include "mezz_stringbuffer.h"

XRCORE_API CInifile const* pSettings = NULL;
XRCORE_API CInifile const* pSettingsAuth = NULL;

BOOL print_dltx_warnings = FALSE;

CInifile* CInifile::Create(const char* szFileName, BOOL ReadOnly)
{
	return xr_new<CInifile>(szFileName, ReadOnly);
}

void CInifile::Destroy(CInifile* ini)
{
	xr_delete(ini);
}

bool sect_pred(const CInifile::Sect& x, LPCSTR val) noexcept
{
	return xr_strcmp(x.Name, val) < 0;
};

//------------------------------------------------------------------------------
//Тело функций Inifile
//------------------------------------------------------------------------------
XRCORE_API BOOL _parse(LPSTR dest, LPCSTR src)
{
	BOOL bInsideSTR = false;
	if (src)
	{
		while (*src)
		{
			if (isspace((u8)*src))
			{
				if (bInsideSTR)
				{
					*dest++ = *src++;
					continue;
				}
				while (*src && isspace(*src))
				{
					++src;
				}
				continue;
			}
			else if (*src == '"')
			{
				bInsideSTR = !bInsideSTR;
			}
			*dest++ = *src++;
		}
	}
	*dest = 0;
	return bInsideSTR;
}

XRCORE_API void _decorate(LPSTR dest, LPCSTR src)
{
	if (src)
	{
		BOOL bInsideSTR = false;
		while (*src)
		{
			if (*src == ',')
			{
				if (bInsideSTR) { *dest++ = *src++; }
				else
				{
					*dest++ = *src++;
					*dest++ = ' ';
				}
				continue;
			}
			else if (*src == '"')
			{
				bInsideSTR = !bInsideSTR;
			}
			*dest++ = *src++;
		}
	}
	*dest = 0;
}

//------------------------------------------------------------------------------

BOOL CInifile::Sect::line_exist(LPCSTR L, LPCSTR* val)
{
	auto A = std::lower_bound(Data.begin(), Data.end(), L, item_comparator());
	if (A != Data.end() && xr_strcmp(*A->first, L) == 0)
	{
		if (val) *val = *A->second;
		return TRUE;
	}
	return FALSE;
}

// Initialize the static cache member
BOOL dltx_use_cache = TRUE;
XRCORE_API BOOL dltx_disk_cache = TRUE;
xr_unordered_flat_map<xr_string, CInifile::CachedIniData> CInifile::CachedData;
xrCriticalSection CInifile::CacheCS;

namespace
{
	static constexpr u32 DLTX_CACHE_MAGIC = 0x58544C44u; // 'DLTX'
	static constexpr u32 DLTX_CACHE_VERSION = 1u;
	static constexpr u32 DLTX_CACHE_NULL_STR = 0xFFFFFFFFu;
	static constexpr u64 DLTX_CACHE_MAX_BYTES = 256ULL * 1024ULL * 1024ULL;

#pragma pack(push, 1)
	struct SDltxCacheHeader
	{
		u32 magic;
		u32 version;
		u64 pathHash;
		u64 archiveSig;
		u32 flags;
		u32 fileDepCount;
		u32 dirScanDepCount;
		u32 sectionCount;
		u32 parentsCount;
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

	static inline void Fnv1a64MixBytes(u64& h, const void* data, size_t len) noexcept
	{
		h = Fnv1a64(data, len, h);
	}

	template <typename T>
	static inline void Fnv1a64MixVal(u64& h, const T& v) noexcept
	{
		h = Fnv1a64(&v, sizeof(v), h);
	}

	static inline bool HasLtxExtension(LPCSTR path) noexcept
	{
		if (!path)
			return false;
		const size_t len = xr_strlen(path);
		return len >= 4 && _stricmp(path + len - 4, ".ltx") == 0;
	}

	static xr_string NormalizePathLower(LPCSTR path)
	{
		xr_string res;
		if (!path || !path[0])
			return res;
		const size_t len = xr_strlen(path);
		res.resize(len);
		for (size_t i = 0; i < len; ++i)
		{
			unsigned char c = static_cast<unsigned char>(path[i]);
			if (c == '/')
				c = '\\';
			else if (c >= 'A' && c <= 'Z')
				c = static_cast<unsigned char>(c + ('a' - 'A'));
			res[i] = static_cast<char>(c);
		}
		return res;
	}

	static shared_str MakeLowerTrimmedFilename(LPCSTR path)
	{
		if (!path || !path[0])
			return shared_str("");

		const char* start = path;
		for (const char* p = path; *p; ++p)
		{
			if (*p == '\\' || *p == '/')
				start = p + 1;
		}

		auto isTrimWs = [](unsigned char c) noexcept {
			return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
		};

		const char* end = start + xr_strlen(start);
		while (start < end && isTrimWs(static_cast<unsigned char>(*start)))
			++start;
		while (end > start && isTrimWs(static_cast<unsigned char>(*(end - 1))))
			--end;

		const size_t len = static_cast<size_t>(end - start);
		if (len == 0)
			return shared_str("");

		char stackBuf[512];
		if (len < sizeof(stackBuf))
		{
			for (size_t i = 0; i < len; ++i)
			{
				const unsigned char c = static_cast<unsigned char>(start[i]);
				stackBuf[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
			}
			stackBuf[len] = 0;
			return shared_str(stackBuf);
		}

		xr_string heapBuf;
		heapBuf.resize(len);
		for (size_t i = 0; i < len; ++i)
		{
			const unsigned char c = static_cast<unsigned char>(start[i]);
			heapBuf[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
		}
		return shared_str(heapBuf.c_str());
	}

	static shared_str MakeLowerSlice(const char* begin, const char* end)
	{
		const size_t len = (end > begin) ? static_cast<size_t>(end - begin) : 0;
		char stackBuf[512];
		if (len < sizeof(stackBuf))
		{
			for (size_t i = 0; i < len; ++i)
			{
				const unsigned char c = static_cast<unsigned char>(begin[i]);
				stackBuf[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
			}
			stackBuf[len] = 0;
			return shared_str(stackBuf);
		}

		xr_string heapBuf;
		heapBuf.resize(len);
		for (size_t i = 0; i < len; ++i)
		{
			const unsigned char c = static_cast<unsigned char>(begin[i]);
			heapBuf[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
		}
		return shared_str(heapBuf.c_str());
	}

#ifndef NO_FS_SCAN
	static bool BuildDltxCachePath(LPCSTR fileName, string_path& outPath, u64& outPathHash)
	{
		if (!xr_FS || !FS.path_exist("$app_data_root$") || !fileName || !fileName[0])
			return false;

		const xr_string norm = NormalizePathLower(fileName);
		outPathHash = Fnv1a64(norm.data(), norm.size());

		string64 rel;
		xr_sprintf(rel, sizeof(rel), "cache\\dltx_%016llx.dltc", static_cast<unsigned long long>(outPathHash));
		FS.update_path(outPath, "$app_data_root$", rel);
		return true;
	}

	static u64 ComputeDirScanHash(const xr_vector<CLocatorAPI::SFileStamp>& stamps)
	{
		u64 h = 14695981039346656037ULL;
		const u32 count = static_cast<u32>(stamps.size());
		Fnv1a64MixVal(h, count);
		for (const auto& s : stamps)
		{
			const u32 nameLen = static_cast<u32>(s.name.size());
			Fnv1a64MixVal(h, nameLen);
			if (nameLen)
				Fnv1a64MixBytes(h, s.name.data(), nameLen);
			Fnv1a64MixVal(h, s.vfs);
			Fnv1a64MixVal(h, s.size_real);
			Fnv1a64MixVal(h, s.size_compressed);
			Fnv1a64MixVal(h, s.crc);
			Fnv1a64MixVal(h, s.modif64);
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

	struct SBinReader
	{
		const u8* cur = nullptr;
		const u8* end = nullptr;

		bool ReadBytes(void* dst, size_t n) noexcept
		{
			if (n > static_cast<size_t>(end - cur))
				return false;
			if (n)
				CopyMemory(dst, cur, n);
			cur += n;
			return true;
		}

		template <typename T>
		bool ReadVal(T& out) noexcept
		{
			return ReadBytes(&out, sizeof(T));
		}

		bool ReadString(xr_string& out, u32 maxLen)
		{
			u32 len = 0;
			if (!ReadVal(len) || len > maxLen || len > static_cast<size_t>(end - cur))
				return false;
			out.assign(reinterpret_cast<const char*>(cur), len);
			cur += len;
			return true;
		}
	};

	struct SBinWriter
	{
		xr_vector<u8>& buf;

		void WriteBytes(const void* src, size_t n)
		{
			if (!n)
				return;
			const size_t pos = buf.size();
			buf.resize(pos + n);
			CopyMemory(buf.data() + pos, src, n);
		}

		template <typename T>
		void WriteVal(const T& v)
		{
			WriteBytes(&v, sizeof(T));
		}

		void WriteString(const xr_string& s)
		{
			const u32 len = static_cast<u32>(s.size());
			WriteVal(len);
			if (len)
				WriteBytes(s.data(), len);
		}
	};
#endif // !NO_FS_SCAN
}

struct CInifile::SDltxDepRecorder
{
#ifndef NO_FS_SCAN
	struct SDirScanDep
	{
		xr_string dir;
		xr_string mask;
		u32 flags = 0;
		u32 matchCount = 0;
		u64 matchHash = 0;
	};

	xr_vector<CLocatorAPI::SFileStamp> fileDeps;
	xr_unordered_flat_set<xr_string> seenFiles;
	xr_vector<SDirScanDep> dirScanDeps;
	xr_unordered_flat_set<xr_string> seenScans;
	bool valid = true;

	void RecordFile(LPCSTR path)
	{
		if (!valid || !path || !path[0] || !xr_FS)
		{
			valid = false;
			return;
		}
		xr_string norm = NormalizePathLower(path);
		if (!seenFiles.emplace(norm).second)
			return;

		CLocatorAPI::SFileStamp st;
		if (!FS.get_file_stamp(norm.c_str(), st))
		{
			valid = false;
			return;
		}
		fileDeps.push_back(std::move(st));
	}

	void RecordDirScan(LPCSTR dir, u32 flags, LPCSTR mask)
	{
		if (!valid || !dir || !dir[0] || !xr_FS)
		{
			valid = false;
			return;
		}
		xr_string normDir = NormalizePathLower(dir);
		if (!normDir.empty() && normDir.back() != '\\')
			normDir.push_back('\\');
		xr_string normMask = mask ? NormalizePathLower(mask) : xr_string();

		xr_string key;
		key.reserve(normDir.size() + normMask.size() + 16);
		key += normDir;
		key.push_back('\x1f');
		key += normMask;
		char flagsBuf[16];
		xr_sprintf(flagsBuf, sizeof(flagsBuf), "\x1f%u", flags);
		key += flagsBuf;
		if (!seenScans.emplace(std::move(key)).second)
			return;

		xr_vector<CLocatorAPI::SFileStamp> stamps;
		FS.collect_file_stamps(normDir.c_str(), flags, normMask.empty() ? nullptr : normMask.c_str(), stamps);

		SDirScanDep dep;
		dep.dir = std::move(normDir);
		dep.mask = std::move(normMask);
		dep.flags = flags;
		dep.matchCount = static_cast<u32>(stamps.size());
		dep.matchHash = ComputeDirScanHash(stamps);
		dirScanDeps.push_back(std::move(dep));
	}
#else
	bool valid = false;
#endif
};

void CInifile::InvalidateCache(LPCSTR path) {
	if (path && path[0])
	{
		xr_string FileName(path);
		toLowerCase(FileName);
		{
			xrCriticalSectionGuard g(CacheCS);
			CachedData.erase(FileName);
		}
#ifndef NO_FS_SCAN
		string_path cachePath;
		u64 pathHash = 0;
		if (BuildDltxCachePath(path, cachePath, pathHash))
			DeleteFileA(cachePath);
#endif
	}
	else
	{
		{
			xrCriticalSectionGuard g(CacheCS);
			for (auto& p : CachedData)
			{
				p.second.data.clear();
				p.second.parents.clear();
			}
			CachedData.clear();
			CachedData.rehash(0);
		}
#ifndef NO_FS_SCAN
		if (xr_FS && FS.path_exist("$app_data_root$"))
		{
			string_path cacheDir;
			FS.update_path(cacheDir, "$app_data_root$", "cache\\");
			string_path pattern;
			strconcat(sizeof(pattern), pattern, cacheDir, "dltx_*.dltc");
			WIN32_FIND_DATAA ffd;
			HANDLE hFind = FindFirstFileA(pattern, &ffd);
			if (hFind != INVALID_HANDLE_VALUE)
			{
				do
				{
					if (!(ffd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
					{
						string_path full;
						strconcat(sizeof(full), full, cacheDir, ffd.cFileName);
						DeleteFileA(full);
					}
				} while (FindNextFileA(hFind, &ffd));
				FindClose(hFind);
			}
		}
#endif
	}
};

bool CInifile::TryLoadDiskCache()
{
#ifdef NO_FS_SCAN
	return false;
#else
	PROF_EVENT("CInifile::TryLoadDiskCache", PROF_CAT(IO));
	CTimer timer;
	timer.Start();

	string_path cachePath;
	u64 expectedPathHash = 0;
	if (!BuildDltxCachePath(m_file_name, cachePath, expectedPathHash))
		return false;

	xr_vector<u8> buf;
	if (!ReadWholeFile(cachePath, buf, DLTX_CACHE_MAX_BYTES))
		return false;

	if (buf.size() < sizeof(SDltxCacheHeader))
		return false;

	SDltxCacheHeader hdr{};
	CopyMemory(&hdr, buf.data(), sizeof(hdr));

	const u32 expectedFlags = m_flags.test(eReadOnly) ? 1u : 0u;
	if (hdr.magic != DLTX_CACHE_MAGIC ||
		hdr.version != DLTX_CACHE_VERSION ||
		hdr.pathHash != expectedPathHash ||
		hdr.flags != expectedFlags ||
		hdr.archiveSig != FS.get_archive_signature())
	{
		return false;
	}

	const u8* payload = buf.data() + sizeof(SDltxCacheHeader);
	const size_t payloadSize = buf.size() - sizeof(SDltxCacheHeader);
	if (Fnv1a64(payload, payloadSize) != hdr.payloadCrc64)
		return false;

	if (hdr.fileDepCount == 0 ||
		hdr.fileDepCount > 200000u ||
		hdr.dirScanDepCount > 200000u ||
		hdr.sectionCount > 2000000u ||
		hdr.parentsCount > 2000000u ||
		hdr.stringCount > 10000000u ||
		hdr.stringPoolBytes > payloadSize)
	{
		return false;
	}

	SBinReader rd{ payload, payload + payloadSize };

	// 1. Validate all file dependencies (zero syscalls)
	CLocatorAPI::SFileStamp curStamp;
	xr_string depPath;
	for (u32 i = 0; i < hdr.fileDepCount; ++i)
	{
		u32 vfs = 0, size_real = 0, size_compressed = 0, crc = 0;
		u64 modif64 = 0;
		if (!rd.ReadString(depPath, sizeof(string_path) - 1) || depPath.empty() ||
			!rd.ReadVal(vfs) || !rd.ReadVal(size_real) || !rd.ReadVal(size_compressed) ||
			!rd.ReadVal(crc) || !rd.ReadVal(modif64))
		{
			return false;
		}
		if (i == 0 && Fnv1a64(depPath.data(), depPath.size()) != expectedPathHash)
			return false;

		if (!FS.get_file_stamp(depPath.c_str(), curStamp) ||
			curStamp.vfs != vfs ||
			curStamp.size_real != size_real ||
			curStamp.size_compressed != size_compressed ||
			curStamp.crc != crc ||
			curStamp.modif64 != modif64)
		{
			return false;
		}
	}

	// 2. Validate all directory scan dependencies (zero syscalls)
	xr_vector<CLocatorAPI::SFileStamp> scanStamps;
	xr_string scanDir, scanMask;
	for (u32 i = 0; i < hdr.dirScanDepCount; ++i)
	{
		u32 scanFlags = 0, matchCount = 0;
		u64 matchHash = 0;
		if (!rd.ReadString(scanDir, sizeof(string_path) - 1) || scanDir.empty() ||
			!rd.ReadString(scanMask, sizeof(string_path) - 1) ||
			!rd.ReadVal(scanFlags) || !rd.ReadVal(matchCount) || !rd.ReadVal(matchHash))
		{
			return false;
		}
		FS.collect_file_stamps(scanDir.c_str(), scanFlags, scanMask.empty() ? nullptr : scanMask.c_str(), scanStamps);
		if (scanStamps.size() != matchCount || ComputeDirScanHash(scanStamps) != matchHash)
			return false;
	}

	// 3. Materialize deduplicated string table once into shared_str
	if (hdr.stringPoolBytes > static_cast<size_t>(rd.end - rd.cur))
		return false;
	if (hdr.stringPoolBytes == 0 && hdr.stringCount != 0)
		return false;

	if (hdr.stringCount > hdr.stringPoolBytes)
		return false;

	const char* poolCur = reinterpret_cast<const char*>(rd.cur);
	const char* const poolEnd = poolCur + hdr.stringPoolBytes;
	rd.cur += hdr.stringPoolBytes;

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
		if (idx == DLTX_CACHE_NULL_STR)
		{
			out = shared_str(0);
			return true;
		}
		if (idx >= strTable.size())
			return false;
		out = strTable[idx];
		return true;
	};

	auto failCleanup = [this]() -> bool {
		DATA.clear();
		SectionParentsMap.clear();
		m_section_index.clear();
		return false;
	};

	// 4. Populate DATA in exact sorted order
	if (static_cast<u64>(hdr.sectionCount) * 8ULL > static_cast<u64>(rd.end - rd.cur))
		return failCleanup();
	DATA.clear();
	DATA.reserve(hdr.sectionCount);
	for (u32 s = 0; s < hdr.sectionCount; ++s)
	{
		u32 nameIdx = 0, itemCount = 0;
		if (!rd.ReadVal(nameIdx) || !rd.ReadVal(itemCount) || itemCount > 1000000u ||
			static_cast<u64>(itemCount) * 20ULL > static_cast<u64>(rd.end - rd.cur))
			return failCleanup();

		DATA.emplace_back();
		Sect& sect = DATA.back();
		if (!resolveStr(nameIdx, sect.Name) || !sect.Name.c_str())
			return failCleanup();
		if (s > 0 && xr_strcmp(*DATA[s - 1].Name, *sect.Name) >= 0)
			return failCleanup();

		sect.Data.resize(itemCount);
		for (u32 k = 0; k < itemCount; ++k)
		{
			u32 firstIdx = 0, secondIdx = 0, filenameIdx = 0, insertionIndex = 0;
			s32 depth = 0;
			if (!rd.ReadVal(firstIdx) || !rd.ReadVal(secondIdx) || !rd.ReadVal(filenameIdx) ||
				!rd.ReadVal(depth) || !rd.ReadVal(insertionIndex))
			{
				return failCleanup();
			}
			Item& it = sect.Data[k];
			if (!resolveStr(firstIdx, it.first) || !it.first.c_str() ||
				!resolveStr(secondIdx, it.second) ||
				!resolveStr(filenameIdx, it.filename))
			{
				return failCleanup();
			}
			if (k > 0 && xr_strcmp(*sect.Data[k - 1].first, *it.first) > 0)
				return failCleanup();
			it.depth = depth;
			it.insertionIndex = insertionIndex;
		}
	}

	// 5. Populate SectionParentsMap in exact inheritance order
	if (static_cast<u64>(hdr.parentsCount) * 8ULL > static_cast<u64>(rd.end - rd.cur))
		return failCleanup();
	SectionParentsMap.clear();
	SectionParentsMap.reserve(hdr.parentsCount);
	for (u32 p = 0; p < hdr.parentsCount; ++p)
	{
		u32 sectNameIdx = 0, parentCount = 0;
		if (!rd.ReadVal(sectNameIdx) || !rd.ReadVal(parentCount) || parentCount > 100000u ||
			static_cast<u64>(parentCount) * 4ULL > static_cast<u64>(rd.end - rd.cur))
			return failCleanup();

		shared_str sectName;
		if (!resolveStr(sectNameIdx, sectName) || !sectName.c_str())
			return failCleanup();

		RStringVec parents;
		parents.resize(parentCount);
		for (u32 j = 0; j < parentCount; ++j)
		{
			u32 parentIdx = 0;
			if (!rd.ReadVal(parentIdx) || !resolveStr(parentIdx, parents[j]))
				return failCleanup();
		}
		SectionParentsMap.emplace(std::move(sectName), std::move(parents));
	}

	if (rd.cur != rd.end)
		return failCleanup();

	RebuildSectionIndex();
	Msg("[DLTX Cache] Loaded '%s' (%u sections, %u deps) in %.1f ms",
		m_file_name,
		static_cast<u32>(DATA.size()),
		hdr.fileDepCount,
		timer.GetElapsed_sec() * 1000.f);
	return true;
#endif // NO_FS_SCAN
}

void CInifile::SaveDiskCache(const SDltxDepRecorder& deps) const
{
#ifndef NO_FS_SCAN
	PROF_EVENT("CInifile::SaveDiskCache", PROF_CAT(IO));
	if (!deps.valid || deps.fileDeps.empty())
		return;

	string_path cachePath;
	u64 pathHash = 0;
	if (!BuildDltxCachePath(m_file_name, cachePath, pathHash))
		return;

	xr_unordered_flat_map<const str_value*, u32> strToIdx;
	strToIdx.reserve(DATA.size() * 4 + 256);
	xr_vector<u8> stringPool;
	stringPool.reserve(DATA.size() * 64 + 4096);
	u32 stringCount = 0;

	auto internStr = [&](const shared_str& s) -> u32 {
		const str_value* sv = s._get();
		if (!sv)
			return DLTX_CACHE_NULL_STR;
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

	xr_vector<u8> bodyBuf;
	bodyBuf.reserve(DATA.size() * 128 + 4096);
	SBinWriter bodyWr{ bodyBuf };

	// Sections
	for (const auto& sect : DATA)
	{
		bodyWr.WriteVal(internStr(sect.Name));
		const u32 itemCount = static_cast<u32>(sect.Data.size());
		bodyWr.WriteVal(itemCount);
		for (const auto& it : sect.Data)
		{
			bodyWr.WriteVal(internStr(it.first));
			bodyWr.WriteVal(internStr(it.second));
			bodyWr.WriteVal(internStr(it.filename));
			const s32 depth = static_cast<s32>(it.depth);
			bodyWr.WriteVal(depth);
			bodyWr.WriteVal(it.insertionIndex);
		}
	}

	// SectionParentsMap
	for (const auto& [sectName, parents] : SectionParentsMap)
	{
		bodyWr.WriteVal(internStr(sectName));
		const u32 parentCount = static_cast<u32>(parents.size());
		bodyWr.WriteVal(parentCount);
		for (const auto& parent : parents)
			bodyWr.WriteVal(internStr(parent));
	}

	// Assemble final file: Header + FileDeps + DirScanDeps + StringPool + Body
	xr_vector<u8> fileBuf;
	fileBuf.reserve(sizeof(SDltxCacheHeader) + deps.fileDeps.size() * 96 + deps.dirScanDeps.size() * 96 + stringPool.size() + bodyBuf.size());
	fileBuf.resize(sizeof(SDltxCacheHeader));
	SBinWriter wr{ fileBuf };

	for (const auto& dep : deps.fileDeps)
	{
		wr.WriteString(dep.name);
		wr.WriteVal(dep.vfs);
		wr.WriteVal(dep.size_real);
		wr.WriteVal(dep.size_compressed);
		wr.WriteVal(dep.crc);
		wr.WriteVal(dep.modif64);
	}

	for (const auto& scan : deps.dirScanDeps)
	{
		wr.WriteString(scan.dir);
		wr.WriteString(scan.mask);
		wr.WriteVal(scan.flags);
		wr.WriteVal(scan.matchCount);
		wr.WriteVal(scan.matchHash);
	}

	if (!stringPool.empty())
		wr.WriteBytes(stringPool.data(), stringPool.size());
	if (!bodyBuf.empty())
		wr.WriteBytes(bodyBuf.data(), bodyBuf.size());

	SDltxCacheHeader hdr{};
	hdr.magic = DLTX_CACHE_MAGIC;
	hdr.version = DLTX_CACHE_VERSION;
	hdr.pathHash = pathHash;
	hdr.archiveSig = FS.get_archive_signature();
	hdr.flags = m_flags.test(eReadOnly) ? 1u : 0u;
	hdr.fileDepCount = static_cast<u32>(deps.fileDeps.size());
	hdr.dirScanDepCount = static_cast<u32>(deps.dirScanDeps.size());
	hdr.sectionCount = static_cast<u32>(DATA.size());
	hdr.parentsCount = static_cast<u32>(SectionParentsMap.size());
	hdr.stringCount = stringCount;
	hdr.stringPoolBytes = static_cast<u32>(stringPool.size());
	hdr.payloadCrc64 = Fnv1a64(fileBuf.data() + sizeof(SDltxCacheHeader), fileBuf.size() - sizeof(SDltxCacheHeader));
	CopyMemory(fileBuf.data(), &hdr, sizeof(hdr));

	if (WriteFileAtomic(cachePath, fileBuf.data(), fileBuf.size()))
	{
		Msg("[DLTX Cache] Saved '%s' (%u sections, %u deps, %u KB)",
			m_file_name,
			static_cast<u32>(DATA.size()),
			static_cast<u32>(deps.fileDeps.size()),
			static_cast<u32>((fileBuf.size() + 1023) / 1024));
	}
#endif // !NO_FS_SCAN
}

void CInifile::InsertIntoDATA(xr_unordered_flat_map<shared_str, Items>& FinalData)
{
	DATA.reserve(FinalData.size());
	for (auto& SectPair : FinalData)
	{
        DATA.push_back({ SectPair.first, SectPair.second });
	}
	std::sort(DATA.begin(), DATA.end(), [](const Sect& a, const Sect& b)
	{
		return xr_strcmp(a.Name, b.Name) < 0;
	});
	RebuildSectionIndex();
}

void CInifile::RebuildSectionIndex()
{
	m_section_index.clear();
	if (DATA.size() < 32)
		return;
	m_section_index.reserve(DATA.size());
	for (u32 i = 0; i < u32(DATA.size()); ++i)
	{
		if (DATA[i].Name.size())
			m_section_index.emplace(std::string_view(DATA[i].Name.c_str(), DATA[i].Name.size()), i);
	}
}

int CInifile::FindSectionIndex(LPCSTR S) const
{
	if (!S || !S[0])
		return -1;
	if (!m_section_index.empty())
	{
		auto it = m_section_index.find(std::string_view(S));
		return (it != m_section_index.end()) ? int(it->second) : -1;
	}
	RootCIt I = std::lower_bound(DATA.begin(), DATA.end(), S, sect_pred);
	if (I != DATA.end() && xr_strcmp(*(*I).Name, S) == 0)
		return int(I - DATA.begin());
	return -1;
}

CInifile::CInifile(IReader* F, LPCSTR path
#ifndef _EDITOR
                   , allow_include_func_t allow_include_func
#endif
)
{
	PROF_EVENT("CInifile::CInifile IReader", PROF_CAT(IO));
	m_file_name[0] = 0;
	m_flags.zero();
	m_flags.set(eSaveAtEnd, FALSE);
	m_flags.set(eReadOnly, TRUE);
	m_flags.set(eOverrideNames, FALSE);
	Load(F, path
#ifndef _EDITOR
	     , allow_include_func
#endif
	);
}

CInifile::CInifile(LPCSTR szFileName,
                   BOOL ReadOnly,
                   BOOL bLoad,
                   BOOL SaveAtEnd,
                   u32 sect_count
#ifndef _EDITOR
                   , allow_include_func_t allow_include_func
#endif
)

{
	PROF_EVENT("CInifile::CInifile FileName", PROF_CAT(IO));
	if (szFileName && strstr(szFileName, "system"))
		Msg("-----loading %s", szFileName);

	m_file_name[0] = 0;
	m_flags.zero();
	if (szFileName)
		xr_strcpy(m_file_name, sizeof(m_file_name), szFileName);

	m_flags.set(eSaveAtEnd, SaveAtEnd);
	m_flags.set(eReadOnly, ReadOnly);

	if (bLoad)
	{
		// Find in cache and use it, skip initiating IReader.
		// Bypass cache when allow_include_func is set (e.g. pSettingsAuth) so filtered loads never hit unfiltered entries.
		bool canUseCache = dltx_use_cache && IsValidFileNameForCache();
#ifndef _EDITOR
		if (allow_include_func)
			canUseCache = false;
#endif
		if (canUseCache)
		{
			xr_string FileName(m_file_name);
			toLowerCase(FileName);

			xrCriticalSectionGuard g(CacheCS);
			auto CachedDataIt = CachedData.find(FileName);
			if (CachedDataIt != CachedData.end())
			{
				if (print_dltx_warnings)
					Msg("[DLTX] [%s] Found data in cache", m_file_name);
				DATA = CachedDataIt->second.data;
				SectionParentsMap = CachedDataIt->second.parents;
				RebuildSectionIndex();
				return;
			}
		}

		// Try on-disk binary DLTX cache for eligible read-only .ltx files
		if (canUseCache &&
			dltx_disk_cache &&
			!Core.ParamsData.test(ECoreParams::no_dltx_cache) &&
			m_flags.test(eReadOnly) &&
			HasLtxExtension(m_file_name))
		{
			if (TryLoadDiskCache())
			{
				xr_string FileName(m_file_name);
				toLowerCase(FileName);
				xrCriticalSectionGuard g(CacheCS);
				CachedData.emplace(std::move(FileName), CachedIniData{ DATA, SectionParentsMap });
				return;
			}
		}

		string_path path, folder;
		_splitpath(m_file_name, path, folder, 0, 0);
		xr_strcat(path, sizeof(path), folder);
		IReader* R = FS.r_open(szFileName);
		if (R)
		{
			if (sect_count)
				DATA.reserve(sect_count);
			Load(R, path
#ifndef _EDITOR
			     , allow_include_func
#endif
			);
			FS.r_close(R);
		}
	}
}

CInifile::~CInifile()
{
	if (!m_flags.test(eReadOnly) && m_flags.test(eSaveAtEnd))
	{
		if (!save_as())
			Log("!Can't save inifile:", m_file_name);
	}
}

void CInifile::insert_item(Sect* tgt, Item& I)
{
	// demonized
	// DLTX: add or remove item from the section parameter if it has a structure of "name = item1, item2, item3, ..."
	// >name = item will add item to the list
	// <name = item will remove item from the list
	if (*I.first)
	{
		ModifyListType op = static_cast<ModifyListType>(I.first.c_str()[0]);
		if (op == ModifyListType::Insert || op == ModifyListType::Remove)
		{
			// push_back then back because vector must be created first if it doesn't exist via []
			OverrideModifyListData[tgt->Name].push_back(I);
			OverrideModifyListData[tgt->Name].back().insertionIndex = OverrideModifyListData[tgt->Name].size();
			return;
		}
	}

	// Just push back items, will be filtered later
	I.insertionIndex = tgt->Data.size();
	tgt->Data.push_back(I);
}

IC BOOL is_empty_line_now(IReader* F)
{
	char* a0 = (char*)F->pointer() - 4;
	char* a1 = (char*)(F->pointer()) - 3;
	char* a2 = (char*)F->pointer() - 2;
	char* a3 = (char*)(F->pointer()) - 1;

	return (*a0 == 13) && (*a1 == 10) && (*a2 == 13) && (*a3 == 10);
};

// Regex pattern cache (thread_local so CInifile::Load is safe for parallel particle/config loading)
static const std::regex& GetCachedRegex(const xr_string& pattern)
{
	thread_local xr_unordered_flat_map<xr_string, std::regex> g_RegexCache;
	auto it = g_RegexCache.find(pattern);
	if (it == g_RegexCache.end())
	{
		auto result = g_RegexCache.emplace(pattern, std::regex(pattern.c_str()));
		return result.first->second;
	}
	return it->second;
}

// Helper function for efficient single-pass string trimming during read
static inline void TrimStringInPlace(xr_string& str)
{
	// Skip leading whitespace
	size_t start = 0;
	while (start < str.length() && isspace((u8)str[start]))
		++start;
	
	// Skip trailing whitespace
	size_t end = str.length();
	while (end > start && isspace((u8)str[end - 1]))
		--end;
	
	if (start > 0 || end < str.length())
	{
		str = str.substr(start, end - start);
	}
}

static void MergeParentSet(RStringVec* ParentsBase, RStringVec* ParentsOverride, bool bIncludeRemovers)
{
	// Optimized parent set merging using std::remove_if for O(n) complexity
	for (const auto& CurrentParentStr : *ParentsOverride)
	{
		const char* CurrentParent = CurrentParentStr.c_str();
		char first_char = *CurrentParent;
		bool bIsParentRemoval = (first_char == '!');

		// Build the opposite marker string more efficiently
		xr_string StaleParentString;
		StaleParentString.reserve(xr_strlen(CurrentParent) + 1);
		StaleParentString += (bIsParentRemoval ? "" : "!");
		StaleParentString += (CurrentParent + (bIsParentRemoval ? 1 : 0));

		// Use single-pass remove_if instead of reverse iteration with erase
		auto new_end = std::remove_if(ParentsBase->begin(), ParentsBase->end(),
			[&StaleParentString](const shared_str& item) {
				return xr_strcmp(item, StaleParentString.c_str()) == 0;
			});
		ParentsBase->erase(new_end, ParentsBase->end());

		// Insert new parent if not a remover or if including removers
		if (bIncludeRemovers || !bIsParentRemoval)
		{
			ParentsBase->push_back(CurrentParentStr);
		}
	}
};

void CInifile::loadFile(
		const string_path _fn,
		const string_path inc_path,
		const string_path name,
		string_path currentFileName,
		int depth
	#ifndef _EDITOR
		, allow_include_func_t allow_include_func
	#endif
	)
{
#ifndef _EDITOR
	if (!allow_include_func || allow_include_func(_fn))
#endif
	{
		IReader* I = FS.r_open(_fn);
		R_ASSERT3(I, "Can't find include file:", name);

#ifndef NO_FS_SCAN
		if (m_depRecorder)
			m_depRecorder->RecordFile(_fn);
#endif

		strcpy(currentFileName, name);

		LTXLoad(
			I,
			inc_path,
			false,
			currentFileName,
			depth
#ifndef _EDITOR
			, allow_include_func
#endif
		);

		FS.r_close(I);
	}
};

void CInifile::StashCurrentSection(
		Sect*& CurrentBase,
		Sect*& CurrentOverride,
		string_path currentFileName
	)
{
	// Store base section if exists
	if (CurrentBase)
	{
		auto SectIt = BaseData.find(CurrentBase->Name);
		if (SectIt != BaseData.end() && SectIt->first.equal(CurrentBase->Name))
		{
			Debug.fatal(DEBUG_INFO, "[DLTX] Duplicate section '%s' wasn't marked as an override.\n\nOverride section by prefixing it with '!' (![%s]) or give it a unique name.\n\nCheck this file and its DLTX mods:\n\"%s\",\nfile with section \"%s\",\nfile with duplicate \"%s\"", *CurrentBase->Name, *CurrentBase->Name, m_file_name, SectionToFilename[CurrentBase->Name].c_str(), currentFileName);
		}
		else
		{
			BaseData.emplace(CurrentBase->Name, *CurrentBase);
			SectionToFilename[CurrentBase->Name] = currentFileName;
		}
		xr_delete(CurrentBase);
	}

	// Store override section if exists
	if (CurrentOverride)
	{
		auto SectIt = OverrideData.find(CurrentOverride->Name);
		if (SectIt != OverrideData.end() && SectIt->first.equal(CurrentOverride->Name))
		{
			// Overwrite existing override data
			for (Item& CurrentItem : CurrentOverride->Data)
			{
				insert_item(&SectIt->second, CurrentItem);
			}

			OverrideToFilename[SectIt->first].insert(currentFileName);
		}
		else
		{
			OverrideData.emplace(CurrentOverride->Name, *CurrentOverride);
			OverrideToFilename[CurrentOverride->Name].insert(currentFileName);
		}
		xr_delete(CurrentOverride);
	}
};

void CInifile::SortAndFilterSection(Sect& Data)
{
	if (Data.Data.size() < 2) return;
	
	static shared_str DLTX_DELETE = "DLTX_DELETE";

	// 1. Sort by Key, then by Depth (Ascending), then by insertionOrder (Descending).
	std::sort(Data.Data.begin(), Data.Data.end(), [](const Item& a, const Item& b)
	{
		// Compare keys alpphabetically
		int res = xr_strcmp(a.first, b.first);
		if (res != 0) return res < 0;

		// Compare depths, lower depth wins
		if (a.depth != b.depth) return a.depth < b.depth;

		// Compare insertionIndex, higher wins
		return a.insertionIndex > b.insertionIndex;
	});

	// 2. Linear pass to keep the first (lowest depth) of each key group, but the item inserted last at that depth wins
	auto write_it = Data.Data.begin();
	for (auto read_it = Data.Data.begin(); read_it != Data.Data.end(); )
	{
		if (write_it != read_it)
		{
			*write_it = std::move(*read_it);
		}

		// Save the key pointer to skip duplicates
		shared_str current_key = write_it->first;
		++write_it;

		// Skip all other kv pairs
		++read_it;
		while (read_it != Data.Data.end() && read_it->first == current_key)
		{
			++read_it;
		}
	}
	Data.Data.erase(write_it, Data.Data.end());
}

// Single-pass LTXLoad that distinguishes override vs base data during parsing
void CInifile::LTXLoad (
		IReader* F,
		LPCSTR path,
		BOOL bIsRootFile,
		string_path currentFileName,
		int depth
#ifndef _EDITOR
		, allow_include_func_t allow_include_func
#endif
	)
{
	static shared_str DLTX_DELETE = "DLTX_DELETE";
	Sect* CurrentBase = 0;
	Sect* CurrentOverride = 0;
	MezzStringBuffer str;
	MezzStringBuffer str2;

	BOOL bInsideSTR = FALSE;
	BOOL bIsCurrentSectionOverride = FALSE;
	BOOL bHasLoadedModFiles = FALSE;
	const shared_str currentFileNameShared = MakeLowerTrimmedFilename(currentFileName);

	static auto InsertParentStringsInMap = [](shared_str SectionName, xr_unordered_flat_map<shared_str, RStringVec>& ParentMap)
	{
		auto It = ParentMap.find(SectionName);

		if (It == ParentMap.end())
		{
			auto result = ParentMap.emplace(SectionName, RStringVec());
			return &result.first->second;
		}

		return &It->second;
	};

	static auto GetParentsSetFromString = [](const char* ParentString, MezzStringBuffer& str2)
	{
		auto ParentSet = RStringVec();

		u32 ItemCount = _GetItemCount(ParentString);

		for (u32 i = 0; i < ItemCount; i++)
		{
			_GetItem(ParentString, i, str2, str2.GetSize());
			ParentSet.insert(ParentSet.end(), str2.GetBuffer());
		}

		return ParentSet;
	};

	// Optimized regex match with caching
	static auto GetRegexMatch = [](const xr_string& InputString, const xr_string& PatternString)
	{
		const std::regex& Pattern = GetCachedRegex(PatternString);
		std::smatch MatchResult;
		xr_string input = InputString.c_str();

		std::regex_search(input, MatchResult, Pattern);

		if (MatchResult.begin() == MatchResult.end())
		{
			return xr_string();
		}

		xr_string result = MatchResult.begin()->str().c_str();
		return result;
	};

	// Optimized regex full match with caching
	static auto IsFullRegexMatch = [](const xr_string& InputString, const xr_string& PatternString)
	{
		const std::regex& Pattern = GetCachedRegex(PatternString);
		return std::regex_match(InputString.c_str(), Pattern);
	};

	xr_unordered_flat_set<shared_str> sectionsMarkedForCreate;

	while (!F->eof() || (bIsRootFile && !bHasLoadedModFiles))
	{
		if (!F->eof())
		{
			F->r_string(str, str.GetSize());
			_Trim(str);
		}
		else if (!bHasLoadedModFiles && bIsRootFile)
		{
			StashCurrentSection(
				CurrentBase,
				CurrentOverride,
				currentFileName
			);
			bHasLoadedModFiles = TRUE;

			if (!m_file_name[0])
			{
				continue;
			}

			// Assemble paths and filename
			MezzStringBuffer split_drive;
			MezzStringBuffer split_dir;
			MezzStringBuffer split_name;
			MezzStringBuffer split_ext;

			_splitpath_s(m_file_name, split_drive, split_drive.GetSize(), split_dir, split_dir.GetSize(), split_name, split_name.GetSize(), split_ext, split_ext.GetSize());

			// DLTX mod overrides only apply to .ltx files; skip expensive directory scans on .pe/.pg/etc.
			if (split_ext[0] && _stricmp(split_ext, ".ltx") != 0)
			{
				continue;
			}

			xr_string FilePath = xr_string(split_drive) + xr_string(split_dir);
			xr_string FileName = split_name;

			// Collect matching mod files first; skip AmbiguousFiles scan when no mod overrides exist
			const xr_string modMask = "mod_" + FileName + "_*.ltx";
			FS_FileSet ModFiles;
			FS.file_list(ModFiles, FilePath.c_str(), FS_ListFiles, modMask.c_str());
#ifndef NO_FS_SCAN
			if (m_depRecorder)
				m_depRecorder->RecordDirScan(FilePath.c_str(), FS_ListFiles, modMask.c_str());
#endif
			if (ModFiles.empty())
			{
				continue;
			}

			// Collect all files that could potentially be confused as a root file by our mod files
			const xr_string ambMask = FileName + "_*.ltx";
			FS_FileSet AmbiguousFiles;
			FS.file_list(AmbiguousFiles, FilePath.c_str(), FS_ListFiles, ambMask.c_str());
#ifndef NO_FS_SCAN
			if (m_depRecorder)
				m_depRecorder->RecordDirScan(FilePath.c_str(), FS_ListFiles, ambMask.c_str());
#endif

			// Found mod files, set depth lower than base
			int d = -200;
			int dt = -200;
			for (auto It = ModFiles.begin(); It != ModFiles.end(); ++It)
			{
				xr_string ModFileName = It->name.c_str();

				// Determine if we should load this mod file, or if it's meant for a different root file
				// Fast exact prefix/suffix check matching "mod_<stem>_.+.ltx" without std::regex compilation overhead
				static auto bIsModfileMeantForMeFunc = [](const FS_FileSet& AmbiguousFiles, const xr_string& ModFileName)
				{
					const size_t modLen = ModFileName.size();
					if (modLen < 10 || strncmp(ModFileName.c_str(), "mod_", 4) != 0 ||
						_stricmp(ModFileName.c_str() + modLen - 4, ".ltx") != 0)
						return true;

					for (auto It2 = AmbiguousFiles.begin(); It2 != AmbiguousFiles.end(); ++It2)
					{
						const char* amb = It2->name.c_str();
						const size_t ambLen = It2->name.size();
						if (ambLen <= 4 || _stricmp(amb + ambLen - 4, ".ltx") != 0)
							continue;
						const size_t stemLen = ambLen - 4;
						// Need "mod_" (4) + stem (stemLen) + "_" (1) + at least 1 char + ".ltx" (4)
						if (modLen >= 4 + stemLen + 1 + 1 + 4 &&
							memcmp(ModFileName.c_str() + 4, amb, stemLen) == 0 &&
							ModFileName[4 + stemLen] == '_')
						{
							return false;
						}
					}

					return true;
				};
				bool bIsModfileMeantForMe = bIsModfileMeantForMeFunc(AmbiguousFiles, ModFileName);

				if (!bIsModfileMeantForMe)
				{
					continue;
				}

				xr_string ModFileNameStr = ModFileName.c_str();
				loadFile(
					(FilePath + ModFileNameStr).c_str(),
					FilePath.c_str(),
					ModFileName.c_str(),
					currentFileName,
					d
#ifndef _EDITOR
					, allow_include_func
#endif
				);
				d += dt;
			}

			continue;
		}
		xr_string currentLine;
		if (print_dltx_warnings)
			currentLine = str;

		// Parse comment - single pass instead of multiple strchr calls
		LPSTR comm = strchr(str, ';');
		LPSTR comm_1 = strchr(str, '/');

		if (comm_1 && (*(comm_1 + 1) == '/') && ((!comm) || (comm && (comm_1 < comm))))
		{
			comm = comm_1;
		}

#ifdef DEBUG
		LPSTR comment = 0;
#endif
		if (comm)
		{
			// Check if comment is within quotes
			char quot = '"';
			bool in_quot = false;

			LPCSTR q1 = strchr(str, quot);
			if (q1 && q1 < comm)
			{
				LPCSTR q2 = strchr(++q1, quot);
				if (q2 && q2 > comm)
					in_quot = true;
			}

			if (!in_quot)
			{
				*comm = 0;
#ifdef DEBUG
				comment = comm + 1;
#endif
			}
		}

		_Trim(str);

		static auto isOverrideSection = [](char* str)
		{
			return strstr(str, "![") == &str[0];
		};

		static auto isSafeOverrideSection = [](char* str)
		{
			return strstr(str, "@[") == &str[0];
		};

		static auto isModSection = [](char* str)
		{
			return isOverrideSection(str) || isSafeOverrideSection(str);
		};

		if (str[0] && (str[0] == '#') && strstr(str, "#include"))
		{
			string_path inc_name;
			R_ASSERT(path && path[0]);
			if (_GetItem(str, 1, inc_name, '"'))
			{
				string_path fn, inc_path, folder;
				strconcat(sizeof(fn), fn, path, inc_name);
				_splitpath(fn, inc_path, folder, 0, 0);
				xr_strcat(inc_path, sizeof(inc_path), folder);

				if (strstr(inc_name, "*.ltx"))
				{
					FS_FileSet fset;
					FS.file_list(fset, inc_path, FS_ListFiles, inc_name);
#ifndef NO_FS_SCAN
					if (m_depRecorder)
						m_depRecorder->RecordDirScan(inc_path, FS_ListFiles, inc_name);
#endif

					for (FS_FileSet::iterator it = fset.begin(); it != fset.end(); it++)
					{
						LPCSTR _name = it->name.c_str();
						string_path _fn;
						strconcat(sizeof(_fn), _fn, inc_path, _name);

						// Include file, increase depth by 1 from either mod file or base file
						loadFile(
							_fn,
							inc_path,
							_name,
							currentFileName,
							depth + 1
#ifndef _EDITOR
							, allow_include_func
#endif
						);
					}
				}
				// Include file, increase depth by 1 from either mod file or base file
				else
					loadFile(
						fn,
						inc_path,
						inc_name,
						currentFileName,
						depth + 1
#ifndef _EDITOR
						, allow_include_func
#endif
					);
			}

			continue;
		}
		else if (str[0] && strstr(str, "!![") == &str[0])
		{
			// Section delete
			StashCurrentSection(
				CurrentBase,
				CurrentOverride,
				currentFileName
			);

			u32 SectionNameStartPos = 3;
			const char* closingBracket = strchr(str, ']');
			R_ASSERT3(closingBracket, "Bad ini section found: ", str);
			const shared_str SecName = MakeLowerSlice(str + SectionNameStartPos, closingBracket);
			Msg("[DLTX] [%s] Encountered %s, mark section to delete", m_file_name, str.GetBuffer());
			SectionsToDelete.insert(SecName);

			continue;
		}
		else if ((str[0] && (str[0] == '[')) || isModSection(str))
		{
			// New section - stash previous
			StashCurrentSection(
				CurrentBase,
				CurrentOverride,
				currentFileName
			);

			u32 SectionNameStartPos = (isModSection(str) ? 2 : 1);
			const char* closingBracket = strchr(str, ']');
			R_ASSERT3(closingBracket, "Bad ini section found: ", str);
			const shared_str SecName = MakeLowerSlice(str + SectionNameStartPos, closingBracket);

			bIsCurrentSectionOverride = false;
			if (isOverrideSection(str))
			{
				bIsCurrentSectionOverride = true;
			}
			else if (isSafeOverrideSection(str))
			{
				bIsCurrentSectionOverride = true;
				auto SectIt = BaseData.find(SecName);
				if (SectIt == BaseData.end())
				{
					sectionsMarkedForCreate.insert(SecName);
				}
			}

			// Create appropriate section (base or override)
			if (bIsCurrentSectionOverride)
			{
				CurrentOverride = xr_new<Sect>();
				CurrentOverride->Name = SecName;
			}
			else
			{
				CurrentBase = xr_new<Sect>();
				CurrentBase->Name = SecName;
			}

			R_ASSERT3(strchr(str, ']'), "Bad ini section found: ", str);

			// Handle section inheritance
			LPCSTR inherited_names = strstr(str, "]:");
			if (0 != inherited_names)
			{
				VERIFY2(m_flags.test(eReadOnly), "Allow for readonly mode only.");
				inherited_names += 2;

				auto CurrentParents = GetParentsSetFromString(
					inherited_names,
					str2
				);

				if (bIsCurrentSectionOverride)
				{
					auto* SectionParents = InsertParentStringsInMap(SecName, OverrideParentDataMap);
					MergeParentSet(SectionParents, &CurrentParents, true);
				}
				else
				{
					auto* SectionParents = InsertParentStringsInMap(SecName, BaseParentDataMap);
					MergeParentSet(SectionParents, &CurrentParents, true);
				}
			}

			continue;
		}
		else if (str[0] && str[0] != ';')
		{
			// name = value
			bool bIsDelete = str[0] == '!';

			MezzStringBuffer value_raw;
			char* name = (char*)(str + (bIsDelete ? 1 : 0));
			char* t = strchr(name, '=');
			if (t)
			{
				*t = 0;
				_Trim(name);
				++t;
				xr_strcpy(value_raw, value_raw.GetSize(), t);
				bInsideSTR = _parse(str2, value_raw);
				if (bInsideSTR)
				{
					while (bInsideSTR)
					{
						xr_strcat(value_raw, value_raw.GetSize(), "\r\n");
						MezzStringBuffer str_add_raw;
						F->r_string(str_add_raw, str_add_raw.GetSize());
						R_ASSERT2(
							xr_strlen(value_raw) + xr_strlen(str_add_raw) < value_raw.GetSize(),
							make_string(
								"Incorrect inifile format: section[%s], variable[%s]. Odd number of quotes (\") found, but should be even."
								,
								(CurrentBase ? CurrentBase->Name.c_str() : (CurrentOverride ? CurrentOverride->Name.c_str() : "unknown")),
								name
							)
						);
						xr_strcat(value_raw, value_raw.GetSize(), str_add_raw);
						bInsideSTR = _parse(str2, value_raw);
						if (bInsideSTR)
						{
							if (is_empty_line_now(F))
								xr_strcat(value_raw, value_raw.GetSize(), "\r\n");
						}
					}
				}
			}
			else
			{
				_Trim(name);
				str2[0] = 0;
			}

			Item I;
			I.first = (name[0] ? name : NULL);
			if (!I.first)
			{
                if (print_dltx_warnings)
				    Msg("~[DLTX] WARNING: Malformed line %s in file %s, can't get key name, skipping, section data might be altered unexpectedly", currentLine.c_str(), currentFileName);
				continue;
			}
			I.second = bIsDelete ? DLTX_DELETE.c_str() : (str2[0] ? str2.GetBuffer() : NULL);

			I.filename = currentFileNameShared;
			I.depth = depth;

			if (*I.first || *I.second)
			{
				// Insert into appropriate current section
				if (CurrentBase)
					insert_item(CurrentBase, I);
				if (CurrentOverride)
					insert_item(CurrentOverride, I);
			}

			continue;
		}
	}

	StashCurrentSection(
		CurrentBase,
		CurrentOverride,
		currentFileName
	);

	// Create empty sections that were marked with @[ and weren't defined normally
	for (auto& SecName : sectionsMarkedForCreate)
	{
		auto SectIt = BaseData.find(SecName);
		if (SectIt == BaseData.end())
		{
			CurrentBase = xr_new<Sect>();
			CurrentBase->Name = SecName.c_str();
			BaseData.emplace(CurrentBase->Name, *CurrentBase);
			OverrideToFilename[CurrentBase->Name].insert(currentFileName);
			SectionToFilename[CurrentBase->Name] = currentFileName;
			xr_delete(CurrentBase);
		}
	}
};

CInifile::Items CInifile::MergeSections(
		const CInifile::Items& BaseItems,
		const CInifile::Items& OverrideItems,
		xr_unordered_flat_set<shared_str>& DeletedItems,
		bool IsMergingBaseAndMod
	)
{
	static shared_str DLTX_DELETE = "DLTX_DELETE";

	Items Result;
	Result.reserve(BaseItems.size() + OverrideItems.size());
	auto b_it = BaseItems.begin();
	auto o_it = OverrideItems.begin();

	while (b_it != BaseItems.end() || o_it != OverrideItems.end())
	{
		// 1. Handle end of streams
		if (b_it == BaseItems.end()) 
		{
			if (o_it->second == DLTX_DELETE)
			{
				if (IsMergingBaseAndMod)
				{
					DeletedItems.insert(o_it->first);
				}
			}
			else
			{
				Result.push_back(*o_it);	
			}

			o_it++;
			continue;
		}

		if (o_it == OverrideItems.end()) 
		{ 
			Result.push_back(*b_it++);
			continue; 
		}

		// 2. Compare Keys
		int cmp = xr_strcmp(b_it->first, o_it->first);

		if (cmp < 0)
		{
			// Base has a key that Override doesn't touch. Keep it.
			Result.push_back(*b_it++);
		}
		else if (cmp > 0)
		{
			// Override has a new key. Add it.
			// Check for DLTX_DELETE token and in Base+Mod merge, Add to DeletedItems for later CSV processing
			if (o_it->second == DLTX_DELETE)
			{
				if (IsMergingBaseAndMod)
				{
					DeletedItems.insert(o_it->first);
				}
			}
			else
			{
				Result.push_back(*o_it);
			}
			o_it++;
		}
		else
		{
			// Collision, key exists in both.
			// Override wins
			// Check for DLTX_DELETE token and
			// 1. In Base+Mod merge, Add to DeletedItems for later CSV processing
			// 2. In Parent+Base check, push Parent KV pair
			if (o_it->second == DLTX_DELETE)
			{
				if (IsMergingBaseAndMod)
				{
					DeletedItems.insert(o_it->first);
				}
				else
				{
					Result.push_back(*b_it);
				}
			}
			else
			{
				Result.push_back(*o_it);
			}
				
			o_it++;
			b_it++;
		}
	}
	return Result;
}

CInifile::Items CInifile::EvaluateSection(
	shared_str SectionName,
	EvaluationsContext& Evaluations,
	string_path currentFileName
)
{
	auto cache_it = Evaluations.ResolvedCache.find(SectionName);
	if (cache_it != Evaluations.ResolvedCache.end())
	{
		return cache_it->second;
	}

	if (Evaluations.IsInStack(SectionName))
	{
		Debug.fatal(DEBUG_INFO, "[DLTX] Section '%s' has cyclical dependencies. Cycle loop %s. Check this file and its DLTX mods: %s, mod file %s",
			SectionName.c_str(),
			Evaluations.GetRecursionStackAsString().c_str(),
			m_file_name,
			currentFileName
		);
	}

	Evaluations.RecursionStack.push_back(SectionName);

	static shared_str DLTX_DELETE = "DLTX_DELETE";

	auto BaseParentsIt = BaseParentDataMap.find(SectionName);
	auto OverrideParentsIt = OverrideParentDataMap.find(SectionName);

	auto* BaseParents = (BaseParentsIt != BaseParentDataMap.end()) ? &BaseParentsIt->second : nullptr;
	auto* OverrideParents = (OverrideParentsIt != OverrideParentDataMap.end()) ? &OverrideParentsIt->second : nullptr;

	// Create base parents map if override parents exist
	if (OverrideParents && !BaseParents)
	{
		auto result = BaseParentDataMap.emplace(SectionName, RStringVec());
		BaseParentsIt = BaseParentDataMap.find(SectionName);
		BaseParents = (BaseParentsIt != BaseParentDataMap.end()) ? &BaseParentsIt->second : nullptr;
		MergeParentSet(BaseParents, OverrideParents, false);
	}
	else if (BaseParents && OverrideParents)
	{
		MergeParentSet(BaseParents, OverrideParents, false);
	}

	Items ResolvedParents;
	xr_unordered_flat_set<shared_str> DeletedItems;
	if (BaseParents)
	{
		for (const auto& parent : *BaseParents)
		{
			auto BaseDataIt = BaseData.find(parent);
			if (BaseDataIt == BaseData.end())
			{
				auto OverrideDataIt = OverrideData.find(parent);
				if (OverrideDataIt != OverrideData.end())
				{
                    if (print_dltx_warnings)
                    {
                        Msg("~[DLTX] WARNING: Section '%s' has parent '%s' that is defined as Override. Creating parent for backwards compatibility. Check this file and its DLTX mods: %s, mod file %s",
                            SectionName.c_str(),
                            parent.c_str(),
                            m_file_name,
                            currentFileName
                        );
                    }
					BaseData[parent].Name = parent;
				}
				else
				{
                    if (print_dltx_warnings)
                    {
                        Msg("~[DLTX] WARNING: Section '%s' inherits from non-existent section '%s'. Creating fallback empty parent section. Check this file and its DLTX mods: %s, mod file %s",
                            SectionName.c_str(),
                            parent.c_str(),
                            m_file_name,
                            currentFileName
                        );
                    }
					BaseData[parent].Name = parent;
				}
			}
			Items ParentData = EvaluateSection(parent, Evaluations, currentFileName);
			ResolvedParents = MergeSections(ResolvedParents, ParentData, DeletedItems, false);
		}
	}

	Items ResolvedBaseAndMods = BaseData[SectionName].Data;
	auto o_it = OverrideData.find(SectionName);
	if (o_it != OverrideData.end())
	{
		ResolvedBaseAndMods = MergeSections(ResolvedBaseAndMods, o_it->second.Data, DeletedItems, true);
		OverrideData.erase(o_it);
	}
	Items CurrentResult = MergeSections(ResolvedParents, ResolvedBaseAndMods, DeletedItems, false);

	// Optimized list splitting and joining with reduced allocations
	static auto split_list = [](shared_str items, char delimiter = ',')
	{
		xr_vector<std::string_view> vec;
		vec.reserve(16);  // Pre-allocate for typical list sizes

		const char* str = items.c_str();
		if (!str || *str == '\0') return vec;

		const char* start = str;
		const char* current = str;

		while (true)
		{
			if (*current == delimiter || *current == '\0')
			{
				// Calculate range
				const char* t_start = start;
				const char* t_end = current;

				// Trim leading whitespace
				while (t_start < t_end && isspace((unsigned char)*t_start)) t_start++;
				// Trim trailing whitespace
				while (t_end > t_start && isspace((unsigned char)*(t_end - 1))) t_end--;

				// Only add if not empty (handles ", ,")
				if (t_start < t_end)
				{
					vec.emplace_back(t_start, t_end - t_start);
				}

				if (*current == '\0') break;
				start = current + 1;
			}
			current++;
		}

		return vec;
	};

	// Store result back - optimized join with pre-calculated capacity
	static auto join_list = [](const xr_vector<std::string_view>& items_vec, char delimiter = ',')
	{
		if (items_vec.empty())
			return xr_string();

		// 1. Calculate exact size (avoiding the +delimiter on the last element)
		size_t total_size = 0;
		for (const auto& i : items_vec)
			total_size += i.length();

		total_size += (items_vec.size() - 1); // space for delimiters

		// 2. Build the string
		xr_string ret;
		ret.reserve(total_size);

		for (size_t idx = 0; idx < items_vec.size(); ++idx)
		{
			if (idx > 0)
				ret.push_back(delimiter);

			ret.append(items_vec[idx]);
		}
		return ret;
	};

	// Process list modifications
	if (OverrideModifyListData.find(SectionName) != OverrideModifyListData.end())
	{
		// 1. Pre-sort the modifications by key (ignoring the > / < prefix for the sort) and insertionIndex
		// This allows us to walk through CurrentSect.Data and OverrideModifyListData simultaneously.
		auto& overrideData = OverrideModifyListData[SectionName];
		if (!overrideData.empty())
		{
			std::sort(overrideData.begin(), overrideData.end(), [](const Item& a, const Item& b)
			{
				int res = xr_strcmp((*a.first) + 1, (*b.first) + 1);
				if (res != 0) return res < 0;

				// Preserve original file and line order
				return a.insertionIndex < b.insertionIndex;
			});

			Items result;
			result.reserve(CurrentResult.size() + overrideData.size());

			auto data_it = CurrentResult.begin();
			auto mod_it = overrideData.begin();

			while (data_it != CurrentResult.end() || mod_it != overrideData.end())
			{
				// If we have a modification, check if it's valid (has a value)
				if (mod_it != overrideData.end()) {
					if (mod_it->second == NULL) {
						mod_it++; // Skip modification with empty value
						continue;
					}
				}

				// Find the current "Active Key" to process
				shared_str active_key;
				if (mod_it != overrideData.end() && data_it != CurrentResult.end())
				{
					shared_str mod_key = ((*mod_it->first) + 1);
					int cmp = xr_strcmp(data_it->first, mod_key);
					active_key = (cmp <= 0) ? data_it->first : mod_key;
				}
				else if (mod_it != overrideData.end())
					active_key = ((*mod_it->first) + 1);
				else
					active_key = data_it->first;

				// 2. Identify if we have an existing item and any mods for this key
				Item* existing = (data_it != CurrentResult.end() && data_it->first == active_key) ? &(*data_it) : nullptr;

				// 3. Process all mods for this specific key in a sub-loop
				if (mod_it != overrideData.end() && xr_strcmp((*mod_it->first) + 1, active_key) == 0)
				{
					// Check if this is a new entry or a modification
					Item working_item;
					bool exists_in_output = false;

					if (existing)
					{
						working_item = std::move(*existing);
						exists_in_output = true;
						data_it++;
					}
					else
					{
						// Check deletedItems block for brand new keys
						if (DeletedItems.find(active_key) == DeletedItems.end())
						{
							working_item.first = active_key;
							working_item.second = ""; // Start empty
							exists_in_output = true;
						}
					}

					// Apply all mods for this key (e.g., <item, then >newitem1, then >newitem3)
					while (mod_it != overrideData.end() && xr_strcmp((*mod_it->first) + 1, active_key) == 0)
					{
						if (exists_in_output && mod_it->second != NULL)
						{
							ModifyListType op = static_cast<ModifyListType>((*mod_it->first)[0]);

							auto sect_it_items_vec = split_list(working_item.second);
							auto I_items_vec = split_list(mod_it->second);

							if (op == ModifyListType::Insert)
							{
								for (const auto& item : I_items_vec)
								{
									sect_it_items_vec.push_back(item);
								}
							}
							else if (op == ModifyListType::Remove)
							{
								sect_it_items_vec.erase(std::remove_if(sect_it_items_vec.begin(), sect_it_items_vec.end(), [&I_items_vec](std::string_view existing_item)
								{
									// Check if the existing item is in our "to remove" list
									return std::find(I_items_vec.begin(), I_items_vec.end(), existing_item) != I_items_vec.end();
								}), sect_it_items_vec.end());
							}

							working_item.second = join_list(sect_it_items_vec).c_str();
							working_item.filename = mod_it->filename;
						}
						mod_it++;
					}

					if (exists_in_output && working_item.second.size())
					{
						result.push_back(std::move(working_item));
					}
				}
				else
				{
					// No mods for this key, just move the data item if it exists
					if (existing)
					{
						result.push_back(std::move(*data_it));
						data_it++;
					}
				}
			}

			CurrentResult.swap(result);
		}
	}

	Evaluations.RecursionStack.pop_back();
	CurrentResult.shrink_to_fit();
	return Evaluations.ResolvedCache[SectionName] = std::move(CurrentResult);
};

void CInifile::Load(IReader* F, LPCSTR path
#ifndef _EDITOR
                    , allow_include_func_t allow_include_func
#endif
)
{
	R_ASSERT(F);
	
	static shared_str DLTX_DELETE = "DLTX_DELETE";
	string_path currentFileName;

	currentFileName[0] = 0;
	if (m_file_name[0])
	{
		// Assemble paths and filename
		MezzStringBuffer split_drive;
		MezzStringBuffer split_dir;
		MezzStringBuffer split_name;
		MezzStringBuffer split_ext;

		_splitpath_s(m_file_name, split_drive, split_drive.GetSize(), split_dir, split_dir.GetSize(), split_name, split_name.GetSize(), split_ext, split_ext.GetSize());

		xr_string FileName = xr_string(split_name) + xr_string(split_ext);
		strcpy(currentFileName, FileName.c_str());
	}

	// Record file & directory scan dependencies for eligible read-only .ltx disk caching
	bool canWriteDiskCache =
		dltx_use_cache &&
		dltx_disk_cache &&
		!Core.ParamsData.test(ECoreParams::no_dltx_cache) &&
		IsValidFileNameForCache() &&
		m_flags.test(eReadOnly) &&
		HasLtxExtension(m_file_name);
#ifndef _EDITOR
	if (allow_include_func)
		canWriteDiskCache = false;
#endif
#ifdef NO_FS_SCAN
	canWriteDiskCache = false;
#endif

	SDltxDepRecorder depRecorder;
	struct SDepRecorderGuard
	{
		SDltxDepRecorder*& slot;
		~SDepRecorderGuard() { slot = nullptr; }
	} depGuard{ m_depRecorder };
#ifndef NO_FS_SCAN
	if (canWriteDiskCache && xr_FS && FS.path_exist("$app_data_root$"))
	{
		m_depRecorder = &depRecorder;
		depRecorder.RecordFile(m_file_name);
	}
	else
	{
		canWriteDiskCache = false;
	}
#endif

	// CRITICAL OPTIMIZATION: Single-pass load instead of double read
	// Parse both base and override data in one pass
	// Start with depth 0
	LTXLoad(
		F,
		path,
		true,
		currentFileName,
		0
#ifndef _EDITOR
		, allow_include_func
#endif
	);
	m_depRecorder = nullptr;

	// Sort items by depth and name
	for (auto& [k, v] : BaseData)
		SortAndFilterSection(v);
	for (auto& [k, v] : OverrideData)
		SortAndFilterSection(v);

	// Merge base and override data together
	EvaluationsContext Evaluations;
	Evaluations.ResolvedCache.reserve(BaseData.size() + OverrideData.size());
	RStringVec BaseDataSectionNames;
	BaseDataSectionNames.reserve(BaseData.size());
	for (const auto& SectPair : BaseData)
	{
		BaseDataSectionNames.push_back(SectPair.first);
	}
	for (const auto& SectName : BaseDataSectionNames)
	{
		EvaluateSection(SectName, Evaluations, currentFileName);
	}

	auto& ResolvedData = Evaluations.ResolvedCache;
	// Handle marked-for-delete sections
	for (auto &s : SectionsToDelete)
	{
		Msg("[DLTX] [%s] Found section %s to delete", m_file_name, s.c_str());
		auto it = ResolvedData.find(s);
		if (it != ResolvedData.end())
		{
			Msg("[DLTX] [%s] Deleting section %s", m_file_name, s.c_str());
			ResolvedData.erase(it);
			auto s_it = OverrideData.find(s);
			if (s_it != OverrideData.end())
			{
				Msg("[DLTX] [%s] Deleting overrides for section %s", m_file_name, s.c_str());
				OverrideData.erase(s_it);
			}
		}
	}

	// Preserve read-only direct inheritance parent map before clearing temporary DLTX maps
	// (override declarations take priority over base declarations).
	SectionParentsMap.clear();
	SectionParentsMap.reserve(BaseParentDataMap.size() + OverrideParentDataMap.size());
	for (auto& [k, v] : BaseParentDataMap)
	{
		if (!v.empty() && SectionsToDelete.find(k) == SectionsToDelete.end())
			SectionParentsMap.emplace(k, std::move(v));
	}
	for (auto& [k, v] : OverrideParentDataMap)
	{
		if (!v.empty() && SectionsToDelete.find(k) == SectionsToDelete.end())
			SectionParentsMap[k] = std::move(v);
	}

	// Insert all finalized sections into final container
	InsertIntoDATA(ResolvedData);

	bool canStoreCache = dltx_use_cache && IsValidFileNameForCache();
#ifndef _EDITOR
	if (allow_include_func)
		canStoreCache = false;
#endif
	if (canStoreCache)
	{
		xr_string FileName(m_file_name);
		toLowerCase(FileName);
		xrCriticalSectionGuard g(CacheCS);
		CachedData.emplace(std::move(FileName), CachedIniData{ DATA, SectionParentsMap });
	}

#ifndef NO_FS_SCAN
	if (canWriteDiskCache && depRecorder.valid && (DATA.size() >= 64 || depRecorder.fileDeps.size() >= 4))
	{
		SaveDiskCache(depRecorder);
	}
#endif

	// Handle override warnings
	if (OverrideData.size())
	{
		if (print_dltx_warnings)
		{
			for (const auto& [k, v] : OverrideData)
			{
				auto override_filenames = OverrideToFilename.find(k);
				if (override_filenames != OverrideToFilename.end())
				{
					for (const auto& override_filename : override_filenames->second)
					{
						Msg("~[DLTX] WARNING: Attemped to override section '%s', which doesn't exist. Ensure that a base section with the same name is loaded first. Check this file and its DLTX mods: %s, mod file %s", k.c_str(), m_file_name, override_filename.c_str());
					}
				}
			}
		}
	}

	// Cleanup
	OverrideToFilename.clear();
	SectionToFilename.clear();
	SectionsToDelete.clear();
	BaseParentDataMap.clear();
	BaseData.clear();
	OverrideParentDataMap.clear();
	OverrideData.clear();
	OverrideModifyListData.clear();

	OverrideToFilename.rehash(0);
	SectionToFilename.rehash(0);
	SectionsToDelete.rehash(0);
	BaseParentDataMap.rehash(0);
	BaseData.rehash(0);
	OverrideParentDataMap.rehash(0);
	OverrideData.rehash(0);
	OverrideModifyListData.rehash(0);
}

// demonized: print DLTX override info
void CInifile::DLTX_print(LPCSTR sec, LPCSTR line)
{
	Msg("%s", m_file_name);
	if (!sec) {
		for (const auto& d : DATA) {
			Msg("[%s]", d.Name.c_str());
			for (const auto& s : d.Data) {
				printIniItemLine(s);
			}
		}
		return;
	}

	if (!section_exist(sec)) {
		Msg("![DLTX_print] no section exists by name %s", sec);
		return;
	}

	Sect& I = r_section(sec);

	if (!line) {
		Msg("[%s]", I.Name.c_str());
		for (const auto& s : I.Data) {
			printIniItemLine(s);
		}
		return;
	}

	if (!line_exist(sec, line)) {
		Msg("![DLTX_print] no line %s exists in section %s", line, sec);
		return;
	}

	auto A = std::lower_bound(I.Data.begin(), I.Data.end(), line, item_comparator());
	if (A != I.Data.end() && xr_strcmp(*A->first, line) == 0)
	{
		Msg("[%s]", I.Name.c_str());
		printIniItemLine(*A);
	}
	
}
LPCSTR CInifile::DLTX_getFilenameOfLine(LPCSTR sec, LPCSTR line) const
{
	if (!sec) {
		Msg("![DLTX_getFilenameOfLine] no section provided");
		return nullptr;
	}

	if (!line) {
		Msg("![DLTX_getFilenameOfLine] no line provided for section %s", sec);
		return nullptr;
	}

	if (!section_exist(sec)) {
		Msg("![DLTX_getFilenameOfLine] no section exists by name %s", sec);
		return nullptr;
	}

	if (!line_exist(sec, line)) {
		Msg("![DLTX_getFilenameOfLine] no line %s exists in section %s", line, sec);
		return nullptr;
	}

	Sect& I = r_section(sec);
	auto A = std::lower_bound(I.Data.begin(), I.Data.end(), line, item_comparator());
	if (A != I.Data.end() && xr_strcmp(*A->first, line) == 0)
	{
		auto fname = A->filename.c_str();
		return fname;
	}
	return nullptr;
}
bool CInifile::DLTX_isOverride(LPCSTR sec, LPCSTR line)
{
	auto fname = DLTX_getFilenameOfLine(sec, line);
	if (!fname) {
		return false;
	}
	return xr_string(fname).find("mod_") == 0;
}

void CInifile::save_as(IWriter& writer, bool bcheck) const
{
	string4096 temp, val;
	xr_string long_val, long_line;
	for (RootCIt r_it = DATA.begin(); r_it != DATA.end(); ++r_it)
	{
		const char* sname = (*r_it).Name.c_str();
		const size_t slen = xr_strlen(sname);
		if (slen + 3 < sizeof(temp))
		{
			temp[0] = '[';
			CopyMemory(temp + 1, sname, slen);
			temp[1 + slen] = ']';
			temp[2 + slen] = 0;
			writer.w_string(temp);
		}
		else
		{
			long_line.clear();
			long_line.reserve(slen + 2);
			long_line.push_back('[');
			long_line.append(sname, slen);
			long_line.push_back(']');
			writer.w_string(long_line.c_str());
		}
		if (bcheck)
		{
			xr_sprintf(temp, sizeof(temp), "; %d %d", (*r_it).Name._get()->intrusive_ref_count(), xr_strlen((*r_it).Name._get()->value));
			writer.w_string(temp);
		}

		for (const Item& I : (*r_it).Data)
		{
			if (*I.first)
			{
				const char* kstr = I.first.c_str();
				const size_t klen = xr_strlen(kstr);
				const char* vstr = nullptr;
				size_t vlen = 0;
				if (*I.second)
				{
					const char* raw_val = *I.second;
					const size_t raw_vlen = I.second.size();
					if (raw_vlen * 2 + 1 < sizeof(val))
					{
						_decorate(val, raw_val);
						vstr = val;
						vlen = xr_strlen(val);
					}
					else
					{
						long_val.clear();
						long_val.reserve(raw_vlen + raw_vlen / 4 + 16);
						BOOL bInsideSTR = FALSE;
						for (const char* s = raw_val; *s; ++s)
						{
							if (*s == ',')
							{
								long_val.push_back(',');
								if (!bInsideSTR)
									long_val.push_back(' ');
							}
							else
							{
								if (*s == '"')
									bInsideSTR = !bInsideSTR;
								long_val.push_back(*s);
							}
						}
						vstr = long_val.c_str();
						vlen = long_val.size();
					}
				}

				const size_t pad = (klen < 32) ? (32 - klen) : 0;
				if (8 + klen + pad + 3 + vlen + 1 < sizeof(temp))
				{
					char* p = temp;
					memset(p, ' ', 8);
					p += 8;
					CopyMemory(p, kstr, klen);
					p += klen;
					if (pad)
					{
						memset(p, ' ', pad);
						p += pad;
					}
					p[0] = ' ';
					p[1] = '=';
					p[2] = ' ';
					p += 3;
					if (vlen)
					{
						CopyMemory(p, vstr, vlen);
						p += vlen;
					}
					*p = 0;
					_TrimRight(temp);
					if (temp[0]) writer.w_string(temp);
				}
				else
				{
					long_line.clear();
					long_line.reserve(8 + klen + pad + 3 + vlen);
					long_line.append(8, ' ');
					long_line.append(kstr, klen);
					if (pad)
						long_line.append(pad, ' ');
					long_line.append(" = ", 3);
					if (vlen)
						long_line.append(vstr, vlen);
					_TrimRight(long_line);
					if (!long_line.empty()) writer.w_string(long_line.c_str());
				}
			}
		}
		writer.w_string(" ");
	}
}

bool CInifile::save_as(LPCSTR new_fname)
{
	// save if needed
	if (new_fname && new_fname[0])
		xr_strcpy(m_file_name, sizeof(m_file_name), new_fname);

	R_ASSERT(m_file_name&&m_file_name[0]);
	IWriter* F = FS.w_open_ex(m_file_name);
	if (!F)
		return (false);

	xr_string FileName(m_file_name);
	toLowerCase(FileName);
	InvalidateCache(FileName.c_str());

	// Buffer entire file in memory so CFileWriter performs one WriteFile syscall instead of one per line
	CMemoryWriter mem;
	save_as(mem);
	if (mem.size())
		F->w(mem.pointer(), mem.size());

	FS.w_close(F);
	return (true);
}

BOOL CInifile::section_exist(LPCSTR S) const
{
	return FindSectionIndex(S) >= 0;
}

BOOL CInifile::line_exist(LPCSTR S, LPCSTR L) const
{
	if (!S || !S[0] || !L) return FALSE;

	const int idx = FindSectionIndex(S);
	if (idx < 0)
		return FALSE;

	const Items& items = DATA[idx].Data;
	auto A = std::lower_bound(items.begin(), items.end(), L, item_comparator());
	return A != items.end() && xr_strcmp(*A->first, L) == 0;
}

u32 CInifile::line_count(LPCSTR Sname) const
{
	Sect& S = r_section(Sname);
	auto I = S.Data.begin();
	u32 C = 0;
	for (; I != S.Data.end(); I++) if (*I->first) C++;
	return C;
}

u32 CInifile::section_count() const
{
	return DATA.size();
}


//--------------------------------------------------------------------------------------
CInifile::Sect& CInifile::r_section(const shared_str& S) const { return r_section(*S); }
BOOL CInifile::line_exist(const shared_str& S, const shared_str& L) const { return line_exist(*S, *L); }
u32 CInifile::line_count(const shared_str& S) const { return line_count(*S); }
BOOL CInifile::section_exist(const shared_str& S) const { return section_exist(*S); }

// pip read-only view of a section's direct inheritance parents (override declarations take priority over
// base), or nullptr if the section has none / does not exist
const RStringVec* CInifile::get_section_parents(const shared_str& S) const
{
	auto it = SectionParentsMap.find(S);
	if (it != SectionParentsMap.end())
		return &it->second;
	return nullptr;
}

//--------------------------------------------------------------------------------------
// Read functions
//--------------------------------------------------------------------------------------
CInifile::Sect& CInifile::r_section(LPCSTR S) const
{
	R_ASSERT2(S && strlen(S),
	         "Empty section (null\\'') passed into CInifile::r_section(). See info above ^, check your configs and 'call stack'.")
	; //--#SM+#--

	// Fast path: avoid strcpy + strlwr when section name is already lowercase (99.9% of calls)
	char section[256];
	LPCSTR lookup = S;
	for (const char* p = S; *p; ++p)
	{
		if (static_cast<unsigned char>(*p - 'A') <= ('Z' - 'A'))
		{
			xr_strcpy(section, sizeof(section), S);
			strlwr(section);
			lookup = section;
			break;
		}
	}
	const int idx = FindSectionIndex(lookup);
	if (idx < 0)
	{
		Debug.fatal(DEBUG_INFO, "Can't open section '%s'. Please attach [*.ini_log] file to your bug report", S);
	}
	const CInifile::Sect& res = DATA[idx];
	return const_cast<CInifile::Sect&>(res);
}

LPCSTR CInifile::r_string(LPCSTR S, LPCSTR L) const
{
	if (!S || !L || !strlen(S) || !strlen(L)) //--#SM+#-- [fix for one of "xrDebug - Invalid handler" error log]
	{
		Msg("!![ERROR] CInifile::r_string: S = [%s], L = [%s]", S, L);
	}

	Sect const& I = r_section(S);
	auto A = std::lower_bound(I.Data.begin(), I.Data.end(), L, item_comparator());
	if (A != I.Data.end() && xr_strcmp(*A->first, L) == 0)
	{
		shared_str V = A->second;
		LPCSTR res = *V;
		return res;
	}
	else
		Debug.fatal(DEBUG_INFO, "Can't find variable %s in [%s]", L, S);
	return 0;
}

shared_str CInifile::r_string_wb(LPCSTR S, LPCSTR L) const
{
	LPCSTR _base = r_string(S, L);

	if (0 == _base) return shared_str(0);

	string4096 _original;
	xr_strcpy(_original, sizeof(_original), _base);
	u32 _len = xr_strlen(_original);
	if (0 == _len) return shared_str("");
	if ('"' == _original[_len - 1]) _original[_len - 1] = 0; // skip end
	if ('"' == _original[0]) return shared_str(&_original[0] + 1); // skip begin
	return shared_str(_original);
}

u8 CInifile::r_u8(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return u8(atoi(C));
}

u16 CInifile::r_u16(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return u16(atoi(C));
}

u32 CInifile::r_u32(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return u32(atoi(C));
}

u64 CInifile::r_u64(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
#ifndef _EDITOR
	return _strtoui64(C, NULL, 10);
#else
    return (u64)_atoi64(C);
#endif
}

s64 CInifile::r_s64(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return _atoi64(C);
}

s8 CInifile::r_s8(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return s8(atoi(C));
}

s16 CInifile::r_s16(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return s16(atoi(C));
}

s32 CInifile::r_s32(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return s32(atoi(C));
}

float CInifile::r_float(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return float(atof(C));
}

Fcolor CInifile::r_fcolor(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	Fcolor V = {0, 0, 0, 0};
	sscanf(C, "%f,%f,%f,%f", &V.r, &V.g, &V.b, &V.a);
	return V;
}

u32 CInifile::r_color(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	u32 r = 0, g = 0, b = 0, a = 255;
	sscanf(C, "%d,%d,%d,%d", &r, &g, &b, &a);
	return color_rgba(r, g, b, a);
}

Ivector2 CInifile::r_ivector2(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	Ivector2 V = {0, 0};
	sscanf(C, "%d,%d", &V.x, &V.y);
	return V;
}

Ivector3 CInifile::r_ivector3(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	Ivector V = {0, 0, 0};
	sscanf(C, "%d,%d,%d", &V.x, &V.y, &V.z);
	return V;
}

Ivector4 CInifile::r_ivector4(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	Ivector4 V = {0, 0, 0, 0};
	sscanf(C, "%d,%d,%d,%d", &V.x, &V.y, &V.z, &V.w);
	return V;
}

Fvector2 CInifile::r_fvector2(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	Fvector2 V = {0.f, 0.f};
	sscanf(C, "%f,%f", &V.x, &V.y);
	return V;
}

Fvector3 CInifile::r_fvector3(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	Fvector3 V = {0.f, 0.f, 0.f};
	sscanf(C, "%f,%f,%f", &V.x, &V.y, &V.z);
	return V;
}

Fvector4 CInifile::r_fvector4(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	Fvector4 V = {0.f, 0.f, 0.f, 0.f};
	sscanf(C, "%f,%f,%f,%f", &V.x, &V.y, &V.z, &V.w);
	return V;
}

BOOL CInifile::r_bool(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	VERIFY2(
		xr_strlen(C) <= 5,
		make_string(
			"\"%s\" is not a valid bool value, section[%s], line[%s]",
			C,
			S,
			L
		)
	);
	char B[8];
	strncpy_s(B, sizeof(B), C, 7);
	B[7] = 0;
	strlwr(B);
	return IsBOOL(B);
}

CLASS_ID CInifile::r_clsid(LPCSTR S, LPCSTR L) const
{
	LPCSTR C = r_string(S, L);
	return TEXT2CLSID(C);
}

int CInifile::r_token(LPCSTR S, LPCSTR L, const xr_token* token_list) const
{
	LPCSTR C = r_string(S, L);
	for (int i = 0; token_list[i].name; i++)
		if (!stricmp(C, token_list[i].name))
			return token_list[i].id;
	return 0;
}

BOOL CInifile::r_line(LPCSTR S, int L, const char** N, const char** V) const
{
	Sect& SS = r_section(S);
	if (L >= (int)SS.Data.size() || L < 0) return FALSE;
	for (SectCIt I = SS.Data.begin(); I != SS.Data.end(); I++)
		if (!(L--))
		{
			*N = *I->first;
			*V = *I->second;
			return TRUE;
		}
	return FALSE;
}

BOOL CInifile::r_line(const shared_str& S, int L, const char** N, const char** V) const
{
	return r_line(*S, L, N, V);
}

//--------------------------------------------------------------------------------------------------------
// Write functions
//--------------------------------------------------------------------------------------
void CInifile::w_string(LPCSTR S, LPCSTR L, LPCSTR V, LPCSTR comment)
{
	R_ASSERT(!m_flags.test(eReadOnly));

	// section
	string256 sect;
	_parse(sect, S);
	_strlwr(sect);

	if (!section_exist(sect))
	{
		// create _new_ section
		RootIt I = std::lower_bound(DATA.begin(), DATA.end(), sect, sect_pred);
		DATA.insert(I, Sect{ sect });
		m_section_index.clear();
	}

	// parse line/value
	string4096 line;
	_parse(line, L);
	string4096 value;
	_parse(value, V);

	// duplicate & insert
	Item I;
	Sect& data = r_section(sect);
	I.first = (line[0] ? line : 0);
	I.second = (value[0] ? value : 0);

	//#ifdef DEBUG
	// I.comment = (comment?comment:0);
	//#endif
	auto it = std::lower_bound(data.Data.begin(), data.Data.end(), I.first, item_comparator());

	if (it != data.Data.end() && it->first.equal(I.first))
	{
		// Check for "first" matching
		if (0 == xr_strcmp(*it->first, *I.first))
		{
			BOOL b = m_flags.test(eOverrideNames);
			R_ASSERT2(b, make_string("name[%s] already exist in section[%s]", line, sect).c_str());
			it->second = I.second;
			it->filename = I.filename;
		}
		else
		{
			data.Data.insert(it, I);
		}
	}
	else
	{
		data.Data.insert(it, I);
	}
}

void CInifile::w_u8(LPCSTR S, LPCSTR L, u8 V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d", V);
	w_string(S, L, temp, comment);
}

void CInifile::w_u16(LPCSTR S, LPCSTR L, u16 V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d", V);
	w_string(S, L, temp, comment);
}

void CInifile::w_u32(LPCSTR S, LPCSTR L, u32 V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d", V);
	w_string(S, L, temp, comment);
}

void CInifile::w_u64(LPCSTR S, LPCSTR L, u64 V, LPCSTR comment)
{
	string128 temp;
#ifndef _EDITOR
	_ui64toa_s(V, temp, sizeof(temp), 10);
#else
    _ui64toa(V, temp, 10);
#endif
	w_string(S, L, temp, comment);
}

void CInifile::w_s64(LPCSTR S, LPCSTR L, s64 V, LPCSTR comment)
{
	string128 temp;
#ifndef _EDITOR
	_i64toa_s(V, temp, sizeof(temp), 10);
#else
    _i64toa(V, temp, 10);
#endif
	w_string(S, L, temp, comment);
}

void CInifile::w_s8(LPCSTR S, LPCSTR L, s8 V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d", V);
	w_string(S, L, temp, comment);
}

void CInifile::w_s16(LPCSTR S, LPCSTR L, s16 V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d", V);
	w_string(S, L, temp, comment);
}

void CInifile::w_s32(LPCSTR S, LPCSTR L, s32 V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d", V);
	w_string(S, L, temp, comment);
}

void CInifile::w_float(LPCSTR S, LPCSTR L, float V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%f", V);
	w_string(S, L, temp, comment);
}

void CInifile::w_fcolor(LPCSTR S, LPCSTR L, const Fcolor& V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%f,%f,%f,%f", V.r, V.g, V.b, V.a);
	w_string(S, L, temp, comment);
}

void CInifile::w_color(LPCSTR S, LPCSTR L, u32 V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d,%d,%d,%d", color_get_R(V), color_get_G(V), color_get_B(V), color_get_A(V));
	w_string(S, L, temp, comment);
}

void CInifile::w_ivector2(LPCSTR S, LPCSTR L, const Ivector2& V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d,%d", V.x, V.y);
	w_string(S, L, temp, comment);
}

void CInifile::w_ivector3(LPCSTR S, LPCSTR L, const Ivector3& V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d,%d,%d", V.x, V.y, V.z);
	w_string(S, L, temp, comment);
}

void CInifile::w_ivector4(LPCSTR S, LPCSTR L, const Ivector4& V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%d,%d,%d,%d", V.x, V.y, V.z, V.w);
w_string(S, L, temp, comment);
}

void CInifile::w_fvector2(LPCSTR S, LPCSTR L, const Fvector2& V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%f,%f", V.x, V.y);
	w_string(S, L, temp, comment);
}

void CInifile::w_fvector3(LPCSTR S, LPCSTR L, const Fvector3& V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%f,%f,%f", V.x, V.y, V.z);
	w_string(S, L, temp, comment);
}

void CInifile::w_fvector4(LPCSTR S, LPCSTR L, const Fvector4& V, LPCSTR comment)
{
	string128 temp;
	xr_sprintf(temp, sizeof(temp), "%f,%f,%f,%f", V.x, V.y, V.z, V.w);
	w_string(S, L, temp, comment);
}

void CInifile::w_bool(LPCSTR S, LPCSTR L, BOOL V, LPCSTR comment)
{
	w_string(S, L, V ? "on" : "off", comment);
}

void CInifile::remove_line(LPCSTR S, LPCSTR L)
{
	R_ASSERT(!m_flags.test(eReadOnly));

	if (line_exist(S, L))
	{
		Sect& data = r_section(S);
		auto A = std::lower_bound(data.Data.begin(), data.Data.end(), L, item_comparator());
		if (A != data.Data.end() && xr_strcmp(*A->first, L) == 0)
			data.Data.erase(A);
	}
}

bool CInifile::remove_section(LPCSTR S)
{
	R_ASSERT(!m_flags.test(eReadOnly));

	if (!S || !S[0])
		return false;

	// sections are stored parsed and lower cased, the same way a write creates them
	string256 sect;
	_parse(sect, S);
	_strlwr(sect);

	RootIt I = std::lower_bound(DATA.begin(), DATA.end(), sect, sect_pred);
	if (I == DATA.end() || xr_strcmp(*(*I).Name, sect) != 0)
		return false;

	DATA.erase(I);
	m_section_index.clear();
	return true;
}
