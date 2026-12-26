#include "stdafx.h"

#if defined(USE_DX11) || defined(USE_DX12)

#include "r4_texture_compressor.h"
#if defined(USE_DX11)
#include "r4_texture_streamer.h"
#include "r4_image_io.h"
#else
#include "../xrRenderPC_R5/r5_texture_streamer.h"
#include "../xrRenderPC_R5/r5_console.h"
#include "../xrRenderDX12/dx12_directstorage.h"
#endif
#include "bc7_encoder.h"
#include "../xrRender/xrRender_console.h"

namespace
{
	constexpr u32 kEncoderVersion = 1; // raise to rebuild every cached texture
	constexpr u64 kMaxCacheBytes = 8ull << 30;
	constexpr u64 kMinFreeDisk = 10ull << 30;
	// Quality gate on the top mip: at least 40 dB overall, and hardly any block with a visible error
	constexpr double kMaxMeanError = 6.5;
	constexpr int kBadBlockError = 25 * 64;
	constexpr double kMaxBadBlocks = 0.05;

	constexpr u32 kHeaderSize = 4 + 124, kDx10Size = 20;

	u64 Fnv(const void* data, size_t size, u64 h = 14695981039346656037ull)
	{
		for (size_t i = 0; i < size; ++i)
			h = (h ^ static_cast<const u8*>(data)[i]) * 1099511628211ull;
		return h;
	}

	struct SSource
	{
		u32 width, height, mips, dataOffset;
		bool bgr, noAlpha;
	};

	// Only plain 32-bit 2D textures
	bool ParseHeader(const void* dds, size_t size, SSource& s)
	{
		u32 h[37]{};
		if (size < kHeaderSize)
			return false;
		std::memcpy(h, dds, std::min<size_t>(size, sizeof(h)));
		if (h[0] != 0x20534444u || h[1] != 124 || (h[28] & 0x00200200u)) // cube, volume
			return false;
		s.height = h[3];
		s.width = h[4];
		s.mips = std::max(1u, h[7]);
		s.dataOffset = kHeaderSize;
		s.noAlpha = false;
		if ((h[20] & 4u) && h[21] == 0x30315844u) // DX10
		{
			if (size < sizeof(h) || h[33] != 3 || (h[34] & 4u) || h[35] != 1)
				return false;
			s.dataOffset += kDx10Size;
			s.bgr = h[32] == DXGI_FORMAT_B8G8R8A8_UNORM || h[32] == DXGI_FORMAT_B8G8R8X8_UNORM;
			s.noAlpha = h[32] == DXGI_FORMAT_B8G8R8X8_UNORM;
			if (!s.bgr && h[32] != DXGI_FORMAT_R8G8B8A8_UNORM)
				return false;
		}
		else
		{
			if ((h[20] & 4u) || !(h[20] & 0x40u) || h[22] != 32 || h[24] != 0xff00u)
				return false;
			s.bgr = h[23] == 0xff0000u && h[25] == 0xffu;
			if (!s.bgr && !(h[23] == 0xffu && h[25] == 0xff0000u))
				return false;
			s.noAlpha = h[26] == 0;
		}
		return s.mips <= 16 && std::max(s.width, s.height) >= 512 && std::max(s.width, s.height) <= 8192 &&
			std::min(s.width, s.height) >= 4 && ((s.width | s.height) & 3u) == 0;
	}

	// 3D materials get full mips, so that they can be streamed too. Interface art keeps the ones it has.
	bool Eligible(LPCSTR name, bool& addMips)
	{
		string_path lower;
		xr_strcpy(lower, name);
		xr_strlwr(lower);
		int boost;
#if defined(USE_DX12)
		addMips = CTextureStreamerDX12::IsStreamableName(lower, boost);
#else
		addMips = CTextureStreamer::IsStreamableName(lower, boost);
#endif
		return addMips || (strncmp(lower, "ui\\", 3) == 0 && !strstr(lower, "font"));
	}

#if defined(USE_DX12)
	struct SCachedDdsLayout
	{
		u32 width = 0;
		u32 height = 0;
		u32 mips = 0;
		u32 dataOffset = 0;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		bool isBC = false;
		u32 bpb = 0;
	};

	bool GetSidecarFormatMetrics(DXGI_FORMAT fmt, bool& isBC, u32& bpb)
	{
		switch (fmt)
		{
		case DXGI_FORMAT_BC1_TYPELESS:
		case DXGI_FORMAT_BC1_UNORM:
		case DXGI_FORMAT_BC1_UNORM_SRGB:
		case DXGI_FORMAT_BC4_TYPELESS:
		case DXGI_FORMAT_BC4_UNORM:
		case DXGI_FORMAT_BC4_SNORM:
			isBC = true;
			bpb = 8;
			return true;
		case DXGI_FORMAT_BC2_TYPELESS:
		case DXGI_FORMAT_BC2_UNORM:
		case DXGI_FORMAT_BC2_UNORM_SRGB:
		case DXGI_FORMAT_BC3_TYPELESS:
		case DXGI_FORMAT_BC3_UNORM:
		case DXGI_FORMAT_BC3_UNORM_SRGB:
		case DXGI_FORMAT_BC5_TYPELESS:
		case DXGI_FORMAT_BC5_UNORM:
		case DXGI_FORMAT_BC5_SNORM:
		case DXGI_FORMAT_BC6H_TYPELESS:
		case DXGI_FORMAT_BC6H_UF16:
		case DXGI_FORMAT_BC6H_SF16:
		case DXGI_FORMAT_BC7_TYPELESS:
		case DXGI_FORMAT_BC7_UNORM:
		case DXGI_FORMAT_BC7_UNORM_SRGB:
			isBC = true;
			bpb = 16;
			return true;
		case DXGI_FORMAT_R8_UNORM:
		case DXGI_FORMAT_R8_SNORM:
			isBC = false;
			bpb = 1;
			return true;
		case DXGI_FORMAT_R8G8_UNORM:
		case DXGI_FORMAT_R8G8_SNORM:
			isBC = false;
			bpb = 2;
			return true;
		case DXGI_FORMAT_R8G8B8A8_UNORM:
		case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		case DXGI_FORMAT_B8G8R8A8_UNORM:
		case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
		case DXGI_FORMAT_B8G8R8X8_UNORM:
		case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
			isBC = false;
			bpb = 4;
			return true;
		case DXGI_FORMAT_R16G16B16A16_FLOAT:
			isBC = false;
			bpb = 8;
			return true;
		default:
			return false;
		}
	}

	bool ParseCachedDdsForSidecar(const u8* dds, size_t size, SCachedDdsLayout& out)
	{
		if (!dds || size < kHeaderSize)
			return false;
		u32 h[37]{};
		std::memcpy(h, dds, std::min<size_t>(size, sizeof(h)));
		if (h[0] != 0x20534444u || h[1] != 124 || (h[28] & 0x00200200u))
			return false;

		out.height = h[3];
		out.width = h[4];
		out.mips = std::max(1u, h[7]);
		out.dataOffset = kHeaderSize;
		out.format = DXGI_FORMAT_UNKNOWN;

		if (out.width == 0 || out.height == 0 || out.mips < 1 || out.mips > 16)
			return false;

		if ((h[20] & 4u) && h[21] == 0x30315844u) // DX10
		{
			if (size < sizeof(h) || h[33] != 3 || (h[34] & 4u) || h[35] != 1)
				return false;
			out.format = static_cast<DXGI_FORMAT>(h[32]);
			out.dataOffset += kDx10Size;
		}
		else if (h[20] & 4u)
		{
			switch (h[21])
			{
			case 0x31545844u: out.format = DXGI_FORMAT_BC1_UNORM; break; // DXT1
			case 0x33545844u: out.format = DXGI_FORMAT_BC2_UNORM; break; // DXT3
			case 0x35545844u: out.format = DXGI_FORMAT_BC3_UNORM; break; // DXT5
			case 0x31495441u:
			case 0x55344342u: out.format = DXGI_FORMAT_BC4_UNORM; break; // ATI1/BC4U
			case 0x53344342u: out.format = DXGI_FORMAT_BC4_SNORM; break; // BC4S
			case 0x32495441u:
			case 0x55354342u: out.format = DXGI_FORMAT_BC5_UNORM; break; // ATI2/BC5U
			case 0x53354342u: out.format = DXGI_FORMAT_BC5_SNORM; break; // BC5S
			default: return false;
			}
		}
		else if ((h[20] & 0x40u) && h[22] == 32 && h[24] == 0xff00u)
		{
			if (h[23] == 0xffu && h[25] == 0xff0000u && h[26] == 0xff000000u)
				out.format = DXGI_FORMAT_R8G8B8A8_UNORM;
			else if (h[23] == 0xff0000u && h[25] == 0xffu && h[26] == 0xff000000u)
				out.format = DXGI_FORMAT_B8G8R8A8_UNORM;
			else if (h[23] == 0xff0000u && h[25] == 0xffu && h[26] == 0)
				out.format = DXGI_FORMAT_B8G8R8X8_UNORM;
			else
				return false;
		}
		else
		{
			return false;
		}

		if (!GetSidecarFormatMetrics(out.format, out.isBC, out.bpb))
			return false;
		if (out.isBC && ((out.width & 3u) != 0 || (out.height & 3u) != 0))
			return false;

		u64 needed = out.dataOffset;
		for (u32 m = 0; m < out.mips; ++m)
		{
			const u32 mw = std::max(1u, out.width >> m);
			const u32 mh = std::max(1u, out.height >> m);
			const u64 numRows = out.isBC ? std::max<u64>(1u, (mh + 3u) / 4u) : mh;
			const u64 rowPitch = out.isBC ? (std::max<u64>(1u, (mw + 3u) / 4u) * out.bpb) : (u64(mw) * out.bpb);
			needed += rowPitch * numRows;
		}
		return needed <= u64(size);
	}

	bool WriteAllBytes(HANDLE file, const void* ptr, size_t totalBytes)
	{
		const u8* p = static_cast<const u8*>(ptr);
		size_t remaining = totalBytes;
		while (remaining > 0)
		{
			const DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, 64ull * 1024ull * 1024ull));
			DWORD written = 0;
			if (!WriteFile(file, p, chunk, &written, nullptr) || written == 0)
				return false;
			p += written;
			remaining -= written;
		}
		return true;
	}

	void ResizeRGBA8Box(const u8* src, u32 srcW, u32 srcH, u8* dst, u32 dstW, u32 dstH)
	{
		if (!src || !dst || srcW == 0 || srcH == 0 || dstW == 0 || dstH == 0)
			return;
		const float scaleX = float(srcW) / float(dstW);
		const float scaleY = float(srcH) / float(dstH);
		for (u32 dy = 0; dy < dstH; ++dy)
		{
			const u32 y0 = u32(dy * scaleY);
			const u32 y1 = std::min(srcH, std::max(y0 + 1u, u32((dy + 1u) * scaleY)));
			for (u32 dx = 0; dx < dstW; ++dx)
			{
				const u32 x0 = u32(dx * scaleX);
				const u32 x1 = std::min(srcW, std::max(x0 + 1u, u32((dx + 1u) * scaleX)));
				u32 sumR = 0, sumG = 0, sumB = 0, sumA = 0, count = 0;
				for (u32 sy = y0; sy < y1; ++sy)
				{
					const u8* row = src + size_t(sy) * srcW * 4u;
					for (u32 sx = x0; sx < x1; ++sx)
					{
						sumR += row[sx * 4u + 0u];
						sumG += row[sx * 4u + 1u];
						sumB += row[sx * 4u + 2u];
						sumA += row[sx * 4u + 3u];
						++count;
					}
				}
				u8* out = dst + (size_t(dy) * dstW + dx) * 4u;
				const u32 denom = std::max(1u, count);
				out[0] = u8(sumR / denom);
				out[1] = u8(sumG / denom);
				out[2] = u8(sumB / denom);
				out[3] = u8(sumA / denom);
			}
		}
	}
#endif
}

CTextureCompressor& CTextureCompressor::Instance()
{
	static CTextureCompressor s_instance;
	return s_instance;
}

bool CTextureCompressor::Key(LPCSTR path, u64& pathKey, u64& version)
{
	const CLocatorAPI::file* f = FS.exist(path);
	if (!f)
		return false;
	string_path lower;
	xr_strcpy(lower, path);
	xr_strlwr(lower);
	pathKey = Fnv(lower, xr_strlen(lower));
	const u32 v[]{ f->size_real, f->modif, f->crc, kEncoderVersion };
	version = Fnv(v, sizeof(v));
	return true;
}

xr_string CTextureCompressor::FileName(u64 pathKey, u64 version) const
{
	string_path fn;
	xr_sprintf(fn, "%s%016llx_%016llx.dds", m_dir, pathKey, version);
	return fn;
}

#if defined(USE_DX12)
xr_string CTextureCompressor::DsDdsFileName(u64 pathKey, u64 version) const
{
	string_path fn;
	xr_sprintf(fn, "%s%016llx_%016llx.dsdds", m_dir, pathKey, version);
	return fn;
}
#endif

void CTextureCompressor::EnsureIndex()
{
	if (m_dir[0])
		return;
	FS.update_path(m_dir, "$app_data_root$", "textures_cache\\");
	CreateDirectoryA(m_dir, nullptr);

	WIN32_FIND_DATAA fd;
	const HANDLE find = FindFirstFileA((xr_string(m_dir) + "*.dds").c_str(), &fd);
	if (find != INVALID_HANDLE_VALUE)
	{
		do
		{
			u64 pathKey, version;
			if (sscanf(fd.cFileName, "%16llx_%16llx.dds", &pathKey, &version) != 2)
				continue;
			const u64 size = (u64(fd.nFileSizeHigh) << 32) | fd.nFileSizeLow;
			SCached entry{};
			entry.version = version;
			entry.size = size;
			m_index[pathKey] = entry;
			m_cacheBytes += size;
		}
		while (FindNextFileA(find, &fd));
		FindClose(find);
	}

#if defined(USE_DX12)
	const HANDLE findDs = FindFirstFileA((xr_string(m_dir) + "*.dsdds").c_str(), &fd);
	if (findDs != INVALID_HANDLE_VALUE)
	{
		do
		{
			u64 pathKey = 0, version = 0;
			if (sscanf(fd.cFileName, "%16llx_%16llx.dsdds", &pathKey, &version) != 2)
				continue;
			const u64 dsSize = (u64(fd.nFileSizeHigh) << 32) | fd.nFileSizeLow;
			auto it = m_index.find(pathKey);
			if (it == m_index.end() || it->second.version != version || it->second.size == 0)
			{
				// Remove orphan or stale .dsdds sidecar with no matching live .dds
				DeleteFileA((xr_string(m_dir) + fd.cFileName).c_str());
				continue;
			}
			it->second.dsDdsSize = dsSize;
			m_cacheBytes += dsSize;
		}
		while (FindNextFileA(findDs, &fd));
		FindClose(findDs);
	}
#endif
}

bool CTextureCompressor::Redirect(string_path& path)
{
	u64 pathKey, version;
	if (!ps_r4_tex_compress || !Key(path, pathKey, version))
		return false;
	std::lock_guard<std::mutex> lock(m_mutex);
	EnsureIndex();
	const auto it = m_index.find(pathKey);
	if (it == m_index.end() || it->second.version != version || !it->second.size)
		return false;
	xr_strcpy(path, FileName(pathKey, version).c_str());
	return true;
}

#if defined(USE_DX11)
ID3D11Texture2D* CTextureCompressor::Load(LPCSTR path, int skipTopMips, bool staging, u32& outBytes)
{
	string_path cached;
	xr_strcpy(cached, path);
	if (!Redirect(cached))
		return nullptr;

	const HANDLE file = CreateFileA(cached, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
	if (file == INVALID_HANDLE_VALUE)
		return nullptr;
	const DWORD size = GetFileSize(file, nullptr);
	constexpr DWORD kMaxReasonableDdsSize = 512u * 1024u * 1024u;
	if (size == INVALID_FILE_SIZE || size == 0 || size > kMaxReasonableDdsSize)
	{
		CloseHandle(file);
		return nullptr;
	}
	const std::unique_ptr<u8[]> data(new (std::nothrow) u8[size]);
	if (!data)
	{
		CloseHandle(file);
		return nullptr;
	}
	DWORD got = 0;
	const bool ok = ReadFile(file, data.get(), size, &got, nullptr) && got == size;
	CloseHandle(file);
	u32 mips = 0;
	return ok ? xrImageIO::CreateDdsTextureFromMemory(HW.pDevice, data.get(), size, skipTopMips, staging, mips, outBytes) : nullptr;
}
#endif

#if defined(USE_DX12)
bool CTextureCompressor::LoadBytes(LPCSTR path, std::vector<u8>& outBytes)
{
	outBytes.clear();
	string_path cached;
	xr_strcpy(cached, path);
	if (!Redirect(cached))
		return false;

	const HANDLE file = CreateFileA(cached, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
	if (file == INVALID_HANDLE_VALUE)
		return false;
	const DWORD size = GetFileSize(file, nullptr);
	if (size == INVALID_FILE_SIZE || size == 0)
	{
		CloseHandle(file);
		return false;
	}
	outBytes.resize(size);
	DWORD got = 0;
	const bool ok = ReadFile(file, outBytes.data(), size, &got, nullptr) && got == size;
	CloseHandle(file);
	if (!ok)
		outBytes.clear();
	return ok;
}

bool CTextureCompressor::TryGetDsDdsPath(LPCSTR ddsPath, string_path& outDsDdsPath)
{
	outDsDdsPath[0] = 0;
	if (!ddsPath || !ddsPath[0])
		return false;
	const size_t len = xr_strlen(ddsPath);
	if (len < 4 || _stricmp(ddsPath + len - 4, ".dds") != 0)
		return false;
	if (len + 3 >= sizeof(string_path)) // ".dds" (4) -> ".dsdds" (6) + '\0'
		return false;

	std::memcpy(outDsDdsPath, ddsPath, len - 4);
	std::memcpy(outDsDdsPath + (len - 4), ".dsdds", 7);

	WIN32_FILE_ATTRIBUTE_DATA fad{};
	if (!GetFileAttributesExA(outDsDdsPath, GetFileExInfoStandard, &fad))
	{
		outDsDdsPath[0] = 0;
		return false;
	}
	if ((fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
		(fad.nFileSizeHigh == 0 && fad.nFileSizeLow < sizeof(SDsDdsHeaderV2)))
	{
		outDsDdsPath[0] = 0;
		return false;
	}
	return true;
}

void CTextureCompressor::QueueDsDdsSidecar(LPCSTR ddsPath)
{
	if (!ddsPath || !ddsPath[0] || !ps_r4_tex_compress || !ps_r5_directstorage || !ps_r5_directstorage_gdeflate)
		return;
	if (!xrDX12::CDx12DirectStorage::Instance().IsGDeflateSupported())
		return;

	string_path existing{};
	if (TryGetDsDdsPath(ddsPath, existing))
		return;

	{
		std::lock_guard<std::mutex> lock(m_mutex);
		EnsureIndex();
		const size_t dirLen = xr_strlen(m_dir);
		if (dirLen == 0 || _strnicmp(ddsPath, m_dir, dirLen) != 0)
			return;
		u64 pathKey = 0, version = 0;
		if (sscanf(ddsPath + dirLen, "%16llx_%16llx.dds", &pathKey, &version) != 2)
			return;
		const auto it = m_index.find(pathKey);
		if (it == m_index.end() || it->second.version != version || it->second.size == 0 || it->second.dsDdsSize > 0)
			return;
		if (!m_queuedSidecars.insert(pathKey).second)
			return;

		SJob job{};
		job.path = ddsPath;
		job.pathKey = pathKey;
		job.version = version;
		job.sidecarOnly = true;
		m_jobs.push_back(std::move(job));
		if (!m_worker.joinable())
		{
			m_stop = false;
			m_worker = std::thread([this] { WorkerLoop(); });
		}
	}
	m_cv.notify_one();
}

void CTextureCompressor::InvalidateDsDds(LPCSTR dsDdsPath)
{
	if (!dsDdsPath || !dsDdsPath[0])
		return;
	if (!DeleteFileA(dsDdsPath) && GetLastError() != ERROR_FILE_NOT_FOUND)
		return;

	std::lock_guard<std::mutex> lock(m_mutex);
	EnsureIndex();
	const size_t dirLen = xr_strlen(m_dir);
	if (dirLen == 0 || _strnicmp(dsDdsPath, m_dir, dirLen) != 0)
		return;
	u64 pathKey = 0, version = 0;
	if (sscanf(dsDdsPath + dirLen, "%16llx_%16llx.dsdds", &pathKey, &version) != 2)
		return;
	const auto it = m_index.find(pathKey);
	if (it != m_index.end() && it->second.version == version && it->second.dsDdsSize > 0)
	{
		m_cacheBytes -= std::min(m_cacheBytes, it->second.dsDdsSize);
		it->second.dsDdsSize = 0;
	}
}

bool CTextureCompressor::WriteDsDdsSidecar(
	IDStorageCompressionCodec* codec,
	const u8* ddsBytes,
	size_t ddsSize,
	u64 pathKey,
	u64 version,
	u64& outRawBytes,
	u64& outFileBytes)
{
	outRawBytes = 0;
	outFileBytes = 0;
	if (m_stop || !codec || !ddsBytes || ddsSize < kHeaderSize)
		return false;

	SCachedDdsLayout layout{};
	if (!ParseCachedDdsForSidecar(ddsBytes, ddsSize, layout))
		return false;

	SDsDdsHeaderV2 hdr{};
	hdr.magic = kDsDdsMagicV2;
	hdr.version = kDsDdsVersionV2;
	hdr.width = layout.width;
	hdr.height = layout.height;
	hdr.mipCount = layout.mips;
	hdr.dxgiFormat = static_cast<u32>(layout.format);
	hdr.flags = 0;
	hdr.reserved = 0;

	std::vector<SDsDdsMipEntryV2> entries(layout.mips);
	std::vector<u8> payload;
	payload.reserve(ddsSize);
	std::vector<u8> paddedMip;
	std::vector<u8> compScratch;

	const u64 dataBaseOffset = sizeof(SDsDdsHeaderV2) + u64(layout.mips) * sizeof(SDsDdsMipEntryV2);
	size_t ddsCursor = layout.dataOffset;

	for (u32 m = 0; m < layout.mips; ++m)
	{
		if (m_stop)
			return false;

		const u32 mw = std::max(1u, layout.width >> m);
		const u32 mh = std::max(1u, layout.height >> m);
		const u32 numRows = layout.isBC ? std::max(1u, (mh + 3u) / 4u) : mh;
		const u32 srcRowPitch = layout.isBC ? (std::max(1u, (mw + 3u) / 4u) * layout.bpb) : (mw * layout.bpb);
		const u32 d3dRowPitch = (srcRowPitch + 255u) & ~255u; // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
		const u64 uncomp64 = (numRows > 0u) ? (u64(numRows - 1u) * d3dRowPitch + srcRowPitch) : 0ull;
		// Skip generating .dsdds sidecars for textures with mips exceeding DirectStorage's 60 MiB per-mip staging cap (e.g. 8K BC7 mip 0)
		constexpr u64 kMaxDsSidecarMipBytes = 60ull * 1024ull * 1024ull;
		if (uncomp64 == 0 || uncomp64 > kMaxDsSidecarMipBytes)
			return false;
		const u32 uncompressedSize = static_cast<u32>(uncomp64);
		const size_t srcMipBytes = size_t(srcRowPitch) * numRows;
		if (ddsCursor + srcMipBytes > ddsSize)
			return false;

		const u8* mipSrcPtr = nullptr;
		if (srcRowPitch == d3dRowPitch)
		{
			mipSrcPtr = ddsBytes + ddsCursor;
		}
		else
		{
			paddedMip.assign(uncompressedSize, 0u);
			for (u32 y = 0; y < numRows; ++y)
				std::memcpy(paddedMip.data() + size_t(y) * d3dRowPitch, ddsBytes + ddsCursor + size_t(y) * srcRowPitch, srcRowPitch);
			mipSrcPtr = paddedMip.data();
		}
		ddsCursor += srcMipBytes;

		bool useGDeflate = false;
		size_t compBytes = 0;
		const size_t maxComp = codec->CompressBufferBound(uncompressedSize);
		if (maxComp > 0)
		{
			if (compScratch.size() < maxComp)
				compScratch.resize(maxComp);
			const HRESULT hr = codec->CompressBuffer(
				mipSrcPtr,
				uncompressedSize,
				DSTORAGE_COMPRESSION_DEFAULT,
				compScratch.data(),
				compScratch.size(),
				&compBytes);
			// DirectStorage requires compressedSize < uncompressedSize; only compress when saving > 5%
			if (SUCCEEDED(hr) && compBytes > 0 && compBytes < (size_t(uncompressedSize) * 95u) / 100u && compBytes <= UINT32_MAX)
				useGDeflate = true;
		}

		entries[m].fileOffset = dataBaseOffset + payload.size();
		entries[m].uncompressedSize = uncompressedSize;
		entries[m].d3dRowPitch = d3dRowPitch;
		if (useGDeflate)
		{
			entries[m].compressedSize = static_cast<u32>(compBytes);
			entries[m].codec = static_cast<u32>(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE);
			payload.insert(payload.end(), compScratch.data(), compScratch.data() + compBytes);
		}
		else
		{
			entries[m].compressedSize = uncompressedSize;
			entries[m].codec = static_cast<u32>(DSTORAGE_COMPRESSION_FORMAT_NONE);
			payload.insert(payload.end(), mipSrcPtr, mipSrcPtr + uncompressedSize);
		}
		outRawBytes += uncompressedSize;
	}

	if (m_stop)
		return false;

	const xr_string dsName = DsDdsFileName(pathKey, version);
	const xr_string temp = dsName + ".tmp";
	const HANDLE file = CreateFileA(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (file == INVALID_HANDLE_VALUE)
		return false;

	const bool ok =
		WriteAllBytes(file, &hdr, sizeof(hdr)) &&
		WriteAllBytes(file, entries.data(), entries.size() * sizeof(SDsDdsMipEntryV2)) &&
		WriteAllBytes(file, payload.data(), payload.size());
	CloseHandle(file);
	if (!ok || !MoveFileExA(temp.c_str(), dsName.c_str(), MOVEFILE_REPLACE_EXISTING))
	{
		DeleteFileA(temp.c_str());
		return false;
	}

	outFileBytes = dataBaseOffset + payload.size();
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		auto it = m_index.find(pathKey);
		if (it != m_index.end() && it->second.version == version)
		{
			m_cacheBytes -= std::min(m_cacheBytes, it->second.dsDdsSize);
			it->second.dsDdsSize = outFileBytes;
			m_cacheBytes += outFileBytes;
		}
	}
	return true;
}
#endif

void CTextureCompressor::Consider(LPCSTR path, LPCSTR name, const void* dds, size_t size)
{
	SSource s;
	SJob job;
	if (!ps_r4_tex_compress || !ParseHeader(dds, size, s) || !Eligible(name, job.addMips) || !Key(path, job.pathKey, job.version))
		return;
	job.path = path;

	{
		std::lock_guard<std::mutex> lock(m_mutex);
		EnsureIndex();
		const auto it = m_index.find(job.pathKey);
		if (it != m_index.end() && it->second.version == job.version)
			return; // rejected before, or unreadable
		if (!m_queued.insert(job.pathKey).second)
			return;
		m_jobs.push_back(std::move(job));
		if (!m_worker.joinable())
		{
			m_stop = false;
			m_worker = std::thread([this] { WorkerLoop(); });
		}
	}
	m_cv.notify_one();
}

void CTextureCompressor::Shutdown()
{
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		m_stop = true;
		m_jobs.clear();
		m_queued.clear();
#if defined(USE_DX12)
		m_queuedSidecars.clear();
#endif
	}
	m_cv.notify_all();
	if (m_worker.joinable())
		m_worker.join();
}

void CTextureCompressor::WorkerLoop()
{
	thread_name("X-Ray Texture Compressor");
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
	SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN); // low disk priority as well

#if defined(USE_DX12)
	// Worker-owned GDeflate codec (IDStorageCompressionCodec is NOT thread-safe);
	// explicitly released before WorkerLoop() exits and before CDx12DirectStorage::Shutdown().
	Microsoft::WRL::ComPtr<IDStorageCompressionCodec> gdeflateCodec;
	auto acquireGDeflateCodec = [&]() -> IDStorageCompressionCodec*
	{
		if (!ps_r5_directstorage || !ps_r5_directstorage_gdeflate)
			return nullptr;
		auto& ds = xrDX12::CDx12DirectStorage::Instance();
		if (!ds.IsGDeflateSupported())
			return nullptr;
		if (!gdeflateCodec)
			ds.CreateCompressionCodec(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, 1, gdeflateCodec);
		return gdeflateCodec.Get();
	};
	u32 dsDone = 0;
	u64 dsBefore = 0, dsAfter = 0;
#endif

	u32 done = 0, kept = 0;
	u64 before = 0, after = 0;
	for (;;)
	{
		SJob job;
		{
			std::unique_lock<std::mutex> lock(m_mutex);
			if (m_jobs.empty() && done + kept)
			{
				Msg("* [TexCompress] %u textures compressed, %llu MB -> %llu MB, %u kept as they are. Used from the next load on.",
					done, before >> 20, after >> 20, kept);
				done = kept = 0;
				before = after = 0;
			}
#if defined(USE_DX12)
			if (m_jobs.empty() && dsDone)
			{
				Msg("* [TexCompress] %u GDeflate .dsdds sidecars built, %llu MB -> %llu MB.",
					dsDone, dsBefore >> 20, dsAfter >> 20);
				dsDone = 0;
				dsBefore = dsAfter = 0;
			}
#endif
			m_cv.wait(lock, [this] { return m_stop || !m_jobs.empty(); });
			if (m_stop)
				break;
			job = std::move(m_jobs.front());
			m_jobs.pop_front();

			ULARGE_INTEGER freeDisk{};
			if (m_cacheBytes >= kMaxCacheBytes || !GetDiskFreeSpaceExA(m_dir, &freeDisk, nullptr, nullptr) || freeDisk.QuadPart < kMinFreeDisk)
				continue;
		}

#if defined(USE_DX12)
		if (job.sidecarOnly)
		{
			IDStorageCompressionCodec* codec = acquireGDeflateCodec();
			if (!codec)
				continue;

			const HANDLE file = CreateFileA(job.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
			if (file == INVALID_HANDLE_VALUE)
				continue;
			LARGE_INTEGER sz{};
			constexpr u64 kMaxReasonableDdsSize = 512ull * 1024ull * 1024ull;
			std::vector<u8> ddsData;
			bool readOk = false;
			if (GetFileSizeEx(file, &sz) && sz.QuadPart > 0 && u64(sz.QuadPart) <= kMaxReasonableDdsSize)
			{
				ddsData.resize(size_t(sz.QuadPart));
				size_t off = 0;
				readOk = true;
				while (off < ddsData.size())
				{
					if (m_stop)
					{
						readOk = false;
						break;
					}
					const DWORD chunk = static_cast<DWORD>(std::min<size_t>(ddsData.size() - off, 64ull * 1024ull * 1024ull));
					DWORD got = 0;
					if (!ReadFile(file, ddsData.data() + off, chunk, &got, nullptr) || got == 0)
					{
						readOk = false;
						break;
					}
					off += got;
				}
			}
			CloseHandle(file);
			if (m_stop)
				break;
			if (readOk)
			{
				u64 rawBytes = 0, fileBytes = 0;
				if (WriteDsDdsSidecar(codec, ddsData.data(), ddsData.size(), job.pathKey, job.version, rawBytes, fileBytes))
				{
					++dsDone;
					dsBefore += rawBytes;
					dsAfter += fileBytes;
				}
			}
			continue;
		}
#endif

		std::vector<u8> data;
		u64 sourceBytes = 0;
		const bool ok = Compress(job, data, sourceBytes);
		if (m_stop)
			break;
		if (!ok)
			data.clear(); // an empty file remembers the refusal
		const bool stored = Store(job, data);
		ok ? ++done : ++kept;
		if (ok)
			before += sourceBytes, after += data.size();

#if defined(USE_DX12)
		if (ok && stored && !data.empty() && !m_stop)
		{
			bool underCap = false;
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				underCap = m_cacheBytes < kMaxCacheBytes;
			}
			if (underCap)
			{
				if (IDStorageCompressionCodec* codec = acquireGDeflateCodec())
				{
					u64 rawBytes = 0, fileBytes = 0;
					if (WriteDsDdsSidecar(codec, data.data(), data.size(), job.pathKey, job.version, rawBytes, fileBytes))
					{
						++dsDone;
						dsBefore += rawBytes;
						dsAfter += fileBytes;
					}
				}
			}
		}
#endif
	}

#if defined(USE_DX12)
	gdeflateCodec.Reset();
#endif
}

bool CTextureCompressor::Compress(const SJob& job, std::vector<u8>& out, u64& sourceBytes)
{
	IReader* file = FS.r_open(job.path.c_str());
	if (!file)
		return false;
	sourceBytes = u64(file->length());

	SSource s{};
	const u8* bytes = static_cast<const u8*>(file->pointer());
	if (!ParseHeader(bytes, size_t(sourceBytes), s))
	{
		FS.r_close(file);
		return false;
	}
	u32 mips = s.mips;
	const bool ownMips = !job.addMips || s.mips >= 5;
	if (!ownMips)
		for (mips = 1; (std::max(s.width, s.height) >> mips) > 0;)
			++mips;

	u32 header[37]{ 0x20534444u, 124, 0x000A1007u, s.height, s.width, s.width * s.height, 0, mips };
	header[19] = 32;
	header[20] = 4;
	header[21] = 0x30315844u; // DX10
	header[27] = mips > 1 ? 0x00401008u : 0x1000u;
	header[32] = DXGI_FORMAT_BC7_UNORM;
	header[33] = 3;
	header[35] = 1;
	out.assign(reinterpret_cast<const u8*>(header), reinterpret_cast<const u8*>(header + 37));

	std::vector<u8> level, next;
	u64 offset = s.dataOffset;
	bool ok = true;
	for (u32 m = 0; m < mips && ok; ++m)
	{
		const u32 w = std::max(1u, s.width >> m), h = std::max(1u, s.height >> m);
		const size_t pixels = size_t(w) * h;
		if (m == 0 || ownMips)
		{
			if (offset + pixels * 4 > sourceBytes)
			{
				ok = false;
				break;
			}
			level.assign(bytes + offset, bytes + offset + pixels * 4);
			offset += pixels * 4;
			for (size_t i = 0; i < pixels; ++i)
			{
				if (s.bgr)
					std::swap(level[i * 4], level[i * 4 + 2]);
				if (s.noAlpha)
					level[i * 4 + 3] = 255;
			}
		}
		else
		{
			next.resize(pixels * 4);
#if defined(USE_DX12)
			ResizeRGBA8Box(level.data(), std::max(1u, s.width >> (m - 1)), std::max(1u, s.height >> (m - 1)), next.data(), w, h);
#else
			xrImageIO::ResizeRGBA8(level.data(), std::max(1u, s.width >> (m - 1)), std::max(1u, s.height >> (m - 1)), next.data(), w, h);
#endif
			level.swap(next);
		}

		const u32 bw = (w + 3) / 4, bh = (h + 3) / 4;
		size_t dst = out.size();
		out.resize(dst + size_t(bw) * bh * 16);
		double error = 0.0;
		u32 bad = 0;
		for (u32 by = 0; by < bh; ++by)
		{
			if (m_stop)
			{
				FS.r_close(file);
				return false;
			}
			for (u32 bx = 0; bx < bw; ++bx, dst += 16)
			{
				u8 block[64];
				for (u32 i = 0; i < 16; ++i)
				{
					const u32 x = std::min(bx * 4 + (i & 3), w - 1), y = std::min(by * 4 + (i >> 2), h - 1);
					std::memcpy(block + i * 4, &level[(size_t(y) * w + x) * 4], 4);
				}
				const int e = bc7::EncodeBlock(block, &out[dst]);
				error += e;
				bad += e > kBadBlockError;
			}
		}
		if (m == 0)
			ok = error <= kMaxMeanError * 64.0 * bw * bh && bad <= kMaxBadBlocks * bw * bh;
	}
	FS.r_close(file);
	return ok;
}

bool CTextureCompressor::Store(const SJob& job, const std::vector<u8>& data)
{
	const xr_string name = FileName(job.pathKey, job.version), temp = name + ".tmp";
	const HANDLE file = CreateFileA(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (file == INVALID_HANDLE_VALUE)
		return false;
	DWORD written = 0;
	const bool ok = WriteFile(file, data.data(), DWORD(data.size()), &written, nullptr) && written == data.size();
	CloseHandle(file);
	if (!ok || !MoveFileExA(temp.c_str(), name.c_str(), MOVEFILE_REPLACE_EXISTING))
	{
		DeleteFileA(temp.c_str());
		return false;
	}

	std::lock_guard<std::mutex> lock(m_mutex);
	const auto old = m_index.find(job.pathKey);
	if (old != m_index.end() && old->second.version != job.version) // the mod changed its texture
	{
		DeleteFileA(FileName(job.pathKey, old->second.version).c_str());
		m_cacheBytes -= std::min(m_cacheBytes, old->second.size);
#if defined(USE_DX12)
		if (old->second.dsDdsSize > 0)
		{
			DeleteFileA(DsDdsFileName(job.pathKey, old->second.version).c_str());
			m_cacheBytes -= std::min(m_cacheBytes, old->second.dsDdsSize);
		}
#endif
	}
	SCached entry{};
	entry.version = job.version;
	entry.size = data.size();
	m_index[job.pathKey] = entry;
	m_cacheBytes += data.size();
	return true;
}

#endif // USE_DX11 || USE_DX12
