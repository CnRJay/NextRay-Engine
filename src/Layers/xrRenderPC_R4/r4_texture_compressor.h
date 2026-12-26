#pragma once

#if defined(USE_DX11) || defined(USE_DX12)

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(USE_DX12)
struct IDStorageCompressionCodec;

#pragma pack(push, 1)
struct SDsDdsHeaderV2
{
	u32 magic;      // 0x32445344u ('DSD2')
	u32 version;    // 2
	u32 width;
	u32 height;
	u32 mipCount;
	u32 dxgiFormat;
	u32 flags;      // reserved (0)
	u32 reserved;   // reserved (0)
};

struct SDsDdsMipEntryV2
{
	u64 fileOffset;       // byte offset in .dsdds file
	u32 compressedSize;   // bytes on disk (== uncompressedSize when codec == NONE)
	u32 uncompressedSize; // exact D3D12 GetCopyableFootprints subresource size (256-byte row pitch)
	u32 d3dRowPitch;      // 256-byte aligned row pitch used to lay out uncompressed mip
	u32 codec;            // DSTORAGE_COMPRESSION_FORMAT (0=NONE, 1=GDEFLATE)
};
#pragma pack(pop)

static_assert(sizeof(SDsDdsHeaderV2) == 32, "SDsDdsHeaderV2 must be 32 bytes");
static_assert(sizeof(SDsDdsMipEntryV2) == 24, "SDsDdsMipEntryV2 must be 24 bytes");

constexpr u32 kDsDdsMagicV2 = 0x32445344u; // 'DSD2'
constexpr u32 kDsDdsVersionV2 = 2u;
#endif

// Many mods ship textures uncompressed, at four times the VRAM. The first time one is loaded, an idle-priority
// thread writes a BC7 copy to appdata\textures_cache, and from the next load on that copy is used instead.
// The mod's own files are never changed, and a texture that would visibly suffer stays as it is.
class CTextureCompressor
{
public:
	static CTextureCompressor& Instance();

	// Points path at the compressed copy of that file, if there is an up-to-date one
	bool Redirect(string_path& path);
#if defined(USE_DX11)
	// Same for textures that are not streamed: the finished texture, or null
	ID3D11Texture2D* Load(LPCSTR path, int skipTopMips, bool staging, u32& outBytes);
#endif
#if defined(USE_DX12)
	// Same for textures that are not streamed on DX12: reads the cached BC7 DDS bytes into outBytes
	bool LoadBytes(LPCSTR path, std::vector<u8>& outBytes);
	// Queues background GDeflate .dsdds v2 sidecar generation for an existing cached .dds in textures_cache
	void QueueDsDdsSidecar(LPCSTR ddsPath);
	// Replaces trailing ".dds" with ".dsdds" and returns true if a valid non-empty sidecar exists
	static bool TryGetDsDdsPath(LPCSTR ddsPath, string_path& outDsDdsPath);
	// Safely deletes a corrupt/stale .dsdds sidecar and updates cache accounting
	void InvalidateDsDds(LPCSTR dsDdsPath);
#endif
	// Queues the DDS file at path when it is uncompressed. dds: at least its header
	void Consider(LPCSTR path, LPCSTR name, const void* dds, size_t size);
	void Shutdown();

private:
	struct SJob
	{
		xr_string path;
		u64 pathKey = 0, version = 0;
		bool addMips = false;
#if defined(USE_DX12)
		bool sidecarOnly = false;
#endif
	};
	struct SCached
	{
		u64 version = 0;
		u64 size = 0; // 0 = tried and rejected
#if defined(USE_DX12)
		u64 dsDdsSize = 0;
#endif
	};

	~CTextureCompressor() { Shutdown(); }
	static bool Key(LPCSTR path, u64& pathKey, u64& version);
	void EnsureIndex(); // m_mutex held
	xr_string FileName(u64 pathKey, u64 version) const;
	void WorkerLoop();
	bool Compress(const SJob& job, std::vector<u8>& out, u64& sourceBytes);
	bool Store(const SJob& job, const std::vector<u8>& data);
#if defined(USE_DX12)
	xr_string DsDdsFileName(u64 pathKey, u64 version) const;
	bool WriteDsDdsSidecar(
		IDStorageCompressionCodec* codec,
		const u8* ddsBytes,
		size_t ddsSize,
		u64 pathKey,
		u64 version,
		u64& outRawBytes,
		u64& outFileBytes);
#endif

	std::mutex m_mutex;
	std::condition_variable m_cv;
	std::deque<SJob> m_jobs;
	std::unordered_set<u64> m_queued;
#if defined(USE_DX12)
	std::unordered_set<u64> m_queuedSidecars;
#endif
	std::unordered_map<u64, SCached> m_index;
	string_path m_dir{};
	u64 m_cacheBytes = 0;
	std::thread m_worker;
	std::atomic<bool> m_stop{ false };
};

#endif // USE_DX11 || USE_DX12
