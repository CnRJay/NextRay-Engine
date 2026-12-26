#pragma once

// ============================================================================
// xrRenderDX12 — Microsoft DirectStorage Runtime Bridge (CDx12DirectStorage)
// ============================================================================
// Dynamically loads dstorage.dll (no hard import dependency) and exposes
// GPU-direct NVMe File + Memory queues for zero-CPU-copy DDS texture streaming.

#if defined(USE_DX12)

#include "../../3rd party/directstorage/include/dstorage.h"
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace xrDX12
{
	class CDx12DirectStorage
	{
	public:
		static CDx12DirectStorage& Instance();

		bool Init(ID3D12Device* device);
		void Shutdown();

		bool IsAvailable() const { return m_available.load(std::memory_order_acquire); }

		DSTORAGE_COMPRESSION_SUPPORT GetGDeflateSupport() const
		{
			return static_cast<DSTORAGE_COMPRESSION_SUPPORT>(m_gdeflateSupport.load(std::memory_order_acquire));
		}
		bool IsGDeflateSupported() const
		{
			return m_available.load(std::memory_order_acquire) &&
				GetGDeflateSupport() != DSTORAGE_COMPRESSION_SUPPORT_NONE &&
				m_pCreateCodec.load(std::memory_order_acquire) != nullptr;
		}
		bool IsGpuDecompressionActive() const
		{
			const DSTORAGE_COMPRESSION_SUPPORT sup = GetGDeflateSupport();
			return (sup & (DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED | DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK)) != 0;
		}
		const char* GetGDeflateModeString() const;
		const char* GetGDeflateQueueTypeString() const;
		static const char* ErrorCodeToString(HRESULT hr);

		// Creates a thread-local DirectStorage compression codec (NOT thread-safe: one per worker thread!)
		bool CreateCompressionCodec(
			DSTORAGE_COMPRESSION_FORMAT fmt,
			UINT32 numThreads,
			Microsoft::WRL::ComPtr<IDStorageCompressionCodec>& outCodec) const;

		// Opens a loose file for DirectStorage BypassIO reads (safe from background worker threads)
		bool OpenFile(const char* ansiPath, Microsoft::WRL::ComPtr<IDStorageFile>& outFile);

		// Enqueues a direct NVMe file -> GPU texture subresource upload (256-byte row-aligned mip, optional GDeflate)
		void EnqueueFileTextureRegion(
			IDStorageFile* file,
			uint64_t fileOffset,
			uint32_t byteSize,
			ID3D12Resource* dstTex,
			uint32_t subresourceIndex,
			uint32_t width,
			uint32_t height,
			DSTORAGE_COMPRESSION_FORMAT compressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE,
			uint32_t uncompressedSize = 0);

		// Enqueues a memory buffer -> GPU texture subresource upload (256-byte row-aligned footprint, optional GDeflate)
		void EnqueueMemoryTextureRegion(
			const void* srcData,
			uint32_t byteSize,
			ID3D12Resource* dstTex,
			uint32_t subresourceIndex,
			uint32_t width,
			uint32_t height,
			DSTORAGE_COMPRESSION_FORMAT compressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE,
			uint32_t uncompressedSize = 0);

		// Submits queued file/memory requests and returns the monotonic fence value to poll
		uint64_t SubmitFileQueue(uint32_t* outStatusSlot = nullptr);
		uint64_t SubmitMemoryQueue(uint32_t* outStatusSlot = nullptr);

		bool DidFileBatchSucceed(uint32_t statusSlot) const;
		bool DidMemoryBatchSucceed(uint32_t statusSlot) const;
		HRESULT GetFileBatchHResult(uint32_t statusSlot) const;
		HRESULT GetMemoryBatchHResult(uint32_t statusSlot) const;

		uint64_t GetCompletedFileFence() const;
		uint64_t GetCompletedMemoryFence() const;

		// Blocks CPU until all in-flight DirectStorage requests complete (device shutdown/reset)
		void FlushAll();

		// Checks and logs any DirectStorage queue error records (non-blocking); returns total failure count observed
		uint32_t PollErrors();

		void GetTelemetry(
			bool& outAvailable,
			uint32_t& outFileRequests,
			uint32_t& outMemRequests,
			uint64_t& outFileBytes,
			uint64_t& outMemBytes) const;

		void GetGDeflateTelemetry(
			uint32_t& outReqs,
			uint64_t& outCompressedBytes,
			uint64_t& outUncompressedBytes) const;

	private:
		CDx12DirectStorage() = default;
		~CDx12DirectStorage() { Shutdown(); }

		using PFN_DStorageCreateCompressionCodec = HRESULT(WINAPI*)(DSTORAGE_COMPRESSION_FORMAT, UINT32, REFIID, void**);

		static constexpr uint32_t                    kStatusSlots = 64;

		HMODULE                                      m_dll = nullptr;
		std::atomic<PFN_DStorageCreateCompressionCodec> m_pCreateCodec{ nullptr };
		std::atomic<uint32_t>                        m_gdeflateSupport{ DSTORAGE_COMPRESSION_SUPPORT_NONE };
		Microsoft::WRL::ComPtr<IDStorageFactory>     m_factory;
		Microsoft::WRL::ComPtr<IDStorageQueue>       m_fileQueue;
		Microsoft::WRL::ComPtr<IDStorageQueue>       m_memQueue;
		Microsoft::WRL::ComPtr<IDStorageStatusArray> m_fileStatusArray;
		Microsoft::WRL::ComPtr<IDStorageStatusArray> m_memStatusArray;
		Microsoft::WRL::ComPtr<ID3D12Fence>          m_fileFence;
		Microsoft::WRL::ComPtr<ID3D12Fence>          m_memFence;
		HANDLE                                       m_fenceEvent = nullptr;
		HANDLE                                       m_fileErrorEvent = nullptr;
		HANDLE                                       m_memErrorEvent = nullptr;

		mutable std::mutex                           m_submitMutex;
		std::atomic<bool>                            m_available{ false };
		std::atomic<uint64_t>                        m_nextFileFence{ 0 };
		std::atomic<uint64_t>                        m_nextMemFence{ 0 };
		std::atomic<uint32_t>                        m_totalFileRequests{ 0 };
		std::atomic<uint32_t>                        m_totalMemRequests{ 0 };
		std::atomic<uint64_t>                        m_totalFileBytes{ 0 };
		std::atomic<uint64_t>                        m_totalMemBytes{ 0 };
		std::atomic<uint32_t>                        m_totalGDeflateReqs{ 0 };
		std::atomic<uint64_t>                        m_totalGDeflateCompressedBytes{ 0 };
		std::atomic<uint64_t>                        m_totalGDeflateUncompressedBytes{ 0 };
	};
}

#endif // USE_DX12
