#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_photo_capture.h"
#include "r5.h"
#include "../xrRender/xrRender_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"

#include <wincodec.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#pragma comment(lib, "windowscodecs.lib")

namespace
{
	using Microsoft::WRL::ComPtr;

	constexpr u32 kFlagDecodeSrgb    = 1u;
	constexpr u32 kFlagDecodeHdr10Pq = 2u;

	struct alignas(16) SPhotoAccumCB
	{
		u32   dims[4];      // width, height, sampleIdx, flags
		float hdrParams[4]; // paperWhiteNits, peakNits, hdrTPeakSqInv, 0
	};
	static_assert(sizeof(SPhotoAccumCB) == 32, "SPhotoAccumCB must match HLSL cbuffer layout");

	// IEEE-754 float32 -> float16 (round-to-nearest-even) with NaN/Inf sanitization
	uint16_t FloatToHalfSanitized(float v)
	{
		if (!std::isfinite(v) || v <= 0.0f)
			return 0u;
		if (v > 65504.0f)
			v = 65504.0f;

		uint32_t bits = 0u;
		std::memcpy(&bits, &v, sizeof(bits));
		const uint32_t sign = (bits >> 16u) & 0x8000u;
		int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
		uint32_t mant = bits & 0x007FFFFFu;

		if (exp <= 0)
		{
			if (exp < -10)
				return static_cast<uint16_t>(sign);
			mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
			// Round to nearest even
			if ((mant & 0x00001000u) != 0u && ((mant & 0x00002FFFu) != 0u))
				mant += 0x00002000u;
			return static_cast<uint16_t>(sign | (mant >> 13u));
		}
		if (exp >= 31)
			return static_cast<uint16_t>(sign | 0x7BFFu); // Max finite half (65504.0)

		// Round to nearest even
		const uint32_t roundBit = mant & 0x00001000u;
		const uint32_t stickyBits = mant & 0x00000FFFu;
		const uint32_t lsb = mant & 0x00002000u;
		mant >>= 13u;
		if (roundBit != 0u && (stickyBits != 0u || lsb != 0u))
		{
			++mant;
			if (mant == 0x0400u)
			{
				mant = 0u;
				++exp;
				if (exp >= 31)
					return static_cast<uint16_t>(sign | 0x7BFFu);
			}
		}
		return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
	}

	void EnsureParentDirsAnsi(LPCSTR fullPath)
	{
		if (!fullPath || !fullPath[0])
			return;
		string_path dir;
		xr_strcpy(dir, fullPath);
		char* lastSlash = nullptr;
		for (char* p = dir; *p; ++p)
		{
			if (*p == '\\' || *p == '/')
				lastSlash = p;
		}
		if (!lastSlash || lastSlash == dir)
			return;
		*lastSlash = 0;
		for (char* p = dir; *p; ++p)
		{
			if ((*p == '\\' || *p == '/') && p > dir && *(p - 1) != ':')
			{
				const char saved = *p;
				*p = 0;
				CreateDirectoryA(dir, nullptr);
				*p = saved;
			}
		}
		CreateDirectoryA(dir, nullptr);
	}

	bool WriteFileWin32(LPCSTR fullPath, const void* data, size_t sizeBytes)
	{
		if (!fullPath || !fullPath[0] || !data || sizeBytes == 0)
			return false;

		HANDLE h = CreateFileA(fullPath, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PATH_NOT_FOUND)
		{
			EnsureParentDirsAnsi(fullPath);
			h = CreateFileA(fullPath, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		}
		if (h == INVALID_HANDLE_VALUE)
			return false;

		bool ok = true;
		const BYTE* ptr = static_cast<const BYTE*>(data);
		size_t remaining = sizeBytes;
		while (remaining > 0)
		{
			const DWORD chunk = static_cast<DWORD>((remaining > 0x10000000u) ? 0x10000000u : remaining);
			DWORD written = 0;
			if (!WriteFile(h, ptr, chunk, &written, nullptr) || written == 0)
			{
				ok = false;
				break;
			}
			ptr += written;
			remaining -= written;
		}
		CloseHandle(h);
		return ok;
	}

	// Standards-compliant OpenEXR 2.0 single-part uncompressed scanline HALF (channels B, G, R alphabetically)
	bool WriteOpenExrHalfRGB(LPCSTR fullPath, const float* rgbaF32, u32 width, u32 height, float invSamples)
	{
		if (!fullPath || !rgbaF32 || width == 0u || height == 0u)
			return false;

		std::vector<uint8_t> out;
		const size_t estScanlineBytes = 8u + size_t(width) * 6u;
		out.reserve(512u + size_t(height) * (8u + estScanlineBytes));

		auto appendRaw = [&](const void* src, size_t len)
		{
			const uint8_t* b = static_cast<const uint8_t*>(src);
			out.insert(out.end(), b, b + len);
		};
		auto appendU8  = [&](uint8_t v)  { out.push_back(v); };
		auto appendI32 = [&](int32_t v)  { appendRaw(&v, sizeof(v)); };
		auto appendU32 = [&](uint32_t v) { appendRaw(&v, sizeof(v)); };
		auto appendU64 = [&](uint64_t v) { appendRaw(&v, sizeof(v)); };
		auto appendF32 = [&](float v)    { appendRaw(&v, sizeof(v)); };
		auto appendStr = [&](const char* s) { appendRaw(s, std::strlen(s) + 1u); };

		// 1. Magic (20000630) + Version (2, single-part uncompressed scanline)
		appendU32(20000630u);
		appendU32(2u);

		// 2. channels attribute (strict ASCII alphabetical order: "B", "G", "R")
		{
			std::vector<uint8_t> chlist;
			auto addChannel = [&](const char* name)
			{
				const size_t nlen = std::strlen(name) + 1u;
				chlist.insert(chlist.end(), reinterpret_cast<const uint8_t*>(name), reinterpret_cast<const uint8_t*>(name) + nlen);
				const int32_t pixelType = 1; // HALF
				const uint8_t pLinear = 0;
				const uint8_t reserved[3] = { 0, 0, 0 };
				const int32_t xSampling = 1;
				const int32_t ySampling = 1;
				const auto push = [&](const void* p, size_t n)
				{
					const uint8_t* b = static_cast<const uint8_t*>(p);
					chlist.insert(chlist.end(), b, b + n);
				};
				push(&pixelType, sizeof(pixelType));
				push(&pLinear, sizeof(pLinear));
				push(reserved, sizeof(reserved));
				push(&xSampling, sizeof(xSampling));
				push(&ySampling, sizeof(ySampling));
			};
			addChannel("B");
			addChannel("G");
			addChannel("R");
			chlist.push_back(0u); // end of chlist

			appendStr("channels");
			appendStr("chlist");
			appendI32(static_cast<int32_t>(chlist.size()));
			appendRaw(chlist.data(), chlist.size());
		}

		// 3. compression (0 = NO_COMPRESSION)
		appendStr("compression");
		appendStr("compression");
		appendI32(1);
		appendU8(0u);

		// 4. dataWindow
		appendStr("dataWindow");
		appendStr("box2i");
		appendI32(16);
		appendI32(0);
		appendI32(0);
		appendI32(static_cast<int32_t>(width - 1u));
		appendI32(static_cast<int32_t>(height - 1u));

		// 5. displayWindow
		appendStr("displayWindow");
		appendStr("box2i");
		appendI32(16);
		appendI32(0);
		appendI32(0);
		appendI32(static_cast<int32_t>(width - 1u));
		appendI32(static_cast<int32_t>(height - 1u));

		// 6. lineOrder (0 = INCREASING_Y)
		appendStr("lineOrder");
		appendStr("lineOrder");
		appendI32(1);
		appendU8(0u);

		// 7. pixelAspectRatio
		appendStr("pixelAspectRatio");
		appendStr("float");
		appendI32(4);
		appendF32(1.0f);

		// 8. screenWindowCenter
		appendStr("screenWindowCenter");
		appendStr("v2f");
		appendI32(8);
		appendF32(0.0f);
		appendF32(0.0f);

		// 9. screenWindowWidth
		appendStr("screenWindowWidth");
		appendStr("float");
		appendI32(4);
		appendF32(1.0f);

		// End of header
		appendU8(0u);

		// 10. Scanline offset table
		const uint64_t offsetTableStart = static_cast<uint64_t>(out.size());
		const uint64_t pixelDataBytes = uint64_t(width) * 3u * sizeof(uint16_t);
		const uint64_t chunkBytes = 8u + pixelDataBytes;
		const uint64_t dataStart = offsetTableStart + uint64_t(height) * sizeof(uint64_t);
		for (u32 y = 0; y < height; ++y)
			appendU64(dataStart + uint64_t(y) * chunkBytes);

		// 11. Scanline chunks (planar B, G, R in float16)
		std::vector<uint16_t> rowB(width);
		std::vector<uint16_t> rowG(width);
		std::vector<uint16_t> rowR(width);
		for (u32 y = 0; y < height; ++y)
		{
			const float* srcRow = rgbaF32 + size_t(y) * width * 4u;
			for (u32 x = 0; x < width; ++x)
			{
				rowR[x] = FloatToHalfSanitized(srcRow[x * 4u + 0u] * invSamples);
				rowG[x] = FloatToHalfSanitized(srcRow[x * 4u + 1u] * invSamples);
				rowB[x] = FloatToHalfSanitized(srcRow[x * 4u + 2u] * invSamples);
			}
			appendI32(static_cast<int32_t>(y));
			appendI32(static_cast<int32_t>(pixelDataBytes));
			appendRaw(rowB.data(), size_t(width) * sizeof(uint16_t));
			appendRaw(rowG.data(), size_t(width) * sizeof(uint16_t));
			appendRaw(rowR.data(), size_t(width) * sizeof(uint16_t));
		}

		return WriteFileWin32(fullPath, out.data(), out.size());
	}

	bool EncodePngWIC(const u8* rgba, u32 width, u32 height, std::vector<u8>& outBytes)
	{
		outBytes.clear();
		ComPtr<IWICImagingFactory> factory;
		if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))))
			return false;

		ComPtr<IStream> stream;
		if (FAILED(CreateStreamOnHGlobal(nullptr, TRUE, &stream)))
			return false;

		ComPtr<IWICBitmapEncoder> encoder;
		if (FAILED(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder)))
			return false;
		if (FAILED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache)))
			return false;

		ComPtr<IWICBitmapFrameEncode> frame;
		ComPtr<IPropertyBag2> props;
		if (FAILED(encoder->CreateNewFrame(&frame, &props)))
			return false;
		if (FAILED(frame->Initialize(props.Get())))
			return false;
		if (FAILED(frame->SetSize(width, height)))
			return false;

		WICPixelFormatGUID pixFmt = GUID_WICPixelFormat32bppBGRA;
		if (FAILED(frame->SetPixelFormat(&pixFmt)))
			return false;
		if (!IsEqualGUID(pixFmt, GUID_WICPixelFormat32bppBGRA) && !IsEqualGUID(pixFmt, GUID_WICPixelFormat32bppBGR))
			return false;

		const UINT stride = width * 4u;
		std::vector<u8> bgra(size_t(stride) * height);
		for (size_t i = 0; i < size_t(width) * height; ++i)
		{
			bgra[i * 4u + 0u] = rgba[i * 4u + 2u];
			bgra[i * 4u + 1u] = rgba[i * 4u + 1u];
			bgra[i * 4u + 2u] = rgba[i * 4u + 0u];
			bgra[i * 4u + 3u] = 255u;
		}
		if (FAILED(frame->WritePixels(height, stride, static_cast<UINT>(bgra.size()), bgra.data())))
			return false;
		if (FAILED(frame->Commit()) || FAILED(encoder->Commit()))
			return false;

		STATSTG st{};
		if (FAILED(stream->Stat(&st, STATFLAG_NONAME)) || st.cbSize.QuadPart == 0)
			return false;
		LARGE_INTEGER zero{};
		stream->Seek(zero, STREAM_SEEK_SET, nullptr);
		outBytes.resize(static_cast<size_t>(st.cbSize.QuadPart));
		ULONG readBytes = 0;
		return SUCCEEDED(stream->Read(outBytes.data(), static_cast<ULONG>(outBytes.size()), &readBytes));
	}

	bool WriteConvergedPng(LPCSTR fullPath, const float* linearRgbaF32, u32 width, u32 height, float invSamples)
	{
		if (!fullPath || !linearRgbaF32 || width == 0u || height == 0u)
			return false;

		std::vector<u8> rgba8(size_t(width) * height * 4u);
		const float invGamma = 1.0f / 2.2f;
		const size_t count = size_t(width) * height;
		for (size_t i = 0; i < count; ++i)
		{
			for (u32 c = 0; c < 3; ++c)
			{
				float v = linearRgbaF32[i * 4u + c] * invSamples;
				if (!std::isfinite(v) || v <= 0.0f)
					v = 0.0f;
				else if (v >= 1.0f)
					v = 1.0f;
				else
					v = std::pow(v, invGamma);
				rgba8[i * 4u + c] = static_cast<u8>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
			}
			rgba8[i * 4u + 3u] = 255u;
		}

		std::vector<u8> pngBytes;
		if (!EncodePngWIC(rgba8.data(), width, height, pngBytes))
			return false;
		return WriteFileWin32(fullPath, pngBytes.data(), pngBytes.size());
	}

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompilePhotoAccumDxil()
	{
		D3D_SHADER_MACRO macros[3]{};
		macros[0] = { "USE_DX12_DXIL", "1" };
		macros[1] = { "USE_DX12_BINDLESS", "1" };
		macros[2] = { nullptr, nullptr };

		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			"r5_photo_accum.hlsl", "CSPhotoAccum", "cs_6_6", macros, false, dxil, "DX12 PhotoAccum") || dxil.empty())
		{
			return nullptr;
		}

		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), xrDX12::EShaderStage::Compute,
			xrDX12::EShaderFormat::DXC_DXIL_SM66, "r5_photo_accum.hlsl:CSPhotoAccum"))
		{
			return nullptr;
		}
		return mod;
	}
}

CR5PhotoCapture& CR5PhotoCapture::Instance()
{
	static CR5PhotoCapture s_instance;
	return s_instance;
}

bool CR5PhotoCapture::EnsureShader()
{
	if (m_shaderReady.load(std::memory_order_acquire))
		return true;
	if (m_shaderAttempted)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved() || !dev.GetCaps().supportsShaderModel66)
		return false;
	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;

	m_shaderAttempted = true;
	m_csAccum = CompilePhotoAccumDxil();
	if (!m_csAccum)
	{
		m_shaderFailed.store(true, std::memory_order_release);
		Msg("! [PhotoCapture DX12] Failed to compile r5_photo_accum.hlsl (CSPhotoAccum).");
		return false;
	}

	m_shaderReady.store(true, std::memory_order_release);
	return true;
}

ID3D12PipelineState* CR5PhotoCapture::GetAccumPso() const
{
	if (!m_csAccum)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.CS = m_csAccum->GetBytecode();

	xrDX12::SComputePsoKey key{};
	key.csHash = m_csAccum->GetHash();
	key.usesBindlessRootSig = true;
	return xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(key, desc);
}

bool CR5PhotoCapture::WantsLinearCapture() const
{
	if (!m_active.load(std::memory_order_acquire))
		return false;
	const u32 fmt = m_format.load(std::memory_order_acquire);
	return fmt == IRender_interface::PHOTO_FMT_EXR || fmt == IRender_interface::PHOTO_FMT_BOTH;
}

bool CR5PhotoCapture::WantsDisplayCapture() const
{
	if (!m_active.load(std::memory_order_acquire))
		return false;
	const u32 fmt = m_format.load(std::memory_order_acquire);
	return fmt == IRender_interface::PHOTO_FMT_PNG || fmt == IRender_interface::PHOTO_FMT_BOTH;
}

void CR5PhotoCapture::GetProgress(u32& outCurrent, u32& outTotal) const
{
	outCurrent = m_capturedSamples.load(std::memory_order_acquire);
	outTotal = m_targetSamples.load(std::memory_order_acquire);
}

bool CR5PhotoCapture::ConsumeResult(string512& outStatusMsg)
{
	std::lock_guard<std::mutex> lock(m_mutex);
	if (!m_hasResult)
		return false;
	xr_strcpy(outStatusMsg, sizeof(outStatusMsg), m_resultMsg);
	m_hasResult = false;
	m_resultMsg[0] = 0;
	return true;
}

void CR5PhotoCapture::PublishResult(const char* msg)
{
	std::lock_guard<std::mutex> lock(m_mutex);
	xr_strcpy(m_resultMsg, sizeof(m_resultMsg), msg ? msg : "");
	m_hasResult = true;
}

bool CR5PhotoCapture::BeginCapture(u32 sampleCount, IRender_interface::EPhotoCaptureFormat format)
{
	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved() || !Device.b_is_Ready)
		return false;
	if (!dev.GetCaps().supportsShaderModel66 || !xrShaderCompiler::IsDxcAvailable())
		return false;

	if (m_exportInFlight.load(std::memory_order_acquire))
	{
		PublishResult("Exporting previous capture...");
		return false;
	}

	if (m_active.load(std::memory_order_acquire))
		return false;

	const u32 clampedSamples = std::clamp(sampleCount, 1u, 64u);

	// Resolve output path on caller (Main) thread so Render Thread never touches CLocatorAPI / g_pGameLevel
	string64 t_stemp;
	const char* levelName = (!CRenderThread::IsOnRenderThread() && g_pGameLevel)
		? g_pGameLevel->name().c_str()
		: "zone";
	string_path relBase;
	xr_sprintf(relBase, sizeof(relBase), "photo_%s_%s_(%s)_%uspp",
		Core.UserName, timestamp(t_stemp), levelName, clampedSamples);
	string_path fullBase;
	FS.update_path(fullBase, "$screenshots$", relBase);

	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_exportInFlight.load(std::memory_order_acquire))
		{
			xr_strcpy(m_resultMsg, sizeof(m_resultMsg), "Exporting previous capture...");
			m_hasResult = true;
			return false;
		}
		if (m_active.load(std::memory_order_acquire))
			return false;

		++m_captureGen;
		m_frameCaptureGen = m_captureGen;
		m_basePathNoExt = fullBase;
		m_capturedLinearThisFrame = false;
		m_capturedDisplayThisFrame = false;
		m_cancelRequested = false;
		m_hasResult = false;
		m_resultMsg[0] = 0;

		m_capturedSamples.store(0u, std::memory_order_release);
		m_targetSamples.store(clampedSamples, std::memory_order_release);
		m_format.store(static_cast<u32>(format), std::memory_order_release);
		m_active.store(true, std::memory_order_release);
	}

	// Force fresh temporal convergence for multi-sample captures
	if (clampedSamples > 1u)
		RImplementation.InvalidateTemporalHistory();

	Msg("* [PhotoCapture DX12] Starting %u-sample capture (%s) -> %s",
		clampedSamples,
		(format == IRender_interface::PHOTO_FMT_PNG) ? "PNG" :
			((format == IRender_interface::PHOTO_FMT_EXR) ? "EXR" : "PNG+EXR"),
		fullBase);
	return true;
}

void CR5PhotoCapture::CancelCapture()
{
	std::lock_guard<std::mutex> lock(m_mutex);
	if (!m_active.load(std::memory_order_acquire) && !m_exportInFlight.load(std::memory_order_acquire))
		return;

	m_cancelRequested = true;
	m_capturedLinearThisFrame = false;
	m_capturedDisplayThisFrame = false;
	m_active.store(false, std::memory_order_release);
}

bool CR5PhotoCapture::EnsureLinearCaptureTexture(u32 width, u32 height, bool& outResetAccum)
{
	outResetAccum = false;
	if (width == 0u || height == 0u)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	const bool hadTexture = m_linearAccumTex.IsValid();
	const bool dimsChanged = hadTexture && ((m_linearW != width) || (m_linearH != height));
	if (dimsChanged)
	{
		m_linearAccumTex.Destroy(dev.GetCurrentFrameFenceTarget());
		m_linearW = 0u;
		m_linearH = 0u;
		outResetAccum = true;
	}

	static const float kZero[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	if (!m_linearAccumTex.IsValid())
	{
		if (!m_linearAccumTex.CreateColor("r5_photo_linear_accum", width, height,
			DXGI_FORMAT_R32G32B32A32_FLOAT, true, 1, kZero))
		{
			m_linearAccumTex.Destroy(dev.GetCurrentFrameFenceTarget());
			m_linearW = 0u;
			m_linearH = 0u;
			return false;
		}
		m_linearW = width;
		m_linearH = height;
	}
	return true;
}

bool CR5PhotoCapture::EnsureDisplayCaptureTextures(u32 width, u32 height, DXGI_FORMAT backbufferFmt, bool& outResetAccum)
{
	outResetAccum = false;
	if (width == 0u || height == 0u)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	const bool hadTexture = m_displayAccumTex.IsValid() || m_displaySampleTex.IsValid();
	const bool dimsChanged = hadTexture &&
		((m_displayW != width) || (m_displayH != height) || (m_allocBackbufferFmt != backbufferFmt));
	if (dimsChanged)
	{
		const uint64_t retireFence = dev.GetCurrentFrameFenceTarget();
		m_displayAccumTex.Destroy(retireFence);
		m_displaySampleTex.Destroy(retireFence);
		m_displayW = 0u;
		m_displayH = 0u;
		m_allocBackbufferFmt = DXGI_FORMAT_UNKNOWN;
		outResetAccum = true;
	}

	static const float kZero[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	if (!m_displayAccumTex.IsValid())
	{
		if (!m_displayAccumTex.CreateColor("r5_photo_display_accum", width, height,
			DXGI_FORMAT_R32G32B32A32_FLOAT, true, 1, kZero))
		{
			const uint64_t retireFence = dev.GetCurrentFrameFenceTarget();
			m_displayAccumTex.Destroy(retireFence);
			m_displaySampleTex.Destroy(retireFence);
			m_displayW = 0u;
			m_displayH = 0u;
			m_allocBackbufferFmt = DXGI_FORMAT_UNKNOWN;
			return false;
		}
	}
	if (!m_displaySampleTex.IsValid())
	{
		const DXGI_FORMAT copyFmt = (backbufferFmt != DXGI_FORMAT_UNKNOWN) ? backbufferFmt : DXGI_FORMAT_R8G8B8A8_UNORM;
		if (!m_displaySampleTex.CreateColor("r5_photo_display_sample", width, height, copyFmt, false, 1, kZero))
		{
			const uint64_t retireFence = dev.GetCurrentFrameFenceTarget();
			m_displayAccumTex.Destroy(retireFence);
			m_displaySampleTex.Destroy(retireFence);
			m_displayW = 0u;
			m_displayH = 0u;
			m_allocBackbufferFmt = DXGI_FORMAT_UNKNOWN;
			return false;
		}
	}

	m_displayW = width;
	m_displayH = height;
	m_allocBackbufferFmt = backbufferFmt;
	return true;
}

void CR5PhotoCapture::ReleaseCaptureTextures(uint64_t retireFenceValue)
{
	m_linearAccumTex.Destroy(retireFenceValue);
	m_displayAccumTex.Destroy(retireFenceValue);
	m_displaySampleTex.Destroy(retireFenceValue);
	m_linearW = 0u;
	m_linearH = 0u;
	m_displayW = 0u;
	m_displayH = 0u;
	m_allocBackbufferFmt = DXGI_FORMAT_UNKNOWN;
}

void CR5PhotoCapture::DispatchAccum(ID3D12GraphicsCommandList* cmd, u32 srcSrvIdx, xrDX12::CDx12RenderTarget& accumRt,
	u32 width, u32 height, u32 sampleIdx, u32 flags)
{
	if (!cmd || srcSrvIdx == xrDX12::kInvalidDescriptor || !accumRt.IsValid() || !accumRt.GetUavIndex().IsValid())
		return;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* pso = GetAccumPso();
	if (!bindlessRS || !pso)
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	accumRt.TransitionTo(cmd, xrDX12::EResourceState::UnorderedAccess);
	dev.FlushBarriers(cmd);

	const float whiteNits = GetEffectiveHdr10PaperWhiteNits();
	const float peakNits = std::max(GetEffectiveHdr10PeakNits(), whiteNits);
	constexpr float kHdrKnee = 0.8f;
	const float tPeak = (std::max(peakNits / whiteNits, 1.0f) - kHdrKnee) / (1.0f - kHdrKnee);
	const float hdrTPeakSqInv = 1.0f / std::max(tPeak * tPeak, 1.0f);

	SPhotoAccumCB cb{};
	cb.dims[0] = width;
	cb.dims[1] = height;
	cb.dims[2] = sampleIdx;
	cb.dims[3] = flags;
	cb.hdrParams[0] = whiteNits;
	cb.hdrParams[1] = peakNits;
	cb.hdrParams[2] = hdrTPeakSqInv;
	cb.hdrParams[3] = 0.0f;

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return;

	u32 rc[16]{};
	rc[0] = srcSrvIdx;
	rc[1] = accumRt.GetUavIndex().index;

	ID3D12DescriptorHeap* heaps[2] = { dev.GetSrvUavHeap().GetHeap(), dev.GetSamplerHeap().GetHeap() };
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetComputeRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);
	cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
	cmd->SetComputeRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

	D3D12_RESOURCE_BARRIER uavBarrier{};
	uavBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	uavBarrier.UAV.pResource = accumRt.GetResource();
	cmd->ResourceBarrier(1, &uavBarrier);

	xrDX12::CDx12Backend::Instance().InvalidateBoundPipeline();
	xrDX12::NativePass::ResetRCacheAfterNativePass();
}

void CR5PhotoCapture::AccumulateLinear(xrDX12::CDx12RenderTarget* srcRt, u32 displayW, u32 displayH, bool srcIsGammaEncoded)
{
	if (!WantsLinearCapture() || !srcRt || !srcRt->IsValid() || !srcRt->GetSrvIndex().IsValid())
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved())
		return;

	u64 localGen = 0u;
	u32 sampleIdx = 0u;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (!m_active.load(std::memory_order_acquire) || m_cancelRequested || m_exportInFlight.load(std::memory_order_acquire))
			return;
		const u32 fmt = m_format.load(std::memory_order_acquire);
		if (fmt != IRender_interface::PHOTO_FMT_EXR && fmt != IRender_interface::PHOTO_FMT_BOTH)
			return;
		if (m_frameCaptureGen != m_captureGen)
		{
			m_capturedLinearThisFrame = false;
			m_capturedDisplayThisFrame = false;
			m_frameCaptureGen = m_captureGen;
		}
		if (m_capturedLinearThisFrame)
			return;
		localGen = m_captureGen;
		sampleIdx = m_capturedSamples.load(std::memory_order_acquire);
		const u32 target = m_targetSamples.load(std::memory_order_acquire);
		if (sampleIdx >= target)
			return;
	}

	if (!EnsureShader())
	{
		CancelCapture();
		PublishResult("Photo capture failed: CSPhotoAccum shader unavailable.");
		return;
	}

	bool resetAccum = false;
	if (!EnsureLinearCaptureTexture(displayW, displayH, resetAccum))
	{
		CancelCapture();
		PublishResult("Photo capture failed: out of VRAM for FP32 accumulation buffer.");
		return;
	}

	if (resetAccum)
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_captureGen != localGen || m_cancelRequested || !m_active.load(std::memory_order_acquire))
			return;
		if (m_capturedSamples.load(std::memory_order_acquire) > 0u)
			m_capturedSamples.store(0u, std::memory_order_release);
		m_capturedLinearThisFrame = false;
		m_capturedDisplayThisFrame = false;
		sampleIdx = 0u;
	}

	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	const xrDX12::EResourceState prevState = srcRt->GetState();
	srcRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
	dev.FlushBarriers(cmd);

	const u32 flags = srcIsGammaEncoded ? kFlagDecodeSrgb : 0u;
	DispatchAccum(cmd, srcRt->GetSrvIndex().index, m_linearAccumTex, displayW, displayH, sampleIdx, flags);

	if (prevState != xrDX12::EResourceState::Undefined)
	{
		srcRt->TransitionTo(cmd, prevState);
		dev.FlushBarriers(cmd);
	}

	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_captureGen == localGen && !m_cancelRequested)
			m_capturedLinearThisFrame = true;
	}
}

void CR5PhotoCapture::AccumulateDisplayFromBackBuffer(u32 displayW, u32 displayH, bool isHdr10Pq)
{
	if (!WantsDisplayCapture())
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved())
		return;
	ID3D12Resource* bb = dev.GetCurrentBackBuffer();
	if (!bb)
		return;

	u64 localGen = 0u;
	u32 sampleIdx = 0u;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (!m_active.load(std::memory_order_acquire) || m_cancelRequested || m_exportInFlight.load(std::memory_order_acquire))
			return;
		const u32 fmt = m_format.load(std::memory_order_acquire);
		if (fmt != IRender_interface::PHOTO_FMT_PNG && fmt != IRender_interface::PHOTO_FMT_BOTH)
			return;
		if (m_frameCaptureGen != m_captureGen)
		{
			m_capturedLinearThisFrame = false;
			m_capturedDisplayThisFrame = false;
			m_frameCaptureGen = m_captureGen;
		}
		if (m_capturedDisplayThisFrame)
			return;
		localGen = m_captureGen;
		sampleIdx = m_capturedSamples.load(std::memory_order_acquire);
		const u32 target = m_targetSamples.load(std::memory_order_acquire);
		if (sampleIdx >= target)
			return;
	}

	if (!EnsureShader())
	{
		CancelCapture();
		PublishResult("Photo capture failed: CSPhotoAccum shader unavailable.");
		return;
	}

	const DXGI_FORMAT bbFmt = dev.GetBackBufferFormat();
	const D3D12_RESOURCE_DESC bbDesc = bb->GetDesc();
	const u32 w = static_cast<u32>(bbDesc.Width);
	const u32 h = bbDesc.Height;
	if (w == 0u || h == 0u)
		return;
	(void)displayW;
	(void)displayH;

	bool resetAccum = false;
	if (!EnsureDisplayCaptureTextures(w, h, bbFmt, resetAccum))
	{
		CancelCapture();
		PublishResult("Photo capture failed: out of VRAM for FP32 accumulation buffer.");
		return;
	}

	if (resetAccum)
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_captureGen != localGen || m_cancelRequested || !m_active.load(std::memory_order_acquire))
			return;
		if (m_capturedSamples.load(std::memory_order_acquire) > 0u)
			m_capturedSamples.store(0u, std::memory_order_release);
		m_capturedLinearThisFrame = false;
		m_capturedDisplayThisFrame = false;
		sampleIdx = 0u;
	}

	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	dev.TransitionTexture(cmd, bb, xrDX12::EResourceState::RenderTarget, xrDX12::EResourceState::CopySrc);
	m_displaySampleTex.TransitionTo(cmd, xrDX12::EResourceState::CopyDst);
	dev.FlushBarriers(cmd);

	cmd->CopyResource(m_displaySampleTex.GetResource(), bb);

	dev.TransitionTexture(cmd, bb, xrDX12::EResourceState::CopySrc, xrDX12::EResourceState::RenderTarget);
	m_displaySampleTex.TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceAll);
	dev.FlushBarriers(cmd);

	const u32 flags = isHdr10Pq ? kFlagDecodeHdr10Pq : kFlagDecodeSrgb;
	DispatchAccum(cmd, m_displaySampleTex.GetSrvIndex().index, m_displayAccumTex, w, h, sampleIdx, flags);

	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_captureGen == localGen && !m_cancelRequested)
			m_capturedDisplayThisFrame = true;
	}
}

void CR5PhotoCapture::OnPostPresent()
{
	auto& dev = xrDX12::CDx12Device::Instance();

	u64 localGen = 0u;
	xr_string localPath;
	u32 localFmt = 0u;
	u32 localSamples = 0u;
	bool wantLinear = false;
	bool wantDisplay = false;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_cancelRequested)
		{
			m_cancelRequested = false;
			m_capturedLinearThisFrame = false;
			m_capturedDisplayThisFrame = false;
			ReleaseCaptureTextures(dev.GetCurrentFrameFenceTarget());
			return;
		}

		if (!m_active.load(std::memory_order_acquire))
			return;

		if (m_frameCaptureGen != m_captureGen)
		{
			m_capturedLinearThisFrame = false;
			m_capturedDisplayThisFrame = false;
			m_frameCaptureGen = m_captureGen;
			return;
		}

		localFmt = m_format.load(std::memory_order_acquire);
		wantLinear = (localFmt == IRender_interface::PHOTO_FMT_EXR || localFmt == IRender_interface::PHOTO_FMT_BOTH);
		wantDisplay = (localFmt == IRender_interface::PHOTO_FMT_PNG || localFmt == IRender_interface::PHOTO_FMT_BOTH);
		const bool gotFrame = (!wantLinear || m_capturedLinearThisFrame) && (!wantDisplay || m_capturedDisplayThisFrame);
		m_capturedLinearThisFrame = false;
		m_capturedDisplayThisFrame = false;

		if (!gotFrame)
			return;

		const u32 done = m_capturedSamples.fetch_add(1u, std::memory_order_acq_rel) + 1u;
		localSamples = m_targetSamples.load(std::memory_order_acquire);
		if (done < localSamples)
			return;

		localGen = m_captureGen;
		localPath = m_basePathNoExt;
		m_exportInFlight.store(true, std::memory_order_release);
	}

	// All N samples accumulated! Read back FP32 buffers (after GPU idle), export PNG/EXR, and free VRAM immediately.
	const float invN = 1.0f / static_cast<float>(std::max(localSamples, 1u));
	bool savedPng = false;
	bool savedExr = false;

	if (wantLinear && m_linearAccumTex.IsValid())
	{
		uint32_t w = 0, h = 0;
		std::vector<float> linearF32;
		if (xrDX12::CDx12RenderTarget::ReadbackResourceToFloatRGBA(
			m_linearAccumTex.GetResource(), m_linearAccumTex.GetState(), w, h, linearF32))
		{
			xr_string exrPath = localPath + ".exr";
			savedExr = WriteOpenExrHalfRGB(exrPath.c_str(), linearF32.data(), w, h, invN);
			if (savedExr)
				Msg("* [PhotoCapture DX12] Saved %u-spp Linear HDR OpenEXR: %s (%ux%u)", localSamples, exrPath.c_str(), w, h);
			else
				Msg("! [PhotoCapture DX12] Failed writing EXR: %s", exrPath.c_str());
		}
	}

	if (wantDisplay && m_displayAccumTex.IsValid())
	{
		uint32_t w = 0, h = 0;
		std::vector<float> displayF32;
		if (xrDX12::CDx12RenderTarget::ReadbackResourceToFloatRGBA(
			m_displayAccumTex.GetResource(), m_displayAccumTex.GetState(), w, h, displayF32))
		{
			xr_string pngPath = localPath + ".png";
			savedPng = WriteConvergedPng(pngPath.c_str(), displayF32.data(), w, h, invN);
			if (savedPng)
				Msg("* [PhotoCapture DX12] Saved %u-spp Converged PNG: %s (%ux%u)", localSamples, pngPath.c_str(), w, h);
			else
				Msg("! [PhotoCapture DX12] Failed writing PNG: %s", pngPath.c_str());
		}
	}

	bool shouldPublish = false;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		m_exportInFlight.store(false, std::memory_order_release);
		if (m_captureGen == localGen)
		{
			// ReadbackResourceToFloatRGBA flushed all GPU queues, so releasing now is 100% safe with 0 idle VRAM.
			ReleaseCaptureTextures(dev.GetCurrentFrameFenceTarget());
			m_active.store(false, std::memory_order_release);
			shouldPublish = !m_cancelRequested;
			m_cancelRequested = false;
		}
	}

	if (!shouldPublish)
		return;

	// Extract short basename for clean user toast
	const char* shortName = localPath.c_str();
	for (const char* p = localPath.c_str(); *p; ++p)
	{
		if (*p == '\\' || *p == '/')
			shortName = p + 1;
	}

	string512 msg;
	if (savedPng && savedExr)
		xr_sprintf(msg, sizeof(msg), "Saved %uspp PNG + EXR: %s.{png,exr}", localSamples, shortName);
	else if (savedExr)
		xr_sprintf(msg, sizeof(msg), "Saved %uspp Linear EXR: %s.exr", localSamples, shortName);
	else if (savedPng)
		xr_sprintf(msg, sizeof(msg), "Saved %uspp PNG: %s.png", localSamples, shortName);
	else
		xr_sprintf(msg, sizeof(msg), "Photo capture failed during file export.");
	PublishResult(msg);
}

void CR5PhotoCapture::OnDeviceResetBegin()
{
	CancelCapture();
	auto& dev = xrDX12::CDx12Device::Instance();
	std::lock_guard<std::mutex> lock(m_mutex);
	m_cancelRequested = false;
	ReleaseCaptureTextures(dev.GetCurrentFrameFenceTarget());
}

void CR5PhotoCapture::OnLevelUnload()
{
	CancelCapture();
	auto& dev = xrDX12::CDx12Device::Instance();
	std::lock_guard<std::mutex> lock(m_mutex);
	m_cancelRequested = false;
	ReleaseCaptureTextures(dev.GetCurrentFrameFenceTarget());
}

void CR5PhotoCapture::Destroy()
{
	CancelCapture();
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		m_cancelRequested = false;
		ReleaseCaptureTextures(0);
	}
	m_csAccum.reset();
	m_shaderAttempted = false;
	m_shaderReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
}

#endif // defined(USE_DX12)
