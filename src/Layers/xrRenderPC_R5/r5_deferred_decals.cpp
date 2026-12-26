#include "stdafx.h"
#include "r5_deferred_decals.h"
#include "r5.h"
#include "r5_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_resource_base.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../xrRender/xrRender_console.h"
#include "../../xrCDB/xrCDB.h"

#include <algorithm>
#include <cctype>
#include <cstring>

extern int      ps_r4_native_graphics;
extern float    ps_r__WallmarkTTL;
extern BOOL     r_wallmarks_static;
extern Fvector4 ps_ssfx_blood_decals;
extern float    wallmark_range_static;

namespace
{
	bool ContainsNoCase(const char* haystack, const char* needle)
	{
		if (!haystack || !needle || !needle[0])
			return false;
		const size_t nlen = std::strlen(needle);
		for (const char* p = haystack; *p; ++p)
		{
			size_t i = 0;
			while (i < nlen && p[i] &&
				std::tolower(static_cast<unsigned char>(p[i])) == std::tolower(static_cast<unsigned char>(needle[i])))
			{
				++i;
			}
			if (i == nlen)
				return true;
		}
		return false;
	}

	xrDX12::SDescriptorIndex QueryLiveTextureSrv(const ref_texture& tex)
	{
		if (!tex)
			return {};
		CTexture* t = const_cast<CTexture*>(tex._get());
		ID3DBaseTexture* surf = t->surface_get();
		if (!surf)
			return {};
		xrDX12::SDescriptorIndex idx;
		if (surf->texture)
			idx = surf->texture->GetActiveSrvIndex();
		_RELEASE(surf);
		return idx;
	}
}

CDeferredDecalsDX12& CDeferredDecalsDX12::Instance()
{
	static CDeferredDecalsDX12 s_instance;
	return s_instance;
}

bool CDeferredDecalsDX12::IsEnabled() const
{
	if (!ps_r4_native_graphics || !ps_r5_deferred_decals)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved())
		return false;

	const auto& caps = dev.GetCaps();
	if (!caps.supportsShaderModel66 || !caps.supportsTypedUavLoad)
		return false;

	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;

	if (m_shaderFailed.load(std::memory_order_acquire))
		return false;

	return true;
}

void CDeferredDecalsDX12::DetectEcosystem()
{
	if (m_ecosystemDetected.load(std::memory_order_acquire))
		return;

	xrCriticalSectionGuard guard(&m_lock);
	if (m_ecosystemDetected.load(std::memory_order_relaxed))
		return;

	// Gate strictly on Atmospherics shader header so non-Atmos stereographic packs
	// never receive Atmos LSB2 PBR quantization or dither-cutout blood.
	const bool hasAtmos = (FS.exist("$game_shaders$", "r3\\atmos_shared.h") != nullptr);
	m_isAtmos.store(hasAtmos, std::memory_order_release);
	m_ecosystemDetected.store(true, std::memory_order_release);
}

bool CDeferredDecalsDX12::EnsureResources()
{
	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved() || !dev.IsFrameActive())
		return false;

	DetectEcosystem();

	if (!m_decalBuf.IsValid())
	{
		if (!m_decalBuf.CreateStructured("r5_deferred_decals", MAX_DEFERRED_DECALS, sizeof(SDecalGPU), false))
			return false;
		m_uploadedOnce = false;
		xrCriticalSectionGuard guard(&m_lock);
		m_dirty = true;
	}

	if (m_shaderReady.load(std::memory_order_acquire))
		return true;
	if (m_shaderAttempted)
		return false;
	m_shaderAttempted = true;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS || !xrShaderCompiler::IsDxcAvailable())
	{
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	// Explicitly forward G-Buffer encoding macros to DXC cs_6_6
	D3D_SHADER_MACRO macros[6]{};
	u32 mc = 0;
	macros[mc++] = { "USE_DX12_DXIL", "1" };
	macros[mc++] = { "USE_DX12_BINDLESS", "1" };
	if (CDX11ShaderCache::Instance().IsGBufferStereographic())
		macros[mc++] = { "GBUF_NORMAL_STEREOGRAPHIC", "1" };
	if (CDX11ShaderCache::Instance().IsGBufferHemiSq())
		macros[mc++] = { "GBUF_HEMI_SQRT", "1" };
	macros[mc] = { nullptr, nullptr };

	std::vector<u8> dxilBytes;
	const bool enable16Bit = dev.GetCaps().supportsNative16BitOps;
	if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
		"native_deferred_decals.cs", "main", "cs_6_6", macros, enable16Bit, dxilBytes, "DX12 DeferredDecals") ||
		dxilBytes.empty())
	{
		Msg("! [DX12 DeferredDecals] DXC cs_6_6 compilation failed for native_deferred_decals.cs — falling back to legacy wallmarks.");
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
	if (!mod->InitFromBytecode(dxilBytes.data(), dxilBytes.size(),
		xrDX12::EShaderStage::Compute, xrDX12::EShaderFormat::DXC_DXIL_SM66, "native_deferred_decals.cs"))
	{
		Msg("! [DX12 DeferredDecals] Shader module init failed — falling back to legacy wallmarks.");
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	xrDX12::SComputePsoKey psoKey{};
	psoKey.csHash = mod->GetHash();
	psoKey.usesBindlessRootSig = true;
	D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
	psoDesc.pRootSignature = bindlessRS;
	psoDesc.CS = mod->GetBytecode();
	if (xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(psoKey, psoDesc) == nullptr)
	{
		Msg("! [DX12 DeferredDecals] Compute PSO creation failed — falling back to legacy wallmarks.");
		m_shaderFailed.store(true, std::memory_order_release);
		return false;
	}

	m_csDecals = std::move(mod);
	m_shaderFailed.store(false, std::memory_order_release);
	m_shaderReady.store(true, std::memory_order_release);
	Msg("* [DX12 DeferredDecals] SM 6.6 Bindless Compute Deferred Decals initialized (slots=%u, Atmos=%d, stereo=%d, hemiSq=%d).",
		MAX_DEFERRED_DECALS, int(m_isAtmos.load(std::memory_order_acquire)),
		int(CDX11ShaderCache::Instance().IsGBufferStereographic()),
		int(CDX11ShaderCache::Instance().IsGBufferHemiSq()));
	return true;
}

bool CDeferredDecalsDX12::AddDecal(
	const CDB::TRI* pTri,
	const Fvector* pVerts,
	const Fvector& contact_point,
	ref_shader hShader,
	float sz,
	float ttl,
	bool ignore_opt,
	float rotation)
{
	if (!r_wallmarks_static)
		return true;

	if (!pTri || !pVerts || !hShader || sz <= EPS_S)
		return false;

	// Extract s_base texture from shader pass 0
	ref_texture baseTex;
	LPCSTR psName = nullptr;
	if (hShader->E[0] && !hShader->E[0]->passes.empty() && hShader->E[0]->passes[0])
	{
		const SPass* pass0 = hShader->E[0]->passes[0]._get();
		if (pass0->ps && pass0->ps->cName.size())
			psName = pass0->ps->cName.c_str();
		if (pass0->T)
		{
			const auto& tlist = *pass0->T;
			u32 baseStage = 0;
			if (pass0->constants)
			{
				if (ref_constant c = pass0->constants->get("s_base"))
				{
					if (c->destination == RC_dest_sampler)
						baseStage = u32(c->samp.index);
				}
			}
			for (const auto& entry : tlist)
			{
				if (entry.first == baseStage && entry.second)
				{
					baseTex = entry.second;
					break;
				}
			}
			if (!baseTex && !tlist.empty())
				baseTex = tlist[0].second;
		}
	}

	if (!baseTex)
		return false;

	// Never call baseTex->Load() here (physics worker threads may call AddDecal).
	// If already loaded, validate SRV immediately; if not yet loaded, defer Load() to Dispatch() on Render Thread.
	xrDX12::SDescriptorIndex srvIdx;
	if (baseTex->IsLoaded())
	{
		srvIdx = QueryLiveTextureSrv(baseTex);
		if (!srvIdx.IsValid())
			return false;
	}

	// Compute outward triangle normal via engine winding; skip degenerate zero-area tris
	Fvector N;
	N.mknormal_non_normalized(pVerts[pTri->verts[0]], pVerts[pTri->verts[1]], pVerts[pTri->verts[2]]);
	const float nLenSq = N.square_magnitude();
	if (nLenSq < 1e-10f)
		return true;
	N.mul(1.0f / _sqrt(nLenSq));

	// Build orthonormal tangent in the decal plane matching WallmarksEngine::BuildMatrix()
	// (vRight = -T, vUp = B = cross(N, T)) and rotate around N by deg2rad(rotation)
	Fvector refUp;
	refUp.set(0.0f, 1.0f, 0.0f);
	if (_abs(N.y) > 0.99f)
		refUp.set(1.0f, 0.0f, 0.0f);

	Fvector T, B;
	T.crossproduct(refUp, N);
	if (T.square_magnitude() < 1e-8f)
		return false;
	T.normalize();
	B.crossproduct(N, T);
	B.normalize();

	const float rad = deg2rad(rotation);
	const float cs = _cos(rad);
	const float sn = _sin(rad);
	Fvector rotT;
	rotT.mul(T, cs);
	rotT.mad(B, sn);
	rotT.normalize_safe();

	DetectEcosystem();

	const char* texName = baseTex->cName.size() ? baseTex->cName.c_str() : "";
	const bool isBlood = ContainsNoCase(psName, "wallmark_blood") ||
		(RImplementation.o.ssfx_blood != 0 && ContainsNoCase(texName, "wm_blood_"));

	u32 flags = kFlagSkipFlora;
	if (isBlood)
	{
		flags |= kFlagBlood;
		if (m_isAtmos.load(std::memory_order_acquire))
			flags |= kFlagDitherCutout;
	}

	const float timeStart = RDEVICE.fTimeGlobal;
	const float timeEnd = (ttl == 0.0f) ? (ps_r__WallmarkTTL * 15.0f) : ttl;
	const float depthExtent = _max(sz * 0.5f, 0.08f);
	const float range = (wallmark_range_static > 15.0f) ? wallmark_range_static : 100.0f;

	SDecalGPU gpu{};
	gpu.posWorld = contact_point;
	gpu.radius = sz;
	gpu.normalWorld = N;
	gpu.depthExtent = depthExtent;
	gpu.tangentWorld = rotT;
	gpu.texSrvIndex = srvIdx.IsValid() ? srvIdx.index : xrDX12::kInvalidDescriptor;
	gpu.timeStart = timeStart;
	gpu.timeEnd = timeEnd;
	gpu.flags = flags;
	gpu.fadeDistSqr = range * range;

	xrCriticalSectionGuard guard(&m_lock);

	// Deduplicate decals with the same shader within 0.02m (matches WallmarksEngine)
	u32 targetIdx = MAX_DEFERRED_DECALS;
	if (!ignore_opt)
	{
		for (u32 i = 0; i < MAX_DEFERRED_DECALS; ++i)
		{
			if (m_slots[i].active &&
				m_slots[i].shader == hShader &&
				m_slots[i].gpu.posWorld.similar(contact_point, 0.02f))
			{
				targetIdx = i;
				break;
			}
		}
	}

	if (targetIdx == MAX_DEFERRED_DECALS)
	{
		targetIdx = m_writeCursor;
		m_writeCursor = (m_writeCursor + 1u) % MAX_DEFERRED_DECALS;
	}

	SDecalSlot& dst = m_slots[targetIdx];
	if (!dst.active)
		++m_activeCount;
	dst.gpu = gpu;
	dst.shader = hShader;
	dst.tex = baseTex;
	dst.seq = m_nextSeq++;
	dst.active = true;
	m_dirty = true;
	return true;
}

u32 CDeferredDecalsDX12::ExpireAndCompactLocked(float timeNow, bool& outNeedUpload, u64& outStagedSeq)
{
	outNeedUpload = m_dirty || !m_uploadedOnce;
	outStagedSeq = m_nextSeq;

	struct SActiveRef
	{
		u64 seq;
		u32 slotIdx;
	};
	SActiveRef refs[MAX_DEFERRED_DECALS];
	u32 activeTotal = 0;
	u32 readyCount = 0;

	for (u32 i = 0; i < MAX_DEFERRED_DECALS; ++i)
	{
		SDecalSlot& s = m_slots[i];
		if (!s.active)
			continue;

		if (s.gpu.timeEnd >= 0.0f && (timeNow - s.gpu.timeStart) >= s.gpu.timeEnd)
		{
			s.active = false;
			s.shader.destroy();
			s.tex.destroy();
			m_dirty = true;
			outNeedUpload = true;
			continue;
		}

		if (!s.tex || !s.tex->IsLoaded())
		{
			// Still awaiting deferred Render Thread load — keep active and retry next frame
			++activeTotal;
			m_dirty = true;
			continue;
		}

		const xrDX12::SDescriptorIndex liveSrv = QueryLiveTextureSrv(s.tex);
		if (!liveSrv.IsValid())
		{
			s.active = false;
			s.shader.destroy();
			s.tex.destroy();
			m_dirty = true;
			outNeedUpload = true;
			continue;
		}

		if (liveSrv.index != s.gpu.texSrvIndex)
		{
			s.gpu.texSrvIndex = liveSrv.index;
			m_dirty = true;
			outNeedUpload = true;
		}

		++activeTotal;
		refs[readyCount++] = { s.seq, i };
	}

	m_activeCount = activeTotal;

	if (readyCount == 0)
	{
		if (activeTotal == 0)
			m_dirty = false;
		m_uploadStaging.clear();
		return 0;
	}

	if (outNeedUpload)
	{
		// Deterministic chronological order (oldest -> newest) across ring wraparound and in-place dedupe
		std::sort(refs, refs + readyCount, [](const SActiveRef& a, const SActiveRef& b)
		{
			return a.seq < b.seq;
		});

		m_uploadStaging.resize(readyCount);
		for (u32 i = 0; i < readyCount; ++i)
			m_uploadStaging[i] = m_slots[refs[i].slotIdx].gpu;
	}

	return readyCount;
}

void CDeferredDecalsDX12::Dispatch(
	xrDX12::CDx12RenderTarget* posRt,
	xrDX12::CDx12RenderTarget* colRt,
	xrDX12::CDx12RenderTarget* mvRt,
	ID3DDepthStencilView* depthDsv,
	u32 width,
	u32 height,
	bool isSVP)
{
	if (!IsEnabled())
		return;
	if (!posRt || !posRt->IsValid() || !colRt || !colRt->IsValid() || !colRt->GetUavIndex().IsValid() ||
		width == 0 || height == 0)
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved())
		return;

	const float timeNow = CRenderThread::IsOnRenderThread()
		? Device.m_rt_view.fTimeGlobal
		: Device.fTimeGlobal;

	// Complete any deferred wallmark texture loads on the Render Thread without holding m_lock
	std::vector<ref_texture> pendingLoads;
	{
		xrCriticalSectionGuard guard(&m_lock);
		if (m_activeCount == 0 && !m_dirty)
			return;
		for (u32 i = 0; i < MAX_DEFERRED_DECALS; ++i)
		{
			if (m_slots[i].active && m_slots[i].tex && !m_slots[i].tex->IsLoaded())
				pendingLoads.push_back(m_slots[i].tex);
		}
	}
	for (ref_texture& tex : pendingLoads)
	{
		if (tex && !tex->IsLoaded())
			tex->Load();
	}

	u32 readyCount = 0;
	bool needUpload = false;
	u64 stagedSeq = 0;
	{
		xrCriticalSectionGuard guard(&m_lock);
		readyCount = ExpireAndCompactLocked(timeNow, needUpload, stagedSeq);
		if (readyCount == 0)
			return;
	}

	if (!EnsureResources())
		return;

	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!cmd)
		return;

	PIX_EVENT(NATIVE_DEFERRED_DECALS);

	auto& be = xrDX12::CDx12Backend::Instance();
	be.SetRenderTargets(0, nullptr, nullptr);

	// Upload compacted decal buffer when dirty, expired, or newly created;
	// preserve m_dirty on transient UploadData failure so the next frame retries.
	if (needUpload || !m_uploadedOnce)
	{
		bool uploadedOk = false;
		{
			xrCriticalSectionGuard guard(&m_lock);
			if (m_uploadStaging.empty())
				return;
			readyCount = static_cast<u32>(m_uploadStaging.size());
			uploadedOk = m_decalBuf.UploadData(cmd, dev.GetFrameIndex(), m_uploadStaging.data(), sizeof(SDecalGPU) * readyCount);
			if (uploadedOk)
			{
				m_uploadedOnce = true;
				if (m_nextSeq == stagedSeq && readyCount == m_activeCount)
					m_dirty = false;
			}
			else
			{
				m_dirty = true;
			}
		}
		if (!uploadedOk)
			return;
	}

	const bool hasValidMv = (mvRt && mvRt->IsValid() && mvRt->GetSrvIndex().IsValid());
	m_decalBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceCS);
	if (hasValidMv)
		mvRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourceCS);

	// Bind hardware depth SRV for HUD exclusion on SVP AND on Main whenever mvRt is absent
	u32 depthSrvIdx = xrDX12::kInvalidDescriptor;
	bool transitionedSwapchainDepth = false;
	if ((isSVP || !hasValidMv) && depthDsv)
	{
		if (!depthDsv->isSwapchainDepth && depthDsv->ownerRT &&
			depthDsv->ownerRT->IsValid() && depthDsv->ownerRT->GetSrvIndex().IsValid())
		{
			depthDsv->ownerRT->TransitionTo(cmd, xrDX12::EResourceState::DepthRead);
			depthSrvIdx = depthDsv->ownerRT->GetSrvIndex().index;
		}
		else if (depthDsv->isSwapchainDepth && dev.GetMainDepthResource() && dev.GetMainDepthSrv().IsValid())
		{
			dev.EnsureMainDepthWrite();
			dev.TransitionTexture(cmd, dev.GetMainDepthResource(),
				xrDX12::EResourceState::DepthWrite, xrDX12::EResourceState::DepthRead, true);
			depthSrvIdx = dev.GetMainDepthSrv().index;
			transitionedSwapchainDepth = true;
		}
	}

	colRt->TransitionTo(cmd, xrDX12::EResourceState::UnorderedAccess);

	const auto& RV = Device.m_rt_view;
	SDeferredDecalFrameCB frameCB{};
	frameCB.mView = RV.mView;
	frameCB.mInvView = RV.mInvView;
	frameCB.vProjParams.set(RV.mProject._11, RV.mProject._22, RV.mProject._31, RV.mProject._32);
	frameCB.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));

	const float range = (wallmark_range_static > 15.0f) ? wallmark_range_static : 100.0f;
	SDeferredDecalPassCB passCB{};
	passCB.decalCount      = readyCount;
	passCB.timeNow         = timeNow;
	passCB.isSVP           = isSVP ? 1u : 0u;
	passCB.isAtmosPbr      = m_isAtmos.load(std::memory_order_acquire) ? 1u : 0u;
	passCB.bloodScale      = ps_ssfx_blood_decals.x;
	passCB.bloodAlphaScale = ps_ssfx_blood_decals.y;
	passCB.maxRange        = range;
	passCB.pad             = 0u;

	const auto frameSlice = xrDX12::NativePass::UploadCB(&frameCB, sizeof(frameCB));
	const auto passSlice  = xrDX12::NativePass::UploadCB(&passCB, sizeof(passCB));
	if (!frameSlice.IsValid() || !passSlice.IsValid())
	{
		if (transitionedSwapchainDepth)
		{
			dev.TransitionTexture(cmd, dev.GetMainDepthResource(),
				xrDX12::EResourceState::DepthRead, xrDX12::EResourceState::DepthWrite, true);
		}
		return;
	}

	const xrDX12::SDescriptorIndex linearSmp = xrDX12::NativePass::SmpLinearClamp();
	u32 rc[16]{};
	rc[0] = posRt->GetSrvIndex().index;
	rc[1] = hasValidMv ? mvRt->GetSrvIndex().index : be.GetNullSrv().index;
	rc[2] = m_decalBuf.GetSrv().index;
	rc[3] = depthSrvIdx;
	rc[4] = colRt->GetUavIndex().index;
	rc[5] = linearSmp.IsValid() ? linearSmp.index : xrDX12::kSamplerLinearClamp;

	const u32 groupX = (width + 15u) / 16u;
	const u32 groupY = (height + 15u) / 16u;
	be.DispatchBindless(m_csDecals.get(), groupX, groupY, 1u, rc, frameSlice.gpuAddr, passSlice.gpuAddr);

	dev.QueueUavBarrier(cmd, colRt->GetResource());
	if (transitionedSwapchainDepth)
	{
		dev.TransitionTexture(cmd, dev.GetMainDepthResource(),
			xrDX12::EResourceState::DepthRead, xrDX12::EResourceState::DepthWrite, true);
	}
	xrDX12::NativePass::ResetRCacheAfterNativePass();
	m_dispatchesTotal.fetch_add(1u, std::memory_order_relaxed);
}

void CDeferredDecalsDX12::Clear()
{
	xrCriticalSectionGuard guard(&m_lock);
	for (u32 i = 0; i < MAX_DEFERRED_DECALS; ++i)
	{
		m_slots[i].active = false;
		m_slots[i].seq = 0;
		m_slots[i].shader.destroy();
		m_slots[i].tex.destroy();
	}
	m_writeCursor = 0;
	m_activeCount = 0;
	m_dirty = true;
	m_uploadStaging.clear();
}

void CDeferredDecalsDX12::OnDeviceReset()
{
	xrCriticalSectionGuard guard(&m_lock);
	m_decalBuf.Destroy();
	m_csDecals.reset();
	m_shaderAttempted = false;
	m_shaderReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
	m_ecosystemDetected.store(false, std::memory_order_release);
	m_isAtmos.store(false, std::memory_order_release);
	m_uploadedOnce = false;
	m_dirty = true;
	m_uploadStaging.clear();
}

void CDeferredDecalsDX12::Destroy()
{
	Clear();
	xrCriticalSectionGuard guard(&m_lock);
	m_decalBuf.Destroy();
	m_csDecals.reset();
	m_shaderAttempted = false;
	m_shaderReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
	m_ecosystemDetected.store(false, std::memory_order_release);
	m_isAtmos.store(false, std::memory_order_release);
	m_uploadedOnce = false;
	m_dispatchesTotal.store(0u, std::memory_order_relaxed);
}

void CDeferredDecalsDX12::GetTelemetry(
	bool& outEnabled, bool& outShaderReady, bool& outTypedUav, u32& outActiveCount, u32& outDispatches) const
{
	outEnabled = IsEnabled();
	outShaderReady = IsShaderReady();
	outTypedUav = xrDX12::CDx12Device::Instance().GetCaps().supportsTypedUavLoad;
	outDispatches = m_dispatchesTotal.load(std::memory_order_relaxed);
	xrCriticalSectionGuard guard(&m_lock);
	outActiveCount = m_activeCount;
}
