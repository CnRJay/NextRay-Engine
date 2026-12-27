#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_crt_analog.h"
#include "r5_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../../xrEngine/IGame_Persistent.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

extern int ps_r4_native_graphics;
extern int ps_r4_hdr10_pda;

namespace
{
	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileCrtDxil(
		const char* entryPoint,
		const char* profile,
		xrDX12::EShaderStage stage)
	{
		D3D_SHADER_MACRO macros[3]{};
		macros[0] = { "USE_DX12_DXIL", "1" };
		macros[1] = { "USE_DX12_BINDLESS", "1" };
		macros[2] = { nullptr, nullptr };

		std::vector<u8> dxil;
		if (!CDX11ShaderCache::Instance().CompileOrLoadFileDXIL(
			"r5_crt_analog.hlsl", entryPoint, profile, macros, false, dxil, "DX12 CrtAnalog") || dxil.empty())
		{
			return nullptr;
		}

		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		const std::string fullName = std::string("r5_crt_analog.hlsl:") + entryPoint;
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), stage, xrDX12::EShaderFormat::DXC_DXIL_SM66, fullName.c_str()))
			return nullptr;
		return mod;
	}

	struct SCrtPipelineResetGuard
	{
		xrDX12::CDx12Backend& backend;
		~SCrtPipelineResetGuard()
		{
			backend.InvalidateBoundPipeline();
			xrDX12::NativePass::ResetRCacheAfterNativePass();
			backend.SetBackBufferAsTarget();
		}
	};
}

CR5CrtAnalog& CR5CrtAnalog::Instance()
{
	static CR5CrtAnalog s_instance;
	return s_instance;
}

float CR5CrtAnalog::GetMonotonicClockSeconds()
{
	static const auto s_t0 = std::chrono::steady_clock::now();
	const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - s_t0).count();
	// Wrap cleanly every 3600s so HLSL sin()/frac() keep full float32 precision in long sessions
	return float(std::fmod(elapsed, 3600.0));
}

bool CR5CrtAnalog::IsEnabled() const
{
	if (!ps_r4_native_graphics || !ps_r5_pda_crt_glitch)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved())
		return false;
	if (!dev.GetCaps().supportsShaderModel66)
		return false;
	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;
	if (m_shadersFailed.load(std::memory_order_acquire))
		return false;

	return true;
}

bool CR5CrtAnalog::IsHandlingPdaGlitch() const
{
	return ps_r4_native_graphics != 0 &&
		ps_r5_pda_crt_glitch != 0 &&
		IsEnabled() &&
		m_appliedToPdaThisFrame.load(std::memory_order_acquire);
}

void CR5CrtAnalog::ReleaseScratchIfDisabled()
{
	if (!ps_r4_native_graphics || !ps_r5_pda_crt_glitch)
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		if (m_scratch.IsValid())
			m_scratch.Destroy();
	}
}

void CR5CrtAnalog::OnResize()
{
	if (m_scratch.IsValid())
		m_scratch.Destroy();
}

void CR5CrtAnalog::OnDeviceReset()
{
	if (m_scratch.IsValid())
		m_scratch.Destroy();
	m_vs.reset();
	m_ps.reset();
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shadersFailed.store(false, std::memory_order_release);
	m_appliedToPdaThisFrame.store(false, std::memory_order_release);
	m_lastPsy.store(0.0f, std::memory_order_relaxed);
}

void CR5CrtAnalog::OnLevelUnload()
{
	if (m_scratch.IsValid())
		m_scratch.Destroy();
	m_appliedToPdaThisFrame.store(false, std::memory_order_release);
	m_lastPsy.store(0.0f, std::memory_order_relaxed);
}

void CR5CrtAnalog::Destroy()
{
	if (m_scratch.IsValid())
		m_scratch.Destroy();
	m_vs.reset();
	m_ps.reset();
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shadersFailed.store(false, std::memory_order_release);
	m_appliedToPdaThisFrame.store(false, std::memory_order_release);
	m_passes.store(0u, std::memory_order_relaxed);
	m_lastPsy.store(0.0f, std::memory_order_relaxed);
}

bool CR5CrtAnalog::EnsureShaders()
{
	if (m_shadersReady.load(std::memory_order_acquire))
		return true;
	if (m_shadersAttempted)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved() || !dev.GetCaps().supportsShaderModel66)
		return false;
	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;

	m_shadersAttempted = true;
	m_vs = CompileCrtDxil("VSCrtAnalog", "vs_6_6", xrDX12::EShaderStage::Vertex);
	m_ps = CompileCrtDxil("PSCrtAnalog", "ps_6_6", xrDX12::EShaderStage::Pixel);

	if (!m_vs || !m_ps)
	{
		m_vs.reset();
		m_ps.reset();
		m_shadersFailed.store(true, std::memory_order_release);
		Msg("! [DX12 CrtAnalog] Failed to compile r5_crt_analog.hlsl; falling back cleanly to untouched rt_ui_pda.");
		return false;
	}

	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 CrtAnalog] SM 6.6 Bindless PDA CRT/psy-glitch shaders ready.");
	return true;
}

bool CR5CrtAnalog::EnsureScratch(u32 width, u32 height, DXGI_FORMAT format)
{
	if (width == 0u || height == 0u || format == DXGI_FORMAT_UNKNOWN)
		return false;

	if (m_scratch.IsValid() &&
		m_scratch.GetWidth() == width &&
		m_scratch.GetHeight() == height &&
		m_scratch.GetFormat() == format)
	{
		return true;
	}

	// Fence-deferred Destroy() is called inside Create() if previously allocated
	if (!m_scratch.Create("r5_pda_crt_scratch", width, height, format, 1u, false, false, false))
	{
		Msg("! [DX12 CrtAnalog] Failed to allocate %ux%u scratch texture (fmt=%u).", width, height, u32(format));
		return false;
	}
	return m_scratch.IsValid() && m_scratch.GetSrv().IsValid();
}

ID3D12PipelineState* CR5CrtAnalog::GetPso(DXGI_FORMAT rtvFmt) const
{
	if (!m_vs || !m_ps || rtvFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;

	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vs->GetBytecode();
	desc.PS = m_ps->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = 1;
	desc.RTVFormats[0] = rtvFmt;
	desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = FALSE;

	desc.DepthStencilState.DepthEnable = FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.RenderTarget[0].BlendEnable = FALSE;
	desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vs->GetHash();
	key.psHash = m_ps->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash = uint64_t(rtvFmt) ^ 0x5235435254504441ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

bool CR5CrtAnalog::ApplyToPdaRt(xrDX12::CDx12RenderTarget* pdaRt)
{
	if (!IsEnabled())
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		ReleaseScratchIfDisabled();
		return false;
	}

	if (!pdaRt || !pdaRt->IsValid() || !pdaRt->GetResource())
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		return false;
	}

	// Read RT-safe snapshotted psy influence (PDA psy factor + actor psy health deficit)
	const float pdaPsy = Device.m_rt_env.valid
		? Device.m_rt_env.pda_psy_influence
		: (g_pGamePersistent ? g_pGamePersistent->pda_shader_data.pda_psy_influence : 0.0f);
	const float actorPsy = Device.m_rt_env.valid
		? Device.m_rt_env.actor_psy_influence
		: (g_pGamePersistent ? g_pGamePersistent->actor_data.psy_influence : 0.0f);
	const float pdaDisplay = Device.m_rt_env.valid
		? Device.m_rt_env.pda_display_factor
		: (g_pGamePersistent ? g_pGamePersistent->pda_shader_data.pda_display_factor : 1.0f);

	const float effPsy = clampr(std::max(pdaPsy, actorPsy), 0.0f, 1.0f);
	m_lastPsy.store(effPsy, std::memory_order_relaxed);

	// Zero-psy (or zero-intensity) fast path: skip CopyResource + fullscreen pass completely
	// (0.00 ms GPU cost, 100% pixel-exact crisp PDA text with zero darkening/tint/moire).
	if (effPsy <= 0.01f || ps_r5_crt_intensity <= 1e-4f)
	{
		m_appliedToPdaThisFrame.store(true, std::memory_order_release);
		return false;
	}

	const u32 width = pdaRt->GetWidth();
	const u32 height = pdaRt->GetHeight();
	const DXGI_FORMAT fmt = pdaRt->GetFormat();
	if (width == 0u || height == 0u || fmt == DXGI_FORMAT_UNKNOWN)
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		return false;
	}

	if (!EnsureShaders())
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		return false;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive() || dev.IsDeviceRemoved())
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		return false;
	}

	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* pso = GetPso(fmt);
	if (!cmd || !bindlessRS || !pso)
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		return false;
	}

	if (!EnsureScratch(width, height, fmt))
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		return false;
	}

	// When ps_r4_hdr10_pda != 0, UiHdr10Convert writes gamma-2.2 Rec.709 (NOT ST.2084 PQ Rec.2020)
	// into the backbuffer/rt_ui_pda so downstream pda_overlay + tonemap do not double-encode HDR10.
	const bool isPqRec2020 = dev.IsHdr10Active() && (fmt == DXGI_FORMAT_R10G10B10A2_UNORM) && (ps_r4_hdr10_pda == 0);

	SCrtAnalogCB cb{};
	cb.screenParams[0] = float(width);
	cb.screenParams[1] = float(height);
	cb.screenParams[2] = 1.0f / float(width);
	cb.screenParams[3] = 1.0f / float(height);
	cb.crtParams[0] = effPsy;
	cb.crtParams[1] = clampr(ps_r5_crt_intensity, 0.0f, 2.0f);
	cb.crtParams[2] = clampr(ps_r5_crt_scanlines, 0.0f, 1.0f);
	cb.crtParams[3] = GetMonotonicClockSeconds();
	cb.hdrParams[0] = isPqRec2020 ? 1.0f : 0.0f;
	cb.hdrParams[1] = GetEffectiveHdr10PaperWhiteNits();
	cb.hdrParams[2] = clampr(pdaDisplay, 0.0f, 1.0f);
	cb.hdrParams[3] = float(++m_frameSeed & 1023u);

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
	{
		m_appliedToPdaThisFrame.store(false, std::memory_order_release);
		return false;
	}

	auto& be = xrDX12::CDx12Backend::Instance();
	SCrtPipelineResetGuard resetGuard{ be };
	be.SetRenderTargets(0, nullptr, nullptr);

	PIX_EVENT(R5_PDA_CRT_ANALOG);

	// 1. Copy rt_ui_pda -> scratch
	pdaRt->TransitionTo(cmd, xrDX12::EResourceState::CopySrc);
	m_scratch.TransitionTo(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
	dev.FlushBarriers(cmd);
	cmd->CopyResource(m_scratch.GetResource(), pdaRt->GetResource());

	// 2. Fullscreen CRT / Psy-glitch pass: scratch -> rt_ui_pda
	m_scratch.TransitionTo(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	pdaRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);

	const D3D12_CPU_DESCRIPTOR_HANDLE rtv = pdaRt->GetRtvHandle();
	cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

	const D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	const D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	ID3D12DescriptorHeap* heaps[2] = {
		dev.GetSrvUavHeap().GetHeap(),
		dev.GetSamplerHeap().GetHeap()
	};
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);

	u32 rc[16]{};
	rc[0] = m_scratch.GetSrv().index;
	rc[1] = xrDX12::NativePass::SmpLinearClamp().index;

	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->DrawInstanced(3u, 1u, 0u, 0u);

	// 3. Leave rt_ui_pda in ShaderResourcePS for downstream pda_overlay sampling
	//    (~SCrtPipelineResetGuard restores backbuffer RTV/viewport via SetBackBufferAsTarget)
	pdaRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	dev.FlushBarriers(cmd);

	m_appliedToPdaThisFrame.store(true, std::memory_order_release);
	m_passes.fetch_add(1u, std::memory_order_relaxed);
	return true;
}

void CR5CrtAnalog::GetTelemetry(
	bool& outEnabled,
	bool& outShadersReady,
	bool& outScratchValid,
	u32& outScratchW,
	u32& outScratchH,
	float& outLastPsy,
	u32& outPasses) const
{
	outEnabled = IsEnabled();
	outShadersReady = m_shadersReady.load(std::memory_order_acquire);
	outScratchValid = m_scratch.IsValid();
	outScratchW = m_scratch.IsValid() ? m_scratch.GetWidth() : 0u;
	outScratchH = m_scratch.IsValid() ? m_scratch.GetHeight() : 0u;
	outLastPsy = m_lastPsy.load(std::memory_order_relaxed);
	outPasses = m_passes.load(std::memory_order_relaxed);
}

#endif // defined(USE_DX12)
