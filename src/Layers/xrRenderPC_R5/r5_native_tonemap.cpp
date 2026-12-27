#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_native_tonemap.h"
#include "../xrRender/xrRender_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"

#include <algorithm>
#include <string>
#include <vector>

namespace
{
	struct alignas(16) SNativeTonemapCB
	{
		float screenParams[4];  // x=width, y=height, z=1/width, w=1/height
		float tonemapParams[4]; // x=tonemapMode, y=paperWhiteNits, z=peakNits, w=frameSeed
	};

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileTonemapDxil(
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
			"r5_native_tonemap.hlsl", entryPoint, profile, macros, false, dxil, "DX12 NativeTonemap") || dxil.empty())
		{
			return nullptr;
		}

		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		const std::string fullName = std::string("r5_native_tonemap.hlsl:") + entryPoint;
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), stage, xrDX12::EShaderFormat::DXC_DXIL_SM66, fullName.c_str()))
			return nullptr;
		return mod;
	}

	struct SPipelineResetGuard
	{
		xrDX12::CDx12Backend& backend;
		~SPipelineResetGuard()
		{
			backend.InvalidateBoundPipeline();
			xrDX12::NativePass::ResetRCacheAfterNativePass();
		}
	};
}

CR5NativeTonemap& CR5NativeTonemap::Instance()
{
	static CR5NativeTonemap s_instance;
	return s_instance;
}

void CR5NativeTonemap::InvalidateCombine2Check()
{
	m_combine2Checked = false;
	m_combine2HasLinearOut = false;
}

bool CR5NativeTonemap::Combine2SupportsLinearOut()
{
	if (m_combine2Checked)
		return m_combine2HasLinearOut;

	m_combine2Checked = true;
	m_combine2HasLinearOut = false;

	string_path c2Path;
	strconcat(sizeof(c2Path), c2Path, ::Render ? ::Render->getShaderPath() : "r3\\", "combine_2_naa.ps");
	if (IReader* R = FS.r_open("$game_shaders$", c2Path))
	{
		const xr_string src(static_cast<const char*>(R->pointer()), R->length());
		FS.r_close(R);
		m_combine2HasLinearOut = (src.find("@nextray_linear_out") != xr_string::npos);
	}

	if (m_combine2HasLinearOut)
	{
		Msg("* [DX12 Tonemap] combine_2_naa.ps exports @nextray_linear_out (unified SDR tonemapping enabled).");
	}
	else
	{
		Msg("~ [DX12 Tonemap] combine_2_naa.ps overridden without @nextray_linear_out; auto-bypassing second SDR tonemap pass to prevent double-tonemapping.");
	}
	return m_combine2HasLinearOut;
}

bool CR5NativeTonemap::EnsureShaders()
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
	m_vsTonemap   = CompileTonemapDxil("VSNativeTonemap",  "vs_6_6", xrDX12::EShaderStage::Vertex);
	m_psTonemap   = CompileTonemapDxil("PSNativeTonemap",  "ps_6_6", xrDX12::EShaderStage::Pixel);
	m_psCalibrate = CompileTonemapDxil("PSHdr10Calibrate", "ps_6_6", xrDX12::EShaderStage::Pixel);

	if (!m_vsTonemap || !m_psTonemap || !m_psCalibrate)
	{
		m_vsTonemap.reset();
		m_psTonemap.reset();
		m_psCalibrate.reset();
		m_shadersFailed.store(true, std::memory_order_release);
		Msg("! [DX12 Tonemap] Failed to compile r5_native_tonemap.hlsl; falling back to combine_2 tonemapping.");
		return false;
	}

	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 Tonemap] SM 6.6 Bindless unified tonemapper & HDR10 calibration shaders ready.");
	return true;
}

bool CR5NativeTonemap::IsReadyForSdrTonemap()
{
	if (ps_r4_tonemap_mode <= 0)
		return false;
	if (m_shadersFailed.load(std::memory_order_acquire))
		return false;
	if (!Combine2SupportsLinearOut())
		return false;
	return EnsureShaders();
}

ID3D12PipelineState* CR5NativeTonemap::GetTonemapPso(DXGI_FORMAT rtvFmt) const
{
	if (!m_vsTonemap || !m_psTonemap || rtvFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsTonemap->GetBytecode();
	desc.PS = m_psTonemap->GetBytecode();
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
	key.vsHash = m_vsTonemap->GetHash();
	key.psHash = m_psTonemap->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash = uint64_t(rtvFmt) ^ 0x5235544F4E454D50ull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

ID3D12PipelineState* CR5NativeTonemap::GetCalibratePso(DXGI_FORMAT rtvFmt) const
{
	if (!m_vsTonemap || !m_psCalibrate || rtvFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsTonemap->GetBytecode();
	desc.PS = m_psCalibrate->GetBytecode();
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
	key.vsHash = m_vsTonemap->GetHash();
	key.psHash = m_psCalibrate->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1;
	key.renderStateHash = uint64_t(rtvFmt) ^ 0x484452313043414Cull;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

bool CR5NativeTonemap::ApplySdrTonemapToBackBuffer(xrDX12::CDx12RenderTarget* srcRt, u32 width, u32 height, int tonemapMode)
{
	if (!srcRt || !srcRt->IsValid() || width == 0u || height == 0u || tonemapMode <= 0)
		return false;
	if (!EnsureShaders())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive())
		return false;
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* pso = GetTonemapPso(dev.GetBackBufferFormat());
	if (!cmd || !bindlessRS || !pso)
		return false;

	SNativeTonemapCB cb{};
	cb.screenParams[0]  = float(width);
	cb.screenParams[1]  = float(height);
	cb.screenParams[2]  = 1.0f / float(width);
	cb.screenParams[3]  = 1.0f / float(height);
	cb.tonemapParams[0] = float(std::clamp(tonemapMode, 1, 4));
	cb.tonemapParams[1] = GetEffectiveHdr10PaperWhiteNits();
	cb.tonemapParams[2] = GetEffectiveHdr10PeakNits();
	cb.tonemapParams[3] = float(++m_frameSeed & 255u);

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be };
	PIX_EVENT(R5_NATIVE_TONEMAP_SDR);

	srcRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	be.SetBackBufferAsTarget();
	dev.FlushBarriers(cmd);

	const D3D12_CPU_DESCRIPTOR_HANDLE bbRtv = dev.GetCurrentBackBufferRtv();
	cmd->OMSetRenderTargets(1, &bbRtv, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	ID3D12DescriptorHeap* heaps[2] = { dev.GetSrvUavHeap().GetHeap(), dev.GetSamplerHeap().GetHeap() };
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);

	u32 rc[16]{};
	rc[0] = srcRt->GetSrvIndex().index;
	rc[1] = xrDX12::NativePass::SmpLinearClamp().index;
	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->DrawInstanced(3u, 1u, 0u, 0u);
	return true;
}

bool CR5NativeTonemap::ApplySdrTonemapToRt(xrDX12::CDx12RenderTarget* srcRt, xrDX12::CDx12RenderTarget* dstRt,
	u32 width, u32 height, int tonemapMode)
{
	if (!srcRt || !srcRt->IsValid() || !dstRt || !dstRt->IsValid() || width == 0u || height == 0u || tonemapMode <= 0)
		return false;
	if (!EnsureShaders())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive())
		return false;
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* pso = GetTonemapPso(dstRt->GetFormat());
	if (!cmd || !bindlessRS || !pso)
		return false;

	SNativeTonemapCB cb{};
	cb.screenParams[0]  = float(width);
	cb.screenParams[1]  = float(height);
	cb.screenParams[2]  = 1.0f / float(width);
	cb.screenParams[3]  = 1.0f / float(height);
	cb.tonemapParams[0] = float(std::clamp(tonemapMode, 1, 4));
	cb.tonemapParams[1] = GetEffectiveHdr10PaperWhiteNits();
	cb.tonemapParams[2] = GetEffectiveHdr10PeakNits();
	cb.tonemapParams[3] = float(++m_frameSeed & 255u);

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be };
	be.SetRenderTargets(0, nullptr, nullptr);
	PIX_EVENT(R5_NATIVE_TONEMAP_SDR_RT);

	srcRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	dstRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	dev.FlushBarriers(cmd);

	const D3D12_CPU_DESCRIPTOR_HANDLE rtv = dstRt->GetRtvHandle();
	cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	ID3D12DescriptorHeap* heaps[2] = { dev.GetSrvUavHeap().GetHeap(), dev.GetSamplerHeap().GetHeap() };
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);

	u32 rc[16]{};
	rc[0] = srcRt->GetSrvIndex().index;
	rc[1] = xrDX12::NativePass::SmpLinearClamp().index;
	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->DrawInstanced(3u, 1u, 0u, 0u);
	return true;
}

bool CR5NativeTonemap::RenderHdr10Calibration(u32 width, u32 height)
{
	if (width == 0u || height == 0u)
		return false;
	if (!EnsureShaders())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsFrameActive() || !dev.IsHdr10Active())
		return false;
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	ID3D12PipelineState* pso = GetCalibratePso(dev.GetBackBufferFormat());
	if (!cmd || !bindlessRS || !pso)
		return false;

	SNativeTonemapCB cb{};
	cb.screenParams[0]  = float(width);
	cb.screenParams[1]  = float(height);
	cb.screenParams[2]  = 1.0f / float(width);
	cb.screenParams[3]  = 1.0f / float(height);
	cb.tonemapParams[0] = float(ps_r4_tonemap_mode);
	cb.tonemapParams[1] = GetEffectiveHdr10PaperWhiteNits();
	cb.tonemapParams[2] = GetEffectiveHdr10PeakNits();
	cb.tonemapParams[3] = 0.0f;

	const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
	if (!cbSlice.IsValid())
		return false;

	auto& be = xrDX12::CDx12Backend::Instance();
	SPipelineResetGuard resetGuard{ be };
	PIX_EVENT(R5_HDR10_CALIBRATE);

	be.SetBackBufferAsTarget();
	dev.FlushBarriers(cmd);

	const D3D12_CPU_DESCRIPTOR_HANDLE bbRtv = dev.GetCurrentBackBufferRtv();
	cmd->OMSetRenderTargets(1, &bbRtv, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	ID3D12DescriptorHeap* heaps[2] = { dev.GetSrvUavHeap().GetHeap(), dev.GetSamplerHeap().GetHeap() };
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);

	u32 rc[16]{};
	cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
	cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	cmd->DrawInstanced(3u, 1u, 0u, 0u);
	return true;
}

void CR5NativeTonemap::OnDeviceReset()
{
	InvalidateCombine2Check();
}

void CR5NativeTonemap::Destroy()
{
	InvalidateCombine2Check();
	m_vsTonemap.reset();
	m_psTonemap.reset();
	m_psCalibrate.reset();
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shadersFailed.store(false, std::memory_order_release);
}

#endif // USE_DX12
