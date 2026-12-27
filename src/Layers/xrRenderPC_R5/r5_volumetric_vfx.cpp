#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_volumetric_vfx.h"
#include "r5_console.h"
#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_fluid_fire.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_backend.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderPC_R4/r4_shader_cache.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"
#include "../../xrEngine/IGame_Persistent.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

extern int ps_r4_native_graphics;

namespace
{
	constexpr D3D12_RESOURCE_STATES kSrvAll =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

	std::unique_ptr<xrDX12::CDx12ShaderModule> CompileVolVfxDxil(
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
			"native_volumetric_vfx.hlsl", entryPoint, profile, macros, false, dxil, "DX12 VolVfx") || dxil.empty())
		{
			return nullptr;
		}
		auto mod = std::make_unique<xrDX12::CDx12ShaderModule>();
		std::string fullName = std::string("native_volumetric_vfx.hlsl:") + entryPoint;
		if (!mod->InitFromBytecode(dxil.data(), dxil.size(), stage, xrDX12::EShaderFormat::DXC_DXIL_SM66, fullName.c_str()))
			return nullptr;
		return mod;
	}

	struct SPipelineResetGuard
	{
		xrDX12::CDx12Backend& backend;
		bool armed = false;
		~SPipelineResetGuard()
		{
			if (armed)
			{
				backend.InvalidateBoundPipeline();
				xrDX12::NativePass::ResetRCacheAfterNativePass();
			}
		}
	};

	// Conservative screen-space UV bounds for a world bounding sphere.
	// Handles camera inside/intersecting volume gracefully by returning full-screen [0, 0, 1, 1].
	bool ProjectSphereToScreenRect(
		const Fvector& worldCenter,
		float radius,
		const Fmatrix& mView,
		const Fmatrix& mProj,
		Fvector4& outRectUv)
	{
		Fvector viewCenter;
		mView.transform_tiny(viewCenter, worldCenter);
		const float z = viewCenter.z;
		const float r = std::max(radius, 0.25f);

		if (z + r <= 0.05f)
			return false;

		const float distSq = viewCenter.x * viewCenter.x +
			viewCenter.y * viewCenter.y +
			viewCenter.z * viewCenter.z;
		if (distSq <= (r + 0.20f) * (r + 0.20f) || z <= r + 0.12f)
		{
			outRectUv.set(0.0f, 0.0f, 1.0f, 1.0f);
			return true;
		}

		const float projX = std::fabs(mProj._11);
		const float projY = std::fabs(mProj._22);
		const float invZ = 1.0f / std::max(z, 0.05f);
		const float cxNdc = viewCenter.x * projX * invZ;
		const float cyNdc = viewCenter.y * projY * invZ;

		const float denom = std::sqrt(std::max(distSq - r * r, 0.01f));
		const float pad = 1.15f;
		const float rxNdc = (r / denom) * projX * pad;
		const float ryNdc = (r / denom) * projY * pad;

		const float minNdcX = cxNdc - rxNdc;
		const float maxNdcX = cxNdc + rxNdc;
		const float minNdcY = cyNdc - ryNdc;
		const float maxNdcY = cyNdc + ryNdc;

		if (maxNdcX < -1.0f || minNdcX > 1.0f || maxNdcY < -1.0f || minNdcY > 1.0f)
			return false;

		const float minU = clampr(minNdcX * 0.5f + 0.5f, 0.0f, 1.0f);
		const float maxU = clampr(maxNdcX * 0.5f + 0.5f, 0.0f, 1.0f);
		const float minV = clampr(0.5f - maxNdcY * 0.5f, 0.0f, 1.0f);
		const float maxV = clampr(0.5f - minNdcY * 0.5f, 0.0f, 1.0f);

		if (maxU - minU < 1e-4f || maxV - minV < 1e-4f)
			return false;

		outRectUv.set(minU, minV, maxU, maxV);
		return true;
	}

	int GetEffectiveExplosionMode()
	{
		if (ps_r5_vfx_volumetric_mode <= 0 || ps_r5_volumetric_explosions <= 0)
			return 0;
		return std::clamp(std::max(ps_r5_volumetric_explosions, ps_r5_vfx_volumetric_mode), 1, 2);
	}
}

CR5VolumetricVfx& CR5VolumetricVfx::Instance()
{
	static CR5VolumetricVfx s_instance;
	return s_instance;
}

bool CR5VolumetricVfx::IsEnabled() const
{
	if (!ps_r4_native_graphics || ps_r5_vfx_volumetric_mode <= 0)
		return false;
	if (ps_r5_volumetric_explosions <= 0 && ps_r5_volumetric_fire <= 0 && ps_r5_brush_fire <= 0)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || dev.IsDeviceRemoved())
		return false;
	if (!dev.GetCaps().supportsShaderModel66)
		return false;
	if (!xrShaderCompiler::IsDxcAvailable() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig())
		return false;
	if (m_shaderFailed.load(std::memory_order_acquire))
		return false;

	return true;
}

void CR5VolumetricVfx::ResetBrushSimSlots()
{
	std::memset(m_brushSlotSeed, 0, sizeof(m_brushSlotSeed));
	for (u32 s = 0; s < kMaxBrushSimSlots; ++s)
		m_brushSlotNeedsReset[s] = true;
	m_brushAccumSec = 0.0f;
}

void CR5VolumetricVfx::ReleaseGpuResources()
{
	m_blackbodyLutTex.Destroy();
	m_lutBuilt = false;
	m_brushSimTex[0].Destroy();
	m_brushSimTex[1].Destroy();
	m_brushSimIdx = 0u;
	ResetBrushSimSlots();
}

void CR5VolumetricVfx::OnResize()
{
	// Resolution-independent LUT & 256x256 brush sim atlas survive window resizes cleanly.
}

void CR5VolumetricVfx::OnLevelUnload()
{
	m_brushSimTex[0].Destroy();
	m_brushSimTex[1].Destroy();
	m_brushSimIdx = 0u;
	ResetBrushSimSlots();
	m_lastExplosions.store(0u, std::memory_order_relaxed);
	m_lastFires.store(0u, std::memory_order_relaxed);
	m_lastBrushFires.store(0u, std::memory_order_relaxed);
	m_lastSimSlots.store(0u, std::memory_order_relaxed);
}

void CR5VolumetricVfx::OnDeviceReset()
{
	ReleaseGpuResources();
	m_lastExplosions.store(0u, std::memory_order_relaxed);
	m_lastFires.store(0u, std::memory_order_relaxed);
	m_lastBrushFires.store(0u, std::memory_order_relaxed);
	m_lastSimSlots.store(0u, std::memory_order_relaxed);
}

void CR5VolumetricVfx::Destroy()
{
	ReleaseGpuResources();
	m_csBuildLut.reset();
	m_csSimBrush.reset();
	m_vsQuad.reset();
	m_psExplosion.reset();
	m_psExplosionHeat.reset();
	m_psFire.reset();
	m_psFireHeat.reset();
	m_psBrush.reset();
	m_psBrushHeat.reset();
	m_shadersAttempted = false;
	m_shadersReady.store(false, std::memory_order_release);
	m_shaderFailed.store(false, std::memory_order_release);
	m_lastExplosions.store(0u, std::memory_order_relaxed);
	m_lastFires.store(0u, std::memory_order_relaxed);
	m_lastBrushFires.store(0u, std::memory_order_relaxed);
	m_lastSimSlots.store(0u, std::memory_order_relaxed);
	m_renderPasses.store(0u, std::memory_order_relaxed);
}

bool CR5VolumetricVfx::EnsureShaders()
{
	if (m_shadersReady.load(std::memory_order_acquire))
		return true;
	if (m_shadersAttempted)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	if (!dev.IsCreated() || !xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig() || !xrShaderCompiler::IsDxcAvailable())
		return false;

	m_shadersAttempted = true;
	m_csBuildLut      = CompileVolVfxDxil("CSBuildBlackbodyLUT", "cs_6_6", xrDX12::EShaderStage::Compute);
	m_csSimBrush      = CompileVolVfxDxil("CSSimBrushFire",      "cs_6_6", xrDX12::EShaderStage::Compute);
	m_vsQuad          = CompileVolVfxDxil("VSVolVfx",            "vs_6_6", xrDX12::EShaderStage::Vertex);
	m_psExplosion     = CompileVolVfxDxil("PSVolExplosion",      "ps_6_6", xrDX12::EShaderStage::Pixel);
	m_psExplosionHeat = CompileVolVfxDxil("PSVolExplosionHeat",  "ps_6_6", xrDX12::EShaderStage::Pixel);
	m_psFire          = CompileVolVfxDxil("PSVolFire",           "ps_6_6", xrDX12::EShaderStage::Pixel);
	m_psFireHeat      = CompileVolVfxDxil("PSVolFireHeat",       "ps_6_6", xrDX12::EShaderStage::Pixel);
	m_psBrush         = CompileVolVfxDxil("PSVolBrushFire",      "ps_6_6", xrDX12::EShaderStage::Pixel);
	m_psBrushHeat     = CompileVolVfxDxil("PSVolBrushFireHeat",  "ps_6_6", xrDX12::EShaderStage::Pixel);

	if (!m_csBuildLut || !m_csSimBrush || !m_vsQuad ||
		!m_psExplosion || !m_psExplosionHeat ||
		!m_psFire || !m_psFireHeat ||
		!m_psBrush || !m_psBrushHeat)
	{
		m_csBuildLut.reset();
		m_csSimBrush.reset();
		m_vsQuad.reset();
		m_psExplosion.reset();
		m_psExplosionHeat.reset();
		m_psFire.reset();
		m_psFireHeat.reset();
		m_psBrush.reset();
		m_psBrushHeat.reset();
		m_shaderFailed.store(true, std::memory_order_release);
		Msg("! [DX12 VolVfx] Failed to compile native_volumetric_vfx.hlsl; volumetric VFX disabled.");
		return false;
	}

	m_shadersReady.store(true, std::memory_order_release);
	Msg("* [DX12 VolVfx] SM 6.6 Bindless volumetric explosions, openember fire & FireyJS brush fire shaders ready.");
	return true;
}

ID3D12PipelineState* CR5VolumetricVfx::GetComputePso(const xrDX12::CDx12ShaderModule* cs) const
{
	if (!cs)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	xrDX12::SComputePsoKey key{};
	key.csHash = cs->GetHash();
	key.usesBindlessRootSig = true;

	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.CS = cs->GetBytecode();
	return xrDX12::CDx12PsoCache::Instance().GetOrCreateComputePso(key, desc);
}

ID3D12PipelineState* CR5VolumetricVfx::GetVfxPso(
	const xrDX12::CDx12ShaderModule* ps,
	DXGI_FORMAT sceneFmt,
	DXGI_FORMAT heatFmt,
	uint64_t salt) const
{
	if (!m_vsQuad || !ps || sceneFmt == DXGI_FORMAT_UNKNOWN)
		return nullptr;
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!bindlessRS)
		return nullptr;

	const bool writeHeat = (heatFmt != DXGI_FORMAT_UNKNOWN);

	D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = bindlessRS;
	desc.VS = m_vsQuad->GetBytecode();
	desc.PS = ps->GetBytecode();
	desc.SampleMask = UINT_MAX;
	desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	desc.NumRenderTargets = writeHeat ? 2u : 1u;
	desc.RTVFormats[0] = sceneFmt;
	desc.RTVFormats[1] = writeHeat ? heatFmt : DXGI_FORMAT_UNKNOWN;
	desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
	desc.SampleDesc.Count = 1;

	desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	desc.RasterizerState.DepthClipEnable = FALSE;

	desc.DepthStencilState.DepthEnable = FALSE;
	desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	desc.DepthStencilState.StencilEnable = FALSE;

	desc.BlendState.AlphaToCoverageEnable = FALSE;
	desc.BlendState.IndependentBlendEnable = writeHeat ? TRUE : FALSE;

	// RT0: Premultiplied HDR composite (OutRGB = SrcRGB + DstRGB * (1 - SrcA))
	// Allows additive incandescent emission alongside dark smoke/soot occlusion in one pass.
	auto& rt0 = desc.BlendState.RenderTarget[0];
	rt0.BlendEnable = TRUE;
	rt0.LogicOpEnable = FALSE;
	rt0.SrcBlend = D3D12_BLEND_ONE;
	rt0.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
	rt0.BlendOp = D3D12_BLEND_OP_ADD;
	rt0.SrcBlendAlpha = D3D12_BLEND_ZERO;
	rt0.DestBlendAlpha = D3D12_BLEND_ONE;
	rt0.BlendOpAlpha = D3D12_BLEND_OP_ADD;
	rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;

	if (writeHeat)
	{
		// RT1: 3DSS-safe thermal stamp via MAX blend (cold pixels write 0 -> background strictly preserved)
		auto& rt1 = desc.BlendState.RenderTarget[1];
		rt1.BlendEnable = TRUE;
		rt1.LogicOpEnable = FALSE;
		rt1.SrcBlend = D3D12_BLEND_ONE;
		rt1.DestBlend = D3D12_BLEND_ONE;
		rt1.BlendOp = D3D12_BLEND_OP_MAX;
		rt1.SrcBlendAlpha = D3D12_BLEND_ZERO;
		rt1.DestBlendAlpha = D3D12_BLEND_ONE;
		rt1.BlendOpAlpha = D3D12_BLEND_OP_ADD;
		rt1.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;
	}

	xrDX12::SGraphicsPsoKey key{};
	key.vsHash = m_vsQuad->GetHash();
	key.psHash = ps->GetHash();
	key.inputLayoutHash = 0;
	key.rootSigKind = 1; // Bindless RootSig B
	key.renderStateHash = (uint64_t(sceneFmt) << 8) ^ uint64_t(heatFmt) ^ salt;

	return xrDX12::CDx12PsoCache::Instance().GetOrCreateGraphicsPso(key, desc);
}

bool CR5VolumetricVfx::EnsureBlackbodyLut(ID3D12GraphicsCommandList* cmd)
{
	if (m_lutBuilt && m_blackbodyLutTex.IsValid())
		return true;
	if (!cmd)
		return false;

	if (!m_blackbodyLutTex.IsValid())
	{
		if (!m_blackbodyLutTex.Create("r5_vfx_blackbody_lut", 256u, 1u, DXGI_FORMAT_R16G16B16A16_FLOAT, 1u, true, false, false))
			return false;
	}

	ID3D12PipelineState* pso = GetComputePso(m_csBuildLut.get());
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!pso || !bindlessRS)
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	m_blackbodyLutTex.TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	dev.FlushBarriers(cmd);

	ID3D12DescriptorHeap* heaps[2] = { dev.GetSrvUavHeap().GetHeap(), dev.GetSamplerHeap().GetHeap() };
	cmd->SetDescriptorHeaps(2, heaps);

	uint32_t rc[16]{};
	rc[0] = m_blackbodyLutTex.GetMipUav(0).index;

	cmd->SetComputeRootSignature(bindlessRS);
	cmd->SetPipelineState(pso);
	cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
	cmd->Dispatch(4u, 1u, 1u);

	m_blackbodyLutTex.TransitionTo(cmd, kSrvAll);
	dev.FlushBarriers(cmd);
	m_lutBuilt = true;
	return true;
}

bool CR5VolumetricVfx::EnsureBrushSimResources(ID3D12GraphicsCommandList* cmd)
{
	if (m_brushSimTex[0].IsValid() && m_brushSimTex[1].IsValid())
		return true;
	if (!cmd)
		return false;

	if (!m_brushSimTex[0].Create("r5_vfx_brush_sim0", 256u, 256u, DXGI_FORMAT_R16G16B16A16_FLOAT, 1u, true, false, false) ||
		!m_brushSimTex[1].Create("r5_vfx_brush_sim1", 256u, 256u, DXGI_FORMAT_R16G16B16A16_FLOAT, 1u, true, false, false))
	{
		m_brushSimTex[0].Destroy();
		m_brushSimTex[1].Destroy();
		return false;
	}

	m_brushSimTex[0].ClearUavFloat(cmd, 0.f, 0.f, 0.f, 0.f);
	m_brushSimTex[1].ClearUavFloat(cmd, 0.f, 0.f, 0.f, 0.f);
	m_brushSimIdx = 0u;
	ResetBrushSimSlots();
	return true;
}

void CR5VolumetricVfx::UpdateBrushFireSimulation(
	ID3D12GraphicsCommandList* cmd,
	const Fvector& camPos,
	const Fvector& camFwd,
	float timeGlobal,
	float dtSec,
	const Fvector4& windParams,
	float quenchScale)
{
	const auto& env = Device.m_rt_env;
	if (env.vol_brush_fire_count == 0u || ps_r5_brush_fire <= 0)
	{
		ResetBrushSimSlots();
		m_lastSimSlots.store(0u, std::memory_order_relaxed);
		return;
	}

	if (!EnsureBrushSimResources(cmd))
		return;

	// Pick up to 4 closest active patches for the 4 GPU 128x128 FireyJS quadrants
	struct SCand { u32 idx; float distSq; };
	SCand cands[CRenderDevice::SRenderEnvSnapshot::kMaxVolBrushFires];
	const u32 count = std::min(env.vol_brush_fire_count, u32(CRenderDevice::SRenderEnvSnapshot::kMaxVolBrushFires));
	for (u32 i = 0; i < count; ++i)
		cands[i] = { i, camPos.distance_to_sqr(env.vol_brush_fires[i].pos) };

	const u32 topK = std::min(count, kMaxBrushSimSlots);
	if (count > topK)
	{
		std::partial_sort(cands, cands + topK, cands + count,
			[](const SCand& a, const SCand& b) { return a.distSq < b.distSq; });
	}

	// Preserve existing quadrant slots for surviving seeds so fire simulation stays temporally coherent
	bool patchAssigned[kMaxBrushSimSlots]{};
	bool slotKept[kMaxBrushSimSlots]{};
	int  slotToPatchIdx[kMaxBrushSimSlots]{ -1, -1, -1, -1 };

	for (u32 s = 0; s < kMaxBrushSimSlots; ++s)
	{
		if (m_brushSlotSeed[s] == 0u)
			continue;
		for (u32 k = 0; k < topK; ++k)
		{
			if (!patchAssigned[k] && env.vol_brush_fires[cands[k].idx].seed == m_brushSlotSeed[s])
			{
				slotKept[s] = true;
				patchAssigned[k] = true;
				slotToPatchIdx[s] = int(cands[k].idx);
				break;
			}
		}
		if (!slotKept[s])
		{
			m_brushSlotSeed[s] = 0u;
			m_brushSlotNeedsReset[s] = true;
		}
	}

	for (u32 k = 0; k < topK; ++k)
	{
		if (patchAssigned[k])
			continue;
		for (u32 s = 0; s < kMaxBrushSimSlots; ++s)
		{
			if (m_brushSlotSeed[s] == 0u)
			{
				m_brushSlotSeed[s] = env.vol_brush_fires[cands[k].idx].seed;
				m_brushSlotNeedsReset[s] = true;
				slotToPatchIdx[s] = int(cands[k].idx);
				patchAssigned[k] = true;
				break;
			}
		}
	}

	u32 resetMask = 0u;
	u32 activeMask = 0u;
	u32 activeCount = 0u;
	SVolVfxCB simCb{};
	simCb.mViewProj = Fidentity;
	simCb.mInvViewProj = Fidentity;
	simCb.vCameraPos.set(camPos.x, camPos.y, camPos.z, timeGlobal);
	simCb.vWindParams = windParams;
	simCb.vVfxTuning.set(float(GetEffectiveExplosionMode()), 0.0f, quenchScale, 1.0f);

	for (u32 s = 0; s < kMaxBrushSimSlots; ++s)
	{
		if (slotToPatchIdx[s] < 0)
			continue;
		activeMask |= (1u << s);
		if (m_brushSlotNeedsReset[s])
			resetMask |= (1u << s);
		++activeCount;
		const SVolBrushFirePatchData& b = env.vol_brush_fires[slotToPatchIdx[s]];
		SVolVfxProxyGPU& dst = simCb.proxies[s];
		dst.worldPosAndRadius.set(b.pos.x, b.pos.y, b.pos.z, b.radius);
		dst.normalAndHeight.set(b.normal.x, b.normal.y, b.normal.z, 0.95f);
		dst.timingAndEnergy.set(b.ageSec, b.fuel, b.rainQuench, float(b.seed & 0xFFFFu));
		dst.extraParams.set(0.0f, float(s), (b.flags & 1u) ? 1.0f : 0.0f, 0.0f);
	}
	m_lastSimSlots.store(activeCount, std::memory_order_relaxed);
	if (activeMask == 0u)
		return;

	// Fixed 60 Hz sub-stepping (dt clamped <= 0.05s, max 3 sub-steps/frame, paused when Device.Paused())
	constexpr float kStepDt = 1.0f / 60.0f;
	u32 subSteps = 0u;
	if (!Device.Paused())
	{
		const float clampedDt = clampr(dtSec, 0.0f, 0.05f);
		m_brushAccumSec = std::min(m_brushAccumSec + clampedDt, kStepDt * 3.0f);
		while (m_brushAccumSec >= kStepDt && subSteps < 3u)
		{
			m_brushAccumSec -= kStepDt;
			++subSteps;
		}
	}
	if (resetMask != 0u && subSteps == 0u)
		subSteps = 1u;
	if (subSteps == 0u)
		return;

	ID3D12PipelineState* pso = GetComputePso(m_csSimBrush.get());
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!pso || !bindlessRS)
		return;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12DescriptorHeap* heaps[2] = { dev.GetSrvUavHeap().GetHeap(), dev.GetSamplerHeap().GetHeap() };
	cmd->SetDescriptorHeaps(2, heaps);

	for (u32 step = 0u; step < subSteps; ++step)
	{
		const u32 prevIdx = m_brushSimIdx;
		const u32 currIdx = 1u - prevIdx;

		simCb.vCameraFwd.set(camFwd.x, camFwd.y, camFwd.z, kStepDt);
		simCb.vCounts[0] = activeMask;
		simCb.vCounts[1] = 256u;
		simCb.vCounts[2] = 256u;
		simCb.vCounts[3] = (step == 0u) ? resetMask : 0u;

		const auto cbSlice = xrDX12::NativePass::UploadCB(&simCb, sizeof(simCb));
		if (!cbSlice.IsValid())
			break;

		m_brushSimTex[prevIdx].TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		m_brushSimTex[currIdx].TransitionTo(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dev.FlushBarriers(cmd);

		uint32_t rc[16]{};
		rc[0] = m_brushSimTex[prevIdx].GetSrv().index;
		rc[1] = m_brushSimTex[currIdx].GetMipUav(0).index;

		cmd->SetComputeRootSignature(bindlessRS);
		cmd->SetPipelineState(pso);
		cmd->SetComputeRoot32BitConstants(0, 16, rc, 0);
		cmd->SetComputeRootConstantBufferView(1, cbSlice.gpuAddr);
		cmd->Dispatch(32u, 32u, 1u);

		// Clear pending slot reset flags ONLY after the step==0 reset dispatch has actually submitted
		if (step == 0u && resetMask != 0u)
		{
			for (u32 s = 0; s < kMaxBrushSimSlots; ++s)
			{
				if ((resetMask & (1u << s)) != 0u)
					m_brushSlotNeedsReset[s] = false;
			}
		}

		m_brushSimIdx = currIdx;
	}

	m_brushSimTex[m_brushSimIdx].TransitionTo(cmd, kSrvAll);
	dev.FlushBarriers(cmd);
}

bool CR5VolumetricVfx::RenderMain(
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* heatRt,
	xrDX12::CDx12RenderTarget* posRt,
	u32 width,
	u32 height)
{
	if (g_pGamePersistent)
		g_pGamePersistent->SetVolBrushQuenchScale(ps_r5_brush_fire_quench);

	const bool onRT = CRenderThread::IsOnRenderThread();
	const Fmatrix& mView = onRT ? Device.m_rt_view.mView : Device.mView;
	const Fmatrix& mProj = onRT ? Device.m_rt_view.mProject : Device.mProject;
	const Fvector& camPos = onRT ? Device.m_rt_view.vCameraPosition : Device.vCameraPosition;
	const Fvector& camFwd = onRT ? Device.m_rt_view.vCameraDirection : Device.vCameraDirection;
	return RenderInternal(
		sceneRt, heatRt, posRt, width, height,
		mView, mProj, camPos, camFwd,
		true);
}

bool CR5VolumetricVfx::RenderSVP(
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* heatRt,
	xrDX12::CDx12RenderTarget* posRt,
	u32 width,
	u32 height,
	const Fmatrix& mView,
	const Fmatrix& mProj)
{
	Fmatrix invView;
	if (!invView.invert_b(mView))
		return false;
	const Fvector svpCamPos = invView.c;
	Fvector svpCamFwd = invView.k;
	if (svpCamFwd.square_magnitude() > 1e-6f)
		svpCamFwd.normalize();
	else
		return false;
	return RenderInternal(
		sceneRt, heatRt, posRt, width, height,
		mView, mProj, svpCamPos, svpCamFwd,
		false);
}

bool CR5VolumetricVfx::RenderInternal(
	xrDX12::CDx12RenderTarget* sceneRt,
	xrDX12::CDx12RenderTarget* heatRt,
	xrDX12::CDx12RenderTarget* posRt,
	u32 width,
	u32 height,
	const Fmatrix& mView,
	const Fmatrix& mProj,
	const Fvector& camPos,
	const Fvector& camFwd,
	bool isMainView)
{
	if (!IsEnabled() || !sceneRt || !posRt || width == 0u || height == 0u)
		return false;

	const auto& env = Device.m_rt_env;
	if (!env.valid)
		return false;

	const int expMode = GetEffectiveExplosionMode();
	const bool wantExp   = (expMode > 0 && env.vol_explosion_count > 0u);
	const bool wantFire  = (ps_r5_volumetric_fire != 0 && env.vol_fire_emitter_count > 0u);
	const bool wantBrush = (ps_r5_brush_fire != 0 && env.vol_brush_fire_count > 0u);

	if (isMainView)
	{
		m_lastExplosions.store(0u, std::memory_order_relaxed);
		m_lastFires.store(0u, std::memory_order_relaxed);
		m_lastBrushFires.store(0u, std::memory_order_relaxed);
		if (!wantBrush)
		{
			ResetBrushSimSlots();
			m_lastSimSlots.store(0u, std::memory_order_relaxed);
		}
	}

	if (!wantExp && !wantFire && !wantBrush)
		return false;

	if (!EnsureShaders())
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	ID3D12RootSignature* bindlessRS = xrDX12::CDx12PsoCache::Instance().GetBindlessRootSig();
	if (!cmd || !bindlessRS)
		return false;

	PIX_EVENT(VOLUMETRIC_VFX);

	Fmatrix mViewProj;
	mViewProj.mul(mProj, mView);
	Fmatrix mInvViewProj = Fidentity;
	if (!D3DXMatrixInverse(reinterpret_cast<D3DXMATRIX*>(&mInvViewProj), nullptr, reinterpret_cast<const D3DXMATRIX*>(&mViewProj)))
		return false;

	const float timeGlobal = CRenderThread::IsOnRenderThread() ? Device.m_rt_view.fTimeGlobal : Device.fTimeGlobal;
	const float dtSec = CRenderThread::IsOnRenderThread() ? Device.m_rt_view.fTimeDelta : Device.fTimeDelta;
	const Fvector4 windParams{
		_sin(env.wind_direction),
		_cos(env.wind_direction),
		clampr(env.wind_velocity * 0.01f + env.wind_strength_factor * 4.0f, 0.2f, 12.0f),
		clampr(env.rain_density, 0.0f, 1.0f)
	};
	const float ambientLum = clampr(
		(env.sun_color.x + env.hemi_color.x + env.ambient.x) * 0.2126f +
		(env.sun_color.y + env.hemi_color.y + env.ambient.y) * 0.7152f +
		(env.sun_color.z + env.hemi_color.z + env.ambient.z) * 0.0722f,
		0.18f, 2.5f);
	const float quenchScale = clampr(ps_r5_brush_fire_quench, 0.0f, 4.0f);
	const bool isHdr10 = (sceneRt->GetFormat() == DXGI_FORMAT_R16G16B16A16_FLOAT);

	// 1. Ensure 256x1 Planckian blackbody LUT & advance 60 Hz FireyJS brush fire sim (Main view only)
	SPipelineResetGuard resetGuard{ xrDX12::CDx12Backend::Instance(), true };
	if (!EnsureBlackbodyLut(cmd))
		return false;

	if (isMainView && wantBrush)
		UpdateBrushFireSimulation(cmd, camPos, camFwd, timeGlobal, dtSec, windParams, quenchScale);

	// 2. Build visible projected proxy lists for each active bucket (sorted back-to-front)
	struct SSortedProxy { float dist; SVolVfxProxyGPU gpu; };
	SSortedProxy fireList[kMaxProxies];
	u32 fireCount = 0u;
	SSortedProxy brushList[kMaxProxies];
	u32 brushCount = 0u;
	SSortedProxy expList[kMaxProxies];
	u32 expCount = 0u;

	if (wantFire)
	{
		const CNativeFluidFire* fluidFire =
			(ps_r4_native_graphics != 0 && ps_r4_fluid_fire != 0 &&
			 RImplementation.TargetMain && RImplementation.TargetMain->m_fluid_fire)
			? RImplementation.TargetMain->m_fluid_fire
			: nullptr;

		const u32 n = std::min(env.vol_fire_emitter_count, u32(CRenderDevice::SRenderEnvSnapshot::kMaxVolFireEmitters));
		for (u32 i = 0; i < n && fireCount < kMaxProxies; ++i)
		{
			const SVolFireEmitterData& f = env.vol_fire_emitters[i];
			if (f.intensity <= 0.01f)
				continue;
			// Prevent campfire double-rendering when 3D Eulerian fluid fire owns this campfire slot
			if (fluidFire && fluidFire->OwnsEmitterAt(f.pos))
				continue;
			const float camDist = camPos.distance_to(f.pos);
			if (camDist > 62.0f)
				continue;
			Fvector boundCenter = f.pos;
			boundCenter.y += f.height * 0.52f;
			const float boundR = std::max(f.radius * 1.9f, f.height * 0.75f);
			Fvector4 rectUv;
			if (!ProjectSphereToScreenRect(boundCenter, boundR, mView, mProj, rectUv))
				continue;

			SVolVfxProxyGPU dst{};
			dst.worldPosAndRadius.set(f.pos.x, f.pos.y, f.pos.z, f.radius);
			dst.normalAndHeight.set(0.0f, 1.0f, 0.0f, f.height);
			dst.screenRect = rectUv;
			dst.timingAndEnergy.set(f.intensity, 1.0f, 0.0f, float(f.seed & 0xFFFFu));
			dst.extraParams.set(float(f.kind), -1.0f, 0.0f, camDist);
			fireList[fireCount++] = { camDist, dst };
		}
		if (fireCount > 1u)
		{
			std::sort(fireList, fireList + fireCount,
				[](const SSortedProxy& a, const SSortedProxy& b) { return a.dist > b.dist; });
		}
	}

	if (wantBrush)
	{
		const bool simReady = (m_brushSimTex[m_brushSimIdx].IsValid());
		const u32 n = std::min(env.vol_brush_fire_count, u32(CRenderDevice::SRenderEnvSnapshot::kMaxVolBrushFires));
		for (u32 i = 0; i < n && brushCount < kMaxProxies; ++i)
		{
			const SVolBrushFirePatchData& b = env.vol_brush_fires[i];
			if (b.fuel <= 0.005f)
				continue;
			const float camDist = camPos.distance_to(b.pos);
			if (camDist > 70.0f)
				continue;
			const float ny = clampr(b.normal.y, -1.0f, 1.0f);
			const float slopeExtent = b.radius * std::sqrt(std::max(1.0f - ny * ny, 0.0f));
			Fvector boundCenter = b.pos;
			boundCenter.y += 0.35f;
			const float halfH = 0.60f + slopeExtent;
			const float boundR = std::sqrt(b.radius * b.radius * 1.35f + halfH * halfH);
			Fvector4 rectUv;
			if (!ProjectSphereToScreenRect(boundCenter, boundR, mView, mProj, rectUv))
				continue;

			int simSlot = -1;
			if (simReady)
			{
				for (u32 s = 0; s < kMaxBrushSimSlots; ++s)
				{
					if (m_brushSlotSeed[s] != 0u && m_brushSlotSeed[s] == b.seed)
					{
						simSlot = int(s);
						break;
					}
				}
			}

			SVolVfxProxyGPU dst{};
			dst.worldPosAndRadius.set(b.pos.x, b.pos.y, b.pos.z, b.radius);
			dst.normalAndHeight.set(b.normal.x, b.normal.y, b.normal.z, 0.95f);
			dst.screenRect = rectUv;
			dst.timingAndEnergy.set(b.ageSec, b.fuel, b.rainQuench, float(b.seed & 0xFFFFu));
			dst.extraParams.set(0.0f, float(simSlot), (b.flags & 1u) ? 1.0f : 0.0f, camDist);
			brushList[brushCount++] = { camDist, dst };
		}
		if (brushCount > 1u)
		{
			std::sort(brushList, brushList + brushCount,
				[](const SSortedProxy& a, const SSortedProxy& b) { return a.dist > b.dist; });
		}
	}

	if (wantExp)
	{
		const u32 n = std::min(env.vol_explosion_count, u32(CRenderDevice::SRenderEnvSnapshot::kMaxVolExplosions));
		for (u32 i = 0; i < n && expCount < kMaxProxies; ++i)
		{
			const SVolExplosionData& e = env.vol_explosions[i];
			if (e.ageSec >= e.durationSec)
				continue;
			const float normAge = clampr(e.ageSec / std::max(e.durationSec, 0.1f), 0.0f, 1.0f);
			const float camDist = camPos.distance_to(e.pos);
			if (camDist > 260.0f)
				continue;
			// Bounding sphere encloses both outer shock front and rising Mode-2 mushroom cap
			// Matches HLSL riseAxis = normalize(lerp(upNorm, float3(0, 1, 0), 0.85f))
			Fvector upNorm = e.normal;
			if (upNorm.square_magnitude() > 1e-6f)
				upNorm.normalize();
			else
				upNorm.set(0.0f, 1.0f, 0.0f);
			Fvector riseAxis;
			riseAxis.lerp(upNorm, Fvector().set(0.0f, 1.0f, 0.0f), 0.85f);
			riseAxis.normalize();
			const float riseH = (expMode >= 2) ? (e.blastRadius * 0.65f * std::pow(normAge, 0.72f)) : 0.0f;
			Fvector boundCenter = e.pos;
			boundCenter.mad(riseAxis, riseH * 0.5f);
			const float boundR = e.blastRadius * 1.48f + riseH * 0.6f;
			Fvector4 rectUv;
			if (!ProjectSphereToScreenRect(boundCenter, boundR, mView, mProj, rectUv))
				continue;

			SVolVfxProxyGPU dst{};
			dst.worldPosAndRadius.set(e.pos.x, e.pos.y, e.pos.z, e.blastRadius);
			dst.normalAndHeight.set(e.normal.x, e.normal.y, e.normal.z, e.durationSec);
			dst.screenRect = rectUv;
			dst.timingAndEnergy.set(e.ageSec, normAge, e.intensity, float(e.seed & 0xFFFFu));
			dst.extraParams.set((e.flags & 1u) ? 1.0f : 0.0f, -1.0f, 0.0f, camDist);
			expList[expCount++] = { camDist, dst };
		}
		if (expCount > 1u)
		{
			std::sort(expList, expList + expCount,
				[](const SSortedProxy& a, const SSortedProxy& b) { return a.dist > b.dist; });
		}
	}

	if (isMainView)
	{
		m_lastExplosions.store(expCount, std::memory_order_relaxed);
		m_lastFires.store(fireCount, std::memory_order_relaxed);
		m_lastBrushFires.store(brushCount, std::memory_order_relaxed);
	}

	if (fireCount == 0u && brushCount == 0u && expCount == 0u)
		return false;

	// 3. Prepare render targets & shared descriptor heap / viewport state
	const bool writeHeat = (heatRt != nullptr && ps_r5_world_thermals != 0 &&
		heatRt->GetWidth() == width && heatRt->GetHeight() == height);
	const DXGI_FORMAT sceneFmt = sceneRt->GetFormat();
	const DXGI_FORMAT heatFmt  = writeHeat ? heatRt->GetFormat() : DXGI_FORMAT_UNKNOWN;

	sceneRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	if (writeHeat)
		heatRt->TransitionTo(cmd, xrDX12::EResourceState::RenderTarget);
	posRt->TransitionTo(cmd, xrDX12::EResourceState::ShaderResourcePS);
	m_blackbodyLutTex.TransitionTo(cmd, kSrvAll);
	if (brushCount > 0u && m_brushSimTex[m_brushSimIdx].IsValid())
		m_brushSimTex[m_brushSimIdx].TransitionTo(cmd, kSrvAll);
	dev.FlushBarriers(cmd);

	D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = {
		sceneRt->GetRtvHandle(),
		writeHeat ? heatRt->GetRtvHandle() : D3D12_CPU_DESCRIPTOR_HANDLE{}
	};
	cmd->OMSetRenderTargets(writeHeat ? 2u : 1u, rtvs, FALSE, nullptr);

	D3D12_VIEWPORT vp{ 0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f };
	D3D12_RECT sc{ 0, 0, LONG(width), LONG(height) };
	cmd->RSSetViewports(1, &vp);
	cmd->RSSetScissorRects(1, &sc);

	ID3D12DescriptorHeap* heaps[2] = { dev.GetSrvUavHeap().GetHeap(), dev.GetSamplerHeap().GetHeap() };
	cmd->SetDescriptorHeaps(2, heaps);
	cmd->SetGraphicsRootSignature(bindlessRS);
	cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

	SVolVfxCB baseCb{};
	baseCb.mViewProj = mViewProj;
	baseCb.mInvViewProj = mInvViewProj;
	baseCb.vCameraPos.set(camPos.x, camPos.y, camPos.z, timeGlobal);
	baseCb.vCameraFwd.set(camFwd.x, camFwd.y, camFwd.z, clampr(dtSec, 0.0f, 0.05f));
	baseCb.vScreenParams.set(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
	baseCb.vWindParams = windParams;
	baseCb.vVfxTuning.set(float(expMode), isHdr10 ? 1.0f : 0.0f, quenchScale, ambientLum);
	baseCb.vCounts[1] = posRt->GetWidth();
	baseCb.vCounts[2] = posRt->GetHeight();

	const uint32_t posSrvIdx = posRt->GetSrvIndex().index;
	const uint32_t lutSrvIdx = m_blackbodyLutTex.GetSrv().index;
	const uint32_t smpIdx    = xrDX12::NativePass::SmpLinearClamp().index;

	bool drewAny = false;

	auto submitBucket = [&](const SSortedProxy* list, u32 count,
		const xrDX12::CDx12ShaderModule* psNoHeat,
		const xrDX12::CDx12ShaderModule* psWithHeat,
		uint64_t salt,
		bool bindBrushSim)
	{
		if (count == 0u)
			return;
		ID3D12PipelineState* pso = GetVfxPso(writeHeat ? psWithHeat : psNoHeat, sceneFmt, heatFmt, salt);
		if (!pso)
			return;

		SVolVfxCB cb = baseCb;
		cb.vCounts[0] = count;
		cb.vCounts[3] = 0u;
		for (u32 i = 0; i < count; ++i)
			cb.proxies[i] = list[i].gpu;

		const auto cbSlice = xrDX12::NativePass::UploadCB(&cb, sizeof(cb));
		if (!cbSlice.IsValid())
			return;

		uint32_t rc[16]{};
		rc[0] = posSrvIdx;
		rc[1] = lutSrvIdx;
		if (bindBrushSim)
		{
			rc[2] = m_brushSimTex[m_brushSimIdx].IsValid() ? m_brushSimTex[m_brushSimIdx].GetSrv().index : lutSrvIdx;
			rc[3] = smpIdx;
		}
		else
		{
			rc[2] = smpIdx;
		}

		cmd->SetPipelineState(pso);
		cmd->SetGraphicsRoot32BitConstants(0, 16, rc, 0);
		cmd->SetGraphicsRootConstantBufferView(1, cbSlice.gpuAddr);
		cmd->DrawInstanced(6u, count, 0u, 0u);
		drewAny = true;
	};

	// Draw order: ground brush fire -> campfire/burner plumes -> explosions (nearest/hottest on top)
	submitBucket(brushList, brushCount, m_psBrush.get(),     m_psBrushHeat.get(),     0x5646584252555348ull, true);
	submitBucket(fireList,  fireCount,  m_psFire.get(),      m_psFireHeat.get(),      0x5646584649524550ull, false);
	submitBucket(expList,   expCount,   m_psExplosion.get(), m_psExplosionHeat.get(), 0x5646584558504C4Full, false);

	if (drewAny && isMainView)
		m_renderPasses.fetch_add(1u, std::memory_order_relaxed);

	return drewAny;
}

void CR5VolumetricVfx::GetTelemetry(
	bool& outEnabled,
	bool& outShadersReady,
	u32& outLastExplosions,
	u32& outLastFires,
	u32& outLastBrushFires,
	u32& outSimSlotsActive,
	u32& outRenderPasses) const
{
	outEnabled        = IsEnabled();
	outShadersReady   = m_shadersReady.load(std::memory_order_acquire);
	outLastExplosions = m_lastExplosions.load(std::memory_order_relaxed);
	outLastFires      = m_lastFires.load(std::memory_order_relaxed);
	outLastBrushFires = m_lastBrushFires.load(std::memory_order_relaxed);
	outSimSlotsActive = m_lastSimSlots.load(std::memory_order_relaxed);
	outRenderPasses   = m_renderPasses.load(std::memory_order_relaxed);
}

#endif // defined(USE_DX12)
