#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_grass_trails.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRender/xrRender_console.h"
#include <cmath>
#include <cstdlib>

CGrassTrails& CGrassTrails::Instance()
{
	static CGrassTrails s_instance;
	return s_instance;
}

void CGrassTrails::Destroy()
{
	m_nearTex[0].Destroy();
	m_nearTex[1].Destroy();
	m_farTex[0].Destroy();
	m_farTex[1].Destroy();
	m_stampsBuf.Destroy();
	m_csTrails.reset();

	m_attempted = false;
	m_ready = false;
	m_nearCurIdx = 0;
	m_farCurIdx = 0;
	m_nearCenterX = 0;
	m_nearCenterZ = 0;
	m_farCenterX = 0;
	m_farCenterZ = 0;
	m_nearValid = false;
	m_farValid = false;
}

void CGrassTrails::Clear()
{
	// Next Update() sets fullClear = 1u in GrassTrailCB, cleanly resetting all texels on GPU
	// without requiring an open command list during level_Unload().
	m_nearValid = false;
	m_farValid = false;
}

bool CGrassTrails::EnsureResources()
{
	if (m_ready)
		return true;
	if (m_attempted)
		return false;
	m_attempted = true;

	m_csTrails = xrDX12::NativePass::CompileShader("native_grass_trails.cs", xrDX12::EShaderStage::Compute);
	if (!m_csTrails)
		return false;

	if (!m_stampsBuf.CreateStructured("R5_GrassTrailStamps", MAX_STAMPS, sizeof(SGrassTrailStamp), false))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	if (!m_nearTex[0].Create("R5_GrassTrailNear0", NEAR_RES, NEAR_RES, DXGI_FORMAT_R8G8B8A8_UNORM, 1, true) ||
	    !m_nearTex[1].Create("R5_GrassTrailNear1", NEAR_RES, NEAR_RES, DXGI_FORMAT_R8G8B8A8_UNORM, 1, true) ||
	    !m_farTex[0].Create("R5_GrassTrailFar0", FAR_RES, FAR_RES, DXGI_FORMAT_R8G8B8A8_UNORM, 1, true) ||
	    !m_farTex[1].Create("R5_GrassTrailFar1", FAR_RES, FAR_RES, DXGI_FORMAT_R8G8B8A8_UNORM, 1, true))
	{
		Destroy();
		m_attempted = true;
		return false;
	}

	m_ready = true;
	m_nearValid = false;
	m_farValid = false;
	Msg("* [DX12 GrassTrails] Toroidal Grass Trail Maps initialized (Near 256x256 @ 0.5m, Far 512x512 @ 2.0m).");
	return true;
}

void CGrassTrails::Update(const Fvector& camPos, float dt,
                          const SGrassTrailStamp* stamps, u32 stampCount)
{
	if (!ps_r__grass_trails)
	{
		if (m_nearValid || m_farValid)
			Clear();
		return;
	}

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12GraphicsCommandList* cmd = dev.GetCommandList();
	if (!dev.IsFrameActive() || !cmd || !EnsureResources())
		return;

	PROF_EVENT("DX12 CGrassTrails::Update", PROF_CAT(Rendering));
	PIX_EVENT(NATIVE_GRASS_TRAILS);

	const u32 count = (stamps && stampCount > 0) ? _min(stampCount, MAX_STAMPS) : 0u;
	if (count > 0)
	{
		if (!m_stampsBuf.UploadData(cmd, dev.GetFrameIndex(), stamps, uint64_t(count) * sizeof(SGrassTrailStamp)))
			return;
	}

	const float clampedDt = clampr(dt, 0.0f, 0.1f);

	// 1. Near Ring (256x256 @ 0.5m/texel -> 128m x 128m)
	const int nearCX = static_cast<int>(floorf(camPos.x * NEAR_INV_CELL_SIZE));
	const int nearCZ = static_cast<int>(floorf(camPos.z * NEAR_INV_CELL_SIZE));
	const bool nearFullClear = !m_nearValid ||
		(std::abs(nearCX - m_nearCenterX) >= int(NEAR_RES)) ||
		(std::abs(nearCZ - m_nearCenterZ) >= int(NEAR_RES));

	SGrassTrailCB nearCb{};
	nearCb.curCenterX = nearCX;
	nearCb.curCenterZ = nearCZ;
	nearCb.prevCenterX = m_nearValid ? m_nearCenterX : nearCX;
	nearCb.prevCenterZ = m_nearValid ? m_nearCenterZ : nearCZ;
	nearCb.cellSize = NEAR_CELL_SIZE;
	nearCb.dt = clampedDt;
	nearCb.invRecoverySec = INV_RECOVERY_SEC;
	nearCb.ringSize = NEAR_RES;
	nearCb.stampCount = count;
	nearCb.fullClear = nearFullClear ? 1u : 0u;

	const u32 nearPrev = m_nearCurIdx;
	const u32 nearNext = 1u - m_nearCurIdx;
	{
		const auto cbSlice = xrDX12::NativePass::UploadCB(&nearCb, sizeof(nearCb));
		if (!cbSlice.IsValid())
			return;
		const xrDX12::NativePass::SSrvBind srvs[2] = {
			xrDX12::NativePass::SSrvBind::FromTex2D(m_nearTex[nearPrev]),
			xrDX12::NativePass::SSrvBind::FromBuffer(m_stampsBuf)
		};
		const xrDX12::NativePass::SUavBind uavs[1] = {
			xrDX12::NativePass::SUavBind::FromTex2D(m_nearTex[nearNext])
		};
		xrDX12::NativePass::DispatchCS(
			m_csTrails.get(), cbSlice, {}, srvs, 2, uavs, 1, nullptr, 0,
			(NEAR_RES + 7u) / 8u, (NEAR_RES + 7u) / 8u, 1u);
	}
	m_nearCurIdx = nearNext;
	m_nearCenterX = nearCX;
	m_nearCenterZ = nearCZ;
	m_nearValid = true;

	// 2. Far Ring (512x512 @ 2.0m/texel -> 1024m x 1024m)
	const int farCX = static_cast<int>(floorf(camPos.x * FAR_INV_CELL_SIZE));
	const int farCZ = static_cast<int>(floorf(camPos.z * FAR_INV_CELL_SIZE));
	const bool farFullClear = !m_farValid ||
		(std::abs(farCX - m_farCenterX) >= int(FAR_RES)) ||
		(std::abs(farCZ - m_farCenterZ) >= int(FAR_RES));

	SGrassTrailCB farCb{};
	farCb.curCenterX = farCX;
	farCb.curCenterZ = farCZ;
	farCb.prevCenterX = m_farValid ? m_farCenterX : farCX;
	farCb.prevCenterZ = m_farValid ? m_farCenterZ : farCZ;
	farCb.cellSize = FAR_CELL_SIZE;
	farCb.dt = clampedDt;
	farCb.invRecoverySec = INV_RECOVERY_SEC;
	farCb.ringSize = FAR_RES;
	farCb.stampCount = count;
	farCb.fullClear = farFullClear ? 1u : 0u;

	const D3D12_RESOURCE_STATES srvState =
		D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

	const u32 farPrev = m_farCurIdx;
	const u32 farNext = 1u - m_farCurIdx;
	{
		const auto cbSlice = xrDX12::NativePass::UploadCB(&farCb, sizeof(farCb));
		if (cbSlice.IsValid())
		{
			const xrDX12::NativePass::SSrvBind srvs[2] = {
				xrDX12::NativePass::SSrvBind::FromTex2D(m_farTex[farPrev]),
				xrDX12::NativePass::SSrvBind::FromBuffer(m_stampsBuf)
			};
			const xrDX12::NativePass::SUavBind uavs[1] = {
				xrDX12::NativePass::SUavBind::FromTex2D(m_farTex[farNext])
			};
			xrDX12::NativePass::DispatchCS(
				m_csTrails.get(), cbSlice, {}, srvs, 2, uavs, 1, nullptr, 0,
				(FAR_RES + 7u) / 8u, (FAR_RES + 7u) / 8u, 1u);
			m_farCurIdx = farNext;
			m_farCenterX = farCX;
			m_farCenterZ = farCZ;
			m_farValid = true;
		}
	}

	// Always transition active trail rings for Vertex Shader sampling (t4, t5) + next-frame CS SRV read
	m_nearTex[m_nearCurIdx].TransitionTo(cmd, srvState);
	if (m_farValid)
		m_farTex[m_farCurIdx].TransitionTo(cmd, srvState);

	// Restore RCache dirty flags so subsequent G-buffer / scene passes rebind cleanly
	xrDX12::NativePass::ResetRCacheAfterNativePass();
}

#endif // USE_DX12
