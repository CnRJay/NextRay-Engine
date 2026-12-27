#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRenderDX12/dx12_buffer.h"
#include "../../xrEngine/device.h"

#include <atomic>
#include <memory>

// ============================================================================
// xrRenderPC_R5 — Native DX12 GPU-Instanced Physical Shell Casings
// ============================================================================
// Renders up to 768 persistent physical shell casings (SShellInstanceGPU) via
// SM 6.6 Bindless RootSig B vertex-pulling + DrawIndexedInstanced on BOTH Main
// and True PIP SVP viewports:
//   - RT0 (rt_Generic_0): PBR-lit metallic brass / red shotgun polymer hull
//   - RT1 (rt_Heat):      6-second exponential thermal glow ONLY on casing pixels
//   - Depth:              LESSEQUAL test + depth write enabled (opaque geometry)

class CNativeShellsDX12
{
public:
	static constexpr u32 kMaxShells = CRenderDevice::SRenderEnvSnapshot::kMaxPhysicalShells;

	static CNativeShellsDX12& Instance();

	bool Render(
		xrDX12::CDx12RenderTarget* colorRt,
		xrDX12::CDx12RenderTarget* heatRt,
		xrDX12::CDx12RenderTarget* mvRt,
		ID3DDepthStencilView* depthDsv,
		u32 width,
		u32 height,
		bool isSVP,
		const Fmatrix& viewMat,
		const Fmatrix& viewProjMat,
		const Fmatrix& prevViewProjMat,
		const Fvector& camPos,
		bool sunEnabled);

	void OnLevelUnload();
	void OnDeviceReset();
	void Destroy();

private:
	struct alignas(16) SShellsPassCB
	{
		Fmatrix  mViewProj;
		Fmatrix  mPrevViewProj;
		Fmatrix  mView;
		Fvector4 vCameraPos;     // xyz = camWorldPos, w = isSVP (0/1)
		Fvector4 vSunDirWorld;   // xyz = world dir TOWARD sun, w = sunActive (0/1)
		Fvector4 vSunColor;      // rgb = sunColor, w = sunIntensity
		Fvector4 vHemiColor;     // rgb = hemiColor, w = isUnderground (0/1)
		Fvector4 vAmbientColor;  // rgb = ambientColor, w = exposureScale
		Fvector4 vFogColor;      // rgb = fogColor, w = fogNear
		Fvector4 vFogParams;     // x = invFogRange, y = fogFar, z = maxRenderDistSq, w = useObjVel (0/1)
		Fvector4 vJitter;        // xy = ssfx_jitter.xy (clip offset), zw = 0
	};
	static_assert(sizeof(SShellsPassCB) == 320, "SShellsPassCB must match native_shells.hlsl");

	CNativeShellsDX12() = default;
	~CNativeShellsDX12() { Destroy(); }

	CNativeShellsDX12(const CNativeShellsDX12&) = delete;
	CNativeShellsDX12& operator=(const CNativeShellsDX12&) = delete;

	bool EnsureShaders();
	bool EnsureBuffers();
	ID3D12PipelineState* GetPso(DXGI_FORMAT colorFmt, DXGI_FORMAT heatFmt, DXGI_FORMAT mvFmt, DXGI_FORMAT dsvFmt);

	bool m_shadersAttempted = false;
	bool m_buffersReady     = false;
	bool m_meshUploaded     = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };

	u32 m_lastUploadedDwFrame = u32(-1);
	u32 m_lastUploadedCount   = 0u;

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsShells;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psShells;

	xrDX12::CDx12NativeBuffer m_meshVertsBuf;
	xrDX12::CDx12Buffer       m_meshIb;
	xrDX12::CDx12NativeBuffer m_instancesBuf;
};

#endif // USE_DX12
