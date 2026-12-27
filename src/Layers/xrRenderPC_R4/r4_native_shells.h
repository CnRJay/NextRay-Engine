#pragma once

#if defined(USE_DX11)

#include <d3d11_4.h>
#include "../../xrEngine/device.h"

// ============================================================================
// xrRenderPC_R4 — Native DX11 GPU-Instanced Physical Shell Casings (R5 Parity)
// ============================================================================
// 1:1 DX11 parity with CNativeShellsDX12:
//   - Compiles shared native_shells.hlsl (vs_5_0 / ps_5_0)
//   - Uploads Device.m_rt_env.physical_shells into a dynamic structured buffer
//   - Renders opaque instanced casings on BOTH Main and True PIP SVP viewports
//     into rt_Generic_0 (RT0) + rt_Heat (RT1) with scene depth test & write

class CNativeShellsDX11
{
public:
	static constexpr u32 kMaxShells = CRenderDevice::SRenderEnvSnapshot::kMaxPhysicalShells;

	static CNativeShellsDX11& Instance();

	bool Render(
		ID3D11RenderTargetView* colorRtv,
		ID3D11RenderTargetView* heatRtv,
		ID3D11RenderTargetView* mvRtv,
		ID3D11DepthStencilView* depthDsv,
		u32 width,
		u32 height,
		bool isSVP,
		const Fmatrix& viewMat,
		const Fmatrix& viewProjMat,
		const Fmatrix& prevViewProjMat,
		const Fvector& camPos,
		bool sunEnabled);

	void OnLevelUnload();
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

	CNativeShellsDX11() = default;
	~CNativeShellsDX11() { Destroy(); }

	CNativeShellsDX11(const CNativeShellsDX11&) = delete;
	CNativeShellsDX11& operator=(const CNativeShellsDX11&) = delete;

	bool EnsureResources();

	bool m_attempted = false;
	bool m_ready     = false;
	u32  m_lastUploadedDwFrame = u32(-1);
	u32  m_lastUploadedCount   = 0u;

	ID3D11VertexShader*       m_vsShells     = nullptr;
	ID3D11PixelShader*        m_psShells     = nullptr;
	ID3D11Buffer*             m_cb           = nullptr;
	ID3D11Buffer*             m_meshVertsBuf = nullptr;
	ID3D11ShaderResourceView* m_meshVertsSrv = nullptr;
	ID3D11Buffer*             m_meshIb       = nullptr;
	ID3D11Buffer*             m_instancesBuf = nullptr;
	ID3D11ShaderResourceView* m_instancesSrv = nullptr;
	ID3D11RasterizerState*    m_rsNoCull     = nullptr;
	ID3D11DepthStencilState*  m_dsOpaque     = nullptr;
	ID3D11BlendState*         m_blendOpaque  = nullptr;
};

#endif // USE_DX11
