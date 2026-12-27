#pragma once

#if defined(USE_DX11)

#include <d3d11_4.h>
#include "../../xrEngine/device.h"

// ============================================================================
// xrRenderPC_R4 — Native DX11 Manifold-Validated Planar Mesh Fracture Renderer
// ============================================================================
// 1:1 DX11 parity with CNativeFractureDX12:
//   - Zero GPU allocation / 0.00 ms cost when fracture_shard_count == 0
//   - Compiles shared native_fracture.hlsl (vs_5_0 / ps_5_0)
//   - Uploads versioned shard vertex buffer ONLY when shards spawn/evict
//   - Uploads per-frame 3x4 transforms once per dwFrame (shared across Main + SVP)
//   - Renders opaque fractured debris into rt_Generic_0 + rt_Heat + rt_ssfx_motion_vectors

class CNativeFractureDX11
{
public:
	static constexpr u32 kMaxShards   = CRenderDevice::SRenderEnvSnapshot::kMaxFractureShards;
	static constexpr u32 kMaxVertices = CRenderDevice::SRenderEnvSnapshot::kMaxFractureVertices;

	static CNativeFractureDX11& Instance();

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
	struct alignas(16) SFracturePassCB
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
	static_assert(sizeof(SFracturePassCB) == 320, "SFracturePassCB must match native_fracture.hlsl");

	CNativeFractureDX11() = default;
	~CNativeFractureDX11() { Destroy(); }

	CNativeFractureDX11(const CNativeFractureDX11&) = delete;
	CNativeFractureDX11& operator=(const CNativeFractureDX11&) = delete;

	bool EnsureResources();
	bool EnsureVertexBufferCapacity(u32 requiredVerts);

	bool m_attempted = false;
	bool m_ready     = false;

	u32 m_vertsCapacity             = 0u;
	u64 m_lastUploadedMeshVer       = u64(-1);
	u32 m_lastUploadedVertCount     = 0u;
	u32 m_lastUploadedDwFrame       = u32(-1);
	u32 m_lastUploadedShardCount    = 0u;
	u64 m_lastUploadedShardsMeshVer = u64(-1);

	ID3D11VertexShader*       m_vsFracture  = nullptr;
	ID3D11PixelShader*        m_psFracture  = nullptr;
	ID3D11Buffer*             m_cb          = nullptr;
	ID3D11Buffer*             m_vertsBuf    = nullptr;
	ID3D11ShaderResourceView* m_vertsSrv    = nullptr;
	ID3D11Buffer*             m_shardsBuf   = nullptr;
	ID3D11ShaderResourceView* m_shardsSrv   = nullptr;
	ID3D11RasterizerState*    m_rsBackCull  = nullptr;
	ID3D11DepthStencilState*  m_dsOpaque    = nullptr;
	ID3D11BlendState*         m_blendOpaque = nullptr;
};

#endif // USE_DX11
