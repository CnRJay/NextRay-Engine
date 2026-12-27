#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRenderDX12/dx12_buffer.h"
#include "../../xrEngine/device.h"

#include <atomic>
#include <memory>

// ============================================================================
// xrRenderPC_R5 — Native DX12 Manifold-Validated Planar Mesh Fracture Renderer
// ============================================================================
// Renders up to 64 active fractured mesh shards (SFractureShardGPU + versioned
// SFractureVertexGPU buffer) via SM 6.6 Bindless RootSig B vertex-pulling on
// BOTH Main and True PIP SVP viewports:
//   - Zero GPU allocation / 0.00 ms cost when fracture_shard_count == 0
//   - RT0 (rt_Generic_0): PBR-lit shard albedo + fresh interior cut-cap grain + fog
//   - RT1 (rt_Heat):      0.0 (cold opaque debris occludes thermal targets cleanly)
//   - RT2 (rt_ssfx_motion_vectors): exact rigid-body UV-space motion vectors
//   - Depth:              LESSEQUAL test + depth write enabled (opaque geometry)

class CNativeFractureDX12
{
public:
	static constexpr u32 kMaxShards   = CRenderDevice::SRenderEnvSnapshot::kMaxFractureShards;
	static constexpr u32 kMaxVertices = CRenderDevice::SRenderEnvSnapshot::kMaxFractureVertices;

	static CNativeFractureDX12& Instance();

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

	CNativeFractureDX12() = default;
	~CNativeFractureDX12() { Destroy(); }

	CNativeFractureDX12(const CNativeFractureDX12&) = delete;
	CNativeFractureDX12& operator=(const CNativeFractureDX12&) = delete;

	bool EnsureShaders();
	bool EnsureBuffers(u32 requiredVerts);
	ID3D12PipelineState* GetPso(DXGI_FORMAT colorFmt, DXGI_FORMAT heatFmt, DXGI_FORMAT mvFmt, DXGI_FORMAT dsvFmt);

	bool m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };

	u32 m_vertsCapacity             = 0u;
	u64 m_lastUploadedMeshVer       = u64(-1);
	u32 m_lastUploadedVertCount     = 0u;
	u32 m_lastUploadedDwFrame       = u32(-1);
	u32 m_lastUploadedShardCount    = 0u;
	u64 m_lastUploadedShardsMeshVer = u64(-1);

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsFracture;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psFracture;

	xrDX12::CDx12NativeBuffer m_vertsBuf;
	xrDX12::CDx12NativeBuffer m_shardsBuf;
};

#endif // USE_DX12
