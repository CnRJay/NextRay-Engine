#pragma once

#include "r5_native_common.h"

#include <algorithm>

struct SNativeClusterLightGPU
{
	Fvector4 posRange;
	Fvector4 colorType;
	Fvector4 dirCone;
	Fvector4 spotExtra;
};

// ============================================================================
// Native DX12 Compute Clustered Direct & Forward+ Particle Lighting (CNativeLighting)
//   - Clustered Light Grid (16x9x24) built on Post-GBuffer AsyncCompute
//   - Hybrid Clustered Deferred Direct Lighting CS for eligible unshadowed lights
//   - Forward+ Dynamic Lighting on World Smoke, Gunsmoke & Campfire Plumes
// ============================================================================
class CNativeLighting
{
public:
	static constexpr u32 CLUSTER_GRID_X = 16;
	static constexpr u32 CLUSTER_GRID_Y = 9;
	static constexpr u32 CLUSTER_GRID_Z = 24;
	static constexpr u32 CLUSTER_COUNT = CLUSTER_GRID_X * CLUSTER_GRID_Y * CLUSTER_GRID_Z;
	static constexpr u32 MAX_CLUSTER_LIGHTS = 256;
	static constexpr u32 MAX_LIGHTS_PER_CLUSTER = 64;

	static float ComputeClusterFar(float camFar)
	{
		return std::clamp(std::min(camFar, 400.0f), 200.0f, 400.0f);
	}

	CNativeLighting() = default;
	~CNativeLighting() { Destroy(); }

	void Destroy();
	void BeginFrame();

	// Uploads cluster light buffer & transitions cluster buffers to COMMON on directCmd
	// BEFORE BeginAsyncComputeFromDirect(). Returns clamped light count (>0 if ready, 0 if skipped).
	u32 PrepareAsyncLightClusters(
		ID3D12GraphicsCommandList* directCmd,
		const SNativeClusterLightGPU* lights,
		u32 lightCount,
		u32 deferredLightCount = 0);

	void BuildLightClusters(
		const SR5ViewContext& vc,
		const SNativeClusterLightGPU* lights,
		u32 lightCount,
		u32 width, u32 height,
		ID3D12GraphicsCommandList* overrideCmd = nullptr,
		u32 deferredLightCount = 0);

	void DispatchClusteredDeferredDirect(
		const SR5ViewContext& vc,
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* colRt,
		xrDX12::CDx12RenderTarget* mvRt,
		xrDX12::CDx12RenderTarget* accumRt,
		u32 width, u32 height);

	void ApplyForwardParticleLighting(
		const SR5ViewContext& vc,
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* preForwardRt,
		xrDX12::CDx12RenderTarget* postForwardRt,
		u32 width, u32 height);

	bool  HasClustersThisFrame() const { return m_clustersBuiltThisFrame && m_clusterLightCount > 0; }
	bool  IsClusterDeferredReady() const { return m_csClusterDeferred && m_csClusterDeferred->IsValid(); }
	u32   GetClusterLightCount() const { return m_clusterLightCount; }
	u32   GetDeferredLightCount() const { return m_deferredLightCount; }
	float GetClusterZFar() const { return m_zFar; }

	void GetTelemetry(bool& outReady, u32& outClusterLights, u32& outDeferredLights, u32& outDispatches, float& outZFar) const
	{
		outReady = IsClusterDeferredReady();
		outClusterLights = m_lastFrameClusterLights;
		outDeferredLights = m_lastFrameDeferredLights;
		outDispatches = m_clusteredDispatchesTotal;
		outZFar = m_zFar;
	}

	xrDX12::NativePass::SSrvBind GetClusterLightSrvBind()
	{
		return (m_clustersBuiltThisFrame && m_clusterLightsBuf.IsValid())
			? xrDX12::NativePass::SSrvBind::FromBuffer(m_clusterLightsBuf)
			: xrDX12::NativePass::SSrvBind::Null();
	}

	bool GetClusterBindings(
		xrDX12::NativePass::SSrvBind& outLights,
		xrDX12::NativePass::SSrvBind& outGrid,
		xrDX12::NativePass::SSrvBind& outIndices,
		Fvector4& outClusterParams,
		Fvector4& outClusterDepth) const;

	void TransitionClustersToSrv(ID3D12GraphicsCommandList* cmd);

private:
	struct SNativeLightingCB
	{
		Fmatrix  mView;
		Fmatrix  mInvView;
		Fmatrix  mProj;

		Fvector4 vScreenParams;
		Fvector4 vProjParams;
		Fvector4 vClusterParams;
		Fvector4 vClusterDepth;
	};

	struct SClusterDeferredCB
	{
		Fmatrix  mInvView;
		Fmatrix  mView;

		Fvector4 vCameraPos;
		Fvector4 vScreenRes;
		Fvector4 vProjParams;
		Fvector4 vClusterDims;
		Fvector4 vClusterDepth;
		Fvector4 vFlags;
		Fvector4 vAtmosParams;
	};

	bool  EnsureShaders();
	bool  EnsureClusterResources();
	void  DetectShaderEcosystem();
	float QueryActiveCameraFar() const;

	bool m_shadersAttempted = false;
	bool m_shadersReady = false;
	bool m_ecosystemDetected = false;
	bool m_hasAtmosPbr = false;
	bool m_hasLinearLights = false;
	bool m_clustersBuiltThisFrame = false;
	u32  m_clusterLightCount = 0;
	u32  m_deferredLightCount = 0;
	u32  m_lastFrameClusterLights = 0;
	u32  m_lastFrameDeferredLights = 0;
	u32  m_clusteredDispatchesTotal = 0;

	float m_zNear = 0.2f;
	float m_zFar = 350.0f;
	float m_logScale = 1.0f;
	float m_logBias = 0.0f;

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsFullscreen;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csLightCull;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csClusterDeferred;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psForwardLights;

	xrDX12::CDx12NativeBuffer m_clusterLightsBuf;
	xrDX12::CDx12NativeBuffer m_clusterGridBuf;
	xrDX12::CDx12NativeBuffer m_clusterIndicesBuf;
};
