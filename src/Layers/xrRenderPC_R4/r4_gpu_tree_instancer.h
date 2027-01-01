#pragma once

#if defined(USE_DX11)

#include <d3d11_4.h>
#include "../xrRender/TreeInstancingShader.h"

// ============================================================================
// DX11 GPU-Driven Tree Instancer & Previous-Frame Hi-Z Occlusion Culler
// ============================================================================
// Uploads all visible tree instances for a static render pass in a single
// dynamic StructuredBuffer (t4) and optionally dispatches native_tree_cull.cs
// on main view to perform conservative previous-frame Hi-Z occlusion culling
// into DrawIndexedInstancedIndirect arguments.

class CGpuTreeInstancer
{
public:
	static CGpuTreeInstancer& Instance();

	void Destroy();

	bool PreparePass(
		const xrTreeInstancing::STreeInstanceGPU* instances,
		u32 instanceCount,
		const xrTreeInstancing::STreeBoundsGPU* bounds,
		const xrTreeInstancing::STreeBucketMetaGPU* buckets,
		u32 bucketCount,
		bool enableHiZ);

	void EndPass();

	bool IsReady() const { return m_ready && m_srcInstSrv != nullptr; }
	bool IsHiZIndirectActive() const { return m_ready && m_hizActive && m_culledSrv != nullptr && m_indirectArgsBuf != nullptr; }

	void BindInstanceSRV() const;
	void DrawBucket(u32 bucketIdx, u32 instanceCount, u32 baseVertex, u32 vertCount, u32 startIndex, u32 primCount) const;

private:
	CGpuTreeInstancer() = default;
	~CGpuTreeInstancer() { Destroy(); }

	struct STreeCullCB
	{
		Fmatrix  mPrevView;
		Fvector4 vHiZParams;
		Fvector4 vPrevProjScale;
		u32      vCounts[4];
	};

	bool EnsureSrcInstanceBuffer(u32 instanceCount);
	bool EnsureHiZShaders();
	bool EnsureHiZBuffers(u32 instanceCount, u32 bucketCount);

	bool m_shadersAttempted = false;
	bool m_shadersReady = false;
	bool m_ready = false;
	bool m_hizActive = false;

	u32 m_srcCap = 0;
	u32 m_hizInstCap = 0;
	u32 m_bucketCap = 0;

	ID3D11ComputeShader* m_csClearArgs = nullptr;
	ID3D11ComputeShader* m_csCullTrees = nullptr;
	ID3D11Buffer* m_cb = nullptr;

	// Dynamic per-pass uploaded tree instances (used directly when Hi-Z is inactive, or as CS input)
	ID3D11Buffer* m_srcInstBuf = nullptr;
	ID3D11ShaderResourceView* m_srcInstSrv = nullptr;

	// Dynamic per-pass bounding spheres & bucket metadata (only allocated when Hi-Z culling runs)
	ID3D11Buffer* m_srcBoundsBuf = nullptr;
	ID3D11ShaderResourceView* m_srcBoundsSrv = nullptr;

	ID3D11Buffer* m_bucketMetaBuf = nullptr;
	ID3D11ShaderResourceView* m_bucketMetaSrv = nullptr;

	// GPU-culled compacted instances & DrawIndexedInstancedIndirect args
	ID3D11Buffer* m_culledBuf = nullptr;
	ID3D11ShaderResourceView* m_culledSrv = nullptr;
	ID3D11UnorderedAccessView* m_culledUav = nullptr;

	ID3D11Buffer* m_indirectArgsBuf = nullptr;
	ID3D11UnorderedAccessView* m_indirectArgsUav = nullptr;
};

#endif // USE_DX11
