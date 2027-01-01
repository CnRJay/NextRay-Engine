#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../xrRender/TreeInstancingShader.h"
#include <memory>

// ============================================================================
// xrRenderPC_R5 — DX12 GPU-Driven Tree Instancer & Hi-Z Occlusion Culler
// ============================================================================
// 1:1 DX12 parity with R4 CGpuTreeInstancer:
//   - Single per-pass upload of 64-byte STreeInstanceGPU records to StructuredBuffer (t4)
//   - Optional compute previous-frame Hi-Z occlusion culling (native_tree_cull.cs)
//   - Compacts surviving instances & emits D3D12 ExecuteIndirect args per bucket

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

	bool IsReady() const { return m_ready && m_srcInstBuf.IsValid(); }
	bool IsHiZIndirectActive() const { return m_ready && m_hizActive && m_culledBuf.IsValid() && m_indirectArgsBuf.IsValid(); }

	void BindInstanceSRV() const;
	void DrawBucket(u32 bucketIdx, u32 instanceCount, u32 baseVertex, u32 vertCount, u32 startIndex, u32 primCount) const;

private:
	CGpuTreeInstancer() = default;
	~CGpuTreeInstancer() { Destroy(); }

	struct alignas(16) STreeCullCB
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

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csClearArgs;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csCullTrees;

	xrDX12::CDx12NativeBuffer m_srcInstBuf;
	xrDX12::CDx12NativeBuffer m_srcBoundsBuf;
	xrDX12::CDx12NativeBuffer m_bucketMetaBuf;
	xrDX12::CDx12NativeBuffer m_culledBuf;
	xrDX12::CDx12NativeBuffer m_indirectArgsBuf;
};

#endif // USE_DX12
