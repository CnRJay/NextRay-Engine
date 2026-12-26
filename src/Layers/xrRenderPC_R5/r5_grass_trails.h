#pragma once

#if defined(USE_DX12)

#include "../xrRenderDX12/dx12_native_rhi.h"
#include "../../xrEngine/device.h"
#include <memory>

// ============================================================================
// xrRenderPC_R5 — DX12 Toroidal GPU Trampled Vegetation Trails (CGrassTrails)
// ============================================================================
// 1:1 DX12 parity with R4 CGrassTrails:
//   - Near Ring: 256x256 @ 0.5m/texel (128m x 128m)
//   - Far Ring:  512x512 @ 2.0m/texel (1024m x 1024m)
//   - Runs shared native_grass_trails.cs (DXC SM 6.6 Bindless RootSig B / SM 5.0 fallback)

class CGrassTrails
{
public:
	static constexpr u32   NEAR_RES           = 256;
	static constexpr float NEAR_CELL_SIZE     = 0.5f;
	static constexpr float NEAR_INV_CELL_SIZE = 2.0f;

	static constexpr u32   FAR_RES            = 512;
	static constexpr float FAR_CELL_SIZE      = 2.0f;
	static constexpr float FAR_INV_CELL_SIZE  = 0.5f;

	static constexpr u32   MAX_STAMPS         = 128;
	static constexpr float INV_RECOVERY_SEC   = 1.0f / 60.0f;

	static CGrassTrails& Instance();

	void Update(const Fvector& camPos, float dt,
	            const SGrassTrailStamp* stamps, u32 stampCount);
	void Clear();
	void Destroy();

	bool IsReady() const
	{
		return m_ready && m_nearValid && m_farValid &&
		       m_nearTex[m_nearCurIdx].IsValid() &&
		       m_farTex[m_farCurIdx].IsValid();
	}

	xrDX12::SDescriptorIndex GetNearSRV() const { return m_nearTex[m_nearCurIdx].GetSrv(); }
	xrDX12::SDescriptorIndex GetFarSRV() const { return m_farTex[m_farCurIdx].GetSrv(); }

	Fvector4 GetNearParams() const
	{
		Fvector4 v;
		v.set(float(m_nearCenterX) * NEAR_CELL_SIZE,
		      float(m_nearCenterZ) * NEAR_CELL_SIZE,
		      NEAR_INV_CELL_SIZE,
		      float(NEAR_RES));
		return v;
	}

	Fvector4 GetFarParams(bool enabled) const
	{
		Fvector4 v;
		v.set(float(m_farCenterX) * FAR_CELL_SIZE,
		      float(m_farCenterZ) * FAR_CELL_SIZE,
		      FAR_INV_CELL_SIZE,
		      enabled ? float(FAR_RES) : 0.0f);
		return v;
	}

private:
	struct SGrassTrailCB
	{
		int   curCenterX;
		int   curCenterZ;
		int   prevCenterX;
		int   prevCenterZ;
		float cellSize;
		float dt;
		float invRecoverySec;
		float pad0;
		u32   ringSize;
		u32   stampCount;
		u32   fullClear;
		u32   pad1;
	};
	static_assert(sizeof(SGrassTrailCB) == 48, "SGrassTrailCB must match HLSL cbuffer GrassTrailCB");

	CGrassTrails() = default;
	~CGrassTrails() { Destroy(); }

	bool EnsureResources();

	bool m_attempted = false;
	bool m_ready = false;

	u32  m_nearCurIdx = 0;
	u32  m_farCurIdx = 0;
	int  m_nearCenterX = 0;
	int  m_nearCenterZ = 0;
	int  m_farCenterX = 0;
	int  m_farCenterZ = 0;
	bool m_nearValid = false;
	bool m_farValid = false;

	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csTrails;
	xrDX12::CDx12NativeBuffer                  m_stampsBuf;
	xrDX12::CDx12NativeTexture2D               m_nearTex[2];
	xrDX12::CDx12NativeTexture2D               m_farTex[2];
};

#endif // USE_DX12
