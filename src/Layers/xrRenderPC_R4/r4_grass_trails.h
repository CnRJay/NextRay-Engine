#pragma once

#if defined(USE_DX11)

#include <d3d11_4.h>
#include "../../xrEngine/device.h"

// ============================================================================
// xrRenderPC_R4 — Toroidal GPU Trampled Vegetation Trails (CGrassTrails)
// ============================================================================
// Maintains two camera-centered toroidal RGBA8_UNORM trail maps:
//   - Near Ring: 256x256 @ 0.5m/texel (128m x 128m)
//   - Far Ring:  512x512 @ 2.0m/texel (1024m x 1024m)
// Encoding: .r = trample strength [0..1], .gb = lean XZ [-1..1]->[0..1],
//           .a = sub-byte carry accumulator for smooth ~60s spring-back.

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

	void Update(ID3D11DeviceContext* ctx, const Fvector& camPos, float dt,
	            const SGrassTrailStamp* stamps, u32 stampCount);
	void Clear();
	void Destroy();

	bool IsReady() const
	{
		return m_ready && m_nearValid && m_farValid &&
		       m_nearSrv[m_nearCurIdx] != nullptr &&
		       m_farSrv[m_farCurIdx] != nullptr &&
		       m_linearWrapSmp != nullptr;
	}

	ID3D11ShaderResourceView* GetNearSRV() const { return m_nearSrv[m_nearCurIdx]; }
	ID3D11ShaderResourceView* GetFarSRV() const { return m_farSrv[m_farCurIdx]; }
	ID3D11SamplerState* GetLinearWrapSampler() const { return m_linearWrapSmp; }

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
	void DispatchRing(ID3D11DeviceContext* ctx,
	                  ID3D11ShaderResourceView* prevSrv,
	                  ID3D11UnorderedAccessView* nextUav,
	                  const SGrassTrailCB& cbData);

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

	ID3D11ComputeShader*       m_csTrails = nullptr;
	ID3D11Buffer*              m_cb = nullptr;
	ID3D11Buffer*              m_stampsBuf = nullptr;
	ID3D11ShaderResourceView*  m_stampsSrv = nullptr;
	ID3D11SamplerState*        m_linearWrapSmp = nullptr;

	ID3D11Texture2D*           m_nearTex[2]{};
	ID3D11ShaderResourceView*  m_nearSrv[2]{};
	ID3D11UnorderedAccessView* m_nearUav[2]{};

	ID3D11Texture2D*           m_farTex[2]{};
	ID3D11ShaderResourceView*  m_farSrv[2]{};
	ID3D11UnorderedAccessView* m_farUav[2]{};
};

#endif // USE_DX11
