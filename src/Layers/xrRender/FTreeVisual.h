#pragma once

// refs
struct FSlideWindowItem;

#include "FBasicVisual.h"
#if defined(USE_DX11) || defined(USE_DX12)
#include "TreeInstancingShader.h"
#endif

class FTreeVisual : public dxRender_Visual, public IRender_Mesh
{
private:
	struct _5color
	{
		Fvector rgb; // - all static lighting
		float hemi; // - hemisphere
		float sun; // - sun
	};

protected:
	_5color c_scale;
	_5color c_bias;
	Fmatrix xform;
public:
	virtual void Render(float LOD); // LOD - Level Of Detail  [0.0f - min, 1.0f - max], Ignored
	virtual void Load(LPCSTR N, IReader* data, u32 dwFlags);
	virtual void Copy(dxRender_Visual* pFrom);
	virtual void Release();
	const Fmatrix& GetXform() const { return xform; }
	float GetScale() const { return _max(xform.i.magnitude(), _max(xform.j.magnitude(), xform.k.magnitude())); }
#if defined(USE_DX11) || defined(USE_DX12)
	static void BindSharedInstancedConstants();
	ICF void PackInstanceRecord(float sbcScale, xrTreeInstancing::STreeInstanceGPU& outInst, xrTreeInstancing::STreeBoundsGPU& outBounds) const
	{
		outInst.m0.set(xform._11, xform._21, xform._31, xform._41);
		outInst.m1.set(xform._12, xform._22, xform._32, xform._42);
		outInst.m2.set(xform._13, xform._23, xform._33, xform._43);
		outInst.lighting.set(sbcScale * c_scale.hemi, sbcScale * c_bias.hemi, sbcScale * c_scale.sun, sbcScale * c_bias.sun);
		outBounds.center = vis.sphere.P;
		outBounds.radius = vis.sphere.R;
	}
#endif

	FTreeVisual(void);
	virtual ~FTreeVisual(void);
};

class FTreeVisual_ST : public FTreeVisual
{
	typedef FTreeVisual inherited;
public:
	FTreeVisual_ST(void);
	virtual ~FTreeVisual_ST(void);

	virtual void Render(float LOD); // LOD - Level Of Detail  [0.0f - min, 1.0f - max], Ignored
	virtual void Load(LPCSTR N, IReader* data, u32 dwFlags);
	virtual void Copy(dxRender_Visual* pFrom);
	virtual void Release();
private:
	FTreeVisual_ST(const FTreeVisual_ST& other);
	void operator=(const FTreeVisual_ST& other);
};

class FTreeVisual_PM : public FTreeVisual
{
	typedef FTreeVisual inherited;
private:
	FSlideWindowItem* pSWI;
	u32 last_lod;
public:
	FTreeVisual_PM(void);
	virtual ~FTreeVisual_PM(void);
	const FSlideWindowItem* GetSWI() const { return pSWI; }
#if defined(USE_DX11) || defined(USE_DX12)
	void ResolveLODGeometry(float LOD, u32& outVertCount, u32& outIndexStart, u32& outPrimCount);
#endif

	virtual void Render(float LOD); // LOD - Level Of Detail  [0.0f - min, 1.0f - max], Ignored
	virtual void Load(LPCSTR N, IReader* data, u32 dwFlags);
	virtual void Copy(dxRender_Visual* pFrom);
	virtual void Release();
private:
	FTreeVisual_PM(const FTreeVisual_PM& other);
	void operator=(const FTreeVisual_PM& other);
};

const int FTreeVisual_tile = 16;
const int FTreeVisual_quant = 32768 / FTreeVisual_tile;
