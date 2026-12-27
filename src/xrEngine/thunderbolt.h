// Rain.h: interface for the CRain class.
//
//////////////////////////////////////////////////////////////////////

#ifndef ThunderboltH
#define ThunderboltH
#pragma once

//refs
class ENGINE_API IRender_DetailModel;
class ENGINE_API CLAItem;

#include "../Include/xrRender/FactoryPtr.h"
#include "../Include/xrRender/LensFlareRender.h"
#include "../Include/xrRender/ThunderboltDescRender.h"
#include "../Include/xrRender/ThunderboltRender.h"

#ifdef INGAME_EDITOR
# define INGAME_EDITOR_VIRTUAL virtual
#else // #ifdef INGAME_EDITOR
# define INGAME_EDITOR_VIRTUAL
#endif // #ifdef INGAME_EDITOR

class CEnvironment;

#ifndef SLIGHTNINGFLASHSTATE_DEFINED
#define SLIGHTNINGFLASHSTATE_DEFINED
struct SLightningFlashState
{
	bool    active = false;
	Fvector boltTop = { 0.f, 0.f, 0.f };
	Fvector boltCenter = { 0.f, 0.f, 0.f };
	Fvector dirToBolt = { 0.f, 1.f, 0.f }; // World-space unit vector from camera toward bolt (y > 0)
	Fvector flashColor = { 0.f, 0.f, 0.f };
	float   leader = 0.f;
	float   returnStroke = 0.f;
	float   bolt = 0.f;
	float   afterglow = 0.f;
};
#endif

struct SThunderboltDesc
{
	// geom
	//IRender_DetailModel* l_model;
	FactoryPtr<IThunderboltDescRender> m_pRender;
	// sound
	ref_sound snd;

	// gradient
	struct SFlare
	{
		float fOpacity;
		Fvector2 fRadius;
		shared_str texture;
		shared_str shader;
		//ref_shader hShader;
		FactoryPtr<IFlareRender> m_pFlare;

		SFlare()
		{
			fOpacity = 0;
			fRadius.set(0.f, 0.f);
		}
	};

	SFlare* m_GradientTop;
	SFlare* m_GradientCenter;
	shared_str name;
	CLAItem* color_anim;
public:
	SThunderboltDesc();
	INGAME_EDITOR_VIRTUAL ~SThunderboltDesc();
	void load(CInifile& pIni, shared_str const& sect);
	INGAME_EDITOR_VIRTUAL void create_top_gradient(CInifile& pIni, shared_str const& sect);
	INGAME_EDITOR_VIRTUAL void create_center_gradient(CInifile& pIni, shared_str const& sect);
};

#undef INGAME_EDITOR_VIRTUAL

struct SThunderboltCollection
{
	DEFINE_VECTOR(SThunderboltDesc*, DescVec, DescIt);
	DescVec palette;
	shared_str section;
public:
	SThunderboltCollection();
	~SThunderboltCollection();
	void load(CInifile* pIni, CInifile* thunderbolts, LPCSTR sect);

	SThunderboltDesc* GetRandomDesc()
	{
		VERIFY(palette.size() > 0);
		return palette[Random.randI(palette.size())];
	}
};

#define THUNDERBOLT_CACHE_SIZE 8

//
class ENGINE_API CEffect_Thunderbolt
{
	friend class dxThunderboltRender;
protected:
	DEFINE_VECTOR(SThunderboltCollection*, CollectionVec, CollectionVecIt);
	CollectionVec collection;
	SThunderboltDesc* current;
private:
	Fmatrix current_xform;
	Fvector3 current_direction;
	mutable xrCriticalSection m_render_cs;

	FactoryPtr<IThunderboltRender> m_pRender;

	//ref_geom hGeom_model;
	// states
	enum EState
	{
		stIdle,
		stWorking
	};

	EState state;

	//ref_geom hGeom_gradient;

	Fvector lightning_center;
	float lightning_size;
	float lightning_phase;

	float life_time;
	float current_time;
	float next_lightning_time;
	BOOL bEnabled;

	// params
	// Fvector2 p_var_alt;
	// float p_var_long;
	// float p_min_dist;
	// float p_tilt;
	// float p_second_prop;
	// float p_sky_color;
	// float p_sun_color;
	// float p_fog_color;
private:
	BOOL RayPick(const Fvector& s, const Fvector& d, float& range);
	void Bolt(shared_str id, float period, float life_time);
public:
	CEffect_Thunderbolt();
	~CEffect_Thunderbolt();

	void OnFrame(shared_str id, float period, float duration);
	void Render();

	void GetFlashState(SLightningFlashState& out) const;
	void ResetFlash();

	bool IsFlashApplied() const { return flash_applied; }
	const Fvector3& GetBaseSunDir() const { return base_sun_dir; }
	const Fvector3& GetBaseSunColor() const { return base_sun_color; }
	const Fvector3& GetBaseSkyColor() const { return base_sky_color; }
	const Fvector3& GetBaseFogColor() const { return base_fog_color; }

	shared_str AppendDef(CEnvironment& environment, CInifile* pIni, CInifile* thunderbolts, LPCSTR sect);

private:
	// undo flash while paused, kept last to preserve offsets
	Fvector3 base_sky_color;
	Fvector3 base_sun_color;
	Fvector3 base_fog_color;
	Fvector3 base_sun_dir;
	Fvector3 flash_sky_color;
	Fvector3 flash_sun_color;
	Fvector3 flash_fog_color;
	Fvector3 flash_sun_dir;
	bool flash_applied;

	// AllWeatherJS multi-restrike lightning envelope state (guarded by m_render_cs)
	SLightningFlashState m_flash_state;
	Fvector3 m_flash_base_color;
	float m_flash_age;
	float m_stroke_strength;
	bool m_restrike_late;
};

#endif //ThunderboltH
