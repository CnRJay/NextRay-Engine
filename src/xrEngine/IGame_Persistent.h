#ifndef IGame_PersistentH
#define IGame_PersistentH
#pragma once

#include "..\xrServerEntities\gametype_chooser.h"
#ifndef _EDITOR
#include "Environment.h"
#include "IGame_ObjectPool.h"
#endif

#include "ShadersExternalData.h" //--#SM+#--

class IRenderVisual;
class IMainMenu;
class ScriptWallmarksManager;
class ENGINE_API CPS_Instance;
class script_attachment;
class ScriptLight;
class ScriptGlow;

#ifndef SGRASSTRAILSTAMP_DEFINED
#define SGRASSTRAILSTAMP_DEFINED
struct SGrassTrailStamp
{
	float x0, z0;
	float x1, z1;
	float radius;
	float strength;
	float vx, vz;
};
static_assert(sizeof(SGrassTrailStamp) == 32, "SGrassTrailStamp must be 32 bytes");
#endif

#ifndef SSHELLINSTANCEGPU_DEFINED
#define SSHELLINSTANCEGPU_DEFINED
struct SShellInstanceGPU
{
	Fvector     pos;
	float       heat;
	Fquaternion quat;
	Fvector     scale;
	u32         typeAndFlags;
	Fvector     prevPos;
	float       _pad0;
};
static_assert(sizeof(SShellInstanceGPU) == 64, "SShellInstanceGPU must be 64 bytes");
#endif

#ifndef SGRAVANOMALYDATA_DEFINED
#define SGRAVANOMALYDATA_DEFINED
struct SGravAnomalyData
{
	Fvector pos;
	float   radius;
	float   strength;
	float   pulsePhase;
	u32     kind;      // 0 = Springboard (MosquitoBald), 1 = Vortex (GraviZone), 2 = Whirligig (Mincer)
	u32     zoneState; // CCustomZone::EZoneState
};
static_assert(sizeof(SGravAnomalyData) == 32, "SGravAnomalyData must be 32 bytes");
#endif

//-----------------------------------------------------------------------------------------------------------
class ENGINE_API IGame_Persistent :
#ifndef _EDITOR
	public DLL_Pure,
#endif
	public pureAppStart,
	public pureAppEnd,
	public pureAppActivate,
	public pureAppDeactivate,
	public pureFrame
{
public:
	union params
	{
		struct
		{
			string256 m_game_or_spawn;
			string256 m_game_type;
			string256 m_alife;
			string256 m_new_or_load;
			EGameIDs m_e_game_type;
		};

		string256 m_params[4];
		params() { reset(); }

		void reset()
		{
			for (int i = 0; i < 4; ++i)
				xr_strcpy(m_params[i], "");
		}

		void parse_cmd_line(LPCSTR cmd_line)
		{
			reset();
			int n = _min(4, _GetItemCount(cmd_line, '/'));
			for (int i = 0; i < n; ++i)
			{
				_GetItem(cmd_line, i, m_params[i], '/');
				strlwr(m_params[i]);
			}
		}
	};

	params m_game_params;
public:
	xr_vector<intrusive_ptr<CPS_Instance>> ps_active;
	xr_vector<intrusive_ptr<CPS_Instance>> ps_active_deffer;
	xr_vector<intrusive_ptr<CPS_Instance>> ps_needtoplay;
public:
	enum GrassBenders_Anim
	{
		BENDER_ANIM_EXPLOSION = 0,
		BENDER_ANIM_DEFAULT = 1,
		BENDER_ANIM_WAVY = 2,
		BENDER_ANIM_SUCK = 3,
		BENDER_ANIM_BLOW = 4,
		BENDER_ANIM_PULSE = 5,
	}; 

	void GrassBendersUpdateAnimations();
	void GrassBendersAddExplosion(u32 id, Fvector position, Fvector3 dir, float fade, float speed, float intensity, float radius);
	void GrassBendersAddShot(u32 id, Fvector position, Fvector3 dir, float fade, float speed, float intensity, float radius);
	void GrassBendersRemoveById(u32 id);
	void GrassBendersRemoveByIndex(u8& idx);
	void GrassBendersUpdate(u32 id, u8& data_idx, u32& data_frame, Fvector& position, float radius, float str, bool CheckDistance );
	void GrassBendersReset(u8 idx);
	void GrassBendersSet(u8 idx, u32 id, Fvector position, Fvector3 dir, float fade, float speed, float str, float radius, GrassBenders_Anim anim, bool resetTime);
	float GrassBenderToValue(float& current, float go_to, float intensity, bool use_easing);

	CPerlinNoise1D* PerlinNoise1D;

	struct grass_data
	{
		u8 index;
		s8 anim[16];
		u32 id[16];
		Fvector pos[16];
		Fvector3 dir[16];
		float radius[16];
		float radius_curr[16];
		float str[16];
		float str_target[16];
		float time[16];
		float fade[16];
		float speed[16];
		Fvector4 prev_pos[16];
		Fvector4 prev_dir[16];
	} grass_shader_data;

	static constexpr u32 kMaxGrassTrailStamps = 128;
	void PushGrassTrailStamp(const Fvector& prev_pos, const Fvector& cur_pos, float radius, float strength);
	u32  ConsumeGrassTrailStamps(SGrassTrailStamp* out_dst, u32 max_count);
	void ClearGrassTrailStamps();

	static constexpr u32 kMaxPhysicalShells = 768;
	void PublishPhysicalShells(const SShellInstanceGPU* src, u32 count);
	u32  CopyPhysicalShells(SShellInstanceGPU* out_dst, u32 max_count);
	void ClearPhysicalShells();

	static constexpr u32 kMaxGravAnomalies = 32;
	void PublishGravAnomalies(const SGravAnomalyData* src, u32 count);
	u32  CopyGravAnomalies(SGravAnomalyData* out_dst, u32 max_count);
	void ClearGravAnomalies();

private:
	xrCriticalSection m_grass_trails_cs;
	SGrassTrailStamp  m_grass_trail_stamps[kMaxGrassTrailStamps];
	u32               m_grass_trail_count = 0;

	xrCriticalSection m_physical_shells_cs;
	SShellInstanceGPU m_physical_shells[kMaxPhysicalShells];
	u32               m_physical_shell_count = 0;

	xrCriticalSection m_grav_anomalies_cs;
	SGravAnomalyData  m_grav_anomalies[kMaxGravAnomalies];
	u32               m_grav_anomaly_count = 0;

public:
	void destroy_particles(bool all_particles);

public:
	virtual void PreStart(LPCSTR op);
	virtual void Start(LPCSTR op);
	virtual void Disconnect();
#ifndef _EDITOR
	IGame_ObjectPool ObjectPool;
	CEnvironment* pEnvironment;
	CEnvironment& Environment() { return *pEnvironment; };
	void Prefetch();
#endif
	IMainMenu* m_pMainMenu;
	ScriptWallmarksManager* m_pWallmarksManager;
	IC ScriptWallmarksManager& GetWallmarksManager() const { return *m_pWallmarksManager; }
	ShadersExternalData* m_pGShaderConstants; //--#SM+#--
	xr_vector<script_attachment*> AttachmentUIsToRender;
	xr_vector<ScriptLight*> ScriptLights;
	xr_vector<ScriptGlow*> ScriptGlows;

	void UpdateParticles();

	virtual bool OnRenderPPUI_query() { return FALSE; }; // should return true if we want to have second function called
	virtual void OnRenderPPUI_main()
	{
	};

	virtual void OnRenderPPUI_PP()
	{
	};

	virtual void OnAppStart();
	virtual void OnAppEnd();
	virtual void OnAppActivate();
	virtual void OnAppDeactivate();
	virtual void _BCL OnFrame();
	virtual void ImGui_OnRender(LPCSTR name) {};
	virtual void ImGui_OnShow(bool show) {};
	virtual bool OnModelLoadFatal(LPCSTR message) { return false; };

	// вызывается только когда изменяется тип игры
	virtual void OnGameStart();
	virtual void OnGameEnd();

	virtual void UpdateGameType()
	{
	};
	virtual void GetCurrentDof(Fvector3& dof) { dof.set(-1.4f, 0.0f, 250.f); };

	virtual void SetBaseDof(const Fvector3& dof)
	{
	};

	virtual void OnSectorChanged(int sector)
	{
	};
	virtual void OnAssetsChanged();

	virtual void RegisterModel(IRenderVisual* V)
#ifndef _EDITOR
	= 0;
#else
    {}
#endif
	virtual float MtlTransparent(u32 mtl_idx)
#ifndef _EDITOR
	= 0;
#else
    {return 1.f; }
#endif

	struct act_dat
	{
		float health;
		float stamina;
		float bleeding;
		BOOL helmet;
	} actor_data;

	IGame_Persistent();
	virtual ~IGame_Persistent();

	ICF u32 GameType() { return m_game_params.m_e_game_type; };
	virtual void Statistics(CGameFont* F)
#ifndef _EDITOR
	= 0;
#else
    {}
#endif
	virtual void LoadTitle(bool change_tip = false, shared_str map_name = "")
	{
	}

	virtual bool CanBePaused() { return true; }

	// thunderbolt clap volume gate, overridden by the game layer to ask Lua. Returns 1.0 for vanilla.
	// Appended at the end of the virtual block so it adds no vtable slot ahead of the existing ones.
	virtual float OnThunderboltSound(LPCSTR file, float distance) { return 1.0f; }
	// looped rain ambient volume gate, overridden by the game layer to ask Lua. Returns 1.0 for vanilla.
	virtual float OnRainSound(LPCSTR file) { return 1.0f; }

	struct pda_data
	{
		float pda_display_factor;
		float pda_psy_influence;
		float pda_displaybrightness;
	} pda_shader_data;

	struct nv_data
	{
		float lum_factor;
	} nv_shader_data;

private:
	CInifile* m_textures_prefetch_config;
};

class IMainMenu
{
public:
	virtual ~IMainMenu()
	{
	};
	virtual void Activate(bool bActive) = 0;
	virtual bool IsActive() = 0;
	virtual bool CanSkipSceneRendering() = 0;
	virtual void DestroyInternal(bool bForce) = 0;
};

extern ENGINE_API bool g_dedicated_server;
extern ENGINE_API IGame_Persistent* g_pGamePersistent;
#endif //IGame_PersistentH
