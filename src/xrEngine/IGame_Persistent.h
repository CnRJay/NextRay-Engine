#ifndef IGame_PersistentH
#define IGame_PersistentH
#pragma once

#include "..\xrServerEntities\gametype_chooser.h"
#include <atomic>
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

#ifndef SVOLEXPLOSIONDATA_DEFINED
#define SVOLEXPLOSIONDATA_DEFINED
struct SVolExplosionData
{
	Fvector pos;
	float   blastRadius;
	Fvector normal;
	float   ageSec;
	float   durationSec;
	float   intensity;
	u32     flags;     // bit 0: allowAirburst, bit 1: isIncendiary
	u32     seed;
};
static_assert(sizeof(SVolExplosionData) == 48, "SVolExplosionData must be 48 bytes");
#endif

#ifndef SVOLFIREEMITTERDATA_DEFINED
#define SVOLFIREEMITTERDATA_DEFINED
struct SVolFireEmitterData
{
	Fvector pos;       // physical flame base in logs / ground (below m_fIdleLightHeight)
	float   radius;
	float   height;
	float   intensity;
	u32     kind;      // 0 = Campfire, 1 = Burner idle/awaking, 2 = Burner blowout
	u32     seed;
};
static_assert(sizeof(SVolFireEmitterData) == 32, "SVolFireEmitterData must be 32 bytes");
#endif

#ifndef SVOLBRUSHFIREPATCHDATA_DEFINED
#define SVOLBRUSHFIREPATCHDATA_DEFINED
struct SVolBrushFirePatchData
{
	Fvector pos;
	float   radius;
	Fvector normal;
	float   ageSec;
	float   fuel;        // [0..1] remaining burn energy
	float   rainQuench;  // [0..1] active rain quench intensity (strictly 0 when !skyOpen)
	u32     flags;       // bit 0: skyOpen (1 = exposed to sky, 0 = sheltered/indoor)
	u32     seed;        // unique deterministic patch ID
};
static_assert(sizeof(SVolBrushFirePatchData) == 48, "SVolBrushFirePatchData must be 48 bytes");
#endif

#ifndef SFRACTURESHARDGPU_DEFINED
#define SFRACTURESHARDGPU_DEFINED
struct SFractureVertexGPU
{
	Fvector pos;       // shard-local position (centered at shard centroid)
	u32     shardIdx;  // shard slot index [0..kMaxFractureShards-1]
	Fvector normal;    // shard-local outward normal
	u32     packedCol; // R8G8B8 albedo tint; A8 bit 7 (0x80) = interior cut face, bits 0..6 = roughness [0..127]
};
static_assert(sizeof(SFractureVertexGPU) == 32, "SFractureVertexGPU must be 32 bytes");

struct SFractureShardGPU
{
	Fvector4 row0;     // current world 3x4 row 0: (m11, m21, m31, tx)
	Fvector4 row1;     // current world 3x4 row 1: (m12, m22, m32, ty)
	Fvector4 row2;     // current world 3x4 row 2: (m13, m23, m33, tz)
	Fvector4 prevRow0; // previous frame world 3x4 row 0
	Fvector4 prevRow1; // previous frame world 3x4 row 1
	Fvector4 prevRow2; // previous frame world 3x4 row 2
	Fvector4 params;   // x = fadeScale [0..1], y = metallic [0..1], z = roughness [0..1], w = activeFlag (1/0)
};
static_assert(sizeof(SFractureShardGPU) == 112, "SFractureShardGPU must be 112 bytes");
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

	static constexpr u32 kMaxFractureShards   = 64;
	static constexpr u32 kMaxFractureVertices = 32768;
	void PublishFractureMeshAndShards(
		const SFractureVertexGPU* verts, u32 vert_count,
		const SFractureShardGPU* shards, u32 shard_count);
	void PublishFractureShardsOnly(const SFractureShardGPU* shards, u32 shard_count);
	u32  CopyFractureSnapshot(
		SFractureShardGPU* out_shards, u32 max_shards,
		xr_vector<SFractureVertexGPU>& io_verts, u64& io_mesh_version);
	void ClearFractureShards();

	static constexpr u32 kMaxGravAnomalies = 32;
	void PublishGravAnomalies(const SGravAnomalyData* src, u32 count);
	u32  CopyGravAnomalies(SGravAnomalyData* out_dst, u32 max_count);
	void ClearGravAnomalies();

	// Wave 5.3e (Part D.4): Volumetric Explosions, OpenEmber Fire Plumes & Rain-Quenched Brush Fire
	static constexpr u32 kMaxVolExplosions    = 16;
	static constexpr u32 kMaxVolFireEmitters  = 32;
	static constexpr u32 kMaxVolBrushFires    = 32;

	void PushVolExplosion(const Fvector& pos, const Fvector& normal, float blastRadius,
		float durationSec, float intensity, u32 flags, u32 seed);
	u32  CopyVolExplosions(SVolExplosionData* out_dst, u32 max_count);

	void PublishVolFireEmitters(const SVolFireEmitterData* src, u32 count);
	u32  CopyVolFireEmitters(SVolFireEmitterData* out_dst, u32 max_count);

	void PushVolBrushFire(const Fvector& pos, const Fvector& normal, float radius,
		float lifetimeSec, bool skyOpen, u32 seed);
	u32  CopyVolBrushFires(SVolBrushFirePatchData* out_dst, u32 max_count);

	void TickVolumetricVfx(float dt, float rainDensity, float quenchRateScale = -1.0f);
	void SetVolBrushQuenchScale(float scale) { m_vol_brush_quench_scale.store(clampr(scale, 0.0f, 4.0f), std::memory_order_relaxed); }
	void ClearVolumetricVfx();

private:
	xrCriticalSection m_grass_trails_cs;
	SGrassTrailStamp  m_grass_trail_stamps[kMaxGrassTrailStamps];
	u32               m_grass_trail_count = 0;

	xrCriticalSection m_physical_shells_cs;
	SShellInstanceGPU m_physical_shells[kMaxPhysicalShells];
	u32               m_physical_shell_count = 0;

	xrCriticalSection             m_fracture_cs;
	xr_vector<SFractureVertexGPU> m_fracture_verts;
	SFractureShardGPU             m_fracture_shards[kMaxFractureShards];
	u32                           m_fracture_shard_count = 0;
	u64                           m_fracture_mesh_version = 0;

	xrCriticalSection m_grav_anomalies_cs;
	SGravAnomalyData  m_grav_anomalies[kMaxGravAnomalies];
	u32               m_grav_anomaly_count = 0;

	xrCriticalSection      m_vol_vfx_cs;
	SVolExplosionData      m_vol_explosions[kMaxVolExplosions];
	u32                    m_vol_explosion_count = 0;
	SVolFireEmitterData    m_vol_fire_emitters[kMaxVolFireEmitters];
	u32                    m_vol_fire_emitter_count = 0;
	SVolBrushFirePatchData m_vol_brush_fires[kMaxVolBrushFires];
	float                  m_vol_brush_lifetimes[kMaxVolBrushFires];
	u32                    m_vol_brush_fire_count = 0;
	std::atomic<float>     m_vol_brush_quench_scale{ 1.0f };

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
		float psy_influence = 0.0f;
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
