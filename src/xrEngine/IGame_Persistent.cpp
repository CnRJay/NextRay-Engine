#include "stdafx.h"
#pragma hdrstop

#include "IGame_Persistent.h"

#ifndef _EDITOR
#include "environment.h"
# include "thunderbolt.h"
# include "x_ray.h"
# include "IGame_Level.h"
# include "XR_IOConsole.h"
# include "Render.h"
# include "ps_instance.h"
# include "CustomHUD.h"
# include "perlin.h"
#endif

#ifdef _EDITOR
bool g_dedicated_server = false;
#endif

#ifdef INGAME_EDITOR
# include "editor_environment_manager.hpp"
#endif // INGAME_EDITOR

extern Fvector4 ps_ssfx_grass_interactive;

ENGINE_API IGame_Persistent* g_pGamePersistent = NULL;

bool IsMainMenuActive()
{
	return g_pGamePersistent && g_pGamePersistent->m_pMainMenu && g_pGamePersistent->m_pMainMenu->IsActive();
} //ECO_RENDER add

IGame_Persistent::IGame_Persistent()
{
	RDEVICE.seqAppStart.Add(this);
	RDEVICE.seqAppEnd.Add(this);
	RDEVICE.seqFrame.Add(this, REG_PRIORITY_HIGH + 1);
	RDEVICE.seqAppActivate.Add(this);
	RDEVICE.seqAppDeactivate.Add(this);
	m_pGShaderConstants = new ShadersExternalData(); //--#SM+#--

	m_pMainMenu = NULL;
	m_textures_prefetch_config = nullptr;
	ZeroMemory(&grass_shader_data, sizeof(grass_shader_data));
	ZeroMemory(m_grass_trail_stamps, sizeof(m_grass_trail_stamps));
	m_grass_trail_count = 0;
	ZeroMemory(m_physical_shells, sizeof(m_physical_shells));
	m_physical_shell_count = 0;
	ZeroMemory(m_fracture_shards, sizeof(m_fracture_shards));
	m_fracture_shard_count = 0;
	m_fracture_mesh_version = 0;

	PerlinNoise1D = xr_new<CPerlinNoise1D>(Random.randI(0, 0xFFFF));
	PerlinNoise1D->SetOctaves(2);
	PerlinNoise1D->SetAmplitude(0.66666f);

#ifndef INGAME_EDITOR
#ifndef _EDITOR
	pEnvironment = xr_new<CEnvironment>();
#endif
#else // #ifdef INGAME_EDITOR
    if (RDEVICE.editor())
        pEnvironment = xr_new<editor::environment::manager>();
    else
        pEnvironment = xr_new<CEnvironment>();
#endif // #ifdef INGAME_EDITOR
}

IGame_Persistent::~IGame_Persistent()
{
	xr_delete(PerlinNoise1D);
	RDEVICE.seqFrame.Remove(this);
	RDEVICE.seqAppStart.Remove(this);
	RDEVICE.seqAppEnd.Remove(this);
	RDEVICE.seqAppActivate.Remove(this);
	RDEVICE.seqAppDeactivate.Remove(this);
#ifndef _EDITOR
	xr_delete(pEnvironment);
#endif
	xr_delete(m_pGShaderConstants); //--#SM+#--

	extern xr_task_group prefetch_task;
	prefetch_task.wait();

	if (m_textures_prefetch_config)
	{
		CInifile::Destroy(m_textures_prefetch_config);
		m_textures_prefetch_config = nullptr;
	}
}

void IGame_Persistent::OnAppActivate()
{
}

void IGame_Persistent::OnAppDeactivate()
{
}

void IGame_Persistent::OnAppStart()
{
#ifndef _EDITOR
	Environment().load();
#endif

	// Texture Prefetch Config
	string_path file_name;
	m_textures_prefetch_config =
		xr_new<CInifile>(
			FS.update_path(
				file_name,
				"$game_config$",
				"prefetch\\textures.ltx"
			),
			TRUE,
			TRUE,
			FALSE
			);
}

void IGame_Persistent::OnAppEnd()
{
#ifndef _EDITOR
	Environment().unload();
#endif
	OnGameEnd();

#ifndef _EDITOR
	DEL_INSTANCE(g_hud);
#endif
}


void IGame_Persistent::PreStart(LPCSTR op)
{
	string256 prev_type;
	params new_game_params;
	xr_strcpy(prev_type, m_game_params.m_game_type);
	new_game_params.parse_cmd_line(op);

	// change game type
	if (0 != xr_strcmp(prev_type, new_game_params.m_game_type))
	{
		OnGameEnd();
	}
}

void IGame_Persistent::Start(LPCSTR op)
{
	string256 prev_type;
	xr_strcpy(prev_type, m_game_params.m_game_type);
	m_game_params.parse_cmd_line(op);
	// change game type
	if ((0 != xr_strcmp(prev_type, m_game_params.m_game_type)))
	{
		if (*m_game_params.m_game_type)
			OnGameStart();
#ifndef _EDITOR
		if (g_hud)
		DEL_INSTANCE(g_hud);
#endif
	}
	else 
		UpdateGameType();
}

void IGame_Persistent::Disconnect()
{
	ClearGrassTrailStamps();
	ClearPhysicalShells();
	ClearFractureShards();
	ClearGravAnomalies();
	ClearVolumetricVfx();
#ifndef _EDITOR
	if (pEnvironment && pEnvironment->eff_Thunderbolt)
		pEnvironment->eff_Thunderbolt->ResetFlash();

	// clear "need to play" particles
	destroy_particles(true);

	if (g_hud)
	DEL_INSTANCE(g_hud);
	//. g_hud->OnDisconnected ();
#endif
}

void IGame_Persistent::OnGameStart()
{
#ifndef _EDITOR
	// LoadTitle("st_prefetching_objects");
	LoadTitle();
	if (!Core.ParamsData.test(ECoreParams::noprefetch))
		Prefetch();
#endif
}

xr_task_group prefetch_task;
#ifndef _EDITOR
void IGame_Persistent::Prefetch()
{
	Msg("* [x-ray]: Prefetching Data");
	// prefetch game objects & models
	float p_time = 1000.f * Device.GetTimerGlobal()->GetElapsed_sec();
	size_t mem_0 = Memory.mem_usage();

	PROF_EVENT("Prefetch", PROF_CAT(Streaming));
	static DWORD this_thread_id = 0;
	this_thread_id = GetCurrentThreadId();
	prefetch_task.run([this]()
	{
		{
			PROF_EVENT("Prefetch Loading models", PROF_CAT(Streaming));
			Log("Loading models...");
			Render->models_Prefetch();
		}
		{
			PROF_EVENT("Loading textures", PROF_CAT(Streaming));
			Log("Loading textures...");

			const auto loadFileFolder = [&](LPCSTR _folder)
				{
					string_path folder;
					strconcat(sizeof(folder), folder, _folder, "\\*.dds");

					FS_FileSet fset;
					FS.file_list(fset, "$game_textures$", FS_ListFiles, folder);

					for (FS_FileSet::iterator it = fset.begin(); it != fset.end(); it++)
						Device.m_pRender->ResourcesPrefetchCreateTexture(it->name.c_str());
				};

			if (m_textures_prefetch_config->section_exist("prefetch_folders"))
			{
				CInifile::Sect const& sect_f = m_textures_prefetch_config->r_section("prefetch_folders");
				for (CInifile::SectCIt I = sect_f.Data.begin(); I != sect_f.Data.end(); I++)
				{
					if (I->second.size() && !xr_strcmp(*I->second, "*"))
					{
						string_path folder;
						FS.update_path(folder, "$game_textures$", *I->first);
						xr_strcat(folder, sizeof(folder), "\\");

						xr_vector<LPSTR>* subfolders = FS.file_list_open(folder, FS_ListFolders);

						if (subfolders == nullptr)
						{
							FS.file_list_close(subfolders);
							continue;
						}

						for (LPSTR subfolder : *subfolders)
						{
							string_path path;
							strconcat(sizeof(path), path, folder, subfolder);

							loadFileFolder(path);
						}

						FS.file_list_close(subfolders);
					}

					loadFileFolder(*I->first);
				}
			}

			if (m_textures_prefetch_config->section_exist("prefetch_textures"))
			{
				CInifile::Sect const& sect = m_textures_prefetch_config->r_section("prefetch_textures");
				for (CInifile::SectCIt I = sect.Data.begin(); I != sect.Data.end(); I++)
					Device.m_pRender->ResourcesPrefetchCreateTexture(I->first.c_str());
			}

			Device.m_pRender->ResourcesDeferredUpload();
		}
	});
	{
		// prefetch game objects & models
		PROF_EVENT("Loading objects", PROF_CAT(Streaming));
		Log("Loading objects...");
		ObjectPool.prefetch();
	}

	Msg("* [x-ray]: Prefetched Data");
	p_time = 1000.f * Device.GetTimerGlobal()->GetElapsed_sec() - p_time;
	size_t p_mem = Memory.mem_usage() - mem_0;

	Msg("* [prefetch] time:   %d ms", iFloor(p_time));
	Msg("* [prefetch] memory: %lldKb", p_mem / 1024);
}
#endif


void IGame_Persistent::OnGameEnd()
{
	ClearGrassTrailStamps();
	ClearVolumetricVfx();
	actor_data.psy_influence = 0.0f;
	pda_shader_data.pda_psy_influence = 0.0f;
#ifndef _EDITOR
	ObjectPool.clear();
	Render->models_Clear(TRUE);
#endif
}

void IGame_Persistent::OnFrame()
{
#ifndef _EDITOR

	if (!Device.Paused() || Device.dwPrecacheFrame)
		Environment().OnFrame();
#endif
}

void IGame_Persistent::UpdateParticles()
{
	// Play req particle systems
	while (!ps_needtoplay.empty())
	{
		intrusive_ptr<CPS_Instance> pInstance = std::move(ps_needtoplay.back());
		ps_needtoplay.pop_back();
		pInstance->Play(false);
	}

    ps_active.insert(
        ps_active.end(),
        std::make_move_iterator(ps_active_deffer.begin()),
        std::make_move_iterator(ps_active_deffer.end())
    );
	ps_active_deffer.clear();

	static auto eraseFunc = [](const intrusive_ptr<CPS_Instance>& Obj)
	{
		return Obj->m_NeedDestroy;
	};

	ps_active.erase(std::remove_if(ps_active.begin(), ps_active.end(), eraseFunc), ps_active.end());
}

void IGame_Persistent::destroy_particles(bool all_particles)
{
#ifndef _EDITOR
	ps_needtoplay.clear();

	// delete active particles
	if (all_particles)
	{
		ps_active.clear();
		ps_active_deffer.clear();
	}
	else
	{
		static auto eraseFunc = [](const intrusive_ptr<CPS_Instance>& Obj)
		{
			return Obj->destroy_on_game_load();
		};

		ps_active.erase(std::remove_if(ps_active.begin(), ps_active.end(), eraseFunc), ps_active.end());
		ps_active_deffer.erase(std::remove_if(ps_active_deffer.begin(), ps_active_deffer.end(), eraseFunc), ps_active_deffer.end());
	}

	VERIFY(ps_needtoplay.empty() && (!all_particles || (ps_active.empty() && ps_active_deffer.empty())));
#endif
}

void IGame_Persistent::OnAssetsChanged()
{
#ifndef _EDITOR
	Device.m_pRender->OnAssetsChanged(); //Resources->m_textures_description.Load();
#endif
}

void IGame_Persistent::GrassBendersUpdate(u32 id, u8& data_idx, u32& data_frame, Fvector& position, float init_radius, float init_str, bool CheckDistance)
{
	// Interactive grass disabled
	if (ps_ssfx_grass_interactive.y < 1)
		return;

	if (data_idx >= 16)
		data_idx = 0;

	// Just update position if not NULL
	if (data_idx != NULL)
	{
		// Explosions can take the mem spot, unassign and try to get a spot later.
		if (grass_shader_data.id[data_idx] != id)
		{
			data_idx = NULL;
			data_frame = RDEVICE.dwFrame + Random.randI(10, 35);
		}
		else
		{
			grass_shader_data.pos[data_idx] = position;
		}
	}

	if (RDEVICE.dwFrame < data_frame)
		return;

	// Wait some random frames to split the checks
	data_frame = RDEVICE.dwFrame + Random.randI(10, 35);

	// Check Distance
	if (CheckDistance)
	{
		if (position.distance_to_xz_sqr(Device.vCameraPosition) > ps_ssfx_grass_interactive.z)
		{
			GrassBendersRemoveByIndex(data_idx);
			return;
		}
	}

	CFrustum& view_frust = ::Render->ViewBase;
	u32 mask = 0xff;
	float rad = data_idx == NULL ? 1.0 : std::max(1.0f, grass_shader_data.radius_curr[data_idx] + 0.5f);

	// In view frustum?
	if (!view_frust.testSphere(position, rad, mask))
	{
		GrassBendersRemoveByIndex(data_idx);
		return;
	}

	// Empty slot, let's use this
	if (data_idx == NULL)
	{
		const u8 max_benders = static_cast<u8>(_min(15, static_cast<int>(ps_ssfx_grass_interactive.y)));
		u8 chosen = 0;

		// 1. Scan all available slots for an empty one instead of giving up on a single busy slot
		for (u8 step = 0; step < max_benders; ++step)
		{
			const u8 candidate = static_cast<u8>(((grass_shader_data.index + step) % max_benders) + 1);
			if (grass_shader_data.id[candidate] == NULL)
			{
				chosen = candidate;
				grass_shader_data.index = candidate < max_benders ? candidate : 0;
				break;
			}
		}

		// 2. If all slots are occupied, evict the farthest non-explosion bender when the new entity is clearly closer
		if (chosen == 0 && max_benders > 0)
		{
			const float new_dist_sqr = position.distance_to_xz_sqr(Device.vCameraPosition);
			float farthest_dist_sqr = new_dist_sqr / 0.75f;
			for (u8 candidate = 1; candidate <= max_benders; ++candidate)
			{
				if (grass_shader_data.anim[candidate] == BENDER_ANIM_EXPLOSION)
					continue;
				const float d2 = grass_shader_data.pos[candidate].distance_to_xz_sqr(Device.vCameraPosition);
				if (d2 > farthest_dist_sqr)
				{
					farthest_dist_sqr = d2;
					chosen = candidate;
				}
			}
		}

		if (chosen != 0)
		{
			data_idx = chosen;
			GrassBendersSet(chosen, id, position, Fvector3().set(0, -99, 0), 0, 0, 0.0f, init_radius, BENDER_ANIM_DEFAULT, true);

			grass_shader_data.str_target[chosen] = init_str;
			grass_shader_data.radius_curr[chosen] = init_radius;
		}
	}
	else
	{
		// Already inview, let's add more time to re-check
		data_frame += 60;
		grass_shader_data.pos[data_idx] = position;
	}
}

void IGame_Persistent::GrassBendersAddExplosion(u32 id, Fvector position, Fvector3 dir, float fade, float speed, float intensity, float radius)
{
	if (::Render && radius > 0.5f && intensity > 0.01f)
		::Render->PushWindShockwave(position, std::max(radius, 8.0f), clampr(intensity * 1.35f, 0.25f, 3.0f));

	if (ps_ssfx_grass_interactive.y < 1)
		return;

	const int limit = _min(16, static_cast<int>(ps_ssfx_grass_interactive.y) + 1);
	for (int idx = 1; idx < limit; idx++)
	{
		// Add explosion to any spot not already taken by an explosion.
		if (grass_shader_data.anim[idx] != BENDER_ANIM_EXPLOSION)
		{
			// Add 99 to the ID to avoid conflicts between explosions and basic benders happening at the same time with the same ID.
			GrassBendersSet(static_cast<u8>(idx), id + 99, position, dir, fade, speed, intensity, radius, BENDER_ANIM_EXPLOSION, true);
			grass_shader_data.str_target[idx] = intensity;
			break;
		}
	}
}

void IGame_Persistent::GrassBendersAddShot(u32 id, Fvector position, Fvector3 dir, float fade, float speed, float intensity, float radius)
{
	if (::Render && intensity > 0.05f && position.distance_to_xz_sqr(Device.vCameraPosition) < 400.0f)
		::Render->PushWindShockwave(position, std::max(radius, 3.5f), clampr(intensity * 0.45f, 0.1f, 1.0f));

	// Is disabled?
	if (ps_ssfx_grass_interactive.y < 1 || intensity <= 0.0f)
		return;

	// Check distance
	if (position.distance_to_xz_sqr(Device.vCameraPosition) > ps_ssfx_grass_interactive.z)
		return;

	int AddAt = -1;

	// Look for a spot
	const int limit = _min(16, static_cast<int>(ps_ssfx_grass_interactive.y) + 1);
	for (int idx = 1; idx < limit; idx++)
	{
		// Already exist, just update and increase intensity
		if (grass_shader_data.id[idx] == id)
		{
			float currentSTR = grass_shader_data.str[idx];
			GrassBendersSet(static_cast<u8>(idx), id, position, dir, fade, speed, currentSTR, radius, BENDER_ANIM_EXPLOSION, false);
			grass_shader_data.str_target[idx] += intensity;
			AddAt = -1;
			break;
		}
		else
		{
			// Check all indexes and keep usable index to use later if needed...
			if (AddAt == -1 && grass_shader_data.radius[idx] == NULL)
				AddAt = idx;
		}
	}

	// We got an available index... Add bender at AddAt
	if (AddAt >= 1 && AddAt < 16)
	{
		GrassBendersSet(static_cast<u8>(AddAt), id, position, dir, fade, speed, 0.001f, radius, BENDER_ANIM_EXPLOSION, true);
		grass_shader_data.str_target[AddAt] = intensity;
	}
}

void IGame_Persistent::GrassBendersUpdateAnimations()
{
	const float dt = _min(Device.fTimeDelta, 0.1f);
	const int limit = _min(16, static_cast<int>(ps_ssfx_grass_interactive.y) + 1);
	for (int idx = 1; idx < limit; idx++)
	{
		if (grass_shader_data.id[idx] != NULL)
		{
			switch (grass_shader_data.anim[idx])
			{
			case BENDER_ANIM_EXPLOSION: // Internal Only ( You can use BENDER_ANIM_PULSE for anomalies )
			{
				// Radius
				grass_shader_data.time[idx] += dt * grass_shader_data.speed[idx];
				grass_shader_data.radius_curr[idx] = grass_shader_data.radius[idx] * std::min(1.0f, grass_shader_data.time[idx]);

				grass_shader_data.str_target[idx] = std::min(1.0f, grass_shader_data.str_target[idx]);

				// Easing
				float diff = abs(grass_shader_data.str[idx] - grass_shader_data.str_target[idx]);
				diff = std::max(0.1f, diff);

				// Intensity
				if (grass_shader_data.str_target[idx] <= grass_shader_data.str[idx])
				{
					grass_shader_data.str[idx] -= dt * grass_shader_data.fade[idx] * diff;
				}
				else
				{
					grass_shader_data.str[idx] += dt * grass_shader_data.speed[idx] * diff;

					if (grass_shader_data.str[idx] >= grass_shader_data.str_target[idx])
						grass_shader_data.str_target[idx] = 0;
				}

				// Remove Bender
				if (grass_shader_data.str[idx] < 0.0f)
					GrassBendersReset(static_cast<u8>(idx));
			}
			break;

			case BENDER_ANIM_WAVY:
			{
				// Anim Speed
				grass_shader_data.time[idx] += dt * 1.5f * grass_shader_data.speed[idx];

				// Curve
				float curve = sin(grass_shader_data.time[idx]);

				// Intensity using curve
				grass_shader_data.str[idx] = curve * cos(curve * 1.4f) * 1.8f * grass_shader_data.str_target[idx];
			}

			break;

			case BENDER_ANIM_SUCK:
			{
				// Anim Speed
				grass_shader_data.time[idx] += dt * grass_shader_data.speed[idx];

				// Perlin Noise
				float curve = clampr(PerlinNoise1D->GetContinious(grass_shader_data.time[idx]) + 0.5f, 0.f, 1.f) * -1.0;

				// Intensity using Perlin
				grass_shader_data.str[idx] = curve * grass_shader_data.str_target[idx];
			}
			break;

			case BENDER_ANIM_BLOW:
			{
				// Anim Speed
				grass_shader_data.time[idx] += dt * 1.2f * grass_shader_data.speed[idx];

				// Perlin Noise
				float curve = clampr(PerlinNoise1D->GetContinious(grass_shader_data.time[idx]) + 1.0f, 0.f, 2.0f) * 0.25f;

				// Intensity using Perlin
				grass_shader_data.str[idx] = curve * grass_shader_data.str_target[idx];
			}
			break;

			case BENDER_ANIM_PULSE:
			{
				// Anim Speed
				grass_shader_data.time[idx] += dt * grass_shader_data.speed[idx];

				// Radius
				grass_shader_data.radius_curr[idx] = grass_shader_data.radius[idx] * std::min(1.0f, grass_shader_data.time[idx]);

				// Diminish intensity when radius target is reached
				if (grass_shader_data.radius_curr[idx] >= grass_shader_data.radius[idx])
					grass_shader_data.str[idx] += GrassBenderToValue(grass_shader_data.str[idx], 0.0f, grass_shader_data.speed[idx] * 0.6f, true);

				// Loop when intensity is <= 0
				if (grass_shader_data.str[idx] <= 0.0f)
				{
					grass_shader_data.str[idx] = grass_shader_data.str_target[idx];
					grass_shader_data.radius_curr[idx] = 0.0f;
					grass_shader_data.time[idx] = 0.0f;
				}

			}
			break;

			case BENDER_ANIM_DEFAULT:

				// Just fade to target strength
				grass_shader_data.str[idx] += GrassBenderToValue(grass_shader_data.str[idx], grass_shader_data.str_target[idx], 2.0f, true);

				break;
			}
		}
	}
}

void IGame_Persistent::GrassBendersRemoveByIndex(u8& idx)
{
	if (idx != NULL)
	{
		if (idx < 16)
			GrassBendersReset(idx);
		idx = NULL;
	}
}

void IGame_Persistent::GrassBendersRemoveById(u32 id)
{
	// Search by Object ID ( Used when removing benders CPHMovementControl::DestroyCharacter() )
	const int limit = _min(16, static_cast<int>(ps_ssfx_grass_interactive.y) + 1);
	for (int i = 1; i < limit; i++)
		if (grass_shader_data.id[i] == id)
			GrassBendersReset(static_cast<u8>(i));
}

void IGame_Persistent::GrassBendersReset(u8 idx)
{
	if (idx >= 16)
		return;

	// Reset Everything
	GrassBendersSet(idx, 0, Fvector3().set(0, 0, 0), Fvector3().set(0, -99, 0), 0, 0, 0, 0, BENDER_ANIM_DEFAULT, true);
	grass_shader_data.str_target[idx] = 0;
}

void IGame_Persistent::GrassBendersSet(u8 idx, u32 id, Fvector position, Fvector3 dir, float fade, float speed, float intensity, float radius, GrassBenders_Anim anim, bool resetTime)
{
	if (idx >= 16)
		return;

	// Set values
	grass_shader_data.anim[idx] = anim;
	grass_shader_data.pos[idx] = position;
	grass_shader_data.id[idx] = id;
	grass_shader_data.radius[idx] = radius;
	grass_shader_data.str[idx] = intensity;
	grass_shader_data.fade[idx] = fade;
	grass_shader_data.speed[idx] = speed;
	grass_shader_data.dir[idx] = dir;

	if (resetTime)
	{
		grass_shader_data.radius_curr[idx] = 0.01f;
		grass_shader_data.time[idx] = 0;
	}
}

float IGame_Persistent::GrassBenderToValue(float& current, float go_to, float intensity, bool use_easing)
{
	float diff = abs(current - go_to);

	float r_value = _min(Device.fTimeDelta, 0.1f) * intensity * (use_easing ? std::min(0.5f, diff) : 1.0f);

	if (diff - r_value <= 0)
	{
		current = go_to;
		return 0;
	}

	return current < go_to ? r_value : -r_value;
}

void IGame_Persistent::PushGrassTrailStamp(const Fvector& prev_pos, const Fvector& cur_pos, float radius, float strength)
{
	if (!_valid(prev_pos) || !_valid(cur_pos) || !_valid(radius) || !_valid(strength))
		return;
	if (radius <= 0.05f || strength <= 0.01f)
		return;

	// Never frustum-cull by ViewBase so moving stalkers & cloaked mutants behind the camera still leave tracks.
	// Only reject bodies outside the 512m far trail ring radius.
	constexpr float kMaxRangeSq = 512.0f * 512.0f;
	const float curDistSq = cur_pos.distance_to_xz_sqr(Device.vCameraPosition);
	const float prevDistSq = prev_pos.distance_to_xz_sqr(Device.vCameraPosition);
	if (curDistSq > kMaxRangeSq && prevDistSq > kMaxRangeSq)
		return;

	float x0 = prev_pos.x;
	float z0 = prev_pos.z;
	const float x1 = cur_pos.x;
	const float z1 = cur_pos.z;
	float dx = x1 - x0;
	float dz = z1 - z0;
	float segDistSq = dx * dx + dz * dz;

	// Reject stationary low-strength updates; allow zero-length high-strength radial craters (explosions).
	if (segDistSq < 1e-6f && strength < 0.5f)
		return;

	// Prevent teleportation scars across the map.
	constexpr float kMaxSegmentLenSq = 25.0f * 25.0f;
	if (segDistSq > kMaxSegmentLenSq)
	{
		x0 = x1;
		z0 = z1;
		dx = 0.0f;
		dz = 0.0f;
		segDistSq = 0.0f;
	}

	float vx = 0.0f;
	float vz = 0.0f;
	if (segDistSq > 1e-6f)
	{
		const float invLen = 1.0f / _sqrt(segDistSq);
		vx = dx * invLen;
		vz = dz * invLen;
	}

	SGrassTrailStamp stamp{};
	stamp.x0 = x0;
	stamp.z0 = z0;
	stamp.x1 = x1;
	stamp.z1 = z1;
	stamp.radius = clampr(radius, 0.2f, 20.0f);
	stamp.strength = clampr(strength, 0.0f, 1.0f);
	stamp.vx = vx;
	stamp.vz = vz;

	xrCriticalSectionGuard guard(&m_grass_trails_cs);
	if (m_grass_trail_count < kMaxGrassTrailStamps)
	{
		m_grass_trail_stamps[m_grass_trail_count++] = stamp;
	}
	else if (stamp.radius >= 2.0f)
	{
		// Always preserve radial blast craters (radius >= 2.0m; actor/NPC radii cap at 1.85m) even when saturated.
		m_grass_trail_stamps[kMaxGrassTrailStamps - 1] = stamp;
	}
}

u32 IGame_Persistent::ConsumeGrassTrailStamps(SGrassTrailStamp* out_dst, u32 max_count)
{
	xrCriticalSectionGuard guard(&m_grass_trails_cs);
	const u32 count = _min(m_grass_trail_count, max_count);
	if (count > 0 && out_dst)
		CopyMemory(out_dst, m_grass_trail_stamps, count * sizeof(SGrassTrailStamp));
	m_grass_trail_count = 0;
	return count;
}

void IGame_Persistent::ClearGrassTrailStamps()
{
	xrCriticalSectionGuard guard(&m_grass_trails_cs);
	m_grass_trail_count = 0;
}

void IGame_Persistent::PublishPhysicalShells(const SShellInstanceGPU* src, u32 count)
{
	xrCriticalSectionGuard guard(&m_physical_shells_cs);
	const u32 clamped = (src && count > 0) ? _min(count, kMaxPhysicalShells) : 0u;
	if (clamped > 0)
		CopyMemory(m_physical_shells, src, clamped * sizeof(SShellInstanceGPU));
	m_physical_shell_count = clamped;
}

u32 IGame_Persistent::CopyPhysicalShells(SShellInstanceGPU* out_dst, u32 max_count)
{
	xrCriticalSectionGuard guard(&m_physical_shells_cs);
	const u32 count = _min(m_physical_shell_count, max_count);
	if (count > 0 && out_dst)
		CopyMemory(out_dst, m_physical_shells, count * sizeof(SShellInstanceGPU));
	return count;
}

void IGame_Persistent::ClearPhysicalShells()
{
	xrCriticalSectionGuard guard(&m_physical_shells_cs);
	m_physical_shell_count = 0;
}

void IGame_Persistent::PublishFractureMeshAndShards(
	const SFractureVertexGPU* verts, u32 vert_count,
	const SFractureShardGPU* shards, u32 shard_count)
{
	xrCriticalSectionGuard guard(&m_fracture_cs);
	const u32 clampedShards = (shards && shard_count > 0) ? _min(shard_count, kMaxFractureShards) : 0u;
	const u32 clampedVerts  = (verts && vert_count > 0 && clampedShards > 0)
		? _min(vert_count, kMaxFractureVertices)
		: 0u;
	if (clampedVerts > 0 && clampedShards > 0)
	{
		m_fracture_verts.assign(verts, verts + clampedVerts);
		CopyMemory(m_fracture_shards, shards, clampedShards * sizeof(SFractureShardGPU));
		m_fracture_shard_count = clampedShards;
	}
	else
	{
		m_fracture_verts.clear();
		m_fracture_shard_count = 0;
	}
	++m_fracture_mesh_version;
}

void IGame_Persistent::PublishFractureShardsOnly(const SFractureShardGPU* shards, u32 shard_count)
{
	xrCriticalSectionGuard guard(&m_fracture_cs);
	const u32 clampedShards = (shards && shard_count > 0 && !m_fracture_verts.empty())
		? _min(shard_count, kMaxFractureShards)
		: 0u;
	if (clampedShards > 0)
		CopyMemory(m_fracture_shards, shards, clampedShards * sizeof(SFractureShardGPU));
	m_fracture_shard_count = clampedShards;
}

u32 IGame_Persistent::CopyFractureSnapshot(
	SFractureShardGPU* out_shards, u32 max_shards,
	xr_vector<SFractureVertexGPU>& io_verts, u64& io_mesh_version)
{
	xrCriticalSectionGuard guard(&m_fracture_cs);
	if (m_fracture_shard_count == 0 || m_fracture_verts.empty())
	{
		if (!io_verts.empty())
			io_verts.clear();
		io_mesh_version = m_fracture_mesh_version;
		return 0u;
	}

	const u32 count = _min(m_fracture_shard_count, max_shards);
	if (count > 0 && out_shards)
		CopyMemory(out_shards, m_fracture_shards, count * sizeof(SFractureShardGPU));

	if (io_mesh_version != m_fracture_mesh_version || io_verts.size() != m_fracture_verts.size())
	{
		io_verts = m_fracture_verts;
		io_mesh_version = m_fracture_mesh_version;
	}
	return count;
}

void IGame_Persistent::ClearFractureShards()
{
	xrCriticalSectionGuard guard(&m_fracture_cs);
	m_fracture_verts.clear();
	m_fracture_verts.shrink_to_fit();
	m_fracture_shard_count = 0;
	++m_fracture_mesh_version;
}

void IGame_Persistent::PublishGravAnomalies(const SGravAnomalyData* src, u32 count)
{
	xrCriticalSectionGuard guard(&m_grav_anomalies_cs);
	const u32 clamped = (src && count > 0) ? _min(count, kMaxGravAnomalies) : 0u;
	if (clamped > 0)
		CopyMemory(m_grav_anomalies, src, clamped * sizeof(SGravAnomalyData));
	m_grav_anomaly_count = clamped;
}

u32 IGame_Persistent::CopyGravAnomalies(SGravAnomalyData* out_dst, u32 max_count)
{
	xrCriticalSectionGuard guard(&m_grav_anomalies_cs);
	const u32 count = _min(m_grav_anomaly_count, max_count);
	if (count > 0 && out_dst)
		CopyMemory(out_dst, m_grav_anomalies, count * sizeof(SGravAnomalyData));
	return count;
}

void IGame_Persistent::ClearGravAnomalies()
{
	xrCriticalSectionGuard guard(&m_grav_anomalies_cs);
	m_grav_anomaly_count = 0;
}

void IGame_Persistent::PushVolExplosion(const Fvector& pos, const Fvector& normal, float blastRadius,
	float durationSec, float intensity, u32 flags, u32 seed)
{
	xrCriticalSectionGuard guard(&m_vol_vfx_cs);
	SVolExplosionData item{};
	item.pos = pos;
	item.blastRadius = clampr(blastRadius, 1.5f, 24.0f);
	item.normal = normal;
	if (item.normal.square_magnitude() < 1e-4f)
		item.normal.set(0.0f, 1.0f, 0.0f);
	else
		item.normal.normalize();
	item.ageSec = 0.0f;
	item.durationSec = clampr(durationSec, 2.0f, 5.0f);
	item.intensity = clampr(intensity, 0.35f, 3.0f);
	item.flags = flags;
	item.seed = seed;

	if (m_vol_explosion_count < kMaxVolExplosions)
	{
		m_vol_explosions[m_vol_explosion_count++] = item;
	}
	else
	{
		// Evict the oldest explosion (highest normalized age)
		u32 oldestIdx = 0;
		float maxNormAge = -1.0f;
		for (u32 i = 0; i < kMaxVolExplosions; ++i)
		{
			const float na = m_vol_explosions[i].ageSec / _max(m_vol_explosions[i].durationSec, 0.1f);
			if (na > maxNormAge)
			{
				maxNormAge = na;
				oldestIdx = i;
			}
		}
		m_vol_explosions[oldestIdx] = item;
	}
}

u32 IGame_Persistent::CopyVolExplosions(SVolExplosionData* out_dst, u32 max_count)
{
	xrCriticalSectionGuard guard(&m_vol_vfx_cs);
	const u32 count = _min(m_vol_explosion_count, max_count);
	if (count > 0 && out_dst)
		CopyMemory(out_dst, m_vol_explosions, count * sizeof(SVolExplosionData));
	return count;
}

void IGame_Persistent::PublishVolFireEmitters(const SVolFireEmitterData* src, u32 count)
{
	xrCriticalSectionGuard guard(&m_vol_vfx_cs);
	const u32 clamped = (src && count > 0) ? _min(count, kMaxVolFireEmitters) : 0u;
	if (clamped > 0)
		CopyMemory(m_vol_fire_emitters, src, clamped * sizeof(SVolFireEmitterData));
	m_vol_fire_emitter_count = clamped;
}

u32 IGame_Persistent::CopyVolFireEmitters(SVolFireEmitterData* out_dst, u32 max_count)
{
	xrCriticalSectionGuard guard(&m_vol_vfx_cs);
	const u32 count = _min(m_vol_fire_emitter_count, max_count);
	if (count > 0 && out_dst)
		CopyMemory(out_dst, m_vol_fire_emitters, count * sizeof(SVolFireEmitterData));
	return count;
}

void IGame_Persistent::PushVolBrushFire(const Fvector& pos, const Fvector& normal, float radius,
	float lifetimeSec, bool skyOpen, u32 seed)
{
	xrCriticalSectionGuard guard(&m_vol_vfx_cs);
	const float clampedRadius = clampr(radius, 1.0f, 4.2f);
	const float clampedLife = clampr(lifetimeSec, 6.0f, 14.0f);

	// Coalesce into an existing nearby patch (< 1.4 m) to prevent overlap stacking
	for (u32 i = 0; i < m_vol_brush_fire_count; ++i)
	{
		auto& p = m_vol_brush_fires[i];
		if (p.pos.distance_to_sqr(pos) < 1.96f)
		{
			p.radius = _max(p.radius, clampedRadius);
			p.fuel = clampr(p.fuel + 0.65f, 0.0f, 1.0f);
			p.ageSec = _min(p.ageSec, 0.5f);
			const bool mergedSkyOpen = ((p.flags & 1u) != 0u) && skyOpen;
			p.flags = mergedSkyOpen ? 1u : 0u;
			if (!mergedSkyOpen)
				p.rainQuench = 0.0f;
			m_vol_brush_lifetimes[i] = _max(m_vol_brush_lifetimes[i], clampedLife);
			return;
		}
	}

	SVolBrushFirePatchData item{};
	item.pos = pos;
	item.radius = clampedRadius;
	item.normal = normal;
	if (item.normal.square_magnitude() < 1e-4f)
		item.normal.set(0.0f, 1.0f, 0.0f);
	else
		item.normal.normalize();
	item.ageSec = 0.0f;
	item.fuel = 1.0f;
	item.rainQuench = 0.0f;
	item.flags = skyOpen ? 1u : 0u;
	item.seed = (seed != 0u) ? seed : 0x51A7F00Du;

	if (m_vol_brush_fire_count < kMaxVolBrushFires)
	{
		m_vol_brush_lifetimes[m_vol_brush_fire_count] = clampedLife;
		m_vol_brush_fires[m_vol_brush_fire_count++] = item;
	}
	else
	{
		// Evict lowest-fuel patch
		u32 lowestIdx = 0;
		float minFuel = 2.0f;
		for (u32 i = 0; i < kMaxVolBrushFires; ++i)
		{
			if (m_vol_brush_fires[i].fuel < minFuel)
			{
				minFuel = m_vol_brush_fires[i].fuel;
				lowestIdx = i;
			}
		}
		m_vol_brush_fires[lowestIdx] = item;
		m_vol_brush_lifetimes[lowestIdx] = clampedLife;
	}
}

u32 IGame_Persistent::CopyVolBrushFires(SVolBrushFirePatchData* out_dst, u32 max_count)
{
	xrCriticalSectionGuard guard(&m_vol_vfx_cs);
	const u32 count = _min(m_vol_brush_fire_count, max_count);
	if (count > 0 && out_dst)
		CopyMemory(out_dst, m_vol_brush_fires, count * sizeof(SVolBrushFirePatchData));
	return count;
}

void IGame_Persistent::TickVolumetricVfx(float dt, float rainDensity, float quenchRateScale)
{
	if (dt <= 0.0f)
		return;
	const float clampedDt = clampr(dt, 0.0f, 0.1f);
	const float rainExcess = clampr((rainDensity - 0.15f) / 0.85f, 0.0f, 1.0f);
	const float quenchScale = clampr(
		(quenchRateScale >= 0.0f) ? quenchRateScale : m_vol_brush_quench_scale.load(std::memory_order_relaxed),
		0.0f, 4.0f);

	xrCriticalSectionGuard guard(&m_vol_vfx_cs);

	// Advance & expire explosions
	u32 writeExp = 0;
	for (u32 i = 0; i < m_vol_explosion_count; ++i)
	{
		SVolExplosionData& e = m_vol_explosions[i];
		e.ageSec += clampedDt;
		if (e.ageSec < e.durationSec)
		{
			if (writeExp != i)
				m_vol_explosions[writeExp] = e;
			++writeExp;
		}
	}
	m_vol_explosion_count = writeExp;

	// Advance, rain-quench (ONLY when skyOpen == 1!), & expire brush fire patches
	u32 writeBrush = 0;
	for (u32 i = 0; i < m_vol_brush_fire_count; ++i)
	{
		SVolBrushFirePatchData& b = m_vol_brush_fires[i];
		const float life = _max(m_vol_brush_lifetimes[i], 2.0f);
		b.ageSec += clampedDt;

		const bool skyOpen = (b.flags & 1u) != 0u;
		const float activeQuench = (skyOpen && rainExcess > 0.0f) ? rainExcess : 0.0f;
		b.rainQuench = activeQuench;

		// Natural fuel burn + accelerated rain quenching strictly when skyOpen
		const float burnRate = (1.0f / life) * (1.0f + activeQuench * 3.8f * quenchScale);
		b.fuel -= burnRate * clampedDt;

		if (b.fuel > 0.005f && b.ageSec < life * 1.35f)
		{
			if (writeBrush != i)
			{
				m_vol_brush_fires[writeBrush] = b;
				m_vol_brush_lifetimes[writeBrush] = life;
			}
			++writeBrush;
		}
	}
	m_vol_brush_fire_count = writeBrush;
}

void IGame_Persistent::ClearVolumetricVfx()
{
	xrCriticalSectionGuard guard(&m_vol_vfx_cs);
	m_vol_explosion_count = 0;
	m_vol_fire_emitter_count = 0;
	m_vol_brush_fire_count = 0;
}
