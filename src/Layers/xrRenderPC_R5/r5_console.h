#pragma once

// ============================================================================
// xrRenderPC_R5 — DX12 Console Commands (Delegates Full CVar Set to xrRender_console)
// ============================================================================

#include "../xrRender/xrRender_console.h"

extern int ps_r5_debug_layer;
extern int ps_r5_dred;
extern int ps_r5_async_compute;
extern int ps_r5_async_ao_gi;
extern int ps_r5_mesh_shaders;
extern int ps_r5_meshlet_zprepass;
extern int ps_r5_meshlet_twophase;
extern int ps_r5_enhanced_barriers;
extern int ps_r5_directstorage;
extern int ps_r5_directstorage_gdeflate;
extern int ps_r5_mt_cmdlist;
extern int ps_r5_dxr;
extern int ps_r5_dxr_shadows;
extern int ps_r5_dxr_sun_replace;
extern int ps_r5_dxr_ao;
extern int ps_r5_dxr_reflections;
extern int ps_r5_dxr_gi;
extern int ps_r5_dxr_gi_replace;
extern float ps_r5_dxr_gi_boost;
extern float ps_r5_dxr_gi_bounce;
extern int ps_r5_dxr_dyn_lights;
extern int ps_r5_dxr_restir_di;
extern int ps_r5_dxr_restir_spatial;
extern int ps_r5_dxr_dynamic_tlas;
extern int ps_r5_dxr_quality;
extern int ps_r5_gpu_driven_gbuf;
extern int ps_r5_gpu_trees;
extern int ps_r5_gpu_trees_hiz;
extern int ps_r5_unified_skin;
extern int ps_r5_dlss_rr;
extern int ps_r5_dlss_fg;
extern int ps_r5_fsr_fg;
extern int ps_r5_fg_pip_mode;
extern int ps_r_fg_laser_fill;
extern int ps_r5_transient_aliasing;
extern int ps_r5_dxc_compute;
extern int ps_r5_clustered_deferred;
extern int ps_r5_deferred_decals;
extern int ps_r5_gpu_particles;
extern int ps_r5_gpu_particles_max;
extern int ps_r5_gpu_particles_collide;
extern int ps_r5_rt_rain;
extern int ps_r5_rt_rain_drops;
extern int ps_r5_rt_rain_puddles;
extern int ps_r5_rt_rain_runoff;
extern int ps_r5_rt_rain_ripples;
extern int ps_r5_rt_rain_shelter_dxr;
extern int ps_r5_rt_rain_visor_sim;
extern int ps_r5_froxel_rt_shadows;
extern int ps_r5_world_thermals;
extern int ps_r5_sky_mode;
extern int ps_r5_sky_wfx_mode;
extern int ps_r5_sky_bake_faces;
extern int ps_r5_clouds_res;
extern int ps_r5_clouds_quality;
extern float ps_r5_clouds_coverage;
extern float ps_r5_clouds_altitude;
extern float ps_r5_clouds_speed;
extern int ps_r5_cloud_shadows;
extern float ps_r5_cloud_shadow_strength;
extern float ps_r5_cloud_shadow_extent;
extern int ps_r5_weather_fronts;
extern int ps_r5_sunshafts_mode;
extern int ps_r5_sunshafts_quality;
extern float ps_r5_sunshafts_intensity;
extern float ps_r5_sunshafts_density;
extern int ps_r5_grav_lensing;
extern int ps_r5_anomaly_lens_steps;
extern float ps_r5_grav_lensing_strength;
extern float ps_r5_grav_lensing_chroma;
extern int ps_r5_vfx_volumetric_mode;
extern int ps_r5_volumetric_explosions;
extern int ps_r5_volumetric_fire;
extern int ps_r5_brush_fire;
extern float ps_r5_brush_fire_quench;
extern int ps_r5_vfx_legacy_fire_heuristic;
extern int ps_r5_pda_crt_glitch;
extern float ps_r5_crt_intensity;
extern float ps_r5_crt_curvature;
extern float ps_r5_crt_scanlines;
extern int ps_r5_cloth_sim;
extern float ps_r5_cloth_max_dist;
extern int ps_r5_cloth_max_actors;

void xrRenderR5_initconsole();
