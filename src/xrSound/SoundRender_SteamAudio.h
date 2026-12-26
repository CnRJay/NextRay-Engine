#pragma once

#include <cstdint>
#include "SoundRender.h"

class CSoundRender_Environment;

namespace CDB
{
	class MODEL;
}

class CSteamAudioSim
{
public:
	static constexpr u32 kMaxSteamSources = 64;

	using ProcResolverFn = void* (*)(const char* symbol_name, void* user_ctx);

	enum EOcclusionTier : u8
	{
		kOccRaycast = 0,
		kOccVolumetric = 1
	};

	struct SDirectQuery
	{
		Fvector position;
		float   radius = 0.35f; // volumetric occlusion sphere radius in meters (<= 0 uses default 0.35m)
		u8      occlusion_type = kOccVolumetric;
		u8      num_samples = 8;
		u8      transmission_rays = 2;
	};

	struct SDirectResult
	{
		float occlusion; // [psSoundOcclusionScale .. 1.0f]
		float hf_factor; // [0.12f .. 1.0f] high-frequency transmission factor for OpenAL LPF
	};

	CSteamAudioSim();
	~CSteamAudioSim();

	CSteamAudioSim(const CSteamAudioSim&) = delete;
	CSteamAudioSim& operator=(const CSteamAudioSim&) = delete;

	// Dynamic load of phonon.dll (checks <exe_dir>\phonon.dll first, then system search path).
	// Safe and idempotent; degrades cleanly to unavailable (xrCDB fallback) if absent.
	bool initialize();

	// Advanced / test hook: bind Steam Audio C API symbols via a custom resolver instead of LoadLibraryA.
	bool initialize_with_resolver(ProcResolverFn resolver, void* user_ctx);

	// Releases all Steam Audio handles and unloads phonon.dll. Safe to call multiple times.
	void shutdown();

	bool is_ready() const { return m_ready; }
	bool has_geometry() const { return m_ready && m_has_geometry; }

	// Uploads CDB::MODEL level geometry (calls M->syncronize(), converts X-Ray LH -> Steam Audio RH + flips winding).
	// Passing nullptr clears static geometry and commits an empty scene.
	bool set_geometry(CDB::MODEL* M);

	// Raw geometry upload helper (vertices in X-Ray LH Y-up, triangle indices [3 * tri_count]).
	bool set_geometry_raw(const Fvector* verts, int vert_count, const u32* tri_indices, int tri_count);

	// Updates right-handed listener basis from X-Ray world-space position, forward (D), and up (N).
	void set_listener(const Fvector& P, const Fvector& D, const Fvector& N);

	// Batched direct occlusion + transmission simulation (up to kMaxSteamSources per call).
	bool update_direct(const SDirectQuery* queries, u32 count, SDirectResult* out_results);

	// Single-source direct occlusion + HF transmission query.
	bool query_direct_occlusion(const Fvector& pos, float occ_radius, float& out_occ, float& out_hf);

	// Parametric reflections simulation mapped conservatively into EFX CSoundRender_Environment.
	// Returns true when indoor reverb is active; returns false when dry outdoors or unavailable.
	// If out_simulated != nullptr, sets *out_simulated = true whenever Steam Audio ran (even if dry).
	bool update_reflections(CSoundRender_Environment& out_env, bool* out_simulated = nullptr);

	// Runtime CPUID SIMD level selection (exposed for deterministic unit testing).
	static int32_t select_simd_level(u32 cpu_features);
	static const char* simd_level_name(int32_t simd_level);

	// Pure coordinate-conversion helpers (exposed for deterministic unit testing).
	static void convert_point(const Fvector& xray_pt, float out_rh[3]);
	static void convert_triangle_winding(u32 v0, u32 v1, u32 v2, int32_t out_indices[3]);
	static void build_listener_basis(
		const Fvector& P,
		const Fvector& D,
		const Fvector& N,
		float out_right[3],
		float out_up[3],
		float out_ahead[3],
		float out_origin[3]);

	// Pure parametric RT60/EQ -> EFX environment mapper (exposed for deterministic unit testing).
	static bool map_parametric_reverb(
		const float reverb_times[3],
		const float eq[3],
		int32_t delay_samples,
		CSoundRender_Environment& out_env);

private:
	struct SImpl;

	void release_direct_sources(bool commit_simulator);
	void release_static_mesh(bool commit_scene);
	bool ensure_direct_source_pool(u32 needed_count);
	void destroy_runtime_objects();

	SImpl* m_impl;
	bool m_ready;
	bool m_has_geometry;
	bool m_logged_missing;
	u32 m_direct_source_count;
	u32 m_last_active_direct_count;
	int32_t m_simd_level;
};
