#include "stdafx.h"
#include "r5_console.h"
#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_native_lighting.h"
#include "r5_fsr3.h"
#include "r5_streamline.h"
#include "r5_texture_streamer.h"
#include "r5_meshlet_culler.h"
#include "r5_gpu_tree_cull.h"
#include "r5_unified_skin.h"
#include "r5_deferred_decals.h"
#include "r5_gpu_particles.h"
#include "r5_rain_bake.h"
#include "r5_rt_rain.h"
#include "r5_visor_rain.h"
#include "r5_physical_sky.h"
#include "r5_epipolar_shafts.h"
#include "r5_grav_lensing.h"
#include "r5_volumetric_vfx.h"
#include "r5_crt_analog.h"
#include "r5_cloth_sim.h"
#include "r5_dxr.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_allocator.h"
#include "../xrRenderDX12/dx12_pso_cache.h"
#include "../xrRenderDX12/dx12_texture.h"
#include "../xrRenderDX12/dx12_directstorage.h"
#include "../xrRenderDX12/dx12_shadow_recorder.h"
#include "../xrRenderPC_R4/r4_dxc_compiler.h"

#include <atomic>

// Globals owned by non-console TUs not yet linked into R5
float            OLES_SUN_LIMIT_27_01_07 = 180.0f;
u32              svp_stats_pkt_hit = 0;
u32              svp_stats_pkt_miss = 0;
bool             g_svp_defer_detail_clear = false;

// DX12-specific cvars (Master r5_dxr defaults OFF for public release; core RT sub-toggles are pre-armed so enabling r5_dxr works in 1 click)
int ps_r5_debug_layer = 0;
int ps_r5_dred = 0;
int ps_r5_async_compute = 1;
int ps_r5_async_ao_gi = 1;
int ps_r5_mesh_shaders = 1;
int ps_r5_meshlet_zprepass = 1;
int ps_r5_meshlet_twophase = 1;
int ps_r5_enhanced_barriers = 1;
int ps_r5_directstorage = 1;
int ps_r5_directstorage_gdeflate = 1;
int ps_r5_mt_cmdlist = 1;
int ps_r5_dxr = 0;
int ps_r5_dxr_shadows = 1;
int ps_r5_dxr_sun_replace = 1;
int ps_r5_dxr_ao = 0;
int ps_r5_dxr_reflections = 1;
int ps_r5_dxr_gi = 1;
int ps_r5_dxr_gi_replace = 1;
float ps_r5_dxr_gi_boost = 1.0f;
float ps_r5_dxr_gi_bounce = 1.35f;
int ps_r5_dxr_dyn_lights = 1;
int ps_r5_dxr_restir_di = 1;
int ps_r5_dxr_restir_spatial = 3;
int ps_r5_dxr_dynamic_tlas = 1;
int ps_r5_dxr_quality = 1;
int ps_r5_gpu_driven_gbuf = 1;
int ps_r5_gpu_trees = 1;
int ps_r5_gpu_trees_hiz = 1;
int ps_r5_unified_skin = 1;
int ps_r5_dlss_rr = 0;
int ps_r5_dlss_fg = 0;
int ps_r5_fsr_fg = 0;
int ps_r5_fg_pip_mode = 0;
int ps_r_fg_laser_fill = 1;
int ps_r5_transient_aliasing = 1;
int ps_r5_dxc_compute = 1;
int ps_r5_clustered_deferred = 1;
int ps_r5_deferred_decals = 1;
int ps_r5_gpu_particles = 1;
int ps_r5_gpu_particles_max = 65536;
int ps_r5_gpu_particles_collide = 1;
int ps_r5_rt_rain = 1;
int ps_r5_rt_rain_drops = 32768;
int ps_r5_rt_rain_puddles = 2;
int ps_r5_rt_rain_runoff = 1;
int ps_r5_rt_rain_ripples = 1;
int ps_r5_rt_rain_shelter_dxr = 0;
int ps_r5_rt_rain_visor_sim = 0;
int ps_r5_froxel_rt_shadows = 1;
int ps_r5_world_thermals = 1;
int ps_r5_sky_mode = 1;
int ps_r5_sky_wfx_mode = 0;
int ps_r5_sky_bake_faces = 1;
int ps_r5_clouds_res = 0;
int ps_r5_clouds_quality = 1;
float ps_r5_clouds_coverage = -1.0f;
float ps_r5_clouds_altitude = 1200.0f;
float ps_r5_clouds_speed = 1.0f;
int ps_r5_cloud_shadows = 1;
float ps_r5_cloud_shadow_strength = 0.78f;
float ps_r5_cloud_shadow_extent = 2048.0f;
int ps_r5_weather_fronts = 1;
int ps_r5_sunshafts_mode = 3;
int ps_r5_sunshafts_quality = 1;
float ps_r5_sunshafts_intensity = 1.0f;
float ps_r5_sunshafts_density = 1.0f;
int ps_r5_grav_lensing = 1;
int ps_r5_anomaly_lens_steps = 24;
float ps_r5_grav_lensing_strength = 1.0f;
float ps_r5_grav_lensing_chroma = 1.0f;
int ps_r5_vfx_volumetric_mode = 1;
int ps_r5_volumetric_explosions = 1;
int ps_r5_volumetric_fire = 1;
int ps_r5_brush_fire = 1;
float ps_r5_brush_fire_quench = 1.0f;
int ps_r5_vfx_legacy_fire_heuristic = 0;
int ps_r5_pda_crt_glitch = 1;
float ps_r5_crt_intensity = 1.0f;
float ps_r5_crt_curvature = 0.35f;
float ps_r5_crt_scanlines = 0.35f;
int ps_r5_cloth_sim = 0;
float ps_r5_cloth_max_dist = 35.0f;
int ps_r5_cloth_max_actors = 16;

namespace
{
	class CCC_R5Info final : public IConsole_Command
	{
	public:
		CCC_R5Info(LPCSTR N) : IConsole_Command(N) { bEmptyArgsHandled = TRUE; }
		void Execute(LPCSTR /*args*/) override
		{
			auto& dev = xrDX12::CDx12Device::Instance();
			const auto& caps = dev.GetCaps();
			uint64_t used = 0, budget = 0;
			dev.QueryVramBudget(used, budget);
			uint64_t maLive = 0, maReserved = 0;
			xrDX12::CDx12Allocator::Instance().GetOwnUsage(maLive, maReserved);

			uint64_t trPhys = 0, trLogi = 0, trSaved = 0;
			xrDX12::CDx12TransientHeap::GetGlobalStats(trPhys, trLogi, trSaved);
			const auto& bStats = dev.GetDirectBarrierBatcher().GetLastFrameStats();
			u32 tsTracked = 0, tsPromoted = 0, tsCopyUploads = 0;
			u64 tsResBytes = 0, tsSavedBytes = 0;
			CTextureStreamerDX12::Instance().GetTelemetry(tsTracked, tsPromoted, tsCopyUploads, tsResBytes, tsSavedBytes);

			bool dsAvail = false;
			uint32_t dsFileReqs = 0, dsMemReqs = 0, dsGDeflateReqs = 0;
			uint64_t dsFileBytes = 0, dsMemBytes = 0, dsGDeflateCompBytes = 0, dsGDeflateUncompBytes = 0;
			auto& ds = xrDX12::CDx12DirectStorage::Instance();
			ds.GetTelemetry(dsAvail, dsFileReqs, dsMemReqs, dsFileBytes, dsMemBytes);
			ds.GetGDeflateTelemetry(dsGDeflateReqs, dsGDeflateCompBytes, dsGDeflateUncompBytes);

			bool dxrReady = false;
			u32 dxrTris = 0, dxrShDisp = 0, dxrAoDisp = 0, dxrReflDisp = 0, dxrGiDisp = 0;
			u32 dxrSharcDisp = 0, dxrDynLDisp = 0, dxrRestirDisp = 0, dxrDynInsts = 0, dxrMatCount = 0;
			uint64_t dxrBytes = 0;
			CDxrManagerDX12::Instance().GetTelemetry(
				dxrReady, dxrTris, dxrBytes, dxrShDisp, dxrAoDisp, &dxrReflDisp, &dxrGiDisp,
				&dxrSharcDisp, &dxrDynLDisp, &dxrDynInsts, &dxrMatCount, &dxrRestirDisp);

			u32 mCs = 0, mHw = 0, mVis = 0, mHwDisp = 0, mHwZPreDisp = 0, mHwTwoPhaseDisp = 0;
			u32 mIndBatches = 0, mIndMerged = 0;
			bool mHwReady = false;
			CMeshletManagerDX12::Instance().GetTelemetry(
				mCs, mHw, mVis, mHwReady, mHwDisp, &mIndBatches, &mIndMerged, &mHwZPreDisp, &mHwTwoPhaseDisp);

			Msg("* [DX12 R5] GPU: %s", caps.adapterName);
			Msg("* [DX12 R5] Resolution: %ux%u | BackBuffers: %u | Tearing: %d | HDR10: %s (Capable=%d)",
				dev.GetWidth(), dev.GetHeight(), xrDX12::kMaxFramesInFlight, int(caps.supportsTearing),
				dev.IsHdr10Active() ? "ACTIVE" : "SDR", int(dev.IsHdr10Supported()));
			Msg("* [DX12 R5] Caps: SM6.6=%d EnhancedBarriers=%d MeshShaders=%d SamplerFeedback=%d DXR1.1=%d DirectStorage=%d HeapTier2=%d FP16=%d WaveOps=%d(%u..%u)",
				int(caps.supportsShaderModel66), int(caps.supportsEnhancedBarrier),
				int(caps.supportsMeshShaders), int(caps.supportsSamplerFeedback),
				int(caps.supportsRaytracing11), int(dsAvail),
				int(caps.supportsHeapTier2), int(caps.supportsNative16BitOps),
				int(caps.supportsWaveOps), caps.waveLaneCountMin, caps.waveLaneCountMax);
			Msg("* [DX12 R5] VRAM: %.1f / %.1f MB | D3D12MA: %.1f MB live, %.1f MB reserved | Outside: %.1f MB | TransientHeap: %.1f MB phys / %.1f MB logical (saved %.1f MB) | Textures: %u",
				double(used) / (1024.0 * 1024.0), double(budget) / (1024.0 * 1024.0),
				double(maLive) / (1024.0 * 1024.0), double(maReserved) / (1024.0 * 1024.0),
				double(used > maReserved ? used - maReserved : 0) / (1024.0 * 1024.0),
				double(trPhys) / (1024.0 * 1024.0), double(trLogi) / (1024.0 * 1024.0), double(trSaved) / (1024.0 * 1024.0),
				xrDX12::CDx12TextureManager::Instance().GetLoadedCount());
			Msg("* [DX12 R5] Descriptors: %u/%u | PSOs: %uG/%uC/%uM | Barriers/frame: %u queued (%u coalesced, %u flushes, Enhanced=%s)",
				dev.GetSrvUavHeap().GetAllocatedCount(), dev.GetSrvUavHeap().GetPersistentCapacity(),
				xrDX12::CDx12PsoCache::Instance().GetCachedGraphicsCount(),
				xrDX12::CDx12PsoCache::Instance().GetCachedComputeCount(),
				xrDX12::CDx12PsoCache::Instance().GetCachedMeshShaderCount(),
				bStats.barriersQueued, bStats.barriersCoalesced, bStats.flushCalls,
				dev.IsEnhancedBarriersActive() ? "ON" : "LEGACY");
			uint32_t shWorkers = 0, shDraws = 0, shPrims = 0;
			xrDX12::CDx12ShadowRecorder::GetLastFrameTelemetry(shWorkers, shDraws, shPrims);
			Msg("* [DX12 R5] AsyncCompute: %s (%u dispatches/frame) | MT CmdLists: %s (%u worker lists/frame, shadowMT=%u lists / %u draws)",
				dev.IsAsyncComputeAvailable() ? "ACTIVE" : "OFF", dev.GetLastFrameAsyncDispatches(),
				(ps_r5_mt_cmdlist != 0) ? "ON" : "OFF", dev.GetLastFrameMtWorkerLists(), shWorkers, shDraws);
			Msg("* [DX12 R5] TexStream: %u tracked (%u full, %u uploads, saved %.1f MB) | DirectStorage: %s (%u file %.1fMB, %u mem %.1fMB | GDeflate=%s/%s %s: %u reqs %.1f->%.1fMB)",
				tsTracked, tsPromoted, tsCopyUploads, double(tsSavedBytes) / (1024.0 * 1024.0),
				(dsAvail && ps_r5_directstorage) ? "ACTIVE" : "OFF",
				dsFileReqs, double(dsFileBytes) / (1024.0 * 1024.0),
				dsMemReqs, double(dsMemBytes) / (1024.0 * 1024.0),
				ds.GetGDeflateModeString(), ds.GetGDeflateQueueTypeString(),
				(ds.IsGDeflateSupported() && ps_r5_directstorage && ps_r5_directstorage_gdeflate) ? "ON" : "OFF",
				dsGDeflateReqs,
				double(dsGDeflateCompBytes) / (1024.0 * 1024.0),
				double(dsGDeflateUncompBytes) / (1024.0 * 1024.0));
			const bool restirOn = (dxrReady && ps_r5_dxr && ps_r5_dxr_dyn_lights && ps_r5_dxr_restir_di &&
				CDxrManagerDX12::Instance().IsReSTIRReady());
			Msg("* [DX12 R5] DXR 1.1: %s (%u tris, %u mats, %.1f MB, sh=%u ao=%u refl=%u gi=%u sharc=%u dynL=%u restir=%s(%u) dynInst=%u)",
				(dxrReady && ps_r5_dxr) ? "ACTIVE" : "OFF", dxrTris, dxrMatCount, double(dxrBytes) / (1024.0 * 1024.0),
				dxrShDisp, dxrAoDisp, dxrReflDisp, dxrGiDisp, dxrSharcDisp, dxrDynLDisp,
				restirOn ? "ON" : "OFF", dxrRestirDisp, dxrDynInsts);
			const bool zpreOn = (ps_r4_native_graphics && ps_r4_meshlets && ps_r5_mesh_shaders && ps_r5_meshlet_zprepass && mHwReady);
			const bool twoPhaseOn = (zpreOn && ps_r5_meshlet_twophase && CMeshletManagerDX12::Instance().IsTwoPhaseReady());
			Msg("* [DX12 R5] Meshlets: %u CS / %u HW AS+MS (%u visuals, HW_MS=%s, shDisp=%u, zpreDisp=%u, twoPhase=%s(%u), ZPrepass=%s, GPU_MultiDraw=%s batches=%u merged=%u)",
				mCs, mHw, mVis, mHwReady ? "READY" : "CS_FALLBACK", mHwDisp, mHwZPreDisp,
				twoPhaseOn ? "ON" : "OFF", mHwTwoPhaseDisp,
				zpreOn ? "ON" : "OFF",
				ps_r5_gpu_driven_gbuf ? "ON" : "OFF", mIndBatches, mIndMerged);
			u32 tArch = 0, tInst = 0, tVsOk = 0, tVsFb = 0, tBatches = 0, tMerged = 0;
			CGpuTreeCuller::Instance().GetTelemetry(tArch, tInst, tVsOk, tVsFb, tBatches, tMerged);
			Msg("* [DX12 R5] GpuTrees: %s (HiZ=%s, arch=%u, instances=%u, instVS=%u ok/%u fallback, batches=%u, merged=%u)",
				ps_r5_gpu_trees ? "ON" : "OFF", ps_r5_gpu_trees_hiz ? "ON" : "OFF",
				tArch, tInst, tVsOk, tVsFb, tBatches, tMerged);
			bool usReady = false;
			u32 usSlots = 0, usDisp = 0, usSkip = 0, usDraws = 0, usVsOk = 0, usVsFb = 0, usHiBone = 0;
			CUnifiedSkinManager::Instance().GetTelemetry(usReady, usSlots, usDisp, usSkip, usDraws, usVsOk, usVsFb, usHiBone);
			Msg("* [DX12 R5] UnifiedSkin: %s (CS=%s, slots=%u/%u, dispatches=%u, skipped=%u, draws=%u, hiBone=%u, passVS=%u ok/%u fallback)",
				ps_r5_unified_skin ? "ON" : "OFF", usReady ? "READY" : "OFF",
				usSlots, CUnifiedSkinManager::kMaxUnifiedSkins, usDisp, usSkip, usDraws, usHiBone, usVsOk, usVsFb);
			Msg("* [DX12 R5] Upscalers: NVIDIA DLSS-RR=%s DLSS-G=%s | AMD FSR: %s (FG=%s) | DXC SM 6.6: %s (%s)",
				CStreamlineManager::Instance().IsDlssRRActive() ? "ACTIVE" : (CStreamlineManager::Instance().IsDlssRRSupported() ? "READY" : "OFF"),
				CStreamlineManager::Instance().IsDlssGActive() ? "ACTIVE" : (CStreamlineManager::Instance().IsDlssGSupported() ? "READY" : "OFF"),
				CFsr3Manager::Instance().GetActiveUpscalerVersion(),
				CFsr3Manager::Instance().IsFrameGenActive() ? "ACTIVE" : (CFsr3Manager::Instance().IsFrameGenSupported() ? "READY" : "OFF"),
				xrShaderCompiler::IsDxcAvailable() ? "READY" : "UNAVAILABLE",
				xrShaderCompiler::GetLoadedDxcPath() ? xrShaderCompiler::GetLoadedDxcPath() : "none");
			bool clReady = false;
			u32 clTotal = 0, clDeferred = 0, clDispatches = 0;
			float clZFar = 0.0f;
			if (RImplementation.TargetMain && RImplementation.TargetMain->m_native_lighting)
				RImplementation.TargetMain->m_native_lighting->GetTelemetry(clReady, clTotal, clDeferred, clDispatches, clZFar);
			Msg("* [DX12 R5] ClusteredDeferred: %s (shader=%s, lights=%u deferred/%u clustered, zFar=%.0fm, dispatches=%u)",
				(ps_r4_native_graphics && ps_r4_clustered_lights && ps_r5_clustered_deferred) ? "ON" : "OFF",
				clReady ? "READY" : "OFF", clDeferred, clTotal, clZFar, clDispatches);
			bool ddEnabled = false, ddReady = false, ddTypedUav = false;
			u32 ddActive = 0, ddDispatches = 0;
			CDeferredDecalsDX12::Instance().GetTelemetry(ddEnabled, ddReady, ddTypedUav, ddActive, ddDispatches);
			Msg("* [DX12 R5] DeferredDecals: %s (active=%u/%u, typedUAV=%d, shader=%s, dispatches=%u)",
				ddEnabled ? "ON" : "OFF", ddActive, CDeferredDecalsDX12::MAX_DEFERRED_DECALS,
				int(ddTypedUav), ddReady ? "READY" : "LAZY", ddDispatches);
			bool gpEnabled = false, gpReady = false, gpCollide = false;
			u32 gpCap = 0, gpLast = 0, gpSim = 0, gpDraws = 0;
			u64 gpTotal = 0;
			CGpuParticlesDX12::Instance().GetTelemetry(gpEnabled, gpReady, gpCap, gpCollide, gpLast, gpTotal, gpSim, gpDraws);
			Msg("* [DX12 R5] GpuParticles: %s (cap=%u, collide=%s, shader=%s, spawnedLast=%u, spawnedTotal=%llu, sim=%u, draws=%u)",
				gpEnabled ? "ON" : "OFF", gpCap, gpCollide ? "ON" : "OFF",
				gpReady ? "READY" : "LAZY", gpLast, gpTotal, gpSim, gpDraws);
			bool rbReady = false, rbBaking = false, rbCacheHit = false;
			u32 rbW = 0, rbH = 0, rbRoofs = 0, rbMs = 0;
			float rbCell = 0.0f;
			CRainBakeManagerDX12::Instance().GetTelemetry(rbReady, rbBaking, rbCacheHit, rbW, rbH, rbCell, rbRoofs, rbMs);
			Msg("* [DX12 R5] RainBake: %s (%ux%u h=%.2fm, roofEdges=%u, %s, %u ms)",
				rbReady ? "READY" : (rbBaking ? "BAKING" : "IDLE"),
				rbW, rbH, rbCell, rbRoofs, rbCacheHit ? "cache" : "baked", rbMs);
			bool rrEnabled = false, rrActive = false, rrReady = false, rrAtmos = false;
			u32 rrBudget = 0, rrSim = 0, rrSurf = 0, rrDraws = 0;
			CRainSystemDX12::Instance().GetTelemetry(rrEnabled, rrActive, rrReady, rrAtmos, rrBudget, rrSim, rrSurf, rrDraws);
			Msg("* [DX12 R5] RtRain: %s (active=%d, shader=%s, atmos=%d, drops=%u, puddles=%d, shelterDxr=%d, sim=%u, surf=%u, draws=%u)",
				rrEnabled ? "ON" : "OFF", int(rrActive), rrReady ? "READY" : "LAZY", int(rrAtmos),
				rrBudget, ps_r5_rt_rain_puddles, ps_r5_rt_rain_shelter_dxr, rrSim, rrSurf, rrDraws);
			bool vrEnabled = false, vrActive = false, vrReady = false;
			u32 vrSubsteps = 0, vrPasses = 0;
			float vrWiper = 1.0f;
			CVisorRainDX12::Instance().GetTelemetry(vrEnabled, vrActive, vrReady, vrSubsteps, vrWiper, vrPasses);
			Msg("* [DX12 R5] VisorRain: %s (active=%d, shader=%s, maxDrops=%u, substeps=%u, wiper=%.2f, passes=%u)",
				vrEnabled ? "ON" : "OFF", int(vrActive), vrReady ? "READY" : "LAZY",
				CVisorRainDX12::kMaxVisorDrops, vrSubsteps, vrWiper, vrPasses);
			bool skyActive = false, skyShReady = false, skyCubeReady = false;
			u32 skyCW = 0, skyCH = 0, skyFlips = 0, skyPre = 0;
			float skyCov = 0.0f, skyWfx = 0.0f;
			CR5PhysicalSky::Instance().GetTelemetry(
				skyActive, skyShReady, skyCubeReady, skyCW, skyCH, skyCov, skyWfx, skyFlips, skyPre);
			Msg("* [DX12 R5] PhysicalSky: %s (mode=%d, wfxMode=%d, shader=%s, cubes=%s, clouds=%ux%u, cov=%.2f, wfx=%.2f, flips=%u, pre=%u, cloudSh=%s, fronts=%s)",
				skyActive ? "ACTIVE" : "OFF", ps_r5_sky_mode, ps_r5_sky_wfx_mode,
				skyShReady ? "READY" : "LAZY", skyCubeReady ? "READY" : "INIT",
				skyCW, skyCH, skyCov, skyWfx, skyFlips, skyPre,
				CR5PhysicalSky::Instance().HasCloudShadowsThisFrame() ? "ON" : "OFF",
				(skyActive && ps_r5_weather_fronts != 0) ? "ON" : "OFF");
			bool epiActive = false, epiShReady = false;
			u32 epiSlices = 0, epiSamples = 0, epiDispatches = 0;
			float epiWeight = 0.0f;
			CR5EpipolarShafts::Instance().GetTelemetry(epiActive, epiShReady, epiSlices, epiSamples, epiWeight, epiDispatches);
			Msg("* [DX12 R5] EpipolarShafts: %s (mode=%d, q=%d, shader=%s, grid=%ux%u, w=%.2f, dispatches=%u)",
				epiActive ? "ACTIVE" : (CR5EpipolarShafts::Instance().IsEnabled() ? "IDLE" : "OFF"),
				ps_r5_sunshafts_mode, ps_r5_sunshafts_quality,
				epiShReady ? "READY" : "LAZY", epiSlices, epiSamples, epiWeight, epiDispatches);
			bool glEnabled = false, glShReady = false;
			u32 glVis = 0, glPasses = 0, glFgFill = 0;
			CR5GravLensing::Instance().GetTelemetry(glEnabled, glShReady, glVis, glPasses, glFgFill);
			Msg("* [DX12 R5] GravLensing: %s (steps=%d, str=%.2f, chroma=%.2f, shader=%s, vis=%u, passes=%u) | FgLaserFill=%d (passes=%u)",
				glEnabled ? "ON" : "OFF", ps_r5_anomaly_lens_steps, ps_r5_grav_lensing_strength,
				ps_r5_grav_lensing_chroma, glShReady ? "READY" : "LAZY", glVis, glPasses,
				ps_r_fg_laser_fill, glFgFill);
			bool vfxEnabled = false, vfxShReady = false;
			u32 vfxExp = 0, vfxFire = 0, vfxBrush = 0, vfxSimSlots = 0, vfxPasses = 0;
			CR5VolumetricVfx::Instance().GetTelemetry(
				vfxEnabled, vfxShReady, vfxExp, vfxFire, vfxBrush, vfxSimSlots, vfxPasses);
			Msg("* [DX12 R5] VolumetricVfx: %s (mode=%d, exp=%d, fire=%d, brush=%d quench=%.2f, legacyTag=%d, shader=%s, vis=exp:%u/fire:%u/brush:%u[sim:%u], passes=%u)",
				vfxEnabled ? "ON" : "OFF", ps_r5_vfx_volumetric_mode, ps_r5_volumetric_explosions,
				ps_r5_volumetric_fire, ps_r5_brush_fire, ps_r5_brush_fire_quench, ps_r5_vfx_legacy_fire_heuristic,
				vfxShReady ? "READY" : "LAZY", vfxExp, vfxFire, vfxBrush, vfxSimSlots, vfxPasses);
			bool crtEnabled = false, crtShReady = false, crtScratchValid = false;
			u32 crtScratchW = 0, crtScratchH = 0, crtPasses = 0;
			float crtLastPsy = 0.0f;
			CR5CrtAnalog::Instance().GetTelemetry(
				crtEnabled, crtShReady, crtScratchValid, crtScratchW, crtScratchH, crtLastPsy, crtPasses);
			Msg("* [DX12 R5] CrtAnalog: %s (int=%.2f, curv=%.2f, scan=%.2f, shader=%s, scratch=%s(%ux%u), psy=%.2f, passes=%u)",
				crtEnabled ? "ON" : "OFF", ps_r5_crt_intensity, ps_r5_crt_curvature, ps_r5_crt_scanlines,
				crtShReady ? "READY" : "LAZY", crtScratchValid ? "ALLOC" : "NONE",
				crtScratchW, crtScratchH, crtLastPsy, crtPasses);
			bool clSimOn = false, clShReady = false;
			u32 clAllow = 0, clActors = 0, clVerts = 0, clCaps = 0, clUniP = 0, clDxrP = 0;
			CR5ClothSim::Instance().GetTelemetry(clSimOn, clShReady, clAllow, clActors, clVerts, clCaps, clUniP, clDxrP);
			Msg("* [DX12 R5] ClothSim: %s (shader=%s, allowlist=%u, actors=%u/%d, verts=%u, capsules=%u, dist=%.0fm, uniPatch=%u, dxrPatch=%u)",
				clSimOn ? "ON" : "OFF", clShReady ? "READY" : "LAZY",
				clAllow, clActors, ps_r5_cloth_max_actors, clVerts, clCaps,
				ps_r5_cloth_max_dist, clUniP, clDxrP);
		}
	};

	class CCC_R5MemDump final : public IConsole_Command
	{
	public:
		CCC_R5MemDump(LPCSTR N) : IConsole_Command(N) { bEmptyArgsHandled = TRUE; }
		void Execute(LPCSTR /*args*/) override
		{
			string_path path;
			FS.update_path(path, "$logs$", "dx12_memory.json");
			if (xrDX12::CDx12Allocator::Instance().DumpAllocations(path))
				Msg("* [DX12 R5] Wrote video memory report to %s", path);
			else
				Msg("! [DX12 R5] Could not write video memory report to %s", path);
		}
	};

	class CCC_R5DxcTest final : public IConsole_Command
	{
	public:
		CCC_R5DxcTest(LPCSTR N) : IConsole_Command(N) { bEmptyArgsHandled = TRUE; }
		void Execute(LPCSTR /*args*/) override
		{
			xrShaderCompiler::RunValidationSuite();
		}
	};

	class CCC_R5GpuParticlesTest final : public IConsole_Command
	{
	public:
		CCC_R5GpuParticlesTest(LPCSTR N) : IConsole_Command(N) { bEmptyArgsHandled = TRUE; }
		void Execute(LPCSTR args) override
		{
			int count = 1024;
			int mode = 0;
			if (args && args[0])
				sscanf_s(args, "%d %d", &count, &mode);
			count = std::clamp(count, 1, int(CGpuParticlesDX12::kMaxSpawnsPerFrame));
			mode = std::clamp(mode, 0, 3);

			Fvector origin;
			origin.mad(Device.vCameraPosition, Device.vCameraDirection, 4.0f);
			CGpuParticlesDX12::Instance().SpawnTestBurst(origin, u32(count), u32(mode));

			static const char* const kModeNames[4] = { "embers", "sparks", "smoke", "vortex" };
			Msg("* [DX12 GpuParticles] Spawned test burst: count=%d mode=%d (%s) at (%.1f, %.1f, %.1f)",
				count, mode, kModeNames[mode], origin.x, origin.y, origin.z);
		}
	};
	class CCC_R5RtRainRebake final : public IConsole_Command
	{
	public:
		CCC_R5RtRainRebake(LPCSTR N) : IConsole_Command(N) { bEmptyArgsHandled = TRUE; }
		void Execute(LPCSTR /*args*/) override
		{
			CRainBakeManagerDX12::Instance().ForceRebakeCurrentLevel();
		}
	};

	class CCC_R5ClothReload final : public IConsole_Command
	{
	public:
		CCC_R5ClothReload(LPCSTR N) : IConsole_Command(N) { bEmptyArgsHandled = TRUE; }
		void Execute(LPCSTR /*args*/) override
		{
			CR5ClothSim::Instance().ReloadAllowlist();
			Msg("* [DX12 ClothSim] Reloaded configs/cloth_sim/*.ltx allowlist.");
		}
	};
}

void xrRenderR5_initconsole()
{
	static bool s_inited = false;
	if (s_inited)
		return;
	s_inited = true;

	// Register the complete canonical X-Ray / Anomaly / Native / ShaderBus cvar set
	xrRender_initconsole();

	// Register DX12-specific diagnostics & toggles
	CMD1(CCC_R5Info, "r5_info");
	CMD1(CCC_R5MemDump, "r5_mem_dump");
	CMD1(CCC_R5DxcTest, "r5_dxc_test");
	CMD1(CCC_R5GpuParticlesTest, "r5_gpu_particles_test");
	CMD1(CCC_R5RtRainRebake, "r5_rt_rain_rebake");
	CMD1(CCC_R5ClothReload, "r5_cloth_reload");
	CMD4(CCC_Integer, "r5_dred", &ps_r5_dred, 0, 1);
	CMD4(CCC_Integer, "r5_async_compute", &ps_r5_async_compute, 0, 1);
	CMD4(CCC_Integer, "r5_async_ao_gi", &ps_r5_async_ao_gi, 0, 1);
	CMD4(CCC_Integer, "r5_mesh_shaders", &ps_r5_mesh_shaders, 0, 1);
	CMD4(CCC_Integer, "r5_meshlet_zprepass", &ps_r5_meshlet_zprepass, 0, 1);
	CMD4(CCC_Integer, "r5_meshlet_twophase", &ps_r5_meshlet_twophase, 0, 1);
	CMD4(CCC_Integer, "r5_enhanced_barriers", &ps_r5_enhanced_barriers, 0, 1);
	CMD4(CCC_Integer, "r5_directstorage", &ps_r5_directstorage, 0, 1);
	CMD4(CCC_Integer, "r5_directstorage_gdeflate", &ps_r5_directstorage_gdeflate, 0, 1);
	CMD4(CCC_Integer, "r5_mt_cmdlist", &ps_r5_mt_cmdlist, 0, 1);
	CMD4(CCC_Integer, "r5_dxr", &ps_r5_dxr, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_shadows", &ps_r5_dxr_shadows, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_sun_replace", &ps_r5_dxr_sun_replace, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_ao", &ps_r5_dxr_ao, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_reflections", &ps_r5_dxr_reflections, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_gi", &ps_r5_dxr_gi, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_gi_replace", &ps_r5_dxr_gi_replace, 0, 1);
	CMD4(CCC_Float, "r5_dxr_gi_boost", &ps_r5_dxr_gi_boost, 0.25f, 3.0f);
	CMD4(CCC_Float, "r5_dxr_gi_bounce", &ps_r5_dxr_gi_bounce, 0.25f, 3.0f);
	CMD4(CCC_Integer, "r5_dxr_dyn_lights", &ps_r5_dxr_dyn_lights, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_restir_di", &ps_r5_dxr_restir_di, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_restir_spatial", &ps_r5_dxr_restir_spatial, 0, 5);
	CMD4(CCC_Integer, "r5_dxr_dynamic_tlas", &ps_r5_dxr_dynamic_tlas, 0, 1);
	CMD4(CCC_Integer, "r5_dxr_quality", &ps_r5_dxr_quality, 0, 2);
	CMD4(CCC_Integer, "r5_gpu_driven_gbuf", &ps_r5_gpu_driven_gbuf, 0, 1);
	CMD4(CCC_Integer, "r5_gpu_trees", &ps_r5_gpu_trees, 0, 1);
	CMD4(CCC_Integer, "r5_gpu_trees_hiz", &ps_r5_gpu_trees_hiz, 0, 1);
	CMD4(CCC_Integer, "r5_unified_skin", &ps_r5_unified_skin, 0, 1);
	CMD4(CCC_Integer, "r5_dlss_rr", &ps_r5_dlss_rr, 0, 2);
	CMD4(CCC_Integer, "r5_dlss_fg", &ps_r5_dlss_fg, 0, 4);
	CMD4(CCC_Integer, "r5_fsr_fg", &ps_r5_fsr_fg, 0, 1);
	CMD4(CCC_Integer, "r5_fg_pip_mode", &ps_r5_fg_pip_mode, 0, 4);
	CMD4(CCC_Integer, "r_fg_laser_fill", &ps_r_fg_laser_fill, 0, 1);
	CMD4(CCC_Integer, "r5_transient_aliasing", &ps_r5_transient_aliasing, 0, 1);
	CMD4(CCC_Integer, "r5_dxc_compute", &ps_r5_dxc_compute, 0, 1);
	CMD4(CCC_Integer, "r5_clustered_deferred", &ps_r5_clustered_deferred, 0, 1);
	CMD4(CCC_Integer, "r5_deferred_decals", &ps_r5_deferred_decals, 0, 1);
	CMD4(CCC_Integer, "r5_gpu_particles", &ps_r5_gpu_particles, 0, 1);
	CMD4(CCC_Integer, "r5_gpu_particles_max", &ps_r5_gpu_particles_max, 16384, 131072);
	CMD4(CCC_Integer, "r5_gpu_particles_collide", &ps_r5_gpu_particles_collide, 0, 1);
	CMD4(CCC_Integer, "r5_rt_rain", &ps_r5_rt_rain, 0, 1);
	CMD4(CCC_Integer, "r5_rt_rain_drops", &ps_r5_rt_rain_drops, 8192, 65536);
	CMD4(CCC_Integer, "r5_rt_rain_puddles", &ps_r5_rt_rain_puddles, 0, 2);
	CMD4(CCC_Integer, "r5_rt_rain_runoff", &ps_r5_rt_rain_runoff, 0, 1);
	CMD4(CCC_Integer, "r5_rt_rain_ripples", &ps_r5_rt_rain_ripples, 0, 1);
	CMD4(CCC_Integer, "r5_rt_rain_shelter_dxr", &ps_r5_rt_rain_shelter_dxr, 0, 1);
	CMD4(CCC_Integer, "r5_rt_rain_visor_sim", &ps_r5_rt_rain_visor_sim, 0, 1);
	CMD4(CCC_Integer, "r5_froxel_rt_shadows", &ps_r5_froxel_rt_shadows, 0, 1);
	CMD4(CCC_Integer, "r5_world_thermals", &ps_r5_world_thermals, 0, 1);
	CMD4(CCC_Integer, "r5_sky_mode", &ps_r5_sky_mode, 0, 1);
	CMD4(CCC_Integer, "r5_sky_wfx_mode", &ps_r5_sky_wfx_mode, 0, 1);
	CMD4(CCC_Integer, "r5_sky_bake_faces", &ps_r5_sky_bake_faces, 1, 6);
	CMD4(CCC_Integer, "r5_clouds_res", &ps_r5_clouds_res, 0, 1);
	CMD4(CCC_Integer, "r5_clouds_quality", &ps_r5_clouds_quality, 0, 2);
	CMD4(CCC_Float,   "r5_clouds_coverage", &ps_r5_clouds_coverage, -1.0f, 1.0f);
	CMD4(CCC_Float,   "r5_clouds_altitude", &ps_r5_clouds_altitude, 300.0f, 4000.0f);
	CMD4(CCC_Float,   "r5_clouds_speed", &ps_r5_clouds_speed, 0.0f, 4.0f);
	CMD4(CCC_Integer, "r5_cloud_shadows", &ps_r5_cloud_shadows, 0, 1);
	CMD4(CCC_Float,   "r5_cloud_shadow_strength", &ps_r5_cloud_shadow_strength, 0.0f, 1.0f);
	CMD4(CCC_Float,   "r5_cloud_shadow_extent", &ps_r5_cloud_shadow_extent, 512.0f, 4096.0f);
	CMD4(CCC_Integer, "r5_weather_fronts", &ps_r5_weather_fronts, 0, 1);
	CMD4(CCC_Integer, "r5_sunshafts_mode", &ps_r5_sunshafts_mode, 0, 3);
	CMD4(CCC_Integer, "r5_sunshafts_quality", &ps_r5_sunshafts_quality, 0, 2);
	CMD4(CCC_Float,   "r5_sunshafts_intensity", &ps_r5_sunshafts_intensity, 0.0f, 3.0f);
	CMD4(CCC_Float,   "r5_sunshafts_density", &ps_r5_sunshafts_density, 0.0f, 3.0f);
	CMD4(CCC_Integer, "r5_grav_lensing", &ps_r5_grav_lensing, 0, 1);
	CMD4(CCC_Integer, "r5_anomaly_lens_steps", &ps_r5_anomaly_lens_steps, 16, 32);
	CMD4(CCC_Float,   "r5_grav_lensing_strength", &ps_r5_grav_lensing_strength, 0.25f, 2.5f);
	CMD4(CCC_Float,   "r5_grav_lensing_chroma", &ps_r5_grav_lensing_chroma, 0.0f, 2.0f);
	CMD4(CCC_Integer, "r5_vfx_volumetric_mode", &ps_r5_vfx_volumetric_mode, 0, 2);
	CMD4(CCC_Integer, "r5_volumetric_explosions", &ps_r5_volumetric_explosions, 0, 2);
	CMD4(CCC_Integer, "r5_volumetric_fire", &ps_r5_volumetric_fire, 0, 1);
	CMD4(CCC_Integer, "r5_brush_fire", &ps_r5_brush_fire, 0, 1);
	CMD4(CCC_Float,   "r5_brush_fire_quench", &ps_r5_brush_fire_quench, 0.0f, 4.0f);
	CMD4(CCC_Integer, "r5_vfx_legacy_fire_heuristic", &ps_r5_vfx_legacy_fire_heuristic, 0, 1);
	CMD4(CCC_Integer, "r5_pda_crt_glitch", &ps_r5_pda_crt_glitch, 0, 1);
	CMD4(CCC_Float,   "r5_crt_intensity", &ps_r5_crt_intensity, 0.0f, 2.0f);
	CMD4(CCC_Float,   "r5_crt_curvature", &ps_r5_crt_curvature, 0.0f, 1.0f);
	CMD4(CCC_Float,   "r5_crt_scanlines", &ps_r5_crt_scanlines, 0.0f, 1.0f);
	CMD4(CCC_Integer, "r5_cloth_sim", &ps_r5_cloth_sim, 0, 1);
	CMD4(CCC_Float,   "r5_cloth_max_dist", &ps_r5_cloth_max_dist, 5.0f, 100.0f);
	CMD4(CCC_Integer, "r5_cloth_max_actors", &ps_r5_cloth_max_actors, 1, 16);
}
