#pragma once

#include "r5_native_common.h"
#include "r5_dxr.h"

#include <atomic>
#include <mutex>
#include <vector>

// ============================================================================
// Real-Time 3D Eulerian GPU Fluid Fire Simulation (CNativeFluidFire — DX12 R5)
// ============================================================================
// Simulates physical fire in GPU-resident 3D textures (SM 6.6 bindless + SM 5.0):
//   - Staggered MAC velocity grid (compact dx divergence/gradient, zero checkerboard)
//   - MacCormack advection for velocity, temperature, fuel, oxygen & soot
//   - Voxelized solid obstacles from CDB level geometry (R8_UNORM solidTex)
//   - Wall-sheltered wind & stateful per-fire fuel moisture (overhead shelter + drying)
//   - Post-advection oxygen-limited combustion & zero-lag thermal expansion
//   - Boussinesq buoyancy, Fedkiw vorticity confinement, Red-Black SOR projection
//   - Radiative (Stefan-Boltzmann T^4) & convective cooling
//   - Pressurized directional gas jet mode with premixed blue chemiluminescence core
//   - CIE 1931 Rec.709 Planck blackbody soot ray marching & [0,1) SDR rolloff
//   - Deterministic fixed-timestep simulation (up to 90 Hz on High: 80x144x80)
//   - Surgical DX12 AsyncCompute chaining (m_asyncFluidFireFence) & DXR bounce GI
// ============================================================================

class CNativeFluidFire
{
public:
	static constexpr u32 MAX_SLOTS = 4;

	CNativeFluidFire() = default;
	~CNativeFluidFire() { Destroy(); }

	void Destroy();
	void ResetSimulation();

	bool IsReady() const { return m_shadersReady && m_gridW > 0; }
	bool HasVisibleVolumes() const { return m_activeSlotCount > 0; }

	// Thread-safe submission from Game Thread (CZoneCampfire::shedule_Update).
	// Returns true when this emitter is actively owned by a GPU slot and replacement mode is on.
	bool SubmitEmitter(u64 emitterId, const Fvector& worldPos, float radius, float intensity, u32 flags);
	// Submit a directional pressurized gas jet (FLUID_FLAG_JET = 2u).
	bool SubmitJetEmitter(u64 emitterId, const Fvector& worldPos, const Fvector& jetDir,
		float nozzleRadius, float nozzleSpeed, float intensity);
	void RemoveEmitter(u64 emitterId);
	void PushShockwave(const Fvector& worldPos, float maxRadius, float strength);

	// CPU-only per-frame slot assignment, moisture integration, shelter probing & RT-safe env capture.
	// Safe to call before PackNativeClusterAndDxrLights_R5 so DXR firelight bounce has 0-frame latency.
	void PrepareFrame(const SR5ViewContext& vc);

	// DXR 1.1 multi-bounce GI & soft area-light shadow coupling:
	// Widens area-light sourceRadius for campfires and prioritizes upper-plume bounce radiance in SHARC GI.
	bool OwnsEmitterAt(const Fvector& worldPos) const;
	bool TryMatchCampfireAreaRadius(const Fvector& lightPos, float& outRadius) const;
	void AppendDxrFireLights(std::vector<CDxrManagerDX12::SDxrWorldLightGPU>& outLights) const;

	// Prepare GPU textures, clear/voxelize newly assigned slots, and transition to COMMON for AsyncCompute chaining.
	// Returns true when there is async compute work to execute on asyncCmd.
	bool PrepareAsyncSimulation(ID3D12GraphicsCommandList* directCmd, const SR5ViewContext& vc);

	// Step all active 3D fluid fire grids on the GPU (either on shared asyncCmd or Direct queue when nullptr).
	void DispatchSimulation(const SR5ViewContext& vc, ID3D12GraphicsCommandList* asyncCmd = nullptr);

	// Composite all visible 3D fluid fire volumes via volumetric ray marching (Main & True PIP SVP).
	void RenderToScene(
		xrDX12::CDx12RenderTarget* targetRt,
		xrDX12::CDx12RenderTarget* posRt,
		xrDX12::CDx12RenderTarget* tonemapRt,
		u32 width, u32 height,
		const Fmatrix& invViewProj,
		const Fmatrix& viewProj,
		const Fvector& camPos,
		const Fvector& camDir,
		xrDX12::CDx12RenderTarget* flameMaskRt);

private:
	// Layout MUST match gamedata/shaders/r3/fluid_fire_common.hlsli (cbuffer FluidFireCB) 1:1
	struct alignas(16) SFluidFireCB
	{
		Fmatrix  mInvViewProj;
		Fmatrix  mViewProj;

		Fvector4 vGridDim;
		Fvector4 vInvGridDim;
		Fvector4 vBoxMin;
		Fvector4 vBoxMax;

		Fvector4 vSimParams;
		Fvector4 vCombustParams;
		Fvector4 vWindRain;
		Fvector4 vPassParams;

		Fvector4 vCameraPos;
		Fvector4 vCameraDir;
		Fvector4 vScreenParams;
		Fvector4 vRenderParams;

		Fvector4 vAmbientSun;
		Fvector4 vDisturbPos;

		Fvector4 vJetParams;
		Fvector4 vExtraParams;
	};

	struct SSubmittedEmitter
	{
		u64     id = 0;
		Fvector worldPos{ 0.f, 0.f, 0.f };
		Fvector jetDir{ 1.f, 0.f, 0.f };
		float   radius = 0.28f;
		float   jetSpeed = 0.0f;
		float   intensity = 1.0f;
		u32     flags = 0;
		float   lastSubmitTime = 0.0f;
	};

	struct SShockwaveEvent
	{
		Fvector worldPos{ 0.f, 0.f, 0.f };
		float   maxRadius = 10.0f;
		float   strength = 0.0f;
		float   age = 0.0f;
		bool    active = false;
	};

	struct SFluidSlot
	{
		u64     emitterId = 0;
		Fvector worldPos{ 0.f, 0.f, 0.f };
		Fvector jetDir{ 1.f, 0.f, 0.f };
		Fvector boxMin{ 0.f, 0.f, 0.f };
		Fvector boxMax{ 0.f, 0.f, 0.f };
		float   radius = 0.28f;
		float   jetSpeed = 0.0f;
		float   intensity = 0.0f;
		float   distanceFade = 1.0f;
		float   distSq = 0.0f;
		float   simAccum = 0.0f;
		float   simTime = 0.0f;
		float   stepDt = 1.0f / 90.0f;
		float   seed = 0.0f;
		float   fuelMoisture = 0.0f;
		float   skyExposure = 1.0f;
		float   windShelter = 1.0f;
		float   envProbeTimer = 0.0f;
		float   barrelWallRadius = 0.0f; // inner radius of a detected drum, 0 = open fire
		bool    barrelProbed = false;
		u32     flags = 0;
		u32     velCur = 0;
		u32     scalarCur = 0;
		bool    active = false;
		bool    needsClear = true;
		bool    needsVoxelize = true;
		bool    resourcesAllocated = false;

		xrDX12::CDx12NativeTexture3D velTex[2];
		xrDX12::CDx12NativeTexture3D scalarTex[2];
		xrDX12::CDx12NativeTexture3D pressureTex;
		xrDX12::CDx12NativeTexture3D solidTex;

		void DestroyTextures()
		{
			velTex[0].Destroy();
			velTex[1].Destroy();
			scalarTex[0].Destroy();
			scalarTex[1].Destroy();
			pressureTex.Destroy();
			solidTex.Destroy();
			resourcesAllocated = false;
			needsClear = true;
			needsVoxelize = true;
		}
	};

	bool EnsureShaders();
	bool EnsureQualityResources(int quality);
	bool EnsureSlotTextures(u32 slotIdx);
	void ReleaseVolumeResources();
	void ClearSlotTextures(SFluidSlot& slot, ID3D12GraphicsCommandList* cmd);
	void UploadSlotSolidVoxels(SFluidSlot& slot, ID3D12GraphicsCommandList* cmd);
	void StepSlotSubstep(SFluidSlot& slot, SFluidFireCB& cb, u32 pressureIters, ID3D12GraphicsCommandList* execCmd);

	bool m_initAttempted = false;
	bool m_shadersReady = false;
	int  m_currentQuality = -1;

	u32   m_gridW = 0, m_gridH = 0, m_gridD = 0;
	float m_voxelSize = 0.015f;
	float m_simHz = 90.0f;
	u32   m_pressureIters = 16;
	u32   m_raymarchSteps = 152;
	u32   m_activeSlotCount = 0;
	u32   m_frameCounter = 0;
	u32   m_preparedFrameId = u32(-1);
	u32   m_slotSubsteps[MAX_SLOTS]{};
	u32   m_totalSubsteps = 0;
	bool  m_anyNeedsPrep = false;
	float m_preparedTimeSec = 0.0f;
	Fvector m_cachedWorldWind{ 0.f, 0.f, 0.f };
	float   m_cachedRainDensity = 0.0f;
	Fvector m_cachedSmokeAmbient{ 0.14f, 0.15f, 0.18f };
	SShockwaveEvent m_frameShock{};
	std::vector<u8> m_voxelScratch;

	// Thread-safe emitter & shockwave ingestion from Game Thread
	std::mutex m_emitterMtx;
	std::vector<SSubmittedEmitter> m_submittedEmitters;
	u64 m_ownedIds[MAX_SLOTS]{};
	u32 m_ownedCount = 0;
	std::atomic<bool> m_readyAtomic{ false };
	SShockwaveEvent m_shockwave{};

	SFluidSlot m_slots[MAX_SLOTS];

	// Shared scratch 3D textures (allocated once, reused across all slots)
	xrDX12::CDx12NativeTexture3D m_phiHatTex;
	xrDX12::CDx12NativeTexture3D m_phiHat2Tex;
	xrDX12::CDx12NativeTexture3D m_curlTex;
	xrDX12::CDx12NativeTexture3D m_divergenceTex;

	// Compute & Raymarch shader modules
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSources;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csVorticity;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csConfinement;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csAdvectSL;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csMacCormack;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csDivergence;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csPressureRB;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csProject;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsRaymarch;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psRaymarch;
};
