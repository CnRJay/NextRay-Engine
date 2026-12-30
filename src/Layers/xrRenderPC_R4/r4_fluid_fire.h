#pragma once

#include <atomic>
#include <mutex>
#include <vector>

// ============================================================================
// Real-Time 3D Eulerian GPU Fluid Fire Simulation (CNativeFluidFire — DX11 R4)
// ============================================================================
// Shares the exact same HLSL SM 5.0 compute & volumetric raymarch shaders as
// DX12 R5 (gamedata/shaders/r3/fluid_fire_*.cs/.vs/.ps):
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

	// Step all active 3D fluid fire grids on the GPU (decoupled fixed-timestep substeps).
	void UpdateSimulation(const Fvector& camPos, float frameDt);

	// Composite all visible 3D fluid fire volumes via volumetric ray marching (Main & True PIP SVP).
	void RenderToScene(
		ID3D11RenderTargetView* targetRtv,
		ID3D11ShaderResourceView* posSrv,
		ID3D11ShaderResourceView* tonemapSrv,
		u32 width, u32 height,
		bool msaa,
		bool isFp16Target,
		const Fmatrix& invViewProj,
		const Fmatrix& viewProj,
		const Fvector& camPos,
		const Fvector& camDir,
		bool writeFlameMask);

	// Flame coverage written by the last RenderToScene(writeFlameMask), null if nothing was drawn.
	ID3D11ShaderResourceView* GetFlameMaskSrv() const { return m_flameMaskValid ? m_flameMaskSrv : nullptr; }

private:
	// Layout MUST match gamedata/shaders/r3/fluid_fire_common.hlsli (cbuffer FluidFireCB : register(b0)) 1:1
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

	struct STex3D
	{
		ID3D11Texture3D*           tex = nullptr;
		ID3D11ShaderResourceView*  srv = nullptr;
		ID3D11UnorderedAccessView* uav = nullptr;

		void Destroy()
		{
			_RELEASE(uav);
			_RELEASE(srv);
			_RELEASE(tex);
		}
		bool IsValid() const { return tex != nullptr && srv != nullptr && uav != nullptr; }
	};

	struct SSrvTex3D
	{
		ID3D11Texture3D*          tex = nullptr;
		ID3D11ShaderResourceView* srv = nullptr;

		void Destroy()
		{
			_RELEASE(srv);
			_RELEASE(tex);
		}
		bool IsValid() const { return tex != nullptr && srv != nullptr; }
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

		STex3D    velTex[2];
		STex3D    scalarTex[2];
		STex3D    pressureTex;
		SSrvTex3D solidTex;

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
	bool EnsureFlameMask(u32 width, u32 height);
	void ReleaseFlameMask();
	void ReleaseVolumeResources();
	void ClearSlotTextures(SFluidSlot& slot);
	void UploadSlotSolidVoxels(SFluidSlot& slot);
	void UploadCB(const SFluidFireCB& cb);
	void StepSlotSubstep(SFluidSlot& slot, SFluidFireCB& cb, u32 pressureIters);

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
	float m_cachedRainDensity = 0.0f;
	Fvector m_cachedSmokeAmbient{ 0.14f, 0.15f, 0.18f };
	std::vector<u8> m_voxelScratch;

	std::mutex m_emitterMtx;
	std::vector<SSubmittedEmitter> m_submittedEmitters;
	u64 m_ownedIds[MAX_SLOTS]{};
	u32 m_ownedCount = 0;
	std::atomic<bool> m_readyAtomic{ false };
	SShockwaveEvent m_shockwave{};

	SFluidSlot m_slots[MAX_SLOTS];

	// Shared scratch 3D textures
	STex3D m_phiHatTex;
	STex3D m_phiHat2Tex;
	STex3D m_curlTex;
	STex3D m_divergenceTex;

	// Screen-space flame coverage for TAA (R8_UNORM)
	ID3D11Texture2D*          m_flameMaskTex = nullptr;
	ID3D11RenderTargetView*   m_flameMaskRtv = nullptr;
	ID3D11ShaderResourceView* m_flameMaskSrv = nullptr;
	u32  m_flameMaskW = 0, m_flameMaskH = 0;
	bool m_flameMaskValid = false;

	// D3D11 Shaders & Pipeline States
	ID3D11ComputeShader*     m_csSources = nullptr;
	ID3D11ComputeShader*     m_csVorticity = nullptr;
	ID3D11ComputeShader*     m_csConfinement = nullptr;
	ID3D11ComputeShader*     m_csAdvectSL = nullptr;
	ID3D11ComputeShader*     m_csMacCormack = nullptr;
	ID3D11ComputeShader*     m_csDivergence = nullptr;
	ID3D11ComputeShader*     m_csPressureRB = nullptr;
	ID3D11ComputeShader*     m_csProject = nullptr;
	ID3D11VertexShader*      m_vsRaymarch = nullptr;
	ID3D11PixelShader*       m_psRaymarch = nullptr;
	ID3D11PixelShader*       m_psRaymarchMsaa = nullptr;

	ID3D11Buffer*            m_cbFrame = nullptr;
	ID3D11SamplerState*      m_smpLinearClamp = nullptr;
	ID3D11BlendState*        m_blendApply = nullptr;
	ID3D11DepthStencilState* m_dsDisabled = nullptr;
	ID3D11RasterizerState*   m_rsNoCull = nullptr;
};
