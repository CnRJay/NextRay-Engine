#pragma once

// ============================================================================
// xrRenderPC_R5 — Native DX12 GPU Compute Particles (SM 6.6 Bindless)
//   Coexists alongside legacy PAPI with zero breakage:
//     - Persistent GPU pool, dead-stack, ping-pong alive lists, alpha/additive
//       wave-compacted render buckets, and indirect dispatch/draw arguments
//     - 3D curl noise turbulence, CNativeWindField advection (with shockwaves),
//       Hi-Z screen-space depth collision & bounce
//     - Bindless indirect rendering with soft depth-fade, sun + hemi + clustered
//       direct point/spot lighting, and exponential environment fog
//     - Selective PAPI companion bridge for campfires, sparks, anomalies, etc.
// ============================================================================

#include "r5_native_common.h"
#include "../xrRenderDX12/dx12_buffer.h"

#include <wrl/client.h>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

class CNativeWindField;
class CNativeLighting;

class CGpuParticlesDX12
{
public:
	static constexpr u32 kMinCapacity       = 16384u;
	static constexpr u32 kMaxCapacity       = 131072u;
	static constexpr u32 kMaxSpawnsPerFrame = 16384u;
	static constexpr u32 kInvalidSrv        = 0xFFFFFFFFu;

	static constexpr u32 kFlagAdditive    = 1u << 0;
	static constexpr u32 kFlagVelStretch  = 1u << 1;
	static constexpr u32 kFlagCollide     = 1u << 2;
	static constexpr u32 kFlagLitSmoke    = 1u << 3;
	static constexpr u32 kFlagCurlNoise   = 1u << 4;
	static constexpr u32 kFlagBuoyant     = 1u << 5;
	static constexpr u32 kFlagGravity     = 1u << 6;

	// Exact 64-byte match with HLSL SGpuParticle (native_particles_common.hlsli)
	struct SGpuParticle
	{
		Fvector pos;
		float   age;
		Fvector vel;
		float   lifetime;
		u32     colorStartRGBA;
		u32     colorEndRGBA;
		Fvector2 sizeStartEnd;
		float   rot;
		float   drag;
		u32     flags;
		u32     texSrvIdx;
	};
	static_assert(sizeof(SGpuParticle) == 64, "SGpuParticle must be exactly 64 bytes");

	// Exact 64-byte match with HLSL SGpuParticleSpawn (native_particles_common.hlsli)
	struct SGpuParticleSpawn
	{
		Fvector pos;
		float   initAge;
		Fvector vel;
		float   lifetime;
		u32     colorStartRGBA;
		u32     colorEndRGBA;
		Fvector2 sizeStartEnd;
		float   rot;
		float   drag;
		u32     flags;
		u32     texSrvIdx;
	};
	static_assert(sizeof(SGpuParticleSpawn) == 64, "SGpuParticleSpawn must be exactly 64 bytes");

	static u32 PackRGBA8(float r, float g, float b, float a);
	static u32 EncodeFlags(u32 baseFlags, float hdrIntensity = 1.0f, float spinRadPerSec = 0.0f);

	static CGpuParticlesDX12& Instance();

	bool IsEnabled() const;
	bool IsShaderReady() const { return m_shadersReady.load(std::memory_order_acquire); }

	// Thread-safe CPU spawn queue (safe under r__mt_decouple and worker threads)
	void QueueSpawn(const SGpuParticleSpawn& p);
	void QueueSpawnBatch(const SGpuParticleSpawn* particles, u32 count);

	// Console test command burst: mode 0=embers, 1=sparks, 2=smoke, 3=vortex
	void SpawnTestBurst(const Fvector& worldPos, u32 count, u32 mode);

	// Selective zero-breakage companion emitter for high-payoff world PAPI effects
	void EmitCompanionForPAPI(const char* defName, const Fvector& worldPos, float dt, u32 effectKey);

	// Main view: drains spawn queue, simulates physics/wind/Hi-Z bounce, renders alpha + additive buckets.
	// SVP view: skips simulation, renders already-simulated buckets using SVP view-proj & rt_Position.
	// Returns true when particles were drawn onto sceneRt (so caller marks gen0_dirty for upscaler reactive mask).
	bool SimulateAndRender(
		const SR5ViewContext& vc,
		xrDX12::CDx12RenderTarget* sceneRt,
		xrDX12::CDx12RenderTarget* posRt,
		ID3DDepthStencilView* depthDsv,
		xrDX12::CDx12NativeTexture2D* hizTex,
		CNativeWindField* windField,
		CNativeLighting* lighting,
		u32 width,
		u32 height,
		bool isSVP);

	void Clear();
	void OnDeviceReset();
	void Destroy();

	void GetTelemetry(
		bool& outEnabled,
		bool& outShadersReady,
		u32& outCapacity,
		bool& outCollide,
		u32& outLastSpawned,
		u64& outTotalSpawned,
		u32& outSimDispatches,
		u32& outRenderDraws) const;

private:
	CGpuParticlesDX12() = default;
	~CGpuParticlesDX12() { Destroy(); }

	CGpuParticlesDX12(const CGpuParticlesDX12&) = delete;
	CGpuParticlesDX12& operator=(const CGpuParticlesDX12&) = delete;

	// Exact binary parity with HLSL SGpuParticleSimCB (304 bytes)
	struct alignas(16) SGpuParticleSimCB
	{
		Fmatrix  mView;
		Fmatrix  mInvView;
		Fmatrix  mViewProj;
		Fvector4 vProjParams;
		Fvector4 vScreenParams;
		Fvector4 vSimParams;
		Fvector4 vWindOrigin;
		Fvector4 vWindGlobal;
		Fvector4 vCameraPos;
		u32      vCounts[4];
	};
	static_assert(sizeof(SGpuParticleSimCB) == 304, "SGpuParticleSimCB size mismatch");

	// Exact binary parity with HLSL SGpuParticleRenderCB (336 bytes)
	struct alignas(16) SGpuParticleRenderCB
	{
		Fmatrix  mView;
		Fmatrix  mViewProj;
		Fvector4 vProjParams;
		Fvector4 vCameraRight;
		Fvector4 vCameraUp;
		Fvector4 vCameraPos;
		Fvector4 vScreenParams;
		Fvector4 vSunDirWorld;
		Fvector4 vSunColor;
		Fvector4 vHemiColor;
		Fvector4 vAmbientColor;
		Fvector4 vFogColor;
		Fvector4 vFogParams;
		Fvector4 vClusterParams;
		Fvector4 vClusterDepth;
	};
	static_assert(sizeof(SGpuParticleRenderCB) == 336, "SGpuParticleRenderCB size mismatch");

	struct SCompanionThrottleSlot
	{
		u32   key = 0;
		float accum = 0.0f;
		u32   lastFrame = 0;
	};

	bool EnsureShaders();
	bool EnsureBuffers(u32 desiredCap);
	ID3D12PipelineState* GetRenderPso(DXGI_FORMAT rtvFmt, DXGI_FORMAT dsvFmt, bool isAdditive);
	void DispatchInitPool(ID3D12GraphicsCommandList* cmd);

	mutable xrCriticalSection  m_queueLock;
	std::vector<SGpuParticleSpawn> m_spawnQueue;
	std::vector<SGpuParticleSpawn> m_spawnDrain;

	mutable xrCriticalSection  m_companionLock;
	SCompanionThrottleSlot     m_companionSlots[256]{};
	u32                        m_companionFrameId = 0;
	u32                        m_companionFrameBudget = 0;
	u32                        m_rngState = 0x51A7F3C9u;

	u32                        m_capacity = 0;
	u32                        m_alivePing = 0;
	bool                       m_poolInitialized = false;
	bool                       m_needPoolInit = true;
	bool                       m_everSpawned = false;

	// Persistent GPU buffers
	xrDX12::CDx12NativeBuffer  m_particlePoolBuf;
	xrDX12::CDx12NativeBuffer  m_deadListBuf;
	xrDX12::CDx12NativeBuffer  m_aliveListBuf[2];
	xrDX12::CDx12NativeBuffer  m_aliveAlphaBuf;
	xrDX12::CDx12NativeBuffer  m_aliveAddBuf;
	xrDX12::CDx12NativeBuffer  m_countersBuf;
	xrDX12::CDx12NativeBuffer  m_indirectArgsBuf;
	xrDX12::CDx12NativeBuffer  m_spawnBuf;
	xrDX12::CDx12Buffer        m_quadIb;

	Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_drawIndexedSig;
	Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_dispatchSig;

	// SM 6.6 Bindless DXIL shader modules
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csInitPool;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csPrepareFrame;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSpawn;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csSimulate;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_csFinalizeArgs;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_vsRender;
	std::unique_ptr<xrDX12::CDx12ShaderModule> m_psRender;

	bool              m_shadersAttempted = false;
	std::atomic<bool> m_shadersReady{ false };
	std::atomic<bool> m_shaderFailed{ false };

	std::atomic<u32>  m_lastSpawned{ 0 };
	std::atomic<u64>  m_totalSpawned{ 0 };
	std::atomic<u32>  m_simDispatches{ 0 };
	std::atomic<u32>  m_renderDraws{ 0 };
};
