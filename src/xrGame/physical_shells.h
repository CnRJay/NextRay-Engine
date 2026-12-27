#pragma once

#include "../xrEngine/IGame_Persistent.h"

extern BOOL g_physical_shells;
extern int  g_physical_shells_sound;

// ============================================================================
// Wave 5.2c: Physical Persistent GPU-Instanced Shell Casings (CPhysicalShellManager)
// ============================================================================
// Zero-allocation fixed pool (256 active + 512 settled = 768 total) with:
//   - Gravity + quaternion spin + 2-bounce static RayPick against level CDB
//   - Per-surface gamemtl.xr metallic clink sounds (Grok Casings auto-dedup)
//   - 6-second exponential thermal cool-down for 3DSS thermal scopes
//   - Race-free frame publication via IGame_Persistent -> Device.m_rt_env

class CPhysicalShellManager
{
public:
	static constexpr u32 kMaxActiveShells  = 256u;
	static constexpr u32 kMaxSettledShells = 512u;
	static constexpr u32 kMaxTotalShells   = kMaxActiveShells + kMaxSettledShells;
	static_assert(kMaxTotalShells == IGame_Persistent::kMaxPhysicalShells,
		"CPhysicalShellManager pool size must match IGame_Persistent::kMaxPhysicalShells");

	enum ECaliber : u32
	{
		eRifleBrass  = 0u,
		ePistolBrass = 1u,
		eShotgunRed  = 2u,
		eHeavyBrass  = 3u,
	};

	static constexpr u32 kFlagFromActorHud = 1u << 4;
	static constexpr u32 kFlagHideInSvp    = 1u << 5;

	static CPhysicalShellManager& Instance();

	bool SpawnShell(const Fmatrix& worldXform,
	                const Fvector& parentVel,
	                LPCSTR ammoSection,
	                LPCSTR shellParticles,
	                bool fromActorHud);

	void Update(float dt);
	void Clear();

	static ECaliber ClassifyCaliber(LPCSTR ammoSection, LPCSTR shellParticles);

private:
	struct SPhysicalShell
	{
		Fvector     pos{};
		Fvector     prevPos{};
		Fvector     vel{};
		Fquaternion quat{ 0.f, 0.f, 0.f, 1.f };
		Fvector     angVel{};
		Fvector     scale{};
		float       age      = 0.0f;
		u64         spawnSeq = 0u;
		u32         caliber  = eRifleBrass;
		u32         flags    = 0u;
		u8          bounces  = 0u;
		bool        settled  = false;
		bool        used     = false;
	};

	CPhysicalShellManager() = default;

	u32  AllocateSlot();
	void EvictOldestSettled(u32 excludeSlot);
	void PublishToEngine();
	void PlayBounceSound(const Fvector& hitPos, u16 hitMtlIdx, float impactSpeed, u32 flags);
	bool HasGrokCasingsMod();
	void ResolveMaterialIndices();

	SPhysicalShell    m_pool[kMaxTotalShells]{};
	SShellInstanceGPU m_publishScratch[kMaxTotalShells]{};

	u32  m_activeCount  = 0u;
	u32  m_settledCount = 0u;
	u64  m_nextSeq      = 0u;
	bool m_dirty        = false;

	bool m_grokChecked       = false;
	bool m_hasGrokCasingsMod = false;
	u16  m_metalMtlIdx       = u16(-1);
	u16  m_fallbackMtlIdx    = u16(-1);
	bool m_mtlResolved       = false;
	u32  m_lastClinkMs       = 0u;
};
