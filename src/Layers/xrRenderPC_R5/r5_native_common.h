#pragma once

// ============================================================================
// xrRenderPC_R5 — Shared View/Environment Context for Native DX12 Passes
// ============================================================================

#include "../xrRenderDX12/dx12_native_rhi.h"

struct SR5ViewContext
{
	Fmatrix mView = Fidentity;
	Fmatrix mInvView = Fidentity;
	Fmatrix mProj = Fidentity;
	Fmatrix mViewProj = Fidentity;
	Fmatrix mInvViewProj = Fidentity;

	Fvector vCameraPos{ 0.f, 0.f, 0.f };
	Fvector vCameraDir{ 0.f, 0.f, 1.f };
	Fvector vSunDir{ 0.f, -1.f, 0.f };      // World-space light travel direction (sun -> scene)
	Fvector vSunDirView{ 0.f, -1.f, 0.f };  // View-space light travel direction (sun -> scene)
	Fvector vSunColor{ 0.f, 0.f, 0.f };
	Fvector vHemiColor{ 0.3f, 0.3f, 0.3f };
	Fvector vAmbientColor{ 0.1f, 0.1f, 0.1f };
	Fvector vFogColor{ 0.5f, 0.5f, 0.5f };

	float fSunIntensity = 0.0f;
	float zNear = 0.2f;
	float fDeltaTime = 0.016f;
	float fTimeSec = 0.0f;
	float fWindDirection = 0.0f;
	float fWindStrength = 0.25f;
	float fWindStrengthFactor = 0.0f;
	float fRainDensity = 0.0f;
	float fWetness = 0.0f;
	float fSkyOpen = 1.0f;
	float fWaterIntensity = 0.0f;
	float fFogNear = 10.0f;
	float fFogFar = 250.0f;

	// AllWeatherJS multi-restrike lightning flash snapshot (RT-safe)
	bool     bLightningActive = false;
	Fvector  vLightningDir{ 0.f, 1.f, 0.f };       // World-space unit vector from camera toward bolt (y > 0)
	Fvector  vLightningColor{ 0.f, 0.f, 0.f };
	Fvector  vLightningCenter{ 0.f, 0.f, 0.f };
	Fvector  vLightningTop{ 0.f, 0.f, 0.f };
	Fvector4 vLightningEnvelope{ 0.f, 0.f, 0.f, 0.f }; // (leader, returnStroke, bolt, afterglow)

	u32  width = 0;
	u32  height = 0;
	u32  frameIndex = 0;
	bool isSVP = false;
	bool isUnderground = false;
	bool sunActive = false;

	void Capture(u32 w, u32 h, bool svp, bool sunEnabled);
};

// 32-byte discrete world thermal emitter for 3DSS-safe phase_heat_emitters (matches native_heat_emitters.hlsl)
static constexpr u32 kMaxThermalEmitters = 32u;
struct alignas(16) SThermalEmitterGPU
{
	Fvector4 posRadius;    // xyz = world position, w = hot physical radius (m)
	Fvector4 heatParams;   // x = coreHeat (0..1), y = falloffPower, z = verticalStretch (>= 1), w = flickerPhase
};
static_assert(sizeof(SThermalEmitterGPU) == 32, "SThermalEmitterGPU must match native_heat_emitters.hlsl");
