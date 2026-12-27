#include "stdafx.h"
#include "ZoneCampfire.h"
#include "ParticlesObject.h"
#include "GamePersistent.h"
#include "../xrEngine/LightAnimLibrary.h"
#include "../xrEngine/shader_bus.h"

/*
CZoneCampfire* g_zone = NULL;
void turn_zone()
{
	if(!g_zone) return;
	if(g_zone->is_on())
		g_zone->turn_off_script();
	else
		g_zone->turn_on_script();
}
*/
CZoneCampfire::CZoneCampfire()
	: m_pDisabledParticles(NULL), m_pEnablingParticles(NULL), m_turned_on(true), m_turn_time(0),
	  m_bFluidFireReplacing(false), m_uFluidFireFlags(0)
{
	//.	g_zone = this;
}

CZoneCampfire::~CZoneCampfire()
{
	if (::Render)
		::Render->RemoveFluidFireEmitter(u64(ID()) + 1ull);
	Particles::Details::Destroy(m_pDisabledParticles);
	Particles::Details::Destroy(m_pEnablingParticles);
	m_disabled_sound.destroy();
}

void CZoneCampfire::Load(LPCSTR section)
{
	inherited::Load(section);
	m_uFluidFireFlags = 0;
	if (section && *section)
	{
		string256 lowerSect;
		xr_strcpy(lowerSect, section);
		xr_strlwr(lowerSect);
		if (strstr(lowerSect, "barrel") || strstr(lowerSect, "stove") || strstr(lowerSect, "brazier"))
			m_uFluidFireFlags |= 1u;
	}
}

void CZoneCampfire::GoEnabledState()
{
	inherited::GoEnabledState();

	if (m_pDisabledParticles)
	{
		m_pDisabledParticles->Stop(FALSE);
		Particles::Details::Destroy(m_pDisabledParticles);
	}

	m_disabled_sound.stop();
	m_disabled_sound.destroy();

	LPCSTR str = pSettings->r_string(cNameSect(), "enabling_particles");
	if (m_pEnablingParticles)
	{
		ShaderBus::copy_mask(nullptr, m_pEnablingParticles.get());
		m_pEnablingParticles->Stop(FALSE);
		Particles::Details::Destroy(m_pEnablingParticles);
	}
	if (!m_bFluidFireReplacing)
	{
		m_pEnablingParticles = Particles::Details::Create(str,FALSE);
		ShaderBus::copy_mask(this, m_pEnablingParticles.get());
		m_pEnablingParticles->UpdateParent(XFORM(), zero_vel);
		m_pEnablingParticles->Play(false);
	}
}

void CZoneCampfire::GoDisabledState()
{
	inherited::GoDisabledState();

	m_bFluidFireReplacing = false;
	if (::Render && m_turn_time == 0)
		::Render->RemoveFluidFireEmitter(u64(ID()) + 1ull);

	if (m_pDisabledParticles)
	{
		ShaderBus::copy_mask(nullptr, m_pDisabledParticles.get());
		m_pDisabledParticles->Stop(FALSE);
		Particles::Details::Destroy(m_pDisabledParticles);
	}
	LPCSTR str = pSettings->r_string(cNameSect(), "disabled_particles");
	m_pDisabledParticles = Particles::Details::Create(str,FALSE);
	ShaderBus::copy_mask(this, m_pDisabledParticles.get());
	m_pDisabledParticles->UpdateParent(XFORM(), zero_vel);
	m_pDisabledParticles->Play(false);


	str = pSettings->r_string(cNameSect(), "disabled_sound");
	m_disabled_sound.create(str, st_Effect, sg_SourceType);
	m_disabled_sound.play_at_pos(0, Position(), true);
}

#define OVL_TIME 3000

void CZoneCampfire::turn_on_script()
{
	if (psDeviceFlags.test(rsR2 | rsR3 | rsR4))
	{
		m_turn_time = Device.dwTimeGlobal + OVL_TIME;
		m_turned_on = true;
		GoEnabledState();
	}
}

void CZoneCampfire::turn_off_script()
{
	if (psDeviceFlags.test(rsR2 | rsR3 | rsR4))
	{
		m_turn_time = Device.dwTimeGlobal + OVL_TIME;
		m_turned_on = false;
		GoDisabledState();
	}
}

bool CZoneCampfire::is_on()
{
	return m_turned_on;
}

bool CZoneCampfire::FillVolumetricFireEmitter(SVolFireEmitterData& outEmitter)
{
	// Yield to real-time 3D Eulerian GPU fluid fire when actively simulating this campfire
	if (m_bFluidFireReplacing)
		return false;

	// Strictly require lit & active campfire so unlit campfires NEVER render volumetric fire
	if (!m_turned_on || !IsEnabled() || getDestroy())
		return false;

	float k = 1.0f;
	if (m_turn_time > Device.dwTimeGlobal)
	{
		k = 1.0f - clampr(float(m_turn_time - Device.dwTimeGlobal) / float(OVL_TIME), 0.0f, 1.0f);
		k = clampr(k, 0.08f, 1.0f);
	}

	// Anchor strictly at physical flame base inside the logs (Position()), NOT lifted by m_fIdleLightHeight!
	outEmitter.pos = Position();
	outEmitter.pos.y += 0.06f;
	outEmitter.radius = clampr(0.42f + m_fIdleLightRange * 0.025f, 0.42f, 0.82f);
	outEmitter.height = clampr(0.95f + m_fIdleLightRange * 0.045f, 0.95f, 1.55f) * (0.35f + 0.65f * k);
	outEmitter.intensity = 1.15f * k;
	outEmitter.kind = 0u;
	outEmitter.seed = (u32(ID()) * 2654435761u) ^ 0x43414D50u;
	return true;
}

void CZoneCampfire::shedule_Update(u32 dt)
{
	if (!IsEnabled() && m_turn_time)
	{
		UpdateWorkload(dt);
	}

	// Submit active campfire to real-time 3D GPU Eulerian fluid fire solver
	if (::Render)
	{
		float fireIntensity = 0.0f;
		if (m_turn_time > Device.dwTimeGlobal)
		{
			const float rem = float(m_turn_time - Device.dwTimeGlobal) / float(OVL_TIME);
			fireIntensity = m_turned_on ? (1.0f - rem) : rem;
		}
		else if (IsEnabled() && m_turned_on)
		{
			fireIntensity = 1.0f;
		}

		const u64 emitterId = u64(ID()) + 1ull;
		if (fireIntensity > 0.01f)
		{
			const float emitRadius = clampr(Radius() * 0.45f, 0.22f, 0.40f);
			const bool replacing = ::Render->SubmitFluidFireEmitter(
				emitterId, Position(), emitRadius, fireIntensity, m_uFluidFireFlags);
			m_bFluidFireReplacing = replacing;

			if (replacing)
			{
				// Suppress legacy 2D flame/smoke sprites while keeping sound & dynamic light active
				if (m_pIdleParticles)
				{
					ShaderBus::copy_mask(nullptr, m_pIdleParticles.get());
					m_pIdleParticles->Stop(FALSE);
					Particles::Details::Destroy(m_pIdleParticles);
				}
				if (m_pEnablingParticles)
				{
					ShaderBus::copy_mask(nullptr, m_pEnablingParticles.get());
					m_pEnablingParticles->Stop(FALSE);
					Particles::Details::Destroy(m_pEnablingParticles);
				}
			}
			else if (IsEnabled() && m_turned_on && !m_pIdleParticles && m_zone_flags.test(eFastMode))
			{
				if (m_turn_time <= Device.dwTimeGlobal || (m_turn_time - Device.dwTimeGlobal) < (OVL_TIME - 2000))
					inherited::PlayIdleParticles(false);
			}
		}
		else
		{
			m_bFluidFireReplacing = false;
			::Render->RemoveFluidFireEmitter(emitterId);
		}
	}

	if (m_pIdleParticles)
	{
		Fvector vel;
		vel.mul(GamePersistent().Environment().wind_blast_direction,
		        GamePersistent().Environment().wind_strength_factor);
		m_pIdleParticles->UpdateParent(XFORM(), vel);
	}
	// the fire's mask bits follow it onto the particles it keeps while on or off
	if (m_pEnablingParticles)
		ShaderBus::copy_mask(this, m_pEnablingParticles.get());
	if (m_pDisabledParticles)
		ShaderBus::copy_mask(this, m_pDisabledParticles.get());
	inherited::shedule_Update(dt);
}


void CZoneCampfire::PlayIdleParticles(bool bIdleLight)
{
	if (m_turn_time == 0 || m_turn_time - Device.dwTimeGlobal < (OVL_TIME - 2000))
	{
		if (m_bFluidFireReplacing)
		{
			if (m_zone_flags.test(eFastMode))
			{
				if (!m_idle_sound._feedback())
					m_idle_sound.play_at_pos(0, Position(), true);
				if (bIdleLight)
					StartIdleLight();
			}
		}
		else
		{
			inherited::PlayIdleParticles(bIdleLight);
		}

		if (m_pEnablingParticles)
		{
			m_pEnablingParticles->Stop(FALSE);
			Particles::Details::Destroy(m_pEnablingParticles);
		}
	}
}

void CZoneCampfire::StopIdleParticles(bool bIdleLight)
{
	if (m_turn_time == 0 || m_turn_time - Device.dwTimeGlobal < (OVL_TIME - 500))
		inherited::StopIdleParticles(bIdleLight);
}

BOOL CZoneCampfire::AlwaysTheCrow()
{
	if (m_turn_time)
		return TRUE;
	else
		return inherited::AlwaysTheCrow();
}

void CZoneCampfire::UpdateWorkload(u32 dt)
{
	inherited::UpdateWorkload(dt);
	if (m_turn_time > Device.dwTimeGlobal)
	{
		float k = float(m_turn_time - Device.dwTimeGlobal) / float(OVL_TIME);

		if (m_turned_on)
		{
			k = 1.0f - k;
			PlayIdleParticles(true);
			StartIdleLight();
		}
		else
		{
			StopIdleParticles(false);
		}

		if (m_pIdleLight && m_pIdleLight->get_active())
		{
			VERIFY(m_pIdleLAnim);
			int frame = 0;
			u32 clr = m_pIdleLAnim->CalculateBGR(Device.fTimeGlobal, frame);
			Fcolor fclr;
			fclr.set(((float)color_get_B(clr) / 255.f) * k,
			         ((float)color_get_G(clr) / 255.f) * k,
			         ((float)color_get_R(clr) / 255.f) * k,
			         1.f);

			float range = m_fIdleLightRange + 0.25f * ::Random.randF(-1.f, 1.f);
			range *= k;

			m_pIdleLight->set_range(range);
			m_pIdleLight->set_color(fclr);
		}
	}
	else if (m_turn_time)
	{
		m_turn_time = 0;
		if (m_turned_on)
		{
			PlayIdleParticles(true);
		}
		else
		{
			StopIdleParticles(true);
		}
	}
}
