#include "stdafx.h"
#pragma hdrstop

#include "SoundRender_HdrMix.h"
#include "SoundRender_Emitter.h"
#include "SoundRender_Source.h"
#include "../xrServerEntities/ai_sounds.h"

#include <cmath>
#include <cstring>

namespace
{
	constexpr float kNominalBusDb[CHdrAudioMixer::kBusCount] = {
		12.0f, // Gunfire (unsuppressed; suppressed uses +4.0 dB)
		 0.0f, // Foley
		 3.0f, // Voice
		-3.0f, // Ambient
		 0.0f, // UI (exempt)
		-4.0f  // Music
	};

	constexpr float kNominalBusWeight[CHdrAudioMixer::kBusCount] = {
		3.9810717f, // +12 dB
		1.0000000f, //   0 dB
		1.4125375f, //  +3 dB
		0.7079458f, //  -3 dB
		1.0000000f, //   0 dB (exempt)
		0.6309573f  //  -4 dB
	};

	constexpr float kSuppressedGunfireWeight = 1.5848932f; // +4 dB

	static bool starts_with(const char* str, const char* prefix)
	{
		while (*prefix)
		{
			if (*str != *prefix)
				return false;
			++str;
			++prefix;
		}
		return true;
	}

	static bool ends_with(const char* str, size_t str_len, const char* suffix)
	{
		const size_t suf_len = strlen(suffix);
		if (suf_len > str_len)
			return false;
		return memcmp(str + (str_len - suf_len), suffix, suf_len) == 0;
	}

	static bool contains(const char* str, const char* sub)
	{
		return strstr(str, sub) != nullptr;
	}

	static bool is_alpha_ascii(char c)
	{
		return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
	}

	static bool is_suppressed_path(const char* path, size_t len)
	{
		if (starts_with(path, "weapons\\_sd\\"))
			return true;
		if (contains(path, "_silencer_"))
			return false;
		if (contains(path, "_sil") ||
			contains(path, "_sd_") ||
			ends_with(path, len, "_sd") ||
			contains(path, "_suppressed") ||
			contains(path, "\\sd_") ||
			contains(path, "\\sil_") ||
			contains(path, "\\sd\\") ||
			contains(path, "\\sil\\"))
		{
			return true;
		}
		return false;
	}

	static bool has_weapon_foley_exclusion(const char* path)
	{
		if (starts_with(path, "weapons\\_bolt\\") ||
			starts_with(path, "weapons\\_dryfire\\") ||
			starts_with(path, "weapons\\_shared\\"))
		{
			return true;
		}

		static const char* const kExcludedTokens[] = {
			"_reload",
			"_draw",
			"_holster",
			"_open",
			"_close",
			"_empty",
			"_add",
			"_shell",
			"_cock",
			"_pump",
			"_bolt",
			"_mag",
			"_silencer_",
			"_switch",
			"_mode",
			"_misfire",
			"_jam",
			"_bayonet",
			"_knife",
			"knife_",
			"_swing"
		};

		for (const char* tok : kExcludedTokens)
		{
			if (contains(path, tok))
				return true;
		}
		return false;
	}

	static bool has_gunfire_token(const char* path)
	{
		if (contains(path, "explod") ||
			contains(path, "explosion") ||
			contains(path, "t_explode") ||
			contains(path, "grenade_exp"))
		{
			return true;
		}

		if (contains(path, "shoot"))
			return true;

		// Match "shot" as a token (excluding "shotgun", "buckshot", etc.)
		for (const char* p = strstr(path, "shot"); p != nullptr; p = strstr(p + 1, "shot"))
		{
			const bool ok_before = (p == path) || !is_alpha_ascii(p[-1]) ||
				(p - path >= 3 && memcmp(p - 3, "gun", 3) == 0);
			if (!ok_before)
				continue;

			const char after = p[4];
			const bool ok_after = !is_alpha_ascii(after) || (after == 's' && !is_alpha_ascii(p[5]));
			if (ok_after)
				return true;
		}

		// Match "fire" as a token (excluding dryfire, misfire, campfire, fireplace, firemode, fireselect)
		for (const char* p = strstr(path, "fire"); p != nullptr; p = strstr(p + 1, "fire"))
		{
			if (p - path >= 3 && memcmp(p - 3, "dry", 3) == 0)
				continue;
			if (p - path >= 3 && memcmp(p - 3, "mis", 3) == 0)
				continue;
			if (p - path >= 4 && memcmp(p - 4, "camp", 4) == 0)
				continue;
			if (starts_with(p + 4, "place") || starts_with(p + 4, "mode") || starts_with(p + 4, "select"))
				continue;

			const bool ok_before = (p == path) || !is_alpha_ascii(p[-1]) ||
				(p - path >= 4 && memcmp(p - 4, "auto", 4) == 0) ||
				(p - path >= 4 && memcmp(p - 4, "semi", 4) == 0) ||
				(p - path >= 5 && memcmp(p - 5, "rapid", 5) == 0) ||
				(p - path >= 3 && memcmp(p - 3, "gun", 3) == 0);
			if (!ok_before)
				continue;

			if (!is_alpha_ascii(p[4]))
				return true;
		}

		return false;
	}

	static float compute_duck(float env, float floor_at_unit, float strength)
	{
		const float depth = (1.f - floor_at_unit) * strength;
		return clampr(1.f - env * depth, 0.05f, 1.f);
	}

	static float compute_hdr_bus_gain(float window_top_db, float headroom_db, float bus_nom_db, float slope, float max_atten_db)
	{
		if (window_top_db <= 0.f)
			return 1.f;

		const float window_knee_db = window_top_db - headroom_db * 0.5f;
		const float below_db = window_knee_db - bus_nom_db;
		constexpr float kKneeWidthDb = 6.f;
		const float half_knee = kKneeWidthDb * 0.5f;

		float excess_db = 0.f;
		if (below_db <= -half_knee)
		{
			excess_db = 0.f;
		}
		else if (below_db < half_knee)
		{
			const float x = below_db + half_knee;
			excess_db = (x * x) / (2.f * kKneeWidthDb);
		}
		else
		{
			excess_db = below_db;
		}

		if (excess_db <= 0.f)
			return 1.f;

		const float atten_db = _min(max_atten_db, excess_db * slope);
		return clampr(powf(10.f, -atten_db / 20.f), 0.05f, 1.f);
	}
}

ESoundBus ClassifySoundBus(LPCSTR fname_lower, u32 g_type, bool& out_suppressed)
{
	out_suppressed = false;

	char norm[512];
	size_t len = 0;
	if (fname_lower)
	{
		const char* s = fname_lower;
		while (*s == '/' || *s == '\\')
			++s;
		while (*s && len + 1 < sizeof(norm))
		{
			char c = *s++;
			if (c == '/')
				c = '\\';
			else if (c >= 'A' && c <= 'Z')
				c = static_cast<char>(c - 'A' + 'a');
			norm[len++] = c;
		}
	}
	norm[len] = '\0';

	// 1. Music
	if (starts_with(norm, "music\\") || starts_with(norm, "soundtrack\\"))
		return ESoundBus::Music;

	// 2. UI (except interface\item_usage\ -> Foley)
	if (starts_with(norm, "interface\\item_usage\\"))
		return ESoundBus::Foley;
	if (starts_with(norm, "pda\\") || starts_with(norm, "device\\pda") || starts_with(norm, "interface\\"))
		return ESoundBus::UI;

	// 3. Voice
	if (starts_with(norm, "characters_voice\\") ||
		starts_with(norm, "dialog\\") ||
		starts_with(norm, "injury\\") ||
		starts_with(norm, "actor\\pain") ||
		starts_with(norm, "actor\\hurt") ||
		starts_with(norm, "actor\\die") ||
		starts_with(norm, "actor\\breath") ||
		starts_with(norm, "actor\\gasmask"))
	{
		return ESoundBus::Voice;
	}

	// 4. Ambient
	if (starts_with(norm, "ambient\\") ||
		starts_with(norm, "nature\\") ||
		starts_with(norm, "weather\\") ||
		starts_with(norm, "blowout\\") ||
		starts_with(norm, "surge\\"))
	{
		return ESoundBus::Ambient;
	}

	// 5. Gunfire & Explosions
	if (starts_with(norm, "weapons\\_gunfire\\") ||
		starts_with(norm, "weapons\\_boom\\") ||
		starts_with(norm, "weapons\\_cracks\\") ||
		starts_with(norm, "weapons\\_bass\\") ||
		starts_with(norm, "weapons\\_sd\\") ||
		starts_with(norm, "weapons\\explode\\") ||
		starts_with(norm, "explosions\\"))
	{
		out_suppressed = is_suppressed_path(norm, len);
		return ESoundBus::Gunfire;
	}

	if (starts_with(norm, "weapons\\"))
	{
		if (!has_weapon_foley_exclusion(norm) && has_gunfire_token(norm))
		{
			out_suppressed = is_suppressed_path(norm, len);
			return ESoundBus::Gunfire;
		}
	}

	if (contains(norm, "grenade_exp") ||
		(starts_with(norm, "drx_da\\") && (contains(norm, "explod") || contains(norm, "explosion") || contains(norm, "blast"))))
	{
		return ESoundBus::Gunfire;
	}

	// Game-type fallbacks (never trust SOUND_TYPE_WEAPON_SHOOTING blindly due to shotgun/SSRS/knife mis-tagging)
	if (g_type == SOUND_TYPE_WORLD_OBJECT_EXPLODING)
		return ESoundBus::Gunfire;

	if (g_type == SOUND_TYPE_WORLD_AMBIENT)
		return ESoundBus::Ambient;

	// 6. Foley (default)
	return ESoundBus::Foley;
}

ESoundBus ResolveEmitterBus(const CSoundRender_Emitter* E)
{
	if (!E || !E->owner_data)
		return ESoundBus::Foley;

	const CSoundRender_Source* src = E->source();
	if (!src)
		return ESoundBus::Foley;

	if (E->owner_data->s_type == st_Music)
		return ESoundBus::Music;

	const ESoundBus src_bus = (src->m_eBus < static_cast<u8>(ESoundBus::Count))
		? static_cast<ESoundBus>(src->m_eBus)
		: ESoundBus::Foley;

	if (E->bIntro)
		return (src_bus == ESoundBus::UI) ? ESoundBus::UI : ESoundBus::Music;

	if (src_bus == ESoundBus::Gunfire &&
		(static_cast<u32>(E->owner_data->g_type) & SOUND_TYPE_WEAPON_RECHARGING) == SOUND_TYPE_WEAPON_RECHARGING)
	{
		return ESoundBus::Foley;
	}

	return src_bus;
}

CHdrAudioMixer::CHdrAudioMixer()
{
	reset();
}

void CHdrAudioMixer::reset()
{
	m_window_top_db = 0.f;
	m_gunfire_env = 0.f;
	m_voice_env = 0.f;
	for (u32 i = 0; i < kBusCount; ++i)
	{
		m_bus_gain[i] = 1.f;
		m_bus_lpf_hf[i] = 1.f;
	}
}

void CHdrAudioMixer::accumulate_sample(SFrameAccum& acc, ESoundBus bus, float volume, bool suppressed)
{
	if (bus == ESoundBus::UI || bus >= ESoundBus::Count)
		return;
	if (!(volume > 1e-4f))
		return;

	const float v = clampr(volume, 0.f, 2.f);
	const u32 idx = static_cast<u32>(bus);
	const float weight = (bus == ESoundBus::Gunfire && suppressed)
		? kSuppressedGunfireWeight
		: kNominalBusWeight[idx];

	const float e = v * weight;
	acc.energy_sum += e * e;
	if (e > acc.max_e)
		acc.max_e = e;

	if (bus == ESoundBus::Gunfire)
	{
		// Distance/volume-weighted gunfire trigger: distant 150m shots barely nudge the sidechain,
		// while close shots/explosions drive it strongly toward 1.0 (suppressed capped at 0.35).
		const float g = clampr(v, 0.f, 1.f);
		const float shaped = g * clampr(g / 0.65f, 0.f, 1.f);
		if (suppressed)
			acc.suppressed_gf_energy += shaped * shaped;
		else
			acc.unsuppressed_gf_energy += shaped * shaped;
	}
	else if (bus == ESoundBus::Voice)
	{
		const float voice_v = clampr(v, 0.f, 1.f);
		acc.voice_energy += voice_v * voice_v;
	}
}

void CHdrAudioMixer::finalize_frame(const SFrameAccum& acc, float dt_sec)
{
	const float dt = (dt_sec > 0.f) ? _min(dt_sec, 0.1f) : 0.f;

	// 1. Sliding HDR loudness window top (15 ms attack, psSoundHdrRelease release, floored at 0 dB)
	const float combined_amp = _max(sqrtf(acc.energy_sum), acc.max_e);
	float frame_peak_db = (combined_amp > 1e-4f) ? (20.f * log10f(combined_amp)) : -60.f;
	if (frame_peak_db < -60.f)
		frame_peak_db = -60.f;

	const float target_top_db = _max(0.f, frame_peak_db);
	const float release_sec = clampr(psSoundHdrRelease, 0.2f, 5.0f);
	const float win_tau = (target_top_db > m_window_top_db) ? 0.015f : release_sec;
	const float win_alpha = (dt > 0.f) ? (1.f - expf(-dt / win_tau)) : 0.f;
	m_window_top_db += (target_top_db - m_window_top_db) * win_alpha;
	if (m_window_top_db < 0.f || !_valid(m_window_top_db))
		m_window_top_db = 0.f;

	// 2. Sidechain trigger envelopes [0..1]
	const float gf_target = clampr(
		_max(sqrtf(acc.unsuppressed_gf_energy), _min(0.35f, sqrtf(acc.suppressed_gf_energy))),
		0.f, 1.f);
	const float gf_tau = (gf_target > m_gunfire_env) ? 0.010f : 0.350f;
	const float gf_alpha = (dt > 0.f) ? (1.f - expf(-dt / gf_tau)) : 0.f;
	m_gunfire_env = clampr(m_gunfire_env + (gf_target - m_gunfire_env) * gf_alpha, 0.f, 1.f);

	const float voice_target = clampr(sqrtf(acc.voice_energy), 0.f, 1.f);
	const float voice_tau = (voice_target > m_voice_env) ? 0.025f : 0.280f;
	const float voice_alpha = (dt > 0.f) ? (1.f - expf(-dt / voice_tau)) : 0.f;
	m_voice_env = clampr(m_voice_env + (voice_target - m_voice_env) * voice_alpha, 0.f, 1.f);

	// 3. Per-bus gain multipliers (HDR window soft-knee + sidechain ducking), strictly clamped (0.05..1.0]
	const float headroom_db = clampr(psSoundHdrHeadroom, 6.f, 36.f);
	const float duck_strength = clampr(psSoundHdrDuckStrength, 0.f, 1.5f);

	// Gunfire & UI: never ducked or attenuated
	m_bus_gain[static_cast<u32>(ESoundBus::Gunfire)] = 1.f;
	m_bus_gain[static_cast<u32>(ESoundBus::UI)] = 1.f;

	// Voice: light gunfire duck (floor 0.85), gentle HDR window cap so dialogue stays intelligible
	{
		const float hdr = compute_hdr_bus_gain(m_window_top_db, headroom_db, kNominalBusDb[static_cast<u32>(ESoundBus::Voice)], 0.25f, 2.5f);
		const float duck = compute_duck(m_gunfire_env, 0.85f, duck_strength);
		m_bus_gain[static_cast<u32>(ESoundBus::Voice)] = clampr(hdr * duck, 0.05f, 1.f);
	}

	// Foley: gunfire (floor 0.70), voice (floor 0.88)
	{
		const float hdr = compute_hdr_bus_gain(m_window_top_db, headroom_db, kNominalBusDb[static_cast<u32>(ESoundBus::Foley)], 0.45f, 8.0f);
		const float duck_gf = compute_duck(m_gunfire_env, 0.70f, duck_strength);
		const float duck_v = compute_duck(m_voice_env, 0.88f, duck_strength);
		m_bus_gain[static_cast<u32>(ESoundBus::Foley)] = clampr(hdr * duck_gf * duck_v, 0.05f, 1.f);
	}

	// Ambient: gunfire (floor 0.42), voice (floor 0.68)
	{
		const float hdr = compute_hdr_bus_gain(m_window_top_db, headroom_db, kNominalBusDb[static_cast<u32>(ESoundBus::Ambient)], 0.50f, 10.0f);
		const float duck_gf = compute_duck(m_gunfire_env, 0.42f, duck_strength);
		const float duck_v = compute_duck(m_voice_env, 0.68f, duck_strength);
		m_bus_gain[static_cast<u32>(ESoundBus::Ambient)] = clampr(hdr * duck_gf * duck_v, 0.05f, 1.f);
	}

	// Music: gunfire (floor 0.55), voice (floor 0.60)
	{
		const float hdr = compute_hdr_bus_gain(m_window_top_db, headroom_db, kNominalBusDb[static_cast<u32>(ESoundBus::Music)], 0.50f, 10.0f);
		const float duck_gf = compute_duck(m_gunfire_env, 0.55f, duck_strength);
		const float duck_v = compute_duck(m_voice_env, 0.60f, duck_strength);
		m_bus_gain[static_cast<u32>(ESoundBus::Music)] = clampr(hdr * duck_gf * duck_v, 0.05f, 1.f);
	}

	// 4. Subtle HF LPF darkening for 3D Foley/Ambient during gunfire only
	const float lpf_t = clampr(m_gunfire_env * clampr(duck_strength, 0.f, 1.f), 0.f, 1.f);
	const float bg_lpf_hf = 1.f - 0.30f * lpf_t; // lerp(1.0f, 0.70f, lpf_t)
	m_bus_lpf_hf[static_cast<u32>(ESoundBus::Gunfire)] = 1.f;
	m_bus_lpf_hf[static_cast<u32>(ESoundBus::Foley)] = bg_lpf_hf;
	m_bus_lpf_hf[static_cast<u32>(ESoundBus::Voice)] = 1.f;
	m_bus_lpf_hf[static_cast<u32>(ESoundBus::Ambient)] = bg_lpf_hf;
	m_bus_lpf_hf[static_cast<u32>(ESoundBus::UI)] = 1.f;
	m_bus_lpf_hf[static_cast<u32>(ESoundBus::Music)] = 1.f;
}

void CHdrAudioMixer::update(const xr_vector<CSoundRender_Emitter*>& emitters, float dt_sec)
{
	if (!psSoundHdrMix)
	{
		reset();
		return;
	}

	SFrameAccum acc{};
	for (u32 i = 0; i < emitters.size(); ++i)
	{
		const CSoundRender_Emitter* E = emitters[i];
		if (!E || !E->owner_data || !E->source())
			continue;
		if (E->iPaused != 0)
			continue;
		if (!E->target)
			continue;
		if (E->m_current_state == CSoundRender_Emitter::stStopped ||
			E->m_current_state == CSoundRender_Emitter::stStartingDelayed ||
			E->m_current_state == CSoundRender_Emitter::stStartingLoopedDelayed ||
			E->m_current_state == CSoundRender_Emitter::stSimulating ||
			E->m_current_state == CSoundRender_Emitter::stSimulatingLooped)
		{
			continue;
		}

		const ESoundBus bus = ResolveEmitterBus(E);
		const bool suppressed = (bus == ESoundBus::Gunfire) && E->source()->m_bSuppressed;
		accumulate_sample(acc, bus, E->smooth_volume, suppressed);
	}

	finalize_frame(acc, dt_sec);
}

void CHdrAudioMixer::update_samples(const SHdrSoundSample* samples, size_t count, float dt_sec)
{
	if (!psSoundHdrMix)
	{
		reset();
		return;
	}

	SFrameAccum acc{};
	if (samples)
	{
		for (size_t i = 0; i < count; ++i)
			accumulate_sample(acc, samples[i].bus, samples[i].volume, samples[i].suppressed);
	}

	finalize_frame(acc, dt_sec);
}

float CHdrAudioMixer::get_emitter_gain(const CSoundRender_Emitter* E) const
{
	if (!psSoundHdrMix || !E)
		return 1.f;
	return get_bus_gain(ResolveEmitterBus(E));
}

float CHdrAudioMixer::get_emitter_lpf_hf(const CSoundRender_Emitter* E) const
{
	if (!psSoundHdrMix || !E || !E->owner_data || !E->source())
		return 1.f;
	if (E->b2D || E->bIntro || E->owner_data->s_type == st_Music)
		return 1.f;
	const ESoundBus bus = ResolveEmitterBus(E);
	if (bus != ESoundBus::Foley && bus != ESoundBus::Ambient)
		return 1.f;
	return m_bus_lpf_hf[static_cast<u32>(bus)];
}

float CHdrAudioMixer::get_bus_gain(ESoundBus bus) const
{
	const u32 idx = static_cast<u32>(bus);
	return (idx < kBusCount) ? m_bus_gain[idx] : 1.f;
}

float CHdrAudioMixer::get_bus_lpf_hf(ESoundBus bus) const
{
	const u32 idx = static_cast<u32>(bus);
	return (idx < kBusCount) ? m_bus_lpf_hf[idx] : 1.f;
}
