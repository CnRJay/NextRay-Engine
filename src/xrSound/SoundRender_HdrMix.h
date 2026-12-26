#pragma once

#include "SoundRender.h"

enum class ESoundBus : u8
{
	Gunfire = 0,
	Foley = 1,
	Voice = 2,
	Ambient = 3,
	UI = 4,
	Music = 5,
	Count = 6
};

struct SHdrSoundSample
{
	ESoundBus bus;
	float volume;
	bool suppressed;
};

// Static zero-mod-edit sound path classifier. Called once per loaded CSoundRender_Source.
ESoundBus ClassifySoundBus(LPCSTR fname_lower, u32 g_type, bool& out_suppressed);

// Runtime bus resolver honoring st_Music, bIntro, and SOUND_TYPE_WEAPON_RECHARGING overrides.
ESoundBus ResolveEmitterBus(const CSoundRender_Emitter* E);

class CHdrAudioMixer
{
public:
	static constexpr u32 kBusCount = static_cast<u32>(ESoundBus::Count);

	CHdrAudioMixer();

	void reset();
	void update(const xr_vector<CSoundRender_Emitter*>& emitters, float dt_sec);
	void update_samples(const SHdrSoundSample* samples, size_t count, float dt_sec);

	float get_emitter_gain(const CSoundRender_Emitter* E) const;
	float get_emitter_lpf_hf(const CSoundRender_Emitter* E) const;

	float get_bus_gain(ESoundBus bus) const;
	float get_bus_lpf_hf(ESoundBus bus) const;
	float get_window_top_db() const { return m_window_top_db; }
	float get_gunfire_env() const { return m_gunfire_env; }
	float get_voice_env() const { return m_voice_env; }

private:
	struct SFrameAccum
	{
		float energy_sum = 0.f;
		float max_e = 0.f;
		float unsuppressed_gf_energy = 0.f;
		float suppressed_gf_energy = 0.f;
		float voice_energy = 0.f;
	};

	static void accumulate_sample(SFrameAccum& acc, ESoundBus bus, float volume, bool suppressed);
	void finalize_frame(const SFrameAccum& acc, float dt_sec);

	float m_window_top_db;
	float m_gunfire_env;
	float m_voice_env;
	float m_bus_gain[kBusCount];
	float m_bus_lpf_hf[kBusCount];
};
