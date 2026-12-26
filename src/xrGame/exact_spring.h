#pragma once

#include <cmath>
#include <cstdint>

namespace exact_spring
{
	inline constexpr float kLn2 = 0.693147180559945309417f;
	inline constexpr float kEps = 1e-5f;
	inline constexpr float kHalfPi = 1.57079632679489661923f;

	inline bool IsFinite(float v) noexcept
	{
		return std::isfinite(v);
	}

	inline float MaxF(float a, float b) noexcept
	{
		return (a > b) ? a : b;
	}

	inline float MinF(float a, float b) noexcept
	{
		return (a < b) ? a : b;
	}

	inline float ClampF(float v, float lo, float hi) noexcept
	{
		return (v < lo) ? lo : ((v > hi) ? hi : v);
	}

	// Exact exponential halflife damper: lerp(x, target, 1 - exp(-ln(2) * dt / max(halflife, 1e-5)))
	inline float DamperExact(float x, float target, float halflife, float dt) noexcept
	{
		if (!IsFinite(dt) || dt <= 0.0f || !IsFinite(target))
			return IsFinite(x) ? x : 0.0f;

		if (!IsFinite(x))
			return target;

		if (!IsFinite(halflife) || halflife <= kEps)
			return target;

		const double decay = std::exp((-static_cast<double>(kLn2) * static_cast<double>(dt)) / static_cast<double>(halflife));
		const double res = static_cast<double>(target) + (static_cast<double>(x) - static_cast<double>(target)) * decay;
		return static_cast<float>(res);
	}

	// Exact exponential rate damper: target + (x - target) * exp(-rate * dt)
	// Matches legacy x *= (1 - rate * dt) for small dt at 60 FPS while remaining
	// unconditionally stable and 100% framerate-independent at any FPS.
	inline float DamperExactRate(float x, float target, float rate, float dt) noexcept
	{
		if (!IsFinite(dt) || dt <= 0.0f || !IsFinite(target))
			return IsFinite(x) ? x : 0.0f;

		if (!IsFinite(x))
			return target;

		if (!IsFinite(rate) || rate <= 0.0f)
			return x;

		const double decay = std::exp(-static_cast<double>(rate) * static_cast<double>(dt));
		const double res = static_cast<double>(target) + (static_cast<double>(x) - static_cast<double>(target)) * decay;
		return static_cast<float>(res);
	}

	// Exact closed-form solution to dx/dt = -rate * (x + tail_ratio * sign(x)),
	// combining exponential decay with a finite-time linear settle tail to exact 0.0f.
	// Matches legacy x *= (1 - rate*dt); x -= sign(x) * rate * tail_ratio * dt at small dt
	// while remaining 100% framerate-independent at any FPS.
	inline float DamperExactRateWithLinearTail(float x, float rate, float tail_ratio, float dt) noexcept
	{
		if (!IsFinite(x))
			return 0.0f;

		if (!IsFinite(dt) || dt <= 0.0f || !IsFinite(rate) || rate <= 0.0f || x == 0.0f)
			return x;

		const double c = (IsFinite(tail_ratio) && tail_ratio > 0.0f) ? static_cast<double>(tail_ratio) : 0.0;
		const double decay = std::exp(-static_cast<double>(rate) * static_cast<double>(dt));
		if (x > 0.0f)
		{
			const double next = (static_cast<double>(x) + c) * decay - c;
			return (next > 0.0) ? static_cast<float>(next) : 0.0f;
		}
		else
		{
			const double next = (static_cast<double>(x) - c) * decay + c;
			return (next < 0.0) ? static_cast<float>(next) : 0.0f;
		}
	}

	// Critically-damped exact halflife spring (from orangeduck/Spring-It-On, MIT).
	// y = (4 * ln(2)) / max(halflife, 1e-5), d = 2*y, s = y^2.
	// Unconditionally stable and framerate-independent for any dt > 0.
	inline void SpringDamperExact(float& x, float& v, float target, float halflife, float dt) noexcept
	{
		if (!IsFinite(dt) || dt <= 0.0f || !IsFinite(target))
		{
			if (!IsFinite(x)) x = 0.0f;
			if (!IsFinite(v)) v = 0.0f;
			return;
		}

		if (!IsFinite(x) || !IsFinite(v))
		{
			x = target;
			v = 0.0f;
			return;
		}

		if (!IsFinite(halflife) || halflife <= kEps)
		{
			x = target;
			v = 0.0f;
			return;
		}

		const double y = (4.0 * 0.693147180559945309417) / static_cast<double>(MaxF(halflife, kEps));
		const double ddt = static_cast<double>(dt);
		const double eydt = std::exp(-y * ddt);

		const double j0 = static_cast<double>(x) - static_cast<double>(target);
		const double j1 = static_cast<double>(v) + j0 * y;

		x = static_cast<float>(eydt * (j0 + j1 * ddt) + static_cast<double>(target));
		v = static_cast<float>(eydt * (static_cast<double>(v) - j1 * y * ddt));
	}

	// Critically-damped exact halflife spring tracking a moving target with velocity `target_vel`.
	// `target` is the target value at the end of the step `dt`.
	inline void SpringDamperExactWithTargetVel(float& x, float& v, float target, float target_vel, float halflife, float dt) noexcept
	{
		if (!IsFinite(dt) || dt <= 0.0f || !IsFinite(target))
		{
			if (!IsFinite(x)) x = 0.0f;
			if (!IsFinite(v)) v = 0.0f;
			return;
		}

		const float safe_tv = IsFinite(target_vel) ? target_vel : 0.0f;

		if (!IsFinite(x) || !IsFinite(v))
		{
			x = target;
			v = safe_tv;
			return;
		}

		if (!IsFinite(halflife) || halflife <= kEps)
		{
			x = target;
			v = safe_tv;
			return;
		}

		const double y = (4.0 * 0.693147180559945309417) / static_cast<double>(MaxF(halflife, kEps));
		const double ddt = static_cast<double>(dt);
		const double eydt = std::exp(-y * ddt);

		const double tv = static_cast<double>(safe_tv);
		const double target_start = static_cast<double>(target) - tv * ddt;
		const double j0 = static_cast<double>(x) - target_start;
		const double v_rel = static_cast<double>(v) - tv;
		const double j1 = v_rel + j0 * y;

		x = static_cast<float>(static_cast<double>(target) + eydt * (j0 + j1 * ddt));
		v = static_cast<float>(tv + eydt * (v_rel - j1 * y * ddt));
	}

	// Singularity-free general damped spring supporting:
	// - under-damped (damping_ratio < 1) via exact (A*cos(wd*dt) + B*sin(wd*dt)) without atan
	// - critically-damped (|damping_ratio - 1| < 1e-4)
	// - over-damped (damping_ratio > 1) via two decaying exponentials
	// Parameterized by envelope halflife (y = 4*ln(2)/halflife, d = 2*y, w0 = y/ratio, s = w0^2).
	inline void SpringDamperExactRatio(float& x, float& v, float target, float halflife, float damping_ratio, float dt) noexcept
	{
		if (!IsFinite(dt) || dt <= 0.0f || !IsFinite(target))
		{
			if (!IsFinite(x)) x = 0.0f;
			if (!IsFinite(v)) v = 0.0f;
			return;
		}

		if (!IsFinite(x) || !IsFinite(v))
		{
			x = target;
			v = 0.0f;
			return;
		}

		if (!IsFinite(halflife) || halflife <= kEps)
		{
			x = target;
			v = 0.0f;
			return;
		}

		const double zeta = IsFinite(damping_ratio) ? static_cast<double>(MaxF(damping_ratio, 1e-4f)) : 1.0;
		const double y = (4.0 * 0.693147180559945309417) / static_cast<double>(MaxF(halflife, kEps));
		const double ddt = static_cast<double>(dt);
		const double j0 = static_cast<double>(x) - static_cast<double>(target);
		const double v0 = static_cast<double>(v);

		if (std::fabs(zeta - 1.0) < 1e-4)
		{
			// Critically damped
			const double eydt = std::exp(-y * ddt);
			const double j1 = v0 + j0 * y;
			x = static_cast<float>(eydt * (j0 + j1 * ddt) + static_cast<double>(target));
			v = static_cast<float>(eydt * (v0 - j1 * y * ddt));
			return;
		}

		const double w0 = y / zeta;

		if (zeta < 1.0)
		{
			// Under-damped: x(t) - target = exp(-y*t) * (A * cos(wd*t) + B * sin(wd*t))
			const double wd = std::sqrt(w0 * w0 - y * y);
			const double eydt = std::exp(-y * ddt);
			const double c = std::cos(wd * ddt);
			const double s = std::sin(wd * ddt);

			const double A = j0;
			const double B = (v0 + y * j0) / wd;

			x = static_cast<float>(static_cast<double>(target) + eydt * (A * c + B * s));
			v = static_cast<float>(eydt * (v0 * c - ((w0 * w0 * j0 + y * v0) / wd) * s));
		}
		else
		{
			// Over-damped: x(t) - target = C1 * exp(r1*t) + C2 * exp(r2*t), r1 < 0, r2 < 0
			const double wd = std::sqrt(y * y - w0 * w0);
			const double r1 = -y + wd;
			const double r2 = -y - wd;

			const double inv_2wd = 0.5 / wd;
			const double C1 = (v0 - r2 * j0) * inv_2wd;
			const double C2 = (r1 * j0 - v0) * inv_2wd;

			const double e1 = std::exp(r1 * ddt);
			const double e2 = std::exp(r2 * ddt);

			x = static_cast<float>(static_cast<double>(target) + C1 * e1 + C2 * e2);
			v = static_cast<float>(C1 * r1 * e1 + C2 * r2 * e2);
		}
	}

	// Discontinuity-safe target tracker.
	// Reset(val) zeros velocity and sets valid_count = 0 so weapon switch, holster,
	// ADS toggle, or camera teleport never injects 1/dt or 1/dt^2 spikes.
	struct SExactSpringState
	{
		float x = 0.0f;
		float v = 0.0f;
		float prev_target = 0.0f;
		uint32_t valid_count = 0;

		void Reset(float val = 0.0f) noexcept
		{
			const float safe_val = IsFinite(val) ? val : 0.0f;
			x = safe_val;
			v = 0.0f;
			prev_target = safe_val;
			valid_count = 0;
		}

		float Update(float target, float halflife, float dt) noexcept
		{
			if (!IsFinite(target))
				return x;

			SpringDamperExact(x, v, target, halflife, dt);
			prev_target = target;
			if (valid_count < 0xFFFFFFFFu)
				++valid_count;
			return x;
		}

		float UpdateWithTargetVel(float target, float halflife, float dt, float max_target_vel = 1e6f) noexcept
		{
			if (!IsFinite(target))
				return x;

			if (!IsFinite(dt) || dt <= 0.0f)
				return x;

			float target_vel = 0.0f;
			if (valid_count >= 1 && dt > kEps)
			{
				target_vel = (target - prev_target) / dt;
				if (!IsFinite(target_vel))
					target_vel = 0.0f;
				else
					target_vel = ClampF(target_vel, -max_target_vel, max_target_vel);
			}

			SpringDamperExactWithTargetVel(x, v, target, target_vel, halflife, dt);
			prev_target = target;
			if (valid_count < 0xFFFFFFFFu)
				++valid_count;
			return x;
		}

		float UpdateRatio(float target, float halflife, float damping_ratio, float dt) noexcept
		{
			if (!IsFinite(target))
				return x;

			SpringDamperExactRatio(x, v, target, halflife, damping_ratio, dt);
			prev_target = target;
			if (valid_count < 0xFFFFFFFFu)
				++valid_count;
			return x;
		}
	};

	// ozz-style C1-continuous soft-knee extension curve for 2-bone IK.
	// Given total reach L = l1 + l2, raw hip-to-goal distance r, and softness ratio soft (default 0.92):
	//   A = soft * L, D = L - A
	//   For r <= A: returns r unchanged.
	//   For r > A:  u = 4 / (4 + (r - A) / D), rho = L - D * u^4
	// Satisfies rho(A) == A, rho'(A) == 1.0 exactly, strictly monotonic < L for all r > A.
	inline float SoftKneeDistance(float r, float total_length, float soft = 0.92f) noexcept
	{
		if (!IsFinite(r) || !IsFinite(total_length) || !IsFinite(soft))
			return IsFinite(r) ? r : 0.0f;

		if (total_length <= 1e-4f || soft <= 0.0f || soft >= 1.0f)
			return r;

		const float A = soft * total_length;
		const float D = total_length - A;
		if (r <= A || D <= 1e-4f)
			return r;

		const double t = (static_cast<double>(r) - static_cast<double>(A)) / static_cast<double>(D);
		const double u = 4.0 / (4.0 + t);
		const double u2 = u * u;
		const double rho = static_cast<double>(total_length) - static_cast<double>(D) * (u2 * u2);
		return static_cast<float>(rho);
	}

	// Per-instance HUD sway spring bank (replaces shared static fAvgTimeDelta and linear damping).
	struct SHudSwayExactState
	{
		SExactSpringState lr_inertia;
		SExactSpringState ud_inertia;
		SExactSpringState lr_cam_strafe;
		SExactSpringState lr_move_strafe;
		float avg_time_delta = 0.0f;

		void Reset() noexcept
		{
			lr_inertia.Reset(0.0f);
			ud_inertia.Reset(0.0f);
			lr_cam_strafe.Reset(0.0f);
			lr_move_strafe.Reset(0.0f);
			avg_time_delta = 0.0f;
		}

		void InvalidateForLegacy() noexcept
		{
			lr_inertia.valid_count = 0;
			lr_inertia.v = 0.0f;
			ud_inertia.valid_count = 0;
			ud_inertia.v = 0.0f;
			lr_cam_strafe.valid_count = 0;
			lr_cam_strafe.v = 0.0f;
			lr_move_strafe.valid_count = 0;
			lr_move_strafe.v = 0.0f;
		}
	};

	inline bool IsCameraJumpDiscontinuity(float yaw_vel, float pitch_vel, float raw_dt) noexcept
	{
		if (!IsFinite(yaw_vel) || !IsFinite(pitch_vel) || !IsFinite(raw_dt) || raw_dt <= 0.0f)
			return true;

		return (std::fabs(yaw_vel * raw_dt) > kHalfPi) || (std::fabs(pitch_vel * raw_dt) > kHalfPi);
	}

	inline void StepHudStrafeExact(
		float& raw_cam_factor,
		float& raw_move_factor,
		SExactSpringState& cam_spring,
		SExactSpringState& move_spring,
		float cam_yaw_vel,
		float strafe_max_time,
		float strafe_min_angle,
		float cam_limit_blend,
		float cam_return_speed_mod,
		bool move_left,
		bool move_right,
		float dt,
		float& out_cam_factor,
		float& out_move_factor) noexcept
	{
		if (!IsFinite(raw_cam_factor)) raw_cam_factor = 0.0f;
		if (!IsFinite(raw_move_factor)) raw_move_factor = 0.0f;

		const float safe_time = MaxF(IsFinite(strafe_max_time) ? strafe_max_time : 0.01f, 0.01f);
		const float safe_limit = MaxF(IsFinite(cam_limit_blend) ? cam_limit_blend : 0.0f, 0.0f);

		if (safe_limit <= 1e-5f)
		{
			cam_spring.Reset(0.0f);
			raw_cam_factor = 0.0f;
			out_cam_factor = 0.0f;
		}
		else
		{
			const float abs_yaw = IsFinite(cam_yaw_vel) ? std::fabs(cam_yaw_vel) : 0.0f;
			const float cam_rate = MaxF(cam_return_speed_mod, 0.1f) / safe_time;

			if (cam_spring.valid_count == 0)
			{
				cam_spring.x = ClampF(raw_cam_factor, -safe_limit, safe_limit);
				cam_spring.v = 0.0f;
			}

			const float min_thresh = (cam_spring.x == 0.0f) ? strafe_min_angle : 0.0f;
			float cam_target = 0.0f;
			if (abs_yaw > min_thresh)
			{
				cam_target = ClampF(-(cam_yaw_vel * 0.75f) / cam_rate, -safe_limit, safe_limit);
			}

			// Halflife calibrated so critically-damped decay reaches 50% at ln(2)/cam_rate
			const float cam_hl = MaxF(1.14502f / cam_rate, 0.01f);
			out_cam_factor = ClampF(cam_spring.Update(cam_target, cam_hl, dt), -safe_limit, safe_limit);
			if (std::fabs(out_cam_factor) >= safe_limit)
			{
				if ((out_cam_factor >= safe_limit && cam_spring.v > 0.0f) ||
					(out_cam_factor <= -safe_limit && cam_spring.v < 0.0f))
				{
					cam_spring.x = out_cam_factor;
					cam_spring.v = 0.0f;
				}
			}
			if (cam_target == 0.0f && std::fabs(out_cam_factor) < 1e-5f && std::fabs(cam_spring.v) < 1e-4f)
			{
				cam_spring.x = 0.0f;
				cam_spring.v = 0.0f;
				out_cam_factor = 0.0f;
			}
			raw_cam_factor = out_cam_factor;
		}

		const float move_target = move_left ? -1.0f : (move_right ? 1.0f : 0.0f);
		if (move_spring.valid_count == 0)
		{
			move_spring.x = ClampF(raw_move_factor, -1.0f, 1.0f);
			move_spring.v = 0.0f;
		}
		const bool reversing = (move_left && move_spring.x > 0.0f) || (move_right && move_spring.x < 0.0f);
		const float move_hl = MaxF((reversing ? (0.5f / 3.0f) : 0.5f) * safe_time, 0.01f);
		out_move_factor = ClampF(move_spring.Update(move_target, move_hl, dt), -1.0f, 1.0f);
		if (move_target == 0.0f && std::fabs(out_move_factor) < 1e-5f && std::fabs(move_spring.v) < 1e-4f)
		{
			move_spring.x = 0.0f;
			move_spring.v = 0.0f;
			out_move_factor = 0.0f;
		}
		raw_move_factor = out_move_factor;
	}

	inline float StepHudInertiaAxisExact(
		float& raw_factor,
		SExactSpringState& spring,
		float cam_vel,
		float speed_mod,
		float return_rate,
		float min_angle,
		bool any_inertia_active,
		float dt) noexcept
	{
		if (!IsFinite(raw_factor)) raw_factor = 0.0f;
		if (!IsFinite(cam_vel)) cam_vel = 0.0f;

		if (spring.valid_count == 0)
		{
			spring.x = ClampF(raw_factor, -1.0f, 1.0f);
			spring.v = 0.0f;
		}

		const float abs_vel = std::fabs(cam_vel);
		const bool apply_input = (abs_vel > min_angle || any_inertia_active) && (abs_vel > 0.0f);
		const float eff_speed = IsFinite(speed_mod) ? speed_mod : 0.0f;
		const bool opposing = apply_input && ((cam_vel > 0.0f && spring.x > 0.0f) || (cam_vel < 0.0f && spring.x < 0.0f));

		const float rate = (IsFinite(return_rate) && return_rate > 0.0f) ? return_rate : 0.0f;
		float out = 0.0f;

		if (rate > 1e-4f)
		{
			// Continuous equilibrium target (no 2x jump across spring.x == 0);
			// smoothly shorten halflife while opposing spring.x so reversals stay snappy without overshoot.
			const float target = apply_input ? ClampF(-(cam_vel * eff_speed) / rate, -1.0f, 1.0f) : 0.0f;
			// Calibrate critically-damped halflife to match exp(-rate * t) 50% decay time:
			// y = 4*ln(2)/hl = 2.42135 * rate => hl = 1.14502 / rate
			float halflife = MaxF(1.14502f / rate, 0.005f);
			if (opposing)
			{
				const float opp_blend = ClampF(std::fabs(spring.x) * 4.0f, 0.0f, 1.0f);
				halflife = MaxF(halflife * (1.0f - 0.4f * opp_blend), 0.005f);
			}
			out = ClampF(spring.Update(target, halflife, dt), -1.0f, 1.0f);
			if ((out >= 1.0f && spring.v > 0.0f) || (out <= -1.0f && spring.v < 0.0f))
			{
				spring.x = out;
				spring.v = 0.0f;
			}
			if (target == 0.0f && std::fabs(out) < 1e-5f && std::fabs(spring.v) < 1e-4f)
			{
				spring.x = 0.0f;
				spring.v = 0.0f;
				out = 0.0f;
			}
		}
		else
		{
			if (apply_input)
				spring.x = ClampF(spring.x - cam_vel * dt * (opposing ? eff_speed * 2.0f : eff_speed), -1.0f, 1.0f);
			spring.v = 0.0f;
			if (spring.valid_count < 0xFFFFFFFFu)
				++spring.valid_count;
			out = spring.x;
		}

		raw_factor = out;
		return out;
	}
} // namespace exact_spring
