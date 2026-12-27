#include "pch_script.h"
#include "physical_shells.h"

#include "Level.h"
#include "ai_space.h"
#include "ShootingObject.h"
#include "../xrServerEntities/script_engine.h"
#include "../xrEngine/GameMtlLib.h"
#include "../xrEngine/xr_collide_form.h"

#include <cmath>
#include <cstring>
#include <cctype>

BOOL g_physical_shells       = TRUE;
int  g_physical_shells_sound = 1;

namespace
{
	bool ContainsICase(LPCSTR haystack, LPCSTR needle)
	{
		if (!haystack || !*haystack || !needle || !*needle)
			return false;
		const size_t nLen = std::strlen(needle);
		for (LPCSTR p = haystack; *p; ++p)
		{
			size_t i = 0;
			while (i < nLen && p[i] &&
			       std::tolower(static_cast<unsigned char>(p[i])) ==
			       std::tolower(static_cast<unsigned char>(needle[i])))
			{
				++i;
			}
			if (i == nLen)
				return true;
		}
		return false;
	}

	void QuatNormalizeSafe(Fquaternion& q)
	{
		const float lenSq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
		if (lenSq > 1e-8f)
		{
			const float invLen = 1.0f / std::sqrt(lenSq);
			q.x *= invLen;
			q.y *= invLen;
			q.z *= invLen;
			q.w *= invLen;
		}
		else
		{
			q.x = 0.0f;
			q.y = 0.0f;
			q.z = 0.0f;
			q.w = 1.0f;
		}
	}

	Fquaternion QuatMul(const Fquaternion& a, const Fquaternion& b)
	{
		Fquaternion r;
		r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
		r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
		r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
		r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
		return r;
	}

	// Build unit quaternion from 3 orthonormal basis columns (X = right, Y = casing axis, Z = cross(X, Y))
	// Matching QuatRotate(q, v) in native_shells.hlsl: R = [col0 col1 col2] applied as q * v * q^-1.
	Fquaternion QuatFromAxes(const Fvector& axX, const Fvector& axY, const Fvector& axZ)
	{
		const float m00 = axX.x, m01 = axY.x, m02 = axZ.x;
		const float m10 = axX.y, m11 = axY.y, m12 = axZ.y;
		const float m20 = axX.z, m21 = axY.z, m22 = axZ.z;

		Fquaternion q;
		const float trace = m00 + m11 + m22;
		if (trace > 0.0f)
		{
			const float s = std::sqrt(trace + 1.0f) * 2.0f;
			q.w = 0.25f * s;
			q.x = (m21 - m12) / s;
			q.y = (m02 - m20) / s;
			q.z = (m10 - m01) / s;
		}
		else if (m00 > m11 && m00 > m22)
		{
			const float s = std::sqrt(_max(1.0f + m00 - m11 - m22, 1e-6f)) * 2.0f;
			q.w = (m21 - m12) / s;
			q.x = 0.25f * s;
			q.y = (m01 + m10) / s;
			q.z = (m02 + m20) / s;
		}
		else if (m11 > m22)
		{
			const float s = std::sqrt(_max(1.0f + m11 - m00 - m22, 1e-6f)) * 2.0f;
			q.w = (m02 - m20) / s;
			q.x = (m01 + m10) / s;
			q.y = 0.25f * s;
			q.z = (m12 + m21) / s;
		}
		else
		{
			const float s = std::sqrt(_max(1.0f + m22 - m00 - m11, 1e-6f)) * 2.0f;
			q.w = (m10 - m01) / s;
			q.x = (m02 + m20) / s;
			q.y = (m12 + m21) / s;
			q.z = 0.25f * s;
		}
		QuatNormalizeSafe(q);
		return q;
	}

	// Orient casing flat on surface normal hitN (local Y lies in tangent plane, local Z = hitN)
	Fquaternion MakeFlatOnNormalQuat(const Fvector& hitN, float yawRad)
	{
		Fvector n = hitN;
		if (n.square_magnitude() < 1e-6f)
			n.set(0.0f, 1.0f, 0.0f);
		else
			n.normalize();

		Fvector ref = (_abs(n.y) < 0.9f) ? Fvector().set(0.0f, 1.0f, 0.0f) : Fvector().set(1.0f, 0.0f, 0.0f);
		Fvector t0;
		t0.crossproduct(ref, n);
		t0.normalize_safe();
		Fvector t1;
		t1.crossproduct(n, t0);
		t1.normalize_safe();

		const float cy = std::cos(yawRad);
		const float sy = std::sin(yawRad);

		// Local Y (casing length) lies flat along tangent direction
		Fvector axY;
		axY.set(t0.x * cy + t1.x * sy, t0.y * cy + t1.y * sy, t0.z * cy + t1.z * sy);
		axY.normalize_safe();

		// Local Z points along surface normal; local X = cross(Y, Z) ensures det = +1
		Fvector axZ = n;
		Fvector axX;
		axX.crossproduct(axY, axZ);
		axX.normalize_safe();

		return QuatFromAxes(axX, axY, axZ);
	}

	Fvector ScaleForCaliber(CPhysicalShellManager::ECaliber caliber)
	{
		switch (caliber)
		{
		case CPhysicalShellManager::ePistolBrass:
			return Fvector().set(0.0056f, 0.028f, 0.0056f);
		case CPhysicalShellManager::eShotgunRed:
			return Fvector().set(0.0110f, 0.068f, 0.0110f);
		case CPhysicalShellManager::eHeavyBrass:
			return Fvector().set(0.0085f, 0.072f, 0.0085f);
		case CPhysicalShellManager::eRifleBrass:
		default:
			return Fvector().set(0.0062f, 0.056f, 0.0062f);
		}
	}

	bool ClassifyFromName(LPCSTR name, CPhysicalShellManager::ECaliber& outCaliber)
	{
		if (!name || !*name)
			return false;

		// Shotgun hulls (12ga / 20ga / 23x75 / .410)
		if (ContainsICase(name, "12x70") || ContainsICase(name, "12x76") ||
		    ContainsICase(name, "20x70") || ContainsICase(name, "23x75") ||
		    ContainsICase(name, "12ga")  || ContainsICase(name, "410")   ||
		    ContainsICase(name, "buck")  || ContainsICase(name, "slug")  ||
		    ContainsICase(name, "dart")  || ContainsICase(name, "shot")  ||
		    ContainsICase(name, "shells_12"))
		{
			outCaliber = CPhysicalShellManager::eShotgunRed;
			return true;
		}

		// Heavy brass (.338 / 12.7 / .50 / 7.62x54 / 7.62x51 / 7.92x57)
		if (ContainsICase(name, "338")     || ContainsICase(name, "12.7")   ||
		    ContainsICase(name, "12_7")    || ContainsICase(name, "50bmg")  ||
		    ContainsICase(name, "50_bmg")  || ContainsICase(name, "50ae")   ||
		    ContainsICase(name, "7.62x54") || ContainsICase(name, "762x54") ||
		    ContainsICase(name, "7.62x51") || ContainsICase(name, "762x51") ||
		    ContainsICase(name, "7.92x57") || ContainsICase(name, "792x57") ||
		    ContainsICase(name, "300")     || ContainsICase(name, "heavy"))
		{
			outCaliber = CPhysicalShellManager::eHeavyBrass;
			return true;
		}

		// Pistol / SMG brass (9x18 / 9x19 / 9x21 / .45 / .357 / 7.62x25 / 5.7x28 / .22)
		if (ContainsICase(name, "9x18")    || ContainsICase(name, "9x19")   ||
		    ContainsICase(name, "9x21")    || ContainsICase(name, "45acp")  ||
		    ContainsICase(name, "11.43")   || ContainsICase(name, "11_43")  ||
		    ContainsICase(name, "357")     || ContainsICase(name, "7.62x25")||
		    ContainsICase(name, "762x25")  || ContainsICase(name, "5.7x28") ||
		    ContainsICase(name, "57x28")   || ContainsICase(name, "4.6x30") ||
		    ContainsICase(name, "46x30")   || ContainsICase(name, "380")    ||
		    ContainsICase(name, "22lr")    || ContainsICase(name, "pistol") ||
		    ContainsICase(name, "shells_9")|| ContainsICase(name, "shells_45"))
		{
			outCaliber = CPhysicalShellManager::ePistolBrass;
			return true;
		}

		// Standard intermediate rifle brass (5.45 / 5.56 / 7.62x39 / 9x39)
		if (ContainsICase(name, "5.45") || ContainsICase(name, "545") ||
		    ContainsICase(name, "5.56") || ContainsICase(name, "556") ||
		    ContainsICase(name, "7.62") || ContainsICase(name, "762") ||
		    ContainsICase(name, "9x39") || ContainsICase(name, "rifle"))
		{
			outCaliber = CPhysicalShellManager::eRifleBrass;
			return true;
		}

		return false;
	}
}

CPhysicalShellManager& CPhysicalShellManager::Instance()
{
	static CPhysicalShellManager s_instance;
	return s_instance;
}

CPhysicalShellManager::ECaliber CPhysicalShellManager::ClassifyCaliber(LPCSTR ammoSection, LPCSTR shellParticles)
{
	ECaliber cal = eRifleBrass;
	if (ClassifyFromName(ammoSection, cal))
		return cal;
	if (ClassifyFromName(shellParticles, cal))
		return cal;
	return eRifleBrass;
}

u32 CPhysicalShellManager::AllocateSlot()
{
	// Enforce active cap: if active slots are full, recycle oldest active casing
	if (m_activeCount >= kMaxActiveShells)
	{
		u32 oldestIdx = 0u;
		u64 oldestSeq = u64(-1);
		for (u32 i = 0; i < kMaxTotalShells; ++i)
		{
			if (m_pool[i].used && !m_pool[i].settled && m_pool[i].spawnSeq < oldestSeq)
			{
				oldestSeq = m_pool[i].spawnSeq;
				oldestIdx = i;
			}
		}
		return oldestIdx;
	}

	// Prefer an unused slot
	for (u32 i = 0; i < kMaxTotalShells; ++i)
	{
		if (!m_pool[i].used)
			return i;
	}

	// Pool completely full: recycle oldest settled first, then oldest active
	u32 oldestSettledIdx = u32(-1);
	u64 oldestSettledSeq = u64(-1);
	u32 oldestActiveIdx  = 0u;
	u64 oldestActiveSeq  = u64(-1);
	for (u32 i = 0; i < kMaxTotalShells; ++i)
	{
		if (m_pool[i].settled)
		{
			if (m_pool[i].spawnSeq < oldestSettledSeq)
			{
				oldestSettledSeq = m_pool[i].spawnSeq;
				oldestSettledIdx = i;
			}
		}
		else if (m_pool[i].spawnSeq < oldestActiveSeq)
		{
			oldestActiveSeq = m_pool[i].spawnSeq;
			oldestActiveIdx = i;
		}
	}
	return (oldestSettledIdx != u32(-1)) ? oldestSettledIdx : oldestActiveIdx;
}

void CPhysicalShellManager::EvictOldestSettled(u32 excludeSlot)
{
	while (m_settledCount > kMaxSettledShells)
	{
		u32 oldestIdx = u32(-1);
		u64 oldestSeq = u64(-1);
		for (u32 i = 0; i < kMaxTotalShells; ++i)
		{
			if (i == excludeSlot)
				continue;
			if (m_pool[i].used && m_pool[i].settled && m_pool[i].spawnSeq < oldestSeq)
			{
				oldestSeq = m_pool[i].spawnSeq;
				oldestIdx = i;
			}
		}
		if (oldestIdx == u32(-1))
			break;
		m_pool[oldestIdx].used = false;
		m_pool[oldestIdx].settled = false;
		--m_settledCount;
	}
}

bool CPhysicalShellManager::SpawnShell(const Fmatrix& worldXform,
                                       const Fvector& parentVel,
                                       LPCSTR ammoSection,
                                       LPCSTR shellParticles,
                                       bool fromActorHud)
{
	if (!g_physical_shells)
		return false;

	if (!_valid(worldXform.c))
		return false;

	const u32 slot = AllocateSlot();
	SPhysicalShell& s = m_pool[slot];

	if (s.used)
	{
		if (s.settled)
		{
			if (m_settledCount > 0u) --m_settledCount;
		}
		else
		{
			if (m_activeCount > 0u) --m_activeCount;
		}
	}

	Fvector right = worldXform.i;
	Fvector up    = worldXform.j;
	Fvector fwd   = worldXform.k;
	if (right.square_magnitude() < 1e-6f) right.set(1.0f, 0.0f, 0.0f); else right.normalize();
	if (up.square_magnitude() < 1e-6f)    up.set(0.0f, 1.0f, 0.0f);    else up.normalize();
	if (fwd.square_magnitude() < 1e-6f)   fwd.set(0.0f, 0.0f, 1.0f);   else fwd.normalize();

	// Re-orthogonalize basis cleanly (handles non-uniform HUD unprojection skew)
	fwd.crossproduct(right, up);
	if (fwd.square_magnitude() < 1e-6f) fwd.set(0.0f, 0.0f, 1.0f); else fwd.normalize();
	up.crossproduct(fwd, right);
	if (up.square_magnitude() < 1e-6f)  up.set(0.0f, 1.0f, 0.0f);  else up.normalize();

	const ECaliber caliber = ClassifyCaliber(ammoSection, shellParticles);

	// Realistic ejection impulse (right + up + slight rearward + shooter velocity + slight jitter)
	const float speedRight = ::Random.randF(1.40f, 2.35f);
	const float speedUp    = ::Random.randF(0.95f, 1.65f);
	const float speedBack  = ::Random.randF(0.20f, 0.75f);

	Fvector vel;
	vel.set(0.0f, 0.0f, 0.0f);
	vel.mad(right, speedRight);
	vel.mad(up, speedUp);
	vel.mad(fwd, -speedBack);
	if (_valid(parentVel))
		vel.mad(parentVel, 0.75f);
	vel.x += ::Random.randF(-0.18f, 0.18f);
	vel.y += ::Random.randF(-0.12f, 0.18f);
	vel.z += ::Random.randF(-0.18f, 0.18f);

	s.pos     = worldXform.c;
	s.prevPos = worldXform.c;
	s.vel     = vel;
	// Align casing length (local Y) initially along weapon forward axis
	s.quat = QuatFromAxes(right, fwd, up);
	s.angVel.set(
		::Random.randF(-22.0f, 22.0f),
		::Random.randF(-8.0f, 8.0f),
		::Random.randF(-22.0f, 22.0f));
	s.scale    = ScaleForCaliber(caliber);
	s.age      = 0.0f;
	s.spawnSeq = ++m_nextSeq;
	s.caliber  = static_cast<u32>(caliber);
	s.flags    = fromActorHud ? kFlagFromActorHud : 0u;
	s.bounces  = 0u;
	s.settled  = false;
	s.used     = true;

	++m_activeCount;
	m_dirty = true;
	return true;
}

bool CPhysicalShellManager::HasGrokCasingsMod()
{
	if (m_grokChecked)
		return m_hasGrokCasingsMod;

	m_grokChecked = true;
	m_hasGrokCasingsMod = false;

	luabind::functor<void> f;
	if (ai().script_engine().functor("grok_casings_sounds.actor_on_weapon_fired", f))
		m_hasGrokCasingsMod = true;

	return m_hasGrokCasingsMod;
}

void CPhysicalShellManager::ResolveMaterialIndices()
{
	if (m_mtlResolved)
		return;

	m_mtlResolved = true;
	m_metalMtlIdx = GAMEMTL_NONE_IDX;
	m_fallbackMtlIdx = GAMEMTL_NONE_IDX;

	static const LPCSTR kMetalCandidates[] = {
		"objects\\small_metal_box",
		"objects\\metal_box",
		WEAPON_MATERIAL_NAME,
		"materials\\metal_plate",
		"default_object",
	};

	for (LPCSTR name : kMetalCandidates)
	{
		const u16 idx = GMLib.GetMaterialIdx(name);
		if (idx != GAMEMTL_NONE_IDX)
		{
			m_metalMtlIdx = idx;
			break;
		}
	}

	m_fallbackMtlIdx = GMLib.GetMaterialIdx("default_object");
	if (m_fallbackMtlIdx == GAMEMTL_NONE_IDX && GMLib.CountMaterial() > 0)
		m_fallbackMtlIdx = 0u;
	if (m_metalMtlIdx == GAMEMTL_NONE_IDX)
		m_metalMtlIdx = m_fallbackMtlIdx;
}

void CPhysicalShellManager::PlayBounceSound(const Fvector& hitPos, u16 hitMtlIdx, float impactSpeed, u32 flags)
{
	if (g_physical_shells_sound <= 0)
		return;

	if (g_physical_shells_sound == 1 && (flags & kFlagFromActorHud) != 0u && HasGrokCasingsMod())
		return;

	const u32 nowMs = Device.dwTimeGlobal;
	if (m_lastClinkMs != 0u && (nowMs - m_lastClinkMs) < 40u)
		return;

	if (Device.vCameraPosition.distance_to_sqr(hitPos) > 25.0f * 25.0f)
		return;

	ResolveMaterialIndices();
	if (m_metalMtlIdx == GAMEMTL_NONE_IDX)
		return;

	SGameMtlPair* mtlPair = GMLib.GetMaterialPair(m_metalMtlIdx, hitMtlIdx);
	if ((!mtlPair || mtlPair->CollideSounds.empty()) &&
	    m_fallbackMtlIdx != GAMEMTL_NONE_IDX &&
	    m_fallbackMtlIdx != m_metalMtlIdx)
	{
		mtlPair = GMLib.GetMaterialPair(m_fallbackMtlIdx, hitMtlIdx);
	}

	if (!mtlPair || mtlPair->CollideSounds.empty())
		return;

	float vol = clampr(0.10f + impactSpeed * 0.08f, 0.10f, 0.35f);
	Fvector sndPos = hitPos;
	GET_RANDOM(mtlPair->CollideSounds).play_no_feedback(0, 0, 0, &sndPos, &vol);
	m_lastClinkMs = nowMs;
}

void CPhysicalShellManager::Update(float dt)
{
	if (!g_pGamePersistent)
		return;

	if (!g_physical_shells)
	{
		if (m_activeCount > 0u || m_settledCount > 0u || m_dirty)
			Clear();
		return;
	}

	const float clampedDt = clampr(dt, 0.0f, 0.05f);
	if (Device.Paused() || clampedDt <= EPS_S)
	{
		// Guarantee zero object velocity on paused/zero-dt frames so motion vectors carry pure camera motion
		bool syncedPrev = false;
		for (u32 i = 0; i < kMaxTotalShells; ++i)
		{
			SPhysicalShell& s = m_pool[i];
			if (!s.used)
				continue;
			if (s.prevPos.x != s.pos.x || s.prevPos.y != s.pos.y || s.prevPos.z != s.pos.z)
			{
				s.prevPos = s.pos;
				syncedPrev = true;
			}
		}
		if (syncedPrev || m_dirty)
			PublishToEngine();
		return;
	}

	if (m_activeCount == 0u && m_settledCount == 0u)
	{
		if (m_dirty)
			PublishToEngine();
		return;
	}

	bool anyChanged = m_dirty;
	constexpr float kShellRadius = 0.008f;

	for (u32 i = 0; i < kMaxTotalShells; ++i)
	{
		SPhysicalShell& s = m_pool[i];
		if (!s.used)
			continue;

		if (s.settled)
		{
			if (s.prevPos.x != s.pos.x || s.prevPos.y != s.pos.y || s.prevPos.z != s.pos.z)
			{
				s.prevPos = s.pos;
				anyChanged = true;
			}
			if (s.age < 6.5f)
			{
				s.age += clampedDt;
				anyChanged = true;
			}
			continue;
		}

		anyChanged = true;
		s.prevPos = s.pos;
		s.age += clampedDt;

		// Despawn casings that fell endlessly into void out-of-bounds
		if (s.age > 6.0f)
		{
			s.used = false;
			if (m_activeCount > 0u) --m_activeCount;
			continue;
		}

		// Gravity integration
		s.vel.y -= 9.81f * clampedDt;

		Fvector nextPos;
		nextPos.mad(s.pos, s.vel, clampedDt);

		// Angular spin quaternion integration
		const float angSpeed = s.angVel.magnitude();
		if (angSpeed > 1e-4f)
		{
			const float invSpeed = 1.0f / angSpeed;
			const float halfAngle = 0.5f * angSpeed * clampedDt;
			const float sinHalf = std::sin(halfAngle);
			Fquaternion dq;
			dq.x = s.angVel.x * invSpeed * sinHalf;
			dq.y = s.angVel.y * invSpeed * sinHalf;
			dq.z = s.angVel.z * invSpeed * sinHalf;
			dq.w = std::cos(halfAngle);
			s.quat = QuatMul(dq, s.quat);
			QuatNormalizeSafe(s.quat);
		}

		Fvector seg;
		seg.sub(nextPos, s.pos);
		const float segLen = seg.magnitude();

		if (segLen > 1e-5f)
		{
			Fvector dir;
			dir.div(seg, segLen);

			collide::rq_result RQ;
			if (Level().ObjectSpace.RayPick(s.pos, dir, segLen + kShellRadius, collide::rqtStatic, RQ, nullptr))
			{
				const Fvector* pVerts = Level().ObjectSpace.GetStaticVerts();
				const CDB::TRI* pTris = Level().ObjectSpace.GetStaticTris();
				if (!pVerts || !pTris || RQ.element < 0)
				{
					s.pos = nextPos;
					continue;
				}
				const CDB::TRI* pTri  = pTris + RQ.element;
				const SGameMtl* hitMtl = GMLib.GetMaterialByIdx(pTri->material);

				if (hitMtl && hitMtl->Flags.test(SGameMtl::flPassable))
				{
					// Pass through bushes/foliage with mild drag
					s.vel.mul(0.88f);
					s.pos = nextPos;
				}
				else
				{
					Fvector hitPos;
					hitPos.mad(s.pos, dir, _max(0.0f, RQ.range - kShellRadius));

					Fvector hitN;
					hitN.mknormal(pVerts[pTri->verts[0]], pVerts[pTri->verts[1]], pVerts[pTri->verts[2]]);
					if (hitN.square_magnitude() < 1e-6f)
						hitN.set(0.0f, 1.0f, 0.0f);
					else
						hitN.normalize();
					if (hitN.dotproduct(dir) > 0.0f)
						hitN.invert();

					const float vnScalar = s.vel.dotproduct(hitN);
					const float impactSpeed = _abs(vnScalar);

					if (s.bounces < 2u)
						PlayBounceSound(hitPos, pTri->material, impactSpeed, s.flags);

					++s.bounces;

					// Restitution (~0.38) + tangential friction (~0.55) + spin damping
					Fvector vn;
					vn.mul(hitN, vnScalar);
					Fvector vt;
					vt.sub(s.vel, vn);
					vt.mul(0.55f);
					s.vel.mad(vt, vn, -0.38f);

					s.angVel.mul(0.52f);
					s.angVel.x += ::Random.randF(-3.5f, 3.5f);
					s.angVel.z += ::Random.randF(-3.5f, 3.5f);
					s.pos.mad(hitPos, hitN, kShellRadius);

					const float postSpeed = s.vel.magnitude();
					const bool shouldSettle =
						(hitN.y > 0.30f) && (s.bounces >= 2u || postSpeed < 0.15f);

					if (shouldSettle)
					{
						s.pos.mad(hitPos, hitN, s.scale.x * 0.95f);
						s.vel.set(0.0f, 0.0f, 0.0f);
						s.angVel.set(0.0f, 0.0f, 0.0f);
						s.quat = MakeFlatOnNormalQuat(hitN, ::Random.randF(0.0f, PI_MUL_2));
						s.settled = true;
						if (m_activeCount > 0u) --m_activeCount;
						++m_settledCount;
						EvictOldestSettled(i);
					}
					else if (s.bounces >= 10u)
					{
						// Trapped in degenerate crevice: cleanly remove shell
						s.used = false;
						if (m_activeCount > 0u) --m_activeCount;
						continue;
					}
					else if (s.bounces >= 4u && hitN.y <= 0.30f)
					{
						// Never glue sideways to steep/vertical surfaces: strip horizontal speed & drop cleanly to floor
						s.vel.x = 0.0f;
						s.vel.z = 0.0f;
						s.vel.y = _min(s.vel.y, 0.0f);
						s.angVel.mul(0.25f);
					}
				}
			}
			else
			{
				s.pos = nextPos;
			}
		}
		else
		{
			s.pos = nextPos;
		}
	}

	if (anyChanged)
		PublishToEngine();
}

void CPhysicalShellManager::PublishToEngine()
{
	if (!g_pGamePersistent)
		return;

	u32 outCount = 0u;
	for (u32 i = 0; i < kMaxTotalShells; ++i)
	{
		const SPhysicalShell& s = m_pool[i];
		if (!s.used)
			continue;

		SShellInstanceGPU& dst = m_publishScratch[outCount++];
		dst.pos   = s.pos;
		dst.heat  = (s.age < 6.0f) ? std::exp(-s.age * 0.55f) : 0.0f;
		dst.quat  = s.quat;
		dst.scale = s.scale;

		u32 tf = (s.caliber & 0xFu) | (s.flags & kFlagFromActorHud);
		if ((s.flags & kFlagFromActorHud) != 0u && s.age < 0.12f && s.bounces == 0u)
			tf |= kFlagHideInSvp;
		dst.typeAndFlags = tf;
		dst.prevPos      = s.prevPos;
		dst._pad0        = 0.0f;
	}

	g_pGamePersistent->PublishPhysicalShells(m_publishScratch, outCount);
	m_dirty = false;
}

void CPhysicalShellManager::Clear()
{
	for (u32 i = 0; i < kMaxTotalShells; ++i)
		m_pool[i].used = false;

	m_activeCount       = 0u;
	m_settledCount      = 0u;
	m_nextSeq           = 0u;
	m_dirty             = false;
	m_grokChecked       = false;
	m_hasGrokCasingsMod = false;
	m_metalMtlIdx       = GAMEMTL_NONE_IDX;
	m_fallbackMtlIdx    = GAMEMTL_NONE_IDX;
	m_mtlResolved       = false;
	m_lastClinkMs       = 0u;

	if (g_pGamePersistent)
		g_pGamePersistent->ClearPhysicalShells();
}
