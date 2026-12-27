#pragma once

#include "customzone.h"
#include "script_export_space.h"

class CMosquitoBald : public CCustomZone
{
private:
	typedef CCustomZone inherited;
public:
	CMosquitoBald();
	virtual ~CMosquitoBald();

	virtual void Load(LPCSTR section);

	virtual void Affect(SZoneObjectInfo* O);
	virtual u32 GetGravLensKind() const override
	{
		return (m_eHitTypeBlowout == ALife::eHitTypeStrike) ? 0u : u32(-1);
	}

protected:
	virtual bool BlowoutState();
	virtual void UpdateSecondaryHit();
	//для того чтобы blowout обновился один раз
	//после того как зона перключилась в другое состояние
	bool m_bLastBlowoutUpdate;

DECLARE_SCRIPT_REGISTER_FUNCTION
};
