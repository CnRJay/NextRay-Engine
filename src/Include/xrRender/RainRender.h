#ifndef RainRender_included
#define RainRender_included
#pragma once

class CEffect_Rain;
//struct Fsphere;

#include "../../xrCore/_sphere.h"

class IRainRender
{
public:
	virtual ~IRainRender() { ; }
	virtual void Copy(IRainRender& _in) = 0;

	virtual void Render(CEffect_Rain& owner) = 0;

	virtual const Fsphere& GetDropBounds() const = 0;

	virtual bool GetSSFXRainParams(float& drop_speed, int& max_particles, float& rain_radius) const { return false; }
};

#endif	//	RainRender_included
