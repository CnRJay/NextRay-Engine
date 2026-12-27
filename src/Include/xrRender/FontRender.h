#ifndef FontRender_included
#define FontRender_included
#pragma once

class CGameFont;

class IFontRender
{
public:
	virtual ~IFontRender() { ; }

	virtual void Initialize(LPCSTR cShader, LPCSTR cTexture) = 0;
	virtual void InitializeMsdf(LPCSTR cShader, LPCSTR cTexture) { Initialize(cShader, cTexture); }
	virtual void OnRender(CGameFont& owner) = 0;
	virtual bool SupportsMsdf() const { return false; }
};

#endif	//	FontRender_included
