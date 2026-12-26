#include "stdafx.h"
#pragma hdrstop

#include "xr_input.h"
#include "IInputReceiver.h"
//#include "../include/editor/ide.hpp"

#ifndef _EDITOR
# include "xr_input_xinput.h"
#endif

#ifndef HID_USAGE_PAGE_GENERIC
#define HID_USAGE_PAGE_GENERIC ((USHORT)0x01)
#endif
#ifndef HID_USAGE_GENERIC_MOUSE
#define HID_USAGE_GENERIC_MOUSE ((USHORT)0x02)
#endif
#ifndef HID_USAGE_GENERIC_KEYBOARD
#define HID_USAGE_GENERIC_KEYBOARD ((USHORT)0x06)
#endif

CInput* pInput = NULL;
IInputReceiver dummyController;

ENGINE_API float psMouseSens = 1.f;
ENGINE_API float psMouseSensScale = 1.f;
ENGINE_API float psMouseSensVerticalK = 1.f;
ENGINE_API Flags32 psMouseInvert = {FALSE};

float stop_vibration_time = flt_max;

// demonized: configurable buffer sizes for mouse and kb (referenced via extern by console_commands.cpp)
int MOUSEBUFFERSIZE = 1024;
int KEYBOARDBUFFERSIZE = 128;

static bool g_exclusive = false;
extern u32 g_screenmode;

enum ERawMouseKind : u8
{
	RM_MOVE = 0,
	RM_WHEEL = 1,
	RM_BUTTON = 2
};

static void on_error_dialog(bool before)
{
#ifdef INGAME_EDITOR
    if (Device.editor())
        return;
#endif // #ifdef INGAME_EDITOR
	if (!pInput || !g_exclusive)
		return;

	if (before)
	{
		pInput->unacquire();
		return;
	}

	pInput->acquire(true);
}

CInput::CInput(BOOL bExclusive, int deviceForInit)
{
	g_exclusive = !!bExclusive;

	Log("Starting INPUT device...");

	m_keyboardEnabled = false;
	m_mouseEnabled = false;
	m_keyboardAcquired = false;
	m_mouseAcquired = false;
	m_e1Prefix = false;
	m_kbHead = m_kbTail = m_kbCount = 0;
	m_mouseHead = m_mouseTail = m_mouseCount = 0;
	dwCurTime = 0;

	ZeroMemory(&mouse_property, sizeof(mouse_property));
	ZeroMemory(&key_property, sizeof(key_property));
	mouse_property.mouse_dt = 25;

	ZeroMemory(m_rawKeyState, sizeof(m_rawKeyState));
	ZeroMemory(m_kbQueue, sizeof(m_kbQueue));
	ZeroMemory(m_mouseQueue, sizeof(m_mouseQueue));
	ZeroMemory(mouseState, sizeof(mouseState));
	ZeroMemory(KBState, sizeof(KBState));
	ZeroMemory(timeStamp, sizeof(timeStamp));
	ZeroMemory(timeSave, sizeof(timeSave));
	ZeroMemory(offs, sizeof(offs));

	//===================== Dummy pack
	iCapture(&dummyController);

	HWND hwnd =
#ifdef INGAME_EDITOR
		Device.editor() ? Device.editor()->main_handle() :
#endif // #ifdef INGAME_EDITOR
		RDEVICE.m_hWnd;

	RAWINPUTDEVICE rids[2]{};
	UINT ridCount = 0;

	if (deviceForInit & keyboard_device_key)
	{
		rids[ridCount].usUsagePage = HID_USAGE_PAGE_GENERIC;
		rids[ridCount].usUsage = HID_USAGE_GENERIC_KEYBOARD;
		rids[ridCount].dwFlags = 0; // Keep legacy WM_CHAR / WM_KEYDOWN / ImGui / rsAlwaysActive intact
		rids[ridCount].hwndTarget = hwnd;
		++ridCount;
	}

	if (deviceForInit & mouse_device_key)
	{
		rids[ridCount].usUsagePage = HID_USAGE_PAGE_GENERIC;
		rids[ridCount].usUsage = HID_USAGE_GENERIC_MOUSE;
		rids[ridCount].dwFlags = 0; // Keep legacy WM_MOUSEMOVE / cursor / ImGui intact
		rids[ridCount].hwndTarget = hwnd;
		++ridCount;
	}

	if (ridCount > 0)
	{
		if (RegisterRawInputDevices(rids, ridCount, sizeof(RAWINPUTDEVICE)))
		{
			m_keyboardEnabled = !!(deviceForInit & keyboard_device_key);
			m_mouseEnabled = !!(deviceForInit & mouse_device_key);
			m_keyboardAcquired = m_keyboardEnabled;
			m_mouseAcquired = m_mouseEnabled;
			Msg("* INPUT: Win32 Raw Input initialized (keyboard=%d, mouse=%d).",
				m_keyboardEnabled ? 1 : 0, m_mouseEnabled ? 1 : 0);
		}
		else
		{
			Msg("! INPUT: RegisterRawInputDevices failed (err=%u).", GetLastError());
		}
	}

	Debug.set_on_dialog(&on_error_dialog);

#ifdef ENGINE_BUILD
	Device.seqAppActivate.Add(this);
	Device.seqAppDeactivate.Add(this, REG_PRIORITY_HIGH);
	Device.seqFrame.Add(this, REG_PRIORITY_HIGH);
#endif
}

CInput::~CInput(void)
{
#ifdef ENGINE_BUILD
	Device.seqFrame.Remove(this);
	Device.seqAppDeactivate.Remove(this);
	Device.seqAppActivate.Remove(this);
#endif

	RAWINPUTDEVICE rids[2]{};
	UINT ridCount = 0;
	if (m_keyboardEnabled)
	{
		rids[ridCount].usUsagePage = HID_USAGE_PAGE_GENERIC;
		rids[ridCount].usUsage = HID_USAGE_GENERIC_KEYBOARD;
		rids[ridCount].dwFlags = RIDEV_REMOVE;
		rids[ridCount].hwndTarget = nullptr;
		++ridCount;
	}
	if (m_mouseEnabled)
	{
		rids[ridCount].usUsagePage = HID_USAGE_PAGE_GENERIC;
		rids[ridCount].usUsage = HID_USAGE_GENERIC_MOUSE;
		rids[ridCount].dwFlags = RIDEV_REMOVE;
		rids[ridCount].hwndTarget = nullptr;
		++ridCount;
	}
	if (ridCount > 0)
		RegisterRawInputDevices(rids, ridCount, sizeof(RAWINPUTDEVICE));

	m_keyboardEnabled = false;
	m_mouseEnabled = false;
	m_keyboardAcquired = false;
	m_mouseAcquired = false;
}

//-----------------------------------------------------------------------

void CInput::ClearKeyboardQueue()
{
	m_kbHead = 0;
	m_kbTail = 0;
	m_kbCount = 0;
	m_e1Prefix = false;
	ZeroMemory(m_rawKeyState, sizeof(m_rawKeyState));
	ZeroMemory(KBState, sizeof(KBState));
}

void CInput::ClearMouseQueue()
{
	m_mouseHead = 0;
	m_mouseTail = 0;
	m_mouseCount = 0;
}

void CInput::ClearAllRawState()
{
	ClearKeyboardQueue();
	ClearMouseQueue();
	ZeroMemory(mouseState, sizeof(mouseState));
	ZeroMemory(KBState, sizeof(KBState));
	ZeroMemory(timeStamp, sizeof(timeStamp));
	ZeroMemory(timeSave, sizeof(timeSave));
	ZeroMemory(offs, sizeof(offs));
}

void CInput::EnqueueKeyEvent(u16 dik, bool pressed)
{
	if (dik == 0 || dik >= COUNT_KB_BUTTONS)
		return;

	// Deduplicate OS auto-repeat MAKE packets and unmatched BREAK packets
	// so IR_OnKeyboardPress fires once per physical press (matching DirectInput)
	// while IR_OnKeyboardHold handles sustained holds and editor repeat timers.
	if (pressed)
	{
		if (m_rawKeyState[dik])
			return;
		m_rawKeyState[dik] = 1;
	}
	else
	{
		if (!m_rawKeyState[dik])
			return;
		m_rawKeyState[dik] = 0;
	}

	if (m_kbCount == RAW_KB_QUEUE_CAP)
	{
		m_kbHead = (m_kbHead + 1u) % RAW_KB_QUEUE_CAP;
		--m_kbCount;
	}

	SRawKeyEvent& ev = m_kbQueue[m_kbTail];
	ev.dik = dik;
	ev.pressed = pressed ? 0x80u : 0x00u;
	ev.ignored = 0;
	m_kbTail = (m_kbTail + 1u) % RAW_KB_QUEUE_CAP;
	++m_kbCount;
}

void CInput::EnqueueMouseMove(int dx, int dy, u32 ts)
{
	if (dx == 0 && dy == 0)
		return;

	// Coalesce consecutive relative move packets in-place so high-polling mice (4-8 kHz)
	// never overflow the ringbuffer and preserve exact per-axis timestamps.
	if (m_mouseCount > 0)
	{
		const u32 lastIdx = (m_mouseTail + RAW_MOUSE_QUEUE_CAP - 1u) % RAW_MOUSE_QUEUE_CAP;
		SRawMouseEvent& last = m_mouseQueue[lastIdx];
		if (last.kind == RM_MOVE)
		{
			last.dx += dx;
			last.dy += dy;
			if (dx != 0) last.tsX = ts;
			if (dy != 0) last.tsY = ts;
			return;
		}
	}

	if (m_mouseCount == RAW_MOUSE_QUEUE_CAP)
	{
		m_mouseHead = (m_mouseHead + 1u) % RAW_MOUSE_QUEUE_CAP;
		--m_mouseCount;
	}

	SRawMouseEvent& ev = m_mouseQueue[m_mouseTail];
	ev.kind = RM_MOVE;
	ev.button = 0;
	ev.pressed = 0;
	ev.pad = 0;
	ev.dx = dx;
	ev.dy = dy;
	ev.tsX = (dx != 0) ? ts : 0;
	ev.tsY = (dy != 0) ? ts : 0;
	m_mouseTail = (m_mouseTail + 1u) % RAW_MOUSE_QUEUE_CAP;
	++m_mouseCount;
}

void CInput::EnqueueMouseWheel(int delta, u32 ts)
{
	if (delta == 0)
		return;

	if (m_mouseCount > 0)
	{
		const u32 lastIdx = (m_mouseTail + RAW_MOUSE_QUEUE_CAP - 1u) % RAW_MOUSE_QUEUE_CAP;
		SRawMouseEvent& last = m_mouseQueue[lastIdx];
		if (last.kind == RM_WHEEL)
		{
			last.dx += delta;
			last.tsX = ts;
			return;
		}
	}

	if (m_mouseCount == RAW_MOUSE_QUEUE_CAP)
	{
		m_mouseHead = (m_mouseHead + 1u) % RAW_MOUSE_QUEUE_CAP;
		--m_mouseCount;
	}

	SRawMouseEvent& ev = m_mouseQueue[m_mouseTail];
	ev.kind = RM_WHEEL;
	ev.button = 0;
	ev.pressed = 0;
	ev.pad = 0;
	ev.dx = delta;
	ev.dy = 0;
	ev.tsX = ts;
	ev.tsY = 0;
	m_mouseTail = (m_mouseTail + 1u) % RAW_MOUSE_QUEUE_CAP;
	++m_mouseCount;
}

void CInput::EnqueueMouseButton(u8 button, bool pressed, u32 ts)
{
	if (button >= COUNT_MOUSE_BUTTONS)
		return;

	if (m_mouseCount == RAW_MOUSE_QUEUE_CAP)
	{
		m_mouseHead = (m_mouseHead + 1u) % RAW_MOUSE_QUEUE_CAP;
		--m_mouseCount;
	}

	SRawMouseEvent& ev = m_mouseQueue[m_mouseTail];
	ev.kind = RM_BUTTON;
	ev.button = button;
	ev.pressed = pressed ? 1u : 0u;
	ev.pad = 0;
	ev.dx = 0;
	ev.dy = 0;
	ev.tsX = ts;
	ev.tsY = 0;
	m_mouseTail = (m_mouseTail + 1u) % RAW_MOUSE_QUEUE_CAP;
	++m_mouseCount;
}

void CInput::OnRawInput(LPARAM lParam)
{
	if (!lParam)
		return;

	alignas(RAWINPUT) BYTE stackBuf[128];
	UINT cbSize = sizeof(stackBuf);
	const HRAWINPUT hRaw = reinterpret_cast<HRAWINPUT>(lParam);

	xr_vector<BYTE> dynBuf;
	const RAWINPUT* raw = nullptr;

	UINT res = GetRawInputData(hRaw, RID_INPUT, stackBuf, &cbSize, sizeof(RAWINPUTHEADER));
	if (res != static_cast<UINT>(-1))
	{
		raw = reinterpret_cast<const RAWINPUT*>(stackBuf);
	}
	else
	{
		if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || cbSize <= sizeof(stackBuf) || cbSize > 65536u)
			return;
		dynBuf.resize(cbSize);
		res = GetRawInputData(hRaw, RID_INPUT, dynBuf.data(), &cbSize, sizeof(RAWINPUTHEADER));
		if (res == static_cast<UINT>(-1))
			return;
		raw = reinterpret_cast<const RAWINPUT*>(dynBuf.data());
	}

	if (raw->header.dwType == RIM_TYPEKEYBOARD)
	{
		if (!m_keyboardEnabled || !m_keyboardAcquired)
			return;

		const RAWKEYBOARD& kb = raw->data.keyboard;
		USHORT sc = kb.MakeCode;
		USHORT flags = kb.Flags;
		const bool pressed = (flags & RI_KEY_BREAK) == 0;

		if (sc == 0 || sc == KEYBOARD_OVERRUN_MAKE_CODE)
			return;

		if ((sc & 0xFF00u) == 0xE000u)
		{
			flags |= RI_KEY_E0;
			sc &= 0x00FFu;
			if (sc == 0 || sc == KEYBOARD_OVERRUN_MAKE_CODE)
				return;
		}

		const bool e0 = (flags & RI_KEY_E0) != 0;
		const bool e1 = (flags & RI_KEY_E1) != 0;

		// Handle E1 Pause sequence (0xE1 0x1D 0x45) -> single DIK_PAUSE (0xC5)
		if (e1)
		{
			if (sc == 0x1D)
			{
				m_e1Prefix = true;
				return;
			}
			if (sc == 0x45)
			{
				m_e1Prefix = false;
				EnqueueKeyEvent(DIK_PAUSE, pressed);
				return;
			}
			m_e1Prefix = false;
			return;
		}

		if (m_e1Prefix)
		{
			m_e1Prefix = false;
			if (!e0 && sc == 0x45)
			{
				EnqueueKeyEvent(DIK_PAUSE, pressed);
				return;
			}
		}

		// Drop synthetic fake-shift packets emitted by PrintScreen/arrow keys under NumLock
		if (e0 && (sc == 0x2A || sc == 0x36))
			return;

		u16 dik = 0;
		if ((e0 && sc == 0x37) || (!e0 && sc == 0x54))
			dik = DIK_SYSRQ; // 0xB7 (PrintScreen and Alt+PrintScreen SysRq)
		else if (sc == 0x45)
			dik = (kb.VKey == VK_PAUSE) ? DIK_PAUSE : DIK_NUMLOCK; // disambiguate RDP/VM E0+0x45 NumLock vs Pause
		else if (e0)
			dik = static_cast<u16>(0x80u | (sc & 0x7Fu));
		else
			dik = static_cast<u16>(sc & 0x7Fu);

		EnqueueKeyEvent(dik, pressed);
	}
	else if (raw->header.dwType == RIM_TYPEMOUSE)
	{
		if (!m_mouseEnabled || !m_mouseAcquired)
			return;

		const RAWMOUSE& m = raw->data.mouse;
		const u32 ts = RDEVICE.TimerAsync_MMT();

		// Only consume relative deltas (ignore absolute tablet/RDP coordinates)
		if (!(m.usFlags & MOUSE_MOVE_ABSOLUTE) && (m.lLastX != 0 || m.lLastY != 0))
			EnqueueMouseMove(static_cast<int>(m.lLastX), static_cast<int>(m.lLastY), ts);

		const USHORT bf = m.usButtonFlags;
		if (bf & RI_MOUSE_BUTTON_1_DOWN) EnqueueMouseButton(0, true, ts);
		if (bf & RI_MOUSE_BUTTON_1_UP)   EnqueueMouseButton(0, false, ts);
		if (bf & RI_MOUSE_BUTTON_2_DOWN) EnqueueMouseButton(1, true, ts);
		if (bf & RI_MOUSE_BUTTON_2_UP)   EnqueueMouseButton(1, false, ts);
		if (bf & RI_MOUSE_BUTTON_3_DOWN) EnqueueMouseButton(2, true, ts);
		if (bf & RI_MOUSE_BUTTON_3_UP)   EnqueueMouseButton(2, false, ts);
		if (bf & RI_MOUSE_BUTTON_4_DOWN) EnqueueMouseButton(3, true, ts);
		if (bf & RI_MOUSE_BUTTON_4_UP)   EnqueueMouseButton(3, false, ts);
		if (bf & RI_MOUSE_BUTTON_5_DOWN) EnqueueMouseButton(4, true, ts);
		if (bf & RI_MOUSE_BUTTON_5_UP)   EnqueueMouseButton(4, false, ts);

		if (bf & RI_MOUSE_WHEEL)
		{
			const int wheelDelta = static_cast<int>(static_cast<SHORT>(m.usButtonData));
			if (wheelDelta != 0)
				EnqueueMouseWheel(wheelDelta, ts);
		}
	}
}

//-----------------------------------------------------------------------

void CInput::SetAllAcquire(BOOL bAcquire)
{
	SetMouseAcquire(bAcquire);
	SetKBDAcquire(bAcquire);
}

void CInput::SetMouseAcquire(BOOL bAcquire)
{
	if (!m_mouseEnabled)
		return;
	m_mouseAcquired = !!bAcquire;
	ClearMouseQueue();
}

void CInput::SetKBDAcquire(BOOL bAcquire)
{
	if (!m_keyboardEnabled)
		return;
	m_keyboardAcquired = !!bAcquire;
	ClearKeyboardQueue();
}

//-----------------------------------------------------------------------
BOOL b_altF4 = FALSE;

void CInput::KeyUpdate()
{
	if (b_altF4) return;
	if (!m_keyboardEnabled || !m_keyboardAcquired) return;

	SRawKeyEvent events[RAW_KB_QUEUE_CAP];
	const u32 dwElements = m_kbCount;
	for (u32 i = 0; i < dwElements; ++i)
	{
		events[i] = m_kbQueue[m_kbHead];
		m_kbHead = (m_kbHead + 1u) % RAW_KB_QUEUE_CAP;
	}
	m_kbCount = 0;

	bool b_dik_pause_was_pressed = false;
#ifndef _EDITOR
	bool b_alt_tab = false;
	bool alt_down = (KBState[DIK_RMENU] || KBState[DIK_LMENU]);
#endif
	for (u32 idx = 0; idx < dwElements; idx++)
	{
		const u32 ofs = events[idx].dik;
		const bool pressed = (events[idx].pressed & 0x80u) != 0;
		if (ofs == DIK_PAUSE)
		{
			if (pressed)
				b_dik_pause_was_pressed = true;

			if (b_dik_pause_was_pressed && !pressed)
			{
				events[idx].ignored = 1;
				KBState[DIK_PAUSE] = 0;
				continue; // skip one-frame pause key on-off switch
			}
		}
		if (ofs < COUNT_KB_BUTTONS)
			KBState[ofs] = events[idx].pressed & 0x80u;
#ifndef _EDITOR
		alt_down = (KBState[DIK_RMENU] || KBState[DIK_LMENU]);
		if (!b_altF4 && pressed && ofs == DIK_F4 && alt_down)
		{
			b_altF4 = TRUE;
			Engine.Event.Defer("KERNEL:disconnect");
			Engine.Event.Defer("KERNEL:quit");
		}
		if (!pressed && ofs == DIK_TAB && alt_down)
			b_alt_tab = true;
#endif
	}

#ifndef _EDITOR
	if (!b_altF4 && KBState[DIK_F4] && (KBState[DIK_RMENU] || KBState[DIK_LMENU]))
	{
		b_altF4 = TRUE;
		Engine.Event.Defer("KERNEL:disconnect");
		Engine.Event.Defer("KERNEL:quit");
	}
#endif
	if (b_altF4) return;

#ifndef _EDITOR
	if (Device.dwPrecacheFrame == 0)
#endif
	{
		for (u32 i = 0; i < dwElements; i++)
		{
			if (events[i].ignored)
				continue;

			const DWORD key = events[i].dik;
			if (events[i].pressed & 0x80u)
				cbStack.back()->IR_OnKeyboardPress(key);
			else
			{
				cbStack.back()->IR_OnKeyboardRelease(key);
#ifndef _EDITOR
				if (key == DIK_TAB && (iGetAsyncKeyState(DIK_RMENU) || iGetAsyncKeyState(DIK_LMENU)))
					b_alt_tab = true;
#endif
			}
		}

		for (u32 i = 0; i < COUNT_KB_BUTTONS; i++)
			if (KBState[i])
				cbStack.back()->IR_OnKeyboardHold(i);
	}

#ifndef _EDITOR
	if (b_alt_tab)
	{
		BOOL fullscreen = (g_screenmode == 2);
		if (fullscreen)
			SendMessage(Device.m_hWnd, WM_SYSCOMMAND, SC_MINIMIZE, 0);
	}
#endif
}

void CInput::resetMouseState()
{
	for (int i = 0; i < COUNT_MOUSE_BUTTONS; i++)
	{
		mouseState[i] = 0;
	}
}

bool CInput::get_dik_name(int dik, LPSTR dest_str, int dest_sz)
{
	if (!dest_str || dest_sz <= 0 || dik <= 0 || dik >= COUNT_KB_BUTTONS)
		return false;

	LONG lParam = 0;
	if (dik == DIK_PAUSE)
	{
		// Win32 GetKeyNameTextW uses scancode 0x45 WITHOUT extended bit for Pause
		lParam = (0x45L << 16);
	}
	else if (dik == DIK_NUMLOCK)
	{
		// Win32 GetKeyNameTextW uses scancode 0x45 WITH extended bit for Num Lock
		lParam = (0x45L << 16) | (1L << 24);
	}
	else if (dik == DIK_SYSRQ)
	{
		lParam = (0x37L << 16) | (1L << 24);
	}
	else
	{
		lParam = (static_cast<LONG>(dik & 0x7F) << 16) | ((dik & 0x80) ? (1L << 24) : 0L);
	}

	wchar_t wname[128]{};
	const int len = GetKeyNameTextW(lParam, wname, static_cast<int>(std::size(wname)));
	if (len <= 0)
		return false;

	// Prefer CP1251 for X-Ray UI fonts when lossless; fall back to CP_ACP for non-Cyrillic Western layouts
	BOOL usedDefault = FALSE;
	int cnt = WideCharToMultiByte(1251, WC_NO_BEST_FIT_CHARS, wname, -1, dest_str, dest_sz, NULL, &usedDefault);
	if (cnt <= 0 || usedDefault)
	{
		cnt = WideCharToMultiByte(CP_ACP, 0, wname, -1, dest_str, dest_sz, NULL, NULL);
		if (cnt <= 0)
		{
			Msg("! cant convert dik_name for dik[%d], prop=[%S]", dik, wname);
			return false;
		}
	}
	return true;
}

bool CInput::dik_to_text(int dik, bool shift, bool caps, bool ctrl, bool alt, bool altgr, LPSTR dest, int dest_sz)
{
	if (!dest || dest_sz <= 1 || dik <= 0 || dik >= COUNT_KB_BUTTONS)
		return false;

	dest[0] = 0;

	const UINT baseScan = static_cast<UINT>(dik) & 0x7Fu;
	const UINT mapScan = (dik & 0x80) ? (0xE000u | baseScan) : baseScan;
	const HKL hkl = GetKeyboardLayout(0);

	// Convert scan code -> virtual key according to current layout
	const UINT vk = MapVirtualKeyEx(mapScan, MAPVK_VSC_TO_VK_EX, hkl);
	if (vk == 0)
		return false;

	BYTE ks[256] = {};
	if (shift) ks[VK_SHIFT] = 0x80;
	if (ctrl)  ks[VK_CONTROL] = 0x80;
	if (alt)   ks[VK_MENU] = 0x80;
	if (caps)  ks[VK_CAPITAL] = 0x01;

	// AltGr (usually Right Alt) on Windows behaves like Ctrl+Alt
	if (altgr)
	{
		ks[VK_CONTROL] = 0x80;
		ks[VK_MENU] = 0x80;
	}

	wchar_t wbuf[8] = {};
	// Pass 7-bit baseScan (bit 15 clear) so ToUnicodeEx treats the key as pressed, not released
	const int rc = ToUnicodeEx(vk, baseScan, ks, wbuf, (int)std::size(wbuf), 0, hkl);

	if (rc <= 0)
	{
		// Dead key: clear keyboard state in ToUnicodeEx internal buffer
		if (rc == -1)
		{
			BYTE ks0[256] = {};
			wchar_t dummy[8] = {};
			ToUnicodeEx(vk, baseScan, ks0, dummy, (int)std::size(dummy), 0, hkl);
		}
		return false;
	}

	// Filter control chars
	if (wbuf[0] < 0x20)
		return false;

	// Convert produced Unicode to CP1251
	BOOL usedDefault = FALSE;
	const int mb = WideCharToMultiByte(1251, WC_NO_BEST_FIT_CHARS, wbuf, rc, dest, dest_sz - 1, "?", &usedDefault);
	if (mb <= 0)
		return false;

	// Null-terminate
	dest[mb] = 0;

	// If UI cannot represent it in CP1251, prevent cyrillic output
	if (usedDefault)
		return false;

	return true;
}

#define MOUSE_1 (0xED + 100)
#define MOUSE_8 (0xED + 107)

BOOL CInput::iGetAsyncKeyState(int dik)
{
	if (dik >= 0 && dik < COUNT_KB_BUTTONS)
		return !!KBState[dik];
	else if (dik >= MOUSE_1 && dik <= MOUSE_8)
	{
		int mk = dik - MOUSE_1;
		return iGetAsyncBtnState(mk);
	}
	else
		return FALSE; //unknown key ???
}

BOOL CInput::iGetAsyncBtnState(int btn)
{
	if (btn < 0 || btn >= COUNT_MOUSE_BUTTONS)
		return FALSE;
	if ((btn == 0 || btn == 1) && !!GetSystemMetrics(SM_SWAPBUTTON))
		btn = btn == 0 ? 1 : 0;
	return !!mouseState[btn];
}

void CInput::MouseUpdate()
{
	if (!m_mouseEnabled || !m_mouseAcquired)
		return;

	SRawMouseEvent events[RAW_MOUSE_QUEUE_CAP];
	const u32 dwElements = m_mouseCount;
	for (u32 i = 0; i < dwElements; ++i)
	{
		events[i] = m_mouseQueue[m_mouseHead];
		m_mouseHead = (m_mouseHead + 1u) % RAW_MOUSE_QUEUE_CAP;
	}
	m_mouseCount = 0;

#ifndef _EDITOR
	if (Device.dwPrecacheFrame)
		return;
#endif
	BOOL mouse_prev[COUNT_MOUSE_BUTTONS];
	for (int i = 0; i < COUNT_MOUSE_BUTTONS; ++i)
		mouse_prev[i] = mouseState[i];

	const bool bSwitched = !!GetSystemMetrics(SM_SWAPBUTTON);

	offs[0] = offs[1] = offs[2] = 0;
	for (u32 i = 0; i < dwElements; i++)
	{
		const SRawMouseEvent& ev = events[i];
		switch (ev.kind)
		{
		case RM_MOVE:
			offs[0] += ev.dx;
			offs[1] += ev.dy;
			if (ev.tsX) timeStamp[0] = ev.tsX;
			if (ev.tsY) timeStamp[1] = ev.tsY;
			break;
		case RM_WHEEL:
			offs[2] += ev.dx;
			timeStamp[2] = ev.tsX;
			break;
		case RM_BUTTON:
			if (ev.button < COUNT_MOUSE_BUTTONS)
			{
				const int logicalBtn =
					(ev.button == 0) ? (bSwitched ? 1 : 0) :
					(ev.button == 1) ? (bSwitched ? 0 : 1) :
					static_cast<int>(ev.button);
				if (ev.pressed)
				{
					mouseState[ev.button] = TRUE;
					cbStack.back()->IR_OnMousePress(logicalBtn);
				}
				else
				{
					mouseState[ev.button] = FALSE;
					cbStack.back()->IR_OnMouseRelease(logicalBtn);
				}
			}
			break;
		}
	}

	if (mouseState[0] && mouse_prev[0])
		cbStack.back()->IR_OnMouseHold(bSwitched ? 1 : 0);
	if (mouseState[1] && mouse_prev[1])
		cbStack.back()->IR_OnMouseHold(bSwitched ? 0 : 1);
	for (int btn = 2; btn < COUNT_MOUSE_BUTTONS; ++btn)
	{
		if (mouseState[btn] && mouse_prev[btn])
			cbStack.back()->IR_OnMouseHold(btn);
	}

	if (dwElements)
	{
		if (offs[0] || offs[1]) cbStack.back()->IR_OnMouseMove(offs[0], offs[1]);
		if (offs[2]) cbStack.back()->IR_OnMouseWheel(offs[2]);
	}
	else
	{
		if (timeStamp[1] && ((dwCurTime - timeStamp[1]) >= mouse_property.mouse_dt))
			cbStack.back()->IR_OnMouseStop(DIMOFS_Y, timeStamp[1] = 0);
		if (timeStamp[0] && ((dwCurTime - timeStamp[0]) >= mouse_property.mouse_dt))
			cbStack.back()->IR_OnMouseStop(DIMOFS_X, timeStamp[0] = 0);
	}
}

//-------------------------------------------------------
void CInput::iCapture(IInputReceiver* p)
{
	VERIFY(p);
	if (m_mouseEnabled) MouseUpdate();
	if (m_keyboardEnabled) KeyUpdate();

	// change focus
	if (!cbStack.empty())
		cbStack.back()->IR_OnDeactivate();
	cbStack.push_back(p);
	cbStack.back()->IR_OnActivate();

	// prepare for _new_ controller
	ZeroMemory(timeStamp, sizeof(timeStamp));
	ZeroMemory(timeSave, sizeof(timeSave));
	ZeroMemory(offs, sizeof(offs));
}

void CInput::iRelease(IInputReceiver* p)
{
	if (cbStack.empty())
		return;

	if (p == cbStack.back())
	{
		cbStack.pop_back();
		p->IR_OnDeactivate();
		if (!cbStack.empty())
			cbStack.back()->IR_OnActivate();
	}
	else
	{
		// we are not topmost receiver, so remove the nearest one
		u32 cnt = cbStack.size();
		for (; cnt > 0; --cnt)
			if (cbStack[cnt - 1] == p)
			{
				xr_vector<IInputReceiver*>::iterator it = cbStack.begin();
				std::advance(it, cnt - 1);
				cbStack.erase(it);
				if ((cnt - 1) < cbStack.size())
					cbStack[cnt - 1]->IR_OnReleasedBelow(p);
				break;
			}
	}
}

void CInput::OnAppActivate(void)
{
	if (CurrentIR())
		CurrentIR()->IR_OnActivate();

	SetAllAcquire(true);
	ClearAllRawState();
}

void CInput::OnAppDeactivate(void)
{
	if (CurrentIR())
		CurrentIR()->IR_OnDeactivate();

	SetAllAcquire(false);
	ClearAllRawState();
}

void CInput::DeactivateSoft()
{
	if (CurrentIR())
		CurrentIR()->IR_OnDeactivate();

	ClearAllRawState();
}

void CInput::OnFrame(void)
{
	PROF_EVENT("CInput::OnFrame", PROF_CAT(Input));
	RDEVICE.Statistic->Input.Begin();
	dwCurTime = RDEVICE.TimerAsync_MMT();
#ifndef _EDITOR
	if (Device.m_pRender)
		Device.m_pRender->LowLatencyInputSample();
#endif
	if (m_keyboardEnabled) KeyUpdate();
	if (m_mouseEnabled) MouseUpdate();
	RDEVICE.Statistic->Input.End();
}

IInputReceiver* CInput::CurrentIR()
{
	if (cbStack.size())
		return cbStack.back();
	else
		return NULL;
}

// Returns the receiver directly below p in the input stack,
// or nullptr if p is not in the stack or nothing is below it.
IInputReceiver* CInput::ReceiverBelow(IInputReceiver* p)
{
	for (u32 i = cbStack.size(); i > 1; --i)
		if (cbStack[i - 1] == p)
			return cbStack[i - 2];
	return nullptr;
}

void CInput::unacquire()
{
	SetAllAcquire(FALSE);
}

void CInput::acquire(const bool& exclusive)
{
	g_exclusive = exclusive;
	SetAllAcquire(TRUE);
}

void CInput::exclusive_mode(const bool& exclusive)
{
	g_exclusive = exclusive;
	unacquire();
	acquire(exclusive);
}

bool CInput::get_exclusive_mode()
{
	return g_exclusive;
}

void CInput::feedback(u16 s1, u16 s2, float time)
{
	stop_vibration_time = RDEVICE.fTimeGlobal + time;
#ifndef _EDITOR
	//. set_vibration (s1, s2);
#endif
}
