#ifndef __XR_INPUT__
#define __XR_INPUT__

#define DIRECTINPUT_VERSION 0x0800
#include <dinput.h>

class ENGINE_API IInputReceiver;

//\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\
//описание класса
const int mouse_device_key = 1;
const int keyboard_device_key = 2;
const int all_device_key = mouse_device_key | keyboard_device_key;
const int default_key = mouse_device_key | keyboard_device_key;

class ENGINE_API CInput
#ifndef M_BORLAND
	:
	public pureFrame,
	public pureAppActivate,
	public pureAppDeactivate
#endif
{
public:
	enum
	{
		COUNT_MOUSE_BUTTONS = 8,
		COUNT_MOUSE_AXIS = 3,
		COUNT_KB_BUTTONS = 256,
		RAW_KB_QUEUE_CAP = 512,
		RAW_MOUSE_QUEUE_CAP = 512
	};

	struct sxr_mouse
	{
		DIDEVCAPS capabilities;
		DIDEVICEINSTANCE deviceInfo;
		DIDEVICEOBJECTINSTANCE objectInfo;
		u32 mouse_dt;
	};

	struct sxr_key
	{
		DIDEVCAPS capabilities;
		DIDEVICEINSTANCE deviceInfo;
		DIDEVICEOBJECTINSTANCE objectInfo;
	};

private:
	struct SRawKeyEvent
	{
		u16 dik;
		u8 pressed;
		u8 ignored;
	};

	struct SRawMouseEvent
	{
		u8 kind; // 0 = move, 1 = wheel, 2 = button
		u8 button;
		u8 pressed;
		u8 pad;
		int dx;
		int dy;
		u32 tsX;
		u32 tsY;
	};

	BENCH_SEC_SCRAMBLEMEMBER1
	bool m_keyboardEnabled;
	bool m_mouseEnabled;
	bool m_keyboardAcquired;
	bool m_mouseAcquired;
	bool m_e1Prefix;

	u8 m_rawKeyState[COUNT_KB_BUTTONS];
	SRawKeyEvent m_kbQueue[RAW_KB_QUEUE_CAP];
	u32 m_kbHead;
	u32 m_kbTail;
	u32 m_kbCount;

	SRawMouseEvent m_mouseQueue[RAW_MOUSE_QUEUE_CAP];
	u32 m_mouseHead;
	u32 m_mouseTail;
	u32 m_mouseCount;

	//----------------------
	u32 timeStamp[COUNT_MOUSE_AXIS];
	u32 timeSave[COUNT_MOUSE_AXIS];
	int offs[COUNT_MOUSE_AXIS];
	BOOL mouseState[COUNT_MOUSE_BUTTONS];

	//----------------------
	BOOL KBState[COUNT_KB_BUTTONS];

	// xr_stack<IInputReceiver*> cbStack;
	xr_vector<IInputReceiver*> cbStack;

	void EnqueueKeyEvent(u16 dik, bool pressed);
	void EnqueueMouseMove(int dx, int dy, u32 ts);
	void EnqueueMouseWheel(int delta, u32 ts);
	void EnqueueMouseButton(u8 button, bool pressed, u32 ts);
	void ClearKeyboardQueue();
	void ClearMouseQueue();
	void ClearAllRawState();

	void MouseUpdate();
	void KeyUpdate();

public:
	void OnRawInput(LPARAM lParam);
	void resetMouseState();
	sxr_mouse mouse_property;
	sxr_key key_property;
	u32 dwCurTime;

	void SetAllAcquire(BOOL bAcquire = TRUE);
	void SetMouseAcquire(BOOL bAcquire);
	void SetKBDAcquire(BOOL bAcquire);

	void iCapture(IInputReceiver* pc);
	void iRelease(IInputReceiver* pc);
	BOOL iGetAsyncKeyState(int dik);
	BOOL iGetAsyncBtnState(int btn);
	void iGetLastMouseDelta(Ivector2& p) { p.set(offs[0], offs[1]); }

	CInput(BOOL bExclusive = true, int deviceForInit = default_key);
	~CInput();

	virtual void _BCL OnFrame(void);
	virtual void OnAppActivate(void);
	virtual void OnAppDeactivate(void);
	void DeactivateSoft();

	IInputReceiver* CurrentIR();
	IInputReceiver* ReceiverBelow(IInputReceiver* p);

public:
	void exclusive_mode(const bool& exclusive);
	bool get_exclusive_mode();
	void unacquire();
	void acquire(const bool& exclusive);
	bool get_dik_name(int dik, LPSTR dest, int dest_sz);
	bool dik_to_text(int dik, bool shift, bool caps, bool ctrl, bool alt, bool altgr, LPSTR dest, int dest_sz);

	void feedback(u16 s1, u16 s2, float time);
};

extern ENGINE_API CInput* pInput;

#endif //__XR_INPUT__
