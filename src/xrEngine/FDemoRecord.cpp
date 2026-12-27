#include "stdafx.h"
#include "igame_level.h"
#include "x_ray.h"

#include "gamefont.h"
#include "fDemoRecord.h"
#include "xr_ioconsole.h"
#include "xr_input.h"
#include "xr_object.h"
#include "render.h"
#include "CustomHUD.h"
#include "CameraManager.h"
#include "Environment.h"
#include "IGame_Persistent.h"
#include "../xrGame/UICursor.h"
#include <imgui.h>
#include <cstdarg>
#include <cmath>

extern BOOL g_bDisableRedText;
extern ENGINE_API BOOL bShowPauseString;
static Flags32 s_hud_flag = {0};
static Flags32 s_dev_flags = {0};

BOOL stored_weapon;
BOOL stored_cross;
BOOL stored_red_text;

CDemoRecord* xrDemoRecord = 0;
CDemoRecord* CDemoRecord::s_activePhotoMode = nullptr;
CDemoRecord::force_position CDemoRecord::g_position = { false, {0, 0, 0} };
CDemoRecord::force_direction CDemoRecord::g_direction = {false, {0, 0, 0}};

static constexpr u32 kPhotoSamplePresets[5] = { 1u, 8u, 16u, 32u, 64u };

Fbox curr_lm_fbox;

void setup_lm_screenshot_matrices()
{
	psHUD_Flags.assign(0);

	// build camera matrix
	Fbox bb = curr_lm_fbox;
	bb.getcenter(Device.vCameraPosition);

	Device.vCameraDirection.set(0.f, -1.f, 0.f);
	Device.vCameraTop.set(0.f, 0.f, 1.f);
	Device.vCameraRight.set(1.f, 0.f, 0.f);
	Device.mView.build_camera_dir(Device.vCameraPosition, Device.vCameraDirection, Device.vCameraTop);

	bb.xform(Device.mView);
	// build project matrix
	Device.mProject.build_projection_ortho(bb.max.x - bb.min.x,
	                                       bb.max.y - bb.min.y,
	                                       bb.min.z,
	                                       bb.max.z);
}

Fbox get_level_screenshot_bound()
{
	Fbox res = g_pGameLevel->ObjectSpace.GetBoundingVolume();
	if (g_pGameLevel->pLevel->section_exist("level_map"))
	{
		Fvector4 res2d = g_pGameLevel->pLevel->r_fvector4("level_map", "bound_rect");
		res.min.x = res2d.x;
		res.min.z = res2d.y;

		res.max.x = res2d.z;
		res.max.z = res2d.w;
	}

	return res;
}

void _InitializeFont(CGameFont*& F, LPCSTR section, u32 flags);

void CDemoRecord::SetToast(const char* fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	vsnprintf_s(m_szToast, sizeof(m_szToast), _TRUNCATE, fmt, args);
	va_end(args);
	m_fToastTimer = 2.2f;
}

void CDemoRecord::ToggleWorldPause()
{
	if (!Device.Paused())
	{
		m_bSavedPauseString = bShowPauseString;
		Device.Pause(TRUE, TRUE, TRUE, "demo_record");
		bShowPauseString = FALSE;
		m_bPausedByCam = true;
		SetToast("World: PAUSED (free-fly active)");
	}
	else
	{
		Device.Pause(FALSE, TRUE, TRUE, "demo_record");
		bShowPauseString = m_bSavedPauseString;
		m_bPausedByCam = false;
		SetToast("World: LIVE");
	}
}

void CDemoRecord::ToggleHudHidden()
{
	if (!m_bHudHidden)
	{
		m_SavedHudFlags.assign(psHUD_Flags);
		psHUD_Flags.assign(0);
		m_bHudHidden = true;
		SetToast("HUD: Hidden");
	}
	else
	{
		psHUD_Flags.assign(m_SavedHudFlags);
		m_bHudHidden = false;
		SetToast("HUD: Visible");
	}
}

CDemoRecord::CDemoRecord(const char* name, float life_time, BOOL return_ctrl_inputs) : CEffectorCam(cefDemo, life_time/*,FALSE*/)
{
	stored_red_text = g_bDisableRedText;
	g_bDisableRedText = TRUE;
	m_iLMScreenshotFragment = -1;
	m_b_redirect_input_to_level = false;
	isInputBlocked = FALSE;
	pDemoRecords = nullptr;

	// UE5-style Debug Camera defaults
	m_RealTimer.Start();
	m_fLastRealTime = 0.f;
	m_fFlySpeed = 10.f;
	m_fDefaultFov = clampr(Device.fFOV > 10.f ? Device.fFOV : 75.f, 40.f, 120.f);
	m_fFov = m_fDefaultFov;
	m_fTargetFov = m_fDefaultFov;
	m_fMouseDeltaX = 0.f;
	m_fMouseDeltaY = 0.f;
	m_bShowHelp = false;
	m_bSmoothMode = false;
	m_bHudHidden = false;
	m_bPausedByCam = false;
	m_bSavedPauseString = bShowPauseString;
	m_SavedHudFlags.assign(psHUD_Flags);
	m_fToastTimer = 0.f;
	m_szToast[0] = 0;

	m_bPhotoMode = false;
	m_bPhotoUiOpen = false;
	m_bPhotoUiWasOpenBeforeCapture = false;
	m_iPhotoSamplePreset = 2; // 16 samples default on DX12
	m_iPhotoFormat = 0;       // PNG default
	m_szPhotoStatus[0] = 0;

	_unlink(name);
	file = FS.w_open(name);
	if (file)
	{
		g_position.set_position = false;
		IR_Capture(); // capture input
		m_Camera.invert(Device.mView);
		m_fCameraBoundary = 100.f;

		// parse yaw
		Fvector& dir = m_Camera.k;
		Fvector DYaw;
		DYaw.set(dir.x, 0.f, dir.z);
		DYaw.normalize_safe();
		if (DYaw.x < 0) m_HPB.x = acosf(clampr(DYaw.z, -1.f, 1.f));
		else m_HPB.x = 2 * PI - acosf(clampr(DYaw.z, -1.f, 1.f));

		// parse pitch
		dir.normalize_safe();
		m_HPB.y = asinf(clampr(dir.y, -1.f, 1.f));
		m_HPB.z = 0;

		if (return_ctrl_inputs)
		{
			m_Actor_Position.set(m_Camera.c.x, m_Camera.c.y, m_Camera.c.z);
			float distanceInFrontOfActor = 3.0f;
			Fvector cameraOffset = m_Camera.k;
			cameraOffset.mul(-distanceInFrontOfActor);
			m_Camera.c.add(m_Actor_Position, cameraOffset);
			m_Position.set(m_Camera.c);
		}
		else
		{
			m_Position.set(m_Camera.c);
			m_Actor_Position.set(m_Camera.c.x, m_Camera.c.y, m_Camera.c.z);
		}
		m_fGroundPosition = m_Actor_Position.y - 1.0f;
		m_vVelocity.set(0, 0, 0);
		m_vAngularVelocity.set(0, 0, 0);
		iCount = 0;

		m_vT.set(0, 0, 0);
		m_vR.set(0, 0, 0);
		m_bMakeCubeMap = FALSE;
		m_bMakeScreenshot = FALSE;
		m_bMakeLevelMap = FALSE;
		this->return_ctrl_inputs = return_ctrl_inputs;
		m_CameraBoundaryEnabled = FALSE;
		m_fSpeed0 = pSettings->r_float("demo_record", "speed0");
		m_fSpeed1 = pSettings->r_float("demo_record", "speed1");
		m_fSpeed2 = pSettings->r_float("demo_record", "speed2");
		m_fSpeed3 = pSettings->r_float("demo_record", "speed3");
		m_fAngSpeed0 = pSettings->r_float("demo_record", "ang_speed0");
		m_fAngSpeed1 = pSettings->r_float("demo_record", "ang_speed1");
		m_fAngSpeed2 = pSettings->r_float("demo_record", "ang_speed2");
		m_fAngSpeed3 = pSettings->r_float("demo_record", "ang_speed3");

		Device.seqRender.Add(this, REG_PRIORITY_LOW);
		SetToast("Debug Cam | WASD+EQ/Space/Ctrl | Wheel: Speed (%.1f m/s) | F1: Help | Enter: Teleport", m_fFlySpeed);
	}
	else
	{
		fLifeTime = -1;
	}
}

CDemoRecord::CDemoRecord(const char* name, xr_unordered_set<CDemoRecord*>* pDemoRecords, BOOL isInputBlocked, float life_time, BOOL return_ctrl_inputs) : CDemoRecord(name, life_time, return_ctrl_inputs)
{
	pDemoRecords->insert(this);
	this->pDemoRecords = pDemoRecords;
	this->isInputBlocked = isInputBlocked;
	this->return_ctrl_inputs = return_ctrl_inputs;
	if (!file)
	{
		StopDemo();
	}
	// when demo_record is launched, mouse controls are redirected to camera movements, so we hide the cursor
	GetUICursor().Hide();
}

void CDemoRecord::StopDemo()
{
	fLifeTime = -1;
	if (pDemoRecords)
	{
		pDemoRecords->erase(this);
	}
}

void CDemoRecord::EnableReturnCtrlInputs()
{
	return_ctrl_inputs = TRUE;
}

void CDemoRecord::SetCameraBoundary(float boundary)
{
	m_CameraBoundaryEnabled = TRUE;
	m_fCameraBoundary = boundary;
}

CDemoRecord::~CDemoRecord()
{
	if (::Render && ::Render->IsPhotoCaptureInProgress())
		::Render->CancelPhotoAccumCapture();

	if (m_bPhotoMode || s_activePhotoMode == this)
	{
		if (m_bPhotoUiOpen && !Device.imgui_shown())
			Device.imgui().EnableInput(false);
		m_bPhotoUiOpen = false;
		m_bPhotoMode = false;
		if (s_activePhotoMode == this)
			s_activePhotoMode = nullptr;
		Device.m_photo_override.Reset();
		if (::Render)
			::Render->InvalidateTemporalHistory();
	}

	if (m_bHudHidden)
	{
		psHUD_Flags.assign(m_SavedHudFlags);
		m_bHudHidden = false;
	}
	if (m_bPausedByCam)
	{
		if (Device.Paused())
			Device.Pause(FALSE, TRUE, TRUE, "demo_record");
		bShowPauseString = m_bSavedPauseString;
		m_bPausedByCam = false;
	}
	if (file)
	{
		IR_Release(); // release input
		FS.w_close(file);
	}
	if (pDemoRecords)
	{
		pDemoRecords->erase(this);
	}
	g_bDisableRedText = stored_red_text;

	Device.seqRender.Remove(this);
}

void CDemoRecord::EnterPhotoMode()
{
	if (m_bPhotoMode)
	{
		SetPhotoUiOpen(true);
		return;
	}

	m_bPhotoMode = true;
	s_activePhotoMode = this;
	m_bShowHelp = false;

	Device.m_photo_override.Reset();
	Device.m_photo_override.active = true;
	if (g_pGamePersistent)
	{
		const float gt = g_pGamePersistent->Environment().GetGameTime();
		float hrs = fmodf(gt / (DAY_LENGTH / 24.f), 24.f);
		if (hrs < 0.f) hrs += 24.f;
		Device.m_photo_override.time_of_day_hours = hrs;
	}

	if (!Device.Paused())
		ToggleWorldPause();
	if (!m_bHudHidden)
		ToggleHudHidden();

	m_fTargetFov = clampr(m_fFov, 20.f, 120.f);
	m_fFov = m_fTargetFov;
	clamp(m_HPB.z, -deg2rad(45.f), deg2rad(45.f));
	m_szPhotoStatus[0] = 0;

	SetPhotoUiOpen(true);
	SetToast("Photo Mode | Tab/F2: Panel | WASD+Space/Ctrl: Fly | Q/E: Roll | F12: Capture | ESC: Exit");
}

void CDemoRecord::SetPhotoUiOpen(bool open)
{
	m_bPhotoUiOpen = open;
	if (!Device.imgui_shown())
		Device.imgui().EnableInput(open);
}

bool CDemoRecord::IsPhotoModeActive()
{
	return s_activePhotoMode != nullptr && s_activePhotoMode->m_bPhotoMode;
}

bool CDemoRecord::IsPhotoCaptureActive()
{
	const bool renderCapturing = (::Render != nullptr) && ::Render->IsPhotoCaptureInProgress();
	const bool legacySnap = (s_activePhotoMode != nullptr) &&
		(s_activePhotoMode->m_bMakeScreenshot || s_activePhotoMode->m_bMakeCubeMap || s_activePhotoMode->m_bMakeLevelMap);
	return renderCapturing || legacySnap;
}

void CDemoRecord::TogglePhotoModeUI()
{
	if (!s_activePhotoMode || !s_activePhotoMode->m_bPhotoMode)
		return;
	if (IsPhotoCaptureActive())
		return;
	s_activePhotoMode->SetPhotoUiOpen(!s_activePhotoMode->m_bPhotoUiOpen);
}

void CDemoRecord::TriggerPhotoCapture()
{
	if (!s_activePhotoMode || !s_activePhotoMode->m_bPhotoMode)
		return;
	s_activePhotoMode->StartPhotoCapture();
}

void CDemoRecord::StartPhotoCapture()
{
	if (IsPhotoCaptureActive())
		return;

	if (::Render && ::Render->SupportsPhotoAccumCapture())
	{
		const int idx = clampr(m_iPhotoSamplePreset, 0, 4);
		const u32 samples = kPhotoSamplePresets[idx];
		const auto fmt = static_cast<IRender_interface::EPhotoCaptureFormat>(clampr(m_iPhotoFormat, 0, 2));

		m_bPhotoUiWasOpenBeforeCapture = m_bPhotoUiOpen;
		if (m_bPhotoUiOpen)
			SetPhotoUiOpen(false);
		m_vVelocity.set(0.f, 0.f, 0.f);
		m_vAngularVelocity.set(0.f, 0.f, 0.f);
		m_fMouseDeltaX = 0.f;
		m_fMouseDeltaY = 0.f;

		if (::Render->BeginPhotoAccumCapture(samples, fmt))
		{
			Device.m_photo_override.capture_in_progress = true;
			xr_sprintf(m_szPhotoStatus, sizeof(m_szPhotoStatus), "Capturing 0/%u...", samples);
		}
		else
		{
			Device.m_photo_override.capture_in_progress = false;
			if (m_bPhotoUiWasOpenBeforeCapture)
				SetPhotoUiOpen(true);
			string512 errMsg;
			if (::Render->ConsumePhotoCaptureResult(errMsg) && errMsg[0])
			{
				xr_strcpy(m_szPhotoStatus, sizeof(m_szPhotoStatus), errMsg);
				SetToast("%s", errMsg);
			}
			else
			{
				xr_strcpy(m_szPhotoStatus, sizeof(m_szPhotoStatus), "Failed to start capture.");
				SetToast("Photo capture failed to start");
			}
		}
	}
	else
	{
		// DX11 / non-R5 fallback: clean instant HUD-less PNG/screenshot
		m_bPhotoUiWasOpenBeforeCapture = m_bPhotoUiOpen;
		if (m_bPhotoUiOpen)
			SetPhotoUiOpen(false);
		MakeScreenshot();
		xr_strcpy(m_szPhotoStatus, sizeof(m_szPhotoStatus), "Capturing screenshot...");
	}
}

void CDemoRecord::OnImGuiFrame()
{
	if (!s_activePhotoMode || !s_activePhotoMode->m_bPhotoMode)
		return;
	if (IsPhotoCaptureActive())
		return;
	s_activePhotoMode->DrawCompositionGuides();
	if (s_activePhotoMode->m_bPhotoUiOpen)
		s_activePhotoMode->RenderPhotoModePanel();
}

void CDemoRecord::DrawCompositionGuides()
{
	const int mode = Device.m_photo_override.guide_mode;
	if (mode <= 0)
		return;

	ImDrawList* dl = ImGui::GetForegroundDrawList();
	if (!dl)
		return;

	const ImVec2 sz = ImGui::GetIO().DisplaySize;
	if (sz.x < 16.f || sz.y < 16.f)
		return;

	const ImU32 colShadow = IM_COL32(0, 0, 0, 110);
	const ImU32 colLine   = IM_COL32(255, 255, 255, 135);
	const ImU32 colDot    = IM_COL32(255, 225, 130, 185);

	auto drawGuideLine = [&](ImVec2 a, ImVec2 b)
	{
		dl->AddLine(ImVec2(a.x + 1.f, a.y + 1.f), ImVec2(b.x + 1.f, b.y + 1.f), colShadow, 1.0f);
		dl->AddLine(a, b, colLine, 1.0f);
	};

	if (mode == 1) // Rule of Thirds
	{
		const float x1 = sz.x / 3.f, x2 = sz.x * (2.f / 3.f);
		const float y1 = sz.y / 3.f, y2 = sz.y * (2.f / 3.f);
		drawGuideLine(ImVec2(x1, 0.f), ImVec2(x1, sz.y));
		drawGuideLine(ImVec2(x2, 0.f), ImVec2(x2, sz.y));
		drawGuideLine(ImVec2(0.f, y1), ImVec2(sz.x, y1));
		drawGuideLine(ImVec2(0.f, y2), ImVec2(sz.x, y2));
		dl->AddCircleFilled(ImVec2(x1, y1), 3.0f, colDot);
		dl->AddCircleFilled(ImVec2(x2, y1), 3.0f, colDot);
		dl->AddCircleFilled(ImVec2(x1, y2), 3.0f, colDot);
		dl->AddCircleFilled(ImVec2(x2, y2), 3.0f, colDot);
	}
	else if (mode == 2) // Golden Ratio (Phi = 0.618034)
	{
		const float x1 = sz.x * 0.381966f, x2 = sz.x * 0.618034f;
		const float y1 = sz.y * 0.381966f, y2 = sz.y * 0.618034f;
		drawGuideLine(ImVec2(x1, 0.f), ImVec2(x1, sz.y));
		drawGuideLine(ImVec2(x2, 0.f), ImVec2(x2, sz.y));
		drawGuideLine(ImVec2(0.f, y1), ImVec2(sz.x, y1));
		drawGuideLine(ImVec2(0.f, y2), ImVec2(sz.x, y2));
		dl->AddCircleFilled(ImVec2(x1, y1), 3.0f, colDot);
		dl->AddCircleFilled(ImVec2(x2, y1), 3.0f, colDot);
		dl->AddCircleFilled(ImVec2(x1, y2), 3.0f, colDot);
		dl->AddCircleFilled(ImVec2(x2, y2), 3.0f, colDot);
	}
	else if (mode == 3) // Center Crosshair + Diagonals
	{
		const float cx = sz.x * 0.5f, cy = sz.y * 0.5f;
		drawGuideLine(ImVec2(0.f, 0.f), ImVec2(sz.x, sz.y));
		drawGuideLine(ImVec2(sz.x, 0.f), ImVec2(0.f, sz.y));
		drawGuideLine(ImVec2(cx - 28.f, cy), ImVec2(cx + 28.f, cy));
		drawGuideLine(ImVec2(cx, cy - 28.f), ImVec2(cx, cy + 28.f));
		dl->AddCircle(ImVec2(cx, cy), 12.f, colLine, 24, 1.0f);
	}
}

void CDemoRecord::RenderPhotoModePanel()
{
	auto& ov = Device.m_photo_override;
	bool temporalDirty = false;

	ImGui::SetNextWindowPos(ImVec2(18.f, 18.f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(345.f, 0.f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowBgAlpha(0.84f);

	bool open = true;
	const ImGuiWindowFlags flags = ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings;
	if (!ImGui::Begin("Photo Mode  [Tab/F2: Fly Cam]", &open, flags))
	{
		ImGui::End();
		if (!open) SetPhotoUiOpen(false);
		return;
	}
	if (!open)
	{
		ImGui::End();
		SetPhotoUiOpen(false);
		return;
	}

	// Quick toolbar
	if (ImGui::Button(Device.Paused() ? "Resume World (P)" : "Pause World (P)"))
		ToggleWorldPause();
	ImGui::SameLine();
	if (ImGui::Button(m_bHudHidden ? "Show HUD (H)" : "Hide HUD (H)"))
		ToggleHudHidden();
	ImGui::SameLine();
	if (ImGui::Button("Exit"))
	{
		ImGui::End();
		StopDemo();
		return;
	}

	ImGui::Separator();

	// 1. Camera
	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen))
	{
		if (ImGui::SliderFloat("FOV", &m_fTargetFov, 20.f, 120.f, "%.1f deg"))
			m_fFov = m_fTargetFov;

		float rollDeg = rad2deg(m_HPB.z);
		if (ImGui::SliderFloat("Roll", &rollDeg, -45.f, 45.f, "%.1f deg"))
			m_HPB.z = deg2rad(clampr(rollDeg, -45.f, 45.f));

		ImGui::SliderFloat("Fly Speed", &m_fFlySpeed, 0.25f, 120.f, "%.2f m/s", ImGuiSliderFlags_Logarithmic);
		ImGui::Checkbox("Smooth Inertia (M)", &m_bSmoothMode);

		static const char* kGuideNames[] = {
			"Off",
			"Rule of Thirds",
			"Golden Ratio",
			"Crosshair + Diagonals"
		};
		ImGui::Combo("Composition Guide", &ov.guide_mode, kGuideNames, IM_ARRAYSIZE(kGuideNames));

		if (ImGui::SmallButton("Reset FOV & Roll"))
		{
			m_fTargetFov = clampr(m_fDefaultFov, 20.f, 120.f);
			m_fFov = m_fTargetFov;
			m_HPB.z = 0.f;
		}
		ImGui::SameLine();
		ImGui::TextDisabled("Pos: %.1f, %.1f, %.1f", m_Position.x, m_Position.y, m_Position.z);
	}

	// 2. Exposure & DoF
	if (ImGui::CollapsingHeader("Exposure & Depth of Field", ImGuiTreeNodeFlags_DefaultOpen))
	{
		if (ImGui::SliderFloat("Exposure Bias", &ov.exposure_ev, -4.0f, 4.0f, "%+.2f EV"))
			temporalDirty = true;

		if (ImGui::Checkbox("Override Depth of Field", &ov.dof_override))
			temporalDirty = true;

		if (ov.dof_override)
		{
			if (ImGui::SliderFloat("Focus Distance", &ov.dof_focus_dist, 0.5f, 200.f, "%.1f m", ImGuiSliderFlags_Logarithmic))
				temporalDirty = true;
			if (ImGui::SliderFloat("Aperture / Bokeh", &ov.dof_aperture, 0.05f, 1.0f, "%.2f"))
				temporalDirty = true;
		}

		if (ImGui::SmallButton("Reset Exposure & DoF"))
		{
			ov.exposure_ev = 0.0f;
			ov.dof_override = false;
			ov.dof_focus_dist = 8.0f;
			ov.dof_aperture = 0.35f;
			temporalDirty = true;
		}
	}

	// 3. Isolated Environment Preview (NEVER mutates CEnvironment / A-Life)
	if (ImGui::CollapsingHeader("Environment Preview (Isolated)", ImGuiTreeNodeFlags_DefaultOpen))
	{
		ImGui::TextDisabled("Preview-only: A-Life clock & weather stay untouched.");
		if (ImGui::Checkbox("Enable Environment Override", &ov.env_override))
			temporalDirty = true;

		if (ov.env_override)
		{
			if (ImGui::Checkbox("Scrub Time of Day", &ov.override_time))
				temporalDirty = true;

			if (ov.override_time)
			{
				const int hh = static_cast<int>(floorf(ov.time_of_day_hours)) % 24;
				const int mm = static_cast<int>(floorf((ov.time_of_day_hours - floorf(ov.time_of_day_hours)) * 60.f)) % 60;
				char timeFmt[32];
				xr_sprintf(timeFmt, sizeof(timeFmt), "%02d:%02d (%%.2fh)", hh, mm);
				if (ImGui::SliderFloat("Time of Day", &ov.time_of_day_hours, 0.0f, 23.99f, timeFmt))
					temporalDirty = true;
			}

			if (ImGui::SliderFloat("Sun Azimuth", &ov.sun_azimuth_deg, -180.f, 180.f, "%+.1f deg"))
				temporalDirty = true;

			if (ImGui::SliderFloat("Fog Density", &ov.fog_density_scale, 0.0f, 4.0f, "%.2fx"))
				temporalDirty = true;

			bool overrideClouds = (ov.cloud_coverage >= 0.0f);
			if (ImGui::Checkbox("Override Cloud Coverage", &overrideClouds))
			{
				ov.cloud_coverage = overrideClouds ? 0.5f : -1.0f;
				temporalDirty = true;
			}
			if (overrideClouds)
			{
				if (ImGui::SliderFloat("Cloud Coverage", &ov.cloud_coverage, 0.0f, 1.0f, "%.2f"))
					temporalDirty = true;
			}

			if (ImGui::SmallButton("Reset Environment Preview"))
			{
				ov.override_time = false;
				ov.sun_azimuth_deg = 0.0f;
				ov.fog_density_scale = 1.0f;
				ov.cloud_coverage = -1.0f;
				if (g_pGamePersistent)
				{
					const float gt = g_pGamePersistent->Environment().GetGameTime();
					float hrs = fmodf(gt / (DAY_LENGTH / 24.f), 24.f);
					if (hrs < 0.f) hrs += 24.f;
					ov.time_of_day_hours = hrs;
				}
				temporalDirty = true;
			}
		}
	}

	// 4. Multi-Frame Converged Capture & Export
	if (ImGui::CollapsingHeader("Capture & Export", ImGuiTreeNodeFlags_DefaultOpen))
	{
		const bool hasAccum = (::Render != nullptr) && ::Render->SupportsPhotoAccumCapture();
		if (hasAccum)
		{
			static const char* kSampleLabels[] = { "1 (Instant)", "8 Samples", "16 Samples", "32 Samples", "64 Samples" };
			ImGui::Combo("Accumulation", &m_iPhotoSamplePreset, kSampleLabels, IM_ARRAYSIZE(kSampleLabels));

			static const char* kFormatLabels[] = { "PNG (Tonemapped)", "EXR (Linear HDR)", "Both (PNG + EXR)" };
			ImGui::Combo("Output Format", &m_iPhotoFormat, kFormatLabels, IM_ARRAYSIZE(kFormatLabels));

			if (ImGui::Button("Capture Photo (F12)", ImVec2(-1.f, 28.f)))
				StartPhotoCapture();
		}
		else
		{
			ImGui::TextDisabled("Multi-frame EXR accumulation is DX12-only.");
			if (ImGui::Button("Capture PNG Screenshot (F12)", ImVec2(-1.f, 28.f)))
				StartPhotoCapture();
		}

		if (m_szPhotoStatus[0])
			ImGui::TextWrapped("%s", m_szPhotoStatus);
	}

	ImGui::Separator();
	ImGui::TextDisabled("Tab/F2: Toggle Panel | WASD+Space/Ctrl: Fly | Q/E: Roll | F12: Capture");
	ImGui::End();

	if (temporalDirty && ::Render)
		::Render->InvalidateTemporalHistory();
}

// +X, -X, +Y, -Y, +Z, -Z
static Fvector cmNorm[6] = {
	{0.f, 1.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, -1.f}, {0.f, 0.f, 1.f}, {0.f, 1.f, 0.f}, {0.f, 1.f, 0.f}
};
static Fvector cmDir[6] = {
	{1.f, 0.f, 0.f}, {-1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, -1.f, 0.f}, {0.f, 0.f, 1.f}, {0.f, 0.f, -1.f}
};


void CDemoRecord::MakeScreenshotFace()
{
	switch (m_Stage)
	{
	case 0:
		s_hud_flag.assign(psHUD_Flags);
		psHUD_Flags.assign(0);
		break;
	case 1:
		Render->Screenshot();
		psHUD_Flags.assign(s_hud_flag);
		m_bMakeScreenshot = FALSE;
		break;
	}
	m_Stage++;
}


void GetLM_BBox(Fbox& bb, INT Step)
{
	float half_x = bb.min.x + (bb.max.x - bb.min.x) / 2;
	float half_z = bb.min.z + (bb.max.z - bb.min.z) / 2;
	switch (Step)
	{
	case 0:
		bb.max.x = half_x;
		bb.min.z = half_z;
		break;
	case 1:
		bb.min.x = half_x;
		bb.min.z = half_z;
		break;
	case 2:
		bb.max.x = half_x;
		bb.max.z = half_z;
		break;
	case 3:
		bb.min.x = half_x;
		bb.max.z = half_z;
		break;
	default:
		break;
	}
}

void CDemoRecord::MakeLevelMapProcess()
{
	switch (m_Stage)
	{
	case 0:
		{
			s_dev_flags = psDeviceFlags;
			s_hud_flag.assign(psHUD_Flags);
			psDeviceFlags.zero();
			psDeviceFlags.set(rsClearBB | rsDrawStatic, TRUE);
		}
		break;

	case DEVICE_RESET_PRECACHE_FRAME_COUNT + 30:
		{
			setup_lm_screenshot_matrices();

			string_path tmp;
			if (m_iLMScreenshotFragment == -1)
				xr_sprintf(tmp, sizeof(tmp), "map_%s", *g_pGameLevel->name());
			else
				xr_sprintf(tmp, sizeof(tmp), "map_%s#%d", *g_pGameLevel->name(), m_iLMScreenshotFragment);

			if (m_iLMScreenshotFragment != -1)
			{
				++m_iLMScreenshotFragment;

				if (m_iLMScreenshotFragment != 4)
				{
					curr_lm_fbox = get_level_screenshot_bound();
					GetLM_BBox(curr_lm_fbox, m_iLMScreenshotFragment);
					m_Stage -= 20;
				}
			}

			Render->Screenshot(IRender_interface::SM_FOR_LEVELMAP, tmp);

			if (m_iLMScreenshotFragment == -1 || m_iLMScreenshotFragment == 4)
			{
				psHUD_Flags.assign(s_hud_flag);
				psDeviceFlags = s_dev_flags;
				m_bMakeLevelMap = FALSE;
				m_iLMScreenshotFragment = -1;
			}
		}
		break;
	default:
		{
			setup_lm_screenshot_matrices();
		}
		break;
	}
	m_Stage++;
}

void CDemoRecord::MakeCubeMapFace(Fvector& D, Fvector& N)
{
	string32 buf;
	switch (m_Stage)
	{
	case 0:
		N.set(cmNorm[m_Stage]);
		D.set(cmDir[m_Stage]);
		s_hud_flag.assign(psHUD_Flags);
		psHUD_Flags.assign(0);
		break;
	case 1:
	case 2:
	case 3:
	case 4:
	case 5:
		N.set(cmNorm[m_Stage]);
		D.set(cmDir[m_Stage]);
		Render->Screenshot(IRender_interface::SM_FOR_CUBEMAP, itoa(m_Stage, buf, 10));
		break;
	case 6:
		Render->Screenshot(IRender_interface::SM_FOR_CUBEMAP, itoa(m_Stage, buf, 10));
		N.set(m_Camera.j);
		D.set(m_Camera.k);
		psHUD_Flags.assign(s_hud_flag);
		m_bMakeCubeMap = FALSE;
		break;
	}
	m_Stage++;
}

BOOL CDemoRecord::ProcessCam(SCamEffectorInfo& info)
{
	info.dont_apply = false;
	if (0 == file) return TRUE;

	// Real wall-clock dt so the debug camera flies smoothly at full FPS even while the world is paused!
	const float nowReal = m_RealTimer.GetElapsed_sec();
	const float dt = clampr(nowReal - m_fLastRealTime, 0.0001f, 0.05f);
	m_fLastRealTime = nowReal;

	if (m_fToastTimer > 0.f)
		m_fToastTimer = _max(0.f, m_fToastTimer - dt);

	// Poll multi-frame converged capture status & restore Photo Mode UI cleanly on completion
	if (m_bPhotoMode && ::Render)
	{
		string512 resultMsg;
		if (::Render->ConsumePhotoCaptureResult(resultMsg))
		{
			Device.m_photo_override.capture_in_progress = false;
			xr_strcpy(m_szPhotoStatus, sizeof(m_szPhotoStatus), resultMsg);
			SetToast("%s", resultMsg);
			if (m_bPhotoUiWasOpenBeforeCapture)
			{
				m_bPhotoUiWasOpenBeforeCapture = false;
				SetPhotoUiOpen(true);
			}
		}
		else
		{
			const bool inProg = ::Render->IsPhotoCaptureInProgress();
			Device.m_photo_override.capture_in_progress = inProg;
			if (inProg)
			{
				u32 cur = 0, tot = 0;
				::Render->GetPhotoCaptureProgress(cur, tot);
				xr_sprintf(m_szPhotoStatus, sizeof(m_szPhotoStatus), "Capturing %u/%u...", cur, tot);
			}
		}
	}

	m_Starting_Position.set(m_Position.x, m_Position.y, m_Position.z);

	if (m_bPhotoMode && ::Render && ::Render->IsPhotoCaptureInProgress())
	{
		// Lock camera rigidly during multi-frame convergence so all N samples share exact view
		m_vVelocity.set(0.f, 0.f, 0.f);
		m_vAngularVelocity.set(0.f, 0.f, 0.f);
		m_fMouseDeltaX = 0.f;
		m_fMouseDeltaY = 0.f;
		info.n.set(m_Camera.j);
		info.d.set(m_Camera.k);
		info.p.set(m_Camera.c);
		info.fFov = m_fFov;
		return TRUE;
	}

	if (m_bMakeScreenshot)
	{
		MakeScreenshotFace();
		if (!m_bMakeScreenshot && m_bPhotoMode)
		{
			xr_strcpy(m_szPhotoStatus, sizeof(m_szPhotoStatus), "Saved screenshot.");
			SetToast("Saved screenshot.");
			if (m_bPhotoUiWasOpenBeforeCapture)
			{
				m_bPhotoUiWasOpenBeforeCapture = false;
				SetPhotoUiOpen(true);
			}
		}
		info.n.set(m_Camera.j);
		info.d.set(m_Camera.k);
		info.p.set(m_Camera.c);
		info.fFov = m_fFov;
	}
	else if (m_bMakeLevelMap)
	{
		MakeLevelMapProcess();
		info.dont_apply = true;
	}
	else if (m_bMakeCubeMap)
	{
		MakeCubeMapFace(info.d, info.n);
		info.p.set(m_Camera.c);
		info.fAspect = 1.f;
	}
	else
	{
		const bool acceptControls = !isInputBlocked && !m_b_redirect_input_to_level &&
			(!Console || !Console->bVisible) && !Device.imgui_shown() && !Device.imgui().is_input();

		// --------------------------------------------------------------------
		// 1. Crisp 1:1 UE5-style Mouse Look + Optional Roll & Live FOV
		// --------------------------------------------------------------------
		float yawDelta = 0.f;
		float pitchDelta = 0.f;
		float rollDelta = 0.f;

		if (acceptControls)
		{
			// Scale mouse sensitivity subtly with FOV when zoomed in (just like FPS optics)
			const float fovSensScale = clampr(m_fFov / _max(m_fDefaultFov, 1.f), 0.25f, 1.25f);
			yawDelta = m_fMouseDeltaX * fovSensScale;
			pitchDelta = m_fMouseDeltaY * fovSensScale;

			const float rollSpeed = 1.35f; // rad/sec
			if (IR_GetKeyState(DIK_LBRACKET) || IR_GetKeyState(DIK_NUMPAD7) || (m_bPhotoMode && IR_GetKeyState(DIK_Q)))
				rollDelta += rollSpeed * dt;
			if (IR_GetKeyState(DIK_RBRACKET) || IR_GetKeyState(DIK_NUMPAD9) || (m_bPhotoMode && IR_GetKeyState(DIK_E)))
				rollDelta -= rollSpeed * dt;

			// Live FOV zoom: Z / = / Numpad+ zooms in, X / - / Numpad- zooms out
			const float minFov = m_bPhotoMode ? 20.f : 15.f;
			const float fovRate = 45.f * dt;
			if (IR_GetKeyState(DIK_Z) || IR_GetKeyState(DIK_EQUALS) || IR_GetKeyState(DIK_ADD))
				m_fTargetFov = clampr(m_fTargetFov - fovRate, minFov, 120.f);
			if (IR_GetKeyState(DIK_X) || IR_GetKeyState(DIK_MINUS) || IR_GetKeyState(DIK_SUBTRACT))
				m_fTargetFov = clampr(m_fTargetFov + fovRate, minFov, 120.f);
		}
		m_fMouseDeltaX = 0.f;
		m_fMouseDeltaY = 0.f;

		if (m_bSmoothMode)
		{
			// Buttery cinematic look smoothing (exponential decay, framerate-independent)
			const float rotRate = 1.f - expf(-dt * 12.f);
			Fvector targetAng = { pitchDelta / dt, yawDelta / dt, rollDelta / dt };
			m_vAngularVelocity.lerp(m_vAngularVelocity, targetAng, rotRate);
			m_HPB.x -= m_vAngularVelocity.y * dt;
			m_HPB.y -= m_vAngularVelocity.x * dt;
			m_HPB.z += m_vAngularVelocity.z * dt;
		}
		else
		{
			// Instant zero-lag 1:1 viewport look
			m_vAngularVelocity.set(0.f, 0.f, 0.f);
			m_HPB.x -= yawDelta;
			m_HPB.y -= pitchDelta;
			m_HPB.z += rollDelta;
		}

		// Clamp pitch to [-89 deg, +89 deg] to prevent gimbal flip; wrap yaw cleanly; clamp roll in Photo Mode
		const float maxPitch = PI_DIV_2 - 0.017f;
		clamp(m_HPB.y, -maxPitch, maxPitch);
		if (m_bPhotoMode)
			clamp(m_HPB.z, -deg2rad(45.f), deg2rad(45.f));
		while (m_HPB.x < 0.f) m_HPB.x += PI_MUL_2;
		while (m_HPB.x >= PI_MUL_2) m_HPB.x -= PI_MUL_2;

		const float fovAlpha = 1.f - expf(-dt * 14.f);
		m_fFov = m_fFov + (m_fTargetFov - m_fFov) * fovAlpha;

		bool camJumped = false;
		if (g_position.set_position)
		{
			if (m_Position.distance_to_sqr(g_position.p) > 4.0f)
				camJumped = true;
			m_Position.set(g_position.p);
			g_position.set_position = false;
		}
		else
		{
			g_position.p.set(m_Position);
		}

		if (g_direction.set_direction)
		{
			m_HPB.set(g_direction.d);
			g_direction.set_direction = false;
			camJumped = true;
		}
		else
		{
			g_direction.d.set(m_HPB);
		}
		if (camJumped && ::Render)
			::Render->InvalidateTemporalHistory();

		// Build orientation before translating so WASD uses the exact current frame's aim direction
		m_Camera.setHPB(m_HPB.x, m_HPB.y, m_HPB.z);

		// --------------------------------------------------------------------
		// 2. UE5 Viewport Flight Controls:
		//    WASD (or Arrows) = Fly Forward/Back + Strafe Left/Right
		//    E / Space        = World Up (+Y)   (Photo Mode: Space = Up, Q/E = Roll)
		//    Q / C / LCtrl    = World Down (-Y) (Photo Mode: C/LCtrl = Down)
		//    LShift           = 3.5x Sprint Boost
		//    LAlt             = 0.20x Precision Slow
		//    Mouse Wheel      = Live Fly Speed (0.25 .. 300 m/s)
		// --------------------------------------------------------------------
		Fvector wishWorld = { 0.f, 0.f, 0.f };
		float speedMult = 1.f;

		if (acceptControls)
		{
			float moveFwd = 0.f;
			float moveRight = 0.f;
			float moveUp = 0.f;

			if (IR_GetKeyState(DIK_W) || IR_GetKeyState(DIK_UP)) moveFwd += 1.f;
			if (IR_GetKeyState(DIK_S) || IR_GetKeyState(DIK_DOWN)) moveFwd -= 1.f;
			if (IR_GetKeyState(DIK_D) || IR_GetKeyState(DIK_RIGHT)) moveRight += 1.f;
			if (IR_GetKeyState(DIK_A) || IR_GetKeyState(DIK_LEFT)) moveRight -= 1.f;
			if ((!m_bPhotoMode && IR_GetKeyState(DIK_E)) || IR_GetKeyState(DIK_SPACE)) moveUp += 1.f;
			if ((!m_bPhotoMode && IR_GetKeyState(DIK_Q)) || IR_GetKeyState(DIK_C) || IR_GetKeyState(DIK_LCONTROL)) moveUp -= 1.f;

			if (IR_GetKeyState(DIK_LSHIFT))
				speedMult = 3.5f;
			else if (IR_GetKeyState(DIK_LMENU))
				speedMult = 0.20f;

			Fvector fwdDir = m_Camera.k;
			fwdDir.normalize_safe();
			Fvector rightDir = m_Camera.i;
			rightDir.normalize_safe();

			wishWorld.mad(fwdDir, moveFwd);
			wishWorld.mad(rightDir, moveRight);
			wishWorld.y += moveUp;

			const float wishLen = wishWorld.magnitude();
			if (wishLen > 1.f)
				wishWorld.div(wishLen);
		}

		const float activeSpeed = m_fFlySpeed * speedMult;
		Fvector targetVel;
		targetVel.mul(wishWorld, activeSpeed);

		// Framerate-independent exponential damping (snappy UE5 viewport vs buttery cinematic mode)
		const float velResponsiveness = m_bSmoothMode ? 4.5f : 24.f;
		const float velAlpha = 1.f - expf(-dt * velResponsiveness);
		m_vVelocity.lerp(m_vVelocity, targetVel, velAlpha);
		if (m_vVelocity.square_magnitude() < 1e-6f && targetVel.square_magnitude() == 0.f)
			m_vVelocity.set(0.f, 0.f, 0.f);

		m_Position.mad(m_vVelocity, dt);

		if (m_CameraBoundaryEnabled)
		{
			float x = m_Position.x;
			float y = m_Position.y;
			float z = m_Position.z;
			if (_abs(m_Position.x - m_Actor_Position.x) > m_fCameraBoundary) x = m_Starting_Position.x;
			if (_abs(m_Position.y - m_Actor_Position.y) > m_fCameraBoundary) y = m_Starting_Position.y;
			if (_abs(m_Position.z - m_Actor_Position.z) > m_fCameraBoundary) z = m_Starting_Position.z;
			if (m_Position.y < m_fGroundPosition) y = m_Starting_Position.y;
			m_Position.set(x, y, z);
		}

		m_Camera.translate_over(m_Position);

		// Apply camera transform & live FOV
		info.n.set(m_Camera.j);
		info.d.set(m_Camera.k);
		info.p.set(m_Camera.c);
		info.fFov = m_fFov;

		fLifeTime -= dt;
		if (fLifeTime < 0)
		{
			StopDemo();
		}

		m_vT.set(0, 0, 0);
		m_vR.set(0, 0, 0);
	}
	return TRUE;
}

extern int mouse_button_2_key[];

void CDemoRecord::IR_OnMousePress(int btn)
{
	if (m_b_redirect_input_to_level)
	{
		g_pGameLevel->IR_OnMousePress(btn);
		return;
	}
	// Middle mouse button resets FOV & camera roll cleanly
	if (!isInputBlocked && (!Console || !Console->bVisible) && !Device.imgui_shown() && !Device.imgui().is_input() && !IsPhotoCaptureActive() && btn == 2)
	{
		m_fTargetFov = m_fDefaultFov;
		m_HPB.z = 0.f;
		SetToast("Reset FOV (%.0f) & Roll", m_fDefaultFov);
		return;
	}
	IR_OnKeyboardPress(mouse_button_2_key[btn]);
}

void CDemoRecord::IR_OnMouseRelease(int btn)
{
	if (m_b_redirect_input_to_level)
	{
		g_pGameLevel->IR_OnMouseRelease(btn);
		return;
	}
	IR_OnKeyboardRelease(mouse_button_2_key[btn]);
}

void CDemoRecord::IR_OnMouseWheel(int direction)
{
	if (isInputBlocked) return;
	if (m_b_redirect_input_to_level)
	{
		g_pGameLevel->IR_OnMouseWheel(direction);
		return;
	}
	if ((Console && Console->bVisible) || Device.imgui_shown() || Device.imgui().is_input() || IsPhotoCaptureActive())
		return;

	// UE5-style mouse wheel live camera speed scaling (0.25 .. 300 m/s)
	if (direction > 0)
		m_fFlySpeed = clampr(m_fFlySpeed * 1.25f, 0.25f, 300.f);
	else if (direction < 0)
		m_fFlySpeed = clampr(m_fFlySpeed / 1.25f, 0.25f, 300.f);

	SetToast("Fly Speed: %.2f m/s", m_fFlySpeed);
}

void CDemoRecord::IR_OnKeyboardPress(int dik)
{
	if (isInputBlocked)
	{
		if (dik == DIK_PAUSE || dik == DIK_P)
			ToggleWorldPause();
		if (dik == DIK_GRAVE)
			Console->Show();
		if (dik == DIK_ESCAPE)
			Console->Execute("main_menu on");
		return;
	}

	if (dik == DIK_MULTIPLY || dik == DIK_RCONTROL || (dik == DIK_TAB && return_ctrl_inputs))
		m_b_redirect_input_to_level = !m_b_redirect_input_to_level;

	if (m_b_redirect_input_to_level)
	{
		if (return_ctrl_inputs)
			GetUICursor().Show();
		g_pGameLevel->IR_OnKeyboardPress(dik);
		return;
	}
	else
	{
		if (GetUICursor().IsVisible())
			GetUICursor().Hide();

		if (dik == DIK_TAB && return_ctrl_inputs)
		{
			g_pGameLevel->IR_OnKeyboardPress(dik);
			return;
		}
	}

	if (dik == DIK_GRAVE)
	{
		Console->Show();
		return;
	}
	if (dik == DIK_ESCAPE)
	{
		if (m_bPhotoMode && ::Render && ::Render->IsPhotoCaptureInProgress())
		{
			::Render->CancelPhotoAccumCapture();
			Device.m_photo_override.capture_in_progress = false;
			xr_strcpy(m_szPhotoStatus, sizeof(m_szPhotoStatus), "Capture cancelled.");
			SetToast("Photo capture cancelled");
			if (m_bPhotoUiWasOpenBeforeCapture)
			{
				m_bPhotoUiWasOpenBeforeCapture = false;
				SetPhotoUiOpen(true);
			}
			return;
		}
		StopDemo();
		if (return_ctrl_inputs)
		{
			GetUICursor().Show();
			g_pGameLevel->IR_OnKeyboardPress(dik);
		}
		return;
	}

	if (Device.imgui_shown() || Device.imgui().is_input())
		return;

	if (m_bPhotoMode && ::Render && ::Render->IsPhotoCaptureInProgress())
		return;

	// F2 enters Photo Mode from regular freecam or toggles the Photo Mode UI panel; Tab also toggles panel in Photo Mode
	if (dik == DIK_F2)
	{
		if (!m_bPhotoMode)
			EnterPhotoMode();
		else
			SetPhotoUiOpen(!m_bPhotoUiOpen);
		return;
	}
	if (m_bPhotoMode && !return_ctrl_inputs && dik == DIK_TAB)
	{
		SetPhotoUiOpen(!m_bPhotoUiOpen);
		return;
	}

	// Enter: In Photo Mode triggers capture; in Debug Cam teleports player cleanly upright and exits
	if (dik == DIK_RETURN || dik == DIK_NUMPADENTER)
	{
		if (m_bPhotoMode)
		{
			StartPhotoCapture();
			return;
		}
		if (!m_CameraBoundaryEnabled || Core.isDebug())
		{
			if (g_pGameLevel && g_pGameLevel->CurrentEntity())
			{
				Fmatrix upright;
				upright.setHPB(m_HPB.x, 0.f, 0.f);
				upright.translate_over(m_Position);
				g_pGameLevel->CurrentEntity()->ForceTransform(upright);
				StopDemo();
			}
		}
		return;
	}

	if (dik == DIK_PAUSE || dik == DIK_P)
	{
		ToggleWorldPause();
		return;
	}

	if (dik == DIK_F1)
	{
		m_bShowHelp = !m_bShowHelp;
		return;
	}

	if (dik == DIK_H)
	{
		ToggleHudHidden();
		return;
	}

	if (dik == DIK_M)
	{
		m_bSmoothMode = !m_bSmoothMode;
		SetToast("Camera Mode: %s", m_bSmoothMode ? "Cinematic Smooth" : "Snappy UE5");
		return;
	}

	if (dik == DIK_R)
	{
		m_fTargetFov = m_fDefaultFov;
		m_HPB.z = 0.f;
		SetToast("Reset FOV (%.0f) & Roll", m_fDefaultFov);
		return;
	}

	// Quick speed presets (1=Walk, 2=Cruise, 3=Fast, 4=Turbo)
	if (dik == DIK_1) { m_fFlySpeed = 2.f;   SetToast("Fly Speed: 2.0 m/s (Walk)"); return; }
	if (dik == DIK_2) { m_fFlySpeed = 10.f;  SetToast("Fly Speed: 10.0 m/s (Cruise)"); return; }
	if (dik == DIK_3) { m_fFlySpeed = 35.f;  SetToast("Fly Speed: 35.0 m/s (Fast)"); return; }
	if (dik == DIK_4) { m_fFlySpeed = 120.f; SetToast("Fly Speed: 120.0 m/s (Turbo)"); return; }

	if (dik == DIK_K) { RecordKey(); SetToast("Recorded Keyframe #%d", iCount); return; }
	if (dik == DIK_BACK) { MakeCubemap(); return; }
	if (dik == DIK_F11) { MakeLevelMapScreenshot(IR_GetKeyState(DIK_LCONTROL)); return; }
	if (dik == DIK_F12)
	{
		if (m_bPhotoMode)
			StartPhotoCapture();
		else
			MakeScreenshot();
		return;
	}
}

void CDemoRecord::IR_OnKeyboardRelease(int dik)
{
	if (isInputBlocked) return;
	if (m_b_redirect_input_to_level)
	{
		g_pGameLevel->IR_OnKeyboardRelease(dik);
	}
	else if (dik == DIK_F12 && return_ctrl_inputs)
	{
		g_pGameLevel->IR_OnKeyboardRelease(dik);
	}
}

void CDemoRecord::IR_OnKeyboardHold(int dik)
{
	if (isInputBlocked) return;
	if (m_b_redirect_input_to_level)
	{
		g_pGameLevel->IR_OnKeyboardHold(dik);
		return;
	}
	// Movement, roll, and FOV zoom are sampled continuously via IR_GetKeyState in ProcessCam
	// so flight remains 100% responsive and framerate-independent even while the world is paused.
}

void CDemoRecord::IR_OnMouseMove(int dx, int dy)
{
	if (isInputBlocked) return;
	if (m_b_redirect_input_to_level)
	{
		g_pGameLevel->IR_OnMouseMove(dx, dy);
		return;
	}
	if ((Console && Console->bVisible) || Device.imgui_shown() || Device.imgui().is_input() || IsPhotoCaptureActive())
		return;

	if (dx || dy)
	{
		// Exact 1:1 sensitivity parity with CActor::IR_OnMouseMove
		const float sens = _max(psMouseSens * psMouseSensScale, 0.005f) / 50.f;
		m_fMouseDeltaX += float(dx) * sens;
		m_fMouseDeltaY += (psMouseInvert.test(1) ? -1.f : 1.f) * float(dy) * sens * psMouseSensVerticalK * 0.75f;
	}
}

void CDemoRecord::IR_OnMouseHold(int btn)
{
	if (isInputBlocked) return;
	if (m_b_redirect_input_to_level)
	{
		g_pGameLevel->IR_OnMouseHold(btn);
		return;
	}
}

void CDemoRecord::RecordKey()
{
	Fmatrix g_matView;

	g_matView.invert(m_Camera);
	file->w(&g_matView, sizeof(Fmatrix));
	iCount++;
}

void CDemoRecord::MakeCubemap()
{
	m_bMakeCubeMap = TRUE;
	m_Stage = 0;
}

void CDemoRecord::MakeScreenshot()
{
	m_bMakeScreenshot = TRUE;
	m_Stage = 0;
}

void CDemoRecord::MakeLevelMapScreenshot(BOOL bHQ)
{
	if (!bHQ)
		m_iLMScreenshotFragment = -1;
	else
		m_iLMScreenshotFragment = 0;

	curr_lm_fbox = get_level_screenshot_bound();
	GetLM_BBox(curr_lm_fbox, m_iLMScreenshotFragment);

	m_bMakeLevelMap = TRUE;
	m_Stage = 0;
}

void CDemoRecord::OnRender()
{
	if (!pApp || !pApp->pFontSystem)
		return;
	if (m_bMakeScreenshot || m_bMakeCubeMap || m_bMakeLevelMap || IsPhotoCaptureActive())
		return;
	if (!m_bShowHelp && m_fToastTimer <= 0.f)
		return;

	CGameFont* F = pApp->pFontSystem;
	F->Clear();
	F->SetAligment(CGameFont::alLeft);
	F->OutSet(18.f, 18.f);

	if (m_bShowHelp)
	{
		F->SetColor(color_rgba(120, 220, 255, 245));
		F->OutNext("DEBUG CAMERA (UE5 Mode)   [F1 Hide]   [ESC Exit]");

		F->SetColor(color_rgba(235, 235, 235, 235));
		F->OutNext("Pos: (%.2f, %.2f, %.2f)   Yaw: %.1f  Pitch: %.1f  Roll: %.1f",
			m_Position.x, m_Position.y, m_Position.z,
			rad2deg(m_HPB.x), rad2deg(m_HPB.y), rad2deg(m_HPB.z));
		F->OutNext("Speed: %.2f m/s   FOV: %.1f   World: %s   Mode: %s   HUD: %s",
			m_fFlySpeed, m_fFov,
			Device.Paused() ? "PAUSED" : "LIVE",
			m_bSmoothMode ? "Smooth" : "Snappy",
			m_bHudHidden ? "OFF" : "ON");

		F->SetColor(color_rgba(195, 205, 215, 220));
		F->OutNext("  WASD / Arrows      : Fly Forward / Back / Strafe");
		F->OutNext("  E / Space          : Fly Up   |   Q / C / LCtrl : Fly Down");
		F->OutNext("  Mouse Wheel        : Adjust Fly Speed  (1/2/3/4 Presets)");
		F->OutNext("  LShift / LAlt      : 3.5x Sprint  /  0.2x Precision Crawl");
		F->OutNext("  Z / X  or  + / -   : Zoom FOV In / Out   |  [ / ] : Roll   |  R / MMB : Reset");
		F->OutNext("  Enter              : Teleport Player Here & Exit");
		F->OutNext("  P / Pause          : Freeze / Unfreeze World (free-fly while paused)");
		F->OutNext("  H                  : Hide / Show HUD   |   M : Toggle Smooth Inertia");
		F->OutNext("  F12 : Screenshot   |   K : Record Key (%d)   |   F11 : Level Map", iCount);
	}
	else if (m_fToastTimer > 0.f && m_szToast[0])
	{
		const u8 alpha = u8(clampr(m_fToastTimer * 2.f, 0.f, 1.f) * 235.f);
		F->SetColor(color_rgba(170, 230, 255, alpha));
		F->OutNext("%s", m_szToast);
	}

	F->OnRender();
}
