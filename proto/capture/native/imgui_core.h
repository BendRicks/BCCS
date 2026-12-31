// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <imgui.h>

#include "common/types.h"
#include "imgui/renderer/imgui_impl_soft.h"

union SDL_Event;

namespace Frontend {
class WindowSDL;
}

namespace ImGui::Core {

void Initialize(const Frontend::WindowSDL& window);

void OnResize();

void Shutdown();

bool ProcessEvent(SDL_Event* event);

void AcquireGamepadInputCapture();
void ReleaseGamepadInputCapture();
bool IsGamepadInputCaptured();

ImGuiID NewFrame(bool is_reusing_frame = false);

/// The windows of the frame begun with NewFrame.
Soft::Picture Render();

bool MustKeepDrawing(); // Force the emulator redraw

} // namespace ImGui::Core
