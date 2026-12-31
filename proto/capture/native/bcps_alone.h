// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
// Part of sdl_window.cpp: a game with Steam unloaded (BCCS/ps4/run-ps4.sh). BCCS_ALONE is then the number gamescope is to know the window by: without
// Steam nobody else says which window is the one to show. And the pad's middle button, Steam's otherwise, opens the menu here (bcps_menu.h).
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_video.h>
#include <imgui.h>
#include "core/devtools/layer.h"
#include "core/emulator_settings.h"

namespace Overlay {
bool MenuShown();
}

namespace Frontend {
namespace {

long Alone() {
    static const long id = [] {
        const char* const e = std::getenv("BCCS_ALONE");
        return e ? std::strtol(e, nullptr, 10) : 0L;
    }();
    return id;
}

void AloneWindow(SDL_Window* window) {
    const long id = Alone();
    const SDL_PropertiesID props = SDL_GetWindowProperties(window);
    void* const display = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr);
    void* const x11 = id && display ? dlopen("libX11.so.6", RTLD_NOW) : nullptr; // SDL has it loaded
    if (!x11) {
        return;
    }
    const auto atom = reinterpret_cast<unsigned long (*)(void*, const char*, int)>(dlsym(x11, "XInternAtom"));
    const auto change = reinterpret_cast<int (*)(void*, unsigned long, unsigned long, unsigned long, int, int, const unsigned char*, int)>(dlsym(x11, "XChangeProperty"));
    const auto flush = reinterpret_cast<int (*)(void*)>(dlsym(x11, "XFlush"));
    if (atom && change && flush) { // 6: CARDINAL, 32 bits as an array of long, 0: in the place of what was there
        change(display, static_cast<unsigned long>(SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0)), atom(display, "STEAM_GAME", 0), 6, 32, 0,
               reinterpret_cast<const unsigned char*>(&id), 1);
        flush(display);
        std::fprintf(stderr, "[alone] gamescope knows the window as %ld\n", id);
    }
    dlclose(x11);
}

// True: the press was the menu's. A pad without a middle button has View and Menu together for it, as in the PS5 games. ImGui listens to the first pad alone;
// whichever one opened the menu is to move in it too, so the others' buttons are the keys that do the same.
bool AloneMenu(const SDL_Event& event, SDL_Gamepad* first) {
    if (!Alone() || (event.type != SDL_EVENT_GAMEPAD_BUTTON_DOWN && event.type != SDL_EVENT_GAMEPAD_BUTTON_UP)) {
        return false;
    }
    const int button = event.gbutton.button;
    if (SDL_GetGamepadFromID(event.gbutton.which) != first && (Overlay::MenuShown() || !event.gbutton.down)) {
        const bool circle = EmulatorSettings.IsCircleEnter();
        const ImGuiKey key = button == SDL_GAMEPAD_BUTTON_DPAD_UP     ? ImGuiKey_UpArrow
                             : button == SDL_GAMEPAD_BUTTON_DPAD_DOWN ? ImGuiKey_DownArrow
                             : button == SDL_GAMEPAD_BUTTON_SOUTH     ? (circle ? ImGuiKey_Escape : ImGuiKey_Enter)
                             : button == SDL_GAMEPAD_BUTTON_EAST      ? (circle ? ImGuiKey_Enter : ImGuiKey_Escape)
                                                                      : ImGuiKey_None;
        if (key != ImGuiKey_None && ImGui::GetCurrentContext()) {
            ImGui::GetIO().AddKeyEvent(key, event.gbutton.down);
        }
    }
    if (!event.gbutton.down) {
        return false;
    }
    const auto held = [&](SDL_GamepadButton other) { return SDL_GetGamepadButton(SDL_GetGamepadFromID(event.gbutton.which), other); };
    if (button != SDL_GAMEPAD_BUTTON_GUIDE && !(button == SDL_GAMEPAD_BUTTON_BACK && held(SDL_GAMEPAD_BUTTON_START)) &&
        !(button == SDL_GAMEPAD_BUTTON_START && held(SDL_GAMEPAD_BUTTON_BACK))) {
        return false;
    }
    Overlay::ToggleQuitWindow();
    return true;
}

} // namespace
} // namespace Frontend
