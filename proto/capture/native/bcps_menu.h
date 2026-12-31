// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
// Part of core/devtools/layer.cpp: the menu over the game, in the place of shadPS4's question whether to quit. It comes with "hotkey_quit", and with the
// pad's middle button where no Steam is there to have one of its own (bcps_alone.h). The game goes on under it and has no pad meanwhile, as on the console.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <initializer_list>
#include <SDL3/SDL_events.h>

namespace {

enum class MenuPage { Closed, Main, Sure };
std::atomic<MenuPage> menu_page{MenuPage::Closed}; // opened from the window's thread, drawn by the one that shows the frames
std::atomic<bool> menu_has_pad{false};
int menu_row = 0;

bool MenuDrawn() {
    return menu_page != MenuPage::Closed || menu_has_pad;
}

void MenuToggle() {
    menu_page = menu_page == MenuPage::Closed ? MenuPage::Main : MenuPage::Closed;
}

void MenuDraw(bool& frame_rate, void (*toggle_rate)()) {
    const auto any = [](std::initializer_list<ImGuiKey> keys, auto&& is) { return std::ranges::any_of(keys, is); };
    const auto pressed = [&](std::initializer_list<ImGuiKey> keys) { return any(keys, [](ImGuiKey k) { return IsKeyPressed(k, false); }); };
    const MenuPage page = menu_page;
    if (page == MenuPage::Closed) {
        // The press that closed it is not one for the game: that has its pad back when the button is up.
        if (menu_has_pad && !any({ImGuiKey_GamepadFaceDown, ImGuiKey_GamepadFaceRight, ImGuiKey_Enter, ImGuiKey_Escape}, [](ImGuiKey k) { return IsKeyDown(k); })) {
            menu_has_pad = false;
            ImGui::Core::ReleaseGamepadInputCapture();
        }
        return;
    }
    if (!menu_has_pad) {
        ImGui::Core::AcquireGamepadInputCapture();
        menu_has_pad = true, menu_row = 0;
    }
    const int rows = page == MenuPage::Main ? 3 : 2;
    const int step = int(pressed({ImGuiKey_GamepadDpadDown, ImGuiKey_GamepadLStickDown, ImGuiKey_DownArrow})) -
                     int(pressed({ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadLStickUp, ImGuiKey_UpArrow}));
    menu_row = (menu_row + step + rows) % rows;
    const bool yes = pressed({ImGuiKey_GamepadFaceDown, ImGuiKey_Enter}), no = pressed({ImGuiKey_GamepadFaceRight, ImGuiKey_Escape});

    const ImVec2 screen = GetIO().DisplaySize;
    const float u = std::max(std::min(screen.x / 1280.0f, screen.y / 720.0f), 0.5f); // everything in 720ths of the screen
    ImFont* const font = GetIO().Fonts->Fonts[IMGUI_FONT_SETTINGS_WINDOW];
    SetNextWindowPos({screen.x * 0.5f, screen.y * 0.5f}, ImGuiCond_Always, {0.5f, 0.5f});
    SetNextWindowSize({480.0f * u, 0.0f}, ImGuiCond_Always);
    SetNextWindowBgAlpha(0.94f);
    PushStyleVar(ImGuiStyleVar_WindowPadding, {24.0f * u, 20.0f * u});
    PushStyleVar(ImGuiStyleVar_ItemSpacing, {10.0f * u, 10.0f * u});
    PushStyleVar(ImGuiStyleVar_WindowRounding, 10.0f * u);
    if (Begin("##BcpsMenu", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize |
                                         ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoDocking)) {
        BringWindowToDisplayFront(GetCurrentWindow());
        const auto line = [&](float size, ImU32 colour, const char* text) {
            const float height = size * u;
            GetWindowDrawList()->AddText(font, height, GetCursorScreenPos(), colour, text);
            Dummy({GetContentRegionAvail().x, height});
        };
        const auto row = [&](int index, const char* label, const char* value) {
            const ImVec2 at = GetCursorScreenPos();
            const float wide = GetContentRegionAvail().x, high = 44.0f * u, size = 22.0f * u, top = at.y + (high - size) * 0.5f;
            if (menu_row == index) {
                GetWindowDrawList()->AddRectFilled(at, {at.x + wide, at.y + high}, IM_COL32(255, 255, 255, 45), 6.0f * u);
            }
            GetWindowDrawList()->AddText(font, size, {at.x + 12.0f * u, top}, IM_COL32(240, 240, 245, 255), label);
            if (value) {
                const float w = font->CalcTextSizeA(size, FLT_MAX, 0.0f, value).x;
                GetWindowDrawList()->AddText(font, size, {at.x + wide - w - 12.0f * u, top}, IM_COL32(170, 200, 255, 255), value);
            }
            Dummy({wide, high});
        };
        if (page == MenuPage::Main) {
            line(18.0f, IM_COL32(170, 170, 180, 255), "shadPS4 + BCPS");
            row(0, "Resume", nullptr);
            row(1, "Frame rate", frame_rate ? "Shown" : "Hidden");
            row(2, "Exit game", nullptr);
        } else {
            line(22.0f, IM_COL32(240, 240, 245, 255), "Exit the game?");
            line(17.0f, IM_COL32(170, 170, 180, 255), "Progress the game has not saved is lost.");
            row(0, "Exit game", nullptr);
            row(1, "Cancel", nullptr);
        }
        const bool circle = EmulatorSettings.IsCircleEnter(); // which of the two is yes, as the console is set
        line(15.0f, IM_COL32(150, 150, 160, 255), circle ? "Circle / B: select    Cross / A: back" : "Cross / A: select    Circle / B: back");
    }
    End();
    PopStyleVar(3);

    if (page == MenuPage::Main) {
        if (no || (yes && menu_row == 0)) {
            menu_page = MenuPage::Closed;
        } else if (yes && menu_row == 1) {
            toggle_rate();
        } else if (yes) {
            menu_page = MenuPage::Sure, menu_row = 0;
        }
    } else if (yes && menu_row == 0) {
        std::fprintf(stderr, "[menu] the player leaves the game\n");
        SDL_Event event{};
        event.type = SDL_EVENT_QUIT;
        SDL_PushEvent(&event);
        menu_page = MenuPage::Closed;
    } else if (yes || no) {
        menu_page = MenuPage::Main, menu_row = 2;
    }
}

} // namespace
