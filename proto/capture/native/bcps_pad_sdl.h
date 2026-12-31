// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
// Part of sdl_window.cpp: the console's touch pad for who has Steam Input in hand. Steam Input gives a game an Xbox pad, keys and a mouse, never a touch
// pad. So the mouse is the finger: its left button puts the finger down where the pointer is, moving moves it, the right button presses the pad there.
// Which button, stick or trackpad does that is chosen in Steam Input and nowhere here (BCCS/plugin/pad_layout.py brings a layout to start from).
// A real touch pad, with Steam Input off, comes by SDL's own events and needs none of this.
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_joystick.h>
#include <SDL3/SDL_mouse.h>

namespace Frontend {
namespace {

void MouseFinger(Input::GameController* controller, SDL_Window* window, const SDL_Event& event) {
    static bool left = false, right = false;
    if (SDL_GetWindowRelativeMouseMode(window)) { // a game or shadPS4 itself has another use for it
        return;
    }
    const bool motion = event.type == SDL_EVENT_MOUSE_MOTION, was = left || right;
    if (!motion && event.button.button != SDL_BUTTON_LEFT && event.button.button != SDL_BUTTON_RIGHT) {
        return;
    }
    if (!motion) {
        (event.button.button == SDL_BUTTON_LEFT ? left : right) = event.button.down;
    }
    const bool down = left || right;
    if (!down && !was) {
        return;
    }
    int w = 0, h = 0;
    SDL_GetWindowSize(window, &w, &h);
    const float x = motion ? event.motion.x : event.button.x, y = motion ? event.motion.y : event.button.y;
    controller->SetTouchpadState(0, down, std::clamp(x / std::max(w, 1), 0.0f, 1.0f), std::clamp(y / std::max(h, 1), 0.0f, 1.0f));
    if (!motion && event.button.button == SDL_BUTTON_RIGHT) {
        controller->Button(Libraries::Pad::OrbisPadButtonDataOffset::TouchPad, right);
    }
    if (!down) { // the next one begins in the middle, with room to every side
        SDL_WarpMouseInWindow(window, w * 0.5f, h * 0.5f);
    }
}

// For tests, BCPS_PAD_FIFO=PATH: a pad in this process that nobody else sees, moved by the lines written there: "BUTTON 0|1" or
// "AXIS -32768..32767" with SDL's names (a, back, rightstick, rightx, ...), "wait MS"; and a mouse as Steam Input moves it: "mouse X Y" in
// thousandths of the window, "mouseleft 0|1", "mouseright 0|1".
void TestPad(SDL_Window* window) {
    const char* const path = std::getenv("BCPS_PAD_FIFO");
    if (!path || !*path) {
        return;
    }
    SDL_VirtualJoystickDesc desc;
    SDL_INIT_INTERFACE(&desc);
    desc.type = SDL_JOYSTICK_TYPE_GAMEPAD, desc.naxes = SDL_GAMEPAD_AXIS_COUNT, desc.nbuttons = SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1, desc.name = "BCPS test pad";
    if (std::getenv("BCPS_PAD_SPARE")) { // one before it that nobody touches
        SDL_OpenJoystick(SDL_AttachVirtualJoystick(&desc));
    }
    SDL_Joystick* const pad = SDL_OpenJoystick(SDL_AttachVirtualJoystick(&desc));
    if (!pad) {
        std::fprintf(stderr, "NATIVE-PAD no test pad: %s\n", SDL_GetError());
        return;
    }
    std::thread([pad, window, file = std::string(path)] {
        int w = 1, h = 1;
        SDL_Event mouse{};
        mouse.button.windowID = SDL_GetWindowID(window);
        SDL_GetWindowSize(window, &w, &h);
        float mx = w * 0.5f, my = h * 0.5f;
        for (;;) {
            std::ifstream in(file);
            if (!in) {
                return;
            }
            for (std::string line; std::getline(in, line);) {
                std::istringstream words(line);
                std::string what;
                int value = 0;
                words >> what >> value;
                const SDL_GamepadAxis axis = SDL_GetGamepadAxisFromString(what.c_str());
                const SDL_GamepadButton button = SDL_GetGamepadButtonFromString(what.c_str());
                if (what == "wait") {
                    SDL_Delay(static_cast<u32>(std::max(value, 0)));
                } else if (what == "mouse") {
                    int to = 0;
                    words >> to;
                    mx = value * w * 0.001f, my = to * h * 0.001f;
                    mouse.type = SDL_EVENT_MOUSE_MOTION, mouse.motion.x = mx, mouse.motion.y = my;
                    SDL_PushEvent(&mouse);
                } else if (what == "mouseleft" || what == "mouseright") {
                    mouse.type = value ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
                    mouse.button.button = what == "mouseleft" ? SDL_BUTTON_LEFT : SDL_BUTTON_RIGHT;
                    mouse.button.down = value != 0, mouse.button.x = mx, mouse.button.y = my;
                    SDL_PushEvent(&mouse);
                } else if (axis != SDL_GAMEPAD_AXIS_INVALID) {
                    SDL_SetJoystickVirtualAxis(pad, axis, static_cast<s16>(value));
                } else if (button != SDL_GAMEPAD_BUTTON_INVALID) {
                    SDL_SetJoystickVirtualButton(pad, button, value != 0);
                }
            }
        }
    }).detach();
}

} // namespace
} // namespace Frontend
