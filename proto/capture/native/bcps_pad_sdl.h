// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
// Part of sdl_window.cpp: pads without a touch pad (bcps_pad.h) between SDL's events and the console's pad.
#include <array>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_joystick.h>
#include "video_core/renderer_native/bcps_pad.h"

namespace Frontend {
namespace {

struct StickPad {
    Input::GameController* controller = nullptr;
    std::unique_ptr<Bcps::StickTouchPad<std::function<void(int, bool, float, float)>, std::function<void(bool)>>> pad;
};
std::mutex g_stick_lock; // the events' thread and the timer's
std::array<StickPad, 4> g_stick;

void StickPadPoll(const Input::GameController* controller) {
    std::scoped_lock lock{g_stick_lock};
    for (auto& s : g_stick) {
        if (s.pad && s.controller == controller) {
            s.pad->Poll(SDL_GetTicks());
        }
    }
}
void StickPadsGone() {
    std::scoped_lock lock{g_stick_lock};
    for (auto& s : g_stick) {
        if (s.pad) {
            s.pad->Gone();
        }
    }
}
void StickFeed(SDL_JoystickID which, SDL_GamepadAxis axis, s16 value) {
    SDL_Event e{};
    e.type = SDL_EVENT_GAMEPAD_AXIS_MOTION;
    e.gaxis.which = which, e.gaxis.axis = static_cast<u8>(axis), e.gaxis.value = value;
    if (Input::UpdatePressedKeys(Input::InputBinding::GetInputEventFromSDLEvent(e))) {
        Input::ActivateOutputsFromInputs();
    }
}
// True: the event was for the touch pad alone. The right stick's go on, at rest while it is a finger.
bool StickPadEvent(Input::GameControllers& controllers, SDL_Event& event) {
    const bool axis = event.type == SDL_EVENT_GAMEPAD_AXIS_MOTION;
    if (!axis && event.type != SDL_EVENT_GAMEPAD_BUTTON_DOWN && event.type != SDL_EVENT_GAMEPAD_BUTTON_UP) {
        return false;
    }
    if (axis ? event.gaxis.axis != SDL_GAMEPAD_AXIS_RIGHTX && event.gaxis.axis != SDL_GAMEPAD_AXIS_RIGHTY
             : event.gbutton.button != SDL_GAMEPAD_BUTTON_BACK && event.gbutton.button != SDL_GAMEPAD_BUTTON_RIGHT_STICK) {
        return false;
    }
    const SDL_JoystickID which = axis ? event.gaxis.which : event.gbutton.which;
    SDL_Gamepad* const gamepad = SDL_GetGamepadFromID(which);
    const u8 index = controllers.GetGamepadIndexFromJoystickId(which);
    if (!gamepad || index >= g_stick.size() || SDL_GetNumGamepadTouchpads(gamepad) > 0) {
        return false;
    }
    bool taken = false, before, now;
    s16 x = 0, y = 0;
    {
        std::scoped_lock lock{g_stick_lock};
        auto& s = g_stick[index];
        if (!s.pad) {
            s.controller = controllers[index];
            s.pad = std::make_unique<typename decltype(s.pad)::element_type>(
                [c = s.controller](int finger, bool down, float px, float py) { c->SetTouchpadState(finger, down, px, py); },
                [c = s.controller](bool down) { c->Button(Libraries::Pad::OrbisPadButtonDataOffset::TouchPad, down); });
        }
        before = s.pad->TakesStick();
        if (axis) {
            s.pad->Stick(event.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHTY, event.gaxis.value / 32767.0f);
            now = s.pad->TakesStick();
            if (now) {
                event.gaxis.value = 0;
            }
        } else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_BACK) {
            s.pad->View(event.gbutton.down, SDL_GetTicks());
            taken = true;
        } else {
            taken = s.pad->StickPress(event.gbutton.down);
        }
        now = s.pad->TakesStick();
        if (!now && !axis) {
            x = static_cast<s16>(s.pad->StickAt(false) * 32767), y = static_cast<s16>(s.pad->StickAt(true) * 32767);
        }
    }
    if (before != now) { // the game's stick comes to rest, or gets back to where it is
        StickFeed(which, SDL_GAMEPAD_AXIS_RIGHTX, x), StickFeed(which, SDL_GAMEPAD_AXIS_RIGHTY, y);
    }
    return taken;
}

// For tests, BCPS_PAD_FIFO=PATH: a pad in this process that nobody else sees, moved by the lines written there: "BUTTON 0|1" or
// "AXIS -32768..32767" with SDL's names (a, back, rightstick, rightx, ...), "wait MS".
void TestPad() {
    const char* const path = std::getenv("BCPS_PAD_FIFO");
    if (!path || !*path) {
        return;
    }
    SDL_VirtualJoystickDesc desc;
    SDL_INIT_INTERFACE(&desc);
    desc.type = SDL_JOYSTICK_TYPE_GAMEPAD, desc.naxes = SDL_GAMEPAD_AXIS_COUNT, desc.nbuttons = SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1, desc.name = "BCPS test pad";
    SDL_Joystick* const pad = SDL_OpenJoystick(SDL_AttachVirtualJoystick(&desc));
    if (!pad) {
        std::fprintf(stderr, "NATIVE-PAD no test pad: %s\n", SDL_GetError());
        return;
    }
    std::thread([pad, file = std::string(path)] {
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
