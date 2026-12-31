// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
// A pad without a touch pad (an Xbox layout, and every pad behind Steam Input): its View button is the touch pad. Games open maps and
// bags with the pad's click, and some stories stop until a finger has moved over it (Until Dawn). The same file serves both halves of BCCS, PS4 and PS5:
//   a tap clicks it, View held alone clicks it for as long;
//   the right stick while View is held is a finger on it: it goes down opposite to where the stick points and moves across the middle,
//   no faster than a hand does: a game looks at the pad once a frame and has to see it on its way;
//   a stick that is not at rest when View goes down stays the game's until it is: who opens the map while turning wants the map;
//   View with the right stick pressed leaves the stick a finger until the same again, for two hands on the sticks.
// Only the console's own state is written here; who calls it holds the lock. TOUCH(finger, down, x, y), CLICK(down). Test: proto/run/pad_test.cpp.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Bcps {

template <typename Touch, typename Click>
class StickTouchPad {
public:
    StickTouchPad(Touch touch_, Click click_) : touch(touch_), click(click_) {}

    // The stick belongs to the touch pad: the game is to see it at rest.
    bool TakesStick() const {
        return latched || (held && !turning);
    }
    void View(bool down, uint64_t now) {
        if (down) {
            held = true, used = false, turning = std::hypot(stick[0], stick[1]) >= kRest;
            Press(false);
            press_end = 0, press_at = now + kHold;
            return;
        }
        if (!held) {
            return;
        }
        held = false, press_at = 0;
        if (pressed) {
            Press(false);
        } else if (!used) {
            Press(true);
            press_end = now + kTap;
        }
        if (!latched) {
            leave = finger;
            spent = false, reach = 0;
        }
    }
    // True: that press was meant for this here, not for the game.
    bool StickPress(bool down) {
        if (down && held) {
            latched = !latched, used = swallowed = true, turning = false;
            Press(false);
            leave = finger && !latched;
            return true;
        }
        if (!down && swallowed) {
            swallowed = false;
            return true;
        }
        return false;
    }
    void Stick(bool vertical, float value) { // -1..1
        stick[vertical] = std::clamp(value, -1.0f, 1.0f);
        turning = turning && std::hypot(stick[0], stick[1]) >= kRest;
        if (TakesStick()) {
            Move();
        }
    }
    float StickAt(bool vertical) const {
        return stick[vertical];
    }
    void Poll(uint64_t now) { // clicks that begin or end with time
        if (press_at && now >= press_at) {
            press_at = 0;
            if (held && !used) {
                Press(true);
            }
        }
        if (press_end && now >= press_end) {
            press_end = 0;
            Press(false);
        }
        if (finger) {
            const float step = fresh ? 0.0f : std::min<uint64_t>(now - moved, 20) * kSpeed; // it goes down first and moves then
            fresh = false;
            const float x = goal[0] - at[0], y = goal[1] - at[1], left = std::hypot(x, y);
            if (left > step) {
                at[0] += x / left * step, at[1] += y / left * step;
            } else {
                at[0] = goal[0], at[1] = goal[1];
            }
            if (left > 0 && step > 0) {
                touch(1, true, at[0], at[1]);
            }
            if (leave && left <= step) {
                Lift();
            }
        }
        moved = now;
    }
    int Wait(uint64_t now) const { // ms until Poll has something to do; -1: nothing
        uint64_t next = press_at && press_end ? std::min(press_at, press_end) : press_at + press_end;
        if (finger && (leave || at[0] != goal[0] || at[1] != goal[1])) {
            next = now + 4;
        }
        return !next ? -1 : next > now ? static_cast<int>(next - now) : 0;
    }
    void Gone() { // the pad is
        Press(false);
        Lift();
        held = used = latched = swallowed = spent = turning = false;
        press_at = press_end = 0;
        stick[0] = stick[1] = reach = 0;
    }

private:
    static constexpr uint64_t kHold = 250, kTap = 80; // ms
    static constexpr float kRest = 0.3f, kFrom = -0.35f, kWay = 0.75f, kSpeed = kWay / 100; // of the pad, a ms

    void Press(bool down) {
        if (pressed != down) {
            pressed = down;
            touch(0, down, 0.5f, 0.5f);
            click(down);
        }
    }
    void Lift() {
        if (finger) {
            finger = leave = false;
            touch(1, false, at[0], at[1]);
        }
    }
    // Lifted once the stick turns back, at the end of its way: letting go of the stick is no swipe the other way.
    void Move() {
        const float full = std::hypot(stick[0], stick[1]), far = std::min(full, 1.0f);
        if (far < kRest) {
            leave = finger;
            spent = false, reach = 0;
            return;
        }
        if (held) {
            used = true;
            Press(false);
        }
        if (spent) {
            return;
        }
        reach = std::max(reach, far);
        if (far < 0.8f * reach) {
            leave = finger;
            spent = true;
            return;
        }
        if (leave) { // the one before is still on its way
            Lift();
        }
        const float along = kFrom + kWay * (reach - kRest) / (1.0f - kRest); // REACH: on the stick's way back the finger still goes to the end
        for (int i = 0; i < 2; i++) {
            goal[i] = 0.5f + along * stick[i] / full;
            if (!finger) {
                at[i] = 0.5f + kFrom * stick[i] / full;
            }
        }
        if (!finger) {
            finger = fresh = true;
            touch(1, true, at[0], at[1]);
        }
    }

    Touch touch;
    Click click;
    bool held = false;      // View is
    bool turning = false;   // the stick was not at rest when View went down, nor since
    bool used = false;      // with the stick, so letting go of it is no click
    bool pressed = false;   // the touch pad is
    bool fresh = false;     // the finger has just gone down
    bool latched = false, swallowed = false; // the stick's press was ours, so its release is
    bool finger = false, spent = false;      // on the pad; lifted on the stick's way back, it has to come to rest first
    float reach = 0;        // the farthest the stick was in this swipe
    bool leave = false;     // it goes up when it is where it was to go
    float stick[2]{}, at[2]{0.5f, 0.5f}, goal[2]{};
    uint64_t press_at = 0, press_end = 0, moved = 0;
};

} // namespace Bcps
