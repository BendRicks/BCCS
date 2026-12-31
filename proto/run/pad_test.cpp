// c++ -std=c++20 -I../capture/native pad_test.cpp -o /tmp/pad_test && /tmp/pad_test
#include <cstdio>
#include <cstdlib>
#include "bcps_pad.h"
static bool click, down[2];
static float x[2], y[2], fx, fy;
static int clicks, swipes, steps;
static uint64_t now = 1000;
static void Check(bool ok, const char* what) {
    if (!ok) std::printf("FAILED: %s\n", what), std::exit(1);
}
int main() {
    auto touch = [](int f, bool d, float px, float py) {
        if (d && !down[f] && f == 1) fx = px, fy = py, swipes++, steps = 0;
        if (d && down[f]) Check(std::hypot(px - x[f], py - y[f]) < 0.16f, "the finger jumps"), steps++;
        down[f] = d, x[f] = px, y[f] = py;
        Check(px >= 0 && px <= 1 && py >= 0 && py <= 1, "the finger left the pad");
    };
    auto press = [](bool d) { clicks += d && !click, click = d; };
    Bcps::StickTouchPad pad(touch, press);
    auto run = [&](int ms) { for (int i = 0; i < ms; i += 4) pad.Poll(now += 4); };
    // a tap
    pad.View(true, now), run(120);
    Check(!click, "clicked before it was let go");
    pad.View(false, now);
    Check(click && down[0] && clicks == 1, "a tap clicks");
    run(76); Check(click, "too short");
    run(4); Check(!click && !down[0], "the click ends");
    // held
    pad.View(true, now), run(248); Check(!click, "early");
    run(4); Check(click, "held clicks");
    run(2000); Check(click, "for as long");
    pad.View(false, now); Check(!click && clicks == 2, "until let go");
    run(100); Check(!click, "and not again");
    // a slow swipe down, the stick let go, then View
    pad.View(true, now);
    Check(pad.TakesStick(), "the stick is ours");
    for (int i = 0; i <= 10; i++) pad.Stick(true, i / 10.0f), run(40);
    Check(down[1] && fy < 0.2f && y[1] > 0.85f && x[1] > 0.49f && x[1] < 0.51f, "a swipe down goes down");
    pad.Stick(true, 0.7f), run(4); Check(!down[1], "lifted on the way back");
    pad.Stick(true, 0.5f), run(4), pad.Stick(true, 0.9f), run(20); Check(!down[1], "not down again before it rested");
    pad.Stick(true, 0.0f), run(20); Check(swipes == 1, "one swipe");
    // a flick to the left in the same hold: all in one moment
    pad.Stick(false, -1.0f), pad.Stick(false, 0.0f); Check(down[1] && fx > 0.8f && swipes == 2, "a flick begins");
    pad.View(false, now), run(60); Check(down[1] && x[1] < 0.6f && x[1] > 0.2f, "it is on its way"); run(60);
    Check(!down[1] && x[1] < 0.11f && steps > 20, "it goes the whole way");
    Check(!click && clicks == 2, "no click after a swipe");
    run(1000); Check(clicks == 2 && !pad.TakesStick(), "nor later");
    pad.View(true, now), pad.Stick(false, -1.0f), run(20), pad.View(false, now);
    Check(pad.StickAt(false) == -1.0f && !pad.TakesStick(), "the game gets the stick back where it is"); run(200);
    pad.Stick(false, 0);
    // latched
    Check(!pad.StickPress(true), "a press alone is the game's"); Check(!pad.StickPress(false), "and its release");
    pad.View(true, now); Check(pad.StickPress(true) && pad.StickPress(false), "ours"); pad.View(false, now), run(300);
    Check(pad.TakesStick() && clicks == 2, "latched without a click");
    pad.Stick(false, 1.0f), pad.Stick(true, 1.0f), run(200); Check(down[1] && x[1] < 0.8f && y[1] < 0.8f && y[1] > 0.7f, "a corner stays on the pad");
    pad.View(true, now); pad.StickPress(true), run(200); Check(!down[1], "lifted"); pad.StickPress(false); pad.View(false, now);
    Check(!pad.TakesStick(), "and given back");
    // the map while turning
    pad.Stick(false, 0.9f), pad.Stick(true, 0);
    const int c = clicks, w = swipes;
    pad.View(true, now), pad.Stick(false, 0.95f), run(60); Check(!pad.TakesStick(), "the stick stays the game's");
    pad.View(false, now), run(200); Check(clicks == c + 1 && swipes == w, "the map while turning");
    pad.View(true, now), pad.Stick(false, 0), run(20); Check(pad.TakesStick(), "it rested, so it is a finger from here on");
    pad.Stick(false, 1), run(200); Check(swipes == w + 1, "it is"); pad.View(false, now), pad.Stick(false, 0), run(200);
    // gone in the middle
    pad.Stick(false, 0), pad.Stick(true, 0), pad.View(true, now), run(300); Check(click, "held"); pad.Gone(); Check(!click && !down[0] && !pad.TakesStick(), "nothing stays down");
    pad.View(false, now); Check(!click, "a release without a press");
    std::puts("ok");
}
