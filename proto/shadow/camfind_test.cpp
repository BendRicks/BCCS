// SPDX-License-Identifier: GPL-2.0-or-later
// c++ -std=c++20 -O2 -o /tmp/camfind_test camfind_test.cpp && /tmp/camfind_test
// Made-up games, each keeping its camera in another way: is the movement found, and is it the right one?
#include "bcps_camfind.h"
#include <cstdio>
#include <cstdlib>
#include <thread>
using namespace CamFind;
static float R(float a) { return a * (2 * float(rand()) / float(RAND_MAX) - 1); }
static void Mul(const float* a, const float* b, float* o) { for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { double s = 0; for (int k = 0; k < 4; k++) s += double(a[4 * i + k]) * b[4 * k + j]; o[4 * i + j] = float(s); } }
static void Turn(float yaw, float pitch, const float* p, float* v) { // the world into the eye's space
    const float cy = cosf(yaw), sy = sinf(yaw), cp = cosf(pitch), sp = sinf(pitch);
    const float r[9] = {cy, 0, -sy, sy * sp, cp, cy * sp, sy * cp, -sp, cy * cp};
    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) v[4 * i + j] = r[3 * i + j]; v[4 * i + 3] = -CamDot(r + 3 * i, p); }
    v[12] = v[13] = v[14] = 0, v[15] = 1;
}
enum { SHARED = 1, EACH = 2, OLD_TOO = 4, TAA = 8, REVERSED = 16, COLUMNS = 32, RELATIVE = 64, THREADS = 128, ELSEWHERE = 256 };
static int Game(const char* name, int how, u32 base) {
    constexpr int things = 60, moving = 20;
    static float world[things][16];
    for (auto& w : world) { const float p[3] = {R(40), R(5), R(40)}; Turn(R(3), R(1), p, w); }
    Finder find;
    float p[3] = {100, 2, -50}, yaw = 0.3f, was[16] = {}, truth_was[16] = {};
    int found = 0, wrong = 0, cuts = 0, asked = 0, false_cut = 0;
    static float mem[3][64 * 4096]; // the game's constants: other memory each frame
    for (u32 f = 0; f < 120; f++) {
        const bool cut = f == 70;
        yaw += 0.01f, p[0] += 0.05f, p[2] += 0.08f;
        if (cut) yaw += 2, p[0] += 50;
        float v[16], vp[16], still[16];
        const float zero[3] = {0, 0, 0}, s = 1.3f, n = 0.1f, fr = 2000, wide = 16.f / 9;
        const float jx = how & TAA ? ((f * 5 % 8) / 8.f - .5f) * 2 / 1920 : 0, jy = how & TAA ? ((f * 3 % 8) / 8.f - .5f) * 2 / 1080 : 0;
        const float A = how & REVERSED ? n / (n - fr) : fr / (fr - n), B = how & REVERSED ? -n * fr / (n - fr) : -n * fr / (fr - n);
        const float P[16] = {s, 0, jx, 0, 0, s * wide, jy, 0, 0, 0, A, B, 0, 0, 1, 0}, Q[16] = {s, 0, 0, 0, 0, s * wide, 0, 0, 0, 0, A, B, 0, 0, 1, 0};
        Turn(yaw, 0.1f, how & RELATIVE ? zero : p, v), Mul(P, v, vp);
        Turn(yaw, 0.1f, p, v), Mul(Q, v, still);
        float* m = mem[f % 3];
        const auto put = [&](int at, const float* x) { for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) m[at + 4 * i + j] = how & COLUMNS ? x[4 * j + i] : x[4 * i + j]; };
        std::memset(m, 0, sizeof mem[0]);
        for (int i = 0; i < 32; i++) m[i] = R(100);
        put(32, vp);
        if (how & OLD_TOO) put(48, was);
        const auto draw = [&](int from, int to) {
            for (int t = from; t < to; t++) {
                if ((f + t) % 11 == 0) continue; // not seen now
                float w[16], wvp[16];
                std::memcpy(w, world[t], 64);
                if (t < moving) w[3] += 0.03f * f, w[11] += 0.02f * f * (t & 1 ? 1 : -1);
                if (how & RELATIVE) for (int k = 0; k < 3; k++) w[4 * k + 3] -= p[k];
                Mul(vp, w, wvp), put(256 + 64 * t, wvp);
                const u64 b0 = how & SHARED ? u64(m) : 0, b1 = how & EACH ? u64(m + 256 + 64 * t) : 0;
                Look({u64(base + t % 5), u64(1000 + t), 0x1000, f, wide}, 3, [&](u32 i) { return std::pair<u64, u32>(i == 2 ? 0 : i ? b1 : b0, 256); });
                if (how & ELSEWHERE && t % 10 == 0) { // the whole camera, only with draws into another buffer
                    float whole[16];
                    Turn(yaw, 0.1f, p, v), Mul(P, v, whole);
                    for (int i = 0; i < 16; i++) m[8192 + i] = whole[i];
                    Look({u64(base + 60), u64(1000 + t), 0x3000, f, wide}, 2, [&](u32 i) { return std::pair<u64, u32>(i ? 0 : u64(m + 8192), 256); });
                }
                Look({u64(base + 40 + t % 3), u64(1000 + t), 0x2000, f, wide}, 2, [&](u32 i) { return std::pair<u64, u32>(i ? 0 : b1, 256); }); // the mirror's or a shadow's own buffer
            }
        };
        if (how & THREADS) { std::thread a(draw, 0, things / 2), b(draw, things / 2, things); a.join(), b.join(); }
        else draw(0, things);
        const Motion r = find.Of(f, 0x1000);
        if (f >= 12) {
            float want[16];
            asked++, found += r.known;
            BcpsCamBack(truth_was, still, want);
            if (cut) cuts += r.known && r.cut;
            else if (r.known) {
                false_cut += r.cut;
                for (float x : {-.8f, 0.f, .8f}) for (float y : {-.8f, .8f}) for (float d : {1.f, 5.f, 200.f}) {
                    const float z = A + B / d; float q[2][2];
                    for (int k = 0; k < 2; k++) { const float* o = k ? want : r.reproj; const float w = o[12] * x + o[13] * y + o[14] * z + o[15]; q[k][0] = (o[0] * x + o[1] * y + o[2] * z + o[3]) / w, q[k][1] = (o[4] * x + o[5] * y + o[6] * z + o[7]) / w; }
                    if (std::fabs(q[0][0] - q[1][0]) * 960 > 0.1f || std::fabs(q[0][1] - q[1][1]) * 540 > 0.1f) { wrong++; if (wrong < 4) std::printf("   frame %u at %.1f %.1f distance %.0f: %.2f %.2f pixels off\n", f, x, y, d, (q[0][0] - q[1][0]) * 960, (q[0][1] - q[1][1]) * 540); }
                }
            }
        }
        std::memcpy(was, vp, 64), std::memcpy(truth_was, still, 64);
    }
    const bool blind = (how & (RELATIVE | EACH | ELSEWHERE)) == RELATIVE; // nothing there to know it by: it must say so
    const bool ok = blind ? !found : found == asked && !wrong && cuts == 1 && !false_cut;
    std::printf("%s %-38s found %d of %d, %d points wrong, cut %d, false cuts %d\n", ok ? "ok  " : "FAIL", name, found, asked, wrong, cuts, false_cut);
    return !ok;
}
int main() {
    int bad = 0;
    bad += Game("one camera", SHARED, 100);
    bad += Game("one camera, columns, reversed", SHARED | COLUMNS | REVERSED, 200);
    bad += Game("one camera and the last frame's", SHARED | OLD_TOO, 300);
    bad += Game("a matrix for each thing", EACH, 400);
    bad += Game("both, the old one, TAA", SHARED | EACH | OLD_TOO | TAA, 500);
    bad += Game("things at the eye, each its own", SHARED | EACH | RELATIVE, 600);
    bad += Game("things at the eye, nothing else", SHARED | RELATIVE, 700);
    bad += Game("things at the eye, the camera elsewhere", SHARED | RELATIVE | ELSEWHERE, 900);
    bad += Game("two threads", SHARED | EACH | OLD_TOO | TAA | THREADS, 800);
    std::printf(bad ? "%d FAILED\n" : "all right\n", bad);
    return bad;
}
