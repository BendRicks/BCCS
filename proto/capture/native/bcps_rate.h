// SPDX-License-Identifier: GPL-2.0-or-later
// At what rate a game runs by itself, for the settings page of the plugin: written to BCCS_RATE_FILE.
//   asks=N   what the game asks the system for (sceVideoOutSetFlipRate): the layer can lift that
//   holds=30 it asks for no such limit and yet shows evenly every second picture, with a GPU that has room and no thread of its own
//            that needs the time: it waits by itself, asleep or in a loop, and nothing outside of the game can change that
//   holds=60 it was seen above that
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <dirent.h>
#include <unistd.h>

namespace BcpsRate {

inline std::atomic<unsigned> flips{}, ones{}, twos{};
inline std::atomic<int> asks{60};
// Pictures are to be made between the game's, so it is held at fewer; but at this moment it gives nothing to make them of (a film,
// a menu, a flat game, still loading): then nothing holds it.
inline std::atomic<bool> free{};
inline void Makes(bool wanted, bool makes) { // for every picture shown
    using Clock = std::chrono::steady_clock;
    static Clock::time_point since{};
    static bool was = true;
    const auto now = Clock::now();
    if (makes != was) {
        was = makes, since = now;
    }
    if (!wanted) {
        free = false;
    } else if (now - since > std::chrono::milliseconds(700)) {
        free = !makes;
    }
}

// A picture is shown at this beat of the display.
inline void Shown(unsigned long long beat) {
    static unsigned long long last = 0;
    const auto gap = beat - last;
    last = beat;
    flips.fetch_add(1, std::memory_order_relaxed);
    if (gap <= 1) {
        ones.fetch_add(1, std::memory_order_relaxed);
    } else if (gap == 2) {
        twos.fetch_add(1, std::memory_order_relaxed);
    }
}

// Ticks (1/100 s) of every thread of the game: those of the system part and of the renderer have their names.
inline std::map<int, unsigned long> Threads() {
    std::map<int, unsigned long> out;
    DIR* const dir = opendir("/proc/self/task");
    while (const dirent* const e = dir ? readdir(dir) : nullptr) {
        char path[64], text[512];
        const int id = std::atoi(e->d_name);
        std::snprintf(path, sizeof path, "/proc/self/task/%d/stat", id);
        std::FILE* const f = id ? std::fopen(path, "re") : nullptr;
        if (!f) {
            continue;
        }
        const size_t n = std::fread(text, 1, sizeof text - 1, f);
        std::fclose(f);
        text[n] = 0;
        unsigned long user = 0, system = 0;
        const char *const name = std::strchr(text, '('), *const p = std::strrchr(text, ')'); // the name may have anything in it
        if (name && p && std::strncmp(name, "(BCPS:", 6) && std::strncmp(name, "(shadPS4:", 9) && std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu", &user, &system) == 2) {
            out[id] = user + system;
        }
    }
    if (dir) {
        closedir(dir);
    }
    return out;
}

// Nanoseconds the GPU's graphics part has worked for this process.
inline unsigned long long Gpu() {
    std::map<unsigned, unsigned long long> clients; // one may be open several times
    DIR* const dir = opendir("/proc/self/fdinfo");
    while (const dirent* const e = dir ? readdir(dir) : nullptr) {
        const std::string path = std::string("/proc/self/fdinfo/") + e->d_name;
        std::FILE* const f = *e->d_name == '.' ? nullptr : std::fopen(path.c_str(), "re");
        char line[256];
        unsigned client = 0;
        unsigned long long ns = 0;
        while (f && std::fgets(line, sizeof line, f)) {
            std::sscanf(line, "drm-client-id: %u", &client);
            std::sscanf(line, "drm-engine-gfx: %llu", &ns);
        }
        if (f) {
            std::fclose(f);
        }
        if (ns) {
            clients[client] = ns;
        }
    }
    if (dir) {
        closedir(dir);
    }
    unsigned long long all = 0;
    for (const auto& [client, ns] : clients) {
        all += ns;
    }
    return all;
}

// The GPU's clock as a share of the 2000 MHz it can have; 1 when nobody says.
inline double Clock() {
    for (int card = 0; card < 4; ++card) {
        for (int n = 0; n < 16; ++n) {
            char path[96];
            std::snprintf(path, sizeof path, "/sys/class/drm/card%d/device/hwmon/hwmon%d/freq1_input", card, n);
            if (std::FILE* const f = std::fopen(path, "re")) {
                double hz = 0;
                const bool got = std::fscanf(f, "%lf", &hz) == 1;
                std::fclose(f);
                return got && hz > 0 ? std::min(hz / 2e9, 1.0) : 1;
            }
        }
    }
    return 1;
}

inline void Watch(std::string path) {
    using namespace std::chrono;
    const char* const cap = std::getenv("BCCS_FPS_CAP");
    const char* const lift = std::getenv("BCCS_UNLOCK_FPS");
    const bool lifted = lift && *lift == '1', held = cap && std::atoi(cap) > 0 && std::atoi(cap) < 60;
    int asked = 0, holds = 0, steady = 0;
    if (std::FILE* const f = std::fopen(path.c_str(), "re")) {
        char line[64];
        while (std::fgets(line, sizeof line, f)) {
            std::sscanf(line, "asks=%d", &asked);
            std::sscanf(line, "holds=%d", &holds);
        }
        std::fclose(f);
    }
    auto threads = Threads();
    auto gpu = Gpu();
    double clock = Clock();
    auto at = steady_clock::now();
    unsigned was[3] = {flips, ones, twos};
    while (true) {
        std::this_thread::sleep_for(seconds(10));
        const int now_asks = asks, before = asked * 1000 + holds;
        const double s = duration<double>(steady_clock::now() - at).count();
        const unsigned now[3] = {flips, ones, twos};
        const double n = now[0] - was[0], one = now[1] - was[1], two = now[2] - was[2];
        if (now_asks < 60) {
            asked = now_asks;
        }
        if (n / s > 40) {
            holds = 60;
        } else if (holds != 60 && !held && (now_asks == 60 || lifted)) {
            const auto t = Threads();
            const auto g = Gpu();
            const double c = Clock();
            unsigned long most = 0;
            for (const auto& [id, ticks] : t) {
                const auto it = threads.find(id);
                most = std::max(most, it == threads.end() ? 0 : ticks - it->second);
            }
            const double cpu = double(most) / double(sysconf(_SC_CLK_TCK)) / s, load = double(g - gpu) / 1e9 / s * (c + clock) / 2;
            const bool even = n / s > 29 && n / s < 31 && two > 0.97 * n && one < 0.01 * n;
            // Under half of the time: it could draw twice as many. All of it, and still even: a loop that looks at the clock, for real
            // work is never so regular. Between the two it may be work that just misses the beat before.
            steady = even && (cpu < 0.5 || cpu > 0.95) && load < 0.6 ? steady + 1 : 0;
            if (steady == 3) {
                holds = 30;
                std::fprintf(stderr, "BCPS-RATE the game keeps itself at 30: its busiest thread works %.0f %% of the time, the GPU %.0f %%\n", cpu * 100, load * 100);
            }
            threads = t, gpu = g, clock = c;
        }
        at = steady_clock::now();
        std::copy(now, now + 3, was);
        if (asked * 1000 + holds == before) {
            continue;
        }
        if (std::FILE* const f = std::fopen((path + ".new").c_str(), "we")) {
            if (asked) {
                std::fprintf(f, "asks=%d\n", asked);
            }
            if (holds) {
                std::fprintf(f, "holds=%d\n", holds);
            }
            std::fclose(f);
            std::rename((path + ".new").c_str(), path.c_str());
        }
    }
}

inline void Start() {
    if (const char* const path = std::getenv("BCCS_RATE_FILE"); path && *path) {
        std::thread([path = std::string(path)] { Watch(path); }).detach();
    }
}

} // namespace BcpsRate
