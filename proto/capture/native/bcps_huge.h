// SPDX-License-Identifier: GPL-2.0-only
// The console's memory in pages of 2 MB. DmHuge in shadow/bcps_native.c says why it matters. Here as the game maps it, before anyone has
// touched it (afterwards single pages lie in the way). At the start most of the board's free memory lies in small pieces, and the game asks for
// all of its own within a second: so a thread begins to collect whole pieces the moment we start and gives them back when the game asks.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

class BcpsHuge {
public:
    static constexpr uint64_t H = 2ull << 20;
    // FD: the memfd of SIZE bytes behind the console's memory.
    void Start(int fd_, uint64_t size_) {
        const char* const e = getenv("BCPS_NATIVE_DMEM_HUGE"); // 0: 4 KB, as the kernel hands them out
        if (e && *e == '0') return;
        uint8_t* const r = Room(size_ + H, PROT_NONE);
        if (!r) return;
        flat = Up(r);
        if (mmap(flat, size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd_, 0) == MAP_FAILED) return;
        madvise(flat, size_, MADV_HUGEPAGE);
        size = size_, done.resize(size_ / H + 1), on = true;
        const char* const c = getenv("BCPS_NATIVE_HUGE_AHEAD"); // 0: nothing is collected beforehand
        if (c && *c == '0') return;
        if (uint8_t* const p = Room(POOL * H + H, PROT_READ | PROT_WRITE)) {
            pool = Up(p);
            madvise(pool, POOL * H, MADV_HUGEPAGE);
            std::thread([this] { Collect(); }).detach();
        }
    }
    // The game has mapped the bytes AT..AT+N of its memory.
    void Mapped(uint64_t at, uint64_t n) {
        if (!on || at >= size) return;
        std::scoped_lock l{lock};
        uint64_t room = 0; // blocks that may still be filled; a game that maps far more than it uses must not fill the board
        for (uint64_t b = at / H; b * H < at + n && (b + 1) * H <= size; b++) {
            if (done[b]) continue;
            if (!room && !(room = std::min<uint64_t>(Blocks(KEEP) + (have - gone), 64))) return; // they come as the game touches them, 4 KB each
            room--, done[b] = true;
            if (gone < have.load(std::memory_order_acquire)) madvise(pool + gone++ * H, H, MADV_DONTNEED);
            madvise(flat + b * H, H, POPULATE);
        }
    }

private:
    static constexpr int      POPULATE = 23;     // MADV_POPULATE_WRITE
    static constexpr uint64_t POOL = 3072;       // blocks: what a console's game can have
    static constexpr uint64_t KEEP = 2ull << 20; // KB that stay free
    static uint8_t* Room(uint64_t n, int prot) {
        void* const p = mmap(nullptr, n, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        return p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
    }
    static uint8_t* Up(uint8_t* p) { return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + H - 1) & ~uintptr_t(H - 1)); }
    static uint64_t Blocks(uint64_t keep_kb) { // of 2 MB that can be had while so much stays available
        unsigned long kb = 0;
        if (FILE* const m = fopen("/proc/meminfo", "r")) {
            char line[128];
            while (fgets(line, sizeof(line), m) && sscanf(line, "MemAvailable: %lu", &kb) != 1) {}
            fclose(m);
        }
        return kb > keep_kb ? (kb - keep_kb) / 2048 : 0;
    }
    static bool Whole(int pagemap, uint8_t* p) { // is it one page?
        struct { uint64_t size, flags, start, end, walk_end, vec, vec_len, max_pages, inverted, mask, any, ret; } a{};
        struct { uint64_t start, end, categories; } r{};
        const uint64_t huge = 1 << 6; // PAGE_IS_HUGE
        a.size = sizeof(a), a.start = reinterpret_cast<uintptr_t>(p), a.end = a.start + H, a.vec = reinterpret_cast<uintptr_t>(&r), a.vec_len = 1, a.mask = huge, a.ret = huge;
        return ioctl(pagemap, _IOWR('f', 16, a), &a) == 1 && r.end - r.start == H;
    }
    void Collect() {
        const int pm = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
        timespec  t0{}, t1{};
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint64_t room = 0, n = 0;
        int      bad = 0;
        while (pm >= 0 && n < POOL && bad < 24) {
            {
                std::scoped_lock l{lock}; // not while the game's own request is being filled
                if (gone && gone == n) break; // it has overtaken us
                if (!room && !(room = std::min<uint64_t>(Blocks(KEEP * 3 / 2), 32))) break;
                room--;
                uint8_t* const p = pool + n * H;
                if (madvise(p, H, POPULATE) || !Whole(pm, p)) {
                    madvise(p, H, MADV_DONTNEED), bad++;
                } else {
                    bad = 0, have.store(++n, std::memory_order_release);
                }
            }
            if (bad) usleep(2000);
        }
        if (pm >= 0) close(pm);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, "BCPS-HUGE %lu MB collected in pieces of 2 MB, %.2f s, given to the game so far: %lu MB\n", static_cast<unsigned long>(n * 2), static_cast<double>(t1.tv_sec - t0.tv_sec) + static_cast<double>(t1.tv_nsec - t0.tv_nsec) / 1e9, static_cast<unsigned long>(gone * 2));
        for (int i = 0; i < 60 && gone < n; i++) sleep(1);
        std::scoped_lock l{lock};
        if (gone < n) madvise(pool + gone * H, (n - gone) * H, MADV_DONTNEED); // not wanted
        fprintf(stderr, "BCPS-HUGE given to the game: %lu MB, %lu MB let go\n", static_cast<unsigned long>(gone * 2), static_cast<unsigned long>((n - gone) * 2));
        gone = n;
    }
    bool                  on = false;
    uint8_t *             flat = nullptr, *pool = nullptr;
    uint64_t              size = 0, gone = 0;
    std::atomic<uint64_t> have{0};
    std::vector<bool>     done;
    std::mutex            lock;
};
