"""Large pieces of the game's memory (a loading level, a buffer declared over a whole heap) are copied by several threads (called by
apply.sh with the shadPS4 source folder). One thread needed 1.0 to 1.9 s without a break for what The Last of Us binds at its
start, most of it for pages touched for the first time, and that game stops itself when a frame takes 2 s.
BCPS_OFF=c leaves it out, for comparing.
"""
import sys

SRC = sys.argv[1] + "/src/"


class File:
    def __init__(self, name):
        self.name, self.text = name, open(SRC + name).read()

    def put(self, old, new, after=False, times=1):
        if self.text.count(old) != times:
            sys.exit(f"bcps_copy.py: {self.name}: {old[:70]!r} is there {self.text.count(old)} times, not {times}")
        self.text = self.text.replace(old, old + new if after else new)

    def save(self):
        open(SRC + self.name, "w").write(self.text)


k = File("core/kernel/kernel.cpp")
k.put("""void MemoryManager::CopySparseMemory(VAddr virtual_addr, u8* dest, u64 size) {
    const auto& backing_pages = impl.BackingPages();
""", """/// Threads that wait for a large copy. One copy at a time; who comes meanwhile does without them.
class BcpsCopyThreads {
public:
    static constexpr u64 Piece = 1_MB;

    BcpsCopyThreads() {
        const u32 count = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 7u);
        for (u32 i = 0; i < count; ++i) {
            std::thread([this] { Work(); }).detach();
        }
    }

    /// Calls copy(offset, bytes) for all of size. False: busy with another one.
    bool Run(u64 size_, const std::function<void(u64, u64)>& copy_) {
        std::unique_lock one{owner, std::try_to_lock};
        if (!one) {
            return false;
        }
        {
            std::scoped_lock lk{mutex};
            copy = &copy_;
            size = size_;
            next = 0;
            ++job;
        }
        start.notify_all();
        Pieces(copy_, size_);
        std::unique_lock lk{mutex};
        copy = nullptr; // whoever has not started yet has nothing left to do
        done.wait(lk, [this] { return active == 0; });
        return true;
    }

private:
    void Pieces(const std::function<void(u64, u64)>& piece, u64 total) {
        for (u64 at; (at = next.fetch_add(Piece)) < total;) {
            piece(at, std::min(Piece, total - at));
        }
    }

    void Work() {
        Common::SetCurrentThreadName("shadPS4:Copy");
        u64 seen = 0;
        std::unique_lock lk{mutex};
        while (true) {
            start.wait(lk, [&] { return job != seen; });
            seen = job;
            if (!copy) {
                continue;
            }
            ++active;
            const auto* piece = copy;
            const u64 total = size;
            lk.unlock();
            Pieces(*piece, total);
            lk.lock();
            if (--active == 0) {
                done.notify_one();
            }
        }
    }

    std::mutex owner, mutex;
    std::condition_variable start, done;
    const std::function<void(u64, u64)>* copy{};
    u64 size{}, job{};
    std::atomic<u64> next{};
    u32 active{};
};

void MemoryManager::CopySparseMemory(VAddr virtual_addr, u8* dest, u64 size) {
    static const bool serial = [] {
        const char* off = std::getenv("BCPS_OFF");
        return off && std::strchr(off, 'c');
    }();
    if (size >= 4 * BcpsCopyThreads::Piece && !serial) {
        static auto* threads = new BcpsCopyThreads; // never ends: they may be waiting when the program does
        const auto t0 = std::chrono::steady_clock::now();
        if (threads->Run(size, [&](u64 at, u64 n) { BcpsCopyBacking(virtual_addr + at, dest + at, n); })) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            if (ms >= 100) {
                LOG_INFO(Kernel_Vmm, "Copied {} MB of the game's memory in {} ms", size >> 20, ms);
            }
            return;
        }
    }
    BcpsCopyBacking(virtual_addr, dest, size);
}

void MemoryManager::BcpsCopyBacking(VAddr virtual_addr, u8* dest, u64 size) {
    const auto& backing_pages = impl.BackingPages();
""")
k.text = k.text.replace("#include", """#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include "common/thread.h"
#include""", 1)
k.save()
k = File("core/kernel/kernel.h")
k.put("    void CopySparseMemory(VAddr source, u8* dest, u64 size);\n", """    /// CopySparseMemory by the calling thread alone
    void BcpsCopyBacking(VAddr source, u8* dest, u64 size);
""", after=True)
k.save()
