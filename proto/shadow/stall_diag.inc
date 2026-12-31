// Stall watchdog (BCPS_STALL_DIAG=<seconds>, off by default; included by bcps_shadow.cpp).
// When no frame has ended for that long, it samples the guest main thread and the frame thread a few times:
// registers, code bytes at RIP, stack words, host backtrace, plus the compute outputs still dirty (not yet
// written back to guest memory) and which registers point into them. Diagnostics only: nothing is changed.
namespace stall_diag {
struct Sample {
    std::atomic<int> state{0}; // 0 free, 1 requested, 2 filled
    greg_t gr[NGREG];
    uint8_t code[48];
    uint64_t stack[24];
    void* bt[48];
    int nbt;
    bool want_bt;
};
static Sample s_sample;
static std::atomic<uint64_t> s_frames{0};
static std::atomic<int> s_frame_tid{0};
static int Sig() { return SIGRTMAX - 5; }

static void Handler(int, siginfo_t*, void* uc_) {
    const int err = errno;
    auto* uc = static_cast<ucontext_t*>(uc_);
    if (s_sample.state.load(std::memory_order_acquire) == 1) {
        std::memcpy(s_sample.gr, uc->uc_mcontext.gregs, sizeof(s_sample.gr));
        std::memcpy(s_sample.code, reinterpret_cast<const uint8_t*>(uc->uc_mcontext.gregs[REG_RIP]) - 16,
                    sizeof(s_sample.code));
        std::memcpy(s_sample.stack, reinterpret_cast<const void*>(uc->uc_mcontext.gregs[REG_RSP]),
                    sizeof(s_sample.stack));
        s_sample.nbt = s_sample.want_bt ? backtrace(s_sample.bt, 48) : 0;
        s_sample.state.store(2, std::memory_order_release);
    }
    errno = err;
}

static void Take(int tid, const char* name, bool host) {
    s_sample.want_bt = host;
    s_sample.state.store(1, std::memory_order_release);
    if (syscall(SYS_tgkill, getpid(), tid, Sig())) {
        s_sample.state.store(0);
        return;
    }
    for (int i = 0; i < 200 && s_sample.state.load(std::memory_order_acquire) != 2; i++) usleep(1000);
    if (s_sample.state.load(std::memory_order_acquire) != 2) {
        std::fprintf(stderr, "NATIVE-STALL %s tid=%d: no answer\n", name, tid);
        s_sample.state.store(0);
        return;
    }
    static const struct { const char* n; int r; } R[] = {
        {"rip", REG_RIP}, {"rax", REG_RAX}, {"rbx", REG_RBX}, {"rcx", REG_RCX}, {"rdx", REG_RDX}, {"rsi", REG_RSI},
        {"rdi", REG_RDI}, {"rbp", REG_RBP}, {"rsp", REG_RSP}, {"r8", REG_R8},   {"r9", REG_R9},   {"r10", REG_R10},
        {"r11", REG_R11}, {"r12", REG_R12}, {"r13", REG_R13}, {"r14", REG_R14}, {"r15", REG_R15}};
    std::string o = fmt::format("NATIVE-STALL {} tid={}", name, tid);
    for (auto& r : R) o += fmt::format(" {}={:#x}", r.n, static_cast<uint64_t>(s_sample.gr[r.r]));
    o += "\nNATIVE-STALL   code[-16..32]=";
    for (uint8_t b : s_sample.code) o += fmt::format("{:02x}", b);
    o += "\nNATIVE-STALL   stack=";
    for (uint64_t v : s_sample.stack) o += fmt::format("{:x} ", v);
    for (auto& r : R) {
        uint64_t base = 0, size = 0;
        int kind = 0;
        if (bcps_native_dirty_at(static_cast<uint64_t>(s_sample.gr[r.r]), &base, &size, &kind))
            o += fmt::format("\nNATIVE-STALL   {} is inside dirty {} {:#x}+{:#x}", r.n, kind ? "image" : "buffer", base,
                             size);
    }
    for (int i = 0; i < s_sample.nbt; i++) {
        Dl_info di{};
        if (dladdr(s_sample.bt[i], &di) && di.dli_fname) {
            const char* sl = std::strrchr(di.dli_fname, '/');
            o += fmt::format("\nNATIVE-STALL   #{} {}+{:#x} {}", i, sl ? sl + 1 : di.dli_fname,
                             reinterpret_cast<uint64_t>(s_sample.bt[i]) - reinterpret_cast<uint64_t>(di.dli_fbase),
                             di.dli_sname ? di.dli_sname : "");
        }
    }
    std::fprintf(stderr, "%s\n", o.c_str());
    s_sample.state.store(0);
}

static void Watch(int secs) {
    uint64_t seen = 0;
    int idle = 0, rounds = 0;
    for (;;) {
        sleep(1);
        const uint64_t f = s_frames.load();
        if (f != seen) {
            seen = f;
            idle = rounds = 0;
            continue;
        }
        if (seen < 2 || ++idle < secs || rounds >= 6) continue;
        rounds++;
        std::fprintf(stderr, "NATIVE-STALL round %d: no frame for %d s after frame %llu\n", rounds, idle,
                     static_cast<unsigned long long>(seen));
        if (rounds == 1) bcps_native_dump_dirty();
        std::error_code ec;
        for (auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
            char name[32] = "";
            if (FILE* fp = std::fopen((e.path() / "comm").c_str(), "r")) {
                if (std::fgets(name, sizeof(name), fp)) name[std::strcspn(name, "\n")] = 0;
                std::fclose(fp);
            }
            if (!std::strcmp(name, "Game:Main")) Take(std::atoi(e.path().filename().c_str()), name, false);
        }
        if (const int t = s_frame_tid.load()) Take(t, "frame-thread", true);
        std::fflush(stderr);
    }
}

static void Frame() {
    static const int secs = [] {
        const char* e = std::getenv("BCPS_STALL_DIAG");
        const int v = e ? std::atoi(e) : 0;
        if (v > 0) {
            void* warm[4];
            (void)backtrace(warm, 4); // loads libgcc_s now, not inside the handler
            struct sigaction sa{};
            sa.sa_sigaction = Handler;
            sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
            sigaction(Sig(), &sa, nullptr);
            std::thread(Watch, v).detach();
        }
        return v;
    }();
    if (secs <= 0) return;
    s_frame_tid.store(static_cast<int>(syscall(SYS_gettid)));
    s_frames.fetch_add(1);
}
} // namespace stall_diag
