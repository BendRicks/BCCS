// SPDX-License-Identifier: GPL-2.0-or-later
//
// The builder thread (BCPS_NATIVE_BUILDER=1, two-thread mode only). Included by bcps_shadow.cpp.
//
//   shadPS4's command thread  --BOp ring-->  builder (Draw/Compute: state, modules, IB)  --bcps_mt ring-->  native thread
//
// The command thread copies what a draw needs (changed register blocks, user data, shadPS4's flat buffer) and goes
// on. Everything else the library does runs either on the builder, in order, or on the caller after the builder has
// caught up (BuilderDrain), so bcps_mt still sees one producer at a time; g.lock covers the hand-over.
//
// BCPS_NATIVE_BUILDERS=N (1..6): N builder threads read the same ring. Each applies every register change to its own
// copy; draw and dispatch number k is built by thread k mod N (BOp::who) with that thread's State, and BuilderTurn lets it into
// bcps_mt only after operation k-1 is through, so the native thread sees the same order as with one builder.
//
// Labels are queued too: the guest may reuse memory only when the draws before the label are done. The front keeps
// its own table of labels not written yet for WAIT_REG_MEM; labels are written strictly in order, so a count is enough.

#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

enum { BOP_WRAP, BOP_DRAW, BOP_COMPUTE, BOP_LABEL, BOP_STOP, BOP_GDS, BOP_FRAME, BOP_DISPLAY, BOP_ROWS, BOP_FILL, BOP_WRITE, BOP_QUERY, BOP_COPY, BOP_JOIN };
struct BOp {
    u32 type, bytes;
    u64 seq;
    u32 who;   // the builder that does it, kWhoFirst: the first that gets to it
    u32 heavy; // number of the last draw or dispatch, this one included
    u32 asc;   // from one of the game's compute queues
};
struct BOpDraw {
    BOp op;
    u32 nblk;
    u64 state; // StateHash of all registers
    BcpsDraw d;
};
struct BOpCompute {
    BOp op;
    bool async; // the front did not wait for it
    BcpsCompute c;
};
struct BOpLabel {
    BOp op;
    int kind;
    u32 bytes;
    u64 addr, data, no;
};

struct BOpFrame {
    BOp op;
    double wall_ms;
};
struct BOpDisplay {
    BOp op;
    u32 token;
    u64 va, uid;
};
struct BOpRows {
    BOp op;
    u64 dst, src, ctl;
    u32 n, stride;
    bool pending;
};
struct BOpFill { // and BOP_COPY; PENDING: queued work still writes there
    BOp op;
    u64 dst, src;
    u32 bytes, value;
    bool pending;
};
struct BOpQuery { // N counters of 8 bytes, 16 apart
    BOp op;
    u64 dst, value;
    u32 n;
};
struct BOpWrite { // the bytes follow
    BOp op;
    u64 dst;
    u32 bytes, ctl[3];
    bool pending; // queued work of the GPU writes there before
};
struct BOpGds {
    BOp op;
    int kind;
    u32 bytes, value;
    u64 dst, src;
};

constexpr u64 kBRing = 16u << 20;
constexpr u32 kBlk = 16; // dwords per register block
constexpr u32 kNregs = 0xD000;
// What p4g_* reads: graphics SH registers, context registers, VGT_PRIMITIVE_TYPE.
constexpr struct { u32 first, last; } kRegRanges[] = {{0x2C00, 0x2D80}, {0xA000, 0xA400}, {0xC240, 0xC280}};
constexpr u32 kMaxBlk = (0x180 + 0x400 + 0x40) / kBlk;
// A hash of those registers that changes with every word, but for what differs from object to object and is not part of a
// draw's commands as we make them: user data and address of each shader, and the draw's counts and index buffer.
bool StateWord(u32 w) {
    if (w < 0x2D80) {
        const u32 k = w & 0x3F;
        return k != 8 && k != 9 && !(k >= 0xC && k < 0x1C);
    }
    switch (w) {
    case 0xA1F9: case 0xA1FA: case 0xA29D: case 0xA29E: case 0xA29F: case 0xA2A2: // VGT_DMA_*, NUM_INSTANCES
    case 0xC243: case 0xC24C: case 0xC24D: return false;                          // VGT_INDEX_TYPE, NUM_INDICES, NUM_INSTANCES
    }
    return true;
}
u64 StateMix(u32 w, u32 v) {
    u64 x = (u64(w) << 32 | v) * 0x9E3779B97F4A7C15ull;
    x = (x ^ x >> 29) * 0xBF58476D1CE4E5B9ull;
    return x ^ x >> 32;
}

struct Builder {
    int on = -1;
    bool running = false;
    std::thread thread[6];
    int n = 1;
    u8* ring = nullptr;
    // front
    alignas(64) u64 head = 0, seq = 0, heavy = 0, read = 0; // read: up to here every builder has read, as last looked at
    std::vector<u32> fregs;
    u64 fstate = 0; // their StateHash
    std::unordered_map<u64, bool> cs_async; // dispatches known not to need the front to wait
    alignas(64) std::atomic<u64> pub{0};
    struct alignas(64) Tail { std::atomic<u64> v{0}; } tails[6];
    Tail at[6]; // the operation each builder works on, 0: none
    alignas(64) std::atomic<u64> done{0}; // operations through, in order
    alignas(64) std::atomic<u32> wake_b{0}, wake_f{0}, sleep_b{0}, sleep_f{0};
    alignas(64) std::atomic<u64> lab_written{0};
    std::atomic<bool> relearn{false}, last_inline{false};
    std::atomic<u64> errors{0};
    u64 lab_n = 0;
    void (*write)(uint64_t, uint64_t, uint32_t) = nullptr;
    struct Lab {
        u64 addr, data, n;
        u32 bytes, asc;
    };
    u32 asc = 0; // the command thread is on a compute queue
    std::array<Lab, 4096> lab{};
    std::array<u64, 4096> lab_last{}; // address of label number n
    // per frame
    struct {
        u64 draws, computes, labels, blocks, bytes, drains[8];
        double wait_us[8], full_us;
    } st{};
    std::atomic<double> busy_us{0}, turn_us{0};
    u64 tail() const { // how far every thread has read
        u64 t = tails[0].v.load();
        for (int i = 1; i < n; i++) t = std::min(t, tails[i].v.load());
        return t;
    }
};
Builder b;
thread_local u64 t_op = 0; // the operation this builder thread is on
std::atomic<u64> g_turn{0}; // operations up to this one have their place in the native queue (b.done: are finished with)
enum { BW_FRAME, BW_COPY, BW_CS, BW_LABEL, BW_WRITE, BW_FILL, BW_OTHER };

double BNow() {
    return bcps_native_now_us();
}
void BWait(std::atomic<u32>& a, u32 v) { syscall(SYS_futex, &a, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0); }
void BWake(std::atomic<u32>& a) {
    a.fetch_add(1);
    syscall(SYS_futex, &a, FUTEX_WAKE_PRIVATE, 0x7fffffff, nullptr, nullptr, 0);
}
bool BuilderOn() {
    if (b.on < 0) {
        const char* e = std::getenv("BCPS_NATIVE_BUILDER");
        b.on = e && *e == '1' && g.native && bcps_mt_on() && !g.aco_async && !g.budget_ms;
    }
    return b.on == 1;
}

// A label of a compute queue may be written before those queued ahead of it (bcps_lane.h): its number, and it counts in its turn.
std::atomic<u64> g_lab_ahead[4096];
void BLabelWrite(uint64_t addr, uint64_t data, uint32_t bytes) {
    if (bytes & BCPS_LABEL_AHEAD) {
        g_lab_ahead[bcps_mt_label_no % 4096] = bcps_mt_label_no; // first: once the game sees the value it may use the label anew
        b.write(addr, data, bytes & ~BCPS_LABEL_AHEAD);
        return;
    }
    if (bytes) b.write(addr, data, bytes); // 0: a dropped label
    b.lab_written.fetch_add(1);
}

// With Vulkan off shadPS4's image of a target holds nothing of value, and its texture cache belongs to the front.
int BuilderSeed(void*, int kind, unsigned, unsigned plane, uint64_t guest_va, unsigned w, unsigned h, unsigned bpe,
                uint8_t*, char*, size_t) {
    static u64 n = 0;
    if (n++ < 16)
        std::fprintf(stderr, "NATIVE-TT zero seed of %#llx kind=%d plane=%u %ux%u bpe=%u\n", (unsigned long long)guest_va,
                     kind, plane, w, h, bpe);
    return 0; // zeroed by the caller
}

void BuilderError(const char* what, u64 h0, u64 h1, const char* step, const char* why) {
    if (b.errors.fetch_add(1) < 32)
        std::fprintf(stderr, "NATIVE-TT build %s %016llx %016llx failed: %s: %s\n", what, (unsigned long long)h0,
                     (unsigned long long)h1, step ? step : "?", why ? why : "");
}

struct DispInfo { u64 uid, bo, content; u32 w, h, bpe, sw; };
std::unordered_map<u64, DispInfo> g_disp; // front: what is shown at a guest address
u32 g_disp_next = 0;
std::atomic<bool> g_disp_bad{false};
std::atomic<u32> g_disp_done{0};
constexpr u32 kCpuToken = 0x80000000u; // tokens of their own: the native thread has read everything, the GPU may be at work
u32 g_cpu_next = 0;
std::atomic<u32> g_cpu_done{0};
void TabDone(u64 no);
void BDisplayDone(uint64_t token, uint64_t ok, uint32_t) {
    if (token >> 30 == 1) return TabDone(token & 0x3fffffff);
    if (token & kCpuToken) {
        g_cpu_done = u32(token) & ~kCpuToken;
        syscall(SYS_futex, &g_cpu_done, FUTEX_WAKE_PRIVATE, 0x7fffffff, nullptr, nullptr, 0);
        return;
    }
    if (!ok) g_disp_bad = true;
    g_disp_done = u32(token);
    syscall(SYS_futex, &g_disp_done, FUTEX_WAKE_PRIVATE, 0x7fffffff, nullptr, nullptr, 0);
}
void BuilderFrameEnd(double wall_ms);
void DrawOne(const BcpsDraw* d, BcpsResult* r);           // bcps_shadow.cpp, g.lock held
void ComputeOne(const BcpsCompute* c, BcpsComputeResult* r);

BcpsStage* const* BStages(BcpsDraw& d, BcpsStage* (&out)[7]) {
    out[0] = &d.vs, out[1] = &d.ps, out[2] = &d.ls, out[3] = &d.hs, out[4] = &d.es, out[5] = &d.gs, out[6] = &d.copy;
    return out;
}
constexpr size_t BPad(size_t n) { return (n + 15) & ~size_t(15); }
u64 BuilderOp() { return t_op; }

thread_local double t_hold = 0; // timeline: since when this builder has had the turn
void TurnStuck(); // says who has it
std::atomic<u64> g_turn_long{0}; // a builder that stands ready without a processor holds up all others
void BuilderTurn() {
    if (!t_op) return;
    if (g_turn.load() >= t_op - 1) {
        if (g_tl_on && !t_hold) t_hold = BNow();
        return;
    }
    const double t0 = BNow();
    while (g_turn.load() < t_op - 1) {
        // Sleep only when the other thread compiles a shader. With 300 us here a short delay of one builder put the others to
        // sleep, and waking up took 70-300 us at every turn from then on: 3-5 ms of such a frame.
        if (const double us = BNow() - t0; us >= 5000) {
            usleep(20);
            if (static thread_local double said = 0; us > 3e6 && BNow() - said > 1e7) said = BNow(), TurnStuck();
        }
        else if (BcpsArm(&g_turn); g_turn.load() < t_op - 1) BcpsWait(50);
    }
    if (const double us = BNow() - t0; us > 400) g_turn_long.fetch_add(1, std::memory_order_relaxed);
    t_waited += BNow() - t0;
    b.turn_us.store(b.turn_us.load(std::memory_order_relaxed) + BNow() - t0, std::memory_order_relaxed);
    if (g_tl_on) bcps_tl_add("turn", t_op, t0), t_hold = BNow();
}
thread_local u64 t_labels_to = 0; // this builder has queued the labels up to here ahead of itself (BuilderLabels)
void BuilderPass() { // called by bcps_mt_draw on the builder whose turn it is
    if (t_op) g_turn = std::max(t_op, t_labels_to);
    if (g_tl_on && t_hold) bcps_tl_add("hold", t_op, t_hold);
    t_hold = 0;
}
// Draws ready before their turn (BcpsPark): the builder leaves them here and goes on, instead of waiting for the slowest of the others,
// 3 of 15 ms in Until Dawn. Whoever ends an operation publishes what is next in order, as far as that goes. BCPS_NATIVE_PARK=0 or
// 10000 in DIR/off: off.
constexpr u64 kParks = 64;
struct alignas(64) Parked { std::atomic<u64> op{0}; BcpsPark p; }; // OP: 0 free
Parked g_parks[kParks];
std::atomic<bool> g_draining{false};
thread_local bool t_parked = false;
BcpsPark* ParkSlot() {
    const u64 turn = g_turn.load();
    if (!t_op || (bcps_live_bits & 0x10000) || turn >= t_op - 1) return nullptr; // its turn already
    if (turn + kParks < t_op) return nullptr; // the operation with the same place may still be on its way there
    Parked& s = g_parks[t_op % kParks];
    return s.op.load() ? nullptr : &s.p;
}
void ParkPut(BcpsPark*) { g_parks[t_op % kParks].op = t_op, t_parked = true; }
void TurnStuck() {
    std::string t = fmt::format("NATIVE-TURN op {} waits; turn {} done {} queued {}; at work on", t_op, g_turn.load(), b.done.load(), b.pub.load());
    for (int i = 0; i < b.n; i++) t += fmt::format(" {}", b.at[i].v.load());
    t += fmt::format("; ready{}", g_draining.load() ? " (being put in)" : "");
    for (const Parked& p : g_parks)
        if (const u64 k = p.op.load()) t += fmt::format(" {}", k);
    std::fprintf(stderr, "%s\n", t.c_str());
}
void BuilderDone(u64 op);
void ParkDrain() {
    for (;;) {
        const u64 at = g_turn.load() + 1;
        if (g_parks[at % kParks].op.load() != at) return;
        if (g_draining.exchange(true)) return; // whoever is at it looks again after letting go
        for (;;) {
            const u64 k = g_turn.load() + 1;
            Parked& s = g_parks[k % kParks];
            if (s.op.load() != k) break;
            const double t0 = g_tl_on ? BNow() : 0;
            bcps_mt_park_publish(&s.p);
            g_turn = k;
            bcps_mt_park_noted(&s.p);
            s.op = 0;
            BuilderDone(k);
            if (b.sleep_f.load()) BWake(b.wake_f);
            if (g_tl_on) bcps_tl_add("drain", k, t0);
        }
        g_draining = false;
    }
}
void BuilderReadsWait() { // the operations before this one have noted what they read (they do it after their turn)
    if (t_op)
        BCPS_WAIT_WHILE(&b.done, b.done.load() < t_op - 1)
}
State* BuilderState() { // a second state with the first one's settings
    State* s = new State;
    const State& m = g_main;
    s->open = m.open, s->readable = m.readable, s->user = m.user, s->aco = m.aco;
    s->aco_compile = m.aco_compile, s->aco_compile_tess = m.aco_compile_tess, s->aco_compile_geom = m.aco_compile_geom;
    s->aco_free = m.aco_free, s->aco_layout = m.aco_layout, s->aco_chip = m.aco_chip;
    s->aco_texture = m.aco_texture, s->aco_texture_into = m.aco_texture_into;
    s->aco_texture_slice_into = m.aco_texture_slice_into, s->aco_linearize = m.aco_linearize;
    s->aco_tile = m.aco_tile, s->aco_tile_nt = m.aco_tile_nt, s->aco_patch_nt = m.aco_patch_nt;
    s->aco_target_view = m.aco_target_view;
    s->aco_path = m.aco_path, s->server = m.server, s->cache_dir = m.cache_dir;
    s->inproc = m.inproc, s->meta_text = m.meta_text, s->native = m.native, s->exp_events = m.exp_events;
    s->frame_steps = m.frame_steps, s->aco_timeout_ms = m.aco_timeout_ms, s->aco_async = m.aco_async;
    s->log = m.log, s->budget_ms = m.budget_ms, s->summary_every = m.summary_every;
    return s;
}
// Shaders nobody has compiled yet, ahead of the builders (BCPS_NATIVE_AHEAD=N helpers, default 6, 0: none). A level that
// loads shows hundreds of new shaders in one frame, and on the first start of a game each has to be compiled: with only the
// builders at it the game stood still for two seconds, which some games take for a hung GPU. The front looks at each draw
// and dispatch; the first one with a pair of shaders goes to the helpers as well, with a copy of all it needs. A helper does
// what the builder will do up to the machine code and throws its own result away: the finished program is in the caches the
// builder looks at first, and a builder that is there too early waits for it (SpvTurn, AcoTurn).
//
// A helper reads the game's memory as it is now, not as it was for that draw. What it compiles then may not fit, and the
// builder compiles anew; nothing wrong comes of it. The memory is still there: the game may only take it back after a label
// or a flip behind the draw, and those wait for the helpers that are at work for operations before them (AheadSettle).
struct AheadJob {
    u64 op;
    bool compute;
    std::vector<u32> regs; // kRegRanges
    std::vector<u8> mem;   // user data and flat buffers
    BcpsDraw d;
    BcpsCompute c;
    std::vector<u32> spv; // only ACO is wanted, for this program (AheadAco)
    const char* stage;
    unsigned col_format;
};
struct Ahead {
    int n = -1;
    std::mutex mu;
    std::condition_variable work, idle;
    std::deque<std::unique_ptr<AheadJob>> q;
    std::vector<u64> at; // the operation each helper works for, 0: none
    std::atomic<u32> live{0};
    std::atomic<u64> made{0};
    std::vector<std::thread> thread;
    bool stop = false;
    std::vector<u64> seen; // front: pairs of shaders that have been here
    u32 nseen = 0;
};
Ahead g_ahead;
void Draw(const BcpsDraw* d, BcpsResult* r);
void Compute(const BcpsCompute* c, BcpsComputeResult* r);
void AheadMain(int id) {
    char name[16];
    std::snprintf(name, sizeof(name), "BCPS:Ahead%d", id + 1); // on the builders' cores (bcps_pin.c)
    pthread_setname_np(pthread_self(), name);
    bcps_pin_ours();
    g_st = BuilderState();
    t_ahead = true;
    Ahead& A = g_ahead;
    std::vector<u32> regs(kNregs, 0);
    std::unique_lock lk(A.mu);
    for (;;) {
        if (!A.work.wait_for(lk, std::chrono::seconds(20), [&] { return A.stop || !A.q.empty(); })) {
            if (g.aco_server.fd >= 0) { // nothing new for a while: its compiler need not take memory
                lk.unlock();
                ServerEnded(g.aco_server, true);
                lk.lock();
            }
            continue;
        }
        if (A.stop) break;
        const std::unique_ptr<AheadJob> j = std::move(A.q.front());
        A.q.pop_front();
        A.at[size_t(id)] = j->op;
        lk.unlock();
        g.deferred = false;
        g.call_t0 = std::chrono::steady_clock::now();
        try {
            if (!j->spv.empty()) {
                std::string txt, why;
                std::vector<u32> code;
                if (!AcoTurn::Busy(AcoCacheHash(j->spv, j->stage, j->col_format))) AcoCompile(j->spv, j->stage, j->col_format, txt, code, why);
            } else if (j->compute) {
                BcpsComputeResult r;
                Compute(&j->c, &r);
            } else {
                size_t k = 0;
                for (const auto& rg : kRegRanges) std::memcpy(&regs[rg.first], &j->regs[k], (rg.last - rg.first) * 4), k += rg.last - rg.first;
                j->d.regs = regs.data();
                BcpsResult r;
                Draw(&j->d, &r);
            }
        } catch (...) { // the builder will meet it too
        }
        g.vs_programs.clear(), g.ps_programs.clear(), g.cs_programs.clear(), g.tess_cache.clear(), g.geom_cache.clear();
        A.made.fetch_add(1, std::memory_order_relaxed);
        lk.lock();
        A.at[size_t(id)] = 0;
        A.live.fetch_sub(1);
        A.idle.notify_all();
    }
    lk.unlock();
    if (g.aco_server.fd >= 0) ServerEnded(g.aco_server, true);
}
bool AheadOn() {
    Ahead& A = g_ahead;
    if (A.n >= 0) return A.n > 0;
    const char* e = std::getenv("BCPS_NATIVE_AHEAD");
    A.n = SpvCacheMode() == 1 && !g_main.inproc ? e && *e ? std::clamp(std::atoi(e), 0, 14) : 6 : 0;
    A.at.assign(size_t(A.n), 0);
    A.seen.assign(1u << 16, 0);
    for (int i = 0; i < A.n; i++) A.thread.emplace_back(AheadMain, i);
    return A.n > 0;
}
// Has KEY been here? If not, it has now.
bool AheadSeen(u64 key) {
    Ahead& A = g_ahead;
    key |= 1;
    const u32 mask = u32(A.seen.size()) - 1;
    u32 i = u32(key >> 40) & mask;
    for (; A.seen[i]; i = (i + 1) & mask)
        if (A.seen[i] == key) return true;
    if (++A.nseen > mask / 2) std::fill(A.seen.begin(), A.seen.end(), 0), A.nseen = 1, i = u32(key >> 40) & mask;
    A.seen[i] = key;
    return false;
}
void AheadPush(std::unique_ptr<AheadJob> j) {
    Ahead& A = g_ahead;
    {
        std::lock_guard lk(A.mu);
        A.q.push_back(std::move(j));
        A.live.fetch_add(1);
    }
    A.work.notify_one();
}
// It reads nothing of the game's, so no label waits for it, and somebody waits for the result: first in the line.
void AheadAco(const Module* m, const char* stage, unsigned col_format) {
    if (g_ahead.n <= 0) return;
    auto j = std::make_unique<AheadJob>();
    j->op = ~0ull, j->compute = false, j->stage = stage, j->col_format = col_format;
    j->spv = m->prog->Spv();
    Ahead& A = g_ahead;
    {
        std::lock_guard lk(A.mu);
        A.q.push_front(std::move(j));
        A.live.fetch_add(1);
    }
    A.work.notify_one();
}
// D: with its user data and flat buffers in the BYTES at FROM (the operation in the ring).
void AheadDraw(u64 op, const BcpsDraw& d, const u8* from, size_t bytes, const u32* regs) {
    if (!AheadOn()) return;
    u64 key = StateMix(1, regs[0xA1C5]) ^ StateMix(2, regs[0xA1C4]) ^ StateMix(3, regs[0xA1B3]) ^ StateMix(4, regs[0xA203]) ^
              StateMix(5, u32(d.depth_only) << 8 | d.colour_active_mask);
    BcpsStage* st[7];
    BStages(const_cast<BcpsDraw&>(d), st);
    for (u32 i = 0; i < 7; i++)
        if (st[i]->code) key ^= StateMix(8 + i, u32(st[i]->hash)) ^ StateMix(16 + i, u32(st[i]->hash >> 32));
    if (AheadSeen(key)) return;
    BcpsDraw c = d;
    BStages(c, st);
    auto j = std::make_unique<AheadJob>();
    j->op = op, j->compute = false;
    j->mem.assign(from, from + bytes);
    for (const auto& rg : kRegRanges) j->regs.insert(j->regs.end(), regs + rg.first, regs + rg.last);
    for (BcpsStage* s : st)
        for (const u32** w : {&s->user_data, &s->flat})
            if (const u8* p = reinterpret_cast<const u8*>(*w); p >= from && p < from + bytes) *w = reinterpret_cast<const u32*>(j->mem.data() + (p - from));
    j->d = c;
    AheadPush(std::move(j));
}
void AheadCompute(u64 op, const BcpsCompute& c, const u8* from, size_t bytes) {
    if (!AheadOn() || AheadSeen(StateMix(32, u32(c.hash)) ^ StateMix(33, u32(c.hash >> 32)))) return;
    auto j = std::make_unique<AheadJob>();
    j->op = op, j->compute = true;
    j->mem.assign(from, from + bytes);
    j->c = c;
    for (const u32** w : {&j->c.user_data, &j->c.flat})
        if (const u8* p = reinterpret_cast<const u8*>(*w); p >= from && p < from + bytes) *w = reinterpret_cast<const u32*>(j->mem.data() + (p - from));
    AheadPush(std::move(j));
}
// No helper reads the game's memory for operations up to SEQ any more.
void AheadSettle(u64 seq) {
    Ahead& A = g_ahead;
    if (!A.live.load()) return;
    std::unique_lock lk(A.mu);
    const size_t was = A.q.size();
    std::erase_if(A.q, [&](const auto& j) { return j->op <= seq; });
    A.live.fetch_sub(u32(was - A.q.size()));
    A.idle.wait(lk, [&] { return std::none_of(A.at.begin(), A.at.end(), [&](u64 o) { return o && o <= seq; }); });
}
// A dispatch keeps its turn for a microsecond and then copies what it needs for four more. The label behind it is this builder's too, and
// it came after the copy, with all other builders waiting for it: with a label behind each of 1200 dispatches (The Last of Us) that was
// 5 ms of a frame in which five threads did the work of one. A label needs the dispatch's place in the order and nothing else, so it is
// queued before the turn goes on. 200000 in DIR/off: as before.
thread_local const BOp* t_cur = nullptr; // the operation this builder is at, and where it lies
thread_local u64 t_cur_at = 0;
std::atomic<u64> g_labels_early{0};
void BuilderLabels() {
    const BOp* const cur = t_cur;
    if (!t_op || !cur || cur->seq != t_op || (bcps_live_bits & 0x200000) || g_ahead.live.load() || g_turn.load() != t_op - 1) return;
    u64 at = t_cur_at + cur->bytes, seq = t_op;
    while (b.pub.load() > seq) {
        const BOp* n = reinterpret_cast<const BOp*>(b.ring + at % kBRing);
        if (n->type == BOP_WRAP) at += n->bytes, n = reinterpret_cast<const BOp*>(b.ring + at % kBRing);
        if (n->type != BOP_LABEL || n->who != cur->who || n->heavy != cur->heavy) break;
        const auto* o = reinterpret_cast<const BOpLabel*>(n);
        if (!bcps_mt_label_fits(o->addr, o->bytes)) break;
        bcps_mt_asc = n->asc, bcps_mt_label_no = o->no;
        if (!bcps_mt_label(o->kind, o->addr, o->data, o->bytes, BLabelWrite)) break; // nothing was queued: in its own time
        t_labels_to = seq = n->seq, at += n->bytes;
        g_labels_early.fetch_add(1, std::memory_order_relaxed);
    }
    bcps_mt_asc = cur->asc;
}
void AheadStop() {
    Ahead& A = g_ahead;
    if (A.n <= 0) return;
    {
        std::lock_guard lk(A.mu);
        A.stop = true;
    }
    A.work.notify_all();
    for (auto& t : A.thread) t.join();
    A.thread.clear(), A.n = 0;
}
State* g_bstate[6];
// The counters of the extra builders go into the first state (all builders idle, frame end or close).
void BuilderMerge(bool all) {
    for (int i = 1; i < b.n; i++) {
        State* s = g_bstate[i];
        if (!s) continue;
        for (auto [to, from] : {std::pair{&g_main.frame, &s->frame}, std::pair{&g_main.total, &s->total}}) {
            to->draws += from->draws, to->ok += from->ok, to->compiles += from->compiles, to->us += from->us;
            *from = {};
        }
        for (auto f : {&State::native_ok, &State::native_fail, &State::computes, &State::compute_ok, &State::compute_fail,
                       &State::frame_cs_calls, &State::cache_hits, &State::cache_misses})
            g_main.*f += s->*f, s->*f = 0;
        g_main.compute_us += s->compute_us, g_main.frame_compute_us += s->frame_compute_us;
        g_main.frame_cs_native_us += s->frame_cs_native_us;
        s->compute_us = s->frame_compute_us = s->frame_cs_native_us = 0, s->pos = 0;
        for (const auto& [k, n] : s->refusals) g_main.refusals[k] += n;
        s->refusals.clear();
        if (all || g_main.frames % 600 == 599)
            for (const auto& [k, ok] : s->pairs) g_main.pairs[k] |= ok;
    }
}

void BuilderErrorDump(BOpDraw* o);
void BuilderRun(BOp* op, u32* bregs, bool mine) {
    if (op->type == BOP_DRAW) {
        auto* o = reinterpret_cast<BOpDraw*>(op);
        const u8* p = reinterpret_cast<const u8*>(o) + BPad(sizeof(BOpDraw));
        const u16* idx = reinterpret_cast<const u16*>(p);
        p += BPad(o->nblk * 2);
        for (u32 i = 0; i < o->nblk; i++, p += kBlk * 4) std::memcpy(bregs + u32(idx[i]) * kBlk, p, kBlk * 4);
    }
    if (!mine) {
        if (op->type == BOP_FRAME) // the frame end looks at every builder's counters
            BCPS_WAIT_WHILE(&b.done, b.done.load() < op->seq)
        return;
    }
    if (op->type == BOP_FRAME) {
        BuilderTurn();
        BuilderFrameEnd(reinterpret_cast<const BOpFrame*>(op)->wall_ms);
        return;
    }
    std::lock_guard lk(g.lock);
    switch (op->type) {
    case BOP_DRAW: {
        auto* o = reinterpret_cast<BOpDraw*>(op);
        // The ring is shared with the other builders, but only this one looks at the draw itself.
        o->d.regs = bregs;
        BcpsResult r;
        t_state = o->state | 1;
        DrawOne(&o->d, &r);
        t_state = 0;
        if (!r.ok || !r.submitted) BuilderErrorDump(o);
        if (!r.ok || !r.submitted)
            BuilderError("draw", o->d.vs.hash, o->d.ps.hash, r.step, r.ok ? r.native_err : r.reason);
        break;
    }
    case BOP_COMPUTE: {
        auto* o = reinterpret_cast<BOpCompute*>(op);
        BcpsComputeResult r;
        ComputeOne(&o->c, &r);
        BuilderTurn(); // refused before it got to the queue
        if (!r.ok || !r.submitted) BuilderError("compute", o->c.hash, 0, r.step, r.ok ? r.native_err : r.reason);
        b.last_inline = bcps_mt_last_compute_inline();
        if (b.last_inline && o->async) b.relearn = true;
        break;
    }
    case BOP_LABEL: {
        const auto* o = reinterpret_cast<const BOpLabel*>(op);
        BuilderTurn();
        AheadSettle(op->seq);
        bcps_mt_label_no = o->no;
        if (!bcps_mt_label(o->kind, o->addr, o->data, o->bytes, BLabelWrite))
            BLabelWrite(o->addr, o->data, bcps_mt_label_ok(1, o->addr, o->data, o->bytes, op->seq));
        break;
    }
    case BOP_JOIN:
        BuilderTurn();
        bcps_mt_join();
        break;
    case BOP_DISPLAY: {
        const auto* o = reinterpret_cast<const BOpDisplay*>(op);
        BuilderTurn();
        AheadSettle(op->seq);
        bcps_mt_display(o->va, o->uid, o->token, BDisplayDone);
        break;
    }
    case BOP_ROWS: { // after everything before it: the rows are compared, copied or handed to the GPU here
        const auto* o = reinterpret_cast<const BOpRows*>(op);
        char err[256] = "";
        uint64_t q[BCPS_MT_ROWQ][2];
        int nq = 0;
        BuilderTurn();
        if (bcps_mt_cp_copy_rows(o->dst, o->src, o->ctl, o->n, o->stride, o->pending, q, &nq, err, sizeof(err)))
            BuilderError("rows", o->dst, o->src, "rows", err);
        break;
    }
    case BOP_FILL: {
        const auto* o = reinterpret_cast<const BOpFill*>(op);
        char err[256] = "";
        BuilderTurn();
        if (bcps_mt_cp_fill(o->dst, o->bytes, o->value, false, o->pending, err, sizeof(err))) BuilderError("fill", o->dst, o->bytes, "fill", err);
        break;
    }
    case BOP_COPY: {
        const auto* o = reinterpret_cast<const BOpFill*>(op);
        char err[256] = "";
        BuilderTurn();
        if (bcps_mt_cp_copy(o->dst, o->src, o->bytes, false, false, o->pending, err, sizeof(err))) BuilderError("copy", o->dst, o->src, "copy", err);
        break;
    }
    case BOP_WRITE: { // a copy of one row
        const auto* o = reinterpret_cast<const BOpWrite*>(op);
        char err[256] = "";
        uint64_t q[BCPS_MT_ROWQ][2];
        int nq = 0;
        BuilderTurn();
        if (bcps_mt_cp_copy_rows(o->dst, u64(reinterpret_cast<uintptr_t>(o + 1)), u64(reinterpret_cast<uintptr_t>(o->ctl)), 1,
                                 o->bytes, o->pending, q, &nq, err, sizeof(err)))
            BuilderError("write", o->dst, o->bytes, "write", err);
        break;
    }
    case BOP_QUERY: {
        const auto* o = reinterpret_cast<const BOpQuery*>(op);
        char err[256] = "";
        BuilderTurn();
        if (bcps_mt_query(o->dst, o->value, o->n, err, sizeof(err))) BuilderError("query", o->dst, o->n, "query", err);
        break;
    }
    case BOP_GDS: {
        const auto* o = reinterpret_cast<const BOpGds*>(op);
        char err[256] = "";
        BuilderTurn();
        if (bcps_mt_gds_op(o->kind, o->dst, o->src, o->bytes, o->value, err, sizeof(err))) BuilderError("gds", o->dst, 0, "gds", err);
        break;
    }
    default: break;
    }
}

// Operations end in any order; b.done moves over those that have. Whoever ends one moves it as far as it goes: with
// sequentially consistent accesses either this thread sees the next operation's mark or its thread sees b.done here.
std::atomic<u64> g_fin[1u << 19];
static_assert(kBRing / 64 < (1u << 19));
void BuilderDone(u64 op) {
    g_fin[op % (1u << 19)] = op;
    for (u64 d = b.done.load(); g_fin[(d + 1) % (1u << 19)].load() == d + 1;)
        if (b.done.compare_exchange_strong(d, d + 1)) d++;
}
// Draws in turn, one to each builder, made all wait for the one with a long draw behind it. Now the first builder that gets to a draw
// or dispatch takes it, with the labels and copies behind it. BCPS_NATIVE_BUILD_PICK=0 or 800 in DIR/off: in turn.
constexpr u32 kWhoFirst = ~0u, kClaims = 1u << 14;
std::atomic<u32> g_claim[kClaims]; // number of the draw and builder, 3 bits
// Builders from this number on (BCPS_NATIVE_BUILDERS_BASE, 4) help only while so many operations wait: in scenes that do not need
// them they sleep, for the game has threads of its own.
constexpr u64 kBacklog = 48;
int BuilderBase() {
    static const int n = [] { const char* e = std::getenv("BCPS_NATIVE_BUILDERS_BASE"); return e && *e ? std::max(1, std::atoi(e)) : 4; }();
    return n;
}
bool BuilderTakes(const BOp* op, int id) {
    if (op->who != kWhoFirst) return int(op->who) == id;
    std::atomic<u32>& c = g_claim[op->heavy % kClaims];
    const u32 want = op->heavy << 3;
    u32 v = c.load(std::memory_order_acquire);
    if ((v & ~7u) != want || !(v & 7)) {
        // Only at the draw or dispatch itself: one that let it pass and took a label behind it would keep all others from it. Labels
        // before the first draw are the first builder's, which lets nothing pass.
        if (id && op->type != BOP_DRAW && op->type != BOP_COMPUTE) return false;
        if (id >= BuilderBase() && b.pub.load(std::memory_order_relaxed) - op->seq < kBacklog) return false;
        if (c.compare_exchange_strong(v, want | u32(id + 1))) return true;
    }
    return (v & 7) == u32(id + 1);
}
void BuilderMain(int id) {
    char name[16] = "BCPS:Build"; // the first one, then BCPS:Build2 and so on (bcps_pin.c)
    if (id) std::snprintf(name, sizeof(name), "BCPS:Build%d", id + 1);
    pthread_setname_np(pthread_self(), name);
    if (id) g_st = g_bstate[id];
    if (std::string why; id && !g.inproc) StartServer(g.aco_server, why); // its compile server is ready before it is needed
    bcps_tl_thread(char('0' + id));
    bcps_mt_builder(id, BuilderTurn, BuilderReadsWait);
    std::vector<u32> bregs(kNregs, 0);
    u64 read = 0, tail = 0;
    static const bool runs = [] { const char* e = std::getenv("BCPS_NATIVE_BUILD_RUN"); return e && *e == '1'; }();
    for (;;) {
        if (b.pub.load() == read) {
            const double t0 = BNow();
            while (id >= BuilderBase() && b.pub.load() == read) usleep(80); // nobody wakes them, it would cost the front a call each time
            BCPS_WAIT_WHILE(&b.pub, b.pub.load() == read && BNow() - t0 < 60)
            while (b.pub.load() == read) {
                const u32 w = b.wake_b.load();
                b.sleep_b.fetch_add(1);
                if (b.pub.load() == read) BWait(b.wake_b, w);
                b.sleep_b.fetch_sub(1);
            }
        }
        const double t0 = id && !g_tl_on ? 0 : BNow();
        BOp* op = reinterpret_cast<BOp*>(b.ring + tail % kBRing);
        if (op->type == BOP_WRAP) {
            tail += op->bytes;
            op = reinterpret_cast<BOp*>(b.ring + tail % kBRing);
        }
        const u32 type = op->type;
        if (b.pub.load() > op->seq) {
            const u8* nx = b.ring + (tail + op->bytes) % kBRing;
            const auto* n = reinterpret_cast<const BOp*>(nx);
            if (n->type != BOP_WRAP)
                for (u32 o = 64; o < std::min<u32>(n->bytes, 8192); o += 64) __builtin_prefetch(nx + o, 0, 2);
        }
        read = op->seq;
        const bool mine = BuilderTakes(op, id);
        const u32 bytes = op->bytes;
        const double op0 = mine ? BNow() : 0;
        if (mine) bcps_mt_asc = op->asc;
        if (mine) t_op = read, t_waited = 0, t_new = {}, t_native_us = 0;
        const auto steps0 = mine && g_lap_on ? g.step_us : decltype(g.step_us){};
        if (mine) b.at[id].v = read;
        t_cur = op, t_cur_at = tail;
        if (!mine || type != BOP_LABEL || read > t_labels_to) BuilderRun(op, bregs.data(), mine);
        if (mine) b.at[id].v.store(0, std::memory_order_release);
        if (mine && BNow() - op0 - t_waited > 20000) {
            const u64 h = type == BOP_DRAW ? reinterpret_cast<BOpDraw*>(op)->d.ps.hash
                          : type == BOP_COMPUTE ? reinterpret_cast<BOpCompute*>(op)->c.hash : 0;
            std::fprintf(stderr, "SLOW-BUILD %.3f type=%u hash=%016llx work=%.1f turn=%.1f ms new shaders %u: lock %.1f spirv %.1f aco %.1f (cs: module %.1f flat %.1f aco %.1f build %.1f detail %.1f)\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                         type, (unsigned long long)h, (BNow() - op0 - t_waited) / 1000, t_waited / 1000, t_new.n, t_new.lock / 1000,
                         t_new.spirv / 1000, t_new.aco / 1000, g.cs_module_us / 1000,
                         g.cs_flat_us / 1000, g.cs_aco_us / 1000, g.cs_build_us / 1000, g.cs_detail_us / 1000);
            if (type == BOP_DRAW && g_lap_on) { // BCPS_SHADOW_STEPS=1: where; the rest is the native half (textures, its queue)
                std::string s = "  steps:";
                for (size_t i = 0; i < size_t(LapStep::Count); i++)
                    if (g.step_us[i] - steps0[i] > 1000) s += fmt::format(" {} {:.1f}", kLapNames[i], (g.step_us[i] - steps0[i]) / 1000);
                std::fprintf(stderr, "%s; native %.1f\n", s.c_str(), t_native_us / 1000);
            }
        }
        const bool parked = t_parked;
        t_parked = false;
        if (parked) t_op = 0;
        else if (mine) {
            BuilderTurn(); // refused before it got to the queue
            t_op = 0;
            if (g_turn.load() < read) {
                g_turn = read;
                if (g_tl_on && t_hold) bcps_tl_add("holdx", read, t_hold);
            }
            t_hold = 0;
            for (u32 i = 1; !runs && b.done.load() != read - 1; i++) { // the one before may still be copying
                if (i % 65536) BcpsRest(1);
                else usleep(20);
            }
        }
        tail += bytes;
        b.tails[id].v = tail;
        if (mine && !parked) {
            if (runs) BuilderDone(read);
            else b.done = read;
            if (b.sleep_f.load()) BWake(b.wake_f);
        }
        if (mine) ParkDrain();
        if (!id) b.busy_us.store(b.busy_us.load(std::memory_order_relaxed) + BNow() - t0, std::memory_order_relaxed);
        if (g_tl_on && mine && t0 && type == BOP_DRAW && t_how) bcps_tl_add(t_how, read, BNow());
        if (g_tl_on && mine && t0) bcps_tl_add(type == BOP_DRAW ? "bdraw" : type == BOP_COMPUTE ? "bcs" : "blabel", read, t0);
        if (type == BOP_STOP) return;
    }
}

void* BReserve(u32 type, size_t bytes) {
    if (!b.running) {
        b.ring = static_cast<u8*>(std::aligned_alloc(4096, kBRing));
        if (b.fregs.empty()) b.fregs.assign(kNregs, 0); // the first draw has filled it already
        const char* e = std::getenv("BCPS_NATIVE_BUILDERS");
        b.n = e && *e ? std::clamp(std::atoi(e), 1, 6) : 1;
        g_bstate[0] = &g_main;
        for (int i = 1; i < b.n; i++) g_bstate[i] = BuilderState();
        b.running = true;
        g_turn = b.done.load();
        static const bool early = [] { const char* e = std::getenv("BCPS_NATIVE_EARLY_TURN"); return !e || *e != '0'; }();
        bcps_mt_on_reserved(early ? BuilderPass : nullptr);
        bcps_mt_on_labels(early && b.n > 1 ? BuilderLabels : nullptr);
        static const bool park = [] {
            const char *e = std::getenv("BCPS_NATIVE_PARK"), *r = std::getenv("BCPS_NATIVE_BUILD_RUN");
            return !(e && *e == '0') && r && *r == '1';
        }();
        if (park && early && b.n > 1) bcps_mt_parking(ParkSlot, ParkPut);
        for (int i = 0; i < b.n; i++) b.thread[i] = std::thread(BuilderMain, i);
    }
    bytes = (bytes + 63) & ~size_t(63);
    if (bytes > kBRing / 4) return nullptr;
    const u64 at = b.head % kBRing;
    // Empty: the same cached lines again. Asking where each builder is costs a cache miss each: not for every draw.
    const bool restart = type != BOP_DRAW && at > kBRing / 32 && b.tail() == b.head;
    const u64 pad = restart || at + bytes > kBRing ? kBRing - at : 0;
    if (b.head + pad + bytes - b.read > kBRing) {
        const double t0 = BNow();
        while (b.head + pad + bytes - (b.read = b.tail()) > kBRing)
            if (!bcps_mt_pump()) BcpsRest(2);
        b.st.full_us += BNow() - t0;
    }
    if (pad) {
        BOp* w = reinterpret_cast<BOp*>(b.ring + at);
        w->type = BOP_WRAP, w->bytes = u32(pad), w->seq = 0;
        b.head += pad;
    }
    BOp* op = reinterpret_cast<BOp*>(b.ring + b.head % kBRing);
    op->type = type, op->bytes = u32(bytes), op->seq = b.seq + 1, op->asc = b.asc;
    return op;
}
void BPublish(BOp* op) {
    bcps_mt_front_write(0, 0);
    b.head += op->bytes;
    b.st.bytes += op->bytes;
    b.seq = op->seq;
    // BCPS_NATIVE_BUILD_RUN=1: labels, copies and the like go to the builder of the draw before them. They only wait for
    // their turn, and it is that builder's anyway; by the operation's number every third one held up a builder.
    static const bool runs = [] { const char* e = std::getenv("BCPS_NATIVE_BUILD_RUN"); return e && *e == '1'; }();
    b.heavy += op->type == BOP_DRAW || op->type == BOP_COMPUTE;
    static const bool pick = [] { const char* e = std::getenv("BCPS_NATIVE_BUILD_PICK"); return !(e && *e == '0'); }();
    op->heavy = u32(b.heavy);
    op->who = pick && runs && b.n > 1 && !(bcps_live_bits & 0x800) ? kWhoFirst : u32((runs ? b.heavy : op->seq) % u64(b.n));
    b.pub = op->seq;
    if (g_tl_on) bcps_tl_add(op->type == BOP_DRAW ? "q.draw" : op->type == BOP_COMPUTE ? "q.cs" : "q.label", op->seq, BNow());
    if (b.sleep_b.load()) BWake(b.wake_b);
}

// Everything queued so far has been built (it may still be queued for the native thread).
void BuilderDrain(int why) {
    if (!b.running) return;
    const u64 seq = b.pub.load();
    if (b.done.load() >= seq) return;
    const double t0 = BNow();
    BCPS_WAIT_WHILE(&b.done, b.done.load() < seq && BNow() - t0 < 240)
    while (b.done.load() < seq) {
        if (bcps_mt_pump()) continue;
        const u32 w = b.wake_f.load();
        b.sleep_f = 1;
        if (b.done.load() < seq) BWait(b.wake_f, w);
        b.sleep_f = 0;
    }
    b.st.drains[why]++;
    b.st.wait_us[why] += BNow() - t0;
    static const char* const nm[] = {"w.frame", "w.copy", "w.cs", "w.label", "w.write", "w.fill", "w.other"};
    if (g_tl_on) bcps_tl_add(nm[why], seq, t0);
}

// Guest ranges that queued GPU work writes (counters, dispatch and draw arguments, particles). Such work is finished
// once the next label after it has been written, or after BPendSync.
struct BPend { u64 lo, hi, lab; };
std::vector<BPend> g_bpend, g_brows; // g_brows: row copies, by the CPU or the GPU
void BPendAdd(std::vector<BPend>& v, u64 lo, u64 bytes) {
    const u64 written = b.lab_written.load();
    std::erase_if(v, [&](const BPend& p) { return written > p.lab || (p.lo == lo && p.hi == lo + bytes); });
    if (lo && bytes) v.push_back({lo, lo + bytes, b.lab_n});
}
void BPendAdd(u64 lo, u64 bytes) { BPendAdd(g_bpend, lo, bytes); }
bool BPendHit(const std::vector<BPend>& v, u64 lo, u64 bytes) {
    if (v.empty()) return false;
    const u64 written = b.lab_written.load();
    for (const auto& p : v)
        if (written <= p.lab && lo < p.hi && p.lo < lo + bytes) return true;
    return false;
}
bool BPendHit(u64 lo, u64 bytes) { return BPendHit(g_bpend, lo, bytes) || BPendHit(g_brows, lo, bytes); }
// Builders read guest memory ahead of their turn. A row copy that is queued but not done may still change it: the last
// ones, written by the front before they are published.
struct BRow { std::atomic<u64> seq; u64 lo, hi; };
constexpr u64 kBRows = 4096; // it was 64, and a frame in Yharnam has more on their way: every read then waited for the turn
BRow g_brow[kBRows];
// By block of 4 KB: the newest such copy into it. Most reads need nothing but a look here.
std::atomic<u64> g_brow_blk[1u << 14], g_brow_wide{0}; // copies over more than 256 KB: g_brow_wide
u32 BRowBlk(u64 a) { return u32((a >> 12) ^ (a >> 26)) & ((1u << 14) - 1); }
std::atomic<u64> g_brow_n{0}, g_brow_waits{0};
void BuilderReads(u64 addr, u64 bytes) {
    if (!t_op) return;
    const u64 done = b.done.load();
    if (bytes <= 65536) {
        bool any = g_brow_wide.load(std::memory_order_acquire) > done;
        for (u64 a = addr >> 12, e = (addr + (bytes ? bytes - 1 : 0)) >> 12; !any && a <= e; a++)
            any = g_brow_blk[BRowBlk(a << 12)].load(std::memory_order_acquire) > done;
        if (!any) return;
    }
    const u64 n = g_brow_n.load();
    for (u64 k = 0; k < kBRows && k < n; k++) {
        const BRow& r = g_brow[(n - 1 - k) % kBRows];
        const u64 s = r.seq.load();
        if (s <= done) return; // older ones are done too
        if (s < t_op && addr < r.hi && r.lo < addr + bytes) {
            g_brow_waits.fetch_add(1, std::memory_order_relaxed);
            return BuilderTurn();
        }
    }
    if (n > kBRows && g_brow[n % kBRows].seq.load() > done) BuilderTurn(); // more than the list holds
}
// The constant engine writes descriptor tables into guest memory while the front parses, often over a table that queued
// draws have not read yet. The front keeps the bytes it writes over; a builder that reads the range puts back what its
// draw should see: the oldest version saved after it.
struct BUndo { u64 seq, lo, off; u32 n; };
constexpr u32 kUndoN = 1u << 15, kUndoBlk = 1u << 14;
constexpr u64 kUndoData = 16u << 20;
struct BUndoLog {
    std::vector<BUndo> e;
    std::vector<u8> data;
    std::vector<std::atomic<u64>> last; // by block of 256 bytes: the last operation that must see older bytes
    std::atomic<u64> head{0};
    u64 tail = 0, off = 0;
    std::atomic<u64> hits{0};
    u64 saved = 0, bytes = 0, waits = 0;
    BUndoLog() : e(kUndoN), data(kUndoData), last(kUndoBlk) {}
};
BUndoLog& Undo() { static BUndoLog u; return u; }
std::atomic<bool> g_undo_on{false};
u32 UndoBlk(u64 a) { return u32((a >> 8) ^ (a >> 22)) & (kUndoBlk - 1); }
// BCPS_NATIVE_TABCHECK=1: 64 bytes behind every user data pointer of a frame, as they are when it has been parsed, against
// the same bytes when the GPU has finished it. What the front itself writes meanwhile does not count.
bool TabCheckOn() {
    static const bool on = [] { const char* e = std::getenv("BCPS_NATIVE_TABCHECK"); return e && *e == '1'; }();
    return on;
}
struct TabFrameData { std::unordered_map<u64, std::array<u32, 16>> t; std::vector<std::pair<u64, u64>> over; u64 no = 0; };
std::mutex g_tab_mu;
std::vector<u64> g_tab_now;
std::vector<TabFrameData> g_tab_run; // parsed, the GPU at work
u64 g_tab_no = 0;
void TabNote(const u32* ud) {
    for (int i = 0; ud && i + 1 < 16; i++) {
        const u64 a = u64(ud[i + 1]) << 32 | ud[i];
        if ((a >> 32) >= 1 && (a >> 32) < 0x10 && !(a & 3)) g_tab_now.push_back(a);
    }
}
void TabOver(u64 lo, u64 bytes) {
    if (!TabCheckOn()) return;
    std::lock_guard lk(g_tab_mu);
    for (auto& f : g_tab_run) f.over.push_back({lo, lo + bytes});
}
void TabDone(u64 no) { // the GPU has finished the frame
    std::lock_guard lk(g_tab_mu);
    for (size_t i = 0; i < g_tab_run.size(); i++) {
        auto& f = g_tab_run[i];
        if (f.no != no) continue;
        u32 bad = 0;
        u64 first = 0;
        for (auto& [a, v] : f.t) {
            if (!g.readable(g.user, a, 64) || !std::memcmp(v.data(), reinterpret_cast<const void*>(a), 64)) continue;
            bool own = false;
            for (auto& o : f.over) own |= o.first < a + 64 && a < o.second;
            if (!own && !bad++) first = a;
        }
        static u64 frames = 0, wrong = 0;
        frames++, wrong += bad != 0;
        if (bad || frames % 512 == 0)
            std::fprintf(stderr, "NATIVE-TABCHECK frame %llu: %u of %zu tables changed early (%#llx); %llu of %llu frames\n",
                         (unsigned long long)no, bad, f.t.size(), (unsigned long long)first, (unsigned long long)wrong, (unsigned long long)frames);
        g_tab_run.erase(g_tab_run.begin() + long(i));
        return;
    }
}
void TabFrame();
void BuilderDisplay(u64 va, u64 uid, u32 token);
void BuilderOver(u64 dst, u32 bytes) { // front, before the write
    TabOver(dst, bytes);
    bcps_mt_front_write(dst, bytes);
    if (!b.running || !dst || !bytes || bytes > 65536) return;
    const u64 done = b.done.load(), seq = b.seq;
    if (done >= seq) return; // nobody behind
    BUndoLog& u = Undo();
    g_undo_on = true;
    if (u.off % kUndoData + bytes > kUndoData) u.off += kUndoData - u.off % kUndoData;
    for (;;) {
        const u64 d = b.done.load();
        const u64 head = u.head.load();
        while (u.tail < head && u.e[u.tail % kUndoN].seq <= d) u.tail++;
        if (u.tail == head) break;
        if (head - u.tail < kUndoN - 1 && u.off + bytes - u.e[u.tail % kUndoN].off <= kUndoData) break;
        u.waits++;
        BuilderDrain(BW_OTHER);
    }
    std::memcpy(&u.data[u.off % kUndoData], reinterpret_cast<const void*>(dst), bytes);
    const u64 h = u.head.load();
    u.e[h % kUndoN] = {seq, dst, u.off, bytes};
    u.off += bytes, u.saved++, u.bytes += bytes;
    u.head.store(h + 1);
    for (u64 a = dst >> 8; a <= (dst + bytes - 1) >> 8; a++) u.last[UndoBlk(a << 8)].store(seq);
}
void BuilderUndo(u64 addr, u64 bytes, void* out) { // builder, after the read
    if (!t_op || !g_undo_on.load(std::memory_order_relaxed)) return;
    BUndoLog& u = Undo();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    bool hit = false;
    for (u64 a = addr >> 8; !hit && a <= (addr + bytes - 1) >> 8; a++) hit = u.last[UndoBlk(a << 8)].load() >= t_op;
    if (!hit) return;
    // Entries younger than this operation stay in the log until it is done.
    bool did = false;
    for (u64 k = u.head.load(); k > 0; k--) {
        const BUndo& e = u.e[(k - 1) % kUndoN];
        if (e.seq < t_op) break;
        const u64 lo = std::max(e.lo, addr), hi = std::min(e.lo + e.n, addr + bytes);
        if (lo >= hi) continue;
        std::memcpy(static_cast<u8*>(out) + (lo - addr), &u.data[e.off % kUndoData + (lo - e.lo)], hi - lo);
        did = true;
    }
    if (did) u.hits.fetch_add(1, std::memory_order_relaxed);
}
// The command stream's own writes (WRITE_DATA) while operations before them still wait to be built. The front used to let the
// builders finish first, up to 6 ms in Until Dawn. Now it keeps the old bytes (BuilderOver), lets every builder end the one operation
// it is on, and writes, unless something built reads the place. Later builders find the write here: what they read themselves
// BuilderUndo puts right, and what the GPU would read in place becomes a copy with the old bytes (SnapFor).
struct BWrite { std::atomic<u64> seq{0}, lo{0}, hi{0}; };
constexpr u64 kBWrites = 64;
BWrite g_bwr[kBWrites];
std::atomic<u64> g_bwr_n{0}, g_bwr_seq{0};
u64 g_bwr_fast, g_bwr_slow, g_bwr_us;
// Why a write had to wait for the builders after all, for the log.
const char* g_bwr_why = "?";
struct BWaited { u64 dst; u32 bytes, n; const char* why; double us; };
std::array<BWaited, 8> g_bwaited{};
void BWaitedNote(u64 dst, u32 bytes, double us) {
    BWaited* at = &g_bwaited[0];
    for (auto& w : g_bwaited) {
        if (w.n && w.dst == dst && w.why == g_bwr_why) { at = &w; break; }
        if (w.us < at->us) at = &w;
    }
    if (at->dst != dst || at->why != g_bwr_why) *at = {dst, bytes, 0, g_bwr_why, 0};
    at->n++, at->us += us;
}
u64 BuilderOld(u64 addr, u64 bytes) { // builder: the first such write after its operation into this range
    if (!t_op || g_bwr_seq.load() < t_op) return 0;
    if (!bytes) return 1;
    u64 old = 0;
    const u64 n = g_bwr_n.load();
    for (u64 i = n; i > 0 && n - i < kBWrites; i--) {
        const BWrite& w = g_bwr[(i - 1) % kBWrites];
        if (w.seq.load() < t_op) break;
        if (w.lo.load() < addr + bytes && addr < w.hi.load()) old = i;
    }
    return old;
}
std::vector<BPend> g_bsrc; // what queued copies read
bool BuilderWriteNow(u64 dst, const void* data, u32 bytes) {
    static const bool on = [] {
        const char* e = std::getenv("BCPS_NATIVE_WRITE_NOW");
        const bool  y = !(e && *e == '0');
        if (y) bcps_mt_over_calls(BuilderOld, BuilderUndo);
        return y;
    }();
    const u64 n = g_bwr_n.load();
    BWrite& w = g_bwr[n % kBWrites];
    g_bwr_why = !on ? "off" : BPendHit(g_bsrc, dst, bytes) ? "a queued copy reads it" : w.seq.load() > b.done.load() ? "too many writes" : nullptr;
    if (g_bwr_why) return g_bwr_slow++, false;
    const double t0 = BNow();
    BuilderOver(dst, bytes);
    w.lo = dst, w.hi = dst + bytes, w.seq = b.seq;
    g_bwr_n = n + 1, g_bwr_seq = b.seq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int i = 0; i < b.n; i++)
        for (const u64 s = b.at[i].v.load(); s && b.at[i].v.load() == s;)
            if (!bcps_mt_pump()) BcpsRest(1);
    for (const Parked& p : g_parks) // done but for the queue: what they read is not noted yet
        for (const u64 s = p.op.load(); s && p.op.load() == s;)
            if (!bcps_mt_pump()) BcpsRest(1);
    g_bwr_us += u64(BNow() - t0);
    if (bcps_mt_read_in_place(dst, bytes)) return g_bwr_why = "read in place", g_bwr_slow++, false;
    BcpsGuestStore(reinterpret_cast<void*>(dst), data, bytes);
    return g_bwr_fast++, true;
}
void BPendSyncAt(int line, u64 at, u32 bytes) { // the native thread is idle and the GPU too
    const double t0 = BNow();
    BuilderDrain(BW_COPY);
    std::lock_guard lk(g.lock);
    bcps_mt_finish();
    if (g_tl_on) std::fprintf(stderr, "TL-SYNC line %d %#llx+%u %.2f ms\n", line, (unsigned long long)at, bytes, (BNow() - t0) / 1e3);
    g_bpend.clear(), g_brows.clear(), g_bsrc.clear();
}
#define BPendSync(at, bytes) BPendSyncAt(__LINE__, (at), (bytes))
void BPublish(BOp* op);
bool BRowsQueueOn() {
    static const bool on = [] { const char* e = std::getenv("BCPS_NATIVE_ROWS_QUEUE"); return e && *e == '1'; }();
    return on && BuilderOn() && b.running && !g_ftrace;
}
void BRowNote(u64 lo, u64 hi, u64 seq) { // before the operation is published
    BRow& r = g_brow[g_brow_n.load() % kBRows];
    r.lo = lo, r.hi = hi, r.seq = seq;
    if (hi - lo > (256u << 10)) g_brow_wide = seq;
    else
        for (u64 a = lo >> 12; a <= (hi - 1) >> 12; a++) g_brow_blk[BRowBlk(a << 12)] = seq;
    g_brow_n.fetch_add(1);
}
bool BuilderFill(u64 dst, u32 bytes, u32 value, bool pending) {
    if (!BRowsQueueOn() || !dst || !bytes || (bytes & 3)) return false;
    BPendAdd(g_brows, dst, bytes);
    auto* o = static_cast<BOpFill*>(BReserve(BOP_FILL, sizeof(BOpFill)));
    o->dst = dst, o->bytes = bytes, o->value = value, o->src = 0, o->pending = pending;
    BRowNote(dst, dst + bytes, o->op.seq);
    BPublish(&o->op);
    return true;
}
bool BuilderCopy(u64 dst, u64 src, u32 bytes, bool pending) {
    if (!BRowsQueueOn() || !dst || !src || !bytes || bytes > (64u << 20) || ((dst | src | bytes) & 3)) return false;
    BPendAdd(g_brows, dst, bytes), BPendAdd(g_bsrc, src, bytes);
    auto* o = static_cast<BOpFill*>(BReserve(BOP_COPY, sizeof(BOpFill)));
    o->dst = dst, o->src = src, o->bytes = bytes, o->value = 0, o->pending = pending;
    BRowNote(dst, dst + bytes, o->op.seq);
    BPublish(&o->op);
    return true;
}
// Writes of up to 8 bytes into the game's memory (a counter of frames begun, an argument) go into the queue: the game may take one
// for "all before this has been read", so it comes after what is built before it, and the front does not wait for that (2 to 7 ms
// a frame in God of War). What the front itself reads asks bcps_shadow_gpu_pending; a wait of the command stream looks here.
struct BSmall { u64 dst = 0, value = 0; u32 bytes = 0; };
std::array<BSmall, 256> g_bsmall{};
u64 g_bsmall_n = 0;
const BSmall* BSmallFind(u64 addr) { // front: the newest queued one
    if (!g_bsmall_n || !BPendHit(g_brows, addr, 4)) return nullptr;
    for (u64 n = g_bsmall_n; n > 0 && g_bsmall_n - n < g_bsmall.size(); n--) {
        const BSmall& w = g_bsmall[(n - 1) % g_bsmall.size()];
        if (addr >= w.dst && addr + 4 <= w.dst + w.bytes) return &w;
    }
    return nullptr;
}
int BuilderLabel(int kind, u64 addr, u64 data, u32 bytes, void (*write)(uint64_t, uint64_t, uint32_t));
// Places the command stream writes and then waits at for a value that comes from elsewhere. Such a write goes behind the labels
// like one: the wait asks for it again and again while the other queues go on, where a plain one could only be waited for with
// all of the GPU's work (15 ms at a time on a compute queue of The Order 1886).
std::array<u64, 64> g_bwaitat{};
bool BWaitedOn(u64 addr) { return g_bwaitat[(addr >> 2) * 0x9E3779B97F4A7C15ull >> 58] == addr; }
int BuilderWrite(u64 dst, const void* data, u32 bytes) {
    TabOver(dst, bytes);
    // Up to 8 bytes outside the game's memory: shadPS4's own flip label, checked in the next packet.
    static const bool small_on = [] { const char* e = std::getenv("BCPS_NATIVE_WRITE_SMALL"); return !(e && *e == '0'); }();
    const bool small = bytes <= 8;
    g_bwr_why = "label or size";
    if (!BRowsQueueOn() || !dst || !data || (small && (!small_on || dst >= 0x10000000000ull)) || ((dst | bytes) & 3) || bytes > 4096) return 0;
    // A label on its way to the same place, or work of the GPU: wait as before.
    const u64 written = b.lab_written.load();
    g_bwr_why = "a label on its way";
    if (b.lab_n - written > b.lab_last.size()) return 0;
    bool again = false;
    for (u64 k = written + 1; k <= b.lab_n; k++) {
        const u64 a = b.lab_last[k % b.lab_last.size()];
        if (a == dst && small) again = true;
        else if (a < dst + bytes && dst < a + 8) return 0;
    }
    // The command stream has waited for the label and clears it for its next use (Horizon, five times a frame: each of them waited for
    // the whole GPU). It goes behind the label like one: both arrive in order, and a later wait finds the newest.
    if (again) {
        static const bool on = [] { const char* e = std::getenv("BCPS_NATIVE_LABEL_CLEAR"); return !(e && *e == '0'); }();
        u64 v = 0;
        std::memcpy(&v, data, bytes);
        return on && b.write && bcps_label_queues(dst, bytes) ? BuilderLabel(3, dst, v, bytes, b.write) : 0;
    }
    if (small && BWaitedOn(dst) && b.write && bcps_label_queues(dst, bytes)) { // see BuilderLabelWait
        u64 v = 0;
        std::memcpy(&v, data, bytes);
        return BuilderLabel(3, dst, v, bytes, b.write);
    }
    const bool pending = BPendHit(g_bpend, dst, bytes); // arguments and counters a dispatch of the frame before still fills
    if (pending && !bcps_mt_gpu_dma_on()) return g_bwr_why = "the GPU writes it", 0;
    // Nothing queued changes these bytes. The same ones again (the game clears one block of 192 bytes 44 times a frame):
    // nothing to do. New ones are written here, after the wait: shadPS4 reads tables from this memory for the next draw.
    if (!small && !pending && !BPendHit(g_brows, dst, bytes)) {
        static const bool wait = [] { const char* e = std::getenv("BCPS_NATIVE_WDRAIN"); return e && *e == '1'; }();
        if (wait) BuilderDrain(BW_WRITE);
        return !std::memcmp(reinterpret_cast<const void*>(dst), data, bytes) || BuilderWriteNow(dst, data, bytes);
    }
    if (small) {
        BSmall& w = g_bsmall[g_bsmall_n++ % g_bsmall.size()];
        w = {dst, 0, bytes};
        std::memcpy(&w.value, data, bytes);
    }
    BPendAdd(g_brows, dst, bytes);
    auto* o = static_cast<BOpWrite*>(BReserve(BOP_WRITE, sizeof(BOpWrite) + bytes));
    o->dst = dst, o->bytes = bytes, o->pending = pending, o->ctl[0] = o->ctl[1] = o->ctl[2] = 0;
    std::memcpy(o + 1, data, bytes);
    BRowNote(dst, dst + bytes, o->op.seq);
    BPublish(&o->op);
    return 1;
}
// The answer of an occlusion query: the GPU counts (bcps_native_query), VALUE is what shadPS4 would make up. The game clears the counters in the same command stream; when that
// clear is still queued, an answer written at once would be wiped by it, the game would ask for it for ever and its list of
// open queries would grow (GXRenderThread +0.12 ms per minute).
std::atomic<u64> g_bquery[2]; // all, queued
bool BuilderQuery(u64 dst, u64 value, u32 n) {
    g_bquery[0].fetch_add(1, std::memory_order_relaxed);
    if (!BRowsQueueOn() || !dst || (dst & 7) || !n || n > 16) return false;
    g_bquery[1].fetch_add(1, std::memory_order_relaxed);
    BPendAdd(g_brows, dst, n * 16);
    auto* o = static_cast<BOpQuery*>(BReserve(BOP_QUERY, sizeof(BOpQuery)));
    o->dst = dst, o->value = value, o->n = n;
    BRowNote(dst, dst + n * 16, o->op.seq);
    BPublish(&o->op);
    return true;
}
bool BuilderRows(u64 dst, u64 src, u64 ctl, u32 n, u32 stride, bool pending) {
    if (!BRowsQueueOn() || !dst || !src || !ctl || !n || n > 8192 || !stride) return false;
    const auto* c = reinterpret_cast<const u32*>(ctl);
    u64 lo = 0, hi = 0, all_lo = ~0ull, all_hi = 0;
    int pieces = 0;
    for (u32 i = 0; i < n; i++) {
        const u64 a = dst + u64(c[i * 3]) * stride, e = a + (u64(c[i * 3 + 2]) + 1) * stride;
        all_lo = std::min(all_lo, a), all_hi = std::max(all_hi, e);
        if (hi && pieces < 15 && (a > hi + 65536 || e + 65536 < lo)) {
            BPendAdd(g_brows, lo, hi - lo);
            pieces++, lo = hi = 0;
        }
        if (!hi) lo = a, hi = e;
        lo = std::min(lo, a), hi = std::max(hi, e);
    }
    BPendAdd(g_brows, lo, hi - lo);
    u64 s_lo = ~0ull, s_hi = 0;
    for (u32 i = 0; i < n; i++) {
        const u64 a = src + u64(c[i * 3 + 1]) * stride;
        s_lo = std::min(s_lo, a), s_hi = std::max(s_hi, a + (u64(c[i * 3 + 2]) + 1) * stride);
    }
    BPendAdd(g_bsrc, s_lo, s_hi - s_lo), BPendAdd(g_bsrc, ctl, u64(n) * 12);
    auto* o = static_cast<BOpRows*>(BReserve(BOP_ROWS, sizeof(BOpRows)));
    o->dst = dst, o->src = src, o->ctl = ctl, o->n = n, o->stride = stride, o->pending = pending;
    BRowNote(all_lo, all_hi, o->op.seq);
    BPublish(&o->op);
    return true;
}
bool GpuPart() { // dispatches may run in the draw batch and write guest memory in place
    // Every one of them: PartTry looks at what the shader reads and writes and leaves the others to the classic path.
    // BCPS_NATIVE_CS_QUEUE=0: none.
    static const bool all = [] { const char* e = std::getenv("BCPS_NATIVE_CS_QUEUE"); return !(e && *e == '0'); }();
    return all && bcps_native_gpu_part_on();
}
bool BuilderGds(int kind, u64 dst, u64 src, u32 bytes, u32 value) {
    if (!BuilderOn() || !b.running || g_ftrace || !bcps_native_gpu_part_on() || !bytes || (bytes & 3) || bytes > (kind == 3 ? 64u : 65536u)) return false;
    auto* o = static_cast<BOpGds*>(BReserve(BOP_GDS, sizeof(BOpGds)));
    o->kind = kind, o->dst = dst, o->src = src, o->bytes = bytes, o->value = value;
    if (kind >= 2) BPendAdd(dst, bytes);
    BPublish(&o->op);
    return true;
}

void BuilderFrameQueue(double wall_ms) {
    auto* o = static_cast<BOpFrame*>(BReserve(BOP_FRAME, sizeof(BOpFrame)));
    o->wall_ms = wall_ms;
    BPublish(&o->op);
}
void BuilderDisplay(u64 va, u64 uid, u32 token) {
    auto* o = static_cast<BOpDisplay*>(BReserve(BOP_DISPLAY, sizeof(BOpDisplay)));
    o->va = va, o->uid = uid, o->token = token;
    BPublish(&o->op);
}

bool BuilderDraw(const BcpsDraw* d) {
    if (d->nregs > kNregs || d->nregs < 0xC280 || !d->regs) return false;
    u16 idx[kMaxBlk];
    u32 nblk = 0;
    if (b.fregs.empty()) b.fregs.assign(kNregs, 0);
    u32* const fregs = b.fregs.data();
    u64 dirty[2] = {(1ull << 28) - 1, ~0ull};
    if (d->regs_dirty) {
        // The draw packets set these themselves: VGT_DMA_*, the draw initiator, the instances and the counts.
        static constexpr u64 kPacket = 1ull << 0x1F | 1ull << 0x29 | 1ull << 0x2A;
        dirty[0] &= d->regs_dirty[0] | 0xFull << 24, dirty[1] = d->regs_dirty[1] | kPacket;
        d->regs_dirty[0] = d->regs_dirty[1] = 0;
    }
    const auto look = [&](u32 w) {
        const u32* const now = d->regs + w;
        u64 x[8], y[8], differs = 0;
        std::memcpy(x, now, sizeof(x)), std::memcpy(y, fregs + w, sizeof(y));
        for (int i = 0; i < 8; i++) differs |= x[i] ^ y[i];
        if (!differs) return false;
        for (u32 k = 0; k < kBlk; k++)
            if (now[k] != fregs[w + k] && StateWord(w + k)) b.fstate ^= StateMix(w + k, fregs[w + k]) ^ StateMix(w + k, now[k]);
        std::memcpy(fregs + w, x, sizeof(x));
        idx[nblk++] = u16(w / kBlk);
        return true;
    };
    for (u64 m = dirty[0]; m; m &= m - 1) {
        const u32 i = u32(__builtin_ctzll(m));
        look(i < 24 ? 0x2C00 + i * kBlk : 0xC240 + (i - 24) * kBlk);
    }
    for (u64 m = dirty[1]; m; m &= m - 1) look(0xA000 + u32(__builtin_ctzll(m)) * kBlk);
    // BCPS_NATIVE_REG_CHECK=1: look at all of them and tell of those that changed and nobody had noted.
    static const bool check = [] { const char* e = std::getenv("BCPS_NATIVE_REG_CHECK"); return e && *e == '1'; }();
    if (check)
        for (const auto& rg : kRegRanges)
            for (u32 w = rg.first; w < rg.last; w += kBlk) {
                u32 was[kBlk];
                std::memcpy(was, fregs + w, sizeof(was));
                static int told = 0;
                if (look(w) && told++ < 50)
                    for (u32 k = 0; k < kBlk; k++)
                        if (was[k] != fregs[w + k]) std::fprintf(stderr, "NATIVE-REGS %#x changed, not noted: %#x -> %#x\n", w + k, was[k], fregs[w + k]);
            }
    size_t bytes = BPad(sizeof(BOpDraw)) + BPad(nblk * 2) + nblk * kBlk * 4;
    BcpsStage* st[7];
    BStages(const_cast<BcpsDraw&>(*d), st);
    for (BcpsStage* s : st)
        if (s->code) bytes += 64 + BPad(size_t(s->nflat) * 4);
    auto* o = static_cast<BOpDraw*>(BReserve(BOP_DRAW, bytes));
    if (!o) return false;
    o->d = *d;
    BcpsDraw& c = o->d;
    BStages(c, st);
    u8* p = reinterpret_cast<u8*>(o) + BPad(sizeof(BOpDraw));
    std::memcpy(p, idx, nblk * 2);
    p += BPad(nblk * 2);
    for (u32 i = 0; i < nblk; i++, p += kBlk * 4) std::memcpy(p, fregs + u32(idx[i]) * kBlk, kBlk * 4);
    for (BcpsStage* s : st) {
        if (!s->code) continue;
        if (TabCheckOn()) TabNote(s->user_data);
        if (s->user_data) std::memcpy(p, s->user_data, 64), s->user_data = reinterpret_cast<const u32*>(p);
        p += 64;
        if (s->flat && s->nflat) {
            std::memcpy(p, s->flat, size_t(s->nflat) * 4);
            s->flat = reinterpret_cast<const u32*>(p);
            p += BPad(size_t(s->nflat) * 4);
        } else s->flat = nullptr, s->nflat = 0;
    }
    c.target_seed = BuilderSeed;
    c.regs_dirty = nullptr;
    o->nblk = nblk;
    o->state = b.fstate;
    AheadDraw(o->op.seq, c, reinterpret_cast<const u8*>(o), bytes, fregs);
    BPublish(&o->op);
    // The next draw's place was last in the builders' caches: ask for it now, to have it by then.
    if (const u64 at = b.head % kBRing; at < kBRing - 4096)
        for (u64 i = 0; i < 1664; i += 64) __builtin_prefetch(b.ring + at + i, 1, 3);
    b.st.draws++;
    b.st.blocks += nblk;
    return true;
}

bool BuilderCompute(const BcpsCompute* c) {
    if (b.relearn.exchange(false)) b.cs_async.clear();
    const auto it = b.cs_async.find(c->hash);
    // With the dispatches in the draws' batches none is done at once (bcps_mt_compute), so a new one needs no wait either.
    const bool async = (it != b.cs_async.end() ? it->second : GpuPart()) && c->flat && c->nflat;
    const size_t bytes = BPad(sizeof(BOpCompute)) + 64 + BPad(size_t(c->nflat) * 4);
    auto* o = static_cast<BOpCompute*>(BReserve(BOP_COMPUTE, bytes));
    if (!o) return false;
    u8* p = reinterpret_cast<u8*>(o) + BPad(sizeof(BOpCompute));
    o->c = *c;
    o->async = async;
    if (c->user_data) std::memcpy(p, c->user_data, 64), o->c.user_data = reinterpret_cast<const u32*>(p);
    p += 64;
    if (c->flat && c->nflat) std::memcpy(p, c->flat, size_t(c->nflat) * 4), o->c.flat = reinterpret_cast<const u32*>(p);
    if (GpuPart())
        for (u32 i = 0; i < c->nwritten; i++) BPendAdd(c->written[i][0], c->written[i][1]);
    AheadCompute(o->op.seq, o->c, reinterpret_cast<const u8*>(o), bytes);
    BPublish(&o->op);
    b.st.computes++;
    if (!async) { // the front may read what it writes, or nobody knows yet
        BuilderDrain(BW_CS);
        b.cs_async[c->hash] = !b.last_inline.load();
    }
    return true;
}

u32 BLabIndex(u64 a) { return u32((a >> 2) * 0x9E3779B97F4A7C15ull >> 52); }
Builder::Lab* BLabPending(u64 a) {
    const u64 done = b.lab_written.load();
    for (u32 k = 0, h = BLabIndex(a); k < 32; k++) {
        auto& l = b.lab[(h + k) % b.lab.size()];
        if (l.addr == a && l.n > done && g_lab_ahead[l.n % 4096].load() != l.n) return &l;
    }
    return nullptr;
}
// The native thread flushes when it has nothing left, so every queued label comes without further help.
void BLabWait(u64 n) {
    if (b.lab_written.load() >= n) return;
    BuilderDrain(BW_LABEL);
    const double t0 = BNow();
    while (b.lab_written.load() < n) {
        if (BNow() - t0 < 200) BcpsRest(1);
        else if (!bcps_mt_pump()) usleep(20);
    }
    b.st.wait_us[BW_LABEL] += BNow() - t0;
    if (g_tl_on) bcps_tl_add("w.labgpu", n, t0);
}
int BuilderLabel(int kind, u64 addr, u64 data, u32 bytes, void (*write)(uint64_t, uint64_t, uint32_t)) {
    if (!b.running) return 0;
    if (!write || !bcps_label_queues(addr, bytes)) { // the caller writes it, after everything before it
        BuilderDrain(BW_LABEL);
        AheadSettle(b.seq);
        std::lock_guard lk(g.lock);
        return bcps_mt_label(kind, addr, data, bytes, nullptr);
    }
    b.write = write;
    if (!(bytes & BCPS_LABEL_SIZE)) { // an interrupt alone
        b.lab_last[++b.lab_n % b.lab_last.size()] = 0;
        auto* o = static_cast<BOpLabel*>(BReserve(BOP_LABEL, sizeof(BOpLabel)));
        o->kind = kind, o->bytes = bytes, o->addr = 0, o->data = data, o->no = b.lab_n;
        BPublish(&o->op);
        b.st.labels++;
        return 1;
    }
    Builder::Lab* l = BLabPending(addr);
    for (int pass = 0; !l; pass++) {
        const u64 done = b.lab_written.load();
        for (u32 k = 0, h = BLabIndex(addr); k < 32 && !l; k++)
            if (auto& x = b.lab[(h + k) % b.lab.size()]; x.n <= done) l = &x;
        if (!l) BLabWait(b.lab_n);
    }
    *l = {addr, data, ++b.lab_n, bytes, b.asc};
    b.lab_last[b.lab_n % b.lab_last.size()] = addr;
    auto* o = static_cast<BOpLabel*>(BReserve(BOP_LABEL, sizeof(BOpLabel)));
    o->kind = kind, o->bytes = bytes, o->addr = addr, o->data = data, o->no = b.lab_n;
    BPublish(&o->op);
    b.st.labels++;
    return 1;
}
void TabFrame() {
    TabFrameData f;
    f.no = ++g_tab_no;
    std::sort(g_tab_now.begin(), g_tab_now.end());
    g_tab_now.erase(std::unique(g_tab_now.begin(), g_tab_now.end()), g_tab_now.end());
    for (u64 a : g_tab_now)
        if (g.readable(g.user, a, 64)) std::memcpy(f.t[a].data(), reinterpret_cast<const void*>(a), 64);
    g_tab_now.clear();
    {
        std::lock_guard lk(g_tab_mu);
        g_tab_run.push_back(std::move(f));
    }
    BuilderDisplay(0, 0, 0x40000000u | u32(g_tab_no));
}
// The wait passes though the label is still to come, from another kind of queue: on the GPU the two rings have to wait then.
void BuilderJoin() {
    __atomic_fetch_add(&bcps_mt_joins, 1, __ATOMIC_RELAXED);
    if (__atomic_load_n(&bcps_mt_lane_soon, __ATOMIC_ACQUIRE)) BPublish(static_cast<BOp*>(BReserve(BOP_JOIN, sizeof(BOp))));
}
// 1: a queued label satisfies the wait; 2: the newest queued one does not; 0: nothing is queued, memory decides
int BuilderLabelWait(u64 addr, u32 ref, u32 mask, u32 func) {
    const auto passes = [&](u32 v) {
        return func == 0 || (func == 1 && v < ref) || (func == 2 && v <= ref) || (func == 3 && v == ref) || (func == 4 && v != ref) ||
               (func == 5 && v >= ref) || (func == 6 && v > ref);
    };
    const Builder::Lab* l = BLabPending(addr);
    if (!l) {
        if (const BSmall* w = BSmallFind(addr)) {
            if (passes(u32(w->value >> (addr - w->dst) * 8) & mask)) return BuilderJoin(), 1;
            // Someone else has to write it: mostly another queue of the game that has not been read yet, so those get their turn
            // first (The Order 1886 at every frame end: the wait for the whole GPU here cost it 4 to 7 ms). If nothing came of
            // that, the CPU has to: memory decides then, once this write is there.
            struct Ask { u64 addr; const BSmall* w; double t; };
            static std::array<Ask, 16> asks{};
            Ask& k = asks[(addr >> 2) % asks.size()];
            if (k.addr != addr || k.w != w) return k = {addr, w, BNow()}, 2;
            if (BNow() - k.t < 500) return 2;
            k = {};
            g_bwaitat[(addr >> 2) * 0x9E3779B97F4A7C15ull >> 58] = addr;
            BPendSync(addr, 4);
        }
        return 0;
    }
    if (!(l->bytes & BCPS_LABEL_CLOCK) && passes(u32(l->data) & mask)) {
        if (l->asc != b.asc) BuilderJoin();
        return 1;
    }
    // What is queued does not satisfy it: another queue of the game has still to be read for that, or a CPU thread to
    // write it. The caller gives the other queues their turn and asks again; memory is looked at once nothing is queued.
    if (!(l->bytes & BCPS_LABEL_CLOCK)) return 2;
    BLabWait(l->n);
    return 0; // the ordinary test then sees the label
}

// What a refused draw was given, against what its tables hold now, and the queued writes around it.
void BuilderErrorDump(BOpDraw* o) {
    static std::atomic<int> left{4};
    if (left.fetch_sub(1) <= 0) return;
    std::string t;
    char x[256];
    std::snprintf(x, sizeof(x), "NATIVE-TT refused draw seq=%llu done=%llu\n", (unsigned long long)o->op.seq, (unsigned long long)b.done.load());
    t += x;
    BcpsStage* st[7];
    BStages(o->d, st);
    for (BcpsStage* s : st) {
        if (!s->code) continue;
        std::snprintf(x, sizeof(x), " stage %016llx nflat=%u ud:", (unsigned long long)s->hash, s->nflat);
        t += x;
        for (int i = 0; s->user_data && i < 16; i++) std::snprintf(x, sizeof(x), " %08x", s->user_data[i]), t += x;
        t += "\n  flat:";
        for (u32 i = 0; s->flat && i < s->nflat && i < 96; i++) std::snprintf(x, sizeof(x), " %08x", s->flat[i]), t += x;
        t += "\n";
        for (int i = 0; s->user_data && i + 1 < 16; i += 2) {
            const u64 a = u64(s->user_data[i + 1] & 0xffff) << 32 | s->user_data[i];
            if (a < 0x10000 || (a & 3) || !g.readable(g.user, a, 256)) continue;
            std::snprintf(x, sizeof(x), "  mem %#llx:", (unsigned long long)a), t += x;
            for (int k = 0; k < 64; k++) std::snprintf(x, sizeof(x), " %08x", reinterpret_cast<const u32*>(a)[k]), t += x;
            t += "\n";
        }
    }
    // What the front has queued since.
    const u64 last = b.seq;
    int nl = 0;
    for (const u8* q = reinterpret_cast<const u8*>(o);;) {
        const BOp* w = reinterpret_cast<const BOp*>(q);
        if (w->type != BOP_WRAP && w->seq >= last) break;
        if (w->type == BOP_LABEL && nl++ < 60) {
            const auto* l = reinterpret_cast<const BOpLabel*>(w);
            std::snprintf(x, sizeof(x), "  after %llu label %d %#llx=%#llx+%u\n", (unsigned long long)w->seq, l->kind, (unsigned long long)l->addr, (unsigned long long)l->data, l->bytes), t += x;
        } else if (w->type == BOP_FRAME || w->type == BOP_DISPLAY) {
            std::snprintf(x, sizeof(x), "  after %llu %s\n", (unsigned long long)w->seq, w->type == BOP_FRAME ? "FRAME" : "DISPLAY"), t += x;
        }
        q += w->bytes;
        if (q >= b.ring + kBRing) q = b.ring;
    }
    std::snprintf(x, sizeof(x), "  after: last seq %llu, labels %d, shown %u of %u\n", (unsigned long long)last, nl, g_disp_done.load(), g_disp_next), t += x;
    const u64 n = g_brow_n.load();
    for (u64 k = 0; k < 6 && k < n; k++) {
        const BRow& r = g_brow[(n - 1 - k) % kBRows];
        std::snprintf(x, sizeof(x), "  queued write %#llx..%#llx seq=%llu\n", (unsigned long long)r.lo, (unsigned long long)r.hi, (unsigned long long)r.seq.load());
        t += x;
    }
    std::fputs(t.c_str(), stderr);
}

void BuilderFrame() {
    static const bool diag = [] { const char* e = std::getenv("BCPS_NATIVE_GAP_DIAG"); return e && *e == '1'; }();
    if (diag && b.running) {
        uint64_t bq[4];
        bcps_mt_query_stats(bq);
        const auto& s = b.st;
        std::fprintf(stderr,
                     "NATIVE-BUILD draws=%llu computes=%llu labels=%llu blocks=%llu kB=%llu busy=%.2f turn=%.2f full=%.2f ms; waits "
                     "frame %llu/%.2f copy %llu/%.2f cs %llu/%.2f label %llu/%.2f write %llu/%.2f fill %llu/%.2f other "
                     "%llu/%.2f ms errors=%llu rowwaits=%llu undo=%llu/%llukB/%llu/%llu queries=%llu/%llu (answered %llu, changed %llu, late %llu, made up %llu) maps %llu asked the slow way, %llu changes seen\n",
                     (unsigned long long)s.draws, (unsigned long long)s.computes, (unsigned long long)s.labels,
                     (unsigned long long)s.blocks, (unsigned long long)s.bytes >> 10, b.busy_us.load() / 1000, b.turn_us.load() / 1000,
                     s.full_us / 1000, (unsigned long long)s.drains[0], s.wait_us[0] / 1000, (unsigned long long)s.drains[1],
                     s.wait_us[1] / 1000, (unsigned long long)s.drains[2], s.wait_us[2] / 1000,
                     (unsigned long long)s.drains[3], s.wait_us[3] / 1000, (unsigned long long)s.drains[4],
                     s.wait_us[4] / 1000, (unsigned long long)s.drains[5], s.wait_us[5] / 1000,
                     (unsigned long long)s.drains[6], s.wait_us[6] / 1000, (unsigned long long)b.errors.load(), (unsigned long long)g_brow_waits.exchange(0),
                     (unsigned long long)Undo().saved, (unsigned long long)Undo().bytes >> 10, (unsigned long long)Undo().hits.exchange(0),
                     (unsigned long long)Undo().waits, (unsigned long long)g_bquery[0].load(), (unsigned long long)g_bquery[1].load(),
                     (unsigned long long)bq[0], (unsigned long long)bq[1], (unsigned long long)bq[2], (unsigned long long)bq[3],
                     (unsigned long long)g_maps_missed.exchange(0), (unsigned long long)g_maps_gens.exchange(0));
        Undo().saved = Undo().bytes = Undo().waits = 0;
        static u32 wframes;
        if (++wframes % 60 == 0 && (g_bwr_fast || g_bwr_slow)) {
            std::fprintf(stderr, "NATIVE-WRITE-NOW %llu at once (%.1f us each), %llu waited, %llu read in place though written over (60 frames)\n",
                         (unsigned long long)g_bwr_fast, double(g_bwr_us) / double(std::max<u64>(g_bwr_fast, 1)), (unsigned long long)g_bwr_slow,
                         (unsigned long long)bcps_mt_over_missed);
            g_bwr_fast = g_bwr_slow = g_bwr_us = 0;
        }
        if (wframes % 60 == 0) {
            for (const auto& w : g_bwaited)
                if (w.us > 6000) std::fprintf(stderr, "NATIVE-WRITE-WAIT %#llx+%u %u times %.2f ms a frame: %s\n",
                                              (unsigned long long)w.dst, w.bytes, w.n, w.us / 60000, w.why);
            g_bwaited = {};
        }
        std::string steps;
        static std::array<double, size_t(LapStep::Count)> was{};
        for (size_t i = 0; g_lap_on && i < was.size(); i++) {
            double v = 0;
            for (int k = 0; k < b.n; k++) v += (k ? g_bstate[k] : &g_main)->step_us[i];
            if (v > was[i] && s.draws) steps += fmt::format(" {} {:.2f}", kLapNames[i], (v - was[i]) / double(s.draws));
            was[i] = v;
        }
        static const bool prof = std::getenv("BCPS_NATIVE_NPROF") != nullptr;
        if (prof)
            std::fprintf(stderr, "NATIVE-LONG tess %u, geometry %u, clears %u, writes a buffer %u, writes a picture %u, indirect %u, no template %u, other %u\n", g_long[0].exchange(0), g_long[1].exchange(0),
                         g_long[2].exchange(0), g_long[3].exchange(0), g_long[4].exchange(0), g_long[5].exchange(0), g_long[6].exchange(0), g_long[7].exchange(0));
        std::fprintf(stderr, "NATIVE-TPL again=%llu new=%llu module=%llu other=%llu checked=%llu differ=%llu%s%s\n", (unsigned long long)g_tpl.hit.exchange(0),
                     (unsigned long long)g_tpl.none.exchange(0), (unsigned long long)g_tpl.module.exchange(0), (unsigned long long)g_tpl.other.exchange(0),
                     (unsigned long long)g_tpl.checked.load(), (unsigned long long)g_tpl.differs.load(), steps.empty() ? "" : "; us per draw:", steps.c_str());
    }
    static const bool list = std::getenv("BCPS_NATIVE_LIST") != nullptr;
    if (static u32 n = 0; list && !(++n % 60))
        std::fprintf(stderr, "NATIVE-TURNS in 60 frames: %llu waits over 0.4 ms, %llu labels early (off %x)\n",
                     (unsigned long long)g_turn_long.exchange(0), (unsigned long long)g_labels_early.exchange(0), bcps_live_bits);
    b.st = {};
    b.busy_us = b.turn_us = 0;
}
void BuilderStop() {
    if (!b.running) return;
    AheadStop();
    BOp* op = static_cast<BOp*>(BReserve(BOP_STOP, sizeof(BOp)));
    BPublish(op);
    for (int i = 0; i < b.n; i++) b.thread[i].join();
    BuilderMerge(true);
    b.running = false;
}
