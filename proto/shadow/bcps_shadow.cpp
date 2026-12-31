// SPDX-License-Identifier: GPL-2.0-or-later
//
// libbcps_shadow.so (see bcps_shadow.h): per draw, the chain game/draw_replay.py runs as separate tools, here in
// one process and on live state:
//   regs -> p4g_state (native/ps4state.c)        the state file's lines
//        -> p4g_stage_args                        what ps4_shc / ps4_aco take from the registers
//   VS, PS -> Ps4Proto::StageProgram (shc/gcn2spv) shadPS4's recompiler; kept per program and specialization the
//                                                 way shadPS4's PipelineCache::GetProgram keeps modules
//          -> ps4aco_compile (libps4aco.so)       gfx1013 code and the ABI text, once per module
//   targets -> p4g_targets + ps4aco_surface_layout
//   -> p4g_build (native/ps4gfx.c)                the gfx10 IB and descriptor table
// Every refusal is counted by step and reason. Not reentrant across threads: one mutex around each call.

#include "bcps_wait.h"
#include "bcps_shadow.h"

#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "gcn2spv.h"
#include "ps4proto_srt.h"
extern "C" {
#include "../native/p4g_internal.h"
}

extern "C" {
#include "../aco/ps4_aco.h"
#include "bcps_mt.h"
#include "bcps_pin.h"
#include "bcps_delta.h"
#include "bcps_native.h"
#include "ps4gfx.h"
#include "ps4state.h"
#include "stall_diag.inc"
}

namespace {
// The layout of one slice of an array on its own: the console turns the banks from slice to slice. false: not to be had so.
template <typename T> bool SliceTurn(T* tl, u32 slice) {
    if (!slice || !tl->macro) return true;
    if (tl->array != 4 && tl->array != 7 && tl->array != 8) return tl->array < 12;
    tl->swizzle += (tl->banks / 2 - 1) * (slice / (tl->thick ? tl->thick : 1));
    return true;
}

// Where the texels of a colour target lie in the game's memory. A linear one (8 aligned, 31 general) too: dispatches write into
// such pictures and draws add to them (Horizon Zero Dawn: the waves on the water). Without a layout nothing could be taken
// from the memory before the draw or put there after it, and it went on from its own old pixels. Live 0x80000000: as before.
bool ColourTiling(const P4gColourTarget& c, GcnTiling* tl) {
    const bool linear = c.tile_mode == 8 || c.tile_mode == 31;
    if (linear && (bcps_native_live() & 0x80000000u)) return false;
    return Ps4Proto::TargetTiling(c.width, c.height, c.bpe, linear ? 8 : c.tile_mode, tl) && (!linear || tl->mip_pitch[0] == c.width);
}

using Ps4Proto::StageProgram;

// What one StageProgram gives a draw for one exact user-data block: whether shadPS4 would reuse it, the flat
// buffer and the structured .meta. Kept per (module, user data) so a draw whose shadPS4 specialization is
// already known does not run the SRT walk again (Rebind) or copy the .meta.
struct ModuleUd {
    std::array<u32, 16> ud{};
    u32 nud = 0;
    bool match = false;
    bool meta_ok = false;
    u64 flat_ver = 0;      // StageProgram::FlatVer this was made from
    std::span<const u32> flat; // StageProgram::Flat, until its next Rebind
    // Multiset of flat[16..] for FlatDiffers: open-addressing hash table, counts[h] == 0 means empty.
    std::vector<u32> flat_keys, flat_counts;
    u32 flat_hash_mask = 0;
    const P4gMeta* meta_p = nullptr; // points at the StageProgram meta cache (no 40 KB copy per draw)
    std::string meta_text; // when BCPS_SHADOW_META_TEXT=1 or native mode
    // Native mode: parsed from meta_text once per (module, user data), in binding order.
    std::vector<BcpsNativeImage> nimages;
    std::vector<BcpsNativeSampler> nsamplers;
    bool native_meta_ok = false;
    std::string native_meta_err;
    bool refreshed = false;
    bool cut = false; // CutMeta changed the meta: made anew when the map of memory has changed since (CUT_GEN)
    u64 cut_gen = 0;
    u64 layout = 0; // StageProgram::MetaLayout nimages and nsamplers were made from, 0: anew
};

static inline u32 WordHash(u32 w) { return (w * 2654435761u) ^ (w >> 16); }

// Validations that compare/cross-check our walker against shadPS4 on every draw cost measurable CPU in
// the live path; keep them available through the env for diagnostics, off by default when requested.
static bool ShadowValidate(void) {
    static int v = -1;
    if (v < 0) v = (std::getenv("BCPS_SHADOW_SKIP_VALIDATE") && std::string(std::getenv("BCPS_SHADOW_SKIP_VALIDATE")) == "1") ? 0 : 1;
    return v != 0;
}
static bool CsDetailOn(void) {
    static int v = -1;
    if (v < 0) v = (std::getenv("BCPS_SHADOW_CS_DETAIL") && std::string(std::getenv("BCPS_SHADOW_CS_DETAIL")) == "1") ? 1 : 0;
    return v != 0;
}
static thread_local std::vector<BcpsNativeImage> g_scratch_nimgs;
static thread_local std::vector<BcpsNativeSampler> g_scratch_nsamplers;

struct FlatSeen {
    u32 key, count, gen;
};

struct ComputeOwn {
    bool ok = false;
    std::string abi;
    u32 slot = 0, push_offset = 0, user_sgprs = 0, table_sgpr = 0, workgroup_id = 0, tg_size = 0;
    u32 rsrc1 = 0, rsrc2 = 0, rsrc3 = 0, resource_limits = 0;
    u32 num_thread[3] = {}, wave_size = 0, lds_size = 0, scratch = 0, num_sgprs = 0, num_vgprs = 0;
};

struct Module {
    std::unique_ptr<StageProgram> prog;
    // Scratch for the current draw's user data. RefreshModuleUd re-runs the SRT walk and meta build every
    // draw, so keeping a history per exact user data only leaked memory when the title rotates pointers.
    ModuleUd ud;
    bool aco_done = false;
    bool aco_queued = false; // waiting for (or in) the compile server
    bool is_ps = false;
    const char* ps_stage = "ps"; // or "psms", see PsStage
    bool is_cs = false;
    bool aco_cache_checked = false; // the disk cache was looked at for this module
    bool aco_cache_loaded = false;  // the result came from the disk cache
    unsigned aco_col_format = 0;
    std::string aco_err;
    std::vector<u32> code; // compiled gfx10 code from ps4_aco (native submission)
    std::string txt; // ps4_aco's .txt
    P4gOwn own{};    // the same text parsed once, for p4g_build
    std::string own_err;
    ComputeOwn cs_own{};
    std::string cs_err;
};

// Tessellation pipeline: LS, HS, ES and PS shader hashes/register state, user data blocks and the state fields
// their SPIR-V and ACO translation depend on.
struct TessKey {
    std::array<u32, 24> stage{};
    std::array<u32, 24> regs{};
    std::array<u32, 40> ps{};
    bool operator==(const TessKey& o) const {
        return stage == o.stage && regs == o.regs && ps == o.ps;
    }
};
struct TessKeyHash {
    size_t operator()(const TessKey& k) const {
        u64 h = 1469598103934665603ull;
        auto mix = [&](const auto& a) {
            for (u32 x : a) {
                h ^= x;
                h *= 1099511628211ull;
            }
        };
        mix(k.stage);
        mix(k.regs);
        mix(k.ps);
        return size_t(h ^ (h >> 32));
    }
};

// Tessellation stages cached as one pipeline (ACO ES pass 2 needs the HS layout, LS/HS share a compile).
struct TessStage {
    std::unique_ptr<StageProgram> prog;
    P4gMeta meta{};
    std::string meta_text;
    bool meta_ok = false;
    P4gOwn own{};
    std::string own_txt, own_err;
    std::vector<u32> code;
    u64 inputs_read = 0, patch_inputs_read = 0;
    u64 num_patches = 0, mem_stride = 0, patch_data_offset = 0;
    std::vector<BcpsNativeImage> nimages;
    std::vector<BcpsNativeSampler> nsamplers;
    bool native_meta_ok = false;
    std::string native_meta_err;
};
struct TessEntry {
    TessKey key;
    TessStage st[4]; // 0 LS, 1 HS, 2 ES, 3 PS
    P4gMeta meta_lshs{};
    bool ok = false;
    std::string step, err;
};

// Geometry pipeline: Export/ES, Geometry/GS and PS hashes/register state, user data blocks and the state fields
// their SPIR-V and ACO translation depend on.
struct GeomKey {
    std::array<u32, 24> stage{}; // 0 ES/export, 1 GS, 2 PS, 3 copy
    std::array<u32, 16> regs{};
    std::array<u32, 12> geom{};
    std::array<u32, 40> ps{};
    bool operator==(const GeomKey& o) const {
        return stage == o.stage && regs == o.regs && geom == o.geom && ps == o.ps;
    }
};
struct GeomKeyHash {
    size_t operator()(const GeomKey& k) const {
        u64 h = 1469598103934665603ull;
        auto mix = [&](const auto& a) {
            for (u32 x : a) {
                h ^= x;
                h *= 1099511628211ull;
            }
        };
        mix(k.stage);
        mix(k.regs);
        mix(k.geom);
        mix(k.ps);
        return size_t(h ^ (h >> 32));
    }
};

// Geometry stages cached as one pipeline. st[0] is Export/ES, st[1] Geometry/GS (only its meta is used), st[2] PS.
struct GeomStage {
    std::unique_ptr<StageProgram> prog;
    P4gMeta meta{};
    std::string meta_text;
    bool meta_ok = false;
    P4gOwn own{};
    std::string own_txt, own_err;
    std::vector<u32> code;
    std::vector<BcpsNativeImage> nimages;
    std::vector<BcpsNativeSampler> nsamplers;
    bool native_meta_ok = false;
    std::string native_meta_err;
};
struct GeomEntry {
    GeomKey key;
    GeomStage st[3]; // 0 ES/export, 1 GS, 2 PS
    P4gOwn geom_own{};
    std::string geom_own_txt, geom_own_err;
    std::vector<u32> code_main, code_copy;
    bool ok = false;
    std::string step, err;
};

struct Program {
    std::vector<std::unique_ptr<Module>> modules; // shadPS4's permutations
    std::string failed;                           // the first compile failed: why (refused from then on)
};

// Structured pipeline keys: what shadPS4's StageSpecialization compares, packed with no text formatting.
// Hash 64-bit fits two words; unused ps_input_cntl entries stay zero (old text keys omitted them).
struct VsKey {
    std::array<u32, 10> w{};
    bool operator==(const VsKey& o) const { return w == o.w; }
};
struct PsKey {
    std::array<u32, 18> h{};
    std::array<u32, 32> cntl{};
    std::array<u32, 8> cb{};
    bool operator==(const PsKey& o) const { return h == o.h && cntl == o.cntl && cb == o.cb; }
};
struct CsKey {
    std::array<u32, 12> w{};
    bool operator==(const CsKey& o) const { return w == o.w; }
};
template <typename Key>
struct KeyHash {
    size_t operator()(const Key& k) const {
        u64 h = 1469598103934665603ull;
        auto mix = [&](const auto& a) {
            for (u32 x : a) {
                h ^= x;
                h *= 1099511628211ull;
            }
        };
        if constexpr (std::is_same_v<Key, PsKey>) {
            mix(k.h);
            mix(k.cntl);
            mix(k.cb);
        } else {
            mix(k.w);
        }
        return size_t(h ^ (h >> 32));
    }
};

enum class LapStep : u32 {
    State, Args, VsKey, VsModule, Flat, PsKey, PsModule, Aco, Targets, Meta, Build, Address, Count
};
constexpr std::array<const char*, size_t(LapStep::Count)> kLapNames = {
    "state", "args", "vs key", "vs module", "flat check", "ps key", "ps module", "aco", "targets", "meta",
    "ps4gfx build", "address"};

struct Stats {
    u64 draws = 0, ok = 0, compiles = 0;
    double us = 0;
};

struct AcoServer { // see StartServer
    pid_t pid = -1;
    int fd = -1;
};

struct LayoutKey {
    int      kind;
    unsigned w, h, bpe;
    bool operator==(const LayoutKey& o) const {
        return kind == o.kind && w == o.w && h == o.h && bpe == o.bpe;
    }
};
struct LayoutHash {
    size_t operator()(const LayoutKey& k) const {
        uint64_t x = ((uint64_t)(unsigned)k.kind << 32) | k.w;
        x ^= (uint64_t)k.h << 17 ^ (uint64_t)k.bpe * 0x9E3779B1u;
        x *= 0x9E3779B97F4A7C15ull;
        return (size_t)(x ^ (x >> 32));
    }
};

struct NativeTargetKey {
    int kind; // 0 colour, 1 depth, 2 linear
    u64 guest, guest2;
    u64 size, sw_mode, stencil_offset, stencil_sw_mode;
    u32 mrt, w, h, bpe, format, number_type, nfields;
    bool operator==(const NativeTargetKey& o) const = default;
};
struct NativeTargetHash {
    size_t operator()(const NativeTargetKey& k) const {
        u64 h = 0x9e3779b97f4a7c15ull;
        auto mix = [&](u64 v) {
            v += 0x9e3779b97f4a7c15ull;
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
            h ^= v ^ (h >> 1);
        };
        mix((u64)k.kind), mix(k.guest), mix(k.guest2), mix(k.size), mix(k.sw_mode);
        mix(k.stencil_offset), mix(k.stencil_sw_mode);
        mix(((u64)k.mrt << 32) | k.w), mix(((u64)k.h << 32) | k.bpe);
        mix(((u64)k.format << 32) | k.number_type), mix(k.nfields);
        return (size_t)h;
    }
};

// Whoever waits for it serves the command thread's requests meanwhile (bcps_mt_pump; nothing with Vulkan off).
struct PumpMutex {
    std::mutex m;
    void lock() {
        while (!m.try_lock())
            if (!bcps_mt_pump()) return m.lock();
    }
    void unlock() { m.unlock(); }
};

struct State {
    PumpMutex lock;
    bool open = false;
    BcpsReadable readable = nullptr;
    void* user = nullptr;
    void* aco = nullptr;
    decltype(&ps4aco_compile) aco_compile = nullptr;
    decltype(&ps4aco_compile_tess) aco_compile_tess = nullptr;
    decltype(&ps4aco_compile_geom) aco_compile_geom = nullptr;
    decltype(&ps4aco_free) aco_free = nullptr;
    decltype(&ps4aco_surface_layout) aco_layout = nullptr;
    decltype(&ps4aco_chip) aco_chip = nullptr;
    decltype(&ps4aco_texture) aco_texture = nullptr;
    decltype(&ps4aco_texture_into) aco_texture_into = nullptr;
    decltype(&ps4aco_thread_alone) aco_thread_alone = nullptr; // optional
    decltype(&ps4aco_texture_slice_into) aco_texture_slice_into = nullptr; // optional (older libps4aco lacks it)
    decltype(&ps4aco_surface_linearize) aco_linearize = nullptr;
    decltype(&ps4aco_surface_tile) aco_tile = nullptr;
    decltype(&ps4aco_surface_tile_nt) aco_tile_nt = nullptr;
    decltype(&ps4aco_surface_patch_nt) aco_patch_nt = nullptr;
    decltype(&ps4aco_target_view_into) aco_target_view = nullptr;
    std::string aco_path, server; // libps4aco.so, bcps_aco_server
    std::string cache_dir;         // BCPS_SHADER_CACHE (default ~/Projects/BCPS/shader-cache); empty: off
    u64 cache_hits = 0, cache_misses = 0;
    bool inproc = false;           // ACO in this process (BCPS_SHADOW_INPROC=1; outside the game only)
    bool meta_text = false;        // BCPS_SHADOW_META_TEXT=1: format the .meta texts (shadow_replay's check)
    bool native = false;           // BCPS_NATIVE=1: submit built draws on the GPU into our own targets
    uint32_t exp_events = 0;       // BCPS_EXP_EVENTS: diagnostic P4G_EV_* mask (0 = normal)
    u64 native_ok = 0, native_fail = 0;
    u64 computes = 0, compute_ok = 0, compute_fail = 0, compute_deferred = 0;
    double compute_us = 0, frame_compute_us = 0;
    double frame_cs_module_us = 0, frame_cs_flat_us = 0, frame_cs_aco_us = 0, frame_cs_build_us = 0;
    double frame_cs_detail_us = 0, frame_cs_native_us = 0;
    u64 frame_cs_calls = 0;
    // Per-compute-shader diagnostics: where the time goes and why a dispatch was refused/failed.
    struct CsStat {
        u64 calls = 0, submitted = 0, failed = 0, refused = 0;
        double total_us = 0, native_us = 0, module_us = 0, flat_us = 0, aco_us = 0, build_us = 0;
        std::string last_reason;
        std::string detail; // dispatch shape and written bindings of the last call
        std::unordered_map<u64, u64> buf_bases, img_bases;
    };
    std::unordered_map<u64, CsStat> cs_stats;
    // Transient phase timers for the current Compute() call (the lock is held for the whole call).
    double cs_module_us = 0, cs_flat_us = 0, cs_aco_us = 0, cs_build_us = 0, cs_detail_us = 0;
    std::string cs_detail;
    std::vector<std::pair<uint64_t, uint64_t>> cs_det_bufs, cs_det_imgs;
    // Synthesized fragment shader for depth-only draws (no PS stage): a minimal SPIR-V compiled by ps4_aco with
    // COL_FORMAT 0, so p4g_build and native submission have valid PS code and own data.
    struct NullPs {
        bool tried = false, ok = false;
        P4gOwn own{};
        P4gMeta meta{};
        std::vector<u32> code;
        std::string err;
    } null_ps;
    std::string native_err; // last native failure (r->native_err)
    struct TargetVa {
        u64 va, size;
        mutable std::atomic<u64> used{0}; // frame
        TargetVa(u64 v, u64 s, u64 f) : va(v), size(s), used(f) {}
    };
    std::unordered_map<NativeTargetKey, TargetVa, NativeTargetHash> native_target_vas;
    std::map<u64, u64> native_target_free; // address -> size, of targets not seen for a while
    u64 native_target_next = P4G_OWN_VA + 0x0C0000000ull;
    bool frame_steps = false;      // BCPS_SHADOW_FRAME_STEPS=1: per-frame step times in the log (measuring)
    unsigned aco_timeout_ms = 20000;
    AcoServer aco_server;
    AcoServer aco_server2; // for compiles that wait (tessellation, geometry): the first one's answers belong to the queue
    // Asynchronous compiles (BCPS_SHADOW_ACO_ASYNC, default 1): the game's thread never waits for ACO (up to ~50
    // ms per shader); a draw whose module is not compiled yet is deferred to a later looked-at frame.
    struct Job {
        Module* m;
        std::string stage;
        unsigned col_format;
    };
    bool aco_async = true;
    std::deque<Job> aco_queue;
    Module* inflight = nullptr;
    std::chrono::steady_clock::time_point inflight_t0;
    std::string rx;
    u64 server_starts = 0;
    FILE* log = nullptr;
    std::unordered_map<VsKey, Program, KeyHash<VsKey>> vs_programs;
    std::unordered_map<PsKey, Program, KeyHash<PsKey>> ps_programs;
    std::unordered_map<CsKey, Program, KeyHash<CsKey>> cs_programs;
    std::unordered_map<TessKey, std::vector<std::unique_ptr<TessEntry>>, TessKeyHash> tess_cache;
    std::unordered_map<GeomKey, std::vector<std::unique_ptr<GeomEntry>>, GeomKeyHash> geom_cache;
    std::unordered_map<LayoutKey, ps4aco_layout, LayoutHash> layouts;
    // per call
    std::string reason, flat_note;
    std::vector<FlatSeen> flat_seen; // FlatDiffers scratch (generation-stamped, no per-draw clear)
    u32 flat_seen_gen = 0;
    P4gOutput out{};
    bool have_out = false;
    // statistics
    Stats frame, total;
    u64 frames = 0, summary_every = 600;
    std::array<double, size_t(LapStep::Count)> step_us{}, step_max_us{}; // where the shadow's time goes
    unsigned budget_ms = 8;
    u64 pos = 0, resume = 0, next_resume = 0; // the frame's draw index; where looking starts; where it stopped
    bool stopped = false;
    u64 frame_unseen = 0, total_unseen = 0;
    double max_frame_us = 0;
    std::chrono::steady_clock::time_point call_t0;
    bool deferred = false; // this call hit the budget
    u64 frame_deferred = 0, total_deferred = 0;
    u64 now_hash = 0;                                 // the shader being looked at (pixel or compute)
    std::map<std::string, u64> refusals;              // step: reason (numbers masked) -> draws
    std::map<std::string, std::vector<std::string>> refusal_ex; // the same -> up to eight of them as they were
    std::map<std::pair<u64, u64>, bool> pairs;        // (VS hash, PS hash) -> drawn natively at least once
};

// One state per builder thread (BCPS_NATIVE_BUILDERS): modules, layouts and scratch are never shared. Everything outside
// the extra builders runs on the first one.
State g_main;
thread_local State* g_st = &g_main;
#define g (*g_st)
std::mutex g_layout_mu; // libps4aco's layouts
u64 BuilderOp();              // the operation this builder thread is on; 0: no builder
thread_local bool t_ahead = false; // a helper (Ahead, bcps_builder.h): compiles what a draw needs and stops there
bool GpuPart();
void BuilderTurn();  // a builder thread waits here until everything before its operation is queued
// BCPS_NATIVE_SPV_CACHE: 0 off, 1 finished compiles are shared by the builders and kept on disk next to the .aco files,
// 2 also compiles every hit and compares (SPV-CACHE lines on stderr).
int SpvCacheMode() {
    static const int v = [] { const char* e = std::getenv("BCPS_NATIVE_SPV_CACHE"); return e ? std::atoi(e) : 0; }();
    return v;
}
// What the draw being built spent on new shaders (this thread), us: waiting for the compilers, ours, ACO; how many.
struct NewShaders {
    double lock, spirv, aco;
    unsigned n;
};
thread_local NewShaders t_new{};
thread_local double t_native_us = 0;
thread_local u64 t_state = 0; // a builder's draw: hash of its registers (StateHash), 0: unknown
thread_local double t_waited = 0; // of the running operation: time spent waiting for the turn
void SlowCompile(const char* what, const std::string& stage, u64 size, double t0, double t1, double t2) {
    t_new.lock += t1 - t0, (what[0] == 's' ? t_new.spirv : t_new.aco) += t2 - t1, t_new.n++;
    if (t2 - t0 > 20000) {
        std::fprintf(stderr, "SLOW-COMPILE %s %s size=%llu lock=%.1f work=%.1f ms\n", what, stage.c_str(),
                     (unsigned long long)size, (t1 - t0) / 1000, (t2 - t1) / 1000);
    }
}
// One shader, one compile, any number of different ones side by side. Whoever needs a program that another thread is
// making waits for it, unless that thread may be waiting for us: a compile reads the game's tables, and such a read may
// wait for the turn (BuilderReads). So a builder waits for earlier operations and for the helpers, which never wait for a turn.
struct SpvBusy { std::array<u64, 2> key; u64 op; };
std::mutex g_spv_mu;
std::condition_variable g_spv_cv;
std::vector<SpvBusy> g_spv_busy;
struct SpvTurn {
    std::array<u64, 2> key;
    u64 op;
    SpvTurn(const std::array<u64, 2>& k, u64 o) : key(k), op(o) {
        std::unique_lock lk(g_spv_mu);
        g_spv_cv.wait(lk, [&] {
            return std::none_of(g_spv_busy.begin(), g_spv_busy.end(), [&](const SpvBusy& x) { return x.key == key && (!x.op || x.op < op); });
        });
        // A helper leaves it to the builder: that one may wait for the turn of a label, and the label for the helper.
        if (t_ahead && std::any_of(g_spv_busy.begin(), g_spv_busy.end(), [&](const SpvBusy& x) { return x.key == key; }))
            throw Ps4Proto::Error("a builder is at it");
        g_spv_busy.push_back({key, op});
    }
    ~SpvTurn() {
        {
            std::lock_guard lk(g_spv_mu);
            g_spv_busy.erase(std::find_if(g_spv_busy.begin(), g_spv_busy.end(), [&](const SpvBusy& x) { return x.key == key && x.op == op; }));
        }
        g_spv_cv.notify_all();
    }
};
std::unique_ptr<StageProgram> CompileShared(const Ps4Proto::Gcn2SpvParams& p, std::span<const u32> flat = {}) {
    static std::atomic<unsigned> hits, wrong;
    auto kept = StageProgram::Cached(p, flat);
    if (kept && SpvCacheMode() != 2) return kept;
    const double t0 = bcps_native_now_us();
    if (kept) {
        const auto fresh = StageProgram::Compile(p, kept.get()); // kept as well, each check made the list of variants longer (31 Dec 2026)
        const std::string diff = fresh->Difference(*kept);
        const unsigned h = ++hits;
        if (!diff.empty()) wrong++;
        if (!diff.empty() || h % 50 == 0) {
            std::fprintf(stderr, "SPV-CACHE %u hits checked, %u differ%s%s (%s, %zu words)\n", h, wrong.load(),
                         diff.empty() ? "" : ": ", diff.c_str(), p.stage.c_str(), p.code.size());
        }
        return kept;
    }
    const SpvTurn turn(StageProgram::CacheKey(p), BuilderOp());
    const double t1 = bcps_native_now_us();
    if ((kept = StageProgram::Cached(p, flat))) { // another thread made it while we waited
        SlowCompile("spirv-wait", p.stage, p.code.size(), t0, t1, t1);
        return kept;
    }
    auto made = StageProgram::Compile(p);
    SlowCompile("spirv", p.stage, p.code.size(), t0, t1, bcps_native_now_us());
    return made;
}


const uint64_t* g_maps_gen = nullptr; // changes whenever the game maps or unmaps memory
const BcpsMapLog* g_maps_log = nullptr; // and where
// Every buffer and texture of every draw is asked for, by several threads, and the hook's answer takes a lock and a search.
// What is known of a block of memory stays known until the next change of the map: blocks of 16 KB (the console's page) at
// the ends of a range and of 1 MB inside it, one table for all threads with a word for each block below 1 TB (only the
// pages in use take memory). Games that stream textures give each an address range of its own and memory for the levels
// they have, so "it ends here" and "nothing here" are as common as "all there". Ranges that touch a block only part of
// which is there are remembered as they are, by each thread.
std::atomic<u64> g_maps_missed, g_maps_gens; // questions to the hook; changes of the map, as each thread sees them
// A change makes only its own blocks unknown (a game that streams its world maps something in every tenth frame: 15000 questions
// each time, 4 ms of it). For each block there is the number of its last change, taken over from the log by the first
// thread that sees a new GEN; an answer is good if it was asked for after that.
struct MapWords { // of a block: GEN << 2 | what is there; from before the block's last change: not known
    enum { ALL, SOME, NONE };
    std::atomic<u32>*small, *large, *schg, *lchg;
    mutable std::atomic<u64> done{0};  // the changes up to this GEN are in SCHG, LCHG
    mutable std::atomic<u32> floor{0}; // nothing older than this counts
    mutable std::mutex mu;
    MapWords() {
        const auto get = [](size_t n) {
            void* const m = mmap(nullptr, n * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            return m == MAP_FAILED ? nullptr : static_cast<std::atomic<u32>*>(m);
        };
        small = get(1u << 26), large = get(1u << 20), schg = get(1u << 26), lchg = get(1u << 20);
    }
    void CatchUp(u64 gen) const { // GEN: MapsGen's count, one more than the emulator's
        if (done.load(std::memory_order_acquire) >= gen) return;
        std::scoped_lock lk{mu};
        const u64 from = done.load(std::memory_order_relaxed);
        if (from >= gen) return;
        if (!g_maps_log || !schg || !lchg || !from || gen - from > BCPS_MAP_LOG / 2) floor.store(u32(gen), std::memory_order_relaxed);
        else
            for (u64 n = from + 1; n <= gen; n++) { // the change that made it N was number N - 2
                const auto r = g_maps_log->at[(n - 2) % BCPS_MAP_LOG];
                const u64 hi = std::min<u64>(r.hi, 1ull << 40);
                for (u64 b = r.lo >> 14; b << 14 < hi; b++) schg[b].store(u32(n), std::memory_order_relaxed);
                for (u64 b = r.lo >> 20; b << 20 < hi; b++) lchg[b].store(u32(n), std::memory_order_relaxed);
            }
        done.store(gen, std::memory_order_release);
    }
    bool Good(u32 k, bool big, u64 p) const {
        const u32 t = k >> 2;
        return t && t >= floor.load(std::memory_order_relaxed) && t >= (big ? lchg[p >> 20] : schg[p >> 14]).load(std::memory_order_relaxed);
    }
    // Nothing between ADDR and END has changed since GEN.
    bool Same(u64 addr, u64 end, u64 gen) const {
        if (!gen || u32(gen) < floor.load(std::memory_order_relaxed)) return false;
        for (u64 p = addr; p < end;) {
            const bool big = !(p & 0xfffff) && end - p >= 1u << 20;
            if ((big ? lchg[p >> 20] : schg[p >> 14]).load(std::memory_order_relaxed) > u32(gen)) return false;
            p = big ? p + (1u << 20) : (p | 0x3fff) + 1;
        }
        return true;
    }
    static u32 Ask(u64 addr, u64 size) {
        g_maps_missed.fetch_add(1, std::memory_order_relaxed);
        if (g.readable(g.user, addr, size)) return ALL;
        if (size > 16384) return SOME;
        for (u64 a = addr; a < addr + size; a += 4096)
            if (g.readable(g.user, a, 1)) return SOME;
        return NONE;
    }
    // All of ADDR..END (ALL), not all of it (NONE), or to be asked for as it is.
    u32 Look(u64 addr, u64 end, u32 gen) const {
        for (u64 p = addr; p < end;) {
            const bool big = !(p & 0xfffff) && end - p >= 1u << 20;
            std::atomic<u32>& w = big ? large[p >> 20] : small[p >> 14];
            u32 k = w.load(std::memory_order_relaxed);
            if (k >> 2 != gen) { // still good: with today's number the next one need not look at the changes
                k = gen << 2 | (Good(k, big, p) ? k & 3 : big ? Ask(p, 1u << 20) : Ask(p & ~0x3fffull, 1u << 14));
                w.store(k, std::memory_order_relaxed);
            }
            if (k & 3) return big ? u32(NONE) : k & 3; // the whole of a big block is asked for: so not there
            p = big ? p + (1u << 20) : (p | 0x3fff) + 1;
        }
        return ALL;
    }
};
const MapWords& Words() { static const MapWords w; return w; }
bool Readable(void* user, uint64_t addr, uint64_t size) {
    (void)user;
    struct Whole { u64 addr, size, gen; bool there; };
    static const MapWords& words = Words();
    static thread_local std::array<Whole, 1024> whole;
    static const bool on = [] { const char* e = std::getenv("BCPS_NATIVE_MAPS_KNOWN"); return (!e || *e != '0') && words.small && words.large && words.schg && words.lchg; }();
    if (!on || (bcps_live_bits & 128) || !g_maps_gen || !size || addr + size < addr || addr + size > 1ull << 40) return g.readable(g.user, addr, size);
    const u64 gen = __atomic_load_n(g_maps_gen, __ATOMIC_ACQUIRE) + 1;
    static thread_local u64 last;
    if (last != gen) last = gen, words.CatchUp(gen), g_maps_gens.fetch_add(1, std::memory_order_relaxed);
    if (size <= 32 << 10) { // up to three blocks
        const u32 k = words.Look(addr, addr + size, u32(gen) & 0x3fffffff);
        if (k != MapWords::SOME) return k == MapWords::ALL;
    }
    Whole& w = whole[(addr ^ size * 0xC2B2AE3D27D4EB4Full) * 0x9E3779B97F4A7C15ull >> 54];
    if (w.gen != gen && w.addr == addr && w.size == size && words.Same(addr, addr + size, w.gen)) w.gen = gen;
    if (w.gen == gen && w.addr == addr && w.size == size) return w.there;
    const u32 k = words.Look(addr, addr + size, u32(gen) & 0x3fffffff);
    bool there = k == MapWords::ALL;
    if (k == MapWords::SOME) {
        g_maps_missed.fetch_add(1, std::memory_order_relaxed);
        there = g.readable(g.user, addr, size);
    }
    w = {addr, size, gen, there};
    return there;
}

// The map of guest memory as it was asked for last: 0 if nobody counts its changes.
u64 MapsGen() { return g_maps_gen && !(bcps_live_bits & 128) ? __atomic_load_n(g_maps_gen, __ATOMIC_ACQUIRE) + 1 : 0; }
// How many of the SIZE bytes at ADDR are there, from the start on.
u64 ReadablePart(u64 addr, u64 size) {
    struct Part { u64 addr, size, gen, n; };
    static thread_local std::array<Part, 512> parts;
    if (!addr || !size) return 0;
    const u64 gen = MapsGen();
    Part& p = parts[(addr ^ size * 0xC2B2AE3D27D4EB4Full) * 0x9E3779B97F4A7C15ull >> 55];
    const bool words = gen && Words().small && Words().large && Words().schg && Words().lchg && addr + size > addr && addr + size <= 1ull << 40;
    if (words) Words().CatchUp(gen);
    if (gen && p.addr == addr && p.size == size && (p.gen == gen || (words && Words().Same(addr, addr + size, p.gen)))) return p.gen = gen, p.n;
    u64 lo = 0, hi = size + 1; // LO bytes are there, HI are not
    if (const MapWords& w = Words(); words) {
        const u64 end = addr + size;
        for (u64 at = addr; at < end;) {
            const u64 big = (at | 0xfffff) + 1, next = std::min((at | 0x3fff) + 1, end);
            if (!(at & 0xfffff) && big <= end && w.Look(at, big, u32(gen) & 0x3fffffff) == MapWords::ALL) at = big;
            else if (const u32 k = w.Look(at, next, u32(gen) & 0x3fffffff); k == MapWords::ALL) at = next;
            else {
                if (k == MapWords::NONE) hi = at - addr + 1; // it ends here
                else hi = next - addr + 1; // or in this block
                break;
            }
            lo = std::min(at, end) - addr;
        }
    } else if (g.readable(g.user, addr, size)) lo = size;
    while (lo < size && hi - lo > 1) {
        const u64 mid = lo + (hi - lo) / 2;
        (g.readable(g.user, addr, mid) ? lo : hi) = mid;
    }
    p = {addr, size, gen, lo};
    return lo;
}

// Frame trace on request: BCPS_SHADOW_TRACE_DIR=<dir>; a file DIR/asktrace makes the next whole frame come as
// DIR/trace.txt, one line per draw or dispatch with its targets, images and buffers (small ones with contents).
static std::FILE* g_ftrace = nullptr;
static void TraceMeta(const P4gMeta* m, const char* stage) {
    if (!m) return;
    for (int i = 0; i < m->nbind; i++) {
        const P4gMetaBind& b = m->bind[i];
        if (!b.has_sharp) continue;
        if (b.type == P4G_BIND_IMAGE && b.navail >= 5) {
            const u32* w = b.words;
            std::fprintf(g_ftrace, "\n   %s img%u %s %llx %ux%u dfmt %u nfmt %u tile %u type %u pitch %u mip %u", stage, b.index,
                         b.written ? "W" : "r",
                         (unsigned long long)((uint64_t(w[0]) | (uint64_t(w[1] & 0x3f) << 32)) << 8), (w[2] & 0x3fff) + 1,
                         ((w[2] >> 14) & 0x3fff) + 1, (w[1] >> 20) & 0x3f, (w[1] >> 26) & 15, (w[3] >> 20) & 31, w[3] >> 28,
                         ((w[4] >> 13) & 0x3fff) + 1, b.mip);
        } else if (b.type == P4G_BIND_GUEST && b.navail >= 3) {
            const uint64_t base = uint64_t(b.words[0]) | (uint64_t(b.words[1] & 0xFFF) << 32);
            const uint32_t stride = (b.words[1] >> 16) & 0x3FFF;
            const uint64_t size = P4gVBytes(b.words);
            std::fprintf(g_ftrace, "\n   %s buf%u %s %llx+%llu", stage, b.index, b.written ? "W" : "r",
                         (unsigned long long)base, (unsigned long long)size);
            const uint64_t n = std::min<uint64_t>(size, 1024) / 4;
            if (n && Readable(nullptr, base, n * 4)) {
                const u32* w = reinterpret_cast<const u32*>(base);
                for (uint64_t k = 0; k < n; k++) std::fprintf(g_ftrace, "%s%08x", k ? " " : " = ", w[k]);
            }
        }
    }
}
static void TraceFrameEdge(void) {
    static const char* dir = std::getenv("BCPS_SHADOW_TRACE_DIR");
    if (!dir) return;
    if (g_ftrace) {
        std::fclose(g_ftrace);
        g_ftrace = nullptr;
    }
    const std::string ask = std::string(dir) + "/asktrace";
    if (access(ask.c_str(), F_OK)) return;
    unlink(ask.c_str());
    g_ftrace = std::fopen((std::string(dir) + "/trace.txt").c_str(), "w");
}

// A live native target gets a stable 64 KB-aligned GPU VA per PS4 guest surface + layout, so consecutive
// draws into it accumulate and different targets coexist. 64 KB matches BoCreate's GEM alignment and keeps
// small sliced targets (cubemap/array faces) cheap in the 0x0C0000000..0x200000000 window from P4G_OWN_VA on.
u64 NativeTargetVa(const NativeTargetKey& key, u64 size, char* err, size_t errlen) {
    enum { NTV_CACHE = 512 }; // 32 were too few for Until Dawn: all builders stood in line for the lock below
    static thread_local NativeTargetKey ntv_key[NTV_CACHE];
    static thread_local const State::TargetVa* ntv_va[NTV_CACHE];
    static thread_local u32 ntv_ok[NTV_CACHE]; // the generation it was put in
    static std::atomic<u32> gen{1};
    const u64 now = __atomic_load_n(&g_main.frames, __ATOMIC_RELAXED);
    const u64 nh = (key.guest >> 12) ^ (key.guest2 >> 16) ^ (key.size >> 12) ^ (key.sw_mode << 3) ^
                    ((u64)key.kind << 7) ^ ((u64)key.w << 1) ^ ((u64)key.h << 5) ^ ((u64)key.bpe << 9);
    const unsigned ci = (unsigned)(nh * 0x9E3779B97F4A7C15ull >> 55);
    if (ntv_ok[ci] == gen.load(std::memory_order_acquire) && ntv_key[ci] == key) {
        if (ntv_va[ci]->used.load(std::memory_order_relaxed) != now) ntv_va[ci]->used.store(now, std::memory_order_relaxed);
        return ntv_va[ci]->va;
    }
    static std::mutex vas;
    std::lock_guard shared(vas);
    const auto keep = [&](const State::TargetVa& t) {
        t.used.store(now, std::memory_order_relaxed);
        ntv_key[ci] = key;
        ntv_va[ci] = &t;
        ntv_ok[ci] = gen.load(std::memory_order_relaxed);
        return t.va;
    };
    const auto it = g_main.native_target_vas.find(key);
    if (it != g_main.native_target_vas.end()) return keep(it->second);
    // 0x1F0000000 and up belongs to the copy destinations (CDST_VA_BASE in bcps_native.c).
    constexpr u64 kBase = P4G_OWN_VA + 0x0C0000000ull, kLimit = P4G_OWN_VA + 0x1F0000000ull, kStep = 0x10000ull;
    if (!size) {
        std::snprintf(err, errlen, "native target with zero size");
        return 0;
    }
    const u64 stride = (size + kStep - 1) & ~(kStep - 1);
    auto& room = g_main.native_target_free;
    const auto from_free = [&]() -> u64 {
        for (auto f = room.begin(); f != room.end(); ++f)
            if (f->second >= stride) {
                const u64 va = f->first, left = f->second - stride;
                room.erase(f);
                if (left) room.emplace(va + stride, left);
                return va;
            }
        return 0;
    };
    u64 va = (g_main.native_target_next + kStep - 1) & ~(kStep - 1);
    if (stride >= size && va >= kBase && va + stride > va && va + stride <= kLimit) {
        g_main.native_target_next = va + stride;
    } else if (!(va = from_free())) {
        // The window is used up: targets nobody drew into or read for some seconds give their addresses back. Their
        // memory goes when the address is used again (TargetGet).
        constexpr u64 kIdle = 240;
        u64 n = 0, bytes = 0;
        for (auto t = g_main.native_target_vas.begin(); t != g_main.native_target_vas.end();) {
            if (t->second.used.load(std::memory_order_relaxed) + kIdle > now) {
                ++t;
                continue;
            }
            const u64 len = (t->second.size + kStep - 1) & ~(kStep - 1);
            n++, bytes += len;
            auto f = room.emplace(t->second.va, len).first;
            if (const auto next = std::next(f); next != room.end() && f->first + f->second == next->first) {
                f->second += next->second;
                room.erase(next);
            }
            if (f != room.begin())
                if (const auto prev = std::prev(f); prev->first + prev->second == f->first) {
                    prev->second += f->second;
                    room.erase(f);
                }
            t = g_main.native_target_vas.erase(t);
        }
        gen.fetch_add(1, std::memory_order_release);
        std::fprintf(stderr, "NATIVE-TARGET-VA window full in frame %llu: %llu idle targets, %llu MB of addresses free again\n",
                     (unsigned long long)now, (unsigned long long)n, (unsigned long long)(bytes >> 20));
        if (!(va = from_free())) {
            std::snprintf(err, errlen, "native target VA window exhausted (%llu bytes)", (unsigned long long)stride);
            return 0;
        }
    }
    return keep(g_main.native_target_vas.try_emplace(key, va, size, now).first->second);
}

int NativeTexture(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe, unsigned block, int is3d,
                  const void* packed, void** data, uint64_t* size, unsigned* sw_mode, unsigned* align, char* err,
                  size_t errlen) {
    if (!g.aco_texture) {
        std::snprintf(err, errlen, "libps4aco.so lacks ps4aco_texture");
        return -1;
    }
    struct ps4aco_texture out{};
    if (g.aco_texture(w, h, d, levels, bpe, block, is3d, packed, &out, err, errlen)) {
        return -1;
    }
    *data = out.data;
    *size = out.size;
    *sw_mode = out.sw_mode;
    *align = out.align;
    return 0;
}

int NativeTextureInto(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe, unsigned block, int is3d,
                      const void* packed, void* dst, size_t dst_size, unsigned* sw_mode, uint64_t* size,
                      unsigned* align, char* err, size_t errlen) {
    if (!g.aco_texture_into) return -1;
    return g.aco_texture_into(w, h, d, levels, bpe, block, is3d, packed, dst, dst_size, sw_mode, size, align, err,
                              errlen);
}

int NativeTextureSlice(unsigned w, unsigned h, unsigned layers, unsigned bpe, unsigned sw_mode, unsigned z,
                       const void* lin_slice, void* dst, size_t dst_size, char* err, size_t errlen) {
    if (!g.aco_texture_slice_into) return -1;
    return g.aco_texture_slice_into(w, h, layers, bpe, sw_mode, z, lin_slice, dst, dst_size, err, errlen);
}

int NativeSurfaceLinearize(int kind, unsigned w, unsigned h, unsigned bpe, unsigned view_w, unsigned view_h,
                           const void* raw, size_t raw_size, void* out, char* err, size_t errlen) {
    if (!g.aco_linearize) {
        std::snprintf(err, errlen, "libps4aco.so lacks ps4aco_surface_linearize");
        return -1;
    }
    return g.aco_linearize(kind, w, h, bpe, view_w, view_h, raw, raw_size, out, err, errlen);
}

int NativeTargetViewInto(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w, unsigned h,
                         const void* raw, size_t raw_size, void* dst, size_t dst_size, unsigned* sw_mode,
                         uint64_t* size, unsigned* align, char* err, size_t errlen) {
    if (!g.aco_target_view) return 2;
    return g.aco_target_view(kind, tw, th, bpe, w, h, raw, raw_size, dst, dst_size, sw_mode, size, align, err,
                             errlen);
}

int NativeSurfaceTile(int kind, unsigned w, unsigned h, unsigned bpe, int plane, const void* linear, void* raw,
                      size_t raw_size, char* err, size_t errlen) {
    if (!g.aco_tile) {
        std::snprintf(err, errlen, "libps4aco.so lacks ps4aco_surface_tile");
        return -1;
    }
    if (g.aco_tile_nt)
        return g.aco_tile_nt(kind, w, h, bpe, plane, linear, raw, raw_size, err, errlen);
    return g.aco_tile(kind, w, h, bpe, plane, linear, raw, raw_size, err, errlen) ? -1 : 0;
}

int NativeSurfacePatch(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w, unsigned h, const void* linear,
                       unsigned pitch, void* raw, size_t raw_size, char* err, size_t errlen) {
    if (!g.aco_patch_nt) return 1;
    return g.aco_patch_nt(kind, tw, th, bpe, w, h, linear, pitch, raw, raw_size, err, errlen);
}

// The SRT walker's reads: in place, where readable() allows.
void BuilderReads(u64 addr, u64 bytes); // bcps_builder.h: waits for queued row copies into this range
void BuilderUndo(u64 addr, u64 bytes, void* out); // puts back bytes the front has written over since this draw
bool ReadGuest(void*, u64 addr, u32 bytes, void* out) {
    if (!Readable(nullptr, addr, bytes)) { // not the hook's own answer: that takes a lock, several times in every draw
        return false;
    }
    BuilderReads(addr, bytes);
    std::memcpy(out, reinterpret_cast<const void*>(addr), bytes);
    BuilderUndo(addr, bytes, out);
    return true;
}

static int NativeViewportWidth(const u32* regs, size_t nregs) {
    const Rdb* db = p4g_rdb_gfx7();
    const RdbReg* rx = RdbFind(db, "PA_CL_VPORT_XSCALE");
    const RdbReg* ro = RdbFind(db, "PA_CL_VPORT_XOFFSET");
    if (!rx || !ro || rx->off / 4 >= nregs || ro->off / 4 >= nregs) return 0;
    float xs, xo;
    const u32 wxs = regs[rx->off / 4], wxo = regs[ro->off / 4];
    std::memcpy(&xs, &wxs, 4);
    std::memcpy(&xo, &wxo, 4);
    const float left = xo - xs, right = xo + xs;
    if (!(xs > 0.0f) || std::fabs(left) > 0.01f || std::fabs(right - std::nearbyintf(right)) > 0.01f) return 0;
    const long w = std::lroundf(right);
    return w > 0 && w <= 16384 ? int(w) : 0;
}

int Layout(void*, int kind, unsigned w, unsigned h, unsigned bpe, unsigned* sw, uint64_t* size, uint64_t* soff,
           unsigned* ssw, char* err, size_t errlen) {
    const LayoutKey key{kind, w, h, bpe};
    auto it = g.layouts.find(key);
    if (it == g.layouts.end()) {
        std::lock_guard shared(g_layout_mu);
        ps4aco_layout l{};
        if (g.aco_layout(kind, w, h, bpe, &l, err, errlen)) {
            return -1;
        }
        it = g.layouts.emplace(key, l).first;
    }
    *sw = it->second.sw_mode;
    *size = it->second.total_size;
    *soff = it->second.stencil_offset;
    *ssw = it->second.stencil_sw_mode;
    return 0;
}

// The refusal table groups by the reason with its numbers masked (addresses and values differ per draw).
// Equivalent to replacing /0x[0-9a-fA-F]+/ with "0x#" and then /\b[0-9]+\b/ with "#", without std::regex.
std::string Mask(const std::string& s) {
    auto hex = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };
    auto digit = [](char c) { return c >= '0' && c <= '9'; };
    auto word = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    std::string out;
    out.reserve(s.size() + 4);
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '0' && i + 2 < s.size() && s[i + 1] == 'x' && hex(s[i + 2])) {
            out += "0x#";
            i += 2;
            while (i < s.size() && hex(s[i])) i++;
        } else if (digit(s[i])) {
            size_t j = i + 1;
            while (j < s.size() && digit(s[j])) j++;
            if ((i == 0 || !word(s[i - 1])) && (j == s.size() || !word(s[j]))) {
                out += '#';
            } else {
                out.append(s, i, j - i);
            }
            i = j;
        } else {
            out += s[i++];
        }
    }
    return out;
}

// The shadow runs on the game's GPU thread: a frame that meets hundreds of new shaders would stall the game for
// seconds. Past the frame's budget (BCPS_SHADOW_BUDGET_MS, 0 = none) new compiles wait for a later looked-at frame;
// such draws are counted as deferred, not refused, and the module is not marked as failed.
bool OverBudget() {
    if (!g.budget_ms) return false;
    const double now_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g.call_t0).count();
    return g.frame.us + now_us > g.budget_ms * 1000.0;
}

bool BudgetSpent() { return g.budget_ms && g.frame.us >= g.budget_ms * 1000.0; }

// The draw at g.pos: looked at, or counted as unseen (and the window's end noted).
bool LookAt() {
    if (g.pos >= g.resume && !g.stopped && !BudgetSpent()) {
        return true;
    }
    if (!g.stopped && g.pos >= g.resume) {
        g.stopped = true;
        g.next_resume = g.pos;
    }
    g.frame_unseen++;
    g.total_unseen++;
    g.pos++;
    return false;
}

// ~/ab/d/off 40000000: levels finer than the game's MIN_LOD are laid out as before.
void UseMinLod(BcpsNativeImage& i) {
    if (i.sharp[1] & 0xf0000u && !i.written && !i.single_mip && !(bcps_native_live() & 0x40000000)) GcnUseMinLod(&i.tiling, i.sharp);
}

void ParseNativeMeta(const std::string& meta_text, const P4gMeta& meta, std::vector<BcpsNativeImage>& nimages,
                     std::vector<BcpsNativeSampler>& nsamplers, bool& ok, std::string& err) {
    ok = true;
    err.clear();
    nimages.clear();
    nsamplers.clear();
    std::map<int, GcnTiling> tilings;
    for (size_t pos = 0; pos < meta_text.size();) {
        const size_t nl = meta_text.find('\n', pos);
        const size_t end = nl == std::string::npos ? meta_text.size() : nl;
        if (end - pos >= 7 && meta_text.compare(pos, 7, "tiling ") == 0) {
            const std::string line = meta_text.substr(pos, end - pos);
            int slot = -1;
            GcnTiling tl{};
            if (const char* tw = GcnParseTiling(line.c_str(), &slot, &tl)) {
                ok = false;
                err = fmt::format("tiling line {}: {}", slot, tw);
                return;
            }
            tilings[slot] = tl;
        }
        pos = nl == std::string::npos ? meta_text.size() : nl + 1;
    }
    for (int bi = 0; ok && bi < meta.nbind; bi++) {
        const P4gMetaBind& b = meta.bind[bi];
        if (b.type == P4G_BIND_IMAGE) {
            if (!b.has_sharp || b.navail < 8 || !b.has_tiling || !b.has_size) {
                ok = false;
                err = fmt::format("image binding {}: incomplete meta", b.index);
                break;
            }
            const auto it = tilings.find(int(b.index));
            if (it == tilings.end()) {
                ok = false;
                err = fmt::format("image binding {}: no tiling line", b.index);
                break;
            }
            BcpsNativeImage ni{};
            ni.slot = int(b.index);
            ni.base = ((uint64_t)b.words[0] | (uint64_t)(b.words[1] & 0x3f) << 32) << 8;
            std::memcpy(ni.sharp, b.words, sizeof(ni.sharp));
            ni.tiling = it->second;
            ni.mip = b.mip;
            ni.single_mip = b.single_mip;
            ni.written = b.has_written && b.written;
            UseMinLod(ni);
            nimages.push_back(ni);
        } else if (b.type == P4G_BIND_SAMPLER) {
            if (!b.has_sharp || b.navail < 4) {
                ok = false;
                err = fmt::format("sampler binding {}: incomplete sharp", b.index);
                break;
            }
            BcpsNativeSampler ns{};
            ns.slot = int(b.index);
            std::memcpy(ns.sharp, b.words, sizeof(ns.sharp));
            nsamplers.push_back(ns);
        }
    }
}

void FillNativeMeta(const P4gMeta& meta, std::vector<BcpsNativeImage>& nimages,
                    std::vector<BcpsNativeSampler>& nsamplers, bool& ok, std::string& err) {
    ok = true;
    err.clear();
    nimages.clear();
    nsamplers.clear();
    for (int bi = 0; ok && bi < meta.nbind; bi++) {
        const P4gMetaBind& b = meta.bind[bi];
        if (b.type == P4G_BIND_IMAGE && b.tab) {
            BcpsNativeImage ni{};
            ni.slot = int(b.index);
            ni.tab = b.tab;
            nimages.push_back(ni);
        } else if (b.type == P4G_BIND_IMAGE) {
            if (!b.has_sharp || b.navail < 8 || !b.has_tiling || !b.has_size) {
                ok = false;
                err = fmt::format("image binding {}: incomplete meta", b.index);
                break;
            }
            BcpsNativeImage ni{};
            ni.slot = int(b.index);
            ni.base = ((uint64_t)b.words[0] | (uint64_t)(b.words[1] & 0x3f) << 32) << 8;
            std::memcpy(ni.sharp, b.words, sizeof(ni.sharp));
            ni.tiling = b.tiling;
            ni.mip = b.mip;
            ni.single_mip = b.single_mip;
            ni.written = b.has_written && b.written;
            UseMinLod(ni);
            nimages.push_back(ni);
        } else if (b.type == P4G_BIND_SAMPLER) {
            if (!b.has_sharp || b.navail < 4) {
                ok = false;
                err = fmt::format("sampler binding {}: incomplete sharp", b.index);
                break;
            }
            BcpsNativeSampler ns{};
            ns.slot = int(b.index);
            std::memcpy(ns.sharp, b.words, sizeof(ns.sharp));
            nsamplers.push_back(ns);
        }
    }
}

// The same bindings with other addresses: only the descriptors' words are written.
void FillNativeWords(const P4gMeta& meta, std::vector<BcpsNativeImage>& nimages, std::vector<BcpsNativeSampler>& nsamplers) {
    size_t ni = 0, ns = 0;
    for (int bi = 0; bi < meta.nbind; bi++) {
        const P4gMetaBind& b = meta.bind[bi];
        if (b.type == P4G_BIND_IMAGE) {
            BcpsNativeImage& i = nimages[ni++];
            i.base = ((uint64_t)b.words[0] | (uint64_t)(b.words[1] & 0x3f) << 32) << 8;
            std::memcpy(i.sharp, b.words, sizeof(i.sharp));
            i.tiling.first = b.tiling.first;
            UseMinLod(i);
        } else if (b.type == P4G_BIND_SAMPLER) {
            BcpsNativeSampler& s = nsamplers[ns++];
            std::memcpy(s.sharp, b.words, sizeof(s.sharp));
        }
    }
}

// Samplers whose border colour lies in the game's memory: word 3 names our copy of it. A table that is not there gives
// opaque black, as shadPS4 has it.
void ResolveBorders(BcpsNativeSampler* s, size_t n, uint64_t base, bool compute) {
    for (size_t i = 0; i < n; i++) {
        if (s[i].sharp[3] >> 30 != 3) continue;
        const uint64_t at = base + (s[i].sharp[3] & 0xfffu) * 16ull;
        uint32_t rgba[4];
        if (!base || !Readable(nullptr, at, 16)) {
            s[i].sharp[3] = 1u << 30;
            continue;
        }
        std::memcpy(rgba, reinterpret_cast<const void*>(uintptr_t(at)), 16);
        s[i].sharp[3] = bcps_native_border(rgba, compute);
    }
}

// A streamed texture: the game keeps the address space for all its levels and has memory for the small ones only. What is
// there is used, and the finest level present bounds the sampler (MIN_LOD). None present: no texture, reads give zero.
// A layout that says otherwise is left as it is and refused later.
bool CutImage(P4gMetaBind& b) {
    if (b.tab || b.written || !b.has_sharp || b.navail < 8 || !b.has_tiling || !b.has_size) return false;
    const u64 base = (u64(b.words[0]) | u64(b.words[1] & 0x3f) << 32) << 8;
    GcnTiling& t = b.tiling;
    if (!base || !b.tiling_size || Readable(nullptr, base, b.tiling_size)) return false;
    const u32 levels = std::min(t.levels, 16u);
    const u32 first = GcnFirstLevel(&t, base, Readable, nullptr);
    if (!first) return true;
    static std::atomic<int> told{0};
    if (told < 20 && told++ < 20)
        std::fprintf(stderr, "NATIVE-PART texture %#llx %ux%u: %u of %u levels are there\n", (unsigned long long)base, t.width,
                     t.height, levels - first, levels);
    if (first >= levels) {
        b.words[0] = 0;
        b.words[1] &= ~0x3fu;
        return true;
    }
    GcnCutLevels(&t, b.words, first);
    return true;
}

// A buffer the game names but has no memory behind (all of it, or its end) reads as zero there, as shadPS4 has it: the
// descriptor is cut to what is mapped. Games leave old or half-made descriptors in tables the shader hardly looks at.
bool CutMeta(P4gMeta& m) {
    bool cut = false;
    for (int i = 0; i < m.nbind; i++) {
        P4gMetaBind& b = m.bind[i];
        if (b.type == P4G_BIND_IMAGE) {
            cut |= CutImage(b);
            continue;
        }
        if (b.type != P4G_BIND_GUEST || !b.has_sharp || b.navail < 3) continue;
        const u64 base = b.words[0] | u64(b.words[1] & 0xFFF) << 32;
        const u32 stride = b.words[1] >> 16 & 0x3FFF;
        const u64 size = P4gVBytes(b.words);
        if (!size || (base && Readable(nullptr, base, size))) continue;
        cut = true;
        const u64 lo = ReadablePart(base, size);
        const u32 n = stride ? u32(lo / stride) : u32(lo & ~3ull);
        if (n) b.words[2] = n;
        else b.words[0] = b.words[1] = b.words[2] = 0;
    }
    return cut;
}

void RefreshModuleUd(Module& m, ModuleUd& u, bool match) {
    u.match = match;
    if (!match) {
        u.meta_ok = false;
        u.meta_p = nullptr;
        u.native_meta_ok = false;
        u.native_meta_err.clear();
        u.nimages.clear();
        u.nsamplers.clear();
        return;
    }
    const auto flat = m.prog->Flat();
    const u64 gen = MapsGen();
    if (u.refreshed && (!u.cut || (gen && gen == u.cut_gen)) && u.meta_ok && u.flat_ver == m.prog->FlatVer()) return;
    u.flat_ver = m.prog->FlatVer();
    u.flat = flat;
    if (ShadowValidate() && u.flat.size() > 16) {
        const size_t tail = u.flat.size() - 16;
        size_t       cap  = 16;
        while (cap < tail * 2 + 1) cap *= 2;
        u.flat_keys.assign(cap, 0);
        u.flat_counts.assign(cap, 0);
        u.flat_hash_mask = (u32)(cap - 1);
        for (size_t k = 16; k < u.flat.size(); k++) {
            const u32 w = u.flat[k];
            u32       h = WordHash(w) & u.flat_hash_mask;
            while (u.flat_counts[h] && u.flat_keys[h] != w) h = (h + 1) & u.flat_hash_mask;
            if (!u.flat_counts[h]) u.flat_keys[h] = w;
            u.flat_counts[h]++;
        }
    }
    if (u.cut) m.prog->ForgetMeta();
    u.cut_gen = gen;
    u.meta_ok = m.prog->UpdateMeta();
    u.meta_p = u.meta_ok ? m.prog->MetaCache() : nullptr;
    u.cut = u.meta_ok && CutMeta(const_cast<P4gMeta&>(*u.meta_p));
    if (g.meta_text) u.meta_text = m.prog->Meta();
    if (u.meta_ok) {
        const u64 layout = m.prog->MetaLayout();
        if (!u.cut && u.native_meta_ok && u.layout == layout) FillNativeWords(*u.meta_p, u.nimages, u.nsamplers);
        else FillNativeMeta(*u.meta_p, u.nimages, u.nsamplers, u.native_meta_ok, u.native_meta_err);
        u.layout = u.cut ? 0 : layout;
    }
    u.refreshed = true;
}

// shadPS4 walked the same SRT program a moment ago; its result serves instead of a second walk, and it is the only
// right one on the builder thread, where guest memory may already hold a later draw's tables.
// BCPS_NATIVE_GIVEN_FLAT=1/0 (default: with the builder).
bool UseGivenFlat() {
    static const bool on = [] {
        const char *e = std::getenv("BCPS_NATIVE_GIVEN_FLAT"), *w = std::getenv("BCPS_NATIVE_BUILDER");
        return e && *e ? *e == '1' : w && *w == '1';
    }();
    return on;
}
std::span<const u32> GivenFlat(const BcpsStage& s) {
    return UseGivenFlat() && s.flat ? std::span<const u32>(s.flat, s.nflat) : std::span<const u32>{};
}

// Module of `prog` for user data `ud`: one shadPS4 would reuse (StageSpecialization equal), else a new
// compile. `make` is called only on a miss.
// FindModule: only if there is one.
Module* FindModule(Program& prog, std::span<const u32> ud, std::span<const u32> flat, ModuleUd** out_ud) {
    // Re-run Rebind (and the SRT walk) for every draw: guest memory reached through the user data's
    // pointers can change while the user data words stay identical (the title rotates vertex-buffer
    // addresses under one VS/PS pair). Validate the specialization and refresh the meta each time.
    for (size_t mi = 0; mi < prog.modules.size(); mi++) {
        auto& m = prog.modules[mi];
        Module* raw = m.get();
        ModuleUd& mu = m->ud;
        mu.nud = u32(ud.size());
        std::copy(ud.begin(), ud.end(), mu.ud.begin());
        const bool match = m->prog->Rebind(ud, flat);
        RefreshModuleUd(*m, mu, match);
        if (match) {
            // Draws tend to repeat the same specialization: keep the matched module first so the
            // next draw does not re-walk SRTs for the other variants of this program.
            if (mi) std::rotate(prog.modules.begin(), prog.modules.begin() + mi, prog.modules.begin() + mi + 1);
            *out_ud = &mu;
            return raw;
        }
    }
    return nullptr;
}
template <typename MakeParams>
Module* GetModule(Program& prog, std::span<const u32> ud, std::span<const u32> flat, bool is_ps, bool is_cs, int& compiles,
                  std::string& why, ModuleUd** out_ud, MakeParams&& make) {
    if (!prog.failed.empty()) {
        why = prog.failed;
        return nullptr;
    }
    try {
        if (Module* const m = FindModule(prog, ud, flat, out_ud)) return m;
        if (OverBudget()) {
            g.deferred = true;
            why = "deferred";
            return nullptr;
        }
        auto m = std::make_unique<Module>();
        m->is_ps = is_ps;
        m->is_cs = is_cs;
        m->prog = CompileShared(make(), flat);
        compiles++;
        Module* raw = m.get();
        raw->ud.nud = u32(ud.size());
        std::copy(ud.begin(), ud.end(), raw->ud.ud.begin());
        RefreshModuleUd(*raw, raw->ud, true);
        prog.modules.push_back(std::move(m));
        *out_ud = &raw->ud;
        return raw;
    } catch (const Ps4Proto::Error& e) {
        why = e.what();
        if (prog.modules.empty()) {
            prog.failed = why;
        }
        return nullptr;
    }
}

// The compile server (bcps_aco_server.c): ACO calls abort() on an instruction it cannot select, so compiles run in
// a separate program started with posix_spawn. Not fork(): a forked child of the game inherits shadPS4's signal
// handlers, which catch the abort and never return; the game's GPU thread then waited for it forever (first game
// session). A socket, not pipes: a write to a dead server must give EPIPE, not SIGPIPE to the game.
std::string ServerEnded(AcoServer& s, bool kill_it) {
    if (s.fd >= 0) close(s.fd);
    s.fd = -1;
    std::string why = "ps4_aco server ended";
    if (s.pid > 0) {
        if (kill_it) kill(s.pid, SIGKILL);
        int status = 0;
        pid_t r;
        while ((r = waitpid(s.pid, &status, 0)) < 0 && errno == EINTR) {
        }
        if (r == s.pid && WIFSIGNALED(status) && !kill_it) {
            why = fmt::format("ps4_aco crashed (signal {})", WTERMSIG(status));
        } else if (r == s.pid && WIFEXITED(status)) {
            why = fmt::format("ps4_aco server exited ({})", WEXITSTATUS(status));
        }
    }
    s.pid = -1;
    std::fprintf(stderr, "ACO-SERVER ended: %s\n", why.c_str()); // the next compile pays for a new one
    return why;
}

bool StartServer(AcoServer& s, std::string& why) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv)) {
        why = fmt::format("socketpair: {}", std::strerror(errno));
        return false;
    }
    posix_spawn_file_actions_t fa;
    posix_spawnattr_t attr;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, sv[1], 0); // dup2 drops CLOEXEC on the copies
    posix_spawn_file_actions_adddup2(&fa, sv[1], 1);
    posix_spawnattr_init(&attr);
    sigset_t none, all;
    sigemptyset(&none);
    sigfillset(&all);
    posix_spawnattr_setsigmask(&attr, &none);   // the game's thread may block signals
    posix_spawnattr_setsigdefault(&attr, &all); // and may ignore some
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
    char* argv[] = {const_cast<char*>(g.server.c_str()), const_cast<char*>(g.aco_path.c_str()), nullptr};
    const int e = posix_spawn(&s.pid, g.server.c_str(), &fa, &attr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&attr);
    close(sv[1]);
    if (e) {
        close(sv[0]);
        s.pid = -1;
        why = fmt::format("cannot start {}: {}", g.server, std::strerror(e));
        return false;
    }
    s.fd = sv[0];
    static std::atomic<unsigned> starts;
    g_main.server_starts = ++starts;
    std::fprintf(stderr, "ACO-SERVER start %u\n", starts.load());
    return true;
}

bool SendAll(int fd, const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    while (n) {
        const ssize_t r = send(fd, c, n, MSG_NOSIGNAL);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        c += r;
        n -= size_t(r);
    }
    return true;
}

// 1: all read; 0: the server closed; -1: timeout or error.
int RecvAll(int fd, void* p, size_t n, std::chrono::steady_clock::time_point deadline) {
    char* c = static_cast<char*>(p);
    while (n) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) return -1;
        pollfd pfd{fd, POLLIN, 0};
        const int pr = poll(&pfd, 1, int(std::min<long long>(left, 1000)));
        if (pr < 0 && errno == EINTR) continue;
        if (pr < 0) return -1;
        if (pr == 0) continue;
        const ssize_t r = recv(fd, c, n, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) return -1;
        if (r == 0) return 0;
        c += r;
        n -= size_t(r);
    }
    return 1;
}

constexpr u32 kMagic = 0x31434142u; // "BAC1"

// The chip query's bytes from the compile server (synchronous; at open, before any compile).
bool ChipFromServer(std::string& info, std::string& why) {
    AcoServer& s = g_main.aco_server;
    if (s.fd < 0 && !StartServer(s, why)) return false;
    u32 hdr[4] = {kMagic, 0, 0, 0};
    std::memcpy(&hdr[3], "chip", 4);
    if (!SendAll(s.fd, hdr, sizeof(hdr))) {
        why = ServerEnded(s, false);
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(g.aco_timeout_ms);
    u32 rep[3];
    int r = RecvAll(s.fd, rep, sizeof(rep), deadline);
    if (r == 1 && (rep[0] != kMagic || !rep[1] || !rep[2])) {
        why = "the server could not query the GPU";
        return false;
    }
    if (r == 1) {
        info.resize(rep[2]);
        r = RecvAll(s.fd, info.data(), rep[2], deadline);
    }
    if (r != 1) {
        why = ServerEnded(s, r < 0);
        return false;
    }
    return true;
}

// ACO's gfx10 code and ABI text depend on the SPIR-V, the stage, the PS colour format and ps4_aco itself. A small
// disk cache under BCPS_SHADER_CACHE (default ~/Projects/BCPS/shader-cache) keeps them across game restarts; a bad
// or missing file is just a miss, never a failure. The key does not cover ps4_aco's own code: bump
// kAcoCacheVersion whenever a ps4_aco change alters compiled binaries (check_compile.sh shows DIFF lines), so the
// old entries miss instead of being used. 2: the RADV-parity FS passes (7195020). 3: compiled code bytes next
// to the ABI text, for native submission.
struct AcoCacheHeader {
    u32 magic, version, stage, col_format, spv_dwords, txt_len, code_dwords, hash_lo, hash_hi;
};
constexpr u32 kAcoCacheMagic = 0x4f434142u; // "BACO"
constexpr u32 kAcoCacheVersion = 8; // 4: HS threadgroups of more than one wave; 5: register reads relative to M0 by v_movrels;
                                    // 7: group memory of shaders that see it as words and qwords (its size was 0)
                                    // 8: the barrier between the vertex and the geometry half of a merged stage
constexpr u32 kAcoCacheMaxWords = 1u << 20; // 4 MB of text/code each

u32 StageId(const char* stage) { return u32(stage[0]) | u32(stage[1]) << 8 | (std::strcmp(stage, "psms") ? 0 : 1u << 17); }

u64 AcoCacheHash(const std::vector<u32>& spv, const char* stage, unsigned col_format) {
    u64 h = 1469598103934665603ull;
    auto mix = [&](u32 x) {
        h ^= x;
        h *= 1099511628211ull;
    };
    for (u32 x : spv) mix(x);
    mix(StageId(stage));
    mix(col_format);
    return h;
}

std::string AcoCachePath(const std::vector<u32>& spv, const char* stage, unsigned col_format, u64* hash_out) {
    if (g.cache_dir.empty()) return {};
    const u64 h = AcoCacheHash(spv, stage, col_format);
    if (hash_out) *hash_out = h;
    return g.cache_dir + "/" + fmt::format("{:016x}.aco", h);
}

// New shaders go to the disk by a thread of their own ("BCPS:Cache"): a builder that wrote them itself stood for a second while the game's files kept the disk busy.
// Until a file is there it is read from here.
struct CacheWrite {
    std::string path;
    std::vector<char> bytes;
};
std::mutex& g_cache_mu = *new std::mutex; // never destroyed: the thread still waits on them when the process ends
std::condition_variable& g_cache_cv = *new std::condition_variable;
std::deque<std::shared_ptr<CacheWrite>>& g_cache_queue = *new std::deque<std::shared_ptr<CacheWrite>>;
bool g_cache_thread;

void CacheWriter() {
    pthread_setname_np(pthread_self(), "BCPS:Cache");
    std::error_code ec;
    std::filesystem::create_directories(g.cache_dir, ec);
    std::unique_lock lk{g_cache_mu};
    for (;;) {
        g_cache_cv.wait(lk, [] { return !g_cache_queue.empty(); });
        const std::shared_ptr<CacheWrite> w = g_cache_queue.front(); // stays in the queue, for the readers, until the file has its name
        lk.unlock();
        const std::string tmp = w->path + fmt::format(".tmp.{}", (long)gettid());
        FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f && std::fwrite(w->bytes.data(), 1, w->bytes.size(), f) == w->bytes.size();
        if (f) ok = std::fclose(f) == 0 && ok;
        if (f && (!ok || std::rename(tmp.c_str(), w->path.c_str()) != 0)) std::remove(tmp.c_str());
        lk.lock();
        g_cache_queue.pop_front();
    }
}

bool LoadAcoCache(const std::vector<u32>& spv, const char* stage, unsigned col_format, std::string& txt,
                  std::vector<u32>& code) {
    u64 hash = 0;
    const std::string path = AcoCachePath(spv, stage, col_format, &hash);
    if (path.empty()) return false;
    std::shared_ptr<CacheWrite> w;
    {
        std::scoped_lock lk{g_cache_mu};
        for (const auto& q : g_cache_queue)
            if (q->path == path) w = q;
    }
    FILE* f = w ? nullptr : std::fopen(path.c_str(), "rb");
    if (!w && !f) return false;
    size_t at = 0;
    const auto read = [&](void* to, size_t n) {
        if (f) return std::fread(to, 1, n, f) == n;
        if (w->bytes.size() - at < n) return false;
        std::memcpy(to, w->bytes.data() + at, n);
        at += n;
        return true;
    };
    AcoCacheHeader h{};
    bool ok = read(&h, sizeof(h)) && h.magic == kAcoCacheMagic && h.version == kAcoCacheVersion &&
              h.stage == StageId(stage) && h.col_format == col_format &&
              h.spv_dwords == spv.size() && h.txt_len <= kAcoCacheMaxWords && h.code_dwords <= kAcoCacheMaxWords &&
              h.hash_lo == u32(hash) && h.hash_hi == u32(hash >> 32);
    if (ok) {
        txt.resize(h.txt_len);
        ok = h.txt_len == 0 || read(txt.data(), h.txt_len);
    }
    if (ok) {
        code.resize(h.code_dwords);
        ok = h.code_dwords == 0 || read(code.data(), size_t(h.code_dwords) * 4);
    }
    if (f) std::fclose(f);
    if (!ok) {
        txt.clear();
        code.clear();
    }
    return ok;
}

void SaveAcoCache(const std::vector<u32>& spv, const char* stage, unsigned col_format, const std::string& txt,
                  const std::vector<u32>& code) {
    u64 hash = 0;
    auto w = std::make_shared<CacheWrite>();
    w->path = AcoCachePath(spv, stage, col_format, &hash);
    if (w->path.empty() || txt.size() > (1u << 20) || code.size() > kAcoCacheMaxWords) return;
    const AcoCacheHeader h{kAcoCacheMagic, kAcoCacheVersion, StageId(stage), col_format,
                           u32(spv.size()), u32(txt.size()), u32(code.size()), u32(hash), u32(hash >> 32)};
    const auto add = [&](const void* from, size_t n) { w->bytes.insert(w->bytes.end(), (const char*)from, (const char*)from + n); };
    w->bytes.reserve(sizeof(h) + txt.size() + code.size() * 4);
    add(&h, sizeof(h));
    add(txt.data(), txt.size());
    add(code.data(), code.size() * 4);
    std::scoped_lock lk{g_cache_mu};
    g_cache_queue.push_back(std::move(w));
    if (!g_cache_thread) std::thread(CacheWriter).detach(), g_cache_thread = true;
    g_cache_cv.notify_one();
}

// Every builder has a compile server of its own, so the new shaders of a frame compile side by side; but one shader
// compiles once: whoever needs one that is being made waits and takes it from the disk cache.
std::mutex g_aco_mu;
std::condition_variable g_aco_cv;
std::vector<u64> g_aco_busy;
struct AcoTurn {
    u64 key;
    explicit AcoTurn(u64 k) : key(k) {
        std::unique_lock lk(g_aco_mu);
        g_aco_cv.wait(lk, [&] { return std::find(g_aco_busy.begin(), g_aco_busy.end(), key) == g_aco_busy.end(); });
        g_aco_busy.push_back(key);
    }
    ~AcoTurn() {
        {
            std::lock_guard lk(g_aco_mu);
            g_aco_busy.erase(std::find(g_aco_busy.begin(), g_aco_busy.end(), key));
        }
        g_aco_cv.notify_all();
    }
    static bool Busy(u64 key) {
        std::lock_guard lk(g_aco_mu);
        return std::find(g_aco_busy.begin(), g_aco_busy.end(), key) != g_aco_busy.end();
    }
};

// One ps4_aco compile: the ABI text and gfx10 code, or why not.
bool AcoCompile(const std::vector<u32>& spv, const char* stage, unsigned col_format, std::string& txt,
                std::vector<u32>& code, std::string& why) {
    const double t0 = bcps_native_now_us();
    const AcoTurn turn(AcoCacheHash(spv, stage, col_format));
    const double t1 = bcps_native_now_us();
    struct Report {
        const char* stage;
        size_t size;
        double t0, t1;
        ~Report() { SlowCompile("aco", stage, size, t0, t1, bcps_native_now_us()); }
    } report{stage, spv.size(), t0, t1};
    if (g.inproc) { // BCPS_SHADOW_INPROC=1: for debugging outside the game only
        ps4aco_out out{};
        char err[512] = "";
        if (g.aco_compile(spv.data(), spv.size(), stage, col_format, &out, err, sizeof(err))) {
            why = err;
            return false;
        }
        txt = out.txt;
        if (out.code && out.code_dw) code.assign(out.code, out.code + out.code_dw);
        g.aco_free(&out);
        return true;
    }
    if (LoadAcoCache(spv, stage, col_format, txt, code)) return true; // another builder made it while we waited
    AcoServer& s = g.aco_server;
    if (s.fd < 0 && !StartServer(s, why)) {
        return false;
    }
    u32 hdr[4] = {kMagic, u32(spv.size()), col_format, 0};
    std::memcpy(&hdr[3], stage, std::min<size_t>(std::strlen(stage), 4));
    if (!SendAll(s.fd, hdr, sizeof(hdr)) || !SendAll(s.fd, spv.data(), spv.size() * 4)) {
        why = ServerEnded(s, false);
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(g.aco_timeout_ms);
    u32 rep[4];
    int r = RecvAll(s.fd, rep, sizeof(rep), deadline);
    if (r == 1 && (rep[0] != kMagic || rep[2] > kAcoCacheMaxWords || rep[3] > kAcoCacheMaxWords)) r = -1;
    std::string body;
    if (r == 1) {
        body.resize(rep[2]);
        r = rep[2] ? RecvAll(s.fd, body.data(), rep[2], deadline) : 1;
    }
    if (r == 1 && rep[1] && rep[3]) {
        code.resize(rep[3]);
        r = RecvAll(s.fd, code.data(), rep[3] * 4, deadline);
    }
    if (r != 1) {
        const bool timeout = r < 0;
        why = ServerEnded(s, timeout);
        if (timeout) why = fmt::format("ps4_aco took over {} ms (server killed)", g.aco_timeout_ms);
        return false;
    }
    if (!rep[1]) {
        why = body;
        return false;
    }
    txt = std::move(body);
    SaveAcoCache(spv, stage, col_format, txt, code); // before the next builder that needs it goes on
    return true;
}

void ParseComputeOwn(const std::string& text, ComputeOwn& o, std::string& why) {
    o = ComputeOwn{};
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        unsigned a = 0, b = 0, c = 0;
        char s[32] = {};
        if (std::sscanf(line.c_str(), "abi %31s", s) == 1) o.abi = s;
        else if (std::sscanf(line.c_str(), "slot %u", &a) == 1) o.slot = a;
        else if (std::sscanf(line.c_str(), "push_offset %u", &a) == 1) o.push_offset = a;
        else if (std::sscanf(line.c_str(), "user_sgprs %u", &a) == 1) o.user_sgprs = a;
        else if (std::sscanf(line.c_str(), "table_sgpr %u", &a) == 1) o.table_sgpr = a;
        else if (std::sscanf(line.c_str(), "workgroup_id %u", &a) == 1) o.workgroup_id = a;
        else if (std::sscanf(line.c_str(), "tg_size %u", &a) == 1) o.tg_size = a;
        else if (std::sscanf(line.c_str(), "rsrc1 %x", &a) == 1) o.rsrc1 = a;
        else if (std::sscanf(line.c_str(), "rsrc2 %x", &a) == 1) o.rsrc2 = a;
        else if (std::sscanf(line.c_str(), "rsrc3 %x", &a) == 1) o.rsrc3 = a;
        else if (std::sscanf(line.c_str(), "resource_limits %x", &a) == 1) o.resource_limits = a;
        else if (std::sscanf(line.c_str(), "num_thread %i %i %i", (int*)&a, (int*)&b, (int*)&c) == 3) {
            o.num_thread[0] = a;
            o.num_thread[1] = b;
            o.num_thread[2] = c;
        } else if (std::sscanf(line.c_str(), "wave_size %u", &a) == 1) o.wave_size = a;
        else if (std::sscanf(line.c_str(), "lds_size %u", &a) == 1) o.lds_size = a;
        else if (std::sscanf(line.c_str(), "scratch_bytes_per_wave %u", &a) == 1) o.scratch = a;
        else if (std::sscanf(line.c_str(), "num_sgprs %u", &a) == 1) o.num_sgprs = a;
        else if (std::sscanf(line.c_str(), "num_vgprs %u", &a) == 1) o.num_vgprs = a;
    }
    if (o.abi != "ps4n-v2") {
        why = "compute shader ABI is '" + (o.abi.empty() ? std::string("missing") : o.abi) + "' (ps4n-v2 required)";
        return;
    }
    o.ok = true;
}

void AcoFinish(Module* m, bool ok, std::string text, std::vector<u32> code = {}) {
    m->aco_done = true;
    m->aco_queued = false;
    if (ok) {
        m->txt = std::move(text);
        m->code = std::move(code);
        if (m->is_cs) {
            m->cs_err.clear();
            ParseComputeOwn(m->txt, m->cs_own, m->cs_err);
        } else {
            std::string tmp = m->txt; // p4g_kv_parse changes the text in place
            P4gKv kv{};
            p4g_kv_parse(tmp.data(), &kv);
            char err[256] = "";
            if (p4g_own_parse(&kv, m->is_ps, m->is_ps ? "ps" : "vs", &m->own, err, sizeof(err))) {
                m->own_err = err;
            }
            p4g_kv_free(&kv);
        }
        if (!m->aco_cache_loaded) {
            SaveAcoCache(m->prog->Spv(), m->is_cs ? "cs" : m->is_ps ? m->ps_stage : "vs", m->aco_col_format, m->txt,
                         m->code);
        }
    } else {
        m->code.clear();
        m->aco_err = text.empty() ? "ps4_aco failed" : std::move(text);
    }
}

void InflightDone(bool ok, std::string text, std::vector<u32> code = {}) {
    AcoFinish(g.inflight, ok, std::move(text), std::move(code));
    g.inflight = nullptr;
    g.rx.clear();
}

// Moves the asynchronous compiles on without waiting: collects a finished reply, sends the next request.
void Pump() {
    AcoServer& s = g_main.aco_server;
    for (;;) {
        if (g.inflight) {
            for (;;) {
                char buf[65536];
                const ssize_t r = recv(s.fd, buf, sizeof(buf), MSG_DONTWAIT);
                if (r > 0) {
                    g.rx.append(buf, size_t(r));
                    continue;
                }
                if (r < 0 && errno == EINTR) continue;
                if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                InflightDone(false, ServerEnded(s, r < 0)); // r == 0: the server died (crashed) or exited
                break;
            }
            if (g.inflight && g.rx.size() >= 16) {
                u32 rep[4];
                std::memcpy(rep, g.rx.data(), sizeof(rep));
                if (rep[0] != kMagic || rep[2] > kAcoCacheMaxWords || rep[3] > kAcoCacheMaxWords) {
                    ServerEnded(s, true);
                    InflightDone(false, "ps4_aco server: bad reply");
                } else if (g.rx.size() >= 16 + size_t(rep[2]) + (rep[1] ? size_t(rep[3]) * 4 : 0)) {
                    std::string text = g.rx.substr(16, rep[2]);
                    std::vector<u32> code;
                    if (rep[1] && rep[3]) {
                        code.resize(rep[3]);
                        std::memcpy(code.data(), g.rx.data() + 16 + rep[2], size_t(rep[3]) * 4);
                    }
                    InflightDone(rep[1] != 0, std::move(text), std::move(code));
                }
            }
            if (g.inflight) {
                if (std::chrono::steady_clock::now() - g.inflight_t0 <= std::chrono::milliseconds(g.aco_timeout_ms)) {
                    return; // still compiling
                }
                ServerEnded(s, true);
                InflightDone(false, fmt::format("ps4_aco took over {} ms (server killed)", g.aco_timeout_ms));
            }
        }
        if (g.aco_queue.empty()) {
            return;
        }
        const State::Job j = g.aco_queue.front();
        g.aco_queue.pop_front();
        std::string why;
        if (s.fd < 0 && !StartServer(s, why)) {
            AcoFinish(j.m, false, why);
            continue;
        }
        const auto& spv = j.m->prog->Spv();
        u32 hdr[4] = {kMagic, u32(spv.size()), j.col_format, 0};
        std::memcpy(&hdr[3], j.stage.data(), std::min<size_t>(j.stage.size(), 4));
        if (!SendAll(s.fd, hdr, sizeof(hdr)) || !SendAll(s.fd, spv.data(), spv.size() * 4)) {
            AcoFinish(j.m, false, ServerEnded(s, false));
            continue;
        }
        g.inflight = j.m;
        g.inflight_t0 = std::chrono::steady_clock::now();
        g.rx.clear();
        return; // one compile at a time; a later Pump collects it
    }
}

// Minimal valid fragment SPIR-V: void main(), no inputs, no outputs, no descriptor bindings. ACO compiles it
// with COL_FORMAT 0 into a no-op pixel shader. Hand-assembled so the library does not need spirv-as at runtime.
static constexpr u32 kNullPsSpv[] = {
    0x07230203u, 0x00010000u, 0x00000000u, 0x00000005u, 0x00000000u, // header: bound 5, schema 0
    0x00020011u, 0x00000001u, // OpCapability Shader
    0x0003000eu, 0x00000000u, 0x00000001u, // OpMemoryModel Logical GLSL450
    0x0005000fu, 0x00000004u, 0x00000003u, 0x6e69616du, 0x00000000u, // OpEntryPoint Fragment %3 "main"
    0x00030010u, 0x00000003u, 0x00000007u, // OpExecutionMode %3 OriginUpperLeft
    0x00020013u, 0x00000001u, // OpTypeVoid %1
    0x00030021u, 0x00000002u, 0x00000001u, // OpTypeFunction %2 %1
    0x00050036u, 0x00000001u, 0x00000003u, 0x00000000u, 0x00000002u, // OpFunction %1 %3 None %2
    0x000200f8u, 0x00000004u, // OpLabel %4
    0x000100fdu, // OpReturn
    0x00010038u, // OpFunctionEnd
};

bool GetNullPs(std::string& why) {
    if (g.null_ps.tried) {
        if (!g.null_ps.ok) why = g.null_ps.err;
        return g.null_ps.ok;
    }
    g.null_ps.tried = true;
    const std::vector<u32> spv(std::begin(kNullPsSpv), std::end(kNullPsSpv));
    std::string txt;
    std::vector<u32> code;
    std::string err;
    bool ok = LoadAcoCache(spv, "ps", 0, txt, code);
    if (!ok) {
        ok = AcoCompile(spv, "ps", 0, txt, code, err);
        if (ok) SaveAcoCache(spv, "ps", 0, txt, code);
    }
    if (!ok) {
        g.null_ps.err = "null PS ACO: " + (err.empty() ? std::string("compile failed") : err);
        why = g.null_ps.err;
        return false;
    }
    std::string tmp = txt;
    P4gKv kv{};
    p4g_kv_parse(tmp.data(), &kv);
    char perr[256] = "";
    if (p4g_own_parse(&kv, true, "null-ps", &g.null_ps.own, perr, sizeof(perr))) {
        p4g_kv_free(&kv);
        g.null_ps.err = std::string("null PS own: ") + perr;
        why = g.null_ps.err;
        return false;
    }
    p4g_kv_free(&kv);
    if (g.null_ps.own.col_format != 0) {
        g.null_ps.err = fmt::format("null PS compiled with col_format {:#x}", g.null_ps.own.col_format);
        why = g.null_ps.err;
        return false;
    }
    g.null_ps.meta = P4gMeta{};
    g.null_ps.code = std::move(code);
    g.null_ps.ok = true;
    return true;
}

// What ps4_aco calls the PS: with several samples per pixel the places it interpolates at differ.
const char* PsStage(u32 num_samples) { return num_samples > 1 ? "psms" : "ps"; }

void AcoLook(Module* m, const char* stage, unsigned col_format) {
    if (!m->aco_cache_checked) {
        m->aco_cache_checked = true;
        if (m->is_ps) m->ps_stage = stage;
        m->aco_col_format = col_format;
        std::string cached_txt;
        std::vector<u32> cached_code;
        if (LoadAcoCache(m->prog->Spv(), stage, col_format, cached_txt, cached_code)) {
            m->aco_cache_loaded = true;
            g.cache_hits++;
            AcoFinish(m, true, std::move(cached_txt), std::move(cached_code));
        } else {
            g.cache_misses++;
        }
    }
}
void AheadAco(const Module* m, const char* stage, unsigned col_format); // bcps_builder.h
// The second half of a new vertex shader's compile goes to a helper while this thread translates the pixel shader: one
// after the other a new pair took 60 to 90 ms, and the frame waits for the slowest pair.
void AcoSoon(Module* m, const char* stage, unsigned col_format) {
    if (m->aco_done || m->aco_cache_checked || g.inproc || g.aco_async) return;
    AcoLook(m, stage, col_format);
    if (!m->aco_done) AheadAco(m, stage, col_format);
}

bool Aco(Module* m, const char* stage, unsigned col_format, std::string& why) {
    AcoLook(m, stage, col_format);
    if (!m->aco_done && (g.inproc || !g.aco_async)) { // synchronous (shadow_replay, debugging)
        if (OverBudget()) {
            g.deferred = true;
            why = "deferred";
            return false;
        }
        std::string txt, err;
        std::vector<u32> code;
        const bool ok = AcoCompile(m->prog->Spv(), stage, col_format, txt, code, err);
        if (ok && !g.inproc) m->aco_cache_loaded = true; // it is in the cache already
        AcoFinish(m, ok, ok ? std::move(txt) : std::move(err), ok ? std::move(code) : std::vector<u32>{});
    }
    if (!m->aco_done) {
        if (!m->aco_queued) {
            m->aco_queued = true;
            g.aco_queue.push_back({m, stage, col_format});
            Pump();
        }
        if (!m->aco_done) {
            g.deferred = true;
            why = "deferred";
            return false;
        }
    }
    why = m->aco_err;
    return why.empty();
}

// shadPS4's flat buffer against ours. Past the title's user registers shadPS4 copies whatever the array holds;
// the shader never reads those words from the flat buffer (as ps4_run's replay check). Ours can be longer: our
// VS also reads the vertex buffers' V#s through it (shadPS4 binds them as Vulkan vertex buffers instead), and
// the walk appends those; the words both have must agree.
bool FlatDiffers(const BcpsStage& s, const ModuleUd& mu, const char* st, std::string& note) {
    if (!s.flat) {
        return false;
    }
    const auto& ours = mu.flat;
    if (s.nflat > ours.size()) {
        note += fmt::format("{}: flat buffer {} dwords, shadPS4's {}; ", st, ours.size(), s.nflat);
        return true;
    }
    for (u32 k = 0; k < std::min<u32>(s.nflat, 16); k++) {
        if (k < s.user_regs && s.flat[k] != ours[k]) {
            note += fmt::format("{}: user data {} ours {:#x}, shadPS4's {:#x}; ", st, k, ours[k], s.flat[k]);
            return true;
        }
    }
    // Past the user data the order can differ too (the walk visits our extra pointers first): every word of
    // shadPS4's must be among ours, with multiplicity. Ours is a cached hash multiset; theirs is counted in a
    // generation-stamped scratch table, so a draw does no sorting or allocation.
    if (s.nflat > 16) {
        u32 need = 16;
        while (need < s.nflat * 2 + 1) need <<= 1;
        if (g.flat_seen.size() < need) {
            g.flat_seen.assign(need, FlatSeen{0, 0, 0});
            g.flat_seen_gen = 1;
        } else if (++g.flat_seen_gen == 0) {
            for (auto& e : g.flat_seen) e.gen = 0;
            g.flat_seen_gen = 1;
        }
        const u32 gen = g.flat_seen_gen, smask = (u32)g.flat_seen.size() - 1;
        for (u32 k = 16; k < s.nflat; k++) {
            const u32 w = s.flat[k];
            u32       h = WordHash(w) & mu.flat_hash_mask;
            while (mu.flat_counts[h] && mu.flat_keys[h] != w) h = (h + 1) & mu.flat_hash_mask;
            const u32 oc = mu.flat_counts[h];
            if (!oc) {
                note += fmt::format("{}: shadPS4's flat words are not all among ours ({} vs {} dwords); ", st,
                                    ours.size(), s.nflat);
                return true;
            }
            u32 sh = WordHash(w) & smask;
            while (g.flat_seen[sh].gen == gen && g.flat_seen[sh].key != w) sh = (sh + 1) & smask;
            if (g.flat_seen[sh].gen != gen) {
                g.flat_seen[sh] = FlatSeen{w, 1, gen};
            } else if (++g.flat_seen[sh].count > oc) {
                note += fmt::format("{}: shadPS4's flat words are not all among ours ({} vs {} dwords); ", st,
                                    ours.size(), s.nflat);
                return true;
            }
        }
    }
    return false;
}

// --- tessellation pipeline compile (LS, merged LS+HS, ES/TES, PS) ---
constexpr u32 kMagicTess = 0x32434142u; // "BAC2"

u64 TessOptHash(const char* stage, const ps4aco_tess_opts& o, unsigned col) {
    u64 h = 1469598103934665603ull;
    auto mix = [&](u64 x) {
        for (int k = 0; k < 8; k++) {
            h ^= (x >> (k * 8)) & 0xff;
            h *= 1099511628211ull;
        }
    };
    mix(StageId(stage));
    mix(u64(o.tes_inputs_read));
    mix(u64(o.tes_patch_inputs_read));
    mix(o.in_cp);
    mix(o.out_cp);
    mix(o.prim_mode);
    mix(o.num_patches);
    mix(o.mem_stride);
    mix(o.patch_data_offset);
    mix(o.tes_reads_tf);
    mix(col);
    return h;
}

// The disk cache key also covers the second SPIR-V of a merged LS+HS compile.
u32 TessCacheTag(const std::vector<u32>& spv, const std::vector<u32>& spv_hs, const char* stage,
                 const ps4aco_tess_opts& o, unsigned col) {
    u64 h = TessOptHash(stage, o, col);
    auto mix = [&](u32 x) {
        h ^= x;
        h *= 1099511628211ull;
    };
    mix(u32(spv.size()));
    mix(u32(spv_hs.size()));
    for (u32 x : spv_hs) mix(x);
    return u32(h ^ (h >> 32));
}

bool AcoCompileTessRaw(const std::vector<u32>& spv, const std::vector<u32>& spv_hs, const char* stage,
                       const ps4aco_tess_opts& o, std::string& txt, std::vector<u32>& code, std::string& why) {
    const double t0 = bcps_native_now_us();
    const double t1 = bcps_native_now_us();
    struct Report {
        const char* stage;
        size_t size;
        double t0, t1;
        ~Report() { SlowCompile("aco-tess", stage, size, t0, t1, bcps_native_now_us()); }
    } report{stage, spv.size(), t0, t1};
    if (g.inproc) {
        ps4aco_out out{};
        char err[512] = "";
        const u32* hspv = spv_hs.empty() ? nullptr : spv_hs.data();
        if (g.aco_compile_tess(spv.data(), spv.size(), hspv, spv_hs.size(), stage, &o, &out, err, sizeof(err))) {
            why = err;
            return false;
        }
        txt = out.txt ? out.txt : "";
        if (out.code && out.code_dw) code.assign(out.code, out.code + out.code_dw);
        g.aco_free(&out);
        return true;
    }
    AcoServer& s = g.aco_async ? g.aco_server2 : g.aco_server;
    if (s.fd < 0 && !StartServer(s, why)) return false;
    u32 hdr[4] = {kMagicTess, u32(spv.size()), u32(spv_hs.size()), 0};
    char st4[4] = {0};
    if (!std::strcmp(stage, "ls_hs")) {
        std::memcpy(st4, "lshs", 4);
    } else {
        std::strncpy(st4, stage, 4);
    }
    std::memcpy(&hdr[3], st4, 4);
    u32 th[12] = {u32(o.tes_inputs_read), u32(o.tes_inputs_read >> 32),
                  u32(o.tes_patch_inputs_read), u32(o.tes_patch_inputs_read >> 32),
                  o.in_cp, o.out_cp, o.prim_mode, o.num_patches, o.mem_stride, o.patch_data_offset,
                  o.tes_reads_tf, 0};
    bool sent = SendAll(s.fd, hdr, sizeof(hdr)) && SendAll(s.fd, th, sizeof(th)) &&
                SendAll(s.fd, spv.data(), spv.size() * 4);
    if (sent && !spv_hs.empty()) sent = SendAll(s.fd, spv_hs.data(), spv_hs.size() * 4);
    if (!sent) {
        why = ServerEnded(s, false);
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(g.aco_timeout_ms);
    u32 rep[4];
    int r = RecvAll(s.fd, rep, sizeof(rep), deadline);
    if (r == 1 && (rep[0] != kMagic || rep[2] > kAcoCacheMaxWords || rep[3] > kAcoCacheMaxWords)) r = -1;
    std::string body;
    if (r == 1) {
        body.resize(rep[2]);
        r = rep[2] ? RecvAll(s.fd, body.data(), rep[2], deadline) : 1;
    }
    if (r == 1 && rep[1] && rep[3]) {
        code.resize(rep[3]);
        r = RecvAll(s.fd, code.data(), rep[3] * 4, deadline);
    }
    if (r != 1) {
        const bool timeout = r < 0;
        why = ServerEnded(s, timeout);
        if (timeout) why = fmt::format("ps4_aco took over {} ms (server killed)", g.aco_timeout_ms);
        return false;
    }
    if (!rep[1]) {
        why = body;
        return false;
    }
    txt = std::move(body);
    return true;
}

bool AcoTess(const std::vector<u32>& spv, const std::vector<u32>& spv_hs, const char* stage,
             const ps4aco_tess_opts& o, unsigned col, std::string& txt, std::vector<u32>& code, std::string& why) {
    const u32 tag = TessCacheTag(spv, spv_hs, stage, o, col);
    if (LoadAcoCache(spv, stage, tag, txt, code)) {
        g.cache_hits++;
        return true;
    }
    const AcoTurn turn(AcoCacheHash(spv, stage, tag));
    if (LoadAcoCache(spv, stage, tag, txt, code)) return true; // another builder made it while we waited
    g.cache_misses++;
    if (!AcoCompileTessRaw(spv, spv_hs, stage, o, txt, code, why)) return false;
    SaveAcoCache(spv, stage, tag, txt, code);
    return true;
}

bool TxtNum(const std::string& txt, const char* key, u64* out) {
    std::istringstream in(txt);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string k, v;
        if (!(ls >> k >> v) || k != key) continue;
        char* end = nullptr;
        errno = 0;
        const unsigned long long x = std::strtoull(v.c_str(), &end, 0);
        if (end != v.c_str() && end && *end == 0 && !errno) {
            *out = x;
            return true;
        }
    }
    return false;
}

bool ParseOwnStage(const std::string& txt, const char* stage, const char* label, P4gOwn& own, std::string& err) {
    std::string tmp = txt;
    P4gKv kv{};
    p4g_kv_parse(tmp.data(), &kv);
    char e[256] = "";
    const int rc = p4g_own_parse_stage(&kv, stage, label, &own, e, sizeof(e));
    p4g_kv_free(&kv);
    if (rc) {
        err = e;
        return false;
    }
    err.clear();
    return true;
}

bool CombineLsHsMeta(const P4gMeta& ls, const P4gMeta& hs, P4gMeta& out) {
    std::memset(static_cast<void*>(&out), 0, offsetof(P4gMeta, bind));
    out.num_user_data = ls.num_user_data;
    out.n_user_data_tokens = ls.n_user_data_tokens;
    std::memcpy(out.user_data, ls.user_data, sizeof(out.user_data));
    std::memcpy(out.cb_info, ls.cb_info, sizeof(out.cb_info));
    auto append = [&](const P4gMeta& m) {
        for (int i = 0; i < m.nbind; i++) {
            if (out.nbind >= P4G_META_MAX_BIND) return false;
            out.bind[out.nbind++] = m.bind[i];
            if (&m == &hs && m.bind[i].type == P4G_BIND_FLATBUF) out.bind[out.nbind - 1].navail = P4G_FLAT_OF_HS; // each has its own words
        }
        return true;
    };
    return append(ls) && append(hs);
}

bool FlatDiffersSpan(const BcpsStage& s, std::span<const u32> ours, const char* st, std::string& note) {
    if (!s.flat) return false;
    if (s.nflat > ours.size()) {
        note += fmt::format("{}: flat buffer {} dwords, shadPS4's {}; ", st, ours.size(), s.nflat);
        return true;
    }
    for (u32 k = 0; k < std::min<u32>(s.nflat, 16); k++) {
        if (k < s.user_regs && s.flat[k] != ours[k]) {
            note += fmt::format("{}: user data {} ours {:#x}, shadPS4's {:#x}; ", st, k, ours[k], s.flat[k]);
            return true;
        }
    }
    if (s.nflat > 16) {
        std::unordered_map<u32, u32> counts;
        for (size_t k = 16; k < ours.size(); k++) counts[ours[k]]++;
        for (u32 k = 16; k < s.nflat; k++) {
            auto it = counts.find(s.flat[k]);
            if (it == counts.end() || !it->second) {
                note += fmt::format("{}: shadPS4's flat words are not all among ours ({} vs {} dwords); ", st,
                                    ours.size(), s.nflat);
                return true;
            }
            it->second--;
        }
    }
    return false;
}

void TessKeyInit(TessKey& k, const BcpsDraw* d, const P4gStageArgs& a) {
    const BcpsStage* st[4] = {&d->ls, &d->hs, &d->es, &d->ps};
    for (int i = 0; i < 4; i++) {
        k.stage[i * 6 + 0] = u32(st[i]->hash);
        k.stage[i * 6 + 1] = u32(st[i]->hash >> 32);
        k.stage[i * 6 + 2] = st[i]->code_dwords;
        k.stage[i * 6 + 3] = st[i]->user_regs;
        k.stage[i * 6 + 4] = st[i]->vgprs;
        k.stage[i * 6 + 5] = st[i]->vgpr_comp_cnt;
    }
    k.regs = {a.vs_out_cntl, a.step_rate[0], a.step_rate[1], a.vs_fp_modes, a.ps_fp_modes, a.ps_input_ena,
              a.ps_input_addr, a.interp, a.col_format, a.aco_col_format, a.z_export_format, a.mrtz_mask,
              a.front_face_all_bits, a.depth_before_shader, a.num_samples, a.hs_input_cp, a.hs_output_cp,
              a.oc_lds, a.tess_type, a.tess_topology, a.tess_partitioning, a.ls_fp_modes, a.hs_fp_modes, 0};
    k.ps.fill(0);
    const u32 ncntl = a.interp ? std::min(a.interp, 32u) : 0;
    for (u32 i = 0; i < ncntl; i++) k.ps[i] = a.ps_input_cntl[i];
    for (u32 i = 0; i < 8; i++) k.ps[32 + i] = a.cb_info[i];
}

// Shadow maps and depth passes behind a tessellation or geometry shader have no pixel shader: the empty one takes its place.
template <class Stage>
bool NullPsStage(Stage& t, std::string& why) {
    if (!GetNullPs(why)) return false;
    t.prog = nullptr;
    t.own = g.null_ps.own, t.own_err.clear();
    t.meta = g.null_ps.meta, t.code = g.null_ps.code;
    t.meta_ok = t.native_meta_ok = true;
    return true;
}

// 1: compiled, 0: refused (why/step), -1: budget deferred.
int BuildTessEntry(const TessKey& key, const BcpsDraw* d, const P4gStageArgs& a, TessEntry& e, std::string& why,
                   std::string& step) {
    e.key = key;
    e.ok = false;
    e.err.clear();
    e.step.clear();
    auto fail = [&](const char* st, const std::string& msg) {
        step = st;
        why = msg;
        e.step = step;
        e.err = why;
        return 0;
    };
    auto fill_meta = [&](TessStage& t) {
        t.meta_ok = t.prog->FillMeta(&t.meta);
        if (t.meta_ok) CutMeta(t.meta);
        t.meta_text = t.prog->Meta();
        return t.meta_ok;
    };
    // LS and HS run merged on gfx10 and read one descriptor table: the HS's buffers are numbered after the LS's. Both from zero, the HS's
    // first ones took the place of the LS's (Until Dawn's hair: the matrices and the bone indices, so normals and tangents came out zero).
    u32 ls_stride = 128;
    auto make_hs = [&](u32 stride, std::pair<u32, u32> base) {
        Ps4Proto::Gcn2SpvParams p;
        p.code = std::span<const u32>(d->hs.code, d->hs.code_dwords);
        p.name = u32(d->hs.hash);
        p.stage = "hs";
        p.ud.assign(d->hs.user_data, d->hs.user_data + d->hs.user_regs);
        p.vgprs = d->hs.vgprs;
        p.input_vgprs = d->hs.vgpr_comp_cnt;
        p.hs_input_cp = a.hs_input_cp;
        p.hs_output_cp = a.hs_output_cp;
        p.oc_lds = a.oc_lds;
        p.tess_type = a.tess_type;
        p.ls_stride = stride;
        p.binding_base = {base.first, base.second};
        p.fp_modes = a.hs_fp_modes;
        return CompileShared(p);
    };
    try {
        ls_stride = make_hs(128, {0, 0})->TessLsStride();
    } catch (const Ps4Proto::Error& ex) {
        return fail("hs", ex.what());
    }
    try {
        Ps4Proto::Gcn2SpvParams p;
        p.code = std::span<const u32>(d->ls.code, d->ls.code_dwords);
        p.name = u32(d->ls.hash);
        p.stage = "ls";
        p.ud.assign(d->ls.user_data, d->ls.user_data + d->ls.user_regs);
        p.vgprs = d->ls.vgprs;
        p.input_vgprs = d->ls.vgpr_comp_cnt;
        p.step_rates = {a.step_rate[0], a.step_rate[1]};
        p.ls_stride = ls_stride;
        p.fp_modes = a.ls_fp_modes;
        e.st[0].prog = CompileShared(p);
    } catch (const Ps4Proto::Error& ex) {
        return fail("ls", ex.what());
    }
    try {
        e.st[1].prog = make_hs(ls_stride, e.st[0].prog->BindingEnd());
    } catch (const Ps4Proto::Error& ex) {
        return fail("hs", ex.what());
    }
    try {
        const auto [bu, bb] = e.st[1].prog->BindingEnd();
        Ps4Proto::Gcn2SpvParams p;
        p.code = std::span<const u32>(d->es.code, d->es.code_dwords);
        p.name = u32(d->es.hash);
        p.stage = "es";
        p.ud.assign(d->es.user_data, d->es.user_data + d->es.user_regs);
        p.vgprs = d->es.vgprs;
        p.vs_out_cntl = a.vs_out_cntl;
        p.tess_type = a.tess_type;
        p.tess_topology = a.tess_topology;
        p.tess_partitioning = a.tess_partitioning;
        p.binding_base = {bu, bb};
        p.fp_modes = a.vs_fp_modes;
        e.st[2].prog = CompileShared(p);
    } catch (const Ps4Proto::Error& ex) {
        return fail("es", ex.what());
    }
    if (d->depth_only) {
        std::string nw;
        if (!NullPsStage(e.st[3], nw)) return fail("ps-null", nw);
    } else try {
        const auto [bu, bb] = e.st[2].prog->BindingEnd();
        Ps4Proto::Gcn2SpvParams p;
        p.code = std::span<const u32>(d->ps.code, d->ps.code_dwords);
        p.name = u32(d->ps.hash);
        p.stage = "ps";
        p.ud.assign(d->ps.user_data, d->ps.user_data + d->ps.user_regs);
        p.vgprs = d->ps.vgprs;
        p.ps_input = a.ps_input_ena;
        p.ps_input_addr = a.ps_input_addr;
        p.interp = a.interp;
        p.cb_info.assign(a.cb_info, a.cb_info + 8);
        p.col_format = a.col_format;
        p.z_export_format = a.z_export_format;
        p.mrtz_mask = a.mrtz_mask;
        p.front_face_all_bits = a.front_face_all_bits;
        p.fp_modes = a.ps_fp_modes;
        p.depth_before_shader = a.depth_before_shader;
        p.num_samples = a.num_samples;
        p.binding_base = {bu, bb};
        if (a.interp) p.ps_input_cntl.assign(a.ps_input_cntl, a.ps_input_cntl + std::min(a.interp, 32u));
        e.st[3].prog = CompileShared(p);
    } catch (const Ps4Proto::Error& ex) {
        return fail("ps", ex.what());
    }
    for (int i = 0; i < 4; i++) {
        if (e.st[i].prog && !fill_meta(e.st[i])) return fail("meta", "more than 96 bindings in the .meta");
    }
    if (!CombineLsHsMeta(e.st[0].meta, e.st[1].meta, e.meta_lshs))
        return fail("meta", "more than 96 bindings in the merged LS+HS .meta");

    u32 prim_nir;
    switch (a.tess_type) {
    case 0: prim_nir = 3; break;
    case 1: prim_nir = 1; break;
    case 2: prim_nir = 2; break;
    default: return fail("es-aco", fmt::format("tess_type {} is not isoline/triangle/quad", a.tess_type));
    }
    const std::vector<u32>& ls_spv = e.st[0].prog->Spv();
    const std::vector<u32>& hs_spv = e.st[1].prog->Spv();
    const std::vector<u32>& es_spv = e.st[2].prog->Spv();
    ps4aco_tess_opts o{};
    o.in_cp = a.hs_input_cp;
    o.out_cp = a.hs_output_cp;
    o.prim_mode = prim_nir;

    // ES pass 1: TES input masks for the merged LS+HS compile.
    if (OverBudget()) { step = "budget"; why = "deferred"; return -1; }
    {
        std::vector<u32> code;
        std::string txt, err;
        if (!AcoTess(es_spv, {}, "es", o, 0, txt, code, err)) return fail("es-aco", err);
        if (!TxtNum(txt, "inputs_read", &o.tes_inputs_read) ||
            !TxtNum(txt, "patch_inputs_read", &o.tes_patch_inputs_read))
            return fail("es-aco", "es ACO text lacks inputs_read/patch_inputs_read");
    }
    // Merged LS+HS: the layout and ring metadata ES pass 2 and ps4gfx need.
    if (OverBudget()) { step = "budget"; why = "deferred"; return -1; }
    {
        TessStage& t = e.st[1];
        std::string err;
        if (!AcoTess(ls_spv, hs_spv, "ls_hs", o, 0, t.own_txt, t.code, err)) return fail("ls-aco", err);
        u64 v = 0;
        if (!TxtNum(t.own_txt, "tess_num_patches", &v)) return fail("ls-aco", "ls_hs ACO text lacks tess_num_patches");
        t.num_patches = v;
        if (!TxtNum(t.own_txt, "tess_mem_stride", &v)) return fail("ls-aco", "ls_hs ACO text lacks tess_mem_stride");
        t.mem_stride = v;
        if (!TxtNum(t.own_txt, "tess_patch_data_offset", &v))
            return fail("ls-aco", "ls_hs ACO text lacks tess_patch_data_offset");
        t.patch_data_offset = v;
        ParseOwnStage(t.own_txt, "ls_hs", "ls_hs", t.own, t.own_err);
        o.num_patches = t.num_patches;
        o.mem_stride = t.mem_stride;
        o.patch_data_offset = t.patch_data_offset;
    }
    // ES pass 2 with the hull layout.
    if (OverBudget()) { step = "budget"; why = "deferred"; return -1; }
    {
        TessStage& t = e.st[2];
        std::string err;
        if (!AcoTess(es_spv, {}, "es", o, 0, t.own_txt, t.code, err)) return fail("es-aco", err);
        ParseOwnStage(t.own_txt, "es", "es", t.own, t.own_err);
    }
    // PS.
    if (OverBudget()) { step = "budget"; why = "deferred"; return -1; }
    if (e.st[3].prog) {
        const std::vector<u32>& ps_spv = e.st[3].prog->Spv();
        TessStage& t = e.st[3];
        std::string txt, err;
        std::vector<u32> code;
        if (LoadAcoCache(ps_spv, PsStage(a.num_samples), a.aco_col_format, txt, code)) {
            g.cache_hits++;
        } else {
            g.cache_misses++;
            if (!AcoCompile(ps_spv, PsStage(a.num_samples), a.aco_col_format, txt, code, err)) return fail("ps-aco", err);
            SaveAcoCache(ps_spv, PsStage(a.num_samples), a.aco_col_format, txt, code);
        }
        t.own_txt = std::move(txt);
        t.code = std::move(code);
        ParseOwnStage(t.own_txt, "ps", "ps", t.own, t.own_err);
    }
    e.ok = true;
    e.step = "done";
    e.err.clear();
    step = "done";
    why.clear();
    return 1;
}

bool RefreshTessMetas(TessEntry& e, std::string& why, std::string& step) {
    for (int i = 0; i < 4; i++) {
        if (!e.st[i].prog) continue;
        e.st[i].meta_ok = e.st[i].prog->FillMeta(&e.st[i].meta);
        if (e.st[i].meta_ok) CutMeta(e.st[i].meta);
        if (g.meta_text) e.st[i].meta_text = e.st[i].prog->Meta();
        if (!e.st[i].meta_ok) {
            step = "meta";
            why = "more than 96 bindings in the .meta";
            return false;
        }
    }
    if (!CombineLsHsMeta(e.st[0].meta, e.st[1].meta, e.meta_lshs)) {
        step = "meta";
        why = "more than 96 bindings in the merged LS+HS .meta";
        return false;
    }
    {
        for (int i = 0; i < 4; i++) {
            if (!e.st[i].prog) continue;
            FillNativeMeta(e.st[i].meta, e.st[i].nimages, e.st[i].nsamplers, e.st[i].native_meta_ok,
                           e.st[i].native_meta_err);
        }
    }
    return true;
}


// --- geometry pipeline compile (Export/ES, merged ES+GS, GS copy and PS) ---
constexpr u32 kMagicGeom = 0x33434142u; // "BAC3"

u64 GeomCodeHash(const u32* code, u32 dwords) {
    u64 h = 1469598103934665603ull;
    for (u32 i = 0; i < dwords; i++) {
        u32 x = code[i];
        for (int k = 0; k < 4; k++) {
            h ^= (x >> (k * 8)) & 0xff;
            h *= 1099511628211ull;
        }
    }
    return h;
}

bool AcoCompileGeomRaw(const std::vector<u32>& spv_es, const std::vector<u32>& spv_gs, unsigned esgs_itemsize,
                       std::string& txt, std::vector<u32>& code, std::vector<u32>& copy_code, std::string& why) {
    const double t0 = bcps_native_now_us();
    const double t1 = bcps_native_now_us();
    struct Report {
        size_t size;
        double t0, t1;
        ~Report() { SlowCompile("aco-geom", "gs", size, t0, t1, bcps_native_now_us()); }
    } report{spv_gs.size(), t0, t1};
    if (g.inproc) {
        ps4aco_geom_opts o{};
        o.esgs_itemsize = esgs_itemsize;
        ps4aco_out out{};
        char err[512] = "";
        if (g.aco_compile_geom(spv_es.data(), spv_es.size(), spv_gs.data(), spv_gs.size(), &o, &out, err, sizeof(err))) {
            why = err;
            return false;
        }
        txt = out.txt ? out.txt : "";
        code.assign(out.code, out.code + out.code_dw);
        copy_code.assign(out.copy_code, out.copy_code + out.copy_code_dw);
        g.aco_free(&out);
        return true;
    }
    AcoServer& s = g.aco_async ? g.aco_server2 : g.aco_server;
    if (s.fd < 0 && !StartServer(s, why)) return false;
    u32 hdr[4] = {kMagicGeom, u32(spv_es.size()), u32(spv_gs.size()), esgs_itemsize};
    if (!SendAll(s.fd, hdr, sizeof(hdr)) || !SendAll(s.fd, spv_es.data(), spv_es.size() * 4) ||
        !SendAll(s.fd, spv_gs.data(), spv_gs.size() * 4)) {
        why = ServerEnded(s, false);
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(g.aco_timeout_ms);
    u32 rep[5] = {};
    int r = RecvAll(s.fd, rep, sizeof(rep), deadline);
    if (r == 1 && (rep[0] != kMagicGeom || rep[2] > kAcoCacheMaxWords || rep[3] > kAcoCacheMaxWords ||
                   rep[4] > kAcoCacheMaxWords)) {
        r = -1;
    }
    std::string body;
    if (r == 1) {
        body.resize(rep[2]);
        r = rep[2] ? RecvAll(s.fd, body.data(), rep[2], deadline) : 1;
    }
    if (r == 1 && rep[1]) {
        code.resize(rep[3]);
        copy_code.resize(rep[4]);
        r = rep[3] ? RecvAll(s.fd, code.data(), rep[3] * 4, deadline) : 1;
        if (r == 1 && rep[4]) r = RecvAll(s.fd, copy_code.data(), rep[4] * 4, deadline);
    }
    if (r != 1) {
        const bool timeout = r < 0;
        why = ServerEnded(s, timeout);
        if (timeout) why = fmt::format("ps4_aco took over {} ms (server killed)", g.aco_timeout_ms);
        return false;
    }
    if (!rep[1]) {
        why = body;
        return false;
    }
    txt = std::move(body);
    return true;
}

// The disk cache holds one text and one code: the copy shader's code comes last, its length in the last word. The tag
// covers the ES and the item size; "gs" 2: the format.
bool AcoGeom(const std::vector<u32>& spv_es, const std::vector<u32>& spv_gs, unsigned esgs_itemsize, std::string& txt,
             std::vector<u32>& code, std::vector<u32>& copy_code, std::string& why) {
    u64 h = AcoCacheHash(spv_es, "es", esgs_itemsize);
    h ^= u64(spv_es.size()) * 0x9e3779b97f4a7c15ull + 2;
    const u32 tag = u32(h ^ (h >> 32));
    std::vector<u32> both;
    auto load = [&] {
        if (!LoadAcoCache(spv_gs, "gs", tag, txt, both) || both.empty() || both.back() >= both.size()) return false;
        const size_t ncopy = both.back(), nmain = both.size() - 1 - ncopy;
        code.assign(both.begin(), both.begin() + nmain);
        copy_code.assign(both.begin() + nmain, both.end() - 1);
        return true;
    };
    if (load()) {
        g.cache_hits++;
        return true;
    }
    const AcoTurn turn(AcoCacheHash(spv_gs, "gs", tag));
    if (load()) return true; // another builder made it while we waited
    g.cache_misses++;
    if (!AcoCompileGeomRaw(spv_es, spv_gs, esgs_itemsize, txt, code, copy_code, why)) return false;
    both = code;
    both.insert(both.end(), copy_code.begin(), copy_code.end());
    both.push_back(u32(copy_code.size()));
    SaveAcoCache(spv_gs, "gs", tag, txt, both);
    return true;
}

void GeomKeyInit(GeomKey& k, const BcpsDraw* d, const P4gStageArgs& a) {
    const BcpsStage* st[4] = {&d->es, &d->gs, &d->ps, &d->copy};
    for (int i = 0; i < 4; i++) {
        k.stage[i * 6 + 0] = u32(st[i]->hash);
        k.stage[i * 6 + 1] = u32(st[i]->hash >> 32);
        k.stage[i * 6 + 2] = st[i]->code_dwords;
        k.stage[i * 6 + 3] = st[i]->user_regs;
        k.stage[i * 6 + 4] = st[i]->vgprs;
        k.stage[i * 6 + 5] = st[i]->vgpr_comp_cnt;
    }
    k.regs = {a.vs_out_cntl, a.step_rate[0], a.step_rate[1], a.es_fp_modes, a.gs_fp_modes, a.ps_fp_modes,
              a.ps_input_ena, a.ps_input_addr, a.interp, a.col_format, a.aco_col_format, a.z_export_format,
              a.mrtz_mask, a.front_face_all_bits, a.depth_before_shader, a.num_samples};
    const u64 ch = GeomCodeHash(d->copy.code, d->copy.code_dwords);
    k.geom = {a.gs_in_itemsize, a.gs_out_itemsize, a.gs_output_vertices, a.gs_in_primitive, a.gs_out_primitive,
              a.gs_instance_cnt, a.gs_mode, u32(ch), u32(ch >> 32), 0, 0, 0};
    k.ps.fill(0);
    const u32 ncntl = a.interp ? std::min(a.interp, 32u) : 0;
    for (u32 i = 0; i < ncntl; i++) k.ps[i] = a.ps_input_cntl[i];
    for (u32 i = 0; i < 8; i++) k.ps[32 + i] = a.cb_info[i];
}

int BuildGeomEntry(const GeomKey& key, const BcpsDraw* d, const P4gStageArgs& a, GeomEntry& e, std::string& why,
                   std::string& step) {
    e.key = key;
    e.ok = false;
    e.err.clear();
    e.step.clear();
    auto fail = [&](const char* st, const std::string& msg) {
        step = st;
        why = msg;
        e.step = step;
        e.err = why;
        return 0;
    };
    auto fill_meta = [&](GeomStage& t) {
        t.meta_ok = t.prog->FillMeta(&t.meta);
        if (t.meta_ok) CutMeta(t.meta);
        t.meta_text = t.prog->Meta();
        return t.meta_ok;
    };
    if (!d->es.code || !d->es.code_dwords || d->es.user_regs > 16 || !d->gs.code || !d->gs.code_dwords ||
        d->gs.user_regs > 16 || (!d->depth_only && (!d->ps.code || !d->ps.code_dwords)) || d->ps.user_regs > 16 || !d->copy.code ||
        !d->copy.code_dwords)
        return fail("args", "incomplete geometry shader descriptions");
    if (OverBudget()) {
        step = "budget";
        why = "deferred";
        return -1;
    }
    const bool emulated = a.gs_in_primitive == 17 || a.gs_in_primitive == 19;
    try {
        Ps4Proto::Gcn2SpvParams p;
        p.code = std::span<const u32>(d->es.code, d->es.code_dwords);
        p.name = u32(d->es.hash);
        p.stage = "export";
        p.ud.assign(d->es.user_data, d->es.user_data + d->es.user_regs);
        p.vgprs = d->es.vgprs;
        p.input_vgprs = d->es.vgpr_comp_cnt;
        p.gs_in_vertex_data_size = a.gs_in_itemsize;
        p.step_rates = {a.step_rate[0], a.step_rate[1]};
        p.binding_base = {1, 2};
        p.fp_modes = a.es_fp_modes;
        p.vs_indirect = false;
        p.vs_tess_emulated_primitive = emulated;
        e.st[0].prog = CompileShared(p);
    } catch (const Ps4Proto::Error& ex) {
        return fail("es", ex.what());
    }
    try {
        const auto [bu, bb] = e.st[0].prog->BindingEnd();
        Ps4Proto::Gcn2SpvParams p;
        p.code = std::span<const u32>(d->gs.code, d->gs.code_dwords);
        p.name = u32(d->gs.hash);
        p.stage = "geometry";
        p.ud.assign(d->gs.user_data, d->gs.user_data + d->gs.user_regs);
        p.vgprs = d->gs.vgprs;
        p.input_vgprs = d->gs.vgpr_comp_cnt;
        p.vs_out_cntl = a.vs_out_cntl;
        p.gs_in_vertex_data_size = a.gs_in_itemsize;
        p.gs_out_vertex_data_size = a.gs_out_itemsize;
        p.gs_output_vertices = a.gs_output_vertices;
        p.gs_in_primitive = a.gs_in_primitive;
        p.gs_out_primitive_type = a.gs_out_primitive;
        p.gs_instance_cnt = a.gs_instance_cnt;
        p.gs_mode = a.gs_mode;
        p.vs_copy.assign(d->copy.code, d->copy.code + d->copy.code_dwords);
        p.vs_copy_hash = d->copy.hash;
        p.binding_base = {bu, bb};
        p.step_rates = {a.step_rate[0], a.step_rate[1]};
        p.fp_modes = a.gs_fp_modes;
        p.vs_indirect = false;
        p.vs_tess_emulated_primitive = emulated;
        e.st[1].prog = CompileShared(p);
    } catch (const Ps4Proto::Error& ex) {
        return fail("gs", ex.what());
    }
    if (d->depth_only) {
        std::string nw;
        if (!NullPsStage(e.st[2], nw)) return fail("ps-null", nw);
    } else try {
        const auto [bu, bb] = e.st[1].prog->BindingEnd();
        Ps4Proto::Gcn2SpvParams p;
        p.code = std::span<const u32>(d->ps.code, d->ps.code_dwords);
        p.name = u32(d->ps.hash);
        p.stage = "ps";
        p.ud.assign(d->ps.user_data, d->ps.user_data + d->ps.user_regs);
        p.vgprs = d->ps.vgprs;
        p.ps_input = a.ps_input_ena;
        p.ps_input_addr = a.ps_input_addr;
        p.interp = a.interp;
        p.cb_info.assign(a.cb_info, a.cb_info + 8);
        p.col_format = a.col_format;
        p.z_export_format = a.z_export_format;
        p.mrtz_mask = a.mrtz_mask;
        p.front_face_all_bits = a.front_face_all_bits;
        p.fp_modes = a.ps_fp_modes;
        p.depth_before_shader = a.depth_before_shader;
        p.num_samples = a.num_samples;
        p.binding_base = {bu, bb};
        if (a.interp) p.ps_input_cntl.assign(a.ps_input_cntl, a.ps_input_cntl + std::min(a.interp, 32u));
        e.st[2].prog = CompileShared(p);
    } catch (const Ps4Proto::Error& ex) {
        return fail("ps", ex.what());
    }
    for (int i = 0; i < 3; i++) {
        if (e.st[i].prog && !fill_meta(e.st[i])) return fail("meta", "more than 96 bindings in the .meta");
    }
    if (OverBudget()) {
        step = "budget";
        why = "deferred";
        return -1;
    }
    {
        const std::vector<u32>& es_spv = e.st[0].prog->Spv();
        const std::vector<u32>& gs_spv = e.st[1].prog->Spv();
        const unsigned esgs_bytes = 0; // both halves are ours: the size is what our GS reads, whatever the PS4's was
        std::string err, gtxt;
        if (!AcoGeom(es_spv, gs_spv, esgs_bytes, gtxt, e.code_main, e.code_copy, err))
            return fail("geom-aco", err);
        if (e.code_main.empty() || e.code_copy.empty())
            return fail("geom-aco", "geometry ACO returned empty main/copy code");
        e.geom_own_txt = std::move(gtxt);
        if (!ParseOwnStage(e.geom_own_txt, "geom", "geom", e.geom_own, e.geom_own_err))
            return fail("geom-aco", e.geom_own_err);
    }
    if (OverBudget()) {
        step = "budget";
        why = "deferred";
        return -1;
    }
    if (e.st[2].prog) {
        const std::vector<u32>& ps_spv = e.st[2].prog->Spv();
        GeomStage& t = e.st[2];
        std::string txt, err;
        std::vector<u32> code;
        if (LoadAcoCache(ps_spv, PsStage(a.num_samples), a.aco_col_format, txt, code)) {
            g.cache_hits++;
        } else {
            g.cache_misses++;
            if (!AcoCompile(ps_spv, PsStage(a.num_samples), a.aco_col_format, txt, code, err)) return fail("ps-aco", err);
            SaveAcoCache(ps_spv, PsStage(a.num_samples), a.aco_col_format, txt, code);
        }
        t.own_txt = std::move(txt);
        t.code = std::move(code);
        if (!ParseOwnStage(t.own_txt, "ps", "ps", t.own, t.own_err)) return fail("ps-aco", t.own_err);
    }
    e.ok = true;
    e.step = "done";
    e.err.clear();
    step = "done";
    why.clear();
    return 1;
}

bool RefreshGeomMetas(GeomEntry& e, std::string& why, std::string& step) {
    for (int i = 0; i < 3; i++) {
        if (!e.st[i].prog) continue;
        e.st[i].meta_ok = e.st[i].prog->FillMeta(&e.st[i].meta);
        if (e.st[i].meta_ok) CutMeta(e.st[i].meta);
        if (g.meta_text) e.st[i].meta_text = e.st[i].prog->Meta();
        if (!e.st[i].meta_ok) {
            step = "meta";
            why = "more than 96 bindings in the .meta";
            return false;
        }
    }
    {
        for (int i = 0; i < 3; i++) {
            if (!e.st[i].prog) continue;
            FillNativeMeta(e.st[i].meta, e.st[i].nimages, e.st[i].nsamplers, e.st[i].native_meta_ok,
                           e.st[i].native_meta_err);
        }
    }
    return true;
}

// Counts a refusal and keeps what its first eight different ones said, with the shader.
void CountRefusal(const std::string& step, u64 hash) {
    if (t_ahead) return; // the builder says it
    const std::string key = step + ": " + Mask(g.reason);
    g.refusals[key]++;
    auto& ex = g.refusal_ex[key];
    if (ex.size() >= 8) return;
    const std::string one = g.reason + fmt::format(" [{:08x}]", u32(hash));
    if (std::find(ex.begin(), ex.end(), one) != ex.end()) return;
    ex.push_back(one);
    if (ex.size() == 1) std::fprintf(stderr, "REFUSED %s: %s\n", step.c_str(), one.c_str());
}

void Refuse(BcpsResult* r, const char* step, const std::string& why) {
    g.reason = why;
    std::replace(g.reason.begin(), g.reason.end(), '\n', ' '); // one line per reason in the log
    r->ok = false;
    r->step = step;
    r->reason = g.reason.c_str();
    if (g.deferred) { // not a refusal: the budget ran out (OverBudget)
        r->step = "budget";
        g.frame_deferred++;
        g.total_deferred++;
        return;
    }
    CountRefusal(step, g.now_hash);
}

// shadow.log without waiting for the disk: a busy disk held the command thread for 100-200 ms now and then. Lines go
// to memory; a thread writes them as they come, so a crash loses at most the last few.
namespace AsyncLog {
struct Sink {
    std::mutex mu;
    std::condition_variable cv;
    std::string buf;
    int fd = -1;
    bool stop = false;
    std::thread thread;
};
static ssize_t Write(void* c, const char* p, size_t n) {
    auto* k = static_cast<Sink*>(c);
    {
        std::lock_guard lk(k->mu);
        if (k->buf.size() < (64u << 20)) k->buf.append(p, n); // a disk that never returns must not eat the memory
    }
    k->cv.notify_one();
    return ssize_t(n);
}
static int Close(void* c) {
    auto* k = static_cast<Sink*>(c);
    {
        std::lock_guard lk(k->mu);
        k->stop = true;
    }
    k->cv.notify_one();
    k->thread.join();
    ::close(k->fd);
    delete k;
    return 0;
}
static FILE* Open(const char* path) {
    const int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return nullptr;
    auto* k = new Sink;
    k->fd = fd;
    cookie_io_functions_t io{};
    io.write = Write;
    io.close = Close;
    FILE* f = ::fopencookie(k, "w", io);
    if (!f) {
        ::close(fd);
        delete k;
        return nullptr;
    }
    k->thread = std::thread([k] {
        pthread_setname_np(pthread_self(), "BCPS:Log");
        std::string out;
        for (;;) {
            {
                std::unique_lock lk(k->mu);
                k->cv.wait(lk, [k] { return k->stop || !k->buf.empty(); });
                if (k->buf.empty()) return;
                out.swap(k->buf);
            }
            for (size_t at = 0; at < out.size();) {
                const ssize_t w = ::write(k->fd, out.data() + at, out.size() - at);
                if (w < 0 && errno != EINTR) break;
                if (w > 0) at += size_t(w);
            }
            out.clear();
        }
    });
    return f;
}
} // namespace AsyncLog

// BCPS_SHADOW_STEPS=0: no per-step times in shadow.log (15 clock reads per draw).
static const bool g_lap_on = [] { const char* e = std::getenv("BCPS_SHADOW_STEPS"); return !e || *e != '0'; }();
struct Lap {
    double t = g_lap_on ? bcps_native_now_us() : 0;
    void operator()(LapStep step) {
        if (!g_lap_on) return;
        const double now = bcps_native_now_us();
        const double us = now - t;
        const size_t i = size_t(step);
        g.step_us[i] += us;
        g.step_max_us[i] = std::max(g.step_max_us[i], us);
        t = now;
    }
};

thread_local double g_stat_native, g_stat_wait;
// BCPS_NATIVE_DRAWSTAT=1: how much of a draw is new against the last draw with the same shaders on this builder.
bool DrawStatOn() {
    static const bool on = [] { const char* e = std::getenv("BCPS_NATIVE_DRAWSTAT"); return e && *e == '1'; }();
    return on;
}
void DrawStat(const BcpsDraw* d, const P4gState& st, const P4gTargets& t, const ModuleUd* vu, const ModuleUd* pu) {
    struct Last {
        std::vector<P4gStateReg> regs;
        std::vector<u32> ib, vflat, pflat;
        std::vector<BcpsNativeImage> img;
        P4gTargets t;
        u64 n;
    };
    static thread_local std::map<std::array<u64, 3>, std::vector<Last>> all;
    static std::atomic<u64> c[24], ibh[8], fh[8], ibdw;
    static thread_local u64 n = 0;
    static thread_local std::array<u64, 3> prev{};
    n++;
    const std::array<u64, 3> key{d->vs.hash, d->ps.hash, u64(d->depth_only)};
    auto& v = all[key];
    c[0]++, c[1] += key == prev, prev = key;
    ibdw += g.out.nib;
    const auto bin = [](size_t k) { return k == 0 ? 0 : k <= 4 ? 1 : k <= 8 ? 2 : k <= 16 ? 3 : k <= 32 ? 4 : k <= 64 ? 5 : k <= 128 ? 6 : 7; };
    const auto diff = [](const u32* a, const u32* b, size_t k) { size_t q = 0; for (size_t i = 0; i < k; i++) q += a[i] != b[i]; return q; };
    Last* best = nullptr;
    static std::atomic<u32> rd[4096];
    static std::atomic<u64> same_t, same_r, one;
    if (!v.empty()) {
        const auto& l = v.back();
        same_t += !std::memcmp(&l.t, &t, sizeof(t));
        size_t q = 0;
        for (size_t i = 0; i < std::min(l.regs.size(), size_t(st.nregs)); i++)
            if (l.regs[i].reg == st.regs[i].reg && l.regs[i].v != st.regs[i].v) rd[st.regs[i].reg % 4096]++, q++;
        same_r += !q && l.regs.size() == size_t(st.nregs), one += q == 1;
    }
    if (c[0] % 40000 == 0) {
        std::string x;
        for (int k = 0; k < 16; k++) {
            u32 m = 0;
            for (u32 i = 1; i < 4096; i++) if (rd[i] > rd[m]) m = i;
            if (!rd[m]) break;
            x += fmt::format(" {}:{}", p4g_reg_name(m), rd[m].load()), rd[m] = 0;
        }
        for (auto& q : rd) q = 0;
        std::fprintf(stderr, "NATIVE-DRAWSTAT against the last one with these shaders: targets same %llu, registers same %llu, one differs %llu;%s\n", (unsigned long long)same_t, (unsigned long long)same_r, (unsigned long long)one, x.c_str());
        same_t = same_r = one = 0;
    }
    for (auto& l : v) // the same state and targets
        if (l.regs.size() == size_t(st.nregs) && !std::memcmp(l.regs.data(), st.regs, st.nregs * sizeof(P4gStateReg)) &&
            !std::memcmp(&l.t, &t, sizeof(t))) { best = &l; break; }
    std::vector<BcpsNativeImage> im(vu->nimages);
    if (pu) im.insert(im.end(), pu->nimages.begin(), pu->nimages.end());
    c[2] += !v.empty(), c[3] += best != nullptr;
    if (best) {
        c[4] += n - best->n < 16, c[5] += n - best->n < 256;
        const size_t kv = best->vflat.size() == vu->flat.size() ? diff(best->vflat.data(), vu->flat.data(), vu->flat.size()) : 999;
        const size_t kp = !pu ? 0 : best->pflat.size() == pu->flat.size() ? diff(best->pflat.data(), pu->flat.data(), pu->flat.size()) : 999;
        fh[bin(kv + kp)]++, c[6] += !kp, c[10] += !kv, c[7] += best->ib.size() == g.out.nib;
        if (best->ib.size() == g.out.nib) ibh[bin(diff(best->ib.data(), g.out.ib, g.out.nib))]++;
        c[8] += best->img.size() == im.size() && (im.empty() || !std::memcmp(best->img.data(), im.data(), im.size() * sizeof(im[0])));
        c[9] += im.empty();
    } else {
        if (v.size() >= 24) v.erase(v.begin());
        best = &v.emplace_back();
        best->regs.assign(st.regs, st.regs + st.nregs);
        best->t = t;
    }
    best->n = n, best->ib.assign(g.out.ib, g.out.ib + g.out.nib), best->vflat.assign(vu->flat.begin(), vu->flat.end()); best->img = im;
    if (pu) best->pflat.assign(pu->flat.begin(), pu->flat.end());
    if (c[0] % 40000 == 0) {
        std::string x, y;
        for (int i = 0; i < 8; i++) x += fmt::format(" {}", ibh[i].load()), y += fmt::format(" {}", fh[i].load());
        std::fprintf(stderr, "NATIVE-DRAWSTAT %llu draws: shaders as before %llu, seen %llu; same state+targets %llu (within 16 %llu, 256 %llu); vs data same %llu, ps data same %llu; ib same size %llu, images same %llu (none %llu); ib dw %llu; ib diff 0/4/8/16/32/64/128/+%s; data diff%s\n",
                     (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2], (unsigned long long)c[3], (unsigned long long)c[4],
                     (unsigned long long)c[5], (unsigned long long)c[10], (unsigned long long)c[6], (unsigned long long)c[7], (unsigned long long)c[8], (unsigned long long)c[9],
                     (unsigned long long)(ibdw / c[0]), x.c_str(), y.c_str());
        static thread_local u64 n0 = 0;
        std::string z;
        for (size_t i = 0; g_lap_on && i < size_t(LapStep::Count); i++) z += fmt::format(" {} {:.2f}", kLapNames[i], g.step_us[i] / double(n - n0)), g.step_us[i] = 0;
        std::fprintf(stderr, "NATIVE-DRAWSTAT us per draw:%s; native %.2f of it waiting %.2f\n", z.c_str(), g_stat_native / double(n - n0), g_stat_wait / double(n - n0));
        n0 = n, g_stat_native = g_stat_wait = 0;
        for (auto& q : c) q = 0;
        for (auto& q : ibh) q = 0;
        for (auto& q : fh) q = 0;
        ibdw = 0;
    }
}

float RegF(const BcpsDraw* d, int which);
#include "bcps_camlog.inc"
#include "bcps_camfind.h"
std::atomic<int> g_cam_on{0}; // an upscaler wants to know how the picture moved
// What the draw's vertex shader is given, for the camera (bcps_camfind.h). Passes over the whole screen are 3 or 4 vertices.
void CamNote(const BcpsDraw* d, const BcpsNativeDraw& nd) {
    if (!d->depth_active || (d->num_indices <= 4 && !d->indirect_va) || !nd.targets) return;
    const float xs = std::fabs(RegF(d, 0)), ys = std::fabs(RegF(d, 2));
    if (!(xs >= 300 && ys >= 150)) return;
    const P4gMeta* const m = d->tess ? nd.meta_hs : nd.meta[0];
    if (!m) return;
    const u64 thing = CamFind::Mix(CamFind::Mix(d->index_base + u64(d->index_offset) * d->index_size, d->num_indices), u64(d->num_instances) << 32 | d->base_vertex);
    CamFind::Look({d->vs.hash, thing, nd.targets->depth.guest_va, d->scene, xs / ys}, u32(m->nbind) + 1, [&](u32 i) -> std::pair<u64, u32> {
        if (int(i) == m->nbind) return {u64(nd.flat[0]), nd.flat[0] ? u32(std::min<size_t>(size_t(nd.nflat[0]) * 4, 8192)) : 0};
        const P4gMetaBind& b = m->bind[i];
        if (b.type != P4G_BIND_GUEST || !b.has_sharp || b.navail < 3) return {0, 0};
        const u32 stride = b.words[1] >> 16 & 0x3fff;
        const u64 va = b.words[0] | u64(b.words[1] & 0xfff) << 32, size = std::min<u64>(P4gVBytes(b.words), 8192);
        if ((stride && stride != 16 && stride != 4) || size < 64 || !Readable(nullptr, va, size)) return {0, 0};
        return {va, u32(size)};
    });
}
// What every draw brings of its own; the shaders' resources are in g_scratch_nimgs, g_scratch_nsamplers and ND's metas.
void NdDraw(BcpsNativeDraw& nd, const BcpsDraw* d) {
    nd.images = g_scratch_nimgs.data();
    nd.nimages = int(g_scratch_nimgs.size());
    if (d->regs && d->nregs > 0xA020) ResolveBorders(g_scratch_nsamplers.data(), g_scratch_nsamplers.size(), uint64_t(d->regs[0xA020]) << 8, false);
    nd.samplers = g_scratch_nsamplers.data();
    nd.nsamplers = int(g_scratch_nsamplers.size());
    nd.vs_hash = d->vs.hash;
    nd.ps_hash = d->ps.hash;
    nd.num_indices = d->num_indices;
    nd.num_instances = d->num_instances;
    nd.indirect_va = d->indirect_va;
    nd.indexed = d->indexed;
    nd.readable = Readable;
    nd.live_targets = d->live_targets;
    nd.nwbuf = 0;
    for (const P4gMeta* wm : {nd.meta[0], nd.meta[1], nd.meta_hs, nd.meta_gs}) {
        for (int i = 0; wm && i < wm->nbind; i++) {
            const P4gMetaBind& b = wm->bind[i];
            if (b.type != P4G_BIND_GUEST || !b.has_written || !b.written || !b.has_sharp || b.navail < 3) continue;
            const u32 stride = b.words[1] >> 16 & 0x3FFF;
            const u64 size = P4gVBytes(b.words);
            if (!size) continue;
            if (nd.nwbuf == 8) {
                g.native_err = "more than 8 buffers written by a draw";
                break;
            }
            nd.wbuf[nd.nwbuf++] = {int(b.index), b.words[0] | u64(b.words[1] & 0xFFF) << 32, size};
        }
    }
    if (CamLog* const l = CamLogOn(); l && d->live_targets) l->Draw(d, nd);
    if (g_cam_on.load(std::memory_order_relaxed) && d->live_targets) CamNote(d, nd);
    std::memcpy(nd.colour_clear, d->colour_clear, sizeof(nd.colour_clear));
    std::memcpy(nd.colour_clear_word0, d->colour_clear_word0, sizeof(nd.colour_clear_word0));
    std::memcpy(nd.colour_clear_word1, d->colour_clear_word1, sizeof(nd.colour_clear_word1));
    nd.scene = d->scene;
    nd.depth_clear = d->depth_clear;
    nd.stencil_clear = d->stencil_clear;
    nd.depth_clear_bits = d->depth_clear_bits;
    nd.stencil_clear_value = d->stencil_clear_value;
    // DB_DEPTH_CONTROL: STENCIL_ENABLE, Z_WRITE_ENABLE
    // Neither depth nor stencil can change: no depth writes, and stencil off, all its operations "keep" or masked out.
    const auto keeps = [&] {
        const u32 dc = d->regs[0xA200], ops = d->regs[0xA10B], back = dc & 0x80;
        const u32 mask = d->regs[0xA10C] >> 16 & 0xff, mask_back = d->regs[0xA10D] >> 16 & 0xff;
        if (dc & 4) return false;
        if (!(dc & 1)) return true;
        return (!(ops & 0xfff) || !mask) && (!back || !(ops >> 12 & 0xfff) || !mask_back);
    };
    nd.depth_read_only = d->regs && d->nregs > 0xA200 && keeps();
    if (d->regs && d->nregs > 0xA200) nd.depth_regs[0] = d->regs[0xA200], nd.depth_regs[1] = d->regs[0xA10B];
    nd.guest_sync = d->guest_sync;
    nd.z_keep = d->regs && d->nregs > 0xA200 && !(d->regs[0xA200] & 4);
    nd.target_seed = d->target_seed;
    nd.target_seed_user = d->target_seed_user;
    nd.index_va = nd.index_size = 0;
    if (d->indexed) {
        const u32 isize = (d->index_type & 3) == 1 ? 4 : 2;
        // p4g_build refused a bad index type; keep the check local too.
        if ((d->index_type & 3) > 1) {
            g.native_err = "native index type not 16/32-bit";
        } else if (d->num_indices) {
            nd.index_va = d->index_base + u64(d->index_offset) * d->index_size;
            nd.index_size = u64(d->num_indices) * isize;
        }
    }
}

// ---- draws over again ----
// Nine of ten draws have the registers, shaders and targets of an earlier one; new is only what the shaders read. Every
// builder keeps the commands of its draws under a hash of the registers they come from (BuilderDraw) and all else the
// hook says of a draw; found again, only the table of resources and the draw packet are made. Plain draws alone: with
// tessellation, a geometry shader or the upscaler's shifts everything is made anew. BCPS_NATIVE_DRAW_TPL=0: always.
struct TplKey {
    u64 state, vs, ps;
    u32 vs_dw, vs_ud, vs_vgprs, vs_comp, ps_dw, ps_ud, ps_vgprs;
    u8 depth_only, colours, depth, indexed;
    u32 extent[8];
    bool operator==(const TplKey&) const = default;
    static TplKey Of(const BcpsDraw* d) {
        TplKey k{t_state, d->vs.hash, d->ps.hash, d->vs.code_dwords, d->vs.user_regs, d->vs.vgprs, d->vs.vgpr_comp_cnt,
                 d->ps.code_dwords, d->ps.user_regs, d->ps.vgprs, d->depth_only, d->colour_active_mask, d->depth_active,
                 u8(d->indexed), {}};
        std::memcpy(k.extent, d->colour_extent, sizeof(k.extent));
        return k;
    }
    u64 Hash() const {
        u64 h = state ^ (vs * 0x9E3779B97F4A7C15ull) ^ (ps * 0xC2B2AE3D27D4EB4Full);
        h ^= u64(depth_only | colours << 8 | depth << 16 | indexed << 24) * 0x165667B19E3779F9ull;
        return h ^ h >> 29;
    }
};
struct TplTargets { // of the draw: under which keys their addresses were given
    int n = 0;
    struct { NativeTargetKey key; u64 size, va; } v[10];
    u64 Va(const NativeTargetKey& key, u64 size, char* err, size_t errlen) {
        const u64 va = NativeTargetVa(key, size, err, errlen);
        if (n < 10) v[n].key = key, v[n].size = size, v[n].va = va;
        n++;
        return va;
    }
};
// The part of a template the native thread works with stays for as long as a queued draw may refer to it.
struct ShortTpl {
    BcpsTpl* t = nullptr;
    bool tried = false;
    ShortTpl() = default;
    ShortTpl(const ShortTpl&) = delete;
    ShortTpl& operator=(const ShortTpl&) = delete;
    ~ShortTpl() { Drop(); }
    void Drop() {
        static thread_local std::vector<BcpsTpl*>* const old = new std::vector<BcpsTpl*>; // outlives the thread's templates
        tried = false;
        if (!t) return;
        old->push_back(t), t = nullptr;
        if (old->size() < 64) return;
        const u64 done = bcps_mt_done();
        std::erase_if(*old, [&](BcpsTpl* o) { return !__atomic_load_n(&o->parks, __ATOMIC_ACQUIRE) && done >= o->last && (std::free(o), true); });
    }
    // Of ND, made for slot 0, with the packet NUM_INSTANCES at DRAW_AT; none when it does not have the usual form.
    BcpsTpl* Of(const BcpsNativeDraw& nd, u32 draw_at) {
        if (tried) return t;
        tried = true;
        const u32 table = u32(P4G_SLOT_VA_BASE + P4G_SLOT_TABLE), fence = u32(P4G_SLOT_VA_BASE + P4G_SLOT_FENCE);
        u32 tab[2], ntab = 0, fen = 0, nfen = 0;
        for (int i = 0; i < nd.npatch; i++) {
            const u32 at = nd.patch[i] & 0xffffff, kind = nd.patch[i] >> 24;
            if (kind == P4G_REB_VS || kind == P4G_REB_PS) continue;
            if (kind != P4G_REB_ADDR || at >= nd.nib) return nullptr;
            if (nd.ib[at] == table && ntab < 2) tab[ntab++] = at;
            else if (nd.ib[at] == fence && !nfen) fen = at, nfen = 1;
            else return nullptr;
        }
        if (!nd.npatch || !ntab || !nfen || nd.tess || nd.geometry || !nd.code[0] || !nd.code[1]) return nullptr;
        u32 end = u32(nd.nib), state = 0;
        while (end && nd.ib[end - 1] == 0xffff1000u) end--;
        for (u32 i = 0; i < tab[0];) { // the packet that holds the first address of the table
            if (nd.ib[i] == 0xffff1000u) { i++; continue; }
            if (nd.ib[i] >> 30 != 3) return nullptr;
            state = i, i += 2 + (nd.ib[i] >> 16 & 0x3fff);
        }
        if (draw_at <= tab[ntab - 1] || fen <= draw_at || fen >= end || end - state > BCPS_TPL_TAIL) return nullptr;
        for (int i = 0; i < nd.npatch; i++) // the shaders belong to the state
            if (const u32 kind = nd.patch[i] >> 24; (kind == P4G_REB_VS || kind == P4G_REB_PS) && (nd.patch[i] & 0xffffff) >= state) return nullptr;
        const size_t head = (sizeof(BcpsTpl) + 63) & ~size_t(63), bytes = (head + nd.nib * 4 + 63) & ~size_t(63);
        BcpsTpl* const n = static_cast<BcpsTpl*>(std::aligned_alloc(64, bytes));
        if (!n) return nullptr;
        std::memset(static_cast<void*>(n), 0, sizeof(*n));
        u32* const ib = reinterpret_cast<u32*>(reinterpret_cast<u8*>(n) + head);
        std::memcpy(ib, nd.ib, nd.nib * 4);
        n->ib = ib, n->nib = u32(nd.nib), n->state = state, n->ntail = end - state;
        n->tab[0] = u16(tab[0] - state), n->tab[1] = u16(tab[ntab - 1] - state);
        n->fence = u16(fen - state), n->draw = u16(draw_at - state);
        n->npatch = nd.npatch;
        std::memcpy(n->patch, nd.patch, size_t(nd.npatch) * 4);
        n->targets = *nd.targets;
        BcpsNativeDraw& o = n->nd;
        o = nd;
        o.ib = ib, o.targets = &n->targets;
        o.table = nullptr, o.meta[0] = o.meta[1] = nullptr, o.flat[0] = o.flat[1] = nullptr, o.nflat[0] = o.nflat[1] = 0;
        o.images = nullptr, o.nimages = 0, o.samplers = nullptr, o.nsamplers = 0;
        o.patch = nullptr, o.npatch = 0, o.plan = nullptr, o.hot = nullptr;
        o.nwbuf = 0, o.indirect_va = o.index_va = o.index_size = 0;
        std::memset(o.colour_clear, 0, sizeof(o.colour_clear));
        o.depth_clear = o.stencil_clear = 0;
        n->vport = bcps_native_vport_at(ib, state, n->vp);
        bcps_mt_tpl_init(n);
        return t = n;
    }
};
struct DrawTpl {
    u64 used = 0, looked = 0; // frames: last drawn, addresses of the targets last looked at
    Program *vp = nullptr, *pp = nullptr;
    Module *vm = nullptr, *pm = nullptr;
    TplTargets tv;
    P4gTargets t;
    std::vector<u32> ib;
    u32 draw_at = 0;
    int npatch = 0;
    u32 patch[24];
    BcpsNativeDraw nd;
    ShortTpl brief;
};
struct TplStats { std::atomic<u64> hit{0}, none{0}, module{0}, other{0}, checked{0}, differs{0}; } g_tpl;
thread_local const char* t_how = nullptr; // for the timeline: why a draw was made the whole way
struct TplSet { // one for each permutation of the two shaders, the last one used first
    TplKey key;
    std::vector<std::unique_ptr<DrawTpl>> v;
};
thread_local std::unordered_map<u64, TplSet> t_tpls;
const int g_tpl_mode = [] {
    const char *e = std::getenv("BCPS_NATIVE_DRAW_TPL"), *c = std::getenv("BCPS_NATIVE_TPL_CHECK");
    return e && *e == '0' ? 0 : c && *c == '1' ? 2 : 1;
}();
bool TplFits(const BcpsDraw* d) {
    static const bool plain = !ShadowValidate() && !std::getenv("BCPS_NATIVE_CROP_WIDTH");
    return g_tpl_mode && t_state && !(bcps_live_bits & 64) && plain && g.native && !g.meta_text && !g_ftrace && !(g.exp_events & (P4G_EV_NO_DRAW | P4G_EV_NO_STATE)) && d->live_targets && !d->tess && !d->geometry &&
           !CamLogOn() && !(d->indirect && (d->base_vertex || d->base_instance)) && bcps_mt_on();
}
TplSet* TplFind(const BcpsDraw* d) {
    const TplKey k = TplKey::Of(d);
    const auto it = t_tpls.find(k.Hash());
    if (it != t_tpls.end() && it->second.key == k && !it->second.v.empty()) return &it->second;
    g_tpl.none.fetch_add(1, std::memory_order_relaxed), t_how = "k.new";
    return nullptr;
}
// The draw out of SET, in the result's ND: none when something is not as it was; the whole way then says what.
DrawTpl* TplMake(TplSet& set, const BcpsDraw* d, P4gOutput& out, Lap& lap) {
    const auto no = [](std::atomic<u64>& c) { c.fetch_add(1, std::memory_order_relaxed), t_how = &c == &g_tpl.module ? "k.module" : "k.other"; return nullptr; };
    const u64 first = d->index_base + u64(d->index_offset) * d->index_size;
    if (d->indexed && (d->num_indices > d->max_index_size || (d->index_type & ~1u) ||
                       !Readable(nullptr, first, u64(d->num_indices) * d->index_size))) return no(g_tpl.other);
    lap(LapStep::State);
    ModuleUd *vu = nullptr, *pu = nullptr;
    Module *vm = nullptr, *pm = nullptr;
    try {
        Program *const vp = set.v[0]->vp, *const pp = set.v[0]->pp;
        vm = FindModule(*vp, std::span<const u32>(d->vs.user_data, d->vs.user_regs), GivenFlat(d->vs), &vu);
        lap(LapStep::VsModule);
        if (vm && pp) pm = FindModule(*pp, std::span<const u32>(d->ps.user_data, d->ps.user_regs), GivenFlat(d->ps), &pu);
        if (!vm || (pp && !pm)) return no(g_tpl.module);
        lap(LapStep::PsModule);
    } catch (const Ps4Proto::Error&) {
        return no(g_tpl.other);
    }
    if (!vu->meta_ok || !vu->native_meta_ok || (pu && (!pu->meta_ok || !pu->native_meta_ok))) return no(g_tpl.other);
    size_t at = 0;
    while (at < set.v.size() && (set.v[at]->vm != vm || set.v[at]->pm != pm)) at++;
    if (at == set.v.size()) return no(g_tpl.module);
    if (at) std::swap(set.v[0], set.v[at]);
    DrawTpl& T = *set.v[0];
    const u64 now = __atomic_load_n(&g_main.frames, __ATOMIC_RELAXED);
    char err[1024];
    if (T.looked != now) { // that keeps them in use, too
        for (int i = 0; i < T.tv.n; i++)
            if (NativeTargetVa(T.tv.v[i].key, T.tv.v[i].size, err, sizeof(err)) != T.tv.v[i].va) return no(g_tpl.other);
        T.looked = now;
    }
    T.used = now;
    lap(LapStep::Targets);
    static thread_local P4gInput in{};
    in.own_s[0] = &T.vm->own, in.own_s[1] = T.pm ? &T.pm->own : &g.null_ps.own;
    in.meta_s[0] = vu->meta_p, in.meta_s[1] = pu ? pu->meta_p : &g.null_ps.meta;
    in.flat[0] = d->vs.flat, in.nflat[0] = d->vs.nflat;
    in.flat[1] = pu ? d->ps.flat : nullptr, in.nflat[1] = pu ? d->ps.nflat : 0;
    in.use_colour_active_mask = in.no_text = in.use_slots = true;
    in.readable = Readable;
    if (p4g_table_again(&in, &out, err, sizeof(err))) return no(g_tpl.other);
    u32* w = T.ib.data() + T.draw_at + 1; // NUM_INSTANCES; INDEX_TYPE and DRAW_INDEX_2, or DRAW_INDEX_AUTO
    w[0] = d->num_instances;
    if (d->indexed) {
        w[3] = d->index_type;
        w[5] = d->max_index_size, w[6] = u32(first), w[7] = u32(first >> 32), w[8] = d->num_indices;
    } else w[2] = d->num_indices;
    lap(LapStep::Build);
    auto& nimgs = g_scratch_nimgs;
    auto& nsamplers = g_scratch_nsamplers;
    nimgs.assign(vu->nimages.begin(), vu->nimages.end());
    nsamplers.assign(vu->nsamplers.begin(), vu->nsamplers.end());
    if (pu) {
        nimgs.insert(nimgs.end(), pu->nimages.begin(), pu->nimages.end());
        nsamplers.insert(nsamplers.end(), pu->nsamplers.begin(), pu->nsamplers.end());
    }
    BcpsNativeDraw& nd = T.nd;
    nd.table = out.table;
    nd.meta[0] = in.meta_s[0], nd.meta[1] = in.meta_s[1];
    nd.flat[0] = in.flat[0], nd.nflat[0] = in.nflat[0];
    nd.flat[1] = in.flat[1], nd.nflat[1] = in.nflat[1];
    NdDraw(nd, d);
    lap(LapStep::Address);
    return &T;
}
// A draw made the whole way is kept.
void TplKeep(const BcpsDraw* d, Program* vp, Program* pp, Module* vm, Module* pm, const TplTargets& tv, const P4gTargets& t, const BcpsNativeDraw& nd) {
    if (tv.n > 10 || !g.out.draw_at || g.out.draw_at + (d->indexed ? 11 : 5) > g.out.nib) return;
    const u64 now = __atomic_load_n(&g_main.frames, __ATOMIC_RELAXED);
    if (t_tpls.size() >= 3000) {
        const size_t was = t_tpls.size();
        std::erase_if(t_tpls, [&](const auto& e) { return std::ranges::none_of(e.second.v, [&](const auto& t) { return t->used + 30 >= now; }); });
        if (t_tpls.size() > was / 2) t_tpls.clear();
    }
    const TplKey k = TplKey::Of(d);
    TplSet& set = t_tpls[k.Hash()];
    if (!(set.key == k)) set.v.clear(), set.key = k;
    size_t at = 0;
    while (at < set.v.size() && (set.v[at]->vm != vm || set.v[at]->pm != pm)) at++;
    if (at == set.v.size()) {
        if (at == 8) set.v.pop_back(), at--;
        set.v.push_back(std::make_unique<DrawTpl>());
    }
    std::swap(set.v[0], set.v[at]);
    DrawTpl& T = *set.v[0];
    T.used = T.looked = now;
    T.vp = vp, T.pp = pp, T.vm = vm, T.pm = pm;
    T.tv = tv, T.t = t;
    T.ib.assign(g.out.ib, g.out.ib + g.out.nib);
    T.draw_at = g.out.draw_at;
    T.npatch = std::max(0, p4g_rebase_list(T.ib.data(), T.ib.size(), nullptr, 0, T.patch, 24));
    T.nd = nd;
    T.nd.ib = T.ib.data(), T.nd.nib = T.ib.size(), T.nd.targets = &T.t;
    T.nd.patch = T.patch, T.nd.npatch = T.npatch;
    T.nd.plan = nullptr;
    T.brief.Drop();
}
// BCPS_NATIVE_TPL_CHECK=1: every draw goes the whole way, and what TplMake made has to be the same.
struct TplSaid {
    P4gOutput out{};
    std::vector<BcpsNativeImage> img;
    std::vector<BcpsNativeSampler> smp;
    void Keep() { img = g_scratch_nimgs, smp = g_scratch_nsamplers; }
    void Compare(const DrawTpl& T, const BcpsNativeDraw& nd, const P4gTargets& t) {
        const BcpsNativeDraw& a = T.nd;
        std::string bad;
        const auto same = [&](const char* what, const void* x, const void* y, size_t n) { if (n && std::memcmp(x, y, n)) bad += fmt::format(" {}", what); };
        if (a.nib != nd.nib) bad += fmt::format(" IB of {} words, now {}", a.nib, nd.nib);
        else for (size_t i = 0; i < nd.nib; i++)
            if (a.ib[i] != nd.ib[i]) { bad += fmt::format(" ib[{}] {:x} now {:x}", i, a.ib[i], nd.ib[i]); break; }
        u32 top = 0;
        for (int st = 0; st < 2; st++)
            for (int i = 0; i < nd.meta[st]->nbind; i++) top = std::max(top, nd.meta[st]->bind[i].index + 1);
        same("table", a.table, nd.table, top <= 64 ? top * 32 : P4G_TABLE_BYTES(top));
        same("targets", &T.t, &t, sizeof(t));
        same("code", a.code, nd.code, sizeof(a.code)), same("code_dw", a.code_dw, nd.code_dw, sizeof(a.code_dw));
        same("meta", a.meta, nd.meta, sizeof(a.meta));
        for (int i = 0; i < 8; i++)
            if (a.colour_ps4_tl_valid[i] != nd.colour_ps4_tl_valid[i] || (nd.colour_ps4_tl_valid[i] && std::memcmp(&a.colour_ps4_tl[i], &nd.colour_ps4_tl[i], sizeof(nd.colour_ps4_tl[i])))) bad += " colour layout";
        if (a.depth_ps4_tl_valid != nd.depth_ps4_tl_valid || (nd.depth_ps4_tl_valid && std::memcmp(&a.depth_ps4_tl, &nd.depth_ps4_tl, sizeof(nd.depth_ps4_tl)))) bad += " depth layout";
        if (a.stencil_ps4_tl_valid != nd.stencil_ps4_tl_valid || (nd.stencil_ps4_tl_valid && std::memcmp(&a.stencil_ps4_tl, &nd.stencil_ps4_tl, sizeof(nd.stencil_ps4_tl)))) bad += " stencil layout";
        if (img.size() != size_t(nd.nimages)) bad += " images"; else same("images", img.data(), nd.images, img.size() * sizeof(img[0]));
        if (smp.size() != size_t(nd.nsamplers)) bad += " samplers"; else same("samplers", smp.data(), nd.samplers, smp.size() * sizeof(smp[0]));
        const size_t f = offsetof(BcpsNativeDraw, flat);
        same("the rest", reinterpret_cast<const u8*>(&a) + f, reinterpret_cast<const u8*>(&nd) + f, offsetof(BcpsNativeDraw, va_slot) - f);
        if (a.nwbuf != nd.nwbuf) bad += " written"; else for (int i = 0; i < a.nwbuf; i++) same("written", &a.wbuf[i], &nd.wbuf[i], sizeof(nd.wbuf[i]));
        g_tpl.checked.fetch_add(1, std::memory_order_relaxed);
        if (!bad.empty() && g_tpl.differs.fetch_add(1) < 24)
            std::fprintf(stderr, "NATIVE-TPL-CHECK %016llx %016llx differs:%s\n", (unsigned long long)nd.vs_hash, (unsigned long long)nd.ps_hash, bad.c_str());
    }
};
// Draws that went the long way, by what they have.
std::atomic<u32> g_long[10];
void LongNote(const BcpsNativeDraw& nd, bool tpl) {
    bool clear = nd.depth_clear || nd.stencil_clear, written = false;
    for (int i = 0; i < 8; i++) clear |= nd.colour_clear[i] != 0;
    for (int i = 0; i < nd.nimages; i++) written |= nd.images[i].written != 0;
    g_long[nd.tess ? 0 : nd.geometry ? 1 : clear ? 2 : nd.nwbuf ? 3 : written ? 4 : nd.indirect_va ? 5 : !tpl ? 6 : 7].fetch_add(1, std::memory_order_relaxed);
}
void NdSubmit(BcpsNativeDraw& nd, DrawTpl* tpl) {
    char nerr[512] = "";
    static thread_local BcpsDrawPlan plan;
    static const bool brief = [] { const char* e = std::getenv("BCPS_NATIVE_SHORT_DRAW"); return !e || *e != '0'; }();
    if (tpl && brief && g.native_err.empty() && !(bcps_live_bits & 512) && bcps_mt_takes_turn()) {
        BcpsTpl* const t = tpl->brief.Of(nd, tpl->draw_at);
        const int rc = !t ? 1 : bcps_native_open(nerr, sizeof(nerr)) ? -1 : bcps_mt_draw_short(&nd, t, nerr, sizeof(nerr));
        if (rc < 0) g.native_err = nerr[0] ? nerr : "native draw failed";
        if (rc <= 0) return;
    }
    LongNote(nd, tpl != nullptr);
    if (bcps_mt_on()) bcps_mt_plan(&nd, &plan);
    if (!bcps_mt_on() || !bcps_mt_takes_turn() || !g.native_err.empty()) BuilderTurn();
    if (g.native_err.empty()) {
        if (bcps_native_open(nerr, sizeof(nerr)) || (bcps_mt_on() ? bcps_mt_draw(&nd, nerr, sizeof(nerr)) : bcps_native_draw(&nd, nerr, sizeof(nerr)))) {
            g.native_err = nerr[0] ? nerr : "native draw failed";
        }
    }
}
void NdDone(BcpsResult* r, std::chrono::steady_clock::time_point tn0) {
    if (g.native_err.empty()) {
        r->submitted = 1;
        g.native_ok++;
    } else {
        g.native_fail++;
        r->native_err = g.native_err.c_str();
    }
    r->native_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tn0).count();
    t_native_us = r->native_us;
    g_stat_native += r->native_us, g_stat_wait += t_waited;
}

void Draw(const BcpsDraw* d, BcpsResult* r) {
    Lap lap;
    // Offline live-target simulation: run the captured draws as the live path would (persistent targets,
    // direct target sampling), using the reference clear values in newly created targets.
    BcpsDraw sim_draw;
    if (g.native && d && !d->live_targets && std::getenv("BCPS_NATIVE_LIVE_SIM") &&
        *std::getenv("BCPS_NATIVE_LIVE_SIM") == '1') {
        sim_draw = *d;
        sim_draw.live_targets = true;
        sim_draw.colour_active_mask = 0xff;
        sim_draw.depth_active = 1;
        d = &sim_draw;
    }
    std::memset(r, 0, sizeof(*r));
    g.flat_note.clear();
    r->flat_note = "";
    char err[1024] = "";
    if (d->indirect && (d->base_vertex || d->base_instance)) {
        return Refuse(r, "args", fmt::format("indirect draw with nonzero base vertex/instance ({}/{}) not handled",
                                             d->base_vertex, d->base_instance));
    }
    const bool keep = TplFits(d);
    t_how = keep ? nullptr : d->tess ? "k.tess" : d->geometry ? "k.geom" : "k.plain";
    TplSet* const set = keep ? TplFind(d) : nullptr;
    DrawTpl* again = nullptr;
    static thread_local TplSaid said;
    if (set) {
        g.native_err.clear();
        again = TplMake(*set, d, g_tpl_mode == 2 ? said.out : g.out, lap);
        if (!again) {
        } else if (g_tpl.hit.fetch_add(1, std::memory_order_relaxed); g_tpl_mode == 2) said.Keep();
        else {
            const auto tn0 = std::chrono::steady_clock::now();
            g.have_out = false;
            r->ok = true;
            r->step = "done";
            r->reason = r->vs_meta = r->ps_meta = "";
            r->ib = again->nd.ib, r->nib = again->nd.nib, r->table = again->nd.table;
            NdSubmit(again->nd, again);
            NdDone(r, tn0);
            return;
        }
    }
    // State, as a structure (p4g_state without the .ps4 text). Native gfx10 packets use the canonical draw
    // initiator (DMA for indexed, AUTO_INDEX for non-indexed); indirect draws leave PS4's register stale.
    const uint32_t initiator = d->indexed ? 0u : 2u;
    const P4gDraw pd{d->indexed,    d->index_offset, d->num_indices, d->num_instances, initiator,
                     d->index_base, d->index_type,   d->index_size,  d->max_index_size};
    P4gState st_s;
    if (p4g_state_struct(d->regs, d->nregs, &pd, Readable, nullptr, &st_s, err, sizeof(err))) {
        return Refuse(r, "state", err);
    }
    lap(LapStep::State);
    P4gStageArgs a{};
    if (p4g_stage_args(d->regs, d->nregs, &a, err, sizeof(err))) {
        return Refuse(r, "args", err);
    }
    // Targets the shader does not write are not attached: with none left it exports no colour either.
    if (d->live_targets && !(a.live_colours & d->colour_active_mask)) a.aco_col_format = 0;
    lap(LapStep::Args);
    const bool depth_only = d->depth_only != 0;
    std::string why;
    Module* vm = nullptr;
    ModuleUd* vmu = nullptr;
    Module* pm = nullptr;
    Program *vp = nullptr, *pp = nullptr;
    TplTargets tv;
    ModuleUd* pmu = nullptr;
    TessEntry* te = nullptr;
    GeomEntry* ge = nullptr;
    const bool tess = d->tess != 0;
    const bool geometry = d->geometry != 0;
    if (tess && geometry)
        return Refuse(r, "args", "tessellation + geometry pipeline not handled");
    if (!tess && !geometry) {
        VsKey vkey{};
        vkey.w = {u32(d->vs.hash), u32(d->vs.hash >> 32), d->vs.code_dwords, d->vs.user_regs, d->vs.vgprs,
                  d->vs.vgpr_comp_cnt, a.vs_out_cntl, a.step_rate[0], a.step_rate[1], a.vs_fp_modes};
        lap(LapStep::VsKey);
        Program& vprog = g.vs_programs[vkey];
        vp = &vprog;
        vmu = nullptr;
        vm = GetModule(
            vprog, std::span<const u32>(d->vs.user_data, d->vs.user_regs), GivenFlat(d->vs), false, false, r->compiles, why, &vmu, [&] {
                Ps4Proto::Gcn2SpvParams vp;
                vp.code = std::span<const u32>(d->vs.code, d->vs.code_dwords);
                vp.name = u32(d->vs.hash);
                vp.stage = "vs";
                vp.ud.assign(d->vs.user_data, d->vs.user_data + d->vs.user_regs);
                vp.vgprs = d->vs.vgprs;
                vp.input_vgprs = d->vs.vgpr_comp_cnt;
                vp.vs_out_cntl = a.vs_out_cntl;
                vp.step_rates = {a.step_rate[0], a.step_rate[1]};
                vp.fp_modes = a.vs_fp_modes;
                return vp;
            });
        lap(LapStep::VsModule);
        if (!vm) {
            return Refuse(r, "vs", why);
        }
        if (ShadowValidate() && FlatDiffers(d->vs, *vmu, "vs", g.flat_note)) {
            r->flat_mismatch |= 1;
        }
        lap(LapStep::Flat);
        if (!depth_only) {
            AcoSoon(vm, "vs", 0);
            const auto [bu, bb] = vm->prog->BindingEnd();
            PsKey pkey{};
            pkey.h = {u32(d->ps.hash), u32(d->ps.hash >> 32), d->ps.code_dwords, d->ps.user_regs, d->ps.vgprs,
                      a.ps_input_ena, a.ps_input_addr, a.interp, bu, bb, a.col_format, a.aco_col_format,
                      a.z_export_format, a.mrtz_mask, a.front_face_all_bits, a.ps_fp_modes,
                      a.depth_before_shader, a.num_samples};
            const u32 ncntl = a.interp ? std::min(a.interp, 32u) : 0;
            for (u32 i = 0; i < ncntl; i++) pkey.cntl[i] = a.ps_input_cntl[i];
            for (u32 i = 0; i < 8; i++) pkey.cb[i] = a.cb_info[i];
            lap(LapStep::PsKey);
            Program& pprog = g.ps_programs[pkey];
            pp = &pprog;
            pm = GetModule(
                pprog, std::span<const u32>(d->ps.user_data, d->ps.user_regs), GivenFlat(d->ps), true, false, r->compiles, why, &pmu,
                [&] {
                    Ps4Proto::Gcn2SpvParams pp;
                    pp.code = std::span<const u32>(d->ps.code, d->ps.code_dwords);
                    pp.name = u32(d->ps.hash);
                    pp.stage = "ps";
                    pp.ud.assign(d->ps.user_data, d->ps.user_data + d->ps.user_regs);
                    pp.vgprs = d->ps.vgprs;
                    pp.ps_input = a.ps_input_ena;
                    pp.ps_input_addr = a.ps_input_addr;
                    pp.interp = a.interp;
                    pp.cb_info.assign(a.cb_info, a.cb_info + 8);
                    pp.col_format = a.col_format;
                    pp.z_export_format = a.z_export_format;
                    pp.mrtz_mask = a.mrtz_mask;
                    pp.front_face_all_bits = a.front_face_all_bits;
                    pp.fp_modes = a.ps_fp_modes;
                    pp.depth_before_shader = a.depth_before_shader;
                    pp.num_samples = a.num_samples;
                    pp.binding_base = {bu, bb};
                    if (a.interp) {
                        pp.ps_input_cntl.assign(a.ps_input_cntl, a.ps_input_cntl + std::min(a.interp, 32u));
                    }
                    return pp;
                });
            lap(LapStep::PsModule);
            if (!pm) {
                return Refuse(r, "ps", why);
            }
            if (ShadowValidate() && FlatDiffers(d->ps, *pmu, "ps", g.flat_note)) {
                r->flat_mismatch |= 2;
            }
            lap(LapStep::Flat);
        }
        if (!Aco(vm, "vs", 0, why)) {
            return Refuse(r, "vs-aco", why);
        }
        if (!depth_only) {
            if (!Aco(pm, PsStage(a.num_samples), a.aco_col_format, why)) {
                return Refuse(r, "ps-aco", why);
            }
        } else if (!GetNullPs(why)) {
            return Refuse(r, "ps-null", why);
        }
    } else if (tess) {
        TessKey tk{};
        TessKeyInit(tk, d, a);
        auto ti = g.tess_cache.find(tk);
        if (ti != g.tess_cache.end()) {
            // Several specializations can share the static key (different descriptor formats). Try each
            // module's user data walk; a match means the .meta/ABI layout and ACO code are still valid.
            for (auto& ep : ti->second) {
                TessEntry* e = ep.get();
                if (!e->ok) continue;
                bool match = true;
                const BcpsStage* st[4] = {&d->ls, &d->hs, &d->es, &d->ps};
                try {
                    for (int i = 0; i < 4; i++) {
                        if (e->st[i].prog && !e->st[i].prog->Rebind(std::span<const u32>(st[i]->user_data, st[i]->user_regs), GivenFlat(*st[i]))) {
                            match = false;
                            break;
                        }
                    }
                } catch (const Ps4Proto::Error& ex) {
                    match = false;
                }
                if (!match) continue;
                std::string tw, ts;
                if (!RefreshTessMetas(*e, tw, ts)) return Refuse(r, ts.c_str(), tw);
                te = e;
                break;
            }
        }
        if (!te) {
            if (OverBudget()) {
                g.deferred = true;
                return Refuse(r, "tess", "deferred");
            }
            r->compiles++;
            auto ne = std::make_unique<TessEntry>();
            std::string tw, ts;
            const int rc = BuildTessEntry(tk, d, a, *ne, tw, ts);
            if (rc < 0) {
                g.deferred = true;
                return Refuse(r, "tess", "deferred");
            }
            if (rc == 0) return Refuse(r, ts.c_str(), tw);
            if (!RefreshTessMetas(*ne, tw, ts)) return Refuse(r, ts.c_str(), tw);
            TessEntry* raw = ne.get();
            g.tess_cache[tk].push_back(std::move(ne));
            te = raw;
        }
        const BcpsStage* st[4] = {&d->ls, &d->hs, &d->es, &d->ps};
        const char* stn[4] = {"ls", "hs", "es", "ps"};
        const int bits[4] = {4, 8, 16, 2};
        for (int i = 0; i < 4; i++) {
            if (ShadowValidate() && te->st[i].prog && FlatDiffersSpan(*st[i], te->st[i].prog->Flat(), stn[i], g.flat_note)) r->flat_mismatch |= bits[i];
        }
        lap(LapStep::Flat);
    } else {
        GeomKey gk{};
        GeomKeyInit(gk, d, a);
        auto gi = g.geom_cache.find(gk);
        if (gi != g.geom_cache.end()) {
            for (auto& ep : gi->second) {
                GeomEntry* e = ep.get();
                if (!e->ok) continue;
                bool match = true;
                const BcpsStage* st[3] = {&d->es, &d->gs, &d->ps};
                try {
                    for (int i = 0; i < 3; i++) {
                        if (e->st[i].prog && !e->st[i].prog->Rebind(std::span<const u32>(st[i]->user_data, st[i]->user_regs), GivenFlat(*st[i]))) {
                            match = false;
                            break;
                        }
                    }
                } catch (const Ps4Proto::Error& ex) {
                    match = false;
                }
                if (!match) continue;
                std::string tw, ts;
                if (!RefreshGeomMetas(*e, tw, ts)) return Refuse(r, ts.c_str(), tw);
                ge = e;
                break;
            }
        }
        if (!ge) {
            if (OverBudget()) {
                g.deferred = true;
                return Refuse(r, "geom", "deferred");
            }
            r->compiles++;
            auto ne = std::make_unique<GeomEntry>();
            std::string tw, ts;
            const int rc = BuildGeomEntry(gk, d, a, *ne, tw, ts);
            if (rc < 0) {
                g.deferred = true;
                return Refuse(r, "geom", "deferred");
            }
            if (rc == 0) return Refuse(r, ts.c_str(), tw);
            if (!RefreshGeomMetas(*ne, tw, ts)) return Refuse(r, ts.c_str(), tw);
            GeomEntry* raw = ne.get();
            g.geom_cache[gk].push_back(std::move(ne));
            ge = raw;
        }
        const BcpsStage* st[3] = {&d->es, &d->gs, &d->ps};
        const char* stn[3] = {"es", "gs", "ps"};
        const int bits[3] = {1, 4, 2};
        for (int i = 0; i < 3; i++) {
            if (ShadowValidate() && ge->st[i].prog && FlatDiffersSpan(*st[i], ge->st[i].prog->Flat(), stn[i], g.flat_note)) r->flat_mismatch |= bits[i];
        }
        lap(LapStep::Flat);
    }
    lap(LapStep::Aco);
    if (t_ahead) return;
    // Targets.
    P4gTargets t{};
    if (p4g_targets_ext(d->regs, d->nregs, d->colour_extent, Layout, nullptr, &t, err, sizeof(err))) {
        return Refuse(r, "targets", err);
    }
    if (d->live_targets) {
        // Mirror shadPS4's attachment set: registers may still name a stale colour/depth base that the
        // pipeline does not attach (e.g. a depth-only draw with PS null has mrt_mask 0).
        int ncolour = 0;
        for (int i = 0; i < t.ncolour; i++) {
            if ((d->colour_active_mask >> t.colour[i].mrt) & 1) {
                t.colour[ncolour++] = t.colour[i];
            }
        }
        t.ncolour = ncolour;
        if (!(d->colour_active_mask & 1)) {
            t.have_linear = false;
        }
        // Stale raw DB registers may still name a depth target the live pipeline did not attach. Mirror
        // shadPS4 (BeginRendering only binds depth when depth/stencil is enabled and valid): drop it.
        if (!d->depth_active) {
            t.have_depth = false;
        }
    }
    if (g.native && d->live_targets) {
        static int crop_width = -1;
        if (crop_width < 0) crop_width = (std::getenv("BCPS_NATIVE_CROP_WIDTH") &&
                                          std::string(std::getenv("BCPS_NATIVE_CROP_WIDTH")) == "1") ? 1 : 0;
        if (crop_width) {
            const int vpw = NativeViewportWidth(d->regs, d->nregs);
            if (vpw >= 1) {
                for (int i = 0; i < t.ncolour; i++) {
                    P4gColourTarget& c = t.colour[i];
                    if (c.width <= (u32)vpw || c.width > 16384) continue;
                    unsigned vsw = 0, vssw = 0;
                    uint64_t vsize = 0, vsoff = 0;
                    char lerr[256] = "";
                    if (Layout(nullptr, 1 | std::countr_zero(c.samples | 16u) << 8, (unsigned)vpw, c.height, c.bpe, &vsw, &vsize, &vsoff, &vssw, lerr,
                               sizeof(lerr)) || vsw > 31 || vsize > c.size)
                        continue;
                    c.width = (u32)vpw;
                    c.sw_mode = vsw;
                }
            }
        }
        char terr[256] = "";
        for (int i = 0; i < t.ncolour; i++) {
            P4gColourTarget& c = t.colour[i];
            NativeTargetKey key{};
            key.kind = 0;
            key.guest = c.guest_va;
            key.size = c.size;
            key.sw_mode = c.sw_mode;
            key.w = c.width;
            key.h = c.height;
            key.bpe = c.bpe;
            // Not the format: the pixels are bits in the game's memory. The Order draws its scene as sRGB and the interface on top
            // of it as UNORM; with a surface each, the interface lay on that of an earlier frame (2026-12-27).
            key.nfields = c.samples; // the surface of several samples is another
            const u64 va = tv.Va(key, c.size, terr, sizeof(terr));
            if (!va) return Refuse(r, "targets", terr);
            c.va = va;
        }
        if (t.have_depth) {
            P4gDepthTarget& dp = t.depth;
            NativeTargetKey key{};
            key.kind = 1;
            key.guest = dp.guest_va;
            key.guest2 = dp.stencil_guest_va;
            key.size = dp.size;
            key.sw_mode = dp.sw_mode;
            key.stencil_offset = dp.stencil_offset;
            key.stencil_sw_mode = dp.stencil_sw_mode;
            key.w = dp.width;
            key.h = dp.height;
            key.bpe = dp.bpe;
            key.nfields = (u32)dp.nfields | dp.samples << 8;
            const u64 va = tv.Va(key, dp.size, terr, sizeof(terr));
            if (!va) return Refuse(r, "targets", terr);
            dp.va = va;
        }
        if (t.have_linear) {
            const u64 bytes = (u64)t.linear_w * t.linear_h * t.linear_bpe;
            NativeTargetKey key{};
            key.kind = 2;
            key.guest = t.linear_guest_va;
            key.size = bytes;
            key.w = t.linear_w;
            key.h = t.linear_h;
            key.bpe = t.linear_bpe;
            key.format = t.linear_format;
            key.number_type = t.linear_number_type;
            const u64 va = tv.Va(key, bytes, terr, sizeof(terr));
            if (!va) return Refuse(r, "targets", terr);
            t.linear_va = va;
        }
    }
    lap(LapStep::Targets);
    // ps4gfx: structures, no text for the state, the .meta or ps4_aco's .txt. The .meta comes from the
    // user-data snapshot built with the module (no per-draw copy of the large binding array).
    lap(LapStep::Meta);
    if (tess) {
        if (!te || !te->st[2].meta_ok || !te->st[3].meta_ok)
            return Refuse(r, "meta", "more than 96 bindings in the .meta");
    } else if (geometry) {
        if (!ge || !ge->st[0].meta_ok || !ge->st[1].meta_ok || !ge->st[2].meta_ok)
            return Refuse(r, "meta", "more than 96 bindings in the .meta");
    } else if (!vmu->meta_ok || (!depth_only && !pmu->meta_ok)) {
        return Refuse(r, "meta", "more than 96 bindings in the .meta");
    }
    P4gInput in{};
    uint32_t nslot = 0;
    in.state_path = "live.ps4";
    in.outp = "live";
    in.state_s = &st_s;
    if (tess) {
        in.own[0] = "es";
        in.own[1] = "ps";
        in.own_hs = "ls_hs";
        in.own_s[0] = &te->st[2].own;
        in.own_s[1] = &te->st[3].own;
        in.own_hs_s = &te->st[1].own;
        in.own_err[0] = te->st[2].own_err.empty() ? nullptr : te->st[2].own_err.c_str();
        in.own_err[1] = te->st[3].own_err.empty() ? nullptr : te->st[3].own_err.c_str();
        in.own_hs_err = te->st[1].own_err.empty() ? nullptr : te->st[1].own_err.c_str();
        in.meta_s[0] = &te->st[2].meta;
        in.meta_s[1] = &te->st[3].meta;
        in.meta_hs_s = &te->meta_lshs;
        in.flat[0] = d->es.flat;
        in.nflat[0] = d->es.nflat;
        in.flat[1] = d->ps.flat;
        in.nflat[1] = d->ps.nflat;
        in.flat[2] = d->ls.flat;
        in.nflat[2] = d->ls.nflat;
        in.flat[3] = d->hs.flat;
        in.nflat[3] = d->hs.nflat;
    } else if (geometry) {
        in.own[0] = "geom";
        in.own[1] = "ps";
        in.own_s[0] = &ge->geom_own;
        in.own_s[1] = &ge->st[2].own;
        in.own_err[0] = ge->geom_own_err.empty() ? nullptr : ge->geom_own_err.c_str();
        in.own_err[1] = ge->st[2].own_err.empty() ? nullptr : ge->st[2].own_err.c_str();
        in.meta_s[0] = &ge->st[0].meta;
        in.meta_s[1] = &ge->st[2].meta;
        in.meta_gs_s = &ge->st[1].meta;
        in.flat[0] = d->es.flat;
        in.nflat[0] = d->es.nflat;
        in.flat[1] = d->ps.flat;
        in.nflat[1] = d->ps.nflat;
        in.flat[2] = d->gs.flat;
        in.nflat[2] = d->gs.nflat;
    } else {
        in.own[0] = "vs";
        in.own[1] = depth_only ? "null-ps" : "ps";
        in.own_s[0] = &vm->own;
        in.own_s[1] = depth_only ? &g.null_ps.own : &pm->own;
        in.own_err[0] = vm->own_err.empty() ? nullptr : vm->own_err.c_str();
        in.own_err[1] = depth_only ? nullptr : (pm->own_err.empty() ? nullptr : pm->own_err.c_str());
        in.meta_s[0] = vmu->meta_p;
        in.meta_s[1] = depth_only ? &g.null_ps.meta : pmu->meta_p;
        in.flat[0]   = d->vs.flat;
        in.nflat[0]  = d->vs.nflat;
        in.flat[1]   = depth_only ? nullptr : d->ps.flat;
        in.nflat[1]  = depth_only ? 0 : d->ps.nflat;
    }
    in.targets   = &t;
    in.use_colour_active_mask = d->live_targets != 0;
    in.colour_active_mask = d->colour_active_mask;
    in.use_depth_active = d->live_targets != 0;
    in.depth_active = d->depth_active;
    in.no_text = true;
    in.null_ps = depth_only;
    in.readable = Readable;
    in.event_flags = g.exp_events;
    in.use_slots = g.native;
    if (g.native) {
        char nerr[512] = "";
        // Two-thread mode builds for slot 0; the second thread picks the slot and moves the draw there.
        if (bcps_native_open(nerr, sizeof(nerr)) ||
            (!bcps_mt_on() && bcps_native_prepare_slot(&nslot, nerr, sizeof(nerr)))) {
            g.have_out = false;
            return Refuse(r, "native", nerr[0] ? nerr : "native slot setup failed");
        }
        in.va_slot = nslot;
    }
    const int rc = p4g_build(&in, &g.out, err, sizeof(err));
    lap(LapStep::Build);
    if (rc) {
        g.have_out = false;
        return Refuse(r, "build", err);
    }
    static const bool tt_check = [] { const char* e = std::getenv("BCPS_NATIVE_TT_CHECK"); return e && *e == '1'; }();
    if (tt_check && in.use_slots && in.va_slot == 0) { // a rebased slot 0 draw must equal one built for the slot
        static P4gOutput direct{};
        static std::vector<uint32_t> ib;
        static unsigned slot = 1, bad = 0, n = 0;
        slot = slot % 255 + 1;
        in.va_slot = slot;
        char cerr[256] = "";
        if (!p4g_build(&in, &direct, cerr, sizeof(cerr))) {
            uint8_t table[P4G_TABLE_FLAT];
            const size_t tbn = g.out.table_bytes;
            ib.assign(g.out.ib, g.out.ib + g.out.nib);
            std::memcpy(table, g.out.table, tbn);
            const int np = p4g_rebase_slot(ib.data(), ib.size(), table, tbn, slot);
            const bool same = ib.size() == direct.nib && !std::memcmp(ib.data(), direct.ib, direct.nib * 4) &&
                              !std::memcmp(table, direct.table, tbn) &&
                              (!(tess || geometry) || !std::memcmp(g.out.ringdesc, direct.ringdesc, 4096));
            n++;
            if (!same && bad++ < 8)
                std::fprintf(stderr, "NATIVE-TT-CHECK slot %u: rebased draw differs (%d patches, tess %d geom %d)\n", slot,
                             np, tess ? 1 : 0, geometry ? 1 : 0);
            if (n % 100000 == 0) std::fprintf(stderr, "NATIVE-TT-CHECK %u draws, %u differ\n", n, bad);
        }
        in.va_slot = 0;
    }
    if (ShadowValidate() && p4g_check_ib(&in, &g.out, err, sizeof(err))) {
        g.have_out = false;
        return Refuse(r, "address", err);
    }
    lap(LapStep::Address);
    if (DrawStatOn() && !tess && !geometry) DrawStat(d, st_s, t, vmu, depth_only ? nullptr : pmu);
    g.have_out = true;
    r->ok = true;
    r->step = "done";
    r->reason = "";
    r->ib = g.out.ib;
    r->nib = g.out.nib;
    r->table = g.out.table;
    if (tess) {
        r->vs_meta = "";
        r->ls_meta = g.meta_text ? te->st[0].meta_text.c_str() : "";
        r->hs_meta = g.meta_text ? te->st[1].meta_text.c_str() : "";
        r->es_meta = g.meta_text ? te->st[2].meta_text.c_str() : "";
        r->ps_meta = g.meta_text ? te->st[3].meta_text.c_str() : "";
    } else if (geometry) {
        r->vs_meta = "";
        r->ls_meta = "";
        r->hs_meta = "";
        r->es_meta = g.meta_text ? ge->st[0].meta_text.c_str() : "";
        r->gs_meta = g.meta_text ? ge->st[1].meta_text.c_str() : "";
        r->ps_meta = g.meta_text ? ge->st[2].meta_text.c_str() : "";
    } else {
        r->vs_meta = g.meta_text ? vmu->meta_text.c_str() : "";
        r->ps_meta = (g.meta_text && !depth_only) ? pmu->meta_text.c_str() : "";
    }
    g.native_err.clear();
    if (g.native) {
        const auto tn0 = std::chrono::steady_clock::now();
        auto& nimgs = g_scratch_nimgs;
        auto& nsamplers = g_scratch_nsamplers;
        nimgs.clear();
        nsamplers.clear();
        if (tess) {
            const char* sn[4] = {"ls", "hs", "es", "ps"};
            for (int i = 0; i < 4 && g.native_err.empty(); i++) {
                if (!te->st[i].native_meta_ok) {
                    g.native_err = fmt::format("{} native meta: {}", sn[i],
                                               te->st[i].native_meta_err.empty() ? std::string("unavailable")
                                                                                 : te->st[i].native_meta_err);
                    break;
                }
                nimgs.insert(nimgs.end(), te->st[i].nimages.begin(), te->st[i].nimages.end());
                nsamplers.insert(nsamplers.end(), te->st[i].nsamplers.begin(), te->st[i].nsamplers.end());
            }
        } else if (geometry) {
            const char* sn[3] = {"es", "gs", "ps"};
            for (int i = 0; i < 3 && g.native_err.empty(); i++) {
                if (!ge->st[i].native_meta_ok) {
                    g.native_err = fmt::format("{} native meta: {}", sn[i],
                                               ge->st[i].native_meta_err.empty() ? std::string("unavailable")
                                                                                 : ge->st[i].native_meta_err);
                    break;
                }
                nimgs.insert(nimgs.end(), ge->st[i].nimages.begin(), ge->st[i].nimages.end());
                nsamplers.insert(nsamplers.end(), ge->st[i].nsamplers.begin(), ge->st[i].nsamplers.end());
            }
        } else if (!vmu->native_meta_ok) {
            g.native_err = "vs native meta: " + (vmu->native_meta_err.empty() ? std::string("unavailable") : vmu->native_meta_err);
        } else if (!depth_only && !pmu->native_meta_ok) {
            g.native_err = "ps native meta: " + (pmu->native_meta_err.empty() ? std::string("unavailable") : pmu->native_meta_err);
        } else {
            nimgs.insert(nimgs.end(), vmu->nimages.begin(), vmu->nimages.end());
            nsamplers.insert(nsamplers.end(), vmu->nsamplers.begin(), vmu->nsamplers.end());
            if (!depth_only) {
                nimgs.insert(nimgs.end(), pmu->nimages.begin(), pmu->nimages.end());
                nsamplers.insert(nsamplers.end(), pmu->nsamplers.begin(), pmu->nsamplers.end());
            }
        }
        if (g.native_err.empty()) {
            if (tess) {
                if (te->st[1].code.empty() || te->st[2].code.empty() || te->st[3].code.empty())
                    g.native_err = "compiled tessellation code missing for native submission";
            } else if (geometry) {
                if (ge->code_main.empty() || ge->code_copy.empty() || ge->st[2].code.empty())
                    g.native_err = "compiled geometry code missing for native submission";
            } else if (vm->code.empty() || (!depth_only && pm->code.empty()) ||
                       (depth_only && g.null_ps.code.empty())) {
                g.native_err = "compiled code missing for native submission";
            }
        }
        if (g.native_err.empty()) {
            // Cleared by hand: the target layouts are 3 KB and their valid flags say which ones count.
            static thread_local BcpsNativeDraw nd;
            std::memset(&nd, 0, offsetof(BcpsNativeDraw, colour_ps4_tl));
            std::memset(nd.colour_ps4_tl_valid, 0, offsetof(BcpsNativeDraw, depth_ps4_tl) - offsetof(BcpsNativeDraw, colour_ps4_tl_valid));
            std::memset(&nd.depth_ps4_tl_valid, 0, sizeof(nd) - offsetof(BcpsNativeDraw, depth_ps4_tl_valid));
            nd.va_slot = nslot;
            nd.ib = g.out.ib;
            nd.nib = g.out.nib;
            nd.table = g.out.table;
            if (tess) {
                nd.tess = true;
                nd.code[0] = te->st[2].code.data();
                nd.code_dw[0] = te->st[2].code.size();
                nd.code[1] = te->st[3].code.data();
                nd.code_dw[1] = te->st[3].code.size();
                nd.code_hs = te->st[1].code.data();
                nd.code_hs_dw = te->st[1].code.size();
                nd.meta[0] = &te->st[2].meta;
                nd.meta[1] = &te->st[3].meta;
                nd.meta_hs = &te->meta_lshs;
                nd.ringdesc = g.out.ringdesc;
                nd.tess_total_ring_size = g.out.tess_total_ring_size;
                nd.tess_offchip_param = g.out.tess_offchip_param;
                nd.flat[2] = d->ls.flat;
                nd.nflat[2] = d->ls.nflat;
                nd.flat[3] = d->hs.flat;
                nd.nflat[3] = d->hs.nflat;
                nd.flat[0] = d->es.flat;
                nd.nflat[0] = d->es.nflat;
                nd.flat[1] = d->ps.flat;
                nd.nflat[1] = d->ps.nflat;
            } else if (geometry) {
                nd.geometry = true;
                nd.code[0] = ge->code_copy.data();
                nd.code_dw[0] = ge->code_copy.size();
                nd.code[1] = ge->st[2].code.data();
                nd.code_dw[1] = ge->st[2].code.size();
                nd.code_hs = ge->code_main.data();
                nd.code_hs_dw = ge->code_main.size();
                nd.meta[0] = &ge->st[0].meta;
                nd.meta[1] = &ge->st[2].meta;
                nd.meta_gs = &ge->st[1].meta;
                nd.ringdesc = g.out.ringdesc;
                nd.flat[2] = d->gs.flat;
                nd.nflat[2] = d->gs.nflat;
                nd.flat[0] = d->es.flat;
                nd.nflat[0] = d->es.nflat;
                nd.flat[1] = d->ps.flat;
                nd.nflat[1] = d->ps.nflat;
            } else {
                nd.code[0] = vm->code.data();
                nd.code_dw[0] = vm->code.size();
                nd.code[1] = depth_only ? g.null_ps.code.data() : pm->code.data();
                nd.code_dw[1] = depth_only ? g.null_ps.code.size() : pm->code.size();
                nd.meta[0] = vmu->meta_p;
                nd.meta[1] = depth_only ? &g.null_ps.meta : pmu->meta_p;
                nd.flat[0] = d->vs.flat;
                nd.nflat[0] = d->vs.nflat;
                nd.flat[1] = depth_only ? nullptr : d->ps.flat;
                nd.nflat[1] = depth_only ? 0 : d->ps.nflat;
            }
            nd.targets = &t;
            for (int i = 0; i < t.ncolour && i < 8; i++) {
                const P4gColourTarget& c = t.colour[i];
                if (c.samples <= 1 && ColourTiling(c, &nd.colour_ps4_tl[c.mrt])) {
                    nd.colour_ps4_tl_valid[c.mrt] = SliceTurn(&nd.colour_ps4_tl[c.mrt], c.slice);
                }
            }
            if (t.have_depth && t.depth.samples <= 1 && t.depth.tile_mode != 8 && t.depth.tile_mode != 31 &&
                Ps4Proto::TargetTiling(t.depth.width, t.depth.height, t.depth.bpe, t.depth.tile_mode,
                                       &nd.depth_ps4_tl)) {
                nd.depth_ps4_tl_valid = SliceTurn(&nd.depth_ps4_tl, t.depth.slice);
            }
            if (t.have_depth && t.depth.samples <= 1 && t.depth.nfields == 5 && t.depth.stencil_guest_va && t.depth.stencil_tile_mode < 8 &&
                Ps4Proto::TargetTiling(t.depth.width, t.depth.height, 1, t.depth.stencil_tile_mode, &nd.stencil_ps4_tl)) {
                nd.stencil_ps4_tl_valid = SliceTurn(&nd.stencil_ps4_tl, t.depth.slice);
            }
            NdDraw(nd, d);
            if (g_ftrace) {
                std::fprintf(g_ftrace, "draw vs %llx ps %llx n %u inst %u", (unsigned long long)d->vs.hash,
                             (unsigned long long)d->ps.hash, d->num_indices, d->num_instances);
                for (int i = 0; i < t.ncolour && i < 8; i++)
                    std::fprintf(g_ftrace, " c%d=%llx %ux%ux%u", t.colour[i].mrt, (unsigned long long)t.colour[i].guest_va,
                                 t.colour[i].width, t.colour[i].height, t.colour[i].bpe);
                if (t.have_depth) std::fprintf(g_ftrace, " z=%llx %ux%u", (unsigned long long)t.depth.guest_va, t.depth.width, t.depth.height);
                if (d->num_indices <= 6 || !d->indexed) {
                    TraceMeta(nd.meta[0], "vs");
                    TraceMeta(nd.meta[1], "ps");
                }
                std::fputc('\n', g_ftrace);
            }
            if (again) said.Compare(*again, nd, t);
            if (keep && g.native_err.empty()) TplKeep(d, vp, pp, vm, depth_only ? nullptr : pm, tv, t, nd);
            NdSubmit(nd, nullptr);
        }
        NdDone(r, tn0);
    }
}

static void ComputeRawDesc(uint64_t va, uint64_t size, uint8_t* dst) {
    const uint32_t d[4] = {(uint32_t)va, (uint32_t)(va >> 32) & 0xffffu, (uint32_t)size,
                           4u | 5u << 3 | 6u << 6 | 7u << 9 | 22u << 12 | 1u << 24 | 3u << 28};
    std::memcpy(dst, d, 16);
}

void RefuseCompute(BcpsComputeResult* r, const char* step, const std::string& why) {
    g.reason = why;
    std::replace(g.reason.begin(), g.reason.end(), '\n', ' ');
    r->ok = false;
    r->step = step;
    r->reason = g.reason.c_str();
    if (g.deferred) {
        r->step = "budget";
        g.compute_deferred++;
        g.frame_deferred++;
        g.total_deferred++;
        return;
    }
    CountRefusal(std::string("compute ") + step, g.now_hash);
}

void Compute(const BcpsCompute* c, BcpsComputeResult* r) {
    std::memset(r, 0, sizeof(*r));
    g.flat_note.clear();
    r->flat_note = "";
    char err[1024] = "";
    g.now_hash = c ? c->hash : 0;
    if (!c || !c->code || !c->code_dwords || !c->user_data || c->user_regs > 16) {
        return RefuseCompute(r, "cs", "incomplete compute state");
    }
    if (!c->indirect_va && (c->start[0] >= c->dim[0] || c->start[1] >= c->dim[1] || c->start[2] >= c->dim[2])) {
        r->ok = r->submitted = true; // begins where it ends: no groups
        return;
    }
    g.cs_module_us = g.cs_flat_us = g.cs_aco_us = g.cs_build_us = g.cs_detail_us = 0;
    auto phase = [](std::chrono::steady_clock::time_point& t) {
        const auto now = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(now - t).count();
        t = now;
        return us;
    };
    std::string why;
    CsKey key{};
    key.w = {u32(c->hash), u32(c->hash >> 32), c->code_dwords, c->user_regs, c->vgprs, c->lds,
             c->num_thread[0], c->num_thread[1], c->num_thread[2], c->tgid_enable, 0, 0};
    Program& prog = g.cs_programs[key];
    ModuleUd* mu = nullptr;
    auto pt = std::chrono::steady_clock::now();
    Module* m = GetModule(
        prog, std::span<const u32>(c->user_data, c->user_regs),
        UseGivenFlat() && c->flat ? std::span<const u32>(c->flat, c->nflat) : std::span<const u32>{}, false, true, r->compiles, why, &mu, [&] {
            Ps4Proto::Gcn2SpvParams p;
            p.code = std::span<const u32>(c->code, c->code_dwords);
            p.stage = "cs";
            p.ud.assign(c->user_data, c->user_data + c->user_regs);
            p.wg.assign(c->num_thread, c->num_thread + 3);
            p.tgid = {(c->tgid_enable & 1u) ? 1u : 0u, (c->tgid_enable & 2u) ? 1u : 0u,
                      (c->tgid_enable & 4u) ? 1u : 0u, (c->tgid_enable & 8u) ? 1u : 0u};
            p.vgprs = c->vgprs;
            p.lds = c->lds;
            return p;
        });
    g.cs_module_us += phase(pt);
    if (!m) return RefuseCompute(r, "cs", why);
    BcpsStage cs_stage{};
    cs_stage.user_regs = c->user_regs;
    cs_stage.flat = c->flat;
    cs_stage.nflat = c->nflat;
    if (ShadowValidate() && FlatDiffers(cs_stage, *mu, "cs", g.flat_note)) r->flat_mismatch = 1;
    g.cs_flat_us += phase(pt);
    if (!Aco(m, "cs", 0, why)) return RefuseCompute(r, "cs-aco", why);
    if (t_ahead) return;
    g.cs_aco_us += phase(pt);
    if (!m->cs_own.ok) return RefuseCompute(r, "cs-aco", m->cs_err.empty() ? "bad compute ABI text" : m->cs_err);
    if (!m->cs_err.empty()) return RefuseCompute(r, "cs-aco", m->cs_err);
    const ComputeOwn& o = m->cs_own;
    if (m->code.empty()) return RefuseCompute(r, "cs-aco", "compiled compute code missing");
    if (o.slot != 32) return RefuseCompute(r, "cs-aco", fmt::format("compute table slot {} (32 required)", o.slot));
    if (o.wave_size != 64 || o.scratch) {
        return RefuseCompute(r, "cs-aco", fmt::format("unsupported compute shader (wave {}, scratch {})", o.wave_size,
                                                      o.scratch));
    }
    if (o.push_offset > BCPS_NATIVE_FLAT_OFFSET) {
        return RefuseCompute(r, "cs-aco", "compute push data overlaps the flat buffer");
    }
    const u32 user_sgprs = (o.rsrc2 >> 1) & 0x1fu;
    if (user_sgprs != 2) {
        return RefuseCompute(r, "cs-aco", fmt::format("compute own ABI uses {} user SGPRs (2 required)", user_sgprs));
    }
    const u32 lds_alloc = ((o.rsrc2 >> 15) & 0x1ffu) * 512u;
    // What our own code was compiled with counts: the PS4's register may ask for more than the shader touches.
    if (lds_alloc > 65536u) {
        return RefuseCompute(r, "cs-aco", fmt::format("compute LDS {} (PS4 {}) is more than there is", lds_alloc, c->lds));
    }
    for (int i = 0; i < 3; i++) {
        if (o.num_thread[i] && o.num_thread[i] != c->num_thread[i]) {
            return RefuseCompute(r, "cs-aco", "compute workgroup size differs from the compiled shader");
        }
    }
    if (!mu->meta_ok || !mu->native_meta_ok) {
        return RefuseCompute(r, "cs-meta", mu->native_meta_err.empty() ? "compute meta unavailable"
                                                                       : mu->native_meta_err);
    }
    if (!g.native) {
        r->ok = true;
        r->step = "done";
        return;
    }
    auto bt = std::chrono::steady_clock::now();
    uint32_t top = 0;
    for (int bi = 0; bi < mu->meta_p->nbind; bi++) top = std::max<uint32_t>(top, mu->meta_p->bind[bi].index + 1);
    if (top > P4G_BIND_MAX) return RefuseCompute(r, "cs-build", fmt::format("{} bindings: more than the table holds", top));
    // The flat words: under the push data where they fit, otherwise after all bindings.
    const bool flat_far = mu->flat.size() * 4u > 4096u - BCPS_NATIVE_FLAT_OFFSET;
    const uint32_t flat_at = flat_far ? P4G_TABLE_FLAT : BCPS_NATIVE_FLAT_OFFSET;
    uint32_t table_bytes = flat_far ? uint32_t(P4G_TABLE_FLAT + mu->flat.size() * 4u) : P4G_TABLE_BYTES(top);
    // DS_ORDERED_COUNT: the counters that put the groups in order start at zero in every dispatch; they lie behind the
    // table, which every dispatch has to itself.
    uint32_t ordered_at = 0;
    for (int bi = 0; bi < mu->meta_p->nbind; bi++) {
        if (mu->meta_p->bind[bi].type != P4G_BIND_ORDERED_COUNT || ordered_at) continue;
        ordered_at = (table_bytes + 63u) & ~63u;
        table_bytes = ordered_at + 128u;
    }
    if (table_bytes > P4G_TABLE_MAX) return RefuseCompute(r, "cs-build", "compute flat buffer too large for the table");
    uint8_t table[P4G_TABLE_MAX];
    std::memset(table, 0, table_bytes);
    std::vector<BcpsNativeImage> ro_images, wr_images;
    std::vector<BcpsNativeBuffer> buffers;
    int image_idx = 0;
    for (int bi = 0; bi < mu->meta_p->nbind; bi++) {
        const P4gMetaBind& b = mu->meta_p->bind[bi];
        const int slot = int(b.index);
        switch (b.type) {
        case P4G_BIND_GUEST: {
            if (!b.has_sharp || b.navail < 3) {
                return RefuseCompute(r, "cs-build", fmt::format("guest binding {} has no sharp", slot));
            }
            const uint64_t base = uint64_t(b.words[0]) | (uint64_t(b.words[1] & 0xFFF) << 32);
            const uint32_t stride = (b.words[1] >> 16) & 0x3FFF;
            const uint64_t size = P4gVBytes(b.words);
            if (!size) break; // nothing there: a null descriptor, reads give zero
            if (!base || size > 0xffffffffull) {
                return RefuseCompute(r, "cs-build", fmt::format("guest binding {} has bad range", slot));
            }
            if (b.written) {
                // Native mode copies to a writable shadow BO and writes the range back after WAIT_CS.
                BcpsNativeBuffer nb{slot, base, size};
                buffers.push_back(nb);
            } else {
                if (!Readable(nullptr, base, size)) {
                    return RefuseCompute(r, "cs-build",
                                         fmt::format("guest binding {} at {:#x}+{} is not readable", slot, base, size));
                }
                ComputeRawDesc(base, size, table + P4G_BIND_AT(slot));
            }
            break;
        }
        case P4G_BIND_FLATBUF: {
            const auto& fw = mu->flat;
            if (fw.empty()) {
                return RefuseCompute(r, "cs-build", "compute shader has no flat buffer");
            }
            std::memcpy(table + flat_at, fw.data(), fw.size() * 4u);
            ComputeRawDesc(BCPS_NATIVE_TABLE_VA + flat_at, fw.size() * 4ull, table + P4G_BIND_AT(slot));
            break;
        }
        case P4G_BIND_IMAGE: {
            if (!b.has_sharp || b.navail < 8 || image_idx >= int(mu->nimages.size())) {
                return RefuseCompute(r, "cs-build", fmt::format("image binding {} has incomplete meta", slot));
            }
            const BcpsNativeImage ni = mu->nimages[image_idx++];
            if (b.written) wr_images.push_back(ni);
            else ro_images.push_back(ni);
            break;
        }
        case P4G_BIND_ORDERED_COUNT:
            ComputeRawDesc(BCPS_NATIVE_TABLE_VA + ordered_at, 128, table + P4G_BIND_AT(slot));
            break;
        case P4G_BIND_GDS:
            // shadPS4's internal 64 KB GDS buffer: the native runtime points this slot at its own persistent BO.
            break;
        case P4G_BIND_SAMPLER:
            if (!b.has_sharp || b.navail < 4) {
                return RefuseCompute(r, "cs-meta", fmt::format("sampler binding {} has no sharp", slot));
            }
            break;
        default:
            return RefuseCompute(r, "cs-build", fmt::format("compute binding {} type {} is not handled yet", slot,
                                                            int(b.type)));
        }
    }
    if (image_idx != int(mu->nimages.size())) {
        return RefuseCompute(r, "cs-build", "compute image bindings differ from native meta");
    }
    g.cs_build_us += phase(bt);
    const auto tn0 = std::chrono::steady_clock::now();
    BcpsNativeCompute nc{};
    nc.guest_sync = c->guest_sync, nc.guest_cmd = c->guest_cmd;
    nc.table = table;
    nc.table_bytes = table_bytes;
    nc.meta = mu->meta_p;
    nc.code = m->code.data();
    nc.code_dw = m->code.size();
    nc.rsrc1 = o.rsrc1;
    nc.rsrc2 = o.rsrc2;
    nc.rsrc3 = o.rsrc3;
    nc.resource_limits = o.resource_limits;
    nc.user_sgprs = user_sgprs;
    std::memcpy(nc.num_thread, c->num_thread, sizeof(nc.num_thread));
    std::memcpy(nc.dim, c->dim, sizeof(nc.dim));
    std::memcpy(nc.start, c->start, sizeof(nc.start));
    nc.images = ro_images.empty() ? nullptr : ro_images.data();
    nc.nimages = int(ro_images.size());
    nc.wimages = wr_images.empty() ? nullptr : wr_images.data();
    nc.nwimages = int(wr_images.size());
    static thread_local std::vector<BcpsNativeSampler> smp;
    smp = mu->nsamplers;
    ResolveBorders(smp.data(), smp.size(), c->border_base, true);
    nc.samplers = smp.empty() ? nullptr : smp.data();
    nc.nsamplers = int(mu->nsamplers.size());
    nc.buffers = buffers.empty() ? nullptr : buffers.data();
    nc.nbuffers = int(buffers.size());
    nc.readable = Readable;
    nc.readable_user = nullptr;
    nc.prog_hash = c->hash;
    nc.indirect_va = c->indirect_va;
    nc.gpu_part = GpuPart();
    if (g_ftrace) {
        std::fprintf(g_ftrace, "comp %llx dim %ux%ux%u", (unsigned long long)c->hash, c->dim[0], c->dim[1], c->dim[2]);
        TraceMeta(mu->meta_p, "cs");
        std::fputc('\n', g_ftrace);
    }
    if (CsDetailOn()) {
        const auto cd0 = std::chrono::steady_clock::now();
        std::string d = fmt::format("dim {}x{}x{} tg {}x{}x{}", c->dim[0], c->dim[1], c->dim[2],
                                    c->num_thread[0], c->num_thread[1], c->num_thread[2]);
        for (const auto& b : buffers) {
            d += fmt::format(" buf{} {}B@{}", b.slot, b.size, (unsigned long long)(b.base & 0xffffffffull));
            g.cs_det_bufs.emplace_back(b.base, b.size);
        }
        for (const auto& im : wr_images) {
            const auto& tl = im.tiling;
            d += fmt::format(" img{} type{} {}x{}x{} {}b lv{} bl{} sm{} t{} base{}", im.slot, im.sharp[3] >> 28,
                             tl.width, tl.height, tl.layers, tl.bits, tl.levels, tl.block, tl.samples,
                             (im.sharp[3] >> 20) & 0x1fu, (unsigned long long)(im.base & 0xffffffffull));
            g.cs_det_imgs.emplace_back(im.base, (uint64_t)tl.width << 32 | tl.height);
        }
        g.cs_detail = std::move(d);
        g.cs_detail_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - cd0).count();
    }
    char nerr[512] = "";
    BuilderTurn();
    if (bcps_native_open(nerr, sizeof(nerr)) || (bcps_mt_on() ? bcps_mt_compute(&nc, nerr, sizeof(nerr)) : bcps_native_compute(&nc, nerr, sizeof(nerr)))) {
        g.native_err = nerr[0] ? nerr : "native compute failed";
        r->native_err = g.native_err.c_str();
        r->native_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tn0).count();
        g.native_fail++;
        g.compute_fail++;
        r->ok = true;
        r->step = "cs-native";
        r->reason = "";
        return;
    }
    r->native_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tn0).count();
    g.native_ok++;
    g.compute_ok++;
    r->submitted = 1;
    r->ok = true;
    r->step = "done";
    r->reason = "";
}

void Summary(const char* title) {
    if (!g.log) {
        return;
    }
    std::fprintf(g.log,
                 "== %s: %llu frames, %llu draws looked at (%llu unseen: budget), %llu native (%.1f%%), %llu deferred "
                 "(budget), %llu compiles, %.1f ms in the shadow, longest frame %.1f ms\n",
                 title, (unsigned long long)g.frames, (unsigned long long)g.total.draws,
                 (unsigned long long)g.total_unseen, (unsigned long long)g.total.ok,
                 g.total.draws ? 100.0 * g.total.ok / g.total.draws : 0.0, (unsigned long long)g.total_deferred,
                 (unsigned long long)g.total.compiles, g.total.us / 1000, g.max_frame_us / 1000);
    u64 pairs_ok = 0;
    for (const auto& [k, ok] : g.pairs) pairs_ok += ok;
    std::fprintf(g.log, "   shader pairs: %zu seen, %llu drawn natively at least once; compile server started %llu times\n",
                 g.pairs.size(), (unsigned long long)pairs_ok, (unsigned long long)g.server_starts);
    if (!g.cache_dir.empty())
        std::fprintf(g.log, "   shader cache: %llu hits, %llu misses (%s)\n", (unsigned long long)g.cache_hits,
                     (unsigned long long)g.cache_misses, g.cache_dir.c_str());
    if (g.native)
        std::fprintf(g.log, "   native submission: %llu submitted, %llu failed\n", (unsigned long long)g.native_ok,
                     (unsigned long long)g.native_fail);
    if (g.computes || g.compute_ok || g.compute_fail)
        std::fprintf(g.log,
                     "   compute dispatches: %llu looked at, %llu submitted, %llu failed, %llu deferred, %.1f ms total\n",
                     (unsigned long long)g.computes, (unsigned long long)g.compute_ok,
                     (unsigned long long)g.compute_fail, (unsigned long long)g.compute_deferred, g.compute_us / 1000);
    if (!g.cs_stats.empty()) {
        std::vector<std::pair<u64, const State::CsStat*>> cs_by_time;
        for (const auto& [h, s] : g.cs_stats) cs_by_time.emplace_back(h, &s);
        std::sort(cs_by_time.begin(), cs_by_time.end(),
                  [](const auto& a, const auto& b) { return a.second->total_us > b.second->total_us; });
        std::fprintf(g.log, "   compute by shader (top %zu of %zu):\n", std::min<size_t>(cs_by_time.size(), 16),
                     cs_by_time.size());
        for (size_t i = 0; i < cs_by_time.size() && i < 16; i++) {
            const auto [h, s] = cs_by_time[i];
            std::fprintf(g.log, "     %016llx: %llu calls, %llu submitted, %llu refused, %llu failed; %.1f ms "
                                "(native %.1f, module %.1f, flat %.1f, aco %.1f, build %.1f)%s%s\n",
                         (unsigned long long)h, (unsigned long long)s->calls, (unsigned long long)s->submitted,
                         (unsigned long long)s->refused, (unsigned long long)s->failed, s->total_us / 1000,
                         s->native_us / 1000, s->module_us / 1000, s->flat_us / 1000, s->aco_us / 1000,
                         s->build_us / 1000, s->last_reason.empty() ? "" : " last: ", s->last_reason.c_str());
            if (!s->detail.empty())
                std::fprintf(g.log, "       %s (unique bases: %zu buffers, %zu images)\n", s->detail.c_str(),
                             s->buf_bases.size(), s->img_bases.size());
        }
    }
    std::string steps;
    for (size_t i = 0; i < size_t(LapStep::Count); i++) {
        if (g.step_us[i] > 0)
            steps += fmt::format(" {} {:.0f} (longest {:.1f}),", kLapNames[i], g.step_us[i] / 1000,
                                 g.step_max_us[i] / 1000);
    }
    if (!steps.empty()) std::fprintf(g.log, "   ms per step:%s\n", steps.substr(0, steps.size() - 1).c_str());
    std::vector<std::pair<u64, std::string>> top;
    for (const auto& [k, n] : g.refusals) top.emplace_back(n, k);
    std::sort(top.rbegin(), top.rend());
    for (size_t i = 0; i < top.size() && i < 40; i++) {
        std::fprintf(g.log, "   %8llu  %s\n", (unsigned long long)top[i].first, top[i].second.c_str());
        for (const auto& e : g.refusal_ex[top[i].second]) std::fprintf(g.log, "               %s\n", e.c_str());
    }
    std::fflush(g.log);
}

std::atomic<u32> g_frame_at{0}; // frames of the command thread
u32 VportReg(int which) { // word index of XSCALE, XOFFSET, YSCALE, YOFFSET
    static const std::array<u32, 4> at = [] {
        const Rdb* db = p4g_rdb_gfx7();
        std::array<u32, 4> a{};
        const char* n[4] = {"PA_CL_VPORT_XSCALE", "PA_CL_VPORT_XOFFSET", "PA_CL_VPORT_YSCALE", "PA_CL_VPORT_YOFFSET"};
        for (int i = 0; i < 4; i++) a[i] = RdbFind(db, n[i])->off / 4;
        return a;
    }();
    return at[which];
}
float RegF(const BcpsDraw* d, int which) {
    float f;
    std::memcpy(&f, d->regs + VportReg(which), 4);
    return f;
}
// We changed the command thread's registers for a while, or put them back: noted as the game's own writes are.
void NoteRegs(u64* dirty, const u32* at, size_t n) {
    for (size_t i = 0; dirty && i < n; i++)
        if (at[i] >= 0xA000 && at[i] < 0xA400) dirty[1] |= 1ull << ((at[i] - 0xA000) >> 4);
        else dirty[0] = dirty[1] = ~0ull;
}
void DrawOne(const BcpsDraw* d, BcpsResult* r) {
    g.now_hash = d->ps.hash;
    if (!g.open) {
        std::memset(r, 0, sizeof(*r));
        r->step = "open";
        r->reason = "bcps_shadow_open was not called";
        return;
    }
    if (!g.inproc && g.aco_async) Pump();
    if (!LookAt()) {
        std::memset(r, 0, sizeof(*r));
        r->step = "unseen";
        r->reason = "";
        r->flat_note = "";
        return;
    }
    g.pos++;
    const auto t0 = std::chrono::steady_clock::now();
    g.call_t0 = t0;
    g.deferred = false;
    try { // nothing may escape into the game
        Draw(d, r);
    } catch (const std::exception& e) {
        Refuse(r, "exception", e.what());
    } catch (...) {
        Refuse(r, "exception", "unknown");
    }
    r->flat_note = g.flat_note.c_str();
    r->us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    for (Stats* s : {&g.frame, &g.total}) {
        s->draws++;
        s->ok += r->ok;
        s->compiles += r->compiles;
        s->us += r->us;
    }
    bool& p = g.pairs[{d->vs.hash, d->ps.hash}];
    p = p || r->ok;
}

void ComputeOne(const BcpsCompute* c, BcpsComputeResult* r) {
    std::memset(r, 0, sizeof(*r));
    if (!g.open) {
        r->step = "open";
        r->reason = "bcps_shadow_open was not called";
        return;
    }
    if (!g.inproc && g.aco_async) Pump();
    if (!LookAt()) {
        r->step = "unseen";
        r->reason = "";
        r->flat_note = "";
        return;
    }
    g.pos++;
    const auto t0 = std::chrono::steady_clock::now();
    g.call_t0 = t0;
    g.deferred = false;
    g.computes++;
    g.cs_detail.clear();
    g.cs_det_bufs.clear();
    g.cs_det_imgs.clear();
    try {
        Compute(c, r);
    } catch (const std::exception& e) {
        RefuseCompute(r, "exception", e.what());
    } catch (...) {
        RefuseCompute(r, "exception", "unknown");
    }
    r->flat_note = g.flat_note.c_str();
    r->us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    g.compute_us += r->us;
    g.frame_compute_us += r->us;
    g.frame_cs_module_us += g.cs_module_us;
    g.frame_cs_flat_us += g.cs_flat_us;
    g.frame_cs_aco_us += g.cs_aco_us;
    g.frame_cs_build_us += g.cs_build_us;
    g.frame_cs_detail_us += g.cs_detail_us;
    g.frame_cs_native_us += r->native_us;
    g.frame_cs_calls++;
    g.total.compiles += r->compiles;
    g.frame.compiles += r->compiles;
    auto& cs = g.cs_stats[c ? c->hash : 0];
    cs.calls++;
    cs.total_us += r->us;
    cs.native_us += r->native_us;
    cs.module_us += g.cs_module_us;
    cs.flat_us += g.cs_flat_us;
    cs.aco_us += g.cs_aco_us;
    cs.build_us += g.cs_build_us;
    if (c && !g.cs_detail.empty()) {
        for (const auto& [b, sz] : g.cs_det_bufs) cs.buf_bases[b]++;
        for (const auto& [b, _] : g.cs_det_imgs) cs.img_bases[b]++;
        cs.detail = g.cs_detail;
    }
    if (r->ok && r->submitted) {
        cs.submitted++;
    } else if (!r->ok) {
        if (std::strcmp(r->step, "budget") != 0 && std::strcmp(r->step, "unseen") != 0) {
            g.compute_fail++;
            cs.refused++;
            cs.last_reason = fmt::format("{}: {}", r->step, r->reason ? r->reason : "");
        }
    } else {
        cs.failed++;
        cs.last_reason = fmt::format("native: {}", r->native_err ? r->native_err : "unknown");
    }
}

#include "bcps_builder.h"

} // namespace

static bool AsyncFrame();
extern "C" {

BCPS_SHADOW_API int bcps_shadow_open(const char* aco_lib, const char* log, BcpsReadable readable, void* user,
                                     char* err, size_t errlen) {
    std::lock_guard lk(g.lock);
    if (g.open) {
        return 0;
    }
    std::string lib = aco_lib ? aco_lib : "";
    if (lib.empty() && std::getenv("BCPS_PS4ACO")) lib = std::getenv("BCPS_PS4ACO");
    if (lib.empty() && std::getenv("HOME")) {
        const std::string mesa = std::string(std::getenv("HOME")) + "/Projects/BCPS/src/mesa/";
        const char* const so = "/src/amd/ps4proto/libps4aco.so";
        lib = mesa + "build-rel" + so; // aco/install-into-mesa.sh; the debug build is half as fast
        if (access(lib.c_str(), R_OK)) lib = mesa + "build" + so;
    }
    g.aco = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g.aco) {
        std::snprintf(err, errlen, "dlopen %s: %s", lib.c_str(), dlerror());
        return -1;
    }
    g.aco_compile = reinterpret_cast<decltype(g.aco_compile)>(dlsym(g.aco, "ps4aco_compile"));
    g.aco_compile_tess = reinterpret_cast<decltype(g.aco_compile_tess)>(dlsym(g.aco, "ps4aco_compile_tess"));
    g.aco_compile_geom = reinterpret_cast<decltype(g.aco_compile_geom)>(dlsym(g.aco, "ps4aco_compile_geom"));
    g.aco_free = reinterpret_cast<decltype(g.aco_free)>(dlsym(g.aco, "ps4aco_free"));
    g.aco_layout = reinterpret_cast<decltype(g.aco_layout)>(dlsym(g.aco, "ps4aco_surface_layout"));
    g.aco_chip = reinterpret_cast<decltype(g.aco_chip)>(dlsym(g.aco, "ps4aco_chip"));
    g.aco_texture = reinterpret_cast<decltype(g.aco_texture)>(dlsym(g.aco, "ps4aco_texture"));
    g.aco_texture_into = reinterpret_cast<decltype(g.aco_texture_into)>(dlsym(g.aco, "ps4aco_texture_into"));
    g.aco_thread_alone = reinterpret_cast<decltype(g.aco_thread_alone)>(dlsym(g.aco, "ps4aco_thread_alone"));
    g.aco_texture_slice_into =
        reinterpret_cast<decltype(g.aco_texture_slice_into)>(dlsym(g.aco, "ps4aco_texture_slice_into"));
    g.aco_linearize =
        reinterpret_cast<decltype(g.aco_linearize)>(dlsym(g.aco, "ps4aco_surface_linearize"));
    g.aco_tile = reinterpret_cast<decltype(g.aco_tile)>(dlsym(g.aco, "ps4aco_surface_tile"));
    g.aco_tile_nt = reinterpret_cast<decltype(g.aco_tile_nt)>(dlsym(g.aco, "ps4aco_surface_tile_nt"));
    g.aco_patch_nt = reinterpret_cast<decltype(g.aco_patch_nt)>(dlsym(g.aco, "ps4aco_surface_patch_nt"));
    g.aco_target_view =
        reinterpret_cast<decltype(g.aco_target_view)>(dlsym(g.aco, "ps4aco_target_view_into"));
    if (!g.aco_compile || !g.aco_compile_tess || !g.aco_compile_geom || !g.aco_free || !g.aco_layout || !g.aco_chip) {
        std::snprintf(err, errlen, "%s lacks the ps4aco_* functions", lib.c_str());
        return -1;
    }
    if (log && *log) {
        g.log = AsyncLog::Open(log);
        if (!g.log) {
            std::snprintf(err, errlen, "cannot write %s", log);
            return -1;
        }
        // Line-buffer the native runtime log so a hard reset keeps every completed log line.
        std::setvbuf(g.log, nullptr, _IOLBF, 0);
    }
    if (const char* e = std::getenv("BCPS_SHADOW_BUDGET_MS")) g.budget_ms = unsigned(std::strtoul(e, nullptr, 0));
    if (const char* e = std::getenv("BCPS_SHADOW_ACO_ASYNC")) g.aco_async = std::strtoul(e, nullptr, 0) != 0;
    if (const char* e = std::getenv("BCPS_SHADOW_INPROC")) g.inproc = std::strtoul(e, nullptr, 0) != 0;
    if (const char* e = std::getenv("BCPS_SHADOW_META_TEXT")) g.meta_text = std::strtoul(e, nullptr, 0) != 0;
    if (const char* e = std::getenv("BCPS_SHADOW_FRAME_STEPS")) g.frame_steps = std::strtoul(e, nullptr, 0) != 0;
    if (const char* e = std::getenv("BCPS_NATIVE")) g.native = std::strtoul(e, nullptr, 0) != 0;
    // BCPS_NATIVE_LEAN_DRAW=1: no cache flush, invalidation or VGT flush around every draw. bcps_native_draw puts one
    // invalidation in front of each submitted segment and a full barrier where a draw needs an earlier one's result.
    if (const char* e = std::getenv("BCPS_NATIVE_LEAN_DRAW"); e && *e == '1')
        g.exp_events = P4G_EV_NO_VGT_FLUSH | P4G_EV_NO_META_FLUSH | P4G_EV_NO_RELEASE_FLUSH | P4G_EV_NO_PIPESTAT |
                       P4G_EV_NO_FENCE_INIT | P4G_EV_NO_ACQUIRE_MEM | P4G_EV_NO_RINGS;
    if (const char* e = std::getenv("BCPS_EXP_EVENTS")) g.exp_events = uint32_t(std::strtoul(e, nullptr, 0));
    // Native submission needs every draw in a frame to actually be submitted: an asynchronous ACO miss would
    // defer that draw to a later frame and leave native targets behind the Vulkan reference. Compile new
    // shaders synchronously in NATIVE mode unless explicitly overridden.
    if (g.native && !std::getenv("BCPS_SHADOW_ACO_ASYNC")) g.aco_async = false;
    if (const char* e = std::getenv("BCPS_SHADOW_ACO_TIMEOUT_MS")) g.aco_timeout_ms = unsigned(std::strtoul(e, nullptr, 0));
    if (const char* e = std::getenv("BCPS_SHADER_CACHE")) {
        g.cache_dir = e;
    } else if (const char* h = std::getenv("HOME")) {
        g.cache_dir = std::string(h) + "/Projects/BCPS/shader-cache";
    }
    g.cache_hits = g.cache_misses = 0;
    StageProgram::SetCache(SpvCacheMode() ? g.cache_dir : std::string());
    g.aco_path = lib;
    if (const char* e = std::getenv("BCPS_ACO_SERVER")) {
        g.server = e;
    } else { // next to this library
        Dl_info info{};
        dladdr(reinterpret_cast<void*>(&bcps_shadow_open), &info);
        std::string self = info.dli_fname ? info.dli_fname : "";
        g.server = self.substr(0, self.find_last_of('/') + 1) + "bcps_aco_server";
    }
    if (!g.inproc && access(g.server.c_str(), X_OK)) {
        std::snprintf(err, errlen, "no compile server %s (BCPS_ACO_SERVER)", g.server.c_str());
        return -1;
    }
    // The chip query. ps4aco_surface_layout runs here, in the game process, and needs it; but opening the GPU
    // here would make libdrm hand us the game's own amdgpu device, so the compile server asks and sends the
    // bytes (outside the game, BCPS_SHADOW_INPROC=1, the library opens the GPU itself).
    if (!g.inproc) {
        auto set_info = reinterpret_cast<int (*)(const void*, size_t)>(dlsym(g.aco, "ps4aco_set_chip_info"));
        std::string why, info;
        if (!set_info || !ChipFromServer(info, why) || set_info(info.data(), info.size())) {
            std::snprintf(err, errlen, "chip query through %s: %s", g.server.c_str(),
                          why.empty() ? "libps4aco.so does not take it" : why.c_str());
            return -1;
        }
    }
    int family = 0, gfx_level = 0;
    if (g.aco_chip(&family, &gfx_level)) {
        std::snprintf(err, errlen, "ps4_aco cannot query the GPU");
        return -1;
    }
    if (const char* e = std::getenv("BCPS_SHADOW_SUMMARY")) g.summary_every = std::strtoull(e, nullptr, 0);
    g.native_ok = g.native_fail = 0;
    g.native_target_vas.clear();
    g.native_target_free.clear();
    g.native_target_next = P4G_OWN_VA + 0x0C0000000ull;
    if (g.native) {
        if (!g.aco_texture || !g.aco_linearize || !g.aco_tile) {
            std::snprintf(err, errlen, "%s lacks ps4aco_texture/ps4aco_surface_linearize/ps4aco_surface_tile (native "
                                        "mode)", lib.c_str());
            return -1;
        }
        char nerr[512] = "";
        if (bcps_native_open(nerr, sizeof(nerr))) {
            std::snprintf(err, errlen, "native GPU open: %s", nerr);
            return -1;
        }
        bcps_native_set_texture_fn(NativeTexture);
        if (g.aco_texture_into) bcps_native_set_texture_into_fn(NativeTextureInto);
        if (g.aco_texture_into && g.aco_thread_alone) bcps_native_set_texture_thread_fn(g.aco_thread_alone);
        if (g.aco_texture_slice_into) bcps_native_set_texture_slice_fn(NativeTextureSlice);
        bcps_native_set_surface_linearize_fn(NativeSurfaceLinearize);
        bcps_native_set_surface_tile_fn(NativeSurfaceTile);
        if (g.aco_patch_nt) bcps_native_set_surface_patch_fn(NativeSurfacePatch);
        if (g.aco_target_view) bcps_native_set_target_view_into_fn(NativeTargetViewInto);
    }
    if (g.log) { // a line at once: an empty log then means the hook never opened the library
        std::fprintf(g.log, "shadow open: ACO %s, compiles %s%s (timeout %u ms), frame budget %u ms%s\n",
                     lib.c_str(), g.inproc ? "in process" : g.server.c_str(),
                     !g.inproc && g.aco_async ? ", asynchronous" : "", g.aco_timeout_ms, g.budget_ms,
                     g.native ? ", NATIVE submission" : "");
        std::fflush(g.log);
    }
    g.readable = readable;
    g.user = user;
    Ps4Proto::g_read_guest = ReadGuest;
    Ps4Proto::g_in_process = true;
    g.open = true;
    return 0;
}

BCPS_SHADOW_API int bcps_shadow_want(void) {
    if (BuilderOn()) return g.open;
    std::lock_guard lk(g.lock);
    return g.open && LookAt();
}

// The upscaler's side. A game that moves its picture by part of a pixel in every frame puts them together itself: ours, on top of
// that, would only blur it.
static struct {
    CamFind::Finder find;
    int mode = 0;
    u32 out_w = 0, good = 0, bad = 0, own = 0, n = 0, n_ok = 0, n_cut = 0;
    float jx = 0, jy = 0;
    bool on = false, own_aa = false;
} g_hxs;
BCPS_SHADOW_API void bcps_shadow_helix_mode(int mode, uint32_t out_w) {
    g_hxs.mode = mode, g_hxs.out_w = out_w;
    g_cam_on = mode != 0;
    bcps_native_hx_mode(mode == 2 && g_hxs.own_aa ? 1 : mode, out_w);
    if (!mode) g_hxs.on = false, bcps_native_lod_bias(0);
}
// One call for each picture, in their order.
BCPS_SHADOW_API int bcps_shadow_helix_frame(uint32_t token, void* frame, uint32_t bytes) {
    auto* const f = static_cast<BcpsHxFrame*>(frame);
    if (bytes != sizeof(BcpsHxFrame) || bcps_native_hx_frame(token, f)) return -1;
    const CamFind::Motion m = g_hxs.find.Of(f->scene, f->depth_va);
    g_hxs.n++, g_hxs.n_ok += m.known, g_hxs.n_cut += m.known && m.cut;
    if (m.known) {
        const bool moved = std::fabs(m.jx - g_hxs.jx) > 1e-6f || std::fabs(m.jy - g_hxs.jy) > 1e-6f;
        g_hxs.own = moved ? std::min(g_hxs.own + 1, 60u) : g_hxs.own ? g_hxs.own - 1 : 0;
        g_hxs.jx = m.jx, g_hxs.jy = m.jy;
        if (const bool aa = g_hxs.own_aa ? g_hxs.own > 0 : g_hxs.own >= 20; aa != g_hxs.own_aa) {
            g_hxs.own_aa = aa;
            bcps_shadow_helix_mode(g_hxs.mode, g_hxs.out_w);
        }
    }
    // Neither on nor off for a frame or two: that is seen.
    if (m.known) g_hxs.good++, g_hxs.bad = 0;
    else g_hxs.bad++, g_hxs.good = 0;
    if (!g_hxs.on && g_hxs.good >= 8) g_hxs.on = true;
    if (g_hxs.on && g_hxs.bad >= 30) g_hxs.on = false;
    static const float finer = [] { const char* e = std::getenv("BCPS_HELIX_BIAS"); return e && *e ? float(std::atof(e)) : 0.75f; }();
    bcps_native_lod_bias(g_hxs.on && f->width && g_hxs.out_w > f->width ? -int(256 * finer * std::log2(float(g_hxs.out_w) / float(f->width))) : 0);
    static const u32 every = std::getenv("BCPS_CAM_SAY") ? 120 : 1200;
    if (g_hxs.n % every == every / 6) {
        std::fprintf(stderr, "NATIVE-CAM %u of %u frames known, %u cuts; this one %u of %u draws agree (%u with one camera, %u only turning), eye at %.2f %.2f %.2f, the middle moved by %.4f %.4f%s%s\n", g_hxs.n_ok, g_hxs.n, g_hxs.n_cut,
                     m.votes, m.all, m.shared, m.blind, m.eye[0], m.eye[1], m.eye[2], m.known ? m.reproj[3] : 0, m.known ? m.reproj[7] : 0, g_hxs.own_aa ? ", the game smooths edges over time itself" : "", g_hxs.on ? "" : ", off");
    }
    if (!g_hxs.on) return 0;
    f->camera = m.known && !m.cut ? 1 : 2;
    static float a = 0, b = 0, sy = 0; // the last ones known
    if (m.known) std::memcpy(f->reproj, m.reproj, 64), a = m.a, b = m.b, sy = m.sy;
    else for (int i = 0; i < 16; i++) f->reproj[i] = i % 5 == 0;
    // How far is what the depth buffer calls 0 and 1? Behind the eye or nowhere: without end.
    const auto far_ = [&](float raw) {
        const float c = raw * f->depth_scale[0] + f->depth_scale[1], w = c == a ? -1 : b / (c - a);
        return w > 0 && w < 1e6f ? w : 1e6f;
    };
    const float w0 = far_(0), w1 = far_(1);
    f->inverted = w1 < w0, f->near_z = std::min(w0, w1), f->far_z = std::max(w0, w1), f->fov_y = 2 * std::atan(1 / sy);
    return 0;
}
BCPS_SHADOW_API int bcps_shadow_helix_buffer(int* fd, uint64_t* size) { return bcps_native_hx_buffer(fd, size); }

// DB_RENDER_CONTROL.DEPTH_CLEAR_ENABLE, STENCIL_CLEAR_ENABLE: a draw that leaves the clear value wherever it reaches, and nothing
// elsewhere (Until Dawn makes room for one lamp in a sheet of shadows this way, and reads the whole sheet at the end). Said
// with an ordinary draw's registers: every depth is the viewport's offset, every stencil value the reference.
struct ClearRegs {
    static constexpr u32 At[] = {0xA000, 0xA0B4, 0xA0B5, 0xA10B, 0xA10C, 0xA10D, 0xA113, 0xA114, 0xA200, 0xA205, 0xA206};
    u32* r = nullptr; // the command thread's registers, changed until this object goes away
    u64* dirty = nullptr;
    u32 was[std::size(At)];
    explicit ClearRegs(const BcpsDraw* d) {
        if (!d->regs || d->nregs <= 0xA206 || !(d->regs[0xA000] & 3)) return;
        const bool z = d->regs[0xA000] & 1 && (d->regs[0xA200] & 6) == 6, st = d->regs[0xA000] & 2;
        if (!z && !st) return;
        r = const_cast<u32*>(d->regs);
        for (size_t i = 0; i < std::size(At); i++) was[i] = r[At[i]];
        r[0xA000] &= ~3u;
        if (z) {
            r[0xA113] = 0, r[0xA114] = r[0xA00B];    // PA_CL_VPORT_ZSCALE, ZOFFSET: DB_DEPTH_CLEAR
            r[0xA206] |= 3u << 4;                    // PA_CL_VTE_CNTL: both of them used
            r[0xA0B4] = 0, r[0xA0B5] = 0x3f800000;   // PA_SC_VPORT_ZMIN, ZMAX
            r[0xA200] |= 7u << 4;                    // always
            r[0xA205] &= ~(7u << 11);                // no polygon offset
        }
        if (st) {
            r[0xA200] = (r[0xA200] & ~(1u << 7 | 1u)) | 1u | 7u << 8;  // on, one side for both, always
            r[0xA10B] = 0x333;                       // the reference value, whatever the tests say
            r[0xA10C] = r[0xA10D] = (r[0xA00A] & 0xff) | 0xffffu << 8 | (r[0xA00A] & 0xff) << 24;
        }
        NoteRegs(dirty = d->regs_dirty, At, std::size(At));
    }
    ~ClearRegs() {
        for (size_t i = 0; r && i < std::size(At); i++) r[At[i]] = was[i];
        if (r) NoteRegs(dirty, At, std::size(At));
    }
};

static void DrawSubmit(const BcpsDraw* d, BcpsResult* r) {
    const ClearRegs clear(d);
    if (BuilderOn() && g.open && !g_ftrace && BuilderDraw(d)) {
        std::memset(r, 0, sizeof(*r));
        r->ok = true, r->submitted = 1;
        r->step = "queued", r->reason = r->flat_note = "";
        return;
    }
    BuilderDrain(BW_OTHER);
    std::lock_guard lk(g.lock);
    DrawOne(d, r);
}

// Which scene a draw belongs to, for the upscaler (bcps_hx.inc): the next one begins where the scene's depth buffer is cleared, or,
// in a game that does not clear it, where a picture is shown. The command thread alone.
static struct { u32 no = 1, drawn = 0, pictures = 0, cleared = 0; } g_scene;
static u32 SceneOf(const BcpsDraw* d) {
    if (!g_cam_on.load(std::memory_order_relaxed) || !d->depth_active || !d->regs || d->nregs <= 0xA014 || !bcps_native_hx_is_scene(u64(d->regs[0xA014]) << 8)) return g_scene.no;
    if (d->depth_clear && g_scene.drawn >= 8) g_scene.no++, g_scene.drawn = 0, g_scene.cleared = g_scene.pictures;
    g_scene.drawn++;
    return g_scene.no;
}
static u32 ScenePicture() {
    if (++g_scene.pictures - g_scene.cleared > 3) g_scene.no++, g_scene.drawn = 0;
    return g_scene.no;
}
BCPS_SHADOW_API void bcps_shadow_draw(const BcpsDraw* d, BcpsResult* r) {
    const_cast<BcpsDraw*>(d)->scene = SceneOf(d);
    const_cast<BcpsDraw*>(d)->frame = g_frame_at.load(std::memory_order_relaxed); // the hook's own, made for this call
    DrawSubmit(d, r);
}

BCPS_SHADOW_API void bcps_shadow_compute(const BcpsCompute* c, BcpsComputeResult* r) {
    if (BuilderOn() && g.open && !g_ftrace && c && BuilderCompute(c)) {
        std::memset(r, 0, sizeof(*r));
        r->ok = true, r->submitted = 1;
        r->step = "queued", r->reason = r->flat_note = "";
        return;
    }
    BuilderDrain(BW_OTHER);
    std::lock_guard lk(g.lock);
    ComputeOne(c, r);
}

// Draws that never reach a builder (nothing to draw, or refused by the hook) only count. The builders hold g.lock most of the
// time: the command thread slept 8 of God of War's 27 ms a frame for it, a millisecond or two per empty draw. So they are left
// here and counted at the frame's end.
struct HookNote { uint64_t vs, ps; bool ok; std::string why; };
static std::mutex            g_hook_mu;
static std::vector<HookNote> g_hook_notes;
static bool HookLater(uint64_t vs, uint64_t ps, bool ok, const char* why) {
    if (!BuilderOn()) return false;
    std::lock_guard lk(g_hook_mu);
    if (g.open) g_hook_notes.push_back({vs, ps, ok, why ? why : ""});
    return true;
}
static void HookCount() { // under g.lock
    static std::vector<HookNote> now;
    now.clear();
    {
        std::lock_guard lk(g_hook_mu);
        now.swap(g_hook_notes);
    }
    for (const HookNote& n : now) {
        g.deferred = false;
        BcpsResult r{};
        if (!n.ok) Refuse(&r, "hook", n.why.c_str());
        for (Stats* s : {&g.frame, &g.total}) s->draws++, s->ok += n.ok;
        if (n.ok) g.pairs[{n.vs, n.ps}] = true;
        else g.pairs.try_emplace({n.vs, n.ps}, false);
    }
}

BCPS_SHADOW_API void bcps_shadow_skip(uint64_t vs_hash, uint64_t ps_hash, const char* reason) {
    if (HookLater(vs_hash, ps_hash, false, reason)) return;
    std::lock_guard lk(g.lock);
    if (!g.open) {
        return;
    }
    if (!LookAt()) {
        return;
    }
    g.pos++;
    BcpsResult r{};
    g.deferred = false;
    Refuse(&r, "hook", reason);
    for (Stats* s : {&g.frame, &g.total}) s->draws++;
    g.pairs.try_emplace({vs_hash, ps_hash}, false);
}

BCPS_SHADOW_API void bcps_shadow_empty(uint64_t vs_hash, uint64_t ps_hash, const char* reason) {
    if (HookLater(vs_hash, ps_hash, true, reason)) return;
    std::lock_guard lk(g.lock);
    if (!g.open || !LookAt()) {
        return;
    }
    g.pos++;
    g.deferred = false;
    for (Stats* s : {&g.frame, &g.total}) {
        s->draws++;
        s->ok++;
    }
    g.pairs[{vs_hash, ps_hash}] = true;
    (void)reason;
}

BCPS_SHADOW_API void bcps_shadow_fence(void) {
    if (BuilderOn()) return;
    std::lock_guard lk(g.lock);
    // Two-thread mode: labels are written early, as they already are ahead of the GPU (see bcps_native_fence).
    if (g.open && g.native && !bcps_mt_on()) bcps_native_fence();
}

BCPS_SHADOW_API int bcps_shadow_label(int kind, uint64_t addr, uint64_t data, uint32_t bytes,
                                      void (*write)(uint64_t, uint64_t, uint32_t)) {
    if (bytes == BCPS_LABEL_NOTHING) return g.open && g.native;
    if (BuilderOn() && g.open) {
        if (g_ftrace) std::fprintf(g_ftrace, "label %d %llx = %llx\n", kind, (unsigned long long)addr, (unsigned long long)data);
        const int r = BuilderLabel(kind, addr, data, bytes, write);
        if (!r) bcps_mt_label_ok(2, addr, data, 4, 0); // shadPS4 writes it now
        return r;
    }
    std::lock_guard lk(g.lock);
    if (g_ftrace) std::fprintf(g_ftrace, "label %d %llx = %llx\n", kind, (unsigned long long)addr, (unsigned long long)data);
    return g.open && g.native ? bcps_mt_label(kind, addr, data, bytes, write) : 0;
}

BCPS_SHADOW_API void bcps_shadow_tell(char* out, size_t size) { bcps_mt_tell(out, size); }
BCPS_SHADOW_API void bcps_shadow_wrote(uint64_t addr, uint64_t size, int who) { bcps_native_write_note(addr, size, who); }
BCPS_SHADOW_API int bcps_shadow_writers(uint64_t addr, char* out, size_t size) { return bcps_native_writers(addr, out, size); }
// The command thread goes on with another of the game's queues: 0 the graphics, else a compute queue.
BCPS_SHADOW_API void bcps_shadow_queue(int queue) {
    b.asc = queue > 0;
    bcps_mt_asc = queue > 0;
}
BCPS_SHADOW_API int bcps_shadow_label_wait(uint64_t addr, uint32_t ref, uint32_t mask, uint32_t func) {
    if (BuilderOn() && g.open) {
        if (g_ftrace) std::fprintf(g_ftrace, "label 8 %llx = %x\n", (unsigned long long)addr, ref);
        return BuilderLabelWait(addr, ref, mask, func);
    }
    std::lock_guard lk(g.lock);
    if (g_ftrace) std::fprintf(g_ftrace, "label 8 %llx = %x\n", (unsigned long long)addr, ref);
    return g.open && g.native ? bcps_mt_label_wait(addr, ref, mask, func) : 0;
}

BCPS_SHADOW_API int bcps_shadow_gpu_pending(uint64_t addr, uint32_t bytes) {
    return BuilderOn() && g.open && BPendHit(addr, bytes);
}

BCPS_SHADOW_API int bcps_shadow_write_data(uint64_t addr, const void* data, uint32_t bytes) {
    if (g_tl_on) {
        const u32* d = static_cast<const u32*>(data);
        std::fprintf(stderr, "TL-WD %#llx+%u:", (unsigned long long)addr, bytes);
        for (u32 i = 0; i < bytes / 4 && i < 48; i++) std::fprintf(stderr, " %08x", d[i]);
        std::fprintf(stderr, "\n");
    }
    if (!BuilderOn() || !g.open || !g.native || !bcps_mt_gpu_rows_on()) return 0;
    if (bytes >= 4 && bytes <= 64) {
        u64 v = 0;
        std::memcpy(&v, data, bytes < 8 ? 4 : 8);
        bcps_mt_label_ok(3, addr, v, bytes, 0);
    }
    return BuilderWrite(addr, data, bytes);
}
BCPS_SHADOW_API void bcps_shadow_before_read(uint64_t addr, uint32_t bytes) {
    if (BuilderOn() && g.open && g.native && BPendHit(addr, bytes)) BPendSync(addr, bytes);
}
// N occlusion counters of VALUE, 16 bytes apart. 1: the native side writes them behind an earlier write to the same place.
BCPS_SHADOW_API int bcps_shadow_query(uint64_t dst, uint64_t value, uint32_t n) {
    return BuilderOn() && g.open && g.native && BuilderQuery(dst, value, n);
}
BCPS_SHADOW_API void bcps_shadow_table_check(void) {
    if (TabCheckOn() && g.open && AsyncFrame()) TabFrame();
}

BCPS_SHADOW_API void bcps_shadow_over(uint64_t addr, uint32_t bytes) {
    if (BuilderOn() && g.open) BuilderOver(addr, bytes);
}

BCPS_SHADOW_API void bcps_shadow_before_write(uint64_t addr, uint32_t bytes) {
    // shadPS4's own memory (the flip labels, above the guest's address space): no queued work reads it, and the
    // flip interrupt in the next packet looks at it.
    if (addr >= 0x10000000000ull && BRowsQueueOn()) return;
    if (g_tl_on) std::fprintf(stderr, "TL-BW %#llx+%u old=%08x\n", (unsigned long long)addr, bytes, *reinterpret_cast<const u32*>(addr));
    const double t0 = BNow();
    BuilderDrain(BW_WRITE);
    BWaitedNote(addr, bytes, BNow() - t0);
    std::lock_guard lk(g.lock);
    if (g_ftrace) std::fprintf(g_ftrace, "label 9 %llx = %u B\n", (unsigned long long)addr, bytes);
    if (g.open && g.native) bcps_mt_before_write(addr, bytes);
}

} // extern "C"

// The native thread leaves a frame's counters here; the builder prints them at the next frame end.
static std::mutex g_ns_mu;
static BcpsNativeStats g_ns;
static void FrameStatsTake() {
    BcpsNativeStats ns{};
    bcps_native_take_stats(&ns);
    std::lock_guard lk(g_ns_mu);
    g_ns = ns;
}
static void FrameTail(const BcpsNativeStats& ns, double wall_ms);
static double FrameWall() {
    // Wall time between frame ends (flip to flip on the GPU thread): the frame rate the player sees,
    // including shadPS4's own work, not only our hook time.
    static auto last_end = std::chrono::steady_clock::now();
    const auto now_end = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(now_end - last_end).count();
    last_end = now_end;
    return wall_ms;
}
// BCPS_NATIVE_ASYNC_FRAME=1: the frame end goes through the queues like a draw; nobody waits for it here.
static bool AsyncFrame() {
    static const bool on = [] { const char* e = std::getenv("BCPS_NATIVE_ASYNC_FRAME"); return e && *e == '1'; }();
    if (!on || !BuilderOn() || !b.running || g_ftrace) return false;
    static const char* dir = std::getenv("BCPS_SHADOW_TRACE_DIR");
    static const std::string ask = dir ? std::string(dir) + "/asktrace" : "";
    return !dir || access(ask.c_str(), F_OK) != 0;
}
namespace {
void BuilderFrameEnd(double wall_ms) { // on a builder thread, all others stopped before this operation
    State* const own = g_st;
    g_st = &g_main;
    {
        std::lock_guard lk(g.lock);
        BuilderMerge(false);
        if (!bcps_mt_frame_async(FrameStatsTake)) { // no native thread yet
            bcps_native_frame_end();
            FrameStatsTake();
        }
        BcpsNativeStats ns;
        {
            std::lock_guard ln(g_ns_mu);
            ns = g_ns;
        }
        FrameTail(ns, wall_ms);
    }
    g_st = own;
}
} // namespace

extern "C" {

BCPS_SHADOW_API void bcps_shadow_frame(void) {
    g_frame_at++;
    if (g.open && AsyncFrame()) {
        BuilderFrame();
        bcps_tl_frame();
        stall_diag::Frame();
        BuilderFrameQueue(FrameWall());
        return;
    }
    BuilderDrain(BW_FRAME);
    std::lock_guard lk(g.lock);
    if (!g.open) {
        return;
    }
    BuilderMerge(false);
    if (!g.inproc && g.aco_async) Pump();
    TraceFrameEdge();
    if (BuilderOn()) BuilderFrame();
    bcps_tl_frame();
    bcps_mt_frame_end();
    bcps_native_frame_end();
    stall_diag::Frame();
    BcpsNativeStats ns{};
    bcps_native_take_stats(&ns);
    FrameTail(ns, FrameWall());
}
} // extern "C"
static void HookCount();
static void FrameTail(const BcpsNativeStats& ns, double wall_ms) {
    HookCount();
    g.frames++;
    g.max_frame_us = std::max(g.max_frame_us, g.frame.us);
    static uint64_t late_seen = 0; // what the native thread refused after the builders had counted it as done
    const uint64_t late = bcps_mt_errors(), late_n = std::min<uint64_t>(late - late_seen, g.frame.ok);
    late_seen = late, g.frame.ok -= late_n, g.total.ok -= late_n;
    if (g.log && (g.frame.draws || g.frame_unseen)) {
        std::fprintf(g.log,
                     "frame %llu: %llu draws, %llu looked at from #%llu, %llu native (%.1f%%), %llu deferred, "
                     "%llu compiles, %.2f ms, wall %.2f ms\n",
                     (unsigned long long)g.frames, (unsigned long long)(g.frame.draws + g.frame_unseen),
                     (unsigned long long)g.frame.draws, (unsigned long long)g.resume,
                     (unsigned long long)g.frame.ok, g.frame.draws ? 100.0 * g.frame.ok / g.frame.draws : 0.0,
                     (unsigned long long)g.frame_deferred, (unsigned long long)g.frame.compiles, g.frame.us / 1000,
                     wall_ms);
        if (g.native && (ns.draws || ns.images || ns.prep_us || ns.submit_us)) {
            std::fprintf(g.log,
                         "   native frame: %.1f ms prep (targets %.1f register %.1f images %.1f [hash %.1f] samplers "
                         "%.1f), %.1f ms submit (%.1f ms wait), %llu draws, %llu computes, %llu images (direct %llu hit %llu miss "
                         "%llu [tv %llu/%llu %.1f ms; img pre/sig/find/store %.1f/%.1f/%.1f/%.1f ms] evict %llu fail %llu memo "
                         "%llu/%llu hash %.1f MB), compute %.1f ms\n",
                         ns.prep_us / 1000.0, ns.targets_us / 1000.0, ns.register_us / 1000.0,
                         ns.images_us / 1000.0, ns.hash_us / 1000.0, ns.samplers_us / 1000.0,
                         ns.submit_us / 1000.0, ns.wait_us / 1000.0, (unsigned long long)ns.draws,
                         (unsigned long long)ns.computes, (unsigned long long)ns.images, (unsigned long long)ns.direct,
                         (unsigned long long)ns.hits, (unsigned long long)ns.misses, (unsigned long long)ns.tv_hits,
                         (unsigned long long)ns.tv_misses, ns.tv_us / 1000.0, ns.pi_pre_us / 1000.0,
                         ns.pi_sig_us / 1000.0, ns.pi_find_us / 1000.0, ns.pi_store_us / 1000.0,
                         (unsigned long long)ns.cache_evictions, (unsigned long long)ns.cache_fail,
                         (unsigned long long)ns.memo_hits, (unsigned long long)ns.memo_misses,
                         (double)ns.hash_bytes / 1048576.0, g.frame_compute_us / 1000.0);
            if (ns.pi_store_us) {
                std::fprintf(g.log,
                             "   native img store: mip/pitch/tiled %llu/%llu/%llu gather %.1f aco %.1f cache %.1f alloc "
                             "%.1f gfx %.1f ms; %llu in the background, waited %.1f ms, %llu by the GPU\n",
                             (unsigned long long)ns.pi_mip_n, (unsigned long long)ns.pi_pitch_n,
                             (unsigned long long)ns.pi_tiled_n, ns.pi_gather_us / 1000.0, ns.pi_aco_us / 1000.0,
                             ns.pi_cache_us / 1000.0, ns.pi_alloc_us / 1000.0, ns.pi_gfx_us / 1000.0,
                             (unsigned long long)ns.tex_jobs, ns.tex_wait_us / 1000.0, (unsigned long long)ns.tex_gpu);
            }
            std::fprintf(g.log,
                         "   native mem: fixed %.1f MB, targets %u/%.1f MB, img_cache %u/%.1f MB, map_cache "
                         "%u/%.1f MB, cp %u/%.1f MB, dyn %u/%.1f MB, userptr %u/%.1f MB\n",
                         ns.mem_fixed / 1048576.0, (unsigned)ns.n_targets, ns.mem_targets / 1048576.0,
                         (unsigned)ns.n_img_cache, ns.mem_img_cache / 1048576.0, (unsigned)ns.n_map_cache,
                         ns.mem_map_cache / 1048576.0, (unsigned)ns.n_cp, ns.mem_cp / 1048576.0,
                         (unsigned)ns.n_dyn, ns.mem_dyn / 1048576.0, (unsigned)ns.n_userptr,
                         ns.mem_userptr / 1048576.0);
        }
        if (g.native && ns.computes) {
            std::fprintf(g.log,
                         "   native compute: register %.1f, writes %.1f, reads %.1f, ib %.1f ms prep; submit %.1f ms "
                         "(wait %.1f); writeback %.1f ms\n",
                         ns.compute_register_us / 1000.0, ns.compute_writes_us / 1000.0, ns.compute_reads_us / 1000.0,
                         ns.compute_ib_us / 1000.0, ns.compute_submit_us / 1000.0, ns.compute_wait_us / 1000.0,
                         ns.compute_writeback_us / 1000.0);
            std::fprintf(g.log,
                         "   native wb: drop %.1f sync %.1f img %.1f flushbuf %.1f flushimg %.1f ms; draw drop %.1f ms\n",
                         ns.compute_wb_drop_us / 1000.0, ns.compute_wb_sync_us / 1000.0,
                         ns.compute_wb_img_us / 1000.0, ns.compute_wb_flushbuf_us / 1000.0,
                         ns.compute_wb_flushimg_us / 1000.0, ns.draw_drop_us / 1000.0);
            std::fprintf(g.log,
                         "   compute shadows: buf hit %llu reload %llu flush %llu direct %llu fail %llu calls %llu deny %llu "
                         "(target %llu lin %llu), img hit %llu reload %llu flush %llu, img direct %llu\n",
                         (unsigned long long)ns.cp_buf_hit, (unsigned long long)ns.cp_buf_reloads,
                         (unsigned long long)ns.cp_buf_flush, (unsigned long long)ns.cp_buf_direct,
                         (unsigned long long)ns.cp_buf_direct_fail, (unsigned long long)ns.cp_buf_direct_calls,
                         (unsigned long long)ns.cp_buf_direct_deny, (unsigned long long)ns.cp_buf_direct_deny_target,
                         (unsigned long long)ns.cp_buf_direct_deny_lin, (unsigned long long)ns.cp_img_hit,
                         (unsigned long long)ns.cp_img_reloads, (unsigned long long)ns.cp_img_flush,
                         (unsigned long long)ns.cp_direct);
        }
        if (g.frame_steps && g.frame_cs_calls) {
            std::fprintf(g.log,
                         "   compute shadow: %llu calls, module %.1f flat %.1f aco %.1f build %.1f detail %.1f native %.1f ms\n",
                         (unsigned long long)g.frame_cs_calls, g.frame_cs_module_us / 1000.0,
                         g.frame_cs_flat_us / 1000.0, g.frame_cs_aco_us / 1000.0, g.frame_cs_build_us / 1000.0,
                         g.frame_cs_detail_us / 1000.0, g.frame_cs_native_us / 1000.0);
        }
        if (g.frame_steps) {
            std::string steps;
            for (size_t i = 0; i < size_t(LapStep::Count); i++) {
                if (g.step_us[i] > 0)
                    steps += fmt::format(" {} {:.3f} (longest {:.3f}),", kLapNames[i], g.step_us[i] / 1000,
                                         g.step_max_us[i] / 1000);
            }
            if (!steps.empty())
                std::fprintf(g.log, "   frame ms per step:%s\n", steps.substr(0, steps.size() - 1).c_str());
            g.step_us.fill(0);
            g.step_max_us.fill(0);
        }
        std::fflush(g.log); // the game may end any time
    }
    // The next frame starts where this one's budget ran out (from the top once a frame was looked at to its end).
    g.resume = g.stopped ? g.next_resume : 0;
    g.stopped = false;
    g.pos = 0;
    g.frame = {};
    g.frame_compute_us = 0;
    g.frame_cs_module_us = g.frame_cs_flat_us = g.frame_cs_aco_us = g.frame_cs_build_us = 0;
    g.frame_cs_detail_us = g.frame_cs_native_us = 0;
    g.frame_cs_calls = 0;
    g.frame_deferred = 0;
    g.frame_unseen = 0;
    if (g.summary_every && g.frames % g.summary_every == 0) {
        Summary("so far");
    }
}

extern "C" {
BCPS_SHADOW_API int bcps_shadow_native_save(const char* prefix, char* err, size_t errlen) {
    BuilderDrain(BW_OTHER);
    std::lock_guard lk(g.lock);
    if (!g.open || !g.native) {
        std::snprintf(err, errlen, "native mode is not active");
        return -1;
    }
    bcps_mt_drain();
    return bcps_native_save(prefix, err, errlen);
}

BCPS_SHADOW_API int bcps_shadow_native_save_guest(uint64_t guest_va, int kind, const char* path, uint64_t* size,
                                                  uint32_t* width, uint32_t* height, uint32_t* bpe, char* err,
                                                  size_t errlen) {
    BuilderDrain(BW_OTHER);
    std::lock_guard lk(g.lock);
    if (!g.open || !g.native) {
        std::snprintf(err, errlen, "native mode is not active");
        return -1;
    }
    bcps_mt_drain();
    return bcps_native_save_guest(guest_va, kind, path, size, width, height, bpe, err, errlen);
}

BCPS_SHADOW_API int bcps_shadow_native_read_linear(uint64_t guest_va, int kind, void* out, size_t out_size,
                                                    uint32_t* width, uint32_t* height, uint32_t* bpe, char* err,
                                                    size_t errlen) {
    BuilderDrain(BW_OTHER);
    std::lock_guard lk(g.lock);
    if (!g.open || !g.native) {
        std::snprintf(err, errlen, "native mode is not active");
        return -1;
    }
    bcps_mt_drain();
    const int rc =
        bcps_native_read_guest_linear(guest_va, kind, out, out_size, width, height, bpe, err, errlen);
    if (!rc && out && out_size && width && height && bpe && *width && *height && *bpe) {
        static const bool rowmod = [] {
            const char* e = std::getenv("BCPS_NATIVE_TARGET_ROWMOD");
            return e && *e == '1';
        }();
        if (rowmod) {
            const u8* px = static_cast<const u8*>(out);
            const u32 w = *width, h = *height, bp = *bpe;
            const u64 full = u64(w) * h * bp;
            if (full <= out_size && bp <= 16) {
                double mod[8] = {};
                u64 cnt[8] = {};
                double all = 0.0;
                u64 allc = 0;
                for (u32 y = 0; y < h; ++y) {
                    double row = 0.0;
                    for (u32 x = 0; x < w; ++x) {
                        const u8* p = px + (u64(y) * w + x) * bp;
                        double v = 0.0;
                        for (u32 c = 0; c < bp; ++c) v += p[c];
                        row += v / bp;
                    }
                    row /= w;
                    mod[y & 7] += row;
                    cnt[y & 7]++;
                    all += row;
                    allc++;
                }
                double avg = allc ? all / allc : 0.0;
                double mn = 1e30, mx = -1e30;
                double norm[8] = {};
                for (int i = 0; i < 8; ++i) {
                    double v = cnt[i] ? mod[i] / cnt[i] : 0.0;
                    norm[i] = avg > 0.0 ? v / avg : 0.0;
                    if (norm[i] < mn) mn = norm[i];
                    if (norm[i] > mx) mx = norm[i];
                }
                double ratio = mn > 0.0 ? mx / mn : 0.0;
                std::fprintf(stderr,
                             "NATIVE-TARGET guest=%#llx kind=%d %ux%u/%u mean=%.2f ratio=%.3f "
                             "mod=%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                             (unsigned long long)guest_va, kind, w, h, bp, avg, ratio, norm[0], norm[1],
                             norm[2], norm[3], norm[4], norm[5], norm[6], norm[7]);
                std::fflush(stderr);
            }
        }
    }
    return rc;
}

BCPS_SHADOW_API int bcps_shadow_native_export_target(uint64_t guest_va, int kind, int* fd, uint64_t* uid,
                                                     uint32_t* width, uint32_t* height, uint32_t* bpe,
                                                     uint32_t* sw_mode, uint64_t* bo_size,
                                                     uint64_t* content_size, char* err, size_t errlen) {
    BuilderDrain(BW_OTHER);
    std::lock_guard lk(g.lock);
    if (!g.open || !g.native) {
        std::snprintf(err, errlen, "native mode is not active");
        return -1;
    }
    bcps_mt_drain();
    const int rc = bcps_native_export_target(guest_va, kind, fd, uid, width, height, bpe, sw_mode, bo_size, content_size,
                                             err, errlen);
    if (!rc && !kind && uid && width && height && bpe && sw_mode && bo_size && content_size)
        g_disp[guest_va] = {*uid, *bo_size, *content_size, *width, *height, *bpe, *sw_mode};
    return rc;
}

BCPS_SHADOW_API void bcps_shadow_native_display_info(uint64_t guest_va, uint32_t pitch, uint32_t height, uint32_t bpe, int tiled) {
    struct Known {
        u32 pitch, height, bpe;
        int tiled;
        bool operator==(const Known&) const = default;
    };
    static std::map<u64, Known> known;
    if (!g.open || !g.native || !guest_va || !pitch || !height) return;
    const Known k{pitch, height, bpe, tiled};
    if (const auto it = known.find(guest_va); it != known.end() && it->second == k) return;
    if (known.size() >= 8) known.clear(); // the native side keeps eight
    known[guest_va] = k;
    BuilderDrain(BW_OTHER);
    std::lock_guard lk(g.lock);
    bcps_mt_drain();
    char err[256] = "";
    BcpsNativeDisplay d{};
    uint64_t soff = 0;
    unsigned ssw = 0;
    d.va = guest_va, d.width = pitch, d.height = height, d.bpe = bpe;
    // 10: 2D tiled for display, 8: linear aligned
    if (!Ps4Proto::TargetTiling(pitch, height, bpe, tiled ? 10 : 8, &d.tl) ||
        Layout(nullptr, 1, pitch, height, bpe, &d.sw_mode, &d.size, &soff, &ssw, err, sizeof(err)) ||
        bcps_native_display_info(&d, err, sizeof(err)))
        std::fprintf(stderr, "NATIVE-DISPLAY no layout for %#llx %ux%u bpe=%u: %s\n", (unsigned long long)guest_va, pitch, height, bpe, err);
    g_disp.erase(guest_va);
}

BCPS_SHADOW_API int bcps_shadow_native_display(uint64_t guest_va, uint64_t* uid, uint32_t* width, uint32_t* height,
                                               uint32_t* bpe, uint32_t* sw_mode, uint64_t* bo_size,
                                               uint64_t* content_size, uint32_t* token) {
    if (!g.open || !AsyncFrame()) return -1;
    if (g_disp_bad.exchange(false)) g_disp.clear();
    const auto it = g_disp.find(guest_va);
    if (it == g_disp.end()) return -1;
    const DispInfo& d = it->second;
    *uid = d.uid, *width = d.w, *height = d.h, *bpe = d.bpe, *sw_mode = d.sw;
    *bo_size = d.bo, *content_size = d.content;
    *token = ++g_disp_next;
    __atomic_store_n(&bcps_hx_scene_at[*token & 63], ScenePicture(), __ATOMIC_RELAXED);
    static const bool say = std::getenv("BCPS_SCREEN_DIM") != nullptr;
    if (say && g.log) std::fprintf(g.log, "picture %u after frame %llu at %#llx\n", *token, (unsigned long long)g.frames, (unsigned long long)guest_va);
    BuilderDisplay(guest_va, d.uid, *token);
    return 0;
}
BCPS_SHADOW_API void bcps_shadow_set_maps_log(const BcpsMapLog* log) { g_maps_log = log, bcps_native_set_maps_log(log); }
BCPS_SHADOW_API void bcps_shadow_set_maps_gen(const uint64_t* gen) { g_maps_gen = gen, bcps_native_set_maps_gen(gen); }
BCPS_SHADOW_API void bcps_shadow_set_pump(void (*fn)(void)) { bcps_mt_set_pump(fn); }
// A flip that shows a picture made another way: the game still learns of it only after everything before it, as with a
// flip at the end of the pipe; it frees the memory of a frame by its flips.
BCPS_SHADOW_API uint32_t bcps_shadow_native_display_fence(int cpu_only) {
    // 0: the GPU has finished, 1: our side has read everything, 2: nothing uses the game's memory any more
    if (!g.open || !AsyncFrame()) return 0;
    const u32 token = cpu_only ? kCpuToken | (++g_cpu_next & ~kCpuToken) : ++g_disp_next;
    BuilderDisplay(cpu_only == 2, 0, token);
    return token;
}
BCPS_SHADOW_API int bcps_shadow_native_hold(uint64_t uid) { return bcps_native_hold(uid); }
BCPS_SHADOW_API void bcps_shadow_native_display_wait(uint32_t token) {
    if (!token) return;
    auto& done = token & kCpuToken ? g_cpu_done : g_disp_done;
    for (int i = 0; i < 5000; i++) { // a frame that takes longer than this is shown as it is
        const u32 d = done.load();
        if (int32_t((d - token) << 1) >= 0) return;
        const timespec ts{0, 1000000};
        syscall(SYS_futex, &done, FUTEX_WAIT_PRIVATE, d, &ts, nullptr, 0);
    }
}

BCPS_SHADOW_API int bcps_shadow_native_cp_fill(uint64_t dst, uint32_t num_bytes, uint32_t value, bool is_gds,
                                               char* err, size_t errlen) {
    if (is_gds) {
        static u64 seen[64];
        static u32 nseen = 0;
        bool known = nseen == 64;
        for (u32 i = 0; i < nseen; i++) known |= seen[i] == dst;
        if (!known) std::fprintf(stderr, "NATIVE-GDS fill %#llx+%u = %#x\n", (unsigned long long)(seen[nseen++] = dst), num_bytes, value);
    }
    if (g.open && is_gds && BuilderGds(0, dst, 0, num_bytes, value)) return 0;
    if (!is_gds && !bcps_mt_gpu_dma_on() && BPendHit(g_bpend, dst, num_bytes)) BPendSync(dst, num_bytes);
    if (g.open && g.native && !is_gds && num_bytes <= (64u << 20) && BuilderFill(dst, num_bytes, value, BPendHit(g_bpend, dst, num_bytes))) return 0;
    if (!is_gds && BPendHit(dst, num_bytes)) BPendSync(dst, num_bytes);
    BuilderDrain(BW_FILL);
    std::lock_guard lk(g.lock);
    if (!g.open || !g.native) {
        std::snprintf(err, errlen, "native mode is not active");
        return -1;
    }
    return bcps_mt_on() ? bcps_mt_cp_fill(dst, num_bytes, value, is_gds, false, err, errlen) : bcps_native_cp_fill(dst, num_bytes, value, is_gds, err, errlen);
}

BCPS_SHADOW_API int bcps_shadow_native_cp_copy(uint64_t dst, uint64_t src, uint32_t num_bytes, bool dst_gds,
                                               bool src_gds, char* err, size_t errlen) {
    if (g.open && dst_gds != src_gds && BuilderGds(dst_gds ? 1 : 2, dst, src, num_bytes, 0)) return 0;
    if (g.open && !dst_gds && !src_gds && !((dst | src) & 3) && (BPendHit(dst, num_bytes) || BPendHit(src, num_bytes)) &&
        BuilderGds(3, dst, src, num_bytes, 0))
        return 0;
    if (g.open && g.native && !dst_gds && !src_gds && bcps_mt_gpu_dma_on() &&
        BuilderCopy(dst, src, num_bytes, BPendHit(dst, num_bytes) || BPendHit(src, num_bytes)))
        return 0;
    if ((!dst_gds && BPendHit(dst, num_bytes)) || (!src_gds && BPendHit(src, num_bytes))) BPendSync(dst, num_bytes);
    BuilderDrain(BW_COPY);
    std::lock_guard lk(g.lock);
    if (!g.open || !g.native) {
        std::snprintf(err, errlen, "native mode is not active");
        return -1;
    }
    return bcps_mt_on() ? bcps_mt_cp_copy(dst, src, num_bytes, dst_gds, src_gds, false, err, errlen) : bcps_native_cp_copy(dst, src, num_bytes, dst_gds, src_gds, err, errlen);
}

BCPS_SHADOW_API int bcps_shadow_native_cp_copy_rows(uint64_t dst_base, uint64_t src_base, uint64_t ctl_base,
                                                       uint32_t dim_x, uint32_t stride, char* err, size_t errlen) {
    bool pending = false;
    const bool queue = bcps_mt_gpu_rows_on();
    if ((!g_bpend.empty() || (!queue && !g_brows.empty())) && ctl_base && dim_x <= (1u << 20)) {
        const auto* ctl = reinterpret_cast<const u32*>(ctl_base);
        for (u32 i = 0; i < dim_x; i++) {
            const u64 n = (u64(ctl[i * 3 + 2]) + 1) * stride;
            // Earlier row copies are kept in order by the queue (bcps_mt.c looks at those the GPU still has to do).
            const bool dst = BPendHit(g_bpend, dst_base + u64(ctl[i * 3]) * stride, n);
            pending |= dst;
            if ((dst && !queue) || BPendHit(g_bpend, src_base + u64(ctl[i * 3 + 1]) * stride, n)) {
                BPendSync(dst_base, dim_x);
                pending = false;
                break;
            }
        }
    }
    if (g.open && g.native && queue && BuilderRows(dst_base, src_base, ctl_base, dim_x, stride, pending)) return 0;
    BuilderDrain(BW_COPY);
    std::lock_guard lk(g.lock);
    if (!g.open || !g.native) {
        std::snprintf(err, errlen, "native mode is not active");
        return -1;
    }
    uint64_t queued[BCPS_MT_ROWQ][2];
    int nqueued = 0;
    if (bcps_mt_on()) {
        const int rc = bcps_mt_cp_copy_rows(dst_base, src_base, ctl_base, dim_x, stride, pending, queued, &nqueued, err, errlen);
        for (int i = 0; i < nqueued; i++) BPendAdd(g_brows, queued[i][0], queued[i][1]);
        return rc;
    }
    return bcps_native_cp_copy_rows(dst_base, src_base, ctl_base, dim_x, stride, err, errlen);
}

BCPS_SHADOW_API void bcps_shadow_close(void) {
    BuilderStop();
    std::lock_guard lk(g.lock);
    if (!g.open) {
        return;
    }
    Summary("total");
    g.aco_queue.clear();
    g.inflight = nullptr;
    if (g.aco_server.fd >= 0) ServerEnded(g.aco_server, false); // EOF: the server exits
    if (g.aco_server2.fd >= 0) ServerEnded(g.aco_server2, false);
    if (g.native) {
        bcps_mt_stop();
        bcps_native_close();
        bcps_native_set_texture_fn(nullptr);
        bcps_native_set_texture_into_fn(nullptr);
        bcps_native_set_texture_slice_fn(nullptr);
    }
    if (g.log) std::fclose(g.log);
    g.log = nullptr;
    p4g_free(&g.out);
    g.have_out = false;
    g.vs_programs.clear();
    g.ps_programs.clear();
    g.cs_programs.clear();
    Ps4Proto::g_read_guest = nullptr;
    g.open = false;
}

} // extern "C"
