// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-License-Identifier: GPL-2.0-or-later
//
// The emulator's side of the layer (libbcps_shadow.so): describes every draw, dispatch, copy and label of the game to it.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/prctl.h>
#include <ucontext.h>
#include <unistd.h>
#include <fmt/format.h>

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "core/kernel/kernel.h"
#include "core/platform.h"
#include "shader_recompiler/info.h"
#include "video_core/amdgpu/bcps_regs.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/renderer_native/bcps_hx_frame.h"
#include "video_core/renderer_native/bcps_indirect.h"
#include "video_core/renderer_native/bcps_shadow.h"
#include "video_core/renderer_native/rasterizer.h"


// BCPS_SHADOW_CP_PROF=1: per compute program (pgm_hash) wall time inside the hook, printed per frame
// as one NATIVE-CPPROF line with the costliest programs (includes the draw-batch flush the native
// dispatch does first, the submit/wait and the guest writeback).
namespace {
struct BcpsCpProfEntry {
    double us = 0;
    unsigned n = 0;
};
int g_bcps_cp_prof = -1;
std::unordered_map<unsigned long long, BcpsCpProfEntry> g_bcps_cp_prof_map;
bool BcpsCpProfOn() {
    if (g_bcps_cp_prof < 0) {
        const char* e = std::getenv("BCPS_SHADOW_CP_PROF");
        g_bcps_cp_prof = (e && *e && *e != '0') ? 1 : 0;
    }
    return g_bcps_cp_prof == 1;
}
struct BcpsCpProfTimer {
    unsigned long long hash;
    std::chrono::steady_clock::time_point t0;
    explicit BcpsCpProfTimer(unsigned long long h) : hash(h), t0(std::chrono::steady_clock::now()) {}
    ~BcpsCpProfTimer() {
        auto& e = g_bcps_cp_prof_map[hash];
        e.us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        e.n++;
    }
};
// BCPS_SHADOW_HOOK_PROF=1: per frame, time of shadPS4 work between draw hooks (out), the whole draw hook
// (impl) and the shadow library call inside it (lib); impl - lib is the hook's own front-end.
int g_bcps_hook_prof = -1;
double g_hk_out_us = 0, g_hk_impl_us = 0, g_hk_lib_us = 0;
unsigned g_hk_n = 0;
std::chrono::steady_clock::time_point g_hk_last_end{};
bool BcpsHookProfOn() {
    if (g_bcps_hook_prof < 0) {
        const char* e = std::getenv("BCPS_SHADOW_HOOK_PROF");
        g_bcps_hook_prof = (e && *e && *e != '0') ? 1 : 0;
    }
    return g_bcps_hook_prof == 1;
}
void BcpsHookProfFlush(unsigned long long frame) {
    std::fprintf(stderr, "NATIVE-HOOKPROF frame=%llu draws=%u out=%.2f impl=%.2f lib=%.2f front=%.2f ms\n", frame,
                 g_hk_n, g_hk_out_us / 1000.0, g_hk_impl_us / 1000.0, g_hk_lib_us / 1000.0,
                 (g_hk_impl_us - g_hk_lib_us) / 1000.0);
    g_hk_out_us = g_hk_impl_us = g_hk_lib_us = 0;
    g_hk_n = 0;
    g_hk_last_end = {};
}
void BcpsCpProfFlush(unsigned long long frame) {
    if (g_bcps_cp_prof_map.empty()) {
        return;
    }
    std::vector<std::pair<unsigned long long, BcpsCpProfEntry>> v(g_bcps_cp_prof_map.begin(),
                                                                   g_bcps_cp_prof_map.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
    double total = 0;
    unsigned n = 0;
    for (const auto& kv : v) {
        total += kv.second.us;
        n += kv.second.n;
    }
    std::string line = fmt::format("NATIVE-CPPROF frame={} total={:.1f}ms n={} progs={}", frame, total / 1000.0, n,
                                   v.size());
    for (size_t i = 0; i < v.size() && i < 14; i++) {
        line += fmt::format(" {:016x}:{:.2f}/{}", v[i].first, v[i].second.us / 1000.0, v[i].second.n);
    }
    std::fprintf(stderr, "%s\n", line.c_str());
    g_bcps_cp_prof_map.clear();
}
} // namespace

namespace Native {
u32 g_bcps_guest_sync = 1; // see BcpsDraw::guest_sync; the command thread only
u32 g_bcps_cs_wait = 1;    // commands of any queue after which a dispatch may rely on an earlier one
static u32 g_bcps_cs_cmd = 1; // the same without submissions: what the command streams themselves ask for
static u32 g_bcps_sync_list[96], g_bcps_sync_n; // BCPS_SYNC_LIST=FILE: while FILE exists, the packets before every draw and dispatch
static void BcpsSyncSay(const char* what, u32 a, u32 b) {
    static const char* const file = std::getenv("BCPS_SYNC_LIST");
    if (!file || !g_bcps_sync_n) return;
    if (access(file, F_OK) == 0) {
        fprintf(stderr, "SYNC-LIST %s %08x %08x sync=%u wait=%u:", what, a, b, g_bcps_guest_sync, g_bcps_cs_wait);
        for (u32 i = 0; i < g_bcps_sync_n; ++i) fprintf(stderr, " %02x.%x", g_bcps_sync_list[i] >> 24, g_bcps_sync_list[i] & 0xffffff);
        fprintf(stderr, "\n");
    }
    g_bcps_sync_n = 0;
}
// A label written at the end of the pipe does not hold back the next dispatch on the PS4: only a partial flush, a wait for
// memory or a cache, or a new submission does.
void BcpsSyncNote(const u32* packet) {
    using Op = AmdGpu::PM4ItOpcode;
    const Op op = Op((packet[0] >> 8) & 0xff);
    const u32 event = op == Op::EventWrite ? packet[1] & 0x3f : 0;
    // A DMA to register 0x3022C moves nothing: it loads code or constants into the cache ahead of time.
    const bool wait = op == Op::WaitRegMem || op == Op::AcquireMem || (op == Op::DmaData && packet[4] != 0x3022C) ||
                      (op == Op::EventWrite && (event == 7 || event == 15 || event == 16));
    g_bcps_cs_wait += wait || op == Op::IndirectBuffer;
    g_bcps_cs_cmd += wait;
    static const bool list = std::getenv("BCPS_SYNC_LIST") != nullptr;
    if (list && g_bcps_sync_n < 96) {
        g_bcps_sync_list[g_bcps_sync_n++] = u32(op) << 24 | (packet[1] & 0xffffff);
    }
}
extern u64 g_bcps_mapped_gen; // rasterizer.cpp
extern BcpsMapLog g_bcps_mapped_log;
namespace {

struct Layer {
    bool on = false;
    u64 frame = 0, frame_draw = 0;
    std::FILE* draw_log = nullptr;
    decltype(&bcps_shadow_want) want = nullptr;
    decltype(&bcps_shadow_draw) draw = nullptr;
    decltype(&bcps_shadow_compute) compute = nullptr;
    decltype(&bcps_shadow_skip) skip = nullptr;
    decltype(&bcps_shadow_empty) empty = nullptr;
    decltype(&bcps_shadow_frame) frame_end = nullptr;
    decltype(&bcps_shadow_fence) fence = nullptr;
    decltype(&bcps_shadow_label) label = nullptr;
    decltype(&bcps_shadow_label_wait) label_wait = nullptr;
    decltype(&bcps_shadow_queue) queue = nullptr;
    decltype(&bcps_shadow_tell) tell = nullptr;
    decltype(&bcps_shadow_writers) writers = nullptr;
    decltype(&bcps_shadow_wrote) wrote = nullptr;
    decltype(&bcps_shadow_before_write) before_write = nullptr;
    decltype(&bcps_shadow_write_data) write_data = nullptr;
    decltype(&bcps_shadow_before_read) before_read = nullptr;
    decltype(&bcps_shadow_over) over = nullptr;
    decltype(&bcps_shadow_table_check) table_check = nullptr;
    decltype(&bcps_shadow_query) query = nullptr;
    decltype(&bcps_shadow_gpu_pending) gpu_pending = nullptr;
    decltype(&bcps_shadow_set_maps_gen) set_maps_gen = nullptr;
    decltype(&bcps_shadow_set_maps_log) set_maps_log = nullptr;
    decltype(&bcps_shadow_native_display_fence) display_fence = nullptr;
    decltype(&bcps_shadow_native_export_target) export_target = nullptr;
    decltype(&bcps_shadow_native_display) display = nullptr;
    decltype(&bcps_shadow_native_display_wait) display_wait = nullptr;
    decltype(&bcps_shadow_native_hold) hold = nullptr;
    decltype(&bcps_shadow_helix_mode) helix_mode = nullptr;
    decltype(&bcps_shadow_helix_frame) helix_frame = nullptr;
    decltype(&bcps_shadow_helix_buffer) helix_buffer = nullptr;
    decltype(&bcps_shadow_native_display_info) display_info = nullptr;
    decltype(&bcps_shadow_native_cp_fill) cp_fill = nullptr;
    decltype(&bcps_shadow_native_cp_copy) cp_copy = nullptr;
    decltype(&bcps_shadow_native_cp_copy_rows) cp_copy_rows = nullptr;
    u64 indirect_va = 0; // of the draw or dispatch being passed on: arguments the GPU still writes
    std::string out_dir;
    u64 draws_done = 0, draws_lost = 0, computes_done = 0, computes_lost = 0, cp_ops = 0, row_copies = 0;
    bool trace_skips = false;
    int errors_logged = 0;
    // Fast-clear passes (FilterDraw) are not draws: their colour is kept here for the first draw into that target.
    std::unordered_map<u64, std::pair<u32, u32>> pending_clears;
    struct PendingFill {
        u64 dst, frame;
        u32 bytes, word;
    };
    // The same clears as fills of guest memory, for a target that is sampled before anything is drawn to it.
    std::unordered_map<u64, PendingFill> pending_fills;
    u64 fast_fills = 0;
    void ApplyFill(u64 base) {
        const auto it = pending_fills.find(base);
        if (it == pending_fills.end()) {
            return;
        }
        const PendingFill f = it->second;
        pending_fills.erase(it);
        char err[256] = "";
        if (!cp_fill || cp_fill(f.dst, f.bytes, f.word, false, err, sizeof(err))) {
            std::fprintf(stderr, "BCPS fast clear of %#llx failed: %s\n", (unsigned long long)f.dst, err);
            return;
        }
        pending_clears.erase(base);
        if (fast_fills++ < 256) {
            std::fprintf(stderr, "NATIVE-FASTCLEAR frame=%llu %#llx+%u word=%08x\n", (unsigned long long)frame,
                         (unsigned long long)f.dst, f.bytes, f.word);
        }
    }
    void ApplySampledFills(const Shader::Info* st) {
        if (!st || pending_fills.empty()) {
            return;
        }
        for (const auto& desc : st->images) {
            ApplyFill(desc.GetSharp(*st).Address());
        }
    }
    std::FILE* Out(const char* name) const {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        return std::fopen((out_dir + name).c_str(), "a");
    }
};
Layer s;

bool Readable(void* user, uint64_t addr, uint64_t size) {
    return static_cast<Rasterizer*>(user)->MappedSize(addr, size) >= size;
}

bool Is(const char* name) {
    const char* e = std::getenv(name);
    return e && *e && *e != '0';
}

} // namespace

// The library is BCPS_SHADOW_LIB, else the one beside the emulator, else the one just built. Nothing is drawn without it, so
// the game does not start then.
void Rasterizer::OpenLayer() {
    setenv("BCPS_NATIVE", "1", 1);
    setenv("BCPS_NATIVE_VULKAN_OFF", "1", 1); // the layer: what the game has in its memory is all there is
    std::vector<std::string> places;
    if (const char* e = std::getenv("BCPS_SHADOW_LIB"); e && *e) {
        places.emplace_back(e);
    } else {
        std::error_code ec;
        const auto here = std::filesystem::read_symlink("/proc/self/exe", ec).parent_path();
        places.emplace_back((here / "libbcps_shadow.so").string());
        places.emplace_back((here / "../lib/libbcps_shadow.so").string());
        places.emplace_back(std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/Projects/BCPS/shc/build/libbcps_shadow.so");
    }
    void* lib = nullptr;
    std::string why;
    for (const auto& place : places) {
        if ((lib = dlopen(place.c_str(), RTLD_NOW | RTLD_LOCAL))) {
            break;
        }
        why += fmt::format("{}{}", why.empty() ? "" : "; ", dlerror());
    }
    ASSERT_MSG(lib, "The graphics layer cannot be loaded: {}", why);
    std::string missing;
    const auto get = [&]<typename T>(T& f, const char* name) {
        f = reinterpret_cast<T>(dlsym(lib, name));
        if (!f) {
            missing += std::string(" ") + name;
        }
    };
    decltype(&bcps_shadow_open) open = nullptr;
    get(open, "bcps_shadow_open");
    get(s.want, "bcps_shadow_want");
    get(s.draw, "bcps_shadow_draw");
    get(s.compute, "bcps_shadow_compute");
    get(s.skip, "bcps_shadow_skip");
    get(s.empty, "bcps_shadow_empty");
    get(s.frame_end, "bcps_shadow_frame");
    get(s.fence, "bcps_shadow_fence");
    get(s.label, "bcps_shadow_label");
    get(s.label_wait, "bcps_shadow_label_wait");
    get(s.queue, "bcps_shadow_queue");
    get(s.tell, "bcps_shadow_tell");
    get(s.writers, "bcps_shadow_writers");
    get(s.wrote, "bcps_shadow_wrote");
    get(s.before_write, "bcps_shadow_before_write");
    get(s.write_data, "bcps_shadow_write_data");
    get(s.before_read, "bcps_shadow_before_read");
    get(s.over, "bcps_shadow_over");
    get(s.table_check, "bcps_shadow_table_check");
    get(s.query, "bcps_shadow_query");
    get(s.gpu_pending, "bcps_shadow_gpu_pending");
    get(s.set_maps_gen, "bcps_shadow_set_maps_gen");
    get(s.set_maps_log, "bcps_shadow_set_maps_log");
    get(s.display_fence, "bcps_shadow_native_display_fence");
    get(s.export_target, "bcps_shadow_native_export_target");
    get(s.display, "bcps_shadow_native_display");
    get(s.display_wait, "bcps_shadow_native_display_wait");
    get(s.hold, "bcps_shadow_native_hold");
    get(s.display_info, "bcps_shadow_native_display_info");
    get(s.helix_mode, "bcps_shadow_helix_mode");
    get(s.helix_frame, "bcps_shadow_helix_frame");
    get(s.helix_buffer, "bcps_shadow_helix_buffer");
    get(s.cp_fill, "bcps_shadow_native_cp_fill");
    get(s.cp_copy, "bcps_shadow_native_cp_copy");
    get(s.cp_copy_rows, "bcps_shadow_native_cp_copy_rows");
    ASSERT_MSG(missing.empty(), "The graphics layer is of another version, it lacks{}", missing);
    s.set_maps_log(&g_bcps_mapped_log);
    s.set_maps_gen(reinterpret_cast<const uint64_t*>(&g_bcps_mapped_gen));
    if (const char* e = std::getenv("BCPS_NATIVE_OUT"); e && *e) {
        s.out_dir = std::string(e) + "/";
    } else {
        s.out_dir = (Common::FS::GetUserPath(Common::FS::PathType::LogDir) / "native").string() + "/";
    }
    std::error_code ec;
    std::filesystem::create_directories(s.out_dir, ec);
    const char* log = std::getenv("BCPS_SHADOW");
    const std::string own_log = s.out_dir + "shadow.log";
    char err[512] = "";
    const int rc = open(nullptr, log && *log ? log : own_log.c_str(), Readable, this, err, sizeof(err));
    ASSERT_MSG(rc == 0, "The graphics layer does not start: {}", err);
    s.trace_skips = Is("BCPS_SHADOW_TRACE_SKIPS");
    if (Is("BCPS_NATIVE_DRAW_LOG") && (s.draw_log = s.Out("native-draws.log"))) {
        std::setvbuf(s.draw_log, nullptr, _IOLBF, 0);
    }
    s.on = true;
}

// The flip: the frame the layer counts ends here.
void BcpsShadowFrame() {
    if (!s.on) {
        return;
    }
    // The counters only grow: every 100 frames is enough, and at once when something could not be drawn. A disk that is busy
    // stops the thread that writes.
    static u64 last_lost = 0;
    const u64 lost = s.draws_lost + s.computes_lost;
    if (s.frame % 100 == 0 || lost != last_lost) {
        last_lost = lost;
        if (std::FILE* f = s.Out("vulkan-off.log")) {
            std::fprintf(f, "frame %llu draws_skipped=%llu draws_fallback=%llu computes_skipped=%llu computes_fallback=%llu gds_ops=%llu hle_copy_ops=%llu\n",
                         (unsigned long long)s.frame, (unsigned long long)s.draws_done, (unsigned long long)s.draws_lost,
                         (unsigned long long)s.computes_done, (unsigned long long)s.computes_lost, (unsigned long long)s.cp_ops,
                         (unsigned long long)s.row_copies);
            std::fclose(f);
        }
    }
    if (BcpsCpProfOn()) {
        BcpsCpProfFlush(static_cast<unsigned long long>(s.frame));
    }
    if (BcpsHookProfOn()) {
        BcpsHookProfFlush(static_cast<unsigned long long>(s.frame));
    }
    s.frame_end();
    s.frame_draw = 0;
    s.frame++;
    // A clear nobody drew over or sampled within a frame: carry it out, so nothing waits here for ever.
    for (bool again = !s.pending_fills.empty(); again;) {
        again = false;
        for (const auto& [base, f] : s.pending_fills) {
            if (s.frame - f.frame > 1) {
                s.ApplyFill(base);
                again = true;
                break;
            }
        }
    }
}

// Whether a draw over its whole viewport reaches all of a target. Targets are often padded to whole tiles.
static bool BcpsCoversAll(const AmdGpu::Regs& regs, u32 width, u32 height) {
    const auto sc = regs.GetCombinedScissor();
    float x0 = float(sc.top_left_x), x1 = float(sc.bottom_right_x), y0 = float(sc.top_left_y), y1 = float(sc.bottom_right_y);
    const auto& vp = regs.viewports[0];
    const auto& ctl = regs.viewport_control;
    if (ctl.xscale_enable && ctl.xoffset_enable) {
        x0 = std::max(x0, vp.xoffset - std::fabs(vp.xscale)), x1 = std::min(x1, vp.xoffset + std::fabs(vp.xscale));
    }
    if (ctl.yscale_enable && ctl.yoffset_enable) {
        y0 = std::max(y0, vp.yoffset - std::fabs(vp.yscale)), y1 = std::min(y1, vp.yoffset + std::fabs(vp.yscale));
    }
    return x0 <= 0 && y0 <= 0 && x1 + 8 >= float(width) && y1 + 8 >= float(height);
}
bool Rasterizer::LayerDraw(const Programs& p, bool is_indexed, u32 index_offset, u32 num_indices, u32 num_instances,
                           bool is_indirect, const char* skip_why) {
    using Shader::SwStage;
    const auto& regs = liverpool->regs;
    const Shader::Info* vs = p.stages[u32(SwStage::Vertex)];
    const Shader::Info* hs = p.stages[u32(SwStage::TessellationControl)];
    const Shader::Info* es = p.stages[u32(SwStage::TessellationEval)];
    const Shader::Info* gs = p.stages[u32(SwStage::Geometry)];
    const Shader::Info* ps = p.stages[u32(SwStage::Fragment)];
    const u64 vh = vs ? vs->pgm_hash : 0, ph = ps ? ps->pgm_hash : 0;
    const u64 draw_ordinal = s.frame_draw++;
    const auto Skip = [&](const char* why) -> bool {
        if (s.trace_skips) {
            if (std::FILE* f = s.Out("skips.log")) {
                std::string line = fmt::format("frame {} skip draw {} vs {:016x} ps {:016x} reason={}", s.frame, draw_ordinal, vh, ph, why);
                for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
                    if (regs.color_buffers[cb].base_address) {
                        line += fmt::format(" c{}={:x}", cb, u64(regs.color_buffers[cb].base_address) << 8);
                    }
                }
                if (regs.depth_buffer.z_read_base) {
                    line += fmt::format(" z={:x}", u64(regs.depth_buffer.z_read_base) << 8);
                }
                std::fprintf(f, "%s\n", line.c_str());
                std::fclose(f);
            }
        }
        s.skip(vh, ph, why);
        return false;
    };
    if (skip_why) {
        if (!std::strcmp(skip_why, "empty indirect draw")) {
            s.empty(vh, ph, skip_why);
            return true;
        }
        return Skip(skip_why);
    }
    const bool tess_pipe = hs || es, geometry_pipe = gs && !tess_pipe;
    if (tess_pipe && gs) {
        return Skip("a shader stage other than VS and PS: geometry");
    }
    if (geometry_pipe) {
        if (!vs) {
            return Skip(!ps ? "no ES and no PS" : "no ES (PS present)");
        }
    } else if (tess_pipe) {
        if (!hs) return Skip("tessellation eval without tessellation control");
        if (!es) return Skip("tessellation control without tessellation eval");
        if (!vs) return Skip(!ps ? "no VS/LS and no PS" : "no VS/LS (PS present)");
    } else {
        if (!vs) {
            return Skip(!ps ? "no VS and no PS" : "no VS (PS present)");
        }
    }
    for (const Shader::Info* st : {vs, hs, es, gs, ps}) {
        s.ApplySampledFills(st);
    }
    BcpsDraw d{};
    d.depth_only = ps ? 0 : 1;
    d.regs = regs.reg_array.data();
    d.nregs = regs.reg_array.size();
    d.regs_dirty = g_bcps_regs_dirty;
    for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) d.colour_extent[cb] = liverpool->last_cb_extent[cb].raw;
    d.live_targets = true;
    d.guest_sync = g_bcps_guest_sync;
    BcpsSyncSay("draw", regs.reg_array[0xA014], regs.reg_array[0x2C08]);
    // The registers can keep targets of earlier draws: only what the pixel shader writes and the masks let through counts.
    u8 colour_active = 0;
    if (regs.color_control.mode != AmdGpu::ColorControl::OperationMode::Disable) {
        for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
            if (regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb) && p.mrt_mask >> cb & 1) {
                colour_active |= u8(1u << cb);
            }
        }
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Resolve && (colour_active & 1)) {
        colour_active |= 2; // see ResolvesByDraw
        s.pending_clears.erase(u64(regs.color_buffers[1].base_address) << 8);
        s.pending_fills.erase(u64(regs.color_buffers[1].base_address) << 8);
    }
    d.colour_active_mask = colour_active;
    d.depth_active = p.depth ? 1 : 0;
    // Whether the draw begins with a clear is only looked up here; ConsumeClears then notes it as done.
    for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        if (!(p.colour >> cb & 1)) {
            continue;
        }
        const auto& col = regs.color_buffers[cb];
        meta.NoteColour(col);
        // Without fast clear the draw does not look at the CMASK: a clear noted there waits for the next one that does.
        d.colour_clear[cb] = col.info.fast_clear && meta.IsMetaCleared(col.CmaskAddress(), col.BaseSlice()) ? 1 : 0;
        d.colour_clear_word0[cb] = col.clear_word0;
        d.colour_clear_word1[cb] = col.clear_word1;
        const u64 guest = u64(col.base_address) << 8;
        if (const auto it = s.pending_clears.find(guest); it != s.pending_clears.end()) {
            d.colour_clear[cb] = 1;
            d.colour_clear_word0[cb] = it->second.first;
            d.colour_clear_word1[cb] = it->second.second;
            s.pending_clears.erase(it);
            s.pending_fills.erase(guest);
        }
    }
    if (p.depth) {
        meta.NoteDepth(regs);
        // A clear by a draw reaches as far as the draw does: the library writes the clear value with the draw itself. Only one
        // that covers all of the target is also a clear of the whole, which is faster.
        const auto& hint = liverpool->last_db_extent;
        const auto& ctl = regs.depth_render_control;
        const bool whole = (!ctl.depth_clear_enable && !ctl.stencil_clear_enable) ||
                           BcpsCoversAll(regs, hint.Valid() ? hint.width : regs.depth_buffer.Pitch(),
                                         hint.Valid() ? hint.height : regs.depth_buffer.Height());
        d.depth_clear = (whole && ctl.depth_clear_enable && regs.depth_control.depth_enable && regs.depth_control.depth_write_enable) ||
                                meta.IsMetaCleared(regs.depth_htile_data_base.GetAddress(), regs.depth_view.slice_start)
                            ? 1 : 0;
        u32 stencil_info;
        std::memcpy(&stencil_info, &regs.depth_buffer.stencil_info, sizeof(stencil_info)); // bit 29: the HTILE knows nothing of the stencil
        d.stencil_clear = (whole && ctl.stencil_clear_enable) || (regs.depth_buffer.StencilValid() && !(stencil_info >> 29 & 1) &&
                                                                  meta.IsStencilCleared(regs.depth_htile_data_base.GetAddress(), regs.depth_view.slice_start))
                              ? 1 : 0;
        d.depth_clear_bits = std::bit_cast<u32>(regs.depth_clear);
        d.stencil_clear_value = regs.stencil_clear & 0xff;
    }
    // There is no other picture of a new target than the game's memory. The layer asks for this function's presence only.
    d.target_seed = [](void*, int, unsigned, unsigned, uint64_t, unsigned, unsigned, unsigned, uint8_t*, char*, size_t) { return -1; };
    d.indexed = is_indexed;
    d.index_offset = index_offset;
    d.num_indices = num_indices;
    d.num_instances = num_instances;
    d.initiator = regs.draw_initiator;
    d.indirect = is_indirect ? 1 : 0;
    d.indirect_va = is_indirect ? s.indirect_va : 0;
    if (is_indexed) {
        d.index_base = regs.index_base_address.Address();
        d.index_type = u32(regs.index_buffer_type.raw);
        d.index_size = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index32 ? 4 : 2;
        d.max_index_size = regs.max_index_size;
    }
    const auto FillStage = [&](BcpsStage* st, const Shader::Info* info, const auto* prog) {
        if (!info) { // no pixel shader: only depth is drawn
            return;
        }
        const auto& bininfo = AmdGpu::SearchBinaryInfo(prog->template Address<u32*>());
        st->code = prog->template Address<const u32*>();
        st->code_dwords = bininfo.length / 4;
        st->hash = info->pgm_hash;
        st->user_regs = u32(prog->settings.num_user_regs);
        st->vgprs = prog->NumVgprs();
        st->vgpr_comp_cnt = u32(prog->settings.vgpr_comp_cnt);
        st->user_data = info->user_data.data();
        st->flat = info->flattened_ud_buf.data();
        st->nflat = u32(info->flattened_ud_buf.size());
    };
    if (tess_pipe) {
        d.tess = 1;
        FillStage(&d.ls, vs, &regs.ls_program);
        FillStage(&d.hs, hs, &regs.hs_program);
        FillStage(&d.es, es, &regs.vs_program);
        FillStage(&d.ps, ps, &regs.ps_program);
    } else if (geometry_pipe) {
        d.geometry = 1;
        FillStage(&d.es, vs, &regs.es_program);
        FillStage(&d.gs, gs, &regs.gs_program);
        FillStage(&d.ps, ps, &regs.ps_program);
        const auto& copy_prog = regs.vs_program;
        const auto copy_params = AmdGpu::GetParams(copy_prog);
        const auto copy_bin = AmdGpu::SearchBinaryInfo(copy_prog.Address<u32*>());
        d.copy.code = copy_prog.Address<const u32*>();
        d.copy.code_dwords = copy_bin.length / 4;
        d.copy.hash = copy_params.hash;
        d.copy.user_regs = u32(copy_prog.settings.num_user_regs);
        d.copy.vgprs = copy_prog.NumVgprs();
        d.copy.vgpr_comp_cnt = u32(copy_prog.settings.vgpr_comp_cnt);
        d.copy.user_data = copy_prog.user_data.data();
        d.copy.flat = nullptr;
        d.copy.nflat = 0;
    } else {
        FillStage(&d.vs, vs, &regs.vs_program);
        FillStage(&d.ps, ps, &regs.ps_program);
    }
    if (s.draw_log) {
        std::string targets;
        for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
            if (const u64 guest = u64(regs.color_buffers[cb].base_address) << 8) {
                targets += fmt::format(" c{}={:x}", cb, guest);
            }
        }
        if (const u64 depth = u64(regs.depth_buffer.z_read_base) << 8) {
            targets += fmt::format(" z={:x}", depth);
        }
        std::fprintf(s.draw_log, "frame %llu draw %llu vs %016llx ps %016llx indexed %d%s\n", (unsigned long long)s.frame,
                     (unsigned long long)draw_ordinal, (unsigned long long)vh, (unsigned long long)ph, is_indexed ? 1 : 0, targets.c_str());
    }
    BcpsResult r;
    if (BcpsHookProfOn()) {
        const auto lib0 = std::chrono::steady_clock::now();
        s.draw(&d, &r);
        g_hk_lib_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - lib0).count();
    } else {
        s.draw(&d, &r);
    }
    if (r.submitted) {
        return true;
    }
    const char* why = r.ok ? r.native_err : r.reason;
    if (why && *why && s.errors_logged < 64) {
        if (std::FILE* f = s.Out("native-errors.log")) {
            std::fprintf(f, "frame %llu vs %016llx ps %016llx: %s%s%s%s", (unsigned long long)s.frame, (unsigned long long)vh,
                         (unsigned long long)ph, r.ok ? "" : "refused (", r.ok ? "" : r.step ? r.step : "?", r.ok ? "" : "): ", why);
            if (std::strstr(why, "DB_DEPTH_VIEW")) {
                const auto& db = regs.depth_buffer;
                std::fputs(fmt::format(" [depth_view start={} max={} ro={}/{} pitch={} height={} zfmt={} sfmt={} "
                                       "slice_tile_max={} z={:#x} s={:#x}]",
                                       u32(regs.depth_view.slice_start), u32(regs.depth_view.slice_max), u32(regs.depth_view.z_read_only),
                                       u32(regs.depth_view.stencil_read_only), db.Pitch(), db.Height(), u32(db.z_info.format),
                                       u32(db.stencil_info.format), u32(db.depth_slice.tile_max), u64(db.z_read_base) << 8,
                                       u64(db.stencil_read_base) << 8)
                               .c_str(), f);
            }
            std::fputc('\n', f);
            std::fclose(f);
            s.errors_logged++;
        }
    }
    return false;
}

// The draw has used up the clears noted for its targets. Without this every draw would clear them once more.
void Rasterizer::ConsumeClears(const Programs& p) {
    const auto& regs = liverpool->regs;
    for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        if (const auto& col = regs.color_buffers[cb]; p.colour >> cb & 1 && col.info.fast_clear) {
            meta.TouchMeta(col.CmaskAddress(), col.BaseSlice(), false);
        }
    }
    if (p.depth) {
        meta.NoteDepth(regs);
        meta.TouchMeta(regs.depth_htile_data_base.GetAddress(), regs.depth_view.slice_start, false);
        if (regs.depth_buffer.StencilValid()) {
            meta.TouchStencil(regs.depth_htile_data_base.GetAddress(), regs.depth_view.slice_start);
        }
    }
}

// Shadow cascades and cube maps in one go: the vertex or geometry shader says for each primitive which slice of the target it is for.
// Every slice is a surface of its own in the layer, so such a draw comes once for each of them, with the targets' views set to that
// slice, and the shader is compiled to throw out what is for another one (KeepOneLayer in gcn2spv.cpp; bits 26 to 31 of
// PA_CL_VS_OUT_CNTL, which the hardware does not have, tell it which one, plus 1).
void Rasterizer::EachSlice(const Programs& p, const std::function<void()>& draw) {
    auto& regs = liverpool->regs;
    constexpr u32 OutCntl = 0xA207, DepthView = 0xA002, ColourView = 0xA31B, ColourStep = 0xF, MaxSlices = 63;
    const auto slices = [](u32 view) { const u32 a = view & 0x7FF, z = view >> 13 & 0x7FF; return z > a ? z - a + 1 : 1; };
    u32 n = 1;
    if (const auto& ctl = regs.vs_output_control; ctl.use_vtx_render_target_idx && ctl.vs_out_misc_enable) [[unlikely]] {
        for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
            if (p.colour >> cb & 1) n = std::max(n, slices(regs.reg_array[ColourView + cb * ColourStep]));
        }
        if (p.depth) n = std::max(n, slices(regs.reg_array[DepthView]));
    }
    if (n == 1) {
        return draw();
    }
    const auto set = [&](u32 reg, u32 value) {
        regs.reg_array[reg] = value;
        BcpsRegsWritten(reg, 1);
    };
    const auto one = [](u32 view, u32 k) { // a target with fewer slices than the others: its last one
        const u32 slice = std::min((view & 0x7FF) + k, std::max(view >> 13 & 0x7FF, view & 0x7FF));
        return (view & ~(0x7FFu | 0x7FFu << 13)) | slice | slice << 13;
    };
    const u32 out = regs.reg_array[OutCntl], depth = regs.reg_array[DepthView];
    std::array<u32, AmdGpu::NUM_COLOR_BUFFERS> colour;
    for (u32 cb = 0; cb < colour.size(); ++cb) colour[cb] = regs.reg_array[ColourView + cb * ColourStep];
    static int say = 20;
    if (say > 0) {
        say--;
        std::fprintf(stderr, "NATIVE-SLICES %u: colour mask %#x, depth %d view %#x\n", n, p.colour, int(p.depth), depth);
    }
    for (u32 k = 0; k < std::min(n, MaxSlices); ++k) {
        set(OutCntl, (out & 0x3FFFFFF) | (k + 1) << 26);
        if (p.depth) set(DepthView, one(depth, k));
        for (u32 cb = 0; cb < colour.size(); ++cb) {
            if (p.colour >> cb & 1) set(ColourView + cb * ColourStep, one(colour[cb], k));
        }
        draw();
    }
    set(OutCntl, out);
    set(DepthView, depth);
    for (u32 cb = 0; cb < colour.size(); ++cb) set(ColourView + cb * ColourStep, colour[cb]);
}

void Rasterizer::LayerDrawDirect(const Programs& p, bool is_indexed, u32 index_offset) {
    const bool hk_prof = BcpsHookProfOn();
    std::chrono::steady_clock::time_point hk0{};
    if (hk_prof) {
        hk0 = std::chrono::steady_clock::now();
        if (g_hk_last_end.time_since_epoch().count()) {
            g_hk_out_us += std::chrono::duration<double, std::micro>(hk0 - g_hk_last_end).count();
        }
    }
    const auto& regs = liverpool->regs;
    const bool done = s.want() && LayerDraw(p, is_indexed, index_offset, u32(regs.num_indices), u32(regs.num_instances.NumInstances()),
                                            false, nullptr); // want: the library's per-frame time budget
    ++(done ? s.draws_done : s.draws_lost);
    if (hk_prof) {
        g_hk_last_end = std::chrono::steady_clock::now();
        g_hk_impl_us += std::chrono::duration<double, std::micro>(g_hk_last_end - hk0).count();
        g_hk_n++;
    }
    ConsumeClears(p);
}

void Rasterizer::LayerDrawIndirect(const Programs& p, bool is_indexed, VAddr arg_address, u32 offset, u32 stride, u32 max_count,
                                   VAddr count_address, u16 vertex_sgpr_offset, u16 instance_sgpr_offset) {
    if (!s.want()) {
        s.draws_lost++;
        ConsumeClears(p);
        return;
    }
    const BcpsIndirectArgs ia{is_indexed, arg_address, offset, stride, max_count, count_address, vertex_sgpr_offset, instance_sgpr_offset};
    const BcpsIndirectEnv env{
        this,
        [](void* u, uint64_t a, uint64_t n) { return static_cast<Rasterizer*>(u)->memory->IsValidGpuMapping(a, n); },
        [](void*, uint64_t, uint64_t) {},
        [](void* u, uint64_t a, void* d, uint64_t n) { static_cast<Rasterizer*>(u)->memory->CopySparseMemory(a, reinterpret_cast<u8*>(d), n); },
    };
    const u32 bytes = is_indexed ? 20 : 16;
    if (count_address && s.gpu_pending(count_address, 4)) {
        s.before_write(count_address, 4); // waits for the GPU
    }
    // Asked before the words are read: if the GPU finishes them in between, they are read once more below.
    const bool was_pending = max_count && stride && s.gpu_pending(arg_address + offset, u32(std::min<u64>(u64(stride) * max_count, 0xfffffffcu)));
    const BcpsIndirectPlan plan = BcpsPlanIndirect(ia, env);
    if (plan.kind != BcpsIndirectPlan::Draw) {
        ++(LayerDraw(p, is_indexed, 0, 0, 0, true, plan.why) ? s.draws_done : s.draws_lost);
        ConsumeClears(p);
        return;
    }
    bool all = true;
    for (u32 i = 0; i < plan.count; ++i) {
        const u32* w = &plan.words[(u64(i) * stride) / 4];
        const u64 arg_va = u64(arg_address) + offset + u64(i) * stride;
        const bool pending = was_pending && s.gpu_pending(arg_va, bytes);
        u32 fresh[5]{};
        if (was_pending && !pending) {
            std::memcpy(fresh, reinterpret_cast<const void*>(arg_va), bytes);
            w = fresh;
        }
        // The base vertex and instance do not matter: the packet names no register for them (BcpsPlanIndirect), and neither the
        // PS4's command processor nor its vertex counter does anything with them then.
        u32 num_indices = w[0], num_instances = w[1], index_offset = is_indexed ? w[2] : 0;
        // Counts that queued GPU work still writes (particles): the GPU reads them itself, the words here are old.
        s.indirect_va = 0;
        if (pending) {
            const auto& regs = liverpool->regs;
            const u64 isize = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index32 ? 4 : 2;
            const u64 most = is_indexed ? MappedSize(regs.index_base_address.Address(), u64(regs.max_index_size) * isize) / isize : 1;
            if (most) {
                s.indirect_va = arg_va;
                num_indices = is_indexed ? u32(most) : std::max(num_indices, 1u); // the packet stays inside the index buffer
                num_instances = std::max(num_instances, 1u);
                index_offset = 0;
            } else {
                s.before_write(arg_va, bytes); // waits for the GPU
                std::memcpy(fresh, reinterpret_cast<const void*>(arg_va), bytes);
                num_indices = fresh[0], num_instances = fresh[1], index_offset = is_indexed ? fresh[2] : 0;
                static int say = 40;
                if (say > 0) {
                    say--;
                    std::fprintf(stderr, "NATIVE-IND-WAIT %#llx indexed=%d count=%u of %u (%#llx) stride=%u now %u %u %u imax=%u\n",
                                 (unsigned long long)arg_va, is_indexed, i, plan.count, (unsigned long long)count_address, stride,
                                 fresh[0], fresh[1], fresh[2], regs.num_indices);
                }
            }
        }
        all &= LayerDraw(p, is_indexed, index_offset, num_indices, num_instances, true,
                         !num_indices || !num_instances ? "empty indirect draw" : nullptr);
        s.indirect_va = 0;
    }
    ++(all ? s.draws_done : s.draws_lost);
    ConsumeClears(p);
}

bool Rasterizer::LayerCompute(const Shader::Info& info, const u32* dim_override) {
    if (!s.want()) { // the library's per-frame time budget
        return false;
    }
    std::optional<BcpsCpProfTimer> cp_prof;
    if (BcpsCpProfOn()) {
        cp_prof.emplace(static_cast<unsigned long long>(info.pgm_hash));
    }
    const auto& cs = liverpool->GetCsRegs();
    const auto bininfo = AmdGpu::SearchBinaryInfo(cs.Address<u32*>());
    BcpsCompute c{};
    c.code = cs.Address<const u32*>();
    c.code_dwords = u32(bininfo.length / 4);
    c.hash = info.pgm_hash;
    c.user_regs = u32(cs.settings.num_user_regs);
    c.vgprs = (u32(cs.settings.num_vgprs) + 1) * 4;
    c.lds = cs.SharedMemSize();
    c.num_thread[0] = cs.num_thread_x.full;
    c.num_thread[1] = cs.num_thread_y.full;
    c.num_thread[2] = cs.num_thread_z.full;
    c.tgid_enable = u32(cs.settings.tgid_enable) | u32(cs.settings.tg_size_enable) << 3;
    c.dim[0] = dim_override ? dim_override[0] : cs.dim_x;
    c.dim[1] = dim_override ? dim_override[1] : cs.dim_y;
    c.dim[2] = dim_override ? dim_override[2] : cs.dim_z;
    c.border_base = liverpool->regs.ta_bc_base.Address();
    c.guest_sync = g_bcps_cs_wait, c.guest_cmd = g_bcps_cs_cmd;
    BcpsSyncSay("cs", u32(info.pgm_hash), 0);
    // FORCE_START_AT_000 leaves the start registers out; else the sizes of the packet are where the groups end, not how many there are.
    if (!(cs.dispatch_initiator >> 2 & 1)) {
        c.start[0] = cs.start_x;
        c.start[1] = cs.start_y;
        c.start[2] = cs.start_z;
    }
    c.user_data = cs.user_data.data();
    c.flat = info.flattened_ud_buf.empty() ? nullptr : info.flattened_ud_buf.data();
    c.nflat = u32(info.flattened_ud_buf.size());
    c.indirect_va = s.indirect_va;
    for (const auto& desc : info.buffers) {
        if (desc.buffer_type != Shader::BufferType::Guest || !desc.is_written) {
            continue;
        }
        const AmdGpu::Buffer b = desc.GetSharp(info);
        if (b.Valid() && b.base_address && c.nwritten < std::size(c.written)) {
            c.written[c.nwritten][0] = b.base_address;
            c.written[c.nwritten++][1] = b.GetSize();
        }
    }
    BcpsComputeResult r;
    s.compute(&c, &r);
    if (!r.submitted && r.ok && r.native_err && s.errors_logged < 64) {
        if (std::FILE* f = s.Out("native-errors.log")) {
            std::fprintf(f, "frame %llu compute %016llx: %s\n", (unsigned long long)s.frame, (unsigned long long)c.hash, r.native_err);
            std::fclose(f);
            s.errors_logged++;
        }
    }
    return r.submitted;
}

// A speed-up shadPS4 has too, nothing depends on it: the shader's buffers cover the whole heap, so run like any other it makes
// every texture in there doubtful (200 ms a frame while loading). Its rows say what is really copied.
// BCPS_NATIVE_HLE_COPY=0: the shader itself.
bool Rasterizer::LayerCopyShader(const Shader::Info& info, u32 dim_x) {
    static const char* rows_env = std::getenv("BCPS_NATIVE_HLE_COPY");
    static const bool rows = !rows_env || std::atoi(rows_env);
    if (!rows || info.pgm_hash != 0xfefebf9fULL) {
        return false;
    }
    const auto ctl_sharp = info.buffers[0].GetSharp(info);
    const auto src_sharp = info.buffers[1].GetSharp(info);
    const auto dst_sharp = info.buffers[2].GetSharp(info);
    const u32 stride = dst_sharp.GetStride();
    if (!stride || stride != src_sharp.GetStride() || ctl_sharp.GetStride() != 12 ||
        !ctl_sharp.base_address || !src_sharp.base_address || !dst_sharp.base_address) {
        std::fprintf(stderr, "BCPS copy-shader HLE: bad descriptors stride=%u ctl=%u\n", stride,
                     ctl_sharp.GetStride());
        return false;
    }
    char err[256] = "";
    if (s.cp_copy_rows(dst_sharp.base_address, src_sharp.base_address, ctl_sharp.base_address, dim_x, stride, err, sizeof(err))) {
        std::fprintf(stderr, "BCPS copy-shader HLE batch failed: %s\n", err);
        return false;
    }
    s.row_copies++;
    return true;
}

// A dispatch that writes over a CMASK or HTILE surface without reading one clears it.
void Rasterizer::NoteComputeClear(const Shader::Info& info) {
    const auto each = [&](bool written, auto&& f) {
        for (const auto& desc : info.buffers) {
            if (desc.IsSpecial() || desc.is_written != written) {
                continue;
            }
            if (const AmdGpu::Buffer b = desc.GetSharp(info); b.Valid() && b.base_address && f(b.base_address)) {
                return true;
            }
        }
        return false;
    };
    if (info.has_bitwise_xor || each(false, [&](VAddr a) { return meta.IsMeta(a); })) {
        return;
    }
    each(true, [&](VAddr a) {
        if (meta.ClearMeta(a) && meta.Log()) {
            std::fprintf(stderr, "META compute %#llx by %#llx\n", (unsigned long long)a, (unsigned long long)info.pgm_hash);
        }
        return false;
    });
}

void Rasterizer::LayerDispatch(const Shader::Info& info) {
    NoteComputeClear(info);
    s.ApplySampledFills(&info);
    ++(LayerCompute(info, nullptr) ? s.computes_done : s.computes_lost);
}

void Rasterizer::LayerDispatchIndirect(const Shader::Info& info, VAddr address, u32 offset, u32 size) {
    NoteComputeClear(info);
    s.ApplySampledFills(&info);
    const u64 arg_va = u64(address) + offset;
    bool done = false;
    if (size >= 12 && arg_va >= address && MappedSize(arg_va, 12) >= 12) {
        u32 dim[3] = {1, 1, 1}; // placeholders if the GPU reads the counts itself
        if (s.gpu_pending(arg_va, 12)) {
            s.indirect_va = arg_va;
        } else {
            std::memcpy(dim, reinterpret_cast<const void*>(arg_va), sizeof(dim));
        }
        done = LayerCompute(info, dim);
        s.indirect_va = 0;
    }
    ++(done ? s.computes_done : s.computes_lost);
}

bool Rasterizer::LayerFill(VAddr address, u32 num_bytes, u32 value, bool is_gds) {
    if (!s.on) {
        return false;
    }
    if (!is_gds && meta.FillMeta(address, num_bytes, value) && meta.Log()) {
        std::fprintf(stderr, "META fill %#llx+%#x value %#x\n", (unsigned long long)address, num_bytes, value);
    }
    char err[256] = "";
    if (s.cp_fill(address, num_bytes, value, is_gds, err, sizeof(err))) {
        std::fprintf(stderr, "BCPS CP fill failed: %s\n", err);
        return false;
    }
    s.cp_ops++;
    return true;
}

bool Rasterizer::LayerCopy(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    if (!s.on) {
        return false;
    }
    char err[256] = "";
    if (s.cp_copy(dst, src, num_bytes, dst_gds, src_gds, err, sizeof(err))) {
        std::fprintf(stderr, "BCPS CP copy failed: %s\n", err);
        return false;
    }
    s.cp_ops++;
    return true;
}

bool Rasterizer::BcpsShadowGdsStore(u64 dst, u32 gds_index, u32 num_dwords) {
    static u32 told = 0;
    if (told < 12) {
        ++told;
        std::fprintf(stderr, "NATIVE-GDS store %#llx index %u dwords %u\n", (unsigned long long)dst, gds_index, num_dwords);
    }
    return LayerCopy(dst, gds_index, num_dwords * 4, false, true);
}

void Rasterizer::LayerFastClear() {
    const auto& col = liverpool->regs.color_buffers[0];
    if (!col) {
        return;
    }
    const u32 bpe = NumBitsPerBlock(AmdGpu::DataFormat(col.info.format)) / 8;
    decltype(s.pending_fills)::mapped_type f{};
    if (col.NumSamples() == 1 && (bpe <= 4 || (bpe == 8 && col.clear_word0 == col.clear_word1))) {
        // One repeated word needs no knowledge of the tiling, and the library carries it to the live target.
        f.word = bpe == 1   ? (col.clear_word0 & 0xff) * 0x01010101u
                 : bpe == 2 ? (col.clear_word0 & 0xffff) * 0x00010001u
                            : col.clear_word0;
        const u32 slice = col.GetColorSliceSize(), first = col.view.slice_start;
        f.dst = (u64(col.base_address) << 8) + u64(first) * slice;
        f.bytes = slice * (col.view.slice_max - first + 1);
        f.frame = s.frame;
        s.pending_fills[u64(col.base_address) << 8] = f;
    }
    s.pending_clears[u64(col.base_address) << 8] = {col.clear_word0, col.clear_word1};
}

// CB_COLOR_CONTROL.MODE = resolve: MRT0 with several samples per pixel into MRT1. The colour block of gfx10 does it as the
// PS4's does, for the pixels the draw covers, so it is drawn like any other.
bool Rasterizer::ResolvesByDraw() const {
    const auto &a = liverpool->regs.color_buffers[0], &b = liverpool->regs.color_buffers[1];
    return a && b && a.NumSamples() > 1 && b.NumSamples() == 1 && a.info.format == b.info.format &&
           a.info.number_type == b.info.number_type && a.info.comp_swap == b.info.comp_swap;
}

// With one sample it is a copy of bytes when both are laid out alike.
void Rasterizer::LayerResolve() {
    const auto &a = liverpool->regs.color_buffers[0], &b = liverpool->regs.color_buffers[1];
    const u32 size = a.GetColorSliceSize();
    const bool plain = a.NumSamples() == 1 && b.NumSamples() == 1 && size == b.GetColorSliceSize() && a.info.format == b.info.format &&
                       a.pitch.tile_max == b.pitch.tile_max && a.attrib.tile_mode_index == b.attrib.tile_mode_index;
    static u32 told = 0;
    if (told++ < 8) {
        std::fprintf(stderr, "BCPS resolve %llx -> %llx %u bytes samples %u/%u%s\n", static_cast<unsigned long long>(a.Address()),
                     static_cast<unsigned long long>(b.Address()), size, a.NumSamples(), b.NumSamples(), plain ? "" : " NOT DONE");
    }
    if (plain) {
        (void)LayerCopy(b.Address() + u64(b.view.slice_start) * size, a.Address() + u64(a.view.slice_start) * size, size,
                                   false, false);
    }
}
// The depth block copies its read surface to its write surface (both have the same layout: one set of registers).
void Rasterizer::LayerDepthCopy(bool depth, bool stencil) {
    const auto& regs = liverpool->regs;
    const auto& db = regs.depth_buffer;
    const u64 texels = (u64(db.depth_slice.tile_max) + 1) * 64 * db.NumSamples();
    const u32 zb = u32(db.z_info.format) == 1 ? 2 : 4;
    static u32 told = 0;
    if (told++ < 8) {
        std::fprintf(stderr, "BCPS depth copy z=%d s=%d %llx -> %llx, %llx -> %llx, %llu texels\n", depth, stencil,
                     static_cast<unsigned long long>(db.DepthAddress()), static_cast<unsigned long long>(db.DepthWriteAddress()),
                     static_cast<unsigned long long>(db.StencilAddress()), static_cast<unsigned long long>(db.StencilWriteAddress()),
                     static_cast<unsigned long long>(texels));
    }
    for (u64 slice = regs.depth_view.slice_start; slice < regs.depth_view.NumSlices(); ++slice) {
        if (depth) {
            (void)LayerCopy(db.DepthWriteAddress() + slice * texels * zb, db.DepthAddress() + slice * texels * zb,
                                       u32(texels * zb), false, false);
        }
        if (stencil) {
            (void)LayerCopy(db.StencilWriteAddress() + slice * texels, db.StencilAddress() + slice * texels, u32(texels),
                                       false, false);
        }
    }
}

void Rasterizer::OnFence() {
    s.fence();
}

static int GnmLog();
static double GnmMs();
static void WriteLabel(uint64_t addr, uint64_t data, uint32_t bytes) {
    if (GnmLog()) std::fprintf(stderr, "GNM %.3f written %#llx = %#llx bytes=%#x\n", GnmMs(), (unsigned long long)addr, (unsigned long long)data, bytes);
    // What SignalFence does in liverpool.cpp; called on the native runtime's thread.
    const auto irq = [bytes] { // BCPS_LABEL_IRQ: the game's end-of-pipe event comes after the write, as on the console
        if (bytes & 0x200) {
            Platform::IrqC::Instance()->Signal(static_cast<Platform::InterruptId>(bytes >> 16 & 0xff));
        }
    };
    const u32 size = bytes & 0xff;
    if (!size) {
        irq();
        return;
    }
    if (bytes & 0x400) { // BCPS_LABEL_CLOCK
        data = data == 1 ? AmdGpu::GetGpuPerfCounter() : AmdGpu::GetGpuClock64();
    }
    if (size == 4 && (bytes & 0x100)) { // BCPS_LABEL_CAS: only where 2 still stands; the game may have freed the label
        const u32 old = Core::Memory::Instance()->BcpsCasBacking(addr, 2, u32(data));
        static std::atomic<u32> n{0};
        if (old != 2 && n++ < 64) {
            std::fprintf(stderr, "NATIVE-LAB raced: %#llx held %#x at the store, dropped\n", (unsigned long long)addr, old);
        }
        irq();
        return;
    }
    ASSERT(Core::Memory::Instance()->TryWriteBacking(reinterpret_cast<void*>(addr), &data, size));
    irq();
}

// The last label writes and waits of the command processor, for the report about a queue that waits too long.
struct LabelNote { char kind; u32 n; u64 addr, value; };
static std::array<LabelNote, 4096> label_notes;
static std::atomic<u32> label_count{0};

static void Note(char kind, u64 addr, u64 value) {
    const u32 n = label_count.fetch_add(1, std::memory_order_relaxed);
    label_notes[n % label_notes.size()] = {kind, n, addr, value};
}

static double NowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static struct { u64 addr; u32 ref, mask, func; int result; double first, last; } last_wait; // of the command thread

void Rasterizer::BcpsTellLabels(u64 addr) {
    const u32 count = label_count;
    const u32 first = count > label_notes.size() ? count - u32(label_notes.size()) : 0;
    std::string text;
    for (u32 i = first; i < count; ++i) {
        const auto& note = label_notes[i % label_notes.size()];
        if (count - i <= 24 || note.kind == 'd' || (note.addr <= addr + 32 && note.addr + 64 > addr)) {
            text += fmt::format(" {}{}:{:x}={:x}", note.kind, note.n, note.addr, note.value);
        }
    }
    LOG_WARNING(Render, "labels (e end of pipe, s end of shader, r release, w write data, f fill, c copy, ? wait, d the game's doorbell: queue=new end), near this "
                "address and the last ones:{}", text);
    if (s.tell) {
        char lib[1500] = "";
        s.tell(lib, sizeof(lib));
        LOG_WARNING(Render, "native: {}", lib);
    }
}

bool Rasterizer::BcpsShadowLabel(int kind, u64 addr, u64 data, u32 bytes) {
    Note(kind == 3 ? 'r' : kind == 2 ? 's' : 'e', addr, data);
    if (GnmLog()) std::fprintf(stderr, "GNM %.3f label kind=%d %#llx = %#llx bytes=%#x\n", GnmMs(), kind, (unsigned long long)addr, (unsigned long long)data, bytes);
    return s.label(kind, addr, data, bytes, WriteLabel);
}

// The command thread turns to another of the game's queues, 0: the graphics.
void BcpsQueue(int queue) {
    static int last = 0;
    if (queue == last || !s.on) return;
    last = queue;
    s.queue(queue);
}

int Rasterizer::BcpsShadowLabelWait(u64 addr, u32 ref, u32 mask, u32 func) {
    const int r = s.label_wait(addr, ref, mask, func);
    if (r == 1) { // asked again and again while a queue waits
        Note('?', addr, ref);
    }
    if (last_wait.addr != addr || last_wait.ref != ref || r == 1) last_wait.first = NowMs();
    last_wait.addr = addr, last_wait.ref = ref, last_wait.mask = mask, last_wait.func = func, last_wait.result = r, last_wait.last = NowMs();
    return r;
}
// Libraries that write into the game's memory by themselves, for the same table (BCPS_NATIVE_WRITERS=1).
void BcpsNoteWrite(const void* at, size_t size, int who) {
    if (s.wrote && at) s.wrote(reinterpret_cast<uint64_t>(at), size, who);
}

// Where everything stood when the game crashed: a game that takes a slow GPU for a dead one ends itself, and then the
// question is what it had waited for.
size_t BcpsWhereWasIt(char* out, size_t size) {
    size_t at = 0;
    const auto add = [&](const char* format, auto... a) {
        const int n = std::snprintf(out + at, size - at, format, a...);
        at = std::min(at + size_t(std::max(n, 0)), size - 1);
    };
    const double now = NowMs();
    if (last_wait.addr) {
        add("[crash] the command stream last asked for label %llx (reference %x, mask %x, function %u, answer %d) %.1f ms ago, the first time %.1f ms ago\n", (unsigned long long)last_wait.addr,
            last_wait.ref, last_wait.mask, last_wait.func, last_wait.result, now - last_wait.last, now - last_wait.first);
    }
    if (s.tell) {
        char lib[1500] = "";
        s.tell(lib, sizeof(lib));
        add("[crash] native: %s\n", lib);
    }
    const u32 count = label_count;
    add("%s", "[crash] labels (e end of pipe, s end of shader, r release, w write data, f fill, c copy, ? wait, d doorbell):");
    for (u32 i = count > 60 ? count - 60 : 0; i < count; ++i) {
        const auto& note = label_notes[i % label_notes.size()];
        add(" %c%u:%llx=%llx", note.kind, note.n, (unsigned long long)note.addr, (unsigned long long)note.value);
    }
    add("%s", "\n");
    return at;
}

bool Rasterizer::BcpsShadowWriteData(u64 addr, const void* data, u32 bytes) {
    Note('w', addr, *static_cast<const u32*>(data));
    if (s.write_data(addr, data, bytes)) {
        return true;
    }
    s.before_write(addr, bytes);
    return false;
}

void Rasterizer::BcpsBeforeRead(u64 addr, u32 bytes) {
    s.before_read(addr, bytes);
}

bool Rasterizer::BcpsShadowQuery(u64 addr, u64 value, u32 n) {
    return s.query(addr, value, n);
}

void Rasterizer::NoteOp(const char* op, u64 a, u64 b, u64 c, u64 d, u64 e) {
    if (op[0] == 'f' || (op[0] == 'c' && op[1] == 'o')) {
        Note(op[0], a, op[0] == 'f' ? c : b);
    }
    static const bool trace = Is("BCPS_SHADOW_TRACE_OPS");
    if (!trace) {
        return;
    }
    if (std::FILE* out = s.Out("native-ops.log")) {
        std::fprintf(out, "frame %llu draw %llu op=%s a=%#llx b=%#llx c=%#llx d=%#llx e=%#llx\n", (unsigned long long)s.frame,
                     (unsigned long long)s.frame_draw, op, (unsigned long long)a, (unsigned long long)b, (unsigned long long)c,
                     (unsigned long long)d, (unsigned long long)e);
        std::fclose(out);
    }
}

// The upscaler's quality menu opens with both sticks pressed; nothing listens yet.

bool BcpsHold(u64 uid) {
    return s.on && s.hold(uid) == 0;
}
void BcpsDisplayWait(u32 token) {
    if (token) s.display_wait(token);
}
// BCPS_NATIVE_FRAME_GATE, bits: 1 the first submit of a frame returns to the game only after the GPU has finished the
// frame before and its labels are written, as on the PS4 (the game then writes over the tables of that frame and frees its
// labels: a late one lands in somebody else's data). 2 the command thread also waits until the native side has read all of
// the frame. 4 instead of 1: the submits get through, the end of the frame waits for the frame before (one thread makes all
// the submits in a row, and the next frame is built after its end). 0 off, default 1. With 4 or 6 the game writes over
// vertices and tables of the interface that the GPU has not read yet: a grid or a stripe over the whole screen for one frame
// at item changes (2026-12-22). 1 costs ~6 % of the speed; do not trade it back.
// 9 (needs BCPS_NATIVE_SNAP=1): as 1, but the GPU need only have finished what uses the game's memory; the end of the frame
// works on copies.
static int FrameGate() {
    static const int on = [] { const char* e = std::getenv("BCPS_NATIVE_FRAME_GATE"); return e && *e ? std::atoi(e) : 1; }();
    return on;
}
static std::atomic<u32> g_frame_token{0};
void BcpsFrameParsed() {
    if (GnmLog()) std::fprintf(stderr, "GNM %.3f parsed\n", GnmMs());
    if (!FrameGate() || !s.on) return;
    s.table_check();
    const u32 read = FrameGate() & 2 ? s.display_fence(1) : 0;
    if (FrameGate() & 5) g_frame_token = s.display_fence(FrameGate() & 8 ? 2 : 0);
    BcpsDisplayWait(read);
}
// Whether work of the GPU that is not done yet writes there.
bool BcpsCodePending(const u32* code, u32 bytes) {
    return s.on && s.gpu_pending(reinterpret_cast<u64>(code), bytes);
}
// The command thread is about to read a shader's code. Games that stream their data write it with the GPU (a copy or an
// unpacking dispatch): work that is still queued or running has to be finished first, or older bytes are read.
void BcpsCodeReady(const u32* code) {
    if (!code || !s.on) {
        return;
    }
    const auto ready = [](const void* at, u32 bytes) {
        const u64 a = reinterpret_cast<u64>(at);
        if (!s.gpu_pending(a, bytes)) {
            return;
        }
        s.before_write(a, bytes);
        static u32 said;
        if (said++ < 60) {
            std::fprintf(stderr, "NATIVE-CODE-WAIT %#llx+%u\n", static_cast<unsigned long long>(a), bytes);
        }
    };
    ready(code, 256);
    if (code[0] == 0xBEEB03FF && code[1] < 0x40000) { // where the program's length and hash are
        BcpsShaderInfoAt(code, (code[1] + 1) * 8);
        ready(code + 64, (code[1] + 1) * 8 + 64);
    } else {
        // Does not say where it ends: the end is looked for piece by piece, so that only writes to the program itself are
        // waited for, and kept for this address and these first bytes. Without that, 64 KB behind it counted as the program,
        // and every write of the GPU in there was waited for in every frame (The Order 1886 streams its data next to a few
        // such programs: 30 to 60 ms).
        struct End {
            u64 sum;
            u32 at; // dword where its BinaryInfo is
        };
        constexpr u32 kInfo = u32(sizeof(AmdGpu::BinaryInfo)), kPiece = 0x400;
        static std::mutex lock;
        static std::unordered_map<const u32*, End> ends;
        const auto valid = [&](u32 i) { return reinterpret_cast<const AmdGpu::BinaryInfo*>(code + i)->Valid(); };
        u64 sum = 14695981039346656037ull;
        for (u32 i = 0; i < 64; i++) {
            sum = (sum ^ code[i]) * 1099511628211ull;
        }
        std::scoped_lock hold{lock};
        if (const auto it = ends.find(code); it != ends.end() && it->second.sum == sum) {
            const u32 at = it->second.at;
            if (at * 4 + kInfo > 256) {
                ready(code + 64, at * 4 + kInfo - 256);
            }
            if (valid(at)) {
                return;
            }
        }
        for (u32 i = 0; i < 0x4000; i++) {
            if (i % kPiece == 0) {
                ready(code + i, kPiece * 4 + kInfo);
            }
            if (valid(i)) {
                ends[code] = {sum, i};
                return;
            }
        }
        static u32 lost;
        if (lost++ < 8) {
            std::fprintf(stderr, "NATIVE-CODE-END %#llx: no end within 64 KB\n", static_cast<unsigned long long>(reinterpret_cast<u64>(code)));
        }
    }
}
void BcpsCeDump(u64 addr, u32 bytes) {
    if (s.on) s.over(addr, bytes);
}
void BcpsNoteDoorbell(u32 queue, u32 end) {
    if (GnmLog()) std::fprintf(stderr, "GNM %.3f tid=%d doorbell queue=%u end=%u\n", GnmMs(), int(gettid()), queue, end);
    Note('d', queue, end);
}

u32 BcpsFrameToken() {
    return g_frame_token;
}
// BCPS_GNM_LOG=1: the game's submits: time, thread, size, wait, guest return addresses.
static int GnmLog() {
    static const int on = [] { const char* e = std::getenv("BCPS_GNM_LOG"); return e && *e == '1'; }();
    return on;
}
static double GnmMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void BcpsFrameWait(u32 token, int where) {
    if (!(FrameGate() & where)) return;
    const double t0 = GnmLog() ? GnmMs() : 0;
    BcpsDisplayWait(token);
    if (GnmLog() && GnmMs() - t0 > 0.02) std::fprintf(stderr, "GNM %.3f tid=%d wait %.2f ms\n", GnmMs(), int(gettid()), GnmMs() - t0);
}
void BcpsSubmitNote(u32 count, u32 bytes, void* frame) {
    if (!GnmLog()) return;
    std::string t;
    const u64* fp = static_cast<const u64*>(frame);
    for (int i = 0; i < 9 && fp; i++) {
        const u64 ret = fp[1], up = fp[0];
        if (ret < 0x100000000ull) t += fmt::format(" {:x}", ret);
        if (up <= u64(fp) || up - u64(fp) > 0x10000) break;
        fp = reinterpret_cast<const u64*>(up);
    }
    std::fprintf(stderr, "GNM %.3f tid=%d submit n=%u bytes=%u from%s\n", GnmMs(), int(gettid()), count, bytes, t.c_str());
}

// BCPS_CRASH_DUMP=FILE, from the signal handler: the 23 registers of the context, then for every register that points
// into the game's memory a record {address, size} and up to 1 MB around it. System calls only.
// What the log needs to find a crash in a game nobody knows yet: the registers, the code before the return address and
// the stack's values that point into the game's modules ("Loading module X to ADDRESS" in the same log has the bases).
static void BcpsCrashReport(const greg_t* r) {
    static std::atomic<int> done{0}; // the first two threads that crash; one after the other
    if (done.fetch_add(1) > 1) return;
    static std::mutex one;
    const std::scoped_lock lock{one};
    const int mem = open("/proc/self/mem", O_RDONLY);
    if (mem < 0) return;
    static const char* const names[] = {"r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "rdi",
                                        "rsi", "rbp", "rbx", "rdx", "rax", "rcx", "rsp", "rip"};
    static u64 stack[2048];
    static char text[16384]; // one write at the end: other threads go on logging
    size_t at = 0;
    const auto add = [&](const char* format, auto... a) {
        const int n = std::snprintf(text + at, sizeof(text) - at, format, a...);
        at = std::min(at + size_t(std::max(n, 0)), sizeof(text) - 1);
    };
    char who[16] = {};
    prctl(PR_GET_NAME, who);
    add("[crash] %s:", who);
    for (int i = 0; i < 17; i++) add(" %s=%llx", names[i], (unsigned long long)r[i]);
    const ssize_t got = pread(mem, stack, sizeof(stack), off_t(r[REG_RSP]));
    // What the pointers among the registers show.
    add("%s", "\n[crash] memory:");
    for (int i = 0; i < 15; i++) {
        u64 q[4];
        if (u64(r[i]) < 0x10000 || pread(mem, q, sizeof(q), off_t(r[i])) != sizeof(q)) continue;
        add(" %s{%llx %llx %llx %llx}", names[i], (unsigned long long)q[0], (unsigned long long)q[1],
            (unsigned long long)q[2], (unsigned long long)q[3]);
    }
    // Who wrote last where they point (BCPS_NATIVE_WRITERS=1).
    if (s.writers) {
        char who_wrote[600];
        for (int i = 0; i < 15; i++) {
            if (u64(r[i]) < 0x10000 || u64(r[i]) >> 40 || !s.writers(u64(r[i]), who_wrote, sizeof(who_wrote))) continue;
            add("\n[crash] writers near %s=%llx:%s", names[i], (unsigned long long)r[i], who_wrote);
        }
    }
    add("%s", "\n[crash] stack, offset:value of what may be a return address:");
    int shown = 0;
    for (ssize_t i = 0; i < got / 8 && shown < 48; i++) {
        u8 before[8];
        const u64 v = stack[i];
        if (v < 0x400000 || v >= 0x800000000ull || pread(mem, before, 8, off_t(v - 8)) != 8) continue;
        // call rel32, call [rip+x] or call reg / [reg+x] right before it
        const bool call = before[3] == 0xE8 || (before[2] == 0xFF && (before[3] & 0x38) == 0x10) ||
                          (before[6] == 0xFF && (before[7] & 0x38) == 0x10) ||
                          (before[5] == 0xFF && (before[6] & 0x38) == 0x10);
        if (call) add(" %zx:%llx", size_t(i) * 8, (unsigned long long)v), shown++;
    }
    // The emulator's own part of the way: offsets for addr2line in the shadps4 with its symbols.
    Dl_info me{};
    if (dladdr(reinterpret_cast<const void*>(&BcpsCrashReport), &me)) {
        const u64 base = u64(me.dli_fbase);
        add("%s", "\n[crash] in the emulator:");
        if (u64(r[REG_RIP]) - base < 0x2000000) add(" %llx", (unsigned long long)(u64(r[REG_RIP]) - base));
        shown = 0;
        for (ssize_t i = 0; i < got / 8 && shown < 40; i++) {
            u8 before[8];
            const u64 v = stack[i];
            if (v - base >= 0x2000000 || pread(mem, before, 8, off_t(v - 8)) != 8) continue;
            if (before[3] == 0xE8 || before[2] == 0xFF || before[6] == 0xFF || before[5] == 0xFF) {
                add(" %llx", (unsigned long long)(v - base)), shown++;
            }
        }
    }
    add("%s", "\n");
    (void)!write(2, text, at);
    close(mem);
    at = BcpsWhereWasIt(text, sizeof(text));
    (void)!write(2, text, at);
}

void BcpsCrashDump(void* context) {
    static std::atomic<bool> once{false};
    if (context) BcpsCrashReport(static_cast<ucontext_t*>(context)->uc_mcontext.gregs);
    const char* f = std::getenv("BCPS_CRASH_DUMP");
    if (!f || !*f || !context || once.exchange(true)) return;
    const int out = open(f, O_WRONLY | O_CREAT | O_TRUNC, 0644), mem = open("/proc/self/mem", O_RDONLY);
    if (out < 0 || mem < 0) return;
    const greg_t* const r = static_cast<ucontext_t*>(context)->uc_mcontext.gregs;
    (void)!write(out, r, 23 * 8);
    static u8 page[4096];
    u64 have[17], n = 0;
    for (int i = 0; i < 17; i++) {
        const u64 a = u64(r[i]);
        if (a < 0x100000000ull || a >= 0x10000000000ull) continue;
        const u64 lo = (a & ~0xfffull) - 0x80000;
        bool seen = false;
        for (u64 k = 0; k < n; k++) seen |= a >= have[k] + 0x20000 && a < have[k] + 0xe0000;
        if (seen) continue;
        have[n++] = lo;
        const u64 head[2] = {lo, 0x100000};
        (void)!write(out, head, 16);
        for (u64 o = 0; o < 0x100000; o += 4096) {
            std::memset(page, 0xEE, sizeof(page)); // not readable
            (void)!pread(mem, page, 4096, off_t(lo + o));
            (void)!write(out, page, 4096);
        }
    }
    fsync(out);
    close(out);
    close(mem);
}

void Rasterizer::BcpsNativeScenes(u32 out_w, bool move) {
    if (s.on) {
        s.helix_mode(!out_w ? 0 : move ? 2 : 1, out_w);
    }
}
std::pair<std::string, std::string> Rasterizer::BcpsNativeCompiler() const {
    Dl_info d{};
    if (!s.on || !dladdr(reinterpret_cast<void*>(s.helix_mode), &d) || !d.dli_fname) {
        return {};
    }
    const std::filesystem::path at = std::filesystem::path(d.dli_fname).parent_path();
    const char *const lib = std::getenv("BCPS_PS4ACO"), *const server = std::getenv("BCPS_ACO_SERVER");
    return {server && *server ? std::string(server) : (at / "../bin/bcps_aco_server").string(),
            lib && *lib ? std::string(lib) : (at / "libps4aco.so").string()};
}
bool Rasterizer::BcpsNativeScene(u32 token, BcpsScreenScene& scene) {
    constexpr u64 kUid = 1ull << 63; // no picture has this number
    BcpsHxFrame f;
    if (!s.on || !token || s.helix_frame(token, &f, sizeof(f)) || !f.camera) {
        return false;
    }
    if (!bcps_screen_has(kUid)) {
        int fd = -1;
        uint64_t size = 0;
        if (s.helix_buffer(&fd, &size) || bcps_screen_import(kUid, fd)) {
            return false;
        }
    }
    scene = {};
    scene.uid = kUid, scene.offset = f.off_depth, scene.pitch = f.depth_pitch, scene.rows = f.depth_rows;
    scene.w = f.width, scene.h = f.height;
    std::memcpy(scene.jitter, f.jitter, sizeof(scene.jitter));
    std::memcpy(scene.depth_scale, f.depth_scale, sizeof(scene.depth_scale));
    std::memcpy(scene.reproj, f.reproj, sizeof(scene.reproj));
    scene.near_z = f.near_z, scene.far_z = f.far_z, scene.fov_y = f.fov_y;
    scene.inverted = f.inverted != 0, scene.cut = f.camera == 2;
    return true;
}

bool Rasterizer::BcpsNativePicture(VAddr va, u32 pitch, bool tiled, u32 bpe, BcpsScreenPic& pic, u32& token) {
    if (!s.on || !va || !pic.w || !pic.h) {
        return false;
    }
    s.display_info(va, pitch, pic.h, bpe, tiled);
    char err[256] = "";
    for (int round = 0; round < 3; ++round) {
        u64 uid = 0, bytes = 0, content = 0;
        u32 w = 0, h = 0, have = 0, mode = 0;
        token = 0;
        if (s.display(va, &uid, &w, &h, &have, &mode, &bytes, &content, &token)) {
            // The slow way waits until the picture is complete.
            token = 0;
            if (s.export_target(va, 0, nullptr, &uid, &w, &h, &have, &mode, &bytes, &content, err, sizeof(err))) {
                break;
            }
        }
        if (!w || !h || have != bpe || pic.w > w || pic.h > h) {
            std::snprintf(err, sizeof(err), "the target is %ux%u with %u bytes a pixel, the display buffer %ux%u with %u", w, h, have,
                          pic.w, pic.h, bpe);
            break;
        }
        if (!token) {
            token = s.display_fence(0);
        }
        if (bcps_screen_has(uid)) {
            pic.uid = uid, pic.image_w = w, pic.image_h = h, pic.sw_mode = mode;
            return true;
        }
        int fd = -1;
        if (s.export_target(va, 0, &fd, &uid, &w, &h, &have, &mode, &bytes, &content, err, sizeof(err))) {
            break;
        }
        if (bcps_screen_import(uid, fd)) { // takes the file over
            std::snprintf(err, sizeof(err), "the screen cannot use the picture's memory");
            break;
        }
    }
    static u32 told = 0;
    if (told++ < 16) {
        LOG_WARNING(Render, "The picture at {:#x} is not shown: {}", va, err);
    }
    return false;
}

} // namespace Native
