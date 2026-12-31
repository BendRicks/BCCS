// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <mutex>

#include "common/debug.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "core/kernel/kernel.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/renderer_native/bcps_drawctl.h"
#include "video_core/renderer_native/bcps_shadow.h"
#include "video_core/renderer_native/rasterizer.h"

namespace Native {

u64 g_bcps_mapped_gen; // raised whenever guest memory is mapped or unmapped
BcpsMapLog g_bcps_mapped_log; // and where: change number N at place N % BCPS_MAP_LOG
static void MemoryChanged(VAddr addr, u64 size) {
    static std::mutex mu;
    std::scoped_lock lock{mu};
    const u64 n = __atomic_load_n(&g_bcps_mapped_gen, __ATOMIC_RELAXED);
    g_bcps_mapped_log.at[n % BCPS_MAP_LOG] = {addr, addr + size};
    __atomic_store_n(&g_bcps_mapped_gen, n + 1, __ATOMIC_SEQ_CST);
}

Rasterizer::Rasterizer(AmdGpu::Liverpool* liverpool_)
    : liverpool{liverpool_}, memory{Core::Memory::Instance()}, programs{liverpool_} {
    if (!EmulatorSettings.IsNullGPU()) {
        OpenLayer();
        liverpool->BindRasterizer(this);
    }
    memory->SetRasterizer(this);
}

Rasterizer::~Rasterizer() = default;

// Draws that mean something else than drawing.
bool Rasterizer::FilterDraw() {
    using Mode = AmdGpu::ColorControl::OperationMode;
    const auto& regs = liverpool->regs;
    const auto mode = regs.color_control.mode;
    if (mode == Mode::EliminateFastClear || mode == Mode::FmaskDecompress) {
        EliminateFastClear();
        return false;
    }
    if (mode == Mode::Resolve) {
        if (ResolvesByDraw()) {
            return true;
        }
        LayerResolve();
        return false;
    }
    if (regs.primitive_type == AmdGpu::PrimitiveType::None) {
        return false;
    }
    const auto& db = regs.depth_buffer;
    const auto& force = regs.depth_render_override;
    const bool depth_copy = force.force_z_dirty && force.force_z_valid && db.DepthValid() && db.DepthWriteValid() &&
                            db.DepthAddress() != db.DepthWriteAddress();
    const bool stencil_copy = force.force_stencil_dirty && force.force_stencil_valid && db.StencilValid() &&
                              db.StencilWriteValid() && db.StencilAddress() != db.StencilWriteAddress();
    if (mode == Mode::Disable && (depth_copy || stencil_copy)) {
        // Without a colour buffer and with forced dirty depth: a copy from one depth surface to another.
        NoteOp("depthstencilcopy", db.DepthAddress(), db.DepthWriteAddress(), db.StencilAddress(), db.StencilWriteAddress(),
                   u32(depth_copy) | u32(stencil_copy) << 1);
        LayerDepthCopy(depth_copy, stencil_copy);
        return false;
    }
    return true;
}

// A cleared target that nothing was drawn into gets its colour.
void Rasterizer::EliminateFastClear() {
    const auto& col = liverpool->regs.color_buffers[0];
    NoteOp("eliminatefastclear", col.Address(), col.CmaskAddress(), u64(col.view.slice_start) << 32 | col.view.slice_max,
               col.info.raw, col.attrib.raw);
    if (!col || !col.info.fast_clear) {
        return;
    }
    meta.NoteColour(col);
    if (!meta.IsMetaCleared(col.CmaskAddress(), col.view.slice_start)) {
        return;
    }
    for (u32 slice = col.view.slice_start; slice <= col.view.slice_max; ++slice) {
        meta.TouchMeta(col.CmaskAddress(), slice, false);
    }
    LayerFastClear();
}

// Which targets the draw is attached to.
void Rasterizer::Attach(Programs& p) const {
    const auto& regs = liverpool->regs;
    p.colour = 0;
    if (regs.color_control.mode != AmdGpu::ColorControl::OperationMode::Disable) {
        for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
            if (p.mrt_mask >> cb & 1 && regs.color_buffers[cb] &&
                regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb)) {
                p.colour |= 1u << cb;
            }
        }
    }
    p.depth = (regs.depth_control.depth_enable && regs.depth_buffer.DepthValid()) ||
              (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid());
}

static bool Off(const Programs& p, const AmdGpu::Regs& regs) {
    const auto* ps = p.stages[u32(Shader::SwStage::Fragment)];
    const auto* vs = p.stages[u32(Shader::SwStage::Vertex)];
    const u64 vertex = vs ? vs->pgm_hash : 0;
    return ps ? BcpsDraws::Off('P', ps->pgm_hash, vertex, regs, ps, vs) : BcpsDraws::Off('V', vertex, vertex, regs, nullptr, vs);
}

void Rasterizer::Draw(bool is_indexed, u32 index_offset) {
    RENDERER_TRACE;
    Programs p;
    if (!FilterDraw() || !programs.Graphics(p) || Off(p, liverpool->regs)) {
        return;
    }
    Attach(p);
    EachSlice(p, [&] { LayerDrawDirect(p, is_indexed, index_offset); });
    DebugState.IncDrawCall();
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride, u32 max_count, VAddr count_address,
                              u16 vertex_sgpr_offset, u16 instance_sgpr_offset) {
    RENDERER_TRACE;
    Programs p;
    if (!FilterDraw() || !programs.Graphics(p, {vertex_sgpr_offset, instance_sgpr_offset, true}) || Off(p, liverpool->regs)) {
        return;
    }
    Attach(p);
    EachSlice(p, [&] {
        LayerDrawIndirect(p, is_indexed, arg_address, offset, stride, max_count, count_address, vertex_sgpr_offset, instance_sgpr_offset);
    });
    DebugState.IncDrawCall();
}

void Rasterizer::DispatchDirect() {
    RENDERER_TRACE;
    const auto& cs = *programs.Compute();
    if (BcpsDraws::Off('C', cs.pgm_hash, 0, liverpool->regs, &cs) || LayerCopyShader(cs, liverpool->GetCsRegs().dim_x)) {
        return;
    }
    LayerDispatch(cs);
    DebugState.IncDispatch();
}

void Rasterizer::DispatchIndirect(VAddr address, u32 offset, u32 size) {
    RENDERER_TRACE;
    NoteOp("dispatchindirect", address, offset, size, 0, 0);
    const auto& cs = *programs.Compute();
    if (BcpsDraws::Off('C', cs.pgm_hash, 0, liverpool->regs, &cs)) {
        return;
    }
    LayerDispatchIndirect(cs, address, offset, size);
    DebugState.IncDispatch();
}

void Rasterizer::FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds) {
    NoteOp("fillbuffer", address, num_bytes, value, is_gds, 0);
    (void)LayerFill(address, num_bytes, value, is_gds);
}

void Rasterizer::CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    NoteOp("copybuffer", dst, src, num_bytes, dst_gds, src_gds);
    (void)LayerCopy(dst, src, num_bytes, dst_gds, src_gds);
}

bool Rasterizer::IsMapped(VAddr addr, u64 size) {
    if (size == 0 || static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size) {
        return false;
    }
    const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    return boost::icl::contains(mapped_ranges, range);
}

u64 Rasterizer::MappedSize(VAddr addr, u64 size) {
    struct Slot { // the ranges asked for last, by this thread
        u64 gen;
        VAddr lo, hi;
    };
    thread_local Slot cs[4] = {};
    const u64 g0 = __atomic_load_n(&g_bcps_mapped_gen, __ATOMIC_ACQUIRE);
    for (int i = 0; i < 4; i++) {
        if (cs[i].gen == g0 && addr >= cs[i].lo && addr <= cs[i].hi && size <= cs[i].hi - addr) {
            if (i) {
                std::rotate(cs, cs + i, cs + i + 1);
            }
            return size;
        }
    }
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    const u64 g1 = __atomic_load_n(&g_bcps_mapped_gen, __ATOMIC_ACQUIRE);
    const auto it = mapped_ranges.find(addr);
    if (it == mapped_ranges.end()) {
        return 0;
    }
    std::rotate(cs, cs + 3, cs + 4);
    cs[0] = {g1, it->lower(), it->upper()};
    return std::min<u64>(size, cs[0].hi - addr);
}

void Rasterizer::MapMemory(VAddr addr, u64 size) {
    MemoryChanged(addr, size);
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges += decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
    MemoryChanged(addr, size);
}

void Rasterizer::RegisterMemory(VAddr addr, u64 size) {
    MemoryChanged(addr, size);
}

void Rasterizer::UnmapMemory(VAddr addr, u64 size) {
    MemoryChanged(addr, size);
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->SendCommand<true>([] {}); // the command thread may be reading there
    }
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges -= decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
    MemoryChanged(addr, size);
}

} // namespace Native
