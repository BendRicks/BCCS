// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
//
// What the command processor asks for, handed to the layer (libbcps_shadow.so), which draws it with the GPU's own commands.
#pragma once

#include <algorithm>
#include <functional>
#include <string_view>
#include <thread>
#include <boost/icl/interval_set.hpp>
#include <fmt/format.h>

#include "video_core/renderer_native/bcps_screen.h"
#include "common/recursive_lock.h"
#include "common/sx_lock.h"
#include "common/types.h"
#include "video_core/renderer_native/meta.h"
#include "video_core/renderer_native/programs.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Core {
class MemoryManager;
}

namespace Native {

class Rasterizer {
public:
    explicit Rasterizer(AmdGpu::Liverpool* liverpool);
    ~Rasterizer();

    void Draw(bool is_indexed, u32 index_offset = 0);
    void DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 size, u32 max_count, VAddr count_address,
                      u16 vertex_sgpr_offset, u16 instance_sgpr_offset);
    void DispatchDirect();
    void DispatchIndirect(VAddr address, u32 offset, u32 size);
    void FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds);
    void CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds);
    void OnFence();

    // The names of the draws are of use only to a graphics debugger.
    void ScopeMarker(fmt::string_view, fmt::format_args, auto&& func) {
        func();
    }

    bool IsMapped(VAddr addr, u64 size);
    /// How much of the memory from ADDR on is mapped, at most SIZE.
    u64 MappedSize(VAddr addr, u64 size);
    void MapMemory(VAddr addr, u64 size);
    void RegisterMemory(VAddr addr, u64 size); // other memory may lie behind these addresses now
    void UnmapMemory(VAddr addr, u64 size);

    // bcps_hook.cpp: the layer's own functions.
    /// The finished picture the game has drawn at VA. In: pic.w, pic.h; out: the rest, and when the GPU has finished it.
    // For an upscaler that puts a picture together from many frames: from now on the layer keeps what it needs of each, MOVE: and
    // moves the scene by parts of a pixel; OUT_W 0: no more.
    void BcpsNativeScenes(u32 out_w, bool move);
    bool BcpsNativeScene(u32 token, BcpsScreenScene& scene); // once the picture of TOKEN is complete
    std::pair<std::string, std::string> BcpsNativeCompiler() const; // bcps_aco_server and its library
    bool BcpsNativePicture(VAddr va, u32 pitch, bool tiled, u32 bpe, BcpsScreenPic& pic, u32& token);
    bool BcpsShadowGdsStore(u64 dst, u32 gds_index, u32 num_dwords); // true: the native runtime writes it
    bool BcpsShadowLabel(int kind, u64 addr, u64 data, u32 bytes);   // true: written later by the native runtime
    int BcpsShadowLabelWait(u64 addr, u32 ref, u32 mask, u32 func);  // 1: a queued label satisfies the wait, 2: none does yet
    void BcpsTellLabels(u64 addr);
    void BcpsBeforeRead(u64 addr, u32 bytes);                        // a condition the command processor looks at itself
    bool BcpsShadowQuery(u64 addr, u64 value, u32 n);                // true: written by the native runtime
    bool BcpsShadowWriteData(u64 addr, const void* data, u32 bytes); // true: written by the native runtime

private:
    bool FilterDraw();
    void EliminateFastClear();
    void Attach(Programs& programs) const;

    void OpenLayer();
    bool LayerDraw(const Programs& programs, bool is_indexed, u32 index_offset, u32 num_indices, u32 num_instances, bool is_indirect,
                  const char* skip_why);
    void EachSlice(const Programs& programs, const std::function<void()>& draw);
    void LayerDrawDirect(const Programs& programs, bool is_indexed, u32 index_offset);
    void LayerDrawIndirect(const Programs& programs, bool is_indexed, VAddr arg_address, u32 offset, u32 stride, u32 max_count,
                          VAddr count_address, u16 vertex_sgpr_offset, u16 instance_sgpr_offset);
    void ConsumeClears(const Programs& programs);
    bool LayerCompute(const Shader::Info& info, const u32* dim_override);
    void LayerDispatch(const Shader::Info& info);
    void LayerDispatchIndirect(const Shader::Info& info, VAddr address, u32 offset, u32 size);
    void NoteComputeClear(const Shader::Info& info);
    bool LayerCopyShader(const Shader::Info& info, u32 dim_x);
    bool LayerFill(VAddr address, u32 num_bytes, u32 value, bool is_gds);
    bool LayerCopy(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds);
    void LayerFastClear();
    void LayerResolve();
    bool ResolvesByDraw() const;
    void LayerDepthCopy(bool depth, bool stencil);
    void NoteOp(const char* op, u64 a, u64 b, u64 c, u64 d, u64 e);

    AmdGpu::Liverpool* liverpool;
    Core::MemoryManager* memory;
    MetaTable meta;
    ProgramCache programs;
    boost::icl::interval_set<VAddr> mapped_ranges;
    Common::SxLock mapped_ranges_mutex;
};

} // namespace Native
