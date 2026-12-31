// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
//
// The PS4 programs of a draw or a dispatch and what they use. What runs on the GPU is made by the layer (libbcps_shadow.so).
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <tsl/robin_map.h>

#include "shader_recompiler/info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_native/bcps_front_cache.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Native {

/// What the command thread has still to read of the buffer it is in; set at each packet.
struct CommandsLeft {
    const u32* at;
    size_t words;
};
extern CommandsLeft g_bcps_left;
class Lookers;

struct Programs {
    std::array<const Shader::Info*, Shader::MaxStageTypes> stages{}; // by Shader::SwStage
    u32 mrt_mask{};                                                  // colour targets the pixel shader writes
    u32 colour{};                                                    // colour targets attached to this draw
    bool depth{};                                                    // depth or stencil attached
};

struct DrawIndirectParams {
    u16 vertex_sgpr_offset;
    u32 instance_sgpr_offset;
    bool is_indirect;
};

class ProgramCache {
public:
    explicit ProgramCache(AmdGpu::Liverpool* liverpool);

    /// The programs of the draw the registers describe. False: a combination of stages nobody draws yet.
    bool Graphics(Programs& out, const DrawIndirectParams& params = {});
    const Shader::Info* Compute();

    static std::string GetShaderName(Shader::HwStage stage, u64 hash, std::optional<size_t> perm = {});

private:
    const Shader::Info* Get(Shader::HwStage hw_stage, Shader::SwStage sw_stage, const Shader::ShaderParams& params);
    void LookAt(Shader::Info& info, Shader::RuntimeInfo& runtime_info, std::span<const u32> code);
    void Keep(const Shader::Info& info, std::span<const u32> code);
    void LookAhead();
    void LookAhead(std::span<const u32> commands, AmdGpu::Regs& regs, AmdGpu::ComputeProgram& cs, u32 depth);
    void NewProgram(const auto& pgm, Shader::HwStage hw_stage, Shader::SwStage sw_stage, const AmdGpu::Regs& regs, const AmdGpu::ComputeProgram& cs);
    Shader::RuntimeInfo BuildRuntimeInfo(Shader::HwStage stage, Shader::SwStage l_stage, const AmdGpu::Regs& regs, const AmdGpu::ComputeProgram& cs_pgm);

    AmdGpu::Liverpool* liverpool;
    Shader::Profile profile{};
    Shader::Pools pools;
    BcpsFrontCache known;
    DrawIndirectParams draw_indirect_params{};
    tsl::robin_map<u64, std::unique_ptr<Shader::Info>> programs;
    Lookers* lookers{};
    std::unordered_set<u64> seen;           // addresses the running look ahead has met
    std::span<const u32> looked;            // the commands looked through last
    const Shader::Info* hull{}; // of the draw looked at: the local stage reads its tessellation constants
};

} // namespace Native
