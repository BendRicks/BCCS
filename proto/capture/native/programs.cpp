// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <ranges>
#include <thread>
#include <unordered_map>
#include <utility>
#include <fmt/format.h>

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/thread.h"
#include "core/emulator_settings.h"
#include "core/kernel/kernel.h"
#include "video_core/amdgpu/bcps_packets.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/amdgpu/pixel_format.h"
#include "video_core/renderer_native/programs.h"

extern thread_local bool bcps_assert_throws;
namespace Shader {
extern thread_local bool bcps_info_only; // stop once the resources are known: nothing here needs the translated program
} // namespace Shader

namespace Native {

void BcpsCodeReady(const u32* code); // bcps_hook.cpp
bool BcpsCodePending(const u32* code, u32 bytes);
using Shader::HwStage;
using Shader::Output;
using Shader::SwStage;

static bool IsDualSourceBlendFactor(AmdGpu::BlendControl::BlendFactor factor) {
    using BlendFactor = AmdGpu::BlendControl::BlendFactor;
    switch (factor) {
    case BlendFactor::Src1Color:
    case BlendFactor::Src1Alpha:
    case BlendFactor::InvSrc1Color:
    case BlendFactor::InvSrc1Alpha:
        return true;
    default:
        return false;
    }
}

static bool IsDualSource(const AmdGpu::BlendControl& b) {
    return b.enable && (IsDualSourceBlendFactor(b.color_dst_factor) || IsDualSourceBlendFactor(b.color_src_factor) ||
                        (b.separate_alpha_blend &&
                         (IsDualSourceBlendFactor(b.alpha_dst_factor) || IsDualSourceBlendFactor(b.alpha_src_factor))));
}

// A pixel shader numbers its colours without gaps: the k-th one goes to the k-th target that CB_SHADER_MASK names (mask
// fff0f: the colours 0, 1, 2, 3 go to the targets 0, 2, 3, 4). SPI_SHADER_COL_FORMAT counts like the shader.
static u32 TargetOfExport(const AmdGpu::Regs& regs, u32 index) {
    u32 left = index;
    for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        if (regs.color_shader_mask.GetMask(cb) && left-- == 0) {
            return cb;
        }
    }
    return index;
}

static u32 MapOutputs(std::span<Shader::OutputMap, 3> outputs, const AmdGpu::VsOutputControl& ctl) {
    u32 num_outputs = 0;

    if (ctl.vs_out_misc_enable) {
        auto& misc_vec = outputs[num_outputs++];
        misc_vec[0] = ctl.use_vtx_point_size ? Output::PointSize : Output::None;
        misc_vec[1] = ctl.use_vtx_edge_flag
                          ? Output::EdgeFlag
                          : (ctl.use_vtx_gs_cut_flag ? Output::GsCutFlag : Output::None);
        misc_vec[2] =
            ctl.use_vtx_kill_flag
                ? Output::KillFlag
                : (ctl.use_vtx_render_target_idx ? Output::RenderTargetIndex : Output::None);
        misc_vec[3] = ctl.use_vtx_viewport_idx ? Output::ViewportIndex : Output::None;
    }

    if (ctl.vs_out_ccdist0_enable) {
        auto& ccdist0 = outputs[num_outputs++];
        ccdist0[0] = ctl.IsClipDistEnabled(0)
                         ? Output::ClipDist0
                         : (ctl.IsCullDistEnabled(0) ? Output::CullDist0 : Output::None);
        ccdist0[1] = ctl.IsClipDistEnabled(1)
                         ? Output::ClipDist1
                         : (ctl.IsCullDistEnabled(1) ? Output::CullDist1 : Output::None);
        ccdist0[2] = ctl.IsClipDistEnabled(2)
                         ? Output::ClipDist2
                         : (ctl.IsCullDistEnabled(2) ? Output::CullDist2 : Output::None);
        ccdist0[3] = ctl.IsClipDistEnabled(3)
                         ? Output::ClipDist3
                         : (ctl.IsCullDistEnabled(3) ? Output::CullDist3 : Output::None);
    }

    if (ctl.vs_out_ccdist1_enable) {
        auto& ccdist1 = outputs[num_outputs++];
        ccdist1[0] = ctl.IsClipDistEnabled(4)
                         ? Output::ClipDist4
                         : (ctl.IsCullDistEnabled(4) ? Output::CullDist4 : Output::None);
        ccdist1[1] = ctl.IsClipDistEnabled(5)
                         ? Output::ClipDist5
                         : (ctl.IsCullDistEnabled(5) ? Output::CullDist5 : Output::None);
        ccdist1[2] = ctl.IsClipDistEnabled(6)
                         ? Output::ClipDist6
                         : (ctl.IsCullDistEnabled(6) ? Output::CullDist6 : Output::None);
        ccdist1[3] = ctl.IsClipDistEnabled(7)
                         ? Output::ClipDist7
                         : (ctl.IsCullDistEnabled(7) ? Output::CullDist7 : Output::None);
    }

    return num_outputs;
}

Shader::RuntimeInfo ProgramCache::BuildRuntimeInfo(HwStage stage, SwStage l_stage, const AmdGpu::Regs& regs, const AmdGpu::ComputeProgram& cs_pgm) {
    Shader::RuntimeInfo info{};
    const auto BuildCommon = [&](const auto& program) {
        info.props.fp_denorm_mode32 = program.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = program.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = program.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = program.settings.fp_round_mode64;
        info.props.num_allocated_vgprs = program.NumVgprs();
        info.props.num_user_data = program.settings.num_user_regs;
        info.props.num_input_vgprs = program.settings.vgpr_comp_cnt;
        info.props.dx10_clamp = program.settings.dx10_clamp;
    };
    info.Initialize(stage, l_stage);
    switch (stage) {
    case HwStage::Local: {
        BuildCommon(regs.ls_program);
        Shader::TessellationDataConstantBuffer tess_constants{};
        hull->ReadTessConstantBuffer(tess_constants);
        info.hw.ls.ls_stride = tess_constants.ls_stride;
        break;
    }
    case HwStage::Hull:
        BuildCommon(regs.hs_program);
        break;
    case HwStage::Export:
        BuildCommon(regs.es_program);
        info.hw.es.vertex_data_size = regs.vgt_esgs_ring_itemsize;
        break;
    case HwStage::Geometry: {
        BuildCommon(regs.gs_program);
        info.hw.gs.num_outputs = MapOutputs(info.hw.gs.outputs, regs.vs_output_control);
        info.hw.gs.output_vertices = regs.vgt_gs_max_vert_out;
        info.hw.gs.num_invocations =
            regs.vgt_gs_instance_cnt.IsEnabled() ? regs.vgt_gs_instance_cnt.count : 1;
        if (regs.stage_enable.raw == AmdGpu::ShaderStageEnable::LsHsEsGs) {
            info.hw.gs.in_primitive = [&]() {
                switch (regs.tess_config.topology) {
                case AmdGpu::TessellationTopology::Point:
                    return AmdGpu::PrimitiveType::PointList;
                case AmdGpu::TessellationTopology::Line:
                    return AmdGpu::PrimitiveType::LineList;
                case AmdGpu::TessellationTopology::TriangleCw:
                case AmdGpu::TessellationTopology::TriangleCcw:
                    return AmdGpu::PrimitiveType::TriangleList;
                default:
                    UNREACHABLE();
                }
            }();
        } else {
            info.hw.gs.in_primitive = regs.primitive_type;
        }
        for (u32 stream_id = 0; stream_id < Shader::GsMaxOutputStreams; ++stream_id) {
            info.hw.gs.out_primitive[stream_id] =
                regs.vgt_gs_out_prim_type.GetPrimitiveType(stream_id);
        }
        info.hw.gs.in_vertex_data_size = regs.vgt_esgs_ring_itemsize;
        info.hw.gs.out_vertex_data_size = regs.vgt_gs_vert_itemsize[0];
        info.hw.gs.mode = regs.vgt_gs_mode.mode;
        BcpsCodeReady(regs.vs_program.Address<const u32*>());
        const auto params_vc = AmdGpu::GetParams(regs.vs_program);
        info.hw.gs.vs_copy = params_vc.code;
        info.hw.gs.vs_copy_hash = params_vc.hash;
        break;
    }
    case HwStage::Vertex: {
        BuildCommon(regs.vs_program);
        info.hw.vs.user_clip_plane_mask = regs.clipper_control.user_clip_plane_enable;
        info.hw.vs.num_outputs = MapOutputs(info.hw.vs.outputs, regs.vs_output_control);
        info.hw.vs.clip_disable = regs.IsClipDisabled();
        break;
    }
    case HwStage::Fragment: {
        BuildCommon(regs.ps_program);
        info.hw.fs.en_flags = regs.ps_input_ena;
        info.hw.fs.addr_flags = regs.ps_input_addr;
        info.hw.fs.num_inputs = regs.num_interp;
        info.hw.fs.front_face_all_bits = regs.barycentric_control.front_face_all_bits;
        info.hw.fs.depth_before_shader = regs.depth_shader_control.depth_before_shader;
        info.hw.fs.num_samples =
            regs.ps_input_addr.sample_coverage_ena && regs.ps_input_ena.sample_coverage_ena
                ? regs.aa_config.NumSamples()
                : 1;
        info.hw.fs.z_export_format = regs.z_export_format;
        u8 stencil_ref_export_enable = regs.depth_shader_control.stencil_op_val_export_enable |
                                       regs.depth_shader_control.stencil_test_val_export_enable;
        info.hw.fs.mrtz_mask = regs.depth_shader_control.z_export_enable |
                               (stencil_ref_export_enable << 1) |
                               (regs.depth_shader_control.mask_export_enable << 2) |
                               (regs.depth_shader_control.coverage_to_mask_enable << 3);
        const u32 sample_bits = (1u << (1u << regs.aa_config.msaa_num_samples)) - 1u;
        std::array<u16, 4> aa_mask;
        for (u32 pixel = 0; pixel < 4; ++pixel) {
            aa_mask[pixel] = regs.aa_mask.pixel[pixel] & sample_bits;
        }
        info.hw.fs.aa_mask_per_pixel =
            !std::ranges::all_of(aa_mask, [&](u16 mask) { return mask == aa_mask[0]; });
        if (info.hw.fs.aa_mask_per_pixel) {
            info.hw.fs.aa_mask = aa_mask;
        }
        const auto mrt0_export_format = regs.color_export_format.GetFormat(0);
        const bool mrt0_alpha = mrt0_export_format >= AmdGpu::ShaderExportFormat::AR_32 &&
                                mrt0_export_format <= AmdGpu::ShaderExportFormat::ABGR_32;
        info.hw.fs.alpha_to_mask_enable =
            regs.alpha_to_mask.enable && !regs.depth_shader_control.alpha_to_mask_disable &&
            mrt0_alpha &&
            (regs.color_shader_mask.GetMask(0) & AmdGpu::ColorBufferMask::ComponentA) != 0;
        info.hw.fs.coverage_to_mask_enable = regs.depth_shader_control.coverage_to_mask_enable;
        if (info.hw.fs.alpha_to_mask_enable || info.hw.fs.coverage_to_mask_enable ||
            regs.depth_shader_control.mask_export_enable) {
            info.hw.fs.msaa_num_samples = regs.aa_config.msaa_num_samples;
        }
        if (regs.depth_shader_control.mask_export_enable) {
            info.hw.fs.mask_export_num_samples = regs.depth_eqaa.mask_export_num_samples;
        }
        if (info.hw.fs.alpha_to_mask_enable || info.hw.fs.coverage_to_mask_enable) {
            info.hw.fs.alpha_to_mask_num_samples =
                std::min<u32>(regs.depth_eqaa.alpha_to_mask_num_samples, 4);
            info.hw.fs.alpha_to_mask_eqaa_disable = regs.depth_eqaa.alpha_to_mask_eqaa_disable;
            u32 offsets = 0;
            for (u32 pixel = 0; pixel < 4; ++pixel) {
                offsets |= regs.alpha_to_mask.Offset(pixel) << (3 * pixel);
            }
            info.hw.fs.alpha_to_mask_offsets = offsets;
            info.hw.fs.mrt0_export_format = mrt0_export_format;
        }
        info.hw.fs.dual_source_blending = IsDualSource(regs.blend_control[0]);
        const auto& ps_inputs = regs.ps_inputs;
        for (u32 i = 0; i < regs.num_interp; i++) {
            info.hw.fs.inputs[i] = {
                .param_index = u16(ps_inputs[i].input_offset),
                .is_default = u16(ps_inputs[i].use_default),
                .is_flat = u16(ps_inputs[i].flat_shade),
                .default_value = u16(ps_inputs[i].default_value),
            };
        }
        const bool dual = info.hw.fs.dual_source_blending;
        for (u32 i = 0; i < Shader::MaxColorBuffers; i++) {
            const u32 target = dual ? i : TargetOfExport(regs, i);
            const auto& col_buf = regs.color_buffers[target];
            const auto num_format = col_buf.GetNumberFmt();
            info.hw.fs.color_buffers[i] = Shader::PsColorBuffer{
                .swizzle = col_buf.Swizzle().raw,
                .num_class = u16(AmdGpu::GetNumberClass(num_format)),
                .num_conversion = u16(col_buf.GetNumberConversion()),
                .export_format = u16(regs.color_export_format.GetFormat(i)),
                .blend_self_scale =
                    !col_buf.info.blend_bypass && regs.blend_control[target].NeedsSelfScale(),
            };
        }
        break;
    }
    case HwStage::Compute: {
        info.props.num_user_data = cs_pgm.settings.num_user_regs;
        info.props.num_allocated_vgprs = cs_pgm.settings.num_vgprs * 4;
        info.props.fp_denorm_mode32 = cs_pgm.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = cs_pgm.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = cs_pgm.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = cs_pgm.settings.fp_round_mode64;
        info.props.dx10_clamp = cs_pgm.settings.dx10_clamp;
        info.hw.cs.workgroup_size = {cs_pgm.num_thread_x.full, cs_pgm.num_thread_y.full,
                                     cs_pgm.num_thread_z.full};
        info.hw.cs.tgid_enable = {cs_pgm.IsTgidEnabled(0), cs_pgm.IsTgidEnabled(1),
                                  cs_pgm.IsTgidEnabled(2)};
        info.hw.cs.tg_size_en = cs_pgm.settings.tg_size_enable;
        info.hw.cs.shared_memory_size = cs_pgm.SharedMemSize();
        break;
    }
    default:
        break;
    }
    switch (l_stage) {
    case SwStage::Vertex:
        info.sw.vs.step_rate_0 = regs.vgt_instance_step_rate_0;
        info.sw.vs.step_rate_1 = regs.vgt_instance_step_rate_1;
        info.sw.vs.vertex_sgpr_offset = draw_indirect_params.vertex_sgpr_offset;
        info.sw.vs.instance_sgpr_offset = draw_indirect_params.instance_sgpr_offset;
        info.sw.vs.is_indirect = draw_indirect_params.is_indirect;
        info.sw.vs.tess_emulated_primitive =
            regs.primitive_type == AmdGpu::PrimitiveType::RectList ||
            regs.primitive_type == AmdGpu::PrimitiveType::QuadList;
        break;
    case SwStage::TessellationControl: {
        info.sw.tcs.num_input_control_points = regs.ls_hs_config.hs_input_control_points;
        info.sw.tcs.num_threads = regs.ls_hs_config.hs_output_control_points;
        info.sw.tcs.tess_type = regs.tess_config.type;
        info.sw.tcs.offchip_lds_enable = regs.hs_program.settings.oc_lds_en;
        break;
    }
    case SwStage::TessellationEval: {
        info.sw.tes.tess_type = regs.tess_config.type;
        info.sw.tes.tess_topology = regs.tess_config.topology;
        info.sw.tes.tess_partitioning = regs.tess_config.partitioning;
        break;
    }
    default:
        break;
    }
    return info;
}

// What the recompiler may count on: gfx1013 through the layer's own compiler. It decides which resources a program is seen to use.
ProgramCache::ProgramCache(AmdGpu::Liverpool* liverpool_) : liverpool{liverpool_} {
    profile = Shader::Profile{
        .max_viewport_width = 16384,
        .max_viewport_height = 16384,
        .max_shared_memory_size = 65536,
        .supported_spirv = 0x00010600,
        .subgroup_size = 64,
        .support_int8 = true,
        .support_int16 = true,
        .support_int64 = true,
        .support_float16 = true,
        .support_float64 = true,
        .supports_denorm_behavior_independence = true,
        .supports_rounding_mode_independence = true,
        .support_fp16_denorm_preserve = true,
        .support_fp16_denorm_flush = true,
        .support_fp16_round_to_zero = true,
        .support_fp32_denorm_preserve = true,
        .support_fp32_denorm_flush = true,
        .support_fp32_round_to_zero = true,
        .support_fp64_denorm_preserve = true,
        .support_fp64_denorm_flush = true,
        .support_fp64_round_to_zero = true,
        .support_fp16_signed_zero_inf_nan_preserve = true,
        .support_fp32_signed_zero_inf_nan_preserve = true,
        .support_fp64_signed_zero_inf_nan_preserve = true,
        .supports_image_load_store_lod = true,
        .supports_native_cube_calc = true,
        .supports_trinary_minmax = true,
        .supports_buffer_fp32_atomic_min_max = true,
        .supports_image_fp32_atomic_min_max = true,
        .supports_shared_fp32_atomic_min_max = true,
        .supports_buffer_int64_atomics = true,
        .supports_shared_int64_atomics = true,
        .supports_workgroup_explicit_memory_layout = true,
        .supports_amd_shader_explicit_vertex_parameter = true,
        .supports_fragment_shader_barycentric = false,
        .supports_shader_subgroup_clock = true,
        .supports_shader_stencil_export = true,
        .fast_shader_math = EmulatorSettings.IsFastShaderMath(),
        .support_bda = true,
    };
}

bool ProgramCache::Graphics(Programs& out, const DrawIndirectParams& params) {
    struct Stage {
        HwStage hw;
        SwStage sw;
    };
    static constexpr std::array Plain{Stage{HwStage::Vertex, SwStage::Vertex}};
    static constexpr std::array Geometry{Stage{HwStage::Export, SwStage::Vertex}, Stage{HwStage::Geometry, SwStage::Geometry}};
    static constexpr std::array Tess{Stage{HwStage::Hull, SwStage::TessellationControl},
                                     Stage{HwStage::Vertex, SwStage::TessellationEval}, Stage{HwStage::Local, SwStage::Vertex}};
    static constexpr std::array TessGeometry{Stage{HwStage::Hull, SwStage::TessellationControl},
                                             Stage{HwStage::Export, SwStage::TessellationEval},
                                             Stage{HwStage::Local, SwStage::Vertex}, Stage{HwStage::Geometry, SwStage::Geometry}};
    const auto& regs = liverpool->regs;
    draw_indirect_params = params;
    hull = nullptr;
    out.stages.fill(nullptr);
    const auto bind = [&](const Stage& stage) {
        if (!regs.stage_enable.IsStageEnabled(static_cast<u32>(stage.hw))) {
            return false;
        }
        const auto* pgm = regs.ProgramForStage(static_cast<u32>(stage.hw));
        if (!pgm || !pgm->Address<u32*>()) {
            return false;
        }
        BcpsCodeReady(pgm->Address<const u32*>());
        const auto* info = Get(stage.hw, stage.sw, AmdGpu::GetParams(*pgm));
        out.stages[static_cast<u32>(stage.sw)] = info;
        if (stage.hw == HwStage::Hull) {
            hull = info;
        }
        return true;
    };
    // The pixel shader may be missing: a draw into the depth buffer alone.
    out.mrt_mask = 0;
    if (bind(Stage{HwStage::Fragment, SwStage::Fragment})) {
        const u32 written = out.stages[u32(SwStage::Fragment)]->mrt_mask;
        if (IsDualSource(regs.blend_control[0])) {
            out.mrt_mask = written; // the second colour belongs to the first target
        } else {
            for (u32 i = 0; i < Shader::MaxColorBuffers; ++i) {
                if (written >> i & 1) {
                    out.mrt_mask |= 1u << TargetOfExport(regs, i);
                }
            }
        }
    }

    const auto geometry_ok = [&] {
        static u32 told = 0;
        if ((regs.vgt_gs_mode.onchip || regs.vgt_strmout_config.raw) && told++ < 16) {
            LOG_WARNING(Render, "A draw with an on-chip geometry shader or stream output is left out");
        }
        return !regs.vgt_gs_mode.onchip && !regs.vgt_strmout_config.raw;
    };
    switch (regs.stage_enable.raw) {
    case AmdGpu::ShaderStageEnable::VgtStages::Vs:
        std::ranges::for_each(Plain, bind);
        return true;
    case AmdGpu::ShaderStageEnable::VgtStages::EsGs:
        return geometry_ok() && std::ranges::all_of(Geometry, bind);
    case AmdGpu::ShaderStageEnable::VgtStages::LsHs:
        return std::ranges::all_of(Tess, bind);
    case AmdGpu::ShaderStageEnable::VgtStages::LsHsEsGs:
        return geometry_ok() && std::ranges::all_of(TessGeometry, bind);
    default:
        static u32 told = 0;
        if (told++ < 16) {
            LOG_WARNING(Render, "A draw with shader stages {:#x} is left out", u32(regs.stage_enable.raw));
        }
        return false;
    }
}

const Shader::Info* ProgramCache::Compute() {
    const auto& cs = liverpool->GetCsRegs();
    BcpsCodeReady(cs.Address<const u32*>());
    return Get(HwStage::Compute, SwStage::Compute, AmdGpu::GetParams(cs));
}

// Goes through a program for what it uses. False: the recompiler cannot follow it, WHY says where.
static bool Translate(Shader::Info& info, Shader::RuntimeInfo& runtime_info, std::span<const u32> code, Shader::Pools& pools,
                      const Shader::Profile& profile, std::string& why, bool whole = false) {
    const bool caught = std::exchange(bcps_assert_throws, true);
    try {
        Shader::bcps_info_only = !whole;
        (void)Shader::TranslateProgram(code, pools, info, runtime_info, profile);
    } catch (const std::exception& e) {
        why = e.what();
        if (why.empty()) {
            why = "?";
        }
    }
    Shader::bcps_info_only = false;
    bcps_assert_throws = caught;
    return why.empty();
}

// New programs, looked at on several cores. A cut to another scene brings dozens of them at once, 5 ms each, and the picture
// stood still until the command thread had been through all of them (The Order 1886: 0.28 s).
class Lookers {
public:
    struct Job {
        Job(HwStage hw_, SwStage sw_, const Shader::RuntimeInfo& runtime_, const AmdGpu::UserData& user_data_, const Shader::ShaderParams& p)
            : hw{hw_}, sw{sw_}, runtime{runtime_}, user_data{user_data_}, params{.user_data = user_data, .code = p.code, .hash = p.hash} {}
        HwStage hw;
        SwStage sw;
        Shader::RuntimeInfo runtime;
        AmdGpu::UserData user_data;
        Shader::ShaderParams params;
        std::unique_ptr<Shader::Info> info;
        std::atomic<u32> state{}; // 0 nobody has it yet, 1 in work, 2 done, 3 given up
    };

    explicit Lookers(const Shader::Profile& profile_) : profile{profile_} {
        for (int i = 0; i < 9; ++i) {
            std::thread([this] {
                Common::SetCurrentThreadName("BCPS:Look");
                Shader::Pools pools;
                std::unique_lock lock{mutex};
                while (true) {
                    ready.wait(lock, [this] { return !queue.empty(); });
                    const auto work = std::move(queue.front());
                    queue.pop_front();
                    lock.unlock();
                    work(pools);
                    lock.lock();
                }
            }).detach();
        }
    }

    void Do(std::function<void(Shader::Pools&)> work) {
        {
            std::scoped_lock lock{mutex};
            queue.push_back(std::move(work));
        }
        ready.notify_one();
    }

    size_t Waiting() const {
        return jobs.size();
    }

    bool Has(u64 hash) const {
        return jobs.contains(hash);
    }

    void Add(std::shared_ptr<Job> job) {
        jobs[job->params.hash] = job;
        Do([this, job](Shader::Pools& pools) { Run(*job, pools); });
    }

    /// What was found out about the program, or nothing: it has to be looked at here and now.
    std::unique_ptr<Shader::Info> Take(u64 hash, HwStage hw, Shader::Pools& pools) {
        const auto it = jobs.find(hash);
        if (it == jobs.end()) {
            return {};
        }
        const auto job = it->second;
        jobs.erase(it);
        if (job->hw != hw) {
            return {};
        }
        Run(*job, pools); // nobody has come to it yet
        for (u32 now; (now = job->state.load(std::memory_order_acquire)) < 2;) {
            job->state.wait(now);
        }
        return job->state == 2 ? std::move(job->info) : nullptr;
    }

private:
    void Run(Job& job, Shader::Pools& pools) {
        u32 nobody = 0;
        if (!job.state.compare_exchange_strong(nobody, 1)) {
            return;
        }
        std::string why;
        job.info = std::make_unique<Shader::Info>(job.hw, job.sw, job.params);
        Shader::bcps_ahead = true;
        Shader::bcps_ahead_bad = false;
        const bool good = Translate(*job.info, job.runtime, job.params.code, pools, profile, why) && !Shader::bcps_ahead_bad;
        Shader::bcps_ahead = false;
        job.state.store(good ? 2 : 3, std::memory_order_release);
        job.state.notify_all();
    }

    const Shader::Profile& profile;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::function<void(Shader::Pools&)>> queue;
    std::unordered_map<u64, std::shared_ptr<Job>> jobs; // the command thread's own
};

CommandsLeft g_bcps_left{};

const Shader::Info* ProgramCache::Get(HwStage hw_stage, SwStage sw_stage, const Shader::ShaderParams& params) {
    const auto now = [&](Shader::Info& info) {
        info.pgm_base = params.Base();
        info.user_data = params.user_data;
        info.RefreshFlatBuf();
        return &info;
    };
    if (const auto it = programs.find(params.hash); it != programs.end()) {
        return now(*it.value());
    }
    auto info = std::make_unique<Shader::Info>(hw_stage, sw_stage, params);
    if (!known.Load(*info, params.code)) {
        static double ms = 0;
        static unsigned n = 0, before = 0;
        const auto t0 = std::chrono::steady_clock::now();
        LookAhead();
        if (auto ready = lookers ? lookers->Take(params.hash, hw_stage, pools) : nullptr) {
            info = std::move(ready);
            now(*info);
            Keep(*info, params.code);
            ++before;
        } else {
            auto runtime_info = BuildRuntimeInfo(hw_stage, sw_stage, liverpool->regs, liverpool->GetCsRegs());
            LookAt(*info, runtime_info, params.code);
        }
        static const bool check = std::getenv("BCPS_FRONT_CHECK") != nullptr;
        if (check) { // what it is drawn with, against the whole way gone now
            Shader::Info whole{hw_stage, sw_stage, params};
            auto runtime_info = BuildRuntimeInfo(hw_stage, sw_stage, liverpool->regs, liverpool->GetCsRegs());
            if (std::string why; Translate(whole, runtime_info, params.code, pools, profile, why, true)) {
                now(whole), now(*info);
                BcpsFrontCache::Same(*info, whole);
            }
        }
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (++n % 32 == 0) {
            std::fprintf(stderr, "BCPS-FRONT %u new programs, %u of them looked at ahead; the command thread was held for %.1f ms\n", n, before, ms);
        }
    }
    return programs.emplace(params.hash, std::move(info)).first->second.get();
}

// The file is written by the others: the disk can take its time.
void ProgramCache::Keep(const Shader::Info& info, std::span<const u32> code) {
    if (auto save = known.Save(info, code); save && lookers) {
        lookers->Do([save = std::move(save)](Shader::Pools&) { save(); });
    } else if (save) {
        save();
    }
}

static bool Mapped(const void* at, u64 bytes) {
    return Core::Memory::Instance()->IsValidMapping(reinterpret_cast<VAddr>(at), bytes);
}

// A program nobody knows has come up: the commands behind it are gone through for others, which the other cores then look at
// while the command thread does the first. BCPS_LOOK_AHEAD=0: never.
void ProgramCache::LookAhead() {
    static const bool on = [] { const char* e = std::getenv("BCPS_LOOK_AHEAD"); return !e || *e != '0'; }();
    const std::span left{g_bcps_left.at, g_bcps_left.words};
    if (!on || left.empty() || (left.data() >= looked.data() && left.data() + left.size() <= looked.data() + looked.size())) {
        return;
    }
    if (!lookers) {
        Shader::bcps_mapped = [](const void* at, size_t bytes) { return Mapped(at, bytes); };
        lookers = new Lookers(profile);
    }
    looked = left;
    seen.clear();
    auto regs = std::make_unique<AmdGpu::Regs>(liverpool->regs);
    auto cs = liverpool->GetCsRegs();
    const auto t0 = std::chrono::steady_clock::now();
    const auto params = draw_indirect_params;
    LookAhead(left, *regs, cs, 0);
    draw_indirect_params = params;
    static u32 told = 0;
    if (told++ < 40) {
        std::fprintf(stderr, "BCPS-LOOK %zu words, %zu programs, %zu to look at, %.2f ms\n", left.size(), seen.size(), lookers->Waiting(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
}

void ProgramCache::NewProgram(const auto& pgm, HwStage hw_stage, SwStage sw_stage, const AmdGpu::Regs& regs, const AmdGpu::ComputeProgram& cs) {
    const u32* const code = pgm.template Address<const u32*>();
    if (!code || !seen.insert(reinterpret_cast<u64>(code)).second) {
        return;
    }
    // Where its length and hash are: most programs say it, for the others it is looked for. Nobody may still be writing it.
    constexpr u32 InfoBytes = sizeof(AmdGpu::BinaryInfo);
    if (!Mapped(code, 256) || BcpsCodePending(code, 256)) {
        return;
    }
    const AmdGpu::BinaryInfo* info = nullptr;
    const auto try_at = [&](u32 word) {
        const auto* const it = reinterpret_cast<const AmdGpu::BinaryInfo*>(code + word);
        info = it->Valid() ? it : nullptr;
        return info != nullptr;
    };
    if (const u32 at = (code[1] + 1) * 2; code[0] == 0xBEEB03FF && code[1] < 0x40000 && Mapped(code, at * 4 + InfoBytes)) {
        try_at(at);
    }
    for (u32 word = 0; !info && word < 0x4000; ++word) {
        if (word % 256 == 0 && !Mapped(code + word, 1024 + InfoBytes)) {
            return;
        }
        try_at(word);
    }
    if (!info) {
        return;
    }
    if (const u32 bytes = u32(reinterpret_cast<const u8*>(info + 1) - reinterpret_cast<const u8*>(code));
        info->length > (1u << 20) || !Mapped(code, info->length) || BcpsCodePending(code, std::max(bytes, info->length))) {
        return;
    }
    if (programs.find(info->shader_hash) != programs.end() || lookers->Has(info->shader_hash)) {
        return;
    }
    const Shader::ShaderParams params{.user_data = pgm.user_data, .code = std::span{code, info->length / sizeof(u32)}, .hash = info->shader_hash};
    if (known.Has(params, hw_stage, sw_stage)) {
        return;
    }
    lookers->Add(std::make_shared<Lookers::Job>(hw_stage, sw_stage, BuildRuntimeInfo(hw_stage, sw_stage, regs, cs), pgm.user_data, params));
}

// The registers are followed as the command thread will write them, on a copy.
void ProgramCache::LookAhead(std::span<const u32> commands, AmdGpu::Regs& regs, AmdGpu::ComputeProgram& cs, u32 depth) {
    using AmdGpu::PM4ItOpcode;
    using AmdGpu::Regs;
    constexpr u32 CsFirst = 0x200, CsWords = sizeof(AmdGpu::ComputeProgram) / 4;
    while (!commands.empty()) {
        const u32* const w = commands.data();
        const u32 words = BcpsPackets::Words(w[0], commands.size());
        if (words > commands.size()) {
            return;
        }
        commands = commands.subspan(words);
        if (w[0] >> 30 != 3) {
            continue;
        }
        const auto set = [&](u32 base) {
            const u32 first = base + (w[1] & 0xffff);
            for (u32 i = 0; i + 2 < words && first + i < Regs::NumRegs; ++i) {
                regs.reg_array[first + i] = w[2 + i];
            }
        };
        switch (static_cast<PM4ItOpcode>(w[0] >> 8 & 0xff)) {
        case PM4ItOpcode::SetContextReg:
            set(Regs::ContextRegWordOffset);
            break;
        case PM4ItOpcode::SetUconfigReg:
            set(Regs::UconfigRegWordOffset);
            break;
        case PM4ItOpcode::SetConfigReg:
            set(Regs::ConfigRegWordOffset);
            break;
        case PM4ItOpcode::SetShReg:
            if (const u32 first = w[1] & 0xffff; first >= CsFirst) {
                for (u32 i = 0; i + 2 < words && first - CsFirst + i < CsWords; ++i) {
                    reinterpret_cast<u32*>(&cs)[first - CsFirst + i] = w[2 + i];
                }
            } else {
                set(Regs::ShRegWordOffset);
            }
            break;
        case PM4ItOpcode::DrawIndex2:
        case PM4ItOpcode::DrawIndexOffset2:
        case PM4ItOpcode::DrawIndexAuto:
        case PM4ItOpcode::DrawIndirect:
        case PM4ItOpcode::DrawIndexIndirect:
        case PM4ItOpcode::DrawIndirectMulti:
        case PM4ItOpcode::DrawIndexIndirectMulti:
        case PM4ItOpcode::DrawIndirectCountMulti:
        case PM4ItOpcode::DrawIndexIndirectCountMulti:
            if (const auto op = static_cast<PM4ItOpcode>(w[0] >> 8 & 0xff);
                op == PM4ItOpcode::DrawIndex2 || op == PM4ItOpcode::DrawIndexOffset2 || op == PM4ItOpcode::DrawIndexAuto) {
                draw_indirect_params = {};
            } else {
                draw_indirect_params = {u16(w[2]), w[3] & 0xffff, true};
            }
            if (regs.stage_enable.IsStageEnabled(u32(HwStage::Fragment))) {
                NewProgram(regs.ps_program, HwStage::Fragment, SwStage::Fragment, regs, cs);
            }
            if (regs.stage_enable.raw == AmdGpu::ShaderStageEnable::VgtStages::Vs) {
                NewProgram(regs.vs_program, HwStage::Vertex, SwStage::Vertex, regs, cs);
            }
            break;
        case PM4ItOpcode::DispatchDirect:
        case PM4ItOpcode::DispatchIndirect:
            NewProgram(cs, HwStage::Compute, SwStage::Compute, regs, cs);
            break;
        case PM4ItOpcode::IndirectBuffer: {
            const auto* const ib = reinterpret_cast<const AmdGpu::PM4CmdIndirectBuffer*>(w);
            const std::span inner{ib->Address<const u32>(), ib->ib_size};
            if (inner.empty() || !Mapped(inner.data(), inner.size_bytes())) {
                return;
            }
            if (ib->chain) {
                if (++depth > 64) {
                    return;
                }
                commands = inner;
            } else if (depth < 4) {
                LookAhead(inner, regs, cs, depth + 1);
            }
            break;
        }
        default:
            break;
        }
    }
}

// Finds out what a new program uses. A program the recompiler cannot follow stays without resources: the layer says so when
// it is drawn with, and the game goes on.
void ProgramCache::LookAt(Shader::Info& info, Shader::RuntimeInfo& runtime_info, std::span<const u32> code) {
    std::string why;
    const bool good = Translate(info, runtime_info, code, pools, profile, why);
    if (good) {
        Keep(info, code);
        return;
    }
    std::fprintf(stderr, "BCPS-BAD-SHADER %016llx stage=%u dwords=%zu: %s (buffers %zu images %zu samplers %zu)\n",
                 static_cast<unsigned long long>(info.pgm_hash), u32(info.sw_stage), code.size(), why.c_str(), info.buffers.size(),
                 info.images.size(), info.samplers.size());
    info.buffers.clear();
    info.images.clear();
    info.samplers.clear();
    info.fmasks.clear();
    if (const char* dir = std::getenv("BCPS_BAD_SHADER_DIR")) {
        const auto name = fmt::format("{}/{:016x}-{}.bin", dir, info.pgm_hash, u32(info.sw_stage));
        if (FILE* f = std::fopen(name.c_str(), "wb")) {
            std::fwrite(code.data(), 4, code.size(), f);
            std::fclose(f);
        }
    }
}

std::string ProgramCache::GetShaderName(HwStage stage, u64 hash, std::optional<size_t> perm) {
    if (perm) {
        return fmt::format("{}_{:#018x}_{}", stage, hash, *perm);
    }
    return fmt::format("{}_{:#018x}", stage, hash);
}

} // namespace Native
