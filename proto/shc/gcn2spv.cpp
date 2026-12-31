// SPDX-License-Identifier: GPL-2.0-or-later
// gcn2spv as a library (see gcn2spv.h). The body is ps4_shc's former Gcn2Spv; errors throw instead of exiting.

#include <algorithm>
#include "gcn2spv.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <pthread.h>
#include <mutex>
#include <thread>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <sys/mman.h>
#include <unistd.h>

#include <fmt/format.h>

#include "ps4proto_srt.h"
#include "srt_vm.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/specialization.h"
#include "video_core/amdgpu/pixel_format.h"
#include "video_core/amdgpu/regs_color.h"
#include "video_core/amdgpu/regs_primitive.h"
#include "video_core/amdgpu/tiling.h"
#include "video_core/texture_cache/tile.h"

namespace Ps4Proto {
namespace {

[[noreturn]] void Die(const std::string& msg) {
    throw Error(msg);
}

static uint64_t g_rb_prof_reads, g_rb_prof_bytes;
bool FastReadGuest(void*, uint64_t addr, uint32_t bytes, void* out) {
    g_rb_prof_reads++;
    g_rb_prof_bytes += bytes;
    if (Ps4Proto::g_read_guest) {
        return Ps4Proto::g_read_guest(Ps4Proto::g_read_guest_user, addr, bytes, out);
    }
    for (const GuestRange& r : Ps4Proto::g_guest_ranges) {
        if (addr >= r.base && addr + bytes <= r.base + r.size) {
            std::memcpy(out, reinterpret_cast<const void*>(addr), bytes);
            return true;
        }
    }
    return false;
}

} // namespace

// What RADV reports for the BC-250 (gfx1013) that matters to the recompiler.
Shader::Profile Gfx1013Profile() {
    return Shader::Profile{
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
        // The board's Vulkan device (RADV gfx1013, vk_instance.cpp CreateDevice/CollectDeviceParameters):
        // RADV has it, but then one descriptor would have to cover all levels of the game's picture, whose layout is not
        // the board's. Without it a level chosen at run time comes as a list of one-level pictures (mip_fallback_mode).
        .supports_image_load_store_lod = false,
        .supports_image_gather_lod = true, // ps4_aco takes SPV_AMD_texture_gather_bias_lod
        .supports_native_cube_calc = true,
        .supports_trinary_minmax = true,
        .supports_buffer_fp32_atomic_min_max = true,
        .supports_image_fp32_atomic_min_max = true,
        .supports_shared_fp32_atomic_min_max = true,
        .supports_buffer_int64_atomics = true,
        .supports_shared_int64_atomics = true,
        .supports_workgroup_explicit_memory_layout = true, // RADV/ACO: VK_KHR_workgroup_memory_explicit_layout
        .supports_amd_shader_explicit_vertex_parameter = true,
        .supports_shader_subgroup_clock = true,
        .needs_buffer_offsets = false, // native descriptors take any dword-aligned base
        .supports_shader_stencil_export = true,
        .support_bda = true,
    };
}

const char* BufferTypeName(Shader::BufferType t) {
    switch (t) {
    case Shader::BufferType::Guest: return "guest";
    case Shader::BufferType::Flatbuf: return "flatbuf";
    case Shader::BufferType::BdaPagetable: return "bda_pagetable";
    case Shader::BufferType::FaultBuffer: return "fault_buffer";
    case Shader::BufferType::GdsBuffer: return "gds";
    case Shader::BufferType::SharedMemory: return "shared_memory";
    case Shader::BufferType::ClipPlanes: return "clip_planes";
    case Shader::BufferType::OrderedCountUtility: return "ordered_count";
    }
    return "?";
}

// False for a T# that describes no picture at all (never filled in, or other data): the size formulas divide by
// the size of an element and index tables with the mode, so they must not see it.
static bool Measurable(const AmdGpu::Image& im) {
    const u32 fmt = static_cast<u32>(im.GetDataFmt());
    if (!fmt || fmt >= AmdGpu::NUM_ENTRIES) return false;
    const u32 bits = AmdGpu::NumBitsPerBlock(im.GetDataFmt()), samples = im.NumSamples();
    const bool whole = bits >= 8 && bits <= 128 && !(bits & (bits - 1));
    return (whole || (bits == 96 && !AmdGpu::IsMacroTiled(AmdGpu::GetArrayMode(im.GetTileMode())))) && samples && samples <= 8;
}

// How many slices the shader can reach. The console looks at DEPTH only for volumes, cubes and the place of the smaller levels in an
// array; a picture of one level ends with LAST_ARRAY, a plain one with its only slice. Games leave rubbish in DEPTH there (The Order
// 1886: a 256x1 table of "7779" slices, 712 MB, a shadow map of "2552"), and all of it was hashed, compared with everything the GPU
// had written and laid out anew at each change of scene, 40 to 60 ms each time.
static u32 LayersOf(const AmdGpu::Image& im) {
    const u32 all = im.NumLayers();
    if (im.NumLevels() != 1) return all;
    switch (im.GetType()) {
    case AmdGpu::ImageType::Color1D:
    case AmdGpu::ImageType::Color2D:
    case AmdGpu::ImageType::Color2DMsaa:
        return std::min<u32>(all, im.base_array + 1);
    case AmdGpu::ImageType::Color1DArray:
    case AmdGpu::ImageType::Color2DArray:
    case AmdGpu::ImageType::Color2DMsaaArray:
        return std::min<u32>(all, std::max<u32>(im.base_array, im.last_array) + 1);
    default:
        return all;
    }
}

// Guest memory layout of a T# and the parameters of shadPS4's detiler (tiling.comp), computed the way
// shadPS4's ImageInfo and TileManager do it. The runtime detiles with these on the CPU (run/gcn_tiling.h).
std::string TilingDesc(const AmdGpu::Image& im) {
    if (!Measurable(im)) return "unsupported empty";
    const auto tile_mode = im.GetTileMode();
    const auto array_mode = AmdGpu::GetArrayMode(tile_mode);
    const auto dfmt = im.GetDataFmt();
    const bool is_block = AmdGpu::IsBlockCoded(dfmt);
    const u32 num_bits = AmdGpu::NumBitsPerBlock(dfmt);
    const u32 samples = im.NumSamples();
    const bool volume = im.GetBaseType() == AmdGpu::ImageType::Color3D;
    const u32 pitch = im.Pitch(), height = im.height + 1, depth = volume ? im.depth + 1 : 1;
    u32 size = 0, micro_mips = 0;
    std::array<VideoCore::MipInfo, VideoCore::MAX_MIPS> mips{};
    if (array_mode == AmdGpu::ArrayMode::ArrayLinearGeneral) {
        return "unsupported linear-general";
    }
    VideoCore::ComputeImageSize(pitch, height, depth, im.NumLevels(), LayersOf(im), num_bits, samples, is_block,
                                im.pow2pad, false, tile_mode, array_mode, &size, &micro_mips, mips.data());
    const auto micro = AmdGpu::GetMicroTileMode(tile_mode);
    const bool macro = AmdGpu::IsMacroTiled(array_mode);
    u32 pipe = 0, bw = 1, bh = 1, banks = 1, split = 1, aspect = 1;
    if (macro) {
        const auto mtm = AmdGpu::CalculateMacrotileMode(tile_mode, num_bits, samples);
        pipe = u32(AmdGpu::GetPipeConfig(tile_mode));
        bw = AmdGpu::GetBankWidth(mtm);
        bh = AmdGpu::GetBankHeight(mtm);
        banks = AmdGpu::GetNumBanks(mtm);
        split = AmdGpu::CalculateTileSplit(tile_mode, array_mode, micro, num_bits);
        aspect = AmdGpu::GetMacrotileAspect(mtm);
    }
    const u32 swizzle = im.alt_tile_mode ? im.GetBankSwizzle() : 0;
    std::string out = fmt::format("tile {} array {} bits {} samples {} block {} micro {} thick {} macro {} pipe {} "
                                  "bw {} bh {} banks {} split {} aspect {} swizzle {} micro_mips {:#x} size {} "
                                  "width {} height {} depth {} layers {} levels {}",
                                  u32(tile_mode), u32(array_mode), num_bits, samples, is_block ? 1 : 0, u32(micro),
                                  AmdGpu::GetMicroTileThickness(array_mode), macro ? 1 : 0, pipe, bw, bh, banks,
                                  split, aspect, swizzle, micro_mips, size, im.width + 1, height, depth,
                                  LayersOf(im), im.NumLevels());
    for (u32 m = 0; m < im.NumLevels(); m++) {
        out += fmt::format(" mip {} {} {} {}", mips[m].size, mips[m].pitch, mips[m].height, mips[m].offset);
    }
    return out;
}

static bool TilingStruct(const AmdGpu::Image& im, GcnTiling* out) {
    std::memset(out, 0, sizeof(*out));
    if (!Measurable(im)) return false;
    const auto tile_mode = im.GetTileMode();
    const auto array_mode = AmdGpu::GetArrayMode(tile_mode);
    const auto dfmt = im.GetDataFmt();
    const bool is_block = AmdGpu::IsBlockCoded(dfmt);
    const u32 num_bits = AmdGpu::NumBitsPerBlock(dfmt);
    const u32 samples = im.NumSamples();
    const bool volume = im.GetBaseType() == AmdGpu::ImageType::Color3D;
    const u32 pitch = im.Pitch(), height = im.height + 1, depth = volume ? im.depth + 1 : 1;
    if (array_mode == AmdGpu::ArrayMode::ArrayLinearGeneral) return false;
    const u32 levels = im.NumLevels();
    if (!levels || levels > 16) return false;
    u32 size = 0, micro_mips = 0;
    std::array<VideoCore::MipInfo, VideoCore::MAX_MIPS> mips{};
    VideoCore::ComputeImageSize(pitch, height, depth, levels, LayersOf(im), num_bits, samples, is_block,
                                im.pow2pad, false, tile_mode, array_mode, &size, &micro_mips, mips.data());
    const auto micro = AmdGpu::GetMicroTileMode(tile_mode);
    const bool macro = AmdGpu::IsMacroTiled(array_mode);
    u32 pipe = 0, bw = 1, bh = 1, banks = 1, split = 1, aspect = 1;
    if (macro) {
        const auto mtm = AmdGpu::CalculateMacrotileMode(tile_mode, num_bits, samples);
        pipe = u32(AmdGpu::GetPipeConfig(tile_mode));
        bw = AmdGpu::GetBankWidth(mtm);
        bh = AmdGpu::GetBankHeight(mtm);
        banks = AmdGpu::GetNumBanks(mtm);
        split = AmdGpu::CalculateTileSplit(tile_mode, array_mode, micro, num_bits);
        aspect = AmdGpu::GetMacrotileAspect(mtm);
    }
    out->tile = u32(tile_mode);
    out->array = u32(array_mode);
    out->bits = num_bits;
    out->samples = samples;
    out->block = is_block ? 1 : 0;
    out->micro = u32(micro);
    out->thick = AmdGpu::GetMicroTileThickness(array_mode);
    out->macro = macro ? 1 : 0;
    out->pipe = pipe;
    out->bw = bw;
    out->bh = bh;
    out->banks = banks;
    out->split = split;
    out->aspect = aspect;
    out->swizzle = im.alt_tile_mode ? im.GetBankSwizzle() : 0;
    out->micro_mips = micro_mips;
    out->size = size;
    out->width = im.width + 1;
    out->height = height;
    out->depth = depth;
    out->layers = LayersOf(im);
    out->levels = levels;
    for (u32 m = 0; m < levels; m++) {
        out->mip_size[m] = mips[m].size;
        out->mip_pitch[m] = mips[m].pitch;
        out->mip_height[m] = mips[m].height;
        out->mip_offset[m] = mips[m].offset;
    }
    return true;
}

bool TargetTiling(unsigned width, unsigned height, unsigned bpe, unsigned tile_mode_raw, GcnTiling* out) {
    if (!out || !width || !height || !bpe) return false;
    std::memset(out, 0, sizeof(*out));
    const auto tile_mode = static_cast<AmdGpu::TileMode>(tile_mode_raw);
    const auto array_mode = AmdGpu::GetArrayMode(tile_mode);
    if (array_mode == AmdGpu::ArrayMode::ArrayLinearGeneral) return false;
    const u32 num_bits = bpe * 8;
    const u32 pitch = width, h = height;
    u32 size = 0, micro_mips = 0;
    std::array<VideoCore::MipInfo, VideoCore::MAX_MIPS> mips{};
    VideoCore::ComputeImageSize(pitch, h, 1, 1, 1, num_bits, 1, false, false, false, tile_mode, array_mode, &size,
                                &micro_mips, mips.data());
    const auto micro = AmdGpu::GetMicroTileMode(tile_mode);
    const bool macro = AmdGpu::IsMacroTiled(array_mode);
    u32 pipe = 0, bw = 1, bh = 1, banks = 1, split = 1, aspect = 1;
    if (macro) {
        const auto mtm = AmdGpu::CalculateMacrotileMode(tile_mode, num_bits, 1);
        pipe = u32(AmdGpu::GetPipeConfig(tile_mode));
        bw = AmdGpu::GetBankWidth(mtm);
        bh = AmdGpu::GetBankHeight(mtm);
        banks = AmdGpu::GetNumBanks(mtm);
        split = AmdGpu::CalculateTileSplit(tile_mode, array_mode, micro, num_bits);
        aspect = AmdGpu::GetMacrotileAspect(mtm);
    }
    out->tile = tile_mode_raw;
    out->array = u32(array_mode);
    out->bits = num_bits;
    out->samples = 1;
    out->block = 0;
    out->micro = u32(micro);
    out->thick = AmdGpu::GetMicroTileThickness(array_mode);
    out->macro = macro ? 1 : 0;
    out->pipe = pipe;
    out->bw = bw;
    out->bh = bh;
    out->banks = banks;
    out->split = split;
    out->aspect = aspect;
    out->swizzle = 0;
    out->micro_mips = micro_mips;
    out->size = size;
    out->width = width;
    out->height = height;
    out->depth = 1;
    out->layers = 1;
    out->levels = 1;
    out->mip_size[0] = mips[0].size;
    out->mip_pitch[0] = mips[0].pitch;
    out->mip_height[0] = mips[0].height;
    out->mip_offset[0] = mips[0].offset;
    return true;
}

// shadPS4's MapOutputs (video_core/renderer_vulkan/vk_pipeline_cache.cpp, static there): which position
// exports after POS0 carry what, from PA_CL_VS_OUT_CNTL.
u32 MapVsOutputs(std::span<Shader::OutputMap, 3> outputs, const AmdGpu::VsOutputControl& ctl) {
    using Shader::Output;
    u32 n = 0;
    if (ctl.vs_out_misc_enable) {
        auto& v = outputs[n++];
        v[0] = ctl.use_vtx_point_size ? Output::PointSize : Output::None;
        v[1] = ctl.use_vtx_edge_flag ? Output::EdgeFlag
                                     : (ctl.use_vtx_gs_cut_flag ? Output::GsCutFlag : Output::None);
        v[2] = ctl.use_vtx_kill_flag ? Output::KillFlag
                                     : (ctl.use_vtx_render_target_idx ? Output::RenderTargetIndex : Output::None);
        v[3] = ctl.use_vtx_viewport_idx ? Output::ViewportIndex : Output::None;
    }
    for (u32 vec = 0; vec < 2; vec++) {
        if (!(vec ? ctl.vs_out_ccdist1_enable : ctl.vs_out_ccdist0_enable)) continue;
        auto& v = outputs[n++];
        for (u32 c = 0; c < 4; c++) {
            const u32 i = vec * 4 + c;
            v[c] = ctl.IsClipDistEnabled(i) ? Output(u32(Output::ClipDist0) + i)
                   : ctl.IsCullDistEnabled(i) ? Output(u32(Output::CullDist0) + i)
                                              : Output::None;
        }
    }
    return n;
}

// A draw into several slices comes once for each of them (LayeredDraw in the hook), with the number of the slice + 1 in bits 26-31 of
// PA_CL_VS_OUT_CNTL, which nothing else uses. Primitives of another layer must not appear then: all their vertices go to one place
// outside the target. That holds with the clipper switched off too, where a clip distance would not.
void KeepOneLayer(const Shader::IR::Program& program, u32 layer) {
    namespace IR = Shader::IR;
    for (IR::Block* const block : program.blocks) {
        IR::Value pos[4], value;
        bool has[4] = {}, has_layer = false;
        const auto close = [&](IR::Block::iterator at) {
            if (has[0] || has[1] || has[2] || has[3]) {
                IR::IREmitter ir{*block, at};
                const IR::U1 ours = has_layer ? ir.IEqual(ir.BitwiseAnd(ir.BitCast<IR::U32>(IR::F32{value}), ir.Imm32(0x7ffu)), ir.Imm32(layer))
                                              : ir.Imm1(layer == 0);
                const float away[4] = {-4.f, -4.f, 0.f, 1.f};
                for (u32 c = 0; c < 4; c++) {
                    if (has[c]) ir.SetAttribute(IR::Attribute::Position0, IR::F32{ir.Select(ours, IR::F32{pos[c]}, ir.Imm32(away[c]))}, c);
                }
            } else if (has_layer) {
                throw Error("the layer is exported apart from the position");
            }
            for (bool& h : has) h = false;
            has_layer = false;
        };
        for (auto it = block->begin(); it != block->end(); ++it) {
            if (it->GetOpcode() == IR::Opcode::EmitVertex || it->GetOpcode() == IR::Opcode::Epilogue) {
                close(it);
            } else if (it->GetOpcode() == IR::Opcode::SetAttribute) {
                const auto attribute = it->Arg(0).Attribute();
                if (attribute == IR::Attribute::Position0) {
                    pos[it->Arg(2).U32()] = it->Arg(1), has[it->Arg(2).U32()] = true;
                } else if (attribute == IR::Attribute::RenderTargetIndex) {
                    value = it->Arg(1), has_layer = true;
                }
            }
        }
        close(block->end());
    }
}

// How the runtime rebuilds a sharp from the flat buffer: per dword, @offset or #immediate.
template <typename T>
std::string FetchDesc(const Shader::SharpFetch<T>& f) {
    using S = typename Shader::SharpFetch<T>::Summary;
    if (f.summary == S::Invalid) {
        return "invalid";
    }
    std::string out = fmt::format("n {}", f.N);
    for (u32 i = 0; i < f.N; i++) {
        if (f.summary == S::SingleLoad) {
            out += fmt::format(" @{}", f.offsets[0] + i);
        } else if ((f.load_mask >> i) & 1) {
            out += fmt::format(" @{}", f.offsets[i]);
        } else {
            out += fmt::format(" #{:#x}", f.immediates[i]);
        }
    }
    return out;
}

// The tiling line's "size" field (TilingDesc computes the same value); false for linear-general.
static bool TilingSize(const AmdGpu::Image& im, u64* size_out) {
    if (!Measurable(im)) return false;
    const auto tile_mode = im.GetTileMode();
    const auto array_mode = AmdGpu::GetArrayMode(tile_mode);
    if (array_mode == AmdGpu::ArrayMode::ArrayLinearGeneral) {
        return false;
    }
    const auto dfmt = im.GetDataFmt();
    const bool is_block = AmdGpu::IsBlockCoded(dfmt);
    const u32 num_bits = AmdGpu::NumBitsPerBlock(dfmt);
    const u32 samples = im.NumSamples();
    const bool volume = im.GetBaseType() == AmdGpu::ImageType::Color3D;
    const u32 pitch = im.Pitch(), height = im.height + 1, depth = volume ? im.depth + 1 : 1;
    u32 size = 0, micro_mips = 0;
    std::array<VideoCore::MipInfo, VideoCore::MAX_MIPS> mips{};
    VideoCore::ComputeImageSize(pitch, height, depth, im.NumLevels(), LayersOf(im), num_bits, samples, is_block,
                                im.pow2pad, false, tile_mode, array_mode, &size, &micro_mips, mips.data());
    *size_out = size;
    return true;
}

namespace TexTables {
struct Table;
}

static std::mutex pages_lock;
static std::vector<void*> pages_free;
static char* pages_at;
static size_t pages_left;

struct StageProgram::Data {
    static void* operator new(size_t n);
    static void operator delete(void* p, size_t n);
    std::vector<u32> code;
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    std::array<u32, 8> cb_info{};
    u32 num_user_data = 0;
    Shader::Info info;
    Shader::RuntimeInfo runtime{};
    Shader::Profile profile{};
    Shader::Backend::Bindings start{}, end{};
    std::vector<u32> spv, srt_program, wg, tgid;
    std::vector<SrtOp> srt_ops;
    u32 srt_flat_dw = 0, failed_reads = 0;
    bool has_ud = false, last_match = false;
    std::vector<u32> rebind_flat;
    u64 flat_ver = 1, meta_ver = 0; // of the flat buffer: raised with every change; the one the meta was made from
    bool rebind_flat_valid = false, rebind_match = false;
    bool meta_cached = false;
    bool meta_plain = false; // no lists of pictures in it: the next draw's may only write the descriptors' words
    u64 meta_layout = 0;
    bool has_tess_consts = false;
    u32 tess_ls_stride = 128;
    std::vector<u32> vs_copy;
    P4gMeta meta_cache; // zero as the pages are (operator new); 56 KB that {} would write
    u32 meta_nud = 0;
    std::array<u32, Shader::ShaderParams::NumShaderUserData> meta_ud{};
    struct MetaImgCache {
        bool valid = false, has_tiling = false, has_size = false, null = false;
        u32 key[6]{};
        u32 nbind = 0; // bindings it takes
        u64 size = 0;
        GcnTiling tiling{};
    };
    std::vector<MetaImgCache> meta_img_cache;
    std::vector<std::shared_ptr<TexTables::Table>> meta_tabs; // the lists META_CACHE names
    struct TabMemo { // the words a list was made from, as the shader's data has them
        u32 image = 0;
        std::vector<u32> raw;
        std::shared_ptr<TexTables::Table> tab;
    };
    std::vector<TabMemo> tab_memo;
    u32 tab_next = 0;
    std::string stage_meta;
    std::vector<uint8_t> tess_raw; // the tessellation constants the compile used
    std::unique_ptr<Shader::StageSpecialization> spec;
};

// Finished compiles, for every builder thread and across game restarts (StageProgram::SetCache). A compile depends
// on its parameters (the key: everything but the user data, which holds addresses) and on what the user data leads
// to: the descriptors' specialization, the fetch shader and the tessellation constants. Those are kept with the
// result and checked against the draw at hand, as within one run. The directory's name is a hash of the recompiler's
// sources (BCPS_SPV_SOURCES, CMakeLists.txt), so a changed recompiler starts empty.
namespace SpvCache {
using Key = std::array<u64, 2>;
using Blob = std::shared_ptr<const std::vector<uint8_t>>;
constexpr u32 kMagic = 0x32505342u, kMaxBlob = 64u << 20; // "BSP2"
bool on = false;
std::mutex mu;
std::string dir;
std::map<Key, std::vector<Blob>> map;

struct Out {
    std::vector<uint8_t> b;
    void Raw(const void* p, size_t n) {
        const auto* c = static_cast<const uint8_t*>(p);
        b.insert(b.end(), c, c + n);
    }
    template <typename T> void Val(const T& v) {
        Raw(&v, sizeof(v));
    }
    void List(const auto& v) {
        using T = std::remove_cvref_t<decltype(*v.data())>;
        static_assert(std::is_trivially_copyable_v<T>);
        Val(u32(v.size()));
        if (v.size()) Raw(v.data(), v.size() * sizeof(T));
    }
};
struct In {
    const std::vector<uint8_t>& b;
    size_t at = 0;
    bool ok = true;
    void Raw(void* p, size_t n) {
        if (!ok || n > b.size() - at) {
            ok = false;
            return;
        }
        std::memcpy(p, b.data() + at, n);
        at += n;
    }
    template <typename T> void Val(T& v) {
        Raw(&v, sizeof(v));
    }
    void List(auto& v) {
        using T = std::remove_cvref_t<decltype(*v.data())>;
        u32 n = 0;
        Val(n);
        if (!ok || size_t(n) * sizeof(T) > b.size() - at) {
            ok = false;
            return;
        }
        v.resize(n);
        if (n) Raw(v.data(), n * sizeof(T));
    }
};

u64 Fnv(const void* p, size_t n, u64 h) {
    const auto* c = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; i++) h = (h ^ c[i]) * 1099511628211ull;
    return h;
}

// Every field of Gcn2SpvParams except the user data's values: a new field must be added here.
Key KeyOf(const Gcn2SpvParams& p) {
    Out o;
    o.List(p.code);
    o.List(p.stage);
    o.Val(u32(p.ud.size()));
    o.List(p.wg);
    o.List(p.tgid);
    o.List(p.binding_base);
    o.List(p.cb_info);
    o.List(p.ps_input_cntl);
    o.List(p.step_rates);
    o.List(p.vs_copy);
    for (u32 v : {p.vgprs, p.lds, p.input_vgprs, p.ps_input, p.interp, p.cb0_info, p.col_format, p.z_export_format,
                  p.mrtz_mask, u32(p.ps_input_addr.has_value()), p.ps_input_addr.value_or(0), p.vs_out_cntl,
                  p.front_face_all_bits, p.fp_modes, p.depth_before_shader, p.num_samples, p.hs_input_cp,
                  p.hs_output_cp, p.oc_lds, p.tess_type, p.tess_topology, p.tess_partitioning, p.ls_stride,
                  p.gs_in_vertex_data_size, p.gs_out_vertex_data_size, p.gs_output_vertices, p.gs_in_primitive,
                  p.gs_out_primitive_type, p.gs_instance_cnt, p.gs_mode, u32(p.vs_copy_hash),
                  u32(p.vs_copy_hash >> 32), u32(p.vs_indirect), u32(p.vs_tess_emulated_primitive)}) {
        o.Val(v);
    }
    return {Fnv(o.b.data(), o.b.size(), 1469598103934665603ull), Fnv(o.b.data(), o.b.size(), 0x9e3779b97f4a7c15ull)};
}

std::string PathOf(const Key& k) {
    return fmt::format("{}/{:016x}{:016x}.spvs", dir, k[0], k[1]);
}

u64 SumOf(const std::vector<uint8_t>& b) { // eight bytes at a time: a scene that begins asks for hundreds of programs at once
    u64 h = 0x9e3779b97f4a7c15ull ^ b.size(), w;
    size_t i = 0;
    for (; i + 8 <= b.size(); i += 8) std::memcpy(&w, b.data() + i, 8), h = (h ^ w) * 0xff51afd7ed558ccdull, h ^= h >> 32;
    if (w = 0; i < b.size()) std::memcpy(&w, b.data() + i, b.size() - i), h = (h ^ w) * 0xff51afd7ed558ccdull, h ^= h >> 32;
    return h;
}

std::vector<Blob> ReadFile(const Key& k) {
    std::vector<Blob> out;
    if (FILE* f = std::fopen(PathOf(k).c_str(), "rb")) {
        u32 h[2];
        u64 sum;
        while (std::fread(h, sizeof(h), 1, f) == 1 && h[0] == kMagic && h[1] <= kMaxBlob && std::fread(&sum, sizeof(sum), 1, f) == 1) {
            auto b = std::make_shared<std::vector<uint8_t>>(h[1]);
            if (std::fread(b->data(), 1, h[1], f) != h[1] || SumOf(*b) != sum) break;
            out.push_back(std::move(b));
        }
        std::fclose(f);
    }
    return out;
}

// The file of a key is read once, at its first use in this run, and not under the lock: the hundreds of programs of a scene
// that begins were read one after the other, 100 ms (2026-12-27).
std::vector<Blob> Find(const Key& k) {
    {
        std::lock_guard lk(mu);
        if (const auto it = map.find(k); it != map.end()) return it->second;
    }
    auto read = ReadFile(k);
    std::lock_guard lk(mu);
    return map.try_emplace(k, std::move(read)).first->second; // somebody else was quicker: theirs, it may have more by now
}

// While the game starts: what earlier runs have made comes into memory before the first draw asks for it (at most 192 MB), and ACO's
// files at least into the system's file cache.
void Preload(std::string from, std::string aco) {
    pthread_setname_np(pthread_self(), "BCPS:Cache");
    std::error_code ec;
    u64 bytes = 0;
    u32 n = 0;
    for (const auto& e : std::filesystem::directory_iterator(from, ec)) {
        const std::string name = e.path().filename().string();
        Key k;
        if (name.size() != 37 || !name.ends_with(".spvs") || std::sscanf(name.c_str(), "%16lx%16lx", &k[0], &k[1]) != 2) continue;
        for (const auto& b : Find(k)) bytes += b->size();
        n++;
        if (bytes > 192ull << 20) break;
    }
    u64 more = 0;
    std::vector<char> buf(1u << 20);
    for (const auto& e : std::filesystem::directory_iterator(aco, ec)) {
        if (e.path().extension() != ".aco") continue;
        if (FILE* f = std::fopen(e.path().c_str(), "rb")) {
            for (size_t got; (got = std::fread(buf.data(), 1, buf.size(), f)) > 0;) more += got;
            std::fclose(f);
        }
        if (more > 256ull << 20) break;
    }
    std::fprintf(stderr, "SPV-CACHE %u programs read ahead, %.1f MB; ACO's %.1f MB\n", n, bytes / 1e6, more / 1e6);
}

void Add(const Key& k, std::vector<uint8_t> blob) {
    static std::mutex files; // the disk is slow, and everybody asks for programs under MU
    std::lock_guard one(files);
    std::vector<Blob> list = Find(k);
    {
        std::lock_guard lk(mu);
        auto& all = map[k];
        all.push_back(std::make_shared<const std::vector<uint8_t>>(std::move(blob)));
        list = all;
    }
    // The whole file anew, then renamed: a stopped game leaves either the old file or the new one.
    const std::string path = PathOf(k), tmp = fmt::format("{}.tmp.{}", path, long(getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = true;
    for (const auto& b : list) {
        const u32 h[2] = {kMagic, u32(b->size())};
        const u64 sum = SumOf(*b);
        ok = ok && std::fwrite(h, sizeof(h), 1, f) == 1 && std::fwrite(&sum, sizeof(sum), 1, f) == 1 &&
             std::fwrite(b->data(), 1, b->size(), f) == b->size();
    }
    ok = std::fclose(f) == 0 && ok;
    if (!ok || std::rename(tmp.c_str(), path.c_str())) std::remove(tmp.c_str());
}
} // namespace SpvCache

std::vector<uint8_t> StageProgram::Pack(const Data& S) {
    SpvCache::Out o;
    // Raw bytes, as shadPS4's own Info::Serialize: fixed arrays with a count, no pointers.
    o.Raw(static_cast<const Shader::InfoPersistent*>(&S.info), sizeof(Shader::InfoPersistent));
    o.Val(S.info.srt_info.flattened_bufsize_dw);
    o.Val(S.end);
    o.Val(S.srt_flat_dw);
    o.List(S.srt_program);
    o.List(S.spv);
    o.List(S.stage_meta);
    o.Val(u32(S.has_tess_consts));
    o.Val(S.tess_ls_stride);
    o.List(S.tess_raw);
    const auto& sp = *S.spec;
    o.Val(sp.bitset);
    o.Val(sp.fetch_shader_data.size);
    o.Val(sp.fetch_shader_data.vertex_offset_sgpr);
    o.Val(sp.fetch_shader_data.instance_offset_sgpr);
    o.List(sp.fetch_shader_data.attributes);
    o.List(sp.vs_attribs);
    o.List(sp.buffers);
    o.List(sp.images);
    o.List(sp.fmasks);
    o.List(sp.samplers);
    return std::move(o.b);
}

bool StageProgram::Unpack(const std::vector<uint8_t>& blob, Data& S) {
    SpvCache::In in{blob};
    in.Raw(static_cast<Shader::InfoPersistent*>(&S.info), sizeof(Shader::InfoPersistent));
    in.Val(S.info.srt_info.flattened_bufsize_dw);
    in.Val(S.end);
    in.Val(S.srt_flat_dw);
    in.List(S.srt_program);
    in.List(S.spv);
    in.List(S.stage_meta);
    u32 tess = 0;
    in.Val(tess);
    S.has_tess_consts = tess != 0;
    in.Val(S.tess_ls_stride);
    in.List(S.tess_raw);
    S.spec = std::make_unique<Shader::StageSpecialization>();
    auto& sp = *S.spec;
    sp.info = &S.info;
    sp.runtime_info = S.runtime;
    sp.start = S.start;
    in.Val(sp.bitset);
    in.Val(sp.fetch_shader_data.size);
    in.Val(sp.fetch_shader_data.vertex_offset_sgpr);
    in.Val(sp.fetch_shader_data.instance_offset_sgpr);
    in.List(sp.fetch_shader_data.attributes);
    in.List(sp.vs_attribs);
    in.List(sp.buffers);
    in.List(sp.images);
    in.List(sp.fmasks);
    in.List(sp.samplers);
    if (!in.ok || in.at != blob.size()) return false;
    S.srt_ops.resize(S.srt_program.size());
    uint32_t nops = 0;
    const char* derr = nullptr;
    if (!SrtDecode(S.srt_program.data(), uint32_t(S.srt_program.size()), S.srt_ops.data(), &nops, &derr)) return false;
    S.srt_ops.resize(nops);
    return true;
}

namespace TexTables {
struct Table : BcpsTexTable {
    std::vector<BcpsNativeImage> images;
    std::vector<uint8_t> room; // for DESC
    std::vector<std::array<u32, 8>> words; // the T#s it was made from (those that are no picture are zeroed in IMAGES)
    std::vector<std::pair<u64, u64>> spans; // the memory of the pictures: from, to; sorted, none touches the next
    std::atomic<s64> touched{};
};
using Ref = std::shared_ptr<Table>;
static std::mutex mu;
static std::unordered_multimap<u64, Ref> all;
static std::atomic<u32> count;
// The same lists for bcps_tables_busy, which is asked hundreds of times a frame by the thread the frame waits for.
struct Live {
    u64 lo, hi;
    const Table* t;
};
static std::vector<Live> live;

static s64 Now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A list's length is a guess (bcps_fixes.py, 10) and its unused places hold anything: is this a picture at all?
static bool Sound(const u32* w, const AmdGpu::Image& im, const GcnTiling& t) {
    const u32 type = w[3] >> 28, base_level = w[3] >> 12 & 15, last_level = w[3] >> 16 & 15;
    const u32 width = (w[2] & 0x3fff) + 1, height = (w[2] >> 14 & 0x3fff) + 1, depth = (w[4] & 0x1fff) + 1;
    if (type < 8 || !t.size || t.size > 1u << 30 || !t.bits || t.bits % 8 || !t.levels || t.levels > 15 || !t.layers || !t.samples) return false;
    if (type < 14) {
        const u32 most = std::max(std::max(width, height), type == 10 ? depth : 1u);
        if (base_level > last_level || !(most >> last_level)) return false;
    }
    if (type == 11 && width != height) return false;
    // Bits the console leaves empty: two short T#s of 16 bytes side by side, past the end of the list, looked like an array of 8192
    // pictures of 128x8 and cost 256 MB and a second (Horizon).
    if (w[4] >> 27 || w[5] >> 26) return false;
    if ((w[5] & 0x1fff) > (w[5] >> 13 & 0x1fff)) return false;
    if (t.macro && (!t.bw || !t.bh || !t.banks)) return false;
    for (u32 i = 0; i < t.levels; i++)
        if (!t.mip_size[i] || !t.mip_pitch[i] || !t.mip_height[i]) return false;
    return im.Pitch() >= width;
}

// The list with these T#s: the same one as long as they are the same.
static Ref Get(const Shader::Info& info, const Shader::ImageResource& desc, const AmdGpu::Image& like) {
    u32 words[BCPS_TABLE_MAX][8];
    const u32 n = std::min<u32>(desc.table_num, BCPS_TABLE_MAX);
    u64 h = 0x9e3779b97f4a7c15ull ^ n;
    for (u32 i = 0; i < n; i++) {
        AmdGpu::Image im = desc.GetTableSharp(info, i);
        // The shader is made for one kind of picture; another kind, or none, reads as zero.
        if (im.base_address && (im.GetViewType(desc.is_array) != like.GetViewType(desc.is_array) ||
                                AmdGpu::IsInteger(im.GetNumberFmt()) != AmdGpu::IsInteger(like.GetNumberFmt()) ||
                                im.GetNumberConversion() != like.GetNumberConversion())) {
            im.base_address = 0;
        }
        if (!im.base_address) {
            im = like;
            im.base_address = 0;
        }
        std::memcpy(words[i], &im, 32);
        for (u32 j = 0; j < 4; j++) {
            u64 v;
            std::memcpy(&v, &words[i][j * 2], 8);
            h = (h ^ h >> 29 ^ v) * 0xbf58476d1ce4e5b9ull;
        }
    }
    h ^= h >> 32;
    const s64 now = Now();
    const auto known = [&]() -> Ref {
        const auto [from, to] = all.equal_range(h);
        for (auto it = from; it != to; ++it) {
            Table& t = *it->second;
            bool same = t.n == n;
            for (u32 i = 0; i < n && same; i++) same = std::memcmp(t.words[i].data(), words[i], 32) == 0;
            if (same) {
                t.touched = now;
                return it->second;
            }
        }
        return {};
    };
    {
        std::lock_guard lk(mu);
        if (Ref t = known()) return t;
    }
    // Made without the lock: hundreds of pictures take a while, and the others want their lists meanwhile.
    auto t = std::make_shared<Table>();
    static_cast<BcpsTexTable&>(*t) = {};
    t->key = h;
    t->n = n;
    t->images.resize(n);
    t->words.resize(n);
    if (n) std::memcpy(t->words.data(), words, size_t(n) * 32);
    t->room.resize(size_t(n) * 32);
    t->lo = ~0ull;
    for (u32 i = 0; i < n; i++) {
        BcpsNativeImage& ni = t->images[i];
        ni = {};
        std::memcpy(ni.sharp, words[i], 32);
        AmdGpu::Image im;
        std::memcpy(&im, words[i], 32);
        if (!im.base_address) continue;
        const bool in_process = g_in_process;
        g_in_process = true; // a half-made T# throws instead of ending the program
        try {
            if (TilingStruct(im, &ni.tiling) && Sound(words[i], im, ni.tiling)) ni.base = im.Address();
        } catch (const std::exception&) {
        }
        g_in_process = in_process;
        if (!ni.base) {
            ni.tiling = {};
            ni.sharp[0] = 0, ni.sharp[1] &= ~0x3fu;
            continue;
        }
        t->lo = std::min(t->lo, ni.base);
        t->hi = std::max(t->hi, ni.base + ni.tiling.size);
    }
    t->img = t->images.data();
    t->desc = t->room.data();
    t->touched = now;
    for (const auto& ni : t->images)
        if (ni.base) t->spans.emplace_back(ni.base, ni.base + ni.tiling.size);
    std::sort(t->spans.begin(), t->spans.end());
    size_t kept = 0;
    for (const auto& s : t->spans) {
        if (kept && s.first <= t->spans[kept - 1].second) t->spans[kept - 1].second = std::max(t->spans[kept - 1].second, s.second);
        else t->spans[kept++] = s;
    }
    t->spans.resize(kept);
    std::lock_guard lk(mu);
    if (Ref other = known()) return other; // somebody else made it meanwhile
    if (all.size() >= 1024) { // queued work may still name one that nobody holds: only what is long out of use goes
        for (auto it = all.begin(); it != all.end();) {
            if (it->second.use_count() == 1 && now - it->second->touched > 20) it = all.erase(it);
            else ++it;
        }
        live.clear();
        for (const auto& [key, l] : all)
            if (!l->spans.empty()) live.push_back({l->lo, l->hi, l.get()});
    }
    all.emplace(h, t);
    if (kept) live.push_back({t->lo, t->hi, t.get()});
    count = u32(all.size());
    return t;
}

// Get, unless the words are those of a list this program had before: there can be hundreds of pictures in one, for every
// dispatch of the lighting (a third of all the time of dispatches in God of War).
template <class Memo>
static Ref Again(std::vector<Memo>& memo, u32& next, u32 image, const Shader::Info& info, const Shader::ImageResource& desc, const AmdGpu::Image& like) {
    const u32 n = std::min<u32>(desc.table_num, BCPS_TABLE_MAX), dw = desc.is_r128 ? 4 : 8;
    const u32* const flat = info.flattened_ud_buf.data();
    const auto* const at = &info.table_locs[desc.table_first];
    const auto same = [&](const Memo& m) {
        if (m.image != image || m.raw.size() != size_t(n) * dw) return false;
        for (u32 i = 0; i < n;) { // elements that follow each other at once
            if (at[i] == Shader::UNKNOWN_LOCATION) { i++; continue; }
            u32 k = 1;
            while (i + k < n && at[i + k] == at[i] + k * dw) k++;
            if (std::memcmp(flat + at[i], &m.raw[size_t(i) * dw], size_t(k) * dw * 4)) return false;
            i += k;
        }
        return true;
    };
    for (auto& m : memo)
        if (same(m)) {
            m.tab->touched = Now();
            return m.tab;
        }
    Memo* to = nullptr;
    if (memo.size() < 16) to = &memo.emplace_back();
    else to = &memo[next++ % 16];
    to->image = image;
    to->raw.assign(size_t(n) * dw, 0);
    for (u32 i = 0; i < n; i++)
        if (at[i] != Shader::UNKNOWN_LOCATION) std::memcpy(&to->raw[size_t(i) * dw], flat + at[i], dw * 4);
    to->tab = Get(info, desc, like);
    return to->tab;
}
} // namespace TexTables

// Do queued operations after DONE read a picture of some list in here?
extern "C" bool bcps_tables_busy(uint64_t base, uint64_t size, uint32_t done) {
    if (!TexTables::count.load(std::memory_order_relaxed)) return false;
    std::lock_guard lk(TexTables::mu);
    for (const auto& l : TexTables::live) {
        if (base >= l.hi || l.lo >= base + size) continue;
        const u32 seq = __atomic_load_n(&l.t->read_seq, __ATOMIC_ACQUIRE);
        if (!seq || seq - done - 1 >= 1u << 24) continue; // RdAfter in bcps_mt.c
        const auto& sp = l.t->spans;
        const auto at = std::upper_bound(sp.begin(), sp.end(), base, [](u64 b, const auto& s) { return b < s.second; });
        if (at != sp.end() && at->first < base + size) return true;
    }
    return false;
}

namespace {

// Same decision as Shader::StageSpecialization's constructor and operator==, compared against the stored
// specialization without building a temporary one (no vector copies, no fetch-shader parse per draw).
bool MatchesSpecialization(const Shader::Info& info, const Shader::StageSpecialization& old,
                           const Shader::RuntimeInfo& runtime) {
    const auto& fd = old.fetch_shader_data;
    if (old.vs_attribs.size() != fd.attributes.size()) {
        return false;
    }
    for (size_t i = 0; i < fd.attributes.size(); i++) {
        const auto& desc = fd.attributes[i];
        const auto sharp = desc.GetSharp(info);
        Shader::VsAttribSpecialization spec{};
        if (sharp) {
            using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
            if (const auto step_rate = desc.GetStepRate(); step_rate != InstanceIdType::None) {
                spec.divisor = step_rate == InstanceIdType::OverStepRate0
                                   ? runtime.sw.vs.step_rate_0
                                   : (step_rate == InstanceIdType::OverStepRate1
                                          ? runtime.sw.vs.step_rate_1
                                          : 1);
            }
            spec.num_class = AmdGpu::GetNumberClass(sharp.GetNumberFmt());
            spec.data_format = AmdGpu::DataFormat(sharp.data_format);
            spec.dst_sel = sharp.DstSelect();
            if (!(spec == old.vs_attribs[i])) {
                return false;
            }
        } else if (!(spec == old.vs_attribs[i])) {
            return false;
        }
    }
    if (old.buffers.empty() && old.images.empty() && old.samplers.empty()) {
        return true;
    }
    // Whether a texture is sRGB changes the code only through a sampler that asks for it (PatchImageSampleInstruction): without
    // one, the same words came out again for every such texture, up to 60 ms each (31 Dec 2026).
    const bool by_srgb = std::any_of(old.samplers.begin(), old.samplers.end(), [](const auto& s) { return s.force_degamma; });
    u32 binding = 0;
    for (size_t i = 0; i < info.buffers.size(); i++, binding++) {
        if (!old.bitset[binding]) {
            continue; // operator== only compares entries the stored specialization had bound
        }
        const auto& desc = info.buffers[i];
        const auto sharp = desc.GetSharp(info);
        Shader::BufferSpecialization spec{};
        if (sharp) {
            spec.stride = sharp.GetStride();
            spec.is_formatted = desc.is_formatted;
            spec.swizzle_enable = sharp.swizzle_enable;
            if (spec.is_formatted) {
                spec.data_format = sharp.data_format;
                spec.num_format = static_cast<u32>(sharp.GetNumberFmt());
                spec.dst_sel = sharp.DstSelect();
                spec.num_conversion = sharp.GetNumberConversion();
            }
            if (spec.swizzle_enable) {
                spec.index_stride = sharp.index_stride;
                spec.element_size = sharp.element_size;
            }
        }
        if (!(spec == old.buffers[i])) {
            return false;
        }
    }
    for (size_t i = 0; i < info.images.size(); i++, binding++) {
        if (!old.bitset[binding]) {
            continue;
        }
        const auto& desc = info.images[i];
        const auto sharp = desc.GetSharp(info);
        Shader::ImageSpecialization spec{};
        if (sharp) {
            spec.type = sharp.GetViewType(desc.is_array);
            spec.is_integer = AmdGpu::IsInteger(sharp.GetNumberFmt());
            spec.is_storage = desc.is_written;
            if (spec.is_storage) {
                spec.data_format = AmdGpu::DataFormat(sharp.data_format);
                spec.dst_sel = sharp.DstSelect();
            } else {
                spec.is_srgb = by_srgb ? sharp.GetNumberFmt() == AmdGpu::NumberFormat::Srgb : old.images[i].is_srgb;
            }
            spec.num_conversion = sharp.GetNumberConversion();
            spec.num_bindings = desc.NumBindings(info);
        }
        if (!(spec == old.images[i])) {
            return false;
        }
        if (desc.as_volume && sharp && Shader::ImageResource::Tiny(sharp) && desc.ZBorder(info)) {
            return false;
        }
    }
    for (size_t i = 0; i < info.samplers.size(); i++) {
        const auto& desc = info.samplers[i];
        const auto sharp = desc.GetSharp(info);
        Shader::SamplerSpecialization spec{};
        if (sharp) {
            spec.force_unnormalized = sharp.force_unnormalized;
            spec.force_degamma = sharp.force_degamma;
        }
        if (!(spec == old.samplers[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

// Everything a compile sets up from the parameters alone, before the recompiler runs.
std::unique_ptr<StageProgram> StageProgram::Prepare(const Gcn2SpvParams& p) {
    auto sp = std::unique_ptr<StageProgram>(new StageProgram());
    auto& S = *sp->d;
    // The SRT pass leaves its results in globals: start each compile from a clean slate.
    Ps4Proto::g_srt_program.clear();
    Ps4Proto::g_srt_flat_dw = Ps4Proto::NUM_USER_DATA_REGS_PROTO;
    Ps4Proto::g_srt_failed_reads = 0;
    Ps4Proto::g_srt_error.clear();
    const std::vector<u32>& ud_list = p.ud;
    const std::vector<u32>& wg = p.wg;
    const std::vector<u32>& tgid = p.tgid;
    const std::vector<u32>& binding_base = p.binding_base;
    const std::vector<u32>& ps_input_cntl = p.ps_input_cntl;
    const std::vector<u32>& step_rates = p.step_rates;
    const std::string& stage = p.stage;
    const std::optional<u32>& ps_input_addr = p.ps_input_addr;
    const u32 vgprs = p.vgprs, lds = p.lds, input_vgprs = p.input_vgprs, ps_input = p.ps_input, interp = p.interp,
              col_format = p.col_format, vs_out_cntl = p.vs_out_cntl, z_export_format = p.z_export_format,
              mrtz_mask = p.mrtz_mask;
    u32 cb0_info = p.cb0_info;
    std::vector<u32> cb_info = p.cb_info;
    if (stage != "cs" && stage != "vs" && stage != "ps" && stage != "ls" && stage != "hs" && stage != "es" &&
        stage != "export" && stage != "geometry") {
        Die("--stage: cs, vs, ps, ls, hs, es, export or geometry");
    }
    if (binding_base.size() != 2 || interp > 32) {
        Die("bad --binding-base/--interp");
    }
    // PS4 stage -> shadPS4 (HwStage, SwStage), as PipelineCache::RefreshGraphicsStages binds them:
    // normal VS: Vertex/Vertex; tessellation (LsHs) LS: Local/Vertex, HS: Hull/TessControl,
    // TES: Vertex/TessEval (the hardware Vertex slot is the domain/export shader when there is no GS).
    const Shader::HwStage hw_stage = stage == "vs" || stage == "es" ? Shader::HwStage::Vertex
                                     : stage == "ps" ? Shader::HwStage::Fragment
                                     : stage == "ls" ? Shader::HwStage::Local
                                     : stage == "hs" ? Shader::HwStage::Hull
                                     : stage == "export" ? Shader::HwStage::Export
                                     : stage == "geometry" ? Shader::HwStage::Geometry
                                                           : Shader::HwStage::Compute;
    const Shader::SwStage sw_stage = stage == "vs" || stage == "ls" || stage == "export" ? Shader::SwStage::Vertex
                                     : stage == "ps" ? Shader::SwStage::Fragment
                                     : stage == "hs" ? Shader::SwStage::TessellationControl
                                     : stage == "es" ? Shader::SwStage::TessellationEval
                                     : stage == "geometry" ? Shader::SwStage::Geometry
                                                           : Shader::SwStage::Compute;
    if (ud_list.size() > Shader::NUM_USER_DATA_REGS || wg.size() != 3 || tgid.size() < 3) {
        Die("bad --ud/--wg/--tgid");
    }
    if (p.code.empty()) {
        Die("code size is not a multiple of 4");
    }
    S.code.assign(p.code.begin(), p.code.end());
    auto& code = S.code;
    auto& user_data = S.user_data;
    std::copy(ud_list.begin(), ud_list.end(), user_data.begin());
    S.num_user_data = u32(ud_list.size());

    const Shader::ShaderParams params{
        .user_data = std::span<const u32, Shader::ShaderParams::NumShaderUserData>{user_data},
        .code = code,
        .hash = 0x5053345f50524f54ull, // "PS4_PROT"
    };
    S.info = Shader::Info{hw_stage, sw_stage, params};
    auto& info = S.info;

    auto& runtime = S.runtime;
    runtime.Initialize(hw_stage, sw_stage);
    runtime.props.num_user_data = u32(ud_list.size());
    runtime.props.num_allocated_vgprs = vgprs;
    runtime.props.num_input_vgprs = input_vgprs; // VGPR_COMP_CNT
    // shadPS4 PipelineCache::BuildRuntimeInfo's BuildCommon: the program's FLOAT_MODE register bits
    // (round32, round64, denorm32, denorm64) and DX10_CLAMP. All are printed in stage_meta so the cache
    // and record show which runtime info a shader was compiled with.
    runtime.props.fp_round_mode32 =
        AmdGpu::FpRoundMode(p.fp_modes & 3);
    runtime.props.fp_round_mode16_64 =
        AmdGpu::FpRoundMode((p.fp_modes >> 2) & 3);
    runtime.props.fp_denorm_mode32 =
        AmdGpu::FpDenormMode((p.fp_modes >> 4) & 3);
    runtime.props.fp_denorm_mode16_64 =
        AmdGpu::FpDenormMode((p.fp_modes >> 6) & 3);
    runtime.props.dx10_clamp = (p.fp_modes >> 8) & 1;
    std::string& stage_meta = S.stage_meta;
    stage_meta = fmt::format("stage {}\nfp_modes {:#x}\n", stage, p.fp_modes);
    if (hw_stage == Shader::HwStage::Compute) {
        runtime.hw.cs.workgroup_size = {wg[0], wg[1], wg[2]};
        runtime.hw.cs.tgid_enable = {tgid[0] != 0, tgid[1] != 0, tgid[2] != 0};
        runtime.hw.cs.tg_size_en = tgid.size() > 3 && tgid[3] != 0; // the group's place in the dispatch and its waves
        runtime.hw.cs.shared_memory_size = lds; // COMPUTE_PGM_RSRC2.LDS_SIZE of the title, in bytes
    } else if (hw_stage == Shader::HwStage::Vertex && sw_stage == Shader::SwStage::Vertex) {
        // PA_CL_CLIP_CNTL clipping on, clip space -W..W as Vulkan wants it, the extra position exports from
        // PA_CL_VS_OUT_CNTL (--vs-out-cntl) and the instance step rates (--step-rates): what shadPS4's
        // BuildRuntimeInfo gives for such a title.
        if (step_rates.size() != 2) Die("--step-rates: R0,R1");
        AmdGpu::VsOutputControl ctl;
        static_assert(sizeof(ctl) == 4);
        std::memcpy(&ctl, &vs_out_cntl, 4);
        runtime.hw.vs.num_outputs = MapVsOutputs(runtime.hw.vs.outputs, ctl);
        runtime.hw.vs.emulate_depth_negative_one_to_one = false;
        runtime.hw.vs.clip_disable = false;
        runtime.sw.vs.step_rate_0 = step_rates[0];
        runtime.sw.vs.step_rate_1 = step_rates[1];
        if (vs_out_cntl || step_rates[0] || step_rates[1]) {
            stage_meta += fmt::format("vs_out_cntl {:#x} step_rates {} {} outputs {}\n", vs_out_cntl, step_rates[0],
                                      step_rates[1], runtime.hw.vs.num_outputs);
        }
    } else if (hw_stage == Shader::HwStage::Export && sw_stage == Shader::SwStage::Vertex) {
        // Non-tessellation Export shader (hardware ES slot). shadPS4's BuildRuntimeInfo(HwStage::Export)
        // reads only the ESGS ring item size; the SwStage::Vertex fields come from the same step rates.
        runtime.hw.es.vertex_data_size = p.gs_in_vertex_data_size;
        if (step_rates.size() != 2) Die("--step-rates: R0,R1");
        runtime.sw.vs.step_rate_0 = step_rates[0];
        runtime.sw.vs.step_rate_1 = step_rates[1];
        runtime.sw.vs.is_indirect = p.vs_indirect;
        runtime.sw.vs.tess_emulated_primitive = p.vs_tess_emulated_primitive;
        stage_meta += fmt::format("export_vertex_data_size {} step_rates {} {} indirect {} tess_emulated {}\n",
                                  p.gs_in_vertex_data_size, step_rates[0], step_rates[1], p.vs_indirect,
                                  p.vs_tess_emulated_primitive);
    } else if (hw_stage == Shader::HwStage::Geometry && sw_stage == Shader::SwStage::Geometry) {
        // Geometry shader (hardware GS stage). BuildRuntimeInfo(HwStage::Geometry): outputs are mapped
        // by PA_CL_VS_OUT_CNTL, primitives/vertices/invocations and ring item sizes come from the
        // VGT registers, and the PS4 VS slot holds the GS copy shader that shadPS4 parses to map
        // GSVS dwords to attributes.
        AmdGpu::VsOutputControl ctl;
        static_assert(sizeof(ctl) == 4);
        std::memcpy(&ctl, &vs_out_cntl, 4);
        runtime.hw.gs.num_outputs = MapVsOutputs(runtime.hw.gs.outputs, ctl);
        runtime.hw.gs.output_vertices = p.gs_output_vertices;
        const AmdGpu::GsInstances inst{.raw = p.gs_instance_cnt};
        runtime.hw.gs.num_invocations = inst.IsEnabled() ? inst.count : 1;
        runtime.hw.gs.in_primitive = AmdGpu::PrimitiveType(p.gs_in_primitive);
        const AmdGpu::GsOutPrimitiveType outprim{.raw = p.gs_out_primitive_type};
        for (u32 stream_id = 0; stream_id < Shader::GsMaxOutputStreams; ++stream_id) {
            runtime.hw.gs.out_primitive[stream_id] = outprim.GetPrimitiveType(stream_id);
        }
        runtime.hw.gs.in_vertex_data_size = p.gs_in_vertex_data_size;
        runtime.hw.gs.out_vertex_data_size = p.gs_out_vertex_data_size;
        runtime.hw.gs.mode = AmdGpu::GsScenario(p.gs_mode & 7u);
        S.vs_copy = p.vs_copy;
        runtime.hw.gs.vs_copy = S.vs_copy;
        runtime.hw.gs.vs_copy_hash = p.vs_copy_hash;
        if (step_rates.size() != 2) Die("--step-rates: R0,R1");
        runtime.sw.vs.step_rate_0 = step_rates[0];
        runtime.sw.vs.step_rate_1 = step_rates[1];
        runtime.sw.vs.is_indirect = p.vs_indirect;
        stage_meta += fmt::format("vs_out_cntl {:#x} outputs {} gs_in_itemsize {} gs_out_itemsize {} "
                                  "gs_output_vertices {} gs_invocations {} gs_in_primitive {} "
                                  "gs_out_primitive {} gs_mode {} vs_copy_hash {:#x} vs_copy_dwords {}\n",
                                  vs_out_cntl, runtime.hw.gs.num_outputs, p.gs_in_vertex_data_size,
                                  p.gs_out_vertex_data_size, p.gs_output_vertices, runtime.hw.gs.num_invocations,
                                  p.gs_in_primitive, p.gs_out_primitive_type, p.gs_mode & 7u, p.vs_copy_hash,
                                  p.vs_copy.size());
    } else if (hw_stage == Shader::HwStage::Local && sw_stage == Shader::SwStage::Vertex) {
        // LS (Local shader) of a tessellation pipeline. BuildRuntimeInfo(HwStage::Local) takes the
        // LS stride from the hull stage's tessellation constants; our caller passes that stride, plus
        // the vertex step rates as for a normal VS.
        if (step_rates.size() != 2) Die("--step-rates: R0,R1");
        runtime.hw.ls.ls_stride = p.ls_stride;
        runtime.sw.vs.step_rate_0 = step_rates[0];
        runtime.sw.vs.step_rate_1 = step_rates[1];
        stage_meta += fmt::format("ls_stride {} step_rates {} {}\n", p.ls_stride, step_rates[0], step_rates[1]);
    } else if (hw_stage == Shader::HwStage::Hull && sw_stage == Shader::SwStage::TessellationControl) {
        // HS (hull / tessellation control): VGT_LS_HS_CONFIG input/output control points,
        // SPI_SHADER_PGM_RSRC2_HS.OC_LDS_EN and VGT_TESS_CONFIG type. The tessellation constant V#
        // (hs_output_cp_stride, ls_stride, hs_output_base) is parsed by TranslateProgram's
        // TessellationPreprocess from guest memory.
        runtime.sw.tcs.num_input_control_points = p.hs_input_cp;
        runtime.sw.tcs.num_threads = p.hs_output_cp;
        runtime.sw.tcs.tess_type = AmdGpu::TessellationType(p.tess_type);
        runtime.sw.tcs.offchip_lds_enable = p.oc_lds != 0;
        runtime.sw.tcs.ls_stride = p.ls_stride;
        stage_meta += fmt::format("hs_input_cp {} hs_output_cp {} oc_lds {} tess_type {} ls_stride {}\n", p.hs_input_cp,
                                  p.hs_output_cp, p.oc_lds != 0, p.tess_type, p.ls_stride);
    } else if (hw_stage == Shader::HwStage::Vertex && sw_stage == Shader::SwStage::TessellationEval) {
        // ES / TES (tessellation evaluation, hardware Vertex slot when there is no GS). Its output
        // exports use PA_CL_VS_OUT_CNTL like a VS; the tess wildcard comes from VGT_TESS_CONFIG.
        AmdGpu::VsOutputControl ctl;
        static_assert(sizeof(ctl) == 4);
        std::memcpy(&ctl, &vs_out_cntl, 4);
        runtime.hw.vs.num_outputs = MapVsOutputs(runtime.hw.vs.outputs, ctl);
        runtime.hw.vs.emulate_depth_negative_one_to_one = false;
        runtime.hw.vs.clip_disable = false;
        runtime.sw.tes.tess_type = AmdGpu::TessellationType(p.tess_type);
        runtime.sw.tes.tess_topology = AmdGpu::TessellationTopology(p.tess_topology);
        runtime.sw.tes.tess_partitioning = AmdGpu::TessellationPartitioning(p.tess_partitioning);
        stage_meta += fmt::format("vs_out_cntl {:#x} outputs {} tess_type {} tess_topology {} tess_partitioning {}\n",
                                  vs_out_cntl, runtime.hw.vs.num_outputs, p.tess_type, p.tess_topology,
                                  p.tess_partitioning);
    } else {
        // As shadPS4's BuildRuntimeInfo for SPI_PS_INPUT_ENA = ADDR = ps_input, SPI_PS_IN_CONTROL.NUM_INTERP
        // = interp, SPI_PS_INPUT_CNTL_i from --ps-input-cntl (default: i, no defaults, no flat), no
        // depth/stencil/mask export, one sample, MRT0 from CB_COLOR0_INFO and SPI_SHADER_COL_FORMAT.
        std::memcpy(&runtime.hw.fs.en_flags, &ps_input, sizeof(u32));
        const u32 addr = ps_input_addr.value_or(ps_input);
        std::memcpy(&runtime.hw.fs.addr_flags, &addr, sizeof(u32));
        runtime.hw.fs.num_inputs = interp;
        if (!ps_input_cntl.empty() && ps_input_cntl.size() < interp) {
            Die("--ps-input-cntl: fewer values than --interp");
        }
        for (u32 i = 0; i < interp; i++) {
            const u32 c = ps_input_cntl.empty() ? i : ps_input_cntl[i]; // SPI_PS_INPUT_CNTL_i, gfx7 fields
            runtime.hw.fs.inputs[i] = {.param_index = u16(c & 0x1f), .is_default = u16((c >> 5) & 1),
                                       .is_flat = u16((c >> 10) & 1), .default_value = u16((c >> 8) & 3)};
        }
        runtime.hw.fs.num_samples = p.num_samples;
        if (p.num_samples > 1) { // an exported sample mask goes out as it is: the DB spreads it (DB_EQAA)
            runtime.hw.fs.msaa_num_samples = 4;
            runtime.hw.fs.mask_export_num_samples = 4;
        }
        runtime.hw.fs.depth_before_shader = p.depth_before_shader != 0;
        runtime.hw.fs.front_face_all_bits = p.front_face_all_bits != 0;
        runtime.hw.fs.z_export_format = AmdGpu::ShaderExportFormat(z_export_format);
        runtime.hw.fs.mrtz_mask = mrtz_mask & 0xf;
        stage_meta += fmt::format("depth_before_shader {} num_samples {}\n", p.depth_before_shader != 0,
                                  p.num_samples);
        // As shadPS4: every MRT's component swap, number class and conversion from its CB_COLORi_INFO, the
        // export format from SPI_SHADER_COL_FORMAT (no blend self-scale: the replay refuses MIN/MAX blends
        // with factors; no dual-source blending).
        if (cb_info.empty()) cb_info = {cb0_info};
        if (cb_info.size() > 8) Die("--cb-info: at most 8 targets");
        cb_info.resize(8, 0);
        cb0_info = cb_info[0];
        for (u32 t = 0; t < 8; t++) {
            AmdGpu::ColorBuffer cb{};
            cb.info.raw = cb_info[t];
            runtime.hw.fs.color_buffers[t] = Shader::PsColorBuffer{
                .swizzle = cb.Swizzle().raw,
                .num_class = u16(AmdGpu::GetNumberClass(cb.GetNumberFmt())),
                .num_conversion = u16(cb.GetNumberConversion()),
                .export_format = u16(AmdGpu::ShaderExportFormat((col_format >> (4 * t)) & 0xf)),
                .blend_self_scale = 0,
                .needs_unorm_fixup = 0,
            };
        }
        stage_meta += fmt::format("ps_input {:#x}\ninterp {}\ncb0_info {:#x}\ncol_format {:#x}\ncb_info", ps_input,
                                  interp, cb0_info, col_format);
        for (u32 t = 0; t < 8; t++) stage_meta += fmt::format(" {:#x}", cb_info[t]);
        stage_meta += "\n";
        stage_meta += "ps_input_cntl";
        for (u32 i = 0; i < interp; i++) {
            stage_meta += fmt::format(" {:#x}", ps_input_cntl.empty() ? i : ps_input_cntl[i]);
        }
        stage_meta += "\n";
        for (u32 t = 0; t < 8; t++) S.cb_info[t] = cb_info[t];
    }

    S.wg = wg;
    S.tgid = tgid;
    S.profile = Gfx1013Profile();
    S.start = Shader::Backend::Bindings{.unified = binding_base[0], .buffer = binding_base[1]};
    return sp;
}

std::unique_ptr<StageProgram> StageProgram::Compile(const Gcn2SpvParams& p, const StageProgram* again) {
    // What earlier variants of this program sample as volumes stays one (bcps_fixes.py, 28): the variants grow into one instead of being one for each mixture.
    const auto note = [](const Shader::InfoPersistent& i) {
        for (const auto& im : i.images) {
            if (im.as_volume && std::ranges::find(Shader::bcps_volumes, im.sharp_fetch) == Shader::bcps_volumes.end()) Shader::bcps_volumes.push_back(im.sharp_fetch);
        }
    };
    Shader::bcps_volumes.clear();
    if (again) note(again->d->info);
    else if (SpvCache::on) {
        for (const auto& blob : SpvCache::Find(SpvCache::KeyOf(p))) {
            if (blob->size() < sizeof(Shader::InfoPersistent)) continue;
            static thread_local std::vector<u64> room((sizeof(Shader::InfoPersistent) + 7) / 8);
            std::memcpy(room.data(), blob->data(), sizeof(Shader::InfoPersistent));
            note(*reinterpret_cast<const Shader::InfoPersistent*>(room.data()));
        }
    }
    auto sp = Prepare(p);
    auto& S = *sp->d;
    const auto& code = S.code;
    auto& info = S.info;
    auto& runtime = S.runtime;
    std::string& stage_meta = S.stage_meta;
    const Shader::SwStage sw_stage = info.sw_stage;
    const Shader::Profile& profile = S.profile;
    Shader::Pools pools;
    // The recompiler's lists have a fixed length: too many resources throw what is not an Error.
    const auto program = [&] {
        try {
            return Shader::TranslateProgram(code, pools, info, runtime, profile);
        } catch (const Error&) {
            throw;
        } catch (const std::exception& e) {
            throw Error(std::string("recompiler: ") + e.what());
        }
    }();
    // TessellationPreprocess reads the TessConstants V# from guest memory and fills the parsed
    // fields during TranslateProgram; record what was actually found for the replay/state layer.
    if (sw_stage == Shader::SwStage::TessellationControl || sw_stage == Shader::SwStage::TessellationEval) {
        Shader::TessellationDataConstantBuffer tc{};
        info.ReadTessConstantBuffer(tc);
        S.has_tess_consts = true;
        S.tess_raw.resize(sizeof(tc));
        std::memcpy(S.tess_raw.data(), &tc, sizeof(tc));
        S.tess_ls_stride = tc.ls_stride;
        stage_meta += fmt::format("tess_constants ls_stride {} hs_cp_stride {} num_patches {} hs_output_base {} "
                                  "patch_const_size {} patch_const_base {} patch_output_size {} "
                                  "off_chip_threshold {} first_edge_index {} dword_off {} ptr_base {}\n",
                                  tc.ls_stride, tc.hs_cp_stride, tc.num_patches, tc.hs_output_base,
                                  tc.patch_const_size, tc.patch_const_base, tc.patch_output_size,
                                  tc.off_chip_tessellation_factor_threshold, tc.first_edge_tess_factor_index,
                                  info.tess_consts_dword_offset, u32(info.tess_consts_ptr_base));
    }
    if (static const char* const say = std::getenv("BCPS_SHC_ZERO_CONST"); say && *say == '1') { // constants whose address we cannot tell
        std::string what;
        unsigned n = 0, all = 0;
        for (Shader::IR::Block* const block : program.post_order_blocks) {
            for (Shader::IR::Inst& inst : block->Instructions()) {
                if (inst.GetOpcode() != Shader::IR::Opcode::ReadConst || !inst.HasUses()) continue;
                all++;
                if (inst.Flags<u32>()) continue;
                const auto name = [](const Shader::IR::Value& v) { return v.IsImmediate() ? std::string("imm") : std::string(Shader::IR::NameOf(v.Inst()->GetOpcode())); };
                auto* const base = inst.Arg(0).Inst();
                if (n++ < 6) what += " " + name(base->Arg(0)) + "+" + name(inst.Arg(1));
            }
        }
        u32 hash = 0;
        if (p.code.size() > 2 && p.code[0] == 0xBEEB03FFu) std::memcpy(&hash, reinterpret_cast<const u8*>(p.code.data() + (size_t(p.code[1]) + 1) * 2) + 16, 4);
        if (n) fprintf(stderr, "SHC-ZERO-CONST %s %08x: %u of %u constants:%s\n", p.stage.c_str(), hash, n, all, what.c_str());
    }
    if (const u32 one = p.vs_out_cntl >> 26; one && sw_stage != Shader::SwStage::Fragment) {
        KeepOneLayer(program, one - 1);
    }
    Shader::Backend::Bindings binding = S.start;
    S.spv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime, program, binding);
    S.end = binding;
    S.srt_program = Ps4Proto::g_srt_program;
    S.srt_flat_dw = Ps4Proto::g_srt_flat_dw;
    S.srt_ops.resize(S.srt_program.size());
    {
        uint32_t nops = 0;
        const char* derr = nullptr;
        if (!SrtDecode(S.srt_program.data(), uint32_t(S.srt_program.size()), S.srt_ops.data(), &nops, &derr)) {
            Die(std::string("SRT walker: ") + (derr ? derr : "malformed program"));
        }
        S.srt_ops.resize(nops);
    }
    // info.fmasks: the recompiler has put "every sample is its own fragment" in place of these reads, and so lie ours.
    // shadPS4's GetProgram: the specialization of the first module, from the compile's own resources.
    info.RefreshFlatBuf();
    if (!Ps4Proto::g_srt_error.empty()) {
        Die("SRT walker: " + Ps4Proto::g_srt_error);
    }
    S.spec = std::make_unique<Shader::StageSpecialization>(info, runtime, profile, S.start);
    S.failed_reads = Ps4Proto::g_srt_failed_reads;
    S.has_ud = true;
    S.last_match = true;
    S.rebind_flat = info.flattened_ud_buf;
    S.rebind_flat_valid = true;
    S.rebind_match = true;
    // BCPS_SHC_DUMP=DIR: the game's code, the SPIR-V and the resources of every stage compiled here, under the hash that the lists
    // of draws show. BCPS_SHC_PATCH=DIR: HASH-STAGE-WORDS-SUM.spv there is taken instead of ours (night-tools probe.py makes one that
    // shows a value from the middle of the shader); without the cache of finished shaders (BCPS_NATIVE_SPV_CACHE=0).
    static const char* const dump_dir = std::getenv("BCPS_SHC_DUMP");
    static const char* const patch_dir = std::getenv("BCPS_SHC_PATCH");
    if ((dump_dir && *dump_dir) || (patch_dir && *patch_dir)) {
        const u32 id = p.name ? p.name : u32(reinterpret_cast<uintptr_t>(p.code.data()));
        u64 sum = 0xcbf29ce484222325ull; // variants of a shader may be as long and differ in the binding numbers alone: with the wrong
        for (const u32 w : S.spv) sum = (sum ^ w) * 0x100000001b3ull; // one the GPU reads past its table and hangs (27 Dec 2026)
        const std::string which = fmt::format("{:08x}-{}-{}-{:08x}.spv", id, p.stage, S.spv.size(), u32(sum ^ sum >> 32));
        if (dump_dir && *dump_dir) {
            const std::string at = fmt::format("{}/{:08x}-{}", dump_dir, id, p.stage);
            const auto put = [&](const std::string& ext, const void* data, size_t n) {
                if (FILE* f = std::fopen((at + ext).c_str(), "wb")) std::fwrite(data, 1, n, f), std::fclose(f);
            };
            put(".bin", code.data(), code.size() * 4);
            if (FILE* f = std::fopen(fmt::format("{}/{}", dump_dir, which).c_str(), "wb")) std::fwrite(S.spv.data(), 4, S.spv.size(), f), std::fclose(f);
            put(".txt", stage_meta.data(), stage_meta.size());
        }
        if (patch_dir && *patch_dir) {
            if (FILE* f = std::fopen(fmt::format("{}/{}", patch_dir, which).c_str(), "rb")) {
                std::fseek(f, 0, SEEK_END);
                S.spv.resize(size_t(std::ftell(f)) / 4);
                std::rewind(f);
                const size_t n = std::fread(S.spv.data(), 4, S.spv.size(), f);
                std::fclose(f);
                fprintf(stderr, "SHC-PATCH %08x-%s: %zu words of %zu\n", id, p.stage.c_str(), n, S.spv.size());
            }
        }
    }
    // BCPS_SHC_KINDS=WORDS: of each program with at least so many words, the textures that are not 3D ones: why has it so many variants?
    if (static const char* const say = std::getenv("BCPS_SHC_KINDS"); say && *say && code.size() >= size_t(std::atoi(say))) {
        std::string what;
        for (size_t i = 0; i < info.images.size(); i++) {
            const AmdGpu::Image im = info.images[i].GetSharp(info);
            u32 w[8];
            std::memcpy(w, &im, sizeof(w));
            if (im.GetType() != AmdGpu::ImageType::Color3D || !im.base_address) {
                what += fmt::format(" {}:t{} {}x{}x{} {:08x}.{:08x}.{:08x}.{:08x}.{:08x}.{:08x}", i, u32(im.GetType()), im.width + 1, im.height + 1, im.depth + 1, w[0], w[1], w[2], w[3], w[4], w[5]);
            }
        }
        fprintf(stderr, "SHC-KINDS %08x %s %zu words, %zu textures:%s\n", p.name, p.stage.c_str(), code.size(), info.images.size(), what.c_str());
    }
    if (!again && SpvCache::on) SpvCache::Add(SpvCache::KeyOf(p), Pack(S));
    return sp;
}

std::array<u64, 2> StageProgram::CacheKey(const Gcn2SpvParams& p) { return SpvCache::KeyOf(p); }
std::unique_ptr<StageProgram> StageProgram::Cached(const Gcn2SpvParams& p, std::span<const u32> flat) {
    if (!SpvCache::on) return nullptr;
    const auto list = SpvCache::Find(SpvCache::KeyOf(p));
    for (const auto& blob : list) {
        auto sp = Prepare(p);
        auto& S = *sp->d;
        if (!Unpack(*blob, S)) continue;
        try {
            if (!sp->Rebind(p.ud, flat)) continue;
        } catch (const Error&) {
            continue;
        }
        // What a compile reads beside the descriptors: the fetch shader and the tessellation constants.
        if (S.info.has_fetch_shader) {
            Shader::Gcn::FetchShaderData fd{};
            if (!Shader::Gcn::ParseFetchShader(S.info, fd) || !(fd == S.spec->fetch_shader_data)) continue;
        }
        if (S.has_tess_consts) {
            Shader::TessellationDataConstantBuffer tc{};
            S.info.ReadTessConstantBuffer(tc);
            if (S.tess_raw.size() != sizeof(tc) || std::memcmp(S.tess_raw.data(), &tc, sizeof(tc))) continue;
        }
        return sp;
    }
    return nullptr;
}

void StageProgram::SetCache(const std::string& dir) {
    std::lock_guard lk(SpvCache::mu);
    SpvCache::map.clear();
    SpvCache::on = !dir.empty();
    if (dir.empty()) return;
    SpvCache::dir = dir + "/spv-" BCPS_SPV_SOURCES;
    std::error_code ec;
    std::filesystem::create_directories(SpvCache::dir, ec);
    // Results of another recompiler are never used again.
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.starts_with("spv-") && name != "spv-" BCPS_SPV_SOURCES && e.is_directory(ec)) {
            std::filesystem::remove_all(e.path(), ec);
        }
    }
    if (const char* e = std::getenv("BCPS_NATIVE_CACHE_AHEAD"); !e || *e != '0') std::thread(SpvCache::Preload, SpvCache::dir, dir).detach();
}

std::string StageProgram::Difference(const StageProgram& o) const {
    const auto &a = *d, &b = *o.d;
    if (a.spv != b.spv) return "SPIR-V";
    if (BindingEnd() != o.BindingEnd()) return "binding end";
    if (a.srt_program != b.srt_program || a.srt_flat_dw != b.srt_flat_dw) return "SRT program";
    if (TessLsStride() != o.TessLsStride()) return "LS stride";
    const auto fa = Flat(), fb = o.Flat();
    if (fa.size() != fb.size()) return "flat size";
    if (!std::equal(fa.begin(), fa.end(), fb.begin())) return {};
    const std::string ma = Meta(), mb = o.Meta();
    if (ma == mb) return {};
    size_t at = 0; // the first line that differs
    while (at < ma.size() && at < mb.size() && ma[at] == mb[at]) at++;
    const size_t from = at ? ma.rfind('\n', at - 1) + 1 : 0;
    return "meta: " + ma.substr(from, std::min<size_t>(ma.find('\n', at), from + 160) - from) + " | " + mb.substr(from, std::min<size_t>(mb.find('\n', at), from + 160) - from);
}

static int RbProfOn() {
    static int v = -1;
    if (v < 0) v = std::getenv("BCPS_REBIND_PROF") && *std::getenv("BCPS_REBIND_PROF") == '1';
    return v;
}
static uint64_t g_rb_prof_calls, g_rb_prof_ops, g_rb_prof_ns;
static inline uint64_t RbNowNs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
bool StageProgram::Rebind(std::span<const u32> ud, std::span<const u32> given) {
    auto& S = *d;
    const int rbprof = RbProfOn();
    const uint64_t rbt0 = rbprof ? RbNowNs() : 0;
    if (ud.size() > S.user_data.size()) {
        Die("too many user data registers");
    }
    // The user data alone does not determine the resources: the SRT walk reads the descriptor table
    // through guest pointers in the user data, and the game rewrites that table between draws with the
    // same user data. Validate a cached walk by re-reading the same 4/8-byte guest words it read last
    // time; only when all those values still match can the flat buffer be reused without re-running the
    // walker.
    // Most often nothing has changed: seen by one look at the caller's words, nothing is copied.
    if (constexpr size_t head = std::tuple_size_v<decltype(S.user_data)>;
        S.has_ud && !given.empty() && S.rebind_flat_valid && given.size() == S.rebind_flat.size() && given.size() >= head &&
        S.num_user_data == ud.size() && std::memcmp(S.user_data.data(), ud.data(), ud.size_bytes()) == 0 &&
        std::memcmp(S.rebind_flat.data() + head, given.data() + head, (given.size() - head) * sizeof(u32)) == 0) {
        S.failed_reads = 0;
        Ps4Proto::g_srt_failed_reads = 0;
        return S.last_match = S.rebind_match;
    }
    S.has_ud = false;
    S.user_data.fill(0);
    std::copy(ud.begin(), ud.end(), S.user_data.begin());
    S.num_user_data = u32(ud.size());
    // Same as Info::RefreshFlatBuf, but with the program decoded once at Compile: no per-draw global
    // program copy, operand bounds checks, or shadPS4 walker indirection.
    auto& flatv = S.info.flattened_ud_buf;
    flatv.resize(S.info.srt_info.flattened_bufsize_dw);
    const bool use_given = !given.empty() && given.size() == flatv.size();
    if (use_given) std::memcpy(flatv.data(), given.data(), given.size_bytes());
    std::memcpy(flatv.data(), S.user_data.data(), sizeof(S.user_data));
    SrtResult rr = {0, nullptr};
    if (!use_given && !S.srt_ops.empty()) {
        rr = SrtRunDecoded(S.srt_ops.data(), uint32_t(S.srt_ops.size()), S.user_data.data(), flatv.data(),
                           S.srt_flat_dw, FastReadGuest, nullptr);
    }
    if (rbprof) {
        const uint64_t rbt1 = RbNowNs();
        g_rb_prof_ns += rbt1 - rbt0;
        g_rb_prof_calls++;
        g_rb_prof_ops += S.srt_ops.size();
        if ((g_rb_prof_calls % 5000) == 0) {
            fprintf(stderr, "REBIND-PROF calls=%llu ms=%.1f ops=%llu reads=%llu bytes=%llu\n",
                    (unsigned long long)g_rb_prof_calls, g_rb_prof_ns / 1e6,
                    (unsigned long long)g_rb_prof_ops, (unsigned long long)g_rb_prof_reads,
                    (unsigned long long)g_rb_prof_bytes);
            g_rb_prof_calls = g_rb_prof_ops = g_rb_prof_reads = g_rb_prof_bytes = g_rb_prof_ns = 0;
        }
    }
    S.failed_reads = rr.failed_reads;
    Ps4Proto::g_srt_failed_reads = rr.failed_reads;
    if (rr.error) {
        Die(std::string("SRT walker: ") + rr.error);
    }
    const auto& flat = S.info.flattened_ud_buf;
    bool match;
    if (S.rebind_flat_valid && S.rebind_flat.size() == flat.size() &&
        (flat.empty() || std::memcmp(S.rebind_flat.data(), flat.data(), flat.size() * sizeof(u32)) == 0)) {
        // The walked flat buffer is unchanged, so every descriptor specialization derived from it is
        // unchanged too: reuse the result of the previous comparison instead of re-deriving each one.
        match = S.rebind_match;
    } else {
        match = MatchesSpecialization(S.info, *S.spec, S.runtime);
        S.rebind_flat = flat;
        S.rebind_flat_valid = true;
        S.rebind_match = match;
        S.flat_ver++;
    }
    S.has_ud = true;
    S.last_match = match;
    return match;
}

const std::vector<u32>& StageProgram::Spv() const {
    return d->spv;
}

u32 StageProgram::FailedReads() const {
    return d->failed_reads;
}

std::string StageProgram::Summary() const {
    const auto& info = d->info;
    return fmt::format("{} buffers, {} images, {} samplers", info.buffers.size(), info.images.size(),
                       info.samplers.size());
}

std::span<const u32> StageProgram::Flat() const {
    return d->info.flattened_ud_buf;
}

u32 StageProgram::TessLsStride() const {
    return d->has_tess_consts ? d->tess_ls_stride : 128;
}

std::pair<u32, u32> StageProgram::BindingEnd() const {
    return {d->end.unified, d->end.buffer};
}

// 128 KB for each shader, nine tenths of it empty places of the recompiler's fixed lists; a big game has 13000 of them: 1.6 GB
// (Horizon). Each lies on pages of its own that are zero already, so what nobody writes takes no memory.
void* StageProgram::Data::operator new(size_t n) {
    std::lock_guard lk{pages_lock};
    if (!pages_free.empty()) {
        void* const p = pages_free.back();
        pages_free.pop_back();
        return p;
    }
    const size_t one = (n + 4095) & ~size_t(4095);
    if (pages_left < one) {
        const size_t many = one * 512;
        void* const m = mmap(nullptr, many, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) {
            throw std::bad_alloc{};
        }
        madvise(m, many, MADV_NOHUGEPAGE); // a big page would hold them all
        pages_at = static_cast<char*>(m);
        pages_left = many;
    }
    void* const p = pages_at;
    pages_at += one;
    pages_left -= one;
    return p;
}
void StageProgram::Data::operator delete(void* p, size_t n) {
    if (!p) {
        return;
    }
    madvise(p, (n + 4095) & ~size_t(4095), MADV_DONTNEED); // zero again for the next one
    std::lock_guard lk{pages_lock};
    pages_free.push_back(p);
}
StageProgram::StageProgram() : d(new Data) {} // not Data(): that would write the zeros
StageProgram::~StageProgram() = default;

std::string StageProgram::Meta() const {
    const auto& S = *d;
    const auto& info = S.info;
    const auto& user_data = S.user_data;
    const auto& wg = S.wg;
    const auto& tgid = S.tgid;
    const auto binding = S.end;
    const u32 num_user_data = S.num_user_data;

    std::string meta = S.stage_meta;
    meta += fmt::format("binding_end {} {}\n", binding.unified, binding.buffer);
    meta += fmt::format("num_user_data {}\n", num_user_data);
    meta += "user_data";
    for (u32 w : user_data) meta += fmt::format(" {:#x}", w);
    meta += "\n";
    meta += fmt::format("srt_flat_dw {}\n", info.srt_info.flattened_bufsize_dw);
    if (!S.srt_program.empty()) {
        meta += fmt::format("srt_program {}", S.srt_program.size());
        for (u32 w : S.srt_program) meta += fmt::format(" {}", w);
        meta += "\n";
    }
    meta += fmt::format("workgroup {} {} {}\n", wg[0], wg[1], wg[2]);
    meta += fmt::format("tgid {} {} {}\n", tgid[0], tgid[1], tgid[2]);
    u32 unified = S.start.unified;
    for (const auto& desc : info.buffers) {
        const AmdGpu::Buffer sharp = desc.GetSharp(info);
        u32 dw[4];
        std::memcpy(dw, &sharp, sizeof(dw));
        meta += fmt::format("binding {} type {} written {} formatted {} sharp {:#010x} {:#010x} {:#010x} {:#010x}\n",
                            unified++, BufferTypeName(desc.buffer_type), desc.is_written ? 1 : 0,
                            desc.is_formatted ? 1 : 0, dw[0], dw[1], dw[2], dw[3]);
        if (!desc.IsSpecial()) {
            meta += fmt::format("fetch {} post {} {:#x} {} r128 0 {}\n", unified - 1, int(desc.post_op),
                                desc.post_op_dw1_mask, desc.post_op_dw2_shift, FetchDesc(desc.sharp_fetch));
        }
    }
    // Unified numbering continues as the SPIR-V emitter assigns it: images, then samplers.
    // The sharps are final (shadPS4's post-ops such as cube -> 2D array already applied).
    for (const auto& desc : info.images) {
        const AmdGpu::Image sharp = desc.GetSharp(info);
        u32 dw[8];
        static_assert(sizeof(sharp) == sizeof(dw));
        std::memcpy(dw, &sharp, sizeof(dw));
        if (desc.table_num) { // not for ps4_draw
            meta += fmt::format("binding {} type imagetable written {} entries {}\n", unified++, desc.is_written ? 1 : 0,
                                desc.table_num);
            continue;
        }
        const u32 nb = desc.NumBindings(info);
        for (u32 bi = 0; bi < nb; bi++) {
            const u32 slot = unified++;
            const bool single = desc.mip_fallback_mode != Shader::MipStorageFallbackMode::None;
            u32 mip = 0;
            if (desc.mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex) {
                mip = sharp.base_level + desc.constant_mip_index;
            } else if (desc.mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex) {
                mip = sharp.base_level + bi;
            }
            meta += fmt::format("binding {} type image written {} array {} depth {} atomic {} sharp", slot,
                                desc.is_written ? 1 : 0, desc.is_array ? 1 : 0, desc.is_depth ? 1 : 0,
                                desc.is_atomic ? 1 : 0);
            for (u32 w : dw) meta += fmt::format(" {:#010x}", w);
            if (single) meta += fmt::format(" mip {}", mip);
            meta += "\n";
            meta += fmt::format("fetch {} post {} {:#x} 0 r128 {} {}\n", slot, int(desc.post_op),
                                desc.post_op_dw1_mask, desc.is_r128 ? 1 : 0, FetchDesc(desc.sharp_fetch));
            meta += fmt::format("tiling {} {}\n", slot, TilingDesc(sharp));
        }
    }
    for (const auto& desc : info.samplers) {
        const AmdGpu::Sampler sharp = desc.GetSharp(info);
        u32 dw[4];
        static_assert(sizeof(sharp) == sizeof(dw));
        std::memcpy(dw, &sharp, sizeof(dw));
        meta += fmt::format("binding {} type sampler sharp {:#010x} {:#010x} {:#010x} {:#010x}\n", unified++, dw[0],
                            dw[1], dw[2], dw[3]);
        meta += fmt::format("fetch {} post {} {} 0 r128 0 {}\n", unified - 1, int(desc.post_op),
                            desc.post_op_tsharp_dw3_off, FetchDesc(desc.sharp_fetch));
    }
    return meta;
}

bool StageProgram::UpdateMeta() const {
    auto& S = *d;
    const auto& info = S.info;
    const auto& flat = info.flattened_ud_buf;
    if (S.meta_cached && S.meta_ver == S.flat_ver) return true;
    const auto Elements = [&](P4gMetaBind* b, const auto& desc) { // which of the buffer's elements this draw can read
        b->by = desc.by_at < 0 || size_t(desc.by_at) < flat.size() ? desc.by : 4;
        b->reach = desc.reach;
        b->add = desc.by_at >= 0 && b->by != 4 ? flat[desc.by_at] : 0;
    };
    // From draw to draw the bindings are the same ones with other addresses: only the descriptors' words are written then,
    // not 400 bytes for each binding. Anything else (another size or format of a picture, lists of pictures) takes the long way.
    const auto again = [&] {
        P4gMeta& m = S.meta_cache;
        if (!S.meta_cached || !S.meta_plain || m.num_user_data != S.num_user_data) return false;
        P4gMetaBind* b = m.bind;
        for (const auto& desc : info.buffers) {
            const AmdGpu::Buffer sharp = desc.GetSharp(info);
            std::memcpy(b->words, &sharp, 16);
            Elements(b++, desc);
        }
        for (size_t di = 0; di < info.images.size(); di++) {
            const AmdGpu::Image sharp = info.images[di].GetSharp(info);
            u32 dw[8];
            std::memcpy(dw, &sharp, sizeof(dw));
            const u32 key[6] = {dw[1] & ~0x3fu, dw[2], dw[3], dw[4], dw[5], dw[6]};
            const auto& ce = S.meta_img_cache[di];
            if (std::memcmp(ce.key, key, sizeof(key)) != 0) return false;
            if (ce.null) {
                const AmdGpu::Image none = AmdGpu::Image::Null(info.images[di].is_depth);
                std::memcpy(dw, &none, sizeof(dw));
            }
            for (u32 n = ce.nbind; n; n--) std::memcpy((b++)->words, dw, sizeof(dw));
        }
        for (const auto& desc : info.samplers) {
            const AmdGpu::Sampler sharp = desc.GetSharp(info);
            std::memcpy((b++)->words, &sharp, 16);
        }
        for (u32 i = 0; i < 16; i++) m.user_data[i] = S.user_data[i];
        for (u32 i = 0; i < 8; i++) m.cb_info[i] = S.cb_info[i];
        return true;
    };
    if (again()) {
        S.meta_ver = S.flat_ver;
        S.meta_ud = S.user_data;
        S.meta_nud = S.num_user_data;
        return true;
    }
    S.meta_cached = false;
    S.meta_plain = true;
    S.meta_layout++;
    for (const auto& t : S.meta_tabs) t->touched = TexTables::Now();
    S.meta_tabs.clear();
    P4gMeta* m = &S.meta_cache;
    m->num_user_data = S.num_user_data;
    m->n_user_data_tokens = 16; // Meta() prints the whole 16-word array
    for (u32 i = 0; i < 16; i++) m->user_data[i] = S.user_data[i];
    for (u32 i = 0; i < 8; i++) m->cb_info[i] = S.cb_info[i];
    m->nbind = 0;
    u32 unified = S.start.unified;
    auto add = [&](u32 type, u32 written, const u32* dw, u32 n) -> P4gMetaBind* {
        if (m->nbind == P4G_META_MAX_BIND) return nullptr;
        P4gMetaBind& b = m->bind[m->nbind++];
        b.index = unified++;
        b.type = type;
        b.written = written;
        b.has_sharp = true;
        b.has_written = false;
        b.has_tiling = false;
        b.has_size = false;
        b.mip = 0;
        b.single_mip = 0;
        b.by = 0;
        b.navail = n;
        b.tab = nullptr;
        for (u32 k = 0; k < 8; k++) b.words[k] = k < n ? dw[k] : 0;
        return &b;
    };
    for (const auto& desc : info.buffers) {
        const AmdGpu::Buffer sharp = desc.GetSharp(info);
        u32 dw[4];
        std::memcpy(dw, &sharp, sizeof(dw));
        u32 type = P4G_BIND_GUEST;
        switch (desc.buffer_type) {
        case Shader::BufferType::Guest: type = P4G_BIND_GUEST; break;
        case Shader::BufferType::Flatbuf: type = P4G_BIND_FLATBUF; break;
        case Shader::BufferType::BdaPagetable: type = P4G_BIND_BDA_PAGETABLE; break;
        case Shader::BufferType::FaultBuffer: type = P4G_BIND_FAULT_BUFFER; break;
        case Shader::BufferType::GdsBuffer: type = P4G_BIND_GDS; break;
        case Shader::BufferType::SharedMemory: type = P4G_BIND_SHARED_MEMORY; break;
        case Shader::BufferType::ClipPlanes: type = P4G_BIND_CLIP_PLANES; break;
        case Shader::BufferType::OrderedCountUtility: type = P4G_BIND_ORDERED_COUNT; break;
        }
        static const bool null_note = std::getenv("BCPS_SHC_NULL_BUFFERS") != nullptr;
        if (null_note && type == P4G_BIND_GUEST && (!dw[2] || !sharp.base_address)) { // why a shader gets an empty buffer
            u32 raw[4]{};
            const auto& f = desc.sharp_fetch;
            const bool got = f.Fetch(info.flattened_ud_buf.data(), reinterpret_cast<AmdGpu::Buffer*>(raw));
            fprintf(stderr, "SHC-NULL-BUFFER %s %016llx buffer %u of %zu: fetch=%d summary=%d mask=%x at %u,%u,%u,%u imm %x,%x,%x,%x op=%d raw %08x %08x %08x %08x\n", S.stage_meta.c_str(), (unsigned long long)info.pgm_hash, unified,
                    info.buffers.size(), got, int(f.summary), f.load_mask, u32(f.offsets[0]), u32(f.offsets[1]), u32(f.offsets[2]), u32(f.offsets[3]), f.immediates[0], f.immediates[1], f.immediates[2], f.immediates[3], int(desc.post_op),
                    raw[0], raw[1], raw[2], raw[3]);
        }
        P4gMetaBind* b = add(type, desc.is_written ? 1 : 0, dw, 4);
        if (!b) return false;
        b->has_written = true;
        Elements(b, desc);
    }
    if (S.meta_img_cache.size() != info.images.size()) S.meta_img_cache.resize(info.images.size());
    for (size_t di = 0; di < info.images.size(); di++) {
        const auto& desc = info.images[di];
        const AmdGpu::Image sharp = desc.GetSharp(info);
        u32 dw[8];
        static_assert(sizeof(sharp) == sizeof(dw));
        std::memcpy(dw, &sharp, sizeof(dw));
        if (desc.table_num) {
            S.meta_plain = false;
            P4gMetaBind* b = add(P4G_BIND_IMAGE, desc.is_written ? 1 : 0, dw, 8);
            if (!b) return false;
            b->has_written = true;
            if (!desc.is_written) { // a list the shader writes to: left incomplete, the draw is refused
                S.meta_tabs.push_back(TexTables::Again(S.tab_memo, S.tab_next, u32(di), info, desc, sharp));
                b->tab = S.meta_tabs.back().get();
            }
            continue;
        }
        const u32 nb = desc.NumBindings(info);
        // Tiling depends on the image format/size/tile fields, not on word 0 (base address low 32) or the
        // base-address bits of word 1. Cache per image binding so a moving descriptor base still reuses
        // the expensive image-size computation.
        const u32 key[6] = {dw[1] & ~0x3fu, dw[2], dw[3], dw[4], dw[5], dw[6]};
        auto& ce = S.meta_img_cache[di];
        if (!ce.valid || std::memcmp(ce.key, key, sizeof(key)) != 0) {
            ce.valid = true;
            std::memcpy(ce.key, key, sizeof(key));
            ce.has_tiling = TilingStruct(sharp, &ce.tiling);
            ce.has_size = TilingSize(sharp, &ce.size);
            if (static const char* const big = getenv("BCPS_BIG_TEXTURE_DIR"); big && ce.size > 24u << 20) { // whose is it? The shader's code goes there
                static std::atomic<int> told{0};
                if (told++ < 24) {
                    std::string at;
                    for (u32 i = 0; i < 8; i++) at += fmt::format(" {}:{:x}", desc.sharp_fetch.load_mask >> i & 1 ? int(desc.sharp_fetch.offsets[i]) : -1, desc.sharp_fetch.immediates[i]);
                    fprintf(stderr, "SHC-BIG-TEXTURE %016llx image %zu (%u MB) r128 %d array %d written %d fetch %d%s: %08x %08x %08x %08x %08x %08x %08x %08x\n", (unsigned long long)info.pgm_hash, di, u32(ce.size >> 20), desc.is_r128,
                            desc.is_array, desc.is_written, int(desc.sharp_fetch.summary), at.c_str(), dw[0], dw[1], dw[2], dw[3], dw[4], dw[5], dw[6], dw[7]);
                    if (FILE* f = fopen(fmt::format("{}/{:016x}.bin", big, info.pgm_hash).c_str(), "wb")) {
                        fwrite(S.code.data(), 4, S.code.size(), f);
                        fclose(f);
                    }
                }
            }
            // Words that describe no picture, in a slot the shader need not even read: as for an invalid T#, an empty one takes its
            // place and reads as zero. The console draws such a draw too; it was left out here.
            ce.null = !desc.is_written && !(ce.has_tiling && ce.has_size);
            if (ce.null) {
                static std::atomic<int> told{0};
                if (told < 20 && told++ < 20)
                    fprintf(stderr, "SHC-NO-LAYOUT %016llx image %u: %08x %08x %08x %08x %08x %08x %08x %08x\n", (unsigned long long)info.pgm_hash,
                            unified, dw[0], dw[1], dw[2], dw[3], dw[4], dw[5], dw[6], dw[7]);
                const AmdGpu::Image none = AmdGpu::Image::Null(desc.is_depth);
                ce.has_tiling = TilingStruct(none, &ce.tiling);
                ce.has_size = TilingSize(none, &ce.size);
            }
        }
        if (ce.null) {
            const AmdGpu::Image none = AmdGpu::Image::Null(desc.is_depth);
            std::memcpy(dw, &none, sizeof(dw));
        }
        ce.nbind = nb;
        for (u32 bi = 0; bi < nb; bi++) {
            P4gMetaBind* b = add(P4G_BIND_IMAGE, desc.is_written ? 1 : 0, dw, 8);
            if (!b) return false;
            b->has_written = true;
            b->has_tiling = ce.has_tiling;
            b->tiling = ce.tiling;
            b->has_size = ce.has_size;
            b->tiling_size = ce.size;
            if (desc.mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex) {
                b->single_mip = 1;
                b->mip = sharp.base_level + desc.constant_mip_index;
            } else if (desc.mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex) {
                b->single_mip = 1;
                b->mip = sharp.base_level + bi;
            }
        }
    }
    for (const auto& desc : info.samplers) {
        const AmdGpu::Sampler sharp = desc.GetSharp(info);
        u32 dw[4];
        static_assert(sizeof(sharp) == sizeof(dw));
        std::memcpy(dw, &sharp, sizeof(dw));
        if (!add(P4G_BIND_SAMPLER, 0, dw, 4)) return false;
    }
    S.meta_ver = S.flat_ver;
    S.meta_ud = S.user_data;
    S.meta_nud = S.num_user_data;
    S.meta_cached = true;
    return true;
}

bool StageProgram::FillMeta(P4gMeta* m) const {
    if (!UpdateMeta()) return false;
    // The struct has room for 96 bindings, 40 KB; four stages of a tessellated draw copied it all every time.
    std::memcpy(static_cast<void*>(m), &d->meta_cache, offsetof(P4gMeta, bind) + size_t(d->meta_cache.nbind) * sizeof(m->bind[0]));
    return true;
}

const P4gMeta* StageProgram::MetaCache() const { return &d->meta_cache; }
void StageProgram::ForgetMeta() const { d->meta_cached = false; }
u64 StageProgram::FlatVer() const { return d->flat_ver; }
u64 StageProgram::MetaLayout() const { return d->meta_layout; }

Gcn2SpvResult Gcn2SpvCore(const Gcn2SpvParams& p) {
    const auto sp = StageProgram::Compile(p);
    Gcn2SpvResult r;
    r.spv = sp->Spv();
    r.meta = sp->Meta();
    r.summary = sp->Summary();
    r.failed_reads = sp->FailedReads();
    return r;
}


} // namespace Ps4Proto
