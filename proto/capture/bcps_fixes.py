#!/usr/bin/env python3
"""General fixes of the recompiler and the console's system.  Called by apply.sh; argument: shadPS4 source folder.

1. ds_append / ds_consume.  The console runs them once for a whole wave: the counter moves by the
   number of live lanes and every lane gets the same old value; the shader then adds its own rank
   (v_mbcnt).  shadPS4 moves the counter once per lane and tries to take the rank out of the shader
   by matching code patterns.  With a branch in between (append under s_cbranch_execz, Until Dawn's
   hair and wool) nothing matches, the rank is added twice, and lanes of different waves share a
   list cell: bright random dots.  Here the value itself is made what the console gives:
   own old value - rank (append), + rank (consume).  Then any shader code after it is right.
   The driver joins the per lane atomics to one per wave (nir_opt_uniform_atomics).

2. (The layer clears what a draw covers by itself.)

3. Tessellation without new control points.  Such a hull shader leaves the vertices where the vertex
   (LS) stage put them: output base 0, same stride.  shadPS4 took that for granted only with one
   thread per patch.  Until Dawn runs a thread per control point and works in the first one ("if
   InvocationId < 1"): the vertices were not passed on and the tessellation factors were written over
   the positions, so nothing tessellated was seen (the knitted hat).

4. BCCS_FPS_CAP=10..360: the user's limit of frames per second. A flip that comes too early stays in the queue
   and the game waits for it as for a slow display. The vblanks keep their rate, so a game that counts them
   runs at its own speed. Flips are shown at vblanks only: 45 at 60 Hz is three vblanks of four.

5. A pixel shader may move its barycentrics to other registers before it interpolates. shadPS4 knows only the registers
   they arrive in and gave the shader up (Until Dawn). An unknown register now interpolates the way the shader's first
   barycentric does.

6. Image atomics of 64 bits (DMASK 3, compare and swap 15). shadPS4 made 32 bit ones of them, on a picture of 64 bit texels:
   half of the value was lost, and on the BC-250 the texture unit then writes to addresses outside the picture and the
   board stops for good (God of War, light collected in a volume). They are 64 bit atomics on an r64ui view now, and an
   atomic whose size is not that of the picture's texels is left out: nothing sensible can come of it.

14. V_MOVRELS (a register read by a computed number) picks by the bits of the number among the registers it can really mean.

16. Console instructions the recompiler does not know (native/bcps_extra.h), and wrong ones: V_CMP_CLASS looked at a part of its
   mask only and gave the shader up at others; DS_MIN_F32 / DS_MAX_F32 wrote a register they do not write; an exchange in an
   array picture went to the wrong slice; V_MAD_U64_U32 put its carry in VCC whatever register it names. Atomics of 64 bits in
   buffers were add, min and max only, and shared memory had no exchange.

17. The mouse is a finger on the touch pad, so that Steam Input can give one to any pad (native/bcps_pad_sdl.h).

29. "Is the cable in?" is answered with yes, nobody is signed in to PSN, and the console's own windows about PSN and the network are over at once.
   No connection is made: names are not looked up, HTTP fails as before.

30. The notice over the game about the console's own fonts is a line in the log.

15. A descriptor that cannot be a picture or buffer (left-overs in places the shader does not use) is an empty one.

For comparing: BCPS_FIX_OFF=1 in the environment leaves out the first.
"""
import pathlib
import sys

src = pathlib.Path(sys.argv[1]) / "src"


def edit(name, *pairs):
    path = src / name
    text = path.read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f"bcps_fixes: {name}: expected once, found {text.count(old)}: {old[:60]!r}")
        text = text.replace(old, new)
    path.write_text(text)


name = "shader_recompiler/ir/passes/resource_patching_pass.cpp"
text = (src / name).read_text()
begin = text.index("static std::pair<IR::Value, bool> IsMbcntWithExec(")
end = text.index("void PatchGlobalDataShareAccess(")
text = text[:begin] + """static bool BcpsFixOff(char n) {
    const char* off = std::getenv("BCPS_FIX_OFF");
    return off && std::strchr(off, n);
}

// Number of live lanes of the wave below this one.
static IR::U32 LiveLanesBelow(IR::IREmitter& ir, const IR::U1& exec) {
    const IR::Value mask = ir.UnpackUint2x32(ir.Ballot(exec));
    const IR::U32 low{ir.CompositeExtract(mask, 0)};
    const IR::U32 high{ir.CompositeExtract(mask, 1)};
    return ir.MaskedBitCount(low, ir.MaskedBitCount(high, ir.Imm32(0u), true), false);
}

""" + text[end:]
(src / name).write_text("#include <cstdlib>\n#include <cstring>\n" + text)
edit(name, ("""        RemoveAppendBufferLaneOffset(inst);
        const IR::Value replacement =
            inst.GetOpcode() == IR::Opcode::DataAppend
                ? ir.BufferAtomicIAdd(ir.Imm32(binding), inst.Arg(0), ir.Imm32(1u), {})
                : ir.BufferAtomicISub(ir.Imm32(binding), inst.Arg(0), ir.Imm32(1u), {});
""", """        const IR::U32 rank =
            BcpsFixOff('1') ? ir.Imm32(0u) : LiveLanesBelow(ir, IR::U1{inst.Arg(1)});
        const IR::Value replacement =
            inst.GetOpcode() == IR::Opcode::DataAppend
                ? ir.ISub(IR::U32{ir.BufferAtomicIAdd(ir.Imm32(binding), inst.Arg(0),
                                                      ir.Imm32(1u), {})},
                          rank)
                : ir.IAdd(IR::U32{ir.BufferAtomicISub(ir.Imm32(binding), inst.Arg(0),
                                                      ir.Imm32(1u), {})},
                          rank);
"""))


edit("shader_recompiler/runtime_info.h",
     ("return hs_output_base == 0 && ls_stride == hs_output_cp_stride && num_threads == 1;",
      "return hs_output_base == 0 && ls_stride == hs_output_cp_stride;"))

edit("core/libraries/videoout/video_out.cpp",
     ("    driver->GetPort(handle)->flip_rate = rate;\n", """    // The game's own limit: 0 is 60 frames per second, 1 is 30, 2 is 20.
    static s32 bcps_rate = 0;
    if (std::exchange(bcps_rate, rate) != rate) {
        LOG_WARNING(Lib_VideoOut, "the game limits itself to {} frames per second", 60 / (rate + 1));
        BcpsRate::asks = 60 / (rate + 1);
    }
    static const char* const bcps_unlock = std::getenv("BCCS_UNLOCK_FPS"); // the user's switch: 60 where the game asks for less
    driver->GetPort(handle)->flip_rate = bcps_unlock && *bcps_unlock == '1' ? 0 : rate;
"""), ('#include "common/assert.h"\n', '#include <cstdlib>\n#include "common/assert.h"\n#include "video_core/renderer_native/bcps_rate.h"\n'))

edit("core/libraries/videoout/driver.cpp",
     ('#include "common/assert.h"\n', '#include <cstdlib>\n#include "common/assert.h"\n#include "video_core/renderer_native/bcps_rate.h"\n#include "video_core/renderer_native/bcps_screen.h"\n'),
     ("void VideoOutDriver::PresentThread(std::stop_token token) {\n", """// The user's limit of frames per second: when the next flip may be shown.
struct BcpsFlipCap {
    using Clock = std::chrono::steady_clock;
    Clock::duration period{};
    Clock::time_point next{};

    BcpsFlipCap() {
        const char* v = std::getenv("BCCS_FPS_CAP");
        const long n = v ? std::strtol(v, nullptr, 10) : 0;
        if (n >= 10 && n <= 360) {
            period = Clock::duration(std::chrono::seconds(1)) / n;
        }
    }
    bool Due(std::chrono::nanoseconds vblank) const {
        return period.count() == 0 || BcpsRate::free || Clock::now() + vblank / 2 >= next;
    }
    void Shown() {
        const auto now = Clock::now();
        // The beat is kept from flip to flip; one a whole period late, or far early (nothing held it), starts a new one.
        next = now - next > period || next - now > period ? now + period : next + period;
    }
};
// Common::AccurateTimer, with ticks that can be moved: the console's screen follows the beats of the real one (bcps_screen_shift).
struct BcpsTimer {
    using Clock = std::chrono::high_resolution_clock;
    std::chrono::nanoseconds period;
    std::chrono::nanoseconds wait{};
    Clock::time_point start{};

    void Start() {
        const auto from = Clock::now();
        if (wait.count() > 0) {
            Common::AccurateSleep(wait, nullptr, false);
        }
        start = Clock::now();
        wait -= std::chrono::duration_cast<std::chrono::nanoseconds>(start - from);
    }
    void End() {
        wait += period - std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
        wait += std::chrono::nanoseconds(s64(bcps_screen_shift() * 1e6));
    }
    std::chrono::nanoseconds GetTotalWait() const {
        return wait;
    }
};

void VideoOutDriver::PresentThread(std::stop_token token) {
    BcpsFlipCap cap;
    BcpsRate::Start();
"""),
     ("    Common::AccurateTimer timer{vblank_period};\n", "    BcpsTimer timer{vblank_period};\n"),
     ("        if (vblank_status.count % (main_port.flip_rate + 1) == 0) {\n",
      "        if (vblank_status.count % (main_port.flip_rate + 1) == 0 && cap.Due(vblank_period)) {\n"),
     ("                Flip(request);\n                FRAME_END;\n",
      "                cap.Shown();\n                BcpsRate::Shown(vblank_status.count);\n                Flip(request);\n                FRAME_END;\n"))

# The command stream of a frame begins with a wait for the buffer that is on the screen. Its label came free when the next
# picture was shown, so everything the CPU does for a frame waited for the GPU to finish the one before: 6-8 ms of every
# frame in Until Dawn's dark corridor. On the PS4 only the GPU waits there. Here the GPU's work is in order anyway and the
# screen gets a copy: the buffer is free as soon as the picture that replaces it is on its way and the copy of its own is
# done. One picture ahead, no more. BCPS_VO_EARLY=0: as before.
edit("core/libraries/videoout/driver.h",
     ("    bool is_hdr = false;\n", "    bool is_hdr = false;\n    std::function<bool(s32)> bcps_release; // VideoOutDriver::BcpsRelease\n"),
     ("""    void WaitVoLabel(auto&& pred) {
        std::unique_lock lk{vo_mutex};
        vo_cv.wait(lk, pred);
    }
""", """    // Free ahead of time, if it may be.
    void BcpsRelease(const u64* label) const {
        if (*label && bcps_release) {
            bcps_release(s32(label - &buffer_labels[0]));
        }
    }

    void WaitVoLabel(const u64* label, auto&& pred) {
        BcpsRelease(label);
        std::unique_lock lk{vo_mutex};
        while (!vo_cv.wait_for(lk, std::chrono::microseconds(300), pred)) {
            lk.unlock();
            BcpsRelease(label);
            lk.lock();
        }
    }
"""),
     ("    void PresentThread(std::stop_token token);\n", "    void PresentThread(std::stop_token token);\n    bool BcpsRelease(VideoOutPort* port, s32 index);\n"),
     ("    std::queue<Request> requests;\n", """    std::queue<Request> requests;
    s32 bcps_coming = 0; // pictures in the queue or just being shown
    s32 bcps_last = -1;  // the buffer of the newest one
"""))
path = src / "core/libraries/videoout/driver.cpp"
path.write_text("#include <algorithm>\n#include <chrono>\n#include <cstdio>\n#include <iterator>\n" + path.read_text())
edit("core/libraries/videoout/driver.cpp",
     ("""    if (port->prev_index != -1) {
        port->buffer_labels[port->prev_index] = 0;
        port->SignalVoLabel();
    }
    // save to prev buf index
    port->prev_index = req.index;
}
""", """    {
        std::scoped_lock lock{mutex};
        if (port->prev_index != -1) {
            port->buffer_labels[port->prev_index] = 0;
        }
        // save to prev buf index
        port->prev_index = req.index;
        --bcps_coming;
    }
    port->SignalVoLabel();
}

bool VideoOutDriver::BcpsRelease(VideoOutPort* port, s32 index) {
    static const char* const off = std::getenv("BCPS_VO_EARLY");
    if (off && *off == '0') {
        return false;
    }
    std::scoped_lock lock{mutex};
    const int why = port->prev_index != index ? 1
                    : bcps_coming == 0        ? 2
                    : bcps_coming > 1         ? 3
                    : bcps_last == index      ? 4
                    : !presenter->BcpsShown() ? 5
                                              : 0;
    // BCPS_WAIT_SAY=1: what the command stream waited for here, ms a frame.
    static const bool say = std::getenv("BCPS_WAIT_SAY") != nullptr;
    if (say) {
        using Ms = std::chrono::duration<double, std::milli>;
        static auto last = std::chrono::steady_clock::now();
        static double sum[6];
        static int free = 0;
        const auto now = std::chrono::steady_clock::now();
        const double ms = Ms(now - last).count();
        last = now;
        sum[why] += ms < 1.0 ? ms : 0.0;
        if (!why && ++free == 60) {
            std::fprintf(stderr, "BCPS-LABEL ms a frame: not shown yet %.2f, none coming %.2f, two coming %.2f, itself coming %.2f, copy not done %.2f\\n",
                         sum[1] / 60, sum[2] / 60, sum[3] / 60, sum[4] / 60, sum[5] / 60);
            std::fill(std::begin(sum), std::end(sum), 0.0);
            free = 0;
        }
    }
    if (why) {
        return false;
    }
    port->prev_index = -1; // the picture on its way finds nothing to free
    port->buffer_labels[index] = 0;
    return true;
}
"""),
     ("    std::scoped_lock lock{mutex};\n    requests.push({\n", "    std::scoped_lock lock{mutex};\n    ++bcps_coming;\n    bcps_last = index;\n    requests.push({\n"),
     ("    liverpool->SetVoPort(&main_port);\n", "    main_port.bcps_release = [this](s32 index) { return BcpsRelease(&main_port, index); };\n    liverpool->SetVoPort(&main_port);\n"))
path = src / "core/libraries/videoout/driver.h"
path.write_text(path.read_text().replace("#pragma once\n", "#pragma once\n\n#include <chrono>\n#include <functional>\n", 1))
edit("video_core/amdgpu/liverpool.cpp",
     ("                    vo_port->WaitVoLabel([&] { return wait_reg_mem->Test(regs.reg_array); });\n",
      "                    vo_port->WaitVoLabel(wait_addr, [&] { return wait_reg_mem->Test(regs.reg_array); });\n"),
     ("""                    if (bcps_wait.Check(wait_reg_mem, curr_qid)) {
""", """                    if (vo_port->IsVoLabel(wait_addr)) {
                        vo_port->BcpsRelease(wait_addr);
                    }
                    if (bcps_wait.Check(wait_reg_mem, curr_qid)) {
"""))

edit("shader_recompiler/frontend/translate/vector_interpolation.cpp",
     ("static constexpr std::array DefaultValTable = {\n", """template <typename Table>
static IR::Attribute BcpsInterpOf(const Table& table, u32 vgpr) {
    if (vgpr < table.size() && table[vgpr] != IR::Attribute{}) {
        return table[vgpr];
    }
    for (const auto attribute : table) {
        if (attribute != IR::Attribute{}) {
            return attribute;
        }
    }
    return IR::Attribute::BaryCoordSmooth;
}

static constexpr std::array DefaultValTable = {
"""),
     ("GetInterpolation(vgpr_to_interp[inst.src[0].code])", "GetInterpolation(BcpsInterpOf(vgpr_to_interp, inst.src[0].code))"))

# 6. A shader the recompiler cannot take apart (an unknown pattern, more resources than its lists hold) stopped the whole
# game with a failed assert. With the native layer the game goes on: the shader is written down and its draws are the
# library's business. BCPS_BAD_SHADER_DIR keeps its code.
edit("common/assert.cpp",
     ("void assert_fail_impl() {\n", """thread_local bool bcps_assert_throws = false; // set around a shader's translation
void assert_fail_impl() {
    if (bcps_assert_throws) {
        throw std::runtime_error("failed assert");
    }
"""))

# 7. A shader may name more than 64 pictures and 16 samplers (terrain with a hundred layers; Horizon: 122): room for 128 and 48.
edit("shader_recompiler/resource.h",
     ("NUM_IMAGES = 64;", "NUM_IMAGES = 128;"),
     ("NUM_SAMPLERS = 16;", "NUM_SAMPLERS = 48;"))
edit("shader_recompiler/specialization.h",
     ("MaxStageResources = 128;", "MaxStageResources = 256;"))

# 8. A picture that is written with a level chosen at run time comes as a list of its levels; the same list is read.
edit("shader_recompiler/backend/spirv/emit_spirv_image.cpp",
     ("""#if 1
            // It's confusing what interactions""", """#if 0
            // It's confusing what interactions"""),
     ("""            ASSERT(texture.mip_fallback_mode == MipStorageFallbackMode::DynamicIndex);
            const Id single_image_ptr_type =
                ctx.TypePointer(spv::StorageClass::UniformConstant, texture.image_type);
            image_ptr = ctx.OpAccessChain(single_image_ptr_type, image_ptr, std::array{lod});
#endif""", """            if (texture.mip_fallback_mode == MipStorageFallbackMode::DynamicIndex) {
                const Id single_image_ptr_type =
                    ctx.TypePointer(spv::StorageClass::UniformConstant, texture.image_type);
                image_ptr = ctx.OpAccessChain(single_image_ptr_type, image_ptr, std::array{lod});
            }
#endif"""))

# 9. "Fetch four texels" (image_gather4_l / _lz) names a level; the translation dropped it and always read the level the
# hardware would pick or the largest one. Culling against a depth pyramid then compares with the wrong level. The level goes
# along where the compiler takes it (SPV_AMD_texture_gather_bias_lod); without that the old way stays.
edit("shader_recompiler/profile.h",
     ("    bool supports_image_load_store_lod{};\n", "    bool supports_image_load_store_lod{};\n    bool supports_image_gather_lod{};\n"))
edit("shader_recompiler/ir/opcodes.inc",
     ("OPCODE(ImageGather,                                         F32x4,          Opaque,         Opaque,         Opaque,                                         )",
      "OPCODE(ImageGather,                                         F32x4,          Opaque,         Opaque,         Opaque,         F32,                            )"),
     ("OPCODE(ImageGatherDref,                                     F32x4,          Opaque,         Opaque,         Opaque,         F32,                            )",
      "OPCODE(ImageGatherDref,                                     F32x4,          Opaque,         Opaque,         Opaque,         F32,            F32,            )"))
edit("shader_recompiler/ir/ir_emitter.h",
     ("""    [[nodiscard]] Value ImageGather(const Value& handle, const Value& coords, const Value& offset,
                                    TextureInstInfo info);""", """    [[nodiscard]] Value ImageGather(const Value& handle, const Value& coords, const Value& offset,
                                    const F32& lod, TextureInstInfo info);"""),
     ("const Value& offset, const F32& dref, TextureInstInfo info);\n    [[nodiscard]] Value ImageGradient",
      "const Value& offset, const F32& dref, const F32& lod, TextureInstInfo info);\n    [[nodiscard]] Value ImageGradient"))
edit("shader_recompiler/ir/ir_emitter.cpp",
     ("""Value IREmitter::ImageGather(const Value& handle, const Value& coords, const Value& offset,
                             TextureInstInfo info) {
    return Inst(Opcode::ImageGather, Flags{info}, handle, coords, offset);""", """Value IREmitter::ImageGather(const Value& handle, const Value& coords, const Value& offset,
                             const F32& lod, TextureInstInfo info) {
    return Inst(Opcode::ImageGather, Flags{info}, handle, coords, offset, lod);"""),
     ("""                                 const F32& dref, TextureInstInfo info) {
    return Inst(Opcode::ImageGatherDref, Flags{info}, handle, coords, offset, dref);""", """                                 const F32& dref, const F32& lod, TextureInstInfo info) {
    return Inst(Opcode::ImageGatherDref, Flags{info}, handle, coords, offset, dref, lod);"""))
edit("shader_recompiler/ir/passes/resource_patching_pass.cpp",
     ("ir.ImageGatherDref(handle, coords, offset, dref, inst_info)", "ir.ImageGatherDref(handle, coords, offset, dref, lod, inst_info)"),
     ("ir.ImageGather(handle, coords, offset, inst_info)", "ir.ImageGather(handle, coords, offset, lod, inst_info)"))
edit("shader_recompiler/backend/spirv/emit_spirv_instructions.h",
     ("""Id EmitImageGather(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                   const IR::Value& offset);""", """Id EmitImageGather(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                   const IR::Value& offset, Id lod);"""),
     ("""Id EmitImageGatherDref(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                       const IR::Value& offset, Id dref);""", """Id EmitImageGatherDref(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                       const IR::Value& offset, Id dref, Id lod);"""))
edit("shader_recompiler/backend/spirv/emit_spirv_image.cpp",
     ("""Id EmitImageGather(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                   const IR::Value& offset) {""", """Id EmitImageGather(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                   const IR::Value& offset, Id lod) {"""),
     ("""                       const IR::Value& offset, Id dref) {""", """                       const IR::Value& offset, Id dref, Id lod) {"""),
     ("""    const u32 comp = inst->Flags<IR::TextureInstInfo>().gather_comp.Value();
    ImageOperands operands;
""", """    const u32 comp = inst->Flags<IR::TextureInstInfo>().gather_comp.Value();
    ImageOperands operands;
    if (ctx.profile.supports_image_gather_lod) {
        operands.Add(spv::ImageOperandsMask::Lod, lod);
    }
"""),
     ("""    ImageOperands operands;
    operands.AddOffset(ctx, texture.view_type, offset, true);
    const Id texels = ctx.OpImageDrefGather(""", """    ImageOperands operands;
    if (ctx.profile.supports_image_gather_lod) {
        operands.Add(spv::ImageOperandsMask::Lod, lod);
    }
    operands.AddOffset(ctx, texture.view_type, offset, true);
    const Id texels = ctx.OpImageDrefGather("""))
edit("shader_recompiler/backend/spirv/emit_spirv.cpp",
     ("""        ctx.AddCapability(spv::Capability::ImageGatherExtended);
""", """        ctx.AddCapability(spv::Capability::ImageGatherExtended);
        if (profile.supports_image_gather_lod) {
            ctx.AddExtension("SPV_AMD_texture_gather_bias_lod");
            ctx.AddCapability(spv::Capability::ImageGatherBiasLodAMD);
        }
"""))

# 10. Texture tables. A shader may pick one of many textures by a number it only knows while it runs (terrain: the layer of
# the ground under each pixel): the T# then comes from an array in memory, and the offset of the element cannot be worked
# out before the draw. The translation knew fixed places only and gave such a texture up: nothing was sampled. Now the
# whole array is taken along: its elements are read like any other T#, the picture becomes a list of them (descriptor set
# 1), and the shader's number picks one. The length is not written anywhere: it is the distance to the next array in the
# same memory, else that of its neighbours. BCPS_FIX_OFF=T leaves this out.
edit("shader_recompiler/ir/passes/resource_pass.h",
     ("#include <boost/container/small_vector.hpp>\n", "#include <memory>\n#include <vector>\n#include <boost/container/small_vector.hpp>\n"),
     ("struct ResourceDiscovery {\n    IR::Inst* user{};\n    std::array<SharpReference, 2> sharps;\n", """// An array of T#s; ENTRIES are the reads of its elements' dwords.
struct BindlessTable {
    std::vector<std::array<IR::Inst*, 8>> entries;
};

struct ResourceDiscovery {
    IR::Inst* user{};
    std::array<SharpReference, 2> sharps;
    std::shared_ptr<BindlessTable> table; // the picture is one of these...
    IR::Value table_index;                // ...namely this one
"""))
edit("shader_recompiler/ir/passes/resource_discover_pass.cpp",
     ('#include "common/assert.h"\n', """#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>
#include "common/assert.h"
"""),
     ('#include "shader_recompiler/ir/passes/ir_passes.h"\n', """#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
"""),
     ('#include "shader_recompiler/ir/program.h"\n', """#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/srt_gvn_table.h"
"""),
     ("            } else if (IsDataRingInstruction(inst)) {\n                sharp_usages.emplace_back(&inst);\n            }\n        }\n    }\n",
      """            } else if (IsDataRingInstruction(inst)) {
                sharp_usages.emplace_back(&inst);
            }
        }
    }
    const char* off = std::getenv("BCPS_FIX_OFF");
    if (!off || !std::strchr(off, 'T')) {
        TableFinder{program}.Run(sharp_usages);
    }
"""),
     ("ResourceDiscoveryList ResourceDiscoverPass(IR::Program& program, const Profile& profile) {\n", """namespace {

class TableFinder {
public:
    explicit TableFinder(IR::Program& program_) : program{program_} {}

    void Run(ResourceDiscoveryList& resources) {
        std::vector<Use> uses;
        for (auto& resource : resources) {
            if (!IsImageInstruction(*resource.user)) {
                continue;
            }
            Use use;
            if (Look(resource.sharps[0], use)) {
                use.resource = &resource;
                uses.push_back(std::move(use));
            }
        }
        if (uses.empty()) {
            return;
        }
        // Where the arrays with the same elements in the same memory begin.
        std::map<GroupKey, std::map<u32, u32>> groups; // first dword -> elements
        for (const Use& use : uses) {
            u32& bound = groups[use.group].try_emplace(use.first, 0u).first->second;
            bound = std::max(bound, use.bound);
        }
        u32 total = 0;
        for (auto& [key, starts] : groups) {
            const u32 step = std::get<4>(key);
            u32 longest = 0;
            for (auto it = starts.begin(); it != starts.end(); ++it) {
                u32 count = it->second;
                for (auto next = std::next(it); next != starts.end() && !count; ++next) {
                    if (next->first - it->first >= step) {
                        count = std::min((next->first - it->first) / step, MaxEntries);
                    }
                }
                it->second = count;
                longest = std::max(longest, count);
            }
            for (auto& [start, count] : starts) {
                count = std::min(count ? count : longest ? longest : DefaultEntries, MaxEntries);
                total += count;
            }
        }
        // All of them have to fit the buffer of constants the shader gets.
        const u32 budget = program.info.hw_stage == HwStage::Compute ? 128 : 896;
        std::map<std::pair<GroupKey, u32>, std::shared_ptr<BindlessTable>> tables;
        for (Use& use : uses) {
            u32 count = groups[use.group][use.first];
            if (total > budget) {
                count = std::max(1u, count * budget / total);
            }
            auto& table = tables[{use.group, use.first}];
            if (!table) {
                table = Read(use, count);
            }
            Attach(use, table);
        }
        if (std::getenv("BCPS_TABLE_LOG")) {
            for (const auto& [key, table] : tables) {
                std::fprintf(stderr, "BCPS-TABLE %016llx step=%u first=%u entries=%zu\\n",
                             static_cast<unsigned long long>(program.info.pgm_hash), std::get<4>(key.first), key.second,
                             table->entries.size());
            }
        }
    }

private:
    static constexpr u32 MaxEntries = 256;
    static constexpr u32 DefaultEntries = 32;

    // op, pointer low, pointer high (or the V#), part of the offset known before the draw, dwords from element to element
    using GroupKey = std::tuple<u32, u32, u32, u32, u32>;

    // scale * (index - sub) / div + offset + base
    struct Affine {
        IR::Value index;
        u32 sub{};
        u32 div{1};
        s64 scale{};
        s64 offset{};
        IR::Value base;
        u32 base_shift{};
        u32 bound{}; // the index is below this; 0: not known
    };

    struct Use {
        ResourceDiscovery* resource{};
        GroupKey group;
        Affine at; // of the first dword, in dwords
        u32 first{};
        u32 bound{};
        IR::Opcode op;
        IR::Value ptr_lo, ptr_hi; // or the V# in the first
        IR::BufferInstInfo info;
        u32 num_dwords{};
    };

    // Can the walk over the constants before the draw work it out?
    bool Known(const IR::Value& v) {
        IR::Inst* inst = v.TryInst();
        if (!inst) {
            return true;
        }
        if (const auto it = known.find(inst); it != known.end()) {
            return it->second;
        }
        known[inst] = false; // a loop
        bool ok = false;
        switch (inst->GetOpcode()) {
        case IR::Opcode::GetUserData:
            ok = true;
            break;
        case IR::Opcode::ReadConst:
        case IR::Opcode::ReadConstBuffer:
        case IR::Opcode::IAdd32:
        case IR::Opcode::ISub32:
        case IR::Opcode::IMul32:
        case IR::Opcode::ShiftLeftLogical32:
        case IR::Opcode::ShiftRightLogical32:
        case IR::Opcode::BitwiseAnd32:
        case IR::Opcode::BitwiseOr32:
        case IR::Opcode::BitwiseXor32:
        case IR::Opcode::BitwiseNot32:
        case IR::Opcode::UMin32:
        case IR::Opcode::UMax32:
        case IR::Opcode::BitFieldUExtract:
            ok = true;
            for (size_t i = 0; i < inst->NumArgs() && ok; i++) {
                const IR::Value arg = inst->Arg(i);
                IR::Inst* const from = arg.TryInst();
                if (from && (from->GetOpcode() == IR::Opcode::CompositeConstructU32x2 ||
                             from->GetOpcode() == IR::Opcode::CompositeConstructU32x4)) {
                    for (size_t j = 0; j < from->NumArgs() && ok; j++) {
                        ok = Known(from->Arg(j));
                    }
                } else {
                    ok = Known(arg);
                }
            }
            break;
        default:
            break;
        }
        known[inst] = ok;
        return ok;
    }

    static u32 BoundOf(const IR::Value& v) {
        const IR::Inst* inst = v.TryInst();
        if (!inst) {
            return 0;
        }
        switch (inst->GetOpcode()) {
        case IR::Opcode::BitwiseAnd32:
        case IR::Opcode::UMin32:
            for (size_t i = 0; i < 2; i++) {
                if (inst->Arg(i).IsImmediate() && inst->Arg(i).U32() < 0xffff) {
                    return inst->Arg(i).U32() + 1;
                }
            }
            return 0;
        case IR::Opcode::BitFieldUExtract:
            return inst->Arg(2).IsImmediate() && inst->Arg(2).U32() < 16 ? 1u << inst->Arg(2).U32() : 0;
        case IR::Opcode::ReadLane:
        case IR::Opcode::ReadFirstLane:
            return BoundOf(inst->Arg(0));
        default:
            return 0;
        }
    }

    static Affine Leaf(const IR::Value& v) {
        Affine a;
        a.index = v;
        a.scale = 1;
        a.bound = BoundOf(v);
        return a;
    }

    Affine Split(const IR::Value& v, u32 depth = 0) {
        Affine a;
        if (v.IsImmediate()) {
            a.offset = v.U32();
            return a;
        }
        if (Known(v)) {
            a.base = v;
            return a;
        }
        IR::Inst* const inst = v.Inst();
        if (depth > 16) {
            return Leaf(v);
        }
        const auto times = [](Affine x, u32 n) -> std::optional<Affine> {
            if (!x.base.IsEmpty()) {
                return std::nullopt;
            }
            x.scale *= n;
            x.offset *= n;
            return x;
        };
        switch (inst->GetOpcode()) {
        case IR::Opcode::IAdd32: {
            const Affine x = Split(inst->Arg(0), depth + 1), y = Split(inst->Arg(1), depth + 1);
            if ((!x.index.IsEmpty() && !y.index.IsEmpty()) || (!x.base.IsEmpty() && !y.base.IsEmpty())) {
                return Leaf(v);
            }
            a = x.index.IsEmpty() ? y : x;
            a.offset = s64(s32(u32(x.offset + y.offset)));
            a.base = x.base.IsEmpty() ? y.base : x.base;
            a.base_shift = x.base.IsEmpty() ? y.base_shift : x.base_shift;
            return a;
        }
        case IR::Opcode::ISub32:
            if (inst->Arg(1).IsImmediate()) {
                a = Split(inst->Arg(0), depth + 1);
                a.offset -= inst->Arg(1).U32();
                return a;
            }
            break;
        case IR::Opcode::IMul32:
            for (size_t i = 0; i < 2; i++) {
                if (inst->Arg(i).IsImmediate()) {
                    if (const auto r = times(Split(inst->Arg(1 - i), depth + 1), inst->Arg(i).U32())) {
                        return *r;
                    }
                }
            }
            break;
        case IR::Opcode::ShiftLeftLogical32:
            if (inst->Arg(1).IsImmediate() && inst->Arg(1).U32() < 16) {
                if (const auto r = times(Split(inst->Arg(0), depth + 1), 1u << inst->Arg(1).U32())) {
                    return *r;
                }
            }
            break;
        case IR::Opcode::ShiftRightLogical32:
            if (inst->Arg(1).IsImmediate() && inst->Arg(1).U32() < 8) {
                const u32 by = inst->Arg(1).U32();
                a = Split(inst->Arg(0), depth + 1);
                if (a.scale == 1 && a.div == 1) { // an offset in bytes of unknown make: T#s one after the other
                    a.scale = 32;
                    a.div = 32;
                    a.bound = (a.bound + 31) / 32;
                }
                if (a.scale % (1 << by) == 0 && a.offset % (1 << by) == 0) {
                    a.scale >>= by;
                    a.offset >>= by;
                    a.base_shift += a.base.IsEmpty() ? 0 : by;
                    return a;
                }
            }
            break;
        case IR::Opcode::BitwiseAnd32:
            for (size_t i = 0; i < 2; i++) { // the low bits are cleared, and they are clear
                if (inst->Arg(i).IsImmediate() && (inst->Arg(i).U32() | 0xf) == 0xffffffff) {
                    a = Split(inst->Arg(1 - i), depth + 1);
                    if (a.scale % 16 == 0 && a.offset % 16 == 0 && a.base.IsEmpty()) {
                        return a;
                    }
                }
            }
            break;
        case IR::Opcode::ReadLane:
        case IR::Opcode::ReadFirstLane: {
            // The offset was worked out per lane and one lane's was taken.
            const Affine x = Split(inst->Arg(0), depth + 1);
            if (!x.index.IsEmpty() && x.base.IsEmpty() && x.scale > 1 && x.offset >= 0 && x.div == 1) {
                a.index = v;
                a.sub = u32(x.offset);
                a.div = u32(x.scale);
                a.scale = x.scale;
                a.offset = x.offset;
                a.bound = x.bound;
                return a;
            }
            break;
        }
        default:
            break;
        }
        return Leaf(v);
    }

    static bool FromMemory(const IR::Value& v) {
        const IR::Inst* inst = v.TryInst();
        return inst && IsSharpSource(inst);
    }

    bool Look(const SharpReference& sharp, Use& use) {
        IR::Inst* const first = sharp.dwords[0].TryInst();
        if (sharp.num_dwords < 4 || !first ||
            (first->GetOpcode() != IR::Opcode::ReadConst && first->GetOpcode() != IR::Opcode::ReadConstBuffer)) {
            return false;
        }
        use.op = first->GetOpcode();
        use.num_dwords = sharp.num_dwords;
        const bool buffer = use.op == IR::Opcode::ReadConstBuffer;
        u32 lo_vn = 0, hi_vn = 0, index_vn = 0;
        for (u32 i = 0; i < sharp.num_dwords; i++) {
            IR::Inst* const read = sharp.dwords[i].TryInst();
            if (!read || read->GetOpcode() != use.op) {
                return false;
            }
            Affine at = Split(read->Arg(1));
            IR::Value lo = read->Arg(0), hi;
            if (!buffer) {
                IR::Inst* const ptr = read->Arg(0).Inst();
                lo = ptr->Arg(0);
                hi = ptr->Arg(1);
                IR::Inst* const add = lo.TryInst();
                IR::Inst* const carry = hi.TryInst();
                if (at.index.IsEmpty() && add && carry && add->GetOpcode() == IR::Opcode::IAdd32 &&
                    carry->GetOpcode() == IR::Opcode::IAdd32) {
                    // The element was added to the pointer: pointer + bytes, with the carry in the high half.
                    const size_t which = FromMemory(add->Arg(0)) && Known(add->Arg(0)) ? 0 : 1;
                    Affine bytes = Split(add->Arg(1 - which));
                    if (bytes.scale == 1 && bytes.div == 1) {
                        bytes.scale = bytes.div = 32;
                    }
                    if (bytes.index.IsEmpty() || !at.base.IsEmpty() || bytes.scale % 4 || bytes.offset % 4) {
                        return false;
                    }
                    lo = add->Arg(which);
                    hi = FromMemory(carry->Arg(0)) ? carry->Arg(0) : carry->Arg(1);
                    bytes.scale /= 4;
                    bytes.offset = bytes.offset / 4 + at.offset;
                    bytes.base_shift += bytes.base.IsEmpty() ? 0 : 2;
                    at = bytes;
                }
                if (!FromMemory(lo) || !FromMemory(hi) || !Known(lo) || !Known(hi)) {
                    return false;
                }
            } else {
                IR::Inst* const vsharp = lo.TryInst();
                if (!vsharp || vsharp->GetOpcode() != IR::Opcode::CompositeConstructU32x4) {
                    return false;
                }
                for (u32 j = 0; j < 4; j++) {
                    if (!Known(vsharp->Arg(j))) {
                        return false;
                    }
                }
                if (!FromMemory(vsharp->Arg(0)) || !FromMemory(vsharp->Arg(1))) {
                    return false;
                }
            }
            if (at.index.IsEmpty() || at.scale < s64(sharp.num_dwords) || at.scale > 4096 || at.offset < 0 ||
                at.offset > 0xffffff) {
                return false;
            }
            const u32 lvn = gvn.GetValueNumber(lo), hvn = buffer ? 0 : gvn.GetValueNumber(hi);
            const u32 ivn = gvn.GetValueNumber(at.index);
            if (i == 0) {
                lo_vn = lvn;
                hi_vn = hvn;
                index_vn = ivn;
                use.at = at;
                use.ptr_lo = lo;
                use.ptr_hi = hi;
                if (buffer) {
                    use.info = read->Flags<IR::BufferInstInfo>();
                    use.info.sharp_source.Assign(1u);
                }
                continue;
            }
            const Affine& a = use.at;
            if (lvn != lo_vn || hvn != hi_vn || ivn != index_vn || at.scale != a.scale || at.div != a.div ||
                at.sub != a.sub || at.offset != a.offset + i || at.base_shift != a.base_shift ||
                at.base.IsEmpty() != a.base.IsEmpty() ||
                (!at.base.IsEmpty() && gvn.GetValueNumber(at.base) != gvn.GetValueNumber(a.base))) {
                return false;
            }
        }
        const u32 base_vn = use.at.base.IsEmpty() ? ~0u : gvn.GetValueNumber(use.at.base) * 32 + use.at.base_shift;
        use.group = {u32(use.op), lo_vn, hi_vn, base_vn, u32(use.at.scale)};
        use.first = u32(use.at.offset);
        use.bound = std::min(use.at.bound, MaxEntries);
        return true;
    }

    std::shared_ptr<BindlessTable> Read(const Use& use, u32 count) {
        auto table = std::make_shared<BindlessTable>();
        IR::Inst& inst = *use.resource->user;
        IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
        const IR::Value from = use.op == IR::Opcode::ReadConst
                                   ? ir.CompositeConstruct(IR::U32{use.ptr_lo}, IR::U32{use.ptr_hi})
                                   : use.ptr_lo;
        IR::U32 base;
        if (!use.at.base.IsEmpty()) {
            base = IR::U32{use.at.base};
            if (use.at.base_shift) {
                base = ir.ShiftRightLogical(base, ir.Imm32(use.at.base_shift));
            }
        }
        for (u32 i = 0; i < count; i++) {
            auto& entry = table->entries.emplace_back();
            for (u32 j = 0; j < use.num_dwords; j++) {
                IR::U32 at = ir.Imm32(use.first + i * u32(use.at.scale) + j);
                if (!use.at.base.IsEmpty()) {
                    at = ir.IAdd(base, at);
                }
                const IR::U32 read = use.op == IR::Opcode::ReadConst ? ir.ReadConst(from, at)
                                                                     : ir.ReadConstBuffer(from, at, use.info);
                entry[j] = read.Inst();
            }
        }
        return table;
    }

    void Attach(Use& use, const std::shared_ptr<BindlessTable>& table) {
        ResourceDiscovery& resource = *use.resource;
        IR::Inst& inst = *resource.user;
        IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
        IR::U32 index{use.at.index};
        if (use.at.sub) {
            index = ir.ISub(index, ir.Imm32(use.at.sub));
        }
        if (use.at.div > 1) {
            index = std::has_single_bit(use.at.div)
                        ? IR::U32{ir.ShiftRightLogical(index, ir.Imm32(u32(std::countr_zero(use.at.div))))}
                        : IR::U32{ir.IDiv(index, ir.Imm32(use.at.div))};
        }
        resource.table = table;
        resource.table_index = ir.UMin(index, ir.Imm32(u32(table->entries.size()) - 1));
        // What stands for the picture where one T# is asked for.
        auto& sharp = resource.sharps[0];
        auto& lod_prod = resource.sharps[1].post_op_data.lod_prod;
        if (resource.sharps[1].post_op == SharpFetchPostOp::DisableAnisoIfSingleLod && lod_prod == sharp.dwords[3]) {
            lod_prod = IR::Value{table->entries[0][3]};
        }
        for (u32 i = 0; i < sharp.num_dwords; i++) {
            sharp.dwords[i] = IR::Value{table->entries[0][i]};
        }
    }

    IR::Program& program;
    SrtGvnTable gvn;
    std::unordered_map<IR::Inst*, bool> known;
};

} // Anonymous namespace

ResourceDiscoveryList ResourceDiscoverPass(IR::Program& program, const Profile& profile) {
"""))
edit("shader_recompiler/resource.h",
     ("    SharpFetchPostOp post_op{};\n    u32 post_op_dw1_mask{};\n\n    constexpr AmdGpu::Image GetSharp(const auto& info) const noexcept {\n        AmdGpu::Image image{};\n        if (!Fetch(info.flattened_ud_buf.data(), &image)) {\n            return AmdGpu::Image::Null(is_depth);\n        }\n",
      """    SharpFetchPostOp post_op{};
    u32 post_op_dw1_mask{};
    u16 table_first{}; // a table of T#s: InfoPersistent::table_locs from here on, TABLE_NUM of them
    u16 table_num{};

    // Of a table: the first element there is; it says what kind of picture all of them are.
    constexpr AmdGpu::Image GetSharp(const auto& info) const noexcept {
        for (u32 i = 0; i + 1 < table_num; i++) {
            const AmdGpu::Image image = GetTableSharp(info, i);
            if (image.base_address) {
                return image;
            }
        }
        return GetTableSharp(info, table_num ? table_num - 1u : 0u);
    }

    constexpr AmdGpu::Image GetTableSharp(const auto& info, u32 index) const noexcept {
        AmdGpu::Image image{};
        if (table_num) {
            const SharpLocation at = info.table_locs[table_first + index];
            if (at == UNKNOWN_LOCATION) {
                return AmdGpu::Image::Null(is_depth);
            }
            std::memcpy(&image, info.flattened_ud_buf.data() + at, is_r128 ? 16 : 32);
            if (is_r128) {
                image.pitch = image.width;
            }
        } else if (!Fetch(info.flattened_ud_buf.data(), &image)) {
            return AmdGpu::Image::Null(is_depth);
        }
"""),
     ("            const u32 tsharp_dw3 = info.flattened_ud_buf[post_op_tsharp_dw3_off];\n",
      "            const u32 tsharp_dw3 =\n                post_op_tsharp_dw3_off == UNKNOWN_LOCATION ? 0x1000u : info.flattened_ud_buf[post_op_tsharp_dw3_off];\n"),
     ("using ImageResourceList = ", "using ImageTableLocations = boost::container::static_vector<SharpLocation, 1024>;\nusing ImageResourceList = "))
edit("shader_recompiler/info.h",
     ("    FMaskResourceList fmasks;\n\n    u32 fetch_shader_sgpr_base{};\n", "    FMaskResourceList fmasks;\n    ImageTableLocations table_locs;\n\n    u32 fetch_shader_sgpr_base{};\n"))
edit("shader_recompiler/ir/passes/resource_patching_pass.cpp",
     ("                   desc.constant_mip_index == existing.constant_mip_index &&\n",
      "                   desc.constant_mip_index == existing.constant_mip_index &&\n                   desc.table_first == existing.table_first && desc.table_num == existing.table_num &&\n"),
     ("    u32 Add(const BufferResource& desc) {\n", """    // The table's place in the list of the elements' locations.
    u32 AddTable(const std::shared_ptr<BindlessTable>& table, ImageTableLocations& locs) {
        const auto [it, fresh] = tables.try_emplace(table.get(), u32(locs.size()));
        if (fresh) {
            for (const auto& entry : table->entries) {
                SharpLocation at = SharpLocationFromSource(entry[0]);
                for (u32 j = 1; j < entry.size() && entry[j]; j++) {
                    if (SharpLocationFromSource(entry[j]) != at + j) {
                        at = UNKNOWN_LOCATION;
                    }
                }
                ASSERT(locs.size() < locs.capacity());
                locs.push_back(at);
            }
        }
        return it->second;
    }

    u32 Add(const BufferResource& desc) {
"""),
     ("    const Info& info;\n    BufferResourceList& buffer_resources;\n", "    const Info& info;\n    std::unordered_map<const BindlessTable*, u32> tables;\n    BufferResourceList& buffer_resources;\n"),
     ("class Descriptors {\npublic:\n", "} // Anonymous namespace\nSharpLocation SharpLocationFromSource(const IR::Inst* inst);\nnamespace {\n\nclass Descriptors {\npublic:\n"),
     ("    auto image = image_res.GetSharp(info);\n    ASSERT(image.GetType() != AmdGpu::ImageType::Invalid);\n",
      """    if (resource.table) {
        image_res.table_first = u16(descriptors.AddTable(resource.table, info.table_locs));
        image_res.table_num = u16(resource.table->entries.size());
    }

    auto image = image_res.GetSharp(info);
    ASSERT(image.GetType() != AmdGpu::ImageType::Invalid);
"""),
     ("        inst.SetArg(0, ir.Imm32(image_binding));\n    }\n",
      """        inst.SetArg(0, ir.Imm32(image_binding));
    }
    if (resource.table) {
        inst.SetArg(0, ir.ImageTableHandle(IR::U32{inst.Arg(0)}, IR::U32{resource.table_index}));
    }
"""),
     ("info.samplers[(handle.U32() >> 16) & 0xFFFF]", "info.samplers[(BcpsHandleBits(handle) >> 16) & 0xFFFF]"),
     ("image_handle.U32() & 0xFFFF", "BcpsHandleBits(image_handle) & 0xFFFF"),
     ("void PatchImageSampleArgs(", """static u32 BcpsHandleBits(const IR::Value& handle) {
    return handle.IsImmediate() ? handle.U32() : handle.Inst()->Arg(0).U32();
}

void PatchImageSampleArgs("""),
     ("#include <limits>\n", "#include <limits>\n#include <memory>\n#include <unordered_map>\n"))
edit("shader_recompiler/ir/opcodes.inc",
     ("OPCODE(ImageHandle,", "OPCODE(ImageTableHandle,                                    Opaque,         U32,            U32,                                                            )\nOPCODE(ImageHandle,"))
edit("shader_recompiler/ir/ir_emitter.h",
     ("    [[nodiscard]] Value ImageHandle(const Value& tsharp_low, const Value& tsharp_high);\n",
      "    [[nodiscard]] Value ImageHandle(const Value& tsharp_low, const Value& tsharp_high);\n    [[nodiscard]] Value ImageTableHandle(const U32& handle, const U32& index);\n"))
edit("shader_recompiler/ir/ir_emitter.cpp",
     ("Value IREmitter::ImageHandle(const Value& tsharp_low, const Value& tsharp_high) {\n",
      """Value IREmitter::ImageTableHandle(const U32& handle, const U32& index) {
    return Inst(Opcode::ImageTableHandle, handle, index);
}

Value IREmitter::ImageHandle(const Value& tsharp_low, const Value& tsharp_high) {
"""))
edit("shader_recompiler/backend/spirv/emit_spirv_instructions.h",
     ("Id EmitImageHandle(EmitContext& ctx, Id, Id);\n", "Id EmitImageHandle(EmitContext& ctx, Id, Id);\nvoid EmitImageTableHandle(EmitContext& ctx);\n"))
edit("shader_recompiler/backend/spirv/emit_spirv.cpp",
     ("    } else if constexpr (std::is_same_v<ArgType, u32>) {\n        return arg.U32();\n",
      """    } else if constexpr (std::is_same_v<ArgType, u32>) {
        if (!arg.IsImmediate() && arg.Inst()->GetOpcode() == IR::Opcode::ImageTableHandle) {
            // The instruction this is an argument of comes right after.
            ctx.table_index = ctx.Def(arg.Inst()->Arg(1));
            return arg.Inst()->Arg(0).U32();
        }
        return arg.U32();
"""))
edit("shader_recompiler/backend/spirv/spirv_emit_context.h",
     ("        MipStorageFallbackMode mip_fallback_mode{};\n    };\n", """        MipStorageFallbackMode mip_fallback_mode{};
        bool is_table = false;
    };

    // The variable to load: of a table the element the current instruction names.
    Id table_index{};
    Id ImagePointer(const TextureDefinition& texture) {
        if (!texture.is_table) {
            return texture.id;
        }
        return OpAccessChain(TypePointer(spv::StorageClass::UniformConstant, texture.image_type), texture.id,
                             std::array{table_index});
    }
"""))
edit("shader_recompiler/backend/spirv/spirv_emit_context.cpp",
     ("            pointee_type = TypeArray(pointee_type, ConstU32(num_bindings));\n        }\n",
      "            pointee_type = TypeArray(pointee_type, ConstU32(num_bindings));\n        }\n        if (image_desc.table_num) {\n            pointee_type = TypeArray(pointee_type, ConstU32(u32(image_desc.table_num)));\n        }\n"),
     ("        binding.unified += num_bindings;\n        Decorate(id, spv::Decoration::DescriptorSet, 0U);\n",
      "        binding.unified += num_bindings;\n        Decorate(id, spv::Decoration::DescriptorSet, image_desc.table_num ? 1U : 0U);\n"),
     ("            .mip_fallback_mode = mip_fallback_mode,\n        });\n        interfaces.push_back(id);\n",
      "            .mip_fallback_mode = mip_fallback_mode,\n            .is_table = image_desc.table_num != 0,\n        });\n        interfaces.push_back(id);\n"))
path = src / "shader_recompiler/backend/spirv/emit_spirv_image.cpp"
text = path.read_text()
for old, new, n in (("ctx.OpLoad(texture.image_type, texture.id)", "ctx.OpLoad(texture.image_type, ctx.ImagePointer(texture))", 10),
                    ("Id image_ptr = texture.id;", "Id image_ptr = ctx.ImagePointer(texture);", 2),
                    ("Id EmitImageHandle(EmitContext& ctx, Id, Id) {", "void EmitImageTableHandle(EmitContext& ctx) {}\n\nId EmitImageHandle(EmitContext& ctx, Id, Id) {", 1)):
    if text.count(old) != n:
        sys.exit(f"bcps_fixes: emit_spirv_image.cpp: {old!r} is there {text.count(old)} times")
    text = text.replace(old, new)
path.write_text(text)
edit("shader_recompiler/backend/spirv/emit_spirv_atomic.cpp",
     ("ctx.OpImageTexelPointer(spv_pointer_type, texture.id, coords", "ctx.OpImageTexelPointer(spv_pointer_type, ctx.ImagePointer(texture), coords"))

# 6. Image atomics of 64 bits.
ATOMIC64 = ("IAdd", "SMin", "UMin", "SMax", "UMax", "And", "Or", "Xor", "Exchange")
edit("shader_recompiler/ir/opcodes.inc",
     ("OPCODE(ImageAtomicIAdd32, ", "".join(f"OPCODE(ImageAtomic{o}64, U64, Opaque, Opaque, U64, )\n" for o in ATOMIC64) +
      "OPCODE(ImageAtomicCmpSwap64, U64, Opaque, Opaque, U64, U64, )\nOPCODE(ImageAtomicIAdd32, "))
CASES = "".join(f"    case {{0}}Opcode::ImageAtomic{o}64:\n" for o in ATOMIC64 + ("CmpSwap",))
edit("shader_recompiler/ir/microinstruction.cpp",
     ("    case Opcode::ImageAtomicIAdd32:\n", CASES.format("") + "    case Opcode::ImageAtomicIAdd32:\n"))
edit("shader_recompiler/ir/passes/resource_pass.h",
     ("    case IR::Opcode::ImageAtomicIAdd32:\n", CASES.format("IR::") + "    case IR::Opcode::ImageAtomicIAdd32:\n"))
edit("shader_recompiler/ir/ir_emitter.h",
     ("    [[nodiscard]] Value ImageAtomicIAdd(const Value& handle, const Value& coords,\n",
      "    [[nodiscard]] Value ImageAtomic64(Opcode op, const Value& handle, const Value& coords,\n"
      "                                      const Value& value, const Value& cmp_value, TextureInstInfo info);\n"
      "    [[nodiscard]] Value ImageAtomicIAdd(const Value& handle, const Value& coords,\n"))
edit("shader_recompiler/ir/ir_emitter.cpp",
     ("Value IREmitter::ImageAtomicIAdd(const Value& handle, const Value& coords, const Value& value,\n",
      """Value IREmitter::ImageAtomic64(Opcode op, const Value& handle, const Value& coords, const Value& value,
                               const Value& cmp_value, TextureInstInfo info) {
    if (op == Opcode::ImageAtomicCmpSwap64) {
        return Inst(op, Flags{info}, handle, coords, value, cmp_value);
    }
    return Inst(op, Flags{info}, handle, coords, value);
}

Value IREmitter::ImageAtomicIAdd(const Value& handle, const Value& coords, const Value& value,
"""))
edit("shader_recompiler/frontend/translate/vector_memory.cpp",
     ("""    const IR::Value prev = [&] {
        switch (op) {
        case AtomicOp::Swap:
            return ir.ImageAtomicExchange(""", """    if (mimg.dmask == 3 && op != AtomicOp::CmpSwap || mimg.dmask == 15) {
        const auto pair = [&](u32 at) {
            return IR::Value{ir.PackUint2x32(
                ir.CompositeConstruct(ir.GetVectorReg(val_reg + at), ir.GetVectorReg(val_reg + at + 1)))};
        };
        const auto code = [&] {
            switch (op) {
            case AtomicOp::Swap: return IR::Opcode::ImageAtomicExchange64;
            case AtomicOp::CmpSwap: return IR::Opcode::ImageAtomicCmpSwap64;
            case AtomicOp::Add: return IR::Opcode::ImageAtomicIAdd64;
            case AtomicOp::Smin: return IR::Opcode::ImageAtomicSMin64;
            case AtomicOp::Umin: return IR::Opcode::ImageAtomicUMin64;
            case AtomicOp::Smax: return IR::Opcode::ImageAtomicSMax64;
            case AtomicOp::Umax: return IR::Opcode::ImageAtomicUMax64;
            case AtomicOp::And: return IR::Opcode::ImageAtomicAnd64;
            case AtomicOp::Or: return IR::Opcode::ImageAtomicOr64;
            case AtomicOp::Xor: return IR::Opcode::ImageAtomicXor64;
            default: UNREACHABLE_MSG("64 bit image atomic {}", u32(op));
            }
        }();
        const IR::Value prev64 = ir.ImageAtomic64(code, handle, body, pair(0),
                                                  op == AtomicOp::CmpSwap ? pair(2) : IR::Value{}, info);
        if (mimg.glc) {
            const IR::Value two = ir.UnpackUint2x32(IR::U64{prev64});
            ir.SetVectorReg(val_reg, IR::U32{ir.CompositeExtract(two, 0)});
            ir.SetVectorReg(val_reg + 1, IR::U32{ir.CompositeExtract(two, 1)});
        }
        return;
    }
    const IR::Value prev = [&] {
        switch (op) {
        case AtomicOp::Swap:
            return ir.ImageAtomicExchange("""))
edit("shader_recompiler/backend/spirv/emit_spirv_instructions.h",
     ("Id EmitImageAtomicIAdd32(EmitContext& ctx,",
      "".join(f"Id EmitImageAtomic{o}64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value);\n" for o in ATOMIC64) +
      "Id EmitImageAtomicCmpSwap64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,\n"
      "                            Id cmp_value);\nId EmitImageAtomicIAdd32(EmitContext& ctx,"))
edit("shader_recompiler/backend/spirv/spirv_emit_context.h",
     ("        bool is_table = false;\n", "        bool is_table = false;\n        u32 binding = 0;     // for the 64 bit view of the same picture\n"
      "        u32 texel_bits = 32;\n        Id id64{};\n"))
edit("shader_recompiler/backend/spirv/spirv_emit_context.cpp",
     ("            .is_table = image_desc.table_num != 0,\n",
      "            .is_table = image_desc.table_num != 0,\n            .binding = binding.unified - num_bindings,\n"
      "            .texel_bits = AmdGpu::NumBitsPerBlock(sharp.GetDataFmt()),\n"))
edit("shader_recompiler/backend/spirv/emit_spirv_atomic.cpp",
     ("static Id SharedAtomicB32(EmitContext& ctx,", """// The picture seen as 64 bit texels: a variable of its own at the same binding. Null: its texels are not 64 bits.
static Id ImageAtomicPointer64(EmitContext& ctx, u32 handle, Id coords) {
    auto& texture = ctx.images[handle & 0xFFFF];
    if (texture.texel_bits != 64 || texture.is_table ||
        texture.mip_fallback_mode == MipStorageFallbackMode::DynamicIndex) {
        LOG_ERROR(Render_Recompiler, "64 bit image atomic on {} bit texels left out", texture.texel_bits);
        return Id{};
    }
    if (!Sirit::ValidId(texture.id64)) {
        using enum AmdGpu::ImageType;
        const auto t = texture.view_type;
        const Id type = ctx.TypeImage(ctx.U64, t == Color3D ? spv::Dim::Dim3D : spv::Dim::Dim2D, false,
                                      t == Color1DArray || t == Color2DArray || t == Cube, false, 2,
                                      spv::ImageFormat::R64ui);
        texture.id64 = ctx.AddGlobalVariable(ctx.TypePointer(spv::StorageClass::UniformConstant, type),
                                             spv::StorageClass::UniformConstant);
        ctx.Decorate(texture.id64, spv::Decoration::Binding, texture.binding);
        ctx.Decorate(texture.id64, spv::Decoration::DescriptorSet, 0U);
        ctx.Decorate(texture.id64, spv::Decoration::Aliased);
        ctx.interfaces.push_back(texture.id64);
        ctx.AddCapability(spv::Capability::Int64Atomics);
        ctx.AddCapability(spv::Capability::Int64ImageEXT);
        ctx.AddExtension("SPV_EXT_shader_image_int64");
    }
    return ctx.OpImageTexelPointer(ctx.TypePointer(spv::StorageClass::Image, ctx.U64), texture.id64, coords,
                                   ctx.ConstU32(0U));
}

static Id ImageAtomicU64(EmitContext& ctx, u32 handle, Id coords, Id value, AtomicFunc atomic_func) {
    const Id pointer{ImageAtomicPointer64(ctx, handle, coords)};
    if (!Sirit::ValidId(pointer)) {
        return ctx.Constant(ctx.U64, u64{0});
    }
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U64, pointer, scope, semantics, value);
}

static bool ImageTexels32(EmitContext& ctx, u32 handle) {
    const u32 bits = ctx.images[handle & 0xFFFF].texel_bits;
    if (bits != 32) {
        LOG_ERROR(Render_Recompiler, "32 bit image atomic on {} bit texels left out", bits);
    }
    return bits == 32;
}

static Id SharedAtomicB32(EmitContext& ctx,"""),
     ("""                  AtomicFunc atomic_func, bool is_float = false) {
    const Id pointer{GetImageAtomicPointer(""", """                  AtomicFunc atomic_func, bool is_float = false) {
    if (!ImageTexels32(ctx, handle)) {
        return is_float ? ctx.ConstF32(0.f) : ctx.u32_zero_value;
    }
    const Id pointer{GetImageAtomicPointer("""),
     ("""                         Id cmp_value, AtomicCmpSwpFunc atomic_func) {
    const Id pointer{GetImageAtomicPointer(""", """                         Id cmp_value, AtomicCmpSwpFunc atomic_func) {
    if (!ImageTexels32(ctx, handle)) {
        return ctx.u32_zero_value;
    }
    const Id pointer{GetImageAtomicPointer("""),
     ("Id EmitImageAtomicIAdd32(EmitContext& ctx,", "".join(f"""Id EmitImageAtomic{o}64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {{
    return ImageAtomicU64(ctx, handle, coords, value, &Sirit::Module::OpAtomic{o});
}}

""" for o in ATOMIC64) + """Id EmitImageAtomicCmpSwap64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,
                            Id cmp_value) {
    const Id pointer{ImageAtomicPointer64(ctx, handle, coords)};
    if (!Sirit::ValidId(pointer)) {
        return ctx.Constant(ctx.U64, u64{0});
    }
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return ctx.OpAtomicCompareExchange(ctx.U64, pointer, scope, semantics, semantics, value, cmp_value);
}

Id EmitImageAtomicIAdd32(EmitContext& ctx,"""))


# 11. DS_ORDERED_COUNT: a wave's number has 11 bits, so the count goes round with it (else the 2049th group waits forever).
edit("shader_recompiler/backend/spirv/emit_spirv_ordered_count.cpp",
     ("        const Id inc_counter_val{OpIAdd(U32[1], append_term, u32_one_value)};",
      "        const Id inc_counter_val{\n            OpBitwiseAnd(U32[1], OpIAdd(U32[1], append_term, u32_one_value), ConstU32(2047U))};"))


# 12. Constants read at an offset the shader works out while it runs (a loop over planes, lights, views). The walk that copies
# constants for a shader cannot know such an offset; without direct memory access shadPS4 read user data word 0 instead, and
# a loop with that count never ended on the GPU (God of War). The block becomes an ordinary buffer: from its address on,
# 64 KB, or less where the game's memory ends; reads past it give zero. Where the address itself is not known: zero.
edit("shader_recompiler/resource.h",
     ("    ClearStrideAndBitshiftDw2WithImm,\n", "    ClearStrideAndBitshiftDw2WithImm,\n    ConstantPointer,\n"),
     ("""        } else if (post_op == SharpFetchPostOp::OffsetByProgramBase) {
""", """        } else if (post_op == SharpFetchPostOp::ConstantPointer) {
            reinterpret_cast<u32*>(&buffer)[0] &= ~3u;
            reinterpret_cast<u32*>(&buffer)[1] &= 0xfffu;
            if (!buffer.base_address) {
                return AmdGpu::Buffer::Null();
            }
        } else if (post_op == SharpFetchPostOp::OffsetByProgramBase) {
"""))
edit("shader_recompiler/ir/passes/ir_passes.h",
     ("void LowerUserClipPlanes(", "void BindRuntimeConstants(IR::Program& program);\nvoid LowerUserClipPlanes("))
edit("shader_recompiler/recompiler.cpp",
     ("    Shader::Optimization::ResourcePatchingPass(program.info, resources, profile);\n",
      "    Shader::Optimization::ResourcePatchingPass(program.info, resources, profile);\n"
      "    Shader::Optimization::BindRuntimeConstants(program);\n"))
edit("shader_recompiler/backend/spirv/emit_spirv_context_get_set.cpp",
     ("""    if (!EmulatorSettings.IsDirectMemoryAccessEnabled() || !ctx.profile.support_bda) {
""", """    if (!EmulatorSettings.IsDirectMemoryAccessEnabled() || !ctx.profile.support_bda) {
        if (flatbuf_off_dw == 0) {
            LOG_ERROR(Render_Recompiler, "A constant at an unknown address reads as zero");
            return ctx.u32_zero_value;
        }
"""))
text = (src / "shader_recompiler/ir/passes/resource_patching_pass.cpp").read_text()
end = text.rindex("} // namespace Shader::Optimization")
text = text[:end] + """void BindRuntimeConstants(IR::Program& program) {
    Descriptors descriptors{program.info};
    const auto word = [](const IR::Value& value, SharpLocation* at) {
        if (value.IsImmediate()) {
            return false;
        }
        const IR::Inst* const inst = value.Inst();
        switch (inst->GetOpcode()) {
        case IR::Opcode::GetUserData:
            *at = static_cast<SharpLocation>(inst->Arg(0).ScalarReg());
            return true;
        case IR::Opcode::ReadConst:
            *at = inst->Flags<SharpLocation>();
            return *at != 0;
        case IR::Opcode::ReadConstBuffer:
            *at = inst->Flags<IR::BufferInstInfo>().flatbuf_off_dw;
            return *at != 0;
        default:
            return false;
        }
    };
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : *block) {
            if (inst.GetOpcode() != IR::Opcode::ReadConst || inst.Flags<SharpLocation>() != 0 || !inst.HasUses()) {
                continue;
            }
            const IR::Inst* const base = inst.Arg(0).TryInst();
            SharpLocation lo{}, hi{};
            if (!base || base->GetOpcode() != IR::Opcode::CompositeConstructU32x2 || !word(base->Arg(0), &lo) ||
                !word(base->Arg(1), &hi)) {
                continue;
            }
            SharpFetch<AmdGpu::Buffer> fetch{};
            fetch.offsets[0] = lo;
            fetch.offsets[1] = hi;
            fetch.immediates[2] = 0x10000;    // NUM_RECORDS, bytes
            fetch.immediates[3] = 0x00024fac; // x y z w, 32 bits
            fetch.load_mask = 3;
            const u32 binding = descriptors.Add(BufferResource{
                .sharp_fetch = fetch,
                .used_types = IR::Type::U32,
                .buffer_type = BufferType::Guest,
                .post_op = SharpFetchPostOp::ConstantPointer,
            });
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            inst.ReplaceUsesWithAndRemove(ir.ReadConstBuffer(ir.Imm32(binding), IR::U32{inst.Arg(1)}, IR::BufferInstInfo{}));
        }
    }
}

""" + text[end:]
(src / "shader_recompiler/ir/passes/resource_patching_pass.cpp").write_text(text)

# 13. A power cut leaves freshly written files with no bytes: a key layout like that counts as missing and is made anew.
edit("input/input_handler.cpp",
     ("""    // Check if the default config exists
    if (!std::filesystem::exists(default_config_file)) {
""", """    // Check if the default config exists
    std::error_code size_ec;
    if (!std::filesystem::exists(default_config_file) || std::filesystem::file_size(default_config_file, size_ec) == 0) {
"""))

# 14. A register read by a computed number (V_MOVRELS): shadPS4 compares the number with every register up to the last one,
# four instructions each. Now the number's range is also found through float arithmetic (floor(clamp(x) * 8) and the like), and
# the value is picked by the bits of the number: N - 1 selects and one comparison per bit.
edit("shader_recompiler/ir/passes/lower_movrel_pass.cpp",
     ("#include <algorithm>\n", "#include <algorithm>\n#include <cmath>\n#include <limits>\n"),
     ("""u32 FindUpperBound(const IR::Value& val, u32 unbounded,
""", """struct FloatRange { // what a value lies in unless it is NaN, and whether it can be NaN
    float lo = -std::numeric_limits<float>::infinity();
    float hi = std::numeric_limits<float>::infinity();
    bool nan = true;
};

FloatRange FindFloatRange(const IR::Value& val, std::unordered_map<const IR::Inst*, FloatRange>& memo, u32 depth = 0) {
    if (depth > 24 || val.IsEmpty()) {
        return {};
    }
    if (val.IsImmediate()) {
        if (val.Type() != IR::Type::F32) {
            return {};
        }
        const float f = val.F32();
        return std::isnan(f) ? FloatRange{} : FloatRange{f, f, false};
    }
    const IR::Inst* inst = val.TryInst();
    if (!inst) {
        return {};
    }
    if (const auto it = memo.find(inst); it != memo.end()) {
        return it->second;
    }
    memo[inst] = {}; // met again on the way: nothing is known
    const auto arg = [&](size_t i) { return FindFloatRange(inst->Arg(i), memo, depth + 1); };
    // The hardware's minimum and maximum give the other operand for a NaN.
    const auto min = [](const FloatRange& a, const FloatRange& b) {
        FloatRange r{std::min(a.lo, b.lo), std::min(a.hi, b.hi), a.nan && b.nan};
        r.hi = a.nan ? std::max(r.hi, b.hi) : r.hi;
        r.hi = b.nan ? std::max(r.hi, a.hi) : r.hi;
        return r;
    };
    const auto max = [](const FloatRange& a, const FloatRange& b) {
        FloatRange r{std::max(a.lo, b.lo), std::max(a.hi, b.hi), a.nan && b.nan};
        r.lo = a.nan ? std::min(r.lo, b.lo) : r.lo;
        r.lo = b.nan ? std::min(r.lo, a.lo) : r.lo;
        return r;
    };
    const auto rounded = [](float lo, float hi, bool nan) {
        if (std::isnan(lo) || std::isnan(hi)) {
            return FloatRange{};
        }
        const float inf = std::numeric_limits<float>::infinity();
        return FloatRange{std::nextafter(lo, -inf), std::nextafter(hi, inf), nan};
    };
    const auto finite = [](const FloatRange& a) { return std::isfinite(a.lo) && std::isfinite(a.hi); };
    FloatRange out{};
    switch (inst->GetOpcode()) {
    case IR::Opcode::FPMin32:
        out = min(arg(0), arg(1));
        break;
    case IR::Opcode::FPMax32:
        out = max(arg(0), arg(1));
        break;
    case IR::Opcode::FPMedTri32: {
        const FloatRange a[3] = {arg(0), arg(1), arg(2)};
        const auto mid = [](float x, float y, float z) { return std::max(std::min(x, y), std::min(std::max(x, y), z)); };
        out = {mid(a[0].lo, a[1].lo, a[2].lo), mid(a[0].hi, a[1].hi, a[2].hi), false};
        const u32 nans = u32(a[0].nan) + u32(a[1].nan) + u32(a[2].nan);
        if (nans > 1) {
            out = {};
        }
        for (u32 i = 0; nans == 1 && i < 3; ++i) {
            if (a[i].nan) { // then it is the minimum of the other two
                const FloatRange rest = min(a[(i + 1) % 3], a[(i + 2) % 3]);
                out.lo = std::min(out.lo, rest.lo);
                out.hi = std::max(out.hi, rest.hi);
            }
        }
        break;
    }
    case IR::Opcode::FPSaturate32:
        out = {0.0f, 1.0f, false};
        break;
    case IR::Opcode::FPMul32: {
        const FloatRange a = arg(0), b = arg(1);
        if (finite(a) && finite(b)) {
            const float p[4] = {a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
            out = rounded(*std::min_element(p, p + 4), *std::max_element(p, p + 4), a.nan || b.nan);
            // a product of numbers that are not negative is not negative either
            out.lo = a.lo >= 0.0f && b.lo >= 0.0f ? std::max(out.lo, 0.0f) : out.lo;
        }
        break;
    }
    case IR::Opcode::FPAdd32: {
        const FloatRange a = arg(0), b = arg(1);
        if (finite(a) && finite(b)) {
            out = rounded(a.lo + b.lo, a.hi + b.hi, a.nan || b.nan);
            out.lo = a.lo >= 0.0f && b.lo >= 0.0f ? std::max(out.lo, 0.0f) : out.lo;
        }
        break;
    }
    case IR::Opcode::FPFloor32:
    case IR::Opcode::FPTrunc32:
    case IR::Opcode::FPCeil32:
    case IR::Opcode::FPRoundEven32: {
        const FloatRange a = arg(0);
        out = {std::floor(a.lo), std::ceil(a.hi), a.nan};
        if (inst->GetOpcode() == IR::Opcode::FPFloor32) {
            out.hi = std::floor(a.hi);
        }
        break;
    }
    case IR::Opcode::SelectF32: {
        const FloatRange a = arg(1), b = arg(2);
        out = {std::min(a.lo, b.lo), std::max(a.hi, b.hi), a.nan || b.nan};
        break;
    }
    default:
        break;
    }
    memo[inst] = out;
    return out;
}

u32 FindUpperBound(const IR::Value& val, u32 unbounded,
"""),
     ("""        case IR::Opcode::UMax32: {
""", """        case IR::Opcode::ConvertS32F32:
        case IR::Opcode::ConvertU32F32: { // a NaN becomes 0
            std::unordered_map<const IR::Inst*, FloatRange> ranges;
            const FloatRange r = FindFloatRange(inst->Arg(0), ranges);
            if (!(r.lo > -1.0f) || !(r.hi < 65536.0f)) {
                return unbounded;
            }
            return std::min(unbounded, r.hi > 0.0f ? static_cast<u32>(r.hi) : 0u);
        }
        case IR::Opcode::UMax32: {
"""),
     ("""                IR::U32 result = ir.GetVectorReg(IR::VectorReg::V0);
                for (u32 i = src_vgprno; i < max_vgprno; ++i) {
                    const IR::U1 cond = ir.IEqual(m0, ir.Imm32(i - src_vgprno));
                    result =
                        IR::U32{ir.Select(cond, ir.GetVectorReg(IR::VectorReg::V0 + i), result)};
                }
""", """                std::vector<IR::U32> picked;
                for (u32 i = src_vgprno; i < max_vgprno; ++i) {
                    picked.push_back(ir.GetVectorReg(IR::VectorReg::V0 + i));
                }
                const u32 count = u32(picked.size());
                for (u32 bit = 0; picked.size() > 1; ++bit) {
                    const IR::U1 odd = ir.INotEqual(ir.BitwiseAnd(m0, ir.Imm32(1u << bit)), ir.Imm32(0));
                    std::vector<IR::U32> half;
                    for (size_t i = 0; i < picked.size(); i += 2) {
                        half.push_back(i + 1 < picked.size() ? IR::U32{ir.Select(odd, picked[i + 1], picked[i])} : picked[i]);
                    }
                    picked = std::move(half);
                }
                IR::U32 result = count ? picked[0] : ir.GetVectorReg(IR::VectorReg::V0);
                if (count && max_m0 >= unbounded) { // past the last register the hardware reads V0
                    result = IR::U32{ir.Select(ir.ILessThan(m0, ir.Imm32(count), false), result, ir.GetVectorReg(IR::VectorReg::V0))};
                }
"""))

# 15. Shaders name pictures and buffers they do not use in this draw; the console never looks at such descriptors, and what is in
# them may be left over from anything (The Order 1886: tile mode 28, a buffer of 16 GB at address 0). The recompiler measured them
# and gave the whole shader up. What cannot be a picture or a buffer of the console is an empty one.
edit("video_core/amdgpu/resource.h",
     ("""    bool Valid() const {
        return type == 0u;
    }
""", """    bool Valid() const {
        return type == 0u && ((base_address >= 0x10000 && !(base_address >> 40)) || !num_records); // no game memory there
    }
"""),
     ("""    bool Valid() const {
        return (type & 0x8u) != 0;
    }
""", """    bool Valid() const {
        if ((type & 0x8u) == 0) {
            return false;
        }
        const u32 tile = u32(tiling_index), fmt = u32(data_format);
        if ((base_address && (base_address < 0x100 || base_address >> 32)) || (tile > 26 && tile != 31) || !fmt || fmt >= NUM_ENTRIES) {
            return false;
        }
        if (IsFmask(static_cast<DataFormat>(fmt))) {
            return true;
        }
        const s32 bits = BITS_PER_BLOCK[fmt];
        const bool macro = IsMacroTiled(GetArrayMode(static_cast<TileMode>(tile)));
        const bool msaa = type >= 14;
        return bits >= 8 && bits <= 128 && !(macro && (bits & (bits - 1))) && (!msaa || last_level <= 3);
    }
"""))

# 16. Buffer instructions with ADDR64 (gfx6/7 only): the address is 64 bits in two vector registers, on top of the V#'s base. The
# recompiler left the registers out and read the V#'s base alone. Compilers use it for structures reached through a pointer: the V#
# has base 0 and no end, the registers hold "pointer from the constants + element * size". The pointer is found among the terms of
# the sum and becomes the base of the binding; what is left of the sum is an ordinary 32-bit offset. (The Order 1886: the sun's shadows.)
edit("shader_recompiler/ir/reg.h",
     ("    BitField<25, 1, u64> format_x_op;\n", "    BitField<25, 1, u64> format_x_op;\n    BitField<26, 1, u64> addr64; // the first two address words are the low and high half of an address\n"))
name = "shader_recompiler/frontend/translate/vector_memory.cpp"
text = (src / name).read_text()
for old, new in (("mubuf.idxen ? ir.GetVectorReg(vaddr) : ir.Imm32(0)", "mubuf.idxen || mubuf.addr64 ? ir.GetVectorReg(vaddr) : ir.Imm32(0)"),
                 ("const IR::U32 voffset = mubuf.offen ? ir.GetVectorReg(voffset_vgpr) : ir.Imm32(0)",
                  "const IR::U32 voffset = mubuf.addr64 ? ir.GetVectorReg(vaddr + 1) : mubuf.offen ? ir.GetVectorReg(voffset_vgpr) : ir.Imm32(0)"),
                 ("    buffer_info.index_enable.Assign(mubuf.idxen);\n",
                  "    buffer_info.index_enable.Assign(mubuf.idxen);\n    buffer_info.addr64.Assign(mubuf.addr64);\n")):
    assert text.count(old) == 3, (name, old, text.count(old))
    text = text.replace(old, new)
(src / name).write_text(text)
edit("shader_recompiler/ir/passes/resource_discover_pass.cpp",
     ('#include "shader_recompiler/ir/ir_emitter.h"\n', '#include "shader_recompiler/ir/ir_emitter.h"\n#include "shader_recompiler/ir/operand_helper.h"\n'),
     ("void DiscoverBufferSharp(IR::Block& block, IR::Inst& inst, ResourceDiscoveryList& resources) {\n", """// The words of the constants that a sum is made of.
static void SumTerms(const IR::Value& value, std::vector<IR::Inst*>& terms, int depth = 0) {
    IR::Inst* const inst = value.IsImmediate() ? nullptr : value.TryInst();
    if (!inst || depth > 8 || terms.size() >= 8) {
        return;
    }
    if (IsSharpSource(inst)) {
        terms.push_back(inst);
        return;
    }
    switch (inst->GetOpcode()) {
    case IR::Opcode::IAdd32:
        SumTerms(inst->Arg(0), terms, depth + 1);
        SumTerms(inst->Arg(1), terms, depth + 1);
        break;
    case IR::Opcode::ReadFirstLane:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
        SumTerms(inst->Arg(0), terms, depth + 1);
        break;
    default:
        break;
    }
}

// Is hi the word that follows lo in the constants?
static bool IsNextWord(const IR::Inst* lo, const IR::Inst* hi) {
    if (lo->GetOpcode() != hi->GetOpcode()) {
        return false;
    }
    if (lo->GetOpcode() == IR::Opcode::GetUserData) {
        return u32(hi->Arg(0).ScalarReg()) == u32(lo->Arg(0).ScalarReg()) + 1;
    }
    return lo->Arg(1).IsImmediate() && hi->Arg(1).IsImmediate() && hi->Arg(1).U32() == lo->Arg(1).U32() + 1;
}

// An instruction with ADDR64: the pointer of the sum, if the V# has no base of its own. The address becomes a 32-bit offset.
static bool Address64(IR::Block& block, IR::Inst& inst, IR::Inst*& base_lo, IR::Inst*& base_hi) {
    auto info = inst.Flags<IR::BufferInstInfo>();
    if (!info.addr64) {
        return false;
    }
    IR::Inst* const handle = inst.Arg(0).Inst();
    const auto none = [](const IR::Value& v, u32 mask) { return v.IsImmediate() && (v.U32() & mask) == 0; };
    const bool pointer = none(handle->Arg(0), ~0u) && none(handle->Arg(1), 0xffffu);
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    IR::U32 offset = IR::GetBufferIndexArg(&inst);
    if (pointer) {
        std::vector<IR::Inst*> low, high;
        SumTerms(offset, low);
        SumTerms(IR::GetBufferVOffsetArg(&inst), high);
        for (IR::Inst* const lo : low) {
            for (IR::Inst* const hi : high) {
                if (!base_lo && IsNextWord(lo, hi)) {
                    base_lo = lo, base_hi = hi;
                }
            }
        }
        if (base_lo) {
            offset = ir.ISub(offset, IR::U32{IR::Value{base_lo}});
        } else {
            LOG_ERROR(Render_Recompiler, "A buffer instruction at a 64-bit address of unknown origin reads zero");
        }
    }
    inst.SetArg(1, ir.CompositeConstruct(ir.Imm32(0u), offset, IR::GetBufferSOffsetArg(&inst)));
    info.index_enable.Assign(0);
    info.voffset_enable.Assign(1);
    info.addr64.Assign(0);
    inst.SetFlags(info);
    return base_lo != nullptr;
}

void DiscoverBufferSharp(IR::Block& block, IR::Inst& inst, ResourceDiscoveryList& resources) {
"""),
     ("""    // Attempt to "see through" various V# access patterns and have binding reproduce them
    if (""", """    IR::Inst* pointer_lo{};
    IR::Inst* pointer_hi{};
    // Attempt to "see through" various V# access patterns and have binding reproduce them
    if (Address64(block, inst, pointer_lo, pointer_hi)) {
        vsharp.post_op = SharpFetchPostOp::ConstantPointer;
        vsharp.dwords[0] = IR::Value{pointer_lo};
        vsharp.dwords[1] = IR::Value{pointer_hi};
        vsharp.dwords[2] = IR::Value{0x40000u};    // NUM_RECORDS, bytes
        vsharp.dwords[3] = IR::Value{0x00024facu}; // x y z w, 32 bits
    } else if ("""))

# 17. A flip whose label is not 1 any more stopped the emulator ("Out of order flip IRQ"). The console's display does not look at the
# label at all: the command stream sets it for the game, the end of the flip clears it. At hundreds of frames a second (Bloodborne's
# titles without the cap) the flip before, of the same buffer, may end between the two. The buffer is in use from here on.
edit("core/libraries/videoout/video_out.cpp",
     ("""            ASSERT_MSG(port->buffer_labels[buf_id] == 1, "Out of order flip IRQ");
""", """            if (port->buffer_labels[buf_id] != 1) {
                LOG_WARNING(Lib_VideoOut, "The label of buffer {} was cleared before its flip", buf_id);
                port->buffer_labels[buf_id] = 1;
            }
"""))

# 18. The recompiler's time (a new shader pair stops the first showing of a scene). An instruction keeps a list of who uses it. To take
# one user out the whole list was walked to its end, although a user is in it once and the last ones to come stand in front: with
# thousands of users of one value (exec, a constant buffer's address) quadratic. The set of living instructions is a flat one now.
edit("shader_recompiler/ir/microinstruction.cpp",
     ("""    used->uses.remove(use);
""", """    for (auto it = used->uses.begin(); it != used->uses.end(); ++it) {
        if (*it == use) {
            used->uses.erase(it);
            break;
        }
    }
"""))
edit("shader_recompiler/ir/passes/dead_code_elimination_pass.cpp",
     ("""#include <unordered_set>
""", """#include <boost/unordered/unordered_flat_set.hpp>
"""),
     ("""    std::unordered_set<IR::Inst*> live;
    std::queue<IR::Inst*> worklist;
""", """    boost::unordered_flat_set<IR::Inst*> live(4096);
    std::queue<IR::Inst*> worklist;
"""))
# Equal instructions of a block were found by comparing each with all before it: quadratic in the length of the block too.
edit("shader_recompiler/ir/passes/expression_elimination.h",
     ("""#include <boost/container/small_vector.hpp>
""", """#include <boost/unordered/unordered_flat_map.hpp>
"""),
     ("""static bool IsIdenticalInst(const IR::Inst* a, const IR::Inst* b) {
    if (a->GetOpcode() != b->GetOpcode()) {
        return false;
    }
    for (size_t i = 0; i < a->NumArgs(); i++) {
        if (a->Arg(i) != b->Arg(i)) {
            return false;
        }
    }
    return true;
}
""", """// The allowed ones have one argument, and nothing else in them counts.
struct LocalCseKey {
    IR::Opcode op;
    IR::Value arg;
    bool operator==(const LocalCseKey& o) const {
        return op == o.op && arg == o.arg;
    }
};
struct LocalCseHash {
    size_t operator()(const LocalCseKey& k) const noexcept {
        const u64 a = k.arg.IsImmediate() ? 1 : reinterpret_cast<u64>(k.arg.Inst()) >> 3;
        return size_t((a * 4 + u64(k.op)) * 0x9e3779b97f4a7c15ull);
    }
};
"""),
     ("""    boost::container::small_vector<IR::Inst*, 8> inst_list;
""", """    boost::unordered_flat_map<LocalCseKey, IR::Inst*, LocalCseHash> first;
"""),
     ("""        const auto it = std::ranges::find_if(
            inst_list, [&](const IR::Inst* b) { return IsIdenticalInst(&inst, b); });
        if (it != inst_list.end()) {
            inst.ReplaceUsesWithAndRemove(IR::Value{*it});
        } else {
            inst_list.emplace_back(&inst);
        }
""", """        const auto [same, is_new] = first.try_emplace(LocalCseKey{inst.GetOpcode(), inst.Arg(0)}, &inst);
        if (!is_new) {
            inst.ReplaceUsesWithAndRemove(IR::Value{same->second});
        }
"""))

# Edge, kill and cut flags of a vertex: there is no way to pass them on, and the translation stopped the whole game at them. Without
# the edge flag a wireframe shows inner edges, without the kill flag a primitive the game wanted gone is drawn.
edit("shader_recompiler/ir/position.h", ("""    case Output::None:
        LOG_WARNING(""", """    case Output::EdgeFlag:
    case Output::KillFlag:
    case Output::GsCutFlag:
        LOG_WARNING(Render_Recompiler, "{} is exported and not passed on", magic_enum::enum_name(output));
        break;
    case Output::None:
        LOG_WARNING("""))

# SET_PREDICATION: packets with the predicate bit count only while the condition holds; COND_EXEC reads its condition after what is
# still queued for it. The condition is looked at when a predicated packet comes, as the PS4 does with its wait hint. The answer of a
# query kind (ZPASS, PRIMCOUNT) is on its way from the GPU then: waiting for it would empty the GPU in the middle of a frame, so the
# packet runs, which is what the hint "draw without waiting" allows as well.
edit("video_core/amdgpu/liverpool.cpp",
     ("""                LOG_WARNING(Render, "Unimplemented IT_SET_PREDICATION");
""", """                const u32* const w = reinterpret_cast<const u32*>(header);
                bcps_pred = count > 1 ? BcpsPredicate{(u64(w[2] & 0xff) << 32) | (w[1] & ~0xfu), w[2] >> 16 & 7, (w[2] >> 8 & 1) != 0} : BcpsPredicate{};
"""),
     ("""            switch (opcode) {
            case PM4ItOpcode::Nop: {
                const auto* nop""", """            if ((header->raw & 1) && bcps_pred.op == 3 && opcode != PM4ItOpcode::SetPredication && !bcps_pred.Runs(rasterizer)) {
                dcb = NextPacket(dcb, count + 1);
                break;
            }
            switch (opcode) {
            case PM4ItOpcode::Nop: {
                const auto* nop"""),
     ("""                const auto skip = *cond_exec->Address() == false;
""", """                if (rasterizer) {
                    rasterizer->BcpsBeforeRead(u64(cond_exec->Address()), 4);
                }
                const auto skip = *reinterpret_cast<const volatile u32*>(cond_exec->Address()) == 0;
"""),
     ("""Liverpool::Task Liverpool::ProcessGraphics(std::span<const u32> dcb,
                                           std""", """struct BcpsPredicate {
    u64 addr = 0;
    u32 op = 0; // 0 off, 1 samples seen, 2 primitives written, 3 a 64-bit value in memory
    bool visible = false; // run while the value is not zero, or while it is

    bool Runs(Native::Rasterizer* rasterizer) const {
        if (!addr) {
            return true;
        }
        if (rasterizer) {
            rasterizer->BcpsBeforeRead(addr, 8);
        }
        return (*reinterpret_cast<const volatile u64*>(addr) != 0) == visible;
    }
};
static BcpsPredicate bcps_pred;

Liverpool::Task Liverpool::ProcessGraphics(std::span<const u32> dcb,
                                           std"""))

# 16. The console's instructions we did not know: bcps_extra.h (see there).
import shutil
tr = "shader_recompiler/frontend/translate/"
shutil.copy(pathlib.Path(__file__).parent / "native/bcps_extra.h", src / tr / "bcps_extra.h")
for file, part in (("translate.cpp", 1), ("data_share.cpp", 2), ("vector_memory.cpp", 3)):
    path = src / tr / file
    path.write_text("#include <limits>\n#include <magic_enum/magic_enum.hpp>\n" + path.read_text() +
                    f"\n#define BCPS_EXTRA_PART {part}\n#include \"shader_recompiler/frontend/translate/bcps_extra.h\"\n#undef BCPS_EXTRA_PART\n")
edit(tr + "translate.h",
     ("    void LogMissingOpcode(const GcnInst& inst);\n", """    void LogMissingOpcode(const GcnInst& inst);
    bool BcpsExtra(const GcnInst& inst);
    bool BcpsScalar(const GcnInst& inst);
    bool BcpsVector(const GcnInst& inst);
    bool BcpsCompare(const GcnInst& inst);
    bool BcpsData(const GcnInst& inst);
    bool BcpsMemory(const GcnInst& inst);
    IR::U1 BcpsClass(const GcnInst& inst, bool wide);
    void BcpsCompared(const GcnInst& inst, const IR::U1& result, bool set_exec);
"""))
edit(tr + "translate.cpp",
     ("void Translator::LogMissingOpcode(const GcnInst& inst) {\n", "void Translator::LogMissingOpcode(const GcnInst& inst) {\n    if (BcpsExtra(inst)) {\n        return;\n    }\n"),
     ("""    case InstCategory::DebugProfile:
        break;
    default:
        UNREACHABLE();
""", """    case InstCategory::DebugProfile:
        break;
    default:
        LogMissingOpcode(inst);
"""))
edit(tr + "vector_alu.cpp",
     ("""    const auto unpacked = ir.UnpackUint2x32(ir.Ballot(did_overflow));
    const IR::U32 lo{ir.CompositeExtract(unpacked, 0U)};
    const IR::U32 hi{ir.CompositeExtract(unpacked, 1U)};
    ir.SetVccLo(lo);
    ir.SetVccHi(hi);
}
""", "    SetDst64(inst.dst[1], ir.Ballot(did_overflow)); // always a VOP3B, with a register of its own for it\n}\n"))
text = (src / tr / "vector_alu.cpp").read_text()
begin = text.index("void Translator::V_CMP_CLASS_F32(const GcnInst& inst) {")
end = text.index("// VOP3a", begin)
(src / tr / "vector_alu.cpp").write_text(text[:begin] + "void Translator::V_CMP_CLASS_F32(const GcnInst& inst) {\n    BcpsCompared(inst, BcpsClass(inst, false), false);\n}\n\n" + text[end:])
edit(tr + "data_share.cpp", ("    SetDst(inst.dst[0], original_val);\n}\n\nvoid Translator::DS_CMPST(", "}\n\nvoid Translator::DS_CMPST("))
edit(tr + "scalar_flow.cpp",
     ("""        S_SENDMSG(inst);
        return;
    default:
        UNREACHABLE();
""", """        S_SENDMSG(inst);
        return;
    default:
        LogMissingOpcode(inst);
"""),
     ("        UNREACHABLE_MSG(\"Unsupported S_GETREG_B32 register={} offset={} width={}\", register_id,\n                        offset, width);\n",
      "        LOG_WARNING(Render_Recompiler, \"S_GETREG_B32 register={} offset={} width={}: zero\", register_id, offset, width);\n"),
     ("""    case SendMsgSimm::Message::GsDone: {
        break;
    }
    default:
        UNREACHABLE();
""", """    case SendMsgSimm::Message::GsDone: {
        break;
    }
    default: // to the processor or the driver: nobody listens
        break;
"""))
edit(tr + "vector_memory.cpp",
     ("return ir.ImageAtomicExchange(handle, body, value, {});", "return ir.ImageAtomicExchange(handle, body, value, info);"),
     ("""        case AtomicOp::Add:
            return ir.ImageAtomicIAdd(handle, body, value, info);
""", """        case AtomicOp::Add:
            return ir.ImageAtomicIAdd(handle, body, value, info);
        case AtomicOp::Sub:
            return ir.ImageAtomicIAdd(handle, body, ir.INeg(IR::U32{value}), info);
"""),
     ("""        case AtomicOp::CmpSwap: {
            const IR::Value cmp_val = ir.GetVectorReg(vdata + 1);
            return ir.BufferAtomicCmpSwap(""", """        case AtomicOp::CmpSwap: {
            const IR::Value cmp_val = std::is_same_v<T, IR::U64>
                                          ? IR::Value{ir.PackUint2x32(ir.CompositeConstruct(ir.GetVectorReg(vdata + 2), ir.GetVectorReg(vdata + 3)))}
                                          : IR::Value{ir.GetVectorReg(vdata + 1)};
            return ir.BufferAtomicCmpSwap("""),
     ("""        case AtomicOp::Add:
            return ir.BufferAtomicIAdd(""", """        case AtomicOp::Sub:
            return ir.BufferAtomicISub(handle, address, vdata_val, buffer_info);
        case AtomicOp::Add:
            return ir.BufferAtomicIAdd("""),
     ("""        if constexpr (std::is_same_v<T, IR::U64>) {
            UNREACHABLE();
        } else {
            ir.SetVectorReg(vdata, T{original_val});
""", """        if constexpr (std::is_same_v<T, IR::U64>) {
            const IR::Value two = ir.UnpackUint2x32(IR::U64{original_val});
            ir.SetVectorReg(vdata, IR::U32{ir.CompositeExtract(two, 0)});
            ir.SetVectorReg(vdata + 1, IR::U32{ir.CompositeExtract(two, 1)});
        } else {
            ir.SetVectorReg(vdata, T{original_val});
"""))
# The legacy logarithm and power of two have numbers but no entry in the table of operands.
edit("shader_recompiler/frontend/format.cpp",
     ("""    // 68 = V_MOVRELSD_B32
    {InstClass::VectorMovRel, InstCategory::VectorALU, 1, 1, ScalarType::Uint32,
     ScalarType::Uint32},
    {},
    {},
""", """    // 68 = V_MOVRELSD_B32
    {InstClass::VectorMovRel, InstCategory::VectorALU, 1, 1, ScalarType::Uint32,
     ScalarType::Uint32},
    // 69 = V_LOG_LEGACY_F32, 70 = V_EXP_LEGACY_F32
    {InstClass::VectorFpTran32, InstCategory::VectorALU, 1, 1, ScalarType::Float32, ScalarType::Float32},
    {InstClass::VectorFpTran32, InstCategory::VectorALU, 1, 1, ScalarType::Float32, ScalarType::Float32},
"""),
     ("""     // 452 = V_MOVRELSD_B32
     {InstClass::VectorMovRel, InstCategory::VectorALU, 1, 1, ScalarType::Uint32,
      ScalarType::Uint32},
     {},
     {},
""", """     // 452 = V_MOVRELSD_B32
     {InstClass::VectorMovRel, InstCategory::VectorALU, 1, 1, ScalarType::Uint32,
      ScalarType::Uint32},
     {InstClass::VectorFpTran32, InstCategory::VectorALU, 1, 1, ScalarType::Float32, ScalarType::Float32},
     {InstClass::VectorFpTran32, InstCategory::VectorALU, 1, 1, ScalarType::Float32, ScalarType::Float32},
"""))
# The fourfold sums of distances have a number and no kind.
edit("shader_recompiler/frontend/format.cpp",
     ("""     // 370 = V_QSAD_U8
     {InstClass::Undefined, InstCategory::Undefined, 3""", """     // 370 = V_QSAD_U8
     {InstClass::VectorIntGraph, InstCategory::VectorALU, 3"""),
     ("""     // 371 = V_MQSAD_U8
     {InstClass::Undefined, InstCategory::Undefined, 3""", """     // 371 = V_MQSAD_U8
     {InstClass::VectorIntGraph, InstCategory::VectorALU, 3"""))
# An instruction without operand types in the table made the decoder give the shader up before anyone looked at the instruction.
edit("shader_recompiler/frontend/decode.cpp",
     ("""    ASSERT_MSG(instFormat.src_type != ScalarType::Undefined &&
                   instFormat.dst_type != ScalarType::Undefined,
               "Instruction format table incomplete for opcode {} ({}, encoding = 0x{:x})",
               magic_enum::enum_name(m_instruction.opcode), u32(m_instruction.opcode),
               u32(encoding));
""", """    if (instFormat.src_type == ScalarType::Undefined || instFormat.dst_type == ScalarType::Undefined) {
        const auto like = [&](InstCategory category, u32 sources) {
            instFormat.inst_category = instFormat.inst_category == InstCategory::Undefined ? category : instFormat.inst_category;
            instFormat.src_count = instFormat.src_count ? instFormat.src_count : sources;
        };
        switch (encoding) {
        case InstEncoding::DS:
            like(InstCategory::DataShare, 3);
            break;
        case InstEncoding::SMRD:
            like(InstCategory::ScalarMemory, 1);
            break;
        case InstEncoding::MUBUF:
        case InstEncoding::MTBUF:
        case InstEncoding::MIMG:
            like(InstCategory::VectorMemory, 4);
            break;
        case InstEncoding::VOP3:
            like(InstCategory::VectorALU, 3);
            break;
        case InstEncoding::VOP2:
        case InstEncoding::VOPC:
            like(InstCategory::VectorALU, 2);
            break;
        case InstEncoding::VOP1:
            like(InstCategory::VectorALU, 1);
            break;
        case InstEncoding::SOP2:
        case InstEncoding::SOPC:
            like(InstCategory::ScalarALU, 2);
            break;
        case InstEncoding::SOP1:
            like(InstCategory::ScalarALU, 1);
            break;
        default:
            like(InstCategory::FlowControl, 0);
            break;
        }
        instFormat.src_type = instFormat.src_type == ScalarType::Undefined ? ScalarType::Uint32 : instFormat.src_type;
        instFormat.dst_type = instFormat.dst_type == ScalarType::Undefined ? ScalarType::Uint32 : instFormat.dst_type;
    }
"""))
# A part of a shader under a narrowed EXEC mask is a block of its own. That was known for the ways the console's compiler narrows it;
# now for any instruction that writes the mask, and any such instruction ends the part before it.
edit("shader_recompiler/frontend/control_flow_graph.cpp",
     ("void CFG::SplitDivergenceScopes() {\n", """// Writes EXEC as an ordinary result, other than by a plain restore (move, or, whole quads).
static bool WritesExec(const GcnInst& inst, bool restores) {
    // One half of it (32 bits): neither a plain narrowing nor a plain restore, so what follows is a part of its own.
    if (inst.dst_count && (inst.dst[0].field == OperandField::ExecHi ||
                           (inst.dst[0].field == OperandField::ExecLo &&
                            (inst.dst[0].type == ScalarType::Uint32 || inst.dst[0].type == ScalarType::Sint32)))) {
        return true;
    }
    switch (inst.opcode) {
    case Opcode::S_AND_SAVEEXEC_B64:
    case Opcode::S_OR_SAVEEXEC_B64:
    case Opcode::S_XOR_SAVEEXEC_B64:
    case Opcode::S_ANDN2_SAVEEXEC_B64:
    case Opcode::S_ORN2_SAVEEXEC_B64:
    case Opcode::S_NAND_SAVEEXEC_B64:
    case Opcode::S_NOR_SAVEEXEC_B64:
    case Opcode::S_XNOR_SAVEEXEC_B64:
        return true;
    case Opcode::S_OR_B64:
    case Opcode::S_WQM_B64:
        return restores && inst.dst[0].field == OperandField::ExecLo;
    case Opcode::S_AND_B64:
    case Opcode::S_XOR_B64:
    case Opcode::S_ANDN2_B64:
    case Opcode::S_ORN2_B64:
    case Opcode::S_NAND_B64:
    case Opcode::S_NOR_B64:
    case Opcode::S_XNOR_B64:
    case Opcode::S_NOT_B64:
    case Opcode::S_CSELECT_B64:
        return inst.dst[0].field == OperandField::ExecLo;
    default:
        return false;
    }
}

void CFG::SplitDivergenceScopes() {
"""),
     ("""               (inst.opcode == Opcode::S_ANDN2_B64 && inst.dst[0].field == OperandField::ExecLo) ||
               inst.IsCmpx();
""", """               WritesExec(inst, false) || inst.IsCmpx();
"""),
     ("""               (inst.opcode == Opcode::S_ANDN2_B64 && inst.dst[0].field == OperandField::ExecLo);
    };

    for""", """               WritesExec(inst, true) || inst.IsCmpx(); // a second narrowing ends the part under the first one
    };

    for"""),
     ("                    s32 curr_end = index;\n", "                    s32 curr_end = is_close && inst.IsCmpx() ? index - 1 : index; // it opens the next part itself\n"))
# Sampling: the clamp of the level of detail (_CL: "not finer than this", for pictures only partly in memory) reaches the GPU, with
# or without derivatives; a comparison with derivatives (_C_D) compares; an offset known only when the shader runs was dropped with a
# warning, the GPU takes it like a constant one.
edit("shader_recompiler/ir/opcodes.h", ("std::array<Type, 6> arg_types;", "std::array<Type, 7> arg_types;"))
edit("shader_recompiler/ir/microinstruction.h", ("std::array<Value, 6> args;", "std::array<Value, 7> args;"),
     ("sizeof(Inst) <= 184", "sizeof(Inst) <= 200"))
edit("shader_recompiler/ir/opcodes.inc",
     ("OPCODE(ImageSampleImplicitLod,                              F32x4,          Opaque,         F32x4,          F32,            Opaque,                         )",
      "OPCODE(ImageSampleImplicitLod,                              F32x4,          Opaque,         F32x4,          F32,            Opaque,         F32,            )"),
     ("OPCODE(ImageSampleDrefImplicitLod,                          F32x4,          Opaque,         Opaque,         F32,            F32,            Opaque,         )",
      "OPCODE(ImageSampleDrefImplicitLod,                          F32x4,          Opaque,         Opaque,         F32,            F32,            Opaque,         F32, )"),
     ("OPCODE(ImageGradient,                                       F32x4,          Opaque,         Opaque,         Opaque,         Opaque,         Opaque,         F32,          )",
      "OPCODE(ImageGradient,                                       F32x4,          Opaque,         Opaque,         Opaque,         Opaque,         Opaque,         F32,            F32, )"))
edit("shader_recompiler/ir/ir_emitter.h",
     ("""                                               const F32& bias, const Value& offset,
                                               TextureInstInfo info);""", """                                               const F32& bias, const Value& offset, const F32& lod_clamp,
                                               TextureInstInfo info);"""),
     ("""                                                   const F32& dref, const F32& bias,
                                                   const Value& offset, TextureInstInfo info);""", """                                                   const F32& dref, const F32& bias,
                                                   const Value& offset, const F32& lod_clamp, TextureInstInfo info);"""),
     ("""                                      const Value& offset, const F32& lod_clamp,
                                      TextureInstInfo info);""", """                                      const Value& offset, const F32& lod_clamp, const F32& dref,
                                      TextureInstInfo info);"""))
edit("shader_recompiler/ir/ir_emitter.cpp",
     ("""                                        const Value& offset, TextureInstInfo info) {
    return Inst(Opcode::ImageSampleImplicitLod, Flags{info}, handle, coords, bias, offset);""", """                                        const Value& offset, const F32& lod_clamp, TextureInstInfo info) {
    return Inst(Opcode::ImageSampleImplicitLod, Flags{info}, handle, coords, bias, offset, lod_clamp);"""),
     ("""                                            const F32& dref, const F32& bias, const Value& offset,
                                            TextureInstInfo info) {
    return Inst(Opcode::ImageSampleDrefImplicitLod, Flags{info}, handle, coords, dref, bias,
                offset);""", """                                            const F32& dref, const F32& bias, const Value& offset,
                                            const F32& lod_clamp, TextureInstInfo info) {
    return Inst(Opcode::ImageSampleDrefImplicitLod, Flags{info}, handle, coords, dref, bias,
                offset, lod_clamp);"""),
     ("const Value& offset, const F32& lod_clamp, TextureInstInfo info) {\n    return Inst(Opcode::ImageGradient",
      "const Value& offset, const F32& lod_clamp, const F32& dref, TextureInstInfo info) {\n    return Inst(Opcode::ImageGradient"),
     ("                offset, lod_clamp);\n}\n\nValue IREmitter::ImageRead(", "                offset, lod_clamp, dref);\n}\n\nValue IREmitter::ImageRead("))
edit("shader_recompiler/ir/passes/resource_patching_pass.cpp",
     ("                                    lod_clamp, inst_info);", "                                    lod_clamp, dref, inst_info);"),
     ("ir.ImageSampleDrefImplicitLod(handle, coords, dref, bias, offset, inst_info)", "ir.ImageSampleDrefImplicitLod(handle, coords, dref, bias, offset, lod_clamp, inst_info)"),
     ("ir.ImageSampleImplicitLod(handle, coords, bias, offset, inst_info)", "ir.ImageSampleImplicitLod(handle, coords, bias, offset, lod_clamp, inst_info)"),
     ("""                        : inst_info.force_level0 ? ir.Imm32(0.0f)
""", """                        : inst_info.force_level0 || inst_info.is_gather && info.hw_stage != HwStage::Fragment ? ir.Imm32(0.0f)
"""))
for file, end in (("backend/spirv/emit_spirv_instructions.h", ";"), ("backend/spirv/emit_spirv_image.cpp", " {")):
    edit("shader_recompiler/" + file,
         ("Id EmitImageSampleImplicitLod(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id bias,\n                              const IR::Value& offset)" + end,
          "Id EmitImageSampleImplicitLod(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id bias,\n                              const IR::Value& offset, Id lod_clamp)" + end),
         ("                                  Id bias, const IR::Value& offset)" + end, "                                  Id bias, const IR::Value& offset, Id lod_clamp)" + end),
         ("Id derivatives_dy, const IR::Value& offset, const IR::Value& lod_clamp)" + end, "Id derivatives_dy, const IR::Value& offset, Id lod_clamp, Id dref)" + end))
path = src / "shader_recompiler/backend/spirv/emit_spirv_image.cpp"
text = path.read_text()
old = "    operands.Add(spv::ImageOperandsMask::Bias, bias);\n    operands.AddOffset(ctx, texture.view_type, offset);\n"
assert text.count(old) == 2, text.count(old)
text = text.replace(old, old + "    operands.AddClamp(ctx, lod_clamp);\n")
path.write_text(text)
edit("shader_recompiler/backend/spirv/emit_spirv_image.cpp",
     ("struct ImageOperands {\n", """struct ImageOperands {
    void AddClamp(EmitContext& ctx, Id lod_clamp) {
        if (Sirit::ValidId(lod_clamp)) {
            ctx.AddCapability(spv::Capability::MinLod);
            Add(spv::ImageOperandsMask::MinLod, lod_clamp);
        }
    }
"""),
     ("""            if (!can_use_runtime_offsets) {
                LOG_WARNING(Render_Vulkan,
                            "Runtime offset provided to unsupported image sample instruction");
                return;
            }
""", ""),
     ("""    operands.AddDerivatives(ctx, texture.view_type, derivatives_dx, derivatives_dy);
    operands.AddOffset(ctx, texture.view_type, offset);
""", """    operands.AddDerivatives(ctx, texture.view_type, derivatives_dx, derivatives_dy);
    operands.AddOffset(ctx, texture.view_type, offset);
    operands.AddClamp(ctx, lod_clamp);
    if (Sirit::ValidId(dref)) {
        const Id one = ctx.OpImageSampleDrefExplicitLod(texture.data_types->Get(1), sampled_image, fixed_coords, dref,
                                                        operands.mask, operands.operands);
        return ctx.OpCompositeConstruct(ctx.F32[4], texture.is_integer ? ctx.OpBitcast(ctx.F32[1], one) : one, ctx.f32_zero_value,
                                        ctx.f32_zero_value, ctx.f32_zero_value);
    }
"""))
# New operations: an exchange in shared memory, and 64 bits for the buffer atomics that had 32 only.
SAME = {"SharedAtomicXor32": ["SharedAtomicSwap32"], "SharedAtomicXor64": ["SharedAtomicSwap64"],
        "BufferAtomicUMax64": ["BufferAtomicISub64", "BufferAtomicAnd64", "BufferAtomicOr64", "BufferAtomicXor64", "BufferAtomicSwap64", "BufferAtomicCmpSwap64"]}
for file in ("ir/passes/shader_info_collection_pass.cpp", "ir/passes/resource_patching_pass.cpp", "ir/passes/resource_pass.h", "ir/microinstruction.cpp",
             "ir/passes/shared_memory_simplify_pass.cpp", "ir/passes/shared_memory_to_storage_pass.cpp", "ir/opcodes.inc", "backend/spirv/emit_spirv_instructions.h"):
    path = src / "shader_recompiler" / file
    text = path.read_text()
    # In this one only the lists: the place that turns each operation into its buffer twin follows below.
    stop = text.index("void SharedMemoryToStoragePass(") if file.endswith("storage_pass.cpp") else len(text)
    out = []
    for line in text[:stop].splitlines(keepends=True):
        out.append(line)
        for known, new in SAME.items():
            if known + ":" in line or known + "," in line or "Emit" + known + "(" in line:
                for name in new:
                    copy = line.replace(known, name)
                    if name.endswith("CmpSwap64"):
                        copy = copy.replace("Id value);", "Id value, Id cmp_value);").replace("U64                                             )", "U64,            U64                             )")
                    out.append(copy)
    path.write_text("".join(out) + text[stop:])
edit("shader_recompiler/ir/passes/shared_memory_to_storage_pass.cpp",
     ("""            case IR::Opcode::SharedAtomicCmpSwap32:
            case IR::Opcode::SharedAtomicCmpSwap64:
                inst""", """            case IR::Opcode::SharedAtomicSwap32:
            case IR::Opcode::SharedAtomicSwap64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicSwap(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicCmpSwap32:
            case IR::Opcode::SharedAtomicCmpSwap64:
                inst"""))
edit("shader_recompiler/ir/ir_emitter.h",
     ("    [[nodiscard]] U32U64 SharedAtomicXor(", "    [[nodiscard]] U32U64 SharedAtomicSwap(const U32& address, const U32U64& data, bool is_gds);\n    [[nodiscard]] U32U64 SharedAtomicXor("))
edit("shader_recompiler/ir/ir_emitter.cpp",
     ("U32U64 IREmitter::SharedAtomicXor(", """U32U64 IREmitter::SharedAtomicSwap(const U32& address, const U32U64& data, bool is_gds) {
    if (data.Type() == Type::U64) {
        return Inst<U64>(Opcode::SharedAtomicSwap64, Flags{is_gds}, address, data);
    }
    return Inst<U32>(Opcode::SharedAtomicSwap32, Flags{is_gds}, address, data);
}

U32U64 IREmitter::SharedAtomicXor("""),
     *((f"    return Inst(Opcode::BufferAtomic{n}32, Flags{{info}}, handle, address, {a});",
        f"    return Inst({t}.Type() == Type::U64 ? Opcode::BufferAtomic{n}64 : Opcode::BufferAtomic{n}32, Flags{{info}}, handle, address, {a});")
       for n, a, t in (("ISub", "value", "value"), ("And", "value", "value"), ("Or", "value", "value"), ("Xor", "value", "value"), ("Swap", "value", "value"),
                       ("CmpSwap", "vdata, cmp_value", "vdata"))))
edit("shader_recompiler/backend/spirv/emit_spirv_atomic.cpp",
     ("Id EmitBufferAtomicInc32(", """Id EmitSharedAtomicSwap32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitSharedAtomicSwap64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicExchange);
}

""" + "".join(f"""Id EmitBufferAtomic{n}64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {{
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomic{o});
}}

""" for n, o in (("ISub", "ISub"), ("And", "And"), ("Or", "Or"), ("Xor", "Xor"), ("Swap", "Exchange"))) + """Id EmitBufferAtomicCmpSwap64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value, Id cmp_value) {
    const Id ptr = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return ctx.OpAtomicCompareExchange(ctx.U64, ptr, scope, semantics, semantics, value, cmp_value);
}

Id EmitBufferAtomicInc32("""))

# 17. Scratch memory. A shader that runs out of registers keeps values in a buffer with "add thread id" and swizzle, at the wave's own
# place, an offset the hardware leaves in the register behind the system values. That register is never written in the shader and so
# undefined here: the mark by which such an access is known. What only the thread itself can see becomes an array of its own; the
# compiler takes it apart into registers. An index that is computed gets SCRATCH_WORDS of room at least.
edit("shader_recompiler/ir/opcodes.inc",
     ("// Shared atomic operations\n", """// Scratch memory of a thread, by words
OPCODE(LoadScratchU32,                                      U32,            U32,                                                                            )
OPCODE(WriteScratchU32,                                     Void,           U32,            U32,                                                            )

// Shared atomic operations
"""))
edit("shader_recompiler/ir/microinstruction.cpp", ("    case Opcode::StoreBufferU8:\n", "    case Opcode::WriteScratchU32:\n    case Opcode::StoreBufferU8:\n"))
edit("shader_recompiler/ir/ir_emitter.h",
     ("    void WriteSharedU32Scratch(const U32& value, const U32& offset);\n", """    void WriteSharedU32Scratch(const U32& value, const U32& offset);
    [[nodiscard]] U32 LoadScratch(const U32& word) {
        return Inst<U32>(Opcode::LoadScratchU32, word);
    }
    void WriteScratch(const U32& word, const U32& value) {
        Inst(Opcode::WriteScratchU32, word, value);
    }
"""))
edit("shader_recompiler/info.h", ("struct Info : InfoPersistent {\n", "struct Info : InfoPersistent {\n    u32 bcps_scratch_words{}; // of one thread\n"))
edit("shader_recompiler/backend/spirv/emit_spirv_instructions.h",
     ("Id EmitLoadSharedU32(", "Id EmitLoadScratchU32(EmitContext& ctx, Id word);\nvoid EmitWriteScratchU32(EmitContext& ctx, Id word, Id value);\nId EmitLoadSharedU32("))
edit("shader_recompiler/backend/spirv/spirv_emit_context.h",
     ("    template <bool global = true>\n    [[nodiscard]] Id DefineVar(Id type,", "    Id bcps_scratch{};\n    template <bool global = true>\n    [[nodiscard]] Id DefineVar(Id type,"))
edit("shader_recompiler/backend/spirv/emit_spirv_shared_memory.cpp",
     ("Id EmitLoadSharedU32(EmitContext& ctx", """static Id ScratchWord(EmitContext& ctx, Id word) {
    if (!Sirit::ValidId(ctx.bcps_scratch)) {
        const Id array = ctx.TypeArray(ctx.U32[1], ctx.ConstU32(ctx.info.bcps_scratch_words));
        ctx.bcps_scratch = ctx.AddLocalVariable(ctx.TypePointer(spv::StorageClass::Function, array), spv::StorageClass::Function);
    }
    return ctx.OpAccessChain(ctx.TypePointer(spv::StorageClass::Function, ctx.U32[1]), ctx.bcps_scratch, word);
}

Id EmitLoadScratchU32(EmitContext& ctx, Id word) {
    return ctx.OpLoad(ctx.U32[1], ScratchWord(ctx, word));
}

void EmitWriteScratchU32(EmitContext& ctx, Id word, Id value) {
    ctx.OpStore(ScratchWord(ctx, word), value);
}

Id EmitLoadSharedU32(EmitContext& ctx"""))
edit("shader_recompiler/ir/passes/resource_patching_pass.cpp",
     ("""void PatchBufferSharp(const ResourceDiscovery& resource, Info& info, Descriptors& descriptors,
                      const Profile& profile) {
    IR::Inst& inst = *resource.user;

""", """// true: an access to scratch memory, and it is done.
static bool PatchScratch(const ResourceDiscovery& resource, Info& info) {
    IR::Inst& inst = *resource.user;
    if (inst.GetOpcode() == IR::Opcode::ReadConstBuffer || IsBufferAtomic(inst)) {
        return false;
    }
    const IR::U32 wave = IR::GetBufferSOffsetArg(&inst);
    if (wave.IsImmediate() || wave.Inst()->GetOpcode() != IR::Opcode::UndefU32) {
        return false;
    }
    BufferResource res{.sharp_fetch = ConstructSharpFetch<AmdGpu::Buffer>(resource.sharps[0]),
                       .post_op = resource.sharps[0].post_op,
                       .post_op_dw1_mask = resource.sharps[0].post_op_data.dw1_mask,
                       .post_op_dw2_shift = resource.sharps[0].post_op_data.dw2_shift};
    const AmdGpu::Buffer buffer = res.GetSharp(info);
    if (!buffer.add_tid_enable || !buffer.swizzle_enable) {
        return false;
    }
    static constexpr u32 SCRATCH_WORDS = 64, MOST = 1024;
    const auto flags = inst.Flags<IR::BufferInstInfo>();
    ASSERT_MSG(!flags.index_enable, "scratch memory by index");
    const bool store = IsBufferStore(inst);
    u32 n = 0;
    bool real = false;
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferF32:
    case IR::Opcode::StoreBufferF32:
        real = true;
        [[fallthrough]];
    case IR::Opcode::LoadBufferU32:
    case IR::Opcode::StoreBufferU32:
        n = 1;
        break;
    case IR::Opcode::LoadBufferF32x2:
    case IR::Opcode::StoreBufferF32x2:
        real = true;
        [[fallthrough]];
    case IR::Opcode::LoadBufferU32x2:
    case IR::Opcode::StoreBufferU32x2:
        n = 2;
        break;
    case IR::Opcode::LoadBufferF32x3:
    case IR::Opcode::StoreBufferF32x3:
        real = true;
        [[fallthrough]];
    case IR::Opcode::LoadBufferU32x3:
    case IR::Opcode::StoreBufferU32x3:
        n = 3;
        break;
    case IR::Opcode::LoadBufferF32x4:
    case IR::Opcode::StoreBufferF32x4:
        real = true;
        [[fallthrough]];
    case IR::Opcode::LoadBufferU32x4:
    case IR::Opcode::StoreBufferU32x4:
        n = 4;
        break;
    default:
        UNREACHABLE_MSG("scratch memory by {}", inst.GetOpcode());
    }
    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    const u32 fixed = u32(flags.inst_offset.Value());
    IR::U32 word = ir.Imm32(fixed / 4);
    u32 end = fixed / 4 + n;
    if (flags.voffset_enable) {
        const IR::U32 offset = IR::GetBufferVOffsetArg(&inst);
        if (offset.IsImmediate()) {
            word = ir.Imm32((fixed + offset.U32()) / 4);
            end = word.U32() + n;
        } else {
            word = ir.ShiftRightLogical(ir.IAdd(offset, ir.Imm32(fixed)), ir.Imm32(2));
            end = std::max(end, SCRATCH_WORDS);
        }
    }
    ASSERT_MSG(end <= MOST, "{} words of scratch memory", end);
    info.bcps_scratch_words = std::max(info.bcps_scratch_words, end);
    std::array<IR::Value, 4> v;
    for (u32 i = 0; i < n; ++i) {
        const IR::U32 at = i ? IR::U32{ir.IAdd(word, ir.Imm32(i))} : word;
        if (store) {
            const IR::Value all = inst.Arg(IR::StoreBufferArgs::Data);
            const IR::Value part = n == 1 ? all : ir.CompositeExtract(all, i);
            ir.WriteScratch(at, real ? ir.BitCast<IR::U32>(IR::F32{part}) : IR::U32{part});
        } else {
            const IR::U32 got = ir.LoadScratch(at);
            v[i] = real ? IR::Value{ir.BitCast<IR::F32>(got)} : IR::Value{got};
        }
    }
    if (store) {
        inst.Invalidate();
    } else {
        inst.ReplaceUsesWith(n == 1   ? v[0]
                             : n == 2 ? ir.CompositeConstruct(v[0], v[1])
                             : n == 3 ? ir.CompositeConstruct(v[0], v[1], v[2])
                                      : ir.CompositeConstruct(v[0], v[1], v[2], v[3]));
        inst.Invalidate();
    }
    return true;
}

void PatchBufferSharp(const ResourceDiscovery& resource, Info& info, Descriptors& descriptors,
                      const Profile& profile) {
    IR::Inst& inst = *resource.user;
    if (PatchScratch(resource, info)) {
        return;
    }

"""))

# 19. A game asks for the console's address now and then (Horizon does it from a worker its main thread waits for). The emulator opened a
# real connection to a server on the internet each time to learn it: up to 600 ms over a weak Wi-Fi, and the picture stood. A datagram
# socket picks the same local address without sending anything.
edit("core/libraries/net/net_util.cpp", ("""    std::scoped_lock lock{m_mutex};

    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
""", """    std::scoped_lock lock{m_mutex};

    auto sockfd = socket(AF_INET, SOCK_DGRAM, 0); // BCPS: connecting sends nothing and does not wait
"""))

# 20. Which elements of a buffer a vertex shader reads. When every access goes by the number of the vertex (or of the instance), plain or
# plus one word known when the draw is made (user data, or a constant shadPS4 has read for it), a draw reads no more than its own vertices, however big the game made the buffer (God of War: one of
# 8.5 MB for all it draws itself). bcps_mt.c then copies those alone at the end of a frame, and the game need not wait for the GPU.
edit("shader_recompiler/resource.h",
     ("    u32 post_op_dw2_shift{};\n", """    u32 post_op_dw2_shift{};
    u8 by{};          // 0 not known, 1 by the vertex's number, 2 by the instance's, 4 some other way
    s16 by_at{-1};    // plus this word of the flat buffer (its first 16 are the user data)
    u8 reach{};       // to so many words past the element's beginning
"""))
edit("shader_recompiler/ir/passes/resource_patching_pass.cpp",
     ("void PatchBufferArgs(IR::Inst& inst, Info& info) {\n", """static void NoteElements(const IR::Inst& inst, BufferResource& res) {
    u8 by = 4;
    s16 at = -1;
    u32 reach = 0;
    if (inst.GetOpcode() != IR::Opcode::ReadConstBuffer && !IsBufferAtomic(inst)) {
        const auto flags = inst.Flags<IR::BufferInstInfo>();
        const IR::U32 soffset = IR::GetBufferSOffsetArg(&inst);
        const auto number = [](const IR::Value& v) -> u8 {
            const IR::Inst* const i = v.TryInst();
            if (!i || i->GetOpcode() != IR::Opcode::GetAttributeU32) {
                return 4;
            }
            return i->Arg(0).Attribute() == IR::Attribute::VertexId ? 1 : i->Arg(0).Attribute() == IR::Attribute::InstanceId ? 2 : 4;
        };
        if (flags.index_enable && !flags.voffset_enable && soffset.IsImmediate()) {
            const IR::Value index = IR::GetBufferIndexArg(&inst);
            by = number(index);
            if (const IR::Inst* const sum = index.TryInst(); sum && sum->GetOpcode() == IR::Opcode::IAdd32) {
                for (u32 k = 0; k < 2; k++) {
                    const IR::Inst* const c = sum->Arg(k).TryInst();
                    const s16 known = !c ? -1
                                      : c->GetOpcode() == IR::Opcode::GetUserData ? static_cast<s16>(c->Arg(0).ScalarReg())
                                      : c->GetOpcode() == IR::Opcode::ReadConst && c->Flags<u16>() ? static_cast<s16>(c->Flags<u16>()) : -1;
                    if (known >= 0 && number(sum->Arg(k ^ 1)) != 4) {
                        by = number(sum->Arg(k ^ 1));
                        at = known;
                    }
                }
            }
            reach = (soffset.U32() + flags.inst_offset.Value() + 16 + 3) / 4;
        }
    }
    if (by == 4 || reach > 255 || (res.by && (res.by != by || res.by_at != at))) {
        res.by = 4;
    } else {
        res.by = by, res.by_at = at, res.reach = std::max(res.reach, static_cast<u8>(reach));
    }
}

void PatchBufferArgs(IR::Inst& inst, Info& info) {
    NoteElements(inst, info.buffers[inst.Arg(0).U32()]);
"""))

# 21. sceAudioOutOutputs took the locks of all its ports and slept with them until each was empty, and the next call took them again at once: they
# were held nearly all of the time. Another thread that only asks for a port's state got in by luck. In God of War that is the sound library's event thread, and it
# has a lock of the game while it asks: the main thread, and the picture with it, stood for 6 s to over a minute in one of four loads (29 December).
# Now a port is waited for with its own lock alone, and all are taken together only to copy.
edit("core/libraries/audio/audioout.cpp",
     ("""    std::vector<std::unique_lock<std::mutex>> locks;
    ports.reserve(num);
    locks.reserve(num);
""", """    ports.reserve(num);
"""),
     ("""            locks.emplace_back(port->mutex);

            // Check consistent buffer size
""", """
            // Check consistent buffer size
"""),
     ("""    // Wait for all ports to be ready
    for (u32 i = 0; i < num; i++) {
        ports[i]->output_waiters++;
        ports[i]->output_cv.wait(locks[i],
                                 [&] { return !ports[i]->output_ready || ports[i]->closing; });
        ports[i]->output_waiters--;

        if (ports[i]->closing) {
            LOG_DEBUG(Lib_AudioOut, "Port closed while waiting for drain");
            return ORBIS_AUDIO_OUT_ERROR_NOT_OPENED;
        }
    }
""", """    // All locks are taken in the order of the addresses: two calls may name the same ports in another order.
    std::vector<PortOut*> order;
    order.reserve(num);
    for (const auto& port : ports) {
        order.push_back(port.get());
    }
    std::ranges::sort(order);
    order.erase(std::unique(order.begin(), order.end()), order.end());
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(num);
    for (bool ready = false; !ready;) {
        locks.clear();
        for (const auto& port : ports) {
            std::unique_lock lock{port->mutex};
            port->output_waiters++;
            port->output_cv.wait(lock, [&] { return !port->output_ready || port->closing; });
            port->output_waiters--;
        }
        for (PortOut* const port : order) {
            locks.emplace_back(port->mutex);
        }
        ready = true;
        for (const PortOut* const port : order) {
            if (port->closing) {
                LOG_DEBUG(Lib_AudioOut, "Port closed while waiting for drain");
                return ORBIS_AUDIO_OUT_ERROR_NOT_OPENED;
            }
            ready &= !port->output_ready; // another call may have come between
        }
    }
"""))

# 22. Save memory (sceSaveDataSetSaveDataMemory2): the console takes the data and writes it later. Here every call wrote the whole memory to the
# disk before it came back, and waited for the copy of the write before it: God of War has 32 MB of it and stood 1 to 1.5 s at every checkpoint, 5 to 20 s
# when the disk was busy (29 December, the owner's play). Now the call changes the memory alone and a thread of ours writes, once per
# group of calls, to a new file that then takes the old one's place: a power cut leaves one or the other whole. A sync with "blocking", the end of the
# library and the end of the game wait for it. A first write to a part no longer empties the rest, and the event of a
# sync is not lost when a plain copy of the same save is queued already.
edit("core/libraries/save_data/save_memory.h",
     ("void PersistMemory(u32 slot_id, bool lock = true);\n", """// The memory goes to the disk soon; EVENT: the game hears of it (SAVE_DATA_MEMORY_SYNC).
void Sync(u32 slot_id, Libraries::UserService::OrbisUserServiceUserId user_id);

// Waits until all that was given is on the disk.
void Flush();

// A sync whose event is not on its way yet.
[[nodiscard]] bool SyncPending();
"""),
     ("""// Save now or wait for the background thread to save
void SaveSFO(u32 slot_id);
""", """// Save now (throws)
void SaveSFO(u32 slot_id);

// Save soon
void QueueSFO(u32 slot_id, PSF&& sfo);
void QueueIcon(u32 slot_id, const void* buf, size_t buf_size);
"""))
edit("core/libraries/save_data/save_memory.cpp",
     ("#include <condition_variable>\n", "#include <algorithm>\n#include <chrono>\n#include <condition_variable>\n#include <cstring>\n#include <optional>\n"),
     ("""    size_t memory_cache_size{};
};
""", """    size_t memory_cache_size{};

    u64 changes{}; // of memory_cache
    bool write_memory{}, write_sfo{};
    std::optional<std::vector<u8>> write_icon;
    std::optional<OrbisUserServiceUserId> sync; // who waits for the event

    bool Waiting() const {
        return write_memory || write_sfo || write_icon || sync;
    }
};
"""),
     ("""void PersistMemory(u32 slot_id, bool lock) {
    std::unique_lock lck{g_slot_mtx, std::defer_lock};
    if (lock) {
        lck.lock();
    }
    auto& data = g_attached_slots[slot_id];
    auto memoryPath = data.folder_path / FilenameSaveDataMemory;
    fs::create_directories(memoryPath.parent_path());
    const auto backup_lck = Backup::LockForWrite();

    int n = 0;
    std::string errMsg;
    while (n++ < 10) {
        try {
            IOFile f;
            int r = f.Open(memoryPath, Common::FS::FileAccessMode::Create);
            if (f.IsOpen()) {
                f.WriteRaw<u8>(data.memory_cache.data(), data.memory_cache.size());
                f.Close();
                return;
            }
            const auto err = std::error_code{r, std::iostream_category()};
            throw std::filesystem::filesystem_error{err.message(), err};
        } catch (const std::filesystem::filesystem_error& e) {
""", """using Clock = std::chrono::steady_clock;
static std::condition_variable g_writer_cv, g_idle_cv;
static Clock::time_point g_first_change, g_last_change;
static bool g_writer_runs = false, g_writer_busy = false;
static int g_in_a_hurry = 0;

static bool AnyWaiting() {
    return std::ranges::any_of(g_attached_slots, [](const auto& s) { return s.second.Waiting(); });
}

static void WriteMemoryFile(const fs::path& folder, const std::vector<u8>& memory) {
    const auto memoryPath = folder / FilenameSaveDataMemory;
    const auto newPath = folder / "memory.dat.new"; // the lock keeps the copy for the backup away
    const auto backup_lck = Backup::LockForWrite();

    int n = 0;
    std::string errMsg;
    while (n++ < 10) {
        try {
            fs::create_directories(folder);
            IOFile f;
            int r = f.Open(newPath, Common::FS::FileAccessMode::Create);
            if (f.IsOpen()) {
                const bool whole = f.WriteRaw<u8>(memory.data(), memory.size()) == memory.size() &&
                                   f.Flush();
                f.Close();
                if (whole) {
                    fs::rename(newPath, memoryPath);
                    return;
                }
                r = ENOSPC;
            }
            const auto err = std::error_code{r, std::generic_category()};
            throw std::filesystem::filesystem_error{err.message(), err};
        } catch (const std::filesystem::filesystem_error& e) {
"""),
     ("""    MsgDialog::ShowMsgDialog(dialog);
}

std::string GetSaveDir(""", """    MsgDialog::ShowMsgDialog(dialog);
}

static void WriteIconFile(const fs::path& folder, const std::vector<u8>& icon) {
    const auto backup_lck = Backup::LockForWrite();
    fs::create_directories(folder / sce_sys);
    IOFile file(folder / sce_sys / IconName, Common::FS::FileAccessMode::Create);
    file.WriteRaw<u8>(icon.data(), icon.size());
}

static void WriteSFOFile(const fs::path& folder, const PSF& sfo) {
    const auto backup_lck = Backup::LockForWrite();
    const auto sfo_path = SaveInstance::GetParamSFOPath(folder);
    fs::create_directories(sfo_path.parent_path());
    if (!sfo.Encode(sfo_path)) {
        LOG_ERROR(Lib_SaveData, "Failed to encode param.sfo");
        throw std::filesystem::filesystem_error("Failed to write param.sfo", sfo_path,
                                                std::make_error_code(std::errc::permission_denied));
    }
}

// LCK (g_slot_mtx) is let go while files are written; the game's calls wait for a piece of a copy at most.
static void WriteSlot(SlotData& data, std::unique_lock<std::mutex>& lck) {
    const auto folder = data.folder_path;
    const auto serial = data.game_serial;
    std::vector<u8> memory;
    if (const bool write = data.write_memory; write) {
        constexpr size_t Piece = 1_MB;
        for (int round = 0;; round++) {
            const u64 changes = data.changes;
            const size_t size = data.memory_cache.size();
            lck.unlock();
            memory.resize(size);
            lck.lock();
            for (size_t at = 0; at < size && changes == data.changes; at += Piece) {
                std::memcpy(memory.data() + at, data.memory_cache.data() + at,
                            std::min(Piece, size - at));
                if (round < 20) { // else in one go: the game never stops writing
                    lck.unlock();
                    std::this_thread::yield();
                    lck.lock();
                }
            }
            if (changes == data.changes) {
                break;
            }
        }
        data.write_memory = false;
        lck.unlock();
        WriteMemoryFile(folder, memory);
        memory = {};
        lck.lock();
    }
    if (std::exchange(data.write_sfo, false)) {
        const PSF sfo = data.sfo;
        lck.unlock();
        WriteSFOFile(folder, sfo);
        lck.lock();
    }
    if (const auto icon = std::exchange(data.write_icon, std::nullopt)) {
        lck.unlock();
        WriteIconFile(folder, *icon);
        lck.lock();
    }
    if (data.write_memory || data.write_sfo || data.write_icon) {
        return; // changed again meanwhile: the next round tells about it
    }
    const auto sync = std::exchange(data.sync, std::nullopt);
    Backup::NewRequest(sync.value_or(data.user_id), serial, folder.filename().string(),
                       sync ? Backup::OrbisSaveDataEventType::SAVE_DATA_MEMORY_SYNC
                            : Backup::OrbisSaveDataEventType::__DO_NOT_SAVE);
}

static void WriterThread() {
    Common::SetCurrentThreadName("BCPS:SaveMemory");
    std::unique_lock lck{g_slot_mtx};
    while (true) {
        g_writer_cv.wait(lck, AnyWaiting);
        // A checkpoint is several calls: they go to the disk together.
        while (g_in_a_hurry == 0) {
            const auto at = std::min(g_last_change + std::chrono::milliseconds(150),
                                     g_first_change + std::chrono::seconds(1));
            if (Clock::now() >= at) {
                break;
            }
            g_writer_cv.wait_until(lck, at);
        }
        g_writer_busy = true;
        std::vector<u32> slots;
        for (const auto& [id, data] : g_attached_slots) {
            if (data.Waiting()) {
                slots.push_back(id);
            }
        }
        g_first_change = Clock::now();
        for (const u32 id : slots) {
            auto& data = g_attached_slots[id];
            try {
                WriteSlot(data, lck);
            } catch (const std::exception& e) {
                if (!lck.owns_lock()) {
                    lck.lock();
                }
                LOG_ERROR(Lib_SaveData, "Save memory {} was not written: {}", id, e.what());
                if (const auto sync = std::exchange(data.sync, std::nullopt)) {
                    Backup::NewRequest(*sync, data.game_serial,
                                       data.folder_path.filename().string(),
                                       Backup::OrbisSaveDataEventType::SAVE_DATA_MEMORY_SYNC);
                }
            }
        }
        g_writer_busy = false;
        g_idle_cv.notify_all();
    }
}

// Under g_slot_mtx, after a slot got something to write.
static void WakeWriter(bool was_waiting) {
    g_last_change = Clock::now();
    if (!was_waiting) {
        g_first_change = g_last_change;
    }
    if (!g_writer_runs) {
        g_writer_runs = true;
        std::thread{WriterThread}.detach();
    }
    g_writer_cv.notify_all();
}

static void FlushLocked(std::unique_lock<std::mutex>& lck) {
    g_in_a_hurry++;
    g_writer_cv.notify_all();
    g_idle_cv.wait_for(lck, std::chrono::seconds(20),
                       [] { return !g_writer_busy && !AnyWaiting(); });
    g_in_a_hurry--;
}

void Flush() {
    std::unique_lock lck{g_slot_mtx};
    FlushLocked(lck);
}

bool SyncPending() {
    std::lock_guard lck{g_slot_mtx};
    return std::ranges::any_of(g_attached_slots,
                               [](const auto& s) { return s.second.sync.has_value(); });
}

void Sync(u32 slot_id, OrbisUserServiceUserId user_id) {
    std::lock_guard lck{g_slot_mtx};
    const bool was_waiting = AnyWaiting();
    g_attached_slots[slot_id].sync = user_id;
    WakeWriter(was_waiting);
}

void QueueSFO(u32 slot_id, PSF&& sfo) {
    std::lock_guard lck{g_slot_mtx};
    const bool was_waiting = AnyWaiting();
    auto& data = g_attached_slots[slot_id];
    data.sfo = std::move(sfo);
    data.write_sfo = true;
    WakeWriter(was_waiting);
}

void QueueIcon(u32 slot_id, const void* buf, size_t buf_size) {
    std::lock_guard lck{g_slot_mtx};
    const bool was_waiting = AnyWaiting();
    const auto* bytes = static_cast<const u8*>(buf);
    g_attached_slots[slot_id].write_icon.emplace(bytes, bytes + buf_size);
    WakeWriter(was_waiting);
}

std::string GetSaveDir("""),
     ("""                       std::string_view game_serial, size_t memory_size) {
    std::lock_guard lck{g_slot_mtx};
""", """                       std::string_view game_serial, size_t memory_size) {
    std::unique_lock lck{g_slot_mtx};
    FlushLocked(lck);
"""),
     ("""std::vector<u8> GetIcon(u32 slot_id) {
    std::lock_guard lck{g_slot_mtx};
    auto& data = g_attached_slots[slot_id];
""", """std::vector<u8> GetIcon(u32 slot_id) {
    std::lock_guard lck{g_slot_mtx};
    auto& data = g_attached_slots[slot_id];
    if (data.write_icon) {
        return *data.write_icon;
    }
"""),
     ("""    std::lock_guard lck{g_slot_mtx};
    const auto backup_lck = Backup::LockForWrite();
    const auto& data = g_attached_slots[slot_id];
    const auto sfo_path = SaveInstance::GetParamSFOPath(data.folder_path);
    fs::create_directories(sfo_path.parent_path());
    const bool ok = data.sfo.Encode(sfo_path);
    if (!ok) {
        LOG_ERROR(Lib_SaveData, "Failed to encode param.sfo");
        throw std::filesystem::filesystem_error("Failed to write param.sfo", sfo_path,
                                                std::make_error_code(std::errc::permission_denied));
    }
}
""", """    std::lock_guard lck{g_slot_mtx};
    const auto& data = g_attached_slots[slot_id];
    WriteSFOFile(data.folder_path, data.sfo);
}

static void LoadMemory(SlotData& data) {
    if (data.memory_cache.empty()) {
        data.memory_cache.resize(data.memory_cache_size);
        IOFile f{data.folder_path / FilenameSaveDataMemory, Common::FS::FileAccessMode::Read};
        if (f.IsOpen()) {
            f.Seek(0);
            f.ReadSpan(std::span{data.memory_cache});
        }
    }
}
"""),
     ("""    auto& memory = data.memory_cache;
    if (memory.empty()) { // Load file
        memory.resize(data.memory_cache_size);
        IOFile f{data.folder_path / FilenameSaveDataMemory, Common::FS::FileAccessMode::Read};
        if (f.IsOpen()) {
            f.Seek(0);
            f.ReadSpan(std::span{memory});
        }
    }
    s64 read_size""", """    auto& memory = data.memory_cache;
    LoadMemory(data);
    s64 read_size"""),
     ("""    auto& memory = data.memory_cache;
    if (offset + buf_size > memory.size()) {
        memory.resize(offset + buf_size);
    }
    std::memcpy(memory.data() + offset, buf, buf_size);
    PersistMemory(slot_id, false);
    Backup::NewRequest(data.user_id, data.game_serial, GetSaveDir(slot_id),
                       Backup::OrbisSaveDataEventType::__DO_NOT_SAVE);
}
""", """    auto& memory = data.memory_cache;
    LoadMemory(data);
    if (offset + buf_size > memory.size()) {
        memory.resize(offset + buf_size);
    }
    const bool was_waiting = AnyWaiting();
    std::memcpy(memory.data() + offset, buf, buf_size);
    data.changes++;
    data.write_memory = true;
    WakeWriter(was_waiting);
}
"""))
edit("core/libraries/save_data/savedata.cpp",
     ("""        param->ToSFO(SaveMemory::GetParamSFO(slot_id));
        SaveMemory::SaveSFO(slot_id);
""", """        PSF sfo = SaveMemory::GetParamSFO(slot_id);
        param->ToSFO(sfo);
        SaveMemory::QueueSFO(slot_id, std::move(sfo));
"""),
     ("""        SaveMemory::SetIcon(slot_id, icon->buf, icon->bufSize);
    }

    return Error::OK;""", """        if (icon->buf != nullptr) {
            SaveMemory::QueueIcon(slot_id, icon->buf, icon->bufSize);
        } else {
            SaveMemory::SetIcon(slot_id);
        }
    }

    return Error::OK;"""),
     ("""    SaveMemory::PersistMemory(slot_id);
    const auto& save_path = SaveMemory::GetSaveDir(slot_id);
    Backup::NewRequest(syncParam->userId, g_game_serial, save_path,
                       OrbisSaveDataEventType::SAVE_DATA_MEMORY_SYNC);
""", """    SaveMemory::Sync(slot_id, syncParam->userId);
    if (syncParam->option == OrbisSaveDataMemorySyncOption::BLOCKING) {
        SaveMemory::Flush();
    }
"""),
     ("""        if (Backup::HasPendingEvents()) {
            return Error::EVENT_BUSY;""", """        if (SaveMemory::SyncPending() || Backup::HasPendingEvents()) {
            return Error::EVENT_BUSY;"""))
edit("core/libraries/save_data/save_backup.cpp",
     ('#include "save_instance.h"\n', '#include "save_instance.h"\n#include "save_memory.h"\n'),
     ("void StopThread(bool from_guest) {\n", "void StopThread(bool from_guest) {\n    SaveMemory::Flush();\n"),
     ("static std::deque<BackupRequest> g_backup_queue;\n", "static std::deque<BackupRequest> g_backup_queue;\nstatic bool g_backup_front_taken = false; // the first of the queue is being copied\n"),
     ("""            if (!wait) {
                req = g_backup_queue.front();
            }
""", """            if (!wait) {
                req = g_backup_queue.front();
                g_backup_front_taken = true;
            }
"""),
     ("""                    continue;
                }
                req = g_backup_queue.front();
            }
""", """                    continue;
                }
                req = g_backup_queue.front();
                g_backup_front_taken = true;
            }
"""),
     ("            g_backup_queue.pop_front();\n            if (req.origin", "            g_backup_queue.pop_front();\n            g_backup_front_taken = false;\n            if (req.origin"),
     ("""        for (const auto& it : g_backup_queue) {
            if (it.dir_name == dir_name) {
""", """        for (auto& it : g_backup_queue) {
            if (it.dir_name == dir_name && !(g_backup_front_taken && &it == &g_backup_queue.front())) {
                if (it.origin == OrbisSaveDataEventType::__DO_NOT_SAVE) {
                    it.origin = origin; // the copy to come has this one's data too
                }
"""),
     ("""    std::scoped_lock lk{g_backup_queue_mutex};
    g_backup_queue.clear();
""", """    std::scoped_lock lk{g_backup_queue_mutex};
    g_backup_queue.clear();
    g_backup_front_taken = false;
"""))

# 23. An instruction of 32 bits may write one half of EXEC (God of War's Stranger: his jacket's shader was given up at that, and every draw with it
# left out). The other half stays.
edit("shader_recompiler/frontend/translate/translate.cpp",
     ("""    case OperandField::M0:
        return ir.SetM0(result);
    default:
        UNREACHABLE_MSG("Unknown field {}", u32(operand.field));
""", """    case OperandField::M0:
        return ir.SetM0(result);
    case OperandField::ExecLo:
    case OperandField::ExecHi: {
        const bool is_low = operand.field == OperandField::ExecLo;
        const IR::U32 half{result.Type() == IR::Type::F32 ? ir.BitCast<IR::U32>(IR::F32{result})
                                                          : IR::U32{result}};
        const IR::Value old = ir.UnpackUint2x32(ir.Ballot(ir.GetExec()));
        const IR::Value both =
            ir.CompositeConstruct(is_low ? half : IR::U32{ir.CompositeExtract(old, 0)},
                                  is_low ? IR::U32{ir.CompositeExtract(old, 1)} : half);
        return ir.SetExec(ir.InverseBallot(ir.PackUint2x32(both)));
    }
    default:
        UNREACHABLE_MSG("Unknown field {}", u32(operand.field));
"""))

# 24. The offset of a sample may come out of a choice or a loop, not straight from integer math (Bink's motion compensation: a video in God of War's
# menu lost the picture before under every moved block). Any register is taken for its bits.
edit("shader_recompiler/ir/passes/resource_patching_pass.cpp",
     ("""            ASSERT(offset_inst->GetOpcode() == IR::Opcode::BitCastF32U32);
            arg = offset_inst->Arg(0);
""", """            arg = offset_inst->GetOpcode() == IR::Opcode::BitCastF32U32 ? offset_inst->Arg(0)
                  : arg.Type() == IR::Type::F32 ? IR::Value{ir.BitCast<IR::U32>(IR::F32{arg})}
                                                : arg;
"""))

# 25. New programs are looked at by several threads before their draws come (native/programs.cpp, LookAhead). The walkers' code comes out of one
# generator: one at a time. What such a look finds in memory that is not there yet is not kept: the command thread does it again.
edit("shader_recompiler/info.h",
     ("struct Info : InfoPersistent {\n", """inline constinit thread_local bool bcps_ahead = false;     // this thread looks at a program before its draw has come
inline constinit thread_local bool bcps_ahead_bad = false; // it met memory that is not there (yet)
inline constinit bool (*bcps_mapped)(const void* at, size_t bytes) = nullptr;
inline bool BcpsAheadMapped(const void* at, size_t bytes) {
    const bool there = bcps_mapped && bcps_mapped(at, bytes);
    bcps_ahead_bad |= !there;
    return there;
}

struct Info : InfoPersistent {
"""),
     ("        std::memcpy(&data, base + dword_offset, sizeof(T));\n", """        if (bcps_ahead && !BcpsAheadMapped(base + dword_offset, sizeof(T))) [[unlikely]] {
            return T{};
        }
        std::memcpy(&data, base + dword_offset, sizeof(T));
"""))
edit("shader_recompiler/frontend/fetch_shader.cpp",
     ("    const u32* ptr = code;\n", """    if (bcps_ahead && !BcpsAheadMapped(code, 1024)) {
        return false;
    }
    const u32* ptr = code;
"""))
edit("shader_recompiler/ir/passes/flatten_extended_userdata_pass.cpp",
     ("""PFN_SrtWalker RegisterWalkerCode(const u8* ptr, size_t size) {
    const auto func_addr""", """static std::mutex bcps_codegen;

PFN_SrtWalker RegisterWalkerCode(const u8* ptr, size_t size) {
    std::scoped_lock lock{bcps_codegen};
    const auto func_addr"""),
     ("    // Patch instruction to zero register\n", "    Shader::bcps_ahead_bad = true;\n    // Patch instruction to zero register\n"),
     ("""    // Register the signal handler for SRT walker, if not already registered
""", """    std::scoped_lock lock{bcps_codegen};
    // Register the signal handler for SRT walker, if not already registered
"""))
for buffer in ("dcb", "acb"):
    edit("video_core/amdgpu/liverpool.cpp",
         (f"header = reinterpret_cast<const PM4Header*>({buffer}.data());\n",
          f"header = reinterpret_cast<const PM4Header*>({buffer}.data());\n        Native::g_bcps_left = {{{buffer}.data(), {buffer}.size()}};\n"))

# 26. The renderer wants to know what a program uses, not the program: the layer's own compiler makes that. Most of the time went into the rest.
edit("shader_recompiler/recompiler.cpp",
     ("""    Shader::Optimization::BindRuntimeConstants(program);
""", """    Shader::Optimization::BindRuntimeConstants(program);
    if (bcps_info_only) {
        for (const IR::Block* const block : program.post_order_blocks) {
            for (const IR::Inst& inst : block->Instructions()) {
                info.has_bitwise_xor |= inst.GetOpcode() == IR::Opcode::BitwiseXor32 && inst.HasUses();
            }
        }
        return program;
    }
"""),
     ("IR::Program TranslateProgram(", "constinit thread_local bool bcps_info_only = false;\n\nIR::Program TranslateProgram("))

# 27. AJM (the console's sound decoder): a batch cancelled before the worker had taken it was left lying, and whoever waited for it afterwards waited for
# good, with the sound manager's lock in his hands: Bloodborne stood still on the loading picture (30 December, Hunter's Dream to Central Yharnam).
# Now it counts as finished, and the wait answers ORBIS_AJM_ERROR_CANCELLED. Cancelling and taking exclude each other.
edit("core/libraries/ajm/ajm_batch.h",
     ("    std::atomic_bool processed{};\n", "    std::atomic_bool processed{};\n    std::mutex taking; // CANCELED and PROCESSED: only one of them is ever set\n"),
     ("#include <memory>\n", "#include <memory>\n#include <mutex>\n"))
edit("core/libraries/ajm/ajm_context.cpp",
     ("""    if (batch->processed) {
        return ORBIS_OK;
    }

    bool expected = false;
    batch->canceled.compare_exchange_strong(expected, true);
    return ORBIS_OK;
""", """    std::scoped_lock lock{batch->taking};
    if (!batch->processed) {
        batch->canceled = true;
    }
    return ORBIS_OK;
"""),
     ("""        if (batch != nullptr && !batch->canceled) {
            bool expected = false;
            batch->processed.compare_exchange_strong(expected, true);
            ProcessBatch(batch->id, batch->jobs);
            batch->finished.release();
        }
""", """        if (batch == nullptr) {
            continue;
        }
        {
            std::scoped_lock lock{batch->taking};
            batch->processed = !batch->canceled;
        }
        if (batch->processed) {
            ProcessBatch(batch->id, batch->jobs);
        }
        batch->finished.release();
"""))
edit("core/libraries/ajm/ajm_instance.cpp",
     ("namespace Libraries::Ajm {\n", "namespace Native {\nvoid BcpsNoteWrite(const void* at, size_t size, int who);\n}\n\nnamespace Libraries::Ajm {\n"),
     ("    job.output.p_result->result = 0;\n", """    job.output.p_result->result = 0;
    Native::BcpsNoteWrite(job.output.p_result, sizeof(*job.output.p_result), 91001);
    Native::BcpsNoteWrite(job.output.p_stream, sizeof(*job.output.p_stream), 91002);
    for (const auto& buffer : job.output.buffers) {
        Native::BcpsNoteWrite(buffer.data(), buffer.size(), 91003);
    }
"""))
edit("core/libraries/ajm/ajm_batch.cpp",
     ("namespace Libraries::Ajm {\n", "namespace Native {\nvoid BcpsNoteWrite(const void* at, size_t size, int who);\n}\n\nnamespace Libraries::Ajm {\n"),
     ("""        const auto sideband_flags = job_flags->sideband_flags;
        if (True(sideband_flags & AjmJobSidebandFlags::Stream)""", """        Native::BcpsNoteWrite(output_control_buffer->p_address, output_control_buffer->size, 91004);

        const auto sideband_flags = job_flags->sideband_flags;
        if (True(sideband_flags & AjmJobSidebandFlags::Stream)"""))

# 17. The mouse is a finger on the touch pad; its arrow is not to be seen in a game of a console.
edit("sdl_window.cpp",
     ("static Uint32 SDLCALL PollController(void* userdata, SDL_TimerID timer_id, Uint32 interval) {\n"
      "    auto* controller = reinterpret_cast<Input::GameController*>(userdata);\n",
      "} // namespace Frontend\n#include \"video_core/renderer_native/bcps_pad_sdl.h\"\nnamespace Frontend {\n\n"
      "static Uint32 SDLCALL PollController(void* userdata, SDL_TimerID timer_id, Uint32 interval) {\n"
      "    auto* controller = reinterpret_cast<Input::GameController*>(userdata);\n"),
     ("    case SDL_EVENT_MOUSE_BUTTON_DOWN:\n    case SDL_EVENT_MOUSE_BUTTON_UP:\n    case SDL_EVENT_MOUSE_WHEEL:\n",
      "    case SDL_EVENT_MOUSE_MOTION:\n        MouseFinger(controllers[0], window, event);\n        break;\n"
      "    case SDL_EVENT_MOUSE_BUTTON_DOWN:\n    case SDL_EVENT_MOUSE_BUTTON_UP:\n        MouseFinger(controllers[0], window, event);\n        [[fallthrough]];\n    case SDL_EVENT_MOUSE_WHEEL:\n"),
     ("void WindowSDL::InitTimers() {\n", "void WindowSDL::InitTimers() {\n    TestPad(window);\n"))
edit("imgui/renderer/imgui_impl_sdl3.cpp",
     ("        cursorState == HideCursorState::Always) {", "        cursorState != HideCursorState::Never) {"))

# 28. One program, textures that are not there. A shader with many layers (Horizon's ground: eleven, 122 textures) reads volume textures; a layer that this
# piece of the world does not use gets a small flat stand-in of 1x1 or 4x4 texels, and the console does not care what kind a T# names. The recompiler wrote
# the kind into the code, so each mixture of used and unused layers was a program of its own: 53 of them after an hour, 60 to 340 ms each, and still new ones.
# A flat texture of at most 4x4 texels and one level reads the same as a volume one texel deep, whatever its third coordinate. So where a program samples a
# volume, such a one is given to it as a volume; and a new variant takes over what earlier ones knew to be volumes (bcps_volumes).
# Not for sampling with derivatives (a flat texture has fewer of them, in other registers), fetches, gathers, size queries, and samplers that show a border in Z.
edit("shader_recompiler/resource.h",
     ("    u16 table_num{};\n", """    u16 table_num{};
    bool as_volume{}; // sampled as a volume; a tiny flat texture is one of depth 1
    u64 samplers{};   // that it is read with

    static constexpr bool Tiny(const AmdGpu::Image& image) {
        return image.width < 4 && image.height < 4 && !image.base_level && !image.last_level && image.base_address;
    }
    // A border in Z would show where the console sees none.
    constexpr bool ZBorder(const auto& info) const {
        for (u64 left = samplers; left; left &= left - 1) {
            if (info.samplers[std::countr_zero(left)].GetSharp(info).clamp_z.Value() >= AmdGpu::ClampMode::ClampHalfBorder) {
                return true;
            }
        }
        return false;
    }
"""),
     ("                image = AmdGpu::Image::Null(true);\n            }\n        }\n        return image;\n", """                image = AmdGpu::Image::Null(true);
            }
        }
        if (as_volume && image.GetType() == AmdGpu::ImageType::Color2D && Tiny(image)) {
            image.type = u64(AmdGpu::ImageType::Color3D);
            image.depth = 0;
        }
        return image;
"""),
     ("using ImageTableLocations = ", "extern thread_local std::vector<SharpFetch<AmdGpu::Image>> bcps_volumes; // what earlier variants of the program sample as volumes\nusing ImageTableLocations = "))
edit("shader_recompiler/ir/passes/resource_patching_pass.cpp",
     ("namespace Shader::Optimization {\nnamespace {\n", "namespace Shader {\nthread_local std::vector<SharpFetch<AmdGpu::Image>> bcps_volumes;\n}\n\nnamespace Shader::Optimization {\nnamespace {\n"),
     ("    // Pass 2: Patch instruction args\n", """    // Which pictures are volumes even where a tiny flat one stands in for them.
    std::vector<bool> other(info.images.size());
    for (const auto& usage : resources) {
        const IR::Inst& inst = *usage.user;
        if (!IsImageInstruction(inst)) {
            continue;
        }
        const u32 handle = BcpsHandleBits(inst.Arg(0)), at = handle & 0xFFFF;
        const auto how = inst.Flags<IR::TextureInstInfo>();
        if (inst.GetOpcode() != IR::Opcode::ImageSampleRaw || how.has_derivatives || how.is_gather || how.is_depth ||
            how.is_unnormalized || (handle >> 16) >= 64) {
            other[at] = true;
        } else {
            info.images[at].samplers |= u64(1) << (handle >> 16);
        }
    }
    for (size_t i = 0; i < info.images.size() && !BcpsFixOff('v'); i++) {
        auto& res = info.images[i];
        if (other[i] || res.table_num || res.is_written || res.is_array || res.is_r128) {
            continue;
        }
        const auto image = res.GetSharp(info);
        const bool volume = image.GetType() == AmdGpu::ImageType::Color3D, tiny = ImageResource::Tiny(image);
        res.as_volume = (volume || (tiny && image.GetType() == AmdGpu::ImageType::Color2D &&
                                    std::ranges::find(bcps_volumes, res.sharp_fetch) != bcps_volumes.end())) &&
                        !(tiny && res.ZBorder(info));
    }

    // Pass 2: Patch instruction args
"""))

# 29. "Is the cable in?" was answered with no, and games that ask put a window over the whole screen at every start ("The network is disconnected").
# The answer is yes now, and nobody is signed in to PSN, as on a console without an account. Only this answer: names of servers are still not looked up and
# HTTP still fails, so no game talks to anybody.
edit("core/libraries/network/netctl.cpp",
     ("    if (!EmulatorSettings.IsConnectedToNetwork()) {\n        return ORBIS_NET_CTL_ERROR_NOT_CONNECTED;\n    }\n", ""),
     ("EmulatorSettings.IsConnectedToNetwork() ? ORBIS_NET_CTL_LINK_CONNECTED\n                                                             : ORBIS_NET_CTL_LINK_DISCONNECTED;", "ORBIS_NET_CTL_LINK_CONNECTED;"),
     ("    const auto connected = EmulatorSettings.IsConnectedToNetwork();\n", "    constexpr bool connected = true;\n"))
path = src / "core/libraries/network/net_ctl_obj.cpp"
text = path.read_text()
asked = """    const auto event = EmulatorSettings.IsConnectedToNetwork()
                           ? ORBIS_NET_CTL_EVENT_TYPE_IPOBTAINED
                           : ORBIS_NET_CTL_EVENT_TYPE_DISCONNECTED;
"""
if text.count(asked) != 2:
    sys.exit("bcps_fixes: net_ctl_obj.cpp: expected twice")
path.write_text(text.replace(asked, "    constexpr auto event = ORBIS_NET_CTL_EVENT_TYPE_IPOBTAINED;\n"))
# Some then ask the console to show its own window for "not signed in". Nobody can sign in here, so windows about PSN (0x8055....) and the network
# (0x8041...., 0x8043....) are over at once, as if OK had been pressed. Every other error is shown as before.
edit("core/libraries/ime/error_dialog.cpp",
     ("    const std::string err_message = fmt::format(", """    if (const u32 from = err >> 16; from == 0x8055 || from == 0x8041 || from == 0x8043) {
        LOG_WARNING(Lib_ErrorDialog, "no window for {:#x}: there is no PSN", err);
        g_status = Status::FINISHED;
        return Error::OK;
    }
    const std::string err_message = fmt::format("""))

# 30. A notice over the game for half a minute that the console's own fonts are not there: nobody has them, the ones that come with us are used. A line in the log.
edit("core/libraries/font/font_internal.cpp",
     ("""        shadNotifications::QueueNotification("WARNING! PS4 system fonts not found.\\n"
                                             "Using bundled fallback fonts instead.\\n"
                                             "Text rendering may be inaccurate.",
                                             30.0f, shadNotifications::position::BottomRight,
                                             shadNotifications::stockIcons::shadPS4);
""", """        LOG_WARNING(Lib_Font, "the console's own fonts are not there, the bundled ones are used");
"""))

# 31. A game with Steam unloaded: no Steam menu to leave it by, and nobody who tells gamescope which window to show (native/bcps_alone.h). shadPS4's
# question whether to quit becomes a menu, on the pad's middle button then (native/bcps_menu.h); the presses in it are not the game's.
edit("sdl_window.cpp",
     ("#include \"video_core/renderer_native/bcps_pad_sdl.h\"\n", "#include \"video_core/renderer_native/bcps_alone.h\"\n#include \"video_core/renderer_native/bcps_pad_sdl.h\"\n"),
     ("    if (ImGui::Core::ProcessEvent(&event)) {\n", "    if (AloneMenu(event, controllers[0]->m_sdl_gamepad)) {\n        return;\n    }\n    if (ImGui::Core::ProcessEvent(&event)) {\n"),
     ("void WindowSDL::InitTimers() {\n", "void WindowSDL::InitTimers() {\n    AloneWindow(window);\n"))
path = src / "core/devtools/layer.cpp"
text = path.read_text()
start, end = text.index("    if (show_quit_window) {\n"), text.index("    if (show_volume) {\n")
path.write_text(text[:start] + "    MenuDraw(show_simple_fps, Overlay::ToggleSimpleFps);\n\n" + text[end:])
edit("core/devtools/layer.cpp",
     ("static bool show_quit_window = false;\n", ""),
     ('#include "imgui/imgui_std.h"\n', '#include "imgui/imgui_std.h"\n#include "imgui/renderer/imgui_core.h"\n'),
     ("static bool show_volume = false;\n", '#include "video_core/renderer_native/bcps_menu.h"\n\nstatic bool show_volume = false;\n'),
     ("    return DebugState.IsShowingDebugMenuBar();\n", "    return DebugState.IsShowingDebugMenuBar() || MenuDrawn();\n"),
     ("void ToggleQuitWindow() {\n    show_quit_window = !show_quit_window;\n", "bool MenuShown() {\n    return MenuDrawn();\n}\n\nvoid ToggleQuitWindow() {\n    MenuToggle();\n"),
     ("            SetWindowFontScale(fps_scale);\n", "            SetWindowFontScale(fps_scale * std::max(1.0f, GetIO().DisplaySize.y / 800.0f)); // to be read from a sofa on a 4K screen too\n"))
