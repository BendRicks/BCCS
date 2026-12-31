#!/bin/bash
# Makes our PS4 emulator out of a shadPS4 checkout (default: the pinned one on the board): the fixes here, then bcps_cut.py puts our
# renderer in the place of the Vulkan one. Idempotent.
set -e
SRC=${1:-$HOME/Projects/BCPS/src/shadPS4}
HERE=$(cd "$(dirname "$0")" && pwd)
# Start from the pinned files so a newer hook replaces an older one cleanly.
git -C "$SRC" checkout -- $(python3 "$HERE/bcps_cut.py" "$SRC" --files)
git -C "$SRC" checkout -- src/shader_recompiler/ir/passes/dead_code_elimination_pass.cpp src/core/libraries/network/netctl.cpp src/core/libraries/network/net_ctl_obj.cpp src/core/libraries/font/font_internal.cpp src/core/libraries/ime/error_dialog.cpp \
	src/shader_recompiler/ir/passes/expression_elimination.h \
    src/core/libraries/save_data src/core/libraries/audio/audioout.cpp src/core/libraries/net/net_util.cpp src/imgui/renderer/imgui_core.cpp src/imgui/renderer/imgui_impl_sdl3.cpp src/shader_recompiler/backend/spirv/emit_spirv_image.cpp src/video_core/amdgpu/liverpool.h src/video_core/amdgpu/liverpool.cpp \
    src/core/libraries/gnmdriver/gnmdriver.cpp src/core/kernel/address_space.cpp src/core/signals.cpp src/core/kernel/kernel.cpp src/core/kernel/kernel.h \
    src/input/input_handler.cpp src/core/kernel/self_patches.cpp src/core/libraries/kernel/threads/semaphore.cpp \
    src/core/libraries/kernel/threads/pthread.cpp src/shader_recompiler/ir/passes/resource_patching_pass.cpp src/shader_recompiler/runtime_info.h \
    src/shader_recompiler/frontend/translate/vector_interpolation.cpp src/shader_recompiler/backend/spirv/emit_spirv_ordered_count.cpp \
    src/shader_recompiler/frontend/translate/vector_memory.cpp src/shader_recompiler/ir/passes/lower_movrel_pass.cpp src/shader_recompiler/ir/microinstruction.cpp \
    src/core/libraries/ajm src/core/libraries/videoout/driver.cpp src/core/libraries/videoout/video_out.cpp src/core/libraries/videoout/driver.h src/common/assert.cpp \
    src/video_core/amdgpu/resource.h src/shader_recompiler/resource.h src/shader_recompiler/specialization.h src/shader_recompiler/profile.h \
    src/shader_recompiler/ir/opcodes.inc src/shader_recompiler/ir/ir_emitter.h src/shader_recompiler/ir/ir_emitter.cpp \
    src/shader_recompiler/backend/spirv/emit_spirv_instructions.h src/shader_recompiler/backend/spirv/emit_spirv.cpp src/shader_recompiler/info.h \
    src/shader_recompiler/ir/passes/resource_pass.h src/shader_recompiler/ir/passes/ir_passes.h src/shader_recompiler/recompiler.cpp \
    src/shader_recompiler/backend/spirv/emit_spirv_context_get_set.cpp src/shader_recompiler/ir/passes/resource_discover_pass.cpp src/shader_recompiler/ir/reg.h \
    src/shader_recompiler/backend/spirv/emit_spirv_atomic.cpp src/shader_recompiler/backend/spirv/spirv_emit_context.h \
    src/shader_recompiler/backend/spirv/spirv_emit_context.cpp src/shader_recompiler src/video_core/amdgpu/pm4_cmds.h
# Exact UNORM8->float unpack (matches hardware vertex fetch; keeps inline-fetch native in step with
# live shadPS4's vertex-input shaders).
cp "$HERE/emit_spirv_bitwise_conversion.cpp" \
    "$SRC/src/shader_recompiler/backend/spirv/emit_spirv_bitwise_conversion.cpp"
python3 - "$SRC" <<'PY'
import sys, re
src = sys.argv[1]
def patch(path, old, new, marker):
    p = f"{src}/{path}"
    s = open(p).read()
    if marker in s:
        return
    if s.count(old) != 1:
        sys.exit(f"apply.sh: anchor not found once in {path}: {old!r}")
    open(p, "w").write(s.replace(old, new))
# The end of a frame. On the PS4 the submits of the next frame wait until the GPU has finished this one, and the game
# writes over the memory of a finished frame. shadPS4 lets them go when the packets are parsed; the native queues are
# then far behind. The first submit of a frame is taken at once (its commands are complete), but the game gets through only
# after the frame before is done: GPU finished, labels written.
patch("src/video_core/amdgpu/liverpool.cpp",
      "namespace AmdGpu {\n",
      "namespace Vulkan {\nvoid BcpsFrameParsed();\n}\nnamespace AmdGpu {\n",
      "void BcpsFrameParsed();")
patch("src/video_core/amdgpu/liverpool.cpp",
      "void BcpsFrameParsed();\n",
      "void BcpsFrameParsed();\nvoid BcpsCeDump(u64 addr, u32 bytes);\n",
      "void BcpsCeDump(")
patch("src/video_core/amdgpu/liverpool.cpp",
      "            memcpy(dump_const->Address<void*>(),\n",
      "            Vulkan::BcpsCeDump(dump_const->Address<u64>(), dump_const->Size());\n"
      "            memcpy(dump_const->Address<void*>(),\n",
      "Vulkan::BcpsCeDump(")
patch("src/video_core/amdgpu/liverpool.cpp",
      "            submit_done = false;\n",
      "            Vulkan::BcpsFrameParsed();\n            submit_done = false;\n",
      "Vulkan::BcpsFrameParsed();")
patch("src/core/libraries/gnmdriver/gnmdriver.cpp",
      "namespace Libraries::GnmDriver {\n",
      "namespace Vulkan {\nu32 BcpsFrameToken();\nvoid BcpsFrameWait(u32 token, int where);\nvoid BcpsSubmitNote(u32 count, u32 bytes, void* frame);\nvoid BcpsNoteDoorbell(u32 queue, u32 end);\n}\nnamespace Libraries::GnmDriver {\n",
      "u32 BcpsFrameToken();")
patch("src/video_core/amdgpu/liverpool.h",
      "    bool IsGpuIdle() const {\n",
      "    bool BcpsSubmitDonePending() const {\n        return submit_done;\n    }\n\n    bool IsGpuIdle() const {\n",
      "BcpsSubmitDonePending")
_p = f"{src}/src/core/libraries/gnmdriver/gnmdriver.cpp"
_s = open(_p).read()
if "BcpsSubmitDonePending" not in _s:
    def _r(old, new, n):
        global _s
        if _s.count(old) != n:
            sys.exit(f"apply.sh: gnmdriver anchor {old!r}: {_s.count(old)}")
        _s = _s.replace(old, new)
    # The lock goes only after the command thread has seen this very end of frame.
    _r("    submission_lock = 0;\n    cv_lock.notify_all();\n",
       "    if (liverpool->BcpsSubmitDonePending()) {\n        return;\n    }\n"
       "    submission_lock = 0;\n    cv_lock.notify_all();\n", 1)
    _r("    if (!liverpool->IsGpuIdle()) {\n        submission_lock = true;\n    }\n    liverpool->SubmitDone();\n",
       "    Vulkan::BcpsFrameWait(Vulkan::BcpsFrameToken(), 4);\n"
       "    {\n        std::unique_lock bcps_lock{m_wait_idle};\n        submission_lock = true;\n"
       "        liverpool->SubmitDone();\n    }\n", 2)
    _r("        liverpool->SubmitGfx(dcb_span, ccb_span);\n    }\n    return ORBIS_OK;\n",
       "        liverpool->SubmitGfx(dcb_span, ccb_span);\n    }\n"
       "    Vulkan::BcpsSubmitNote(count, count ? dcb_sizes_in_bytes[0] : 0, __builtin_frame_address(0));\n"
       "    Vulkan::BcpsFrameWait(Vulkan::BcpsFrameToken(), 1);\n    return ORBIS_OK;\n", 1)
    _r("    WaitGpuIdle();\n\n    if (DebugState.ShouldPauseInSubmit()) {\n",
       "    WaitGpuIdle();\n    Vulkan::BcpsFrameWait(Vulkan::BcpsFrameToken(), 1);\n\n    if (DebugState.ShouldPauseInSubmit()) {\n", 1)
    _r("    WaitGpuIdle();\n\n    // Write a PrepareFlip, then patch the flip request\n",
       "    WaitGpuIdle();\n    Vulkan::BcpsFrameWait(Vulkan::BcpsFrameToken(), 1);\n\n"
       "    // Write a PrepareFlip, then patch the flip request\n", 1)
    open(_p, "w").write(_s)
# Emulator overlays (IME/OSK, dialogs, notifications) are ImGui layers drawn by the presenter.
# In VK-off direct mode the presenter normally skips NewFrame/Render, so an active IME never
# processes input or draws. Treat pending layer changes as active too, so the first frame after
# AddLayer/RemoveLayer enters the overlay path and drains the queue.
patch("src/imgui/renderer/imgui_core.cpp",
      """bool MustKeepDrawing() {
    return std::ranges::any_of(layers, [](Layer* layer) { return layer->ShouldKeepDrawing(); }) ||
           change_layers.size() > 1;
}
""",
      """bool MustKeepDrawing() {
    std::scoped_lock lock{change_layers_mutex};
    return std::ranges::any_of(layers, [](Layer* layer) { return layer->ShouldKeepDrawing(); }) ||
           !change_layers.empty();
}
""",
      "!change_layers.empty();")

# An end-of-pipe label also tells the guest that it may reuse the memory earlier work read. With the native runtime on
# its own thread that thread writes the label, once the GPU is done (BcpsShadowLabel returns true: do not write it here).
def label(kind, pkt, body, pad, irq):
    data32 = f"{pkt}->data_sel == DataSelect::Data32Low"
    data64 = f"{pkt}->data_sel == DataSelect::Data64"
    size = f"{irq} != InterruptSelect::None ? 0 : {data32} ? 4 : {data64} ? 8 : 0"
    value = f"{pkt}->DataDWord()" if kind == "0" else f"{data64} ? {pkt}->DataQWord() : u64({pkt}->DataDWord())"
    if kind != "0": # bits as in bcps_mt.h: 0x200 an interrupt (its number from bit 16), 0x400 the clock
        num = "u32(Platform::InterruptId::GfxEop)" if kind == "1" else "u32(queue.pipe_id)"
        size = (f"BcpsLabelBytes({pkt}->data_sel.Value(), {irq}.Value(), {num})")
        value = f"BcpsLabelData({pkt}->data_sel.Value(), {pkt}->DataDWord(), {pkt}->DataQWord())"
    if kind == "0":
        size = f"{pkt}->command == PM4CmdEventWriteEos::Command::SignalFence ? 4 : 0"
    addr = f"{pkt}->Address()" if kind == "0" else f"{pkt}->Address<u32*>()"
    k = f"{irq} == InterruptSelect::None ? 1 : 2" if kind == "1" else kind
    new = (f"{pad}if (rasterizer && rasterizer->BcpsShadowLabel({k}, u64({addr}),\n"
           f"{pad}                                              {value},\n"
           f"{pad}                                              {size})) {{\n"
           f"{pad}    break;\n{pad}}}\n")
    patch("src/video_core/amdgpu/liverpool.cpp", body, new + body, f"BcpsShadowLabel({k}, u64(") # not the interrupt alone of a GDS store
patch("src/video_core/amdgpu/liverpool.cpp", 'static const char* dcb_task_name{"DCB_TASK"};\n', """// What an end-of-pipe event does, for BcpsShadowLabel: bytes written, 0x200 an interrupt (its number from bit 16), 0x400 the
// value is the clock at that moment, 0x800 there is nothing to do. 0: something the native runtime does not queue.
template <typename D, typename I>
static u32 BcpsLabelBytes(D data, I irq, u32 number) {
    const bool raises = irq == I::IrqOnly || irq == I::IrqWhenWriteConfirm;
    const u32 more = raises ? 0x200 | number << 16 : 0;
    switch (data) {
    case D::None:
        return more ? more : 0x800; // it only empties the caches
    case D::Data32Low:
        return 4 | more;
    case D::Data64:
        return 8 | more;
    case D::GpuClock64:
    case D::PerfCounter:
        return 8 | 0x400 | more;
    default:
        return 0;
    }
}
template <typename D>
static u64 BcpsLabelData(D data, u32 low, u64 all) {
    return data == D::Data64 ? all : data == D::PerfCounter ? 1 : data == D::GpuClock64 ? 0 : low;
}

static const char* dcb_task_name{"DCB_TASK"};
""", "static u32 BcpsLabelBytes(")
# A counter from the global data share: the native runtime owns it, so it writes the value too, in order. shadPS4's own copy of
# that memory is not touched with Vulkan off: the game got a zero, after a wait for the whole GPU.
eos = "                event_eos->SignalFence([](void* address, u64 data, u32 num_bytes) {\n"
patch("src/video_core/amdgpu/liverpool.cpp", eos, """                if (rasterizer && event_eos->command == PM4CmdEventWriteEos::Command::GdsStore &&
                    rasterizer->BcpsShadowGdsStore(u64(event_eos->Address()), event_eos->gds_index, event_eos->size)) {
                    break;
                }
""" + eos, "BcpsShadowGdsStore(u64(event_eos")
rel = "            release_mem->SignalFence(\n"
patch("src/video_core/amdgpu/liverpool.cpp", rel, """            if (rasterizer && release_mem->data_sel == DataSelect::GdsMemStore &&
                rasterizer->BcpsShadowGdsStore(release_mem->Address<u64>(), release_mem->gds_index, release_mem->num_dw)) {
                const u32 more = BcpsLabelBytes(DataSelect::None, release_mem->int_sel.Value(), u32(queue.pipe_id));
                if ((more & 0x200) && !rasterizer->BcpsShadowLabel(3, 0, 0, more)) {
                    Platform::IrqC::Instance()->Signal(static_cast<Platform::InterruptId>(queue.pipe_id));
                }
                break;
            }
""" + rel, "BcpsShadowGdsStore(release_mem")
# Games wait by yielding in a loop. On the PS4 that hands the core to the next thread; here such a thread kept a core to
# itself inside the kernel's scheduler (three of them in Until Dawn), and threads with work waited for a core.
patch("src/core/libraries/kernel/threads/pthread.cpp",
      "void PS4_SYSV_ABI posix_pthread_yield() {\n    std::this_thread::yield();\n}\n\nvoid PS4_SYSV_ABI sched_yield() {\n    std::this_thread::yield();\n}\n",
      """// BCPS_YIELD_SLEEP (default on): a thread that yields again and again with nothing in between is waiting: after 32 times it
// sleeps between two looks, 10 us at first, 50 us after a millisecond and 200 us after a twentieth of a second.
static void BcpsYield() {
#ifdef __linux__
    static const bool on = !(std::getenv("BCPS_YIELD_SLEEP") && *std::getenv("BCPS_YIELD_SLEEP") == '0');
    thread_local s64 last, start;
    thread_local u32 n;
    const auto ns = [] {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return s64(t.tv_sec) * 1000000000 + t.tv_nsec;
    };
    if (on) {
        const s64 now = ns();
        if (now - last > 5000) {
            n = 0, start = now;
        }
        if (++n > 32) {
            if (n == 33) {
                prctl(PR_SET_TIMERSLACK, 1); // the default adds 50 us to every sleep
            }
            const s64 waited = now - start;
            const timespec t{0, waited < 1000000 ? 10000 : waited < 50000000 ? 50000 : 200000};
            nanosleep(&t, nullptr);
            last = ns();
            return;
        }
        std::this_thread::yield();
        last = ns();
        return;
    }
#endif
    std::this_thread::yield();
}

void PS4_SYSV_ABI posix_pthread_yield() {
    BcpsYield();
}

void PS4_SYSV_ABI sched_yield() {
    BcpsYield();
}
""", "BcpsYield")
patch("src/core/libraries/kernel/threads/pthread.cpp",
      "#else\n#include <csignal>\n#include <pthread.h>\n",
      "#else\n#include <csignal>\n#include <cstdlib>\n#include <ctime>\n#include <pthread.h>\n#ifdef __linux__\n#include <sys/prctl.h>\n#endif\n",
      "#include <sys/prctl.h>")
# Which of the game's queues the commands come from: its compute queues run beside the graphics (bcps_lane.h).
patch("src/video_core/amdgpu/liverpool.cpp",
      "                task = queue.submits.front();\n            }\n            task.resume();\n",
      "                task = queue.submits.front();\n            }\n            Vulkan::BcpsQueue(curr_qid);\n            task.resume();\n",
      "Vulkan::BcpsQueue(curr_qid);")
patch("src/video_core/amdgpu/liverpool.cpp",
      "namespace Vulkan {\nvoid BcpsFrameParsed();\n",
      "namespace Vulkan {\nvoid BcpsQueue(int queue);\nvoid BcpsFrameParsed();\n",
      "void BcpsQueue(int queue);")
# The game's own synchronisation: what a draw wrote is visible to later reads only after one of these.
patch("src/video_core/amdgpu/liverpool.cpp",
      "void BcpsFrameParsed();\nvoid BcpsCeDump(u64 addr, u32 bytes);\n",
      "void BcpsFrameParsed();\nextern u32 g_bcps_guest_sync, g_bcps_cs_wait;\nvoid BcpsSyncNote(const u32* packet);\nvoid BcpsCeDump(u64 addr, u32 bytes);\n",
      "void BcpsSyncNote(")
patch("src/video_core/amdgpu/liverpool.cpp",
      "            const u32 count = header->type3.NumWords();\n            const PM4ItOpcode opcode = header->type3.opcode;\n            switch (opcode) {\n            case PM4ItOpcode::Nop: {\n                const auto* nop = reinterpret_cast<const PM4CmdNop*>(header);\n",
      "            const u32 count = header->type3.NumWords();\n            const PM4ItOpcode opcode = header->type3.opcode;\n"
      "            Vulkan::BcpsSyncNote(reinterpret_cast<const u32*>(header));\n"
      "            if (opcode == PM4ItOpcode::EventWrite) {\n"
      "                // counters and the vertex reuse flush move no pixels\n"
      "                const u32 event = reinterpret_cast<const u32*>(header)[1] & 0x3f;\n"
      "                Vulkan::g_bcps_guest_sync += event != 0x15 && event != 0x38 && event != 0x39 && event != 0x24;\n"
      "            } else if (opcode == PM4ItOpcode::EventWriteEos || opcode == PM4ItOpcode::EventWriteEop || opcode == PM4ItOpcode::AcquireMem ||\n"
      "                       opcode == PM4ItOpcode::WaitRegMem || opcode == PM4ItOpcode::DmaData) {\n"
      "                ++Vulkan::g_bcps_guest_sync;\n"
      "            }\n"
      "            switch (opcode) {\n            case PM4ItOpcode::Nop: {\n                const auto* nop = reinterpret_cast<const PM4CmdNop*>(header);\n",
      "g_bcps_guest_sync += event")
patch("src/video_core/amdgpu/liverpool.cpp",
      "        const PM4ItOpcode opcode = header->type3.opcode;\n\n        const auto* it_body = reinterpret_cast<const u32*>(header) + 1;\n",
      "        const PM4ItOpcode opcode = header->type3.opcode;\n"
      "        Vulkan::BcpsSyncNote(reinterpret_cast<const u32*>(header));\n"
      "\n        const auto* it_body = reinterpret_cast<const u32*>(header) + 1;\n",
      "        Vulkan::BcpsSyncNote(reinterpret_cast<const u32*>(header));\n\n")
patch("src/video_core/amdgpu/liverpool.cpp",
      "    size_t acb_size = acb.size_bytes();\n",
      "    size_t acb_size = acb.size_bytes();\n    ++Vulkan::g_bcps_cs_wait; // the CPU may have waited before it sent this\n",
      "g_bcps_cs_wait; // the CPU")
patch("src/video_core/amdgpu/liverpool.cpp",
      "    auto base_addr = reinterpret_cast<uintptr_t>(dcb.data());\n    while (!dcb.empty()) {\n",
      "    ++Vulkan::g_bcps_guest_sync; // a submission ends with a flush of all caches\n    ++Vulkan::g_bcps_cs_wait;\n"
      "    auto base_addr = reinterpret_cast<uintptr_t>(dcb.data());\n    while (!dcb.empty()) {\n",
      "a submission ends with a flush")
label("0", "event_eos", "                event_eos->SignalFence([](void* address, u64 data, u32 num_bytes) {\n", " " * 16, "")
label("1", "event_eop", "                event_eop->SignalFence(\n", " " * 16, "event_eop->int_sel")
label("3", "release_mem", "            release_mem->SignalFence(\n", " " * 12, "release_mem->int_sel")
wait = ("wait_reg_mem->mem_space.Value() == PM4CmdWaitRegMem::MemSpace::Memory &&\n{0}    "
        "(bcps_label = rasterizer->BcpsShadowLabelWait(wait_reg_mem->Address<u64>(), wait_reg_mem->ref, wait_reg_mem->mask,\n{0}"
        "                                    u32(wait_reg_mem->function.Value()))) != 0")
for anchor, pad in (("                const u64* wait_addr = wait_reg_mem->Address<u64*>();\n", " " * 16),
                    ("            while (!wait_reg_mem->Test(regs.reg_array)) {\n                YIELD_ASC(vqid);\n", " " * 12)):
    turn = "YIELD_GFX()" if pad == " " * 16 else "YIELD_ASC(vqid)"
    new = (f"{pad}int bcps_label = 0;\n{pad}BcpsWaitSay bcps_say{{wait_reg_mem, curr_qid}};\n{pad}while (rasterizer && " + wait.format(pad) + f") {{\n{pad}    if (bcps_label == 1) {{\n"
           f"{pad}        break;\n{pad}    }}\n{pad}    {turn}; // the label comes from a queue that has not been read so far\n{pad}}}\n"
           f"{pad}if (bcps_label == 1) {{\n{pad}    break;\n{pad}}}\n") + anchor
    patch("src/video_core/amdgpu/liverpool.cpp", anchor, new, new)
for anchor, pad in (("                    std::memcpy(address, write_data->data, data_size);\n", " " * 20),
                    ("                std::memcpy(write_data->Address<void*>(), write_data->data, data_size);\n", " " * 16)):
    # an earlier version of this script waited here and left the write to shadPS4: undo it first
    was = (f"{pad}if (rasterizer) {{\n{pad}    rasterizer->BcpsShadowBeforeWrite(write_data->Address<u64>(), data_size);\n"
           f"{pad}}}\n") + anchor
    lp = f"{src}/src/video_core/amdgpu/liverpool.cpp"
    text = open(lp).read()
    if was in text:
        open(lp, "w").write(text.replace(was, anchor))
    new = (f"{pad}if (!rasterizer || !rasterizer->BcpsShadowWriteData(write_data->Address<u64>(), write_data->data, data_size)) {{\n"
           f"    {anchor}{pad}}}\n")
    patch("src/video_core/amdgpu/liverpool.cpp", anchor, new, new)
patch("src/video_core/amdgpu/liverpool.h",
      "#include <mutex>\n",
      "#include <memory>\n#include <mutex>\n",
      "#include <memory>\n#include <mutex>\n")
patch("src/video_core/amdgpu/liverpool.h",
      "    Task ProcessGraphics(std::span<const u32> dcb);\n",
      "    Task ProcessGraphics(std::span<const u32> dcb,\n"
      "                         std::shared_ptr<const std::vector<u32>> keep = {});\n",
      "std::shared_ptr<const std::vector<u32>> keep = {});")
patch("src/video_core/amdgpu/liverpool.h",
      "    Task ProcessCeUpdate(std::span<const u32> ccb);\n",
      "    Task ProcessCeUpdate(std::span<const u32> ccb,\n"
      "                         std::shared_ptr<const std::vector<u32>> keep = {});\n",
      "ProcessCeUpdate(std::span<const u32> ccb,\n")
patch("src/video_core/amdgpu/liverpool.cpp",
      "Liverpool::Task Liverpool::ProcessCeUpdate(std::span<const u32> ccb) {\n"
      "    FIBER_ENTER(ccb_task_name);\n",
      "Liverpool::Task Liverpool::ProcessCeUpdate(std::span<const u32> ccb,\n"
      "                                           std::shared_ptr<const std::vector<u32>> keep) {\n"
      "    FIBER_ENTER(ccb_task_name);\n"
      "    if (keep) {\n"
      "        ccb = {keep->data(), keep->size()};\n"
      "    }\n",
      "ProcessCeUpdate(std::span<const u32> ccb,\n                                           std::shared_ptr")
patch("src/video_core/amdgpu/liverpool.cpp",
      "Liverpool::Task Liverpool::ProcessGraphics(std::span<const u32> dcb) {\n"
      "    FIBER_ENTER(dcb_task_name);\n",
      "Liverpool::Task Liverpool::ProcessGraphics(std::span<const u32> dcb,\n"
      "                                           std::shared_ptr<const std::vector<u32>> keep) {\n"
      "    FIBER_ENTER(dcb_task_name);\n"
      "    if (keep) {\n"
      "        dcb = {keep->data(), keep->size()};\n"
      "    }\n",
      "ProcessGraphics(std::span<const u32> dcb,\n                                           std::shared_ptr")
patch("src/video_core/amdgpu/liverpool.cpp",
      "            auto task =\n"
      "                ProcessCeUpdate({indirect_buffer->Address<const u32>(), indirect_buffer->ib_size});\n",
      "            std::shared_ptr<const std::vector<u32>> ib_keep;\n"
      "            std::span<const u32> ib_span{indirect_buffer->Address<const u32>(),\n"
      "                                         indirect_buffer->ib_size};\n"
      "            if (EmulatorSettings.IsCopyGpuBuffers() && !ib_span.empty()) {\n"
      "                ib_keep = std::make_shared<const std::vector<u32>>(ib_span.begin(), ib_span.end());\n"
      "                ib_span = *ib_keep;\n"
      "            }\n"
      "            auto task = ProcessCeUpdate(ib_span, std::move(ib_keep));\n",
      "ProcessCeUpdate(ib_span, std::move(ib_keep))")
patch("src/video_core/amdgpu/liverpool.cpp",
      """                if (indirect_buffer->chain) {
                    // A chained buffer replaces the current one: the CP never comes back to the
                    // rest of this buffer, which in reused segments still holds old commands.
                    dcb = {indirect_buffer->Address<const u32>(), indirect_buffer->ib_size};
                    base_addr = reinterpret_cast<uintptr_t>(dcb.data());
                    continue;
                }
                auto task = ProcessGraphics(
                    {indirect_buffer->Address<const u32>(), indirect_buffer->ib_size});
""",
      """                std::shared_ptr<const std::vector<u32>> ib_keep;
                std::span<const u32> ib_span{indirect_buffer->Address<const u32>(),
                                             indirect_buffer->ib_size};
                if (EmulatorSettings.IsCopyGpuBuffers() && !ib_span.empty()) {
                    ib_keep = std::make_shared<const std::vector<u32>>(ib_span.begin(), ib_span.end());
                    ib_span = *ib_keep;
                }
                if (indirect_buffer->chain) {
                    // A chained buffer replaces the current one: the CP never comes back to the
                    // rest of this buffer, which in reused segments still holds old commands.
                    keep = std::move(ib_keep);
                    dcb = ib_span;
                    base_addr = reinterpret_cast<uintptr_t>(dcb.data());
                    continue;
                }
                auto task = ProcessGraphics(ib_span, std::move(ib_keep));
""",
      "ProcessGraphics(ib_span, std::move(ib_keep))")
patch("src/video_core/amdgpu/liverpool.cpp",
      """    if (EmulatorSettings.IsCopyGpuBuffers()) {
        std::tie(dcb, ccb) = CopyCmdBuffers(dcb, ccb);
    }

    auto task = ProcessGraphics(dcb);
""",
      """    // Keep per-submission copies alive in the coroutine frames. The previous shared scratch
    // vectors were reset by SubmitDone and could be overwritten by the next submission while a
    // yielded fiber still referenced them, corrupting the PM4 stream (type-0 packet crash).
    std::shared_ptr<const std::vector<u32>> dcb_keep;
    std::shared_ptr<const std::vector<u32>> ccb_keep;
    if (EmulatorSettings.IsCopyGpuBuffers()) {
        if (!dcb.empty()) {
            dcb_keep = std::make_shared<const std::vector<u32>>(dcb.begin(), dcb.end());
            dcb = *dcb_keep;
        }
        if (!ccb.empty()) {
            ccb_keep = std::make_shared<const std::vector<u32>>(ccb.begin(), ccb.end());
            ccb = *ccb_keep;
        }
    }

    auto task = ProcessGraphics(dcb, std::move(dcb_keep));
""",
      "dcb_keep = std::make_shared")
patch("src/video_core/amdgpu/liverpool.cpp",
      "            ce_submits.emplace(ProcessCeUpdate(ccb).handle);\n",
      "            ce_submits.emplace(ProcessCeUpdate(ccb, std::move(ccb_keep)).handle);\n",
      "ProcessCeUpdate(ccb, std::move(ccb_keep))")
PY

# BCPS: pace plain Gnm command-buffer submission briefly. The guest can build a shared dynamic
# command arena from two threads; PS4's submit path is slow enough that the peer thread has
# finished its auxiliary DCB before the submitter starts the next one. Recreating that pacing
# avoids interleaved DCB writes (observed as corrupted PM4 packets) under timing stress.
python3 - "$SRC" <<'PY_GNM_PACE'
import sys
src = sys.argv[1]
p = f"{src}/src/core/libraries/gnmdriver/gnmdriver.cpp"
s = open(p).read()
if "BCPS_GNM_SUBMIT_PACING" not in s:
    inc_anchor = '#include "core/libraries/kernel/equeue.h"\n'
    if inc_anchor not in s:
        sys.exit("apply.sh: gnm driver include anchor missing")
    if "#include <chrono>" not in s:
        s = s.replace(inc_anchor, "#include <chrono>\n#include <cstdlib>\n#include <thread>\n" + inc_anchor, 1)
    old = """    std::scoped_lock lk{m_submit_lock};
    WaitGpuIdle();

    return PerformSubmit(count, const_cast<const u32**>(dcb_gpu_addrs), dcb_sizes_in_bytes,
                         const_cast<const u32**>(ccb_gpu_addrs), ccb_sizes_in_bytes);
}
"""
    new = """    s32 bcps_submit_ret;
    {
        std::scoped_lock lk{m_submit_lock};
        WaitGpuIdle();
        bcps_submit_ret =
            PerformSubmit(count, const_cast<const u32**>(dcb_gpu_addrs), dcb_sizes_in_bytes,
                          const_cast<const u32**>(ccb_gpu_addrs), ccb_sizes_in_bytes);
    }
    // BCPS_GNM_SUBMIT_PACING: emulate PS4 submit-path pacing outside m_submit_lock so a
    // peer guest thread can finish its auxiliary DCB before the submitter starts the next one.
    int bcps_pause_us = 0; // was 250 before the submits waited for the frame before
    if (const char* bcps_pace = std::getenv("BCPS_GNM_SUBMIT_PAUSE_US");
        bcps_pace && *bcps_pace) {
        bcps_pause_us = std::atoi(bcps_pace);
    }
    if (bcps_pause_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(bcps_pause_us));
    }
    return bcps_submit_ret;
}
"""
    if s.count(old) != 1:
        sys.exit(f"apply.sh: gnm submit pacing anchor count {s.count(old)}")
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
PY_GNM_PACE

# BCPS udmabuf: make the BackingDmem memfd sealable (F_SEAL_SHRINK) so the native driver can wrap slices of it in
# udmabuf dma-bufs (BCPS_NATIVE_DMEM_IMPORT=1). Harmless when the flag is off.
python3 - "$SRC" <<'PY_UDMABUF'
import sys
src = sys.argv[1]

def patch(path, old, new, marker):
    p = f"{src}/{path}"
    s = open(p).read()
    if marker in s:
        return
    if s.count(old) != 1:
        sys.exit(f"apply.sh: anchor not found once in {path}: {old!r}")
    open(p, "w").write(s.replace(old, new))

patch("src/core/kernel/address_space.cpp",
      '        backing_fd = memfd_create("BackingDmem", 0);',
      '        backing_fd = memfd_create("BackingDmem", MFD_ALLOW_SEALING); // BCPS: udmabuf',
      "BCPS: udmabuf")
patch("src/core/kernel/address_space.cpp",
      "        // Map backing dmem handle.",
      "        fcntl(backing_fd, F_ADD_SEALS, F_SEAL_SHRINK); // BCPS: udmabuf needs F_SEAL_SHRINK\n"
      "        // Map backing dmem handle.",
      "F_ADD_SEALS")
# F_ADD_SEALS / F_SEAL_SHRINK come from <fcntl.h> (needs _GNU_SOURCE, which g++ defines); include it explicitly.
p = f"{src}/src/core/kernel/address_space.cpp"
t = open(p).read()
if "BCPS: fcntl" not in t:
    open(p, "w").write("#include <fcntl.h> // BCPS: fcntl\n" + t)
# The console's memory in pages of 2 MB: native/bcps_huge.h.
patch("src/core/kernel/address_space.cpp",
      "        ASSERT_MSG(ret != MAP_FAILED, \"mmap failed: {}\", strerror(errno));\n        return ret;\n    }\n\n    VAddr Unmap(",
      "        ASSERT_MSG(ret != MAP_FAILED, \"mmap failed: {}\", strerror(errno));\n"
      "        if (fd == -1 && phys_addr != static_cast<PAddr>(-1)) huge.Mapped(phys_addr, size);\n        return ret;\n    }\n\n    VAddr Unmap(",
      "huge.Mapped")
patch("src/core/kernel/address_space.cpp",
      "            LOG_CRITICAL(Kernel_Vmm, \"mmap failed: {}\", strerror(errno));\n            throw std::bad_alloc{};\n        }\n    }\n\n    void* Map(VAddr virtual_addr, PAddr phys_addr, u64 size, PosixPageProtection",
      "            LOG_CRITICAL(Kernel_Vmm, \"mmap failed: {}\", strerror(errno));\n            throw std::bad_alloc{};\n        }\n        huge.Start(backing_fd, BackingSize);\n    }\n\n    BcpsHuge& huge = *new BcpsHuge; // its thread may outlive us\n\n    void* Map(VAddr virtual_addr, PAddr phys_addr, u64 size, PosixPageProtection",
      "huge.Start")
t = open(p).read()
if "bcps_huge.h" not in t:
    open(p, "w").write('#include "video_core/renderer_native/bcps_huge.h"\n' + t)
PY_UDMABUF

# BCPS_CRASH_DUMP=FILE: registers and the memory around them when the game crashes (native/bcps_hook.cpp).
python3 - "$SRC" <<'PY_CRASH'
import sys
p = f"{sys.argv[1]}/src/core/signals.cpp"
s = open(p).read()
a = '            UNREACHABLE_MSG("Unhandled access violation at code address {}: {} address {}",'
if "BcpsCrashDump" not in s:
    if s.count(a) != 1 or s.count("namespace Core {") != 1:
        sys.exit("apply.sh: signals.cpp anchors not found")
    s = s.replace(a, "            Vulkan::BcpsCrashDump(raw_context);\n" + a)
    s = s.replace("namespace Core {", "namespace Vulkan {\nvoid BcpsCrashDump(void* context);\n}\n\nnamespace Core {")
    open(p, "w").write(s)
PY_CRASH

# Small writes into the game's memory: each word once and whole (BcpsGuestStore in shadow/bcps_native.h says why).
python3 - "$SRC" <<'PY_STORE'
import sys
for f, a, b in (
    ("core/kernel/kernel.h", "    bool TryWriteBacking(void* address, const void* data, u64 size);\n",
     """    static void BcpsStore(void* dst, const void* src, u64 size) {
        if (size > 256 || ((std::bit_cast<u64>(dst) | size) & 3)) {
            std::memcpy(dst, src, size);
            return;
        }
        u64 i = 0;
        while (i < size) {
            u8* const to = static_cast<u8*>(dst) + i;
            const u8* const from = static_cast<const u8*>(src) + i;
            if (!(std::bit_cast<u64>(to) & 7) && i + 8 <= size) {
                u64 q;
                std::memcpy(&q, from, 8);
                __atomic_store_n(reinterpret_cast<u64*>(to), q, __ATOMIC_RELEASE);
                i += 8;
            } else {
                u32 d;
                std::memcpy(&d, from, 4);
                __atomic_store_n(reinterpret_cast<u32*>(to), d, __ATOMIC_RELEASE);
                i += 4;
            }
        }
    }
    bool TryWriteBacking(void* address, const void* data, u64 size);
"""),
    ("core/kernel/kernel.cpp", "            std::memcpy(*entry + offset_in_page, src, copy_size);\n            written = true;\n",
     "            BcpsStore(*entry + offset_in_page, src, copy_size);\n            written = true;\n"),
    ("video_core/amdgpu/liverpool.cpp", "std::memcpy(address, write_data->data, data_size);",
     "Core::MemoryManager::BcpsStore(address, write_data->data, data_size);"),
):
    p = f"{sys.argv[1]}/src/{f}"
    s = open(p).read()
    if s.count(a) != 1:
        sys.exit(f"apply.sh: BcpsStore: {f} anchor found {s.count(a)} times")
    open(p, "w").write(s.replace(a, b))
PY_STORE

# A fence store that happens only while the fence still holds what the game put there (WriteLabel in the hook).
python3 - "$SRC" <<'PY_CAS'
import sys
for f, a, b in (
    ("kernel.h", "    bool TryWriteBacking(void* address, const void* data, u64 size);\n",
     "    u32 BcpsCasBacking(VAddr addr, u32 expect, u32 value); // what was there; EXPECT: VALUE is stored\n"),
    ("kernel.cpp", "bool MemoryManager::TryWriteBacking(void* address, const void* data, u64 size) {\n",
     """u32 MemoryManager::BcpsCasBacking(VAddr addr, u32 expect, u32 value) {
    auto* entry = impl.BackingPages().find(addr >> GUEST_PAGE_BITS);
    if (!entry || !*entry || (addr & 3)) {
        return ~0u;
    }
    __atomic_compare_exchange_n(reinterpret_cast<u32*>(*entry + addr % GUEST_PAGE_SIZE), &expect, value, false,
                                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return expect;
}

""")):
    p = f"{sys.argv[1]}/src/core/kernel/{f}"
    s = open(p).read()
    if s.count(a) != 1:
        sys.exit(f"apply.sh: {f} anchor not found")
    open(p, "w").write(s.replace(a, b + a))
PY_CAS

# Vulkan on with the native thread (comparison runs): the command thread serves requests while it waits (bcps_mt_pump).
python3 - "$SRC" <<'PY_PUMP'
import sys
p = f"{sys.argv[1]}/src/video_core/amdgpu/liverpool.h"
s = open(p).read()
if "BcpsPump" not in s:
    a = "private:\n    struct Task {"
    if s.count(a) != 1:
        sys.exit("apply.sh: liverpool.h private section not found")
    open(p, "w").write(s.replace(a, """    void BcpsPump() { // only for the command thread itself
        if (num_commands && gpu_id == std::this_thread::get_id()) {
            ProcessCommands();
        }
    }

""" + a))
PY_PUMP

# Occlusion query answers go behind a queued clear of the same counters (bcps_shadow_query).
python3 - "$SRC" <<'PY_QUERY'
import sys
src = sys.argv[1] + "/src/video_core/"
def patch(path, a, b, marker):
    s = open(src + path).read()
    if marker in s:
        return
    if s.count(a) != 1:
        sys.exit(f"apply.sh: anchor not found once in {path}: {a!r}")
    open(src + path, "w").write(s.replace(a, b))
a = """                        for (s32 i = 0; i < num_counter_pairs; ++i, results += 2) {
"""
patch("amdgpu/liverpool.cpp", a, """                        const bool bcps_queued =
                            rasterizer && rasterizer->BcpsShadowQuery(u64(results), pixel_counter | OcclusionCounterValidMask,
                                                                      num_counter_pairs);
                        for (s32 i = 0; !bcps_queued && i < num_counter_pairs; ++i, results += 2) {
""", "bcps_queued")
PY_QUERY

# Import stubs that a backport redirected in memory get their own bytes back (bcps_plt_repair.h says how).
cp "$HERE/bcps_plt_repair.h" "$SRC/src/core/kernel/bcps_plt_repair.h"
python3 - "$SRC" <<'PY_STUBS'
import sys
p = sys.argv[1] + "/src/core/kernel/self_patches.cpp"
s = open(p).read()
a = """                  std::vector<uintptr_t>& function_starts) {
    for (const auto& [segment_addr, segment_size] : executable_segments) {
        PrePatchInstructions"""
if s.count(a) != 1:
    sys.exit("apply.sh: anchor not found once in self_patches.cpp")
s = s.replace(a, """                  std::vector<uintptr_t>& function_starts) {
    for (const auto& [segment_addr, segment_size] : executable_segments) {
        if (const int n = BcpsRepairImportStubs(reinterpret_cast<u8*>(segment_addr), segment_size)) {
            LOG_WARNING(Core_Linker, "{}: {} import stubs led to an address that is not there, repaired",
                        name, n);
        }
    }
    for (const auto& [segment_addr, segment_size] : executable_segments) {
        PrePatchInstructions""")
i = s.index("#include")
open(p, "w").write(s[:i] + '#include "core/kernel/bcps_plt_repair.h"\n' + s[i:])
PY_STUBS

# Semaphores in the game's own memory, as on the console (bcps_psem.inc says why).
python3 - "$SRC" "$HERE" <<'PY_SEM'
import sys
p = sys.argv[1] + "/src/core/libraries/kernel/threads/semaphore.cpp"
s = open(p).read()
def part(a, b, new):
    """what is from a up to b becomes new"""
    global s
    if s.count(a) != 1 or b not in s[s.index(a):]:
        sys.exit(f"apply.sh: semaphore.cpp looks different at {a!r}")
    i = s.index(a)
    s = s[:i] + new + s[s.index(b, i):]
read = lambda name: open(f"{sys.argv[2]}/{name}").read()
part("struct PthreadSem {", "class OrbisSem {", read("bcps_psem.inc") + "\n")
part("s32 PS4_SYSV_ABI posix_sem_init(", "s32 PS4_SYSV_ABI posix_sem_setname(", read("bcps_psem_api.inc"))
s = s.replace("PthreadSem** sem", "PthreadSem* sem")
a = """    lib.Export<&posix_sem_init>("pDuPEf3m4fI");\n"""
part(a, "    lib.Export<&posix_sem_destroy>", a + """    lib.Export<&posix__umtx_op>("@UMTX@");\n""")
s = "#include <algorithm>\n#include <array>\n#include <atomic>\n#include <utility>\n" + s
import re
nid = re.search(r'STUB\("([^"]{11})", _umtx_op\)', open(sys.argv[1] + "/src/core/aerolib/aerolib.inl").read())
s = s.replace("@UMTX@", nid.group(1))
open(p, "w").write(s)
PY_SEM

# A queue that waits for a label longer than three seconds says so once, with what is known about the label: that is
# what a frozen game looks like from here.
python3 - "$SRC" <<'PY_LONGWAIT'
import re, sys
p = sys.argv[1] + "/src/video_core/amdgpu/liverpool.cpp"
s = open(p).read()
s, n = re.subn(r"while \(!wait_reg_mem->Test\(regs\.reg_array\)\) \{\n( +)(YIELD_\w+\([^)]*\);)",
               r"BcpsLongWait bcps_wait;\n\1while (!wait_reg_mem->Test(regs.reg_array)) {\n\1"
               r"if (bcps_wait.Check(wait_reg_mem, curr_qid)) {\n\1    BcpsTellWait(wait_reg_mem);\n\1}\n\1\2\n\1"
               # Another queue may have queued the label meanwhile: as good as written, long before the GPU gets there.
               r"if (rasterizer && wait_reg_mem->mem_space.Value() == PM4CmdWaitRegMem::MemSpace::Memory &&\n\1    "
               r"rasterizer->BcpsShadowLabelWait(wait_reg_mem->Address<u64>(), wait_reg_mem->ref, wait_reg_mem->mask,\n\1"
               r"                                     u32(wait_reg_mem->function.Value())) == 1) {\n\1    break;\n\1}", s)
if n < 2:
    sys.exit(f"apply.sh: {n} label waits in liverpool.cpp")
a = "Liverpool::Task Liverpool::ProcessCeUpdate("
s = s.replace(a, """namespace {
struct BcpsLongWait {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    u32 rounds = 0;
    bool told = false;

    bool Check(const PM4CmdWaitRegMem* wait, int qid) {
        if (told || (++rounds & 1023) != 0 ||
            std::chrono::steady_clock::now() - start < std::chrono::milliseconds(700)) {
            return false;
        }
        told = true;
        const bool memory = wait->mem_space.Value() == PM4CmdWaitRegMem::MemSpace::Memory;
        LOG_WARNING(Render, "queue {} has waited 0.7 s for {} {:#x}: value {:#x}, mask {:#x}, function {}, "
                    "reference {:#x}", qid, memory ? "address" : "register",
                    memory ? wait->Address<u64>() : wait->Reg(),
                    memory ? *wait->Address<const u32*>() : 0, wait->mask, u32(wait->function.Value()), wait->ref);
        return memory;
    }
};
// BCPS_WAIT_SAY=1: every wait of the command stream for a label that took longer than 0.3 ms.
struct BcpsWaitSay {
    const PM4CmdWaitRegMem* wait;
    int qid;
    u32 was = 0;
    std::chrono::steady_clock::time_point start{};
    BcpsWaitSay(const PM4CmdWaitRegMem* wait_, int qid_) : wait{wait_}, qid{qid_} {
        static const bool on = std::getenv("BCPS_WAIT_SAY") != nullptr;
        if (!on || wait->mem_space.Value() != PM4CmdWaitRegMem::MemSpace::Memory) {
            wait = nullptr;
            return;
        }
        was = *wait->Address<const u32*>();
        start = std::chrono::steady_clock::now();
    }
    ~BcpsWaitSay() {
        if (!wait) {
            return;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (ms > 0.3) {
            std::fprintf(stderr, "WAIT-SAY at=%.1f queue=%d addr=%#llx was=%#x now=%#x ref=%#x func=%u %.2f ms\\n",
                         std::chrono::duration<double, std::milli>(start.time_since_epoch()).count(), qid,
                         (unsigned long long)wait->Address<u64>(), was, *wait->Address<const u32*>(), wait->ref,
                         u32(wait->function.Value()), ms);
        }
    }
};
} // namespace

void Liverpool::BcpsTellWait(const PM4CmdWaitRegMem* wait) {
    const VAddr addr = wait->Address<u64>();
    std::string text;
    for (u32 i = 0; i < num_mapped_queues; ++i) {
        std::scoped_lock lock{mapped_queues[i].m_access};
        text += fmt::format(" {}:{}", i, mapped_queues[i].submits.size());
    }
    LOG_WARNING(Render, "submissions by queue:{}; the address is {}written by the GPU, {}written by the CPU", text,
                rasterizer && rasterizer->GetBufferCache().IsRegionGpuModified(addr, 4) ? "" : "not ",
                rasterizer && rasterizer->GetBufferCache().IsRegionCpuModified(addr, 4) ? "" : "not ");
    if (rasterizer) {
        rasterizer->BcpsTellLabels(addr);
    }
    for (int i = -8; i < 8; i += 4) {
        const u32* m = reinterpret_cast<const u32*>(addr & ~u64{15}) + i * 1;
        LOG_WARNING(Render, "{:#x}: {:x} {:x} {:x} {:x}", reinterpret_cast<u64>(m), m[0], m[1], m[2], m[3]);
    }
}

""" + a, 1)
s = s.replace("#include", "#include <chrono>\n#include", 1)
open(p, "w").write(s)
p = sys.argv[1] + "/src/video_core/amdgpu/liverpool.h"
s = open(p).read()
a = "    void ReserveCopyBufferSpace() {\n"
if s.count(a) != 1:
    sys.exit("apply.sh: liverpool.h looks different")
s = s.replace(a, "    void BcpsTellWait(const PM4CmdWaitRegMem* wait);\n\n" + a)
open(p, "w").write(s)
p = sys.argv[1] + "/src/core/libraries/gnmdriver/gnmdriver.cpp"
s = open(p).read()
a = "    LOG_DEBUG(Lib_GnmDriver, \"vqid {}, offset_dw {}\", gnm_vqid, next_offs_dw);\n"
if s.count(a) != 1:
    sys.exit("apply.sh: sceGnmDingDong looks different")
s = s.replace(a, a + "    Vulkan::BcpsNoteDoorbell(gnm_vqid, next_offs_dw);\n")
open(p, "w").write(s)
PY_LONGWAIT

# After the end of a frame shadPS4 holds back every new submission until the command processor has run dry. When a
# graphics queue waits for a label that the held back compute submission would write, both wait forever (The Last of Us
# Remastered, 14th frame). The console does not hold a doorbell back, so it goes through once the queues stand still.
python3 - "$SRC" <<'PY_DOORBELL'
import sys
def edit(name, *pairs):
    p = f"{sys.argv[1]}/src/{name}"
    s = open(p).read()
    for old, new in pairs:
        if s.count(old) != 1:
            sys.exit(f"apply.sh: {name}: {old!r} is there {s.count(old)} times, not once")
        s = s.replace(old, new)
    open(p, "w").write(s)
edit("video_core/amdgpu/liverpool.h", ("    void BcpsTellWait(", """    /// Every queue with work waits for something: only a new submission or the game can move them.
    bool BcpsQueuesStuck() const noexcept {
        return bcps_idle_rounds.load(std::memory_order_relaxed) > 256;
    }

    /// Graphics has run dry and what is left on the compute queues waits: for the next graphics submission, perhaps.
    bool BcpsComputeWaits() {
        GpuQueue& gfx = mapped_queues[GfxQueueId];
        std::scoped_lock lk{gfx.m_access};
        return gfx.submits.empty() && BcpsQueuesStuck();
    }

    std::atomic<u32> bcps_idle_rounds{0};
    void BcpsTellWait("""))
# The same the other way round: a compute queue that waits for a label in the next graphics submission (God of War, 119th
# frame) must not hold that submission back. The frame is over when graphics has run dry and the rest waits.
edit("video_core/amdgpu/liverpool.cpp", ("""        while ((num_submits || num_commands) && !stoken.stop_requested()) {
""", """        while ((num_submits || num_commands) && !stoken.stop_requested() &&
               !(submit_done && !num_commands && BcpsComputeWaits())) {
"""), ("""            task.resume();

            if (task.done()) {
""", """            task.resume();
            bcps_idle_rounds.fetch_add(1, std::memory_order_relaxed);

            if (task.done()) {
                bcps_idle_rounds.store(0, std::memory_order_relaxed);
"""))
edit("core/libraries/gnmdriver/gnmdriver.cpp", ("""    std::scoped_lock lk{m_submit_lock};
    WaitGpuIdle();
    Vulkan::BcpsFrameWait(Vulkan::BcpsFrameToken(), 1);

    if (DebugState.ShouldPauseInSubmit()) {
        DebugState.PauseGuestThreads();
    }

    auto vqid = gnm_vqid - 1;
""", """    std::scoped_lock lk{m_submit_lock};
    {
        std::unique_lock lock{m_wait_idle};
        while (!cv_lock.wait_for(lock, std::chrono::microseconds(100), [] { return submission_lock == 0; }) &&
               !liverpool->BcpsQueuesStuck()) {
        }
    }
    Vulkan::BcpsFrameWait(Vulkan::BcpsFrameToken(), 1);

    if (DebugState.ShouldPauseInSubmit()) {
        DebugState.PauseGuestThreads();
    }

    auto vqid = gnm_vqid - 1;
"""))
PY_DOORBELL

# Large copies of the game's memory by several threads (the file says why).
python3 "$HERE/bcps_copy.py" "$SRC"

# General picture fixes (the file says what and why).
python3 "$HERE/bcps_fixes.py" "$SRC"

# The loop over the game's packets (the file says what and why).
python3 "$HERE/bcps_regs.py" "$SRC"

# The emulator without Vulkan (the file says what and why).
python3 "$HERE/bcps_cut.py" "$SRC"
python3 "$HERE/bcps_packets.py" "$SRC"
# What earlier starts found out about a game's programs (bcps_front_cache.h) stays good as long as the recompiler is the same, whatever else is built anew.
V=$(cd "$SRC/src" && find shader_recompiler video_core/amdgpu/resource.h video_core/amdgpu/pixel_format.h video_core/amdgpu/regs_shader.h common/serdes.h \
    video_core/renderer_native/shader_info.cpp video_core/renderer_native/programs.cpp video_core/renderer_native/bcps_front_cache.h -type f | sort | xargs cat | sha256sum | cut -c1-16)
printf '#pragma once\ninline constexpr unsigned long long kBcpsFrontVersion = 0x%sull;\n' "$V" > "$SRC/src/video_core/renderer_native/bcps_front_version.h"
