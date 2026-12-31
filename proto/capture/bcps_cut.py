#!/usr/bin/env python3
"""The emulator without Vulkan (after all other patches).

Its renderer, its caches of buffers and images, its page tracking, its shader back end and the Vulkan part of its windows are
left out of the build. In their place: native/ (what the command processor asks for goes to the layer, libbcps_shadow.so; the
windows are drawn by the processor) and ../screen (the finished picture to the screen).

  bcps_cut.py ROOT          ROOT: the patched shadPS4
  bcps_cut.py ROOT --files  the tracked files it changes, to be put back before patching
"""
import pathlib, re, shutil, sys

ROOT = pathlib.Path(sys.argv[1])
SRC = ROOT / "src"
HERE = pathlib.Path(__file__).resolve().parent
OUT = SRC / "video_core/renderer_native"

NAMES = """video_core/amdgpu/bcps_regs.h video_core/amdgpu/liverpool.cpp video_core/amdgpu/liverpool.h
core/libraries/gnmdriver/gnmdriver.cpp core/libraries/videoout/driver.h core/libraries/videoout/driver.cpp
core/libraries/videoout/video_out.cpp core/debug_state.cpp core/debug_state.h core/devtools/layer.cpp core/devtools/options.cpp
core/devtools/widget/shader_list.cpp core/signals.cpp core/kernel/dmem_map.h core/kernel/dmem_map.cpp core/kernel/blockpool.h
core/kernel/blockpool.cpp core/kernel/vm_map.h core/kernel/vm_map.cpp core/kernel/kernel.h core/kernel/kernel.cpp core/ipc/ipc.cpp
shader_recompiler/ir/passes/ring_access_elimination.cpp shader_recompiler/ir/passes/lower_user_clip_planes.cpp
shader_recompiler/frontend/translate/scalar_flow.cpp emulator.cpp
sdl_window.cpp input/controller.cpp input/controller.h core/libraries/pad/pad.cpp imgui/big_picture/imgui_impl_sdl3_big_picture.cpp imgui/renderer/imgui_core.cpp imgui/renderer/imgui_core.h
imgui/renderer/texture_manager.cpp imgui/renderer/texture_manager.h""".split()

if "--files" in sys.argv:
    made_by_us = {"video_core/amdgpu/bcps_regs.h"}
    print("\n".join(["CMakeLists.txt"] + ["src/" + n for n in NAMES if n not in made_by_us]))
    sys.exit()


class File:
    def __init__(self, path):
        self.path, self.t = path, path.read_text()

    def sub(self, old, new, count=1):
        n = self.t.count(old)
        assert n == count or (count is None and n), f"{self.path}: {n} times instead of {count}: {old[:80]!r}"
        self.t = self.t.replace(old, new)

    def re(self, old, new, count=1):
        self.t, n = re.subn(old, new, self.t, flags=re.S)
        assert n == count or (count is None and n), f"{self.path}: {n} times instead of {count}: {old[:80]!r}"

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        if not kind and self.t != self.path.read_text():
            self.path.write_text(self.t)


def copy(src, dst, change=None):
    text = src.read_text()
    text = change(text) if change else text
    if not dst.exists() or dst.read_text() != text:
        dst.write_text(text)


native = lambda t: t.replace("namespace Vulkan", "namespace Native")
flat = lambda t: t.replace('"../helix/', '"').replace('"../screen/', '"').replace('"ffx/', '"')
OUT.mkdir(exist_ok=True)
for f in "presenter.h presenter.cpp rasterizer.h rasterizer.cpp programs.h programs.cpp meta.h shader_info.cpp bcps_drawctl.h bcps_rate.h bcps_huge.h bcps_pad_sdl.h bcps_alone.h bcps_menu.h bcps_hook.cpp".split():
    copy(HERE / "native" / f, OUT / f)
for f in "imgui_core.h imgui_core.cpp imgui_impl_soft.h imgui_impl_soft.cpp texture_manager.h texture_manager.cpp".split():
    copy(HERE / "native" / f, SRC / "imgui/renderer" / f)
for f in "bcps_screen.h bcps_screen.c bcps_gpu.h bcps_gpu.c screen_cs.inc".split():
    copy(HERE.parent / "screen" / f, OUT / f, flat)
for f in "bcps_motion.h bcps_motion.c".split():
    copy(HERE.parent / "motion" / f, SRC / "input" / f)
# HelixSR on our own GPU code; of Vulkan it takes the shapes of the structures (a header), nothing else.
for f in "hx.h hx.c hx_cs.inc fg.h fg.c ffx_framegen.h hv.h hv.c pe_host.h pe_host.c ffx/ffx_upscale.h ffx/ffx_api.h ffx/ffx_api_types.h".split():
    copy(HERE.parent / "helix" / f, OUT / f.split("/")[-1], flat)
copy(HERE.parent / "shadow/bcps_shadow.h", OUT / "bcps_shadow.h")
copy(HERE.parent / "shadow/bcps_hx_frame.h", OUT / "bcps_hx_frame.h")
copy(HERE / "bcps_front_cache.h", OUT / "bcps_front_cache.h", native)
copy(HERE / "bcps_indirect.h", OUT / "bcps_indirect.h")

# The names.
for n in NAMES:
    with File(SRC / n) as f:
        for old, new in (("renderer_vulkan/vk_presenter.h", "renderer_native/presenter.h"),
                         ("renderer_vulkan/vk_rasterizer.h", "renderer_native/rasterizer.h"),
                         ("renderer_vulkan/vk_pipeline_cache.h", "renderer_native/programs.h")):
            f.t = f.t.replace(old, new)
        f.t = re.sub(r"\bVulkan::PipelineCache\b", "Native::ProgramCache", f.t)
        f.t = re.sub(r"\bVulkan::", "Native::", f.t).replace("namespace Vulkan", "namespace Native")
        f.t = f.t.replace("LOG_WARNING(Render_Vulkan", "LOG_WARNING(Render")

with File(SRC / "video_core/amdgpu/liverpool.cpp") as f:
    f.re(r"            if \(rasterizer\) \{\n                rasterizer->OnSubmit\(\);\n                rasterizer->Flush\(\);\n            \}\n", "")
    f.re(r'; the address is \{\}written by the GPU, \{\}written by the CPU", text,\n.*?IsRegionCpuModified\(addr, 4\) \? "" : "not "\);', '", text);')
    f.re(r"                case PM4CmdNop::PayloadType::DebugMarkerPush: \{.*?case PM4CmdNop::PayloadType::DebugMarkerPop: \{.*?\n                    break;\n                \}\n",
         "                case PM4CmdNop::PayloadType::DebugMarkerPush:\n                case PM4CmdNop::PayloadType::DebugColorMarkerPush:\n"
         "                case PM4CmdNop::PayloadType::DebugMarkerPop:\n                    break;\n")
    f.re(r"                    if \(rasterizer\) \{\n                        rasterizer->Finish\(\);\n.*?\n                    \}\n",
         '                    LOG_ERROR(Render, "The counter {:#x} of the GDS is not stored", event_eos->gds_index.Value());\n')
with File(SRC / "core/kernel/kernel.cpp") as f:
    f.re(r"    if \(rasterizer\) \{\n        rasterizer->InvalidateMemory\(addr, size\);\n    \}\n", "")
with File(SRC / "core/libraries/videoout/driver.cpp") as f:
    f.sub("        presenter->RegisterVideoOutSurface(group, address);\n", "")
    # A game hears that its picture is shown when the picture is drawn, not when our upscaler is done with it (7 ms with
    # HelixSR).
    f.sub("    // Present the frame.\n    presenter->Present(req.frame);\n", "    presenter->Drawn(req.frame);\n")
    f.sub("        --bcps_coming;\n    }\n    port->SignalVoLabel();\n", "        --bcps_coming;\n    }\n    port->SignalVoLabel();\n    presenter->Present(req.frame);\n"
          "    std::scoped_lock lock{mutex};\n    bcps_showing = -1;\n    if (bcps_held) {\n        bcps_held = false;\n        presenter->Let();\n    }\n")
    # The screen reads the buffer itself. Given away while it does (4 ms a frame in Horizon with HelixSR), the buffer is held: only
    # what the game draws into it waits (bcps_native_hold). BCPS_VO_HOLD=0: the game waits.
    f.sub("        port->prev_index = req.index;\n", "        port->prev_index = bcps_showing = req.index;\n        bcps_frame = req.frame;\n")
    f.sub("                                              : 0;\n", "                    : bcps_showing == index && !(bcps_held = presenter->Hold(bcps_frame)) ? 5\n                                              : 0;\n")
    f.sub("    // Update HDR status before presenting.\n    presenter->SetHDR(req.port->is_hdr);\n\n", "")
    f.sub("                    : bcps_last == index      ? 4\n                    : !presenter->BcpsShown() ? 5\n",
          "                    : bcps_last == index      ? 4\n")
    f.sub(", copy not done %.2f", ", being read %.2f")
    f.re(r"void VideoOutDriver::DrawBlankFrame\(\) \{.*?\n\}\n\nvoid VideoOutDriver::DrawLastFrame\(\) \{.*?\n\}\n",
         "void VideoOutDriver::DrawBlankFrame() {\n    presenter->Present(presenter->PrepareBlankFrame(), false);\n}\n\n"
         "void VideoOutDriver::DrawLastFrame() {\n    presenter->PresentAgain();\n}\n")
    f.sub("presenter->PrepareBlankFrame(false)", "presenter->PrepareBlankFrame()")
with File(SRC / "core/libraries/videoout/driver.h") as f:
    f.sub("    s32 bcps_last = -1;  // the buffer of the newest one\n",
          "    s32 bcps_last = -1;  // the buffer of the newest one\n    s32 bcps_showing = -1; // the buffer whose picture is being put on the screen\n    Native::Frame* bcps_frame = nullptr; // that picture\n    bool bcps_held = false; // the game has the buffer back meanwhile\n")
with File(SRC / "core/libraries/videoout/video_out.cpp") as f:
    f.re(r"    if \(presenter->IsHDRSupported\(\)\) \{.*?\n    \}\n", "")
with File(SRC / "core/debug_state.h") as f:
    f.sub('#include "video_core/renderer_vulkan/vk_common.h"\n', "")
    f.sub("vk::ShaderModule module", "u64 module", 3)
with File(SRC / "core/debug_state.cpp") as f:
    f.sub("vk::ShaderModule module", "u64 module")
with File(SRC / "core/devtools/widget/shader_list.cpp") as f:
    f.re(r"void ShaderList::Selection::ReloadShader\(DebugStateType::ShaderDump& value\) \{.*?\n\}\n",
         "void ShaderList::Selection::ReloadShader(DebugStateType::ShaderDump&) {}\n")
with File(SRC / "emulator.cpp") as f:
    f.sub('#include "video_core/cache_storage.h"\n', "")
    f.sub("    Storage::DataBase::Instance().Close();\n", "")
    f.re(r'    LOG_INFO\(Config, "Vulkan [^;]*;\n', "", None)
with File(SRC / "sdl_window.cpp") as f:
    f.sub('    SDL_SetNumberProperty(props, "flags", SDL_WINDOW_VULKAN);\n', "")
    f.sub("    if (!SDL_Init(SDL_INIT_VIDEO)) {", '    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "x11"); // the pictures go there (video_core/renderer_native/bcps_screen.h)\n'
          "    if (!SDL_Init(SDL_INIT_VIDEO)) {")
    # The motion sensor of the real pad, beside Steam's own pad without one.
    f.sub("    SDL_InitSubSystem(SDL_INIT_GAMEPAD);\n", """    SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    static Input::GameControllers* pads = &controllers;
    MotionStart([](const float gyro[3], const float accel[3], uint64_t) {
        (*pads)[0]->UpdateAcceleration(accel);
        (*pads)[0]->UpdateGyro(gyro);
    });
""")
    f.sub('#include "input/controller.h"\n', '#include "input/bcps_motion.h"\n#include "input/controller.h"\n')
with File(SRC / "input/controller.cpp") as f:
    f.sub("                if (EmulatorSettings.IsMotionControlsEnabled()) {\n", """                if (i == 0) {
                    MotionWanted(!SDL_GamepadHasSensor(pad, SDL_SENSOR_GYRO));
                }
                if (EmulatorSettings.IsMotionControlsEnabled()) {
""")
    f.sub('#include "input/controller.h"\n', '#include "input/bcps_motion.h"\n#include "input/controller.h"\n')
    # Which way up the pad is: held by the pull of the earth.
    f.sub("    CalculateOrientation(m_state.angularVelocity, delta_time, m_state.orientation, orientation);\n", """    auto rate = m_state.angularVelocity;
    MotionLevel(&m_up, &m_state.orientation.x, accel_buf, &rate.x);
    CalculateOrientation(rate, delta_time, m_state.orientation, orientation);
""")
    f.sub("    m_state.orientation = {0.0f, 0.0f, 0.0f, 1.0f};\n", "    m_state.orientation = {0.0f, 0.0f, 0.0f, 1.0f};\n    m_up = {};\n")
    f.sub("    m_state.connected = false;\n    m_last_orientation_update = 0;\n", "    m_state.connected = false;\n    m_last_orientation_update = 0;\n    m_up = {};\n")
with File(SRC / "input/controller.h") as f:
    f.sub("    u64 m_last_orientation_update{};\n", "    u64 m_last_orientation_update{};\n    MotionUp m_up{};\n")
    f.sub("#pragma once\n", '#pragma once\n\n#include "input/bcps_motion.h"\n')
with File(SRC / "core/libraries/pad/pad.cpp") as f:
    f.re(r" \* 0\.098;", " / 9.80665f; // in g", 3)
    f.re(r"(scePadSetMotionSensorState\(s32 handle, bool bEnable\) \{\n)    LOG_ERROR\(Lib_Pad, \"\(STUBBED\) called\"\);\n", r"\1    MotionAsked(bEnable);\n")
    f.sub('    LOG_INFO(Lib_Pad, "scePadResetOrientation called handle = {}", handle);\n', '    MotionNote("this way up is straight (reset)");\n')
    for name, what in ("AngularVelocityDeadband", "small turns are none"), ("TiltCorrection", "tilt corrected"):
        f.re(r'(scePadSet%sState\(s32 handle, bool bEnable\) \{\n)    LOG_ERROR\(Lib_Pad, "\(STUBBED\) called"\);\n' % name,
             r'\1    MotionNote(bEnable ? "%s: on" : "%s: off");\n' % (what, what))
    f.sub('#include "input/controller.h"\n', '#include "input/bcps_motion.h"\n#include "input/controller.h"\n')
with File(SRC / "imgui/big_picture/imgui_impl_sdl3_big_picture.cpp") as f:
    f.re(r"// Vulkan support \(the Vulkan renderer.*?\n\}\n\n", "")
    f.sub("    platform_io.Platform_CreateVkSurface = ImGui_ImplSDL3_CreateVkSurface;\n", "")
    f.sub("(bd->UseVulkan ? SDL_WINDOW_VULKAN : 0)", "0")

with File(ROOT / "CMakeLists.txt") as f:
    f.re(r"               src/video_core/(renderer_vulkan|buffer_cache|texture_cache)/[^\n]*\n", "", None)
    f.re(r"               src/video_core/(cache_storage|page_manager)\.(cpp|h)\n", "", 4)
    f.re(r"                      src/shader_recompiler/backend/spirv/[^\n]*\n", "", None)
    f.sub("               src/video_core/renderdoc.cpp\n",
          "".join(f"               src/video_core/renderer_native/{n}\n" for n in
                  "bcps_gpu.c bcps_gpu.h ffx_framegen.h fg.c fg.h hv.c hv.h hx.c hx.h pe_host.c pe_host.h bcps_hook.cpp bcps_screen.c meta.h presenter.cpp presenter.h programs.cpp programs.h rasterizer.cpp rasterizer.h shader_info.cpp".split())
          + "               src/video_core/renderdoc.cpp\n")
    f.sub("set(INPUT src/input/controller.cpp\n", "set(INPUT src/input/bcps_motion.c\n          src/input/bcps_motion.h\n          src/input/controller.cpp\n")
    f.sub("imgui/renderer/imgui_impl_vulkan.", "imgui/renderer/imgui_impl_soft.", 2)
    f.sub(" GPUOpen::VulkanMemoryAllocator", "")
    # SDL (the window, sound and pads) could load Vulkan by itself, too.
    f.sub("add_subdirectory(externals)\n", 'set(SDL_VULKAN OFF CACHE BOOL "" FORCE)\nadd_subdirectory(externals)\n')
    f.sub(" sirit Vulkan::Headers", " xcb xcb-dri3 xcb-present")
    f.sub("target_link_libraries(shadps4 PRIVATE spdlog::spdlog)\n", "target_include_directories(shadps4 PRIVATE externals/vulkan-headers/include) # hv.c\n"
          "target_link_libraries(shadps4 PRIVATE spdlog::spdlog)\n")
    f.re(r"# Shaders sources\nset\(HOST_SHADERS_INCLUDE.*?target_include_directories\(shadps4 PRIVATE \$\{HOST_SHADERS_INCLUDE\}\)\n", "")

left = [str(p.relative_to(SRC)) for n in NAMES for p in [SRC / n] if re.search(r"\bvk::|\bVulkan::|renderer_vulkan", p.read_text())]
assert not left, left
print("bcps_cut: done")
