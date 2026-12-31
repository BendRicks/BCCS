// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <optional>
#include <system_error>
#include <thread>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <imgui.h>
#include <stb_image_write.h>

#include "common/assert.h"
#include "common/elf_info.h"
#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "common/singleton.h"
#include "common/stb.h"
#include "core/debug_state.h"
#include "core/devtools/layer.h"
#include "core/emulator_settings.h"
#include "core/libraries/kernel/kernel.h"
#include "core/libraries/system/systemservice.h"
#include "imgui/friends_layer.h"
#include "imgui/invitation_prompt_layer.h"
#include "imgui/renderer/imgui_core.h"
#include "imgui/shadnet_notifications_layer.h"
#include "sdl_window.h"
#include "video_core/renderdoc.h"
#include "video_core/renderer_native/bcps_rate.h"
#include "video_core/renderer_native/presenter.h"
#include "video_core/renderer_native/rasterizer.h"

namespace Native {

// bcps_hook.cpp
void BcpsShadowFrame(); // a flip ends the frame it counts
void BcpsDisplayWait(u32 token);
bool BcpsHold(u64 uid);

namespace {

constexpr size_t NumFrames = 4;

std::vector<std::filesystem::path> ScreenshotPaths(const char* kind, u32 count) {
    static std::atomic<u64> sequence{0};
    std::vector<std::filesystem::path> paths;
    if (!count) {
        return paths;
    }
    const auto& dir = Common::FS::GetUserPath(Common::FS::PathType::ScreenshotsDir);
    std::filesystem::create_directories(dir);
    std::string id{Common::ElfInfo::Instance().GameSerial()};
    std::ranges::replace_if(id, [](unsigned char c) { return !std::isalnum(c) && c != '_' && c != '-'; }, '_');
    if (id.empty()) {
        id = "UNKNOWN";
    }
    const auto now = std::chrono::system_clock::now();
    const auto seconds = std::chrono::system_clock::to_time_t(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm local{};
    localtime_r(&seconds, &local);
    for (u32 i = 0; i < count; ++i) {
        paths.emplace_back(dir / fmt::format("{}_{:%Y%m%d_%H%M%S}_{:03}_{}_{:06}.png", id, local, ms, kind, sequence++));
    }
    return paths;
}

void SaveScreenshots(std::vector<std::filesystem::path> paths, std::vector<u8> rgba, u32 width, u32 height) {
    std::thread([paths = std::move(paths), rgba = std::move(rgba), width, height] {
        for (const auto& path : paths) {
            Common::FS::IOFile file(path, Common::FS::FileAccessMode::Create);
            const auto write = [](void* f, void* data, int size) {
                static_cast<Common::FS::IOFile*>(f)->WriteRaw<u8>(data, size);
            };
            if (!file.IsOpen() || !stbi_write_png_to_func(write, &file, int(width), int(height), 4, rgba.data(), 0)) {
                LOG_ERROR(Render, "Failed saving screenshot to {}", path.string());
                continue;
            }
            LOG_INFO(Render, "Saved screenshot: {}", path.string());
            Libraries::Kernel::OrbisNotificationRequest req{};
            req.type = 1;
            req.msg_id = 0x062;
            Libraries::Kernel::sceKernelSendNotificationRequest(0, &req, sizeof(req), 0);
        }
    }).detach();
}

// What the game says its display buffer holds.
bool DescribePixels(Libraries::VideoOut::PixelFormat format, BcpsScreenPic& pic) {
    using enum Libraries::VideoOut::PixelFormat;
    switch (format) {
    case A8R8G8B8Srgb:
        pic.format = BCPS_SCREEN_BGRA8, pic.colour = BCPS_SCREEN_SRGB;
        return true;
    case A8B8G8R8Srgb:
        pic.format = BCPS_SCREEN_RGBA8, pic.colour = BCPS_SCREEN_SRGB;
        return true;
    case A2R10G10B10Srgb:
        pic.format = BCPS_SCREEN_BGR10A2, pic.colour = BCPS_SCREEN_SRGB;
        return true;
    case A2R10G10B10:
        pic.format = BCPS_SCREEN_BGR10A2, pic.colour = BCPS_SCREEN_SCENE;
        return true;
    case A2R10G10B10Bt2020Pq:
        pic.format = BCPS_SCREEN_BGR10A2, pic.colour = BCPS_SCREEN_PQ;
        return true;
    case A16R16G16B16Float:
        pic.format = BCPS_SCREEN_RGBA16F, pic.colour = BCPS_SCREEN_SCENE;
        return true;
    default:
        return false;
    }
}

} // namespace

Presenter::Presenter(Frontend::WindowSDL& window_, AmdGpu::Liverpool* liverpool)
    : window{window_}, rasterizer{std::make_unique<Rasterizer>(liverpool)}, frames(NumFrames) {
    for (Frame& frame : frames) {
        free_frames.push(&frame);
    }
    upscaler.enable = true; // not the emulator's setting, which is off when nobody has touched it
    upscaler.use_rcas = EmulatorSettings.IsRcasEnabled();
    upscaler.rcas_attenuation = static_cast<float>(EmulatorSettings.GetRcasAttenuation() / 1000.f);
    if (const char* e = std::getenv("BCPS_UPSCALE"); e && *e) {
        Choose(e);
    }
    if (const char* e = std::getenv("BCPS_FRAMES"); e && *e == '1') {
        ChooseFrames(true);
    }
    if (const char* e = std::getenv("BCPS_UPSCALE_SHARP"); e && *e) {
        upscaler.rcas_attenuation = std::strtof(e, nullptr);
    }

    const auto info = window.GetWindowInfo();
    ASSERT_MSG(info.type == Frontend::WindowSystemType::X11, "The window must belong to an X server");
    char err[256] = "";
    const int rc = bcps_screen_open(nullptr, u32(reinterpret_cast<uintptr_t>(info.render_surface)), err, sizeof(err));
    ASSERT_MSG(rc == 0, "{}", err);

    ImGui::Core::Initialize(window);
    ImGui::Layer::AddLayer(Common::Singleton<Core::Devtools::Layer>::Instance());
    ImGui::Friends::Register();
    ImGui::ShadNetNotify::Register();
    ImGui::InvitationPrompt::Register();
}

Presenter::~Presenter() {
    ImGui::InvitationPrompt::Unregister();
    ImGui::ShadNetNotify::Unregister();
    ImGui::Friends::Unregister();
    ImGui::Layer::RemoveLayer(Common::Singleton<Core::Devtools::Layer>::Instance());
    ImGui::Core::Shutdown();
    bcps_screen_close();
}

// "0" none, "1" FSR 1, "helix" HelixSR (BCPS_HELIX_DLL; BCPS_HELIX_ROWS: the height of its own picture).
void Presenter::Choose(const char* what) {
    choice = what;
    upscaler.enable = *what != '0';
    const char* const dll = std::getenv("BCPS_HELIX_DLL");
    upscaler.helix = !choice.compare(0, 5, "helix") && dll && *dll;
    if (upscaler.helix) {
        const char* const rows = std::getenv("BCPS_HELIX_ROWS");
        bcps_screen_helix_rows(u32(std::atoi(choice.c_str() + 5))); // "helix1440": only so many now
        const auto [server, lib] = rasterizer->BcpsNativeCompiler();
        bcps_screen_helix(dll, server.c_str(), lib.c_str(), rows ? u32(std::atoi(rows)) : 0);
    } else {
        bcps_screen_helix(nullptr, nullptr, nullptr, 0);
    }
}
// Pictures made between the game's (BCPS_FRAMES_DLL), where it leaves out a beat of the screen.
void Presenter::ChooseFrames(bool on) {
    const char* const dll = std::getenv("BCPS_FRAMES_DLL");
    made_frames = on && dll && *dll;
    if (made_frames) {
        const auto [server, lib] = rasterizer->BcpsNativeCompiler();
        bcps_screen_frames(dll, server.c_str(), lib.c_str());
    } else {
        bcps_screen_frames(nullptr, nullptr, nullptr);
    }
}
// BCPS_UPSCALE_CTL=FILE: the same words, looked at twice a second, so that it can be changed while the game runs. A second word,
// "frames" or "none", for the pictures between the game's.
void Presenter::LookAtChoice() {
    static const char* const file = std::getenv("BCPS_UPSCALE_CTL");
    if (file && *file && choice_at++ % 30 == 0) {
        char t[32] = "", b[32] = "";
        if (FILE* const f = std::fopen(file, "re")) {
            const int n = std::fscanf(f, "%31s %31s", t, b);
            if (n >= 1 && choice != t) {
                Choose(t);
            }
            if (n == 2 && made_frames != (*b == 'f')) {
                ChooseFrames(*b == 'f');
            }
            std::fclose(f);
        }
    }
    const u32 want = upscaler.helix || made_frames ? u32(window.GetWidth()) : 0;
    if (want != scenes_for || upscaler.helix != scenes_moved) {
        scenes_for = want, scenes_moved = upscaler.helix;
        static const bool still = [] { const char* e = std::getenv("BCPS_HELIX_JITTER"); return e && *e == '0'; }();
        rasterizer->BcpsNativeScenes(want, upscaler.helix && !still);
    }
}

Frame* Presenter::FreeFrame() {
    std::unique_lock lock{free_mutex};
    free_cv.wait(lock, [this] { return !free_frames.empty(); });
    Frame* const frame = free_frames.front();
    free_frames.pop();
    *frame = {};
    return frame;
}

Frame* Presenter::PrepareFrame(const Libraries::VideoOut::BufferAttributeGroup& attribute, VAddr cpu_address) {
    BcpsShadowFrame();
    const auto& a = attribute.attrib;
    BcpsScreenPic pic{};
    u32 token = 0;
    pic.w = a.width, pic.h = a.height;
    const bool found = DescribePixels(a.pixel_format, pic) &&
                       rasterizer->BcpsNativePicture(cpu_address, a.pitch_in_pixel,
                                                     a.tiling_mode != Libraries::VideoOut::TilingMode::Linear,
                                                     a.pixel_format == Libraries::VideoOut::PixelFormat::A16R16G16B16Float ? 8 : 4, pic, token);
    Frame* const frame = FreeFrame();
    if (found) {
        frame->kind = Frame::Kind::Game;
        frame->pic = pic, frame->token = frame->pic.token = token;
    } else {
        static u32 told = 0;
        if (told++ < 16) {
            LOG_WARNING(Render, "No picture for the display buffer {:#x}, {}x{}, format {:#x}", cpu_address, a.width, a.height,
                        static_cast<u32>(a.pixel_format));
        }
    }
    DebugState.game_resolution = {a.width, a.height};
    DebugState.output_resolution = {window.GetWidth(), window.GetHeight()};
    return frame;
}

Frame* Presenter::PrepareBlankFrame() {
    Frame* const frame = FreeFrame();
    frame->kind = Frame::Kind::Black;
    return frame;
}

const BcpsScreenPic* Presenter::Splash() {
    if (!Libraries::SystemService::IsSplashVisible()) {
        return nullptr;
    }
    if (!splash_read) {
        splash_read = true;
        const auto& png = Common::ElfInfo::Instance().GetSplashData();
        int w = 0, h = 0;
        if (stbi_uc* const px = png.empty() ? nullptr : stbi_load_from_memory(png.data(), int(png.size()), &w, &h, nullptr, 4)) {
            splash_pixels.assign(px, px + size_t(w) * h * 4);
            stbi_image_free(px);
            splash.uid = 1, splash.bytes = splash_pixels.data();
            splash.w = splash.image_w = u32(w), splash.h = splash.image_h = u32(h);
        }
    }
    return splash.bytes ? &splash : nullptr;
}

void Presenter::Show(const BcpsScreenPic* pic, bool again) {
    const u32 w = u32(window.GetWidth()), h = u32(window.GetHeight());
    BcpsScreenOver over{};
    // Every frame, also when nothing is open: the keys that open a window are looked at in here.
    ImGui::Core::NewFrame(again);
    if (const auto p = ImGui::Core::Render(); p.w && p.h) {
        over = {p.px, p.pitch, p.x, p.y, p.w, p.h, p.uid};
    }
    const u32 count = VideoCore::ConsumeWithOverlaysScreenshotRequests();
    std::vector<u8> grab(count ? size_t(w) * h * 4 : 0);
    u8* const to = count ? grab.data() : nullptr;
    bcps_screen_upscale(upscaler.enable, upscaler.use_rcas ? upscaler.rcas_attenuation : -1.f);
    const BcpsScreenOver* const windows = over.px ? &over : nullptr;
    const int rc = again ? bcps_screen_again(w, h, windows, to) : bcps_screen_show(pic, w, h, windows, to);
    BcpsScreenStat st;
    bcps_screen_stat(&st);
    BcpsRate::Makes(made_frames, st.makes);
    if (rc > 0 && count) {
        SaveScreenshots(ScreenshotPaths("hud", count), std::move(grab), w, h);
    }
}

void Presenter::Drawn(const Frame* frame) {
    if (frame->kind == Frame::Kind::Game) {
        BcpsDisplayWait(frame->token);
    }
}

// The game gets the buffer of the picture that is on its way to the screen back early: what it draws into it waits, not the game.
bool Presenter::Hold(const Frame* frame) {
    static const bool off = [] { const char* e = std::getenv("BCPS_VO_HOLD"); return e && *e == '0'; }();
    return !off && frame && frame->kind == Frame::Kind::Game && frame->pic.uid && BcpsHold(frame->pic.uid);
}
void Presenter::Let() {
    BcpsHold(0);
}

void Presenter::Present(Frame* frame, bool is_game_frame) {
    if (const BcpsScreenPic* const first = Splash()) {
        Show(first, false);
    } else if (frame->kind == Frame::Kind::Game) {
        frame->pic.gamma = colours.gamma;
        LookAtChoice();
        frame->pic.scene = (upscaler.helix || made_frames) && rasterizer->BcpsNativeScene(frame->token, scene) ? &scene : nullptr;
        if (const u32 count = VideoCore::ConsumeGameOnlyScreenshotRequests()) {
            std::vector<u8> rgba(size_t(frame->pic.w) * frame->pic.h * 4);
            if (bcps_screen_read(&frame->pic, rgba.data()) == 0) {
                SaveScreenshots(ScreenshotPaths("game", count), std::move(rgba), frame->pic.w, frame->pic.h);
            }
        }
        Show(&frame->pic, false);
    } else if (frame->kind == Frame::Kind::Black) {
        Show(nullptr, false);
    }
    {
        std::scoped_lock lock{free_mutex};
        free_frames.push(frame);
        free_cv.notify_one();
    }
    if (is_game_frame) {
        DebugState.IncFlipFrameNum();
    }
}

void Presenter::PresentAgain() {
    if (const BcpsScreenPic* const first = Splash()) {
        Show(first, false);
    } else {
        Show(nullptr, true);
    }
}

} // namespace Native
