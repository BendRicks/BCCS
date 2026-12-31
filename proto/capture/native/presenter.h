// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-License-Identifier: GPL-2.0-or-later
//
// The game's finished pictures and the emulator's windows to the screen, through proto/screen: no Vulkan, no OpenGL.
#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <vector>

#include "video_core/renderer_native/bcps_screen.h"
#include "common/types.h"
#include "core/libraries/videoout/buffer.h"

namespace Frontend {
class WindowSDL;
}
namespace AmdGpu {
struct Liverpool;
}

namespace Native {

class Rasterizer;

struct Frame {
    enum class Kind : u8 { Nothing, Black, Game };
    Kind kind{}; // Nothing: no picture was found, the screen keeps the one before
    BcpsScreenPic pic{};
    u32 token{}; // the GPU still draws it until then
};

class Presenter {
public:
    struct Colours {
        float gamma = 1.0f;
    };
    struct Upscaler {
        bool enable{true};
        bool use_rcas{true};
        float rcas_attenuation{0.25f};
        bool helix{}; // HelixSR instead, for pictures whose scene and camera are known
    };

    Presenter(Frontend::WindowSDL& window, AmdGpu::Liverpool* liverpool);
    ~Presenter();

    Colours& GetPPSettingsRef() {
        return colours;
    }
    Upscaler& GetFsrSettingsRef() {
        return upscaler;
    }
    Frontend::WindowSDL& GetWindow() const {
        return window;
    }
    Rasterizer& GetRasterizer() const {
        return *rasterizer;
    }

    Frame* PrepareFrame(const Libraries::VideoOut::BufferAttributeGroup& attribute, VAddr cpu_address);
    Frame* PrepareBlankFrame();
    // Returns when the GPU has copied the picture: the game may write over its buffer.
    // Waits until the game's work for this picture is done.
    void Drawn(const Frame* frame);
    bool Hold(const Frame* frame);
    void Let();
    void Present(Frame* frame, bool is_game_frame = true);
    // The last picture once more with the windows as they are now.
    void PresentAgain();

private:
    Frame* FreeFrame();
    void Show(const BcpsScreenPic* pic, bool again);
    const BcpsScreenPic* Splash();
    void Choose(const char* what);
    void ChooseFrames(bool on);
    void LookAtChoice();

    Frontend::WindowSDL& window;
    std::unique_ptr<Rasterizer> rasterizer;
    Colours colours{};
    Upscaler upscaler{};
    BcpsScreenScene scene{};
    std::string choice;
    u32 choice_at{};
    bool made_frames{}, scenes_moved{};
    u32 scenes_for{}; // the width the layer was told, 0: it keeps nothing
    std::vector<Frame> frames;
    std::queue<Frame*> free_frames;
    std::mutex free_mutex;
    std::condition_variable free_cv;
    bool splash_read{};
    std::vector<u8> splash_pixels;
    BcpsScreenPic splash{};
};

} // namespace Native
