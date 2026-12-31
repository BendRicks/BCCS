// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Dear ImGui drawn by the processor: the emulator's own windows (messages, keyboard, trophies, notices) are few and small, and
// need no graphics interface. A picture that has not changed is not drawn again.
#pragma once

#include "common/types.h"

struct ImDrawData;

namespace ImGui {
struct Texture { // ImTextureID points at one
    const u8* px{};
    int w{}, h{};
    bool alpha_only{}; // one byte a texel instead of RGBA8
};
} // namespace ImGui

namespace ImGui::Soft {

struct Picture { // RGBA8, colours times alpha; only the part X, Y, W, H is not empty
    const u32* px{};
    u32 pitch{}, x{}, y{}, w{}, h{};
    u64 uid{}; // another one for another picture
};

void Init();
void Shutdown();
Picture Draw(ImDrawData& data);

} // namespace ImGui::Soft
