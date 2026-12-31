// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <imgui.h>
#include <xxhash.h>

#include "imgui/renderer/imgui_impl_soft.h"

namespace ImGui::Soft {
namespace {

std::vector<u32> canvas;
int width, height;
Picture last;
u64 last_hash;
u64 texture_changes; // what a texture holds is not part of the draw data

struct Box {
    int x0, y0, x1, y1; // the far edges not included
    bool Empty() const {
        return x0 >= x1 || y0 >= y1;
    }
    void Add(const Box& o) {
        if (o.Empty()) {
            return;
        }
        *this = Empty() ? o : Box{std::min(x0, o.x0), std::min(y0, o.y0), std::max(x1, o.x1), std::max(y1, o.y1)};
    }
};
Box drawn;

// Two channels at a time, each in 16 bits.
constexpr u32 kTwo = 0xff00ff;
constexpr u32 Scale(u32 two, u32 by) { // by/255
    const u32 t = two * by + 0x800080;
    return ((t + ((t >> 8) & kTwo)) >> 8) & kTwo;
}
constexpr u32 ScaleAll(u32 c, u32 by) {
    return Scale(c & kTwo, by) | Scale((c >> 8) & kTwo, by) << 8;
}
constexpr u32 Times(u32 a, u32 b) { // channel by channel
    u32 out = 0;
    for (int i = 0; i < 32; i += 8) {
        const u32 t = (a >> i & 0xff) * (b >> i & 0xff) + 0x80;
        out |= ((t + (t >> 8)) >> 8) << i;
    }
    return out;
}
constexpr u32 Premultiplied(u32 c) {
    const u32 a = c >> 24;
    return Scale(c & kTwo, a) | Scale(((c >> 8) & 0xff) | 0xff0000, a) << 8;
}
inline void Blend(u32& d, u32 straight) {
    const u32 a = straight >> 24;
    if (a == 255) {
        d = straight;
    } else if (a) {
        d = Premultiplied(straight) + ScaleAll(d, 255 - a);
    }
}
void Fill(u32* d, int n, u32 straight) {
    const u32 a = straight >> 24;
    if (a == 255) {
        std::fill_n(d, n, straight);
    } else if (a) {
        const u32 s = Premultiplied(straight), rest = 255 - a;
        for (int i = 0; i < n; ++i) {
            d[i] = s + ScaleAll(d[i], rest);
        }
    }
}

u32 Texel(const Texture& t, int x, int y) {
    x = std::clamp(x, 0, t.w - 1), y = std::clamp(y, 0, t.h - 1);
    const size_t at = size_t(y) * t.w + x;
    if (t.alpha_only) {
        return u32(t.px[at]) << 24 | 0xffffff;
    }
    const u8* p = t.px + at * 4;
    return p[0] | p[1] << 8 | p[2] << 16 | u32(p[3]) << 24;
}
u32 Mix(u32 a, u32 b, u32 f) { // f/256 of b
    return ((((a & kTwo) * (256 - f) + (b & kTwo) * f) >> 8) & kTwo) |
           ((((a >> 8) & kTwo) * (256 - f) + ((b >> 8) & kTwo) * f) & ~kTwo);
}
u32 Sample(const Texture& t, float u, float v) { // bilinear, to the edge
    const float x = std::clamp(u, -1.f, 2.f) * float(t.w) - 0.5f, y = std::clamp(v, -1.f, 2.f) * float(t.h) - 0.5f;
    const float fx = std::floor(x), fy = std::floor(y);
    const int ix = int(fx), iy = int(fy);
    const u32 wx = u32((x - fx) * 256.f), wy = u32((y - fy) * 256.f);
    if (!wx && !wy) {
        return Texel(t, ix, iy);
    }
    return Mix(Mix(Texel(t, ix, iy), Texel(t, ix + 1, iy), wx), Mix(Texel(t, ix, iy + 1), Texel(t, ix + 1, iy + 1), wx), wy);
}

struct Point {
    s64 x, y; // 1/256 of a pixel
    float u, v;
    std::array<float, 4> c;
    u32 col;
};
s64 FloorDiv(s64 a, s64 b) { // b above 0
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

// What a GPU covers: the pixels whose middle lies inside, those on an edge by the top-left rule.
void Triangle(Point a, Point b, Point c, const Texture& t, const Box& clip) {
    s64 area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (area == 0) {
        return;
    }
    if (area < 0) {
        std::swap(b, c);
        area = -area;
    }
    const auto [xmin, xmax] = std::minmax({a.x, b.x, c.x});
    const auto [ymin, ymax] = std::minmax({a.y, b.y, c.y});
    const Box box{int(std::max<s64>(clip.x0, FloorDiv(xmin, 256))), int(std::max<s64>(clip.y0, FloorDiv(ymin, 256))),
                  int(std::min<s64>(clip.x1, FloorDiv(xmax, 256) + 1)), int(std::min<s64>(clip.y1, FloorDiv(ymax, 256) + 1))};
    if (box.Empty()) {
        return;
    }
    drawn.Add(box);
    const Point* const p[3] = {&a, &b, &c};
    s64 row[3], dx[3], dy[3];
    const s64 px = s64(box.x0) * 256 + 128, py = s64(box.y0) * 256 + 128;
    for (int i = 0; i < 3; ++i) {
        const Point &f = *p[i], &g = *p[(i + 1) % 3];
        const s64 ex = g.x - f.x, ey = g.y - f.y;
        const bool top_left = ey < 0 || (ey == 0 && ex > 0);
        row[i] = ex * (py - f.y) - ey * (px - f.x) - (top_left ? 0 : 1);
        dx[i] = -ey * 256, dy[i] = ex * 256;
    }
    const bool one_colour = a.col == b.col && b.col == c.col;
    const bool one_texel = a.u == b.u && b.u == c.u && a.v == b.v && b.v == c.v;
    const u32 flat = one_colour ? a.col : 0;
    const u32 texel = one_texel ? Sample(t, a.u, a.v) : 0;
    if (one_colour && !(flat >> 24)) {
        return;
    }
    const float inv = 1.f / float(area);
    struct Plane {
        float at, x, y;
    };
    const auto plane = [&](float va, float vb, float vc) { // over the pixels, from the middle of the box's first
        const float bx = float(b.x - a.x), by = float(b.y - a.y), cx = float(c.x - a.x), cy = float(c.y - a.y);
        const float db = vb - va, dc = vc - va;
        const float gx = (db * cy - dc * by) * inv, gy = (dc * bx - db * cx) * inv;
        return Plane{va + gx * float(px - a.x) + gy * float(py - a.y), gx * 256.f, gy * 256.f};
    };
    const Plane pu = plane(a.u, b.u, c.u), pv = plane(a.v, b.v, c.v);
    std::array<Plane, 4> pc{};
    for (int i = 0; !one_colour && i < 4; ++i) {
        pc[i] = plane(a.c[i], b.c[i], c.c[i]);
    }
    for (int y = box.y0; y < box.y1; ++y) {
        s64 from = 0, to = box.x1 - box.x0; // the row's part inside all three edges
        for (int i = 0; i < 3; ++i) {
            const s64 w = row[i];
            if (dx[i] == 0) {
                to = w < 0 ? 0 : to;
            } else if (dx[i] > 0) {
                from = w < 0 ? std::max(from, (-w + dx[i] - 1) / dx[i]) : from;
            } else {
                to = w < 0 ? 0 : std::min(to, w / -dx[i] + 1);
            }
            row[i] += dy[i];
        }
        if (from >= to) {
            continue;
        }
        u32* const d = canvas.data() + size_t(y) * width + box.x0;
        if (one_colour && one_texel) {
            Fill(d + from, int(to - from), Times(texel, flat));
            continue;
        }
        const float fy = float(y - box.y0);
        for (s64 i = from; i < to; ++i) {
            const float fx = float(i);
            u32 col = flat;
            if (!one_colour) {
                col = 0;
                for (int k = 0; k < 4; ++k) {
                    col |= u32(std::clamp(pc[k].at + pc[k].x * fx + pc[k].y * fy, 0.f, 255.f) + 0.5f) << k * 8;
                }
            }
            const u32 s = one_texel ? texel : Sample(t, pu.at + pu.x * fx + pu.y * fy, pv.at + pv.x * fx + pv.y * fy);
            Blend(d[i], s == 0xffffffff ? col : Times(s, col));
        }
    }
}

void UpdateTexture(ImTextureData* tex) {
    ++texture_changes;
    if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
        auto* t = static_cast<Texture*>(tex->BackendUserData);
        if (!t) {
            t = new Texture;
            tex->BackendUserData = t;
        }
        // ImGui keeps the pixels as long as the texture lives.
        *t = {static_cast<const u8*>(tex->GetPixels()), tex->Width, tex->Height, tex->Format == ImTextureFormat_Alpha8};
        tex->SetTexID(t);
        tex->SetStatus(ImTextureStatus_OK);
    } else if (tex->Status == ImTextureStatus_WantDestroy && tex->UnusedFrames > 0) {
        delete static_cast<Texture*>(tex->BackendUserData);
        tex->BackendUserData = nullptr;
        tex->SetTexID(ImTextureID_Invalid);
        tex->SetStatus(ImTextureStatus_Destroyed);
    }
}

} // namespace

void Init() {
    ImGuiIO& io = GetIO();
    io.BackendRendererName = "imgui_impl_soft_bcps";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures;
}

void Shutdown() {
    for (ImTextureData* tex : GetPlatformIO().Textures) {
        if (tex->RefCount == 1 && tex->BackendUserData) {
            tex->SetStatus(ImTextureStatus_WantDestroy);
            tex->UnusedFrames = 1;
            UpdateTexture(tex);
        }
    }
    ImGuiIO& io = GetIO();
    io.BackendRendererName = nullptr;
    io.BackendFlags &= ~(ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures);
    canvas = {};
    last = {}, last_hash = 0, drawn = {}, width = height = 0;
}

Picture Draw(ImDrawData& data) {
    if (data.Textures) {
        for (ImTextureData* tex : *data.Textures) {
            if (tex->Status != ImTextureStatus_OK) {
                UpdateTexture(tex);
            }
        }
    }
    const float sx = data.FramebufferScale.x, sy = data.FramebufferScale.y;
    const int w = int(data.DisplaySize.x * sx), h = int(data.DisplaySize.y * sy);
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192) {
        return {};
    }
    u64 hash = XXH3_64bits(&data.DisplayPos, sizeof(data.DisplayPos)) + texture_changes + u64(w) * 8192 + h;
    for (const ImDrawList* list : data.CmdLists) {
        hash = XXH3_64bits_withSeed(list->VtxBuffer.Data, list->VtxBuffer.size_in_bytes(), hash);
        hash = XXH3_64bits_withSeed(list->IdxBuffer.Data, list->IdxBuffer.size_in_bytes(), hash);
        for (const ImDrawCmd& cmd : list->CmdBuffer) {
            const Texture* const tex = cmd.GetTexID();
            const std::array<u64, 4> what{u64(tex), cmd.VtxOffset, cmd.IdxOffset, cmd.ElemCount};
            hash = XXH3_64bits_withSeed(&cmd.ClipRect, sizeof(cmd.ClipRect), hash);
            hash = XXH3_64bits_withSeed(what.data(), sizeof(what), hash);
        }
    }
    if (last.uid && hash == last_hash && w == width && h == height) {
        return last;
    }
    if (w != width || h != height) {
        width = w, height = h;
        canvas.assign(size_t(w) * h, 0);
    } else {
        for (int y = drawn.y0; y < drawn.y1; ++y) {
            std::fill_n(canvas.data() + size_t(y) * w + drawn.x0, drawn.x1 - drawn.x0, 0);
        }
    }
    drawn = {};
    const auto point = [&](const ImDrawVert& v) {
        return Point{std::llround((v.pos.x - data.DisplayPos.x) * sx * 256.f), std::llround((v.pos.y - data.DisplayPos.y) * sy * 256.f),
                     v.uv.x,
                     v.uv.y,
                     {float(v.col & 0xff), float(v.col >> 8 & 0xff), float(v.col >> 16 & 0xff), float(v.col >> 24)},
                     v.col};
    };
    for (const ImDrawList* list : data.CmdLists) {
        for (const ImDrawCmd& cmd : list->CmdBuffer) {
            const Texture* const tex = cmd.UserCallback ? nullptr : cmd.GetTexID();
            const Box clip{std::max(0, int((cmd.ClipRect.x - data.DisplayPos.x) * sx)), std::max(0, int((cmd.ClipRect.y - data.DisplayPos.y) * sy)),
                           std::min(w, int((cmd.ClipRect.z - data.DisplayPos.x) * sx)), std::min(h, int((cmd.ClipRect.w - data.DisplayPos.y) * sy))};
            if (!tex || !tex->px || clip.Empty()) {
                continue;
            }
            const ImDrawIdx* const idx = list->IdxBuffer.Data + cmd.IdxOffset;
            const ImDrawVert* const vtx = list->VtxBuffer.Data + cmd.VtxOffset;
            for (u32 i = 0; i + 2 < cmd.ElemCount; i += 3) {
                Triangle(point(vtx[idx[i]]), point(vtx[idx[i + 1]]), point(vtx[idx[i + 2]]), *tex, clip);
            }
        }
    }
    last_hash = hash;
    const Box& d = drawn;
    last = {canvas.data(), u32(w), u32(d.x0), u32(d.y0), u32(d.x1 - d.x0), u32(d.y1 - d.y0), last.uid + 1};
    return last;
}

} // namespace ImGui::Soft
