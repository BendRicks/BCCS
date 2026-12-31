// SPDX-FileCopyrightText: 2026 BCPS
// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Which CMASK and HTILE surfaces say "cleared": the PS4 clears a target by filling these, and the next draw into the target
// has to begin with a clear. The command thread only.
#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <utility>

#include "common/types.h"
#include "video_core/amdgpu/regs.h"

namespace Native {

class MetaTable {
    enum class Type : u8 { CMask, HTile };
    struct Info {
        Type type;
        u64 owner{};
        u32 slice_bytes{};           // of one slice of the metadata, 0: not known
        u64 clear_mask = ~u64(0);    // a surface seen for the first time counts as cleared
        u64 stencil_mask = 0;        // slices whose HTILE says "stencil cleared"
    };

public:
    bool IsMeta(VAddr address) const {
        return metas.contains(address);
    }

    bool IsMetaCleared(VAddr address, u32 slice) const {
        const auto it = metas.find(address);
        return it != metas.end() && it->second.clear_mask >> (slice & 63) & 1;
    }

    bool IsStencilCleared(VAddr address, u32 slice) const {
        const auto it = metas.find(address);
        return it != metas.end() && it->second.stencil_mask >> (slice & 63) & 1;
    }

    void TouchStencil(VAddr address, u32 slice) {
        if (const auto it = metas.find(address); it != metas.end()) {
            it->second.stencil_mask &= ~(u64(1) << (slice & 63));
        }
    }

    /// The memory [ADDRESS, ADDRESS + BYTES) was filled with VALUE. What a surface in it says then depends on the value: a tile of a CMASK
    /// (4 bits) is cleared by 0 alone, one of an HTILE (32 bits) by 0 in bits 0-3 (depth) and 8-9 (stencil). Anything else says
    /// "what is in memory counts". Returns how many surfaces were concerned.
    u32 FillMeta(VAddr address, u64 bytes, u32 value) {
        u32 found = 0;
        for (auto& [base, info] : metas) {
            const u64 all = u64(info.slice_bytes) * 64;
            if (address + bytes <= base || address >= base + (all ? all : 1)) {
                continue;
            }
            u64 slices = ~u64(0);
            if (info.slice_bytes) { // only the slices the fill reaches
                const u64 first = address > base ? (address - base) / info.slice_bytes : 0;
                const u64 end = std::min<u64>((address + bytes - base + info.slice_bytes - 1) / info.slice_bytes, 64);
                slices = first >= end ? 0 : (~u64(0) >> (64 - (end - first))) << first;
            }
            const bool cleared = info.type == Type::CMask ? value == 0 : (value & 0xf) == 0;
            const bool stencil = info.type == Type::HTile && (value >> 8 & 3) == 0;
            info.clear_mask = cleared ? info.clear_mask | slices : info.clear_mask & ~slices;
            info.stencil_mask = stencil ? info.stencil_mask | slices : info.stencil_mask & ~slices;
            ++found;
        }
        return found;
    }

    /// Clears all slices of the specified metadata surface.
    bool ClearMeta(VAddr address) {
        const auto it = metas.find(address);
        if (it == metas.end()) {
            return false;
        }
        it->second.clear_mask = ~u64(0);
        return true;
    }

    /// Updates the state of a slice of the specified metadata surface.
    bool TouchMeta(VAddr address, u32 slice, bool is_clear) {
        const auto it = metas.find(address);
        if (it == metas.end()) {
            return false;
        }
        if (is_clear) {
            it->second.clear_mask |= u64(1) << (slice & 63);
        } else {
            it->second.clear_mask &= ~(u64(1) << (slice & 63));
        }
        return true;
    }

    /// PICTURE is where the target lies, UID what it is (its size registers), META its metadata or 0. A surface seen for the
    /// first time, or for another picture, counts as cleared.
    void Note(VAddr picture, u64 uid, bool depth, VAddr meta, u32 slice_bytes = 0) {
        const u64 key = picture * 2 + (depth ? 1 : 0);
        auto& last_seen = seen[(key * 0x9E3779B97F4A7C15ull) >> 59]; // nearly every draw asks for what the one before did
        if (last_seen.key == key && last_seen.meta == meta && last_seen.uid == uid) {
            return;
        }
        last_seen = {key, meta, uid};
        auto& last = noted[key];
        if (last.first == meta && last.second == uid) {
            return;
        }
        // The same picture drawn into without its metadata (fast clear off for this draw): what is known of it stays.
        // Forgotten, it counted as cleared at the next draw with fast clear, which wiped the picture in mid-frame
        // (The Order 1886: only what is drawn last, hair and eyes, had any light).
        if (!meta && last.second == uid) {
            return;
        }
        if (last.first) {
            if (const auto it = metas.find(last.first); it != metas.end() && it->second.owner == last.second) {
                metas.erase(it);
            }
        }
        if (Log()) {
            std::fprintf(stderr, "META note %#llx %#llx -> %#llx uid %llx -> %llx\n", (unsigned long long)picture,
                         (unsigned long long)last.first, (unsigned long long)meta, (unsigned long long)last.second,
                         (unsigned long long)uid);
        }
        last = {meta, uid};
        if (meta) {
            const Info info{depth ? Type::HTile : Type::CMask, uid, slice_bytes};
            const auto [it, is_new] = metas.try_emplace(meta, info);
            if (!is_new && (it->second.type != info.type || it->second.owner != info.owner)) {
                it->second = info;
            }
        }
    }

    void NoteColour(const AmdGpu::ColorBuffer& col) {
        if (!col.info.format) {
            return; // no target: only the address of the last one is still there
        }
        const u64 uid = (u64(col.pitch.tile_max) << 32 | col.slice.tile_max) * 0x9E3779B97F4A7C15ull ^ col.info.format;
        Note(u64(col.base_address) << 8, uid, false, col.info.fast_clear ? col.CmaskAddress() : 0,
             (col.cmask_slice.tile_max + 1) * 128); // 128x128 points a block, 4 bits for 8x8
    }

    void NoteDepth(const AmdGpu::Regs& regs) {
        const auto& db = regs.depth_buffer;
        const u64 uid = (u64(db.depth_size.pitch_tile_max) << 33 ^ u64(db.depth_size.height_tile_max) << 22 ^ db.depth_slice.tile_max) *
                            0x9E3779B97F4A7C15ull ^
                        u64(db.z_info.format);
        Note(db.DepthAddress(), uid, true, db.z_info.tile_surface_enable ? regs.depth_htile_data_base.GetAddress() : 0);
    }

    /// BCPS_META_LOG=1: every change of what is known about CMASK and HTILE surfaces, and what caused it.
    static bool Log() {
        static const bool on = std::getenv("BCPS_META_LOG") != nullptr;
        return on;
    }

private:
    struct Seen {
        u64 key, meta, uid;
    };
    std::unordered_map<VAddr, Info> metas;
    std::unordered_map<u64, std::pair<VAddr, u64>> noted;
    std::array<Seen, 32> seen{};
};

} // namespace Native
