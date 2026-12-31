// SPDX-License-Identifier: GPL-2.0-or-later
// BCPS: what the command thread notes when a packet writes registers.
#pragma once
#include <cstdint>

namespace Vulkan {

// Blocks of 16 registers written since the layer last took them (BcpsDraw::regs_dirty). Word 0: bits 0 to 23 the shader
// registers 0x2C00.., 24 to 27 the user registers 0xC240..; word 1: the context registers 0xA000... Looking for the few that
// changed among all of them took a tenth of the command thread. Only that thread writes registers.
inline std::uint64_t g_bcps_regs_dirty[2] = {~0ull, ~0ull};

inline void BcpsRegsAll() {
    g_bcps_regs_dirty[0] = g_bcps_regs_dirty[1] = ~0ull;
}

inline void BcpsRegsWritten(std::uint32_t first, std::uint32_t n) {
    if (!n) {
        return;
    }
    const std::uint32_t last = first + n - 1;
    const auto bits = [](std::uint32_t a, std::uint32_t z) { return (~0ull << a) & (~0ull >> (63 - z)); };
    if (first >= 0xA000 && last < 0xA400) {
        g_bcps_regs_dirty[1] |= bits((first - 0xA000) >> 4, (last - 0xA000) >> 4);
    } else if (first >= 0x2C00 && last < 0x2D80) {
        g_bcps_regs_dirty[0] |= bits((first - 0x2C00) >> 4, (last - 0x2C00) >> 4);
    } else if (first >= 0xC240 && last < 0xC280) {
        g_bcps_regs_dirty[0] |= bits(24 + ((first - 0xC240) >> 4), 24 + ((last - 0xC240) >> 4));
    } else {
        BcpsRegsAll();
    }
}

struct BcpsShaderInfo {
    std::uint32_t lo;
    std::uint32_t info; // offset of the length and hash in the program
};
inline BcpsShaderInfo g_bcps_shader_info[1024];
inline BcpsShaderInfo& BcpsShaderInfoOf(std::uint32_t lo) {
    return g_bcps_shader_info[(lo * 2654435761u) >> 22];
}
inline void BcpsShaderInfoAt(const std::uint32_t* code, std::uint32_t offset) {
    const auto lo = std::uint32_t(reinterpret_cast<std::uint64_t>(code) >> 8);
    BcpsShaderInfoOf(lo) = {lo, offset};
}

// The next draw reads the program's first words, the words behind it that hold its length and hash, and the tables its user
// data points to: all written by other cores. Asked for as soon as the address is known. A wrong address only costs the asking.
inline void BcpsShaderAhead(std::uint32_t reg, const std::uint32_t* v, std::uint32_t n) {
    for (std::uint32_t i = 0; i < n; i++) {
        const std::uint32_t k = (reg + i) & 0x3F;
        if (k == 8) {
            const std::uint64_t at = std::uint64_t(v[i]) << 8;
            if (!at) {
                continue;
            }
            __builtin_prefetch(reinterpret_cast<const void*>(at));
            if (const BcpsShaderInfo& p = BcpsShaderInfoOf(v[i]); p.lo == v[i]) {
                __builtin_prefetch(reinterpret_cast<const void*>(at + p.info));
            }
        } else if (k >= 0xC && k < 0x1B && !(k & 1) && i + 1 < n && v[i + 1] - 1u < 0xFFFF) {
            __builtin_prefetch(reinterpret_cast<const void*>(std::uint64_t(v[i + 1]) << 32 | v[i]));
        }
    }
}

} // namespace Vulkan
