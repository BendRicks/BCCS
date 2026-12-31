// SPDX-License-Identifier: GPL-2.0-or-later
//
// Indirect draw argument resolution shared by the shadPS4 hook and its offline tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct BcpsIndirectArgs {
    bool     indexed = false;
    uint64_t arg_address = 0;
    uint32_t offset = 0, stride = 0, max_count = 0;
    uint64_t count_address = 0;
    uint16_t vertex_sgpr_offset = 0, instance_sgpr_offset = 0;
};

struct BcpsIndirectEnv {
    void* user = nullptr;
    bool (*valid)(void*, uint64_t, uint64_t) = nullptr;
    void (*read)(void*, uint64_t, uint64_t) = nullptr;
    void (*copy)(void*, uint64_t, void*, uint64_t) = nullptr;
};

struct BcpsIndirectPlan {
    enum Kind { Refuse, Empty, Draw } kind = Refuse;
    const char* why = "";
    uint32_t count = 0;
    uint64_t args_addr = 0, bytes = 0;
    bool indirect_sgprs = false;
    std::vector<uint32_t> words;
};

inline BcpsIndirectPlan BcpsPlanIndirect(const BcpsIndirectArgs& a, const BcpsIndirectEnv& env) {
    BcpsIndirectPlan p;
    const uint32_t need = a.indexed ? 20u : 16u;
    if (!a.stride || a.stride < need || a.stride > 256 || (a.stride & 3u) || !a.max_count ||
        a.max_count > (1u << 20)) {
        p.why = "indirect draw with unsupported stride/count";
        return p;
    }
    if (a.offset & 3u) {
        p.why = "indirect draw with unsupported offset";
        return p;
    }
    if (a.vertex_sgpr_offset || a.instance_sgpr_offset) {
        p.why = "indirect draw with nonzero SGPR base offset/location not handled";
        return p;
    }
    p.args_addr = a.arg_address + a.offset;
    const uint64_t args_bytes = uint64_t(a.stride) * a.max_count;
    if (!env.valid(env.user, p.args_addr, args_bytes)) {
        p.why = "indirect draw args are not mapped guest memory";
        return p;
    }
    // Indirect arguments can be written by compute or transfer work earlier in the frame; sync them back
    // from the buffer cache before reading, just as Sync() does for shader resources.
    env.read(env.user, p.args_addr, args_bytes);
    uint32_t count = a.max_count;
    if (a.count_address) {
        if (!env.valid(env.user, a.count_address, 4)) {
            p.why = "indirect draw count buffer is not mapped guest memory";
            return p;
        }
        env.read(env.user, a.count_address, 4);
        uint32_t c = 0;
        env.copy(env.user, a.count_address, &c, 4);
        count = c < a.max_count ? c : a.max_count;
    }
    if (!count) {
        p.kind = BcpsIndirectPlan::Empty;
        p.why = "empty indirect draw";
        return p;
    }
    p.bytes = uint64_t(a.stride) * count;
    if (!env.valid(env.user, p.args_addr, p.bytes)) {
        p.why = "indirect draw args are not mapped guest memory";
        return p;
    }
    p.words.resize((p.bytes + 3) / 4);
    env.copy(env.user, p.args_addr, p.words.data(), p.bytes);
    p.kind = BcpsIndirectPlan::Draw;
    p.count = count;
    return p;
}
