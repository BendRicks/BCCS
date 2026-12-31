// SPDX-License-Identifier: GPL-2.0-only
// Commands of the console's command processor that shadPS4 stops at. A title must not end because one packet, or one form of a
// packet, was never seen before: what is known is done here, the rest is written to the log and passed over by its length.
// Layouts by the public PM4 descriptions of the same chip family (GFX7: the Linux kernel's cikd.h, Mesa's sid.h).
// No emulator types in here, so that shadow/packet_test.cpp can run it anywhere. HOST gives:
//   u32 Reg(u32 at), void Reg(u32 at, u32 value)            registers, by dword
//   bool Read(u64 addr, u32* out, u32 n)                    memory, after what the GPU still has to write there; false: not mapped
//   bool Write(u64 addr, const u32* words, u32 n)           memory, in the order of the packets
//   void Fill(u64 dst, u32 bytes, u32 value, bool gds), void Copy(u64 dst, u64 src, u32 bytes, bool dst_gds, bool src_gds)
//   u64 Clock()                                             void Stamp(u64 addr) the clock when the GPU gets here
//   void Event(u64 addr, u32 data_sel, u32 int_sel, u64 data)  the end-of-pipe event; GdsStore(u64 addr, u32 offset, u32 dwords)
#pragma once

#include <algorithm>
#include <cstdint>

namespace BcpsPackets {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline constexpr u32 kConfig = 0x2000, kShader = 0x2C00, kContext = 0xA000, kUser = 0xC000;

enum class Did { Done, Unknown, Again }; // Again: a condition does not hold yet, come back later

// Length of a packet with its header. A header that is none (type 1) ends the buffer: what follows cannot be told apart.
constexpr u32 Words(u32 header, u64 left) {
    switch (header >> 30) {
    case 0:
        return header ? ((header >> 16 & 0x3fff) + 2) : 1; // zeroes are padding
    case 2:
        return 1;
    case 3:
        return ((header >> 16) + 1 & 0x3fff) + 1; // a NOP with the count 0x3fff is its header alone
    default:
        return u32(std::min<u64>(left, ~0u));
    }
}

constexpr bool Holds(u32 function, u32 value, u32 ref) {
    switch (function & 7) {
    case 1:
        return value < ref;
    case 2:
        return value <= ref;
    case 3:
        return value == ref;
    case 4:
        return value != ref;
    case 5:
        return value >= ref;
    case 6:
        return value > ref;
    default:
        return true;
    }
}

template <typename T>
constexpr T Atomic(u32 op, T old, T src, T cmp) {
    using S = std::make_signed_t<T>;
    switch (op & 0x1f) {
    case 7:
        return src;
    case 8:
        return old == cmp ? src : old;
    case 15:
        return old + src;
    case 16:
        return old - src;
    case 17:
        return S(old) < S(src) ? old : src;
    case 18:
        return std::min(old, src);
    case 19:
        return S(old) > S(src) ? old : src;
    case 20:
        return std::max(old, src);
    case 21:
        return old & src;
    case 22:
        return old | src;
    case 23:
        return old ^ src;
    case 24:
        return old >= src ? 0 : old + 1;
    case 25:
        return old == 0 || old > src ? src : old - 1;
    default:
        return old;
    }
}

constexpr u64 Address(u32 lo, u32 hi) {
    return lo | u64(hi & 0xffff) << 32;
}

inline u64 last_atomic = 0; // what COPY_DATA calls the atomic's return value

// The forms of a transfer beyond memory and GDS: from or to registers, GDS to GDS. false: an ordinary one.
template <class H>
bool OddTransfer(H& h, u32 src_sel, u32 dst_sel, u64 src, u64 dst, u32 command) {
    const u32 bytes = command & 0x1fffff;
    const bool from_regs = (src_sel == 0 || src_sel == 3) && (command >> 26 & 1);
    const bool to_regs = (dst_sel == 0 || dst_sel == 3) && (command >> 27 & 1);
    const bool src_stays = command >> 28 & 1, dst_stays = command >> 29 & 1;
    if (!from_regs && !to_regs) {
        if (src_sel == 1 && dst_sel == 1) {
            h.Copy(dst & 0xffff, src & 0xffff, bytes, true, true);
            return true;
        }
        return dst_sel == 2; // reserved: nowhere
    }
    for (u32 i = 0; i < bytes / 4; ++i) {
        u32 v = u32(src); // src_sel 2: the value itself
        if (from_regs) {
            v = h.Reg(u32(src / 4) + (src_stays ? 0 : i));
        } else if (src_sel == 1) {
            return true; // GDS to a register: nothing reads one from there
        } else if (src_sel != 2 && !h.Read(src + (src_stays ? 0 : i * 4), &v, 1)) {
            return true;
        }
        if (to_regs) {
            h.Reg(u32(dst / 4) + (dst_stays ? 0 : i), v);
        } else if (dst_sel == 1) {
            h.Fill((dst & 0xffff) + (dst_stays ? 0 : i * 4), 4, v, true);
        } else {
            h.Write(dst + (dst_stays ? 0 : i * 4), &v, 1);
        }
    }
    return true;
}

template <class H>
void Transfer(H& h, u32 src_sel, u32 dst_sel, u64 src, u64 dst, u32 command) {
    if (OddTransfer(h, src_sel, dst_sel, src, dst, command)) {
        return;
    }
    const u32 bytes = command & 0x1fffff;
    if (src_sel == 2) {
        h.Fill(dst, bytes, u32(src), dst_sel == 1);
    } else {
        h.Copy(dst, src, bytes, dst_sel == 1, src_sel == 1);
    }
}

template <class H>
void SetRegs(H& h, u32 at, const u32* words, u32 n) {
    for (u32 i = 0; i < n; ++i) {
        h.Reg(at + i, words[i]);
    }
}

// W: the packet from its header on, N: the words behind it.
template <class H>
Did Run(H& h, const u32* w, u32 n) {
    if (w[0] >> 30 == 0) {
        if (w[0]) {
            SetRegs(h, w[0] & 0xffff, w + 1, n);
        }
        return Did::Done;
    }
    if (w[0] >> 30 != 3) {
        return w[0] >> 30 == 2 ? Did::Done : Did::Unknown;
    }
    const auto needs = [&](u32 words) { return n >= words; };
    switch (w[0] >> 8 & 0xff) {
    case 0x10: // NOP
    case 0x11: // SET_BASE: the only base in use, that of the indirect draws, is the caller's
    case 0x23: // PRED_EXEC: there is one GPU, it runs what follows
    case 0x28: // CONTEXT_CONTROL
    case 0x42: // PFP_SYNC_ME
    case 0x43: // SURFACE_SYNC
    case 0x46: // EVENT_WRITE
    case 0x4A: // PREAMBLE_CNTL
    case 0x58: // ACQUIRE_MEM
        return Did::Done;
    case 0x68:
    case 0x69:
    case 0x76:
    case 0x79: {
        const u32 op = w[0] >> 8 & 0xff;
        if (needs(2)) {
            SetRegs(h, (op == 0x68 ? kConfig : op == 0x69 ? kContext : op == 0x76 ? kShader : kUser) + (w[1] & 0xffff), w + 2, n - 1);
        }
        return Did::Done;
    }
    case 0x5F:
    case 0x60:
    case 0x61: { // LOAD_*_REG: pairs of offset and count, the words from memory at the same offset
        const u32 op = w[0] >> 8 & 0xff;
        const u32 space = op == 0x5F ? kShader : op == 0x60 ? kConfig : kContext;
        for (u32 at = 3; at + 1 <= n; at += 2) {
            for (u32 i = 0; i < (w[at + 1] & 0x3fff); ++i) {
                u32 v;
                const u32 reg = (w[at] & 0xffff) + i;
                if (h.Read(Address(w[1] & ~3u, w[2]) + u64(reg) * 4, &v, 1)) {
                    h.Reg(space + reg, v);
                }
            }
        }
        return Did::Done;
    }
    case 0x21: // REG_RMW: and, or; each a value or, by the two top bits, a register
        if (needs(3)) {
            const u32 reg = w[1] & 0x3ffff;
            const u32 keep = w[1] >> 31 ? h.Reg(w[2]) : w[2], set = w[1] >> 30 & 1 ? h.Reg(w[3]) : w[3];
            h.Reg(reg, (h.Reg(reg) & keep) | set);
        }
        return Did::Done;
    case 0x51: // CONTEXT_REG_RMW
        if (needs(3)) {
            const u32 reg = kContext + (w[1] & 0xffff);
            h.Reg(reg, (h.Reg(reg) & ~w[2]) | (w[3] & w[2]));
        }
        return Did::Done;
    case 0x37: { // WRITE_DATA
        if (!needs(4)) {
            return Did::Done;
        }
        const u32 to = w[1] >> 8 & 0xf, count = n - 3;
        const bool one = w[1] >> 16 & 1;
        const u64 addr = Address(w[2], w[3]);
        if (to == 0) {
            for (u32 i = 0; i < count; ++i) {
                h.Reg((w[2] & 0x3ffff) + (one ? 0 : i), w[4 + i]);
            }
        } else if (to == 3) {
            for (u32 i = 0; i < count; ++i) {
                h.Fill((w[2] & 0xffff) + (one ? 0 : i * 4), 4, w[4 + i], true);
            }
        } else if (to == 1 || to == 2 || to == 5) {
            one ? h.Write(addr, w + 3 + count, 1) : h.Write(addr, w + 4, count); // to one address: the last word stays
        } else {
            return Did::Unknown;
        }
        return Did::Done;
    }
    case 0x40: { // COPY_DATA
        if (!needs(5)) {
            return Did::Done;
        }
        const u32 from = w[1] & 0xf, to = w[1] >> 8 & 0xf, count = w[1] >> 16 & 1 ? 2 : 1;
        const u64 src = Address(w[2], w[3]), dst = Address(w[4], w[5]);
        const bool memory = to == 1 || to == 2 || to == 5;
        if ((from == 1 || from == 2 || from == 3) && (memory || to == 3) && (from == 3 || to == 3)) {
            h.Copy(to == 3 ? dst & 0xffff : dst, from == 3 ? src & 0xffff : src, count * 4, to == 3, from == 3);
            return Did::Done;
        }
        if (from == 9 && memory && count == 2) {
            h.Stamp(dst);
            return Did::Done;
        }
        u32 v[2] = {w[2], w[3]}; // 5: the value itself
        if (from == 0) {
            v[0] = h.Reg(w[2] & 0x3ffff);
            v[1] = count == 2 ? h.Reg((w[2] & 0x3ffff) + 1) : 0;
        } else if (from == 1 || from == 2) {
            if (!h.Read(src, v, count)) {
                return Did::Done;
            }
        } else if (from == 4) {
            v[0] = v[1] = 0; // performance counters count nothing
        } else if (from == 6 || from == 9) {
            const u64 value = from == 9 ? h.Clock() : last_atomic;
            v[0] = u32(value), v[1] = u32(value >> 32);
        } else if (from != 5) {
            return Did::Unknown;
        }
        if (memory) {
            h.Write(dst, v, count);
        } else if (to == 0) {
            SetRegs(h, w[4] & 0x3ffff, v, count);
        } else if (to == 3) {
            h.Fill(dst & 0xffff, 4, v[0], true);
            if (count == 2) {
                h.Fill((dst & 0xffff) + 4, 4, v[1], true);
            }
        } else {
            return Did::Unknown;
        }
        return Did::Done;
    }
    case 0x1E: { // ATOMIC_MEM
        if (!needs(7)) {
            return Did::Done;
        }
        const u32 op = w[1] & 0x7f, words = op & 0x20 ? 2 : 1;
        const u64 addr = Address(w[2], w[3]), src = w[4] | u64(w[5]) << 32, cmp = w[6] | u64(w[7]) << 32;
        u32 v[2] = {};
        if (!h.Read(addr, v, words)) {
            return Did::Done;
        }
        const u64 old = v[0] | u64(v[1]) << 32;
        if ((w[1] >> 8 & 0xf) == 1 && (op & 0x1f) == 8 && (words == 2 ? old != cmp : v[0] != w[6])) {
            return Did::Again;
        }
        const u64 now = words == 2 ? Atomic<u64>(op, old, src, cmp) : Atomic<u32>(op, v[0], w[4], w[6]);
        v[0] = u32(now), v[1] = u32(now >> 32);
        if (now != old) {
            h.Write(addr, v, words);
        }
        if (op < 0x40) {
            last_atomic = old;
        }
        return Did::Done;
    }
    case 0x45: { // COND_WRITE
        if (!needs(8)) {
            return Did::Done;
        }
        u32 v = 0;
        if (w[1] >> 4 & 1) {
            if (!h.Read(Address(w[2] & ~3u, w[3]), &v, 1)) {
                return Did::Done;
            }
        } else {
            v = h.Reg(w[2] & 0xffff);
        }
        if (Holds(w[1], v & w[5], w[4])) {
            if ((w[1] >> 8 & 3) == 1) {
                h.Write(Address(w[6] & ~3u, w[7]), w + 8, 1);
            } else if ((w[1] >> 8 & 3) == 0) {
                h.Reg(w[6] & 0xffff, w[8]);
            }
        }
        return Did::Done;
    }
    case 0x41: // CP_DMA, the older DMA_DATA
        if (needs(5)) {
            const u32 from = w[2] >> 29 & 3;
            Transfer(h, from, w[2] >> 20 & 3, from == 2 ? w[1] : Address(w[1], w[2]), Address(w[3], w[4]), w[5]);
        }
        return Did::Done;
    case 0x50: // DMA_DATA
        if (needs(6)) {
            const u32 from = w[1] >> 29 & 3;
            Transfer(h, from, w[1] >> 20 & 3, from == 2 ? w[2] : Address(w[2], w[3]), Address(w[4], w[5]), w[6]);
        }
        return Did::Done;
    case 0x47: // EVENT_WRITE_EOP
        if (needs(5)) {
            h.Event(Address(w[2], w[3]), w[3] >> 29, w[3] >> 24 & 3, w[4] | u64(w[5]) << 32);
        }
        return Did::Done;
    case 0x48: // EVENT_WRITE_EOS
        if (needs(4)) {
            const u32 what = w[3] >> 29;
            if (what == 1) {
                h.GdsStore(Address(w[2], w[3]), w[4] & 0xffff, w[4] >> 16);
            } else if (what == 2) {
                h.Event(Address(w[2], w[3]), 1, 0, w[4]);
            } else {
                return Did::Unknown;
            }
        }
        return Did::Done;
    case 0x49: // RELEASE_MEM
        if (needs(6)) {
            if (w[2] >> 29 == 5) {
                h.GdsStore(Address(w[3], w[4]), w[5] & 0xffff, w[5] >> 16);
                h.Event(0, 0, w[2] >> 24 & 7, 0);
            } else {
                h.Event(Address(w[3], w[4]), w[2] >> 29, w[2] >> 24 & 7, w[5] | u64(w[6]) << 32);
            }
        }
        return Did::Done;
    default:
        return Did::Unknown;
    }
}

} // namespace BcpsPackets
