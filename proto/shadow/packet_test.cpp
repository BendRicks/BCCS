// packet_test: the command processor's rarer packets (capture/native/bcps_packets.h) against what the chip does. No GPU needed:
//   c++ -std=c++20 -O1 -fsanitize=address,undefined -o /tmp/packet_test shadow/packet_test.cpp && /tmp/packet_test
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "../capture/native/bcps_packets.h"
using namespace BcpsPackets;

struct Host {
    std::map<u32, u32> regs;
    std::map<u64, u32> mem, gds;
    std::string log;
    u32 Reg(u32 at) { return regs[at]; }
    void Reg(u32 at, u32 v) { regs[at] = v; }
    bool Read(u64 a, u32* out, u32 n) {
        for (u32 i = 0; i < n; i++) {
            if (!mem.count(a + i * 4)) return false;
            out[i] = mem[a + i * 4];
        }
        return true;
    }
    bool Write(u64 a, const u32* w, u32 n) {
        for (u32 i = 0; i < n; i++) mem[a + i * 4] = w[i];
        return true;
    }
    void Fill(u64 d, u32 bytes, u32 v, bool g) {
        for (u32 i = 0; i < bytes; i += 4) (g ? gds : mem)[d + i] = v;
    }
    void Copy(u64 d, u64 s, u32 bytes, bool dg, bool sg) {
        for (u32 i = 0; i < bytes; i += 4) (dg ? gds : mem)[d + i] = (sg ? gds : mem)[s + i];
    }
    u64 Clock() { return 0x1122334455667788ull; }
    void Stamp(u64 a) { log += "stamp " + std::to_string(a) + ";"; }
    void Event(u64 a, u32 d, u32 i, u64 v) { log += "event " + std::to_string(a) + " " + std::to_string(d) + " " + std::to_string(i) + " " + std::to_string(v) + ";"; }
    void GdsStore(u64 a, u32 o, u32 n) { log += "gds " + std::to_string(a) + " " + std::to_string(o) + " " + std::to_string(n) + ";"; }
};

static int cases, bad;
static void Is(const char* what, u64 got, u64 want) {
    cases++;
    if (got != want) bad++, printf("BAD %s: %#llx, wanted %#llx\n", what, (unsigned long long)got, (unsigned long long)want);
}
static Did Go(Host& h, u32 op, std::vector<u32> body) {
    std::vector<u32> w{0xC0000000u | u32(body.size() - 1) << 16 | op << 8};
    w.insert(w.end(), body.begin(), body.end());
    Is("length", Words(w[0], w.size()), w.size());
    return Run(h, w.data(), u32(body.size()));
}

int main() {
    Host h;
    const u32 hi = 3; // addresses above 4 GB
    const u64 A = 0x300001000ull;
    h.mem[A] = 10, h.mem[A + 4] = 0;
    // lengths
    Is("type 2", Words(0x80000000, 9), 1), Is("zero", Words(0, 9), 1), Is("lone nop", Words(0xFFFF1000, 9), 1), Is("type 1", Words(0x40000000, 9), 9);
    // type 0
    const u32 t0[] = {0x0001A010, 7, 8};
    Is("type 0 length", Words(t0[0], 9), 3), (void)Run(h, t0, 2), Is("type 0", h.regs[0xA011], 8);
    // registers
    Go(h, 0x69, {0x20, 0xF0F0}), Is("context reg", h.regs[0xA020], 0xF0F0);
    Go(h, 0x51, {0x20, 0xFF, 0x1234}), Is("context rmw", h.regs[0xA020], 0xF034);
    Go(h, 0x21, {0xA020, 0xFF00, 1}), Is("reg rmw", h.regs[0xA020], 0xF001);
    h.regs[5] = 0xF000, Go(h, 0x21, {0xA020u | 1u << 31, 5, 2}), Is("reg rmw by reg", h.regs[0xA020], 0xF002);
    h.mem[A + 0x40 * 4] = 77, Go(h, 0x61, {0x1000, hi, 0x40, 1}), Is("load context", h.regs[0xA040], 77);
    // write data
    Go(h, 0x37, {5u << 8, 0x2000, hi, 1, 2, 3}), Is("write mem", h.mem[0x300002008ull], 3);
    Go(h, 0x37, {5u << 8 | 1u << 16, 0x3000, hi, 1, 2, 3}), Is("write one", h.mem[0x300003000ull], 3), Is("write one only", h.mem.count(0x300003004ull), 0);
    Go(h, 0x37, {0, 0xA030, 0, 9, 8}), Is("write reg", h.regs[0xA031], 8);
    Go(h, 0x37, {3u << 8, 0x10, 0, 6, 5}), Is("write gds", h.gds[0x14], 5);
    // copy data
    Go(h, 0x40, {1 | 5u << 8 | 1u << 16, 0x1000, hi, 0x4000, hi}), Is("copy 64", h.mem[0x300004000ull], 10), Is("copy 64 high", h.mem[0x300004004ull], 0);
    Go(h, 0x40, {0 | 1u << 8, 0xA031, 0, 0x4000, hi}), Is("reg to mem", h.mem[0x300004000ull], 8);
    Go(h, 0x40, {5 | 0u << 8, 42, 0, 0xA032, 0}), Is("value to reg", h.regs[0xA032], 42);
    Go(h, 0x40, {3 | 2u << 8, 0x14, 0, 0x4000, hi}), Is("gds to mem", h.mem[0x300004000ull], 5);
    Go(h, 0x40, {1 | 3u << 8, 0x1000, hi, 0x20, 0}), Is("mem to gds", h.gds[0x20], 10);
    Go(h, 0x40, {9 | 5u << 8 | 1u << 16, 0, 0, 0x5000, hi}), Is("clock", h.log == "stamp " + std::to_string(0x300005000ull) + ";", 1);
    Go(h, 0x40, {9 | 5u << 8, 0, 0, 0x5000, hi}), Is("clock 32", h.mem[0x300005000ull], 0x55667788);
    Is("copy unknown", int(Go(h, 0x40, {12 | 5u << 8, 0, 0, 0x5000, hi})), int(Did::Unknown));
    // atomics
    const auto atomic = [&](u32 op, u32 old, u32 src, u32 cmp) { h.mem[A] = old; Go(h, 0x1E, {op, 0x1000, hi, src, 0, cmp, 0, 0}); return h.mem[A]; };
    Is("add", atomic(15, 10, 5, 0), 15), Is("atomic's old value", last_atomic, 10), Is("sub", atomic(0x50, 10, 5, 0), 5);
    Is("smin", atomic(17, 1, ~0u, 0), ~0u), Is("umin", atomic(18, 1, ~0u, 0), 1), Is("smax", atomic(19, 1, ~0u, 0), 1), Is("umax", atomic(20, 1, ~0u, 0), ~0u);
    Is("inc", atomic(24, 4, 4, 0), 0), Is("dec", atomic(25, 0, 9, 0), 9), Is("cmpswap", atomic(8, 3, 9, 3), 9), Is("cmpswap no", atomic(8, 3, 9, 4), 3);
    h.mem[A] = ~0u, h.mem[A + 4] = 1, Go(h, 0x1E, {0x2F, 0x1000, hi, 1, 0, 0, 0, 0}), Is("add 64", h.mem[A] | u64(h.mem[A + 4]) << 32, 0x200000000ull);
    h.mem[A] = 1, Is("loop", int(Go(h, 0x1E, {8 | 1u << 8, 0x1000, hi, 9, 0, 2, 0, 0})), int(Did::Again));
    h.mem[A] = 2, Is("loop over", int(Go(h, 0x1E, {8 | 1u << 8, 0x1000, hi, 9, 0, 2, 0, 0})), int(Did::Done)), Is("loop wrote", h.mem[A], 9);
    // conditional write
    Go(h, 0x45, {3 | 1u << 4 | 1u << 8, 0x1000, hi, 9, 0xFF, 0x6000, hi, 5}), Is("cond write", h.mem[0x300006000ull], 5);
    Go(h, 0x45, {4 | 1u << 4 | 1u << 8, 0x1000, hi, 9, 0xFF, 0x6000, hi, 6}), Is("cond write no", h.mem[0x300006000ull], 5);
    // transfers
    Go(h, 0x50, {2u << 29, 0xABCD, 0, 0xA050 * 4, 0, 8 | 1u << 27}), Is("fill regs", h.regs[0xA051], 0xABCD);
    Go(h, 0x50, {0, 0xA050 * 4, 0, 0x7000, hi, 4 | 1u << 26}), Is("regs to mem", h.mem[0x300007000ull], 0xABCD);
    Go(h, 0x50, {1u << 29 | 1u << 20, 0x14, 0, 0x30, 0, 4}), Is("gds to gds", h.gds[0x30], 5);
    Go(h, 0x50, {2u << 29, 3, 0, 0x7100, hi, 16}), Is("fill", h.mem[0x30000710Cull], 3);
    Go(h, 0x41, {4, 2u << 29, 0x7200, hi, 8}), Is("old dma", h.mem[0x300007204ull], 4);
    // events
    h.log.clear(), Go(h, 0x47, {0x504, 0x1000, hi | 1u << 29 | 2u << 24, 5, 6}), Is("eop", h.log == "event " + std::to_string(A) + " 1 2 25769803781;", 1);
    h.log.clear(), Go(h, 0x49, {0x504, 2u << 29, 0x1000, hi, 5, 0}), Is("release", h.log == "event " + std::to_string(A) + " 2 0 5;", 1);
    h.log.clear(), Go(h, 0x48, {0x62F, 0x1000, hi | 1u << 29, 0x20010}), Is("eos gds", h.log == "gds " + std::to_string(A) + " 16 2;", 1);
    Is("unknown", int(Go(h, 0xEE, {1, 2})), int(Did::Unknown));
    // nothing may crash: every opcode with every short body, zeroes and ones
    for (u32 op = 0; op < 256; op++)
        for (u32 n = 1; n < 12; n++)
            for (u32 fill : {0u, ~0u, 0x00010001u}) {
                Host o;
                std::vector<u32> w(1 + n, fill);
                w[0] = 0xC0000000u | (n - 1) << 16 | op << 8;
                (void)Run(o, w.data(), n), cases++;
            }
    printf("%d cases, %d bad\n", cases, bad);
    return bad != 0;
}
