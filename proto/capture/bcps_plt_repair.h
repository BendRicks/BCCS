// Import stubs that lead to an address which is not there.
//
// A game module calls its imports through a table of 16-byte stubs, each "jmp [rip+slot]" with 10 bytes of int3 after
// it, and the slots lie side by side in the same order. In a game changed for an older console system some calls were
// redirected with a 5-byte "jmp rel32" over the first 5 of those 6 bytes; where that jump leads to memory that only
// existed on the console, the game crashes at the first call. The stub's sixth byte is still the old one, and the stubs
// around it say which slot it had: that is enough to put the right bytes back, and to leave alone whatever does not fit.
#pragma once

#include <cstdint>
#include <cstring>

namespace Core {

inline int BcpsRepairImportStubs(uint8_t* code, uint64_t size) {
    constexpr uint64_t Stub = 16, Window = 0x40000; // the table is at the start or the end of the code
    const auto padded = [&](uint64_t at) {
        for (uint64_t i = 6; i < Stub; i++) {
            if (code[at + i] != 0xCC) return false;
        }
        return true;
    };
    const auto slot = [&](uint64_t at) { // the slot of a whole stub, relative to the code
        int32_t rel;
        std::memcpy(&rel, code + at + 2, 4);
        return int64_t(at) + 6 + rel;
    };
    const auto whole = [&](uint64_t at) { return code[at] == 0xFF && code[at + 1] == 0x25 && padded(at); };
    int repaired = 0;
    const auto scan = [&](uint64_t from, uint64_t to) {
        for (uint64_t at = from; at + 2 * Stub <= to; at += 2) {
            if (!whole(at)) continue;
            // `at` is a whole stub: go along the table for as long as it lasts.
            int64_t got = slot(at);
            for (at += Stub; at + Stub <= to && padded(at); at += Stub) {
                got += 8;
                if (whole(at)) {
                    if (slot(at) != got) break;
                    continue;
                }
                const int32_t rel = int32_t(got - int64_t(at) - 6);
                uint8_t right[6] = {0xFF, 0x25};
                std::memcpy(right + 2, &rel, 4);
                if (code[at] != 0xE9 || code[at + 5] != right[5]) break;
                std::memcpy(code + at, right, 6);
                repaired++;
            }
            at -= 2;
        }
    };
    if (size <= 2 * Window) {
        scan(0, size);
    } else {
        scan(0, Window);
        scan((size - Window) & ~uint64_t(15), size);
    }
    return repaired;
}

} // namespace Core
