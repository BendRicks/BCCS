// State shared between srt_pass.cpp (shadPS4's flatten pass with a portable back end) and ps4_shc.cpp.
#pragma once
#include <string>
#include <vector>
#include "common/types.h"

namespace Ps4Proto {
constexpr u32 NUM_USER_DATA_REGS_PROTO = 16;

struct GuestRange {
    u64 base, size; // mapped at the guest address in this process (--mem)
};

extern thread_local std::vector<u32> g_srt_program;      // run/srt_vm.h program of the last compiled shader
extern thread_local u32 g_srt_flat_dw;                   // flat buffer size it fills, user data included
extern std::vector<GuestRange> g_guest_ranges;
extern thread_local u32 g_srt_failed_reads;              // walker reads outside --mem; they read 0
extern thread_local std::string g_srt_error;
// In a process where guest memory is the title's own (the live path): how the walker reads it. When unset, it
// reads g_guest_ranges.
using GuestReader = bool (*)(void* user, u64 addr, u32 bytes, void* out);
extern GuestReader g_read_guest;
extern void* g_read_guest_user;
// Set by the shadow library: recompiler asserts throw Error instead of aborting, and logging stays quiet.
extern bool g_in_process;
extern thread_local std::string g_last_critical;
} // namespace Ps4Proto
