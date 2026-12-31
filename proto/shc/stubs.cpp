// Prototype stubs for the pieces of shadPS4 outside the shader recompiler.
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>
#include "common/assert.h"
#include "common/logging/log.h"
#include "shader_recompiler/ir/program.h"
#include "gcn2spv.h"
#include "ps4proto_srt.h"

namespace Ps4Proto {
bool g_in_process = false;
thread_local std::string g_last_critical; // several threads translate shaders and look at T#s at once
} // namespace Ps4Proto

namespace Common::Log {
std::array<Level, NUM_LOG_CLASSES> g_class_levels = [] {
    std::array<Level, NUM_LOG_CLASSES> a;
    a.fill(Level::Warning);
    return a;
}();
void VLog(Class, Level level, const char* file, int line, const char* func, fmt::string_view format,
          fmt::format_args args) {
    static const char* names[] = {"T", "D", "I", "W", "E", "C", "O"};
    if (Ps4Proto::g_in_process) {
        // Inside the emulator: keep the message for the error an assert throws, print nothing.
        if (level >= Level::Error) {
            Ps4Proto::g_last_critical = fmt::vformat(format, args);
        }
        return;
    }
    fmt::print(stderr, "[{}] {}:{} {}: {}\n", names[int(level)], file, line, func, fmt::vformat(format, args));
}
} // namespace Common::Log

// ps4_shc stops on a failed assert; inside the emulator (shadow mode) the compile fails instead.
void assert_fail_impl() {
    if (Ps4Proto::g_in_process) {
        throw Ps4Proto::Error("recompiler assert: " + Ps4Proto::g_last_critical);
    }
    std::fflush(stderr);
    std::abort();
}
[[noreturn]] void unreachable_impl() {
    if (Ps4Proto::g_in_process) {
        throw Ps4Proto::Error("recompiler: unreachable: " + Ps4Proto::g_last_critical);
    }
    std::fflush(stderr);
    std::abort();
}

// FlattenExtendedUserdataPass: see srt_pass.cpp.
