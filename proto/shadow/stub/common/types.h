#pragma once
// Just enough of the emulator's types for the tests that run on any machine (meta_test.cpp).
#include <cstdint>
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using VAddr = u64;
