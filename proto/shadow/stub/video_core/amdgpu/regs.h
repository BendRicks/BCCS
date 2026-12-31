#pragma once
#include "common/types.h"
namespace AmdGpu {
struct ColorBuffer {
    u32 base_address;
    struct { u32 tile_max; } pitch, slice, cmask_slice;
    struct { u32 format, fast_clear; } info;
    VAddr CmaskAddress() const { return 0; }
};
struct DepthBuffer {
    struct { u32 pitch_tile_max, height_tile_max; } depth_size;
    struct { u32 tile_max; } depth_slice;
    struct { u32 format, tile_surface_enable; } z_info;
    VAddr DepthAddress() const { return 0; }
};
struct Regs {
    DepthBuffer depth_buffer;
    struct { VAddr GetAddress() const { return 0; } } depth_htile_data_base;
};
} // namespace AmdGpu
