#pragma once
#include <stdint.h>
// What a temporal upscaler needs of a finished frame besides its picture (bcps_hx.inc, ../helix).
#define BCPS_HX_SLOTS 6
#define BCPS_HX_SLOT_BYTES 0x1000000ull
typedef struct {
	uint32_t token;           // of bcps_shadow_native_display
	uint32_t width, height;   // of the scene
	uint64_t off_depth;       // in the buffer of bcps_native_hx_buffer: rows of DEPTH_PITCH floats
	uint32_t depth_pitch, depth_rows;
	float    jitter[2];       // pixels the scene was moved by
	float    depth_scale[2];  // the depth buffer's value times [0] plus [1] is that of clip space
	uint32_t scene;           // its number (BcpsDraw.scene)
	uint64_t depth_va;        // the game's own address of that depth buffer
	uint32_t camera;          // 1: the next ones are known, 2: but nothing of the last frame is to be used
	float    reproj[16];      // rows: clip space of this frame -> of the last one
	float    near_z, far_z, fov_y;
	uint32_t inverted;        // near is 1
} BcpsHxFrame;
