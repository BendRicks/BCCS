// SPDX-License-Identifier: GPL-2.0-or-later
//
// One upscaled picture per frame with HelixSR's upscaler (an unmodified DLL, see pe_host.h) on our own GPU code (hv.h),
// without a Vulkan driver: the scene before the interface, its depth and the two cameras in, the picture of the screen
// with the interface on top out.
#pragma once
#include "../screen/bcps_gpu.h"

typedef struct Hx Hx;
typedef struct {
	const char *dll, *server, *lib;  // the upscaler (NULL: none, only hx_scene is of use); bcps_aco_server and libps4aco.so
	uint32_t    in_w, in_h, out_w, out_h; // OUT: the upscaler's own picture; it is enlarged to the target if that is larger
	bool        inverted;            // near is 1 in the depth
} HxInfo;
typedef struct {
	Img      final, depth;           // in display values, sRGB; the depth G_R32F, larger than IN: the rest is not used
	uint32_t pic_w, pic_h, x, y;     // the picture is so much of FINAL, and the scene begins at X, Y of it
	Img   target;
	float reproj[16];                // rows: clip space of this frame -> of the last one
	float depth_scale[2];            // the buffer's depth to that of clip space
	float jitter[2];                 // pixels the scene was moved by
	float dt_ms, near_z, far_z, fov_y, sharpness;
	float gamma;                     // the game's or the user's brightness, 1: none
	bool  reset;
	uint32_t out_w, out_h;           // this frame's own picture, at most HxInfo's; 0: as large. It may change from frame to frame
	int   mark;                      // clocks (GpuMark): MARK before the upscaler, MARK + 1 after it; 0: none
} HxFrame;

Hx*  hx_create(const HxInfo* info, char* err, size_t errlen); // slow (it compiles): from a thread of its own; one at a time
void hx_destroy(Hx* h);                                       // the GPU has finished with it
int  hx_record(Hx* h, const HxFrame* f, char* err, size_t errlen); // between GpuBegin and GpuEnd. -1: leave this frame's commands
int  hx_scene(Hx* h, const HxFrame* f, char* err, size_t errlen);  // its first part alone: colour, depth and motion of the scene. TARGET is not used
void hx_pictures(Hx* h, Img* depth, Img* motion);                 // which are here, IN_W x IN_H: from this frame to the last one, in pixels
const char* hx_version(const Hx* h);
void hx_jitter(uint32_t index, uint32_t in_w, uint32_t out_w, float out[2]); // the subpixel shift of frame INDEX, in pixels
