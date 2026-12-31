// SPDX-License-Identifier: GPL-2.0-or-later
//
// A picture between the last two of the screen, made by AMD's FSR 3.1 (an unmodified amd_fidelityfx_vk.dll, see pe_host.h) on our own
// GPU code (hv.h): no Vulkan driver, and without its own way to the screen. When it is shown is bcps_screen.c's matter.
#pragma once
#include "../screen/bcps_gpu.h"

typedef struct Fg Fg;
typedef struct {
	const char *dll, *server, *lib;
	uint32_t    in_w, in_h;   // depth and motion
	uint32_t    out_w, out_h; // the pictures
	GpuFormat   format;       // G_RGBA8, G_RGBA16F.. With red and blue the other way round it is all the same to it
	bool        inverted;     // near is 1 in the depth
} FgInfo;
typedef struct {
	Img   colour, made;   // this frame's picture, and where the one between it and the last goes
	Img   depth, motion;  // of the scene: R32F; RG16F, from this frame to the last one in pixels
	float jitter[2], dt_ms, near_z, far_z, fov_y;
	int32_t rect[4];      // x, y, w, h: the scene in the picture; all 0: everywhere
	Img   last;           // the picture before this one (BO NULL: not at hand), with REPROJ and DEPTH_SCALE as in HxFrame: what stands still on the screen stays whole
	float reproj[16], depth_scale[2];
	bool  reset;          // another scene: nothing between it and the last one
} FgFrame;
Fg*  fg_create(const FgInfo* info, char* err, size_t errlen); // slow (it compiles); one at a time, also with hx_create
void fg_destroy(Fg* f);                                       // the GPU has finished with it
int  fg_record(Fg* f, const FgFrame* n, char* err, size_t errlen); // between GpuBegin and GpuEnd. -1: leave this frame's commands
const char* fg_version(const Fg* f);
