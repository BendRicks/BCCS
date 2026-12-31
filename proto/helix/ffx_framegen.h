// SPDX-License-Identifier: GPL-2.0-or-later
// The shapes AMD's amd_fidelityfx_vk.dll (FSR 3.1) takes for frame generation: written down from AMD's published interface
// (GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, ffx_framegeneration.h, MIT). Headers of the interface itself: ffx/.
#pragma once
#include "ffx/ffx_api.h"
#include "ffx/ffx_api_types.h"
enum {
	FG_CREATE = 0x20001, FG_CONFIGURE, FG_DISPATCH, FG_PREPARE, FG_PREPARE_CAMERA = 0x2000a,
	FG_CREATE_DEPTH_INVERTED = 8, FG_CREATE_CHECKS = 64, // flags at the start
	FG_NO_SWAPCHAIN = 8, FG_DEBUG_VIEW = 4,              // and for a frame
};
typedef struct {
	ffxApiHeader header;
	uint32_t flags;
	struct FfxApiDimensions2D display, render;
	uint32_t format; // of the picture
} FgCreate;
typedef struct {
	ffxApiHeader header;
	void *swapchain, *present, *present_user, *generate, *generate_user;
	bool  enabled, async;
	struct FfxApiResource hudless;
	uint32_t flags;
	bool  only_generated;
	struct FfxApiRect2D rect;
	uint64_t frame;
} FgConfigure;
typedef struct {
	ffxApiHeader header;
	void* commands;
	struct FfxApiResource colour, out[4];
	uint32_t n;
	bool  reset;
	uint32_t transfer; // 0: sRGB
	float luminance[2];
	struct FfxApiRect2D rect;
	uint64_t frame;
} FgDispatch;
typedef struct {
	ffxApiHeader header;
	uint64_t frame;
	uint32_t flags;
	void* commands;
	struct FfxApiDimensions2D render;
	struct FfxApiFloatCoords2D jitter, motion_scale;
	float dt_ms;
	bool  unused;
	float near_z, far_z, fov_y, metres;
	struct FfxApiResource depth, motion;
} FgPrepare;
typedef struct {
	ffxApiHeader header;
	float position[3], up[3], right[3], forward[3];
} FgCamera;
