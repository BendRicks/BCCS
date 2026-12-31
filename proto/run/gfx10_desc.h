// SPDX-License-Identifier: GPL-2.0-or-later
//
// PS4 (gfx7) resource descriptors -> gfx10 ones, shared by run/ps4_run.c (compute) and run/ps4_draw.c
// (graphics). Image formats come from gfx10_formats.h (generated from Mesa's register header).

#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "gfx10_formats.h"

// PS4 (gfx7) T# -> gfx10 image descriptor (field layout: shadPS4's AmdGpu::Image and Mesa's
// ac_build_gfx10_texture_descriptor). Returns NULL or the reason it cannot be converted.
// Prototype limits: 1D, 2D, 3D, 1D/2D arrays, cube maps (only through a copy: shadPS4 samples a cube as a 2D
// array of 6 faces per cube with the face already in the coordinates, so the gfx10 descriptor is a 2D array). shadow_va != 0: the image lives in our own gfx10 copy there
// (tiled PS4 surface, see PrepareShadow), linear when sw_mode is 0, else in addrlib's layout of swizzle mode
// sw_mode with every mip of the T# (mipmapped and block-compressed images); without a copy it is linear
// in guest memory and single-level. addrlib: the copy is in addrlib's layout (aco/ps4_dsurf texture), which
// may be linear (sw_mode 0, small images) with the hardware's own linear mip layout.
static const char* Gfx10Image(const uint32_t t[8], uint32_t d[8], uint64_t shadow_va, uint32_t sw_mode, bool addrlib,
                              bool (*guest_ok)(uint64_t va, uint64_t bytes)) {
	const uint64_t va        = shadow_va ? shadow_va : ((uint64_t)t[0] | (uint64_t)(t[1] & 0x3fu) << 32) << 8;
	const uint32_t min_lod   = (t[1] >> 8) & 0xfffu;
	const uint32_t dfmt      = (t[1] >> 20) & 0x3fu;
	const uint32_t nfmt      = (t[1] >> 26) & 0xfu;
	const uint32_t width     = (t[2] & 0x3fffu) + 1;
	const uint32_t height    = ((t[2] >> 14) & 0x3fffu) + 1;
	const uint32_t dst_sel   = t[3] & 0xfffu; // X, Y, Z, W selects, same encoding on gfx10
	const uint32_t base_lvl  = (t[3] >> 12) & 0xfu;
	const uint32_t last_lvl  = (t[3] >> 16) & 0xfu;
	const uint32_t tiling    = (t[3] >> 20) & 0x1fu;
	uint32_t       type      = (t[3] >> 28) & 0xfu;
	const uint32_t pitch     = ((t[4] >> 13) & 0x3fffu) + 1;
	const uint32_t base_arr  = t[5] & 0x1fffu;
	uint32_t       last_arr  = (t[5] >> 13) & 0x1fffu;
	if (!(type & 8u)) return "not an image T#";
	const uint32_t depth     = (t[4] & 0x1fffu) + 1;
	if (type == 11) {
		// DEPTH counts cubes; LAST_ARRAY may be larger than the faces there are (shadPS4 clamps the view).
		if (!addrlib) return "cube map without an addrlib copy";
		if (last_arr > depth * 6 - 1) last_arr = depth * 6 - 1;
		if (base_arr > last_arr) return "cube map: base layer above the last";
		type = 13;
	}
	if (type == 12) {
		// shadPS4's SPIR-V emitter represents a 1D array as a 2D array with height 1 (Color1DArray ->
		// Dim2D arrayed, spirv_emit_context.cpp ImageType), so the gfx10 descriptor has to be 2D array too.
		type = 13;
	}
	const bool msaa = type >= 14; // LAST_LEVEL is the logarithm of the samples, here as on gfx10
	if (type != 8 && type != 9 && type != 10 && type != 13 && !msaa) return "only 1D, 2D, 3D, array and cube images";
	if (msaa && (!shadow_va || base_lvl)) return "several samples per pixel without a surface of ours";
	if (!shadow_va && tiling != 8 && tiling != 31) return "tiled PS4 surface: needs detiling to a gfx10 layout first";
	if ((sw_mode || addrlib) && !shadow_va) return "swizzled or addrlib layout without a copy";
	if (!addrlib && !msaa && (base_lvl != 0 || last_lvl != 0)) return "mipmapped image: gfx10 linear mip layout differs";
	if (base_lvl > last_lvl) return "base level above the last level";
	const uint32_t fmt = kGfx10ImgFormat[dfmt][nfmt];
	const uint32_t bpe = kImgBpe[dfmt];
	if (!fmt || !bpe) return "format without a gfx10 equivalent";
	if (ImgIsBlock(dfmt) && !addrlib) return "block-compressed image without an addrlib copy";
	// gfx10.1 has no custom pitch: the hardware assumes width rounded up to 256 bytes.
	const uint32_t hw_pitch = (width * bpe + 255u) / 256u * 256u / bpe;
	if (!shadow_va && pitch != hw_pitch) return "pitch differs from the gfx10.1 linear pitch";
	const uint64_t layers = type == 13 || type == 12 ? (uint64_t)last_arr + 1 : type == 10 ? depth : 1;
	const uint64_t bytes  = (uint64_t)hw_pitch * height * bpe * layers;
	if (!shadow_va && !guest_ok(va, bytes)) return "image outside guest memory";
	// MTYPE (word1 [31:30], word3 [26]) is the PS4 cache policy; shadPS4 ignores it and the gfx10
	// descriptor below is built without it (default policy).

	d[0] = (uint32_t)(va >> 8);
	d[1] = ((uint32_t)(va >> 40) & 0xffu)       // BASE_ADDRESS_HI
	       | min_lod << 8                        // MIN_LOD
	       | fmt << 20                           // FORMAT
	       | ((width - 1) & 3u) << 30;           // WIDTH_LO
	d[2] = (width - 1) >> 2                     // WIDTH_HI
	       | (height - 1) << 14                  // HEIGHT
	       | 1u << 31;                           // RESOURCE_LEVEL
	d[3] = dst_sel                              // DST_SEL_X/Y/Z/W
	       | base_lvl << 12 | last_lvl << 16     // BASE_LEVEL, LAST_LEVEL
	       | sw_mode << 20                       // SW_MODE (0: linear)
	       | type << 28;                         // TYPE
	d[4] = (type == 13 || type == 12 || type == 15 ? last_arr : type == 10 ? depth - 1 : 0) // DEPTH: last layer, or depth - 1
	       | base_arr << 16;                     // BASE_ARRAY
	d[5] = last_lvl << 4                        // MAX_MIP
	       | 4u << 20;                           // PERF_MOD, as Mesa sets it
	d[6] = 0;
	d[7] = 0;
	return NULL;
}

// PS4 S# -> gfx10 sampler: words 0, 1 and 3 have the same layout; in word 2 bits 29..31 changed
// meaning (DISABLE_LSB_CEIL / FILTER_PREC_FIX on gfx7, ANISO_OVERRIDE / BLEND_ZERO_PRT on gfx10).
static const char* Gfx10Sampler(const uint32_t s[4], uint32_t d[4]) {
	// Custom border colors on the compute queue can hang the GPU (RADV replaces them; we refuse).
	if ((s[3] >> 30) == 3) return "border color from the register table";
	if ((s[0] >> 29 & 3u) > 2) return "bad filter mode";
	d[0] = s[0] & 0x7fffffffu;
	d[1] = s[1];
	d[2] = s[2] & 0x1fffffffu;
	d[3] = s[3] & (0xfffu | 3u << 30);
	return NULL;
}
