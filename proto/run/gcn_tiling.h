// SPDX-License-Identifier: GPL-2.0-or-later
//
// GCN (PS4) tiled surface addressing on the CPU: a C port of shadPS4's detiler
// (src/video_core/host_shaders/tiling.comp at the pinned commit, GPL-2.0-or-later).
// The parameters come from ps4_shc's "tiling" meta line, which computes them with shadPS4's
// ImageInfo/TileManager rules (ComputeImageSize, CalculateMacrotileMode, ...).
//
// Linear order is shadPS4's: mip after mip, each mip pitch x height x slices with the padded
// pitch/height of the tiled layout, texel by texel.

#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	uint32_t tile, array, bits, samples, block, micro, thick, macro, pipe, bw, bh, banks, split, aspect, swizzle;
	uint32_t micro_mips, size, width, height, depth, layers, levels;
	uint32_t mip_size[16], mip_pitch[16], mip_height[16], mip_offset[16];
	uint32_t first; // the finest level the game has memory for (streamed textures), 0: all of them
} GcnTiling;

// Where the levels that are there begin.
static inline uint32_t GcnFirstByte(const GcnTiling* t) { return t->first < 16 ? t->mip_offset[t->first] : 0; }
// A streamed texture: the game keeps the address space of all levels and has memory for the small ones only. The finest
// level from which on everything is there; LEVELS: none.
static inline uint32_t GcnFirstLevel(const GcnTiling* t, uint64_t base, bool (*readable)(void* user, uint64_t addr, uint64_t size), void* user) {
	uint32_t first = t->levels < 16 ? t->levels : 16;
	while (first > 0) {
		const uint64_t o = t->mip_offset[first - 1], n = t->mip_size[first - 1];
		if (!n || o + n > t->size || !readable(user, base + o, n)) break;
		first--;
	}
	return first;
}
// That level bounds the sampler from then on (MIN_LOD of the T#, 4.8 bits).
static inline void GcnCutLevels(GcnTiling* t, uint32_t sharp[8], uint32_t first) {
	t->first = first;
	if ((sharp[1] >> 8 & 0xfffu) < first << 8) sharp[1] = (sharp[1] & ~0xfff00u) | first << 16;
}

// The game itself bounds a texture by MIN_LOD while its fine levels are still on their way, with memory behind them all the
// same: what lies there is never sampled, so it is neither compared nor laid out, and gets no memory where it lies last.
static inline void GcnUseMinLod(GcnTiling* t, const uint32_t sharp[8]) {
	uint32_t first = sharp[1] >> 16 & 15; // whole levels: between two levels the finer one is read as well
	if (!first || t->levels < 2 || t->levels > 16) return;
	if (first > t->levels - 1) first = t->levels - 1;
	if (first > t->first && t->mip_offset[first] < t->size) t->first = first;
}

enum { GCN_DISPLAY_MICRO = 0, GCN_THIN_MICRO = 1, GCN_DEPTH_MICRO = 2, GCN_ROTATED_MICRO = 3 };
enum {
	GCN_ARRAY_2D_TILED_THIN1 = 4, GCN_ARRAY_PRT_TILED_THIN1 = 5, GCN_ARRAY_PRT_2D_TILED_THIN1 = 6,
	GCN_ARRAY_2D_TILED_THICK = 7, GCN_ARRAY_2D_TILED_XTHICK = 8, GCN_ARRAY_PRT_TILED_THICK = 9,
	GCN_ARRAY_PRT_2D_TILED_THICK = 10, GCN_ARRAY_PRT_3D_TILED_THIN1 = 11, GCN_ARRAY_3D_TILED_THIN1 = 12,
	GCN_ARRAY_3D_TILED_THICK = 13, GCN_ARRAY_3D_TILED_XTHICK = 14, GCN_ARRAY_PRT_3D_TILED_THICK = 15,
};
enum { GCN_P2 = 0, GCN_P8_32x32_8x16 = 10, GCN_P8_32x32_16x16 = 12 };

#define GCN_BIT(v, b) (((v) >> (b)) & 1u)

static uint32_t GcnPixelIndex(const GcnTiling* t, uint32_t x, uint32_t y, uint32_t z, uint32_t thickness) {
	const uint32_t x0 = GCN_BIT(x, 0), x1 = GCN_BIT(x, 1), x2 = GCN_BIT(x, 2);
	const uint32_t y0 = GCN_BIT(y, 0), y1 = GCN_BIT(y, 1), y2 = GCN_BIT(y, 2);
	const uint32_t z0 = GCN_BIT(z, 0), z1 = GCN_BIT(z, 1), z2 = GCN_BIT(z, 2);
	uint32_t p[9] = {0};
	if (t->micro == GCN_DISPLAY_MICRO) {
		switch (t->bits) {
		case 8:   p[0] = x0; p[1] = x1; p[2] = x2; p[3] = y1; p[4] = y0; p[5] = y2; break;
		case 16:  p[0] = x0; p[1] = x1; p[2] = x2; p[3] = y0; p[4] = y1; p[5] = y2; break;
		case 32:  p[0] = x0; p[1] = x1; p[2] = y0; p[3] = x2; p[4] = y1; p[5] = y2; break;
		case 64:  p[0] = x0; p[1] = y0; p[2] = x1; p[3] = x2; p[4] = y1; p[5] = y2; break;
		case 128: p[0] = x0; p[1] = y0; p[2] = x1; p[3] = y1; p[4] = x2; p[5] = y2; break;
		}
	} else if (t->micro == GCN_THIN_MICRO || t->micro == GCN_DEPTH_MICRO) {
		p[0] = x0; p[1] = y0; p[2] = x1; p[3] = y1; p[4] = x2; p[5] = y2;
	} else {
		if (t->bits == 8 || t->bits == 16) {
			p[0] = x0; p[1] = y0; p[2] = x1; p[3] = y1; p[4] = z0; p[5] = z1;
		} else if (t->bits == 32) {
			p[0] = x0; p[1] = y0; p[2] = x1; p[3] = z0; p[4] = y1; p[5] = z1;
		} else { // 64, 128
			p[0] = x0; p[1] = y0; p[2] = z0; p[3] = x1; p[4] = y1; p[5] = z1;
		}
		p[6] = x2;
		p[7] = y2;
		if (thickness == 8) p[8] = z2;
	}
	uint32_t n = 0;
	for (int i = 0; i < 9; i++) n |= p[i] << i;
	return n;
}

static uint32_t GcnAddrMicro(const GcnTiling* t, uint32_t x, uint32_t y, uint32_t slice, uint32_t pitch,
                             uint32_t height, uint32_t thickness) {
	const uint32_t bpp = t->bits, ns = t->samples;
	const uint32_t micro_tile_bytes = 64u * thickness * bpp * ns / 8u;
	const uint32_t slice_bytes = (pitch * height * thickness * bpp * ns + 7u) / 8u;
	const uint32_t slice_offset = (slice / thickness) * slice_bytes;
	const uint32_t micro_tile_offset = ((y / 8u) * (pitch / 8u) + x / 8u) * micro_tile_bytes;
	const uint32_t pixel_index = GcnPixelIndex(t, x, y, slice, thickness);
	const uint32_t pixel_offset = t->micro == GCN_DEPTH_MICRO ? pixel_index * bpp * ns : pixel_index * bpp;
	return slice_offset + micro_tile_offset + pixel_offset / 8u; // sample 0
}

static uint32_t GcnPipe(const GcnTiling* t, uint32_t x, uint32_t y, uint32_t slice, uint32_t num_pipes) {
	const uint32_t tx = x / 8u, ty = y / 8u;
	const uint32_t x3 = GCN_BIT(tx, 0), x4 = GCN_BIT(tx, 1), x5 = GCN_BIT(tx, 2);
	const uint32_t y3 = GCN_BIT(ty, 0), y4 = GCN_BIT(ty, 1), y5 = GCN_BIT(ty, 2);
	uint32_t p0 = 0, p1 = 0, p2 = 0;
	if (t->pipe == GCN_P2) {
		p0 = x3 ^ y3;
	} else if (t->pipe == GCN_P8_32x32_8x16) {
		p0 = x4 ^ y3 ^ x5;
		p1 = x3 ^ y4;
		p2 = x5 ^ y5;
	} else if (t->pipe == GCN_P8_32x32_16x16) {
		p0 = x3 ^ y3 ^ x4;
		p1 = x4 ^ y4;
		p2 = x5 ^ y5;
	}
	uint32_t pipe = p0 | p1 << 1 | p2 << 2, swz = 0;
	if (t->array == GCN_ARRAY_3D_TILED_THIN1 || t->array == GCN_ARRAY_3D_TILED_THICK ||
	    t->array == GCN_ARRAY_3D_TILED_XTHICK) {
		const uint32_t half = num_pipes / 2u - 1u;
		swz += (half > 1u ? half : 1u) * (slice / t->thick);
	}
	swz &= num_pipes - 1u;
	return pipe ^ swz;
}

static uint32_t GcnBank(const GcnTiling* t, uint32_t x, uint32_t y, uint32_t slice, uint32_t tile_split_slice,
                        uint32_t num_pipes) {
	const uint32_t tx = x / 8u / (t->bw * num_pipes), ty = y / 8u / t->bh;
	const uint32_t x3 = GCN_BIT(tx, 0), x4 = GCN_BIT(tx, 1), x5 = GCN_BIT(tx, 2), x6 = GCN_BIT(tx, 3);
	const uint32_t y3 = GCN_BIT(ty, 0), y4 = GCN_BIT(ty, 1), y5 = GCN_BIT(ty, 2), y6 = GCN_BIT(ty, 3);
	uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
	if (t->banks == 16) {
		b0 = x3 ^ y6; b1 = x4 ^ y5 ^ y6; b2 = x5 ^ y4; b3 = x6 ^ y3;
	} else if (t->banks == 8) {
		b0 = x3 ^ y5; b1 = x4 ^ y4 ^ y5; b2 = x5 ^ y3;
	} else if (t->banks == 4) {
		b0 = x3 ^ y4; b1 = x4 ^ y3;
	} else if (t->banks == 2) {
		b0 = x3 ^ y3;
	}
	uint32_t bank = b0 | b1 << 1 | b2 << 2 | b3 << 3, slice_rot = 0, split_rot = 0;
	const uint32_t a = t->array;
	if (a == GCN_ARRAY_2D_TILED_THIN1 || a == GCN_ARRAY_2D_TILED_THICK || a == GCN_ARRAY_2D_TILED_XTHICK) {
		slice_rot = (t->banks / 2u - 1u) * (slice / t->thick);
	} else if (a == GCN_ARRAY_3D_TILED_THIN1 || a == GCN_ARRAY_3D_TILED_THICK || a == GCN_ARRAY_3D_TILED_XTHICK) {
		const uint32_t half = num_pipes / 2u - 1u;
		slice_rot = (half > 1u ? half : 1u) * (slice / t->thick) / num_pipes;
	}
	if (a == GCN_ARRAY_2D_TILED_THIN1 || a == GCN_ARRAY_3D_TILED_THIN1 || a == GCN_ARRAY_PRT_2D_TILED_THIN1 ||
	    a == GCN_ARRAY_PRT_3D_TILED_THIN1) {
		split_rot = (t->banks / 2u + 1u) * tile_split_slice;
	}
	bank ^= t->swizzle + slice_rot;
	bank ^= split_rot;
	return bank & (t->banks - 1u);
}

static uint32_t GcnAddrMacro(const GcnTiling* t, uint32_t x, uint32_t y, uint32_t slice, uint32_t pitch,
                             uint32_t height) {
	const uint32_t num_pipes = t->pipe == GCN_P2 ? 2u : 8u, pipe_bits = t->pipe == GCN_P2 ? 1u : 3u;
	uint32_t bank_bits = 0;
	while ((1u << bank_bits) < t->banks) bank_bits++;
	const uint32_t bpp = t->bits, ns = t->samples;
	const uint32_t micro_bytes_full = 64u * t->thick * bpp * ns / 8u;
	const uint32_t pixel_index = GcnPixelIndex(t, x, y, slice, t->thick);
	const uint32_t pixel_offset = t->micro == GCN_DEPTH_MICRO ? pixel_index * bpp * ns : pixel_index * bpp;
	uint32_t element_offset = pixel_offset / 8u;

	uint32_t micro_tile_bytes = micro_bytes_full, slices_per_tile = 1, tile_split_slice = 0;
	if (micro_bytes_full > t->split && t->thick == 1) {
		slices_per_tile = micro_bytes_full / t->split;
		tile_split_slice = element_offset / t->split;
		element_offset %= t->split;
		micro_tile_bytes = t->split;
	}
	const uint32_t mt_pitch = (8u * t->bw * num_pipes) * t->aspect;
	const uint32_t mt_height = (8u * t->bh * t->banks) / t->aspect;
	const uint32_t mt_bytes = micro_tile_bytes * (mt_pitch / 8u) * (mt_height / 8u) / (num_pipes * t->banks);
	const uint32_t mt_per_row = pitch / mt_pitch;
	const uint32_t mt_offset = ((y / mt_height) * mt_per_row + x / mt_pitch) * mt_bytes;
	const uint32_t slice_bytes = mt_per_row * (height / mt_height) * mt_bytes;
	const uint32_t slice_offset = slice_bytes * (tile_split_slice + slices_per_tile * (slice / t->thick));
	const uint32_t tile_row = (y / 8u) % t->bh;
	const uint32_t tile_col = ((x / 8u) / num_pipes) % t->bw;
	const uint32_t tile_offset = (tile_row * t->bw + tile_col) * micro_tile_bytes;
	const uint32_t total = slice_offset + mt_offset + element_offset + tile_offset;

	const uint32_t a = t->array;
	if (a == GCN_ARRAY_PRT_TILED_THIN1 || a == GCN_ARRAY_PRT_TILED_THICK || a == GCN_ARRAY_PRT_2D_TILED_THIN1 ||
	    a == GCN_ARRAY_PRT_2D_TILED_THICK || a == GCN_ARRAY_PRT_3D_TILED_THIN1 || a == GCN_ARRAY_PRT_3D_TILED_THICK) {
		x %= mt_pitch;
		y %= mt_height;
	}
	const uint32_t pipe = GcnPipe(t, x, y, slice, num_pipes);
	const uint32_t bank = GcnBank(t, x, y, slice, tile_split_slice, num_pipes);
	return (total & 0xffu) | pipe << 8 | bank << (8 + pipe_bits) | (total >> 8) << (8 + pipe_bits + bank_bits);
}

// Byte offset in the tiled surface of texel (x, y, slice) of a mip, relative to the surface base.
// `pitch`/`height` are explicit so block-compressed callers can pass the divided geometry without
// copying the whole tiling table per texel.
static uint32_t GcnTiledOffsetSpan(const GcnTiling* t, uint32_t mip, uint32_t x, uint32_t y,
                                   uint32_t slice, uint32_t pitch, uint32_t height) {
	uint32_t off = t->mip_offset[mip];
	if (t->macro && !(t->micro_mips & (1u << mip))) {
		off += GcnAddrMacro(t, x, y, slice, pitch, height);
	} else {
		const uint32_t thick = t->macro ? (t->thick < 4u ? t->thick : 4u) : t->thick;
		off += GcnAddrMicro(t, x, y, slice, pitch, height, thick);
	}
	return off;
}

static uint32_t GcnTiledOffset(const GcnTiling* t, uint32_t mip, uint32_t x, uint32_t y, uint32_t slice) {
	return GcnTiledOffsetSpan(t, mip, x, y, slice, t->mip_pitch[mip], t->mip_height[mip]);
}

// Parses ps4_shc's "tiling B key value ... mip size pitch height offset ..." line (TilingDesc).
// Returns NULL, or what is wrong with the line. *binding gets B.
static const char* GcnParseTiling(const char* line, int* binding, GcnTiling* t) {
	char buf[4096], *save = NULL;
	if (strlen(line) >= sizeof(buf)) return "tiling line too long";
	strcpy(buf, line);
	memset(t, 0, sizeof(*t));
	if (!strtok_r(buf, " \n", &save)) return "empty tiling line";
	const char* b = strtok_r(NULL, " \n", &save);
	if (!b) return "tiling line without a binding";
	*binding = (int)strtol(b, NULL, 0);
	struct { const char* k; uint32_t* v; } keys[] = {
		{"tile", &t->tile}, {"array", &t->array}, {"bits", &t->bits}, {"samples", &t->samples},
		{"block", &t->block}, {"micro", &t->micro}, {"thick", &t->thick}, {"macro", &t->macro},
		{"pipe", &t->pipe}, {"bw", &t->bw}, {"bh", &t->bh}, {"banks", &t->banks}, {"split", &t->split},
		{"aspect", &t->aspect}, {"swizzle", &t->swizzle}, {"micro_mips", &t->micro_mips}, {"size", &t->size},
		{"width", &t->width}, {"height", &t->height}, {"depth", &t->depth}, {"layers", &t->layers},
		{"levels", &t->levels}};
	uint32_t mips = 0;
	for (char* k = strtok_r(NULL, " \n", &save); k; k = strtok_r(NULL, " \n", &save)) {
		if (strcmp(k, "unsupported") == 0) return "surface layout not supported by ps4_shc";
		if (strcmp(k, "mip") == 0) {
			if (mips >= 16) return "too many mips";
			uint32_t* dst[4] = {&t->mip_size[mips], &t->mip_pitch[mips], &t->mip_height[mips], &t->mip_offset[mips]};
			for (int i = 0; i < 4; i++) {
				const char* v = strtok_r(NULL, " \n", &save);
				if (!v) return "short mip entry";
				*dst[i] = (uint32_t)strtoul(v, NULL, 0);
			}
			mips++;
			continue;
		}
		const char* v = strtok_r(NULL, " \n", &save);
		if (!v) return "key without value";
		for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++)
			if (strcmp(k, keys[i].k) == 0) *keys[i].v = (uint32_t)strtoul(v, NULL, 0);
	}
	if (mips != t->levels || !t->bits || !t->samples || !t->thick) return "incomplete tiling line";
	return NULL;
}

// Size of mip `mip` in elements (4x4 blocks for BCn): the hardware's max(1, size >> mip), then
// rounded up to whole blocks. depth: the volume depth (3D, halves per mip), 1 (2D), or 0 for an array or cube
// map: then *ed is the number of layers (t->layers: 6 per cube for a cube map), the same in every mip.
static inline void GcnMipElems(const GcnTiling* t, uint32_t mip, uint32_t depth, uint32_t* ew, uint32_t* eh, uint32_t* ed) {
	const uint32_t b  = t->block ? 4u : 1u;
	const uint32_t mw = t->width >> mip ? t->width >> mip : 1u, mh = t->height >> mip ? t->height >> mip : 1u;
	*ew = (mw + b - 1) / b;
	*eh = (mh + b - 1) / b;
	*ed = depth ? (depth >> mip ? depth >> mip : 1u) : (t->layers ? t->layers : 1u);
}

// Byte offset of element (x, y, z) of mip `mip` (elements: 4x4 blocks for BCn) in a guest surface, GCN
// tiled or linear when `linear`. For BCn, shadPS4 detiles in blocks: the mip pitch and height divided by 4
// (rounded up), the offsets as computed.
static inline uint64_t GcnElemOffset(const GcnTiling* t, int linear, uint32_t mip, uint32_t x, uint32_t y,
                                     uint32_t z) {
	uint32_t pitch = t->mip_pitch[mip], height = t->mip_height[mip];
	if (t->block) {
		pitch  = (pitch + 3) / 4 ? (pitch + 3) / 4 : 1;
		height = (height + 3) / 4 ? (height + 3) / 4 : 1;
	}
	if (linear)
		return t->mip_offset[mip] + (((uint64_t)z * height + y) * pitch + x) * (t->bits / 8);
	return GcnTiledOffsetSpan(t, mip, x, y, z, pitch, height);
}

// Copies mip `mip` of a guest surface (GCN tiled, or linear when `linear`) to dst, packed: slice, row,
// element (GcnMipElems). Returns NULL or what is wrong.
static inline void GcnCopyElem(uint8_t* dst, const uint8_t* src, uint32_t bpe) {
	switch (bpe) {
	case 1: *dst = *src; break;
	case 2: memcpy(dst, src, 2); break;
	case 4: memcpy(dst, src, 4); break;
	case 8: memcpy(dst, src, 8); break;
	case 16: memcpy(dst, src, 16); break;
	default: memcpy(dst, src, bpe); break;
	}
}

static inline const char* GcnGatherMipStridedRows(const GcnTiling* t, int linear, uint32_t mip, uint32_t depth,
                                                  const uint8_t* src, uint8_t* dst, uint32_t dst_pitch_elems,
                                                  size_t dst_slice_bytes, uint32_t y_begin, uint32_t y_end) {
	if (mip >= t->levels || t->bits % 8) return "bad mip or element size";
	const uint32_t bpe = t->bits / 8, b = t->block ? 4u : 1u;
	uint32_t       ew, eh, ed;
	GcnMipElems(t, mip, depth, &ew, &eh, &ed);
	if (ew > (t->mip_pitch[mip] + b - 1) / b || eh > (t->mip_height[mip] + b - 1) / b)
		return "mip larger than its pitch or height";
	if (dst_pitch_elems < ew) return "destination pitch smaller than mip width";
	uint32_t pitch = t->mip_pitch[mip], height = t->mip_height[mip];
	if (t->block) {
		pitch  = (pitch + 3) / 4 ? (pitch + 3) / 4 : 1;
		height = (height + 3) / 4 ? (height + 3) / 4 : 1;
	}
	const uint64_t mip_off = t->mip_offset[mip];
	const uint32_t yb = y_begin < eh ? y_begin : eh;
	const uint32_t ye = y_end > eh ? eh : y_end;
	if (linear) {
		const uint64_t slice_elems = (uint64_t)pitch * height;
		for (uint32_t z = 0; z < ed; z++) {
			const uint64_t zoff = mip_off + z * slice_elems * bpe;
			uint8_t* dslice = dst + (size_t)z * dst_slice_bytes;
			for (uint32_t y = yb; y < ye; y++) {
				const uint64_t yoff = zoff + (uint64_t)y * pitch * bpe;
				uint8_t* drow = dslice + (size_t)y * dst_pitch_elems * bpe;
				for (uint32_t x = 0; x < ew; x++) {
					const uint64_t off = yoff + (uint64_t)x * bpe;
					if (off + bpe > t->size) return "element outside the surface";
					GcnCopyElem(drow + (size_t)x * bpe, src + off, bpe);
				}
			}
		}
		return NULL;
	}
	const bool macro_mip = t->macro && !(t->micro_mips & (1u << mip));
	if (t->samples == 1 && t->thick == 1 && t->micro != GCN_ROTATED_MICRO) {
		const uint32_t micro_bytes_full = 8u * t->bits;
		int fast_mode = 0; // 1: macro micro tile, 2: macro split micro tile, 3: micro tile
		uint32_t pix_e[64] = {0}, pix_off[64] = {0};
		uint8_t pix_slice[64] = {0}, split_x[16] = {0}, split_y[16] = {0};
		uint32_t slices_per_tile = 1;
		uint32_t shift = 0;
		if (!macro_mip) {
			fast_mode = 3;
		} else if (micro_bytes_full <= t->split) {
			fast_mode = 1;
			const uint32_t pipe_bits = t->pipe == GCN_P2 ? 1u : 3u;
			uint32_t bank_bits = 0;
			while ((1u << bank_bits) < t->banks) bank_bits++;
			shift = 8u + pipe_bits + bank_bits;
		} else if (t->split && t->split <= 128 && 256u % t->split == 0 &&
		           micro_bytes_full % t->split == 0) {
			slices_per_tile = micro_bytes_full / t->split;
			if (slices_per_tile <= 16) {
				fast_mode = 2;
				for (uint32_t s = 0; s < slices_per_tile; s++) {
					const uint32_t target = s * t->split * 8u / t->bits;
					bool found = false;
					for (uint32_t py = 0; py < 8 && !found; py++)
						for (uint32_t px = 0; px < 8; px++)
							if (GcnPixelIndex(t, px, py, 0, 1) == target) {
								split_x[s] = (uint8_t)px;
								split_y[s] = (uint8_t)py;
								found = true;
								break;
							}
					if (!found) fast_mode = 0;
				}
			}
		}
		if (fast_mode) {
			// Walk 8x8 micro tiles: the swizzle prefix (slice/macro tile/pipe/bank) is constant for a
			// tile, so only one full address computation is needed per 64 texels. Split micro tiles
			// (e.g. depth micro tiles) need one prefix per tile slice.
			for (uint32_t py = 0; py < 8; py++)
				for (uint32_t px = 0; px < 8; px++) {
					const uint32_t pos = py * 8 + px;
					const uint32_t e = (GcnPixelIndex(t, px, py, 0, 1) * t->bits) / 8;
					pix_e[pos] = e;
					if (fast_mode == 2) {
						pix_slice[pos] = (uint8_t)(e / t->split);
						pix_off[pos] = e % t->split;
					}
				}
#define GCN_GATHER_FAST_LOOP(COPY) \
			for (uint32_t z = 0; z < ed; z++) { \
				uint8_t* dslice = dst + (size_t)z * dst_slice_bytes; \
				for (uint32_t y0 = yb; y0 < ye; y0 += 8) { \
					const uint32_t ymax = y0 + 8 < ye ? y0 + 8 : ye; \
					for (uint32_t x0 = 0; x0 < ew; x0 += 8) { \
						const uint32_t xmax = x0 + 8 < ew ? x0 + 8 : ew; \
						uint64_t origin = 0, origins[16]; \
						if (fast_mode == 2) { \
							for (uint32_t s = 0; s < slices_per_tile; s++) \
								origins[s] = GcnTiledOffsetSpan(t, mip, x0 + split_x[s], y0 + split_y[s], z, \
								                                pitch, height); \
						} else { \
							origin = GcnTiledOffsetSpan(t, mip, x0, y0, z, pitch, height); \
						} \
						for (uint32_t y = y0; y < ymax; y++) { \
							uint8_t* drow = dslice + ((size_t)y * dst_pitch_elems + x0) * bpe; \
							for (uint32_t x = x0; x < xmax; x++, drow += bpe) { \
								const uint32_t pos = (y - y0) * 8 + (x - x0); \
								uint64_t off; \
								if (fast_mode == 1) { \
									const uint32_t e = pix_e[pos]; \
									off = origin + (e & 0xffu) + ((uint64_t)(e >> 8) << shift); \
								} else if (fast_mode == 2) { \
									off = origins[pix_slice[pos]] + pix_off[pos]; \
								} else { \
									off = origin + pix_e[pos]; \
								} \
								if (off + bpe > t->size) return "element outside the surface"; \
								COPY(drow, src + off); \
							} \
						} \
					} \
				} \
			}
			if (bpe == 4) {
#define GCN_CP4(d, s) do { uint32_t _v; memcpy(&_v, (s), 4); memcpy((d), &_v, 4); } while (0)
				GCN_GATHER_FAST_LOOP(GCN_CP4)
#undef GCN_CP4
			} else if (bpe == 8) {
#define GCN_CP8(d, s) do { uint64_t _v; memcpy(&_v, (s), 8); memcpy((d), &_v, 8); } while (0)
				GCN_GATHER_FAST_LOOP(GCN_CP8)
#undef GCN_CP8
			} else {
#define GCN_CPG(d, s) GcnCopyElem((d), (s), bpe)
				GCN_GATHER_FAST_LOOP(GCN_CPG)
#undef GCN_CPG
			}
#undef GCN_GATHER_FAST_LOOP
			return NULL;
		}
	}
	for (uint32_t z = 0; z < ed; z++) {
		uint8_t* dslice = dst + (size_t)z * dst_slice_bytes;
		for (uint32_t y = yb; y < ye; y++) {
			uint8_t* drow = dslice + (size_t)y * dst_pitch_elems * bpe;
			for (uint32_t x = 0; x < ew; x++) {
				const uint64_t off = GcnTiledOffsetSpan(t, mip, x, y, z, pitch, height);
				if (off + bpe > t->size) return "element outside the surface";
				GcnCopyElem(drow + (size_t)x * bpe, src + off, bpe);
			}
		}
	}
	return NULL;
}

static inline const char* GcnGatherMipStrided(const GcnTiling* t, int linear, uint32_t mip, uint32_t depth,
                                              const uint8_t* src, uint8_t* dst, uint32_t dst_pitch_elems,
                                              size_t dst_slice_bytes) {
	return GcnGatherMipStridedRows(t, linear, mip, depth, src, dst, dst_pitch_elems, dst_slice_bytes, 0,
	                               ~(uint32_t)0);
}

// Inverse of GcnGatherMipStrided: copy packed linear elements back into a GCN tiled surface mip/level.
// Uses the same 8x8 micro-tile fast path (one/two full address computations per 64 texels); returns NULL or
// what is wrong. `src_pitch_elems` is the linear row pitch in elements, `src_slice_bytes` the linear slice
// stride (adjacent z slices), `dst` the tiled surface base whose size is `t->size`.
static inline const char* GcnScatterMipStridedRange(const GcnTiling* t, uint32_t mip, uint32_t depth,
                                                    const uint8_t* src, uint32_t src_pitch_elems,
                                                    size_t src_slice_bytes, uint8_t* dst, uint32_t y_begin,
                                                    uint32_t y_end) {
	if (mip >= t->levels || t->bits % 8) return "bad mip or element size";
	const uint32_t bpe = t->bits / 8, b = t->block ? 4u : 1u;
	uint32_t       ew, eh, ed;
	GcnMipElems(t, mip, depth, &ew, &eh, &ed);
	if (ew > (t->mip_pitch[mip] + b - 1) / b || eh > (t->mip_height[mip] + b - 1) / b)
		return "mip larger than its pitch or height";
	if (src_pitch_elems < ew) return "source pitch smaller than mip width";
	uint32_t pitch = t->mip_pitch[mip], height = t->mip_height[mip];
	if (t->block) {
		pitch  = (pitch + 3) / 4 ? (pitch + 3) / 4 : 1;
		height = (height + 3) / 4 ? (height + 3) / 4 : 1;
	}
	const bool macro_mip = t->macro && !(t->micro_mips & (1u << mip));
	const uint32_t yb = y_begin < eh ? y_begin : eh;
	const uint32_t ye = y_end > eh ? eh : y_end;
	if (t->samples == 1 && t->thick == 1 && t->micro != GCN_ROTATED_MICRO) {
		const uint32_t micro_bytes_full = 8u * t->bits;
		int fast_mode = 0; // 1: macro micro tile, 2: macro split micro tile, 3: micro tile
		uint32_t pix_e[64] = {0}, pix_off[64] = {0};
		uint8_t pix_slice[64] = {0}, split_x[16] = {0}, split_y[16] = {0};
		uint32_t slices_per_tile = 1;
		uint32_t shift = 0;
		if (!macro_mip) {
			fast_mode = 3;
		} else if (micro_bytes_full <= t->split) {
			fast_mode = 1;
			const uint32_t pipe_bits = t->pipe == GCN_P2 ? 1u : 3u;
			uint32_t bank_bits = 0;
			while ((1u << bank_bits) < t->banks) bank_bits++;
			shift = 8u + pipe_bits + bank_bits;
		} else if (t->split && t->split <= 128 && 256u % t->split == 0 &&
		           micro_bytes_full % t->split == 0) {
			slices_per_tile = micro_bytes_full / t->split;
			if (slices_per_tile <= 16) {
				fast_mode = 2;
				for (uint32_t s = 0; s < slices_per_tile; s++) {
					const uint32_t target = s * t->split * 8u / t->bits;
					bool found = false;
					for (uint32_t py = 0; py < 8 && !found; py++)
						for (uint32_t px = 0; px < 8; px++)
							if (GcnPixelIndex(t, px, py, 0, 1) == target) {
								split_x[s] = (uint8_t)px;
								split_y[s] = (uint8_t)py;
								found = true;
								break;
							}
					if (!found) fast_mode = 0;
				}
			}
		}
		if (fast_mode) {
			for (uint32_t py = 0; py < 8; py++)
				for (uint32_t px = 0; px < 8; px++) {
					const uint32_t pos = py * 8 + px;
					const uint32_t e = (GcnPixelIndex(t, px, py, 0, 1) * t->bits) / 8;
					pix_e[pos] = e;
					if (fast_mode == 2) {
						pix_slice[pos] = (uint8_t)(e / t->split);
						pix_off[pos] = e % t->split;
					}
				}
			for (uint32_t z = 0; z < ed; z++) {
				const uint8_t* sslice = src + (size_t)z * src_slice_bytes;
				for (uint32_t y0 = yb; y0 < ye; y0 += 8) {
					const uint32_t ymax = y0 + 8 < ye ? y0 + 8 : ye;
					for (uint32_t x0 = 0; x0 < ew; x0 += 8) {
						const uint32_t xmax = x0 + 8 < ew ? x0 + 8 : ew;
						uint64_t origin = 0, origins[16];
						if (fast_mode == 2) {
							for (uint32_t s = 0; s < slices_per_tile; s++)
								origins[s] = GcnTiledOffsetSpan(t, mip, x0 + split_x[s], y0 + split_y[s], z,
								                                pitch, height);
						} else {
							origin = GcnTiledOffsetSpan(t, mip, x0, y0, z, pitch, height);
						}
						for (uint32_t y = y0; y < ymax; y++) {
							const uint8_t* srow = sslice + ((size_t)y * src_pitch_elems + x0) * bpe;
							for (uint32_t x = x0; x < xmax; x++, srow += bpe) {
								const uint32_t pos = (y - y0) * 8 + (x - x0);
								uint64_t off;
								if (fast_mode == 1) {
									const uint32_t e = pix_e[pos];
									off = origin + (e & 0xffu) + ((uint64_t)(e >> 8) << shift);
								} else if (fast_mode == 2) {
									off = origins[pix_slice[pos]] + pix_off[pos];
								} else {
									off = origin + pix_e[pos];
								}
								if (off + bpe > t->size) return "element outside the surface";
								GcnCopyElem(dst + off, srow, bpe);
							}
						}
					}
				}
			}
			return NULL;
		}
	}
	for (uint32_t z = 0; z < ed; z++) {
		const uint8_t* sslice = src + (size_t)z * src_slice_bytes;
		for (uint32_t y = yb; y < ye; y++) {
			const uint8_t* srow = sslice + (size_t)y * src_pitch_elems * bpe;
			for (uint32_t x = 0; x < ew; x++, srow += bpe) {
				const uint64_t off = GcnTiledOffsetSpan(t, mip, x, y, z, pitch, height);
				if (off + bpe > t->size) return "element outside the surface";
				GcnCopyElem(dst + off, srow, bpe);
			}
		}
	}
	return NULL;
}

static inline const char* GcnScatterMipStrided(const GcnTiling* t, uint32_t mip, uint32_t depth,
                                               const uint8_t* src, uint32_t src_pitch_elems,
                                               size_t src_slice_bytes, uint8_t* dst) {
	return GcnScatterMipStridedRange(t, mip, depth, src, src_pitch_elems, src_slice_bytes, dst, 0, ~(uint32_t)0);
}

static inline const char* GcnGatherMip(const GcnTiling* t, int linear, uint32_t mip, uint32_t depth,
                                       const uint8_t* src, uint8_t* dst) {
	if (mip >= t->levels || t->bits % 8) return "bad mip or element size";
	uint32_t ew, eh, ed;
	GcnMipElems(t, mip, depth, &ew, &eh, &ed);
	const size_t bpe = (size_t)(t->bits / 8);
	return GcnGatherMipStrided(t, linear, mip, depth, src, dst, ew, (size_t)ew * eh * bpe);
}

// Bytes of all mips packed as GcnGatherMip writes them, mip after mip.
static inline uint64_t GcnPackedSize(const GcnTiling* t, uint32_t depth) {
	uint64_t n = 0;
	for (uint32_t m = 0; m < t->levels; m++) {
		uint32_t ew, eh, ed;
		GcnMipElems(t, m, depth, &ew, &eh, &ed);
		n += (uint64_t)ew * eh * ed * (t->bits / 8);
	}
	return n;
}
