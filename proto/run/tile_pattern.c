// SPDX-License-Identifier: GPL-2.0-or-later
//
// Writes a test pattern into a PS4 image in its own (tiled) layout, for replays whose captured texture
// holds no data: images the game's GPU drew live in shadPS4's texture cache, not in guest memory, so the
// capture of that memory is zeros. The reference (ps4_shc draw) and the native draw (ps4_draw) both
// read the patterned file and detile it with the same code; the pattern only makes the result worth
// comparing (a gradient and a checkerboard instead of black).
//
//   tile_pattern STAGE.meta BINDING IN.bin OUT.bin [OFFSET]
//
// BINDING is the image's binding in ps4_shc's .meta (its "binding ... type image ... sharp" and
// "tiling" lines); IN.bin is a captured memory region holding the image at OFFSET (default 0), OUT.bin the
// same region with the pattern there. 2D images get a gradient and a checkerboard; a 3D RGBA32F image (a
// colour LUT) the identity LUT. Every mip is patterned (the checkerboard flips from one mip to the next, so a
// wrong mip shows); block-compressed (BC1-7) images get valid blocks with endpoints from the gradient and
// varying indices.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gcn_tiling.h"

static void Die(const char* msg) {
	fprintf(stderr, "tile_pattern: %s\n", msg);
	exit(1);
}

static uint16_t Half(float f) { // finite, non-negative values below 2
	if (f <= 0.0f) return 0;
	uint32_t u;
	memcpy(&u, &f, 4);
	const int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
	if (e <= 0) return 0;
	return (uint16_t)(e << 10 | ((u >> 13) & 0x3ff));
}

// An unsigned small float (5-bit exponent, MBITS mantissa; 10_11_11's channels), truncated: finite,
// non-negative values below 2.
static uint32_t SmallFloat(float f, int mbits) {
	if (f <= 0.0f) return 0;
	uint32_t u;
	memcpy(&u, &f, 4);
	const int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
	if (e <= 0) return 0;
	return (uint32_t)e << mbits | ((u >> (23 - mbits)) & ((1u << mbits) - 1));
}

static uint64_t Mix(uint64_t v) { // splitmix64's finaliser
	v ^= v >> 30;
	v *= 0xbf58476d1ce4e5b9ull;
	v ^= v >> 27;
	v *= 0x94d049bb133111ebull;
	return v ^ (v >> 31);
}

static uint16_t Rgb565(float r, float g, float b) {
	return (uint16_t)((uint32_t)(r * 31.0f + 0.5f) << 11 | (uint32_t)(g * 63.0f + 0.5f) << 5 | (uint32_t)(b * 31.0f + 0.5f));
}

// A BC1 colour block (8 bytes): endpoints from the gradient, 2-bit indices from h.
static void Bc1(uint8_t* o, float r, float g, float b, uint64_t h) {
	uint16_t c0 = Rgb565(r, g, b), c1 = Rgb565(r * 0.5f, g * 0.5f, 1.0f - b);
	if (c0 == c1) c1 ^= 0x0841;
	if (c0 < c1) { const uint16_t x = c0; c0 = c1; c1 = x; } // c0 > c1: the four-colour mode
	memcpy(o, &c0, 2);
	memcpy(o + 2, &c1, 2);
	const uint32_t idx = (uint32_t)h;
	memcpy(o + 4, &idx, 4);
}

// A BC4 channel block (8 bytes): endpoints a and b, 3-bit indices from h.
static void Bc4(uint8_t* o, float a, float b, uint64_t h) {
	o[0] = (uint8_t)(a * 255.0f + 0.5f);
	o[1] = (uint8_t)(b * 255.0f + 0.5f);
	for (int i = 0; i < 6; i++) o[2 + i] = (uint8_t)(h >> (8 * i));
}

int main(int argc, char** argv) {
	if (argc != 5 && argc != 6) Die("usage: tile_pattern STAGE.meta BINDING IN.bin OUT.bin [OFFSET]");
	const int want = atoi(argv[2]);
	FILE* mf = fopen(argv[1], "r");
	if (!mf) Die("cannot read the meta");
	static char line[8192];
	uint32_t t[8] = {0};
	bool have_sharp = false, have_tiling = false;
	GcnTiling tl;
	while (fgets(line, sizeof(line), mf)) {
		int b;
		if (sscanf(line, "binding %d type image", &b) == 1 && b == want) {
			const char* s = strstr(line, " sharp ");
			if (!s || sscanf(s, " sharp %x %x %x %x %x %x %x %x", &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6],
			                 &t[7]) != 8)
				Die("image line without its T#");
			have_sharp = true;
		} else if (sscanf(line, "tiling %d", &b) == 1 && b == want) {
			const char* why = GcnParseTiling(line, &b, &tl);
			if (why) Die(why);
			have_tiling = true;
		}
	}
	fclose(mf);
	if (!have_sharp || !have_tiling) Die("no image with that binding in the meta");
	const uint32_t dfmt = (t[1] >> 20) & 0x3f, nfmt = (t[1] >> 26) & 0xf, tiling = (t[3] >> 20) & 0x1f;
	const uint32_t type = (t[3] >> 28) & 0xfu;
	const bool half4 = dfmt == 12 && nfmt == 7, rgba8 = dfmt == 10 && (nfmt == 0 || nfmt == 9);
	const bool f32 = dfmt == 4 && nfmt == 7;     // e.g. a shadow map sampled as a texture
	const bool f32x4 = dfmt == 14 && nfmt == 7;  // e.g. a colour-grading 3D LUT
	const bool half2 = dfmt == 5 && nfmt == 7, r8 = dfmt == 1 && nfmt == 0, r16 = dfmt == 2 && nfmt == 0;
	const bool f11 = dfmt == 6 && nfmt == 7;     // 10_11_11 FLOAT: R11 G11 B10 (bits 0-10, 11-21, 22-31)
	const bool bc  = dfmt >= 35 && dfmt <= 41;   // BC1..BC7
	if (!half4 && !rgba8 && !f32 && !f32x4 && !half2 && !r8 && !r16 && !f11 && !bc)
		Die("only 16_16_16_16 / 16_16 / 32 / 32_32_32_32 / 10_11_11 FLOAT, 8_8_8_8 UNORM/SRGB, 8 / 16 UNORM and BC1-7 "
		    "images so far");
	if (type != 9 && type != 10 && type != 11 && type != 12 && type != 13)
		Die("only 2D, 3D, cube, 1D-array and 2D-array images");
	if (tl.samples != 1 || !tl.levels || (bc != !!tl.block)) Die("MSAA image, or block flag and format disagree");
	// Arrays and cubes pass depth 0 to GcnMipElems so every layer is patterned (ed = tl.layers).
	const uint32_t bpe = tl.bits / 8, w = tl.width, h = tl.height,
	               d = type == 10 ? tl.depth : (type == 11 || type == 12 || type == 13) ? 0 : 1;
	const int      linear = tiling == 8 || tiling == 31;
	const long     at  = argc == 6 ? atol(argv[5]) : 0;

	FILE* in = fopen(argv[3], "rb");
	if (!in) Die("cannot read IN.bin");
	fseek(in, 0, SEEK_END);
	const long fsize = ftell(in);
	fseek(in, 0, SEEK_SET);
	if (at < 0 || fsize < at || (uint64_t)(fsize - at) < tl.size) Die("IN.bin is smaller than OFFSET + the image");
	uint8_t* file = malloc((size_t)fsize);
	if (!file || fread(file, 1, (size_t)fsize, in) != (size_t)fsize) Die("cannot read IN.bin");
	fclose(in);
	uint8_t* img = file + at;
	for (uint32_t m = 0; m < tl.levels; m++) {
		uint32_t ew, eh, ed;
		GcnMipElems(&tl, m, d, &ew, &eh, &ed);
		for (uint32_t z = 0; z < ed; z++) {
			for (uint32_t y = 0; y < eh; y++) {
				for (uint32_t x = 0; x < ew; x++) {
					const float r = (float)x / (float)(ew > 1 ? ew - 1 : 1), g = (float)y / (float)(eh > 1 ? eh - 1 : 1);
					const uint32_t cs = bc ? 8u : 32u; // checker squares of 32 texels (8 blocks)
					const float b = ed > 1 ? (float)z / (float)(ed - 1)
					                       : (((x / cs) ^ (y / cs) ^ m) & 1) ? 0.75f : 0.25f;
					const uint64_t off = GcnElemOffset(&tl, linear, m, x, y, z);
					if (off + bpe > tl.size) Die("element outside the image");
					const uint64_t hsh = Mix((uint64_t)m << 48 ^ (uint64_t)z << 32 ^ (uint64_t)y << 16 ^ x);
					if (bc) {
						uint8_t* o = img + off;
						switch (dfmt) {
						case 35: Bc1(o, r, g, b, hsh); break;
						case 36: memset(o, 0xff, 8); Bc1(o + 8, r, g, b, hsh); break; // explicit alpha: opaque
						case 37: Bc4(o, 1.0f, 0.5f, hsh >> 8); Bc1(o + 8, r, g, b, hsh); break;
						case 38: Bc4(o, r, g, hsh); break;
						case 39: Bc4(o, r, b, hsh); Bc4(o + 8, g, 1.0f - b, Mix(hsh)); break;
						default: { // BC6H mode 11 (one region, 10-bit endpoints), BC7 mode 6: any other bits are valid
							const uint64_t lo = Mix(hsh), hi = Mix(lo);
							memcpy(o, &lo, 8);
							memcpy(o + 8, &hi, 8);
							if (dfmt == 40) o[0] = (uint8_t)((o[0] & ~0x1fu) | 0x03u);
							else o[0] = 0x40;
						}
						}
					} else if (f32x4) { // 3D: the identity colour LUT (texel x, y, z holds colour x, y, z)
						const float v[4] = {r, g, b, 1.0f};
						memcpy(img + off, v, 16);
					} else if (f32) { // a depth-like ramp in 0..1 with the checkerboard on top
						const float v = 0.4f * r + 0.4f * g + (b > 0.5f ? 0.2f : 0.0f);
						memcpy(img + off, &v, 4);
					} else if (half4) {
						const uint16_t v[4] = {Half(r), Half(g), Half(b), Half(1.0f)};
						memcpy(img + off, v, 8);
					} else if (half2) { // a cube map's faces differ in G
						const uint16_t v[2] = {Half(r), Half(type == 11 ? 0.5f * g + 0.5f * b : g)};
						memcpy(img + off, v, 4);
					} else if (f11) {
						const uint32_t v = SmallFloat(r, 6) | SmallFloat(g, 6) << 11 | SmallFloat(b, 5) << 22;
						memcpy(img + off, &v, 4);
					} else if (r16) { // a depth-like ramp, as for 32 FLOAT
						const uint16_t v = (uint16_t)((0.4f * r + 0.4f * g + (b > 0.5f ? 0.2f : 0.0f)) * 65535.0f + 0.5f);
						memcpy(img + off, &v, 2);
					} else if (r8) {
						img[off] = (uint8_t)(0.5f * (r + g) * 255.0f + 0.5f);
					} else {
						const uint8_t v[4] = {(uint8_t)(r * 255.0f + 0.5f), (uint8_t)(g * 255.0f + 0.5f),
						                      (uint8_t)(b * 255.0f + 0.5f), 255};
						memcpy(img + off, v, 4);
					}
				}
			}
		}
	}
	FILE* out = fopen(argv[4], "wb");
	if (!out || fwrite(file, 1, (size_t)fsize, out) != (size_t)fsize || fclose(out)) Die("cannot write OUT.bin");
	printf("tile_pattern: binding %d, %ux%ux%u, %u mips, %s, tile mode %u -> %s (%u bytes at offset %ld)\n", want, w,
	       h, d ? d : tl.layers, tl.levels,
	       bc ? "BC" : f32x4 ? "32_32_32_32 FLOAT" : f32 ? "32 FLOAT" : half4 ? "16_16_16_16 FLOAT"
	       : half2 ? "16_16 FLOAT" : f11 ? "10_11_11 FLOAT" : r8 ? "8 UNORM" : r16 ? "16 UNORM" : "8_8_8_8",
	       tiling, argv[4], tl.size, at);
	free(file);
	return 0;
}
