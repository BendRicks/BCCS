// SPDX-License-Identifier: GPL-2.0-or-later
//
// fg_test DLL SERVER LIB [OUTW OUTH [OUT.ppm]]: frame generation outside a game, on a made-up scene that moves evenly: is the picture
// between two frames what the scene looks like half-way, and what does it cost? A plane of noise and stripes goes 8 pixels (of 1080p)
// to the right a frame, a disc in front of it 6 down. Exit 0: the made picture is far nearer to the true one than either neighbour.
#include "fg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double Now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec / 1e9; }
enum { IW = 1920, IH = 1080 };
static float Lattice(int x, int y) { uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u; h = (h ^ h >> 13) * 1274126177u; return (float)((h ^ h >> 16) & 1023) / 1023; }
static float Noise(float x, float y) {
	const float fx = floorf(x), fy = floorf(y), u = x - fx, v = y - fy, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v);
	const int   i = (int)fx, j = (int)fy;
	return (Lattice(i, j) * (1 - a) + Lattice(i + 1, j) * a) * (1 - b) + (Lattice(i, j + 1) * (1 - a) + Lattice(i + 1, j + 1) * a) * b;
}
static bool Disc(float x, float y, float t) { const float dx = x - 900, dy = y - (300 + 6 * t); return dx * dx + dy * dy < 150 * 150; }
enum { TX = 200, TY = 640, TW = 600, TH = 60 }; // letters that stand still on the screen, strokes of 3 pixels
static uint32_t Colour(float x, float y, float t) { // at pixel X, Y of 1080p
	float r, g, b;
	if (x >= TX && x < TX + TW && y >= TY && y < TY + TH && fmodf(y - TY, 30) < 21 && fmodf(x - TX, 18) < 15 && Lattice((int)(x - TX) / 3 + 7000, (int)(y - TY) / 3 + 7000) > 0.45f) return 0xff40e0f0u;
	if (Disc(x, y, t)) { const float u = x - 900, v = y - (300 + 6 * t); r = 0.9f, g = 0.3f + 0.4f * Noise(u / 14, v / 14), b = 0.2f; }
	else { const float u = x - 8 * t; r = 0.2f + 0.5f * Noise(u / 24 + 100, y / 24), g = 0.2f + 0.4f * Noise(u / 9 + 300, y / 9), b = fmodf(u + 4000, 160) < 12 ? 0.9f : 0.3f; }
	return (uint32_t)(r * 255) | (uint32_t)(g * 255) << 8 | (uint32_t)(b * 255) << 16 | 255u << 24;
}
int main(int c, char** a) {
	if (c < 4) return fprintf(stderr, "see the head of fg_test.c\n"), 2;
	const uint32_t W = c > 5 ? (uint32_t)atoi(a[4]) : 3840, H = c > 5 ? (uint32_t)atoi(a[5]) : 2160, pitch = (W * 4 + 255) & ~255u, dp = IW * 4, frames = 14;
	const float s = (float)IW / (float)W;
	char err[512] = "";
	Bo   bc, bl, bm, bd, bv;
	const uint64_t size = (uint64_t)pitch * H;
	if (GpuOpen() || GpuMake(&bc, size, 0x700000000ull, GPU_GTT, true) || GpuMake(&bl, size, 0x740000000ull, GPU_GTT, true) || GpuMake(&bm, size, 0x710000000ull, GPU_GTT, true) || GpuMake(&bd, dp * IH, 0x720000000ull, GPU_GTT, true) || GpuMake(&bv, dp * IH, 0x730000000ull, GPU_GTT, true)) return 1;
	const double t0 = Now();
	Fg* f = fg_create(&(FgInfo){a[1], a[2], a[3], IW, IH, W, H, G_RGBA8, false}, err, sizeof err);
	if (!f) return fprintf(stderr, "fg_create: %s\n", err), 1;
	printf("version %s, start %.2f s\n", fg_version(f), Now() - t0);
	double sum = 0;
	for (uint32_t i = 0; i < frames; i++) {
		const Bo swap = bc;
		bc = bl, bl = swap;
		const float t = (float)i;
		for (uint32_t y = 0; y < H; y++) for (uint32_t x = 0; x < W; x++) ((uint32_t*)(bc.cpu + (size_t)y * pitch))[x] = Colour(((float)x + 0.5f) * s, ((float)y + 0.5f) * s, t);
		for (uint32_t y = 0; y < IH; y++) for (uint32_t x = 0; x < IW; x++) {
			const bool d = Disc((float)x + 0.5f, (float)y + 0.5f, t);
			((float*)(bd.cpu + (size_t)y * dp))[x] = d ? 0.9f : 0.99f;
			uint16_t* const v = (uint16_t*)(bv.cpu + ((size_t)y * dp + x * 4));
			v[0] = d ? 0 : 0xc800, v[1] = d ? 0xc600 : 0; // -8, -6 as half floats
		}
		const FgFrame n = {.colour = {&bc, W, H, 0, G_RGBA8, 0, 0, 0, 0}, .made = {&bm, W, H, 0, G_RGBA8, 0, 0, 0, 0}, .depth = {&bd, IW, IH, 0, G_R32F, 0, 0, 0, 0}, .motion = {&bv, IW, IH, 0, G_RG16F, 0, 0, 0, 0},
			.dt_ms = 33.3f, .near_z = 0.1f, .far_z = 1000, .fov_y = 0.8f,
			.last = {getenv("RAW") ? NULL : &bl, W, H, 0, G_RGBA8, 0, 0, 0, 0}, .reproj = {1, 0, 0, -16.0f / IW, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, .depth_scale = {1, 0}};
		GpuBegin();
		if (fg_record(f, &n, err, sizeof err)) return fprintf(stderr, "fg_record: %s\n", err), 1;
		if (GpuEnd()) return fprintf(stderr, "frame %u\n", i), 1;
		if (i >= 4) sum += GpuMs(0, 7) / (frames - 4);
	}
	double e[3] = {0}, n = 0; // of the made picture, of this frame, of the last one, against the scene half a frame ago
	for (uint32_t y = H / 20; y < H - H / 20; y += 3) for (uint32_t x = W / 20; x < W - W / 20; x += 3, n++) {
		const float    px = ((float)x + 0.5f) * s, py = ((float)y + 0.5f) * s, t = (float)(frames - 1);
		const uint32_t want = Colour(px, py, t - 0.5f), got[3] = {((uint32_t*)(bm.cpu + (size_t)y * pitch))[x], Colour(px, py, t), Colour(px, py, t - 1)};
		for (int k = 0; k < 3; k++) for (int b = 0; b < 24; b += 8) e[k] += abs((int)(want >> b & 255) - (int)(got[k] >> b & 255)) / 3.0;
	}
	printf("%ux%u: GPU %.2f ms; mean error of 255: made %.2f, this frame %.2f, the last %.2f\n", W, H, sum, e[0] / n, e[1] / n, e[2] / n);
	double z[2] = {0}, m = 0; // in and around the letters: the made picture, and this frame for comparison
	for (uint32_t y = (uint32_t)((TY - 20) / s); y < (uint32_t)((TY + TH + 20) / s); y++) for (uint32_t x = (uint32_t)((TX - 40) / s); x < (uint32_t)((TX + TW + 40) / s); x++, m++) {
		const float    px = ((float)x + 0.5f) * s, py = ((float)y + 0.5f) * s, t = (float)(frames - 1);
		const uint32_t want = Colour(px, py, t - 0.5f), got[2] = {((uint32_t*)(bm.cpu + (size_t)y * pitch))[x], Colour(px, py, t)};
		for (int k = 0; k < 2; k++) for (int b = 0; b < 24; b += 8) z[k] += abs((int)(want >> b & 255) - (int)(got[k] >> b & 255)) / 3.0;
	}
	printf("letters: made %.2f, this frame %.2f\n", z[0] / m, z[1] / m);
	if (c > 6) {
		FILE* o = fopen(a[6], "wb");
		fprintf(o, "P6\n%u %u\n255\n", W, H);
		for (uint32_t y = 0; y < H; y++) for (uint32_t x = 0; x < W; x++) fwrite(bm.cpu + (size_t)y * pitch + 4 * x, 1, 3, o);
		fclose(o);
	}
	fg_destroy(f), GpuFree(&bc), GpuFree(&bl), GpuFree(&bm), GpuFree(&bd), GpuFree(&bv), GpuClose();
	return e[0] < 0.4 * e[1] && e[0] < 0.4 * e[2] ? 0 : 1;
}
