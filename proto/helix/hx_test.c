// SPDX-License-Identifier: GPL-2.0-or-later
//
// hx_test DLL SERVER LIB OUT.ppm FRAMES OUTW OUTH COLOUR.raw COLOURPITCH DEPTH.raw DEPTHPITCH
// Runs the upscaler outside the game on dumped targets (BGRA8 rows of COLOURPITCH texels, float depth) and times it.
#include "hx.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double Now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec / 1e9; }
static uint32_t Load(const char* p, Bo* b, uint64_t va, uint32_t pitch) { // to rows of 256 bytes; the number of rows
	FILE* f = fopen(p, "rb");
	if (!f) perror(p), exit(1);
	fseek(f, 0, SEEK_END);
	const size_t rows = (size_t)ftell(f) / 4 / pitch, to = (pitch * 4 + 255u) & ~255u;
	rewind(f);
	if (GpuMake(b, rows * to, va, GPU_GTT, true)) exit(1);
	for (size_t y = 0; y < rows; y++) if (fread(b->cpu + y * to, 4, pitch, f) != pitch) exit(1);
	fclose(f);
	return (uint32_t)rows;
}
// hx_test seq DLL SERVER LIB SEQ OUT [FIRST LAST]: a sequence of HX_DUMP again; the pictures FIRST..LAST as OUT-N.ppm
static float Half(uint16_t h) { const uint32_t e = h >> 10 & 31, m = h & 1023; const float v = e ? (float)(1024 + m) / 1024 * (e >= 15 ? (float)(1u << (e - 15)) : 1.0f / (float)(1u << (15 - e))) : (float)m / 16777216; return h >> 15 ? -v : v; }
static int Sequence(int c, char** a) {
	char  err[512] = "";
	FILE* f = fopen(a[5], "rb");
	float v[64];
	if (!f || fread(v, 256, 1, f) != 1) return perror(a[5]), 1;
	const uint32_t w = (uint32_t)v[0], h = (uint32_t)v[1], ow = 3840, oh = 2160, cp = (w * 8 + 255) & ~255u, dp = (w * 4 + 255) & ~255u;
	fseek(f, 0, SEEK_END);
	const long size = ftell(f), each = size / 24;
	Bo bc, bd, bo;
	if (GpuOpen() || GpuMake(&bc, (uint64_t)dp * h, 0x700000000ull, GPU_GTT, true) || GpuMake(&bd, (uint64_t)dp * h, 0x710000000ull, GPU_GTT, true) || GpuMake(&bo, GpuImageSize(ow, oh, 0, G_RGBA8), 0x720000000ull, GPU_GTT, true)) return 1;
	const char* up = getenv("HX_ROWS");
	const uint32_t ur = up && *up ? (uint32_t)atoi(up) : oh, first = c > 7 ? (uint32_t)atoi(a[7]) : 23, last = c > 8 ? (uint32_t)atoi(a[8]) : first;
	Hx* x = hx_create(&(HxInfo){a[2], a[3], a[4], w, h, ow * ur / oh, ur, v[27] != 0}, err, sizeof err);
	if (!x) return fprintf(stderr, "hx_create: %s\n", err), 1;
	uint8_t* const row = malloc(cp);
	double sum = 0, prep = 0;
	for (uint32_t i = 0; i < 24; i++) {
		fseek(f, (long)i * each, SEEK_SET);
		if (fread(v, 256, 1, f) != 1) return 1;
		for (uint32_t y = 0; y < h; y++) {
			if (fread(row, 1, cp, f) != cp) return 1;
			for (uint32_t k = 0; k < w * 4; k++) {
				const float l = Half(((uint16_t*)row)[k]), s = l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1 / 2.4f) - 0.055f;
				bc.cpu[y * dp + k] = (uint8_t)(s * 255 + 0.5f);
			}
		}
		fseek(f, (long)i * each + 256 + (each - 256 - (long)dp * h), SEEK_SET);
		if (fread(bd.cpu, dp, h, f) != h) return 1;
		HxFrame g = {.final = {&bc, dp / 4, h, 0, G_RGBA8, 0}, .depth = {&bd, dp / 4, h, 0, G_R32F, 0}, .target = {&bo, ow, oh, 0, G_RGBA8, 0}, .pic_w = w, .pic_h = h, .gamma = 1, .dt_ms = v[22], .near_z = v[23], .far_z = v[24], .fov_y = v[25], .reset = v[26] != 0, .mark = 1};
		memcpy(g.reproj, v + 2, 64), memcpy(g.depth_scale, v + 18, 8), memcpy(g.jitter, v + 20, 8);
		GpuBegin();
		if (hx_record(x, &g, err, sizeof err)) return fprintf(stderr, "hx_record: %s\n", err), 1;
		if (GpuEnd()) return 1;
		if (i > 3) sum += GpuMs(0, 7) / 20, prep += GpuMs(0, 1) / 20;
		if (i >= first && i <= last) {
			char n[300];
			snprintf(n, sizeof n, "%s-%u.ppm", a[6], i);
			FILE* o = fopen(n, "wb");
			fprintf(o, "P6\n%u %u\n255\n", ow, oh);
			for (uint32_t y = 0; y < oh; y++) for (uint32_t k = 0; k < ow; k++) fwrite(bo.cpu + (size_t)y * ((ow * 4 + 255) & ~255u) + 4 * k, 1, 3, o);
			fclose(o);
		}
	}
	printf("%s, GPU %.2f ms, of it preparation %.2f\n", hx_version(x), sum, prep);
	hx_destroy(x), GpuFree(&bc), GpuFree(&bd), GpuFree(&bo), GpuClose();
	return 0;
}
int main(int c, char** a) {
	if (c > 6 && !strcmp(a[1], "seq")) return Sequence(c, a);
	if (c < 12) return fprintf(stderr, "see the head of hx_test.c\n"), 2;
	const uint32_t frames = (uint32_t)atoi(a[5]), ow = (uint32_t)atoi(a[6]), oh = (uint32_t)atoi(a[7]), cp = (uint32_t)atoi(a[9]), dp = (uint32_t)atoi(a[11]);
	const char* up = getenv("HX_ROWS"); // rows of the upscaler's own picture
	const uint32_t ur = up && *up ? (uint32_t)atoi(up) : oh;
	char err[512] = "";
	Bo bc, bd, bo;
	if (GpuOpen()) return 1;
	const uint32_t cr = Load(a[8], &bc, 0x700000000ull, cp), dr = Load(a[10], &bd, 0x710000000ull, dp);
	if (GpuMake(&bo, GpuImageSize(ow, oh, 0, G_RGBA8), 0x720000000ull, GPU_GTT, true)) return 1;
	double t0 = Now();
	Hx* h = hx_create(&(HxInfo){a[1], a[2], a[3], 1920, 1080, ow * ur / oh, ur, false}, err, sizeof err);
	if (!h) return fprintf(stderr, "hx_create: %s\n", err), 1;
	printf("version %s, start %.2f s\n", hx_version(h), Now() - t0);
	HxFrame f = {.final = {&bc, cp, cr, 0, G_BGRA8, 0}, .depth = {&bd, dp, dr, 0, G_R32F, 0}, .target = {&bo, ow, oh, 0, G_RGBA8, 0}, .pic_w = 1920, .pic_h = 1080, .gamma = 1,
		.reproj = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, .depth_scale = {1, 0}, .dt_ms = 16.7f, .near_z = 0.05f, .far_z = 3000, .fov_y = 0.8f, .mark = 1};
	double sum[4] = {0};
	uint32_t n = 0;
	for (uint32_t i = 0; i < frames; i++) {
		GpuBegin();
		if (hx_record(h, &f, err, sizeof err)) return fprintf(stderr, "hx_record: %s\n", err), 1;
		if (GpuEnd()) return fprintf(stderr, "frame %u\n", i), 1;
		if (i >= 4) sum[0] += GpuMs(0, 7), sum[1] += GpuMs(0, 1), sum[2] += GpuMs(1, 2), sum[3] += GpuMs(2, 7), n++;
	}
	if (n) printf("GPU %.2f ms: preparation %.3f, upscaler %.3f, composition %.3f\n", sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n);
	FILE* o = fopen(a[4], "wb");
	fprintf(o, "P6\n%u %u\n255\n", ow, oh);
	for (uint32_t y = 0; y < oh; y++) for (uint32_t x = 0; x < ow; x++) fwrite(bo.cpu + (size_t)y * ((ow * 4 + 255) & ~255u) + 4 * x, 1, 3, o);
	fclose(o);
	hx_destroy(h);
	GpuFree(&bc), GpuFree(&bd), GpuFree(&bo), GpuClose();
	return 0;
}
