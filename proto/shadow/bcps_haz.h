#pragma once
// BCPS_NATIVE_HAZ=FILE: what the game writes over while the GPU may still read it. Every buffer and index range a frame's
// draws bind is copied when the CPU side has read the frame, and compared when the GPU has finished it. Only useful with
// BCPS_NATIVE_FRAME_GATE=6 (or 2): with gate 1 the game waits. One frame in HAZ_EVERY; slow in those frames.
// Line: frame, kind (b buffer, i index), pixel shader, base, size, first and last changed byte, changed bytes.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define HAZ_MAX 16384
#define HAZ_BYTES (640ull << 20)
#define HAZ_EVERY 40
static struct {
	uint64_t base, ps;
	uint32_t size;
	char     kind;
} g_haz[HAZ_MAX];
static int      g_haz_on = -1, g_haz_n, g_haz_skipped, g_haz_big;
static uint64_t g_haz_total;
static bool     g_haz_rec, g_haz_wait;
static uint64_t g_haz_frame;
static uint8_t* g_haz_buf;
static FILE*    g_haz_f;

static bool HazOn(void) {
	if (g_haz_on < 0) {
		const char* e = getenv("BCPS_NATIVE_HAZ");
		g_haz_on = e && *e && (g_haz_f = fopen(e, "w")) && (g_haz_buf = malloc(HAZ_BYTES));
	}
	return g_haz_on == 1;
}
static void HazNote(char kind, uint64_t ps, uint64_t base, uint64_t size) {
	if (!g_haz_rec || g_haz_wait) return;
	if (!size) return;
	if (g_haz_n == HAZ_MAX) {
		g_haz_skipped++;
		return;
	}
	if (size > (8u << 20)) {
		g_haz_big++;
		if (g_haz_big < 6) fprintf(g_haz_f, "%llu big %c %016llx %#llx %llu\n", (unsigned long long)g_haz_frame, kind, (unsigned long long)ps, (unsigned long long)base, (unsigned long long)size);
		size = 256u << 10;
	}
	for (int i = g_haz_n - 1; i >= 0 && i > g_haz_n - 64; i--)
		if (g_haz[i].base == base && g_haz[i].size == size) return;
	g_haz[g_haz_n].kind = kind, g_haz[g_haz_n].ps = ps, g_haz[g_haz_n].base = base, g_haz[g_haz_n++].size = (uint32_t)size;
}
static int HazCmp(const void* a, const void* b) {
	const uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
	return x < y ? -1 : x > y;
}
static struct { uint64_t lo, hi, off; } g_haz_seg[HAZ_MAX];
static int g_haz_nseg;
// All of the frame has been read by the CPU side; the game has not been told yet.
static bool HazSnap(void) {
	if (!HazOn() || g_haz_wait) return false;
	if (!g_haz_rec) {
		g_haz_rec = ++g_haz_frame % HAZ_EVERY == 0, g_haz_n = g_haz_skipped = g_haz_big = 0;
		return false;
	}
	qsort(g_haz, (size_t)g_haz_n, sizeof(g_haz[0]), HazCmp);
	uint64_t at = 0;
	g_haz_nseg = 0;
	for (int i = 0; i < g_haz_n; i++) {
		const uint64_t lo = g_haz[i].base, hi = lo + g_haz[i].size;
		if (g_haz_nseg && lo <= g_haz_seg[g_haz_nseg - 1].hi) {
			if (hi > g_haz_seg[g_haz_nseg - 1].hi) g_haz_seg[g_haz_nseg - 1].hi = hi;
		} else g_haz_seg[g_haz_nseg].lo = lo, g_haz_seg[g_haz_nseg++].hi = hi;
	}
	int n = 0;
	for (int i = 0; i < g_haz_nseg; i++) {
		const uint64_t sz = g_haz_seg[i].hi - g_haz_seg[i].lo;
		if (at + sz > HAZ_BYTES) {
			g_haz_skipped++;
			continue;
		}
		g_haz_seg[n] = g_haz_seg[i], g_haz_seg[n].off = at;
		memcpy(g_haz_buf + at, (const void*)(uintptr_t)g_haz_seg[n].lo, sz);
		n++, at += sz;
	}
	g_haz_nseg = n, g_haz_total = at, g_haz_frame++, g_haz_rec = false;
	return g_haz_wait = true;
}
static void HazCheck(void) {
	int changed = 0, r = 0;
	for (int k = 0; k < g_haz_nseg; k++) {
		const uint64_t lo = g_haz_seg[k].lo, n = g_haz_seg[k].hi - lo;
		const uint8_t *a = g_haz_buf + g_haz_seg[k].off, *b = (const uint8_t*)(uintptr_t)lo;
		uint64_t first = ~0ull, last = 0, c = 0;
		for (uint64_t p = 0; p < n; p += 4096) {
			const uint64_t m = n - p < 4096 ? n - p : 4096;
			if (!memcmp(a + p, b + p, m)) continue;
			for (uint64_t j = p; j < p + m; j++)
				if (a[j] != b[j]) first = first == ~0ull ? j : first, last = j, c++;
		}
		fprintf(g_haz_f, "%llu seg %#llx %llu %llu\n", (unsigned long long)g_haz_frame, (unsigned long long)lo, (unsigned long long)n, (unsigned long long)c);
		if (!c) continue;
		changed++;
		// Which draws: the ranges in this segment that reach the changed bytes.
		for (; r < g_haz_n && g_haz[r].base < lo; r++) {}
		for (int i = r; i < g_haz_n && g_haz[i].base < g_haz_seg[k].hi; i++) {
			const uint64_t o = g_haz[i].base - lo;
			uint32_t       f = ~0u, l = 0, q = 0;
			for (uint64_t j = o > first ? o : first; j <= last && j < o + g_haz[i].size; j++)
				if (a[j] != b[j]) f = f == ~0u ? (uint32_t)(j - o) : f, l = (uint32_t)(j - o), q++;
			if (q)
				fprintf(g_haz_f, "%llu %c %016llx %#llx %u %u..%u %u\n", (unsigned long long)g_haz_frame, g_haz[i].kind,
				        (unsigned long long)g_haz[i].ps, (unsigned long long)g_haz[i].base, g_haz[i].size, f, l, q);
		}
	}
	fprintf(g_haz_f, "%llu total ranges=%d segments=%d MB=%llu changed=%d skipped=%d big=%d\n", (unsigned long long)g_haz_frame, g_haz_n,
	        g_haz_nseg, (unsigned long long)(g_haz_total >> 20), changed, g_haz_skipped, g_haz_big);
	fflush(g_haz_f);
	g_haz_wait = false;
}
