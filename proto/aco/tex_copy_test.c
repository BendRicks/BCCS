// Hash and time of texture copies through libps4aco.so: run with two builds of the library and compare the hashes.
// cc -O2 tex_copy_test.c -ldl -o /tmp/tex_copy_test && /tmp/tex_copy_test path/to/libps4aco.so
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "ps4_aco.h"
typedef __typeof__(&ps4aco_texture) TexFn;
static double Now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int argc, char** argv) {
	void* so = dlopen(argc > 1 ? argv[1] : "libps4aco.so", RTLD_NOW);
	TexFn f = so ? (TexFn)dlsym(so, "ps4aco_texture") : NULL;
	if (!f) return fprintf(stderr, "%s\n", dlerror()), 1;
	uint8_t* lin = malloc(64u << 20);
	uint32_t r = 1;
	for (uint32_t i = 0; i < 64u << 20; i++) r = r * 1664525u + 1013904223u, lin[i] = (uint8_t)(r >> 24);
	uint64_t all = 14695981039346656037ull;
	double ms = 0;
	int n = 0, bad = 0;
	for (int k = 0; k < 600; k++) {
		r = r * 1664525u + 1013904223u;
		const unsigned bpe = 1u << (r >> 20) % 5, w = 1 + (r >> 8) % 700, h = 1 + (r >> 16) % 700;
		const unsigned levels = 1 + (r >> 4) % 6, d = 1 + (r >> 2) % 3;
		struct ps4aco_texture t = {0};
		char err[256] = "";
		const double t0 = Now();
		if (f(w, h, d, w > 64 && h > 64 ? levels : 1, bpe, bpe >= 8 && (k & 1), 0, lin, &t, err, sizeof(err))) { if (!bad++) fprintf(stderr, "%s\n", err); continue; }
		ms += Now() - t0, n++;
		for (uint64_t i = 0; i < t.size; i++) all = (all ^ ((uint8_t*)t.data)[i]) * 1099511628211ull;
		all = (all ^ t.sw_mode) * 1099511628211ull;
		free(t.data);
	}
	printf("%d copies, %d refused, hash %016llx, %.3f ms each\n", n, bad, (unsigned long long)all, ms / (n ? n : 1));
}
