// SPDX-License-Identifier: GPL-2.0-or-later
//
// isa_test DIR: runs the console shaders of isa_cases.py (DIR/isa.bin, DIR/isa.txt) as dispatches through libbcps_shadow and
// compares what they leave in memory with what each instruction has to give. One small shader per case, 1 or 64 threads.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "bcps_shadow.h"

#define MEM 0x210000000ull
#define MEMSZ (16ull << 20)
enum { SIZE = 2048, STEP = 8192 };

static bool Readable(void* u, uint64_t a, uint64_t n) { (void)u; return a >= MEM && a + n <= MEM + MEMSZ; }
static void Sharp(uint32_t* v, uint64_t base, uint32_t bytes) {
	v[0] = (uint32_t)base, v[1] = (uint32_t)(base >> 32), v[2] = bytes, v[3] = 4 | 5 << 3 | 6 << 6 | 7 << 9 | 4 << 12 | 4 << 15;
}
static bool Same(const char* want, uint32_t got) {
	if (!strcmp(want, "-")) return true;
	if (want[0] == 'f' && strpbrk(want, ".n")) { // a value, not bits
		const float w = strtof(want + 1, NULL);
		float g;
		memcpy(&g, &got, 4);
		return isnan(w) ? isnan(g) : isinf(w) || w == 0 ? g == w : fabsf(g - w) <= fabsf(w) * 1e-6f;
	}
	return strtoul(want, NULL, 16) == got;
}

int main(int argc, char** argv) {
	if (argc < 2 || mmap((void*)MEM, MEMSZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) != (void*)MEM) return perror("isa_test"), 1;
	const char* only = getenv("ONLY");
	char p[1024], err[1024];
	snprintf(p, sizeof(p), "%s/isa.bin", argv[1]);
	FILE* f = fopen(p, "rb");
	if (!f) return perror(p), 1;
	uint32_t* code = (uint32_t*)MEM;
	const size_t total = fread(code, 1, 4 << 20, f);
	fclose(f);
	snprintf(p, sizeof(p), "%s/isa.txt", argv[1]);
	if (!(f = fopen(p, "r"))) return perror(p), 1;
	setenv("BCPS_NATIVE", "1", 1), setenv("BCPS_SHADOW_BUDGET_MS", "0", 0), setenv("BCPS_SHADOW_ACO_ASYNC", "0", 0);
	if (bcps_shadow_open(NULL, "/tmp/isa_test.log", Readable, NULL, err, sizeof(err))) return fprintf(stderr, "%s\n", err), 1;
	const uint64_t pic = MEM + (6ull << 20);
	for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) ((float*)pic)[y * 64 + x] = x + 10 * y;
	for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) ((float*)pic)[4 * 64 + y * 32 + x] = 100 + x + 10 * y;
	static char line[1 << 16];
	int bad = 0, all = 0;
	for (int n = 0; fgets(line, sizeof(line), f); n++) {
		char* name = strtok(line, "\t");
		const uint32_t threads = (uint32_t)atoi(strtok(NULL, "\t"));
		char* in = strtok(NULL, "\t");
		char* want = strtok(NULL, "\n");
		if (only && !strstr(name, only)) continue;
		const uint64_t at = MEM + (8ull << 20) + (uint64_t)n * STEP;
		uint32_t* data = (uint32_t*)at;
		for (int i = 0; i < 8; i++) data[i] = (uint32_t)strtoul(in, &in, 16);
		uint32_t ud[16] = {0};
		Sharp(ud, at, 256), Sharp(ud + 4, at + 4096, 4096);
		memset(data + 1024, 0xee, 4096);
		// For the sampling cases: S# (clamp to the edge, compare "less or equal", point, two levels) and T# (4 x 4 floats, linear).
		const uint32_t ss[4] = {2 | 2 << 3 | 2 << 6 | 3 << 12, 0xfff << 12, 1 << 26, 0};
		const uint32_t ts[8] = {(uint32_t)(pic >> 8), (uint32_t)(pic >> 40) | 4 << 20 | 7 << 26, 3 | 3 << 14, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 1 << 16 | 8 << 20 | 9u << 28, 63 << 13};
		memcpy(data + 16, ss, sizeof(ss)), memcpy(data + 24, ts, sizeof(ts));
		BcpsCompute c = {.code = code + n * (SIZE / 4), .code_dwords = SIZE / 4, .hash = 0x15a0000ull + n, .user_regs = 8, .vgprs = 40, .lds = 512,
		                 .num_thread = {threads, 1, 1}, .dim = {1, 1, 1}, .user_data = ud, .nwritten = 1, .written = {{at + 4096, 4096}}};
		const bool part = !strncmp(name, "dispatch", 8);
		if (part) c.num_thread[0] = 8, c.dim[0] = 8, c.start[0] = 3;
		if (!strncmp(name, "scratch", 7)) { // a ring as the console's library describes it: thread id added, words side by side for 64 threads
			ud[8] = (uint32_t)(MEM + (15ull << 20)), ud[9] = (uint32_t)((MEM + (15ull << 20)) >> 32) | 1u << 31, ud[10] = 1 << 20;
			ud[11] = 4 | 5 << 3 | 6 << 6 | 7 << 9 | 4 << 12 | 4 << 15 | 1 << 19 | 3 << 21 | 1 << 23;
			c.user_regs = 12;
		}
		c.tgid_enable = 1;
		// The code ends at its s_endpgm.
		for (uint32_t i = 0; i < c.code_dwords; i++) if (c.code[i] == 0xbf810000) { c.code_dwords = i + 1; break; }
		if ((uint64_t)n * SIZE >= total) return fprintf(stderr, "no code for case %d\n", n), 1;
		BcpsComputeResult r;
		memset(&r, 0, sizeof(r));
		bcps_shadow_compute(&c, &r);
		all++;
		if (!r.ok || !r.submitted) {
			printf("%-44s REFUSED at %s: %s\n", name, r.step ? r.step : "?", r.ok ? r.native_err : r.reason);
			bad++;
			continue;
		}
		bcps_shadow_before_read(at + 4096, 4096);
		int wrong = 0;
		char* save;
		char* w = strtok_r(want, " ", &save);
		for (uint32_t t = 0; t < threads; t++)
			for (int i = 0; i < 4; i++, w = strtok_r(NULL, " ", &save)) {
				const uint32_t got = data[1024 + 256 + t * 4 + i];
				double d;
				bool ok;
				if (w && w[0] == 'd' && strpbrk(w, ".+")) { // a double over two words
					memcpy(&d, &data[1024 + 256 + t * 4 + i], 8);
					const double x = strtod(w + 1, NULL);
					ok = d == x || fabs(d - x) <= fabs(x) * 1e-7; // the root is a first guess on the console too
				} else ok = w && Same(w, got);
				if (!ok && wrong++ < 4) printf("%-44s WRONG thread %u word %d: %08x, not %s\n", name, t, i, got, w ? w : "?");
			}
		bad += wrong != 0;
	}
	bcps_shadow_frame();
	bcps_shadow_close();
	printf("%d cases, %d bad\n", all, bad);
	return bad != 0;
}
