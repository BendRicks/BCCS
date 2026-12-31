// Replays a frame of draw command buffers (/tmp/gtl.ib, written with BCPS_NATIVE_GPU_TL) as differences and checks
// that the registers at every draw are the ones the complete buffers give.
#include "bcps_delta.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static const uint32_t def[] = {
#include "ctx_default.inc"
};
typedef struct { uint32_t ctx[1024], sh[1024], uc[0x4000], ninst; uint8_t ksh[1024], kuc[0x4000]; uint32_t tail[64]; int nt; } M;
static void Clear(M* m) {
	memset(m->ctx, 0, sizeof(m->ctx));
	for (int i = 0; def[i] != 0xffff; i += 2 + (int)def[i + 1]) memcpy(m->ctx + def[i], def + i + 2, def[i + 1] * 4);
}
static void Run(M* m, const uint32_t* ib, size_t n) {
	m->nt = 0;
	for (size_t i = 0; i < n;) {
		const uint32_t h = ib[i];
		if (h == 0xffff1000u) { i++; continue; }
		assert(h >> 30 == 3);
		const uint32_t c = (h >> 16) & 0x3fff, op = (h >> 8) & 255, r = ib[i + 1] & 0xffff;
		if (op == 0x12) Clear(m);
		else if (op == 0x69) memcpy(m->ctx + r, ib + i + 2, c * 4);
		else if (op == 0x76) memcpy(m->sh + r, ib + i + 2, c * 4), memset(m->ksh + r, 1, c);
		else if (op == 0x79 || op == 0x7a) memcpy(m->uc + r, ib + i + 2, c * 4), memset(m->kuc + r, 1, c);
		else if (op == 0x2f) m->ninst = ib[i + 1];
		else if (op != 0x28 && !(op == 0x46 && ib[i + 1] == 0x26)) memcpy(m->tail + m->nt, ib + i, (c + 2) * 4), m->nt += (int)c + 2;
		i += 2 + c;
	}
}
int main(int argc, char** argv) {
	FILE* f = fopen(argc > 1 ? argv[1] : "/tmp/gtl.ib", "rb");
	if (!f) return 2;
	static uint32_t d[4 << 20];
	const size_t n = fread(d, 4, 4 << 20, f);
	static M a, b;
	static BcpsDeltaState s;
	static BcpsDrawPlan p;
	int draws = 0, nodelta = 0, bad = 0;
	size_t full = 0, delta = 0;
	double tdec = 0, tem = 0;
	for (int pass = 0; pass < 3; pass++) {
		s.valid = false;
		for (size_t i = 0; i + 2 <= n; i += 2 + d[i + 1]) {
			const uint32_t* ib = d + i + 2;
			const size_t nib = d[i + 1];
			assert(d[i] == 0x4249);
			struct timespec t0, t1, t2;
			clock_gettime(CLOCK_MONOTONIC, &t0);
			p.npatch = 0;
			bcps_delta_decode(&p, ib, nib);
			clock_gettime(CLOCK_MONOTONIC, &t1);
			memset(a.ksh, 0, sizeof(a.ksh)), memset(a.kuc, 0, sizeof(a.kuc));
			Run(&a, ib, nib);
			uint32_t out[2048];
			int k = 0;
			clock_gettime(CLOCK_MONOTONIC, &t2);
			if (!p.delta) s.valid = false, nodelta++;
			else if (!s.valid || draws % 97 == 0) bcps_delta_set(&s, &p);
			else k = bcps_delta_emit(&s, &p, ib, out, 2048);
			struct timespec t3;
			clock_gettime(CLOCK_MONOTONIC, &t3);
			if (pass == 2) tdec += (t1.tv_sec - t0.tv_sec) * 1e9 + t1.tv_nsec - t0.tv_nsec, tem += (t3.tv_sec - t2.tv_sec) * 1e9 + t3.tv_nsec - t2.tv_nsec;
			assert(k >= 0);
			Run(&b, k ? out : ib, k ? (size_t)k : nib);
			full += nib, delta += k ? (size_t)k : nib, draws++;
			int e = memcmp(a.ctx, b.ctx, sizeof(a.ctx)) || a.ninst != b.ninst || a.nt != b.nt || memcmp(a.tail, b.tail, (size_t)a.nt * 4);
			for (int j = 0; j < 1024; j++) e |= a.ksh[j] && a.sh[j] != b.sh[j];
			for (int j = 0; j < 0x4000; j++) e |= a.kuc[j] && a.uc[j] != b.uc[j];
			bad += e;
		}
	}
	printf("%s: %d draws, %d not expressible, %d wrong, %.0f -> %.0f dwords per draw; decode %.0f ns, emit %.0f ns\n",
	       bad ? "BAD" : "ok", draws, nodelta, bad, (double)full / draws, (double)delta / draws, tdec * 3 / draws, tem * 3 / draws);
	return bad != 0;
}
