// ri_test.c: range_index.h against a plain list. cc -O2 -Iproto/shadow proto/shadow/ri_test.c -o /tmp/ri_test && /tmp/ri_test
#include "range_index.h"
#include <stdio.h>
#include <stdlib.h>
#define N 3000
static uint64_t lo[N], hi[N];
static int      n;
static uint64_t Rnd(void) { return (uint64_t)random() << 31 ^ (uint64_t)random(); }
static void Rebuild(void) {
	RiReset();
	for (int i = 0; i < n; i++) RiSpan(lo[i], hi[i], true);
	if (g_ri_stale) g_ri_over = true;
}
int main(int argc, char** argv) {
	srandom(argc > 1 ? (unsigned)atoi(argv[1]) : 1);
	const uint64_t space = argc > 2 ? strtoull(argv[2], NULL, 0) : 1ull << 33;
	long maybe = 0, yes = 0, rebuilds = 0, over = 0;
	RiReset();
	for (long s = 0; s < 400000; s++) {
		const uint64_t r = Rnd() % 100;
		if (r < 30 && n < N) {
			const uint64_t sz = Rnd() % 10 ? 1 + Rnd() % 300000 : 1 + Rnd() % 30000000;
			lo[n] = 0x200000000ull + Rnd() % space, hi[n] = lo[n] + sz;
			RiSpan(lo[n], hi[n], true), n++;
		} else if (r < 55 && n) {
			const int i = (int)(Rnd() % (uint64_t)n);
			RiSpan(lo[i], hi[i], false);
			n--, lo[i] = lo[n], hi[i] = hi[n];
		} else {
			if (g_ri_stale) Rebuild(), rebuilds++;
			over += g_ri_over;
			const uint64_t l = 0x200000000ull + Rnd() % space, h = l + 1 + (Rnd() % 20 ? Rnd() % 100000 : Rnd() % 500000000);
			int want = 0, got = 0;
			for (int i = 0; i < n; i++) want += lo[i] < h && l < hi[i];
			for (int i = RiNext(lo, hi, 0, n, l, h); i < n; i = RiNext(lo, hi, i + 1, n, l, h)) got++;
			const bool any = RiAny(l, h);
			if (got != want || (want && !any)) return printf("FAIL step %ld want %d got %d any %d\n", s, want, got, any), 1;
			maybe += any, yes += want > 0;
		}
	}
	printf("ok: %ld real hits, %ld maybe, %ld rebuilds, %ld over, %u keys %u live\n", yes, maybe, rebuilds, over, g_ri_nkeys, g_ri_nlive);
	return 0;
}
