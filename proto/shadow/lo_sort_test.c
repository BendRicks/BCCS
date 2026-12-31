// lo_sort_test.c: cc -O2 -Iproto/shadow proto/shadow/lo_sort_test.c -o /tmp/lo_sort_test && /tmp/lo_sort_test
#include "lo_sort.h"
#include <stdio.h>
#include <stdlib.h>
typedef struct { uint64_t lo, hi; uint8_t m; } R;
static R a[4096];
LO_SORT(S, a[0])
int main(void) {
	for (int k = 0; k < 200000; k++) {
		const int  n = (int)(random() % (k % 50 ? 200 : 4096)), kind = k % 5;
		uint64_t   s0 = 0, s1 = 0;
		for (int i = 0; i < n; i++) a[i].lo = kind == 0 ? (uint64_t)i : kind == 1 ? (uint64_t)(n - i) : kind == 2 ? 7 : kind == 3 ? (uint64_t)random() % 5 : (uint64_t)random(), a[i].hi = a[i].lo * 3 + 1, s0 += a[i].lo;
		S(a, n);
		for (int i = 0; i < n; i++) {
			s1 += a[i].lo;
			if ((i && a[i - 1].lo > a[i].lo) || a[i].hi != a[i].lo * 3 + 1) return printf("FAIL n=%d kind=%d\n", n, kind), 1;
		}
		if (s0 != s1) return printf("FAIL sum\n"), 1;
	}
	puts("ok");
}
