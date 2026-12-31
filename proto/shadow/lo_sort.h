// lo_sort.h: sorts records by their field `lo` in place. The lists of ranges are sorted anew after most operations; qsort
// with a call per comparison took a twentieth of the thread's time.
#ifndef BCPS_LO_SORT_H
#define BCPS_LO_SORT_H
#include <stdbool.h>
#include <stdint.h>
#define LO_SORT(NAME, SAMPLE)                                                                                          \
	static void NAME(__typeof__(SAMPLE)* a, int n) {                                                                   \
		while (n > 24) {                                                                                               \
			const uint64_t x = a[0].lo, y = a[n / 2].lo, z = a[n - 1].lo;                                              \
			const uint64_t p = x < y ? (y < z ? y : x < z ? z : x) : (x < z ? x : y < z ? z : y);                      \
			int            i = -1, j = n;                                                                              \
			for (;;) {                                                                                                 \
				do i++; while (a[i].lo < p);                                                                           \
				do j--; while (a[j].lo > p);                                                                           \
				if (i >= j) break;                                                                                     \
				const __typeof__(SAMPLE) t = a[i];                                                                     \
				a[i] = a[j], a[j] = t;                                                                                 \
			}                                                                                                          \
			/* [0, j] <= p <= [j + 1, n): the shorter part by itself, the longer one in this loop */                   \
			if (j + 1 >= n) break;                                                                                     \
			if (j + 1 < n - j - 1) {                                                                                   \
				NAME(a, j + 1);                                                                                        \
				a += j + 1, n -= j + 1;                                                                                \
			} else {                                                                                                   \
				NAME(a + j + 1, n - j - 1);                                                                            \
				n = j + 1;                                                                                             \
			}                                                                                                          \
		}                                                                                                              \
		for (int i = 1; i < n; i++) {                                                                                  \
			const __typeof__(SAMPLE) t = a[i];                                                                         \
			int                      k = i;                                                                            \
			for (; k && a[k - 1].lo > t.lo; k--) a[k] = a[k - 1];                                                      \
			a[k] = t;                                                                                                  \
		}                                                                                                              \
	}
#endif
