// range_index.h: which 64 KB chunks of guest memory have a cached copy, kept up to date entry by entry, and a fast
// scan of [lo, hi) lists. Used by bcps_native.c for the image cache and the hash memo; ri_test.c checks it.
#ifndef BCPS_RANGE_INDEX_H
#define BCPS_RANGE_INDEX_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define RI_BITS 17
#define RI_SIZE (1u << RI_BITS)
#define RI_FULL (RI_SIZE / 4 * 3) // more keys than this: rebuild without the dead ones
static uint64_t g_ri_key[RI_SIZE]; // chunk + 1, 0 free; a key stays when its count falls to 0
static uint32_t g_ri_ref[RI_SIZE];
static uint32_t g_ri_nkeys, g_ri_nlive;
static uint32_t g_ri_big[1u << 14]; // entries in the 4 MB block of that number (mod 64 GB): big ranges skip empty blocks at once
#define RI_BIG(c) g_ri_big[(c) >> 6 & ((1u << 14) - 1)]
static bool     g_ri_stale; // too many keys: the owner rebuilds (RiReset, RiAdd of every entry)
static bool     g_ri_over;  // even the live chunks do not fit: every question is answered with "maybe"

static inline uint32_t RiHash(uint64_t c) { return (uint32_t)((c * 11400714819323198485ull) >> (64 - RI_BITS)); }

static void RiReset(void) {
	memset(g_ri_key, 0, sizeof(g_ri_key));
	memset(g_ri_ref, 0, sizeof(g_ri_ref));
	memset(g_ri_big, 0, sizeof(g_ri_big));
	g_ri_nkeys = g_ri_nlive = 0;
	g_ri_stale = g_ri_over = false;
}

static void RiSpan(uint64_t lo, uint64_t hi, bool add) {
	if (hi <= lo || g_ri_stale || g_ri_over) return;
	for (uint64_t c = lo >> 16; c <= (hi - 1) >> 16; c++) {
		uint32_t h = RiHash(c);
		while (g_ri_key[h] && g_ri_key[h] != c + 1) h = (h + 1) & (RI_SIZE - 1);
		if (add) {
			if (!g_ri_key[h]) {
				if (g_ri_nkeys >= RI_FULL) {
					g_ri_stale = true;
					return;
				}
				g_ri_key[h] = c + 1, g_ri_nkeys++;
			}
			if (!g_ri_ref[h]++) g_ri_nlive++;
			RI_BIG(c)++;
		} else if (g_ri_key[h] && g_ri_ref[h]) {
			if (!--g_ri_ref[h]) g_ri_nlive--;
			RI_BIG(c)--;
		}
	}
}

// False only if no entry touches a chunk of [lo, hi).
static bool RiAny(uint64_t lo, uint64_t hi) {
	if (hi <= lo) return false;
	if (g_ri_stale || g_ri_over) return true;
	const uint64_t c0 = lo >> 16, c1 = (hi - 1) >> 16;
	if (c1 - c0 > 1u << 16) return g_ri_nlive != 0;
	for (uint64_t c = c0; c <= c1; c++) {
		if ((c == c0 || !(c & 63)) && !RI_BIG(c)) {
			c |= 63;
			continue;
		}
		uint32_t h = RiHash(c);
		while (g_ri_key[h] && g_ri_key[h] != c + 1) h = (h + 1) & (RI_SIZE - 1);
		if (g_ri_key[h] && g_ri_ref[h]) return true;
	}
	return false;
}

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
// Sixteen at a time: thousands of ranges are looked through for hundreds of dispatches a frame, and without AVX2 there is no
// comparison of 64-bit numbers for the compiler to use. Returns where the first sixteen with an overlap begin, or the rest.
__attribute__((target("avx2"))) static int RiSkip(const uint64_t* los, const uint64_t* his, int i, int n, uint64_t lo, uint64_t hi) {
	const __m256i s = _mm256_set1_epi64x((long long)(1ull << 63)), h = _mm256_set1_epi64x((long long)(hi ^ 1ull << 63)), l = _mm256_set1_epi64x((long long)(lo ^ 1ull << 63));
	for (; i + 16 <= n; i += 16) {
		__m256i any = _mm256_setzero_si256();
		for (int k = 0; k < 16; k += 4) {
			const __m256i a = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(los + i + k)), s), b = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(his + i + k)), s);
			any = _mm256_or_si256(any, _mm256_and_si256(_mm256_cmpgt_epi64(h, a), _mm256_cmpgt_epi64(b, l)));
		}
		if (!_mm256_testz_si256(any, any)) break;
	}
	return i;
}
static bool RiWide(void) {
	static int on = -1;
	if (on < 0) on = __builtin_cpu_supports("avx2") != 0;
	return on;
}
#else
static int  RiSkip(const uint64_t* los, const uint64_t* his, int i, int n, uint64_t lo, uint64_t hi) { return (void)los, (void)his, (void)n, (void)lo, (void)hi, i; }
static bool RiWide(void) { return false; }
#endif
// The next index >= i whose [los, his) overlaps [lo, hi); n if there is none.
static int RiNext(const uint64_t* los, const uint64_t* his, int i, int n, uint64_t lo, uint64_t hi) {
	if (n - i >= 16 && RiWide()) i = RiSkip(los, his, i, n, lo, hi);
	else
		for (; i + 16 <= n; i += 16) {
			uint64_t any = 0;
			for (int k = 0; k < 16; k++) any |= (uint64_t)((los[i + k] < hi) & (lo < his[i + k]));
			if (any) break;
		}
	for (; i < n; i++)
		if (los[i] < hi && lo < his[i]) return i;
	return n;
}
#endif
