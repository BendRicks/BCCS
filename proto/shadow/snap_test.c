// snap_test: many threads ask bcps_snap.h for copies of many small buffers at once; every answer has to be a copy of what was asked for.
//   cc -O2 -pthread -o /tmp/snap_test snap_test.c && /tmp/snap_test [FRAMES]
// The hang of The Last of Us on 30 December: two threads held one row of the table, and a third operation got the other's copy.
#define _GNU_SOURCE
#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef bool (*P4gReadable)(void* user, uint64_t va, uint64_t size);
#define LOAD(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)
#if defined(__x86_64__)
#define Pause() __builtin_ia32_pause()
#else
#define Pause() __asm__ volatile("yield")
#endif
#define BCPS_NATIVE_SNAP_BYTES (48u << 20)
#define THREADS 12
#define BUFS 6000
static uint64_t g_gpu_done, g_dirty[1][2];
static int      g_ndirty;
static bool     g_dirty_all, g_keys = true, g_short_turn = true;
static uint8_t* g_mem;
static uint32_t bcps_native_live(void) { return 0; }
static void*    bcps_native_snap_buffer(uint32_t b) { static void* p; (void)b; return p ? p : (p = calloc(1, BCPS_NATIVE_SNAP_BYTES)); }
static bool     bcps_native_haz_snap(void) { return false; }
static void     SnapTake(void) {}
#include "bcps_snap.h"
static _Atomic uint64_t g_go, g_ready, g_wrong, g_asked;
static uint64_t g_frames;
static void* Work(void* a) {
	const uint32_t me = (uint32_t)(uintptr_t)a;
	for (uint64_t f = 1; f <= g_frames; f++) {
		while (atomic_load(&g_go) < f) Pause();
		for (uint32_t i = 0; i < BUFS; i++) {
			const uint32_t b = (i * 7 + me * 501) % BUFS; // the same buffers in another order
			const uint64_t va = (uint64_t)(uintptr_t)(g_mem + b * 256ull);
			const uint32_t at = SnapGet(NULL, NULL, va, 256, f * 1000 + 1, f, 65536, 0);
			atomic_fetch_add_explicit(&g_asked, 1, memory_order_relaxed);
			if (at && *(const uint32_t*)(g_snapb.cpu + at - 1) != b) atomic_fetch_add(&g_wrong, 1);
		}
		atomic_fetch_add(&g_ready, 1);
	}
	return NULL;
}
int main(int argc, char** argv) {
	setenv("BCPS_NATIVE_SNAP", "1", 1);
	g_frames = argc > 1 ? strtoull(argv[1], 0, 0) : 600;
	g_mem = aligned_alloc(4096, BUFS * 256ull + 4096);
	for (uint32_t b = 0; b < BUFS; b++)
		for (int k = 0; k < 64; k++) ((uint32_t*)(g_mem + b * 256ull))[k] = b;
	if (!SnapOn()) return printf("snap off\n"), 2;
	pthread_t t[THREADS];
	for (int i = 0; i < THREADS; i++) pthread_create(&t[i], NULL, Work, (void*)(uintptr_t)i);
	for (uint64_t f = 1; f <= g_frames; f++) {
		g_gpu_done = f * 1000;
		SnapFrame(f - 1, f * 1000);
		atomic_store(&g_ready, 0);
		atomic_store(&g_go, f);
		while (atomic_load(&g_ready) < THREADS) Pause();
	}
	for (int i = 0; i < THREADS; i++) pthread_join(t[i], NULL);
	printf("snap_test: %" PRIu64 " asked, %" PRIu64 " copies, %" PRIu64 " wrong\n", atomic_load(&g_asked), atomic_load(&g_snapb.n_copy), atomic_load(&g_wrong));
	return atomic_load(&g_wrong) != 0;
}
