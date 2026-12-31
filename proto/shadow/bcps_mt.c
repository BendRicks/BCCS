// SPDX-License-Identifier: GPL-2.0-or-later
//
// Two-thread mode, see bcps_mt.h. The front (shadPS4's GPU command thread) and the back (our thread) share one
// single-producer single-consumer byte ring of operations.
//
// Ownership: bcps_native.c has no locks. It belongs to the back while operations are queued, and to the front
// after a drain (done == queued) until the front queues the next one.
//
// Guest memory: the front applies CP copies and fills to guest memory at once, because the code after them (SRT
// walks, indirect arguments, the guest CPU) may read the result. That is only right when nothing queued earlier
// still has to read the old bytes, and when the source is not waiting in a compute shadow:
//   - every queued operation records the guest ranges it reads in g_rd0/g_rd1, tables of granules holding
//     the sequence number of the last reader. A write to a granule whose reader is not finished on the GPU flushes.
//   - ranges a compute may leave dirty in the native runtime are in g_dirty; copies touching them drain and
//     take the ordinary path.
// Dispatches that write ordinary guest buffers also drain, as the front may read their result right after; fills of
// target metadata do not (BCPS_NATIVE_TT_QMETA=0 makes them drain too).

#define _GNU_SOURCE
#include "bcps_wait.h"
#include "bcps_mt.h"
#include "bcps_pin.h"
#include "bcps_delta.h"

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

#ifndef RING_BYTES
#define RING_BYTES (32u << 20)
#endif
#define OP_ALIGN 64u
#define SPIN_US 60.0

enum { OP_WRAP, OP_DRAW, OP_COMPUTE, OP_NOTE, OP_FLUSH, OP_LABEL, OP_STOP, OP_GDS, OP_FRAME, OP_DISPLAY, OP_ROWS, OP_DMA, OP_SHORT, OP_JOIN, OP_QUERY };

typedef struct {
	uint32_t type, bytes; // bytes: whole operation, header included
	uint64_t seq;
	uint32_t asc, over, piece, pad; // ASC: from one of the game's compute queues (bcps_lane.h); OVER, PIECE: see OverRun
} Op;
typedef struct {
	Op             op;
	uint32_t       ready;  // the rest is written: a builder publishes the place first and fills it after its turn
	uint32_t       table_bytes;
	int            npatch; // > 0: words that depend on the slot, found when the draw was queued
	uint32_t       patch[48];
	BcpsNativeDraw d;
	P4gTargets     targets;
} OpDraw;
typedef struct {
	Op            op;
	uint32_t      ready, hot; // HOT: bytes the native thread reads as a rule; behind them the images, for those it does not know
	const uint8_t* body;      // BcpsPark: they are there, not here
	uint64_t      nbody;
	BcpsShortDraw s;
	// BcpsHotDraw with its ranges and images, the blocks
} OpShort;
typedef struct {
	Op                op;
	uint32_t          ready; // the copy is complete (as for a draw: made after the builder passed its turn)
	const uint8_t*    packed; // the lines of its table (BcpsNativeCompute::lines), one behind the other
	BcpsNativeCompute c;
} OpCompute;
typedef struct {
	Op       op;
	uint64_t base, size;
} OpNote;
typedef struct {
	Op       op;
	int      kind;
	uint32_t bytes, value;
	uint64_t dst, src;
} OpGds;
typedef struct {
	Op       op;
	uint64_t dst, value;
	uint32_t n;
} OpQuery;

typedef struct {
	Op              op;
	uint64_t        addr, data;
	uint32_t        bytes;
	BcpsMtLabelFn   write;
	uint64_t        no; // the builders' number of it
} OpLabel;
typedef struct {
	Op   op;
	void (*after)(void);
} OpFrame;
typedef struct { // followed by nrun pairs {offset, bytes} and the data
	Op       op;
	uint32_t nrun, bytes;
	uint64_t dst, span;
} OpRows;

// The lines of a dispatch's table that travel (TableLines).
#define TABLE_WORDS (P4G_TABLE_MAX / 64 / 64)
#define EACH_LINE(m, l) for (uint32_t w_##l = 0; w_##l < TABLE_WORDS; w_##l++) for (uint64_t b_##l = (m)[w_##l], l = 0; b_##l && (l = w_##l * 64ull + (uint32_t)__builtin_ctzll(b_##l), 1); b_##l &= b_##l - 1)
static void LinesOpen(uint8_t* to, const uint8_t* packed, const uint64_t* m) {
	EACH_LINE(m, l) memcpy(to + l * 64, packed, 64), packed += 64;
}
static uint32_t LineAt(const uint64_t* m, uint32_t at) { // where byte AT of the table lies among the packed lines
	const uint32_t k = at / 64;
	uint32_t       n = 0;
	for (uint32_t i = 0; i < k / 64; i++) n += (uint32_t)__builtin_popcountll(m[i]);
	return (n + (uint32_t)__builtin_popcountll(m[k / 64] & ((1ull << k % 64) - 1))) * 64 + at % 64;
}
static void TableOpen(OpCompute* o) { // the native thread: the whole table again, zero where nothing is
	static _Alignas(64) uint8_t t[P4G_TABLE_MAX];
	static uint64_t was[TABLE_WORDS];
	if (!o->packed) return;
	uint64_t rest[TABLE_WORDS];
	for (int i = 0; i < TABLE_WORDS; i++) rest[i] = was[i] & ~o->c.lines[i], was[i] = o->c.lines[i];
	EACH_LINE(rest, l) memset(t + l * 64, 0, 64);
	LinesOpen(t, o->packed, o->c.lines);
	o->c.table = t;
}

typedef struct { // a fill (SRC 0) or copy of the command processor
	Op       op;
	uint32_t bytes, value;
	uint64_t dst, src;
} OpDma;

static uint8_t*  g_ring;
static uint64_t  g_head;               // front: bytes queued
static uint64_t  g_tail;               // back: bytes consumed (atomic)
static uint64_t  g_seq;                // front: operations queued
static uint64_t  g_pub;                // operations visible to the back (atomic)
#define OVER_MAX 16384
static Op*       g_overq[OVER_MAX];     // those of the game's compute queues (OverRun)
static uint32_t  g_over_w, g_over_r;   // atomic: queued, run or passed
static uint64_t  g_done;               // operations processed (atomic)
static uint64_t  g_gpu_done;           // operations whose GPU work is finished (atomic)
static uint32_t  g_wake_back, g_wake_front;
static uint32_t  g_back_sleeps, g_front_sleeps;
static pthread_t g_thread;
static bool      g_running;
static uint64_t  g_lab_done;           // sequence number of the last label the back wrote (atomic)
static uint64_t  g_batch_id;           // owner: the native batch the last operation left open
static int       g_mode = -1, g_strict = 1, g_exact = 1, g_hot = 1, g_labels = 2, g_labpoll, g_gpurows;

static struct {
	uint64_t draws, computes, cinline, notes, drains, flushes, dirty_slow, inline_ops, sleeps;
	double   drain_us, full_us, back_us, label_us;
	uint64_t labels[4], lab_queued, lab_skips, lab_waits, lab_flush;
	uint64_t errors, late_seeds, new_targets, same_rows, near;
} g_s;

#ifdef __linux__
// With a time limit: the native thread looks at g_front_sleeps without a full barrier behind its store, and may miss it once.
static void FutexWait(uint32_t* a, uint32_t v) { const struct timespec ts = {0, 500000}; syscall(SYS_futex, a, FUTEX_WAIT_PRIVATE, v, &ts, NULL, 0); }
static void FutexWake(uint32_t* a) { syscall(SYS_futex, a, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0); }
#else // the unit test (mt_test.c) also runs on macOS: poll
static void FutexWait(uint32_t* a, uint32_t v) { if (__atomic_load_n(a, __ATOMIC_SEQ_CST) == v) usleep(5); }
static void FutexWake(uint32_t* a) { (void)a; }
#endif
#define Pause() BcpsRest(1)
#define LOAD(p) __atomic_load_n(&(p), __ATOMIC_SEQ_CST)
#define STORE(p, v) __atomic_store_n(&(p), (v), __ATOMIC_SEQ_CST)

#include "bcps_samp.h"
// Timeline of three frames over all threads (BCPS_NATIVE_TIMELINE=<file>; starts when <file>.ask appears).
bool g_tl_on;
static struct { double t0, t1; const char* name; uint64_t a; char thr; } *g_tl;
static uint32_t g_tl_n;
static __thread char t_tl;
#define TL_MAX (1u << 18)
void bcps_tl_thread(char c) { t_tl = c, SampThread(c); }
void bcps_tl_add(const char* name, uint64_t a, double t0) {
	const uint32_t i = __atomic_fetch_add(&g_tl_n, 1, __ATOMIC_RELAXED);
	if (i >= TL_MAX) return;
	g_tl[i].t0 = t0, g_tl[i].t1 = bcps_native_now_us(), g_tl[i].name = name, g_tl[i].a = a, g_tl[i].thr = t_tl ? t_tl : 'F';
}
void bcps_tl_frame(void) { // the front, at a frame end
	static const char* path = (const char*)1;
	static int left;
	if (path == (const char*)1) path = getenv("BCPS_NATIVE_TIMELINE");
	if (!path || !*path) return;
	static bool front;
	if (!front) front = true, SampThread('F');
	SampFrame(path);
	if (g_tl_on) {
		bcps_tl_add("frame", (uint64_t)left, bcps_native_now_us());
		if (--left) return;
		g_tl_on = false;
		usleep(2000); // the other threads finish their entries
		FILE* f = fopen(path, "w");
		for (uint32_t i = 0; f && i < g_tl_n && i < TL_MAX; i++)
			fprintf(f, "%c %.2f %.2f %s %" PRIx64 "\n", g_tl[i].thr, g_tl[i].t0, g_tl[i].t1, g_tl[i].name, g_tl[i].a);
		if (f) fclose(f);
		return;
	}
	char ask[512];
	snprintf(ask, sizeof(ask), "%s.ask", path);
	if (access(ask, F_OK)) return;
	unlink(ask);
	if (!g_tl) g_tl = calloc(TL_MAX, sizeof(*g_tl));
	if (!g_tl) return;
	g_tl_n = 0, left = 3;
	g_tl_on = true;
	bcps_tl_add("frame", 9, bcps_native_now_us());
}

static void LabelTraceOpen(void);
static bool g_prefetch = true, g_patchlist, g_kick_idle = true;
static bool g_short_turn; // BCPS_NATIVE_SHORT_TURN=1: see g_rdt
static bool g_keys; // BCPS_NATIVE_DRAW_KEYS=1: see BcpsHotDraw
static double g_lab_lag;  // see LabelsWrite
static bool   g_lab_guard; // BCPS_NATIVE_LABEL_GUARD=1: on, to look for late writes; other games may use 4 as they like
static uint64_t g_lab_frame;
bool bcps_mt_on(void) {
	if (g_mode < 0) {
		const char* e = getenv("BCPS_NATIVE_TWO_THREADS");
		g_mode = e && *e == '1';
		const char* s = getenv("BCPS_NATIVE_TT_STRICT");
		if (s && *s) g_strict = *s != '0';
		const char* x = getenv("BCPS_NATIVE_TT_EXACT");
		if (x && *x) g_exact = *x != '0';
		const char* c = getenv("BCPS_NATIVE_TT_HOT");
		if (c && *c) g_hot = *c != '0';
		const char* l = getenv("BCPS_NATIVE_TT_LABELS"); // 0 written at once, 1 the front waits, 2 written by the back
		if (l && *l) g_labels = atoi(l);
		const char* pf = getenv("BCPS_NATIVE_TT_PREFETCH");
		if (pf && *pf) g_prefetch = *pf != '0';
		const char* cl = getenv("BCPS_NATIVE_CODE_HEAP"); // patch list, code uploaded once, table used in place
		g_patchlist = cl && *cl == '1';
		const char* ki = getenv("BCPS_NATIVE_KICK_IDLE");
		g_kick_idle = !ki || *ki != '0';
		const char* la = getenv("BCPS_EXP_LABEL_LAG_US");
		g_lab_lag = la ? atof(la) : 0;
		const char* lg = getenv("BCPS_NATIVE_LABEL_GUARD");
		g_lab_guard = lg && *lg == '1';
		LabelTraceOpen();
		const char* lp = getenv("BCPS_NATIVE_LABEL_POLL"); // labels follow the fences of single draws
		g_labpoll = lp && *lp == '1';
		const char* gr = getenv("BCPS_NATIVE_GPU_ROWS");
		g_gpurows = gr && *gr == '1';
		const char* dk = getenv("BCPS_NATIVE_DRAW_KEYS");
		g_keys = dk && *dk == '1';
		const char* st = getenv("BCPS_NATIVE_SHORT_TURN");
		g_short_turn = st && *st == '1';
		const char* pt = getenv("BCPS_STALL_STACKS"); // watch-run.sh may read our stacks when the game freezes
#ifdef PR_SET_PTRACER
		if (pt && *pt == '1') prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
#endif
		(void)pt;
	}
	return g_mode == 1;
}

// ---- the back thread ---------------------------------------------------------------------------------------

// Called by the owner after each operation: how far the GPU has got.
static uint64_t g_haz_seq; // the frame being watched for overwritten data ends here
static void PublishGpu(uint64_t seq) {
	int ndraws = 0;
	if (g_labpoll) {
		const uint64_t p = bcps_native_gpu_progress();
		if (p > g_gpu_done) STORE(g_gpu_done, p);
		if (g_haz_seq && p >= g_haz_seq) g_haz_seq = 0, bcps_native_haz_check();
		return;
	}
	const uint64_t id = bcps_native_batch_state(&ndraws);
	if (!ndraws) STORE(g_gpu_done, seq);
	else if (id != g_batch_id && seq) STORE(g_gpu_done, seq - 1); // the older batch ended inside this operation
	g_batch_id = id;
}

// BCPS_NATIVE_LABEL_TRACE=FILE: the last 65536 small writes to the game's memory, in a mapped file: it outlives a crash.
// PATH 0 a queued label, 1 a label with nothing left to wait for, 2 a label shadPS4 writes itself, 3 WRITE_DATA.
// Record: number, time in us, address, value, what the 8 bytes held, sequence number, frame, path << 32 | bytes.
#define LTR_N 65536
static uint64_t (*g_ltr)[8];
static void LabelTraceOpen(void) {
	const char* f = getenv("BCPS_NATIVE_LABEL_TRACE");
	if (!f || !*f) return;
	const int fd = open(f, O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (fd < 0) return;
	void* p = ftruncate(fd, LTR_N * 64) ? MAP_FAILED : mmap(NULL, LTR_N * 64, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (p != MAP_FAILED) g_ltr = p;
}
// Before each small write; false: do not write. Bloodborne's fences go 2 (in flight) -> 4 (finished). Now and then a 4
// lands in a block the game has freed, on the allocator's list of free blocks, and crashes it while loading. Such a write
// is dropped and reported. The result is the BYTES to hand to the write function; with BCPS_LABEL_CAS it must store the 4
// only over a 2, in one atomic step.
uint32_t bcps_mt_label_ok(int path, uint64_t addr, uint64_t data, uint32_t bytes, uint64_t seq) {
	static uint64_t n;
	uint64_t        old[1];
	if (!addr || !(bytes & BCPS_LABEL_SIZE)) return bytes; // no bytes: a display token, not an address
	memcpy(old, (const void*)(uintptr_t)addr, addr & 4 ? 4 : 8);
	bcps_native_write_note(addr, addr & 4 ? 4 : 8, 90000 + path);
	if (addr & 4) old[0] = (uint32_t)old[0];
	if (g_ltr) {
		const uint64_t k = __atomic_fetch_add(&n, 1, __ATOMIC_RELAXED);
		uint64_t*      r = g_ltr[k % LTR_N];
		r[0] = k + 1, r[1] = (uint64_t)bcps_native_now_us(), r[2] = addr, r[3] = data, r[4] = old[0], r[5] = seq;
		r[6] = g_lab_frame, r[7] = (uint64_t)path << 32 | bytes;
	}
	const uint32_t lo = (uint32_t)old[0];
	if (path >= 2 || !g_lab_guard || data != 4 || (bytes & ~BCPS_LABEL_IRQ & 0xffff) != 4) return bytes;
	if (lo == 2) return bytes | BCPS_LABEL_CAS; // the game may free the block between this look and the store
	static int shown;
	if (shown++ < 40)
		fprintf(stderr, "NATIVE-LAB late: path %d seq=%" PRIu64 " %#" PRIx64 " holds %#" PRIx64 ", not 2; frame %" PRIu64 "%s\n", path,
		        seq, addr, old[0], g_lab_frame, lo >= 16 ? ", dropped" : "");
	return lo < 16 ? bytes : bytes & ~BCPS_LABEL_SIZE; // the interrupt comes all the same
}

// BCPS_NATIVE_LABEL_WATCH=1: a thread looks at the last labels written again and again and notes when they change: a label
// somebody clears before the command stream has waited for it stops the game for good.
#define LWA_N 4096
static struct { uint64_t addr, data, seq, now; double queued, written, changed; } g_lwa[LWA_N];
static uint32_t g_lwa_w;
static int      g_lwa_on = -1;
static uint64_t g_lwa_ask; // the label the command stream waits for
static void* LabelWatch(void* u) {
	(void)u;
	for (;;) {
		const uint32_t w = LOAD(g_lwa_w);
		for (uint32_t i = w > 2000 ? w - 2000 : 0; i < w; i++) {
			const uint32_t k = i % LWA_N;
			if (g_lwa[k].changed != 0 || !g_lwa[k].addr) continue;
			const uint32_t v = *(volatile const uint32_t*)(uintptr_t)g_lwa[k].addr;
			if (v != (uint32_t)g_lwa[k].data) g_lwa[k].now = v, g_lwa[k].changed = bcps_native_now_us();
		}
		usleep(20);
	}
	return NULL;
}
static void LabelWatched(uint64_t addr, uint64_t data, uint32_t bytes, uint64_t seq, double queued) {
	if (g_lwa_on < 0) {
		const char* e = getenv("BCPS_NATIVE_LABEL_WATCH");
		g_lwa_on = e && *e == '1';
		pthread_t t;
		if (g_lwa_on) pthread_create(&t, NULL, LabelWatch, NULL);
	}
	if (!g_lwa_on || !addr || !(bytes & BCPS_LABEL_SIZE)) return;
	const uint32_t k = g_lwa_w % LWA_N;
	g_lwa[k].addr = addr, g_lwa[k].data = data, g_lwa[k].seq = seq, g_lwa[k].queued = queued, g_lwa[k].changed = 0, g_lwa[k].written = bcps_native_now_us();
	STORE(g_lwa_w, g_lwa_w + 1);
}
static int LabelWatchTell(char* out, size_t size) {
	int at = 0;
	*out = 0;
	const double now = bcps_native_now_us();
	for (uint32_t i = g_lwa_w > LWA_N ? g_lwa_w - LWA_N : 0; g_lwa_on == 1 && i < g_lwa_w && (size_t)at + 200 < size; i++) {
		const uint32_t k = i % LWA_N;
		if (g_lwa[k].addr == g_lwa_ask)
			at += snprintf(out + at, size - (size_t)at, "; %" PRIx64 "=%" PRIx64 " op %" PRIu64 " queued %.0f us ago, written %.0f, seen to be %" PRIx64 " %.0f", g_lwa[k].addr, g_lwa[k].data, g_lwa[k].seq,
			               now - g_lwa[k].queued, now - g_lwa[k].written, g_lwa[k].now, g_lwa[k].changed != 0 ? now - g_lwa[k].changed : -1.0);
	}
	return at;
}
// Labels wait here until the GPU has finished everything queued before them, in order. The list is empty whenever the
// back is idle (it flushes its open batch first), so nobody waits for a label that only later work would release.
#define LAB_MAX 4096
static struct { uint64_t seq, addr, data; uint32_t bytes, display; BcpsMtLabelFn write; double t, queued;
	uint64_t no, after; uint32_t asc, lane; } g_lab[LAB_MAX]; // no write: done. ASC: see LaneLabels
// BCPS_EXP_LABEL_LAG_US: every label comes that much later, as from a slower GPU. Nothing may break: a test for
// places where the game is told that work is finished before the labels of that work are written.

static uint32_t g_lab_r, g_lab_w;
// The answer of an occlusion query is a label like any other: DATA is the place the GPU wrote to, the number of counters (8 bytes
// every 16) in bits 32-39. Places the GPU has not written (it cannot be) and queries it was never given get VALUE, "all of it seen".
static uint64_t g_query[4]; // answered, of them with samples since the one before, not written, never given to the GPU
static uint64_t g_query_value;
static void QueryAnswer(uint64_t addr, uint64_t data, uint32_t bytes) {
	static uint64_t last;
	uint64_t        v[16], sum = 0;
	const uint32_t  n = (uint32_t)(data >> 32) & 0xff;
	if (!bytes || !n || n > 16) return;
	if (!bcps_native_query_read((uint32_t)data, v, n)) {
		g_query[2]++;
		for (uint32_t i = 0; i < n; i++) v[i] = g_query_value;
	}
	for (uint32_t i = 0; i < n; i++) sum += v[i] & ~(1ull << 63);
	g_query[0]++, g_query[1] += sum != last, last = sum;
	static int say = -1; // BCPS_NATIVE_QUERY_SAY=1: the samples of the first queries of every second
	if (say < 0) say = getenv("BCPS_NATIVE_QUERY_SAY") && *getenv("BCPS_NATIVE_QUERY_SAY") == '1';
	if (say && (addr & 8)) {
		static uint64_t frame;
		static uint32_t at;
		uint64_t        first = 0;
		for (uint32_t i = 0; i < n; i++) first += *(const uint64_t*)(uintptr_t)(addr - 8 + i * 16) & ~(1ull << 63);
		const uint64_t now = (uint64_t)(bcps_native_now_us() / 1e6);
		if (now != frame) frame = now, at = 0, fprintf(stderr, "\nNATIVE-QUERY-SAY second %" PRIu64 ":", now % 1000);
		if (at++ < 24) fprintf(stderr, " %#" PRIx64 "=%" PRIu64, addr - 8, sum - first);
	}
	for (uint32_t i = 0; i < n; i++) __atomic_store_n((uint64_t*)(uintptr_t)(addr + i * 16), v[i], __ATOMIC_RELEASE);
}
void bcps_mt_query_stats(uint64_t out[4]) { memcpy(out, g_query, sizeof(g_query)); }
// The game's compute queues have a ring of their own on the GPU (bcps_lane.h). Their labels are written as soon as that ring has done
// what came before them; in the list they keep their place, and only there they count as written for everything that relies on the
// order of all operations. ASC 1: to be written, 2: written ahead of its place.
static uint64_t g_asc_seq;  // the last operation of a compute queue that runs, or has to wait, among the draws
static int      g_over_say; // BCPS_NATIVE_LANE_SAY=2, in two frames of 256
static void AscBehind(int why, uint64_t seq) {
	g_asc_seq = seq;
	if (g_over_say && g_lab_frame % 256 < 2) fprintf(stderr, "NATIVE-BEHIND frame %u, %d: up to %" PRIu64 ", the GPU is at %" PRIu64 "\n", (unsigned)g_lab_frame, why, seq, g_gpu_done);
}
static uint32_t g_lab_lane, g_lane_r; // labels with ASC 1, where to look for the first of them
__thread uint32_t bcps_mt_asc;        // for the operations this thread queues
__thread uint64_t bcps_mt_label_no;   // the number of the label being queued or written
// The ring pays where a game's compute queues work by themselves (Horizon: 180 dispatches a frame, hardly a wait between the two
// kinds of queue). Where both wait for each other all the time (The Last of Us: 500 times a frame) each wait would cost a submission
// and a stop of the other ring, 21 ms instead of 17. So the waits are counted, in whatever way the queues run at present: at most one
// for eight dispatches, thirty frames long, and the ring is used; three frames with more, and all goes into the one stream again.
// The builders pass the waits on ten frames before that: what they have queued by then reaches back three frames at most.
static bool     g_lane_use;
static uint64_t g_over_n, g_over_ops; // dispatches that have passed others (OverRun), and how many operations each
uint32_t        bcps_mt_joins, bcps_mt_lane_soon; // atomic: waits counted by the command thread; they are to be queued
static uint32_t g_lane_cs; // dispatches of this frame
static void LaneFrame(uint64_t seq) {
	static int      say = -1, always;
	static uint32_t good, bad, n, seen;
	if (say < 0) say = getenv("BCPS_NATIVE_LANE_SAY") && *getenv("BCPS_NATIVE_LANE_SAY") > '0', g_over_say = say && *getenv("BCPS_NATIVE_LANE_SAY") == '2', always = getenv("BCPS_NATIVE_ASYNC_CS") && *getenv("BCPS_NATIVE_ASYNC_CS") == '2';
	const uint32_t jn = __atomic_exchange_n(&bcps_mt_joins, 0, __ATOMIC_RELAXED); // about this frame's
	const bool ok = g_lane_cs >= 8 && jn * 8 <= g_lane_cs;
	seen += g_lane_cs >= 8;
	if (ok) good++, bad = 0;
	else if (g_lane_cs >= 8) bad++, good = 0; // a frame without dispatches says nothing
	const bool use = (always && seen >= 30) || (g_lane_use ? bad < 3 : good >= 30);
	STORE(bcps_mt_lane_soon, use || good >= 20 || (always && seen >= 20));
	if (say && (use != g_lane_use || ++n % 600 == 0)) fprintf(stderr, "NATIVE-LANE ring %s: %u dispatches of compute queues, %u waits between the queues in this frame; %" PRIu64 " have passed %" PRIu64 " operations each\n", use ? "used" : "not used", g_lane_cs, jn, g_over_n, g_over_n ? g_over_ops / g_over_n : 0);
	if (use != g_lane_use) bcps_native_lane_join();
	if (!use || !g_lane_use) AscBehind(1, seq); // all of this frame's ran among the draws
	g_lane_use = use;
	g_lane_cs = 0;
}
static void LabelWrite(uint32_t i, int path) {
	if (g_tl_on) bcps_tl_add("told", g_lab[i].seq, bcps_native_now_us());
	if (g_lab[i].asc == 1) g_lab_lane--;
	if (g_lab[i].asc == 2) {
		g_lab[i].write(g_lab[i].addr, g_lab[i].data, 0); // its place has come
		return;
	}
	g_lab[i].write(g_lab[i].addr, g_lab[i].data, bcps_mt_label_ok(path, g_lab[i].addr, g_lab[i].data, g_lab[i].bytes, g_lab[i].seq));
}
static void LaneLabels(void) {
	if (!g_lab_lane) return;
	const uint64_t done = LOAD(g_gpu_done);
	const uint32_t ring = bcps_native_lane_done();
	if ((int32_t)(g_lane_r - g_lab_r) < 0) g_lane_r = g_lab_r;
	for (; g_lane_r != g_lab_w && g_lab_lane; g_lane_r++) {
		const uint32_t i = g_lane_r % LAB_MAX;
		if (g_lab[i].asc != 1 || !g_lab[i].write) continue;
		if (g_lab[i].lane > ring || g_lab[i].after > done) return;
		bcps_mt_label_no = g_lab[i].no;
		g_lab[i].write(g_lab[i].addr, g_lab[i].data, bcps_mt_label_ok(0, g_lab[i].addr, g_lab[i].data, g_lab[i].bytes, g_lab[i].seq) | BCPS_LABEL_AHEAD);
		g_lab[i].asc = 2, g_lab_lane--;
		if (g_tl_on) bcps_tl_add("told", g_lab[i].seq, bcps_native_now_us());
	}
}
// The game may go on with its next frame when nothing of this one can read or write its memory any more: our side has read
// the frame and the GPU has finished the last operation that uses guest memory in place. What is left, the end of the
// frame, works on copies (BCPS_NATIVE_SNAP) and targets. The frame's labels are written first: for the game it is finished.
static struct { uint64_t token, direct, end; BcpsMtLabelFn write; double t; } g_early;
static uint64_t g_direct_seq; // the last such operation
static struct { uint64_t n, ops; double wait; uint32_t why[16]; uint64_t what[16]; uint32_t cnt[16]; } g_early_st;
static uint32_t g_early_us;  // for TailTune: how long the game waited for the last frame, + 1; 0: used
static uint64_t g_early_ops; // and how many operations came after the last one that used its memory
#include "bcps_own.h"
static void EarlyWhy(uint32_t type, uint64_t what) { // what the last one was, for BCPS_NATIVE_GAP_DIAG
	int k = 0;
	while (k < 15 && g_early_st.cnt[k] && (g_early_st.why[k] != type || g_early_st.what[k] != what)) k++;
	g_early_st.why[k] = type, g_early_st.what[k] = what, g_early_st.cnt[k]++;
}
// All it writes is live targets or their HTILE: memory that only the GPU uses.
static bool TargetFill(const BcpsNativeCompute* c) {
	for (int i = 0; i < c->nbuffers; i++)
		if (!bcps_native_is_target(c->buffers[i].base, c->buffers[i].size)) return false;
	return true;
}
// Did the operation use the game's memory in place? A dispatch in memory that belongs to a live target does not count: only the GPU
// uses that (a game that clears its small targets with a shader, and not their fast clear).
static bool DirectTake(const BcpsNativeCompute* c) { // C: what it writes lies in live targets (TargetFill)
	if (!bcps_native_direct_take()) return false;
	const uint64_t (*info)[3];
	const int n = c ? bcps_native_direct_info(&info) : 0;
	if (!n || n >= BCPS_DIRECT_MAX) return true; // not more are kept, there may have been
	for (int i = 0; i < n; i++) {
		bool in = false;
		for (int k = 0; k < c->nbuffers && !in; k++) in = info[i][1] >= c->buffers[k].base && info[i][1] + info[i][2] <= c->buffers[k].base + c->buffers[k].size;
		if (!in) return true;
	}
	return false;
}
static uint32_t g_direct_type;
static uint64_t g_direct_what;
static struct { uint64_t seq, what, info[BCPS_DIRECT_MAX][3]; uint32_t type; int n; } g_dlog[256];
static uint32_t g_dlog_n;
static void EarlyStats(void) {
	if (g_early_st.n < 120) return;
	fprintf(stderr, "NATIVE-EARLY after the last use of guest memory: %.0f operations, waited %.2f ms;", (double)g_early_st.ops / g_early_st.n,
	        g_early_st.wait / g_early_st.n / 1000);
	for (int k = 0; k < 16 && g_early_st.cnt[k]; k++) fprintf(stderr, " %u:%016" PRIx64 "x%u", g_early_st.why[k], g_early_st.what[k], g_early_st.cnt[k]);
	int       changed;
	const int own = OwnCount(&changed);
	fprintf(stderr, "; of %d ranges that count %d are the GPU's own, %d the CPU writes\n", g_nown, own, changed);
	memset(&g_early_st, 0, sizeof(g_early_st));
	static int      shown;
	static uint64_t before;
	const bool      big = g_early.end - before > 120 * 1200; // a scene, not a menu
	before = g_early.end;
	if (!big || shown++ % 8) return; // now and then: everything of this frame's end that does it
	for (uint32_t i = g_dlog_n > 256 ? g_dlog_n - 256 : 0; i < g_dlog_n; i++) {
		const uint32_t k = i % 256;
		if (g_dlog[k].seq + 700 < g_early.end) continue;
		fprintf(stderr, "NATIVE-EARLY-OP -%" PRIu64 " %u:%016" PRIx64, g_early.end - g_dlog[k].seq, g_dlog[k].type, g_dlog[k].what);
		for (int j = 0; j < g_dlog[k].n; j++)
			fprintf(stderr, " %c %#" PRIx64 "+%" PRIu64, (char)g_dlog[k].info[j][0], g_dlog[k].info[j][1], g_dlog[k].info[j][2]);
		fprintf(stderr, "\n");
	}
}
static void EarlyRelease(void) {
	if (!g_early.token || LOAD(g_gpu_done) < g_early.direct) return;
	OwnRest(LOAD(g_gpu_done));
	for (uint32_t r = g_lab_r; r != g_lab_w; r++) {
		const uint32_t i = r % LAB_MAX;
		if (!g_lab[i].write || g_lab[i].display || g_lab[i].seq > g_early.end) continue;
		if (g_lab[i].write == QueryAnswer && g_lab[i].seq > LOAD(g_gpu_done)) continue; // the GPU has not counted yet
		LabelWrite(i, 0);
		if (g_lwa_on && !g_lab[i].display) LabelWatched(g_lab[i].addr, g_lab[i].data, g_lab[i].bytes, g_lab[i].seq, g_lab[i].queued);
		g_lab[i].write = NULL;
	}
	if (g_early.end > g_lab_done) STORE(g_lab_done, g_early.end);
	const double wait = bcps_native_now_us() - g_early.t;
	g_early_st.wait += wait;
	STORE(g_early_us, (uint32_t)wait + 1), STORE(g_early_ops, g_early.end - g_early.direct);
	if (g_tl_on) bcps_tl_add("early", g_early.direct, g_early.t); // from the end of the frame until its token is given back; what it waited for
	g_early.write(g_early.token, 1, 0);
	g_early.token = 0;
}
static void LabelsWrite(bool all) {
	EarlyRelease();
	const uint64_t done = LOAD(g_gpu_done);
	for (; g_lab_r != g_lab_w; g_lab_r++) {
		const uint32_t i = g_lab_r % LAB_MAX;
		if (!g_lab[i].write) continue; // written by EarlyRelease
		if (!all && g_lab[i].seq > done) return;
		if (g_lab_lag > 0) {
			while (all && bcps_native_now_us() - g_lab[i].t < g_lab_lag) Pause();
			if (!all && bcps_native_now_us() - g_lab[i].t < g_lab_lag) return;
			if (g_lab[i].bytes == 4 && g_lab[i].data < 16)
				fprintf(stderr, "NATIVE-LAB seq=%" PRIu64 " %#" PRIx64 "=%" PRIu64 " after %.0f us\n", g_lab[i].seq, g_lab[i].addr,
				        g_lab[i].data, bcps_native_now_us() - g_lab[i].t);
		}
		// Also with 0 bytes: a dropped label still counts as written.
		LabelWrite(i, 0);
		if (g_lwa_on && !g_lab[i].display) LabelWatched(g_lab[i].addr, g_lab[i].data, g_lab[i].bytes, g_lab[i].seq, g_lab[i].queued);
		if (g_lab[i].seq > g_lab_done) STORE(g_lab_done, g_lab[i].seq);
	}
}

// What a snapshot by the owner gives the front, published by the back at a frame end nobody waits for.
#define DIRTY_MAX 512
#define TV_MAX 1024
static struct {
	pthread_mutex_t mu;
	uint64_t        seq; // atomic; 0: none yet
	uint64_t        dirty[DIRTY_MAX][2], tv[TV_MAX / 2], tv_gen;
	int             ndirty, ntv;
} g_snap = {.mu = PTHREAD_MUTEX_INITIALIZER, .tv_gen = ~0ull};
static void SnapPut(uint64_t seq) {
	pthread_mutex_lock(&g_snap.mu);
	g_snap.ndirty = bcps_native_dirty_ranges(g_snap.dirty, DIRTY_MAX);
	const uint64_t gen = bcps_native_target_gen();
	if (gen != g_snap.tv_gen) g_snap.ntv = bcps_native_target_vas(g_snap.tv, TV_MAX / 2), g_snap.tv_gen = gen;
	STORE(g_snap.seq, seq);
	pthread_mutex_unlock(&g_snap.mu);
}

uint64_t bcps_mt_errors(void) { return __atomic_load_n(&g_s.errors, __ATOMIC_RELAXED); }
static void BackError(const char* what, uint64_t hash, const char* err) {
	const uint64_t n = __atomic_add_fetch(&g_s.errors, 1, __ATOMIC_RELAXED);
	if (n <= 32) fprintf(stderr, "NATIVE-TT %s %016" PRIx64 " failed: %s\n", what, hash, err);
}

// Seeding a new target needs the front's current shadPS4 state, so draws into targets the front has not seen run
// on the front (see bcps_mt_draw). A target the runtime dropped since then starts from zero here.
static bool LateTargets(void);
static int LateSeed(void* user, int kind, unsigned mrt, unsigned plane, uint64_t guest_va, unsigned w, unsigned h,
                    unsigned bpe, uint8_t* out, char* err, size_t errlen) {
	(void)user, (void)mrt, (void)out, (void)err, (void)errlen;
	if (LateTargets()) return 0;
	const uint64_t n = __atomic_add_fetch(&g_s.late_seeds, 1, __ATOMIC_RELAXED);
	if (n <= 4)
		fprintf(stderr, "NATIVE-TT late seed of %#" PRIx64 " kind=%d plane=%u %ux%u bpe=%u\n", guest_va, kind, plane, w, h,
		        bpe);
	return 0; // OUT is zeroed by the caller
}

static void RunPlanned(OpDraw* o, uint32_t slot) {
	char           err[512] = "";
	BcpsDrawPlan*  p = o->d.plan;
	uint32_t*      ib = (uint32_t*)(uintptr_t)o->d.ib;
	uint32_t*      tb = (uint32_t*)(uintptr_t)o->d.table;
	const uint32_t add = slot * (uint32_t)P4G_SLOT_STRIDE, add8 = add >> 8;
	const uint64_t va[3] = {bcps_native_code_va(o->d.code[0], o->d.code_dw[0]), bcps_native_code_va(o->d.code[1], o->d.code_dw[1]),
	                        o->d.code_hs ? bcps_native_code_va(o->d.code_hs, o->d.code_hs_dw) : 1};
	const bool     heap = va[0] && va[1] && va[2];
	for (int i = 0; i < p->npatch; i++) {
		const uint32_t pos = p->patch[i] & 0xffffff, kind = p->patch[i] >> 24;
		if (kind == P4G_REB_TABLE) {
			if (pos * 4 < o->table_bytes) tb[pos] += add;
			continue;
		}
		uint32_t* const w = p->pslot[i] != 0xffff ? &p->v[p->pslot[i]] : &ib[pos];
		if (kind == P4G_REB_ADDR) *w += add;
		else *w = heap ? (uint32_t)(va[kind - P4G_REB_VS] >> 8) : *w + add8;
	}
	o->d.code_in_heap = heap;
	o->d.table_bytes = o->table_bytes;
	o->d.va_slot = slot;
	if (bcps_native_draw(&o->d, err, sizeof(err))) BackError("draw", o->d.ps_hash, err);
}

static void RunDraw(OpDraw* o) {
	static uint8_t table[P4G_TABLE_FLAT];
	char     err[512] = "";
	uint32_t slot = 0;
	NP(0); // waiting, the ring and other operations
	if (bcps_native_prepare_slot(&slot, err, sizeof(err))) {
		BackError("slot", o->d.ps_hash, err);
		return;
	}
	NP(1); // the slot
	if (o->d.plan) {
		RunPlanned(o, slot);
		return;
	}
	if (o->npatch > 0) {
		// The ring entry belongs to this thread now: patch and fill the table in place.
		uint32_t*      ib = (uint32_t*)(uintptr_t)o->d.ib;
		uint32_t*      tb = (uint32_t*)(uintptr_t)o->d.table;
		const uint32_t add = slot * (uint32_t)P4G_SLOT_STRIDE, add8 = add >> 8;
		uint64_t       va[3] = {bcps_native_code_va(o->d.code[0], o->d.code_dw[0]), bcps_native_code_va(o->d.code[1], o->d.code_dw[1]),
		                        o->d.code_hs ? bcps_native_code_va(o->d.code_hs, o->d.code_hs_dw) : 1};
		const bool heap = va[0] && va[1] && va[2];
		for (int i = 0; i < o->npatch; i++) {
			const uint32_t pos = o->patch[i] & 0xffffff, kind = o->patch[i] >> 24;
			if (kind == P4G_REB_TABLE) tb[pos] += add;
			else if (kind == P4G_REB_ADDR) ib[pos] += add;
			else ib[pos] = heap ? (uint32_t)(va[kind - P4G_REB_VS] >> 8) : ib[pos] + add8;
		}
		o->d.code_in_heap = heap;
		o->d.table_bytes = o->table_bytes;
		o->d.va_slot = slot;
		NP(2); // the slot's addresses put in
		if (bcps_native_draw(&o->d, err, sizeof(err))) BackError("draw", o->d.ps_hash, err);
		NP(18); // the end of the draw
		return;
	}
	memcpy(table, o->d.table, o->table_bytes);
	memset(table + o->table_bytes, 0, sizeof(table) - o->table_bytes);
	if (p4g_rebase_slot((uint32_t*)(uintptr_t)o->d.ib, o->d.nib, table, o->table_bytes, slot) < 5) {
		BackError("rebase", o->d.ps_hash, "unexpected IB");
		return;
	}
	o->d.table = table;
	o->d.va_slot = slot;
	if (bcps_native_draw(&o->d, err, sizeof(err))) BackError("draw", o->d.ps_hash, err);
}

// A short draw the whole way: something about it needs what only bcps_native_draw does.
static uint64_t g_short_long;
static void ShortLong(OpShort* o, uint32_t slot) {
	static BcpsNativeDraw d;
	static uint32_t       ib[4096];
	static uint8_t        table[P4G_TABLE_FLAT];
	static P4gMeta        none;
	static const uint32_t zero[16];
	const BcpsShortDraw* const s = &o->s;
	BcpsTpl* const        t = s->t;
	char                  err[512] = "";
	if (!bcps_native_tpl_heap(t) || t->nib > sizeof(ib) / 4) {
		BackError("draw", t->nd.ps_hash, "the shader heap is full");
		return;
	}
	g_short_long++;
	memcpy(ib, t->ib, t->nib * 4);
	const uint32_t add = slot * (uint32_t)P4G_SLOT_STRIDE;
	uint32_t* const tl = ib + t->state;
	tl[t->tab[0]] += add, tl[t->fence] += add;
	if (t->tab[1] != t->tab[0]) tl[t->tab[1]] += add;
	uint32_t* const dw = tl + t->draw;
	dw[1] = s->w[0];
	if (s->indexed) dw[4] = s->w[1], dw[6] = s->w[2], dw[7] = s->w[3], dw[8] = s->w[4], dw[9] = s->w[5];
	else dw[3] = s->w[1];
	memcpy(table, s->table, s->table_bytes);
	d = t->nd;
	d.ib = ib, d.nib = t->nib, d.table = table, d.table_bytes = s->table_bytes, d.code_in_heap = true, d.va_slot = slot;
	d.meta[0] = d.meta[1] = &none, d.flat[0] = d.flat[1] = zero, d.nflat[0] = d.nflat[1] = 16; // the shaders' own words are in the arena
	d.images = s->images, d.nimages = (int)s->nimage, d.samplers = NULL, d.nsamplers = 0;
	d.hot = s->hot, d.index_va = s->index_va, d.index_size = s->index_size;
	d.num_indices = s->num_indices, d.num_instances = s->w[0], d.guest_sync = s->guest_sync;
	d.nwbuf = (uint8_t)s->nw;
	for (uint32_t i = 0; i < s->nw; i++) d.wbuf[i] = s->w_buf[i];
	if (bcps_native_draw(&d, err, sizeof(err))) BackError("draw", d.ps_hash, err);
}
static void RunShort(OpShort* o) {
	char     err[512] = "";
	uint32_t slot = 0;
	NP(0);
	if (bcps_native_prepare_slot(&slot, err, sizeof(err))) {
		BackError("slot", o->s.t->nd.ps_hash, err);
		return;
	}
	NP(1);
	const int rc = bcps_native_draw_short(&o->s, slot, err, sizeof(err));
	if (rc < 0) BackError("draw", o->s.t->nd.ps_hash, err);
	if (rc > 0) ShortLong(o, slot);
	NP(18);
}

void bcps_mt_tell(char* out, size_t size) {
	char st[400];
	bcps_native_stuck(st, sizeof(st));
	const uint32_t r = LOAD(g_lab_r), w = LOAD(g_lab_w);
	int at = snprintf(out, size, "queued up to %" PRIu64 ", done %" PRIu64 " (GPU %" PRIu64 "), early release %" PRIu64 " of %" PRIu64 "; %s; labels to write %u:", LOAD(g_pub), LOAD(g_done), LOAD(g_gpu_done),
	                  (uint64_t)g_early.token, g_early.end, st, w - r);
	for (uint32_t i = r; i != w && i - r < 12 && at > 0 && (size_t)at < size; i++)
		at += snprintf(out + at, size - (size_t)at, " %" PRIx64 "=%" PRIx64 "%s after %" PRIu64, g_lab[i % LAB_MAX].addr, g_lab[i % LAB_MAX].data, g_lab[i % LAB_MAX].write ? "" : " (written)", g_lab[i % LAB_MAX].seq);
	if (at > 0 && (size_t)at < size) at += LabelWatchTell(out + at, size - (size_t)at);
}
// What the game gives its compute queues runs beside the graphics on the PS4, at once. Here it stood behind all draws that this thread had
// still to hand in: Horizon gives the first skinning of a frame away 4 ms before the last draw of the frame before is recorded, waits
// for it, and only then goes on. So dispatches that write buffers alone, copies, and the labels behind them, pass the draws: between two operations they
// go to the compute ring, in their own order. Everything else of these queues waits for its place, and so does what comes after it: a
// wait for the graphics (OP_JOIN), dispatches that write pictures, and programs that
// did not get to the ring by themselves lately.
// At its place in the queue such an operation only counts: for everything that relies on the order of all of them it happens there.
// BCPS_NATIVE_OVERTAKE=0 or 2000 in DIR/off: off.
#define OVER_RUN 1  // has run
#define OVER_TOLD 2 // the label is written
static Op*      g_over_lab[256]; // labels run, not yet written
static uint32_t g_over_lr, g_over_lw;
static bool OverOn(void) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_OVERTAKE") && *getenv("BCPS_NATIVE_OVERTAKE") == '0');
	return on && !(bcps_native_live() & 0x22000) && g_lane_use && g_labpoll && bcps_native_lane_on();
}
static void OverLabels(void) { // as LaneLabels
	const uint32_t ring = bcps_native_lane_done();
	for (; g_over_lr != g_over_lw; g_over_lr++) {
		OpLabel* const o = (OpLabel*)g_over_lab[g_over_lr % 256];
		if (o->op.over & OVER_TOLD) continue;
		if (o->op.piece > ring) return;
		bcps_mt_label_no = o->no;
		o->write(o->addr, o->data, bcps_mt_label_ok(0, o->addr, o->data, o->bytes, o->op.seq) | BCPS_LABEL_AHEAD);
		o->op.over |= OVER_TOLD;
		if (g_tl_on) bcps_tl_add("told", o->op.seq, bcps_native_now_us());
	}
}
static void OverNo(int why, const Op* op, uint64_t what) { // BCPS_NATIVE_LANE_SAY=2: what stood in the way, once for each operation
	static uint64_t last;
	if (!g_over_say || op->seq == last) return;
	last = op->seq;
	if (g_lab_frame % 256 < 2) fprintf(stderr, "NATIVE-OVER frame %u op %" PRIu64 " type %u waits: %d, %" PRIx64 "\n", (unsigned)g_lab_frame, op->seq, op->type, why, what);
}
static void OverRun(uint64_t next) { // NEXT: the operation whose turn it is
	int          n = 0;
	const double t0 = g_tl_on ? bcps_native_now_us() : 0;
	while (g_over_r != LOAD(g_over_w)) {
		Op* const op = g_overq[g_over_r % OVER_MAX];
		if (op->seq < next + 16) break; // its place has as good as come
		if (!n && !OverOn()) break;
		if (!n && LOAD(g_gpu_done) < g_asc_seq) {
			bcps_native_set_op(next - 1);
			PublishGpu(next - 1);
			if (LOAD(g_gpu_done) < g_asc_seq) { OverNo(7, op, g_asc_seq); break; }
		}
		bcps_native_set_op(next);
		if (op->type == OP_COMPUTE) {
			OpCompute* const o = (OpCompute*)op;
			const int why = !LOAD(o->ready) ? 1 : !o->c.nbuffers ? 2 : o->c.nwimages ? 3 : o->c.indirect_va ? 4 : !bcps_native_lane_likes((uint32_t)o->c.prog_hash) ? 5 : 0;
			if (why) { OverNo(why, op, o->c.prog_hash); break; }
			bool own = false;
			for (int i = 0; i < o->c.nbuffers && !own; i++) own = OwnTouches(o->c.buffers[i].base, o->c.buffers[i].size);
			if (own) { OverNo(6, op, o->c.prog_hash); break; }
			bcps_native_over(n++ == 0 ? 1 : 2);
			char err[512] = "";
			o->c.lane = 1;
			TableOpen(o);
			if (bcps_native_compute(&o->c, err, sizeof(err))) BackError("compute", o->c.prog_hash, err);
			const bool took = bcps_native_lane_took();
			op->piece = DirectTake(NULL) || o->c.nbuffers;
			op->over = OVER_RUN;
			g_over_n++, g_over_ops += op->seq - next;
			STORE(g_over_r, g_over_r + 1);
			if (!took) { // among the draws: what follows waits for it
				AscBehind(2, next);
				break;
			}
		} else if (op->type == OP_LABEL) {
			if (g_over_lw - g_over_lr >= 256) { OverNo(8, op, 0); break; }
			op->piece = bcps_native_lane_due();
			op->over = OVER_RUN;
			g_over_lab[g_over_lw++ % 256] = op;
			STORE(g_over_r, g_over_r + 1);
		} else if (op->type == OP_DMA && !op->piece) { // PIECE: tried, not possible
			OpDma* const o = (OpDma*)op;
			char         err[512] = "";
			if (OwnTouches(o->dst, o->bytes)) { OverNo(6, op, 0); break; }
			op->piece = 1;
			bcps_native_over(n++ == 0 ? 1 : 2);
			const int rc = bcps_native_gpu_dma(o->dst, o->src, o->bytes, o->value, true, err, sizeof(err));
			if (rc < 0) BackError("dma", o->dst, err);
			(void)DirectTake(NULL);
			if (!rc) { OverNo(11, op, 0); break; }
			op->over = OVER_RUN;
			STORE(g_over_r, g_over_r + 1);
			if (!bcps_native_lane_took()) {
				AscBehind(3, next);
				break;
			}
		} else { OverNo(9, op, op->type); break; }
	}
	if (!n) return;
	bcps_native_over(0), (void)bcps_native_lane_kick();
	if (g_tl_on) bcps_tl_add("over", (uint64_t)n, t0);
}
static void* BackMain(void* arg) {
	(void)arg;
#ifdef __linux__
	pthread_setname_np(pthread_self(), "BCPS:Native");
#endif
	bcps_tl_thread('N');
	uint64_t done = LOAD(g_done), ahead = ~0ull;
	for (;;) {
		if (LOAD(g_pub) == done) {
			const double t0 = bcps_native_now_us();
			BCPS_WAIT_WHILE(&g_pub, LOAD(g_pub) == done && bcps_native_now_us() - t0 < SPIN_US)
			while (LOAD(g_pub) == done) {
				const uint32_t w = LOAD(g_wake_back);
				STORE(g_back_sleeps, 1);
				if (LOAD(g_pub) == done) FutexWait(&g_wake_back, w);
				STORE(g_back_sleeps, 0);
			}
		}
		const double t0 = bcps_native_now_us();
		double       got = t0; // when its builder was done with it
		Op* op = (Op*)(g_ring + g_tail % RING_BYTES);
		if (op->type == OP_WRAP) {
			STORE(g_tail, g_tail + op->bytes);
			op = (Op*)(g_ring + g_tail % RING_BYTES);
		}
		const uint32_t type = op->type;
		bool           in_target = false; // a dispatch that writes nothing but live targets, as they are before it: a fill takes their place
		char err[512] = "";
		if (g_prefetch && LOAD(g_pub) > op->seq) {
			// Another core wrote the next operation: fetch it now, while this one runs, and the head of the one behind it, so
			// that looking there the next time does not wait either.
			const uint8_t* nx = g_ring + (g_tail + op->bytes) % RING_BYTES;
			const uint32_t nt = ((const Op*)nx)->type;
			if (nt != OP_WRAP && LOAD(g_pub) > op->seq + 1) __builtin_prefetch(g_ring + (g_tail + op->bytes + ((const Op*)nx)->bytes) % RING_BYTES, 0, 3);
			if (nt == OP_SHORT) {
				const OpShort* const n = (const OpShort*)nx;
				if (LOAD(n->ready)) {
					for (uint32_t o = 64; o < n->hot; o += 64) __builtin_prefetch(nx + o, 0, 3);
					for (uint32_t o = 0; o < n->nbody; o += 64) __builtin_prefetch(n->body + o, 0, 3);
					const uint8_t* const t = (const uint8_t*)n->s.t; // its middle, the draw without anything of its own, is seldom looked at
					for (uint32_t o = 0; o < offsetof(BcpsTpl, patch); o += 64) __builtin_prefetch(t + o, 0, 3);
					for (uint32_t o = offsetof(BcpsTpl, last); o < sizeof(BcpsTpl); o += 64) __builtin_prefetch(t + o, 0, 3);
					ahead = g_tail + op->bytes;
				}
			} else if (nt != OP_WRAP && (nt != OP_DRAW || LOAD(((const OpDraw*)nx)->ready)) && (nt != OP_COMPUTE || LOAD(((const OpCompute*)nx)->ready))) {
				const uint32_t nb = ((const Op*)nx)->bytes < 16384 ? ((const Op*)nx)->bytes : 16384;
				for (uint32_t o = 64; o < nb; o += 64) __builtin_prefetch(nx + o, 1, 2); // to write: the table and the IB get their last words here
				ahead = g_tail + op->bytes;
			}
		}
		if (g_over_lr != g_over_lw && !(op->seq & 3)) OverLabels();
		if (g_over_r != LOAD(g_over_w) && g_overq[g_over_r % OVER_MAX]->seq >= op->seq + 16) OverRun(op->seq);
		const bool over = op->over & OVER_RUN;
		if (op->asc && !over) STORE(g_over_r, g_over_r + 1); // its place has come first
		bcps_native_set_op(op->seq);
		if (!op->asc || (type != OP_COMPUTE && type != OP_LABEL)) (void)bcps_native_lane_kick();
		const bool beside = op->asc && type != OP_COMPUTE && type != OP_LABEL && type != OP_JOIN && type != OP_FRAME && type != OP_DISPLAY; // a copy or write of a compute queue
		const bool lane_dma = type == OP_DMA && op->asc && !over && OverOn(); // see bcps_native_gpu_dma
		if (lane_dma && LOAD(g_gpu_done) < g_asc_seq) PublishGpu(op->seq - 1);
		if (beside && !over && !(lane_dma && LOAD(g_gpu_done) >= g_asc_seq)) bcps_native_lane_join(), AscBehind(4, op->seq);
		switch (type) {
		case OP_DRAW:
			if (!LOAD(((OpDraw*)op)->ready)) {
				BCPS_WAIT_WHILE(&((OpDraw*)op)->ready, !LOAD(((OpDraw*)op)->ready))
				got = bcps_native_now_us();
			}
			if (g_keys && g_tail != ahead) // not ready in time for the look ahead: all lines at once, not one by one
				for (uint32_t o = 0; o < op->bytes; o += 64) __builtin_prefetch((const uint8_t*)op + o, 1, 3);
			for (int i = 0; i < ((OpDraw*)op)->d.nwbuf; i++) OwnBefore(((OpDraw*)op)->d.wbuf[i].base, ((OpDraw*)op)->d.wbuf[i].size, op->seq);
			bcps_native_hx_scene(((OpDraw*)op)->d.scene);
			RunDraw((OpDraw*)op);
			break;
		case OP_SHORT: {
			OpShort* const o = (OpShort*)op;
			if (!LOAD(o->ready)) {
				BCPS_WAIT_WHILE(&o->ready, !LOAD(o->ready))
				got = bcps_native_now_us();
			}
			if (g_tail != ahead) {
				for (uint32_t k = 64; k < o->hot; k += 64) __builtin_prefetch((const uint8_t*)op + k, 0, 3);
				for (uint32_t k = 0; k < o->nbody; k += 64) __builtin_prefetch(o->body + k, 0, 3);
			}
			for (uint32_t k = 0; k < o->s.t->nib * 4; k += 64) __builtin_prefetch((const uint8_t*)o->s.t->ib + k, 0, 3);
			for (uint32_t i = 0; i < o->s.nw; i++) OwnBefore(o->s.w_buf[i].base, o->s.w_buf[i].size, op->seq);
			RunShort(o);
			break;
		}
		case OP_COMPUTE: {
			OpCompute* o = (OpCompute*)op;
			if (over) {
				g_lane_cs++;
				break;
			}
			if (!LOAD(o->ready)) {
				BCPS_WAIT_WHILE(&o->ready, !LOAD(o->ready))
				got = bcps_native_now_us();
			}
			if (g_tail != ahead) // as for a draw
				for (uint32_t k = 0; k < op->bytes && k < 16384; k += 64) __builtin_prefetch((const uint8_t*)op + k, 1, 3);
			NP(0);
			in_target = o->c.nbuffers && TargetFill(&o->c);
			for (int i = 0; i < o->c.nbuffers; i++) OwnBefore(o->c.buffers[i].base, o->c.buffers[i].size, op->seq);
			if (op->asc) g_lane_cs++;
			if (op->asc && g_lane_use && g_labpoll && bcps_native_lane_on()) {
				if (LOAD(g_gpu_done) < g_asc_seq) PublishGpu(op->seq - 1);
				o->c.lane = LOAD(g_gpu_done) >= g_asc_seq && !(bcps_native_live() & 0x20000) ? 1 : 2;
			}
			int way = o->c.sh ? bcps_native_compute_short(&o->c, err, sizeof(err)) : 1;
			if (way > 0) TableOpen(o), way = bcps_native_compute(&o->c, err, sizeof(err));
			if (way) BackError("compute", o->c.prog_hash, err);
			if (o->c.lane && !bcps_native_lane_took()) AscBehind(5, op->seq);
			NP(19); // a dispatch
			break;
		}
		case OP_JOIN: // the queue has waited for a label of the other kind of queue that is still to be written
			if (op->asc) AscBehind(6, op->seq - 1), bcps_native_op_quiet();
			else bcps_native_lane_join();
			break;
		case OP_NOTE: {
			const OpNote* o = (const OpNote*)op;
			if (bcps_native_note_guest_write(o->base, o->size, err, sizeof(err))) BackError("note", o->base, err);
			break;
		}
		case OP_GDS: {
			const OpGds* o = (const OpGds*)op;
			if (o->dst > 65536) OwnBefore(o->dst, o->bytes, op->seq);
			if (bcps_native_gds_op(o->kind, o->dst, o->src, o->bytes, o->value, err, sizeof(err))) BackError("gds", o->dst, err);
			break;
		}
		case OP_QUERY: {
			const OpQuery* o = (const OpQuery*)op;
			OwnBefore(o->dst, o->n * 16, op->seq);
			const int place = bcps_native_query(err, sizeof(err));
			g_query_value = o->value;
			if (place < 0) {
				g_query[3]++;
				for (uint32_t k = 0; k < o->n; k++) __atomic_store_n((uint64_t*)(uintptr_t)(o->dst + k * 16), o->value, __ATOMIC_RELEASE);
				break;
			}
			const uint32_t i = g_lab_w++ % LAB_MAX;
			memset(&g_lab[i], 0, sizeof(g_lab[i]));
			g_lab[i].seq = op->seq, g_lab[i].addr = o->dst, g_lab[i].data = (uint32_t)place | (uint64_t)o->n << 32;
			g_lab[i].bytes = 8, g_lab[i].write = QueryAnswer;
			if (g_lab_lag > 0) g_lab[i].t = bcps_native_now_us();
			break;
		}
		case OP_FLUSH:
			if (bcps_native_flush(err, sizeof(err))) BackError("flush", 0, err);
			break;
		case OP_LABEL: {
			const OpLabel* o = (const OpLabel*)op;
			const uint64_t synced = bcps_native_ops();
			bcps_native_label_sync(), bcps_native_op_quiet();
			const uint32_t i = g_lab_w++ % LAB_MAX;
			g_lab[i].seq = op->seq, g_lab[i].addr = o->addr, g_lab[i].data = o->data;
			g_lab[i].bytes = o->bytes, g_lab[i].write = o->write, g_lab[i].display = 0;
			g_lab[i].asc = 0, g_lab[i].no = o->no;
			if (over) {
				if (!(op->over & OVER_TOLD)) g_over_lr++, g_lab_lane++; // the oldest of them
				g_lab[i].asc = op->over & OVER_TOLD ? 2 : 1, g_lab[i].lane = op->piece, g_lab[i].after = 0;
			} else if (op->asc && g_lane_use && g_labpoll && bcps_native_lane_on()) { // LABEL_SYNC may have queued copies: they come first
				const uint32_t n = bcps_native_lane_due();
				if (synced != bcps_native_ops()) AscBehind(7, op->seq);
				g_lab[i].asc = 1, g_lab[i].lane = n, g_lab[i].after = g_asc_seq, g_lab_lane++;
			}
			if (g_lwa_on) g_lab[i].queued = bcps_native_now_us();
			if (g_lab_lag > 0) g_lab[i].t = bcps_native_now_us();
			break;
		}
		case OP_DISPLAY: { // addr: guest address, data: target expected there, bytes: token
			const OpLabel* o = (const OpLabel*)op;
			uint64_t       uid = 0;
			if (o->bytes >> 31) { // a frame everything of which has been read
				if (bcps_native_haz_snap()) g_haz_seq = op->seq;
				if (o->addr) { // see g_early
					while (g_early.token) PublishGpu(op->seq), EarlyRelease(); // the frame before, not in practice
					g_early.token = o->bytes, g_early.direct = g_direct_seq, g_early.end = op->seq, g_early.write = o->write;
					OwnFrame(op->seq);
					g_early.t = bcps_native_now_us(), g_early_st.n++, g_early_st.ops += op->seq - g_direct_seq;
					EarlyWhy(g_direct_type, g_direct_what);
					EarlyStats();
					if (bcps_native_kick(err, sizeof(err))) BackError("kick", 0, err);
					break;
				}
				o->write(o->bytes, 1, 0);
				break;
			}
			if (o->addr) bcps_native_hx_shown(o->bytes, o->addr, LOAD(bcps_hx_scene_at[o->bytes & 63]));
			const bool     ok = !o->addr || (!bcps_native_display_uid(o->addr, &uid) && uid == o->data);
			const uint32_t i = g_lab_w++ % LAB_MAX;
			g_lab[i].seq = op->seq, g_lab[i].addr = o->bytes, g_lab[i].data = ok;
			g_lab[i].bytes = 0, g_lab[i].write = o->write, g_lab[i].display = 1, g_lab[i].asc = 0;
			if (g_lab_lag > 0) g_lab[i].t = bcps_native_now_us();
			if (bcps_native_kick(err, sizeof(err))) BackError("kick", 0, err);
			break;
		}
		case OP_ROWS: {
			const OpRows*   o = (const OpRows*)op;
			const uint32_t* runs = (const uint32_t*)(o + 1);
			const uint8_t*  data = (const uint8_t*)(runs + o->nrun * 2);
			OwnBefore(o->dst, o->span, op->seq);
			const int       rc = bcps_native_gpu_rows(o->dst, o->span, runs, o->nrun, data, o->bytes, err, sizeof(err));
			if (rc < 0) BackError("rows", o->dst, err);
			if (!rc) { // earlier readers finish, then the CPU writes
				if (bcps_native_flush(err, sizeof(err))) BackError("flush", 0, err);
				for (uint32_t i = 0; i < o->nrun; data += runs[i * 2 + 1], i++) {
					const uint64_t to = o->dst + runs[i * 2];
					if (bcps_native_host_copy(to, (uint64_t)(uintptr_t)data, runs[i * 2 + 1])) BackError("rows", to, "write");
					if (bcps_native_note_guest_write(to, runs[i * 2 + 1], err, sizeof(err))) BackError("note", to, err);
				}
			}
			break;
		}
		case OP_DMA: {
			const OpDma* o = (const OpDma*)op;
			if (over) break;
			OwnBefore(o->dst, o->bytes, op->seq);
			const bool   lane = lane_dma && g_asc_seq != op->seq;
			const int    rc = bcps_native_gpu_dma(o->dst, o->src, o->bytes, o->value, lane, err, sizeof(err));
			if (lane && !bcps_native_lane_took()) AscBehind(8, op->seq);
			if (rc < 0) BackError("dma", o->dst, err);
			if (!rc && (o->src ? bcps_native_cp_copy(o->dst, o->src, o->bytes, false, false, err, sizeof(err)) : bcps_native_cp_fill(o->dst, o->bytes, o->value, false, err, sizeof(err))))
				BackError("dma", o->dst, err);
			break;
		}
		case OP_FRAME: {
			LaneFrame(op->seq);
			const OpFrame* o = (const OpFrame*)op;
			bcps_native_frame_end();
			g_lab_frame++;
			SnapPut(op->seq);
			if (o->after) o->after();
			break;
		}
		default: break;
		}
		const BcpsNativeCompute* const cs = type == OP_COMPUTE && !over ? &((OpCompute*)op)->c : NULL;
		const bool reads = over ? type == OP_COMPUTE && op->piece : DirectTake(in_target ? cs : NULL);
		const BcpsNativeBuffer* const w = cs ? cs->buffers : type == OP_DRAW ? ((OpDraw*)op)->d.wbuf : type == OP_SHORT ? ((OpShort*)op)->s.w_buf : NULL;
		const int  nw = in_target ? 0 : cs ? cs->nbuffers : type == OP_DRAW ? ((OpDraw*)op)->d.nwbuf : type == OP_SHORT ? (int)((OpShort*)op)->s.nw : 0;
		bool       direct = reads || nw;
		if (direct) {
			const uint64_t (*used)[3];
			const int n = bcps_native_direct_info(&used);
			int own = over ? 0 : OwnOnly(used, reads ? n : 0, w, nw, op->seq);
			if (cs && nw && !cs->gpu_part) own = 0;
			direct = own != 2;
			if (!own) g_own_hard = op->seq;
		}
		if (direct || type == OP_ROWS || type == OP_DMA || type == OP_GDS) {
			if (!direct) g_own_hard = op->seq;
			g_direct_seq = op->seq, g_direct_type = type;
			g_direct_what = type == OP_DRAW ? ((OpDraw*)op)->d.ps_hash : type == OP_SHORT ? ((OpShort*)op)->s.t->nd.ps_hash : type == OP_COMPUTE ? ((OpCompute*)op)->c.prog_hash : 0;
			const uint32_t k = g_dlog_n++ % 256;
			g_dlog[k].seq = op->seq, g_dlog[k].type = type, g_dlog[k].what = g_direct_what;
			const uint64_t (*info)[3];
			g_dlog[k].n = bcps_native_direct_info(&info);
			if (type == OP_COMPUTE && ((OpCompute*)op)->c.nbuffers && g_dlog[k].n < BCPS_DIRECT_MAX) {
				const BcpsNativeCompute* c = &((OpCompute*)op)->c;
				memcpy(g_dlog[k].info, info, sizeof(g_dlog[k].info));
				g_dlog[k].info[g_dlog[k].n][0] = 'W', g_dlog[k].info[g_dlog[k].n][1] = c->buffers[0].base, g_dlog[k].info[g_dlog[k].n++][2] = c->buffers[0].size;
			} else memcpy(g_dlog[k].info, info, sizeof(g_dlog[k].info));
		}
		NP(20); // after an operation
		const double op_us = bcps_native_now_us() - t0; // type 1 is a draw; the wait for its copy is in it
		static uint32_t slow_said;
		static uint64_t slow_from;
		if (op_us > bcps_native_slow_us(&slow_from) && slow_said < 400 && g_lab_frame >= slow_from) {
			char pieces[512];
			slow_said++, bcps_native_slow_say(pieces, sizeof(pieces));
			fprintf(stderr, "SLOW-NATIVE frame=%u type=%u what=%016llx %.2f ms, %.2f of it for its builder:%s\n", (unsigned)g_lab_frame, type,
				(unsigned long long)(type == OP_DRAW ? ((OpDraw*)op)->d.ps_hash : type == OP_SHORT ? ((OpShort*)op)->s.t->nd.ps_hash : type == OP_COMPUTE ? ((OpCompute*)op)->c.prog_hash : 0), op_us / 1000,
				(got - t0) / 1000, pieces);
		}
		bool force = false;
		if (g_lab_r != g_lab_w && !g_labpoll && LOAD(g_pub) == op->seq) {
			g_s.lab_flush++;
			if (bcps_native_flush(err, sizeof(err))) force = true, BackError("label flush", 0, err);
		}
		// Full: the next label takes the place of the oldest one, so that has to be written first. Without this it was lost,
		// and a game that hands in more labels at once than the list holds (one for each skinned mesh) waited for it for good.
		if (g_lab_w - g_lab_r == LAB_MAX) {
			const double tf = bcps_native_now_us();
			(void)bcps_native_lane_kick(); // the oldest may stand behind a dispatch that was held back (bcps_native_lane_due)
			g_s.lab_flush++;
			for (bool kicked = false; g_labpoll && bcps_native_now_us() - tf < 5e5;) {
				PublishGpu(op->seq);
				LabelsWrite(false);
				LaneLabels();
				if (g_lab_w - g_lab_r < LAB_MAX) break;
				if (bcps_native_kick_due() || (!kicked && !bcps_native_gpu_busy())) {
					kicked = true;
					if (bcps_native_kick(err, sizeof(err))) BackError("kick", 0, err);
				}
				BcpsRest(3);
			}
			if (g_lab_w - g_lab_r == LAB_MAX) {
				if (bcps_native_flush(err, sizeof(err))) force = true, BackError("label flush", 0, err);
				PublishGpu(op->seq);
				LabelsWrite(force);
			}
		}
		// Reading a fence is a slow uncached read: not after every operation but every 40 us. With nothing left to do, the wait below reads them.
		static double published;
		// Where no label waits for it, four times as seldom.
		if (!g_labpoll || type == OP_FLUSH || type == OP_FRAME || t0 + op_us - published > (g_lab_r != g_lab_w || g_early.token ? 40 : 160))
			PublishGpu(op->seq), published = t0 + op_us;
		LabelsWrite(force);
		if (LOAD(g_pub) == op->seq) (void)bcps_native_lane_kick();
		if (g_lab_lane && (!(op->seq & 3) || LOAD(g_pub) == op->seq)) LaneLabels();
		NP(21); // fences and labels
		if (g_labpoll && (g_lab_r != g_lab_w || g_early.token) && LOAD(g_pub) == op->seq) {
			// The guest may be waiting for one of these. g_done stays behind: the front must not own the runtime yet.
			// A submission costs 80 us of the kernel's time, so while the GPU still has work the open batch waits:
			// submitting after every operation the builders deliver made a slow state that kept itself going.
			const double tp = bcps_native_now_us();
			bool         kicked = false;
			bool told = false;
			while ((g_lab_r != g_lab_w || g_early.token) && LOAD(g_pub) == op->seq) {
				force = false;
				static uint32_t early_told; // the first ones already after 80 ms: a frame that stands is worth a line
				if (!told && bcps_native_now_us() - tp > (early_told < 40 ? 8e4 : 4e5)) { // a game may take this for a GPU that hangs
					told = true, early_told++;
					char st[1200];
					bcps_mt_tell(st, sizeof(st));
					fprintf(stderr, "NATIVE-STUCK %s\n", st);
				}
				if (bcps_native_kick_due() || (!kicked && (!g_kick_idle || !bcps_native_gpu_busy()))) {
					kicked = true;
					if (bcps_native_kick(err, sizeof(err))) BackError("kick", 0, err);
				}
				if (bcps_native_now_us() - tp > 2e6 && bcps_native_flush(err, sizeof(err)))
					force = true, BackError("label flush", 0, err);
				PublishGpu(op->seq);
				LabelsWrite(force);
				LaneLabels();
				BcpsArm(&g_pub); // and the GPU's fences every few microseconds
				if (LOAD(g_pub) == op->seq) BcpsWait(3);
			}
			if (g_tl_on) bcps_tl_add("labpoll", op->seq, tp);
			NP(22); // waiting for the GPU with nothing to do
		}
		if (g_tl_on) {
			static const char* const nm[] = {"wrap", "draw", "compute", "note", "flush", "label", "stop", "gds", "nframe", "display", "rows", "dma", "draw", "join", "query"};
			bcps_tl_add(nm[type], type == OP_COMPUTE ? ((OpCompute*)op)->c.prog_hash & 0xffffffff : op->seq, t0);
			if ((type == OP_DRAW || type == OP_SHORT) && bcps_native_now_us() - t0 > 5) // the dear ones, by program
				bcps_tl_add(type == OP_DRAW ? "D.full" : "D.short", (type == OP_DRAW ? ((OpDraw*)op)->d.ps_hash : ((OpShort*)op)->s.t->nd.ps_hash) & 0xffffffff, t0);
		}
		g_s.back_us += bcps_native_now_us() - t0;
		__atomic_store_n(&g_tail, g_tail + op->bytes, __ATOMIC_RELEASE); // a full barrier here cost 0.2 us for each operation
		done = op->seq;
		__atomic_store_n(&g_done, done, __ATOMIC_RELEASE);
		if (LOAD(g_front_sleeps)) {
			__atomic_add_fetch(&g_wake_front, 1, __ATOMIC_SEQ_CST);
			FutexWake(&g_wake_front);
		}
		if (type == OP_STOP) return NULL;
	}
}

// ---- the front ---------------------------------------------------------------------------------------------

static uint64_t g_front_frame = 1;
static bool DiagFrame(void) {
	static long long want = -2;
	if (want == -2) want = getenv("BCPS_NATIVE_TT_ROWDIAG") ? atoll(getenv("BCPS_NATIVE_TT_ROWDIAG")) : -1;
	return want >= 0 && g_front_frame == (uint64_t)want;
}

// Direct-mapped by address: 4 KiB granules over a 1 GiB window for short ranges, 64 KiB over 4 GiB for long ones.
// Two addresses sharing an entry only cost a needless flush.
#define RD_BITS 18
#define RD_LONG (32u << 10)
// Every builder keeps tables of its own (BCPS_NATIVE_SHORT_TURN=1: it fills them after it has passed its turn on); without
// that the lines of one table moved between their cores with every draw, in the only part that cannot run in parallel.
#define RD_OWNERS 8
static struct {
	uint32_t p0[1u << RD_BITS], p1[1u << 16]; // pages of 4 KB, pages of 64 KB
} g_rdt[RD_OWNERS];
static __thread int t_rd = RD_OWNERS - 1; // builder number, the last one: any other thread
static uint32_t     g_rd_users;           // bit i: table i has entries
static void (*g_reads_wait)(void);        // until every operation before this one has noted its reads
static void (*g_take_turn)(void);
void bcps_mt_builder(int id, void (*take_turn)(void), void (*reads_wait)(void)) {
	t_rd = id, g_take_turn = take_turn, g_reads_wait = reads_wait;
}

// The tables only filter: constants of different draws share a page all the time. The answer comes from the exact
// ranges, newest last; if an unfinished one was overwritten here, the filter's answer stands.
#ifndef RDLOG
#define RDLOG (1u << 16)
#endif
static struct { uint64_t base, end, seq; } g_rdlog[RD_OWNERS][RDLOG];
// The tables hold the low 32 bits of an operation's number. A plain difference took what was 2 thousand million operations old (two hours of
// Horizon, at a page nobody had read since) for something still to come. What is really on its way is never this many ahead.
#define RD_AHEAD (1u << 24)
static inline bool RdAfter(uint32_t seq, uint32_t done) { return seq - done - 1 < RD_AHEAD; }
static struct { uint64_t n; uint8_t pad[56]; } g_rdlog_n[RD_OWNERS];
// The lists of pictures are looked through only when somebody writes (ReaderBusy): they are long and seldom change.
bool bcps_tables_busy(uint64_t base, uint64_t size, uint32_t done) __attribute__((weak));
static void NoteTable(const BcpsTexTable* t, uint64_t seq) {
	uint32_t* const at = &((BcpsTexTable*)(uintptr_t)t)->read_seq;
	uint32_t        old = __atomic_load_n(at, __ATOMIC_RELAXED);
	const uint32_t  s = (uint32_t)seq ? (uint32_t)seq : 1;
	while ((!old || (s != old && !RdAfter(old, s))) && !__atomic_compare_exchange_n(at, &old, s, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
}
// Volumes of many MB that hundreds of dispatches of a frame read: kept as ranges, with the newest reader each, beside the
// tables, which take a word for every 64 KB. Only the owner writes; SEQ goes to 0 first when an entry changes its range, after
// the old range has gone to the tables.
#ifndef RD_BIG
#define RD_BIG (4u << 20)
#endif
#define RD_BIGS 16
static struct { _Alignas(64) uint64_t base, end, seq; } g_rdbig[RD_OWNERS][RD_BIGS];
static uint32_t g_rdbig_n[RD_OWNERS], g_rdbig_at[RD_OWNERS]; // used, next to go
static void NoteReadIn(uint64_t base, uint64_t size, uint64_t seq);
static void NoteReadBig(uint64_t base, uint64_t size, uint64_t seq) {
	const int w = t_rd;
	if (!g_rdbig_n[w] && !g_rdlog_n[w].n) __atomic_or_fetch(&g_rd_users, 1u << w, __ATOMIC_SEQ_CST);
	if (!seq) seq = 1;
	for (uint32_t i = 0; i < g_rdbig_n[w]; i++)
		if (g_rdbig[w][i].base == base && g_rdbig[w][i].end == base + size) {
			__atomic_store_n(&g_rdbig[w][i].seq, seq, __ATOMIC_RELEASE);
			return;
		}
	const uint32_t i = g_rdbig_n[w] < RD_BIGS ? g_rdbig_n[w] : g_rdbig_at[w]++ % RD_BIGS;
	// The lists are in order: an older reader goes there with this one's number.
	if (i < g_rdbig_n[w] && g_rdbig[w][i].seq > LOAD(g_gpu_done)) NoteReadIn(g_rdbig[w][i].base, g_rdbig[w][i].end - g_rdbig[w][i].base, seq);
	__atomic_store_n(&g_rdbig[w][i].seq, 0, __ATOMIC_SEQ_CST);
	__atomic_store_n(&g_rdbig[w][i].base, base, __ATOMIC_RELEASE), __atomic_store_n(&g_rdbig[w][i].end, base + size, __ATOMIC_RELEASE);
	__atomic_store_n(&g_rdbig[w][i].seq, seq, __ATOMIC_RELEASE);
	if (i == g_rdbig_n[w]) __atomic_store_n(&g_rdbig_n[w], i + 1, __ATOMIC_RELEASE);
}
static void NoteRead(uint64_t base, uint64_t size, uint64_t seq) {
	if (!base || !size || base + size < base) return;
	if (size >= RD_BIG && t_rd != RD_OWNERS - 1) return NoteReadBig(base, size, seq);
	NoteReadIn(base, size, seq);
}
static void NoteReadIn(uint64_t base, uint64_t size, uint64_t seq) {
	const int      w = t_rd;
	const uint64_t n = g_rdlog_n[w].n, li = n & (RDLOG - 1);
	if (!n) __atomic_or_fetch(&g_rd_users, 1u << w, __ATOMIC_SEQ_CST);
	g_rdlog[w][li].base = base, g_rdlog[w][li].end = base + size, g_rdlog[w][li].seq = seq;
	__atomic_store_n(&g_rdlog_n[w].n, n + 1, __ATOMIC_RELEASE);
	if (size > RD_LONG)
		for (uint64_t a = base >> 16, e = (base + size - 1) >> 16; a <= e; a++) g_rdt[w].p1[a & 0xffff] = (uint32_t)seq;
	else
		for (uint64_t a = base >> 12, e = (base + size - 1) >> 12; a <= e; a++)
			g_rdt[w].p0[a & ((1u << RD_BITS) - 1)] = (uint32_t)seq;
}
static bool ReaderBusyPage(int w, uint64_t base, uint64_t size, uint32_t done) {
	for (uint64_t a = base >> 12, e = (base + size - 1) >> 12; a <= e; a++)
		if (RdAfter(g_rdt[w].p0[a & ((1u << RD_BITS) - 1)], done)) return true;
	for (uint64_t a = base >> 16, e = (base + size - 1) >> 16; a <= e; a++)
		if (RdAfter(g_rdt[w].p1[a & 0xffff], done)) return true;
	return false;
}
static bool ReaderBusy(uint64_t base, uint64_t size) {
	if (g_short_turn && g_reads_wait) g_reads_wait();
	const uint64_t done = LOAD(g_gpu_done);
	for (int w = 0; w < RD_OWNERS; w++) {
		if (!(LOAD(g_rd_users) >> w & 1)) continue;
		for (uint32_t i = 0, n = __atomic_load_n(&g_rdbig_n[w], __ATOMIC_ACQUIRE); i < n; i++) { // before the tables: a range on its way there is in both
			const uint64_t s = __atomic_load_n(&g_rdbig[w][i].seq, __ATOMIC_ACQUIRE);
			if (s <= done) continue;
			if (__atomic_load_n(&g_rdbig[w][i].base, __ATOMIC_ACQUIRE) < base + size && base < __atomic_load_n(&g_rdbig[w][i].end, __ATOMIC_ACQUIRE)) return true;
		}
		if (!ReaderBusyPage(w, base, size, (uint32_t)done)) continue;
		if (!g_exact) return true;
		const uint64_t n = __atomic_load_n(&g_rdlog_n[w].n, __ATOMIC_ACQUIRE);
		for (uint64_t i = n; i-- > 0;) {
			if (n - i > RDLOG) return true;
			const uint64_t li = i & (RDLOG - 1);
			if (g_rdlog[w][li].seq <= done) break; // logged in order: everything older is finished
			if (g_rdlog[w][li].base < base + size && base < g_rdlog[w][li].end) return true;
		}
		g_s.near++;
	}
	return bcps_tables_busy && bcps_tables_busy(base, size, (uint32_t)done);
}

static uint64_t g_dirty[DIRTY_MAX][2], g_dirty_seq[DIRTY_MAX], g_dirty_last;
static int      g_ndirty;
static bool     g_dirty_all;
static void DirtyAdd(uint64_t base, uint64_t size) {
	if (!base || !size) return;
	g_dirty_last = g_seq + 1; // the operation being built
	for (int i = 0; i < g_ndirty; i++)
		if (g_dirty[i][0] == base && g_dirty[i][1] >= base + size) {
			g_dirty_seq[i] = g_dirty_last;
			return;
		}
	if (g_ndirty >= DIRTY_MAX) {
		g_dirty_all = true;
		return;
	}
	g_dirty_seq[g_ndirty] = g_dirty_last;
	g_dirty[g_ndirty][0] = base, g_dirty[g_ndirty][1] = base + size, g_ndirty++;
}
static void SnapTake(void);
#include "bcps_snap.h"
static bool DirtyHitCs(uint64_t base, uint64_t size) {
	SnapTake();
	if (g_dirty_all) return true;
	for (int i = 0; i < g_ndirty; i++)
		if (g_dirty[i][0] < base + size && base < g_dirty[i][1]) return true;
	return false;
}
// Pieces queued for the GPU: until it has written them, guest memory holds the older bytes.
#define ROWPEND 512
static struct { uint64_t lo, hi, seq; } g_rp[ROWPEND];
static int g_nrp;
static uint64_t g_rp_lo = ~0ull, g_rp_hi;
static void RowsPendPrune(void) {
	const uint64_t done = LOAD(g_gpu_done);
	int            k = 0;
	uint64_t       lo = ~0ull, hi = 0;
	for (int i = 0; i < g_nrp; i++)
		if (g_rp[i].seq > done) {
			if (g_rp[i].lo < lo) lo = g_rp[i].lo;
			if (g_rp[i].hi > hi) hi = g_rp[i].hi;
			g_rp[k++] = g_rp[i];
		}
	g_nrp = k, g_rp_lo = lo, g_rp_hi = hi;
}
static bool RowsPendHit(uint64_t lo, uint64_t size) {
	if (lo >= g_rp_hi || lo + size <= g_rp_lo) return false;
	for (int i = 0; i < g_nrp; i++)
		if (lo < g_rp[i].hi && g_rp[i].lo < lo + size) return true;
	return false;
}
static bool DirtyHit(uint64_t base, uint64_t size) {
	if (g_nrp && RowsPendHit(base, size)) {
		RowsPendPrune();
		if (RowsPendHit(base, size)) return true;
	}
	return DirtyHitCs(base, size);
}
// The front owns the runtime: take the exact list of what is still dirty.
static void DirtySnapshot(void) {
	g_dirty_all = false;
	g_ndirty = bcps_native_dirty_ranges(g_dirty, DIRTY_MAX);
	if (g_ndirty < 0) g_ndirty = 0, g_dirty_all = true;
	for (int i = 0; i < g_ndirty; i++) g_dirty_seq[i] = g_seq;
	g_dirty_last = g_seq;
}

// Native addresses of the targets the runtime holds.
static uint64_t g_tv[TV_MAX];
static int      g_ntv;
static uint64_t g_tv_gen = ~0ull;
static bool TargetKnown(uint64_t va) {
	for (uint32_t i = (uint32_t)(va >> 16) * 2654435761u % TV_MAX, k = 0; k < TV_MAX; i = (i + 1) % TV_MAX, k++) {
		if (g_tv[i] == va) return true;
		if (!g_tv[i]) return false;
	}
	return false;
}
static void TargetAdd(uint64_t va) {
	if (!va || g_ntv >= TV_MAX / 2 || TargetKnown(va)) return;
	uint32_t i = (uint32_t)(va >> 16) * 2654435761u % TV_MAX;
	while (g_tv[i]) i = (i + 1) % TV_MAX;
	g_tv[i] = va, g_ntv++;
}
static void DrawnNoteAll(const P4gTargets* t);
static bool DrawnHit(uint64_t base, uint64_t size);
static bool TargetsKnown(const P4gTargets* t) {
	for (int i = 0; i < t->ncolour; i++)
		if (!TargetKnown(t->colour[i].va)) return false;
	if (t->have_depth && !TargetKnown(t->depth.va)) return false;
	return !t->have_linear || TargetKnown(t->linear_va);
}
static void TargetsSnapshot(void) {
	uint64_t       va[TV_MAX / 2];
	const uint64_t gen = bcps_native_target_gen();
	if (gen == g_tv_gen) return;
	const int n = bcps_native_target_vas(va, TV_MAX / 2);
	memset(g_tv, 0, sizeof(g_tv));
	g_ntv = 0;
	for (int i = 0; i < n; i++) TargetAdd(va[i]);
	g_tv_gen = gen;
}
// With Vulkan off a new target starts from the game's memory, which the native thread can read as well as the front:
// then the draw is queued like any other. Before, each new target stopped everything (13 times in the frame that opens a
// level, 350 ms). BCPS_NATIVE_LATE_TARGETS=0: the old way.
static bool LateTargets(void) {
	static int on = -1;
	if (on < 0) {
		const char *v = getenv("BCPS_NATIVE_VULKAN_OFF"), *e = getenv("BCPS_NATIVE_GUEST_SEED"), *l = getenv("BCPS_NATIVE_LATE_TARGETS");
		on = v && *v == '1' && !(e && *e == '0') && !(l && *l == '0');
	}
	return on == 1;
}
static uint64_t g_snap_seen; // the newest snapshot the lists contain
static void OwnerSnapshot(void) {
	DirtySnapshot();
	TargetsSnapshot();
	g_snap_seen = g_seq;
}
// Entries up to a published snapshot give way to it; later ones stay.
static void SnapTake(void) {
	if (LOAD(g_snap.seq) <= g_snap_seen) return;
	pthread_mutex_lock(&g_snap.mu);
	const uint64_t seq = g_snap.seq;
	int n = 0;
	for (int i = 0; i < g_ndirty; i++)
		if (g_dirty_seq[i] > seq) {
			g_dirty[n][0] = g_dirty[i][0], g_dirty[n][1] = g_dirty[i][1], g_dirty_seq[n] = g_dirty_seq[i];
			n++;
		}
	g_ndirty = n;
	if (g_dirty_last <= seq) g_dirty_all = false;
	if (g_snap.ndirty < 0) g_dirty_all = true;
	for (int i = 0; i < g_snap.ndirty; i++) {
		if (g_ndirty >= DIRTY_MAX) {
			g_dirty_all = true;
			break;
		}
		g_dirty_seq[g_ndirty] = seq;
		g_dirty[g_ndirty][0] = g_snap.dirty[i][0], g_dirty[g_ndirty][1] = g_snap.dirty[i][1], g_ndirty++;
	}
	if (g_snap.tv_gen != g_tv_gen) {
		memset(g_tv, 0, sizeof(g_tv));
		g_ntv = 0;
		for (int i = 0; i < g_snap.ntv; i++) TargetAdd(g_snap.tv[i]);
		g_tv_gen = g_snap.tv_gen;
	}
	g_snap_seen = seq;
	pthread_mutex_unlock(&g_snap.mu);
}

// Vulkan on (comparison runs) only: our thread may touch guest memory that Vulkan protects, and the fault is then served by
// the very command thread that waits here. While it waits it looks for such requests.
static void (*g_pump)(void);
void bcps_mt_set_pump(void (*fn)(void)) { g_pump = fn; }
bool bcps_mt_pump(void) {
	if (!g_pump) return false;
	g_pump();
	usleep(10);
	return true;
}

static void FinishAt(int line, uint64_t what);
#define Finish() FinishAt(__LINE__, 0)
static void WaitFor(uint64_t seq, double* acc) {
	if (LOAD(g_done) >= seq) return;
	const double t0 = bcps_native_now_us();
	BCPS_WAIT_WHILE(&g_done, LOAD(g_done) < seq && bcps_native_now_us() - t0 < SPIN_US * 4)
	while (LOAD(g_done) < seq) {
		if (bcps_mt_pump()) continue;
		const uint32_t w = LOAD(g_wake_front);
		STORE(g_front_sleeps, 1);
		if (LOAD(g_done) < seq) FutexWait(&g_wake_front, w), g_s.sleeps++;
		STORE(g_front_sleeps, 0);
	}
	*acc += bcps_native_now_us() - t0;
	if (g_tl_on) bcps_tl_add("w.native", seq, t0);
}

static int Start(char* err, size_t errlen) {
	if (g_running) return 0;
	if (!g_ring && posix_memalign((void**)&g_ring, 4096, RING_BYTES)) {
		g_ring = NULL;
		snprintf(err, errlen, "two-thread ring: out of memory");
		return -1;
	}
	g_batch_id = 0;
	const char* const first = getenv("BCPS_NATIVE_SEQ0"); // for tests: what happens after hours of play, when numbers pass 2 and 4 thousand million
	if (first && *first && !g_seq) g_seq = g_pub = g_done = g_gpu_done = strtoull(first, NULL, 0);
	const int rc = pthread_create(&g_thread, NULL, BackMain, NULL);
	if (rc) {
		snprintf(err, errlen, "two-thread start: %s", strerror(rc));
		return -1;
	}
	g_running = true;
	bcps_pin_start();
	return 0;
}

// Reserve one contiguous operation of BYTES; Publish makes it visible.
static void* Reserve(uint32_t type, size_t bytes) {
	bytes = (bytes + OP_ALIGN - 1) & ~(size_t)(OP_ALIGN - 1);
	if (bytes > RING_BYTES / 4) return NULL;
	const uint32_t at = (uint32_t)(g_head % RING_BYTES);
	// An empty ring starts over: the same cached lines serve every stretch between two waits.
	const bool     restart = g_hot && at > RING_BYTES / 16 && LOAD(g_tail) == g_head;
	const uint32_t pad = restart || at + bytes > RING_BYTES ? RING_BYTES - at : 0;
	if (g_head + pad + bytes - LOAD(g_tail) > RING_BYTES) {
		const double t0 = bcps_native_now_us();
		while (g_head + pad + bytes - LOAD(g_tail) > RING_BYTES)
			if (!bcps_mt_pump()) Pause();
		g_s.full_us += bcps_native_now_us() - t0;
	}
	if (pad) {
		Op* w = (Op*)(g_ring + at);
		w->type = OP_WRAP, w->bytes = pad, w->seq = 0;
		g_head += pad;
	}
	Op* op = (Op*)(g_ring + g_head % RING_BYTES);
	op->type = type, op->bytes = (uint32_t)bytes, op->seq = g_seq + 1, op->over = op->piece = 0;
	// A draw is never one of a compute queue. A parked one is queued by whichever builder has the turn, which may be at a dispatch of one:
	// each such draw counted as something of these queues that runs among the draws, and all they had was held back until the GPU was there.
	op->asc = type == OP_DRAW || type == OP_SHORT ? 0 : bcps_mt_asc;
	return op;
}
static void Publish(const Op* op) {
	if (op->asc) {
		while (g_over_w - LOAD(g_over_r) >= OVER_MAX)
			if (!bcps_mt_pump()) Pause();
		g_overq[g_over_w % OVER_MAX] = (Op*)(uintptr_t)op;
		STORE(g_over_w, g_over_w + 1);
	}
	g_head += op->bytes;
	g_seq = op->seq;
	STORE(g_pub, g_seq);
	if (LOAD(g_back_sleeps)) {
		__atomic_add_fetch(&g_wake_back, 1, __ATOMIC_SEQ_CST);
		FutexWake(&g_wake_back);
	}
}

void bcps_mt_drain(void) {
	if (!g_running || LOAD(g_done) >= g_seq) return;
	g_s.drains++;
	WaitFor(g_seq, &g_s.drain_us);
	OwnerSnapshot();
}
// Around an inline native call by the front.
static void InlineBegin(void) {
	bcps_mt_drain();
	bcps_native_lane_join();
}
static void InlineDone(void) {
	g_s.inline_ops++;
	AscBehind(9, g_seq); // it may have been one of a compute queue
	bcps_native_set_op(g_seq);
	PublishGpu(g_seq);
	OwnerSnapshot();
}

static size_t MetaBytes(const P4gMeta* m) {
	return m ? (offsetof(P4gMeta, bind) + (size_t)m->nbind * sizeof(m->bind[0]) + 15) & ~(size_t)15 : 0;
}
static size_t Pad16(size_t n) { return (n + 15) & ~(size_t)15; }
static void* Put(uint8_t** p, const void* src, size_t n) {
	void* at = *p;
	if (n) memcpy(at, src, n);
	*p += Pad16(n);
	return at;
}
static const P4gMeta* PutMeta(uint8_t** p, const P4gMeta* m) {
	if (!m) return NULL;
	P4gMeta* at = (P4gMeta*)*p;
	if (g_hot) {
		// The runtime reads a binding's descriptor only; its guest tiling is most of the struct.
		memcpy(at, m, offsetof(P4gMeta, bind));
		for (int i = 0; i < m->nbind; i++) memcpy(&at->bind[i], &m->bind[i], offsetof(P4gMetaBind, tiling_size));
	} else memcpy(at, m, offsetof(P4gMeta, bind) + (size_t)m->nbind * sizeof(m->bind[0]));
	*p += MetaBytes(m);
	return at;
}
// DRAW_KEYS: the bindings travel as BcpsHotRange, the native thread needs only the user data of a meta.
static const P4gMeta* PutMetaHead(uint8_t** p, const P4gMeta* m) {
	if (!m) return NULL;
	P4gMeta* at = (P4gMeta*)*p;
	memcpy(at, m, offsetof(P4gMeta, bind));
	at->nbind = 0;
	*p += Pad16(offsetof(P4gMeta, bind));
	return at;
}
// The vertices a draw names: [LO, HI). False: not known. The indices are read here, so they have to be what the GPU will read: copied too.
static bool DrawVertices(const BcpsNativeDraw* d, uint64_t frame, uint64_t seq, int way, uint32_t* lo, uint32_t* hi) {
	if (d->indirect_va || !d->num_indices) return false;
	if (!d->indexed) return *lo = 0, *hi = d->num_indices, true;
	if (d->index_size > 65536 || !SnapFor(way, d->readable, d->readable_user, d->index_va, d->index_size, seq, frame, g_snapb.max)) return false;
	uint32_t a = ~0u, b = 0;
	if (d->index_size == 2ull * d->num_indices) {
		const uint16_t* const ix = (const uint16_t*)(uintptr_t)d->index_va;
		uint16_t              a2 = 0xffff, b2 = 0;
		for (uint32_t i = 0; i < d->num_indices; i++) a2 = ix[i] < a2 ? ix[i] : a2, b2 = ix[i] > b2 ? ix[i] : b2;
		a = a2, b = b2;
	} else if (d->index_size == 4ull * d->num_indices) {
		const uint32_t* const ix = (const uint32_t*)(uintptr_t)d->index_va;
		for (uint32_t i = 0; i < d->num_indices; i++) a = ix[i] < a ? ix[i] : a, b = ix[i] > b ? ix[i] : b;
	} else return false;
	return *lo = a, *hi = b + 1, a <= b && b != ~0u;
}
// The part of a buffer, too big to copy, that the draw's own vertices or instances lie in (bcps_fixes.py, 20): copied alone.
#define ELEMENTS_LEAST (256u << 10)
static bool ElementsOn(void) { // BCPS_NATIVE_ELEMENTS=0
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_ELEMENTS") && *getenv("BCPS_NATIVE_ELEMENTS") == '0');
	return on && !(LOAD(bcps_live_bits) & 0x800000);
}
static _Atomic uint64_t g_el_n, g_el_no[4], g_el_bytes; // copied; why not: the shader, the vertices, too much, no copy
static void SnapElements(const P4gMetaBind* b, const BcpsNativeDraw* d, BcpsHotRange* r, uint64_t frame, uint64_t seq, int way) {
	const uint32_t stride = b->words[1] >> 16 & 0x3fff;
	if ((b->by != 1 && b->by != 2) || !stride || b->words[1] >> 31 || b->words[3] >> 23 & 1) {
		atomic_fetch_add_explicit(&g_el_no[0], 1, memory_order_relaxed);
		static int diag = -1;
		if (diag < 0) diag = getenv("BCPS_NATIVE_GAP_DIAG") != NULL;
		if (diag && r->size >= 1u << 20) {
			static _Atomic uint64_t told[16];
			const uint64_t key = d->vs_hash << 5 | b->index;
			for (int i = 0; i < 16; i++) {
				uint64_t none = 0;
				if (atomic_load(&told[i]) == key) break;
				if (!atomic_compare_exchange_strong(&told[i], &none, key)) continue;
				fprintf(stderr, "NATIVE-ELEMENTS vs=%08x slot %u, %u KB: by %u reach %u stride %u w1=%08x w3=%08x\n", (uint32_t)d->vs_hash, b->index, (uint32_t)(r->size >> 10), b->by, b->reach, stride, b->words[1], b->words[3]);
				break;
			}
		}
		return;
	}
	static _Thread_local struct { uint64_t seq; uint32_t lo, hi; bool ok; } v; // the same for all buffers of a draw
	if (b->by == 1 && v.seq != seq) v.seq = seq, v.ok = DrawVertices(d, frame, seq, way, &v.lo, &v.hi);
	const uint32_t lo = b->by == 1 ? v.lo : 0, hi = b->by == 1 ? v.hi : d->num_instances;
	if (d->indirect_va || (b->by == 1 && !v.ok)) {
		atomic_fetch_add_explicit(&g_el_no[1], 1, memory_order_relaxed);
		return;
	}
	const uint32_t add = b->add;
	const uint64_t from = ((uint64_t)lo + add) * stride;
	uint64_t       to = ((uint64_t)hi - 1 + add) * stride + b->reach * 4u;
	if (to > r->size) to = r->size;
	if (!hi || add >> 31 || from >= to || to - from > g_snapb.max) {
		atomic_fetch_add_explicit(&g_el_no[2], 1, memory_order_relaxed);
		return;
	}
	const uint32_t at = SnapFor(way, d->readable, d->readable_user, r->base + from, to - from, seq, frame, g_snapb.max);
	if (!at) atomic_fetch_add_explicit(&g_el_no[3], 1, memory_order_relaxed);
	else {
		r->snap = at, r->skip = (uint32_t)from, r->upto = (uint32_t)to;
		atomic_fetch_add_explicit(&g_el_n, 1, memory_order_relaxed), atomic_fetch_add_explicit(&g_el_bytes, to - from, memory_order_relaxed);
	}
}
static void ElementStats(uint64_t frame) {
	if (frame % 600 || !(atomic_load(&g_el_n) | atomic_load(&g_el_no[0]) | atomic_load(&g_el_no[1]) | atomic_load(&g_el_no[2]) | atomic_load(&g_el_no[3]))) return;
	fprintf(stderr, "NATIVE-ELEMENTS frame=%" PRIu64 " parts copied=%" PRIu64 " KB=%" PRIu64 " not: shader %" PRIu64 " vertices %" PRIu64 " size %" PRIu64 " no copy %" PRIu64 " (600 frames)\n", frame, atomic_exchange(&g_el_n, 0),
	        atomic_exchange(&g_el_bytes, 0) >> 10, atomic_exchange(&g_el_no[0], 0), atomic_exchange(&g_el_no[1], 0), atomic_exchange(&g_el_no[2], 0), atomic_exchange(&g_el_no[3], 0));
}
// The same bindings, in the same order and by the same rules as RegisterGuest finds them in the metas.
static const BcpsHotDraw* PutHot(uint8_t** p, const P4gMeta* const metas[4], const BcpsNativeDraw* d, uint64_t frame, uint64_t seq, int way) {
	BcpsHotDraw*  h = (BcpsHotDraw*)*p;
	BcpsHotRange* r = (BcpsHotRange*)(h + 1);
	uint32_t      n = 0;
	for (int mi = 0; mi < 4; mi++) {
		const P4gMeta* m = metas[mi];
		if (!m || (mi == 2 && !d->tess) || (mi == 3 && !d->geometry)) continue;
		for (int i = 0; i < m->nbind; i++) {
			const P4gMetaBind* b = &m->bind[i];
			if (b->type != P4G_BIND_GUEST || b->navail < 3) continue;
			const uint32_t stride = (b->words[1] >> 16) & 0x3FFF;
			r[n].base = b->words[0] | (uint64_t)(b->words[1] & 0xFFF) << 32;
			r[n].size = P4gVBytes(b->words);
			r[n].slot = b->has_sharp && b->index < P4G_BIND_MAX ? (int32_t)b->index : -1;
			r[n].snap = r[n].skip = r[n].upto = 0;
			if (way && r[n].slot >= 0 && !b->written) {
				if (r[n].size > ELEMENTS_LEAST && mi != 1 && ElementsOn()) SnapElements(b, d, &r[n], frame, seq, way);
				if (!r[n].snap) r[n].snap = SnapFor(way, d->readable, d->readable_user, r[n].base, r[n].size, seq, frame, g_snapb.max);
			}
			n++;
		}
	}
	h->nrange = n, h->nimage = (uint32_t)d->nimages;
	BcpsHotImage* im = (BcpsHotImage*)(r + n);
	for (int i = 0; i < d->nimages; i++) {
		im[i].key = d->images[i].base ? BcpsImageKey(&d->images[i]) : 0, im[i].slot = d->images[i].slot;
		im[i].snap = way && im[i].key && bcps_native_image_in_place(&d->images[i])
		                 ? SnapFor(way, d->readable, d->readable_user, d->images[i].base, d->images[i].tiling.size, seq, frame, SNAP_IMAGE) : 0;
		im[i].sig = im[i].key ? bcps_native_image_sig(&d->images[i], im[i].key, frame) : 0;
	}
	*p += Pad16((size_t)((uint8_t*)(im + d->nimages) - (uint8_t*)h));
	return h;
}
// Everything but the guest layouts of targets the draw does not have (344 bytes each).
static void CopyDraw(BcpsNativeDraw* to, const BcpsNativeDraw* d) {
	const size_t c0 = offsetof(BcpsNativeDraw, colour_ps4_tl), c1 = offsetof(BcpsNativeDraw, colour_ps4_tl_valid);
	const size_t z0 = offsetof(BcpsNativeDraw, depth_ps4_tl), z1 = offsetof(BcpsNativeDraw, depth_ps4_tl_valid);
	memcpy(to, d, c0);
	for (int i = 0; i < 8; i++)
		if (d->colour_ps4_tl_valid[i]) to->colour_ps4_tl[i] = d->colour_ps4_tl[i];
	memcpy((uint8_t*)to + c1, (const uint8_t*)d + c1, z0 - c1);
	if (d->depth_ps4_tl_valid) to->depth_ps4_tl = d->depth_ps4_tl;
	memcpy((uint8_t*)to + z1, (const uint8_t*)d + z1, sizeof(*d) - z1);
}
// The descriptors of copied buffers point to the copies; the runtime need not look at those ranges any more.
static void SnapTable(const BcpsHotDraw* h, uint8_t* table, uint32_t bytes) {
	BcpsHotRange* r = (BcpsHotRange*)(uintptr_t)(h + 1);
	for (uint32_t i = 0; i < h->nrange; i++) {
		if (!r[i].snap || P4G_BIND_AT(r[i].slot) + 16 > bytes) continue;
		uint32_t* const w = (uint32_t*)(table + P4G_BIND_AT(r[i].slot));
		if ((w[0] | (uint64_t)(w[1] & 0xffff) << 32) != r[i].base) continue;
		const uint64_t va = BCPS_NATIVE_SNAP_VA + r[i].snap - 1 - r[i].skip;
		w[0] = (uint32_t)va, w[1] = (w[1] & 0xffff0000u) | (uint32_t)(va >> 32);
		if (r[i].upto) { // and it ends where the copy does
			const uint32_t stride = w[1] >> 16 & 0x3fff, n = stride ? (r[i].upto + stride - 1) / stride : r[i].upto;
			if (w[2] > n) w[2] = n;
		}
		r[i].size = 0;
	}
}
static void SnapIndex(BcpsNativeDraw* d, uint64_t seq, uint64_t frame, int way) {
	if (!d->index_size) return;
	uint32_t* const ib = (uint32_t*)(uintptr_t)d->ib;
	for (size_t i = 0; i < d->nib;) {
		if (ib[i] == 0xffff1000u) { i++; continue; }
		if (((ib[i] >> 8) & 0xff) == 0x27 && i + 6 <= d->nib) { // DRAW_INDEX_2: size, address, count, initiator
			const uint64_t a = ib[i + 2] | (uint64_t)ib[i + 3] << 32;
			if (a < d->index_va || a >= d->index_va + d->index_size) return;
			const uint32_t at = SnapFor(way, d->readable, d->readable_user, d->index_va, d->index_size, seq, frame, g_snapb.max);
			if (!at) return;
			const uint64_t va = BCPS_NATIVE_SNAP_VA + at - 1 + (a - d->index_va);
			ib[i + 2] = (uint32_t)va, ib[i + 3] = (uint32_t)(va >> 32);
			d->index_size = 0;
			return;
		}
		i += 2 + ((ib[i] >> 16) & 0x3fff);
	}
}
static uint32_t MetaTop(const P4gMeta* m) {
	uint32_t top = 0;
	for (int i = 0; m && i < m->nbind; i++)
		if (m->bind[i].index + 1 > top) top = m->bind[i].index + 1;
	return top;
}
static uint32_t NoteMetaReads(const P4gMeta* m, uint64_t seq) {
	uint32_t top = 0;
	for (int i = 0; m && i < m->nbind; i++) {
		const P4gMetaBind* b = &m->bind[i];
		if (b->index + 1 > top) top = b->index + 1;
		if (b->type != P4G_BIND_GUEST || !b->has_sharp || b->navail < 3) continue;
		const uint32_t stride = (b->words[1] >> 16) & 0x3FFF;
		NoteRead((uint64_t)b->words[0] | (uint64_t)(b->words[1] & 0xFFF) << 32,
		         P4gVBytes(b->words), seq);
	}
	return top;
}

// BCPS_EXP_CTX="reg=value[/mask],..." (hex, dword offsets from 0x28000): context registers replaced in every draw, to
// find out what the GPU spends its time on. Pictures are wrong then.
static void ExpRegs(BcpsNativeDraw* d) {
	static int      n = -1;
	static uint32_t r[8], v[8], k[8];
	if (n < 0) {
		const char* e = getenv("BCPS_EXP_CTX");
		int         c = 0;
		while (e && *e && c < 8) {
			char* q;
			r[c] = (uint32_t)strtoul(e, &q, 16);
			if (*q++ != '=') break;
			v[c] = (uint32_t)strtoul(q, &q, 16), k[c] = ~0u;
			if (*q == '/') k[c] = (uint32_t)strtoul(q + 1, &q, 16);
			c++;
			e = *q == ',' ? q + 1 : NULL;
		}
		n = c;
	}
	uint32_t* ib = (uint32_t*)(uintptr_t)d->ib;
	for (size_t i = 0; n && i < d->nib;) {
		if (ib[i] == 0xffff1000u) { i++; continue; }
		const uint32_t c = (ib[i] >> 16) & 0x3fff, op = (ib[i] >> 8) & 0xff, lo = ib[i + 1] & 0xffff;
		for (int j = 0; op == 0x69 && j < n; j++)
			if (r[j] >= lo && r[j] < lo + c) {
				uint32_t* w = &ib[i + 2 + r[j] - lo];
				*w = (*w & ~k[j]) | (v[j] & k[j]);
			}
		i += 2 + c;
	}
}

static void (*g_pass_turn)(void);
void bcps_mt_on_reserved(void (*fn)(void)) { g_pass_turn = fn; }
static void (*g_labels_behind)(void);
void bcps_mt_on_labels(void (*fn)(void)) { g_labels_behind = fn; }

// Everything about a draw's commands that needs no turn: a builder does it before it queues the draw.
void bcps_mt_plan(BcpsNativeDraw* d, BcpsDrawPlan* p) {
	static int on = -1;
	if (on < 0) {
		const char* e = getenv("BCPS_NATIVE_DELTA_STATE");
		const char* l = getenv("BCPS_NATIVE_LEAN_DRAW");
		on = e && *e == '1' && l && *l == '1';
	}
	d->plan = NULL;
	ExpRegs(d);
	if (!on || d->indirect_va) return;
	p->npatch = p4g_rebase_list(d->ib, d->nib, d->table, P4G_TABLE_BYTES(MetaTop(d->meta[0]) > MetaTop(d->meta[1]) ? MetaTop(d->meta[0]) : MetaTop(d->meta[1])), p->patch, (int)(sizeof(p->patch) / sizeof(p->patch[0])));
	if (p->npatch < 5) return;
	bcps_delta_decode(p, d->ib, d->nib);
	if (p->delta) d->plan = p;
}

static void DrawReads(const BcpsNativeDraw* d, const P4gMeta* const metas[4], uint64_t seq) {
	for (int i = 0; i < 4; i++) NoteMetaReads(metas[i], seq);
	for (int i = 0; i < d->nimages; i++)
		if (d->images[i].tab) NoteTable(d->images[i].tab, seq);
		else NoteRead(d->images[i].base, d->images[i].tiling.size, seq);
	NoteRead(d->index_va, d->index_size, seq);
}
// The caller need not take the turn before bcps_mt_draw: it is taken inside, as late as possible.
bool bcps_mt_takes_turn(void) { return g_short_turn && g_take_turn && g_running; }
int bcps_mt_draw(const BcpsNativeDraw* d, char* err, size_t errlen) {
	if (Start(err, errlen)) return -1;
	if (!d->ib || !d->nib || !d->table || !d->targets || !d->meta[0] || !d->meta[1] || d->nib * 4 > 64 * 1024) {
		snprintf(err, errlen, "incomplete native draw");
		return -1;
	}
	const P4gMeta* const metas[4] = {d->meta[0], d->meta[1], d->meta_hs, d->meta_gs};
	uint32_t top = 0;
	size_t   bytes = Pad16(sizeof(OpDraw)) + Pad16(d->nib * 4) + Pad16((size_t)d->nimages * sizeof(d->images[0])) +
	               Pad16((size_t)d->nsamplers * sizeof(d->samplers[0]));
	uint32_t nhot = 0;
	for (int i = 0; i < 4; i++) {
		const uint32_t t = MetaTop(metas[i]);
		if (t > top) top = t;
		bytes += g_keys && metas[i] ? Pad16(offsetof(P4gMeta, bind)) : MetaBytes(metas[i]);
		nhot += metas[i] ? (uint32_t)metas[i]->nbind : 0;
	}
	if (g_keys) bytes += sizeof(BcpsHotDraw) + nhot * sizeof(BcpsHotRange) + (size_t)d->nimages * sizeof(BcpsHotImage) + 16;
	for (int i = 0; i < 4; i++) bytes += d->flat[i] ? Pad16((size_t)d->nflat[i] * 4) : 0;
	uint32_t tb = top <= 64 ? top * 32 : P4G_TABLE_BYTES(top);
	if (tb < 64) tb = 4096;
	const bool ring = d->ringdesc && (d->tess || d->geometry);
	bytes += Pad16(tb) + (ring ? 4096 : 0);
	const size_t plan_bytes = d->plan ? offsetof(BcpsDrawPlan, v) + d->plan->n * 4 : 0;
	bytes += Pad16(plan_bytes);
	if (g_short_turn && g_take_turn) g_take_turn();
	const uint64_t seq = g_seq + 1;
	OpDraw* o = Reserve(OP_DRAW, bytes);
	if (!o) {
		snprintf(err, errlen, "draw does not fit the two-thread ring (%zu bytes)", bytes);
		return -1;
	}
	SnapTake();
	bool queue = !d->live_targets || TargetsKnown(d->targets);
	if (!queue && LateTargets()) { // the native thread makes them; the next draws may be short ones again
		queue = true;
		g_s.new_targets++;
		for (int i = 0; i < d->targets->ncolour; i++) TargetAdd(d->targets->colour[i].va);
		if (d->targets->have_depth) TargetAdd(d->targets->depth.va);
		if (d->targets->have_linear) TargetAdd(d->targets->linear_va);
	}
	if (!queue || !g_short_turn) DrawReads(d, metas, seq);
	o->ready = 0;
	const uint64_t frame = g_front_frame; // while the order is ours
	DrawnNoteAll(d->targets);
	for (int i = 0; i < d->nwbuf; i++) SnapMark(d->wbuf[i].base, d->wbuf[i].size, seq, 1); // a later draw must not copy the bytes from before
	for (int i = 0; i < d->nimages; i++)
		if (d->images[i].written) SnapMark(d->images[i].base, d->images[i].tiling.size, seq, 2);
	const int      snap = queue ? SnapWay(!g_snapb.tail || g_s.draws + g_snapb.tail >= g_snapb.draws) : 0;
	if (queue) {
		// The order is settled; the copy (some 6 KB into lines the native thread's core holds) needs no turn.
		Publish(&o->op);
		g_s.draws++;
		if (g_pass_turn) g_pass_turn();
		if (g_short_turn) DrawReads(d, metas, seq); // done before this builder reports the operation as finished
	}
	uint8_t* p = (uint8_t*)o + Pad16(sizeof(OpDraw));
	if (g_hot) CopyDraw(&o->d, d);
	else o->d = *d;
	o->d.hot = g_keys ? PutHot(&p, metas, d, frame, seq, snap) : NULL;
	o->targets = *d->targets;
	o->d.targets = &o->targets;
	o->table_bytes = tb;
	o->d.ib = Put(&p, d->ib, d->nib * 4);
	uint8_t* const table = p;
	o->d.table = Put(&p, d->table, tb);
	if (o->d.hot && snap) SnapTable(o->d.hot, table, tb), SnapIndex(&o->d, seq, frame, snap);
	o->d.ringdesc = ring ? Put(&p, d->ringdesc, 4096) : NULL;
	o->d.images = Put(&p, d->images, (size_t)d->nimages * sizeof(d->images[0]));
	o->d.samplers = Put(&p, d->samplers, (size_t)d->nsamplers * sizeof(d->samplers[0]));
	const P4gMeta* (*const put)(uint8_t**, const P4gMeta*) = g_keys ? PutMetaHead : PutMeta;
	o->d.meta[0] = put(&p, d->meta[0]);
	o->d.meta[1] = put(&p, d->meta[1]);
	o->d.meta_hs = put(&p, d->meta_hs);
	o->d.meta_gs = put(&p, d->meta_gs);
	for (int i = 0; i < 4; i++)
		o->d.flat[i] = d->flat[i] ? Put(&p, d->flat[i], (size_t)d->nflat[i] * 4) : NULL;
	o->npatch = 0;
	o->d.plan = plan_bytes ? (BcpsDrawPlan*)Put(&p, d->plan, plan_bytes) : NULL;
	if (g_patchlist && !plan_bytes) {
		const int max = (int)(sizeof(o->patch) / sizeof(o->patch[0])), known = d->npatch > 0 && d->npatch <= max ? d->npatch : 0;
		if (known) memcpy(o->patch, d->patch, (size_t)known * 4);
		const int more = p4g_rebase_list(d->ib, known ? 0 : d->nib, d->table, tb, o->patch + known, max - known);
		const int n = more < 0 ? more : known + more;
		if (n >= 5) o->npatch = n;
	}
	if (!queue) {
		// The operation stays unpublished in the ring: run it here, where the seed callback may look at shadPS4.
		InlineBegin();
		const double t0 = bcps_native_now_us();
		RunDraw(o);
		if (g_tl_on) bcps_tl_add("i.draw", d->ps_hash & 0xffffffff, t0);
		if (g_tl_on)
			for (int i = 0; i <= o->targets.ncolour; i++) {
				const bool dep = i == o->targets.ncolour;
				if (dep && !o->targets.have_depth) continue;
				fprintf(stderr, "TL-NEWT seq=%" PRIu64 " %s va=%#" PRIx64 " guest=%#" PRIx64 " %ux%u known=%d ntv=%d\n", g_seq, dep ? "depth" : "colour", dep ? o->targets.depth.va : o->targets.colour[i].va,
				        dep ? o->targets.depth.guest_va : o->targets.colour[i].guest_va, dep ? o->targets.depth.width : o->targets.colour[i].width,
				        dep ? o->targets.depth.height : o->targets.colour[i].height, TargetKnown(dep ? o->targets.depth.va : o->targets.colour[i].va), g_ntv);
			}
		InlineDone();
		g_s.new_targets++;
		return 0;
	}
	o->d.patch = NULL, o->d.npatch = 0;
	o->d.target_seed = LateSeed;
	STORE(o->ready, 1);
	return 0;
}

// ---- short draws, the builder's side (BcpsTpl in bcps_native.h) ----
// Each builder has a part of the arena and goes round in it. What a draw got is free again when the GPU has finished it.
#define ARENA_LOG 16384
static struct {
	_Alignas(64) int state; // 0 not asked yet, 1 there, -1 none
	uint8_t* cpu;
	uint64_t va, bytes, head, tail, r, w;
	uint8_t* body; // BODY_BYTES of plain memory, used in the same way for what the native thread reads; free when that is through
	uint64_t bhead, btail, br;
	struct { uint64_t end, seq, bend; } log[ARENA_LOG];
} g_arenas[RD_OWNERS];
#define BODY_BYTES (2u << 20)
#define t_arena g_arenas[t_rd]
static uint64_t g_arena_full;
uint64_t bcps_mt_done(void) { return LOAD(g_done); }
// Room for BYTES: its offset; ~0: none. Nothing is taken before ArenaTake.
static uint64_t ArenaRoom(uint32_t bytes) {
	if (!t_arena.state) {
		uint8_t* cpu;
		uint64_t n;
		const uint64_t va = t_rd < RD_OWNERS - 1 ? bcps_native_arena(RD_OWNERS, &cpu, &n) : 0;
		t_arena.state = va ? 1 : -1;
		if (va) t_arena.cpu = cpu + (uint64_t)t_rd * n, t_arena.va = va + (uint64_t)t_rd * n, t_arena.bytes = n;
	}
	if (t_arena.state < 0) return ~0ull;
	const uint64_t done = LOAD(g_gpu_done);
	while (t_arena.r != t_arena.w && LOAD(t_arena.log[t_arena.r % ARENA_LOG].seq) <= done) {
		if (t_arena.br == t_arena.r) t_arena.btail = t_arena.log[t_arena.br++ % ARENA_LOG].bend;
		t_arena.tail = t_arena.log[t_arena.r++ % ARENA_LOG].end;
	}
	uint64_t at = t_arena.head;
	if (at % t_arena.bytes + bytes > t_arena.bytes) at += t_arena.bytes - at % t_arena.bytes;
	if (at + bytes - t_arena.tail > t_arena.bytes || t_arena.w - t_arena.r == ARENA_LOG) {
		__atomic_add_fetch(&g_arena_full, 1, __ATOMIC_RELAXED);
		return ~0ull;
	}
	return at;
}
static uint64_t* ArenaTake(uint64_t at, uint32_t bytes, uint64_t seq) {
	t_arena.head = at + bytes;
	const uint64_t i = t_arena.w++ % ARENA_LOG;
	t_arena.log[i].end = t_arena.head, t_arena.log[i].bend = t_arena.bhead, t_arena.log[i].seq = seq;
	return &t_arena.log[i].seq;
}
// The same for a body, after ArenaRoom; NULL: none.
static uint8_t* BodyRoom(uint32_t bytes, uint64_t* end) {
	if (!t_arena.body && !(t_arena.body = aligned_alloc(4096, BODY_BYTES))) return NULL;
	const uint64_t done = LOAD(g_done);
	while (t_arena.br != t_arena.w && LOAD(t_arena.log[t_arena.br % ARENA_LOG].seq) <= done) t_arena.btail = t_arena.log[t_arena.br++ % ARENA_LOG].bend;
	uint64_t at = t_arena.bhead;
	if (at % BODY_BYTES + bytes > BODY_BYTES) at += BODY_BYTES - at % BODY_BYTES;
	if (at + bytes - t_arena.btail > BODY_BYTES) return NULL;
	*end = at + bytes;
	return t_arena.body + at % BODY_BYTES;
}
static BcpsPark* (*g_park_slot)(void);
static void (*g_park_put)(BcpsPark*);
void bcps_mt_parking(BcpsPark* (*slot)(void), void (*put)(BcpsPark*)) { g_park_slot = slot, g_park_put = put; }
// Not for the end of a frame, whose draws read copies made in the queue's order.
static BcpsPark* ParkFor(const BcpsNativeDraw* d) {
	if (!g_park_slot || !LateTargets() || g_s.draws + g_snapb.tail + 128 >= g_snapb.draws || !g_snapb.tail || SnapWay(false) || !TargetsKnown(d->targets)) return NULL;
	for (int i = 0; i < d->nimages; i++)
		if (d->images[i].tab) return NULL;
	return g_park_slot();
}
void bcps_mt_park_publish(BcpsPark* k) {
	BcpsTpl* const t = k->s.t;
	SnapTake();
	if (!TargetsKnown(&t->targets)) { // gone since; the native thread makes them again, as in bcps_mt_draw
		g_s.new_targets++;
		for (int i = 0; i < t->targets.ncolour; i++) TargetAdd(t->targets.colour[i].va);
		if (t->targets.have_depth) TargetAdd(t->targets.depth.va);
		if (t->targets.have_linear) TargetAdd(t->targets.linear_va);
	}
	OpShort* const o = Reserve(OP_SHORT, sizeof(OpShort));
	o->hot = sizeof(OpShort), o->body = k->body, o->nbody = k->nbody, o->s = k->s;
	STORE(o->ready, 1);
	DrawnNoteAll(&t->targets);
	k->seq = o->op.seq;
	for (uint32_t i = 0; i < k->s.nw; i++) SnapMark(k->s.w_buf[i].base, k->s.w_buf[i].size, k->seq, 1); // as in bcps_mt_draw
	STORE(t->last, k->seq);
	STORE(*k->freed, k->seq);
	__atomic_sub_fetch(&t->parks, 1, __ATOMIC_RELEASE);
	Publish(&o->op);
	g_s.draws++;
}
void bcps_mt_park_noted(const BcpsPark* k) { // DrawReads
	const BcpsHotDraw* const  h = k->s.hot;
	const BcpsHotRange* const r = (const BcpsHotRange*)(h + 1);
	for (uint32_t i = 0; i < h->nrange; i++)
		if (r[i].slot >= 0) NoteRead(r[i].base, r[i].size, k->seq);
	for (uint32_t i = 0; i < k->s.nimage; i++) NoteRead(k->s.images[i].base, k->s.images[i].tiling.size, k->seq);
	NoteRead(k->s.index_va, k->s.index_size, k->seq);
}
#define SHORT_BLOCKS 48
// Draws that write buffers go this way, too: 190 of the 260 a frame of Horizon that did not. BCPS_NATIVE_SHORT_WRITES=0:
// the long way.
static bool ShortWrites(void) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_SHORT_WRITES") && *getenv("BCPS_NATIVE_SHORT_WRITES") == '0');
	return on;
}
// T: the template of D, whose words, table and bindings are the draw's own. 1: not this way; nothing was queued then, but
// the turn may have been taken.
int bcps_mt_draw_short(const BcpsNativeDraw* d, BcpsTpl* t, char* err, size_t errlen) {
	if (Start(err, errlen)) return -1;
	if (!g_keys || !g_patchlist || !g_short_turn || !g_take_turn || !g_pass_turn || !g_hot || (d->nwbuf && !ShortWrites()) || d->indirect_va || d->plan || d->nimages > 64 || !d->live_targets) return 1;
	for (int i = 0; i < 8; i++)
		if (d->colour_clear[i]) return 1;
	if (d->depth_clear || d->stencil_clear) return 1;
	for (int i = 0; i < d->nimages; i++)
		if (d->images[i].written) return 1;
	uint8_t* const table = (uint8_t*)(uintptr_t)d->table; // the builder's own
	const P4gMeta* const metas[4] = {d->meta[0], d->meta[1], NULL, NULL};
	uint32_t top = 0, nhot = 0, nf[2];
	const uint32_t* fw[2];
	int flat_at[2][4], nflat[2] = {0, 0};
	for (int st = 0; st < 2; st++) {
		const P4gMeta* const m = metas[st];
		fw[st] = d->flat[st] && d->nflat[st] ? d->flat[st] : m->user_data;
		nf[st] = d->flat[st] && d->nflat[st] ? d->nflat[st] : m->num_user_data < 16 ? m->num_user_data : 16;
		if (nf[st] > 8192) return 1;
		nhot += (uint32_t)m->nbind;
		for (int i = 0; i < m->nbind; i++) {
			const P4gMetaBind* const b = &m->bind[i];
			if (b->index >= P4G_BIND_MAX) return 1;
			if (b->index + 1 > top) top = b->index + 1;
			if (b->type != P4G_BIND_FLATBUF) continue;
			if (nflat[st] == 4) return 1;
			flat_at[st][nflat[st]++] = (int)b->index;
		}
	}
	const uint32_t tb = top <= 64 ? (top ? top : 2) * 32 : P4G_TABLE_BYTES(top);
	for (int i = 0; i < d->nsamplers; i++) {
		uint32_t w[4];
		if (bcps_native_sampler_desc(&d->samplers[i], w)) return 1;
		memcpy(table + P4G_BIND_AT(d->samplers[i].slot), w, 16);
	}
	uint32_t at_flat[2], need = (tb + 63) & ~63u;
	for (int st = 0; st < 2; st++) at_flat[st] = need, need += ((nf[st] > 16 ? nf[st] : 16) * 4 + 63) & ~63u;
	need = (need + 255) & ~255u; // a line of the GPU's cache holds one draw's data alone
	const uint64_t room = ArenaRoom(need);
	if (room == ~0ull) return 1;
	uint8_t* const cpu = t_arena.cpu + room % t_arena.bytes;
	const uint64_t va = t_arena.va + room % t_arena.bytes;
	const size_t hot = ((sizeof(OpShort) + 15) & ~(size_t)15) + sizeof(BcpsHotDraw) + nhot * sizeof(BcpsHotRange) + (size_t)d->nimages * sizeof(BcpsHotImage) + SHORT_BLOCKS * 4 + 48 + (size_t)d->nwbuf * sizeof(d->wbuf[0]);
	const size_t bytes = hot + 64 + (size_t)d->nimages * sizeof(d->images[0]);

	OpShort*        o = NULL;
	BcpsShortDraw*  s;
	uint8_t *       p, *body = NULL;
	uint64_t        seq = 0, frame, bend = 0;
	int             snap = 0;
	BcpsPark* const park = ParkFor(d);
	if (park && (body = BodyRoom((uint32_t)((bytes + 63) & ~(size_t)63), &bend))) {
		frame = g_front_frame; // the frame's end waits for every operation before it
		s = &park->s, p = body;
	} else {
		g_take_turn();
		SnapTake();
		if (!TargetsKnown(d->targets)) return 1; // the front makes them (bcps_mt_draw)
		seq = g_seq + 1;
		o = Reserve(OP_SHORT, bytes);
		if (!o) return 1;
		o->ready = 0, o->body = NULL, o->nbody = 0;
		frame = g_front_frame; // while the order is ours
		DrawnNoteAll(d->targets);
		for (int i = 0; i < d->nwbuf; i++) SnapMark(d->wbuf[i].base, d->wbuf[i].size, seq, 1);
		snap = SnapWay(!g_snapb.tail || g_s.draws + g_snapb.tail >= g_snapb.draws);
		Publish(&o->op);
		g_s.draws++;
		g_pass_turn();
		DrawReads(d, metas, seq);
		t->last = seq;
		ArenaTake(room, need, seq);
		s = &o->s;
		p = (uint8_t*)o + ((sizeof(OpShort) + 15) & ~(size_t)15);
	}
	const BcpsHotDraw* const h = PutHot(&p, metas, d, frame, seq, snap);
	const BcpsHotRange* const r = (const BcpsHotRange*)(h + 1);
	BcpsHotImage* const hi = (BcpsHotImage*)(uintptr_t)(r + h->nrange);
	if (snap) SnapTable(h, table, tb);
	s->t = t, s->table = cpu, s->table_va = va, s->table_bytes = tb, s->guest_sync = d->guest_sync;
	s->index_va = d->index_va, s->index_size = d->index_size;
	s->num_indices = d->num_indices, s->indexed = d->indexed;
	const uint32_t* const dw = d->ib + t->state + t->draw;
	s->w[0] = dw[1];
	if (d->indexed) {
		s->w[1] = dw[4], s->w[2] = dw[6], s->w[3] = dw[7], s->w[4] = dw[8], s->w[5] = dw[9];
		const uint64_t a = dw[7] | (uint64_t)dw[8] << 32;
		if (snap && d->index_size && a >= d->index_va && a < d->index_va + d->index_size) {
			const uint32_t c = SnapFor(snap, d->readable, d->readable_user, d->index_va, d->index_size, seq, frame, g_snapb.max);
			const uint64_t to = BCPS_NATIVE_SNAP_VA + c - 1 + (a - d->index_va);
			if (c) s->w[3] = (uint32_t)to, s->w[4] = (uint32_t)(to >> 32), s->index_size = 0;
		}
	} else s->w[1] = dw[3];
	for (int st = 0; st < 2; st++)
		for (int i = 0; i < nflat[st]; i++) {
			uint32_t* const w = (uint32_t*)(table + P4G_BIND_AT(flat_at[st][i]));
			const uint64_t  to = va + at_flat[st];
			w[0] = (uint32_t)to, w[1] = (w[1] & 0xffff0000u) | (uint32_t)(to >> 32 & 0xffff);
		}
	for (int i = 0; i < d->nimages; i++) {
		uint32_t w[8];
		hi[i].ver = hi[i].key && hi[i].slot >= 0 && hi[i].slot < P4G_BIND_MAX ? bcps_native_image_peek(hi[i].key, w, &hi[i].at) : 0;
		if (hi[i].ver) memcpy(table + P4G_BIND_AT(hi[i].slot), w, 32);
	}
	uint32_t* const block = (uint32_t*)p;
	int nb = 0;
	for (uint32_t i = 0; i <= h->nrange && nb >= 0; i++) {
		const uint64_t lo = i < h->nrange ? r[i].base : s->index_va, size = i < h->nrange ? r[i].size : s->index_size;
		if (!size) continue;
		if (size > 64u << 20 || lo + size < lo) nb = -1;
		for (uint64_t b = lo >> 20; nb >= 0 && b <= (lo + size - 1) >> 20; b++) {
			int k = 0;
			while (k < nb && block[k] != (uint32_t)b) k++;
			if (k < nb) continue;
			if (nb == SHORT_BLOCKS || b >> 32) nb = -1;
			else block[nb++] = (uint32_t)b;
		}
	}
	p += ((nb > 0 ? (size_t)nb : 0) * 4 + 15) & ~(size_t)15;
	s->nw = d->nwbuf, s->w_buf = d->nwbuf ? Put(&p, d->wbuf, (size_t)d->nwbuf * sizeof(d->wbuf[0])) : NULL;
	s->nblock = nb, s->block = block, s->hot = h, s->nimage = (uint32_t)d->nimages;
	if (o) o->hot = (uint32_t)(p - (uint8_t*)o);
	else park->nbody = (uint32_t)(p - body);
	p = (uint8_t*)(((uintptr_t)p + 63) & ~(uintptr_t)63);
	s->images = Put(&p, d->images, (size_t)d->nimages * sizeof(d->images[0]));
	memcpy(cpu, table, tb);
	for (int st = 0; st < 2; st++) {
		uint32_t zero[16] = {0};
		if (nf[st] < 16) memcpy(zero, fw[st], nf[st] * 4), memcpy(cpu + at_flat[st], zero, 64);
		else memcpy(cpu + at_flat[st], fw[st], nf[st] * 4);
	}
	_mm_sfence(); // before the native thread hears of it: the GPU may read it from then on
	if (o) {
		STORE(o->ready, 1);
		return 0;
	}
	t_arena.bhead = bend;
	park->body = body, park->freed = ArenaTake(room, need, ~0ull);
	__atomic_add_fetch(&t->parks, 1, __ATOMIC_RELAXED);
	g_park_put(park);
	return 0;
}
void bcps_mt_tpl_init(BcpsTpl* t) { t->nd.target_seed = LateSeed; }

void bcps_mt_finish(void) {
	if (g_running) Finish();
}
int bcps_mt_gds_op(int kind, uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, char* err, size_t errlen) {
	if (Start(err, errlen)) return -1;
	OpGds* o = Reserve(OP_GDS, sizeof(OpGds));
	o->kind = kind, o->dst = dst, o->src = src, o->bytes = bytes, o->value = value;
	if (kind == 1) NoteRead(src, bytes, g_seq + 1);
	if (kind == 3) NoteRead(src, bytes, g_seq + 1);
	if (kind >= 2) NoteRead(dst, bytes, g_seq + 1), DirtyAdd(dst, bytes), SnapMark(dst, bytes, g_seq + 1, true); // nobody else writes it before that is done
	Publish(&o->op);
	return 0;
}

int bcps_mt_query(uint64_t dst, uint64_t value, uint32_t n, char* err, size_t errlen) {
	if (Start(err, errlen)) return -1;
	OpQuery* o = Reserve(OP_QUERY, sizeof(OpQuery));
	o->dst = dst, o->value = value, o->n = n;
	Publish(&o->op);
	return 0;
}

static __thread bool g_last_inline; // builders may be past their turn
bool bcps_mt_last_compute_inline(void) { return g_last_inline; }

// A dispatch's table is 4 KB and holds a handful of descriptors. It went from the builder into the ring, from there into the native thread's
// cache and on to the GPU as a whole, three times 64 lines for the ten or so that hold anything: a quarter of the 3.3 us the native thread
// needed for a dispatch, and The Last of Us has 1280 a frame. Now only the lines in use travel. BCPS_NATIVE_TABLE_LINES=0 or 400000 in
// DIR/off: all of them. BCPS_NATIVE_TABLE_LINES=2: says if one that is left out held anything.
static uint32_t TableLines(const BcpsNativeCompute* c, uint64_t m[TABLE_WORDS]) {
	static int on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_TABLE_LINES") && *getenv("BCPS_NATIVE_TABLE_LINES") ? atoi(getenv("BCPS_NATIVE_TABLE_LINES")) : 1;
	const uint32_t n = (c->table_bytes + 63) / 64;
	bool           all = !on || (bcps_native_live() & 0x400000) || n <= P4G_TABLE_NUMWG / 64;
	memset(m, 0, TABLE_WORDS * sizeof(m[0]));
#define USE(at, len) do { for (uint32_t k_ = (uint32_t)(at) / 64, e_ = ((uint32_t)(at) + (uint32_t)(len) + 63) / 64; k_ < e_ && k_ < n; k_++) m[k_ / 64] |= 1ull << k_ % 64; } while (0)
	USE(64 * 32, 256); // push data: zeroes, but the shaders add them to their buffers' addresses
	USE(P4G_TABLE_NUMWG, 20);
	for (int i = 0; i < c->meta->nbind && !all; i++) {
		const P4gMetaBind* const b = &c->meta->bind[i];
		all = b->index >= P4G_BIND_MAX;
		if (all) break;
		const uint32_t at = P4G_BIND_AT(b->index);
		USE(at, 32);
		if (b->tab) continue; // the list lies elsewhere, its address here
		uint32_t d[4];
		memcpy(d, c->table + at, 16);
		const uint64_t va = d[0] | (uint64_t)(d[1] & 0xffffu) << 32; // something in the table itself
		if (va >= BCPS_NATIVE_TABLE_VA && va - BCPS_NATIVE_TABLE_VA < c->table_bytes) USE(va - BCPS_NATIVE_TABLE_VA, d[2]);
	}
	for (int i = 0; i < c->nimages && !all; i++)
		if (c->images[i].slot < 0 || c->images[i].slot >= P4G_BIND_MAX) all = true;
		else USE(P4G_BIND_AT(c->images[i].slot), 32);
	for (int i = 0; i < c->nwimages && !all; i++)
		if (c->wimages[i].tab || c->wimages[i].slot < 0 || c->wimages[i].slot >= P4G_BIND_MAX) all = true;
		else USE(P4G_BIND_AT(c->wimages[i].slot), 32);
	for (int i = 0; i < c->nsamplers && !all; i++)
		if (c->samplers[i].slot < 0 || c->samplers[i].slot >= P4G_BIND_MAX) all = true;
		else USE(P4G_BIND_AT(c->samplers[i].slot), 32);
	for (int i = 0; i < c->nbuffers && !all; i++)
		if (c->buffers[i].slot < 0 || c->buffers[i].slot >= P4G_BIND_MAX) all = true;
		else USE(P4G_BIND_AT(c->buffers[i].slot), 32);
	if (all) USE(0, c->table_bytes);
#undef USE
	uint32_t used = 0;
	for (int i = 0; i < TABLE_WORDS; i++) used += (uint32_t)__builtin_popcountll(m[i]);
	if (on == 2) {
		static uint64_t looked, bad;
		static const uint8_t zero[64];
		for (uint32_t k = 0; k < n; k++)
			if (!(m[k / 64] >> k % 64 & 1) && memcmp(c->table + k * 64, zero, k * 64 + 64 > c->table_bytes ? c->table_bytes - k * 64 : 64) && __atomic_fetch_add(&bad, 1, __ATOMIC_RELAXED) < 20)
				fprintf(stderr, "NATIVE-LINES %016" PRIx64 ": line %u of %u is in use\n", c->prog_hash, k, n);
		if (!(__atomic_add_fetch(&looked, 1, __ATOMIC_RELAXED) % 100000)) fprintf(stderr, "NATIVE-LINES %" PRIu64 " tables looked at, %" PRIu64 " lines missed, this one %u of %u\n", looked, bad, used, n);
	}
	return used;
}

// See BcpsNativeCompute::again_key. TABLE and META are the copies in the ring.
static inline uint64_t KeyMix(uint64_t h, const void* p, size_t n) {
	const uint8_t* b = (const uint8_t*)p;
	uint64_t       w;
	for (; n >= 8; b += 8, n -= 8) memcpy(&w, b, 8), h = (h ^ w) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
	if (n) w = 0, memcpy(&w, b, n), h = (h ^ w) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
	return h;
}
static uint64_t KeyImage(uint64_t h, const BcpsNativeImage* m) {
	const uint64_t v[4] = {(uint64_t)(uint32_t)m->slot << 32 | m->mip, m->base, m->single_mip, (uint64_t)(uintptr_t)m->tab};
	return KeyMix(KeyMix(h, v, sizeof(v)), m->sharp, sizeof(m->sharp));
}
static void AgainKey(BcpsNativeCompute* c, BcpsVary* vary) {
	static _Thread_local uint8_t t[P4G_TABLE_MAX];
	const size_t n = c->table_bytes;
	c->again_key = 0;
	const uint8_t* const packed = c->table; // see TableLines
	c->table = NULL;
	if (!c->guest_sync || c->indirect_va || n < P4G_TABLE_NUMWG + 20 || n > sizeof(t) || c->meta->nbind > 64) return;
	const uint64_t head[] = {c->prog_hash, c->code_dw, (uint64_t)c->rsrc1 << 32 | c->rsrc2, (uint64_t)c->rsrc3 << 32 | c->resource_limits, n,
	                         (uint64_t)(uint32_t)c->nimages << 32 | (uint32_t)c->nwimages, (uint64_t)(uint32_t)c->nbuffers << 32 | (uint32_t)c->nsamplers, (uint32_t)c->meta->nbind,
	                         c->gpu_part};
	uint64_t h = KeyMix(0x1234567, head, sizeof(head));
	h = KeyMix(h, c->num_thread, sizeof(c->num_thread)), h = KeyMix(h, c->start, sizeof(c->start));
	h = KeyMix(h, c->lines, sizeof(c->lines));
	LinesOpen(t, packed, c->lines);
	if (n & 63) memset(t + n, 0, 64 - (n & 63)); // behind the table's end the last line holds anything, and no two keys were the same
	uint32_t nv = 0;
	int      flat = -1;
	for (int i = 0; i < c->meta->nbind; i++) {
		const P4gMetaBind* const b = &c->meta->bind[i];
		const uint32_t id[4] = {b->index, b->type, b->written, b->navail};
		h = KeyMix(h, id, sizeof(id));
		if (b->index >= P4G_BIND_MAX) return;
		if (b->type == P4G_BIND_FLATBUF && flat < 0) flat = (int)b->index;
		if (b->type != P4G_BIND_GUEST) continue;
		if (b->written || b->navail < 4) { h = KeyMix(h, b->words, 16); continue; }
		BcpsVary* const v = &vary[nv++];
		v->index = b->index, v->snapped = c->snapped >> i & 1;
		memcpy(v->words, b->words, 16), memcpy(v->desc, t + P4G_BIND_AT(b->index), 16), memset(t + P4G_BIND_AT(b->index), 0, 16);
	}
	if (flat >= 0) {
		uint32_t d[4];
		memcpy(d, t + P4G_BIND_AT(flat), 16);
		const uint64_t va = d[0] | (uint64_t)(d[1] & 0xffffu) << 32;
		if (va < BCPS_NATIVE_TABLE_VA || va - BCPS_NATIVE_TABLE_VA + d[2] > n) return;
		c->flat_at = (uint32_t)(va - BCPS_NATIVE_TABLE_VA), c->flat_len = d[2];
		memset(t + c->flat_at, 0, c->flat_len);
	} else c->flat_at = c->flat_len = 0;
	memset(t + P4G_TABLE_NUMWG, 0, 20);
	EACH_LINE(c->lines, l) h = KeyMix(h, t + l * 64, 64);
	for (int i = 0; i < c->nimages; i++) h = KeyImage(h, &c->images[i]);
	for (int i = 0; i < c->nwimages; i++) h = KeyImage(h, &c->wimages[i]);
	for (int i = 0; i < c->nbuffers; i++) {
		const uint64_t v[3] = {(uint32_t)c->buffers[i].slot, c->buffers[i].base, c->buffers[i].size};
		h = KeyMix(h, v, sizeof(v));
	}
	for (int i = 0; i < c->nsamplers; i++) h = KeyMix(KeyMix(h, &c->samplers[i].slot, 4), c->samplers[i].sharp, 16);
	c->nvary = nv, c->vary = vary;
	c->again_key = h ? h : 1;
}

// The builder's part of a dispatch on buffers alone (BcpsShortCs). Whatever is not plain goes the long way.
static bool ShortCsMay(const BcpsNativeCompute* c) {
	static int on = -1; // BCPS_NATIVE_SHORT_CS=0
	if (on < 0) on = !(getenv("BCPS_NATIVE_SHORT_CS") && *getenv("BCPS_NATIVE_SHORT_CS") == '0');
	return on && !(LOAD(bcps_live_bits) & 0x800000) && c->gpu_part && !c->indirect_va && !c->nimages && !c->nwimages && c->nbuffers > 0 && c->nbuffers <= 32 && c->meta->nbind <= 64 && c->code &&
	       c->code_dw && (c->rsrc2 >> 1 & 0x1f) == 2;
}
static size_t ShortCsBytes(const BcpsNativeCompute* c) {
	return ShortCsMay(c) ? Pad16(sizeof(BcpsShortCs)) + Pad16((size_t)c->meta->nbind * sizeof(BcpsCsRange)) + BCPS_CS_WORDS * 4 : 0;
}
uint64_t bcps_mt_shcs_no[24]; // why the builders leave a dispatch to the long way
#define SHCS_B(i) do { __atomic_add_fetch(&bcps_mt_shcs_no[i], 1, __ATOMIC_RELAXED); return; } while (0)
static void ShortCs(OpCompute* o, uint8_t* p) {
	static _Thread_local _Alignas(64) uint8_t t[P4G_TABLE_MAX];
	BcpsNativeCompute* const c = &o->c;
	c->sh = NULL;
	if (!ShortCsMay(c)) SHCS_B(c->nimages || c->nwimages ? 0 : c->nbuffers < 1 ? 13 : 1);
	if (o->op.asc) SHCS_B(14);
	if (p + ShortCsBytes(c) > (uint8_t*)o + o->op.bytes) SHCS_B(15);
	uint64_t threads = 1;
	for (int i = 0; i < 3; i++) {
		if (!c->dim[i] || c->dim[i] > 1u << 24 || !c->num_thread[i] || c->num_thread[i] > 1024) SHCS_B(2);
		threads *= c->dim[i];
		if (threads > 1u << 24) SHCS_B(3);
	}
	threads *= (uint64_t)c->num_thread[0] * c->num_thread[1] * c->num_thread[2];
	LinesOpen(t, o->packed, c->lines);
	BcpsShortCs* const s = (BcpsShortCs*)p;
	BcpsCsRange* const r = (BcpsCsRange*)(p + Pad16(sizeof(BcpsShortCs)));
	uint32_t* const    w = (uint32_t*)((uint8_t*)r + Pad16((size_t)c->meta->nbind * sizeof(BcpsCsRange)));
	uint32_t           n = 0;
	int                flat = -1;
	for (int i = 0; i < c->nsamplers; i++) {
		uint32_t d[4];
		if (bcps_native_sampler_desc(&c->samplers[i], d)) SHCS_B(4);
		memcpy(t + P4G_BIND_AT(c->samplers[i].slot), d, 16);
	}
	for (int i = 0; i < c->meta->nbind; i++) {
		const P4gMetaBind* const b = &c->meta->bind[i];
		if (b->index >= P4G_BIND_MAX) SHCS_B(5);
		if (b->type == P4G_BIND_SAMPLER) continue;
		uint32_t* const d = (uint32_t*)(t + P4G_BIND_AT(b->index));
		uint64_t        at = d[0] | (uint64_t)(d[1] & 0xffffu) << 32;
		if (b->type == P4G_BIND_FLATBUF) {
			if (flat >= 0 || at < BCPS_NATIVE_TABLE_VA || at - BCPS_NATIVE_TABLE_VA + d[2] > c->table_bytes) SHCS_B(6);
			flat = (int)b->index;
			continue;
		}
		if (b->type != P4G_BIND_GUEST || !b->has_sharp || b->navail < 3) SHCS_B(7);
		const uint64_t base = b->words[0] | (uint64_t)(b->words[1] & 0xFFF) << 32;
		const uint32_t stride = (b->words[1] >> 16) & 0x3FFF;
		const uint64_t size = P4gVBytes(b->words);
		const uint32_t ds = d[1] >> 16 & 0x3fff;
		uint64_t       bytes = ds ? (uint64_t)d[2] * ds : d[2];
		if (!base || !size) {
			if (b->written || bytes) SHCS_B(8);
			continue;
		}
		const bool snapped = c->snapped >> i & 1;
		if (b->written) { // in place
			int k = 0;
			while (k < c->nbuffers && c->buffers[k].slot != (int)b->index) k++;
			if (k == c->nbuffers || snapped || !c->buffers[k].base || !c->buffers[k].size) SHCS_B(9);
			bcps_native_buffer_desc(at = c->buffers[k].base, bytes = c->buffers[k].size, d);
		}
		if (!snapped && bytes && (at < base || at + bytes > base + size)) SHCS_B(10); // the native thread looks at BASE and SIZE only
		r[n].base = base, r[n].size = size, r[n].written = b->written, r[n].snapped = snapped;
		r[n++].fill = !b->written ? 0 : threads * (stride ? stride : 4) >= size ? 1 : threads * (stride > 16 ? stride : 16) >= size ? 2 : 0;
	}
	for (int i = 0; i < c->nbuffers; i++) { // each of them one of the bindings above
		int k = 0;
		while (k < c->meta->nbind && !(c->meta->bind[k].type == P4G_BIND_GUEST && c->meta->bind[k].written && (int)c->meta->bind[k].index == c->buffers[i].slot)) k++;
		if (k == c->meta->nbind) SHCS_B(11);
	}
	const uint32_t need = (c->table_bytes + 255) & ~255u; // a line of the GPU's cache holds one table's data alone
	const uint64_t room = ArenaRoom(need);
	if (room == ~0ull) SHCS_B(12);
	uint8_t* const cpu = t_arena.cpu + room % t_arena.bytes;
	const uint64_t va = t_arena.va + room % t_arena.bytes;
	if (flat >= 0) {
		uint32_t* const d = (uint32_t*)(t + P4G_BIND_AT(flat));
		const uint64_t  at = va + ((d[0] | (uint64_t)(d[1] & 0xffffu) << 32) - BCPS_NATIVE_TABLE_VA);
		bcps_native_buffer_desc(at, d[2], d);
	}
	memset(t + P4G_TABLE_NUMWG, 0, 8);
	memcpy(t + P4G_TABLE_NUMWG + 8, c->dim, 12);
	EACH_LINE(c->lines, l) memcpy(cpu + l * 64, t + l * 64, 64);
	_mm_sfence(); // before the native thread hears of it
	ArenaTake(room, need, o->op.seq);
	s->table_va = va, s->range = r, s->nrange = n, s->w = w, s->nw = bcps_native_cs_words(c, 0, va, w);
	c->sh = s;
}

int bcps_mt_compute(const BcpsNativeCompute* c, char* err, size_t errlen) {
	g_last_inline = true;
	if (Start(err, errlen)) return -1;
	const uint32_t h = (uint32_t)c->prog_hash;
	const bool     queue = c->gpu_part || !c->nbuffers; // else the CPU may read what it writes: at once, here
	for (int i = 0; i < c->nbuffers; i++) SnapMark(c->buffers[i].base, c->buffers[i].size, g_seq + 1, c->gpu_part ? 1 : 2);
	for (int i = 0; i < c->nwimages; i++) SnapMark(c->wimages[i].base, c->wimages[i].tiling.size, g_seq + 1, 2);
	if (!queue || !c->meta || !c->table) {
		if (DiagFrame()) {
			fprintf(stderr, "NATIVE-TT-ICS %08x wimg=%d dim=%ux%ux%u behind=%" PRIu64, h, c->nwimages, c->dim[0], c->dim[1],
			        c->dim[2], g_seq - LOAD(g_done));
			for (int i = 0; i < c->nbuffers; i++)
				fprintf(stderr, " w=%#" PRIx64 "+%" PRIu64, c->buffers[i].base, c->buffers[i].size);
			fprintf(stderr, "\n");
		}
		InlineBegin();
		const double t0 = bcps_native_now_us();
		const int rc = bcps_native_compute(c, err, errlen);
		if (g_tl_on) bcps_tl_add("i.cs", h, t0);
		InlineDone();
		g_s.cinline++;
		return rc;
	}
	const uint64_t seq = g_seq + 1;
	uint64_t       lines[TABLE_WORDS];
	const size_t   packed_bytes = TableLines(c, lines) * 64u;
	const size_t   bytes = Pad16(sizeof(OpCompute)) + packed_bytes + MetaBytes(c->meta) +
	                     Pad16((size_t)c->nimages * sizeof(c->images[0])) +
	                     Pad16((size_t)c->nwimages * sizeof(c->wimages[0])) +
	                     Pad16((size_t)c->nsamplers * sizeof(c->samplers[0])) +
	                     Pad16((size_t)c->nbuffers * sizeof(c->buffers[0])) + Pad16((size_t)c->meta->nbind * sizeof(BcpsVary)) + ShortCsBytes(c);
	if (DiagFrame()) fprintf(stderr, "NATIVE-TT-QCS %08x wimg=%d buf=%d\n", h, c->nwimages, c->nbuffers);
	OpCompute* o = Reserve(OP_COMPUTE, bytes);
	if (!o) {
		snprintf(err, errlen, "dispatch does not fit the two-thread ring (%zu bytes)", bytes);
		return -1;
	}
	o->ready = 0;
	const uint64_t frame = g_front_frame; // while the order is ours
	const int      snap = SnapWay(!g_snapb.tail || g_s.draws + g_snapb.tail >= g_snapb.draws);
	for (int i = 0; i < c->nwimages; i++) DirtyAdd(c->wimages[i].base, c->wimages[i].tiling.size);
	for (int i = 0; i < c->nbuffers; i++) DirtyAdd(c->buffers[i].base, c->buffers[i].size);
	g_s.computes++;
	Publish(&o->op);
	if (g_short_turn && g_pass_turn) {
		if (g_labels_behind) g_labels_behind(); // they need this operation's place in the order, not its copy
		g_pass_turn(); // the copy and the notes of what it reads need no turn
	}
	uint8_t* p = (uint8_t*)o + Pad16(sizeof(OpCompute));
	o->c = *c;
	uint8_t* const table = p;
	memcpy(o->c.lines, lines, sizeof(lines));
	EACH_LINE(lines, l) memcpy(p, c->table + l * 64, 64), p += 64;
	o->packed = o->c.table = table; // AgainKey takes it out again: the native thread opens it into a table of its own
	o->c.snapped = 0;
	if (snap)
		for (int i = 0; i < c->meta->nbind && i < 64; i++) { // its constants, as for draws
			const P4gMetaBind* b = &c->meta->bind[i];
			if (b->type != P4G_BIND_GUEST || b->navail < 3 || !b->has_sharp || b->written || b->index >= P4G_BIND_MAX) continue;
			const uint64_t base = b->words[0] | (uint64_t)(b->words[1] & 0xFFF) << 32;
			const uint32_t stride = (b->words[1] >> 16) & 0x3FFF, size = P4gVBytes(b->words);
			uint32_t* const w = (uint32_t*)(table + LineAt(lines, P4G_BIND_AT(b->index)));
			if ((w[0] | (uint64_t)(w[1] & 0xffff) << 32) != base || DrawnHit(base, size)) continue;
			const uint32_t at = SnapFor(snap, c->readable, c->readable_user, base, size, seq, frame, g_snapb.max);
			if (!at) continue;
			const uint64_t va = BCPS_NATIVE_SNAP_VA + at - 1;
			w[0] = (uint32_t)va, w[1] = (w[1] & 0xffff0000u) | (uint32_t)(va >> 32);
			o->c.snapped |= 1ull << i;
		}
	o->c.meta = PutMeta(&p, c->meta);
	o->c.images = Put(&p, c->images, (size_t)c->nimages * sizeof(c->images[0]));
	o->c.wimages = Put(&p, c->wimages, (size_t)c->nwimages * sizeof(c->wimages[0]));
	o->c.samplers = Put(&p, c->samplers, (size_t)c->nsamplers * sizeof(c->samplers[0]));
	o->c.buffers = Put(&p, c->buffers, (size_t)c->nbuffers * sizeof(c->buffers[0]));
	AgainKey(&o->c, (BcpsVary*)p), p += Pad16((size_t)c->meta->nbind * sizeof(BcpsVary));
	ShortCs(o, p);
	NoteMetaReads(c->meta, seq);
	for (int i = 0; i < c->nimages; i++)
		if (c->images[i].tab) NoteTable(c->images[i].tab, seq);
		else NoteRead(c->images[i].base, c->images[i].tiling.size, seq);
	for (int i = 0; i < c->nbuffers; i++)
		if (c->gpu_part) NoteRead(c->buffers[i].base, c->buffers[i].size, seq); // written in place
	STORE(o->ready, 1);
	g_last_inline = false;
	return 0;
}

// BCPS_NATIVE_TT_ROWDIAG=<frame>: is a copy into a buffer in use a real overwrite? For each row batch of that frame:
// rows whose granule has an unfinished reader, how many of those change bytes, and how many change bytes that were
// already written in this frame (only these can be bytes an earlier draw of the frame was meant to see).
static void RowDiag(uint64_t dst_base, uint64_t src_base, const uint32_t* ctl, uint32_t n, uint32_t stride, bool busy) {
	if (!DiagFrame()) return;
	static uint64_t seen[1 << 16];
	uint32_t nb = 0, nchg = 0, nre = 0, nzero = 0;
	uint64_t lo = ~0ull, hi = 0;
	for (uint32_t i = 0; i < n; i++) {
		const uint64_t dst = dst_base + (uint64_t)ctl[i * 3] * stride, src = src_base + (uint64_t)ctl[i * 3 + 1] * stride;
		const uint64_t size = ((uint64_t)ctl[i * 3 + 2] + 1) * stride;
		if (dst < lo) lo = dst;
		if (dst + size > hi) hi = dst + size;
		const bool rb = ReaderBusy(dst, size);
		nb += rb;
		for (uint64_t o = 0; o < size; o += stride) {
			const void* a = (const void*)(uintptr_t)(dst + o);
			const bool  chg = memcmp(a, (const void*)(uintptr_t)(src + o), stride) != 0;
			const uint64_t key = dst + o;
			uint32_t h = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 48), k = 0;
			while (seen[h] && seen[h] != key && k++ < 64) h = (h + 1) & 0xffff;
			if (rb && chg) nchg++;
			if (rb && chg && seen[h] == key) nre++;
			if (rb && chg && !*(const uint64_t*)a) nzero++;
			seen[h] = key;
		}
	}
	fprintf(stderr,
	        "NATIVE-TT-ROWS rows=%u stride=%u dst=%#" PRIx64 "+%#" PRIx64 " busy=%d busy_rows=%u changed=%u rewritten=%u "
	        "was_zero=%u behind=%" PRIu64 "\n", n, stride, lo, hi - lo, busy, nb, nchg, nre, nzero, g_seq - LOAD(g_gpu_done));
}

// The front is about to write [dst, dst+size) in guest memory: finish earlier readers of it.
static void BeforeWrite(uint64_t dst, uint64_t size) {
	SnapMark(dst, size, g_seq + 1, false);
	const bool busy = ReaderBusy(dst, size);
	if (DiagFrame())
		fprintf(stderr, "NATIVE-TT-WRITE dst=%#" PRIx64 "+%" PRIu64 " busy=%d old=%08x behind=%" PRIu64 "\n", dst, size, busy,
		        *(const uint32_t*)(uintptr_t)dst, g_seq - LOAD(g_gpu_done));
	if (!g_strict || !busy) return;
	if (g_tl_on) fprintf(stderr, "TL-WRITE dst=%#" PRIx64 "+%" PRIu64 " behind=%" PRIu64 "\n", dst, size, g_seq - LOAD(g_gpu_done));
	Op* op = Reserve(OP_FLUSH, sizeof(Op));
	Publish(op);
	g_s.flushes++;
	WaitFor(g_seq, &g_s.drain_us);
	OwnerSnapshot();
}
static void AfterWrite(uint64_t dst, uint64_t size) {
	OpNote* o = Reserve(OP_NOTE, sizeof(OpNote));
	o->base = dst, o->size = size;
	SnapMark(dst, size, o->op.seq, false);
	Publish(&o->op);
	g_s.notes++;
}

// Guest memory [lo, lo+size) changes when the GPU gets to the next operation: see g_rp.
static void PendNote(uint64_t lo, uint64_t size) {
	if (g_nrp == ROWPEND) RowsPendPrune();
	if (g_nrp == ROWPEND) { // give up precision
		if (lo < g_rp[0].lo) g_rp[0].lo = lo;
		if (lo + size > g_rp[0].hi) g_rp[0].hi = lo + size;
		g_rp[0].seq = g_seq + 1;
	} else g_rp[g_nrp].lo = lo, g_rp[g_nrp].hi = lo + size, g_rp[g_nrp++].seq = g_seq + 1;
	if (lo < g_rp_lo) g_rp_lo = lo;
	if (lo + size > g_rp_hi) g_rp_hi = lo + size;
	SnapMark(lo, size, g_seq + 1, true);
	NoteRead(lo, size, g_seq + 1); // a write by the front has to wait for it
}
// The GPU's command processor does it, in order (BCPS_NATIVE_GPU_DMA=0: the CPU, after everything before it is finished).
bool bcps_mt_gpu_dma_on(void) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_GPU_DMA") && *getenv("BCPS_NATIVE_GPU_DMA") == '0');
	return on && g_gpurows && g_strict;
}
static bool DmaQueue(uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value) {
	if (((dst | src | bytes) & 3) || (src && src < dst + bytes && dst < src + bytes)) return false;
	PendNote(dst, bytes);
	if (src) NoteRead(src, bytes, g_seq + 1);
	OpDma* o = Reserve(OP_DMA, sizeof(OpDma));
	o->dst = dst, o->src = src, o->bytes = bytes, o->value = value;
	Publish(&o->op);
	return true;
}
// Where the game draws to (the front's order). A picture of ours stands for that memory: its bytes reach it only when something
// reads them, in the queue, maybe after the game has put something else there. So what the memory holds now says nothing about
// what it will hold in the queue's order: fills and copies there go into the queue as well.
#define DRAWN_MAX 64
static struct { uint64_t lo, hi, use; } g_drawn[DRAWN_MAX]; // and the HTILE of depth targets
static uint64_t g_drawn_use;
static void DrawnNote(uint64_t lo, uint64_t size) {
	static int last;
	if (!lo || !size) return;
	int at = 0;
	if (g_drawn[last].lo == lo && g_drawn[last].hi == lo + size) at = last;
	else
		for (int i = 0; i < DRAWN_MAX; i++) {
			if (g_drawn[i].lo == lo && g_drawn[i].hi == lo + size) {
				at = i;
				break;
			}
			if (g_drawn[i].use < g_drawn[at].use) at = i;
		}
	g_drawn[at].lo = lo, g_drawn[at].hi = lo + size, g_drawn[at].use = ++g_drawn_use;
	last = at;
}
static void DrawnNoteAll(const P4gTargets* t) { // in turn: one draw after the other has the same targets
	static uint64_t last;
	uint64_t        key = t->have_depth ? t->depth.guest_va ^ t->depth.stencil_guest_va << 20 ^ (uint64_t)t->depth.width << 44 ^ (uint64_t)t->depth.height << 28 ^ t->depth.htile_va * 3 ^ t->depth.bpe : 1;
	for (int i = 0; i < t->ncolour; i++)
		key = (key ^ t->colour[i].guest_va ^ (uint64_t)t->colour[i].width << 44 ^ (uint64_t)t->colour[i].height << 20 ^ (uint64_t)t->colour[i].bpe << 12) * 0x9E3779B97F4A7C15ull, key ^= key >> 31;
	if (key == last) return;
	last = key;
	for (int i = 0; i < t->ncolour; i++) DrawnNote(t->colour[i].guest_va, (uint64_t)t->colour[i].width * t->colour[i].height * t->colour[i].bpe);
	if (t->have_depth) {
		DrawnNote(t->depth.guest_va, (uint64_t)t->depth.width * t->depth.height * t->depth.bpe);
		DrawnNote(t->depth.stencil_guest_va, (uint64_t)t->depth.width * t->depth.height);
		if (t->depth.htile_va) DrawnNote(t->depth.htile_va, (uint64_t)((t->depth.width + 511) / 512) * ((t->depth.height + 511) / 512) * 16384);
	}
}
static bool DrawnHit(uint64_t base, uint64_t size) {
	for (int i = 0; i < DRAWN_MAX; i++)
		if (base < g_drawn[i].hi && g_drawn[i].lo < base + size) return true;
	return false;
}
int bcps_mt_cp_fill(uint64_t dst, uint32_t num_bytes, uint32_t value, bool is_gds, bool pending, char* err, size_t errlen) {
	if (Start(err, errlen)) return -1;
	if (!is_gds && dst && num_bytes && dst + num_bytes > dst && num_bytes <= (64u << 20) && bcps_mt_gpu_dma_on() &&
	    (pending || DirtyHit(dst, num_bytes) || DrawnHit(dst, num_bytes) || ReaderBusy(dst, num_bytes)) && DmaQueue(dst, 0, num_bytes, value))
		return 0;
	if (is_gds || !dst || !num_bytes || (num_bytes & 3) || dst + num_bytes < dst || DirtyHit(dst, num_bytes)) {
		InlineBegin();
		if (DiagFrame()) fprintf(stderr, "NATIVE-TT-INLINE cp_fill dst=%#" PRIx64 " behind=%" PRIu64 "\n", dst, g_seq - LOAD(g_done));
		const double t0 = bcps_native_now_us();
		SnapMark(dst, num_bytes, g_seq + 1, true);
		const int rc = bcps_native_cp_fill(dst, num_bytes, value, is_gds, err, errlen);
		if (g_tl_on) bcps_tl_add("i.fill", dst, t0);
		InlineDone();
		return rc;
	}
	const uint32_t* w = (const uint32_t*)(uintptr_t)dst;
	uint32_t        same = 0;
	while (same < num_bytes / 4 && w[same] == value) same++;
	if (same == num_bytes / 4) return 0;
	BeforeWrite(dst, num_bytes);
	if (bcps_native_host_fill(dst, num_bytes, value)) {
		snprintf(err, errlen, "CP fill: guest write %#" PRIx64 " (%u) failed", dst, num_bytes);
		return -1;
	}
	AfterWrite(dst, num_bytes);
	return 0;
}

int bcps_mt_cp_copy(uint64_t dst, uint64_t src, uint32_t num_bytes, bool dst_gds, bool src_gds, bool pending, char* err,
                    size_t errlen) {
	if (Start(err, errlen)) return -1;
	if (!dst_gds && !src_gds && dst && src && num_bytes && num_bytes <= (64u << 20) && dst + num_bytes > dst && src + num_bytes > src && bcps_mt_gpu_dma_on() &&
	    (pending || DirtyHit(dst, num_bytes) || DirtyHit(src, num_bytes) || DrawnHit(dst, num_bytes) || DrawnHit(src, num_bytes) || ReaderBusy(dst, num_bytes)) &&
	    DmaQueue(dst, src, num_bytes, 0))
		return 0;
	if (dst_gds || src_gds || !dst || !src || !num_bytes || num_bytes > (64u << 20) || dst + num_bytes < dst ||
	    src + num_bytes < src || DirtyHit(dst, num_bytes) || DirtyHit(src, num_bytes)) {
		InlineBegin();
		if (DiagFrame()) fprintf(stderr, "NATIVE-TT-INLINE cp_copy dst=%#" PRIx64 " behind=%" PRIu64 "\n", dst, g_seq - LOAD(g_done));
		const double t0 = bcps_native_now_us();
		SnapMark(dst, num_bytes, g_seq + 1, true);
		const int rc = bcps_native_cp_copy(dst, src, num_bytes, dst_gds, src_gds, err, errlen);
		if (g_tl_on) bcps_tl_add("i.copy", dst, t0);
		InlineDone();
		return rc;
	}
	if (!memcmp((const void*)(uintptr_t)dst, (const void*)(uintptr_t)src, num_bytes)) return 0;
	BeforeWrite(dst, num_bytes);
	if (bcps_native_host_copy(dst, src, num_bytes)) {
		snprintf(err, errlen, "CP copy: guest write %#" PRIx64 " (%u) failed", dst, num_bytes);
		return -1;
	}
	AfterWrite(dst, num_bytes);
	return 0;
}

// Queue the rows for the GPU: the destination is still read by earlier work, or an earlier such copy is not done yet.
// Rows close to each other form one piece; an operation holds what fits a slot (64 KB) and a few dozen pieces.
#define ROWS_BYTES (60u * 1024)
#define ROWS_RUNS 1024
#define ROWS_PIECES 40
#define ROWS_GAP 4096u
typedef struct {
	OpRows*  o;
	uint64_t base, lo, hi; // base of the operation, piece being built
	uint32_t nrun, at, pieces;
	uint64_t (*q)[2];
	int*     nq;
} RowsOut;
static void RowsPiece(RowsOut* r) {
	if (r->hi <= r->lo) return;
	if (g_nrp == ROWPEND) RowsPendPrune();
	if (g_nrp == ROWPEND) { // give up precision
		if (r->lo < g_rp[0].lo) g_rp[0].lo = r->lo;
		if (r->hi > g_rp[0].hi) g_rp[0].hi = r->hi;
		g_rp[0].seq = g_seq + 1;
	} else g_rp[g_nrp].lo = r->lo, g_rp[g_nrp].hi = r->hi, g_rp[g_nrp++].seq = g_seq + 1;
	if (r->lo < g_rp_lo) g_rp_lo = r->lo;
	if (r->hi > g_rp_hi) g_rp_hi = r->hi;
	SnapMark(r->lo, r->hi - r->lo, g_seq + 1, true);
	NoteRead(r->lo, r->hi - r->lo, g_seq + 1); // a write by the front has to wait for it
	if (*r->nq < BCPS_MT_ROWQ) r->q[*r->nq][0] = r->lo, r->q[(*r->nq)++][1] = r->hi - r->lo;
	else {
		uint64_t* q = r->q[BCPS_MT_ROWQ - 1];
		const uint64_t lo = q[0] < r->lo ? q[0] : r->lo, hi = q[0] + q[1] > r->hi ? q[0] + q[1] : r->hi;
		q[0] = lo, q[1] = hi - lo;
	}
	r->lo = r->hi = 0;
	r->pieces++;
}
static void RowsDone(RowsOut* r) {
	RowsPiece(r);
	if (r->o && r->nrun) {
		uint64_t lo = ~0ull, hi = 0;
		uint32_t* runs = (uint32_t*)(r->o + 1);
		for (uint32_t i = 0; i < r->nrun; i++) {
			if (runs[i * 2] < lo) lo = runs[i * 2];
			if ((uint64_t)runs[i * 2] + runs[i * 2 + 1] > hi) hi = (uint64_t)runs[i * 2] + runs[i * 2 + 1];
		}
		r->o->nrun = r->nrun, r->o->bytes = r->at, r->o->dst = r->base, r->o->span = hi;
		// The unused run slots leave a gap before the data: close it.
		memmove(runs + r->nrun * 2, runs + ROWS_RUNS * 2, r->at);
		Publish(&r->o->op);
	}
	r->o = NULL, r->nrun = r->at = r->pieces = 0;
}
static bool RowsQueue(uint64_t dst_base, uint64_t src_base, const uint32_t* ctl, uint32_t n, uint32_t stride,
                      bool pending, uint64_t (*queued)[2], int* nqueued) {
	uint64_t bytes = 0, top = 0, last = 0;
	if (!n || n > 8192 || (dst_base & 3) || !stride || (stride & 3)) return false;
	for (uint32_t i = 0; i < n; i++) {
		bytes += ((uint64_t)ctl[i * 3 + 2] + 1) * stride;
		if ((uint64_t)ctl[i * 3] * stride > last) last = (uint64_t)ctl[i * 3] * stride;
	}
	if (bytes > 1024 * 1024 || last > 0xf0000000ull) return false;
	RowsOut r = {.base = dst_base, .q = queued, .nq = nqueued};
	for (uint32_t i = 0; i < n; i++) {
		uint64_t dst = dst_base + (uint64_t)ctl[i * 3] * stride, src = src_base + (uint64_t)ctl[i * 3 + 1] * stride;
		uint32_t left = (ctl[i * 3 + 2] + 1) * stride;
		// Without an earlier copy on its way, bytes that are there already need no copy (unless a row above wrote them).
		if (!pending && dst >= top && !memcmp((const void*)(uintptr_t)dst, (const void*)(uintptr_t)src, left)) continue;
		if (dst + left > top) top = dst + left;
		while (left) {
			const bool near = r.hi && dst <= r.hi + ROWS_GAP && dst + ROWS_GAP >= r.lo;
			if (!near) RowsPiece(&r);
			if (r.o && (r.at >= ROWS_BYTES || r.nrun >= ROWS_RUNS || r.pieces >= ROWS_PIECES)) RowsDone(&r);
			if (!r.o) r.o = Reserve(OP_ROWS, sizeof(OpRows) + ROWS_RUNS * 8 + ROWS_BYTES);
			uint32_t* runs = (uint32_t*)(r.o + 1);
			const uint32_t size = left < ROWS_BYTES - r.at ? left : ROWS_BYTES - r.at, off = (uint32_t)(dst - dst_base);
			memcpy((uint8_t*)(runs + ROWS_RUNS * 2) + r.at, (const void*)(uintptr_t)src, size);
			r.at += size;
			if (r.nrun && runs[r.nrun * 2 - 2] + runs[r.nrun * 2 - 1] == off) runs[r.nrun * 2 - 1] += size;
			else runs[r.nrun * 2] = off, runs[r.nrun * 2 + 1] = size, r.nrun++;
			if (!r.hi) r.lo = dst, r.hi = dst + size;
			if (dst < r.lo) r.lo = dst;
			if (dst + size > r.hi) r.hi = dst + size;
			dst += size, src += size, left -= size;
		}
	}
	RowsDone(&r);
	return true;
}
bool bcps_mt_gpu_rows_on(void) { return g_gpurows; }

int bcps_mt_cp_copy_rows(uint64_t dst_base, uint64_t src_base, uint64_t ctl_base, uint32_t dim_x, uint32_t stride,
                         bool pending, uint64_t (*queued)[2], int* nqueued, char* err, size_t errlen) {
	if (Start(err, errlen)) return -1;
	*nqueued = 0;
	if (g_gpurows && ctl_base && dst_base && src_base && stride && dim_x <= (1u << 20)) {
		RowsPendPrune();
		const uint32_t* c = (const uint32_t*)(uintptr_t)ctl_base;
		for (uint32_t i = 0; g_nrp && i < dim_x; i++) {
			const uint64_t sz = ((uint64_t)c[i * 3 + 2] + 1) * stride;
			const uint64_t d = dst_base + (uint64_t)c[i * 3] * stride, s = src_base + (uint64_t)c[i * 3 + 1] * stride;
			pending |= RowsPendHit(d, sz);
			if (!RowsPendHit(s, sz)) continue;
			Finish(); // copies what an earlier copy has not written yet
			RowsPendPrune();
			pending = false;
			break;
		}
	}
	// Results of dispatches in either range go through the native runtime, once everything is done.
	for (uint32_t i = 0; pending && i < dim_x; i++) {
		const uint32_t* c = (const uint32_t*)(uintptr_t)ctl_base;
		const uint64_t  sz = ((uint64_t)c[i * 3 + 2] + 1) * stride;
		if (DirtyHitCs(dst_base + (uint64_t)c[i * 3] * stride, sz) || DirtyHitCs(src_base + (uint64_t)c[i * 3 + 1] * stride, sz)) {
			Finish();
			pending = false;
		}
	}
	if (pending && RowsQueue(dst_base, src_base, (const uint32_t*)(uintptr_t)ctl_base, dim_x, stride, true, queued, nqueued)) return 0;
	if (pending) Finish();
	bool slow = !stride || !dst_base || !src_base || !ctl_base || !dim_x || dim_x > (1u << 20);
	// Rows are {dst index, src index, count - 1}; consecutive destination rows merge into runs.
	const uint32_t* ctl = (const uint32_t*)(uintptr_t)ctl_base;
	bool     busy = false;
	uint32_t nchanged = 0;
	for (uint32_t i = 0; !slow && i < dim_x; i++) {
		const uint64_t dst = dst_base + (uint64_t)ctl[i * 3] * stride, src = src_base + (uint64_t)ctl[i * 3 + 1] * stride;
		const uint64_t size = ((uint64_t)ctl[i * 3 + 2] + 1) * stride;
		if (size > (64u << 20) || dst + size < dst || src + size < src) slow = true;
		else if (DirtyHit(dst, size) || DirtyHit(src, size)) slow = true, g_s.dirty_slow++;
		else if (memcmp((const void*)(uintptr_t)dst, (const void*)(uintptr_t)src, size)) {
			nchanged++;
			if (g_strict && !busy) busy = ReaderBusy(dst, size);
		}
	}
	if (slow) {
		InlineBegin();
		if (DiagFrame()) fprintf(stderr, "NATIVE-TT-INLINE cp_copy_rows dst=%#" PRIx64 " behind=%" PRIu64 "\n", dst_base, g_seq - LOAD(g_done));
		const double t0 = bcps_native_now_us();
		for (uint32_t i = 0; ctl && dst_base && i < dim_x && i < (1u << 20); i++)
			SnapMark(dst_base + (uint64_t)ctl[i * 3] * stride, ((uint64_t)ctl[i * 3 + 2] + 1) * stride, g_seq + 1, true);
		const int rc = bcps_native_cp_copy_rows(dst_base, src_base, ctl_base, dim_x, stride, err, errlen);
		if (g_tl_on) bcps_tl_add("i.rows", dst_base, t0);
		InlineDone();
		return rc;
	}
	RowDiag(dst_base, src_base, ctl, dim_x, stride, busy);
	if (busy && g_gpurows && RowsQueue(dst_base, src_base, ctl, dim_x, stride, false, queued, nqueued)) return 0;
	if (g_tl_on && busy) fprintf(stderr, "TL-ROWS n=%u stride=%u dst=%#" PRIx64 " behind=%" PRIu64 "\n", dim_x, stride, dst_base, g_seq - LOAD(g_gpu_done));
	if (busy) {
		Op* op = Reserve(OP_FLUSH, sizeof(Op));
		Publish(op);
		g_s.flushes++;
		WaitFor(g_seq, &g_s.drain_us);
		OwnerSnapshot();
	}
	uint64_t lo = 0, hi = 0;
	for (uint32_t i = 0; nchanged && i < dim_x; i++) {
		const uint64_t dst = dst_base + (uint64_t)ctl[i * 3] * stride, src = src_base + (uint64_t)ctl[i * 3 + 1] * stride;
		const uint64_t size = ((uint64_t)ctl[i * 3 + 2] + 1) * stride;
		// Most rows rewrite the bytes that are there already: nothing to copy, wait for or invalidate.
		if (!memcmp((const void*)(uintptr_t)dst, (const void*)(uintptr_t)src, size)) {
			g_s.same_rows++;
			continue;
		}
		if (bcps_native_host_copy(dst, src, size)) {
			snprintf(err, errlen, "copy-shader guest write %#" PRIx64 " (%" PRIu64 ") failed", dst, size);
			return -1;
		}
		if (dst == hi) {
			hi = dst + size;
			continue;
		}
		if (hi) AfterWrite(lo, hi - lo);
		lo = dst, hi = dst + size;
	}
	if (hi) AfterWrite(lo, hi - lo);
	return 0;
}

// Labels were written early at first. The game then refilled its constant memory while the second thread was still
// behind: run 20261222-004954 dispatched 1f2b3c9e with a garbage loop count and hit the 2 s limit. Now the back writes
// them when the GPU is done. About half of them only order the command stream itself (EVENT_WRITE_EOP, then
// WAIT_REG_MEM on it); the queue keeps that order anyway, so such a wait passes on the value the label will have.
#define LP_MAX 4096
static struct { uint64_t addr, data, seq; uint32_t bytes; } g_lp[LP_MAX];
static uint64_t g_lp_last;
static uint32_t LpIndex(uint64_t a) { return (uint32_t)((a >> 2) * 0x9E3779B97F4A7C15ull >> 52); }
// The entry of a label still to be written. Entries in the probe window that are written count as free.
#define LP_PROBE 32
static bool LpPending(uint64_t a, uint32_t* i) {
	const uint64_t done = LOAD(g_lab_done);
	for (uint32_t k = 0, h = LpIndex(a); k < LP_PROBE; k++) {
		*i = (h + k) % LP_MAX;
		if (g_lp[*i].addr == a && g_lp[*i].seq > done) return true;
	}
	return false;
}
static uint32_t LpSlot(uint64_t a) { // LP_MAX: all taken
	uint32_t i;
	if (LpPending(a, &i)) return i;
	const uint64_t done = LOAD(g_lab_done);
	for (uint32_t k = 0, h = LpIndex(a); k < LP_PROBE; k++)
		if (g_lp[(h + k) % LP_MAX].seq <= done) return (h + k) % LP_MAX;
	return LP_MAX;
}
// Who made the front wait until the GPU had done everything: printed with BCPS_NATIVE_DRAW_TIMING.
static struct { int line; uint32_t n; double us; uint64_t what; } g_fin[16];
static void FinishAt(int line, uint64_t what);
#define FinishFor(a) FinishAt(__LINE__, (a))
static void FinishNote(int line, uint64_t what, double us) {
	for (int i = 0; i < 16; i++)
		if (g_fin[i].line == line || !g_fin[i].line) {
			g_fin[i].line = line, g_fin[i].n++, g_fin[i].us += us, g_fin[i].what = what;
			return;
		}
}
static void FinishAt(int line, uint64_t what) {
	const double t0 = bcps_native_now_us();
	Op* op = Reserve(OP_FLUSH, sizeof(Op));
	Publish(op);
	WaitFor(g_seq, &g_s.label_us);
	OwnerSnapshot();
	FinishNote(line, what, bcps_native_now_us() - t0);
}

// Can bcps_mt_label queue this one without waiting for anything? The caller's own operation is published and not ready yet: the native
// thread stands at it, so waiting for room in the ring or for the GPU here would never end.
bool bcps_mt_label_fits(uint64_t addr, uint32_t bytes) {
	if (!g_running || g_labels < 2 || !bcps_label_queues(addr, bytes)) return false;
	if (g_head + 4096 + 4 * sizeof(OpLabel) - LOAD(g_tail) > RING_BYTES) return false;
	return !(bytes & BCPS_LABEL_SIZE) || LpSlot(addr) != LP_MAX;
}

int bcps_mt_label(int kind, uint64_t addr, uint64_t data, uint32_t bytes, BcpsMtLabelFn write) {
	if (!g_running) return 0;
	g_s.labels[kind & 3]++;
	if (!g_labels || (LOAD(g_gpu_done) >= g_seq && LOAD(g_lab_done) >= g_lp_last)) return 0;
	if (g_labels == 1 || !write || !bcps_label_queues(addr, bytes)) {
		FinishFor(addr ^ (uint64_t)bytes << 48);
		return 0;
	}
	if (!(bytes & BCPS_LABEL_SIZE)) { // an interrupt alone
		OpLabel* o = Reserve(OP_LABEL, sizeof(OpLabel));
		o->addr = 0, o->data = data, o->bytes = bytes, o->write = write, o->no = bcps_mt_label_no;
		g_lp_last = o->op.seq;
		Publish(&o->op);
		g_s.lab_queued++;
		return 1;
	}
	uint32_t i = LpSlot(addr);
	if (i == LP_MAX) Finish(), i = LpIndex(addr);
	OpLabel* o = Reserve(OP_LABEL, sizeof(OpLabel));
	o->addr = addr, o->data = data, o->bytes = bytes, o->write = write, o->no = bcps_mt_label_no;
	g_lp_last = o->op.seq;
	SnapMarkLabel(addr, bytes & BCPS_LABEL_SIZE, o->op.seq);
	g_lp[i].addr = addr, g_lp[i].data = data, g_lp[i].bytes = bytes, g_lp[i].seq = o->op.seq;
	Publish(&o->op);
	g_s.lab_queued++;
	return 1;
}

int bcps_mt_label_wait(uint64_t addr, uint32_t ref, uint32_t mask, uint32_t func) {
	uint32_t i;
	g_lwa_ask = addr;
	if (!g_running || !LpPending(addr, &i)) return 0;
	const uint32_t v = (uint32_t)g_lp[i].data & mask;
	const bool ok = !(g_lp[i].bytes & BCPS_LABEL_CLOCK) && (func == 0 || (func == 1 && v < ref) || (func == 2 && v <= ref) || (func == 3 && v == ref) ||
	                (func == 4 && v != ref) || (func == 5 && v >= ref) || (func == 6 && v > ref));
	if (ok) {
		g_s.lab_skips++;
		return 1;
	}
	g_s.lab_waits++;
	FinishFor(addr); // the ordinary test then sees the label
	return 0;
}

bool bcps_mt_read_in_place(uint64_t addr, uint32_t bytes) { return !g_running || ReaderBusy(addr, bytes); }
void bcps_mt_before_write(uint64_t addr, uint32_t bytes) {
	if (!g_running || !addr || !bytes) return;
	bcps_mt_front_write(addr, bytes);
	uint32_t i;
	bool     hit = ReaderBusy(addr, bytes);
	for (uint64_t a = (addr & ~3ull) - 4; !hit && a < addr + bytes; a += 4)
		hit = LpPending(a, &i) && a + (g_lp[i].bytes & BCPS_LABEL_SIZE) > addr;
	if (!hit) return;
	g_s.lab_waits++;
	FinishFor(addr);
}

void bcps_mt_join(void) {
	if (g_running) Publish(Reserve(OP_JOIN, sizeof(Op)));
}
void bcps_mt_display(uint64_t guest_va, uint64_t uid, uint32_t token, BcpsMtLabelFn write) {
	OpLabel* o = Reserve(OP_DISPLAY, sizeof(OpLabel));
	o->addr = guest_va, o->data = uid, o->bytes = token, o->write = write;
	Publish(&o->op);
}
static void FrameStats(void);
bool bcps_mt_frame_async(void (*after)(void)) {
	if (!g_running) return false;
	OpFrame* o = Reserve(OP_FRAME, sizeof(OpFrame));
	o->after = after;
	Publish(&o->op);
	FrameStats();
	return true;
}
void bcps_mt_frame_end(void) {
	if (!g_running) return;
	bcps_mt_drain();
	bcps_native_set_op(g_seq);
	FrameStats();
}
// How much of a frame's end reads copies (g_snapb.tail). The game waits until the GPU is past the last draw that reads its memory in
// place; with nothing but long passes behind it (blur, light) the GPU may need 5 ms from there to the end. Is that draw before the
// tail, a longer tail helps; is it within, it does not. Copying costs time as well: no longer than needed.
static void TailTune(void) {
	static int      on = -1, calm;
	static uint64_t least;
	if (g_snap_on != 1 || !g_snapb.tail) return;
	if (on < 0) on = !getenv("BCPS_NATIVE_SNAP_AUTO") || *getenv("BCPS_NATIVE_SNAP_AUTO") != '0', least = g_snapb.tail;
	const uint32_t us = LOAD(g_early_us);
	if (!on || !us) return;
	STORE(g_early_us, 0);
	const uint32_t used = atomic_load(&g_snapb.used[g_front_frame % SNAP_REGIONS]);
	if (us > 300) {
		calm = 0;
		if (LOAD(g_early_ops) + 16 >= g_snapb.tail && used < SNAP_REGION / 4 * 3 && g_snapb.tail < g_snapb.draws) g_snapb.tail += 24;
	} else if (++calm > 120 || used > SNAP_REGION / 8 * 7) {
		if (g_snapb.tail > least) g_snapb.tail -= 8;
		calm = 60;
	}
}
static void FrameStats(void) {
	static int fin = -1;
	if (fin < 0) fin = getenv("BCPS_NATIVE_DRAW_TIMING") != NULL;
	if (fin && g_fin[0].line) {
		fprintf(stderr, "NATIVE-TT-FINISH");
		for (int i = 0; i < 16 && g_fin[i].line; i++) fprintf(stderr, " L%d:%u/%.1fms/%llx", g_fin[i].line, g_fin[i].n, g_fin[i].us / 1e3, (unsigned long long)g_fin[i].what);
		fprintf(stderr, "\n");
	}
	memset(g_fin, 0, sizeof(g_fin));
	g_snapb.draws = g_s.draws;
	TailTune();
	SnapFrame(g_front_frame, g_seq);
	if (g_snap_on == 1 && g_front_frame % 60 == 0) fprintf(stderr, "NATIVE-SNAP tail %" PRIu64 " of %" PRIu64 " draws\n", g_snapb.tail, g_snapb.draws);
	SnapStats(g_front_frame);
	ElementStats(g_front_frame);
	g_front_frame++;
	static int      diag = -1;
	static uint64_t frame;
	if (diag < 0) diag = getenv("BCPS_NATIVE_GAP_DIAG") && *getenv("BCPS_NATIVE_GAP_DIAG") == '1';
	frame++;
	bcps_native_kernel_say(frame);
	if (diag)
		fprintf(stderr,
		        "NATIVE-TT frame=%" PRIu64 " draws=%" PRIu64 " computes=%" PRIu64 " inline_cs=%" PRIu64 " inline=%" PRIu64
		        " notes=%" PRIu64 " drains=%" PRIu64 " flushes=%" PRIu64 " dirty=%" PRIu64 " sleeps=%" PRIu64
		        " wait=%.2f full=%.2f back=%.2f ms same=%" PRIu64 " near=%" PRIu64 " newtgt=%" PRIu64 " late=%" PRIu64 " errors=%" PRIu64
		        " labels=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 " labelwait=%.2f queued=%" PRIu64 " skips=%" PRIu64
		        " waits=%" PRIu64 " lflush=%" PRIu64 "\n",
		        frame, g_s.draws, g_s.computes, g_s.cinline, g_s.inline_ops, g_s.notes, g_s.drains, g_s.flushes,
		        g_s.dirty_slow, g_s.sleeps, g_s.drain_us / 1000, g_s.full_us / 1000, g_s.back_us / 1000, g_s.same_rows, g_s.near, g_s.new_targets,
		        g_s.late_seeds, g_s.errors, g_s.labels[0], g_s.labels[1], g_s.labels[2], g_s.labels[3], g_s.label_us / 1000,
		        g_s.lab_queued, g_s.lab_skips, g_s.lab_waits, g_s.lab_flush);
	const uint64_t e = g_s.errors;
	memset(&g_s, 0, sizeof(g_s));
	g_s.errors = e;
}

void bcps_mt_stop(void) {
	if (!g_running) return;
	Op* op = Reserve(OP_STOP, sizeof(Op));
	Publish(op);
	pthread_join(g_thread, NULL);
	g_running = false;
}
