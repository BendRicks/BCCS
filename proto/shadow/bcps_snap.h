#pragma once
// BCPS_NATIVE_SNAP=1: the small buffers a frame's draws read (vertices of cloth and interface, matrices, constants; up to
// BCPS_NATIVE_SNAP_KB, 256; textures the GPU reads in place up to SNAP_IMAGE) are copied into memory of ours when the draw is queued. The game writes a few hundred KB of them
// over as soon as it is told that the frame before is finished (BCPS_NATIVE_HAZ shows which), so without copies it has to
// wait for the GPU. With them BCPS_NATIVE_FRAME_GATE=6 is enough: wait until our CPU side has read the frame.
//
// A builder copies after its turn, when everything before its draw is queued. Every queued write to guest memory (copied
// rows, fills, dispatch outputs) marks its pages with its operation number, so a copy serves a draw only if nothing was
// written between the two; otherwise the draw reads guest memory in place, as before. What the command thread writes past
// the queue counts in OVER, by page. Results of dispatches that the runtime keeps in buffers of its own are not copied: those of
// this frame go by the marks, older ones by the list the runtime had when the frame began.
// Each frame has a third of the buffer, taken again only when the GPU has finished the frame that used it.
#include <stdatomic.h>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#define _mm_sfence() __sync_synchronize()
#endif
#define SNAP_REGIONS 3
#define SNAP_IMAGE (4u << 20)
#define SNAP_REGION (16u << 20)
#define SNAP_ENTRIES 16384 // per region
#define SNAP_MARKS (1u << 22) // 16 GB: every page of the game its own
#define SNAP_BLOCK 64 // pages: a dispatch that writes 50 MB of volumes, some 400 times a frame, marked 12,000 pages each time
#define SNAP_DIRTY 256
#ifndef SNAP_BIG
#define SNAP_BIG (4u << 20)
#endif
#define SNAP_BIGS 8
typedef struct {
	_Atomic uint64_t key; // hash of base, size and the newest write there; the low 12 bits: frame
	_Atomic uint32_t at;  // offset + 1, SNAP_NONE: no copy; 0: being made
	uint32_t         pad_;
	_Atomic uint64_t seq;
} SnapEntry;
#define SNAP_NONE 0xffffffffu
static struct {
	uint32_t         max;
	uint64_t         tail, draws; // only the last TAIL draws of a frame (0: all), going by the DRAWS of the one before
	uint8_t*         cpu;
	SnapEntry*       e;
	_Atomic uint32_t used[SNAP_REGIONS];
	_Atomic uint64_t open[SNAP_REGIONS]; // the frame that may use the region
	uint64_t         dirty[SNAP_REGIONS][SNAP_DIRTY][2];
	int              ndirty[SNAP_REGIONS]; // -1: too many
	uint64_t         begin[SNAP_REGIONS]; // operations before the frame
	uint64_t         end[SNAP_REGIONS];  // last operation of the frame that used it
	_Atomic uint64_t mark[SNAP_MARKS];   // by page: the newest queued write
	_Atomic uint64_t late[SNAP_MARKS];   // the same, only what the GPU (or the native thread) has yet to write
	_Atomic uint64_t kept[SNAP_MARKS];   // the newest dispatch whose results the runtime keeps in a buffer of its own: guest memory may never get them
	_Atomic uint64_t bmark[SNAP_MARKS / SNAP_BLOCK], blate[SNAP_MARKS / SNAP_BLOCK], bkept[SNAP_MARKS / SNAP_BLOCK]; // the same for whole blocks of pages
	_Atomic uint32_t over[SNAP_MARKS];   // by page: writes past the queue
	// Labels: 4 or 8 bytes each, and games keep them between the constants of the frame. Not the whole page counts as written but the 64
	// bytes around each (a bit), with the newest label's number for all of them. Forgotten when a frame begins and the GPU is past them.
	_Atomic uint64_t lab[SNAP_MARKS], labbits[SNAP_MARKS]; // and the ends of other writes that begin or end within a page
	uint64_t         frame0; // under the turn: the last operation of the frame before
	// Volumes of many MB that hundreds of dispatches write one after the other: as ranges, with the marks they would give every
	// page. MARK goes to 0 before an entry changes its range, after the old range has gone to the pages.
	struct { _Atomic uint64_t base, end, mark, late, kept; } big[SNAP_BIGS];
	_Atomic uint32_t nbig;
	uint32_t         bigat;
	uint64_t         last[2];            // the command thread's last such write
	_Atomic uint64_t n_copy, n_hit, n_direct, n_bytes, n_refused, n_late; // N_LATE: copies of what the GPU wrote in the same frame
} g_snapb; // all zeros: with one value set here the whole table (186 MB) lies in the library's file, and each page's first use reads the disk
static int g_snap_on = -1; // -1: not asked yet
static inline uint32_t SnapPage(uint64_t a) { return (uint32_t)(a >> 12) & (SNAP_MARKS - 1); }
static bool SnapOn(void) {
	if (g_snap_on < 0) {
		const char *e = getenv("BCPS_NATIVE_SNAP"), *k = getenv("BCPS_NATIVE_SNAP_KB");
		int on = e && *e == '1' && g_keys && g_short_turn;
		if (on && !bcps_native_snap_buffer(0)) return false; // not open yet
		g_snapb.max = (k && *k ? (uint32_t)atoi(k) : 256u) << 10;
		const char* t = getenv("BCPS_NATIVE_SNAP_TAIL");
		g_snapb.tail = t && *t ? (uint64_t)atoi(t) : 300;
		if (on && !(g_snapb.cpu = bcps_native_snap_buffer(SNAP_REGIONS * SNAP_REGION))) on = 0;
		if (on && !(g_snapb.e = calloc(SNAP_REGIONS * SNAP_ENTRIES, sizeof(SnapEntry)))) on = 0;
		g_snap_on = on;
	}
	return g_snap_on == 1;
}
// Under the turn: operation SEQ writes [base, base + size) in guest memory, now or (LATE 1) when the GPU gets there. LATE 2: guest memory
// does not get it.
static void SnapMarkPages(uint64_t base, uint64_t size, uint64_t seq, uint64_t seql, uint64_t seqk);
static void SnapMarkLines(uint64_t at, uint64_t bytes, uint64_t seq);
static void SnapMark(uint64_t base, uint64_t size, uint64_t seq, int late) {
	if (!g_snap_on || !base || !size) return;
	const uint64_t l = late ? seq : 0, kp = late == 2 ? seq : 0;
	if (late == 1 && size < SNAP_BIG && base + size > base) {
		// Its first and last page may hold other things as well, constants of the frame behind the results of a dispatch (Until Dawn's
		// interface: three buffers of 100 bytes were read in place for it, and the next frame waited for the end of this one).
		const uint64_t end = base + size, in = (base + 4095) & ~4095ull, out = end & ~4095ull;
		if (in > out) return SnapMarkLines(base, size, seq); // within one page
		if (base < in) SnapMarkLines(base, in - base, seq);
		if (out < end) SnapMarkLines(out, end - out, seq);
		if (in < out) SnapMarkPages(in, out - in, seq, l, kp);
		return;
	}
	if (size < SNAP_BIG || base + size < base) return SnapMarkPages(base, size, seq, l, kp);
	const uint32_t n = atomic_load_explicit(&g_snapb.nbig, memory_order_relaxed);
	for (uint32_t i = 0; i < n; i++)
		if (g_snapb.big[i].base == base && g_snapb.big[i].end == base + size) {
			if (kp) atomic_store_explicit(&g_snapb.big[i].kept, kp, memory_order_release);
			if (l) atomic_store_explicit(&g_snapb.big[i].late, l, memory_order_release);
			atomic_store_explicit(&g_snapb.big[i].mark, seq, memory_order_release);
			return;
		}
	const uint32_t i = n < SNAP_BIGS ? n : g_snapb.bigat++ % SNAP_BIGS;
	if (i < n) SnapMarkPages(g_snapb.big[i].base, g_snapb.big[i].end - g_snapb.big[i].base, g_snapb.big[i].mark, g_snapb.big[i].late, g_snapb.big[i].kept);
	atomic_store(&g_snapb.big[i].mark, 0);
	atomic_store_explicit(&g_snapb.big[i].base, base, memory_order_release), atomic_store_explicit(&g_snapb.big[i].end, base + size, memory_order_release);
	atomic_store_explicit(&g_snapb.big[i].kept, kp, memory_order_release);
	atomic_store_explicit(&g_snapb.big[i].late, l, memory_order_release);
	atomic_store_explicit(&g_snapb.big[i].mark, seq, memory_order_release);
	if (i == n) atomic_store_explicit(&g_snapb.nbig, n + 1, memory_order_release);
}
static uint64_t SnapBits(uint64_t a, uint64_t b) { // of a page, the bytes [A, B) in it
	const uint32_t lo = (uint32_t)(a >> 6), hi = (uint32_t)((b - 1) >> 6);
	return (~0ull << lo) & (~0ull >> (63 - hi));
}
static void SnapMarkLabel(uint64_t at, uint32_t bytes, uint64_t seq) {
	if (g_snap_on && at && bytes) SnapMark(at, bytes, seq, 1);
}
static void SnapMarkLines(uint64_t at, uint64_t bytes, uint64_t seq) { // within a page
	const uint64_t o = at & 4095;
	const uint32_t p = SnapPage(at);
	const uint64_t was = atomic_load_explicit(&g_snapb.lab[p], memory_order_relaxed);
	const bool     old = was <= g_snapb.frame0 && was <= LOAD(g_gpu_done);
	atomic_store_explicit(&g_snapb.labbits[p], (old ? 0 : atomic_load_explicit(&g_snapb.labbits[p], memory_order_relaxed)) | SnapBits(o, o + bytes), memory_order_release);
	atomic_store_explicit(&g_snapb.lab[p], seq, memory_order_release);
}
static void SnapRaise(_Atomic uint64_t* at, uint64_t seq) {
	if (atomic_load_explicit(at, memory_order_relaxed) < seq) atomic_store_explicit(at, seq, memory_order_release);
}
// SEQL, SEQK: what LATE and KEPT get, 0: nothing.
static void SnapMarkPages(uint64_t base, uint64_t size, uint64_t seq, uint64_t seql, uint64_t seqk) {
	uint64_t n = ((base + size - 1) >> 12) - (base >> 12) + 1;
	if (n > SNAP_MARKS) n = SNAP_MARKS;
	for (uint64_t i = 0; i < n;) {
		const uint32_t p = SnapPage(base + i * 4096);
		const bool     block = !(p % SNAP_BLOCK) && n - i >= SNAP_BLOCK;
		if (seqk) SnapRaise(block ? &g_snapb.bkept[p / SNAP_BLOCK] : &g_snapb.kept[p], seqk);
		if (seql) SnapRaise(block ? &g_snapb.blate[p / SNAP_BLOCK] : &g_snapb.late[p], seql);
		SnapRaise(block ? &g_snapb.bmark[p / SNAP_BLOCK] : &g_snapb.mark[p], seq);
		i += block ? SNAP_BLOCK : 1;
	}
}
// Command thread: before it writes there itself, and once more (0, 0) when it queues the next operation, after the write.
void bcps_mt_front_write(uint64_t base, uint64_t size) {
	if (!g_snap_on) return;
	for (int k = 0; k < 2; k++) {
		const uint64_t a = k ? base : g_snapb.last[0], n = k ? size : g_snapb.last[1];
		for (uint64_t p = a >> 12; n && p <= (a + n - 1) >> 12; p++) atomic_fetch_add(&g_snapb.over[SnapPage(p << 12)], 1);
	}
	g_snapb.last[0] = base, g_snapb.last[1] = size;
}
static void SnapLater(uint64_t* late, const _Atomic uint64_t* l) {
	const uint64_t v = atomic_load_explicit(l, memory_order_acquire);
	if (v > *late) *late = v;
}
// [LO, HI) is what gets copied, [BASE, END) what is read of it: only that part must be clear of labels and
// of the large ranges: a list the GPU writes may begin in the last page of the vertices before it.
static uint64_t SnapNewest(uint64_t lo, uint64_t hi, uint64_t base, uint64_t end, uint32_t* over, uint64_t* late, uint64_t* kept) {
	uint64_t m = 0;
	*over = 0, *late = 0, *kept = 0;
	for (uint32_t i = 0, n = atomic_load_explicit(&g_snapb.nbig, memory_order_acquire); i < n; i++) { // before the pages: a range on its way there is in both
		const uint64_t v = atomic_load_explicit(&g_snapb.big[i].mark, memory_order_acquire);
		if (!v || atomic_load_explicit(&g_snapb.big[i].base, memory_order_acquire) >= end || base >= atomic_load_explicit(&g_snapb.big[i].end, memory_order_acquire)) continue;
		if (v > m) m = v;
		SnapLater(late, &g_snapb.big[i].late), SnapLater(kept, &g_snapb.big[i].kept);
	}
	for (uint64_t a = lo >> 12, e = (hi - 1) >> 12; a <= e; a++) {
		const uint32_t p = SnapPage(a << 12);
		const uint64_t v = atomic_load_explicit(&g_snapb.mark[p], memory_order_acquire);
		if (v > m) m = v;
		SnapLater(late, &g_snapb.late[p]), SnapLater(kept, &g_snapb.kept[p]);
		if (a == lo >> 12 || !(p % SNAP_BLOCK)) {
			const uint64_t bv = atomic_load_explicit(&g_snapb.bmark[p / SNAP_BLOCK], memory_order_acquire);
			if (bv > m) m = bv;
			SnapLater(late, &g_snapb.blate[p / SNAP_BLOCK]), SnapLater(kept, &g_snapb.bkept[p / SNAP_BLOCK]);
		}
		const uint64_t lb = atomic_load_explicit(&g_snapb.lab[p], memory_order_acquire), pg = a << 12, from = base > pg ? base - pg : 0, to = end < pg + 4096 ? end - pg : 4096;
		if (lb && end > pg && from < to && (atomic_load_explicit(&g_snapb.labbits[p], memory_order_acquire) & SnapBits(from, to))) {
			if (lb > m) m = lb;
			if (lb > *late) *late = lb;
		}
		*over += atomic_load_explicit(&g_snapb.over[p], memory_order_acquire);
	}
	return m;
}
// Under the turn, at the end of FRAME (operation SEQ): open the region of the next one.
static void SnapFrame(uint64_t frame, uint64_t seq) {
	if (!SnapOn()) return;
	g_snapb.end[frame % SNAP_REGIONS] = g_snapb.frame0 = seq;
	const uint64_t next = frame + 1;
	const int      r = (int)(next % SNAP_REGIONS);
	atomic_store(&g_snapb.used[r], 0), g_snapb.begin[r] = seq;
	SnapTake();
	g_snapb.ndirty[r] = g_dirty_all || g_ndirty > SNAP_DIRTY ? -1 : g_ndirty;
	for (int i = 0; i < g_snapb.ndirty[r]; i++) g_snapb.dirty[r][i][0] = g_dirty[i][0], g_snapb.dirty[r][i][1] = g_dirty[i][1];
	const bool free_ = LOAD(g_gpu_done) >= g_snapb.end[r];
	if (!free_) atomic_fetch_add(&g_snapb.n_refused, 1);
	atomic_store(&g_snapb.open[r], free_ ? next : 0);
}
// BCPS_NATIVE_SNAP_LOG=N: what happens to the buffers of frame N; 100 in DIR/off: of every 64th frame, while the game runs.
static void SnapSay(const char* what, uint64_t base, uint64_t size, uint64_t seq, uint64_t frame, uint64_t m, uint64_t late, uint64_t by) {
	static int64_t want = -1;
	if (want < 0) want = getenv("BCPS_NATIVE_SNAP_LOG") ? atoll(getenv("BCPS_NATIVE_SNAP_LOG")) : INT64_MAX;
	if ((int64_t)frame != want && !((bcps_native_live() & 256) && frame % 64 == 0)) return;
	fprintf(stderr, "SNAP-LOG %s %#" PRIx64 "+%" PRIu64 " op %" PRIu64 " written %" PRId64 " late %" PRId64 " done %" PRId64 " copy of %" PRId64 "\n", what, base, size, seq,
	        (int64_t)(m - seq), (int64_t)(late - seq), (int64_t)(LOAD(g_gpu_done) - seq), by ? (int64_t)(by - seq) : 1000000);
}
// The front wrote over memory that operations before the write, not built at that time, are still to see as it was.
static uint64_t (*g_over)(uint64_t, uint64_t);
static void (*g_undo)(uint64_t, uint64_t, void*);
uint64_t bcps_mt_over_missed;
void bcps_mt_over_calls(uint64_t (*over)(uint64_t, uint64_t), void (*undo)(uint64_t, uint64_t, void*)) { g_over = over, g_undo = undo; }
// After the turn of operation SEQ. Offset + 1 of the copy of BASE in the buffer, 0: read guest memory. OLD: g_over's answer.
static uint32_t SnapGet(P4gReadable readable, void* user, uint64_t base, uint64_t size, uint64_t seq, uint64_t frame, uint32_t max, uint64_t old) {
	if (!size || size > max || base < 4096) return 0;
	const int r = (int)(frame % SNAP_REGIONS);
	if (atomic_load(&g_snapb.open[r]) != frame || (bcps_native_live() & 1)) return 0;
	// Descriptors of neighbouring elements overlap: with wider bounds they share one copy.
	const uint64_t al = size > 16384 ? 4095 : 255, lo = base & ~al, hi = (base + size + al) & ~al;
	uint32_t       over;
	uint64_t       by = 0, late, kept, m = SnapNewest(lo, hi, base, base + size, &over, &late, &kept);
	if (m >= seq) goto direct;
	if (kept) {
		if (kept > g_snapb.begin[r] || g_snapb.ndirty[r] < 0) goto direct;
		for (int i = 0; i < g_snapb.ndirty[r]; i++)
			if (g_snapb.dirty[r][i][0] < hi && lo < g_snapb.dirty[r][i][1]) goto direct;
	}
	if (late > LOAD(g_gpu_done)) goto direct; // not known as a copy that failed: the next one may come when the GPU is through
	uint64_t key = (lo ^ (m ^ old << 32) * 0x9E3779B97F4A7C15ull) * 0xd6e8feb86659fd93ull;
	key = (key ^ key >> 32 ^ (hi - lo) ^ (uint64_t)over << 40) * 0xbf58476d1ce4e5b9ull;
	key = (key ^ key >> 29) << 12 | ((frame / SNAP_REGIONS) & 0xfff);
	uint32_t       h = (uint32_t)((key ^ key >> 31) * 0x9E3779B97F4A7C15ull >> 50);
	for (int probe = 0; probe < 16; probe++, h = (h + 1) & (SNAP_ENTRIES - 1)) {
		SnapEntry* const e = &g_snapb.e[(size_t)r * SNAP_ENTRIES + h];
		uint64_t         k = atomic_load(&e->key);
		if (k != key) {
			if (k > 1 && (k & 0xfff) == (key & 0xfff)) continue; // another range of this frame
			// Free, or left from an older frame. AT goes first: whoever finds the key waits for it.
			// 1: another thread is taking it. Not to be taken by putting a 1 over that 1: both had the row then, and who found the key of the
			// one could get the copy of the other (The Last of Us hung on 30 December: a program went round as often as a coordinate said).
			if (k == 1 || !atomic_compare_exchange_strong(&e->key, &k, 1)) {
				if (k == 1 || k == key) { h = (h - 1) & (SNAP_ENTRIES - 1), probe--; Pause(); }
				continue;
			}
			atomic_store(&e->at, 0);
			atomic_store(&e->key, key);
			uint32_t at = SNAP_NONE;
			if ((!readable || readable(user, lo, hi - lo))) {
				// The low 8 bits of the address stay what they are.
				const uint32_t skew = (uint32_t)(lo & 255), need = (uint32_t)(hi - lo) + skew;
				const uint32_t o = atomic_fetch_add(&g_snapb.used[r], (need + 255) & ~255u);
				if ((uint64_t)o + need <= SNAP_REGION) {
					at = (uint32_t)r * SNAP_REGION + o + skew;
					memcpy(g_snapb.cpu + at, (const void*)(uintptr_t)lo, hi - lo);
					if (old) g_undo(lo, hi - lo, g_snapb.cpu + at);
					_mm_sfence();
					at++;
					if (late > g_snapb.begin[r]) {
						static _Atomic int say = 24;
						atomic_fetch_add_explicit(&g_snapb.n_late, 1, memory_order_relaxed);
						if (atomic_fetch_sub(&say, 1) > 0)
							fprintf(stderr, "NATIVE-SNAP late copy %#" PRIx64 "+%" PRIu64 " op %" PRIu64 " written by %" PRIu64 " gpu done %" PRIu64 "\n", base, size, seq, late, LOAD(g_gpu_done));
					}
					SnapSay("copy", base, size, seq, frame, m, late, 0);
					atomic_fetch_add_explicit(&g_snapb.n_copy, 1, memory_order_relaxed);
					atomic_fetch_add_explicit(&g_snapb.n_bytes, hi - lo, memory_order_relaxed);
				}
			}
			atomic_store(&e->seq, seq);
			atomic_store(&e->at, at);
			if (at == SNAP_NONE) goto direct;
			return at + (uint32_t)(base - lo);
		}
		uint32_t at;
		while (!(at = atomic_load(&e->at))) Pause();
		// The key holds the newest write, so the bytes are the ones this draw is meant to see. An entry left from a frame
		// long ago can have the same key.
		by = atomic_load(&e->seq);
		if (at == SNAP_NONE || by <= g_snapb.begin[r]) goto direct;
		atomic_fetch_add_explicit(&g_snapb.n_hit, 1, memory_order_relaxed);
		return at + (uint32_t)(base - lo);
	}
direct:
	SnapSay("direct", base, size, seq, frame, m, late, by);
	atomic_fetch_add_explicit(&g_snapb.n_direct, 1, memory_order_relaxed);
	return 0;
}
// WAY: 1 the end of a frame reads copies, 2 operations before a write of the front may have to.
static uint32_t SnapFor(int way, P4gReadable readable, void* user, uint64_t base, uint64_t size, uint64_t seq, uint64_t frame, uint32_t max) {
	const uint64_t old = way & 2 && size ? g_over(base, size) : 0;
	if (!(way & 1) && !old) return 0;
	const uint32_t at = SnapGet(readable, user, base, size, seq, frame, max, old);
	if (old && !at && __atomic_add_fetch(&bcps_mt_over_missed, 1, __ATOMIC_RELAXED) <= 20)
		fprintf(stderr, "NATIVE-OVER %#" PRIx64 "+%" PRIu64 " op %" PRIu64 " is read in place and has been written over\n", base, size, seq);
	return at;
}
static int SnapWay(bool tail) { return g_snap_on != 1 ? 0 : (tail ? 1 : 0) | (g_over && g_over(0, 0) ? 2 : 0); }
static void SnapStats(uint64_t frame) {
	if (g_snap_on != 1 || frame % 60) return;
	fprintf(stderr, "NATIVE-SNAP frame=%" PRIu64 " copies=%" PRIu64 " hits=%" PRIu64 " direct=%" PRIu64 " KB=%" PRIu64 " refused=%" PRIu64 " late=%" PRIu64 " (60 frames)\n",
	        frame, atomic_exchange(&g_snapb.n_copy, 0), atomic_exchange(&g_snapb.n_hit, 0), atomic_exchange(&g_snapb.n_direct, 0),
	        atomic_exchange(&g_snapb.n_bytes, 0) >> 10, atomic_exchange(&g_snapb.n_refused, 0), atomic_exchange(&g_snapb.n_late, 0));
}
