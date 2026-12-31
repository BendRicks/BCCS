#pragma once
// Memory only the GPU uses. The game may go on with its next frame when nothing of this one uses its memory in place any more (g_early in
// bcps_mt.c). Lists that a dispatch of the frame builds and later ones read, 250 MB for hair in Until Dawn, kept it waiting for
// that although the game itself never looks at them. A range counts as the GPU's own when, in OWN_FRAMES frames,
//   a shader wrote it and something of the same frame read it afterwards (what a game reads back itself has no such reader),
//   the CPU changed nothing in it between the GPU's last write of one frame and its first of the next: a sample of its lines, other ones
//   each time, taken when the GPU is done and the game does not know it yet, and compared before the next frame's first write goes out,
// A change found later ends it; one frame in OWN_AGAIN waits as before, for that look. Of a range under OWN_LEAST bytes only the
// reads are let go: the game may look at such a one itself (a histogram, a counter), and then it has to be written.
// A look costs the native thread 10 us, so only ranges that could hold a frame are in the table at all: those used after the
// last operation that has to be waited for anyway (g_own_hard), in the last OWN_MATTER frames.
// BCPS_NATIVE_OWN=0 or 8000 in DIR/off: off. Only the native thread works here.
#include <sys/uio.h>
#define OWN_MAX 32
#define OWN_LINES 64
#define OWN_LEAST (1u << 20)
#define OWN_FRAMES 240
#define OWN_AGAIN 256
#define OWN_SMALL 4096u
#define OWN_MATTER 600
#define OWN_TAIL 1024 // operations at the end of a frame that are looked at
typedef struct {
	uint64_t base, end, wseq, seed, sig, last; // last: the newest operation that could be let go
	uint32_t matter;
	uint32_t wframe, uframe; // last written, last read after that
	int32_t  good, used;     // frames in a row nobody else wrote; that something read it
	uint32_t bad;            // times the CPU wrote it
	bool     sigon;
} OwnRange;
static OwnRange g_own[OWN_MAX];
static uint32_t g_own_frame = 2;
static int      g_nown, g_own_on = -1;
static uint64_t g_own_hard, g_own_start, g_own_len; // the last operation to wait for; the frame's first; the length of the one before
static struct { uint64_t base, end; } g_own_w[512]; // what shaders wrote in this frame
static uint32_t g_own_nw;
static struct { uint64_t base, end, seq; } g_own_cand[8];
static int      g_own_ncand;
static bool OwnOn(void) {
	if (g_own_on < 0) {
		const char* e = getenv("BCPS_NATIVE_OWN");
		g_own_on = !e || *e != '0';
	}
	return g_own_on && !(bcps_native_live() & 0x8000);
}
static bool OwnKnown(const OwnRange* r) { return r->good >= OWN_FRAMES && r->used >= OWN_FRAMES && g_own_frame % OWN_AGAIN; }
static uint64_t g_own_was[OWN_MAX][OWN_LINES * 8]; // what the sample was, for the word about a change
static uint64_t OwnSig(const OwnRange* r, uint64_t seed, bool rest) {
	uint64_t       buf[OWN_LINES * 8], h = seed, x = seed;
	struct iovec   at[OWN_LINES], to = {buf, sizeof(buf)};
	const uint64_t b = (r->base + 63) & ~63ull, n = (r->end - b) >> 6;
	for (int i = 0; i < OWN_LINES; i++) {
		x = x * 6364136223846793005ull + 1442695040888963407ull;
		const uint64_t k = i < 8 ? (uint64_t)i : i >= OWN_LINES - 4 ? n - 1 - (uint64_t)(OWN_LINES - 1 - i) : (x >> 29) % n;
		at[i] = (struct iovec){(void*)(uintptr_t)(b + (k << 6)), 64};
	}
#ifdef __linux__
	const ssize_t got = process_vm_readv(getpid(), &to, 1, at, OWN_LINES, 0); // a size may reach past what is mapped: it stops there
#else
	ssize_t got = 0;
	for (int i = 0; i < OWN_LINES; i++, got += 64) memcpy((uint8_t*)to.iov_base + got, at[i].iov_base, 64);
#endif
	for (ssize_t i = 0; i < got / 8; i++) h = (h ^ buf[i]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
	uint64_t* const was = g_own_was[r - g_own];
	if (rest) memcpy(was, buf, (size_t)got);
	else if ((h ^ (uint64_t)got) != r->sig && r->good >= 0) {
		int k = 0, n = 0;
		for (int i = 0; i < got / 8; i++)
			if (buf[i] != was[i] && !n++) k = i;
		fprintf(stderr, "NATIVE-OWN %#" PRIx64 "+%" PRIu64 ": %d words of %zd changed by somebody else after %d frames, first at +%#" PRIx64 " %016" PRIx64 " -> %016" PRIx64 "\n", r->base,
		        r->end - r->base, n, got / 8, r->good, (uint64_t)(uintptr_t)at[k / 8].iov_base + (uint64_t)(k % 8) * 8 - r->base, was[k], buf[k]);
	}
	return h ^ (uint64_t)got;
}
// Before an operation that writes [BASE, BASE + SIZE) gets to the GPU.
static void OwnBefore(uint64_t base, uint64_t size, uint64_t seq) {
	for (int i = 0; i < g_nown; i++) {
		OwnRange* const r = &g_own[i];
		if (r->base >= base + size || base >= r->end) continue;
		if (r->sigon) {
			r->sigon = false;
			if (OwnSig(r, r->seed, false) == r->sig) r->good += r->good < OWN_FRAMES;
			else if (r->good >= 0) r->good = -(600 << (r->bad < 6 ? r->bad : 6)), r->bad++;
		} else if (r->wframe + 1 < g_own_frame) r->good = r->good > 0 ? 0 : r->good, r->used = 0; // a pause: anything may have happened
		r->wframe = g_own_frame, r->wseq = seq;
	}
}
// The megabytes the ranges lie in, by the low 12 bits of their number: asked for every buffer of every draw (0.8 ms a frame in Until Dawn
// when it was the list each time).
static uint64_t g_own_mb[64];
static void OwnMap(void) {
	memset(g_own_mb, 0, sizeof(g_own_mb));
	for (int i = 0; i < g_nown; i++)
		for (uint64_t b = g_own[i].base >> 20, n = 0; b <= (g_own[i].end - 1) >> 20 && n < 4096; b++, n++) g_own_mb[b >> 6 & 63] |= 1ull << (b & 63);
}
static OwnRange* OwnFind(uint64_t base, uint64_t end) {
	if (!(g_own_mb[base >> 26 & 63] >> (base >> 20 & 63) & 1)) return NULL;
	for (int i = 0; i < g_nown; i++)
		if (g_own[i].base <= base && end <= g_own[i].end) return &g_own[i];
	return NULL;
}
static bool OwnTouches(uint64_t base, uint64_t size) {
	for (int i = 0; i < g_nown; i++)
		if (g_own[i].base < base + size && base < g_own[i].end) return true;
	return false;
}
static bool OwnSmall(const OwnRange* r) { return r->end - r->base < OWN_LEAST; }
// Operation SEQ: is all it uses in place the GPU's own? 2 yes, 1 it may turn out to be, 0 no. INFO: what bcps_native.c noted, W: the
// buffers it writes.
static int OwnOnly(const uint64_t (*info)[3], int n, const BcpsNativeBuffer* w, int nw, uint64_t seq) {
	if (!OwnOn()) return 0;
	int        all = n < BCPS_DIRECT_MAX ? 2 : 0; // there may have been more
	const bool tail = seq - g_own_start + OWN_TAIL > g_own_len;
	for (int i = 0; i < n; i++) {
		const uint64_t  base = info[i][1], end = base + info[i][2];
		OwnRange* const r = OwnFind(base, end);
		if (r && r->wframe == g_own_frame) {
			if (r->wseq < seq && r->uframe != g_own_frame) r->uframe = g_own_frame, r->used += r->used < OWN_FRAMES;
			r->last = seq;
			if (r->good < 0) all = 0;
			else if (!OwnKnown(r) && all) all = 1;
			continue;
		}
		uint32_t k = r || !tail || !all ? 0 : g_own_nw < 512 ? g_own_nw : 512;
		for (; k; k--)
			if (g_own_w[k - 1].base <= base && end <= g_own_w[k - 1].end) break;
		if (!k) { all = 0; continue; }
		all = 1;
		if (g_own_ncand == 8) memmove(g_own_cand, g_own_cand + 1, 7 * sizeof(g_own_cand[0])), g_own_ncand--;
		g_own_cand[g_own_ncand].base = g_own_w[k - 1].base, g_own_cand[g_own_ncand].end = g_own_w[k - 1].end, g_own_cand[g_own_ncand++].seq = seq;
	}
	for (int k = 0; k < nw; k++) {
		const uint64_t base = w[k].base, end = base + w[k].size;
		if (end >= base + OWN_SMALL) g_own_w[g_own_nw % 512].base = base, g_own_w[g_own_nw++ % 512].end = end;
		OwnRange* const r = OwnFind(base, end);
		if (!r || OwnSmall(r) || r->good < 0) { all = 0; continue; }
		r->last = seq;
		if (!OwnKnown(r) && all) all = 1;
	}
	return all;
}
// The frame's end, operation SEQ, is queued.
static void OwnFrame(uint64_t seq) {
	for (int i = 0; i < g_nown; i++)
		if (g_own[i].last > g_own_hard) g_own[i].matter = g_own_frame;
	for (int c = 0; c < g_own_ncand; c++) {
		if (g_own_cand[c].seq <= g_own_hard || OwnFind(g_own_cand[c].base, g_own_cand[c].end)) continue;
		OwnRange* r = &g_own[0];
		if (g_nown < OWN_MAX) r = &g_own[g_nown++];
		else {
			for (int i = 1; i < OWN_MAX; i++)
				if (g_own[i].matter < r->matter) r = &g_own[i];
			if (r->matter + OWN_MATTER > g_own_frame) break; // all in use
		}
		*r = (OwnRange){.base = g_own_cand[c].base, .end = g_own_cand[c].end, .wframe = g_own_frame, .matter = g_own_frame};
		OwnMap();
	}
	g_own_ncand = 0, g_own_nw = 0;
	g_own_len = seq - g_own_start, g_own_start = seq;
	g_own_frame++;
}
// The GPU has done everything up to DONE and the game is about to hear that the last frame is finished.
static void OwnRest(uint64_t done) {
	if (!OwnOn()) return;
	for (int i = 0; i < g_nown; i++) {
		OwnRange* const r = &g_own[i];
		if (r->wframe + 1 != g_own_frame) continue;
		r->sigon = false;
		if (r->good < 0) r->good++;
		else if (r->matter + OWN_MATTER < g_own_frame) r->good = r->used = 0;
		else if (done >= r->wseq) r->sigon = true, r->seed = r->seed * 6364136223846793005ull + r->wseq, r->sig = OwnSig(r, r->seed, true);
	}
}
static int OwnCount(int* bad) {
	int k = 0;
	*bad = 0;
	for (int i = 0; i < g_nown; i++) k += g_own[i].good >= OWN_FRAMES && g_own[i].used >= OWN_FRAMES, *bad += g_own[i].good < 0;
	return k;
}
