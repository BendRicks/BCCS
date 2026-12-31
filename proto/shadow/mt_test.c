// SPDX-License-Identifier: GPL-2.0-or-later
//
// Test of the two-thread queue (bcps_mt.c) without a GPU, for any machine:
//   cc -g -O1 -fsanitize=thread -I../native -I../run mt_test.c bcps_mt.c bcps_delta.c -o /tmp/mt_test && /tmp/mt_test
// The native runtime is replaced by a model: draws "read" their guest ranges when the batch is flushed, like the
// GPU does, and must see the bytes that were there when the front queued them. The model has no locks, so the
// thread sanitizer also proves that the runtime never has two users. It checks correctness, not speed.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bcps_mt.h"
int      g_np; // the native thread's profile: none here
uint64_t g_npt, g_npv[32], g_npn[32];

#ifndef MEM
#define MEM (1u << 24)
#endif
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); abort(); } } while (0)
static uint8_t* mem;

// ---- the model runtime ----
typedef struct { uint64_t base, size, sum, id; } Read;
static Read     pend[4096];
static int      npend, ndraws;
static uint64_t batch = 1, next_id = 1, tgt_gen = 1;
static uint64_t tgt[64];
static int      ntgt;
static uint64_t dirty_lo, dirty_hi;
static uint32_t dirty_val;
static uint64_t nd, nc, nn, nflush, nseed, nshort;
// Short draws: the table lies in the arena until the GPU has read it.
typedef struct { const uint32_t* t; uint64_t id; int n; } Table;
static Table ptab[4096];
static int   nptab;
static void TableIs(const uint32_t* t, uint64_t id, int n) {
	for (int i = 0; i < n; i++) CHECK(t[i * 8 + 3] == (uint32_t)id && t[i * 8 + 6] == (uint32_t)id * 5 && t[i * 8 + 7] == (uint32_t)i);
}

static uint64_t Sum(uint64_t base, uint64_t size) {
	uint64_t h = 1469598103934665603ull;
	for (uint64_t i = 0; i < size; i += 4) h = (h ^ *(uint32_t*)(uintptr_t)(base + i)) * 1099511628211ull;
	return h;
}
double bcps_native_now_us(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
uint64_t bcps_native_batch_state(int* n) { *n = ndraws; return batch; }
int bcps_native_flush(char* e, size_t l) {
	(void)e, (void)l;
	for (int i = 0; i < npend; i++) CHECK(Sum(pend[i].base, pend[i].size) == pend[i].sum);
	if (ndraws) batch++, nflush++;
	for (int i = 0; i < nptab; i++) TableIs(ptab[i].t, ptab[i].id, ptab[i].n);
	npend = ndraws = nptab = 0;
	return 0;
}
static uint64_t op_now, op_first;
void bcps_native_set_op(uint64_t seq) { op_now = seq; }
int bcps_native_slow_say(char* out, size_t n) { return (void)n, out[0] = 0; }
int bcps_native_kick(char* e, size_t l) { return bcps_native_flush(e, l); }
void bcps_native_label_sync(void) {}
void bcps_native_op_quiet(void) {}
uint32_t bcps_native_lane_kick(void) { return 0; }
uint32_t bcps_native_lane_due(void) { return 0; }
uint32_t bcps_native_lane_done(void) { return 0; }
bool bcps_native_lane_took(void) { return false; }
bool bcps_native_lane_likes(uint32_t h) { (void)h; return false; }
void bcps_native_over(int s) { (void)s; }
void bcps_native_write_note(uint64_t b, uint64_t s, int l) { (void)b, (void)s, (void)l; }
bool bcps_native_lane_on(void) { return false; }
uint64_t bcps_native_ops(void) { return 0; }
void bcps_native_lane_join(void) {}
int bcps_native_direct_info(const uint64_t (**i)[3]) { static uint64_t none[BCPS_DIRECT_MAX][3]; *i = none; return 0; }
bool bcps_native_image_in_place(const BcpsNativeImage* i) { (void)i; return false; }
bool bcps_native_direct_take(void) { return true; }
bool bcps_native_is_target(uint64_t base, uint64_t size) { return !base || !size; }
bool bcps_tables_busy(uint64_t base, uint64_t size, uint32_t done) { return (void)base, (void)size, (void)done, false; }
int bcps_native_gpu_dma(uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, bool lane, char* err, size_t errlen) { return (void)dst, (void)src, (void)bytes, (void)value, (void)err, (void)errlen, 0; }
bool bcps_native_kick_due(void) { return false; }
void bcps_native_stuck(char* out, size_t n) { if (n) *out = 0; }
uint32_t bcps_native_live(void) { return 0; }
double bcps_native_slow_us(uint64_t* from) { if (from) *from = 0; return 1e9; }
void* bcps_native_snap_buffer(uint32_t bytes) { static uint8_t b[BCPS_NATIVE_SNAP_BYTES]; (void)bytes; return b; }
uint64_t bcps_native_gpu_progress(void) { return ndraws ? (op_first ? op_first - 1 : 0) : op_now; }
uint64_t p4g_slot_stride = 0x80000;
uint64_t p4g_border_va;
bool bcps_native_gpu_busy(void) { static int n; return ndraws && (++n & 3); }
int bcps_native_gpu_rows(uint64_t dst, uint64_t span, const uint32_t* runs, uint32_t n, const void* data, uint32_t bytes, char* e, size_t l) {
	(void)dst, (void)span, (void)runs, (void)n, (void)data, (void)bytes, (void)e, (void)l;
	return 0;
}
bool bcps_native_haz_snap(void) { return false; }
void bcps_native_haz_check(void) {}
uint64_t bcps_native_image_sig(const BcpsNativeImage* i, uint64_t k, uint64_t f) { (void)i, (void)k, (void)f; return 0; }
void bcps_pin_start(void) {}
void bcps_native_hx_shown(uint32_t token, uint64_t guest_va, uint32_t scene) { (void)token, (void)guest_va, (void)scene; }
void bcps_native_hx_scene(uint32_t no) { (void)no; }
uint32_t bcps_hx_scene_at[64];
void bcps_native_kernel_say(uint64_t frame) { (void)frame; }
int bcps_native_display_uid(uint64_t va, uint64_t* uid) { *uid = va + 1; return 0; }
static void Undirty(void);
void bcps_native_frame_end(void) {
	char e[64];
	bcps_native_flush(e, sizeof(e)), Undirty();
}
int bcps_native_prepare_slot(uint32_t* s, char* e, size_t l) {
	if (ndraws >= 200) bcps_native_flush(e, l);
	*s = (uint32_t)ndraws;
	return 0;
}
uint64_t bcps_native_code_va(const uint32_t* code, size_t dw) { return code && dw ? 0x100 : 0; }
int p4g_rebase_list(const uint32_t* ib, size_t n, const uint8_t* t, size_t tb, uint32_t* list, int max) {
	(void)ib, (void)n, (void)t, (void)tb, (void)list, (void)max;
	return 0;
}
int p4g_rebase_slot(uint32_t* ib, size_t n, uint8_t* t, size_t tb, uint32_t slot) {
	(void)t, (void)tb;
	CHECK(n >= 8);
	ib[1] += slot;
	return 6;
}
static void Order(uint64_t id) { CHECK(id == next_id); next_id++; }
int bcps_native_draw(const BcpsNativeDraw* d, char* e, size_t l) {
	Order(d->vs_hash);
	for (size_t i = 2; i < d->nib; i++) CHECK(d->ib[i] == (uint32_t)(d->vs_hash * 31 + i));
	CHECK(d->ib[1] == d->va_slot);
	const int top = d->meta[0]->nbind;
	for (int i = 0; i < 4096; i++) CHECK(d->table[i] == (uint8_t)(i < top * 32 ? d->vs_hash + i : 0) || (i < 4096 && top < 2));
	for (uint32_t i = 0; i < d->nflat[1]; i++) CHECK(d->flat[1][i] == i + (uint32_t)d->vs_hash);
	for (int i = 0; i < d->nimages; i++) CHECK(d->images[i].slot == i);
	for (int i = 0; i < 8; i++) {
		CHECK(d->colour_ps4_tl_valid[i] == (d->vs_hash >> i & 1));
		if (d->colour_ps4_tl_valid[i])
			for (size_t k = 0; k < sizeof(d->colour_ps4_tl[i]); k++) CHECK(((const uint8_t*)&d->colour_ps4_tl[i])[k] == (uint8_t)(d->vs_hash + k));
	}
	CHECK(d->depth_ps4_tl_valid == (d->vs_hash % 3 == 0) && d->ps_hash == ~d->vs_hash && d->num_indices == (uint32_t)d->vs_hash * 7);
	if (d->depth_ps4_tl_valid)
		for (size_t k = 0; k < sizeof(d->depth_ps4_tl); k++) CHECK(((const uint8_t*)&d->depth_ps4_tl)[k] == (uint8_t)(d->vs_hash ^ k));
	bool seen = false;
	for (int i = 0; i < ntgt; i++) seen |= tgt[i] == d->targets->colour[0].va;
	if (!seen) {
		uint8_t px[4] = {0};
		CHECK(!d->target_seed(d->target_seed_user, 0, 0, 0, 0x1000, 1, 1, 4, px, e, l));
		if (ntgt == 64) ntgt = 0;
		tgt[ntgt++] = d->targets->colour[0].va, tgt_gen++;
	}
	for (int i = 0; i < top; i++) {
		const P4gMetaBind* b = &d->meta[0]->bind[i];
		CHECK(b->index == (uint32_t)i && b->type == P4G_BIND_GUEST && b->has_sharp && !b->written && b->navail == 8);
		const uint32_t* w = b->words;
		pend[npend++] = (Read){(uint64_t)w[0] | (uint64_t)w[1] << 32, w[2], (uint64_t)w[4] | (uint64_t)w[5] << 32, d->vs_hash};
	}
	if (!ndraws) op_first = op_now;
	ndraws++, nd++;
	return 0;
}
uint32_t bcps_live_bits;
bool     bcps_native_tpl_heap(BcpsTpl* t) { return t->heap = true; }
uint32_t bcps_native_image_peek(uint64_t key, uint32_t desc[8], uint32_t* at) { (void)key, (void)desc, (void)at; return 0; }
int      bcps_native_sampler_desc(const BcpsNativeSampler* smp, uint32_t desc[4]) { (void)smp, (void)desc; return 0; }
// What a draw writes, by its number: outside the model's memory, only handed through.
static int Writes(uint64_t id, BcpsNativeBuffer w[8]) {
	const int n = id % 3 ? 0 : (int)(id / 3 % 9);
	for (int i = 0; i < n; i++) w[i] = (BcpsNativeBuffer){i, 0x7000000000ull + (id * 97 + (uint64_t)i) % 4096 * 512, 256 + id % 7 * 1000};
	return n;
}
static void WritesAre(uint64_t id, uint32_t n, const BcpsNativeBuffer* b) {
	BcpsNativeBuffer w[8] = {0};
	CHECK(n == (uint32_t)Writes(id, w));
	for (uint32_t i = 0; i < n; i++) CHECK(b[i].slot == w[i].slot && b[i].base == w[i].base && b[i].size == w[i].size);
}
static uint8_t* arena;
#define ARENA_BYTES (8u << 20)
#define ARENA_VA (P4G_OWN_VA + 0x2070000000ull)
uint64_t bcps_native_arena(uint32_t parts, uint8_t** cpu, uint64_t* bytes) {
	if (!arena) arena = aligned_alloc(4096, ARENA_BYTES);
	*cpu = arena, *bytes = ARENA_BYTES / parts & ~(uint64_t)4095;
	return ARENA_VA;
}
int bcps_native_draw_short(const BcpsShortDraw* s, uint32_t slot, char* e, size_t l) {
	(void)slot, (void)e, (void)l;
	const uint64_t id = s->w[0];
	const BcpsHotRange* const r = (const BcpsHotRange*)(s->hot + 1);
	Order(id);
	CHECK(s->t->ib[0] == 0xabcd0000u + (uint32_t)s->t->id && s->w[1] == (uint32_t)id * 7 && s->num_indices == s->w[1] && !s->indexed);
	CHECK(s->table_va == ARENA_VA + (uint64_t)(s->table - arena) && (s->nblock || getenv("BCPS_NATIVE_SNAP")));
	const int n = (int)s->table_bytes / 32;
	const uint32_t* const t = (const uint32_t*)s->table;
	TableIs(t, id, n);
	uint32_t k = 0;
	for (int i = 0; i < n; i++, k++) {
		while (k < s->hot->nrange && r[k].slot != i) k++;
		CHECK(k < s->hot->nrange && r[k].base == ((uint64_t)t[i * 8] | (uint64_t)t[i * 8 + 1] << 32) && r[k].size == t[i * 8 + 2]);
		for (uint64_t b = r[k].base >> 20; s->nblock > 0 && b <= (r[k].base + r[k].size - 1) >> 20; b++) {
			int j = 0;
			while (j < s->nblock && s->block[j] != b) j++;
			CHECK(j < s->nblock);
		}
		pend[npend++] = (Read){r[k].base, r[k].size, (uint64_t)t[i * 8 + 4] | (uint64_t)t[i * 8 + 5] << 32, id};
	}
	for (uint32_t i = 0; i < s->nimage; i++) CHECK(s->images[i].slot == (int)i);
	WritesAre(id, s->nw, s->w_buf);
	ptab[nptab++] = (Table){t, id, n};
	if (!ndraws) op_first = op_now;
	ndraws++, nd++, nshort++;
	return 0;
}
static bool turn;
static void Turn(void) { turn = true; }
static void Pass(void) { turn = false; }
static void Wait(void) {}
static void Undirty(void) {
	if (!dirty_hi) return;
	for (uint64_t a = dirty_lo; a < dirty_hi; a += 4) *(uint32_t*)(uintptr_t)a = dirty_val;
	dirty_lo = dirty_hi = 0;
}
int bcps_native_compute(const BcpsNativeCompute* c, char* e, size_t l) {
	Order(c->rsrc1);
	bcps_native_flush(e, l);
	Undirty();
	if (c->nwimages) { // stays in a shadow until somebody asks for it
		dirty_lo = c->wimages[0].base, dirty_hi = dirty_lo + c->wimages[0].tiling.size, dirty_val = c->rsrc2;
	} else {
		for (uint64_t i = 0; i < c->buffers[0].size; i += 4) *(uint32_t*)(uintptr_t)(c->buffers[0].base + i) = c->rsrc2;
	}
	nc++;
	return 0;
}
int bcps_native_compute_short(const BcpsNativeCompute* c, char* e, size_t l) { (void)c, (void)e, (void)l; return 1; }
uint32_t bcps_native_cs_words(const BcpsNativeCompute* c, uint64_t code, uint64_t table, uint32_t* w) { (void)c, (void)code, (void)table, (void)w; return 0; }
void bcps_native_buffer_desc(uint64_t va, uint64_t size, uint32_t d[4]) { d[0] = (uint32_t)va, d[1] = (uint32_t)(va >> 32), d[2] = (uint32_t)size, d[3] = 0; }
int bcps_native_note_guest_write(uint64_t b, uint64_t s, char* e, size_t l) {
	(void)e, (void)l;
	CHECK(b && s && !(dirty_lo < b + s && b < dirty_hi));
	nn++;
	return 0;
}
int bcps_native_dirty_ranges(uint64_t (*o)[2], int max) {
	(void)max;
	if (!dirty_hi) return 0;
	o[0][0] = dirty_lo, o[0][1] = dirty_hi;
	return 1;
}
uint64_t bcps_native_target_gen(void) { return tgt_gen; }
int bcps_native_target_vas(uint64_t* o, int max) { (void)max; memcpy(o, tgt, sizeof(tgt[0]) * (size_t)ntgt); return ntgt; }
int bcps_native_host_fill(uint64_t d, uint64_t s, uint32_t v) {
	for (uint64_t i = 0; i < s; i += 4) *(uint32_t*)(uintptr_t)(d + i) = v;
	return 0;
}
int bcps_native_host_copy(uint64_t d, uint64_t s, uint64_t n) { memmove((void*)(uintptr_t)d, (void*)(uintptr_t)s, n); return 0; }
int bcps_native_cp_fill(uint64_t d, uint32_t n, uint32_t v, bool gds, char* e, size_t l) {
	CHECK(!gds);
	bcps_native_flush(e, l), Undirty();
	return bcps_native_host_fill(d, n, v);
}
int  bcps_native_query(char* err, size_t n) { (void)err, (void)n; return -1; }
bool bcps_native_query_read(uint32_t p, uint64_t* o, uint32_t n) { (void)p, (void)o, (void)n; return false; }
int bcps_native_gds_op(int kind, uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, char* err, size_t n) {
	(void)kind, (void)dst, (void)src, (void)bytes, (void)value, (void)err, (void)n;
	return 0;
}
int bcps_native_cp_copy(uint64_t d, uint64_t s, uint32_t n, bool dg, bool sg, char* e, size_t l) {
	CHECK(!dg && !sg);
	bcps_native_flush(e, l), Undirty();
	return bcps_native_host_copy(d, s, n);
}
int bcps_native_cp_copy_rows(uint64_t d, uint64_t s, uint64_t c, uint32_t n, uint32_t st, char* e, size_t l) {
	bcps_native_flush(e, l), Undirty();
	const uint32_t* w = (const uint32_t*)(uintptr_t)c;
	for (uint32_t i = 0; i < n; i++)
		bcps_native_host_copy(d + (uint64_t)w[i * 3] * st, s + (uint64_t)w[i * 3 + 1] * st, ((uint64_t)w[i * 3 + 2] + 1) * st);
	return 0;
}

// Labels: the value is the id of the next operation, so everything older must be off the GPU when it is written.
static uint32_t lab[64];
static uint64_t lab_last, nlab, nlabq, nskip;
static void LabelWrite(uint64_t a, uint64_t v, uint32_t n) {
	CHECK(n == 4 && v >= lab_last && v <= next_id);
	for (int i = 0; i < npend; i++) CHECK(pend[i].id >= v);
	lab_last = v, nlab++;
	__atomic_store_n((uint32_t*)(uintptr_t)a, (uint32_t)v, __ATOMIC_SEQ_CST);
}

// ---- the front ----
static uint32_t model_dirty_lo, model_dirty_hi, model_dirty_val; // what a sequential machine would hold
static uint8_t* ref;
static int Seed(void* u, int k, unsigned m, unsigned p, uint64_t v, unsigned w, unsigned h, unsigned b, uint8_t* o, char* e, size_t l) {
	(void)k, (void)m, (void)p, (void)v, (void)w, (void)h, (void)b, (void)o, (void)e, (void)l;
	CHECK(u == &ref); // only the front may get here
	nseed++;
	return 0;
}
static uint32_t rnd_s = 12345;
static uint32_t Rnd(uint32_t n) { rnd_s = rnd_s * 1664525u + 1013904223u; return (rnd_s >> 8) % n; }
static uint32_t Off(uint32_t size) { return Rnd((MEM - size) / 256) * 256; }
static uint64_t RefSum(uint32_t off, uint32_t size) {
	uint64_t h = 1469598103934665603ull;
	for (uint32_t i = 0; i < size; i += 4) h = (h ^ *(uint32_t*)(ref + off + i)) * 1099511628211ull;
	return h;
}

static uint64_t ndisp, nshown;
static bool     asyncf;
static void Shown(uint64_t token, uint64_t ok, uint32_t bytes) {
	(void)bytes;
	CHECK(ok && token == nshown + 1);
	nshown = token;
}
static int nburst;
int main(int argc, char** argv) {
	setenv("BCPS_NATIVE_TWO_THREADS", "1", 1);
	CHECK(bcps_mt_on());
	asyncf = getenv("BCPS_NATIVE_LABEL_POLL") != NULL;
	const bool brief = getenv("BCPS_NATIVE_SHORT_TURN") != NULL;
	if (brief) bcps_mt_on_reserved(Pass), bcps_mt_builder(0, Turn, Wait);
	static BcpsTpl    tpl[8];
	static P4gTargets tplt[8];
	static uint32_t   tplib[8][16];
	for (int i = 0; i < 8; i++) {
		tplib[i][0] = 0xabcd0000u + (uint32_t)i;
		tpl[i].id = (uint64_t)i, tpl[i].ib = tplib[i], tpl[i].nib = 16, tpl[i].state = 4, tpl[i].ntail = 12, tpl[i].draw = 2;
		bcps_mt_tpl_init(&tpl[i]);
	}
	const int n = argc > 1 ? atoi(argv[1]) : 60000;
	if (argc > 2) rnd_s = (uint32_t)atoi(argv[2]);
	(void)bcps_mt_on(); // reads BCPS_NATIVE_TT_STRICT: with 0 this test must fail
	mem = aligned_alloc(65536, MEM), ref = malloc(MEM);
	for (uint32_t i = 0; i < MEM; i += 4) *(uint32_t*)(mem + i) = *(uint32_t*)(ref + i) = i * 2654435761u;
	const uint64_t M = (uint64_t)(uintptr_t)mem;
	static P4gMeta meta, meta1;
	static uint32_t ib[1024], flat[512], code[4];
	static uint8_t  table[4096];
	static BcpsNativeImage img[8];
	char     err[256];
	uint64_t id = 1;
	for (int i = 0; i < 8; i++) img[i].slot = i;
	for (int k = 0; k < n; k++) {
		if (!Rnd(6)) {
			uint32_t* l = &lab[Rnd(Rnd(8) ? 64 : 2)];
			const uint64_t la = (uint64_t)(uintptr_t)l;
			if (!bcps_mt_label(1, la, id, 4, LabelWrite)) *l = (uint32_t)id;
			else nlabq++;
			const uint32_t how = Rnd(8);
			if (how < 4) { // the stream waits for its own label
				if (bcps_mt_label_wait(la, (uint32_t)id, ~0u, 3)) nskip++;
				else CHECK(__atomic_load_n(l, __ATOMIC_SEQ_CST) == (uint32_t)id);
			} else if (how == 4) { // the guest CPU waits; nothing else is queued meanwhile
				while (__atomic_load_n(l, __ATOMIC_SEQ_CST) != (uint32_t)id) {}
			} else if (how == 5) {
				bcps_mt_before_write(la, 4);
				CHECK(*l == (uint32_t)id);
				*l = 0;
			} else if (how == 6) { // not what the label will hold: it must be in memory for the ordinary test
				CHECK(!bcps_mt_label_wait(la, (uint32_t)id + 1, ~0u, 3));
				CHECK(__atomic_load_n(l, __ATOMIC_SEQ_CST) == (uint32_t)id);
			}
		}
		const uint32_t op = Rnd(100);
		if (op < 70) {
			BcpsNativeDraw d = {0};
			P4gTargets     t = {0};
			d.nib = 8 + Rnd(120) * 8, d.vs_hash = id;
			for (size_t i = 2; i < d.nib; i++) ib[i] = (uint32_t)(id * 31 + i);
			ib[1] = 0, d.ib = ib;
			meta.nbind = 2 + (int)Rnd(6);
			for (int i = 0; i < meta.nbind; i++) {
				P4gMetaBind* b = &meta.bind[i];
				const uint32_t size = 256 * (1 + Rnd(Rnd(20) ? 4 : 2000)), off = Off(size);
				// The model GPU reads guest memory, so a draw over a dirty shadow is not something it can check.
				const uint32_t o2 = off < model_dirty_hi && model_dirty_lo < off + size ? model_dirty_hi : off;
				const uint32_t s2 = o2 + size > MEM ? 256 : size, o3 = o2 + size > MEM ? 0 : o2;
				if (o3 < model_dirty_hi && model_dirty_lo < o3 + s2) { meta.nbind = i > 1 ? i : 0; break; }
				const uint64_t sum = RefSum(o3, s2), va = M + o3;
				memset(b, 0, sizeof(*b));
				b->index = (uint32_t)i, b->type = P4G_BIND_GUEST, b->has_sharp = true, b->navail = 8;
				CHECK(!(va >> 44));
				b->words[0] = (uint32_t)va, b->words[1] = (uint32_t)(va >> 32), b->words[2] = s2;
				b->words[4] = (uint32_t)sum, b->words[5] = (uint32_t)(sum >> 32);
			}
			if (meta.nbind < 2) continue;
			for (int i = 0; i < 4096; i++) table[i] = (uint8_t)(i < meta.nbind * 32 ? id + (uint64_t)i : 0);
			d.table = table, d.code[0] = d.code[1] = code, d.meta[0] = &meta, d.meta[1] = &meta1;
			d.nflat[1] = Rnd(512), d.flat[1] = flat;
			for (uint32_t i = 0; i < d.nflat[1]; i++) flat[i] = i + (uint32_t)id;
			d.images = img, d.nimages = (int)Rnd(8);
			d.ps_hash = ~id, d.num_indices = (uint32_t)id * 7, d.depth_ps4_tl_valid = id % 3 == 0;
			memset(d.colour_ps4_tl, 0xcc, sizeof(d.colour_ps4_tl)), memset(&d.depth_ps4_tl, 0xcc, sizeof(d.depth_ps4_tl));
			for (int i = 0; i < 8; i++)
				if ((d.colour_ps4_tl_valid[i] = id >> i & 1))
					for (size_t b = 0; b < sizeof(d.depth_ps4_tl); b++) ((uint8_t*)&d.colour_ps4_tl[i])[b] = (uint8_t)(id + b);
			if (d.depth_ps4_tl_valid)
				for (size_t b = 0; b < sizeof(d.depth_ps4_tl); b++) ((uint8_t*)&d.depth_ps4_tl)[b] = (uint8_t)(id ^ b);
			t.ncolour = 1, t.colour[0].va = 0xC0000000ull + ((uint64_t)Rnd(Rnd(50) ? 20 : 200) << 16);
			d.nwbuf = (uint8_t)Writes(id, d.wbuf);
			d.targets = &t, d.live_targets = true, d.target_seed = Seed, d.target_seed_user = &ref;
			if (brief && Rnd(4)) {
				const uint32_t k = Rnd(8);
				t.colour[0].va = tplt[k].ncolour ? tplt[k].colour[0].va : t.colour[0].va;
				tplt[k] = t, tpl[k].nd.targets = &tplt[k];
				static uint32_t w[16], was[1024];
				memcpy(was, table, sizeof(was));
				w[0] = tplib[k][0], w[7] = (uint32_t)id, w[9] = (uint32_t)id * 7;
				d.ib = w, d.nib = 16;
				for (int i = 0; i < meta.nbind; i++) {
					const uint32_t* const b = meta.bind[i].words;
					const uint32_t e[8] = {b[0], b[1], b[2], (uint32_t)id, b[4], b[5], (uint32_t)id * 5, (uint32_t)i};
					memcpy(table + i * 32, e, 32);
				}
				const int rc = bcps_mt_draw_short(&d, &tpl[k], err, sizeof(err));
				CHECK(rc >= 0);
				if (!rc) {
					id++;
					memset(table, 0xee, sizeof(table));
					continue;
				}
				memcpy(table, was, sizeof(was));
				d.ib = ib, d.nib = 8 + Rnd(120) * 8;
				for (size_t i = 2; i < d.nib; i++) ib[i] = (uint32_t)(id * 31 + i);
				ib[1] = 0;
			}
			CHECK(!bcps_mt_draw(&d, err, sizeof(err)));
			id++;
			if (asyncf && id % 500 == 7) { // more labels at once than any list holds, behind a draw the GPU still has to do
				static uint32_t many[3000];
				memset(many, 0, sizeof(many));
				for (uint32_t i = 0; i < 3000; i++)
					if (!bcps_mt_label(1, (uint64_t)(uintptr_t)&many[i], id, 4, LabelWrite)) many[i] = (uint32_t)id;
					else nlabq++;
				bcps_mt_drain();
				for (uint32_t i = 0; i < 3000; i++) CHECK(__atomic_load_n(&many[i], __ATOMIC_SEQ_CST) == (uint32_t)id);
				nburst++;
			}
			memset(ib, 0xee, sizeof(ib)), memset(flat, 0xee, sizeof(flat)), memset(table, 0xee, sizeof(table)); // must be copied
		} else if (op < 80) {
			const uint32_t size = 256 * (1 + Rnd(64)), off = Off(size), v = Rnd(~0u);
			BcpsNativeCompute c = {0};
			BcpsNativeImage   wi = {0};
			BcpsNativeBuffer  b = {0, M + off, size};
			c.table = table, c.meta = &meta1, c.rsrc1 = (uint32_t)id, c.rsrc2 = v;
			if (Rnd(2)) {
				wi.base = M + off, wi.tiling.size = size, c.wimages = &wi, c.nwimages = 1;
				model_dirty_lo = off, model_dirty_hi = off + size, model_dirty_val = v;
			} else {
				c.buffers = &b, c.nbuffers = 1, c.prog_hash = Rnd(2) ? (Rnd(2) ? 0x8b355b5a : 0xa224d59e) : 0;
				model_dirty_lo = model_dirty_hi = 0;
			}
			for (uint32_t i = 0; i < size; i += 4) *(uint32_t*)(ref + off + i) = v;
			CHECK(!bcps_mt_compute(&c, err, sizeof(err)));
			id++;
		} else if (op < 90) {
			const uint32_t size = 256 * (1 + Rnd(8)), a = Off(size), b = Off(size);
			CHECK(!bcps_mt_cp_copy(M + a, M + b, size, false, false, false, err, sizeof(err)));
			memmove(ref + a, ref + b, size);
		} else if (op < 93) {
			const uint32_t size = 256 * (1 + Rnd(8)), a = Off(size);
			CHECK(!bcps_mt_cp_fill(M + a, size, id & 0xff, false, false, err, sizeof(err)));
			for (uint32_t i = 0; i < size; i += 4) *(uint32_t*)(ref + a + i) = id & 0xff;
		} else if (op < 99) {
			static uint32_t ctl[64 * 3];
			uint64_t queued[BCPS_MT_ROWQ][2];
			int nqueued;
			const uint32_t rows = 1 + Rnd(60);
			for (uint32_t i = 0; i < rows; i++) {
				ctl[i * 3] = Rnd(MEM / 2 / 256 - 4), ctl[i * 3 + 1] = MEM / 2 / 256 + Rnd(MEM / 2 / 256 - 4), ctl[i * 3 + 2] = Rnd(3);
				if (i && Rnd(3)) ctl[i * 3] = ctl[i * 3 - 3] + ctl[i * 3 - 1] + 1;
				if (ctl[i * 3] > MEM / 2 / 256 - 4) ctl[i * 3] = 0;
			}
			CHECK(!bcps_mt_cp_copy_rows(M, M, (uint64_t)(uintptr_t)ctl, rows, 256, false, queued, &nqueued, err, sizeof(err)));
			for (uint32_t i = 0; i < rows; i++) memmove(ref + ctl[i * 3] * 256, ref + ctl[i * 3 + 1] * 256, (ctl[i * 3 + 2] + 1) * 256);
		} else if (asyncf && Rnd(4)) {
			CHECK(bcps_mt_frame_async(NULL) || id < 3);
			model_dirty_lo = model_dirty_hi = 0;
			if (Rnd(2)) bcps_mt_display(77, 78, (uint32_t)++ndisp, Shown);
		} else {
			bcps_mt_frame_end();
			char e2[64];
			bcps_native_flush(e2, sizeof(e2)), Undirty();
			model_dirty_lo = model_dirty_hi = 0;
			CHECK(!memcmp(mem, ref, MEM));
		}
	}
	bcps_mt_frame_end();
	bcps_native_flush(err, sizeof(err)), Undirty();
	CHECK(!memcmp(mem, ref, MEM));
	bcps_mt_stop();
	CHECK(nlab == nlabq);
	CHECK(nshown == ndisp);
	printf("ok: %llu labels (%llu waits passed), %llu draws, %llu dispatches, %llu notes, %llu flushes, %llu seeds, %llu short\n",
	       (unsigned long long)nlab, (unsigned long long)nskip, (unsigned long long)nd,
	       (unsigned long long)nc, (unsigned long long)nn, (unsigned long long)nflush, (unsigned long long)nseed, (unsigned long long)nshort);
	return 0;
}
