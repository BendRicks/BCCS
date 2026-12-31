// See bcps_delta.h.
#include "bcps_delta.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SP_CTX, SP_SH, SP_UC, SP_NINST };
#define UC_REGS 0x4000u
#define GE_PC_ALLOC_UC 0x260u // (0x30980 - 0x30000) / 4
#define NONE 0xffffu

typedef struct {
	uint32_t reg;  // dword offset, with the index bits of SET_UCONFIG_REG_INDEX
	uint8_t  space, op;
} SlotInfo;
static SlotInfo        g_slot[BCPS_DELTA_MAX];
static uint32_t        g_def[BCPS_DELTA_MAX];
static uint64_t        g_ctx[BCPS_DELTA_MAX / 64];
static uint32_t        g_nslot;
static uint16_t        g_map_ctx[1024], g_map_sh[512], g_map_uc[UC_REGS], g_map_ninst; // slot + 1
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static const uint32_t  g_ctx_default[] = {
#include "ctx_default.inc"
};

static bool CtxDefault(uint32_t reg, uint32_t* v) {
	for (uint32_t i = 0; g_ctx_default[i] != 0xffff; i += 2 + g_ctx_default[i + 1])
		if (reg >= g_ctx_default[i] && reg < g_ctx_default[i] + g_ctx_default[i + 1]) {
			*v = g_ctx_default[i + 2 + reg - g_ctx_default[i]];
			return true;
		}
	return false;
}

static uint32_t SlotOf(uint16_t* map, uint32_t reg, uint32_t space, uint32_t op, uint32_t index) {
	uint32_t s = __atomic_load_n(map, __ATOMIC_ACQUIRE);
	if (!s) {
		pthread_mutex_lock(&g_mu);
		s = *map;
		uint32_t def = 0;
		if (!s && g_nslot < BCPS_DELTA_MAX && (space != SP_CTX || CtxDefault(reg, &def))) {
			const uint32_t i = g_nslot;
			g_slot[i].reg = reg | index, g_slot[i].space = (uint8_t)space, g_slot[i].op = (uint8_t)op;
			g_def[i] = def;
			if (space == SP_CTX) __atomic_fetch_or(&g_ctx[i / 64], 1ull << (i % 64), __ATOMIC_RELAXED);
			__atomic_store_n(&g_nslot, i + 1, __ATOMIC_RELEASE);
			s = i + 1;
			__atomic_store_n(map, (uint16_t)s, __ATOMIC_RELEASE);
		}
		pthread_mutex_unlock(&g_mu);
		if (!s) return NONE;
	}
	return s - 1;
}

void bcps_delta_decode(BcpsDrawPlan* p, const uint32_t* ib, size_t nib) {
	p->delta = 0;
	uint32_t n0 = __atomic_load_n(&g_nslot, __ATOMIC_ACQUIRE), top = n0;
	memcpy(p->v, g_def, n0 * 4);
	for (uint32_t i = 0; i < BCPS_DELTA_MAX / 64; i++) p->present[i] = 0;
	for (int i = 0; i < 48; i++) p->pslot[i] = NONE;
	int    np = 0;
	size_t i = 0;
	bool   ninst = false;
	while (i < nib) {
		const uint32_t h = ib[i];
		if (h == 0xffff1000u) { i++; continue; }
		if (h >> 30 != 3) return;
		const uint32_t cnt = (h >> 16) & 0x3fff, op = (h >> 8) & 0xff; // cnt + 1 body dwords
		if (i + 2 + cnt > nib) return;
		const uint32_t* const b = ib + i + 1;
		uint16_t* map;
		uint32_t  space, reg = b[0] & 0xffff, index = b[0] & 0xf0000000u;
		if (op == 0x69) space = SP_CTX, map = g_map_ctx + reg;
		else if (op == 0x76) space = SP_SH, map = g_map_sh + reg;
		else if (op == 0x79 || op == 0x7a) space = SP_UC, map = g_map_uc + reg;
		else if (op == 0x28 || op == 0x12) { i += 2 + cnt; continue; } // CONTEXT_CONTROL, CLEAR_STATE
		else if (op == 0x46 && !cnt && (b[0] == 0x19 || b[0] == 0x26)) { i += 2; continue; } // statistics on, SQ_NON_EVENT
		else if (op == 0x2F && !cnt) {
			const uint32_t s = SlotOf(&g_map_ninst, 0, SP_NINST, op, 0);
			if (s == NONE) return;
			if (s >= top) memset(p->v + top, 0, (s + 1 - top) * 4), top = s + 1;
			p->v[s] = b[0], p->present[s / 64] |= 1ull << (s % 64);
			ninst = true;
			i += 2;
			continue;
		} else break;
		if (reg + cnt > (space == SP_CTX ? 1024u : space == SP_SH ? 512u : UC_REGS)) return;
		if (op == 0x7a && cnt != 1) return;
		for (uint32_t k = 0; k < cnt; k++) {
			const uint32_t s = SlotOf(map + k, reg + k, space, op, index);
			if (s == NONE || g_slot[s].op != op || (op == 0x7a && (g_slot[s].reg & 0xf0000000u) != index)) return;
			if (s >= top) memcpy(p->v + top, g_def + top, (s + 1 - top) * 4), top = s + 1;
			p->v[s] = b[1 + k], p->present[s / 64] |= 1ull << (s % 64);
			while (np < p->npatch && ((p->patch[np] & 0xffffff) < i + 2 + k || p->patch[np] >> 24 == 0)) np++;
			if (np < p->npatch && (p->patch[np] & 0xffffff) == i + 2 + k) p->pslot[np] = (uint16_t)s;
		}
		i += 2 + cnt;
	}
	if (i >= nib || !ninst) return;
	// Everything from the draw packet on is copied: no register may hide there.
	size_t end = nib;
	for (size_t j = i; j < nib;) {
		const uint32_t h = ib[j], op = (h >> 8) & 0xff;
		if (h == 0xffff1000u) { j++; continue; }
		if (h >> 30 != 3 || op == 0x69 || op == 0x76 || op == 0x79 || op == 0x7a || op == 0x12 || op == 0x28 || op == 0x2F) return;
		j += 2 + ((h >> 16) & 0x3fff);
		end = j;
	}
	if (end > nib) return;
	for (uint32_t k = 0; k <= (top - 1) / 64; k++) p->present[k] |= __atomic_load_n(&g_ctx[k], __ATOMIC_RELAXED);
	if (top % 64) p->present[top / 64] &= (1ull << (top % 64)) - 1; // slots added meanwhile by another builder
	p->tail = (uint32_t)i, p->ntail = (uint32_t)(end - i), p->n = top;
	p->delta = 1;
}

void bcps_delta_set(BcpsDeltaState* s, const BcpsDrawPlan* p) {
	const uint32_t n = __atomic_load_n(&g_nslot, __ATOMIC_ACQUIRE);
	memcpy(s->v, p->v, p->n * 4);
	memcpy(s->known, p->present, sizeof(s->known));
	for (uint32_t i = p->n; i < n; i++) { // registers first seen since: CLEAR_STATE set the context ones
		s->v[i] = g_def[i];
		if (g_slot[i].space == SP_CTX) s->known[i / 64] |= 1ull << (i % 64);
	}
	s->n = n;
	s->valid = true;
}

// BCPS_EXP_DELTA_FORCE="c10f-114,s0-1ff,u0-3fff": registers sent with every draw, changed or not (experiments).
static struct { uint32_t space, lo, hi; } g_force[16];
static int g_nforce = -1;
static uint64_t ForceMask(uint32_t w, uint32_t n) {
	static uint64_t mask[BCPS_DELTA_MAX / 64];
	static uint32_t seen;
	if (g_nforce < 0) {
		g_nforce = 0;
		for (const char* e = getenv("BCPS_EXP_DELTA_FORCE"); e && *e && g_nforce < 16;) {
			char*          x;
			const uint32_t sp = *e == 'c' ? SP_CTX : *e == 's' ? SP_SH : SP_UC, lo = (uint32_t)strtoul(e + 1, &x, 16);
			const uint32_t hi = *x == '-' ? (uint32_t)strtoul(x + 1, &x, 16) : lo;
			g_force[g_nforce].space = sp, g_force[g_nforce].lo = lo, g_force[g_nforce++].hi = hi;
			if (*x != ',') break;
			e = x + 1;
		}
	}
	for (; seen < n; seen++)
		for (int k = 0; k < g_nforce; k++)
			if (g_slot[seen].space == g_force[k].space && (g_slot[seen].reg & 0xffff) >= g_force[k].lo &&
			    (g_slot[seen].reg & 0xffff) <= g_force[k].hi)
				mask[seen / 64] |= 1ull << (seen % 64);
	return mask[w];
}

int bcps_delta_emit(BcpsDeltaState* s, const BcpsDrawPlan* p, const uint32_t* ib, uint32_t* out, size_t max) {
	const uint32_t n = __atomic_load_n(&g_nslot, __ATOMIC_ACQUIRE);
	for (uint32_t i = s->n; i < n; i++) {
		s->v[i] = g_def[i];
		if (g_slot[i].space == SP_CTX) s->known[i / 64] |= 1ull << (i % 64);
	}
	s->n = n;
	size_t   o = 0;
	uint32_t head = 0, last = ~1u; // the open packet and its last slot
	for (uint32_t w = 0; w * 64 < n; w++) {
		uint64_t diff = 0;
		for (uint32_t b = 0; b < 4; b++) { // 16 registers at a time
			const uint32_t  at = w * 64 + b * 16;
			uint32_t        acc = 0;
			const uint32_t *x = p->v + at, *y = s->v + at;
			if (at >= p->n) break;
			if (at + 16 <= p->n) {
				for (int k = 0; k < 16; k++) acc |= x[k] ^ y[k];
				if (!acc) continue;
			}
			for (uint32_t k = 0; k < 16 && at + k < p->n; k++) diff |= (uint64_t)(x[k] != y[k]) << (b * 16 + k);
		}
		diff = (diff | ~s->known[w] | (g_nforce ? ForceMask(w, n) : 0)) & p->present[w];
		if (p->n < (w + 1) * 64) { // context registers this draw's builder did not know yet
			for (uint32_t i = p->n > w * 64 ? p->n : w * 64; i < n && i < (w + 1) * 64; i++)
				if (g_slot[i].space == SP_CTX && s->v[i] != g_def[i]) diff |= 1ull << (i % 64);
		}
		while (diff) {
			const uint32_t i = w * 64 + (uint32_t)__builtin_ctzll(diff);
			diff &= diff - 1;
			const SlotInfo* g = &g_slot[i];
			const uint32_t  v = i < p->n ? p->v[i] : g_def[i];
			if (o + 6 > max) return -1;
			s->v[i] = v, s->known[w] |= 1ull << (i % 64);
			if (g->space == SP_NINST) {
				out[o++] = 0xC0002F00u, out[o++] = v;
				last = ~1u;
				continue;
			}
			if (last + 1 == i && g->op != 0x7a && g_slot[last].op == g->op && g_slot[last].reg + 1 == g->reg &&
			    !(g->space == SP_UC && g->reg == GE_PC_ALLOC_UC)) {
				out[head] += 1u << 16;
				out[o++] = v;
			} else {
				if (g->space == SP_UC && g->reg == GE_PC_ALLOC_UC) out[o++] = 0xC0004600u, out[o++] = 0x26; // SQ_NON_EVENT
				head = (uint32_t)o;
				out[o++] = 3u << 30 | 1u << 16 | (uint32_t)g->op << 8;
				out[o++] = g->reg;
				out[o++] = v;
			}
			last = i;
		}
	}
	if (o + p->ntail + 8 > max) return -1;
	memcpy(out + o, ib + p->tail, p->ntail * 4);
	o += p->ntail;
	while (o % 8) out[o++] = 0xFFFF1000u;
	return (int)o;
}

typedef struct {
	uint32_t ctx[1024], sh[512], uc[UC_REGS], ninst;
	uint8_t  ksh[512], kuc[UC_REGS];
} Regs;
static void Follow(Regs* m, const uint32_t* ib, size_t n) {
	for (size_t i = 0; i < n;) {
		const uint32_t h = ib[i];
		if (h == 0xffff1000u) { i++; continue; }
		const uint32_t c = (h >> 16) & 0x3fff, op = (h >> 8) & 255, r = ib[i + 1] & 0xffff;
		if (op == 0x12) {
			for (uint32_t k = 0; k < 1024; k++) {
				uint32_t v = 0;
				CtxDefault(k, &v);
				m->ctx[k] = v;
			}
		} else if (op == 0x69 && r + c <= 1024) memcpy(m->ctx + r, ib + i + 2, c * 4);
		else if (op == 0x76 && r + c <= 512) memcpy(m->sh + r, ib + i + 2, c * 4), memset(m->ksh + r, 1, c);
		else if ((op == 0x79 || op == 0x7a) && r + c <= UC_REGS) memcpy(m->uc + r, ib + i + 2, c * 4), memset(m->kuc + r, 1, c);
		else if (op == 0x2f) m->ninst = ib[i + 1];
		i += 2 + c;
	}
}
static Regs g_ring;
void bcps_delta_between(const uint32_t* ib, size_t n) {
	static uint32_t seen[256], shown;
	for (size_t i = 0; i < n;) {
		const uint32_t h = ib[i];
		if (h == 0xffff1000u) { i++; continue; }
		const uint32_t c = (h >> 16) & 0x3fff, op = (h >> 8) & 255;
		if (h >> 30 != 3) {
			if (shown++ < 8) fprintf(stderr, "NATIVE-DELTA not a packet between draws: %08x at %zu of %zu\n", h, i, n);
			return;
		}
		if (!seen[op]++ || ((op == 0x69 || op == 0x12 || op == 0x28) && shown++ < 40))
			fprintf(stderr, "NATIVE-DELTA between draws: %02x %08x %08x %08x\n", op, h, ib[i + 1], c ? ib[i + 2] : 0);
		i += 2 + c;
	}
	Follow(&g_ring, ib, n);
}
int bcps_delta_check(const uint32_t* full, size_t nfull, const uint32_t* sent, size_t nsent, bool fresh, char* why, size_t len) {
	static Regs a;
	Regs* const bp = &g_ring;
#define b (*bp)
	if (fresh) memset(&b, 0xA5, sizeof(b));
	memset(a.ksh, 0, sizeof(a.ksh)), memset(a.kuc, 0, sizeof(a.kuc));
	Follow(&a, full, nfull);
	Follow(&b, sent, nsent);
	int    bad = 0;
	size_t o = 0;
#define DIFF(name, x, y)                                                                                                   \
	if ((x) != (y)) {                                                                                                  \
		if (bad++ < 6 && o < len) o += (size_t)snprintf(why + o, len - o, " %s%x=%x/%x", name, i, y, x);           \
	}
	for (uint32_t i = 0; i < 1024; i++) DIFF("ctx", a.ctx[i], b.ctx[i])
	for (uint32_t i = 0; i < 512; i++) if (a.ksh[i]) DIFF("sh", a.sh[i], b.sh[i])
	for (uint32_t i = 0; i < UC_REGS; i++) if (a.kuc[i]) DIFF("uc", a.uc[i], b.uc[i])
	for (uint32_t i = 0; i < 1; i++) DIFF("inst", a.ninst, b.ninst)
#undef DIFF
#undef b
	return bad;
}
