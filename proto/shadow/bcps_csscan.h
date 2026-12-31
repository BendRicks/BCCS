// What a small compute shader does, found out by running its machine code (gfx10, as our compiler wrote it) over symbols
// instead of numbers: "stores this value into every element of that range" or "copies this range to that one". Games
// clear and copy memory with shaders of their own, and every engine and SDK has others; nothing here knows any of them
// by name. Values are either the same for all threads (constants, read from the game's constant buffers) or
// K + sum(C[i] * X[i]) over the thread's place in its group and the group's place in the dispatch. Whatever does
// not fit (other instructions, other control flow, sums that could overflow) ends the scan: the shader is then not simple.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct {
	int      kind;     // 0 not simple, 1 fill, 2 copy
	uint64_t dst, src; // first byte written (and read)
	uint64_t size;     // bytes written, without holes
	uint32_t pat[4];   // fill: the value, repeated to 16 bytes from DST
	int      dst_slot, src_slot;
} CsDoes;

typedef struct {
	const uint32_t* code;
	size_t          ndw;
	const uint8_t*  table; // descriptors, 4096 bytes; the shader sees them at TABLE_VA
	uint64_t        table_va;
	uint32_t        rsrc2, dim[3], thr[3];
	bool (*read)(void* user, uint64_t va, uint32_t bytes, void* out); // constants
	void* user;
} CsScanIn;

enum { CSV_NONE, CSV_LIN, CSV_TABLE, CSV_LOAD, CSV_MASK }; // CSV_LOAD: a dword read from buffer SLOT at that offset
typedef struct {
	uint8_t  t, slot;
	uint16_t cond; // CSV_MASK: number of the condition + 1
	uint64_t k, c[6];
} CsVal;
typedef struct { CsVal idx; uint64_t n; } CsCond; // idx < n
typedef struct { int slot; CsVal at; CsVal data; } CsStore; // one dword

typedef struct {
	const CsScanIn* in;
	CsVal   s[128], v[256];
	CsCond  cond[8];
	int     ncond;
	uint32_t exec; // conditions that hold
	uint32_t saved[128]; // exec saved in an sgpr pair: bits | 1<<31
	CsStore st[64];
	int     nst;
	int     scc; // -1 not known
} CsScanState;

static inline CsVal CsK(uint64_t k) { CsVal r = {CSV_LIN, 0, 0, k & 0xffffffffu, {0}}; return r; }
static inline bool  CsIsK(const CsVal* v) {
	return v->t == CSV_LIN && !(v->c[0] | v->c[1] | v->c[2] | v->c[3] | v->c[4] | v->c[5]);
}
static inline uint64_t CsCount(const CsScanIn* in, int i) { return i < 3 ? in->thr[i] : in->dim[i - 3]; }
static uint64_t CsMax(const CsScanIn* in, const CsVal* v) {
	uint64_t m = v->k;
	for (int i = 0; i < 6; i++) {
		const uint64_t n = CsCount(in, i) - 1;
		if (n && v->c[i] > (1ull << 40) / n) return ~0ull;
		m += v->c[i] * n;
	}
	return m;
}
static CsVal CsAdd(const CsScanIn* in, CsVal a, CsVal b) {
	CsVal r = {0};
	if (a.t != CSV_LIN || b.t != CSV_LIN) return r;
	if (CsIsK(&a) && CsIsK(&b)) return CsK(a.k + b.k);
	r = a;
	r.k += b.k;
	for (int i = 0; i < 6; i++) r.c[i] += b.c[i];
	if (CsMax(in, &r) > 0xffffffffu) r.t = CSV_NONE;
	return r;
}
static CsVal CsMul(const CsScanIn* in, CsVal a, CsVal b, uint64_t lim) { // LIM: factors must be below it (24 bit multiplies)
	CsVal r = {0};
	if (a.t != CSV_LIN || b.t != CSV_LIN || CsMax(in, &a) >= lim || CsMax(in, &b) >= lim) return r;
	if (CsIsK(&a) && CsIsK(&b)) return CsK(a.k * b.k);
	if (!CsIsK(&b)) {
		const CsVal t = a;
		a = b, b = t;
	}
	if (!CsIsK(&b)) return r;
	r = a;
	r.k *= b.k;
	for (int i = 0; i < 6; i++) {
		if (b.k && r.c[i] > (1ull << 40) / b.k) return CsK(0), (CsVal){0};
		r.c[i] *= b.k;
	}
	if (CsMax(in, &r) > 0xffffffffu) r.t = CSV_NONE;
	return r;
}
static CsVal CsShl(const CsScanIn* in, CsVal a, CsVal n) {
	if (!CsIsK(&n)) return (CsVal){0};
	return CsMul(in, a, CsK(1ull << (n.k & 31)), 1ull << 32);
}
static CsVal CsAnd(const CsScanIn* in, CsVal a, CsVal b) {
	if (CsIsK(&a) && CsIsK(&b)) return CsK(a.k & b.k);
	if (CsIsK(&a)) {
		const CsVal t = a;
		a = b, b = t;
	}
	if (a.t == CSV_LIN && CsIsK(&b) && !(b.k & (b.k + 1)) && CsMax(in, &a) <= b.k) return a; // the mask takes nothing away
	return (CsVal){0};
}
static CsVal CsOp1(CsScanState* S, uint32_t e, uint32_t lit) { // scalar operand
	if (e < 106) return S->s[e];
	if (e == 125) return CsK(0);
	if (e >= 128 && e <= 192) return CsK(e - 128);
	if (e >= 193 && e <= 208) return CsK((uint32_t)-(int32_t)(e - 192));
	static const uint32_t fl[9] = {0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000, 0x40000000, 0xc0000000, 0x40800000, 0xc0800000, 0x3e22f983};
	if (e >= 240 && e <= 248) return CsK(fl[e - 240]);
	if (e == 255) return CsK(lit);
	if (e == 106) return S->s[106]; // vcc
	return (CsVal){0};
}
static CsVal CsOp9(CsScanState* S, uint32_t e, uint32_t lit) { return e >= 256 ? S->v[e - 256] : CsOp1(S, e, lit); }

// The condition "A op B" as "idx < n"; 0 when it cannot be written so. SIGNED operands must stay below 2^31.
static uint16_t CsCompare(CsScanState* S, uint32_t op, CsVal a, CsVal b, bool sgn) {
	const uint32_t o = op & 7; // 1 <, 2 ==, 3 <=, 4 >, 5 !=, 6 >=
	if (a.t != CSV_LIN || b.t != CSV_LIN || S->ncond == 8) return 0;
	if (sgn && (CsMax(S->in, &a) >> 31 || CsMax(S->in, &b) >> 31)) return 0;
	CsCond c;
	if (CsIsK(&b) && (o == 1 || o == 3)) c.idx = a, c.n = b.k + (o == 3);
	else if (CsIsK(&a) && (o == 4 || o == 6)) c.idx = b, c.n = a.k + (o == 6);
	else return 0;
	S->cond[S->ncond++] = c;
	return (uint16_t)S->ncond;
}
static bool CsVsharp(const CsScanState* S, uint32_t sb, uint64_t* base, uint64_t* size, uint32_t* stride) {
	uint32_t w[4];
	for (int i = 0; i < 4; i++) {
		if (sb + i >= 106 || !CsIsK(&S->s[sb + i])) return false;
		w[i] = (uint32_t)S->s[sb + i].k;
	}
	*base = w[0] | (uint64_t)(w[1] & 0xffff) << 32, *stride = w[1] >> 16 & 0x3fff;
	*size = *stride ? (uint64_t)w[2] * *stride : w[2];
	return true;
}
static bool CsRead(const CsScanIn* in, uint64_t va, uint32_t bytes, void* out) {
	if (va >= in->table_va && va + bytes <= in->table_va + 4096) {
		memcpy(out, in->table + (va - in->table_va), bytes);
		return true;
	}
	return in->read && in->read(in->user, va, bytes, out);
}
static int  g_csscan_stop; // for the report: the dword the last scan ended at
static bool CsRun(CsScanState* S) {
	const CsScanIn* in = S->in;
	static const uint8_t cnt[5] = {1, 2, 4, 8, 16};
	S->scc = -1;
	S->s[0] = S->s[1] = (CsVal){CSV_TABLE, 0, 0, 0, {0}};
	uint32_t at = 2;
	for (int i = 0; i < 3; i++)
		if (in->rsrc2 >> (7 + i) & 1) S->s[at] = CsK(0), S->s[at++].c[3 + i] = 1;
	for (uint32_t i = 0; i <= (in->rsrc2 >> 11 & 3) && i < 3; i++) S->v[i] = CsK(0), S->v[i].c[i] = 1;
	for (int i = 0; i < 6; i++)
		if (!CsCount(in, i)) return false;
	for (size_t p = 0, steps = 0; p < in->ndw && steps < 400; steps++) {
		g_csscan_stop = (int)p;
		const uint32_t w = in->code[p++], lit = p < in->ndw ? in->code[p] : 0;
		if (w >> 23 == 0x17f) { // SOPP
			const uint32_t op = w >> 16 & 0x7f;
			if (op == 1) return true;                                                  // s_endpgm
			if (op == 0 || op == 0x0c || op == 0x20 || op == 0x21 || op == 0x23) continue; // nop, waits, clause, prefetch
			if (op == 8 && !(w & 0x8000)) continue; // s_cbranch_execz forward: only skips what no thread would do
			return false;
		}
		if (w >> 23 == 0x17d) { // SOP1
			const uint32_t d = w >> 16 & 0x7f, op = w >> 8 & 0xff, a = w & 0xff;
			if (a == 255) p++;
			if (op == 3 && d < 107) S->s[d] = CsOp1(S, a, lit);
			else if (op == 4 && d < 105) { // s_mov_b64
				if (a == 126) S->saved[d] = S->exec | 1u << 31, S->s[d] = S->s[d + 1] = (CsVal){0};
				else S->s[d] = CsOp1(S, a, lit), S->s[d + 1] = a < 105 ? S->s[a + 1] : a >= 128 ? CsK(a >= 193 && a <= 208 ? ~0u : 0) : (CsVal){0}, S->saved[d] = 0;
			} else if (op == 4 && d == 126 && a < 105 && S->saved[a]) S->exec = S->saved[a] & 0x7fffffffu;
			else if (op == 0x24 && d < 105) { // s_and_saveexec_b64
				const CsVal m = a == 106 ? S->s[106] : a < 105 ? S->s[a] : (CsVal){0};
				if (m.t != CSV_MASK || !m.cond) return false;
				S->saved[d] = S->exec | 1u << 31;
				S->s[d] = S->s[d + 1] = (CsVal){0};
				S->exec |= 1u << (m.cond - 1);
			} else return false;
			continue;
		}
		if (w >> 23 == 0x17e) return false; // SOPC
		if (w >> 28 == 0xb) {               // SOPK
			const uint32_t op = w >> 23 & 0x1f, d = w >> 16 & 0x7f;
			const uint32_t k = (uint32_t)(int32_t)(int16_t)(w & 0xffff);
			if (d >= 106) return false;
			if (op == 0) S->s[d] = CsK(k);
			else if (op == 0x0f) S->s[d] = CsAdd(in, S->s[d], CsK(k));
			else if (op == 0x10) S->s[d] = CsMul(in, S->s[d], CsK(k), 1ull << 32);
			else return false;
			continue;
		}
		if (w >> 30 == 2) { // SOP2
			const uint32_t op = w >> 23 & 0x7f, d = w >> 16 & 0x7f, ea = w & 0xff, eb = w >> 8 & 0xff;
			if (ea == 255 || eb == 255) p++;
			const CsVal a = CsOp1(S, ea, lit), b = CsOp1(S, eb, lit);
			const bool kk = CsIsK(&a) && CsIsK(&b);
			if (d >= 107) return false;
			CsVal r = {0};
			switch (op) {
			case 0: case 2: r = CsAdd(in, a, b); break;
			case 1: case 3: if (kk) r = CsK(a.k - b.k); break;
			case 6: if (kk) r = (int32_t)a.k < (int32_t)b.k ? a : b; break;
			case 7: if (kk) r = a.k < b.k ? a : b; break;
			case 8: if (kk) r = (int32_t)a.k > (int32_t)b.k ? a : b; break;
			case 9: if (kk) r = a.k > b.k ? a : b; break;
			case 0x0e: r = CsAnd(in, a, b); break;
			case 0x10: if (kk) r = CsK(a.k | b.k); break;
			case 0x1e: r = CsShl(in, a, b); break;
			case 0x20: if (kk) r = CsK(a.k >> (b.k & 31)); break;
			case 0x26: r = CsMul(in, a, b, 1ull << 32); break;
			case 0x27: if (kk) r = CsK((b.k >> 16 & 0x7f) >= 32 ? a.k >> (b.k & 31) : a.k >> (b.k & 31) & ((1ull << (b.k >> 16 & 0x7f)) - 1)); break;
			case 0x2e: case 0x2f: case 0x30: case 0x31: r = CsAdd(in, CsShl(in, a, CsK(op - 0x2d)), b); break;
			default: return false;
			}
			S->s[d] = r;
			if (d < 107) S->saved[d] = 0;
			continue;
		}
		if (w >> 26 == 0x3d) { // SMEM
			const uint32_t op = w >> 18 & 0xff, d = w >> 6 & 0x7f, sb = (w & 0x3f) << 1;
			const uint32_t w1 = lit;
			p++;
			uint64_t off = (uint64_t)((int64_t)(int32_t)(w1 << 11) >> 11);
			const uint32_t so = w1 >> 25;
			if (so != 125) {
				const CsVal o = CsOp1(S, so, 0);
				if (!CsIsK(&o)) return false;
				off += o.k;
			}
			if (op > 12 || (op > 4 && op < 8)) return false;
			const uint32_t n = cnt[op & 7];
			if (d + n > 106) return false;
			uint32_t data[16] = {0};
			if (op < 8) {
				if (S->s[sb].t != CSV_TABLE || off + n * 4 > 4096) return false;
				memcpy(data, in->table + off, n * 4);
				for (uint32_t i = 0; i < n; i++) S->s[d + i] = CsK(data[i]), S->saved[d + i] = 0;
				if (!(off & 31)) S->s[d].slot = (uint8_t)(off / 32 + 1); // which descriptor this is
			} else {
				uint64_t base, size;
				uint32_t stride;
				if (!CsVsharp(S, sb, &base, &size, &stride)) return false;
				for (uint32_t i = 0; i < n; i++) // past the end: zero
					if (off + i * 4 + 4 <= size && !CsRead(in, base + off + i * 4, 4, &data[i])) return false;
				for (uint32_t i = 0; i < n; i++) S->s[d + i] = CsK(data[i]), S->saved[d + i] = 0;
			}
			continue;
		}
		if (w >> 26 == 0x38) { // MUBUF
			const uint32_t w1 = lit, op = w >> 18 & 0x7f, inst = w & 0xfff, vd = w1 >> 8 & 0xff, sb = (w1 >> 16 & 0x1f) << 2;
			p++;
			const uint32_t n = (op & 0xf) == 0xc ? 1 : (op & 0xf) == 0xd ? 2 : (op & 0xf) == 0xf ? 3 : 4;
			if ((op < 0x0c || op > 0x0f) && (op < 0x1c || op > 0x1f)) return false;
			if ((w >> 13 & 1) || (w >> 16 & 1) || (w1 >> 23 & 1) || sb >= 104 || vd + n > 256 || !S->s[sb].slot) return false; // idxen, lds, tfe
			CsVal o = CsOp1(S, w1 >> 24, 0);
			o = CsAdd(in, o, CsK(inst));
			if (w >> 12 & 1) o = CsAdd(in, o, S->v[w1 & 0xff]);
			if (o.t != CSV_LIN) return false;
			for (uint32_t i = 0; i < n; i++) {
				CsVal a = o;
				a.k += i * 4;
				if (op < 0x10) {
					a.t = CSV_LOAD, a.slot = S->s[sb].slot;
					S->v[vd + i] = a;
				} else {
					if (S->nst == 64) return false;
					S->st[S->nst++] = (CsStore){S->s[sb].slot, a, S->v[vd + i]};
				}
			}
			if (op >= 0x10) { // all stores under the same conditions
				if (S->nst > (int)n && S->saved[127] != S->exec) return false;
				S->saved[127] = S->exec;
			}
			continue;
		}
		uint32_t op, d, e0, e1 = 128, e2 = 128;
		bool     cmp = false;
		uint32_t sdst = 106;
		if (w >> 26 == 0x35) { // VOP3
			const uint32_t w1 = lit;
			p++;
			if ((w & 0xff00) || w1 >> 27) return false; // clamp, op_sel, abs, omod, neg
			op = w >> 16 & 0x3ff, d = w & 0xff, e0 = w1 & 0x1ff, e1 = w1 >> 9 & 0x1ff, e2 = w1 >> 18 & 0x1ff;
			const bool l = e0 == 255 || e1 == 255 || e2 == 255;
			const uint32_t vl = l && p < in->ndw ? in->code[p] : 0;
			if (l) p++;
			if (op < 0x100) cmp = true, sdst = d;
			const CsVal a = CsOp9(S, e0, vl), b = CsOp9(S, e1, vl), c = CsOp9(S, e2, vl);
			if (cmp) {
				if ((op & 0xf0) != 0x80 && (op & 0xf0) != 0xc0) return false;
				if ((op & 0xf) > 7 || sdst >= 107) return false;
				const uint16_t cn = CsCompare(S, op, a, b, op < 0xc0);
				S->s[sdst] = (CsVal){CSV_MASK, 0, cn, 0, {0}};
				S->saved[sdst] = 0;
				continue;
			}
			CsVal r = {0};
			switch (op) {
			case 0x346: r = CsAdd(in, CsShl(in, a, b), c); break;
			case 0x347: r = CsShl(in, CsAdd(in, a, b), c); break;
			case 0x36d: r = CsAdd(in, CsAdd(in, a, b), c); break;
			case 0x143: r = CsAdd(in, CsMul(in, a, b, 1u << 24), c); break;
			case 0x169: r = CsMul(in, a, b, 1ull << 32); break;
			case 0x100 + 0x25: r = CsAdd(in, a, b); break;
			case 0x100 + 0x1a: r = CsShl(in, b, a); break;
			case 0x100 + 0x1b: r = CsAnd(in, a, b); break;
			case 0x100 + 0x0b: r = CsMul(in, a, b, 1u << 24); break;
			case 0x180 + 1: r = a; break;
			default: return false;
			}
			S->v[d] = r;
			continue;
		}
		if (w >> 31) return false;
		if (w >> 25 == 0x3f) { // VOP1
			if ((w & 0x1ff) == 255) p++;
			if ((w >> 9 & 0xff) != 1) return false; // v_mov_b32
			S->v[w >> 17 & 0xff] = CsOp9(S, w & 0x1ff, lit);
			continue;
		}
		if (w >> 25 == 0x3e) { // VOPC
			op = w >> 17 & 0xff;
			if ((w & 0x1ff) == 255) p++;
			if ((w & 0x1ff) == 249 || (w & 0x1ff) == 250 || (w & 0x1ff) == 233) return false; // SDWA, DPP
			const uint32_t f = op & 0xf0;
			if ((f != 0x80 && f != 0xc0 && f != 0x90 && f != 0xd0) || (op & 0xf) > 7) return false;
			const uint16_t cn = CsCompare(S, op, CsOp9(S, w & 0x1ff, lit), S->v[w >> 9 & 0xff], f < 0xc0);
			if (f & 0x10) {
				if (!cn) return false;
				S->exec |= 1u << (cn - 1);
			} else S->s[106] = (CsVal){CSV_MASK, 0, cn, 0, {0}};
			continue;
		}
		op = w >> 25 & 0x3f, d = w >> 17 & 0xff, e0 = w & 0x1ff, e1 = w >> 9 & 0xff; // VOP2
		if (e0 == 255) p++;
		if (e0 == 249 || e0 == 250 || e0 == 233) return false;
		const CsVal a = CsOp9(S, e0, lit), b = S->v[e1];
		CsVal r = {0};
		switch (op) {
		case 0x25: r = CsAdd(in, a, b); break;
		case 0x1a: r = CsShl(in, b, a); break;
		case 0x1b: r = CsAnd(in, a, b); break;
		case 0x0b: r = CsMul(in, a, b, 1u << 24); break;
		default: return false;
		}
		S->v[d] = r;
	}
	return false;
}
static bool CsSameC(const CsVal* a, const CsVal* b) { return !memcmp(a->c, b->c, sizeof(a->c)); }

static bool CsScan(const CsScanIn* in, CsDoes* out) {
	memset(out, 0, sizeof(*out));
	static _Thread_local CsScanState S;
	memset(&S, 0, sizeof(S));
	S.in = in;
	if (!CsRun(&S) || !S.nst) return false;
	const int nst = S.nst;
	CsStore* const st = S.st;
	// One thread's dwords, in order, without holes; the last store to a place wins.
	for (int i = 1; i < nst; i++) {
		if (st[i].slot != st[0].slot || !CsSameC(&st[i].at, &st[0].at)) return false;
		const CsStore x = st[i];
		int k = i;
		for (; k > 0 && st[k - 1].at.k > x.at.k; k--) st[k] = st[k - 1];
		st[k] = x;
	}
	for (int i = 1; i < nst; i++)
		if (st[i].at.k != st[i - 1].at.k + 4) return false;
	const uint64_t W = (uint64_t)nst * 4;
	const bool copy = st[0].data.t == CSV_LOAD;
	for (int i = 0; i < nst; i++) {
		if (copy) {
			if (st[i].data.t != CSV_LOAD || st[i].data.slot != st[0].data.slot || !CsSameC(&st[i].data, &st[0].at) ||
			    st[i].data.k - st[0].data.k != (uint64_t)i * 4)
				return false;
		} else if (!CsIsK(&st[i].data)) return false;
	}
	// The threads follow each other without holes: 1, n0, n0*n1 ... times W in some order.
	const CsVal at = st[0].at;
	uint64_t span = W;
	uint32_t used = 0;
	for (int r = 0; r < 6; r++) {
		int best = -1;
		for (int i = 0; i < 6; i++)
			if (!(used >> i & 1) && CsCount(in, i) > 1 && (best < 0 || at.c[i] < at.c[best])) best = i;
		if (best < 0) break;
		used |= 1u << best;
		if (at.c[best] != span) return false;
		span *= CsCount(in, best);
	}
	for (int i = 0; i < S.ncond; i++) { // threads with idx < n: the first ones, as the offset grows with idx
		if (!(S.saved[127] >> i & 1)) continue;
		const CsCond* c = &S.cond[i];
		uint64_t m = 0;
		for (int k = 0; k < 6; k++) {
			if (CsCount(in, k) < 2) continue;
			if (!c->idx.c[k] || at.c[k] % c->idx.c[k] || (m && at.c[k] / c->idx.c[k] != m)) return false;
			m = at.c[k] / c->idx.c[k];
		}
		if (!m) m = W; // a single thread
		const uint64_t n = c->n > c->idx.k ? c->n - c->idx.k : 0, b = (n * m + W - 1) / W * W;
		if (n && m > (1ull << 40) / n) return false;
		if (b < span) span = b;
	}
	uint32_t w[4];
	memcpy(w, in->table + 32 * (st[0].slot - 1), 16);
	const uint32_t stride = w[1] >> 16 & 0x3fff;
	const uint64_t size = (stride ? (uint64_t)w[2] * stride : w[2]) & ~3ull;
	if (at.k >= size) return false;
	if (at.k + span > size) span = size - at.k;
	if (!span) return false;
	out->dst = (w[0] | (uint64_t)(w[1] & 0xffff) << 32) + at.k, out->size = span, out->dst_slot = st[0].slot - 1;
	if (copy) {
		memcpy(w, in->table + 32 * (st[0].data.slot - 1), 16);
		const uint32_t ss = w[1] >> 16 & 0x3fff;
		if (st[0].data.k + span > (ss ? (uint64_t)w[2] * ss : w[2])) return false; // reads past the end give zeros
		out->src = (w[0] | (uint64_t)(w[1] & 0xffff) << 32) + st[0].data.k, out->src_slot = st[0].data.slot - 1;
		out->kind = 2;
		return true;
	}
	int per = 1; // the period in dwords
	for (; per <= 4; per *= 2) {
		bool ok = !(nst % per);
		for (int i = per; i < nst && ok; i++) ok = st[i].data.k == st[i - per].data.k;
		if (ok) break;
	}
	if (per > 4) return false;
	for (int i = 0; i < 4; i++) out->pat[i] = (uint32_t)st[i % per].data.k;
	out->kind = 1;
	return true;
}
