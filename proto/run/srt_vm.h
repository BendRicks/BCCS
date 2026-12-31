// SRT walker as a small stack program, shared by ps4_shc (compile time) and ps4_run (every dispatch).
//
// shadPS4's FlattenExtendedUserdataPass finds every s_load that goes through a pointer in user data
// (a "shader resource table", possibly several levels deep) and JIT-compiles an x86 walker that copies
// the loaded dwords into a flat buffer: flat[0..15] = user data, flat[16..] = the walked dwords. The
// shader then reads only the flat buffer. Here the pass emits this program instead, so the walk is
// data that ps4_run can run against guest memory before each dispatch, with every read bounds-checked.
// Semantics follow the x86 walker exactly: pointers are masked to 48 bits, a pointer level is a stack,
// offsets are in dwords, and computed offsets wrap at 32 bits after the << 2.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum {
	SRT_PUSH_PTR = 1, // off_dw: cur = *(u64 *)(cur + off_dw*4) & 0xffffffffffff (old cur saved)
	SRT_PUSH_PTR_X,   // the same with off_dw popped from the value stack
	SRT_COPY,         // dst_dw, off_dw: flat[dst_dw] = *(u32 *)(cur + off_dw*4)
	SRT_COPY_X,       // dst_dw; off_dw popped from the value stack
	SRT_POP_PTR,      // back to the saved pointer
	SRT_V_FLAT,       // idx: push flat[idx] (user data register or an already walked dword)
	SRT_V_IMM,        // value
	SRT_V_ADD, SRT_V_SUB, SRT_V_MUL, SRT_V_SHL, SRT_V_SHR, SRT_V_AND, SRT_V_OR, SRT_V_XOR,
	SRT_V_UMIN, SRT_V_UMAX,
	SRT_V_NOT,
	SRT_V_BFE, // base, offset, count -> (base >> offset) & ((1 << count) - 1)
	SRT_OP_COUNT
};

// Guest memory access: return false if [addr, addr+bytes) is not readable.
typedef bool (*SrtReadFn)(void* ctx, uint64_t addr, uint32_t bytes, void* out);

typedef struct {
	uint32_t failed_reads; // reads outside readable memory; they give 0, as shadPS4's fault patch does
	const char* error;     // malformed program
} SrtResult;

static inline uint32_t SrtArgs(uint32_t op) {
	switch (op) {
	case SRT_PUSH_PTR: case SRT_COPY_X: case SRT_V_FLAT: case SRT_V_IMM: return 1;
	case SRT_COPY: return 2;
	default: return 0;
	}
}

// The root level is the user data itself (the x86 walker starts with rdi = user_data).
static inline SrtResult SrtRun(const uint32_t* prog, uint32_t n, const uint32_t ud[16], uint32_t* flat,
                               uint32_t flat_dw, SrtReadFn read, void* ctx) {
	SrtResult res = {0, 0};
	enum { PTR_DEPTH = 16, VAL_DEPTH = 32 };
	uint64_t ptr[PTR_DEPTH + 1];
	bool     root[PTR_DEPTH + 1];
	uint32_t val[VAL_DEPTH];
	int      np = 0, nv = 0;
	ptr[0]  = 0;
	root[0] = true;
#define SRT_FAIL(msg) do { res.error = msg; return res; } while (0)
#define SRT_POP(x) do { if (nv <= 0) SRT_FAIL("value stack underflow"); x = val[--nv]; } while (0)
#define SRT_PUSHV(x) do { if (nv >= VAL_DEPTH) SRT_FAIL("value stack overflow"); val[nv++] = (x); } while (0)
	for (uint32_t pc = 0; pc < n;) {
		const uint32_t op = prog[pc++];
		if (op == 0 || op >= SRT_OP_COUNT) SRT_FAIL("bad opcode");
		if (pc + SrtArgs(op) > n) SRT_FAIL("truncated instruction");
		uint32_t a, b, c;
		switch (op) {
		case SRT_PUSH_PTR:
		case SRT_PUSH_PTR_X: {
			uint64_t byte_off;
			if (op == SRT_PUSH_PTR) byte_off = (uint64_t)(int64_t)(int32_t)(prog[pc++] << 2);
			else { SRT_POP(a); byte_off = (uint32_t)(a << 2); }
			if (np >= PTR_DEPTH) SRT_FAIL("pointer stack overflow");
			uint64_t p = 0;
			if (root[np]) {
				if (byte_off > 56 || (byte_off & 3)) SRT_FAIL("root pointer outside user data");
				memcpy(&p, (const uint8_t*)ud + byte_off, 8);
			} else if (!read(ctx, ptr[np] + byte_off, 8, &p)) {
				p = 0;
				res.failed_reads++;
			}
			np++;
			ptr[np]  = p & 0xffffffffffffull;
			root[np] = false;
			break;
		}
		case SRT_COPY:
		case SRT_COPY_X: {
			const uint32_t dst = prog[pc++];
			uint64_t       byte_off;
			if (op == SRT_COPY) byte_off = (uint64_t)(int64_t)(int32_t)(prog[pc++] << 2);
			else { SRT_POP(a); byte_off = (uint32_t)(a << 2); }
			if (dst >= flat_dw) SRT_FAIL("copy outside the flat buffer");
			if (root[np]) SRT_FAIL("copy at the root level");
			uint32_t v = 0;
			if (!read(ctx, ptr[np] + byte_off, 4, &v)) {
				v = 0;
				res.failed_reads++;
			}
			flat[dst] = v;
			break;
		}
		case SRT_POP_PTR:
			if (np == 0) SRT_FAIL("pointer stack underflow");
			np--;
			break;
		case SRT_V_FLAT:
			a = prog[pc++];
			if (a >= flat_dw) SRT_FAIL("value read outside the flat buffer");
			SRT_PUSHV(flat[a]);
			break;
		case SRT_V_IMM: SRT_PUSHV(prog[pc++]); break;
		case SRT_V_NOT: SRT_POP(a); SRT_PUSHV(~a); break;
		case SRT_V_BFE:
			SRT_POP(c); SRT_POP(b); SRT_POP(a);
			SRT_PUSHV((a >> (b & 31)) & (c >= 32 ? ~0u : (1u << c) - 1u));
			break;
		default:
			SRT_POP(b); SRT_POP(a);
			switch (op) {
			case SRT_V_ADD: SRT_PUSHV(a + b); break;
			case SRT_V_SUB: SRT_PUSHV(a - b); break;
			case SRT_V_MUL: SRT_PUSHV(a * b); break;
			case SRT_V_SHL: SRT_PUSHV(a << (b & 31)); break;
			case SRT_V_SHR: SRT_PUSHV(a >> (b & 31)); break;
			case SRT_V_AND: SRT_PUSHV(a & b); break;
			case SRT_V_OR: SRT_PUSHV(a | b); break;
			case SRT_V_XOR: SRT_PUSHV(a ^ b); break;
			case SRT_V_UMIN: SRT_PUSHV(a < b ? a : b); break;
			case SRT_V_UMAX: SRT_PUSHV(a > b ? a : b); break;
			}
		}
	}
	if (np != 0 || nv != 0) SRT_FAIL("unbalanced program");
#undef SRT_FAIL
#undef SRT_POP
#undef SRT_PUSHV
	return res;
}

// Decoded form of the SRT program: operands are unpacked once per compiled stage instead of being read
// and bounds-checked at every dispatch. Semantics are identical to SrtRun.
typedef struct {
	uint32_t op, a, b;
} SrtOp;

static inline bool SrtDecode(const uint32_t* prog, uint32_t n, SrtOp* out, uint32_t* nout, const char** error) {
	uint32_t pc = 0, no = 0;
	while (pc < n) {
		const uint32_t op = prog[pc++];
		if (op == 0 || op >= SRT_OP_COUNT) {
			*error = "bad opcode";
			return false;
		}
		SrtOp o = {op, 0, 0};
		switch (op) {
		case SRT_PUSH_PTR:
		case SRT_COPY_X:
		case SRT_V_FLAT:
		case SRT_V_IMM:
			if (pc >= n) { *error = "truncated instruction"; return false; }
			o.a = prog[pc++];
			break;
		case SRT_COPY:
			if (pc + 1 >= n) { *error = "truncated instruction"; return false; }
			o.a = prog[pc++];
			o.b = prog[pc++];
			break;
		default:
			break;
		}
		if (no >= n) { *error = "bad opcode"; return false; }
		out[no++] = o;
	}
	*nout = no;
	return true;
}

static inline SrtResult SrtRunDecoded(const SrtOp* ops, uint32_t n, const uint32_t ud[16], uint32_t* flat,
                                      uint32_t flat_dw, SrtReadFn read, void* ctx) {
	SrtResult res = {0, 0};
	enum { PTR_DEPTH = 16, VAL_DEPTH = 32 };
	uint64_t ptr[PTR_DEPTH + 1];
	bool     root[PTR_DEPTH + 1];
	uint32_t val[VAL_DEPTH];
	int      np = 0, nv = 0;
	ptr[0]  = 0;
	root[0] = true;
#define SRT_FAIL(msg) do { res.error = msg; return res; } while (0)
#define SRT_POP(x) do { if (nv <= 0) SRT_FAIL("value stack underflow"); x = val[--nv]; } while (0)
#define SRT_PUSHV(x) do { if (nv >= VAL_DEPTH) SRT_FAIL("value stack overflow"); val[nv++] = (x); } while (0)
	for (uint32_t pc = 0; pc < n; pc++) {
		const SrtOp* io = &ops[pc];
		const uint32_t op = io->op;
		uint32_t a, b, c;
		switch (op) {
		case SRT_PUSH_PTR:
		case SRT_PUSH_PTR_X: {
			uint64_t byte_off;
			if (op == SRT_PUSH_PTR) byte_off = (uint64_t)(int64_t)(int32_t)(io->a << 2);
			else { SRT_POP(a); byte_off = (uint32_t)(a << 2); }
			if (np >= PTR_DEPTH) SRT_FAIL("pointer stack overflow");
			uint64_t p = 0;
			if (root[np]) {
				if (byte_off > 56 || (byte_off & 3)) SRT_FAIL("root pointer outside user data");
				memcpy(&p, (const uint8_t*)ud + byte_off, 8);
			} else if (!read(ctx, ptr[np] + byte_off, 8, &p)) {
				p = 0;
				res.failed_reads++;
			}
			np++;
			ptr[np]  = p & 0xffffffffffffull;
			root[np] = false;
			break;
		}
		case SRT_COPY:
		case SRT_COPY_X: {
			const uint32_t dst = io->a;
			uint64_t       byte_off;
			if (op == SRT_COPY) byte_off = (uint64_t)(int64_t)(int32_t)(io->b << 2);
			else { SRT_POP(a); byte_off = (uint32_t)(a << 2); }
			if (dst >= flat_dw) SRT_FAIL("copy outside the flat buffer");
			if (root[np]) SRT_FAIL("copy at the root level");
			uint32_t v = 0;
			if (!read(ctx, ptr[np] + byte_off, 4, &v)) {
				v = 0;
				res.failed_reads++;
			}
			flat[dst] = v;
			break;
		}
		case SRT_POP_PTR:
			if (np == 0) SRT_FAIL("pointer stack underflow");
			np--;
			break;
		case SRT_V_FLAT:
			a = io->a;
			if (a >= flat_dw) SRT_FAIL("value read outside the flat buffer");
			SRT_PUSHV(flat[a]);
			break;
		case SRT_V_IMM: SRT_PUSHV(io->a); break;
		case SRT_V_NOT: SRT_POP(a); SRT_PUSHV(~a); break;
		case SRT_V_BFE:
			SRT_POP(c); SRT_POP(b); SRT_POP(a);
			SRT_PUSHV((a >> (b & 31)) & (c >= 32 ? ~0u : (1u << c) - 1u));
			break;
		default:
			SRT_POP(b); SRT_POP(a);
			switch (op) {
			case SRT_V_ADD: SRT_PUSHV(a + b); break;
			case SRT_V_SUB: SRT_PUSHV(a - b); break;
			case SRT_V_MUL: SRT_PUSHV(a * b); break;
			case SRT_V_SHL: SRT_PUSHV(a << (b & 31)); break;
			case SRT_V_SHR: SRT_PUSHV(a >> (b & 31)); break;
			case SRT_V_AND: SRT_PUSHV(a & b); break;
			case SRT_V_OR: SRT_PUSHV(a | b); break;
			case SRT_V_XOR: SRT_PUSHV(a ^ b); break;
			case SRT_V_UMIN: SRT_PUSHV(a < b ? a : b); break;
			case SRT_V_UMAX: SRT_PUSHV(a > b ? a : b); break;
			}
		}
	}
	if (np != 0 || nv != 0) SRT_FAIL("unbalanced program");
#undef SRT_FAIL
#undef SRT_POP
#undef SRT_PUSHV
	return res;
}
