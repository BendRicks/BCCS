#!/usr/bin/env python3
"""isa_cases.py OUT_DIR: small console shaders, one per instruction, and what each has to give (computed here, by the public
instruction set description). Writes isa.s (every shader at its own 1 KB) and isa.txt (name, inputs, expected words, mask of the words
that count, threads). Run by isa_test.sh; the shaders run on the GPU through the whole chain in isa_test.c.

A shader gets eight input words in s[8:15] and v[8:15] and leaves four words per thread in v[16:19]."""
import struct
import sys

M = 0xffffffff
F = lambda x: struct.unpack("<I", struct.pack("<f", x))[0]
D = lambda x: struct.unpack("<II", struct.pack("<d", x))
Q = lambda x: (x & M, x >> 32 & M)
sx = lambda v, b: (v & (1 << b) - 1) - ((v & 1 << b - 1) << 1)
cases = []


def case(name, inputs, body, want, threads=1):
    """want: up to four words (None: does not matter), or a function of the thread giving them"""
    inputs = (list(inputs) + [0] * 8)[:8]
    cases.append((name, [x & M for x in inputs], body, want if callable(want) else (lambda t, w=want: w), threads))


def s2v(n=1, first=16):
    return "\n".join(f"v_mov_b32 v{16 + i}, s{first + i}" for i in range(n))


SCC = "s_cselect_b32 s20, 1, 0\nv_mov_b32 v18, s20\n"
A, B = 0xF0F01234, 0x0FF0CDEF
W = 0x89ABCDEF01234567

case("harness", [A, B], "v_mov_b32 v16, v8\nv_mov_b32 v17, s9", [A, B])
# Scalar
for v in (0, 1):
    case(f"s_cmov_b32 scc={v}", [A, B, v], f"s_mov_b32 s16, s8\ns_cmp_lg_u32 s10, 0\ns_cmov_b32 s16, s9\n{s2v()}", [B if v else A])
    case(f"s_cmov_b64 scc={v}", [A, B, v, 5, 6], f"s_mov_b64 s[16:17], s[8:9]\ns_cmp_lg_u32 s10, 0\ns_cmov_b64 s[16:17], s[12:13]\n{s2v(2)}", [6, 0] if v else [A, B])
for op, f in (("nor", lambda a, b: ~(a | b)), ("xnor", lambda a, b: ~(a ^ b)), ("orn2", lambda a, b: a | ~b)):
    for a, b in ((A, B), (M, 0) if op != "orn2" else (0, M)):
        case(f"s_{op}_b32 {a:x}", [a, b], f"s_{op}_b32 s16, s8, s9\n{SCC}{s2v()}", [f(a, b) & M, None, int(f(a, b) & M != 0)])
for v in (0x12345680, 0x0000907F):
    case(f"s_sext {v:x}", [v], f"s_sext_i32_i8 s16, s8\ns_sext_i32_i16 s17, s8\n{s2v(2)}", [sx(v, 8) & M, sx(v, 16) & M])
for off, w in ((0, 0), (4, 12), (30, 9), (60, 4), (0, 64), (40, 40)):
    r = W >> off & (1 << w) - 1
    s = sx((W - (1 << 64)) >> off, min(w, 64)) if w else 0
    if off + w >= 64:
        r, s = W >> off, (W - (1 << 64)) >> off
    case(f"s_bfe_u64 {off},{w}", [*Q(W), off | w << 16], f"s_bfe_u64 s[16:17], s[8:9], s10\n{SCC}{s2v(2)}", [*Q(r), int(r != 0)])
    case(f"s_bfe_i64 {off},{w}", [*Q(W), off | w << 16], f"s_bfe_i64 s[16:17], s[8:9], s10\n{SCC}{s2v(2)}", [*Q(s), int(s != 0)])
quads = lambda v, n: [int(v >> 4 * i & 15 != 0) for i in range(n)]
for v in (0x00100803, 0, 0x80000001):
    q = quads(v, 8)
    case(f"s_wqm_b32 {v:x}", [v], f"s_wqm_b32 s16, s8\n{SCC}{s2v()}", [sum(15 * b << 4 * i for i, b in enumerate(q)), None, int(v != 0)])
    case(f"s_quadmask_b32 {v:x}", [v], f"s_quadmask_b32 s16, s8\n{SCC}{s2v()}", [sum(b << i for i, b in enumerate(q)), None, int(v != 0)])
v = 0x1000020000300800
case("s_quadmask_b64", Q(v), f"s_quadmask_b64 s[16:17], s[8:9]\n{SCC}{s2v(2)}", [sum(b << i for i, b in enumerate(quads(v, 16))), 0, 1])
for v in (0, M, 0x0000FFFF, 1, 0x80000000, 0xFFFFFF00):
    ff0 = next((i for i in range(32) if not v >> i & 1), M)
    top = v >> 31
    fl = next((i for i in range(1, 32) if v >> 31 - i & 1 != top), M)
    case(f"s_ff0, s_flbit_i32, s_bcnt0 {v:x}", [v], f"s_ff0_i32_b32 s16, s8\ns_flbit_i32 s17, s8\ns_bcnt0_i32_b32 s18, s8\ns_cselect_b32 s19, 1, 0\n{s2v(4)}",
         [ff0, fl, 32 - bin(v).count("1"), int(v != M)])
for v in (0, (1 << 64) - 1, 0x00000000FFFFFFFF, 0xFFFFFFFFFFFF0000, W, 1 << 40):
    ff0 = next((i for i in range(64) if not v >> i & 1), M)
    fl = next((i for i in range(1, 64) if v >> 63 - i & 1 != v >> 63), M)
    case(f"the same, 64 bits {v:x}", Q(v), f"s_ff0_i32_b64 s16, s[8:9]\ns_flbit_i32_i64 s17, s[8:9]\ns_bcnt0_i32_b64 s18, s[8:9]\n{s2v(3)}", [ff0, fl, 64 - bin(v).count("1")])
case("s_brev_b64", Q(W), f"s_brev_b64 s[16:17], s[8:9]\n{s2v(2)}", Q(int(f"{W:064b}"[::-1], 2)))
case("s_setreg, s_dcache_inv: nothing", [7], f"s_setreg_b32 hwreg(1, 0, 4), s8\ns_dcache_inv\ns_mov_b32 s16, s8\n{s2v()}", [7])
# EXEC, 64 threads: the mask in s[8:9] against a mask of the threads below 40
LOW = (1 << 40) - 1
mask = 0x00FF00FF00FF00F0
full = (1 << 64) - 1
for op, f in (("and", lambda s, e: s & e), ("or", lambda s, e: s | e), ("xor", lambda s, e: s ^ e), ("andn2", lambda s, e: s & ~e), ("orn2", lambda s, e: s | ~e),
              ("nand", lambda s, e: ~(s & e)), ("nor", lambda s, e: ~(s | e)), ("xnor", lambda s, e: ~(s ^ e))):
    r = f(mask, LOW)
    body = f"""v_mov_b32 v16, 1
v_mov_b32 v17, 2
s_mov_b64 s[24:25], exec
v_cmp_gt_u32 vcc, 40, v0
s_and_saveexec_b64 s[26:27], vcc
v_mov_b32 v16, 3
s_{op}_saveexec_b64 s[28:29], s[8:9]
v_mov_b32 v17, 4
s_mov_b64 exec, s[24:25]
v_mov_b32 v18, s28
v_mov_b32 v19, s29"""
    case(f"s_{op}_saveexec_b64", Q(mask), body, lambda t, r=r: [3 if t < 40 else 1, 4 if r >> t & 1 else 2, *Q(LOW)], 64)
for op, f in (("and", lambda e, s: e & s), ("xor", lambda e, s: e ^ s), ("andn2", lambda e, s: e & ~s), ("nor", lambda e, s: ~(e | s))):
    r = f(LOW, mask)
    body = f"""v_mov_b32 v16, 1
s_mov_b64 s[24:25], exec
v_cmp_gt_u32 vcc, 40, v0
s_and_saveexec_b64 s[26:27], vcc
v_mov_b32 v17, 3
s_{op}_b64 exec, exec, s[8:9]
v_mov_b32 v16, 4
s_mov_b64 exec, s[24:25]"""
    case(f"s_{op}_b64 exec", Q(mask), body, lambda t, r=r: [4 if r >> t & 1 else 1], 64)
for second in ("s_and_saveexec_b64 s[28:29], s[8:9]", "v_cmpx_gt_u32 vcc, 8, v0", "s_and_b64 exec, exec, s[8:9]"):
    r = lambda t, c="cmpx" in second: t < 40 and (t < 8 if c else mask >> t & 1)
    body = f"v_mov_b32 v16, 1\nv_mov_b32 v17, 1\ns_mov_b64 s[24:25], exec\nv_cmpx_gt_u32 vcc, 40, v0\nv_mov_b32 v16, 2\n{second}\nv_mov_b32 v17, 2\ns_mov_b64 exec, s[24:25]\nv_add_i32 v18, vcc, 7, v16"
    case(f"narrowed twice: {second.split()[0]}", Q(mask), body, lambda t, r=r: [2 if t < 40 else 1, 2 if r(t) else 1, 9 if t < 40 else 8], 64)
# Compares: every test of a type in one shader per pair of values, a bit per test
inf, nan = float("inf"), float("nan")
FT = ["f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq", "nlt", "tru"]


def fcmp(a, b):
    un = a != a or b != b
    r = [False, a < b, a == b, a <= b, a > b, not un and a != b, a >= b, not un, un]
    return r + [not r[6], not r[5], not r[4], not r[3], not r[2], not r[1], True]


def compares(name, prefix, ty, tests, inputs, bits, wide, skip=()):
    regs = ("v[8:9]", "v[10:11]") if wide else ("v8", "v9")
    body = "v_mov_b32 v16, 0\nv_mov_b32 v17, 0\nv_mov_b32 v18, 0\n"
    for i, t in enumerate(tests):
        body += f"{prefix}_{t}_{ty} vcc, {regs[0]}, {regs[1]}\nv_cndmask_b32 v20, 0, 1, vcc\nv_lshlrev_b32 v20, {i}, v20\nv_or_b32 v16, v16, v20\n".replace("v_cndmask_b32 v20, 0, 1, vcc", "v_cndmask_b32_e64 v20, 0, 1, vcc")
    case(name, inputs, body, [sum(int(b) << i for i, b in enumerate(bits))])


for a, b in ((1.0, 2.0), (2.0, 2.0), (3.0, -2.0), (nan, 1.0), (1.0, nan), (0.0, -0.0), (inf, inf)):
    compares(f"v_cmp f32 {a} {b}", "v_cmp", "f32", FT, [F(a), F(b)], fcmp(a, b), False)
    compares(f"v_cmps f32 {a} {b}", "v_cmps", "f32", FT, [F(a), F(b)], fcmp(a, b), False)
    compares(f"v_cmp f64 {a} {b}", "v_cmp", "f64", FT, [*D(a), *D(b)], fcmp(a, b), True)
IT = ["f", "lt", "eq", "le", "gt", "ne", "ge", "t"]
icmp = lambda a, b: [False, a < b, a == b, a <= b, a > b, a != b, a >= b, True]
for a, b in ((1, 2), (5, 5), (-1, 3), (1 << 40, 7), (-(1 << 35), 1 << 34)):
    for ty in ("i32", "u32", "i64", "u64"):
        n = int(ty[1:])
        x, y = (sx(a, n), sx(b, n)) if ty[0] == "i" else (a % (1 << n), b % (1 << n))
        compares(f"v_cmp {ty} {a} {b}", "v_cmp", ty, IT, [*Q(a), *Q(b)] if n == 64 else [a, b], icmp(x, y), n == 64)
for t in ("lt", "nlt", "u", "t" if False else "tru"):
    a = lambda i: float(i)
    body = f"v_cvt_f32_u32 v20, v0\nv_mov_b32 v16, 1\ns_mov_b64 s[24:25], exec\nv_cmpx_{t}_f32 vcc, v20, v8\nv_mov_b32 v16, 2\ns_mov_b64 exec, s[24:25]\nv_mov_b32 v17, vcc_lo\nv_mov_b32 v18, vcc_hi"
    r = [fcmp(float(i), 17.0)[FT.index(t)] for i in range(64)]
    m = sum(int(b) << i for i, b in enumerate(r))
    case(f"v_cmpx_{t}_f32", [F(17.0)], body, lambda i, r=r, m=m: [2 if r[i] else 1, *Q(m)], 64)
body = "v_mov_b32 v20, v0\nv_mov_b32 v21, 1\nv_mov_b32 v16, 1\ns_mov_b64 s[24:25], exec\nv_cmpx_ge_u64 vcc, v[20:21], v[8:9]\nv_mov_b32 v16, 2\ns_mov_b64 exec, s[24:25]"
case("v_cmpx_ge_u64", [20, 1], body, lambda i: [2 if i >= 20 else 1], 64)
# Classes: one value against each single class and some mixtures
vals32 = [0x7f800001, 0x7fc00000, 0xff800000, 0xbf800000, 0x80000001, 0x80000000, 0, 1, 0x3f800000, 0x7f800000]
vals64 = [(1, 0x7ff00000), (0, 0x7ff80000), (0, 0xfff00000), (3, 0xbff00000), (1, 0x80000000), (0, 0x80000000), (0, 0), (1, 0), (0, 0x3ff00000), (0, 0x7ff00000)]
masks = [1 << i for i in range(10)] + [0x003, 0x204, 0x207, 0x1f8, 0x060, 0x03c, 0x3c0, 0x3ff, 0x108, 0x090]
for k in range(10):
    for ty, inp in (("f32", [vals32[k]]), ("f64", list(vals64[k]))):
        reg = "v[8:9]" if ty == "f64" else "v8"
        body = "v_mov_b32 v16, 0\nv_mov_b32 v17, 0\n"
        for i, m in enumerate(masks):
            body += f"v_mov_b32 v21, {m}\nv_cmp_class_{ty} vcc, {reg}, v21\nv_cndmask_b32_e64 v20, 0, 1, vcc\nv_lshlrev_b32 v20, {i}, v20\nv_or_b32 v16, v16, v20\n"
        # the mask known only when the shader runs
        body += f"v_cmp_class_{ty} vcc, {reg}, v12\nv_cndmask_b32_e64 v17, 0, 1, vcc"
        case(f"v_cmp_class_{ty} class {k}", (inp + [0] * 4)[:4] + [0x155], body, [sum(int(m >> k & 1) << i for i, m in enumerate(masks)), 0x155 >> k & 1])
# Doubles
for x, e in ((1.5, 10), (-3.25, -1000), (1.0, -1030), (1.0, 1023)):
    r = x * 2.0 ** e
    if e != -1030: # a denormal result depends on the mode
        case(f"v_ldexp_f64 {x} {e}", [*D(x), e], "v_ldexp_f64 v[16:17], v[8:9], v10", D(r))
for x in (4.0, 2.25, 0.0, 1e200):
    case(f"v_sqrt_f64 {x}", D(x), "v_sqrt_f64 v[16:17], v[8:9]\nv_ceil_f64 v[18:19], v[8:9]", [("d", x ** .5), None, *D(x if x == int(x) else float(int(x) + 1))])
case("v_rsq_f64, v_rcp_clamp_f64", [*D(4.0), *D(0.0)], "v_rsq_f64 v[16:17], v[8:9]\nv_rcp_clamp_f64 v[18:19], v[10:11]", [("d", .5), None, *D(1.7976931348623157e308)])
for x in (2.5, 3.5, -2.5, -7.7):
    case(f"v_rndne_f64, v_ceil_f64 {x}", D(x), "v_rndne_f64 v[16:17], v[8:9]\nv_ceil_f64 v[18:19], v[8:9]", [*D(float(round(x))), *D(-float(int(-x)) if x < 0 else float(int(x) + 1))])
for x, r in ((3e9, 3000000000), (-5.0, 0), (1e12, M), (7.9, 7)):
    case(f"v_cvt_u32_f64 {x}", D(x), "v_cvt_u32_f64 v16, v[8:9]", [r])
for a, b in ((1.0, 3.0), (7.0, -2.0), (1.0, 0.0), (0.0, 0.0), (1e30, 1e-30)):
    q = a / b if b else (nan if a == 0 else inf)
    q = q if q != q or abs(q) < 3.4e38 else inf
    body = """v_div_scale_f32 v20, vcc, v9, v9, v8
v_div_scale_f32 v21, vcc, v8, v9, v8
v_rcp_f32 v22, v20
v_mul_f32 v23, v21, v22
v_div_fmas_f32 v24, v20, v22, v23
v_div_fixup_f32 v16, v24, v9, v8"""
    case(f"v_div_* f32 {a}/{b}", [F(a), F(b)], body, [("f", q)])
case("v_div_* f64", [*D(10.0), *D(4.0)], """v_div_scale_f64 v[20:21], vcc, v[10:11], v[10:11], v[8:9]
v_rcp_f64 v[22:23], v[20:21]
v_div_fmas_f64 v[24:25], v[20:21], v[22:23], v[20:21]
v_div_fixup_f64 v[16:17], v[24:25], v[10:11], v[8:9]""", [("d", 2.5), None])
top = 3.4028234663852886e38
for a, b, c, r in ((3.0, 2.0, 1.0, 6.0), (3.0, 2.0, 0.0, -top), (3.0, -inf, 1.0, -top), (0.0, inf, 1.0, 0.0), (3.0, 2.0, nan, -top)):
    case(f"v_mullit_f32 {a} {b} {c}", [F(a), F(b), F(c)], "v_mullit_f32 v16, v8, v9, v10", [("f", r)])
case("v_log/exp_legacy_f32", [F(8.0), F(5.0)], ".long 0x7e208b08\n.long 0x7e228d09", [("f", 3.0), ("f", 32.0)])
# Bytes and 24 bits
by = lambda v: [v >> 8 * i & 255 for i in range(4)]
X, Y, C = 0x10FF0380, 0x2000FF7F, 0x01000100
sad = sum(abs(p - q) for p, q in zip(by(X), by(Y)))
msad = sum(abs(p - q) for p, q in zip(by(X), by(Y)) if q)
sad16 = sum(abs((X >> s & 0xffff) - (Y >> s & 0xffff)) for s in (0, 16))
def quad(x, y, masked):
    return [sum(abs((x >> 8 * (i + k) & 255) - (y >> 8 * k & 255)) for k in range(4) if not masked or y >> 8 * k & 255) for i in range(4)]


pack = lambda v: [v[0] & 0xffff | (v[1] & 0xffff) << 16, v[2] & 0xffff | (v[3] & 0xffff) << 16]
for y in (Y, 0x00FF0080):
    old = [0x0010FFF0, 0x12340001]
    halves = [old[0] & 0xffff, old[0] >> 16, old[1] & 0xffff, old[1] >> 16]
    both = [pack([p + q for p, q in zip(quad(W, y, m), halves)]) for m in (0, 1)]
    case(f"v_qsad_pk_u16_u8, v_mqsad_pk_u16_u8 {y:x}", [*Q(W), y, 0, *old], "v_qsad_pk_u16_u8 v[16:17], v[8:9], v10, v[12:13]\nv_mqsad_pk_u16_u8 v[18:19], v[8:9], v10, v[12:13]", both[0] + both[1])
    case(f"v_mqsad_u32_u8 {y:x}", [*Q(W), y, 0, 1, 2, M, 4], "v_mqsad_u32_u8 v[16:19], v[8:9], v10, v[12:15]", [(p + q) & M for p, q in zip(quad(W, y, 1), [1, 2, M, 4])])
case("v_sad_u8, _hi_u8, _u16, v_msad_u8", [X, Y, 1000], "v_sad_u8 v16, v8, v9, v10\nv_sad_hi_u8 v17, v8, v9, v10\nv_sad_u16 v18, v8, v9, v10\nv_msad_u8 v19, v8, v9, v10",
     [sad + 1000, (sad << 16) + 1000, sad16 + 1000, msad + 1000])
case("v_lerp_u8", [X, Y, C], "v_lerp_u8 v16, v8, v9, v10", [sum((p + q + (c & 1) >> 1) << 8 * i for i, (p, q, c) in enumerate(zip(by(X), by(Y), by(C))))])
a, b = 0xABCDEF12, 0x12F45678
case("v_mul_hi_i32_i24, _u32_u24", [a, b], "v_mul_hi_i32_i24 v16, v8, v9\nv_mul_hi_u32_u24 v17, v8, v9",
     [sx(a, 24) * sx(b, 24) >> 32 & M, (a & 0xffffff) * (b & 0xffffff) >> 32])
for x, y, z in ((-5, 7, 100), (0x7fffffff, 0x7fffffff, (1 << 63) - 1), (-0x80000000, 0x7fffffff, -(1 << 63))):
    r = x * y + z
    case(f"v_mad_i64_i32 {x} {y}", [x, y, *Q(z)], "v_mad_i64_i32 v[16:17], s[24:25], v8, v9, v[10:11]\nv_cndmask_b32_e64 v18, 0, 1, s[24:25]", [*Q(r), int(not -(1 << 63) <= r < 1 << 63)])
for x, y, z in ((5, 7, 100), (M, M, (1 << 64) - 1)):
    r = x * y + z
    case(f"v_mad_u64_u32 {x} {y}", [x, y, *Q(z)], "s_mov_b64 vcc, 0\nv_mad_u64_u32 v[16:17], s[24:25], v8, v9, v[10:11]\nv_cndmask_b32_e64 v18, 0, 1, s[24:25]\nv_cndmask_b32_e64 v19, 0, 1, vcc",
         [*Q(r), r >> 64, 0])
case("v_cvt_pkaccum_u8_f32", [F(200.6), F(300.0), F(-4.0), 2], "v_mov_b32 v16, 0x11223344\nv_cvt_pkaccum_u8_f32 v16, v8, 0\nv_cvt_pkaccum_u8_f32 v16, v9, v11\nv_cvt_pkaccum_u8_f32 v16, v10, 3", [0x00FF33C9])
# Shared memory, one thread. Words at 16 and 20 hold inputs 0 and 1 first; v10.. are the operands.
PRE = "s_mov_b32 m0, -1\nv_mov_b32 v20, 16\nds_write2_b32 v20, v8, v9 offset0:0 offset1:1\nv_mov_b32 v16, 77\n"
POST = "\nds_read2_b32 v[18:19], v20 offset0:0 offset1:1"
s32 = lambda v: sx(v, 32)
for op, f in (("min_rtn_i32", lambda m, d: min(s32(m), s32(d))), ("max_rtn_i32", lambda m, d: max(s32(m), s32(d))), ("rsub_rtn_u32", lambda m, d: d - m),
              ("inc_rtn_u32", lambda m, d: m + 1), ("dec_rtn_u32", lambda m, d: m - 1), ("wrxchg_rtn_b32", lambda m, d: d)):
    for m, d in ((0xFFFFFFF0, 0xFFFFFFFF), (5, 0xFFFFFFFF)) if op[:3] in ("inc", "dec") else ((0xFFFFFFF0, 5), (5, 0xFFFFFFF0)):
        if op.startswith("inc") and m == 0xFFFFFFFF:
            continue
        case(f"ds_{op} {m:x}", [m, 9, d], PRE + f"ds_{op} v16, v20, v10" + POST, [m, None, f(m, d) & M, 9])
case("ds_min_f32, ds_max_f32 return nothing", [F(5.0), F(1.0), F(2.0)], PRE + "v_mov_b32 v0, 123\nds_min_f32 v20, v10\nds_max_f32 v20, v10 offset:4\nv_mov_b32 v17, v0" + POST, [77, 123, F(2.0), F(2.0)])
case("ds_min/max_rtn_f32", [F(5.0), F(1.0), F(2.0)], PRE + "ds_min_rtn_f32 v16, v20, v10\nds_max_rtn_f32 v17, v20, v10 offset:4" + POST, [F(5.0), F(1.0), F(2.0), F(2.0)])
case("ds_rsub_u32", [5, 9, 30], PRE + "ds_rsub_u32 v20, v10" + POST, [77, None, 25, 9])
case("ds_mskor", [0x12345678, 0x11111111, 0x0000FF00, 0x0000AB00], PRE + "ds_mskor_b32 v20, v10, v11\nds_mskor_rtn_b32 v17, v20, v10, v11 offset:4" + POST, [77, 0x11111111, 0x1234AB78, 0x1111AB11])
case("ds_wrxchg2_rtn_b32", [1, 2, 3, 4], PRE + "ds_wrxchg2_rtn_b32 v[16:17], v20, v10, v11 offset0:0 offset1:1" + POST, [1, 2, 3, 4])
case("ds_wrxchg_rtn_b64", [1, 2, 3, 4], PRE + "ds_wrxchg_rtn_b64 v[16:17], v20, v[10:11]" + POST, [1, 2, 3, 4])
case("ds_cmpst_rtn_f32", [F(1.0), 2, F(1.0), 44], PRE + "ds_cmpst_rtn_f32 v16, v20, v10, v11\nds_cmpst_f32 v20, v10, v11 offset:4" + POST, [F(1.0), None, 44, 2])
case("ds_read_i8/u8/i16", [0x80FF7F01, 0x8001], PRE + "ds_read_i8 v16, v20 offset:2\nds_read_u8 v17, v20 offset:3\nds_read_i16 v18, v20 offset:4\nds_read_i8 v19, v20 offset:1", [M, 0x80, 0xFFFF8001, 0x7F])
case("ds_write_b8", [0x11223344, 0x55667788, 0xABCD, 0x1EF], PRE + "ds_write_b8 v20, v10 offset:1\nds_write_b8 v20, v11 offset:7" + POST, [77, None, 0x1122CD44, 0xEF667788])
case("ds_write_b128, ds_read_b96", [1, 2, 3, 4, 5, 6], PRE + "ds_write_b128 v20, v[10:13] offset:16\nds_read_b96 v[16:18], v20 offset:20\nds_nop", [4, 5, 6])
U, V = 0xFFFFFFFF00000005, 0x0000000100000003
s64 = lambda v: sx(v, 64)
for op, f in (("add_rtn_u64", lambda m, d: m + d), ("sub_rtn_u64", lambda m, d: m - d), ("min_rtn_i64", lambda m, d: min(s64(m), s64(d))), ("max_rtn_i64", lambda m, d: max(s64(m), s64(d))),
              ("min_rtn_u64", min), ("max_rtn_u64", max), ("and_rtn_b64", lambda m, d: m & d), ("or_rtn_b64", lambda m, d: m | d), ("xor_rtn_b64", lambda m, d: m ^ d),
              ("inc_rtn_u64", lambda m, d: m + 1), ("dec_rtn_u64", lambda m, d: m - 1)):
    d = V if op[:3] not in ("inc", "dec") else (1 << 64) - 1
    case(f"ds_{op}", [*Q(U), *Q(d)], PRE + f"ds_{op} v[16:17], v20, v[10:11]" + POST, [*Q(U), *Q(f(U, d))])
for op, f in (("sub_u64", lambda m, d: m - d), ("min_i64", lambda m, d: min(s64(m), s64(d))), ("max_u64", max), ("or_b64", lambda m, d: m | d)):
    case(f"ds_{op}", [*Q(U), *Q(V)], PRE + f"ds_{op} v20, v[10:11]" + POST, [77, None, *Q(f(U, V))])
# Buffer atomics: words 0.. of the scratch buffer s[4:7] hold the inputs; the result is read back with glc.
BPRE = "buffer_store_dwordx2 v[8:9], off, s[4:7], 0 offset:64\ns_waitcnt vmcnt(0) & expcnt(0)\nv_mov_b32 v16, v10\nv_mov_b32 v17, v11\nv_mov_b32 v18, v12\nv_mov_b32 v19, v13\n"
BPOST = "\ns_waitcnt vmcnt(0) & expcnt(0)\nbuffer_load_dwordx2 v[18:19], off, s[4:7], 0 offset:64 glc\ns_waitcnt vmcnt(0)"
case("buffer_atomic_sub", [50, 9, 8], BPRE + "buffer_atomic_sub v16, off, s[4:7], 0 offset:64 glc" + BPOST, [50, 0, 42, 9])
for op, f in (("add", lambda m, d: m + d), ("sub", lambda m, d: m - d), ("and", lambda m, d: m & d), ("or", lambda m, d: m | d), ("xor", lambda m, d: m ^ d),
              ("swap", lambda m, d: d), ("umax", max), ("smin", lambda m, d: min(s64(m), s64(d)))):
    case(f"buffer_atomic_{op}_x2", [*Q(U), *Q(V)], BPRE + f"buffer_atomic_{op}_x2 v[16:17], off, s[4:7], 0 offset:64 glc" + BPOST, [*Q(U), *Q(f(U, V))])
for c in (U, V):
    case(f"buffer_atomic_cmpswap_x2 {c:x}", [*Q(U), *Q(V), *Q(c)], BPRE + "buffer_atomic_cmpswap_x2 v[16:19], off, s[4:7], 0 offset:64 glc" + BPOST, [*Q(U), *Q(V if c == U else U)])

# Eight groups of 8 in a row, from group 3 on: what was not run stays 0xeeeeeeee.
case("dispatch from group 3 to 8", [7], "s_lshl_b32 s20, s16, 3\nv_add_i32 v31, vcc, s20, v0\nv_mov_b32 v16, s16\nv_mov_b32 v17, v0".replace("s16", "s28"),
     lambda t: [t // 8, t % 8, 0, 0] if t >= 24 else [0xeeeeeeee] * 4, 64)
# Pictures. inputs: S# with a depth comparison "reference <= texel" in s[36:39] and T# in s[40:47], both from the test's memory; the
# picture is 4 x 4, one float per texel: x + 10 y, its second level 2 x 2 with 100 + x + 10 y. Point sampling.
TPRE = "s_load_dwordx4 s[36:39], s[0:1], 16\ns_load_dwordx8 s[40:47], s[0:1], 24\ns_waitcnt lgkmcnt(0)\nv_mov_b32 v20, v8\nv_mov_b32 v21, v9\nv_mov_b32 v22, v10\nv_mov_b32 v23, v11\nv_mov_b32 v24, v12\nv_mov_b32 v25, v13\nv_mov_b32 v26, v14\nv_mov_b32 v27, v15\n"
ST = ", s[40:47], s[36:39]"
u = lambda x: F((x + .5) / 4) # the middle of texel x
off = lambda x, y: x & 63 | (y & 63) << 8
small, coarse = F(1e-4), F(0.5)


def tex(op, address, want, dmask=1):
    n = len(address)
    regs = n if n <= 4 else 8
    case("image_" + op, address, TPRE + f"image_{op} {'v16' if 'gather4' not in op else 'v[16:19]'}, v[20:{19 + regs}]{ST} dmask:{dmask}", [("f", float(w)) for w in want])


tex("sample_l", [u(1), u(2), F(0.0), 0], [21])
tex("sample_l", [u(1), u(2), F(1.0), 0], [110])
tex("sample_l_o", [off(1, -1), u(1), u(2), F(0.0)], [12])
tex("sample_lz_o", [off(2, 1), u(1), u(2), 0], [33])
tex("sample_d", [small, 0, 0, small, u(3), u(1)], [13])
tex("sample_d", [coarse, 0, 0, coarse, u(3), u(1)], [101])
tex("sample_d_o", [off(-1, 1), small, 0, 0, small, u(3), u(1)], [22])
tex("sample_d_cl", [small, 0, 0, small, u(3), u(1), F(1.0)], [101])
tex("sample_d_cl_o", [off(0, 1), small, 0, 0, small, u(3), u(1), F(1.0)], [111])
tex("sample_cd", [small, 0, 0, small, u(3), u(1)], [13])
tex("sample_cd_cl", [small, 0, 0, small, u(3), u(1), F(1.0)], [101])
tex("sample_cd_o", [off(-1, 1), small, 0, 0, small, u(3), u(1)], [22])
for ref in (20.5, 21.5):
    tex("sample_c_l", [F(ref), u(1), u(2), F(0.0)], [ref <= 21])
    tex("sample_c_l_o", [off(1, 0), F(ref + 1), u(1), u(2), F(0.0)], [ref <= 21])
    tex("sample_c_lz_o", [off(1, 0), F(ref + 1), u(1), u(2)], [ref <= 21])
    tex("sample_c_d", [F(ref), small, 0, 0, small, u(1), u(2)], [ref <= 21])
    tex("sample_c_d_o", [off(1, 0), F(ref + 1), small, 0, 0, small, u(1), u(2)], [ref <= 21])
    tex("sample_c_d_cl", [F(ref + 89), small, 0, 0, small, u(1), u(2), F(1.0)], [ref <= 21])
    tex("sample_c_cd", [F(ref), small, 0, 0, small, u(1), u(2)], [ref <= 21])
# In a compute shader there are no derivatives: the finest level, moved by bias and clamp.
tex("sample_cl", [u(1), u(2), F(1.0), 0], [110])
tex("sample_c_cl", [F(109.5), u(1), u(2), F(1.0)], [1])
tex("sample_c_b", [F(0.0), F(20.5), u(1), u(2)], [1])
tex("sample_c_b_o", [off(1, 0), F(0.0), F(22.5), u(1), u(2)], [0])
g = F(0.5) # between texels 1 and 2: counter-clockwise from the lower left
tex("gather4_l", [g, g, F(0.0), 0], [21, 22, 12, 11])
tex("gather4_l_o", [off(1, 1), g, g, F(0.0)], [32, 33, 23, 22])
tex("gather4_b", [F(0.0), g, g, 0], [21, 22, 12, 11])
tex("gather4_b_o", [off(1, 1), F(0.0), g, g], [32, 33, 23, 22])
tex("gather4_cl", [g, g, F(0.0), 0], [21, 22, 12, 11])
tex("gather4_c_l", [F(12.0), g, g, F(0.0)], [1, 1, 1, 0])
tex("gather4_c_l_o", [off(1, 1), F(23.0), g, g, F(0.0)], [1, 1, 1, 0])
tex("gather4_c_b", [F(0.0), F(12.0), g, g], [1, 1, 1, 0])

# A scalar register by a computed number: s[8:15] hold the inputs, the number itself is an input too.
row = [0x100 + i for i in range(7)]
for k in (0, 1, 3, 6):
    case(f"s_movrels_b32 {k}", row + [k], f"s_mov_b32 m0, s15\ns_movrels_b32 s16, s8\n{s2v()}", [row[k]])
    case(f"s_movreld_b32 {k}", row + [k], "".join(f"s_mov_b32 s{16 + i}, {i}\n" for i in range(8)) + f"s_mov_b32 m0, s15\ns_movreld_b32 s16, s9\n{s2v(4)}",
         [row[1] if i == k else i for i in range(4)])
for k in (0, 2, 4):
    case(f"s_movrels_b64 {k}", row + [k], f"s_mov_b32 m0, s15\ns_movrels_b64 s[16:17], s[8:9]\n{s2v(2)}", row[k:k + 2])
    case(f"s_movreld_b64 {k}", row + [k], "".join(f"s_mov_b32 s{16 + i}, {i}\n" for i in range(8)) + f"s_mov_b32 m0, s15\ns_movreld_b64 s[16:17], s[10:11]\n{s2v(4)}",
         [row[2 + i - k] if k <= i < k + 2 else i for i in range(4)])

# Half of EXEC as the result of an instruction of 32 bits: the other half stays, and what follows runs under the new mask.
for half, first in (("lo", 0), ("hi", 32)):
    body = f"v_mov_b32 v16, 1\nv_mov_b32 v17, 1\ns_mov_b64 s[24:25], exec\ns_mov_b32 exec_{half}, s8\nv_mov_b32 v16, 2\ns_mov_b64 exec, s[24:25]\nv_add_i32 v17, vcc, 1, v17"
    case(f"s_mov_b32 exec_{half}", [0xA5F00F3C], body, lambda t, f=first: [2 if not f <= t < f + 32 or 0xA5F00F3C >> (t - f) & 1 else 1, 2], 64)
    body = f"v_mov_b32 v16, 1\ns_mov_b64 s[24:25], exec\ns_and_b32 exec_{half}, exec_{half}, s8\nv_mov_b32 v16, 2\ns_mov_b32 exec_lo, s24\ns_mov_b32 exec_hi, s25\nv_add_i32 v17, vcc, 7, v16"
    case(f"s_and_b32 exec_{half}, put back by halves", [0xA5F00F3C], body, lambda t, f=first: (lambda r: [r, r + 7])(2 if not f <= t < f + 32 or 0xA5F00F3C >> (t - f) & 1 else 1), 64)
case("exec_lo and exec_hi hold numbers", [0x1234567, 0x89ABCDEF], "s_mov_b64 s[24:25], exec\ns_mov_b32 exec_lo, s8\ns_mov_b32 exec_hi, s9\ns_mov_b32 s26, exec_lo\ns_add_u32 s27, exec_hi, 1\ns_mov_b64 exec, s[24:25]\nv_mov_b32 v16, s26\nv_mov_b32 v17, s27", [0x1234567, 0x89ABCDF0], 64)

# Scratch memory: V# in s[32:35], the wave's offset in s36, both as the hardware and the console's library leave them.
ST0 = lambda n, v, off: f"buffer_store_dword{n} {v}, off, s[32:35], s36 offset:{off}\n"
LD0 = lambda n, v, off: f"buffer_load_dword{n} {v}, off, s[32:35], s36 offset:{off}\n"
case("scratch: put away and taken back", [A, B, 3, 4], "v_add_i32 v21, vcc, v8, v31\n" + ST0("", "v21", 0) + ST0("x2", "v[9:10]", 4) + "v_mov_b32 v21, 0\ns_waitcnt 0\n" +
     LD0("", "v16", 0) + LD0("x2", "v[17:18]", 4) + "s_waitcnt 0", lambda t: [A + t, B, 3], 64)
case("scratch: four at once, one over", [1, 2, 3, 4, 5], ST0("x4", "v[8:11]", 16) + ST0("", "v12", 20) + LD0("x4", "v[16:19]", 16) + "s_waitcnt 0", [1, 5, 3, 4])
loop = "".join(f"v_mov_b32 v21, {10 * i}\n" + ST0("", "v21", 4 * i) for i in range(16))
case("scratch: by a computed index", [0], loop + "v_and_b32 v20, 15, v31\nv_lshlrev_b32 v20, 2, v20\nbuffer_load_dword v16, v20, s[32:35], s36 offen offset:0\ns_waitcnt 0", lambda t: [10 * (t & 15)], 64)
case("scratch: written by a computed index", [0], loop + "v_and_b32 v20, 7, v31\nv_lshlrev_b32 v20, 2, v20\nv_mov_b32 v21, 0x4d\nbuffer_store_dword v21, v20, s[32:35], s36 offen offset:8\n" +
     LD0("", "v16", 8) + LD0("", "v17", 36) + LD0("", "v18", 0) + "s_waitcnt 0", lambda t: [0x4d if t & 7 == 0 else 20, 0x4d if t & 7 == 7 else 90, 0], 64)
case("scratch: only by some threads", [0], "v_mov_b32 v21, 7\n" + ST0("", "v21", 12) + "v_cmp_gt_u32 vcc, 20, v31\ns_and_saveexec_b64 s[40:41], vcc\nv_mov_b32 v21, 9\n" + ST0("", "v21", 12) +
     "s_mov_b64 exec, s[40:41]\n" + LD0("", "v16", 12) + "s_waitcnt 0", lambda t: [9 if t < 20 else 7], 64)

out = sys.argv[1]
with open(out + "/isa.s", "w") as s, open(out + "/isa.txt", "w") as t:
    for n, (name, inputs, body, want, threads) in enumerate(cases):
        # s[0:3] inputs, s[4:7] scratch and results; the shader number is in the code, so no two have the same.
        own = "s_mov_b32 s28, s12\ns_mov_b32 s36, s13\ns_mov_b64 s[32:33], s[8:9]\ns_mov_b64 s[34:35], s[10:11]" if name.startswith("scratch") else "s_mov_b32 s28, s8"
        s.write(f"// {name}\n.org {n * 2048}\ns_mov_b32 s30, {n + 0x10000}\n{own}\ns_buffer_load_dwordx8 s[8:15], s[0:3], 0\ns_waitcnt lgkmcnt(0)\n")
        s.write("".join(f"v_mov_b32 v{i}, s{i}\n" for i in range(8, 16)) + "".join(f"v_mov_b32 v{i}, 0\n" for i in range(16, 20)))
        s.write("v_mov_b32 v31, v0\n" + body + "\ns_waitcnt 0\n")
        s.write("v_lshlrev_b32 v31, 4, v31\nbuffer_store_dwordx4 v[16:19], v31, s[4:7], 0 offen offset:1024\ns_endpgm\n")
        t.write(f"{name}\t{threads}\t" + " ".join(f"{x:x}" for x in inputs) + "\t")
        for i in range(threads):
            w = (list(want(i)) + [None] * 4)[:4]
            t.write(" ".join("-" if x is None else (x[0] + repr(x[1])) if isinstance(x, tuple) else f"{x & M:x}" for x in w) + " ")
        t.write("\n")
print(len(cases), "cases")
