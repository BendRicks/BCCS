// SPDX-License-Identifier: GPL-2.0-or-later
//
// rare_test GFX_DIR SHADER_DIR: what no game at hand uses, drawn on the GPU through libbcps_shadow with shaders of our own and
// compared with what the PS4's registers say: one draw into several slices, the viewport and point size out of the vertex shader,
// edge flags (must not stop anything), blend equations Vulkan has no word for, targets and depth bound as read-only.
// GFX_DIR: test_draw.ps4 (a whole register state); SHADER_DIR: rare_vs, rare_pt and test_ps .gcn7.bin. Small targets, ~20 draws.
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "../native/regdb.h"
#include "../native/p4g_internal.h"
#include "bcps_shadow.h"

enum { W = 64, H = 64, NREG = 0xD000 };
#define MEM 0x210000000ull
#define MEMSZ (16ull << 20)
static uint32_t base[NREG], regs[NREG];
static uint32_t *code[3];
static size_t    ncode[3];
static int       bad;

static bool Readable(void* u, uint64_t a, uint64_t n) { (void)u; return a >= MEM && a + n <= MEM + MEMSZ; }
static void Set(const char* name, uint32_t v) {
	const RdbReg* r = RdbFind(p4g_rdb_gfx7(), name);
	if (!r) { fprintf(stderr, "no register %s\n", name); exit(1); }
	regs[r->off / 4] = v;
}
static uint32_t F(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint32_t* Load(const char* dir, const char* name, uint64_t at, size_t* n) {
	char p[1024];
	snprintf(p, sizeof(p), "%s/%s.gcn7.bin", dir, name);
	FILE* f = fopen(p, "rb");
	if (!f) { perror(p); exit(1); }
	uint32_t* c = (uint32_t*)at;
	*n = fread(c, 4, 4096, f);
	fclose(f);
	return c;
}
static const char* Draw(int vs, uint32_t misc, float psize, float step, uint32_t verts, uint32_t inst, bool ps) {
	static uint32_t ud[16];
	ud[0] = misc, ud[1] = F(psize), ud[2] = F(step);
	Set("SPI_SHADER_USER_DATA_VS_0", ud[0]), Set("SPI_SHADER_USER_DATA_VS_1", ud[1]), Set("SPI_SHADER_USER_DATA_VS_2", ud[2]);
	static uint64_t dirty[2];
	dirty[0] = dirty[1] = ~0ull;
	BcpsDraw d = {.regs = regs, .nregs = NREG, .num_indices = verts, .num_instances = inst, .initiator = 2, .live_targets = true};
	d.vs = (BcpsStage){code[vs], (uint32_t)ncode[vs], 0x1000u + vs, 3, 16, 3, ud, NULL, 0};
	static uint32_t none[16];
	if (ps) d.ps = (BcpsStage){code[2], (uint32_t)ncode[2], 0x2000, 0, 8, 0, none, NULL, 0};
	else d.depth_only = 1;
	d.colour_active_mask = ps ? 1 : 0;
	d.depth_active = regs[RdbFind(p4g_rdb_gfx7(), "DB_Z_INFO")->off / 4] & 3 ? 1 : 0;
	d.regs_dirty = dirty;
	BcpsResult r;
	bcps_shadow_draw(&d, &r);
	static char why[600];
	if (!r.ok) { snprintf(why, sizeof(why), "refused at %s: %s", r.step, r.reason); return why; }
	if (!r.submitted) { snprintf(why, sizeof(why), "not submitted: %s", r.native_err ? r.native_err : ""); return why; }
	return NULL;
}
static uint8_t px[1 << 20];
static uint32_t rw, rh, rb;
static bool Read(uint64_t va, int kind) {
	char err[512] = "";
	if (bcps_shadow_native_read_linear(va, kind, px, sizeof(px), &rw, &rh, &rb, err, sizeof(err)) &&
	    (kind || bcps_shadow_native_read_linear(va, 2, px, sizeof(px), &rw, &rh, &rb, err, sizeof(err)))) {
		printf("  read %#" PRIx64 ": %s\n", va, err);
		return false;
	}
	return true;
}
static uint32_t At(uint32_t x, uint32_t y) { uint32_t v; memcpy(&v, px + ((uint64_t)y * rw + x) * 4, 4); return v; }
static void Say(const char* what, bool ok, const char* why) {
	printf("%-58s %s%s%s\n", what, ok ? "ok" : "FAILED", why ? ": " : "", why ? why : "");
	bad += !ok;
}
static void Target(uint64_t va, uint32_t slices) {
	memcpy(regs, base, sizeof(regs));
	Set("CB_COLOR0_BASE", (uint32_t)(va >> 8)), Set("CB_COLOR0_CMASK", (uint32_t)(va >> 8)), Set("CB_COLOR0_FMASK", (uint32_t)(va >> 8));
	Set("CB_COLOR0_VIEW", (slices - 1) << 13);
	Set("SPI_SHADER_PGM_RSRC1_VS", 0x03000043), Set("SPI_SHADER_PGM_RSRC2_VS", 6);
	Set("SPI_SHADER_POS_FORMAT", 0x44);
}
// The loop of Rasterizer::EachSlice (bcps_hook.cpp).
static const char* Slices(const char* view, uint32_t n, uint32_t out, int vs, float step, uint32_t inst, bool ps) {
	for (uint32_t k = 0; k < n; k++) {
		Set(view, k | k << 13), Set("PA_CL_VS_OUT_CNTL", out | (k + 1) << 26);
		const char* e = Draw(vs, 4, 1, step, 3, inst, ps);
		if (e) return e;
	}
	return NULL;
}
static uint32_t Count(uint32_t colour, uint32_t mask) {
	uint32_t n = 0;
	for (uint32_t y = 0; y < rh; y++) for (uint32_t x = 0; x < rw; x++) n += (At(x, y) & mask) == colour;
	return n;
}
static bool Near(uint32_t v, int r, int g, int b, int a) {
	const int w[4] = {r, g, b, a};
	for (int i = 0; i < 4; i++) if (abs((int)(v >> 8 * i & 255) - w[i]) > 1) return false;
	return true;
}

int main(int argc, char** argv) {
	if (argc < 3) return 1;
	if (mmap((void*)MEM, MEMSZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) != (void*)MEM) return perror("mmap"), 1;
	char p[1024], line[512];
	snprintf(p, sizeof(p), "%s/test_draw.ps4", argv[1]);
	FILE* f = fopen(p, "r");
	if (!f) return perror(p), 1;
	while (fgets(line, sizeof(line), f)) {
		char name[128];
		uint32_t v;
		if (line[0] == '#' || sscanf(line, "%127s 0x%x", name, &v) != 2 || !strcmp(name, "draw_index_auto")) continue;
		Set(name, v);
	}
	fclose(f);
	memcpy(base, regs, sizeof(base));
	code[0] = Load(argv[2], "rare_vs", MEM + 0x100000, &ncode[0]);
	code[1] = Load(argv[2], "rare_pt", MEM + 0x108000, &ncode[1]);
	code[2] = Load(argv[2], "test_ps", MEM + 0x110000, &ncode[2]);
	setenv("BCPS_NATIVE", "1", 1), setenv("BCPS_SHADOW_BUDGET_MS", "0", 0), setenv("BCPS_SHADOW_ACO_ASYNC", "0", 0);
	char err[1024];
	if (bcps_shadow_open(NULL, "/tmp/rare_test.log", Readable, NULL, err, sizeof(err))) return fprintf(stderr, "%s\n", err), 1;
	const uint32_t MISC = 1u << 21, RT = 1u << 18, VP = 1u << 19, PSIZE = 1u << 16, EDGE = 1u << 17;
	const char* e;

	// 1. Plain: the harness itself.
	uint64_t va = MEM + 0x200000;
	Target(va, 1);
	Set("SPI_SHADER_POS_FORMAT", 0x4);
	e = Draw(0, 0, 1, 0.125f, 3, 1, true);
	Say("plain draw", !e && Read(va, 0) && Near(At(5, 5), 32, 64, 128, 128) && Near(At(60, 60), 32, 64, 128, 128), e);
	printf("  %08x, %ux%u\n", At(5, 5), rw, rh);

	// 2. Four instances, each for its own slice.
	va = MEM + 0x300000;
	Target(va, 4);
	e = Slices("CB_COLOR0_VIEW", 4, MISC | RT, 0, 0.125f, 4, true);
	bool ok = !e;
	for (uint32_t k = 0; ok && k < 4; k++) {
		ok = Read(va + k * W * H * 4, 0) && Near(At(5, 5), 32 * (k + 1), 64, 128, 128) && Near(At(50, 9), 32 * (k + 1), 64, 128, 128);
		if (!ok) printf("  slice %u: %08x\n", k, At(5, 5));
	}
	Say("a layer for each instance", ok, e);
	// 3. An instance without a slice draws nothing: two instances, four slices of a fresh target; the others stay as they were.
	va = MEM + 0x340000;
	Target(va, 4);
	Set("PA_CL_VS_OUT_CNTL", 0);
	ok = !(e = Slices("CB_COLOR0_VIEW", 4, MISC | RT, 0, 0.125f, 2, true));
	uint32_t seen[4] = {0};
	for (uint32_t k = 0; ok && k < 4; k++) ok = Read(va + k * W * H * 4, 0), seen[k] = At(5, 5);
	ok = ok && Near(seen[0], 32, 64, 128, 128) && Near(seen[1], 64, 64, 128, 128) && !seen[2] && !seen[3];
	Say("slices without an instance stay as they were", ok, e);
	if (!ok) printf("  %08x %08x %08x %08x\n", seen[0], seen[1], seen[2], seen[3]);

	// Shadow cascades: the same into depth, without a pixel shader; then once more bound as read-only, behind what is there.
	for (int fmt = 1; fmt <= 3; fmt += 2) {
		va = MEM + 0x800000 + fmt * 0x80000;
		Target(va, 1);
		for (int i = 0; i < 8; i++) { char n[32]; snprintf(n, sizeof(n), "CB_COLOR%d_INFO", i), Set(n, 0); }
		Set("CB_TARGET_MASK", 0), Set("CB_SHADER_MASK", 0);
		Set("DB_Z_INFO", fmt | 2 << 20), Set("DB_Z_READ_BASE", (uint32_t)(va >> 8)), Set("DB_Z_WRITE_BASE", (uint32_t)(va >> 8));
		Set("DB_DEPTH_SIZE", 7 | 7 << 11), Set("DB_DEPTH_SLICE", 63), Set("DB_DEPTH_CONTROL", 2 | 4 | 7 << 4);
		e = Slices("DB_DEPTH_VIEW", 4, MISC | RT, 0, 0.125f, 3, false);
		ok = !e;
		float z[4] = {-1, -1, -1, -1};
		const uint64_t step = W * H * (fmt == 1 ? 2 : 4);
		for (uint32_t k = 0; ok && k < 4; k++) {
			ok = Read(va + k * step, 1);
			uint16_t s;
			memcpy(&s, px + (rw * 9 + 7) * 2, 2);
			if (rb == 2) z[k] = s / 65535.f; else memcpy(&z[k], px + (rw * 9 + 7) * 4, 4);
			ok = ok && fabsf(z[k] - (k < 3 ? (k + 1) * 0.125f : 0)) < 1e-4f;
		}
		Say(fmt == 1 ? "depth cascades, 16 bits, no pixel shader" : "depth cascades, 32 bits, no pixel shader", ok, e);
		if (!ok) printf("  %f %f %f %f, %u bytes\n", z[0], z[1], z[2], z[3], rb);
	}

	// 4. Two viewports, chosen by the instance: left and right half.
	va = MEM + 0x400000;
	Target(va, 1);
	Set("PA_CL_VS_OUT_CNTL", MISC | VP);
	for (int i = 0; i < 2; i++) {
		char n[64];
#define V(fmt, v) (snprintf(n, sizeof(n), fmt, i), Set(n, v))
#define V1(name, v) Set(i ? name "_1" : name, v)
		V1("PA_CL_VPORT_XSCALE", F(16)), V1("PA_CL_VPORT_XOFFSET", F(i ? 48 : 16));
		V1("PA_CL_VPORT_YSCALE", F(32)), V1("PA_CL_VPORT_YOFFSET", F(32));
		V1("PA_CL_VPORT_ZSCALE", F(1)), V1("PA_CL_VPORT_ZOFFSET", 0);
		V("PA_SC_VPORT_SCISSOR_%d_TL", 0x80000000u | (i ? 32 : 0)), V("PA_SC_VPORT_SCISSOR_%d_BR", 0x00400000u | (i ? 64 : 32));
		V("PA_SC_VPORT_ZMIN_%d", 0), V("PA_SC_VPORT_ZMAX_%d", F(1));
	}
	e = Draw(0, 8, 1, 0.125f, 3, 2, true);
	ok = !e && Read(va, 0) && Near(At(5, 5), 32, 64, 128, 128) && Near(At(31, 40), 32, 64, 128, 128) && Near(At(32, 40), 64, 64, 128, 128) && Near(At(60, 5), 64, 64, 128, 128);
	Say("a viewport for each instance", ok, e);
	if (!ok) printf("  %08x %08x %08x %08x\n", At(5, 5), At(31, 40), At(32, 40), At(60, 5));

	// 5. A point of 16 pixels, its size from the vertex shader; the same with the register's size (4) for comparison.
	va = MEM + 0x480000;
	Target(va, 1);
	Set("VGT_PRIMITIVE_TYPE", 1), Set("PA_SU_POINT_SIZE", 32 << 16 | 32), Set("PA_SU_POINT_MINMAX", 0xffff0000);
	Set("PA_CL_VS_OUT_CNTL", MISC | PSIZE);
	e = Draw(1, 1, 16, 0.125f, 1, 1, true);
	const uint32_t n16 = !e && Read(va, 0) ? Count(0x20, 0xff) : 0;
	Say("point size from the vertex shader: 16 x 16", n16 == 256, e);
	if (n16 != 256) printf("  %u pixels\n", n16);
	va = MEM + 0x4c0000;
	Target(va, 1);
	Set("VGT_PRIMITIVE_TYPE", 1), Set("PA_SU_POINT_SIZE", 32 << 16 | 32), Set("PA_SU_POINT_MINMAX", 0xffff0000), Set("SPI_SHADER_POS_FORMAT", 4);
	e = Draw(1, 0, 16, 0.125f, 1, 1, true);
	const uint32_t n4 = !e && Read(va, 0) ? Count(0x20, 0xff) : 0;
	Say("point size from the register: 4 x 4", n4 == 16, e);
	if (n4 != 16) printf("  %u pixels\n", n4);

	// 6. An edge flag is exported: drawn as if it were not.
	va = MEM + 0x500000;
	Target(va, 1);
	Set("PA_CL_VS_OUT_CNTL", MISC | EDGE);
	e = Draw(0, 2, 1, 0.125f, 3, 1, true);
	Say("edge flag", !e && Read(va, 0) && Near(At(5, 5), 32, 64, 128, 128), e);

	// 7. Blending over (0.25, 0.25, 0.5, 0.5): the source is (0.5, 0.25, 0.5, 0.5).
	struct { const char* name; uint32_t cntl; int r, g, b, a; } bl[] = {
		{"blend: source alpha, 1 - source alpha", 1u << 30 | 4 | 5 << 8, 96, 64, 128, 128},
		{"blend: BOTH_SRC_ALPHA", 1u << 30 | 11, 96, 64, 128, 128},
		{"blend: BOTH_INV_SRC_ALPHA", 1u << 30 | 12, 96, 64, 128, 128},
		{"blend: MIN, factors one", 1u << 30 | 1 | 2 << 5 | 1 << 8, 64, 64, 128, 128},
		{"blend: MAX, factors one", 1u << 30 | 1 | 3 << 5 | 1 << 8, 128, 64, 128, 128},
		{"blend: MIN, source alpha and zero", 1u << 30 | 4 | 2 << 5 | 0 << 8, -1, 0, 0, 0},
		{"blend: MAX, source alpha and zero", 1u << 30 | 4 | 3 << 5 | 0 << 8, -1, 0, 0, 0},
	};
	for (size_t i = 0; i < sizeof(bl) / sizeof(bl[0]); i++) {
		va = MEM + 0x600000 + i * 0x40000;
		Target(va, 1);
		Set("SPI_SHADER_POS_FORMAT", 4);
		e = Draw(0, 0, 1, 0.25f, 3, 1, true);
		Set("CB_BLEND0_CONTROL", bl[i].cntl);
		if (!e) e = Draw(0, 0, 1, 0.5f, 3, 1, true);
		ok = !e && Read(va, 0);
		const uint32_t v = ok ? At(5, 5) : 0;
		Say(bl[i].name, ok && (bl[i].r < 0 || Near(v, bl[i].r, bl[i].g, bl[i].b, bl[i].a)), e);
		printf("  %u %u %u %u\n", v & 255, v >> 8 & 255, v >> 16 & 255, v >> 24);
	}
	bcps_shadow_frame();
	bcps_shadow_close();
	printf("%s\n", bad ? "FAILED" : "all ok");
	return bad != 0;
}
