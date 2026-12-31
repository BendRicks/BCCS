// SPDX-License-Identifier: GPL-2.0-or-later
//
// bcps_aco_server LIBPS4ACO: ps4aco_compile as a separate program, for libbcps_shadow.so.
//
// ACO calls abort() on an instruction it cannot select. Inside the game that must not take the game down, and a
// fork() of the game is no way out either: the child inherits the emulator's signal handlers (shadPS4 catches
// SIGABRT and does not return), its locks and its threads' state, and the first such abort hung the game's GPU
// thread (live path, part 2, first game session). This program is started with posix_spawn (exec: default signal
// handlers, nothing of the game's state) and talks over the socket on fd 0 (also fd 1). If it dies, the library
// counts the compile as refused and starts a new one for the next compile.
//
// Request:  u32 magic 'BAC1', u32 spv words, u32 col_format, char stage[4] ("vs"/"ps"), then the SPIR-V words.
// Response (compile): u32 magic 'BAC1', u32 ok, u32 text length, u32 code dwords, then the ABI text (ok) or
//   the error message, then the gfx10 code bytes (ok). The native runtime submits the same code.
// Stage "chip" (no words): u32 magic, ok, length, then the chip query's bytes (ps4aco_chip_info), so the
//   game process never opens the GPU.
// Tessellation request: u32 magic 'BAC2', u32 spv words, u32 hs spv words, char stage[4] ("lshs"/"es"),
//   then 12 words of ps4aco_tess_opts and the SPIR-V words (LS then HS for lshs). Same reply as a compile.

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

#include "../aco/ps4_aco.h"

#define MAGIC 0x31434142u /* "BAC1" */
#define MAGIC_TESS 0x32434142u /* "BAC2": tessellation compile request */
#define MAGIC_GEOM 0x33434142u /* "BAC3": geometry compile request */

static int ReadAll(int fd, void* p, size_t n) {
	char* c = p;
	while (n) {
		const ssize_t r = read(fd, c, n);
		if (r <= 0) return -1;
		c += r;
		n -= (size_t)r;
	}
	return 0;
}

static int WriteAll(int fd, const void* p, size_t n) {
	const char* c = p;
	while (n) {
		const ssize_t r = write(fd, c, n);
		if (r <= 0) return -1;
		c += r;
		n -= (size_t)r;
	}
	return 0;
}

static int Reply(uint32_t ok, const char* text, const uint32_t* code, uint32_t code_dw) {
	const uint32_t len = (uint32_t)strlen(text);
	const uint32_t hdr[4] = {MAGIC, ok, len, ok ? code_dw : 0};
	if (WriteAll(1, hdr, sizeof(hdr)) || WriteAll(1, text, len)) return -1;
	if (ok && code_dw && WriteAll(1, code, (size_t)code_dw * 4)) return -1;
	return 0;
}

int main(int argc, char** argv) {
	if (argc != 2) {
		fprintf(stderr, "usage: bcps_aco_server LIBPS4ACO (started by libbcps_shadow.so)\n");
		return 2;
	}
	// The game's descriptors (GPU, files) are no business of ours.
	close_range(3, ~0u, 0);
	// No core dump when ACO aborts: writing one took ~0.4 s, and the next compile waited for it.
	const struct rlimit no_core = {0, 0};
	setrlimit(RLIMIT_CORE, &no_core);
	void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (!lib) {
		fprintf(stderr, "bcps_aco_server: dlopen %s: %s\n", argv[1], dlerror());
		return 1;
	}
	int (*compile)(const uint32_t*, size_t, const char*, unsigned, struct ps4aco_out*, char*, size_t) =
		(int (*)(const uint32_t*, size_t, const char*, unsigned, struct ps4aco_out*, char*, size_t))dlsym(
			lib, "ps4aco_compile");
	int (*compile_tess)(const uint32_t*, size_t, const uint32_t*, size_t, const char*, const struct ps4aco_tess_opts*,
		struct ps4aco_out*, char*, size_t) =
		(int (*)(const uint32_t*, size_t, const uint32_t*, size_t, const char*, const struct ps4aco_tess_opts*,
		        struct ps4aco_out*, char*, size_t))dlsym(lib, "ps4aco_compile_tess");
	int (*compile_geom)(const uint32_t*, size_t, const uint32_t*, size_t, const struct ps4aco_geom_opts*,
		struct ps4aco_out*, char*, size_t) =
		(int (*)(const uint32_t*, size_t, const uint32_t*, size_t, const struct ps4aco_geom_opts*,
		        struct ps4aco_out*, char*, size_t))dlsym(lib, "ps4aco_compile_geom");
	void (*release)(struct ps4aco_out*) = (void (*)(struct ps4aco_out*))dlsym(lib, "ps4aco_free");
	size_t (*chip_info)(void*, size_t) = (size_t (*)(void*, size_t))dlsym(lib, "ps4aco_chip_info");
	if (!compile || !compile_tess || !compile_geom || !release || !chip_info) {
		fprintf(stderr, "bcps_aco_server: %s lacks ps4aco_compile/ps4aco_compile_tess/ps4aco_compile_geom/ps4aco_free/ps4aco_chip_info\n",
		        argv[1]);
		return 1;
	}
	(void)chip_info(NULL, 0); // the query opens the GPU: before the first shader waits for it
	for (;;) {
		uint32_t hdr[4];
		if (ReadAll(0, hdr, sizeof(hdr))) return 0; // the library closed the socket
		if (hdr[0] == MAGIC_GEOM) {
			if (hdr[1] > (64u << 20) / 4 || hdr[2] > (64u << 20) / 4 || !hdr[1] || !hdr[2]) return 1;
			const uint32_t nspv_es = hdr[1], nspv_gs = hdr[2], esgs_itemsize = hdr[3];
			uint32_t* spv_es = malloc((size_t)nspv_es * 4);
			uint32_t* spv_gs = malloc((size_t)nspv_gs * 4);
			if (!spv_es || !spv_gs || ReadAll(0, spv_es, (size_t)nspv_es * 4) ||
			    ReadAll(0, spv_gs, (size_t)nspv_gs * 4))
				return 1;
			struct ps4aco_geom_opts o = {.esgs_itemsize = esgs_itemsize};
			struct ps4aco_out out = {0};
			char err[512] = "";
			int r;
			if (compile_geom(spv_es, nspv_es, spv_gs, nspv_gs, &o, &out, err, sizeof(err))) {
				const uint32_t rep[5] = {MAGIC_GEOM, 0, (uint32_t)strlen(err[0] ? err : "ps4_aco failed"), 0, 0};
				const char* msg = err[0] ? err : "ps4_aco failed";
				r = WriteAll(1, rep, sizeof(rep)) || WriteAll(1, msg, rep[2]);
			} else {
				const char* txt = out.txt ? out.txt : "";
				const uint32_t len = (uint32_t)strlen(txt);
				const uint32_t rep[5] = {MAGIC_GEOM, 1, len, out.code_dw, out.copy_code_dw};
				r = WriteAll(1, rep, sizeof(rep)) || WriteAll(1, txt, len) ||
				    (out.code_dw && WriteAll(1, out.code, (size_t)out.code_dw * 4)) ||
				    (out.copy_code_dw && WriteAll(1, out.copy_code, (size_t)out.copy_code_dw * 4));
				release(&out);
			}
			free(spv_es);
			free(spv_gs);
			if (r) return 1;
			continue;
		}
		if (hdr[0] == MAGIC_TESS) {
			uint32_t th[12];
			if (ReadAll(0, th, sizeof(th))) return 1;
			if (hdr[1] > (64u << 20) / 4 || hdr[2] > (64u << 20) / 4 || !hdr[1]) return 1;
			const uint32_t nspv = hdr[1], nspv_hs = hdr[2];
			char st[8] = {0};
			memcpy(st, &hdr[3], 4);
			if (!strcmp(st, "lshs")) memcpy(st, "ls_hs", 6);
			uint32_t* spv = malloc((size_t)nspv * 4);
			uint32_t* spv_hs = nspv_hs ? malloc((size_t)nspv_hs * 4) : NULL;
			if (!spv || (nspv_hs && !spv_hs) || ReadAll(0, spv, (size_t)nspv * 4) ||
			    (nspv_hs && ReadAll(0, spv_hs, (size_t)nspv_hs * 4)))
				return 1;
			struct ps4aco_tess_opts o = {0};
			o.tes_inputs_read = (uint64_t)th[0] | ((uint64_t)th[1] << 32);
			o.tes_patch_inputs_read = (uint64_t)th[2] | ((uint64_t)th[3] << 32);
			o.in_cp = th[4];
			o.out_cp = th[5];
			o.prim_mode = th[6];
			o.num_patches = th[7];
			o.mem_stride = th[8];
			o.patch_data_offset = th[9];
			o.tes_reads_tf = th[10];
			struct ps4aco_out out = {0};
			char err[512] = "";
			int r;
			if (compile_tess(spv, nspv, spv_hs, nspv_hs, st, &o, &out, err, sizeof(err))) {
				r = Reply(0, err[0] ? err : "ps4_aco failed", NULL, 0);
			} else {
				r = Reply(1, out.txt ? out.txt : "", out.code, out.code_dw);
				release(&out);
			}
			free(spv);
			free(spv_hs);
			if (r) return 1;
			continue;
		}
		if (hdr[0] != MAGIC || hdr[1] > (64u << 20) / 4) return 1;
		char stage[5] = {0};
		memcpy(stage, &hdr[3], 4);
		if (!strcmp(stage, "chip")) {
			const size_t n = chip_info(NULL, 0);
			void* info = n ? malloc(n) : NULL;
			if (info) chip_info(info, n);
			const uint32_t rep[3] = {MAGIC, info != NULL, info ? (uint32_t)n : 0};
			if (WriteAll(1, rep, sizeof(rep)) || (info && WriteAll(1, info, n))) return 1;
			free(info);
			continue;
		}
		if (hdr[1] == 0) return 1;
		uint32_t* spv = malloc((size_t)hdr[1] * 4);
		if (!spv || ReadAll(0, spv, (size_t)hdr[1] * 4)) return 1;
		struct ps4aco_out out = {0};
		char err[512] = "";
		int r;
		if (compile(spv, hdr[1], stage, hdr[2], &out, err, sizeof(err))) {
			r = Reply(0, err[0] ? err : "ps4_aco failed", NULL, 0);
		} else {
			r = Reply(1, out.txt ? out.txt : "", out.code, out.code_dw);
			release(&out);
		}
		free(spv);
		if (r) return 1;
	}
}
