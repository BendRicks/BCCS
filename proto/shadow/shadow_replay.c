// SPDX-License-Identifier: GPL-2.0-or-later
//
// shadow_replay CAPTURE_SESSION OUTREF [--passes N] [--list FILE] [--native [--native-compare]]
//
// Feeds every draw of a capture session to libbcps_shadow.so the way the shadPS4 hook does (registers, both
// programs, user data, shadPS4's flat buffers, guest memory at its own addresses), in one process with one
// shader cache, and checks the result against the step-by-step replay in OUTREF (draw_replay.py's outputs):
//   - the .meta texts must equal OUTREF/<draw>/o_vs.meta and o_ps.meta (without their guest_image lines),
//   - the IB and descriptor table must equal o_native.ib and o_native.table,
//   - a draw the replay prepared must not be refused, and the other way round.
// Later passes run every draw again with the cache full (no compiles): the same results are expected.

#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "bcps_shadow.h"

static void* ReadAll(const char* path, size_t* n) {
	FILE* f = fopen(path, "rb");
	if (!f) return NULL;
	fseek(f, 0, SEEK_END);
	*n = (size_t)ftell(f);
	fseek(f, 0, SEEK_SET);
	char* p = malloc(*n + 1);
	if (!p || fread(p, 1, *n, f) != *n) {
		fclose(f);
		free(p);
		return NULL;
	}
	p[*n] = 0;
	fclose(f);
	return p;
}

static bool SameFile(const char* a, const char* b) {
	FILE* fa = fopen(a, "rb");
	FILE* fb = fopen(b, "rb");
	if (!fa || !fb) {
		if (fa) fclose(fa);
		if (fb) fclose(fb);
		return false;
	}
	struct stat sa, sb;
	const bool ok = fstat(fileno(fa), &sa) == 0 && fstat(fileno(fb), &sb) == 0 && sa.st_size == sb.st_size;
	bool same = ok;
	uint8_t ba[1 << 16], bb[1 << 16];
	while (same) {
		const size_t na = fread(ba, 1, sizeof(ba), fa), nb = fread(bb, 1, sizeof(bb), fb);
		if (na != nb || (na && memcmp(ba, bb, na))) same = false;
		if (na < sizeof(ba)) break;
	}
	fclose(fa);
	fclose(fb);
	return same;
}

// Compare OUTREF/DRAW/o_ours.<suffix>.raw with OUTREF/DRAW/o_native.<suffix>.raw (every o_native.*.raw), then
// drop our files so a full-corpus run does not double the disk use.
static void CompareTargets(const char* dir, int* same, int* diff, int* missing) {
	DIR* dp = opendir(dir);
	if (!dp) {
		(*missing)++;
		return;
	}
	struct dirent* de;
	while ((de = readdir(dp))) {
		const char* n = de->d_name;
		const size_t len = strlen(n);
		if (strncmp(n, "o_native.", 9) || len < 13 || strcmp(n + len - 4, ".raw")) continue;
		char refp[4400], ourp[4400], suffix[256];
		const size_t sl = len - 9 - 4;
		if (sl >= sizeof(suffix)) continue;
		memcpy(suffix, n + 9, sl);
		suffix[sl] = 0;
		snprintf(refp, sizeof(refp), "%s/%s", dir, n);
		snprintf(ourp, sizeof(ourp), "%s/o_ours.%s.raw", dir, suffix);
		if (access(ourp, R_OK) != 0) {
			(*missing)++;
			continue;
		}
		if (SameFile(refp, ourp)) {
			(*same)++;
		} else {
			(*diff)++;
			printf("RAW-DIFF %s suffix %s\n", dir, suffix);
		}
		unlink(ourp);
	}
	closedir(dp);
}

typedef struct {
	uint64_t addr, size, mapped;
} Region;
static Region g_reg[256];
static int    g_nreg;

static bool Readable(void* user, uint64_t addr, uint64_t size) {
	(void)user;
	for (int i = 0; i < g_nreg; i++)
		if (g_reg[i].addr <= addr && addr + size <= g_reg[i].addr + g_reg[i].size) return true;
	return false;
}

static void Unmap(void) {
	for (int i = 0; i < g_nreg; i++) munmap((void*)g_reg[i].addr, g_reg[i].mapped);
	g_nreg = 0;
}

static int Map(const char* ddir) {
	char path[4096];
	snprintf(path, sizeof(path), "%s/before", ddir);
	DIR* d = opendir(path);
	if (!d) return 0;
	for (struct dirent* e; (e = readdir(d));) {
		const size_t l = strlen(e->d_name);
		if (l < 5 || strcmp(e->d_name + l - 4, ".bin") || g_nreg == 256) continue;
		char fp[4400];
		snprintf(fp, sizeof(fp), "%s/%s", path, e->d_name);
		size_t n;
		void*  bytes = ReadAll(fp, &n);
		if (!bytes || !n) {
			free(bytes);
			continue;
		}
		const uint64_t a = strtoull(e->d_name, NULL, 16), m = (n + 4095) & ~(uint64_t)4095;
		void* p = mmap((void*)a, m, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
		if (p != (void*)a) {
			fprintf(stderr, "shadow_replay: cannot map %#" PRIx64 ": %s\n", a, strerror(errno));
			free(bytes);
			closedir(d);
			return -1;
		}
		memcpy(p, bytes, n);
		free(bytes);
		g_reg[g_nreg++] = (Region){a, n, m};
	}
	closedir(d);
	return 0;
}

// draw_replay.py replaces all-zero sampled textures with run/tile_pattern copies; its OUT_native.map
// names them in the load lines. Lay those files over the capture mappings so a native raw compare sees the
// same inputs as the reference. Other load lines (capture before/*.bin) are already mapped.
static int LoadPatterns(const char* refdir, const char* name) {
	char path[4400], line[4400];
	snprintf(path, sizeof(path), "%s/%s/o_native.map", refdir, name);
	FILE* f = fopen(path, "r");
	if (!f) return 0;
	while (fgets(line, sizeof(line), f)) {
		char addr[64], file[4096];
		if (sscanf(line, "load %63s %4095s", addr, file) != 2) continue;
		if (!strstr(file, "o_pattern_")) continue;
		const uint64_t a = strtoull(addr, NULL, 16);
		size_t n = 0;
		void* bytes = ReadAll(file, &n);
		if (!bytes && file[0] != '/') {
			char alt[4400];
			snprintf(alt, sizeof(alt), "%s/Projects/BCPS/%s", getenv("HOME") ? getenv("HOME") : ".", file);
			bytes = ReadAll(alt, &n);
		}
		if (!bytes || !n) {
			fprintf(stderr, "shadow_replay: cannot read pattern %s\n", file);
			free(bytes);
			fclose(f);
			return -1;
		}
		bool inside = false;
		for (int i = 0; i < g_nreg; i++)
			if (g_reg[i].addr <= a && a + n <= g_reg[i].addr + g_reg[i].size) inside = true;
		if (!inside) {
			fprintf(stderr, "shadow_replay: pattern %s at %#" PRIx64 "+%zu outside the mapped guest memory\n", file, a, n);
			free(bytes);
			fclose(f);
			return -1;
		}
		memcpy((void*)(uintptr_t)a, bytes, n);
		free(bytes);
	}
	fclose(f);
	return 0;
}

// draw.txt: "draw ...", "index ...", "<st> hash ...", "<st> user_data ...", "<st> flat N ...".
typedef struct {
	uint32_t ud[16], flat[4096], nflat;
	uint64_t hash;
	uint32_t vgprs, user_regs, comp;
} StageTxt;

static uint64_t Kv(const char* line, const char* key) {
	char pat[64];
	snprintf(pat, sizeof(pat), " %s ", key);
	const char* p = strstr(line, pat);
	return p ? strtoull(p + strlen(pat), NULL, 0) : 0;
}

static void Words(const char* p, uint32_t* out, uint32_t max, uint32_t* n) {
	uint32_t k = 0;
	char*    end;
	for (;;) {
		while (*p == ' ') p++;
		if (!*p || *p == '\n' || k == max) break;
		out[k++] = (uint32_t)strtoull(p, &end, 0);
		if (end == p) break;
		p = end;
	}
	if (n) *n = k;
}

static int ParseDraw(const char* ddir, BcpsDraw* d, StageTxt st[6]) {
	char path[4096];
	snprintf(path, sizeof(path), "%s/draw.txt", ddir);
	FILE* f = fopen(path, "r");
	if (!f) return -1;
	char*  line = NULL;
	size_t cap  = 0;
	memset(st, 0, 6 * sizeof(StageTxt));
	while (getline(&line, &cap, f) >= 0) {
		if (!strncmp(line, "tess ", 5)) {
			d->tess = (uint8_t)atoi(line + 5);
		} else if (!strncmp(line, "geometry ", 9)) {
			d->geometry = (uint8_t)atoi(line + 9);
		} else if (!strncmp(line, "draw ", 5)) {
			d->indexed       = Kv(line, "indexed") != 0;
			d->index_offset  = (uint32_t)Kv(line, "index_offset");
			d->num_indices   = (uint32_t)Kv(line, "num_indices");
			d->num_instances = (uint32_t)Kv(line, "num_instances");
			d->initiator     = (uint32_t)Kv(line, "initiator");
		} else if (!strncmp(line, "index ", 6)) {
			d->index_base     = Kv(line, "base");
			d->index_type     = (uint32_t)Kv(line, "type");
			d->index_size     = (uint32_t)Kv(line, "size");
			d->max_index_size = (uint32_t)Kv(line, "max_index_size");
		}
		int s = -1, off = 0;
		if (!strncmp(line, "vs ", 3)) s = 0, off = 3;
		else if (!strncmp(line, "ls ", 3)) s = 0, off = 3;
		else if (!strncmp(line, "hs ", 3)) s = 1, off = 3;
		else if (!strncmp(line, "es ", 3)) s = d->geometry ? 0 : 2, off = 3;
		else if (!strncmp(line, "gs ", 3)) s = 4, off = 3;
		else if (!strncmp(line, "copy ", 5)) s = 5, off = 5;
		else if (!strncmp(line, "ps ", 3)) s = 3, off = 3;
		if (s >= 0) {
			const char* rest = line + off;
			if (!strncmp(rest, "hash ", 5)) {
				st[s].hash      = strtoull(rest + 5, NULL, 0);
				st[s].vgprs     = (uint32_t)Kv(line, "vgprs");
				st[s].user_regs = (uint32_t)Kv(line, "user_regs");
				st[s].comp      = (uint32_t)Kv(line, "rsrc_vgpr_comp_cnt");
			} else if (!strncmp(rest, "user_data ", 10)) {
				Words(rest + 10, st[s].ud, 16, NULL);
			} else if (!strncmp(rest, "flat ", 5)) {
				char* end;
				strtoul(rest + 5, &end, 0);
				Words(end, st[s].flat, 4096, &st[s].nflat);
			}
		}
	}
	free(line);
	fclose(f);
	return 0;
}

// The replay's .meta without the guest_image lines ps4_shc's --mem adds.
static char* MetaWithoutMem(const char* path) {
	size_t n;
	char*  t = ReadAll(path, &n);
	if (!t) return NULL;
	char* o = malloc(n + 1);
	size_t k = 0;
	for (char *p = t, *nl; *p; p = nl) {
		nl = strchr(p, '\n');
		nl = nl ? nl + 1 : p + strlen(p);
		if (strncmp(p, "guest_image ", 12)) {
			memcpy(o + k, p, (size_t)(nl - p));
			k += (size_t)(nl - p);
		}
	}
	o[k] = 0;
	free(t);
	return o;
}

static int Cmp(const char* path, const void* p, size_t n) {
	size_t m;
	void*  f = ReadAll(path, &m);
	if (!f) return -2;
	const int same = m == n && !memcmp(f, p, n);
	free(f);
	return same ? 0 : -1;
}

// --like-shadps4: the game process's signal setup, which a compile must survive. shadPS4 catches SIGABRT, SIGSEGV
// and the like and does not return (signals.cpp: UNREACHABLE); a forked compile inherited that and hung the game.
static void Stuck(int sig) {
	(void)sig;
	for (;;) pause();
}

static void LikeShadps4(void) {
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = Stuck;
	const int sigs[] = {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGSYS};
	for (size_t i = 0; i < sizeof(sigs) / sizeof(sigs[0]); i++) sigaction(sigs[i], &sa, NULL);
	sigset_t set;
	sigemptyset(&set);
	sigaddset(&set, SIGTERM);
	sigaddset(&set, SIGINT);
	pthread_sigmask(SIG_BLOCK, &set, NULL); // blocked in the calling thread: must not reach the server
}

static int NameCmp(const void* a, const void* b) { return strcmp(*(char* const*)a, *(char* const*)b); }

int main(int argc, char** argv) {
	if (argc < 3) {
		fprintf(stderr, "usage: shadow_replay CAPTURE_SESSION OUTREF [--passes N] [--log FILE] [--like-shadps4] [--frame-every N]\n");
		return 1;
	}
	const char* cap = argv[1];
	const char* ref = argv[2];
	int         passes = 1;
	const char* log    = "/tmp/shadow_replay.log";
	int         frame_every = 0; // --frame-every N: a frame end after every N draws (the budget's unit)
	bool        native = false;  // --native: submit each built draw on the GPU and save its targets as o_ours.*
	bool        native_compare = false; // --native-compare: compare o_ours.*.raw to o_native.*.raw and remove ours
	for (int i = 3; i < argc; i++) {
		if (!strcmp(argv[i], "--like-shadps4")) LikeShadps4();
		else if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--log") && i + 1 < argc) log = argv[++i];
		else if (!strcmp(argv[i], "--frame-every") && i + 1 < argc) frame_every = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--native")) native = true;
		else if (!strcmp(argv[i], "--native-compare")) native_compare = true;
	}
	// No frame budget unless asked for (BCPS_SHADOW_BUDGET_MS): a pass is one "frame" here.
	setenv("BCPS_SHADOW_BUDGET_MS", "0", 0);
	setenv("BCPS_SHADOW_ACO_ASYNC", "0", 0); // and compiles finish within the draw, unless asked otherwise
	setenv("BCPS_SHADOW_META_TEXT", "1", 0); // this check compares the .meta texts byte for byte
	if (native) setenv("BCPS_NATIVE", "1", 1);
	char err[1024];
	if (bcps_shadow_open(NULL, log, Readable, NULL, err, sizeof(err))) {
		fprintf(stderr, "shadow_replay: %s\n", err);
		return 1;
	}
	DIR* dir = opendir(cap);
	if (!dir) {
		fprintf(stderr, "shadow_replay: cannot open %s\n", cap);
		return 1;
	}
	char** names = NULL;
	int    nn = 0, capn = 0;
	for (struct dirent* e; (e = readdir(dir));) {
		if (strncmp(e->d_name, "draw_", 5)) continue;
		if (nn == capn) names = realloc(names, sizeof(char*) * (size_t)(capn = capn ? 2 * capn : 512));
		names[nn++] = strdup(e->d_name);
	}
	closedir(dir);
	qsort(names, (size_t)nn, sizeof(char*), NameCmp);

	for (int pass = 1; pass <= passes; pass++) {
		int same = 0, differ = 0, refused_both = 0, only_shadow_refused = 0, only_replay_refused = 0, flat = 0;
		int compiles = 0, deferred = 0, unseen = 0;
		int native_ok = 0, native_fail = 0, native_saved = 0, native_save_fail = 0;
		int raw_same = 0, raw_diff = 0, raw_missing = 0;
		double us = 0, native_us = 0;
		for (int i = 0; i < nn; i++) {
			char ddir[4096], p[4400];
			snprintf(ddir, sizeof(ddir), "%s/%s", cap, names[i]);
			BcpsDraw d;
			memset(&d, 0, sizeof(d));
			StageTxt st[6];
			if (ParseDraw(ddir, &d, st)) continue;
			size_t nregs;
			snprintf(p, sizeof(p), "%s/regs.bin", ddir);
			uint32_t* regs = ReadAll(p, &nregs);
			const bool tess = d.tess != 0;
			const bool geometry = d.geometry != 0;
			const char* files[4] = {"vs", "ps", "", ""};
			int sk[4] = {0, 3, 0, 0};
			BcpsStage* s[4] = {&d.vs, &d.ps, NULL, NULL};
			int ns = 2;
			if (tess) {
				files[0] = "ls"; files[1] = "hs"; files[2] = "es"; files[3] = "ps";
				sk[0] = 0; sk[1] = 1; sk[2] = 2; sk[3] = 3;
				s[0] = &d.ls; s[1] = &d.hs; s[2] = &d.es; s[3] = &d.ps;
				ns = 4;
			} else if (geometry) {
				files[0] = "es"; files[1] = "gs"; files[2] = "ps"; files[3] = "copy";
				sk[0] = 0; sk[1] = 4; sk[2] = 3; sk[3] = 5;
				s[0] = &d.es; s[1] = &d.gs; s[2] = &d.ps; s[3] = &d.copy;
				ns = 4;
			}
			uint32_t* code[4] = {NULL, NULL, NULL, NULL};
			size_t    ncode[4] = {0, 0, 0, 0};
			for (int k = 0; k < ns; k++) {
				snprintf(p, sizeof(p), "%s/%s.bin", ddir, files[k]);
				code[k] = ReadAll(p, &ncode[k]);
			}
			bool load_ok = regs != NULL;
			for (int k = 0; k < ns; k++) {
				if (!code[k]) load_ok = false;
			}
			if (!load_ok) {
				free(regs);
				for (int k = 0; k < 4; k++) free(code[k]);
				continue;
			}
			if (Map(ddir) || LoadPatterns(ref, names[i])) return 1;
			d.regs  = regs;
			d.nregs = nregs / 4;
			for (int k = 0; k < ns; k++) {
				const int j = sk[k];
				s[k]->code          = code[k];
				s[k]->code_dwords   = (uint32_t)(ncode[k] / 4);
				s[k]->hash          = st[j].hash;
				s[k]->user_regs     = st[j].user_regs;
				s[k]->vgprs         = st[j].vgprs;
				s[k]->vgpr_comp_cnt = st[j].comp;
				s[k]->user_data     = st[j].ud;
				s[k]->flat          = st[j].flat;
				s[k]->nflat         = st[j].nflat;
			}
			BcpsResult r;
			bcps_shadow_draw(&d, &r);
			if (frame_every > 0 && (i + 1) % frame_every == 0) bcps_shadow_frame();
			compiles += r.compiles;
			us += r.us;
			native_us += r.native_us;
			if (native && r.ok) {
				if (r.submitted) {
					native_ok++;
					char np[4400], ne[512] = "";
					snprintf(np, sizeof(np), "%s/%s/o_ours", ref, names[i]);
					if (bcps_shadow_native_save(np, ne, sizeof(ne))) {
						native_save_fail++;
						if (native_save_fail <= 8) printf("NATIVE-SAVE-FAIL %s: %s\n", names[i], ne);
					} else {
						native_saved++;
						if (native_compare) {
							char dp[4400];
							snprintf(dp, sizeof(dp), "%s/%s", ref, names[i]);
							CompareTargets(dp, &raw_same, &raw_diff, &raw_missing);
						}
					}
				} else {
					native_fail++;
					if (native_fail <= 12)
						printf("NATIVE-FAIL %s: %s\n", names[i], r.native_err && r.native_err[0] ? r.native_err : "unknown");
				}
			}
			if (r.flat_mismatch) {
				flat++;
				if (pass == 1 && flat <= 8) printf("flat %s: %s\n", names[i], r.flat_note);
			}
			char rp[4400];
			snprintf(rp, sizeof(rp), "%s/%s/o_native.ib", ref, names[i]);
			struct stat sb;
			const bool replay_ok = stat(rp, &sb) == 0;
			if (!r.ok && !strcmp(r.step, "unseen")) {
				unseen++;
			} else if (!r.ok && !strcmp(r.step, "budget")) {
				deferred++;
			} else if (!r.ok) {
				if (replay_ok) {
					only_shadow_refused++;
					printf("SHADOW-REFUSED %s: %s: %s\n", names[i], r.step, r.reason);
				} else {
					refused_both++;
					if (pass == 1) printf("refused %s: %s: %s\n", names[i], r.step, r.reason);
				}
			} else if (!replay_ok) {
				only_replay_refused++;
				printf("REPLAY-REFUSED %s (the shadow built it)\n", names[i]);
			} else {
				char  bad[256] = "";
				char* metas[4] = {NULL, NULL, NULL, NULL};
				if (tess) {
					snprintf(rp, sizeof(rp), "%s/%s/o_ls.meta", ref, names[i]);
					metas[0] = MetaWithoutMem(rp);
					snprintf(rp, sizeof(rp), "%s/%s/o_hs.meta", ref, names[i]);
					metas[1] = MetaWithoutMem(rp);
					snprintf(rp, sizeof(rp), "%s/%s/o_es.meta", ref, names[i]);
					metas[2] = MetaWithoutMem(rp);
					snprintf(rp, sizeof(rp), "%s/%s/o_ps.meta", ref, names[i]);
					metas[3] = MetaWithoutMem(rp);
					if (!metas[0] || strcmp(metas[0], r.ls_meta)) strcat(bad, " ls.meta");
					if (!metas[1] || strcmp(metas[1], r.hs_meta)) strcat(bad, " hs.meta");
					if (!metas[2] || strcmp(metas[2], r.es_meta)) strcat(bad, " es.meta");
					if (!metas[3] || strcmp(metas[3], r.ps_meta)) strcat(bad, " ps.meta");
				} else if (geometry) {
					snprintf(rp, sizeof(rp), "%s/%s/o_es.meta", ref, names[i]);
					metas[0] = MetaWithoutMem(rp);
					snprintf(rp, sizeof(rp), "%s/%s/o_gs.meta", ref, names[i]);
					metas[1] = MetaWithoutMem(rp);
					snprintf(rp, sizeof(rp), "%s/%s/o_ps.meta", ref, names[i]);
					metas[2] = MetaWithoutMem(rp);
					if (!metas[0] || strcmp(metas[0], r.es_meta)) strcat(bad, " es.meta");
					if (!metas[1] || strcmp(metas[1], r.gs_meta)) strcat(bad, " gs.meta");
					if (!metas[2] || strcmp(metas[2], r.ps_meta)) strcat(bad, " ps.meta");
				} else {
					snprintf(rp, sizeof(rp), "%s/%s/o_vs.meta", ref, names[i]);
					metas[0] = MetaWithoutMem(rp);
					snprintf(rp, sizeof(rp), "%s/%s/o_ps.meta", ref, names[i]);
					metas[1] = MetaWithoutMem(rp);
					if (!metas[0] || strcmp(metas[0], r.vs_meta)) strcat(bad, " vs.meta");
					if (!metas[1] || strcmp(metas[1], r.ps_meta)) strcat(bad, " ps.meta");
				}
				snprintf(rp, sizeof(rp), "%s/%s/o_native.ib", ref, names[i]);
				if (Cmp(rp, r.ib, r.nib * 4)) strcat(bad, " ib");
				snprintf(rp, sizeof(rp), "%s/%s/o_native.table", ref, names[i]);
				if (Cmp(rp, r.table, 4096)) strcat(bad, " table");
				free(metas[0]), free(metas[1]), free(metas[2]), free(metas[3]);
				if (bad[0]) {
					differ++;
					printf("DIFF %s:%s\n", names[i], bad);
				} else {
					same++;
				}
			}
			Unmap();
			free(regs);
			for (int k = 0; k < 4; k++) free(code[k]);
		}
		bcps_shadow_frame();
		printf("pass %d: %d built and identical to the replay, %d differ, %d refused by both, %d refused only by the "
		       "shadow, %d built only by the shadow, %d deferred and %d unseen (frame budget); %d compiles, %d draws with a flat-buffer "
		       "mismatch, %.1f ms\n",
		       pass, same, differ, refused_both, only_shadow_refused, only_replay_refused, deferred, unseen, compiles, flat,
		       us / 1000);
		if (native)
			printf("pass %d native: %d submitted, %d failed, %d saved, %d save errors (%.1f ms in native draws)\n",
			       pass, native_ok, native_fail, native_saved, native_save_fail, native_us / 1000);
		if (native && native_compare)
			printf("pass %d native raw: %d same, %d differ, %d missing\n", pass, raw_same, raw_diff, raw_missing);
	}
	bcps_shadow_close();
	return 0;
}
