// SPDX-License-Identifier: GPL-2.0-or-later
//
// ps4gfx (C): the same command line as gfx/ps4gfx.py, the same files and report. The work is in ps4gfx.c;
// this reads the files into memory and writes the results.
//
//   ps4gfx STATE.ps4 OUTPREFIX --vs VSOWN VS.meta --ps PSOWN PS.meta --mem ADDR:FILE... [--ref REF]
//          [--clear RGBA8] [--regdb DIR (ignored: the tables are built in)] [--compare OTHER.ib]
//          [--linear-target VA] [--depth-target ...] [--swizzled-target ...] [--colour-target ...]
//          [--vs-flat FILE] [--ps-flat FILE]...

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "ps4gfx.h"

static _Noreturn void Die(const char* msg) {
	fprintf(stderr, "ps4gfx: %s\n", msg);
	exit(1);
}

static P4gKv ReadKv(const char* path) {
	FILE* f = fopen(path, "r");
	if (!f) {
		char m[1024];
		snprintf(m, sizeof(m), "cannot open %s", path);
		Die(m);
	}
	P4gKv   kv  = {0};
	int     cap = 0;
	char*   line = NULL;
	size_t  n    = 0;
	while (getline(&line, &n, f) >= 0) {
		char* h = strchr(line, '#');
		if (h) *h = 0;
		P4gLine l = {0};
		int     tc = 0;
		for (char* save = NULL, *t = strtok_r(line, " \t\r\n\v\f", &save); t; t = strtok_r(NULL, " \t\r\n\v\f", &save)) {
			if (l.ntok == tc) {
				tc    = tc ? 2 * tc : 8;
				l.tok = realloc(l.tok, sizeof(char*) * (size_t)tc);
				if (!l.tok) abort();
			}
			l.tok[l.ntok++] = strdup(t);
		}
		if (!l.ntok) continue;
		if (kv.nline == cap) {
			cap     = cap ? 2 * cap : 64;
			kv.line = realloc(kv.line, sizeof(P4gLine) * (size_t)cap);
			if (!kv.line) abort();
		}
		kv.line[kv.nline++] = l;
	}
	free(line);
	fclose(f);
	return kv;
}

static void WriteFile(const char* path, const void* p, size_t n) {
	FILE* f = fopen(path, "wb");
	if (!f || fwrite(p, 1, n, f) != n || fclose(f)) {
		char m[1024];
		snprintf(m, sizeof(m), "cannot write %s", path);
		Die(m);
	}
}

int main(int argc, char** argv) {
	if (argc < 3) Die("usage: ps4gfx STATE.ps4 OUTPREFIX --vs VSOWN VS.meta --ps PSOWN PS.meta --mem ADDR:FILE... "
	                  "(see gfx/ps4gfx.py)");
	P4gInput in = {0};
	in.state_path = argv[1];
	in.outp       = argv[2];
	const char* compare = NULL;
	const char* meta[3] = {NULL, NULL, NULL};
	P4gMem*     mem     = calloc((size_t)argc, sizeof(P4gMem));
	const char** ct     = calloc((size_t)argc, sizeof(char*));
	uint32_t**   flat   = calloc(3, sizeof(uint32_t*));
	const char*  meta_gs = NULL;
	if (!mem || !ct || !flat) abort();
	for (int i = 3; i < argc;) {
		const char* a = argv[i];
		if ((!strcmp(a, "--vs") || !strcmp(a, "--ps")) && i + 2 < argc) {
			const int st  = a[2] == 'p';
			in.own[st]    = argv[i + 1];
			meta[st]      = argv[i + 2];
			i += 3;
		} else if (!strcmp(a, "--ls-hs") && i + 2 < argc) {
			in.own_hs = argv[i + 1];
			meta[2]   = argv[i + 2];
			i += 3;
		} else if (!strcmp(a, "--gs-meta") && i + 1 < argc) {
			meta_gs = argv[i + 1];
			i += 2;
		} else if (!strcmp(a, "--mem") && i + 1 < argc) {
			char* s     = strdup(argv[i + 1]);
			char* colon = strchr(s, ':');
			if (!colon) Die("--mem ADDR:FILE");
			*colon = 0;
			char*              end;
			unsigned long long addr = strtoull(s, &end, 0);
			if (*end || end == s) Die("--mem: bad address");
			struct stat sb;
			if (stat(colon + 1, &sb)) {
				char m[1024];
				snprintf(m, sizeof(m), "cannot stat %s", colon + 1);
				Die(m);
			}
			mem[in.nmem++] = (P4gMem){addr, (uint64_t)sb.st_size, colon + 1};
			i += 2;
		} else if ((!strcmp(a, "--vs-flat") || !strcmp(a, "--ps-flat") || !strcmp(a, "--gs-flat")) &&
		           i + 1 < argc) {
			const int st = !strcmp(a, "--ps-flat") ? 1 : !strcmp(a, "--gs-flat") ? 2 : 0;
			struct stat sb;
			if (stat(argv[i + 1], &sb)) {
				char m[1024];
				snprintf(m, sizeof(m), "cannot stat %s", argv[i + 1]);
				Die(m);
			}
			if (sb.st_size % 4) Die("--vs-flat/--ps-flat: size is not a multiple of 4");
			FILE* ff = fopen(argv[i + 1], "rb");
			if (!ff) Die("cannot read flat buffer");
			flat[st] = malloc((size_t)sb.st_size ? (size_t)sb.st_size : 1);
			if (!flat[st] || (sb.st_size && fread(flat[st], 1, (size_t)sb.st_size, ff) != (size_t)sb.st_size)) Die("cannot read flat buffer");
			fclose(ff);
			in.flat[st]  = flat[st];
			in.nflat[st] = (uint32_t)(sb.st_size / 4);
			i += 2;
		} else if (!strcmp(a, "--colour-target") && i + 1 < argc) {
			ct[in.ncolour_target++] = argv[i + 1];
			i += 2;
		} else if (i + 1 < argc && (!strcmp(a, "--regdb") || !strcmp(a, "--clear") || !strcmp(a, "--ref") ||
		                            !strcmp(a, "--compare") || !strcmp(a, "--linear-target") ||
		                            !strcmp(a, "--depth-target") || !strcmp(a, "--swizzled-target"))) {
			const char* v = argv[i + 1];
			if (!strcmp(a, "--clear")) in.clear = v;
			else if (!strcmp(a, "--ref")) in.ref = v;
			else if (!strcmp(a, "--compare")) compare = v;
			else if (!strcmp(a, "--linear-target")) in.linear_target = v;
			else if (!strcmp(a, "--depth-target")) in.depth_target = v;
			else if (!strcmp(a, "--swizzled-target")) in.swizzled_target = v;
			i += 2;
		} else {
			char m[512];
			snprintf(m, sizeof(m), "unknown option %s", a);
			Die(m);
		}
	}
	if (!in.own[0] || !in.own[1]) Die("--vs and --ps are needed");
	in.mem           = mem;
	in.colour_target = ct;
	in.state         = ReadKv(in.state_path);
	for (int st = 0; st < 2; st++) {
		char p[4096];
		snprintf(p, sizeof(p), "%s.txt", in.own[st]);
		in.own_txt[st] = ReadKv(p);
		in.meta[st]    = ReadKv(meta[st]);
	}
	if (in.own_hs) {
		char p[4096];
		snprintf(p, sizeof(p), "%s.txt", in.own_hs);
		in.own_hs_txt = ReadKv(p);
		in.meta_hs    = ReadKv(meta[2]);
	}
	if (meta_gs) in.meta_gs = ReadKv(meta_gs);
	P4gOutput out = {0};
	char      err[2048];
	if (p4g_build(&in, &out, err, sizeof(err))) Die(err);
	char p[4096];
	snprintf(p, sizeof(p), "%s.ib", in.outp);
	WriteFile(p, out.ib, out.nib * 4);
	snprintf(p, sizeof(p), "%s.table", in.outp);
	WriteFile(p, out.table, sizeof(out.table));
	snprintf(p, sizeof(p), "%s.map", in.outp);
	WriteFile(p, out.map.p, out.map.n);
	snprintf(p, sizeof(p), "%s.lst", in.outp);
	WriteFile(p, out.lst.p, out.lst.n);
	fwrite(out.report.p, 1, out.report.n, stdout);
	if (compare) {
		FILE* f = fopen(compare, "rb");
		if (!f) Die("cannot open the --compare IB");
		fseek(f, 0, SEEK_END);
		const long n = ftell(f);
		fseek(f, 0, SEEK_SET);
		uint32_t* w = malloc((size_t)n + 4);
		if (!w || fread(w, 1, (size_t)n, f) != (size_t)n) Die("cannot read the --compare IB");
		fclose(f);
		P4gText t = {0};
		p4g_compare(out.ib, out.nib, w, (size_t)n / 4, compare, &t);
		if (t.n) fwrite(t.p, 1, t.n, stdout);
		free(t.p);
		free(w);
	}
	p4g_free(&out);
	return 0;
}
