// SPDX-License-Identifier: GPL-2.0-or-later
//
// ps4state DDIR OUT: draw_replay.py's "state" step (DDIR/regs.bin + DDIR/draw.txt -> OUT.ps4) through the C
// library, for checking it against the Python. Prints what draw_replay prints; errors as its die().

#define _GNU_SOURCE
#include <dirent.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "ps4state.h"

static _Noreturn void Die(const char* msg) {
	fprintf(stderr, "draw_replay: %s\n", msg);
	exit(1);
}

typedef struct {
	uint64_t a, n;
} Region;
typedef struct {
	Region* r;
	int     n;
} Regions;

// The capture's before/<hexaddr>.bin files: a region is readable when one file holds all of it.
static bool InCapture(void* user, uint64_t addr, uint64_t size) {
	const Regions* rs = user;
	for (int i = 0; i < rs->n; i++)
		if (rs->r[i].a <= addr && addr + size <= rs->r[i].a + rs->r[i].n) return true;
	return false;
}

static uint64_t Kv(const char* line, const char* key, bool* found) {
	char pat[64];
	snprintf(pat, sizeof(pat), " %s ", key);
	const char* p = strstr(line, pat);
	if (!p) return 0;
	*found = true;
	return strtoull(p + strlen(pat), NULL, 0);
}

int main(int argc, char** argv) {
	if (argc != 3) Die("usage: ps4state DDIR OUT");
	char ddir[4096];
	snprintf(ddir, sizeof(ddir), "%s", argv[1]);
	for (size_t l = strlen(ddir); l > 1 && ddir[l - 1] == '/'; l--) ddir[l - 1] = 0;
	char path[8192];
	snprintf(path, sizeof(path), "%s/regs.bin", ddir);
	FILE* f = fopen(path, "rb");
	if (!f) Die("cannot open regs.bin");
	fseek(f, 0, SEEK_END);
	const long sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	uint32_t* regs = malloc((size_t)sz);
	if (!regs || fread(regs, 1, (size_t)sz, f) != (size_t)sz) Die("cannot read regs.bin");
	fclose(f);

	P4gDraw d = {0};
	snprintf(path, sizeof(path), "%s/draw.txt", ddir);
	f = fopen(path, "r");
	if (!f) Die("cannot open draw.txt");
	char*  line = NULL;
	size_t cap  = 0;
	bool   have_draw = false;
	while (getline(&line, &cap, f) >= 0) {
		bool x = false;
		if (!strncmp(line, "draw ", 5)) {
			have_draw       = true;
			d.indexed       = Kv(line, "indexed", &x) != 0;
			d.index_offset  = (uint32_t)Kv(line, "index_offset", &x);
			d.num_indices   = (uint32_t)Kv(line, "num_indices", &x);
			d.num_instances = (uint32_t)Kv(line, "num_instances", &x);
			d.initiator     = (uint32_t)Kv(line, "initiator", &x);
		} else if (!strncmp(line, "index ", 6)) {
			d.index_base     = Kv(line, "base", &x);
			d.index_type     = (uint32_t)Kv(line, "type", &x);
			d.index_size     = (uint32_t)Kv(line, "size", &x);
			d.max_index_size = (uint32_t)Kv(line, "max_index_size", &x);
		}
	}
	free(line);
	fclose(f);
	if (!have_draw) Die("draw.txt has no draw line");

	Regions rs = {0};
	snprintf(path, sizeof(path), "%s/before", ddir);
	DIR* dir = opendir(path);
	if (dir) {
		for (struct dirent* e; (e = readdir(dir));) {
			const size_t l = strlen(e->d_name);
			if (l < 5 || strcmp(e->d_name + l - 4, ".bin")) continue;
			char fp[8448];
			snprintf(fp, sizeof(fp), "%s/%s", path, e->d_name);
			struct stat st;
			if (stat(fp, &st)) continue;
			rs.r              = realloc(rs.r, sizeof(Region) * (size_t)(rs.n + 1));
			rs.r[rs.n].a      = strtoull(e->d_name, NULL, 16);
			rs.r[rs.n++].n    = (uint64_t)st.st_size;
		}
		closedir(dir);
	}

	char header[8192], outname[4096], err[1024];
	snprintf(header, sizeof(header), "%s: PS4 (gfx7) registers before the draw, from regs.bin (draw_replay.py)", ddir);
	snprintf(outname, sizeof(outname), "%s.ps4", argv[2]);
	P4gText state = {0}, report = {0};
	if (p4g_state(regs, (size_t)sz / 4, &d, header, outname, InCapture, &rs, &state, &report, err, sizeof(err)))
		Die(err);
	f = fopen(outname, "w");
	if (!f || fwrite(state.p, 1, state.n, f) != state.n || fclose(f)) Die("cannot write the state");
	fputs(report.p, stdout);
	return 0;
}
