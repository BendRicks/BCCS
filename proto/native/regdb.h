// SPDX-License-Identifier: GPL-2.0-or-later
//
// Register database lookups: Mesa's gfx7.json / gfx10.json as C tables (native/gen_regdb.py ->
// regdb_tables.h). Lookups are by name, the way gfx/ps4gfx.py reads the JSON.

#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct {
	const char* name;
	uint8_t     lo, hi;
} RdbField;

typedef struct {
	const char* name;
	uint32_t    off;
	uint32_t    first, nfields;
} RdbReg;

// Sorted views of a table, built on first use (ps4gfx.c). A linear search over ~5000 registers per lookup cost
// the live path ~3 ms per draw (live path, part 2).
typedef struct {
	volatile int ready;
	uint32_t*    by_name; // register indices by (name, index)
	uint32_t*    by_off;  // register indices by (offset, index)
	uint32_t*    by_hash; // open-addressed name -> register index + 1
	uint32_t     hash_mask;
} RdbIndex;

typedef struct {
	const RdbReg*   regs;
	uint32_t        nregs;
	const RdbField* fields;
	RdbIndex*       idx;
} Rdb;

// The register `name`: the last mapping with that name, as ps4gfx.py's dict (built in order) keeps it; or NULL.
const RdbReg* RdbFind(const Rdb* db, const char* name);

// The first register name at byte offset `off` (ps4gfx's by_off), or NULL.
const RdbReg* RdbAt(const Rdb* db, uint32_t off);

static inline const RdbField* RdbField_(const Rdb* db, const RdbReg* r, const char* field) {
	if (!r) return NULL;
	for (uint32_t i = 0; i < r->nfields; i++)
		if (strcmp(db->fields[r->first + i].name, field) == 0) return &db->fields[r->first + i];
	return NULL;
}

static inline uint32_t RdbGet(uint32_t v, const RdbField* f) {
	const uint32_t w = f->hi - f->lo + 1u;
	return (v >> f->lo) & (w >= 32 ? 0xffffffffu : (1u << w) - 1u);
}

static inline uint32_t RdbMask(const RdbField* f) {
	const uint32_t w = f->hi - f->lo + 1u;
	return (w >= 32 ? 0xffffffffu : (1u << w) - 1u) << f->lo;
}
