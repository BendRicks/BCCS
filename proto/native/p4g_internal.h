// SPDX-License-Identifier: GPL-2.0-or-later
//
// What the native library's files share and the API does not show.

#pragma once
#include "ps4gfx.h"
#include "regdb.h"

const Rdb* p4g_rdb_gfx7(void);
const Rdb* p4g_rdb_gfx10(void);
void       p4g_text_append(P4gText* t, const char* s, size_t n);
void       p4g_text_printf(P4gText* t, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
