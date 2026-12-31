// SPDX-License-Identifier: GPL-2.0-or-later
// In place of ../helix for a program that shows pictures without their scene and loads nobody's upscaler.
#include "../helix/fg.h"
#include "../helix/hx.h"

Hx*  hx_create(const HxInfo* i, char* e, size_t n) { (void)i, (void)e, (void)n; return NULL; }
void hx_destroy(Hx* h) { (void)h; }
int  hx_record(Hx* h, const HxFrame* f, char* e, size_t n) { (void)h, (void)f, (void)e, (void)n; return -1; }
int  hx_scene(Hx* h, const HxFrame* f, char* e, size_t n) { (void)h, (void)f, (void)e, (void)n; return -1; }
void hx_pictures(Hx* h, Img* d, Img* m) { (void)h, (void)d, (void)m; }
const char* hx_version(const Hx* h) { (void)h; return ""; }
Fg*  fg_create(const FgInfo* i, char* e, size_t n) { (void)i, (void)e, (void)n; return NULL; }
void fg_destroy(Fg* f) { (void)f; }
int  fg_record(Fg* f, const FgFrame* n, char* e, size_t l) { (void)f, (void)n, (void)e, (void)l; return -1; }
const char* fg_version(const Fg* f) { (void)f; return ""; }
