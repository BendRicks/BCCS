// SPDX-License-Identifier: GPL-2.0-or-later
// See bcps_gpu.h.
#define _GNU_SOURCE
#include "bcps_gpu.h"

#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define VA_CMD 0x100000000ull
// The buffer's parts: programs, tables, clocks.
#define OFF_TABLE 0x100000u
#define OFF_FENCE 0x1F0000u
#define CMD_SIZE 0x200000u
// The commands have a buffer of their own, past every cache of the GPU. Its command processor reads them through the L2, which nobody empties between two lists: from an
// ordinary buffer it now and then got the end of the list before (ib_test.c), and with that "Illegal opcode in command stream" and a dead board (28 and 30 December 2026).
#define VA_LIST 0x108000000ull
#define LIST_SIZE 0x40000u
#ifndef LIST_KIND // GPU_GTT: as it was, for ib_test's kind of question
#define LIST_KIND GPU_LIST
#endif
#define BOS 256 // HelixSR and frame generation in one list name more than a hundred
static struct {
	int      fd;
	uint32_t ctx;
	Bo       cmd, list;
	uint32_t code, table, *ib, n, bo[BOS], nbo;
	bool     dirty, bad;
} g = {.fd = -1};

int GpuSay(const char* f, ...) {
	static int n;
	if (n++ > 40) return -1;
	va_list a;
	va_start(a, f);
	char b[300];
	vsnprintf(b, sizeof b, f, a);
	va_end(a);
	fprintf(stderr, "[screen] %s\n", b);
	return -1;
}
int GpuIo(unsigned long rq, void* arg) {
	int r;
	do r = ioctl(g.fd, rq, arg);
	while (r == -1 && (errno == EINTR || errno == EAGAIN));
	return r ? -errno : 0;
}

// ---- memory
static int Map(const Bo* b, uint32_t more) {
	struct drm_amdgpu_gem_va v = {.handle = b->handle, .operation = AMDGPU_VA_OP_MAP,
		.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE | more, .va_address = b->va, .map_size = b->size};
	return GpuIo(DRM_IOCTL_AMDGPU_GEM_VA, &v);
}
int GpuMap(Bo* b) { return Map(b, 0); }
int GpuMapPart(const Bo* b, uint64_t offset, bool on) {
	struct drm_amdgpu_gem_va v = {.handle = b->handle, .operation = on ? AMDGPU_VA_OP_MAP : AMDGPU_VA_OP_UNMAP, .flags = on ? AMDGPU_VM_PAGE_READABLE : 0, .va_address = b->va, .offset_in_bo = on ? offset : 0, .map_size = b->size};
	return GpuIo(DRM_IOCTL_AMDGPU_GEM_VA, &v);
}
void GpuFree(Bo* b) {
	if (!b->handle) return;
	if (b->cpu) munmap(b->cpu, b->size);
	struct drm_amdgpu_gem_va v = {.handle = b->handle, .operation = AMDGPU_VA_OP_UNMAP, .va_address = b->va, .map_size = b->size};
	(void)GpuIo(DRM_IOCTL_AMDGPU_GEM_VA, &v);
	struct drm_gem_close c = {.handle = b->handle};
	(void)GpuIo(DRM_IOCTL_GEM_CLOSE, &c);
	memset(b, 0, sizeof *b);
}
int GpuMake(Bo* b, uint64_t size, uint64_t va, int where, bool cpu) {
	memset(b, 0, sizeof *b);
	size = (size + 64 * KIB - 1) & ~(64 * KIB - 1);
	union drm_amdgpu_gem_create c = {.in = {.bo_size = size, .alignment = 64 * KIB, .domains = where == GPU_VRAM ? AMDGPU_GEM_DOMAIN_VRAM : AMDGPU_GEM_DOMAIN_GTT,
		.domain_flags = where == GPU_GTT_WC || where == GPU_LIST ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0}};
	int r = GpuIo(DRM_IOCTL_AMDGPU_GEM_CREATE, &c);
	if (r) return GpuSay("no %llu bytes: %s", (unsigned long long)size, strerror(-r));
	*b = (Bo){.handle = c.out.handle, .va = va, .size = size};
	if ((r = Map(b, where == GPU_LIST ? AMDGPU_VM_MTYPE_UC : 0))) return GpuFree(b), GpuSay("no address: %s", strerror(-r));
	if (cpu) {
		union drm_amdgpu_gem_mmap m = {.in = {.handle = b->handle}};
		void* p = GpuIo(DRM_IOCTL_AMDGPU_GEM_MMAP, &m) ? MAP_FAILED : mmap(NULL, b->size, PROT_READ | PROT_WRITE, MAP_SHARED, g.fd, (off_t)m.out.addr_ptr);
		if (p == MAP_FAILED) return GpuFree(b), GpuSay("not mapped");
		b->cpu = p;
	}
	return 0;
}
int GpuOpen(void) {
	if (g.fd >= 0) return 0;
	g.fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (g.fd < 0) return GpuSay("/dev/dri/renderD128: %s", strerror(errno));
	union drm_amdgpu_ctx x = {.in = {.op = AMDGPU_CTX_OP_ALLOC_CTX}};
	if (GpuIo(DRM_IOCTL_AMDGPU_CTX, &x)) return GpuSay("no GPU context");
	g.ctx = x.out.alloc.ctx_id;
	return GpuMake(&g.cmd, CMD_SIZE, VA_CMD, GPU_GTT, true) || GpuMake(&g.list, LIST_SIZE, VA_LIST, LIST_KIND, true) ? -1 : 0;
}
void GpuClose(void) {
	if (g.fd < 0) return;
	GpuFree(&g.cmd), GpuFree(&g.list);
	close(g.fd);
	memset(&g, 0, sizeof g);
	g.fd = -1;
}

// ---- commands
static void Put(uint32_t v) { g.ib[g.n++] = v; }
static void Packet(uint32_t op, uint32_t n, const uint32_t* v) {
	Put(3u << 30 | (n - 1) << 16 | op << 8);
	for (uint32_t i = 0; i < n; i++) Put(v[i]);
}
static void Regs(uint32_t reg, uint32_t n, const uint32_t* v) { // compute registers
	Put(3u << 30 | n << 16 | 0x76u << 8 | 1u << 1), Put((reg - 0xb000u) / 4);
	for (uint32_t i = 0; i < n; i++) Put(v[i]);
}
static void Acquire(uint32_t gcr) { Packet(0x58, 7, (uint32_t[]){0, 0xFFFFFFFFu, 0xFF, 0, 0, 0xA, gcr}); }
void GpuUse(const Bo* b) {
	if (b->next) GpuUse(b->next);
	for (uint32_t i = 0; i < g.nbo; i++)
		if (g.bo[i] == b->handle) return;
	if (g.nbo == BOS) g.bad = true;
	else g.bo[g.nbo++] = b->handle;
}
void GpuBegin(void) {
	g.ib = (uint32_t*)g.list.cpu, g.n = g.table = g.nbo = 0, g.dirty = g.bad = false;
	GpuUse(&g.cmd), GpuUse(&g.list);
	memset(g.cmd.cpu + OFF_FENCE, 0, 64);
	const uint64_t t = g.cmd.va + OFF_FENCE;
	Packet(0x40, 5, (uint32_t[]){9u | 5u << 8 | 1u << 16 | 1u << 20, 0, 0, (uint32_t)t, (uint32_t)(t >> 32)}); // COPY_DATA: the clock
	Acquire(0xC3B1); // everything, L2 too: other queues and the processor have written
}
void GpuBarrier(void) { g.dirty = true; }
static void Barrier(void) {
	// Everything, the L2 too. The shaders' own caches alone (0x381) would do and cost the same here; with that the end of a list was once
	// not written when the list was reported done, and once the ring never came back (28 December 2026).
	if (!g.dirty) return;
	Packet(0x46, 1, (uint32_t[]){7u | 4u << 8}); // CS_PARTIAL_FLUSH
	Acquire(0xC3B1);
	g.dirty = false;
}
void GpuMark(int n) {
	const uint64_t t = g.cmd.va + OFF_FENCE + 8u * (uint32_t)n;
	Packet(0x46, 1, (uint32_t[]){7u | 4u << 8});
	Packet(0x40, 5, (uint32_t[]){9u | 5u << 8 | 1u << 16 | 1u << 20, 0, 0, (uint32_t)t, (uint32_t)(t >> 32)});
}
void (*GpuSent)(void);
int GpuEnd(void) {
	const uint64_t t = g.cmd.va + OFF_FENCE + 56;
	Packet(0x46, 1, (uint32_t[]){7u | 4u << 8});
	Packet(0x49, 7, (uint32_t[]){0x400500u | 0x14u | 0x203000u, 0x63000000u, (uint32_t)t, (uint32_t)(t >> 32), 0, 0, 0}); // caches out, the clock
	while (g.n % 8) Put(0xFFFF1000u);
	if (g.bad || g.n * 4 > LIST_SIZE) return GpuSay("too much for one list of commands");
	__sync_synchronize();
	struct drm_amdgpu_bo_list_entry e[BOS];
	for (uint32_t i = 0; i < g.nbo; i++) e[i] = (struct drm_amdgpu_bo_list_entry){g.bo[i], 0};
	struct drm_amdgpu_bo_list_in list = {.operation = ~0u, .list_handle = ~0u, .bo_number = g.nbo, .bo_info_size = sizeof e[0], .bo_info_ptr = (uintptr_t)e};
	struct drm_amdgpu_cs_chunk_ib ib = {.va_start = g.list.va, .ib_bytes = g.n * 4, .ip_type = AMDGPU_HW_IP_COMPUTE};
	struct drm_amdgpu_cs_chunk ch[2] = {{AMDGPU_CHUNK_ID_IB, sizeof ib / 4, (uintptr_t)&ib}, {AMDGPU_CHUNK_ID_BO_HANDLES, sizeof list / 4, (uintptr_t)&list}};
	uint64_t at[2] = {(uintptr_t)&ch[0], (uintptr_t)&ch[1]};
	union drm_amdgpu_cs cs = {.in = {.ctx_id = g.ctx, .num_chunks = 2, .chunks = (uintptr_t)at}};
	int r = GpuIo(DRM_IOCTL_AMDGPU_CS, &cs);
	if (!r && GpuSent) GpuSent();
	if (!r) {
		struct timespec now;
		clock_gettime(CLOCK_MONOTONIC, &now);
		union drm_amdgpu_wait_cs w = {.in = {.handle = cs.out.handle, .timeout = (uint64_t)(now.tv_sec + 4) * 1000000000ull + (uint64_t)now.tv_nsec, .ip_type = AMDGPU_HW_IP_COMPUTE, .ctx_id = g.ctx}};
		r = GpuIo(DRM_IOCTL_AMDGPU_WAIT_CS, &w);
		if (!r && w.out.status) r = -ETIME;
	}
	if (!r) return 0;
	if (r != -ETIME) { // after a reset of the GPU the context is dead: a new one for the next picture
		union drm_amdgpu_ctx x = {.in = {.op = AMDGPU_CTX_OP_FREE_CTX, .ctx_id = g.ctx}};
		(void)GpuIo(DRM_IOCTL_AMDGPU_CTX, &x);
		x = (union drm_amdgpu_ctx){.in = {.op = AMDGPU_CTX_OP_ALLOC_CTX}};
		if (!GpuIo(DRM_IOCTL_AMDGPU_CTX, &x)) g.ctx = x.out.alloc.ctx_id;
	}
	return GpuSay("the GPU did not do it: %s", strerror(-r));
}
double GpuMs(int from, int to) {
	const volatile uint64_t* q = (const volatile uint64_t*)(g.cmd.cpu + OFF_FENCE);
	if (!q[from] || q[to] < q[from]) { // not seen with the full barrier; a wrong number would spoil the mean of ten seconds
		static int n;
		if (n++ < 10) GpuSay("clock %d is %llu, clock %d is %llu", from, (unsigned long long)q[from], to, (unsigned long long)q[to]);
		return 0;
	}
	return (double)(q[to] - q[from]) / 1e5; // 100 MHz
}

// ---- what the programs see
static const struct { uint32_t fmt, sel, bpe; } kFormat[G_FORMATS] = {[G_RGBA8] = {56, 0xfac, 4}, [G_BGRA8] = {56, 0xf2e, 4}, [G_BGR10A2] = {50, 0xf2e, 4},
	[G_RGBA16F] = {71, 0xfac, 8}, [G_RGB10A2] = {50, 0xfac, 4}, [G_RG32F] = {64, 0x22c, 8}, [G_R32F] = {22, 0x204, 4}, [G_R32UI] = {20, 0x204, 4},
	[G_RG16F] = {29, 0x22c, 4}, [G_R8] = {1, 0x204, 1}, [G_RG8] = {14, 0x22c, 2}, [G_R16F] = {13, 0x204, 2}, [G_RGBA32F] = {77, 0xfac, 16},
	[G_R8UI] = {5, 0x204, 1}, [G_RG16I] = {28, 0x22c, 4}, [G_RG16UI] = {27, 0x22c, 4}, [G_R16UI] = {11, 0x204, 2}, [G_R11G11B10F] = {36, 0x3ac, 4},
	[G_RGBA16] = {65, 0xfac, 8}, [G_RG8UI] = {18, 0x22c, 2}, [G_R16] = {7, 0x204, 2}, [G_RG16] = {23, 0x22c, 4}, [G_BC7] = {181, 0xfac, 16}, [G_BC7_A] = {181, 0x3ff, 16}}; // of BC7 a block
uint32_t GpuBpe(GpuFormat f) { return kFormat[f].bpe; }
uint64_t GpuImageSize(uint32_t w, uint32_t h, uint32_t sw, GpuFormat f) {
	const uint32_t b = kFormat[f].bpe;
	if (!sw) return (uint64_t)((w * b + 255) & ~255u) * h;
	const uint32_t k = b == 1 ? 0 : b == 2 ? 1 : b == 4 ? 2 : b == 8 ? 3 : 4, bw = 256u >> k / 2, bh = 256u >> (k + 1) / 2;
	return (uint64_t)((w + bw - 1) & ~(bw - 1)) * ((h + bh - 1) & ~(bh - 1)) * b;
}
uint64_t GpuLevelsSize(uint32_t w, uint32_t h, uint32_t levels, GpuFormat f) { // as the GPU counts: addrlib's HwlComputeSurfaceInfoLinear
	uint64_t n = 0;
	for (uint32_t i = 0; i < levels; i++) n += GpuImageSize((w + (1u << i) - 1) >> i, (h + (1u << i) - 1) >> i, 0, f);
	return n;
}
void GpuTexture(const Img* i, uint32_t d[8]) {
	const uint64_t va = i->bo->va + i->at;
	d[0] = (uint32_t)(va >> 8);
	d[1] = (uint32_t)(va >> 40) | kFormat[i->format].fmt << 20 | ((i->w - 1) & 3u) << 30;
	d[2] = (i->w - 1) >> 2 | (i->h - 1) << 14 | 1u << 31;
	d[3] = kFormat[i->format].sel | i->sw << 20 | 9u << 28; // 2D
	d[4] = d[5] = d[6] = d[7] = 0;
	if (i->levels > 1) d[3] |= i->first << 12 | i->last << 16, d[5] = (i->levels - 1) << 4;
	GpuUse(i->bo);
}
void GpuBuffer(uint64_t va, uint32_t bytes, uint32_t d[4]) {
	d[0] = (uint32_t)va, d[1] = (uint32_t)(va >> 32), d[2] = bytes, d[3] = 0xfacu | 20u << 12 | 1u << 24 | 3u << 28; // raw, 32_UINT, checked by bytes
}
void GpuSampler(bool linear, bool edge, uint32_t d[4]) {
	const uint32_t c = edge ? 2 : 0;
	d[0] = c | c << 3 | c << 6, d[1] = 0xFFFu << 12, d[2] = linear ? 1u << 20 | 1u << 22 : 0, d[3] = 0;
}
uint8_t* GpuTable(uint32_t bytes, uint64_t* va) {
	const uint32_t at = OFF_TABLE + g.table;
	bytes = (bytes + 255) & ~255u;
	if (at + bytes > OFF_FENCE) return g.bad = true, *va = g.cmd.va + OFF_TABLE, g.cmd.cpu + OFF_TABLE;
	g.table += bytes, *va = g.cmd.va + at;
	return g.cmd.cpu + at;
}
int GpuProgram(GpuProg* p) {
	const uint32_t bytes = (p->bytes + 256 + 255) & ~255u; // the GPU reads ahead
	if (p->va) return 0;
	if (g.code + bytes > OFF_TABLE) return GpuSay("no room for a program of %u bytes", p->bytes);
	memcpy(g.cmd.cpu + g.code, p->c, p->bytes);
	p->va = g.cmd.va + g.code, g.code += bytes;
	return 0;
}
void GpuCopy(uint64_t from, uint64_t to, uint32_t bytes) { // DMA_DATA through the L2
	Barrier();
	for (uint32_t n; bytes; bytes -= n, from += n, to += n) {
		n = bytes > 0x3ffff00u ? 0x3ffff00u : bytes;
		Packet(0x50, 6, (uint32_t[]){3u << 29 | 3u << 20 | 1u << 31, (uint32_t)from, (uint32_t)(from >> 32), (uint32_t)to, (uint32_t)(to >> 32), n});
	}
	g.dirty = true;
}
void GpuFill(uint64_t to, uint32_t value, uint32_t bytes) {
	Barrier();
	for (uint32_t n; bytes; bytes -= n, to += n) {
		n = bytes > 0x3ffff00u ? 0x3ffff00u : bytes;
		Packet(0x50, 6, (uint32_t[]){2u << 29 | 3u << 20 | 1u << 31, value, 0, (uint32_t)to, (uint32_t)(to >> 32), n});
	}
	g.dirty = true;
}
void GpuDispatch(const GpuProg* p, uint64_t table, uint32_t x, uint32_t y, uint32_t z) {
	Barrier();
	Regs(0xb830, 2, (uint32_t[]){(uint32_t)(p->va >> 8), (uint32_t)(p->va >> 40)});
	Regs(0xb848, 2, p->rsrc);
	Regs(0xb8a0, 1, p->rsrc + 2);
	Regs(0xb854, 1, (uint32_t[]){0}), Regs(0xb860, 1, (uint32_t[]){0});
	Regs(0xb858, 2, (uint32_t[]){~0u, ~0u}), Regs(0xb864, 2, (uint32_t[]){~0u, ~0u});
	Regs(0xb810, 3, (uint32_t[]){0, 0, 0}), Regs(0xb81c, 3, p->group);
	Regs(0xb900, 2, (uint32_t[]){(uint32_t)table, (uint32_t)(table >> 32)});
	Put(3u << 30 | 3u << 16 | 0x15u << 8 | 1u << 1); // DISPATCH_DIRECT
	Put(x), Put(y), Put(z), Put(1u | 1u << 2 | 1u << 6 | (p->wave32 ? 1u << 15 : 0));
}
