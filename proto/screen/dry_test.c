// dry_test: every list of commands of the screen (bcps_screen.c), checked without a GPU: the driver, the X server's side and the
// clock are made up here. Each packet is one we know, each program and descriptor lies in memory that is mapped and in the list
// of its submission, nothing is given back while a list runs. Exit 0: all right. The same frames as screen_test.
#define _GNU_SOURCE
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
static int DryIoctl(int fd, unsigned long rq, void* arg);
#define ioctl DryIoctl
#include "bcps_gpu.c"
#include "bcps_screen.c"
#undef ioctl

static struct { uint64_t size, va, mapped; int fd; bool on; } bo[512];
static int      nbo = 1, bad;
static uint32_t lists, dispatches, most;
static void Wrong(const char* f, ...) { va_list a; va_start(a, f); if (bad++ < 30) printf("list %u: ", lists), vprintf(f, a), puts(""); va_end(a); }
static uint32_t listed[256], nlisted;
static bool In(const char* what, uint64_t va, uint64_t n) {
	for (int i = 1; i < nbo; i++)
		if (bo[i].on && bo[i].mapped && va >= bo[i].va && va + n <= bo[i].va + bo[i].mapped) {
			for (uint32_t k = 0; k < nlisted; k++) if (listed[k] == (uint32_t)i) return true;
			return Wrong("%s at %#llx: buffer %d is not in the list", what, (unsigned long long)va, i), false;
		}
	return Wrong("%s at %#llx + %#llx is not mapped", what, (unsigned long long)va, (unsigned long long)n), false;
}
static uint32_t* Cpu(uint64_t va) { return va - g.list.va < g.list.size ? (uint32_t*)(g.list.cpu + (va - g.list.va)) : (uint32_t*)(g.cmd.cpu + (va - g.cmd.va)); }
static void Texture(const char* what, const uint32_t* t) {
	const uint32_t w = (t[1] >> 30 | (t[2] & 0xfff) << 2) + 1, h = (t[2] >> 14 & 0xffff) + 1, sw = t[3] >> 20 & 31;
	const uint64_t va = ((uint64_t)(t[1] & 0xff) << 32 | t[0]) << 8;
	uint64_t n = 0;
	for (int f = 0; f < G_FORMATS; f++) if (kFormat[f].fmt == (t[1] >> 20 & 0x1ff)) n = GpuImageSize(w, h, sw, (GpuFormat)f);
	if (!n || (sw && sw != 27)) Wrong("%s: format or mode", what);
	In(what, va, n);
}
static void Check(const uint32_t* ib, uint32_t n) {
	uint32_t sh[0x400] = {0};
	bool waited = true;
	for (uint32_t i = 0; i < n;) {
		if (ib[i] == 0xFFFF1000u) { i++; continue; }
		const uint32_t op = ib[i] >> 8 & 0xff, c = (ib[i] >> 16 & 0x3fff) + 1, *v = ib + i + 1;
		if (ib[i] >> 30 != 3 || i + 1 + c > n) { Wrong("word %u is no packet: %08x", i, ib[i]); return; }
		if (op == 0x76) for (uint32_t k = 1; k < c; k++) sh[(v[0] & 0xffff) + k - 1] = v[k];
		else if (op == 0x15) {
#define R(a) sh[((a) - 0xb000) / 4]
			const uint64_t pc = ((uint64_t)R(0xb834) << 32 | R(0xb830)) << 8, tab = (uint64_t)R(0xb904) << 32 | R(0xb900);
			int p = -1;
			for (int k = 0; k < P_N; k++) if (prog[k].va == pc) p = k;
			if (p < 0) { Wrong("no program at %#llx", (unsigned long long)pc); i += c + 1; continue; }
			if (memcmp(Cpu(pc), prog[p].c, prog[p].bytes)) Wrong("program %d is damaged", p);
			for (int k = 0; k < 3; k++) if (R(0xb81c + 4 * k) != prog[p].group[k]) Wrong("size of a group");
			if (R(0xb848) != prog[p].rsrc[0] || R(0xb84c) != prog[p].rsrc[1] || R(0xb8a0) != prog[p].rsrc[2]) Wrong("registers of program %d", p);
			if (!waited) Wrong("program %d does not wait for the one before", p);
			if (!v[0] || !v[1] || v[2] != 1 || v[0] > 1024 || v[1] > 1024) Wrong("%u x %u x %u groups", v[0], v[1], v[2]);
			if (In("table", tab, 0x200)) {
				const uint32_t* t = Cpu(tab);
				if (p != P_OVER) Texture("input", t);
				Texture("output", t + 16);
				In("constants", (uint64_t)t[25] << 32 | t[24], t[26]);
				if (p == P_OVER) In("windows", (uint64_t)(t[33] & 0xffff) << 32 | t[32], t[34]);
			}
			waited = false, dispatches++;
		} else if (op == 0x46) { if (v[0] != (7u | 4u << 8)) Wrong("event %08x", v[0]); waited = true; }
		else if (op == 0x40) In("clock", (uint64_t)v[4] << 32 | v[3], 8);
		else if (op == 0x49) In("end", (uint64_t)v[3] << 32 | v[2], 8);
		else if (op != 0x58) Wrong("packet %02x", op);
		i += c + 1;
	}
}
static int DryIoctl(int fd, unsigned long rq, void* arg) {
	(void)fd;
	if (rq == DRM_IOCTL_AMDGPU_GEM_CREATE) {
		union drm_amdgpu_gem_create* c = arg;
		const uint64_t z = c->in.bo_size;
		if (nbo == 512) return errno = ENOMEM, -1;
		bo[nbo].size = z, bo[nbo].on = true, bo[nbo].fd = memfd_create("bo", 0);
		if (ftruncate(bo[nbo].fd, (off_t)z)) return -1;
		c->out.handle = (uint32_t)nbo++;
	} else if (rq == DRM_IOCTL_AMDGPU_GEM_VA) {
		struct drm_amdgpu_gem_va* v = arg;
		if (v->operation == AMDGPU_VA_OP_MAP) {
			for (int i = 1; i < nbo; i++) if (bo[i].on && bo[i].mapped && v->va_address < bo[i].va + bo[i].mapped && bo[i].va < v->va_address + v->map_size) return Wrong("addresses taken twice"), errno = EINVAL, -1;
			if (v->map_size > bo[v->handle].size) Wrong("more is mapped than there is");
			bo[v->handle].va = v->va_address, bo[v->handle].mapped = v->map_size;
		} else bo[v->handle].mapped = 0;
	} else if (rq == DRM_IOCTL_AMDGPU_GEM_MMAP) {
		union drm_amdgpu_gem_mmap* m = arg;
		const uint32_t h = m->in.handle;
		dup2(bo[h].fd, g.fd); // the caller maps G.FD
		m->out.addr_ptr = 0;
	} else if (rq == DRM_IOCTL_GEM_CLOSE) {
		struct drm_gem_close* c = arg;
		if (bo[c->handle].mapped) Wrong("closed while mapped");
		close(bo[c->handle].fd), bo[c->handle].on = false;
	} else if (rq == DRM_IOCTL_AMDGPU_CTX) ((union drm_amdgpu_ctx*)arg)->out.alloc.ctx_id = 1;
	else if (rq == DRM_IOCTL_AMDGPU_CS) {
		const union drm_amdgpu_cs* cs = arg;
		const uint64_t* at = (const uint64_t*)(uintptr_t)cs->in.chunks;
		nlisted = 0;
		for (uint32_t i = 0; i < cs->in.num_chunks; i++) {
			const struct drm_amdgpu_cs_chunk* c = (const void*)(uintptr_t)at[i];
			if (c->chunk_id != AMDGPU_CHUNK_ID_BO_HANDLES) continue;
			const struct drm_amdgpu_bo_list_in* l = (const void*)(uintptr_t)c->chunk_data;
			const struct drm_amdgpu_bo_list_entry* e = (const void*)(uintptr_t)l->bo_info_ptr;
			for (uint32_t k = 0; k < l->bo_number; k++) listed[nlisted++] = e[k].bo_handle;
		}
		for (uint32_t i = 0; i < cs->in.num_chunks; i++) {
			const struct drm_amdgpu_cs_chunk* c = (const void*)(uintptr_t)at[i];
			if (c->chunk_id != AMDGPU_CHUNK_ID_IB) continue;
			const struct drm_amdgpu_cs_chunk_ib* b = (const void*)(uintptr_t)c->chunk_data;
			if (In("commands", b->va_start, b->ib_bytes)) Check(Cpu(b->va_start), b->ib_bytes / 4);
			if (b->ib_bytes > most) most = b->ib_bytes;
		}
		lists++;
		((union drm_amdgpu_cs*)arg)->out.handle = lists;
	} else if (rq == DRM_IOCTL_AMDGPU_WAIT_CS) ((union drm_amdgpu_wait_cs*)arg)->out.status = 0;
	else return errno = EINVAL, -1;
	return 0;
}
// The X server's part that Show uses.
int xcb_connection_has_error(xcb_connection_t* c) { (void)c; return 0; }
xcb_generic_event_t* xcb_poll_for_special_event(xcb_connection_t* c, xcb_special_event_t* e) { (void)c, (void)e; return NULL; }
int xcb_flush(xcb_connection_t* c) { (void)c; return 1; }
xcb_void_cookie_t xcb_free_pixmap(xcb_connection_t* c, xcb_pixmap_t p) { (void)c, (void)p; return (xcb_void_cookie_t){0}; }
xcb_void_cookie_t xcb_present_pixmap(xcb_connection_t* c, xcb_window_t w, xcb_pixmap_t p, uint32_t sr, xcb_xfixes_region_t a, xcb_xfixes_region_t b, int16_t x, int16_t y, xcb_randr_crtc_t t, xcb_sync_fence_t f, xcb_sync_fence_t i, uint32_t o,
                                     uint64_t m, uint64_t d, uint64_t r, uint32_t n, const xcb_present_notify_t* q) {
	(void)c, (void)w, (void)sr, (void)a, (void)b, (void)x, (void)y, (void)t, (void)f, (void)i, (void)o, (void)m, (void)d, (void)r, (void)n, (void)q;
	for (int k = 0; k < SCREENS; k++) if (s.screen[k].pixmap != p) s.screen[k].busy = false; // shown: the ones before are free
	return (xcb_void_cookie_t){0};
}
static void Size(uint32_t w, uint32_t h) {
	for (int i = 0; i < SCREENS; i++) GpuFree(&s.screen[i].bo);
	GpuFree(&s.keep);
	s.last = NULL, s.under[2] = 0, s.sw = TILED, s.pitch = (w + 127) & ~127u, s.w = w, s.h = h;
	for (int i = 0; i < SCREENS; i++) GpuMake(&s.screen[i].bo, (uint64_t)s.pitch * ((h + 127) & ~127u) * 4, VA_SCREEN + (uint64_t)i * 0x10000000ull, GPU_VRAM, false), s.screen[i].pixmap = (uint32_t)i + 1, s.screen[i].busy = false;
}
int main(void) {
	enum { W = 1280, H = 720 };
	uint32_t* px = calloc(W * H, 4);
	uint32_t* ov = calloc(3840 * 2160, 4);
	uint8_t*  grab = malloc(3840 * 2160 * 4);
	g.fd = memfd_create("dev", 0), g.ctx = 1;
	GpuMake(&g.cmd, CMD_SIZE, VA_CMD, GPU_GTT, true), GpuMake(&g.list, LIST_SIZE, VA_LIST, GPU_LIST, true);
	for (int i = 0; i < P_N; i++) if (GpuProgram(&prog[i])) return 1;
	s.open = s.upscale = true, s.sharp = 0.76f, s.x = (xcb_connection_t*)&s;
	static const uint32_t size[][2] = {{3840, 2160}, {1920, 1080}, {2560, 1440}, {1280, 800}, {1281, 723}};
	for (int z = 0; z < 5; z++) {
		const uint32_t w = size[z][0], h = size[z][1];
		Size(w, h);
		const BcpsScreenOver over[2] = {{ov, w, 200, 100, 500, 200, 0}, {ov, w, 0, 0, w, h, 7}};
		for (int n = 0; n < 90; n++) {
			const BcpsScreenPic p = {(uint64_t)n + 1, px, W, H, W, H, 0, BCPS_SCREEN_RGBA8, BCPS_SCREEN_SRGB, 0};
			if (bcps_screen_show(&p, w, h, n & 64 ? over + (n & 1) : NULL, n % 10 == 0 ? grab : NULL) != 1) Wrong("not shown");
			if (n == 60 || n == 80) for (int k = 0; k < 6; k++) if (bcps_screen_again(w, h, k & 1 ? over : NULL, grab) != 1) Wrong("not shown again");
		}
	}
	printf("%u lists, %u programs run, the longest %u bytes, %d wrong\n", lists, dispatches, most, bad);
	return bad != 0;
}
