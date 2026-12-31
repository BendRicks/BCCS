// PS4 native prototype, graphics: one draw of a recompiled PS4 VS + PS on the BC-250's gfx ring with raw amdgpu
// ioctls (no Vulkan), compared with RADV's reference image.
//
//   ps4_draw PREFIX [--dry]
//
// PREFIX.map (gfx/ib2native.py) lists the buffers: their GPU addresses, sizes and contents (shader code, the
// descriptor set, guest memory), the colour target and the fence. PREFIX.ib is the command stream: RADV's own
// packets for the reference draw, with every address moved to these buffers. This program only maps the buffers,
// checks that every address the IB can reach is one of them, submits, waits and compares; it builds no PM4.
// --dry does everything except the submission.
//
// "image SLOT GUEST_VA T#x8" + "tiling SLOT ..." and "sampler SLOT S#x4" lines (gfx/ps4gfx.py) put gfx10
// descriptors into the table's 32-byte slot SLOT: a tiled PS4 image is detiled on the CPU into our own
// linear copy (run/gcn_tiling.h), the T# and S# converted as the compute runner does (run/gfx10_desc.h).
//
// "depth VA W H BPE CLEAR SIZE RAW" (ps4gfx, a depth buffer): the buffer at VA starts as CLEAR in every texel (a
// constant, so its gfx10 swizzle does not matter) and is saved to RAW after the draw, as the GPU left it;
// aco/ps4_dsurf compare turns it into linear depth and compares it with RADV's (BPE 2: Z_16, 4: Z_32_FLOAT).
// "stencil VA CLEAR" adds its stencil plane at VA (inside the depth buffer), every byte CLEAR.
// "colour MRT VA W H BPE HEXCLEAR SIZE RAW" is the same for a swizzled gfx10 colour target of MRT slot MRT (up to
// 8), every texel starting as the BPE bytes HEXCLEAR (ps4_dsurf color compare). Without a "target" or "colour"
// line the draw has no colour target (depth only).
//
// Device, buffer and submission helpers follow KytyPS5-Native's tools/bc250-native-probe/probe.c (GPL-2.0-only).

#define _GNU_SOURCE
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "gcn_tiling.h"
#include "gfx10_desc.h"

#define KiB ((uint64_t)1024)
#define MAX_BOS 64
#define SHADOW_VA 0x0090000000ull // our linear copies of tiled images

typedef struct {
	int      fd;
	uint32_t ctx;
} Device;

typedef struct {
	char     name[64];
	uint32_t handle;
	uint64_t size, va;
	void*    cpu;
} Bo;

static int Ioctl(int fd, unsigned long req, void* arg) {
	int r;
	do {
		r = ioctl(fd, req, arg);
	} while (r == -1 && (errno == EINTR || errno == EAGAIN));
	return r == -1 ? -errno : 0;
}

static void Die(const char* what, int r) {
	fprintf(stderr, "ps4_draw: %s: %s\n", what, r < 0 ? strerror(-r) : "failed");
	exit(1);
}

static void DeviceOpen(Device* d, const char* path) {
	memset(d, 0, sizeof(*d));
	d->fd = open(path, O_RDWR | O_CLOEXEC);
	if (d->fd < 0) Die(path, -errno);
	union drm_amdgpu_ctx ctx = {0};
	ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
	int r     = Ioctl(d->fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
	if (r) Die("CTX alloc", r);
	d->ctx = ctx.out.alloc.ctx_id;
}

static int64_t ContextState(Device* d) {
	union drm_amdgpu_ctx ctx = {0};
	ctx.in.op     = AMDGPU_CTX_OP_QUERY_STATE2;
	ctx.in.ctx_id = d->ctx;
	int r         = Ioctl(d->fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
	return r ? r : (int64_t)ctx.out.state.flags;
}

// A GTT buffer, mapped on the CPU anywhere and on the GPU at va.
static void BoMake(Device* d, Bo* bo, uint64_t size, uint64_t flags, uint64_t va, uint32_t vm_flags) {
	union drm_amdgpu_gem_create c = {0};
	c.in.bo_size                  = size;
	c.in.alignment                = 64 * KiB;
	c.in.domains                  = AMDGPU_GEM_DOMAIN_GTT;
	c.in.domain_flags             = flags;
	int r                         = Ioctl(d->fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c);
	if (r) Die("GEM_CREATE", r);
	bo->handle                 = c.out.handle;
	bo->size                   = size;
	union drm_amdgpu_gem_mmap m = {0};
	m.in.handle                 = bo->handle;
	r                           = Ioctl(d->fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m);
	if (r) Die("GEM_MMAP", r);
	void* p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, d->fd, (off_t)m.out.addr_ptr);
	if (p == MAP_FAILED) Die("mmap", -errno);
	bo->cpu = p;
	memset(p, 0, size);
	struct drm_amdgpu_gem_va v = {0};
	v.handle                   = bo->handle;
	v.operation                = AMDGPU_VA_OP_MAP;
	v.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE | vm_flags;
	v.va_address = va;
	v.map_size   = size;
	r            = Ioctl(d->fd, DRM_IOCTL_AMDGPU_GEM_VA, &v);
	if (r) Die("GEM_VA map", r);
	bo->va = va;
}

static void FlushCpu(const void* p, size_t size) {
	for (uintptr_t a = (uintptr_t)p & ~(uintptr_t)63; a < (uintptr_t)p + size; a += 64)
		__builtin_ia32_clflush((const void*)a);
	__sync_synchronize();
}

static size_t LoadFile(const char* path, void* dst, uint64_t max) {
	FILE* f = fopen(path, "rb");
	if (!f) Die(path, -errno);
	size_t got = fread(dst, 1, max, f);
	if (fgetc(f) != EOF) Die("file larger than its buffer", 0);
	fclose(f);
	return got;
}

static Bo     g_bo[MAX_BOS];
static int    g_nbo;
static uint64_t g_ib_va;
static uint32_t g_ib_dw;

static bool Mapped(uint64_t va, uint64_t bytes) {
	va &= 0xffffffffffffull; // canonical high addresses (0xffff8...) as the GPU sees them: 48 bits
	for (int i = 0; i < g_nbo; i++) {
		uint64_t b = g_bo[i].va & 0xffffffffffffull;
		if (va >= b && va + bytes <= b + g_bo[i].size) return true;
	}
	return va >= g_ib_va && va + bytes <= g_ib_va + 64 * KiB;
}

static Bo* BoAt(uint64_t va, uint64_t bytes) {
	for (int i = 0; i < g_nbo; i++)
		if (va >= g_bo[i].va && va + bytes <= g_bo[i].va + g_bo[i].size) return &g_bo[i];
	return NULL;
}

static bool GuestOk(uint64_t va, uint64_t bytes) { return Mapped(va, bytes); }

// A sampled PS4 image in table slot `slot`: a linear image is used where it is; a tiled one is detiled into
// a new buffer (one mip, rows padded to 256 bytes: the gfx10.1 linear layout; a 3D image slice after slice,
// pitch * height texels apart, which this only accepts when that is a multiple of 256 bytes). Writes the gfx10
// descriptor.
static uint64_t g_shadow_next = SHADOW_VA;
static uint64_t g_null_va;

static void PrepareImage(Device* d, Bo* table, int slot, uint64_t base, const uint32_t t[8], const GcnTiling* tl) {
	const uint32_t tiling = (t[3] >> 20) & 0x1fu, type = t[3] >> 28;
	uint64_t       shadow = 0;
	uint32_t       sw_mode = 0;
	bool           addrlib = false;
	if (slot < 0 || (slot + 1) * 32 > 2048) Die("image slot outside the table", 0);
	if (base == 0) {
		// A null T# (base 0) cannot be mapped as a GPU buffer. A title may still bind one behind a uniform
		// branch that never samples it (fbe7c4b6): give it a valid zeroed dummy so the drawn path is untouched.
		if (!g_null_va) {
			if (g_nbo == MAX_BOS) Die("too many buffers", 0);
			Bo* sh = &g_bo[g_nbo++];
			snprintf(sh->name, sizeof(sh->name), "null_image");
			BoMake(d, sh, 0x1000, 0, g_shadow_next, 0);
			g_shadow_next += 0x1000;
			memset(sh->cpu, 0, 0x1000);
			FlushCpu(sh->cpu, 0x1000);
			g_null_va = sh->va;
			printf("null T# stand-in: zeroed 64x1 linear image at %#" PRIx64 "\n", g_null_va);
		}
		uint32_t nt[8], desc[8];
		memcpy(nt, t, sizeof(nt));
		const uint64_t va = g_null_va;
		nt[0] = (uint32_t)(va >> 8);
		nt[1] = (nt[1] & ~0x3fu) | ((uint32_t)(va >> 40) & 0x3fu);
		nt[2] = 64 - 1; // 64x1: a linear row is a multiple of 256 bytes for 4-byte formats
		nt[3] = (nt[3] & 0xfffu) | 8u << 20 | 9u << 28; // keep DST_SEL; linear tiling, 2D, level 0
		nt[4] = (64 - 1) << 13;                         // pitch 64 texels
		nt[5] = 0;
		const char* why = Gfx10Image(nt, desc, g_null_va, 0, false, GuestOk);
		if (why) {
			fprintf(stderr, "image slot %d (null T#): %s\n", slot, why);
			Die("image descriptor", 0);
		}
		memcpy((uint8_t*)table->cpu + 32 * slot, desc, 32);
		printf("image slot %d: null T# (base 0) -> dummy descriptor %08x %08x %08x %08x %08x %08x %08x %08x\n",
		       slot, desc[0], desc[1], desc[2], desc[3], desc[4], desc[5], desc[6], desc[7]);
		return;
	}
	const uint32_t last_lvl = (t[3] >> 16) & 0xfu;
	if (last_lvl || tl->levels != 1 || tl->block || type == 11 || type == 12 || type == 13) {
		// Every mip (and BCn blocks, the faces of every cube, the layers of an array): gathered from the PS4 layout
		// (tiled or linear), then laid out by addrlib the way RADV would (aco/ps4_dsurf texture) in a swizzle mode
		// the descriptor names.
		if (tl->samples != 1 || (type != 9 && type != 10 && type != 11 && type != 12 && type != 13) || tl->bits % 8)
			Die("mipmapped, block-compressed or array image: only 2D, 3D, 1D/2D array or cube, 1 sample", 0);
		// POW2PAD: the memory holds a power of two of layers (6 -> 8); all are copied, the descriptor ends at the
		// last face (Gfx10Image).
		if (type == 11 && tl->layers < ((t[4] & 0x1fffu) + 1) * 6) Die("cube map: fewer than 6 layers per cube", 0);
		if (tl->levels != last_lvl + 1) Die("image: the T# declares more mips than its size has", 0);
		const uint32_t w = (t[2] & 0x3fffu) + 1, h = ((t[2] >> 14) & 0x3fffu) + 1;
		// 0: every layer (GcnMipElems): cube maps and arrays; 3D/2D use 1 or the T# depth.
		const uint32_t dz = type == 10 ? (t[4] & 0x1fffu) + 1 : (type == 11 || type == 12 || type == 13) ? 0 : 1;
		if (tl->width != w || tl->height != h || (type == 10 && tl->depth != dz))
			Die("image: tiling line and T# sizes differ", 0);
		if ((type == 12 || type == 13) && tl->layers < ((t[5] >> 13) & 0x1fffu) + 1)
			Die("array image: fewer layers in the tiling line than the T# names", 0);
		const Bo* src = BoAt(base, tl->size);
		if (!src) Die("image not inside a guest buffer", 0);
		const uint8_t* g      = (const uint8_t*)src->cpu + (base - src->va);
		const uint64_t packed = GcnPackedSize(tl, dz);
		uint8_t*       lin    = malloc(packed);
		if (!lin) Die("out of memory", 0);
		uint64_t o = 0;
		for (uint32_t m = 0; m < tl->levels; m++) {
			const char* why = GcnGatherMip(tl, tiling == 8 || tiling == 31, m, dz, g, lin + o);
			if (why) {
				fprintf(stderr, "image slot %d mip %u: %s\n", slot, m, why);
				Die("image mip", 0);
			}
			uint32_t ew, eh, ed;
			GcnMipElems(tl, m, dz, &ew, &eh, &ed);
			o += (uint64_t)ew * eh * ed * (tl->bits / 8);
		}
		char in[64], out[64], cmd[1024];
		snprintf(in, sizeof(in), "/tmp/ps4_draw.%d.img%d.in", (int)getpid(), slot);
		snprintf(out, sizeof(out), "/tmp/ps4_draw.%d.img%d.out", (int)getpid(), slot);
		FILE* f = fopen(in, "wb");
		if (!f || fwrite(lin, 1, packed, f) != packed || fclose(f)) Die("cannot write the packed mips", 0);
		free(lin);
		const char* dsurf = getenv("PS4_DSURF");
		char        def[512];
		if (!dsurf) {
			snprintf(def, sizeof(def), "%s/Projects/BCPS/src/mesa/build/src/amd/ps4proto/ps4_dsurf", getenv("HOME"));
			dsurf = def;
		}
		snprintf(cmd, sizeof(cmd), "%s texture %u %u %u %u %u %u %u %s %s", dsurf, w, h,
		         (type == 11 || type == 12 || type == 13) ? tl->layers : dz, tl->levels, tl->bits / 8,
		         tl->block, type == 10, in, out);
		FILE* p = popen(cmd, "r");
		char  line[256] = "";
		if (!p || !fgets(line, sizeof(line), p) || pclose(p)) Die("ps4_dsurf texture failed", 0);
		uint64_t size = 0;
		uint32_t align = 0;
		// sw_mode 0: addrlib chose linear (small images); the copy is still in addrlib's (the hardware's) layout.
		if (sscanf(line, "sw_mode %u size %" SCNu64 " align %u", &sw_mode, &size, &align) != 3 || sw_mode > 31 ||
		    !size || !align || align > 65536)
			Die("ps4_dsurf texture: unexpected layout", 0);
		uint8_t* sw = malloc(size);
		f = fopen(out, "rb");
		if (!sw || !f || fread(sw, 1, size, f) != size) Die("cannot read the swizzled image", 0);
		fclose(f);
		const char* keep = getenv("PS4_DIAG_KEEP"); // diagnostics: keep the packed mips and the swizzled copy
		if (!keep || *keep != '1') {
			unlink(in);
			unlink(out);
		}
		const uint64_t bo_size = (size + 0xffffu) & ~(uint64_t)0xffffu;
		if (g_nbo == MAX_BOS) Die("too many buffers", 0);
		Bo* sh = &g_bo[g_nbo++];
		snprintf(sh->name, sizeof(sh->name), "shadow%d", slot);
		BoMake(d, sh, bo_size, 0, g_shadow_next, 0);
		g_shadow_next += bo_size;
		if (g_shadow_next > SHADOW_VA + 0x10000000ull) Die("image copies past their 256 MB window", 0);
		memcpy(sh->cpu, sw, size);
		free(sw);
		FlushCpu(sh->cpu, bo_size);
		shadow  = sh->va;
		addrlib = true;
		printf("image slot %d: %s%s%s %ux%ux%u, %u layers, %u mips, %u-bit elements at %#" PRIx64 " -> addrlib "
		       "sw_mode %u copy at %#" PRIx64 " (%" PRIu64 " bytes)\n",
		       slot, tiling == 8 || tiling == 31 ? "linear" : "tiled", tl->block ? " block-compressed" : "",
		       type == 11 ? " cube" : "", w, h, dz ? dz : 1, tl->layers, tl->levels, tl->bits, base,
		       sw_mode, shadow, size);
	} else if (tiling != 8 && tiling != 31) {
		if (tl->block || tl->samples != 1 || tl->levels != 1 || (type != 9 && type != 10) || tl->bits % 8)
			Die("tiled image: only single-level 2D or 3D, not block-compressed, 1 sample", 0);
		const uint32_t w = tl->width, h = tl->height, dz = type == 10 ? tl->depth : 1, bpe = tl->bits / 8;
		const uint32_t pitch = (w * bpe + 255u) / 256u * 256u / bpe;
		const uint64_t slice = (uint64_t)pitch * h * bpe;
		if (dz != (type == 10 ? (t[4] & 0x1fffu) + 1 : 1)) Die("tiled 3D image: depth differs from the T#", 0);
		if (dz > 1 && slice % 256) Die("tiled 3D image: slice not a multiple of 256 bytes", 0);
		const uint64_t size  = (slice * dz + 0xffffu) & ~(uint64_t)0xffffu;
		const Bo*      src   = BoAt(base, tl->size);
		if (!src) Die("tiled image not inside a guest buffer", 0);
		if (g_nbo == MAX_BOS) Die("too many buffers", 0);
		Bo* sh = &g_bo[g_nbo++];
		snprintf(sh->name, sizeof(sh->name), "shadow%d", slot);
		BoMake(d, sh, size, 0, g_shadow_next, 0);
		g_shadow_next += size;
		if (g_shadow_next > SHADOW_VA + 0x10000000ull) Die("image copies past their 256 MB window", 0);
		const uint8_t* tiled = (const uint8_t*)src->cpu + (base - src->va);
		for (uint32_t z = 0; z < dz; z++)
			for (uint32_t y = 0; y < h; y++)
				for (uint32_t x = 0; x < w; x++) {
					const uint32_t off = GcnTiledOffset(tl, 0, x, y, z);
					if (off + bpe > tl->size) Die("texel outside the tiled image", 0);
					memcpy((uint8_t*)sh->cpu + z * slice + ((uint64_t)y * pitch + x) * bpe, tiled + off, bpe);
				}
		FlushCpu(sh->cpu, size);
		shadow = sh->va;
		printf("image slot %d: tiled (mode %u, %s) %ux%ux%u %u-bit at %#" PRIx64 " -> linear copy at %#" PRIx64
		       ", pitch %u texels\n",
		       slot, tl->tile, tl->macro ? "macro" : "micro", w, h, dz, tl->bits, base, shadow, pitch);
	}
	uint32_t    desc[8];
	const char* why = Gfx10Image(t, desc, shadow, sw_mode, addrlib, GuestOk);
	if (why) {
		fprintf(stderr, "image slot %d: %s\n", slot, why);
		Die("image descriptor", 0);
	}
	memcpy((uint8_t*)table->cpu + 32 * slot, desc, 32);
	printf("image slot %d: gfx10 descriptor %08x %08x %08x %08x %08x %08x %08x %08x\n", slot, desc[0], desc[1],
	       desc[2], desc[3], desc[4], desc[5], desc[6], desc[7]);
}

static void PrepareSampler(Bo* table, int slot, const uint32_t s[4]) {
	uint32_t    desc[4];
	const char* why = Gfx10Sampler(s, desc);
	if (slot < 0 || (slot + 1) * 32 > 2048) Die("sampler slot outside the table", 0);
	if (why) {
		fprintf(stderr, "sampler slot %d: %s\n", slot, why);
		Die("sampler descriptor", 0);
	}
	// PS4_DRAW_RADV_ANISO=1: an anisotropic sampler gets the tuning fields RADV derives from the ratio
	// (ac_build_sampler_descriptor: ANISO_THRESHOLD ratio / 2, ANISO_BIAS ratio, PERF_MIP ratio + 6) instead of
	// the title's, so the draw can be compared exactly with the Vulkan reference, which cannot express them.
	const uint32_t ratio = (desc[0] >> 9) & 7u, mag = (desc[2] >> 20) & 3u, min = (desc[2] >> 22) & 3u;
	const char*    radv  = getenv("PS4_DRAW_RADV_ANISO");
	if (radv && *radv == '1' && ratio && (mag > 1 || min > 1)) {
		desc[0] = (desc[0] & ~(7u << 16 | 0x3fu << 21)) | (ratio >> 1) << 16 | ratio << 21;
		desc[1] = (desc[1] & ~(0xfu << 24)) | (ratio + 6) << 24;
		printf("sampler slot %d: RADV's anisotropy tuning for ratio %u (PS4_DRAW_RADV_ANISO)\n", slot, ratio);
	}
	const char* lod0 = getenv("PS4_DIAG_LOD0"); // diagnostics: every sampler clamped to its base level
	if (lod0 && *lod0 == '1') desc[1] &= ~(0xfffu << 12);
	memcpy((uint8_t*)table->cpu + 32 * slot, desc, 16);
	printf("sampler slot %d: gfx10 descriptor %08x %08x %08x %08x\n", slot, desc[0], desc[1], desc[2], desc[3]);
}

// Every address the IB carries, found the way ib2native wrote them: shader code (PGM_LO/HI), the colour target
// (CB_COLOR0_*), user SGPR pointers (32-bit, address32_hi 0xffff8000; with "table64" in the map, s[0:1] of the
// VS and PS hold a 64-bit table address instead) and the fence packets. An address that
// is not in a mapped buffer stops the program before the GPU sees anything.
static uint64_t g_table64; // ps4n-v2: the table every stage gets in s[0:1]; 0 = RADV's 32-bit pointers
static uint64_t g_depth_va, g_depth_size; // the depth buffer of the "depth" line (0: none)
static uint64_t g_stencil_va; // the stencil plane of the "stencil" line (0: none)
// The swizzled colour targets of the "colour" lines.
typedef struct {
	int      mrt;
	uint64_t va, size;
	uint32_t w, h, bpe;
	uint8_t  clear[16];
	char     raw[256];
	Bo*      bo;
} ColourSurf;
static ColourSurf g_col[8];
static int        g_ncol;

static void CheckIb(const uint32_t* ib, uint32_t n) {
	uint32_t pgm_lo[2] = {0, 0}, pgm_hi[2] = {0, 0}, cb[8][4] = {{0}}, cb_ext[8][4] = {{0}}, ud01[2][2] = {{0}};
	uint32_t hull_pgm_lo = 0, hull_pgm_hi = 0, v_ring[2] = {0, 0}, hs_table[2] = {0, 0}, hs_ring[2] = {0, 0};
	uint32_t es_pgm_lo = 0, es_pgm_hi = 0, gs_addr[2] = {0, 0}, gs_ud[2] = {0, 0};
	bool     have_cb[8][4] = {{false}};
	uint32_t s_info = 0;
	int      checked = 0;
	// DB_Z_READ_BASE, DB_STENCIL_READ_BASE, DB_Z_WRITE_BASE, DB_STENCIL_WRITE_BASE, DB_HTILE_DATA_BASE and their
	// _HI (gfx10); DB_Z_INFO for the format; VGT_INDEX_TYPE for the index size.
	static const uint32_t db_lo[5] = {0x28048u, 0x2804cu, 0x28050u, 0x28054u, 0x28014u};
	static const uint32_t db_hi[5] = {0x28068u, 0x2806cu, 0x28070u, 0x28074u, 0x28078u};
	uint32_t db[5] = {0}, db_h[5] = {0}, z_info = 0, index_type = 0;
	bool     have_db[5] = {false}, have_index_type = false;
	for (uint32_t i = 0; i < n;) {
		uint32_t h = ib[i];
		if (h == 0xffff1000u) { i++; continue; }
		if (h >> 30 != 3) Die("IB: not a type-3 packet", 0);
		uint32_t cnt = (h >> 16) & 0x3fff, op = (h >> 8) & 0xff;
		const uint32_t* b = ib + i + 1;
		if (i + 2 + cnt > n) Die("IB: packet runs past the end", 0);
		if (op == 0x76 || op == 0x69) {
			uint32_t base = op == 0x76 ? 0xb000u : 0x28000u;
			for (uint32_t k = 1; k <= cnt; k++) {
				uint32_t reg = base + 4 * ((b[0] & 0xffff) + k - 1), v = b[k];
				if (reg == 0xb120u) pgm_lo[0] = v;
				if (reg == 0xb020u) pgm_lo[1] = v;
				if (reg == 0xb124u) pgm_hi[0] = v;
				if (reg == 0xb024u) pgm_hi[1] = v;
				if (reg == 0xb520u) hull_pgm_lo = v; // gfx10 merged LS+HS program address (PGM_LO_LS)
				if (reg == 0xb524u) hull_pgm_hi = v;
				if (reg == 0xb320u) es_pgm_lo = v;  // gfx10 merged ES+GS program address (PGM_LO_ES)
				if (reg == 0xb324u) es_pgm_hi = v;
				if (reg == 0xb208u) gs_addr[0] = v; // SPI_SHADER_USER_DATA_ADDR_LO_GS
				if (reg == 0xb20cu) gs_addr[1] = v;
				if (reg == 0xb230u) gs_ud[0] = v;   // SPI_SHADER_USER_DATA_GS_0/1
				if (reg == 0xb234u) gs_ud[1] = v;
				if (reg == 0xb408u) hs_ring[0] = v;   // SPI_SHADER_USER_DATA_ADDR_LO_HS
				if (reg == 0xb40cu) hs_ring[1] = v;
				if (reg == 0xb430u) hs_table[0] = v;  // SPI_SHADER_USER_DATA_HS_0/1
				if (reg == 0xb434u) hs_table[1] = v;
				// CB_COLOR0_BASE 0x28c60, CMASK 0x28c7c, FMASK 0x28c84, DCC_BASE 0x28c94 (MRT m: + 0x3c * m) and
				// their _EXT 0x28e40, 0x28e60, 0x28e80, 0x28ea0 (+ 4 * m)
				static const uint32_t lo_reg[4] = {0x28c60u, 0x28c7cu, 0x28c84u, 0x28c94u};
				static const uint32_t ext_reg[4] = {0x28e40u, 0x28e60u, 0x28e80u, 0x28ea0u};
				for (int m = 0; m < 8; m++) {
					for (int j = 0; j < 4; j++) {
						if (reg == lo_reg[j] + 0x3cu * m) { cb[m][j] = v; have_cb[m][j] = true; }
						if (reg == ext_reg[j] + 4u * m) cb_ext[m][j] = v;
					}
				}
				if (reg == 0x28044u) s_info = v;
				for (int j = 0; j < 5; j++) {
					if (reg == db_lo[j]) { db[j] = v; have_db[j] = true; }
					if (reg == db_hi[j]) db_h[j] = v;
				}
				if (reg == 0x28040u) z_info = v;
				if ((reg >= 0xb030u && reg < 0xb0b0u) || (reg >= 0xb130u && reg < 0xb1b0u)) {
					const int st = reg >= 0xb130u ? 0 : 1, ud = (int)(reg - (st ? 0xb030u : 0xb130u)) / 4;
					if (g_table64 && ud < 2) { // the 64-bit table address (0 = VS, 1 = PS), checked at the draw
						ud01[st][ud] = v;
						continue;
					}
					if (g_table64 && st == 0 && ud >= 2 && ud < 4) { // TES as VS: VS_2/3 = tess ring descriptor pointer
						v_ring[ud - 2] = v;
						continue;
					}
					// user SGPRs: a value that looks like a 32-bit pointer into the high window must be mapped
					if (v >= 0x00100000u && !Mapped(0xffff800000000000ull | v, 16)) {
						fprintf(stderr, "user SGPR %#x = %#x\n", reg, v);
						Die("IB: user SGPR pointer not mapped", 0);
					}
				}
			}
		} else if (op == 0x7a || op == 0x79) { // SET_UCONFIG_REG(_INDEX): VGT_INDEX_TYPE
			for (uint32_t k = 1; k <= cnt; k++)
				if (0x30000u + 4 * ((b[0] & 0xffff) + k - 1) == 0x3090cu) index_type = b[k], have_index_type = true;
		}
		if (op == 0x27) { // DRAW_INDEX_2: the indices it reads must be mapped
			const uint64_t a = b[1] | (uint64_t)(b[2] & 0xffff) << 32;
			const uint32_t isize = (index_type & 3) == 1 ? 4 : 2;
			if (!have_index_type || (index_type & 3) > 1) Die("IB: DRAW_INDEX_2 without a 16/32-bit VGT_INDEX_TYPE", 0);
			if (b[3] > b[0] || !Mapped(a, (uint64_t)b[3] * isize)) {
				fprintf(stderr, "indices at %#" PRIx64 ", %u of %u-byte\n", a, b[3], isize);
				Die("IB: index buffer not mapped", 0);
			}
			checked++;
		}
		if (op == 0x2d || op == 0x27) { // the draw: the VS and PS it runs must be mapped
			const bool geom = es_pgm_lo || es_pgm_hi;
			for (int st = 0; st < 2; st++) {
				uint64_t a = ((uint64_t)pgm_hi[st] << 40) | ((uint64_t)pgm_lo[st] << 8);
				if (!Mapped(a, 256)) {
					fprintf(stderr, "%s code at %#" PRIx64 "\n", st ? "PS" : "VS", a);
					Die("IB: shader code not mapped", 0);
				}
				checked++;
				if (g_table64) {
					uint64_t t = ud01[st][0] | (uint64_t)ud01[st][1] << 32;
					if (geom && st == 0) {
						// Geometry copy GS in the VS slot: s[0:1] is the GSVS ring descriptor pointer, not the table.
						uint64_t r = gs_addr[0] | (uint64_t)gs_addr[1] << 32;
						if (!r || t != r || !Mapped(r, 128)) {
							fprintf(stderr, "copy GS s[0:1] = %#" PRIx64 " (ringdesc %#" PRIx64 ")\n", t, r);
							Die("IB: geometry copy GS ring descriptor pointer not mapped", 0);
						}
					} else if (t != g_table64 || !Mapped(t, 4096)) {
						fprintf(stderr, "%s s[0:1] = %#" PRIx64 "\n", st ? "PS" : "VS", t);
						Die("IB: table address in s[0:1] not the mapped table", 0);
					}
					checked++;
				}
			}
			if (geom) { // geometry: merged ES+GS code, GS ring table and GSVS ring descriptors
				uint64_t a = ((uint64_t)es_pgm_hi << 40) | ((uint64_t)es_pgm_lo << 8);
				if (!Mapped(a, 256)) {
					fprintf(stderr, "ES+GS code at %#" PRIx64 "\n", a);
					Die("IB: geometry ES+GS code not mapped", 0);
				}
				checked++;
				uint64_t r = gs_addr[0] | (uint64_t)gs_addr[1] << 32;
				if (!r || !Mapped(r, 128)) Die("IB: geometry GS ring descriptor pointer not mapped", 0);
				if (g_table64) {
					uint64_t t = gs_ud[0] | (uint64_t)gs_ud[1] << 32;
					if (t != g_table64 || !Mapped(t, 4096)) Die("IB: geometry GS table address not mapped", 0);
					Bo* rd = BoAt(r, 112);
					if (!rd) Die("IB: geometry ring descriptor buffer not found", 0);
					const uint32_t* d = (const uint32_t*)((const uint8_t*)rd->cpu + (r - rd->va));
					const uint64_t base3 = d[12] | ((uint64_t)(d[13] & 0xffff) << 32);
					const uint32_t size3 = d[14];
					const uint64_t base4 = d[16] | ((uint64_t)(d[17] & 0xffff) << 32);
					if (!size3 || !Mapped(base3, size3) || base4 != base3) {
						fprintf(stderr, "GSVS ring: desc3 %#" PRIx64 "+%u, desc4 %#" PRIx64 "\n", base3, size3, base4);
						Die("IB: geometry GSVS ring descriptor points outside mapped buffers", 0);
					}
					checked += 3;
				}
			}
			if (hull_pgm_lo) { // tessellation: merged LS+HS program, HS table, ring descriptors
				uint64_t a = ((uint64_t)hull_pgm_hi << 40) | ((uint64_t)hull_pgm_lo << 8);
				if (!Mapped(a, 256)) {
					fprintf(stderr, "LS+HS code at %#" PRIx64 "\n", a);
					Die("IB: hull shader code not mapped", 0);
				}
				checked++;
				if (g_table64) {
					uint64_t t = ud01[0][0] | (uint64_t)ud01[0][1] << 32;
					if (t != g_table64 || !Mapped(t, 4096))
						Die("IB: VS table address not mapped", 0);
					uint64_t ht = hs_table[0] | (uint64_t)hs_table[1] << 32;
					if (ht != g_table64 || !Mapped(ht, 4096))
						Die("IB: HS table address not mapped", 0);
					uint64_t vr = v_ring[0] | (uint64_t)v_ring[1] << 32;
					uint64_t hr = hs_ring[0] | (uint64_t)hs_ring[1] << 32;
					if (!vr || !Mapped(vr, 128) || hr != vr)
						Die("IB: tess ring descriptor pointer not mapped", 0);
					Bo* rd = BoAt(hr, 112);
					if (!rd) Die("IB: tess ring descriptor buffer not found", 0);
					const uint32_t* d = (const uint32_t*)((const uint8_t*)rd->cpu + (hr - rd->va));
					for (int k = 5; k <= 6; k++) {
						uint64_t base = d[k * 4] | ((uint64_t)(d[k * 4 + 1] & 0xffff) << 32);
						uint32_t size = d[k * 4 + 2];
						if (!size || !Mapped(base, size)) {
							fprintf(stderr, "tess ring %d: base %#" PRIx64 " size %u\n", k, base, size);
							Die("IB: tess ring descriptor points outside mapped buffers", 0);
						}
					}
					checked += 4;
				}
			}
		} else if (op == 0x37 || op == 0x49) {
			uint32_t lo = op == 0x37 ? 1 : 2;
			uint64_t a  = b[lo] | ((uint64_t)b[lo + 1] << 32);
			if (!Mapped(a, 8)) Die("IB: fence address not mapped", 0);
			checked++;
		} else if (op == 0x3f || op == 0x50 || op == 0x3c) {
			Die("IB: packet that ib2native drops (IB2, DMA_DATA, WAIT_REG_MEM)", 0);
		}
		i += 2 + cnt;
	}
	for (int m = 0; m < 8; m++) {
		for (int j = 0; j < 4; j++) {
			uint64_t a = ((uint64_t)cb_ext[m][j] << 40) | ((uint64_t)cb[m][j] << 8);
			if (have_cb[m][j] && a && !Mapped(a, 4096)) Die("IB: colour target address not mapped", 0);
		}
	}
	for (int k = 0; k < g_ncol; k++) { // a swizzled target: CB_COLORm_BASE is it, all of it mapped
		const int      m = g_col[k].mrt;
		const uint64_t a = ((uint64_t)cb_ext[m][0] << 40) | ((uint64_t)cb[m][0] << 8);
		if (!have_cb[m][0] || a != g_col[k].va || !Mapped(a, g_col[k].size)) {
			fprintf(stderr, "MRT%d: CB_COLOR%d_BASE %#" PRIx64 ", map %#" PRIx64 "\n", m, m, a, g_col[k].va);
			Die("IB: CB_COLORn_BASE is not the map's colour surface", 0);
		}
		checked++;
	}
	// A depth format: the Z bases are the depth buffer of the map, all of it mapped. Other DB bases: mapped.
	for (int j = 0; j < 5; j++) {
		const uint64_t a = ((uint64_t)db_h[j] << 40) | ((uint64_t)db[j] << 8);
		if (have_db[j] && a && !Mapped(a, 4096)) Die("IB: depth/stencil/HTILE address not mapped", 0);
	}
	if (z_info & 3) {
		for (int j = 0; j < 4; j += 2) {
			const uint64_t a = ((uint64_t)db_h[j] << 40) | ((uint64_t)db[j] << 8);
			if (!g_depth_va || a != g_depth_va || !Mapped(a, g_depth_size)) Die("IB: Z base is not the map's depth buffer", 0);
			checked++;
		}
	}
	// A stencil format: the stencil bases are the map's stencil plane, inside the depth buffer.
	if ((s_info & 1) != (g_stencil_va != 0)) Die("IB: DB_STENCIL_INFO.FORMAT and the map's stencil line disagree", 0);
	if (s_info & 1) {
		for (int j = 1; j < 4; j += 2) {
			const uint64_t a = ((uint64_t)db_h[j] << 40) | ((uint64_t)db[j] << 8);
			if (a != g_stencil_va || a < g_depth_va || a >= g_depth_va + g_depth_size)
				Die("IB: stencil base is not the map's stencil plane", 0);
			checked++;
		}
	}
	printf("IB: %u dwords, %d addresses checked, all inside mapped buffers\n", n, checked + 1);
}

int main(int argc, char** argv) {
	if (argc < 2) {
		fprintf(stderr, "usage: ps4_draw PREFIX [--dry]\n");
		return 1;
	}
	const char* prefix = argv[1];
	const bool  dry    = argc > 2 && strcmp(argv[2], "--dry") == 0;
	char        path[512], line[4096];
	snprintf(path, sizeof(path), "%s.map", prefix);
	FILE* mf = fopen(path, "r");
	if (!mf) Die(path, -errno);

	Device d;
	DeviceOpen(&d, "/dev/dri/renderD128");
	uint64_t rt_va = 0, fence_va = 0;
	uint32_t w = 0, h = 0, pitch = 0, clear = 0, fence_want = 0;
	char     ref[256] = "", depth_raw[256] = "";
	uint32_t dw = 0, dh = 0, dbpe = 0, dclear = 0;
	uint32_t sclear = 0;
	struct {
		int       slot, sampler;
		uint64_t  base;
		uint32_t  sharp[8];
		GcnTiling tl;
		bool      have_tl;
	} res[64]; // one per table slot (64 slots of 32 bytes below the push data)
	int nres = 0;
	while (fgets(line, sizeof(line), mf)) {
		char     name[64], file[256];
		uint64_t va, size;
		if (sscanf(line, "ib %" SCNx64 " %u", &g_ib_va, &g_ib_dw) == 2) continue;
		if (sscanf(line, "bo %63s %" SCNx64 " %" SCNu64 " %255s", name, &va, &size, file) == 4) {
			if (g_nbo == MAX_BOS || size == 0 || size > 64 * 1024 * KiB) Die("map: bad bo line", 0);
			Bo* bo = &g_bo[g_nbo++];
			snprintf(bo->name, sizeof(bo->name), "%s", name);
			BoMake(&d, bo, size, 0, va, 0);
			size_t got = strcmp(file, "-") ? LoadFile(file, bo->cpu, size) : 0;
			FlushCpu(bo->cpu, size);
			printf("bo %-20s GPU %#018" PRIx64 " %8" PRIu64 " bytes%s%s\n", name, va, size, got ? ", from " : "",
			       got ? file : "");
			continue;
		}
		if (sscanf(line, "target %" SCNx64 " %u %u %u %x %255s", &rt_va, &w, &h, &pitch, &clear, ref) == 6) continue;
		if (sscanf(line, "load %" SCNx64 " %255s", &va, file) == 2) { // a file into the buffer that holds its address
			FILE* lf = fopen(file, "rb");
			if (!lf) Die(file, -errno);
			fseek(lf, 0, SEEK_END);
			const long n = ftell(lf);
			fclose(lf);
			Bo* bo = n > 0 ? BoAt(va, (uint64_t)n) : NULL;
			if (!bo) Die("map: load line outside every buffer", 0);
			LoadFile(file, (uint8_t*)bo->cpu + (va - bo->va), (uint64_t)n);
			FlushCpu((uint8_t*)bo->cpu + (va - bo->va), (size_t)n);
			printf("load %#" PRIx64 ": %ld bytes from %s (into %s)\n", va, n, file, bo->name);
			continue;
		}
		if (sscanf(line, "fence %" SCNx64 " %u", &fence_va, &fence_want) == 2) continue;
		if (sscanf(line, "depth %" SCNx64 " %u %u %u %x %" SCNu64 " %255s", &g_depth_va, &dw, &dh, &dbpe, &dclear,
		           &g_depth_size, depth_raw) == 7)
			continue;
		if (sscanf(line, "stencil %" SCNx64 " %x", &g_stencil_va, &sclear) == 2) continue;
		if (strncmp(line, "colour ", 7) == 0) {
			if (g_ncol == 8) Die("map: more than 8 colour lines", 0);
			ColourSurf* c = &g_col[g_ncol];
			char        hx[40];
			memset(c, 0, sizeof(*c));
			if (sscanf(line, "colour %d %" SCNx64 " %u %u %u %39s %" SCNu64 " %255s", &c->mrt, &c->va, &c->w, &c->h,
			           &c->bpe, hx, &c->size, c->raw) != 8 ||
			    c->mrt < 0 || c->mrt > 7 || (c->bpe != 1 && c->bpe != 2 && c->bpe != 4 && c->bpe != 8 && c->bpe != 16) ||
			    strlen(hx) != 2 * c->bpe)
				Die("map: bad colour line", 0);
			for (uint32_t k = 0; k < c->bpe; k++) {
				unsigned byte;
				if (sscanf(hx + 2 * k, "%2x", &byte) != 1) Die("map: bad colour clear", 0);
				c->clear[k] = (uint8_t)byte;
			}
			for (int k = 0; k < g_ncol; k++)
				if (g_col[k].mrt == c->mrt) Die("map: two colour lines for one MRT", 0);
			g_ncol++;
			continue;
		}
		if (sscanf(line, "table64 %" SCNx64, &g_table64) == 1) continue;
		if (strncmp(line, "image ", 6) == 0 || strncmp(line, "sampler ", 8) == 0) {
			if (nres == 64) Die("map: too many images and samplers", 0);
			const bool smp = line[0] == 's';
			uint32_t*  t   = res[nres].sharp;
			memset(&res[nres], 0, sizeof(res[nres]));
			res[nres].sampler = smp;
			int n = smp ? sscanf(line, "sampler %d %x %x %x %x", &res[nres].slot, &t[0], &t[1], &t[2], &t[3])
			            : sscanf(line, "image %d %" SCNx64 " %x %x %x %x %x %x %x %x", &res[nres].slot, &res[nres].base,
			                     &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7]);
			if (n != (smp ? 5 : 10)) Die("map: bad image/sampler line", 0);
			nres++;
			continue;
		}
		if (strncmp(line, "tiling ", 7) == 0) {
			int         slot = -1;
			GcnTiling   tl;
			const char* why = GcnParseTiling(line, &slot, &tl);
			if (why) {
				fprintf(stderr, "%s\n", why);
				Die("map: tiling line", 0);
			}
			bool used = false;
			for (int i = 0; i < nres; i++)
				if (!res[i].sampler && res[i].slot == slot) res[i].tl = tl, res[i].have_tl = used = true;
			if (!used) Die("map: tiling line before its image line", 0);
			continue;
		}
		Die("map: unknown line", 0);
	}
	fclose(mf);
	Bo* rt = NULL;
	Bo* fence = NULL;
	Bo* dbo = NULL;
	for (int i = 0; i < g_nbo; i++) {
		for (int k = 0; k < g_ncol; k++)
			if (g_bo[i].va == g_col[k].va) g_col[k].bo = &g_bo[i];
		if (rt_va && g_bo[i].va == rt_va) rt = &g_bo[i];
		if (g_bo[i].va == fence_va) fence = &g_bo[i];
		if (g_depth_va && g_bo[i].va == g_depth_va) dbo = &g_bo[i];
	}
	if ((!rt && !dbo && !g_ncol) || (rt && g_ncol) || !fence || !g_ib_va || !g_ib_dw || (rt && ((uint64_t)pitch * h > rt->size || w * 4 > pitch)))
		Die("map: incomplete", 0);
	if (g_depth_va && (!dbo || dbo->size < g_depth_size || (dbpe != 4 && dbpe != 2) ||
	                   (uint64_t)dw * dh * dbpe > g_depth_size))
		Die("map: depth line without its buffer", 0);
	if (g_stencil_va && (!dbo || g_stencil_va <= g_depth_va || g_stencil_va - g_depth_va + (uint64_t)dw * dh > g_depth_size))
		Die("map: stencil plane outside the depth buffer", 0);
	for (int k = 0; k < g_ncol; k++) {
		const ColourSurf* c = &g_col[k];
		if (!c->bo || c->bo->size < c->size || (uint64_t)c->w * c->h * c->bpe > c->size || c->size % c->bpe)
			Die("map: colour line without its buffer", 0);
	}
	if (nres) {
		Bo* table = BoAt(g_table64, 4096);
		if (!g_table64 || !table) Die("map: images or samplers without a table64", 0);
		for (int i = 0; i < nres; i++) {
			if (res[i].sampler) {
				PrepareSampler(table, res[i].slot, res[i].sharp);
			} else {
				if (!res[i].have_tl) Die("map: image without a tiling line", 0);
				PrepareImage(&d, table, res[i].slot, res[i].base, res[i].sharp, &res[i].tl);
			}
		}
		FlushCpu(table->cpu, table->size);
	}

	// The target starts as RADV's did: the clear colour everywhere; the depth buffer the clear depth.
	if (rt) {
		for (uint32_t y = 0; y < h; y++)
			for (uint32_t x = 0; x < w; x++) memcpy((uint8_t*)rt->cpu + (size_t)y * pitch + 4 * x, &clear, 4);
		FlushCpu(rt->cpu, rt->size);
	}
	for (int k = 0; k < g_ncol; k++) { // the clear texel everywhere: a constant, so the swizzle does not matter
		const ColourSurf* c = &g_col[k];
		for (uint64_t i = 0; i + c->bpe <= c->bo->size; i += c->bpe) memcpy((uint8_t*)c->bo->cpu + i, c->clear, c->bpe);
		FlushCpu(c->bo->cpu, c->bo->size);
		printf("MRT%d %ux%u at %#" PRIx64 ": %" PRIu64 " bytes (swizzled), %u bytes/texel, every texel", c->mrt, c->w,
		       c->h, c->va, c->size, c->bpe);
		for (uint32_t i = 0; i < c->bpe; i++) printf(" %02x", c->clear[i]);
		printf("\n");
	}
	if (dbo) {
		if (dbpe == 4)
			for (uint64_t i = 0; i < dbo->size / 4; i++) ((uint32_t*)dbo->cpu)[i] = dclear;
		else
			for (uint64_t i = 0; i < dbo->size / 2; i++) ((uint16_t*)dbo->cpu)[i] = (uint16_t)dclear;
		if (g_stencil_va) memset((uint8_t*)dbo->cpu + (g_stencil_va - g_depth_va), (int)(sclear & 0xff),
		                         g_depth_size - (g_stencil_va - g_depth_va));
		FlushCpu(dbo->cpu, dbo->size);
		printf("depth %ux%u at %#" PRIx64 ": %" PRIu64 " bytes, %u bytes/texel, every texel %#x", dw, dh, g_depth_va,
		       g_depth_size, dbpe, dclear);
		if (g_stencil_va) printf("; stencil plane at %#" PRIx64 ", every byte %#x", g_stencil_va, sclear & 0xff);
		printf("\n");
	}

	Bo ib;
	BoMake(&d, &ib, 64 * KiB, AMDGPU_GEM_CREATE_CPU_GTT_USWC, g_ib_va, AMDGPU_VM_MTYPE_UC);
	snprintf(path, sizeof(path), "%s.ib", prefix);
	size_t ib_bytes = LoadFile(path, ib.cpu, ib.size);
	if (ib_bytes != (size_t)g_ib_dw * 4 || ib_bytes % 32) Die("IB size differs from the map", 0);
	CheckIb((const uint32_t*)ib.cpu, g_ib_dw);
	FlushCpu(ib.cpu, ib_bytes);
	if (dry) {
		printf("--dry: not submitted\n");
		return 0;
	}

	struct drm_amdgpu_bo_list_entry entries[MAX_BOS + 1];
	uint32_t                        ne = 0;
	entries[ne++]                      = (struct drm_amdgpu_bo_list_entry){ib.handle, 0};
	for (int i = 0; i < g_nbo; i++) entries[ne++] = (struct drm_amdgpu_bo_list_entry){g_bo[i].handle, 0};
	struct drm_amdgpu_bo_list_in list = {0};
	list.operation                    = ~0u;
	list.list_handle                  = ~0u;
	list.bo_number                    = ne;
	list.bo_info_size                 = sizeof(entries[0]);
	list.bo_info_ptr                  = (uintptr_t)entries;
	struct drm_amdgpu_cs_chunk_ib ibc = {0};
	ibc.va_start                      = ib.va;
	ibc.ib_bytes                      = (uint32_t)ib_bytes;
	ibc.ip_type                       = AMDGPU_HW_IP_GFX;
	struct drm_amdgpu_cs_chunk chunks[2] = {{AMDGPU_CHUNK_ID_IB, sizeof(ibc) / 4, (uintptr_t)&ibc},
	                                        {AMDGPU_CHUNK_ID_BO_HANDLES, sizeof(list) / 4, (uintptr_t)&list}};
	uint64_t                   chunk_ptrs[2] = {(uintptr_t)&chunks[0], (uintptr_t)&chunks[1]};
	union drm_amdgpu_cs        cs            = {0};
	cs.in.ctx_id                             = d.ctx;
	cs.in.num_chunks                         = 2;
	cs.in.chunks                             = (uintptr_t)chunk_ptrs;
	setvbuf(stdout, NULL, _IONBF, 0);
	printf("submitting on the gfx ring\n");
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	int r = Ioctl(d.fd, DRM_IOCTL_AMDGPU_CS, &cs);
	if (r) Die("CS submit", r);
	union drm_amdgpu_wait_cs wc = {0};
	wc.in.handle                = cs.out.handle;
	wc.in.timeout               = (uint64_t)t0.tv_sec * 1000000000ull + (uint64_t)t0.tv_nsec + 2000000000ull;
	wc.in.ip_type               = AMDGPU_HW_IP_GFX;
	wc.in.ctx_id                = d.ctx;
	r                           = Ioctl(d.fd, DRM_IOCTL_AMDGPU_WAIT_CS, &wc);
	clock_gettime(CLOCK_MONOTONIC, &t1);
	int64_t state = ContextState(&d);
	if (r || wc.out.status || state != 0) {
		printf("FAIL: job did not finish (wait %d, status %" PRIu64 ", context state %#" PRIx64 "); "
		       "exiting without freeing buffers\n",
		       r, (uint64_t)wc.out.status, (uint64_t)state);
		_exit(3);
	}
	uint32_t fv = *(volatile uint32_t*)fence->cpu;
	printf("job done in %.1f us, context state 0, fence %u (want %u)\n",
	       (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3, fv, fence_want);

	if (dbo) {
		FILE* df = fopen(depth_raw, "wb");
		if (!df || fwrite(dbo->cpu, 1, g_depth_size, df) != g_depth_size) Die(depth_raw, -errno);
		fclose(df);
		const uint64_t zbytes = g_stencil_va ? g_stencil_va - g_depth_va : g_depth_size;
		size_t         changed = 0, schanged = 0;
		for (uint64_t i = 0; i < zbytes / dbpe; i++)
			changed += dbpe == 4 ? ((const uint32_t*)dbo->cpu)[i] != dclear : ((const uint16_t*)dbo->cpu)[i] != (uint16_t)dclear;
		for (uint64_t i = zbytes; i < g_depth_size; i++) schanged += ((const uint8_t*)dbo->cpu)[i] != (sclear & 0xff);
		printf("depth buffer saved to %s (%zu depth texels changed", depth_raw, changed);
		if (g_stencil_va) printf(", %zu stencil bytes changed", schanged);
		printf(")\n");
	}
	for (int k = 0; k < g_ncol; k++) {
		const ColourSurf* c = &g_col[k];
		FILE*             cf = fopen(c->raw, "wb");
		if (!cf || fwrite(c->bo->cpu, 1, c->size, cf) != c->size) Die(c->raw, -errno);
		fclose(cf);
		size_t changed = 0;
		for (uint64_t i = 0; i + c->bpe <= c->size; i += c->bpe) changed += memcmp((uint8_t*)c->bo->cpu + i, c->clear, c->bpe) != 0;
		printf("MRT%d surface saved to %s (%zu texels changed)\n", c->mrt, c->raw, changed);
	}
	if (!rt) {
		const bool ok = fv == fence_want;
		printf("%s: %s; fence %s\n", ok ? "DONE" : "FAIL", g_ncol ? "swizzled colour targets saved" : "no colour target",
		       ok ? "ok" : "wrong");
		return ok ? 0 : 2;
	}

	// Compare with RADV's image.
	size_t   img_bytes = (size_t)w * h * 4;
	uint8_t* want      = malloc(img_bytes);
	uint8_t* got       = malloc(img_bytes);
	if (LoadFile(ref, want, img_bytes) != img_bytes) Die("reference size", 0);
	for (uint32_t y = 0; y < h; y++) memcpy(got + (size_t)y * w * 4, (uint8_t*)rt->cpu + (size_t)y * pitch, w * 4);
	uint32_t diff = 0, drawn = 0, maxd = 0;
	for (size_t i = 0; i < img_bytes; i += 4) {
		drawn += memcmp(got + i, &clear, 4) != 0;
		if (memcmp(got + i, want + i, 4) != 0) {
			for (int c = 0; c < 4; c++) {
				uint32_t dd = (uint32_t)abs((int)got[i + c] - (int)want[i + c]);
				maxd        = dd > maxd ? dd : maxd;
			}
			if (diff++ < 6)
				printf("  pixel (%zu,%zu): native %02x%02x%02x%02x, RADV %02x%02x%02x%02x\n", (i / 4) % w, (i / 4) / w,
				       got[i], got[i + 1], got[i + 2], got[i + 3], want[i], want[i + 1], want[i + 2], want[i + 3]);
		}
	}
	snprintf(path, sizeof(path), "%s.native.ppm", prefix);
	FILE* pf = fopen(path, "wb");
	if (pf) {
		fprintf(pf, "P6\n%u %u\n255\n", w, h);
		for (size_t i = 0; i < img_bytes; i += 4) fwrite(got + i, 1, 3, pf);
		fclose(pf);
	}
	bool ok = diff == 0 && fv == fence_want;
	printf("%s: %u pixels drawn; %u of %u pixels differ from RADV's image (max channel difference %u); %s\n",
	       ok ? "PASS" : "FAIL", drawn, diff, w * h, maxd, path);
	return ok ? 0 : 2;
}
