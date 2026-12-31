// PS4 native prototype, GPU side: runs a recompiled PS4 compute shader on the BC-250 with raw
// amdgpu ioctls (no Vulkan): guest memory at the PS4 addresses (CPU pointer == GPU VA), a
// descriptor table the CPU fills from the PS4 V#s, PM4 written by hand, one compute job.
//
// Device, buffer and submission helpers follow KytyPS5-Native's tools/bc250-native-probe/probe.c
// (GPL-2.0-only). Safe case only: every address the shader can reach is mapped and every
// descriptor is bounds-checked before the job is sent.
//
//   ps4_run PREFIX      reads PREFIX.bin / PREFIX.txt (RADV dump) and PREFIX.meta (recompiler)
//
// Descriptors are built per dispatch the way a runtime must: guest memory images from the meta, the
// dispatch's user data, the SRT walk (srt_vm.h) into the flat buffer, then every sharp fetched from
// the flat buffer as shadPS4's SharpFetch describes it, then converted to gfx10.

#define _GNU_SOURCE
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "srt_vm.h"        // SRT walker program, shared with ps4_shc
#include "gcn_tiling.h"    // GCN tiled addressing (port of shadPS4's tiling.comp)
#include "gfx10_desc.h"    // T#/S# -> gfx10 descriptors

#define KiB ((uint64_t)1024)

// gfx10 compute registers (byte offsets).
#define SH_REG_BASE                    0xb000u
#define COMPUTE_START_X                0xb810u
#define COMPUTE_NUM_THREAD_X           0xb81cu
#define COMPUTE_PGM_LO                 0xb830u
#define COMPUTE_PGM_RSRC1              0xb848u
#define COMPUTE_RESOURCE_LIMITS        0xb854u
#define COMPUTE_STATIC_THREAD_MGMT_SE0 0xb858u
#define COMPUTE_TMPRING_SIZE           0xb860u
#define COMPUTE_STATIC_THREAD_MGMT_SE2 0xb864u
#define COMPUTE_PGM_RSRC3              0xb8a0u
#define COMPUTE_USER_DATA_0            0xb900u

#define PKT3_DISPATCH_DIRECT 0x15u
#define PKT3_SET_SH_REG      0x76u

// Guest layout of the test: the same addresses the PS4 V#s in the user data carry.
#define GUEST_BASE   0x200000000ull
#define GUEST_SIZE   (256 * KiB)
#define TABLE_VA_LO  0x00100000u // RADV ABI: descriptor table inside RADV's 32-bit window (address32_hi)
#define TABLE_VA_OWN 0x0082000000ull // ps4n-v1 ABI: anywhere, the shader gets all 64 bits
#define TABLE_SIZE   (4 * KiB)
#define FLAT_OFFSET  3072u // ps4n-v2: slots 0..2047, push data 2048.., flat buffer 3072..4095
#define CODE_VA      0x0081000000ull
#define IB_VA        0x0080000000ull

typedef struct {
	int                           fd;
	uint32_t                      ctx;
	struct drm_amdgpu_info_device info;
} Device;

typedef struct {
	uint32_t handle;
	uint64_t size;
	void*    cpu;
	uint64_t va;
} Bo;

static int Ioctl(int fd, unsigned long req, void* arg) {
	int r;
	do {
		r = ioctl(fd, req, arg);
	} while (r == -1 && (errno == EINTR || errno == EAGAIN));
	return r == -1 ? -errno : 0;
}

static void Die(const char* what, int r) {
	fprintf(stderr, "ps4_run: %s: %s\n", what, r < 0 ? strerror(-r) : "failed");
	exit(1);
}

static void DeviceOpen(Device* d, const char* path) {
	memset(d, 0, sizeof(*d));
	d->fd = open(path, O_RDWR | O_CLOEXEC);
	if (d->fd < 0) Die(path, -errno);
	struct drm_amdgpu_info req = {0};
	req.return_pointer = (uintptr_t)&d->info;
	req.return_size    = sizeof(d->info);
	req.query          = AMDGPU_INFO_DEV_INFO;
	int r = Ioctl(d->fd, DRM_IOCTL_AMDGPU_INFO, &req);
	if (r) Die("AMDGPU_INFO_DEV_INFO", r);
	union drm_amdgpu_ctx ctx = {0};
	ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
	r = Ioctl(d->fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
	if (r) Die("CTX alloc", r);
	d->ctx = ctx.out.alloc.ctx_id;
}

static int64_t ContextState(Device* d) {
	union drm_amdgpu_ctx ctx = {0};
	ctx.in.op     = AMDGPU_CTX_OP_QUERY_STATE2;
	ctx.in.ctx_id = d->ctx;
	int r = Ioctl(d->fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
	return r ? r : (int64_t)ctx.out.state.flags;
}

// A GTT buffer mapped on the CPU (at fixed_cpu if given) and on the GPU at va.
static void BoMake(Device* d, Bo* bo, uint64_t size, uint64_t flags, void* fixed_cpu, uint64_t va, uint32_t vm_flags) {
	memset(bo, 0, sizeof(*bo));
	union drm_amdgpu_gem_create c = {0};
	c.in.bo_size      = size;
	c.in.alignment    = 64 * KiB;
	c.in.domains      = AMDGPU_GEM_DOMAIN_GTT;
	c.in.domain_flags = flags;
	int r = Ioctl(d->fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c);
	if (r) Die("GEM_CREATE", r);
	bo->handle = c.out.handle;
	bo->size   = size;

	union drm_amdgpu_gem_mmap m = {0};
	m.in.handle = bo->handle;
	r = Ioctl(d->fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m);
	if (r) Die("GEM_MMAP", r);
	int   mflags = MAP_SHARED | (fixed_cpu ? MAP_FIXED_NOREPLACE : 0);
	void* p      = mmap(fixed_cpu, size, PROT_READ | PROT_WRITE, mflags, d->fd, (off_t)m.out.addr_ptr);
	if (p == MAP_FAILED || (fixed_cpu && p != fixed_cpu)) Die("mmap", -errno);
	bo->cpu = p;
	memset(p, 0, size);

	struct drm_amdgpu_gem_va v = {0};
	v.handle     = bo->handle;
	v.operation  = AMDGPU_VA_OP_MAP;
	v.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE | vm_flags;
	v.va_address = va;
	v.map_size   = size;
	r = Ioctl(d->fd, DRM_IOCTL_AMDGPU_GEM_VA, &v);
	if (r) Die("GEM_VA map", r);
	bo->va = va;
}

static void FlushCpu(const void* p, size_t size) {
	for (uintptr_t a = (uintptr_t)p & ~(uintptr_t)63; a < (uintptr_t)p + size; a += 64)
		__builtin_ia32_clflush((const void*)a);
	__sync_synchronize();
}

// ---------------------------------------------------------------------------------------------
// Inputs: the RADV dump (registers, user SGPR layout) and the recompiler's binding list.

typedef struct {
	uint32_t rsrc1, rsrc2, rsrc3, resource_limits, num_thread[3];
	uint32_t code_size, scratch, lds, wave_size, address32_hi;
	int      set0_sgpr;
	int      ud_index[32], ud_sgpr[32], ud_count;
	bool     own_abi; // "abi ps4n-vN": s[0:1] = 64-bit table address, push data at push_offset
	uint32_t push_offset;
	uint32_t slot; // bytes per binding in the table: 16 for RADV and ps4n-v1, 32 for ps4n-v2
} Dump;

typedef struct {
	int      binding;
	char     type[32]; // guest (buffer), image, sampler
	int      written;
	uint32_t sharp[8]; // V# and S#: 4 dwords, T#: 8
} Binding;

static void ReadDump(const char* path, Dump* o) {
	memset(o, 0, sizeof(*o));
	o->set0_sgpr = -1;
	FILE* f = fopen(path, "r");
	if (!f) Die(path, -errno);
	char line[256];
	while (fgets(line, sizeof(line), f)) {
		unsigned a, b, c;
		if (sscanf(line, "rsrc1 %x", &a) == 1) o->rsrc1 = a;
		else if (sscanf(line, "rsrc2 %x", &a) == 1) o->rsrc2 = a;
		else if (sscanf(line, "rsrc3 %x", &a) == 1) o->rsrc3 = a;
		else if (sscanf(line, "resource_limits %x", &a) == 1) o->resource_limits = a;
		else if (sscanf(line, "num_thread %i %i %i", (int*)&a, (int*)&b, (int*)&c) == 3) { // RADV dump: hex, ps4_aco: decimal
			o->num_thread[0] = a; o->num_thread[1] = b; o->num_thread[2] = c;
		} else if (sscanf(line, "code_size %u", &a) == 1) o->code_size = a;
		else if (sscanf(line, "scratch_bytes_per_wave %u", &a) == 1) o->scratch = a;
		else if (sscanf(line, "lds_size %u", &a) == 1) o->lds = a;
		else if (sscanf(line, "wave_size %u", &a) == 1) o->wave_size = a;
		else if (sscanf(line, "address32_hi %x", &a) == 1) o->address32_hi = a;
		else if (strncmp(line, "abi ps4n-v1", 11) == 0) o->own_abi = true;
		else if (strncmp(line, "abi ps4n-v2", 11) == 0) o->own_abi = true;
		else if (sscanf(line, "slot %u", &a) == 1) o->slot = a;
		else if (sscanf(line, "push_offset %u", &a) == 1) o->push_offset = a;
		else if (sscanf(line, "set %u sgpr %u count %u", &a, &b, &c) == 3) {
			if (a != 0) { fprintf(stderr, "ps4_run: only descriptor set 0 is handled\n"); exit(1); }
			o->set0_sgpr = (int)b;
		} else if (sscanf(line, "ud %u sgpr %u count %u", &a, &b, &c) == 3 && o->ud_count < 32) {
			o->ud_index[o->ud_count] = (int)a;
			o->ud_sgpr[o->ud_count++] = (int)b;
		}
	}
	fclose(f);
	if (o->slot == 0) o->slot = 16;
}

// Per binding: where each sharp dword comes from in the flat buffer (shadPS4's SharpFetch) and the
// post-op shadPS4 applies after fetching.
typedef struct {
	int      binding, post, r128, n;
	uint32_t arg1, arg2;
	bool     invalid, imm[8];
	uint32_t v[8]; // flat offset or immediate
} Fetch;

typedef struct {
	bool     have_ud;
	uint32_t ud[16];
	uint32_t flat_dw;
	uint32_t prog[8192], prog_n;
	struct {
		uint64_t addr, size;
		char     path[256];
	} img[4];
	int   nimg;
	Fetch fetch[64];
	int   nfetch;
	struct {
		int       binding;
		GcnTiling t;
	} til[16];
	int ntil;
} MetaExtra;
static MetaExtra g_meta;

static void ParseFetch(const char* line) {
	Fetch* fe = &g_meta.fetch[g_meta.nfetch];
	memset(fe, 0, sizeof(*fe));
	int pos = 0;
	if (sscanf(line, "fetch %d post %d %i %i r128 %d %n", &fe->binding, &fe->post, (int*)&fe->arg1, (int*)&fe->arg2,
	           &fe->r128, &pos) != 5) {
		fprintf(stderr, "ps4_run: cannot parse %s", line);
		exit(1);
	}
	const char* t = line + pos;
	if (strncmp(t, "invalid", 7) == 0) fe->invalid = true;
	else {
		char* end;
		if (sscanf(t, "n %d %n", &fe->n, &pos) != 1 || fe->n < 1 || fe->n > 8) {
			fprintf(stderr, "ps4_run: bad fetch: %s", line);
			exit(1);
		}
		t += pos;
		for (int i = 0; i < fe->n; i++) {
			while (*t == ' ') t++;
			if (*t != '@' && *t != '#') {
				fprintf(stderr, "ps4_run: bad fetch dword: %s", line);
				exit(1);
			}
			fe->imm[i] = *t == '#';
			fe->v[i]   = (uint32_t)strtoul(t + 1, &end, 0);
			t          = end;
		}
	}
	if (g_meta.nfetch < 63) g_meta.nfetch++;
}

// "tiling B key value ..." from ps4_shc (TilingDesc), parsed by gcn_tiling.h.
static void ParseTiling(const char* line) {
	if (g_meta.ntil >= 16) Die("too many tiling lines", 0);
	const char* why = GcnParseTiling(line, &g_meta.til[g_meta.ntil].binding, &g_meta.til[g_meta.ntil].t);
	if (why) {
		fprintf(stderr, "tiling: %s\n", why);
		Die("tiling line", 0);
	}
	g_meta.ntil++;
}

static int ReadMeta(const char* path, Binding* out, int max) {
	FILE* f = fopen(path, "r");
	if (!f) Die(path, -errno);
	static char line[1 << 17];
	int  n = 0;
	memset(&g_meta, 0, sizeof(g_meta));
	g_meta.flat_dw = 16;
	while (fgets(line, sizeof(line), f) && n < max) {
		int pos = 0;
		if (strncmp(line, "user_data", 9) == 0) {
			char* t = line + 9;
			for (int i = 0; i < 16; i++) g_meta.ud[i] = (uint32_t)strtoul(t, &t, 0);
			g_meta.have_ud = true;
			continue;
		}
		if (sscanf(line, "srt_flat_dw %u", &g_meta.flat_dw) == 1) continue;
		if (sscanf(line, "srt_program %u %n", &g_meta.prog_n, &pos) == 1) {
			if (g_meta.prog_n > 8192) Die("SRT program too long", 0);
			char* t = line + pos;
			for (uint32_t i = 0; i < g_meta.prog_n; i++) g_meta.prog[i] = (uint32_t)strtoul(t, &t, 0);
			continue;
		}
		if (strncmp(line, "guest_image", 11) == 0 && g_meta.nimg < 4) {
			unsigned long long a, b;
			if (sscanf(line, "guest_image %lli %lli %255s", &a, &b, g_meta.img[g_meta.nimg].path) == 3) {
				g_meta.img[g_meta.nimg].addr = a;
				g_meta.img[g_meta.nimg].size = b;
				g_meta.nimg++;
			}
			continue;
		}
		if (strncmp(line, "fetch ", 6) == 0) {
			ParseFetch(line);
			continue;
		}
		if (strncmp(line, "tiling ", 7) == 0) {
			ParseTiling(line);
			continue;
		}
		if (strncmp(line, "binding_end ", 12) == 0) continue; // since step 9: next free binding numbers
		Binding b;
		memset(&b, 0, sizeof(b));
		int formatted, array, depth, atomic;
		if (sscanf(line, "binding %d type %31s written %d formatted %d sharp %x %x %x %x", &b.binding, b.type,
		           &b.written, &formatted, &b.sharp[0], &b.sharp[1], &b.sharp[2], &b.sharp[3]) == 8)
			out[n++] = b;
		else if (sscanf(line, "binding %d type image written %d array %d depth %d atomic %d sharp %x %x %x %x %x %x %x %x",
		                &b.binding, &b.written, &array, &depth, &atomic, &b.sharp[0], &b.sharp[1], &b.sharp[2],
		                &b.sharp[3], &b.sharp[4], &b.sharp[5], &b.sharp[6], &b.sharp[7]) == 13) {
			strcpy(b.type, "image");
			out[n++] = b;
		} else if (sscanf(line, "binding %d type sampler sharp %x %x %x %x", &b.binding, &b.sharp[0], &b.sharp[1],
		                  &b.sharp[2], &b.sharp[3]) == 5) {
			strcpy(b.type, "sampler");
			out[n++] = b;
		} else if (strncmp(line, "binding", 7) == 0) {
			fprintf(stderr, "ps4_run: cannot parse meta line: %s", line);
			exit(1);
		}
	}
	fclose(f);
	return n;
}

// PS4 (gfx7) V# -> base and size in bytes, as shadPS4's AmdGpu::Buffer reads it.
static void SharpRange(const uint32_t s[4], uint64_t* base, uint64_t* size) {
	*base           = s[0] | ((uint64_t)(s[1] & 0xffu) << 32);
	uint32_t stride = (s[1] >> 16) & 0x3fffu;
	*size           = stride ? (uint64_t)s[2] * stride : s[2];
}

// Replay of a capture (recorded by the hook that went with the Vulkan renderer: git show 0e31210:proto/capture/bcps_capture.cpp): every region at its own guest address on the GPU.
typedef struct {
	uint64_t addr, size;
	int      written, image; // image: only image memory, compared through the texture-cache dumps
	Bo       bo;
} Region;

// Captured texture-cache contents of image k (k-th image binding): mip 0, all slices, packed rows.
typedef struct {
	bool     ok;
	uint32_t w, h, d, layers, bits, flags;
} CapImage;
static CapImage g_cap_img[16];

// Our gfx10 linear copy of a tiled PS4 image, in its own BO.
typedef struct {
	int      k, binding;
	bool     written;
	uint32_t w, h, slices, bpe, pitch;
	Bo       bo;
} Shadow;
static Shadow   g_shadow[16];
static int      g_nshadow;
static uint64_t g_shadow_va = 0x0090000000ull;
#define MAX_REGIONS 128
static Region   g_reg[MAX_REGIONS];
static int      g_nreg;
static bool     g_replay;
static uint32_t g_cap_dim[3], g_cap_nt[3], g_cap_flat[256], g_cap_flat_n, g_cap_user_regs = 16;

// CPU pointer for guest [addr, addr+bytes), or NULL when that is not all mapped guest memory.
static void* GuestPtr(uint64_t addr, uint64_t bytes) {
	if (addr + bytes < addr) return NULL;
	if (!g_replay)
		return addr >= GUEST_BASE && addr + bytes <= GUEST_BASE + GUEST_SIZE ? (void*)(uintptr_t)addr : NULL;
	for (int i = 0; i < g_nreg; i++)
		if (addr >= g_reg[i].addr && addr + bytes <= g_reg[i].addr + g_reg[i].size)
			return (uint8_t*)g_reg[i].bo.cpu + (addr - g_reg[i].addr);
	return NULL;
}

// Bytes of mapped guest memory from addr on, inside one region (0 if addr is not mapped).
static uint64_t GuestAvail(uint64_t addr) {
	if (!g_replay) return addr >= GUEST_BASE && addr < GUEST_BASE + GUEST_SIZE ? GUEST_BASE + GUEST_SIZE - addr : 0;
	for (int i = 0; i < g_nreg; i++)
		if (addr >= g_reg[i].addr && addr < g_reg[i].addr + g_reg[i].size) return g_reg[i].addr + g_reg[i].size - addr;
	return 0;
}

static bool ReadGuestMem(void* ctx, uint64_t addr, uint32_t bytes, void* out) {
	(void)ctx;
	const void* p = GuestPtr(addr, bytes);
	if (!p) return false;
	memcpy(out, p, bytes);
	return true;
}

// shadPS4's SharpFetch::Fetch + the post-op of BufferResource/ImageResource/SamplerResource::GetSharp.
// Returns NULL or why the prototype cannot rebuild this sharp.
static const char* FetchSharp(const Fetch* fe, const uint32_t* flat, uint32_t flat_dw, uint32_t* out, int max_dw) {
	if (fe->invalid) return "sharp fetch marked invalid by the recompiler";
	if (fe->r128) return "r128 T# (pitch fix-up) not handled yet";
	if (fe->n > max_dw) return "sharp too large for the binding";
	for (int i = 0; i < fe->n; i++) {
		if (fe->imm[i]) out[i] = fe->v[i];
		else if (fe->v[i] < flat_dw) out[i] = flat[fe->v[i]];
		else return "fetch outside the flat buffer";
	}
	switch (fe->post) {
	case 0: break;                                   // None
	case 1: out[1] |= fe->arg1; break;               // BitwiseOrDw1WithImm
	case 3: out[1] &= ~(0x3fffu << 16);              // ClearStrideAndBitshiftDw2WithImm
	        out[2] <<= fe->arg2; break;
	case 5: out[1] &= fe->arg1; break;               // BitwiseAndDw1WithImm
	default: return "sharp post-op not handled by the prototype yet";
	}
	return NULL;
}

// gfx10 raw storage-buffer descriptor, as RADV writes one (ac_build_raw_buffer_descriptor).
static void Gfx10RawDescriptor(uint64_t va, uint64_t size, uint32_t d[4]) {
	d[0] = (uint32_t)va;
	d[1] = (uint32_t)(va >> 32) & 0xffffu; // stride 0
	d[2] = (uint32_t)size;
	d[3] = 4u | 5u << 3 | 6u << 6 | 7u << 9 // DST_SEL XYZW
	       | 22u << 12                       // FORMAT 32_FLOAT
	       | 1u << 24                        // RESOURCE_LEVEL (gfx10)
	       | 3u << 28;                       // OOB_SELECT raw
}

// ---------------------------------------------------------------------------------------------
// Tests: guest data a PS4 title would have prepared, and the CPU reference.
// Guest layout for every test: constants at +0x00000, input at +0x10000, output at +0x20000.

#define GUEST_CB  (GUEST_BASE + 0x00000)
#define GUEST_IN  (GUEST_BASE + 0x10000)
#define GUEST_OUT (GUEST_BASE + 0x20000)

typedef struct {
	const char* name;
	const char* what;
	void (*fill)(uint32_t n);
	float (*want)(uint32_t i); // i indexes output floats
	uint32_t comps;            // output floats per thread
} Test;

static float* G(uint64_t va) { return (float*)(uintptr_t)va; }

// test_cs: out[i] = in[i] * scale + bias + i (all exact in fp32).
static void FillCs(uint32_t n) {
	G(GUEST_CB)[0] = 3.0f;
	G(GUEST_CB)[1] = -2.0f;
	for (uint32_t i = 0; i < n; i++) G(GUEST_IN)[i] = (float)(i % 17) * 0.5f;
}
static float WantCs(uint32_t i) { return G(GUEST_IN)[i] * G(GUEST_CB)[0] + G(GUEST_CB)[1] + (float)i; }

// test_lds: each group of 256 (4 waves) reverses its slice through LDS: out[g*256 + t] = in[g*256 + 255 - t].
static void FillLds(uint32_t n) {
	for (uint32_t i = 0; i < n; i++) G(GUEST_IN)[i] = (float)i * 0.25f + 1.0f;
}
static float WantLds(uint32_t i) { return G(GUEST_IN)[(i & ~255u) + 255u - (i & 255u)]; }

// test_tex: 64x64 RGBA8 UNORM linear texture at GUEST_IN, group g samples row g at texel centres
// with a point sampler: out[(g*64 + t)*4 + c] = texel(t, g)[c] / 255.
static uint8_t TexByte(uint32_t x, uint32_t y, uint32_t c) {
	switch (c) {
	case 0: return (uint8_t)(x * 4);
	case 1: return (uint8_t)(y * 4);
	case 2: return (uint8_t)((x ^ y) * 3 + 1);
	default: return (uint8_t)(255 - x - y);
	}
}
static void FillTex(uint32_t n) {
	(void)n;
	uint8_t* tex = (uint8_t*)(uintptr_t)GUEST_IN;
	for (uint32_t y = 0; y < 64; y++)
		for (uint32_t x = 0; x < 64; x++)
			for (uint32_t c = 0; c < 4; c++) tex[(y * 64 + x) * 4 + c] = TexByte(x, y, c);
}
static float WantTex(uint32_t i) {
	const uint32_t thread = i / 4, c = i % 4;
	return (float)TexByte(thread % 64, thread / 64, c) / 255.0f;
}

// test_srt: the same formula as test_cs, but every resource behind pointers (an SRT): user data
// s[0:1] -> root table at GUEST_CB+0x100 {V# in, ..., scale at dw8, pointer at dw10} -> table at
// GUEST_CB+0x200 {V# out, bias at dw4}. The tables come from the meta's guest image (make_srt_guest.py).
#define SRT_ROOT (GUEST_CB + 0x100)
#define SRT_LEAF (GUEST_CB + 0x200)
static void FillSrt(uint32_t n) {
	for (uint32_t i = 0; i < n; i++) G(GUEST_IN)[i] = (float)(i % 17) * 0.5f;
}
static float WantSrt(uint32_t i) { return G(GUEST_IN)[i] * G(SRT_ROOT)[8] + G(SRT_LEAF)[4] + (float)i; }

static const Test kTests[] = {
	{"cs", "out[i] = in[i]*scale + bias + i", FillCs, WantCs, 1},
	{"srt", "out[i] = in[i]*scale + bias + i, V#s and constants behind two levels of pointers", FillSrt, WantSrt, 1},
	{"lds", "out[g*256+t] = in[g*256+255-t] through LDS, 4 waves", FillLds, WantLds, 1},
	{"tex", "out[g*64+t] = sample(T#, S#, texel centre (t, g)), RGBA8 64x64", FillTex, WantTex, 4},
	{"img", "out[g*64+t] = image_load(T#, (t, g)), RGBA8 64x64", FillTex, WantTex, 4},
};

static bool GuestOk(uint64_t va, uint64_t bytes) { return GuestPtr(va, bytes) != NULL; }


// ---------------------------------------------------------------------------------------------

typedef struct {
	uint32_t dw[256];
	uint32_t n;
} Ib;

static uint32_t Pkt3(uint32_t op, uint32_t body_dw) {
	return (3u << 30) | (((body_dw - 1u) & 0x3fffu) << 16) | (op << 8) | (1u << 1); // shader type: compute
}
static void Push(Ib* ib, uint32_t v) { if (ib->n < 256) ib->dw[ib->n++] = v; }
static void SetSh(Ib* ib, uint32_t reg, const uint32_t* v, uint32_t n) {
	Push(ib, Pkt3(PKT3_SET_SH_REG, n + 1));
	Push(ib, (reg - SH_REG_BASE) / 4);
	for (uint32_t i = 0; i < n; i++) Push(ib, v[i]);
}

#ifndef PS4_RUN_LIB // cu_test.c includes this file for the helpers above
static void LoadFile(const char* path, void* dst, uint64_t size) {
	FILE* f = fopen(path, "rb");
	if (!f) Die(path, -errno);
	if (fread(dst, 1, size, f) != size) Die(path, 0);
	fclose(f);
}

// dispatch.txt of a capture: dims, flat buffer, regions; each region gets a BO at its guest address,
// filled from before/<addr>.bin. Only the CPU mapping is anywhere; the GPU sees the title's addresses.
static void ReadCapture(Device* d, const char* dir) {
	char path[1024];
	snprintf(path, sizeof(path), "%s/dispatch.txt", dir);
	FILE* f = fopen(path, "r");
	if (!f) Die(path, -errno);
	char*  line = NULL;
	size_t cap  = 0;
	uint64_t total = 0;
	while (getline(&line, &cap, f) > 0) {
		uint64_t a, sz;
		int      w;
		if (sscanf(line, "dim %u %u %u", &g_cap_dim[0], &g_cap_dim[1], &g_cap_dim[2]) == 3) continue;
		if (sscanf(line, "num_thread %u %u %u", &g_cap_nt[0], &g_cap_nt[1], &g_cap_nt[2]) == 3) continue;
		const char* ur = strstr(line, " user_regs ");
		if (strncmp(line, "vgprs ", 6) == 0 && ur) {
			g_cap_user_regs = (uint32_t)strtoul(ur + 11, NULL, 0);
			if (g_cap_user_regs > 16) Die("capture: more than 16 user SGPRs", 0);
			continue;
		}
		if (strncmp(line, "flat ", 5) == 0) {
			char* q      = line + 5;
			g_cap_flat_n = (uint32_t)strtoul(q, &q, 0);
			if (g_cap_flat_n > 256) Die("captured flat buffer larger than 256 dwords", 0);
			for (uint32_t k = 0; k < g_cap_flat_n; k++) g_cap_flat[k] = (uint32_t)strtoul(q, &q, 0);
			continue;
		}
		unsigned k;
		CapImage ci = {0};
		if (sscanf(line, "image_data %u ok guest %*s size %*s width %u height %u depth %u layers %u levels %*u bits %u "
		                 "flags %x", &k, &ci.w, &ci.h, &ci.d, &ci.layers, &ci.bits, &ci.flags) == 7 && k < 16) {
			ci.ok = true;
			g_cap_img[k] = ci;
			continue;
		}
		int img = 0;
		if (sscanf(line, "region %" SCNx64 " %" SCNx64 " written %d image %d", &a, &sz, &w, &img) >= 3) {
			if (g_nreg >= MAX_REGIONS) Die("too many capture regions", 0);
			if ((a | sz) & 0xfffu || sz == 0) Die("capture region not page-aligned", 0);
			if (a < TABLE_VA_OWN + TABLE_SIZE && a + sz > IB_VA) Die("capture region overlaps the runner's own VAs", 0);
			if (a < 0x200000u || a + sz > (uint64_t)d->info.virtual_address_max)
				Die("capture region outside the GPU's user VA range", 0);
			Region* r = &g_reg[g_nreg++];
			r->addr = a;
			r->size = sz;
			r->written = w;
			r->image   = img;
			BoMake(d, &r->bo, sz, 0, NULL, a, 0);
			snprintf(path, sizeof(path), "%s/before/%" PRIx64 ".bin", dir, a);
			LoadFile(path, r->bo.cpu, sz);
			FlushCpu(r->bo.cpu, sz);
			total += sz;
		}
	}
	free(line);
	fclose(f);
	if (!g_cap_dim[0] || !g_cap_dim[1] || !g_cap_dim[2]) Die("capture has no dispatch size", 0);
	printf("capture %s: %d regions, %" PRIu64 " KiB, dispatch %ux%ux%u groups of %ux%ux%u\n", dir, g_nreg, total >> 10,
	       g_cap_dim[0], g_cap_dim[1], g_cap_dim[2], g_cap_nt[0], g_cap_nt[1], g_cap_nt[2]);
}

// A tiled PS4 image: our gfx10 linear copy in its own BO (one mip; rows padded to 256 bytes, slices
// back to back, as addrlib lays out gfx10 linear). The texels come from our detiler over guest memory,
// or, for images the GPU drew in the game, from shadPS4's texture cache (guest memory is stale there).
// Where both exist the two are compared: that checks the detiler. Returns the VA, 0 for a linear image.
static uint64_t PrepareShadow(Device* d, const Binding* b, int k, const char* capdir, const char** why) {
	const uint32_t* t = b->sharp;
	const uint32_t  tiling = (t[3] >> 20) & 0x1fu, type = t[3] >> 28;
	*why = NULL;
	if (tiling == 8 || tiling == 31) return 0;
	const GcnTiling* tl = NULL;
	for (int i = 0; i < g_meta.ntil; i++)
		if (g_meta.til[i].binding == b->binding) tl = &g_meta.til[i].t;
	if (!tl) return (*why = "tiled image without a tiling line in the meta"), 0;
	if (tl->block || tl->samples != 1 || (tl->bits != 8 && tl->bits != 16 && tl->bits != 32 && tl->bits != 64 &&
	                                      tl->bits != 128))
		return (*why = "tiled image: block-compressed, MSAA or 96-bit not handled yet"), 0;
	if (tl->levels != 1) return (*why = "tiled image with mips not handled yet"), 0;
	if (g_nshadow >= 16) return (*why = "too many tiled images"), 0;
	const uint32_t w = tl->width, h = tl->height, bpe = tl->bits / 8;
	const uint32_t slices = type == 10 ? tl->depth : tl->layers;
	const uint32_t pitch  = (w * bpe + 255u) / 256u * 256u / bpe;
	const uint64_t bytes  = (uint64_t)pitch * h * slices * bpe;
	const uint64_t size   = (bytes + 0xffffu) & ~(uint64_t)0xffffu;
	const uint64_t base   = ((uint64_t)t[0] | (uint64_t)(t[1] & 0x3fu) << 32) << 8;
	const uint8_t* tiled  = GuestPtr(base, tl->size);
	const uint64_t va     = g_shadow_va;
	g_shadow_va += size;
	for (int i = 0; i < g_nreg; i++)
		if (va < g_reg[i].addr + g_reg[i].size && va + size > g_reg[i].addr) Die("shadow image VA overlaps the capture", 0);
	Shadow* sh = &g_shadow[g_nshadow++];
	*sh = (Shadow){.k = k, .binding = b->binding, .written = b->written != 0, .w = w, .h = h, .slices = slices,
	               .bpe = bpe, .pitch = pitch};
	BoMake(d, &sh->bo, size, 0, NULL, va, 0);

	const CapImage* ci    = g_replay && k >= 0 && k < 16 && g_cap_img[k].ok ? &g_cap_img[k] : NULL;
	uint8_t*        cache = NULL;
	if (ci && (ci->w != w || ci->h != h || ci->bits != tl->bits || ci->d * ci->layers != slices)) {
		printf("binding %d: texture-cache image %ux%ux%u differs from the T#, not used\n", b->binding, ci->w, ci->h,
		       ci->d * ci->layers);
		ci = NULL;
	}
	if (ci) {
		char path[1024];
		cache = malloc((size_t)w * h * slices * bpe);
		if (!cache) Die("malloc", -ENOMEM);
		snprintf(path, sizeof(path), "%s/before/img%d.bin", capdir, k);
		LoadFile(path, cache, (uint64_t)w * h * slices * bpe);
	}
	const bool gpu_drawn = ci && (ci->flags & 0xcu); // GpuDirty | GpuModified in shadPS4's texture cache
	if (!tiled && !cache) return (*why = "tiled image with no data (outside guest memory, no capture)"), 0;
	uint64_t mism = 0, texels = 0;
	uint8_t* dst = sh->bo.cpu;
	for (uint32_t z = 0; z < slices; z++) {
		for (uint32_t y = 0; y < h; y++) {
			for (uint32_t x = 0; x < w; x++) {
				const uint8_t* c = cache ? cache + (((uint64_t)z * h + y) * w + x) * bpe : NULL;
				const uint8_t* g = NULL;
				if (tiled) {
					const uint32_t off = GcnTiledOffset(tl, 0, x, y, z);
					if (off + bpe <= tl->size) g = tiled + off;
				}
				if (c && g) {
					texels++;
					mism += memcmp(c, g, bpe) != 0;
				}
				const uint8_t* src = (gpu_drawn || !g) ? c : g;
				if (src) memcpy(dst + (((uint64_t)z * h + y) * pitch + x) * bpe, src, bpe);
			}
		}
	}
	FlushCpu(sh->bo.cpu, size);
	printf("binding %d: tiled image (mode %u, %s) %ux%ux%u, %u-bit -> gfx10 linear copy at %#" PRIx64
	       ", pitch %u; texels from %s",
	       b->binding, tl->tile, tl->macro ? "macro" : "micro", w, h, slices, tl->bits, va, pitch,
	       gpu_drawn ? "shadPS4's texture cache (the GPU drew it)" : tiled ? "our detiler" : "shadPS4's texture cache");
	if (texels) printf("; detiler vs texture cache: %" PRIu64 " of %" PRIu64 " texels differ%s", mism, texels,
	                   gpu_drawn ? " (expected: guest memory is stale)" : "");
	printf("\n");
	free(cache);
	return va;
}

// Distance in units in the last place between two fp32 bit patterns (huge if the sign differs).
static uint32_t Ulp(uint32_t a, uint32_t b) {
	if ((a ^ b) & 0x80000000u) return (a & 0x7fffffffu) == 0 && (b & 0x7fffffffu) == 0 ? 0 : 0xffffffffu;
	return a > b ? a - b : b - a;
}

// Written regions after our dispatch against shadPS4's after/<addr>.bin. 0 exact, 1 within 4 ulp, 2 differs.
static int ReplayCompare(const char* dir) {
	char     path[1024];
	int      verdict = 0;
	uint64_t all_changed = 0, all_diff = 0;
	for (int i = 0; i < g_nreg; i++) {
		const Region* r = &g_reg[i];
		if (!r->written || r->image) continue; // image memory: compared below through the texture cache
		uint32_t* want   = malloc(r->size);
		uint32_t* before = malloc(r->size);
		if (!want || !before) Die("malloc", -ENOMEM);
		snprintf(path, sizeof(path), "%s/after/%" PRIx64 ".bin", dir, r->addr);
		LoadFile(path, want, r->size);
		snprintf(path, sizeof(path), "%s/before/%" PRIx64 ".bin", dir, r->addr);
		LoadFile(path, before, r->size);
		const uint32_t* got = r->bo.cpu;
		uint64_t changed = 0, ours_changed = 0, diff = 0;
		uint32_t worst = 0;
		for (uint64_t k = 0; k < r->size / 4; k++) {
			changed += want[k] != before[k];
			ours_changed += got[k] != before[k];
			if (got[k] == want[k]) continue;
			const uint32_t u = Ulp(got[k], want[k]);
			if (u > worst) worst = u;
			if (diff++ < 6)
				printf("  %#" PRIx64 ": ours %08x (%g), shadPS4 %08x (%g), before %08x\n", r->addr + k * 4, got[k],
				       *(const float*)&got[k], want[k], *(const float*)&want[k], before[k]);
		}
		printf("region %#" PRIx64 " (%" PRIu64 " KiB): shadPS4 changed %" PRIu64 " dwords, we changed %" PRIu64
		       ", %" PRIu64 " differ",
		       r->addr, r->size >> 10, changed, ours_changed, diff);
		if (diff) printf(" (largest gap %u ulp)", worst);
		printf("\n");
		if (diff) verdict = worst <= 4 && verdict < 2 ? 1 : 2;
		all_changed += changed;
		all_diff += diff;
		free(want);
		free(before);
	}
	for (int i = 0; i < g_nshadow; i++) {
		const Shadow* sh = &g_shadow[i];
		if (!sh->written) continue;
		char           path[1024];
		const uint64_t n = (uint64_t)sh->w * sh->h * sh->slices, bytes = n * sh->bpe;
		uint8_t*       want = malloc(bytes);
		uint8_t*       before = malloc(bytes);
		if (!want || !before) Die("malloc", -ENOMEM);
		snprintf(path, sizeof(path), "%s/after/img%d.bin", dir, sh->k);
		FILE* f = fopen(path, "rb");
		if (!f) {
			printf("image binding %d: no texture-cache dump after the dispatch, not compared\n", sh->binding);
			verdict = 2;
			free(want);
			free(before);
			continue;
		}
		fclose(f);
		LoadFile(path, want, bytes);
		snprintf(path, sizeof(path), "%s/before/img%d.bin", dir, sh->k);
		LoadFile(path, before, bytes);
		uint64_t changed = 0, diff = 0;
		uint32_t worst = 0;
		for (uint64_t q = 0; q < n; q++) {
			const uint32_t z = (uint32_t)(q / ((uint64_t)sh->w * sh->h)), y = (uint32_t)(q / sh->w % sh->h),
			               x = (uint32_t)(q % sh->w);
			const uint8_t* got = (const uint8_t*)sh->bo.cpu + (((uint64_t)z * sh->h + y) * sh->pitch + x) * sh->bpe;
			const uint8_t* w8  = want + q * sh->bpe;
			changed += memcmp(w8, before + q * sh->bpe, sh->bpe) != 0;
			if (memcmp(got, w8, sh->bpe) == 0) continue;
			uint32_t u = 0; // per channel: ulp for 32-bit words, absolute difference for bytes/halves
			if (sh->bpe % 4 == 0) {
				for (uint32_t c = 0; c < sh->bpe; c += 4) {
					uint32_t a, bb;
					memcpy(&a, got + c, 4);
					memcpy(&bb, w8 + c, 4);
					const uint32_t uu = Ulp(a, bb);
					if (uu > u) u = uu;
				}
			} else {
				for (uint32_t c = 0; c < sh->bpe; c++) {
					const uint32_t uu = got[c] > w8[c] ? got[c] - w8[c] : w8[c] - got[c];
					if (uu > u) u = uu;
				}
			}
			if (u > worst) worst = u;
			if (diff++ < 6) {
				printf("  image %d texel (%u,%u,%u): ours", sh->binding, x, y, z);
				for (uint32_t c = 0; c < sh->bpe; c++) printf(" %02x", got[c]);
				printf(", shadPS4");
				for (uint32_t c = 0; c < sh->bpe; c++) printf(" %02x", w8[c]);
				printf("\n");
			}
		}
		printf("image binding %d (%ux%ux%u): shadPS4 changed %" PRIu64 " texels, %" PRIu64 " differ", sh->binding, sh->w,
		       sh->h, sh->slices, changed, diff);
		if (diff) printf(" (largest gap %u)", worst);
		printf("\n");
		if (diff) verdict = worst <= 4 && verdict < 2 ? 1 : 2;
		all_changed += changed * sh->bpe / 4;
		all_diff += diff;
		free(want);
		free(before);
	}
	printf("%s: %" PRIu64 " dwords written by shadPS4, %" PRIu64 " differ\n",
	       verdict == 0 ? "REPLAY EXACT" : verdict == 1 ? "REPLAY CLOSE" : "REPLAY DIFF", all_changed, all_diff);
	return verdict;
}

int main(int argc, char** argv) {
	if (argc < 2) {
		fprintf(stderr, "usage: ps4_run PREFIX [groups] [test: cs|srt|lds|tex|img]\n"
		                "       ps4_run PREFIX --replay CAPTURE_DIR\n");
		return 1;
	}
	const char* prefix  = argv[1];
	const char* capdir  = argc > 3 && strcmp(argv[2], "--replay") == 0 ? argv[3] : NULL;
	g_replay            = capdir != NULL;
	uint32_t    groups  = !g_replay && argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 0) : 4;
	const char* tname   = g_replay ? "replay" : argc > 3 ? argv[3] : "cs";
	char        path[512];
	static const Test kReplay = {"replay", "dispatch captured from a title, compared with shadPS4", NULL, NULL, 1};
	const Test* test    = g_replay ? &kReplay : NULL;
	for (size_t i = 0; i < sizeof(kTests) / sizeof(kTests[0]); i++)
		if (strcmp(kTests[i].name, tname) == 0) test = &kTests[i];
	if (!test) {
		fprintf(stderr, "ps4_run: unknown test %s\n", tname);
		return 1;
	}

	Dump dump;
	snprintf(path, sizeof(path), "%s.txt", prefix);
	ReadDump(path, &dump);
	Binding binds[16];
	snprintf(path, sizeof(path), "%s.meta", prefix);
	int nb = ReadMeta(path, binds, 16);

	// What this runner knows how to feed. Anything else stops here, before the GPU.
	bool abi_ok = dump.own_abi ? true : (dump.set0_sgpr >= 0 && dump.address32_hi == 0xffff8000u);
	// LDS: the allocation comes from rsrc2.LDS_SIZE (512-byte units, at most 64 KiB per workgroup).
	uint32_t lds_alloc = ((dump.rsrc2 >> 15) & 0x1ffu) * 512u;
	if (dump.lds > lds_alloc || lds_alloc > 65536u) {
		fprintf(stderr, "ps4_run: LDS %u bytes but rsrc2 allocates %u\n", dump.lds, lds_alloc);
		return 1;
	}
	for (int i = 0; i < 3; i++) {
		if (dump.num_thread[i] == 0 || dump.num_thread[i] > 1024) {
			fprintf(stderr, "ps4_run: bad workgroup size %u\n", dump.num_thread[i]);
			return 1;
		}
	}
	if (dump.slot != 16 && dump.slot != 32) {
		fprintf(stderr, "ps4_run: table slot %u not handled\n", dump.slot);
		return 1;
	}
	if (dump.scratch || dump.wave_size != 64 || !abi_ok) {
		fprintf(stderr, "ps4_run: unsupported shader (scratch %u lds %u wave %u set0 %d hi %#x)\n", dump.scratch,
		        dump.lds, dump.wave_size, dump.set0_sgpr, dump.address32_hi);
		return 1;
	}
	for (int i = 0; i < dump.ud_count; i++) {
		if (dump.ud_index[i] != 0) { // only AC_UD_SCRATCH_RING_OFFSETS, unused without scratch
			fprintf(stderr, "ps4_run: user SGPR kind %d not handled\n", dump.ud_index[i]);
			return 1;
		}
	}
	uint32_t user_sgprs = (dump.rsrc2 >> 1) & 0x1fu;
	if (dump.own_abi ? user_sgprs != 2 : dump.set0_sgpr >= (int)user_sgprs) {
		fprintf(stderr, "ps4_run: descriptor set SGPR %d outside %u user SGPRs\n", dump.set0_sgpr, user_sgprs);
		return 1;
	}

	Device d;
	DeviceOpen(&d, "/dev/dri/renderD128");
	printf("device %#x, high VA %#" PRIx64 "..%#" PRIx64 "\n", d.info.device_id, (uint64_t)d.info.high_va_offset,
	       (uint64_t)d.info.high_va_max);

	Bo ib, code, table, guest;
	BoMake(&d, &ib, 64 * KiB, AMDGPU_GEM_CREATE_CPU_GTT_USWC, NULL, IB_VA, AMDGPU_VM_MTYPE_UC);
	BoMake(&d, &code, 64 * KiB, AMDGPU_GEM_CREATE_CPU_GTT_USWC, NULL, CODE_VA, 0);
	uint64_t table_va = dump.own_abi ? TABLE_VA_OWN : ((uint64_t)dump.address32_hi << 32) | TABLE_VA_LO;
	printf("ABI: %s, %u-byte slots, LDS %u bytes; test %s: %s\n",
	       dump.own_abi ? "own (s[0:1] = table)" : "RADV (s[set0] = 32-bit set pointer)", dump.slot, dump.lds,
	       test->name, test->what);
	BoMake(&d, &table, TABLE_SIZE, 0, NULL, table_va, 0);
	if (g_replay) {
		memset(&guest, 0, sizeof(guest));
		ReadCapture(&d, capdir);
		for (int i = 0; i < 3; i++)
			if (g_cap_nt[i] != dump.num_thread[i]) Die("workgroup size differs between capture and compile", 0);
	} else {
		BoMake(&d, &guest, GUEST_SIZE, 0, (void*)GUEST_BASE, GUEST_BASE, 0); // identity: CPU == GPU address
		printf("guest memory: CPU %p, GPU %#" PRIx64 "; descriptor table at GPU %#" PRIx64 "\n", guest.cpu,
		       guest.va, table.va);
	}

	// Code: the ACO binary, copied as RADV uploads it.
	snprintf(path, sizeof(path), "%s.bin", prefix);
	FILE* f = fopen(path, "rb");
	if (!f) Die(path, -errno);
	size_t got = fread(code.cpu, 1, code.size, f);
	fclose(f);
	if (got == 0 || got != dump.code_size) Die("code size mismatch with dump", 0);
	FlushCpu(code.cpu, code.size);

	// Test data, laid out as the PS4 title would have it.
	float*   out = g_replay ? NULL : G(GUEST_OUT);
	uint32_t n   = groups * dump.num_thread[0] * dump.num_thread[1] * dump.num_thread[2];
	if (!g_replay && (n == 0 || (uint64_t)n * 4u * test->comps > 0x10000u)) { // every test buffer is 64 KiB
		fprintf(stderr, "ps4_run: %u threads do not fit the test buffers\n", n);
		return 1;
	}
	for (int k = 0; k < g_meta.nimg && !g_replay; k++) { // memory the shader was compiled against
		const uint64_t a = g_meta.img[k].addr, sz = g_meta.img[k].size;
		if (a < GUEST_BASE || a + sz > GUEST_BASE + GUEST_SIZE) Die("guest image outside guest memory", 0);
		FILE* gi = fopen(g_meta.img[k].path, "rb");
		if (!gi || fread((void*)(uintptr_t)a, 1, sz, gi) != sz) Die(g_meta.img[k].path, -errno);
		fclose(gi);
		printf("guest image %s at %#" PRIx64 " (%" PRIu64 " bytes)\n", g_meta.img[k].path, a, sz);
	}
	if (!g_replay) {
		test->fill(n);
		for (uint32_t i = 0; i < n * test->comps; i++) out[i] = -12345.0f;
		FlushCpu(guest.cpu, guest.size);
	}

	// Flat buffer for this dispatch: user data, then the SRT walk over guest memory.
	if (g_meta.flat_dw < 16 || g_meta.flat_dw > 256) Die("flat buffer size", 0);
	uint32_t flat[256] = {0};
	memcpy(flat, g_meta.ud, sizeof(g_meta.ud));
	if (g_meta.prog_n) {
		const SrtResult sr = SrtRun(g_meta.prog, g_meta.prog_n, g_meta.ud, flat, g_meta.flat_dw, ReadGuestMem, NULL);
		if (sr.error) {
			fprintf(stderr, "ps4_run: SRT program: %s\n", sr.error);
			return 1;
		}
		printf("SRT walk: %u instruction words, flat buffer %u dwords, %u reads outside guest memory\n",
		       g_meta.prog_n, g_meta.flat_dw, sr.failed_reads);
		printf("flat[16..]:");
		for (uint32_t k = 16; k < g_meta.flat_dw; k++) printf(" %08x", flat[k]);
		printf("\n");
	}
	if (g_replay) { // our walk over the captured memory against shadPS4's JIT walker in the game
		uint32_t bad = 0;
		if (g_cap_flat_n != g_meta.flat_dw) Die("flat buffer size differs from shadPS4's", 0);
		for (uint32_t k = 0; k < g_cap_flat_n; k++) {
			// Past the title's user SGPRs shadPS4 copies stale register values; the hardware puts the
			// workgroup ids there and the shader never reads those words from the flat buffer.
			if (k >= g_cap_user_regs && k < 16) continue;
			if (flat[k] != g_cap_flat[k] && bad++ < 4)
				printf("  flat[%u]: ours %08x, shadPS4 %08x\n", k, flat[k], g_cap_flat[k]);
		}
		printf("flat buffer: %s shadPS4's (%u dwords, %u differ)\n", bad ? "DIFFERS from" : "matches", g_cap_flat_n,
		       bad);
		if (bad) return 3;
	}
	// Sharps for this dispatch, rebuilt from the flat buffer; they must match what the recompiler saw.
	for (int i = 0; i < nb; i++) {
		const Fetch* fe = NULL;
		for (int k = 0; k < g_meta.nfetch; k++)
			if (g_meta.fetch[k].binding == binds[i].binding) fe = &g_meta.fetch[k];
		if (!fe) continue;
		uint32_t    sh[8] = {0};
		const char* why   = FetchSharp(fe, flat, g_meta.flat_dw, sh, 8);
		if (why) {
			fprintf(stderr, "ps4_run: binding %d: %s\n", binds[i].binding, why);
			return 1;
		}
		if (memcmp(sh, binds[i].sharp, (size_t)fe->n * 4) != 0)
			printf("binding %d: runtime sharp differs from the one the recompiler saw\n", binds[i].binding);
		memcpy(binds[i].sharp, sh, (size_t)fe->n * 4);
	}

	// Descriptor table: binding i at slot * i, each a gfx10 descriptor built from the title's sharp.
	const uint32_t sdw  = dump.slot / 4;
	const uint64_t table_end = dump.own_abi ? dump.push_offset : TABLE_SIZE;
	uint32_t* desc = (uint32_t*)table.cpu;
	int       img_k = 0; // k-th image binding = shadPS4's info.images[k] = the capture's img<k>
	for (int i = 0; i < nb; i++) {
		const bool is_image = strcmp(binds[i].type, "image") == 0, is_sampler = strcmp(binds[i].type, "sampler") == 0;
		const bool is_flat = strcmp(binds[i].type, "flatbuf") == 0;
		if (strcmp(binds[i].type, "guest") != 0 && !is_image && !is_sampler && !is_flat) {
			fprintf(stderr, "ps4_run: binding %d of type %s not handled\n", binds[i].binding, binds[i].type);
			return 1;
		}
		if (binds[i].binding < 0 || (uint64_t)(binds[i].binding + 1) * dump.slot > table_end || table_end > TABLE_SIZE ||
		    (is_image && dump.slot < 32)) {
			fprintf(stderr, "ps4_run: binding %d outside the table\n", binds[i].binding);
			return 1;
		}
		if (is_image || is_sampler) {
			uint32_t*   d10    = &desc[binds[i].binding * sdw];
			const char* why    = NULL;
			uint64_t    shadow = is_image ? PrepareShadow(&d, &binds[i], img_k++, capdir, &why) : 0;
			if (!why) why = is_image ? Gfx10Image(binds[i].sharp, d10, shadow, 0, false, GuestOk) : Gfx10Sampler(binds[i].sharp, d10);
			if (why) {
				fprintf(stderr, "ps4_run: binding %d (%s): %s\n", binds[i].binding, binds[i].type, why);
				return 1;
			}
			const int nd = is_image ? 8 : 4;
			printf("binding %d: PS4 %s", binds[i].binding, is_image ? "T#" : "S#");
			for (int k = 0; k < nd; k++) printf(" %08x", binds[i].sharp[k]);
			printf("\n           -> gfx10");
			for (int k = 0; k < nd; k++) printf(" %08x", d10[k]);
			printf("\n");
			continue;
		}
		if (is_flat) { // the flat buffer itself, at FLAT_OFFSET in the table BO
			if (!dump.own_abi || FLAT_OFFSET + g_meta.flat_dw * 4u > TABLE_SIZE || dump.push_offset > FLAT_OFFSET)
				Die("no room for the flat buffer in the table", 0);
			memcpy((uint8_t*)table.cpu + FLAT_OFFSET, flat, g_meta.flat_dw * 4u);
			uint32_t* d10 = &desc[binds[i].binding * sdw];
			Gfx10RawDescriptor(table.va + FLAT_OFFSET, g_meta.flat_dw * 4u, d10);
			printf("binding %d: flat buffer, %u dwords -> gfx10 %08x %08x %08x %08x\n", binds[i].binding, g_meta.flat_dw,
			       d10[0], d10[1], d10[2], d10[3]);
			continue;
		}
		uint64_t base, size;
		SharpRange(binds[i].sharp, &base, &size);
		if (g_replay && size > GuestAvail(base) && GuestAvail(base) > 0) { // shadPS4 clamps to the mapping too
			printf("binding %d: size %#" PRIx64 " clamped to the mapped %#" PRIx64 "\n", binds[i].binding, size,
			       GuestAvail(base));
			size = GuestAvail(base);
		}
		if (!GuestPtr(base, size) || size == 0) {
			fprintf(stderr, "ps4_run: binding %d [%#" PRIx64 ", +%#" PRIx64 ") outside guest memory\n",
			        binds[i].binding, base, size);
			return 1;
		}
		uint32_t* d10 = &desc[binds[i].binding * sdw];
		Gfx10RawDescriptor(base, size, d10);
		printf("binding %d: PS4 V# %08x %08x %08x %08x -> gfx10 %08x %08x %08x %08x\n", binds[i].binding,
		       binds[i].sharp[0], binds[i].sharp[1], binds[i].sharp[2], binds[i].sharp[3], d10[0], d10[1], d10[2],
		       d10[3]);
	}
	FlushCpu(table.cpu, table.size);

	// PM4: program, registers, user SGPRs, one DISPATCH_DIRECT.
	Ib p = {.n = 0};
	uint32_t pgm[2] = {(uint32_t)(code.va >> 8), (uint32_t)(code.va >> 40)};
	SetSh(&p, COMPUTE_PGM_LO, pgm, 2);
	uint32_t rsrc12[2] = {dump.rsrc1, dump.rsrc2};
	SetSh(&p, COMPUTE_PGM_RSRC1, rsrc12, 2);
	SetSh(&p, COMPUTE_PGM_RSRC3, &dump.rsrc3, 1);
	SetSh(&p, COMPUTE_RESOURCE_LIMITS, &dump.resource_limits, 1);
	uint32_t zero = 0;
	SetSh(&p, COMPUTE_TMPRING_SIZE, &zero, 1);
	uint32_t all[2] = {0xffffffffu, 0xffffffffu};
	SetSh(&p, COMPUTE_STATIC_THREAD_MGMT_SE0, all, 2);
	SetSh(&p, COMPUTE_STATIC_THREAD_MGMT_SE2, all, 2);
	uint32_t start[3] = {0, 0, 0};
	SetSh(&p, COMPUTE_START_X, start, 3);
	SetSh(&p, COMPUTE_NUM_THREAD_X, dump.num_thread, 3);
	uint32_t ud[16] = {0};
	if (dump.own_abi) {
		ud[0] = (uint32_t)table.va;
		ud[1] = (uint32_t)(table.va >> 32);
	} else {
		ud[dump.set0_sgpr] = TABLE_VA_LO;
	}
	SetSh(&p, COMPUTE_USER_DATA_0, ud, user_sgprs);
	Push(&p, Pkt3(PKT3_DISPATCH_DIRECT, 4));
	Push(&p, g_replay ? g_cap_dim[0] : groups);
	Push(&p, g_replay ? g_cap_dim[1] : 1);
	Push(&p, g_replay ? g_cap_dim[2] : 1);
	Push(&p, 1u | 1u << 2 | 1u << 6); // COMPUTE_SHADER_EN | FORCE_START_AT_0 | ORDER_MODE; wave64
	while (p.n & 7u) Push(&p, 0xffff1000u);
	memcpy(ib.cpu, p.dw, p.n * 4);
	FlushCpu(ib.cpu, p.n * 4);

	// Submit on compute ring 0 and wait.
	struct drm_amdgpu_bo_list_entry entries[3 + MAX_REGIONS + 16] = {{ib.handle, 0}, {code.handle, 0}, {table.handle, 0}};
	uint32_t nentries = 3;
	for (int i = 0; i < g_nshadow; i++) entries[nentries++] = (struct drm_amdgpu_bo_list_entry){g_shadow[i].bo.handle, 0};
	if (g_replay)
		for (int i = 0; i < g_nreg; i++) entries[nentries++] = (struct drm_amdgpu_bo_list_entry){g_reg[i].bo.handle, 0};
	else
		entries[nentries++] = (struct drm_amdgpu_bo_list_entry){guest.handle, 0};
	struct drm_amdgpu_bo_list_in list = {0};
	list.operation    = ~0u;
	list.list_handle  = ~0u;
	list.bo_number    = nentries;
	list.bo_info_size = sizeof(entries[0]);
	list.bo_info_ptr  = (uintptr_t)entries;
	struct drm_amdgpu_cs_chunk_ib ibc = {0};
	ibc.va_start = ib.va;
	ibc.ib_bytes = p.n * 4;
	ibc.ip_type  = AMDGPU_HW_IP_COMPUTE;
	struct drm_amdgpu_cs_chunk chunks[2] = {
		{AMDGPU_CHUNK_ID_IB, sizeof(ibc) / 4, (uintptr_t)&ibc},
		{AMDGPU_CHUNK_ID_BO_HANDLES, sizeof(list) / 4, (uintptr_t)&list}};
	uint64_t           chunk_ptrs[2] = {(uintptr_t)&chunks[0], (uintptr_t)&chunks[1]};
	union drm_amdgpu_cs cs = {0};
	cs.in.ctx_id     = d.ctx;
	cs.in.num_chunks = 2;
	cs.in.chunks     = (uintptr_t)chunk_ptrs;
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	int r = Ioctl(d.fd, DRM_IOCTL_AMDGPU_CS, &cs);
	if (r) Die("CS submit", r);
	union drm_amdgpu_wait_cs w = {0};
	w.in.handle  = cs.out.handle;
	w.in.timeout = (uint64_t)t0.tv_sec * 1000000000ull + (uint64_t)t0.tv_nsec + 3000000000ull;
	w.in.ip_type = AMDGPU_HW_IP_COMPUTE;
	w.in.ctx_id  = d.ctx;
	r = Ioctl(d.fd, DRM_IOCTL_AMDGPU_WAIT_CS, &w);
	clock_gettime(CLOCK_MONOTONIC, &t1);
	if (r) Die("WAIT_CS", r);
	if (w.out.status) Die("WAIT_CS timeout", 0);
	int64_t state = ContextState(&d);
	printf("job done in %.1f us, context state %#" PRIx64 "\n",
	       (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3, (uint64_t)state);

	if (g_replay) {
		if (state != 0) {
			printf("FAIL: context state %#" PRIx64 " after the dispatch\n", (uint64_t)state);
			return 2;
		}
		return ReplayCompare(capdir) == 2 ? 2 : 0;
	}

	// Check against the CPU reference (all exact in fp32).
	uint32_t bad = 0;
	n *= test->comps;
	for (uint32_t i = 0; i < n; i++) {
		float want = test->want(i);
		if (out[i] != want) {
			if (bad++ < 8) printf("  out[%u] = %g, expected %g\n", i, out[i], want);
		}
	}
	printf("out[0..4] = %g %g %g %g %g; out[%u] = %g\n", out[0], out[1], out[2], out[3], out[4], n - 1, out[n - 1]);
	printf("%s: %u of %u values match the CPU reference\n", bad == 0 && state == 0 ? "PASS" : "FAIL", n - bad, n);
	return bad == 0 && state == 0 ? 0 : 2;
}
#endif
