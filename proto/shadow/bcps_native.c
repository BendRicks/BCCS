// SPDX-License-Identifier: GPL-2.0-only
// (its device and submission helpers follow KytyPS5-Native's tools/bc250-native-probe/probe.c, GPL-2.0-only)
//
// Native gfx10 submission for the shadow library (see bcps_native.h). This is ps4_draw's raw-amdgpu path as a
// reusable C library: fixed IB/code/table/fence/spare BOs, guest memory as GEM_USERPTR read-only BOs at the
// PS4 GPU addresses, the same sampled-image copies as ps4_draw (in-process addrlib via ps4aco_texture), target
// clearing and raw readback.

#define _GNU_SOURCE
#include <drm/amdgpu_drm.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <drm/drm.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <linux/futex.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "bcps_wait.h"
#include "bcps_native.h"
#include "bcps_csscan.h"
#include "bcps_delta.h"
#include "gfx10_desc.h"
#include "range_index.h"
#include "lo_sort.h"

#define KIB 1024ull
#define IB_VA (P4G_OWN_VA + 0x21C0000000ull)
#define IB2_VA (P4G_OWN_VA + 0x21D0000000ull) // BCPS_NATIVE_ROLL: the frames take turns
#define VS_VA (P4G_OWN_VA + 0x81000000ull)
#define PS_VA (P4G_OWN_VA + 0x81010000ull)
#define HS_VA (P4G_OWN_VA + 0x81020000ull)
#define TABLE_VA (P4G_OWN_VA + 0x82000000ull)
#define RINGDESC_VA (P4G_OWN_VA + 0x83000000ull)
#define TESS_RING_VA (P4G_OWN_VA + 0x84000000ull)
#define TESS_RING_SIZE (8ull * 1024 * 1024)
#define STAT_SIZE (1ull << 20) // behind it, for DrawStat
#define GSVS_RING_VA (P4G_OWN_VA + 0x21A0000000ull) // ps4gfx.c has the same two
#define GSVS_RING_SIZE ((uint64_t)48 * 1024 * 1024)
#define FENCE_VA (P4G_OWN_VA + 0x85000000ull)
#define FENCE_PAGES_VA (P4G_OWN_VA + 0x2060000000ull)
#define SPARE_VA (P4G_OWN_VA + 0x86000000ull)
#define GDS_VA (P4G_OWN_VA + 0x87000000ull)
#define QUERY_VA (GDS_VA + 0x100000) // bcps_native_query
#define GDS_BYTES (64 * KIB)
#define BORDER_VA (GDS_VA + GDS_BYTES) // the border colours, 4096 of 16 bytes, behind the GDS in the same BO
#define SPARE_FLAT_VS (SPARE_VA + 256)
#define SPARE_FLAT_PS (SPARE_VA + 32768)
#define SHADOW_VA (P4G_OWN_VA + 0x90000000ull)
#define SHADOW_END (SHADOW_VA + 0x10000000ull)
// Persistent compute-write shadow resources live between compute dispatches and draws, in the VA gap
// between the dynamic shadow window and the live render targets (0xC0000000.. in it). Linearized storage images and
// raw storage buffers stay in their own BOs; guest memory is only updated when a reader needs a different view
// (or at frame end with BCPS_NATIVE_CS_FLUSH=end).
// 512 MB and 128 places were not enough for a game that keeps much of its scene in volumes and buffers: what is needed in
// every frame pushed itself out. How much is really used depends on the free memory (MemRoom).
#define CP_VA (P4G_OWN_VA + 0x3400000000ull)
#define CP_END (P4G_OWN_VA + 0x3600000000ull)
#define CP_MAX 512
#define CPQ_GAP   4 // history images take turns: written every second or third frame
#define CPQ_BURST 4 // or so often in this frame already; written back once when the frame ends (CpBurstEnd)
#define CPQ_RECUR 3
static int g_cp_n; // places in use lie below this one
#define DYN_MAX 1024
#define BO_LIST_MAX 4096
// One frame can render >96 independent targets once layered colour/depth slices are split into
// native surfaces (135 in the first gameplay frames); keep enough slots that a whole frame stays resident.
#define TARGET_MAX 256
#define RAW_GONE TARGET_MAX
#define TARGET_USED_MAX 12
// Prepared texture shadows kept across native draws (live path): the same guest texture would otherwise be
// detiled and laid out through addrlib on every draw. The window is below the fixed IB/code buffers.
#define CACHE_VA (P4G_OWN_VA + 0x2200000000ull) // how much of it is used depends on the free memory (CacheRoom)
#define CACHE_END (P4G_OWN_VA + 0x2600000000ull)
#define IMG_CACHE_MAX 8192
#define CACHE_BUCKETS 8192
#define HASH_MEMO_MAX 16384
#define MAP_CACHE_MAX 4096
#define MAP_BLOCK_SIZE (1ull << 20)
// Batched draw submissions: each pending draw owns one slot in the shared slot arena (code/table/spare/
// fence/ringdesc at slot-relative P4G_SLOT_* addresses), while its IB bytes are concatenated into the fixed
// g.ib BO. Wait for all queued draws only when a dependency (CPU target read, compute, frame end) needs it.
#define BATCH_SLOTS_MAX 2048
static uint32_t g_nslots = 512; // draws in flight: BCPS_NATIVE_SLOTS; 2048 with BCPS_NATIVE_SMALL_SLOTS (same memory, no code in the slots)
#define BATCH_SLOTS g_nslots
// The areas of a slot start up to 0x60000 into it whatever the stride is: the last one ends past NSLOTS * stride.
// (Without the second part the last three small slots pointed the GPU outside the buffer and hung the board.)
#define SLOTS_BYTES ((uint64_t)(BATCH_SLOTS - 1) * P4G_SLOT_STRIDE + P4G_SLOT_END)
#define BATCH_TGT_MAX 4096 // The Last of Us writes a thousand small buffers a frame
#define IB_BUF_SIZE (32ull * 1024 * 1024) // 2 KB a draw, more than 5000 draws a frame
#define CODE_HEAP_VA (P4G_SLOT_VA_BASE + 0x100000000ull)
#define CODE_HEAP_SIZE (32ull << 20)
#define CODE_MAX 16384 // entries of the open-addressed table, power of two

static bool     g_lean_draw; // BCPS_NATIVE_LEAN_DRAW=1, see bcps_native_draw
static uint64_t g_acq_seq = ~0ull, g_acq_off;
static int      g_part_last; // why the last dispatch was not queued: reason * 1000 + line
static uint64_t g_tile_in, g_tile_out, g_tile_no; // parts moved from / to the game's memory, not possible
static uint64_t g_sync_out, g_sync_in, g_sync_no, g_yield, g_dma_n, g_dma_b;
static uint64_t g_born_gpu, g_born_wait; // TargetBorn
static uint64_t g_range_out;
static uint64_t g_part_cs, g_part_gds, g_part_draw, g_part_no[16], g_tkill, g_trevive, g_cpdrop, g_cpunder, g_part_gds_seq = ~0ull;

typedef struct {
	uint32_t slot;
	uint64_t op; // the queue operation it belongs to (bcps_native_set_op)
	uint32_t lane; // number on the compute ring (LaneCommit), 0: in the batch's own command buffer
} BatchDraw;

#define BO_HASH_SIZE 16384
#define VIEW_MAX 128
typedef struct {
	BatchDraw draw[BATCH_SLOTS_MAX];
	int       ndraws;
	bool      slot_used[BATCH_SLOTS_MAX];
	uint32_t  bo[BO_LIST_MAX];
	uint32_t  nbo;
	uint32_t  bo_cat[8];
	uint32_t  bo_hash[BO_HASH_SIZE];
	uint64_t  ib_bytes;
	uint64_t  tgt_lo[BATCH_TGT_MAX], tgt_hi[BATCH_TGT_MAX];
	int       ntgt;
	uint64_t  pend_map[MAP_CACHE_MAX];
	int       npend_map;
	uint64_t  view_lo[VIEW_MAX], view_hi[VIEW_MAX]; // game memory its work reads through DmView, without a block in pend_map
	int       nview;
	uint64_t  pend_img[IMG_CACHE_MAX];
	int       npend_img;
	int       dyn_end; // g.ndyn after the last queued draw; dyn[0..dyn_end) belong to this batch
	uint64_t  seq;     // batch identity for map-cache BO lifetime tracking
	uint32_t  conflict_ver_tgt, conflict_ver_map, conflict_ver_img; // separate pending conflict ranges
} BatchState;

typedef struct {
	uint32_t handle;
	uint64_t va, size;
	uint64_t uid; // monotonically increasing identity for the live BO (D2 import cache)
	uint8_t* cpu;
	bool     userptr;
	// BCPS_NATIVE_DMEM_IMPORT: slice of a shared udmabuf chunk BO. userptr is also set so every guest-backed
	// check applies; BoFree only unmaps the VA (the chunk handle lives until bcps_native_close).
	bool     shared_handle;
	bool     writable; // userptr: the GPU may write there
	uint64_t va_off; // offset_in_bo of the VA mapping (shared_handle only)
} NBo;

typedef struct {
	bool     on;
	NBo      bo;
	uint64_t last_use;
	uint64_t size;
	uint64_t content_size; // bytes of the actual surface (excludes allocation padding)
	// Live target identity and layout, for sampling a native target directly as a texture.
	uint64_t guest_va;
	uint64_t content_gen; // bumped whenever a draw or clear changes this target's texels
	uint32_t z_why[5]; // the last draw that changed it
	uint64_t w_sync, r_sync, b_sync, sync_gen, sync_last; // see g_sync
	uint64_t z_gen, z_same; // a depth target: the depth of CONTENT_GEN z_same is that of z_gen, only stencil changed since
	// The game wrote something else over this target's memory: it is no longer what is there, until it is drawn to again.
	bool     dead;
	uint64_t sample_gen;  // target_gen of the last draw that samples it (last_use counts rendering too)
	uint64_t noted_seq, noted_va, noted_size; // batch whose range table has it already
	uint64_t w_epoch, r_epoch; // barrier epoch of the last draw that rendered to / sampled it (see DrawBarrier)
	uint32_t width, height, bpe, sw_mode, kind; // kind 0 colour, 1 depth, 2 linear
	uint32_t samples; // per pixel (1, 2, 4, 8); such a surface has no copy in the game's memory
	bool     depth_stencil; // depth target BO holds a stencil plane
	GcnTiling ps4_tl;       // PS4 guest layout (raw bytes a compute buffer sees at this target's guest VA)
	bool     have_ps4_tl;
	GcnTiling st_tl;         // the same of the stencil plane, which is STENCIL_OFF bytes into the BO
	bool     have_st_tl;
	uint64_t stencil_va, stencil_off;
	uint32_t stencil_sw;
	uint64_t htile_va, htile_gen; // the PS4's HTILE of a depth target (see HtileOut) and the CONTENT_GEN it was made from
	uint32_t htile_flags;
	bool     hz_loose; // parts of it may still say "any depth" though something exact could be said
	uint64_t hz_off, hz_gen; // our own HTILE in the BO, 0: none; the CONTENT_GEN it holds for (see HzFill)
	uint64_t use_frame;  // frame of the last draw or dispatch that has it
	uint64_t mem_gen;     // the game's memory has the pixels of this CONTENT_GEN (TargetSyncOut)
	uint8_t  guest_newer; // planes (NEWER_*) whose newest bytes are in the game's memory; they come into the target when it is used again
	bool     desc_cache_ready;
	uint64_t desc_cache_va;
	uint32_t desc_cache_key[8];
	uint32_t desc_cache[8];
	uint64_t place; // see TargetMoved
} NTarget;

// Guest memory footprint of a target. The native BO is padded to the gfx10 addrlib size (e.g. 1088 rows
// rounded to 1152 for swizzle mode 27), while the PS4 surface occupies only width*height*bpe bytes (plus
// the stencil plane for depth+stencil). Use the guest footprint for all guest-range overlap/accounting.
static uint64_t TargetGuestSize(const NTarget* t) {
	return t->content_size ? t->content_size : (t->size ? t->size : t->bo.size);
}
// The planes of a target, each at its own place in the game's memory. Games write them one by one: a dispatch that clears
// the stencil leaves the depth alone.
enum { NEWER_MAIN = 1, NEWER_STENCIL = 2 };
static bool HasStencilPlane(const NTarget* t) { return t->depth_stencil && t->have_st_tl && t->stencil_va; }
static uint8_t TargetAllPlanes(const NTarget* t) { return HasStencilPlane(t) ? NEWER_MAIN | NEWER_STENCIL : NEWER_MAIN; }
static uint8_t TargetPlanes(const NTarget* t, uint64_t base, uint64_t size, bool inside) { // that the range touches, or covers
	const bool     st = HasStencilPlane(t);
	const uint64_t hi = base + size, px = (uint64_t)t->width * t->height;
	const uint64_t lo[2] = {t->guest_va, t->stencil_va}, n[2] = {st ? px * t->bpe : TargetGuestSize(t), px};
	uint8_t        r = 0;
	for (int i = 0; i < (st ? 2 : 1); i++)
		if (inside ? base <= lo[i] && lo[i] + n[i] <= hi : base < lo[i] + n[i] && lo[i] < hi) r |= (uint8_t)(1u << i);
	return r;
}

typedef struct {
	uint64_t lo, hi;
} NVaRange;

typedef struct {
	uint64_t lo, hi;
	int slab; // >= 0: free bytes inside an image-cache slab BO; -1: unmapped dedicated VA
} NCacheRange;

#define LINC_MAX_LAYERS 16

typedef struct { // what every draw asks comes first, in one line
	_Alignas(64) bool on;
	uint64_t base, src_hash, last_use, batch_seq;
	uint64_t bo_in; // BatchAddOnce
	NBo      bo;
	uint64_t size;
	uint32_t sharp[8];
	GcnTiling tiling;
	uint32_t sw_mode;
	bool     addrlib;
	// Padded live-target view entries: keyed by geometry (constant src_hash) and refreshed in place
	// whenever the target content generation or backing BO changes, instead of dropped and reallocated.
	bool     target_view;
	uint64_t view_gen;
	uint32_t target_handle;
	uint32_t tv_desc[8];
	bool     tv_desc_ready;
	uint32_t desc[8];
	bool     desc_ready;
	uint64_t tex_epoch; // == g_tj.epoch: a worker may still be writing it
	uint64_t gpu_seq;   // the batch in which the GPU fills it (TexGpu)
	uint64_t seen;      // g_sig_frame in which its bytes were last compared with guest memory (CacheSeen)
	int32_t  hnext;
	uint32_t bucket;
	int      slab; // >= 0: suballocation inside g_img_slabs[slab], -1: dedicated BO
	// BCPS_NATIVE_LAYER_INC: a layered image (cube / 2D array) built with live per-slice render targets
	// remembers what every slice was built from, so a later miss caused only by new target content can
	// rewrite just those slices in place. src_hash == linc_guest_hash ^ (mix of the live slices' content_gen).
	bool     linc_on;
	uint8_t  linc_layers;
	uint16_t linc_live;    // bit z: slice z came from a live target (else from guest memory)
	uint64_t linc_guest_hash, linc_stride;
	int32_t  linc_tgt[LINC_MAX_LAYERS];
	uint64_t linc_va[LINC_MAX_LAYERS], linc_gen[LINC_MAX_LAYERS];
} NImgCache;

typedef struct {
	_Alignas(64) bool on;
	bool     dmem;      // backed by a udmabuf chunk slice (memfd offset dmem_off), validated at dmem_gen
	uint64_t lo, size, last_use;
	uint64_t batch_seq; // batch seq that referenced this mapping in a pending batch
	uint64_t bo_in;     // BatchAddOnce
	uint64_t dmem_gen;
	uint64_t fast_frame; // checked in this frame (MapFast)
	NBo      bo;
	uint64_t dmem_off;
} NMapCache;

typedef struct {
	uint32_t gen;
	uint64_t base;
	uint32_t sharp[8];
	GcnTiling tiling;
	uint64_t sig, hash;
	uint64_t stamp; // persistent memo LRU stamp
	uint64_t sig_frame; // frame in which SIG was last compared with memory
} NHMemoEntry;

// Persistent compute-written raw storage buffers and linearized storage images.
typedef struct {
	bool     on;
	uint64_t base, size; // guest range
	uint64_t last_use;
	bool     dirty; // shadow BO has newer bytes than guest memory
	// The shadow holds a packed linear image copied from a native target; guest memory expects the target's
	// PS4 layout, so writeback tiles the shadow with this layout instead of copying it raw.
	bool     lin_img;
	GcnTiling lin_tl;
	uint32_t lin_w, lin_h, lin_bpe;
	bool     direct; // writable userptr BO mapped at CP VA: GPU writes guest memory directly
	uint64_t part_seq; // batch that uses it (PartTry, bcps_native_gds_op)
	uint64_t direct_delta; // buffer base offset inside the page-aligned userptr mapping
	uint64_t clean_sig; // guest content signature recorded when shadow was last synced with guest
	bool     clean_sig_valid;
	NBo      bo;
} CpBuf;

static uint64_t CpBufVa(const CpBuf* e) {
	return e->bo.va + (e->direct ? e->direct_delta : 0);
}

typedef struct {
	bool     on;
	uint64_t base, guest_size;
	uint32_t sharp[8];
	GcnTiling tl;
	uint32_t w, h, dz, pitch, bpe, mip, depth_arg;
	uint32_t sw; // 0: packed linear; CP_SW: tiled, one 2D layer per slice, and only the GPU can read it
	bool     linear, single_mip;
	uint64_t last_use;
	bool     dirty; // shadow BO has newer texels than guest memory
	uint64_t clean_sig; // guest content signature recorded when shadow was last synced with guest
	bool     clean_sig_valid;
	uint32_t read_desc[8]; // linear sampled descriptor over this shadow BO
	bool     read_desc_valid;
	// BCPS_NATIVE_CP_QUEUE (CpqTry): consecutive frames this entry was written in, and the state of a result
	// that was queued in a draw batch and not written back yet.
	uint64_t seen_frame, pend_seq, hold_sig;
	uint32_t recur, burst; // frames in a row; dispatches in the last of them
	bool     held;
	uint64_t wgen; // content_gen of the last dispatch that wrote it
	uint64_t out_gen; // the wgen that queued work has put into the game's memory (CpSyncOut)
	uint64_t out_seq; // the batch that work is in
	bool     sig_void; // hold_sig was taken while such work was still under way: it says nothing
	bool     full_ok; // full_sig: all bytes of the game's memory below, taken once while the result stays with us (CpBaseline)
	uint64_t full_sig, full_from; // not before this frame
	NBo      bo;
} CpImg;
// The bytes of the game's memory a result stands for: one level of a picture, not the levels beside it.
static bool CpOne(const CpImg* e) { return e->tl.levels > 1 && e->mip < 16 && e->tl.mip_size[e->mip]; }
static uint64_t CpLo(const CpImg* e) { return CpOne(e) ? e->base + e->tl.mip_offset[e->mip] : e->base; }
static uint64_t CpLen(const CpImg* e) { return CpOne(e) ? e->tl.mip_size[e->mip] : e->guest_size; }
static uint64_t CpSig(const CpImg* e);

#define DRAW_SLOW_MAX 8
typedef struct {
	uint64_t wait_us;
	uint64_t vs_hash, ps_hash;
	uint32_t nib;
	uint32_t w, h;
	uint32_t idx, nidx, ninst;
	uint16_t nused, ncol, nimages;
	uint8_t tess, geometry, indexed;
} DrawSlow;

typedef struct {
	uint64_t draws, wait_us_sum;
	uint64_t spare_us, code_us, copy_us, list_us, cs_us;
	uint64_t hist[8]; // <20, <50, <100, <200, <500, <1000, <2000, >=2000 us
	DrawSlow slow[DRAW_SLOW_MAX];
} DrawTiming;

#define LIN_MAP_MAX 8
typedef struct {
	bool     valid;
	GcnTiling tl;
	uint32_t w, h, bpe, max_end;
	uint32_t* off;
} NLinMap;

typedef struct {
	bool     open, poisoned;
	int      fd;
	uint32_t ctx;
	NBo      ib, vs, ps, hs, table, ringdesc, tess_ring, gsvs_ring, fence, spare, nullimg, gds;
	NBo      slots; // batch draw slot arena BO at P4G_SLOT_VA_BASE
	NBo      heap;  // compiled shaders, see bcps_native_code_va
	uint64_t heap_used;
	BatchState batch;
	NTarget  targets[TARGET_MAX];
	int      targets_active[TARGET_MAX];
	int      ntargets_active;
	uint64_t target_gen;
	uint64_t content_gen;
	uint64_t bo_seq;
	int32_t  cache_buckets[CACHE_BUCKETS];
	NImgCache img_cache[IMG_CACHE_MAX];
	int      cache_active[IMG_CACHE_MAX];
	int      cache_pos[IMG_CACHE_MAX];
	int      cache_nactive;
	NCacheRange cache_free[IMG_CACHE_MAX];
	int      ncache_free;
	uint64_t cache_bump;
	NMapCache map_cache[MAP_CACHE_MAX];
	NHMemoEntry memo[HASH_MEMO_MAX];
	int      memo_active[HASH_MEMO_MAX];
	int      memo_pos[HASH_MEMO_MAX];
	int      memo_nactive;
	uint32_t memo_gen;
	bool     hash_memo_enabled, hash_persist;
	uint64_t memo_stamp;
	uint64_t dbg_hash_bytes, dbg_hit, dbg_miss, dbg_direct;
	BcpsNativeStats st;
	BcpsNativeTextureFn texture_fn;
	BcpsNativeThreadFn texture_thread_fn;
	BcpsNativeTextureIntoFn texture_into_fn;
	BcpsNativeTextureSliceFn texture_slice_fn; // optional: write one slice of a laid-out array in place
	BcpsNativeSurfaceLinearizeFn surface_linear_fn;
	BcpsNativeTargetViewIntoFn target_view_fn;
	BcpsNativeSurfaceTileFn surface_tile_fn;
	BcpsNativeSurfacePatchFn surface_patch_fn;
	// Persistent compute writes (enabled by default; BCPS_NATIVE_CS_CACHE=0 reverts to per-dispatch shadows).
	CpBuf    cp_buf[CP_MAX];
	CpImg    cp_img[CP_MAX];
	NVaRange cp_free[CP_MAX];
	int      ncp_free;
	uint64_t cp_bump, cp_gen;
	bool     cp_enabled;
	int      cp_flush_mode; // 0: on demand, 1: end of frame, 2: every dispatch (default), 3: buffers+linear images
	uint64_t cp_buf_hits, cp_buf_reloads, cp_img_hits, cp_img_reloads;
	uint64_t cp_buf_flush, cp_img_flush, cp_direct;
	NLinMap  lin_maps[LIN_MAP_MAX];
	int      lin_map_next;
	NBo      dyn[DYN_MAX];
	int      ndyn;
	uint64_t shadow_next;
	uint8_t* tv_lin;
	size_t   tv_lin_cap;
	// Persistent pool of temporary shadow BOs (NewShadow/ClearDyn). Reusing their GEM handles and VAs
	// avoids a GEM_CREATE+MMAP+mmap+VA_MAP+memset cycle per compute target read.
	struct { NBo bo; bool in_use; } shpool[128];
	int      nshpool;
	// Persistent linearized views of native targets read as raw guest buffers by compute dispatches.
	// One BO per target slot/geometry, reused when the target's content_gen changes, and skipped wholesale
	// while several dispatches read the same unchanged target. Allocated top-down in the shadow VA window.
	struct {
		bool on;
		uint32_t slot, w, h, bpe, kind;
		uint64_t guest_va, gen, stamp;
		NBo bo;
	} ro_cache[16];
	uint64_t ro_next, ro_stamp;
	uint64_t ro_hits, ro_reuses, ro_news, ro_fallbacks;
	bool     live_draw; // this draw uses live persistent targets
	// Environment flags cached once in bcps_native_open (env is fixed before launch; getenv in the draw hot
	// path was costing measurable time across thousands of bindings per frame).
	bool     env_trace, env_trace_depth, env_trace_target_sync, env_nodirect, env_direct_debug;
	bool     env_cache_force, env_live_sim, env_radv_aniso, env_diag_lod0, env_trace_miss, env_trace_writes;
	bool     env_cp_shadow_read;
	bool     env_gpu_fill; // BCPS_NATIVE_GPU_FILL=1: uniform compute-written target fill by GPU DMA pseudo-draw
	bool     env_cp_async_flush; // BCPS_NATIVE_CP_ASYNC_FLUSH=1: order a compute after its draw batch on the GPU
	bool     env_cp_async_dyn;   // BCPS_NATIVE_CP_ASYNC_DYN=1: same, but guarded by dynamic waits, not a range pre-check
	bool     env_write_sticky, env_padded_direct;
	bool     env_cp_direct, env_cp_direct_dbg, env_draw_timing, env_cache_uswc, env_cpcopy_skip_map;
	bool     env_maps_persist;
	bool     env_layer_inc, env_layer_inc_verify; // BCPS_NATIVE_LAYER_INC / _VERIFY
	bool     env_layer_direct;                    // BCPS_NATIVE_LAYER_DIRECT
	bool     env_target_uswc, env_target_noflush, env_cmd_uswc, env_shadow_uswc, env_nt_guest_copy;
	char     env_trace_image[64], env_trace_target[64], env_trace_after[64];
	DrawTiming dt;
	uint64_t diag_frame;
	uint64_t wait_timeout_ms;
	// Parsed /proc/self/maps cache for GuestWriteBegin: the maps only change at mmap/mprotect/unmap, so
	// parsing them for every compute writeback was tens of milliseconds per dispatch. Refreshed at frame end
	// and whenever a requested range is not fully covered by the cache.
	struct {
		bool valid;
		bool overflow;
		int n;
		struct {
			uint64_t start, end;
			int prot;
		} seg[65536];
	} maps;
	// Per-image profiling counters (diagnostics only; reset with take_stats).
	uint64_t img_target_view_hits, img_target_view_misses, img_target_view_us;
	uint64_t img_direct_us, img_other_us;
	bool     have_last;
	int      last_ncol;
	struct {
		int      mrt;
		uint64_t va, size;
	} last_col[8];
	bool     last_depth;
	uint64_t last_depth_va, last_depth_size;
	bool     last_linear;
	uint64_t last_linear_va, last_linear_size;
	uint32_t last_linear_w, last_linear_h;
} NState;

static NState g;
static uint64_t g_tgt_gen; // bumped when a target appears or goes (two-thread mode)
static uint64_t g_sig_frame = 1; // see MemoLookupFrame
static uint64_t g_lin_gen;       // counts colour targets that become ones without tiling, or stop being that
static uint64_t g_img_gen;       // counts whatever changes an entry of the picture cache: what it holds or where (MemoOk)
static void     MemoCompact(void);
static uint64_t g_epoch = 1, g_nsyncskip, g_nbarrier, g_npart, g_nside, g_side_no[6]; // see DrawNeedsBarrier; targets start with epoch 0: nothing in flight
static uint64_t g_tgt_va_gen; // bumped when a target's guest address changes

// What the current draw or dispatch uses, as lists: BatchNoteUsed looked through every target and compute slot before.
static int  g_draw_tgts[TARGET_MAX], g_ndraw_tgts;
static int  g_draw_cpb[CP_MAX * 2], g_ndraw_cpb, g_draw_cpi[CP_MAX * 2], g_ndraw_cpi;
static bool g_draw_cp_all; // a list was full: look at every slot
static uint64_t g_frame_no = 1;
// What this frame and the last one drew with has to be in memory whatever is short: thrown away it is made again at once. That was done
// with memory short: of Horizon's textures 23 MB were left, a frame took 1.6 s, and the draws that got no place, the ground among them, were
// lost ("shadow BO pool exhausted").
static uint64_t g_gen_frame[2]; // g.target_gen when this frame and the last one began
static uint64_t g_cache_hold;   // until this frame the last one's stay too
static struct { uint64_t key, frame; } g_cache_gone[4096]; // thrown out for lack of room, and when
static void CacheGone(uint64_t base, uint64_t hash, bool goes) { // GOES: thrown out now; else it is made
	const uint64_t key = (base ^ hash) * 0x9e3779b185ebca87ull | 1;
	const uint32_t at = (uint32_t)(key >> 52);
	if (goes) g_cache_gone[at].key = key, g_cache_gone[at].frame = g_frame_no;
	else if (g_cache_gone[at].key == key && g_frame_no - g_cache_gone[at].frame <= 2) {
		static int told;
		if (g_frame_no >= g_cache_hold && told++ < 20) fprintf(stderr, "NATIVE-CACHE-HOLD frame %llu: %#llx was thrown out a moment ago\n", (unsigned long long)g_frame_no, (unsigned long long)base);
		g_cache_hold = g_frame_no + 600;
	}
}
static uint64_t g_frame_gen; // g.content_gen when this frame began
// Long ranges of guest memory (over 2 MB) whose blocks all belong to the open batch already: there is nothing to do for the next draw
// that declares the same. Horizon's draws name buffers of up to hundreds of MB, and going through them by the megabyte, twice for
// each, was a third of the native thread's work. BCPS_NATIVE_RANGE_MEMO=0: off.
typedef struct { uint64_t lo, hi, seq, frame; uint32_t dm, broken, maps; } RangeMemo;
static RangeMemo g_rmemo[512], g_rmemo_new[32]; // new: of the present draw, true once its buffers are in the batch
static int       g_nrmemo_new;
static uint32_t  g_map_gen; // blocks given up
static uint64_t  g_rmemo_hit;
static void TexRefCompare(void);
static void NextTargetGen(void) { g.target_gen++, g_ndraw_tgts = 0, g_nrmemo_new = 0; }
static void NextCpGen(void) { g.cp_gen++, g_ndraw_cpb = g_ndraw_cpi = 0, g_draw_cp_all = false; }
static void TargetRevive(NTarget* t);
static void TargetUse(NTarget* t) {
	if (t->dead) TargetRevive(t);
	if (t->last_use == g.target_gen) return;
	t->last_use = g.target_gen;
	t->use_frame = g_frame_no;
	g_draw_tgts[g_ndraw_tgts < TARGET_MAX ? g_ndraw_tgts++ : 0] = (int)(t - g.targets);
}
static void TargetSample(NTarget* t) {
	t->sample_gen = g.target_gen;
	TargetUse(t);
}
static void CpUseBuf(CpBuf* e) {
	if (e->last_use == g.cp_gen) return;
	e->last_use = g.cp_gen;
	if (g_ndraw_cpb < CP_MAX * 2) g_draw_cpb[g_ndraw_cpb++] = (int)(e - g.cp_buf);
	else g_draw_cp_all = true;
}
static void CpUseImg(CpImg* e) {
	if (e->last_use == g.cp_gen) return;
	e->last_use = g.cp_gen;
	if (g_ndraw_cpi < CP_MAX * 2) g_draw_cpi[g_ndraw_cpi++] = (int)(e - g.cp_img);
	else g_draw_cp_all = true;
}
#define CpUse(e) _Generic((e), CpBuf*: CpUseBuf, CpImg*: CpUseImg)(e)
static double g_frame_last_end_us;
static bool   g_gap_diag;
static double g_gap_first_hook_us, g_gap_last_hook_us, g_gap_prev_hook_end_us;
static double g_gap_active_us, g_gap_gap_us, g_gap_max_gap_us, g_gap_cur_start_us;
static double g_gap_by_draw_us, g_gap_by_comp_us;
static unsigned long long g_gap_hooks, g_gap_gaps, g_gap_hist[4], g_gap_draw_idx, g_gap_comp_idx, g_gap_frame_seq;
static int g_gap_last_kind;
static double NowUs(void);
static void NpFrame(void);
int      g_np;
uint64_t g_npt, g_npv[32], g_npn[32];
static uint64_t NpClock(void) {
#if defined(__x86_64__)
	return __rdtsc();
#else
	return 0;
#endif
}
// Which way it went: 1 samples, 2 one value all over, 3 put together before, 4 layers in place, 5 6 put together, 7 8 a dispatch's result of this batch, 9 another view of a
// target, 10 11 12 a dispatch's result (another format, the newer one, the same as the game's), 13 a target, 14 a target with room around it, 15 16 the cache, 0 the rest
static int g_pi_by;
static int g_np_why; // why the memo of the image at hand had no answer
// The images that went the long way.
static struct { uint64_t base, t, n, ps; uint32_t t2, t3, why, by; } g_npi[256];
static uint64_t g_sigwhy[8]; // what the builders got for an answer
static uint64_t g_tab_n, g_tab_made, g_tab_put, g_tab_pics, g_tab_long; // lists of pictures (PrepareTable)
static uint64_t g_npw[8][2]; // by reason: how many, how long
static void NpImage(const BcpsNativeImage* im, uint64_t t, uint64_t ps) {
	g_npw[g_np_why & 7][0]++, g_npw[g_np_why & 7][1] += t;
	uint32_t i = (uint32_t)((im->base >> 8) * 0x9e3779b1u) >> 24;
	for (int k = 0; k < 256; k++, i = (i + 1) & 255)
		if (!g_npi[i].n || g_npi[i].base == im->base) {
			g_npi[i].base = im->base, g_npi[i].t += t, g_npi[i].n++, g_npi[i].t2 = im->sharp[2], g_npi[i].t3 = im->sharp[3], g_npi[i].by |= 1u << g_pi_by, g_npi[i].why |= 1u << g_np_why, g_npi[i].ps = ps;
			return;
		}
}
static void NpImages(int on, int frames) {
	(void)on;
	if (frames)
		fprintf(stderr, "NATIVE-NPROF-WHY pictures a frame / thousand cycles: not asked %.0f/%.0f, not known %.0f/%.0f, targets %.0f/%.0f, a dispatch's result %.0f/%.0f, bytes not looked at %.0f/%.0f, bytes changed %.0f/%.0f, cannot be looked at %.0f/%.0f, being written %.0f/%.0f\n",
		        (double)g_npw[0][0] / frames, (double)g_npw[0][1] / frames / 1e3, (double)g_npw[1][0] / frames, (double)g_npw[1][1] / frames / 1e3, (double)g_npw[2][0] / frames, (double)g_npw[2][1] / frames / 1e3,
		        (double)g_npw[3][0] / frames, (double)g_npw[3][1] / frames / 1e3, (double)g_npw[4][0] / frames, (double)g_npw[4][1] / frames / 1e3, (double)g_npw[6][0] / frames, (double)g_npw[6][1] / frames / 1e3, (double)g_npw[7][0] / frames, (double)g_npw[7][1] / frames / 1e3, (double)g_npw[5][0] / frames, (double)g_npw[5][1] / frames / 1e3);
	memset(g_npw, 0, sizeof(g_npw));
	if (frames)
		fprintf(stderr, "NATIVE-NPROF-SIG a frame: off %.0f, not known %.0f, no size %.0f, another %.0f, not from the cache %.0f, not plain %.0f, looked at %.0f\n", (double)g_sigwhy[0] / frames, (double)g_sigwhy[1] / frames, (double)g_sigwhy[2] / frames, (double)g_sigwhy[3] / frames,
		        (double)g_sigwhy[4] / frames, (double)g_sigwhy[5] / frames, (double)g_sigwhy[6] / frames);
	memset(g_sigwhy, 0, sizeof(g_sigwhy));
	for (int r = 0; frames && r < 24; r++) {
		int b = 0;
		for (int i = 1; i < 256; i++)
			if (g_npi[i].t > g_npi[b].t) b = i;
		if (!g_npi[b].t) break;
		fprintf(stderr, "NATIVE-NPROF-IMG %#llx type %u %ux%u tile %u: %.1f a frame, %llu cycles each, why %#x, ways %#x\n", (unsigned long long)g_npi[b].base, g_npi[b].t3 >> 28, (g_npi[b].t2 & 0x3fff) + 1,
		        (g_npi[b].t2 >> 14 & 0x3fff) + 1, g_npi[b].t3 >> 20 & 31, (double)g_npi[b].n / frames, (unsigned long long)(g_npi[b].t / g_npi[b].n), g_npi[b].why, g_npi[b].by);
		g_npi[b].t = 0;
	}
	memset(g_npi, 0, sizeof(g_npi));
}
extern __attribute__((weak)) bool g_tl_on; // timeline, bcps_mt.c (absent from the offline tools)
extern __attribute__((weak)) void bcps_tl_add(const char* name, uint64_t a, double t0_us);
static inline void GapHookStart(void) {
	if (!g_gap_diag) return;
	const double t = NowUs();
	if (!g_gap_first_hook_us) g_gap_first_hook_us = t;
	if (g_gap_prev_hook_end_us) {
		const double g = t - g_gap_prev_hook_end_us;
		g_gap_gap_us += g;
		if (g_gap_last_kind == 1) g_gap_by_draw_us += g;
		else if (g_gap_last_kind == 2) g_gap_by_comp_us += g;
		if (g > g_gap_max_gap_us) g_gap_max_gap_us = g;
		if (g >= 300.0)
			fprintf(stderr, "NATIVE-GAP frame=%llu gap_us=%.0f after=%s draw=%llu comp=%llu\n",
			        (unsigned long long)g_gap_frame_seq, g, g_gap_last_kind == 1 ? "draw" : g_gap_last_kind == 2 ? "compute" : "none",
			        g_gap_draw_idx, g_gap_comp_idx);
		g_gap_gaps++;
		if (g < 50.0) g_gap_hist[0]++;
		else if (g < 250.0) g_gap_hist[1]++;
		else if (g < 1000.0) g_gap_hist[2]++;
		else g_gap_hist[3]++;
	}
	g_gap_cur_start_us = t;
	g_gap_hooks++;
}
static inline void GapHookEnd(int kind, unsigned long long idx) {
	if (!g_gap_diag) return;
	const double t = NowUs();
	g_gap_active_us += t - g_gap_cur_start_us;
	g_gap_prev_hook_end_us = t;
	g_gap_last_hook_us = t;
	g_gap_last_kind = kind;
	if (kind == 1) g_gap_draw_idx = idx;
	else if (kind == 2) g_gap_comp_idx = idx;
}
typedef struct { uint32_t tgw, tgh, w, h, bpe, kind, sw, extra; uint32_t n; } TgDiagEntry;
static TgDiagEntry g_tvdiag[64], g_rodiag[64];
static int g_tvdiag_n, g_rodiag_n;
static void TgDiagAdd(TgDiagEntry* arr, int* n, uint32_t tgw, uint32_t tgh, uint32_t w, uint32_t h, uint32_t bpe,
                      uint32_t kind, uint32_t sw, uint32_t extra) {
	if (!g.env_draw_timing && !getenv("BCPS_NATIVE_TGDIAG")) return;
	for (int i = 0; i < *n; i++) {
		TgDiagEntry* e = &arr[i];
		if (e->tgw == tgw && e->tgh == tgh && e->w == w && e->h == h && e->bpe == bpe && e->kind == kind &&
		    e->sw == sw && e->extra == extra) { e->n++; return; }
	}
	if (*n < 64) arr[(*n)++] = (TgDiagEntry){tgw, tgh, w, h, bpe, kind, sw, extra, 1};
}

// Persistent worker pool for large GCN detile gathers (PrepareImage's tiled/pitch/mip paths and tiled
// image cache reloads). Gather rows/microtile rows are independent, so large surfaces are split into
// 8-row-aligned horizontal bands. Small surfaces stay on the calling thread.
#define GP_MAX 16
#define GP_MIN_BYTES (256u * 1024u)
static pthread_mutex_t g_gp_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_gp_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_gp_done = PTHREAD_COND_INITIALIZER;
static int g_gp_init;
static int g_gp_stop;
static int g_gp_total = 1;
static pthread_t g_gp_th[GP_MAX];
static uint64_t g_gp_gen;
static const GcnTiling* g_gp_tl;
static int g_gp_linear;
static int g_gp_scatter;
static uint32_t g_gp_mip, g_gp_depth, g_gp_pitch;
static const uint8_t* g_gp_src;
static uint8_t* g_gp_dst;
static size_t g_gp_slice;
static int g_gp_nbands, g_gp_next, g_gp_remaining;
static uint32_t g_gp_y0[GP_MAX], g_gp_y1[GP_MAX];
static const char* g_gp_err[GP_MAX];
static const uint8_t* g_gp_pat;
static uint32_t g_gp_pat_bpe;
static uint64_t g_gp_scan_bytes;
static void FlushCpuLocal(const void* p, size_t size);
static void RepeatPatternLocal(uint8_t* dst, uint64_t bytes, const uint8_t* pat, uint32_t bpe);
static void RepeatPatternNTLocal(uint8_t* dst, uint64_t bytes, const uint8_t* pat, uint32_t bpe);
static bool GpRunBytes(int mode, uint8_t* dst, const uint8_t* src, size_t n, const uint8_t* pat, uint32_t bpe);
static bool CopyBackCheckLocal(uint8_t* dst, const uint8_t* src, size_t n, const uint8_t* pat, uint32_t bpe,
                               size_t scan);
static bool UniformPattern(const uint8_t* p, uint64_t bytes, uint32_t bpe);

static void CopyNTLocal(uint8_t* d, const uint8_t* s, size_t n) {
#if defined(__SSE2__)
	while (n && ((uintptr_t)d & 15u)) {
		*d++ = *s++;
		n--;
	}
	while (n >= 64) {
		const __m128i v0 = _mm_loadu_si128((const __m128i*)s);
		const __m128i v1 = _mm_loadu_si128((const __m128i*)(s + 16));
		const __m128i v2 = _mm_loadu_si128((const __m128i*)(s + 32));
		const __m128i v3 = _mm_loadu_si128((const __m128i*)(s + 48));
		_mm_stream_si128((__m128i*)d, v0);
		_mm_stream_si128((__m128i*)(d + 16), v1);
		_mm_stream_si128((__m128i*)(d + 32), v2);
		_mm_stream_si128((__m128i*)(d + 48), v3);
		s += 64; d += 64; n -= 64;
	}
	while (n >= 16) {
		_mm_stream_si128((__m128i*)d, _mm_loadu_si128((const __m128i*)s));
		s += 16; d += 16; n -= 16;
	}
#endif
	if (n) memcpy(d, s, n);
}

// Copy src to dst (non-temporal when aligned) while checking that the first scan bytes equal the
// repeated bpe-byte pattern at pat[0..bpe). Used to merge compute guest flush and uniform target sync.
static bool CopyBackCheckLocal(uint8_t* dst, const uint8_t* src, size_t n, const uint8_t* pat, uint32_t bpe,
                               size_t scan) {
	if (!n) return true;
	if (scan > n) scan = n;
	if (!scan || !pat || !bpe) {
		CopyNTLocal(dst, src, n);
		return true;
	}
	if (bpe > 16 || (bpe & (bpe - 1))) {
		bool ok_np = true;
		for (size_t i = 0; i < n; i++) {
			const uint8_t v = src[i];
			dst[i] = v;
			if (i < scan && v != pat[i % bpe]) ok_np = false;
		}
		return ok_np;
	}
	bool ok = true;
	size_t i = 0;
#if defined(__SSE2__)
	while (i < n && ((uintptr_t)(dst + i) & 15u)) {
		const uint8_t v = src[i];
		dst[i] = v;
		if (i < scan && v != pat[i % bpe]) ok = false;
		i++;
	}
	if (i < n) {
		__attribute__((aligned(16))) uint8_t exp[16];
		for (uint32_t k = 0; k < 16; k++) exp[k] = pat[(i + k) % bpe];
		const __m128i ev = _mm_load_si128((const __m128i*)exp);
		while (i + 64 <= n) {
			const __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
			const __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16));
			const __m128i v2 = _mm_loadu_si128((const __m128i*)(src + i + 32));
			const __m128i v3 = _mm_loadu_si128((const __m128i*)(src + i + 48));
			if (i < scan) {
				if (i + 64 <= scan) {
					if (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, ev)) != 0xffff ||
					    _mm_movemask_epi8(_mm_cmpeq_epi8(v1, ev)) != 0xffff ||
					    _mm_movemask_epi8(_mm_cmpeq_epi8(v2, ev)) != 0xffff ||
					    _mm_movemask_epi8(_mm_cmpeq_epi8(v3, ev)) != 0xffff)
						ok = false;
				} else {
					for (size_t j = 0; j < 64 && i + j < scan; j++)
						if (src[i + j] != pat[(i + j) % bpe]) ok = false;
				}
			}
			_mm_stream_si128((__m128i*)(dst + i), v0);
			_mm_stream_si128((__m128i*)(dst + i + 16), v1);
			_mm_stream_si128((__m128i*)(dst + i + 32), v2);
			_mm_stream_si128((__m128i*)(dst + i + 48), v3);
			i += 64;
		}
	}
#endif
	for (; i < n; i++) {
		const uint8_t v = src[i];
		dst[i] = v;
		if (i < scan && v != pat[i % bpe]) ok = false;
	}
	return ok;
}

static void* GatherWorker(void* arg) {
	(void)arg;
	pthread_mutex_lock(&g_gp_mu);
	uint64_t seen = 0;
	for (;;) {
		while (!g_gp_stop && g_gp_gen == seen) pthread_cond_wait(&g_gp_start, &g_gp_mu);
		if (g_gp_stop) break;
		seen = g_gp_gen;
		for (;;) {
			if (g_gp_next >= g_gp_nbands) break;
			const int idx = g_gp_next++;
			pthread_mutex_unlock(&g_gp_mu);
			const char* err = NULL;
			if (g_gp_scatter == 0)
				err = GcnGatherMipStridedRows(g_gp_tl, g_gp_linear, g_gp_mip, g_gp_depth, g_gp_src, g_gp_dst,
				                              g_gp_pitch, g_gp_slice, g_gp_y0[idx], g_gp_y1[idx]);
			else if (g_gp_scatter == 1)
				err = GcnScatterMipStridedRange(g_gp_tl, g_gp_mip, g_gp_depth, g_gp_src, g_gp_pitch, g_gp_slice,
				                                g_gp_dst, g_gp_y0[idx], g_gp_y1[idx]);
			else if (g_gp_scatter == 2)
				FlushCpuLocal((const uint8_t*)g_gp_src + g_gp_y0[idx], (size_t)(g_gp_y1[idx] - g_gp_y0[idx]));
			else if (g_gp_scatter == 3)
				RepeatPatternLocal(g_gp_dst + g_gp_y0[idx], (uint64_t)(g_gp_y1[idx] - g_gp_y0[idx]), g_gp_pat,
				                   g_gp_pat_bpe);
			else if (g_gp_scatter == 5)
				err = UniformPattern(g_gp_src + g_gp_y0[idx], (uint64_t)(g_gp_y1[idx] - g_gp_y0[idx]), g_gp_pat_bpe)
				          ? NULL
				          : "nonuniform";
			else if (g_gp_scatter == 6) {
				RepeatPatternNTLocal(g_gp_dst + g_gp_y0[idx], (uint64_t)(g_gp_y1[idx] - g_gp_y0[idx]), g_gp_pat,
				                    g_gp_pat_bpe);
				_mm_sfence();
			} else if (g_gp_scatter == 7) {
				CopyNTLocal(g_gp_dst + g_gp_y0[idx], g_gp_src + g_gp_y0[idx], (size_t)(g_gp_y1[idx] - g_gp_y0[idx]));
				_mm_sfence();
			} else if (g_gp_scatter == 8) {
				const uint64_t y0 = g_gp_y0[idx], y1 = g_gp_y1[idx];
				const size_t scan_here = y0 < g_gp_scan_bytes ? (size_t)((y1 < g_gp_scan_bytes ? y1 : g_gp_scan_bytes) - y0) : 0;
				const bool unif = CopyBackCheckLocal(g_gp_dst + y0, g_gp_src + y0, (size_t)(y1 - y0), g_gp_pat,
				                                     g_gp_pat_bpe, scan_here);
				_mm_sfence();
				err = unif ? NULL : "nonuniform";
			} else
				memcpy(g_gp_dst + g_gp_y0[idx], g_gp_src + g_gp_y0[idx], (size_t)(g_gp_y1[idx] - g_gp_y0[idx]));
			pthread_mutex_lock(&g_gp_mu);
			g_gp_err[idx] = err;
			if (--g_gp_remaining == 0) pthread_cond_signal(&g_gp_done);
		}
	}
	pthread_mutex_unlock(&g_gp_mu);
	return NULL;
}

static void GatherPoolStop(void) {
	pthread_mutex_lock(&g_gp_mu);
	if (!g_gp_init) {
		pthread_mutex_unlock(&g_gp_mu);
		return;
	}
	g_gp_stop = 1;
	g_gp_gen++;
	pthread_cond_broadcast(&g_gp_start);
	pthread_mutex_unlock(&g_gp_mu);
	for (int i = 1; i < g_gp_total; i++) pthread_join(g_gp_th[i], NULL);
	pthread_mutex_lock(&g_gp_mu);
	g_gp_init = 0;
	g_gp_stop = 0;
	g_gp_total = 1;
	g_gp_gen = 0;
	pthread_mutex_unlock(&g_gp_mu);
}


// Snapshot of live target slots for per-binding lookups. Rebuilt at the start of each draw/compute after
// target creation, so image preparation scans only resident targets instead of all 256 slots per binding.
#define TARGET_VA_BUCKETS 256
static int g_target_va_head[TARGET_VA_BUCKETS];
static int g_target_va_next[TARGET_MAX];
static inline unsigned TargetVaBucket(uint64_t va) {
	va ^= va >> 33;
	va *= 0xff51afd7ed558ccdull;
	return (unsigned)((va >> 32) & (TARGET_VA_BUCKETS - 1));
}
static int g_tdead[TARGET_MAX], g_ntdead; // targets whose memory holds something else for now
static void TargetsRefreshActive(void) {
	static uint64_t seen = ~0ull;
	const uint64_t now = g_tgt_gen + g_tgt_va_gen;
	if (seen == now) return; // no target came, went or moved
	seen = now;
	g.ntargets_active = g_ntdead = 0;
	memset(g_target_va_head, 0xff, sizeof(g_target_va_head));
	int tail[TARGET_VA_BUCKETS];
	memset(tail, 0xff, sizeof(tail));
	for (int i = 0; i < TARGET_MAX; i++) {
		if (g.targets[i].on && g.targets[i].dead) g_tdead[g_ntdead++] = i;
		if (!g.targets[i].on || g.targets[i].dead) continue;
		g.targets_active[g.ntargets_active++] = i;
		const int b = (int)TargetVaBucket(g.targets[i].guest_va);
		g_target_va_next[i] = -1;
		if (g_target_va_head[b] < 0) g_target_va_head[b] = i;
		else g_target_va_next[tail[b]] = i;
		tail[b] = i;
	}
}

static void CacheDropRange(uint64_t base, uint64_t size);
static bool TargetTileable(const NTarget* t);
static uint32_t g_miss_n[4], g_miss_lod[8];
static uint64_t g_miss_cut;
static uint64_t g_miss_b[4];
static char     g_miss_say[400]; // the pictures of this frame that were read by the CPU or waited for
static void     MissSay(const char* w, const BcpsNativeImage* img) {
	const size_t n = strlen(g_miss_say);
	snprintf(g_miss_say + n, sizeof(g_miss_say) - n, " %s:%llx/%ux%ux%u/%u", w, (unsigned long long)img->base, img->tiling.width, img->tiling.height, img->tiling.depth > img->tiling.layers ? img->tiling.depth : img->tiling.layers, img->tiling.bits);
}
static void CpFlushAll(void);
static int FlushBatchImpl(int line, char* err, size_t errlen);
static uint32_t g_fi_line[64][2]; // image write-backs by calling line
#define CpFlushImgEntry(e) CpFlushImgEntryAt((e), __LINE__)
static int g_cpf_line; // who asked for the write back to guest memory
static struct { int line; uint32_t n; uint64_t base; } g_cpf[16]; // printed with NATIVE-BATCH-DIAG
static void CpFlushNote(int line, uint64_t base) {
	if (g_cpf_line) line = g_cpf_line;
	for (int i = 0; i < 16; i++)
		if (g_cpf[i].line == line || !g_cpf[i].line) {
			g_cpf[i].line = line, g_cpf[i].n++, g_cpf[i].base = base;
			return;
		}
}
// A free slot other than EXCEPT, BATCH_SLOTS if there is none. Goes round, so freed slots rest longest.
static uint32_t g_slot_next;
static uint32_t SlotFind(int except) {
	for (uint32_t k = 0; k < BATCH_SLOTS; k++) {
		const uint32_t i = (g_slot_next + k) % BATCH_SLOTS;
		if ((uint64_t)i * P4G_SLOT_STRIDE + P4G_SLOT_END > g.slots.size) continue;
		if (g.batch.slot_used[i] || (int)i == except) continue;
		g_slot_next = i + 1;
		return i;
	}
	return BATCH_SLOTS;
}
static void BatchReclaim(void);
#define FlushBatch(err, errlen) FlushBatchImpl(__LINE__, (err), (errlen))
typedef struct {
	int      line;
	uint64_t calls, draws, wait_us, cs_us;
	uint64_t nbo_sum, ib_sum;
	uint64_t cat_sum[8];
} BatchDbg;
static BatchDbg g_bdbg[64];
static int       g_nbdbg;
// A draw batch submitted without a CPU wait (FlushBatchCore async=true) so the following compute dispatch can
// be ordered after it by the kernel (AMDGPU_CHUNK_ID_DEPENDENCIES). The batch stays in g.batch (ndraws > 0, BO
// hash, target/map/image ranges) and looks "in flight" to every FlushBatch caller until PendingBatchWait()
// has seen its fence. Only the dynamic shadow BOs of the batch move out of g.dyn: the compute starts with
// ClearDyn() and must not release (and so recycle through the shadow pool) what the GPU may still read.
typedef struct {
	bool     pending;
	uint64_t handle; // GFX CS sequence number, also the dependency handle of the compute CS
	int      dbg_i;  // g_bdbg line entry the submit was counted under
	uint32_t tail_seq; // batch-end fence sequence (BCPS_NATIVE_SPIN_WAIT_US), 0 = none
	NBo      dyn[DYN_MAX];
	int      ndyn;
} PendingBatch;
static PendingBatch g_pb;
// BCPS_NATIVE_ROLL=1: the frame end submits what is left and waits for the frame before it only. The open batch then
// spans two frames: g_prev holds what the older one uses, g.batch lists what the newer one adds. To every caller both
// are pending work; a full flush finishes both.
typedef struct {
	bool     on;
	int      ndraws; // its draws, the first ones of g.batch.draw
	uint64_t seq;
	uint64_t tgt_lo[BATCH_TGT_MAX], tgt_hi[BATCH_TGT_MAX];
	int      ntgt;
	uint64_t pend_map[MAP_CACHE_MAX], pend_img[IMG_CACHE_MAX];
	int      npend_map, npend_img;
	uint64_t view_lo[VIEW_MAX], view_hi[VIEW_MAX];
	int      nview;
	uint32_t bo_hash[BO_HASH_SIZE];
	NBo      dyn[DYN_MAX];
	int      ndyn, nretired;
	NBo      ib; // its command buffer, the next one to use
} PrevBatch;
static PrevBatch g_prev;
static uint64_t  g_roll_n, g_roll_no, g_roll_wait_us;
#define IN_BATCH(s) ((s) == g.batch.seq || (g_prev.on && (s) == g_prev.seq))
static uint64_t     g_nasync_flush;
// BCPS_NATIVE_SPIN_WAIT_US=N (default 0 = off): every draw batch IB ends with one extra RELEASE_MEM that does what
// the kernel's own ring fence does (CACHE_FLUSH_AND_INV_TS + GL2/GLM write-back, write-confirmed) and writes a
// batch sequence number to a fixed dword of the slot arena. The CPU then spins on that dword for up to N us
// before falling back to WAIT_CS, which skips the kernel's sleep + fence IRQ wake-up (~0.1 ms per batch). The
// per-draw slot fences alone are not enough: their RELEASE_MEM does not write GL2 back.
static int64_t  g_spin_wait_us = -1;
static uint64_t g_spin_hits, g_spin_miss;
static uint32_t g_spin_seq;
#define SPIN_FENCE_OFF (P4G_SLOT_FENCE + 0x40) // slot 0's fence page, past the draw fence dword
// BCPS_NATIVE_CP_ASYNC_DYN counters (per frame, printed with NATIVE-BATCH-DIAG): async submits taken in the
// dynamic mode, waits forced by a guard while the compute was being prepared, and those waits per call site.
#define AW_SITES 10
static uint64_t     g_nasync_dyn, g_naw;
static struct {
	int      line;
	uint64_t n;
} g_awsite[AW_SITES];
static int  g_nawsite;
// line > 0: a guard wait (counted, attributed to that source line); line 0: the compute's own final wait.
static int  PendingBatchWaitAt(int line, char* err, size_t errlen);
static bool BatchHasBo(uint32_t h);
static bool BatchConflictsGuestWrite(uint64_t lo, uint64_t size);
static int  BatchConflictMask(uint64_t lo, uint64_t size);
static bool BatchOverlapsPending(uint64_t lo, uint64_t size);
// A compute prepared while an async draw batch runs must not touch what that batch still uses. Waiting for
// the batch is always correct (it only costs the overlap), so the cp-cache mutators below call this before
// they free, recycle or overwrite a BO the batch lists, or write guest memory the batch maps/targets.
static void CpPendingSyncAt(int line) {
	char e[256] = "";
	if (g_pb.pending && PendingBatchWaitAt(line, e, sizeof(e))) fprintf(stderr, "NATIVE-ASYNC-FLUSH-FAIL %s\n", e);
}
#define CpPendingSync() CpPendingSyncAt(__LINE__)
#define CpPendingBo(bo)                                                                                              \
	do {                                                                                                             \
		if (g_pb.pending && BatchHasBo((bo)->handle)) CpPendingSyncAt(__LINE__);                                     \
	} while (0)
// Dynamic async guards (BCPS_NATIVE_CP_ASYNC_DYN). With the batch in flight, anything the compute preparation
// does on the CPU that could see or disturb what the draws read or write must wait for the batch first. Both
// return true when they waited (finalizing the batch drops cached views over its targets, so a caller that
// holds a cache-entry pointer must look it up again). A failed wait poisons the context; the compute then
// refuses to submit (see the g.poisoned check before the CS).
// - AsyncDynTargetRead: CPU read (linearize/retile/memcpy) of a target BO. Only a target the pending batch
//   renders to matters (its guest range is in the batch target table); targets the batch merely samples are
//   read-only for both sides. A target without a guest VA is not in that table, so fall back to the BO list.
// - AsyncDynRangeRead: the same for every target inside a guest range.
static bool AsyncDynRangeReadAt(int line, uint64_t lo, uint64_t size) {
	if (!g_pb.pending || !BatchOverlapsPending(lo, size)) return false;
	CpPendingSyncAt(line);
	return true;
}
static bool AsyncDynTargetReadAt(int line, const NTarget* t) {
	if (!g_pb.pending || !t) return false;
	if (t->guest_va ? !BatchOverlapsPending(t->guest_va, TargetGuestSize(t)) : !BatchHasBo(t->bo.handle)) return false;
	CpPendingSyncAt(line);
	return true;
}
#define AsyncDynTargetRead(t) AsyncDynTargetReadAt(__LINE__, (t))
#define AsyncDynRangeRead(lo, size) AsyncDynRangeReadAt(__LINE__, (lo), (size))
static uint64_t  g_p_cpcopy_calls, g_p_cpcopy_mask[8], g_p_cpfill_calls, g_p_cpfill_mask[8];
static uint64_t  g_p_ro_us, g_p_lin_us, g_p_lin_n, g_p_buf_us, g_p_wi_us;
static uint64_t  g_p_tv_hit_us, g_p_tv_miss_us;
static uint64_t  g_p_img_direct_us, g_p_img_cpdirect_us, g_p_img_cpbind_us, g_p_img_loop_us;
static uint64_t  g_p_img_direct_n, g_p_img_cpdirect_n;
static uint64_t  g_p_ch_code_us, g_p_ch_ib_us, g_p_ch_bo_us, g_p_ch_n, g_p_ch_ne;
static uint64_t  g_p_tv_lin_us, g_p_tv_tex_us, g_p_tv_copy_us;
static uint64_t  g_p_ro_lin_us, g_p_ro_part_us, g_p_ro_part_n;
static uint64_t  g_p_ro_new_us, g_p_ro_flush_us;
static uint64_t  g_p_sync_u_us, g_p_sync_u_n, g_p_sync_tile_us, g_p_sync_tile_n;
static uint64_t  g_p_sync_copy_us, g_p_sync_copy_n, g_p_sync_drop_us, g_p_sync_drop_n, g_p_sync_bytes;
static uint64_t  g_p_fb_lin_us, g_p_fb_lin_n, g_p_fb_raw_us, g_p_fb_raw_n, g_p_fb_gw_us, g_p_fb_gw_n;
static uint64_t  g_p_fi_lin_us, g_p_fi_lin_n, g_p_fi_tile_us, g_p_fi_tile_n, g_p_fi_gw_us, g_p_fi_gw_n;
static uint64_t  g_p_cpbuf_get_us, g_p_cpimg_parse_us, g_p_cpimg_get_us, g_p_cpimg_desc_us;
static uint64_t  g_p_cpnew_buf_n, g_p_cpnew_buf_drop_us, g_p_cpnew_buf_alloc_us, g_p_cpnew_buf_fill_us;
static uint64_t  g_p_cpnew_img_n, g_p_cpnew_img_drop_us, g_p_cpnew_img_alloc_us, g_p_cpnew_img_load_us;
static uint64_t  g_p_cpcopy_total_us, g_p_cpcopy_bytes, g_p_cpcopy_drop_us, g_p_cpcopy_overlap_us;
static uint64_t  g_p_pt_get_us, g_p_pt_get_n, g_p_pt_cc_us, g_p_pt_cc_n;
static uint64_t  g_p_pt_dc_us, g_p_pt_dc_n, g_p_pt_lc_us, g_p_pt_lc_n;
static uint64_t  g_p_linc_n, g_p_linc_ly, g_p_linc_fb, g_p_linc_us;
static uint64_t  g_p_ldir_n, g_p_ldir_fb;
static int       g_ldir_prints;
// Fallback / retention diagnostics for the layered-image incremental path, one counter per cause.
enum {
	LW_CAND, LW_NOENTRY, LW_GUESTHASH, LW_LOSTLIVE, LW_NOCHANGE, LW_LAYOUT, LW_SWMODE, LW_SIZE, LW_BATCH, LW_NOFN,
	LW_OTHER, LW_NM_SHARP, LW_NM_TILING, LW_NM_ADDRLIB, LW_NM_LAYERS, LW_NM_STRIDE, LW_NM_GHASH, LW_NM_LINCOFF,
	LW_REC, LW_RECON, LW_KEEP, LW_DROP, LW_N
};
static const char* const g_linc_why_name[LW_N] = {
	"cand", "noentry", "guesthash", "lostlive", "nochange", "layout", "swmode", "size", "batch", "nofn", "other",
	"nomatch_sharp", "nomatch_tiling", "nomatch_addrlib", "nomatch_layers", "nomatch_stride", "nomatch_ghash",
	"nomatch_lincoff", "rec", "recon", "keep", "drop"};
static uint64_t g_linc_why[LW_N];
static int      g_linc_sharp_prints;
static struct { int line; uint64_t n; } g_linc_dropsite[12];
static void LincDropSite(int line) {
	for (int i = 0; i < 12; i++)
		if (g_linc_dropsite[i].line == line || !g_linc_dropsite[i].line) {
			g_linc_dropsite[i].line = line;
			g_linc_dropsite[i].n++;
			return;
		}
}
static const char* LincWhyStr(char* buf, size_t n) {
	size_t o = 0;
	buf[0] = 0;
	for (int i = 0; i < LW_N && o < n; i++)
		o += (size_t)snprintf(buf + o, n - o, "%s%s:%llu", i ? "," : "", g_linc_why_name[i],
		                      (unsigned long long)g_linc_why[i]);
	for (int i = 0; i < 12 && g_linc_dropsite[i].line && o < n; i++)
		o += (size_t)snprintf(buf + o, n - o, "%s%sL%d:%llu", i ? "," : " dropsite=", i ? "" : "", g_linc_dropsite[i].line,
		                      (unsigned long long)g_linc_dropsite[i].n);
	return buf;
}
static uint64_t  g_p_tv_write_us, g_p_tv_flush_us, g_p_store_gather_us, g_p_store_flush_us, g_p_store_n;
static uint64_t  g_p_bget_hit_us, g_p_bget_slot_us, g_p_bget_evict_us;
static uint64_t  g_p_gpufill_n, g_p_gpufill_bytes;
static uint64_t  g_p_sync_scan_us, g_p_sync_rep_us, g_p_sync_fl_us, g_p_sync_tilefn_us, g_p_sync_tilefl_us;
static uint64_t  g_p_iwb_all_us, g_p_iwb_drop_us, g_p_iwb_lin_us, g_p_iwb_tile_us, g_p_iwb_flush_us;
static uint64_t  g_p_iwb_patch_us;
static uint64_t  g_p_iwb_n, g_p_iwb_direct_n, g_p_iwb_indirect_n, g_p_iwb_patch_n, g_p_iwb_nt_n, g_p_iwb_fb_n,
                 g_p_iwb_flush_n;
static uint64_t  g_p_cpcopy_n, g_p_cpcopy_parse_us, g_p_cpcopy_merge_us, g_p_cpcopy_mask_us, g_p_cpcopy_gw_us, g_p_cpcopy_mem_us;
static uint64_t  g_p_bget_remove_us, g_p_bget_remove_n;
static uint64_t  g_p_cache_tiled_us, g_p_cache_other_us, g_p_cache_tiled_n, g_p_cache_other_n;
static uint64_t  g_p_bget_reload_us, g_p_bget_reload_n;
static uint64_t  g_p_st_reuse_n, g_p_st_new_n, g_p_st_pool_n, g_p_st_alloc_us;
static int g_nbcr;
static uint32_t g_bcr_built;
static uint32_t g_bcr_gen = 1; // raised whenever the pending lists lose entries
static uint64_t g_cp_deny_base[512], g_cp_deny_size[512];
static int g_cp_deny_n, g_cp_deny_next;
static bool CpDirectDenied(uint64_t base, uint64_t size) {
	for (int i = 0; i < g_cp_deny_n; i++)
		if (g_cp_deny_base[i] == base && g_cp_deny_size[i] == size) return true;
	return false;
}
static void CpDirectDenyAdd(uint64_t base, uint64_t size) {
	if (CpDirectDenied(base, size)) return;
	const int i = g_cp_deny_next;
	g_cp_deny_base[i] = base;
	g_cp_deny_size[i] = size;
	g_cp_deny_next = (g_cp_deny_next + 1) & 511;
	if (g_cp_deny_n < 512) g_cp_deny_n++;
}
typedef struct {
	uint8_t  kind; // 0 buffer, 1 image
	uint16_t idx;
	uint64_t base, size;
} CpDirtyRef;
static uint64_t g_cp_dirty_gen = 1, g_cp_dirty_built;
static int g_cp_dirty_n;
static uint64_t g_label_sync; // copies made by bcps_native_label_sync
// BCPS_NATIVE_KICK=N: hand the open batch's IB to the GPU every N draws without waiting, so it renders while the
// CPU prepares the next draws. The batch stays logically pending (targets, BO hash, conflict ranges) until
// FlushBatch submits the rest and waits for the last segment; the GFX ring runs segments in order.
static uint64_t g_kick_off;    // bytes of the batch IB already submitted
static BcpsDeltaState g_ds;    // graphics registers as the last draw left them (BCPS_NATIVE_DELTA_STATE)
static uint64_t g_ds_seq;      // batch and offset of that draw
static uint64_t g_ds_off, g_ds_dw, g_ds_full;
static int      g_kick_draws;  // draws in them
static uint64_t g_op_seq;      // queue operation being run (bcps_mt.c)
static bool     g_fast_draw;   // BCPS_NATIVE_FAST_DRAW=1: repeat what the last draws found out, no clocks per draw
static int      g_kick_last;   // draws of the batch before its last submission
static int      g_prog;        // draws at the head of the batch whose fence has been seen
static uint64_t g_kick_handle; // fence of the last submitted segment
#define SUBMIT_JOBS 32
typedef struct {
	uint64_t va;
	uint32_t bytes, nbo, ring, held; // RING: AMDGPU_HW_IP_GFX or _COMPUTE; HELD: see HeldWait
	struct drm_amdgpu_bo_list_entry bo[BO_LIST_MAX];
} SubmitJob;
static struct {
	SubmitJob job[SUBMIT_JOBS];
	bool      running;
	pthread_t thread;
	int       rc;
	uint64_t  handle;
	uint64_t  queued __attribute__((aligned(64)));
	uint64_t  done __attribute__((aligned(64)));
	uint32_t  wake __attribute__((aligned(64))), sleeps;
} g_sub;
static bool       SubmitThreadOn(void);
static SubmitJob* SubmitReserve(void);
static void       SubmitPublish(void);
static int        SubmitRun(SubmitJob* j, uint64_t* handle);
static void       SubmitThreadStop(void);
static uint64_t g_kick_n;      // per frame
static uint64_t g_fill_cmap;
static uint64_t g_gclr_n, g_gclr_no; // per frame, BCPS_NATIVE_GPU_CLEAR
static void BorderOpen(void);
static uint64_t g_isig_hit, g_isig_miss;
static uint64_t g_short_n, g_short_cont, g_short_no[12], g_short_miss, g_short_w; // bcps_native_draw_short
static uint64_t g_imemo_hit, g_imemo_miss, g_tmemo_hit, g_tmemo_miss, g_mfast_hit, g_mfast_miss, g_rows_n;
static uint64_t g_blit_n, g_blit_items, g_blit_fail; // per frame, BCPS_NATIVE_GPU_BLIT
enum { QW_BUFFERS, QW_BIND, QW_SHAPE, QW_NOENTRY, QW_RECUR, QW_CONTENT, QW_TARGET, QW_DIRTY, QW_CONFLICT, QW_PREP, QW_ROOM, QW_N };
static uint64_t g_cpq_why[QW_N];

static int      g_copy_prints;
static bool CpqOn(void);
static uint64_t g_tuav_n; // BCPS_NATIVE_TARGET_UAV, per frame
static uint64_t g_cpq_n, g_cpq_discard; // BCPS_NATIVE_CP_QUEUE; the counters are per frame
static uint64_t g_fence_n, g_fence_dirty_n, g_fence_flush_n, g_fence_us; // per frame, BCPS_NATIVE_CS_FLUSH=fence
static CpDirtyRef g_cp_dirty_refs[CP_MAX * 2];
static uint64_t   g_cponce, g_cponce_no; // results put into the game's memory right behind their dispatch; that could not be
static uint64_t   g_room_no[6]; // PartRoom: the batch was full of: operations, buffers, written ranges, commands, shadows
static uint64_t   g_over_n[4]; // CpGiveWay: left on top, covered, copied out on the GPU, waited for
static void CpDirtyChanged(void) { g_cp_dirty_gen++; }

static bool TraceDrops(void) {
	static int v = -1;
	if (v < 0) {
		const char* e = getenv("BCPS_NATIVE_TRACE_DROPS");
		v = e && *e == '1';
	}
	return v;
}

static struct { uint64_t n, us; } g_kern[64];
static void KernelNote(int what, double us) {
	__atomic_fetch_add(&g_kern[what].n, 1, __ATOMIC_RELAXED);
	__atomic_fetch_add(&g_kern[what].us, (uint64_t)us, __ATOMIC_RELAXED);
}
// What a slow operation of the native thread was busy with: the pieces of it over 0.3 ms, told with SLOW-NATIVE (bcps_mt.c).
static struct { const char* name; uint32_t a, us; } g_slow[16];
static uint32_t      g_nslow;
static __thread bool t_slow; // only that thread takes notes
double bcps_native_slow_us(uint64_t* from) { // BCPS_NATIVE_SLOW_US=US[:FRAME]: operations slower than this are told of (5000), from that frame on
	static double   us;
	static uint64_t at;
	if (!us) {
		const char* e = getenv("BCPS_NATIVE_SLOW_US");
		const char* c = e ? strchr(e, ':') : NULL;
		at = c ? strtoull(c + 1, NULL, 10) : 0, us = e && atof(e) >= 50 ? atof(e) : 5000;
	}
	if (from) *from = at;
	return us;
}
typedef struct { const char* name; uint32_t a; double t0; } SlowScope;
static void SlowNote(const char* name, uint32_t a, double us) {
	if (us > 40 && t_slow && g_nslow < 16 && us > bcps_native_slow_us(NULL) / 16.6) g_slow[g_nslow].name = name, g_slow[g_nslow].a = a, g_slow[g_nslow++].us = (uint32_t)us;
}
static void SlowEnd(SlowScope* s) { SlowNote(s->name, s->a, NowUs() - s->t0); }
#define SLOW_SCOPE(n, a) __attribute__((cleanup(SlowEnd))) SlowScope slow_scope = {n, (uint32_t)(a), t_slow ? NowUs() : 1e18}
int bcps_native_slow_say(char* out, size_t n) {
	int at = 0;
	out[0] = 0;
	for (uint32_t i = 0; i < g_nslow && at + 40 < (int)n; i++) at += snprintf(out + at, n - (size_t)at, " %s %u %.2f", g_slow[i].name, g_slow[i].a, g_slow[i].us / 1e3);
	return at;
}
static int Ioctl(int fd, unsigned long req, void* arg) {
	const double t0 = NowUs();
	int r;
	do r = ioctl(fd, req, arg); while (r == -1 && errno == EINTR);
	const int e = r == -1 ? -errno : 0;
	if (&g_tl_on && g_tl_on && NowUs() - t0 > 40) bcps_tl_add("kernel", _IOC_NR(req), t0);
	SlowNote("kernel", _IOC_NR(req), NowUs() - t0);
	KernelNote(_IOC_NR(req) < 0x40 ? 32 + (_IOC_NR(req) & 15) : _IOC_NR(req) & 31, NowUs() - t0);
	return e;
}
// Which lines here ask for the buffers of such a frame: LINE count x KB, ms.
static struct { uint32_t line, n, kb, us; } g_bo_by[24];
static __thread uint32_t t_bo_line;
static void BoNote(uint64_t size, double us) {
	for (int i = 0; i < 24; i++) {
		uint32_t none = 0;
		if (__atomic_load_n(&g_bo_by[i].line, __ATOMIC_RELAXED) != t_bo_line && !(__atomic_compare_exchange_n(&g_bo_by[i].line, &none, t_bo_line, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED) || none == t_bo_line)) continue;
		__atomic_fetch_add(&g_bo_by[i].n, 1, __ATOMIC_RELAXED), __atomic_fetch_add(&g_bo_by[i].kb, (uint32_t)(size >> 10), __ATOMIC_RELAXED), __atomic_fetch_add(&g_bo_by[i].us, (uint32_t)us, __ATOMIC_RELAXED);
		return;
	}
}
static void BoSay(bool say) {
	char b[400] = "";
	int  at = 0;
	for (int i = 0; i < 24; i++) {
		const uint32_t n = __atomic_exchange_n(&g_bo_by[i].n, 0, __ATOMIC_RELAXED), kb = __atomic_exchange_n(&g_bo_by[i].kb, 0, __ATOMIC_RELAXED), us = __atomic_exchange_n(&g_bo_by[i].us, 0, __ATOMIC_RELAXED);
		if (n && at < 340) at += snprintf(b + at, sizeof(b) - (size_t)at, " line %u: %u x %u KB %.1f ms;", g_bo_by[i].line, n, kb / n, us / 1e3);
	}
	if (say) fprintf(stderr, "NATIVE-NEW%s\n", b);
}
// A frame in which the kernel took long on our behalf (new memory for a scene that begins): what for. Called once a frame.
void bcps_native_kernel_say(uint64_t frame) {
	static uint64_t n0[64], us0[64];
	static int      left = 200;
	uint64_t        n[64], us[64], all = 0;
	for (int i = 0; i < 64; i++) {
		const uint64_t a = __atomic_load_n(&g_kern[i].n, __ATOMIC_RELAXED), b = __atomic_load_n(&g_kern[i].us, __ATOMIC_RELAXED);
		n[i] = a - n0[i], us[i] = b - us0[i], n0[i] = a, us0[i] = b;
		if (i != DRM_AMDGPU_WAIT_CS && i != DRM_AMDGPU_WAIT_FENCES) all += us[i];
	}
	if (all < 8000 || left <= 0) {
		BoSay(false);
		return;
	}
	left--;
	char b[400];
	int  at = 0;
	for (int i = 0; i < 64 && at < 330; i++)
		if (us[i] > 300) at += snprintf(b + at, sizeof(b) - (size_t)at, " %s%d %llu/%.1f", i == DRM_AMDGPU_GEM_CREATE ? "create" : i == DRM_AMDGPU_CS ? "submit" : i == DRM_AMDGPU_GEM_VA ? "va" : i == DRM_AMDGPU_WAIT_CS ? "wait" : i == DRM_AMDGPU_GEM_USERPTR ? "userptr" : i == 63 ? "mmap" : i == 32 + 9 ? "close" : "nr", i, (unsigned long long)n[i], us[i] / 1e3);
	fprintf(stderr, "NATIVE-KERNEL frame=%llu calls/ms:%s\n", (unsigned long long)frame, b);
	BoSay(us[DRM_AMDGPU_GEM_CREATE] > 5000);
}

// Which 4 KB pages the GPU has mapped, a bit each. A shader that reads any other page stops this board for good, so every
// descriptor is held against this map before it is sent (VmTable), whatever the game.
#define VM_BITS 47
static uint64_t*      g_vm;
static uint64_t*      g_vm_full; // a bit for every 64 pages that are all mapped: long ranges are held against this one
static pthread_once_t g_vm_once = PTHREAD_ONCE_INIT;
static void VmInit(void) {
	void* p = mmap(NULL, 1ull << (VM_BITS - 12 - 3), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	void* f = p == MAP_FAILED ? p : mmap(NULL, 1ull << (VM_BITS - 18 - 3), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	g_vm_full = f == MAP_FAILED ? NULL : f;
	g_vm = f == MAP_FAILED ? NULL : p;
	if (!g_vm) fprintf(stderr, "NATIVE-VM no address map: %s\n", strerror(errno));
}
static uint32_t g_vm_gone; // counts what is taken out of the GPU's view
static void VmMark(uint64_t va, uint64_t size, bool on) {
	if (!on) __atomic_fetch_add(&g_vm_gone, 1, __ATOMIC_RELAXED);
	uint64_t       a = va >> 12;
	const uint64_t e = (va + size + 4095) >> 12;
	if (e > 1ull << (VM_BITS - 12)) return;
	while (a < e) {
		const uint64_t n = 64 - (a & 63) < e - a ? 64 - (a & 63) : e - a, m = (n == 64 ? ~0ull : (1ull << n) - 1) << (a & 63);
		const uint64_t w = a >> 6, wb = 1ull << (w & 63);
		if (on) {
			if ((__atomic_or_fetch(&g_vm[w], m, __ATOMIC_RELAXED)) == ~0ull) __atomic_fetch_or(&g_vm_full[w >> 6], wb, __ATOMIC_RELAXED);
		} else {
			__atomic_fetch_and(&g_vm_full[w >> 6], ~wb, __ATOMIC_RELAXED);
			__atomic_fetch_and(&g_vm[w], ~m, __ATOMIC_RELAXED);
		}
		a += n;
	}
}
// How many bytes from VA on are mapped, at most SIZE.
static uint64_t VmPrefix(uint64_t va, uint64_t size) {
	va &= 0xffffffffffffull;
	if (!g_vm) return size;
	if (!size || va + size > 1ull << VM_BITS) return 0;
	uint64_t       a = va >> 12;
	const uint64_t e = (va + size + 4095) >> 12;
	while (a < e) {
		if (!(a & 63) && e - a >= 64) { // whole words
			const uint64_t w = a >> 6, no = ~(__atomic_load_n(&g_vm_full[w >> 6], __ATOMIC_RELAXED) >> (w & 63));
			uint64_t       k = no ? (uint64_t)__builtin_ctzll(no) : 64;
			if (k > 64 - (w & 63)) k = 64 - (w & 63);
			if (k > (e - a) >> 6) k = (e - a) >> 6;
			if (k) {
				a += k << 6;
				continue;
			}
		}
		const uint64_t w = ~(__atomic_load_n(&g_vm[a >> 6], __ATOMIC_RELAXED) >> (a & 63));
		const uint64_t n = 64 - (a & 63), run = w ? (uint64_t)__builtin_ctzll(w) : 64;
		if (run < n) {
			a += run;
			break;
		}
		a += n;
	}
	const uint64_t end = a << 12;
	return end <= va ? 0 : end - va < size ? end - va : size;
}
static int VaIoctl(struct drm_amdgpu_gem_va* v) {
	pthread_once(&g_vm_once, VmInit);
	if (g_vm && (v->operation == AMDGPU_VA_OP_UNMAP || v->operation == AMDGPU_VA_OP_CLEAR)) VmMark(v->va_address, v->map_size, false);
	const int r = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_VA, v);
	if (g_vm && !r && v->operation == AMDGPU_VA_OP_MAP) VmMark(v->va_address, v->map_size, true);
	return r;
}

static int64_t ContextState(void) {
	union drm_amdgpu_ctx ctx = {0};
	ctx.in.op = AMDGPU_CTX_OP_QUERY_STATE2;
	ctx.in.ctx_id = g.ctx;
	int r = Ioctl(g.fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
	return r ? r : (int64_t)ctx.out.state.flags;
}
// How long to wait for the GPU. That it is late says nothing about it: with memory short the submission itself stood in the kernel for 7 s
// while its pages came back from the swap, and what gave up after 2 s then never drew again although nothing was wrong. A job that does hang
// the kernel ends itself (amdgpu.lockup_timeout, 5 to 10 s), and the context tells. BCPS_NATIVE_GPU_TIMEOUT_MS: give up after so long.
static bool GpuWorthWait(double t0) {
	const double us = NowUs() - t0;
	if (us < 2e6 && !g.wait_timeout_ms) return true;
	if (us > (g.wait_timeout_ms ? (double)g.wait_timeout_ms * 1e3 : 60e6)) return false;
	static double   said, asked;
	static uint32_t n;
	if (us > 2e6 && t0 != said && n < 50) said = t0, n++, fprintf(stderr, "NATIVE-LATE the GPU's work is not done after 2 s, context state %#" PRIx64 "\n", (uint64_t)ContextState());
	if (NowUs() - asked < 50e3) return true;
	asked = NowUs();
	return !ContextState();
}
// 0 and WC->out.status 0: done.
static int WaitCs(union drm_amdgpu_wait_cs* wc, uint64_t handle, uint32_t ring) {
	const double t0 = NowUs();
	for (;;) {
		struct timespec t;
		clock_gettime(CLOCK_MONOTONIC, &t);
		const uint64_t ms = g.wait_timeout_ms && g.wait_timeout_ms < 500 ? g.wait_timeout_ms : 500;
		memset(wc, 0, sizeof(*wc));
		wc->in.handle = handle, wc->in.ip_type = ring, wc->in.ctx_id = g.ctx; // absolute, as in Mesa's amdgpu_cs_calculate_timeout
		wc->in.timeout = (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec + ms * 1000000ull;
		const int rc = Ioctl(g.fd, DRM_IOCTL_AMDGPU_WAIT_CS, wc);
		if (rc || !wc->out.status || !GpuWorthWait(t0)) return rc;
	}
}
// The kernel refuses for now when pages of the game's memory went to the swap meanwhile (EAGAIN) or it has none to bring them back to.
static int SubmitCs(union drm_amdgpu_cs* cs, int* again) {
	const double t0 = NowUs();
	for (;;) {
		const int rc = Ioctl(g.fd, DRM_IOCTL_AMDGPU_CS, cs);
		if ((rc != -EAGAIN && rc != -ENOMEM) || !GpuWorthWait(t0)) return rc;
		if (again) ++*again;
		usleep(rc == -ENOMEM ? 5000 : 1000);
	}
}

static double ClockUs(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}
// The hot path takes ~30 timestamps per draw: read the TSC (constant_tsc/nonstop_tsc on this CPU), calibrated once
// when the library loads. Durations only; the result is close to, but not, CLOCK_MONOTONIC.
static double   g_tsc_us; // microseconds per tick
static uint64_t g_tsc0;
static double   g_tsc0_us;
__attribute__((constructor)) static void TscCalibrate(void) {
	const double   u0 = ClockUs();
	const uint64_t t0 = __rdtsc();
	double         u1;
	do u1 = ClockUs();
	while (u1 - u0 < 5000);
	const uint64_t t1 = __rdtsc();
	g_tsc_us  = (u1 - u0) / (double)(t1 - t0);
	g_tsc0    = t0;
	g_tsc0_us = u0;
}
static double NowUs(void) { return g_tsc0_us + (double)(__rdtsc() - g_tsc0) * g_tsc_us; }
double bcps_native_now_us(void) { return NowUs(); }

static void SetErr(char* err, size_t errlen, const char* fmt, ...) {
	if (!err || !errlen) return;
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(err, errlen, fmt, ap);
	va_end(ap);
}

static void FlushCpuLocal(const void* p, size_t size) {
	uintptr_t a = (uintptr_t)p & ~(uintptr_t)63;
	const uintptr_t end = (uintptr_t)p + size;
#if defined(__x86_64__)
	for (; a < end; a += 64) __asm__ __volatile__("clflushopt (%0)" ::"r"(a) : "memory");
#else
	for (; a < end; a += 64) __builtin_ia32_clflush((const void*)a);
#endif
	__sync_synchronize();
}

static void FlushCpu(const void* p, size_t size) {
	if (p && size) {
		const uintptr_t a = (uintptr_t)p, b = a + size;
		if (g.ib.cpu && a >= (uintptr_t)g.ib.cpu && b <= (uintptr_t)g.ib.cpu + g.ib.size) return;
		// Slots are write-combined; SubmitBatchSegment has the one fence they need.
		if (g_fast_draw && g.env_cmd_uswc && g.slots.cpu && a >= (uintptr_t)g.slots.cpu && b <= (uintptr_t)g.slots.cpu + g.slots.size)
			return;
		if (g.env_cmd_uswc) {
			const NBo* bs[] = {&g.vs, &g.ps, &g.hs, &g.table, &g.ringdesc, &g.fence, &g.spare, &g.slots};
			for (unsigned i = 0; i < sizeof(bs) / sizeof(bs[0]); i++) {
				if (!bs[i]->cpu) continue;
				const uintptr_t x = (uintptr_t)bs[i]->cpu, y = x + bs[i]->size;
				if (a >= x && b <= y) {
					__sync_synchronize();
					return;
				}
			}
		}
		if (g.env_shadow_uswc) {
			for (int i = 0; i < g.nshpool; i++)
				if (g.shpool[i].bo.cpu) {
					const uintptr_t x = (uintptr_t)g.shpool[i].bo.cpu, y = x + g.shpool[i].bo.size;
					if (a >= x && b <= y) {
						__sync_synchronize();
						return;
					}
				}
			for (int i = 0; i < (int)(sizeof(g.ro_cache) / sizeof(g.ro_cache[0])); i++) {
				if (!g.ro_cache[i].on || !g.ro_cache[i].bo.cpu) continue;
				const uintptr_t x = (uintptr_t)g.ro_cache[i].bo.cpu, y = x + g.ro_cache[i].bo.size;
				if (a >= x && b <= y) {
					__sync_synchronize();
					return;
				}
			}
		}
		if (g.env_target_uswc || g.env_target_noflush) {
			for (int i = 0; i < TARGET_MAX; i++) {
				NTarget* t = &g.targets[i];
				if (!t->on || !t->bo.cpu) continue;
				const uintptr_t x = (uintptr_t)t->bo.cpu, y = x + t->bo.size;
				if (a >= x && b <= y) {
					__sync_synchronize();
					return;
				}
			}
		}
	}
#if defined(__x86_64__)
	if (size >= 256u * 1024u) {
		GpRunBytes(2, NULL, (const uint8_t*)p, size, NULL, 0);
		return;
	}
#endif
	FlushCpuLocal(p, size);
}

static void ParallelCopy(void* dst, const void* src, size_t n) {
	if (n >= 256u * 1024u) {
		GpRunBytes(4, (uint8_t*)dst, (const uint8_t*)src, n, NULL, 0);
		return;
	}
	memcpy(dst, src, n);
}
static void ParallelCopyNT(void* dst, const void* src, size_t n) {
#if defined(__SSE2__)
	if (n >= 256u * 1024u) {
		GpRunBytes(7, (uint8_t*)dst, (const uint8_t*)src, n, NULL, 0);
		return;
	}
	CopyNTLocal((uint8_t*)dst, (const uint8_t*)src, n);
	_mm_sfence();
#else
	memcpy(dst, src, n);
#endif
}

// ---- New textures are laid out in the background -------------------------------------------------------------
// The first use of a texture copies it out of its PS4 layout into ours. A door that opens can bring hundreds of them
// into one frame. They do not depend on each other: the native thread finds the place of each and goes on, the
// workers fill it, and the submission that may read them waits (TexWait). Also waiting: a guest write into what a job
// still reads, and whoever overwrites or releases the memory a job writes. Only the native thread queues and waits.
// BCPS_NATIVE_TEX_THREADS=N (default 6, 0: off).
#define TEX_JOBS 512
typedef struct {
	GcnTiling      tl;
	const uint8_t* src;
	uint8_t*       dst;
	uint64_t       src_size, size, packed; // packed 0: straight into rows of PITCH elements
	uint32_t       w, h, d, dz, pitch;
	size_t         slice;
	bool           linear, is3d;
	const char* why; // it is not laid out by the GPU
} TexJob;
static const char* g_texgpu_why = "";
static struct {
	pthread_mutex_t mu;
	pthread_cond_t  work, idle;
	TexJob          job[TEX_JOBS];
	int             n, next, done, nth, bad;
	bool            stop;
	pthread_t       th[16];
	uint64_t        epoch;
} g_tj = {.mu = PTHREAD_MUTEX_INITIALIZER, .work = PTHREAD_COND_INITIALIZER, .idle = PTHREAD_COND_INITIALIZER, .epoch = 1};
static _Thread_local bool g_tj_owner;

typedef struct {
	uint8_t *lin, *out;
	size_t   nlin, nout;
} TexScratch;
static uint8_t* TexRoom(uint8_t** p, size_t* cap, uint64_t need) {
	if (*cap < need) {
		free(*p);
		*p = malloc(need);
		*cap = *p ? need : 0;
	}
	return *p;
}
static const char* TexJobRun(const TexJob* j, TexScratch* s) {
	if (!j->packed) {
		const char* why = GcnGatherMipStridedRows(&j->tl, 0, 0, j->dz, j->src, j->dst, j->pitch, j->slice, 0, ~(uint32_t)0);
		if (!g.env_cache_uswc) FlushCpuLocal(j->dst, j->size);
		_mm_sfence();
		return why;
	}
	if (!TexRoom(&s->lin, &s->nlin, j->packed) || !TexRoom(&s->out, &s->nout, j->size)) return "out of memory";
	uint64_t o = 0;
	for (uint32_t m = 0; m < j->tl.levels; m++) {
		uint32_t ew, eh, ed;
		GcnMipElems(&j->tl, m, j->dz, &ew, &eh, &ed);
		const char* why = m < j->tl.first ? NULL : GcnGatherMipStridedRows(&j->tl, j->linear, m, j->dz, j->src, s->lin + o, ew,
		                                          (size_t)ew * eh * (j->tl.bits / 8), 0, ~(uint32_t)0);
		if (why) return why;
		o += (uint64_t)ew * eh * ed * (j->tl.bits / 8);
	}
	memset(s->out, 0, j->size);
	unsigned sw = 0, align = 0;
	uint64_t size = 0;
	char     err[200] = "";
	if (g.texture_into_fn(j->w, j->h, j->d, j->tl.levels | j->tl.first << 8, j->tl.bits / 8, j->tl.block, j->is3d, s->lin, s->out, j->size, &sw,
	                      &size, &align, err, sizeof(err)))
		return "layout failed";
	CopyNTLocal(j->dst, s->out, j->size); // past the caches, whatever the memory's type
	_mm_sfence();
	return NULL;
}
static void TexTake(TexScratch* s) { // with the lock held and a job left
	const TexJob* j = &g_tj.job[g_tj.next++];
	pthread_mutex_unlock(&g_tj.mu);
	const double t0 = NowUs();
	const char* why = TexJobRun(j, s);
	const double us = NowUs() - t0;
	static int slow;
	if (us > 8000 && __atomic_fetch_add(&slow, 1, __ATOMIC_RELAXED) < 24)
		fprintf(stderr, "NATIVE-TEX slow: %#llx %ux%ux%u levels %u bits %u block %u tile %u linear %d packed %llu size %llu: %.1f ms\n",
		        (unsigned long long)(uintptr_t)j->src, j->w, j->h, j->is3d ? j->d : j->dz, j->tl.levels, j->tl.bits, j->tl.block, j->tl.tile, j->linear,
		        (unsigned long long)j->packed, (unsigned long long)j->size, us / 1000);
	pthread_mutex_lock(&g_tj.mu);
	if (why && g_tj.bad++ < 20) fprintf(stderr, "NATIVE-TEX %#llx: %s\n", (unsigned long long)(uintptr_t)j->src, why);
	if (__atomic_add_fetch(&g_tj.done, 1, __ATOMIC_RELEASE) == g_tj.n) pthread_cond_signal(&g_tj.idle);
}
static void* TexMain(void* arg) {
	(void)arg;
	pthread_setname_np(pthread_self(), "BCPS:Tex");
	TexScratch s = {0};
	(void)g.texture_thread_fn(); // failed: the copies take turns, still right
	pthread_mutex_lock(&g_tj.mu);
	while (!g_tj.stop) {
		if (g_tj.next < g_tj.n) {
			TexTake(&s);
			continue;
		}
		if (s.nlin + s.nout > (32u << 20)) free(s.lin), free(s.out), memset(&s, 0, sizeof(s));
		pthread_cond_wait(&g_tj.work, &g_tj.mu);
	}
	pthread_mutex_unlock(&g_tj.mu);
	free(s.lin), free(s.out);
	return NULL;
}
static bool TexOn(void) {
	static int want = -1;
	if (want < 0) {
		const char* e = getenv("BCPS_NATIVE_TEX_THREADS");
		want = e && *e ? atoi(e) : 6;
		if (want > 16) want = 16;
	}
	if (want <= 0 || !g.texture_into_fn || !g.texture_thread_fn) return false;
	while (g_tj.nth < want && !pthread_create(&g_tj.th[g_tj.nth], NULL, TexMain, NULL)) g_tj.nth++;
	return g_tj.nth > 0;
}
static bool TexPending(void) { return g_tj.n && __atomic_load_n(&g_tj.done, __ATOMIC_ACQUIRE) != g_tj.n; }
// BCPS_NATIVE_TEX_CHECK=1: every texture once more the old way, byte for byte (slow: reads uncached memory).
static void TexCheck(void) {
	static int on = -1;
	static uint64_t same, other;
	if (on < 0) {
		const char* e = getenv("BCPS_NATIVE_TEX_CHECK");
		on = e && *e == '1';
	}
	if (!on) return;
	for (int i = 0; i < g_tj.n; i++) {
		TexJob j = g_tj.job[i];
		bool   ok = false;
		static uint8_t seen[1u << 16]; // a texture that comes every frame: twice is enough
		const uint32_t k = (uint32_t)(((uint64_t)(uintptr_t)j.src >> 8) * 0x9e3779b1u) >> 16;
		if (seen[k & 0xffff] >= 2 || j.tl.first) continue;
		seen[k & 0xffff]++;
		if (j.packed) {
			uint8_t* lin = malloc(j.packed);
			uint64_t o = 0;
			for (uint32_t m = 0; m < j.tl.levels; m++) {
				uint32_t ew, eh, ed;
				GcnMipElems(&j.tl, m, j.dz, &ew, &eh, &ed);
				GcnGatherMipStridedRows(&j.tl, j.linear, m, j.dz, j.src, lin + o, ew, (size_t)ew * eh * (j.tl.bits / 8), 0, ~0u);
				o += (uint64_t)ew * eh * ed * (j.tl.bits / 8);
			}
			void*    sw = NULL;
			uint64_t size = 0;
			unsigned mode = 0, align = 0;
			char     err[200] = "";
			ok = !g.texture_fn(j.w, j.h, j.d, j.tl.levels, j.tl.bits / 8, j.tl.block, j.is3d, lin, &sw, &size, &mode, &align, err,
			                   sizeof(err)) && size == j.size && !memcmp(sw, j.dst, size);
			free(sw), free(lin);
		} else {
			uint8_t* out = malloc(j.size);
			memcpy(out, j.dst, j.size); // the row padding is not written
			GcnGatherMipStridedRows(&j.tl, 0, 0, j.dz, j.src, out, j.pitch, j.slice, 0, ~0u);
			ok = !memcmp(out, j.dst, j.size);
			free(out);
		}
		ok ? same++ : other++;
		if (!ok && other < 20)
			fprintf(stderr, "NATIVE-TEX-CHECK differs: %#llx %ux%ux%u levels %u bits %u\n", (unsigned long long)(uintptr_t)j.src,
			        j.w, j.h, j.d, j.tl.levels, j.tl.bits);
	}
	static uint64_t told;
	if (same + other - told >= 100) told = same + other, fprintf(stderr, "NATIVE-TEX-CHECK same %llu different %llu\n", (unsigned long long)same, (unsigned long long)other);
}
static uint64_t GWroteLately(uint64_t base, uint64_t size);
static char g_comp_why[96]; // the last time CompImage left a picture the GPU had written to the CPU
static void TexWait(void) {
	if (!g_tj.n) return;
	SLOW_SCOPE("textures", g_tj.n);
	static TexScratch s;
	const double t0 = NowUs();
	pthread_mutex_lock(&g_tj.mu);
	// The other kind goes through addrlib's shared pool on this thread: left to the workers.
	while (g_tj.next < g_tj.n && !g_tj.job[g_tj.next].packed) TexTake(&s);
	while (g_tj.done < g_tj.n) pthread_cond_wait(&g_tj.idle, &g_tj.mu);
	TexCheck();
	static int told;
	if (NowUs() - t0 > 10000 && told < 200) // the draw waited for these
		for (int i = 0; i < g_tj.n; i++)
			told++, fprintf(stderr, "NATIVE-TEX-WAIT %.1f ms, job %d of %d: %#llx+%#llx %ux%u levels=%u layers=%u bits=%u tile=%u; the GPU wrote there lately: %d; not by the GPU: %s; %s\n", (NowUs() - t0) / 1e3, i + 1, g_tj.n, (unsigned long long)(uintptr_t)g_tj.job[i].src,
			                (unsigned long long)g_tj.job[i].src_size, g_tj.job[i].tl.width, g_tj.job[i].tl.height, g_tj.job[i].tl.levels, g_tj.job[i].tl.layers, g_tj.job[i].tl.bits, g_tj.job[i].tl.tile,
			                GWroteLately((uintptr_t)g_tj.job[i].src, g_tj.job[i].src_size) != 0, g_tj.job[i].why ? g_tj.job[i].why : "", g_comp_why);
	g_tj.n = g_tj.next = g_tj.done = 0;
	pthread_mutex_unlock(&g_tj.mu);
	g_tj.epoch++;
	g.st.tex_wait_us += (uint64_t)(NowUs() - t0);
}
static void TexQueue(TexJob* j, uint8_t* dst) {
	if (g_tj.n == TEX_JOBS) TexWait();
	g_tj_owner = true;
	j->dst = dst, j->why = g_texgpu_why;
	pthread_mutex_lock(&g_tj.mu);
	g_tj.job[g_tj.n] = *j;
	__atomic_store_n(&g_tj.n, g_tj.n + 1, __ATOMIC_RELEASE);
	pthread_cond_signal(&g_tj.work);
	pthread_mutex_unlock(&g_tj.mu);
	g.st.tex_jobs++;
}
// Before a write into guest memory: what is still to be read there is read first.
static void TexGuestWrite(uint64_t addr, uint64_t size) {
	if (!g_tj_owner || !TexPending()) return;
	for (int i = 0; i < g_tj.n; i++) {
		const uint64_t a = (uintptr_t)g_tj.job[i].src;
		if (addr < a + g_tj.job[i].src_size && a < addr + size) {
			TexWait();
			return;
		}
	}
}
static void TexStop(void) {
	TexWait();
	pthread_mutex_lock(&g_tj.mu);
	g_tj.stop = true;
	pthread_cond_broadcast(&g_tj.work);
	pthread_mutex_unlock(&g_tj.mu);
	for (int i = 0; i < g_tj.nth; i++) pthread_join(g_tj.th[i], NULL);
	g_tj.nth = 0;
	g_tj.stop = false;
}

// Returns 0 on success, 1 on error (message copied into err).
static int GatherParallel(const GcnTiling* tl, int linear, uint32_t mip, uint32_t depth, const uint8_t* src,
                          uint8_t* dst, uint32_t dst_pitch, size_t dst_slice, char* err, size_t errlen) {
	const char* why = NULL;
	SLOW_SCOPE("layout-cpu", tl->size >> 10);
	if (mip >= tl->levels || tl->bits % 8) {
		why = GcnGatherMipStridedRows(tl, linear, mip, depth, src, dst, dst_pitch, dst_slice, 0, ~(uint32_t)0);
		if (!why) return 0;
		if (err && errlen) snprintf(err, errlen, "%s", why);
		return 1;
	}
	uint32_t ew, eh, ed;
	GcnMipElems(tl, mip, depth, &ew, &eh, &ed);
	const uint64_t bytes = (uint64_t)ew * eh * ed * (tl->bits / 8);
	const uint32_t ntiles = (eh + 7u) / 8u;
	if (bytes < GP_MIN_BYTES || ntiles < 2) {
		why = GcnGatherMipStridedRows(tl, linear, mip, depth, src, dst, dst_pitch, dst_slice, 0, ~(uint32_t)0);
		if (!why) return 0;
		if (err && errlen) snprintf(err, errlen, "%s", why);
		return 1;
	}
	pthread_mutex_lock(&g_gp_mu);
	if (!g_gp_init) {
		g_gp_init = 1;
		int want = 8;
		const char* env = getenv("BCPS_GATHER_THREADS");
		if (env && atoi(env) > 0) want = atoi(env);
		const long nc = sysconf(_SC_NPROCESSORS_ONLN);
		if (nc > 0 && want > nc) want = (int)nc;
		if (want < 1) want = 1;
		if (want > GP_MAX) want = GP_MAX;
		g_gp_total = 1;
		for (int i = 1; i < want; i++) {
			if (pthread_create(&g_gp_th[i], NULL, GatherWorker, NULL)) break;
			g_gp_total++;
		}
	}
	const int nb = g_gp_total < (int)ntiles ? g_gp_total : (int)ntiles;
	if (nb <= 1) {
		const char* single_err = NULL;
		pthread_mutex_unlock(&g_gp_mu);
		why = GcnGatherMipStridedRows(tl, linear, mip, depth, src, dst, dst_pitch, dst_slice, 0, ~(uint32_t)0);
		if (!why) return 0;
		if (err && errlen) snprintf(err, errlen, "%s", why);
		return 1;
	}
	g_gp_tl = tl;
	g_gp_scatter = 0;
	g_gp_linear = linear;
	g_gp_mip = mip;
	g_gp_depth = depth;
	g_gp_pitch = dst_pitch;
	g_gp_src = src;
	g_gp_dst = dst;
	g_gp_slice = dst_slice;
	g_gp_nbands = nb;
	g_gp_next = 1;
	g_gp_remaining = nb;
	for (int i = 0; i < nb; i++) {
		const uint32_t t0 = (uint32_t)((uint64_t)i * ntiles / (uint32_t)nb);
		const uint32_t t1 = (uint32_t)((uint64_t)(i + 1) * ntiles / (uint32_t)nb);
		g_gp_y0[i] = t0 * 8u;
		uint32_t y1 = t1 * 8u;
		if (y1 > eh) y1 = eh;
		g_gp_y1[i] = y1;
		g_gp_err[i] = NULL;
	}
	const uint32_t y0 = g_gp_y0[0], y1 = g_gp_y1[0];
	g_gp_gen++;
	pthread_cond_broadcast(&g_gp_start);
	pthread_mutex_unlock(&g_gp_mu);
	const char* main_err = GcnGatherMipStridedRows(tl, linear, mip, depth, src, dst, dst_pitch, dst_slice, y0, y1);
	pthread_mutex_lock(&g_gp_mu);
	g_gp_err[0] = main_err;
	if (--g_gp_remaining > 0)
		while (g_gp_remaining > 0) pthread_cond_wait(&g_gp_done, &g_gp_mu);
	for (int i = 0; i < nb; i++)
		if (g_gp_err[i]) { why = g_gp_err[i]; break; }
	pthread_mutex_unlock(&g_gp_mu);
	if (!why) return 0;
	if (err && errlen) snprintf(err, errlen, "%s", why);
	return 1;
}

// Parallel inverse of GatherParallel: split GcnScatterMipStrided by 8-row tile bands onto the same pool.
static int ScatterParallel(const GcnTiling* tl, uint32_t mip, uint32_t depth, const uint8_t* src,
                           uint32_t src_pitch_elems, size_t src_slice_bytes, uint8_t* dst, char* err,
                           size_t errlen) {
	const char* why = NULL;
	if (mip >= tl->levels || tl->bits % 8) {
		why = GcnScatterMipStridedRange(tl, mip, depth, src, src_pitch_elems, src_slice_bytes, dst, 0, ~(uint32_t)0);
		if (!why) return 0;
		if (err && errlen) snprintf(err, errlen, "%s", why);
		return 1;
	}
	uint32_t ew, eh, ed;
	GcnMipElems(tl, mip, depth, &ew, &eh, &ed);
	const uint64_t bytes = (uint64_t)ew * eh * ed * (tl->bits / 8);
	const uint32_t ntiles = (eh + 7u) / 8u;
	if (bytes < GP_MIN_BYTES || ntiles < 2) {
		why = GcnScatterMipStridedRange(tl, mip, depth, src, src_pitch_elems, src_slice_bytes, dst, 0, ~(uint32_t)0);
		if (!why) return 0;
		if (err && errlen) snprintf(err, errlen, "%s", why);
		return 1;
	}
	pthread_mutex_lock(&g_gp_mu);
	if (!g_gp_init) {
		g_gp_init = 1;
		int want = 8;
		const char* env = getenv("BCPS_GATHER_THREADS");
		if (env && atoi(env) > 0) want = atoi(env);
		const long nc = sysconf(_SC_NPROCESSORS_ONLN);
		if (nc > 0 && want > nc) want = (int)nc;
		if (want < 1) want = 1;
		if (want > GP_MAX) want = GP_MAX;
		g_gp_total = 1;
		for (int i = 1; i < want; i++) {
			if (pthread_create(&g_gp_th[i], NULL, GatherWorker, NULL)) break;
			g_gp_total++;
		}
	}
	const int nb = g_gp_total < (int)ntiles ? g_gp_total : (int)ntiles;
	if (nb <= 1) {
		pthread_mutex_unlock(&g_gp_mu);
		why = GcnScatterMipStridedRange(tl, mip, depth, src, src_pitch_elems, src_slice_bytes, dst, 0, ~(uint32_t)0);
		if (!why) return 0;
		if (err && errlen) snprintf(err, errlen, "%s", why);
		return 1;
	}
	g_gp_tl = tl;
	g_gp_scatter = 1;
	g_gp_linear = 0;
	g_gp_mip = mip;
	g_gp_depth = depth;
	g_gp_pitch = src_pitch_elems;
	g_gp_src = src;
	g_gp_dst = dst;
	g_gp_slice = src_slice_bytes;
	g_gp_nbands = nb;
	g_gp_next = 1;
	g_gp_remaining = nb;
	for (int i = 0; i < nb; i++) {
		const uint32_t t0 = (uint32_t)((uint64_t)i * ntiles / (uint32_t)nb);
		const uint32_t t1 = (uint32_t)((uint64_t)(i + 1) * ntiles / (uint32_t)nb);
		g_gp_y0[i] = t0 * 8u;
		uint32_t y1 = t1 * 8u;
		if (y1 > eh) y1 = eh;
		g_gp_y1[i] = y1;
		g_gp_err[i] = NULL;
	}
	const uint32_t y0 = g_gp_y0[0], y1 = g_gp_y1[0];
	g_gp_gen++;
	pthread_cond_broadcast(&g_gp_start);
	pthread_mutex_unlock(&g_gp_mu);
	const char* main_err = GcnScatterMipStridedRange(tl, mip, depth, src, src_pitch_elems, src_slice_bytes, dst, y0,
	                                                 y1);
	pthread_mutex_lock(&g_gp_mu);
	g_gp_err[0] = main_err;
	if (--g_gp_remaining > 0)
		while (g_gp_remaining > 0) pthread_cond_wait(&g_gp_done, &g_gp_mu);
	for (int i = 0; i < nb; i++)
		if (g_gp_err[i]) { why = g_gp_err[i]; break; }
	pthread_mutex_unlock(&g_gp_mu);
	if (!why) return 0;
	if (err && errlen) snprintf(err, errlen, "%s", why);
	return 1;
}

static bool GpRunBytes(int mode, uint8_t* dst, const uint8_t* src, size_t n, const uint8_t* pat, uint32_t bpe) {
	if (!n) return true;
	if (n > 0xfffffff0ull) {
		if (mode == 2) FlushCpuLocal(src, n);
		else if (mode == 3) RepeatPatternLocal(dst, n, pat, bpe);
		else if (mode == 6) { RepeatPatternNTLocal(dst, n, pat, bpe); _mm_sfence(); }
		else if (mode == 7) { CopyNTLocal(dst, src, n); _mm_sfence(); }
		else if (mode == 8) {
			const size_t sc = g_gp_scan_bytes < n ? (size_t)g_gp_scan_bytes : n;
			const bool ok = CopyBackCheckLocal(dst, src, n, pat, bpe, sc);
			_mm_sfence();
			return ok;
		} else memcpy(dst, src, n);
		return true;
	}
	pthread_mutex_lock(&g_gp_mu);
	if (!g_gp_init) {
		g_gp_init = 1;
		int want = 8;
		const char* env = getenv("BCPS_GATHER_THREADS");
		if (env && atoi(env) > 0) want = atoi(env);
		const long nc = sysconf(_SC_NPROCESSORS_ONLN);
		if (nc > 0 && want > nc) want = (int)nc;
		if (want < 1) want = 1;
		if (want > GP_MAX) want = GP_MAX;
		g_gp_total = 1;
		for (int i = 1; i < want; i++) {
			if (pthread_create(&g_gp_th[i], NULL, GatherWorker, NULL)) break;
			g_gp_total++;
		}
	}
	const int total = g_gp_total;
	if (total <= 1) {
		pthread_mutex_unlock(&g_gp_mu);
		if (mode == 2) FlushCpuLocal(src, n);
		else if (mode == 3) RepeatPatternLocal(dst, n, pat, bpe);
		else if (mode == 6) { RepeatPatternNTLocal(dst, n, pat, bpe); _mm_sfence(); }
		else if (mode == 7) { CopyNTLocal(dst, src, n); _mm_sfence(); }
		else if (mode == 8) {
			const size_t sc = g_gp_scan_bytes < n ? (size_t)g_gp_scan_bytes : n;
			const bool ok = CopyBackCheckLocal(dst, src, n, pat, bpe, sc);
			_mm_sfence();
			return ok;
		} else memcpy(dst, src, n);
		return true;
	}
	size_t chunk = (n + (size_t)total - 1) / (size_t)total;
	chunk = (chunk + 63u) & ~(size_t)63u;
	if (!chunk) chunk = n;
	const int nb = (int)((n + chunk - 1) / chunk);
	if (nb <= 1) {
		pthread_mutex_unlock(&g_gp_mu);
		if (mode == 2) FlushCpuLocal(src, n);
		else if (mode == 3) RepeatPatternLocal(dst, n, pat, bpe);
		else if (mode == 1) memcpy(dst, src, n);
		else if (mode == 6) { RepeatPatternNTLocal(dst, n, pat, bpe); _mm_sfence(); }
		else if (mode == 7) { CopyNTLocal(dst, src, n); _mm_sfence(); }
		else if (mode == 8) {
			const size_t sc = g_gp_scan_bytes < n ? (size_t)g_gp_scan_bytes : n;
			const bool ok = CopyBackCheckLocal(dst, src, n, pat, bpe, sc);
			_mm_sfence();
			return ok;
		} else memcpy(dst, src, n);
		return true;
	}
	g_gp_scatter = mode;
	g_gp_src = src;
	g_gp_dst = dst;
	g_gp_pat = pat;
	g_gp_pat_bpe = bpe;
	g_gp_nbands = nb;
	g_gp_next = 1;
	g_gp_remaining = nb;
	for (int i = 0; i < nb; i++) {
		const size_t a = (size_t)i * chunk;
		size_t b = a + chunk;
		if (b > n) b = n;
		g_gp_y0[i] = (uint32_t)a;
		g_gp_y1[i] = (uint32_t)b;
		g_gp_err[i] = NULL;
	}
	const uint32_t a0 = g_gp_y0[0], b0 = g_gp_y1[0];
	g_gp_gen++;
	pthread_cond_broadcast(&g_gp_start);
	pthread_mutex_unlock(&g_gp_mu);
	bool mode8_ok = true;
	if (mode == 2) FlushCpuLocal(src + a0, (size_t)(b0 - a0));
	else if (mode == 3) RepeatPatternLocal(dst + a0, (uint64_t)(b0 - a0), pat, bpe);
	else if (mode == 6) {
		RepeatPatternNTLocal(dst + a0, (uint64_t)(b0 - a0), pat, bpe);
		_mm_sfence();
	} else if (mode == 7) {
		CopyNTLocal(dst + a0, src + a0, (size_t)(b0 - a0));
		_mm_sfence();
	} else if (mode == 8) {
		const size_t scan_here = (uint64_t)a0 < g_gp_scan_bytes
		                             ? (size_t)(((uint64_t)b0 < g_gp_scan_bytes ? (uint64_t)b0 : g_gp_scan_bytes) - a0)
		                             : 0;
		mode8_ok = CopyBackCheckLocal(dst + a0, src + a0, (size_t)(b0 - a0), pat, bpe, scan_here);
		_mm_sfence();
	} else memcpy(dst + a0, src + a0, (size_t)(b0 - a0));
	pthread_mutex_lock(&g_gp_mu);
	g_gp_err[0] = mode8_ok ? NULL : "nonuniform";
	if (--g_gp_remaining > 0)
		while (g_gp_remaining > 0) pthread_cond_wait(&g_gp_done, &g_gp_mu);
	if (mode == 8) {
		for (int i = 0; i < nb; i++)
			if (g_gp_err[i]) mode8_ok = false;
	}
	pthread_mutex_unlock(&g_gp_mu);
	if (mode == 7) _mm_sfence();
	return mode8_ok;
}

static bool CopyBackCheckParallel(uint8_t* dst, const uint8_t* src, size_t n, const uint8_t* pat, uint32_t bpe,
                                  size_t scan) {
	if (!n) return true;
	if (scan > n) scan = n;
	if (n < 256u * 1024u) {
		const bool ok = CopyBackCheckLocal(dst, src, n, pat, bpe, scan);
		_mm_sfence();
		return ok;
	}
	g_gp_scan_bytes = scan;
	return GpRunBytes(8, dst, src, n, pat, bpe);
}

// PS4 pages can be mapped GPU-write-only: shadPS4 maps them PROT_READ for the CPU. Our CPU writeback must
// still reach the backing dmem, so temporarily lift the protection of just the non-writable pieces for the
// copy and restore the exact original permissions afterwards (the GPU thread is the only writer here).
typedef struct {
	struct {
		uint64_t start, len;
		int prot;
	} seg[32];
	int n;
} GuestWrite;

static void GuestWriteEnd(GuestWrite* gw) {
	if (g.env_write_sticky) {
		gw->n = 0;
		return;
	}
	for (int i = gw->n - 1; i >= 0; i--)
		(void)mprotect((void*)(uintptr_t)gw->seg[i].start, (size_t)gw->seg[i].len, gw->seg[i].prot);
	gw->n = 0;
}

// Parse /proc/self/maps once per frame (or when a range is not covered by the cached segments). This is
// only used to lift read-only protections around guest writeback; writable segments need no syscall at all.
static uint64_t g_maps_gen = 1;
static int MapsHex(const char* p, const char* end, uint64_t* out) {
	uint64_t v = 0;
	int n = 0;
	while (p < end) {
		const char c = *p++;
		unsigned d;
		if (c >= '0' && c <= '9') d = (unsigned)(c - '0');
		else if (c >= 'a' && c <= 'f') d = (unsigned)(c - 'a' + 10);
		else if (c >= 'A' && c <= 'F') d = (unsigned)(c - 'A' + 10);
		else break;
		v = (v << 4) | d;
		n++;
	}
	if (!n) return 0;
	*out = v;
	return 1;
}

// One mapping of our own address space, asked for by address (PROCMAP_QUERY on /proc/self/maps, Linux 6.11): the one that
// covers AT or the next one behind it. A game has ten thousand and more of them, and reading the whole list took 8 to 10 ms
// each time while it loaded. 1: found, 0: none behind AT, -1: this kernel cannot (the callers then read the list).
// BCPS_NATIVE_VMA_QUERY=0: always the list.
typedef struct { uint64_t lo, hi, off, ino; uint32_t major, minor; int prot; } Vma;
static uint64_t g_vma_n;
static int VmaFd(void) {
	static int fd = -2; // -2: not opened yet, -1: not to be had
	int        f = __atomic_load_n(&fd, __ATOMIC_ACQUIRE);
	if (f != -2) return f;
	static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
	pthread_mutex_lock(&mu);
	if ((f = fd) == -2) {
		const char* e = getenv("BCPS_NATIVE_VMA_QUERY");
		f = e && *e == '0' ? -1 : open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
		__atomic_store_n(&fd, f, __ATOMIC_RELEASE);
	}
	pthread_mutex_unlock(&mu);
	return f;
}
static int VmaNext(uint64_t at, Vma* v) {
	static bool no; // the kernel does not know the call
	struct {
		uint64_t size, flags, addr, start, end, vflags, page, off, ino;
		uint32_t major, minor, name_size, build_size;
		uint64_t name, build;
	} q = {.size = sizeof q, .flags = 0x10 /* covering or next */, .addr = at};
	const int fd = VmaFd();
	if (fd < 0 || __atomic_load_n(&no, __ATOMIC_RELAXED)) return -1;
	__atomic_fetch_add(&g_vma_n, 1, __ATOMIC_RELAXED);
	while (ioctl(fd, _IOC(_IOC_READ | _IOC_WRITE, 'f', 17, sizeof q), &q)) {
		if (errno == EINTR || errno == EAGAIN) continue;
		if (errno == ENOENT) return 0;
		if (!__atomic_exchange_n(&no, true, __ATOMIC_RELAXED)) fprintf(stderr, "NATIVE-VMA query: %s, the list is read instead\n", strerror(errno));
		return -1;
	}
	*v = (Vma){q.start, q.end, q.off, q.ino, q.major, q.minor, (q.vflags & 1 ? PROT_READ : 0) | (q.vflags & 2 ? PROT_WRITE : 0) | (q.vflags & 4 ? PROT_EXEC : 0)};
	return 1;
}
static bool VmaCan(void) { // asked once: a question to the kernel before every other one doubled their cost
	static bool can;
	Vma v;
	return __atomic_load_n(&can, __ATOMIC_RELAXED) || (VmaNext(0, &v) >= 0 && (__atomic_store_n(&can, true, __ATOMIC_RELAXED), true));
}

static int MapsLoad(void) {
	g_maps_gen++;
	g.maps.valid = false;
	g.maps.overflow = false;
	g.maps.n = 0;
	const int fd = open("/proc/self/maps", O_RDONLY);
	if (fd < 0) return -1;
	static char* buf;
	static size_t cap;
	if (!buf) {
		cap = 1u << 20;
		buf = (char*)malloc(cap);
		if (!buf) {
			close(fd);
			return -1;
		}
	}
	size_t len = 0;
	for (;;) {
		if (len == cap) {
			size_t ncap = cap * 2;
			char* nb = (char*)realloc(buf, ncap);
			if (!nb) break;
			buf = nb;
			cap = ncap;
		}
		const ssize_t r = read(fd, buf + len, cap - len);
		if (r <= 0) break;
		len += (size_t)r;
	}
	close(fd);
	size_t pos = 0;
	while (pos < len) {
		size_t eol = pos;
		while (eol < len && buf[eol] != '\n') eol++;
		const char* p = buf + pos;
		const char* end = buf + eol;
		pos = eol < len ? eol + 1 : len;
		const char* dash = p;
		while (dash < end && *dash != '-') dash++;
		if (dash >= end) continue;
		uint64_t s = 0, e = 0;
		if (!MapsHex(p, dash, &s)) continue;
		const char* sp = dash + 1;
		while (sp < end && *sp != ' ') sp++;
		if (!MapsHex(dash + 1, sp, &e)) continue;
		while (sp < end && *sp == ' ') sp++;
		if (sp + 3 > end) continue;
		if (g.maps.n == (int)(sizeof(g.maps.seg) / sizeof(g.maps.seg[0]))) {
			g.maps.overflow = true;
			break;
		}
		int prot = 0;
		if (sp[0] == 'r') prot |= PROT_READ;
		if (sp[1] == 'w') prot |= PROT_WRITE;
		if (sp[2] == 'x') prot |= PROT_EXEC;
		g.maps.seg[g.maps.n].start = s;
		g.maps.seg[g.maps.n].end = e;
		g.maps.seg[g.maps.n].prot = prot;
		g.maps.n++;
	}
	g.maps.valid = true;
	return 0;
}

// Slow path: re-read the maps for this write and lift every non-writable overlapping segment.
static int GuestWriteBeginSlow(uint64_t lo, uint64_t hi, GuestWrite* gw) {
	gw->n = 0;
	FILE* f = fopen("/proc/self/maps", "r");
	if (!f) return -1;
	char line[512];
	int rc = 0;
	while (fgets(line, sizeof(line), f)) {
		uint64_t s = 0, e = 0;
		char perms[8] = {0};
		if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s", &s, &e, perms) != 3) continue;
		if (e <= lo) continue;
		if (s >= hi) break;
		int prot = 0;
		if (perms[0] == 'r') prot |= PROT_READ;
		if (perms[1] == 'w') prot |= PROT_WRITE;
		if (perms[2] == 'x') prot |= PROT_EXEC;
		if (prot & PROT_WRITE) continue;
		const uint64_t a = s > lo ? s : lo;
		const uint64_t b = e < hi ? e : hi;
		if (b <= a) continue;
		if (gw->n == (int)(sizeof(gw->seg) / sizeof(gw->seg[0]))) {
			rc = -1;
			break;
		}
		if (mprotect((void*)(uintptr_t)a, (size_t)(b - a), prot | PROT_WRITE)) {
			rc = -1;
			break;
		}
		gw->seg[gw->n].start = a;
		gw->seg[gw->n].len = b - a;
		gw->seg[gw->n].prot = prot;
		gw->n++;
	}
	fclose(f);
	if (rc) {
		GuestWriteEnd(gw);
		return -1;
	}
	return 0;
}

static _Thread_local struct {
	uint64_t gen, lo, hi;
} g_gwb_cache;
// The same by asking for the mappings of the range alone. Remembers the last few spans found writable.
static _Thread_local struct {
	uint64_t gen, lo[8], hi[8];
	unsigned at;
} g_gwb_span;
static int GuestWriteBeginVma(uint64_t lo, uint64_t hi, GuestWrite* gw) {
	if (g_gwb_span.gen != g_maps_gen) memset(&g_gwb_span, 0, sizeof g_gwb_span), g_gwb_span.gen = g_maps_gen;
	for (int i = 0; i < 8; i++)
		if (lo >= g_gwb_span.lo[i] && hi <= g_gwb_span.hi[i]) return 0;
	uint64_t from = 0, to = 0;
	bool     whole = true;
	for (uint64_t at = lo; at < hi;) {
		Vma       v;
		const int k = VmaNext(at, &v);
		if (k < 0) {
			GuestWriteEnd(gw);
			return 1;
		}
		if (!k || v.lo >= hi) {
			whole = false;
			break;
		}
		if (v.lo > at) whole = false;
		const uint64_t a = v.lo > lo ? v.lo : lo, b = v.hi < hi ? v.hi : hi;
		const bool     w = v.prot & PROT_WRITE;
		if (!w) {
			const bool back = !g.env_write_sticky; // to be put back afterwards
			if ((back && gw->n == (int)(sizeof(gw->seg) / sizeof(gw->seg[0]))) || mprotect((void*)(uintptr_t)a, (size_t)(b - a), v.prot | PROT_WRITE)) {
				GuestWriteEnd(gw);
				return -1;
			}
			if (back) gw->seg[gw->n].start = a, gw->seg[gw->n].len = b - a, gw->seg[gw->n].prot = v.prot, gw->n++;
		}
		if (!to) from = w ? v.lo : a;
		to = w ? v.hi : b;
		at = v.hi;
	}
	if (whole && (g.env_write_sticky || !gw->n)) {
		const unsigned i = g_gwb_span.at++ % 8;
		g_gwb_span.lo[i] = from, g_gwb_span.hi[i] = to;
	}
	return 0;
}
static int GuestWriteBeginImpl(uint64_t addr, uint64_t size, GuestWrite* gw) {
	gw->n = 0;
	if (!size || !addr) return 0;
	const uint64_t lo = addr & ~(uint64_t)0xfff;
	const uint64_t hi = (addr + size + 0xfff) & ~(uint64_t)0xfff;
	if (hi < lo) return -1;
	const int asked = GuestWriteBeginVma(lo, hi, gw);
	if (asked <= 0) return asked;
	if (g_gwb_cache.gen == g_maps_gen && lo >= g_gwb_cache.lo && hi <= g_gwb_cache.hi) return 0;
	for (int attempt = 0; attempt < 2; attempt++) {
		if (!g.maps.valid && MapsLoad()) return GuestWriteBeginSlow(lo, hi, gw);
		if (g.maps.overflow) return GuestWriteBeginSlow(lo, hi, gw);
		gw->n = 0;
		uint64_t covered = lo;
		int rc = 0;
		int ml = 0, mr = g.maps.n;
		while (ml < mr) {
			const int mid = (ml + mr) >> 1;
			if (g.maps.seg[mid].end <= lo) ml = mid + 1;
			else mr = mid;
		}
		for (int i = ml; i < g.maps.n; i++) {
			const uint64_t s = g.maps.seg[i].start, e = g.maps.seg[i].end;
			if (s >= hi) break;
			if (s > covered) break;
			if (e > covered) covered = e;
			if (g.maps.seg[i].prot & PROT_WRITE) continue;
			const uint64_t a = s > lo ? s : lo;
			const uint64_t b = e < hi ? e : hi;
			if (b <= a) continue;
			if (gw->n == (int)(sizeof(gw->seg) / sizeof(gw->seg[0]))) {
				rc = -1;
				break;
			}
			if (mprotect((void*)(uintptr_t)a, (size_t)(b - a), g.maps.seg[i].prot | PROT_WRITE)) {
				rc = -1;
				break;
			}
			gw->seg[gw->n].start = a;
			gw->seg[gw->n].len = b - a;
			gw->seg[gw->n].prot = g.maps.seg[i].prot;
			gw->n++;
			if (g.env_write_sticky) g.maps.seg[i].prot |= PROT_WRITE;
		}
		if (rc) {
			GuestWriteEnd(gw);
			return -1;
		}
		if (covered >= hi) {
			if (g.env_write_sticky && !gw->n) {
				// Remember the writable span this range fell in: copy-shader row batches issue thousands of
				// small write ranges per frame, mostly consecutive rows of already-writable guest segments.
				uint64_t span_lo = lo, span_hi = covered;
				for (int k = ml; k < g.maps.n; k++) {
					if (g.maps.seg[k].start < span_lo) span_lo = g.maps.seg[k].start;
					else break;
				}
				for (int k = ml; k < g.maps.n; k++) {
					if (g.maps.seg[k].end > span_hi && g.maps.seg[k].start <= span_hi) span_hi = g.maps.seg[k].end;
					else if (g.maps.seg[k].start > span_hi) break;
				}
				if (g.maps.n) {
					const bool span_ok = span_lo < hi && span_hi >= hi;
					if (span_ok) {
						g_gwb_cache.gen = g_maps_gen;
						g_gwb_cache.lo = span_lo;
						g_gwb_cache.hi = span_hi;
					}
				}
			}
			return 0;
		}
		// A new mapping appeared after the cache snapshot; refresh once and retry.
		GuestWriteEnd(gw);
		if (attempt == 0) {
			if (MapsLoad()) return GuestWriteBeginSlow(lo, hi, gw);
			continue;
		}
		return GuestWriteBeginSlow(lo, hi, gw);
	}
	return -1;
}

static uint64_t g_prefault_pages;
// Value-preserving write to each page of [addr,addr+size) on the calling (GPU hook) thread. If shadPS4 has
// re-protected a page for its write tracking, its SIGSEGV handler runs here with assume_locks, invalidates its
// caches and unprotects; otherwise worker threads would fault later and deadlock on the locks we hold.
static void GuestPrefaultWrite(uint64_t addr, uint64_t size) {
	if (!addr || !size) return;
	const uint64_t end = addr + size;
	if (end < addr) return;
	uint64_t a = addr;
	while (a < end) {
		(void)__atomic_fetch_or((uint8_t*)(uintptr_t)a, 0, __ATOMIC_RELAXED);
		g_prefault_pages++;
		a = (a & ~(uint64_t)0xfff) + 0x1000;
	}
}

// All CPU-side guest writes go through here, so every one is prefaulted before workers touch the pages.
// g.maps is shared with the CP thread in the two-thread mode (bcps_native_host_*). The prefault stays outside the
// lock: it may enter shadPS4's fault handler.
static pthread_mutex_t g_maps_mu = PTHREAD_MUTEX_INITIALIZER;
static int GuestWriteBegin(uint64_t addr, uint64_t size, GuestWrite* gw) {
	TexGuestWrite(addr, size);
	pthread_mutex_lock(&g_maps_mu);
	const int r = GuestWriteBeginImpl(addr, size, gw);
	pthread_mutex_unlock(&g_maps_mu);
	if (!r) GuestPrefaultWrite(addr, size);
	return r;
}

// ---- BCPS_NATIVE_DMEM_IMPORT: guest memory as imported udmabuf dma-bufs --------------------------------------
// shadPS4 backs PS4 direct memory with the memfd "BackingDmem". udmabuf pins slices of it (64 MiB chunks) and
// amdgpu imports each as a normal BO, so a CS no longer walks userptr pages. Off by default.
#ifndef UDMABUF_CREATE
struct udmabuf_create {
	uint32_t memfd;
	uint32_t flags;
	uint64_t offset;
	uint64_t size;
};
#define UDMABUF_FLAGS_CLOEXEC 0x01
#define UDMABUF_CREATE _IOW('u', 0x42, struct udmabuf_create)
#endif
#define DM_CHUNK (64ull << 20)
#define DM_MAX_CHUNKS 1024
typedef struct {
	uint64_t start, end, off;
} DmMapEnt;
static int g_dmem_env;
static struct {
	int      state; // 0 untried, 1 on, -1 disabled
	int      memfd, udfd;
	uint64_t fsize;
	uint32_t handle[DM_MAX_CHUNKS]; // 0 = not created
	uint8_t  cstate[DM_MAX_CHUNKS], cused[DM_MAX_CHUNKS]; // DmChunkGet; something of it has been mapped
	uint8_t  seen[DM_MAX_CHUNKS]; // the whole of it lies at DMV_VA for the GPU to read (DmView)
	DmMapEnt* maps;
	int      nmaps, capmaps;
	uint64_t gen; // bumped on every reload of the memfd mapping table
	bool     stale;
	uint64_t n_map, n_fb;
	int      nchunks;
} g_dm;

static void DmDisable(const char* why) {
	fprintf(stderr, "NATIVE-DMEM disabled: %s\n", why);
	if (g_dm.udfd > 0) close(g_dm.udfd);
	g_dm.udfd = 0;
	g_dm.state = -1;
}

static void ChunksStart(void);
static void ChunksStop(void);
static bool DmInit(void) {
	if (g_dm.state) return g_dm.state > 0;
	g_dm.memfd = -1;
	DIR* d = opendir("/proc/self/fd");
	if (!d) {
		DmDisable("cannot open /proc/self/fd");
		return false;
	}
	struct dirent* de;
	while ((de = readdir(d))) {
		if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
		char path[64], tgt[256];
		snprintf(path, sizeof(path), "/proc/self/fd/%s", de->d_name);
		const ssize_t n = readlink(path, tgt, sizeof(tgt) - 1);
		if (n <= 0) continue;
		tgt[n] = 0;
		if (strncmp(tgt, "/memfd:BackingDmem", 18) == 0) {
			g_dm.memfd = atoi(de->d_name);
			break;
		}
	}
	closedir(d);
	if (g_dm.memfd < 0) {
		DmDisable("BackingDmem memfd not found");
		return false;
	}
	struct stat st;
	if (fstat(g_dm.memfd, &st) || st.st_size <= 0) {
		DmDisable("fstat BackingDmem failed");
		return false;
	}
	g_dm.fsize = (uint64_t)st.st_size;
	if (g_dm.fsize > (uint64_t)DM_MAX_CHUNKS * DM_CHUNK) g_dm.fsize = (uint64_t)DM_MAX_CHUNKS * DM_CHUNK;
	g_dm.udfd = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
	if (g_dm.udfd < 0) {
		g_dm.udfd = 0;
		DmDisable("open /dev/udmabuf failed");
		return false;
	}
	g_dm.state = 1;
	g_dm.stale = true;
	ChunksStart();
	return true;
}

static void DmShutdown(void) {
	ChunksStop();
	for (int i = 0; i < DM_MAX_CHUNKS; i++) {
		if (g_dm.handle[i] && g.fd >= 0) {
			struct drm_gem_close cl = {0};
			cl.handle = g_dm.handle[i];
			(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
		}
	}
	if (g_dm.udfd > 0) close(g_dm.udfd);
	free(g_dm.maps);
	memset(&g_dm, 0, sizeof(g_dm));
}

// Re-read the memfd mappings of /proc/self/maps (VA order; adjacent VMAs contiguous in the file are merged).
static void DmReload(void) {
	g_dm.gen++;
	g_dm.stale = false;
	g_dm.nmaps = 0;
	if (VmaCan()) return; // DmPieces asks for what it needs
	FILE* f = fopen("/proc/self/maps", "r");
	if (!f) return;
	char line[640];
	while (fgets(line, sizeof(line), f)) {
		if (!strstr(line, "/memfd:BackingDmem")) continue;
		uint64_t s = 0, e = 0, off = 0;
		char perms[8] = {0};
		if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %" SCNx64, &s, &e, perms, &off) != 4) continue;
		if (g_dm.nmaps && g_dm.maps[g_dm.nmaps - 1].end == s &&
		    g_dm.maps[g_dm.nmaps - 1].off + (s - g_dm.maps[g_dm.nmaps - 1].start) == off) {
			g_dm.maps[g_dm.nmaps - 1].end = e;
			continue;
		}
		if (g_dm.nmaps == g_dm.capmaps) {
			const int nc = g_dm.capmaps ? g_dm.capmaps * 2 : 256;
			DmMapEnt* nm = (DmMapEnt*)realloc(g_dm.maps, (size_t)nc * sizeof(DmMapEnt));
			if (!nm) break;
			g_dm.maps = nm;
			g_dm.capmaps = nc;
		}
		g_dm.maps[g_dm.nmaps].start = s;
		g_dm.maps[g_dm.nmaps].end = e;
		g_dm.maps[g_dm.nmaps].off = off;
		g_dm.nmaps++;
	}
	fclose(f);
}

static void DmFresh(void) {
	if (g_dm.stale) DmReload();
}

// Every chunk also lies as a whole, for reading only, at an address of its own: one mapping for 64 MB that holds however the game moves its
// addresses about. What the GPU copies out of the game's memory for us reads it there and needs no megabyte blocks (g.map_cache), of
// which there are only so many. BCPS_NATIVE_DMEM_VIEW=0: no.
#define DMV_VA (P4G_OWN_VA + 0xA000000000ull) // 64 GB
static void DmViewMake(uint64_t k, uint32_t h, uint64_t len) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_DMEM_VIEW") && *getenv("BCPS_NATIVE_DMEM_VIEW") == '0');
	if (!on) return;
	struct drm_amdgpu_gem_va v = {0};
	v.handle = h, v.operation = AMDGPU_VA_OP_MAP, v.va_address = DMV_VA + k * DM_CHUNK, v.map_size = len, v.flags = AMDGPU_VM_PAGE_READABLE;
	const double t0 = NowUs();
	const int r = VaIoctl(&v);
	SlowNote("view", (uint32_t)k, NowUs() - t0);
	if (NowUs() - t0 > 5e3) fprintf(stderr, "NATIVE-DMEM chunk %" PRIu64 ": its view took %.1f ms\n", k, (NowUs() - t0) / 1e3);
	if (r) fprintf(stderr, "NATIVE-DMEM chunk %" PRIu64 " has no view: %s\n", k, strerror(-r));
	else g_dm.seen[k] = 1;
}
// The pages of a chunk are pinned, and the kernel does not know that when it wants to join up free memory (kcompactd, woken by every file
// the game reads and every large texture): it takes 65000 of them in hand each half second, unmaps them, finds that they cannot move and
// maps them again, each time with an interrupt on all processors: a sixth of everybody's time, for seconds on end. It passes over pages
// of 2 MB. So a chunk's memory is filled in as those before it is pinned; what the game has begun to use already is joined where that
// works. The GPU then also finds 2 MB with one entry of its page table. BCPS_NATIVE_DMEM_HUGE=0: as the kernel hands it out, 4 KB.
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
static void DmHuge(uint64_t start, uint64_t len) {
	static int on = -1;
	const uint64_t H = 2ull << 20;
	if (on < 0) on = !(getenv("BCPS_NATIVE_DMEM_HUGE") && *getenv("BCPS_NATIVE_DMEM_HUGE") == '0');
	if (!on || len < H) return;
	uint8_t* const r = (uint8_t*)mmap(NULL, len + H, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (r == MAP_FAILED) return;
	uint8_t* const at = (uint8_t*)(((uintptr_t)r + H - 1) & ~(uintptr_t)(H - 1));
	if (mmap(at, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, g_dm.memfd, (off_t)start) != MAP_FAILED) {
		(void)madvise(at, len, MADV_HUGEPAGE);
		for (uint64_t o = 0; o + H <= len; o += H) {
			const off_t d = lseek(g_dm.memfd, (off_t)(start + o), SEEK_DATA); // nobody reads or writes through this descriptor
			const bool  begun = d >= 0 && d < (off_t)(start + o + H);
			(void)madvise(at + o, H, begun ? MADV_COLLAPSE : MADV_POPULATE_WRITE);
		}
	}
	(void)munmap(r, len + H);
}
static uint32_t DmChunkMake(uint64_t k) { // by the one thread that has taken it (DmChunk)
	const uint64_t start = k * DM_CHUNK;
	uint64_t len = g_dm.fsize - start;
	if (len > DM_CHUNK) len = DM_CHUNK;
	len &= ~(uint64_t)0xfff;
	struct udmabuf_create c = {0};
	c.memfd = (uint32_t)g_dm.memfd;
	c.flags = UDMABUF_FLAGS_CLOEXEC;
	c.offset = start;
	c.size = len;
	const double t0 = NowUs();
	DmHuge(start, len);
	const int dfd = len ? ioctl(g_dm.udfd, UDMABUF_CREATE, &c) : -1;
	SlowNote("chunk", (uint32_t)k, NowUs() - t0);
	if (dfd < 0) {
		fprintf(stderr, "NATIVE-DMEM chunk %" PRIu64 " udmabuf create failed: %s\n", k, strerror(errno));
		return 0;
	}
	struct drm_prime_handle ph = {0};
	ph.fd = dfd;
	const int r = Ioctl(g.fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph);
	close(dfd);
	if (r || !ph.handle) {
		fprintf(stderr, "NATIVE-DMEM chunk %" PRIu64 " import failed: %s\n", k, strerror(-r));
		return 0;
	}
	__atomic_fetch_add(&g_dm.nchunks, 1, __ATOMIC_RELAXED);
	DmViewMake(k, ph.handle, len);
	return ph.handle;
}
// The kernel fills in, pins and lists the 16384 pages of a chunk: 25 to 40 ms, in the middle of the frame that is the first to touch it
// (a game that streams its world does so every few seconds). So a thread of its own looks which chunks the game has begun to fill and
// makes them beforehand. STATE: 0 not made, 1 being made, 2 there, 3 cannot be made. BCPS_NATIVE_CHUNKS_AHEAD=0: only when needed.
static uint32_t DmChunkGet(uint64_t k) {
	if (k >= DM_MAX_CHUNKS) return 0;
	for (;;) {
		uint8_t s = __atomic_load_n(&g_dm.cstate[k], __ATOMIC_ACQUIRE);
		if (s == 2) return g_dm.handle[k];
		if (s == 3) return 0;
		if (!s && __atomic_compare_exchange_n(&g_dm.cstate[k], &s, 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) break;
		usleep(50); // nearly there
	}
	g_dm.handle[k] = DmChunkMake(k);
	__atomic_store_n(&g_dm.cstate[k], g_dm.handle[k] ? 2 : 3, __ATOMIC_RELEASE);
	return g_dm.handle[k];
}
static uint32_t DmChunk(uint64_t k) {
	if (k < DM_MAX_CHUNKS && !__atomic_load_n(&g_dm.cused[k], __ATOMIC_RELAXED)) __atomic_store_n(&g_dm.cused[k], 1, __ATOMIC_RELAXED);
	return DmChunkGet(k);
}
static struct {
	pthread_t th;
	bool      on;
	uint32_t  stop, n;
} g_chunks;
static bool MemRoom(uint64_t bytes);
// Large buffers made beforehand by the same thread: the kernel clears the pages of 32 MB in 7 to 17 ms, and a scene that brings in its
// textures asked for one after the other in the middle of its frames. Slabs (CacheAllocBo) and two of each of the sizes asked for last;
// a scene of Until Dawn takes 128 MB of slabs at once. STATE: 0 none, 1 ready, 2 in the hands of the thread. BCPS_NATIVE_SPARES=0: none.
#define SPARE_WANTS 6 // sizes remembered besides the slab's: the textures a game streams come in a few
#define SPARES_SLAB 16
#define SPARES (SPARES_SLAB + 2 * SPARE_WANTS)
#define SPARES_FEW 8 // so many slabs while memory is not plentiful
static struct { uint64_t size, flags; void* cpu; uint32_t handle, state; bool listed; } g_spare[SPARES]; // LISTED: not of our address space alone, see SpareMake
static struct { uint64_t size, flags, last; } g_spare_want[1 + SPARE_WANTS]; // written by who asks, read by the thread: a torn pair costs one useless buffer
static uint64_t g_spare_hit, g_spare_miss, g_spare_drop, g_spare_made;
#define SPARE_SLAB (8ull << 20) // IMG_SLAB_SIZE
#define SPARE_LEAST (1ull << 20)
#define SPARE_MOST (32ull << 20)        // a 4096x4096 texture with all levels is 22 MB
#define SPARE_BIG_BYTES (128ull << 20) // so much lies ready besides the slabs
// BCPS_NATIVE_SPARE_STEPS=0: as before (up to 16 MB, no steps of size).
static bool SpareSteps(void) {
	static int on = -1;
	if (on < 0) on = !getenv("BCPS_NATIVE_SPARE_STEPS") || *getenv("BCPS_NATIVE_SPARE_STEPS") != '0';
	return on;
}
static bool SpareTake(uint64_t size, uint64_t flags, uint32_t* handle, void** cpu, bool* listed) {
	if (size < SPARE_LEAST) return false;
	static uint64_t asked;
	int             w = 0;
	if (size != SPARE_SLAB) {
		for (w = 1; w <= SPARE_WANTS && (g_spare_want[w].size != size || g_spare_want[w].flags != flags); w++) {}
		if (w > SPARE_WANTS) { // in the place of the one not asked for longest
			w = 1;
			for (int k = 2; k <= SPARE_WANTS; k++)
				if (g_spare_want[k].last < g_spare_want[w].last) w = k;
		}
	}
	g_spare_want[w].last = ++asked;
	__atomic_store_n(&g_spare_want[w].flags, flags, __ATOMIC_RELAXED), __atomic_store_n(&g_spare_want[w].size, size, __ATOMIC_RELEASE);
	for (int i = 0; i < SPARES; i++) {
		uint32_t one = 1;
		if (__atomic_load_n(&g_spare[i].state, __ATOMIC_ACQUIRE) != 1 || g_spare[i].size != size || g_spare[i].flags != flags) continue;
		if (!__atomic_compare_exchange_n(&g_spare[i].state, &one, 2, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
		if (g_spare[i].size != size || g_spare[i].flags != flags) { // the thread was quicker with another one
			__atomic_store_n(&g_spare[i].state, 1, __ATOMIC_RELEASE);
			continue;
		}
		*handle = g_spare[i].handle, *cpu = g_spare[i].cpu, *listed = g_spare[i].listed;
		__atomic_store_n(&g_spare[i].state, 0, __ATOMIC_RELEASE);
		g_spare_hit++;
		return true;
	}
	g_spare_miss++;
	return false;
}
static void SpareDrop(int i) {
	uint32_t one = 1;
	if (!__atomic_compare_exchange_n(&g_spare[i].state, &one, 2, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return;
	struct drm_gem_close cl = {0};
	g_spare_drop++;
	cl.handle = g_spare[i].handle;
	munmap(g_spare[i].cpu, g_spare[i].size);
	(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
	__atomic_store_n(&g_spare[i].state, 0, __ATOMIC_RELEASE);
}
// Has the kernel twice the whole pieces of memory a buffer of SIZE asks for first (up to 4 MB each)?
static bool WholePieces(uint64_t size) {
	FILE* f = fopen("/proc/buddyinfo", "re");
	if (!f) return true;
	int want = 0;
	while (want < 10 && (8192ull << want) <= size) want++;
	const uint64_t need = 2 * ((size + (4096ull << want) - 1) / (4096ull << want));
	uint64_t       have = 0;
	char           l[512];
	while (fgets(l, sizeof(l), f)) {
		const char* p = strstr(l, "Normal");
		if (!p) continue;
		p += 6;
		for (int k = 0; k <= 10; k++) {
			char*               e;
			const unsigned long n = strtoul(p, &e, 10);
			if (e == p) break;
			p = e;
			if (k >= want) have += (uint64_t)n << (k - want);
		}
	}
	fclose(f);
	return have >= need;
}
// A buffer of our address space alone is made under the lock every submission needs. When memory lies in small pieces the kernel first moves
// pages about to get whole ones, half a second at a time (Horizon after ten minutes), and the frame stood still. So the whole pieces are
// looked for without that lock: with a buffer of the common kind, given back at once. If they are not there even then, a common one it is:
// it is named in the submissions that use it, which costs them a fraction of a microsecond. BCPS_NATIVE_SPARE_CARE=0: as before.
static uint64_t g_spare_common;
static bool SpareMake(union drm_amdgpu_gem_create* c, bool* listed) {
	static int care = -1;
	if (care < 0) care = !getenv("BCPS_NATIVE_SPARE_CARE") || *getenv("BCPS_NATIVE_SPARE_CARE") != '0';
	const uint64_t size = c->in.bo_size;
	if (!care || !(c->in.domain_flags & AMDGPU_GEM_CREATE_VM_ALWAYS_VALID) || WholePieces(size)) return !Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_CREATE, c);
	union drm_amdgpu_gem_create q = *c;
	q.in.domain_flags = (q.in.domain_flags & ~(uint64_t)AMDGPU_GEM_CREATE_VM_ALWAYS_VALID) | AMDGPU_GEM_CREATE_EXPLICIT_SYNC;
	static double not_before; // moving pages about did not help: it is not tried again for a while
	if (NowUs() >= not_before) {
		union drm_amdgpu_gem_create t = q;
		if (Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &t)) return false;
		struct drm_gem_close cl = {0};
		cl.handle = t.out.handle;
		(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
		if (WholePieces(size)) return !Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_CREATE, c);
		not_before = NowUs() + 3e6;
	}
	*c = q;
	*listed = true;
	g_spare_common++;
	return !Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_CREATE, c);
}
// LITTLE, PLENTY: 0 no, 1 enough to keep what is there, 2 enough to make more. With one limit for both, a game at that limit got
// the buffers made and dropped again thirty times a second, and the system swapped for them (Horizon's open world).
static void SparesFill(int little, int plenty) {
	static int on = -1;
	if (on < 0) on = !getenv("BCPS_NATIVE_SPARES") || *getenv("BCPS_NATIVE_SPARES") != '0';
	uint64_t big = 0;
	for (int i = SPARES_SLAB; i < SPARES; i++)
		if (__atomic_load_n(&g_spare[i].state, __ATOMIC_ACQUIRE) == 1) big += g_spare[i].size;
	for (int i = 0; on && i < SPARES; i++) {
		const int      w = i < SPARES_SLAB ? 0 : 1 + (i - SPARES_SLAB) / 2;
		const uint64_t size = __atomic_load_n(&g_spare_want[w].size, __ATOMIC_ACQUIRE), flags = __atomic_load_n(&g_spare_want[w].flags, __ATOMIC_RELAXED);
		const int      room = i >= SPARES_FEW && i < SPARES_SLAB ? plenty : little;
		const bool     here = __atomic_load_n(&g_spare[i].state, __ATOMIC_ACQUIRE) == 1;
		if (here && (!room || g_spare[i].size != size || g_spare[i].flags != flags)) SpareDrop(i);
		if (i >= SPARES_SLAB && SpareSteps() && big + size > SPARE_BIG_BYTES) continue;
		if (!size || room < 2 || size > (SpareSteps() ? SPARE_MOST : 16ull << 20) || __atomic_load_n(&g_spare[i].state, __ATOMIC_ACQUIRE)) continue;
		union drm_amdgpu_gem_create c = {0};
		c.in.bo_size = size, c.in.alignment = 64 * KIB, c.in.domains = AMDGPU_GEM_DOMAIN_GTT, c.in.domain_flags = flags;
		usleep(500); // a submission may be waiting for the same lock
		bool listed = false;
		if (!SpareMake(&c, &listed)) return;
		const uint32_t            h = c.out.handle;
		union drm_amdgpu_gem_mmap m = {0};
		m.in.handle = h;
		void* p = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m) ? MAP_FAILED : mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, g.fd, (off_t)m.out.addr_ptr);
		if (p == MAP_FAILED) {
			struct drm_gem_close cl = {0};
			cl.handle = h;
			(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
			return;
		}
		if (i >= SPARES_SLAB) big += size;
		g_spare[i].size = size, g_spare[i].flags = flags, g_spare[i].cpu = p, g_spare[i].handle = h, g_spare[i].listed = listed;
		if (!(g_spare_made++ % 256)) fprintf(stderr, "NATIVE-SPARE made %llu (%llu of the common kind: memory lies in small pieces), taken %llu, dropped %llu, not there %llu\n", (unsigned long long)g_spare_made, (unsigned long long)g_spare_common, (unsigned long long)g_spare_hit, (unsigned long long)g_spare_drop, (unsigned long long)g_spare_miss);
		__atomic_store_n(&g_spare[i].state, 1, __ATOMIC_RELEASE);
	}
}
#define DM_AHEAD (DM_CHUNK / 8) // so much of it has to be in use: what is made is held for good. With plenty of memory free any use will do
static void* ChunksMain(void* arg) {
	(void)arg;
	pthread_setname_np(pthread_self(), "BCPS:Chunks");
	while (!__atomic_load_n(&g_chunks.stop, __ATOMIC_ACQUIRE)) {
		usleep(30000);
		const bool     room = MemRoom(DM_CHUNK * 2);
		const uint64_t least = MemRoom(1536ull << 20) ? 4096 : DM_AHEAD;
		SparesFill(MemRoom(64ull << 20) + MemRoom(320ull << 20), MemRoom(1ull << 30) + MemRoom(1408ull << 20));
		for (uint64_t k = 0; k * DM_CHUNK < g_dm.fsize && !__atomic_load_n(&g_chunks.stop, __ATOMIC_ACQUIRE); k++) {
			if (__atomic_load_n(&g_dm.cstate[k], __ATOMIC_ACQUIRE)) continue;
			const off_t end = (off_t)((k + 1) * DM_CHUNK < g_dm.fsize ? (k + 1) * DM_CHUNK : g_dm.fsize);
			uint64_t    used = 0;
			for (off_t at = (off_t)(k * DM_CHUNK); at < end && used < least;) { // nobody reads or writes through this descriptor
				const off_t a = lseek(g_dm.memfd, at, SEEK_DATA);
				if (a < 0 || a >= end) break;
				const off_t b = lseek(g_dm.memfd, a, SEEK_HOLE);
				if (b <= a) break;
				used += (uint64_t)((b < end ? b : end) - a), at = b;
			}
			// A game that fills its memory from one end on lets the GPU itself write the first bytes of the next chunk (Horizon).
			// Others fill it from the top downwards (God of War): so the neighbours on both sides of a used one.
			const bool next = room && ((k && __atomic_load_n(&g_dm.cused[k - 1], __ATOMIC_RELAXED)) || (k + 1 < DM_MAX_CHUNKS && __atomic_load_n(&g_dm.cused[k + 1], __ATOMIC_RELAXED)));
			if (used < least && !next) continue;
			(void)DmChunkGet(k), g_chunks.n++;
			usleep(3000); // the frame goes first
		}
	}
	return NULL;
}
static void ChunksStart(void) {
	const char* const e = getenv("BCPS_NATIVE_CHUNKS_AHEAD");
	if (g_chunks.on || (e && *e == '0')) return;
	g_chunks.stop = 0;
	g_chunks.on = !pthread_create(&g_chunks.th, NULL, ChunksMain, NULL);
}
static void ChunksStop(void) {
	if (!g_chunks.on) return;
	__atomic_store_n(&g_chunks.stop, 1, __ATOMIC_RELEASE);
	pthread_join(g_chunks.th, NULL);
	g_chunks.on = false;
	for (int i = 0; i < SPARES; i++) SpareDrop(i);
}

// A range of the game's memory as pieces of chunks: the game maps its memory in blocks of its own, and one of ours may
// cover several of them or the border of a chunk. 0: a part of it is not in the memfd, or there are too many pieces.
#define DM_PIECES 64
typedef struct { uint64_t off, size; } DmPiece;
static int DmPieces(uint64_t lo, uint64_t size, DmPiece out[DM_PIECES]) {
	DmFresh();
	int n = 0;
	if (VmaCan()) {
		static struct stat st;
		static bool        have;
		if (!have) {
			if (fstat(g_dm.memfd, &st)) return 0;
			have = true;
		}
		for (uint64_t at = lo, hi = lo + size; at < hi;) {
			Vma v;
			if (VmaNext(at, &v) != 1 || v.lo > at || v.ino != st.st_ino || v.major != major(st.st_dev) || v.minor != minor(st.st_dev)) return 0;
			for (const uint64_t end = v.hi < hi ? v.hi : hi; at < end;) {
				const uint64_t off = v.off + (at - v.lo);
				uint64_t       len = end - at;
				if (len > DM_CHUNK - off % DM_CHUNK) len = DM_CHUNK - off % DM_CHUNK;
				if (off + len > g_dm.fsize) return 0;
				if (n && out[n - 1].off + out[n - 1].size == off && off % DM_CHUNK) out[n - 1].size += len;
				else {
					if (n == DM_PIECES) return 0;
					out[n].off = off, out[n++].size = len;
				}
				at += len;
			}
		}
		return n;
	}
	for (uint64_t at = lo, hi = lo + size; at < hi;) {
		int a = 0, b = g_dm.nmaps - 1, hit = -1;
		while (a <= b && hit < 0) {
			const int m = (a + b) / 2;
			if (at < g_dm.maps[m].start) b = m - 1;
			else if (at >= g_dm.maps[m].end) a = m + 1;
			else hit = m;
		}
		if (hit < 0 || n == DM_PIECES) return 0;
		const uint64_t off = g_dm.maps[hit].off + (at - g_dm.maps[hit].start);
		uint64_t       len = g_dm.maps[hit].end - at;
		if (len > hi - at) len = hi - at;
		if (len > DM_CHUNK - off % DM_CHUNK) len = DM_CHUNK - off % DM_CHUNK;
		if (off + len > g_dm.fsize) return 0;
		out[n].off = off, out[n++].size = len;
		at += len;
	}
	return n;
}
// What a range was mapped from: the offset for one piece, a sum over all of them otherwise. ~0: not in the memfd.
static uint64_t DmSig(const DmPiece* p, int n) {
	if (n <= 1) return n ? p[0].off : ~0ull;
	uint64_t h = 0x9E3779B97F4A7C15ull;
	for (int i = 0; i < n; i++) h = (h ^ p[i].off) * 0xD6E8FEB86659FD93ull, h ^= h >> 32, h = (h ^ p[i].size) * 0x9E3779B185EBCA87ull, h ^= h >> 29;
	return h | 1; // never a page's offset
}
static uint64_t DmSigAt(uint64_t lo, uint64_t size) {
	DmPiece p[DM_PIECES];
	return DmSig(p, DmPieces(lo, size, p));
}
// Several chunks behind one block of ours: a handle with this bit stands for all of theirs (BatchAddBoCat takes it apart).
#define DM_MULTI 0x40000000u
static struct { uint32_t h[4], n, next; } g_dmm[1u << 14];
static uint32_t g_dmm_n = 1, g_dmm_free;
static uint32_t DmMultiNew(const uint32_t* h, int n) {
	uint32_t i = g_dmm_free;
	if (i) g_dmm_free = g_dmm[i].next;
	else if (g_dmm_n < sizeof(g_dmm) / sizeof(g_dmm[0])) i = g_dmm_n++;
	else return 0;
	memcpy(g_dmm[i].h, h, (size_t)n * 4), g_dmm[i].n = (uint32_t)n;
	return DM_MULTI | i;
}
static void DmMultiFree(uint32_t h) {
	const uint32_t i = h & ~DM_MULTI;
	g_dmm[i].next = g_dmm_free, g_dmm[i].n = 0, g_dmm_free = i;
}
static int DmVa(int op, uint32_t h, uint64_t va, uint64_t size, uint64_t off) {
	struct drm_amdgpu_gem_va v = {0};
	v.handle = h, v.operation = (uint32_t)op, v.va_address = va, v.map_size = size, v.offset_in_bo = off;
	if (op == AMDGPU_VA_OP_MAP) v.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
	return VaIoctl(&v);
}

// Where the GPU can read [lo, lo+size) of the game's memory without a mapping of its own: 0 if it is not in one piece in chunks that are
// there already. H: the *N buffers the submission has to list.
static uint64_t DmView(uint64_t lo, uint64_t size, uint32_t h[4], int* n) {
	*n = 0;
	if (g_dm.state != 1 || !size) return 0;
	DmPiece   p[DM_PIECES];
	const int np = DmPieces(lo, size, p);
	if (np < 1 || np > 4) return 0;
	for (int i = 0; i < np; i++) {
		const uint64_t k = p[i].off / DM_CHUNK;
		if (i && p[i].off != p[i - 1].off + p[i - 1].size) return 0;
		if (k >= DM_MAX_CHUNKS || __atomic_load_n(&g_dm.cstate[k], __ATOMIC_ACQUIRE) != 2 || !g_dm.seen[k]) return 0;
		h[(*n)++] = g_dm.handle[k];
	}
	return DMV_VA + p[0].off;
}

// Map guest range [lo, lo+size) into the GPU VM at `va` from its udmabuf chunks. 0 = mapped, 1 = not eligible
// (use userptr), -1 = GEM_VA error.
static int DmMapAt(uint64_t lo, uint64_t size, uint64_t va, NBo* out, uint64_t* out_off, char* err, size_t errlen) {
	if (!g_dmem_env || !DmInit()) return 1;
	if (!size || ((lo | size | va) & 0xfff)) return 1;
	static int multi = -1;
	if (multi < 0) multi = !(getenv("BCPS_NATIVE_DMEM_PIECES") && *getenv("BCPS_NATIVE_DMEM_PIECES") == '0');
	DmPiece   p[DM_PIECES];
	uint32_t  h[4];
	const int n = DmPieces(lo, size, p);
	int       nh = 0;
	if (!n || (n > 1 && !multi)) return 1;
	for (int i = 0; i < n; i++) {
		if ((p[i].off | p[i].size) & 0xfff) return 1;
		const uint32_t c = DmChunk(p[i].off / DM_CHUNK);
		if (!c) return 1;
		int k = 0;
		while (k < nh && h[k] != c) k++;
		if (k == nh) {
			if (nh == 4) return 1;
			h[nh++] = c;
		}
	}
	uint64_t at = va;
	for (int i = 0; i < n; at += p[i++].size) {
		const int r = DmVa(AMDGPU_VA_OP_MAP, DmChunk(p[i].off / DM_CHUNK), at, p[i].size, p[i].off % DM_CHUNK);
		if (!r) continue;
		if (i) (void)DmVa(AMDGPU_VA_OP_CLEAR, 0, va, at - va, 0);
		SetErr(err, errlen, "GEM_VA map dmem %#" PRIx64 " + %" PRIu64 ": %s", lo, size, strerror(-r));
		return -1;
	}
	uint32_t handle = h[0];
	if (n > 1 && !(handle = DmMultiNew(h, nh))) {
		(void)DmVa(AMDGPU_VA_OP_CLEAR, 0, va, size, 0);
		return 1;
	}
	memset(out, 0, sizeof(*out));
	out->handle = handle;
	out->va = va;
	out->size = size;
	out->userptr = true;
	out->shared_handle = true;
	out->va_off = n > 1 ? 0 : p[0].off % DM_CHUNK;
	*out_off = DmSig(p, n);
	return 0;
}

// Unmapping a buffer the GPU still reads is a page fault, and on this chip that hangs the board (2026-12-22). Every
// caller has to make sure of it; this is the net below: say where, and wait for what was submitted.
static void     HeapFree(void);
// Guest memory the GPU maps as user pointers, by GEM handle. A game frees and reuses its memory as it likes, and a block of
// ours also covers its neighbours: when a part of a block is gone, the kernel refuses every submission that lists it
// (EFAULT), though nothing queued uses that part. Then the block is mapped anew in pieces: what is still there, and a page
// of zeros for the holes, for a read past the end must not become a page fault. The kernel has waited for the running jobs
// before it let the memory go. The back's cache sees the mark and maps the range again at its next use.
typedef struct {
	uint64_t lo, size, va; // address in the process, bytes, address for the GPU
	bool     on, writable, broken;
	int      nrep;
	uint32_t* rep;     // handles of the pieces
	uint64_t (*rva)[2]; // where they are
} UserMap;
static UserMap         g_um[1 << 16];
static pthread_mutex_t g_um_mu = PTHREAD_MUTEX_INITIALIZER;
static uint32_t        g_um_broken; // atomic: how many blocks have ever been mapped anew
static uint32_t        g_um_zero;   // GEM handle of 1 MB of zeros
static void UserNote(uint32_t h, uint64_t lo, uint64_t size, uint64_t va, bool writable) {
	if (h >= 1 << 16) return;
	pthread_mutex_lock(&g_um_mu);
	UserMap* m = &g_um[h];
	memset(m, 0, sizeof(*m));
	m->on = true, m->lo = lo, m->size = size, m->va = va, m->writable = writable;
	pthread_mutex_unlock(&g_um_mu);
}
static int UserVa(uint32_t h, int op, uint64_t va, uint64_t size) {
	struct drm_amdgpu_gem_va v = {0};
	v.handle = h, v.operation = (uint32_t)op, v.va_address = va, v.map_size = size;
	if (op == AMDGPU_VA_OP_MAP) v.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
	return VaIoctl(&v);
}
static void UserClose(uint32_t h) {
	struct drm_gem_close cl = {0};
	cl.handle = h;
	(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
}
static bool UserBroken(uint32_t h) {
	return __atomic_load_n(&g_um_broken, __ATOMIC_RELAXED) && h < 1 << 16 && __atomic_load_n(&g_um[h].broken, __ATOMIC_ACQUIRE);
}
// The owner frees the block. True: its pieces are gone, and its own address range with them.
static bool UserForget(uint32_t h) {
	if (h >= 1 << 16) return false;
	pthread_mutex_lock(&g_um_mu);
	UserMap* m = &g_um[h];
	const bool was = m->on && m->broken;
	for (int i = 0; was && i < m->nrep; i++) {
		(void)UserVa(m->rep[i], AMDGPU_VA_OP_UNMAP, m->rva[i][0], m->rva[i][1]);
		if (m->rep[i] != g_um_zero) UserClose(m->rep[i]);
	}
	free(m->rep), free(m->rva);
	memset(m, 0, sizeof(*m));
	pthread_mutex_unlock(&g_um_mu);
	return was;
}
static bool UserPiece(UserMap* m, uint32_t h, uint64_t va, uint64_t size) {
	if (m->nrep % 16 == 0) {
		uint32_t* a = realloc(m->rep, (size_t)(m->nrep + 16) * sizeof(*a));
		if (a) m->rep = a;
		uint64_t(*b)[2] = realloc(m->rva, (size_t)(m->nrep + 16) * sizeof(*b));
		if (b) m->rva = b;
		if (!a || !b) return false;
	}
	if (UserVa(h, AMDGPU_VA_OP_MAP, va, size)) return false;
	m->rep[m->nrep] = h, m->rva[m->nrep][0] = va, m->rva[m->nrep++][1] = size;
	return true;
}
static void UserHole(UserMap* m, uint64_t from, uint64_t to) {
	if (!g_um_zero) {
		union drm_amdgpu_gem_create c = {0};
		c.in.bo_size = 1 << 20, c.in.alignment = 4096, c.in.domains = AMDGPU_GEM_DOMAIN_GTT;
		if (!Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c)) g_um_zero = c.out.handle;
	}
	for (uint64_t a = from; g_um_zero && a < to;) {
		const uint64_t n = to - a < 1 << 20 ? to - a : 1 << 20;
		if (!UserPiece(m, g_um_zero, m->va + (a - m->lo), n)) fprintf(stderr, "NATIVE-MAP hole %#llx not filled\n", (unsigned long long)a);
		a += n;
	}
}
// The pieces of what the owner's list names are listed instead of the block.
static bool UserSubst(struct drm_amdgpu_bo_list_entry* bo, uint32_t* n, uint32_t max) {
	if (!__atomic_load_n(&g_um_broken, __ATOMIC_ACQUIRE)) return true;
	bool ok = true, zero = false;
	const uint32_t n0 = *n;
	pthread_mutex_lock(&g_um_mu);
	uint32_t w = 0;
	static __thread uint32_t add[BO_LIST_MAX];
	uint32_t na = 0;
	for (uint32_t i = 0; i < n0; i++) {
		const uint32_t h = bo[i].bo_handle;
		if (h == g_um_zero && h) zero = true;
		if (h >= 1 << 16 || !g_um[h].on || !g_um[h].broken) {
			bo[w++] = bo[i];
			continue;
		}
		for (int k = 0; k < g_um[h].nrep; k++) {
			if (g_um[h].rep[k] == g_um_zero) {
				if (zero) continue;
				zero = true;
			}
			if (na < BO_LIST_MAX) add[na++] = g_um[h].rep[k];
			else ok = false;
		}
	}
	for (uint32_t i = 0; i < na; i++)
		if (w < max) bo[w++] = (struct drm_amdgpu_bo_list_entry){add[i], 0};
		else ok = false;
	*n = w;
	pthread_mutex_unlock(&g_um_mu);
	return ok;
}
// After EFAULT or EPERM: find the blocks whose memory changed. Returns how many were mapped anew.
static int UserRepair(const struct drm_amdgpu_bo_list_entry* bo, uint32_t n) {
	const bool ask = VmaCan();
	FILE*      f = ask ? NULL : fopen("/proc/self/maps", "r");
	if (!f && !ask) return 0;
	typedef struct { uint64_t lo, hi; bool r, w; } Seg;
	Seg*   seg = NULL;
	size_t ns = 0, cap = 0;
	char   line[512];
	while (f && fgets(line, sizeof(line), f)) {
		unsigned long long a, b;
		char               p[8] = "";
		if (sscanf(line, "%llx-%llx %7s", &a, &b, p) != 3) continue;
		if (ns == cap) {
			Seg* t = realloc(seg, (cap = cap ? cap * 2 : 4096) * sizeof(*seg));
			if (!t) break;
			seg = t;
		}
		seg[ns++] = (Seg){a, b, p[0] == 'r', p[1] == 'w'};
	}
	if (f) fclose(f);
	int fixed = 0;
	pthread_mutex_lock(&g_um_mu);
	for (uint32_t i = 0; i < n; i++) {
		const uint32_t h = bo[i].bo_handle;
		if (h >= 1 << 16 || !g_um[h].on || g_um[h].broken) continue;
		UserMap* const m = &g_um[h];
		if (ask) {
			Vma v;
			ns = 0;
			for (uint64_t at = m->lo; at < m->lo + m->size && VmaNext(at, &v) == 1 && v.lo < m->lo + m->size; at = v.hi) {
				if (ns == cap) {
					Seg* t = realloc(seg, (cap = cap ? cap * 2 : 256) * sizeof(*seg));
					if (!t) break;
					seg = t;
				}
				seg[ns++] = (Seg){v.lo, v.hi, v.prot & PROT_READ, v.prot & PROT_WRITE};
			}
		}
		size_t         l = 0, e = ns; // the first segment that ends behind the start
		while (l < e) {
			const size_t q = (l + e) / 2;
			if (seg[q].hi <= m->lo) l = q + 1;
			else e = q;
		}
		uint64_t at = m->lo;
		bool     bad = false;
		for (size_t k = l; k < ns && at < m->lo + m->size && !bad; k++) {
			if (seg[k].lo > at || !seg[k].r || (m->writable && !seg[k].w)) bad = true;
			at = seg[k].hi;
		}
		if (!bad && at >= m->lo + m->size) continue;
		(void)UserVa(h, AMDGPU_VA_OP_UNMAP, m->va, m->size);
		const uint64_t end = m->lo + m->size;
		uint64_t       gone = 0;
		at = m->lo;
		for (size_t k = l; at < end; k++) {
			while (k < ns && !seg[k].r) k++;
			const uint64_t a = k < ns && seg[k].lo < end ? (seg[k].lo > at ? seg[k].lo : at) : end;
			if (a > at) UserHole(m, at, a), gone += a - at;
			if (a >= end) break;
			const uint64_t b = seg[k].hi < end ? seg[k].hi : end;
			struct drm_amdgpu_gem_userptr u = {0};
			u.addr = a, u.size = b - a;
			u.flags = (seg[k].w ? AMDGPU_GEM_USERPTR_REGISTER : AMDGPU_GEM_USERPTR_READONLY) | AMDGPU_GEM_USERPTR_VALIDATE;
			int rc = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u);
			if (rc && seg[k].w) u.flags = AMDGPU_GEM_USERPTR_READONLY | AMDGPU_GEM_USERPTR_VALIDATE, rc = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u);
			if (rc || !UserPiece(m, u.handle, m->va + (a - m->lo), b - a)) {
				if (!rc) UserClose(u.handle);
				UserHole(m, a, b), gone += b - a;
			}
			at = b;
		}
		__atomic_store_n(&m->broken, true, __ATOMIC_RELEASE);
		const uint32_t total = __atomic_add_fetch(&g_um_broken, 1, __ATOMIC_ACQ_REL);
		if (total <= 40 || total % 500 == 0)
			fprintf(stderr, "NATIVE-MAP block %#llx + %#llx changed under us: %d pieces, %#llx bytes gone (%u so far)\n", (unsigned long long)m->lo,
			        (unsigned long long)m->size, m->nrep, (unsigned long long)gone, total);
		fixed++;
	}
	pthread_mutex_unlock(&g_um_mu);
	free(seg);
	return fixed;
}
static uint64_t g_free_busy, g_evict_busy, g_gds_moved, g_cp_flush_n, g_gout_n, g_gout_no;
static uint64_t g_cp_retire_n, g_cp_swap_n;
static bool     g_free_idle; // the batch is finished, its lists are only not cleared yet
static bool     DrawDone(int i);
#define SLOT_LINES_MAX 16384
static uint64_t* SlotLines(const uint8_t* table);
static void SlotTableWhole(const uint8_t* table, size_t bytes);
static void BoFreeBusy(const NBo* b, int line) {
	if (g_free_idle || b->shared_handle || !BatchHasBo(b->handle)) return;
	if (g_free_busy++ < 40)
		fprintf(stderr, "NATIVE-FREE-BUSY line=%d va=%#llx size=%#llx draws=%d submitted=%d\n", line, (unsigned long long)b->va,
		        (unsigned long long)b->size, g.batch.ndraws, g_kick_draws);
	const double t0 = NowUs();
	for (int i = 0; i < g_kick_draws && i < g.batch.ndraws; i++)
		while (!DrawDone(i) && GpuWorthWait(t0)) BcpsRest(2);
}
#define BoFree(b) BoFreeAt((b), __LINE__)
// Buffers that belong to our address space alone are valid in it at every submission (AMDGPU_GEM_CREATE_VM_ALWAYS_VALID): they
// need no place in the submission's list. With 100 to 200 buffers listed the kernel took 165 us for a submission, most of it for
// looking them up, sorting, locking and checking each one, a hundred times a frame. Only what another device gets (a picture
// for the display) and the game's own memory is still listed. BCPS_NATIVE_LOCAL_BO=0: everything is listed.
static uint64_t g_bo_local[1024]; // by handle
static bool     g_bo_extern;      // the next buffer is one for another device
static bool BoLocal(uint32_t h) { return h < 65536 && (g_bo_local[h >> 6] >> (h & 63) & 1); }
static void BoLocalSet(uint32_t h, bool on) {
	if (h >= 65536) return;
	if (on) g_bo_local[h >> 6] |= 1ull << (h & 63);
	else g_bo_local[h >> 6] &= ~(1ull << (h & 63));
}
static bool SlabHandle(uint32_t h);
static bool g_slabs_go; // all slabs are given back
static void BoFreeAt(NBo* b, int line) {
	if (!b->handle) return;
	if (!g_slabs_go && b->va >= CACHE_VA && b->va < CACHE_END && SlabHandle(b->handle)) { // a piece of a slab is never a buffer: closing it would take all the others along
		fprintf(stderr, "NATIVE-SLAB line %d would close the slab at %#llx\n", line, (unsigned long long)b->va);
		memset(b, 0, sizeof(*b));
		return;
	}
	BoFreeBusy(b, line);
	if (b->userptr && UserForget(b->handle)) {
		UserClose(b->handle);
		memset(b, 0, sizeof(*b));
		return;
	}
	if (b->handle & DM_MULTI) {
		(void)DmVa(AMDGPU_VA_OP_CLEAR, 0, b->va, b->size, 0);
		DmMultiFree(b->handle);
		memset(b, 0, sizeof(*b));
		return;
	}
	struct drm_amdgpu_gem_va un = {0};
	un.handle = b->handle;
	un.operation = AMDGPU_VA_OP_UNMAP;
	un.va_address = b->va;
	un.map_size = b->size;
	un.offset_in_bo = b->va_off;
	(void)VaIoctl(&un);
	if (!b->shared_handle) {
		struct drm_gem_close cl = {0};
		cl.handle = b->handle;
		BoLocalSet(b->handle, false);
		(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
	}
	if (!b->userptr && b->cpu) munmap(b->cpu, b->size);
	memset(b, 0, sizeof(*b));
}

static int TargetVaOk(uint64_t va) {
	// Offline fixed target VAs live in 0x80000000..0xB0000000 (colour 0x88000000+, depth 0xA0000000).
	// Live targets use their own 64 KB-aligned window (3 GB..8 GB), all of it from P4G_OWN_VA on.
	va -= P4G_OWN_VA;
	return (va >= 0x80000000ull && va < 0xB0000000ull) || (va >= 0x0C0000000ull && va < 0x200000000ull);
}

// BCPS_NATIVE_GPU_L2: write-combined memory for the processor that the GPU still keeps in its L2 (without it such buffers
// are MTYPE_UC: every fetch goes to memory). Every submission starts by invalidating the L2, after the processor's writes.
// Bits: 1 textures, 2 compute copies, 4 shader code and fixed buffers, 8 draw slots, 16 render targets (write-combined too).
static unsigned GpuL2(void) {
	static int m = -1;
	if (m < 0) m = getenv("BCPS_NATIVE_GPU_L2") ? atoi(getenv("BCPS_NATIVE_GPU_L2")) : 0;
	return (unsigned)m;
}
static uint32_t WcType(unsigned bit) { return GpuL2() & bit ? 0 : AMDGPU_VM_MTYPE_UC; }

static int BoCreate(uint64_t req_size, uint64_t flags, uint64_t va, uint32_t vm_flags, NBo* out, char* err,
                    size_t errlen) {
	memset(out, 0, sizeof(*out));
	const uint64_t size = (req_size + 4095u) & ~(uint64_t)4095u;
	if (!size || va + size < va) {
		SetErr(err, errlen, "bad BO size");
		return -1;
	}
	union drm_amdgpu_gem_create c = {0};
	c.in.bo_size = size;
	c.in.alignment = 64 * KIB;
	c.in.domains = AMDGPU_GEM_DOMAIN_GTT;
	static int local = -1;
	if (local < 0) local = !(getenv("BCPS_NATIVE_LOCAL_BO") && *getenv("BCPS_NATIVE_LOCAL_BO") == '0');
	bool own = local && !g_bo_extern;
	g_bo_extern = false;
	// A buffer another device reads too: without EXPLICIT_SYNC the kernel holds back every submission of ours that lists it (a batch lists
	// all it has had so far) until the screen's work has finished with it, 3 to 8 ms with HelixSR. Both sides wait for each other by
	// themselves: the screen for the picture's token, the game for its flip. BCPS_NATIVE_IMPLICIT_SYNC=1: as before.
	static int implicit = -1;
	if (implicit < 0) implicit = getenv("BCPS_NATIVE_IMPLICIT_SYNC") && *getenv("BCPS_NATIVE_IMPLICIT_SYNC") == '1';
	c.in.domain_flags = flags | (own ? AMDGPU_GEM_CREATE_VM_ALWAYS_VALID : !implicit ? AMDGPU_GEM_CREATE_EXPLICIT_SYNC : 0);
	void*      spare = NULL;
	uint32_t   spare_h = 0;
	bool       listed = false;
	const bool ready = SpareTake(size, c.in.domain_flags, &spare_h, &spare, &listed);
	if (ready && listed) own = false;
	const double tc0 = NowUs();
	int r = ready ? 0 : Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c);
	if (!ready) BoNote(size, NowUs() - tc0);
	if (r) {
		SetErr(err, errlen, "GEM_CREATE %" PRIu64 ": %s", size, strerror(-r));
		return -1;
	}
	out->handle = ready ? spare_h : c.out.handle;
	BoLocalSet(out->handle, own && out->handle < 65536);
	out->size = size;
	out->va = va;
	out->uid = ++g.bo_seq;
	union drm_amdgpu_gem_mmap m = {0};
	m.in.handle = out->handle;
	r = ready ? 0 : Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m);
	if (r) {
		SetErr(err, errlen, "GEM_MMAP: %s", strerror(-r));
		BoFree(out);
		return -1;
	}
	const double tm0 = NowUs();
	void* p = ready ? spare : mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, g.fd, (off_t)m.out.addr_ptr);
	KernelNote(63, NowUs() - tm0);
	if (p == MAP_FAILED) {
		SetErr(err, errlen, "mmap %" PRIu64 ": %s", size, strerror(errno));
		BoFree(out);
		return -1;
	}
	out->cpu = p; // zeros: the kernel hands out cleared pages (a memset here took 10 ms per 64 MB, page faults and all)
	struct drm_amdgpu_gem_va v = {0};
	v.handle = out->handle;
	v.operation = AMDGPU_VA_OP_MAP;
	v.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE | vm_flags;
	v.va_address = va;
	v.map_size = size;
	r = VaIoctl(&v);
	if (r) {
		SetErr(err, errlen, "GEM_VA map %#" PRIx64 " (%" PRIu64 "): %s", va, size, strerror(-r));
		BoFree(out);
		return -1;
	}
	return 0;
}

#define BoCreate(...) (t_bo_line = __LINE__, BoCreate(__VA_ARGS__))

// The slots are write-combined memory, right for what the processor only writes. Their fences it reads, all the time, and a read of such
// memory waits for the DRAM, up to a microsecond: a tenth of the back thread. So the fence page of each slot (nothing else is in it) is
// replaced by a page of ordinary, cached memory at the same addresses, for the GPU and for us: nobody else has to know.
// BCPS_NATIVE_FENCE_PAGES=0: as before.
static NBo g_fence_pages;
static int FencePages(char* err, size_t errlen) {
	const char* const e = getenv("BCPS_NATIVE_FENCE_PAGES");
	if ((e && *e == '0') || !g.env_cmd_uswc) return 0;
	char why[200] = "";
	if (BoCreate((uint64_t)BATCH_SLOTS * 4096, 0, FENCE_PAGES_VA, AMDGPU_VM_MTYPE_UC, &g_fence_pages, why, sizeof(why)) || !BoLocal(g_fence_pages.handle)) {
		fprintf(stderr, "NATIVE-FENCES stay write-combined: %s\n", *why ? why : "the kernel wants every buffer listed");
		if (g_fence_pages.handle) BoFree(&g_fence_pages);
		return 0;
	}
	for (uint32_t i = 0; i < BATCH_SLOTS; i++) {
		const uint64_t at = (uint64_t)i * P4G_SLOT_STRIDE + P4G_SLOT_FENCE;
		if (mremap(g_fence_pages.cpu + (size_t)i * 4096, 4096, 4096, MREMAP_MAYMOVE | MREMAP_FIXED, g.slots.cpu + at) == MAP_FAILED) {
			if (i) return SetErr(err, errlen, "fence page %u: %s", i, strerror(errno)), -1;
			fprintf(stderr, "NATIVE-FENCES stay write-combined: %s\n", strerror(errno));
			BoFree(&g_fence_pages);
			return 0;
		}
		struct drm_amdgpu_gem_va v = {0};
		v.handle = g_fence_pages.handle, v.operation = AMDGPU_VA_OP_REPLACE;
		v.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_MTYPE_UC;
		v.va_address = g.slots.va + at, v.map_size = 4096, v.offset_in_bo = (uint64_t)i * 4096;
		const int r = VaIoctl(&v);
		if (r) return SetErr(err, errlen, "GEM_VA replace of fence page %u: %s", i, strerror(-r)), -1;
	}
	g_fence_pages.cpu = NULL; // the pages went into the slots, and are unmapped with them
	return 0;
}

void bcps_native_set_texture_fn(BcpsNativeTextureFn fn) { g.texture_fn = fn; }
void bcps_native_set_texture_thread_fn(BcpsNativeThreadFn fn) { g.texture_thread_fn = fn; }
void bcps_native_set_texture_into_fn(BcpsNativeTextureIntoFn fn) { g.texture_into_fn = fn; }
void bcps_native_set_texture_slice_fn(BcpsNativeTextureSliceFn fn) { g.texture_slice_fn = fn; }
void bcps_native_set_surface_linearize_fn(BcpsNativeSurfaceLinearizeFn fn) { g.surface_linear_fn = fn; }
void bcps_native_set_target_view_into_fn(BcpsNativeTargetViewIntoFn fn) { g.target_view_fn = fn; }
void bcps_native_set_surface_tile_fn(BcpsNativeSurfaceTileFn fn) { g.surface_tile_fn = fn; }
void bcps_native_set_surface_patch_fn(BcpsNativeSurfacePatchFn fn) { g.surface_patch_fn = fn; }

// BCPS_NATIVE_SLOT_RING=1: a batch that runs out of slots takes back those whose draws the GPU has finished instead of
// waiting for everything. The newest draw always stays, as "ndraws != 0" means an open batch.
static uint64_t g_reclaim_n, g_reclaim_wait_us;
static NBo g_snap_bo; // BCPS_NATIVE_SNAP
static NBo g_query_bo; // bcps_native_query
#include "bcps_lane.h"
// Which lines (64 bytes) of each slot's table may hold something: see TableToSlot. After an unknown writer all of them.
static uint64_t g_slot_lines[SLOT_LINES_MAX][P4G_TABLE_MAX / 64 / 64];
static uint64_t* SlotLines(const uint8_t* table) {
	static uint64_t all[P4G_TABLE_MAX / 64 / 64];
	const size_t slot = (size_t)(table - g.slots.cpu) / P4G_SLOT_STRIDE;
	if (slot < SLOT_LINES_MAX) return g_slot_lines[slot];
	memset(all, 0xff, sizeof(all));
	return all;
}
static void SlotTableWhole(const uint8_t* table, size_t bytes) { // a table was written as a whole
	uint64_t* const m = SlotLines(table);
	for (size_t k = 0; k < (bytes + 63) / 64 && k < P4G_TABLE_MAX / 64; k++) m[k / 64] |= 1ull << k % 64;
}
static bool DrawDone(int i) {
	if (g.batch.draw[i].lane) return g_lane.seen >= g.batch.draw[i].lane || LaneSeen() >= g.batch.draw[i].lane;
	const uint32_t slot = g.batch.draw[i].slot;
	return *(volatile const uint32_t*)(g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE) == 1;
}
static void BatchPop(int n) { // the first N draws are finished and their slots free
	memmove(g.batch.draw, g.batch.draw + n, (size_t)(g.batch.ndraws - n) * sizeof(g.batch.draw[0]));
	g.batch.ndraws -= n;
	g_kick_draws -= n;
	g_kick_last = g_kick_last > n ? g_kick_last - n : 0;
	g_prog = g_prog > n ? g_prog - n : 0;
	g_prev.ndraws = g_prev.ndraws > n ? g_prev.ndraws - n : 0;
}
// How many of the open batch's operations are finished. Uncached reads, a microsecond each while the GPU works: the next one
// first, which is mostly not done yet.
// The graphics ring finishes in order: its last operation stands for those before it. The compute ring has its own number.
static bool ProgTo(int end) {
	int i = end - 1;
	for (; i >= g_prog && g.batch.draw[i].lane; i--)
		if (g.batch.draw[i].lane > g_lane.seen) return false;
	if (i < g_prog) return true;
	if (!DrawDone(i)) return false;
	if (g_lane.seen < g_lane.n)
		for (int k = g_prog; k < i; k++)
			if (g.batch.draw[k].lane > g_lane.seen) return false;
	return true;
}
static void ProgAdvance(void) {
	if (g_prog >= g_kick_draws) return;
	if (g_lane.seen < g_lane.n) (void)LaneSeen();
	if (!ProgTo(g_prog + 1)) return;
	g_prog++;
	while (g_prog + 16 <= g_kick_draws && ProgTo(g_prog + 16)) g_prog += 16;
	// To the operation only near the end, where somebody may wait for it: a look costs up to a microsecond.
	for (int step = 8; step >= (g_kick_draws - g_prog > 64 ? 8 : 1); step >>= 1)
		if (g_prog + step <= g_kick_draws && ProgTo(g_prog + step)) g_prog += step;
}
static void BatchReclaim(void) {
	static int on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_SLOT_RING") && *getenv("BCPS_NATIVE_SLOT_RING") == '1';
	if (on != 1 || g.batch.ndraws + 32 < (int)BATCH_SLOTS || g_pb.pending || g.poisoned) return;
	SLOW_SCOPE("slots-full", g.batch.ndraws);
	LaneKick();
	const int    want = BATCH_SLOTS / 4;
	const double t0 = NowUs();
	int          n = 0;
	ProgAdvance();
	while (n < g_kick_draws && n < g.batch.ndraws - 1) {
		const uint32_t slot = g.batch.draw[n].slot;
		if (n < g_prog) {
			g.batch.slot_used[slot] = false;
			n++;
			continue;
		}
		if (n >= want) break;
		// An operation of the compute ring has that ring's number.
		while (!DrawDone(n) && NowUs() - t0 < 100000) BcpsRest(3);
		if (!DrawDone(n)) {
			static int told;
			if (told++ < 50)
				fprintf(stderr, "NATIVE-SLOTS full: operation %d of %d (%d given to the kernel, %d known finished) not done after %.1f ms; compute ring %u: seen %u, sent %u of %u; %u submissions waiting\n", n, g.batch.ndraws,
				        g_kick_draws, g_prog, (NowUs() - t0) / 1e3, g.batch.draw[n].lane, g_lane.seen, g_lane.sent, g_lane.n, SubmitPending());
			break;
		}
		g.batch.slot_used[slot] = false;
		n++;
	}
	if (!n) return;
	BatchPop(n);
	g_reclaim_n++;
	g_reclaim_wait_us += (uint64_t)(NowUs() - t0);
}


#define CACHE_POOL_MAX 64
#define CACHE_POOL_BYTES_MAX (192ull * 1024 * 1024)
// While it makes a buffer, the kernel holds the lock of our whole address space until every page of it is cleared: 32 MB kept each submission
// waiting for 8 ms, for 20 to 100 when memory was short. So the pieces are small, and there are more of them.
#define IMG_SLAB_SIZE (8ull * 1024 * 1024)
#define IMG_SLAB_MAX 1024
_Static_assert(SPARE_SLAB == IMG_SLAB_SIZE, "buffers made ahead");
static NBo      g_cpool[CACHE_POOL_MAX];
static int      g_ncpool;
static uint64_t g_cpool_bytes;
static NBo      g_img_slabs[IMG_SLAB_MAX]; // handle 0: given back
static uint64_t g_img_slab_va[IMG_SLAB_MAX];
static int      g_n_img_slabs;
static bool SlabHandle(uint32_t h) {
	for (int i = 0; i < g_n_img_slabs; i++)
		if (h && g_img_slabs[i].handle == h) return true;
	return false;
}
static NBo      g_arena;   // tables of short draws, written by the builders (bcps_native_arena)
#define ARENA_VA    (P4G_OWN_VA + 0x2070000000ull) // the upper half of its addresses as for the slots: shaders get the table's address so
#define ARENA_BYTES (64ull << 20)
static NBo      g_tab_bo;  // the descriptors of lists of pictures (PrepareTable)
// BCPS_NATIVE_UNIFORM (default on): memory a compute shader filled with one value (bcps_csscan.h) and nothing wrote since.
// A texture that lies in it is that value everywhere, whatever its layout: it is read from a small set of constant images.
// Without this the CPU had to wait for the fill, read the texture back and convert it, every frame.
#define UNI_MAX 32
#define UNI_BO_MAX 8
#define UNI_VA (P4G_OWN_VA + 0x21E0000000ull) // 8 places of 64 MB
// Pictures put together from several targets (CompImage).
#define COMP_VA (P4G_OWN_VA + 0x4000000000ull) // a range of its own: 256 GB of addresses, and the pictures for other devices behind it
#define COMP_ROOM 0x40000000ull // each: the picture, from the middle on what comes from the game's memory
#define COMP_MAX 256 // 48 were too few for God of War, which reads 56 in a frame: each pushed out the next, thirteen were made anew in every frame
#define COMP_SUB_MAX 1024 // Horizon brings in arrays of 64 textures with 9 levels: with 256 those were left to the CPU, 14 ms each and a wait for the GPU
typedef struct {
	NBo       bo, stage;
	uint64_t  base, size, use, frame, sig_frame, stage_frame;
	uint32_t  w, h, layers, levels, bpe, sw, nsub;
	uint64_t  view, view_frame, view_gen; // DmView of the game's bytes, as looked up in that frame
	uint32_t  viewh[4];
	int       nviewh;
	uint64_t  vol; // a 3D picture: bytes of one slice, each slice a layer, linear; 0: not one
	bool      lane; // made and read on the compute ring only (bcps_lane.h)
	uint32_t  id;   // of its own for each picture that takes the place
	GcnTiling tl;
	struct { uint64_t agen, asig, tgen, cdirty, cver; uint32_t gw, sharp[8], desc[8]; } again; // CompAgain; agen: the frame + 1, 0: not to be taken again
	struct { uint64_t gen, src; } sub[COMP_SUB_MAX]; // what each layer of each level was copied from; 0: nothing yet
} CompImg;
static CompImg  g_comp[COMP_MAX];
static uint32_t g_comp_ids;
static uint64_t g_comp_used; // target_gen of the last draw or dispatch that had one of them
static uint16_t g_comp_dr[COMP_MAX]; // which ones that were
static int      g_ncomp_dr;
static void     CompUse(CompImg* c);
static bool     g_comp_idle; // the picture asked for is not being written: one look a frame at its memory is enough
static bool     g_comp_late = true; // BCPS_NATIVE_COMPOSE_LATE=0: only while the write is in flight
static int      g_ncomp;
static uint64_t g_comp_agains, g_comp_hits, g_comp_copies, g_comp_guest, g_comp_no[8];
static uint64_t g_comp_lo[COMP_MAX], g_comp_hi[COMP_MAX]; // the bytes of those that may be taken again (CompAgain)
static void     CompForget(uint64_t lo, uint64_t size) { // written other than by a dispatch, which leaves a note (GWrite)
	for (int i = 0; i < g_ncomp; i++)
		if (g_comp_lo[i] < lo + size && lo < g_comp_hi[i]) g_comp[i].again.agen = 0, g_comp_lo[i] = g_comp_hi[i] = 0;
}
static void     CompClear(void) {
	for (int i = 0; i < g_ncomp; i++) BoFree(&g_comp[i].bo), BoFree(&g_comp[i].stage);
	memset(g_comp, 0, sizeof(g_comp)), g_ncomp = 0;
}
#define UNI_BO_ROOM 0x4000000ull
typedef struct {
	uint64_t lo, hi, seq, seen; // batch that fills it; frame of the last full look at the finished memory
	uint32_t pat[4];
} UniRange;
typedef struct {
	NBo      bo;
	uint32_t pat[4];
	uint64_t frame; // of the last use
} UniBo;
static UniRange g_uni[UNI_MAX];
static int      g_nuni;
static bool     g_uni_keep; // ranges reported again when their batch is finished: not new writes
static UniBo    g_uni_bo[UNI_BO_MAX];
static uint64_t g_uni_adds, g_uni_hits, g_uni_drops, g_uni_stale;
static bool UniOn(void) {
	static int v = -1;
	if (v < 0) v = !(getenv("BCPS_NATIVE_UNIFORM") && *getenv("BCPS_NATIVE_UNIFORM") == '0');
	return v;
}
static struct { uint64_t lo, hi; } g_uni_at[UNI_MAX]; // g_uni's ranges close together: every write is held against them
static void UniMoved(void) {
	for (int i = 0; i < g_nuni; i++) g_uni_at[i].lo = g_uni[i].lo, g_uni_at[i].hi = g_uni[i].hi;
}
static void UniWritten(uint64_t lo, uint64_t hi) {
	if (g_uni_keep) return;
	bool hit = false;
	for (int i = 0; i < g_nuni; i++) hit |= hi > g_uni_at[i].lo && lo < g_uni_at[i].hi;
	if (!hit) return;
	for (int i = 0; i < g_nuni;) {
		UniRange* u = &g_uni[i];
		if (hi <= u->lo || lo >= u->hi) {
			i++;
			continue;
		}
		const uint64_t a = lo > u->lo ? lo - u->lo : 0, b = hi < u->hi ? u->hi - hi : 0;
		if (a >= b) u->hi = u->lo + (a & ~15ull);
		else u->lo = u->hi - (b & ~15ull);
		if (u->hi - u->lo < 256) *u = g_uni[--g_nuni], g_uni_drops++;
		else i++;
	}
	UniMoved();
}
static void UniAdd(uint64_t lo, uint64_t size, const uint32_t pat[4]) {
	const uint64_t from = (lo + 15) & ~15ull, hi = (lo + size) & ~15ull; // the pattern repeats every 16 bytes from LO
	UniWritten(lo, lo + size);
	if (lo & 3 || hi < from + 256) return;
	if (g_nuni == UNI_MAX) memmove(g_uni, g_uni + 1, sizeof(g_uni[0]) * --g_nuni);
	UniRange* u = &g_uni[g_nuni++];
	*u = (UniRange){from, hi, g.batch.ndraws ? g.batch.seq : 0, 0, {0}};
	for (int i = 0; i < 4; i++) u->pat[i] = pat[(i + (from - lo) / 4) & 3];
	UniMoved();
	g_uni_adds++;
}

static void CacheClear(void);
static void MapCacheClear(void);
static void CpClear(void);

static void HashPoolStop(void);

static void HungStart(void);
static void HungStop(void);
static void DmShutdown(void);
void bcps_native_close(void) {
	if (!g.open) return;
	HungStop();
	if (g.batch.ndraws && !g.poisoned) {
		char berr[128] = "";
		(void)FlushBatch(berr, sizeof(berr));
	}
	TexStop();
	GatherPoolStop();
	HashPoolStop();
	g_free_idle = true;
	BoFree(&g.ib);
	BoFree(&g_prev.ib);
	BoFree(&g.vs);
	BoFree(&g.ps);
	BoFree(&g.hs);
	BoFree(&g.table);
	BoFree(&g.ringdesc);
	BoFree(&g.tess_ring);
	BoFree(&g.gsvs_ring);
	BoFree(&g.fence);
	BoFree(&g.spare);
	BoFree(&g.nullimg);
	for (int i = 0; i < UNI_BO_MAX; i++) BoFree(&g_uni_bo[i].bo);
	CompClear();
	memset(g_uni_bo, 0, sizeof(g_uni_bo)), g_nuni = 0;
	BoFree(&g.gds);
	BoFree(&g_query_bo);
	SubmitThreadStop();
	BoFree(&g.slots);
	if (g_fence_pages.handle) BoFree(&g_fence_pages);
	if (g_arena.handle) BoFree(&g_arena);
	BoFree(&g_snap_bo);
	BoFree(&g_tab_bo);
	HeapFree();
	for (int i = 0; i < TARGET_MAX; i++)
		if (g.targets[i].on) BoFree(&g.targets[i].bo);
	CacheClear();
	MapCacheClear();
	CpClear();
	for (int i = 0; i < g.ndyn; i++) BoFree(&g.dyn[i]);
	for (int i = 0; i < g.nshpool; i++)
		if (g.shpool[i].bo.handle) BoFree(&g.shpool[i].bo);
	for (int i = 0; i < (int)(sizeof(g.ro_cache) / sizeof(g.ro_cache[0])); i++)
		if (g.ro_cache[i].on && g.ro_cache[i].bo.handle) BoFree(&g.ro_cache[i].bo);
	DmShutdown();
	free(g.tv_lin);
	g.tv_lin = NULL;
	g.tv_lin_cap = 0;
	if (g.fd >= 0 && g.ctx) {
		union drm_amdgpu_ctx ctx = {0};
		ctx.in.op = AMDGPU_CTX_OP_FREE_CTX;
		ctx.in.ctx_id = g.ctx;
		(void)Ioctl(g.fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
	}
	if (g.fd >= 0) close(g.fd);
	memset(&g, 0, sizeof(g));
	g.fd = -1;
	g_free_idle = false;
}

// Programs by the address their words lie at in our memory. Each builder thread has copies of its own, so a long session holds many
// more addresses than programs: with a fixed table a chain of 64 filled up after ten minutes of Horizon and draws were lost.
typedef struct {
	const uint32_t* code;
	uint32_t        dw, w0, w1;
	uint64_t        va;
} CodeRow;
static CodeRow  g_code0[CODE_MAX], *g_code = g_code0;
static uint32_t g_code_cap = CODE_MAX, g_code_n; // a power of two; the native thread alone writes
static uint32_t CodeAt(const uint32_t* code) { return (uint32_t)(((uintptr_t)code >> 4) * 0x9E3779B97F4A7C15ull >> 32) & (g_code_cap - 1); }
static void CodeGrow(void) {
	CodeRow* const to = calloc(g_code_cap * 2ull, sizeof(CodeRow));
	if (!to) return;
	CodeRow* const from = g_code;
	const uint32_t n = g_code_cap;
	g_code_cap = 0; // the watcher reads none while it moves
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	g_code = to; // the old one stays: the watcher may be reading it
	g_code_cap = n * 2;
	for (uint32_t k = 0; k < n; k++)
		if (from[k].code) {
			uint32_t i = CodeAt(from[k].code);
			while (to[i].code) i = (i + 1) & (g_code_cap - 1);
			to[i] = from[k];
		}
	fprintf(stderr, "NATIVE-HEAP %u addresses of programs, %llu KB in the last block\n", g_code_n, (unsigned long long)(g.heap_used >> 10));
}
#include "bcps_hung.h"
// The shader heap grows by a block when it is full: a big game compiles more than one holds.
#define HEAP_MORE 15
static NBo g_heap_more[HEAP_MORE];
static int g_heap_nmore;
static NBo* HeapTop(void) { return g_heap_nmore ? &g_heap_more[g_heap_nmore - 1] : &g.heap; }
static void HeapFree(void) {
	while (g_heap_nmore) BoFree(&g_heap_more[--g_heap_nmore]);
	BoFree(&g.heap);
}
static bool HeapGrow(uint64_t size) {
	char err[256] = "";
	if (g_heap_nmore == HEAP_MORE || size > CODE_HEAP_SIZE) return false;
	const bool uswc = g.env_cmd_uswc;
	if (BoCreate(CODE_HEAP_SIZE, uswc ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0, CODE_HEAP_VA + (uint64_t)(g_heap_nmore + 1) * CODE_HEAP_SIZE,
	             uswc ? WcType(4) : 0, &g_heap_more[g_heap_nmore], err, sizeof(err))) {
		fprintf(stderr, "NATIVE-HEAP cannot grow: %s\n", err);
		return false;
	}
	g_heap_nmore++;
	g.heap_used = 0;
	fprintf(stderr, "NATIVE-HEAP %d blocks of shader code\n", g_heap_nmore + 1);
	return true;
}
static void BatchAddBoCat(uint32_t h, int cat);
static void HeapUse(void) {
	if (g_tab_bo.handle) BatchAddBoCat(g_tab_bo.handle, 0);
	BatchAddBoCat(g.heap.handle, 0);
	for (int i = 0; i < g_heap_nmore; i++) BatchAddBoCat(g_heap_more[i].handle, 0);
}
uint64_t bcps_native_code_va(const uint32_t* code, size_t dw) {
	if (!g.heap.cpu || !code || !dw) return 0;
	uint32_t i = CodeAt(code);
	for (; g_code[i].code && g_code[i].code != code; i = (i + 1) & (g_code_cap - 1)) {}
	if (g_code[i].code && g_code[i].dw == dw && g_code[i].w0 == code[dw / 2] && g_code[i].w1 == code[dw - 1]) return g_code[i].va;
	const uint64_t size = (dw * 4 + 256 + 255) & ~255ull; // the instruction prefetch runs past the end
	if (!g_code[i].code && ++g_code_n > g_code_cap / 2) { // else other words at an address known before: they take its row
		CodeGrow();
		if (g_code_n >= g_code_cap - 1) return g_code_n--, 0;
		for (i = CodeAt(code); g_code[i].code; i = (i + 1) & (g_code_cap - 1)) {}
	}
	// Each builder thread compiles into memory of its own: the same program sent once is found in the GPU's
	// instruction cache by all their draws.
	static struct {
		uint64_t h[2], va;
	} same[CODE_MAX];
	uint64_t h[2] = {0x243F6A8885A308D3ull ^ dw, 0x13198A2E03707344ull + dw};
	for (size_t w = 0; w < dw; w++) {
		h[0] = (h[0] ^ code[w]) * 0x9E3779B97F4A7C15ull, h[0] ^= h[0] >> 29;
		h[1] = (h[1] + code[w]) * 0xD6E8FEB86659FD93ull, h[1] ^= h[1] >> 32;
	}
	uint32_t e = (uint32_t)(h[0] >> 50) & (CODE_MAX - 1), t = 0;
	for (; same[e].va && t < 64; e = (e + 1) & (CODE_MAX - 1), t++)
		if (same[e].h[0] == h[0] && same[e].h[1] == h[1]) {
			g_code[i].code = code, g_code[i].dw = (uint32_t)dw, g_code[i].w0 = code[dw / 2], g_code[i].w1 = code[dw - 1];
			return g_code[i].va = same[e].va;
		}
	if (g.heap_used + size > CODE_HEAP_SIZE && !HeapGrow(size)) return g_code_n -= !g_code[i].code, 0;
	const NBo* const hp = HeapTop();
	if (t < 64) same[e].h[0] = h[0], same[e].h[1] = h[1], same[e].va = hp->va + g.heap_used;
	uint8_t* to = hp->cpu + g.heap_used;
	memset(to, 0, size);
	memcpy(to, code, dw * 4);
	FlushCpu(to, size);
	g_code[i].code = code, g_code[i].dw = (uint32_t)dw, g_code[i].w0 = code[dw / 2], g_code[i].w1 = code[dw - 1];
	g_code[i].va = hp->va + g.heap_used;
	g.heap_used += size;
	return g_code[i].va;
}

void* bcps_native_snap_buffer(uint32_t bytes) { return bytes <= g_snap_bo.size ? g_snap_bo.cpu : NULL; }
int bcps_native_open(char* err, size_t errlen) {
	if (g.open) return 0;
	memset(&g, 0, sizeof(g));
	g.batch.seq = 1;
	CacheClear();
	g.fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (g.fd < 0) {
		SetErr(err, errlen, "open /dev/dri/renderD128: %s", strerror(errno));
		return -1;
	}
	union drm_amdgpu_ctx ctx = {0};
	ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
	int r = Ioctl(g.fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
	if (r) {
		SetErr(err, errlen, "CTX alloc: %s", strerror(-r));
		close(g.fd);
		g.fd = -1;
		return -1;
	}
	g.ctx = ctx.out.alloc.ctx_id;
	{
		const char* s = getenv("BCPS_NATIVE_SMALL_SLOTS");
		const char* c = getenv("BCPS_NATIVE_CODE_HEAP");
		if (s && *s == '1' && c && *c == '1') p4g_slot_stride = 0x20000, g_nslots = BATCH_SLOTS_MAX;
		// BCPS_NATIVE_SLOTS=512..2048: how many, 512 KB each (128 KB with SMALL_SLOTS).
		const int n = getenv("BCPS_NATIVE_SLOTS") ? atoi(getenv("BCPS_NATIVE_SLOTS")) : 0;
		if (n >= 512 && n <= BATCH_SLOTS_MAX) g_nslots = (uint32_t)n;
	}
	g_fast_draw = getenv("BCPS_NATIVE_FAST_DRAW") && *getenv("BCPS_NATIVE_FAST_DRAW") == '1';
	g.env_cmd_uswc = getenv("BCPS_NATIVE_CMD_USWC") && *getenv("BCPS_NATIVE_CMD_USWC") == '1';
	const uint64_t ccflags = g.env_cmd_uswc ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0;
	const uint32_t ccvm = g.env_cmd_uswc ? WcType(4) : 0, slvm = g.env_cmd_uswc ? WcType(8) : 0;
	const uint32_t fcvm = g.env_cmd_uswc ? AMDGPU_VM_MTYPE_UC : 0; // read by the processor
	if (BoCreate(64 * KIB, ccflags, VS_VA, ccvm, &g.vs, err, errlen) ||
	    BoCreate(64 * KIB, ccflags, PS_VA, ccvm, &g.ps, err, errlen) ||
	    BoCreate(64 * KIB, ccflags, HS_VA, ccvm, &g.hs, err, errlen) ||
	    BoCreate(P4G_TABLE_MAX, ccflags, TABLE_VA, ccvm, &g.table, err, errlen) ||
	    BoCreate(4096, ccflags, RINGDESC_VA, ccvm, &g.ringdesc, err, errlen) ||
	    BoCreate(TESS_RING_SIZE + (getenv("BCPS_NATIVE_LIST") ? STAT_SIZE : 0), 0, TESS_RING_VA, 0, &g.tess_ring, err, errlen) ||
	    BoCreate(GSVS_RING_SIZE, 0, GSVS_RING_VA, 0, &g.gsvs_ring, err, errlen) ||
	    BoCreate(4096, ccflags, FENCE_VA, fcvm, &g.fence, err, errlen) ||
	    BoCreate(64 * KIB, ccflags, SPARE_VA, ccvm, &g.spare, err, errlen) ||
	    BoCreate(4096, 0, SHADOW_VA, 0, &g.nullimg, err, errlen) ||
	    BoCreate(2 * GDS_BYTES, 0, GDS_VA, 0, &g.gds, err, errlen) ||
	    BoCreate(IB_BUF_SIZE, AMDGPU_GEM_CREATE_CPU_GTT_USWC, IB_VA, AMDGPU_VM_MTYPE_UC, &g.ib, err, errlen) ||
	    BoCreate(SLOTS_BYTES, ccflags, P4G_SLOT_VA_BASE, slvm, &g.slots, err, errlen) ||
	    FencePages(err, errlen) ||
	    BoCreate(CODE_HEAP_SIZE, ccflags, CODE_HEAP_VA, ccvm, &g.heap, err, errlen)) {
		bcps_native_close();
		return -1;
	}
	// Kept in the L2: a submission starts by invalidating it, and a copy is complete, in lines of its own, before its draw is.
	const char* sn = getenv("BCPS_NATIVE_SNAP");
	if (sn && *sn == '1' && BoCreate(BCPS_NATIVE_SNAP_BYTES, AMDGPU_GEM_CREATE_CPU_GTT_USWC, BCPS_NATIVE_SNAP_VA, 0, &g_snap_bo, err, errlen)) {
		bcps_native_close();
		return -1;
	}
	{ // as the slots; without it draws go the long way
		const char* e = getenv("BCPS_NATIVE_SHORT_DRAW");
		char        why[256] = "";
		if ((!e || *e != '0') && g_fast_draw && g.env_cmd_uswc && BoCreate(ARENA_BYTES, ccflags, ARENA_VA, slvm, &g_arena, why, sizeof(why)))
			fprintf(stderr, "NATIVE-ARENA none: %s\n", why);
	}
	memset(g.slots.cpu, 0, g.slots.size);
	FlushCpu(g.slots.cpu, g.slots.size);
	BorderOpen();
	memset(g_code, 0, g_code_cap * sizeof(CodeRow)), g_code_n = 0;
	// The tess ring BO is written by the GPU (factors/offchip data); start it zeroed.
	memset(g.tess_ring.cpu, 0, g.tess_ring.size);
	FlushCpu(g.tess_ring.cpu, g.tess_ring.size);
	memset(g.gsvs_ring.cpu, 0, g.gsvs_ring.size);
	FlushCpu(g.gsvs_ring.cpu, g.gsvs_ring.size);
	memset(g.ringdesc.cpu, 0, g.ringdesc.size);
	FlushCpu(g.ringdesc.cpu, g.ringdesc.size);
	// The spare window holds zero clip planes plus the tool's flattened user-data blocks; initialize the
	// whole BO once, then each draw only touches the flat blocks it actually binds.
	memset(g.spare.cpu, 0, g.spare.size);
	FlushCpu(g.spare.cpu, g.spare.size);
	g.open = true;
	g.shadow_next = SHADOW_VA + 0x10000; // 64 KB aligned: swizzled surfaces need their base alignment
	g.ro_next = SHADOW_END;
	g.memo_gen = 1;
	g.wait_timeout_ms = 0; // see GpuWorthWait
	const char* wt = getenv("BCPS_NATIVE_GPU_TIMEOUT_MS");
	if (wt && *wt) {
		char* end = NULL;
		const unsigned long long v = strtoull(wt, &end, 10);
		if (end != wt && *end == 0 && v >= 1 && v <= 600000) g.wait_timeout_ms = (uint64_t)v;
	}
	g_lean_draw = getenv("BCPS_NATIVE_LEAN_DRAW") && *getenv("BCPS_NATIVE_LEAN_DRAW") == '1';
	g.env_trace = getenv("BCPS_NATIVE_TRACE") && *getenv("BCPS_NATIVE_TRACE") == '1';
	g.env_trace_depth = getenv("BCPS_NATIVE_TRACE_DEPTH") && *getenv("BCPS_NATIVE_TRACE_DEPTH") == '1';
	g.env_trace_target_sync =
	    getenv("BCPS_NATIVE_TRACE_TARGET_SYNC") && *getenv("BCPS_NATIVE_TRACE_TARGET_SYNC") == '1';
	g.env_nodirect = getenv("BCPS_NATIVE_NODIRECT") && *getenv("BCPS_NATIVE_NODIRECT") == '1';
	g.env_direct_debug = getenv("BCPS_NATIVE_DIRECT_DEBUG") && *getenv("BCPS_NATIVE_DIRECT_DEBUG") == '1';
	g_dmem_env = !(getenv("BCPS_NATIVE_DMEM_IMPORT") && *getenv("BCPS_NATIVE_DMEM_IMPORT") == '0'); // default on (C4)
	g.env_cache_force = getenv("BCPS_NATIVE_CACHE") && *getenv("BCPS_NATIVE_CACHE") == '1';
	g.env_live_sim = getenv("BCPS_NATIVE_LIVE_SIM") && *getenv("BCPS_NATIVE_LIVE_SIM") == '1';
	g.env_radv_aniso = getenv("PS4_DRAW_RADV_ANISO") && *getenv("PS4_DRAW_RADV_ANISO") == '1';
	g.env_diag_lod0 = getenv("PS4_DIAG_LOD0") && *getenv("PS4_DIAG_LOD0") == '1';
	g.env_trace_miss = getenv("BCPS_NATIVE_TRACE_MISS") && *getenv("BCPS_NATIVE_TRACE_MISS") == '1';
	g.env_trace_writes = getenv("BCPS_NATIVE_TRACE_WRITES") && *getenv("BCPS_NATIVE_TRACE_WRITES") == '1';
	g.env_draw_timing = getenv("BCPS_NATIVE_DRAW_TIMING") && *getenv("BCPS_NATIVE_DRAW_TIMING") == '1';
	g.env_gpu_fill = getenv("BCPS_NATIVE_GPU_FILL") && *getenv("BCPS_NATIVE_GPU_FILL") == '1';
	g.env_cp_async_flush = getenv("BCPS_NATIVE_CP_ASYNC_FLUSH") && *getenv("BCPS_NATIVE_CP_ASYNC_FLUSH") == '1';
	g.env_cp_async_dyn = getenv("BCPS_NATIVE_CP_ASYNC_DYN") && *getenv("BCPS_NATIVE_CP_ASYNC_DYN") == '1';
	if (g.env_cp_async_dyn) g.env_cp_async_flush = true; // the dynamic mode is a variant of the async path
	g.hash_persist = getenv("BCPS_NATIVE_HASH_PERSIST") && *getenv("BCPS_NATIVE_HASH_PERSIST") == '1';
	g.env_write_sticky = getenv("BCPS_NATIVE_WRITE_STICKY") && *getenv("BCPS_NATIVE_WRITE_STICKY") == '1';
	g.env_padded_direct = getenv("BCPS_NATIVE_PADDED_DIRECT") && *getenv("BCPS_NATIVE_PADDED_DIRECT") == '1';
	g.env_cp_direct = getenv("BCPS_NATIVE_CP_DIRECT") && *getenv("BCPS_NATIVE_CP_DIRECT") == '1';
	g.env_cp_shadow_read = !(getenv("BCPS_NATIVE_CP_SHADOW_READ") && *getenv("BCPS_NATIVE_CP_SHADOW_READ") == '0');
	g.env_cp_direct_dbg = getenv("BCPS_NATIVE_CP_DIRECT_DEBUG") && *getenv("BCPS_NATIVE_CP_DIRECT_DEBUG") == '1';
	g.env_cache_uswc = getenv("BCPS_NATIVE_CACHE_USWC") && *getenv("BCPS_NATIVE_CACHE_USWC") == '1';
	g.env_target_uswc = getenv("BCPS_NATIVE_TARGET_USWC") && *getenv("BCPS_NATIVE_TARGET_USWC") == '1';
	g.env_target_noflush = getenv("BCPS_NATIVE_TARGET_NOFLUSH") && *getenv("BCPS_NATIVE_TARGET_NOFLUSH") == '1';
	g.env_shadow_uswc = getenv("BCPS_NATIVE_SHADOW_USWC") && *getenv("BCPS_NATIVE_SHADOW_USWC") == '1';
	g.env_nt_guest_copy = getenv("BCPS_NATIVE_NT_GUEST_COPY") && *getenv("BCPS_NATIVE_NT_GUEST_COPY") == '1';
	g.env_cpcopy_skip_map = getenv("BCPS_NATIVE_CPCOPY_SKIP_MAP") && *getenv("BCPS_NATIVE_CPCOPY_SKIP_MAP") == '1';
	g.env_maps_persist = getenv("BCPS_NATIVE_MAPS_PERSIST") && *getenv("BCPS_NATIVE_MAPS_PERSIST") == '1';
	g.env_layer_direct = !(getenv("BCPS_NATIVE_LAYER_DIRECT") && *getenv("BCPS_NATIVE_LAYER_DIRECT") == '0'); // default on (C4)
	g.env_layer_inc = !(getenv("BCPS_NATIVE_LAYER_INC") && *getenv("BCPS_NATIVE_LAYER_INC") == '0'); // default on (C4)
	g.env_layer_inc_verify = getenv("BCPS_NATIVE_LAYER_INC_VERIFY") && *getenv("BCPS_NATIVE_LAYER_INC_VERIFY") == '1';
	const char* ti = getenv("BCPS_NATIVE_TRACE_IMAGE");
	const char* tt = getenv("BCPS_NATIVE_TRACE_TARGET");
	const char* ta = getenv("BCPS_NATIVE_TRACE_AFTER");
	if (ti) snprintf(g.env_trace_image, sizeof(g.env_trace_image), "%s", ti);
	if (tt) snprintf(g.env_trace_target, sizeof(g.env_trace_target), "%s", tt);
	if (ta) snprintf(g.env_trace_after, sizeof(g.env_trace_after), "%s", ta);
	const char* hm = getenv("BCPS_NATIVE_HASH_MEMO");
	g.hash_memo_enabled = hm && *hm == '1';
	const char* cc = getenv("BCPS_NATIVE_CS_CACHE");
	g.cp_enabled = !(cc && *cc == '0');
	const char* cf = getenv("BCPS_NATIVE_CS_FLUSH");
	// fence (5): like lazy, plus everything dirty goes to guest memory before the CP signals the guest CPU
	// (EOP/EOS/ReleaseMem/WriteData, see bcps_native_fence). lazy/end/buffers write back after the signal: the
	// game then reads or reuses that memory first and crashes (Bloodborne, first level frame).
	// 0: on demand only; 1: flush all at frame end; 2: flush all dirty after every dispatch; 3: flush dirty
	// raw buffers and linear images after every dispatch, defer tiled images to frame end/overlap.
	if (!cf || !*cf || strcmp(cf, "dispatch") == 0 || strcmp(cf, "all") == 0) g.cp_flush_mode = 2;
	else if (strcmp(cf, "end") == 0) g.cp_flush_mode = 1;
	else if (strcmp(cf, "buffers") == 0) g.cp_flush_mode = 3;
	else if (strcmp(cf, "lazy") == 0) g.cp_flush_mode = 4;
	else if (strcmp(cf, "fence") == 0) g.cp_flush_mode = 5;
	else g.cp_flush_mode = 0;
	g.cp_bump = CP_VA;
	g.cp_gen = 1;
	HungStart();
	return 0;
}

int bcps_native_prepare_slot(uint32_t* slot, char* err, size_t errlen) {
	if (!g.open) {
		SetErr(err, errlen, "native device not open");
		return -1;
	}
	if (g.poisoned) {
		SetErr(err, errlen, "GPU context poisoned by an earlier failed job");
		return -1;
	}
	BatchReclaim();
	if (g.batch.ndraws &&
	    (g.batch.ndraws >= (int)BATCH_SLOTS || g.batch.nbo > BO_LIST_MAX - 192 || g.batch.ntgt > BATCH_TGT_MAX - 24 ||
	     g.batch.ib_bytes + 64 * 1024 > g.ib.size || g.ndyn > DYN_MAX - 64)) {
		if (FlushBatch(err, errlen)) return -1;
	}
	uint32_t s = SlotFind(-1);
	if (s == BATCH_SLOTS) {
		if (FlushBatch(err, errlen)) return -1;
		for (uint32_t i = 0; i < BATCH_SLOTS; i++)
			if (!g.batch.slot_used[i]) {
				s = i;
				break;
			}
	}
	if (s == BATCH_SLOTS) {
		SetErr(err, errlen, "no free draw slot");
		return -1;
	}
	*slot = s;
	// The GPU wrote the fences of the slots to come: have them here before they are cleared.
	if (s + 3 < BATCH_SLOTS) __builtin_prefetch(g.slots.cpu + (size_t)(s + 3) * P4G_SLOT_STRIDE + P4G_SLOT_FENCE, 1, 3);
	return 0;
}


// BCPS_NATIVE_CP_PROF=1: per compute program phase times, one NATIVE-CPPHASE line per frame. All values ms:
// all = whole bcps_native_compute, fw = draw-batch flush wait before it, rd/wr = read/write buffer prep,
// cw = compute submit+wait, wb = writeback total (sync = target sync, img = image sync, fb/fi = guest flush).
typedef struct {
	uint64_t hash;
	uint32_t n;
	double   all, fw, rd, wr, cw, wb, sync, img, fb, fi;
} CpPhaseEntry;
#define CP_PHASE_MAX 48
static CpPhaseEntry g_cpph[CP_PHASE_MAX];
static int          g_cpph_n;
static int          g_cpph_on = -1;
static bool CpPhaseOn(void) {
	if (g_cpph_on < 0) g_cpph_on = getenv("BCPS_NATIVE_CP_PROF") && *getenv("BCPS_NATIVE_CP_PROF") == '1';
	return g_cpph_on == 1;
}
static int CpPhaseCmp(const void* a, const void* b) {
	const double x = ((const CpPhaseEntry*)a)->all, y = ((const CpPhaseEntry*)b)->all;
	return x < y ? 1 : x > y ? -1 : 0;
}
static void CpPhasePrint(void) {
	if (!g_cpph_n) return;
	qsort(g_cpph, (size_t)g_cpph_n, sizeof(g_cpph[0]), CpPhaseCmp);
	for (int i = 0; i < g_cpph_n && i < 8; i++) {
		const CpPhaseEntry* e = &g_cpph[i];
		fprintf(stderr,
		        "NATIVE-CPPHASE frame=%llu prog=%016llx n=%u all=%.2f fw=%.2f rd=%.2f wr=%.2f cw=%.2f wb=%.2f sync=%.2f "
		        "img=%.2f fb=%.2f fi=%.2f\n",
		        (unsigned long long)g.diag_frame, (unsigned long long)e->hash, e->n, e->all / 1000.0, e->fw / 1000.0,
		        e->rd / 1000.0, e->wr / 1000.0, e->cw / 1000.0, e->wb / 1000.0, e->sync / 1000.0, e->img / 1000.0,
		        e->fb / 1000.0, e->fi / 1000.0);
	}
	g_cpph_n = 0;
}

// BCPS_NATIVE_DUMP=<hex guest address>:<frame>:<directory>: save that colour target as packed rows at the end of
// the frame (works with Vulkan off, unlike the sample comparison). BCPS_NATIVE_DUMP_EVERY=N repeats it.
// Our HTILE against the depth itself (LIN, row by row): no pixel may lie outside of what its word says.
static void HzCheck(const NTarget* t, const uint8_t* lin) {
	uint32_t       bad = 0, exact = 0, full = 0, mask = 0, n = 0;
	const uint32_t pb = (t->width + 1023) / 1024;
	for (uint32_t ty = 0; ty < t->height / 8; ty++)
		for (uint32_t tx = 0; tx < t->width / 8; tx++, n++) {
			float lo = 1, hi = 0;
			for (uint32_t k = 0; k < 64; k++) {
				const uint8_t* q = lin + ((size_t)(ty * 8 + k / 8) * t->width + tx * 8 + k % 8) * t->bpe;
				float          z = (float)*(const uint16_t*)q / 65535.0f;
				if (t->bpe == 4) memcpy(&z, q, 4);
				z = z < 0 ? 0 : z > 1 ? 1 : z;
				if (z < lo) lo = z;
				if (z > hi) hi = z;
			}
			#define B(v, k) ((v) >> (k) & 1u)
			const uint32_t o = B(tx, 0) | B(ty, 1) << 1 | B(tx, 3) << 2 | B(ty, 3) << 3 | B(tx, 4) << 4 | B(ty, 4) << 5 | B(tx ^ ty, 0) << 6 | B(tx ^ ty, 1) << 7 |
			                   (B(tx, 3) ^ B(ty, 2)) << 8 | (B(tx, 2) ^ B(ty, 3)) << 9 | B(tx, 5) << 10 | B(ty, 5) << 11 | B(tx, 6) << 12;
			#undef B
			const uint32_t w  = ((const uint32_t*)(t->bo.cpu + t->hz_off))[((ty >> 6) * pb + (tx >> 7)) * 8192u + o];
			const uint32_t a = w >> 4 & 0x3fff, b = w >> 18, la = (uint32_t)(lo * 16383.0f), hb = (uint32_t)ceilf(hi * 16383.0f);
			mask += (w & 15) != 15, full += a == 0 && b == 0x3fff;
			bad += a > la + 1 || b + 1 < hb, exact += a + 1 >= la && b <= hb + 1;
		}
	fprintf(stderr, "NATIVE-HZ %#llx %ux%ux%u: %u tiles, outside %u, exact %u, full range %u, compressed %u; valid %d loose %d\n", (unsigned long long)t->guest_va, t->width, t->height, t->bpe, n, bad, exact,
	        full, mask, t->hz_gen == t->content_gen, t->hz_loose);
}
static const char* g_dump_now; // a name: everything now, not at the end of a frame
static void DumpTarget(void) {
	static unsigned long long va, fr;
	static char dir[512];
	static int on = -1;
	if (on < 0) {
		const char* e = getenv("BCPS_NATIVE_DUMP");
		on = e && sscanf(e, "%llx:%llu:%500s", &va, &fr, dir) == 3;
	}
	static unsigned long long every = ~0ull;
	if (every == ~0ull) every = getenv("BCPS_NATIVE_DUMP_EVERY") ? strtoull(getenv("BCPS_NATIVE_DUMP_EVERY"), NULL, 0) : 0;
	if (!on || !g.surface_linear_fn || g.diag_frame < fr) return;
	// A file DIR/ask asks for this frame: it comes as DIR/now.raw and the file goes (capture/pad.py).
	char ask[520];
	snprintf(ask, sizeof(ask), "%s/ask", dir);
	const bool asked = va && !access(ask, F_OK);
	// DIR/askall asks for every colour target of this frame (dump_FRAME_VA_WxHxBPE.raw).
	char askall[520];
	snprintf(askall, sizeof(askall), "%s/askall", dir);
	bool all = g_dump_now || (!asked && !access(askall, F_OK));
	if (all && !g_dump_now) unlink(askall);
	// DIR/trap (a file; BCPS_NATIVE_TRAP=<thousandths>): count pictures (the target of BCPS_NATIVE_DUMP) that differ
	// by more than that share of the full range on average from both neighbours, which are alike: flashes of one
	// frame. All targets of the first two sudden changes are dumped.
	static int trap_pm = -1;
	if (trap_pm < 0) trap_pm = getenv("BCPS_NATIVE_TRAP") ? atoi(getenv("BCPS_NATIVE_TRAP")) : 0;
	if (trap_pm > 0 && va && !asked && !all) {
		static uint8_t* last[2];
		static size_t   last_n;
		static unsigned have, prev, nflash, nframe, dumps;
		char path[520];
		snprintf(path, sizeof(path), "%s/trap", dir);
		if (access(path, F_OK)) {
			have = 0;
		} else {
			char terr[256] = "";
			for (int i = 0; i < TARGET_MAX; i++) {
				const NTarget* t = &g.targets[i];
				if (!t->on || t->kind != 0 || t->guest_va != va || t->bpe != 4 || !t->bo.cpu) continue;
				if (g.batch.ndraws && FlushBatch(terr, sizeof(terr))) return;
				if (PendingBatchWaitAt(0, terr, sizeof(terr))) return;
				const uint8_t* px = t->bo.cpu;
				const size_t   n  = (size_t)t->width * t->height / 37;
				if (last_n != n) {
					free(last[0]), free(last[1]);
					last[0] = calloc(n, 1), last[1] = calloc(n, 1), last_n = n, have = 0;
				}
				if (!last[0] || !last[1]) { last_n = 0; break; }
				uint64_t d1 = 0, d2 = 0;
				for (size_t k = 0; k < n; k++) {
					const int v = px[k * 37 * 4 + 1];
					d1 += abs(v - last[0][k]), d2 += abs(v - last[1][k]);
					last[1][k] = last[0][k], last[0][k] = (uint8_t)v;
				}
				const unsigned p1 = (unsigned)(d1 * 1000 / (n * 255)), p2 = (unsigned)(d2 * 1000 / (n * 255));
				nframe++;
				if (have >= 2 && prev >= (unsigned)trap_pm && p1 >= (unsigned)trap_pm && p2 * 2 < p1) {
					nflash++;
					fprintf(stderr, "NATIVE-TRAP flash in frame %llu, change %u/1000: %u in %u frames\n",
					        (unsigned long long)g.diag_frame - 1, p1, nflash, nframe);
				} else if (have >= 1 && p1 >= (unsigned)trap_pm && dumps < 2) {
					all = true, dumps++;
				}
				if (nframe % 1000 == 0)
					fprintf(stderr, "NATIVE-TRAP so far: %u in %u frames\n", nflash, nframe);
				prev = p1, have++;
				break;
			}
		}
	}
	if (!asked && !all && (va == 1 || (g.diag_frame != fr && (!every || (g.diag_frame - fr) % every)))) return; // address 1: only when asked
	char err[256] = "";
	if (g.batch.ndraws && FlushBatch(err, sizeof(err))) return;
	for (int i = 0; i < TARGET_MAX; i++) {
		const NTarget* t = &g.targets[i];
		if (!t->on || (t->kind != 0 && !(t->kind == 1 && (g_dump_now || all))) || (va && !all && t->guest_va != va) || !t->bo.cpu) continue; // va 0: every colour target
		const size_t n = (size_t)t->width * t->height * t->bpe;
		uint8_t* lin = malloc(n);
		char path[640];
		snprintf(path, sizeof(path), "%s/%s%d_%llu_%llx_%ux%ux%u.raw", dir, g_dump_now ? g_dump_now : "dump", i, (unsigned long long)t->content_gen, (unsigned long long)t->guest_va, t->width, t->height, t->bpe);
		FILE* f = NULL;
		if (lin && !g.surface_linear_fn(t->kind == 0 ? 1 : t->depth_stencil ? 2 : 0, t->width, t->height, t->bpe, t->width, t->height, t->bo.cpu, t->bo.size, lin, err,
		                                sizeof(err)) &&
		    (f = fopen(path, "wb")))
			fwrite(lin, 1, n, f);
		if (f) fclose(f);
		if (f && t->kind == 1 && t->hz_off) HzCheck(t, lin);
		if (f && asked) {
			char now[528];
			snprintf(now, sizeof(now), "%s/now.raw", dir);
			rename(path, now);
			unlink(ask);
		}
		free(lin);
		fprintf(stderr, "NATIVE-DUMP %s %s\n", path, f ? "ok" : err);
		if (t->kind == 1 && t->depth_stencil && t->stencil_off < t->bo.size) { // which stencil values, how many pixels each
			uint32_t cnt[256] = {0};
			for (uint64_t k = t->stencil_off; k < t->bo.size; k++) cnt[t->bo.cpu[k]]++;
			fprintf(stderr, "NATIVE-DUMP stencil %#llx:", (unsigned long long)t->stencil_va);
			for (int k = 0; k < 256; k++)
				if (cnt[k]) fprintf(stderr, " %02x:%u", k, cnt[k]);
			fprintf(stderr, "\n");
		}
	}
	if (!all || g_dump_now) return;
	// With askall also the results of dispatches (1VA) and the pictures put together (2VA): their largest level.
	for (int i = 0; i < g_cp_n; i++) {
		const CpImg* e = &g.cp_img[i];
		if (!e->on || !e->bo.cpu || e->sw || (uint64_t)e->pitch * e->h * e->bpe > e->bo.size) continue;
		char path[640];
		snprintf(path, sizeof(path), "%s/dump_%u_1%llx_%ux%ux%u.raw", dir, e->dirty + 1000 * e->mip, (unsigned long long)e->base, e->pitch, e->h, e->bpe);
		FILE* f = fopen(path, "wb");
		if (f) fwrite(e->bo.cpu, 1, (size_t)e->pitch * e->h * e->bpe, f), fclose(f);
	}
	for (int i = 0; i < g_ncomp; i++) {
		const CompImg* c = &g_comp[i];
		if (!c->bo.cpu || c->levels > 1 || c->tl.width != c->w) continue;
		for (uint32_t z = 0; c->layers > 1 && z < c->layers; z++) { // 3VA + layer
			const size_t n = (size_t)c->w * c->h * c->bpe, at = (size_t)(c->size / c->layers) * z;
			uint8_t* lin = malloc(n);
			char path[640];
			snprintf(path, sizeof(path), "%s/dump_%u_3%llx%02x_%ux%ux%u.raw", dir, (unsigned)(g_frame_no - c->frame), (unsigned long long)c->base, z, c->w, c->h, c->bpe);
			FILE* f = NULL;
			if (lin && !g.surface_linear_fn(1, c->w, c->h, c->bpe, c->w, c->h, c->bo.cpu + at, c->bo.size - at, lin, err, sizeof(err)) && (f = fopen(path, "wb")))
				fwrite(lin, 1, n, f), fclose(f);
			free(lin);
			fprintf(stderr, "NATIVE-DUMP %s %s src=%llu gen=%llu\n", path, f ? "ok" : err, (unsigned long long)c->sub[z].src, (unsigned long long)c->sub[z].gen);
		}
		if (c->layers > 1) continue;
		{
			char mem[640];
			snprintf(mem, sizeof(mem), "%s/mem_%llx", dir, (unsigned long long)c->base);
			FILE* m = fopen(mem, "wb");
			if (m) setvbuf(m, NULL, _IONBF, 0), fwrite((const void*)(uintptr_t)c->base, 1, c->tl.size, m), fclose(m); // write() only fails for pages that are gone
		}
		const size_t n = (size_t)c->w * c->h * c->bpe;
		uint8_t* lin = malloc(n);
		char path[640];
		snprintf(path, sizeof(path), "%s/dump_%u_2%llx_%ux%ux%u.raw", dir, (unsigned)(g_frame_no - c->frame), (unsigned long long)c->base, c->w, c->h, c->bpe);
		FILE* f = NULL;
		if (lin && !g.surface_linear_fn(1, c->w, c->h, c->bpe, c->w, c->h, c->bo.cpu, c->bo.size, lin, err, sizeof(err)) && (f = fopen(path, "wb")))
			fwrite(lin, 1, n, f), fclose(f);
		free(lin);
		fprintf(stderr, "NATIVE-DUMP %s %s\n", path, f ? "ok" : err);
	}
}

static void RetiredFree(int n);
static void ReleaseShadow(NBo* b);
static int  SubmitBatchSegment(uint64_t* handle);
static bool CacheDropHitsBatch(uint64_t base, uint64_t size);
static bool BatchNoteTarget(uint64_t base, uint64_t size);
static void CacheDropViewsRangeEx(uint64_t base, uint64_t size, bool keep_linc, int line);
static void CpFlushBufEntry(CpBuf* e);
static bool ListOn(void);
static void CpFlushImgEntryAt(CpImg* e, int line);
static bool CpMakeLinear(CpImg* e);
static void CpTiledTest(void);
static uint32_t g_tex_lost; // pictures that would have been written past their memory
static bool BlitDescLev(uint64_t va, uint32_t w, uint32_t h, uint32_t layers, uint32_t layer, uint32_t sw, uint32_t bpe, uint32_t lev, uint32_t d[8]);
static bool BlitDesc(uint64_t va, uint32_t w, uint32_t h, uint32_t layers, uint32_t layer, uint32_t sw, uint32_t bpe, uint32_t d[8]) {
	return BlitDescLev(va, w, h, layers, layer, sw, bpe, 0, d);
}
static int  g_nretired;
#define RETIRED_BO_MAX 4096 // what does not fit is given away while the GPU may still use it: room for a whole change of scene
static bool RollOn(void) {
	static int v = -1;
	if (v < 0) {
		const char *a = getenv("BCPS_NATIVE_ROLL"), *b = getenv("BCPS_NATIVE_LABEL_POLL"), *c = getenv("BCPS_NATIVE_SLOT_RING");
		v = a && *a == '1' && b && *b == '1' && c && *c == '1';
	}
	return v == 1;
}
// Release what the older frame used. Its fences alone are not enough: caches are written back at the end of its command
// buffer, so a draw of a later one has to be finished too. False: not finished yet (WAIT unset), or the newer frame
// still needs something that would be dropped.
static bool RollFinish(bool wait) {
	if (!g_prev.on) return true;
	if (g.batch.ndraws <= g_prev.ndraws) return false; // nothing later
	const double t0 = NowUs();
	int          later = g_prev.ndraws; // one of the compute ring says nothing about the caches of the other
	while (later < g.batch.ndraws && g.batch.draw[later].lane) later++;
	if (later == g.batch.ndraws) return false;
	while (!DrawDone(later)) {
		if (!wait || NowUs() - t0 > 2e6) return false;
		BcpsRest(2);
	}
	for (int i = 0; i < g_prev.ndraws; i++)
		while (g.batch.draw[i].lane && !DrawDone(i)) { // the graphics ring's own were finished before LATER
			if (!wait || !g.batch.draw[i].lane || NowUs() - t0 > 2e6) return false;
			BcpsRest(2);
		}
	g_roll_wait_us += (uint64_t)(NowUs() - t0);
	if (&g_tl_on && g_tl_on) bcps_tl_add("rollwait", (uint64_t)g_prev.ndraws, t0);
	const bool     prev_on = g_prev.on;
	const uint64_t prev_seq = g_prev.seq;
	g_prev.on = false; // the checks below look at the newer frame only
	g_uni_keep = true;
	for (int i = 0; i < g_prev.ntgt; i++) {
		const uint64_t lo = g_prev.tgt_lo[i], sz = g_prev.tgt_hi[i] - lo;
		if (!CacheDropHitsBatch(lo, sz)) continue;
		if (!BatchNoteTarget(lo, sz)) { // dropped with the newer frame then
			g_prev.on = prev_on, g_prev.seq = prev_seq;
			g_uni_keep = false;
			return false;
		}
		g_prev.tgt_lo[i] = 0;
	}
	for (int i = 0; i < g_prev.ntgt; i++)
		if (g_prev.tgt_lo[i]) CacheDropViewsRangeEx(g_prev.tgt_lo[i], g_prev.tgt_hi[i] - g_prev.tgt_lo[i], g.env_layer_inc, __LINE__);
	g_uni_keep = false;
	for (int i = 0; i < g_prev.ndyn; i++) ReleaseShadow(&g_prev.dyn[i]);
	RetiredFree(g_prev.nretired);
	const int nd = g_prev.ndraws;
	for (int i = 0; i < nd; i++) g.batch.slot_used[g.batch.draw[i].slot] = false;
	if (nd) BatchPop(nd);
	g_prev.ndraws = g_prev.ndyn = g_prev.ntgt = 0;
	g.batch.conflict_ver_tgt++, g.batch.conflict_ver_map++, g.batch.conflict_ver_img++, g_bcr_gen++;
	return true;
}
// The timeline shows the parts of a frame end that take longer than 0.1 ms.
static double TlPart(const char* name, double t0) {
	const double t = NowUs();
	if (&g_tl_on && g_tl_on && t - t0 > 100) bcps_tl_add(name, 0, t0);
	return t;
}
// The frame end: submit the rest, finish the older frame, and make this one the older. False: flush instead.
static int  g_roll_why; // of the last frame that did not roll
static bool RollFrame(void) {
	g_roll_why = !RollOn() ? 1 : g.poisoned ? 2 : g_pb.pending ? 3 : !g.batch.ndraws ? 4 : g.batch.ib_bytes & 31 ? 5 : g.batch.ib_bytes > g.ib.size ? 6 :
	             g.batch.nbo >= BO_LIST_MAX ? 7 : 0;
	// Everything has been waited for already (a flush was the last thing of the frame): nothing to submit and no older frame,
	// but results of dispatches stay where they are as after any other frame. Else all of them went to the game's memory by
	// the CPU, 12 ms a frame in The Order 1886.
	if (g_roll_why == 4 && !g_prev.on) return g_roll_n++, g_roll_why = 0, true;
	if (g_roll_why) return false;
	double tp = NowUs();
	LaneKick();
	tp = TlPart("ro.lane", tp);
	g_roll_why = 8;
	if (!g.batch.ib_bytes) return RollFinish(false) || g_prev.on; // an empty frame
	if (g_prev.ib.handle == 0) {
		char e[256];
		if (BoCreate(IB_BUF_SIZE, AMDGPU_GEM_CREATE_CPU_GTT_USWC, IB2_VA, AMDGPU_VM_MTYPE_UC, &g_prev.ib, e, sizeof(e))) return false;
	}
	if (g.batch.ib_bytes > g_kick_off) {
		if (SubmitBatchSegment(&g_kick_handle)) return false;
		g_kick_off = g.batch.ib_bytes;
		g_kick_draws = g.batch.ndraws;
		g_kick_n++;
	}
	tp = TlPart("ro.submit", tp);
	g_roll_why = 9;
	if (!RollFinish(true)) return false;
	TlPart("ro.finish", tp);
	g_roll_why = 0;
	const int end = g.batch.dyn_end > g.ndyn ? g.ndyn : g.batch.dyn_end;
	memcpy(g_prev.dyn, g.dyn, (size_t)end * sizeof(g.dyn[0]));
	g.ndyn -= end;
	memmove(g.dyn, g.dyn + end, (size_t)g.ndyn * sizeof(g.dyn[0]));
	g_prev.ndyn = end, g_prev.nretired = g_nretired;
	g_prev.seq = g.batch.seq, g_prev.ndraws = g.batch.ndraws;
	memcpy(g_prev.tgt_lo, g.batch.tgt_lo, (size_t)g.batch.ntgt * 8);
	memcpy(g_prev.tgt_hi, g.batch.tgt_hi, (size_t)g.batch.ntgt * 8);
	memcpy(g_prev.pend_map, g.batch.pend_map, (size_t)g.batch.npend_map * 8);
	memcpy(g_prev.view_lo, g.batch.view_lo, (size_t)g.batch.nview * 8);
	memcpy(g_prev.view_hi, g.batch.view_hi, (size_t)g.batch.nview * 8);
	g_prev.nview = g.batch.nview, g.batch.nview = 0;
	memcpy(g_prev.pend_img, g.batch.pend_img, (size_t)g.batch.npend_img * 8);
	memcpy(g_prev.bo_hash, g.batch.bo_hash, sizeof(g_prev.bo_hash));
	g_prev.ntgt = g.batch.ntgt, g_prev.npend_map = g.batch.npend_map, g_prev.npend_img = g.batch.npend_img;
	g_prev.on = true;
	const NBo ib = g.ib;
	g.ib = g_prev.ib, g_prev.ib = ib;
	if (!++g.batch.seq) g.batch.seq = 1;
	g.batch.dyn_end = 0;
	g.batch.nbo = 0;
	memset(g.batch.bo_cat, 0, sizeof(g.batch.bo_cat));
	memset(g.batch.bo_hash, 0, sizeof(g.batch.bo_hash));
	g.batch.ib_bytes = 0;
	g_kick_off = 0;
	g_kick_draws = g.batch.ndraws;
	g.batch.ntgt = g.batch.npend_map = g.batch.npend_img = 0;
	g.batch.conflict_ver_tgt++, g.batch.conflict_ver_map++, g.batch.conflict_ver_img++, g_bcr_gen++;
	g_roll_n++;
	return true;
}
// Results of finished dispatches go to guest memory at the frame end. Those of the last two frames stay where they are:
// the next frame usually overwrites them, and writing them back would wait for the GPU.
static bool RollKeep(const CpImg* e);
static void RollWriteBack(void) {
	for (int i = 0; i < g_cp_n; i++) {
		CpBuf* b = &g.cp_buf[i];
		if (b->on && b->dirty && !b->direct) {
			char e[256] = "";
			if (BatchConflictMask(b->base, b->size) && FlushBatch(e, sizeof(e))) fprintf(stderr, "NATIVE-BATCH-FLUSH-FAIL %s\n", e);
			const double tb = NowUs();
			CpFlushBufEntry(b);
			if (&g_tl_on && g_tl_on) bcps_tl_add("wbbuf", b->base, tb);
		}
		CpImg* im = &g.cp_img[i];
		if (!im->on || !im->dirty) continue;
		if (im->held && g.batch.ndraws && (IN_BATCH(im->pend_seq) || (BatchConflictMask(im->base, im->guest_size) & 6))) continue;
		// Pictures that take turns (this frame's and the last ones') are rewritten every few frames: writing one back would
		// also make every copy of it be read again by the CPU, 15 ms a frame in Until Dawn.
		if (im->held && RollKeep(im)) continue;
		if (!im->held && g.batch.ndraws && BatchConflictMask(im->base, im->guest_size)) {
			char e[256] = "";
			if (FlushBatch(e, sizeof(e))) fprintf(stderr, "NATIVE-BATCH-FLUSH-FAIL %s\n", e);
		}
		const double   ti = NowUs();
		const uint64_t at = im->base;
		const bool     tiled = im->sw;
		CpFlushImgEntryAt(im, __LINE__);
		if (&g_tl_on && g_tl_on) bcps_tl_add(tiled ? "wbtiled" : "wbimg", at, ti);
	}
}
// The guest's mappings may have changed since the last frame end. The counter is raised around the change, before or after
// it, so the frames right after one read the maps as well.
static const uint64_t* g_ext_gen;
void bcps_native_set_maps_gen(const uint64_t* gen) { g_ext_gen = gen; }
static const BcpsMapLog* g_ext_log;
void bcps_native_set_maps_log(const BcpsMapLog* log) { g_ext_log = log; }
// Which of our mappings lie where the game's memory changed: only those are compared with the kernel's list again. Until 29 December every
// change made all of them be asked for, up to 4096 calls in the middle of a frame. The changes of the last four frames count each
// time: a range may be noted before the kernel has done it. False: not known, all of them.
static uint64_t g_mapslog_n[3]; // frames with changes, mappings asked for again, times everything was
static bool MapsMark(void) {
	static uint64_t from[4];
	static uint8_t  bits[1u << 17]; // a bit for each megabyte below 1 TB
	if (!g_ext_log || !g_ext_gen || !VmaCan()) return memset(from, 0, sizeof from), false;
	const uint64_t now = __atomic_load_n(g_ext_gen, __ATOMIC_ACQUIRE), old = from[0];
	from[0] = from[1], from[1] = from[2], from[2] = from[3], from[3] = now + 1;
	if (!old || now + 1 - old > BCPS_MAP_LOG / 2 || g_frame_no % 1024 == 0) return g_mapslog_n[2]++, false;
	if (now + 1 == old) return true;
	g_mapslog_n[0]++;
	for (int pass = 0; pass < 2; pass++) {
		for (uint64_t n = old - 1; n < now; n++) {
			const uint64_t lo = g_ext_log->at[n % BCPS_MAP_LOG].lo >> 20, h = g_ext_log->at[n % BCPS_MAP_LOG].hi;
			for (uint64_t b = lo; b < 1u << 20 && b << 20 < h; b++)
				if (pass) bits[b >> 3] = 0;
				else bits[b >> 3] |= (uint8_t)(1u << (b & 7));
		}
		if (pass) break;
		bool any = false;
		for (int i = 0; i < MAP_CACHE_MAX; i++) {
			NMapCache* const mc = &g.map_cache[i];
			if (!mc->on || !mc->dmem || mc->dmem_gen != g_dm.gen) continue;
			for (uint64_t b = mc->lo >> 20; b < 1u << 20 && b << 20 < mc->lo + mc->size; b++)
				if (bits[b >> 3] >> (b & 7) & 1) {
					mc->dmem_gen = 0, any = true, g_mapslog_n[1]++;
					break;
				}
		}
		if (any) g_map_gen++;
	}
	return true;
}
static uint64_t g_maps_reads;
static bool MapsMayHaveChanged(void) {
	static uint64_t seen, frame;
	static int      left = 4, on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_MAPS_GEN") && *getenv("BCPS_NATIVE_MAPS_GEN") == '1';
	if (!on || !g_ext_gen) return true;
	const uint64_t now = __atomic_load_n(g_ext_gen, __ATOMIC_ACQUIRE);
	if (now != seen || ++frame % 1024 == 0) seen = now, left = 4;
	if (!left) return false;
	left--;
	g_maps_reads++;
	return true;
}
static void GpuTlFrame(void);
static const char* CpImgName(const CpImg* e) {
	static char t[2][160];
	static int  k;
	k ^= 1;
	snprintf(t[k], sizeof(t[k]), "%#llx+%#llx %ux%ux%u bpe=%u mip=%u/%d recur=%u seen=%llu", (unsigned long long)e->base, (unsigned long long)e->guest_size, e->w, e->h, e->dz,
	         e->bpe, e->mip, e->single_mip, e->recur, (unsigned long long)e->seen_frame);
	return t[k];
}
static bool CpSay(void) { // BCPS_NATIVE_CP_SAY=FRAME: why copies of compute pictures go, in that frame (-N: every N frames)
	static int64_t at = -1, each;
	if (at < 0) {
		at = getenv("BCPS_NATIVE_CP_SAY") ? atoll(getenv("BCPS_NATIVE_CP_SAY")) : 0;
		if (at < 0) each = -at, at = 0;
	}
	return each ? g_frame_no % (uint64_t)each == 0 : at && g_frame_no == (uint64_t)at;
}
static void CpBaseline(void);
// Pictures written again and again within one frame only (made while a level loads): into the game's memory now.
static void CpBurstEnd(void) {
	if (!g.open) return;
	for (int i = 0; i < g_cp_n; i++) {
		CpImg* e = &g.cp_img[i];
		if (!e->on || !e->dirty || !e->held || !e->burst || e->recur >= CPQ_RECUR) continue;
		if (e->wgen && e->out_gen == e->wgen) { // the GPU has put it there, or will before anything that comes later
			e->dirty = e->held = e->full_ok = false, e->clean_sig_valid = false;
			CpDirtyChanged();
			continue;
		}
		if (CpSay()) fprintf(stderr, "NATIVE-CP-BURST %s burst=%u\n", CpImgName(e), e->burst);
		CpFlushImgEntry(e);
	}
}
static uint64_t g_nagain, g_again_no[24]; // 12..: finer
static uint64_t g_shcs_n, g_shcs_no[12];      // bcps_native_compute_short
static uint32_t g_again_put[8];
void bcps_native_frame_end(void) {
	double tp = NowUs();
	CpBurstEnd();
	tp = TlPart("fe.burst", tp);
	g_sig_frame++;
	GpuTlFrame();
	if (g.hash_persist) MemoCompact();
	DumpTarget();
	if (CpPhaseOn()) CpPhasePrint();
	g_gap_frame_seq++;
	const double now_end = NowUs();
	const double wall_ms = g_frame_last_end_us > 0 ? (now_end - g_frame_last_end_us) / 1000.0 : 0.0;
	if (!g_gap_diag) g_gap_diag = getenv("BCPS_NATIVE_GAP_DIAG") && *getenv("BCPS_NATIVE_GAP_DIAG") == '1';
	if (g_gap_diag && g_frame_last_end_us > 0 && g_gap_first_hook_us) {
		fprintf(stderr,
		        "NATIVE-FRAMEGAP frame=%llu wall=%.2f before=%.2f inside=%.2f after=%.2f hooks=%llu active=%.2f gaps=%.2f(by_draw=%.2f by_comp=%.2f) maxgap=%.2f ghist=%llu/%llu/%llu/%llu\n",
		        (unsigned long long)g.diag_frame, wall_ms, (g_gap_first_hook_us - g_frame_last_end_us) / 1000.0,
		        (g_gap_last_hook_us - g_gap_first_hook_us) / 1000.0,
		        (now_end - g_gap_last_hook_us) / 1000.0, g_gap_hooks, g_gap_active_us / 1000.0,
		        g_gap_gap_us / 1000.0, g_gap_by_draw_us / 1000.0, g_gap_by_comp_us / 1000.0,
		        g_gap_max_gap_us / 1000.0, g_gap_hist[0], g_gap_hist[1], g_gap_hist[2],
		        g_gap_hist[3]);
	}
	g_gap_first_hook_us = 0;
	g_gap_last_hook_us = 0;
	g_gap_prev_hook_end_us = 0;
	g_gap_active_us = g_gap_gap_us = g_gap_max_gap_us = g_gap_cur_start_us = 0;
	g_gap_by_draw_us = g_gap_by_comp_us = 0;
	g_gap_last_kind = 0;
	g_gap_draw_idx = g_gap_comp_idx = 0;
	g_gap_hooks = g_gap_gaps = 0;
	g_gap_hist[0] = g_gap_hist[1] = g_gap_hist[2] = g_gap_hist[3] = 0;
	g_frame_last_end_us = now_end;
	if (g.env_draw_timing)
		fprintf(stderr, "NATIVE-FRAMETIME frame=%llu wall_ms=%.2f exp=%d barriers=%llu saved=%llu cs=%llu side=%llu\n", (unsigned long long)g.diag_frame,
		        wall_ms, (int)(g_frame_no / 30 % 6), (unsigned long long)g_nbarrier, (unsigned long long)g_nsyncskip, (unsigned long long)g_npart, (unsigned long long)g_nside);
	if (g_frame_no % 300 == 0 && g_npart)
		fprintf(stderr, "NATIVE-SIDE dispatches=%llu side=%llu plain=%llu batch=%llu between=%llu sync=%llu kicked=%llu\n", (unsigned long long)g_npart, (unsigned long long)g_nside,
		        (unsigned long long)g_side_no[0], (unsigned long long)g_side_no[1], (unsigned long long)g_side_no[2], (unsigned long long)g_side_no[3], (unsigned long long)g_side_no[4]);
	memset(g_side_no, 0, sizeof(g_side_no));
	if (g_frame_no % 300 == 0 && g_npart) {
		fprintf(stderr, "NATIVE-SHORT-CS %llu, not:", (unsigned long long)g_shcs_n);
		for (int i = 0; i < 12; i++) fprintf(stderr, " %llu", (unsigned long long)g_shcs_no[i]);
		extern uint64_t bcps_mt_shcs_no[24] __attribute__((weak));
		fprintf(stderr, " builders:");
		for (int i = 0; bcps_mt_shcs_no && i < 24; i++) fprintf(stderr, " %llu", (unsigned long long)__atomic_exchange_n(&bcps_mt_shcs_no[i], 0, __ATOMIC_RELAXED));
		fputc('\n', stderr), g_shcs_n = 0, memset(g_shcs_no, 0, sizeof(g_shcs_no));
		fprintf(stderr, "NATIVE-AGAIN %llu, not:", (unsigned long long)g_nagain);
		for (int i = 0; i < 24; i++) fprintf(stderr, " %llu", (unsigned long long)g_again_no[i]);
		fprintf(stderr, " put:");
		for (int i = 0; i < 8; i++) fprintf(stderr, " %u", g_again_put[i]);
		memset(g_again_put, 0, sizeof(g_again_put));
		fputc('\n', stderr), g_nagain = 0, memset(g_again_no, 0, sizeof(g_again_no));
	}
	if (g_born_gpu | g_born_wait) {
		fprintf(stderr, "NATIVE-BORN frame=%llu %llu new targets began with what the GPU was still writing, %llu waited for it\n", (unsigned long long)g_frame_no, (unsigned long long)g_born_gpu, (unsigned long long)g_born_wait);
		g_born_gpu = g_born_wait = 0;
	}
	g_nbarrier = g_nsyncskip = g_npart = g_nside = 0;
	if (getenv("BCPS_NATIVE_TGDIAG")) {
		if (g.diag_frame >= 849) {
			for (int i = 0; i < g_tvdiag_n; i++) {
				const TgDiagEntry* e = &g_tvdiag[i];
				fprintf(stderr, "NATIVE-TVDIAG frame=%llu n=%u tg=%ux%u view=%ux%u bpe=%u kind=%u sw=%u slot=%u\n",
				        (unsigned long long)g.diag_frame, e->n, e->tgw, e->tgh, e->w, e->h, e->bpe, e->kind, e->sw,
				        e->extra);
			}
			for (int i = 0; i < g_rodiag_n; i++) {
				const TgDiagEntry* e = &g_rodiag[i];
				fprintf(stderr, "NATIVE-RODIAG frame=%llu n=%u tg=%ux%u size=%u bpe=%u kind=%u sw=%u\n",
				        (unsigned long long)g.diag_frame, e->n, e->tgw, e->tgh, e->w, e->bpe, e->kind, e->sw);
			}
		}
		g_tvdiag_n = g_rodiag_n = 0;
	}
	tp = TlPart("fe.stat", tp);
	const bool rolled = g.open && RollFrame();
	tp = TlPart("fe.roll", tp);
	if (!rolled) g_roll_no++;
	if (g.open && g.batch.ndraws && !rolled) {
		char berr[256] = "";
		if (FlushBatch(berr, sizeof(berr))) {
			fprintf(stderr, "NATIVE-BATCH-FLUSH-FAIL %s\n", berr[0] ? berr : "flush failed");
			g.poisoned = true;
		}
	}
	if (g.open && g.cp_enabled &&
	    (g.cp_flush_mode == 1 || g.cp_flush_mode == 2 || g.cp_flush_mode == 3 || g.cp_flush_mode == 4 ||
	     g.cp_flush_mode == 5)) {
		if (rolled) RollWriteBack();
		else CpFlushAll();
	}
	tp = TlPart(rolled ? "fe.wback" : "fe.flushall", tp);
	if (g_fence_n && g.env_draw_timing)
		fprintf(stderr, "NATIVE-FENCE frame=%llu fences=%llu dirty=%llu flushed=%llu us=%llu\n",
		        (unsigned long long)g.diag_frame, (unsigned long long)g_fence_n, (unsigned long long)g_fence_dirty_n,
		        (unsigned long long)g_fence_flush_n, (unsigned long long)g_fence_us);

	if (g.env_draw_timing && (g_blit_n || g_blit_fail))
		fprintf(stderr, "NATIVE-BLIT frame=%llu queued=%llu copies=%llu failed=%llu\n", (unsigned long long)g.diag_frame,
		        (unsigned long long)g_blit_n, (unsigned long long)g_blit_items, (unsigned long long)g_blit_fail);
	if (g.env_draw_timing && CpqOn())
		fprintf(stderr, "NATIVE-CPQ frame=%llu tuav=%llu queued=%llu discard=%llu buffers=%llu bind=%llu shape=%llu noentry=%llu recur=%llu content=%llu target=%llu dirty=%llu conflict=%llu prep=%llu room=%llu\n",
		        (unsigned long long)g.diag_frame, (unsigned long long)g_tuav_n, (unsigned long long)g_cpq_n, (unsigned long long)g_cpq_discard,
		        (unsigned long long)g_cpq_why[0], (unsigned long long)g_cpq_why[1], (unsigned long long)g_cpq_why[2],
		        (unsigned long long)g_cpq_why[3], (unsigned long long)g_cpq_why[4], (unsigned long long)g_cpq_why[5],
		        (unsigned long long)g_cpq_why[6], (unsigned long long)g_cpq_why[7], (unsigned long long)g_cpq_why[8],
		        (unsigned long long)g_cpq_why[9], (unsigned long long)g_cpq_why[10]);
	g_cpq_n = g_cpq_discard = g_tuav_n = 0;
	memset(g_cpq_why, 0, sizeof(g_cpq_why));
	g_frame_no++, g_frame_gen = g.content_gen;
	g_gen_frame[1] = g_gen_frame[0], g_gen_frame[0] = g.target_gen;
	if (g_ncomp) { // a place nobody has read for half a minute gives its memory back; one is looked at in each frame
		CompImg* const c = &g_comp[g_frame_no % (uint64_t)g_ncomp];
		if (c->bo.handle && c->frame + 1800 < g_frame_no && !BatchHasBo(c->bo.handle) && !(c->stage.handle && BatchHasBo(c->stage.handle))) {
			BoFree(&c->bo), BoFree(&c->stage);
			memset(c, 0, sizeof(*c)); // the oldest of all: the next new picture takes it
		}
	}
	CpBaseline();
	NpFrame();
	CpTiledTest();
	TexRefCompare();
	tp = TlPart("fe.np", tp);
	g_blit_n = g_blit_items = g_blit_fail = 0;
	g_fence_n = g_fence_dirty_n = g_fence_flush_n = g_fence_us = 0;
	const bool remap = MapsMayHaveChanged();
	const bool marked = MapsMark();
	if (g_frame_no % 1200 == 0)
		fprintf(stderr, "NATIVE-MAPS frame %llu: %llu frames after a change of the game's memory, %llu of our mappings asked for again, %llu times all of them, %llu calls\n", (unsigned long long)g_frame_no,
		        (unsigned long long)g_mapslog_n[0], (unsigned long long)g_mapslog_n[1], (unsigned long long)g_mapslog_n[2], (unsigned long long)__atomic_load_n(&g_vma_n, __ATOMIC_RELAXED));
	if (remap && !marked) g_dm.stale = true; // memfd mapping table is re-read on next use (once per frame)
	if (!g.env_maps_persist && remap) {
		g_maps_gen++;
		g.maps.valid = false;
		g.maps.overflow = false;
	}
	if (g.env_draw_timing) {
		DrawTiming* dt = &g.dt;
		if (dt->draws) {
			fprintf(stderr,
			        "NATIVE-DRAW-TIMING frame=%llu draws=%llu wait=%.1f ms hist=%llu/%llu/%llu/%llu/%llu/%llu/%llu/%llu",
			        (unsigned long long)g.diag_frame, (unsigned long long)dt->draws,
			        (double)dt->wait_us_sum / 1000.0, (unsigned long long)dt->hist[0],
			        (unsigned long long)dt->hist[1], (unsigned long long)dt->hist[2],
			        (unsigned long long)dt->hist[3], (unsigned long long)dt->hist[4],
			        (unsigned long long)dt->hist[5], (unsigned long long)dt->hist[6],
			        (unsigned long long)dt->hist[7]);
			fprintf(stderr, " prep=%.1f/%.1f/%.1f/%.1f ms cs=%.1f ms", (double)dt->spare_us / 1000.0,
			        (double)dt->code_us / 1000.0, (double)dt->copy_us / 1000.0, (double)dt->list_us / 1000.0,
			        (double)dt->cs_us / 1000.0);
			for (int i = 0; i < DRAW_SLOW_MAX && dt->slow[i].wait_us; i++)
				fprintf(stderr, " [#%u %.0fus vs%llx ps%llx n%d/%u%s ib%u nw%u nc%u ni%u %ux%u%s%s]", dt->slow[i].idx,
				        (double)dt->slow[i].wait_us, (unsigned long long)dt->slow[i].vs_hash,
				        (unsigned long long)dt->slow[i].ps_hash, dt->slow[i].nidx, dt->slow[i].ninst,
				        dt->slow[i].indexed ? "i" : "a", dt->slow[i].nib, dt->slow[i].nused,
				        dt->slow[i].ncol, dt->slow[i].nimages, dt->slow[i].w, dt->slow[i].h,
				        dt->slow[i].tess ? " tess" : "", dt->slow[i].geometry ? " geom" : "");
			fprintf(stderr, "\n");
			memset(dt, 0, sizeof(*dt));
		}
		if (g_nbdbg) {
			fprintf(stderr, "NATIVE-BATCH-DIAG frame=%llu", (unsigned long long)g.diag_frame);
			fprintf(stderr, " miss=new:%u/%lluK,view:%u/%lluK,data:%u/%lluK,layout:%u/%lluK", g_miss_n[0], (unsigned long long)(g_miss_b[0] >> 10), g_miss_n[1],
			        (unsigned long long)(g_miss_b[1] >> 10), g_miss_n[2], (unsigned long long)(g_miss_b[2] >> 10), g_miss_n[3], (unsigned long long)(g_miss_b[3] >> 10));
			for (int i = 0; i < 16 && g_cpf[i].line; i++) fprintf(stderr, " wb%d:%u/%llx", g_cpf[i].line, g_cpf[i].n, (unsigned long long)g_cpf[i].base);
			memset(g_cpf, 0, sizeof(g_cpf));
			fprintf(stderr, " lod=%u,%u,%u,%u,%u,%u,%u,%u/%lluK", g_miss_lod[0], g_miss_lod[1], g_miss_lod[2], g_miss_lod[3], g_miss_lod[4], g_miss_lod[5],
			        g_miss_lod[6], g_miss_lod[7], (unsigned long long)(g_miss_cut >> 10));
			memset(g_miss_lod, 0, sizeof(g_miss_lod));
			g_miss_cut = 0;
			fprintf(stderr, " imgs[%s ]", g_miss_say);
			g_miss_say[0] = 0;
			memset(g_miss_n, 0, sizeof(g_miss_n));
			memset(g_miss_b, 0, sizeof(g_miss_b));
			for (int bi = 0; bi < g_nbdbg; bi++) {
				const uint64_t cs_n = g_bdbg[bi].calls ? g_bdbg[bi].calls : 1;
				fprintf(stderr, " L%d:%llu/%llu/%.1fms/nbo%.0f/ib%.0fK/cs%.1f", g_bdbg[bi].line,
				        (unsigned long long)g_bdbg[bi].calls, (unsigned long long)g_bdbg[bi].draws,
				        g_bdbg[bi].wait_us / 1000.0, (double)g_bdbg[bi].nbo_sum / (double)cs_n,
				        (double)g_bdbg[bi].ib_sum / (double)cs_n / 1024.0, g_bdbg[bi].cs_us / 1000.0);
				fprintf(stderr, "/c0-6:%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f", g_bdbg[bi].cat_sum[0] / (double)cs_n,
				        g_bdbg[bi].cat_sum[1] / (double)cs_n, g_bdbg[bi].cat_sum[2] / (double)cs_n,
				        g_bdbg[bi].cat_sum[3] / (double)cs_n, g_bdbg[bi].cat_sum[4] / (double)cs_n,
				        g_bdbg[bi].cat_sum[5] / (double)cs_n, g_bdbg[bi].cat_sum[6] / (double)cs_n);
			}
			fprintf(stderr, " kick=%llu async=%llu adyn=%llu aw=%llu awsite=", (unsigned long long)g_kick_n, (unsigned long long)g_nasync_flush,
			        (unsigned long long)g_nasync_dyn, (unsigned long long)g_naw);
			if (!g_nawsite) fprintf(stderr, "-");
			for (int si = 0; si < g_nawsite; si++)
				fprintf(stderr, "%sL%d:%llu", si ? "," : "", g_awsite[si].line, (unsigned long long)g_awsite[si].n);
			fprintf(stderr, " part=%llu/%llu/%llu no=", (unsigned long long)g_part_cs, (unsigned long long)g_part_gds, (unsigned long long)g_part_draw);
			for (int pi = 0; pi < 8; pi++) fprintf(stderr, "%s%llu", pi ? "," : "", (unsigned long long)g_part_no[pi]);
			fprintf(stderr, " ranges=%llu", (unsigned long long)g_rmemo_hit), g_rmemo_hit = 0;
			fprintf(stderr, " isig=%llu/%llu", (unsigned long long)g_isig_hit, (unsigned long long)g_isig_miss), g_isig_hit = g_isig_miss = 0;
			fprintf(stderr, " memo=i%llu/%llu,t%llu/%llu,m%llu/%llu rows=%llu", (unsigned long long)g_imemo_hit, (unsigned long long)g_imemo_miss,
			        (unsigned long long)g_tmemo_hit, (unsigned long long)g_tmemo_miss, (unsigned long long)g_mfast_hit,
			        (unsigned long long)g_mfast_miss, (unsigned long long)g_rows_n);
			g_imemo_hit = g_imemo_miss = g_tmemo_hit = g_tmemo_miss = g_mfast_hit = g_mfast_miss = g_rows_n = 0;
			fprintf(stderr, " uni=%d:%llu/%llu/%llu/%llu", g_nuni, (unsigned long long)g_uni_adds, (unsigned long long)g_uni_hits, (unsigned long long)g_uni_drops, (unsigned long long)g_uni_stale);
			fprintf(stderr, " dma=%llu/%lluK", (unsigned long long)g_dma_n, (unsigned long long)(g_dma_b >> 10));
			fprintf(stderr, " tile=%llu/%llu/%llu sync=%llu/%llu/%llu yield=%llu", (unsigned long long)g_tile_in, (unsigned long long)g_tile_out, (unsigned long long)g_tile_no,
			        (unsigned long long)g_sync_out, (unsigned long long)g_sync_in, (unsigned long long)g_sync_no, (unsigned long long)g_yield);
		if (g_range_out) fprintf(stderr, "NATIVE-RANGE-OUT %llu pictures given to buffers by the GPU\n", (unsigned long long)g_range_out), g_range_out = 0;
			fprintf(stderr, " comp=%d:%llu(%llu again)/%llu/%llu no=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu", g_ncomp, (unsigned long long)g_comp_hits, (unsigned long long)g_comp_agains, (unsigned long long)g_comp_copies, (unsigned long long)g_comp_guest,
			        (unsigned long long)g_comp_no[0], (unsigned long long)g_comp_no[1], (unsigned long long)g_comp_no[2], (unsigned long long)g_comp_no[3], (unsigned long long)g_comp_no[4],
			        (unsigned long long)g_comp_no[5], (unsigned long long)g_comp_no[6], (unsigned long long)g_comp_no[7]);
			g_comp_hits = g_comp_agains = g_comp_copies = g_comp_guest = 0, memset(g_comp_no, 0, sizeof(g_comp_no));
			fprintf(stderr, " roll=%d:%llu/%llu/%.1fms", g_roll_why, (unsigned long long)g_roll_n, (unsigned long long)g_roll_no, g_roll_wait_us / 1000.0);
			g_roll_wait_us = 0;
			fprintf(stderr, " gout=%llu/%llu gdsmv=%llu cpfl=%llu cprel=%llu/%llu busy=%llu/%llu", (unsigned long long)g_gout_n, (unsigned long long)g_gout_no,
			        (unsigned long long)g_gds_moved, (unsigned long long)g_cp_flush_n,
			         (unsigned long long)g_cp_retire_n, (unsigned long long)g_cp_swap_n,
			        (unsigned long long)g_free_busy, (unsigned long long)g_evict_busy);
			g_cp_retire_n = g_cp_swap_n = g_gout_n = g_gout_no = 0;
			fprintf(stderr, " own=%llu/%llu/%llu under=%llu", (unsigned long long)g_tkill, (unsigned long long)g_trevive, (unsigned long long)g_cpdrop, (unsigned long long)g_cpunder);
			g_tkill = g_trevive = g_cpdrop = g_cpunder = 0;
			fprintf(stderr, " maps=%llu", (unsigned long long)g_maps_reads);
			g_maps_reads = 0;
			fprintf(stderr, " once=%llu/%llu full=%llu/%llu/%llu/%llu/%llu ntgt=%d", (unsigned long long)g_cponce, (unsigned long long)g_cponce_no, (unsigned long long)g_room_no[1], (unsigned long long)g_room_no[2], (unsigned long long)g_room_no[3], (unsigned long long)g_room_no[4],
			        (unsigned long long)g_room_no[5], g_prev.ntgt);
			fprintf(stderr, " way=%llu/%llu/%llu/%llu", (unsigned long long)g_over_n[0], (unsigned long long)g_over_n[1], (unsigned long long)g_over_n[2], (unsigned long long)g_over_n[3]);
			fprintf(stderr, " gclr=%llu/%llu reclaim=%llu/%.1fms imgwb=", (unsigned long long)g_gclr_n, (unsigned long long)g_gclr_no,
			        (unsigned long long)g_reclaim_n, g_reclaim_wait_us / 1000.0);
			g_gclr_n = g_gclr_no = 0;
			for (int li = 0; li < 64 && g_fi_line[li][0]; li++)
				fprintf(stderr, "%sL%u:%u", li ? "," : "", g_fi_line[li][0], g_fi_line[li][1]), g_fi_line[li][1] = 0;
			g_reclaim_n = g_reclaim_wait_us = 0;
			fprintf(stderr, " spin=%llu/%llu", (unsigned long long)g_spin_hits,
			        (unsigned long long)(g_spin_hits + g_spin_miss));
			if (g_dmem_env)
				fprintf(stderr, " dmem[map=%llu fb=%llu chunks=%d]", (unsigned long long)g_dm.n_map,
				        (unsigned long long)g_dm.n_fb, g_dm.nchunks);
			fprintf(stderr, "\n");
			g_dm.n_map = g_dm.n_fb = 0;
			g_spin_hits = g_spin_miss = 0;
			g_nasync_flush = g_nasync_dyn = g_naw = g_kick_n = 0;
			g_nawsite = 0;
			memset(g_awsite, 0, sizeof(g_awsite));
			memset(g_bdbg, 0, sizeof(g_bdbg));
			g_nbdbg = 0;
		}
		if (g_p_cpcopy_calls || g_p_cpfill_calls || g_p_ro_us || g_p_tv_hit_us || g_p_tv_miss_us) {
			fprintf(stderr,
			        "NATIVE-PROFILE frame=%llu cpcopy=%llu m%llu/%llu/%llu cpfill=%llu m%llu/%llu/%llu "
			        "cwrite_ro=%.1f(lin=%.1f[fn=%.1f new=%.1f fl=%.1f] part=%.1f/%llu roc[%llu/%llu/%llu/%llu]) lin=%.1f(%llu) buf=%.1f img=%.1f "
			        "tvhit=%.1f tvmiss=%.1f(lin=%.1f tex=%.1f cp=%.1f) ms\n",
			        (unsigned long long)g.diag_frame, (unsigned long long)g_p_cpcopy_calls,
			        (unsigned long long)g_p_cpcopy_mask[1], (unsigned long long)g_p_cpcopy_mask[2],
			        (unsigned long long)g_p_cpcopy_mask[4], (unsigned long long)g_p_cpfill_calls,
			        (unsigned long long)g_p_cpfill_mask[1], (unsigned long long)g_p_cpfill_mask[2],
			        (unsigned long long)g_p_cpfill_mask[4], g_p_ro_us / 1000.0, g_p_ro_lin_us / 1000.0,
			        g_p_lin_us / 1000.0, g_p_ro_new_us / 1000.0, g_p_ro_flush_us / 1000.0,
			        g_p_ro_part_us / 1000.0, (unsigned long long)g_p_ro_part_n,
			        (unsigned long long)g.ro_hits, (unsigned long long)g.ro_reuses, (unsigned long long)g.ro_news,
			        (unsigned long long)g.ro_fallbacks,
			        g_p_lin_us / 1000.0, (unsigned long long)g_p_lin_n, g_p_buf_us / 1000.0,
			        g_p_wi_us / 1000.0, g_p_tv_hit_us / 1000.0, g_p_tv_miss_us / 1000.0,
			        g_p_tv_lin_us / 1000.0, g_p_tv_tex_us / 1000.0, g_p_tv_copy_us / 1000.0);
			char linc_why_buf[512];
			fprintf(stderr,
			        "NATIVE-PROFILE2 frame=%llu sync[u=%.1f/%llu tile=%.1f/%llu copy=%.1f/%llu/%.1fMB drop=%.1f/%llu] "
			        "fb[lin=%.1f/%llu raw=%.1f/%llu gw=%.1f/%llu] fi[lin=%.1f/%llu tile=%.1f/%llu gw=%.1f/%llu] "
			        "cpw[bget=%.1f iparse=%.1f iget=%.1f idesc=%.1f] cpnew[b=%llu drop=%.1f alloc=%.1f fill=%.1f i=%llu drop=%.1f alloc=%.1f load=%.1f] "
			        "cpcopy[all=%.1f/%.1fMB drop=%.1f overlap=%.1f] "
			        "pt[get=%.1f/%llu cc=%.1f/%llu dc=%.1f/%llu lc=%.1f/%llu] "
			        "tvw[write=%.1f flush=%.1f] st[gather=%.1f flush=%.1f/%llu] bget[hit=%.1f slot=%.1f] "
			        "sy[scan=%.1f rep=%.1f fl=%.1f tfn=%.1f tfl=%.1f] gfill=%llu/%.1fMB "
			        "cc[n=%llu parse=%.1f mask=%.1f gw=%.1f mem=%.1f] brm=%.1f/%llu brl=%.1f/%llu "
			        "cst[%.1f/%llu %.1f/%llu r%llu n%llu p%llu a%.1f] bcr=%d/%u "
			        "dimg[direct=%.1f/%llu cp=%.1f/%llu cpbind=%.1f loop=%.1f] "
			        "chprep[code=%.1f ib=%.1f bo=%.1f n=%llu ne=%llu] ms "
			        "linc[n=%llu ly=%llu fb=%llu t=%.1fms why=%s] ldir[n=%llu fb=%llu]\n",
			        (unsigned long long)g.diag_frame, g_p_sync_u_us / 1000.0,
			        (unsigned long long)g_p_sync_u_n, g_p_sync_tile_us / 1000.0,
			        (unsigned long long)g_p_sync_tile_n, g_p_sync_copy_us / 1000.0,
			        (unsigned long long)g_p_sync_copy_n, g_p_sync_bytes / 1e6,
			        g_p_sync_drop_us / 1000.0, (unsigned long long)g_p_sync_drop_n, g_p_fb_lin_us / 1000.0,
			        (unsigned long long)g_p_fb_lin_n, g_p_fb_raw_us / 1000.0, (unsigned long long)g_p_fb_raw_n,
			        g_p_fb_gw_us / 1000.0, (unsigned long long)g_p_fb_gw_n, g_p_fi_lin_us / 1000.0,
			        (unsigned long long)g_p_fi_lin_n, g_p_fi_tile_us / 1000.0,
			        (unsigned long long)g_p_fi_tile_n, g_p_fi_gw_us / 1000.0,
			        (unsigned long long)g_p_fi_gw_n, g_p_cpbuf_get_us / 1000.0,
			        g_p_cpimg_parse_us / 1000.0, g_p_cpimg_get_us / 1000.0, g_p_cpimg_desc_us / 1000.0,
			        (unsigned long long)g_p_cpnew_buf_n, g_p_cpnew_buf_drop_us / 1000.0,
			        g_p_cpnew_buf_alloc_us / 1000.0, g_p_cpnew_buf_fill_us / 1000.0,
			        (unsigned long long)g_p_cpnew_img_n, g_p_cpnew_img_drop_us / 1000.0,
			        g_p_cpnew_img_alloc_us / 1000.0, g_p_cpnew_img_load_us / 1000.0,
			        g_p_cpcopy_total_us / 1000.0, g_p_cpcopy_bytes / 1e6, g_p_cpcopy_drop_us / 1000.0,
			        g_p_cpcopy_overlap_us / 1000.0, g_p_pt_get_us / 1000.0, (unsigned long long)g_p_pt_get_n,
			        g_p_pt_cc_us / 1000.0, (unsigned long long)g_p_pt_cc_n, g_p_pt_dc_us / 1000.0,
			        (unsigned long long)g_p_pt_dc_n, g_p_pt_lc_us / 1000.0, (unsigned long long)g_p_pt_lc_n,
			        g_p_tv_write_us / 1000.0, g_p_tv_flush_us / 1000.0, g_p_store_gather_us / 1000.0,
			        g_p_store_flush_us / 1000.0, (unsigned long long)g_p_store_n, g_p_bget_hit_us / 1000.0,
			        g_p_bget_slot_us / 1000.0, g_p_sync_scan_us / 1000.0, g_p_sync_rep_us / 1000.0,
			        g_p_sync_fl_us / 1000.0, g_p_sync_tilefn_us / 1000.0, g_p_sync_tilefl_us / 1000.0,
			        (unsigned long long)g_p_gpufill_n, g_p_gpufill_bytes / 1e6,
			        (unsigned long long)g_p_cpcopy_n, g_p_cpcopy_parse_us / 1000.0, g_p_cpcopy_mask_us / 1000.0,
			        g_p_cpcopy_gw_us / 1000.0, g_p_cpcopy_mem_us / 1000.0, g_p_bget_remove_us / 1000.0,
			        (unsigned long long)g_p_bget_remove_n, g_p_bget_reload_us / 1000.0,
			        (unsigned long long)g_p_bget_reload_n, g_p_cache_tiled_us / 1000.0,
			        (unsigned long long)g_p_cache_tiled_n, g_p_cache_other_us / 1000.0,
			        (unsigned long long)g_p_cache_other_n, (unsigned long long)g_p_st_reuse_n,
			        (unsigned long long)g_p_st_new_n, (unsigned long long)g_p_st_pool_n, g_p_st_alloc_us / 1000.0,
			        g_nbcr, g_bcr_built, g_p_img_direct_us / 1000.0,
			        (unsigned long long)g_p_img_direct_n, g_p_img_cpdirect_us / 1000.0,
			        (unsigned long long)g_p_img_cpdirect_n, g_p_img_cpbind_us / 1000.0,
			        g_p_img_loop_us / 1000.0, g_p_ch_code_us / 1000.0, g_p_ch_ib_us / 1000.0,
			        g_p_ch_bo_us / 1000.0, (unsigned long long)g_p_ch_n, (unsigned long long)g_p_ch_ne,
			        (unsigned long long)g_p_linc_n, (unsigned long long)g_p_linc_ly,
			        (unsigned long long)g_p_linc_fb, g_p_linc_us / 1000.0, LincWhyStr(linc_why_buf, sizeof(linc_why_buf)),
			        (unsigned long long)g_p_ldir_n, (unsigned long long)g_p_ldir_fb);
			fprintf(stderr,
			        "NATIVE-IWB frame=%llu all=%.1f/%llu drop=%.1f lin=%.1f tile=%.1f flush=%.1f "
			        "patch=%.1f/%llu d=%llu i=%llu nt=%llu fb=%llu fn=%llu ms\n",
			        (unsigned long long)g.diag_frame, g_p_iwb_all_us / 1000.0, (unsigned long long)g_p_iwb_n,
			        g_p_iwb_drop_us / 1000.0, g_p_iwb_lin_us / 1000.0, g_p_iwb_tile_us / 1000.0,
			        g_p_iwb_flush_us / 1000.0, g_p_iwb_patch_us / 1000.0, (unsigned long long)g_p_iwb_patch_n,
			        (unsigned long long)g_p_iwb_direct_n, (unsigned long long)g_p_iwb_indirect_n,
			        (unsigned long long)g_p_iwb_nt_n, (unsigned long long)g_p_iwb_fb_n,
			        (unsigned long long)g_p_iwb_flush_n);
			g_p_iwb_all_us = g_p_iwb_drop_us = g_p_iwb_lin_us = g_p_iwb_tile_us = g_p_iwb_flush_us = 0;
			g_p_iwb_patch_us = 0;
			g_p_iwb_n = g_p_iwb_direct_n = g_p_iwb_indirect_n = g_p_iwb_patch_n = g_p_iwb_nt_n = g_p_iwb_fb_n = 0;
			g_p_iwb_flush_n = 0;
			g_p_cpcopy_total_us = g_p_cpcopy_bytes = g_p_cpcopy_drop_us = g_p_cpcopy_overlap_us = 0;
			g_p_pt_get_us = g_p_pt_get_n = g_p_pt_cc_us = g_p_pt_cc_n = 0;
			g_p_pt_dc_us = g_p_pt_dc_n = g_p_pt_lc_us = g_p_pt_lc_n = 0;
			g_p_tv_write_us = g_p_tv_flush_us = g_p_store_gather_us = g_p_store_flush_us = g_p_store_n = 0;
			g_p_bget_hit_us = g_p_bget_slot_us = g_p_bget_evict_us = 0;
			g_p_sync_scan_us = g_p_sync_rep_us = g_p_sync_fl_us = g_p_sync_tilefn_us = g_p_sync_tilefl_us = 0;
			g_p_gpufill_n = g_p_gpufill_bytes = 0;
			g_p_cpcopy_n = g_p_cpcopy_parse_us = g_p_cpcopy_merge_us = g_p_cpcopy_mask_us = g_p_cpcopy_gw_us = g_p_cpcopy_mem_us = 0;
			g_p_bget_remove_us = g_p_bget_remove_n = 0;
			g_p_bget_reload_us = g_p_bget_reload_n = 0;
			g_p_cache_tiled_us = g_p_cache_other_us = g_p_cache_tiled_n = g_p_cache_other_n = 0;
			g_p_st_reuse_n = g_p_st_new_n = g_p_st_pool_n = g_p_st_alloc_us = 0;
			g_p_linc_n = g_p_linc_ly = g_p_linc_fb = g_p_linc_us = 0;
			memset(g_linc_why, 0, sizeof(g_linc_why));
			g_p_ldir_n = g_p_ldir_fb = 0;
			memset(g_linc_dropsite, 0, sizeof(g_linc_dropsite));
			g_p_cpnew_buf_n = g_p_cpnew_buf_drop_us = g_p_cpnew_buf_alloc_us = g_p_cpnew_buf_fill_us = 0;
			g_p_cpnew_img_n = g_p_cpnew_img_drop_us = g_p_cpnew_img_alloc_us = g_p_cpnew_img_load_us = 0;
			g_p_sync_u_us = g_p_sync_u_n = g_p_sync_tile_us = g_p_sync_tile_n = 0;
			g_p_sync_copy_us = g_p_sync_copy_n = g_p_sync_drop_us = g_p_sync_drop_n = g_p_sync_bytes = 0;
			g_p_fb_lin_us = g_p_fb_lin_n = g_p_fb_raw_us = g_p_fb_raw_n = g_p_fb_gw_us = g_p_fb_gw_n = 0;
			g_p_fi_lin_us = g_p_fi_lin_n = g_p_fi_tile_us = g_p_fi_tile_n = g_p_fi_gw_us = g_p_fi_gw_n = 0;
			g_p_cpbuf_get_us = g_p_cpimg_parse_us = g_p_cpimg_get_us = g_p_cpimg_desc_us = 0;
			memset(g_p_cpcopy_mask, 0, sizeof(g_p_cpcopy_mask));
			memset(g_p_cpfill_mask, 0, sizeof(g_p_cpfill_mask));
			g_p_cpcopy_calls = g_p_cpfill_calls = 0;
			g_p_ro_us = g_p_lin_us = g_p_lin_n = g_p_buf_us = g_p_wi_us = 0;
			g_p_tv_hit_us = g_p_tv_miss_us = 0;
			g_p_img_direct_us = g_p_img_cpdirect_us = g_p_img_cpbind_us = g_p_img_loop_us = 0;
			g_p_img_direct_n = g_p_img_cpdirect_n = 0;
			g_p_ch_code_us = g_p_ch_ib_us = g_p_ch_bo_us = g_p_ch_n = g_p_ch_ne = 0;
			g_p_tv_lin_us = g_p_tv_tex_us = g_p_tv_copy_us = 0;
			g_p_ro_lin_us = g_p_ro_part_us = g_p_ro_part_n = 0;
			g_p_ro_new_us = g_p_ro_flush_us = 0;
		}
		g.diag_frame++;
	}
	if (!g.hash_persist) {
		g.memo_gen++;
		if (!g.memo_gen) {
			memset(g.memo, 0, sizeof(g.memo));
			g.memo_gen = 1;
		}
	}
	TlPart("fe.rest", tp);
}

static void CacheClear(void) {
	for (int i = 0; i < IMG_CACHE_MAX; i++) {
		if (g.img_cache[i].on && g.img_cache[i].slab < 0) BoFree(&g.img_cache[i].bo);
		memset(&g.img_cache[i], 0, sizeof(g.img_cache[i]));
	}
	g_slabs_go = true;
	for (int i = 0; i < g_n_img_slabs; i++) BoFree(&g_img_slabs[i]);
	g_slabs_go = false;
	g_n_img_slabs = 0;
	for (int i = 0; i < g_ncpool; i++) BoFree(&g_cpool[i]);
	g_ncpool = 0;
	g_cpool_bytes = 0;
	for (int i = 0; i < CACHE_BUCKETS; i++) g.cache_buckets[i] = -1;
	for (int i = 0; i < IMG_CACHE_MAX; i++) g.cache_pos[i] = -1;
	g.cache_nactive = 0;
	for (int i = 0; i < HASH_MEMO_MAX; i++) g.memo_pos[i] = -1;
	g.memo_nactive = 0;
	RiReset();
	g.ncache_free = 0;
	g.cache_bump = CACHE_VA;
}

// The active lists keep each entry's guest range next to its index: a scan reads two dense arrays instead of
// thousands of large entries, and the 64 KB chunk index follows every change (it was rebuilt whole after each one).
static uint64_t g_ca_lo[IMG_CACHE_MAX], g_ca_hi[IMG_CACHE_MAX];
static uint64_t g_ma_lo[HASH_MEMO_MAX], g_ma_hi[HASH_MEMO_MAX];
static void ActiveRange(uint64_t base, uint64_t size, uint64_t* lo, uint64_t* hi) {
	if (!size) size = 1;
	*lo = base, *hi = base + size < base ? UINT64_MAX : base + size;
	if (!base) *hi = *lo; // never matches
}

static void CacheActiveAdd(int i) {
	if (g.cache_pos[i] >= 0) return;
	const int n = g.cache_nactive++;
	g.cache_pos[i] = n;
	g.cache_active[n] = i;
	ActiveRange(g.img_cache[i].base, g.img_cache[i].tiling.size, &g_ca_lo[n], &g_ca_hi[n]);
	RiSpan(g_ca_lo[n], g_ca_hi[n], true);
}

static void CacheActiveDel(int i) {
	const int p = g.cache_pos[i];
	if (p < 0) return;
	RiSpan(g_ca_lo[p], g_ca_hi[p], false);
	const int n = --g.cache_nactive, last = g.cache_active[n];
	g.cache_active[p] = last;
	g_ca_lo[p] = g_ca_lo[n], g_ca_hi[p] = g_ca_hi[n];
	g.cache_pos[last] = p;
	g.cache_pos[i] = -1;
}

static void MemoActiveAdd(int i) {
	if (g.memo_pos[i] >= 0) return;
	const int n = g.memo_nactive++;
	g.memo_pos[i] = n;
	g.memo_active[n] = i;
	ActiveRange(g.memo[i].base, g.memo[i].tiling.size, &g_ma_lo[n], &g_ma_hi[n]);
	RiSpan(g_ma_lo[n], g_ma_hi[n], true);
}

static void MemoActiveDel(int i) {
	const int p = g.memo_pos[i];
	if (p < 0) return;
	RiSpan(g_ma_lo[p], g_ma_hi[p], false);
	const int n = --g.memo_nactive, last = g.memo_active[n];
	g.memo_active[p] = last;
	g_ma_lo[p] = g_ma_lo[n], g_ma_hi[p] = g_ma_hi[n];
	g.memo_pos[last] = p;
	g.memo_pos[i] = -1;
}

// Small guest writes (CP copy rows, compute outputs) almost never overlap a cached texture; the chunk index rejects
// them without a scan. After too many different chunks it starts again from the lists.
static void CacheRangeIndexEnsure(void) {
	if (!g_ri_stale) return;
	RiReset();
	for (int n = 0; n < g.cache_nactive; n++) RiSpan(g_ca_lo[n], g_ca_hi[n], true);
	for (int n = 0; n < g.memo_nactive; n++) RiSpan(g_ma_lo[n], g_ma_hi[n], true);
	if (g_ri_stale) g_ri_over = true;
}
static bool CacheRangeIndexAny(uint64_t lo, uint64_t hi) { return RiAny(lo, hi); }

static void MapCacheClear(void) {
	for (int i = 0; i < MAP_CACHE_MAX; i++) {
		if (g.map_cache[i].on) BoFree(&g.map_cache[i].bo);
		memset(&g.map_cache[i], 0, sizeof(g.map_cache[i]));
	}
}

static uint64_t Rotl64(uint64_t x, uint32_t k) { return (x << k) | (x >> (64 - k)); }

static uint64_t HashBytes(const void* p, size_t n) {
	const uint8_t* b = p;
	uint64_t h0 = 0x9e3779b97f4a7c15ull ^ n, h1 = 0xbf58476d1ce4e5b9ull, h2 = 0x94d049bb133111ebull,
	         h3 = 0xd6e8feb86659fd93ull;
	const uint64_t p1 = 0x9e3779b185ebca87ull, p2 = 0xc2b2ae3d27d4eb4full;
	while (n >= 32) {
		uint64_t v0, v1, v2, v3;
		memcpy(&v0, b, 8);
		memcpy(&v1, b + 8, 8);
		memcpy(&v2, b + 16, 8);
		memcpy(&v3, b + 24, 8);
		h0 = Rotl64(h0 ^ (v0 * p1), 13) * p2;
		h1 = Rotl64(h1 ^ (v1 * p2), 17) * p1;
		h2 = Rotl64(h2 ^ (v2 * p1), 19) * p2;
		h3 = Rotl64(h3 ^ (v3 * p2), 23) * p1;
		b += 32;
		n -= 32;
	}
	uint64_t h = h0 ^ Rotl64(h1, 11) ^ Rotl64(h2, 29) ^ Rotl64(h3, 41);
	while (n >= 8) {
		uint64_t v;
		memcpy(&v, b, 8);
		h ^= v * p1;
		h = Rotl64(h, 27) * p2;
		b += 8;
		n -= 8;
	}
	while (n--) {
		h ^= *b++;
		h *= 0x100000001b3ull;
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return h;
}

// Persistent pool for large content hashes (parallel image hashing across CPU cores).
#define HP_MAX 16
static pthread_mutex_t g_hp_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_hp_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_hp_done_c = PTHREAD_COND_INITIALIZER;
static int g_hp_init, g_hp_stop, g_hp_total = 1;
static pthread_t g_hp_th[HP_MAX];
static uint64_t g_hp_gen;
static const uint8_t* g_hp_src;
static size_t g_hp_len, g_hp_chunk;
static uint32_t g_hp_nchunks, g_hp_active, g_hp_remaining;
static uint64_t g_hp_hashes[HP_MAX];

static void* HashWorker(void* arg) {
	const int id = (int)(intptr_t)arg;
	pthread_mutex_lock(&g_hp_mu);
	uint64_t seen = 0;
	for (;;) {
		while (!g_hp_stop && g_hp_gen == seen) pthread_cond_wait(&g_hp_start, &g_hp_mu);
		if (g_hp_stop) break;
		seen = g_hp_gen;
		const uint8_t* src = g_hp_src;
		const size_t len = g_hp_len, chunk = g_hp_chunk;
		const uint32_t nchunks = g_hp_nchunks, active = g_hp_active, total = (uint32_t)g_hp_total;
		if ((uint32_t)id < active) {
			pthread_mutex_unlock(&g_hp_mu);
			for (uint32_t idx = (uint32_t)id; idx < nchunks; idx += total) {
				const size_t off = (size_t)idx * chunk;
				const size_t n = len - off < chunk ? len - off : chunk;
				g_hp_hashes[idx] = HashBytes(src + off, n);
			}
			pthread_mutex_lock(&g_hp_mu);
			if (--g_hp_remaining == 0) pthread_cond_signal(&g_hp_done_c);
		}
	}
	pthread_mutex_unlock(&g_hp_mu);
	return NULL;
}

static void HashPoolStop(void) {
	pthread_mutex_lock(&g_hp_mu);
	if (!g_hp_init) {
		pthread_mutex_unlock(&g_hp_mu);
		return;
	}
	g_hp_stop = 1;
	g_hp_gen++;
	pthread_cond_broadcast(&g_hp_start);
	pthread_mutex_unlock(&g_hp_mu);
	for (int i = 1; i < g_hp_total; i++) pthread_join(g_hp_th[i], NULL);
	pthread_mutex_lock(&g_hp_mu);
	g_hp_init = 0;
	g_hp_stop = 0;
	g_hp_total = 1;
	g_hp_gen = 0;
	pthread_mutex_unlock(&g_hp_mu);
}

static uint64_t HashBytesParallel(const void* p, size_t n) {
	if (n < (512u * 1024u)) return HashBytes(p, n);
	SLOW_SCOPE("hash", n >> 10);
	int want = 8;
	const char* env = getenv("BCPS_HASH_THREADS");
	if (env && atoi(env) > 0) want = atoi(env);
	const long nc = sysconf(_SC_NPROCESSORS_ONLN);
	if (nc > 0 && want > nc) want = (int)nc;
	if (want < 2) return HashBytes(p, n);
	if (want > HP_MAX) want = HP_MAX;
	pthread_mutex_lock(&g_hp_mu);
	if (!g_hp_init) {
		g_hp_init = 1;
		g_hp_total = 1;
		for (int i = 1; i < want; i++) {
			if (pthread_create(&g_hp_th[i], NULL, HashWorker, (void*)(intptr_t)i)) break;
			g_hp_total++;
		}
	}
	const uint32_t total = (uint32_t)g_hp_total;
	if (total <= 1) {
		pthread_mutex_unlock(&g_hp_mu);
		return HashBytes(p, n);
	}
	size_t chunk = (n + total - 1) / total;
	chunk = (chunk + 63u) & ~(size_t)63u;
	if (!chunk) chunk = n;
	const uint32_t nchunks = (uint32_t)((n + chunk - 1) / chunk);
	if (nchunks <= 1) {
		pthread_mutex_unlock(&g_hp_mu);
		return HashBytes(p, n);
	}
	g_hp_src = (const uint8_t*)p;
	g_hp_len = n;
	g_hp_chunk = chunk;
	g_hp_nchunks = nchunks;
	g_hp_active = nchunks < total ? nchunks : total;
	g_hp_remaining = g_hp_active;
	g_hp_gen++;
	pthread_cond_broadcast(&g_hp_start);
	pthread_mutex_unlock(&g_hp_mu);
	for (uint32_t idx = 0; idx < nchunks; idx += total) {
		const size_t off = (size_t)idx * chunk;
		const size_t cnt = n - off < chunk ? n - off : chunk;
		g_hp_hashes[idx] = HashBytes((const uint8_t*)p + off, cnt);
	}
	pthread_mutex_lock(&g_hp_mu);
	if (--g_hp_remaining > 0)
		while (g_hp_remaining > 0) pthread_cond_wait(&g_hp_done_c, &g_hp_mu);
	pthread_mutex_unlock(&g_hp_mu);
	uint64_t h = 0x243f6a8885a308d3ull ^ (uint64_t)n;
	for (uint32_t i = 0; i < nchunks; i++) h = Rotl64(h ^ g_hp_hashes[i], 27) * 0x9e3779b185ebca87ull;
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return h;
}

static uint64_t MemoKeyHash(uint64_t base, const uint32_t sharp[8], const GcnTiling* tl) {
	uint64_t h = 0x9e3779b97f4a7c15ull ^ base;
	for (int i = 0; i < 8; i++) {
		h ^= sharp[i];
		h *= 0x100000001b3ull;
	}
	const uint8_t* p = (const uint8_t*)tl;
	size_t n = sizeof(*tl);
	while (n >= 8) {
		uint64_t v;
		memcpy(&v, p, 8);
		h ^= v;
		h *= 0x9e3779b185ebca87ull;
		p += 8;
		n -= 8;
	}
	while (n--) {
		h ^= *p++;
		h *= 0x100000001b3ull;
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return h;
}

// 16 evenly spaced 8-byte probes: cheap change detector for a per-frame texture-hash memo. A texture
// rewritten in place changes many lines, so a probe mismatch forces a full re-hash; the full content hash
// remains the key, only unchanged-looking images reuse the frame hash.
static uint64_t MemoSig(const uint8_t* p, uint64_t size) {
	uint64_t h = 0x243f6a8885a308d3ull ^ size;
	const int N = g.hash_persist ? 32 : 16;
	// Probe i is at i * (size - 8) / (N - 1), rounded down to 8: one division here, and all lines asked for at once.
	uint64_t       at[32];
	const uint64_t span = size > 8 ? size - 8 : 0, step = span / (uint64_t)(N - 1), rest = span % (uint64_t)(N - 1);
	for (uint64_t i = 0, off = 0, r = 0; i < (uint64_t)N; i++) {
		at[i] = off & ~(uint64_t)7;
		if (at[i] + 8 > size) at[i] = size - 8;
		__builtin_prefetch(p + at[i], 0, 3);
		off += step, r += rest;
		if (r >= (uint64_t)(N - 1)) r -= (uint64_t)(N - 1), off++;
	}
	for (int i = 0; i < N; i++) {
		uint64_t v;
		memcpy(&v, p + at[i], 8);
		h = Rotl64(h ^ v, 23) * 0x9e3779b185ebca87ull;
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return h;
}

static bool MemoLookup(uint64_t base, const uint32_t sharp[8], const GcnTiling* tl, uint64_t sig, uint64_t* out) {
	if (!g.memo_gen) return false;
	const uint64_t kh = MemoKeyHash(base, sharp, tl);
	uint32_t idx = (uint32_t)kh & (HASH_MEMO_MAX - 1);
	for (int probe = 0; probe < HASH_MEMO_MAX; probe++) {
		const NHMemoEntry* e = &g.memo[idx];
		if (e->gen != g.memo_gen) return false;
		if (e->base == base && !memcmp(e->sharp, sharp, sizeof(e->sharp)) &&
		    !memcmp(&e->tiling, tl, sizeof(*tl))) {
			if (e->sig != sig) return false;
			*out = e->hash;
			return true;
		}
		idx = (idx + 1) & (HASH_MEMO_MAX - 1);
	}
	return false;
}

static void MemoStore(uint64_t base, const uint32_t sharp[8], const GcnTiling* tl, uint64_t sig, uint64_t hash) {
	if (!g.memo_gen) return;
	const uint64_t kh = MemoKeyHash(base, sharp, tl);
	uint32_t idx = (uint32_t)kh & (HASH_MEMO_MAX - 1);
	for (int probe = 0; probe < HASH_MEMO_MAX; probe++) {
		NHMemoEntry* e = &g.memo[idx];
		if (e->gen != g.memo_gen || (e->base == base && !memcmp(e->sharp, sharp, sizeof(e->sharp)) &&
		                             !memcmp(&e->tiling, tl, sizeof(*tl)))) {
			e->gen = g.memo_gen;
			e->base = base;
			memcpy(e->sharp, sharp, sizeof(e->sharp));
			e->tiling = *tl;
			e->sig = sig;
			e->hash = hash;
			return;
		}
		idx = (idx + 1) & (HASH_MEMO_MAX - 1);
	}
}

// Persistent hash memo (BCPS_NATIVE_HASH_PERSIST): an open-addressed table kept across frames. The 32-probe
// signature is compared again every frame, so an in-place CPU change that touches any probe re-hashes; known
// GPU/compute writes drop matching entries via CacheDropViewsRange. Deleted entries leave a tombstone (gen 2).
// BCPS_NATIVE_SIG_FRAME (default 1): a texture's signature is compared with guest memory once a frame, not for every
// draw that samples it. Writes the runtime knows of (GPU, CP, compute, noted guest writes) drop the memo entry at
// once as before; only a CPU write the game makes without telling anyone is seen one frame later.
static bool MemoLookupFrame(uint64_t base, const uint32_t sharp[8], const GcnTiling* tl, uint64_t size, uint64_t* sig,
                            uint64_t* out) {
	static int on = -1;
	if (on < 0) on = !getenv("BCPS_NATIVE_SIG_FRAME") || *getenv("BCPS_NATIVE_SIG_FRAME") != '0';
	uint32_t idx = (uint32_t)MemoKeyHash(base, sharp, tl) & (HASH_MEMO_MAX - 1);
	NHMemoEntry* e = NULL;
	for (int probe = 0; probe < HASH_MEMO_MAX; probe++, idx = (idx + 1) & (HASH_MEMO_MAX - 1)) {
		NHMemoEntry* c = &g.memo[idx];
		if (c->gen == 0) break;
		if (c->gen == 1 && c->base == base && !memcmp(c->sharp, sharp, sizeof(c->sharp)) &&
		    !memcmp(&c->tiling, tl, sizeof(*tl))) {
			e = c;
			break;
		}
	}
	if (!e || !on || e->sig_frame != g_sig_frame) {
		*sig = MemoSig((const uint8_t*)(uintptr_t)base + GcnFirstByte(tl), size - GcnFirstByte(tl));
		if (!e || e->sig != *sig) return false;
		e->sig_frame = g_sig_frame;
	}
	e->stamp = ++g.memo_stamp;
	*out = e->hash;
	return true;
}

// Dropped entries leave tombstones that lengthen every probe; between frames a table with many of them is packed again.
static int  g_memo_tombs;
static void MemoCompact(void) {
	// A game that streams its textures leaves entries it never asks for again. They filled the table, and a look for
	// something new then went through all of it: at 3/8 full those not seen for 300 frames go, or the older half.
	const bool full = g.memo_nactive > HASH_MEMO_MAX / 8 * 3;
	if (g_memo_tombs < HASH_MEMO_MAX / 8 && !full) return;
	const int    n = g.memo_nactive;
	int          fresh = 0;
	for (int i = 0; full && i < n; i++) fresh += g.memo[g.memo_active[i]].sig_frame + 300 >= g_sig_frame;
	uint64_t least = 0;
	if (full && fresh > HASH_MEMO_MAX / 8 * 2) { // all of them fresh: by the average of the stamps
		double sum = 0;
		for (int i = 0; i < n; i++) sum += (double)g.memo[g.memo_active[i]].stamp;
		least = (uint64_t)(sum / n);
	}
	NHMemoEntry* tmp = malloc((size_t)(n ? n : 1) * sizeof(*tmp));
	if (!tmp) return;
	int k = 0;
	for (int i = 0; i < n; i++)
		if (g.memo[g.memo_active[i]].gen == 1 && (!full || (least ? g.memo[g.memo_active[i]].stamp >= least : g.memo[g.memo_active[i]].sig_frame + 300 >= g_sig_frame)))
			tmp[k++] = g.memo[g.memo_active[i]];
	while (g.memo_nactive) MemoActiveDel(g.memo_active[g.memo_nactive - 1]);
	memset(g.memo, 0, sizeof(g.memo));
	g_memo_tombs = 0;
	for (int i = 0; i < k; i++) {
		uint32_t idx = (uint32_t)MemoKeyHash(tmp[i].base, tmp[i].sharp, &tmp[i].tiling) & (HASH_MEMO_MAX - 1);
		while (g.memo[idx].gen) idx = (idx + 1) & (HASH_MEMO_MAX - 1);
		g.memo[idx] = tmp[i];
		MemoActiveAdd((int)idx);
	}
	free(tmp);
}

static void MemoStorePersistent(uint64_t base, const uint32_t sharp[8], const GcnTiling* tl, uint64_t sig,
                                uint64_t hash) {
	const uint64_t kh = MemoKeyHash(base, sharp, tl);
	uint32_t idx = (uint32_t)kh & (HASH_MEMO_MAX - 1);
	uint32_t first_tomb = UINT32_MAX, victim = UINT32_MAX;
	uint64_t oldest = UINT64_MAX;
	uint32_t target = UINT32_MAX;
	for (int probe = 0; probe < HASH_MEMO_MAX; probe++) {
		NHMemoEntry* e = &g.memo[idx];
		if (e->gen == 1 && e->base == base && !memcmp(e->sharp, sharp, sizeof(e->sharp)) &&
		    !memcmp(&e->tiling, tl, sizeof(*tl))) {
			target = idx;
			break;
		}
		if (e->gen == 2) {
			if (first_tomb == UINT32_MAX) first_tomb = idx;
		} else if (e->gen == 0) {
			target = first_tomb != UINT32_MAX ? first_tomb : idx;
			break;
		} else if (e->stamp < oldest) {
			oldest = e->stamp;
			victim = idx;
		}
		idx = (idx + 1) & (HASH_MEMO_MAX - 1);
	}
	if (target == UINT32_MAX) target = first_tomb != UINT32_MAX ? first_tomb : (victim != UINT32_MAX ? victim : 0);
	NHMemoEntry* e = &g.memo[target];
	const uint32_t old_gen = e->gen;
	e->gen = 1;
	e->base = base;
	memcpy(e->sharp, sharp, sizeof(e->sharp));
	e->tiling = *tl;
	e->sig = sig;
	e->hash = hash;
	e->stamp = ++g.memo_stamp;
	e->sig_frame = g_sig_frame;
	if (old_gen == 1) MemoActiveDel(target); // an evicted entry covered another range
	if (old_gen == 2) g_memo_tombs--;
	MemoActiveAdd(target);
}

static void ReleaseShadow(NBo* b);
static void HashPoolStop(void);

static void ClearDyn(void) {
	for (int i = 0; i < g.ndyn; i++) ReleaseShadow(&g.dyn[i]);
	g.ndyn = 0;
}

static bool Mapped(uint64_t va, uint64_t bytes) {
	va &= 0xffffffffffffull;
	if (va + bytes < va) return false;
#define CHK(b)                                                                                                       \
	do {                                                                                                             \
		if ((b).handle && va >= ((b).va & 0xffffffffffffull) &&                                                      \
		    va + bytes <= ((b).va & 0xffffffffffffull) + (b).size)                                                   \
			return true;                                                                                             \
	} while (0)
	CHK(g.ib);
	CHK(g.vs);
	CHK(g.ps);
	CHK(g.table);
	CHK(g.fence);
	CHK(g.spare);
	CHK(g.nullimg);
	CHK(g.gds);
	for (int ai = 0; ai < g.ntargets_active; ai++) CHK(g.targets[g.targets_active[ai]].bo);
	for (int i = 0; i < IMG_CACHE_MAX; i++)
		if (g.img_cache[i].on) CHK(g.img_cache[i].bo);
	for (int i = 0; i < MAP_CACHE_MAX; i++)
		if (g.map_cache[i].on) CHK(g.map_cache[i].bo);
	for (int i = 0; i < g_cp_n; i++) {
		if (g.cp_buf[i].on) CHK(g.cp_buf[i].bo);
		if (g.cp_img[i].on) CHK(g.cp_img[i].bo);
	}
	for (int i = 0; i < g.ndyn; i++) CHK(g.dyn[i]);
#undef CHK
	return false;
}

// Image descriptors without a copy must lie inside one mapped BO. On a miss, report where the range starts and
// ends relative to the mapped BOs (diagnostic for "image outside guest memory"; first 24 misses only).
static void GuestOkMiss(uint64_t va, uint64_t bytes) {
	static int shown;
	if (shown >= 24) return;
	shown++;
	uint64_t s0 = 0, z0 = 0, s1 = 0, z1 = 0;
	const uint64_t v = va & 0xffffffffffffull, e = v + bytes - 1;
	for (int i = 0; i < MAP_CACHE_MAX; i++) {
		if (!g.map_cache[i].on) continue;
		const uint64_t b = g.map_cache[i].bo.va & 0xffffffffffffull, z = g.map_cache[i].bo.size;
		if (v >= b && v < b + z) s0 = b, z0 = z;
		if (e >= b && e < b + z) s1 = b, z1 = z;
	}
	fprintf(stderr, "NATIVE-GUESTOK miss va=%#llx bytes=%#llx end=%#llx start_map=%#llx+%#llx end_map=%#llx+%#llx\n",
	        (unsigned long long)v, (unsigned long long)bytes, (unsigned long long)(e + 1), (unsigned long long)s0,
	        (unsigned long long)z0, (unsigned long long)s1, (unsigned long long)z1);
}
static int g_draw_maps[MAP_CACHE_MAX]; // tentative definitions; the real ones are with MapMarkUsed
static int g_ndraw_maps;
// Map-cache BOs sit at their guest addresses in 1 MiB blocks, so a linear image that crosses a block
// boundary is still one contiguous GPU range. Accept it when consecutive map entries cover it and every one
// of them is already in this draw's/dispatch's BO list (MapMarkUsed: last_use == g.target_gen); a block
// outside the list would page-fault the GPU (see M153).
static bool MappedByUsedMaps(uint64_t va, uint64_t bytes) {
	uint64_t at = va & 0xffffffffffffull;
	const uint64_t end = at + bytes;
	if (end < at) return false;
	// A long range that this batch had already is not marked again block by block (RangeKnown): without this every reader but the first
	// of a picture over 2 MB that is read in place got the null image.
	for (int i = 0; i < g_nrmemo_new; i++)
		if (at >= g_rmemo_new[i].lo && end <= g_rmemo_new[i].hi) return true;
	for (int guard = 0; at < end && guard < 64; guard++) {
		bool found = false;
		for (int ii = 0; ii < g_ndraw_maps; ii++) {
			const NMapCache* e = &g.map_cache[g_draw_maps[ii]];
			if (!e->on || !e->bo.handle || e->last_use != g.target_gen) continue;
			const uint64_t b = e->bo.va & 0xffffffffffffull;
			if (at >= b && at < b + e->bo.size) {
				at = b + e->bo.size;
				found = true;
				break;
			}
		}
		if (!found) return false;
	}
	return at >= end;
}
// BCPS_NATIVE_TRACE_RANGE=<hex base>:<hex size>:<frame>: every use of that guest range in one frame (0: in the one BCPS_NATIVE_LIST shows).
// The file DIR/rt (DIR as in BCPS_NATIVE_LIST) with "BASE SIZE" (hex) sets the range while the game runs, every frame, only
// what writes there; "0 0" ends it.
static uint64_t g_list_frame = ~0ull;
static bool     g_rt_live;
static bool RangeTrace(uint64_t base, uint64_t size) {
	static uint64_t rb, rs, rf, seen = ~0ull;
	static int on = -1;
	static const char* dir;
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (*dir && seen != g_frame_no) {
		seen = g_frame_no;
		char path[256];
		snprintf(path, sizeof(path), "%s/rt", dir);
		FILE* f = access(path, R_OK) ? NULL : fopen(path, "r");
		unsigned long long a = 0, b = 0;
		if (f) {
			if (fscanf(f, "%llx %llx", &a, &b) == 2) rb = a, rs = b, rf = ~0ull, on = g_rt_live = b != 0;
			fclose(f), unlink(path);
			fprintf(stderr, "NATIVE-RT frame %llu: the range is %#llx+%#llx now\n", (unsigned long long)g_frame_no, a, b);
		}
	}
	if (on < 0) {
		const char* e = getenv("BCPS_NATIVE_TRACE_RANGE");
		unsigned long long a = 0, b = 0, c = 0;
		on = e && sscanf(e, "%llx:%llx:%lld", &a, &b, (long long*)&c) == 3; // frame -1: every one
		rb = a, rs = b, rf = c;
	}
	return on && (rf == ~0ull || g_frame_no == rf || (!rf && g_frame_no == g_list_frame)) && base < rb + rs && rb < base + (size ? size : 1);
}
// BCPS_NATIVE_WRITERS=1: for every 64 KB of the game's memory the last four different ranges the layer or its GPU work wrote there. A crash with
// a broken block of the game's heap asks for the addresses in its registers (bcps_native_writers): who wrote there last, without a
// second run under BCPS_NATIVE_TRACE_RANGE. A diagnosis: threads may mix up an entry, nothing depends on it.
#define WRITERS_PAGES (1u << 18)
typedef struct { uint64_t lo, hi, op; uint32_t frame, line; } Writer;
static Writer (*g_writers)[4];
static void WriterNote(uint64_t base, uint64_t size, int line) {
	static int on = -1;
	if (on < 0) {
		const char* e = getenv("BCPS_NATIVE_WRITERS");
		void* const p = e && *e == '1' ? mmap(NULL, sizeof(Writer) * 4 * WRITERS_PAGES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0) : MAP_FAILED;
		if (p != MAP_FAILED) g_writers = p;
		on = p != MAP_FAILED;
	}
	if (!on || !g_writers || !size || base + size < base || size > 1ull << 32) return;
	for (uint64_t pg = base >> 16; pg <= (base + size - 1) >> 16; pg++) {
		Writer* const w = g_writers[pg % WRITERS_PAGES];
		int k = 0;
		while (k < 3 && !(w[k].lo == base && w[k].hi == base + size && w[k].line == (uint32_t)line)) k++;
		if (k) memmove(w + 1, w, sizeof(*w) * (size_t)k);
		w[0] = (Writer){base, base + size, g_op_seq, (uint32_t)g_frame_no, (uint32_t)line};
	}
}
void bcps_native_write_note(uint64_t base, uint64_t size, int line) { WriterNote(base, size, line); }
int bcps_native_writers(uint64_t addr, char* out, size_t size) {
	int at = 0;
	*out = 0;
	for (int k = 0; g_writers && k < 4 && (size_t)at + 120 < size; k++) {
		const Writer w = g_writers[(addr >> 16) % WRITERS_PAGES][k];
		if (!w.hi || w.lo >> 16 > addr >> 16 || (w.hi - 1) >> 16 < addr >> 16) continue;
		at += snprintf(out + at, size - (size_t)at, " %s[%#llx..%#llx line %u op %llu frame %u]", w.lo <= addr && addr < w.hi ? "HERE" : "near", (unsigned long long)w.lo, (unsigned long long)w.hi, w.line,
		               (unsigned long long)w.op, w.frame);
	}
	return at;
}
#define RNOTE(base, size) WriterNote((base), (size), __LINE__)
#define RTRACE(base, size, ...)                                                                                       \
	do {                                                                                                              \
		if (RangeTrace((base), (size))) fprintf(stderr, "NATIVE-RT " __VA_ARGS__);                                       \
	} while (0)

static uint64_t g_ok_lo, g_ok_hi; // a texture that is read from its copy (SnapImage)
static bool GuestOk(uint64_t va, uint64_t bytes) {
	if (va >= g_ok_lo && va + bytes <= g_ok_hi) return true;
	if (MappedByUsedMaps(va, bytes)) return true; // mostly this one: a few entries, where the other looks at all targets, pictures and maps
	if (Mapped(va, bytes)) return true;
	GuestOkMiss(va, bytes);
	return false;
}

static bool CanRead(const BcpsNativeDraw* d, uint64_t addr, uint64_t size) {
	if (!size) return true;
	if (addr + size < addr) return false;
	return !d->readable || d->readable(d->readable_user, addr, size);
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static bool UniformPatternAvx2(const uint8_t* p, uint64_t bytes, uint32_t bpe) {
	uint64_t i = 0, n = 0;
	if (bpe == 1) {
		const __m256i vv = _mm256_set1_epi8((char)p[0]);
		for (; i + 32 <= bytes; i += 32)
			if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(p + i)), vv)) != -1)
				return false;
		for (; i < bytes; i++) if (p[i] != p[0]) return false;
		return true;
	}
	if (bpe == 2) {
		uint16_t v; memcpy(&v, p, 2);
		n = bytes / 2;
		const __m256i vv = _mm256_set1_epi16((short)v);
		for (; i + 16 <= n; i += 16) {
			__m256i a = _mm256_loadu_si256((const __m256i*)(p + i * 2));
			__m256i b = _mm256_loadu_si256((const __m256i*)(p + i * 2 + 32));
			__m256i e = _mm256_and_si256(_mm256_cmpeq_epi16(a, vv), _mm256_cmpeq_epi16(b, vv));
			if (_mm256_movemask_epi8(e) != -1) return false;
		}
		for (; i < n; i++) { uint16_t w; memcpy(&w, p + i * 2, 2); if (w != v) return false; }
		return true;
	}
	if (bpe == 4) {
		uint32_t v; memcpy(&v, p, 4);
		n = bytes / 4;
		const __m256i vv = _mm256_set1_epi32((int)v);
		for (; i + 32 <= n; i += 32) {
			__m256i a = _mm256_loadu_si256((const __m256i*)(p + i * 4));
			__m256i b = _mm256_loadu_si256((const __m256i*)(p + i * 4 + 32));
			__m256i c = _mm256_loadu_si256((const __m256i*)(p + i * 4 + 64));
			__m256i d = _mm256_loadu_si256((const __m256i*)(p + i * 4 + 96));
			__m256i e = _mm256_and_si256(_mm256_and_si256(_mm256_cmpeq_epi32(a, vv), _mm256_cmpeq_epi32(b, vv)),
			                             _mm256_and_si256(_mm256_cmpeq_epi32(c, vv), _mm256_cmpeq_epi32(d, vv)));
			if (_mm256_movemask_epi8(e) != -1) return false;
		}
		for (; i + 8 <= n; i += 8) {
			__m256i a = _mm256_loadu_si256((const __m256i*)(p + i * 4));
			if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(a, vv)) != -1) return false;
		}
		for (; i < n; i++) { uint32_t w; memcpy(&w, p + i * 4, 4); if (w != v) return false; }
		return true;
	}
	if (bpe == 8) {
		uint64_t v; memcpy(&v, p, 8);
		n = bytes / 8;
		const __m256i vv = _mm256_set1_epi64x((long long)v);
		for (; i + 16 <= n; i += 16) {
			__m256i a = _mm256_loadu_si256((const __m256i*)(p + i * 8));
			__m256i b = _mm256_loadu_si256((const __m256i*)(p + i * 8 + 32));
			__m256i c = _mm256_loadu_si256((const __m256i*)(p + i * 8 + 64));
			__m256i d = _mm256_loadu_si256((const __m256i*)(p + i * 8 + 96));
			__m256i e = _mm256_and_si256(_mm256_and_si256(_mm256_cmpeq_epi64(a, vv), _mm256_cmpeq_epi64(b, vv)),
			                             _mm256_and_si256(_mm256_cmpeq_epi64(c, vv), _mm256_cmpeq_epi64(d, vv)));
			if (_mm256_movemask_epi8(e) != -1) return false;
		}
		for (; i + 4 <= n; i += 4) {
			__m256i a = _mm256_loadu_si256((const __m256i*)(p + i * 8));
			if (_mm256_movemask_epi8(_mm256_cmpeq_epi64(a, vv)) != -1) return false;
		}
		for (; i < n; i++) { uint64_t w; memcpy(&w, p + i * 8, 8); if (w != v) return false; }
		return true;
	}
	if (bpe == 16) {
		uint64_t v0, v1; memcpy(&v0, p, 8); memcpy(&v1, p + 8, 8);
		n = bytes / 16;
		const __m256i vv = _mm256_set_epi64x((long long)v1, (long long)v0, (long long)v1, (long long)v0);
		for (; i + 8 <= n; i += 8) {
			__m256i a = _mm256_loadu_si256((const __m256i*)(p + i * 16));
			__m256i b = _mm256_loadu_si256((const __m256i*)(p + i * 16 + 32));
			__m256i c = _mm256_loadu_si256((const __m256i*)(p + i * 16 + 64));
			__m256i d = _mm256_loadu_si256((const __m256i*)(p + i * 16 + 96));
			__m256i e = _mm256_and_si256(_mm256_and_si256(_mm256_cmpeq_epi64(a, vv), _mm256_cmpeq_epi64(b, vv)),
			                             _mm256_and_si256(_mm256_cmpeq_epi64(c, vv), _mm256_cmpeq_epi64(d, vv)));
			if (_mm256_movemask_epi8(e) != -1) return false;
		}
		for (; i < n; i++) {
			uint64_t w0, w1; memcpy(&w0, p + i * 16, 8); memcpy(&w1, p + i * 16 + 8, 8);
			if (w0 != v0 || w1 != v1) return false;
		}
		return true;
	}
	return false;
}
#endif
static bool UniformPattern(const uint8_t* p, uint64_t bytes, uint32_t bpe) {
	if (!p || !bpe || !bytes || bytes % bpe) return false;
#if defined(__x86_64__)
	static int have_avx2 = -1;
	if (have_avx2 < 0) {
		__builtin_cpu_init();
		have_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
	}
	if (have_avx2) return UniformPatternAvx2(p, bytes, bpe);
#endif
	uint64_t i = 0;
	if (bpe == 1) {
		const uint8_t v = p[0];
#if defined(__SSE2__)
		const __m128i vv = _mm_set1_epi8((char)v);
		for (; i + 16 <= bytes; i += 16)
			if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)(p + i)), vv)) != 0xffff) return false;
#endif
		for (; i < bytes; i++)
			if (p[i] != v) return false;
		return true;
	}
	if (bpe == 2) {
		uint16_t v;
		memcpy(&v, p, 2);
		const uint64_t n = bytes / 2;
#if defined(__SSE2__)
		const __m128i vv = _mm_set1_epi16((short)v);
		for (; i + 8 <= n; i += 8)
			if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_loadu_si128((const __m128i*)(p + i * 2)), vv)) != 0xffff) return false;
#endif
		for (; i < n; i++) {
			uint16_t w;
			memcpy(&w, p + i * 2, 2);
			if (w != v) return false;
		}
		return true;
	}
	if (bpe == 4) {
		uint32_t v;
		memcpy(&v, p, 4);
		const uint64_t n = bytes / 4;
#if defined(__SSE2__)
		const __m128i vv = _mm_set1_epi32((int)v);
		for (; i + 4 <= n; i += 4)
			if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(p + i * 4)), vv)) != 0xffff) return false;
#endif
		for (; i < n; i++) {
			uint32_t w;
			memcpy(&w, p + i * 4, 4);
			if (w != v) return false;
		}
		return true;
	}
	if (bpe == 8) {
		uint64_t v;
		memcpy(&v, p, 8);
		const uint64_t n = bytes / 8;
#if defined(__SSE2__)
		const __m128i vv = _mm_set_epi64x((long long)v, (long long)v);
		for (; i + 2 <= n; i += 2)
			if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(p + i * 8)), vv)) != 0xffff) return false;
#endif
		for (; i < n; i++) {
			uint64_t w;
			memcpy(&w, p + i * 8, 8);
			if (w != v) return false;
		}
		return true;
	}
	if (bpe == 16) {
		uint64_t v0, v1;
		memcpy(&v0, p, 8);
		memcpy(&v1, p + 8, 8);
		const uint64_t n = bytes / 16;
#if defined(__SSE2__)
		const __m128i vv = _mm_set_epi64x((long long)v1, (long long)v0);
		for (; i < n; i++)
			if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(p + i * 16)), vv)) != 0xffff) return false;
#endif
		for (; i < n; i++) {
			uint64_t w0, w1;
			memcpy(&w0, p + i * 16, 8);
			memcpy(&w1, p + i * 16 + 8, 8);
			if (w0 != v0 || w1 != v1) return false;
		}
		return true;
	}
	for (uint64_t off = bpe; off < bytes; off += bpe)
		if (memcmp(p, p + off, bpe) != 0) return false;
	return true;
}
static bool UniformPatternParallel(const uint8_t* p, uint64_t bytes, uint32_t bpe) {
	if (!p || !bpe || !bytes || bytes % bpe || bytes < 2u * 1024u * 1024u) return UniformPattern(p, bytes, bpe);
	pthread_mutex_lock(&g_gp_mu);
	if (!g_gp_init) {
		g_gp_init = 1;
		int want = 8;
		const char* env = getenv("BCPS_GATHER_THREADS");
		if (env && atoi(env) > 0) want = atoi(env);
		const long nc = sysconf(_SC_NPROCESSORS_ONLN);
		if (nc > 0 && want > nc) want = (int)nc;
		if (want < 1) want = 1;
		if (want > GP_MAX) want = GP_MAX;
		g_gp_total = 1;
		for (int i = 1; i < want; i++) {
			if (pthread_create(&g_gp_th[i], NULL, GatherWorker, NULL)) break;
			g_gp_total++;
		}
	}
	const int total = g_gp_total;
	if (total <= 1) {
		pthread_mutex_unlock(&g_gp_mu);
		return UniformPattern(p, bytes, bpe);
	}
	size_t chunk = (bytes + (size_t)total - 1) / (size_t)total;
	chunk = (chunk + 4095u) & ~(size_t)4095u;
	if (!chunk) chunk = bytes;
	const int nb = (int)((bytes + chunk - 1) / chunk);
	if (nb <= 1) {
		pthread_mutex_unlock(&g_gp_mu);
		return UniformPattern(p, bytes, bpe);
	}
	g_gp_scatter = 5;
	g_gp_src = p;
	g_gp_dst = NULL;
	g_gp_pat = NULL;
	g_gp_pat_bpe = bpe;
	g_gp_nbands = nb;
	g_gp_next = 1;
	g_gp_remaining = nb;
	for (int i = 0; i < nb; i++) {
		const size_t a = (size_t)i * chunk;
		size_t b = a + chunk;
		if (b > bytes) b = bytes;
		g_gp_y0[i] = (uint32_t)a;
		g_gp_y1[i] = (uint32_t)b;
		g_gp_err[i] = NULL;
	}
	const uint32_t a0 = g_gp_y0[0], b0 = g_gp_y1[0];
	g_gp_gen++;
	pthread_cond_broadcast(&g_gp_start);
	pthread_mutex_unlock(&g_gp_mu);
	const char* main_err = UniformPattern(p + a0, (uint64_t)(b0 - a0), bpe) ? NULL : "nonuniform";
	pthread_mutex_lock(&g_gp_mu);
	g_gp_err[0] = main_err;
	if (--g_gp_remaining > 0)
		while (g_gp_remaining > 0) pthread_cond_wait(&g_gp_done, &g_gp_mu);
	bool ok = true;
	for (int i = 0; i < nb; i++)
		if (g_gp_err[i]) ok = false;
	pthread_mutex_unlock(&g_gp_mu);
	return ok;
}

static void RepeatPatternLocal(uint8_t* dst, uint64_t bytes, const uint8_t* pat, uint32_t bpe) {
	if (!dst || !pat || !bpe || !bytes) return;
	uint8_t chunk[4096];
	const uint32_t cs = (uint32_t)(sizeof(chunk) - sizeof(chunk) % bpe);
	if (cs) {
		for (uint32_t i = 0; i < cs; i += bpe) memcpy(chunk + i, pat, bpe);
		uint64_t off = 0;
		while (off + cs <= bytes) {
			memcpy(dst + off, chunk, cs);
			off += cs;
		}
		while (off < bytes) {
			const uint64_t n = bytes - off < bpe ? bytes - off : bpe;
			memcpy(dst + off, pat, (size_t)n);
			off += n;
		}
		return;
	}
	for (uint64_t off = 0; off < bytes; off += bpe) {
		const uint64_t n = bytes - off < bpe ? bytes - off : bpe;
		memcpy(dst + off, pat, (size_t)n);
	}
}
static void RepeatPatternNTLocal(uint8_t* dst, uint64_t bytes, const uint8_t* pat, uint32_t bpe) {
#if defined(__SSE2__)
	if (dst && pat && bpe && bytes && (16 % bpe) == 0 && ((uintptr_t)dst & 15) == 0) {
		__attribute__((aligned(16))) uint8_t chunk[4096];
		for (uint32_t i = 0; i < sizeof(chunk); i += bpe) memcpy(chunk + i, pat, bpe);
		const __m128i v0 = _mm_load_si128((const __m128i*)chunk);
		const __m128i v1 = _mm_load_si128((const __m128i*)(chunk + 16));
		const __m128i v2 = _mm_load_si128((const __m128i*)(chunk + 32));
		const __m128i v3 = _mm_load_si128((const __m128i*)(chunk + 48));
		uint64_t off = 0;
		for (; off + 64 <= bytes; off += 64) {
			__m128i* d = (__m128i*)(dst + off);
			_mm_stream_si128(d, v0);
			_mm_stream_si128(d + 1, v1);
			_mm_stream_si128(d + 2, v2);
			_mm_stream_si128(d + 3, v3);
		}
		for (; off + 16 <= bytes; off += 16)
			_mm_stream_si128((__m128i*)(dst + off), v0);
		if (off < bytes) memcpy(dst + off, chunk, (size_t)(bytes - off));
		return;
	}
#endif
	RepeatPatternLocal(dst, bytes, pat, bpe);
}
static bool RepeatPatternNT(uint8_t* dst, uint64_t bytes, const uint8_t* pat, uint32_t bpe) {
	if (!dst || !pat || !bpe || !bytes || (16 % bpe) != 0 || ((uintptr_t)dst & 15) != 0) return false;
	if (bytes >= 256u * 1024u && bytes <= 0xfffffff0ull) {
		GpRunBytes(6, dst, NULL, (size_t)bytes, pat, bpe);
		_mm_sfence();
		return true;
	}
	RepeatPatternNTLocal(dst, bytes, pat, bpe);
	_mm_sfence();
	return true;
}

static void RepeatPattern(uint8_t* dst, uint64_t bytes, const uint8_t* pat, uint32_t bpe) {
	if (!dst || !pat || !bpe || !bytes) return;
	if (bytes >= 256u * 1024u && bytes <= 0xfffffff0ull) {
		GpRunBytes(3, dst, NULL, (size_t)bytes, pat, bpe);
		return;
	}
	RepeatPatternLocal(dst, bytes, pat, bpe);
}

// A newly created live target without a clear loads the guest surface (shadPS4's Vulkan image starts from
// guest memory when its render pass loads instead of clearing). Guest addresses are host addresses in
// shadPS4. The PS4 guest surface is tiled in its own layout while the native target BO is laid out in
// gfx10's addrlib layout, so only a uniform clear pattern (layout-invariant) can be copied directly; a
// non-uniform tiled surface must be detiled/retiled, which this path refuses rather than silently mixing
// layouts. Linear targets (kind 2) have no tile swizzle and use the raw copy.
static int LoadGuestTarget(const BcpsNativeDraw* d, NBo* bo, uint64_t dst_off, uint64_t dst_bytes, uint64_t guest_va,
                           uint64_t guest_bytes, uint32_t bpe, int kind, int surf_kind, unsigned mrt, int plane,
                           uint32_t layout_bpe, uint32_t w, uint32_t h, bool allow_raw, char* err,
                           size_t errlen) {
	if (!bo || !bo->cpu || !guest_va || !guest_bytes || !dst_bytes || dst_off > bo->size ||
	    dst_bytes > bo->size - dst_off || guest_bytes > dst_bytes) {
		SetErr(err, errlen, "live target load %#llx: bad range (dst %" PRIu64 "+%" PRIu64 ", guest %" PRIu64 ")",
		       guest_va, dst_off, dst_bytes, guest_bytes);
		return -1;
	}
	if (!CanRead(d, guest_va, guest_bytes)) {
		SetErr(err, errlen, "live target load %#llx + %" PRIu64 ": guest memory is not readable", guest_va,
		       guest_bytes);
		return -1;
	}
	const uint8_t* src = (const uint8_t*)(uintptr_t)guest_va;
	if (ListOn()) fprintf(stderr, "LIST   new target %#llx %ux%u bpe=%u kind=%d plane=%d\n", (unsigned long long)guest_va, w, h, bpe, kind, plane);
	// A newly created live target must start from shadPS4's Vulkan image even when guest memory happens to be
	// uniform: guest RAM is stale for GPU-written surfaces (cleared depth or colour left by earlier draws can
	// still read as a uniform pattern there), while the Vulkan image is the authoritative pre-draw content.
	const bool seed_live = d->live_targets && (kind == 0 || kind == 1) && d->target_seed && g.surface_tile_fn;
	bool tile_nt = false;
	// With Vulkan off nothing draws to its images and what they hold is chance; the game's memory is all there is.
	// (Bloodborne fills a character's blood maps with ff000000 before the first draw; the images gave black, white
	// and green characters.) BCPS_NATIVE_GUEST_SEED=0: the old way.
	static int guest_seed = -1;
	if (guest_seed < 0) {
		const char *e = getenv("BCPS_NATIVE_GUEST_SEED"), *v = getenv("BCPS_NATIVE_VULKAN_OFF");
		guest_seed = !(e && *e == '0') && v && *v == '1';
	}
	const GcnTiling* gtl = kind == 0 && mrt < 8 && d->colour_ps4_tl_valid[mrt] ? &d->colour_ps4_tl[mrt]
	                       : kind == 1 && !plane && d->depth_ps4_tl_valid      ? &d->depth_ps4_tl
	                       : kind == 1 && plane == 1 && d->stencil_ps4_tl_valid ? &d->stencil_ps4_tl
	                                                                            : NULL;
	if (gtl && (gtl->bits != bpe * 8 || gtl->width > w || gtl->height > h || !CanRead(d, guest_va, gtl->size))) gtl = NULL;
	if ((!seed_live || guest_seed) && bpe && bpe <= 16 && UniformPattern(src, guest_bytes, bpe)) {
		// Repeat over the whole native plane: gfx10 padding rows can hold visible top-left texels.
		RepeatPattern(bo->cpu + dst_off, dst_bytes, src, bpe);
	} else if (!seed_live && allow_raw) {
		memcpy(bo->cpu + dst_off, src, (size_t)guest_bytes);
		if (dst_bytes > guest_bytes) memset(bo->cpu + dst_off + guest_bytes, 0, (size_t)(dst_bytes - guest_bytes));
	} else {
		// A newly created live target: shadPS4's Vulkan image holds the authoritative top-left view. Ask the
		// hook to download it, then lay that linear view into our gfx10 addrlib layout. This handles
		// PS4-tiled targets (and depth/stencil) without matching PS4 tiling.
		if (!seed_live) {
			SetErr(err, errlen,
			       "live target %#llx needs target seeding but target seeding is unavailable", guest_va);
			return -1;
		}
		if (!w || !h || !bpe || !layout_bpe) {
			SetErr(err, errlen, "live target %#llx: bad seed geometry %ux%u bpe %u/%u", guest_va, w, h, bpe,
			       layout_bpe);
			return -1;
		}
		const uint64_t lbytes = (uint64_t)w * h * bpe;
		if (lbytes / h != (uint64_t)w * bpe || lbytes > SIZE_MAX) {
			SetErr(err, errlen, "live target %#llx: seed size overflow", guest_va);
			return -1;
		}
		uint8_t* lin = calloc(1, (size_t)lbytes);
		if (!lin) {
			SetErr(err, errlen, "live target %#llx: out of memory for %" PRIu64 " seed bytes", guest_va, lbytes);
			return -1;
		}
		char serr[256] = "", terr[256] = "";
		if (guest_seed && seed_live && gtl) {
			// On all threads, a micro tile at a time: one texel after the other took up to 150 ms per target, and a scene
			// opens with ten of them. BCPS_NATIVE_SEED_CHECK=1: also the old way, compared.
			static int check = -1;
			if (check < 0) check = getenv("BCPS_NATIVE_SEED_CHECK") && *getenv("BCPS_NATIVE_SEED_CHECK") == '1';
			const bool linear = gtl->array <= 1;
			const bool fast = !GatherParallel(gtl, linear, 0, 0, src, lin, w, (size_t)lbytes, terr, sizeof(terr));
			uint8_t* ref = fast ? check ? calloc(1, (size_t)lbytes) : NULL : lin;
			for (uint32_t y = 0; ref && y < gtl->height; y++)
				for (uint32_t x = 0; x < gtl->width; x++) {
					const uint64_t off = linear ? ((uint64_t)y * gtl->mip_pitch[0] + x) * bpe
					                            : GcnTiledOffset(gtl, 0, x, y, 0);
					if (off + bpe <= gtl->size) memcpy(ref + ((uint64_t)y * w + x) * bpe, src + off, bpe);
				}
			if (check) fprintf(stderr, "NATIVE-SEED %#llx %ux%u bpe=%u array=%u %s\n", (unsigned long long)guest_va, w, h, bpe,
				                 gtl->array, !fast ? terr : ref && memcmp(ref, lin, (size_t)lbytes) ? "DIFFERENT" : "same");
			if (ref != lin) free(ref);
		} else if (guest_seed) { // a layout we cannot read: it starts black
			static int told;
			if (told++ < 8)
				fprintf(stderr, "NATIVE-SEED %#llx kind=%d plane=%u %ux%u bpe=%u: the layout is not known, starts with zeros\n",
				        (unsigned long long)guest_va, kind, plane, w, h, bpe);
		} else if (d->target_seed(d->target_seed_user, kind, mrt, plane, guest_va, w, h, bpe, lin, serr, sizeof(serr))) {
			free(lin);
			SetErr(err, errlen, "live target %#llx seed: %s", guest_va, serr[0] ? serr : "failed");
			return -1;
		}
		int trc = 0;
		if (guest_seed && bpe <= 16 && UniformPattern(lin, lbytes, bpe)) // any layout of it is the same; a stencil plane
			RepeatPattern(bo->cpu + dst_off, dst_bytes, lin, bpe);       // took 380 ms (one library call per texel)
		else
			trc = g.surface_tile_fn(surf_kind, w, h, layout_bpe, plane, lin, bo->cpu, bo->size, terr, sizeof(terr));
		if (trc < 0) {
			free(lin);
			SetErr(err, errlen, "live target %#llx tile: %s", guest_va, terr[0] ? terr : "failed");
			return -1;
		}
		tile_nt = trc == 2;
		free(lin);
	}
	if (!tile_nt) FlushCpu(bo->cpu + dst_off, (size_t)dst_bytes);
	return 0;
}

static void ReleaseShadow(NBo* b) {
	if (!b->handle) return;
	for (int i = 0; i < g.nshpool; i++) {
		if (g.shpool[i].in_use && g.shpool[i].bo.handle == b->handle) {
			g.shpool[i].in_use = false;
			memset(b, 0, sizeof(*b));
			return;
		}
	}
	BoFree(b);
}

static int NewShadow(uint64_t size, NBo* out, char* err, size_t errlen) {
	if (g.ndyn == DYN_MAX) {
		SetErr(err, errlen, "too many dynamic buffers");
		return -1;
	}
	if (!size || size > SHADOW_END - SHADOW_VA) {
		SetErr(err, errlen, "image copy of %" PRIu64 " bytes is larger than the shadow window", size);
		return -1;
	}
	const uint64_t bo_size = (size + 0xffffu) & ~(uint64_t)0xffffu;
	int best = -1;
	for (int i = 0; i < g.nshpool; i++) {
		if (g.shpool[i].in_use || g.shpool[i].bo.size < bo_size) continue;
		if (best < 0 || g.shpool[i].bo.size < g.shpool[best].bo.size) best = i;
	}
	if (best >= 0) {
		g.shpool[best].in_use = true;
		*out = g.shpool[best].bo;
		g.dyn[g.ndyn++] = *out;
		return 0;
	}
	if (g.nshpool == (int)(sizeof(g.shpool) / sizeof(g.shpool[0]))) {
		SetErr(err, errlen, "shadow BO pool exhausted");
		return -1;
	}
	if (g.shadow_next + bo_size > g.ro_next || g.shadow_next + bo_size < g.shadow_next) {
		SetErr(err, errlen, "image copies past the 256 MB shadow window");
		return -1;
	}
	NBo bo;
	const uint64_t shflags = g.env_shadow_uswc ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0;
	const uint32_t shvm = g.env_shadow_uswc ? WcType(2) : 0;
	if (BoCreate(bo_size, shflags, g.shadow_next, shvm, &bo, err, errlen)) return -1;
	g.shadow_next += bo_size;
	g.shpool[g.nshpool].bo = bo;
	g.shpool[g.nshpool].in_use = true;
	g.nshpool++;
	*out = bo;
	g.dyn[g.ndyn++] = *out;
	return 0;
}

// Return a persistent linearized packed view of a native target for a compute read-only raw buffer.
// Returns 1 when *out is ready, 0 when the cache has no VA room and the caller should use NewShadow,
// -1 on a hard surface linearization error (err filled). On a cache hit with the same content_gen the
// linearization and cache flush are skipped entirely.
static int RoLinearCache(int target_slot, NTarget* t, uint64_t size, uint32_t lbytes, int lin_kind, NBo* out,
                         char* err, size_t errlen) {
	const char* ro_env = getenv("BCPS_NATIVE_RO_CACHE");
	if (!ro_env || !atoi(ro_env)) return 0;
	const uint32_t w = t->width, h = t->height, bpe = t->bpe;
	int slot = -1, free_i = -1, evict_i = -1;
	for (int i = 0; i < (int)(sizeof(g.ro_cache) / sizeof(g.ro_cache[0])); i++) {
		if (!g.ro_cache[i].on) {
			if (free_i < 0) free_i = i;
			continue;
		}
		if (g.ro_cache[i].slot == (uint32_t)target_slot && g.ro_cache[i].guest_va == t->guest_va &&
		    g.ro_cache[i].w == w && g.ro_cache[i].h == h && g.ro_cache[i].bpe == bpe &&
		    g.ro_cache[i].kind == (uint32_t)lin_kind) {
			slot = i;
			break;
		}
		if (evict_i < 0 || g.ro_cache[i].stamp < g.ro_cache[evict_i].stamp) evict_i = i;
	}
	if (slot < 0) {
		slot = free_i >= 0 ? free_i : evict_i;
		if (slot < 0) return 0;
		__typeof__(g.ro_cache[slot])* e = &g.ro_cache[slot];
		if (e->on && e->bo.handle) BoFree(&e->bo);
		e->on = false;
		e->bo.handle = 0;
		const uint64_t alloc = (size + 0xffffu) & ~(uint64_t)0xffffu;
		if (!alloc || alloc > SHADOW_END - SHADOW_VA) return 0;
		if (g.ro_next < g.shadow_next + alloc) {
			g.ro_fallbacks++;
			return 0;
		}
		const uint64_t va = g.ro_next - alloc;
		NBo bo;
		const uint64_t rflags = g.env_shadow_uswc ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0;
		const uint32_t rvm = g.env_shadow_uswc ? WcType(2) : 0;
		if (BoCreate(alloc, rflags, va, rvm, &bo, err, errlen)) return -1;
		g.ro_next = va;
		e->on = true;
		e->slot = (uint32_t)target_slot;
		e->guest_va = t->guest_va;
		e->w = w;
		e->h = h;
		e->bpe = bpe;
		e->kind = (uint32_t)lin_kind;
		e->gen = 0;
		e->stamp = 0;
		e->bo = bo;
		g.ro_news++;
	} else {
		__typeof__(g.ro_cache[slot])* e = &g.ro_cache[slot];
		if (e->bo.size < size) {
			// Geometry size grew: replace the BO from the top of the shadow window.
			const uint64_t alloc = (size + 0xffffu) & ~(uint64_t)0xffffu;
			if (!alloc || alloc > SHADOW_END - SHADOW_VA || g.ro_next < g.shadow_next + alloc) {
				g.ro_fallbacks++;
				return 0;
			}
			BoFree(&e->bo);
			const uint64_t va = g.ro_next - alloc;
			NBo bo;
			if (BoCreate(alloc, 0, va, 0, &bo, err, errlen)) {
				e->on = false;
				e->bo.handle = 0;
				return -1;
			}
			g.ro_next = va;
			e->bo = bo;
			g.ro_news++;
		}
	}
	__typeof__(g.ro_cache[slot])* e = &g.ro_cache[slot];
	if (e->gen != t->content_gen) {
		// Re-linearize in place. The target content_gen is bumped before any draw/clear that can modify
		// the BO, so equal gen means the packed bytes in the cached shadow are still exact.
		// (That bump happens when the draw is queued, so with a draw batch in flight the gen is no proof the GPU
		// has produced the content: wait before the CPU reads it, or the cached copy would be stale for good.)
		AsyncDynTargetRead(t);
		char lerr[256] = "";
		if (g.surface_linear_fn(lin_kind, w, h, bpe, w, h, t->bo.cpu, t->bo.size, e->bo.cpu, lerr,
		                        sizeof(lerr))) {
			SetErr(err, errlen, "compute target %#llx linearize: %s", (unsigned long long)t->guest_va,
			       lerr[0] ? lerr : "failed");
			return -1;
		}
		if (size > lbytes) memset(e->bo.cpu + lbytes, 0, (size_t)(size - lbytes));
		FlushCpu(e->bo.cpu, e->bo.size);
		e->gen = t->content_gen;
		if (e->stamp) g.ro_reuses++;
	} else {
		g.ro_hits++;
	}
	e->stamp = ++g.ro_stamp;
	*out = e->bo;
	return 1;
}

// ---------------------------------------------------------------------------------------------
// Persistent compute write shadows: buffers and linearized storage images kept in BOs across dispatches.

typedef struct {
	uint32_t w, h, dz, pitch, bpe, mip, depth_arg;
	uint64_t slice, bytes, guest_size;
	bool     linear, single_mip;
	GcnTiling tl;
} CpGeom;

static bool RangeOverlap(uint64_t a, uint64_t as, uint64_t b, uint64_t bs) {
	if (!as || !bs || !a || !b) return false;
	uint64_t ae = a + as, be = b + bs;
	if (ae < a) ae = ~(uint64_t)0;
	if (be < b) be = ~(uint64_t)0;
	return a < be && b < ae;
}

static void CpAddFree(uint64_t lo, uint64_t hi) {
	if (hi <= lo || lo < CP_VA || hi > CP_END) return;
	for (int i = 0; i < g.ncp_free;) {
		NVaRange* r = &g.cp_free[i];
		if (hi < r->lo || lo > r->hi) {
			i++;
			continue;
		}
		if (r->lo < lo) lo = r->lo;
		if (r->hi > hi) hi = r->hi;
		*r = g.cp_free[--g.ncp_free];
	}
	if (g.ncp_free < CP_MAX) g.cp_free[g.ncp_free++] = (NVaRange){lo, hi};
}

static bool CpTakeFree(uint64_t size, uint64_t* out) {
	for (int i = 0; i < g.ncp_free; i++) {
		NVaRange* r = &g.cp_free[i];
		if (r->hi - r->lo < size) continue;
		*out = r->lo;
		if (r->hi - r->lo == size)
			*r = g.cp_free[--g.ncp_free];
		else
			r->lo += size;
		return true;
	}
	return false;
}

static const uint32_t* LinTileOffsets(const GcnTiling* tl, uint32_t w, uint32_t h, uint32_t bpe,
                                      uint32_t* max_end) {
	if (!tl || !w || !h || (uint64_t)w * h > 8u * 1024u * 1024u) return NULL;
	for (int i = 0; i < LIN_MAP_MAX; i++) {
		NLinMap* m = &g.lin_maps[i];
		if (m->valid && m->w == w && m->h == h && m->bpe == bpe && memcmp(&m->tl, tl, sizeof(*tl)) == 0) {
			if (max_end) *max_end = m->max_end;
			return m->off;
		}
	}
	NLinMap* m = &g.lin_maps[g.lin_map_next++ % LIN_MAP_MAX];
	free(m->off);
	m->off = NULL;
	m->valid = false;
	uint32_t* off = (uint32_t*)malloc((size_t)w * h * sizeof(uint32_t));
	if (!off) return NULL;
	uint32_t mx = 0;
	for (uint32_t y = 0; y < h; y++) {
		for (uint32_t x = 0; x < w; x++) {
			const uint64_t o = GcnElemOffset(tl, 0, 0, x, y, 0);
			if (o > 0xFFFFFFFFull || o + bpe > 0xFFFFFFFFull) {
				free(off);
				return NULL;
			}
			off[(size_t)y * w + x] = (uint32_t)o;
			if ((uint32_t)(o + bpe) > mx) mx = (uint32_t)(o + bpe);
		}
	}
	m->tl = *tl;
	m->w = w;
	m->h = h;
	m->bpe = bpe;
	m->max_end = mx;
	m->off = off;
	m->valid = true;
	if (max_end) *max_end = mx;
	return off;
}

static void CpImgMarkClean(CpImg* e);
static uint32_t CpReadDesc(const CpImg* e, uint32_t desc[8]);

static void CpFlushBufEntry(CpBuf* e) {
	if (!e->on || !e->dirty || e->direct) return;
	if (g_pb.pending && BatchConflictsGuestWrite(e->base, e->size)) CpPendingSync(); // guest write below
	if (g.env_trace_writes)
		fprintf(stderr, "NATIVE-WRITE kind=buf base=%#llx size=%llu\n", (unsigned long long)e->base,
		        (unsigned long long)e->size);
	GuestWrite gw;
	const double fgw0 = NowUs();
	if (GuestWriteBegin(e->base, e->size, &gw)) return; // leave dirty: try again later rather than fault
	g_p_fb_gw_us += (uint64_t)(NowUs() - fgw0);
	g_p_fb_gw_n++;
	const double fb0 = NowUs();
	uint8_t* dst = (uint8_t*)(uintptr_t)e->base;
	if (e->lin_img) {
		// shadPS4/Vulkan compute sees a target read-only buffer in the target's PS4 guest layout
		// (SynchronizeMemoryFromImage tiles the Vulkan image); the native compute saw packed linear
		// pixels instead, so lay the copied image back into the target's PS4 layout for guest readers.
		const uint32_t bpe = e->lin_bpe;
		memset(dst, 0, (size_t)e->size);
		uint32_t max_end = 0;
		const uint32_t* offs = NULL;
		const bool fit = bpe && e->lin_w && e->lin_h && e->lin_w == e->lin_tl.width &&
		                 e->lin_h == e->lin_tl.height && (uint64_t)e->lin_w * e->lin_h * bpe <= e->size &&
		                 (uint64_t)e->lin_w * e->lin_h * bpe <= e->bo.size;
		RNOTE(e->base, e->size);
		RTRACE(e->base, e->size, "writeback %#llx+%llu lin %ux%u/%u bo=%llu fit=%d tl tile=%u array=%u bits=%u micro=%u pipe=%u "
		       "bw=%u bh=%u banks=%u split=%u aspect=%u sw=%u %ux%u pitch=%u\n", (unsigned long long)e->base,
		       (unsigned long long)e->size, e->lin_w, e->lin_h, bpe, (unsigned long long)e->bo.size, fit, e->lin_tl.tile,
		       e->lin_tl.array, e->lin_tl.bits, e->lin_tl.micro, e->lin_tl.pipe, e->lin_tl.bw, e->lin_tl.bh, e->lin_tl.banks,
		       e->lin_tl.split, e->lin_tl.aspect, e->lin_tl.swizzle, e->lin_tl.width, e->lin_tl.height, e->lin_tl.mip_pitch[0]);
		// On all threads, a micro tile at a time. The table below is only for what that cannot do: building it took
		// 130-165 ms for a full-screen image, on the native thread, at every new one.
		const GcnTiling* lt = &e->lin_tl;
		const bool threads = fit && lt->levels && lt->bits == bpe * 8 && !lt->block && lt->samples == 1 && lt->layers <= 1 &&
		                     lt->size <= e->size && !ScatterParallel(lt, 0, 0, e->bo.cpu, e->lin_w, 0, dst, NULL, 0);
		if (fit && !threads) offs = LinTileOffsets(&e->lin_tl, e->lin_w, e->lin_h, bpe, &max_end);
		if (threads) {
		} else if (offs && max_end <= e->size) {
			const uint8_t* src = e->bo.cpu;
			const uint32_t npix = e->lin_w * e->lin_h;
			bool scattered = false;
			// Use the 8x8 micro-tile scatter fast path (and the gather worker pool for large views)
			// instead of per-pixel random writes through the offset table.
			if (e->lin_tl.levels && e->lin_tl.bits == bpe * 8 && !e->lin_tl.block && e->lin_tl.samples == 1 &&
			    (e->lin_tl.layers <= 1) && e->lin_tl.width == e->lin_w && e->lin_tl.height == e->lin_h) {
				char serr[128] = "";
				if (ScatterParallel(&e->lin_tl, 0, 0, src, e->lin_w, 0, dst, serr, sizeof(serr)) == 0)
					scattered = true;
			}
			if (!scattered) {
				if (bpe == 4) {
					for (uint32_t i = 0; i < npix; i++) memcpy(dst + offs[i], src + (size_t)i * 4, 4);
				} else if (bpe == 2) {
					for (uint32_t i = 0; i < npix; i++) memcpy(dst + offs[i], src + (size_t)i * 2, 2);
				} else if (bpe == 1) {
					for (uint32_t i = 0; i < npix; i++) dst[offs[i]] = src[i];
				} else if (bpe == 8) {
					for (uint32_t i = 0; i < npix; i++) memcpy(dst + offs[i], src + (size_t)i * 8, 8);
				} else {
					for (uint32_t i = 0; i < npix; i++) memcpy(dst + offs[i], src + (size_t)i * bpe, bpe);
				}
			}
		} else if (fit) {
			for (uint32_t y = 0; y < e->lin_h; y++) {
				for (uint32_t x = 0; x < e->lin_w; x++) {
					const uint64_t off = GcnElemOffset(&e->lin_tl, 0, 0, x, y, 0);
					if (off + bpe > e->size) continue;
					memcpy(dst + off, e->bo.cpu + ((uint64_t)y * e->lin_w + x) * bpe, bpe);
				}
			}
		} else {
			ParallelCopy(dst, e->bo.cpu, (size_t)e->size);
		}
	} else {
		if (g.env_nt_guest_copy && e->size >= 128u * 1024u)
			ParallelCopyNT(dst, e->bo.cpu, (size_t)e->size);
		else
			ParallelCopy(dst, e->bo.cpu, (size_t)e->size);
	}
	if (e->lin_img) {
		g_p_fb_lin_us += (uint64_t)(NowUs() - fb0);
		g_p_fb_lin_n++;
	} else {
		g_p_fb_raw_us += (uint64_t)(NowUs() - fb0);
		g_p_fb_raw_n++;
	}
	GuestWriteEnd(&gw);
	__sync_synchronize();
	e->dirty = false;
	if (!e->lin_img && e->size >= 65536) {
		e->clean_sig = MemoSig(e->bo.cpu, e->size);
		e->clean_sig_valid = true;
	} else {
		e->clean_sig_valid = false;
	}
	CpDirtyChanged();
	g.st.cp_buf_flush++;
	g.cp_buf_flush++;
}

// The game's memory below a result that is only in our copy. A picture written again in every frame is not put there; it is once the
// game stops writing it, five frames later, and at a change of scene the memory may have become something else's by then: a block of the
// game's heap, of which only the header is written yet. The 32 places CpSig looks at miss that (Bloodborne lost the headers of its
// allocator, 2026-12-30). So all of the bytes are looked at: once while the picture is in steady use, and again before it is written.
// BCPS_NATIVE_CP_REUSED=0: the 32 places only.
static bool CpReusedOn(void) {
	static int v = -1;
	if (v < 0) v = !(getenv("BCPS_NATIVE_CP_REUSED") && *getenv("BCPS_NATIVE_CP_REUSED") == '0');
	return v;
}
static uint64_t HashBytes(const void* data, size_t n);
static uint64_t g_reused_n;
static bool CpReused(const CpImg* e) {
	if (!e->held) return false;
	const bool few = !e->sig_void && CpSig(e) != e->hold_sig;
	if (!few && !(e->full_ok && CpReusedOn() && HashBytes((const void*)(uintptr_t)CpLo(e), CpLen(e)) != e->full_sig)) return false;
	if (e->seen_frame != g_frame_no && (++g_reused_n <= 40 || g_reused_n % 1000 == 0))
		fprintf(stderr, "NATIVE-REUSED frame %llu: the game has written over %#llx+%#llx %ux%ux%u since frame %llu (%s), our copy is not put there, %llu times so far\n", (unsigned long long)g_frame_no,
		        (unsigned long long)CpLo(e), (unsigned long long)CpLen(e), e->w, e->h, e->dz, (unsigned long long)e->seen_frame, few ? "few places show it" : "only all bytes show it", (unsigned long long)g_reused_n);
	return true;
}
// Once a frame: one picture at most gets its hash of all bytes.
static void CpBaseline(void) {
	if (!CpReusedOn()) return;
	bool done = false;
	for (int i = 0; i < g_cp_n; i++) {
		CpImg* e = &g.cp_img[i];
		if (!e->on || !e->dirty || !e->held) {
			e->full_ok = false;
			continue;
		}
		if (e->out_seq && IN_BATCH(e->out_seq)) continue;
		if (e->wgen && e->out_gen == e->wgen) continue;
		if (e->sig_void) e->hold_sig = CpSig(e), e->sig_void = false;
		if (done || e->full_ok || e->recur < CPQ_RECUR || e->seen_frame + 1 < g_frame_no || g_frame_no < e->full_from) continue;
		if (e->hold_sig != CpSig(e)) continue;
		e->full_sig = HashBytes((const void*)(uintptr_t)CpLo(e), CpLen(e));
		e->full_ok = done = true;
	}
}

static void CpFlushImgEntryAt(CpImg* e, int line) {
	bool full = false;
	if (!e->on || !e->dirty) return;
	for (int i = 0; i < 64; i++)
		if (g_fi_line[i][0] == (uint32_t)line || !g_fi_line[i][0]) {
			g_fi_line[i][0] = (uint32_t)line, g_fi_line[i][1]++;
			break;
		}
	if (e->held) {
		// The result may still be queued, and queued draws may read the guest bytes that are written below.
		if (g.batch.ndraws && (IN_BATCH(e->pend_seq) || (BatchConflictMask(e->base, e->guest_size) & 6))) {
			if (&g_tl_on && g_tl_on)
				fprintf(stderr, "TL-FI line=%d/%d op=%llu %#llx+%#llx %ux%u bpe=%u mip=%u dz=%u tile=%u\n", line, g_cpf_line, (unsigned long long)g_op_seq, (unsigned long long)e->base,
				        (unsigned long long)e->guest_size, e->w, e->h, e->bpe, e->mip, e->dz, e->tl.tile);
			char ferr[256] = "";
			if (ListOn())
				fprintf(stderr, "LIST   sends the batch and waits for %#llx+%#llx %ux%ux%u mip=%u bpe=%u tile=%u, line %d/%d\n", (unsigned long long)e->base, (unsigned long long)e->guest_size, e->w, e->h, e->dz, e->mip, e->bpe, e->tl.tile,
				        line, g_cpf_line);
			if (FlushBatch(ferr, sizeof(ferr))) {
				fprintf(stderr, "NATIVE-CPQ-FLUSH-FAIL %s\n", ferr);
				return;
			}
			if (!e->on || !e->dirty) return;
		}
		// The copy into the game's memory has been made already, on the GPU.
		const bool there = e->wgen && e->out_gen == e->wgen;
		const bool gone = !there && CpReused(e);
		full = e->full_ok;
		e->held = e->full_ok = false;
		if (there || gone) {
			// The game wrote this memory after the dispatch: its bytes are newer than the held result.
			e->dirty = false;
			e->clean_sig_valid = false;
			g_cpq_discard += !there;
			CpDirtyChanged();
			return;
		}
	}
	if (g_pb.pending && BatchConflictsGuestWrite(e->base, e->guest_size)) CpPendingSync(); // guest write below
	if (g.env_trace_writes)
		fprintf(stderr, "NATIVE-WRITE kind=img base=%#llx size=%llu dims=%ux%ux%u bpe=%u mip=%u linear=%d\n",
		        (unsigned long long)e->base, (unsigned long long)e->guest_size, e->w, e->h, e->dz, e->bpe,
		        e->mip, e->linear ? 1 : 0);
	if (e->sw && !CpMakeLinear(e)) fprintf(stderr, "NATIVE-CP-TILED %#llx cannot be read by the CPU\n", (unsigned long long)e->base);
	if (!e->on || !e->dirty || e->sw) return;
	const uint8_t* lin = e->bo.cpu;
	uint8_t* dst = (uint8_t*)(uintptr_t)e->base;
	const uint64_t slice = (uint64_t)e->pitch * e->h * e->bpe;
	GuestWrite gw;
	const double fgw0 = NowUs();
	if (GuestWriteBegin(e->base, e->guest_size, &gw)) {
		e->clean_sig_valid = false;
		return;
	}
	g_p_fi_gw_us += (uint64_t)(NowUs() - fgw0);
	RNOTE(CpLo(e), CpLen(e));
	static uint64_t kept;
	if (e->recur >= CPQ_RECUR && e->seen_frame != g_frame_no && (++kept <= 60 || kept % 1000 == 0))
		fprintf(stderr, "NATIVE-KEPT-OUT frame %llu line %d: a picture of frame %llu goes to the game's memory %#llx+%#llx %ux%ux%u, all bytes %s, %llu times so far\n", (unsigned long long)g_frame_no, line,
		        (unsigned long long)e->seen_frame, (unsigned long long)CpLo(e), (unsigned long long)CpLen(e), e->w, e->h, e->dz, full ? "compared" : "not compared", (unsigned long long)kept);
	g_p_fi_gw_n++;
	const double fi0 = NowUs();
	if (e->linear) {
		const uint64_t moff = e->tl.mip_offset[e->mip];
		const uint64_t row = (uint64_t)e->tl.mip_pitch[e->mip] * e->bpe;
		const uint64_t rows = e->tl.mip_height[e->mip];
		for (uint32_t z = 0; z < e->dz; z++)
			for (uint32_t y = 0; y < e->h; y++) {
				const uint64_t src_off = moff + z * rows * row + (uint64_t)y * row;
				const uint64_t dst_off = z * slice + (uint64_t)y * e->pitch * e->bpe;
				if (src_off + (uint64_t)e->w * e->bpe > e->tl.size || dst_off + (uint64_t)e->w * e->bpe > e->bo.size)
					continue;
				memcpy(dst + src_off, lin + dst_off, (size_t)e->w * e->bpe);
			}
	} else {
		char serr[128] = "";
		const int src_rc = ScatterParallel(&e->tl, e->mip, e->depth_arg, lin, e->pitch, (size_t)slice, dst, serr,
		                                   sizeof(serr));
		if (src_rc) {
			for (uint32_t z = 0; z < e->dz; z++)
				for (uint32_t y = 0; y < e->h; y++)
					for (uint32_t x = 0; x < e->w; x++) {
						const uint32_t off = GcnTiledOffset(&e->tl, e->mip, x, y, z);
						if (off + e->bpe > e->tl.size) continue;
						memcpy(dst + off, lin + z * slice + ((uint64_t)y * e->pitch + x) * e->bpe, e->bpe);
					}
		}
	}
	if (e->linear) {
		g_p_fi_lin_us += (uint64_t)(NowUs() - fi0);
		g_p_fi_lin_n++;
	} else {
		g_p_fi_tile_us += (uint64_t)(NowUs() - fi0);
		g_p_fi_tile_n++;
	}
	GuestWriteEnd(&gw);
	__sync_synchronize();
	e->dirty = false;
	if (g.env_cp_shadow_read) CpImgMarkClean(e);
	CpDirtyChanged();
	g.st.cp_img_flush++;
	CpFlushNote(line, e->base);
	g.cp_img_flush++;
}

#define CP_POOL_MAX 16
static NBo g_cp_pool[CP_POOL_MAX];
static int g_cp_pool_n;
static void CpPoolPut(NBo* b) {
	if (!b || !b->handle) return;
	if (b->userptr) {
		BoFree(b);
		return;
	}
	if (g_cp_pool_n >= CP_POOL_MAX) {
		NBo old = g_cp_pool[0];
		for (int i = 1; i < g_cp_pool_n; i++) g_cp_pool[i - 1] = g_cp_pool[i];
		g_cp_pool_n--;
		CpAddFree(old.va, old.va + old.size);
		BoFree(&old);
	}
	g_cp_pool[g_cp_pool_n++] = *b;
	memset(b, 0, sizeof(*b));
}
static bool CpPoolTake(uint64_t alloc, NBo* out) {
	int best = -1;
	for (int i = 0; i < g_cp_pool_n; i++) {
		if (g_cp_pool[i].size < alloc) continue;
		if (best < 0 || g_cp_pool[i].size < g_cp_pool[best].size) best = i;
	}
	if (best < 0) return false;
	*out = g_cp_pool[best];
	g_cp_pool[best] = g_cp_pool[--g_cp_pool_n];
	memset(&g_cp_pool[g_cp_pool_n], 0, sizeof(g_cp_pool[0]));
	return true;
}
static bool RangesCheck(void) { // BCPS_NATIVE_RANGES_CHECK=1: the quick answers against the slow ones
	static int v = -1;
	if (v < 0) v = getenv("BCPS_NATIVE_RANGES_CHECK") && *getenv("BCPS_NATIVE_RANGES_CHECK") == '1';
	return v;
}
static uint32_t g_cpimg_ver = 1;
// Where the copies in use lie, 0 to 0: none. CpDropOverlap goes through all of them for every write of the GPU.
static struct { uint64_t lo, hi; } g_cp_at[2][CP_MAX]; // buffers, images
static bool g_cp_put[CP_MAX]; // this image's newest result is in the game's memory, or will be before anything queued later
static void CpPlace(int kind, int i, uint64_t base, uint64_t size) {
	if (kind) g_cp_put[i] = false;
	g_cp_at[kind][i].lo = base, g_cp_at[kind][i].hi = !base || !size ? 0 : base + size < base ? ~0ull : base + size;
}
static void CpClear(void) {
	g_cpimg_ver++;
	memset(g_cp_at, 0, sizeof(g_cp_at));
	while (g_cp_pool_n) BoFree(&g_cp_pool[--g_cp_pool_n]);
	for (int i = 0; i < CP_MAX; i++) {
		if (g.cp_buf[i].on) BoFree(&g.cp_buf[i].bo);
		if (g.cp_img[i].on) BoFree(&g.cp_img[i].bo);
		memset(&g.cp_buf[i], 0, sizeof(g.cp_buf[i]));
		memset(&g.cp_img[i], 0, sizeof(g.cp_img[i]));
	}
	g.ncp_free = 0;
	g.cp_bump = CP_VA;
}

static void CpFlushAll(void) {
	for (int i = 0; i < g_cp_n; i++) {
		CpFlushBufEntry(&g.cp_buf[i]);
		CpFlushImgEntry(&g.cp_img[i]);
	}
}

// The pool holds only buffers no queued or running work uses: the next owner writes to them at once.
static void RetireBo(NBo* bo);
static int  CpAlloc(uint64_t size, NBo* out, char* err, size_t errlen);
static void CpRelease(NBo* b) {
	if (!BatchHasBo(b->handle)) {
		CpPoolPut(b);
		return;
	}
	if (g_nretired >= RETIRED_BO_MAX) {
		char ferr[256] = "";
		if (FlushBatch(ferr, sizeof(ferr))) fprintf(stderr, "NATIVE-CP-RELEASE flush failed: %s\n", ferr);
		CpPoolPut(b);
		return;
	}
	g_cp_retire_n++;
	RetireBo(b);
}
// Before the CPU writes new contents into a buffer: work that is still queued keeps the old one.
static int CpOwnBo(NBo* b, uint64_t size, char* err, size_t errlen) {
	CpPendingBo(b);
	if (!BatchHasBo(b->handle)) return 0;
	NBo nb;
	if (CpAlloc(size, &nb, err, errlen)) return -1;
	g_cp_swap_n++;
	CpRelease(b);
	*b = nb;
	return 1;
}

static void CpRemoveBufIndex(int i) {
	CpBuf* e = &g.cp_buf[i];
	if (!e->on) return;
	CpPendingBo(&e->bo);
	if (e->direct && g.batch.ndraws && IN_BATCH(e->part_seq - 1)) {
		char ferr[256] = "";
		g_cp_flush_n++;
		if (FlushBatch(ferr, sizeof(ferr))) fprintf(stderr, "NATIVE-PART flush failed: %s\n", ferr);
	}
	if (e->direct) {
		// CpAllocVa hands out 64 KiB granules while a direct map is only page-rounded: return the whole
		// allocation. Returning bo.size lost up to 60 KiB per free and ran the 512 MiB window dry (~frame 2000).
		CpAddFree(e->bo.va, e->bo.va + ((e->bo.size + 0xffffu) & ~(uint64_t)0xffffu));
		BoFree(&e->bo);
	} else {
		CpRelease(&e->bo);
	}
	memset(e, 0, sizeof(*e));
	CpPlace(0, i, 0, 0);
}

#define CpRemoveImgIndex(i) CpRemoveImgIndexAt((i), __LINE__)
static void CpRemoveImgIndexAt(int i, int line) {
	CpImg* e = &g.cp_img[i];
	if (!e->on) return;
	if (CpSay()) fprintf(stderr, "NATIVE-CP-GONE line=%d %s\n", line, CpImgName(e));
	CpPendingBo(&e->bo);
	g_cpimg_ver++;
	CpRelease(&e->bo);
	memset(e, 0, sizeof(*e));
	CpPlace(1, i, 0, 0);
}

static bool CpEvictKind(int want) { // 0: a buffer, 1: an image, -1: whichever is oldest
	uint64_t best = ~(uint64_t)0;
	int      kind = -1, idx = -1;
	for (int i = 0; i < g_cp_n; i++) {
		const CpBuf* b = &g.cp_buf[i];
		if (want != 1 && b->on && b->last_use != g.cp_gen && b->last_use < best) {
			best = b->last_use;
			kind = 0;
			idx = i;
		}
		const CpImg* im = &g.cp_img[i];
		if (want != 0 && im->on && im->last_use != g.cp_gen && im->last_use < best) {
			best = im->last_use;
			kind = 1;
			idx = i;
		}
	}
	if (kind == 0) {
		CpFlushBufEntry(&g.cp_buf[idx]);
		CpRemoveBufIndex(idx);
		return true;
	}
	if (kind == 1) {
		CpFlushImgEntry(&g.cp_img[idx]);
		CpRemoveImgIndex(idx);
		return true;
	}
	return false;
}

static bool CpEvictOne(void) { return CpEvictKind(-1); }

// Idle pooled BOs still hold window addresses: release the oldest one before giving up on an allocation.
static bool CpPoolDrainOne(void) {
	if (!g_cp_pool_n) return false;
	NBo old = g_cp_pool[0];
	for (int i = 1; i < g_cp_pool_n; i++) g_cp_pool[i - 1] = g_cp_pool[i];
	g_cp_pool_n--;
	CpAddFree(old.va, old.va + old.size);
	BoFree(&old);
	return true;
}

static bool     MemRoom(uint64_t bytes);
static uint64_t CpHeld(void) {
	uint64_t n = 0;
	for (int i = 0; i < g_cp_n; i++) n += (g.cp_img[i].on ? g.cp_img[i].bo.size : 0) + (g.cp_buf[i].on && !g.cp_buf[i].direct ? g.cp_buf[i].bo.size : 0);
	for (int i = 0; i < g_cp_pool_n; i++) n += g_cp_pool[i].size;
	return n;
}
static int CpAlloc(uint64_t size, NBo* out, char* err, size_t errlen) {
	if (!size || size > CP_END - CP_VA) {
		SetErr(err, errlen, "compute shadow resource of %" PRIu64 " bytes is too large", size);
		return -1;
	}
	const uint64_t alloc = (size + 0xffffu) & ~(uint64_t)0xffffu;
	if (!alloc || alloc > CP_END - CP_VA) {
		SetErr(err, errlen, "compute shadow allocation overflow");
		return -1;
	}
	if (CpPoolTake(alloc, out)) return 0;
	uint64_t va = 0;
	for (int gone = 0; CpHeld() + alloc > 448ull << 20 && !MemRoom(alloc) && gone < 32; gone++)
		if (!CpPoolDrainOne() && !CpEvictKind(1)) break;
	for (;;) {
		if (CpTakeFree(alloc, &va)) break;
		if (g.cp_bump >= CP_VA && CP_END - g.cp_bump >= alloc) {
			va = g.cp_bump;
			g.cp_bump += alloc;
			break;
		}
		if (!CpPoolDrainOne() && !CpEvictOne()) {
			SetErr(err, errlen, "compute shadow cache is full (%" PRIu64 " bytes requested)", alloc);
			return -1;
		}
	}
	if (BoCreate(alloc, 0, va, 0, out, err, errlen)) {
		CpAddFree(va, va + alloc);
		return -1;
	}
	return 0;
}

static int CpFreeBufSlot(void) {
	for (int i = 0; i < CP_MAX; i++)
		if (!g.cp_buf[i].on) return g_cp_n = i < g_cp_n ? g_cp_n : i + 1, i;
	if (!CpEvictKind(0)) return -1;
	for (int i = 0; i < CP_MAX; i++)
		if (!g.cp_buf[i].on) return g_cp_n = i < g_cp_n ? g_cp_n : i + 1, i;
	return -1;
}

static int CpFreeImgSlot(void) {
	for (int i = 0; i < CP_MAX; i++)
		if (!g.cp_img[i].on) return g_cp_n = i < g_cp_n ? g_cp_n : i + 1, i;
	if (!CpEvictKind(1)) return -1;
	for (int i = 0; i < CP_MAX; i++)
		if (!g.cp_img[i].on) return g_cp_n = i < g_cp_n ? g_cp_n : i + 1, i;
	return -1;
}

// The same texels in the same places, whatever the format they are written in: one shader clears a volume as integers,
// the next one fills it as floats.
static bool CpSameView(const uint32_t a[8], const uint32_t b[8]) {
	return a[0] == b[0] && (a[1] & 0x3fu) == (b[1] & 0x3fu) && !((a[2] ^ b[2]) & 0x0fffffffu) && !((a[3] ^ b[3]) & 0xfffff000u) && a[4] == b[4] && a[5] == b[5];
}
static bool CpStayOn(void) { // BCPS_NATIVE_CP_STAY=0: a copy goes as soon as anything else uses its memory
	static int v = -1;
	if (v < 0) v = !(getenv("BCPS_NATIVE_CP_STAY") && *getenv("BCPS_NATIVE_CP_STAY") == '0');
	return v;
}
// A queued write to the game's memory (GuestOutMap): who maps it, and the age of what is written if that is a picture of
// ours (~0: bytes a shader makes now).
static const BcpsNativeDraw* g_over_d;
static uint64_t              g_over_gen = ~0ull;
static bool                  CpSyncOut(const BcpsNativeDraw* d, CpImg* e, char* err, size_t errlen);
static bool                  RangeInside(uint64_t in, uint64_t in_size, uint64_t out, uint64_t out_size);
// Games use the same memory for several pictures of one frame. What lies there only in our copy IM goes to the game's memory
// before the write, in the queue: nothing waits for the GPU. True: the copy is settled.
static bool CpGiveWay(CpImg* im, uint64_t base, uint64_t size) {
	if (!g_over_d || !CpStayOn() || !im->dirty || !im->held || !im->wgen) return false;
	if (im->wgen > g_over_gen) { // newer than what is written: it stays on top
		g_over_n[0]++;
		im->full_ok = false, im->full_from = g_frame_no + 8;
		return true;
	}
	if (im->out_gen != im->wgen) {
		if (g_over_gen != ~0ull && RangeInside(CpLo(im), CpLen(im), base, size)) g_over_n[1]++; // nothing of it is left
		else {
			char err[256] = "";
			if (!CpSyncOut(g_over_d, im, err, sizeof(err))) {
				g_over_n[3]++;
				return false;
			}
			g_over_n[2]++;
		}
	}
	im->dirty = im->held = im->full_ok = false, im->clean_sig_valid = false;
	CpDirtyChanged();
	return true;
}
static void CpDropOverlap(uint64_t base, uint64_t size, const BcpsNativeImage* keep_img, bool keep_direct) {
	const uint64_t hi = base + size < base ? ~0ull : base + size;
	if (!base || !size) return;
	for (int i = 0; i < g_cp_n; i++) {
		if (RangesCheck() && ((g.cp_buf[i].on && RangeOverlap(base, size, g.cp_buf[i].base, g.cp_buf[i].size) && !(g_cp_at[0][i].lo < hi && base < g_cp_at[0][i].hi)) ||
		                      (g.cp_img[i].on && RangeOverlap(base, size, g.cp_img[i].base, g.cp_img[i].guest_size) && !(g_cp_at[1][i].lo < hi && base < g_cp_at[1][i].hi))))
			fprintf(stderr, "NATIVE-RANGES place %d of the copies is wrong\n", i);
		if (!(g_cp_at[0][i].lo < hi && base < g_cp_at[0][i].hi) && !(g_cp_at[1][i].lo < hi && base < g_cp_at[1][i].hi)) continue;
		CpBuf* b = &g.cp_buf[i];
		if (keep_direct && b->direct) continue;
		if (b->on && b->last_use != g.cp_gen && RangeOverlap(base, size, b->base, b->size)) {
			CpFlushBufEntry(b);
			CpRemoveBufIndex(i);
		}
		CpImg* im = &g.cp_img[i];
		if (!im->on || im->last_use == g.cp_gen) continue;
		if (!RangeOverlap(base, size, im->base, im->guest_size)) continue;
		// Dynamic-index mip fallback binds several one-mip views of the same image in one dispatch: those
		// views coexist as separate cache entries (each owns one mip range in guest memory).
		if (keep_img && keep_img->single_mip && im->single_mip && im->base == keep_img->base &&
		    CpSameView(im->sharp, keep_img->sharp) && memcmp(&im->tl, &keep_img->tiling, sizeof(im->tl)) == 0)
			continue;
		if (!keep_img && keep_direct && !RangeOverlap(base, size, CpLo(im), CpLen(im))) continue; // another level of that picture
		if (!keep_img && keep_direct && CpGiveWay(im, base, size)) continue;
		if (CpSay())
			fprintf(stderr, "NATIVE-CP-OVER %#llx+%#llx mip=%d (%ux%u levels=%u) pushes out %s\n", (unsigned long long)base, (unsigned long long)size,
			        keep_img && keep_img->single_mip ? (int)keep_img->mip : -1, keep_img ? keep_img->tiling.width : 0, keep_img ? keep_img->tiling.height : 0,
			        keep_img ? keep_img->tiling.levels : 0, CpImgName(im));
		CpFlushImgEntry(im);
		// The GPU writes here, or the game uses the memory for something else inside the frame: the copy stays, what is in it
		// is old. Without it a picture that shares its memory never counts as one written every frame, and goes the slow way.
		if (!im->dirty && ((!keep_img && keep_direct) || CpStayOn())) {
			im->clean_sig_valid = false, im->held = im->full_ok = false;
			continue;
		}
		CpRemoveImgIndex(i);
	}
}

typedef struct {
	uint64_t lo, hi;
} CpDirtyRange;
static CpDirtyRange g_cp_dirty_merged[CP_MAX * 2];
static int g_cp_dirty_merged_n;
LO_SORT(CpDirtySort, g_cp_dirty_merged[0])
static uint64_t g_cp_wrote; // goes on with every result a dispatch leaves in a copy
static uint64_t CpWritten(const CpImg* e) { return g_cp_wrote++, g_cp_put[e - g.cp_img] = false, ++g.content_gen; }
static void CpEnsureDirtyIndex(void) {
	if (g_cp_dirty_built == g_cp_dirty_gen) return;
	g_cp_dirty_n = 0;
	for (int i = 0; i < g_cp_n; i++) {
		CpBuf* b = &g.cp_buf[i];
		if (b->on && b->dirty && !b->direct && g_cp_dirty_n < CP_MAX * 2) {
			CpDirtyRef* r = &g_cp_dirty_refs[g_cp_dirty_n++];
			r->kind = 0;
			r->idx = (uint16_t)i;
			r->base = b->base;
			r->size = b->size;
		}
		CpImg* im = &g.cp_img[i];
		if (im->on && im->dirty && g_cp_dirty_n < CP_MAX * 2) {
			CpDirtyRef* r = &g_cp_dirty_refs[g_cp_dirty_n++];
			r->kind = 1;
			r->idx = (uint16_t)i;
			r->base = CpLo(im);
			r->size = CpLen(im);
		}
	}
	// Sorted, merged union ranges let the per-binding/per-image overlap checks reject the common
	// no-overlap case with one binary search instead of scanning every dirty resource.
	int nm = 0;
	for (int i = 0; i < g_cp_dirty_n; i++) {
		const CpDirtyRef* r = &g_cp_dirty_refs[i];
		const uint64_t hi = r->base + r->size < r->base ? ~(uint64_t)0 : r->base + r->size;
		g_cp_dirty_merged[nm].lo = r->base;
		g_cp_dirty_merged[nm].hi = hi;
		nm++;
	}
	CpDirtySort(g_cp_dirty_merged, nm);
	int out = 0;
	for (int i = 0; i < nm; i++) {
		if (out && g_cp_dirty_merged[i].lo <= g_cp_dirty_merged[out - 1].hi) {
			if (g_cp_dirty_merged[i].hi > g_cp_dirty_merged[out - 1].hi)
				g_cp_dirty_merged[out - 1].hi = g_cp_dirty_merged[i].hi;
		} else {
			g_cp_dirty_merged[out++] = g_cp_dirty_merged[i];
		}
	}
	g_cp_dirty_merged_n = out;
	g_cp_dirty_built = g_cp_dirty_gen;
}
static inline bool CpDirtyAnyOverlap(uint64_t base, uint64_t size) {
	if (!g_cp_dirty_merged_n) return false;
	if (!size) return false;
	const uint64_t hi = base + size < base ? ~(uint64_t)0 : base + size;
	int l = 0, r = g_cp_dirty_merged_n;
	while (l < r) {
		const int m = (l + r) >> 1;
		if (g_cp_dirty_merged[m].hi <= base) l = m + 1;
		else r = m;
	}
	return l < g_cp_dirty_merged_n && g_cp_dirty_merged[l].lo < hi;
}
static bool CpDirtyOverlap(uint64_t base, uint64_t size) {
	CpEnsureDirtyIndex();
	return CpDirtyAnyOverlap(base, size);
}

#define CpFlushOverlapForRead(a, b, c, d) (g_cpf_line = __LINE__, CpFlushOverlapForReadAt((a), (b), (c), (d)), g_cpf_line = 0)
static void CpFlushOverlapForReadAt(uint64_t base, uint64_t size, CpImg* keep_i, CpBuf* keep_b) {
	SLOW_SCOPE("cp-flush-kb", size >> 10);
	CpEnsureDirtyIndex();
	if (!CpDirtyAnyOverlap(base, size)) return;
	for (int i = 0; i < g_cp_dirty_n; i++) {
		const CpDirtyRef* r = &g_cp_dirty_refs[i];
		if (!RangeOverlap(base, size, r->base, r->size)) continue;
		if (r->kind == 0) {
			CpBuf* b = &g.cp_buf[r->idx];
			if (b->on && b->dirty && b != keep_b) CpFlushBufEntry(b);
		} else {
			CpImg* im = &g.cp_img[r->idx];
			if (im->on && im->dirty && im != keep_i) CpFlushImgEntry(im);
		}
	}
}

static uint64_t CpSig(const CpImg* e) { return MemoSig((const uint8_t*)(uintptr_t)CpLo(e), CpLen(e)); }
static int CpParseWriteImage(const BcpsNativeDraw* d, const BcpsNativeImage* img, CpGeom* gm, char* err,
                             size_t errlen) {
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	const uint32_t type_raw = t[3] >> 28, tiling = (t[3] >> 20) & 0x1fu, last_lvl = (t[3] >> 16) & 0xfu;
	const uint32_t base_lvl = (t[3] >> 12) & 0xfu;
	bool single = img->single_mip != 0;
	uint32_t mip = single ? img->mip : 0;
	// A storage-image write without an explicit Lod always addresses the view's base level. shadPS4's
	// Vulkan view is the T# range, so a multi-level T# with such a write only touches mip base_lvl; bind that
	// one level in our linear shadow (no other mip exists in it, so reads of the full chain must use guest).
	if (!single && tl->levels > 1) {
		if (base_lvl >= tl->levels) {
			SetErr(err, errlen, "storage image slot %d: mip %u outside levels %u", img->slot, base_lvl, tl->levels);
			return -1;
		}
		single = true;
		mip = base_lvl;
	}
	// Cube (11) and 1D array (12) are both 2D arrays in shadPS4's SPIR-V layer on gfx10.
	const uint32_t type = (type_raw == 11 || type_raw == 12) ? 13 : type_raw;
	if (img->slot < 0 || img->slot >= P4G_BIND_MAX) {
		SetErr(err, errlen, "storage image slot %d outside the table", img->slot);
		return -1;
	}
	if (type != 8 && type != 9 && type != 10 && type != 13) {
		SetErr(err, errlen,
		       "storage image slot %d: type %u unsupported (only 1D/2D/3D/array/cube compute images handled)",
		       img->slot, type_raw);
		return -1;
	}
	if (!tl->levels || mip >= tl->levels || tl->block || tl->samples != 1 || tl->bits % 8 || !tl->size) {
		SetErr(err, errlen,
		       "storage image slot %d: needs 1-sample non-BC image (levels %u mip %u block %u samples %u bits %u)",
		       img->slot, tl->levels, mip, tl->block, tl->samples, tl->bits);
		return -1;
	}
	if (!single && (last_lvl || tl->levels != 1)) {
		SetErr(err, errlen,
		       "storage image slot %d: mipmapped view without a fallback descriptor (levels %u last_lvl %u)",
		       img->slot, tl->levels, last_lvl);
		return -1;
	}
	(void)last_lvl;
	uint32_t w = 0, h = 0, dz = 0;
	GcnMipElems(tl, mip, type_raw == 10 ? tl->depth : 0, &w, &h, &dz);
	const uint32_t bpe = tl->bits / 8;
	if (!w || !h || !dz || !bpe || w > 16384 || h > 16384) {
		SetErr(err, errlen, "storage image slot %d: bad geometry", img->slot);
		return -1;
	}
	if (type_raw == 10 && !single && dz != (t[4] & 0x1fffu) + 1) {
		SetErr(err, errlen, "storage image slot %d: 3D depth differs from T#", img->slot);
		return -1;
	}
	if (type_raw == 11 && dz != tl->layers) {
		SetErr(err, errlen, "storage image slot %d: cube layers differ from tiling", img->slot);
		return -1;
	}
	const uint32_t pitch = (w * bpe + 255u) / 256u * 256u / bpe;
	const uint64_t slice = (uint64_t)pitch * h * bpe;
	const uint64_t bytes = slice * dz;
	if (!img->base || bytes > 512ull * 1024 * 1024 || !CanRead(d, img->base, tl->size)) {
		SetErr(err, errlen, "storage image slot %d: guest surface not readable", img->slot);
		return -1;
	}
	gm->w = w, gm->h = h, gm->dz = dz, gm->pitch = pitch, gm->bpe = bpe, gm->mip = mip;
	gm->depth_arg = type_raw == 10 ? tl->depth : 0;
	gm->slice = slice, gm->bytes = bytes;
	gm->guest_size = tl->size;
	gm->linear = tiling == 8 || tiling == 31;
	gm->single_mip = single;
	gm->tl = *tl;
	return 0;
}

static int CpLoadImgFromGuest(CpImg* e, char* err, size_t errlen) {
	const uint8_t* src = (const uint8_t*)(uintptr_t)e->base;
	if (e->sw) e->sw = 0, e->read_desc_valid = CpReadDesc(e, e->read_desc) != 0, g_cpimg_ver++; // the tiled copy is the larger one
	uint8_t* dst = e->bo.cpu;
	const uint64_t slice = (uint64_t)e->pitch * e->h * e->bpe;
	const uint64_t need = slice * e->dz;
	if (need > e->bo.size) {
		SetErr(err, errlen, "storage image: shadow BO smaller than image");
		return -1;
	}
	if (e->linear) {
		const uint64_t moff = e->tl.mip_offset[e->mip];
		const uint64_t row = (uint64_t)e->tl.mip_pitch[e->mip] * e->bpe;
		const uint64_t rows = e->tl.mip_height[e->mip];
		for (uint32_t z = 0; z < e->dz; z++)
			for (uint32_t y = 0; y < e->h; y++) {
				const uint64_t src_off = moff + z * rows * row + (uint64_t)y * row;
				const uint64_t dst_off = z * slice + (uint64_t)y * e->pitch * e->bpe;
				if (src_off + (uint64_t)e->w * e->bpe > e->tl.size ||
				    dst_off + (uint64_t)e->w * e->bpe > need) {
					SetErr(err, errlen, "storage image: linear surface outside size");
					return -1;
				}
				memcpy(dst + dst_off, src + src_off, (size_t)e->w * e->bpe);
			}
	} else {
		char gerr[128] = "";
		if (GatherParallel(&e->tl, 0, e->mip, e->depth_arg, src, dst, e->pitch, (size_t)slice, gerr,
		                   sizeof(gerr))) {
			SetErr(err, errlen, "storage image: %s", gerr[0] ? gerr : "gather failed");
			return -1;
		}
	}
	FlushCpu(dst, need);
	return 0;
}

// Allocate a VA range in the compute shadow window (no BO yet).
static int CpAllocVa(uint64_t size, uint64_t* out_va, char* err, size_t errlen) {
	if (!size || size > CP_END - CP_VA) {
		SetErr(err, errlen, "compute shadow resource of %" PRIu64 " bytes is too large", size);
		return -1;
	}
	const uint64_t alloc = (size + 0xffffu) & ~(uint64_t)0xffffu;
	if (!alloc || alloc > CP_END - CP_VA) {
		SetErr(err, errlen, "compute shadow allocation overflow");
		return -1;
	}
	for (;;) {
		uint64_t va = 0;
		if (CpTakeFree(alloc, &va)) {
			*out_va = va;
			return 0;
		}
		if (g.cp_bump >= CP_VA && CP_END - g.cp_bump >= alloc) {
			*out_va = g.cp_bump;
			g.cp_bump += alloc;
			return 0;
		}
		if (!CpPoolDrainOne() && !CpEvictOne()) {
			SetErr(err, errlen, "compute shadow cache is full (%" PRIu64 " bytes requested)", alloc);
			return -1;
		}
	}
}

// Map a page-aligned guest range as a writable GEM_USERPTR BO at a fresh CP-window VA. The GPU stores
// straight into guest pages; no shadow copy or writeback is needed. Returns 0 on success and fills out;
// returns -1 (without setting the caller's error) when the kernel or page protection refuses it.
static int CpMapBufDirect(uint64_t base, uint64_t size, NBo* out, uint64_t* out_delta) {
	const uint64_t lo = base & ~(uint64_t)0xfff;
	const uint64_t hi = (base + size + 0xfff) & ~(uint64_t)0xfff;
	if (hi <= lo || hi < base + size) return -1;
	const uint64_t map_size = hi - lo;
	char verr[160] = "";
	uint64_t va = 0;
	if (CpAllocVa(map_size, &va, verr, sizeof(verr))) return -1;
	if (g_dmem_env) {
		uint64_t dm_off = 0;
		char derr[160] = "";
		const int dr = DmMapAt(lo, map_size, va, out, &dm_off, derr, sizeof(derr));
		if (dr == 0) {
			g_dm.n_map++;
			*out_delta = base - lo;
			if (g.env_trace)
				fprintf(stderr, "NATIVE-CP-DIRECT dmem base=%#llx size=%" PRIu64 " va=%#llx\n",
				        (unsigned long long)base, (uint64_t)size, (unsigned long long)va);
			return 0;
		}
		g_dm.n_fb++;
	}
	struct drm_amdgpu_gem_userptr u = {0};
	u.addr = lo;
	u.size = map_size;
	// Writable userptr requires REGISTER; plain flags 0 is rejected with EACCES.
	u.flags = AMDGPU_GEM_USERPTR_REGISTER;
	int r = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u);
	if (r) {
		// GPU-write-only PS4 pages can still be mapped read-only on the CPU. Lift PROT_WRITE for the
		// range and retry; keep it lifted while the pinned BO is alive so a later mprotect cannot
		// invalidate the userptr mapping, then refresh the maps cache to record the new protection.
		GuestWrite gw;
		// The protection change re-pins/invalidates pages a pending draw batch may read through a map BO.
		if (g_pb.pending && BatchConflictsGuestWrite(lo, map_size)) CpPendingSync();
		if (GuestWriteBegin(lo, map_size, &gw) == 0) {
			r = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u);
			if (r) {
				GuestWriteEnd(&gw);
			} else {
				g.maps.valid = false;
				g.maps.overflow = false;
				if (VmaCan()) g_maps_gen++;
				else (void)MapsLoad();
				if (g.env_cp_direct_dbg) {
					static int shown_lift;
					if (shown_lift++ < 8)
						fprintf(stderr, "NATIVE-CP-DIRECT lift base=%#llx size=%" PRIu64 "\n",
						        (unsigned long long)lo, (uint64_t)map_size);
				}
			}
		}
		if (r) {
			CpAddFree(va, va + ((map_size + 0xffffu) & ~(uint64_t)0xffffu));
			if (g.env_trace || g.env_cp_direct_dbg) {
				static int shown;
				if (shown++ < 8)
					fprintf(stderr, "NATIVE-CP-DIRECT fail base=%#llx size=%" PRIu64 ": %s\n",
					        (unsigned long long)base, (uint64_t)size, strerror(-r));
			}
			return -1;
		}
	}
	struct drm_amdgpu_gem_va v = {0};
	v.handle = u.handle;
	v.operation = AMDGPU_VA_OP_MAP;
	v.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
	v.va_address = va;
	v.map_size = map_size;
	r = VaIoctl(&v);
	if (r) {
		struct drm_gem_close cl = {0};
		cl.handle = u.handle;
		(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
		CpAddFree(va, va + ((map_size + 0xffffu) & ~(uint64_t)0xffffu));
		if (g.env_trace || g.env_cp_direct_dbg) {
			static int shown;
			if (shown++ < 8)
				fprintf(stderr, "NATIVE-CP-DIRECT mapfail base=%#llx size=%" PRIu64 ": %s\n",
				        (unsigned long long)base, (uint64_t)size, strerror(-r));
		}
		return -1;
	}
	memset(out, 0, sizeof(*out));
	out->handle = u.handle;
	out->va = va;
	out->size = map_size;
	out->userptr = true;
	UserNote(out->handle, lo, map_size, va, true);
	*out_delta = base - lo;
	if (g.env_trace)
		fprintf(stderr, "NATIVE-CP-DIRECT base=%#llx size=%" PRIu64 " va=%#llx delta=%" PRIu64 "\n",
		        (unsigned long long)base, (uint64_t)size, (unsigned long long)va,
		        (uint64_t)(base - lo));
	return 0;
}

static int g_cpbuf_hint[64] = {-1};
// Direct CpBufs used by the current compute attempt, so an EPERM from the CS can demote them to shadows.
#define CP_USED_DIRECT_MAX 64
static int g_cp_used_direct[CP_USED_DIRECT_MAX];
static int g_cp_used_direct_n;
static bool g_cp_cs_eperm;
static uint64_t g_cp_eperm_retry;
static void CpNoteDirectUse(const CpBuf* e) {
	const int idx = (int)(e - g.cp_buf);
	for (int i = 0; i < g_cp_used_direct_n; i++)
		if (g_cp_used_direct[i] == idx) return;
	if (g_cp_used_direct_n < CP_USED_DIRECT_MAX) g_cp_used_direct[g_cp_used_direct_n++] = idx;
}
static CpBuf* CpGetBuf(uint64_t base, uint64_t size, bool allow_direct, char* err, size_t errlen) {
	const double bh0 = NowUs();
	CpBuf* hit = NULL;
	int h = (int)(((base >> 8) ^ (size >> 4) ^ (base >> 20)) & 63u);
	const int hi = g_cpbuf_hint[h];
	if (hi >= 0 && hi < CP_MAX) {
		CpBuf* e = &g.cp_buf[hi];
		if (e->on && e->base == base && e->size == size) {
			hit = e; goto hit_found;
		}
	}
	for (int i = 0; i < g_cp_n; i++) {
		CpBuf* e = &g.cp_buf[i];
		if (e->on && e->base == base && e->size == size) {
			hit = e;
			g_cpbuf_hint[h] = i;
			break;
		}
	}
hit_found:
	if (hit) {
		g_p_bget_hit_us += (uint64_t)(NowUs() - bh0);
		if (hit->direct && !allow_direct) {
			// A dispatch that linearizes a live target needs a packed shadow, not direct guest bytes.
			const double br0 = NowUs();
			CpDirectDenyAdd(hit->base, hit->size);
			CpRemoveBufIndex((int)(hit - g.cp_buf));
			g_p_bget_remove_us += (uint64_t)(NowUs() - br0);
			g_p_bget_remove_n++;
			hit = NULL;
		} else {
			CpUse(hit);
			if (hit->direct) {
				g.st.cp_buf_hit++;
				return hit;
			}
			if (hit->dirty) {
				g.st.cp_buf_hit++;
				return hit;
			}
			// Clean: guest may have changed since the last writeback; refresh the shadow unless the
			// sampled guest signature still matches the bytes already in the shadow BO.
			if (hit->clean_sig_valid && size >= 65536 &&
			    MemoSig((const uint8_t*)(uintptr_t)base, size) == hit->clean_sig) {
				g.st.cp_buf_hit++;
				hit->dirty = false;
				hit->lin_img = false;
				return hit;
			}
			const double bl0 = NowUs();
			if (CpOwnBo(&hit->bo, size, err, errlen) < 0) return NULL;
			ParallelCopy(hit->bo.cpu, (const void*)(uintptr_t)base, (size_t)size);
			FlushCpu(hit->bo.cpu, hit->bo.size);
			if (!hit->lin_img && size >= 65536) {
				hit->clean_sig = MemoSig(hit->bo.cpu, size);
				hit->clean_sig_valid = true;
			} else {
				hit->clean_sig_valid = false;
			}
			g_p_bget_reload_us += (uint64_t)(NowUs() - bl0);
			g_p_bget_reload_n++;
			if (hit->dirty) CpDirtyChanged();
			hit->dirty = false;
			hit->lin_img = false;
			g.cp_buf_reloads++;
			return hit;
		}
	}
	const double cbd0 = NowUs();
	CpDropOverlap(base, size, NULL, allow_direct);
	g_p_cpnew_buf_drop_us += (uint64_t)(NowUs() - cbd0);
	NBo bo;
	bool direct = false;
	uint64_t delta = 0;
	if (allow_direct && g.env_cp_direct && !CpDirectDenied(base, size)) {
		const double cbm0 = NowUs();
		const int mr = CpMapBufDirect(base, size, &bo, &delta);
		g_p_cpnew_buf_alloc_us += (uint64_t)(NowUs() - cbm0);
		if (mr == 0) {
			direct = true;
			g.st.cp_buf_direct++;
		}
	}
	if (!direct) {
		if (allow_direct && g.env_cp_direct) g.st.cp_buf_direct_fail++;
		const double cba0 = NowUs();
		const int ar = CpAlloc(size, &bo, err, errlen);
		g_p_cpnew_buf_alloc_us += (uint64_t)(NowUs() - cba0);
		if (ar) return NULL;
		const double cbf0 = NowUs();
		ParallelCopy(bo.cpu, (const void*)(uintptr_t)base, (size_t)size);
		FlushCpu(bo.cpu, bo.size);
		g_p_cpnew_buf_fill_us += (uint64_t)(NowUs() - cbf0);
	}
	g_p_cpnew_buf_n++;
	const double fs0 = NowUs();
	const int slot = CpFreeBufSlot();
	g_p_bget_slot_us += (uint64_t)(NowUs() - fs0);
	if (slot < 0) {
		if (direct) {
			CpAddFree(bo.va, bo.va + bo.size);
			BoFree(&bo);
		} else
			BoFree(&bo);
		SetErr(err, errlen, "no free compute buffer cache slot");
		return NULL;
	}
	CpBuf* e = &g.cp_buf[slot];
	memset(e, 0, sizeof(*e));
	e->on = true;
	e->base = base;
	e->size = size;
	CpPlace(0, slot, base, size);
	e->bo = bo;
	CpUse(e);
	e->dirty = false;
	e->direct = direct;
	e->direct_delta = delta;
	return e;
}
static int g_cpimg_hint[64] = {-1};
static bool CpImgMatch(const CpImg* e, const BcpsNativeImage* img, uint32_t want_mip, bool want_single, bool for_read) {
	if (!e->on || e->base != img->base) return false;
	if (for_read && e->single_mip) return false;
	if (e->single_mip != want_single || e->mip != want_mip) return false;
	if (for_read ? memcmp(e->sharp, img->sharp, sizeof(e->sharp)) != 0 : !CpSameView(e->sharp, img->sharp)) return false;
	if (memcmp(&e->tl, &img->tiling, sizeof(e->tl)) != 0) return false;
	return true;
}
#define CP_IMG_BUCKETS 256
static int g_cpimg_bhead[CP_IMG_BUCKETS];
static int g_cpimg_bnext[CP_MAX];
static uint32_t g_cpimg_map_ver;
static inline unsigned CpImgBaseBucket(uint64_t base) {
	base ^= base >> 33;
	base *= 0xff51afd7ed558ccdull;
	return (unsigned)((base >> 32) & (CP_IMG_BUCKETS - 1));
}
static CpImg* CpFindImgExact(const BcpsNativeImage* img, uint32_t want_mip, bool want_single, bool for_read) {
	const int h = (int)(((img->base >> 8) ^ (want_mip * 13u) ^ (want_single ? 7u : 0u)) & 63u);
	const int hi = g_cpimg_hint[h];
	if (hi >= 0 && hi < CP_MAX && CpImgMatch(&g.cp_img[hi], img, want_mip, want_single, for_read))
		return &g.cp_img[hi];
	if (g_cpimg_map_ver != g_cpimg_ver) {
		memset(g_cpimg_bhead, 0xff, sizeof(g_cpimg_bhead));
		for (int i = 0; i < g_cp_n; i++) {
			if (!g.cp_img[i].on) { g_cpimg_bnext[i] = -1; continue; }
			const int b = (int)CpImgBaseBucket(g.cp_img[i].base);
			g_cpimg_bnext[i] = g_cpimg_bhead[b];
			g_cpimg_bhead[b] = i;
		}
		g_cpimg_map_ver = g_cpimg_ver;
	}
	for (int i = g_cpimg_bhead[CpImgBaseBucket(img->base)]; i >= 0; i = g_cpimg_bnext[i]) {
		if (CpImgMatch(&g.cp_img[i], img, want_mip, want_single, for_read)) {
			g_cpimg_hint[h] = i;
			return &g.cp_img[i];
		}
	}
	return NULL;
}

// A storage image shadow holds raw texels in linear row-major layout, so a graphics T# that addresses
// the same storage geometry can sample it directly even when the sampled view's format/swizzle differs
// from the compute write T# (e.g. a view alias with a different dst_sel). Match by base/geometry/bpe only.
static CpImg* CpFindImgSample(const BcpsNativeImage* img, const GcnTiling* tl) {
	if (!img->base || tl->levels != 1) return NULL;
	if (g_cpimg_map_ver != g_cpimg_ver) {
		memset(g_cpimg_bhead, 0xff, sizeof(g_cpimg_bhead));
		for (int i = 0; i < g_cp_n; i++) {
			if (!g.cp_img[i].on) { g_cpimg_bnext[i] = -1; continue; }
			const int b = (int)CpImgBaseBucket(g.cp_img[i].base);
			g_cpimg_bnext[i] = g_cpimg_bhead[b];
			g_cpimg_bhead[b] = i;
		}
		g_cpimg_map_ver = g_cpimg_ver;
	}
	for (int i = g_cpimg_bhead[CpImgBaseBucket(img->base)]; i >= 0; i = g_cpimg_bnext[i]) {
		CpImg* e = &g.cp_img[i];
		if (!e->on || e->base != img->base || e->single_mip || e->mip != 0) continue;
		if (e->w != tl->width || e->h != tl->height || e->bpe * 8 != tl->bits) continue;
		const uint32_t type_raw = img->sharp[3] >> 28;
		const uint32_t want_dz = type_raw == 10 ? tl->depth
		                                         : (type_raw == 11 || type_raw == 12 || type_raw == 13) ? tl->layers : 1;
		if (e->dz != want_dz) continue;
		const uint32_t wt = e->sharp[3] >> 28;
		const bool sample_3d = type_raw == 10;
		const bool write_3d = wt == 10;
		const bool sample_arr = type_raw == 11 || type_raw == 12 || type_raw == 13;
		const bool write_arr = wt == 11 || wt == 12 || wt == 13;
		if (sample_3d != write_3d || sample_arr != write_arr) continue;
		return e;
	}
	return NULL;
}

// A new copy, with nothing in it yet.
#define CP_SW 27u // 64KB_R_X. Not for volumes: the same mode orders their slices differently, and our copies go slice by slice
static bool SwizzleBlockDims(uint32_t sw, uint32_t bpe, uint32_t* bw, uint32_t* bh);
static uint64_t g_cp_keep_lin[256], g_cp_tiled_n, g_cp_untiled_n; // pictures the CPU has asked for: they stay linear
static uint64_t CpTiledBytes(const BcpsNativeImage* img, const CpGeom* gm) {
	static int on = -1; // BCPS_NATIVE_CP_TILED=0: results of dispatches always lie linear
	if (on < 0) on = !(getenv("BCPS_NATIVE_CP_TILED") && *getenv("BCPS_NATIVE_CP_TILED") == '0');
	const uint32_t type = img->sharp[3] >> 28;
	uint32_t bw, bh;
	if (!on || (type != 9 && type != 11 && type != 13) || gm->w < 64 || gm->h < 64 || gm->bytes < 256 * 1024 || gm->bpe > 16 ||
	    g_cp_keep_lin[(img->base >> 8) * 0x9E3779B97F4A7C15ull >> 56] == img->base || !SwizzleBlockDims(CP_SW, gm->bpe, &bw, &bh))
		return 0;
	return (uint64_t)((gm->w + bw - 1) / bw * bw) * ((gm->h + bh - 1) / bh * bh) * gm->bpe * gm->dz;
}
static CpImg* CpNewImgSw(const BcpsNativeImage* img, const CpGeom* gm, uint64_t tiled, char* err, size_t errlen) {
	NBo bo;
	const double cia0 = NowUs();
	const int ar = CpAlloc(tiled ? tiled : gm->bytes, &bo, err, errlen);
	g_p_cpnew_img_alloc_us += (uint64_t)(NowUs() - cia0);
	if (ar) return NULL;
	const int slot = CpFreeImgSlot();
	if (slot < 0) {
		BoFree(&bo);
		SetErr(err, errlen, "no free compute image cache slot");
		return NULL;
	}
	CpImg* e = &g.cp_img[slot];
	memset(e, 0, sizeof(*e));
	e->on = true;
	e->base = img->base;
	g_cpimg_ver++;
	e->guest_size = gm->guest_size;
	CpPlace(1, slot, e->base, e->guest_size);
	memcpy(e->sharp, img->sharp, sizeof(e->sharp));
	e->tl = img->tiling;
	e->w = gm->w, e->h = gm->h, e->dz = gm->dz, e->pitch = gm->pitch, e->bpe = gm->bpe;
	e->mip = gm->mip;
	e->depth_arg = gm->depth_arg;
	e->single_mip = gm->single_mip;
	e->linear = gm->linear;
	e->bo = bo;
	e->sw = tiled ? CP_SW : 0;
	g_cp_tiled_n += tiled != 0;
	CpUse(e);
	e->dirty = false;
	e->read_desc_valid = CpReadDesc(e, e->read_desc) != 0;
	return e;
}
static CpImg* CpNewImg(const BcpsNativeImage* img, const CpGeom* gm, char* err, size_t errlen) { return CpNewImgSw(img, gm, 0, err, errlen); }
// One slice of a copy, as a 2D picture.
static bool CpSliceDesc(const CpImg* e, uint32_t z, uint32_t d[8]) {
	if (e->sw) return BlitDesc(e->bo.va, e->w, e->h, e->dz, z, e->sw, e->bpe, d);
	return BlitDesc(e->bo.va + (uint64_t)z * e->pitch * e->h * e->bpe, e->pitch, e->h, 1, 0, 0, e->bpe, d);
}
static CpImg* CpGetImg(const BcpsNativeImage* img, const CpGeom* gm, char* err, size_t errlen) {
	CpImg* hit = CpFindImgExact(img, gm->mip, gm->single_mip != 0, false);
	if (hit) {
		CpUse(hit);
		if (hit->dirty) {
			g.st.cp_img_hit++;
			return hit;
		}
		if (g.env_cp_shadow_read && hit->clean_sig_valid && hit->guest_size &&
		    CpSig(hit) == hit->clean_sig) {
			g.st.cp_img_hit++;
			return hit;
		}
		const int own = CpOwnBo(&hit->bo, gm->bytes, err, errlen);
		if (own < 0) return NULL;
		if (own) g_cpimg_ver++, hit->read_desc_valid = CpReadDesc(hit, hit->read_desc) != 0;
		if (CpLoadImgFromGuest(hit, err, errlen)) return NULL;
		if (hit->dirty) CpDirtyChanged();
		hit->dirty = false;
		if (g.env_cp_shadow_read) CpImgMarkClean(hit);
		g.cp_img_reloads++;
		return hit;
	}
	const double cid0 = NowUs();
	CpDropOverlap(img->base, gm->guest_size, img, false);
	g_p_cpnew_img_drop_us += (uint64_t)(NowUs() - cid0);
	CpImg* const e = CpNewImg(img, gm, err, errlen);
	if (!e) return NULL;
	const double cil0 = NowUs();
	const int lr = CpLoadImgFromGuest(e, err, errlen);
	g_p_cpnew_img_load_us += (uint64_t)(NowUs() - cil0);
	if (lr) {
		CpRemoveImgIndex((int)(e - g.cp_img));
		return NULL;
	}
	if (g.env_cp_shadow_read) CpImgMarkClean(e);
	g_p_cpnew_img_n++;
	return e;
}

// Format-natural channel swizzle for storage writes. The PS4 T# dst_sel is a sampling view mapping
// (e.g. an R8 view may expose the channel as W), while a gfx10 IMAGE_STORE applies the descriptor swizzle
// to the stored components; Vulkan storage views use identity view mapping composed with the format's
// natural swizzle. Fields encode X=4, Y=5, Z=6, W=7, 0=zero, 1=one.
static uint32_t StorageDstSel(uint32_t dfmt) {
	switch (dfmt) {
	case 1: case 2: case 4: /* 8, 16, 32 */ return 0x204u;
	case 3: case 5: case 11: /* 8_8, 16_16, 32_32 */ return 0x22cu;
	case 6: case 7: case 13: /* 10_11_11, 11_11_10, 32_32_32 */ return 0x3acu;
	case 8: case 9: case 10: case 12: case 14: /* 4-channel */ return 0xfacu;
	default: return 0xfacu;
	}
}

// Descriptor for one linear shadow view of a storage image: selected mip dimensions, layers/depth of
// the shadow BO, and no guest mip chain. Cube (11) and 1D array (12) are 2D arrays on gfx10.
static const char* BuildShadowDesc(const uint32_t orig[8], uint32_t w, uint32_t h, uint32_t dz, uint64_t sh_va,
                                   uint32_t sw, uint32_t desc[8]) {
	uint32_t nt[8];
	memcpy(nt, orig, sizeof(nt));
	const uint32_t type_raw = orig[3] >> 28;
	const uint32_t type = (type_raw == 11 || type_raw == 12) ? 13 : type_raw;
	nt[2] = ((w - 1) & 0x3fffu) | (((h - 1) & 0x3fffu) << 14);
	const uint32_t dfmt = (orig[1] >> 20) & 0x3fu;
	nt[3] = StorageDstSel(dfmt) | (8u << 20) | (type << 28);
	if (type == 10) {
		nt[4] = (nt[4] & ~0x1fffu) | ((dz - 1) & 0x1fffu);
		nt[5] = 0;
	} else if (type_raw == 11) {
		nt[5] = ((dz - 1) & 0x1fffu) << 13;
	} else if (type != 13) {
		nt[5] = 0;
	}
	// For 1D/2D array views (type 12/13) keep the T# view's BASE_ARRAY / LAST_ARRAY from orig[5]: a
	// single-layer view (BASE_ARRAY=LAST_ARRAY=k) addresses layer k of the full linearized shadow BO, while
	// the shader's array coordinate is relative to that view. Rewriting it to 0..dz-1 sent every layer's
	// compute dispatch to layer 0 (e.g. the 3-layer gamma LUT at 0x2d1d01000).
	return Gfx10Image(nt, desc, sh_va, sw, false, GuestOk);
}

static uint32_t CpWriteDesc(const BcpsNativeImage* img, const CpImg* e, uint8_t* table, char* err,
                            size_t errlen) {
	uint32_t desc[8];
	const char* why = BuildShadowDesc(img->sharp, e->w, e->h, e->dz, e->bo.va, e->sw, desc);
	if (why) {
		SetErr(err, errlen, "storage image slot %d: %s", img->slot, why);
		return 0;
	}
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	return 1;
}

// The compute shadow image BO is always packed linear (BuildShadowDesc), regardless of the guest T#'
// tiling. Sampling it directly needs a linear descriptor with the same format/view fields as the sampled
// T#: clear the tiling bits (gfx10 linear is 8) and let Gfx10Image encode the natural linear row pitch.
static uint32_t CpReadDesc(const CpImg* e, uint32_t desc[8]) {
	uint32_t nt[8];
	memcpy(nt, e->sharp, sizeof(nt));
	nt[3] = (nt[3] & ~(0x1fu << 20)) | (8u << 20);
	const char* why = Gfx10Image(nt, desc, e->bo.va, e->sw, false, GuestOk);
	return why ? 0 : 1;
}

static void CpImgMarkClean(CpImg* e) {
	if (!e) return;
	e->clean_sig_valid = false;
	if (!e->base || !e->guest_size) return;
	e->clean_sig = CpSig(e);
	e->clean_sig_valid = true;
}

// Where the targets in use lie, and which of them have HTILE: asked several times by every dispatch. Made anew when a
// target comes, goes or changes its place (g_tgt_gen, g_tgt_va_gen).
typedef struct { uint64_t lo, hi; } LoHi;
static LoHi     g_trange[TARGET_MAX * 2]; // sorted, those that touch in one
static uint64_t g_tva[TARGET_MAX]; // where the targets begin, the dead ones too; sorted
static int      g_ntrange, g_ntva, g_thtile[TARGET_MAX], g_nthtile;
static uint64_t                    g_thtile_lo, g_thtile_hi; // all of them lie in here
static uint64_t HtileSize(const NTarget* t);
static void TargetRanges(void) {
	static uint64_t seen = ~0ull;
	const uint64_t  now = g_tgt_gen + g_tgt_va_gen;
	if (seen == now) return;
	seen = now, g_ntrange = g_nthtile = 0, g_thtile_lo = ~0ull, g_thtile_hi = 0;
	static uint16_t order[TARGET_MAX]; // by address, as of the last time: nearly sorted already
	static bool     made;
	for (int i = 0; !made && i < TARGET_MAX; i++) order[i] = (uint16_t)i;
	made = true, g_ntva = 0;
	for (int i = 1; i < TARGET_MAX; i++) {
		const uint16_t o = order[i];
		const uint64_t va = g.targets[o].guest_va;
		int            k = i;
		for (; k > 0 && g.targets[order[k - 1]].guest_va > va; k--) order[k] = order[k - 1];
		order[k] = o;
	}
	for (int i = 0; i < TARGET_MAX; i++)
		if (g.targets[order[i]].on && g.targets[order[i]].guest_va) g_tva[g_ntva++] = g.targets[order[i]].guest_va;
	for (int n = 0; n < TARGET_MAX; n++) {
		const int      i = order[n];
		const NTarget* t = &g.targets[i];
		if (!t->on || t->dead || !t->guest_va) continue;
		const uint64_t hi = t->guest_va + TargetGuestSize(t);
		g_trange[g_ntrange].lo = t->guest_va, g_trange[g_ntrange++].hi = hi < t->guest_va ? ~0ull : hi;
		if (HasStencilPlane(t)) g_trange[g_ntrange].lo = t->stencil_va, g_trange[g_ntrange++].hi = t->stencil_va + (uint64_t)t->width * t->height;
		if (t->htile_va && t->kind == 1) {
			g_thtile[g_nthtile++] = i;
			const uint64_t end = t->htile_va + HtileSize(t);
			if (t->htile_va < g_thtile_lo) g_thtile_lo = t->htile_va;
			if (end > g_thtile_hi) g_thtile_hi = end;
		}
	}
	for (int i = 1; i < g_ntrange; i++) { // the stencil planes are out of order
		const LoHi x = g_trange[i];
		int        k = i;
		for (; k > 0 && g_trange[k - 1].lo > x.lo; k--) g_trange[k] = g_trange[k - 1];
		g_trange[k] = x;
	}
	int n = 0;
	for (int i = 0; i < g_ntrange; i++) {
		if (n && g_trange[i].lo <= g_trange[n - 1].hi) {
			if (g_trange[i].hi > g_trange[n - 1].hi) g_trange[n - 1].hi = g_trange[i].hi;
		} else g_trange[n++] = g_trange[i];
	}
	g_ntrange = n;
}
// Does a target begin in LO to HI?
static bool AnyTargetBegins(uint64_t lo, uint64_t hi) {
	TargetRanges();
	int a = 0, b = g_ntva;
	while (a < b) {
		const int m = (a + b) >> 1;
		if (g_tva[m] < lo) a = m + 1;
		else b = m;
	}
	const bool hit = a < g_ntva && g_tva[a] < hi;
	if (RangesCheck()) {
		bool slow = false;
		TargetsRefreshActive();
		for (int i = 0; i < g.ntargets_active; i++) {
			const NTarget* x = &g.targets[g.targets_active[i]];
			slow |= x->on && x->guest_va && x->guest_va >= lo && x->guest_va < hi;
		}
		static uint64_t bad;
		if (slow != hit && bad++ < 40) fprintf(stderr, "NATIVE-RANGES begins differ: %#llx to %#llx quick=%d\n", (unsigned long long)lo, (unsigned long long)hi, hit);
	}
	return hit;
}
// The place and size of a target have been set.
static void TargetMoved(NTarget* t) {
	const uint64_t now = (t->guest_va ^ TargetGuestSize(t) << 24) * 0x9e3779b185ebca87ull ^ (t->stencil_va + t->have_st_tl + t->depth_stencil * 2u) * 0xc2b2ae3d27d4eb4full ^
	                     (t->htile_va ^ (uint64_t)t->width << 40 ^ (uint64_t)t->height << 20 ^ (uint64_t)t->kind ^ (uint64_t)t->samples << 8) * 0xff51afd7ed558ccdull;
	if (t->place != now) t->place = now, g_tgt_va_gen++;
}
static bool AnyTargetOverlapsSlow(uint64_t base, uint64_t size) {
	if (!base || !size) return false;
	const uint64_t hi = base + size < base ? ~(uint64_t)0 : base + size;
	for (int ti = 0; ti < g.ntargets_active; ti++) {
		NTarget* t = &g.targets[g.targets_active[ti]];
		if (!t->on || !t->guest_va) continue;
		const uint64_t tsz = TargetGuestSize(t);
		const uint64_t thi = t->guest_va + tsz < t->guest_va ? ~(uint64_t)0 : t->guest_va + tsz;
		if (t->guest_va < hi && base < thi) return true;
		if (HasStencilPlane(t) && TargetPlanes(t, base, size, false)) return true;
	}
	return false;
}
static bool AnyTargetOverlaps(uint64_t base, uint64_t size) {
	if (!base || !size) return false;
	TargetRanges();
	const uint64_t hi = base + size < base ? ~(uint64_t)0 : base + size;
	int            a = 0, b = g_ntrange; // the first that ends behind BASE
	while (a < b) {
		const int m = (a + b) >> 1;
		if (g_trange[m].hi <= base) a = m + 1;
		else b = m;
	}
	const bool hit = a < g_ntrange && g_trange[a].lo < hi;
	if (RangesCheck()) {
		static uint64_t n, bad;
		TargetsRefreshActive();
		if (AnyTargetOverlapsSlow(base, size) != hit && bad++ < 40) fprintf(stderr, "NATIVE-RANGES differ: %#llx+%#llx quick=%d\n", (unsigned long long)base, (unsigned long long)size, hit);
		if (!(++n & 0xfffff)) fprintf(stderr, "NATIVE-RANGES %llu looked at both ways, %llu differ\n", (unsigned long long)n, (unsigned long long)bad);
	}
	return hit;
}

// What of a T# decides how its copy is laid out: sizes, depth, pitch and whether it is a volume. The rest (level range and
// clamp, number format, channel order, array range) is only a way to look at the same copy: games use several at once.
static void SharpLayout(const uint32_t t[8], uint32_t out[8]) {
	memset(out, 0, 32);
	out[2] = t[2] & 0x0fffffffu;
	out[3] = (t[3] >> 28) == 10;
	out[4] = (t[4] & 0x07ffe000u) | (out[3] ? t[4] & 0x1fffu : 0);
}
static uint32_t CacheBucket(uint64_t base, const uint32_t sharp[8], const GcnTiling* tl, uint64_t hash) {
	uint32_t lay[8];
	SharpLayout(sharp, lay);
	uint64_t h = MemoKeyHash(base, lay, tl) ^ (hash * 0x9e3779b185ebca87ull);
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return (uint32_t)h & (CACHE_BUCKETS - 1);
}

static void CacheMarkUsed(NImgCache* e);
static void MapMarkUsed(NMapCache* e);
static bool LaneTooEarly(uint64_t seq); // a dispatch for the compute ring would read what the graphics ring has yet to fill
static bool TexGpuReady(const TexJob* j, uint32_t sw, bool addrlib);
static bool TexGpu(const TexJob* j, const NBo* bo, uint32_t sw, bool addrlib);
static NImgCache* CacheFind(uint64_t base, const uint32_t* sharp, const GcnTiling* tl, uint64_t hash) {
	const uint32_t b = CacheBucket(base, sharp, tl, hash);
	for (int32_t idx = g.cache_buckets[b]; idx >= 0; idx = g.img_cache[idx].hnext) {
		NImgCache* e = &g.img_cache[idx];
		if (!e->on || e->base != base || e->src_hash != hash) continue;
		if (memcmp(e->sharp, sharp, sizeof(e->sharp)) != 0) {
			uint32_t a[8], b2[8];
			if (e->target_view || e->linc_on) continue; // their contents follow the view
			SharpLayout(e->sharp, a), SharpLayout(sharp, b2);
			if (memcmp(a, b2, sizeof(a))) continue;
		}
		if (memcmp(&e->tiling, tl, sizeof(*tl)) != 0) continue;
		if (e->gpu_seq && LaneTooEarly(e->gpu_seq)) continue;
		CacheMarkUsed(e);
		return e;
	}
	return NULL;
}

// A game that streams a big texture array and draws through many views of it (The Order: 106 views of a cube array of
// 23.6 MB in one frame): each view compared the memory for itself, found the bytes that had arrived since the view
// before, and got a copy of its own: 2.8 s and 3.4 GB. MemoLookupFrame already looks once a frame for each view; this
// is the same promise for the texture: a copy made or compared in this frame serves its other views too. A write the
// runtime knows of has taken the entry out before (CacheDropViewsRange). 2000000 in DIR/off: as before.
#define CACHE_SEEN_MIN (256u << 10)
static uint64_t g_cache_seen_n;
static uint64_t CacheSeen(uint64_t base, const uint32_t* sharp, const GcnTiling* tl) {
	if (tl->size < CACHE_SEEN_MIN || (bcps_native_live() & 0x2000000)) return 0;
	uint32_t want[8], have[8];
	SharpLayout(sharp, want);
	for (int ai = 0; ai < g.cache_nactive; ai++) {
		if (g_ca_lo[ai] != base) continue;
		const NImgCache* e = &g.img_cache[g.cache_active[ai]];
		if (!e->on || e->seen != g_sig_frame || e->base != base || e->target_view || e->linc_on || !e->src_hash) continue;
		SharpLayout(e->sharp, have);
		if (memcmp(have, want, sizeof(want)) || memcmp(&e->tiling, tl, sizeof(*tl))) continue;
		g_cache_seen_n++;
		return e->src_hash;
	}
	return 0;
}

static void CacheUnlink(int slot) {
	NImgCache* e = &g.img_cache[slot];
	if (!e->on) return;
	int32_t* p = &g.cache_buckets[e->bucket];
	while (*p >= 0 && *p != slot) p = &g.img_cache[*p].hnext;
	if (*p == slot) *p = e->hnext;
	e->hnext = -1;
}

static void CacheAddFree(int slab, uint64_t lo, uint64_t hi) {
	if (hi <= lo || lo < CACHE_VA || hi > CACHE_END) return;
	for (int i = 0; i < g.ncache_free;) {
		NCacheRange* r = &g.cache_free[i];
		if (r->slab != slab || hi < r->lo || lo > r->hi) {
			i++;
			continue;
		}
		if (r->lo < lo) lo = r->lo;
		if (r->hi > hi) hi = r->hi;
		*r = g.cache_free[--g.ncache_free];
	}
	if (g.ncache_free < IMG_CACHE_MAX) g.cache_free[g.ncache_free++] = (NCacheRange){lo, hi, slab};
}

// OWN: also addresses without memory, for a buffer of its own. Small pictures go into slabs only: each buffer costs milliseconds
// while memory is short.
static bool CacheTakeFree(uint64_t size, bool own, uint64_t* out, int* slab_out) {
	for (int i = 0; i < g.ncache_free; i++) {
		NCacheRange* r = &g.cache_free[i];
		if (r->hi - r->lo < size || (r->slab < 0 && !own)) continue;
		*out = r->lo;
		*slab_out = r->slab;
		if (r->hi - r->lo == size)
			*r = g.cache_free[--g.ncache_free];
		else
			r->lo += size;
		return true;
	}
	return false;
}
// BCPS_NATIVE_TEX_SAY=1: buffers of large pictures (over 8 MB), made, given back, taken again.
static bool TexSay(uint64_t size) {
	static int on = -1, n;
	if (on < 0) on = getenv("BCPS_NATIVE_TEX_SAY") && *getenv("BCPS_NATIVE_TEX_SAY") == '1';
	return on && size > 8ull << 20 && n++ < 20000;
}
static void CachePoolOut(int i) { // they stay in the order they came
	g_cpool_bytes -= g_cpool[i].size;
	memmove(&g_cpool[i], &g_cpool[i + 1], (size_t)(--g_ncpool - i) * sizeof(g_cpool[0]));
}
static bool CachePoolPut(const NBo* bo) { // an idle one; the oldest make place for it
	if (bo->size > CACHE_POOL_BYTES_MAX / 2) return false;
	while (g_ncpool && (g_ncpool == CACHE_POOL_MAX || g_cpool_bytes + bo->size > CACHE_POOL_BYTES_MAX)) {
		NBo b = g_cpool[0];
		CachePoolOut(0);
		CacheAddFree(-1, b.va, b.va + b.size);
		BoFree(&b);
	}
	g_cpool[g_ncpool++] = *bo;
	g_cpool_bytes += bo->size;
	return true;
}
static void CachePoolRelease(NImgCache* e) {
	if (TexSay(e->bo.size)) fprintf(stderr, "NATIVE-TEX frame %llu: %llu KB of %#llx given back, pool %d with %llu MB\n", (unsigned long long)g_frame_no, (unsigned long long)(e->bo.size >> 10), (unsigned long long)e->base, g_ncpool, (unsigned long long)(g_cpool_bytes >> 20));
	if (CachePoolPut(&e->bo)) return;
	CacheAddFree(-1, e->bo.va, e->bo.va + e->bo.size);
	BoFree(&e->bo);
}
static bool g_cpool_busy; // a buffer may have come here while queued work reads it: only when the list of retired ones was full
static bool CachePoolTake(uint64_t alloc, uint64_t* va, NBo* bo) {
	int best = -1;
	for (int i = 0; i < g_ncpool; i++) {
		if (g_cpool[i].size < alloc || g_cpool[i].size > 2 * alloc) continue; // a small picture would hold a big one's memory
		if (best < 0 || g_cpool[i].size < g_cpool[best].size) best = i;
	}
	if (best < 0) return false;
	*va = g_cpool[best].va;
	*bo = g_cpool[best];
	CachePoolOut(best);
	return true;
}
// Group image-cache allocations into a few large slab BOs. Every cache entry then points at a sub-VA of
// its slab, so a draw batch lists ~one BO per slab instead of hundreds of tiny image BOs in the kernel
// CS BO list (validation/submit cost scales with the number of BOs).
static NBo CacheSlabBo(int slab, uint64_t va, uint64_t alloc) {
	NBo b = {0};
	const NBo* s = &g_img_slabs[slab];
	b.handle = s->handle;
	b.va = va;
	b.size = alloc;
	b.uid = ++g.bo_seq;
	b.cpu = (uint8_t*)s->cpu + (va - s->va);
	return b;
}
// A copy that queued work still samples goes when that work is done (RetiredFree). Games use one piece of memory for a texture and then
// for the result of a dispatch in the same frame: the dispatch had to wait for the GPU before (Until Dawn's menu: 44 ms a frame).
static NBo g_retired[RETIRED_BO_MAX];
static int g_retired_slab[RETIRED_BO_MAX]; // -1: a buffer of its own
static bool CacheDropWaits(uint64_t base, uint64_t size) {
	return g_nretired > RETIRED_BO_MAX - 128 && (BatchConflictMask(base, size) & 4);
}
static void RetiredFull(void) {
	static int n;
	if (n++ < 20) fprintf(stderr, "NATIVE-RETIRED full: a buffer is given back while queued work may use it\n");
	g_cpool_busy = true;
}
static void CacheReleaseEntry(NImgCache* e) {
	if (e->tex_epoch == g_tj.epoch) TexWait();
	if (g_nretired >= RETIRED_BO_MAX) RetiredFull();
	if (g.batch.ndraws && (IN_BATCH(e->batch_seq) || (e->gpu_seq && IN_BATCH(e->gpu_seq))) && g_nretired < RETIRED_BO_MAX) {
		g_retired_slab[g_nretired] = e->slab, g_retired[g_nretired++] = e->bo;
		e->slab = -1;
		memset(&e->bo, 0, sizeof(e->bo));
		return;
	}
	if (e->slab >= 0) {
		CacheAddFree(e->slab, e->bo.va, e->bo.va + e->bo.size);
		e->slab = -1;
		memset(&e->bo, 0, sizeof(e->bo));
		return;
	}
	CachePoolRelease(e);
}
static void RetireBo(NBo* bo) {
	if (!bo || !bo->handle) return;
	if (g_nretired < RETIRED_BO_MAX) {
		g_retired_slab[g_nretired] = -1, g_retired[g_nretired++] = *bo;
		memset(bo, 0, sizeof(*bo));
		return;
	}
	RetiredFull();
	BoFree(bo);
}
static void RetiredFree(int n) { // the first N
	const bool idle = g_free_idle;
	g_free_idle = true;
	for (int i = 0; i < n; i++) {
		const uint64_t va = g_retired[i].va, size = g_retired[i].size;
		if (g_retired_slab[i] >= 0) {
			CacheAddFree(g_retired_slab[i], va, va + size);
			continue;
		}
		// A picture's memory that queued work still read when it was replaced: idle now, so the next one may have it. Given back to the
		// kernel instead, a game that streams large pictures had the same 22 MB made anew three times a second, 5 to 12 ms each.
		if (va >= CACHE_VA && va + size <= CACHE_END && !(bcps_native_live() & 0x20000000) && CachePoolPut(&g_retired[i])) continue;
		CacheAddFree(-1, va, va + size); // only what lies among the texture copies
		if (va >= CP_VA && va < CP_END) CpPoolPut(&g_retired[i]); // keeps or returns the address
		else BoFree(&g_retired[i]);
	}
	g_free_idle = idle;
	g_nretired -= n;
	memmove(g_retired, g_retired + n, (size_t)g_nretired * sizeof(g_retired[0]));
	memmove(g_retired_slab, g_retired_slab + n, (size_t)g_nretired * sizeof(g_retired_slab[0]));
}
static void ReleaseRetired(void) { RetiredFree(g_nretired); }
static int g_draw_imgs[IMG_CACHE_MAX];
static int g_ndraw_imgs;
static int g_draw_maps[MAP_CACHE_MAX];
static int g_ndraw_maps;
static void CacheMarkUsedIdx(int idx) {
	if (idx < 0 || idx >= IMG_CACHE_MAX) return;
	NImgCache* e = &g.img_cache[idx];
	if (e->last_use == g.target_gen) return;
	e->last_use = g.target_gen;
	if (g_ndraw_imgs < IMG_CACHE_MAX) g_draw_imgs[g_ndraw_imgs++] = idx;
}
static void CacheMarkUsed(NImgCache* e) { CacheMarkUsedIdx((int)(e - g.img_cache)); }
static void MapMarkUsed(NMapCache* e) {
	if (e->last_use == g.target_gen) return;
	e->last_use = g.target_gen;
	const int idx = (int)(e - g.map_cache);
	if (idx >= 0 && idx < MAP_CACHE_MAX && g_ndraw_maps < MAP_CACHE_MAX) g_draw_maps[g_ndraw_maps++] = idx;
}

// Evict the least recently used cache entry not touched by the current draw. Returns its (now free) slot, or -1.
// WANT: a place of so many bytes is looked for. Then the oldest one that big goes, unless it belongs to the newer half: taking
// many small ones between which nothing big fits would empty the cache for one picture. BEFORE: only what was last drawn with before
// that (g.target_gen).
static int CacheEvictAt(int victim);
static int CacheEvictSlot(uint64_t want, uint64_t before) {
	int victim = -1, fits = -1;
	for (int i = 0; i < IMG_CACHE_MAX; i++) {
		const NImgCache* e = &g.img_cache[i];
		if (!e->on || e->last_use == g.target_gen || e->last_use >= before) continue;
		if (victim < 0 || e->last_use < g.img_cache[victim].last_use) victim = i;
		if (want && e->bo.size >= want && e->bo.size <= 2 * want && (fits < 0 || e->last_use < g.img_cache[fits].last_use)) fits = i;
	}
	if (victim < 0) return -1;
	if (fits >= 0 && g.target_gen - g.img_cache[fits].last_use > (g.target_gen - g.img_cache[victim].last_use) / 2) victim = fits;
	return CacheEvictAt(victim);
}
static int CacheEvictAt(int victim) {
	NImgCache* e = &g.img_cache[victim];
	if (g.batch.ndraws && IN_BATCH(e->batch_seq)) { // its memory is overwritten next, a queued draw may still sample it
		char ferr[256] = "";
		g_evict_busy++;
		if (FlushBatch(ferr, sizeof(ferr))) {
			fprintf(stderr, "NATIVE-EVICT flush failed: %s\n", ferr);
			return -1;
		}
		if (!e->on) return victim; // went with the batch
	}
	CacheGone(e->base, e->src_hash, true);
	CacheUnlink(victim);
	CacheActiveDel(victim);
	CacheReleaseEntry(e);
	memset(e, 0, sizeof(*e)), g_img_gen++;
	e->slab = -1;
	g.st.cache_evictions++;
	return victim;
}

// A free entry for a copy of a texture. -1: an error, -2: none.
// A game that streams its world fills the table long before the memory. Until 29 December each new texture then waited for
// everything the GPU still had to do (God of War, walking: in one frame of three, 1 to 3.5 ms), and looked through all entries twice. Now the oldest ones no
// queued work reads go, some at a time.
static uint64_t g_img_full;
static int ImgSlot(char* err, size_t errlen) {
	static int at;
	for (int pass = 0; pass < 2; pass++) {
		for (int n = 0; n < IMG_CACHE_MAX; n++) {
			const int i = (at + n) % IMG_CACHE_MAX;
			if (g.img_cache[i].on) continue;
			at = i + 1;
			return i;
		}
		if (pass) break;
		uint64_t oldest = ~0ull;
		for (int i = 0; i < IMG_CACHE_MAX; i++)
			if (g.img_cache[i].last_use < oldest) oldest = g.img_cache[i].last_use;
		const uint64_t lim = oldest + (g.target_gen - oldest) / 16;
		int gone = 0;
		for (int i = 0; i < IMG_CACHE_MAX && gone < 64; i++) {
			const NImgCache* const e = &g.img_cache[i];
			if (e->last_use > lim || e->last_use >= g_gen_frame[0] || e->tex_epoch == g_tj.epoch || (g.batch.ndraws && (IN_BATCH(e->batch_seq) || (e->gpu_seq && IN_BATCH(e->gpu_seq))))) continue;
			if (CacheEvictAt(i) < 0) return -1;
			if (!gone++) at = i;
		}
		if (!(g_img_full++ % 256)) fprintf(stderr, "NATIVE-CACHE table full, time %llu: %d old copies go\n", (unsigned long long)g_img_full, gone);
	}
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	const int slot = CacheEvictSlot(0, ~0ull);
	if (slot >= 0) return slot;
	g.st.cache_fail++;
	return -2;
}

// May the copies of textures take BYTES more? They may as long as the system keeps ROOM; then the oldest make place.
// GPUReclaim: pages the kernel keeps from freed buffers and hands out again, not part of MemAvailable.
static uint64_t g_cache_grown;
static bool CacheRoom(uint64_t bytes) { return g_cache_grown < 256ull << 20 || MemRoom(bytes); }
static bool MemRoom(uint64_t bytes) {
	static int64_t room = -1;
	if (room < 0) room = getenv("BCPS_NATIVE_CACHE_ROOM") ? atoll(getenv("BCPS_NATIVE_CACHE_ROOM")) : 900;
	FILE* f = fopen("/proc/meminfo", "r");
	if (!f) return true;
	char     line[128];
	uint64_t kb = 0, v;
	while (fgets(line, sizeof(line), f))
		if (sscanf(line, "MemAvailable: %" SCNu64, &v) == 1 || sscanf(line, "GPUReclaim: %" SCNu64, &v) == 1) kb += v;
	fclose(f);
	return (kb << 10) >= bytes + ((uint64_t)room << 20);
}
// Allocate an image-cache BO (or slab suballocation). Returns 0 on success, 1 when eviction found no
// victim, and -1 on allocation failure. The caller increments cache_fail for the 1 case.
// While less than half a gigabyte is left beyond the reserve: the copy of about this size that has not been drawn with for
// longest, if that was ten seconds of frames ago or more. -1: none. The same for a big one while the kernel has no whole pieces of
// memory for it: moving pages about for 22 MB took it up to half a second, in the middle of a frame.
static int CacheOldFits(uint64_t alloc) {
	static uint64_t mark[10], at, looked;
	static bool     tight;
	if (g_frame_no / 60 != at) {
		at = g_frame_no / 60;
		memmove(mark + 1, mark, sizeof(mark) - sizeof(mark[0]));
		mark[0] = g.target_gen;
	}
	if (looked != g_frame_no) looked = g_frame_no, tight = !MemRoom(512ull << 20);
	const bool pieces = !tight && alloc >= 4ull << 20 && !WholePieces(alloc);
	if ((!tight && !pieces) || alloc < 64 * KIB || !mark[9]) return -1;
	int best = -1;
	for (int i = 0; i < IMG_CACHE_MAX; i++) {
		const NImgCache* e = &g.img_cache[i];
		if (!e->on || e->last_use >= mark[9] || e->bo.size < alloc || e->bo.size > alloc + (pieces ? alloc : alloc / 2)) continue;
		if (best < 0 || e->last_use < g.img_cache[best].last_use) best = i;
	}
	static uint64_t n, found;
	if (pieces && (found += best >= 0, !(n++ % 64)))
		fprintf(stderr, "NATIVE-PIECES %llu big textures while memory lies in small pieces, %llu took an old copy's place\n", (unsigned long long)n, (unsigned long long)found);
	return best;
}
static int CachePoolIdle(char* err, size_t errlen) {
	if (!g_cpool_busy) return 0;
	g_cpool_busy = false;
	return g.batch.ndraws && FlushBatch(err, errlen) ? -1 : 0;
}
static bool CachePoolDrop(void) { // the biggest one goes back to the system, its addresses to the free list
	if (!g_ncpool) return false;
	int at = 0;
	for (int i = 1; i < g_ncpool; i++)
		if (g_cpool[i].size > g_cpool[at].size) at = i;
	NBo b = g_cpool[at];
	CachePoolOut(at);
	CacheAddFree(-1, b.va, b.va + b.size);
	BoFree(&b);
	return true;
}
static bool SlabRelease(void) { // a slab with nothing in it any more
	for (int i = 0; i < g.ncache_free; i++) {
		const NCacheRange r = g.cache_free[i];
		if (r.slab < 0 || r.hi - r.lo != IMG_SLAB_SIZE) continue;
		g.cache_free[i] = g.cache_free[--g.ncache_free];
		NBo b = g_img_slabs[r.slab];
		memset(&g_img_slabs[r.slab], 0, sizeof(b)); // before BoFree, which refuses the handle of a slab
		g_cache_grown -= IMG_SLAB_SIZE;
		BoFree(&b);
		return true;
	}
	return false;
}
static int CacheAllocBo(uint64_t alloc, uint64_t* va_out, NBo* bo_out, int* slab_out, char* err, size_t errlen) {
	*slab_out = -1;
	if (alloc > IMG_SLAB_SIZE && SpareSteps()) { // steps of an eighth of a power of two: one made beforehand or dropped by another fits more often
		const uint64_t step = 1ull << (60 - __builtin_clzll(alloc));
		alloc = (alloc + step - 1) & ~(step - 1);
	}
	// What lies in the pool is idle (CacheReleaseEntry keeps back what queued work reads), and what fills it is queued behind
	// that work: nothing to wait for. The flush here cost Horizon's open world a quarter of the thread's time.
	if (CachePoolTake(alloc, va_out, bo_out)) return CachePoolIdle(err, errlen);
	const int old = CacheOldFits(alloc);
	if (old >= 0) { // memory is short: an old copy's place rather than new memory, which the kernel has to win back first
		(void)CacheEvictAt(old);
		if (CachePoolTake(alloc, va_out, bo_out)) return CachePoolIdle(err, errlen);
	}
	const uint64_t cflags = g.env_cache_uswc ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0;
	const uint32_t cvm = g.env_cache_uswc ? WcType(1) : 0;
	const bool big = alloc > IMG_SLAB_SIZE || g_n_img_slabs >= IMG_SLAB_MAX;
	bool must = false, none = false; // nothing old is left to go: take new memory; there is none: then anything goes
	for (int gone = 0;; gone++) {
		uint64_t va = 0;
		int slab = -1;
		if (gone && CachePoolTake(alloc, va_out, bo_out)) return CachePoolIdle(err, errlen);
		if (CacheTakeFree(alloc, big && !none && (gone || CacheRoom(alloc)), &va, &slab)) {
			if (slab >= 0) {
				*bo_out = CacheSlabBo(slab, va, alloc);
				*va_out = va;
				*slab_out = slab;
				return 0;
			}
			if (BoCreate(alloc, cflags, va, cvm, bo_out, err, errlen)) {
				CacheAddFree(-1, va, va + alloc);
				none = true;
				continue;
			}
			*va_out = va;
			return 0;
		}
		if (alloc <= IMG_SLAB_SIZE && g.cache_bump >= CACHE_VA && CACHE_END - g.cache_bump >= IMG_SLAB_SIZE &&
		    g_n_img_slabs < IMG_SLAB_MAX && !none && (must || CacheRoom(IMG_SLAB_SIZE))) {
			int si = 0; // in the place of one given back (SlabRelease)
			while (si < g_n_img_slabs && g_img_slabs[si].handle) si++;
			const uint64_t sva = si < g_n_img_slabs ? g_img_slab_va[si] : g.cache_bump;
			if (BoCreate(IMG_SLAB_SIZE, cflags, sva, cvm, &g_img_slabs[si], err, errlen)) {
				memset(&g_img_slabs[si], 0, sizeof(g_img_slabs[si]));
				none = true;
				continue;
			}
			if (si == g_n_img_slabs) {
				g.cache_bump += 2 * IMG_SLAB_SIZE; // the second half stays empty: whoever writes past the end is found at once
				g_n_img_slabs++;
				g_img_slab_va[si] = sva;
			}
			g_cache_grown += IMG_SLAB_SIZE;
			fprintf(stderr, "NATIVE-SLAB %d at %#llx, handle %u, op %llu, frame %llu\n", si, (unsigned long long)sva, g_img_slabs[si].handle, (unsigned long long)g_op_seq, (unsigned long long)g_frame_no);
			CacheAddFree(si, sva + alloc, sva + IMG_SLAB_SIZE);
			*bo_out = CacheSlabBo(si, sva, alloc);
			*va_out = sva;
			*slab_out = si;
			return 0;
		}
		if (g.cache_bump >= CACHE_VA && CACHE_END - g.cache_bump >= alloc && big && !none && (must || CacheRoom(alloc))) {
			const uint64_t va = g.cache_bump;
			if (BoCreate(alloc, cflags, va, cvm, bo_out, err, errlen)) {
				none = true;
				continue;
			}
			g.cache_bump += alloc;
			*va_out = va;
			return 0;
		}
		// Do not fit this one, yet they hold memory. For a small picture an old small one goes first.
		if ((big || gone >= 32) && (SlabRelease() || CachePoolDrop())) continue;
		// The last frame's go as well, or at a cut both scenes were held (The Order: 1.6 GB more in six seconds), unless what goes comes
		// back at once (CacheGone). This frame's never do.
		if (CacheEvictSlot(alloc, g_gen_frame[g_frame_no < g_cache_hold]) >= 0) continue;
		if (!must && !none) {
			must = true;
			continue;
		}
		if (gone == 256 && g.batch.ndraws && FlushBatch(err, errlen)) return -1; // the oldest were all in use: their memory comes back now
		if (CacheEvictSlot(alloc, ~0ull) >= 0) continue;
		if (!g.batch.ndraws) return 1;
		if (FlushBatch(err, errlen)) return -1;
		if (CacheEvictSlot(alloc, ~0ull) < 0) return 1;
	}
}

// BCPS_NATIVE_LAYER_INC: two views (different T# words) of one layered image must not overwrite each other's
// entry through the reuse-by-(base,tiling) shortcut below. A layered candidate build only reuses an entry with
// identical sharp words, and no build overwrites an entry carrying linc state of another view.
static bool g_linc_strict_sharp;

// 0: stored in a persistent cache BO (*va_out); 1: no room in this draw, caller falls back to NewShadow;
// -1: allocation failure.
static TexJob* g_tex_job; // CacheStore without DATA: this job fills the entry
static int CacheStore(uint64_t base, const uint32_t* sharp, const GcnTiling* tl, uint64_t hash, const void* data,
                      uint64_t size, uint32_t sw_mode, bool addrlib, bool target_view, uint64_t view_gen,
                      uint32_t target_handle, uint64_t* va_out, char* err, size_t errlen) {
	const uint64_t alloc = (size + 0xffffu) & ~(uint64_t)0xffffu;
	if (!alloc) return 1;
	static int big;
	if (size > 24ull << 20 && big < 40)
		big++, fprintf(stderr, "NATIVE-TEX-BIG %#llx: %llu MB of the game's, %llu MB of ours, %08x %08x %08x %08x %08x %08x %08x %08x\n", (unsigned long long)base, (unsigned long long)(tl->size >> 20), (unsigned long long)(size >> 20), sharp[0], sharp[1],
		               sharp[2], sharp[3], sharp[4], sharp[5], sharp[6], sharp[7]);
	const bool gpu = !data && TexGpuReady(g_tex_job, sw_mode, addrlib);
	if (!target_view) {
		// Reuse a non-target cache entry with the same geometry in place when its content hash changed
		// (dynamic guest textures rewritten every frame): keep the BO/slot and refresh its hash bucket.
		for (int ai = 0; ai < g.cache_nactive; ai++) {
			const int i = g.cache_active[ai];
			if (g_ca_lo[ai] != base) continue;
			NImgCache* e = &g.img_cache[i];
			if (!e->on || e->target_view || e->base != base || e->addrlib != addrlib) continue;
			if (memcmp(&e->tiling, tl, sizeof(*tl)) != 0) continue;
			if (g.env_layer_inc && (g_linc_strict_sharp || e->linc_on) && memcmp(e->sharp, sharp, sizeof(e->sharp)))
				continue;
			if (alloc > e->bo.size) continue;
			if (g.batch.ndraws && (IN_BATCH(e->batch_seq) || (e->gpu_seq && IN_BATCH(e->gpu_seq)))) {
				if (e->linc_on || g_linc_strict_sharp) {
					if (FlushBatch(err, errlen)) return -1;
				} else
					continue; // queued draws read it: a new place, two or three take turns
			}
			CacheUnlink(i);
			memcpy(e->sharp, sharp, sizeof(e->sharp));
			e->desc_ready = false;
			if (e->tex_epoch == g_tj.epoch) TexWait();
			if (data) {
				memcpy(e->bo.cpu, data, (size_t)size);
				if (!g.env_cache_uswc) FlushCpu(e->bo.cpu, (size_t)size);
			} else if (gpu && TexGpu(g_tex_job, &e->bo, sw_mode, addrlib)) {
				e->gpu_seq = g.batch.seq;
			} else {
				TexQueue(g_tex_job, e->bo.cpu);
				e->tex_epoch = g_tj.epoch;
			}
			e->src_hash = hash, g_img_gen++;
			e->seen = g_sig_frame;
			e->size = size;
			e->sw_mode = sw_mode;
			CacheMarkUsed(e);
			const uint32_t b = CacheBucket(base, sharp, tl, hash);
			e->bucket = b;
			e->hnext = g.cache_buckets[b];
			g.cache_buckets[b] = i;
			*va_out = e->bo.va;
			return 0;
		}
	}
	const int slot = ImgSlot(err, errlen);
	if (slot < 0) return slot < -1 ? 1 : -1;
	uint64_t va = 0;
	NBo bo;
	int slab = -1;
	const uint64_t ups = g.bo_seq;
	CacheGone(base, hash, false);
	const int ar = CacheAllocBo(alloc, &va, &bo, &slab, err, errlen);
	if (ar < 0) return -1;
	if (ar > 0) {
		g.st.cache_fail++;
		return 1;
	}
	if (TexSay(alloc)) {
		char at_same[400] = "";
		int  o = 0;
		for (int i = 0; i < IMG_CACHE_MAX && o < 300; i++) {
			const NImgCache* c = &g.img_cache[i];
			if (c->on && c->base == base) o += snprintf(at_same + o, sizeof(at_same) - (size_t)o, " [%llu KB hash %016llx used %llu ago batch %d gpu %d linc %d view %d%s%s]", (unsigned long long)(c->bo.size >> 10), (unsigned long long)c->src_hash, (unsigned long long)(g.target_gen - c->last_use), IN_BATCH(c->batch_seq), c->gpu_seq && IN_BATCH(c->gpu_seq), c->linc_on, c->target_view, memcmp(&c->tiling, tl, sizeof(*tl)) ? " other layout" : "", memcmp(c->sharp, sharp, sizeof(c->sharp)) ? " other T#" : "");
		}
		fprintf(stderr, "NATIVE-TEX frame %llu: %llu KB for %#llx %s, hash %016llx, %ux%u levels %u base/last/minlod %x, pool %d with %llu MB, room %d; same address:%s\n", (unsigned long long)g_frame_no, (unsigned long long)(alloc >> 10), (unsigned long long)base,
		        g.bo_seq != ups ? "NEW" : "from the pool", (unsigned long long)hash, tl->width, tl->height, tl->levels, (sharp[3] >> 12 & 15) | (sharp[3] >> 16 & 15) << 4 | (sharp[1] >> 8 & 0xfff) << 8, g_ncpool, (unsigned long long)(g_cpool_bytes >> 20), MemRoom(512ull << 20), at_same);
	}
	if (data) {
		memcpy(bo.cpu, data, (size_t)size);
		if (!g.env_cache_uswc) FlushCpu(bo.cpu, bo.size);
	}
	const bool filled = gpu && TexGpu(g_tex_job, &bo, sw_mode, addrlib);
	if (!data && !filled) TexQueue(g_tex_job, bo.cpu);
	const uint32_t b = CacheBucket(base, sharp, tl, hash);
	NImgCache* e = &g.img_cache[slot];
	memset(e, 0, sizeof(*e)), g_img_gen++;
	e->on = true;
	e->base = base;
	memcpy(e->sharp, sharp, sizeof(e->sharp));
	e->tiling = *tl;
	e->src_hash = hash;
	e->seen = g_sig_frame;
	e->size = size;
	e->sw_mode = sw_mode;
	e->addrlib = addrlib;
	e->target_view = target_view;
	e->view_gen = view_gen;
	e->target_handle = target_handle;
	e->bo = bo;
	e->slab = slab;
	e->tex_epoch = data || filled ? 0 : g_tj.epoch;
	e->gpu_seq = filled ? g.batch.seq : 0;
	g_draw_imgs[g_ndraw_imgs < IMG_CACHE_MAX ? g_ndraw_imgs++ : 0] = slot;
	e->last_use = g.target_gen;
	e->bucket = b;
	e->hnext = g.cache_buckets[b];
	g.cache_buckets[b] = slot;
	if (!target_view) CacheActiveAdd(slot);
	*va_out = bo.va;
	return 0;
}

// CacheStore for tiled images that are gathered directly into the cache BO: allocates/reuses the BO first,
// then lets GatherParallel write the linear texels into it, avoiding a packed temp buffer and a second copy.
static int CacheStoreGather(uint64_t base, const uint32_t* sharp, const GcnTiling* tl, uint64_t hash, uint64_t size,
                            const uint8_t* tiled, uint32_t pitch, size_t slice, uint32_t dz, uint64_t* va_out,
                            char* err, size_t errlen) {
	const uint64_t alloc = (size + 0xffffu) & ~(uint64_t)0xffffu;
	if (!alloc) return 1;
	const bool later = TexOn();
	TexJob     job;
	if (later) job = (TexJob){.tl = *tl, .src = tiled, .src_size = tl->size, .size = size, .dz = dz, .pitch = pitch, .slice = slice};
	const bool gpu = later && TexGpuReady(&job, 0, false);
	for (int ai = 0; ai < g.cache_nactive; ai++) {
		const int i = g.cache_active[ai];
		if (g_ca_lo[ai] != base) continue;
		NImgCache* e = &g.img_cache[i];
		if (!e->on || e->target_view || e->base != base || e->addrlib) continue;
		if (memcmp(&e->tiling, tl, sizeof(*tl)) != 0) continue;
		if (alloc > e->bo.size) continue;
		if (g.batch.ndraws && (IN_BATCH(e->batch_seq) || (e->gpu_seq && IN_BATCH(e->gpu_seq)))) continue; // queued draws read it: a new place, two or three take turns
		CacheUnlink(i);
		memcpy(e->sharp, sharp, sizeof(e->sharp));
		e->desc_ready = false;
		g_p_st_reuse_n++;
		const double sg0 = NowUs();
		if (e->tex_epoch == g_tj.epoch) TexWait();
		const bool filled = gpu && TexGpu(&job, &e->bo, 0, false);
		if (filled) {
			e->gpu_seq = g.batch.seq;
		} else if (later) {
			TexQueue(&job, e->bo.cpu);
			e->tex_epoch = g_tj.epoch;
		} else if (GatherParallel(tl, 0, 0, dz, tiled, e->bo.cpu, pitch, slice, err, errlen)) return -1;
		g_p_store_gather_us += (uint64_t)(NowUs() - sg0);
		const double sf0 = NowUs();
		if (!later) FlushCpu(e->bo.cpu, (size_t)size);
		g_p_store_flush_us += (uint64_t)(NowUs() - sf0);
		g_p_store_n++;
		e->src_hash = hash, g_img_gen++;
		e->seen = g_sig_frame;
		e->size = size;
		e->sw_mode = 0;
		CacheMarkUsed(e);
		const uint32_t b = CacheBucket(base, sharp, tl, hash);
		e->bucket = b;
		e->hnext = g.cache_buckets[b];
		g.cache_buckets[b] = i;
		*va_out = e->bo.va;
		return 0;
	}
	const int slot = ImgSlot(err, errlen);
	if (slot < 0) return slot < -1 ? 1 : -1;
	uint64_t va = 0;
	NBo bo;
	int slab = -1;
	const double sbo0 = NowUs();
	CacheGone(base, hash, false);
	const int ar = CacheAllocBo(alloc, &va, &bo, &slab, err, errlen);
	if (ar < 0) return -1;
	if (ar > 0) {
		g.st.cache_fail++;
		return 1;
	}
	if (slab >= 0)
		g_p_st_new_n++;
	else
		g_p_st_pool_n++;
	g_p_st_alloc_us += (uint64_t)(NowUs() - sbo0);
	const double sg0 = NowUs();
	const bool filled = gpu && TexGpu(&job, &bo, 0, false);
	if (filled)
		;
	else if (later)
		TexQueue(&job, bo.cpu);
	else if (GatherParallel(tl, 0, 0, dz, tiled, bo.cpu, pitch, slice, err, errlen)) {
		if (slab >= 0)
			CacheAddFree(slab, va, va + alloc);
		else {
			CacheAddFree(-1, va, va + alloc);
			BoFree(&bo);
		}
		return -1;
	}
	g_p_store_gather_us += (uint64_t)(NowUs() - sg0);
	const double sf0 = NowUs();
	if (!g.env_cache_uswc && !later) FlushCpu(bo.cpu, (size_t)size);
	g_p_store_flush_us += (uint64_t)(NowUs() - sf0);
	g_p_store_n++;
	const uint32_t b = CacheBucket(base, sharp, tl, hash);
	NImgCache* e = &g.img_cache[slot];
	memset(e, 0, sizeof(*e)), g_img_gen++;
	e->on = true;
	e->base = base;
	memcpy(e->sharp, sharp, sizeof(e->sharp));
	e->tiling = *tl;
	e->src_hash = hash;
	e->seen = g_sig_frame;
	e->size = size;
	e->sw_mode = 0;
	e->addrlib = false;
	e->target_view = false;
	e->bo = bo;
	e->slab = slab;
	e->tex_epoch = later && !filled ? g_tj.epoch : 0;
	e->gpu_seq = filled ? g.batch.seq : 0;
	g_draw_imgs[g_ndraw_imgs < IMG_CACHE_MAX ? g_ndraw_imgs++ : 0] = slot;
	e->last_use = g.target_gen;
	e->bucket = b;
	e->hnext = g.cache_buckets[b];
	g.cache_buckets[b] = slot;
	CacheActiveAdd(slot);
	*va_out = bo.va;
	return 0;
}

// A layered image entry built from live per-slice targets (BCPS_NATIVE_LAYER_INC) survives a draw batch that
// only rendered into one of its live slices: that slice's texels come from the native target and are covered
// by the per-slice content_gen in the entry signature, so the entry cannot be hit stale and its other slices
// stay valid. Any other write to the range (compute, guest write, a target that is not exactly one live slice)
// still drops it.
static bool LincKeepsRange(const NImgCache* e, uint64_t lo, uint64_t hi) {
	if (!e->linc_on || !e->linc_stride || lo < e->base || (lo - e->base) % e->linc_stride) return false;
	const uint64_t z = (lo - e->base) / e->linc_stride;
	if (z >= e->linc_layers || !((e->linc_live >> z) & 1u) || hi - lo > e->linc_stride) return false;
	const int ti = e->linc_tgt[z];
	if (ti < 0 || ti >= TARGET_MAX) return false;
	const NTarget* t = &g.targets[ti];
	return t->on && t->kind == 0 && t->guest_va == lo;
}

// Drop cached sampled-image views (including target-view retiles) and hash memos over a guest range, without
// touching live render targets. Used when a native draw changes the texels of a render target.
static void CacheDropViewsRangeEx(uint64_t base, uint64_t size, bool keep_linc, int line) {
	SLOW_SCOPE("drop-kb", size >> 10);
	if (!base || !size || base + size < base) return;
	WriterNote(base, size, line);
	RTRACE(base, size, "op %llu written %#llx+%#llx (line %d)\n", (unsigned long long)g_op_seq, (unsigned long long)base, (unsigned long long)size, line);
	const uint64_t lo = base, hi = base + size;
	if (g_nuni) UniWritten(lo, hi);
	CacheRangeIndexEnsure();
	const bool any = CacheRangeIndexAny(lo, hi);
	if (g.hash_persist && !any) return;
	for (int ai = 0; any;) {
		ai = RiNext(g_ca_lo, g_ca_hi, ai, g.cache_nactive, lo, hi);
		if (ai >= g.cache_nactive) break;
		const int i = g.cache_active[ai];
		NImgCache* e = &g.img_cache[i];
		if (!e->on) {
			CacheActiveDel(i);
			continue;
		}
		if (e->target_view) {
			ai++;
			continue;
		}
		const uint64_t esz = e->tiling.size ? e->tiling.size : 1;
		if (e->base < hi && lo < e->base + esz) {
			if (keep_linc && LincKeepsRange(e, lo, hi)) {
				g_linc_why[LW_KEEP]++;
				ai++;
				continue;
			}
			if (e->linc_on) {
				g_linc_why[LW_DROP]++;
				LincDropSite(line);
			}
			CacheUnlink(i);
			CacheActiveDel(i);
			CacheReleaseEntry(e);
			memset(e, 0, sizeof(*e)), g_img_gen++;
			e->slab = -1;
			continue;
		}
		ai++;
	}
	if (g.hash_persist) {
		for (int ai = 0;;) {
			ai = RiNext(g_ma_lo, g_ma_hi, ai, g.memo_nactive, lo, hi);
			if (ai >= g.memo_nactive) break;
			const int i = g.memo_active[ai];
			NHMemoEntry* e = &g.memo[i];
			if (e->gen != 1) {
				MemoActiveDel(i);
				continue;
			}
			const uint64_t esz = e->tiling.size ? e->tiling.size : 1;
			if (e->base < hi && lo < e->base + esz) {
				e->gen = 2;
				g_memo_tombs++;
				MemoActiveDel(i);
				continue;
			}
			ai++;
		}
	} else {
		for (int i = 0; i < HASH_MEMO_MAX; i++) {
			NHMemoEntry* e = &g.memo[i];
			if (e->gen != 1) continue;
			const uint64_t esz = e->tiling.size ? e->tiling.size : 1;
			if (e->base < hi && lo < e->base + esz) e->gen = 0;
		}
	}
}

// Every drop site reports its own line in the linc diagnostics.
#define CacheDropViewsRange(b, sz) CacheDropViewsRangeEx((b), (sz), false, __LINE__)
// Variant for writeback sites that have just bumped the live target's content_gen (see LincKeepsRange).
#define CacheDropViewsRangeKeep(b, sz) CacheDropViewsRangeEx((b), (sz), g.env_layer_inc, __LINE__)

// Whether CacheDropViewsRangeKeep over this range would free a cached copy the pending batch still samples.
static bool CacheDropHitsBatch(uint64_t base, uint64_t size) {
	const uint64_t lo = base, hi = base + size;
	if (!RiAny(lo, hi)) return false;
	for (int ai = 0; (ai = RiNext(g_ca_lo, g_ca_hi, ai, g.cache_nactive, lo, hi)) < g.cache_nactive; ai++) {
		const NImgCache* e = &g.img_cache[g.cache_active[ai]];
		if (!e->on || e->target_view || !IN_BATCH(e->batch_seq)) continue;
		const uint64_t esz = e->tiling.size ? e->tiling.size : 1;
		if (e->base < hi && lo < e->base + esz && !(g.env_layer_inc && LincKeepsRange(e, lo, hi))) return true;
	}
	return false;
}

static int BatchConflictMask(uint64_t lo, uint64_t size);
typedef struct {
	uint64_t lo, hi;
	uint8_t  mask;
} BatchConflictRange;
static BatchConflictRange g_bcr_tgt[BATCH_TGT_MAX * 2];
static BatchConflictRange g_bcr_map[MAP_CACHE_MAX * 2];
static BatchConflictRange g_bcr_img[IMG_CACHE_MAX * 2];
static int g_nbcr_tgt, g_nbcr_map, g_nbcr_img;
static uint32_t g_bcr_tgt_built, g_bcr_map_built, g_bcr_img_built;
// Entries of the lists that are in the sorted ranges, and the list generation (g_bcr_gen) they belong to.
static int      g_bcr_tgt_n, g_bcr_map_n, g_bcr_img_n;
static uint32_t g_bcr_tgt_gen, g_bcr_map_gen, g_bcr_img_gen;
#define BCR_TAIL 24
LO_SORT(BcrSort, g_bcr_tgt[0])
static int BatchBcrMerge(BatchConflictRange* r, int n) {
	BcrSort(r, n);
	int m = 0;
	for (int i = 0; i < n; i++) {
		if (m && r[i].lo <= r[m - 1].hi) {
			if (r[i].hi > r[m - 1].hi) r[m - 1].hi = r[i].hi;
			r[m - 1].mask |= r[i].mask;
		} else {
			r[m++] = r[i];
		}
	}
	return m;
}
// ADD more ranges join the N merged ones of R: only they are sorted. The lists only grow within a batch.
static int BcrGrow(BatchConflictRange* r, int n, BatchConflictRange* add, int k) {
	static BatchConflictRange was[(IMG_CACHE_MAX > MAP_CACHE_MAX ? IMG_CACHE_MAX : MAP_CACHE_MAX) * 2 + BATCH_TGT_MAX * 2];
	BcrSort(add, k);
	int from = 0; // what lies below the first new one stays
	for (int l = 0, h = n; l < h;) {
		const int q = (l + h) >> 1;
		if (r[q].hi < add[0].lo) l = q + 1, from = l;
		else h = q;
	}
	const int nw = n - from;
	memcpy(was, r + from, (size_t)nw * sizeof(*r));
	int m = from;
	for (int i = 0, j = 0; i < nw || j < k;) {
		const BatchConflictRange x = j == k || (i < nw && was[i].lo <= add[j].lo) ? was[i++] : add[j++];
		if (m > from && x.lo <= r[m - 1].hi) {
			if (x.hi > r[m - 1].hi) r[m - 1].hi = x.hi;
			r[m - 1].mask |= x.mask;
		} else r[m++] = x;
	}
	return m;
}
static void BatchTgtEnsure(void) {
	if (g_bcr_tgt_built == g.batch.conflict_ver_tgt) return;
	if (g_bcr_tgt_gen == g_bcr_gen && g.batch.ntgt - g_bcr_tgt_n <= BCR_TAIL) return;
	BatchConflictRange* r = g_bcr_tgt;
	int n = 0;
	if (g_bcr_tgt_gen == g_bcr_gen && g.batch.ntgt - g_bcr_tgt_n <= 64) {
		BatchConflictRange add[64];
		for (int i = g_bcr_tgt_n; i < g.batch.ntgt; i++) add[n++] = (BatchConflictRange){g.batch.tgt_lo[i], g.batch.tgt_hi[i], 1};
		g_nbcr_tgt = BcrGrow(r, g_nbcr_tgt, add, n);
	} else {
	for (int i = 0; i < g.batch.ntgt; i++) r[n++] = (BatchConflictRange){g.batch.tgt_lo[i], g.batch.tgt_hi[i], 1};
	for (int i = 0; g_prev.on && i < g_prev.ntgt; i++) r[n++] = (BatchConflictRange){g_prev.tgt_lo[i], g_prev.tgt_hi[i], 1};
	g_nbcr_tgt = BatchBcrMerge(r, n);
	}
	g_bcr_tgt_gen = g_bcr_gen, g_bcr_tgt_n = g.batch.ntgt;
	g_bcr_tgt_built = g.batch.conflict_ver_tgt;
	g_nbcr = g_nbcr_tgt;
	g_bcr_built = g_bcr_tgt_built;
}
static void BatchMapEnsure(void) {
	if (g_bcr_map_built == g.batch.conflict_ver_map) return;
	if (g_bcr_map_gen == g_bcr_gen && g.batch.npend_map - g_bcr_map_n <= BCR_TAIL) return;
	BatchConflictRange* r = g_bcr_map;
	int n = 0;
	if (g_bcr_map_gen == g_bcr_gen && g.batch.npend_map - g_bcr_map_n <= 64) {
		BatchConflictRange add[64];
		for (int i = g_bcr_map_n; i < g.batch.npend_map; i++) {
			const NMapCache* mc = &g.map_cache[g.batch.pend_map[i]];
			add[n++] = (BatchConflictRange){mc->lo, mc->lo + mc->size < mc->lo ? ~(uint64_t)0 : mc->lo + mc->size, 2};
		}
		g_nbcr_map = BcrGrow(r, g_nbcr_map, add, n);
		g_bcr_map_n = g.batch.npend_map, g_bcr_map_built = g.batch.conflict_ver_map;
		return;
	}
	g_bcr_map_gen = g_bcr_gen, g_bcr_map_n = g.batch.npend_map;
	const int nold = g_prev.on ? g_prev.npend_map : 0;
	for (int i = 0; i < g.batch.npend_map + nold; i++) {
		const NMapCache* mc = &g.map_cache[i < nold ? g_prev.pend_map[i] : g.batch.pend_map[i - nold]];
		if (i < nold && mc->batch_seq != g_prev.seq) continue; // in the newer list too
		const uint64_t hi = mc->lo + mc->size < mc->lo ? ~(uint64_t)0 : mc->lo + mc->size;
		r[n++] = (BatchConflictRange){mc->lo, hi, 2};
	}
	g_nbcr_map = BatchBcrMerge(r, n);
	g_bcr_map_built = g.batch.conflict_ver_map;
}
static void BatchImgEnsure(void) {
	if (g_bcr_img_built == g.batch.conflict_ver_img) return;
	if (g_bcr_img_gen == g_bcr_gen && g.batch.npend_img - g_bcr_img_n <= BCR_TAIL) return;
	BatchConflictRange* r = g_bcr_img;
	int n = 0;
	if (g_bcr_img_gen == g_bcr_gen && g.batch.npend_img - g_bcr_img_n <= 64) {
		BatchConflictRange add[64];
		for (int i = g_bcr_img_n; i < g.batch.npend_img; i++) {
			const NImgCache* e = &g.img_cache[g.batch.pend_img[i]];
			const uint64_t   hi = e->base + (e->tiling.size ? e->tiling.size : 1);
			add[n++] = (BatchConflictRange){e->base, hi < e->base ? ~(uint64_t)0 : hi, 4};
		}
		g_nbcr_img = BcrGrow(r, g_nbcr_img, add, n);
		g_bcr_img_n = g.batch.npend_img, g_bcr_img_built = g.batch.conflict_ver_img;
		return;
	}
	g_bcr_img_gen = g_bcr_gen, g_bcr_img_n = g.batch.npend_img;
	const int nold = g_prev.on ? g_prev.npend_img : 0;
	for (int i = 0; i < g.batch.npend_img + nold; i++) {
		const NImgCache* e = &g.img_cache[i < nold ? g_prev.pend_img[i] : g.batch.pend_img[i - nold]];
		if (i < nold && e->batch_seq != g_prev.seq) continue; // in the newer list too
		const uint64_t esz = e->tiling.size ? e->tiling.size : 1;
		const uint64_t hi = e->base + esz < e->base ? ~(uint64_t)0 : e->base + esz;
		r[n++] = (BatchConflictRange){e->base, hi, 4};
	}
	g_nbcr_img = BatchBcrMerge(r, n);
	g_bcr_img_built = g.batch.conflict_ver_img;
}
static inline int BcrMaskRange(const BatchConflictRange* r, int n, uint64_t lo, uint64_t size) {
	if (!n) return 0;
	const uint64_t hi = lo + size < lo ? ~(uint64_t)0 : lo + size;
	int l = 0, m = n;
	while (l < m) {
		const int q = (l + m) >> 1;
		if (r[q].hi <= lo) l = q + 1;
		else m = q;
	}
	if (l < n && r[l].lo < hi) return r[l].mask;
	return 0;
}
static bool TgtTailHit(uint64_t lo, uint64_t hi) {
	for (int i = g_bcr_tgt_n; i < g.batch.ntgt; i++)
		if (lo < g.batch.tgt_hi[i] && g.batch.tgt_lo[i] < hi) return true;
	return false;
}
static bool BatchOverlapsPending(uint64_t lo, uint64_t size) {
	if (!g.batch.ndraws || !lo || !size) return false;
	BatchTgtEnsure();
	return (BcrMaskRange(g_bcr_tgt, g_nbcr_tgt, lo, size) & 1) || TgtTailHit(lo, lo + size < lo ? ~0ull : lo + size);
}

static void BatchAddBoCat(uint32_t h, int cat) {
	if (!h) return;
	if (h & DM_MULTI) {
		for (uint32_t k = 0; k < g_dmm[h & ~DM_MULTI].n; k++) BatchAddBoCat(g_dmm[h & ~DM_MULTI].h[k], cat);
		return;
	}
	uint32_t i = (h * 2654435761u) & (BO_HASH_SIZE - 1);
	while (g.batch.bo_hash[i]) {
		if (g.batch.bo_hash[i] == h) return;
		i = (i + 1) & (BO_HASH_SIZE - 1);
	}
	if (g.batch.nbo < BO_LIST_MAX) {
		g.batch.bo_hash[i] = h;
		g.batch.bo[g.batch.nbo++] = h;
		if (cat >= 0 && cat < 8) g.batch.bo_cat[cat]++;
	}
}

// The same picture is used by hundreds of draws of a batch, and each would look its memory up in the batch's table: an address all over 64 KB.
// AT remembers beside the entry itself which memory went into which batch, so nothing has to be told when the entry gets other memory.
static inline void BatchAddOnce(uint64_t* at, uint32_t h, int cat) {
	const uint64_t k = (uint64_t)(uint32_t)g.batch.seq << 32 | h;
	if (*at == k && !(h & DM_MULTI)) return;
	const uint32_t n = g.batch.nbo;
	BatchAddBoCat(h, cat);
	*at = n < BO_LIST_MAX ? k : 0;
}

static int BatchConflictMask(uint64_t lo, uint64_t size) {
	if (!g.batch.ndraws || !lo || !size) return 0;
	BatchTgtEnsure();
	BatchMapEnsure();
	BatchImgEnsure();
	int m = BcrMaskRange(g_bcr_tgt, g_nbcr_tgt, lo, size);
	m |= BcrMaskRange(g_bcr_map, g_nbcr_map, lo, size);
	m |= BcrMaskRange(g_bcr_img, g_nbcr_img, lo, size);
	const uint64_t hi = lo + size < lo ? ~0ull : lo + size;
	if (!(m & 1) && TgtTailHit(lo, hi)) m |= 1;
	for (int i = g_bcr_map_n; i < g.batch.npend_map && !(m & 2); i++) {
		const NMapCache* mc = &g.map_cache[g.batch.pend_map[i]];
		if (lo < mc->lo + mc->size && mc->lo < hi) m |= 2;
	}
	for (int i = 0; i < g.batch.nview && !(m & 2); i++)
		if (lo < g.batch.view_hi[i] && g.batch.view_lo[i] < hi) m |= 2;
	for (int i = 0; g_prev.on && i < g_prev.nview && !(m & 2); i++)
		if (lo < g_prev.view_hi[i] && g_prev.view_lo[i] < hi) m |= 2;
	for (int i = g_bcr_img_n; i < g.batch.npend_img && !(m & 4); i++) {
		const NImgCache* e = &g.img_cache[g.batch.pend_img[i]];
		if (lo < e->base + (e->tiling.size ? e->tiling.size : 1) && e->base < hi) m |= 4;
	}
	return m;
}

static bool BatchConflictsGuestWrite(uint64_t lo, uint64_t size) { return BatchConflictMask(lo, size) != 0; }

static void UniAddBos(void) {
	for (int i = 0; i < UNI_BO_MAX; i++)
		if (g_uni_bo[i].bo.handle && g_uni_bo[i].frame == g_frame_no) BatchAddBoCat(g_uni_bo[i].bo.handle, 3);
	for (int i = 0; g_comp_used == g.target_gen && i < g_ncomp_dr; i++)
		if (g_comp[g_comp_dr[i]].use == g.target_gen) BatchAddBoCat(g_comp[g_comp_dr[i]].bo.handle, 3);
}
static bool BatchNoteTarget(uint64_t base, uint64_t size) {
	if (g_nuni && base && size && base + size > base) UniWritten(base, base + size);
	if (!base || !size) return true;
	RTRACE(base, size, "op %llu pending %#llx+%#llx by %p\n", (unsigned long long)g_op_seq, (unsigned long long)base, (unsigned long long)size, __builtin_return_address(0));
	const uint64_t hi = base + size < base ? ~(uint64_t)0 : base + size;
	static uint16_t at[8192]; // where a range was put; what is found there is held against it
	const uint32_t  h = (uint32_t)((base ^ hi << 17) * 0x9e3779b185ebca87ull >> 51);
	for (uint32_t k = 0; k < 4; k++) {
		const uint32_t i = at[h ^ k];
		if (i < (uint32_t)g.batch.ntgt && g.batch.tgt_lo[i] == base && g.batch.tgt_hi[i] == hi) return true;
	}
	if (g.batch.ntgt >= BATCH_TGT_MAX) return false;
	uint32_t to = h;
	for (uint32_t k = 0; k < 4; k++)
		if (at[h ^ k] >= (uint32_t)g.batch.ntgt) {
			to = h ^ k;
			break;
		}
	at[to] = (uint16_t)g.batch.ntgt;
	g.batch.tgt_lo[g.batch.ntgt] = base;
	g.batch.tgt_hi[g.batch.ntgt] = hi;
	g.batch.ntgt++;
	g.batch.conflict_ver_tgt++;
	return true;
}

// What queued work writes into the game's memory as plain bytes, with a number for each write: a picture made of these bytes
// (CompImage) is as new as the last write under it.
#define GW_MAX 1024
static struct { uint64_t lo, hi, gen, seq, frame; } g_gw[GW_MAX];
static uint32_t g_gw_at;
static uint64_t g_gw_lost; // the batch of the newest write the ring forgot
static void GWrite(uint64_t base, uint64_t size) {
	if (!base || !size) return;
	RNOTE(base, size);
	RTRACE(base, size, "op %llu gwrite %#llx+%#llx by %p\n", (unsigned long long)g_op_seq, (unsigned long long)base, (unsigned long long)size, __builtin_return_address(0));
	uint32_t i = g_gw_at++ % GW_MAX;
	if (g_gw[i].seq > g_gw_lost) g_gw_lost = g_gw[i].seq;
	g_gw[i].lo = base, g_gw[i].hi = base + size, g_gw[i].gen = ++g.content_gen, g_gw[i].seq = g.batch.seq, g_gw[i].frame = g_frame_no;
}
// The newest write under the range that may still be in flight; 0: none, ~0: not known.
static uint64_t GWritten(uint64_t base, uint64_t size) {
	if (!g.batch.ndraws) return 0;
	for (uint32_t k = 1; k <= GW_MAX && k <= g_gw_at; k++) {
		const uint32_t i = (g_gw_at - k) % GW_MAX;
		if (!IN_BATCH(g_gw[i].seq)) return 0;
		if (g_gw[i].lo < base + size && base < g_gw[i].hi) return g_gw[i].gen;
	}
	return IN_BATCH(g_gw_lost) ? ~0ull : 0;
}

// The newest write by the GPU under the range in this frame or the two before, done or not; 0: none known.
// The same pictures are asked about hundreds of times a frame: each remembers how far it has looked, and only the writes
// since then are gone through.
static uint64_t GWroteLately(uint64_t base, uint64_t size) {
	static struct { uint64_t base, size, gen, frame; uint32_t at; } memo[1024];
	__typeof__(memo[0])* const m = &memo[((base >> 8) * 0x9e3779b185ebca87ull ^ size * 0xbf58476d1ce4e5b9ull) >> 54];
	if (m->base != base || m->size != size || g_gw_at - m->at > GW_MAX)
		m->base = base, m->size = size, m->gen = m->frame = 0, m->at = g_gw_at - (g_gw_at < GW_MAX ? g_gw_at : GW_MAX);
	for (uint32_t k = g_gw_at; k != m->at; k--) {
		const uint32_t i = (k - 1) % GW_MAX;
		if (g_gw[i].frame + 2 < g_frame_no) break;
		if (g_gw[i].lo < base + size && base < g_gw[i].hi) {
			m->gen = g_gw[i].gen, m->frame = g_gw[i].frame;
			break;
		}
	}
	m->at = g_gw_at;
	return m->gen && m->frame + 2 >= g_frame_no ? m->gen : 0;
}

static void BatchReset(void) {
	const int end = g.batch.dyn_end > g.ndyn ? g.ndyn : g.batch.dyn_end;
	for (int i = 0; i < end; i++) ReleaseShadow(&g.dyn[i]);
	const int keep = g.ndyn - end;
	for (int i = 0; i < keep; i++) g.dyn[i] = g.dyn[end + i];
	g.ndyn = keep;
	g.batch.dyn_end = 0;
	g.batch.seq++;
	if (!g.batch.seq) g.batch.seq = 1;
	g.batch.ndraws = 0;
	g.batch.nbo = 0;
	memset(g.batch.bo_cat, 0, sizeof(g.batch.bo_cat));
	g.batch.ib_bytes = 0;
	g_kick_off = 0;
	g_kick_draws = g_kick_last = 0;
	g_prog = 0;
	g.batch.ntgt = 0;
	g.batch.npend_map = 0;
	g.batch.nview = 0;
	g.batch.npend_img = 0;
	g.batch.conflict_ver_tgt++;
	g.batch.conflict_ver_map++;
	g.batch.conflict_ver_img++;
	g_bcr_gen++;
	memset(g.batch.bo_hash, 0, sizeof(g.batch.bo_hash));
	memset(g.batch.slot_used, 0, sizeof(g.batch.slot_used));
}

static bool BatchHasBo(uint32_t h) {
	if (!h || !g.batch.ndraws) return false;
	if (h & DM_MULTI) {
		for (uint32_t k = 0; k < g_dmm[h & ~DM_MULTI].n; k++)
			if (BatchHasBo(g_dmm[h & ~DM_MULTI].h[k])) return true;
		return false;
	}
	uint32_t i = (h * 2654435761u) & (BO_HASH_SIZE - 1);
	while (g.batch.bo_hash[i]) {
		if (g.batch.bo_hash[i] == h) return true;
		i = (i + 1) & (BO_HASH_SIZE - 1);
	}
	for (i = (h * 2654435761u) & (BO_HASH_SIZE - 1); g_prev.on && g_prev.bo_hash[i]; i = (i + 1) & (BO_HASH_SIZE - 1))
		if (g_prev.bo_hash[i] == h) return true;
	return false;
}

// Work shared by every way a batch ends once the GPU has finished it: per-slot fences, retired BOs, cached views
// over the batch targets, the batch's own dynamic shadows (async path only) and the batch state itself.
static int BatchFinalize(char* err, size_t errlen) {
	if (!LaneWait()) {
		SetErr(err, errlen, "the compute ring stands at %u of %u", g_lane.seen, g_lane.n);
		g.poisoned = true;
		return -1;
	}
	for (int i = 0; i < g.batch.ndraws; i++) {
		const uint32_t slot = g.batch.draw[i].slot;
		const uint32_t fv =
		    *(volatile uint32_t*)(g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE);
		if (fv != 1) {
			SetErr(err, errlen, "batch GPU fence for slot %u draw %d is %u, expected 1", slot, i, fv);
			g.poisoned = true;
			return -1;
		}
	}
	g_free_idle = true;
	ReleaseRetired();
	const double t_drop0 = NowUs();
	g_uni_keep = true;
	for (int i = 0; i < g.batch.ntgt; i++)
		CacheDropViewsRangeEx(g.batch.tgt_lo[i], g.batch.tgt_hi[i] - g.batch.tgt_lo[i], g.env_layer_inc, __LINE__);
	if (g_prev.on) {
		for (int i = 0; i < g_prev.ntgt; i++)
			CacheDropViewsRangeEx(g_prev.tgt_lo[i], g_prev.tgt_hi[i] - g_prev.tgt_lo[i], g.env_layer_inc, __LINE__);
		for (int i = 0; i < g_prev.ndyn; i++) ReleaseShadow(&g_prev.dyn[i]);
		g_prev.on = false;
		g_prev.ndraws = 0;
	}
	g_uni_keep = false;
	g.st.draw_drop_us += (uint64_t)(NowUs() - t_drop0);
	// Dynamic shadows parked by the async submit: the GPU is done with them now. (BatchReset below only touches
	// g.dyn[0..dyn_end), which is empty for an async batch.)
	for (int i = 0; i < g_pb.ndyn; i++) ReleaseShadow(&g_pb.dyn[i]);
	g_pb.ndyn = 0;
	BatchReset();
	g_free_idle = false;
	return 0;
}

// Wait for an async-submitted draw batch (see FlushBatchCore) and finalize it. Called whenever something needs
// the batch finished: any FlushBatch, the compute that was ordered after it, error exits of that compute.
// Idempotent; a failed wait poisons the context and leaves the batch state alone, like a failed sync flush.
// `line` > 0 marks a guard wait forced while the compute was still being prepared (counted per site).
static bool SpinEnabled(void) {
	if (g_spin_wait_us < 0) {
		const char* e = getenv("BCPS_NATIVE_SPIN_WAIT_US");
		g_spin_wait_us = e && *e ? strtoll(e, NULL, 10) : 0;
		if (g_spin_wait_us < 0) g_spin_wait_us = 0;
		if (g_spin_wait_us > 1000000) g_spin_wait_us = 1000000;
	}
	return g_spin_wait_us > 0;
}

// Append the batch-end fence (see g_spin_wait_us). Returns the sequence number it writes, 0 when not used.
static uint32_t AppendBatchTailFence(void) {
	if (!SpinEnabled()) return 0;
	if (g.batch.ib_bytes + 32 > g.ib.size || (g.batch.ib_bytes & 31) || !g.slots.cpu) return 0;
	const uint64_t va = g.slots.va + SPIN_FENCE_OFF;
	if (va < g.slots.va || va + 4 > g.slots.va + g.slots.size) return 0;
	uint32_t seq = ++g_spin_seq;
	if (!seq) seq = ++g_spin_seq;
	const uint32_t pk[8] = {
	    0xC0064900u,                    // PKT3 RELEASE_MEM, 7 body dwords
	    (1u << 22) | (1u << 21) | (1u << 13) | (1u << 12) | (3u << 25) | (5u << 8) | 0x14u,
	    // GCR_SEQ | GL2_WB | GLM_INV | GLM_WB | CACHE_POLICY(3), EVENT_INDEX 5, CACHE_FLUSH_AND_INV_TS (= kernel fence)
	    0x23000000u,                    // DATA_SEL 1 (32-bit), INT_SEL 3 (after write confirm, no interrupt)
	    (uint32_t)va, (uint32_t)(va >> 32), seq, 0, 0};
	memcpy((uint8_t*)g.ib.cpu + g.batch.ib_bytes, pk, sizeof(pk));
	FlushCpu((uint8_t*)g.ib.cpu + g.batch.ib_bytes, sizeof(pk));
	g.batch.ib_bytes += sizeof(pk);
	return seq;
}

// Spin for the batch-end fence; true if the GPU reached it within g_spin_wait_us.
static bool SpinBatchFence(uint32_t seq) {
	if (!seq) return false;
	volatile const uint32_t* fp = (volatile const uint32_t*)(g.slots.cpu + SPIN_FENCE_OFF);
	const double t0 = NowUs();
	while ((int32_t)(*fp - seq) < 0) {
		if (NowUs() - t0 > (double)g_spin_wait_us) {
			g_spin_miss++;
			return false;
		}
		BcpsRest(1);
	}
	__atomic_thread_fence(__ATOMIC_ACQUIRE);
	g_spin_hits++;
	return true;
}

static int PendingBatchWaitAt(int line, char* err, size_t errlen) {
	if (!g_pb.pending) return 0;
	g_pb.pending = false;
	if (line > 0) {
		g_naw++;
		int si = 0;
		for (; si < g_nawsite; si++)
			if (g_awsite[si].line == line) break;
		if (si == g_nawsite && g_nawsite < AW_SITES) g_awsite[g_nawsite++].line = line;
		if (si < g_nawsite) g_awsite[si].n++;
	}
	union drm_amdgpu_wait_cs wc = {0};
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	int wr = 0;
	if (SpinBatchFence(g_pb.tail_seq))
		memset(&wc, 0, sizeof(wc)); // wait_cs is a union: out.status would read back in.handle
	else
		wr = WaitCs(&wc, g_pb.handle, AMDGPU_HW_IP_GFX);
	clock_gettime(CLOCK_MONOTONIC, &t1);
	const int64_t state = ContextState();
	const uint64_t wait_us = (uint64_t)((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3);
	g.st.wait_us += wait_us;
	if (g_pb.dbg_i >= 0) g_bdbg[g_pb.dbg_i].wait_us += wait_us;
	if (g.env_draw_timing) g.dt.wait_us_sum += wait_us;
	if (wr || wc.out.status || state != 0) {
		SetErr(err, errlen,
		       "async batch GPU job (%d draws, %" PRIu64 " IB bytes) did not finish in %.1f s (wait %d, status %" PRIu64 ", context state %#" PRIx64 ")",
		       g.batch.ndraws, g.batch.ib_bytes, (double)wait_us / 1e6, wr, (uint64_t)wc.out.status, (uint64_t)state);
		g.poisoned = true;
		return -1;
	}
	return BatchFinalize(err, errlen);
}

// Submit the not yet submitted part of the batch IB, [g_kick_off, ib_bytes), with the BO list collected so far.
static bool g_hz_any; // a target with HTILE of our own was used
static void HzMetaOut(void);
static uint32_t HeldWritten(void);
static int SubmitBatchSegment(uint64_t* handle) {
	TexWait();
	if (g_hz_any) HzMetaOut(); // none of it stays in the GPU's own cache
	_mm_sfence();
	SubmitJob local, *j = SubmitThreadOn() ? SubmitReserve() : &local;
	j->nbo = 0, j->ring = AMDGPU_HW_IP_GFX, j->held = HeldWritten();
	j->va = g.ib.va + g_kick_off;
	j->bytes = (uint32_t)(g.batch.ib_bytes - g_kick_off);
	for (uint32_t i = 0; i < g.batch.nbo; i++)
		if (!BoLocal(g.batch.bo[i])) j->bo[j->nbo++] = (struct drm_amdgpu_bo_list_entry){g.batch.bo[i], 0};
	if (j == &local) return SubmitRun(j, handle);
	SubmitPublish();
	return 0;
}

// The CS ioctl walks the whole buffer list and costs ~50 us; with about 100 of them a frame they get their own thread
// (BCPS_NATIVE_SUBMIT_THREAD=1). Segments go out in order; whoever needs the fence handle calls SubmitSync first.
static struct { double t0, t1; uint64_t va; uint32_t bytes, nbo, user; } g_gtl_c[1024]; // the submissions of a GPU timeline
static int  g_gtl_ncs;
static bool g_gtl_cs;
// The screen reads the game's own picture, for some milliseconds when an upscaler is at work. The game may go on meanwhile (it has
// its label, VideoOutDriver::BcpsRelease): only a submission that writes to that very buffer waits until the screen is done with it.
// ~/ab/d/off 1000: the game waits.
static struct { uint64_t uid, gen; uint32_t handle; } g_shown_bo[16]; // the display pictures of late, native thread writes
static uint32_t g_held; // the buffer the screen reads, 0: none
static struct { uint32_t held, met, late; double us; } g_held_st;
static void ShownBo(const NBo* bo, uint64_t gen) { // GEN: the content_gen of the picture that is shown, 0: a copy of ours
	static uint32_t at;
	for (int i = 0; i < 16; i++)
		if (__atomic_load_n(&g_shown_bo[i].uid, __ATOMIC_RELAXED) == bo->uid) {
			g_shown_bo[i].gen = gen;
			return;
		}
	const uint32_t i = at++ & 15;
	__atomic_store_n(&g_shown_bo[i].uid, 0, __ATOMIC_SEQ_CST);
	g_shown_bo[i].gen = gen;
	__atomic_store_n(&g_shown_bo[i].handle, bo->handle, __ATOMIC_SEQ_CST);
	__atomic_store_n(&g_shown_bo[i].uid, bo->uid, __ATOMIC_SEQ_CST);
}
int bcps_native_hold(uint64_t uid) { // any thread; 0: the picture is no longer read
	uint32_t h = 0;
	if (uid && bcps_native_live() & 0x1000) return -1;
	for (int i = 0; uid && i < 16; i++)
		if (__atomic_load_n(&g_shown_bo[i].uid, __ATOMIC_SEQ_CST) == uid) {
			h = __atomic_load_n(&g_shown_bo[i].handle, __ATOMIC_SEQ_CST);
			if (__atomic_load_n(&g_shown_bo[i].uid, __ATOMIC_SEQ_CST) != uid) h = 0;
		}
	if (uid && (!h || h & DM_MULTI || BoLocal(h))) return -1;
	__atomic_store_n(&g_held, h, __ATOMIC_SEQ_CST);
	if (h) g_held_st.held++;
	return 0;
}
// The picture that the submission made now writes to while the screen reads it, 0: none. The list of buffers is that of the whole
// batch, which may be older than the picture: what has been drawn into it since it was shown decides.
static uint32_t HeldWritten(void) {
	const uint32_t h = __atomic_load_n(&g_held, __ATOMIC_SEQ_CST);
	if (!h || !BatchHasBo(h)) return 0;
	for (int i = 0; i < TARGET_MAX; i++) {
		const NTarget* t = &g.targets[i];
		if (!t->on || t->bo.handle != h) continue;
		for (int k = 0; k < 16; k++)
			if (g_shown_bo[k].uid == t->bo.uid && g_shown_bo[k].gen == t->content_gen) return 0;
		return h;
	}
	return h;
}
static void HeldWait(const SubmitJob* j) {
	const uint32_t h = j->held;
	if (!h) return;
	const double t0 = NowUs();
	while (__atomic_load_n(&g_held, __ATOMIC_SEQ_CST) == h) {
		if (NowUs() - t0 > 100e3) { // the screen has died: a torn picture is the smaller evil
			g_held_st.late++;
			break;
		}
		BcpsRest(20);
	}
	g_held_st.met++, g_held_st.us += NowUs() - t0;
	static int say = -1; // BCPS_WAIT_SAY=1
	if (say < 0) say = getenv("BCPS_WAIT_SAY") != NULL;
	if (say && !(g_held_st.met % 60)) fprintf(stderr, "NATIVE-HELD %u pictures given away while on the way to the screen, %u submissions waited %.2f ms each, %u in vain\n", g_held_st.held, g_held_st.met, g_held_st.us / g_held_st.met / 1e3, g_held_st.late);
}
static int SubmitRun(SubmitJob* j, uint64_t* handle) {
	HeldWait(j);
	(void)UserSubst(j->bo, &j->nbo, BO_LIST_MAX);
	struct drm_amdgpu_bo_list_in list = {0};
	list.operation = ~0u;
	list.list_handle = ~0u;
	list.bo_number = j->nbo;
	list.bo_info_size = sizeof(j->bo[0]);
	list.bo_info_ptr = (uintptr_t)j->bo;
	struct drm_amdgpu_cs_chunk_ib ibc = {0};
	ibc.va_start = j->va;
	ibc.ib_bytes = j->bytes;
	ibc.ip_type = j->ring;
	struct drm_amdgpu_cs_chunk chunks[2] = {
		{AMDGPU_CHUNK_ID_IB, sizeof(ibc) / 4, (uintptr_t)&ibc},
		{AMDGPU_CHUNK_ID_BO_HANDLES, sizeof(list) / 4, (uintptr_t)&list},
	};
	uint64_t chunk_ptrs[2] = {(uintptr_t)&chunks[0], (uintptr_t)&chunks[1]};
	union drm_amdgpu_cs cs = {0};
	cs.in.ctx_id = g.ctx;
	cs.in.num_chunks = 2;
	cs.in.chunks = (uintptr_t)chunk_ptrs;
	int rc, again = 0;
	const double t0 = NowUs();
	rc = SubmitCs(&cs, &again);
	for (int k = 0; (rc == -EFAULT || rc == -EPERM) && k < 8 && UserRepair(j->bo, j->nbo); k++) {
		(void)UserSubst(j->bo, &j->nbo, BO_LIST_MAX);
		list.bo_number = j->nbo;
		rc = SubmitCs(&cs, NULL);
	}
	static int told;
	if (NowUs() - t0 > 20e3 && told < 100)
		told++, fprintf(stderr, "NATIVE-SUBMIT slow: %.1f ms for ring %u, %u buffers, refused for now %d times, answer %d\n", (NowUs() - t0) / 1e3, j->ring, j->nbo, again, rc);
	if (g_gtl_cs && g_gtl_ncs < 1024) {
		uint32_t user = 0;
		for (uint32_t i = 0; i < j->nbo; i++) user += j->bo[i].bo_handle < 1 << 16 && g_um[j->bo[i].bo_handle].on;
		g_gtl_c[g_gtl_ncs].t0 = t0, g_gtl_c[g_gtl_ncs].t1 = NowUs(), g_gtl_c[g_gtl_ncs].va = j->va, g_gtl_c[g_gtl_ncs].bytes = j->bytes;
		g_gtl_c[g_gtl_ncs].nbo = j->nbo, g_gtl_c[g_gtl_ncs].user = user, g_gtl_ncs++;
	}
	if (!rc && j->ring == AMDGPU_HW_IP_GFX) *handle = cs.out.handle;
	return rc;
}
static void SubmitFutex(uint32_t* a, int op, uint32_t v) { syscall(SYS_futex, a, op, v, NULL, NULL, 0); }
static void* SubmitMain(void* arg) {
	(void)arg;
	pthread_setname_np(pthread_self(), "BCPS:Submit");
	for (uint64_t n = 0;;) {
		if (__atomic_load_n(&g_sub.queued, __ATOMIC_SEQ_CST) == n) {
			const double t0 = NowUs();
			BCPS_WAIT_WHILE(&g_sub.queued, __atomic_load_n(&g_sub.queued, __ATOMIC_SEQ_CST) == n && NowUs() - t0 < 100)
			while (__atomic_load_n(&g_sub.queued, __ATOMIC_SEQ_CST) == n) {
				const uint32_t w = __atomic_load_n(&g_sub.wake, __ATOMIC_SEQ_CST);
				__atomic_store_n(&g_sub.sleeps, 1, __ATOMIC_SEQ_CST);
				if (__atomic_load_n(&g_sub.queued, __ATOMIC_SEQ_CST) == n) SubmitFutex(&g_sub.wake, FUTEX_WAIT_PRIVATE, w);
				__atomic_store_n(&g_sub.sleeps, 0, __ATOMIC_SEQ_CST);
			}
		}
		SubmitJob* j = &g_sub.job[n % SUBMIT_JOBS];
		if (!j->bytes) return NULL; // stop
		if (!g_sub.rc) {
			const int rc = SubmitRun(j, &g_sub.handle);
			if (rc) g_sub.rc = rc;
		}
		__atomic_store_n(&g_sub.done, ++n, __ATOMIC_SEQ_CST);
	}
}
static bool SubmitThreadOn(void) {
	static int on = -1;
	if (on < 0) {
		const char* e = getenv("BCPS_NATIVE_SUBMIT_THREAD");
		on = e && *e == '1';
	}
	if (on == 1 && !g_sub.running) {
		memset(&g_sub, 0, sizeof(g_sub));
		if (pthread_create(&g_sub.thread, NULL, SubmitMain, NULL)) on = 0;
		else g_sub.running = true;
	}
	return on == 1;
}
static SubmitJob* SubmitReserve(void) {
	SLOW_SCOPE("submit-full", 0);
	BCPS_WAIT_WHILE(&g_sub.done, g_sub.queued - __atomic_load_n(&g_sub.done, __ATOMIC_SEQ_CST) >= SUBMIT_JOBS)
	return &g_sub.job[g_sub.queued % SUBMIT_JOBS];
}
static void SubmitPublish(void) {
	__atomic_store_n(&g_sub.queued, g_sub.queued + 1, __ATOMIC_SEQ_CST);
	if (__atomic_load_n(&g_sub.sleeps, __ATOMIC_SEQ_CST)) {
		__atomic_add_fetch(&g_sub.wake, 1, __ATOMIC_SEQ_CST);
		SubmitFutex(&g_sub.wake, FUTEX_WAKE_PRIVATE, 1);
	}
}
// All segments handed to the kernel: the last one's fence, or the first error.
static int SubmitSync(uint64_t* handle) {
	if (!g_sub.running) return 0;
	BCPS_WAIT_WHILE(&g_sub.done, __atomic_load_n(&g_sub.done, __ATOMIC_SEQ_CST) != g_sub.queued)
	if (g_sub.rc) return g_sub.rc;
	if (g_sub.queued) *handle = g_sub.handle;
	return 0;
}
static void SubmitThreadStop(void) {
	if (!g_sub.running) return;
	SubmitReserve()->bytes = 0;
	SubmitPublish();
	pthread_join(g_sub.thread, NULL);
	g_sub.running = false;
}

// BCPS_NATIVE_STEP=N: for a game that is new to this layer. The first N times a pair of shaders (or a compute shader) comes,
// its job is written to BCPS_NATIVE_STEP_LOG, on the disk, before it is sent, goes alone and is waited for: when the GPU
// stops, and the board with it, the last line names what did it and FILE.ib holds its commands. Everything after that
// runs at full speed.
static int      g_step = -1, g_step_fd = -1, g_step_ibfd = -1;
static uint64_t g_step_key, g_step_n;
static char     g_step_text[1536];
static struct { uint64_t key; uint32_t n; } g_step_seen[8192];
static bool StepOn(void) {
	if (g_step >= 0) return g_step > 0;
	const char* e = getenv("BCPS_NATIVE_STEP");
	const char* f = getenv("BCPS_NATIVE_STEP_LOG");
	g_step = e && *e && f && *f ? atoi(e) : 0;
	if (g_step <= 0) return g_step = 0, false;
	char ib[512];
	snprintf(ib, sizeof(ib), "%s.ib", f);
	g_step_fd = open(f, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	g_step_ibfd = open(ib, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (g_step_fd < 0 || g_step_ibfd < 0) g_step = 0;
	return g_step > 0;
}
// True when this key still goes alone; counts it.
static bool StepTake(uint64_t key) {
	for (uint32_t i = 0; i < 8192; i++) {
		const uint32_t at = (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 51) + i & 8191u;
		if (g_step_seen[at].key && g_step_seen[at].key != key) continue;
		g_step_seen[at].key = key;
		return g_step_seen[at].n < (uint32_t)g_step && ++g_step_seen[at].n;
	}
	return false;
}
static bool StepNew(uint64_t key) {
	for (uint32_t i = 0; i < 8192; i++) {
		const uint32_t at = (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 51) + i & 8191u;
		if (!g_step_seen[at].key) return true;
		if (g_step_seen[at].key == key) return g_step_seen[at].n < (uint32_t)g_step;
	}
	return false;
}
static void StepLine(const char* how, const uint32_t* ib, size_t bytes) {
	char      line[1700];
	const int n = snprintf(line, sizeof(line), "%llu %s f%llu %zu B %s\n", (unsigned long long)++g_step_n, how,
	                       (unsigned long long)g_frame_no, bytes, g_step_text);
	if (write(g_step_fd, line, (size_t)n < sizeof(line) ? (size_t)n : sizeof(line) - 1) < 0) return;
	if (ib && bytes && pwrite(g_step_ibfd, ib, bytes, 0) == (ssize_t)bytes && !ftruncate(g_step_ibfd, (off_t)bytes)) fdatasync(g_step_ibfd);
	fdatasync(g_step_fd);
}
// The program and its table as they go to the GPU, beside the log: FILE.HASH.code and FILE.HASH.table. Files a stopped board
// left unsynced come back empty, so both are on the disk before the job is sent.
static void StepDump(uint64_t hash, const void* code, size_t code_bytes, const void* table, size_t table_bytes) {
	if (g_step <= 0 || !g_step_key || !StepNew(g_step_key)) return;
	for (int i = 0; i < 2; i++) {
		char path[600];
		snprintf(path, sizeof(path), "%s.%08x.%s", getenv("BCPS_NATIVE_STEP_LOG"), (uint32_t)hash, i ? "table" : "code");
		const int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
		if (fd < 0) return;
		if (write(fd, i ? table : code, i ? table_bytes : code_bytes) >= 0) fdatasync(fd);
		close(fd);
	}
}
// BCPS_NATIVE_SKIP_CS=HASH,HASH (low 32 bits): compute shaders that are not run, to look at what one of them does.
static bool SkipCs(uint64_t hash) {
	static int n = -1;
	static uint32_t h[16];
	if (n < 0) {
		n = 0;
		for (const char* e = getenv("BCPS_NATIVE_SKIP_CS"); e && *e && n < 16;) {
			char* end;
			h[n++] = (uint32_t)strtoul(e, &end, 16);
			e = *end == ',' ? end + 1 : NULL;
		}
	}
	for (int i = 0; i < n; i++)
		if (h[i] == (uint32_t)hash) return true;
	return false;
}
static int StepSend(char* err, size_t errlen) {
	StepLine("gfx", (const uint32_t*)((const uint8_t*)g.ib.cpu + g_kick_off), (size_t)(g.batch.ib_bytes - g_kick_off));
	int rc = SubmitBatchSegment(&g_kick_handle);
	if (!rc) rc = SubmitSync(&g_kick_handle);
	union drm_amdgpu_wait_cs wc = {0};
	if (!rc) {
		rc = WaitCs(&wc, g_kick_handle, AMDGPU_HW_IP_GFX);
		if (!rc && wc.out.status) rc = -ETIME;
	}
	if (rc) {
		StepLine("STUCK", NULL, 0);
		SetErr(err, errlen, "step: %s: %s", strerror(-rc), g_step_text);
		g.poisoned = true;
		return -1;
	}
	g_kick_off = g.batch.ib_bytes;
	g_kick_draws = g.batch.ndraws;
	g_kick_n++;
	return 0;
}
// Every address a finished descriptor table names against the pages the GPU has: a page fault stops this board for good, and
// no game may be able to do that. A buffer that runs out of the map ends where the map ends (reads behind it give zero, as
// on the console), one that starts outside is empty, an image outside is the null image: the object stays, and the board.
static uint64_t g_vm_cut[3];
static void VmSay(int what, int slot, uint64_t va, uint64_t size, uint64_t ok, const char* who, uint64_t a, uint64_t b) {
	const uint64_t n = ++g_vm_cut[what];
	if (n > 12 && n % 1000) return;
	fprintf(stderr, "NATIVE-VM %s slot %d: %#llx + %#llx, mapped %#llx: %s %016llx %016llx (%llu so far)\n", what == 0 ? "buffer" : what == 1 ? "image" : "index",
	        slot, (unsigned long long)va, (unsigned long long)size, (unsigned long long)ok, who, (unsigned long long)a, (unsigned long long)b, (unsigned long long)n);
}
static void VmBuf(uint8_t* table, int slot, const char* who, uint64_t a, uint64_t b) {
	uint32_t w[4];
	memcpy(w, table + P4G_BIND_AT(slot), 16);
	const uint64_t base = w[0] | (uint64_t)(w[1] & 0xffffu) << 32, stride = w[1] >> 16 & 0x3fff, size = stride ? w[2] * stride : w[2];
	if (!size || (base >= BCPS_NATIVE_TABLE_VA && base + size <= BCPS_NATIVE_TABLE_VA + 4096)) return;
	const uint64_t ok = VmPrefix(base, size);
	if (ok >= size) return;
	VmSay(0, slot, base, size, ok, who, a, b);
	w[2] = (uint32_t)(stride ? ok / stride : ok & ~3ull);
	memcpy(table + P4G_BIND_AT(slot), w, 16);
}
// The least a gfx10 image takes: its texels without any padding, of the finest level that can be read (formats we do not know:
// 256 bytes). A chain begins with its smallest levels, and those finer than MIN_LOD get no memory at all (GcnUseMinLod): counted
// from level 0 such a texture seemed to end outside and read as zero (16000 times in five minutes of Horizon).
static uint64_t ImgLeast(const uint32_t w[8]) {
	const uint32_t f = w[1] >> 20 & 0x1ff, type = w[3] >> 28;
	const uint32_t bpe = f < 1 ? 0 : f < 7 ? 1 : f < 20 ? 2 : f < 62 ? 4 : f < 72 ? 8 : f < 75 ? 12 : f < 78 ? 16 : 0;
	const uint32_t base = w[3] >> 12 & 15, lod = w[1] >> 16 & 15, last = w[3] >> 16 & 15;
	uint32_t lev = type >= 14 ? 0 : lod > base ? lod : base;
	if (lev > last && type < 14) lev = last;
	const uint64_t x = ((w[1] >> 30 | (w[2] & 0xfff) << 2) + 1) >> lev, y = ((w[2] >> 14 & 0x3fff) + 1) >> lev, z = (w[4] & 0x1fff) + 1;
	const uint64_t n = (x ? x : 1) * (y ? y : 1) * (type == 10 ? (z >> lev ? z >> lev : 1) : type > 10 && type != 14 ? z : 1) * bpe;
	return n > 256 ? n : 256;
}
static void VmImg(uint8_t* table, int slot, const char* who, uint64_t a, uint64_t b) {
	uint32_t w[8];
	memcpy(w, table + P4G_BIND_AT(slot), 32);
	const uint64_t va = ((uint64_t)w[0] | (uint64_t)(w[1] & 0xffu) << 32) << 8;
	if (!(w[3] >> 28)) return;
	const uint64_t need = ImgLeast(w), ok = VmPrefix(va, need);
	if (ok >= need) return;
	VmSay(1, slot, va, need, ok, who, a, b);
	memset(table + P4G_BIND_AT(slot), 0, 32);
}
static void VmMeta(const P4gMeta* m, uint8_t* table, const char* who, uint64_t h) {
	for (int i = 0; m && i < m->nbind; i++) {
		const P4gMetaBind* b = &m->bind[i];
		if (b->index >= P4G_BIND_MAX || b->type == P4G_BIND_SAMPLER) continue;
		if (b->type == P4G_BIND_IMAGE && b->tab) continue; // looked at one by one (PrepareTable)
		if (b->type == P4G_BIND_IMAGE) VmImg(table, (int)b->index, who, h, 0);
		else VmBuf(table, (int)b->index, who, h, 0);
	}
}
// The group counts, for shaders that read them; an indirect dispatch has them where the GPU will put them.
static void TableDims(const BcpsNativeCompute* c, uint8_t* table) {
	memcpy(table + P4G_TABLE_NUMWG, &c->indirect_va, 8);
	memcpy(table + P4G_TABLE_NUMWG + 8, c->dim, 12);
}
static int VmDraw(const BcpsNativeDraw* d, uint8_t* table, char* err, size_t errlen) {
	const BcpsHotRange* const r = d->hot ? (const BcpsHotRange*)(d->hot + 1) : NULL;
	for (uint32_t i = 0; r && i < d->hot->nrange; i++)
		if (r[i].slot >= 0 && !r[i].upto) VmBuf(table, r[i].slot, "draw", d->vs_hash, d->ps_hash); // UPTO: a copy of a part, the beginning is not there
	const P4gMeta* const ms[4] = {d->meta[0], d->meta[1], d->tess ? d->meta_hs : NULL, d->geometry ? d->meta_gs : NULL};
	for (int i = 0; i < 4; i++) VmMeta(ms[i], table, i == 1 ? "ps" : "vs", i == 1 ? d->ps_hash : d->vs_hash);
	for (int i = 0; i < d->nimages; i++)
		if (d->images[i].slot >= 0 && d->images[i].slot < P4G_BIND_MAX && !d->images[i].tab) VmImg(table, d->images[i].slot, "draw", d->vs_hash, d->ps_hash);
	if (d->index_size && VmPrefix(d->index_va, d->index_size) < d->index_size) {
		VmSay(2, 0, d->index_va, d->index_size, VmPrefix(d->index_va, d->index_size), "draw", d->vs_hash, d->ps_hash);
		SetErr(err, errlen, "index buffer %#llx + %#llx is not mapped", (unsigned long long)d->index_va, (unsigned long long)d->index_size);
		return -1;
	}
	return 0;
}
static void StepDraw(const BcpsNativeDraw* d) {
	g_step_key = 0;
	if (!StepOn()) return;
	uint64_t key = d->vs_hash * 31 ^ d->ps_hash;
	for (int i = 0; i < d->targets->ncolour; i++) key = key * 1099511628211ull ^ d->targets->colour[i].bpe;
	key |= 1;
	g_step_key = key;
	if (!StepNew(key)) return;
	size_t n = 0;
#define ADD(...) do { if (n < sizeof(g_step_text) - 1) n += (size_t)snprintf(g_step_text + n, sizeof(g_step_text) - n, __VA_ARGS__); } while (0)
	ADD("draw vs=%016llx ps=%016llx n=%u i=%u%s%s%s", (unsigned long long)d->vs_hash, (unsigned long long)d->ps_hash, d->num_indices,
	    d->num_instances, d->indexed ? " idx" : "", d->tess ? " tess" : "", d->geometry ? " geom" : "");
	if (d->index_size) ADD(" ix=%llx+%llx", (unsigned long long)d->index_va, (unsigned long long)d->index_size);
	for (int i = 0; i < d->targets->ncolour; i++)
		ADD(" c%d=%llx %ux%u/%u", d->targets->colour[i].mrt, (unsigned long long)d->targets->colour[i].guest_va,
		    d->targets->colour[i].width, d->targets->colour[i].height, d->targets->colour[i].bpe);
	if (d->targets->have_depth) ADD(" z=%llx %ux%u", (unsigned long long)d->targets->depth.guest_va, d->targets->depth.width, d->targets->depth.height);
	for (int i = 0; i < d->nimages; i++)
		ADD(" t%d%s=%llx %ux%ux%u/%u f%u l%u", d->images[i].slot, d->images[i].written ? "w" : "", (unsigned long long)d->images[i].base,
		    d->images[i].tiling.width, d->images[i].tiling.height, d->images[i].tiling.layers, d->images[i].tiling.bits,
		    d->images[i].sharp[1] >> 20 & 0x3ff, d->images[i].tiling.levels);
	for (int i = 0; i < d->nwbuf; i++) ADD(" w%d=%llx+%llx", d->wbuf[i].slot, (unsigned long long)d->wbuf[i].base, (unsigned long long)d->wbuf[i].size);
	const BcpsHotRange* const r = d->hot ? (const BcpsHotRange*)(d->hot + 1) : NULL;
	for (uint32_t i = 0; r && i < d->hot->nrange; i++) ADD(" b%d=%llx+%llx", r[i].slot, (unsigned long long)r[i].base, (unsigned long long)r[i].size);
}
static void StepCompute(const BcpsNativeCompute* c) {
	g_step_key = 0;
	if (!c || !StepOn()) return;
	g_step_key = (c->prog_hash * 0x9e3779b97f4a7c15ull) | 1;
	if (!StepNew(g_step_key)) return;
	size_t n = 0;
	ADD("cs %016llx dim=%ux%ux%u th=%ux%ux%u rsrc=%08x,%08x part=%d ind=%llx", (unsigned long long)c->prog_hash, c->dim[0], c->dim[1],
	    c->dim[2], c->num_thread[0], c->num_thread[1], c->num_thread[2], c->rsrc1, c->rsrc2, c->gpu_part, (unsigned long long)c->indirect_va);
	for (int i = 0; i < c->nimages; i++)
		ADD(" t%d=%llx %ux%ux%u/%u", c->images[i].slot, (unsigned long long)c->images[i].base, c->images[i].tiling.width,
		    c->images[i].tiling.height, c->images[i].tiling.layers, c->images[i].tiling.bits);
	for (int i = 0; i < c->nwimages; i++)
		ADD(" u%d=%llx %ux%ux%u/%u", c->wimages[i].slot, (unsigned long long)c->wimages[i].base, c->wimages[i].tiling.width,
		    c->wimages[i].tiling.height, c->wimages[i].tiling.layers, c->wimages[i].tiling.bits);
	for (int i = 0; i < c->nbuffers; i++) ADD(" w%d=%llx+%llx", c->buffers[i].slot, (unsigned long long)c->buffers[i].base, (unsigned long long)c->buffers[i].size);
	for (int i = 0; c->meta && i < c->meta->nbind; i++) {
		const P4gMetaBind* b = &c->meta->bind[i];
		if (b->type == P4G_BIND_GUEST) ADD(" b%u=%llx+%x*%x", b->index, (unsigned long long)(b->words[0] | (uint64_t)(b->words[1] & 0xfff) << 32), b->words[2], b->words[1] >> 16 & 0x3fff);
	}
#undef ADD
}

// Called after each queued draw. IB starts must be 32-byte aligned; the tail-fence spin mode is not combined.
static bool g_kick_now;
static void GpuTsStart(void);
#define KICK_JOIN 512
static uint32_t SubmitPending(void) { return g_sub.running ? (uint32_t)(g_sub.queued - __atomic_load_n(&g_sub.done, __ATOMIC_SEQ_CST)) : 0; }
// Diagnostic: BCPS_NATIVE_TUNE names a file "EVERY BACKLOG MOST", looked at once in thirty frames: the sizes of the
// submissions change while the game runs.
static int  g_tune[3];
static bool TuneOn(void) {
	static const char* f = "";
	static uint64_t    at;
	if (f && !*f) f = getenv("BCPS_NATIVE_TUNE");
	if (!f) return false;
	if (at != g_frame_no / 30 + 1) {
		at = g_frame_no / 30 + 1;
		FILE* const h = fopen(f, "r");
		int         v[3];
		if (h && fscanf(h, "%d %d %d", v, v + 1, v + 2) == 3) memcpy(g_tune, v, sizeof(v));
		if (h) fclose(h);
	}
	return g_tune[0] > 0;
}
static int KickBatch(char* err, size_t errlen) {
	if (g_step > 0 && g_step_key && !g_pb.pending && !g.poisoned && !(g.batch.ib_bytes & 31) && g.batch.ib_bytes <= g.ib.size &&
	    g.batch.ib_bytes > g_kick_off) {
		const uint64_t key = g_step_key;
		g_step_key = 0;
		if (StepTake(key)) return StepSend(err, errlen);
	}
	static int every = -1;
	if (every < 0) {
		const char* e = getenv("BCPS_NATIVE_KICK");
		every = e && *e ? atoi(e) : 64;
	}
	static int cycle = -1; // diagnostic: another size every 30 frames, as NATIVE-FRAMETIME exp= counts them
	if (cycle < 0) cycle = getenv("BCPS_NATIVE_KICK_CYCLE") && *getenv("BCPS_NATIVE_KICK_CYCLE") == '1';
	if (cycle) every = (const int[]){16, 48, 96, 192, 384, 768}[g_frame_no / 30 % 6];
	if (every <= 0 || g_pb.pending || g.poisoned || SpinEnabled()) return 0;
	if (g.batch.ib_bytes == g_kick_off) { // nothing for the graphics ring: what came since went to the compute ring
		LaneKick(); // they count as sent from here on, and whoever waits for one of them must not wait for one that still lies here
		if (g.batch.ndraws > g_kick_draws) g_kick_last = g_kick_draws, g_kick_draws = g.batch.ndraws;
		return 0;
	}
	// The kernel still works on the submission before (0.1 to 0.7 ms, it looks at every buffer): one more would only stand in
	// line behind it. What comes meanwhile goes out together.
	if (SubmitPending() && g.batch.ndraws - g_kick_draws < KICK_JOIN) return 0;
	// The kernel ends every submission with a cache flush and an idle pipeline: while the GPU has enough to do
	// (BCPS_NATIVE_KICK_BACKLOG draws, 0: off), the next one may grow to BCPS_NATIVE_KICK_MAX. 16/48/96 made 66 of them
	// in a frame of God of War, each worth 5 to 10 us of the GPU. 128/128/400 make 18, but Until Dawn then waits for its results (17.0-17.8 ms, not 16.7).
	static int backlog = -1, most;
	if (backlog < 0) {
		const char* e = getenv("BCPS_NATIVE_KICK_BACKLOG");
		const char* m = getenv("BCPS_NATIVE_KICK_MAX");
		backlog = e && *e ? atoi(e) : 64, most = m && *m ? atoi(m) : 256;
	}
	if (TuneOn()) every = g_tune[0], backlog = g_tune[1], most = g_tune[2];
	if (backlog && !g_kick_now && g_kick_draws - g_prog > backlog && g.batch.ndraws - g_kick_draws < most) return 0;
	if (g.batch.ndraws - g_kick_draws < (g_kick_now ? 1 : every) || (g.batch.ib_bytes & 31) || g.batch.ib_bytes > g.ib.size) return 0;
	if (!g_kick_now && g.batch.ndraws - g_kick_draws < most && TexPending()) return 0; // let the workers get on with it
	const double t0 = NowUs();
	LaneKick(); // as above
	const int rc = SubmitBatchSegment(&g_kick_handle);
	if (rc) {
		SetErr(err, errlen, "batch kick (%d draws): %s", g.batch.ndraws, strerror(-rc));
		g.poisoned = true;
		return -1;
	}
	g_kick_last = g_kick_draws;
	g_kick_off = g.batch.ib_bytes;
	g_kick_draws = g.batch.ndraws;
	GpuTsStart();
	g_kick_n++;
	const uint64_t us = (uint64_t)(NowUs() - t0);
	g.st.submit_us += us;
	if (g.env_draw_timing) g.dt.cs_us += us;
	return 0;
}

// Submit the queued draw batch on the GFX ring. async=false: wait and finalize (the classic flush). async=true:
// return right after the CS submit with the batch left in flight (g_pb); the caller must then submit a compute
// CS that depends on g_pb.handle and finish with PendingBatchWait().
static int FlushBatchCore(int line, bool async, char* err, size_t errlen) {
	SLOW_SCOPE("gpu-wait", line);
	if (!g.open) {
		SetErr(err, errlen, "native device not open");
		return -1;
	}
	if (!g.batch.ndraws) return 0;
	if (g.poisoned) {
		SetErr(err, errlen, "GPU context poisoned by an earlier failed job");
		return -1;
	}
	int dbg_i = -1;
	{
		int di = 0;
		for (; di < g_nbdbg; di++)
			if (g_bdbg[di].line == line) break;
		if (di == g_nbdbg && g_nbdbg < 64) g_bdbg[g_nbdbg++].line = line;
		if (di < g_nbdbg) {
			dbg_i = di;
			g_bdbg[di].calls++;
			g_bdbg[di].draws += (uint64_t)g.batch.ndraws;
		}
	}
	if (dbg_i >= 0) {
		g_bdbg[dbg_i].nbo_sum += g.batch.nbo;
		g_bdbg[dbg_i].ib_sum += g.batch.ib_bytes;
		for (int ci = 0; ci < 8; ci++) g_bdbg[dbg_i].cat_sum[ci] += g.batch.bo_cat[ci];
	}
	LaneKick();
	if (!g.batch.ib_bytes && !g_prev.on && LaneOnly()) { // dispatches of the compute ring and nothing else
		uint64_t  h = 0;
		const int rc = SubmitSync(&h);
		if (!rc) return BatchFinalize(err, errlen);
		SetErr(err, errlen, "compute ring submit: %s", strerror(-rc));
		g.poisoned = true;
		return -1;
	}
	const bool rolled = g_prev.on && !g.batch.ib_bytes; // submitted at the frame end, nothing since
	if ((!g.batch.ib_bytes && !rolled) || g.batch.ib_bytes > g.ib.size || (!g.batch.nbo && !rolled) || g.batch.nbo >= BO_LIST_MAX) {
		SetErr(err, errlen, "invalid batch state (ib %" PRIu64 " bytes, %u BOs, %d draws)", g.batch.ib_bytes,
		       g.batch.nbo, g.batch.ndraws);
		g.poisoned = true;
		return -1;
	}
	const uint32_t tail_seq = AppendBatchTailFence();
	const double t_prep = NowUs();
	const int tl_draws = g.batch.ndraws;
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	uint64_t handle = g_kick_handle; // everything may have been kicked already: then only wait
	{
		int rc = g.batch.ib_bytes > g_kick_off ? SubmitBatchSegment(&handle) : 0;
		if (!rc) rc = SubmitSync(&handle);
		if (rc) {
			SetErr(err, errlen, "batch CS submit (%d draws): %s", g.batch.ndraws, strerror(-rc));
			g.poisoned = true;
			return -1;
		}
	}
	const double t_cs1 = NowUs();
	if (dbg_i >= 0) g_bdbg[dbg_i].cs_us += (uint64_t)(t_cs1 - t_prep);
	if (async) {
		g_pb.pending = true;
		g_pb.handle = handle;
		g_pb.tail_seq = tail_seq;
		g_pb.dbg_i = dbg_i;
		g_nasync_flush++;
		if (g.env_cp_async_dyn) g_nasync_dyn++;
		g.st.submit_us += (uint64_t)(t_cs1 - t_prep);
		if (g.env_draw_timing) g.dt.cs_us += (uint64_t)(t_cs1 - t_prep);
		// Park the batch's dynamic shadows: dyn[0..dyn_end) are read by the job that is still running, the
		// rest (if any) is released by the compute's ClearDyn() exactly as after a synchronous flush.
		const int end = g.batch.dyn_end > g.ndyn ? g.ndyn : g.batch.dyn_end;
		for (int i = 0; i < end; i++) g_pb.dyn[i] = g.dyn[i];
		g_pb.ndyn = end;
		const int keep = g.ndyn - end;
		for (int i = 0; i < keep; i++) g.dyn[i] = g.dyn[end + i];
		for (int i = keep; i < g.ndyn; i++) memset(&g.dyn[i], 0, sizeof(g.dyn[i]));
		g.ndyn = keep;
		g.batch.dyn_end = 0;
		return 0;
	}
	union drm_amdgpu_wait_cs wc = {0};
	int wr = 0;
	const bool spun = SpinBatchFence(tail_seq);
	if (spun)
		memset(&wc, 0, sizeof(wc)); // wait_cs is a union: out.status would read back in.handle
	else
		wr = WaitCs(&wc, handle, AMDGPU_HW_IP_GFX);
	clock_gettime(CLOCK_MONOTONIC, &t1);
	const int64_t state = ContextState();
	const double t_done = NowUs();
	const uint64_t wait_us = (uint64_t)((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3);
	g.st.submit_us += (uint64_t)(t_done - t_prep);
	g.st.wait_us += wait_us;
	if (&g_tl_on && g_tl_on) bcps_tl_add("gpuwait", (uint64_t)line << 16 | (uint32_t)g.batch.ndraws, t_prep);
	if (dbg_i >= 0) g_bdbg[dbg_i].wait_us += wait_us;
	if (g.env_draw_timing) {
		g.dt.wait_us_sum += wait_us;
		g.dt.cs_us += (uint64_t)(t_cs1 - t_prep);
	}
	if (wr || wc.out.status || state != 0) {
		SetErr(err, errlen,
		       "batch GPU job (%d draws, %" PRIu64 " IB bytes) did not finish in %.1f s (wait %d, status %" PRIu64 ", context state %#" PRIx64 ")",
		       g.batch.ndraws, g.batch.ib_bytes, (double)wait_us / 1e6, wr, (uint64_t)wc.out.status, (uint64_t)state);
		g.poisoned = true;
		return -1;
	}
	return BatchFinalize(err, errlen);
}

static int FlushBatchImpl(int line, char* err, size_t errlen) {
	// An async batch is already on the GPU: every caller that wants "the batch flushed" just needs its fence.
	if (g_pb.pending) return PendingBatchWaitAt(line, err, errlen);
	return FlushBatchCore(line, false, err, errlen);
}

static int ParseHex(const char* hx, uint8_t* out, uint32_t bpe, char* err, size_t errlen) {
	if (!hx || strlen(hx) != 2 * (size_t)bpe) {
		SetErr(err, errlen, "clear colour of %zu hex digits does not match %u bytes/texel", hx ? strlen(hx) : 0, bpe);
		return -1;
	}
	for (uint32_t i = 0; i < bpe; i++) {
		unsigned v = 0;
		if (sscanf(hx + 2 * i, "%2x", &v) != 1) {
			SetErr(err, errlen, "bad clear colour");
			return -1;
		}
		out[i] = (uint8_t)v;
	}
	return 0;
}

static bool SwizzleBlockDims(uint32_t sw, uint32_t bpe, uint32_t* bw, uint32_t* bh) {
	int log2blk = 0;
	if (sw >= 1 && sw <= 3) log2blk = 8;
	else if ((sw >= 4 && sw <= 7) || (sw >= 20 && sw <= 23)) log2blk = 12;
	else if ((sw >= 8 && sw <= 11) || (sw >= 16 && sw <= 19) || (sw >= 24 && sw <= 27)) log2blk = 16;
	else return false;
	int log2bpe = -1;
	for (int i = 0; i < 6; i++)
		if ((1u << i) == bpe) log2bpe = i;
	if (log2bpe < 0 || log2bpe >= log2blk) return false;
	const int numele = log2blk - log2bpe;
	const int log2w = (numele + 1) / 2;
	*bw = 1u << log2w;
	*bh = 1u << (numele - log2w);
	return true;
}

static inline uint32_t RoundUpPow2(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

// Compute work inside the GFX draw batch: everything drawn so far must have left the colour/depth caches before
// a shader touches its targets, and later draws must wait for the shader. Both return the dwords written.
static uint32_t BatchCsBarrier(uint32_t* ib, uint64_t idle_va) {
	const uint32_t pk[] = {
	    3u << 30 | 6u << 16 | 0x49u << 8, 0x400500u | 0x14u, 0x23000000u, // RELEASE_MEM CACHE_FLUSH_AND_INV_TS
	    (uint32_t)idle_va, (uint32_t)(idle_va >> 32), 2, 0, 0,
	    3u << 30 | 5u << 16 | 0x3Cu << 8, 3u | 1u << 4,                    // WAIT_REG_MEM: memory == 2
	    (uint32_t)idle_va, (uint32_t)(idle_va >> 32), 2, 0xffffffffu, 4,
	    3u << 30 | 6u << 16 | 0x58u << 8, 0x80000000u, 0xFFFFFFFFu, 0xFF, 0, 0, 0xA, 0xC3B1}; // ACQUIRE_MEM
	memcpy(ib, pk, sizeof(pk));
	g_epoch++;
	return sizeof(pk) / 4;
}
// Draws of a batch do not wait for each other: each ends with a cache flush and the next only invalidates. So a draw
// that samples what an earlier one rendered could still read the old tiles (Bloodborne's glow showed flickering dots
// of the previous picture), and one that renders to what an earlier one still samples could be too early.
// g_epoch counts full barriers; a target written or sampled in the present epoch may still be in flight.
// BCPS_NATIVE_DRAW_BARRIER: 1 (default) only on such a conflict, 0 never (the old way), 2 before every draw.
static uint64_t g_uav_epoch = ~0ull; // the epoch a draw wrote buffers or images in: the next one waits
// BCPS_NATIVE_GUEST_SYNC (default on): on the PS4 too, what a draw writes reaches later reads only after the game flushed the
// caches or waited. g_sync is the count of those commands before the present draw. Its caches are small, though: most of
// what a large draw left is in memory without any flush, and The Order 1886 relies on that (it draws a depth picture and reads
// it at once; with the picture of the frame before, everything that moved had a dark trail). So the first read under a count
// sees all that was drawn so far. Later reads under the same count need no barrier and no copy of their own.
static uint64_t g_sync = 1, g_uav_sync;
static void SyncNow(uint32_t guest) {
	static int      on = -1;
	static uint64_t own = 1ull << 40;
	if (on < 0) on = !(getenv("BCPS_NATIVE_GUEST_SYNC") && *getenv("BCPS_NATIVE_GUEST_SYNC") == '0');
	g_sync = on && guest ? guest : ++own;
}
static bool DrawNeedsBarrier(NTarget* const* used, int nused, bool depth_writes) {
	if (nused == 2 && used[0]->samples > 1 && !used[0]->kind && !used[1]->kind && used[1]->samples == 1) return true; // a resolve
	if (g_uav_epoch == g_epoch && g_uav_sync != g_sync) return true;
	static int mode = -1;
	if (mode < 0) {
		const char* e = getenv("BCPS_NATIVE_DRAW_BARRIER");
		mode = e && *e ? atoi(e) : 1;
	}
	if (bcps_native_live() & 16) return true;
	if (mode != 1) return mode == 2;
	for (int i = 0; i < g_ndraw_tgts; i++) {
		const NTarget* t = &g.targets[g_draw_tgts[i]];
		if (t->on && t->sample_gen == g.target_gen && t->w_epoch == g_epoch) {
			if (t->w_sync != g_sync || t->b_sync != g_sync) {
				g.targets[g_draw_tgts[i]].b_sync = g_sync;
				return true;
			}
			g_nsyncskip++;
		}
	}
	for (int i = 0; i < nused; i++)
		if (used[i]->r_epoch == g_epoch && (used[i]->kind != 1 || depth_writes)) {
			if (used[i]->r_sync != g_sync) return true;
			g_nsyncskip++;
		}
	return false;
}
static void DrawNoteEpoch(NTarget* const* used, int nused, bool depth_writes) {
	for (int i = 0; i < g_ndraw_tgts; i++) {
		NTarget* t = &g.targets[g_draw_tgts[i]];
		if (t->on && t->sample_gen == g.target_gen) t->r_epoch = g_epoch, t->r_sync = g_sync;
	}
	for (int i = 0; i < nused; i++)
		if (used[i]->kind != 1 || depth_writes) used[i]->w_epoch = g_epoch;
}

// The fence of an operation that wrote guest memory says two things: the operation is finished, and the processor may read
// the result. The second needs the L2 written back (GL2_WB, with GLM as the kernel's own fence has it): on this chip the
// processor does not see what lies in the GPU's L2. Until 2026-12-26 it was missing; the write-back came with the barrier
// of a later operation, mostly in time, and now and then a label, a copy of a small buffer (bcps_snap.h) or draw arguments
// were read too early and old (God of War: flames drawn at the breath's place).
#define EOP_WB 0x203000u
static uint32_t EopWb(void) { return bcps_native_live() & 32 ? 0 : EOP_WB; }
static uint32_t BatchCsEnd(uint32_t* ib, uint64_t fence_va) {
	const uint32_t pk[] = {
	    3u << 30 | 0x46u << 8, 7u | 4u << 8,                                         // EVENT_WRITE CS_PARTIAL_FLUSH
	    3u << 30 | 6u << 16 | 0x49u << 8, 0x400500u | 0x14u | EopWb(), 0x23000000u, // the fence every batch entry ends with
	    (uint32_t)fence_va, (uint32_t)(fence_va >> 32), 1, 0, 0};
	memcpy(ib, pk, sizeof(pk));
	g_acq_seq = ~0ull; // lean draws: the next one must not read older lines of what this wrote
	return sizeof(pk) / 4;
}

// ---------------------------------------------------------------------------------------------
// BCPS_NATIVE_GPU_BLIT=1: copies from live colour targets into cached sampled images (slices of layered images,
// padded target views) queued as a compute pseudo-draw inside the draw batch, instead of flushing the batch and
// retiling on the CPU. Only while a draw is being prepared (g_prep_slot >= 0): its own slot is reserved.
#include "blit_cs.inc"
#define BLIT_COMPUTE_SH(reg) (((reg) - 0xb000u) / 4)
typedef struct {
	uint64_t src_va, dst_va;
	uint32_t src_w, src_h, src_sw;
	uint32_t w, h, layers, layer, dst_sw; // destination surface; the copy covers all of w x h
} BlitItem;
#define BLIT_ITEMS_MAX 16
static int      g_prep_slot = -1;

static bool BlitOn(void) {
	static int v = -1;
	if (v < 0) {
		const char* e = getenv("BCPS_NATIVE_GPU_BLIT");
		v = !(e && *e == '0');
	}
	return v && g_prep_slot >= 0 && !g_pb.pending && !g.poisoned;
}

// BCPS_NATIVE_BLIT_MASK (diagnostic): bit 0 padded target views, bit 1 slices of layered images. Default both.
static bool BlitSite(unsigned bit) {
	static int m = -1;
	if (m < 0) {
		const char* e = getenv("BCPS_NATIVE_BLIT_MASK");
		m = e && *e ? atoi(e) : 3;
	}
	return ((unsigned)m & bit) && BlitOn();
}

// gfx10 2D-array descriptor of one layer with a raw UINT format of bpe bytes per texel. false: no such format.
// LEV: the level that will be written, W x H are the picture's: its finer levels may have no memory (GcnUseMinLod).
static bool BlitDescLev(uint64_t va, uint32_t w, uint32_t h, uint32_t layers, uint32_t layer, uint32_t sw, uint32_t bpe, uint32_t lev, uint32_t d[8]) {
	uint32_t fmt, sel;
	switch (bpe) {
	case 1: fmt = 5, sel = 0x204u; break;    // 8_UINT
	case 2: fmt = 11, sel = 0x204u; break;   // 16_UINT
	case 4: fmt = 20, sel = 0x204u; break;   // 32_UINT
	case 8: fmt = 62, sel = 0x22cu; break;   // 32_32_UINT
	case 16: fmt = 75, sel = 0xfacu; break;  // 32_32_32_32_UINT
	default: return false;
	}
	if (!va || (va & 0xff) || !w || !h || w > 16384 || h > 16384 || !layers || layer >= layers || sw > 31) return false;
	// All of it has to be there, whoever asks: a write past the end stops the GPU (The Order 1886, 28 December 2026). Without the smaller
	// levels, so this is the least it takes; 256 bytes, 4 KB and 64 KB blocks.
	const uint32_t lg = sw == 0 ? 0 : sw < 4 ? 8 : sw < 8 || (sw >= 20 && sw < 24) ? 12 : 16, lb = bpe == 1 ? 0 : bpe == 2 ? 1 : bpe == 4 ? 2 : bpe == 8 ? 3 : 4;
	const uint32_t bw = lg ? 1u << (lg - lb + 1) / 2 : 256 / bpe, bh = lg ? 1u << (lg - lb) / 2 : 1;
	const uint32_t lw = w >> lev ? w >> lev : 1, lh = h >> lev ? h >> lev : 1;
	const uint64_t need = lev && lw < bw && lh < bh ? 256 : (uint64_t)((lw + bw - 1) & ~(bw - 1)) * ((lh + bh - 1) & ~(bh - 1)) * bpe * (sw ? layers : layer + 1);
	if (VmPrefix(va, need) < need) {
		if (g_tex_lost++ < 40)
			fprintf(stderr, "NATIVE-BLIT-LOST op %llu: %ux%u, layer %u of %u, mode %u, %u bytes a texel at %#llx needs %#llx, mapped %#llx (from %p)\n", (unsigned long long)g_op_seq, w, h, layer, layers, sw, bpe,
			        (unsigned long long)va, (unsigned long long)need, (unsigned long long)VmPrefix(va, need), __builtin_return_address(0));
		return false;
	}
	d[0] = (uint32_t)(va >> 8);
	d[1] = ((uint32_t)(va >> 40) & 0xffu) | fmt << 20 | ((w - 1) & 3u) << 30;
	d[2] = (w - 1) >> 2 | (h - 1) << 14 | 1u << 31;
	d[3] = sel | sw << 20 | 13u << 28;
	d[4] = (layers - 1) | layer << 16;
	d[5] = 4u << 20;
	d[6] = d[7] = 0;
	return true;
}

// Not enough batch space left for one more blit entry plus the draw being prepared. PrepareImage flushes in that
// case before it looks up any cache entry.
static bool BlitNoRoom(void) {
	return g.batch.ndraws &&
	       (g.batch.ndraws + 2 > (int)BATCH_SLOTS || g.batch.nbo > BO_LIST_MAX - 192 || g.batch.ntgt > BATCH_TGT_MAX - 40 ||
	        g.batch.ib_bytes + 256 * 1024 > g.ib.size);
}

// BCPS_NATIVE_GPU_TL=FILE: the GPU's clock at the end of every operation of two frames, once FILE.ask exists.
#define GTL_MAX 12288
#define GTL_VA (P4G_OWN_VA + 0x8FF00000ull) // below the dynamic shadows
static NBo g_gtl;
static struct { char kind[8]; double cpu; uint64_t h0, h1, tgt, ib; uint32_t w, h, ntgt, bar, dw, frame, sw; } g_gtl_e[GTL_MAX];
static int g_gtl_n, g_gtl_state; // 0 idle, 1..2 recording, 3.. waiting for the GPU
static void GpuTs(const char* kind, uint64_t h0, uint64_t h1, const NTarget* t, uint32_t ntgt, uint32_t bar, uint32_t dw) {
	if (g_gtl_state < 1 || g_gtl_state > 2 || g_gtl_n >= GTL_MAX || g.batch.ib_bytes + 32 > g.ib.size) return;
	const uint64_t va = g_gtl.va + (uint64_t)g_gtl_n * 8;
	const uint32_t pk[8] = {3u << 30 | 6u << 16 | 0x49u << 8, 0x500u | 0x28u, 0x63000000u, (uint32_t)va, (uint32_t)(va >> 32), 0, 0, 0};
	memcpy((uint8_t*)g.ib.cpu + g.batch.ib_bytes, pk, 32);
	FlushCpu((uint8_t*)g.ib.cpu + g.batch.ib_bytes, 32);
	g.batch.ib_bytes += 32;
	BatchAddBoCat(g_gtl.handle, 0);
	snprintf(g_gtl_e[g_gtl_n].kind, 8, "%s", kind);
	g_gtl_e[g_gtl_n].cpu = NowUs(), g_gtl_e[g_gtl_n].ib = g.ib.va + g.batch.ib_bytes;
	g_gtl_e[g_gtl_n].h0 = h0, g_gtl_e[g_gtl_n].h1 = h1, g_gtl_e[g_gtl_n].tgt = t ? t->guest_va : 0;
	g_gtl_e[g_gtl_n].w = t ? t->width : 0, g_gtl_e[g_gtl_n].h = t ? t->height : 0, g_gtl_e[g_gtl_n].ntgt = ntgt;
	g_gtl_e[g_gtl_n].sw = t ? t->kind * 100 + t->bpe : 0;
	g_gtl_e[g_gtl_n].bar = bar, g_gtl_e[g_gtl_n].dw = dw, g_gtl_e[g_gtl_n].frame = (uint32_t)g_gtl_state;
	g_gtl_n++;
}
static void GpuTsStart(void) { // the moment the next submission begins on the GPU: from the end of the one before to it the GPU was idle
	if (g_gtl_state < 1 || g_gtl_state > 2 || g_gtl_n >= GTL_MAX || g.batch.ib_bytes + 32 > g.ib.size) return;
	const uint64_t va = g_gtl.va + (uint64_t)g_gtl_n * 8;
	const uint32_t pk[8] = {3u << 30 | 4u << 16 | 0x40u << 8, 9u | 5u << 8 | 1u << 16 | 1u << 20, 0, 0, (uint32_t)va, (uint32_t)(va >> 32), 0xffff1000u, 0xffff1000u};
	memcpy((uint8_t*)g.ib.cpu + g.batch.ib_bytes, pk, 32);
	FlushCpu((uint8_t*)g.ib.cpu + g.batch.ib_bytes, 32);
	g.batch.ib_bytes += 32;
	BatchAddBoCat(g_gtl.handle, 0);
	memset(&g_gtl_e[g_gtl_n], 0, sizeof(g_gtl_e[0]));
	snprintf(g_gtl_e[g_gtl_n].kind, 8, "sub");
	g_gtl_e[g_gtl_n].cpu = NowUs(), g_gtl_e[g_gtl_n].ib = g.ib.va + g.batch.ib_bytes, g_gtl_e[g_gtl_n].frame = (uint32_t)g_gtl_state;
	g_gtl_n++;
}
static uint64_t g_part_ts; // the program of the dispatch being handed in
// The same on the compute ring (bcps_lane.h): when the first piece of a submission begins, when each one is done.
static void GpuTsLane(bool start) {
	if (g_gtl_state < 1 || g_gtl_state > 2 || g_gtl_n >= GTL_MAX) return;
	const uint64_t va = g_gtl.va + (uint64_t)g_gtl_n * 8;
	const uint32_t begin[8] = {3u << 30 | 4u << 16 | 0x40u << 8, 9u | 5u << 8 | 1u << 16 | 1u << 20, 0, 0, (uint32_t)va, (uint32_t)(va >> 32), 0xffff1000u, 0xffff1000u};
	const uint32_t end[8] = {3u << 30 | 6u << 16 | 0x49u << 8, 0x500u | 0x28u, 0x63000000u, (uint32_t)va, (uint32_t)(va >> 32), 0, 0, 0};
	memcpy((uint8_t*)g_lane.ib.cpu + g_lane.off, start ? begin : end, 32);
	FlushCpu((uint8_t*)g_lane.ib.cpu + g_lane.off, 32);
	g_lane.off += 32;
	BatchAddBoCat(g_gtl.handle, 0);
	memset(&g_gtl_e[g_gtl_n], 0, sizeof(g_gtl_e[0]));
	snprintf(g_gtl_e[g_gtl_n].kind, 8, start ? "lsub" : "lane");
	g_gtl_e[g_gtl_n].cpu = NowUs(), g_gtl_e[g_gtl_n].ib = g_lane.ib.va + g_lane.off, g_gtl_e[g_gtl_n].h0 = start ? 0 : g_part_ts, g_gtl_e[g_gtl_n].h1 = g_op_seq;
	g_gtl_e[g_gtl_n].bar = g_lane.wait != 0, g_gtl_e[g_gtl_n].frame = (uint32_t)g_gtl_state;
	g_gtl_n++;
}
static void GpuTsSize(uint32_t w, uint32_t h, uint32_t fmt) { // of the last one
	if (g_gtl_state >= 1 && g_gtl_state <= 2 && g_gtl_n) g_gtl_e[g_gtl_n - 1].w = w, g_gtl_e[g_gtl_n - 1].h = h, g_gtl_e[g_gtl_n - 1].sw = fmt;
}
static void GpuTlFrame(void) { // the frame end
	static const char* f;
	static int         init;
	if (!init) init = 1, f = getenv("BCPS_NATIVE_GPU_TL");
	if (!f || !*f) return;
	char ask[512], err[128];
	if (!g_gtl_state) {
		snprintf(ask, sizeof(ask), "%s.ask", f);
		if (access(ask, F_OK)) return;
		unlink(ask);
		if (!g_gtl.cpu && BoCreate(GTL_MAX * 8, AMDGPU_GEM_CREATE_CPU_GTT_USWC, GTL_VA, AMDGPU_VM_MTYPE_UC, &g_gtl, err, sizeof(err))) return;
		memset(g_gtl.cpu, 0, GTL_MAX * 8);
		g_gtl_n = 0, g_gtl_state = 1;
		g_gtl_ncs = 0, g_gtl_cs = true;
		return;
	}
	if (++g_gtl_state < 8) return;
	g_gtl_state = 0, g_gtl_cs = false;
	FILE* o = fopen(f, "w");
	if (!o) return;
	for (int i = 0; i < g_gtl_n; i++)
		fprintf(o, "%u %s %llu %llx %llx %llx %ux%u t%u k%u b%u dw%u ib%llx cpu%.1f\n", g_gtl_e[i].frame, g_gtl_e[i].kind, (unsigned long long)((const uint64_t*)g_gtl.cpu)[i],
		        (unsigned long long)g_gtl_e[i].h0, (unsigned long long)g_gtl_e[i].h1, (unsigned long long)g_gtl_e[i].tgt, g_gtl_e[i].w,
		        g_gtl_e[i].h, g_gtl_e[i].ntgt, g_gtl_e[i].sw, g_gtl_e[i].bar, g_gtl_e[i].dw, (unsigned long long)g_gtl_e[i].ib, g_gtl_e[i].cpu);
	// Both clocks at one moment: the closest of a few readings.
	double   best = 1e9, at = 0;
	uint64_t ts = 0;
	for (int i = 0; i < 20; i++) {
		uint64_t             v = 0;
		struct drm_amdgpu_info q = {0};
		q.return_pointer = (uintptr_t)&v, q.return_size = sizeof(v), q.query = AMDGPU_INFO_TIMESTAMP;
		const double t0 = NowUs();
		if (Ioctl(g.fd, DRM_IOCTL_AMDGPU_INFO, &q)) break;
		const double t1 = NowUs();
		if (t1 - t0 < best) best = t1 - t0, at = (t0 + t1) / 2, ts = v;
	}
	fprintf(o, "sync %.2f %llu %.2f\n", at, (unsigned long long)ts, best);
	for (int i = 0; i < g_gtl_ncs; i++) fprintf(o, "cs %.2f %.2f %llx %u %u %u\n", g_gtl_c[i].t0, g_gtl_c[i].t1, (unsigned long long)g_gtl_c[i].va, g_gtl_c[i].bytes, g_gtl_c[i].nbo, g_gtl_c[i].user);
	for (int i = 0; i < g_gtl_n; i++) fprintf(o, "op %u %.2f %llx\n", g_gtl_e[i].frame, g_gtl_e[i].cpu, (unsigned long long)g_gtl_e[i].ib);
	fclose(o);
}

// 1: queued (GPU-ordered before the draw being prepared), 0: not possible.
// The caller adds the source/destination BOs' bookkeeping (BlitNoteTarget / BlitNoteImage).
static bool BlitDepthOn(void) { // BCPS_NATIVE_BLIT_DEPTH=1: views of padded depth targets too
	static int v = -1;
	if (v < 0) v = getenv("BCPS_NATIVE_BLIT_DEPTH") && *getenv("BCPS_NATIVE_BLIT_DEPTH") == '1';
	return v == 1;
}
// Where a compute program of the draw batch runs from: the code heap, or the slot (large slots only). 0: no room.
static uint64_t SlotCode(uint8_t* sb, uint64_t sva, const uint32_t* code, size_t dw) {
	const uint64_t va = bcps_native_code_va(code, dw);
	if (va) {
		HeapUse();
		return va;
	}
	if (P4G_SLOT_STRIDE < 0x80000 || dw * 4 > 0x10000) return 0;
	memcpy(sb + P4G_SLOT_VS, code, dw * 4);
	FlushCpu(sb + P4G_SLOT_VS, dw * 4);
	return sva + P4G_SLOT_VS;
}
static void RawBufferDesc(uint64_t va, uint64_t size, uint32_t d[4]);
// N dispatches of an 8x8 compute program over SIZE texels each; the tables lie STRIDE bytes apart in TABLE, which is copied.
typedef struct { const uint32_t* code; uint32_t dw, rsrc[3]; const char* name; } CsProg;
static int CsQueue(const CsProg* pr, const void* table, uint32_t table_bytes, uint32_t stride, uint32_t patch_at, const uint32_t (*size)[2], int n) {
	if (n <= 0 || n > BLIT_ITEMS_MAX || table_bytes > 4096 || !g.slots.cpu || !g.ib.cpu) return 0;
	if (BlitNoRoom()) return 0; // never flush here: finalizing could free the destination the caller holds
	uint32_t slot = SlotFind(g_prep_slot);
	if (slot == BATCH_SLOTS) return 0;
	uint8_t* const sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	const uint64_t sva = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE;
	if (sva + P4G_SLOT_END > g.slots.va + g.slots.size) return 0;
	const uint64_t code_va = SlotCode(sb, sva, pr->code, pr->dw), table_va = sva + P4G_SLOT_TABLE, fence_va = sva + P4G_SLOT_FENCE;
	if (!code_va) return 0;
	uint32_t tab[1024];
	memcpy(tab, table, table_bytes);
	for (int i = 0; patch_at && i < n; i++) { // the descriptor of a buffer that lies in the table itself
		uint32_t* const w = (uint32_t*)((uint8_t*)tab + (uint32_t)i * stride + patch_at);
		RawBufferDesc(table_va + w[0], w[2], w);
	}
	memcpy(sb + P4G_SLOT_TABLE, tab, table_bytes);
	SlotTableWhole(sb + P4G_SLOT_TABLE, table_bytes);
	FlushCpu(sb + P4G_SLOT_TABLE, table_bytes);
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	uint32_t ib[512];
	uint32_t k = 0;
	const uint64_t epoch0 = g_epoch;
	k += BatchCsBarrier(ib + k, fence_va + 0x20);
#define SH(reg, cnt) (ib[k++] = 3u << 30 | (uint32_t)(cnt) << 16 | 0x76u << 8 | 1u << 1, ib[k++] = BLIT_COMPUTE_SH(reg))
	SH(0xb830u, 2), ib[k++] = (uint32_t)(code_va >> 8), ib[k++] = (uint32_t)(code_va >> 40); // PGM
	SH(0xb848u, 2), ib[k++] = pr->rsrc[0], ib[k++] = pr->rsrc[1];
	SH(0xb8a0u, 1), ib[k++] = pr->rsrc[2];
	SH(0xb854u, 1), ib[k++] = 0;                                      // RESOURCE_LIMITS
	SH(0xb860u, 1), ib[k++] = 0;                                      // TMPRING_SIZE
	SH(0xb858u, 2), ib[k++] = 0xffffffffu, ib[k++] = 0xffffffffu;     // STATIC_THREAD_MGMT_SE0/1
	SH(0xb864u, 2), ib[k++] = 0xffffffffu, ib[k++] = 0xffffffffu;     // SE2/3
	SH(0xb810u, 3), ib[k++] = 0, ib[k++] = 0, ib[k++] = 0;            // START
	SH(0xb81cu, 3), ib[k++] = 8, ib[k++] = 8, ib[k++] = 1;            // NUM_THREAD
	for (int i = 0; i < n; i++) {
		const uint64_t tv = table_va + (uint64_t)i * stride;
		SH(0xb900u, 2), ib[k++] = (uint32_t)tv, ib[k++] = (uint32_t)(tv >> 32);
		ib[k++] = 3u << 30 | 3u << 16 | 0x15u << 8 | 1u << 1; // DISPATCH_DIRECT
		ib[k++] = (size[i][0] + 7) / 8;
		ib[k++] = (size[i][1] + 7) / 8;
		ib[k++] = 1;
		ib[k++] = 1u | 1u << 2 | 1u << 6;
	}
#undef SH
	k += BatchCsEnd(ib + k, fence_va);
	while (k % 8) ib[k++] = 0xFFFF1000u;
	const uint64_t ib_off = g.batch.ib_bytes, ib_bytes = (uint64_t)k * 4;
	if (k > sizeof(ib) / sizeof(ib[0]) || ib_off + ib_bytes > g.ib.size) return 0;
	if (g_lane.own && LaneRoom()) { // a copy for a dispatch of the compute ring
		ib[16] = 0; // as in PartTry
		g_epoch = epoch0;
		LaneCommit(slot, ib, k);
		g_lane.took = false;
		g_blit_n++, g_blit_items += (uint64_t)n;
		return 1;
	}
	memcpy((uint8_t*)g.ib.cpu + ib_off, ib, (size_t)ib_bytes);
	FlushCpu((uint8_t*)g.ib.cpu + ib_off, (size_t)ib_bytes);
	BatchAddBoCat(g.ib.handle, 0);
	BatchAddBoCat(g.slots.handle, 0);
	if (g_snap_bo.handle) BatchAddBoCat(g_snap_bo.handle, 0);
	g.batch.ib_bytes += ib_bytes;
	g.batch.slot_used[slot] = true;
	g.batch.draw[g.batch.ndraws].op = g_op_seq;
	g.batch.draw[g.batch.ndraws].lane = 0;
	g.batch.draw[g.batch.ndraws++].slot = slot;
	if (g_gtl_state) {
		GpuTs(pr->name, 0, 0, NULL, (uint32_t)n, 0, 0);
		GpuTsSize(size[0][0], size[0][1], 0);
	}
	// dyn_end stays: this entry uses no dynamic shadow, and those the current draw already made are its own.
	g_blit_n++;
	g_blit_items += (uint64_t)n;
	return 1;
}
static int BlitQueueSized(uint32_t (*desc)[16], const uint32_t (*size)[2], int n) {
	static const CsProg blit = {kBlitCode, sizeof(kBlitCode) / 4, {BLIT_RSRC1, BLIT_RSRC2, BLIT_RSRC3}, "blit"};
	return n > BLIT_ITEMS_MAX ? 0 : CsQueue(&blit, desc, (uint32_t)n * sizeof(desc[0]), sizeof(desc[0]), 0, size, n);
}
static int BlitQueue(const BlitItem* it, int n, uint32_t bpe) {
	if (n <= 0 || n > BLIT_ITEMS_MAX) return 0;
	uint32_t desc[BLIT_ITEMS_MAX][16], size[BLIT_ITEMS_MAX][2];
	for (int i = 0; i < n; i++) {
		if (it[i].src_w < it[i].w || it[i].src_h < it[i].h ||
		    !BlitDesc(it[i].src_va, it[i].src_w, it[i].src_h, 1, 0, it[i].src_sw, bpe, desc[i]) ||
		    !BlitDesc(it[i].dst_va, it[i].w, it[i].h, it[i].layers, it[i].layer, it[i].dst_sw, bpe, desc[i] + 8))
			return 0;
		size[i][0] = it[i].w, size[i][1] = it[i].h;
	}
	return BlitQueueSized(desc, size, n);
}
// The CPU wants the pixels of a tiled copy: the GPU lays them out linear, and it stays so for this picture.
static bool CpMakeLinear(CpImg* e) {
	static bool busy;
	char        err[256] = "";
	NBo         bo;
	if (!e->sw) return true;
	if (busy || g.poisoned) return false;
	busy = true;
	const bool own = g_lane.own;
	g_lane.own = false;
	g_cp_keep_lin[(e->base >> 8) * 0x9E3779B97F4A7C15ull >> 56] = e->base;
	CpUse(e);
	bool ok = !CpAlloc((uint64_t)e->pitch * e->h * e->bpe * e->dz, &bo, err, sizeof(err));
	const bool have = ok;
	for (uint32_t z = 0; ok && z < e->dz; z += BLIT_ITEMS_MAX) {
		uint32_t desc[BLIT_ITEMS_MAX][16], size[BLIT_ITEMS_MAX][2], n = 0;
		for (; n < BLIT_ITEMS_MAX && z + n < e->dz; n++) {
			ok = ok && CpSliceDesc(e, z + n, desc[n]) && BlitDesc(bo.va + (uint64_t)(z + n) * e->pitch * e->h * e->bpe, e->pitch, e->h, 1, 0, 0, e->bpe, desc[n] + 8);
			size[n][0] = e->w, size[n][1] = e->h;
		}
		if (ok && BlitNoRoom()) ok = !FlushBatch(err, sizeof(err));
		ok = ok && BlitQueueSized(desc, size, (int)n) > 0;
		if (ok) BatchAddBoCat(e->bo.handle, 5), BatchAddBoCat(bo.handle, 5);
	}
	if (g.batch.ndraws && FlushBatch(err, sizeof(err))) ok = false;
	CpPendingSync();
	if (ok) {
		CpRelease(&e->bo);
		e->bo = bo, e->sw = 0;
		g_cpimg_ver++, g_cp_untiled_n++;
		e->read_desc_valid = CpReadDesc(e, e->read_desc) != 0;
	} else if (have) CpRelease(&bo);
	if (!ok) fprintf(stderr, "NATIVE-CP-TILED %#llx %ux%ux%u: %s\n", (unsigned long long)e->base, e->w, e->h, e->dz, err);
	g_lane.own = own;
	busy = false;
	return ok;
}
// BCPS_NATIVE_CP_TILED=2: once in 600 frames every tiled copy is asked for as if by the CPU, and its first slice is compared
// with what the CPU makes of the tiled bytes.
static void CpTiledTest(void) {
	static int on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_CP_TILED") && *getenv("BCPS_NATIVE_CP_TILED") == '2';
	if (!on || g_frame_no % 600 || !g.surface_linear_fn) return;
	char err[256] = "";
	if (g.batch.ndraws && FlushBatch(err, sizeof(err))) return;
	CpPendingSync();
	for (int i = 0; i < g_cp_n; i++) {
		CpImg* const e = &g.cp_img[i];
		if (!e->on || !e->sw || !e->dirty) continue;
		const size_t   row = (size_t)e->w * e->bpe;
		uint8_t* const lin = malloc(row * e->h);
		uint32_t       bad = 0;
		const int      rc = lin ? g.surface_linear_fn(1, e->w, e->h, e->bpe, e->w, e->h, e->bo.cpu, e->bo.size, lin, err, sizeof(err)) : -1;
		const bool     ok = CpMakeLinear(e);
		for (uint32_t y = 0; !rc && ok && y < e->h; y++) bad += memcmp(lin + y * row, e->bo.cpu + (size_t)y * e->pitch * e->bpe, row) != 0;
		fprintf(stderr, "NATIVE-CP-TEST frame %llu %#llx %ux%ux%u bpe=%u mip=%u: rc=%d linear=%d, %u rows differ %s\n", (unsigned long long)g_frame_no, (unsigned long long)e->base, e->w, e->h, e->dz, e->bpe, e->mip,
		        rc, ok, bad, err);
		free(lin);
	}
	memset(g_cp_keep_lin, 0, sizeof(g_cp_keep_lin));
}
// N copies of W x H texels with ready descriptors.
static int BlitQueueDesc(uint32_t (*desc)[16], int n, uint32_t w, uint32_t h) {
	uint32_t size[BLIT_ITEMS_MAX][2];
	for (int i = 0; i < n && i < BLIT_ITEMS_MAX; i++) size[i][0] = w, size[i][1] = h;
	return BlitQueueSized(desc, size, n);
}

// Pictures in the game's memory lie in the PS4's tile layouts. The CPU can only change the layout once the GPU has finished what
// it writes there; blit/untile.comp and retile.comp do it on the GPU, in order with everything else, and nobody waits.
// BCPS_NATIVE_TILE=0: off.
typedef struct { // Par of blit/tile.glsl
	uint32_t bits, micro, thick, macro, pipe, bw, bh, banks, split, aspect, swizzle, array, pitch, height, mip_off, slice;
	uint32_t w, h, linear, mthick, bytes, pad[3];
} TilePar;
typedef struct { TilePar p; uint32_t img[8]; } TileItem;
static bool TileOk(const GcnTiling* tl) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_TILE") && *getenv("BCPS_NATIVE_TILE") == '0');
	return on && tl->samples == 1 && tl->bits >= 8 && tl->bits <= 128 && !(tl->bits & (tl->bits - 1)) && tl->thick && tl->size &&
	       (!tl->macro || ((tl->pipe == GCN_P2 || tl->pipe == GCN_P8_32x32_8x16 || tl->pipe == GCN_P8_32x32_16x16) && tl->bw && tl->bh && tl->banks && tl->split && tl->aspect));
}
static bool TileParOf(const GcnTiling* tl, bool linear, uint32_t mip, uint32_t z, uint32_t w, uint32_t h, TilePar* p) {
	if (!TileOk(tl) || mip >= 16 || !tl->mip_pitch[mip]) return false;
	const uint32_t b = tl->block ? 4 : 1, pitch = (tl->mip_pitch[mip] + b - 1) / b, height = (tl->mip_height[mip] + b - 1) / b;
	if (w > pitch || h > height) return false;
	const uint32_t macro = !linear && tl->macro && !(tl->micro_mips & (1u << mip));
	*p = (TilePar){tl->bits, tl->micro, tl->thick, macro, tl->pipe, tl->bw, tl->bh, tl->banks, tl->split, tl->aspect, tl->swizzle, tl->array,
	               pitch, height, tl->mip_offset[mip], z, w, h, linear, tl->macro ? (tl->thick < 4 ? tl->thick : 4) : tl->thick, tl->size, {0}};
	return true;
}
static int RegisterMapRange(const BcpsNativeDraw* d, uint64_t lo, uint64_t size, bool use_cache, char* err, size_t errlen);
static bool GuestOutMap(const BcpsNativeDraw* d, uint64_t lo, uint64_t size, char* err, size_t errlen);
static bool GuestOutMapGen(const BcpsNativeDraw* d, uint64_t lo, uint64_t size, uint64_t gen, char* err, size_t errlen);
// The mappings of the range, registered for the present draw or dispatch, join the batch.
static void MapsJoin(uint64_t lo, uint64_t size) {
	for (int ii = 0; ii < g_ndraw_maps; ii++) {
		const int i = g_draw_maps[ii];
		NMapCache* mc = &g.map_cache[i];
		if (!mc->on || !RangeOverlap(lo, size, mc->lo, mc->size)) continue;
		if (mc->batch_seq != g.batch.seq) {
			mc->batch_seq = g.batch.seq;
			if (g.batch.npend_map < MAP_CACHE_MAX) g.batch.pend_map[g.batch.npend_map++] = i, g.batch.conflict_ver_map++;
		}
		BatchAddBoCat(mc->bo.handle, 4);
	}
}
// Queues N parts between images and the surface of SIZE bytes at BASE, whose memory the caller has registered (RegisterMapRange,
// GuestOutMap). The caller does the bookkeeping of the images.
static const char* g_tile_who = "?";
static bool TileQueueRaw(bool out, uint64_t base, uint64_t size, const TileItem* it, int n) {
	static const CsProg pr[2] = {{kUntileCode, sizeof(kUntileCode) / 4, {UNTILE_RSRC1, UNTILE_RSRC2, UNTILE_RSRC3}, "untile"},
	                             {kRetileCode, sizeof(kRetileCode) / 4, {RETILE_RSRC1, RETILE_RSRC2, RETILE_RSRC3}, "retile"}};
	if (n <= 0 || n > BLIT_ITEMS_MAX || !size || size > 0xfffffff0ull) return false;
	uint32_t tab[1024] = {0}, wh[BLIT_ITEMS_MAX][2];
	for (int i = 0; i < n; i++) {
		uint32_t* const t = tab + i * 32;
		RawBufferDesc(base, (size + 3) & ~3ull, t + (out ? 8 : 0));
		memcpy(t + (out ? 0 : 8), it[i].img, 32);
		const uint32_t at = (uint32_t)n * 128 + (uint32_t)i * sizeof(TilePar);
		t[16] = at, t[18] = sizeof(TilePar);
		memcpy((uint8_t*)tab + at, &it[i].p, sizeof(TilePar));
		wh[i][0] = it[i].p.w, wh[i][1] = it[i].p.h;
	}
	const int prep = g_prep_slot;
	const bool ok = CsQueue(&pr[out], tab, (uint32_t)n * (128 + sizeof(TilePar)), 128, 64, (const uint32_t(*)[2])wh, n) > 0;
	g_prep_slot = prep;
	if (!ok) {
		g_tile_no++;
		return false;
	}
	MapsJoin(base, size);
	static int tlog = -1; // BCPS_NATIVE_TILE_LOG=FRAME: what is moved in that frame and the next
	if (tlog < 0) tlog = getenv("BCPS_NATIVE_TILE_LOG") ? atoi(getenv("BCPS_NATIVE_TILE_LOG")) : 0;
	if (tlog && g_frame_no >= (uint64_t)tlog && g_frame_no < (uint64_t)tlog + 2)
		for (int i = 0; i < n; i++)
			fprintf(stderr, "TILE-LOG f=%llu op=%llu %s %#llx+%#llx img=%#llx bits=%u micro=%u macro=%u arr=%u thick=%u bw=%u bh=%u banks=%u split=%u asp=%u swz=%u pitch=%u h=%u off=%#x z=%u %ux%u lin=%u by %s\n",
			        (unsigned long long)g_frame_no, (unsigned long long)g_op_seq, out ? "out" : "in", (unsigned long long)base, (unsigned long long)size,
			        (unsigned long long)(it[i].img[0]) << 8 | (unsigned long long)(it[i].img[1] & 0xff) << 40, it[i].p.bits, it[i].p.micro, it[i].p.macro, it[i].p.array,
			        it[i].p.thick, it[i].p.bw, it[i].p.bh, it[i].p.banks, it[i].p.split, it[i].p.aspect, it[i].p.swizzle, it[i].p.pitch, it[i].p.height, it[i].p.mip_off,
			        it[i].p.slice, it[i].p.w, it[i].p.h, it[i].p.linear, g_tile_who);
	if (out) (void)BatchNoteTarget(base, size), GWrite(base, size);
	if (out) g_tile_out += (uint64_t)n;
	else g_tile_in += (uint64_t)n;
	return true;
}
#define TileQueue(...) (g_tile_who = __func__, TileQueueRaw(__VA_ARGS__))

// BCPS_NATIVE_GPU_CLEAR=1: a live target's clear goes into the batch as a compute fill in front of the draw that asks
// for it: no wait for the batch, no CPU writes to the whole target. The draw gets a full barrier (epochs).
static void RawBufferDesc(uint64_t va, uint64_t size, uint32_t d[4]);
// JOINED: right behind another fill of the same target, nothing to wait for.
static bool ClearQueue(NTarget* t, uint64_t off, uint64_t bytes, const uint8_t* clr, uint32_t bpe, bool joined) {
	static int on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_GPU_CLEAR") && *getenv("BCPS_NATIVE_GPU_CLEAR") == '1';
	if (!on) return false;
	const uint64_t groups = bytes / 1024;
	uint32_t slot;
	if (g_pb.pending || !g.slots.cpu || !g.ib.cpu || bpe > 16 || 16 % bpe || (bytes & 1023) ||
	    (off & 255) || !groups || groups > (1u << 20) || off + bytes > t->bo.size || BlitNoRoom() ||
	    g.batch.ntgt > BATCH_TGT_MAX - 24 || (slot = SlotFind(g_prep_slot)) == BATCH_SLOTS) {
		static int left = 12;
		if (left > 0 && g.diag_frame > 8000) {
			left--;
			fprintf(stderr, "NATIVE-CLEAR no: %#llx kind=%d %ux%u off=%#llx bytes=%#llx bpe=%u bo=%#llx pend=%d room=%d ntgt=%d prep=%d\n",
			        (unsigned long long)t->guest_va, t->kind, t->width, t->height, (unsigned long long)off, (unsigned long long)bytes, bpe,
			        (unsigned long long)t->bo.size, (int)g_pb.pending, (int)BlitNoRoom(), (int)g.batch.ntgt, (int)g_prep_slot);
		}
		g_gclr_no++;
		return false;
	}
	uint8_t* const sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	const uint64_t sva = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE;
	const uint64_t code_va = SlotCode(sb, sva, kClearCode, sizeof(kClearCode) / 4), table_va = sva + P4G_SLOT_TABLE, fence_va = sva + P4G_SLOT_FENCE;
	if (!code_va) return false;
	uint32_t table[20] = {0};
	RawBufferDesc(t->bo.va + off, bytes, table);
	RawBufferDesc(table_va + 64, 16, table + 8);
	for (uint32_t i = 0; i < 16; i++) ((uint8_t*)(table + 16))[i] = clr[i % bpe];
	memcpy(sb + P4G_SLOT_TABLE, table, sizeof(table));
	SlotTableWhole(sb + P4G_SLOT_TABLE, sizeof(table));
	FlushCpu(sb + P4G_SLOT_TABLE, sizeof(table));
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	uint32_t ib[128], k = 0;
	if (t->hz_off && off >= t->hz_off) { // the depth unit's cache of it first
		ib[k++] = 3u << 30 | 0x46u << 8, ib[k++] = 0x2C;
		k += BatchCsBarrier(ib + k, fence_va + 0x20);
	} else if (!joined && (t->w_epoch == g_epoch || t->r_epoch == g_epoch)) k += BatchCsBarrier(ib, fence_va + 0x20);
	else {
		const uint32_t acq[8] = {3u << 30 | 6u << 16 | 0x58u << 8, 0x80000000u, 0xFFFFFFFFu, 0xFF, 0, 0, 0xA, 0xC3B1};
		memcpy(ib, acq, sizeof(acq)), k = 8;
	}
#define SH(reg, cnt) (ib[k++] = 3u << 30 | (uint32_t)(cnt) << 16 | 0x76u << 8 | 1u << 1, ib[k++] = BLIT_COMPUTE_SH(reg))
	SH(0xb830u, 2), ib[k++] = (uint32_t)(code_va >> 8), ib[k++] = (uint32_t)(code_va >> 40); // PGM
	SH(0xb848u, 2), ib[k++] = CLEAR_RSRC1, ib[k++] = CLEAR_RSRC2;
	SH(0xb8a0u, 1), ib[k++] = CLEAR_RSRC3;
	SH(0xb854u, 1), ib[k++] = 0;                                  // RESOURCE_LIMITS
	SH(0xb860u, 1), ib[k++] = 0;                                  // TMPRING_SIZE
	SH(0xb858u, 2), ib[k++] = 0xffffffffu, ib[k++] = 0xffffffffu; // STATIC_THREAD_MGMT_SE0/1
	SH(0xb864u, 2), ib[k++] = 0xffffffffu, ib[k++] = 0xffffffffu; // SE2/3
	SH(0xb810u, 3), ib[k++] = 0, ib[k++] = 0, ib[k++] = 0;        // START
	SH(0xb81cu, 3), ib[k++] = 64, ib[k++] = 1, ib[k++] = 1;       // NUM_THREAD
	SH(0xb900u, 2), ib[k++] = (uint32_t)table_va, ib[k++] = (uint32_t)(table_va >> 32);
#undef SH
	ib[k++] = 3u << 30 | 3u << 16 | 0x15u << 8 | 1u << 1; // DISPATCH_DIRECT
	ib[k++] = (uint32_t)groups, ib[k++] = 1, ib[k++] = 1, ib[k++] = 1u | 1u << 2 | 1u << 6;
	k += BatchCsEnd(ib + k, fence_va);
	while (k % 8) ib[k++] = 0xFFFF1000u;
	const uint64_t ib_off = g.batch.ib_bytes;
	if (ib_off + k * 4 > g.ib.size || !BatchNoteTarget(t->guest_va, TargetGuestSize(t))) {
		g_gclr_no++;
		return false;
	}
	memcpy((uint8_t*)g.ib.cpu + ib_off, ib, k * 4);
	FlushCpu((uint8_t*)g.ib.cpu + ib_off, k * 4);
	BatchAddBoCat(g.ib.handle, 0);
	BatchAddBoCat(g.slots.handle, 0);
	if (g_snap_bo.handle) BatchAddBoCat(g_snap_bo.handle, 0);
	BatchAddBoCat(t->bo.handle, 1);
	g.batch.ib_bytes += k * 4;
	g.batch.slot_used[slot] = true;
	g.batch.draw[g.batch.ndraws].op = g_op_seq;
	g.batch.draw[g.batch.ndraws].lane = 0;
	g.batch.draw[g.batch.ndraws++].slot = slot;
	GpuTs("clear", 0, 0, t, 0, 0, 0);
	t->r_epoch = t->w_epoch = g_epoch;
	g_gclr_n++;
	return true;
}

static void BlitNoteTarget(NTarget* t) {
	TargetUse(t);
	BatchAddBoCat(t->bo.handle, 1);
	(void)BatchNoteTarget(t->guest_va, TargetGuestSize(t)); // CPU access to the source must wait for the batch
}
static void BlitNoteImage(NImgCache* e) {
	const int i = (int)(e - g.img_cache);
	if (e->batch_seq != g.batch.seq) {
		e->batch_seq = g.batch.seq;
		if (g.batch.npend_img < IMG_CACHE_MAX) {
			g.batch.pend_img[g.batch.npend_img++] = i;
			g.batch.conflict_ver_img++;
		}
	}
	BatchAddBoCat(e->bo.handle, 3);
}

static void RangesAgain(void);
static void RangesDone(void);
// Everything the binding preparation marked as used by the current draw/dispatch joins the batch.
static void BatchNoteUsed(void) {
	for (int ii = 0; ii < g_ndraw_tgts; ii++) {
		const NTarget* t = &g.targets[g_draw_tgts[ii]];
		if (t->on && t->last_use == g.target_gen) BatchAddBoCat(t->bo.handle, 2);
	}
	for (int ii = 0; ii < g_ndraw_imgs; ii++) {
		const int i = g_draw_imgs[ii];
		if (!g.img_cache[i].on || g.img_cache[i].last_use != g.target_gen) continue;
		if (g.img_cache[i].batch_seq != g.batch.seq) {
			g.img_cache[i].batch_seq = g.batch.seq;
			if (g.batch.npend_img < IMG_CACHE_MAX) {
				g.batch.pend_img[g.batch.npend_img++] = i;
				g.batch.conflict_ver_img++;
			}
		}
		BatchAddOnce(&g.img_cache[i].bo_in, g.img_cache[i].bo.handle, 3);
	}
	RangesAgain();
	for (int ii = 0; ii < g_ndraw_maps; ii++) {
		const int i = g_draw_maps[ii];
		if (!g.map_cache[i].on || g.map_cache[i].last_use != g.target_gen) continue;
		if (g.map_cache[i].batch_seq != g.batch.seq) {
			g.map_cache[i].batch_seq = g.batch.seq;
			if (g.batch.npend_map < MAP_CACHE_MAX) {
				g.batch.pend_map[g.batch.npend_map++] = i;
				g.batch.conflict_ver_map++;
			}
		}
		BatchAddOnce(&g.map_cache[i].bo_in, g.map_cache[i].bo.handle, 4);
	}
	RangesDone();
	if (g.cp_enabled && !g_draw_cp_all) {
		for (int ii = 0; ii < g_ndraw_cpb; ii++) {
			const CpBuf* e = &g.cp_buf[g_draw_cpb[ii]];
			if (e->on && e->last_use == g.cp_gen) BatchAddBoCat(e->bo.handle, 5);
		}
		for (int ii = 0; ii < g_ndraw_cpi; ii++) {
			const CpImg* e = &g.cp_img[g_draw_cpi[ii]];
			if (e->on && e->last_use == g.cp_gen) BatchAddBoCat(e->bo.handle, 5);
		}
	} else if (g.cp_enabled) {
		for (int i = 0; i < g_cp_n; i++) {
			if (g.cp_buf[i].on && g.cp_buf[i].last_use == g.cp_gen) BatchAddBoCat(g.cp_buf[i].bo.handle, 5);
			if (g.cp_img[i].on && g.cp_img[i].last_use == g.cp_gen) BatchAddBoCat(g.cp_img[i].bo.handle, 5);
		}
	}
}

// A narrower T# view can sample a padded native target directly when the view and target round to the same
// microtile layout dimensions: gfx10 tiled addressing derives the row pitch from the rounded WIDTH/HEIGHT,
// so the hardware reads the target layout while sampling only the smaller coordinate range.
static bool PaddedTargetDirectOk(const NTarget* tg, uint32_t w, uint32_t h, uint32_t bpe) {
	if (!g.env_padded_direct || tg->kind != 0 || !tg->sw_mode || tg->bpe != bpe) return false;
	if (w >= tg->width || h > tg->height) return false;
	uint32_t bw = 0, bh = 0;
	if (!SwizzleBlockDims(tg->sw_mode, bpe, &bw, &bh)) return false;
	return RoundUpPow2(w, bw) == RoundUpPow2(tg->width, bw) &&
	       RoundUpPow2(h, bh) == RoundUpPow2(tg->height, bh);
}

// C5 (live path): a texture whose guest base is a native render target. `exact` is the fast direct-sampling
// case (T# width equals the allocated surface width). With exact=false only a strictly narrower T# view of a
// tiled colour target is matched; its texels are copied out through addrlib and retiled into a sampled shadow.
static void FindTargetsForImage(const BcpsNativeImage* img, NTarget** live_out, NTarget** padded_out) {
	if (live_out) *live_out = NULL;
	if (padded_out) *padded_out = NULL;
	if (!g.live_draw || !img || !img->base) return;
	if (g.env_nodirect) return;
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	const uint32_t type = t[3] >> 28, last_lvl = (t[3] >> 16) & 0xfu;
	const uint32_t tiling = (t[3] >> 20) & 0x1fu;
	const char* tip = g.env_trace_image;
	bool tlog = false;
	if (tip && *tip) {
		char gb[32];
		snprintf(gb, sizeof(gb), "%llx", (unsigned long long)img->base);
		tlog = strncmp(gb, tip, strlen(tip)) == 0;
	}
	if ((type != 9 && type != 8) || last_lvl || tl->levels != 1 || tl->block || tl->samples != 1 || tl->bits % 8) {
		if (tlog) fprintf(stderr, "NATIVE-IMG reject basic\n");
		return;
	}
	const uint32_t w = (t[2] & 0x3fffu) + 1, h = ((t[2] >> 14) & 0x3fffu) + 1;
	const uint32_t bpe = tl->bits / 8;
	const int va_bucket = (int)TargetVaBucket(img->base);
	NTarget* best = NULL;
	for (int ai = g_target_va_head[va_bucket]; ai >= 0; ai = g_target_va_next[ai]) {
		NTarget* tg = &g.targets[ai];
		if ((tg->kind != 0 && tg->kind != 1 && tg->kind != 2) || tg->guest_va != img->base) continue;
		if (tg->kind == 2 && tiling != 8 && tiling != 31) continue; // linear target BO only matches linear T#
		if (tg->bpe != bpe || tg->height < h || tg->samples > 1) continue;
		if (tl->width != w || tl->height != h) continue;
		// Several targets can share the base address when the game reuses the memory at another size (after a
		// level change the motion-blur velocity map sits where a full-size scene copy was). The texels are the
		// ones written last, so the target with the newest content wins, whatever its size.
		if (tg->width < w || (best && tg->content_gen <= best->content_gen)) continue;
		best = tg;
	}
	if (best) {
		if (best->width == w) {
			if (tlog) fprintf(stderr, "NATIVE-IMG HIT exact target kind=%u sw=%u %ux%u\n", best->kind, best->sw_mode,
			                  best->width, best->height);
			if (live_out) *live_out = best;
		} else if (PaddedTargetDirectOk(best, w, h, bpe)) {
			if (tlog) fprintf(stderr, "NATIVE-IMG HIT padded direct target kind=%u sw=%u %ux%u view %ux%u\n",
			                  best->kind, best->sw_mode, best->width, best->height, w, h);
			if (live_out) *live_out = best;
		} else if (padded_out && (best->kind == 0 || best->kind == 1)) {
			if (tlog) fprintf(stderr, "NATIVE-IMG HIT padded target kind=%u sw=%u %ux%u\n", best->kind, best->sw_mode,
			                  best->width, best->height);
			*padded_out = best;
		}
	}
	if (tlog && live_out && !*live_out && (!padded_out || !*padded_out))
		fprintf(stderr, "NATIVE-IMG no target match\n");
}

static NTarget* LiveTargetForImage(const BcpsNativeImage* img) {
	NTarget* live = NULL;
	FindTargetsForImage(img, &live, NULL);
	return live;
}

// Prepare a sampled gfx10 view for a padded colour target: linearize the top-left w x h view out of the
// target's gfx10 (addrlib) layout, lay it out as a sampled image matching the T# view, and cache it until the
// target's texels change. Returns 0 when the descriptor was written to table[slot], -1 with err.
static uint64_t DepthGen(const NTarget* t) { return t->kind == 1 && t->z_same == t->content_gen ? t->z_gen : t->content_gen; }
static uint64_t ViewGen(NTarget* t) {
	if (t->w_sync != g_sync || t->sync_last != t->content_gen) return DepthGen(t);
	if (!t->sync_gen) t->sync_gen = DepthGen(t); // the first read since it was written
	return t->sync_gen;
}
static void NoteWritten(NTarget* t, bool stencil_only) { // by the present draw
	const bool open = t->w_sync == g_sync && t->sync_last == t->content_gen;
	if (t->hz_gen == t->content_gen) t->hz_gen = g.content_gen + 1; // the draw keeps the HTILE right
	if (stencil_only) {
		if (t->z_same != t->content_gen) t->z_gen = t->content_gen;
		t->z_same = ++g.content_gen;
		if (open) t->sync_last = t->z_same;
		t->content_gen = t->z_same;
		return;
	}
	if (!open) t->sync_gen = t->b_sync = 0;
	t->sync_last = t->content_gen = ++g.content_gen;
}
static int PrepareTargetView(const BcpsNativeImage* img, NTarget* tg, uint8_t* table, char* err,
                             size_t errlen) {
	const double tv0 = NowUs();
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	const uint32_t w = (t[2] & 0x3fffu) + 1, h = ((t[2] >> 14) & 0x3fffu) + 1, bpe = tl->bits / 8;
	const uint64_t view_bytes = (uint64_t)w * h * bpe;
	if (!w || !h || !bpe || tg->width < w || tg->height < h || tg->bpe != bpe ||
	    view_bytes > 512ull * 1024 * 1024) {
		SetErr(err, errlen, "target view slot %d: T# %ux%u bpe %u does not fit target %ux%u bpe %u", img->slot, w,
		       h, bpe, tg->width, tg->height, tg->bpe);
		return -1;
	}
	if (!g.surface_linear_fn) {
		SetErr(err, errlen, "image slot %d: no ps4aco_surface_linearize function", img->slot);
		return -1;
	}
	if (!g.texture_fn) {
		SetErr(err, errlen, "image slot %d: no ps4aco_texture function", img->slot);
		return -1;
	}
	// Target-view cache entries are keyed only by geometry; their content state is tracked with the target's
	// backing BO handle and content generation so a refreshed target reuses the same BO and cache slot.
	const uint64_t hash = 0x74a9e7c0d1f3b5a1ull;
	NImgCache* stale = CacheFind(img->base, t, tl, hash);
	if (stale && stale->target_view && stale->target_handle == tg->bo.handle &&
	    stale->view_gen == ViewGen(tg)) {
		TargetUse(tg); // the copy is read, not the target: later draws into that need not wait for this one
		if (stale->tv_desc_ready) {
			memcpy(table + P4G_BIND_AT(img->slot), stale->tv_desc, 32);
			g.dbg_hit++;
			g.st.hits++;
			g.st.tv_hits++;
			const uint64_t hdt = (uint64_t)(NowUs() - tv0);
			g.st.tv_us += hdt;
			g_p_tv_hit_us += hdt;
			return 0;
		}
		uint32_t desc[8];
		const char* why = Gfx10Image(t, desc, stale->bo.va, stale->sw_mode, stale->addrlib, GuestOk);
		if (why) {
			SetErr(err, errlen, "image slot %d (target view cache): %s", img->slot, why);
			return -1;
		}
		memcpy(stale->tv_desc, desc, sizeof(desc));
		stale->tv_desc_ready = true;
		g.dbg_hit++;
		g.st.hits++;
		g.st.tv_hits++;
		const uint64_t hdt = (uint64_t)(NowUs() - tv0);
		g.st.tv_us += hdt;
		g_p_tv_hit_us += hdt;
		memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
		return 0;
	}
	if (stale && stale->target_view && stale->bo.size && stale->addrlib && stale->size && stale->size <= stale->bo.size &&
	    (tg->kind == 0 || (tg->kind == 1 && tg->bpe == 4 && BlitDepthOn())) && BlitSite(1)) {
		const BlitItem it = {tg->bo.va, stale->bo.va, tg->width, tg->height, tg->sw_mode, w, h, 1, 0, stale->sw_mode};
		uint32_t desc[8];
		const char* why = Gfx10Image(t, desc, stale->bo.va, stale->sw_mode, stale->addrlib, GuestOk);
		const int q = why ? 0 : BlitQueue(&it, 1, bpe);
		if (q > 0) {
			BlitNoteTarget(tg);
			BlitNoteImage(stale);
			// The same view copied again in one frame: said for the first 40 of them.
			static uint64_t vf[64], vb[64];
			static int      said;
			const int       vi = (int)(tg->guest_va >> 16 & 63);
			if (vf[vi] == g_frame_no && vb[vi] == tg->guest_va && said < 200 && g_frame_no > 1500)
				said++, fprintf(stderr, "NATIVE-VIEW-AGAIN frame=%llu draw#%llu %#llx %ux%u view %ux%u bpe=%u kind=%u sw=%u gen %llu -> %llu sync %llu -> %llu by dc=%x sc=%x clear=%u %08x %08x\n",
				                (unsigned long long)g_frame_no, (unsigned long long)g.st.draws, (unsigned long long)tg->guest_va, tg->width, tg->height, w, h, bpe, tg->kind,
				                tg->sw_mode, (unsigned long long)stale->view_gen, (unsigned long long)ViewGen(tg), (unsigned long long)tg->w_sync, (unsigned long long)g_sync, tg->z_why[0], tg->z_why[1], tg->z_why[2], tg->z_why[3], tg->z_why[4]);
			vf[vi] = g_frame_no, vb[vi] = tg->guest_va;
			stale->view_gen = ViewGen(tg);
			stale->target_handle = tg->bo.handle;
			memcpy(stale->tv_desc, desc, sizeof(desc));
			stale->tv_desc_ready = true;
			CacheMarkUsed(stale);
			g.st.tv_misses++;
			const uint64_t dt = (uint64_t)(NowUs() - tv0);
			g.st.tv_us += dt;
			g_p_tv_miss_us += dt;
			memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
			return 0;
		}
		g_blit_fail++;
	}
	if (&g_tl_on && g_tl_on)
		fprintf(stderr, "TL-VIEW tg=%#llx %ux%u bpe=%u kind=%u sw=%u view=%#llx %ux%u/%u type=%u stale=%d\n", (unsigned long long)tg->guest_va,
		        tg->width, tg->height, tg->bpe, tg->kind, tg->sw_mode, (unsigned long long)img->base, w, h, bpe, (unsigned)(img->sharp[3] >> 28), stale != NULL);
	if (BatchOverlapsPending(tg->guest_va, TargetGuestSize(tg))) {
		if (FlushBatch(err, errlen)) return -1;
		stale = CacheFind(img->base, t, tl, hash);
	}
	// Everything below reads the target BO on the CPU (linearize / retile). Finalizing a waited-for batch may
	// have dropped cache entries, so look the stale view up again.
	if (AsyncDynTargetRead(tg)) stale = CacheFind(img->base, t, tl, hash);
	if (stale && !stale->target_view) stale = NULL;
	TgDiagAdd(g_tvdiag, &g_tvdiag_n, tg->width, tg->height, w, h, bpe, tg->kind, tg->sw_mode,
	          (uint32_t)img->slot);
	char terr[256] = "";
	const int lin_kind = tg->kind == 1 ? (tg->depth_stencil ? 2 : 0) : 1;
	uint64_t shadow = 0;
	bool addrlib = false;
	NImgCache* tv_entry = NULL;
	uint8_t* lin = NULL;
	uint64_t size = 0;
	unsigned align = 0, sw_mode = 0;
	void* sw = NULL;
	bool direct_done = false;
	// One-step target-view retile: raw target layout -> sampled view layout in one pass. This avoids the
	// packed linear intermediate (and its roughly double memory traffic) for large views; small or
	// unsupported cases keep the two-step path below.
	if (stale && g.target_view_fn && stale->bo.size && view_bytes >= 128u * 1024u) {
		const double tvq0 = NowUs();
		int qr = g.target_view_fn(lin_kind, tg->width, tg->height, tg->bpe, w, h, tg->bo.cpu, tg->bo.size, NULL, 0,
		                          &sw_mode, &size, &align, terr, sizeof(terr));
		g_p_tv_tex_us += (uint64_t)(NowUs() - tvq0);
		if (qr < 0) {
			SetErr(err, errlen, "image slot %d: ps4aco_target_view_into (layout): %s", img->slot,
			       terr[0] ? terr : "bad layout");
			return -1;
		}
		if (qr == 1 && size && sw_mode <= 31 && align && align <= 65536 && stale->bo.size >= size) {
			if (g.batch.ndraws && IN_BATCH(stale->batch_seq) && FlushBatch(err, errlen)) return -1;
			static int tv_verify = -1;
			if (tv_verify < 0) tv_verify = getenv("BCPS_NATIVE_TV_VERIFY") && *getenv("BCPS_NATIVE_TV_VERIFY") == '1';
			if (tv_verify) memset(stale->bo.cpu, 0, (size_t)size);
			const double cp0 = NowUs();
			const int dr = g.target_view_fn(lin_kind, tg->width, tg->height, tg->bpe, w, h, tg->bo.cpu,
			                                tg->bo.size, stale->bo.cpu, stale->bo.size, &sw_mode, &size,
			                                &align, terr, sizeof(terr));
			const double cpw = NowUs();
			if (dr == 0) {
				g_p_tv_write_us += (uint64_t)(cpw - cp0);
				if (!g.env_cache_uswc) FlushCpu(stale->bo.cpu, stale->bo.size);
				g_p_tv_flush_us += (uint64_t)(NowUs() - cpw);
				g_p_tv_copy_us += (uint64_t)(cpw - cp0);
				stale->size = size;
				stale->sw_mode = sw_mode;
				stale->addrlib = true;
				stale->view_gen = ViewGen(tg);
				stale->target_handle = tg->bo.handle;
				CacheMarkUsed(stale);
				stale->tv_desc_ready = false;
				tv_entry = stale;
				shadow = stale->bo.va;
				addrlib = true;
				direct_done = true;
				g.dbg_miss++;
				g.st.misses++;
				g.st.tv_misses++;
				if (tv_verify) {
					if (!g.tv_lin || g.tv_lin_cap < (size_t)view_bytes) {
						uint8_t* nb = (uint8_t*)realloc(g.tv_lin, (size_t)view_bytes);
						if (nb) { g.tv_lin = nb; g.tv_lin_cap = (size_t)view_bytes; }
					}
					char verr[256] = "";
					int lr = g.surface_linear_fn(lin_kind, tg->width, tg->height, tg->bpe, w, h, tg->bo.cpu,
					                              tg->bo.size, g.tv_lin, verr, sizeof(verr));
					if (lr && tg->kind == 1)
						lr = g.surface_linear_fn(tg->depth_stencil ? 0 : 2, tg->width, tg->height, tg->bpe, w, h,
						                         tg->bo.cpu, tg->bo.size, g.tv_lin, verr, sizeof(verr));
					uint8_t* tmp = (uint8_t*)calloc(1, (size_t)size);
					unsigned vsw = 0, valn = 0;
					uint64_t vsz = 0;
					int tr = (lr || !tmp) ? -1 :
					         g.texture_into_fn(w, h, 1, 1, bpe, 0, 0, g.tv_lin, tmp, (size_t)size, &vsw, &vsz, &valn,
					                           verr, sizeof(verr));
					if (tr || vsw != sw_mode || vsz != size || memcmp(tmp, stale->bo.cpu, (size_t)size) != 0) {
						fprintf(stderr, "NATIVE-TVERIFY MISMATCH slot=%d tg=%ux%u view=%ux%u bpe=%u kind=%d tr=%d lr=%d sw=%u/%u err=%s\n",
						        img->slot, tg->width, tg->height, w, h, bpe, lin_kind, tr, lr, vsw, sw_mode,
						        verr);
					}
					free(tmp);
				}
			} else if (dr != 2) {
				SetErr(err, errlen, "image slot %d: ps4aco_target_view_into: %s", img->slot,
				       terr[0] ? terr : "failed");
				return -1;
			}
		}
	}
	if (!direct_done) {
		if (!g.tv_lin || g.tv_lin_cap < (size_t)view_bytes) {
			uint8_t* nb = (uint8_t*)realloc(g.tv_lin, (size_t)view_bytes);
			if (!nb) {
				SetErr(err, errlen, "image slot %d: out of memory for target view (%llu bytes)", img->slot,
				       (unsigned long long)view_bytes);
				return -1;
			}
			g.tv_lin = nb;
			g.tv_lin_cap = (size_t)view_bytes;
		}
		lin = g.tv_lin;
		// kind 0/1 are depth (with/without stencil plane), kind 2 is colour in ps4_aco's enum. A padded view
		// of a native depth target is linearized with the matching depth layout, then retiled as the sampled T#.
		const double tvlin0 = NowUs();
		int lin_rc = g.surface_linear_fn(lin_kind, tg->width, tg->height, tg->bpe, w, h, tg->bo.cpu, tg->bo.size, lin,
		                                 terr, sizeof(terr));
		if (lin_rc && tg->kind == 1) {
			lin_rc = g.surface_linear_fn(tg->depth_stencil ? 0 : 2, tg->width, tg->height, tg->bpe, w, h, tg->bo.cpu,
			                             tg->bo.size, lin, terr, sizeof(terr));
		}
		g_p_tv_lin_us += (uint64_t)(NowUs() - tvlin0);
		if (lin_rc) {
			SetErr(err, errlen, "image slot %d: ps4aco_surface_linearize(kind %d): %s", img->slot, lin_kind,
			       terr[0] ? terr : "failed");
			return -1;
		}
		g.dbg_miss++;
		g.st.misses++;
		g.st.tv_misses++;
	}
	if (!direct_done && stale && g.texture_into_fn && stale->bo.size) {
		const double tex0 = NowUs();
		int tr = g.texture_into_fn(w, h, 1, 1, bpe, 0, 0, lin, NULL, 0, &sw_mode, &size, &align, terr,
		                           sizeof(terr));
		g_p_tv_tex_us += (uint64_t)(NowUs() - tex0);
		if (tr < 0) {
			SetErr(err, errlen, "image slot %d: ps4aco_texture_into (layout): %s", img->slot,
			       terr[0] ? terr : "bad layout");
			return -1;
		}
		if (tr == 1 && size && sw_mode <= 31 && align && align <= 65536 && stale->bo.size >= size) {
			if (g.batch.ndraws && IN_BATCH(stale->batch_seq) && FlushBatch(err, errlen)) return -1;
			const double cp0 = NowUs();
			tr = g.texture_into_fn(w, h, 1, 1, bpe, 0, 0, lin, stale->bo.cpu, stale->bo.size, &sw_mode, &size,
			                       &align, terr, sizeof(terr));
			const double cpw = NowUs();
			g_p_tv_write_us += (uint64_t)(cpw - cp0);
			if (tr != 0) {
				SetErr(err, errlen, "image slot %d: ps4aco_texture_into: %s", img->slot,
				       terr[0] ? terr : "bad layout");
				return -1;
			}
			if (!g.env_cache_uswc) FlushCpu(stale->bo.cpu, stale->bo.size);
			g_p_tv_flush_us += (uint64_t)(NowUs() - cpw);
			g_p_tv_copy_us += (uint64_t)(NowUs() - cp0);
			stale->size = size;
			stale->sw_mode = sw_mode;
			stale->addrlib = true;
			stale->view_gen = ViewGen(tg);
			stale->target_handle = tg->bo.handle;
			CacheMarkUsed(stale);
			stale->tv_desc_ready = false;
			tv_entry = stale;
			shadow = stale->bo.va;
			addrlib = true;
			direct_done = true;
		}
	}
	if (!direct_done) {
		const double tvtex0 = NowUs();
		const int tr = g.texture_fn(w, h, 1, 1, bpe, 0, 0, lin, &sw, &size, &sw_mode, &align, terr,
		                            sizeof(terr));
		g_p_tv_tex_us += (uint64_t)(NowUs() - tvtex0);
		if (tr || !sw || !size || sw_mode > 31 || !align || align > 65536) {
			free(sw);
			SetErr(err, errlen, "image slot %d: ps4aco_texture (target view): %s", img->slot,
			       terr[0] ? terr : "bad layout");
			return -1;
		}
		if (stale && stale->bo.size >= size) {
			// Same geometry on a new target content generation: overwrite the cached BO in place.
			if (g.batch.ndraws && IN_BATCH(stale->batch_seq) && FlushBatch(err, errlen)) {
				free(sw);
				return -1;
			}
			const double tvc0 = NowUs();
			memcpy(stale->bo.cpu, sw, (size_t)size);
			free(sw);
			if (!g.env_cache_uswc) FlushCpu(stale->bo.cpu, stale->bo.size);
			g_p_tv_copy_us += (uint64_t)(NowUs() - tvc0);
			stale->size = size;
			stale->sw_mode = sw_mode;
			stale->addrlib = true;
			stale->view_gen = ViewGen(tg);
			stale->target_handle = tg->bo.handle;
			CacheMarkUsed(stale);
			stale->tv_desc_ready = false;
			tv_entry = stale;
			shadow = stale->bo.va;
			addrlib = true;
		} else {
			if (stale) {
				// Geometry changed or the old BO is too small: drop the stale entry before storing a new one.
				// A pending batch may still sample its BO, and the release recycles that BO/VA.
				if (g.batch.ndraws && IN_BATCH(stale->batch_seq) && FlushBatch(err, errlen)) {
					free(sw);
					return -1;
				}
				int old_slot = (int)(stale - g.img_cache);
				CacheUnlink(old_slot);
				CacheReleaseEntry(stale);
				memset(stale, 0, sizeof(*stale));
				stale->slab = -1;
			}
			const double tvc0 = NowUs();
			const int cr = CacheStore(img->base, t, tl, hash, sw, size, sw_mode, true, true, ViewGen(tg),
			                          tg->bo.handle, &shadow, err, errlen);
			if (cr < 0) {
				free(sw);
				return -1;
			}
			g_p_tv_copy_us += (uint64_t)(NowUs() - tvc0);
			if (cr == 0) {
				free(sw);
				addrlib = true;
			} else {
				NBo sh_local;
				if (NewShadow(size, &sh_local, err, errlen)) {
					free(sw);
					return -1;
				}
				NBo* sh = &g.dyn[g.ndyn - 1];
				memcpy(sh->cpu, sw, (size_t)size);
				free(sw);
				FlushCpu(sh->cpu, sh->size);
				shadow = sh->va;
				addrlib = true;
			}
		}
	}
	TargetSample(tg);
	uint32_t desc[8];
	const char* why = Gfx10Image(t, desc, shadow, sw_mode, addrlib, GuestOk);
	if (why) {
		SetErr(err, errlen, "image slot %d (target view): %s", img->slot, why);
		return -1;
	}
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	if (tv_entry && tv_entry->target_view) {
		memcpy(tv_entry->tv_desc, desc, sizeof(desc));
		tv_entry->tv_desc_ready = true;
	} else {
		NImgCache* ne = CacheFind(img->base, t, tl, hash);
		if (ne && ne->target_view) {
			memcpy(ne->tv_desc, desc, sizeof(desc));
			ne->tv_desc_ready = true;
		}
	}
	if (g.env_trace)
		fprintf(stderr, "NATIVE-VIEW slot=%d guest=%#llx target=%ux%u view=%ux%u bpe=%u sw=%u size=%llu\n",
		        img->slot, (unsigned long long)img->base, tg->width, tg->height, w, h, bpe, sw_mode,
		        (unsigned long long)size);
	g_p_tv_miss_us += (uint64_t)(NowUs() - tv0);
	g.st.tv_us += (uint64_t)(NowUs() - tv0);
	return 0;
}

// Diagnostic (BCPS_NATIVE_DIRECT_DEBUG=1): before sampling a live target directly, overwrite its content with
// the logical texels of the captured guest image (detiled with the T# tiling, then laid out with the target's
// own swizzle), so a direct-sampled draw must match the CPU-fallback draw. Used offline to validate the
// direct target descriptor and layout independently of earlier draws' persistent-target contents.
static int DebugFillDirectTarget(const BcpsNativeDraw* d, const BcpsNativeImage* img, NTarget* live, char* err, size_t errlen) {
	if (!g.env_direct_debug) return 0;
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	const uint32_t tiling = (t[3] >> 20) & 0x1fu, type = t[3] >> 28;
	if ((tiling == 8 || tiling == 31) || type != 9 || tl->block || tl->levels != 1 || tl->samples != 1 ||
	    tl->bits % 8 || live->kind != 0) {
		if (g.env_trace)
			fprintf(stderr, "NATIVE-DIRECT-DEBUG skip guest=%#llx tiling=%u type=%u block=%u levels=%u samples=%u bits=%u kind=%u\n",
			        (unsigned long long)img->base, tiling, type, tl->block, tl->levels, tl->samples, tl->bits,
			        live->kind);
		return 0;
	}
	const uint32_t w = tl->width, h = tl->height, bpe = tl->bits / 8;
	if (w != live->width || h > live->height || bpe != live->bpe) {
		SetErr(err, errlen, "direct debug: T# %ux%u bpe %u does not fit target %ux%u bpe %u", w, h, bpe,
		       live->width, live->height, live->bpe);
		return -1;
	}
	if (!CanRead(d, img->base, tl->size)) {
		SetErr(err, errlen, "direct debug: guest image not readable");
		return -1;
	}
	uint8_t* lin = malloc((size_t)w * h * bpe);
	if (!lin) {
		SetErr(err, errlen, "direct debug: out of memory");
		return -1;
	}
	const uint8_t* tiled = (const uint8_t*)(uintptr_t)img->base;
	for (uint32_t y = 0; y < h; y++)
		for (uint32_t x = 0; x < w; x++) {
			const uint32_t off = GcnTiledOffset(tl, 0, x, y, 0);
			if (off + bpe > tl->size) {
				free(lin);
				SetErr(err, errlen, "direct debug: texel outside image");
				return -1;
			}
			memcpy(lin + ((size_t)y * w + x) * bpe, tiled + off, bpe);
		}
	void* sw = NULL;
	uint64_t size = 0;
	unsigned align = 0, sw_mode = 0;
	char terr[256] = "";
	if (!g.texture_fn) {
		free(lin);
		SetErr(err, errlen, "direct debug: no ps4aco_texture function");
		return -1;
	}
	const int tr = g.texture_fn(w, h, 1, 1, bpe, 0, 0, lin, &sw, &size, &sw_mode, &align, terr, sizeof(terr));
	free(lin);
	if (tr || !sw || sw_mode != live->sw_mode || size > live->bo.size || size != live->size) {
		free(sw);
		SetErr(err, errlen, "direct debug: texture layout sw_mode %u size %llu vs target sw_mode %u size %llu (%s)", sw_mode,
		       (unsigned long long)size, live->sw_mode, (unsigned long long)live->size, terr);
		return -1;
	}
	AsyncDynTargetRead(live);
	memcpy(live->bo.cpu, sw, (size_t)size);
	FlushCpu(live->bo.cpu, live->bo.size);
	free(sw);
	if (g.env_trace)
		fprintf(stderr, "NATIVE-DIRECT-DEBUG fill guest=%#llx va=%#llx %ux%u bpe=%u sw_mode=%u size=%llu\n",
		        (unsigned long long)img->base, (unsigned long long)live->bo.va, w, h, bpe, sw_mode,
		        (unsigned long long)size);
	return 0;
}

typedef struct {
	uint32_t width, height, layers, pitch, hw_pitch, bpe;
	uint64_t src_bytes, dst_bytes;
} NLinearPitchCopy;

// A linear PS4 image can declare a row pitch that is not the 256-byte aligned pitch gfx10.1 assumes.
// gfx10 has no pitch register for linear images, so realign it row by row into a tight shadow copy.
// Returns true when such a copy is needed and fills g (if non-NULL).
static bool LinearPitchCopyGeom(const uint32_t t[8], const GcnTiling* tl, NLinearPitchCopy* g) {
	const uint32_t tiling = (t[3] >> 20) & 0x1fu;
	if (tiling != 8 && tiling != 31) return false;
	const uint32_t base_lvl = (t[3] >> 12) & 0xfu, last_lvl = (t[3] >> 16) & 0xfu;
	if (base_lvl || last_lvl || tl->levels != 1 || tl->block || tl->samples != 1 || !tl->bits ||
	    tl->bits % 8)
		return false;
	const uint32_t type = t[3] >> 28;
	if (type != 9 && type != 10 && type != 12 && type != 13) return false;
	const uint32_t w = (t[2] & 0x3fffu) + 1, h = ((t[2] >> 14) & 0x3fffu) + 1;
	const uint32_t pitch = ((t[4] >> 13) & 0x3fffu) + 1;
	const uint32_t bpe = tl->bits / 8;
	if (!w || !h || !bpe || !pitch || pitch < w) return false;
	const uint32_t hw_pitch = (w * bpe + 255u) / 256u * 256u / bpe;
	if (pitch == hw_pitch) return false;
	const uint32_t layers = type == 10 ? (t[4] & 0x1fffu) + 1
	                        : (type == 12 || type == 13) ? ((t[5] >> 13) & 0x1fffu) + 1
	                                                     : 1;
	const uint64_t src_bytes = (uint64_t)pitch * h * bpe * layers;
	const uint64_t dst_bytes = (uint64_t)hw_pitch * h * bpe * layers;
	if (src_bytes > 512ull * 1024 * 1024 || dst_bytes > 512ull * 1024 * 1024) return false;
	if (g) {
		g->width = w;
		g->height = h;
		g->layers = layers;
		g->pitch = pitch;
		g->hw_pitch = hw_pitch;
		g->bpe = bpe;
		g->src_bytes = src_bytes;
		g->dst_bytes = dst_bytes;
	}
	return true;
}

// Live colour targets of a layered image (cubemap / 2D array) are rendered into separate per-slice native
// BOs keyed by the slice's guest base. The sampled fallback packs every slice from guest memory, which does
// not contain the native target texels, so replace matching slices with a linearized view of the live target.
static NTarget* LiveArrayTarget(uint64_t guest, uint32_t w, uint32_t h, uint32_t bpe) {
	NTarget* best = NULL; // the newest content, as in FindTargetsForImage
	for (int ai = 0; ai < g.ntargets_active; ai++) {
		NTarget* t = &g.targets[g.targets_active[ai]];
		if (t->kind != 0 || !t->bo.cpu || t->guest_va != guest) continue;
		if (t->width < w || t->height < h || t->bpe != bpe) continue;
		if (!best || t->content_gen > best->content_gen) best = t;
	}
	return best;
}

static void LiveArrayTargetMix(const BcpsNativeImage* img, uint32_t w, uint32_t h, uint32_t bpe,
                               uint64_t guest_stride, uint64_t* mix, uint32_t* count) {
	const GcnTiling* tl = &img->tiling;
	if (tl->layers < 2 || tl->layers > 4096 || !guest_stride) return;
	// Scan active targets once instead of scanning the whole target table for every array layer.
	const uint64_t base = img->base;
	const uint64_t span = guest_stride * (uint64_t)tl->layers;
	if (base + span < base) return;
	for (int ai = 0; ai < g.ntargets_active; ai++) {
		NTarget* t = &g.targets[g.targets_active[ai]];
		if (t->kind != 0 || !t->bo.cpu) continue;
		if (t->width < w || t->height < h || t->bpe != bpe) continue;
		if (t->guest_va < base || t->guest_va >= base + span) continue;
		const uint64_t delta = t->guest_va - base;
		if (delta % guest_stride) continue;
		const uint64_t z = delta / guest_stride;
		if (z >= tl->layers) continue;
		*mix = (*mix ^ (t->content_gen + 0x9e3779b97f4a7c15ull + ((uint64_t)z << 40))) * 0x9e3779b97f4a7c15ull;
		(*count)++;
	}
}

static int InjectLiveArrayTargets(const BcpsNativeImage* img, uint8_t* lin, uint32_t w, uint32_t h, uint32_t bpe,
                                  uint32_t layers, uint64_t packed_layer_bytes, uint64_t guest_stride,
                                  char* err, size_t errlen) {
	if (!g.surface_linear_fn) {
		SetErr(err, errlen, "image slot %d: live layered image but no ps4aco_surface_linearize function", img->slot);
		return -1;
	}
	const uint64_t need = (uint64_t)w * h * bpe;
	uint8_t* tmp = NULL;
	for (uint32_t z = 0; z < layers; z++) {
		NTarget* t = LiveArrayTarget(img->base + (uint64_t)z * guest_stride, w, h, bpe);
		if (!t) continue;
		if (!tmp) {
			tmp = malloc((size_t)need ? (size_t)need : 1);
			if (!tmp) {
				SetErr(err, errlen, "out of memory for live layered target view");
				return -1;
			}
		}
		char terr[256] = "";
		AsyncDynTargetRead(t); // CPU linearize of a live slice target the pending batch may still be rendering
		if (g.surface_linear_fn(1, t->width, t->height, t->bpe, w, h, t->bo.cpu, t->bo.size, tmp, terr,
		                        sizeof(terr))) {
			free(tmp);
			SetErr(err, errlen, "image slot %d layer %u: target linearize: %s", img->slot, z,
			       terr[0] ? terr : "failed");
			return -1;
		}
		memcpy(lin + (uint64_t)z * packed_layer_bytes, tmp, (size_t)need);
		TargetUse(t);
	}
	free(tmp);
	return 0;
}

// ---- BCPS_NATIVE_LAYER_INC: incremental update of layered images with live slices ----------------------------
// A cubemap / 2D array whose slices are live render targets misses the image cache every time one slice is
// rendered into (the signature mixes the slices' content_gen). Rebuilding the whole gfx10 array for that costs
// a full detile + linearize + addrlib pass per dispatch although usually one slice changed. When the cached BO
// was built from the same image and only live slices have new content, rewrite just those slices in place.

typedef struct {
	uint32_t w, h, bpe, layers;
	int      state; // 1: one-slice layout equals the array slice, 2: it does not
	unsigned sw_mode;
	uint64_t slice;
} LincLayoutMemo;
static LincLayoutMemo g_linc_layout[8];
static int            g_linc_layout_n, g_linc_layout_next;
static int            g_linc_mismatch_prints;

// The slice stride of an addrlib array is not derived from a formula here: the layout of an array of N slices
// and of a single slice is produced by ps4aco_texture, and the incremental path is only allowed for a geometry
// where, for an element-unique test pattern, every slice of the array is byte-identical to the one-slice
// layout of that slice's data (same swizzle mode, same size). That fixes both the slice offset (z * size / N)
// and the assumption that addrlib's XOR swizzle does not depend on the slice index. Decided once per geometry.
static bool LincLayout(uint32_t w, uint32_t h, uint32_t bpe, uint32_t layers, unsigned* sw_mode, uint64_t* slice) {
	for (int i = 0; i < g_linc_layout_n; i++) {
		const LincLayoutMemo* m = &g_linc_layout[i];
		if (m->w == w && m->h == h && m->bpe == bpe && m->layers == layers) {
			*sw_mode = m->sw_mode;
			*slice = m->slice;
			return m->state == 1;
		}
	}
	LincLayoutMemo m = {w, h, bpe, layers, 2, 0, 0};
	const uint64_t per = (uint64_t)w * h * bpe, total = per * layers;
	uint8_t* pat = NULL;
	void* sw = NULL;
	void* sw1 = NULL;
	if (g.texture_fn && total && total <= 64ull * 1024 * 1024 && (pat = malloc((size_t)total))) {
		uint64_t x = 0x9e3779b97f4a7c15ull ^ ((uint64_t)w << 32 | h);
		for (uint64_t o = 0; o < total; o += 8) {
			x += 0x9e3779b97f4a7c15ull;
			uint64_t v = x;
			v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
			v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
			v ^= v >> 31;
			memcpy(pat + o, &v, total - o < 8 ? (size_t)(total - o) : 8);
		}
		uint64_t size = 0, size1 = 0;
		unsigned smode = 0, smode1 = 0, align = 0;
		char terr[128] = "";
		if (!g.texture_fn(w, h, layers, 1, bpe, 0, 0, pat, &sw, &size, &smode, &align, terr, sizeof(terr)) && sw &&
		    size && size % layers == 0 && smode <= 31) {
			const uint64_t sl = size / layers;
			bool same = true;
			for (uint32_t z = 0; z < layers && same; z++) {
				free(sw1);
				sw1 = NULL;
				same = !g.texture_fn(w, h, 1, 1, bpe, 0, 0, pat + (uint64_t)z * per, &sw1, &size1, &smode1, &align,
				                     terr, sizeof(terr)) &&
				       sw1 && size1 == sl && smode1 == smode && !memcmp(sw1, (const uint8_t*)sw + z * sl, (size_t)sl);
				if (!same) {
					uint64_t off = ~(uint64_t)0;
					if (sw1 && size1 == sl)
						for (uint64_t o = 0; o < sl; o++)
							if (((const uint8_t*)sw1)[o] != ((const uint8_t*)sw)[z * sl + o]) {
								off = o;
								break;
							}
					fprintf(stderr,
					        "NATIVE-LINC-LAYOUT %ux%u bpe=%u layers=%u: array sw=%u size=%llu, one-layer sw=%u size=%llu, "
					        "slice=%llu, first differing slice z=%u byte offset=%lld\n",
					        w, h, bpe, layers, smode, (unsigned long long)size, smode1, (unsigned long long)size1,
					        (unsigned long long)sl, z, off == ~(uint64_t)0 ? -1ll : (long long)off);
				}
			}
			if (same) {
				m.state = 1;
				m.sw_mode = smode;
				m.slice = sl;
			}
		}
	}
	free(sw1);
	free(sw);
	free(pat);
	g_linc_layout[g_linc_layout_next] = m;
	g_linc_layout_next = (g_linc_layout_next + 1) % 8;
	if (g_linc_layout_n < 8) g_linc_layout_n++;
	*sw_mode = m.sw_mode;
	*slice = m.slice;
	return m.state == 1;
}

typedef struct {
	uint16_t live;
	NTarget* t[LINC_MAX_LAYERS];
	int32_t  tgt[LINC_MAX_LAYERS];
	uint64_t va[LINC_MAX_LAYERS], gen[LINC_MAX_LAYERS];
} LincScanState;

// The live slice targets exactly as InjectLiveArrayTargets would pick them.
static void LincScan(const BcpsNativeImage* img, uint32_t w, uint32_t h, uint32_t bpe, uint32_t layers,
                     uint64_t stride, LincScanState* s) {
	memset(s, 0, sizeof(*s));
	for (uint32_t z = 0; z < layers && z < LINC_MAX_LAYERS; z++) {
		NTarget* t = LiveArrayTarget(img->base + (uint64_t)z * stride, w, h, bpe);
		if (!t) continue;
		s->live |= (uint16_t)(1u << z);
		s->t[z] = t;
		s->tgt[z] = (int32_t)(t - g.targets);
		s->va[z] = t->bo.va;
		s->gen[z] = t->content_gen;
	}
}

static void LincInvalidate(int slot) {
	NImgCache* e = &g.img_cache[slot];
	CacheUnlink(slot);
	CacheActiveDel(slot);
	CacheReleaseEntry(e);
	memset(e, 0, sizeof(*e)), g_img_gen++;
	e->slab = -1;
}

// Count one fallback by cause and print the first few in detail. Returns 1 (the "use the full path" result).
// `near` is an entry with the same base (or the matched entry), -1 if none.
static int LincFb(int why, int near, const NImgCache* none, uint64_t base, uint32_t layers, uint64_t stride,
                  uint16_t live, uint64_t ghash) {
	(void)none;
	g_linc_why[why]++;
	if (why != LW_CAND) g_p_linc_fb++;
	static uint8_t said[LW_N][2]; // each reason: at first, and once more in the middle of play
	uint8_t* const sd = &said[why][g_frame_no > 3000];
	if (*sd < 3) {
		(*sd)++;
		const NImgCache* e = near >= 0 ? &g.img_cache[near] : NULL;
		fprintf(stderr,
		        "NATIVE-LINC-FB why=%s base=%#llx layers=%u live=%#x entry=%s linc_on=%d e_layers=%u "
		        "e_stride=%#llx stride=%#llx ghash=%#llx/%#llx\n",
		        g_linc_why_name[why], (unsigned long long)base, layers, (unsigned)live, e ? "found" : "none",
		        e ? (int)e->linc_on : -1, e ? (unsigned)e->linc_layers : 0,
		        (unsigned long long)(e ? e->linc_stride : 0), (unsigned long long)stride,
		        (unsigned long long)(e ? e->linc_guest_hash : 0), (unsigned long long)ghash);
	}
	return 1;
}

// Why the image cache had no copy: [0] nothing of this address, [1] same content seen through another T#,
// [2] other content, [3] another layout (size, tiling) at the address.
static void MissNote(uint64_t base, const uint32_t* sharp, const GcnTiling* tl, uint64_t hash, uint64_t size) {
	int w = 0;
	for (int ai = 0; ai < g.cache_nactive; ai++) {
		if (g_ca_lo[ai] != base) continue;
		const NImgCache* e = &g.img_cache[g.cache_active[ai]];
		if (!e->on || e->target_view || e->base != base) continue;
		if (memcmp(&e->tiling, tl, sizeof(*tl))) { if (!w) w = 3; continue; }
		w = e->src_hash == hash ? 1 : 2;
		if (w == 1) break;
	}
	g_miss_n[w]++;
	g_miss_b[w] += size;
	const BcpsNativeImage im = {.base = base, .tiling = *tl};
	MissSay("cpu", &im);
	static uint64_t said[256]; // the first times: who else lives there
	static int nsaid;
	bool known = nsaid == 256 || g_frame_no < 1000;
	for (int i = 0; i < nsaid; i++) known |= said[i] == base;
	if (!known) {
		bool any = false;
		for (int i = 0; i < TARGET_MAX; i++) {
			const NTarget* x = &g.targets[i];
			if (!x->on || !x->guest_va || !RangeOverlap(base, size, x->guest_va, TargetGuestSize(x))) continue;
			if (!any) fprintf(stderr, "NATIVE-MISS-TGT frame=%llu base=%#llx+%#llx %ux%u lv=%u T#=%08x %08x %08x %08x %08x %08x", (unsigned long long)g_frame_no, (unsigned long long)base,
			                  (unsigned long long)size, tl->width, tl->height, tl->levels, sharp[0], sharp[1], sharp[2], sharp[3], sharp[4], sharp[5]);
			any = true;
			fprintf(stderr, " t[%#llx+%#llx %ux%u kind=%u bpe=%u dead=%d]", (unsigned long long)x->guest_va, (unsigned long long)TargetGuestSize(x), x->width, x->height, x->kind, x->bpe, x->dead);
		}
		if (any) fprintf(stderr, "\n"), said[nsaid++] = base;
	}
	const uint32_t cut = (sharp[1] >> 8 & 0xfff) >> 8;
	g_miss_lod[cut < 7 ? cut : 7]++;
	g_miss_cut += size >> (2 * cut);
}

// No matching entry: find an entry with the same base and count which key field differed (first one).
static int LincNoEntry(uint64_t base, const uint32_t* sharp, const GcnTiling* tl, uint64_t guest_hash,
                       uint32_t layers, uint64_t stride) {
	for (int ai = 0; ai < g.cache_nactive; ai++) {
		const int i = g.cache_active[ai];
		if (g_ca_lo[ai] != base) continue;
		const NImgCache* e = &g.img_cache[i];
		if (!e->on || e->target_view || e->base != base) continue;
		int w = LW_NM_LINCOFF;
		if (!e->linc_on) w = LW_NM_LINCOFF;
		else if (!e->addrlib) w = LW_NM_ADDRLIB;
		else if (e->linc_layers != layers) w = LW_NM_LAYERS;
		else if (e->linc_stride != stride) w = LW_NM_STRIDE;
		else if (e->linc_guest_hash != guest_hash) w = LW_NM_GHASH;
		else if (memcmp(e->sharp, sharp, sizeof(e->sharp)) != 0) w = LW_NM_SHARP;
		else if (memcmp(&e->tiling, tl, sizeof(*tl)) != 0) w = LW_NM_TILING;
		g_linc_why[w]++;
		if (w == LW_NM_SHARP && g_linc_sharp_prints++ < 4) {
			fprintf(stderr, "NATIVE-LINC-SHARP base=%#llx entry=", (unsigned long long)base);
			for (int k = 0; k < 8; k++) fprintf(stderr, "%08x%s", e->sharp[k], k < 7 ? " " : "");
			fprintf(stderr, " now=");
			for (int k = 0; k < 8; k++) fprintf(stderr, "%08x%s", sharp[k], k < 7 ? " " : "");
			fprintf(stderr, "\n");
		}
		if (w == LW_NM_GHASH) g_linc_why[LW_GUESTHASH]++;
		return i;
	}
	return -1;
}

static int LincFindEntry(uint64_t base, const uint32_t* sharp, const GcnTiling* tl, uint64_t guest_hash,
                         uint32_t layers, uint64_t stride) {
	for (int ai = 0; ai < g.cache_nactive; ai++) {
		const int i = g.cache_active[ai];
		if (g_ca_lo[ai] != base) continue;
		const NImgCache* e = &g.img_cache[i];
		if (!e->on || e->target_view || !e->linc_on || !e->addrlib || e->base != base) continue;
		if (e->linc_layers != layers || e->linc_stride != stride || e->linc_guest_hash != guest_hash) continue;
		if (memcmp(e->sharp, sharp, sizeof(e->sharp)) != 0 || memcmp(&e->tiling, tl, sizeof(*tl)) != 0) continue;
		return i;
	}
	return -1;
}

// Remember (or forget) what a just-stored full build was made from. Called after every successful
// CacheStore of a mip/array image, so an entry reused by an unrelated build never keeps stale state.
static void LincRecord(const BcpsNativeImage* img, uint64_t base, const uint32_t* sharp, const GcnTiling* tl,
                       uint64_t hash, uint64_t guest_hash, bool cand, uint32_t w, uint32_t h, uint32_t bpe,
                       uint32_t layers, uint64_t stride) {
	g_linc_why[LW_REC]++;
	NImgCache* e = CacheFind(base, sharp, tl, hash);
	if (!e) return;
	e->linc_on = false;
	if (!cand) return;
	LincScanState s;
	LincScan(img, w, h, bpe, layers, stride, &s);
	if (!s.live) return;
	g_linc_why[LW_RECON]++;
	e->linc_on = true;
	e->linc_layers = (uint8_t)layers;
	e->linc_live = s.live;
	e->linc_guest_hash = guest_hash;
	e->linc_stride = stride;
	memcpy(e->linc_tgt, s.tgt, sizeof(e->linc_tgt));
	memcpy(e->linc_va, s.va, sizeof(e->linc_va));
	memcpy(e->linc_gen, s.gen, sizeof(e->linc_gen));
}

// BCPS_NATIVE_LAYER_INC_VERIFY: rebuild the whole array the slow way and compare it with the updated BO.
// Returns 0 when equal (or repaired by copying the full result), 1 when the entry had to be invalidated.
static int LincVerify(const BcpsNativeImage* img, int slot, const GcnTiling* tl, uint32_t tiling, uint32_t w,
                      uint32_t h, uint32_t bpe, uint32_t layers, uint64_t stride) {
	NImgCache* e = &g.img_cache[slot];
	const uint64_t per = (uint64_t)w * h * bpe;
	uint8_t* lin = malloc((size_t)(per * layers));
	void* sw = NULL;
	uint64_t size = 0;
	unsigned smode = 0, align = 0;
	char terr[256] = "";
	int rc = 0;
	bool ok = lin != NULL;
	if (ok && GatherParallel(tl, tiling == 8 || tiling == 31, 0, 0, (const uint8_t*)(uintptr_t)img->base, lin, w,
	                         (size_t)per, terr, sizeof(terr)))
		ok = false;
	if (ok && InjectLiveArrayTargets(img, lin, w, h, bpe, layers, per, stride, terr, sizeof(terr))) ok = false;
	if (ok && (g.texture_fn(w, h, layers, 1, bpe, 0, 0, lin, &sw, &size, &smode, &align, terr, sizeof(terr)) || !sw))
		ok = false;
	if (!ok) {
		fprintf(stderr, "NATIVE-LINC-VERIFY-FAIL base=%#llx %s\n", (unsigned long long)img->base, terr);
	} else if (size != e->size || smode != e->sw_mode) {
		if (g_linc_mismatch_prints++ < 16)
			fprintf(stderr, "NATIVE-LINC-MISMATCH base=%#llx layer=-1 (size %llu/%llu sw %u/%u)\n",
			        (unsigned long long)img->base, (unsigned long long)size, (unsigned long long)e->size, smode,
			        e->sw_mode);
		LincInvalidate(slot);
		rc = 1;
	} else {
		const uint64_t sl = size / layers;
		bool bad = false;
		for (uint32_t z = 0; z < layers; z++) {
			if (!memcmp(e->bo.cpu + z * sl, (const uint8_t*)sw + z * sl, (size_t)sl)) continue;
			bad = true;
			if (g_linc_mismatch_prints++ < 16)
				fprintf(stderr, "NATIVE-LINC-MISMATCH base=%#llx layer=%u\n", (unsigned long long)img->base, z);
		}
		if (bad) {
			memcpy(e->bo.cpu, sw, (size_t)size);
			if (!g.env_cache_uswc) FlushCpu(e->bo.cpu, (size_t)size);
		}
	}
	free(sw);
	free(lin);
	return rc;
}

// Whether BlitQueue can refresh this entry: checked before the pending batch is left unflushed.
static bool LincBlitOk(int slot, const BcpsNativeImage* img, uint32_t w, uint32_t h, uint32_t bpe, uint32_t layers,
                       uint64_t stride) {
	const NImgCache* e = &g.img_cache[slot];
	if (layers > BLIT_ITEMS_MAX || e->size > e->bo.size || (bpe != 4 && bpe != 8 && bpe != 16)) return false;
	uint32_t d[8];
	if (!BlitDesc(e->bo.va, w, h, layers, 0, e->sw_mode, bpe, d)) return false;
	LincScanState s;
	LincScan(img, w, h, bpe, layers, stride, &s);
	for (uint32_t z = 0; z < layers; z++)
		if (s.t[z] && (!s.t[z]->bo.va || (s.t[z]->bo.va & 0xff) || s.t[z]->sw_mode > 31)) return false;
	return true;
}

// 0: the cached BO was updated in place (*va_out, *sw_out set); 1: use the full path; -1: hard error.
static int LincUpdate(const BcpsNativeImage* img, const uint32_t* sharp, const GcnTiling* tl, uint32_t tiling,
                      uint64_t new_hash, uint64_t guest_hash, uint32_t w, uint32_t h, uint32_t bpe,
                      uint32_t layers, uint64_t stride, uint64_t* va_out, uint32_t* sw_out, char* err,
                      size_t errlen) {
	const double t0 = NowUs();
	// The in-place update below linearizes the live slice targets (CPU reads of target BOs) and rewrites the
	// cached BO. Wait here, before the entry is looked up: finalizing the batch can drop cache entries.
	AsyncDynRangeRead(img->base, stride * (uint64_t)layers);
	int slot = LincFindEntry(img->base, sharp, tl, guest_hash, layers, stride);
	int near = slot;
	if (slot < 0) near = LincNoEntry(img->base, sharp, tl, guest_hash, layers, stride);
	const bool blit = slot >= 0 && BlitSite(2) && LincBlitOk(slot, img, w, h, bpe, layers, stride);
	if (!blit && slot >= 0 && g.batch.ndraws &&
	    (IN_BATCH(g.img_cache[slot].batch_seq) || BatchOverlapsPending(img->base, stride * (uint64_t)layers))) {
		// A pending draw batch (possibly already submitted async) samples this BO: finish it before the CPU
		// writes. Finalizing the batch may drop cache entries, so look the entry up again afterwards.
		if (FlushBatch(err, errlen)) return -1;
		slot = LincFindEntry(img->base, sharp, tl, guest_hash, layers, stride);
		if (slot < 0) return LincFb(LW_BATCH, -1, NULL, img->base, layers, stride, 0, guest_hash);
	}
	if (slot < 0) return LincFb(LW_NOENTRY, near, NULL, img->base, layers, stride, 0, guest_hash);
	if (!g.surface_linear_fn || !g.texture_fn) return LincFb(LW_NOFN, slot, NULL, img->base, layers, stride, 0, guest_hash);
	NImgCache* e = &g.img_cache[slot];
	unsigned sw_mode = 0;
	uint64_t slice = 0;
	LincScanState s;
	LincScan(img, w, h, bpe, layers, stride, &s);
	// Slices that were live must still be live (their guest bytes were never gathered into this BO); newly live
	// slices and slices with another target or content are rewritten from the current target.
	uint16_t changed = 0;
	for (uint32_t z = 0; z < layers; z++) {
		const uint16_t bit = (uint16_t)(1u << z);
		if ((e->linc_live & bit) && !(s.live & bit))
			return LincFb(LW_LOSTLIVE, slot, NULL, img->base, layers, stride, s.live, guest_hash);
		if ((s.live & bit) && (!(e->linc_live & bit) || e->linc_gen[z] != s.gen[z] || e->linc_tgt[z] != s.tgt[z] ||
		                       e->linc_va[z] != s.va[z]))
			changed |= bit;
	}
	if (!changed) return LincFb(LW_NOCHANGE, slot, NULL, img->base, layers, stride, s.live, guest_hash);
	// With ps4aco_texture_slice_into the slice is written through addrlib into the existing array surface, so
	// neither the slice stride nor slice independence of the swizzle matters (the library checks sw_mode and
	// that the array fits e->size). Otherwise the one-layer layout must be byte-identical to an array slice.
	const bool use_slice = g.texture_slice_fn != NULL;
	if (e->size > e->bo.size) return LincFb(LW_SIZE, slot, NULL, img->base, layers, stride, s.live, guest_hash);
	if (!use_slice) {
		if (!LincLayout(w, h, bpe, layers, &sw_mode, &slice))
			return LincFb(LW_LAYOUT, slot, NULL, img->base, layers, stride, s.live, guest_hash);
		if (sw_mode != e->sw_mode) return LincFb(LW_SWMODE, slot, NULL, img->base, layers, stride, s.live, guest_hash);
		if (slice * layers != e->size)
			return LincFb(LW_SIZE, slot, NULL, img->base, layers, stride, s.live, guest_hash);
	}
	const uint64_t per = (uint64_t)w * h * bpe;
	uint8_t* tmp = malloc((size_t)per);
	if (!tmp) return LincFb(LW_OTHER, slot, NULL, img->base, layers, stride, s.live, guest_hash);
	uint32_t nly = 0;
	bool failed = false;
	if (blit) {
		BlitItem it[LINC_MAX_LAYERS];
		int n = 0;
		for (uint32_t z = 0; z < layers; z++)
			if ((changed >> z) & 1u)
				it[n++] = (BlitItem){s.t[z]->bo.va, e->bo.va, s.t[z]->width, s.t[z]->height, s.t[z]->sw_mode,
				                     w, h, layers, z, e->sw_mode};
		const int q = BlitQueue(it, n, bpe);
		if (q <= 0) { // descriptor or room problem: rebuild it on the CPU (the caller flushes)
			g_blit_fail++;
			free(tmp);
			return LincFb(LW_OTHER, slot, NULL, img->base, layers, stride, s.live, guest_hash);
		}
		for (uint32_t z = 0; z < layers; z++)
			if ((changed >> z) & 1u) BlitNoteTarget(s.t[z]);
		BlitNoteImage(e);
		nly = (uint32_t)n;
	}
	for (uint32_t z = 0; z < layers && !failed && !blit; z++) {
		if (!((changed >> z) & 1u)) continue;
		NTarget* t = s.t[z];
		void* sw = NULL;
		uint64_t size = 0;
		unsigned smode = 0, align = 0;
		char terr[256] = "";
		if (g.surface_linear_fn(1, t->width, t->height, t->bpe, w, h, t->bo.cpu, t->bo.size, tmp, terr,
		                        sizeof(terr))) {
			failed = true;
			break;
		}
		if (use_slice) {
			if (g.texture_slice_fn(w, h, layers, bpe, e->sw_mode, z, tmp, e->bo.cpu, (size_t)e->size, terr,
			                       sizeof(terr))) {
				failed = true;
				break;
			}
			nly++;
			continue;
		}
		if (g.texture_fn(w, h, 1, 1, bpe, 0, 0, tmp, &sw, &size, &smode, &align, terr, sizeof(terr)) || !sw ||
		    size != slice || smode != e->sw_mode) {
			free(sw);
			failed = true;
			break;
		}
		memcpy(e->bo.cpu + z * slice, sw, (size_t)slice);
		if (!g.env_cache_uswc) FlushCpu(e->bo.cpu + z * slice, (size_t)slice);
		free(sw);
		nly++;
	}
	free(tmp);
	// Slice texels are scattered through the array: flush the whole surface once.
	if (use_slice && !failed && !blit && !g.env_cache_uswc) FlushCpu(e->bo.cpu, (size_t)e->size);
	if (failed) {
		// Some slices may already be new: the entry no longer matches its signature.
		LincInvalidate(slot);
		return LincFb(LW_OTHER, -1, NULL, img->base, layers, stride, s.live, guest_hash);
	}
	for (uint32_t z = 0; z < layers; z++)
		if (s.t[z]) TargetSample(s.t[z]); // as InjectLiveArrayTargets: keep targets in LRU/BO lists
	// Re-key the entry under the new signature so the next lookup hits it.
	CacheUnlink(slot);
	e->src_hash = new_hash, g_img_gen++;
	e->linc_live = s.live;
	memcpy(e->linc_tgt, s.tgt, sizeof(e->linc_tgt));
	memcpy(e->linc_va, s.va, sizeof(e->linc_va));
	memcpy(e->linc_gen, s.gen, sizeof(e->linc_gen));
	const uint32_t b = CacheBucket(img->base, sharp, tl, new_hash);
	e->bucket = b;
	e->hnext = g.cache_buckets[b];
	g.cache_buckets[b] = slot;
	CacheMarkUsed(e);
	g_p_linc_n++;
	g_p_linc_ly += nly;
	g_p_linc_us += (uint64_t)(NowUs() - t0);
	if (g.env_layer_inc_verify && LincVerify(img, slot, tl, tiling, w, h, bpe, layers, stride))
		return LincFb(LW_OTHER, -1, NULL, img->base, layers, stride, s.live, guest_hash);
	*va_out = e->bo.va;
	*sw_out = e->sw_mode;
	return 0;
}

// Compute writeback of a buffer that is exactly one live slice target of a layered entry: the entry's other
// slices are untouched, and the slice itself is refreshed from the native target. That is only valid if the
// writeback's target sync then changes the target's content_gen (the signature the next PrepareImage compares).
// LincWbPre notes the live target at the buffer base before the early drop; LincWbPost, after the sync, falls
// back to the full drop when that target is gone or its content_gen did not change.
typedef struct {
	int      tgt;
	uint64_t gen;
} LincWb;
static LincWb LincWbPre(uint64_t base, uint64_t size) {
	LincWb w = {-1, 0};
	if (!g.env_layer_inc) return w;
	(void)size;
	for (int ai = 0; ai < g.ntargets_active; ai++) {
		const int ti = g.targets_active[ai];
		const NTarget* t = &g.targets[ti];
		if (t->on && t->kind == 0 && t->guest_va == base) {
			w.tgt = ti;
			w.gen = t->content_gen;
			break;
		}
	}
	return w;
}
static void LincWbPost(const LincWb* w, uint64_t base, uint64_t size) {
	if (w->tgt < 0) return;
	const NTarget* t = &g.targets[w->tgt];
	if (t->on && t->kind == 0 && t->guest_va == base && t->content_gen != w->gen) return;
	CacheDropViewsRange(base, size);
}

// BCPS_NATIVE_LAYER_DIRECT: a 2D-array view that selects exactly one layer of a layered image whose slice is a
// live colour target samples that target's BO directly (the way a plain 2D T# at the target's base does),
// through a 2D descriptor, instead of building the whole array. Returns 0 with table[slot] written, 1 to use
// the normal path. Same BO/hazard handling as the existing direct target sampling: last_use puts the target
// BO in the draw's/dispatch's BO list (BatchAddBoCat / ADD_BO loops over targets with last_use == target_gen),
// and, like that path, no flush is needed for an overlapping pending batch (the batch is ordered ahead).
static int LayerDirectFb(const BcpsNativeImage* img, const char* why) {
	g_p_ldir_fb++;
	if (g_ldir_prints++ < 4)
		fprintf(stderr, "NATIVE-LDIR-FB why=%s base=%#llx slot=%d sharp=%08x %08x %08x %08x %08x %08x\n", why,
		        (unsigned long long)img->base, img->slot, img->sharp[0], img->sharp[1], img->sharp[2],
		        img->sharp[3], img->sharp[4], img->sharp[5]);
	return 1;
}
static int LayerDirect(const BcpsNativeImage* img, uint8_t* table) {
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	if (!g.live_draw || g.env_nodirect || g.env_direct_debug || !img->base) return 1;
	const uint32_t type = t[3] >> 28, base_lvl = (t[3] >> 12) & 0xfu, last_lvl = (t[3] >> 16) & 0xfu;
	const uint32_t base_arr = t[5] & 0x1fffu, last_arr = (t[5] >> 13) & 0x1fffu;
	if (type != 13 || base_lvl || last_lvl || tl->levels != 1 || tl->block || tl->samples != 1 || tl->bits % 8 ||
	    !tl->layers || base_arr != last_arr) // one layer: the first face of a cube map, seen by itself
		return 1;
	const uint32_t k = base_arr;
	if (k >= tl->layers) return LayerDirectFb(img, "layer");
	const uint32_t w = (t[2] & 0x3fffu) + 1, h = ((t[2] >> 14) & 0x3fffu) + 1, bpe = tl->bits / 8;
	// Same layer stride the live-array signature code uses.
	const uint64_t stride = tl->mip_size[0] && tl->mip_size[0] % tl->layers == 0 ? (uint64_t)tl->mip_size[0] / tl->layers
	                                                                           : (uint64_t)w * h * bpe;
	if (!bpe || !stride) return LayerDirectFb(img, "stride");
	NTarget* tg = LiveArrayTarget(img->base + (uint64_t)k * stride, w, h, bpe);
	if (!tg) return LayerDirectFb(img, "notarget");
	if (tg->height < h || (tg->width != w && !PaddedTargetDirectOk(tg, w, h, bpe))) return LayerDirectFb(img, "size");
	if (g.cp_enabled && CpFindImgExact(img, 0, false, true)) return LayerDirectFb(img, "cpimg");
	// The target BO is a plain 2D surface: describe it as a 1-layer 2D image, keeping format/dst_sel/etc.
	uint32_t nt[8], desc[8];
	memcpy(nt, t, sizeof(nt));
	nt[3] = (nt[3] & 0x0fffffffu) | 9u << 28;
	nt[4] &= ~0x1fffu; // DEPTH
	nt[5] = 0;         // BASE_ARRAY / LAST_ARRAY
	const char* why = Gfx10Image(nt, desc, tg->bo.va, tg->sw_mode, false, GuestOk);
	if (why) return LayerDirectFb(img, why);
	TargetSample(tg);
	g_p_ldir_n++;
	g.st.direct++;
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	return 0;
}

// BCPS_NATIVE_FAST_DRAW: what PrepareImage found for a T#, for the common cases (a prepared texture, or a live target
// sampled directly). An entry holds as long as nothing it depends on changed: the set of targets, dirty compute
// shadows and pending writes over the range, the texture's per-frame content check, and the cache entry itself.
static bool CompStands(CompImg* c, const BcpsNativeImage* img, uint64_t base, uint64_t size);
static bool CpMemo(void) { // BCPS_NATIVE_CP_MEMO=0: a dispatch's result is looked up the long way for every draw
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_CP_MEMO") && *getenv("BCPS_NATIVE_CP_MEMO") == '0');
	return on;
}
static bool CompMemo(void) { // BCPS_NATIVE_COMP_MEMO=0: pictures put together are looked up the long way for every draw
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_COMP_MEMO") && *getenv("BCPS_NATIVE_COMP_MEMO") == '0');
	return on;
}
typedef struct {
	_Alignas(64) uint64_t key;
	uint64_t tgen, cdirty, sigf, base, size, hash, va;
	uint32_t cver, pver;
	uint32_t ver; // odd: being written (bcps_native_image_peek)
	int32_t  idx;
	uint8_t  kind, single, mip; // kind 0: empty, 1: live target, 2: image cache, 3: put together (g_comp, HASH: its id), 4: a dispatch's result (g.cp_img; HASH 1: in another format)
	uint8_t  plain; // the hash covers tiling.size bytes from the base
	uint8_t  alone; // no target lay in its memory
	uint32_t used;  // the frame it was last asked for
	uint32_t uni;   // g_uni_adds
	uint32_t desc[8];
	uint32_t sharp[8];
} ImgMemo;
// Four places for each key. With one place and 4096 of them the 3000 textures of an open scene (Horizon) pushed each other out: 3500 of
// 20000 look-ups a frame went the long way, a third of the thread's time.
#define IMG_MEMO_SETS 4096
#define IMG_MEMO_WAYS 4
static ImgMemo                 g_imemo[IMG_MEMO_SETS * IMG_MEMO_WAYS];
static _Alignas(64) uint64_t   g_imemo_key[IMG_MEMO_SETS][IMG_MEMO_WAYS]; // written by the native thread, read by the builders too
// Most pictures of a draw were in the draw before or a few back, and between two draws nothing of what the answer hangs on has changed: then one
// number says so, instead of the lines of the entry, of the picture and of the batch's table (three misses of 200 ns for each).
// g_iok: at the entry's place its key, the version of its words and the state all this was found in, mixed. Set only when the picture's memory is in the batch.
static uint64_t g_iok[IMG_MEMO_SETS * IMG_MEMO_WAYS], g_iok_n, g_iok_asked, g_iok_again, g_iok_why[8];
static uint64_t g_iok_state; // counts changes of the state
static void MemoState(uint64_t k[8]) {
	k[0] = g_tgt_gen + g_tgt_va_gen, k[1] = g_cp_dirty_gen, k[2] = g_cpimg_ver, k[3] = g_sig_frame, k[4] = g.batch.conflict_ver_tgt, k[5] = g_img_gen, k[6] = g.batch.seq, k[7] = g_uni_adds;
}
static bool MemoOkOn(void) { // BCPS_NATIVE_MEMO_OK=0 or live bit 800000: each picture is looked up for each draw
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_MEMO_OK") && *getenv("BCPS_NATIVE_MEMO_OK") == '0');
	return on && !(bcps_live_bits & 0x800000);
}
static inline uint64_t MemoOk(uint64_t key, uint32_t ver) { return (key ^ g_iok_state * 0x9e3779b97f4a7c15ull ^ ver * 0xd6e8feb86659fd93ull) | 1; }
static ImgMemo* ImgMemoAt(uint64_t key) { // NULL: not there
	const uint64_t set = key >> 52;
	for (int w = 0; w < IMG_MEMO_WAYS; w++)
		if (__atomic_load_n(&g_imemo_key[set][w], __ATOMIC_RELAXED) == key) return &g_imemo[set * IMG_MEMO_WAYS + w];
	return NULL;
}
static ImgMemo* ImgMemoPlace(uint64_t key) { // its own, or that of the one not used for longest
	ImgMemo* m = ImgMemoAt(key);
	if (m) return m;
	const uint64_t set = key >> 52;
	int            v = 0;
	for (int w = 0; w < IMG_MEMO_WAYS; w++) {
		const ImgMemo* const e = &g_imemo[set * IMG_MEMO_WAYS + w];
		if (!e->kind) {
			v = w;
			break;
		}
		if (e->used < g_imemo[set * IMG_MEMO_WAYS + v].used) v = w;
	}
	__atomic_store_n(&g_imemo_key[set][v], key, __ATOMIC_RELAXED);
	return &g_imemo[set * IMG_MEMO_WAYS + v];
}
static bool ImgMemoCpClear(const BcpsNativeImage* img, uint64_t size) { // no compute result stands in for it
	CpEnsureDirtyIndex();
	return !CpDirtyAnyOverlap(img->base, size ? size : 1) &&
	       !CpFindImgExact(img, img->single_mip ? img->mip : 0, img->single_mip != 0, true) &&
	       !(g.env_cp_shadow_read && CpFindImgSample(img, &img->tiling));
}
// KEY: BcpsImageKey(img), 0: not known yet. With a key IMG itself (cold memory) is looked at only after a compute change.
static bool UniCovers(uint64_t lo, uint64_t size) { // is all of it filled with one value (UniImage)?
	for (int i = 0; i < g_nuni; i++)
		if (g_uni[i].lo <= lo && lo + size <= g_uni[i].hi) return true;
	return false;
}
static ImgMemo* ImgMemoFind(const BcpsNativeImage* img, uint64_t key, uint64_t sig) {
	const bool known = key != 0;
	if (!known) key = BcpsImageKey(img);
	ImgMemo* m = ImgMemoAt(key);
	g_np_why = !m || !m->kind || m->key != key ? 1 : 2;
	if (!m || !m->kind || m->key != key) return NULL;
	m->used = (uint32_t)g_frame_no;
	if (!known && (m->base != img->base || m->size != img->tiling.size || m->single != (img->single_mip != 0) ||
	               m->mip != (uint8_t)img->mip || memcmp(m->sharp, img->sharp, 32)))
		return NULL;
	if (m->kind == 3) {
		CompImg* const c = &g_comp[m->idx];
		if (m->idx >= g_ncomp || c->id != m->hash || c->bo.va != m->va || c->lane != g_lane.prep || UniCovers(m->base, m->size) || !CompStands(c, img, m->base, m->size)) return NULL;
		g.st.images++;
		return m;
	}
	if (m->kind == 4) { // read from the dispatch's own copy: as long as that is the newer one, and nothing else came to lie there
		CpImg* const e = &g.cp_img[m->idx];
		if (!e->on || !e->dirty || e->bo.va != m->va) return NULL;
		if (m->tgen != g_tgt_gen + g_tgt_va_gen || m->cdirty != g_cp_dirty_gen || m->cver != g_cpimg_ver || m->pver != g.batch.conflict_ver_tgt || m->uni != (uint32_t)g_uni_adds) {
			if (!m->alone || !m->plain || AnyTargetOverlaps(m->base, m->size) || BatchOverlapsPending(m->base, m->size) || UniCovers(m->base, m->size) ||
			    CpFindImgExact(img, img->single_mip ? img->mip : 0, img->single_mip != 0, true) != (m->hash ? NULL : e) || (m->hash && CpFindImgSample(img, &img->tiling) != e)) return NULL;
			m->tgen = g_tgt_gen + g_tgt_va_gen, m->cdirty = g_cp_dirty_gen, m->cver = g_cpimg_ver, m->pver = g.batch.conflict_ver_tgt, m->uni = (uint32_t)g_uni_adds;
		}
		CpUse(e);
		g.st.direct++, g.cp_direct++, g.st.images++;
		return m;
	}
	if (m->tgen != g_tgt_gen + g_tgt_va_gen) { // other targets: a texture stays what it is as long as none lies in its memory
		if (m->kind != 2 || !m->alone || AnyTargetOverlaps(m->base, m->size ? m->size : 1)) return NULL;
		m->tgen = g_tgt_gen + g_tgt_va_gen;
	}
	if (m->cdirty != g_cp_dirty_gen || m->cver != g_cpimg_ver) {
		g_np_why = 3;
		if (!ImgMemoCpClear(img, m->size)) return NULL;
		m->cdirty = g_cp_dirty_gen, m->cver = g_cpimg_ver;
	}
	if (m->kind == 1) {
		NTarget* t = &g.targets[m->idx];
		if (!t->on || t->bo.va != m->va || t->guest_va != m->base) return NULL;
		TargetSample(t);
		g.st.direct++;
	} else {
		g_np_why = 4;
		if (m->sigf != g_sig_frame) { // first use in this frame: are the texture's bytes the ones the cache holds?
			if (!sig || sig != m->hash) {
				g_isig_miss += sig != 0;
				if (sig) g_np_why = 6;
				else if (!m->plain) g_np_why = 7;
				return NULL;
			}
			m->sigf = g_sig_frame;
			g_isig_hit++;
		}
		if (m->pver != g.batch.conflict_ver_tgt) {
			g_np_why = 5;
			if (BatchOverlapsPending(m->base, m->size ? m->size : 1)) return NULL;
			m->pver = g.batch.conflict_ver_tgt;
		}
		NImgCache* e = &g.img_cache[m->idx];
		if (!e->on || e->base != m->base || e->src_hash != m->hash || e->bo.va != m->va) return NULL;
		CacheMarkUsed(e);
		g.st.hits++;
	}
	g.st.images++;
	return m;
}
// BCPS_NATIVE_MEMO_CHECK=1: one answer of 16 is looked for the long way too, and the two are compared.
static uint64_t g_mck_n[5], g_mck_bad;
static bool MemoCheckOn(void) {
	static int v = -1;
	if (v < 0) v = getenv("BCPS_NATIVE_MEMO_CHECK") && *getenv("BCPS_NATIVE_MEMO_CHECK") == '1';
	return v;
}
static bool MemoCheck(void) {
	static uint32_t tick;
	return MemoCheckOn() && !(++tick & 15);
}
static void MemoChecked(const BcpsNativeImage* img, int kind, const uint32_t was[8], const void* now) {
	g_mck_n[kind]++;
	if (memcmp(was, now, 32) && g_mck_bad++ < 200) {
		const uint32_t* const b = now;
		fprintf(stderr, "NATIVE-MEMO-CHECK kind %d %#llx type %u %ux%u: %08x %08x %08x %08x %08x %08x %08x %08x, the long way %08x %08x %08x %08x %08x %08x %08x %08x\n", kind, (unsigned long long)img->base,
		        img->sharp[3] >> 28, (img->sharp[2] & 0x3fff) + 1, (img->sharp[2] >> 14 & 0x3fff) + 1, was[0], was[1], was[2], was[3], was[4], was[5], was[6], was[7], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
	}
	uint64_t all = 0;
	for (int i = 0; i < 5; i++) all += g_mck_n[i];
	if (!(all & 0x3ffff)) fprintf(stderr, "NATIVE-MEMO-CHECK %llu checked: targets %llu, cache %llu, put together %llu, of dispatches %llu; %llu not the same\n", (unsigned long long)all, (unsigned long long)g_mck_n[1],
		                              (unsigned long long)g_mck_n[2], (unsigned long long)g_mck_n[3], (unsigned long long)g_mck_n[4], (unsigned long long)g_mck_bad);
}
// The same for one of a list, whose bytes may be read: they are looked at here when that has not been done in this frame.
static bool ImgMemoHit(const BcpsNativeImage* img, uint64_t key, uint64_t sig, uint8_t* desc);
static bool ImgMemoHitLook(const BcpsNativeImage* img, uint8_t* desc) {
	const uint64_t       key = BcpsImageKey(img);
	const ImgMemo* const m = ImgMemoAt(key);
	if (!m) return false;
	return ImgMemoHit(img, key, m->kind == 2 && m->sigf != g_sig_frame ? bcps_native_image_sig(img, key, g_sig_frame << 32) : 0, desc);
}
static bool ImgMemoHit(const BcpsNativeImage* img, uint64_t key, uint64_t sig, uint8_t* desc) {
	const ImgMemo* const m = ImgMemoFind(img, key, sig);
	if (m) memcpy(desc, m->desc, 32);
	return m != NULL;
}
uint32_t bcps_native_image_peek(uint64_t key, uint32_t desc[8], uint32_t* at) {
	const ImgMemo* const m = ImgMemoAt(key);
	*at = m ? (uint32_t)(m - g_imemo) + 1 : 0;
	if (!m) return 0;
	const uint32_t v = __atomic_load_n(&m->ver, __ATOMIC_ACQUIRE);
	if (!v || (v & 1) || __atomic_load_n(&m->key, __ATOMIC_RELAXED) != key || !m->kind) return 0;
	memcpy(desc, m->desc, 32);
	__atomic_thread_fence(__ATOMIC_ACQUIRE);
	return __atomic_load_n(&m->ver, __ATOMIC_RELAXED) == v ? v : 0;
}
static void ImgMemoStore(const BcpsNativeImage* img, int kind, int idx, uint64_t va, uint64_t hash, const uint32_t desc[8]) {
	const uint32_t type = img->sharp[3] >> 28;
	const bool alone = kind >= 2 && !AnyTargetOverlaps(img->base, img->tiling.size ? img->tiling.size : 1);
	if (!g_fast_draw || (type == 13 && !alone) || !g.live_draw || !img->tiling.size || (kind != 4 && !ImgMemoCpClear(img, img->tiling.size))) return;
	if (kind == 1) { // several targets at one address: the newest wins, which changes from draw to draw
		int n = 0;
		for (int ai = g_target_va_head[TargetVaBucket(img->base)]; ai >= 0; ai = g_target_va_next[ai])
			n += g.targets[ai].guest_va == img->base;
		if (n != 1) return;
	}
	const uint64_t key = BcpsImageKey(img);
	ImgMemo*       m = ImgMemoPlace(key);
	g_iok[m - g_imemo] = 0;
	const bool same = m->kind && m->key == key && !memcmp(m->desc, desc, 32);
	const uint32_t ver = m->ver;
	if (!same) { // else the tables that have it already stay right
		__atomic_store_n(&m->ver, ver + 1, __ATOMIC_RELAXED);
		__atomic_thread_fence(__ATOMIC_RELEASE);
	}
	m->key = key, m->alone = alone, m->used = (uint32_t)g_frame_no;
	m->kind = (uint8_t)kind, m->idx = idx, m->va = va, m->hash = hash;
	m->base = img->base, m->size = img->tiling.size, m->single = img->single_mip != 0, m->mip = (uint8_t)img->mip;
	m->tgen = g_tgt_gen + g_tgt_va_gen, m->cdirty = g_cp_dirty_gen, m->cver = (uint32_t)g_cpimg_ver;
	m->pver = g.batch.conflict_ver_tgt - (kind != 4), m->sigf = g_sig_frame, m->uni = (uint32_t)g_uni_adds;
	memcpy(m->sharp, img->sharp, 32);
	if (!same) {
		memcpy(m->desc, desc, 32);
		__atomic_store_n(&m->ver, ver + 2 ? ver + 2 : 2, __ATOMIC_RELEASE);
	}
	NLinearPitchCopy lpg;
	m->plain = kind == 4 ? img->tiling.layers <= 1 && img->tiling.levels <= 1 : kind == 2 && g.hash_memo_enabled && g.hash_persist && !LinearPitchCopyGeom(img->sharp, &img->tiling, &lpg);
}
// Several builders ask for the same textures: the first one leaves the answer. A mixed-up entry fails its own check, and
// a wrong answer only sends the native thread the long way.
uint64_t bcps_native_image_sig(const BcpsNativeImage* img, uint64_t key, uint64_t frame) {
	static int on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_IMG_SIG") && *getenv("BCPS_NATIVE_IMG_SIG") == '1';
	const ImgMemo* m = ImgMemoAt(key);
	const uint64_t size = img->tiling.size;
	const uint32_t part = GcnFirstByte(&img->tiling);
	if (g_np > 0) __atomic_fetch_add(&g_sigwhy[!on || !key ? 0 : !m ? 1 : !size || part >= size ? 2 : m->key != key ? 3 : m->kind != 2 ? 4 : !m->plain ? 5 : 6], 1, __ATOMIC_RELAXED);
	if (!on || !key || !m || !size || part >= size || __atomic_load_n(&m->key, __ATOMIC_RELAXED) != key || m->kind != 2 || !m->plain) return 0;
	static uint64_t tab[16384][2];
	const uint64_t  tag = ((img->base ^ (size - part) * 0x9e3779b97f4a7c15ull) + frame) * 0xd6e8feb86659fd93ull | 1;
	uint64_t* const e = tab[tag >> 50];
	const uint64_t  a = __atomic_load_n(&e[0], __ATOMIC_ACQUIRE), b = __atomic_load_n(&e[1], __ATOMIC_ACQUIRE);
	if ((a ^ b) == tag) return b;
	const uint8_t* p = (const uint8_t*)(uintptr_t)img->base + part;
	const uint64_t h = size >= 4096 ? MemoSig(p, size - part) ^ 0x51ed270b3d5e9f01ull : HashBytes(p, size - part);
	__atomic_store_n(&e[1], h, __ATOMIC_RELEASE);
	__atomic_store_n(&e[0], h ^ tag, __ATOMIC_RELEASE);
	return h;
}

// 1: the texture lies in memory filled with one value and TABLE has its descriptor now, 0: it does not.
static int UniImage(const BcpsNativeDraw* d, const BcpsNativeImage* img, uint8_t* table) {
	const GcnTiling* tl = &img->tiling;
	const uint64_t lo = img->base, hi = lo + tl->size;
	const uint32_t bpe = tl->bits / 8;
	if (!lo || !tl->size || !bpe || bpe > 16 || (bpe & (bpe - 1))) return 0;
	UniRange* u = NULL;
	for (int i = g_nuni; i-- > 0 && !u;)
		if (g_uni[i].lo <= lo && hi <= g_uni[i].hi) u = &g_uni[i];
	if (!u) return 0;
	uint8_t pat[16];
	memcpy(pat, u->pat, 16);
	for (uint32_t i = bpe; i < 16; i++)
		if (pat[i] != pat[i - bpe]) return 0;
	if (u->seen != g_frame_no && !(g.batch.ndraws && u->seq && IN_BATCH(u->seq))) { // the fill is done: has the game's CPU code written there?
		const uint8_t* p = (const uint8_t*)(uintptr_t)u->lo;
		if (!CanRead(d, u->lo, u->hi - u->lo) || memcmp(p, u->pat, 16) || !UniformPattern(p, u->hi - u->lo, 16)) {
			*u = g_uni[--g_nuni], UniMoved(), g_uni_stale++;
			return 0;
		}
		u->seen = g_frame_no;
	}
	// Room for a linear image of that size with all its levels.
	uint64_t need = 0, w = tl->width, h = tl->height;
	const uint32_t layers = (tl->layers ? tl->layers : 1) * (tl->depth ? tl->depth : 1), levels = tl->levels ? tl->levels : 1;
	if (levels > 1) {
		uint64_t a = 1, b = 1;
		while (a < w) a <<= 1;
		while (b < h) b <<= 1;
		w = a, h = b;
	}
	for (uint32_t l = 0; l < levels; l++) {
		const uint64_t lw = w >> l ? w >> l : 1, lh = h >> l ? h >> l : 1;
		need += ((lw * bpe + 255) & ~255ull) * ((lh + 7) & ~7ull);
	}
	need = (need * layers * 2 + 0xffff) & ~0xffffull; // twice: alignment of slices and small levels
	if (need > UNI_BO_ROOM) return 0;
	int at = -1, old = -1;
	for (int i = 0; i < UNI_BO_MAX && at < 0; i++) {
		const UniBo* b = &g_uni_bo[i];
		if (b->bo.handle && b->bo.size >= need && !memcmp(b->pat, u->pat, 16)) at = i;
		else if (!b->bo.handle) old = old < 0 || g_uni_bo[old].bo.handle ? i : old;
		else if (b->frame + 8 < g_frame_no && !BatchHasBo(b->bo.handle) && (old < 0 || (g_uni_bo[old].bo.handle && b->frame < g_uni_bo[old].frame))) old = i;
	}
	if (at < 0) {
		if (old < 0) return 0;
		UniBo* b = &g_uni_bo[old];
		char e[256] = "";
		if (b->bo.handle) BoFree(&b->bo);
		memset(b, 0, sizeof(*b));
		if (need < 0x400000) need = 0x400000;
		if (BoCreate(need, 0, UNI_VA + (uint64_t)old * UNI_BO_ROOM, 0, &b->bo, e, sizeof(e))) {
			fprintf(stderr, "NATIVE-UNIFORM no memory for %llu bytes: %s\n", (unsigned long long)need, e);
			memset(b, 0, sizeof(*b));
			return 0;
		}
		memcpy(b->pat, u->pat, 16);
		for (uint64_t i = 0; i < b->bo.size; i += 16) memcpy((uint8_t*)b->bo.cpu + i, u->pat, 16);
		FlushCpu(b->bo.cpu, (size_t)b->bo.size);
		at = old;
	}
	uint32_t nt[8], desc[8];
	memcpy(nt, img->sharp, sizeof(nt));
	nt[3] = (nt[3] & ~(0x1fu << 20)) | (8u << 20);
	if (Gfx10Image(nt, desc, g_uni_bo[at].bo.va, 0, false, GuestOk)) return 0;
	g_uni_bo[at].frame = g_frame_no;
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	g_uni_hits++;
	return 1;
}
// A picture with several layers or levels whose parts the game rendered one by one (shadow map cascades, bloom and
// reflection chains): each part is a target of its own, or the result of a compute shader. The picture is put together on
// the GPU, and only the parts that changed are copied again; parts nobody rendered come from the game's memory.
// 1: the descriptor is in the table, 0: not such a picture (or no room now), -1: error.
// Block-compressed pictures are written a block at a time, as pictures of 64 or 128 bit texels a quarter as wide and high.
// That works when every level has as many blocks as the smaller picture has texels (sizes like 512, 256, 1024x128).
static bool CompBlocks(const GcnTiling* tl, uint32_t levels) {
	const uint32_t bw = (tl->width + 3) / 4, bh = (tl->height + 3) / 4;
	for (uint32_t l = 0; l < levels; l++) {
		uint32_t w, h, d;
		GcnMipElems(tl, l, 0, &w, &h, &d);
		if (w != (bw >> l ? bw >> l : 1) || h != (bh >> l ? bh >> l : 1)) return false;
	}
	return true;
}
static bool CompSubDesc(uint64_t va, const CompImg* c, uint32_t z, uint32_t l, uint32_t d[8]) {
	const uint32_t b = c->tl.block ? 4 : 1;
	if (c->vol) return BlitDesc(va + z * c->vol, (c->w + b - 1) / b, (c->h + b - 1) / b, 1, 0, 0, c->bpe, d);
	if (!BlitDesc(va, (c->w + b - 1) / b, (c->h + b - 1) / b, c->layers, z, c->sw, c->bpe, d)) return false;
	d[3] |= l << 12 | l << 16;     // BASE_LEVEL, LAST_LEVEL
	d[5] |= (c->levels - 1) << 4; // MAX_MIP
	return true;
}
typedef struct { NTarget* tg; CpImg* cp; uint32_t cpz; bool st; } CompSrc; // ST: the stencil plane of TG
static bool TargetStencilTile(const NTarget* t, TileItem* it);
static bool TargetSyncIn(NTarget* t); // false: not possible, nothing came
// The live depth target whose stencil plane lies there.
static NTarget* StencilAt(uint64_t va) {
	NTarget* t = NULL;
	for (int i = 0; va && i < g.ntargets_active; i++) {
		NTarget* x = &g.targets[g.targets_active[i]];
		if (x->on && !x->dead && x->depth_stencil && x->stencil_va == va && (!t || x->content_gen > t->content_gen)) t = x;
	}
	if (t && t->guest_newer) TargetSyncIn(t);
	return t;
}
typedef struct {
	int      k;
	uint32_t desc[BLIT_ITEMS_MAX][16], size[BLIT_ITEMS_MAX][2], which[BLIT_ITEMS_MAX];
	uint64_t gen[BLIT_ITEMS_MAX], from[BLIT_ITEMS_MAX];
} CompQ;
static bool CompFlush(CompImg* c, const CompSrc* src, CompQ* q) {
	if (!q->k) return true;
	if (BlitQueueSized(q->desc, (const uint32_t(*)[2])q->size, q->k) <= 0) return false;
	BatchAddBoCat(c->bo.handle, 3);
	for (int i = 0; i < q->k; i++) {
		const CompSrc* const s = &src[q->which[i]];
		if (s->tg) BlitNoteTarget(s->tg);
		else if (s->cp) CpUse(s->cp), BatchAddBoCat(s->cp->bo.handle, 5);
		else BatchAddBoCat(c->stage.handle, 3), c->stage_frame = g_frame_no;
		c->sub[q->which[i]].gen = q->gen[i], c->sub[q->which[i]].src = q->from[i];
	}
	g_comp_copies += (uint64_t)q->k;
	q->k = 0;
	return true;
}
static void Direct(int kind, uint64_t base, uint64_t size);
static struct { uint64_t va; uint32_t h[4]; int n; } g_compview; // where the picture being put together is read (DmView), 0: its own address
static uint64_t g_compview_n, g_compview_no;
static bool CompTile(const BcpsNativeDraw* d, CompImg* c, const BcpsNativeImage* img, const TileItem* it, const uint32_t* part, const uint64_t* gen, int* n) {
	(void)d;
	if (!*n) return true;
	for (int i = 0; g_compview.va && i < g_compview.n; i++) BatchAddBoCat(g_compview.h[i], 4);
	if (!TileQueue(false, g_compview.va ? g_compview.va : img->base, img->tiling.size, it, *n)) {
		g_comp_no[7]++;
		return false;
	}
	Direct('p', img->base, img->tiling.size); // and the game, until the GPU has read it
	if (g_compview.va) { // whoever writes there next has to wait for it
		const uint64_t lo = img->base, hi = lo + img->tiling.size;
		int i = 0;
		while (i < g.batch.nview && (g.batch.view_lo[i] != lo || g.batch.view_hi[i] != hi)) i++;
		if (i == g.batch.nview) g.batch.view_lo[i] = lo, g.batch.view_hi[i] = hi, g.batch.nview++;
	}
	BatchAddBoCat(c->bo.handle, 3);
	for (int i = 0; i < *n; i++) c->sub[part[i]].gen = gen[part[i]], c->sub[part[i]].src = 1;
	*n = 0;
	return true;
}
// A texture seen for the first time is laid out by the GPU itself, right before the draw that reads it. By the CPU every frame with
// many new ones (a scene change, a door) had to wait for the workers: 20-47 ms each time in The Order 1886. Small ones stay with the
// workers: there a barrier costs more than the bytes. BCPS_NATIVE_TEX_GPU=0 or live 0x80000: all by the workers.
static uint64_t g_texgpu_n, g_texgpu_b, g_texgpu_no;
static bool LaneTooEarly(uint64_t seq) { return g_lane.prep && g.batch.ndraws && IN_BATCH(seq); }
// Memory the game's textures lie in is registered with the kernel only where something else needs it. Registering it for this alone made
// each submission dearer for good: 1.6 GB more in God of War, 16.6 -> 18.7 ms a frame and single draws of 1 to 5 ms.
#define TEX_GPU_ANYWAY (16u << 20) // from this size on the CPU would take 20 ms and more, and there are few of them
static bool Registered(uint64_t lo, uint64_t size);
static struct { uint64_t src, va; uint32_t h[4]; int n; } g_texview; // TexGpuReady: where TexGpu reads it (DmView)
static uint64_t g_texgpu_view;
static bool TexGpuReady(const TexJob* j, uint32_t sw, bool addrlib) {
	static int64_t least = -1;
	if (least < 0) {
		const char* e = getenv("BCPS_NATIVE_TEX_GPU"); // KB from which on; 0: never
		least = (e && *e ? atoll(e) : 128) << 10;
	}
	static const BcpsNativeDraw any;
	const GcnTiling* const      tl = &j->tl;
	char                        err[256];
	g_texgpu_why = "small, switched off or for the compute ring";
	if (!least || (int64_t)tl->size < least || (bcps_native_live() & 0x80000) || g_lane.prep || !g.live_draw) return false;
	g_texgpu_why = "no room in the batch";
	if (!BlitOn() || BlitNoRoom()) return false;
	g_texgpu_why = "its layout";
	if (!TileOk(tl)) return false;
	if (addrlib && (j->is3d || !sw || tl->thick > 1 || tl->depth > 1 || (tl->block && !CompBlocks(tl, tl->levels)))) return false;
	if (!addrlib && (tl->levels != 1 || tl->block || (j->slice & 0xff))) return false;
	// Pictures the GPU draws into may lie there: their contents are not in the game's memory, and the workers would not see them either.
	g_texgpu_why = "the GPU writes there";
	if (GWroteLately((uintptr_t)j->src, tl->size) || CpDirtyOverlap((uintptr_t)j->src, tl->size)) return false;
	g_texview.src = (uintptr_t)j->src;
	if ((g_texview.va = DmView((uintptr_t)j->src, tl->size, g_texview.h, &g_texview.n))) return true;
	g_texgpu_why = "its memory is not registered";
	if (tl->size < TEX_GPU_ANYWAY && !Registered((uintptr_t)j->src, tl->size)) return false;
	g_texgpu_why = "the memory could not be registered";
	const uint64_t seq = g.batch.seq;
	if (RegisterMapRange(&any, (uintptr_t)j->src, tl->size, true, err, sizeof(err)) || g.batch.seq != seq || BlitNoRoom()) {
		g_texgpu_no++;
		return false;
	}
	return true;
}
// BCPS_NATIVE_TEX_GPU_CHECK=1 (slow, for finding out): what the workers would have made of such a texture is made as well, and when
// the GPU is done both are compared wherever the picture has bytes (its padding is nobody's). Not at once: a batch must not go out while a draw
// is being prepared (see CsQueue); the first form of this check did that and made God of War read pages that were not in the submission.
typedef struct { uint8_t *ref, *mask; uint64_t size, src, seq; NBo bo; GcnTiling tl; } TexRef;
static TexRef   g_texref[64];
static int      g_ntexref;
static uint64_t g_texref_bytes;
static void TexGpuCheck(const TexJob* j, const NBo* bo) {
	static int on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_TEX_GPU_CHECK") && *getenv("BCPS_NATIVE_TEX_GPU_CHECK") == '1';
	static uint8_t seen[1u << 16];
	const uint32_t k = (uint32_t)(((uint64_t)(uintptr_t)j->src >> 8) * 0x9e3779b1u) >> 16;
	if (!on || j->tl.first || seen[k & 0xffff] >= 2 || g_ntexref == 64 || g_texref_bytes + 2 * j->size > 256u << 20) return;
	static uint64_t frame;
	static double   spent;
	if (frame != g_frame_no) frame = g_frame_no, spent = 0;
	if (spent > 200e3) return; // The Last of Us stops by itself when the GPU gives no answer for two seconds
	const double t0 = NowUs();
	seen[k & 0xffff]++;
	TexRef r = {.size = j->size, .src = (uintptr_t)j->src, .seq = g.batch.seq, .bo = *bo, .tl = j->tl};
	if (j->packed) {
		uint8_t *lin = malloc(j->packed), *ones = malloc(j->packed);
		uint64_t o = 0;
		for (uint32_t m = 0; m < j->tl.levels; m++) {
			uint32_t ew, eh, ed;
			GcnMipElems(&j->tl, m, j->dz, &ew, &eh, &ed);
			GcnGatherMipStridedRows(&j->tl, j->linear, m, j->dz, j->src, lin + o, ew, (size_t)ew * eh * (j->tl.bits / 8), 0, ~0u);
			o += (uint64_t)ew * eh * ed * (j->tl.bits / 8);
		}
		memset(ones, 0xff, j->packed);
		void *   sw = NULL, *mask = NULL;
		uint64_t size = 0;
		unsigned mode = 0, align = 0;
		char     err[200] = "";
		const bool ok = !g.texture_fn(j->w, j->h, j->d, j->tl.levels, j->tl.bits / 8, j->tl.block, j->is3d, lin, &sw, &size, &mode, &align, err, sizeof(err)) &&
		                !g.texture_fn(j->w, j->h, j->d, j->tl.levels, j->tl.bits / 8, j->tl.block, j->is3d, ones, &mask, &size, &mode, &align, err, sizeof(err)) && size == j->size;
		r.ref = sw, r.mask = mask;
		free(lin), free(ones);
		if (!ok) {
			fprintf(stderr, "NATIVE-TEX-GPU-CHECK no reference for %#llx: %s\n", (unsigned long long)r.src, err);
			free(sw), free(mask);
			return;
		}
	} else {
		r.ref = calloc(1, j->size), r.mask = malloc(j->size);
		uint8_t* const ones = malloc(j->tl.size);
		memset(ones, 0xff, j->tl.size), memset(r.mask, 0, j->size);
		GcnGatherMipStridedRows(&j->tl, 0, 0, j->dz, j->src, r.ref, j->pitch, j->slice, 0, ~0u);
		GcnGatherMipStridedRows(&j->tl, 0, 0, j->dz, ones, r.mask, j->pitch, j->slice, 0, ~0u);
		free(ones);
	}
	g_texref_bytes += 2 * j->size;
	g_texref[g_ntexref++] = r;
	spent += 2 * (NowUs() - t0); // comparing takes about as long again
}
static void TexRefCompare(void) { // what the GPU has finished by now; sending a batch from here would pass by the bookkeeping of the labels
	static uint64_t same, other, gone;
	int             left = 0;
	if (!g_ntexref) return;
	for (int i = 0; i < g_ntexref; i++) {
		TexRef* const r = &g_texref[i];
		if (IN_BATCH(r->seq)) {
			g_texref[left++] = *r;
			continue;
		}
		const NImgCache* e = NULL;
		for (int k = 0; k < IMG_CACHE_MAX && !e; k++)
			if (g.img_cache[k].on && g.img_cache[k].base == r->src && g.img_cache[k].bo.va == r->bo.va && g.img_cache[k].bo.cpu == r->bo.cpu) e = &g.img_cache[k];
		for (int k = i + 1; k < g_ntexref; k++)
			if (g_texref[k].bo.va == r->bo.va) e = NULL; // filled again in this frame
		uint64_t bad = 0, first = 0, total = 0;
		if (!e) gone++;
		else {
			const uint8_t* const b = r->bo.cpu;
			for (uint64_t o = 0; o < r->size; o++)
				if (r->mask[o]) {
					total++;
					if (r->ref[o] != b[o] && !bad++) first = o;
				}
			bad ? other++ : same++;
			if ((bad && other < 40) || (same + other) % 50 == 0 || (r->tl.thick > 1 && same < 300))
				fprintf(stderr, "NATIVE-TEX-GPU-CHECK same %llu different %llu gone %llu: %#llx+%#llx %ux%ux%u levels %u layers %u bits %u block %u tile %u micro %u swizzle %u: %llu of %llu bytes, from %#llx\n", (unsigned long long)same,
				        (unsigned long long)other, (unsigned long long)gone, (unsigned long long)r->src, (unsigned long long)r->tl.size, r->tl.width, r->tl.height, r->tl.depth, r->tl.levels, r->tl.layers, r->tl.bits, r->tl.block,
				        r->tl.tile, r->tl.micro, r->tl.swizzle, (unsigned long long)bad, (unsigned long long)total, (unsigned long long)first);
		}
		g_texref_bytes -= 2 * r->size;
		free(r->ref), free(r->mask);
	}
	g_ntexref = left;
}
static struct { uint64_t va, size, op, src, frame; uint32_t w, h, parts, bits, seq; uint8_t levels, sw, block; } g_texlast[16];
static uint32_t g_ntexlast;
static bool TexGpu(const TexJob* j, const NBo* bo, uint32_t sw, bool addrlib) {
	const GcnTiling* const tl = &j->tl;
	const uint64_t         va = bo->va;
	const uint32_t         handle = bo->handle;
	const uint32_t         b = tl->block ? 4 : 1, bpe = tl->bits / 8;
	// J->D, what the place was made for: the layers of the layout may be rubbish (DEPTH of a plain picture with levels).
	const uint32_t parts = addrlib ? (j->d ? j->d : 1) : j->dz ? j->dz : 1;
	g_texgpu_why = "its place is not mapped";
	if (VmPrefix(va, j->size) < j->size || bo->size < j->size) { // the GPU would write past what it has and stop
		if (g_tex_lost++ < 20)
			fprintf(stderr, "NATIVE-TEX-LOST %#llx: %#llx bytes at %#llx, room %#llx, mapped %#llx\n", (unsigned long long)(uintptr_t)j->src, (unsigned long long)j->size,
			        (unsigned long long)va, (unsigned long long)bo->size, (unsigned long long)VmPrefix(va, j->size));
		return false;
	}
	g_texgpu_why = "too many parts or their layout";
	if ((uint64_t)parts * tl->levels > 2048) return false;
	g_texgpu_why = "the batch is full";
	if (g.batch.ndraws + (int)(parts * tl->levels / BLIT_ITEMS_MAX) + 8 > (int)BATCH_SLOTS || g.batch.ib_bytes + 256 * 1024 > g.ib.size) return false;
	TileItem it[BLIT_ITEMS_MAX];
	const bool view = g_texview.va && g_texview.src == (uintptr_t)j->src;
	for (int pass = 0; pass < 2; pass++) { // first whether everything can be done
		int n = 0;
		if (pass) BatchAddBoCat(handle, 3);
		for (int i = 0; pass && view && i < g_texview.n; i++) BatchAddBoCat(g_texview.h[i], 4);
		for (uint32_t l = tl->first; l < tl->levels; l++) {
			uint32_t w, h, d;
			GcnMipElems(tl, l, addrlib ? 0 : j->dz, &w, &h, &d);
			for (uint32_t z = 0; z < parts; z++) {
				uint32_t* const o = it[n].img;
				g_texgpu_why = "the layout of a level";
				if (!TileParOf(tl, j->linear, l, z, w, h, &it[n].p)) return false;
				g_texgpu_why = "no view of a level";
				if (!addrlib) {
					if (!BlitDesc(va + (uint64_t)z * j->slice, j->pitch, h, 1, 0, 0, bpe, o)) return false;
				} else {
					if (!BlitDescLev(va, (tl->width + b - 1) / b, (tl->height + b - 1) / b, parts, z, sw, bpe, l, o)) return false;
					o[3] |= l << 12 | l << 16, o[5] |= (tl->levels - 1) << 4;
				}
				if (++n == BLIT_ITEMS_MAX || (l == tl->levels - 1 && z == parts - 1)) {
					if (pass && !TileQueue(false, view ? g_texview.va : (uintptr_t)j->src, tl->size, it, n)) {
						g_texgpu_no++, g_texgpu_why = "no place in the queue";
						return false; // the workers do all of it; what is queued here writes the same
					}
					n = 0;
				}
			}
		}
	}
	Direct('l', (uintptr_t)j->src, tl->size); // the game may not write there before the GPU has read it
	g_texgpu_n++, g_texgpu_b += tl->size, g_texgpu_view += view;
	static int say = -1; // BCPS_NATIVE_TEX_SAY=1: a line for every texture the GPU lays out
	if (say < 0) say = getenv("BCPS_NATIVE_TEX_SAY") && *getenv("BCPS_NATIVE_TEX_SAY") == '1';
	if (say)
		fprintf(stderr, "NATIVE-TEX-SAY frame %llu op %llu %#llx -> %#llx + %#llx (room %#llx): %ux%u pitch %u, %u bits, block %u, levels %u-%u, %u layers, dz %u, %s mode %u, row %u, slice %#llx\n", (unsigned long long)g_frame_no, (unsigned long long)g_op_seq,
		        (unsigned long long)(uintptr_t)j->src, (unsigned long long)va, (unsigned long long)j->size, (unsigned long long)bo->size, tl->width, tl->height, tl->mip_pitch[0], tl->bits, tl->block, tl->first, tl->levels, parts, j->dz, addrlib ? "laid out" : "rows", sw, j->pitch, (unsigned long long)j->slice);
	g.st.tex_gpu++;
	const uint32_t at = g_ntexlast++ & 15;
	g_texlast[at].va = va, g_texlast[at].size = j->size, g_texlast[at].op = g_op_seq, g_texlast[at].src = (uintptr_t)j->src, g_texlast[at].frame = g_frame_no;
	g_texlast[at].w = tl->width, g_texlast[at].h = tl->height, g_texlast[at].parts = parts, g_texlast[at].bits = tl->bits, g_texlast[at].seq = (uint32_t)g.batch.seq;
	g_texlast[at].levels = (uint8_t)tl->levels, g_texlast[at].sw = (uint8_t)sw, g_texlast[at].block = (uint8_t)tl->block;
	TexGpuCheck(j, bo);
	return true;
}
// PEND: also a plain picture, because queued work writes its bytes in the game's memory right now.
static bool ListOn(void);
static char g_comp_said[512]; // the parts of the last picture put together, for BCPS_NATIVE_LIST
static bool TargetSyncOut(const BcpsNativeDraw* d, NTarget* t, char* err, size_t errlen);
static bool TargetTileable(const NTarget* t);
static bool TargetMemHit(const NTarget* t, uint64_t base, uint64_t size);
static uint64_t TargetMemSize(const NTarget* t);
// Where the picture of an address was last: the pool may hold hundreds, some KB apart.
static uint8_t g_comp_at[1024];
_Static_assert(COMP_MAX <= 256, "g_comp_at");
static inline uint32_t CompHint(uint64_t base) { return (uint32_t)((base >> 8) * 0x9e3779b185ebca87ull >> 54); }
static bool CompSame(const CompImg* c, const BcpsNativeImage* img) { return c->base == img->base && c->lane == g_lane.prep && !memcmp(&c->tl, &img->tiling, sizeof(c->tl)); }
// The next draw of the same frame that reads a picture put together from the game's memory alone (textures a dispatch has just written:
// hundreds of draws may read each). Nothing wrote its bytes since, no target and no result of a dispatch lies there: it is what it
// was, and nobody has to look at the memory, the targets and the mappings again. ~/ab/d/off 8000000: as before.
static bool CompStands(CompImg* c, const BcpsNativeImage* img, uint64_t base, uint64_t size) { // IMG, cold memory, is seldom looked at
	if (c->again.agen != g_frame_no + 1 || c->again.asig != g_sig_frame || c->again.tgen != g_tgt_gen + g_tgt_va_gen) return false;
	if (g_gw_at - c->again.gw > 256 || (bcps_native_live() & 0x8000000)) return false;
	for (uint32_t k = c->again.gw; k != g_gw_at; k++)
		if (g_gw[k % GW_MAX].lo < base + size && base < g_gw[k % GW_MAX].hi) return false;
	c->again.gw = g_gw_at;
	if (c->again.cdirty != g_cp_dirty_gen || c->again.cver != g_cpimg_ver) {
		if (!ImgMemoCpClear(img, img->tiling.size)) return false;
		c->again.cdirty = g_cp_dirty_gen, c->again.cver = g_cpimg_ver;
	}
	CompUse(c);
	g_comp_hits++, g_comp_agains++, g.st.direct++;
	return true;
}
static void CompUse(CompImg* c) {
	if (g_comp_used != g.target_gen) g_comp_used = g.target_gen, g_ncomp_dr = 0;
	const int i = (int)(c - g_comp);
	bool there = false;
	for (int k = 0; k < g_ncomp_dr; k++) there |= g_comp_dr[k] == i;
	if (!there && g_ncomp_dr < COMP_MAX) g_comp_dr[g_ncomp_dr++] = (uint16_t)i;
	c->use = g.target_gen, c->frame = g_frame_no;
}
static bool CompAgain(const BcpsNativeImage* img, uint8_t* table) {
	const uint32_t i = g_comp_at[CompHint(img->base)];
	if (i >= (uint32_t)g_ncomp) return false;
	CompImg* const c = &g_comp[i];
	if (c->again.agen != g_frame_no + 1 || memcmp(c->again.sharp, img->sharp, 32) || !CompSame(c, img) || !CompStands(c, img, img->base, img->tiling.size)) return false;
	memcpy(table + P4G_BIND_AT(img->slot), c->again.desc, 32);
	if (CompMemo()) ImgMemoStore(img, 3, (int)i, c->bo.va, c->id, c->again.desc);
	return true;
}
static int CompImage0(const BcpsNativeDraw* d, const BcpsNativeImage* img, uint8_t* table, bool pend, char* err, size_t errlen) {
	static int on = -1;
	if (on < 0) on = !getenv("BCPS_NATIVE_COMPOSE") || *getenv("BCPS_NATIVE_COMPOSE") != '0', g_comp_late = !getenv("BCPS_NATIVE_COMPOSE_LATE") || *getenv("BCPS_NATIVE_COMPOSE_LATE") != '0';
	const GcnTiling* tl = &img->tiling;
	const uint32_t*  t = img->sharp;
	const uint32_t   type = t[3] >> 28, bpe = tl->bits / 8, levels = tl->levels ? tl->levels : 1;
	// A 3D picture of one level whose bytes queued work may write (Horizon puts one of 512x512x4 into memory that dispatches fill too,
	// at another address each frame): its slices are the layers.
	static int vols = -1;
	if (vols < 0) vols = !getenv("BCPS_NATIVE_COMPOSE_3D") || *getenv("BCPS_NATIVE_COMPOSE_3D") != '0';
	const bool     vol = vols && type == 10 && pend && levels == 1 && tl->layers <= 1 && tl->depth && BlitOn() && TileOk(tl) && !CpDirtyOverlap(img->base, tl->size);
	const uint32_t layers = vol ? tl->depth : tl->layers ? tl->layers : 1;
	if (!on || (layers == 1 && levels == 1 && !pend && !(bpe == 1 && StencilAt(img->base))) || (type == 10 && !vol) || !g.live_draw || g.env_nodirect || (tl->block && (!pend || !CompBlocks(tl, levels))) || tl->samples != 1 || tl->bits % 8 || !bpe ||
	    (tl->depth > 1 && !vol) || levels > 16 || (uint64_t)layers * levels > COMP_SUB_MAX || levels != ((t[3] >> 16) & 0xfu) + 1 || !tl->size || img->base + tl->size < img->base)
		return 0;
	// Who has each part?
	CompSrc  src[COMP_SUB_MAX];
	uint32_t nlive = 0, ndepth = 0;
	const uint64_t end = img->base + tl->size;
	int            again = 0;
	const bool cps = CpDirtyOverlap(img->base, tl->size);
	NTarget* const stencil = bpe == 1 ? StencilAt(img->base) : NULL;
	bool any = cps || pend || stencil;
search:
	nlive = ndepth = 0;
	if (!any && !AnyTargetBegins(img->base, end)) return 0;
	any = true;
	// The results of dispatches that may have a part: found once, not for each of up to hundreds of parts.
	struct { CpImg* e; uint64_t lo, st; } may[128];
	int nmay = 0;
	for (int i = 0; cps && i < g_cp_dirty_n; i++) {
		const CpDirtyRef* const r = &g_cp_dirty_refs[i];
		if (r->kind == 0 || !RangeOverlap(img->base, tl->size, r->base, r->size)) continue;
		CpImg* e = &g.cp_img[r->idx];
		if (!e->on || !e->dirty || e->bpe != bpe || !e->dz || e->mip >= 16 || e->tl.mip_size[e->mip] % e->dz) continue;
		if (e->tl.mip_size[e->mip] < e->dz || e->pitch != (e->pitch * bpe + 255u) / 256u * 256u / bpe) continue;
		if (nmay == 128) {
			g_comp_no[5]++;
			return 0;
		}
		may[nmay].e = e, may[nmay].lo = e->base + e->tl.mip_offset[e->mip], may[nmay++].st = e->tl.mip_size[e->mip] / e->dz;
	}
	for (uint32_t l = 0, n = 0; l < levels; l++) {
		uint32_t mw, mh, md;
		GcnMipElems(tl, l, 0, &mw, &mh, &md);
		if (tl->mip_size[l] % layers) return 0;
		const uint64_t step = tl->mip_size[l] / layers;
		for (uint32_t z = 0; z < layers; z++, n++) {
			const uint64_t at = img->base + tl->mip_offset[l] + z * step;
			src[n].tg = NULL, src[n].cp = NULL, src[n].cpz = 0, src[n].st = false;
			if (at == img->base && stencil && stencil->on && stencil->width >= mw && stencil->height >= mh) src[n].tg = stencil, src[n].st = true;
			for (int ai = vol && tl->thick > 1 ? -1 : g_target_va_head[TargetVaBucket(at)]; ai >= 0; ai = g_target_va_next[ai]) {
				NTarget* x = &g.targets[ai];
				if (x->guest_va != at || x->kind > 1 || x->bpe != bpe || x->width < mw || x->height < mh) continue;
				if (!src[n].tg || x->content_gen > src[n].tg->content_gen) src[n].tg = x, src[n].st = false;
			}
			for (int i = 0; i < nmay; i++) {
				CpImg* const   e = may[i].e;
				const uint64_t lo = may[i].lo, st = may[i].st;
				if (at < lo || (at - lo) % st || (at - lo) / st >= e->dz || e->w < mw || e->h < mh) continue;
				if (src[n].cp && src[n].cp->wgen > e->wgen) continue;
				src[n].cp = e, src[n].cpz = (uint32_t)((at - lo) / st);
			}
			if (src[n].tg && src[n].cp) { // the later one
				if (src[n].tg->content_gen > src[n].cp->wgen) src[n].cp = NULL;
				else src[n].tg = NULL;
			}
			nlive += src[n].tg || src[n].cp;
			ndepth += src[n].tg && src[n].tg->kind == 1 && !src[n].st;
		}
	}
	if (ListOn())
		for (uint32_t n = 0, at = 0; n < layers * levels && at + 60 < sizeof(g_comp_said); n++)
			at += (uint32_t)snprintf(g_comp_said + at, sizeof(g_comp_said) - at, " %s%#llx:%llu", src[n].tg ? "t" : src[n].cp ? "c" : "-", (unsigned long long)(src[n].tg ? src[n].tg->bo.va : src[n].cp ? src[n].cp->bo.va : 0),
			                         (unsigned long long)(src[n].tg ? src[n].tg->content_gen : src[n].cp ? src[n].cp->wgen : 0));
	if (!nlive && !pend) return 0;
	// Cube maps and long arrays of plain colour are put together here too. LincUpdate, which had them before, can only refresh an
	// entry the image cache still has; without one the CPU read the faces back, and a game that draws its surroundings anew each
	// frame waited for the GPU 3 to 6 ms each time (Bloodborne with a finished save). ~/ab/d/off 10000000: as before.
	if ((bcps_native_live() & 0x10000000) && levels == 1 && layers >= 6 && layers <= LINC_MAX_LAYERS && !ndepth && !cps && !pend && g.env_layer_inc && BlitSite(2)) return 0;
	const bool blit = BlitOn();
	// The rest is read by the GPU itself where the game keeps it.
	const uint32_t tiling = (t[3] >> 20) & 0x1fu;
	const bool     linear = tiling == 8 || tiling == 31;
	bool           tile = false;
	if (blit && nlive < layers * levels && TileOk(tl)) {
		const uint64_t seq = g.batch.seq;
		// Queued work may be writing there: then by the same address as that work.
		g_compview.va = 0;
		if (!pend && g.batch.nview < VIEW_MAX && !BatchOverlapsPending(img->base, tl->size)) {
			CompImg* const c = &g_comp[g_comp_at[CompHint(img->base)]]; // the look at the kernel's list of mappings holds for the frame
			DmFresh();
			if (g_ncomp && c->base == img->base && c->tl.size == tl->size && c->view && c->view_frame == g_frame_no && c->view_gen == g_dm.gen)
				g_compview.va = c->view, g_compview.n = c->nviewh, memcpy(g_compview.h, c->viewh, sizeof(c->viewh));
			else g_compview.va = CanRead(d, img->base, tl->size) ? DmView(img->base, tl->size, g_compview.h, &g_compview.n) : 0;
		}
		g_compview.va ? g_compview_n++ : g_compview_no++;
		tile = g_compview.va || !RegisterMapRange(d, img->base, tl->size, true, err, errlen);
		if (g.batch.seq != seq && !again++) goto search; // a mapping had to wait for the batch
	}
	if (blit && pend && !tile) {
		g_comp_no[4]++;
		return 0;
	}
	int at = g_comp_at[CompHint(img->base)], old = -1;
	if (at >= g_ncomp || !CompSame(&g_comp[at], img) || g_comp[at].layers != layers || g_comp[at].levels != levels || g_comp[at].bpe != bpe) at = -1;
	for (int i = 0; i < g_ncomp && at < 0; i++) {
		const CompImg* c = &g_comp[i];
		if (c->base == img->base && c->w == tl->width && c->h == tl->height && c->layers == layers && c->levels == levels && c->bpe == bpe && c->lane == g_lane.prep && !memcmp(&c->tl, tl, sizeof(*tl))) at = i;
	}
	for (int i = 0; i < g_ncomp && at < 0; i++) {
		const CompImg* c = &g_comp[i];
		if (c->use != g.target_gen && (old < 0 || c->frame < g_comp[old].frame) && !BatchHasBo(c->bo.handle) && !(c->stage.handle && BatchHasBo(c->stage.handle))) old = i;
	}

	if (!blit) { // no copies here (a dispatch on its own way): good only if CompAhead has put it together
		bool ready = at >= 0 && !pend && (nlive == layers * levels || g_comp[at].sig_frame == g_frame_no);
		for (uint32_t n = 0; ready && n < layers * levels; n++) {
			if (src[n].tg) ready = g_comp[at].sub[n].src == ((uint64_t)src[n].tg->bo.uid << 2 | 2) && g_comp[at].sub[n].gen == (src[n].st ? src[n].tg->content_gen : ViewGen(src[n].tg));
			else if (src[n].cp) ready = g_comp[at].sub[n].src == ((uint64_t)src[n].cp->bo.uid << 2 | 3) && g_comp[at].sub[n].gen == src[n].cp->wgen;
			else ready = g_comp[at].sub[n].src == 1;
		}
		if (!ready) {
			g_comp_no[0]++;
			return 0;
		}
	}
	if (at < 0) {
		char     terr[256] = "";
		unsigned sw = 0, align = 0;
		uint64_t size = 0;
		const uint32_t vb = tl->block ? 4 : 1;
		const uint64_t vslice = vol ? (((uint64_t)(tl->width + vb - 1) / vb * bpe + 255) & ~255ull) * ((tl->height + vb - 1) / vb) : 0;
		if (vol) size = vslice * layers;
		else if (!g.texture_into_fn || g.texture_into_fn(tl->width, tl->height, layers, levels, bpe, tl->block, 0, (const void*)(uintptr_t)img->base, NULL, 0, &sw, &size, &align, terr, sizeof(terr)) != 1) size = 0;
		if (!size || sw > 31 || size > COMP_ROOM / 2) {
			g_comp_no[1]++;
			return 0;
		}
		// The place that was not used for longest, once it is idle; a new one while there are any. Rather one whose memory is large enough:
		// a scene that streams its textures puts a dozen new ones together each frame, and memory made and given back for each of them
		// (create, map, first touch, unmap, close) was a fifth of this thread's time in God of War while walking.
		// Memory comes in steps of a quarter of a power of two for that. ~/ab/d/off 4000000: as before.
		const bool fits = !(bcps_native_live() & 0x4000000);
		uint64_t room = size;
		if (fits) {
			room = room < 0x40000 ? 0x40000 : room;
			const uint64_t step = 1ull << (61 - __builtin_clzll(room - 1));
			room = (room + step - 1) & ~(step - 1);
			int fit = -1;
			for (int i = 0; i < g_ncomp; i++) {
				const CompImg* c = &g_comp[i];
				if (c->use == g.target_gen || c->frame + 2 > g_frame_no || c->bo.size < size || c->bo.size > room * 2 || BatchHasBo(c->bo.handle) || (c->stage.handle && BatchHasBo(c->stage.handle))) continue;
				if (fit < 0 || c->bo.size < g_comp[fit].bo.size || (c->bo.size == g_comp[fit].bo.size && c->frame < g_comp[fit].frame)) fit = i;
			}
			if (fit >= 0 && (g_ncomp == COMP_MAX || g_comp[fit].frame + 60 <= g_frame_no)) old = fit;
		}
		if (g_ncomp < COMP_MAX && (old < 0 || g_comp[old].frame + 60 > g_frame_no)) at = g_ncomp;
		else if ((at = old) < 0) {
			g_comp_no[2]++;
			return 0;
		}
		CompImg* c = &g_comp[at];
		const NBo      had = c->bo;
		const bool     keep = at < g_ncomp && had.handle && (fits ? had.size >= size && had.size <= room * 2 : c->size == size);
		if (at < g_ncomp && !keep) BoFree(&c->bo);
		if (at < g_ncomp) BoFree(&c->stage);
		memset(c, 0, sizeof(*c));
		if (keep) c->bo = had;
		else if (BoCreate(room, 0, COMP_VA + (uint64_t)at * COMP_ROOM, 0, &c->bo, terr, sizeof(terr))) {
			fprintf(stderr, "NATIVE-COMPOSE no memory for %llu bytes: %s\n", (unsigned long long)size, terr);
			memset(c, 0, sizeof(*c));
			g_comp_no[2]++;
			return 0;
		}
		if (at == g_ncomp) g_ncomp++;
		c->base = img->base, c->size = size, c->sw = sw, c->vol = vslice, c->tl = *tl, c->lane = g_lane.prep, c->id = ++g_comp_ids;
		c->w = tl->width, c->h = tl->height, c->layers = layers, c->levels = levels, c->bpe = bpe, c->nsub = layers * levels;
		static int said;
		if (said < 40)
			said++, fprintf(stderr, "NATIVE-COMPOSE %#llx %ux%u layers=%u levels=%u bpe=%u sw=%u %llu KB, %u of %u parts rendered, %u of them depth\n", (unsigned long long)c->base,
			                c->w, c->h, layers, levels, bpe, sw, (unsigned long long)(size >> 10), nlive, c->nsub, ndepth);
	}
	CompImg* const c = &g_comp[at];
	g_comp_at[CompHint(img->base)] = (uint8_t)at, c->again.agen = 0;
	c->view = tile ? g_compview.va : 0, c->view_frame = g_frame_no, c->view_gen = g_dm.gen, c->nviewh = g_compview.n, memcpy(c->viewh, g_compview.h, sizeof(c->viewh));
	const uint32_t gw0 = g_gw_at;
	uint32_t desc[8];
	const char* why = Gfx10Image(t, desc, c->bo.va, c->sw, true, GuestOk);
	if (why) {
		g_comp_no[3]++;
		return 0;
	}
	// Parts from the game's memory: looked at once a frame.
	uint64_t gsig[COMP_SUB_MAX];
	const bool checked = nlive < c->nsub && ((pend && !g_comp_idle) || c->sig_frame != g_frame_no);
	bool     guest = false, inflight = false;
	if (checked) {
		for (uint32_t l = 0, n = 0; l < levels; l++)
			for (uint32_t z = 0; z < layers; z++, n++) {
				gsig[n] = 0;
				if (src[n].tg || src[n].cp) continue;
				const uint64_t step = vol ? tl->size : tl->mip_size[l] / layers, ga = vol ? img->base : img->base + tl->mip_offset[l] + z * step;
				if (vol && n && !src[0].tg && !src[0].cp) { // the bytes of a slice are not in one piece everywhere: looked at as a whole
					gsig[n] = gsig[0];
					guest |= c->sub[n].src != 1 || c->sub[n].gen != gsig[n];
					continue;
				}
				if (tile && step && BatchOverlapsPending(ga, step) && !CpDirtyOverlap(ga, step)) {
					const uint64_t w = GWritten(ga, step);
					if (w && w != ~0ull) {
						gsig[n] = w | 1ull << 63, inflight = true;
						guest |= c->sub[n].src != 1 || c->sub[n].gen != gsig[n];
						continue;
					}
				}
				if (!step || !CanRead(d, ga, step) || CpDirtyOverlap(ga, step) || BatchOverlapsPending(ga, step)) {
					g_comp_no[4]++;
					return 0;
				}
				gsig[n] = (MemoSig((const uint8_t*)(uintptr_t)ga, step) ^ (pend ? GWroteLately(ga, step) * 0x9e3779b185ebca87ull : 0)) | 1;
				guest |= c->sub[n].src != 1 || c->sub[n].gen != gsig[n];
			}
	}
	if (guest && !tile) {
		if (!c->stage.handle && BoCreate((c->size + 0x10000) * 2 + 65536ull * c->nsub, 0, c->bo.va + COMP_ROOM / 2, 0, &c->stage, err, errlen)) return -1;
		if (BatchHasBo(c->stage.handle)) { // the queued copies still read it
			g_comp_no[5]++;
			return 0;
		}
	}
	CompQ    q = {0};
	uint64_t stage_at = 0;
	TileItem ti[BLIT_ITEMS_MAX];
	uint32_t tn[BLIT_ITEMS_MAX];
	int      nti = 0;
	for (uint32_t l = 0, n = 0; l < levels; l++) {
		uint32_t mw, mh, md;
		GcnMipElems(tl, l, 0, &mw, &mh, &md);
		uint64_t level_at = ~0ull; // where this level lies in the stage
		for (uint32_t z = 0; z < layers; z++, n++) {
			bool ok = true;
			uint64_t gen, from;
			if (src[n].tg) {
				gen = src[n].st ? src[n].tg->content_gen : ViewGen(src[n].tg), from = (uint64_t)src[n].tg->bo.uid << 2 | 2;
				if (c->sub[n].gen == gen && c->sub[n].src == from) continue;
				ok = BlitDesc(src[n].tg->bo.va + (src[n].st ? src[n].tg->stencil_off : 0), src[n].tg->width, src[n].tg->height, 1, 0,
				              src[n].st ? src[n].tg->stencil_sw : src[n].tg->sw_mode, bpe, q.desc[q.k]);
			} else if (src[n].cp) {
				const CpImg* e = src[n].cp;
				gen = e->wgen, from = (uint64_t)e->bo.uid << 2 | 3;
				if (c->sub[n].gen == gen && c->sub[n].src == from) continue;
				ok = CpSliceDesc(e, src[n].cpz, q.desc[q.k]);
			} else {
				if (!guest || (c->sub[n].src == 1 && c->sub[n].gen == gsig[n])) continue;
				gen = gsig[n], from = 1;
				if (tile) {
					uint32_t sd[8];
					if (!TileParOf(tl, linear, l, z, mw, mh, &ti[nti].p) || !CompSubDesc(c->bo.va, c, z, l, sd)) {
						g_comp_no[6]++;
						return 0;
					}
					memcpy(ti[nti].img, sd, 32);
					tn[nti++] = n, g_comp_guest++;
					if (nti == BLIT_ITEMS_MAX && !CompTile(d, c, img, ti, tn, gsig, &nti)) return 0;
					continue;
				}
				const uint32_t pitch = (mw * bpe + 255u) / 256u * 256u / bpe;
				const uint64_t slice = (uint64_t)pitch * mh * bpe;
				// All layers of the level at once: that is the quick way out of the console's layout.
				if (level_at == ~0ull) {
					char gerr[128] = "";
					level_at = stage_at, stage_at = (stage_at + slice * layers + 0xffff) & ~0xffffull;
					ok = stage_at <= c->stage.size && !GatherParallel(tl, tiling == 8 || tiling == 31, l, 0, (const uint8_t*)(uintptr_t)img->base, c->stage.cpu + level_at, pitch,
					                                                  (size_t)slice, gerr, sizeof(gerr));
				}
				uint8_t* const to = c->stage.cpu + level_at + slice * z;
				if (ok) FlushCpu(to, (size_t)slice);
				ok = ok && BlitDesc(c->stage.va + level_at + slice * z, pitch, mh, 1, 0, 0, bpe, q.desc[q.k]);
				g_comp_guest++;
			}
			if (!ok || !CompSubDesc(c->bo.va, c, z, l, q.desc[q.k] + 8)) {
				g_comp_no[6]++;
				return 0;
			}
			q.size[q.k][0] = mw, q.size[q.k][1] = mh, q.which[q.k] = n, q.gen[q.k] = gen, q.from[q.k] = from, q.k++;
			if (q.k == BLIT_ITEMS_MAX && !CompFlush(c, src, &q)) {
				g_comp_no[7]++;
				return 0;
			}
		}
	}
	if (!CompTile(d, c, img, ti, tn, gsig, &nti)) return 0;
	if (!CompFlush(c, src, &q)) {
		g_comp_no[7]++;
		return 0;
	}
	if (checked) c->sig_frame = inflight ? 0 : g_frame_no;
	if (c->stage.handle && c->stage_frame + 120 < g_frame_no && !BatchHasBo(c->stage.handle)) BoFree(&c->stage);
	CompUse(c);
	g_comp_hits++;
	g.st.direct++;
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	if (!nlive && !cps && !stencil && !AnyTargetOverlaps(img->base, tl->size) && ImgMemoCpClear(img, tl->size)) {
		c->again.agen = g_frame_no + 1, c->again.asig = g_sig_frame, c->again.tgen = g_tgt_gen + g_tgt_va_gen, c->again.gw = gw0;
		c->again.cdirty = g_cp_dirty_gen, c->again.cver = g_cpimg_ver;
		memcpy(c->again.sharp, t, 32), memcpy(c->again.desc, desc, 32);
		g_comp_lo[at] = img->base, g_comp_hi[at] = img->base + tl->size;
	}
	return 1;
}
// An array of pictures that dispatches wrote as an array: all of it lies in one copy of ours, and is read there.
static uint64_t g_arr_n;
static bool ArrayInPlace(const BcpsNativeImage* img, uint8_t* table) {
	static int on = -1; // BCPS_NATIVE_ARRAY_INPLACE=0: put together from its layers
	if (on < 0) on = !(getenv("BCPS_NATIVE_ARRAY_INPLACE") && *getenv("BCPS_NATIVE_ARRAY_INPLACE") == '0');
	const GcnTiling* tl = &img->tiling;
	if (!on || !g.live_draw || img->single_mip || img->sharp[3] >> 28 != 13 || tl->block || !CpDirtyOverlap(img->base, tl->size) || AnyTargetOverlaps(img->base, tl->size)) return false;
	CpImg* const e = CpFindImgSample(img, tl);
	if (!e || !e->on || !e->dirty || e->pitch != (e->pitch * e->bpe + 255u) / 256u * 256u / e->bpe) return false;
	for (int i = 0; i < g_cp_dirty_n; i++) { // and nothing else has parts of it
		if (g_cp_dirty_refs[i].kind == 0) {
			const CpBuf* const b = &g.cp_buf[g_cp_dirty_refs[i].idx];
			if (b->on && b->dirty && RangeOverlap(img->base, tl->size, b->base, b->size)) return false;
			continue;
		}
		const CpImg* const x = &g.cp_img[g_cp_dirty_refs[i].idx];
		if (x != e && x->on && x->dirty && RangeOverlap(img->base, tl->size, CpLo(x), CpLen(x))) return false;
	}
	uint32_t nt[8], desc[8];
	memcpy(nt, img->sharp, sizeof(nt));
	nt[3] = (nt[3] & ~(0x1fu << 20)) | (8u << 20);
	if (Gfx10Image(nt, desc, e->bo.va, e->sw, false, GuestOk)) return false;
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	CpUse(e);
	g.st.direct++, g.cp_direct++, g_arr_n++;
	return true;
}
static int CompImage(const BcpsNativeDraw* d, const BcpsNativeImage* img, uint8_t* table, bool pend, char* err, size_t errlen) {
	g_comp_said[0] = 0;
	g_lane.own = g_lane.prep;
	const int rc = CompImage0(d, img, table, pend, err, errlen);
	g_lane.own = false;
	if (ListOn() && img->tiling.levels > 1)
		for (int i = 0; i < g_cp_n; i++) {
			const CpImg* e = &g.cp_img[i];
			if (e->on && e->base == img->base)
				fprintf(stderr, "LIST   part mip=%u single=%d dirty=%d held=%d wgen=%llu out=%llu clean=%d(%d) pend=%d last=%u dirtyov=%d live=%d t2=%#x samples=%u bits=%u size=%#llx\n", e->mip, e->single_mip, e->dirty, e->held, (unsigned long long)e->wgen,
				        (unsigned long long)e->out_gen, e->clean_sig_valid, e->clean_sig_valid && CpSig(e) == e->clean_sig, IN_BATCH(e->pend_seq), (img->sharp[3] >> 16) & 0xfu, CpDirtyOverlap(img->base, img->tiling.size), g.live_draw,
				        img->sharp[3], img->tiling.samples, img->tiling.bits, (unsigned long long)img->tiling.size);
		}
	if (ListOn()) fprintf(stderr, "LIST   puts together %#llx levels=%u layers=%u pend=%d rc=%d no=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu%s\n", (unsigned long long)img->base, img->tiling.levels, img->tiling.layers, pend, rc,
		                      (unsigned long long)g_comp_no[0], (unsigned long long)g_comp_no[1], (unsigned long long)g_comp_no[2], (unsigned long long)g_comp_no[3], (unsigned long long)g_comp_no[4], (unsigned long long)g_comp_no[5],
		                      (unsigned long long)g_comp_no[6], (unsigned long long)g_comp_no[7], g_comp_said);
	return rc;
}
// A dispatch that goes its own way is a submission of its own and has no place for copies in front of it. The pictures it
// reads that consist of several rendered parts (a shadow array: 64 MB) are put together here, in the open batch, which is
// submitted before it. Done by the CPU instead it took 300 ms, each time.
static void CompAhead(const BcpsNativeCompute* c, char* err, size_t errlen) {
	bool any = false;
	for (int i = 0; c && c->images && i < c->nimages; i++) any |= !c->images[i].tab && (c->images[i].tiling.layers > 1 || c->images[i].tiling.levels > 1);
	if (!any || !c->table || c->table_bytes > P4G_TABLE_MAX || g_pb.pending || g.poisoned || BlitNoRoom()) return;
	const uint32_t slot = SlotFind(-1);
	if (slot == BATCH_SLOTS) return;
	BcpsNativeDraw fake = {0};
	fake.readable = c->readable, fake.readable_user = c->readable_user, fake.live_targets = true;
	fake.meta[0] = c->meta, fake.images = c->images, fake.nimages = c->nimages;
	NextTargetGen();
	TargetsRefreshActive();
	g_ndraw_imgs = g_ndraw_maps = 0;
	g.live_draw = true;
	g_prep_slot = (int)slot;
	uint8_t table[P4G_TABLE_MAX];
	for (int i = 0; i < c->nimages && !g.poisoned; i++) {
		const BcpsNativeImage* const m = &c->images[i];
		if (!m->tab && m->slot >= 0 && m->slot < P4G_BIND_MAX && m->base && m->tiling.size && m->tiling.bits && m->tiling.levels && (m->tiling.layers > 1 || m->tiling.levels > 1)) CompImage(&fake, m, table, false, err, errlen);
	}
	g_prep_slot = -1;
	if (errlen) err[0] = 0;
}
// A picture that lies across what this frame has drawn as something else: engines share one piece of memory among pictures that live
// one after the other, and may still name an old one. Its bytes are what the targets left there. They go into the memory and into the
// picture on the GPU, in the order of the queue; before, the batch was sent and waited for (Horizon: 4 ms a frame).
static int AliasImage(const BcpsNativeDraw* d, const BcpsNativeImage* img, uint8_t* table, char* err, size_t errlen) {
	static int on = -1;
	if (on < 0) on = !getenv("BCPS_NATIVE_ALIAS_IMAGE") || *getenv("BCPS_NATIVE_ALIAS_IMAGE") != '0';
	const GcnTiling* tl = &img->tiling;
	if (!on || !BlitOn() || !g.live_draw || !TileOk(tl) || CpDirtyOverlap(img->base, tl->size)) return 0;
	NTarget* in[16];
	int      n = 0;
	for (int i = 0; i < g.ntargets_active; i++) {
		NTarget* const t = &g.targets[g.targets_active[i]];
		if (!t->on || t->dead || !t->guest_va || !TargetMemHit(t, img->base, tl->size)) continue;
		// Of this frame, or of the end of the last one and still in the queue.
		if (t->content_gen <= g_frame_gen && !BatchOverlapsPending(t->guest_va, TargetMemSize(t))) continue;
		if (t->guest_newer || !TargetTileable(t) || n == 16) return 0;
		int k = n++; // the oldest first
		for (; k > 0 && in[k - 1]->content_gen > t->content_gen; k--) in[k] = in[k - 1];
		in[k] = t;
	}
	for (int k = 0; k < n; k++)
		if (!TargetSyncOut(d, in[k], err, errlen)) return 0;
	return n && GWritten(img->base, tl->size) ? CompImage(d, img, table, true, err, errlen) : 0;
}
static int PrepareTable(const BcpsNativeDraw* d, uint8_t* table, const BcpsNativeImage* img, char* err, size_t errlen);
// A picture with several samples per pixel. It is only ever fetched texel by texel, so a target larger than the picture (the
// PS4 rounds the pitch up) can be shown with its own size. One that nothing was drawn to reads as zero.
static int SamplesImage(const BcpsNativeImage* img, uint8_t* table) {
	uint32_t t[8], *const desc = (uint32_t*)(table + P4G_BIND_AT(img->slot));
	memcpy(t, img->sharp, sizeof(t));
	const uint32_t w = (t[2] & 0x3fffu) + 1, h = ((t[2] >> 14) & 0x3fffu) + 1, samples = 1u << ((t[3] >> 16) & 0xfu);
	NTarget*       best = NULL;
	for (int ai = g_target_va_head[TargetVaBucket(img->base)]; ai >= 0; ai = g_target_va_next[ai]) {
		NTarget* x = &g.targets[ai];
		if (x->on && x->kind <= 1 && x->guest_va == img->base && x->samples == samples && x->bpe * 8 == img->tiling.bits && x->width >= w &&
		    x->height >= h && (!best || x->content_gen > best->content_gen))
			best = x;
	}
	bool st = false;
	if (!best && img->tiling.bits == 8 && (best = StencilAt(img->base)) != NULL) {
		st = true;
		if (best->samples != samples || best->width < w || best->height < h) best = NULL;
	}
	const char* why = "no target of ours there";
	if (ListOn())
		fprintf(stderr, "LIST   samples slot=%d %#llx %ux%u x%u bits=%u from %#llx %ux%u bpe=%u gen=%llu dead=%d%s\n", img->slot, (unsigned long long)img->base, w, h, samples, img->tiling.bits,
		        best ? (unsigned long long)best->bo.va : 0, best ? best->width : 0, best ? best->height : 0, best ? best->bpe : 0, best ? (unsigned long long)best->content_gen : 0, best ? best->dead : 0, st ? " stencil" : "");
	if (best) {
		TargetSample(best);
		t[2] = (t[2] & ~0xfffffffu) | (best->width - 1) | (best->height - 1) << 14;
		why  = Gfx10Image(t, desc, best->bo.va + (st ? best->stencil_off : 0), st ? best->stencil_sw : best->sw_mode, false, GuestOk);
		if (!why) {
			g.dbg_direct++;
			g.st.direct++;
			return 0;
		}
	}
	memset(desc, 0, 32);
	static int told;
	if (told++ < 16)
		fprintf(stderr, "NATIVE-SAMPLES picture at %#llx, %ux%u x%u, %u bits, reads as zero: %s\n", (unsigned long long)img->base, w, h, samples,
		        img->tiling.bits, why);
	return 0;
}
// Whether a big picture that has to be laid out now was laid out not long ago already: something changes the memory under it, if
// only a corner (another picture shares it), and a frame should not wait for the CPU to do all of it each time.
static bool LaidOutAgain(uint64_t base, uint64_t size) {
	if (size < 1u << 20) return false;
	static struct { uint64_t base, size, frame; uint32_t n; } at[256];
	const uint32_t h = (uint32_t)((base ^ size << 20) * 0x9e3779b185ebca87ull >> 56);
	if (at[h].base != base || at[h].size != size || at[h].frame + 120 < g_frame_no) {
		at[h].base = base, at[h].size = size, at[h].frame = g_frame_no, at[h].n = 0;
		return false;
	}
	if (at[h].frame != g_frame_no) at[h].n++, at[h].frame = g_frame_no;
	return at[h].n > 0;
}
static int PrepareImage1(const BcpsNativeDraw* d, uint8_t* table, const BcpsNativeImage* img, char* err,
                         size_t errlen) {
	(void)d;
	if (img->tab) return PrepareTable(d, table, img, err, errlen);
	if (img->base && (!img->tiling.size || !img->tiling.bits || !img->tiling.levels)) { // the layouts below divide by them
		SetErr(err, errlen, "image slot %d: a T# without a size", img->slot);
		return -1;
	}
	g_pi_by = 0;
	const double pi0 = NowUs();
	double store0 = 0;
	const int slot = img->slot;
	if (slot < 0 || slot >= P4G_BIND_MAX) {
		SetErr(err, errlen, "image slot %d outside the table", slot);
		return -1;
	}
	g.st.images++;
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	const uint32_t tiling = (t[3] >> 20) & 0x1fu, type = t[3] >> 28;
	uint64_t base = img->base;
	uint64_t shadow = 0;
	uint32_t sw_mode = 0;
	bool addrlib = false;
	NTarget* pre_live = NULL;
	NTarget* pre_padded = NULL;
	bool pre_targets_known = false;
	bool blit_defer = false; // a pending batch renders into this image and has not been flushed yet
	if (base && type >= 14) return g_pi_by = 1, SamplesImage(img, table);
	if (g.env_layer_direct && base && type == 13 && LayerDirect(img, table) == 0) return 0;
	if (BlitOn() && BlitNoRoom() && FlushBatch(err, errlen)) return -1;
	if (g_nuni && base && UniImage(d, img, table)) return g_pi_by = 2, 0;
	if (g_ncomp && base && CompAgain(img, table)) {
		static int check = -1; // BCPS_NATIVE_COMPOSE_CHECK=1: would the long way have copied anything?
		if (check < 0) check = getenv("BCPS_NATIVE_COMPOSE_CHECK") && *getenv("BCPS_NATIVE_COMPOSE_CHECK") == '1';
		if (!check) return g_pi_by = 3, 0;
		static uint64_t n, bad, other;
		uint32_t        was[8];
		const uint64_t  g0 = g_comp_guest, c0 = g_comp_copies;
		memcpy(was, table + P4G_BIND_AT(slot), 32);
		const int rc = CompImage(d, img, table, true, err, errlen);
		if (rc < 0) return -1;
		const bool wrong = rc && (g_comp_guest != g0 || g_comp_copies != c0 || memcmp(was, table + P4G_BIND_AT(slot), 32));
		bad += wrong, other += !rc;
		if (wrong && bad < 20) fprintf(stderr, "NATIVE-COMPOSE-BAD %#llx+%#llx %ux%u levels %u: %llu parts copied\n", (unsigned long long)base, (unsigned long long)tl->size, tl->width, tl->height, tl->levels, (unsigned long long)(g_comp_guest - g0));
		if (!(++n % 20000)) fprintf(stderr, "NATIVE-COMPOSE-CHECK %llu taken again, %llu wrong, %llu the long way would not\n", (unsigned long long)n, (unsigned long long)bad, (unsigned long long)other);
		if (!rc) memcpy(table + P4G_BIND_AT(slot), was, 32);
		return 0;
	}
	if (base && tl->layers > 1 && tl->levels <= 1 && ArrayInPlace(img, table)) return g_pi_by = 4, 0;
	if (base && (tl->layers > 1 || tl->levels > 1 || (tl->bits == 8 && StencilAt(base)))) {
		const int c = CompImage(d, img, table, false, err, errlen);
		if (c) return g_pi_by = 5, c < 0 ? -1 : 0;
	}
	if (base && BatchOverlapsPending(base, tl->size ? tl->size : 1)) {
		bool direct_ok = false;
		if (tl->layers <= 1 && !g.env_direct_debug) {
			FindTargetsForImage(img, &pre_live, &pre_padded);
			pre_targets_known = true;
			if (pre_live) {
				uint32_t dd[8];
				const char* why = NULL;
				if (pre_live->desc_cache_ready && pre_live->desc_cache_va == pre_live->bo.va &&
				    !memcmp(pre_live->desc_cache_key, t, sizeof(pre_live->desc_cache_key))) {
					memcpy(dd, pre_live->desc_cache, sizeof(dd));
				} else {
					why = Gfx10Image(t, dd, pre_live->bo.va, pre_live->sw_mode, false, GuestOk);
					if (!why) {
						pre_live->desc_cache_ready = true;
						pre_live->desc_cache_va = pre_live->bo.va;
						memcpy(pre_live->desc_cache_key, t, sizeof(pre_live->desc_cache_key));
						memcpy(pre_live->desc_cache, dd, sizeof(dd));
					}
				}
				if (!why) direct_ok = true;
			}
		}
		// An in-batch blit reads the pending targets on the GPU in order; every CPU path below flushes first.
		if (!direct_ok) {
			if (GWritten(base, tl->size)) {
				const int ci = CompImage(d, img, table, true, err, errlen);
				if (ci) return g_pi_by = 6, ci < 0 ? -1 : 0;
			}
			if (g.cp_enabled && !pre_live && !pre_padded) { // a compute copy holds it: read where it lies, in the order of the queue
				CpImg* const cp = CpFindImgExact(img, img->single_mip ? img->mip : 0, img->single_mip != 0, true);
				uint32_t     desc[8];
				if (cp && cp->on && cp->dirty && IN_BATCH(cp->pend_seq)) {
					if (!cp->read_desc_valid && !Gfx10Image(t, desc, cp->bo.va, cp->sw, false, GuestOk)) cp->read_desc_valid = CpReadDesc(cp, cp->read_desc) != 0;
					if (cp->read_desc_valid) {
						memcpy(table + P4G_BIND_AT(slot), cp->read_desc, 32);
						CpUse(cp), g_pi_by = 7;
						if (CpMemo()) ImgMemoStore(img, 4, (int)(cp - g.cp_img), cp->bo.va, 0, cp->read_desc);
						g.st.direct++, g.cp_direct++;
						return 0;
					}
				} else if (!cp && g.env_cp_shadow_read) { // the same storage under another format
					CpImg* const sm = CpFindImgSample(img, tl);
					uint32_t     nt[8];
					memcpy(nt, t, sizeof(nt));
					nt[3] = (nt[3] & ~(0x1fu << 20)) | (8u << 20);
					if (sm && sm->dirty && IN_BATCH(sm->pend_seq) && !Gfx10Image(nt, desc, sm->bo.va, sm->sw, false, GuestOk)) {
						memcpy(table + P4G_BIND_AT(slot), desc, 32);
						CpUse(sm), g_pi_by = 8;
						if (CpMemo()) ImgMemoStore(img, 4, (int)(sm - g.cp_img), sm->bo.va, 1, desc);
						g.st.direct++, g.cp_direct++;
						return 0;
					}
				}
			}
			if (!pre_live && !pre_padded) {
				const int ci = AliasImage(d, img, table, err, errlen);
				if (ci) return g_pi_by = 9, ci < 0 ? -1 : 0;
			}
			blit_defer = (BlitSite(1) && pre_padded) || (BlitSite(2) && ((type == 11 || type == 13) && g.env_layer_inc && tl->layers >= 6 &&
			                                          tl->layers <= LINC_MAX_LAYERS));
			if (!blit_defer) {
				static uint64_t said[32];
				static int nsaid;
				bool known = nsaid == 32;
				MissSay("wait", img);
				for (int i = 0; i < nsaid; i++) known |= said[i] == base;
				if (!known) {
					said[nsaid++] = base;
					fprintf(stderr, "NATIVE-IMG-WAIT base=%#llx+%#llx %ux%ux%u layers=%u levels=%u bits=%u type=%u dfmt=%u tiling=%u live=%d padded=%d cs=%d", (unsigned long long)base,
					        (unsigned long long)tl->size, tl->width, tl->height, tl->depth, tl->layers, tl->levels, tl->bits, type, (t[1] >> 20) & 0x3fu, tiling,
					        pre_live != NULL, pre_padded != NULL, g_prep_slot < 0);
					for (int k = 0; k < g.batch.ntgt; k++)
						if (g.batch.tgt_lo[k] < base + tl->size && base < g.batch.tgt_hi[k])
							fprintf(stderr, " p[%#llx+%#llx]", (unsigned long long)g.batch.tgt_lo[k], (unsigned long long)(g.batch.tgt_hi[k] - g.batch.tgt_lo[k]));
					for (int i = 0; i < g.ntargets_active; i++) {
						const NTarget* x = &g.targets[g.targets_active[i]];
						if (x->on && x->guest_va && RangeOverlap(base, tl->size, x->guest_va, TargetGuestSize(x)))
							fprintf(stderr, " t[%#llx+%#llx %ux%u kind=%u bpe=%u sw=%u]", (unsigned long long)x->guest_va, (unsigned long long)TargetGuestSize(x), x->width, x->height, x->kind, x->bpe, x->sw_mode);
					}
					fprintf(stderr, "\n");
				}
			}
			if (!blit_defer && ListOn())
				fprintf(stderr, "LIST   waits for %#llx+%#llx %ux%ux%u layers=%u levels=%u bits=%u type=%u dfmt=%u tiling=%u live=%d padded=%d written=%d\n", (unsigned long long)base, (unsigned long long)tl->size, tl->width, tl->height,
				        tl->depth, tl->layers, tl->levels, tl->bits, type, (t[1] >> 20) & 0x3fu, tiling, pre_live != NULL, pre_padded != NULL, GWritten(base, tl->size) != 0);
			if (!blit_defer && FlushBatch(err, errlen)) return -1;
		}
	}
	if (base == 0) {
		uint32_t nt[8], desc[8];
		memcpy(nt, t, sizeof(nt));
		const uint64_t va = g.nullimg.va;
		nt[0] = (uint32_t)(va >> 8);
		nt[1] = (nt[1] & ~0x3fu) | ((uint32_t)(va >> 40) & 0x3fu);
		nt[2] = 64 - 1;
		nt[3] = (nt[3] & 0xfffu) | 8u << 20 | 9u << 28;
		nt[4] = (64 - 1) << 13;
		nt[5] = 0;
		const char* why = Gfx10Image(nt, desc, va, 0, false, GuestOk);
		if (why) { // no format either: any will do, all of it reads as zero
			nt[1] = (nt[1] & 0xfffffu) | 10u << 20;
			why   = Gfx10Image(nt, desc, va, 0, false, GuestOk);
		}
		if (why) {
			SetErr(err, errlen, "image slot %d (null T#): %s", slot, why);
			return -1;
		}
		memcpy(table + P4G_BIND_AT(slot), desc, 32);
		return 0;
	}
	if (g.cp_enabled) {
		// A compute-written image sampled with the exact same T#/tiling layout can be read straight from its
		// linearized shadow BO: no retile/writeback to guest memory and no second copy in the sampled image cache.
		const bool want_single = img->single_mip != 0;
		CpImg* cp = CpFindImgExact(img, want_single ? img->mip : 0, want_single, true);
		bool clean_view = false;
		if (!cp && g.env_cp_shadow_read) {
			cp = CpFindImgSample(img, tl);
			clean_view = cp != NULL;
		}
		if (cp) {
			bool usable = cp->dirty;
			if (!usable && g.env_cp_shadow_read && cp->clean_sig_valid && cp->guest_size &&
			    !AnyTargetOverlaps(cp->base, cp->guest_size) &&
			    CpSig(cp) == cp->clean_sig)
				usable = true;
			// Clean means the same contents as the game's memory (the signature says so): the shadow then serves as well.
			static int clean_read = -1;
			if (clean_read < 0) clean_read = !getenv("BCPS_NATIVE_CP_CLEAN_READ") || *getenv("BCPS_NATIVE_CP_CLEAN_READ") != '0';
			if (usable && (clean_view || cp->dirty || clean_read)) {
				uint32_t desc[8];
				const char* why = NULL;
				if (clean_view) {
					uint32_t nt[8];
					memcpy(nt, t, sizeof(nt));
					nt[3] = (nt[3] & ~(0x1fu << 20)) | (8u << 20);
					why = Gfx10Image(nt, desc, cp->bo.va, cp->sw, false, GuestOk);
				} else if (cp->read_desc_valid)
					memcpy(desc, cp->read_desc, sizeof(desc));
				else {
					why = Gfx10Image(t, desc, cp->bo.va, cp->sw, false, GuestOk);
					if (!why) cp->read_desc_valid = CpReadDesc(cp, cp->read_desc) != 0;
				}
				if (!why) {
					CpUse(cp), g_pi_by = clean_view ? 10 : cp->dirty ? 11 : 12;
					if (cp->dirty && CpMemo()) ImgMemoStore(img, 4, (int)(cp - g.cp_img), cp->bo.va, clean_view, desc);
					g.st.direct++;
					g.cp_direct++;
					if (g.env_draw_timing) {
						g_p_img_cpdirect_us += (uint64_t)(NowUs() - pi0);
						g_p_img_cpdirect_n++;
					}
					memcpy(table + P4G_BIND_AT(slot), desc, 32);
					return 0;
				}
			}
		}
	}
	NTarget* live = pre_live;
	NTarget* padded = pre_padded;
	if (!pre_targets_known) FindTargetsForImage(img, &live, &padded);
	if (!g_rt_live) RTRACE(base, tl->size, "op %llu draw#%llu %s samples slot=%d base=%#llx %ux%u/%u dfmt=%u nfmt=%u tiling=%u live=%d padded=%d pend=%d\n",
	       (unsigned long long)g_op_seq, (unsigned long long)g.st.draws, g_prep_slot < 0 ? "CS" : "PS", slot, (unsigned long long)base, tl->width, tl->height,
	       tl->bits / 8, (t[1] >> 20) & 0x3fu, (t[1] >> 26) & 0xfu, tiling, live != NULL, padded != NULL,
	       BatchOverlapsPending(base, tl->size ? tl->size : 1));
	if (!g_rt_live) RTRACE(base, tl->size, " view tile=%u array=%u bits=%u micro=%u pipe=%u bw=%u bh=%u banks=%u split=%u aspect=%u sw=%u %ux%u pitch=%u\n",
	       tl->tile, tl->array, tl->bits, tl->micro, tl->pipe, tl->bw, tl->bh, tl->banks, tl->split, tl->aspect, tl->swizzle,
	       tl->width, tl->height, tl->mip_pitch[0]);
	if (live) {
		TargetSample(live); // keep the sampled target in the submission BO list and protect it from LRU
		if (DebugFillDirectTarget(d, img, live, err, errlen)) return -1;
		uint32_t desc[8];
		const char* why = NULL;
		if (live->desc_cache_ready && live->desc_cache_va == live->bo.va &&
		    !memcmp(live->desc_cache_key, t, sizeof(live->desc_cache_key))) {
			memcpy(desc, live->desc_cache, sizeof(desc));
		} else {
			why = Gfx10Image(t, desc, live->bo.va, live->sw_mode, false, GuestOk);
			if (!why) {
				live->desc_cache_ready = true;
				live->desc_cache_va = live->bo.va;
				memcpy(live->desc_cache_key, t, sizeof(live->desc_cache_key));
				memcpy(live->desc_cache, desc, sizeof(desc));
			}
		}
		if (!why) {
			g.dbg_direct++;
			g.st.direct++;
			if (live->kind == 1 && g.env_trace_depth)
				fprintf(stderr, "NATIVE-DEPTH-DIRECT slot=%d guest=%#llx target=%#llx kind=%u %ux%u\n", slot,
				        (unsigned long long)img->base, (unsigned long long)live->bo.va, live->kind, live->width,
				        live->height);
			if (g.env_trace)
				fprintf(stderr, "NATIVE-DIRECT slot=%d guest=%#llx target=%#llx kind=%u %ux%u\n", slot,
				        (unsigned long long)img->base, (unsigned long long)live->bo.va, live->kind, live->width,
				        live->height);
			if (g.env_draw_timing) {
				g_p_img_direct_us += (uint64_t)(NowUs() - pi0);
				g_p_img_direct_n++;
			}
			g_pi_by = 13;
			ImgMemoStore(img, 1, (int)(live - g.targets), live->bo.va, 0, desc);
			memcpy(table + P4G_BIND_AT(slot), desc, 32);
			return 0;
		}
	}
	if (padded) {
		const int tret = PrepareTargetView(img, padded, table, err, errlen);
		return g_pi_by = 14, tret ? -1 : 0;
	}
	if (g.cp_enabled) {
		const uint64_t rsize = tl->size ? tl->size : 1;
		CpFlushOverlapForRead(base, rsize, NULL, NULL);
	}
	g.st.pi_pre_us += (uint64_t)(NowUs() - pi0);
	const uint32_t last_lvl = (t[3] >> 16) & 0xfu;
	NLinearPitchCopy lpg;
	const bool pitch_copy = LinearPitchCopyGeom(t, tl, &lpg);
	const bool use_cache = base && (g.live_draw || g.env_cache_force);
	const bool needs_shadow = last_lvl || tl->levels != 1 || tl->block || type == 11 || type == 12 || type == 13 ||
	                          (tiling != 8 && tiling != 31) || pitch_copy;
	const uint64_t hash_size = pitch_copy && lpg.src_bytes > tl->size ? lpg.src_bytes : tl->size;
	const uint32_t array_w = (t[2] & 0x3fffu) + 1, array_h = ((t[2] >> 14) & 0x3fffu) + 1;
	const uint32_t array_bpe = tl->bits / 8;
	const bool array_img = (type == 11 || type == 12 || type == 13) && !tl->block && tl->samples == 1 &&
	                       tl->bits % 8 == 0 && tl->layers > 1;
	const uint64_t array_guest_stride =
		array_img && tl->mip_size[0] && tl->mip_size[0] % tl->layers == 0
			? (uint64_t)tl->mip_size[0] / tl->layers
			: (uint64_t)array_w * array_h * array_bpe;
	uint64_t live_array_mix = 0;
	uint32_t live_array_n = 0;
	if (array_img) LiveArrayTargetMix(img, array_w, array_h, array_bpe, array_guest_stride, &live_array_mix, &live_array_n);
	uint64_t src_hash = 0, src_guest_hash = 0;
	if (blit_defer && !(use_cache && live_array_n && array_img && tl->levels == 1)) {
		if (FlushBatch(err, errlen)) return -1;
		blit_defer = false;
	}
	if (use_cache && needs_shadow) {
		const double sig0 = NowUs();
		const bool memo = g.hash_memo_enabled && hash_size >= 4096;
		uint64_t memo_sig = 0;
		if (memo && !g.hash_persist) memo_sig = MemoSig((const uint8_t*)(uintptr_t)base + GcnFirstByte(tl), hash_size - GcnFirstByte(tl));
		if (memo && (g.hash_persist ? MemoLookupFrame(base, t, tl, hash_size, &memo_sig, &src_hash)
			                              : MemoLookup(base, t, tl, memo_sig, &src_hash))) {
			g.st.memo_hits++;
		} else if (memo) {
			// The 32-probe signature changed, so the sampled content changed. The image cache for this base and
			// geometry is refreshed in place (CacheStore/CacheStoreGather match base/sharp/tiling, not hash), so a
			// full content hash cannot find another entry; use the memo signature as the cache key instead.
			// Taken from another view of this frame, the memo gets the signature of what was copied, not of what is there
			// now: the next frame has to notice the difference.
			const uint64_t seen = g.hash_persist && !live_array_n ? CacheSeen(base, t, tl) : 0;
			if (seen) memo_sig = seen ^ 0x51ed270b3d5e9f01ull;
			src_hash = memo_sig ^ 0x51ed270b3d5e9f01ull;
			if (g.hash_persist) MemoStorePersistent(base, t, tl, memo_sig, src_hash);
			else MemoStore(base, t, tl, memo_sig, src_hash);
			g.st.memo_misses++;
		} else {
			const double h0 = NowUs();
			src_hash = HashBytesParallel((const uint8_t*)(uintptr_t)base + GcnFirstByte(tl), hash_size - GcnFirstByte(tl));
			g.st.hash_us += (uint64_t)(NowUs() - h0);
			g.dbg_hash_bytes += hash_size;
			g.st.hash_bytes += hash_size;
		}
		src_guest_hash = src_hash;
		if (live_array_n) src_hash ^= live_array_mix;
		g.st.pi_sig_us += (uint64_t)(NowUs() - sig0);
		const double find0 = NowUs();
		if (NImgCache* hit = CacheFind(base, t, tl, src_hash)) {
			hit->seen = g_sig_frame;
			g.dbg_hit++;
			g.st.hits++;
			uint32_t desc[8];
			const char* why = NULL;
			const bool same = !memcmp(hit->sharp, t, sizeof(hit->sharp));
			if (hit->desc_ready && same) {
				memcpy(desc, hit->desc, sizeof(desc));
			} else {
				why = Gfx10Image(t, desc, hit->bo.va, hit->sw_mode, hit->addrlib, GuestOk);
				if (!why && same) {
					hit->desc_ready = true;
					memcpy(hit->desc, desc, sizeof(desc));
				}
			}
			if (!why) {
				g.st.pi_find_us += (uint64_t)(NowUs() - find0);
				g_pi_by = live_array_n ? 15 : 16;
				if (!live_array_n) ImgMemoStore(img, 2, (int)(hit - g.img_cache), hit->bo.va, src_hash, desc);
				memcpy(table + P4G_BIND_AT(slot), desc, 32);
				return 0;
			}
		}
		g.st.pi_find_us += (uint64_t)(NowUs() - find0);
		// Leftovers nobody can show are told apart before the picture is laid out, not after (The Order 1886: 16 MB for each of
		// 45 draws, thrown away each time, a second in one frame).
		uint32_t    never[8];
		const char* no = Gfx10Image(t, never, 1ull << 32, 0, true, GuestOk);
		if (no) {
			SetErr(err, errlen, "image slot %d: %s", slot, no);
			return -1;
		}
		g.dbg_miss++;
		g.st.misses++;
		// The GPU writes it again and again (a copy of last frame's picture, a depth buffer spread out by a dispatch): the GPU
		// lays it out too. The CPU took 8 to 24 ms for one of the size of the screen, and the draw waited for it.
		const bool gpu_wrote = GWroteLately(base, tl->size) != 0;
		if (!live_array_n && !pitch_copy && g_comp_late && (gpu_wrote || LaidOutAgain(base, tl->size))) {
			g_comp_idle = !gpu_wrote;
			uint64_t was[8];
			memcpy(was, g_comp_no, sizeof(was));
			const int ci = CompImage(d, img, table, true, err, errlen);
			g_comp_idle = false;
			if (ci) return ci < 0 ? -1 : 0;
			for (int i = 0; i < 8; i++)
				if (g_comp_no[i] != was[i]) snprintf(g_comp_why, sizeof(g_comp_why), "%#llx not by the GPU: reason %d", (unsigned long long)base, i);
		} else if (g_comp_late && tl->size > (4u << 20))
			snprintf(g_comp_why, sizeof(g_comp_why), "%#llx: array %d pitch %d late %d", (unsigned long long)base, live_array_n, pitch_copy, GWroteLately(base, tl->size) != 0);
		store0 = NowUs();
		MissNote(base, t, tl, src_hash, hash_size);
		if (g.env_trace_miss)
			fprintf(stderr,
			        "NATIVE-CACHE-MISS slot=%d base=%#llx size=%llu type=%u tiling=%u levels=%u layers=%u bits=%u "
			        "block=%u tl=%ux%ux%u micro=%u macro=%u array=%u thick=%u split=%u bw=%u bh=%u banks=%u pipe=%u "
			        "use_cache=%d pitch_copy=%d hash=%#llx\n",
			        slot, (unsigned long long)base, (unsigned long long)hash_size, type, tiling, tl->levels,
			        tl->layers, tl->bits, tl->block, tl->width, tl->height, tl->depth, tl->micro, tl->macro,
			        tl->array, tl->thick, tl->split, tl->bw, tl->bh, tl->banks, tl->pipe, use_cache, pitch_copy,
			        (unsigned long long)src_hash);
		if (g.env_trace_miss) {
			for (int ti = 0; ti < g.ntargets_active; ti++) {
				NTarget* tg = &g.targets[g.targets_active[ti]];
				if (tg->on && tg->guest_va == base)
					fprintf(stderr, "  MISS-TARGET slot=%d kind=%u sw=%u %ux%u bpe=%u gen=%llu\n", ti, tg->kind,
					        tg->sw_mode, tg->width, tg->height, tg->bpe, (unsigned long long)tg->content_gen);
			}
			for (int ci = 0; ci < g_cp_n; ci++) {
				CpBuf* cb = &g.cp_buf[ci];
				if (cb->on && cb->base == base)
					fprintf(stderr, "  MISS-CPBUF slot=%d size=%llu dirty=%d lin=%d lin_img=%d %ux%u bpe=%u last=%llu\n", ci,
					        (unsigned long long)cb->size, cb->dirty, cb->direct, cb->lin_img, cb->lin_w, cb->lin_h,
					        cb->lin_bpe, (unsigned long long)cb->last_use);
				CpImg* cim = &g.cp_img[ci];
				if (cim->on && cim->base == base) {
					CpImg* m = CpFindImgExact(img, img->single_mip ? img->mip : 0, img->single_mip != 0, true);
					fprintf(stderr, "  MISS-CPIMG slot=%d size=%llu dirty=%d %ux%ux%u bpe=%u last=%llu match=%d rdesc=%d clean=%d tgtov=%d sig=%d\n",
					        ci, (unsigned long long)cim->guest_size, cim->dirty, cim->w, cim->h, cim->dz,
					        cim->bpe, (unsigned long long)cim->last_use, m != NULL, cim->read_desc_valid,
					        cim->clean_sig_valid,
					        AnyTargetOverlaps(cim->base, cim->guest_size) ? 1 : 0,
					        (cim->clean_sig_valid && CpSig(cim) ==
					                                  cim->clean_sig) ? 1 : 0);
				}
			}
		}
	}
	if (last_lvl || tl->levels != 1 || tl->block || type == 11 || type == 12 || type == 13) {
		if (tl->samples != 1 || (type != 9 && type != 10 && type != 11 && type != 12 && type != 13) || tl->bits % 8) {
			SetErr(err, errlen, "image slot %d: mipmapped/BC/array image: only 1-sample 1D/2D/3D/array/cube", slot);
			return -1;
		}
		if (type == 11 && tl->layers < ((t[4] & 0x1fffu) + 1) * 6) {
			SetErr(err, errlen, "image slot %d: cube map fewer than 6 layers per cube", slot);
			return -1;
		}
		if (tl->levels != last_lvl + 1) {
			SetErr(err, errlen, "image slot %d: T# declares more mips than its size has", slot);
			return -1;
		}
		const uint32_t w = (t[2] & 0x3fffu) + 1, h = ((t[2] >> 14) & 0x3fffu) + 1;
		const uint32_t dz = type == 10 ? (t[4] & 0x1fffu) + 1 : (type == 11 || type == 12 || type == 13) ? 0 : 1;
		if (tl->width != w || tl->height != h || (type == 10 && tl->depth != dz)) {
			SetErr(err, errlen, "image slot %d: tiling line and T# sizes differ", slot);
			return -1;
		}
		if ((type == 12 || type == 13) && tl->layers < ((t[5] >> 13) & 0x1fffu) + 1) {
			SetErr(err, errlen, "image slot %d: fewer layers in tiling line than T# names", slot);
			return -1;
		}
		if (!g.texture_fn) {
			SetErr(err, errlen, "image slot %d: no ps4aco_texture function", slot);
			return -1;
		}
		// Layered image with live slices whose cached BO only needs the changed slices rewritten.
		bool linc_cand = false;
		uint32_t linc_w = 0, linc_h = 0, linc_ed = 0;
		if (g.env_layer_inc && use_cache && live_array_n && array_img && (type == 11 || type == 13) && tl->levels == 1 &&
		    !tl->block && tl->layers >= 6 && tl->layers <= LINC_MAX_LAYERS && array_guest_stride &&
		    (array_bpe == 4 || array_bpe == 8 || array_bpe == 16)) {
			GcnMipElems(tl, 0, dz, &linc_w, &linc_h, &linc_ed);
			linc_cand = linc_w == w && linc_h == h && linc_ed == tl->layers;
		}
		if (g.env_layer_inc && use_cache && !linc_cand)
			LincFb(LW_CAND, -1, NULL, base, tl->layers, array_guest_stride, 0, src_guest_hash);
		if (!linc_cand && blit_defer) {
			if (FlushBatch(err, errlen)) return -1;
			blit_defer = false;
		}
		if (linc_cand) {
			const int lr = LincUpdate(img, t, tl, tiling, src_hash, src_guest_hash, w, h, array_bpe, tl->layers,
			                          array_guest_stride, &shadow, &sw_mode, err, errlen);
			if (lr < 0) return -1;
			if (lr == 0) {
				addrlib = true;
				goto have_shadow;
			}
			if (blit_defer && FlushBatch(err, errlen)) return -1; // the full path reads the targets on the CPU
			blit_defer = false;
		}
		const uint8_t* src = (const uint8_t*)(uintptr_t)base;
		const uint64_t packed = GcnPackedSize(tl, dz);
		if (packed > 512ull * 1024 * 1024) {
			SetErr(err, errlen, "image slot %d: packed mips too large (%" PRIu64 ")", slot, packed);
			return -1;
		}
		const uint32_t tex_d = (type == 11 || type == 12 || type == 13) ? tl->layers : dz;
		if (use_cache && !live_array_n && !linc_cand && packed && TexOn()) {
			unsigned sw_l = 0, align_l = 0;
			uint64_t size_l = 0;
			char     lerr[200] = "";
			if (g.texture_into_fn(w, h, tex_d, tl->levels | tl->first << 8, tl->bits / 8, tl->block, type == 10, src, NULL, 0, &sw_l, &size_l,
			                      &align_l, lerr, sizeof(lerr)) == 1 &&
			    size_l && sw_l <= 31 && align_l && align_l <= 65536) {
				TexJob job = {.tl = *tl, .src = src, .src_size = tl->size, .size = size_l, .packed = packed, .w = w, .h = h,
				              .d = tex_d, .dz = dz, .linear = tiling == 8 || tiling == 31, .is3d = type == 10};
				if (ListOn())
					fprintf(stderr, "LIST   by the CPU %#llx+%#llx %ux%ux%u levels=%u layers=%u bits=%u tile=%u late=%llu targets=%d dispatches=%d\n", (unsigned long long)base, (unsigned long long)tl->size, w, h, dz, tl->levels, tl->layers, tl->bits,
					        tl->tile, (unsigned long long)GWroteLately(base, tl->size), AnyTargetOverlaps(base, tl->size), CpDirtyOverlap(base, tl->size));
				g_tex_job = &job;
				const double c0 = NowUs();
				const int cr = CacheStore(base, t, tl, src_hash, NULL, size_l, sw_l, true, false, 0, 0, &shadow, err, errlen);
				g_tex_job = NULL;
				g.st.pi_cache_us += (uint64_t)(NowUs() - c0);
				if (cr < 0) return -1;
				if (!cr) {
					g.st.pi_mip_n++;
					sw_mode = sw_l;
					if (g.env_layer_inc)
						LincRecord(img, base, t, tl, src_hash, src_guest_hash, false, w, h, array_bpe, tl->layers, array_guest_stride);
					addrlib = true;
					goto have_shadow;
				}
			} // else: the way below names the reason or finds room elsewhere
		}
		uint8_t* lin = tl->first ? calloc(1, (size_t)packed + 1) : malloc(packed ? (size_t)packed : 1);
		if (!lin) {
			SetErr(err, errlen, "out of memory for packed mips");
			return -1;
		}
		g.st.pi_mip_n++;
		uint64_t o = 0;
		const double g0 = NowUs();
		for (uint32_t m = 0; m < tl->levels; m++) {
			uint32_t ew, eh, ed;
			GcnMipElems(tl, m, dz, &ew, &eh, &ed);
			char gerr[128] = "";
			if (m >= tl->first && GatherParallel(tl, tiling == 8 || tiling == 31, m, dz, src, lin + o, ew,
			                   (size_t)ew * eh * (tl->bits / 8), gerr, sizeof(gerr))) {
				free(lin);
				SetErr(err, errlen, "image slot %d mip %u: %s", slot, m, gerr[0] ? gerr : "failed");
				return -1;
			}
			o += (uint64_t)ew * eh * ed * (tl->bits / 8);
		}
		g.st.pi_gather_us += (uint64_t)(NowUs() - g0);
		if (live_array_n) {
			uint32_t ew0, eh0, ed0;
			GcnMipElems(tl, 0, dz, &ew0, &eh0, &ed0);
			const uint64_t packed_layer = (uint64_t)ew0 * eh0 * (tl->bits / 8);
			if (InjectLiveArrayTargets(img, lin, ew0, eh0, tl->bits / 8, ed0, packed_layer, array_guest_stride, err,
			                           errlen)) {
				free(lin);
				return -1;
			}
		}
		void* sw = NULL;
		uint64_t size = 0;
		unsigned align = 0;
		char terr[256] = "";
		const double a0 = NowUs();
		const int tr = g.texture_fn(w, h, (type == 11 || type == 12 || type == 13) ? tl->layers : dz,
		                            tl->levels, tl->bits / 8, tl->block, type == 10, lin, &sw, &size, &sw_mode, &align,
		                            terr, sizeof(terr));
		g.st.pi_aco_us += (uint64_t)(NowUs() - a0);
		free(lin);
		if (tr || !sw || !size || sw_mode > 31 || !align || align > 65536) {
			free(sw);
			SetErr(err, errlen, "image slot %d: ps4aco_texture: %s", slot, terr[0] ? terr : "bad layout");
			return -1;
		}
		if (use_cache) {
			const double c0 = NowUs();
			g_linc_strict_sharp = linc_cand;
			const int cr = CacheStore(base, t, tl, src_hash, sw, size, sw_mode, true, false, 0, 0, &shadow, err, errlen);
			g_linc_strict_sharp = false;
			const uint64_t ct = (uint64_t)(NowUs() - c0);
			g.st.pi_cache_us += ct;
			g_p_cache_other_us += ct;
			g_p_cache_other_n++;
			if (cr < 0) {
				free(sw);
				return -1;
			}
			if (cr == 0) {
				free(sw);
				if (g.env_layer_inc)
					LincRecord(img, base, t, tl, src_hash, src_guest_hash, linc_cand, w, h, array_bpe, tl->layers,
					           array_guest_stride);
				addrlib = true;
				goto have_shadow;
			}
			// cr == 1: cache full for this draw, sw is still needed for the dynamic fallback below.
		}
		const double n0 = NowUs();
		NBo sh_local;
		if (NewShadow(size, &sh_local, err, errlen)) {
			free(sw);
			return -1;
		}
		NBo* sh = &g.dyn[g.ndyn - 1];
		memcpy(sh->cpu, sw, (size_t)size);
		free(sw);
		FlushCpu(sh->cpu, sh->size);
		g.st.pi_alloc_us += (uint64_t)(NowUs() - n0);
		shadow = sh->va;
		addrlib = true;
		goto have_shadow;
	} else if (pitch_copy) {
		g.st.pi_pitch_n++;
		const double g0 = NowUs();
		const uint64_t need = lpg.src_bytes > tl->size ? lpg.src_bytes : tl->size;
		if (!CanRead(d, base, need)) {
			SetErr(err, errlen, "image slot %d: linear pitch copy outside readable guest memory", slot);
			return -1;
		}
		uint8_t* lin = calloc(1, (size_t)lpg.dst_bytes);
		if (!lin) {
			SetErr(err, errlen, "out of memory for linear pitch copy");
			return -1;
		}
		const uint8_t* src = (const uint8_t*)(uintptr_t)base;
		const uint64_t src_layer = (uint64_t)lpg.pitch * lpg.height * lpg.bpe;
		const uint64_t dst_layer = (uint64_t)lpg.hw_pitch * lpg.height * lpg.bpe;
		for (uint32_t z = 0; z < lpg.layers; z++) {
			for (uint32_t y = 0; y < lpg.height; y++) {
				memcpy(lin + z * dst_layer + (uint64_t)y * lpg.hw_pitch * lpg.bpe,
				       src + z * src_layer + (uint64_t)y * lpg.pitch * lpg.bpe, (size_t)lpg.width * lpg.bpe);
			}
		}
		g.st.pi_gather_us += (uint64_t)(NowUs() - g0);
		if (use_cache) {
			const double c0 = NowUs();
			const int cr = CacheStore(base, t, tl, src_hash, lin, lpg.dst_bytes, 0, false, false, 0, 0, &shadow, err, errlen);
			const uint64_t ct = (uint64_t)(NowUs() - c0);
			g.st.pi_cache_us += ct;
			g_p_cache_other_us += ct;
			g_p_cache_other_n++;
			if (cr < 0) {
				free(lin);
				return -1;
			}
			if (cr == 0) {
				free(lin);
				goto have_shadow;
			}
		}
		const double n0 = NowUs();
		NBo sh_local;
		if (NewShadow(lpg.dst_bytes, &sh_local, err, errlen)) {
			free(lin);
			return -1;
		}
		NBo* sh = &g.dyn[g.ndyn - 1];
		memcpy(sh->cpu, lin, (size_t)lpg.dst_bytes);
		free(lin);
		FlushCpu(sh->cpu, sh->size);
		g.st.pi_alloc_us += (uint64_t)(NowUs() - n0);
		shadow = sh->va;
	} else if (tiling != 8 && tiling != 31) {
		if (tl->block || tl->samples != 1 || tl->levels != 1 || (type != 9 && type != 10) || tl->bits % 8) {
			SetErr(err, errlen, "image slot %d: tiled image: only single-level 2D/3D, not block-compressed, 1 sample",
			       slot);
			return -1;
		}
		const uint32_t w = tl->width, h = tl->height, dz = type == 10 ? tl->depth : 1, bpe = tl->bits / 8;
		const uint32_t pitch = (w * bpe + 255u) / 256u * 256u / bpe;
		const uint64_t slice = (uint64_t)pitch * h * bpe;
		if (dz != (type == 10 ? (t[4] & 0x1fffu) + 1 : 1)) {
			SetErr(err, errlen, "image slot %d: tiled 3D depth differs from T#", slot);
			return -1;
		}
		if (dz > 1 && slice % 256) {
			SetErr(err, errlen, "image slot %d: tiled 3D slice not a multiple of 256 bytes", slot);
			return -1;
		}
		g.st.pi_tiled_n++;
		const double g0 = NowUs();
		const uint64_t size = slice * dz;
		const uint8_t* tiled = (const uint8_t*)(uintptr_t)base;
		char gerr[128] = "";
		if (use_cache) {
			const double c0 = NowUs();
			const int cr = CacheStoreGather(base, t, tl, src_hash, size, tiled, pitch, (size_t)slice, dz, &shadow,
			                                err, errlen);
			const uint64_t ct = (uint64_t)(NowUs() - c0);
			g.st.pi_cache_us += ct;
			g_p_cache_tiled_us += ct;
			g_p_cache_tiled_n++;
			if (cr < 0) return -1;
			if (cr == 0) goto have_shadow;
		}
		const double n0 = NowUs();
		NBo sh_local;
		if (NewShadow(size, &sh_local, err, errlen)) return -1;
		NBo* sh = &g.dyn[g.ndyn - 1];
		if (GatherParallel(tl, 0, 0, dz, tiled, sh->cpu, pitch, (size_t)slice, gerr, sizeof(gerr))) {
			SetErr(err, errlen, "image slot %d: tiled detile: %s", slot, gerr[0] ? gerr : "failed");
			return -1;
		}
		FlushCpu(sh->cpu, sh->size);
		g.st.pi_gather_us += (uint64_t)(NowUs() - g0);
		g.st.pi_alloc_us += (uint64_t)(NowUs() - n0);
		shadow = sh->va;
	}
have_shadow:
	if (store0) g.st.pi_store_us += (uint64_t)(NowUs() - store0);
	uint32_t desc[8];
	const double gf0 = NowUs();
	const char* why = Gfx10Image(t, desc, shadow, sw_mode, addrlib, GuestOk);
	g.st.pi_gfx_us += (uint64_t)(NowUs() - gf0);
	if (why) {
		SetErr(err, errlen, "image slot %d: %s", slot, why);
		return -1;
	}
	memcpy(table + P4G_BIND_AT(slot), desc, 32);
	return 0;
}
// A descriptor that names no picture there can be (tables hold leftovers at places the shader never looks at, and we cannot tell
// which it will): it reads as zero and the draw is made. The console draws it as well.
static int PrepareImage(const BcpsNativeDraw* d, uint8_t* table, const BcpsNativeImage* img, char* err, size_t errlen) {
	char      own[256] = "";
	const int rc = PrepareImage1(d, table, img, own, sizeof(own));
	if (!rc) return 0;
	if (rc < 0 && !g.poisoned && !strncmp(own, "image slot", 10) && img->slot >= 0 && img->slot < P4G_BIND_MAX) {
		memset(table + P4G_BIND_AT(img->slot), 0, 32);
		static int told;
		if (told++ < 60 || !(told % 1000))
			fprintf(stderr, "NATIVE-IMG-ZERO frame %llu draw %08x %08x %#llx %08x %08x %08x %08x %08x %08x %08x %08x: %s\n", (unsigned long long)g_frame_no, (uint32_t)d->vs_hash, (uint32_t)d->ps_hash, (unsigned long long)img->base, img->sharp[0], img->sharp[1], img->sharp[2], img->sharp[3], img->sharp[4], img->sharp[5], img->sharp[6], img->sharp[7], own);
		return 0;
	}
	SetErr(err, errlen, "%s", own);
	return rc;
}

// A list of pictures: every one of them gets ready, their descriptors go one after the other into memory of their own, and
// the slot gets the address. What did not change since the last draw of this batch is not looked at again.
#define TAB_VA    (P4G_OWN_VA + 0x2140000000ull)
#define TAB_PARTS 16
#define TAB_PART  (1ull << 20)
static uint64_t g_tab_null;
static void TabStamp(uint64_t s[6]) {
	s[0] = g.batch.seq, s[1] = g_tgt_gen + g_tgt_va_gen, s[2] = g_cp_dirty_gen, s[3] = g_cpimg_ver, s[4] = g.batch.conflict_ver_tgt,
	s[5] = g_sig_frame;
}
static uint64_t g_tab_at, g_tab_seq[TAB_PARTS]; // bytes given out so far; the last batch that reads a part
static uint8_t* TabRoom(uint32_t bytes, uint64_t* pos, char* err, size_t errlen) {
	if (!g_tab_bo.handle) {
		const bool uswc = g.env_cmd_uswc;
		if (BoCreate(TAB_PARTS * TAB_PART, uswc ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0, TAB_VA, uswc ? WcType(4) : 0, &g_tab_bo, err, errlen)) return NULL;
		memset(g_tab_seq, 0, sizeof(g_tab_seq));
	}
	if (g_tab_at / TAB_PART != (g_tab_at + bytes - 1) / TAB_PART) g_tab_at = (g_tab_at + TAB_PART - 1) / TAB_PART * TAB_PART;
	const uint32_t p = (uint32_t)(g_tab_at / TAB_PART % TAB_PARTS);
	if (g_tab_at % TAB_PART == 0) { // round again: nobody may read the oldest part any more
		if (g_tab_seq[p] && IN_BATCH(g_tab_seq[p]) && FlushBatch(err, errlen)) return NULL;
	}
	*pos = g_tab_at;
	g_tab_at += (bytes + 63) & ~63ull;
	return (uint8_t*)g_tab_bo.cpu + *pos % (TAB_PARTS * TAB_PART);
}
// Is what was put there still there? The oldest part counts as gone: it is the next one to be written.
static bool TabKept(const BcpsTexTable* t) {
	return t->va && g_tab_at / TAB_PART - t->pos / TAB_PART < TAB_PARTS - 1;
}
static int PrepareTable(const BcpsNativeDraw* d, uint8_t* table, const BcpsNativeImage* img, char* err, size_t errlen) {
	BcpsTexTable* const t = (BcpsTexTable*)(uintptr_t)img->tab;
	if (img->slot < 0 || img->slot >= P4G_BIND_MAX || !t->n || t->n > BCPS_TABLE_MAX) {
		SetErr(err, errlen, "image table slot %d (%u entries)", img->slot, t->n);
		return -1;
	}
	g_tab_n++;
	uint64_t now[6];
	TabStamp(now);
	if (!TabKept(t) || memcmp(now, t->stamp, sizeof(now))) {
		uint8_t desc[BCPS_TABLE_MAX * 32];
		for (int again = 0; again < 3; again++) {
			const uint64_t seq = g.batch.seq;
			for (uint32_t i = 0; i < t->n; i++) {
				const BcpsNativeImage* e = &t->img[i];
				BcpsNativeImage        part;
				uint8_t one[64] = {0};
				bool whole = true;
				if (e->base && !CanRead(d, e->base, e->tiling.size)) { // a streamed texture?
					whole = false;
					const uint32_t first = d->readable ? GcnFirstLevel(&e->tiling, e->base, d->readable, d->readable_user) : 0;
					if (first && first < e->tiling.levels) {
						part = *e;
						GcnCutLevels(&part.tiling, part.sharp, first);
						e = &part, whole = true;
					}
				}
				if (e->base && e->sharp[1] & 0xf0000u && !(bcps_native_live() & 0x40000000)) {
					if (e != &part) part = *e, e = &part;
					GcnUseMinLod(&part.tiling, part.sharp);
				}
				g_tab_pics++;
				if (e->base && !(whole && CompMemo() ? ImgMemoHitLook(e, one) : ImgMemoHit(e, 0, 0, one))) {
					g_tab_long++;
					char why[256] = "";
					bool ok = CanRead(d, e->base + GcnFirstByte(&e->tiling), e->tiling.size - GcnFirstByte(&e->tiling)) &&
					          (!bcps_native_image_in_place(e) || !RegisterMapRange(d, e->base, e->tiling.size, g.live_draw, why, sizeof(why)));
					if (ok && PrepareImage(d, one, e, why, sizeof(why))) ok = false;
					if (g.poisoned) {
						SetErr(err, errlen, "image table: %s", why);
						return -1;
					}
					if (!ok) {
						memset(one, 0, 32);
						if (g_tab_null++ < 40)
							fprintf(stderr, "NATIVE-TABLE slot=%d entry %u of %u at %#llx + %#llx reads as zero: %s\n", img->slot, i, t->n,
							        (unsigned long long)e->base, (unsigned long long)e->tiling.size, why[0] ? why : "not mapped");
					}
				}
				VmImg(one, 0, "table", d->vs_hash, d->ps_hash);
				memcpy(desc + 32 * i, one, 32);
			}
			if (g.batch.seq == seq) break; // else a wait sent the batch away, and with it the notes of what is in use
		}
		g_tab_made++;
		if (!TabKept(t) || memcmp(desc, t->desc, 32 * t->n)) {
			uint8_t* const to = TabRoom(32 * t->n, &t->pos, err, errlen);
			if (!to) return -1;
			memcpy(to, desc, 32 * t->n);
			FlushCpu(to, 32 * t->n);
			memcpy(t->desc, desc, 32 * t->n);
			t->va = g_tab_bo.va + t->pos % (TAB_PARTS * TAB_PART);
			g_tab_put++;
		}
		TabStamp(t->stamp);
	}
	g_tab_seq[t->pos / TAB_PART % TAB_PARTS] = g.batch.seq;
	uint32_t* const w = (uint32_t*)(table + P4G_BIND_AT(img->slot));
	memset(w, 0, 32);
	w[0] = (uint32_t)t->va, w[1] = (uint32_t)(t->va >> 32);
	return 0;
}

static void RawBufferDesc(uint64_t va, uint64_t size, uint32_t d[4]) {
	d[0] = (uint32_t)va;
	d[1] = (uint32_t)(va >> 32) & 0xffffu; // stride 0
	d[2] = (uint32_t)size;
	d[3] = 4u | 5u << 3 | 6u << 6 | 7u << 9 // DST_SEL XYZW
	       | 22u << 12                       // FORMAT 32_FLOAT
	       | 1u << 24                        // RESOURCE_LEVEL (gfx10)
	       | 3u << 28;                       // OOB_SELECT raw
}

// Border colours a game keeps in memory (S# BORDER_COLOR_TYPE 3 with TA_BC_BASE_ADDR). Every colour gets a number in a
// table of our own that only grows, so work already on its way keeps its colours. Compute reads the table through
// another register, which can hang the compute queue (RADV avoids it too): there the nearest fixed colour is taken.
static pthread_mutex_t g_border_mu = PTHREAD_MUTEX_INITIALIZER;
static uint32_t        g_border[4096][4], g_nborder;
static uint32_t BorderFixed(const uint32_t c[4]) {
	float f[4], best = 1e30f;
	uint32_t at = 0;
	static const float k[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 1}, {1, 1, 1, 1}};
	memcpy(f, c, 16);
	for (uint32_t i = 0; i < 3; i++) {
		float d = 0;
		for (int j = 0; j < 4; j++) d += (f[j] - k[i][j]) * (f[j] - k[i][j]);
		if (d < best) best = d, at = i;
	}
	return at << 30;
}
uint32_t bcps_native_border(const uint32_t c[4], int compute) {
	static const uint32_t one = 0x3f800000u;
	for (uint32_t i = 0; i < 3; i++)
		if (c[0] == (i == 2 ? one : 0) && c[1] == c[0] && c[2] == c[0] && c[3] == (i ? one : 0)) return i << 30;
	if (compute || !__atomic_load_n(&p4g_border_on, __ATOMIC_ACQUIRE)) return BorderFixed(c);
	pthread_mutex_lock(&g_border_mu);
	uint32_t i = 0;
	while (i < g_nborder && memcmp(g_border[i], c, 16)) i++;
	const bool room = i < 4096;
	if (room && i == g_nborder) {
		memcpy(g_border[i], c, 16);
		memcpy(g.gds.cpu + GDS_BYTES + i * 16, c, 16);
		FlushCpu(g.gds.cpu + GDS_BYTES + i * 16, 16);
		g_nborder++;
	}
	pthread_mutex_unlock(&g_border_mu);
	return room ? 3u << 30 | i : BorderFixed(c);
}
static void BorderOpen(void) {
	memcpy(g.gds.cpu + GDS_BYTES, g_border, g_nborder * 16);
	FlushCpu(g.gds.cpu + GDS_BYTES, 4096 * 16);
	__atomic_store_n(&p4g_border_va, (uint64_t)BORDER_VA, __ATOMIC_RELEASE);
}

static const char* SamplerDesc(const BcpsNativeSampler* smp, uint32_t desc[4]) {
	uint32_t sharp[4];
	memcpy(sharp, smp->sharp, 16);
	if (sharp[3] >> 30 == 3) sharp[3] &= 0x3fffffffu; // the number bcps_native_border gave
	const char* why = Gfx10Sampler(sharp, desc);
	if (smp->sharp[3] >> 30 == 3) desc[3] |= 3u << 30;
	if (why) return why;
	const uint32_t ratio = (desc[0] >> 9) & 7u, mag = (desc[2] >> 20) & 3u, min = (desc[2] >> 22) & 3u;
	if (g.env_radv_aniso && ratio && (mag > 1 || min > 1)) {
		desc[0] = (desc[0] & ~(7u << 16 | 0x3fu << 21)) | (ratio >> 1) << 16 | ratio << 21;
		desc[1] = (desc[1] & ~(0xfu << 24)) | (ratio + 6) << 24;
	}
	if (g.env_diag_lod0) desc[1] &= ~(0xfffu << 12);
	return NULL;
}
// While an upscaler puts a larger picture together out of many frames, textures are to be as fine as in that picture: of their
// smaller levels a finer one is taken, by so many 256ths. Draws only.
static int32_t g_lod_bias;
void bcps_native_lod_bias(int b) { __atomic_store_n(&g_lod_bias, b, __ATOMIC_RELAXED); }
static void SamplerFiner(uint32_t desc[4]) {
	const int32_t by = __atomic_load_n(&g_lod_bias, __ATOMIC_RELAXED);
	if (!by || !(desc[2] >> 26 & 3)) return; // MIP_FILTER: none
	int32_t b = (int32_t)(desc[2] << 18) >> 18; // LOD_BIAS, 14 bits, 8 of them behind the point
	b = b + by < -8192 ? -8192 : b + by;
	desc[2] = (desc[2] & ~0x3fffu) | ((uint32_t)b & 0x3fffu);
}
int bcps_native_sampler_desc(const BcpsNativeSampler* smp, uint32_t desc[4]) {
	if (smp->slot < 0 || smp->slot >= P4G_BIND_MAX || SamplerDesc(smp, desc)) return -1;
	SamplerFiner(desc);
	return 0;
}
static int PrepareSampler(const BcpsNativeSampler* smp, uint8_t* table, char* err, size_t errlen) {
	uint32_t desc[4];
	if (smp->slot < 0 || smp->slot >= P4G_BIND_MAX) {
		SetErr(err, errlen, "sampler slot %d outside the table", smp->slot);
		return -1;
	}
	const char* why = SamplerDesc(smp, desc);
	if (why) {
		SetErr(err, errlen, "sampler slot %d: %s", smp->slot, why);
		return -1;
	}
	memcpy(table + P4G_BIND_AT(smp->slot), desc, 16);
	return 0;
}

typedef struct {
	uint64_t lo, hi;
} Range;

static int AddRange(const BcpsNativeDraw* d, Range* rs, int* nr, uint64_t addr, uint64_t size, const char* what,
                    char* err, size_t errlen) {
	if (!size) return 0;
	if (addr + size < addr || !CanRead(d, addr, size)) {
		SetErr(err, errlen, "%s %#" PRIx64 " + %" PRIu64 " is not readable guest memory", what, addr, size);
		return -1;
	}
	if (*nr >= BCPS_NATIVE_MAX_RANGES) {
		SetErr(err, errlen, "too many guest ranges");
		return -1;
	}
	const uint64_t lo = addr & ~(uint64_t)0xfff;
	const uint64_t hi = (addr + size + 0xfff) & ~(uint64_t)0xfff;
	if (hi <= lo || hi < lo) {
		SetErr(err, errlen, "%s range wraps", what);
		return -1;
	}
	if (lo >= 0x800000000000ull) {
		SetErr(err, errlen, "%s address %#" PRIx64 " is not a user-space address", what, lo);
		return -1;
	}
	rs[*nr].lo = lo;
	rs[*nr].hi = hi;
	(*nr)++;
	return 0;
}

static int RangeCmp(const void* a, const void* b) {
	const Range* x = a, *y = b;
	return x->lo < y->lo ? -1 : x->lo > y->lo ? 1 : 0;
}

static int MapUserptrRange(uint64_t lo, uint64_t size, NBo* out, char* err, size_t errlen) {
	struct drm_amdgpu_gem_userptr u = {0};
	u.addr = lo;
	u.size = size;
	// Writable whenever the CPU's mapping is: shaders of a game write its memory, and a write to a read-only page is a
	// GPU page fault, which stops this board for good (Until Dawn, 2026-12-24).
	u.flags = AMDGPU_GEM_USERPTR_REGISTER;
	int r = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u);
	const bool writable = !r;
	if (r) {
		static int shown;
		if (shown++ < 24) fprintf(stderr, "NATIVE-MAP read-only: %#" PRIx64 " + %#" PRIx64 " (%s)\n", lo, size, strerror(-r));
		u.flags = AMDGPU_GEM_USERPTR_READONLY;
		r = Ioctl(g.fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u);
	}
	if (r) {
		SetErr(err, errlen, "GEM_USERPTR %#" PRIx64 " + %" PRIu64 ": %s", lo, size, strerror(-r));
		return -1;
	}
	struct drm_amdgpu_gem_va v = {0};
	v.handle = u.handle;
	v.operation = AMDGPU_VA_OP_MAP;
	v.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
	v.va_address = lo;
	v.map_size = size;
	r = VaIoctl(&v);
	if (r) {
		struct drm_gem_close cl = {0};
		cl.handle = u.handle;
		(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
		SetErr(err, errlen, "GEM_VA map userptr %#" PRIx64 " + %" PRIu64 ": %s", lo, size, strerror(-r));
		return -1;
	}
	memset(out, 0, sizeof(*out));
	out->handle = u.handle;
	out->va = lo;
	out->size = size;
	out->userptr = true;
	out->writable = writable;
	UserNote(out->handle, lo, size, lo, writable);
	return 0;
}

// Guest range -> GPU VA at the same address: udmabuf slice when eligible (flag on), else userptr.
static int MapGuestRange(uint64_t lo, uint64_t size, NBo* out, uint64_t* dm_off, bool* dm, char* err,
                         size_t errlen) {
	*dm = false;
	if (g_dmem_env) {
		const int r = DmMapAt(lo, size, lo, out, dm_off, err, errlen);
		if (r == 0) {
			*dm = true;
			g_dm.n_map++;
			return 0;
		}
		if (r < 0) return -1;
		g_dm.n_fb++;
	}
	return MapUserptrRange(lo, size, out, err, errlen);
}

// A cached udmabuf entry is tied to a memfd offset; when the mapping table was reloaded, check the guest did not
// remap the VA. 1 = still valid, 0 = dropped (caller recreates), -1 = error.
static int MapEntryRevalidate(NMapCache* mc, char* err, size_t errlen) {
	const bool broken = !mc->dmem && UserBroken(mc->bo.handle);
	if (!mc->dmem && !broken) return 1;
	if (!broken) DmFresh();
	if (!broken && mc->dmem_gen == g_dm.gen) return 1;
	if (!broken && DmSigAt(mc->lo, mc->size) == mc->dmem_off) {
		mc->dmem_gen = g_dm.gen;
		return 1;
	}
	if (broken && mc->last_use == g.target_gen) return 1; // its pieces will do for this operation
	if (mc->last_use == g.target_gen) {
		SetErr(err, errlen, "remapped guest range %#" PRIx64 " is still in use", mc->lo);
		return -1;
	}
	if (g.batch.ndraws && IN_BATCH(mc->batch_seq)) {
		if (FlushBatch(err, errlen)) return -1;
	}
	BoFree(&mc->bo), g_map_gen++;
	memset(mc, 0, sizeof(*mc));
	return 0;
}

// Where in the cache a range was last. Every megabyte of 64 GB has a place of its own: with 256 places for two thousand
// blocks nearly every look-up went through the whole list, a third of the native thread's time in Until Dawn.
#define MAP_HINT_BLK 65536u
static uint16_t g_map_hint[MAP_HINT_BLK + 4096];
_Static_assert(MAP_CACHE_MAX <= 65536, "g_map_hint");
static inline unsigned MapHintBucket(uint64_t lo, uint64_t size) {
	if (size == MAP_BLOCK_SIZE) return (unsigned)(lo / MAP_BLOCK_SIZE) & (MAP_HINT_BLK - 1);
	uint64_t h = lo ^ (size * 0x9e3779b97f4a7c15ull);
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	return MAP_HINT_BLK + (unsigned)((h >> 32) & 4095u);
}
// Every whole block of the range has a mapping already.
static bool Registered(uint64_t lo, uint64_t size) {
	for (uint64_t b = lo & ~(uint64_t)(MAP_BLOCK_SIZE - 1); b < lo + size; b += MAP_BLOCK_SIZE) {
		const int k = g_map_hint[MapHintBucket(b, MAP_BLOCK_SIZE)];
		if (k < 0 || k >= MAP_CACHE_MAX || !g.map_cache[k].on || g.map_cache[k].lo != b || g.map_cache[k].size != MAP_BLOCK_SIZE) return false;
	}
	return true;
}
static int EnsureMapEntry(uint64_t lo, uint64_t size, bool use_cache, char* err, size_t errlen) {
	if (g.cp_enabled && g.cp_flush_mode >= 4) CpFlushOverlapForRead(lo, size, NULL, NULL);
	if (use_cache) {
		const unsigned hb = MapHintBucket(lo, size);
		const int hs = g_map_hint[hb];
		if (hs >= 0 && hs < MAP_CACHE_MAX) {
			NMapCache* mc = &g.map_cache[hs];
			if (mc->on && mc->lo == lo && mc->size == size) {
				const int rv = MapEntryRevalidate(mc, err, errlen);
				if (rv < 0) return -1;
				if (rv > 0) {
					MapMarkUsed(mc);
					return 0;
				}
			}
		}
		for (int k = 0; k < MAP_CACHE_MAX; k++) {
			NMapCache* mc = &g.map_cache[k];
			if (mc->on && mc->lo == lo && mc->size == size) {
				const int rv = MapEntryRevalidate(mc, err, errlen);
				if (rv < 0) return -1;
				if (rv == 0) continue;
				g_map_hint[hb] = (uint16_t)k;
				MapMarkUsed(mc);
				return 0;
			}
		}
		uint64_t hi = lo + size < lo ? ~(uint64_t)0 : lo + size;
		// Guest memory is mapped at its own address, so an entry that holds the whole range will do, and one of this
		// very operation that covers a part of it is replaced by one for both.
		for (int k = 0; k < MAP_CACHE_MAX; k++) {
			NMapCache* mc = &g.map_cache[k];
			if (!mc->on || mc->lo > lo || mc->lo + mc->size < hi) continue;
			const int rv = MapEntryRevalidate(mc, err, errlen);
			if (rv < 0) return -1;
			if (rv == 0) break;
			g_map_hint[hb] = (uint16_t)k;
			MapMarkUsed(mc);
			return 0;
		}
		for (int k = 0; k < MAP_CACHE_MAX; k++) {
			NMapCache* mc = &g.map_cache[k];
			if (!mc->on) continue;
			if (!(lo < mc->lo + mc->size && mc->lo < hi)) continue;
			if (mc->last_use == g.target_gen) {
				const uint64_t mlo = mc->lo, mhi = mc->lo + mc->size;
				int            n = 0;
				for (int i = 0; i < g_ndraw_maps; i++)
					if (g_draw_maps[i] != k) g_draw_maps[n++] = g_draw_maps[i];
				g_ndraw_maps = n;
				if (g.batch.ndraws && IN_BATCH(mc->batch_seq) && FlushBatch(err, errlen)) return -1;
				if (mc->on) BoFree(&mc->bo), g_map_gen++;
				memset(mc, 0, sizeof(*mc));
				if (mlo < lo || mhi > hi) {
					if (mlo < lo) lo = mlo;
					if (mhi > hi) hi = mhi;
					size = hi - lo;
					k = -1; // the wider range may touch more of them
				}
				continue;
			}
			if (g.batch.ndraws && IN_BATCH(mc->batch_seq)) {
				if (FlushBatch(err, errlen)) return -1;
			}
			BoFree(&mc->bo), g_map_gen++;
			memset(mc, 0, sizeof(*mc));
		}
		for (;;) {
			int      slot = -1;
			uint64_t oldest = UINT64_MAX;
			for (int k = 0; k < MAP_CACHE_MAX; k++) {
				NMapCache* mc = &g.map_cache[k];
				if (!mc->on) {
					slot = k;
					break;
				}
				if (mc->last_use == g.target_gen) continue;
				if (g.batch.ndraws && IN_BATCH(mc->batch_seq)) continue;
				if (mc->last_use < oldest) {
					oldest = mc->last_use;
					slot = k;
				}
			}
			if (slot >= 0) {
				NMapCache* mc = &g.map_cache[slot];
				if (mc->on) BoFree(&mc->bo), g_map_gen++;
				memset(mc, 0, sizeof(*mc));
				bool dm = false;
				uint64_t dm_off = 0;
				if (MapGuestRange(lo, size, &mc->bo, &dm_off, &dm, err, errlen)) return -1;
				mc->on = true;
				mc->lo = lo;
				mc->size = size;
				mc->dmem = dm;
				mc->dmem_off = dm_off;
				mc->dmem_gen = g_dm.gen;
				g_map_hint[hb] = (uint16_t)slot;
				MapMarkUsed(mc);
				return 0;
			}
			if (g.batch.ndraws) {
				if (FlushBatch(err, errlen)) return -1;
				continue;
			}
			SetErr(err, errlen, "map cache is full of ranges used by this draw");
			return -1;
		}
	}
	if (g.ndyn == DYN_MAX) {
		SetErr(err, errlen, "too many dynamic buffers (guest)");
		return -1;
	}
	bool dm = false;
	uint64_t dm_off = 0;
	if (MapGuestRange(lo, size, &g.dyn[g.ndyn++], &dm_off, &dm, err, errlen)) return -1;
	return 0;
}

#include "bcps_haz.h"
bool bcps_native_haz_snap(void) { return HazSnap(); }
void bcps_native_haz_check(void) { HazCheck(); }

// Blocks already mapped and checked in this frame.
static int16_t g_mapf[65536]; // 64 GB: with 4096 places blocks 4 GB apart took each other's
// A block with holes in it (a game that commits its memory piece by piece): the whole readable run around a range is
// mapped, so that every range in it finds the same entry. Mapped range by range, two that overlap pushed each other out
// in turns, with a wait for the GPU each time.
#define MAP_PAGE 0x4000ull
static int16_t  g_mapp[16384];
static uint32_t MapPartAt(uint64_t lo) { return (uint32_t)((lo >> 14) * 0x9e3779b1u) >> 18; }
static bool     MapPartHit(uint64_t lo, uint64_t hi) {
	NMapCache* const mc = &g.map_cache[g_mapp[MapPartAt(lo)]];
	if (!mc->on || lo < mc->lo || hi > mc->lo + mc->size || mc->fast_frame != g_frame_no || (mc->dmem ? mc->dmem_gen != g_dm.gen : UserBroken(mc->bo.handle)))
		return false;
	MapMarkUsed(mc);
	return true;
}
static int MapPart(const BcpsNativeDraw* d, uint64_t lo, uint64_t hi, char* err, size_t errlen) { // LO..HI: in one block
	if (MapPartHit(lo, hi)) return 0;
	const uint64_t b = lo & ~(MAP_BLOCK_SIZE - 1);
	uint64_t       rlo = lo & ~(MAP_PAGE - 1), rhi = (hi + MAP_PAGE - 1) & ~(MAP_PAGE - 1);
	if (!CanRead(d, rlo, rhi - rlo)) return EnsureMapEntry(lo, hi - lo, true, err, errlen);
	const int k0 = g_mapp[MapPartAt(lo)]; // from an earlier frame, looked at again
	if (g.map_cache[k0].on && lo >= g.map_cache[k0].lo && hi <= g.map_cache[k0].lo + g.map_cache[k0].size && !(g.map_cache[k0].lo & (MAP_PAGE - 1))) {
		const int rv = MapEntryRevalidate(&g.map_cache[k0], err, errlen);
		if (rv < 0) return -1;
		if (rv > 0) {
			MapMarkUsed(&g.map_cache[k0]);
			g.map_cache[k0].fast_frame = g_frame_no;
			return 0;
		}
	}
	while (rlo > b && CanRead(d, rlo - MAP_PAGE, MAP_PAGE)) rlo -= MAP_PAGE;
	while (rhi < b + MAP_BLOCK_SIZE && CanRead(d, rhi, MAP_PAGE)) rhi += MAP_PAGE;
	if (EnsureMapEntry(rlo, rhi - rlo, true, err, errlen)) return -1;
	const int k = g_map_hint[MapHintBucket(rlo, rhi - rlo)];
	if (k >= 0 && k < MAP_CACHE_MAX && g.map_cache[k].on && g.map_cache[k].lo <= rlo && g.map_cache[k].lo + g.map_cache[k].size >= rhi)
		g.map_cache[k].fast_frame = g_frame_no, g_mapp[MapPartAt(lo)] = (int16_t)k;
	return 0;
}
static RangeMemo RangeKey(uint64_t alo, uint64_t ahi) {
	return (RangeMemo){alo, ahi, g.batch.seq, g_frame_no, (uint32_t)g_dm.gen, __atomic_load_n(&g_um_broken, __ATOMIC_ACQUIRE), g_map_gen};
}
static RangeMemo* RangeAt(uint64_t alo, uint64_t ahi) { return &g_rmemo[((alo >> 20) * 0x9e3779b1u + (ahi >> 20) * 0x85ebca6bu) >> 7 & 511]; }
static bool RangeKnown(uint64_t alo, uint64_t ahi) { // whole blocks
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_RANGE_MEMO") && *getenv("BCPS_NATIVE_RANGE_MEMO") == '0');
	if (!on || ahi - alo <= 2 * MAP_BLOCK_SIZE || g_nrmemo_new == 32) return false;
	const RangeMemo k = RangeKey(alo, ahi);
	const RangeMemo* const m = RangeAt(alo, ahi);
	if (m->lo != alo || m->hi != ahi || m->seq != k.seq || m->frame != k.frame || m->dm != k.dm || m->broken != k.broken || m->maps != k.maps) return false;
	g_rmemo_new[g_nrmemo_new++] = k; // the batch may still change before this draw is in it
	g_rmemo_hit++;
	return true;
}
static void RangeNote(uint64_t alo, uint64_t ahi) { // every block of it is marked for this draw
	if (ahi - alo <= 2 * MAP_BLOCK_SIZE || g_nrmemo_new == 32) return;
	g_rmemo_new[g_nrmemo_new] = RangeKey(alo, ahi);
	g_rmemo_new[g_nrmemo_new++].seq = 0;
}
// A range was known in a batch that has gone meanwhile, or lost a block: its blocks join the new one.
static void RangesAgain(void) {
	for (int i = 0; i < g_nrmemo_new; i++) {
		RangeMemo* const m = &g_rmemo_new[i];
		const RangeMemo  k = RangeKey(m->lo, m->hi);
		if (!m->seq || (m->seq == k.seq && m->maps == k.maps)) continue;
		char err[256] = "";
		for (uint64_t b = m->lo; b < m->hi; b += MAP_BLOCK_SIZE)
			if (EnsureMapEntry(b, MAP_BLOCK_SIZE, true, err, sizeof(err))) fprintf(stderr, "NATIVE-RANGE %#llx: %s\n", (unsigned long long)b, err);
	}
}
static void RangesDone(void) {
	for (int i = 0; i < g_nrmemo_new; i++) {
		const uint64_t lo = g_rmemo_new[i].lo, hi = g_rmemo_new[i].hi;
		*RangeAt(lo, hi) = RangeKey(lo, hi);
	}
}
static bool MapFast(uint64_t lo, uint64_t size) {
	const uint64_t hi = lo + size;
	if (hi > lo && RangeKnown(lo & ~(MAP_BLOCK_SIZE - 1), (hi + MAP_BLOCK_SIZE - 1) & ~(MAP_BLOCK_SIZE - 1))) return true;
	if (hi < lo || !size || size > (64ull << 20)) return false;
	bool parts = false;
	for (uint64_t b = lo & ~(MAP_BLOCK_SIZE - 1); b < hi; b += MAP_BLOCK_SIZE) {
		NMapCache* mc = &g.map_cache[g_mapf[(b / MAP_BLOCK_SIZE) & 65535]];
		if (!mc->on || mc->lo != b || mc->size != MAP_BLOCK_SIZE || mc->fast_frame != g_frame_no ||
		    (mc->dmem ? mc->dmem_gen != g_dm.gen : UserBroken(mc->bo.handle))) {
			if (!MapPartHit(b > lo ? b : lo, b + MAP_BLOCK_SIZE < hi ? b + MAP_BLOCK_SIZE : hi)) return false;
			parts = true;
			continue;
		}
		MapMarkUsed(mc);
	}
	if (!parts) RangeNote(lo & ~(MAP_BLOCK_SIZE - 1), (hi + MAP_BLOCK_SIZE - 1) & ~(MAP_BLOCK_SIZE - 1));
	return true;
}
static int RegisterMapRange(const BcpsNativeDraw* d, uint64_t lo, uint64_t size, bool use_cache, char* err,
                            size_t errlen) {
	SLOW_SCOPE("map-kb", size >> 10);
	const uint64_t blk = MAP_BLOCK_SIZE;
	const uint64_t alo = lo & ~(blk - 1);
	const uint64_t ahi = (lo + size + blk - 1) & ~(blk - 1);
	if (use_cache && ahi > alo && lo + size > lo && RangeKnown(alo, ahi)) return 0;
	if (ahi > alo && !(lo + size < lo) && CanRead(d, alo, ahi - alo)) {
		for (uint64_t b = alo; b < ahi; b += blk)
			if (EnsureMapEntry(b, blk, use_cache, err, errlen)) return -1;
			else if (g_fast_draw && use_cache) {
				const int k = g_map_hint[MapHintBucket(b, blk)];
				if (k >= 0 && k < MAP_CACHE_MAX && g.map_cache[k].on && g.map_cache[k].lo == b && g.map_cache[k].size == blk)
					g.map_cache[k].fast_frame = g_frame_no, g_mapf[(b / blk) & 65535] = (int16_t)k;
			}
		if (use_cache) RangeNote(alo, ahi);
		return 0;
	}
	if (use_cache && size && lo + size > lo && CanRead(d, lo, size)) {
		for (uint64_t b = alo; b < ahi; b += blk) {
			const uint64_t plo = b > lo ? b : lo, phi = b + blk < lo + size ? b + blk : lo + size;
			if (CanRead(d, b, blk) ? EnsureMapEntry(b, blk, true, err, errlen) : MapPart(d, plo, phi, err, errlen)) return -1;
		}
		return 0;
	}
	return EnsureMapEntry(lo, size, use_cache, err, errlen);
}

static uint64_t g_img_done; // bit i: image i of this draw came from the memo
static bool g_direct, g_direct_taken; // the operation reads guest memory in place (bcps_native_direct_take)
static uint64_t g_direct_info[BCPS_DIRECT_MAX][3];
static int g_direct_n;
static void Direct(int kind, uint64_t base, uint64_t size) {
	g_direct = true;
	if (g_direct_taken) g_direct_taken = false, g_direct_n = 0;
	if (g_direct_n < BCPS_DIRECT_MAX) g_direct_info[g_direct_n][0] = (uint64_t)kind, g_direct_info[g_direct_n][1] = base, g_direct_info[g_direct_n++][2] = size;
}
#define DIRECT(k, b, s) Direct(k, b, s)
int bcps_native_direct_info(const uint64_t (**info)[3]) { // of the operation bcps_native_direct_take was asked about last
	*info = g_direct_info;
	return g_direct_n;
}
bool bcps_native_direct_take(void) {
	const bool d = g_direct;
	g_direct = false, g_direct_taken = true;
	return d;
}
// Is the texture read where the game keeps it (no prepared copy, see below)? For bcps_mt.c.
bool bcps_native_image_in_place(const BcpsNativeImage* img) {
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	const uint32_t type = t[3] >> 28, tiling = (t[3] >> 20) & 0x1fu;
	NLinearPitchCopy lpg;
	return img->base && !((t[3] >> 16) & 0xfu) && tl->levels == 1 && !tl->block && type != 11 && type != 12 && type != 13 &&
	       (tiling == 8 || tiling == 31) && !LinearPitchCopyGeom(t, tl, &lpg);
}
// The descriptor in TABLE points into guest memory at IMG: let it point to the copy instead.
static void SnapImageAt(const BcpsNativeImage* img, uint32_t snap, uint8_t* table);
static void SnapImage(const BcpsNativeDraw* d, int i, uint8_t* table) {
	const BcpsNativeImage* img = &d->images[i];
	const BcpsHotImage* hi = d->hot && i < (int)d->hot->nimage ? (const BcpsHotImage*)((const BcpsHotRange*)(d->hot + 1) + d->hot->nrange) + i : NULL;
	SnapImageAt(img, hi ? hi->snap : 0, table);
}
static void SnapImageAt(const BcpsNativeImage* img, uint32_t snap, uint8_t* table) {
	if (!snap || img->slot < 0) return;
	uint32_t* const w = (uint32_t*)(table + P4G_BIND_AT(img->slot));
	const uint64_t  va = ((uint64_t)w[0] | (uint64_t)(w[1] & 0xff) << 32) << 8;
	if (va < (img->base & ~255ull) || va >= img->base + img->tiling.size) return;
	const uint64_t to = (BCPS_NATIVE_SNAP_VA + snap - 1 + (va - img->base)) >> 8;
	w[0] = (uint32_t)to, w[1] = (w[1] & ~0xffu) | (uint32_t)(to >> 32);
}
static uint64_t g_reg_skip; // bindings of meta[0] that need no guest memory
// Guest memory that a texture not found in the memo needs: what the GPU reads in place joins RS, the rest has to be readable.
static int RegisterImage(const BcpsNativeDraw* d, const BcpsNativeImage* img, bool snapped, bool use_cache, Range* rs, int* nr, char* err, size_t errlen) {
	if (LiveTargetForImage(img)) {
		// Direct target sampling uses the target BO, but the CPU fallback/diagnostics may still read
		// the guest surface; require it readable like any other image.
		if (!CanRead(d, img->base + GcnFirstByte(&img->tiling), img->tiling.size - GcnFirstByte(&img->tiling))) {
			SetErr(err, errlen, "image %#" PRIx64 " + %" PRIu64 " is not readable guest memory", img->base,
			       img->tiling.size);
			return -1;
		}
		return 0;
	}
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	const uint32_t type = t[3] >> 28, last_lvl = (t[3] >> 16) & 0xfu;
	const uint32_t tiling = (t[3] >> 20) & 0x1fu;
	NLinearPitchCopy lpg;
	const bool pitch_copy = LinearPitchCopyGeom(t, tl, &lpg);
	const bool shadowed = last_lvl || tl->levels != 1 || tl->block || type == 11 || type == 12 || type == 13 ||
	                      (tiling != 8 && tiling != 31) || pitch_copy;
	if (use_cache && shadowed) {
		// The GPU reads our prepared shadow BO; the CPU still needs readable guest bytes to copy/hash.
		const uint64_t need = pitch_copy && lpg.src_bytes > tl->size ? lpg.src_bytes : tl->size;
		if (!CanRead(d, img->base + GcnFirstByte(tl), need - GcnFirstByte(tl))) {
			SetErr(err, errlen, "image %#" PRIx64 " + %" PRIu64 " is not readable guest memory", img->base,
			       need);
			return -1;
		}
		return 0;
	}
	if (snapped) return 0; // see SnapImage
	// A dispatch's result that the game's memory does not have: read from our copy (PrepareImage), the memory itself is left alone.
	const CpImg* cp = NULL;
	if (g.cp_enabled) {
		cp = CpFindImgExact(img, img->single_mip ? img->mip : 0, img->single_mip != 0, true);
		if (!cp && g.env_cp_shadow_read) cp = CpFindImgSample(img, tl);
	}
	if (!cp || !cp->dirty) DIRECT('t', img->base, tl->size);
	return AddRange(d, rs, nr, img->base, tl->size, "image", err, errlen);
}
static int RegisterGuest(const BcpsNativeDraw* d, char* err, size_t errlen) {
	if (d->index_size || d->indirect_va) DIRECT(d->index_size ? 'i' : 'a', d->index_va, d->index_size);
	const bool use_cache = g.live_draw || g.env_cache_force;
	const bool fast = g_fast_draw && use_cache && (!g.cp_enabled || g.cp_flush_mode < 4);
#define FAST_RANGE(lo, sz) (fast && (MapFast(lo, sz) ? (g_mfast_hit++, true) : (g_mfast_miss++, false)))
	Range rs[BCPS_NATIVE_MAX_RANGES];
	int nr = 0;
	const P4gMeta* reg_metas[4] = {d->meta[0], d->meta[1], d->tess ? d->meta_hs : NULL,
	                               d->geometry ? d->meta_gs : NULL};
	const BcpsHotRange* const hr = d->hot ? (const BcpsHotRange*)(d->hot + 1) : NULL;
	if (g_haz_rec && d->index_size) HazNote('i', d->ps_hash, d->index_va, d->index_size);
	for (uint32_t i = 0; hr && i < d->hot->nrange; i++) {
		if (g_haz_rec) HazNote('b', d->ps_hash, hr[i].base, hr[i].size);
		if (hr[i].size) DIRECT(hr[i].slot < 0 ? 'n' : 'b', hr[i].base, hr[i].size);
		if (hr[i].size && FAST_RANGE(hr[i].base, hr[i].size)) continue;
		if (AddRange(d, rs, &nr, hr[i].base, hr[i].size, "guest binding", err, errlen)) return -1;
	}
	for (int mi = 0; mi < 4 && !hr; mi++) {
		const P4gMeta* m = reg_metas[mi];
		if (!m) continue;
		for (int bi = 0; bi < m->nbind; bi++) {
			const P4gMetaBind* b = &m->bind[bi];
			if (b->type != P4G_BIND_GUEST || b->navail < 3) continue;
			if (bi < 64 && (g_reg_skip >> bi & 1)) continue; // read from its copy
			const uint32_t* w = b->words;
			const uint64_t base = w[0] | (uint64_t)(w[1] & 0xFFF) << 32;
			const uint32_t stride = (w[1] >> 16) & 0x3FFF;
			const uint64_t size = P4gVBytes(w);
			if (g_haz_rec) HazNote('b', d->ps_hash, base, size);
			if (size) DIRECT('b', base, size);
			if (size && FAST_RANGE(base, size)) continue;
			if (AddRange(d, rs, &nr, base, size, "guest binding", err, errlen)) return -1;
		}
	}
	for (int i = 0; i < d->nimages; i++) {
		const BcpsNativeImage* img = &d->images[i];
		if ((i < 64 && (g_img_done >> i & 1)) || !img->base) continue;
		if (RegisterImage(d, img, hr && i < (int)d->hot->nimage && ((const BcpsHotImage*)(hr + d->hot->nrange))[i].snap, use_cache, rs, &nr, err, errlen)) return -1;
	}
	if (d->index_size && !FAST_RANGE(d->index_va, d->index_size)) {
		if (AddRange(d, rs, &nr, d->index_va, d->index_size, "index buffer", err, errlen)) return -1;
	}
	if (!nr) return 0;
	qsort(rs, (size_t)nr, sizeof(rs[0]), RangeCmp);
	int nm = 0;
	for (int i = 0; i < nr; i++) {
		if (nm && rs[i].lo <= rs[nm - 1].hi) {
			if (rs[i].hi > rs[nm - 1].hi) rs[nm - 1].hi = rs[i].hi;
		} else {
			rs[nm++] = rs[i];
		}
	}
	for (int i = 0; i < nm; i++) {
		if (RegisterMapRange(d, rs[i].lo, rs[i].hi - rs[i].lo, use_cache, err, errlen)) return -1;
	}
	return 0;
}
static int RegisterGuestSkip(const BcpsNativeDraw* d, uint64_t skip, char* err, size_t errlen) {
	g_reg_skip = skip;
	const int rc = RegisterGuest(d, err, errlen);
	g_reg_skip = 0;
	return rc;
}

// Addresses of ours whose picture another device reads: made in buffers that can be handed out.
static uint64_t g_open_va[32];
static uint32_t g_open_n;
static bool BoOpenVa(uint64_t va) {
	for (uint32_t i = 0; i < 32 && i < g_open_n; i++)
		if (g_open_va[i] == va) return true;
	return false;
}
static NTarget* TargetFind(uint64_t va, uint64_t size) {
	const uint64_t want = (size + 4095u) & ~(uint64_t)4095u;
	for (int i = 0; i < TARGET_MAX; i++) {
		NTarget* t = &g.targets[i];
		if (t->on && t->bo.va == va && t->bo.size == want) return t;
	}
	return NULL;
}

static NTarget* TargetGet(uint64_t va, uint64_t size, bool* created, char* err, size_t errlen) {
	*created = false;
	const uint64_t want = (size + 4095u) & ~(uint64_t)4095u;
	if (!va || !size || !TargetVaOk(va)) {
		SetErr(err, errlen, "target VA %#" PRIx64 " (%" PRIu64 " bytes) out of range", va, size);
		return NULL;
	}
	enum { TGET_BUCKETS = 64 };
	static int tget_slot[TGET_BUCKETS];
	static uint64_t tget_va[TGET_BUCKETS];
	const unsigned tget_h = (unsigned)((((va >> 12) * 0x9e3779b1u) >> 26) & (TGET_BUCKETS - 1));
	if (tget_va[tget_h] == va) {
		const int ci = tget_slot[tget_h];
		if (ci >= 0 && ci < TARGET_MAX) {
			NTarget* tc = &g.targets[ci];
			if (tc->on && tc->bo.va == va && tc->bo.size == want) {
				TargetUse(tc);
				return tc;
			}
		}
	}
	int slot = -1, victim = -1;
	for (int i = 0; i < TARGET_MAX; i++) {
		NTarget* t = &g.targets[i];
		if (!t->on) {
			if (slot < 0) slot = i;
			continue;
		}
		if (t->bo.va == va) {
			if (t->bo.size == want) {
				TargetUse(t);
				tget_va[tget_h] = va;
				tget_slot[tget_h] = i;
				return t;
			}
			if (TraceDrops())
				fprintf(stderr, "NATIVE-DROP kind=resize target=%#llx guest=%#llx old=%llu new=%llu\n",
				        (unsigned long long)va, (unsigned long long)t->guest_va,
				        (unsigned long long)t->bo.size, (unsigned long long)want);
			if (g.batch.ndraws && FlushBatch(err, errlen)) return NULL;
			if (t->guest_va) CacheDropViewsRange(t->guest_va, TargetGuestSize(t));
			BoFree(&t->bo);
			t->on = false, g_tgt_gen++;
			if (slot < 0) slot = i;
			continue;
		}
		if (RangeOverlap(t->bo.va, t->bo.size, va, want)) { // a target nobody used for long: its address was given away
			if (g.batch.ndraws && FlushBatch(err, errlen)) return NULL;
			if (t->guest_va) CacheDropViewsRange(t->guest_va, TargetGuestSize(t));
			BoFree(&t->bo);
			t->on = false, g_tgt_gen++;
			if (slot < 0) slot = i;
			continue;
		}
		if (t->last_use == g.target_gen) continue; // already prepared for this draw
		if (victim < 0 || t->last_use < g.targets[victim].last_use) victim = i;
	}
	if (slot < 0) {
		if (victim < 0) {
			SetErr(err, errlen, "all %d native target slots are in use", TARGET_MAX);
			return NULL;
		}
		slot = victim;
		if (TraceDrops())
			fprintf(stderr, "NATIVE-DROP kind=evict target=%#llx guest=%#llx want=%#llx new=%llu\n",
			        (unsigned long long)g.targets[slot].bo.va,
			        (unsigned long long)g.targets[slot].guest_va, (unsigned long long)va,
			        (unsigned long long)want);
		if (g.batch.ndraws && FlushBatch(err, errlen)) return NULL;
		if (g.targets[slot].guest_va)
			CacheDropViewsRange(g.targets[slot].guest_va, TargetGuestSize(&g.targets[slot]));
		BoFree(&g.targets[slot].bo);
		g.targets[slot].on = false;
	}
	NTarget* t = &g.targets[slot];
	memset(t, 0, sizeof(*t)), g_tgt_gen++;
	const uint64_t tcflags = g.env_target_uswc || (GpuL2() & 16) ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0;
	const uint32_t tcvm = g.env_target_uswc ? AMDGPU_VM_MTYPE_UC : 0;
	// The target before this one may be gone while queued draws still use its memory, which keeps its address until then.
	for (int i = 0; i < g_nretired; i++)
		if (RangeOverlap(g_retired[i].va, g_retired[i].size, va, want)) {
			if (FlushBatch(err, errlen)) return NULL;
			break;
		}
	g_bo_extern = BoOpenVa(va);
	if (BoCreate(size, tcflags, va, tcvm, &t->bo, err, errlen)) return NULL;
	t->on = true;
	TargetUse(t);
	t->content_gen = ++g.content_gen;
	*created = true;
	tget_va[tget_h] = va;
	tget_slot[tget_h] = slot;
	FlushCpu(t->bo.cpu, t->bo.size);
	return t;
}

static void AddUsed(NTarget** used, int* nused, NTarget* t) {
	for (int i = 0; i < *nused; i++)
		if (used[i] == t) return;
	if (*nused >= TARGET_USED_MAX) return;
	used[(*nused)++] = t;
}

static uint32_t DepthFill16(uint32_t bits) {
	float f;
	memcpy(&f, &bits, 4);
	double d = f > 0.0f ? (double)f : 0.0;
	if (d > 1.0) d = 1.0;
	return (uint32_t)nearbyint(d * 65535.0);
}

// Offline live-target simulation (BCPS_NATIVE_LIVE_SIM=1, with shadow_replay --native): persistent targets
// and direct target sampling behave as in the live game, while newly created targets start with the offline
// per-draw reference clear value so reference captures can be compared.
static bool LiveSim(void) {
	return g.env_live_sim;
}

static void FillTargetBytes(uint8_t* dst, uint64_t bytes, const uint8_t* clr, uint32_t bpe) {
	if (!dst || !bytes || !bpe) return;
	const uint64_t n = bytes / bpe;
	if (!n) return;
	bool uniform = true;
	for (uint32_t i = 1; i < bpe; i++)
		if (clr[i] != clr[0]) uniform = false;
	if (uniform) {
		memset(dst, clr[0], (size_t)(n * bpe));
		return;
	}
	RepeatPattern(dst, n * bpe, clr, bpe);
}

// Large target clears use non-temporal stores + sfence (like SyncTargetsFromSourceEx) to avoid the
// write-allocate read pass and per-line clflush that memset + FlushCpu paid on every cleared target.
static bool FillTargetNT(uint8_t* dst, uint64_t bytes, const uint8_t* clr, uint32_t bpe) {
	if (!dst || !bytes || !bpe || bpe > bytes || bytes < 64u * 1024u) return false;
	return RepeatPatternNT(dst, bytes, clr, bpe);
}

static bool g_htile_any; // some depth target has HTILE
static bool SameTargets(const P4gTargets* a, const P4gTargets* b) {
	if (a->ncolour != b->ncolour || a->have_depth != b->have_depth || a->have_linear || b->have_linear) return false;
	for (int i = 0; i < a->ncolour; i++) {
		const P4gColourTarget *x = &a->colour[i], *y = &b->colour[i];
		if (x->mrt != y->mrt || x->samples != y->samples || x->va != y->va || x->size != y->size || x->sw_mode != y->sw_mode || x->guest_va != y->guest_va ||
		    x->bpe != y->bpe || x->width != y->width || x->height != y->height || x->tile_mode != y->tile_mode)
			return false;
	}
	const P4gDepthTarget *x = &a->depth, *y = &b->depth;
	return !a->have_depth || (x->nfields == y->nfields && x->samples == y->samples && x->va == y->va && x->size == y->size && x->sw_mode == y->sw_mode &&
	                          x->stencil_offset == y->stencil_offset && x->bpe == y->bpe && x->width == y->width &&
	                          x->height == y->height && x->guest_va == y->guest_va && x->stencil_guest_va == y->stencil_guest_va &&
	                          x->tile_mode == y->tile_mode && x->htile_va == y->htile_va && x->htile_flags == y->htile_flags);
}
static bool HzStale(const NTarget* t) { return t->kind == 1 && t->hz_off && t->hz_gen != t->content_gen; }
static int PrepareTargetsFull(const BcpsNativeDraw* d, NTarget** used, int* nused, char* err, size_t errlen);
// The targets of the previous draw again, and nothing to clear.
static int PrepareTargets(const BcpsNativeDraw* d, NTarget** used, int* nused, char* err, size_t errlen) {
	static P4gTargets last;
	static NTarget*   lused[TARGET_USED_MAX];
	static int        lnused = -1;
	static uint64_t   lgen;
	const P4gTargets* T = d->targets;
	if (!g_fast_draw || !T || !d->live_targets) return PrepareTargetsFull(d, used, nused, err, errlen);
	bool clear = T->have_depth && (d->depth_clear || d->stencil_clear);
	for (int i = 0; i < T->ncolour && i < 8; i++) clear |= d->colour_clear[T->colour[i].mrt & 7] != 0;
	bool stale = false;
	for (int i = 0; i < lnused; i++) stale |= HzStale(lused[i]);
	if (!clear && !stale && lnused >= 0 && lgen == g_tgt_gen + g_tgt_va_gen && SameTargets(T, &last)) {
		for (int i = 0; i < lnused; i++) TargetUse(lused[i]), used[i] = lused[i];
		*nused = lnused;
		g_tmemo_hit++;
		return 0;
	}
	g_tmemo_miss++;
	lnused = -1;
	if (PrepareTargetsFull(d, used, nused, err, errlen)) return -1;
	if (T->have_linear) return 0;
	last = *T;
	memcpy(lused, used, sizeof(lused[0]) * (size_t)*nused);
	lnused = *nused;
	lgen = g_tgt_gen + g_tgt_va_gen;
	return 0;
}
// HTILE of our own (P4gDepthTarget.hz_off): draws keep it right. After anything else that wrote the depth (HZ_GEN is not
// CONTENT_GEN) it says "any depth" again, after a clear exactly the clear value. DEPTH: the bits of that value, NULL: any.
static uint64_t g_hz_n, g_hz_clr;
static uint32_t HzWord(const uint32_t* depth, uint32_t bpe) {
	if (!depth) return P4G_HZ_FULL;
	float f = (float)(*depth & 0xFFFF) / 65535.0f;
	if (bpe == 4) memcpy(&f, depth, 4);
	if (f >= 0.0f && f <= 1.0f) return 0xFu | (uint32_t)(f * 16383.0f) << 4 | (uint32_t)ceilf(f * 16383.0f) << 18;
	return P4G_HZ_FULL;
}
static void HzCpu(NTarget* t, uint32_t word) { // the batch is empty, or the target new
	uint32_t* const p = (uint32_t*)(t->bo.cpu + t->hz_off);
	const size_t    n = (size_t)(t->size - t->hz_off) / 4;
	for (size_t i = 0; i < n; i++) p[i] = word;
	FlushCpu(p, n * 4);
}
static int HzFill(NTarget* t, uint32_t word, bool* queued, char* err, size_t errlen) {
	*queued = ClearQueue(t, t->hz_off, t->size - t->hz_off, (const uint8_t*)&word, 4, false);
	if (*queued) return 0;
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	HzCpu(t, word);
	return 0;
}
static void HzMetaOut(void);
static uint64_t g_hzclr_n;
// A large depth picture is cleared only where something was drawn since the last clear: the HTILE knows (blit/hzclear.comp).
// Only for clear values the 14 bits of its words hold exactly.
static bool HzClear(NTarget* t, uint32_t depth, uint64_t bytes) {
	static const CsProg pr = {kHzclearCode, sizeof(kHzclearCode) / 4, {HZCLEAR_RSRC1, HZCLEAR_RSRC2, HZCLEAR_RSRC3}, "hzclear"};
	static int on = -1; // BCPS_NATIVE_HZ_CLEAR=0: every byte, each time
	if (on < 0) on = !(getenv("BCPS_NATIVE_HZ_CLEAR") && *getenv("BCPS_NATIVE_HZ_CLEAR") == '0');
	uint32_t   bw, bh;
	const bool b2 = t->bpe == 2;
	if (!on || (bcps_native_live() & 0x40000) || t->hz_gen != t->content_gen || g_prep_slot < 0 || g_pb.pending || t->samples != 1 || t->sw_mode != 24 || (t->bpe != 4 && !b2) ||
	    bytes < 16u << 20 || (depth && (b2 ? depth & 0xFFFF : depth) != (b2 ? 0xFFFFu : 0x3F800000u)) || !SwizzleBlockDims(24, t->bpe, &bw, &bh))
		return false;
	const uint32_t nx = (t->width + bw - 1) / bw, ny = (t->height + bh - 1) / bh;
	if ((uint64_t)nx * ny * 65536 != bytes || bw * bh / 64 % 64 || BlitNoRoom() || g.batch.ntgt > BATCH_TGT_MAX - 24) return false;
	uint32_t       tab[40] = {0};
	const uint32_t par[6] = {bw / 8, bh / 8, nx, (t->width + 1023) >> 10, HzWord(&depth, t->bpe), b2 ? (depth & 0xFFFF) * 0x10001u : depth};
	const uint32_t wh[1][2] = {{nx * 8, ny * 8}};
	RawBufferDesc(t->bo.va + t->hz_off, t->size - t->hz_off, tab);
	RawBufferDesc(t->bo.va, bytes, tab + 8);
	tab[16] = 128, tab[18] = sizeof(par);
	memcpy(tab + 32, par, sizeof(par));
	HzMetaOut();
	if (CsQueue(&pr, tab, sizeof(tab), sizeof(tab), 64, wh, 1) <= 0) return false;
	BlitNoteTarget(t);
	t->r_epoch = t->w_epoch = g_epoch;
	g_hzclr_n++;
	return true;
}
// What a new target begins with lies in the game's memory, and the CPU reads it from there (LoadGuestTarget). If queued work
// still writes those bytes (engines fill a surface by a dispatch and draw into it right after), the GPU brings PLANES in, in
// order; where it cannot, the queue is waited for. 0: the CPU may read, 1: they are on their way, -1: error.
static int TargetBorn(NTarget* t, uint8_t planes, char* err, size_t errlen) {
	if (!planes || !t->guest_va) return 0;
	const bool main = (planes & NEWER_MAIN) && BatchOverlapsPending(t->guest_va, TargetMemSize(t));
	const bool st = (planes & NEWER_STENCIL) && t->stencil_va && BatchOverlapsPending(t->stencil_va, t->have_st_tl && t->st_tl.size ? t->st_tl.size : (uint64_t)t->width * t->height);
	if (!main && !st) return 0;
	TileItem it;
	if (g_prep_slot >= 0 && (!(planes & NEWER_STENCIL) || TargetStencilTile(t, &it))) {
		t->guest_newer = planes;
		if (TargetSyncIn(t)) {
			g_born_gpu++;
			return 1;
		}
	}
	g_born_wait++;
	return FlushBatch(err, errlen) ? -1 : 0;
}
static int PrepareTargetsFull(const BcpsNativeDraw* d, NTarget** used, int* nused, char* err, size_t errlen) {
	const P4gTargets* T = d->targets;
	if (!T) {
		SetErr(err, errlen, "no targets");
		return -1;
	}
	*nused = 0;
	bool used_col[8] = {false};
	for (int i = 0; i < T->ncolour; i++) {
		const P4gColourTarget* c = &T->colour[i];
		if (c->mrt > 7 || used_col[c->mrt]) {
			SetErr(err, errlen, "bad MRT %u", c->mrt);
			return -1;
		}
		if (!c->size || !c->va) {
			SetErr(err, errlen, "MRT%d target without VA/size", c->mrt);
			return -1;
		}
		const size_t hlen = c->hexclear ? strlen(c->hexclear) : 0;
		uint32_t     bpe  = c->bpe;
		if (d->live_targets) {
			if (!bpe || bpe > 16) {
				SetErr(err, errlen, "MRT%d bad bytes per texel %u", c->mrt, bpe);
				return -1;
			}
		} else {
			if (!c->hexclear || hlen == 0 || hlen % 2 || hlen > 32) {
				SetErr(err, errlen, "MRT%d bad clear colour", c->mrt);
				return -1;
			}
			bpe = (uint32_t)(hlen / 2);
		}
		bool clear = !d->live_targets || d->colour_clear[c->mrt] != 0;
		uint8_t    clr[16] = {0};
		if (c->size < bpe) {
			SetErr(err, errlen, "MRT%d target smaller than a texel", c->mrt);
			return -1;
		}
		bool     created = false;
		const double ptg0 = NowUs();
		NTarget* t       = TargetGet(c->va, c->size, &created, err, errlen);
		g_p_pt_get_us += (uint64_t)(NowUs() - ptg0);
		g_p_pt_get_n++;
		if (!t) return -1;
		bool sim_init = false;
		if (created && LiveSim()) {
			// New simulated live target: start from the offline reference clear value, then accumulate draws.
			clear = true;
			sim_init = true;
		}
		if (clear) {
			if (d->live_targets && !sim_init) {
				const uint32_t w0 = d->colour_clear_word0[c->mrt], w1 = d->colour_clear_word1[c->mrt];
				for (uint32_t k = 0; k < bpe && k < 16; k++)
					clr[k] = k < 4 ? (uint8_t)(w0 >> (8 * k)) : k < 8 ? (uint8_t)(w1 >> (8 * (k - 4))) : 0;
			} else if (ParseHex(c->hexclear, clr, bpe, err, errlen)) {
				return -1;
			}
		}
		t->size = c->size;
		t->samples = c->samples ? c->samples : 1;
		t->content_size = (uint64_t)c->width * c->height * bpe * t->samples;
		if (t->guest_va != c->guest_va) t->guest_va = c->guest_va, g_tgt_va_gen++;
		t->width = c->width;
		t->height = c->height;
		t->bpe = bpe;
		t->sw_mode = c->sw_mode;
		t->kind = 0;
		const bool lin = t->have_ps4_tl && t->ps4_tl.array <= 1;
		t->have_ps4_tl = d->colour_ps4_tl_valid[c->mrt] && t->samples == 1;
		if (t->have_ps4_tl) t->ps4_tl = d->colour_ps4_tl[c->mrt];
		if (lin != (t->have_ps4_tl && t->ps4_tl.array <= 1)) g_lin_gen++;
		TargetMoved(t);
		if (created && g.env_trace)
			fprintf(stderr, "NATIVE-TARGET kind=0 guest=%#llx va=%#llx %ux%u bpe=%u sw_mode=%u size=%llu\n",
			        (unsigned long long)t->guest_va, (unsigned long long)t->bo.va, t->width, t->height, t->bpe,
			        t->sw_mode, (unsigned long long)t->size);
		if (clear && !created && d->live_targets && g_prep_slot >= 0 && ClearQueue(t, 0, c->size, clr, bpe, false)) clear = false;
		if (clear && BatchOverlapsPending(t->guest_va, TargetGuestSize(t)) && FlushBatch(err, errlen)) return -1;
		if (clear) {
			const double ptc0 = NowUs();
			const bool nt_clear = FillTargetNT(t->bo.cpu, c->size, clr, bpe);
			if (!nt_clear) FillTargetBytes(t->bo.cpu, c->size, clr, bpe);
			if (t->bo.size > c->size) {
				memset(t->bo.cpu + c->size, 0, t->bo.size - c->size);
				if (nt_clear) FlushCpu(t->bo.cpu + c->size, t->bo.size - c->size);
			}
			if (!nt_clear) FlushCpu(t->bo.cpu, t->bo.size);
			// Offline/simulated creation fills the CPU mapping immediately; live GPU clears are applied by the
			// IB and invalidated after the submission completes.
			if (!d->live_targets || sim_init) {
				t->content_gen = ++g.content_gen;
				CacheDropViewsRange(t->guest_va, TargetGuestSize(t));
			}
			g_p_pt_cc_us += (uint64_t)(NowUs() - ptc0);
			g_p_pt_cc_n++;
		} else if (created && d->live_targets && !sim_init) {
			// If a compute shadow holds deferred writes for this surface, put them in guest memory first so the
			// new target BO starts from the authoritative content shadPS4's Vulkan image would load.
			CpFlushOverlapForRead(c->guest_va, t->content_size, NULL, NULL);
			const uint64_t guest_bytes = t->content_size && t->content_size <= c->size ? t->content_size : c->size;
			const int born = TargetBorn(t, NEWER_MAIN, err, errlen);
			if (born < 0 || (!born && LoadGuestTarget(d, &t->bo, 0, t->bo.size, c->guest_va, guest_bytes, bpe, 0, 1, c->mrt, 0, bpe,
			                                          c->width, c->height, false, err, errlen)))
				return -1;
		}
		static int newtgt = -1;
		if (newtgt < 0) newtgt = getenv("BCPS_NATIVE_TRACE_NEWTGT") != NULL;
		if (newtgt && (created || clear) && c->width <= 1024 && c->size <= (4u << 20)) {
			uint32_t gw[4] = {0}, bw[4] = {0};
			if (CanRead(d, c->guest_va, 16)) memcpy(gw, (const void*)(uintptr_t)c->guest_va, 16);
			memcpy(bw, t->bo.cpu, 16);
			const uint8_t* gb = (const uint8_t*)(uintptr_t)c->guest_va;
			fprintf(stderr, "NATIVE-NEWTGT frame=%llu %#llx %ux%u bpe=%u created=%d clear=%d word=%08x guest=%08x uniform=%d first=%08x vs=%llx ps=%llx\n",
			        (unsigned long long)g.diag_frame, (unsigned long long)c->guest_va, c->width, c->height, bpe, created,
			        clear, d->colour_clear_word0[c->mrt], gw[0],
			        CanRead(d, c->guest_va, t->content_size) && bpe <= 16 ? (int)UniformPattern(gb, t->content_size, bpe) : -1,
			        bw[0], (unsigned long long)d->vs_hash, (unsigned long long)d->ps_hash);
		}
		used_col[c->mrt] = true;
		AddUsed(used, nused, t);
	}
	if (T->have_depth) {
		const P4gDepthTarget* dp = &T->depth;
		if ((dp->nfields != 3 && dp->nfields != 5) || !dp->va || !dp->size ||
		    (dp->bpe != 2 && dp->bpe != 4)) {
			SetErr(err, errlen, "bad depth target");
			return -1;
		}
		const uint64_t dsz = P4G_DEPTH_BYTES(dp); // without our HTILE
		if (dp->nfields == 5 && (dp->stencil_offset >= dsz)) {
			SetErr(err, errlen, "stencil plane outside the depth target");
			return -1;
		}
		bool     created = false;
		const double ptg0 = NowUs();
		NTarget* t       = TargetGet(dp->va, dp->size, &created, err, errlen);
		g_p_pt_get_us += (uint64_t)(NowUs() - ptg0);
		g_p_pt_get_n++;
		if (!t) return -1;
		bool     depth_clear = true, stencil_clear = true;
		uint32_t dfill       = dp->clear;
		uint32_t scall       = dp->stencil_clear;
		if (d->live_targets) {
			depth_clear   = d->depth_clear != 0;
			stencil_clear = d->stencil_clear != 0;
			const uint32_t bits = d->depth_clear_bits;
			dfill               = dp->bpe == 4 ? bits : DepthFill16(bits);
			scall               = d->stencil_clear_value & 0xFF;
			if (created && LiveSim()) {
				depth_clear   = true;
				stencil_clear = true;
				dfill         = dp->clear;
				scall         = dp->stencil_clear;
			}
		}
		t->size = dp->size;
		t->samples = dp->samples ? dp->samples : 1;
		t->content_size = dp->nfields == 5 ? (uint64_t)dp->stencil_offset + (uint64_t)dp->width * dp->height * t->samples
		                                   : (uint64_t)dp->width * dp->height * dp->bpe * t->samples;
		if (t->guest_va != dp->guest_va) t->guest_va = dp->guest_va, g_tgt_va_gen++;
		t->width = dp->width;
		t->height = dp->height;
		t->bpe = dp->bpe;
		t->sw_mode = dp->sw_mode;
		t->kind = 1;
		t->have_ps4_tl = d->depth_ps4_tl_valid && t->samples == 1;
		if (t->have_ps4_tl) t->ps4_tl = d->depth_ps4_tl;
		t->depth_stencil = dp->nfields == 5;
		t->stencil_va = t->depth_stencil ? dp->stencil_guest_va : 0;
		t->stencil_off = dp->stencil_offset, t->stencil_sw = dp->stencil_sw_mode;
		const uint64_t hva = t->samples == 1 ? dp->htile_va : 0;
		if (hva != t->htile_va) t->htile_gen = 0;
		t->htile_va = hva, t->htile_flags = dp->htile_flags;
		if (t->htile_va) g_htile_any = true;
		t->have_st_tl = t->depth_stencil && d->stencil_ps4_tl_valid && t->samples == 1;
		if (t->have_st_tl) t->st_tl = d->stencil_ps4_tl;
		TargetMoved(t);
		if (created && g.env_trace)
			fprintf(stderr, "NATIVE-TARGET kind=1 guest=%#llx va=%#llx %ux%u bpe=%u sw_mode=%u size=%llu\n",
			        (unsigned long long)t->guest_va, (unsigned long long)t->bo.va, t->width, t->height, t->bpe,
			        t->sw_mode, (unsigned long long)t->size);
		if (t->guest_newer && !created && d->live_targets) {
			t->guest_newer &= (uint8_t)~((depth_clear ? NEWER_MAIN : 0) | (stencil_clear ? NEWER_STENCIL : 0));
			if (t->guest_newer) TargetSyncIn(t);
		}
		if (t->hz_off != dp->hz_off) t->hz_off = dp->hz_off, t->hz_gen = 0;
		if (t->hz_off) g_hz_any = true;
		const uint32_t hzw = HzWord(depth_clear ? &dfill : NULL, dp->bpe);
		bool           hzq = false;
		uint8_t dclr[4];
		memcpy(dclr, &dfill, 4);
		const uint64_t depth_end = dp->nfields == 5 ? dp->stencil_offset : dsz;
		const uint64_t depth_guest = (uint64_t)dp->width * dp->height * dp->bpe * t->samples;
		const uint64_t stencil_guest = (uint64_t)dp->width * dp->height * t->samples;
		if (depth_end > dsz || depth_guest > depth_end) {
			SetErr(err, errlen, "bad depth target geometry");
			return -1;
		}
		const bool hzc = t->hz_off && d->live_targets && !created && depth_clear && HzClear(t, dfill, depth_end);
		if (t->hz_off && d->live_targets && !created && (depth_clear || t->hz_gen != t->content_gen)) {
			if (HzFill(t, hzw, &hzq, err, errlen)) return -1;
			t->hz_gen = t->content_gen, t->hz_loose = hzw == P4G_HZ_FULL, g_hz_n++, g_hz_clr += depth_clear;
		}
		if (!d->live_targets) {
			FillTargetBytes(t->bo.cpu, dsz, dclr, dp->bpe);
			if (t->bo.size > dsz && !t->hz_off) memset(t->bo.cpu + dsz, 0, t->bo.size - dsz);
			if (dp->nfields == 5)
				memset(t->bo.cpu + dp->stencil_offset, (int)(scall & 0xFF), dsz - dp->stencil_offset);
			FlushCpu(t->bo.cpu, t->bo.size);
			t->content_gen = ++g.content_gen;
			CacheDropViewsRange(t->guest_va, TargetGuestSize(t));
		} else if (created) {
			// First use of a live target: each plane independently follows shadPS4's load/clear choice for
			// this draw. Depth and stencil are separate planes at distinct guest bases; loading preserves
			// each plane's own native offset.
			CpFlushOverlapForRead(dp->guest_va, depth_end, NULL, NULL);
			const int born = TargetBorn(t, (depth_clear ? 0 : NEWER_MAIN) | (dp->nfields == 5 && !stencil_clear ? NEWER_STENCIL : 0), err, errlen);
			if (born < 0) return -1;
			if (depth_clear) {
				FillTargetBytes(t->bo.cpu, depth_end, dclr, dp->bpe);
			} else if (!born && LoadGuestTarget(d, &t->bo, 0, depth_end, dp->guest_va, depth_guest, dp->bpe, 1,
			                           dp->nfields == 5 ? 2 : 0, 0, 0, dp->bpe, dp->width, dp->height, false, err,
			                           errlen)) {
				return -1;
			}
			if (dp->nfields == 5) {
				const uint64_t soff = dp->stencil_offset, sbytes = dsz - soff;
				if (stencil_guest > sbytes) {
					SetErr(err, errlen, "stencil plane geometry exceeds the target allocation");
					return -1;
				}
				if (stencil_clear) {
					memset(t->bo.cpu + soff, (int)(scall & 0xFF), (size_t)sbytes);
				} else if (!born) {
					if (!dp->stencil_guest_va) {
						SetErr(err, errlen, "live depth+stencil target without a stencil base");
						return -1;
					}
					if (LoadGuestTarget(d, &t->bo, soff, sbytes, dp->stencil_guest_va, stencil_guest, 1, 1, 2,
					                    0, 1, dp->bpe, dp->width, dp->height, false, err, errlen)) {
						return -1;
					}
				}
			}
			if (t->bo.size > dsz && !t->hz_off) memset(t->bo.cpu + dsz, 0, t->bo.size - dsz);
			FlushCpu(t->bo.cpu, t->bo.size);
		} else if (depth_clear || stencil_clear) {
			const double ptd0 = NowUs();
			const uint8_t s8 = (uint8_t)scall;
			if (depth_clear && (hzc || ClearQueue(t, 0, depth_end, dclr, dp->bpe, hzq))) depth_clear = false;
			if (dp->nfields == 5 && stencil_clear &&
			    ClearQueue(t, dp->stencil_offset, dsz - dp->stencil_offset, &s8, 1, hzq))
				stencil_clear = false;
			if (!depth_clear && (!stencil_clear || dp->nfields != 5)) goto depth_done;
			if (BatchOverlapsPending(t->guest_va, TargetGuestSize(t)) && FlushBatch(err, errlen)) return -1;
			bool nt_depth = false;
			if (depth_clear) {
				nt_depth = FillTargetNT(t->bo.cpu, depth_end, dclr, dp->bpe);
				if (!nt_depth) FillTargetBytes(t->bo.cpu, depth_end, dclr, dp->bpe);
			}
			if (dp->nfields == 5 && stencil_clear)
				memset(t->bo.cpu + dp->stencil_offset, (int)(scall & 0xFF), dsz - dp->stencil_offset);
			if (t->bo.size > dsz && !t->hz_off) memset(t->bo.cpu + dsz, 0, t->bo.size - dsz);
			if (nt_depth) {
				if (dp->nfields == 5 && stencil_clear)
					FlushCpu(t->bo.cpu + dp->stencil_offset, dsz - dp->stencil_offset);
				if (t->bo.size > dsz) FlushCpu(t->bo.cpu + dsz, t->bo.size - dsz);
			} else {
				FlushCpu(t->bo.cpu, t->bo.size);
			}
			g_p_pt_dc_us += (uint64_t)(NowUs() - ptd0);
			g_p_pt_dc_n++;
		depth_done:;
		}
		{
			const char* tt = g.env_trace_target;
			if (tt && *tt) {
				char gb[32];
				snprintf(gb, sizeof(gb), "%llx", (unsigned long long)dp->guest_va);
				if (strncmp(gb, tt, strlen(tt)) == 0) {
					uint32_t w0 = t->bo.cpu ? *(const uint32_t*)t->bo.cpu : 0;
					uint32_t wlast = t->bo.cpu && depth_end >= 4 ? *(const uint32_t*)(t->bo.cpu + depth_end - 4) : 0;
					fprintf(stderr,
					        "NATIVE-TARGET-DEPTH guest=%#llx va=%#llx created=%d dclear=%d sclr=%d dfill=%08x bpe=%u "
					        "size=%llu end=%llu w0=%08x wlast=%08x\n",
					        (unsigned long long)dp->guest_va, (unsigned long long)t->bo.va, created, depth_clear,
					        stencil_clear, dfill, dp->bpe, (unsigned long long)t->bo.size,
					        (unsigned long long)depth_end, w0, wlast);
				}
			}
		}
		if (t->hz_off && (created || !d->live_targets)) HzCpu(t, hzw), t->hz_gen = t->content_gen, t->hz_loose = hzw == P4G_HZ_FULL;
		AddUsed(used, nused, t);
	}
	if (T->have_linear) {
		if (!T->linear_w || !T->linear_h || (T->linear_bpe != 2 && T->linear_bpe != 4)) {
			SetErr(err, errlen, "bad linear target %ux%u bpp %u", T->linear_w, T->linear_h, T->linear_bpe);
			return -1;
		}
		const uint64_t bytes = (uint64_t)T->linear_w * T->linear_h * T->linear_bpe;
		if (bytes < T->linear_w || bytes / T->linear_h != (uint64_t)T->linear_w * T->linear_bpe) {
			SetErr(err, errlen, "linear target size overflow");
			return -1;
		}
		bool    clear = !d->live_targets || d->colour_clear[0] != 0;
		uint8_t clr[4] = {0x10, 0x20, 0x40, 0xff};
		bool     created = false;
		const double ptg0 = NowUs();
		NTarget* t       = TargetGet(T->linear_va, bytes, &created, err, errlen);
		g_p_pt_get_us += (uint64_t)(NowUs() - ptg0);
		g_p_pt_get_n++;
		if (!t) return -1;
		if (created && LiveSim()) {
			clear = true;
		}
		if (d->live_targets && clear && !created) {
			const uint32_t w0 = d->colour_clear_word0[0];
			clr[0] = (uint8_t)(w0);
			clr[1] = (uint8_t)(w0 >> 8);
			clr[2] = (uint8_t)(w0 >> 16);
			clr[3] = (uint8_t)(w0 >> 24);
		}
		t->size = bytes;
		t->content_size = bytes;
		if (t->guest_va != T->linear_guest_va) t->guest_va = T->linear_guest_va, g_tgt_va_gen++;
		t->width = T->linear_w;
		t->height = T->linear_h;
		t->bpe = T->linear_bpe;
		t->samples = 1;
		t->sw_mode = 0;
		t->kind = 2;
		TargetMoved(t);
		if (created && g.env_trace)
			fprintf(stderr, "NATIVE-TARGET kind=2 guest=%#llx va=%#llx %ux%u bpe=%u sw_mode=%u size=%llu\n",
			        (unsigned long long)t->guest_va, (unsigned long long)t->bo.va, t->width, t->height, t->bpe,
			        t->sw_mode, (unsigned long long)t->size);
		if (clear && BatchOverlapsPending(t->guest_va, TargetGuestSize(t)) && FlushBatch(err, errlen)) return -1;
		if (clear) {
			const double ptl0 = NowUs();
			if (d->live_targets) {
				FillTargetBytes(t->bo.cpu, bytes, clr, T->linear_bpe);
			} else {
				for (uint64_t off = 0; off + 4 <= bytes; off += 4) memcpy(t->bo.cpu + off, clr, 4);
			}
			if (t->bo.size > bytes) memset(t->bo.cpu + bytes, 0, t->bo.size - bytes);
			FlushCpu(t->bo.cpu, t->bo.size);
			if (!d->live_targets) {
				t->content_gen = ++g.content_gen;
				CacheDropViewsRange(t->guest_va, TargetGuestSize(t));
			}
			g_p_pt_lc_us += (uint64_t)(NowUs() - ptl0);
			g_p_pt_lc_n++;
		} else if (created && d->live_targets) {
			CpFlushOverlapForRead(T->linear_guest_va, bytes, NULL, NULL);
			if (TargetBorn(t, NEWER_MAIN, err, errlen) < 0) return -1; // (kind 2: no layout of the game's, it is waited for)
			if (LoadGuestTarget(d, &t->bo, 0, t->bo.size, T->linear_guest_va, bytes, T->linear_bpe, 2, -1,
			                    0, 0, T->linear_bpe, T->linear_w, T->linear_h, true, err, errlen)) {
				return -1;
			}
		}
		(void)created;
		AddUsed(used, nused, t);
	}
	return 0;
}

static bool PartRoom(char* err, size_t errlen, int* rc);
#include "bcps_hx.inc"
static int PartDrawIb(const BcpsNativeDraw* d, uint32_t* out, size_t max, char* err, size_t errlen);
static int DrawImpl(const BcpsNativeDraw* d, char* err, size_t errlen);
// BCPS_NATIVE_GPU_EXP=1 (diagnostic): what limits the draws into many targets. Every 30 frames another change to them, the
// frame times say what it was worth (NATIVE-FRAMETIME exp=): 0 none, 1 nothing rasterised, 2 no colour written, 3 no
// binning, 4 not drawn at all, 5 depth-only draws not drawn.
static int g_exp = -1;
static uint32_t ExpReg(const uint32_t* ib, size_t n, uint32_t reg, uint32_t none) {
	for (size_t i = 0; i < n;) {
		if (ib[i] >> 30 != 3) { i++; continue; }
		const uint32_t len = ib[i] >> 16 & 0x3fff;
		if ((ib[i] >> 8 & 0xff) == 0x69 && reg >= (ib[i + 1] & 0xffff) && reg < (ib[i + 1] & 0xffff) + len) none = ib[i + 2 + reg - (ib[i + 1] & 0xffff)];
		i += len + 2;
	}
	return none;
}
static size_t ExpDraw(const BcpsNativeDraw* d, const uint32_t* in, size_t n, uint32_t* out, int m) {
	size_t at = 0, k = 0, last = n;
	for (size_t i = 0; i < n;) {
		if (in[i] >> 30 != 3) { i++; continue; }
		const uint32_t op = in[i] >> 8 & 0xff;
		if (op == 0x2D || op == 0x27 || op == 0x24 || op == 0x25) at = i, last = i + (in[i] >> 16 & 0x3fff) + 2;
		i += (in[i] >> 16 & 0x3fff) + 2;
	}
	if (!at) return 0;
	memcpy(out, in, at * 4), k = at;
#define SETREG(r, v) (out[k++] = 3u << 30 | 1u << 16 | 0x69u << 8, out[k++] = (r), out[k++] = (v))
	if (m == 1) SETREG(0x90, 0x80000000u), SETREG(0x91, 1u | 1u << 16);
	if (m == 2) SETREG(0x8E, 0);
	if (m == 3) SETREG(0x311, 3u | 1u << 18);
	memcpy(out + k, in + at, (last - at) * 4);
	if (m >= 4) out[k] = (out[k] & 0xffff0000u) | 0x10u << 8;
	k += last - at;
	if (m == 1) SETREG(0x90, ExpReg(d->ib, d->nib, 0x90, 0x80000000u)), SETREG(0x91, ExpReg(d->ib, d->nib, 0x91, 16384u | 16384u << 16));
	if (m == 2) SETREG(0x8E, ExpReg(d->ib, d->nib, 0x8E, 0xffffffffu));
	if (m == 3) SETREG(0x311, 0x19FC01B0);
#undef SETREG
	memcpy(out + k, in + last, (n - last) * 4), k += n - last;
	while (k % 8) out[k++] = 0xFFFF1000u;
	return k;
}
// BCPS_NATIVE_LIST=DIR: when the file DIR/list appears, one frame's draws and dispatches with their pictures (and a sum of the
// bytes the game's memory holds for them) are written to the log; the file goes.
static bool ListOn(void) {
	static const char* dir;
	static uint64_t    seen = ~0ull;
	static bool        on;
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (!*dir) return false;
	if (seen != g_frame_no) {
		char path[256];
		snprintf(path, sizeof(path), "%s/list", dir);
		seen = g_frame_no, on = !unlink(path);
		if (on) g_list_frame = g_frame_no, fprintf(stderr, "LIST frame %llu\n", (unsigned long long)g_frame_no);
	}
	return on;
}
// The file DIR/at (DIR as in BCPS_NATIVE_LIST) holds a pixel shader's hash: all targets are saved before and after the
// first draw with it in the next frame (needs BCPS_NATIVE_DUMP).
static bool DumpAt(uint32_t hash) {
	static const char* dir;
	static uint64_t    seen = ~0ull;
	static uint32_t    want;
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (!*dir) return false;
	if (seen != g_frame_no) {
		seen = g_frame_no;
		char path[256];
		snprintf(path, sizeof(path), "%s/at", dir);
		FILE* f = fopen(path, "r");
		if (f) {
			if (fscanf(f, "%x", &want) != 1) want = 0;
			fclose(f), unlink(path);
		}
	}
	if (!want || hash != want) return false;
	want = 0;
	return true;
}
// A megabyte the GPU has mapped from end to end and in which no dispatch's result is newer than the game's memory: nothing is to be asked for
// the ranges in it. BCPS_NATIVE_BLOCK_OK=0: range by range.
static uint64_t g_blk_n[4]; // asked, results of dispatches in it, not all of it mapped, looked at
static bool BlockOk(uint32_t mb) {
	static struct { uint32_t mb, gone; uint64_t cdirty; uint32_t why; } ok[1024];
	__typeof__(ok[0])* const e = &ok[mb & 1023];
	const uint32_t gone = __atomic_load_n(&g_vm_gone, __ATOMIC_RELAXED);
	g_blk_n[0]++;
	if (e->mb != mb + 1 || e->gone != gone || e->cdirty != g_cp_dirty_gen) {
		CpEnsureDirtyIndex();
		e->why = g.cp_enabled && g_cp_dirty_n && CpDirtyAnyOverlap((uint64_t)mb << 20, 1ull << 20) ? 1 : VmPrefix((uint64_t)mb << 20, 1ull << 20) < 1ull << 20 ? 2 : 0;
		e->mb = mb + 1, e->gone = gone, e->cdirty = g_cp_dirty_gen;
		g_blk_n[3]++;
	}
	if (e->why) g_blk_n[e->why]++;
	return !e->why;
}
static void NpFrame(void) {
	static int      on = -1, n;
	static uint64_t t0, d0;
	static double   u0;
	if (on < 0) on = getenv("BCPS_NATIVE_NPROF") && *getenv("BCPS_NATIVE_NPROF") == '1';
	if (!on) return;
#if defined(__x86_64__)
	const uint64_t t = __rdtsc();
	if (g_np && ++n < 120) return;
	const uint64_t nd = g_npn[1];
	if (g_np && nd) {
		static const char* const nm[] = {"idle", "slot", "patch", "checks", "targets", "active", "memo", "register", "dirty", "images", "samplers", "maps", "spare", "table",
		                                 "barrier", "ib", "bos", "note", "end", "DISPATCH", "after", "labels", "GPUWAIT"};
		const double ns = (NowUs() - u0) * 1e3 / (double)(t - t0);
		char         x[1024];
		int          k = 0;
		for (int i = 0; i < (int)(sizeof(nm) / sizeof(nm[0])); i++)
			if (g_npv[i]) k += snprintf(x + k, sizeof(x) - (size_t)k, " %s %.0f/%.2f", nm[i], (double)g_npv[i] * ns / (double)nd, (double)g_npv[i] * ns / n / 1e6);
		fprintf(stderr, "NATIVE-NPROF %.0f draws, %.2f ms per frame; ns per draw / ms per frame:%s\n", (double)nd / n, (double)(t - t0) * ns / n / 1e6, x);
		static uint64_t was[20];
		fprintf(stderr, "NATIVE-NPROF-TAB so far: %llu lists of pictures asked for, %llu gone through, %llu pictures in them, %llu of these the long way, %llu written\n", (unsigned long long)g_tab_n, (unsigned long long)g_tab_made, (unsigned long long)g_tab_pics, (unsigned long long)g_tab_long, (unsigned long long)g_tab_put);
		const uint64_t  now[] = {g_short_n, g_short_cont, g_short_miss, g_mfast_miss, g_tmemo_miss, g_tgt_gen, g_tgt_va_gen, g_short_no[0], g_short_no[1], g_short_no[2], g_short_no[3], g_short_no[4], g_short_no[5], g_short_no[6], g_short_no[7], g_short_w};
		k = 0;
		for (size_t i = 0; i < sizeof(now) / 8; i++) k += snprintf(x + k, sizeof(x) - (size_t)k, "%s%.1f", i == 7 ? "; the long way: " : i ? " " : "", (double)(now[i] - was[i]) / n), was[i] = now[i];
		fprintf(stderr, "NATIVE-SHORT a frame: draws, right behind the same, pictures looked up, memory looked up, targets looked up, sets of targets, addresses of targets: %s\n", x);
		fprintf(stderr, "NATIVE-MEMO-OK a frame: %.0f pictures, %.0f known at once, asked again %.1f; the state changed by targets %.0f, compute %.0f %.0f, frame %.0f, the batch's targets %.0f, the cache %.0f, the batch %.0f, one value all over %.0f\n", (double)g_iok_asked / n, (double)g_iok_n / n,
		        (double)g_iok_again / n, (double)g_iok_why[0] / n, (double)g_iok_why[1] / n, (double)g_iok_why[2] / n, (double)g_iok_why[3] / n, (double)g_iok_why[4] / n, (double)g_iok_why[5] / n, (double)g_iok_why[6] / n, (double)g_iok_why[7] / n);
		fprintf(stderr, "NATIVE-BLOCKS a frame: %.0f megabytes asked for, %.0f with a dispatch's result, %.0f not all mapped, %.0f looked at\n", (double)g_blk_n[0] / n, (double)g_blk_n[1] / n, (double)g_blk_n[2] / n, (double)g_blk_n[3] / n);
		memset(g_blk_n, 0, sizeof(g_blk_n));
		g_iok_asked = g_iok_n = g_iok_again = 0, memset(g_iok_why, 0, sizeof(g_iok_why));
	}
	memset(g_npv, 0, sizeof(g_npv)), memset(g_npn, 0, sizeof(g_npn));
	NpImages(on, n);
	g_np = 1, n = 0, t0 = g_npt = __rdtsc(), u0 = NowUs();
	(void)d0;
#endif
}
uint32_t bcps_hx_scene_at[64];
uint32_t bcps_live_bits; // as last seen, for other threads
uint32_t bcps_native_live(void) {
	static const char* dir;
	static uint64_t    seen = ~0ull;
	static uint32_t    off;
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (!*dir || seen == g_frame_no) return off;
	seen = g_frame_no;
	char path[256];
	snprintf(path, sizeof(path), "%s/off", dir);
	uint32_t v = 0;
	FILE*    f = fopen(path, "r");
	if (f) {
		if (fscanf(f, "%x", &v) != 1) v = 0;
		fclose(f);
	}
	if (v != off) fprintf(stderr, "NATIVE-LIVE frame %llu: off %#x\n", (unsigned long long)g_frame_no, v);
	__atomic_store_n(&bcps_live_bits, v, __ATOMIC_RELAXED);
	return off = v;
}
static bool ListNoZ(uint32_t hash, int skip) { // skip: DIR/skip, whose draws leave nothing behind
	static const char* dir;
	static uint64_t    seen_[2] = {~0ull, ~0ull};
	static uint32_t    want_[2][16];
	static int         n_[2];
#define seen seen_[skip]
#define want want_[skip]
#define n n_[skip]
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (!*dir) return false;
	if (seen != g_frame_no) {
		seen = g_frame_no, n = 0;
		char path[256];
		snprintf(path, sizeof(path), "%s/%s", dir, skip ? "skip" : "noz");
		FILE* f = fopen(path, "r");
		while (f && n < 16 && fscanf(f, "%x", &want[n]) == 1) n++;
		if (f) fclose(f);
	}
	for (int i = 0; i < n; i++)
		if (want[i] == hash) return true;
	return false;
#undef seen
#undef want
#undef n
}
static void ListImage(const char* what, const BcpsNativeImage* img, P4gReadable readable, void* user) {
	const GcnTiling* tl = &img->tiling;
	const uint32_t*  t = img->sharp;
	uint64_t         sum = 0;
	if (readable && tl->size && tl->size < 1ull << 30 && readable(user, img->base, tl->size)) sum = MemoSig((const uint8_t*)(uintptr_t)img->base, tl->size);
	fprintf(stderr, "LIST %s slot=%d %#llx+%#llx type=%u %ux%ux%u layers=%u levels=%u bits=%u tile=%u arr=%u fmt=%u/%u sum=%016llx\n", what, img->slot, (unsigned long long)img->base, (unsigned long long)tl->size,
	        t[3] >> 28, tl->width, tl->height, tl->depth, tl->layers, tl->levels, tl->bits, tl->tile, tl->array, t[1] >> 20 & 63, t[1] >> 26 & 15, (unsigned long long)sum);
}
static void ListMeta(const char* st, const P4gMeta* m, P4gReadable rd, void* user) { // the raw buffers a shader reads and writes
	for (int i = 0; m && i < m->nbind; i++) {
		const P4gMetaBind* b = &m->bind[i];
		if (b->type != P4G_BIND_GUEST && b->type != P4G_BIND_IMAGE && b->type != P4G_BIND_SAMPLER) fprintf(stderr, "LIST   %s buf=%u is the layer's own, kind %d\n", st, b->index, (int)b->type);
		if (b->type != P4G_BIND_GUEST || b->navail < 4) continue;
		const uint64_t va = b->words[0] | (uint64_t)(b->words[1] & 0xfff) << 32;
		fprintf(stderr, "LIST   %s buf=%u %#llx stride=%u n=%u w3=%08x nfmt=%u dfmt=%u%s", st, b->index, (unsigned long long)va, b->words[1] >> 16 & 0x3fff, b->words[2], b->words[3],
		        b->words[3] >> 12 & 7, b->words[3] >> 15 & 15, b->written ? " written" : "");
		for (int k = 0; k < 8 && rd && rd(user, va, 32); k++) fprintf(stderr, " %08x", ((const uint32_t*)(uintptr_t)va)[k]);
		fprintf(stderr, "\n");
	}
}
// DIR/peek = "ADDRESS SIZE.." (hexadecimal): what the game's memory holds there now goes to DIR/peek.bin, one piece after the other; a piece the
// game has no memory for is left out and said in the log.
static void Peek(const BcpsNativeDraw* d) {
	static uint64_t seen = ~0ull;
	const char* const dir = getenv("BCPS_NATIVE_LIST");
	if (seen == g_frame_no || !dir || !*dir || !d->readable) return;
	seen = g_frame_no;
	char path[256], out[256];
	snprintf(path, sizeof(path), "%s/peek", dir), snprintf(out, sizeof(out), "%s/peek.bin", dir);
	FILE* f = fopen(path, "r");
	if (!f) return;
	FILE* const        o = fopen(out, "w");
	unsigned long long va, size;
	while (o && fscanf(f, "%llx %llx", &va, &size) == 2) {
		const bool ok = size && size <= (256u << 20) && d->readable(d->readable_user, va, size);
		if (ok) fwrite((const void*)(uintptr_t)va, 1, size, o);
		fprintf(stderr, "NATIVE-PEEK %#llx+%#llx %s\n", va, size, ok ? "written" : "is not there");
	}
	if (o) fclose(o);
	fclose(f), unlink(path);
}
// DIR/parts = "FRAMES VS SLOT..": for so many frames every draw of vertex shader VS goes to DIR/parts.txt (constants, argument
// address, what its buffers point to), and what buffers SLOT held when the frame was over goes to DIR/parts.bin.
static void PartsNote(const BcpsNativeDraw* d) {
	static const char* dir;
	static uint64_t    seen = ~0ull;
	static uint32_t    left, vs, slot[8], nslot, order;
	static struct { uint64_t va, size; } keep[8];
	static FILE *      txt, *bin;
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (!*dir) return;
	char path[256];
	if (seen != g_frame_no && !left) {
		seen = g_frame_no;
		snprintf(path, sizeof(path), "%s/parts", dir);
		FILE* f = fopen(path, "r");
		if (!f) return;
		if (fscanf(f, "%u %x", &left, &vs) != 2) left = 0;
		for (nslot = 0; nslot < 8 && fscanf(f, "%u", &slot[nslot]) == 1;) nslot++;
		fclose(f), unlink(path);
		if (!left) return;
		snprintf(path, sizeof(path), "%s/parts.txt", dir), txt = fopen(path, "w");
		snprintf(path, sizeof(path), "%s/parts.bin", dir), bin = fopen(path, "w");
		memset(keep, 0, sizeof(keep));
	}
	if (!left || (uint32_t)d->vs_hash != vs || !txt || !bin) return;
	if (seen != g_frame_no) { // the first one of a frame: the frame before is finished, its buffers are not yet written again
		if (keep[0].va) {
			for (uint32_t i = 0; i < nslot; i++) {
				const uint64_t hd[4] = {0x5452415042434250ull, seen, keep[i].va, keep[i].size};
				fwrite(hd, 8, 4, bin);
				if (keep[i].size) fwrite((const void*)(uintptr_t)keep[i].va, 1, keep[i].size, bin);
			}
			if (!--left) { fclose(txt), fclose(bin), txt = bin = NULL; return; }
		}
		seen = g_frame_no, order = 0;
	}
	fprintf(txt, "D %llu %u op=%llu ps=%08x n=%u ind=%#llx arg=%u flat=", (unsigned long long)g_frame_no, order++, (unsigned long long)g_op_seq, (uint32_t)d->ps_hash, d->num_indices, (unsigned long long)d->indirect_va,
	        d->indirect_va ? *(const uint32_t*)(uintptr_t)d->indirect_va : 0);
	for (uint32_t k = 0; k < d->nflat[0]; k++) fprintf(txt, "%s%x", k ? "," : "", d->flat[0][k]);
	const BcpsHotRange* const hr = d->hot ? (const BcpsHotRange*)(d->hot + 1) : NULL;
	for (uint32_t i = 0; hr && i < d->hot->nrange; i++) {
		if (hr[i].slot < 0 || P4G_BIND_AT(hr[i].slot) + 16 > d->table_bytes) continue;
		uint32_t w[4];
		memcpy(w, d->table + P4G_BIND_AT(hr[i].slot), 16);
		fprintf(txt, " b%d=%#llx+%u@%#llx", hr[i].slot, (unsigned long long)hr[i].base, w[2], (unsigned long long)(w[0] | (uint64_t)(w[1] & 0xffff) << 32));
		for (uint32_t k = 0; k < nslot; k++)
			if ((int32_t)slot[k] == hr[i].slot) keep[k].va = hr[i].base, keep[k].size = w[2] < (4u << 20) && d->readable && d->readable(d->readable_user, hr[i].base, w[2]) ? w[2] : 0;
	}
	fprintf(txt, "\n");
}
int bcps_native_draw(const BcpsNativeDraw* d, char* err, size_t errlen) {
	if (ListOn()) {
		fprintf(stderr, "LIST draw vs=%08x ps=%08x n=%u", (uint32_t)d->vs_hash, (uint32_t)d->ps_hash, d->num_indices);
		for (int i = 0; d->targets && i < d->targets->ncolour; i++) fprintf(stderr, " c%d=%#llx", i, (unsigned long long)d->targets->colour[i].guest_va);
		for (int i = 0; i < 8; i++) if (d->colour_clear[i]) fprintf(stderr, " CLEAR%d=%08x:%08x", i, d->colour_clear_word0[i], d->colour_clear_word1[i]);
		if (d->depth_clear | d->stencil_clear) fprintf(stderr, " ZCLEAR=%d,%d", d->depth_clear, d->stencil_clear);
		if (d->targets && d->targets->have_depth) fprintf(stderr, " z=%#llx slice=%u %ux%u", (unsigned long long)d->targets->depth.guest_va, d->targets->depth.slice, d->targets->depth.width, d->targets->depth.height);
		for (size_t i = 0; i + 1 < d->nib;) { // CB_TARGET_MASK, CB_SHADER_MASK, SPI_SHADER_COL_FORMAT, CB_COLORi_INFO
			if (d->ib[i] == 0xffff1000u) { i++; continue; }
			const uint32_t c = d->ib[i] >> 16 & 0x3fff, lo = d->ib[i + 1] & 0xffff;
			for (uint32_t k = 0; (d->ib[i] >> 8 & 0xff) == 0x69 && k < c; k++) {
				const uint32_t r = lo + k, v = d->ib[i + 2 + k];
				if (r == 0x8e || r == 0x8f || r == 0x1c5 || r == 0x204 || r == 0x205 || (r >= 0x10f && r <= 0x114) || (r >= 0x31c && r < 0x394 && (r - 0x31c) % 15 == 0 && v) ||
				    (r >= 0x31d && r < 0x394 && (r - 0x31d) % 15 == 0 && v) || r == 0x1b3 || r == 0x1e0 || r == 0x1e1 || r == 0x201 || r == 0x202 || r == 0x203 || r == 0x292 || r == 0x2dc || r == 0x2f8 || r == 0x30e || r == 0x30f || r == 0x318 || r == 0x327 || r == 0x390 || r == 0x3b0 || r == 0x3b1 || r == 0x3b8 || r == 0x3b9 || r == 0x1d8 || r == 0x1d9 || r == 0x1d5 || r == 0x1c4) fprintf(stderr, " %x=%#x", r, v);
			}
			i += 2 + c;
		}
		fprintf(stderr, " db=%#x,%#x inst=%u ind=%#llx idx=%#llx+%#llx\n", d->depth_regs[0], d->depth_regs[1], d->num_instances, (unsigned long long)d->indirect_va, (unsigned long long)d->index_va, (unsigned long long)d->index_size);
		const uint32_t tb = d->table_bytes ? d->table_bytes : 4096;
		for (uint32_t i = 0; d->table && i < 64 && 32 * i + 16 <= tb; i++) { // the buffers as the shaders get them
			const uint32_t* w = (const uint32_t*)(d->table + 32 * i);
			const uint64_t va = w[0] | (uint64_t)(w[1] & 0xffff) << 32;
			bool img = !va || !w[2];
			for (int k = 0; k < d->nimages; k++) img |= d->images[k].slot == (int)i;
			for (int k = 0; k < d->nsamplers; k++) img |= d->samplers[k].slot == (int)i;
			if (img) continue;
			fprintf(stderr, "LIST   slot %u: %#llx stride=%u n=%u w3=%08x", i, (unsigned long long)va, w[1] >> 16 & 0x3fff, w[2], w[3]);
			static int words; // BCPS_LIST_WORDS=N: so much of each buffer
			if (!words) words = getenv("BCPS_LIST_WORDS") ? atoi(getenv("BCPS_LIST_WORDS")) : 8;
			for (int k = 0; k < words && d->readable && d->readable(d->readable_user, va, (uint64_t)words * 4); k++) fprintf(stderr, " %08x", ((const uint32_t*)(uintptr_t)va)[k]);
			uint64_t       arn  = 0; // the shader's constants as the layer gathered them: in the arena, or (behind the table's slot) in d->flat
			uint8_t*       acpu = NULL;
			const uint64_t ava  = bcps_native_arena(1, &acpu, &arn);
			const uint32_t* own = ava && acpu && va >= ava && va + w[2] <= ava + arn ? (const uint32_t*)(acpu + (va - ava)) : NULL;
			for (int st = 0; st < 2 && !own; st++)
				if (va >= g.slots.va && va < g.slots.va + g.slots.size && d->flat[st] && d->nflat[st] * 4 == w[2]) own = d->flat[st];
			for (uint32_t k = 0; own && k < w[2] / 4 && k < 512; k++) fprintf(stderr, " %u:%08x", k, own[k]);
			fprintf(stderr, "\n");
		}
		if (getenv("BCPS_LIST_WORDS") && d->flat[0]) {
			fprintf(stderr, "LIST   vs flat:");
			for (uint32_t k = 0; k < d->nflat[0]; k++) fprintf(stderr, " %08x", d->flat[0][k]);
			fprintf(stderr, "\n");
		}
		ListMeta("vs", d->meta[0], d->readable, d->readable_user), ListMeta("ps", d->meta[1], d->readable, d->readable_user);
		for (int i = 0; i < d->nimages; i++) ListImage("  reads", &d->images[i], d->readable, d->readable_user);
	}
	if (d) PartsNote(d), Peek(d);
	SyncNow(d ? d->guest_sync : 0);
	BcpsNativeDraw nz;
	const int alter = !d || d->nib > 16384 ? 0 : ListNoZ((uint32_t)d->ps_hash, 1) || ListNoZ((uint32_t)d->vs_hash, 1) ? 2 : ListNoZ((uint32_t)d->ps_hash, 0) || ListNoZ((uint32_t)d->vs_hash, 0);
	if (alter) { // DIR/noz: the depth and stencil tests of its draws let everything through
		static uint32_t zi[16384];
		memcpy(zi, d->ib, d->nib * 4);
		int nz0 = 0, nz1 = 0;
		for (size_t i = 0; i + 1 < d->nib;) {
			if (zi[i] == 0xffff1000u) { i++; continue; }
			const uint32_t c = zi[i] >> 16 & 0x3fff, lo = zi[i + 1] & 0xffff;
			for (uint32_t k = 0; (zi[i] >> 8 & 0xff) == 0x69 && k < c; k++)
				if (lo + k == 0x200) zi[i + 2 + k] = alter == 2 ? 0 : (zi[i + 2 + k] & ~0x71u) | 0x70, nz0++;
				else if (alter == 2 && lo + k == 0x8e) zi[i + 2 + k] = 0, nz1++;
				else if (alter == 2 && (lo + k == 0x0d || lo + k == 0x82 || lo + k == 0x91 || lo + k == 0x95)) zi[i + 2 + k] = 0; // scissors: nor writes into buffers
			i += 2 + c;
		}
		static int said;
		if (said < 400) said++, fprintf(stderr, "NATIVE-ALTER %d ps=%08x vs=%08x: %zu words, depth %d mask %d\n", alter, (uint32_t)d->ps_hash, (uint32_t)d->vs_hash, d->nib, nz0, nz1);
		nz = *d, nz.ib = zi, d = &nz;
	}
	if (d && DumpAt((uint32_t)d->ps_hash)) {
		g_dump_now = "before", DumpTarget();
		const int rc = DrawImpl(d, err, errlen);
		fprintf(stderr, "NATIVE-DUMP around ps=%08x rc=%d\n", (uint32_t)d->ps_hash, rc);
		g_dump_now = "after", DumpTarget(), g_dump_now = NULL;
		return rc;
	}
	if (!d || !d->indirect_va) return DrawImpl(d, err, errlen);
	static uint32_t ib[17 * 1024];
	BcpsNativeDraw  x = *d;
	const int n = PartDrawIb(d, ib, sizeof(ib) / 4, err, errlen);
	if (n <= 0) return n;
	x.ib = ib, x.nib = (size_t)n;
	return DrawImpl(&x, err, errlen);
}
// Images and buffers a draw writes. The images live on as compute's do: a linear copy that later reads are pointed to and
// that goes back to guest memory when the CPU or another view wants it; an image that is a live target is written itself.
// The buffers are written in place. Called before the targets are looked up, for this may finish the batch.
static NTarget* UavTarget(const BcpsNativeCompute* c, const BcpsNativeImage* img, const CpGeom* gm);
static bool     UavTargetDesc(const BcpsNativeImage* img, const CpGeom* gm, const NTarget* t, uint8_t* table);
static bool     GuestOutOn(void);
static void     TargetsKill(uint64_t base, uint64_t size, const NTarget* keep);
static void     HleWrote(uint64_t base, uint64_t size);
static bool     GuestOutMap(const BcpsNativeDraw* d, uint64_t lo, uint64_t size, char* err, size_t errlen);
#define DRAW_WIMG_MAX 8
static CpImg*   g_dw_img[DRAW_WIMG_MAX];
static NTarget* g_dw_tgt[DRAW_WIMG_MAX];
static CpGeom   g_dw_gm[DRAW_WIMG_MAX];
static int      g_dw_at[DRAW_WIMG_MAX], g_dw_n;
static int DrawWrites(const BcpsNativeDraw* d, char* err, size_t errlen) {
	g_dw_n = 0;
	for (int i = 0; i < d->nimages; i++) {
		const BcpsNativeImage* img = &d->images[i];
		if (!img->written || !img->base) continue;
		if (g_dw_n == DRAW_WIMG_MAX) {
			SetErr(err, errlen, "more than %d images written by a draw", DRAW_WIMG_MAX);
			return -1;
		}
		CpGeom* gm = &g_dw_gm[g_dw_n];
		if (CpParseWriteImage(d, img, gm, err, errlen)) return -1;
		TargetsRefreshActive();
		BcpsNativeCompute c = {0};
		NTarget* t = UavTarget(&c, img, gm);
		CpImg*   e = NULL;
		if (t) TargetUse(t);
		else if (AnyTargetOverlaps(img->base, gm->guest_size)) {
			SetErr(err, errlen, "storage image slot %d of a draw overlaps a target it cannot write", img->slot);
			return -1;
		} else {
			// Its first use and any other view of these bytes copy on the CPU: nothing queued may still use them.
			CpImg* have = CpFindImgExact(img, gm->mip, gm->single_mip != 0, false);
			int mask = !(have && have->dirty) && g.batch.ndraws ? BatchConflictMask(img->base, gm->guest_size) : 0;
			// Our copy is what the game's memory holds, and queued work only reads that: nothing is copied, nothing to wait for.
			if (mask && !(mask & 1) && g.env_cp_shadow_read && have && have->clean_sig_valid && CpSig(have) == have->clean_sig) mask = 0;
			if (mask && FlushBatch(err, errlen)) return -1;
			if (!(e = CpGetImg(img, gm, err, errlen))) return -1;
		}
		g_dw_at[g_dw_n] = i, g_dw_img[g_dw_n] = e, g_dw_tgt[g_dw_n++] = t;
	}
	for (int i = 0; i < d->nwbuf; i++) {
		const BcpsNativeBuffer* b = &d->wbuf[i];
		TargetsRefreshActive();
		if (AnyTargetOverlaps(b->base, b->size) || !GuestOutOn() || !GuestOutMap(d, b->base, b->size, err, errlen)) {
			SetErr(err, errlen, "buffer slot %d written by a draw: %#" PRIx64 " + %" PRIu64 " is not writable", b->slot, b->base, b->size);
			return -1;
		}
	}
	return 0;
}
static int DrawWroteBufs(const BcpsNativeBuffer* b, int n, char* err, size_t errlen) {
	for (int i = 0; i < n; i++) {
		if (!BatchNoteTarget(b[i].base, b[i].size)) {
			SetErr(err, errlen, "batch target range table is full");
			return -1;
		}
		CacheDropViewsRangeKeep(b[i].base, b[i].size);
		CompForget(b[i].base, b[i].size);
	}
	return 0;
}
// The draw is queued: from now on the written ranges are newer than guest memory (or than the caches).
static int DrawWrote(const BcpsNativeDraw* d, char* err, size_t errlen) {
	for (int i = 0; i < g_dw_n; i++) {
		if (g_dw_tgt[i]) {
			BlitNoteTarget(g_dw_tgt[i]);
			g_dw_tgt[i]->content_gen = ++g.content_gen;
			TargetsKill(d->images[g_dw_at[i]].base, g_dw_gm[i].guest_size, g_dw_tgt[i]);
			HleWrote(d->images[g_dw_at[i]].base, g_dw_gm[i].guest_size);
			continue;
		}
		CpImg* e = g_dw_img[i];
		e->dirty = true, e->clean_sig_valid = false, e->held = true, e->wgen = CpWritten(e);
		e->pend_seq = g.batch.seq;
		e->hold_sig = CpSig(e), e->sig_void = e->out_seq && IN_BATCH(e->out_seq);
		CacheDropViewsRange(e->base, e->guest_size);
	}
	if (DrawWroteBufs(d->wbuf, d->nwbuf, err, errlen)) return -1;
	if (g_dw_n) CpDirtyChanged();
	if (g_dw_n || d->nwbuf) g_uav_epoch = g_epoch, g_uav_sync = g_sync, g_acq_seq = ~0ull;
	return 0;
}
// A buffer whose newest bytes are the result of a dispatch: it is read there, or they go to the game's memory first.

static void CpRangeBind(uint64_t base, uint64_t size, uint8_t* desc) {
	uint16_t img[64];
	int      nimg = 0;
	bool     bound = false;
	// The same buffer by the hundred in a frame, and all that lies below it is in the game's memory already.
	static struct { uint64_t base, size, dirty, wrote; } known[64];
	const uint32_t at = (uint32_t)(base >> 4 ^ base >> 16 ^ size) * 0x9e3779b1u >> 26;
	if (known[at].base == base && known[at].size == size && known[at].dirty == g_cp_dirty_gen && known[at].wrote == g_cp_wrote) return;
	for (int di = 0; di < g_cp_dirty_n; di++) {
		const CpDirtyRef* r = &g_cp_dirty_refs[di];
		if (!RangeOverlap(base, size, r->base, r->size)) continue;
		if (r->kind == 0) {
			CpBuf* e = &g.cp_buf[r->idx];
			if (!e->on || !e->dirty) continue;
			if (base >= e->base && base + size <= e->base + e->size) {
				uint32_t d10[4];
				RawBufferDesc(e->bo.va + (base - e->base), size, d10);
				memcpy(desc, d10, 16);
				CpUse(e);
				bound = true;
				break;
			}
			CpFlushBufEntry(e);
		} else if (g_cp_put[r->idx]) { // hundreds of them for each draw, in Horizon: without a look at the picture itself
			g_range_out++;
		} else {
			if (nimg == 64) CpFlushImgEntry(&g.cp_img[r->idx]);
			else img[nimg++] = r->idx;
		}
	}
	for (int i = 0; i < nimg; i++) { // the list above may change here
		CpImg* im = &g.cp_img[img[i]];
		if (!im->on || !im->dirty) continue;
		// A picture that a queued dispatch writes: the GPU puts it into the game's memory, in front of this draw. The other way
		// waits for the GPU, 1.2 ms a frame in God of War.
		static int on = -1;
		if (on < 0) on = !(getenv("BCPS_NATIVE_RANGE_OUT") && *getenv("BCPS_NATIVE_RANGE_OUT") == '0');
		static const BcpsNativeDraw any;
		char                        err[256] = "";
		if (on && im->held && im->wgen && (im->out_gen == im->wgen || (!CpReused(im) && CpSyncOut(&any, im, err, sizeof(err))))) g_range_out++;
		else CpFlushImgEntry(im);
	}
	if (!bound) known[at].base = base, known[at].size = size, known[at].dirty = g_cp_dirty_gen, known[at].wrote = g_cp_wrote;
}
static inline double DrawClock(void) { return g_fast_draw ? 0 : NowUs(); }
// What goes into the IB before a draw at IB_OFF: waits, cache actions. BAR has room for 64 words; returns how many (a multiple of 8).
// The rings of tessellation (factors, control points) and of geometry shaders. Where they are and how big are registers outside the
// pipeline's state, a write acts at once and starts the rings anew. So, as RADV does with its queue's preamble: once a frame, in front of
// the first such draw and with the pipeline empty, and again only when a draw needs a bigger ring; no waiting between two such draws.
static uint32_t RingRegs(uint32_t* bar, const BcpsNativeDraw* d) {
	static struct { uint64_t frame; uint32_t tf[4], gsvs; bool set; } r;
	uint32_t tf[4], gsvs = r.gsvs, n = 0;
	memcpy(tf, r.tf, sizeof(tf));
	const uint32_t* const f = (const uint32_t*)(d->ringdesc + 0x50);
	if (d->tess) {
		const uint64_t va = f[0] | (uint64_t)(f[1] & 0xffff) << 32;
		tf[0] = f[2] / 4, tf[1] = d->tess_offchip_param, tf[2] = (uint32_t)(va >> 8), tf[3] = (uint32_t)(va >> 40);
	} else if (((const uint32_t*)(d->ringdesc + 0x30))[2] >> 8 > gsvs) gsvs = ((const uint32_t*)(d->ringdesc + 0x30))[2] >> 8;
	if (r.set && r.frame == g_frame_no && gsvs == r.gsvs && !memcmp(tf, r.tf, sizeof(tf))) return 0;
	bar[n++] = 0xC0004600u, bar[n++] = 0x0F | 4u << 8; // VS_PARTIAL_FLUSH
	bar[n++] = 0xC0004600u, bar[n++] = 0x10 | 4u << 8; // PS_PARTIAL_FLUSH
	bar[n++] = 0xC0004600u, bar[n++] = 0x24;           // VGT_FLUSH
	bar[n++] = 0xC0027900u, bar[n++] = (0x30900 - 0x30000) / 4, bar[n++] = 0, bar[n++] = gsvs; // ES to GS: in LDS; GS to VS
	bar[n++] = 0xC0037900u, bar[n++] = (0x30938 - 0x30000) / 4, bar[n++] = tf[0], bar[n++] = tf[1], bar[n++] = tf[2];
	bar[n++] = 0xC0017900u, bar[n++] = (0x30984 - 0x30000) / 4, bar[n++] = tf[3];
	while (n % 8) bar[n++] = 0xFFFF1000u;
	r.set = true, r.frame = g_frame_no, r.gsvs = gsvs, memcpy(r.tf, tf, sizeof(tf));
	return n;
}
// The file DIR/stat (DIR as in BCPS_NATIVE_LIST) holds "FRAMES HASH..": for so many frames the GPU's own counters around every draw
// with one of these pixel or vertex shaders go to the log, summed up for each pair. Needs the short ways off (DIR/off = 6c0).
static uint32_t DrawStat(uint32_t* bar, const BcpsNativeDraw* d) {
	static const char* dir;
	static uint64_t    seen = ~0ull, after;
	static uint32_t    want[16];
	static int         nwant, left, wait, total;
	static struct { uint32_t ps, vs; } who[32][64];
	static int n_[32];
	static struct { uint32_t ps, vs, draws; uint64_t sum[8]; } st[64];
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (!*dir) return 0;
	uint32_t                 n = 0;
	const uint32_t           f = g_frame_no % 32;
	volatile uint64_t* const mem = (volatile uint64_t*)((uint8_t*)g.tess_ring.cpu + TESS_RING_SIZE);
	if (after) bar[n++] = 0xC0024600u, bar[n++] = 0x1e | 2u << 8, bar[n++] = (uint32_t)after, bar[n++] = (uint32_t)(after >> 32), after = 0;
	if (seen != g_frame_no) {
		seen = g_frame_no;
		if (left || wait) { // the frame 31 before this one, long finished
			for (int k = 0; k < n_[f]; k++) {
				int i = 0;
				while (i < 63 && st[i].draws && (st[i].ps != who[f][k].ps || st[i].vs != who[f][k].vs)) i++;
				st[i].ps = who[f][k].ps, st[i].vs = who[f][k].vs, st[i].draws++;
				for (int c = 0; c < 8; c++) st[i].sum[c] += mem[(f * 64 + k) * 24 + 12 + c] - mem[(f * 64 + k) * 24 + c];
			}
			if (left) left--;
			else if (!--wait)
				for (int i = 0; i < 64 && st[i].draws; i++) {
					fprintf(stderr, "DRAW-STAT ps=%08x vs=%08x draws %.1f a frame; each: pixels %llu, triangles out %llu in %llu, vertex runs %llu, from the index buffer %llu triangles %llu vertices\n",
					        st[i].ps, st[i].vs, (double)st[i].draws / total, (unsigned long long)(st[i].sum[0] / st[i].draws), (unsigned long long)(st[i].sum[1] / st[i].draws),
					        (unsigned long long)(st[i].sum[2] / st[i].draws), (unsigned long long)(st[i].sum[3] / st[i].draws), (unsigned long long)(st[i].sum[6] / st[i].draws),
					        (unsigned long long)(st[i].sum[7] / st[i].draws));
				}
		} else {
			char path[256];
			snprintf(path, sizeof(path), "%s/stat", dir);
			FILE* file = fopen(path, "r");
			if (file) {
				memset(st, 0, sizeof(st)), nwant = 0;
				if (fscanf(file, "%d", &left) != 1 || left < 0) left = 0;
				while (nwant < 16 && fscanf(file, "%x", &want[nwant]) == 1) nwant++;
				fclose(file), unlink(path), total = left, wait = left ? 32 : 0;
			}
		}
		n_[f] = 0;
	}
	if (d && left && n_[f] < 64) {
		int i = 0;
		while (i < nwant && want[i] != (uint32_t)d->ps_hash && want[i] != (uint32_t)d->vs_hash) i++;
		if (i < nwant) {
			const int      k = n_[f]++;
			const uint64_t va = TESS_RING_VA + TESS_RING_SIZE + (uint64_t)(f * 64 + k) * 192;
			who[f][k].ps = (uint32_t)d->ps_hash, who[f][k].vs = (uint32_t)d->vs_hash;
			bar[n++] = 0xC0024600u, bar[n++] = 0x1e | 2u << 8, bar[n++] = (uint32_t)va, bar[n++] = (uint32_t)(va >> 32);
			after = va + 96;
		}
	}
	while (n % 8) bar[n++] = 0xFFFF1000u;
	return n;
}
static uint32_t DrawBars(uint32_t* bar, NTarget* const* used, int nused, bool depth_writes, const BcpsNativeDraw* d, uint32_t slot, size_t ib_off, bool* need) {
	uint32_t nbar = DrawStat(bar, d);
	if (d && (d->tess || d->geometry)) nbar += RingRegs(bar + nbar, d);
	const bool barrier = *need = DrawNeedsBarrier(used, nused, depth_writes);
	if (barrier) {
		nbar += BatchCsBarrier(bar + nbar, g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE + 0x20);
		while (nbar % 8) bar[nbar++] = 0xFFFF1000u;
	}
	if (g_lean_draw) {
		// Draws carry no cache action of their own: everything the CPU wrote for this segment (tables, code, guest
		// data) becomes visible here, once; the barrier above includes the same invalidation.
		if (!barrier && (g_acq_seq != g.batch.seq || g_acq_off < g_kick_off || !g.batch.ndraws)) {
			const uint32_t acq[8] = {3u << 30 | 6u << 16 | 0x58u << 8, 0x80000000u, 0xFFFFFFFFu, 0xFF, 0, 0, 0xA, 0xC3B1};
			memcpy(bar + nbar, acq, sizeof(acq));
			nbar += 8;
		}
		g_acq_seq = g.batch.seq;
		if (nbar) g_acq_off = ib_off;
	}
	return nbar;
}
static int DrawNoteRanges(NTarget* const* used, int nused, char* err, size_t errlen) { // the memory of its targets is pending work
	for (int ui = 0; ui < nused; ui++) {
		NTarget* const u = used[ui];
		const uint64_t usize = TargetGuestSize(u);
		if (u->noted_seq == g.batch.seq && u->noted_va == u->guest_va && u->noted_size == usize) continue;
		if (!BatchNoteTarget(u->guest_va, usize)) {
			SetErr(err, errlen, "batch target range table is full");
			return -1;
		}
		u->noted_seq = g.batch.seq, u->noted_va = u->guest_va, u->noted_size = usize;
	}
	return 0;
}
static void DrawNoteWritten(const BcpsNativeDraw* d, NTarget* const* used, int nused, bool depth_writes) {
	DrawNoteEpoch(used, nused, depth_writes);
	for (int ui = 0; ui < nused; ui++) {
		if (used[ui]->kind == 1 && depth_writes) {
			const uint32_t why[5] = {d->depth_regs[0], d->depth_regs[1], (uint32_t)d->depth_clear | (uint32_t)d->stencil_clear << 1, (uint32_t)d->vs_hash, (uint32_t)d->ps_hash};
			memcpy(used[ui]->z_why, why, sizeof(why));
		}
		// Depth that is only tested stays the same: copies of it made for sampling stay good (decals, particles).
		if (used[ui]->kind != 1 || depth_writes) {
			NoteWritten(used[ui], used[ui]->kind == 1 && d->z_keep && !d->depth_clear); // stencil only: marking what a light reaches
			used[ui]->w_sync = g_sync;
		}
		RTRACE(used[ui]->guest_va, TargetGuestSize(used[ui]), "draw#%llu renders to %#llx kind=%u clear=%d\n",
		       (unsigned long long)g.st.draws, (unsigned long long)used[ui]->guest_va, used[ui]->kind, d->colour_clear[0]);
	}
}
static int DrawImpl(const BcpsNativeDraw* d, char* err, size_t errlen) {
	if (!g_fast_draw) GapHookStart();
	g.have_last = false;
	if (!g.open) {
		SetErr(err, errlen, "native device not open");
		return -1;
	}
	if (g.poisoned) {
		SetErr(err, errlen, "GPU context poisoned by an earlier failed job");
		return -1;
	}
	if (!d || !d->ib || !d->nib || !d->table || !d->targets || !d->meta[0] || !d->meta[1]) {
		SetErr(err, errlen, "incomplete native draw");
		return -1;
	}
	StepDraw(d);
	if (d->nib * 4 > 64 * 1024 || (d->nib * 4) % 32) {
		SetErr(err, errlen, "bad IB size %zu dwords", d->nib);
		return -1;
	}
	for (int st = 0; st < 2; st++) {
		if (!d->code[st] || !d->code_dw[st] || (!d->code_in_heap && d->code_dw[st] * 4 > 64 * 1024)) {
			SetErr(err, errlen, "%s code missing or too large", st ? "PS" : "VS");
			return -1;
		}
	}
	if (d->tess || d->geometry) {
		if (!d->code_hs || !d->code_hs_dw || (!d->code_in_heap && d->code_hs_dw * 4 > 64 * 1024)) {
			SetErr(err, errlen, "%s code missing or too large", d->geometry ? "geometry ES+GS" : "tessellation LS+HS");
			return -1;
		}
	}
	if (d->tess) {
		if (!d->meta_hs || !d->ringdesc || !d->tess_total_ring_size ||
		    d->tess_total_ring_size > g.tess_ring.size || d->tess_total_ring_size <= 4096) {
			SetErr(err, errlen, "tessellation native draw metadata or ring size invalid (%" PRIu64 " bytes)",
			       d->tess_total_ring_size);
			return -1;
		}
	}
	if (d->geometry) {
		if (!d->meta_gs || !d->ringdesc) {
			SetErr(err, errlen, "geometry native draw metadata or ring descriptors missing");
			return -1;
		}
		const uint32_t* rd = (const uint32_t*)(d->ringdesc + 0x30);
		const uint64_t gsvs_va = rd[0] | (uint64_t)(rd[1] & 0xffffu) << 32;
		const uint64_t gsvs_sz = rd[2];
		if (gsvs_va != g.gsvs_ring.va || !gsvs_sz || gsvs_sz > g.gsvs_ring.size || gsvs_sz > GSVS_RING_SIZE) {
			SetErr(err, errlen, "geometry GSVS ring descriptor invalid (va %#" PRIx64 ", size %" PRIu64 ")",
			       gsvs_va, gsvs_sz);
			return -1;
		}
		const uint32_t* rg = (const uint32_t*)(d->ringdesc + 0x40);
		const uint64_t gs_va = rg[0] | (uint64_t)(rg[1] & 0xffffu) << 32;
		if (gs_va != gsvs_va || rg[2] != 0) {
			SetErr(err, errlen, "geometry GSVS GS ring descriptor invalid");
			return -1;
		}
	}
	const bool trace = g.env_trace;
	static int batch_geom = -1;
	if (batch_geom < 0) {
		const char* e = getenv("BCPS_NATIVE_BATCH_GEOM");
		batch_geom = e && *e == '1';
	}
	const bool force_single = !batch_geom && (d->tess || d->geometry);
	if (d->va_slot >= BATCH_SLOTS) {
		SetErr(err, errlen, "bad draw slot %u", d->va_slot);
		return -1;
	}
	if (g.batch.slot_used[d->va_slot]) {
		SetErr(err, errlen, "draw slot %u is already in use", d->va_slot);
		return -1;
	}
	if (g.batch.ndraws &&
	    (force_single || g.batch.ndraws >= (int)BATCH_SLOTS || g.batch.nbo > BO_LIST_MAX - 192 ||
	     g.batch.ntgt > BATCH_TGT_MAX - 24 || g.batch.ib_bytes + d->nib * 4 + 256 > g.ib.size ||
	     g.ndyn > DYN_MAX - 64)) {
		if (FlushBatch(err, errlen)) return -1;
	}
	if (!g.batch.ndraws) {
		ClearDyn();
	}
	const double t_all0 = DrawClock();
	double dt0 = t_all0, tp = 0, tr = 0, ti = 0, ts = 0;
	NP(3);
	if (g.cp_enabled) NextCpGen();
	NextTargetGen();
	g.live_draw = d->live_targets;
	g_prep_slot = d->live_targets ? (int)d->va_slot : -1;
	NTarget* used[TARGET_USED_MAX];
	int      nused = 0;
	int      rc;
	g.dbg_hash_bytes = g.dbg_hit = g.dbg_miss = g.dbg_direct = 0;
	g_ndraw_imgs = 0;
	g_ndraw_maps = 0;
	g_dw_n = 0;
	if (d->nwbuf || d->nimages) {
		bool any = d->nwbuf != 0;
		for (int i = 0; i < d->nimages && !any; i++) any = d->images[i].written != 0;
		if (any && DrawWrites(d, err, errlen)) {
			rc = -1;
			goto fail;
		}
	}
	if (PrepareTargets(d, used, &nused, err, errlen)) {
		rc = -1;
		goto fail;
	}
	NP(4);
	TargetsRefreshActive();
	NP(5);
	tp = DrawClock();
	if (trace) {
		for (int ui = 0; ui < nused; ui++)
			fprintf(stderr, "NATIVE-USED slot=%d kind=%u guest=%#llx va=%#llx size=%llu\n", ui, used[ui]->kind,
			        (unsigned long long)used[ui]->guest_va, (unsigned long long)used[ui]->bo.va,
			        (unsigned long long)used[ui]->bo.size);
	}
	uint8_t memo_desc[64 * 32];
	int16_t img_slot[64];
	g_img_done = 0;
	if (g_fast_draw && d->live_targets && !g.env_trace) {
		const BcpsHotImage* const hi = d->hot ? (const BcpsHotImage*)((const BcpsHotRange*)(d->hot + 1) + d->hot->nrange) : NULL;
		for (int i = 0; i < d->nimages && i < 64; i++) {
			const BcpsNativeImage* img = &d->images[i];
			const uint64_t key = hi ? hi[i].key : 0;
			const int      slot = key ? hi[i].slot : img->slot;
			if (slot < 0 || slot >= P4G_BIND_MAX || (!key && (!img->base || img->written))) continue;
			img_slot[i] = (int16_t)slot;
			if (ImgMemoHit(img, key, hi ? hi[i].sig : 0, memo_desc + 32 * i)) g_img_done |= 1ull << i, g_imemo_hit++;
			else g_imemo_miss++;
		}
	}
	NP(6);
	rc = RegisterGuest(d, err, errlen);
	NP(7);
	if (!rc && d->indirect_va) rc = RegisterMapRange(d, d->indirect_va, 16, g.live_draw, err, errlen);
	if (rc) goto fail;
	tr = DrawClock();
	uint8_t  table_copy[P4G_TABLE_FLAT];
	uint8_t* table = table_copy;
	const size_t table_bytes = d->table_bytes ? d->table_bytes : P4G_TABLE_BASE;
	if (d->table_bytes) table = (uint8_t*)(uintptr_t)d->table;
	else memcpy(table, d->table, table_bytes);
	double t_cpbind0 = 0;
	if (g.env_draw_timing) t_cpbind0 = DrawClock();
	if (g.cp_enabled) {
		// Guest buffers read through the descriptor table get the dirty compute shadow BO directly; every other
		// range is flushed if a dirty compute resource overlaps it (so its descriptor reads current bytes).
		CpEnsureDirtyIndex();
		if (g_cp_dirty_n) {
			const P4gMeta* cp_metas[4] = {d->meta[0], d->meta[1], d->tess ? d->meta_hs : NULL,
			                              d->geometry ? d->meta_gs : NULL};
			const BcpsHotRange* const hr = d->hot ? (const BcpsHotRange*)(d->hot + 1) : NULL;
			for (int mi = 0; mi < (hr ? 1 : 4); mi++) {
				const P4gMeta* m = cp_metas[mi];
				if (!m) continue;
				for (int bi = 0; bi < (hr ? (int)d->hot->nrange : m->nbind); bi++) {
					uint64_t base, size;
					int      mb_slot;
					if (hr) base = hr[bi].base, size = hr[bi].size, mb_slot = hr[bi].slot;
					else {
						const P4gMetaBind* mb = &m->bind[bi];
						mb_slot = mb->type == P4G_BIND_GUEST && mb->has_sharp && mb->navail >= 3 ? (int)mb->index : -1;
						const uint32_t stride = (mb->words[1] >> 16) & 0x3FFF;
						base = (uint64_t)mb->words[0] | ((uint64_t)(mb->words[1] & 0xFFF) << 32);
						size = P4gVBytes(mb->words);
					}
					if (mb_slot < 0 || mb_slot >= P4G_BIND_MAX) continue;
					if (!base || !size || size > 0xffffffffull) continue;
					if (CpDirtyAnyOverlap(base, size)) CpRangeBind(base, size, table + P4G_BIND_AT(mb_slot));
				}
			}
		}
	}
	const double t_cpbind1 = g.env_draw_timing ? NowUs() : 0;
	NP(8);
	for (int i = 0; i < d->nimages; i++) {
		if (i < 64 && (g_img_done >> i & 1)) {
			memcpy(table + P4G_BIND_AT(img_slot[i]), memo_desc + 32 * i, 32);
			continue;
		}
		const BcpsNativeImage* const im = &d->images[i];
		if (im->written && im->base) {
			int w = 0;
			while (w < g_dw_n && g_dw_at[w] != i) w++;
			if (w == g_dw_n || (g_dw_tgt[w] ? !UavTargetDesc(im, &g_dw_gm[w], g_dw_tgt[w], table) : !CpWriteDesc(im, g_dw_img[w], table, err, errlen))) {
				rc = -1;
				goto fail;
			}
			continue;
		}
		const bool snapped = d->hot && i < (int)d->hot->nimage && ((const BcpsHotImage*)((const BcpsHotRange*)(d->hot + 1) + d->hot->nrange))[i].snap;
		if (snapped) g_ok_lo = im->base & ~255ull, g_ok_hi = im->base + ((im->tiling.size + 4095) & ~4095ull);
		if (g_np > 0) g_np_why = 0, ImgMemoHit(im, 0, 0, memo_desc); // for the reason
		const uint64_t ns0 = g_np > 0 ? NpClock() : 0;
		const int prc = PrepareImage(d, table, im, err, errlen);
		if (g_np > 0) NpImage(im, NpClock() - ns0, 0);
		g_ok_lo = g_ok_hi = 0;
		if (prc) {
			rc = -1;
			goto fail;
		}
		if (snapped) SnapImage(d, i, table);
	}
	ti = DrawClock();
	if (g.env_draw_timing) {
		g_p_img_cpbind_us += (uint64_t)(t_cpbind1 - t_cpbind0);
		g_p_img_loop_us += (uint64_t)(ti - t_cpbind1);
	}
	NP(9);
	for (int i = 0; i < d->nsamplers; i++) {
		if (PrepareSampler(&d->samplers[i], table, err, errlen)) {
			rc = -1;
			goto fail;
		}
		SamplerFiner((uint32_t*)(table + P4G_BIND_AT(d->samplers[i].slot)));
	}
	NP(10);
	if (VmDraw(d, table, err, errlen)) {
		rc = -1;
		goto fail;
	}
	NP(11);
	ts = DrawClock();
	const uint64_t slot_off = (uint64_t)d->va_slot * P4G_SLOT_STRIDE;
	uint8_t* const slot_base = g.slots.cpu + slot_off;
	g_img_done = 0;
	const double t_f0 = ts;
	// Spare slot window: clip-plane block [0,256) stays zero from open, only the bound flat blocks are copied.
	for (int st = 0; st < 4; st++) {
		const bool have_flat = d->flat[st] && d->nflat[st];
		if (st > 1 && !have_flat) continue;
		const P4gMeta* m = d->meta[st < 2 ? st : 0];
		const uint32_t* fw = have_flat ? d->flat[st] : m->user_data;
		const uint32_t fn = have_flat ? d->nflat[st] : (m->num_user_data < 16 ? m->num_user_data : 16);
		const uint64_t size = (uint64_t)(fn > 16 ? fn : 16) * 4;
		const uint32_t off = P4G_FLAT_AT(st);
		const uint32_t limit = P4G_FLAT_MAX(st, d->tess || d->geometry);
		if (size > limit) {
			SetErr(err, errlen, "%s flat buffer %" PRIu64 " bytes: too large for the spare window", (const char* const[]){"vs", "ps", "ls/gs", "hs"}[st],
			       size);
			rc = -1;
			goto fail;
		}
		uint8_t* sp = slot_base + P4G_SLOT_SPARE + off;
		if (fn) memcpy(sp, fw, (size_t)fn * 4);
		if (size > (uint64_t)fn * 4) memset(sp + (size_t)fn * 4, 0, (size_t)(size - (uint64_t)fn * 4));
		FlushCpu(sp, (size_t)size);
	}
	const double t_f1 = DrawClock();
	if (!d->code_in_heap && P4G_SLOT_STRIDE < 0x80000) {
		SetErr(err, errlen, "the shader heap is full (%" PRIu64 " KB)", g.heap_used >> 10);
		rc = -1;
		goto fail;
	}
	for (int st = 0; st < 2 && !d->code_in_heap; st++) {
		uint8_t* cb = slot_base + (st ? P4G_SLOT_PS : P4G_SLOT_VS);
		const size_t code_bytes = d->code_dw[st] * 4;
		memcpy(cb, d->code[st], code_bytes);
		FlushCpu(cb, code_bytes);
	}
	if (d->tess || d->geometry) {
		if (!d->code_in_heap) {
			uint8_t* hb = slot_base + P4G_SLOT_HS;
			const size_t code_bytes = d->code_hs_dw * 4;
			memcpy(hb, d->code_hs, code_bytes);
			FlushCpu(hb, code_bytes);
		}
		uint8_t* rd = slot_base + P4G_SLOT_RINGDESC;
		memcpy(rd, d->ringdesc, 4096);
		FlushCpu(rd, 4096);
	}
	const double t_c1 = DrawClock();
	NP(12);
	uint8_t* tb = slot_base + P4G_SLOT_TABLE;
	memcpy(tb, table, table_bytes);
	SlotTableWhole(tb, table_bytes);
	FlushCpu(tb, table_bytes);
	const size_t ib_off = (size_t)g.batch.ib_bytes;
	uint32_t* const slot_fence = (uint32_t*)(slot_base + P4G_SLOT_FENCE);
	memset(slot_fence, 0, 64); // the draw's fence and, at +0x20, the barrier's word
	FlushCpu(slot_fence, 64);
	NP(13);
	const bool depth_writes = !d->depth_read_only || d->depth_clear || d->stencil_clear;
	uint32_t   bar[64];
	bool       barrier;
	const uint32_t nbar = DrawBars(bar, used, nused, depth_writes, d, d->va_slot, ib_off, &barrier);
	// The first draw of a submission goes whole, the others as what they change.
	static uint32_t dbuf[4096], hx_ib[16384];
	const uint32_t* send = d->ib;
	size_t          nsend = d->nib;
	if (d->plan) {
		const bool fresh = !g_ds.valid || g_ds_seq != g.batch.seq || g_ds_off < g_kick_off;
		const int  k = fresh ? -1 : bcps_delta_emit(&g_ds, d->plan, d->ib, dbuf, sizeof(dbuf) / 4);
		if (k > 0) send = dbuf, nsend = (size_t)k;
		else {
			uint32_t* ib = (uint32_t*)(uintptr_t)d->ib;
			for (int i = 0; i < d->plan->npatch; i++)
				if (d->plan->pslot[i] != 0xffff) ib[d->plan->patch[i] & 0xffffff] = d->plan->v[d->plan->pslot[i]];
			bcps_delta_set(&g_ds, d->plan);
			g_ds_full++;
		}
		static int check = -1;
		if (check < 0) check = getenv("BCPS_NATIVE_DELTA_CHECK") && *getenv("BCPS_NATIVE_DELTA_CHECK") == '1';
		if (check) {
			static uint32_t full[16384];
			static uint64_t n, bad;
			static bool     whole = true; // the submission before may have ended without a fresh draw noticed
			memcpy(full, d->ib, d->nib * 4);
			for (int i = 0; i < d->plan->npatch; i++)
				if (d->plan->pslot[i] != 0xffff) full[d->plan->patch[i] & 0xffffff] = d->plan->v[d->plan->pslot[i]];
			static uint64_t end_seq, end_off;
			const uint64_t from = end_seq == g.batch.seq && end_off <= ib_off ? end_off : 0;
			bcps_delta_between((const uint32_t*)((const uint8_t*)g.ib.cpu + from), (ib_off - from) / 4);
			bcps_delta_between(bar, nbar);
			end_seq = g.batch.seq, end_off = ib_off + nbar * 4 + nsend * 4;
			char      why[256] = "";
			const int e = bcps_delta_check(full, d->nib, send, nsend, k <= 0 || whole, why, sizeof(why));
			whole = false, n++;
			if (e && bad++ < 40)
				fprintf(stderr, "NATIVE-DELTA wrong: draw %llu ps=%llx %s, %d registers:%s\n", (unsigned long long)n,
				        (unsigned long long)d->ps_hash, k > 0 ? "delta" : "whole", e, why);
			if (!(n % 200000)) fprintf(stderr, "NATIVE-DELTA checked %llu, wrong %llu\n", (unsigned long long)n, (unsigned long long)bad);
		}
		g_ds_seq = g.batch.seq, g_ds_off = ib_off;
		g_ds_dw += nsend;
	} else g_ds.valid = false;
	if (g_exp) {
		static uint32_t xb[20000];
		if (g_exp < 0) g_exp = getenv("BCPS_NATIVE_GPU_EXP") && *getenv("BCPS_NATIVE_GPU_EXP") == '1';
		const int    m = g_exp ? (int)(g_frame_no / 30 % 6) : 0;
		const bool   hit = m == 5 ? nused == 1 && used[0]->kind == 1 : nused >= 5;
		const size_t k = m && hit && nsend < 16000 ? ExpDraw(d, send, nsend, xb, m) : 0;
		if (k) send = xb, nsend = k;
	}
	NP(14);
	const size_t bar_bytes = nbar * 4, ib_bytes = bar_bytes + nsend * 4;
	if (ib_off + ib_bytes > g.ib.size) {
		SetErr(err, errlen, "draw IB does not fit the batch IB buffer");
		rc = -1;
		goto fail;
	}
	if (nbar) memcpy((uint8_t*)g.ib.cpu + ib_off, bar, bar_bytes), g_nbarrier += barrier;
	uint16_t vp[6];
	if (g_hx.mode && d->live_targets && send == d->ib && nsend <= sizeof(hx_ib) / 4 && bcps_native_vport_at(send, nsend, vp)) memcpy(hx_ib, send, nsend * 4), HxDraw(d->targets, send, hx_ib, vp, d->num_indices, d->indirect_va != 0), send = hx_ib;
	memcpy((uint8_t*)g.ib.cpu + ib_off + bar_bytes, send, nsend * 4);
	FlushCpu((uint8_t*)g.ib.cpu + ib_off, ib_bytes);
	const double t_cp1 = DrawClock();
	NP(15);

	BatchAddBoCat(g.ib.handle, 0);
	BatchAddBoCat(g.slots.handle, 0);
	BatchAddBoCat(g_arena.handle, 0);
	if (g_snap_bo.handle) BatchAddBoCat(g_snap_bo.handle, 0);
	if (d->code_in_heap) HeapUse();
	BatchAddBoCat(g.tess_ring.handle, 0);
	if (d->geometry) BatchAddBoCat(g.gsvs_ring.handle, 0);
	BatchAddBoCat(g.gds.handle, 0); // pixel shaders count in it too
	BatchAddBoCat(g.nullimg.handle, 0);
	UniAddBos();
	for (int i = 0; i < nused; i++) BatchAddBoCat(used[i]->bo.handle, 1);
	BatchNoteUsed();
	for (int i = 0; i < g.ndyn; i++) BatchAddBoCat(g.dyn[i].handle, 6);
	if (g.batch.nbo >= BO_LIST_MAX) {
		SetErr(err, errlen, "too many BOs in the batch submission list");
		rc = -1;
		goto fail;
	}
	if (g.batch.ndraws >= (int)BATCH_SLOTS || g.batch.slot_used[d->va_slot] || g.batch.ntgt + nused > BATCH_TGT_MAX) {
		SetErr(err, errlen, "batch is full");
		rc = -1;
		goto fail;
	}
	NP(16);
	if (DrawNoteRanges(used, nused, err, errlen)) {
		rc = -1;
		goto fail;
	}
	g.batch.ib_bytes += ib_bytes;
	DrawNoteWritten(d, used, nused, depth_writes);
	g.batch.slot_used[d->va_slot] = true;
	BatchDraw* bd = &g.batch.draw[g.batch.ndraws++];
	bd->lane = 0;
	bd->op = g_op_seq;
	bd->slot = d->va_slot;
	if (g_gtl_state == 2) { // the frame's draw commands, for a look offline
		static FILE* f;
		if (!f) f = fopen("/tmp/gtl.ib", "wb");
		const uint32_t hd[2] = {0x4249u, (uint32_t)d->nib};
		if (f) fwrite(hd, 4, 2, f), fwrite(d->ib, 4, d->nib, f), fflush(f);
	}
	GpuTs("draw", d->vs_hash, d->ps_hash, nused ? used[0] : NULL, (uint32_t)nused, barrier, (uint32_t)(ib_bytes / 4));
	g.batch.dyn_end = g.ndyn;

	if (g_dw_n || d->nwbuf) { // its fence comes ready-made
		uint32_t* const w = (uint32_t*)((uint8_t*)g.ib.cpu + ib_off);
		for (size_t i = nsend; i-- > 1;) // looked for in what was copied: reading the IB itself back is slow
			if (send[i - 1] == (3u << 30 | 6u << 16 | 0x49u << 8)) {
				w[nbar + i] = send[i] | EopWb();
				FlushCpu(&w[nbar + i], 4);
				break;
			}
		if (DrawWrote(d, err, errlen)) return -1;
	}
	const double t_ready = DrawClock();
	NP(17);
	g.st.draws++;
	g.st.prep_us += (uint64_t)(t_ready - t_all0);
	g.st.targets_us += (uint64_t)(tp - t_all0);
	g.st.register_us += (uint64_t)(tr - tp);
	g.st.images_us += (uint64_t)(ti - tr);
	g.st.samplers_us += (uint64_t)(ts - ti);
	if (g.env_draw_timing) {
		g.dt.spare_us += (uint64_t)(t_f1 - t_f0);
		g.dt.code_us += (uint64_t)(t_c1 - t_f1);
		g.dt.copy_us += (uint64_t)(t_cp1 - t_c1);
		g.dt.list_us += (uint64_t)(t_ready - t_cp1);
		g.dt.draws++;
	}
	if (trace) {
		fprintf(stderr,
		        "NATIVE-TRACE targets=%llu register=%llu images=%llu samplers=%llu total=%.0f wait_us=0 hash_mb=%.1f hits=%llu miss=%llu direct=%llu\n",
		        (unsigned long long)(tp - dt0), (unsigned long long)(tr - tp),
		        (unsigned long long)(ti - tr), (unsigned long long)(ts - ti), t_ready - dt0,
		        (double)g.dbg_hash_bytes / 1048576.0, (unsigned long long)g.dbg_hit,
		        (unsigned long long)g.dbg_miss, (unsigned long long)g.dbg_direct);
	}
	g.last_ncol = d->targets->ncolour;
	for (int i = 0; i < d->targets->ncolour; i++) {
		g.last_col[i].mrt = d->targets->colour[i].mrt;
		g.last_col[i].va = d->targets->colour[i].va;
		g.last_col[i].size = d->targets->colour[i].size;
	}
	g.last_depth_va = d->targets->have_depth ? d->targets->depth.va : 0;
	g.last_depth = d->targets->have_depth;
	g.last_depth_size = d->targets->depth.size;
	g.last_linear = d->targets->have_linear;
	g.last_linear_va = d->targets->have_linear ? d->targets->linear_va : 0;
	if (g.last_linear) {
		g.last_linear_size = (uint64_t)d->targets->linear_w * d->targets->linear_h * d->targets->linear_bpe;
		g.last_linear_w = d->targets->linear_w;
		g.last_linear_h = d->targets->linear_h;
	}
	g.have_last = true;
	if (force_single ? FlushBatch(err, errlen) : KickBatch(err, errlen)) return -1;
	if (!g_fast_draw) GapHookEnd(1, g.st.draws);
	return 0;

fail:
	g_ds.valid = false;
	g_img_done = 0;
	if (!g.batch.ndraws) {
		ClearDyn();
	}
	return rc ? rc : -1;
}

// ---- short draws (BcpsTpl) ----
uint64_t bcps_native_arena(uint32_t parts, uint8_t** cpu, uint64_t* bytes) {
	if (!g.open || !g_arena.handle || !parts) return 0;
	*cpu = g_arena.cpu, *bytes = g_arena.size / parts & ~(uint64_t)4095;
	return g_arena.va;
}
bool bcps_native_tpl_heap(BcpsTpl* t) {
	if (t->heap) return true;
	const BcpsNativeDraw* const d = &t->nd;
	const uint64_t va[2] = {bcps_native_code_va(d->code[0], d->code_dw[0]), bcps_native_code_va(d->code[1], d->code_dw[1])};
	if (!va[0] || !va[1]) return false;
	for (int i = 0; i < t->npatch; i++) {
		const uint32_t kind = t->patch[i] >> 24;
		if (kind == P4G_REB_VS || kind == P4G_REB_PS) ((uint32_t*)(uintptr_t)t->ib)[t->patch[i] & 0xffffff] = (uint32_t)(va[kind - P4G_REB_VS] >> 8);
	}
	uint64_t h = 0x243F6A8885A308D3ull ^ t->state;
	for (uint32_t i = 0; i < t->state; i++) h = (h ^ t->ib[i]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
	t->id = h ? h : 1;
	return t->heap = true;
}
// Tools that look at whole draws (BCPS_NATIVE_LIST and others) are at work in this frame.
static bool ShortTools(void) {
	static int         fixed = -1;
	static uint64_t    seen = ~0ull;
	static bool        busy;
	static const char* dir;
	if (fixed < 0) {
		dir = getenv("BCPS_NATIVE_LIST");
		fixed = StepOn() || g.env_trace || g.env_nodirect || g.env_direct_debug || LiveSim() || g.env_draw_timing;
	}
	if (fixed || g_haz_rec || g_gtl_state == 2 || g_exp > 0) return true;
	if (seen == g_frame_no || !dir || !*dir) return busy;
	seen = g_frame_no, busy = false;
	static const char* const names[] = {"list", "parts", "at", "skip", "noz"};
	for (int i = 0; i < 5; i++) {
		char path[256];
		snprintf(path, sizeof(path), "%s/%s", dir, names[i]);
		static int left[5]; // a tool that took its file still looks at some draws
		if (!access(path, F_OK)) left[i] = 4;
		busy |= left[i] > 0, left[i] -= left[i] > 0;
	}
	return busy;
}
static inline bool BlockFast(uint32_t mb) { // as MapFast
	NMapCache* const mc = &g.map_cache[g_mapf[mb & 65535]];
	if (!mc->on || mc->lo != (uint64_t)mb << 20 || mc->size != MAP_BLOCK_SIZE || mc->fast_frame != g_frame_no ||
	    (mc->dmem ? mc->dmem_gen != g_dm.gen : UserBroken(mc->bo.handle)))
		return false;
	MapMarkUsed(mc);
	return true;
}
_Static_assert(MAP_BLOCK_SIZE == 1ull << 20, "blocks of short draws are megabytes");
static bool BlockOkOn(void) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_BLOCK_OK") && *getenv("BCPS_NATIVE_BLOCK_OK") == '0');
	return on;
}
#define SHORT_NO(i) do { g_short_no[i]++; goto no; } while (0)
static bool MemoOkRight(const BcpsNativeImage* img, const BcpsHotImage* h) { // with MEMO_CHECK: every one against the way it saves
	if (!MemoCheckOn()) return true;
	static uint64_t n, bad;
	const ImgMemo* const m = ImgMemoFind(img, h->key, h->sig);
	const bool right = m && m->ver == h->ver && ((m->kind == 2 && BatchHasBo(g.img_cache[m->idx].bo.handle) && g.img_cache[m->idx].batch_seq == g.batch.seq) || (m->kind == 4 && BatchHasBo(g.cp_img[m->idx].bo.handle)));
	if (!right && bad++ < 100) fprintf(stderr, "NATIVE-MEMO-OK %#llx not so: %s\n", (unsigned long long)img->base, !m ? "not found" : m->kind != 2 && m->kind != 4 ? "kind" : m->ver != h->ver ? "version" : "not in the batch");
	if (!(++n & 0xfffff)) fprintf(stderr, "NATIVE-MEMO-OK %llu checked, %llu not so\n", (unsigned long long)n, (unsigned long long)bad);
	return right;
}
int bcps_native_draw_short(const BcpsShortDraw* s, uint32_t slot, char* err, size_t errlen) {
	BcpsTpl* const              t = s->t;
	const BcpsNativeDraw* const d = &t->nd;
	const BcpsHotRange* const   hr = (const BcpsHotRange*)(s->hot + 1);
	const uint32_t              nr = s->hot->nrange;
	const BcpsHotImage* const   hi = (const BcpsHotImage*)(hr + nr);
	int                         nmiss = 0;
	uint16_t                    miss[64];
	uint8_t                     why[64], chk[64];
	uint32_t chkd[64][8];
	if (!g.open || g.poisoned || !g_fast_draw || !g_lean_draw || g_pb.pending || !g_arena.handle || ShortTools()) SHORT_NO(0);
	if (slot >= BATCH_SLOTS || g.batch.slot_used[slot] || s->nimage > 64) SHORT_NO(1);
	if (g.batch.ndraws && (g.batch.ndraws >= (int)BATCH_SLOTS || g.batch.nbo > BO_LIST_MAX - 192 || g.batch.ntgt > BATCH_TGT_MAX - 24 ||
	                       g.batch.ib_bytes + t->nib * 4 + 512 > g.ib.size || g.ndyn > DYN_MAX - 64)) SHORT_NO(1); // it sends the batch away first
	if (!bcps_native_tpl_heap(t)) SHORT_NO(2);
	if (s->nw && (t->fence < 3 || t->ib[t->state + t->fence - 3] != (3u << 30 | 6u << 16 | 0x49u << 8))) SHORT_NO(7); // its word is changed below
	if (!g.batch.ndraws) ClearDyn();
	SyncNow(s->guest_sync);
	if (g.cp_enabled) NextCpGen();
	NextTargetGen();
	g.live_draw = true;
	g_prep_slot = (int)slot;
	g_ndraw_imgs = g_ndraw_maps = g_dw_n = 0;
	g_img_done = 0;
	NP(3);
	for (uint32_t i = 0; i < s->nw; i++) { // DrawWrites
		TargetsRefreshActive();
		if (AnyTargetOverlaps(s->w_buf[i].base, s->w_buf[i].size) || !GuestOutOn() || !GuestOutMap(d, s->w_buf[i].base, s->w_buf[i].size, err, errlen)) SHORT_NO(7);
	}

	NTarget* used[TARGET_USED_MAX];
	int      nused = t->nused;
	bool     same = nused > 0 && t->tgen == g_tgt_gen + g_tgt_va_gen;
	for (int i = 0; same && i < nused; i++) {
		used[i] = t->used[i];
		same = !used[i]->guest_newer && !HzStale(used[i]) && (used[i]->kind != 1 || used[i]->htile_va == d->targets->depth.htile_va);
	}
	if (same) {
		for (int i = 0; i < nused; i++) TargetUse(used[i]);
		g_tmemo_hit++;
	} else {
		if (PrepareTargets(d, used, &nused, err, errlen)) goto bad;
		t->nused = 0;
		if (!d->targets->have_linear && nused <= (int)(sizeof(t->used) / sizeof(t->used[0]))) {
			for (int i = 0; i < nused; i++) t->used[i] = used[i];
			t->nused = nused, t->tgen = g_tgt_gen + g_tgt_va_gen;
		}
	}
	NP(4);
	TargetsRefreshActive();
	NP(5);
	// The state the pictures are found in: the same as at the draw before?
	static uint64_t st[8];
	uint64_t        now[8];
	uint32_t        nok = 0, nnew = 0;
	uint16_t        ok[64], fresh[64];
	const bool      mok = MemoOkOn();
	MemoState(now);
	if (memcmp(st, now, sizeof(st))) {
		if (g_np > 0)
			for (int i = 0; i < 8; i++) g_iok_why[i] += st[i] != now[i];
		memcpy(st, now, sizeof(st)), g_iok_state++;
	}
	g_iok_asked += s->nimage;
	for (uint32_t i = 0; i < s->nimage; i++) {
		if (mok && hi[i].at - 1 < IMG_MEMO_SETS * IMG_MEMO_WAYS && g_iok[hi[i].at - 1] == MemoOk(hi[i].key, hi[i].ver) && MemoOkRight(&s->images[i], &hi[i])) {
			ok[nok++] = (uint16_t)i;
			continue;
		}
		const ImgMemo* const m = hi[i].key && hi[i].slot >= 0 && hi[i].slot < P4G_BIND_MAX ? ImgMemoFind(&s->images[i], hi[i].key, hi[i].sig) : NULL;
		if (m && MemoCheck()) {
			chk[nmiss] = m->kind, memcpy(chkd[nmiss], m->desc, 32);
			miss[nmiss++] = (uint16_t)i;
			continue;
		}
		if (!m) {
			chk[nmiss] = 0;
			if (g_np > 0) why[nmiss] = (uint8_t)g_np_why;
			miss[nmiss++] = (uint16_t)i, g_imemo_miss++;
			continue;
		}
		if (m->ver != hi[i].ver) memcpy(s->table + P4G_BIND_AT(hi[i].slot), m->desc, 32);
		else if ((m->kind == 2 || m->kind == 4) && (uint32_t)(m - g_imemo) == hi[i].at - 1) fresh[nnew++] = (uint16_t)i;
		g_imemo_hit++;
	}
	g_iok_n += nok, g_imemo_hit += nok;
	NP(6);
	// The memory it reads: looked up by the megabyte. One that is not known yet in this frame: range by range.
	int nb = s->nblock;
	for (int i = 0; i < nb; i++)
		if (!BlockFast(s->block[i])) nb = -1;
	if (nb < 0) {
		g_mfast_miss++;
		for (uint32_t i = 0; i <= nr; i++) {
			const uint64_t lo = i < nr ? hr[i].base : s->index_va, size = i < nr ? hr[i].size : s->index_size;
			Range one[1];
			int   n = 0;
			if (!size || MapFast(lo, size)) continue;
			if (AddRange(d, one, &n, lo, size, i < nr ? "guest binding" : "index buffer", err, errlen) ||
			    (n && RegisterMapRange(d, one[0].lo, one[0].hi - one[0].lo, true, err, errlen))) goto bad;
		}
	} else g_mfast_hit++;
	for (uint32_t i = 0; i < nr; i++) // all of them: one the game writes among those that are the GPU's own counts (OwnOnly)
		if (hr[i].size) DIRECT(hr[i].slot < 0 ? 'n' : 'b', hr[i].base, hr[i].size);
	if (s->index_size) DIRECT('i', s->index_va, s->index_size);
	NP(7);
	const bool blk = BlockOkOn();
	bool       plain = nb > 0 && blk;
#define RANGE_OK(b, n) (blk && (b) >> 20 == ((b) + (n) - 1) >> 20 && (b) >> 52 == 0 && BlockOk((uint32_t)((b) >> 20)))
	for (int i = 0; plain && i < nb; i++) plain = BlockOk(s->block[i]);
	if (plain && MemoCheckOn()) { // against the ranges themselves
		static uint64_t n, bad;
		CpEnsureDirtyIndex();
		for (uint32_t i = 0; i <= nr; i++) {
			const uint64_t lo = i < nr ? hr[i].base : s->index_va, size = i < nr ? hr[i].size : s->index_size;
			if (!size || (i < nr && hr[i].slot < 0)) continue;
			if ((VmPrefix(lo, size) < size || (i < nr && g_cp_dirty_n && CpDirtyAnyOverlap(lo, size))) && bad++ < 50)
				fprintf(stderr, "NATIVE-BLOCKS %#llx+%llu is not as its megabyte said\n", (unsigned long long)lo, (unsigned long long)size);
			if (!(++n & 0x3fffff)) fprintf(stderr, "NATIVE-BLOCKS %llu ranges checked, %llu not so\n", (unsigned long long)n, (unsigned long long)bad);
		}
	}
	if (g.cp_enabled && !plain) {
		CpEnsureDirtyIndex();
		if (g_cp_dirty_n)
			for (uint32_t i = 0; i < nr; i++)
				if (hr[i].slot >= 0 && hr[i].slot < P4G_BIND_MAX && hr[i].base && hr[i].size && hr[i].size <= 0xffffffffull && !RANGE_OK(hr[i].base, hr[i].size) && CpDirtyAnyOverlap(hr[i].base, hr[i].size))
					CpRangeBind(hr[i].base, hr[i].size, s->table + P4G_BIND_AT(hr[i].slot));
	}
	// Nothing may be read that the GPU has not mapped (see VmDraw).
	for (uint32_t i = 0; !plain && i < nr; i++)
		if (hr[i].size && hr[i].slot >= 0 && !RANGE_OK(hr[i].base, hr[i].size) && VmPrefix(hr[i].base, hr[i].size) < hr[i].size) SHORT_NO(3);
	if (!plain && s->index_size && VmPrefix(s->index_va, s->index_size) < s->index_size) SHORT_NO(4);
	NP(8);
	for (int k = 0; k < nmiss; k++) {
		static uint8_t _Alignas(64) tmp[P4G_TABLE_FLAT];
		const BcpsNativeImage* const im = &s->images[miss[k]];
		const uint32_t               snap = hi[miss[k]].snap;
		if (im->slot < 0 || im->slot >= P4G_BIND_MAX || im->written) SHORT_NO(5);
		uint8_t* const at = tmp + P4G_BIND_AT(im->slot);
		memset(at, 0, 32);
		Range rs[4];
		int   n = 0;
		if (im->base && (RegisterImage(d, im, snap != 0, true, rs, &n, err, errlen) || (n && RegisterMapRange(d, rs[0].lo, rs[0].hi - rs[0].lo, true, err, errlen)))) goto bad;
		if (snap) g_ok_lo = im->base & ~255ull, g_ok_hi = im->base + ((im->tiling.size + 4095) & ~4095ull);
		const uint64_t ns0 = g_np > 0 ? NpClock() : 0;
		const int      prc = PrepareImage(d, tmp, im, err, errlen);
		if (g_np > 0) g_np_why = im->tab ? 0 : why[k], NpImage(im, NpClock() - ns0, 0);
		g_ok_lo = g_ok_hi = 0;
		if (prc) goto bad;
		if (chk[k]) MemoChecked(im, chk[k], chkd[k], at);
		SnapImageAt(im, snap, tmp);
		if (!im->tab) VmImg(tmp, im->slot, "draw", d->vs_hash, d->ps_hash);
		memcpy(s->table + P4G_BIND_AT(im->slot), at, 32);
		g_short_miss++;
	}
	if (nok) { // something in between changed the state, or sent the batch away: these too are asked for in earnest
		MemoState(now);
		if (memcmp(st, now, sizeof(st))) {
			g_iok_again++;
			for (uint32_t k = 0; k < nok; k++) {
				const BcpsHotImage* const h = &hi[ok[k]];
				const ImgMemo* const      m = ImgMemoFind(&s->images[ok[k]], h->key, h->sig);
				if (!m) SHORT_NO(6);
				if (m->ver != h->ver) memcpy(s->table + P4G_BIND_AT(h->slot), m->desc, 32);
			}
		}
	}
	if (nmiss && g.batch.ndraws && (g.batch.ndraws >= (int)BATCH_SLOTS || g.batch.slot_used[slot])) SHORT_NO(6);
	NP(9);

	uint32_t* const slot_fence = (uint32_t*)(g.slots.cpu + (uint64_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE);
	memset(slot_fence, 0, 64); // the draw's fence and, at +0x20, the barrier's word
	NP(13);
	const bool     depth_writes = !d->depth_read_only;
	const uint64_t ib_off = g.batch.ib_bytes;
	uint32_t       bar[64];
	bool           barrier;
	const uint32_t nbar = DrawBars(bar, used, nused, depth_writes, NULL, slot, ib_off, &barrier);
	NP(14);
	// Right behind a draw of the same template, in the same submission: its state is there already.
	static struct { uint64_t id, seq, end; } last;
	const bool cont = last.id == t->id && last.seq == g.batch.seq && last.end == ib_off && ib_off > g_kick_off && !(bcps_live_bits & 1024);
	const uint32_t nstate = cont ? 0 : t->state, nw = (nbar + nstate + t->ntail + 7) & ~7u;
	if (ib_off + nw * 4 > g.ib.size) {
		SetErr(err, errlen, "draw IB does not fit the batch IB buffer");
		goto bad;
	}
	uint32_t* w = (uint32_t*)((uint8_t*)g.ib.cpu + ib_off);
	if (nbar) memcpy(w, bar, nbar * 4), w += nbar, g_nbarrier += barrier;
	if (nstate) {
		memcpy(w, t->ib, nstate * 4);
		if (g_hx.mode && t->vport) HxDraw(d->targets, t->ib, w, t->vp, s->num_indices, false);
		w += nstate;
	} else if (g_hx.mode && g_hx.at < g_hx.nseen) g_hx.seen[g_hx.at].n++;
	uint32_t tl[BCPS_TPL_TAIL + 8];
	memcpy(tl, t->ib + t->state, t->ntail * 4);
	tl[t->tab[0]] = tl[t->tab[1]] = (uint32_t)s->table_va;
	tl[t->fence] += slot * (uint32_t)P4G_SLOT_STRIDE;
	if (s->nw) tl[t->fence - 2] |= EopWb(); // what it wrote is for the processor, too
	uint32_t* const dw = tl + t->draw; // NUM_INSTANCES; INDEX_TYPE and DRAW_INDEX_2, or DRAW_INDEX_AUTO
	dw[1] = s->w[0];
	if (s->indexed) dw[4] = s->w[1], dw[6] = s->w[2], dw[7] = s->w[3], dw[8] = s->w[4], dw[9] = s->w[5];
	else dw[3] = s->w[1];
	uint32_t ntl = t->ntail;
	while ((nbar + nstate + ntl) & 7) tl[ntl++] = 0xffff1000u;
	memcpy(w, tl, ntl * 4);
	NP(15);

	static uint64_t fixed_seq; // the buffers every draw has, once in each batch
	static int      fixed_heap = -1;
	if (fixed_seq != g.batch.seq || fixed_heap != g_heap_nmore + (g_tab_bo.handle ? 100 : 0)) {
		fixed_seq = g.batch.seq, fixed_heap = g_heap_nmore + (g_tab_bo.handle ? 100 : 0);
		const uint32_t h[] = {g.ib.handle, g.slots.handle, g_arena.handle, g_snap_bo.handle, g.tess_ring.handle, g.gds.handle, g.nullimg.handle};
		for (size_t i = 0; i < sizeof(h) / 4; i++) BatchAddBoCat(h[i], 0);
		HeapUse();
	}
	if (nmiss || g_comp_used == g.target_gen) UniAddBos();
	for (int i = 0; i < nused; i++) BatchAddBoCat(used[i]->bo.handle, 1);
	BatchNoteUsed();
	for (int i = 0; i < g.ndyn; i++) BatchAddBoCat(g.dyn[i].handle, 6);
	if (g.batch.nbo >= BO_LIST_MAX || g.batch.ntgt + nused > BATCH_TGT_MAX) {
		SetErr(err, errlen, "too many BOs in the batch submission list");
		goto bad;
	}
	if (mok) {
		MemoState(now); // changed since: another number at the next draw, and these would not count anyway
		if (!memcmp(st, now, sizeof(st)))
			for (uint32_t k = 0; k < nnew; k++) g_iok[hi[fresh[k]].at - 1] = MemoOk(hi[fresh[k]].key, hi[fresh[k]].ver);
	}
	NP(16);
	if (DrawNoteRanges(used, nused, err, errlen)) goto bad;
	g.batch.ib_bytes += nw * 4;
	last.id = t->id, last.seq = g.batch.seq, last.end = g.batch.ib_bytes;
	DrawNoteWritten(d, used, nused, depth_writes);
	g.batch.slot_used[slot] = true;
	BatchDraw* const bd = &g.batch.draw[g.batch.ndraws++];
	bd->lane = 0;
	bd->op = g_op_seq, bd->slot = slot;
	GpuTs("draw", d->vs_hash, d->ps_hash, nused ? used[0] : NULL, (uint32_t)nused, barrier, nw);
	g.batch.dyn_end = g.ndyn;
	if (s->nw) {
		if (DrawWroteBufs(s->w_buf, (int)s->nw, err, errlen)) return -1;
		g_uav_epoch = g_epoch, g_uav_sync = g_sync, g_acq_seq = ~0ull;
		g_short_w++;
	}
	g_ds.valid = false;
	g.have_last = false;
	g.st.draws++;
	g_short_n++, g_short_cont += cont;
	NP(17);
	return KickBatch(err, errlen) ? -1 : 0;
no:
	return 1;
bad:
	if (!g.batch.ndraws) ClearDyn();
	return -1;
}

// ---------------------------------------------------------------------------------------------
// C6 live compute: compute-ring submission, read-only sampled images, written storage buffers/images.

#define C_SH_REG_BASE 0xb000u
#define C_COMPUTE_START_X 0xb810u
#define C_COMPUTE_NUM_THREAD_X 0xb81cu
#define C_COMPUTE_PGM_LO 0xb830u
#define C_COMPUTE_PGM_RSRC1 0xb848u
#define C_COMPUTE_RESOURCE_LIMITS 0xb854u
#define C_COMPUTE_STATIC_THREAD_MGMT_SE0 0xb858u
#define C_COMPUTE_TMPRING_SIZE 0xb860u
#define C_COMPUTE_STATIC_THREAD_MGMT_SE2 0xb864u
#define C_COMPUTE_PGM_RSRC3 0xb8a0u
#define C_COMPUTE_USER_DATA_0 0xb900u
#define C_PKT3_DISPATCH_DIRECT 0x15u
#define C_PKT3_SET_SH_REG 0x76u

typedef struct {
	uint32_t dw[256];
	uint32_t n;
} ComputeIb;

static void ComputeIbPush(ComputeIb* ib, uint32_t v) {
	if (ib->n >= sizeof(ib->dw) / sizeof(ib->dw[0])) return;
	ib->dw[ib->n++] = v;
}

static uint32_t ComputePkt3(uint32_t op, uint32_t body_dw) {
	return (3u << 30) | (((body_dw - 1u) & 0x3fffu) << 16) | (op << 8) | (1u << 1);
}

static void ComputeSetSh(ComputeIb* ib, uint32_t reg, const uint32_t* v, uint32_t n) {
	ComputeIbPush(ib, ComputePkt3(C_PKT3_SET_SH_REG, n + 1));
	ComputeIbPush(ib, (reg - C_SH_REG_BASE) / 4);
	for (uint32_t i = 0; i < n; i++) ComputeIbPush(ib, v[i]);
}

typedef struct {
	const BcpsNativeImage* img;
	int                    dyn;
	uint32_t               w, h, dz, pitch, bpe, mip, depth_arg;
	bool                   linear, single_mip;
	GcnTiling              tl;
} WriteImage;

// Does a mip of TL have exactly these elements? Then the threaded copies do the same as a loop over the texels.
static bool SameMipElems(const GcnTiling* tl, uint32_t mip, uint32_t depth_arg, uint32_t w, uint32_t h, uint32_t dz) {
	uint32_t ew, eh, ed;
	if (tl->block || mip >= tl->levels) return false;
	GcnMipElems(tl, mip, depth_arg, &ew, &eh, &ed);
	return ew == w && eh == h && ed == dz;
}

static int PrepareWriteImage(const BcpsNativeDraw* d, const BcpsNativeImage* img, uint8_t* table,
                             WriteImage* out, char* err, size_t errlen) {
	const uint32_t* t = img->sharp;
	const GcnTiling* tl = &img->tiling;
	CpGeom gm;
	if (CpParseWriteImage(d, img, &gm, err, errlen)) return -1;
	NBo sh_local;
	if (NewShadow(gm.bytes, &sh_local, err, errlen)) return -1;
	NBo* sh = &g.dyn[g.ndyn - 1];
	const uint8_t* src = (const uint8_t*)(uintptr_t)img->base;
	if (gm.linear) {
		const uint64_t moff = tl->mip_offset[gm.mip];
		const uint64_t row = (uint64_t)tl->mip_pitch[gm.mip] * gm.bpe;
		const uint64_t rows = tl->mip_height[gm.mip];
		for (uint32_t z = 0; z < gm.dz; z++)
			for (uint32_t y = 0; y < gm.h; y++) {
				const uint64_t src_off = moff + z * rows * row + (uint64_t)y * row;
				const uint64_t dst_off = z * gm.slice + (uint64_t)y * gm.pitch * gm.bpe;
				if (src_off + (uint64_t)gm.w * gm.bpe > tl->size ||
				    dst_off + (uint64_t)gm.w * gm.bpe > gm.bytes) {
					SetErr(err, errlen, "storage image slot %d: linear surface outside size", img->slot);
					return -1;
				}
				memcpy(sh->cpu + dst_off, src + src_off, (size_t)gm.w * gm.bpe);
			}
	} else if (!SameMipElems(tl, gm.mip, gm.depth_arg, gm.w, gm.h, gm.dz) ||
	           GatherParallel(tl, 0, gm.mip, gm.depth_arg, src, sh->cpu, gm.pitch, (size_t)gm.slice, NULL, 0)) {
		for (uint32_t z = 0; z < gm.dz; z++)
			for (uint32_t y = 0; y < gm.h; y++)
				for (uint32_t x = 0; x < gm.w; x++) {
					const uint32_t off = GcnTiledOffset(tl, gm.mip, x, y, z);
					if (off + gm.bpe > tl->size) {
						SetErr(err, errlen, "storage image slot %d: texel outside tiled image", img->slot);
						return -1;
					}
					memcpy(sh->cpu + z * gm.slice + ((uint64_t)y * gm.pitch + x) * gm.bpe, src + off, gm.bpe);
				}
	}
	FlushCpu(sh->cpu, sh->size);
	uint32_t desc[8];
	const char* why = BuildShadowDesc(t, gm.w, gm.h, gm.dz, sh->va, 0, desc);
	if (why) {
		SetErr(err, errlen, "storage image slot %d: %s", img->slot, why);
		return -1;
	}
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	out->img = img;
	out->dyn = g.ndyn - 1;
	out->w = gm.w;
	out->h = gm.h;
	out->dz = gm.dz;
	out->pitch = gm.pitch;
	out->bpe = gm.bpe;
	out->mip = gm.mip;
	out->depth_arg = gm.depth_arg;
	out->linear = gm.linear;
	out->single_mip = gm.single_mip;
	out->tl = *tl;
	return 0;
}

static void WriteBackImage(const WriteImage* wi) {
	const NBo* sh = &g.dyn[wi->dyn];
	const uint8_t* lin = sh->cpu;
	uint8_t* dst = (uint8_t*)(uintptr_t)wi->img->base;
	const uint64_t slice = (uint64_t)wi->pitch * wi->h * wi->bpe;
	GuestWrite gw;
	const uint64_t gsize = wi->tl.size ? wi->tl.size : slice * wi->dz;
	if (g.env_trace_writes)
		fprintf(stderr, "NATIVE-WRITE kind=wimg base=%#llx size=%llu dims=%ux%ux%u bpe=%u\n",
		        (unsigned long long)wi->img->base, (unsigned long long)gsize, wi->w, wi->h, wi->dz, wi->bpe);
	if (GuestWriteBegin(wi->img->base, gsize, &gw)) return;
	if (wi->linear) {
		const uint64_t moff = wi->tl.mip_offset[wi->mip];
		const uint64_t row = (uint64_t)wi->tl.mip_pitch[wi->mip] * wi->bpe;
		const uint64_t rows = wi->tl.mip_height[wi->mip];
		for (uint32_t z = 0; z < wi->dz; z++)
			for (uint32_t y = 0; y < wi->h; y++) {
				const uint64_t dst_off = moff + z * rows * row + (uint64_t)y * row;
				const uint64_t src_off = z * slice + (uint64_t)y * wi->pitch * wi->bpe;
				if (dst_off + (uint64_t)wi->w * wi->bpe > wi->tl.size) continue;
				memcpy(dst + dst_off, lin + src_off, (size_t)wi->w * wi->bpe);
			}
	} else if (!SameMipElems(&wi->tl, wi->mip, wi->depth_arg, wi->w, wi->h, wi->dz) ||
	           ScatterParallel(&wi->tl, wi->mip, wi->depth_arg, lin, wi->pitch, (size_t)slice, dst, NULL, 0)) {
		for (uint32_t z = 0; z < wi->dz; z++)
			for (uint32_t y = 0; y < wi->h; y++)
				for (uint32_t x = 0; x < wi->w; x++) {
					const uint32_t off = GcnTiledOffset(&wi->tl, wi->mip, x, y, z);
					if (off + wi->bpe > wi->tl.size) continue;
					memcpy(dst + off, lin + z * slice + ((uint64_t)y * wi->pitch + x) * wi->bpe, wi->bpe);
				}
	}
	GuestWriteEnd(&gw);
}

// A compute write of raw guest bytes [base, base+size) also updates any live target whose guest VA range
// overlaps it. Native targets live in their own BOs, so without this a compute fill (e.g. the title/loading
// clear buffer written every frame) would leave the render target BO stale while the Vulkan target sees the
// compute result.
static int SyncTargetsFromSourceEx(uint64_t base, uint64_t size, const uint8_t* src, uint32_t lin_w,
                                   uint32_t lin_h, uint32_t lin_bpe, char* err, size_t errlen) {
	if (!base || !size || !src || base + size < base) return 0;
	// Writes target BOs from the CPU. Only reached after the compute's own wait finalized the batch; kept as a
	// belt-and-braces guard for the dynamic async mode.
	CpPendingSync();
	const uint64_t lo = base, hi = base + size;
	for (int ti = 0; ti < g.ntargets_active; ti++) {
		NTarget* t = &g.targets[g.targets_active[ti]];
		if (!t->on || !t->guest_va || !t->bo.cpu) continue;
		const uint64_t tsz = TargetGuestSize(t);
		const uint64_t tlo = t->guest_va, thi = t->guest_va + tsz;
		const uint64_t a = tlo > lo ? tlo : lo;
		const uint64_t b = thi < hi ? thi : hi;
		if (a >= b) continue;
		const uint64_t toff = a - tlo;
		const uint64_t soff = a - base;
		if (toff + (b - a) > t->bo.size || soff + (b - a) > size) continue;
		// A full write whose source bytes are a single repeated texel is a clear: the native layout has
		// padding beyond the PS4 surface size, so replicate the pattern over the whole native BO instead of
		// leaving the padded tail as stale zeros.
		const double st0 = NowUs();
		bool uniform_full = toff == 0 && a == tlo && t->bpe && t->bpe <= 16 && t->content_size &&
		                    (b - a) == t->content_size;
		if (uniform_full) {
			const double uss0 = NowUs();
			uniform_full = UniformPatternParallel(src + soff, b - a, t->bpe);
			g_p_sync_scan_us += (uint64_t)(NowUs() - uss0);
			if (!uniform_full) g_p_sync_u_us += (uint64_t)(NowUs() - st0);
		}
		if (uniform_full) {
			const double usr0 = NowUs();
			const bool nt_done = RepeatPatternNT(t->bo.cpu, t->bo.size, src + soff, t->bpe);
			g_p_sync_rep_us += (uint64_t)(NowUs() - usr0);
			const double usf0 = NowUs();
			if (!nt_done) FlushCpu(t->bo.cpu, t->bo.size);
			g_p_sync_fl_us += (uint64_t)(NowUs() - usf0);
			g_p_sync_u_us += (uint64_t)(NowUs() - st0);
			g_p_sync_u_n++;
			g_p_sync_bytes += b - a;
		} else if (lin_w && lin_h && lin_bpe && (t->kind == 0 || (t->kind == 1 && !t->depth_stencil)) &&
		           t->sw_mode != 0 && t->width == lin_w && t->height == lin_h && t->bpe == lin_bpe && toff == 0 &&
		           a == tlo && (b - a) == t->content_size && src &&
		           (uint64_t)lin_w * lin_h * lin_bpe <= (b - a) && g.surface_tile_fn) {
			// A compute read-only buffer bound to a tiled live target was linearized before submission, so the
			// compute result written to this full target-sized range is the packed linear image. Lay it back
			// into the target's gfx10 addrlib layout (including the native BO's padding tail) instead of raw
			// copying guest-layout bytes or dropping the target.
			char terr[256] = "";
			const int tile_kind = t->kind == 1 ? 0 : 1;
			const double stf0 = NowUs();
			const int trc = g.surface_tile_fn(tile_kind, t->width, t->height, t->bpe, 0, src + soff, t->bo.cpu,
			                                  t->bo.size, terr, sizeof(terr));
			if (trc < 0) {
				SetErr(err, errlen, "compute target %#llx tile: %s", t->guest_va, terr[0] ? terr : "failed");
				return -1;
			}
			g_p_sync_tilefn_us += (uint64_t)(NowUs() - stf0);
			const double stfl0 = NowUs();
			if (trc != 2) FlushCpu(t->bo.cpu, t->bo.size);
			g_p_sync_tilefl_us += (uint64_t)(NowUs() - stfl0);
			g_p_sync_tile_us += (uint64_t)(NowUs() - st0);
			g_p_sync_tile_n++;
			g_p_sync_bytes += b - a;
		} else if (t->kind != 2 && t->sw_mode != 0) {
			// A tiled native target BO's gfx10 layout does not match raw guest bytes. If the compute write did
			// not come from a linearized live-target read that we can tile back, drop the target instead:
			// sampling falls back to guest memory and the next draw recreates the target.
			if (TraceDrops())
				fprintf(stderr,
				        "NATIVE-DROP kind=src target=%#llx base=%#llx size=%llu lin=%ux%u/%u t=%ux%u bpe=%u sw=%u\n",
				        (unsigned long long)t->guest_va, (unsigned long long)base, (unsigned long long)size,
				        lin_w, lin_h, lin_bpe, t->width, t->height, t->bpe, t->sw_mode);
			CacheDropViewsRange(t->guest_va, tsz);
			BoFree(&t->bo);
			memset(t, 0, sizeof(*t)), g_tgt_gen++;
			g_p_sync_drop_us += (uint64_t)(NowUs() - st0);
			g_p_sync_drop_n++;
			continue;
		} else {
			ParallelCopy(t->bo.cpu + toff, src + soff, (size_t)(b - a));
			FlushCpu(t->bo.cpu + toff, (size_t)(b - a));
			g_p_sync_copy_us += (uint64_t)(NowUs() - st0);
			g_p_sync_copy_n++;
			g_p_sync_bytes += b - a;
		}
		t->content_gen = ++g.content_gen;
		CacheDropViewsRangeKeep(t->guest_va, tsz);
	}
	return 0;
}

// Queue a GPU DMA fill of the whole target BO with a 32-bit repeated word as a pseudo-draw in the (empty) draw
// batch: a tiny IB (DMA_DATA chunks + the usual end-of-draw RELEASE_MEM fence) on a free slot, so every
// "target pending in batch" guard flushes it before CPU access. Returns true if queued, false = use the CPU fill.
static bool QueueGpuTargetFill(NTarget* t, const uint8_t* pat, uint32_t bpe) {
	if (!g.env_gpu_fill || !g.open || g.poisoned || g.batch.ndraws || g.ndyn) return false;
	uint32_t w;
	memcpy(&w, pat, 4);
	for (uint32_t o = 4; o < bpe; o += 4) {
		uint32_t x;
		memcpy(&x, pat + o, 4);
		if (x != w) return false;
	}
	const uint64_t va = t->bo.va, size = t->bo.size;
	if (!va || !size || (va & 3) || (size & 3) || va + size < va || !t->bo.handle) return false;
	const uint64_t nchunk = (size + (1ull << 20) - 1) >> 20;
	if (nchunk > 48) return false;
	if (g.batch.nbo > BO_LIST_MAX - 192 || g.batch.ntgt > BATCH_TGT_MAX - 24 || g.ndyn > DYN_MAX - 64) return false;
	uint32_t slot = SlotFind(-1);
	if (slot == BATCH_SLOTS || g.batch.ndraws >= (int)BATCH_SLOTS) return false;
	const uint64_t fence_va = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE;
	if (!g.slots.cpu || fence_va < g.slots.va || fence_va + 4 > g.slots.va + g.slots.size) return false;
	uint32_t ib[48 * 7 + 16];
	uint32_t n = 0;
	for (uint64_t off = 0; off < size; off += (1ull << 20)) {
		const uint64_t cb = size - off < (1ull << 20) ? size - off : (1ull << 20);
		const uint64_t dst = va + off;
		if (dst < va || dst + cb > va + size) return false; // address check: stay inside the target BO
		ib[n++] = (3u << 30) | (5u << 16) | (0x50u << 8); // DMA_DATA, 6 body dwords (count = body - 1)
		ib[n++] = (2u << 29) | (3u << 20) | (1u << 31);   // SRC_SEL=DATA, DST_SEL=DST_ADDR_TC_L2 (through GL2), CP_SYNC
		ib[n++] = w;
		ib[n++] = 0;
		ib[n++] = (uint32_t)dst;
		ib[n++] = (uint32_t)(dst >> 32);
		ib[n++] = (uint32_t)cb;
	}
	ib[n++] = (3u << 30) | (6u << 16) | (0x49u << 8); // RELEASE_MEM, 7 body dwords (count = body - 1)
	ib[n++] = 0x400500u | 0x14u;
	ib[n++] = 0x23000000u;
	ib[n++] = (uint32_t)fence_va;
	ib[n++] = (uint32_t)(fence_va >> 32);
	ib[n++] = 1;
	ib[n++] = 0;
	ib[n++] = 0;
	while (n % 8) ib[n++] = 0xFFFF1000u;
	const size_t ib_off = (size_t)g.batch.ib_bytes;
	const size_t ib_bytes = (size_t)n * 4;
	if (ib_off + ib_bytes + 64 * 1024 > g.ib.size || !g.ib.cpu) return false;
	if (!BatchNoteTarget(t->guest_va, TargetGuestSize(t))) return false;
	memcpy((uint8_t*)g.ib.cpu + ib_off, ib, ib_bytes);
	FlushCpu((uint8_t*)g.ib.cpu + ib_off, ib_bytes);
	uint32_t* const slot_fence = (uint32_t*)(g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE);
	*slot_fence = 0;
	FlushCpu(slot_fence, sizeof(uint32_t));
	BatchAddBoCat(g.ib.handle, 0);
	BatchAddBoCat(g.slots.handle, 0);
	if (g_snap_bo.handle) BatchAddBoCat(g_snap_bo.handle, 0);
	BatchAddBoCat(t->bo.handle, 1);
	if (g.batch.nbo >= BO_LIST_MAX) {
		// Cannot happen with an empty batch; leave a consistent (but harmless) state: the BO list is only
		// consumed when ndraws > 0, and we have not queued anything yet.
		return false;
	}
	g.batch.ib_bytes += ib_bytes;
	g.batch.slot_used[slot] = true;
	BatchDraw* bd = &g.batch.draw[g.batch.ndraws++];
	bd->lane = 0;
	bd->op = g_op_seq;
	bd->slot = slot;
	g.batch.dyn_end = g.ndyn;
	g_p_gpufill_n++;
	g_p_gpufill_bytes += size;
	return true;
}

// Fused guest flush + uniform target sync for a compute-written raw buffer that covers one live target.
// Copies the shadow result to guest memory while checking in the same pass whether the target prefix is a
// repeated texel pattern; a uniform full-target write then fills the native target BO without rescanning the
// source. Returns 1 if handled (dirty cleared), 0 to fall back to the old separate sync/flush path, or -1 on
// target-sync error.
static int CpFlushAndSyncTarget(CpBuf* e, uint32_t lin_w, uint32_t lin_h, uint32_t lin_bpe, char* err,
                                size_t errlen) {
	if (!e || !e->on || !e->dirty || e->direct || e->lin_img || !e->base || !e->size) return 0;
	if (g.cp_flush_mode != 2 && g.cp_flush_mode != 3) return 0;
	CpPendingSync(); // CPU write into a target BO (post-compute only; guard for the dynamic async mode)
	if (g.ndyn || g.batch.ndraws) return 0;
	NTarget* t = NULL;
	int overlaps = 0;
	const uint64_t lo = e->base, hi = e->base + e->size < e->base ? ~(uint64_t)0 : e->base + e->size;
	for (int ti = 0; ti < g.ntargets_active; ti++) {
		NTarget* c = &g.targets[g.targets_active[ti]];
		if (!c->on || !c->guest_va || !c->bo.cpu) continue;
		const uint64_t tsz = TargetGuestSize(c);
		if (c->guest_va < hi && lo < c->guest_va + tsz) {
			if (!t) t = c;
			overlaps++;
		}
	}
	if (overlaps != 1 || !t) return 0;
	const uint32_t bpe = t->bpe;
	if (!bpe || bpe > 16 || (bpe & (bpe - 1)) || e->base != t->guest_va || !t->content_size ||
	    t->content_size > e->size || t->bo.size < t->content_size)
		return 0;
	GuestWrite gw;
	gw.n = 0;
	const double fgw0 = NowUs();
	if (GuestWriteBegin(e->base, e->size, &gw)) return 0;
	g_p_fb_gw_us += (uint64_t)(NowUs() - fgw0);
	g_p_fb_gw_n++;
	const double fb0 = NowUs();
	const uint8_t* src = e->bo.cpu;
	uint8_t* dst = (uint8_t*)(uintptr_t)e->base;
	const bool uniform = CopyBackCheckParallel(dst, src, (size_t)e->size, src, bpe, (size_t)t->content_size);
	const double fb1 = NowUs();
	g_p_fb_raw_us += (uint64_t)(fb1 - fb0);
	g_p_fb_raw_n++;
	GuestWriteEnd(&gw);
	__sync_synchronize();
	e->dirty = false;
	if (e->size >= 65536) {
		e->clean_sig = MemoSig(src, e->size);
		e->clean_sig_valid = true;
	} else {
		e->clean_sig_valid = false;
	}
	CpDirtyChanged();
	g.st.cp_buf_flush++;
	g.cp_buf_flush++;
	if (!uniform) {
		if (SyncTargetsFromSourceEx(e->base, e->size, src, lin_w, lin_h, lin_bpe, err, errlen)) return -1;
		return 1;
	}
	if (QueueGpuTargetFill(t, src, bpe)) {
		g_p_sync_bytes += t->content_size;
		t->content_gen = ++g.content_gen;
		CacheDropViewsRangeKeep(t->guest_va, TargetGuestSize(t));
		return 1;
	}
	const double st0 = NowUs();
	const double usr0 = NowUs();
	const bool nt_done = RepeatPatternNT(t->bo.cpu, t->bo.size, src, bpe);
	g_p_sync_rep_us += (uint64_t)(NowUs() - usr0);
	const double usf0 = NowUs();
	if (!nt_done) FlushCpu(t->bo.cpu, t->bo.size);
	g_p_sync_fl_us += (uint64_t)(NowUs() - usf0);
	g_p_sync_u_us += (uint64_t)(NowUs() - st0);
	g_p_sync_u_n++;
	g_p_sync_bytes += t->content_size;
	t->content_gen = ++g.content_gen;
	CacheDropViewsRangeKeep(t->guest_va, TargetGuestSize(t));
	return 1;
}

// A dispatch or the game wrote over a target with several samples per pixel: nothing of it is in the game's memory and nothing comes from there,
// so it only stops being what lies there until it is drawn to again, which begins with a clear. The Order 1886 lends the
// memory of its main picture (25 MB) to a small one in every frame: dropped and made anew it cost 10 ms a frame.
static void TargetLost(NTarget* t) {
	if (!t->dead) t->dead = true, g_tgt_gen++, g_tkill++;
}

// A compute write changes guest bytes in [base, base+size): any cached sampled view, source-hash memo and live
// target overlapping that range is stale. Exact-base invalidation is not enough: a texture can be written
// through a sub-range and still be sampled/cached under its own base.
static void CacheDropRange(uint64_t base, uint64_t size) {
	CompForget(base, size);
	if (!base || !size) return;
	if (base + size < base) return;
	CpPendingSync(); // frees/retires target BOs the pending batch may render to (guard for the dynamic async mode)
	const uint64_t lo = base, hi = base + size;
	CacheDropViewsRange(base, size);
	// A live target whose guest VA range is touched is now stale: guest memory has the compute result.
	for (int i = 0; i < TARGET_MAX; i++) {
		NTarget* t = &g.targets[i];
		if (!t->on) continue;
		const uint64_t tsz = t->content_size ? t->content_size : (t->size ? t->size : 1);
		const uint8_t  hit = HasStencilPlane(t) ? TargetPlanes(t, base, size, false) : t->guest_va < hi && lo < t->guest_va + tsz ? NEWER_MAIN : 0;
		if (hit) {
			if (TraceDrops())
				fprintf(stderr, "NATIVE-DROP kind=range target=%#llx base=%#llx size=%llu\n",
				        (unsigned long long)t->guest_va, (unsigned long long)base,
				        (unsigned long long)size);
			// It keeps its place: drawn to again, it starts with what the memory holds then (TargetSyncIn). Making it anew in
			// every frame, as before, had everybody wait for the GPU.
			if (g.live_draw && t->samples > 1) {
				TargetLost(t);
				continue;
			}
			if (g.live_draw && TargetTileable(t)) {
				if (!t->dead && (hit & NEWER_MAIN)) t->dead = true, g_tgt_gen++;
				t->guest_newer |= hit;
				continue;
			}
			if (g.batch.ndraws > 0) RetireBo(&t->bo);
			else BoFree(&t->bo);
			memset(t, 0, sizeof(*t)), g_tgt_gen++;
		}
	}
}

// A compute storage-image write used to drop every live native target overlapping the guest range. With
// Vulkan off the next draw then recreated the target by seeding from shadPS4's Vulkan image, which is stale
// (the guest draws never populated it), losing the previous frame's native content. Update the live native
// target directly from CpImg's linear shadow instead: full-size writes tile straight back; a top-left
// sub-rectangle write is merged into a linearized copy of the current target before tiling back. Anything
// else keeps the old drop semantics.
static int SyncTargetsFromImageWrite(CpImg* im, char* err, size_t errlen) {
	if (!im || !im->base || !im->guest_size || im->base + im->guest_size < im->base) return 0;
	if (im->sw && AnyTargetOverlaps(im->base, im->guest_size) && !CpMakeLinear(im)) return 0;
	CpPendingSync(); // retiles into target BOs from the CPU (post-compute only; guard for the dynamic async mode)
	const double iwb0 = NowUs();
	const double idrop0 = NowUs();
	CacheDropViewsRange(im->base, im->guest_size);
	g_p_iwb_drop_us += (uint64_t)(NowUs() - idrop0);
	const uint64_t lo = im->base, hi = im->base + im->guest_size;
	for (int ti = 0; ti < g.ntargets_active; ti++) {
		NTarget* t = &g.targets[g.targets_active[ti]];
		if (!t->on) continue;
		const uint64_t tsz = t->content_size ? t->content_size : (t->size ? t->size : 1);
		if (!(t->guest_va < hi && lo < t->guest_va + tsz)) continue;
		bool updated = false;
		if (t->kind == 0 && im->bo.cpu && im->bo.size && im->dz == 1 && im->mip == 0 &&
		    t->guest_va == im->base && im->bpe == t->bpe && im->w && im->h && im->w <= t->width &&
		    im->h <= t->height && t->width && t->height && im->pitch >= im->w && g.surface_linear_fn &&
		    g.surface_tile_fn) {
			const uint64_t full = (uint64_t)t->width * t->height * t->bpe;
			const bool direct = im->w == t->width && im->h == t->height && im->pitch == im->w;
			char terr[256] = "";
			bool tile_nt = false;
			if (direct) {
				g_p_iwb_direct_n++;
				const double itile0 = NowUs();
				const int trc = g.surface_tile_fn(1, t->width, t->height, t->bpe, 0, im->bo.cpu, t->bo.cpu,
				                                  t->bo.size, terr, sizeof(terr));
				g_p_iwb_tile_us += (uint64_t)(NowUs() - itile0);
				if (trc < 0) {
					SetErr(err, errlen, "compute image target %#llx tile: %s", t->guest_va,
					       terr[0] ? terr : "failed");
					return -1;
				}
				tile_nt = trc == 2;
				if (tile_nt) g_p_iwb_nt_n++; else g_p_iwb_fb_n++;
				updated = true;
			} else {
				bool patched = false;
				if (g.surface_patch_fn) {
					const double ip0 = NowUs();
					const int prc = g.surface_patch_fn(1, t->width, t->height, t->bpe, im->w, im->h,
					                                   im->bo.cpu, im->pitch, t->bo.cpu, t->bo.size, terr,
					                                   sizeof(terr));
					g_p_iwb_patch_us += (uint64_t)(NowUs() - ip0);
					if (prc < 0) {
						SetErr(err, errlen, "compute image target %#llx patch: %s", t->guest_va,
						       terr[0] ? terr : "failed");
						return -1;
					}
					if (prc == 2) {
						g_p_iwb_patch_n++;
						g_p_iwb_nt_n++;
						tile_nt = true;
						updated = true;
						patched = true;
					}
				}
				if (!patched && full && full <= SIZE_MAX) {
					g_p_iwb_indirect_n++;
					const double ilin0 = NowUs();
					uint8_t* lin = (uint8_t*)malloc((size_t)full);
					if (!lin) {
						SetErr(err, errlen, "compute image target %#llx: out of memory", t->guest_va);
						return -1;
					}
					char lerr[256] = "";
					if (g.surface_linear_fn(1, t->width, t->height, t->bpe, t->width, t->height, t->bo.cpu,
					                        t->bo.size, lin, lerr, sizeof(lerr))) {
						free(lin);
						SetErr(err, errlen, "compute image target %#llx linearize: %s", t->guest_va,
						       lerr[0] ? lerr : "failed");
						return -1;
					}
					for (uint32_t y = 0; y < im->h; y++)
						memcpy(lin + (size_t)y * t->width * t->bpe,
						       (const uint8_t*)im->bo.cpu + (size_t)y * im->pitch * t->bpe,
						       (size_t)im->w * t->bpe);
					g_p_iwb_lin_us += (uint64_t)(NowUs() - ilin0);
					const double itile0 = NowUs();
					const int trc = g.surface_tile_fn(1, t->width, t->height, t->bpe, 0, lin, t->bo.cpu,
					                                  t->bo.size, terr, sizeof(terr));
					g_p_iwb_tile_us += (uint64_t)(NowUs() - itile0);
					if (trc < 0) {
						free(lin);
						SetErr(err, errlen, "compute image target %#llx tile: %s", t->guest_va,
						       terr[0] ? terr : "failed");
						return -1;
					}
					tile_nt = trc == 2;
					if (tile_nt) g_p_iwb_nt_n++; else g_p_iwb_fb_n++;
					free(lin);
					updated = true;
				}
			}
			if (updated) {
				if (!tile_nt) {
					const double ifl0 = NowUs();
					FlushCpu(t->bo.cpu, t->bo.size);
					g_p_iwb_flush_us += (uint64_t)(NowUs() - ifl0);
					g_p_iwb_flush_n++;
				}
				t->content_gen = ++g.content_gen;
				if (g.env_trace_target_sync)
					fprintf(stderr, "NATIVE-TARGET-SYNC guest=%#llx %ux%u bpe=%u image=%ux%u/%u\n",
					        (unsigned long long)t->guest_va, t->width, t->height, t->bpe, im->w, im->h,
					        im->pitch);
			}
		}
		if (!updated && g.live_draw && t->samples > 1) {
			TargetLost(t);
			continue;
		}
		if (!updated) {
			if (TraceDrops())
				fprintf(stderr,
				        "NATIVE-DROP kind=img target=%#llx imbase=%#llx guest=%llu im=%ux%u/%u bpe=%u dz=%u mip=%u "
				        "t=%ux%u sw=%u\n",
				        (unsigned long long)t->guest_va, (unsigned long long)im->base,
				        (unsigned long long)im->guest_size, im->w, im->h, im->pitch, im->bpe, im->dz, im->mip,
				        t->width, t->height, t->sw_mode);
			BoFree(&t->bo);
			memset(t, 0, sizeof(*t)), g_tgt_gen++;
		}
	}
	g_p_iwb_all_us += (uint64_t)(NowUs() - iwb0);
	g_p_iwb_n++;
	return 0;
}

// A guest range the compute touches is safe for the async flush when neither the pending draws (targets they
// render to, guest ranges they map, images they sample) nor any live native target overlaps it. The latter keeps
// the compute off the paths that linearize/patch a target BO from the CPU (RoLinearCache, partial-overlap
// shadows, SyncTargetsFromSourceEx), which read what the draws are still producing.
static bool AsyncRangeSafe(uint64_t base, uint64_t size) {
	if (!base) return true; // the prep loops skip a null base
	if (!size) size = 1;
	if (base + size < base) return false;
	if (BatchConflictMask(base, size)) return false;
	for (int i = 0; i < TARGET_MAX; i++) {
		const NTarget* t = &g.targets[i];
		if (!t->on || !t->guest_va) continue;
		if (RangeOverlap(base, size, t->guest_va, TargetGuestSize(t))) return false;
	}
	return true;
}

// Decide, before the draw batch is submitted, whether the compute can be ordered after it on the GPU instead of
// waiting for it on the CPU. Everything NativeComputeOnce validates before its first CPU use of guest memory is
// repeated here, so after an async submit no early return is left between the draws and the compute CS.
// With BCPS_NATIVE_CP_ASYNC_DYN only these structural checks apply (see the end of the function).
// Conservative by design: any doubt means the classic synchronous flush.
static bool ComputeAsyncFlushOk(const BcpsNativeCompute* c) {
	if (!g.env_cp_async_flush || !g.open || g.poisoned || g_pb.pending || !g.batch.ndraws) return false;
	if (!c || !c->table || !c->meta || !c->code || !c->code_dw || c->code_dw * 4 > 64 * 1024) return false;
	for (int i = 0; i < 3; i++) {
		if (!c->num_thread[i] || c->num_thread[i] > 1024 || c->start[i]) return false;
		if (!c->dim[i] || c->dim[i] > 65535u) return false;
	}
	if (((c->rsrc2 >> 1) & 0x1fu) != 2) return false;
	if (c->nimages < 0 || c->nwimages < 0 || c->nbuffers < 0) return false;
	// The compute IB goes behind the batch IB in g.ib (ComputeIb holds at most 1 KiB; checked again at the copy).
	if (g.batch.ib_bytes > g.ib.size || ((g.batch.ib_bytes + 255) & ~(uint64_t)255) + 4096 > g.ib.size) return false;
	// Guest-range dyn BOs (offline, non-cached maps) are userptr mappings at the guest VA itself; a compute that
	// maps the same VA again while the draws still own the old mapping would fail. Live draws use the map
	// cache instead, so this normally never triggers.
	for (int i = 0; i < g.batch.dyn_end && i < g.ndyn; i++)
		if (g.dyn[i].userptr) return false;
	// BCPS_NATIVE_CP_ASYNC_DYN: no range pre-check. Overlap with a live target or a pending range is not a
	// hazard for the GPU (the compute CS depends on the batch); the CPU-side accesses that would be one wait
	// for the batch where they happen (AsyncDynTargetRead and the cp-cache/FlushBatch guards).
	if (g.env_cp_async_dyn) return true;
	for (int bi = 0; bi < c->meta->nbind; bi++) {
		const P4gMetaBind* mb = &c->meta->bind[bi];
		if (mb->type != P4G_BIND_GUEST || mb->navail < 3) continue;
		const uint64_t base = (uint64_t)mb->words[0] | ((uint64_t)(mb->words[1] & 0xFFF) << 32);
		const uint32_t stride = (mb->words[1] >> 16) & 0x3FFF;
		const uint64_t size = P4gVBytes(mb->words);
		if (!AsyncRangeSafe(base, size)) return false;
	}
	for (int i = 0; i < c->nimages; i++)
		if (!AsyncRangeSafe(c->images[i].base, c->images[i].tiling.size)) return false;
	for (int i = 0; i < c->nwimages; i++)
		if (!AsyncRangeSafe(c->wimages[i].base, c->wimages[i].tiling.size)) return false;
	for (int i = 0; i < c->nbuffers; i++)
		if (!AsyncRangeSafe(c->buffers[i].base, c->buffers[i].size)) return false;
	return true;
}

static bool DimsOk(const uint32_t dim[3]) {
	return (uint64_t)dim[0] * dim[1] <= 1ull << 24 && (uint64_t)dim[0] * dim[1] * dim[2] <= 1ull << 24;
}
// Cached copies of guest bytes the CPU or an in-batch fill just replaced.
static void HleWrote(uint64_t base, uint64_t size) {
	for (int i = 0; i < g_cp_n; i++) {
		CpBuf* b = &g.cp_buf[i];
		if (b->on && !b->direct && RangeOverlap(base, size, b->base, b->size)) b->clean_sig_valid = false;
		CpImg* im = &g.cp_img[i];
		if (im->on && RangeOverlap(base, size, im->base, im->guest_size)) im->clean_sig_valid = false;
	}
	CacheDropViewsRangeKeep(base, size);
}
// ---------------------------------------------------------------------------------------------
// BCPS_NATIVE_CP_QUEUE=1: guest image dispatches queued inside the draw batch.
//
// A dispatch whose only outputs are storage images that the game rewrites every frame (same shadow entry seen in
// CPQ_RECUR consecutive frames by the classic path) runs as a pseudo-draw of the open batch: no batch flush, no
// wait, no immediate write-back. Its shadow stays dirty ("held") and later draws sample it directly. Held images
// reach guest memory at the frame end, or earlier when something overlapping needs the guest bytes. One-shot
// images never take this path: loading code can free and reuse their memory right after the completion signal,
// and a late write-back then corrupts the guest heap. As a second guard a held image is only written back if the
// guest bytes still have the signature they had when the dispatch was queued.

static bool CpqOn(void) {
	static int v = -1;
	if (v < 0) {
		const char* e = getenv("BCPS_NATIVE_CP_QUEUE");
		v = !(e && *e == '0');
	}
	return v && g.cp_enabled && g.cp_flush_mode == 2 && g.env_cp_shadow_read;
}

// Written again and again, and lately: it stays where it is.
static bool RollKeep(const CpImg* e) { return e->recur >= CPQ_RECUR && g_frame_no - e->seen_frame <= CPQ_GAP; }

// Called by the classic path for every storage image it wrote.
static void CpqSeen(CpImg* e) {
	if (e->seen_frame == g_frame_no) {
		e->burst++;
		return;
	}
	e->burst = 1;
	e->recur = g_frame_no - e->seen_frame <= CPQ_GAP ? e->recur + 1 : 0;
	e->seen_frame = g_frame_no;
}

// 1: queued, 0: take the classic path, -1: error.
// BCPS_NATIVE_TARGET_UAV=1: a compute shader that writes the whole view of a live colour target writes the target itself, in
// its own layout. The classic path wrote a linear copy, waited, put it into the target and 16 MB of it into guest memory.
static bool TargetUavOn(void) {
	static int v = -1;
	if (v < 0) v = getenv("BCPS_NATIVE_TARGET_UAV") && *getenv("BCPS_NATIVE_TARGET_UAV") == '1';
	return v == 1;
}
// Games lay several pictures over the same memory one after the other. Whoever wrote last owns it: a dispatch that
// covers a whole target makes the target dead, and drawing to a dead target makes what a dispatch left there old.
// "Covered" up to a quarter: two pictures of one place rarely have the same padding.
static bool RangeInside(uint64_t in, uint64_t in_size, uint64_t out, uint64_t out_size) {
	const uint64_t lo = in > out ? in : out, hi = in + in_size < out + out_size ? in + in_size : out + out_size;
	return hi > lo && (hi - lo) * 4 >= in_size * 3;
}
// Every target over the range lies inside it (KEEP apart).
static bool TargetsInside(uint64_t base, uint64_t size, const NTarget* keep) {
	for (int i = 0; i < g.ntargets_active; i++) {
		const NTarget* x = &g.targets[g.targets_active[i]];
		if (x == keep || !x->on || !x->guest_va || !TargetPlanes(x, base, size, false)) continue;
		if (TargetPlanes(x, base, size, true) != TargetAllPlanes(x)) return false;
	}
	return true;
}
static void TargetsKill(uint64_t base, uint64_t size, const NTarget* keep) {
	bool any = false;
	for (int i = 0; i < g.ntargets_active; i++) {
		NTarget* x = &g.targets[g.targets_active[i]];
		if (x == keep || !x->on || !x->guest_va || TargetPlanes(x, base, size, true) != TargetAllPlanes(x)) continue;
		x->dead = any = true, g_tkill++;
	}
	if (any) g_tgt_gen++;
	TargetsRefreshActive();
}
// Results of dispatches that something else covers: never written back. KEEP stays.
static void CpDiscardInside(uint64_t base, uint64_t size, const CpImg* keep) {
	bool any = false;
	CpEnsureDirtyIndex();
	if (!CpDirtyAnyOverlap(base, size)) return;
	for (int i = 0; i < g_cp_dirty_n; i++) {
		if (!g_cp_dirty_refs[i].kind) continue;
		CpImg* e = &g.cp_img[g_cp_dirty_refs[i].idx];
		if (!e->on || !e->dirty || !e->held || e == keep || !RangeInside(CpLo(e), CpLen(e), base, size)) continue;
		e->dirty = e->held = e->full_ok = false, e->clean_sig_valid = false, any = true, g_cpdrop++;
	}
	if (any) CpDirtyChanged();
}
static bool TargetSyncIn(NTarget* t); // false: not possible, nothing came
static bool TargetTileable(const NTarget* t);
static bool CpSyncOut(const BcpsNativeDraw* d, CpImg* e, char* err, size_t errlen);
// The result of a dispatch and a target are one and the same picture: place, layout and pixel size.
static bool SameTile(const GcnTiling* a, const GcnTiling* b) { return a->tile == b->tile || (a->array <= 1 && b->array <= 1); } // all linear ones are alike
static bool CpSamePicture(const CpImg* e, const NTarget* t) {
	return t->have_ps4_tl && e->base == t->guest_va && !e->mip && e->tl.layers <= 1 && e->dz <= 1 && e->bpe == t->bpe &&
	       e->tl.mip_pitch[0] == t->ps4_tl.mip_pitch[0] && SameTile(&e->tl, &t->ps4_tl);
}
// The target is a slice of an array that dispatches wrote (shadow cascades that are drawn and then blurred, every frame).
static bool CpSliceOf(const CpImg* e, const NTarget* t) {
	const uint64_t each = e->tl.layers > 1 ? e->tl.size / e->tl.layers : 0;
	return t->have_ps4_tl && !e->mip && e->tl.levels <= 1 && e->tl.layers > 1 && each && t->guest_va >= e->base && t->guest_va + t->ps4_tl.size <= e->base + e->tl.size &&
	       (t->guest_va - e->base) % each == 0 && e->bpe == t->bpe && e->tl.mip_pitch[0] == t->ps4_tl.mip_pitch[0] && SameTile(&e->tl, &t->ps4_tl);
}
static void TargetRevive(NTarget* t) {
	t->dead = false, g_tgt_gen++, g_trevive++;
	RTRACE(t->guest_va, TargetGuestSize(t), "op %llu revives %#llx kind=%u newer=%d\n", (unsigned long long)g_op_seq, (unsigned long long)t->guest_va, t->kind, t->guest_newer);
	TargetsRefreshActive();
	if (t->samples > 1) return; // nothing comes into it from the game's memory
	// A dispatch filled this very picture and the draw goes on top of it: the draw may blend or cover only a part, so it
	// starts with what the dispatch left, not with last frame's pixels.
	for (int i = 0; i < g_cp_n && TargetTileable(t); i++) {
		CpImg* e = &g.cp_img[i];
		const bool slice = e->on && e->dirty && e->held && CpSliceOf(e, t);
		if (!e->on || !e->dirty || !e->held || (!slice && !CpSamePicture(e, t))) continue;
		static const BcpsNativeDraw any;
		char                 err[256];
		if (!CpSyncOut(&any, e, err, sizeof(err))) continue;
		t->guest_newer |= NEWER_MAIN;
		g_cpunder++;
		// The other slices are in the game's memory now, or will be before anything that comes later: the array is read from
		// there and from the targets in it. Written back by the CPU it cost The Order 1886 a wait for the GPU and 32 MB a frame.
		if (slice) e->dirty = e->held = e->full_ok = false, e->clean_sig_valid = false, CpDirtyChanged();
	}
	CpDiscardInside(t->guest_va, TargetGuestSize(t), NULL);
	// A picture (a volume, an array) that is partly drawn over by one of another layout is no picture any more: engines reuse
	// the memory of what they are done with inside a frame. Saving the rest of it costs a copy, or a wait for the GPU. A slice
	// of it as the target has its layout; a level has not, so pictures with levels stay out of this.
	bool any = false;
	for (int i = 0; i < g_cp_n && t->have_ps4_tl; i++) {
		CpImg* e = &g.cp_img[i];
		if (!e->on || !e->dirty || !e->held || !RangeOverlap(t->guest_va, TargetGuestSize(t), CpLo(e), CpLen(e))) continue;
		if (e->single_mip || e->tl.levels > 1) continue;
		if (e->bpe == t->bpe && e->tl.mip_pitch[0] == t->ps4_tl.mip_pitch[0] && SameTile(&e->tl, &t->ps4_tl)) continue; // a part of the same one
		e->dirty = e->held = e->full_ok = false, e->clean_sig_valid = false, any = true, g_cpdrop++;
	}
	if (any) CpDirtyChanged();
	// What else lies there goes into the game's memory on the GPU. Engines pack their buffers so tightly that the padding of one
	// is the beginning of the next (The Order 1886: 128 KB of a shadow array): by the CPU that was a wait for the GPU and 32 MB
	// of tiling a frame.
	any = false;
	for (int i = 0; i < g_cp_n; i++) {
		CpImg*                      e = &g.cp_img[i];
		static const BcpsNativeDraw none;
		char                        err[256];
		if (!e->on || !e->dirty || !e->held || !RangeOverlap(t->guest_va, TargetGuestSize(t), CpLo(e), CpLen(e)) || !CpSyncOut(&none, e, err, sizeof(err))) continue;
		e->dirty = e->held = e->full_ok = false, e->clean_sig_valid = false, any = true;
	}
	if (any) CpDirtyChanged();
	CpFlushOverlapForRead(t->guest_va, TargetGuestSize(t), NULL, NULL);
	if (t->guest_newer) TargetSyncIn(t);
}
// What a live target shows goes into the game's memory, in the game's layout, on the GPU: raw reads of it that follow see the
// same bytes as on the PS4. false: not possible.
static bool TargetTile(const NTarget* t, TileItem* it) {
	const GcnTiling* tl = &t->ps4_tl;
	if (!t->have_ps4_tl || t->kind > 1 || !t->bo.handle || tl->bits != t->bpe * 8 || tl->layers > 1) return false;
	const uint32_t w = t->width < tl->mip_pitch[0] ? t->width : tl->mip_pitch[0], h = t->height < tl->mip_height[0] ? t->height : tl->mip_height[0];
	return TileParOf(tl, tl->array <= 1, 0, 0, w, h, &it->p) && BlitDesc(t->bo.va, t->width, t->height, 1, 0, t->sw_mode, t->bpe, it->img);
}
static bool TargetTileable(const NTarget* t) {
	TileItem it;
	return TargetTile(t, &it);
}
static uint64_t TargetMemSize(const NTarget* t) { return t->have_ps4_tl && t->ps4_tl.size ? t->ps4_tl.size : TargetGuestSize(t); }
static bool TargetStencilTile(const NTarget* t, TileItem* it) {
	const GcnTiling* tl = &t->st_tl;
	if (!t->depth_stencil || !t->have_st_tl || !t->stencil_va || tl->bits != 8) return false;
	const uint32_t w = t->width < tl->mip_pitch[0] ? t->width : tl->mip_pitch[0], h = t->height < tl->mip_height[0] ? t->height : tl->mip_height[0];
	return TileParOf(tl, false, 0, 0, w, h, &it->p) && BlitDesc(t->bo.va + t->stencil_off, t->width, t->height, 1, 0, t->stencil_sw, 1, it->img);
}
static bool TargetMemHit(const NTarget* t, uint64_t base, uint64_t size) {
	return RangeOverlap(base, size, t->guest_va, TargetMemSize(t)) || (t->have_st_tl && t->stencil_va && RangeOverlap(base, size, t->stencil_va, t->st_tl.size));
}
static bool TargetSyncOut(const BcpsNativeDraw* d, NTarget* t, char* err, size_t errlen) {
	TileItem it;
	if (t->mem_gen == t->content_gen) return true;
	RNOTE(t->guest_va, t->ps4_tl.size);
	RTRACE(t->guest_va, t->ps4_tl.size, "op %llu frame %llu written back: %#llx+%#llx kind %u, used in %llu\n", (unsigned long long)g_op_seq, (unsigned long long)g_frame_no,
	       (unsigned long long)t->guest_va, (unsigned long long)t->ps4_tl.size, t->kind, (unsigned long long)t->use_frame);
	if (!TargetTile(t, &it) || !GuestOutMapGen(d, t->guest_va, t->ps4_tl.size, t->content_gen, err, errlen) || !TileQueue(true, t->guest_va, t->ps4_tl.size, &it, 1)) {
		g_sync_no++;
		return false;
	}
	if (!(t->guest_newer & NEWER_STENCIL) && TargetStencilTile(t, &it) &&
	    (!GuestOutMapGen(d, t->stencil_va, t->st_tl.size, t->content_gen, err, errlen) || !TileQueue(true, t->stencil_va, t->st_tl.size, &it, 1))) {
		BlitNoteTarget(t);
		g_sync_no++;
		return false;
	}
	BlitNoteTarget(t);
	t->mem_gen = t->content_gen;
	g_sync_out++;
	static uint64_t late;
	if (t->use_frame < g_frame_no && (++late <= 20 || late % 10000 == 0))
		fprintf(stderr, "NATIVE-LATE-OUT frame %llu: a target of frame %llu goes to the game's memory %#llx+%#llx, %llu times so far\n", (unsigned long long)g_frame_no, (unsigned long long)t->use_frame,
		        (unsigned long long)t->guest_va, (unsigned long long)t->ps4_tl.size, (unsigned long long)late);
	return true;
}
static bool TargetSyncIn(NTarget* t) {
	static const BcpsNativeDraw any;
	char          err[256];
	TileItem      it;
	const uint8_t want = t->guest_newer & TargetAllPlanes(t);
	const bool    same = t->mem_gen == t->content_gen;
	RTRACE(t->guest_va, TargetGuestSize(t), "op %llu planes %u of %#llx come from memory (st %d %#llx)\n", (unsigned long long)g_op_seq, want, (unsigned long long)t->guest_va, HasStencilPlane(t),
	       (unsigned long long)t->stencil_va);
	t->guest_newer = 0;
	if (!want) return true;
	if (!BlitOn()) goto no;
	if ((want & NEWER_MAIN) && (!TargetTile(t, &it) || RegisterMapRange(&any, t->guest_va, t->ps4_tl.size, true, err, sizeof(err)) ||
	                            !TileQueue(false, t->guest_va, t->ps4_tl.size, &it, 1)))
		goto no;
	if (want & NEWER_STENCIL) {
		for (int i = 0; i < g_cp_n; i++) { // a dispatch wrote the plane as a picture: its result still lies in our copy
			CpImg* e = &g.cp_img[i];
			if (e->on && e->dirty && e->held && e->base == t->stencil_va && e->bpe == 1) (void)CpSyncOut(&any, e, err, sizeof(err));
		}
		if (!TargetStencilTile(t, &it) || RegisterMapRange(&any, t->stencil_va, t->st_tl.size, true, err, sizeof(err)) ||
		    !TileQueue(false, t->stencil_va, t->st_tl.size, &it, 1)) {
			if (want == NEWER_STENCIL) goto no;
			g_sync_no++;
		}
	}
	BatchAddBoCat(t->bo.handle, 1);
	(void)BatchNoteTarget(t->guest_va, TargetGuestSize(t));
	if (want & NEWER_MAIN) {
		t->mem_gen = t->content_gen = ++g.content_gen;
	} else { // the depth is as before
		if (t->z_same != t->content_gen) t->z_gen = t->content_gen;
		t->content_gen = t->z_same = ++g.content_gen;
		if (same) t->mem_gen = t->content_gen;
	}
	g_sync_in++;
	return true;
no:
	g_sync_no++;
	return false;
}
// The same for the result of a dispatch that lies in a linear picture of ours.
// All slices of a linear copy, some at a time: volumes and shadow arrays have up to CP_SLICES of them.
#define CP_SLICES 256
static bool CpTileAll(bool out, CpImg* e) {
	TileItem it[BLIT_ITEMS_MAX];
	for (int pass = 0; pass < 2; pass++) // first whether everything can be done
		for (uint32_t z = 0; z < e->dz; z += BLIT_ITEMS_MAX) {
			const uint32_t n = e->dz - z < BLIT_ITEMS_MAX ? e->dz - z : BLIT_ITEMS_MAX;
			for (uint32_t i = 0; i < n; i++)
				if (!TileParOf(&e->tl, e->linear, e->mip, z + i, e->w, e->h, &it[i].p) ||
				    !CpSliceDesc(e, z + i, it[i].img))
					return false;
			if (pass && !TileQueue(out, e->base, e->tl.size, it, (int)n)) return false;
		}
	return true;
}
static bool CpTileShape(const CpImg* e) {
	return e->dz && e->dz <= CP_SLICES && e->bpe && e->bo.handle && e->pitch == (e->pitch * e->bpe + 255u) / 256u * 256u / e->bpe;
}
static bool CpTileCan(const CpImg* e) {
	TilePar  p;
	uint32_t img[8];
	return CpTileShape(e) && TileParOf(&e->tl, e->linear, e->mip, 0, e->w, e->h, &p) && TileParOf(&e->tl, e->linear, e->mip, e->dz - 1, e->w, e->h, &p) &&
	       CpSliceDesc(e, 0, img);
}
static bool CpOnceOn(void) { // BCPS_NATIVE_CP_ONCE=0: pictures that are not written every frame take the way of their own
	static int v = -1;
	if (v < 0) v = !(getenv("BCPS_NATIVE_CP_ONCE") && *getenv("BCPS_NATIVE_CP_ONCE") == '0');
	return v;
}
static bool CpSyncOut(const BcpsNativeDraw* d, CpImg* e, char* err, size_t errlen) {
	SLOW_SCOPE("sync-out", e->guest_size >> 10);
	if (e->out_gen == e->wgen && e->wgen) return true;
	if (!e->held || !CpTileShape(e)) return false;
	// Of an earlier frame, and the game has put something else there since: that is what whoever asks finds there.
	if (e->seen_frame != g_frame_no && CpReused(e)) return true;
	const uint64_t keep = e->hold_sig;
	e->full_ok = false, e->full_from = g_frame_no + 8;
	CpUse(e);
	if (!GuestOutMapGen(d, CpLo(e), CpLen(e), e->wgen, err, errlen) || RegisterMapRange(d, e->base, e->tl.size, true, err, errlen) || !e->on || !e->dirty || !CpTileAll(true, e)) {
		g_sync_no++;
		return false;
	}
	e->hold_sig = keep;
	CpUse(e);
	BatchAddBoCat(e->bo.handle, 5);
	e->pend_seq = e->out_seq = g.batch.seq;
	e->out_gen = e->wgen;
	g_cp_put[e - g.cp_img] = true;
	g_sync_out++;
	return true;
}
// And back: a dispatch is going to change parts of a picture whose newest pixels are in the game's memory.
static bool CpSyncIn(const BcpsNativeDraw* d, CpImg* e, char* err, size_t errlen) {
	SLOW_SCOPE("sync-in", e->guest_size >> 10);
	if (!CpTileShape(e)) return false;
	if (RegisterMapRange(d, e->base, e->tl.size, true, err, errlen) || !e->on || !CpTileAll(false, e)) {
		g_sync_no++;
		return false;
	}
	CpUse(e);
	BatchAddBoCat(e->bo.handle, 5);
	e->pend_seq = g.batch.seq;
	g_sync_in++;
	return true;
}
// A queued dispatch is about to read or write the game's memory as plain bytes. What lies there only in our copies goes there
// first; what it writes over is no longer valid. GONE gets the targets that die with the write. false: not possible.
// FILLS: every byte of the range is written.
// A written buffer that is a picture: it starts where the target starts, holds all of it and little else, and the dispatch has
// threads enough to fill it (a thread may write a vector, or several elements). The game clears the picture that way, and what
// it leaves in the memory is what the next draw into the target starts with. The old pixels are never written out for it: the
// memory may be another thing's by now, with data the CPU put there. BCPS_NATIVE_PIC_WRITE=0: as before, a target of an
// earlier frame came back with its old pixels.
static bool g_raw_much; // PartTry to RawReady, for one call: the threads are enough for the buffer
static uint64_t g_picw;
static uint8_t PictureWritten(const NTarget* t, uint64_t base, uint64_t size) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_PIC_WRITE") && *getenv("BCPS_NATIVE_PIC_WRITE") == '0');
	if (!on || (base != t->guest_va && !(HasStencilPlane(t) && base == t->stencil_va))) return 0;
	const uint8_t covers = TargetPlanes(t, base, size, true);
	return covers && size <= 2 * TargetMemSize(t) && TargetTileable(t) ? covers : 0;
}
// A buffer over a whole heap: the shader picks what it touches in there (streaming moves its pieces with such copies), and dozens
// of pictures lie below it. Only one drawn in this very frame counts as being there: the memory of any other may have been given
// back and hold the game's own data by now, also when something still samples the target.
static bool RawWide(const NTarget* t, uint64_t size) { return size >= (32ull << 20) && size >= 8 * TargetMemSize(t); }
static uint64_t g_rawno[5]; // why not, the target and the range of the last refusal
#define NO(w, t) do { g_rawno[0] = (w), g_rawno[1] = (t), g_rawno[2] = base, g_rawno[3] = size, g_rawno[4] = written; return false; } while (0)
static bool RawReady(const BcpsNativeDraw* d, uint64_t base, uint64_t size, bool written, bool fills, NTarget** gone, int* ngone, int max, char* err, size_t errlen) {
	SLOW_SCOPE("raw-kb", size >> 10);
	const bool much = g_raw_much;
	g_raw_much = false;
	for (int pass = 0; pass < 2; pass++) // first whether everything can be done
		for (int i = 0; i < g.ntargets_active; i++) {
			NTarget* t = &g.targets[g.targets_active[i]];
			if (!t->on || !t->guest_va || t->dead || !TargetMemHit(t, base, size)) continue;
			// Not touched for a while: the memory belongs to something else by now, and the bytes there are the ones that count.
			const bool wide = RawWide(t, size);
			const bool old = wide ? t->content_gen <= g_frame_gen : t->use_frame + (written ? 0 : 2) < g_frame_no;
			TileItem   it;
			const uint8_t covers = fills ? TargetPlanes(t, base, size, true) : 0;
			// Several samples a pixel: such a picture never goes to the game's memory (TargetLost), so there is nothing to put there
			// before something else is written over it. It only steps aside, with its pixels.
			const bool lost = written && !wide && t->samples > 1;
			// A few bytes below a picture are no part of it: the game uses the memory for something else (a counter, a label), and
			// the picture must not be written over that. Its pixels stay with the target.
			const bool few = written && size <= 4096 && size * 16 <= TargetMemSize(t);
			if (written && (covers || (!old && !few)) && TargetPlanes(t, base, size, false) == NEWER_STENCIL && TargetStencilTile(t, &it)) {
				// The stencil alone: the depth stays what it is. All of it, whenever it was drawn: nothing is written back for that. A
				// part of it: only if the target was in use in this frame. Else the memory is something else's: this wrote a depth
				// buffer of 480 frames ago over the headers of the game's allocator (Bloodborne, loading after a death, 2026-12-26).
				if (!pass && !covers && t->mem_gen != t->content_gen && !TargetTile(t, &it)) NO(1, t->guest_va);
				if (!pass) continue;
				if (!covers && !TargetSyncOut(d, t, err, errlen)) return false;
				t->guest_newer |= NEWER_STENCIL;
				continue;
			}
			if (!pass) {
				if (!old && !lost && !(written && size <= 4096) && t->mem_gen != t->content_gen && !TargetTile(t, &it)) NO(2, t->guest_va);
				if (old && !written && !wide) NO(3, t->guest_va); // or it is a picture that is kept for long: the classic path reads that one
				if (written && *ngone >= max) NO(7, t->guest_va);
				continue;
			}
			const uint8_t pic = much && old && written && !fills ? PictureWritten(t, base, size) : 0;
			RTRACE(t->guest_va, TargetMemSize(t), "op %llu frame %llu raw %#llx+%#llx written=%d wide=%d old=%d few=%d fills=%d over %#llx: used in %llu, gen %llu mem %llu frame's %llu, by %p\n",
			       (unsigned long long)g_op_seq, (unsigned long long)g_frame_no, (unsigned long long)base, (unsigned long long)size, written, wide, old, few, fills, (unsigned long long)t->guest_va,
			       (unsigned long long)t->use_frame, (unsigned long long)t->content_gen, (unsigned long long)t->mem_gen, (unsigned long long)g_frame_gen, __builtin_return_address(0));
			if (!old && !few && !lost && !TargetSyncOut(d, t, err, errlen)) NO(4, t->guest_va);
			if (written) {
				if (pic) t->guest_newer |= pic, g_picw++;
				if (TargetTile(t, &it)) t->guest_newer |= covers;
				if (*ngone >= max) NO(7, t->guest_va);
				bool known = false;
				for (int k = 0; k < *ngone; k++) known |= gone[k] == t;
				if (!known) gone[(*ngone)++] = t;
			}
		}
	if (!CpDirtyOverlap(base, size)) return true;
	// Each one lets those that are older than it, and share its memory, go first (CpGiveWay).
	for (int i = 0; i < g_cp_n; i++) {
		const CpBuf* b = &g.cp_buf[i];
		if (b->on && b->dirty && !b->direct && RangeOverlap(base, size, b->base, b->size)) NO(5, b->base);
		CpImg* e = &g.cp_img[i];
		if (e->on && e->dirty && RangeOverlap(base, size, CpLo(e), CpLen(e)) && !CpSyncOut(d, e, err, errlen)) NO(6, e->base);
	}
	return true;
}
#undef NO
// The PS4's depth unit keeps the least and the greatest depth of every 8x8 pixels in the HTILE surface, and games read that as
// plain memory: a pyramid for occlusion culling, a cheap small depth picture. Our depth surface has none, so the words are
// made from the depth itself, on the GPU, right before something reads them (BCPS_NATIVE_HTILE=0: never).
static uint64_t g_htile_n, g_htile_no;
static uint64_t HtileSize(const NTarget* t) { return (uint64_t)((t->width + 511) / 512) * ((t->height + 511) / 512) * 16384; }
bool bcps_native_is_target(uint64_t base, uint64_t size) {
	TargetsRefreshActive();
	for (int i = 0; i < g.ntargets_active; i++) {
		const NTarget* t = &g.targets[g.targets_active[i]];
		if (!t->on || t->dead || !t->guest_va) continue;
		if (base >= t->guest_va && base + size <= t->guest_va + TargetGuestSize(t)) return true;
		if (HasStencilPlane(t) && base >= t->stencil_va && base + size <= t->stencil_va + t->st_tl.size) return true;
		if (t->htile_va && base >= t->htile_va && base + size <= t->htile_va + HtileSize(t)) return true;
	}
	return false;
}
static void HzMetaOut(void) { // the depth unit's own cache of HTILE goes to memory; the barrier behind it waits for that
	if ((g.batch.ib_bytes & 31) || g.batch.ib_bytes + 32 > g.ib.size) return;
	const uint32_t pk[8] = {3u << 30 | 0x46u << 8, 0x2C, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u};
	memcpy((uint8_t*)g.ib.cpu + g.batch.ib_bytes, pk, sizeof(pk));
	FlushCpu((uint8_t*)g.ib.cpu + g.batch.ib_bytes, sizeof(pk));
	g.batch.ib_bytes += sizeof(pk);
}
static bool HtileOut(const BcpsNativeDraw* d, NTarget* t, char* err, size_t errlen) {
	static const CsProg pr = {kHtileCode, sizeof(kHtileCode) / 4, {HTILE_RSRC1, HTILE_RSRC2, HTILE_RSRC3}, "htile"};
	static const CsProg hw = {kHwhtileCode, sizeof(kHwhtileCode) / 4, {HWHTILE_RSRC1, HWHTILE_RSRC2, HWHTILE_RSRC3}, "hwhtile"};
	const bool own = t->hz_off && t->hz_gen == t->content_gen && !t->hz_loose; // the depth unit has them already
	const uint64_t size = HtileSize(t);
	uint32_t tab[41] = {0}, wh[1][2] = {{(t->width + 7) / 8, (t->height + 7) / 8}};
	if ((t->bpe != 2 && t->bpe != 4) || (t->have_ps4_tl && t->ps4_tl.pipe != GCN_P8_32x32_8x16 && t->ps4_tl.pipe != GCN_P8_32x32_16x16) ||
	    (!own && !BlitDesc(t->bo.va, t->width, t->height, 1, 0, t->sw_mode, t->bpe, tab)))
		return false;
	g_ndraw_maps = 0;
	NextCpGen();
	NextTargetGen();
	if (!GuestOutMap(d, t->htile_va, size, err, errlen)) return false;
	RawBufferDesc(t->htile_va, size, tab + 8);
	if (own) RawBufferDesc(t->bo.va + t->hz_off, t->size - t->hz_off, tab), HzMetaOut();
	const uint32_t par[9] = {wh[0][0], wh[0][1], t->width, t->height, wh[0][0], t->htile_flags, t->bpe, 0, (uint32_t)(size / 4)};
	tab[16] = 128, tab[18] = sizeof(par);
	tab[24] = 2u | 2u << 3 | 2u << 6; // nearest pixel, to the edge
	memcpy(tab + 32, par, sizeof(par));
	const int  prep = g_prep_slot;
	const bool ok = CsQueue(own ? &hw : &pr, tab, sizeof(tab), sizeof(tab), 64, (const uint32_t(*)[2])wh, 1) > 0;
	g_prep_slot = prep;
	if (!ok) return false;
	MapsJoin(t->htile_va, size);
	(void)BatchNoteTarget(t->htile_va, size), GWrite(t->htile_va, size);
	BlitNoteTarget(t);
	t->htile_gen = t->content_gen;
	g_htile_n++;
	return true;
}
// Something is about to read these bytes. 0: fine, -1: error.
static bool PartRoom(char* err, size_t errlen, int* rc);
// The targets whose HTILE in the game's memory is older than what was drawn into them.
static int HtileLate(const int** list) {
	static uint64_t seen[3] = {~0ull};
	static int      late[TARGET_MAX], n;
	TargetRanges();
	const uint64_t now[3] = {g.content_gen, g_tgt_gen + g_tgt_va_gen, g_htile_n};
	if (memcmp(now, seen, sizeof(now))) {
		memcpy(seen, now, sizeof(now)), n = 0;
		for (int i = 0; i < g_nthtile; i++)
			if (g.targets[g_thtile[i]].htile_gen != g.targets[g_thtile[i]].content_gen) late[n++] = g_thtile[i];
	}
	*list = late;
	return n;
}
static int HtileReady(const BcpsNativeDraw* d, uint64_t base, uint64_t size, char* err, size_t errlen) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_HTILE") && *getenv("BCPS_NATIVE_HTILE") == '0');
	if (!on || !base || !size) return 0;
	TargetRanges();
	if (base >= g_thtile_hi || base + size <= g_thtile_lo) return 0;
	const int* list;
	const int  nlate = HtileLate(&list);
	if (!nlate) return 0;
	int late[TARGET_MAX];
	memcpy(late, list, (size_t)nlate * sizeof(int));
	for (int i = 0; i < nlate; i++) {
		NTarget* t = &g.targets[late[i]];
		if (!t->on || !t->htile_va || t->kind != 1 || t->dead || t->htile_gen == t->content_gen || t->use_frame + 2 < g_frame_no ||
		    !RangeOverlap(base, size, t->htile_va, HtileSize(t)))
			continue;
		int rc;
		if (!PartRoom(err, errlen, &rc) || !HtileOut(d, t, err, errlen)) {
			if (rc) return -1;
			if (!g_htile_no++) fprintf(stderr, "NATIVE-HTILE not made: %#llx %ux%u: %s\n", (unsigned long long)t->guest_va, t->width, t->height, err);
			err[0] = 0;
		}
	}
	return 0;
}
static int HtileReadyCompute(const BcpsNativeCompute* c, char* err, size_t errlen) {
	if (!g_htile_any || !c || !c->meta) return 0;
	const BcpsNativeDraw d = {.readable = c->readable, .readable_user = c->readable_user};
	TargetsRefreshActive();
	for (int i = 0; i < c->meta->nbind; i++) {
		const P4gMetaBind* mb = &c->meta->bind[i];
		if (mb->type != P4G_BIND_GUEST || !mb->has_sharp || mb->navail < 3) continue;
		const uint32_t st = (mb->words[1] >> 16) & 0x3FFF;
		if (HtileReady(&d, (uint64_t)mb->words[0] | (uint64_t)(mb->words[1] & 0xFFF) << 32, P4gVBytes(mb->words), err, errlen)) return -1;
	}
	for (int i = 0; i < c->nimages; i++)
		if (HtileReady(&d, c->images[i].base, c->images[i].tiling.size, err, errlen)) return -1;
	return 0;
}
// The game fills memory whose target is out of use for now (something else lay there): used again, the target starts with that.
static void DeadFilled(uint64_t base, uint64_t size, bool whole) {
	TileItem it;
	for (int i = 0; i < g_ntdead; i++) {
		NTarget* t = &g.targets[g_tdead[i]];
		const uint8_t covers = !(t->on && t->dead && t->guest_va) ? 0 : whole ? TargetPlanes(t, base, size, true) : PictureWritten(t, base, size);
		if (covers && TargetTile(t, &it)) t->guest_newer |= covers;
	}
}
static void RawWrote(uint64_t base, uint64_t size) { // results of dispatches under the bytes just written
	bool any = false;
	for (int i = 0; i < g_cp_n; i++) {
		CpImg* e = &g.cp_img[i];
		if (!e->on || !e->dirty || !RangeOverlap(base, size, CpLo(e), CpLen(e))) continue;
		e->dirty = e->held = e->full_ok = false, e->clean_sig_valid = false, any = true;
	}
	if (any) CpDirtyChanged();
	for (int i = 0; i < TARGET_MAX && RangeTrace(base, size); i++) {
		const NTarget* t = &g.targets[i];
		if (t->on && TargetPlanes(t, base, size, false))
			fprintf(stderr, "NATIVE-RT  target %#llx %ux%ux%u kind %u dead %d newer %u ds %d st %d %#llx size %#llx planes %u\n", (unsigned long long)t->guest_va, t->width, t->height, t->bpe, t->kind,
			        t->dead, t->guest_newer, t->depth_stencil, t->have_st_tl, (unsigned long long)t->stencil_va, (unsigned long long)TargetGuestSize(t), TargetPlanes(t, base, size, true));
	}
	RNOTE(base, size);
	RTRACE(base, size, "op %llu raw written %#llx+%#llx\n", (unsigned long long)g_op_seq, (unsigned long long)base, (unsigned long long)size);
	GWrite(base, size);
}
static NTarget* UavTarget(const BcpsNativeCompute* c, const BcpsNativeImage* img, const CpGeom* gm) {
	const char* why = "shape";
	if (!TargetUavOn() || img->sharp[3] >> 28 != 9 || gm->mip || gm->single_mip || gm->dz != 1 || gm->linear) goto no;
	NTarget* t = NULL;
	for (int i = 0; i < g.ntargets_active; i++) {
		NTarget* x = &g.targets[g.targets_active[i]];
		uint32_t bw, bh;
		if (!x->on || x->guest_va != img->base || x->kind > 1 || x->bpe != gm->bpe || !x->sw_mode || gm->w > x->width || gm->h > x->height ||
		    !SwizzleBlockDims(x->sw_mode, x->bpe, &bw, &bh))
			continue;
		if (RoundUpPow2(gm->w, bw) != RoundUpPow2(x->width, bw) && gm->tl.mip_pitch[0] != x->width) continue;
		if (!t || x->content_gen > t->content_gen) t = x;
	}
	why = "none fits";
	if (!t) goto no;
	why = "another target";
	if (!TargetsInside(img->base, gm->guest_size, t)) goto no;
	why = "it reads it";
	// It must not read what it writes, but for the picture itself, pixel by pixel in place, as on the PS4: both ways it is this target.
	static int inplace = -1; // BCPS_NATIVE_UAV_INPLACE=0: through the game's memory
	if (inplace < 0) inplace = !(getenv("BCPS_NATIVE_UAV_INPLACE") && *getenv("BCPS_NATIVE_UAV_INPLACE") == '0');
	for (int i = 0; i < c->nimages; i++) {
		const BcpsNativeImage* const r = &c->images[i];
		if (inplace && !gm->single_mip && r->base == img->base && r->tiling.width == gm->w && r->tiling.height == gm->h && r->tiling.bits == gm->bpe * 8 && r->tiling.layers <= 1 && r->tiling.levels <= 1 &&
		    r->tiling.depth <= 1 && t->kind == 0 && t->samples <= 1 && !t->guest_newer)
			continue;
		if (RangeOverlap(img->base, gm->guest_size, c->images[i].base, c->images[i].tiling.size ? c->images[i].tiling.size : 1)) goto no;
	}
	why = "newer copy";
	if (CpDirtyOverlap(img->base, gm->guest_size)) goto no;
	why = "queued copy";
	if (CacheDropHitsBatch(img->base, gm->guest_size)) goto no;
	return t;
no:
	RTRACE(img->base, gm->guest_size, "op %llu cs %08x writes %#llx %ux%ux%u mip %u: not into the target: %s\n", (unsigned long long)g_op_seq, (uint32_t)c->prog_hash, (unsigned long long)img->base, gm->w, gm->h, gm->bpe,
	       gm->mip, why);
	return NULL;
}
static bool UavTargetDesc(const BcpsNativeImage* img, const CpGeom* gm, const NTarget* t, uint8_t* table) {
	uint32_t nt[8], desc[8];
	memcpy(nt, img->sharp, sizeof(nt));
	// The rows are as long as the target's: gfx10 takes the pitch of a tiled image from its width alone.
	uint32_t bw = 1, bh = 1;
	(void)SwizzleBlockDims(t->sw_mode, t->bpe, &bw, &bh);
	const uint32_t dw = RoundUpPow2(gm->w, bw) == RoundUpPow2(t->width, bw) ? gm->w : t->width;
	nt[2] = ((dw - 1) & 0x3fffu) | ((gm->h - 1) & 0x3fffu) << 14;
	nt[3] = StorageDstSel((nt[1] >> 20) & 0x3fu) | 8u << 20 | 9u << 28;
	nt[5] = 0;
	if (Gfx10Image(nt, desc, t->bo.va, t->sw_mode, false, GuestOk)) return false;
	memcpy(table + P4G_BIND_AT(img->slot), desc, 32);
	return true;
}
// The lines of the table that hold anything go to the GPU (BcpsNativeCompute::lines), all if nobody has worked them out. What the slot's
// last user left in the others is made zero: a program may ask for a binding the game has not set, and has to find none there.
static void TableToSlot(const BcpsNativeCompute* c, uint8_t* to, const uint8_t* table) {
	bool some = false;
	uint64_t* const was = SlotLines(to);
	for (size_t w = 0; w < sizeof(c->lines) / sizeof(c->lines[0]); w++) some |= c->lines[w] != 0;
	static int keep = -1; // BCPS_NATIVE_TABLE_STALE=1: test, leave the old lines
	if (keep < 0) keep = getenv("BCPS_NATIVE_TABLE_STALE") && *getenv("BCPS_NATIVE_TABLE_STALE") == '1';
	if (some && !keep)
		for (size_t w = 0; w < sizeof(c->lines) / sizeof(c->lines[0]); w++) {
			for (uint64_t b = was[w] & ~c->lines[w]; b; b &= b - 1) {
				static const _Alignas(64) uint8_t none[64];
				CopyNTLocal(to + (w * 64 + (size_t)__builtin_ctzll(b)) * 64, none, 64);
			}
			was[w] = c->lines[w];
		}
	some = false;
	for (size_t w = 0; w < sizeof(c->lines) / sizeof(c->lines[0]); w++)
		for (uint64_t b = c->lines[w]; b; b &= b - 1) {
			const size_t at = (w * 64 + (size_t)__builtin_ctzll(b)) * 64;
			if (at >= c->table_bytes) continue;
			CopyNTLocal(to + at, table + at, 64);
			some = true;
		}
	if (!some) memcpy(to, table, c->table_bytes), SlotTableWhole(to, c->table_bytes);
	FlushCpu(to, c->table_bytes);
}
static int CpqTry(const BcpsNativeCompute* c, char* err, size_t errlen) {
#define NO(w) do { g_cpq_why[w]++; return 0; } while (0)
	if (!c || !c->table || !c->meta || !c->code || !c->code_dw || g_pb.pending || !g.slots.cpu || !g.ib.cpu) return 0;
	if (c->nbuffers) NO(QW_BUFFERS);
	if (c->nwimages < 1 || c->nwimages > 8 || c->code_dw * 4 > 0x10000 || ((c->rsrc2 >> 1) & 0x1fu) != 2) NO(QW_SHAPE);
	for (int i = 0; i < 3; i++)
		if (!c->num_thread[i] || c->num_thread[i] > 1024 || c->start[i] || !c->dim[i] || c->dim[i] > 65535u) NO(QW_SHAPE);
	TargetsRefreshActive();
	int flat_slot = -1;
	for (int bi = 0; bi < c->meta->nbind; bi++) {
		const P4gMetaBind* mb = &c->meta->bind[bi];
		if (mb->type == P4G_BIND_IMAGE || mb->type == P4G_BIND_SAMPLER) continue;
		if (mb->type == P4G_BIND_FLATBUF && mb->index < P4G_BIND_MAX && flat_slot < 0) {
			flat_slot = (int)mb->index;
			continue;
		}
		if (mb->type != P4G_BIND_GUEST || mb->written || !mb->has_sharp || mb->navail < 3 || mb->index >= P4G_BIND_MAX) NO(QW_BIND);
		const uint64_t base = (uint64_t)mb->words[0] | ((uint64_t)(mb->words[1] & 0xFFF) << 32);
		const uint32_t stride = (mb->words[1] >> 16) & 0x3FFF;
		const uint64_t size = P4gVBytes(mb->words);
		if (!base || !size) NO(QW_BIND);
		if (AnyTargetOverlaps(base, size)) NO(QW_TARGET);
		if (CpDirtyOverlap(base, size)) NO(QW_DIRTY);
	}
	BatchReclaim();
	if (g.batch.ndraws &&
	    (g.batch.ndraws + 4 > (int)BATCH_SLOTS || g.batch.nbo > BO_LIST_MAX - 256 || g.batch.ntgt > BATCH_TGT_MAX - 64 ||
	     g.batch.ib_bytes + 512 * 1024 > g.ib.size || g.ndyn > DYN_MAX - 64)) {
		if (FlushBatch(err, errlen)) return -1;
	}
	BcpsNativeDraw fake = {0};
	fake.readable = c->readable;
	fake.readable_user = c->readable_user;
	fake.live_targets = true;
	fake.meta[0] = c->meta;
	fake.images = c->images;
	fake.nimages = c->nimages;
	CpImg* out[8];
	NTarget* live[8] = {0};
	CpGeom lgm[8];
	for (int i = 0; i < c->nwimages; i++) {
		CpGeom gm;
		if (CpParseWriteImage(&fake, &c->wimages[i], &gm, err, errlen)) NO(QW_SHAPE);
		out[i] = NULL;
		if ((live[i] = UavTarget(c, &c->wimages[i], &gm))) {
			lgm[i] = gm;
			continue;
		}
		CpImg* e = CpFindImgExact(&c->wimages[i], gm.mip, gm.single_mip != 0, false);
		if (!e) NO(QW_NOENTRY);
		if (e->recur < CPQ_RECUR || e->seen_frame + CPQ_GAP < g_frame_no) NO(QW_RECUR);
		if (!e->dirty && !(e->clean_sig_valid && e->guest_size &&
		                   !GWritten(CpLo(e), CpLen(e)) && CpSig(e) == e->clean_sig))
			NO(QW_CONTENT);
		if (AnyTargetOverlaps(CpLo(e), CpLen(e))) NO(QW_TARGET);
		// Cached sampled copies of this range are dropped below; a queued draw may still use one.
		if (CacheDropWaits(e->base, e->guest_size)) NO(QW_CONFLICT);
		out[i] = e;
	}
	uint32_t slot = SlotFind(-1);
	if (slot == BATCH_SLOTS) NO(QW_ROOM);
	if (!g.batch.ndraws) ClearDyn();
	const int dyn0 = g.ndyn;
	NextCpGen();
	NextTargetGen();
	g_ndraw_imgs = 0;
	g_ndraw_maps = 0;
	g.live_draw = true;
	g_prep_slot = (int)slot;
	uint8_t* const sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	const uint64_t sva = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE;
	const uint64_t code_va = SlotCode(sb, sva, c->code, c->code_dw), table_va = sva + P4G_SLOT_TABLE, fence_va = sva + P4G_SLOT_FENCE;
	if (!code_va) NO(QW_ROOM);
	uint8_t table[P4G_TABLE_MAX];
	const size_t table_bytes = c->table_bytes;
	memcpy(table, c->table, table_bytes);
	bool ok = RegisterGuestSkip(&fake, c->snapped, err, errlen) == 0;
	for (int i = 0; ok && i < c->nwimages; i++) {
		if (live[i]) {
			TargetUse(live[i]); // never evicted by what the images below need
			ok = UavTargetDesc(&c->wimages[i], &lgm[i], live[i], table);
			continue;
		}
		CpUse(out[i]);
		ok = CpWriteDesc(&c->wimages[i], out[i], table, err, errlen) != 0;
	}
	for (int i = 0; ok && i < c->nimages; i++) ok = PrepareImage(&fake, table, &c->images[i], err, errlen) == 0;
	for (int i = 0; ok && i < c->nsamplers; i++) ok = PrepareSampler(&c->samplers[i], table, err, errlen) == 0;
	g_prep_slot = -1;
	for (int i = 0; ok && i < c->nwimages; i++) ok = live[i] ? live[i]->on && live[i]->guest_va == c->wimages[i].base : out[i]->on;
	if (!ok || g.poisoned || g.ndyn != dyn0) {
		if (g.poisoned) return -1;
		NO(QW_PREP); // the classic path starts over (and flushes whatever is queued)
	}
	if (flat_slot >= 0) {
		uint32_t d[4];
		memcpy(d, table + P4G_BIND_AT(flat_slot), 16);
		const uint64_t fva = (uint64_t)d[0] | (uint64_t)(d[1] & 0xffffu) << 32;
		if (fva < BCPS_NATIVE_TABLE_VA || fva - BCPS_NATIVE_TABLE_VA + d[2] > table_bytes) NO(QW_BIND);
		RawBufferDesc(table_va + (fva - BCPS_NATIVE_TABLE_VA), d[2], d);
		memcpy(table + P4G_BIND_AT(flat_slot), d, 16);
	}
	TableDims(c, table);
	VmMeta(c->meta, table, "cs", c->prog_hash);
	StepDump(c->prog_hash, c->code, c->code_dw * 4, table, table_bytes);
	if (SkipCs(c->prog_hash)) {
		SetErr(err, errlen, "left out (BCPS_NATIVE_SKIP_CS)");
		return -1;
	}
	TableToSlot(c, sb + P4G_SLOT_TABLE, table);
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	ComputeIb ib = {0};
	ib.n += BatchCsBarrier(ib.dw, fence_va + 0x20);
	const uint32_t pgm[2] = {(uint32_t)(code_va >> 8), (uint32_t)(code_va >> 40)};
	ComputeSetSh(&ib, C_COMPUTE_PGM_LO, pgm, 2);
	const uint32_t rsrc12[2] = {c->rsrc1, c->rsrc2};
	ComputeSetSh(&ib, C_COMPUTE_PGM_RSRC1, rsrc12, 2);
	ComputeSetSh(&ib, C_COMPUTE_PGM_RSRC3, &c->rsrc3, 1);
	ComputeSetSh(&ib, C_COMPUTE_RESOURCE_LIMITS, &c->resource_limits, 1);
	const uint32_t zero3[3] = {0};
	ComputeSetSh(&ib, C_COMPUTE_TMPRING_SIZE, zero3, 1);
	const uint32_t all[2] = {0xffffffffu, 0xffffffffu};
	ComputeSetSh(&ib, C_COMPUTE_STATIC_THREAD_MGMT_SE0, all, 2);
	ComputeSetSh(&ib, C_COMPUTE_STATIC_THREAD_MGMT_SE2, all, 2);
	ComputeSetSh(&ib, C_COMPUTE_START_X, zero3, 3);
	ComputeSetSh(&ib, C_COMPUTE_NUM_THREAD_X, c->num_thread, 3);
	const uint32_t ud[2] = {(uint32_t)table_va, (uint32_t)(table_va >> 32)};
	ComputeSetSh(&ib, C_COMPUTE_USER_DATA_0, ud, 2);
	ComputeIbPush(&ib, ComputePkt3(C_PKT3_DISPATCH_DIRECT, 4));
	ComputeIbPush(&ib, c->dim[0]);
	ComputeIbPush(&ib, c->dim[1]);
	ComputeIbPush(&ib, c->dim[2]);
	ComputeIbPush(&ib, 1u | 1u << 2 | 1u << 6);
	ib.n += BatchCsEnd(ib.dw + ib.n, fence_va);
	while (ib.n % 8) ComputeIbPush(&ib, 0xFFFF1000u);
	const uint64_t ib_off = g.batch.ib_bytes, ib_bytes = (uint64_t)ib.n * 4;
	if (ib_off + ib_bytes > g.ib.size || g.batch.ndraws >= (int)BATCH_SLOTS || g.batch.slot_used[slot]) NO(QW_ROOM);
	memcpy((uint8_t*)g.ib.cpu + ib_off, ib.dw, (size_t)ib_bytes);
	FlushCpu((uint8_t*)g.ib.cpu + ib_off, (size_t)ib_bytes);
	BatchAddBoCat(g.ib.handle, 0);
	BatchAddBoCat(g.slots.handle, 0);
	if (g_snap_bo.handle) BatchAddBoCat(g_snap_bo.handle, 0);
	BatchAddBoCat(g.nullimg.handle, 0);
	UniAddBos();
	BatchNoteUsed();
	g.batch.ib_bytes += ib_bytes;
	g.batch.slot_used[slot] = true;
	g.batch.draw[g.batch.ndraws].op = g_op_seq;
	g.batch.draw[g.batch.ndraws].lane = 0;
	g.batch.draw[g.batch.ndraws++].slot = slot;
	GpuTs("CpqTry", 0, 0, NULL, 0, 0, 0);
	g.batch.dyn_end = g.ndyn;
	for (int i = 0; i < c->nwimages; i++) {
		if (live[i]) {
			BlitNoteTarget(live[i]);
			live[i]->content_gen = ++g.content_gen;
			TargetsKill(c->wimages[i].base, lgm[i].guest_size, live[i]);
			HleWrote(c->wimages[i].base, lgm[i].guest_size);
			g_tuav_n++;
			continue;
		}
		CpImg* e = out[i];
		e->dirty = true, e->wgen = CpWritten(e);
		e->clean_sig_valid = false;
		e->held = true;
		e->pend_seq = g.batch.seq;
		e->hold_sig = CpSig(e), e->sig_void = e->out_seq && IN_BATCH(e->out_seq);
		CpqSeen(e);
		CacheDropViewsRange(e->base, e->guest_size);
	}
	CpDirtyChanged();
	g.st.computes++;
	g_cpq_n++;
	if (KickBatch(err, errlen)) return -1;
	return 1;
#undef NO
}

// ---------------------------------------------------------------------------------------------
// BCPS_NATIVE_GPU_PART=1: GPU particles inside the draw batch.
//
// The game moves append counters between guest memory and GDS, emits and simulates particles in compute, and draws them
// indirectly. Done one by one on the CPU each step waited for the GPU, and the command thread for all of it. Here the
// counters move with COPY_DATA, the shaders write guest memory in place (direct buffers over imported guest memory
// only), and dispatch and draw counts are fetched by the GPU. Whatever does not fit is flushed and done the old way.
bool bcps_native_gpu_part_on(void) {
	static int v = -1;
	if (v < 0) {
		const char* e = getenv("BCPS_NATIVE_GPU_PART");
		v = e && *e == '1' && g.cp_enabled && g.env_cp_direct;
	}
	return v == 1;
}
static bool PartRoom(char* err, size_t errlen, int* rc) {
	SLOW_SCOPE("room", 0);
	*rc = 0;
	if (g_pb.pending || g.poisoned || !g.slots.cpu || !g.ib.cpu) return false;
	BatchReclaim();
	const int full = !g.batch.ndraws ? 0 : g.batch.ndraws + 4 > (int)BATCH_SLOTS ? 1 : g.batch.nbo > BO_LIST_MAX - 256 ? 2 : g.batch.ntgt > BATCH_TGT_MAX - 64 ? 3 :
	                 g.batch.ib_bytes + 512 * 1024 > g.ib.size ? 4 : g.ndyn > DYN_MAX - 64 ? 5 : 0;
	g_room_no[full]++;
	if (full && FlushBatch(err, errlen)) *rc = -1;
	return !*rc;
}
static void PartCommit(uint32_t slot, const uint32_t* dw, uint32_t n) { // n is a multiple of 8
	memcpy((uint8_t*)g.ib.cpu + g.batch.ib_bytes, dw, n * 4);
	FlushCpu((uint8_t*)g.ib.cpu + g.batch.ib_bytes, n * 4);
	BatchAddBoCat(g.ib.handle, 0);
	BatchAddBoCat(g.slots.handle, 0);
	if (g_snap_bo.handle) BatchAddBoCat(g_snap_bo.handle, 0);
	BatchAddBoCat(g.nullimg.handle, 0);
	UniAddBos();
	BatchAddBoCat(g.gds.handle, 0);
	BatchNoteUsed();
	g.batch.ib_bytes += n * 4;
	g.batch.slot_used[slot] = true;
	g.batch.draw[g.batch.ndraws].op = g_op_seq;
	g.batch.draw[g.batch.ndraws].lane = 0;
	g.batch.draw[g.batch.ndraws++].slot = slot;
	GpuTs("part", g_part_ts, 0, NULL, 0, 0, 0);
	g.batch.dyn_end = g.ndyn;
}
// BCPS_NATIVE_GUEST_OUT=1: queued particle dispatches and small copies write game memory at its own address, like the row
// copies do. The table of compute buffers has 128 entries: with a moving camera it was full after a minute, and every new
// entry finished the batch (about 10 waits a frame), and it needs no second mapping that can go away under the GPU.
static bool GuestOutOn(void) {
	static int on = -1;
	if (on < 0) on = getenv("BCPS_NATIVE_GUEST_OUT") && *getenv("BCPS_NATIVE_GUEST_OUT") == '1';
	return on == 1;
}
// The same for the pixels of a picture of ours, finished at GEN.
static bool GuestOutMapGen(const BcpsNativeDraw* d, uint64_t lo, uint64_t size, uint64_t gen, char* err, size_t errlen) {
	const uint64_t was = g_over_gen;
	g_over_gen = gen;
	const bool ok = GuestOutMap(d, lo, size, err, errlen);
	g_over_gen = was;
	return ok;
}
// The range is mapped for writing (game memory shared with the GPU, not a read-only user pointer).
static bool GuestOutMap(const BcpsNativeDraw* d, uint64_t lo, uint64_t size, char* err, size_t errlen) {
	const uint64_t page = lo & ~0xfffull, span = ((lo + size + 0xfff) & ~0xfffull) - page;
	if (RegisterMapRange(d, page, span, true, err, errlen)) return false;
	for (int i = 0; i < g_ndraw_maps; i++) {
		const NMapCache* m = &g.map_cache[g_draw_maps[i]];
		if (m->on && !m->bo.shared_handle && !m->bo.writable && RangeOverlap(page, span, m->lo, m->size)) {
			g_gout_no++;
			return false;
		}
	}
	const BcpsNativeDraw* const was = g_over_d;
	g_over_d = d;
	CpDropOverlap(lo, size, NULL, true); // clean copies of these bytes are old after the write
	g_over_d = was;
	g_gout_n++;
	return true;
}
// Written over: the targets RawReady named are out of use, and those whose pixels lie in the memory start with that next time.
static void RawGone(NTarget** gone, int n) {
	for (int i = 0; i < n; i++) {
		if (!gone[i]->on || gone[i]->dead) continue;
		if (gone[i]->mem_gen == gone[i]->content_gen) gone[i]->guest_newer = TargetAllPlanes(gone[i]);
		gone[i]->dead = true, g_yield++, g_tgt_gen++;
	}
	if (n) TargetsRefreshActive();
}
int bcps_native_gds_op(int kind, uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, char* err, size_t errlen) {
	int rc;
	// kind 0: fill GDS, 1: memory to GDS, 2: GDS to memory, 3: memory to memory
	const uint64_t gds = kind == 3 ? 0 : kind == 2 ? src : dst, mem = kind == 1 || kind == 3 ? src : kind == 2 ? dst : 0;
	uint32_t slot;
	NTarget* gone[RAW_GONE];
	int      ngone = 0, line = 0;
	if (!g.open || (kind && !mem) || (gds & 3) || (mem & 3) || (kind == 3 && (!dst || (dst & 3))) || !bytes || (bytes & 3) || (kind == 3 && bytes > 64) || gds + bytes > GDS_BYTES ||
	    !bcps_native_gpu_part_on() || !PartRoom(err, errlen, &rc))
		{ line = __LINE__; goto classic; }
	if (!g.batch.ndraws) ClearDyn();
	NextCpGen();
	NextTargetGen();
	g_ndraw_imgs = g_ndraw_maps = 0;
	uint64_t side_va[2] = {mem, dst};
	CpBuf* side[2] = {NULL, NULL};
	static const BcpsNativeDraw any;
	const int nside = kind == 3 ? 2 : kind ? 1 : 0;
	const uint64_t seq0 = g.batch.seq;
	if (kind) TargetsRefreshActive();
	for (int i = 0; i < nside; i++) {
		const uint64_t m = i ? dst : mem;
		const bool written = kind == 2 || i;
		const uint64_t page = m & ~0xfffull, span = ((m + bytes + 0xfff) & ~0xfffull) - page;
		// A few bytes under a picture that is out of use, or still wanted: the same as for a copy (bcps_native_dma).
		if ((AnyTargetOverlaps(m, bytes) || CpDirtyOverlap(m, bytes)) && !RawReady(&any, m, bytes, written, false, gone, &ngone, RAW_GONE, err, errlen))
			{ line = __LINE__; goto classic; }
		if (GuestOutOn()) {
			if (!GuestOutMap(&any, m, bytes, err, errlen) || (written && CacheDropWaits(m, bytes))) { line = __LINE__; goto classic; }
			continue;
		}
		CpBuf* e = CpGetBuf(page, span, true, err, errlen);
		if (!e || !e->direct || !e->bo.shared_handle) { line = __LINE__; goto classic; }
		side_va[i] = CpBufVa(e) + (m - page);
		if (written && CacheDropWaits(m, bytes)) { line = __LINE__; goto classic; }
		side[i] = e;
	}
	// Getting the second buffer may push others out and finish the batch: only now is it known which batch uses them.
	// Marked too early, the first one was free to go while the GPU still read it (page fault, board hang 2026-12-22).
	if (g.batch.seq != seq0 && g_gds_moved++ < 20)
		fprintf(stderr, "NATIVE-GDS-MOVED kind=%d dst=%#llx src=%#llx\n", kind, (unsigned long long)dst, (unsigned long long)src);
	if ((slot = SlotFind(-1)) == BATCH_SLOTS || g.batch.slot_used[slot]) { line = __LINE__; goto classic; }
	for (int i = 0; i < nside; i++) {
		if (!side[i]) continue; // GUEST_OUT: BatchNoteUsed lists the mappings
		if (!side[i]->on || !side[i]->direct) { line = __LINE__; goto classic; }
		BatchAddBoCat(side[i]->bo.handle, 3);
		side[i]->part_seq = g.batch.seq + 1;
	}
	if (kind >= 2) {
		const uint64_t m = kind == 3 ? dst : mem;
		if (!BatchNoteTarget(m, bytes)) { line = __LINE__; goto classic; }
		GWrite(m, bytes);
		CacheDropRange(m, bytes);
	}
	uint8_t* const sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	const uint64_t fence_va = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE;
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	ComputeIb ib = {0};
	ib.n += BatchCsBarrier(ib.dw, fence_va + 0x20);
	if (bytes > 64) { // one DMA_DATA through L2 that the command processor waits for
		const uint64_t gva = g.gds.va + gds, from = kind == 2 ? gva : side_va[0], to = kind == 2 ? side_va[0] : gva;
		ComputeIbPush(&ib, 3u << 30 | 5u << 16 | 0x50u << 8);
		ComputeIbPush(&ib, 1u << 31 | 3u << 20 | (kind ? 3u : 2u) << 29);
		ComputeIbPush(&ib, kind ? (uint32_t)from : value);
		ComputeIbPush(&ib, kind ? (uint32_t)(from >> 32) : 0);
		ComputeIbPush(&ib, (uint32_t)to);
		ComputeIbPush(&ib, (uint32_t)(to >> 32));
		ComputeIbPush(&ib, bytes);
	}
	for (uint32_t o = 0; bytes <= 64 && o < bytes; o += 4) {
		const uint64_t gva = g.gds.va + gds + o, mva = side_va[0] + o;
		const uint64_t from = kind == 2 ? gva : mva, to = kind == 3 ? side_va[1] + o : kind == 2 ? mva : gva;
		ComputeIbPush(&ib, ComputePkt3(0x40, 5) & ~(1u << 1)); // COPY_DATA to memory, write confirmed
		ComputeIbPush(&ib, (kind ? 1u : 5u) | 5u << 8 | 1u << 20);
		ComputeIbPush(&ib, kind ? (uint32_t)from : value);
		ComputeIbPush(&ib, kind ? (uint32_t)(from >> 32) : 0);
		ComputeIbPush(&ib, (uint32_t)to);
		ComputeIbPush(&ib, (uint32_t)(to >> 32));
	}
	ib.n += BatchCsEnd(ib.dw + ib.n, fence_va);
	while (ib.n % 8) ComputeIbPush(&ib, 0xFFFF1000u);
	PartCommit(slot, ib.dw, ib.n);
	RawGone(gone, ngone);
	g_part_gds_seq = g.batch.seq;
	g_part_gds++;
	return KickBatch(err, errlen);
classic:
	if (g.poisoned) return -1;
	g_part_no[0]++;
	static int say = 20;
	if (say > 0 && g.batch.ndraws)
		say--, fprintf(stderr, "NATIVE-GDS waits for the GPU (line %d, %llu): kind %d dst=%#llx src=%#llx bytes=%u\n", line, (unsigned long long)g_rawno[0], kind, (unsigned long long)dst, (unsigned long long)src, bytes);
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	return kind ? bcps_native_cp_copy(dst, src, bytes, kind == 1, kind == 2, err, errlen)
	            : bcps_native_cp_fill(dst, bytes, value, true, err, errlen);
}

// Occlusion queries: the PS4's 8 depth blocks each write a counter, 16 bytes apart, with bit 63 set (PIXEL_PIPE_STAT_DUMP). This
// chip has 16, so they write to a place of ours and two of them make one of the game's once the GPU has got there.
#define QUERY_PLACES 8192u // more than there are labels in the list, which holds them
#define QUERY_RBS 16u
static uint32_t g_query_n;
int bcps_native_query(char* err, size_t errlen) {
	int      rc;
	uint32_t slot;
	static int off = -1;
	if (off < 0) off = getenv("BCPS_NATIVE_QUERY") && *getenv("BCPS_NATIVE_QUERY") == '0';
	if (off || (bcps_native_live() & 0x100000) || !g.open || g.poisoned || !bcps_native_gpu_part_on()) return -1;
	if (!g_query_bo.handle && BoCreate(QUERY_PLACES * QUERY_RBS * 16, 0, QUERY_VA, AMDGPU_VM_MTYPE_UC, &g_query_bo, err, errlen)) {
		fprintf(stderr, "NATIVE-QUERY no memory: %s\n", err);
		off = 1;
		return -1;
	}
	if (!PartRoom(err, errlen, &rc)) return -1;
	if (!g.batch.ndraws) ClearDyn();
	if ((slot = SlotFind(-1)) == BATCH_SLOTS || g.batch.slot_used[slot]) return -1;
	const uint32_t place = g_query_n++ % QUERY_PLACES;
	uint8_t* const at = g_query_bo.cpu + place * QUERY_RBS * 16;
	memset(at, 0, QUERY_RBS * 16);
	FlushCpu(at, QUERY_RBS * 16);
	uint8_t* const sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	const uint64_t fence_va = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE, va = g_query_bo.va + place * QUERY_RBS * 16;
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	uint32_t ib[16] = {
	    3u << 30 | 2u << 16 | 0x46u << 8, 0x15u | 1u << 8, (uint32_t)va, (uint32_t)(va >> 32), // EVENT_WRITE ZPASS_DONE
	    3u << 30 | 6u << 16 | 0x49u << 8, 0x500u | 0x14u, 0x23000000u, (uint32_t)fence_va, (uint32_t)(fence_va >> 32), 1, 0, 0};
	for (int i = 12; i < 16; i++) ib[i] = 0xFFFF1000u;
	BatchAddBoCat(g_query_bo.handle, 0);
	PartCommit(slot, ib, 16);
	return KickBatch(err, errlen) ? -1 : (int)place;
}
bool bcps_native_query_read(uint32_t place, uint64_t* out, uint32_t n) {
	const uint64_t* const at = (const uint64_t*)(g_query_bo.cpu + place * QUERY_RBS * 16);
	FlushCpu((void*)(uintptr_t)at, QUERY_RBS * 16);
	memset(out, 0, n * 8);
	for (uint32_t i = 0; i < QUERY_RBS; i++) {
		const uint64_t v = __atomic_load_n(&at[i * 2], __ATOMIC_ACQUIRE);
		if (!(v >> 63)) return false;
		out[i % n] += v & ~(1ull << 63);
	}
	for (uint32_t i = 0; i < n; i++) out[i] |= 1ull << 63;
	return true;
}

// BCPS_NATIVE_GPU_ROWS=1: the game's copy shader into memory that earlier draws still read. RUNS are {dst offset, bytes}
// from DST, DATA their bytes one after the other. The GPU copies them in order; 1: done, 0: does not fit, -1: error.
static int g_rows_say;
int bcps_native_gpu_rows(uint64_t dst, uint64_t span, const uint32_t* runs, uint32_t nrun, const void* data,
                         uint32_t bytes, char* err, size_t errlen) {
	int rc;
	uint32_t slot;
#define NO(w) do { if (g_rows_say++ < 20) fprintf(stderr, "NATIVE-ROWS refused %d dst=%#llx+%#llx runs=%u bytes=%u\n", w, (unsigned long long)dst, (unsigned long long)span, nrun, bytes); return g.poisoned ? -1 : 0; } while (0)
	if (!g.open || !nrun || nrun > 2048 || !bytes || bytes > BCPS_NATIVE_ROWS_MAX || !g.slots.cpu || !PartRoom(err, errlen, &rc) ||
	    (slot = SlotFind(-1)) == BATCH_SLOTS)
		NO(1);
	if (!g.batch.ndraws) ClearDyn();
	NextCpGen();
	NextTargetGen();
	g_ndraw_imgs = g_ndraw_maps = 0;
	TargetsRefreshActive();
	// Rows close to each other are one piece: what lies between two distant ones is none of our business.
	static uint64_t pc[2048][2];
	uint32_t npc = 0;
	for (uint32_t i = 0; i < nrun; i++) {
		const uint64_t lo = dst + runs[i * 2], hi = lo + runs[i * 2 + 1];
		if (npc && lo <= pc[npc - 1][1] + 4096 && hi + 4096 >= pc[npc - 1][0]) {
			if (lo < pc[npc - 1][0]) pc[npc - 1][0] = lo;
			if (hi > pc[npc - 1][1]) pc[npc - 1][1] = hi;
		} else pc[npc][0] = lo, pc[npc++][1] = hi;
	}
	if (npc > 56) NO(1);
	static const BcpsNativeDraw any;
	for (uint32_t i = 0; i < npc; i++) {
		const uint64_t a = pc[i][0], sz = pc[i][1] - a;
		if (AnyTargetOverlaps(a, sz) || CpDirtyOverlap(a, sz)) NO(AnyTargetOverlaps(a, sz) ? 2 : 3);
		if (RegisterMapRange(&any, a, sz, true, err, errlen)) NO(4);
	}
	for (int i = 0; i < g_ndraw_maps; i++) // the others are mapped read-only
		if (!g.map_cache[g_draw_maps[i]].bo.shared_handle) NO(5);
	for (uint32_t i = 0; i < npc; i++)
		if (!BatchNoteTarget(pc[i][0], pc[i][1] - pc[i][0])) NO(6);
#undef NO
	for (uint32_t i = 0; i < npc; i++) CacheDropRange(pc[i][0], pc[i][1] - pc[i][0]), GWrite(pc[i][0], pc[i][1] - pc[i][0]);
	uint8_t* const sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	const uint64_t sva = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE, fence_va = sva + P4G_SLOT_FENCE;
	memcpy(sb + P4G_SLOT_SPARE + 256, data, bytes); // the first 256 bytes stay zero (clip planes)
	FlushCpu(sb + P4G_SLOT_SPARE + 256, bytes);
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	static uint32_t ib[2048 * 7 + 128];
	uint32_t n = BatchCsBarrier(ib, fence_va + 0x20), at = 0;
	for (uint32_t i = 0; i < nrun; i++) {
		const uint64_t to = dst + runs[i * 2], from = sva + P4G_SLOT_SPARE + 256 + at;
		ib[n++] = 3u << 30 | 5u << 16 | 0x50u << 8;                                  // DMA_DATA
		ib[n++] = 3u << 20 | 3u << 29 | (i + 1 == nrun ? 1u << 31 : 0);              // through L2; the last one waits
		ib[n++] = (uint32_t)from, ib[n++] = (uint32_t)(from >> 32);
		ib[n++] = (uint32_t)to, ib[n++] = (uint32_t)(to >> 32);
		ib[n++] = runs[i * 2 + 1];
		at += runs[i * 2 + 1];
	}
	ib[n++] = 3u << 30 | 0x42u << 8, ib[n++] = 0; // PFP_SYNC_ME: index buffers and arguments are read ahead
	n += BatchCsEnd(ib + n, fence_va);
	while (n % 8) ib[n++] = 0xFFFF1000u;
	PartCommit(slot, ib, n);
	g_rows_n++;
	return KickBatch(err, errlen) ? -1 : 1;
}

// The command processor's own fills and copies (DMA_DATA), done by the GPU's command processor in order with the draws and
// dispatches around them, as on the PS4. What we hold in place of those bytes is brought up to date first and retired after.
// LANE: of a compute queue that waits for nothing any more: to the compute ring if nothing of ours has to be copied first (bcps_lane.h).
int bcps_native_gpu_dma(uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, bool lane, char* err, size_t errlen) {
	const uint64_t ib0 = g.batch.ib_bytes, epoch0 = g_epoch;
	g_lane.took = false;
	int      rc, ngone = 0;
	NTarget* gone[RAW_GONE];
	static int say = 20;
#define NO(w) do { if (say-- > 0) fprintf(stderr, "NATIVE-DMA refused %d dst=%#llx src=%#llx bytes=%u\n", w, (unsigned long long)dst, (unsigned long long)src, bytes); return g.poisoned ? -1 : 0; } while (0)
	if (!g.open || !dst || !bytes || ((dst | src | bytes) & 3) || (src && RangeOverlap(src, bytes, dst, bytes)) || !PartRoom(err, errlen, &rc)) NO(1);
	if (!g.batch.ndraws) ClearDyn();
	static const BcpsNativeDraw any;
	NextCpGen();
	NextTargetGen();
	g_ndraw_imgs = g_ndraw_maps = 0;
	TargetsRefreshActive();
	if (src && (AnyTargetOverlaps(src, bytes) || CpDirtyOverlap(src, bytes)) && !RawReady(&any, src, bytes, false, false, gone, &ngone, RAW_GONE, err, errlen)) NO(2);
	CpDiscardInside(dst, bytes, NULL);
	const bool over = AnyTargetOverlaps(dst, bytes), whole = over && TargetsInside(dst, bytes, NULL);
	if (((over && !whole) || CpDirtyOverlap(dst, bytes)) && !RawReady(&any, dst, bytes, true, true, gone, &ngone, RAW_GONE, err, errlen)) NO(3);
	if (src && RegisterMapRange(&any, src, bytes, true, err, errlen)) NO(4);
	if (!GuestOutMap(&any, dst, bytes, err, errlen)) NO(5);
	const uint32_t slot = SlotFind(-1);
	if (slot == BATCH_SLOTS || !BatchNoteTarget(dst, bytes)) NO(6);
#undef NO
	RNOTE(dst, bytes);
	RTRACE(dst, bytes, "op %llu dma %#llx <- %#llx+%#x value %#x\n", (unsigned long long)g_op_seq, (unsigned long long)dst, (unsigned long long)src, bytes, value);
	CacheDropRange(dst, bytes);
	RawWrote(dst, bytes);
	uint8_t* const sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	const uint64_t fence_va = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE;
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	if (lane && (ngone || over || g.batch.ib_bytes != ib0 || !LaneOn() || !LaneRoom())) lane = false, LaneJoin();
	uint32_t ib[256], n = BatchCsBarrier(ib, fence_va + 0x20);
	for (uint32_t at = 0; at < bytes;) {
		const uint32_t k = bytes - at < (16u << 20) ? bytes - at : 16u << 20;
		const uint64_t from = src ? src + at : value, to = dst + at;
		at += k;
		ib[n++] = 3u << 30 | 5u << 16 | 0x50u << 8;                                                // DMA_DATA
		ib[n++] = 3u << 20 | (src ? 3u : 2u) << 29 | (at == bytes ? 1u << 31 : 0);                 // through L2; the last one waits
		ib[n++] = (uint32_t)from, ib[n++] = src ? (uint32_t)(from >> 32) : 0;
		ib[n++] = (uint32_t)to, ib[n++] = (uint32_t)(to >> 32);
		ib[n++] = k;
	}
	if (!lane) ib[n++] = 3u << 30 | 0x42u << 8, ib[n++] = 0; // PFP_SYNC_ME: index buffers and arguments are read ahead
	n += BatchCsEnd(ib + n, fence_va);
	while (n % 8) ib[n++] = 0xFFFF1000u;
	if (lane) {
		ib[16] = 0; // as in PartTry
		g_epoch = epoch0;
		LaneCommit(slot, ib, n);
		g.batch.dyn_end = g.ndyn;
		g_lane.end = g_lane.off, g_lane.sync = 0; // what follows waits for it
	} else PartCommit(slot, ib, n);
	RawGone(gone, ngone);
	if (whole) {
		for (int k = 0; k < g.ntargets_active; k++) { // drawn to again, it starts with what was written
			NTarget* x = &g.targets[g.targets_active[k]];
			TileItem it;
			if (x->on && x->guest_va && TargetTile(x, &it)) x->guest_newer |= TargetPlanes(x, dst, bytes, true);
		}
		TargetsKill(dst, bytes, NULL);
	}
	g_dma_n++, g_dma_b += bytes;
	return KickBatch(err, errlen) ? -1 : 1;
}

static uint32_t CsStart(const BcpsNativeCompute* c) { return 1u | (c->start[0] | c->start[1] | c->start[2] ? 0 : 1u << 2) | 1u << 6; }
static void CsState(ComputeIb* ib, const BcpsNativeCompute* c, uint64_t code_va, uint64_t table_va) {
	const uint32_t pgm[2] = {(uint32_t)(code_va >> 8), (uint32_t)(code_va >> 40)};
	ComputeSetSh(ib, C_COMPUTE_PGM_LO, pgm, 2);
	const uint32_t rsrc12[2] = {c->rsrc1, c->rsrc2};
	ComputeSetSh(ib, C_COMPUTE_PGM_RSRC1, rsrc12, 2);
	ComputeSetSh(ib, C_COMPUTE_PGM_RSRC3, &c->rsrc3, 1);
	ComputeSetSh(ib, C_COMPUTE_RESOURCE_LIMITS, &c->resource_limits, 1);
	const uint32_t zero3[3] = {0};
	ComputeSetSh(ib, C_COMPUTE_TMPRING_SIZE, zero3, 1);
	const uint32_t all[2] = {0xffffffffu, 0xffffffffu};
	ComputeSetSh(ib, C_COMPUTE_STATIC_THREAD_MGMT_SE0, all, 2);
	ComputeSetSh(ib, C_COMPUTE_STATIC_THREAD_MGMT_SE2, all, 2);
	ComputeSetSh(ib, C_COMPUTE_START_X, c->start, 3);
	ComputeSetSh(ib, C_COMPUTE_NUM_THREAD_X, c->num_thread, 3);
	const uint32_t ud[2] = {(uint32_t)table_va, (uint32_t)(table_va >> 32)};
	ComputeSetSh(ib, C_COMPUTE_USER_DATA_0, ud, 2);
}
uint32_t bcps_native_cs_words(const BcpsNativeCompute* c, uint64_t code_va, uint64_t table_va, uint32_t* w) {
	ComputeIb ib;
	ib.n = 0;
	CsState(&ib, c, code_va, table_va);
	ComputeIbPush(&ib, ComputePkt3(C_PKT3_DISPATCH_DIRECT, 4));
	for (int i = 0; i < 3; i++) ComputeIbPush(&ib, c->dim[i]);
	ComputeIbPush(&ib, CsStart(c));
	_Static_assert(BCPS_CS_WORDS >= 4 + 4 + 3 * 3 + 2 * 4 + 2 * 5 + 4 + 5, "room for the commands of a dispatch");
	memcpy(w, ib.dw, ib.n * 4);
	return ib.n;
}
void bcps_native_buffer_desc(uint64_t va, uint64_t size, uint32_t d[4]) { RawBufferDesc(va, size, d); }
// The game asks for no wait between a dispatch and the one queued just before: neither may rely on the other, on the PS4 they ran
// side by side. So this one starts without a barrier and the wait at the end of that one goes away.
static struct { uint64_t seq, end, wait; uint32_t sync; } g_cs_prev;
static bool CsSideOn(void) {
	static int side = -1;
	if (side < 0) side = !(getenv("BCPS_NATIVE_CS_SIDE") && *getenv("BCPS_NATIVE_CS_SIDE") == '0');
	return side && !(bcps_native_live() & 4);
}

// 1: queued, 0: take the classic path, -1: error.
#define PART_BUFS 32
// A dispatch that repeats the one before it but for its constants: the same program over the same pictures and buffers, as a
// game works through the tiles of a screen, a few hundred times a frame. Nothing ran in between and the game asks for no wait
// between the two, so whatever the first one looked up, registered and marked is still so: 17 us of work for each of them.
static struct {
	bool     on;
	uint64_t seq, end, op, hash, code_va, snapped;
	uint32_t sync, table_bytes, rsrc[4];
	const uint32_t* code;
	const uint32_t* same[8]; // other copies of it
	uint32_t nsame;
	size_t   code_dw;
	int      own[1], nimages, nwimages, nbuffers, nsamplers, nbind;
	struct { uint32_t index, type, written, navail, words[8]; } bind[64];
	BcpsNativeImage   images[32], wimages[16];
	BcpsNativeBuffer  buffers[PART_BUFS];
	BcpsNativeSampler samplers[32];
	uint8_t  in[P4G_TABLE_MAX], out[P4G_TABLE_MAX];
	uint64_t key; // BcpsNativeCompute::again_key
	uint32_t nvary;
	BcpsVary vary[64];
	bool     cut; // the address check changed something: it is made again
	bool     bare; // only the key, the lines in use of OUT and VARY are kept: nothing to compare by every byte
} g_pagain;
static bool AgainCheck(void) { // BCPS_NATIVE_AGAIN_CHECK=1: by the key and by every byte
	static int check = -1;
	if (check < 0) check = getenv("BCPS_NATIVE_AGAIN_CHECK") && *getenv("BCPS_NATIVE_AGAIN_CHECK") == '1';
	return check;
}
// The table, or only its lines in use: a few hundred bytes of several thousand. What TO has in the others nobody reads (TableToSlot).
static void TableCopy(const BcpsNativeCompute* c, uint8_t* to, const uint8_t* from) {
	uint64_t some = 0;
	for (size_t w = 0; w < sizeof(c->lines) / sizeof(c->lines[0]); w++) some |= c->lines[w];
	if (!some || AgainCheck()) { memcpy(to, from, c->table_bytes); return; }
	for (size_t w = 0; w < sizeof(c->lines) / sizeof(c->lines[0]); w++)
		for (uint64_t b = c->lines[w]; b; b &= b - 1) {
			const size_t at = (w * 64 + (size_t)__builtin_ctzll(b)) * 64;
			if (at + 64 <= c->table_bytes) memcpy(to + at, from + at, 64);
			else if (at < c->table_bytes) memcpy(to + at, from + at, c->table_bytes - at);
		}
}
static bool SameImage(const BcpsNativeImage* a, const BcpsNativeImage* b) {
	return a->slot == b->slot && a->base == b->base && a->mip == b->mip && a->single_mip == b->single_mip && a->tab == b->tab && !memcmp(a->sharp, b->sharp, sizeof(a->sharp));
}
static bool PartAgainOne(const BcpsNativeCompute* c, uint8_t* table, bool use_key) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_CS_AGAIN") && *getenv("BCPS_NATIVE_CS_AGAIN") == '0');
#define NOT(w) do { g_again_no[w]++; return false; } while (0)
	if (!on || !g_pagain.on || g_haz_rec || (bcps_native_live() & 2)) NOT(0);
	if (g_pagain.hash == c->prog_hash) g_again_no[12]++, g_again_no[13] += g_pagain.seq != g.batch.seq, g_again_no[14] += g_pagain.end != g.batch.ib_bytes, g_again_no[15] += g_pagain.op + 1 != g_op_seq, g_again_no[16] += g_op_seq - g_pagain.op == 2, g_again_no[17] += g_pagain.sync != c->guest_sync;
	if (g_pagain.seq != g.batch.seq || g_pagain.end != g.batch.ib_bytes || g_pagain.op + 1 != g_op_seq) NOT(1);
	if (!c->guest_sync || c->indirect_va) NOT(2); // a wait between the two is the barrier's business, not that of the look-ups
	if (g_pagain.hash != c->prog_hash || g_pagain.code_dw != c->code_dw || g_pagain.table_bytes != c->table_bytes || g_pagain.nbind != c->meta->nbind ||
	    g_pagain.nimages != c->nimages || g_pagain.nwimages != c->nwimages || g_pagain.nbuffers != c->nbuffers || g_pagain.nsamplers != c->nsamplers ||
	    g_pagain.rsrc[0] != c->rsrc1 || g_pagain.rsrc[1] != c->rsrc2 || g_pagain.rsrc[2] != c->rsrc3 || g_pagain.rsrc[3] != c->resource_limits)
		NOT(3);
	const bool keyed = use_key && c->again_key && c->again_key == g_pagain.key;
	if (use_key && g_pagain.key && c->again_key && !keyed) NOT(18);
	if (!keyed && g_pagain.bare) NOT(18);
	if (g_pagain.code != c->code) { // every builder thread has a copy of its own of the same program
		int k = 0;
		while (k < 8 && g_pagain.same[k] != c->code) k++;
		if (k == 8) {
			if (memcmp(g_pagain.code, c->code, c->code_dw * 4)) NOT(8);
			g_pagain.same[g_pagain.nsame++ % 8] = c->code;
		}
	}
	if (g_pb.pending || g.poisoned || g.batch.ndraws + 8 > (int)BATCH_SLOTS || g.batch.nbo > BO_LIST_MAX - 256 || g.batch.ib_bytes + 512 * 1024 > g.ib.size) NOT(4);
	if (keyed) {
		if (c->nvary != g_pagain.nvary) NOT(9);
		TableCopy(c, table, g_pagain.out);
		g_ndraw_imgs = g_ndraw_maps = 0;
		NextTargetGen();
		for (uint32_t i = 0; i < c->nvary; i++) {
			const BcpsVary* const v = &c->vary[i];
			const BcpsVary* const w = &g_pagain.vary[i];
			if (!v->snapped && !w->snapped && !memcmp(v->words, w->words, 16)) continue;
			if (!v->snapped) {
				const uint64_t base = (uint64_t)v->words[0] | (uint64_t)(v->words[1] & 0xFFF) << 32;
				const uint32_t st = (v->words[1] >> 16) & 0x3FFF;
				const uint64_t size = P4gVBytes(v->words);
				if (!base || !size || AnyTargetOverlaps(base, size) || CpDirtyOverlap(base, size) || !MapFast(base, size)) NOT(10);
				DIRECT('b', base, size);
			}
			memcpy(table + P4G_BIND_AT(v->index), v->desc, 16);
			if (!g_pagain.cut) VmBuf(table, (int)v->index, "cs", c->prog_hash, 0);
		}
		memcpy(table + c->flat_at, c->table + c->flat_at, c->flat_len);
		g_nagain++;
		return true;
	}
	for (int i = 0; i < c->nwimages; i++)
		if (!SameImage(&c->wimages[i], &g_pagain.wimages[i])) NOT(5);
	for (int i = 0; i < c->nimages; i++)
		if (!SameImage(&c->images[i], &g_pagain.images[i])) NOT(6);
	for (int i = 0; i < c->nbuffers; i++)
		if (c->buffers[i].slot != g_pagain.buffers[i].slot || c->buffers[i].base != g_pagain.buffers[i].base || c->buffers[i].size != g_pagain.buffers[i].size) NOT(7);
	for (int i = 0; i < c->nsamplers; i++)
		if (c->samplers[i].slot != g_pagain.samplers[i].slot || memcmp(c->samplers[i].sharp, g_pagain.samplers[i].sharp, 16)) NOT(8);
	// What may differ: the constants in the table itself and buffers that are only read.
	static uint8_t t[P4G_TABLE_MAX];
	const size_t   n = c->table_bytes;
	memcpy(t, c->table, n), memcpy(table, g_pagain.out, n);
	g_ndraw_imgs = g_ndraw_maps = 0;
	NextTargetGen();
	for (int bi = 0; bi < c->meta->nbind; bi++) {
		const P4gMetaBind* const mb = &c->meta->bind[bi];
		if (mb->index != g_pagain.bind[bi].index || mb->type != g_pagain.bind[bi].type || mb->written != g_pagain.bind[bi].written || mb->navail != g_pagain.bind[bi].navail) NOT(9);
		if (mb->type != P4G_BIND_GUEST) continue;
		const bool snap = bi < 64 && c->snapped >> bi & 1;
		if (!snap && !(bi < 64 && g_pagain.snapped >> bi & 1) && !memcmp(mb->words, g_pagain.bind[bi].words, 16)) continue;
		if (mb->written || mb->navail < 4) NOT(10);
		if (!snap) {
			const uint64_t base = (uint64_t)mb->words[0] | (uint64_t)(mb->words[1] & 0xFFF) << 32;
			const uint32_t st = (mb->words[1] >> 16) & 0x3FFF;
			const uint64_t size = P4gVBytes(mb->words);
			if (!base || !size || AnyTargetOverlaps(base, size) || CpDirtyOverlap(base, size) || !MapFast(base, size)) NOT(10);
			DIRECT('b', base, size);
		}
		const uint32_t at = P4G_BIND_AT(mb->index);
		memcpy(table + at, t + at, 16), memcpy(t + at, g_pagain.in + at, 16);
	}
	if (g_pagain.own[0] >= 0) {
		const uint32_t* const d = (const uint32_t*)(t + P4G_BIND_AT(g_pagain.own[0]));
		const uint64_t fva = (uint64_t)d[0] | (uint64_t)(d[1] & 0xffffu) << 32;
		if (fva < BCPS_NATIVE_TABLE_VA || fva - BCPS_NATIVE_TABLE_VA + d[2] > n) NOT(11);
		const size_t at = (size_t)(fva - BCPS_NATIVE_TABLE_VA), len = d[2];
		memcpy(table + at, t + at, len), memcpy(t + at, g_pagain.in + at, len);
	}
	memcpy(t + P4G_TABLE_NUMWG, g_pagain.in + P4G_TABLE_NUMWG, 20);
	if (memcmp(t, g_pagain.in, n)) NOT(11);
	g_nagain++;
	return true;
#undef NOT
}
static bool PartAgain(const BcpsNativeCompute* c, uint8_t* table) {
	const bool r = PartAgainOne(c, table, true);
	if (AgainCheck() && c->again_key) {
		static uint8_t  t[P4G_TABLE_MAX];
		static uint64_t n, bad, fewer;
		const bool      slow = PartAgainOne(c, t, false);
		const bool      wrong = r && (!slow || memcmp(t, table, c->table_bytes));
		fewer += slow && !r, bad += wrong;
		if (wrong && bad < 20) fprintf(stderr, "NATIVE-AGAIN-BAD %016llx slow %d\n", (unsigned long long)c->prog_hash, slow);
		if (!(++n % 100000)) fprintf(stderr, "NATIVE-AGAIN-CHECK %llu looked at, %llu wrong, %llu not seen by the key\n", (unsigned long long)n, (unsigned long long)bad, (unsigned long long)fewer);
	}
	return r;
}
// Does this dispatch write where these bytes lie? Then the next one has to look again for the newest place of them.
static bool WritesInto(const BcpsNativeCompute* c, uint64_t base, uint64_t size) {
	if (!base || !size) return false;
	for (int i = 0; i < c->nwimages; i++)
		if (RangeOverlap(base, size, c->wimages[i].base, c->wimages[i].tiling.size)) return true;
	for (int i = 0; i < c->nbuffers; i++)
		if (RangeOverlap(base, size, c->buffers[i].base, c->buffers[i].size)) return true;
	return false;
}
// An operation that neither reads nor changes anything a dispatch looks up (a label, a picture shown).
void bcps_native_op_quiet(void) {
	if (g_pagain.on && g_pagain.op + 1 == g_op_seq) g_pagain.op = g_op_seq;
}
void bcps_native_over(int step) { // they all run under one operation's number, so that number says nothing about what lies between them
	if (step == 2) g_pagain.op = g_op_seq - 1;
	else g_pagain.on = false;
}
// Keeping what a dispatch looked up for the next one of the same program: programs that never come twice with the same
// buffers (each skins another mesh) are tried only now and then.
static bool AgainPays(uint32_t hash, bool hit) {
	static struct { uint32_t hash, puts; } a[256];
	const uint32_t i = (hash ^ hash >> 9) & 255;
	if (a[i].hash != hash || hit) a[i].hash = hash, a[i].puts = 0;
	return a[i].puts++ < 16 || !(a[i].puts & 31);
}
static void PartAgainPut(const BcpsNativeCompute* c, const uint8_t* table, int flat, int gds, int ord, uint64_t code_va) {
	g_pagain.on = false;
	g_again_put[0]++, g_again_put[1] += gds >= 0 || ord >= 0, g_again_put[2] += !c->guest_sync || c->indirect_va, g_again_put[3] += c->nimages > 32 || c->nwimages > 16 || c->nsamplers > 32 || c->nbuffers > PART_BUFS || c->meta->nbind > 64;
	if (gds >= 0 || ord >= 0 || c->indirect_va || !c->guest_sync || c->nimages > 32 || c->nwimages > 16 || c->nsamplers > 32 || c->nbuffers > PART_BUFS || c->meta->nbind > 64) return;
	for (int i = 0; i < c->nimages; i++)
		if (c->images[i].tab) {
			const BcpsTexTable* const t = (const BcpsTexTable*)(uintptr_t)c->images[i].tab;
			for (uint32_t k = 0; k < t->n; k++)
				if (WritesInto(c, t->img[k].base, t->img[k].tiling.size)) { g_again_put[5]++; return; }
		} else if (WritesInto(c, c->images[i].base, c->images[i].tiling.size)) { g_again_put[5]++; return; }
	for (int i = 0; i < c->meta->nbind; i++) {
		const P4gMetaBind* const mb = &c->meta->bind[i];
		if (mb->type != P4G_BIND_GUEST || mb->written || mb->navail < 3) continue;
		const uint32_t st = (mb->words[1] >> 16) & 0x3FFF;
		if (WritesInto(c, (uint64_t)mb->words[0] | (uint64_t)(mb->words[1] & 0xFFF) << 32, P4gVBytes(mb->words))) { g_again_put[6]++; return; }
	}
	memset(g_pagain.same, 0, sizeof(g_pagain.same)), g_pagain.nsame = 0;
	g_pagain.hash = c->prog_hash, g_pagain.code = c->code, g_pagain.code_dw = c->code_dw, g_pagain.code_va = code_va, g_pagain.snapped = c->snapped;
	g_pagain.table_bytes = c->table_bytes, g_pagain.own[0] = flat;
	g_pagain.rsrc[0] = c->rsrc1, g_pagain.rsrc[1] = c->rsrc2, g_pagain.rsrc[2] = c->rsrc3, g_pagain.rsrc[3] = c->resource_limits;
	g_pagain.nimages = c->nimages, g_pagain.nwimages = c->nwimages, g_pagain.nbuffers = c->nbuffers, g_pagain.nsamplers = c->nsamplers, g_pagain.nbind = c->meta->nbind;
	g_pagain.bare = c->again_key && !AgainCheck();
	if (g_pagain.bare) {
		TableCopy(c, g_pagain.out, table);
		goto key;
	}
	for (int i = 0; i < c->nimages; i++) g_pagain.images[i] = c->images[i];
	for (int i = 0; i < c->nwimages; i++) g_pagain.wimages[i] = c->wimages[i];
	for (int i = 0; i < c->nbuffers; i++) g_pagain.buffers[i] = c->buffers[i];
	for (int i = 0; i < c->nsamplers; i++) g_pagain.samplers[i] = c->samplers[i];
	for (int i = 0; i < c->meta->nbind; i++) {
		const P4gMetaBind* const mb = &c->meta->bind[i];
		g_pagain.bind[i].index = mb->index, g_pagain.bind[i].type = mb->type, g_pagain.bind[i].written = mb->written, g_pagain.bind[i].navail = mb->navail;
		memcpy(g_pagain.bind[i].words, mb->words, 32);
	}
	memcpy(g_pagain.in, c->table, c->table_bytes), memcpy(g_pagain.out, table, c->table_bytes);
key:
	g_pagain.key = c->again_key, g_pagain.nvary = c->again_key ? c->nvary : 0, g_pagain.cut = false;
	memcpy(g_pagain.vary, c->vary, g_pagain.nvary * sizeof(BcpsVary));
	g_pagain.on = true;
}
static int PartTry(const BcpsNativeCompute* c, char* err, size_t errlen) {
#define NO(w) do { g_part_no[w]++, g_part_last = (w) * 1000 + __LINE__ % 1000; return 0; } while (0)
	int rc;
	if (!c->table || !c->meta || !c->code || !c->code_dw || c->nwimages > 16 || c->nbuffers > PART_BUFS || c->nwimages + c->nbuffers < 1 ||
	    ((c->rsrc2 >> 1) & 0x1fu) != 2)
		NO(1);
	for (int i = 0; i < 3; i++)
		if (!c->num_thread[i] || c->num_thread[i] > 1024 || (!c->indirect_va && (!c->dim[i] || !DimsOk(c->dim)))) NO(1);
	TargetsRefreshActive();
	int flat_slot = -1, gds_slot = -1, ord_slot = -1;
	const uint64_t threads = c->indirect_va ? 0 : (uint64_t)c->dim[0] * c->dim[1] * c->dim[2] * c->num_thread[0] * c->num_thread[1] * c->num_thread[2];
	uint64_t fill[PART_BUFS][2];
	int      nfill = 0, raw[64], nraw = 0; // RAW: bindings that lie where our copies have newer pixels
	uint64_t rawfull = 0; // those of them the dispatch fills as a whole
	uint32_t once = 0;    // written images whose result goes to the game's memory at once
	NTarget* gone[RAW_GONE];
	int      ngone = 0, nimgone = 0;
	uint32_t slot, d10[4];
	uint8_t* sb;
	uint64_t sva, code_va, table_va, fence_va;
	uint8_t  table[P4G_TABLE_MAX];
	const size_t table_bytes = c->table_bytes;
	CpBuf*   out[PART_BUFS];
	CpImg*   wimg[16] = {0};
	NTarget* wtgt[16] = {0};
	CpGeom   wgm[16];
	const bool again = PartAgain(c, table) && (slot = SlotFind(-1)) != BATCH_SLOTS;
	if (c->lane == 2 || (c->lane && !LaneLikes((uint32_t)c->prog_hash))) LaneJoin(); // it follows in the batch
	g_lane.prep = c->lane == 1 && LaneOn();
	if (again) { // everything but the constants is as in the operation just before
		(void)AgainPays((uint32_t)c->prog_hash, true);
		flat_slot = g_pagain.own[0], g_prep_slot = -1;
		sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE, sva = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE;
		code_va = g_pagain.code_va, table_va = sva + P4G_SLOT_TABLE, fence_va = sva + P4G_SLOT_FENCE;
		goto ready;
	}
	g_pagain.on = false;
	for (int bi = 0; bi < c->meta->nbind; bi++) {
		const P4gMetaBind* mb = &c->meta->bind[bi];
		if (mb->type == P4G_BIND_IMAGE || mb->type == P4G_BIND_SAMPLER) continue;
		if (mb->type == P4G_BIND_FLATBUF && mb->index < P4G_BIND_MAX && flat_slot < 0) {
			flat_slot = (int)mb->index;
			continue;
		}
		if (mb->type == P4G_BIND_GDS && mb->index < P4G_BIND_MAX && gds_slot < 0) {
			gds_slot = (int)mb->index;
			continue;
		}
		if (mb->type == P4G_BIND_ORDERED_COUNT && mb->index < P4G_BIND_MAX && ord_slot < 0) {
			ord_slot = (int)mb->index;
			continue;
		}
		if (mb->type != P4G_BIND_GUEST || !mb->has_sharp || mb->navail < 3 || mb->index >= P4G_BIND_MAX) NO(2);
		const uint64_t base = (uint64_t)mb->words[0] | ((uint64_t)(mb->words[1] & 0xFFF) << 32);
		const uint32_t stride = (mb->words[1] >> 16) & 0x3FFF;
		const uint64_t size = P4gVBytes(mb->words);
		if ((!base || !size) && !mb->written) continue; // nothing bound there: the shader reads zeros
		if (!base || !size) NO(2);
		// A dispatch that fills the whole buffer: what was drawn or computed there before is gone.
		if (mb->written && !c->indirect_va && threads * (stride ? stride : 4) >= size) {
			DeadFilled(base, size, true);
			if (AnyTargetOverlaps(base, size)) {
				if (nfill == PART_BUFS) NO(2);
				if (TargetsInside(base, size, NULL)) fill[nfill][0] = base, fill[nfill++][1] = size;
				else if (nraw < 64) rawfull |= 1ull << nraw, raw[nraw++] = bi;
				else NO(2);
			}
			CpDiscardInside(base, size, NULL);
		} else {
			if (mb->written && !c->indirect_va && threads * (stride > 16 ? stride : 16) >= size) DeadFilled(base, size, false);
			if (AnyTargetOverlaps(base, size)) {
				if (nraw == 64) NO(2);
				raw[nraw++] = bi;
			}
		}
		if (CpDirtyOverlap(base, size) && !(nraw && raw[nraw - 1] == bi)) {
			if (nraw == 64) NO(11);
			raw[nraw++] = bi;
		}
	}
	if (c->indirect_va && (AnyTargetOverlaps(c->indirect_va, 12) || CpDirtyOverlap(c->indirect_va, 12))) NO(3);
	if (!PartRoom(err, errlen, &rc)) return rc;
	// Written images: a live target is written itself, others in the linear copy that later reads are pointed to. Only
	// images the game writes again and again: memory a one-shot dispatch filled may be freed and used anew at once.
	for (int i = 0; i < c->nwimages; i++) {
		BcpsNativeDraw f = {0};
		f.readable = c->readable, f.readable_user = c->readable_user;
		if (!CpqOn() || CpParseWriteImage(&f, &c->wimages[i], &wgm[i], err, errlen)) NO(8);
		for (int k = 0; k < i; k++)
			if (c->wimages[k].base == c->wimages[i].base && (wtgt[k] || wgm[k].mip == wgm[i].mip)) NO(8);
		if ((wtgt[i] = UavTarget(c, &c->wimages[i], &wgm[i]))) continue;
		CpImg* e = CpFindImgExact(&c->wimages[i], wgm[i].mip, wgm[i].single_mip != 0, false);
		if (!e && (!CpOnceOn() || !(e = CpNewImgSw(&c->wimages[i], &wgm[i], CpTiledBytes(&c->wimages[i], &wgm[i]), err, errlen)))) NO(9);
		if ((e->recur < CPQ_RECUR || e->seen_frame + CPQ_GAP < g_frame_no) && !(e->seen_frame == g_frame_no && e->burst >= CPQ_BURST && !CpOnceOn())) {
			// Not one of those: the game may read, free or reuse the memory once it is told that the work is done. So the
			// result goes there right behind the dispatch, by the GPU as well.
			if (!CpOnceOn() || !CpTileCan(e)) NO(9);
			g_ndraw_maps = 0;
			NextCpGen();
			NextTargetGen();
			CpUse(e);
			if (!GuestOutMap(&f, CpLo(e), CpLen(e), err, errlen) || !e->on) NO(9);
			once |= 1u << i;
		}
		// A list of the levels of one picture: the shader picks the one it writes, the others keep what they have.
		bool list = false;
		for (int k = 0; k < c->nwimages; k++) list |= k != i && c->wimages[k].single_mip && c->wimages[i].single_mip && c->wimages[k].base == c->wimages[i].base;
		const bool whole = !list && !c->indirect_va && (uint64_t)c->dim[0] * c->num_thread[0] >= wgm[i].w && (uint64_t)c->dim[1] * c->num_thread[1] >= wgm[i].h &&
		                   (uint64_t)c->dim[2] * c->num_thread[2] >= wgm[i].dz;
		uint64_t newer = 0; // what was drawn there since the last dispatch
		if (AnyTargetOverlaps(CpLo(e), CpLen(e)) && !(whole && TargetsInside(CpLo(e), CpLen(e), NULL))) {
			for (int k = 0; !whole && k < g.ntargets_active; k++) {
				const NTarget* t = &g.targets[g.targets_active[k]];
				if (t->on && t->guest_va && !t->dead && t->use_frame == g_frame_no && t->content_gen > newer && TargetMemHit(t, CpLo(e), CpLen(e)))
					newer = t->content_gen;
			}
			g_ndraw_maps = 0;
			NextTargetGen();
			if (!RawReady(&(BcpsNativeDraw){.readable = c->readable, .readable_user = c->readable_user}, CpLo(e), CpLen(e), true, false, gone, &ngone, RAW_GONE, err, errlen)) NO(8);
			if (!e->on) NO(8);
		}
		RTRACE(e->base, e->guest_size, "op %llu cs %08x image %#llx whole=%d dirty=%d newer=%llu wgen=%llu gw=%llu\n", (unsigned long long)g_op_seq, (uint32_t)c->prog_hash,
		       (unsigned long long)e->base, whole, e->dirty, (unsigned long long)newer, (unsigned long long)e->wgen, (unsigned long long)GWritten(CpLo(e), CpLen(e)));
		// The parts it does not write keep what is there.
		if (!whole && (e->dirty ? newer > e->wgen
		                        : newer || GWritten(CpLo(e), CpLen(e)) || !e->clean_sig_valid || !e->guest_size ||
		                              CpSig(e) != e->clean_sig)) {
			g_ndraw_maps = 0;
			NextCpGen();
			if (!CpSyncIn(&(BcpsNativeDraw){.readable = c->readable, .readable_user = c->readable_user}, e, err, errlen)) NO(10);
		}
		if (CacheDropWaits(e->base, e->guest_size)) NO(8); // a queued draw samples the older copy that is dropped below
		wimg[i] = e;
	}
	nimgone = ngone;
	for (int i = 0; i < nraw; i++) {
		const P4gMetaBind* mb = &c->meta->bind[raw[i]];
		const uint32_t st = (mb->words[1] >> 16) & 0x3FFF;
		g_ndraw_maps = 0;
		NextCpGen();
		NextTargetGen();
		g_raw_much = mb->written && !c->indirect_va && threads * (st > 16 ? st : 16) >= P4gVBytes(mb->words);
		if (!RawReady(&(BcpsNativeDraw){.readable = c->readable, .readable_user = c->readable_user}, (uint64_t)mb->words[0] | (uint64_t)(mb->words[1] & 0xFFF) << 32,
		              P4gVBytes(mb->words), mb->written, rawfull >> i & 1, gone, &ngone, RAW_GONE, err, errlen))
			NO(12);
	}
	for (int i = 0; i < c->nwimages; i++)
		if (wimg[i] && !wimg[i]->on) NO(9);
	slot = SlotFind(-1);
	if (slot == BATCH_SLOTS) NO(4);
	if (!g.batch.ndraws) ClearDyn();
	const int dyn0 = g.ndyn;
	NextCpGen();
	NextTargetGen();
	g_ndraw_imgs = 0;
	g_ndraw_maps = 0;
	g.live_draw = true;
	g_prep_slot = (int)slot;
	BcpsNativeDraw fake = {0};
	fake.readable = c->readable;
	fake.readable_user = c->readable_user;
	fake.live_targets = true;
	fake.meta[0] = c->meta;
	fake.images = c->images;
	fake.nimages = c->nimages;
	sb = g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE;
	sva = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE;
	code_va = SlotCode(sb, sva, c->code, c->code_dw), table_va = sva + P4G_SLOT_TABLE, fence_va = sva + P4G_SLOT_FENCE;
	if (!code_va) NO(4);
	TableCopy(c, table, c->table);
	bool ok = RegisterGuestSkip(&fake, c->snapped, err, errlen) == 0;
	if (ok && c->indirect_va) ok = RegisterMapRange(&fake, c->indirect_va, 12, true, err, errlen) == 0;
	for (int i = 0; ok && i < c->nbuffers; i++) {
		const BcpsNativeBuffer* b = &c->buffers[i];
		out[i] = NULL;
		if (GuestOutOn()) {
			ok = b->slot >= 0 && b->slot < P4G_BIND_MAX && b->base && b->size && !CacheDropWaits(b->base, b->size) &&
			     GuestOutMap(&fake, b->base, b->size, err, errlen);
			if (!ok) break;
			RawBufferDesc(b->base, b->size, d10);
			memcpy(table + P4G_BIND_AT(b->slot), d10, 16);
			continue;
		}
		out[i] = b->slot >= 0 && b->slot < P4G_BIND_MAX && b->base && b->size && !CacheDropWaits(b->base, b->size)
		             ? CpGetBuf(b->base, b->size, true, err, errlen) : NULL;
		ok = out[i] && out[i]->direct && out[i]->bo.shared_handle;
		if (!ok) break;
		RawBufferDesc(CpBufVa(out[i]), b->size, d10);
		memcpy(table + P4G_BIND_AT(b->slot), d10, 16);
	}
	if (gds_slot >= 0) {
		RawBufferDesc(g.gds.va, GDS_BYTES, d10);
		memcpy(table + P4G_BIND_AT(gds_slot), d10, 16);
	}
	for (int i = 0; ok && i < c->nwimages; i++) {
		if (wtgt[i]) TargetUse(wtgt[i]), ok = UavTargetDesc(&c->wimages[i], &wgm[i], wtgt[i], table);
		else CpUse(wimg[i]), ok = CpWriteDesc(&c->wimages[i], wimg[i], table, err, errlen) != 0;
	}
	for (int i = 0; ok && i < c->nimages; i++) ok = PrepareImage(&fake, table, &c->images[i], err, errlen) == 0;
	for (int i = 0; ok && i < c->nsamplers; i++) ok = PrepareSampler(&c->samplers[i], table, err, errlen) == 0;
	g_prep_slot = -1;
	for (int i = 0; ok && i < c->nwimages; i++) ok = wtgt[i] ? wtgt[i]->on && wtgt[i]->guest_va == c->wimages[i].base : wimg[i]->on;
	for (int i = 0; ok && i < c->nbuffers; i++) ok = !out[i] || (out[i]->on && out[i]->direct);
	if (!ok || g.poisoned || g.ndyn != dyn0) {
		if (g.poisoned) return -1;
		NO(5);
	}
	if (code_va == sva + P4G_SLOT_VS) g_again_put[4]++;
	g_pagain.on = false; // else the next one would be held against an older one than this
	if (code_va != sva + P4G_SLOT_VS && AgainPays((uint32_t)c->prog_hash, false)) PartAgainPut(c, table, flat_slot, gds_slot, ord_slot, code_va);
ready:
	for (int k = 0; k < 2; k++) { // what lies in the table itself moves with it
		const int own = k ? ord_slot : flat_slot;
		if (own < 0) continue;
		uint32_t d[4];
		memcpy(d, table + P4G_BIND_AT(own), 16);
		const uint64_t fva = (uint64_t)d[0] | (uint64_t)(d[1] & 0xffffu) << 32;
		if (fva < BCPS_NATIVE_TABLE_VA || fva - BCPS_NATIVE_TABLE_VA + d[2] > table_bytes) NO(6);
		RawBufferDesc(table_va + (fva - BCPS_NATIVE_TABLE_VA), d[2], d);
		memcpy(table + P4G_BIND_AT(own), d, 16);
	}
	if (g.batch.slot_used[slot] || g.batch.ntgt + c->nbuffers > BATCH_TGT_MAX) NO(4);
	TableDims(c, table);
	// The same addresses as those of the dispatch just before have been looked at there, the others in PartAgain.
	if (!again || !c->again_key || c->again_key != g_pagain.key || g_pagain.cut) {
		const uint64_t cut = g_vm_cut[0] + g_vm_cut[1];
		VmMeta(c->meta, table, "cs", c->prog_hash);
		if (g_vm_cut[0] + g_vm_cut[1] != cut) g_pagain.cut = true;
	}
	StepDump(c->prog_hash, c->code, c->code_dw * 4, table, table_bytes);
	if (SkipCs(c->prog_hash)) {
		SetErr(err, errlen, "left out (BCPS_NATIVE_SKIP_CS)");
		return -1;
	}
	TableToSlot(c, sb + P4G_SLOT_TABLE, table);
	memset(sb + P4G_SLOT_FENCE, 0, 64);
	FlushCpu(sb + P4G_SLOT_FENCE, 64);
	ComputeIb ib = {0};
	const uint64_t epoch0 = g_epoch;
	g_lane.prep = false;
	const bool lane = LaneTakes(c, once != 0 || c->nwimages, gds_slot >= 0 || ord_slot >= 0);
	const bool plain = CsSideOn() && c->guest_sync && gds_slot < 0 && ord_slot < 0 && !c->indirect_va;
	g_npart++;
	if (lane) {
		if (plain && g_lane.sync == c->guest_cmd && g_lane.end == g_lane.off && g_lane.wait >= g_lane.kick) {
			uint32_t* const w = (uint32_t*)(g_lane.ib.cpu + g_lane.wait);
			w[0] = w[1] = 0xFFFF1000u;
			FlushCpu(w, 8);
			g_lane.side++;
		} else {
			ib.n += BatchCsBarrier(ib.dw, fence_va + 0x20);
			ib.dw[16] = 0; // ACQUIRE_MEM of the compute ring has no engine to choose
		}
		goto barrier;
	}
	g_side_no[!plain ? 0 : g_cs_prev.seq != g.batch.seq ? 1 : g_cs_prev.end != g.batch.ib_bytes ? 2 : g_cs_prev.sync != c->guest_sync ? 3 : g_cs_prev.wait < g_kick_off ? 4 : 5]++;
	if (plain && g_cs_prev.sync == c->guest_sync && g_cs_prev.seq == g.batch.seq && g_cs_prev.end == g.batch.ib_bytes && g_cs_prev.wait >= g_kick_off) {
		uint32_t* const w = (uint32_t*)((uint8_t*)g.ib.cpu + g_cs_prev.wait);
		w[0] = w[1] = 0xFFFF1000u;
		FlushCpu(w, 8);
		g_nside++;
	} else
		ib.n += BatchCsBarrier(ib.dw, fence_va + 0x20);
barrier:;
	if (c->indirect_va) {
		CsState(&ib, c, code_va, table_va);
		const uint64_t base = c->indirect_va & ~0xffull;
		ComputeIbPush(&ib, 3u << 30 | 0x42u << 8), ComputeIbPush(&ib, 0); // PFP_SYNC_ME
		ComputeIbPush(&ib, 3u << 30 | 2u << 16 | 0x11u << 8 | 1u << 1);   // SET_BASE: dispatch arguments
		ComputeIbPush(&ib, 1), ComputeIbPush(&ib, (uint32_t)base), ComputeIbPush(&ib, (uint32_t)(base >> 32));
		ComputeIbPush(&ib, 3u << 30 | 1u << 16 | 0x16u << 8 | 1u << 1);   // DISPATCH_INDIRECT
		ComputeIbPush(&ib, (uint32_t)(c->indirect_va - base));
		ComputeIbPush(&ib, CsStart(c));
	} else ib.n += bcps_native_cs_words(c, code_va, table_va, ib.dw + ib.n);
	if (lane && g_lane.off == g_lane.kick) GpuTsLane(true);
	const uint64_t wait_at = (lane ? g_lane.off : g.batch.ib_bytes) + ib.n * 4ull;
	ib.n += BatchCsEnd(ib.dw + ib.n, fence_va);
	while (ib.n % 8) ComputeIbPush(&ib, 0xFFFF1000u);
	for (int i = 0; !again && i < c->nbuffers; i++) {
		if (out[i]) {
			BatchAddBoCat(out[i]->bo.handle, 3);
			out[i]->part_seq = g.batch.seq + 1;
		}
		(void)BatchNoteTarget(c->buffers[i].base, c->buffers[i].size);
		if (nraw) RawWrote(c->buffers[i].base, c->buffers[i].size);
		else GWrite(c->buffers[i].base, c->buffers[i].size);
		CacheDropViewsRangeKeep(c->buffers[i].base, c->buffers[i].size);
	}
	static const char* say; // BCPS_NATIVE_PART_SAY=FRAME: what every dispatch of that frame reads and writes
	if (!say) say = getenv("BCPS_NATIVE_PART_SAY") ? getenv("BCPS_NATIVE_PART_SAY") : "";
	if (*say && (uint64_t)atoll(say) == g_frame_no) {
		fprintf(stderr, "PART %08x %ux%ux%u sync=%u end=%d :", (uint32_t)c->prog_hash, c->dim[0], c->dim[1], c->dim[2], c->guest_sync, g_cs_prev.end == g.batch.ib_bytes);
		for (int i = 0; i < c->nwimages; i++)
			fprintf(stderr, " W%d[%#llx+%#llx %ux%u t%u w4=%#x w5=%#x mip%u%s]", c->wimages[i].slot, (unsigned long long)c->wimages[i].base, (unsigned long long)c->wimages[i].tiling.size, c->wimages[i].tiling.width, c->wimages[i].tiling.height,
			        c->wimages[i].sharp[3] >> 28, c->wimages[i].sharp[4], c->wimages[i].sharp[5], c->wimages[i].mip, wtgt[i] ? " tgt" : "");
		for (int i = 0; i < c->nimages; i++) fprintf(stderr, " R[%#llx+%#llx%s]", (unsigned long long)c->images[i].base, (unsigned long long)c->images[i].tiling.size, c->images[i].tab ? " tab" : "");
		for (int i = 0; i < c->nbuffers; i++) fprintf(stderr, " B[%#llx+%#llx]", (unsigned long long)c->buffers[i].base, (unsigned long long)c->buffers[i].size);
		for (int i = 0; i < nraw; i++) {
			const P4gMetaBind* mb = &c->meta->bind[raw[i]];
			fprintf(stderr, " %c(%#llx+%u*%u)", mb->written ? 'w' : 'r', (unsigned long long)((uint64_t)mb->words[0] | (uint64_t)(mb->words[1] & 0xFFF) << 32), mb->words[2], (mb->words[1] >> 16) & 0x3FFF);
		}
		fprintf(stderr, " binds=%d\n", c->meta ? c->meta->nbind : -1);
	}
	g_part_ts = (uint32_t)c->prog_hash;
	if (lane) {
		g_epoch = epoch0; // that barrier was not one of the graphics ring
		LaneCommit(slot, ib.dw, ib.n);
		g.batch.dyn_end = g.ndyn;
		g_lane.end = g_lane.off, g_lane.wait = wait_at, g_lane.sync = plain ? c->guest_cmd : 0;
	} else
		PartCommit(slot, ib.dw, ib.n);
	if (!lane) GpuTsSize(c->dim[0], c->dim[1], (c->indirect_va ? 100000u : 0) + (c->dim[2] > 999 ? 999 : c->dim[2]) * 100 + (uint32_t)(c->nwimages * 10 + (c->nbuffers > 9 ? 9 : c->nbuffers)));
	g_part_ts = 0;
	if (!lane) g_cs_prev.seq = g.batch.seq, g_cs_prev.end = g.batch.ib_bytes, g_cs_prev.wait = wait_at, g_cs_prev.sync = plain ? c->guest_sync : 0;
	for (int i = 0; i < ngone; i++) {
		if (!gone[i]->on || gone[i]->dead) continue;
		if (i >= nimgone && gone[i]->mem_gen == gone[i]->content_gen) gone[i]->guest_newer = TargetAllPlanes(gone[i]);
		gone[i]->dead = true, g_yield++, g_tgt_gen++;
	}
	if (ngone) TargetsRefreshActive();
	for (int i = 0; i < nfill; i++) {
		for (int k = 0; k < g.ntargets_active; k++) { // drawn to again, it starts with what was written
			NTarget* x = &g.targets[g.targets_active[k]];
			TileItem it;
			if (x->on && x->guest_va && TargetTile(x, &it)) x->guest_newer |= TargetPlanes(x, fill[i][0], fill[i][1], true);
		}
		TargetsKill(fill[i][0], fill[i][1], NULL);
	}
	for (int i = 0; !again && i < c->nwimages; i++) {
		if (wtgt[i]) {
			BlitNoteTarget(wtgt[i]);
			wtgt[i]->content_gen = ++g.content_gen;
			TargetsKill(c->wimages[i].base, wgm[i].guest_size, wtgt[i]);
			HleWrote(c->wimages[i].base, wgm[i].guest_size);
			g_tuav_n++;
			continue;
		}
		CpImg* e = wimg[i];
		for (int k = 0; k < g.ntargets_active; k++) { // drawn to again, it starts with this result
			NTarget* x = &g.targets[g.targets_active[k]];
			if (x->on && x->guest_va && CpSamePicture(e, x) && TargetTileable(x)) x->guest_newer |= NEWER_MAIN;
		}
		TargetsKill(CpLo(e), CpLen(e), NULL);
		CpDiscardInside(CpLo(e), CpLen(e), e);
		if (!e->dirty) e->dirty = true, CpDirtyChanged(); // else it is in the list of changed copies already
		e->clean_sig_valid = false, e->held = true, e->wgen = CpWritten(e);
		e->pend_seq = g.batch.seq;
		e->hold_sig = CpSig(e), e->sig_void = e->out_seq && IN_BATCH(e->out_seq);
		CpqSeen(e);
		CacheDropViewsRange(e->base, e->guest_size);
	}
	if (gds_slot >= 0) g_part_gds_seq = g.batch.seq;
	g.st.computes++;
	g_part_cs++;
	g_pagain.seq = g.batch.seq, g_pagain.end = g.batch.ib_bytes, g_pagain.op = g_op_seq, g_pagain.sync = !plain ? 0 : c->guest_sync;
	for (int i = 0; once && !again && i < c->nwimages; i++) {
		if (!(once >> i & 1)) continue;
		const BcpsNativeDraw f = {.readable = c->readable, .readable_user = c->readable_user};
		g_pagain.on = false;
		g_ndraw_maps = 0;
		NextCpGen();
		g_cponce++;
		if (CpSyncOut(&f, wimg[i], err, errlen)) continue;
		g_cponce_no++;
		if (FlushBatch(err, errlen)) return -1;
		CpFlushImgEntry(wimg[i]);
	}
	if (lane) return 1; // sent with those that follow it (LaneKick)
	return KickBatch(err, errlen) ? -1 : 1;
#undef NO
}
// ---- a dispatch made by its builder (BcpsShortCs) ----
#define SHCS_NO(i) do { g_shcs_no[i]++; return 1; } while (0)
static bool ShcsTools(void) { // whatever looks at single dispatches
	static int on = -1;
	if (on < 0) {
		static const char* const names[] = {"BCPS_NATIVE_SKIP_CS", "BCPS_NATIVE_PART_SAY", "BCPS_NATIVE_CS_WHY", "BCPS_NATIVE_CS_DUMP", "BCPS_NATIVE_DUMP_CS"};
		on = CpPhaseOn();
		for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) on |= getenv(names[i]) && *getenv(names[i]);
	}
	return on;
}
static bool CsSimpleAsk(const BcpsNativeCompute* c);
int bcps_native_compute_short(const BcpsNativeCompute* c, char* err, size_t errlen) {
	const BcpsShortCs* const s = c->sh;
	SyncNow(0);
	g_lane.took = false, g_lane.ib0 = g.batch.ib_bytes;
	if (!g.open || g.poisoned || g_pb.pending || !g_fast_draw || !g.cp_enabled || !g_arena.handle || !g.slots.cpu || !g.ib.cpu || c->lane || !GuestOutOn() || !CpqOn() || !bcps_native_gpu_part_on() || ShortTools() || ShcsTools()) SHCS_NO(0);
	if (CsSimpleAsk(c)) SHCS_NO(1);
	if (g.batch.ndraws && (g.batch.ndraws + 32 >= (int)BATCH_SLOTS || g.batch.nbo > BO_LIST_MAX - 256 || g.batch.ntgt > BATCH_TGT_MAX - 64 || g.batch.ib_bytes + 512 * 1024 > g.ib.size || g.ndyn > DYN_MAX - 64)) SHCS_NO(2);
	TargetsRefreshActive();
	for (uint32_t i = 0; i < s->nrange; i++) {
		const BcpsCsRange* const r = &s->range[i];
		if (AnyTargetOverlaps(r->base, r->size)) SHCS_NO(3);
		if (r->base < g_thtile_hi && r->base + r->size > g_thtile_lo) SHCS_NO(4);
		if (CpDirtyOverlap(r->base, r->size)) SHCS_NO(5);
		if (!r->snapped && VmPrefix(r->base, r->size) < r->size) SHCS_NO(6);
	}
	const uint32_t slot = SlotFind(-1);
	if (slot == BATCH_SLOTS) SHCS_NO(2);
	if (!g.batch.ndraws) ClearDyn();
	const int dyn0 = g.ndyn;
	NextCpGen();
	NextTargetGen();
	g_ndraw_imgs = g_ndraw_maps = 0;
	g.live_draw = true;
	const BcpsNativeDraw fake = {.readable = c->readable, .readable_user = c->readable_user, .live_targets = true};
	const uint64_t code_va = bcps_native_code_va(c->code, c->code_dw);
	if (!code_va) SHCS_NO(7);
	for (uint32_t i = 0; i < s->nrange; i++) {
		const BcpsCsRange* const r = &s->range[i];
		if (r->fill) DeadFilled(r->base, r->size, r->fill == 1);
		if (r->snapped) continue;
		DIRECT('b', r->base, r->size);
		if (MapFast(r->base, r->size)) {
			g_mfast_hit++;
			continue;
		}
		g_mfast_miss++;
		Range one[1];
		int   n = 0;
		if (AddRange(&fake, one, &n, r->base, r->size, "guest binding", err, errlen) || (n && RegisterMapRange(&fake, one[0].lo, one[0].hi - one[0].lo, true, err, errlen))) SHCS_NO(8);
	}
	for (int i = 0; i < c->nbuffers; i++)
		if (CacheDropWaits(c->buffers[i].base, c->buffers[i].size) || !GuestOutMap(&fake, c->buffers[i].base, c->buffers[i].size, err, errlen)) SHCS_NO(9);
	if (g.poisoned) return -1;
	if (g.ndyn != dyn0 || g.batch.slot_used[slot] || g.batch.ntgt + c->nbuffers > BATCH_TGT_MAX) SHCS_NO(10);

	const uint64_t fence_va = g.slots.va + (uint64_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE;
	memset(g.slots.cpu + (size_t)slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE, 0, 64); // write-combined, as for draws
	const bool plain = CsSideOn() && c->guest_sync;
	uint32_t   ib[BCPS_CS_WORDS + 64], n = 0;
	g_npart++;
	g_side_no[!plain ? 0 : g_cs_prev.seq != g.batch.seq ? 1 : g_cs_prev.end != g.batch.ib_bytes ? 2 : g_cs_prev.sync != c->guest_sync ? 3 : g_cs_prev.wait < g_kick_off ? 4 : 5]++;
	if (plain && g_cs_prev.sync == c->guest_sync && g_cs_prev.seq == g.batch.seq && g_cs_prev.end == g.batch.ib_bytes && g_cs_prev.wait >= g_kick_off) {
		uint32_t* const w = (uint32_t*)((uint8_t*)g.ib.cpu + g_cs_prev.wait);
		w[0] = w[1] = 0xFFFF1000u;
		g_nside++;
	} else n = BatchCsBarrier(ib, fence_va + 0x20);
	memcpy(ib + n, s->w, s->nw * 4);
	ib[n + 2] = (uint32_t)(code_va >> 8), ib[n + 3] = (uint32_t)(code_va >> 40);
	n += s->nw;
	const uint64_t wait_at = g.batch.ib_bytes + n * 4ull;
	n += BatchCsEnd(ib + n, fence_va);
	while (n % 8) ib[n++] = 0xFFFF1000u;
	for (int i = 0; i < c->nbuffers; i++) {
		(void)BatchNoteTarget(c->buffers[i].base, c->buffers[i].size);
		GWrite(c->buffers[i].base, c->buffers[i].size);
		CacheDropViewsRangeKeep(c->buffers[i].base, c->buffers[i].size);
	}
	memcpy((uint8_t*)g.ib.cpu + g.batch.ib_bytes, ib, n * 4);
	static uint64_t fixed_seq = ~0ull; // the buffers every dispatch has, once in each batch
	static int      fixed_heap = -1;
	if (fixed_seq != g.batch.seq || fixed_heap != g_heap_nmore + (g_tab_bo.handle ? 100 : 0)) {
		fixed_seq = g.batch.seq, fixed_heap = g_heap_nmore + (g_tab_bo.handle ? 100 : 0);
		const uint32_t h[] = {g.ib.handle, g.slots.handle, g_arena.handle, g_snap_bo.handle, g.gds.handle, g.nullimg.handle};
		for (size_t i = 0; i < sizeof(h) / 4; i++) BatchAddBoCat(h[i], 0);
		HeapUse();
	}
	BatchNoteUsed();
	g.batch.ib_bytes += n * 4;
	g.batch.slot_used[slot] = true;
	BatchDraw* const bd = &g.batch.draw[g.batch.ndraws++];
	bd->op = g_op_seq, bd->lane = 0, bd->slot = slot;
	GpuTs("part", (uint32_t)c->prog_hash, 0, NULL, 0, 0, 0);
	g.batch.dyn_end = g.ndyn;
	GpuTsSize(c->dim[0], c->dim[1], (c->dim[2] > 999 ? 999 : c->dim[2]) * 100 + (uint32_t)(c->nbuffers > 9 ? 9 : c->nbuffers));
	g_cs_prev.seq = g.batch.seq, g_cs_prev.end = g.batch.ib_bytes, g_cs_prev.wait = wait_at, g_cs_prev.sync = plain ? c->guest_sync : 0;
	g.st.computes++, g_part_cs++, g_shcs_n++;
	return KickBatch(err, errlen) ? -1 : 0;
}
// The counts of an indirect draw or dispatch, once everything before it is finished.
static int PartReadArgs(uint64_t va, uint32_t* out, uint32_t n, char* err, size_t errlen) {
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	CpFlushOverlapForRead(va, n * 4, NULL, NULL);
	memcpy(out, (const void*)(uintptr_t)va, n * 4);
	g_part_no[7]++;
	return 0;
}
// The IB of an indirect draw with the draw packet replaced, or with the real counts when nothing is in flight.
// Returns the length in dwords, 0 for a draw of nothing, -1 on error.
static int PartDrawIb(const BcpsNativeDraw* d, uint32_t* out, size_t max, char* err, size_t errlen) {
	size_t at = d->nib, ninst = d->nib;
	for (size_t i = 0; i < d->nib;) {
		const uint32_t h = d->ib[i];
		if (h == 0xFFFF1000u) {
			i++;
			continue;
		}
		if (h >> 30 != 3) break;
		const uint32_t op = (h >> 8) & 0xff, len = ((h >> 16) & 0x3fff) + 2;
		if (op == 0x2F) ninst = i;
		if (op == 0x2D || op == 0x27) at = i;
		i += len;
	}
	if (at >= d->nib || ninst >= d->nib || d->nib + 24 > max) {
		SetErr(err, errlen, "indirect draw: no draw packet in the IB");
		return -1;
	}
	const bool indexed = ((d->ib[at] >> 8) & 0xff) == 0x27;
	if (!g.batch.ndraws || !bcps_native_gpu_part_on() || (bcps_native_live() & 8)) {
		uint32_t a[3];
		if (PartReadArgs(d->indirect_va, a, 3, err, errlen)) return -1;
		if (!a[0] || !a[1]) return 0;
		if (indexed && a[2]) { // the first index: the GPU's own way
			if (bcps_native_gpu_part_on()) goto gpu;
			SetErr(err, errlen, "indirect draw: first index %u", a[2]);
			return -1;
		}
		memcpy(out, d->ib, d->nib * 4);
		out[ninst + 1] = a[1];
		out[at + (indexed ? 4 : 1)] = a[0];
		return (int)d->nib;
	}
gpu:;
	const size_t old = indexed ? 6 : 3;
	memcpy(out, d->ib, at * 4);
	size_t n = at;
	const uint64_t base = d->indirect_va & ~0xffull;
	out[n++] = 3u << 30 | 0x42u << 8, out[n++] = 0; // PFP_SYNC_ME
	out[n++] = 3u << 30 | 2u << 16 | 0x11u << 8, out[n++] = 1, out[n++] = (uint32_t)base, out[n++] = (uint32_t)(base >> 32); // SET_BASE
	if (indexed) {
		out[n++] = 3u << 30 | 1u << 16 | 0x26u << 8, out[n++] = d->ib[at + 2], out[n++] = d->ib[at + 3]; // INDEX_BASE
		out[n++] = 3u << 30 | 0x13u << 8, out[n++] = d->ib[at + 1];                                       // INDEX_BUFFER_SIZE
	}
	// The packet stores the base vertex and instance (both 0 here) in two user SGPRs our vertex shaders never have.
	out[n++] = 3u << 30 | 3u << 16 | (indexed ? 0x25u : 0x24u) << 8;
	out[n++] = (uint32_t)(d->indirect_va - base), out[n++] = 0x4C + 30, out[n++] = 0x4C + 31;
	out[n++] = d->ib[at + (indexed ? 5 : 2)];
	size_t end = d->nib;
	while (end > at + old && d->ib[end - 1] == 0xFFFF1000u) end--;
	memcpy(out + n, d->ib + at + old, (end - at - old) * 4);
	n += end - at - old;
	while (n % 8) out[n++] = 0xFFFF1000u;
	g_part_draw++;
	return (int)n;
}

static int NativeComputeOnceImpl(const BcpsNativeCompute* c, char* err, size_t errlen) {
	GapHookStart();
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	if (c && !c->indirect_va && (!c->dim[0] || !c->dim[1] || !c->dim[2])) return 0; // no groups: nothing happens
	StepCompute(c);
	if (HtileReadyCompute(c, err, errlen)) return -1;
	BcpsNativeCompute direct;
	if (c && (c->gpu_part || c->indirect_va)) {
		const int pr = c->gpu_part && bcps_native_gpu_part_on() ? PartTry(c, err, errlen) : 0;
		g_lane.prep = false;
		if (pr) {
			GapHookEnd(2, g.st.computes);
			return pr < 0 ? -1 : 0;
		}
		if (c->indirect_va) {
			direct = *c;
			if (PartReadArgs(c->indirect_va, direct.dim, 3, err, errlen)) return -1;
			direct.indirect_va = 0;
			c = &direct;
		}
	}
	if (CpqOn()) {
		const int qr = CpqTry(c, err, errlen);
		if (qr) {
			GapHookEnd(2, g.st.computes);
			return qr < 0 ? -1 : 0;
		}
	}
	{
		static int why = -1;
		if (why < 0) why = getenv("BCPS_NATIVE_CS_WHY") ? atoi(getenv("BCPS_NATIVE_CS_WHY")) : 0;
		if (why && g_frame_no % (uint64_t)why == 0)
			fprintf(stderr, "NATIVE-CS-WHY frame=%llu %08x part=%d why=%d ndraws=%d nb=%d nw=%d ni=%d dim=%ux%ux%u raw=%llu:%#llx %#llx+%#llx w%llu\n", (unsigned long long)g_frame_no, c ? (uint32_t)c->prog_hash : 0,
			        c ? c->gpu_part : 0, g_part_last, g.batch.ndraws, c ? c->nbuffers : 0, c ? c->nwimages : 0, c ? c->nimages : 0, c ? c->dim[0] : 0, c ? c->dim[1] : 0, c ? c->dim[2] : 0,
			        (unsigned long long)g_rawno[0], (unsigned long long)g_rawno[1], (unsigned long long)g_rawno[2], (unsigned long long)g_rawno[3], (unsigned long long)g_rawno[4]);
		if (why && g_frame_no % (uint64_t)why == 0 && c)
			for (int i = 0; i < c->nwimages + c->nimages; i++) {
				const BcpsNativeImage* m = i < c->nwimages ? &c->wimages[i] : &c->images[i - c->nwimages];
				fprintf(stderr, "NATIVE-CS-IMG %08x %s %#llx+%#x %ux%ux%u layers=%u levels=%u mip=%d bits=%u tiling=%u type=%u pend=%d dirty=%d\n", (uint32_t)c->prog_hash,
				        i < c->nwimages ? "W" : "R", (unsigned long long)m->base, m->tiling.size, m->tiling.width, m->tiling.height, m->tiling.depth, m->tiling.layers, m->tiling.levels,
				        m->single_mip ? (int)m->mip : -1, m->tiling.bits, (m->sharp[3] >> 20) & 0x1fu, m->sharp[3] >> 28, BatchOverlapsPending(m->base, m->tiling.size), CpDirtyOverlap(m->base, m->tiling.size));
			}
		if (why && g_frame_no % (uint64_t)why == 0 && c && c->meta)
			for (int i = 0; i < c->nwimages + c->meta->nbind; i++) {
				uint64_t b, sz;
				if (i < c->nwimages) b = c->wimages[i].base, sz = c->wimages[i].tiling.size;
				else {
					const P4gMetaBind* mb = &c->meta->bind[i - c->nwimages];
					if (mb->type != P4G_BIND_GUEST || mb->navail < 3) continue;
					const uint32_t st = (mb->words[1] >> 16) & 0x3FFF;
					b = (uint64_t)mb->words[0] | (uint64_t)(mb->words[1] & 0xFFF) << 32, sz = P4gVBytes(mb->words);
				}
				for (int k = 0; k < g.ntargets_active; k++) {
					const NTarget* x = &g.targets[g.targets_active[k]];
					if (!x->on || !x->guest_va || !RangeOverlap(b, sz, x->guest_va, TargetGuestSize(x))) continue;
					fprintf(stderr, "NATIVE-CS-OVER %08x %s %#llx+%#llx %ux%u/%u target %#llx+%#llx %ux%u bpe=%u kind=%u sw=%u used %llu frames ago\n",
					        (uint32_t)c->prog_hash, i < c->nwimages ? "image" : "buffer", (unsigned long long)b, (unsigned long long)sz,
					        i < c->nwimages ? c->wimages[i].tiling.width : 0, i < c->nwimages ? c->wimages[i].tiling.height : 0,
					        i < c->nwimages ? c->wimages[i].tiling.bits : 0, (unsigned long long)x->guest_va, (unsigned long long)TargetGuestSize(x),
					        x->width, x->height, x->bpe, x->kind, x->sw_mode, (unsigned long long)(g_frame_no - x->use_frame));
				}
			}
		g_part_last = 0;
	}
	// Draws queued before this dispatch must be finished first. With BCPS_NATIVE_CP_ASYNC_FLUSH the batch is only
	// submitted here; the compute CS below depends on it and the CPU does not wait until that compute's own wait
	// (the wrapper NativeComputeOnce finalizes the batch on every other exit).
	if (&g_tl_on && g_tl_on && c && c->meta) {
		fprintf(stderr, "TL-CLASSIC %08x dim=%ux%ux%u nb=%d nw=%d ni=%d", (uint32_t)c->prog_hash, c->dim[0],
		        c->dim[1], c->dim[2], c->nbuffers, c->nwimages, c->nimages);
		for (int i = 0; i < c->nwimages; i++) {
			const BcpsNativeImage* w = &c->wimages[i];
			fprintf(stderr, " w[%#llx+%#llx %ux%ux%u bits=%u lv=%u mip=%d]", (unsigned long long)w->base, (unsigned long long)w->tiling.size,
			        w->tiling.width, w->tiling.height, w->tiling.layers, w->tiling.bits, w->tiling.levels, w->single_mip ? w->mip : -1);
			for (int k = 0; k < g.ntargets_active; k++) {
				const NTarget* x = &g.targets[g.targets_active[k]];
				if (x->on && x->guest_va && RangeOverlap(w->base, w->tiling.size, x->guest_va, TargetGuestSize(x)))
					fprintf(stderr, " tgt[%#llx+%#llx k%u %ux%u bpe=%u]", (unsigned long long)x->guest_va, (unsigned long long)TargetGuestSize(x),
					        x->kind, x->width, x->height, x->bpe);
			}
		}
		for (int i = 0; i < c->meta->nbind; i++) {
			const P4gMetaBind* b = &c->meta->bind[i];
			if (b->type != P4G_BIND_GUEST) continue;
			const uint64_t bb = (uint64_t)b->words[0] | ((uint64_t)(b->words[1] & 0xFFF) << 32), st = (b->words[1] >> 16) & 0x3FFF;
			const uint64_t sz = P4gVBytes(b->words);
			fprintf(stderr, " %c[%#llx+%#llx st=%llu tgt=%d dirty=%d cm=%d]", b->written ? 'W' : 'R', (unsigned long long)bb, (unsigned long long)sz,
			        (unsigned long long)st, AnyTargetOverlaps(bb, sz), CpDirtyOverlap(bb, sz), BatchConflictMask(bb, sz));
		}
		fprintf(stderr, "\n");
	}
	CompAhead(c, err, errlen);
	if (g.batch.ndraws) {
		const bool want_async = ComputeAsyncFlushOk(c);
		if (FlushBatchCore(__LINE__, want_async, err, errlen)) return -1;
	}
	if (!c || !c->table || !c->meta || !c->code || !c->code_dw) {
		SetErr(err, errlen, "incomplete native compute");
		return -1;
	}
	const uint64_t big_code = c->code_dw * 4 > g.vs.size ? bcps_native_code_va(c->code, c->code_dw) : 0;
	if (c->code_dw * 4 > g.vs.size && !big_code) {
		SetErr(err, errlen, "compute shader code too large");
		return -1;
	}
	for (int i = 0; i < 3; i++) {
		if (!c->num_thread[i] || c->num_thread[i] > 1024) {
			SetErr(err, errlen, "bad compute workgroup size");
			return -1;
		}
	}
	for (int bi = 0; bi < c->meta->nbind; bi++) {
		const P4gMetaBind* mb = &c->meta->bind[bi];
		if (mb->type != P4G_BIND_GUEST || !mb->has_sharp || mb->navail < 4) continue;
		const uint64_t bb = (uint64_t)mb->words[0] | ((uint64_t)(mb->words[1] & 0xFFF) << 32);
		const uint32_t st = (mb->words[1] >> 16) & 0x3FFF;
		RTRACE(bb, P4gVBytes(mb->words), "classic cs %#llx %s %#llx stride=%u rec=%u\n",
		       (unsigned long long)c->prog_hash, mb->written ? "writes" : "reads", (unsigned long long)bb, st, mb->words[2]);
	}
	// A zero workgroup count is a valid no-op dispatch (vkCmdDispatch groupCount 0 does nothing).
	if (!c->dim[0] || !c->dim[1] || !c->dim[2]) {
		if (g.env_trace)
			fprintf(stderr, "NATIVE-COMPUTE-NOOP dims=%ux%ux%u wg=%ux%ux%u\n", c->dim[0], c->dim[1], c->dim[2],
			        c->num_thread[0], c->num_thread[1], c->num_thread[2]);
		return 0;
	}
	if (!DimsOk(c->dim)) {
		SetErr(err, errlen, "bad compute dispatch size %ux%ux%u (workgroup %ux%ux%u)", c->dim[0], c->dim[1], c->dim[2],
		       c->num_thread[0], c->num_thread[1], c->num_thread[2]);
		return -1;
	}
	const uint32_t user_sgprs = (c->rsrc2 >> 1) & 0x1fu;
	if (user_sgprs != 2) {
		SetErr(err, errlen, "compute own ABI expects 2 user SGPRs, got %u", user_sgprs);
		return -1;
	}
	const bool trace = g.env_trace;
	const double t_all0 = NowUs();
	ClearDyn();
	NextCpGen();
	const bool cp_mode = g.cp_enabled;
	NextTargetGen();
	g_ndraw_imgs = 0;
	g_ndraw_maps = 0;
	g.live_draw = true;
	g_prep_slot = -1; // no in-batch blits: this dispatch is submitted on its own
	BcpsNativeDraw fake = {0};
	fake.readable = c->readable;
	fake.readable_user = c->readable_user;
	fake.live_targets = true;
	fake.meta[0] = c->meta;
	fake.images = c->images;
	fake.nimages = c->nimages;
	int rc = -1;
	TargetsRefreshActive();
	if (RegisterGuestSkip(&fake, c->snapped, err, errlen)) goto fail;
	const double t_reg = NowUs();
	uint8_t table[P4G_TABLE_MAX];
	const size_t table_bytes = c->table_bytes;
	memcpy(table, c->table, table_bytes);
	for (int bi = 0; bi < c->meta->nbind; bi++) {
		const P4gMetaBind* mb = &c->meta->bind[bi];
		if (mb->type != P4G_BIND_GDS) continue;
		const int slot = (int)mb->index;
		if (slot < 0 || slot >= P4G_BIND_MAX) {
			SetErr(err, errlen, "GDS binding slot %d outside the table", slot);
			goto fail;
		}
		uint32_t d10[4];
		RawBufferDesc(g.gds.va, GDS_BYTES, d10);
		memcpy(table + P4G_BIND_AT(slot), d10, 16);
	}
	// Read-only guest buffers that touch a live native target must see the target's rendered bytes, not the
	// stale guest RAM behind it (PS4 graphics and compute share memory: e.g. a compute copy of a depth/HDR
	// target). A fully contained range points straight at the target BO (linearized first for tiled colour
	// targets so the guest shader sees a packed image rather than the gfx10 addrlib layout); a partially
	// overlapping range gets a shadow BO with guest bytes and the target's current bytes patched in.
	const double ro0 = NowUs();
	uint32_t lin_w = 0, lin_h = 0, lin_bpe = 0;
	GcnTiling lin_tl = {0};
	bool lin_tl_valid = false;
	bool any_target_read = false;
	uint64_t lin_slot_mask = 0;
	for (int bi = 0; bi < c->meta->nbind; bi++) {
		const P4gMetaBind* mb = &c->meta->bind[bi];
		if (mb->type != P4G_BIND_GUEST || mb->written || !mb->has_sharp || mb->navail < 3) continue;
		const int mb_slot = (int)mb->index;
		if (mb_slot < 0 || mb_slot >= P4G_BIND_MAX) continue;
		const uint64_t base = (uint64_t)mb->words[0] | ((uint64_t)(mb->words[1] & 0xFFF) << 32);
		const uint32_t stride = (mb->words[1] >> 16) & 0x3FFF;
		const uint64_t size = P4gVBytes(mb->words);
		if (!base || !size || size > 0xffffffffull || base + size < base) continue;
		const uint64_t end = base + size;
		NTarget* direct = NULL;
		bool overlap = false;
		for (int ti = 0; ti < g.ntargets_active; ti++) {
			NTarget* t = &g.targets[g.targets_active[ti]];
			if (!t->bo.size || !t->guest_va) continue;
			const uint64_t tlo = t->guest_va, thi = tlo + TargetGuestSize(t);
			if (end <= tlo || thi <= base) continue;
			overlap = true;
			any_target_read = true;
			// Compute buffer descriptors may cover a little allocation padding beyond the visible
			// surface (Bloodborne's target copy shader asks for 0x1800 bytes past a 0x240000 target).
			// Treat that as the same target instead of a partial overlap: the packed linear view
			// still carries every pixel, and the trailing bytes are not part of the surface.
			if (base >= tlo && end <= thi) {
				direct = t;
				break;
			}
			if (base == tlo && size >= TargetGuestSize(t) &&
			    (end <= thi + 0x10000ull || (t->size && size <= t->size))) {
				direct = t;
				break;
			}
		}
		if (direct) {
			uint32_t d10[4];
			const uint64_t lbytes = (uint64_t)direct->width * direct->height * direct->bpe;
			if ((direct->kind == 0 || direct->kind == 1) && direct->sw_mode != 0 && direct->bo.cpu &&
			    g.surface_linear_fn && direct->width && direct->height && direct->bpe &&
			    base == direct->guest_va && size >= lbytes && size >= TargetGuestSize(direct)) {
				TgDiagAdd(g_rodiag, &g_rodiag_n, direct->width, direct->height, (uint32_t)size, 0, direct->bpe,
				          direct->kind, direct->sw_mode, 0);
				// Tiled live colour/depth target bound as a raw read-only guest buffer: expose its packed linear
				// view for the compute dispatch. Its guest writeback is later re-tiled into the target's PS4
				// layout (CpFlushBufEntry), the bytes shadPS4's Vulkan compute path leaves in memory.
				const double rolin0 = NowUs();
				// Both the cached and the plain linearize below read the target BO on the CPU.
				AsyncDynTargetRead(direct);
				NBo sh;
				const int lin_kind = direct->kind == 1 ? (direct->depth_stencil ? 2 : 0) : 1;
				const int target_slot = (int)(direct - g.targets);
				const int ro_rc = RoLinearCache(target_slot, direct, size, (uint32_t)lbytes, lin_kind, &sh, err, errlen);
				if (ro_rc < 0) goto fail;
				if (ro_rc == 0) {
					const double trnew = NowUs();
					if (NewShadow(size, &sh, err, errlen)) goto fail;
					g_p_ro_new_us += (uint64_t)(NowUs() - trnew);
					char lerr[256] = "";
					const double lin0 = NowUs();
					if (g.surface_linear_fn(lin_kind, direct->width, direct->height, direct->bpe, direct->width,
					                        direct->height, direct->bo.cpu, direct->bo.size, sh.cpu, lerr,
					                        sizeof(lerr))) {
						SetErr(err, errlen, "compute target %#llx linearize: %s", direct->guest_va,
						       lerr[0] ? lerr : "failed");
						goto fail;
					}
					g_p_lin_us += (uint64_t)(NowUs() - lin0);
					g_p_lin_n++;
					const double trfl = NowUs();
					if (size > lbytes) memset(sh.cpu + lbytes, 0, (size_t)(size - lbytes));
					FlushCpu(sh.cpu, sh.size);
					g_p_ro_flush_us += (uint64_t)(NowUs() - trfl);
				}
				g_p_ro_lin_us += (uint64_t)(NowUs() - rolin0);
				RawBufferDesc(sh.va, size, d10);
				memcpy(table + P4G_BIND_AT(mb_slot), d10, 16);
				TargetUse(direct);
				lin_slot_mask |= 1ull << (mb_slot & 63);
				if (!lin_w) {
					lin_w = direct->width;
					lin_h = direct->height;
					lin_bpe = direct->bpe;
					lin_tl_valid = direct->have_ps4_tl;
					if (lin_tl_valid) lin_tl = direct->ps4_tl;
				} else if (lin_w != direct->width || lin_h != direct->height || lin_bpe != direct->bpe ||
				           lin_tl_valid != direct->have_ps4_tl ||
				           (lin_tl_valid && memcmp(&lin_tl, &direct->ps4_tl, sizeof(lin_tl)) != 0)) {
					lin_w = lin_h = lin_bpe = 0; // mixed geometries: do not guess a destination layout
					lin_tl_valid = false;
				}
			} else {
				RawBufferDesc(direct->bo.va + (base - direct->guest_va), size, d10);
				memcpy(table + P4G_BIND_AT(mb_slot), d10, 16);
				TargetUse(direct);
			}
		} else if (overlap) {
			const double part0 = NowUs();
			CpFlushOverlapForRead(base, size, NULL, NULL);
			NBo sh;
			if (NewShadow(size, &sh, err, errlen)) goto fail;
			const void* src = (const void*)(uintptr_t)base;
			memcpy(sh.cpu, src, (size_t)size);
			for (int ti = 0; ti < g.ntargets_active; ti++) {
				NTarget* t = &g.targets[g.targets_active[ti]];
				if (!t->bo.size || !t->guest_va) continue;
				const uint64_t tlo = t->guest_va, thi = tlo + TargetGuestSize(t);
				const uint64_t olo = base > tlo ? base : tlo, ohi = end < thi ? end : thi;
				if (ohi <= olo) continue;
				AsyncDynTargetRead(t); // CPU copy out of a target BO the pending batch may still be writing
				memcpy(sh.cpu + (olo - base), t->bo.cpu + (olo - tlo), (size_t)(ohi - olo));
			}
			FlushCpu(sh.cpu, sh.size);
			g_p_ro_part_us += (uint64_t)(NowUs() - part0);
			g_p_ro_part_n++;
			uint32_t d10[4];
			RawBufferDesc(sh.va, size, d10);
			memcpy(table + P4G_BIND_AT(mb_slot), d10, 16);
		}
	}
	g_p_ro_us += (uint64_t)(NowUs() - ro0);
	struct {
		int      slot;
		int      dyn;
		uint64_t base, size;
	} written[32];
	int nwritten = 0;
	WriteImage wimgs[32];
	int nwimgs = 0;
	CpBuf* cbufs[32];
	bool cbuf_overlap[32] = {false};
	int ncbufs = 0;
	CpImg* cimgs[32];
	int ncimgs = 0;
	if (c->nbuffers > (int)(sizeof(written) / sizeof(written[0])) ||
	    c->nwimages > (int)(sizeof(wimgs) / sizeof(wimgs[0]))) {
		SetErr(err, errlen, "too many written compute bindings");
		goto fail;
	}
	const double bw0 = NowUs();
	for (int i = 0; i < c->nbuffers; i++) {
		const BcpsNativeBuffer* b = &c->buffers[i];
		if (b->slot < 0 || b->slot >= P4G_BIND_MAX || !b->base || !b->size || b->size > 0xffffffffull ||
		    !CanRead(&fake, b->base, b->size)) {
			SetErr(err, errlen, "written compute buffer slot %d is not readable guest memory", b->slot);
			goto fail;
		}
		if (cp_mode) {
			// A dispatch that linearized a native target needs the packed shadow layout and tiled writeback.
			// Target-overlapping raw buffers also stay in shadow form for SyncTargetsFromSourceEx.
			bool target_overlap = false;
			for (int ti = 0; ti < g.ntargets_active && !target_overlap; ti++) {
				NTarget* t = &g.targets[g.targets_active[ti]];
				if (t->on && t->guest_va &&
				    RangeOverlap(b->base, b->size, t->guest_va, TargetGuestSize(t)))
					target_overlap = true;
			}
			// The shader of such a dispatch wrote packed rows. Written straight into guest pages they would never be
			// laid back into the PS4 tiling the game samples them with, whether or not a target lives there.
			if (lin_slot_mask) target_overlap = true;
			const bool allow_direct = !target_overlap;
			g.st.cp_buf_direct_calls++;
			if (!allow_direct) {
				g.st.cp_buf_direct_deny++;
				if (target_overlap) g.st.cp_buf_direct_deny_target++;
				else g.st.cp_buf_direct_deny_lin++;
				if (g.env_cp_direct_dbg) {
					static uint64_t seen[256];
					static int nseen;
					bool known = nseen >= 256;
					for (int k = 0; k < nseen && !known; k++) known = seen[k] == b->base;
					if (!known) {
						seen[nseen++] = b->base;
						fprintf(stderr, "NATIVE-CP-DIRECT deny frame %llu base=%#llx size=%llu lin_w=%u lin_tl=%d lin_slots=%#llx\n",
						        (unsigned long long)g_frame_no, (unsigned long long)b->base, (unsigned long long)b->size,
						        lin_w, lin_tl_valid ? 1 : 0, (unsigned long long)lin_slot_mask);
						for (int ti = 0; ti < g.ntargets_active; ti++) {
							const NTarget* t = &g.targets[g.targets_active[ti]];
							if (t->on && t->guest_va && RangeOverlap(b->base, b->size, t->guest_va, TargetGuestSize(t)))
								fprintf(stderr, "NATIVE-CP-DIRECT   target %#llx+%llu %ux%u bpe %u kind %u sw %u, last used in frame %llu\n",
								        (unsigned long long)t->guest_va, (unsigned long long)TargetGuestSize(t), t->width,
								        t->height, t->bpe, t->kind, t->sw_mode, (unsigned long long)t->use_frame);
						}
					}
				}
			}
			const double cbg0 = NowUs();
			CpBuf* e = CpGetBuf(b->base, b->size, allow_direct, err, errlen);
			g_p_cpbuf_get_us += (uint64_t)(NowUs() - cbg0);
			if (!e) goto fail;
			if (e->direct) CpNoteDirectUse(e);
			e->lin_img = false; // metadata is set below only if this dispatch copied a native target
			uint32_t d10[4];
			RawBufferDesc(CpBufVa(e), b->size, d10);
			memcpy(table + P4G_BIND_AT(b->slot), d10, 16);
			cbuf_overlap[ncbufs] = target_overlap;
			cbufs[ncbufs++] = e;
			continue;
		}
		NBo sh_local;
		if (NewShadow(b->size, &sh_local, err, errlen)) goto fail;
		NBo* sh = &g.dyn[g.ndyn - 1];
		memcpy(sh->cpu, (const void*)(uintptr_t)b->base, (size_t)b->size);
		FlushCpu(sh->cpu, sh->size);
		uint32_t d10[4];
		RawBufferDesc(sh->va, b->size, d10);
		memcpy(table + P4G_BIND_AT(b->slot), d10, 16);
		written[nwritten].slot = b->slot;
		written[nwritten].dyn = g.ndyn - 1;
		written[nwritten].base = b->base;
		written[nwritten].size = b->size;
		nwritten++;
	}
	g_p_buf_us += (uint64_t)(NowUs() - bw0);
	const double wi0 = NowUs();
	for (int i = 0; i < c->nwimages; i++) {
		if (cp_mode) {
			CpGeom gm;
			const double cpi0 = NowUs();
			if (CpParseWriteImage(&fake, &c->wimages[i], &gm, err, errlen)) goto fail;
			g_p_cpimg_parse_us += (uint64_t)(NowUs() - cpi0);
			const double cig0 = NowUs();
			CpImg* e = CpGetImg(&c->wimages[i], &gm, err, errlen);
			g_p_cpimg_get_us += (uint64_t)(NowUs() - cig0);
			if (!e) goto fail;
			const double cid0 = NowUs();
			if (!CpWriteDesc(&c->wimages[i], e, table, err, errlen)) goto fail;
			g_p_cpimg_desc_us += (uint64_t)(NowUs() - cid0);
			cimgs[ncimgs++] = e;
		} else {
			if (PrepareWriteImage(&fake, &c->wimages[i], table, &wimgs[nwimgs], err, errlen)) goto fail;
			nwimgs++;
		}
	}
	g_p_wi_us += (uint64_t)(NowUs() - wi0);
	const double t_writes = NowUs();
	for (int i = 0; i < c->nimages; i++) {
		if (PrepareImage(&fake, table, &c->images[i], err, errlen)) goto fail;
	}
	for (int i = 0; i < c->nsamplers; i++) {
		if (PrepareSampler(&c->samplers[i], table, err, errlen)) goto fail;
	}
	if (cp_mode) {
		// Read-only guest buffers can be pointed straight at a dirty persistent shadow BO (including a buffer
		// written earlier in this same dispatch). Any other dirty resource overlapping the range must be flushed
		// so the descriptor sees current guest bytes.
		for (int bi = 0; bi < c->meta->nbind; bi++) {
			const P4gMetaBind* mb = &c->meta->bind[bi];
			if (mb->type != P4G_BIND_GUEST || mb->written) continue;
			const int mb_slot = (int)mb->index;
			if (!mb->has_sharp || mb->navail < 3 || mb_slot < 0 || mb_slot >= P4G_BIND_MAX) continue;
			const uint64_t base = (uint64_t)mb->words[0] | ((uint64_t)(mb->words[1] & 0xFFF) << 32);
			const uint32_t stride = (mb->words[1] >> 16) & 0x3FFF;
			const uint64_t size = P4gVBytes(mb->words);
			if (!base || !size || size > 0xffffffffull) continue;
			bool patched = false;
			for (int j = 0; j < ncbufs && !patched; j++) {
				CpBuf* e = cbufs[j];
				if (base >= e->base && base + size <= e->base + e->size) {
					uint32_t d10[4];
					RawBufferDesc(CpBufVa(e) + (base - e->base), size, d10);
					memcpy(table + P4G_BIND_AT(mb_slot), d10, 16);
					CpUse(e);
					patched = true;
				}
			}
			for (int j = 0; j < g_cp_n && !patched; j++) {
				CpBuf* e = &g.cp_buf[j];
				if (e->on && e->dirty && base >= e->base && base + size <= e->base + e->size) {
					uint32_t d10[4];
					RawBufferDesc(CpBufVa(e) + (base - e->base), size, d10);
					memcpy(table + P4G_BIND_AT(mb_slot), d10, 16);
					CpUse(e);
					patched = true;
				}
			}
			if (!patched)
				CpFlushOverlapForRead(base, size, NULL, NULL);
			else if ((lin_slot_mask >> (mb_slot & 63)) & 1ull) {
				lin_w = lin_h = lin_bpe = 0; // the linearized binding was replaced by a dirty shadow
				lin_tl_valid = false;
			}
		}
	}
	const double t_reads = NowUs();
	const size_t code_bytes = c->code_dw * 4;
	if (!big_code) {
		memcpy(g.vs.cpu, c->code, code_bytes);
		FlushCpu(g.vs.cpu, code_bytes);
	}
	const uint64_t pgm_va = big_code ? big_code : g.vs.va;
	TableDims(c, table);
	VmMeta(c->meta, table, "cs", c->prog_hash);
	StepDump(c->prog_hash, c->code, c->code_dw * 4, table, table_bytes);
	if (SkipCs(c->prog_hash)) {
		SetErr(err, errlen, "left out (BCPS_NATIVE_SKIP_CS)");
		goto fail;
	}
	memcpy(g.table.cpu, table, table_bytes);
	FlushCpu(g.table.cpu, table_bytes);
	const double th1 = g.env_draw_timing ? NowUs() : 0;
	ComputeIb ib = {0};
	const uint32_t pgm[2] = {(uint32_t)(pgm_va >> 8), (uint32_t)(pgm_va >> 40)};
	ComputeSetSh(&ib, C_COMPUTE_PGM_LO, pgm, 2);
	const uint32_t rsrc12[2] = {c->rsrc1, c->rsrc2};
	ComputeSetSh(&ib, C_COMPUTE_PGM_RSRC1, rsrc12, 2);
	ComputeSetSh(&ib, C_COMPUTE_PGM_RSRC3, &c->rsrc3, 1);
	ComputeSetSh(&ib, C_COMPUTE_RESOURCE_LIMITS, &c->resource_limits, 1);
	const uint32_t zero = 0;
	ComputeSetSh(&ib, C_COMPUTE_TMPRING_SIZE, &zero, 1);
	const uint32_t all[2] = {0xffffffffu, 0xffffffffu};
	ComputeSetSh(&ib, C_COMPUTE_STATIC_THREAD_MGMT_SE0, all, 2);
	ComputeSetSh(&ib, C_COMPUTE_STATIC_THREAD_MGMT_SE2, all, 2);
	ComputeSetSh(&ib, C_COMPUTE_START_X, c->start, 3);
	ComputeSetSh(&ib, C_COMPUTE_NUM_THREAD_X, c->num_thread, 3);
	uint32_t ud[16] = {0};
	ud[0] = (uint32_t)g.table.va;
	ud[1] = (uint32_t)(g.table.va >> 32);
	ComputeSetSh(&ib, C_COMPUTE_USER_DATA_0, ud, user_sgprs);
	ComputeIbPush(&ib, ComputePkt3(C_PKT3_DISPATCH_DIRECT, 4));
	ComputeIbPush(&ib, c->dim[0]);
	ComputeIbPush(&ib, c->dim[1]);
	ComputeIbPush(&ib, c->dim[2]);
	ComputeIbPush(&ib, 1u | (c->start[0] | c->start[1] | c->start[2] ? 0 : 1u << 2) | 1u << 6); // COMPUTE_SHADER_EN | FORCE_START_AT_0 | ORDER_MODE
	while (ib.n & 7u) ComputeIbPush(&ib, 0xffff1000u);
	if (ib.n * 4 > 64 * 1024) {
		SetErr(err, errlen, "compute IB too large");
		goto fail;
	}
	// With a draw batch still in flight g.ib holds its IB at [0, ib_bytes): put this IB behind it. (If something
	// above already waited for the batch, g_pb.pending is false and offset 0 is free again.)
	const uint64_t cs_ib_off = g_pb.pending ? ((g.batch.ib_bytes + 255) & ~(uint64_t)255) : 0;
	if (cs_ib_off + (uint64_t)ib.n * 4 > g.ib.size) {
		SetErr(err, errlen, "compute IB does not fit behind the pending batch IB");
		goto fail;
	}
	memcpy((uint8_t*)g.ib.cpu + cs_ib_off, ib.dw, ib.n * 4);
	FlushCpu((uint8_t*)g.ib.cpu + cs_ib_off, ib.n * 4);
	const double th2 = g.env_draw_timing ? NowUs() : 0;
	struct drm_amdgpu_bo_list_entry entries[BO_LIST_MAX];
	uint32_t ne = 0;
#define ADD_BO(h)                                                                                                    \
	do {                                                                                                             \
		const uint32_t hh = (h);                                                                                     \
		if (hh && !BoLocal(hh)) {                                                                                                    \
			bool seen = false;                                                                                       \
			for (uint32_t ei = 0; ei < ne; ei++)                                                                     \
				if (entries[ei].bo_handle == hh) {                                                                   \
					seen = true;                                                                                     \
					break;                                                                                           \
				}                                                                                                    \
			if (!seen && ne < BO_LIST_MAX) entries[ne++] = (struct drm_amdgpu_bo_list_entry){hh, 0};                 \
		}                                                                                                            \
	} while (0)
#define ADD_MAP(x)                                                                                                   \
	do {                                                                                                             \
		const uint32_t mh = (x);                                                                                     \
		if (!(mh & DM_MULTI)) ADD_BO(mh);                                                                            \
		else                                                                                                         \
			for (uint32_t mk = 0; mk < g_dmm[mh & ~DM_MULTI].n; mk++) ADD_BO(g_dmm[mh & ~DM_MULTI].h[mk]);           \
	} while (0)
	ADD_BO(g.ib.handle);
	ADD_BO(g.vs.handle);
	if (big_code) {
		ADD_BO(g.heap.handle);
		for (int i = 0; i < g_heap_nmore; i++) ADD_BO(g_heap_more[i].handle);
	}
	ADD_BO(g_tab_bo.handle);
	ADD_BO(g.table.handle);
	ADD_BO(g.nullimg.handle);
	for (int i = 0; i < UNI_BO_MAX; i++)
		if (g_uni_bo[i].bo.handle && g_uni_bo[i].frame == g_frame_no) ADD_BO(g_uni_bo[i].bo.handle);
	for (int i = 0; i < g_ncomp; i++)
		if (g_comp[i].use == g.target_gen) ADD_BO(g_comp[i].bo.handle);
	ADD_BO(g.gds.handle);
	for (int i = 0; i < TARGET_MAX; i++)
		if (g.targets[i].on && g.targets[i].last_use == g.target_gen) ADD_BO(g.targets[i].bo.handle);
	for (int ii = 0; ii < g_ndraw_imgs; ii++) {
		const int i = g_draw_imgs[ii];
		if (g.img_cache[i].on && g.img_cache[i].last_use == g.target_gen) ADD_BO(g.img_cache[i].bo.handle);
	}
	for (int ii = 0; ii < g_ndraw_maps; ii++) {
		const int i = g_draw_maps[ii];
		if (g.map_cache[i].on && g.map_cache[i].last_use == g.target_gen) ADD_MAP(g.map_cache[i].bo.handle);
	}
	if (cp_mode) {
		for (int i = 0; i < g_cp_n; i++) {
			if (g.cp_buf[i].on && g.cp_buf[i].last_use == g.cp_gen) ADD_MAP(g.cp_buf[i].bo.handle);
			if (g.cp_img[i].on && g.cp_img[i].last_use == g.cp_gen) ADD_BO(g.cp_img[i].bo.handle);
		}
	}
	for (int i = 0; i < g.ndyn; i++) ADD_MAP(g.dyn[i].handle);
	for (int i = 0; i < (int)(sizeof(g.ro_cache) / sizeof(g.ro_cache[0])); i++)
		if (g.ro_cache[i].on) ADD_BO(g.ro_cache[i].bo.handle);
#undef ADD_BO
#undef ADD_MAP
	if (g.env_draw_timing) {
		const double th3 = NowUs();
		g_p_ch_code_us += (uint64_t)(th1 - t_reads);
		g_p_ch_ib_us += (uint64_t)(th2 - th1);
		g_p_ch_bo_us += (uint64_t)(th3 - th2);
		g_p_ch_n++;
		g_p_ch_ne += ne;
	}
	if (ne == BO_LIST_MAX) {
		SetErr(err, errlen, "too many BOs in the compute submission list");
		goto fail;
	}
	(void)UserSubst(entries, &ne, BO_LIST_MAX);
	struct drm_amdgpu_bo_list_in list = {0};
	list.operation = ~0u;
	list.list_handle = ~0u;
	list.bo_number = ne;
	list.bo_info_size = sizeof(entries[0]);
	list.bo_info_ptr = (uintptr_t)entries;
	const double t_ib = NowUs();
	struct drm_amdgpu_cs_chunk_ib ibc = {0};
	ibc.va_start = g.ib.va + cs_ib_off;
	ibc.ib_bytes = ib.n * 4;
	ibc.ip_type = AMDGPU_HW_IP_COMPUTE;
	struct drm_amdgpu_cs_chunk chunks[3] = {
		{AMDGPU_CHUNK_ID_IB, sizeof(ibc) / 4, (uintptr_t)&ibc},
		{AMDGPU_CHUNK_ID_BO_HANDLES, sizeof(list) / 4, (uintptr_t)&list},
	};
	uint32_t nchunks = 2;
	// The draw batch submitted by the async flush is still executing: have the kernel start this job only after
	// that GFX job's fence signals (same context, GFX ring 0).
	struct drm_amdgpu_cs_chunk_dep dep = {0};
	if (g_pb.pending) {
		dep.ip_type = AMDGPU_HW_IP_GFX;
		dep.ip_instance = 0;
		dep.ring = 0;
		dep.ctx_id = g.ctx;
		dep.handle = g_pb.handle;
		chunks[nchunks++] = (struct drm_amdgpu_cs_chunk){AMDGPU_CHUNK_ID_DEPENDENCIES, sizeof(dep) / 4, (uintptr_t)&dep};
	}
	uint64_t chunk_ptrs[3] = {(uintptr_t)&chunks[0], (uintptr_t)&chunks[1], (uintptr_t)&chunks[2]};
	union drm_amdgpu_cs cs = {0};
	cs.in.ctx_id = g.ctx;
	cs.in.num_chunks = nchunks;
	cs.in.chunks = (uintptr_t)chunk_ptrs;
	if (g.poisoned) {
		// A guard that waited for the async draw batch failed: the context is dead, do not queue more work.
		SetErr(err, errlen, "GPU context poisoned by the pending draw batch");
		rc = -1;
		goto fail;
	}
	// The textures this dispatch samples may still be on their way (TexQueue). Without this wait it read what the copy held
	// before: a depth pyramid built level by level was always one level behind, and models vanished behind its old rubbish.
	TexWait();
	const bool step = g_step > 0 && g_step_key && StepTake(g_step_key);
	g_step_key = 0;
	if (step) StepLine("compute", NULL, 0);
	const double t_prep = NowUs();
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	rc = SubmitCs(&cs, NULL);
	for (int k = 0; (rc == -EFAULT || rc == -EPERM) && k < 8 && UserRepair(entries, ne); k++) {
		(void)UserSubst(entries, &ne, BO_LIST_MAX);
		list.bo_number = ne;
		rc = SubmitCs(&cs, NULL);
	}
	if (rc) {
		SetErr(err, errlen, "compute CS submit: %s", strerror(-rc));
		if (rc == -EPERM) g_cp_cs_eperm = true;
		goto fail;
	}
	union drm_amdgpu_wait_cs wc = {0};
	const int wr = WaitCs(&wc, cs.out.handle, AMDGPU_HW_IP_COMPUTE);
	clock_gettime(CLOCK_MONOTONIC, &t1);
	const int64_t state = ContextState();
	const double t_done = NowUs();
	const uint64_t wait_us = (uint64_t)((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3);
	g.st.computes++;
	g.st.prep_us += (uint64_t)(t_prep - t_all0);
	g.st.submit_us += (uint64_t)(t_done - t_prep);
	g.st.wait_us += wait_us;
	g.st.compute_register_us += (uint64_t)(t_reg - t_all0);
	g.st.compute_writes_us += (uint64_t)(t_writes - t_reg);
	g.st.compute_reads_us += (uint64_t)(t_reads - t_writes);
	g.st.compute_ib_us += (uint64_t)(t_prep - t_ib);
	g.st.compute_submit_us += (uint64_t)(t_done - t_prep);
	g.st.compute_wait_us += wait_us;
	if (wr || wc.out.status || state != 0) {
		SetErr(err, errlen,
		       "compute job did not finish in %.1f s (wait %d, status %" PRIu64
		       ", context state %#" PRIx64 ")",
		       (double)wait_us / 1e6, wr, (uint64_t)wc.out.status, (uint64_t)state);
		if (step) StepLine("STUCK", NULL, 0);
		g.poisoned = true;
		ClearDyn();
		return -1;
	}
	// The compute ran after the draw batch, so that job is complete too (the wait below returns at once and
	// proves it). Finalize before any writeback: those paths expect no batch in flight.
	if (g_pb.pending && PendingBatchWaitAt(0, err, errlen)) {
		rc = -1;
		goto fail;
	}
	if (cp_mode) {
		// The BOs now hold the GPU result. Guest memory stays untouched until a reader needs another view/layout
		// or the frame ends (BCPS_NATIVE_CS_FLUSH=end); sampled caches/targets at these bases are stale at once.
		if (lin_w && lin_h && lin_bpe && lin_tl_valid) {
			const uint64_t lbytes = (uint64_t)lin_w * lin_h * lin_bpe;
			for (int i = 0; i < ncbufs; i++) {
				CpBuf* e = cbufs[i];
				if (!e->direct && cbuf_overlap[i] && e->size >= lbytes && e->bo.size >= lbytes) {
					e->lin_img = true;
					e->lin_tl = lin_tl;
					e->lin_w = lin_w;
					e->lin_h = lin_h;
					e->lin_bpe = lin_bpe;
				}
			}
		}
		for (int i = 0; i < ncbufs; i++) {
			CpBuf* e = cbufs[i];
			if (e->direct) {
				// The GPU wrote guest pages directly; cached views/hashes/targets must be invalidated the same
				// way as the shadow writeback path. lin_w is zero here (direct targets stay in shadow form).
				double td = NowUs();
				const LincWb lw = LincWbPre(e->base, e->size);
				CacheDropViewsRangeKeep(e->base, e->size);
				g.st.compute_wb_drop_us += (uint64_t)(NowUs() - td);
				double ts = NowUs();
				if (SyncTargetsFromSourceEx(e->base, e->size, (const uint8_t*)(uintptr_t)e->base, 0, 0, 0, err,
				                            errlen))
					goto fail;
				LincWbPost(&lw, e->base, e->size);
				g.st.compute_wb_sync_us += (uint64_t)(NowUs() - ts);
				continue;
			}
			e->dirty = true;
			CpDirtyChanged();
			double td = NowUs();
			const LincWb lw = LincWbPre(e->base, e->size);
			CacheDropViewsRangeKeep(e->base, e->size);
			g.st.compute_wb_drop_us += (uint64_t)(NowUs() - td);
			double ts = NowUs();
			const int fsr = CpFlushAndSyncTarget(e, lin_w, lin_h, lin_bpe, err, errlen);
			if (fsr < 0) goto fail;
			if (fsr == 0 && SyncTargetsFromSourceEx(e->base, e->size, e->bo.cpu, lin_w, lin_h, lin_bpe, err, errlen))
				goto fail;
			LincWbPost(&lw, e->base, e->size);
			g.st.compute_wb_sync_us += (uint64_t)(NowUs() - ts);
		}
		for (int i = 0; i < ncimgs; i++) {
			cimgs[i]->dirty = true, cimgs[i]->wgen = CpWritten(cimgs[i]);
			cimgs[i]->clean_sig_valid = false;
			cimgs[i]->held = false;
			CpqSeen(cimgs[i]);
			CpDirtyChanged();
			double ti0 = NowUs();
			if (SyncTargetsFromImageWrite(cimgs[i], err, errlen)) goto fail;
			g.st.compute_wb_img_us += (uint64_t)(NowUs() - ti0);
		}
		if (g.cp_flush_mode == 2 || g.cp_flush_mode == 3) {
			// Guest CPU threads can read GPU-written memory before the frame ends, so a dirty buffer must be
			// written back before this dispatch returns. Mode 2 also flushes images; mode 3 flushes linear ones
			// and leaves big tiled textures to overlap/frame-end flush.
			double tfb = NowUs();
			for (int i = 0; i < ncbufs; i++) CpFlushBufEntry(cbufs[i]);
			g.st.compute_wb_flushbuf_us += (uint64_t)(NowUs() - tfb);
			double tfi = NowUs();
			for (int i = 0; i < ncimgs; i++)
				if (g.cp_flush_mode == 2 || cimgs[i]->linear) CpFlushImgEntry(cimgs[i]);
			g.st.compute_wb_flushimg_us += (uint64_t)(NowUs() - tfi);
			__sync_synchronize();
		}
	} else {
		for (int i = 0; i < nwimgs; i++) WriteBackImage(&wimgs[i]);
		for (int i = 0; i < nwritten; i++) {
			const NBo* sh = &g.dyn[written[i].dyn];
			if (g.env_trace_writes)
				fprintf(stderr, "NATIVE-WRITE kind=written base=%#llx size=%llu\n",
				        (unsigned long long)written[i].base, (unsigned long long)written[i].size);
			GuestWrite gw;
			if (GuestWriteBegin(written[i].base, written[i].size, &gw)) continue;
			memcpy((void*)(uintptr_t)written[i].base, sh->cpu, (size_t)written[i].size);
			GuestWriteEnd(&gw);
			if (SyncTargetsFromSourceEx(written[i].base, written[i].size,
			                            (const uint8_t*)(uintptr_t)written[i].base, lin_w, lin_h, lin_bpe, err,
			                            errlen))
				goto fail;
		}
		for (int i = 0; i < nwimgs; i++) CacheDropRange(wimgs[i].img->base, wimgs[i].tl.size);
		__sync_synchronize();
	}
	g.st.compute_writeback_us += (uint64_t)(NowUs() - t_done);
	if (trace) {
		fprintf(stderr, "NATIVE-COMPUTE code=%zu dw dims=%ux%ux%u wg=%ux%ux%u buffers=%d images=%d wait_us=%llu\n",
		        c->code_dw, c->dim[0], c->dim[1], c->dim[2], c->num_thread[0], c->num_thread[1],
		        c->num_thread[2], cp_mode ? ncbufs : nwritten, cp_mode ? ncimgs : nwimgs,
		        (unsigned long long)wait_us);
	}
	rc = 0;
	GapHookEnd(2, g.st.computes + 1);
fail:
	ClearDyn();
	return rc;
}

// Every exit of NativeComputeOnceImpl (errors, failed submit) must leave no async draw batch in flight: the
// compute-ordered success path already finalized it, anything else waits for the GFX job here.
static bool CsConst(void* user, uint64_t va, uint32_t bytes, void* out) {
	const BcpsNativeCompute* c = user;
	if (va >= BCPS_NATIVE_SNAP_VA && g_snap_bo.cpu && va + bytes <= BCPS_NATIVE_SNAP_VA + g_snap_bo.size) {
		memcpy(out, (const uint8_t*)g_snap_bo.cpu + (va - BCPS_NATIVE_SNAP_VA), bytes);
		return true;
	}
	BcpsNativeDraw f = {0};
	f.readable = c->readable, f.readable_user = c->readable_user;
	if (!CanRead(&f, va, bytes) || CpDirtyOverlap(va, bytes) || BatchOverlapsPending(va, bytes) || AnyTargetOverlaps(va, bytes)) return false;
	memcpy(out, (const void*)(uintptr_t)va, bytes);
	return true;
}
// What a dispatch does, when that is a plain fill or copy of memory.
static struct { uint32_t hash; uint8_t no, rest; } g_cs_asked[256];
static bool CsSimpleAsk(const BcpsNativeCompute* c) { // may CsSimple say yes?
	if (!UniOn() || c->nbuffers != 1 || c->code_dw > 512) return false;
	const uint32_t hash = (uint32_t)c->prog_hash, ai = (hash ^ hash >> 9) & 255;
	if (g_cs_asked[ai].hash != hash || !g_cs_asked[ai].rest) return true;
	g_cs_asked[ai].rest--;
	return false;
}
static bool CsSimple(const BcpsNativeCompute* c, CsDoes* o) {
	memset(o, 0, sizeof(*o));
	if (!c || !c->table || !c->meta || !c->code || !c->code_dw || c->code_dw > 512 || c->nbuffers != 1 || c->nimages || c->nwimages || c->indirect_va ||
	    c->start[0] || c->start[1] || c->start[2] || ((c->rsrc2 >> 1) & 0x1fu) != 2)
		return false;
	const int at = c->buffers[0].slot;
	if (at < 0 || at > 63) return false;
	// Reading a program through costs microseconds, and one that skins a mesh is no fill the hundredth time either: after
	// eight answers of no in a row it is asked again only now and then. The answer only saves work, nothing relies on it.
	const uint32_t hash = (uint32_t)c->prog_hash, ai = (hash ^ hash >> 9) & 255;
	if (g_cs_asked[ai].hash != hash) g_cs_asked[ai].hash = hash, g_cs_asked[ai].no = g_cs_asked[ai].rest = 0;
	if (g_cs_asked[ai].rest) {
		g_cs_asked[ai].rest--;
		return false;
	}
	if (g_cs_asked[ai].no < 8) g_cs_asked[ai].no++;
	else g_cs_asked[ai].rest = 100;
	static uint8_t table[P4G_TABLE_BASE]; // the written buffer's descriptor is filled in later on the usual path
	memcpy(table, c->table, sizeof(table));
	RawBufferDesc(c->buffers[0].base, c->buffers[0].size, (uint32_t*)(void*)(table + 32 * at));
	const CsScanIn in = {c->code, c->code_dw, table, BCPS_NATIVE_TABLE_VA, c->rsrc2, {c->dim[0], c->dim[1], c->dim[2]},
	                     {c->num_thread[0], c->num_thread[1], c->num_thread[2]}, CsConst, (void*)(uintptr_t)c};
	if (!CsScan(&in, o)) {
		static uint32_t no[64];
		static int      nno;
		bool            told = nno == 64 || c->code_dw > 128;
		for (int i = 0; i < nno; i++) told |= no[i] == (uint32_t)c->prog_hash;
		if (!told) {
			no[nno++] = (uint32_t)c->prog_hash;
			fprintf(stderr, "NATIVE-SIMPLE %08x no: rsrc2=%#x dim=%u,%u,%u thr=%u,%u,%u stop=%d of %zu", (uint32_t)c->prog_hash, c->rsrc2, c->dim[0], c->dim[1], c->dim[2],
			        c->num_thread[0], c->num_thread[1], c->num_thread[2], g_csscan_stop, c->code_dw);
			for (int i = 0; i < c->meta->nbind && i < 4; i++) {
				uint32_t w[4];
				memcpy(w, table + 32 * (c->meta->bind[i].index & 63), 16);
				fprintf(stderr, " %u[%08x %08x %08x]", c->meta->bind[i].index, w[0], w[1], w[2]);
			}
			fprintf(stderr, "\n");
		}
		return false;
	}
	if (o->dst_slot != c->buffers[0].slot || o->dst < c->buffers[0].base || o->dst + o->size > c->buffers[0].base + c->buffers[0].size) return false;
	g_cs_asked[ai].no = g_cs_asked[ai].rest = 0;
	static uint32_t said[64];
	static int      nsaid;
	bool known = nsaid == 64;
	for (int i = 0; i < nsaid; i++) known |= said[i] == (uint32_t)c->prog_hash;
	if (!known) {
		said[nsaid++] = (uint32_t)c->prog_hash;
		fprintf(stderr, "NATIVE-SIMPLE %08x %s %#llx+%#llx from %#llx value %08x %08x %08x %08x\n", (uint32_t)c->prog_hash, o->kind == 1 ? "fill" : "copy",
		        (unsigned long long)o->dst, (unsigned long long)o->size, (unsigned long long)o->src, o->pat[0], o->pat[1], o->pat[2], o->pat[3]);
	}
	return true;
}
static int NativeComputeOnce(const BcpsNativeCompute* c, char* err, size_t errlen) {
	CsDoes does;
	const bool fill = UniOn() && CsSimple(c, &does) && does.kind == 1;
	int rc = NativeComputeOnceImpl(c, err, errlen);
	if (fill && !rc && !AnyTargetOverlaps(does.dst, does.size)) UniAdd(does.dst, does.size, does.pat);
	if (g_pb.pending) {
		char werr[256] = "";
		if (PendingBatchWaitAt(0, werr, sizeof(werr)) && !rc) {
			SetErr(err, errlen, "%s", werr);
			rc = -1;
		}
	}
	return rc;
}

static int bcps_native_compute_inner(const BcpsNativeCompute* c, char* err, size_t errlen);
// DIR/atcs holds a compute shader's hash: the raw buffers of all its dispatches in the next frame, before and after each
// (csNNN_b|a_BINDING_VA.raw, at most 4 MB each).
static bool DumpCsAt(uint32_t hash) {
	static const char* dir;
	static uint64_t    seen = ~0ull;
	static uint32_t    want;
	if (!dir) dir = getenv("BCPS_NATIVE_LIST") ? getenv("BCPS_NATIVE_LIST") : "";
	if (!*dir) return false;
	if (seen != g_frame_no) {
		seen = g_frame_no, want = 0;
		char path[256];
		snprintf(path, sizeof(path), "%s/atcs", dir);
		FILE* f = fopen(path, "r");
		if (f) {
			if (fscanf(f, "%x", &want) != 1) want = 0;
			fclose(f), unlink(path);
		}
	}
	return want && hash == want;
}
static void DumpCsBuffers(const BcpsNativeCompute* c, int n, char when) {
	char err[256];
	if (bcps_native_flush(err, sizeof(err))) fprintf(stderr, "NATIVE-DUMP flush: %s\n", err);
	for (int i = 0; c->meta && i < c->meta->nbind; i++) {
		const P4gMetaBind* b = &c->meta->bind[i];
		if (b->type != P4G_BIND_GUEST || b->navail < 4) continue;
		const uint64_t va = b->words[0] | (uint64_t)(b->words[1] & 0xfff) << 32, st = b->words[1] >> 16 & 0x3fff;
		uint64_t       size = P4gVBytes(b->words);
		if (size > 4u << 20) size = 4u << 20;
		if (!size || !c->readable || !c->readable(c->readable_user, va, size)) continue;
		char path[320];
		snprintf(path, sizeof(path), "%s/cs%03d_%c_%u_%llx.raw", getenv("BCPS_NATIVE_LIST"), n, when, b->index, (unsigned long long)va);
		FILE* f = fopen(path, "wb");
		if (f) fwrite((const void*)(uintptr_t)va, 1, size, f), fclose(f);
	}
	// Its pictures: the game's memory, our linear results and the copies that shaders sample.
	uint64_t seen[24];
	int      ns = 0;
	for (int i = 0; i < c->nimages + c->nwimages; i++) {
		const BcpsNativeImage* im = i < c->nimages ? &c->images[i] : &c->wimages[i - c->nimages];
		bool known = !im->base || !im->tiling.size || ns == 24;
		for (int k = 0; k < ns; k++) known |= seen[k] == im->base;
		if (known) continue;
		seen[ns++] = im->base;
		const uint64_t size = im->tiling.size > 8u << 20 ? 8u << 20 : im->tiling.size;
		for (int k = -1; k < CP_MAX + IMG_CACHE_MAX; k++) {
			const void* from = (const void*)(uintptr_t)im->base;
			uint64_t    len = size;
			char        name[64] = "mem";
			if (k >= CP_MAX) {
				const NImgCache* e = &g.img_cache[k - CP_MAX];
				if (!e->on || e->base != im->base || !e->bo.cpu) continue;
				from = e->bo.cpu, len = e->bo.size, snprintf(name, sizeof(name), "tex%d_sw%u", k - CP_MAX, e->sw_mode);
			} else if (k >= 0) {
				const CpImg* e = &g.cp_img[k];
				if (!e->on || e->base != im->base || !e->bo.cpu || e->sw) continue;
				from = e->bo.cpu, len = (uint64_t)e->pitch * e->h * e->bpe * (e->dz ? e->dz : 1), snprintf(name, sizeof(name), "cp_m%u_p%u%s", e->mip, e->pitch, e->dirty ? "_dirty" : "");
				if (len > e->bo.size) len = e->bo.size;
			} else if (!c->readable || !c->readable(c->readable_user, im->base, size)) continue;
			char path[320];
			snprintf(path, sizeof(path), "%s/cs%03d_%c_img_%llx_%s.raw", getenv("BCPS_NATIVE_LIST"), n, when, (unsigned long long)im->base, name);
			FILE* f = fopen(path, "wb");
			if (f) fwrite(from, 1, len, f), fclose(f);
		}
	}
	char path[320];
	snprintf(path, sizeof(path), "%s/cs%03d_%c_table.raw", getenv("BCPS_NATIVE_LIST"), n, when);
	FILE* f = fopen(path, "wb");
	if (f) fwrite(c->table, 1, c->table_bytes, f), fclose(f);
}
int bcps_native_compute(const BcpsNativeCompute* c, char* err, size_t errlen) {
	SyncNow(0);
	g_lane.took = false, g_lane.ib0 = g.batch.ib_bytes;
	if (ListNoZ((uint32_t)c->prog_hash, 1)) return 0; // DIR/skip: left out, for looking at what it would have worked on
	if (ListOn()) {
		fprintf(stderr, "LIST cs %08x %ux%ux%u\n", (uint32_t)c->prog_hash, c->dim[0], c->dim[1], c->dim[2]);
		ListMeta("cs", c->meta, c->readable, c->readable_user);
		for (int i = 0; i < c->nimages; i++) ListImage("  reads", &c->images[i], c->readable, c->readable_user);
		for (int i = 0; i < c->nwimages; i++) ListImage("  writes", &c->wimages[i], NULL, NULL);
		for (int i = 0; i < c->nbuffers; i++) fprintf(stderr, "LIST   writes buffer %#llx+%#llx\n", (unsigned long long)c->buffers[i].base, (unsigned long long)c->buffers[i].size);
	}
	if (DumpCsAt((uint32_t)c->prog_hash)) {
		static int n;
		DumpCsBuffers(c, n, 'b');
		const int rc = bcps_native_compute_inner(c, err, errlen);
		DumpCsBuffers(c, n++, 'a');
		return rc;
	}
	if (!CpPhaseOn()) return bcps_native_compute_inner(c, err, errlen);
	const BcpsNativeStats s0 = g.st;
	const double t0 = NowUs();
	const int rc = bcps_native_compute_inner(c, err, errlen);
	const double all = NowUs() - t0;
	const BcpsNativeStats* s1 = &g.st;
	const uint64_t hash = c ? c->prog_hash : 0;
	int i = 0;
	for (; i < g_cpph_n; i++)
		if (g_cpph[i].hash == hash) break;
	if (i == g_cpph_n) {
		if (g_cpph_n >= CP_PHASE_MAX) return rc;
		memset(&g_cpph[i], 0, sizeof(g_cpph[i]));
		g_cpph[i].hash = hash;
		g_cpph_n++;
	}
	CpPhaseEntry* e = &g_cpph[i];
	e->n++;
	e->all += all;
	e->fw += (double)((s1->wait_us - s0.wait_us) - (s1->compute_wait_us - s0.compute_wait_us));
	e->rd += (double)(s1->compute_reads_us - s0.compute_reads_us);
	e->wr += (double)(s1->compute_writes_us - s0.compute_writes_us);
	e->cw += (double)(s1->compute_submit_us - s0.compute_submit_us);
	e->wb += (double)(s1->compute_writeback_us - s0.compute_writeback_us);
	e->sync += (double)(s1->compute_wb_sync_us - s0.compute_wb_sync_us);
	e->img += (double)(s1->compute_wb_img_us - s0.compute_wb_img_us);
	e->fb += (double)(s1->compute_wb_flushbuf_us - s0.compute_wb_flushbuf_us);
	e->fi += (double)(s1->compute_wb_flushimg_us - s0.compute_wb_flushimg_us);
	return rc;
}
// A target nothing drew into, sampled or cleared for two seconds of 60 frames, in memory the game now writes for
// something else: its owner is gone. Left alone it stays for good (every clear of the range "updates" it as well), and
// each dispatch into that range takes the slow way, with a wait for the GPU: Bloodborne kept targets of its loading
// screen like this in four of ten starts and ran at 40 frames instead of 113. BCPS_NATIVE_KEEP_STALE=1: as before.
#define STALE_FRAMES 120
static int DropStaleTargets(const BcpsNativeCompute* c, char* err, size_t errlen) {
	static int keep = -1;
	if (keep < 0) keep = getenv("BCPS_NATIVE_KEEP_STALE") && *getenv("BCPS_NATIVE_KEEP_STALE") == '1';
	if (keep || !c || !c->nbuffers || !g.open || g.poisoned || g_pb.pending) return 0;
	TargetsRefreshActive();
	static uint64_t seen[2] = {~0ull}; // the targets out of use for so long: a frame makes them so, nothing else
	static int      old[TARGET_MAX], nold;
	const uint64_t  now[2] = {g_frame_no, g_tgt_gen};
	if (memcmp(seen, now, sizeof(now))) {
		memcpy(seen, now, sizeof(now)), nold = 0;
		for (int ti = 0; ti < g.ntargets_active; ti++)
			if (g.targets[g.targets_active[ti]].use_frame + STALE_FRAMES <= g_frame_no) old[nold++] = g.targets_active[ti];
	}
	bool dropped = false;
	for (int ti = 0; ti < nold; ti++) {
		NTarget* t = &g.targets[old[ti]];
		if (!t->on || !t->guest_va || t->use_frame + STALE_FRAMES > g_frame_no) continue;
		const uint64_t size = TargetGuestSize(t);
		bool hit = false;
		for (int i = 0; i < c->nbuffers && !hit; i++)
			hit = c->buffers[i].base && c->buffers[i].size && RangeOverlap(c->buffers[i].base, c->buffers[i].size, t->guest_va, size);
		if (!hit) continue;
		if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
		if (TraceDrops() || g.env_cp_direct_dbg)
			fprintf(stderr, "NATIVE-DROP kind=stale target=%#llx+%llu %ux%u, last used in frame %llu, now %llu\n",
			        (unsigned long long)t->guest_va, (unsigned long long)size, t->width, t->height,
			        (unsigned long long)t->use_frame, (unsigned long long)g_frame_no);
		CacheDropViewsRange(t->guest_va, size);
		BoFree(&t->bo);
		memset(t, 0, sizeof(*t)), g_tgt_gen++;
		dropped = true;
	}
	if (dropped) TargetsRefreshActive();
	return 0;
}
// BCPS_NATIVE_CS_DUMP=DIR: the machine code of every compute shader, once, and what it was given (shaders/disasm.sh).
static void CsDump(const BcpsNativeCompute* c) {
	static const char* dir = (const char*)1;
	static uint32_t seen[1024];
	static int n;
	if (dir == (const char*)1) dir = getenv("BCPS_NATIVE_CS_DUMP");
	if (!dir || !*dir || !c || !c->code || !c->meta) return;
	for (int i = 0; i < n; i++)
		if (seen[i] == (uint32_t)c->prog_hash) return;
	if (n == 1024) return;
	seen[n++] = (uint32_t)c->prog_hash;
	char path[512];
	snprintf(path, sizeof(path), "%s/%08x.bin", dir, (uint32_t)c->prog_hash);
	FILE* f = fopen(path, "wb");
	if (f) fwrite(c->code, 4, c->code_dw, f), fclose(f);
	fprintf(stderr, "NATIVE-CS %08x frame=%llu dim=%u,%u,%u thr=%u,%u,%u w=%d wi=%d ri=%d ns=%d bind", (uint32_t)c->prog_hash, (unsigned long long)g_frame_no,
	        c->dim[0], c->dim[1], c->dim[2], c->num_thread[0], c->num_thread[1], c->num_thread[2], c->nbuffers, c->nwimages, c->nimages, c->nsamplers);
	for (int i = 0; i < c->meta->nbind; i++) {
		const P4gMetaBind* b = &c->meta->bind[i];
		fprintf(stderr, " %d%s[%08x %08x %08x %08x]", b->type, b->written ? "W" : "", b->words[0], b->words[1], b->words[2], b->words[3]);
	}
	fprintf(stderr, "\n");
}
static int bcps_native_compute_inner(const BcpsNativeCompute* c, char* err, size_t errlen) {
	CsDump(c);
	for (int i = 0; c && i < c->nwimages; i++)
		RTRACE(c->wimages[i].base, c->wimages[i].tiling.size, "op %llu cs %08x writes image %#llx %ux%u/%u type=%u\n", (unsigned long long)g_op_seq, (uint32_t)c->prog_hash, (unsigned long long)c->wimages[i].base, c->wimages[i].tiling.width, c->wimages[i].tiling.height, c->wimages[i].tiling.bits, c->wimages[i].sharp[3] >> 28);
	for (int i = 0; c && i < c->nbuffers; i++)
		RTRACE(c->buffers[i].base, c->buffers[i].size, "op %llu cs %08x writes buffer %#llx+%#llx\n", (unsigned long long)g_op_seq, (uint32_t)c->prog_hash, (unsigned long long)c->buffers[i].base, (unsigned long long)c->buffers[i].size);
	if (DropStaleTargets(c, err, errlen)) return -1;
	g_cp_used_direct_n = 0;
	g_cp_cs_eperm = false;
	int rc = NativeComputeOnce(c, err, errlen);
	if (!rc || !g_cp_cs_eperm || !g_cp_used_direct_n) return rc;
	// shadPS4 write-protected guest pages under a writable userptr, so the kernel refuses the CS with EPERM.
	// Stage 1: fault the pages from this thread so shadPS4 unprotects them, and keep the buffers direct.
	int used[CP_USED_DIRECT_MAX];
	const int nused = g_cp_used_direct_n;
	memcpy(used, g_cp_used_direct, sizeof(int) * (size_t)nused);
	for (int i = 0; i < nused; i++) {
		const CpBuf* e = &g.cp_buf[used[i]];
		if (e->on && e->direct) GuestPrefaultWrite(e->base, e->size);
	}
	g_cp_eperm_retry++;
	if (g.env_cp_direct_dbg && g_cp_eperm_retry <= 8)
		fprintf(stderr, "NATIVE-CP-EPERM retry n=%llu stage=prefault bufs=%d pages=%llu\n",
		        (unsigned long long)g_cp_eperm_retry, nused, (unsigned long long)g_prefault_pages);
	g_cp_used_direct_n = 0;
	g_cp_cs_eperm = false;
	rc = NativeComputeOnce(c, err, errlen);
	if (!rc || !g_cp_cs_eperm) return rc;
	// Stage 2: still refused; demote the direct buffers to shadow copies for good and submit a last time.
	int denied = 0;
	for (int i = 0; i < nused; i++) {
		CpBuf* e = &g.cp_buf[used[i]];
		if (!e->on || !e->direct) continue;
		CpDirectDenyAdd(e->base, e->size);
		CpRemoveBufIndex(used[i]);
		denied++;
	}
	if (g.env_cp_direct_dbg && g_cp_eperm_retry <= 8)
		fprintf(stderr, "NATIVE-CP-EPERM retry n=%llu stage=deny denied=%d\n",
		        (unsigned long long)g_cp_eperm_retry, denied);
	g_cp_used_direct_n = 0;
	g_cp_cs_eperm = false;
	return NativeComputeOnce(c, err, errlen);
}

int bcps_native_save_target(uint64_t va, uint64_t size, const char* path, char* err, size_t errlen) {
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	NTarget* t = TargetFind(va, size);
	if (!t) {
		SetErr(err, errlen, "target %#" PRIx64 " (%" PRIu64 " bytes) is gone", va, size);
		return -1;
	}
	FILE* f = fopen(path, "wb");
	if (!f || fwrite(t->bo.cpu, 1, (size_t)size, f) != (size_t)size || fclose(f)) {
		SetErr(err, errlen, "write %s: %s", path, strerror(errno));
		return -1;
	}
	return 0;
}

int bcps_native_save_guest(uint64_t guest_va, int kind, const char* path, uint64_t* size, uint32_t* width,
                            uint32_t* height, uint32_t* bpe, char* err, size_t errlen) {
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	NTarget* best = NULL;
	for (int i = 0; i < TARGET_MAX; i++) {
		NTarget* t = &g.targets[i];
		if (!t->on || t->kind != (uint32_t)kind || t->guest_va != guest_va) continue;
		if (!best || t->last_use > best->last_use) best = t;
	}
	if (!best) {
		SetErr(err, errlen, "no live native target for guest %#" PRIx64 " kind %d", guest_va, kind);
		return -1;
	}
	if (size) *size = best->size;
	if (width) *width = best->width;
	if (height) *height = best->height;
	if (bpe) *bpe = best->bpe;
	FILE* f = fopen(path, "wb");
	if (!f || fwrite(best->bo.cpu, 1, (size_t)best->size, f) != (size_t)best->size || fclose(f)) {
		SetErr(err, errlen, "write %s: %s", path, strerror(errno));
		return -1;
	}
	return 0;
}

// What the screen shows lies at an address of the game's: drawn there (a live target), written by a dispatch (a linear picture of
// ours) or as plain bytes by anything else (a video, a loading screen, a copy). Only the first is a picture the presenter can take;
// the others are put into one here, on the GPU, in order with the work around the flip.
#define DPIC_MAX 8
#define DPIC_VA_BASE (COMP_VA + COMP_MAX * COMP_ROOM)
#define DPIC_VA_STEP 0x2000000ull
typedef struct {
	BcpsNativeDisplay d;
	NBo      bo;
	uint64_t gen, use; // the wgen of the dispatch result in it, 0: bytes of memory
	bool     failed;
} DispPic;
static DispPic  g_dpic[DPIC_MAX];
static uint64_t g_dpic_use, g_dpic_cp, g_dpic_mem, g_dpic_no;
static DispPic* DispFind(uint64_t va) {
	for (int i = 0; i < DPIC_MAX; i++)
		if (g_dpic[i].d.va == va) return &g_dpic[i];
	return NULL;
}
static bool DispSize(uint64_t va, uint32_t* w, uint32_t* h) {
	const DispPic* const e = DispFind(va);
	*w = e ? e->d.width : 0, *h = e ? e->d.height : 0;
	return e != NULL;
}
int bcps_native_display_info(const BcpsNativeDisplay* d, char* err, size_t errlen) {
	if (!g.open || !d || !d->va || !d->size || d->size > DPIC_VA_STEP) return -1;
	DispPic* e = DispFind(d->va);
	for (int i = 0; !e && i < DPIC_MAX; i++)
		if (!g_dpic[i].d.va) e = &g_dpic[i];
	if (!e) {
		e = &g_dpic[0];
		for (int i = 1; i < DPIC_MAX; i++)
			if (g_dpic[i].use < e->use) e = &g_dpic[i];
	}
	if (e->bo.handle) {
		if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
		BoFree(&e->bo);
	}
	memset(e, 0, sizeof(*e));
	e->d = *d;
	e->use = ++g_dpic_use;
	fprintf(stderr, "NATIVE-DISPLAY buffer %#llx %ux%u bpe=%u tile=%u sw=%u\n", (unsigned long long)d->va, d->width, d->height, d->bpe, d->tl.tile, d->sw_mode);
	return 0;
}
static bool DispMake(DispPic* e, CpImg* c) {
	static const BcpsNativeDraw any;
	char     err[256] = "";
	int      rc;
	if (e->failed) return false; // asking the kernel again in every frame would not help
	if (!e->bo.handle && (g_bo_extern = true) && BoCreate(e->d.size, 0, DPIC_VA_BASE + (uint64_t)(e - g_dpic) * DPIC_VA_STEP, 0, &e->bo, err, sizeof(err))) {
		fprintf(stderr, "NATIVE-DISPLAY %#llx: %s\n", (unsigned long long)e->d.va, err);
		e->failed = true;
		return false;
	}
	if (!PartRoom(err, sizeof(err), &rc)) return false;
	if (c && (!c->on || !c->dirty)) c = NULL; // written back meanwhile
	g_ndraw_maps = 0;
	NextCpGen();
	NextTargetGen();
	uint32_t img[8];
	if (!BlitDesc(e->bo.va, e->d.width, e->d.height, 1, 0, e->d.sw_mode, e->d.bpe, img)) return false;
	if (c && c->tl.tile == e->d.tl.tile && c->tl.mip_pitch[0] == e->d.tl.mip_pitch[0]) {
		uint32_t desc[1][16];
		if (!CpSliceDesc(c, 0, desc[0])) return false;
		memcpy(desc[0] + 8, img, 32);
		if (BlitQueueDesc(desc, 1, c->w < e->d.width ? c->w : e->d.width, c->h < e->d.height ? c->h : e->d.height) <= 0) return false;
		CpUse(c);
		BatchAddBoCat(c->bo.handle, 5);
		c->pend_seq = g.batch.seq;
		e->gen = c->wgen;
		g_dpic_cp++;
	} else {
		TileItem it;
		if (c && !CpSyncOut(&any, c, err, sizeof(err))) return false;
		if (!TileParOf(&e->d.tl, e->d.tl.array <= 1, 0, 0, e->d.width, e->d.height, &it.p)) return false;
		memcpy(it.img, img, 32);
		if (RegisterMapRange(&any, e->d.va, e->d.tl.size, true, err, sizeof(err)) || !TileQueue(false, e->d.va, e->d.tl.size, &it, 1)) return false;
		e->gen = 0;
		g_dpic_mem++;
	}
	BatchAddBoCat(e->bo.handle, 1);
	return true;
}
// The newest picture at a display address. PIC: it is one of ours, not a target.
static NTarget* DispSource(uint64_t va, DispPic** pic) {
	*pic = NULL;
	NTarget* t = NULL;
	for (int i = 0; i < TARGET_MAX; i++) {
		NTarget* x = &g.targets[i];
		if (x->on && !x->kind && x->guest_va == va && x->bo.handle && (!t || x->last_use > t->last_use)) t = x;
	}
	DispPic* e = DispFind(va);
	if (!e || g.poisoned) return t;
	CpImg* c = NULL;
	for (int i = 0; i < g_cp_n; i++) {
		CpImg* x = &g.cp_img[i];
		if (x->on && x->dirty && x->base == va && !x->mip && x->dz == 1 && x->bpe == e->d.bpe && x->bo.handle && (!c || x->wgen > c->wgen)) c = x;
	}
	if (t && t->bpe == e->d.bpe && !t->dead && (!c || c->wgen <= t->content_gen)) return t;
	e->use = ++g_dpic_use;
	if ((c && c->wgen && e->bo.handle && e->gen == c->wgen) || DispMake(e, c)) {
		*pic = e;
		return NULL;
	}
	if (!g_dpic_no++) fprintf(stderr, "NATIVE-DISPLAY no picture for %#llx\n", (unsigned long long)va);
	return t;
}

int bcps_native_read_guest_linear(uint64_t guest_va, int kind, void* out, size_t out_size, uint32_t* width,
                                 uint32_t* height, uint32_t* bpe, char* err, size_t errlen) {
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	NTarget* best = NULL;
	for (int i = 0; i < TARGET_MAX; i++) {
		NTarget* t = &g.targets[i];
		if (!t->on || t->kind != (uint32_t)kind || t->guest_va != guest_va) continue;
		if (!best || t->last_use > best->last_use) best = t;
	}
	if (!best) {
		SetErr(err, errlen, "no live native target for guest %#" PRIx64 " kind %d", guest_va, kind);
		return -1;
	}
	if (width) *width = best->width;
	if (height) *height = best->height;
	if (bpe) *bpe = best->bpe;
	if (!out || !out_size) return 0;
	const uint64_t need = (uint64_t)best->width * best->height * best->bpe;
	if (out_size < need || !best->bo.cpu) {
		SetErr(err, errlen, "linear target buffer too small (%zu < %" PRIu64 ")", out_size, need);
		return -1;
	}
	if (kind == 2) {
		memcpy(out, best->bo.cpu, (size_t)need);
		return 0;
	}
	if (kind != 0 && kind != 1) {
		SetErr(err, errlen, "unsupported target kind %d", kind);
		return -1;
	}
	if (!g.surface_linear_fn) {
		SetErr(err, errlen, "no ps4aco_surface_linearize function");
		return -1;
	}
	// ps4_aco enum: 0 depth, 1 colour, 2 depth+stencil. Colour targets are kind 0 here, depth kind 1.
	const int lin_kind = kind == 0 ? 1 : (best->depth_stencil ? 2 : 0);
	if (g.surface_linear_fn(lin_kind, best->width, best->height, best->bpe, best->width, best->height,
	                        best->bo.cpu, best->bo.size, out, err, errlen)) {
		return -1;
	}
	return 0;
}

// A picture that another device is to read, moved into a buffer that can be handed out: once for each address, the next one
// there is made so. The GPU has finished with it.
static int BoOpen(NBo* b, char* err, size_t errlen) {
	if (!BoOpenVa(b->va)) g_open_va[g_open_n++ % 32] = b->va;
	NBo old = *b, now;
	struct drm_amdgpu_gem_va un = {0};
	un.handle = old.handle, un.operation = AMDGPU_VA_OP_UNMAP, un.va_address = old.va, un.map_size = old.size;
	(void)VaIoctl(&un);
	g_bo_extern = true;
	if (BoCreate(old.size, 0, old.va, 0, &now, err, errlen)) return -1; // B keeps its handle, without an address
	memcpy(now.cpu, old.cpu, old.size);
	FlushCpu(now.cpu, now.size);
	*b = now;
	struct drm_gem_close cl = {.handle = old.handle};
	BoLocalSet(old.handle, false);
	(void)Ioctl(g.fd, DRM_IOCTL_GEM_CLOSE, &cl);
	munmap(old.cpu, old.size);
	return 0;
}
// D2: identify the live target BO and optionally export it as a dma-buf fd for Vulkan import. fd == NULL only
// queries metadata (no PRIME ioctl). The caller owns the returned fd; the target BO stays owned by native.
int bcps_native_export_target(uint64_t guest_va, int kind, int* fd, uint64_t* uid, uint32_t* width,
                              uint32_t* height, uint32_t* bpe, uint32_t* sw_mode, uint64_t* bo_size,
                              uint64_t* content_size, char* err, size_t errlen) {
	if (fd) *fd = -1;
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	NTarget* best = NULL;
	DispPic* pic = NULL;
	if (!kind) best = DispSource(guest_va, &pic);
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	for (int i = 0; kind && i < TARGET_MAX; i++) {
		NTarget* t = &g.targets[i];
		if (!t->on || t->kind != (uint32_t)kind || t->guest_va != guest_va) continue;
		if (!best || t->last_use > best->last_use) best = t;
	}
	NBo* const bo = pic ? &pic->bo : best ? &best->bo : NULL;
	if (bo && fd && BoLocal(bo->handle) && BoOpen(bo, err, errlen)) return -1;
	if (!bo || !bo->handle) {
		SetErr(err, errlen, "no live native target for guest %#" PRIx64 " kind %d", guest_va, kind);
		return -1;
	}
	if (uid) *uid = bo->uid;
	if (width) *width = pic ? pic->d.width : best->width;
	if (height) *height = pic ? pic->d.height : best->height;
	if (bpe) *bpe = pic ? pic->d.bpe : best->bpe;
	if (sw_mode) *sw_mode = pic ? pic->d.sw_mode : best->sw_mode;
	if (bo_size) *bo_size = bo->size;
	if (content_size) *content_size = pic ? pic->d.size : best->content_size;
	if (!fd) return 0;
	struct drm_prime_handle ph = {0};
	ph.handle = bo->handle;
	ph.flags = 0;
	ph.fd = -1;
	const int r = Ioctl(g.fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph);
	if (r) {
		SetErr(err, errlen, "PRIME_HANDLE_TO_FD handle %u: %s", bo->handle, strerror(-r));
		return -1;
	}
	fcntl(ph.fd, F_SETFD, FD_CLOEXEC);
	*fd = ph.fd;
	return 0;
}

int bcps_native_cp_fill(uint64_t dst, uint32_t num_bytes, uint32_t value, bool is_gds, char* err,
                        size_t errlen) {
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	if ((num_bytes & 3u) || (!dst && !is_gds)) {
		SetErr(err, errlen, "bad CP fill dst=%#" PRIx64 " bytes %u", dst, num_bytes);
		return -1;
	}
	if (!num_bytes) return 0;
	if (is_gds) {
		if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
		if (!g.gds.cpu || dst > GDS_BYTES || dst + num_bytes > GDS_BYTES) {
			SetErr(err, errlen, "bad GDS fill %#" PRIx64 "+%u", dst, num_bytes);
			return -1;
		}
		uint32_t* p = (uint32_t*)(g.gds.cpu + dst);
		for (uint32_t i = 0; i < num_bytes / 4; i++) p[i] = value;
		FlushCpu(p, num_bytes);
		return 0;
	}
	int cpf_mask = 0;
	if (g.batch.ndraws) {
		g_p_cpfill_calls++;
		cpf_mask = BatchConflictMask(dst, num_bytes);
		for (int cb = 1; cb < 8; cb <<= 1)
			if (cpf_mask & cb) g_p_cpfill_mask[cb]++;
		if (cpf_mask && FlushBatch(err, errlen)) return -1;
	}
	if (dst + num_bytes < dst) {
		SetErr(err, errlen, "CP fill overflow %#" PRIx64 "+%u", dst, num_bytes);
		return -1;
	}
	// Preserve the rest of any dirty compute shadow before overwriting the filled range in guest memory.
	if (g.env_trace_writes)
		fprintf(stderr, "NATIVE-WRITE kind=cpfill base=%#llx size=%u value=%#x\n", (unsigned long long)dst,
		        num_bytes, value);
	CpFlushOverlapForRead(dst, num_bytes, NULL, NULL);
	GuestWrite gw;
	if (GuestWriteBegin(dst, num_bytes, &gw)) {
		SetErr(err, errlen, "CP fill: guest write %#" PRIx64 " (%u) failed", dst, num_bytes);
		return -1;
	}
	uint32_t* p = (uint32_t*)(uintptr_t)dst;
	for (uint32_t i = 0; i < num_bytes / 4; i++) p[i] = value;
	GuestWriteEnd(&gw);
	CacheDropRange(dst, num_bytes);
	return 0;
}

static int CpCopyImpl(uint64_t dst, uint64_t src, uint32_t num_bytes, bool dst_gds, bool src_gds,
                        char* err, size_t errlen) {
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	if ((dst_gds && (dst > GDS_BYTES || dst + num_bytes > GDS_BYTES)) ||
	    (src_gds && (src > GDS_BYTES || src + num_bytes > GDS_BYTES)) ||
	    (uint64_t)num_bytes > 64u * 1024u * 1024u || (!dst && !dst_gds) || (!src && !src_gds) ||
	    (!dst_gds && dst + num_bytes < dst) || (!src_gds && src + num_bytes < src)) {
		SetErr(err, errlen, "bad CP copy dst=%#" PRIx64 " src=%#" PRIx64 " bytes %u", dst, src, num_bytes);
		return -1;
	}
	if (!num_bytes) return 0;
	RNOTE(dst, num_bytes);
	RTRACE(dst, num_bytes, "op %llu cpu copy %#llx <- %#llx+%#x\n", (unsigned long long)g_op_seq, (unsigned long long)dst, (unsigned long long)src, num_bytes);
	int cpc_mask = 0;
	if ((dst_gds || src_gds) && g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	if (g.batch.ndraws) {
		if (!dst_gds) cpc_mask |= BatchConflictMask(dst, num_bytes);
		if (!src_gds && CpDirtyOverlap(src, num_bytes)) cpc_mask |= BatchConflictMask(src, num_bytes);
		for (int cb = 1; cb < 8; cb <<= 1)
			if (cpc_mask & cb) g_p_cpcopy_mask[cb]++;
		if (cpc_mask && FlushBatch(err, errlen)) return -1;
	}
	if (src_gds && dst_gds) {
		memmove(g.gds.cpu + dst, g.gds.cpu + src, num_bytes);
		FlushCpu(g.gds.cpu + dst, num_bytes);
		return 0;
	}
	if (src_gds) {
		// GDS -> guest.
		const uint8_t* gsrc = g.gds.cpu + src;
		FlushCpu(gsrc, num_bytes);
		if (g.env_trace_writes)
			fprintf(stderr, "NATIVE-WRITE kind=cpgds base=%#llx size=%u\n", (unsigned long long)dst, num_bytes);
		{ double t0 = NowUs(); CpFlushOverlapForRead(dst, num_bytes, NULL, NULL); g_p_cpcopy_overlap_us += (uint64_t)(NowUs() - t0); }
		GuestWrite gw;
		if (GuestWriteBegin(dst, num_bytes, &gw)) {
			SetErr(err, errlen, "CP copy: guest write %#" PRIx64 " (%u) failed", dst, num_bytes);
			return -1;
		}
		BcpsGuestStore((void*)(uintptr_t)dst, gsrc, num_bytes);
		GuestWriteEnd(&gw);
		{ double t0 = NowUs(); CacheDropRange(dst, num_bytes); g_p_cpcopy_drop_us += (uint64_t)(NowUs() - t0); }
		return 0;
	}
	// Guest source (to GDS or to another guest range): make dirty compute shadows visible first.
	{ double t0 = NowUs(); CpFlushOverlapForRead(src, num_bytes, NULL, NULL); g_p_cpcopy_overlap_us += (uint64_t)(NowUs() - t0); }
	if (dst_gds) {
		uint8_t* tmp = malloc(num_bytes);
		if (!tmp) {
			SetErr(err, errlen, "CP copy out of memory (%u bytes)", num_bytes);
			return -1;
		}
		memcpy(tmp, (const void*)(uintptr_t)src, num_bytes);
		memcpy(g.gds.cpu + dst, tmp, num_bytes);
		free(tmp);
		FlushCpu(g.gds.cpu + dst, num_bytes);
		return 0;
	}
	// Guest -> guest.
	if (g.env_trace_writes)
		fprintf(stderr, "NATIVE-WRITE kind=cpcopy base=%#llx size=%u src=%#llx\n", (unsigned long long)dst,
		        num_bytes, (unsigned long long)src);
	if (src < dst + num_bytes && dst < src + num_bytes) {
		{ double t0 = NowUs(); CpFlushOverlapForRead(dst, num_bytes, NULL, NULL); g_p_cpcopy_overlap_us += (uint64_t)(NowUs() - t0); }
	}
	GuestWrite gw;
	if (GuestWriteBegin(dst, num_bytes, &gw)) {
		SetErr(err, errlen, "CP copy: guest write %#" PRIx64 " (%u) failed", dst, num_bytes);
		return -1;
	}
	BcpsGuestStore((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, num_bytes);
	GuestWriteEnd(&gw);
	{ double t0 = NowUs(); CacheDropRange(dst, num_bytes); g_p_cpcopy_drop_us += (uint64_t)(NowUs() - t0); }
	return 0;
}


typedef struct {
	uint64_t dst, src;
	uint32_t size;
} CpCopyRow;
typedef struct {
	uint64_t lo, hi;
} CpRowRange;
static int CpRowRangeCmp(const void* a, const void* b) {
	const CpRowRange* x = a, *y = b;
	return x->lo < y->lo ? -1 : x->lo > y->lo ? 1 : 0;
}
static int CpMergeRanges(CpRowRange* rs, int n) {
	if (n <= 0) return 0;
	qsort(rs, (size_t)n, sizeof(*rs), CpRowRangeCmp);
	int w = 0;
	for (int i = 0; i < n; i++) {
		if (w && rs[i].lo <= rs[w - 1].hi) {
			if (rs[i].hi > rs[w - 1].hi) rs[w - 1].hi = rs[i].hi;
		} else {
			rs[w++] = rs[i];
		}
	}
	return w;
}
static int CpCopyRowsImpl(uint64_t dst_base, uint64_t src_base, uint64_t ctl_base, uint32_t dim_x, uint32_t stride,
                          char* err, size_t errlen) {
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	if (!stride || !dst_base || !src_base || !ctl_base || !dim_x || dim_x > (1u << 20)) {
		SetErr(err, errlen, "bad copy-shader row batch dst=%#" PRIx64 " src=%#" PRIx64 " ctl=%#" PRIx64
		        " n=%u stride=%u", dst_base, src_base, ctl_base, dim_x, stride);
		return -1;
	}
	if ((uint64_t)dim_x * sizeof(uint32_t) * 3 > 64u * 1024u * 1024u) {
		SetErr(err, errlen, "copy-shader control list too large");
		return -1;
	}
	const double crp0 = NowUs();
	CpCopyRow* rows = (CpCopyRow*)malloc((size_t)dim_x * sizeof(CpCopyRow));
	CpRowRange* flush = (CpRowRange*)malloc((size_t)dim_x * 2 * sizeof(CpRowRange));
	CpRowRange* dsts = (CpRowRange*)malloc((size_t)dim_x * sizeof(CpRowRange));
	CpRowRange* drops = (CpRowRange*)malloc((size_t)dim_x * sizeof(CpRowRange));
	CpRowRange* srcs = (CpRowRange*)malloc((size_t)dim_x * sizeof(CpRowRange));
	GuestWrite* gws = NULL;
	int rc = -1;
	int nflush = 0, ndst = 0, ndrop = 0, nsrc = 0;
	uint64_t total_bytes = 0;
	if (!rows || !flush || !dsts || !drops || !srcs) {
		SetErr(err, errlen, "copy-shader row batch out of memory");
		goto done;
	}
	const uint8_t* ctl = (const uint8_t*)(uintptr_t)ctl_base;
	for (uint32_t i = 0; i < dim_x; i++) {
		uint32_t w[3];
		memcpy(w, ctl + (size_t)i * 12u, sizeof(w));
		const uint64_t dst_off = (uint64_t)w[0] * stride;
		const uint64_t src_off = (uint64_t)w[1] * stride;
		const uint64_t size64 = ((uint64_t)w[2] + 1u) * stride;
		if (size64 > 64ull * 1024 * 1024 || (uint32_t)size64 != size64) {
			SetErr(err, errlen, "copy-shader row %u size %" PRIu64 " invalid", i, size64);
			goto done;
		}
		const uint64_t dst = dst_base + dst_off, src = src_base + src_off;
		const uint32_t size = (uint32_t)size64;
		if ((dst + size < dst) || (src + size < src) || dst_base + dst_off < dst_base ||
		    src_base + src_off < src_base) {
			SetErr(err, errlen, "copy-shader row %u address overflow", i);
			goto done;
		}
		rows[i].dst = dst;
		rows[i].src = src;
		rows[i].size = size;
		total_bytes += size;
		if (size) {
			flush[nflush].lo = src;
			flush[nflush].hi = src + size;
			nflush++;
			srcs[nsrc].lo = src;
			srcs[nsrc].hi = src + size;
			nsrc++;
			if (src < dst + size && dst < src + size) {
				flush[nflush].lo = dst;
				flush[nflush].hi = dst + size;
				nflush++;
			}
			dsts[ndst].lo = dst;
			dsts[ndst].hi = dst + size;
			ndst++;
		}
	}
	memcpy(drops, dsts, (size_t)ndst * sizeof(CpRowRange));
	ndrop = CpMergeRanges(drops, ndst);
	ndst = CpMergeRanges(dsts, ndst);
	nsrc = CpMergeRanges(srcs, nsrc);
	const double crm0 = NowUs();
	g_p_cpcopy_parse_us += (uint64_t)(crm0 - crp0);
	int mask = 0;
	if (g.batch.ndraws) {
		// Guest-memory row writes do not race the native target BOs of pending draws; overlapping targets
		// are dropped (and their BOs retired until the batch completes) by CacheDropRange below.
		for (int i = 0; i < ndst; i++)
			mask |= BatchConflictMask(dsts[i].lo, dsts[i].hi - dsts[i].lo) &
			        ~(g.env_cpcopy_skip_map ? 7 : 5);
		for (int i = 0; i < nsrc; i++) {
			const uint64_t sz = srcs[i].hi - srcs[i].lo;
			if (CpDirtyOverlap(srcs[i].lo, sz)) mask |= BatchConflictMask(srcs[i].lo, sz);
		}
		if (mask) {
			for (int cb = 1; cb < 8; cb <<= 1)
				if (mask & cb) g_p_cpcopy_mask[cb]++;
			if (FlushBatch(err, errlen)) goto done;
		}
	}
	const double crk0 = NowUs();
	g_p_cpcopy_mask_us += (uint64_t)(crk0 - crm0);
	nflush = CpMergeRanges(flush, nflush);
	for (int i = 0; i < nflush; i++) {
		const double t0 = NowUs();
		CpFlushOverlapForRead(flush[i].lo, flush[i].hi - flush[i].lo, NULL, NULL);
		g_p_cpcopy_overlap_us += (uint64_t)(NowUs() - t0);
	}
	const double crg0 = NowUs();
	if (ndst) {
		gws = (GuestWrite*)calloc((size_t)ndst, sizeof(GuestWrite));
		if (!gws) {
			SetErr(err, errlen, "copy-shader row batch out of memory (protections)");
			goto done;
		}
		for (int i = 0; i < ndst; i++) {
			if (GuestWriteBegin(dsts[i].lo, dsts[i].hi - dsts[i].lo, &gws[i])) {
				for (int k = 0; k < i; k++) GuestWriteEnd(&gws[k]);
				SetErr(err, errlen, "copy-shader guest write %#" PRIx64 " (%" PRIu64 ") failed", dsts[i].lo,
				       dsts[i].hi - dsts[i].lo);
				goto done;
			}
		}
	}
	const double crmw0 = NowUs();
	g_p_cpcopy_gw_us += (uint64_t)(crmw0 - crg0);
	if (g.env_trace_writes)
		fprintf(stderr, "NATIVE-WRITE kind=cpcopyrows n=%u bytes=%" PRIu64 "\n", dim_x, total_bytes);
	for (uint32_t i = 0; i < dim_x; i++) {
		if (!rows[i].size) continue;
		BcpsGuestStore((void*)(uintptr_t)rows[i].dst, (const void*)(uintptr_t)rows[i].src, rows[i].size);
	}
	for (int i = 0; i < ndst; i++) GuestWriteEnd(&gws[i]);
	const double crd0 = NowUs();
	g_p_cpcopy_mem_us += (uint64_t)(crd0 - crmw0);
	for (int i = 0; i < ndrop; i++) {
		const double t0 = NowUs();
		CacheDropRange(drops[i].lo, drops[i].hi - drops[i].lo);
		g_p_cpcopy_drop_us += (uint64_t)(NowUs() - t0);
	}
	g_p_cpcopy_bytes += total_bytes;
	g_p_cpcopy_n++;
	rc = 0;
done:
	free(gws);
	free(rows);
	free(flush);
	free(dsts);
	free(drops);
	free(srcs);
	return rc;
}
int bcps_native_cp_copy_rows(uint64_t dst_base, uint64_t src_base, uint64_t ctl_base, uint32_t dim_x,
                             uint32_t stride, char* err, size_t errlen) {
	const double t0 = NowUs();
	const int rc = CpCopyRowsImpl(dst_base, src_base, ctl_base, dim_x, stride, err, errlen);
	g_p_cpcopy_total_us += (uint64_t)(NowUs() - t0);
	g_p_cpcopy_calls += dim_x;
	if (!rc) g_p_cpcopy_bytes += 0; // bytes accumulated by caller stats not critical here
	return rc;
}

int bcps_native_cp_copy(uint64_t dst, uint64_t src, uint32_t num_bytes, bool dst_gds, bool src_gds,
                        char* err, size_t errlen) {
	const double t0 = NowUs();
	const int rc = CpCopyImpl(dst, src, num_bytes, dst_gds, src_gds, err, errlen);
	g_p_cpcopy_total_us += (uint64_t)(NowUs() - t0);
	g_p_cpcopy_calls++;
	if (!rc) g_p_cpcopy_bytes += num_bytes;
	return rc;
}

static void AddBoMem(const NBo* b, uint64_t* bytes, uint32_t* count, uint64_t* user_bytes, uint32_t* user_count) {
	if (!b->handle) return;
	*bytes += b->size;
	if (count) (*count)++;
	if (b->userptr && user_bytes && user_count) {
		*user_bytes += b->size;
		(*user_count)++;
	}
}

void bcps_native_take_stats(BcpsNativeStats* out) {
	if (!out) return;
	*out = g.st;
	memset(&g.st, 0, sizeof(g.st));
	g.ro_hits = g.ro_reuses = g.ro_news = g.ro_fallbacks = 0;
	// The sums below walk every list, thousands of entries that are nowhere near the processor: once a second or so is enough.
	static BcpsNativeStats kept;
	static unsigned        nth;
	BcpsNativeStats* const to = out;
	if (nth++ % 64) goto have;
	memset(&kept, 0, sizeof(kept));
	out = &kept;
	// Native BO memory snapshot: distinguishes target/cache/compute growth from host/guest mappings.
	const NBo* fixed[] = {&g.ib, &g.vs, &g.ps, &g.hs, &g.table, &g.ringdesc, &g.tess_ring, &g.gsvs_ring,
	                     &g.fence, &g.spare, &g.nullimg, &g.gds, &g.slots};
	uint64_t fixed_bytes = 0;
	for (size_t i = 0; i < sizeof(fixed) / sizeof(fixed[0]); i++)
		AddBoMem(fixed[i], &fixed_bytes, NULL, NULL, NULL);
	out->mem_fixed = fixed_bytes;
	for (int i = 0; i < TARGET_MAX; i++)
		if (g.targets[i].on)
			AddBoMem(&g.targets[i].bo, &out->mem_targets, &out->n_targets, &out->mem_userptr, &out->n_userptr);
	for (int i = 0; i < IMG_CACHE_MAX; i++)
		if (g.img_cache[i].on)
			AddBoMem(&g.img_cache[i].bo, &out->mem_img_cache, &out->n_img_cache, &out->mem_userptr,
			         &out->n_userptr);
	for (int i = 0; i < MAP_CACHE_MAX; i++)
		if (g.map_cache[i].on)
			AddBoMem(&g.map_cache[i].bo, &out->mem_map_cache, &out->n_map_cache, &out->mem_userptr,
			         &out->n_userptr);
	for (int i = 0; i < g_cp_n; i++) {
		if (g.cp_buf[i].on)
			AddBoMem(&g.cp_buf[i].bo, &out->mem_cp, &out->n_cp, &out->mem_userptr, &out->n_userptr);
		if (g.cp_img[i].on)
			AddBoMem(&g.cp_img[i].bo, &out->mem_cp, &out->n_cp, &out->mem_userptr, &out->n_userptr);
	}
	for (int i = 0; i < g.ndyn; i++)
		AddBoMem(&g.dyn[i], &out->mem_dyn, &out->n_dyn, &out->mem_userptr, &out->n_userptr);
have:
	to->mem_fixed = kept.mem_fixed, to->mem_targets = kept.mem_targets, to->mem_img_cache = kept.mem_img_cache, to->mem_map_cache = kept.mem_map_cache;
	to->mem_cp = kept.mem_cp, to->mem_dyn = kept.mem_dyn, to->mem_userptr = kept.mem_userptr;
	to->n_targets = kept.n_targets, to->n_img_cache = kept.n_img_cache, to->n_map_cache = kept.n_map_cache, to->n_cp = kept.n_cp;
	to->n_dyn = kept.n_dyn, to->n_userptr = kept.n_userptr;
}

int bcps_native_save(const char* prefix, char* err, size_t errlen) {
	if (!g.open || !g.have_last || !prefix || !*prefix) {
		SetErr(err, errlen, "no submitted draw to save");
		return -1;
	}
	if (g.batch.ndraws && FlushBatch(err, errlen)) return -1;
	char path[4096];
	for (int i = 0; i < g.last_ncol; i++) {
		const int m = g.last_col[i].mrt;
		NTarget* t = TargetFind(g.last_col[i].va, g.last_col[i].size);
		if (!t) {
			SetErr(err, errlen, "MRT%d target is gone", m);
			return -1;
		}
		snprintf(path, sizeof(path), "%s.colour%d.raw", prefix, m);
		FILE* f = fopen(path, "wb");
		if (!f || fwrite(t->bo.cpu, 1, (size_t)g.last_col[i].size, f) != (size_t)g.last_col[i].size ||
		    fclose(f)) {
			SetErr(err, errlen, "write %s: %s", path, strerror(errno));
			return -1;
		}
	}
	if (g.last_depth) {
		NTarget* t = TargetFind(g.last_depth_va, g.last_depth_size);
		if (!t) {
			SetErr(err, errlen, "depth target is gone");
			return -1;
		}
		snprintf(path, sizeof(path), "%s.depth.raw", prefix);
		FILE* f = fopen(path, "wb");
		if (!f || fwrite(t->bo.cpu, 1, (size_t)g.last_depth_size, f) != (size_t)g.last_depth_size ||
		    fclose(f)) {
			SetErr(err, errlen, "write %s: %s", path, strerror(errno));
			return -1;
		}
	}
	if (g.last_linear) {
		NTarget* t = TargetFind(g.last_linear_va, g.last_linear_size);
		if (!t) {
			SetErr(err, errlen, "linear target is gone");
			return -1;
		}
		snprintf(path, sizeof(path), "%s.target.raw", prefix);
		FILE* f = fopen(path, "wb");
		if (!f || fwrite(t->bo.cpu, 1, (size_t)g.last_linear_size, f) != (size_t)g.last_linear_size ||
		    fclose(f)) {
			SetErr(err, errlen, "write %s: %s", path, strerror(errno));
			return -1;
		}
	}
	return 0;
}

void bcps_native_dump_dirty(void) {
	for (int i = 0; i < g_cp_n; i++) {
		const CpBuf* b = &g.cp_buf[i];
		if (b->on && b->dirty)
			fprintf(stderr, "NATIVE-STALL   dirty buffer %#llx+%#llx direct=%d\n", (unsigned long long)b->base,
			        (unsigned long long)b->size, b->direct ? 1 : 0);
		const CpImg* im = &g.cp_img[i];
		if (im->on && im->dirty)
			fprintf(stderr, "NATIVE-STALL   dirty image %#llx+%#llx %ux%ux%u bpe=%u mip=%u linear=%d\n",
			        (unsigned long long)im->base, (unsigned long long)im->guest_size, im->w, im->h, im->dz, im->bpe,
			        im->mip, im->linear ? 1 : 0);
	}
}

int bcps_native_dirty_at(uint64_t addr, uint64_t* base, uint64_t* size, int* kind) {
	for (int i = 0; i < g_cp_n; i++) {
		const CpBuf* b = &g.cp_buf[i];
		if (b->on && b->dirty && addr >= b->base && addr - b->base < b->size) {
			*base = b->base, *size = b->size, *kind = 0;
			return 1;
		}
		const CpImg* im = &g.cp_img[i];
		if (im->on && im->dirty && addr >= im->base && addr - im->base < im->guest_size) {
			*base = im->base, *size = im->guest_size, *kind = 1;
			return 1;
		}
	}
	return 0;
}

// The CP is about to tell the guest CPU that earlier GPU work is done: its results must be in guest memory now.
void bcps_native_fence(void) {
	if (!g.open || g.poisoned || !g.cp_enabled) return;
	g_fence_n++;
	if (g.cp_flush_mode != 5) return;
	CpEnsureDirtyIndex();
	if (!g_cp_dirty_n) return;
	const double t0 = NowUs();
	g_fence_dirty_n++;
	g_fence_flush_n += (uint64_t)g_cp_dirty_n;
	CpFlushAll();
	g_fence_us += (uint64_t)(NowUs() - t0);
}

// The game is about to be told that the GPU has finished. Pictures without tiling are made for the CPU to read (a small
// depth pyramid, an exposure value): what lies in our copies of them goes to the game's memory now, on the GPU, before that.
void bcps_native_label_sync(void) {
	static int on = -1;
	if (on < 0) on = !(getenv("BCPS_NATIVE_LABEL_SYNC") && *getenv("BCPS_NATIVE_LABEL_SYNC") == '0');
	if (!on || !g.open || g.poisoned || !g.live_draw) return;
	static uint64_t seen[4] = {~0ull}; // hundreds of labels a frame: nothing has changed since the last one, mostly
	const uint64_t  now[4] = {g.content_gen, g_cp_dirty_gen, g_tgt_gen + g_tgt_va_gen, g_frame_no};
	if (!memcmp(seen, now, sizeof(now))) return;
	memcpy(seen, now, sizeof(now));
	static const BcpsNativeDraw any;
	char                 err[256] = "";
	int                  idx[64], n = 0;
	CpEnsureDirtyIndex();
	for (int i = 0; i < g_cp_dirty_n && n < 64; i++) {
		if (g_cp_dirty_refs[i].kind == 0) continue;
		const CpImg* e = &g.cp_img[g_cp_dirty_refs[i].idx];
		if (e->on && e->dirty && e->held && e->linear && e->out_gen != e->wgen) idx[n++] = g_cp_dirty_refs[i].idx;
	}
	for (int i = 0; i < n; i++) {
		g_ndraw_maps = 0;
		NextCpGen();
		if (CpSyncOut(&any, &g.cp_img[idx[i]], err, sizeof(err))) g_label_sync++;
	}
	TargetsRefreshActive();
	n = 0;
	static int      cand[TARGET_MAX], ncand; // the few without tiling: a frame has hundreds of labels, and every target is a line of memory
	static uint64_t cgen = ~0ull, cframe;
	if (cgen != g_tgt_gen + g_tgt_va_gen + g_lin_gen || cframe != g_frame_no) {
		cgen = g_tgt_gen + g_tgt_va_gen + g_lin_gen, cframe = g_frame_no, ncand = 0;
		for (int i = 0; i < g.ntargets_active; i++) {
			const NTarget* t = &g.targets[g.targets_active[i]];
			if (t->on && !t->dead && t->guest_va && t->kind == 0 && t->have_ps4_tl && t->ps4_tl.array <= 1) cand[ncand++] = g.targets_active[i];
		}
	}
	for (int i = 0; i < ncand && n < 64; i++) {
		const NTarget* t = &g.targets[cand[i]];
		if (t->on && !t->dead && t->guest_va && t->mem_gen != t->content_gen && t->use_frame == g_frame_no) idx[n++] = cand[i];
	}
	for (int i = 0; i < n; i++) {
		g_ndraw_maps = 0;
		NextTargetGen();
		if (TargetSyncOut(&any, &g.targets[idx[i]], err, sizeof(err))) g_label_sync++;
	}
}

// ---------------------------------------------------------------------------------------------
// Two-thread mode helpers (bcps_mt.c).

void bcps_native_set_op(uint64_t seq) { g_op_seq = seq, g_nslow = 0, t_slow = true; }
// Everything recorded so far goes to the GPU, without waiting for it.
int bcps_native_kick(char* err, size_t errlen) {
	if (!g.open || !g.batch.ndraws) return 0;
	g_kick_now = true;
	const int rc = KickBatch(err, errlen);
	g_kick_now = false;
	if (rc) return rc;
	if (g_kick_draws < g.batch.ndraws && SubmitPending()) return 0; // it goes with the next one, bcps_native_gpu_busy asks for it
	return g_kick_draws < g.batch.ndraws ? FlushBatch(err, errlen) : 0; // kicks are off
}
// The GPU still has submitted draws to do, as of the last bcps_native_gpu_progress.
bool bcps_native_gpu_busy(void) { return g_prog < g_kick_draws; }
// Something is recorded, the kernel is free and the GPU is at the last submission it has: time for the next one.
bool bcps_native_kick_due(void) {
	return g.batch.ndraws > g_kick_draws && !SubmitPending() && g_prog >= g_kick_last;
}
// The last operation whose GPU work is finished, read from the fences of the open batch.
uint64_t bcps_native_gpu_progress(void) {
	ProgAdvance();
	if (g_prev.on && g_prog > g_prev.ndraws) (void)RollFinish(false);
	if (g_prog >= g.batch.ndraws) return g_op_seq;
	const uint64_t op = g.batch.draw[g_prog].op;
	return op ? op - 1 : 0;
}
void bcps_native_stuck(char* out, size_t n) {
	const int i = g_prog < g.batch.ndraws ? g_prog : g.batch.ndraws - 1;
	snprintf(out, n, "batch %u ops %d sent %d last %d finished %d older=%d/%d kernel=%u bytes %zu/%zu, next op %llu fence %d; lane %u sent %u done %u, next one's %u", g.batch.seq, g.batch.ndraws, g_kick_draws, g_kick_last, g_prog, g_prev.on, g_prev.ndraws,
	         SubmitPending(), (size_t)g.batch.ib_bytes, (size_t)g_kick_off, i >= 0 ? (unsigned long long)g.batch.draw[i].op : 0, i >= 0 ? DrawDone(i) : -1, g_lane.n, g_lane.sent, LaneSeen(), i >= 0 ? g.batch.draw[i].lane : 0);
	for (uint32_t k = g_ntexlast > 16 ? g_ntexlast - 16 : 0; k < g_ntexlast; k++)
		fprintf(stderr, "NATIVE-STUCK texture by the GPU: op %llu frame %llu batch %u %#llx -> %#llx+%#llx (mapped %#llx) %ux%u parts %u levels %u bits %u block %u sw %u\n",
		        (unsigned long long)g_texlast[k & 15].op, (unsigned long long)g_texlast[k & 15].frame, g_texlast[k & 15].seq, (unsigned long long)g_texlast[k & 15].src, (unsigned long long)g_texlast[k & 15].va,
		        (unsigned long long)g_texlast[k & 15].size, (unsigned long long)VmPrefix(g_texlast[k & 15].va, g_texlast[k & 15].size), g_texlast[k & 15].w, g_texlast[k & 15].h, g_texlast[k & 15].parts,
		        g_texlast[k & 15].levels, g_texlast[k & 15].bits, g_texlast[k & 15].block, g_texlast[k & 15].sw);
}
int bcps_native_display_uid(uint64_t guest_va, uint64_t* uid) {
	DispPic*       pic;
	const NTarget* t = DispSource(guest_va, &pic);
	if (!t && !pic) return -1;
	*uid = pic ? pic->bo.uid : t->bo.uid;
	ShownBo(pic ? &pic->bo : &t->bo, pic ? 0 : t->content_gen);
	return 0;
}
uint64_t bcps_native_batch_state(int* ndraws) {
	*ndraws = g.batch.ndraws;
	return g.batch.seq;
}

int bcps_native_flush(char* err, size_t errlen) {
	if (!g.open) return 0;
	return g.batch.ndraws ? FlushBatch(err, errlen) : 0;
}

int bcps_native_note_guest_write(uint64_t base, uint64_t size, char* err, size_t errlen) {
	if (!g.open || g.poisoned) {
		SetErr(err, errlen, "native runtime is not open or poisoned");
		return -1;
	}
	CacheDropRange(base, size); // BOs the open batch still uses are retired, not freed
	return 0;
}

uint64_t bcps_native_target_gen(void) { return g_tgt_gen; }
int bcps_native_target_vas(uint64_t* out, int max) {
	int n = 0;
	for (int i = 0; i < TARGET_MAX && n < max; i++)
		if (g.targets[i].on) out[n++] = g.targets[i].bo.va;
	return n;
}

int bcps_native_dirty_ranges(uint64_t (*out)[2], int max) {
	if (!g.open || !g.cp_enabled) return 0;
	CpEnsureDirtyIndex();
	if (g_cp_dirty_merged_n > max) return -1;
	for (int i = 0; i < g_cp_dirty_merged_n; i++) out[i][0] = g_cp_dirty_merged[i].lo, out[i][1] = g_cp_dirty_merged[i].hi;
	return g_cp_dirty_merged_n;
}

int bcps_native_host_fill(uint64_t dst, uint64_t size, uint32_t value) {
	GuestWrite gw;
	if (GuestWriteBegin(dst, size, &gw)) return -1;
	uint32_t* p = (uint32_t*)(uintptr_t)dst;
	for (uint64_t i = 0; i < size / 4; i++) p[i] = value;
	GuestWriteEnd(&gw);
	return 0;
}

int bcps_native_host_copy(uint64_t dst, uint64_t src, uint64_t size) {
	GuestWrite gw;
	if (GuestWriteBegin(dst, size, &gw)) return -1;
	BcpsGuestStore((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, size);
	GuestWriteEnd(&gw);
	return 0;
}
