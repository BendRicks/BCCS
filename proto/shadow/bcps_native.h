// SPDX-License-Identifier: GPL-2.0-or-later
//
// Native gfx10 draw submission for libbcps_shadow.so: maps the fixed IB/code/table/fence/spare buffers, the
// draw's guest memory through GEM_USERPTR at the PS4 addresses, prepares sampled images the way ps4_draw does,
// clears the colour/depth targets, submits the IB built by ps4gfx on /dev/dri/renderD128 with raw ioctls, waits,
// and keeps the targets for readback (bcps_native_save). No Vulkan, no libdrm.

#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "gcn_tiling.h"
#include "bcps_hx_frame.h"
#include "ps4gfx.h"

#ifdef __cplusplus
extern "C" {
#endif

// What the native thread asks about a draw's bindings, gathered by the builder thread in a few adjacent cache lines
// (BCPS_NATIVE_DRAW_KEYS): the bindings and images themselves are 0.4 KB each, in lines another core has just written.
typedef struct {
	uint64_t base, size;
	int32_t  slot; // table slot, -1: no descriptor to patch
	uint32_t snap; // BCPS_NATIVE_SNAP: offset + 1 of the copy, 0: none
	uint32_t skip, upto; // the copy holds the bytes [SKIP, UPTO) of it; UPTO 0: all
} BcpsHotRange;
typedef struct {
	uint64_t key;  // BcpsImageKey; 0: look at the image itself
	int32_t  slot;
	uint32_t snap; // BCPS_NATIVE_SNAP: offset + 1 of the copy, 0: none
	uint64_t sig;  // BCPS_NATIVE_IMG_SIG: fingerprint of the texture's bytes in this frame, 0: not taken
	uint32_t ver;  // a short draw: the version of the descriptor its table has already (bcps_native_image_peek), 0: none
	uint32_t at;   // and where it lies there + 1
} BcpsHotImage;
typedef struct {
	uint32_t nrange, nimage;
	uint64_t pad_;
	// BcpsHotRange[nrange], BcpsHotImage[nimage]
} BcpsHotDraw;
// Bytes into the game's memory. Small ones may be a label the game waits for on another thread: each word is stored once and whole,
// as the GPU does. The library's memcpy writes 4 bytes twice when their number is only known at run time; between the two stores
// the game may see the label, free its block and use it for something else, and the second store would break that.
static inline void BcpsGuestStore(void *dst, const void *src, size_t n) {
	if (n > 256 || (((uintptr_t)dst | n) & 3)) {
		memmove(dst, src, n);
		return;
	}
	uint32_t w[64];
	memcpy(w, src, n);
	size_t i = 0;
	n /= 4;
	while (i < n) {
		if (!((uintptr_t)dst + i * 4 & 7) && i + 1 < n) {
			const uint64_t q = (uint64_t)w[i + 1] << 32 | w[i];
			__atomic_store_n((uint64_t *)((char *)dst + i * 4), q, __ATOMIC_RELEASE);
			i += 2;
		} else {
			__atomic_store_n((uint32_t *)((char *)dst + i * 4), w[i], __ATOMIC_RELEASE);
			i++;
		}
	}
}
static inline uint64_t BcpsImageKey(const BcpsNativeImage *img) {
	uint64_t       h = 0x9e3779b97f4a7c15ull ^ img->base;
	const uint64_t v[6] = {img->sharp[0] | (uint64_t)img->sharp[1] << 32, img->sharp[2] | (uint64_t)img->sharp[3] << 32,
	                       img->sharp[4] | (uint64_t)img->sharp[5] << 32, img->sharp[6] | (uint64_t)img->sharp[7] << 32,
	                       img->tiling.size, (uint64_t)img->tiling.first << 40 | (uint64_t)img->mip << 1 | (img->single_mip != 0)};
	for (int i = 0; i < 6; i++) {
		h = (h ^ h >> 32) * 0xd6e8feb86659fd93ull;
		h = (h ^ h >> 29 ^ v[i]) * 0xbf58476d1ce4e5b9ull;
	}
	h ^= h >> 32;
	return h ? h : 1;
}

typedef struct {
	int      slot;
	uint32_t sharp[4];
} BcpsNativeSampler;
// Word 3 of a sampler (type and number) for a border colour that a game keeps in memory.
uint32_t bcps_native_border(const uint32_t rgba[4], int compute);

// A guest buffer a compute dispatch writes: copied to a writable shadow BO before the dispatch and written
// back to guest memory after WAIT_CS. The descriptor table slot is patched to point at the shadow BO.
typedef struct {
	int      slot;
	uint64_t base, size;
} BcpsNativeBuffer;

#define BCPS_NATIVE_MAX_RANGES 512
#define BCPS_NATIVE_TABLE_VA (P4G_OWN_VA + 0x82000000ull)
#define BCPS_NATIVE_FLAT_OFFSET 3072u

typedef struct {
	const uint8_t          *table; // template: guest/flat descriptors + flat words at 3072 or P4G_TABLE_FLAT
	uint32_t                table_bytes; // 4096..P4G_TABLE_MAX
	const P4gMeta          *meta;  // bindings for guest range registration
	const uint32_t         *code;
	size_t                  code_dw;
	uint32_t                rsrc1, rsrc2, rsrc3, resource_limits;
	uint32_t                user_sgprs;
	uint32_t                num_thread[3], dim[3], start[3];
	const BcpsNativeImage  *images; // read-only sampled images
	int                     nimages;
	const BcpsNativeImage  *wimages; // written storage images (detiled -> linear copy -> tiled back)
	int                     nwimages;
	const BcpsNativeSampler *samplers;
	int                     nsamplers;
	const BcpsNativeBuffer *buffers; // written guest buffers
	int                     nbuffers;
	P4gReadable             readable;
	void                   *readable_user;
	uint64_t                prog_hash; // diagnostics only (BCPS_NATIVE_CP_PROF): shader program hash
	bool             gpu_part;    // may run inside the draw batch with its buffers written in guest memory (PartTry)
	uint64_t         indirect_va; // guest address of the group counts queued GPU work still writes; 0: DIM is final
	uint64_t snapped; // BCPS_NATIVE_SNAP: bindings of META whose descriptor in TABLE points to a copy
	uint32_t guest_sync, guest_cmd; // of BcpsCompute
	// Two dispatches with the same key differ in nothing but the constants in the table itself (FLAT_LEN bytes at FLAT_AT), the group
	// counts and the buffers in VARY. 0: not worked out. The builders do it, the native thread compares one number (PartAgain).
	uint64_t again_key;
	uint32_t flat_at, flat_len, nvary;
	const struct BcpsVary* vary;
	// The lines (64 bytes) of TABLE that hold anything: its bindings, the push data, the group counts, the flat words. The others are zero, and
	// the shader reads none of them. All 0: not worked out, the whole table counts.
	uint64_t lines[P4G_TABLE_MAX / 64 / 64];
	int lane; // of a compute queue: 1 nothing it waited for is still to come, 2 it has to stay behind the draws before it (bcps_lane.h)
	const struct BcpsShortCs* sh; // or NULL
} BcpsNativeCompute;
// A dispatch that works on buffers alone (it skins a mesh, culls, sorts), a few hundred of them in a frame, each with buffers of its
// own. Its builder has made the table in the arena and the commands; the native thread looks up what the memory is good for
// (bcps_native_compute_short), 3 us and not 10.
typedef struct BcpsCsRange {
	uint64_t base, size;
	uint8_t  written, snapped, fill; // FILL: 1 the dispatch may fill all of it, 2 the picture in it
} BcpsCsRange;
typedef struct BcpsShortCs {
	uint64_t           table_va;
	uint32_t           nrange, nw;
	const BcpsCsRange* range;
	const uint32_t*    w; // the commands without barrier and fence; W[2], W[3]: the program's address, still to come
} BcpsShortCs;
#define BCPS_CS_WORDS 64
typedef struct BcpsVary { // a buffer that is only read
	uint32_t index, snapped;
	uint32_t words[4], desc[4]; // the game's descriptor, ours
} BcpsVary;

// A ps4aco_texture() call, loaded from libps4aco.so by bcps_shadow.cpp (no link dependency here).
typedef int (*BcpsNativeTextureFn)(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe, unsigned block,
                                   int is3d, const void *packed, void **data, uint64_t *size, unsigned *sw_mode,
                                   unsigned *align, char *err, size_t errlen);
typedef int (*BcpsNativeTextureIntoFn)(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe,
                                       unsigned block, int is3d, const void *packed, void *dst, size_t dst_size,
                                       unsigned *sw_mode, uint64_t *out_size, unsigned *out_align, char *err,
                                       size_t errlen);

// ps4aco_thread_alone(): called once on every thread that lays out textures in the background.
typedef int (*BcpsNativeThreadFn)(void);

// A ps4aco_texture_slice_into() call: write one slice of an already laid out single-mip 2D array in place.
typedef int (*BcpsNativeTextureSliceFn)(unsigned w, unsigned h, unsigned layers, unsigned bpe, unsigned sw_mode,
                                        unsigned z, const void *lin_slice, void *dst, size_t dst_size, char *err,
                                        size_t errlen);

// A ps4aco_surface_linearize() call: copy a top-left view out of a target's gfx10 layout into linear texels.
typedef int (*BcpsNativeSurfaceLinearizeFn)(int kind, unsigned w, unsigned h, unsigned bpe, unsigned view_w,
                                            unsigned view_h, const void *raw, size_t raw_size, void *out,
                                            char *err, size_t errlen);

// A ps4aco_surface_tile() call: lay a tightly packed linear plane into the target's gfx10 layout.
// Returns -1 on error, 0 on success (caller must FlushCpu), or 2 when RAW was written non-temporally and
// is already coherent (no FlushCpu needed).
typedef int (*BcpsNativeSurfaceTileFn)(int kind, unsigned w, unsigned h, unsigned bpe, int plane,
                                       const void *linear, void *raw, size_t raw_size, char *err, size_t errlen);
// A ps4aco_surface_patch_nt() call: patch a top-left W x H region of a target from packed linear rows with
// PITCH texels per row, preserving the rest. Returns -1 error, 1 unsupported, 2 NT-written (no flush). */
typedef int (*BcpsNativeSurfacePatchFn)(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w, unsigned h,
                                        const void *linear, unsigned pitch, void *raw, size_t raw_size,
                                        char *err, size_t errlen);
// A ps4aco_target_view_into() call: retile a target view straight into a sampled layout (no linear buffer).
typedef int (*BcpsNativeTargetViewIntoFn)(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w,
                                          unsigned h, const void *raw, size_t raw_size, void *dst,
                                          size_t dst_size, unsigned *sw_mode, uint64_t *out_size,
                                          unsigned *out_align, char *err, size_t errlen);

typedef struct {
	const uint32_t  *ib;
	size_t           nib;
	const uint8_t   *table; // 4096 bytes from p4g_build
	const uint32_t  *code[2];
	size_t           code_dw[2];
	// Tessellation (tess=1): merged LS+HS code (SPI_SHADER_PGM_LO_LS), combined LS+HS meta, and the tess ring
	// descriptor BO contents + ring BO size from p4g_build.
	bool             tess;
	// Geometry (geometry=1): code[0] is the GS copy shader (VS slot), code[1] PS, code_hs the merged ES+GS
	// main shader (SPI_SHADER_PGM_LO_ES); meta[0] ES, meta[1] PS, meta_gs GS; ringdesc carries the GSVS ring.
	bool             geometry;
	const uint32_t  *code_hs;
	size_t           code_hs_dw;
	const P4gMeta   *meta_hs;
	const P4gMeta   *meta_gs;
	const uint8_t   *ringdesc; // 4096 bytes
	uint64_t         tess_total_ring_size;
	uint32_t         tess_offchip_param; // VGT_HS_OFFCHIP_PARAM
	const P4gTargets *targets;
	GcnTiling        colour_ps4_tl[8]; // PS4 guest layout of each colour target (raw bytes a compute sees)
	bool             colour_ps4_tl_valid[8];
	GcnTiling        depth_ps4_tl;
	bool             depth_ps4_tl_valid;
	GcnTiling        stencil_ps4_tl; // the stencil plane, one byte per texel
	bool             stencil_ps4_tl_valid;
	const P4gMeta   *meta[2];
	const BcpsNativeImage  *images;
	int                      nimages;
	const BcpsNativeSampler *samplers;
	int                      nsamplers;
	const uint32_t  *flat[4]; // VS/ES, PS, LS or GS, HS
	uint32_t         nflat[4];
	uint64_t         index_va, index_size;
	// Diagnostic labels for wait profiling (live hook only; zero in offline replay).
	uint64_t         vs_hash, ps_hash;
	uint32_t         num_indices, num_instances;
	uint8_t          indexed;
	P4gReadable      readable;
	void            *readable_user;
	// Live mode: targets persist by VA and are cleared only when shadPS4 would clear/load them. Offline
	// replay leaves live_targets false and clears every target as ps4_draw does.
	bool             live_targets;
	uint8_t          colour_clear[8];
	uint32_t         colour_clear_word0[8], colour_clear_word1[8];
	uint32_t         scene;       // BcpsDraw.scene
	uint8_t          depth_clear, stencil_clear;
	uint32_t         depth_clear_bits, stencil_clear_value;
	bool             depth_read_only; // the draw tests depth but writes neither depth nor stencil
	bool             z_keep;          // it does not write depth (stencil perhaps)
	uint32_t         guest_sync;      // counts the game's cache flushes and waits before this draw; 0 unknown
	uint32_t         depth_regs[2];   // DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, for reports
	// Live target seeding: fill linear target geometry (w x h x bpe, top-left Vulkan reference content).
	int             (*target_seed)(void *user, int kind, unsigned mrt, unsigned plane, uint64_t guest_va,
	                               unsigned w, unsigned h, unsigned bpe, uint8_t *out, char *err, size_t errlen);
	void            *target_seed_user;
	uint32_t         va_slot; // slot reserved by bcps_native_prepare_slot() for p4g_build's slot VAs
	// Two-thread mode: TABLE is the caller's scratch, written in place, and only this many bytes of it are used (0:
	// 4096, copied first). code_in_heap: the IB points at code uploaded by bcps_native_code_va already.
	uint32_t         table_bytes;
	bool             code_in_heap;
	// Indirect draw whose arguments queued GPU work still writes: their guest address (VkDrawIndirectCommand or the
	// indexed form). num_indices/num_instances in the IB are placeholders then. 0: a draw with known counts.
	uint64_t         indirect_va;
	// The IB decoded by a builder thread (bcps_delta.h), or NULL. Slot-dependent registers are then patched in the
	// plan only, and in the IB when it is sent whole.
	struct BcpsDrawPlan* plan;
	const BcpsHotDraw *hot; // or NULL; the metas then have no bindings
	// The words of the IB that depend on the slot (p4g_rebase_list), when the caller knows them already.
	const uint32_t  *patch;
	int              npatch;
	// Guest buffers its shaders write (written images are marked in IMAGES).
	uint8_t          nwbuf;
	BcpsNativeBuffer wbuf[8];
} BcpsNativeDraw;

// Short draws (BCPS_NATIVE_SHORT_DRAW, on by default): a draw whose commands were made for an earlier one. What the two have
// in common stays where it is, in the template, for as long as anything queued may refer to it. The queue carries only what
// is the draw's own, and its table of resources is written by the builder right into the memory the GPU reads (the arena).
// Before, each draw took 11 KB of the queue: 40 MB a frame that no cache holds, read line by line by the native thread.
#define BCPS_TPL_TAIL 48
typedef struct {
	uint64_t        id; // of its state, addresses of the shaders included: the same for equal ones (native thread)
	const uint32_t* ib; // the whole draw, for slot 0; the native thread puts the addresses of the shaders in
	uint32_t        nib, state; // dwords, and how many of them are state alone: the rest is the tail
	uint32_t        ntail;      // without the padding at the end
	uint16_t        tab[2], fence, draw; // in the tail: low words of the table's address and the fence's; the packet NUM_INSTANCES
	int             npatch;
	uint32_t        patch[24];  // as p4g_rebase_list found them
	bool            vport;      // VP: where the first viewport is in IB (bcps_native_vport_at)
	uint16_t        vp[6];
	BcpsNativeDraw  nd;         // targets, shaders, depth and stencil: the draw without anything of its own
	P4gTargets      targets;
	uint64_t        last;       // builder: the last operation that has it
	uint32_t        parks;      // and how many that have it wait for their turn (BcpsPark); atomic
	// the native thread's:
	bool            heap;
	int             nused;      // the targets as found in generation TGEN of their set
	uint64_t        tgen;
	void*           used[12];
} BcpsTpl;
typedef struct {
	BcpsTpl*  t;
	uint8_t*  table; // in the arena, finished but for images that need the native thread; written to, never read
	uint64_t  table_va;
	uint32_t  table_bytes, guest_sync;
	uint32_t  w[8];  // count of instances; indexed: type, size of the buffer, address (2), count; else the count
	uint64_t  index_va, index_size; // size 0: a copy, or none
	uint32_t  num_indices, indexed;
	int32_t   nblock; // MB of guest memory it reads, each once; -1: look at the ranges
	uint32_t  nimage;
	uint32_t  nw;     // buffers of the game's memory its shaders write
	const BcpsNativeBuffer* w_buf;
	const uint32_t*        block;
	const BcpsHotDraw*     hot;
	const BcpsNativeImage* images;
} BcpsShortDraw;
// A short draw whose builder has done everything about it before its turn came, and has gone on to the next one: whoever has the
// turn when it is this one's puts it into the queue (ParkDrain in bcps_builder.h).
typedef struct {
	BcpsShortDraw  s;
	const uint8_t* body;  // what S points to but the table and template: memory of the builder's
	uint32_t       nbody; // as much of it as the native thread reads as a rule
	uint64_t*      freed; // gets SEQ: when that is through, the memory is free
	uint64_t       seq;
} BcpsPark;
// 0 queued, -1 error, 1: not this way, nothing was queued; bcps_native_draw has to do it.
int      bcps_native_draw_short(const BcpsShortDraw* s, uint32_t slot, char* err, size_t errlen);
bool     bcps_native_tpl_heap(BcpsTpl* t); // are its shaders in the heap (native thread)?
// The arena: PARTS equal parts, one for each builder. 0: there is none.
uint64_t bcps_native_arena(uint32_t parts, uint8_t** cpu, uint64_t* bytes);
// Any thread: the descriptor the native thread last found for an image, and its version; 0: none.
uint32_t bcps_native_image_peek(uint64_t key, uint32_t desc[8], uint32_t* at);
int      bcps_native_sampler_desc(const BcpsNativeSampler* smp, uint32_t desc[4]); // 0: done

// For a temporal upscaler (bcps_hx.inc). MODE 0 off, 1 the scene's depth is copied, 2 and the scene is moved by a part of a
// pixel, another one in every frame; OUT_W: how wide the picture will be. Any thread.
void bcps_native_hx_mode(int mode, uint32_t out_w);
void bcps_native_lod_bias(int b);                            // any thread: textures finer by so many 256ths of a level (below 0)
void bcps_native_hx_scene(uint32_t no);                      // native thread: before a draw of another scene
bool bcps_native_hx_is_scene(uint64_t depth_va);
void bcps_native_hx_shown(uint32_t token, uint64_t guest_va, uint32_t scene); // native thread: the game shows a picture
int  bcps_native_hx_frame(uint32_t token, BcpsHxFrame *out); // any thread, once the picture is finished; -1: nothing
int  bcps_native_hx_buffer(int *fd, uint64_t *size);         // as a dma-buf (the caller closes it); -1: nothing was copied yet
bool bcps_native_vport_at(const uint32_t *ib, size_t n, uint16_t at[6]);

void bcps_native_set_texture_fn(BcpsNativeTextureFn fn);
void bcps_native_set_texture_thread_fn(BcpsNativeThreadFn fn); // without it no texture is laid out in the background
// GPU address (256-byte aligned) of an uploaded copy of this compiled shader; the copy is made once and stays. CODE must
// never change or be freed while the runtime is open. 0: no room (use the slot's own code window).
uint64_t bcps_native_code_va(const uint32_t *code, size_t dwords);
void bcps_native_set_texture_into_fn(BcpsNativeTextureIntoFn fn);
void bcps_native_set_texture_slice_fn(BcpsNativeTextureSliceFn fn);
void bcps_native_set_surface_linearize_fn(BcpsNativeSurfaceLinearizeFn fn);
void bcps_native_set_target_view_into_fn(BcpsNativeTargetViewIntoFn fn);
void bcps_native_set_surface_tile_fn(BcpsNativeSurfaceTileFn fn);
void bcps_native_set_surface_patch_fn(BcpsNativeSurfacePatchFn fn);
// 0: device/context/fixed buffers ready. -1 with err.
int  bcps_native_open(char *err, size_t errlen);
void bcps_native_close(void);
// Reserve the slot-arena index whose VAs p4g_build must bake into the next draw IB; may flush a full batch.
int  bcps_native_prepare_slot(uint32_t *slot, char *err, size_t errlen);
// Queue one draw in the current batch; dependencies flush the batch as needed. 0 or -1 with err.
int  bcps_native_draw(const BcpsNativeDraw *d, char *err, size_t errlen);
// Submit one compute dispatch on the compute ring and wait for it. Written buffers/images are copied back to
// guest memory; -1 with err on failure (a failed job poisons the context).
int  bcps_native_compute(const BcpsNativeCompute *c, char *err, size_t errlen);
int  bcps_native_compute_short(const BcpsNativeCompute *c, char *err, size_t errlen); // C->sh; 0 done, -1 error, 1: not this way
uint32_t bcps_native_cs_words(const BcpsNativeCompute *c, uint64_t code_va, uint64_t table_va, uint32_t *w); // any thread
void bcps_native_buffer_desc(uint64_t va, uint64_t size, uint32_t d[4]); // any thread
// Write the last draw's target buffers: PREFIX.colourN.raw and PREFIX.depth.raw (the raw swizzled bytes, like
// ps4_draw's colour/depth raw files). 0 or -1.
int  bcps_native_save(const char *prefix, char *err, size_t errlen);
// Write one live persistent target by native VA (bytes = requested target size).
int  bcps_native_save_target(uint64_t va, uint64_t size, const char *path, char *err, size_t errlen);
// Write the most recently used live persistent target for a PS4 guest address and kind (0 colour,
// 1 depth, 2 linear), returning its geometry/bytes. -1 if that guest target is not in the live cache.
int  bcps_native_save_guest(uint64_t guest_va, int kind, const char *path, uint64_t *size, uint32_t *width,
                            uint32_t *height, uint32_t *bpe, char *err, size_t errlen);
// Copy a live persistent target directly into linear memory (no files): kind 0 colour (gfx10 tiled, linearized
// through ps4aco_surface_linearize), 1 depth, 2 linear. With out == NULL / out_size == 0 only fills geometry.
// The output is width * height * bpe tightly packed bytes. -1 if the target is absent or out is too small.
int  bcps_native_read_guest_linear(uint64_t guest_va, int kind, void *out, size_t out_size, uint32_t *width,
                                   uint32_t *height, uint32_t *bpe, char *err, size_t errlen);
// D2: identify a live target BO and optionally export its dma-buf fd (PRIME_HANDLE_TO_FD). fd == NULL only
// fills metadata. Caller owns the returned fd; -1 if no live target, with err.
int  bcps_native_export_target(uint64_t guest_va, int kind, int* fd, uint64_t* uid, uint32_t* width,
                               uint32_t* height, uint32_t* bpe, uint32_t* sw_mode, uint64_t* bo_size,
                               uint64_t* content_size, char* err, size_t errlen);
// CP DMA on the native side: fill a word range with VALUE (GDS offset or guest VA), or copy bytes between
// guest VAs and/or the native GDS BO. Guest writes use the emulator's temporary mprotect and invalidate
// overlapping native caches. 0 or -1 with err.
int  bcps_native_cp_fill(uint64_t dst, uint32_t num_bytes, uint32_t value, bool is_gds, char *err,
                         size_t errlen);
int  bcps_native_cp_copy(uint64_t dst, uint64_t src, uint32_t num_bytes, bool dst_gds, bool src_gds,
                         char *err, size_t errlen);
// Counter traffic of the command processor, on the GPU inside the open batch where possible (BCPS_NATIVE_GPU_PART).
// KIND 0: GDS[dst] = value, 1: GDS[dst] = guest[src], 2: guest[dst] = GDS[src].
// Occlusion queries. The GPU writes how many samples have passed the depth test so far; the place it is written to, -1: no.
int  bcps_native_query(char *err, size_t errlen);
bool bcps_native_query_read(uint32_t place, uint64_t *out, uint32_t n); // N counters as the PS4 has them; false: not written
int  bcps_native_gds_op(int kind, uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, char *err, size_t errlen);
bool bcps_native_gpu_part_on(void);
int  bcps_native_cp_copy_rows(uint64_t dst_base, uint64_t src_base, uint64_t ctl_base, uint32_t dim_x,
                              uint32_t stride, char *err, size_t errlen);

// Live-path accounting since the previous call (diagnostics only; resets the counters).
typedef struct {
	uint64_t draws, images, direct, hits, misses, hash_bytes;
	uint64_t prep_us, submit_us, wait_us;
	uint64_t targets_us, register_us, images_us, samplers_us, hash_us;
	uint64_t memo_hits, memo_misses;
	uint64_t tv_hits, tv_misses, tv_us; // target-view retile cache hits/misses and their time
	uint64_t pi_pre_us, pi_sig_us, pi_find_us, pi_store_us; // image-prep sub-phases
	uint64_t pi_gather_us, pi_aco_us, pi_cache_us, pi_alloc_us, pi_gfx_us; // pi_store breakdown
	uint64_t tex_jobs, tex_wait_us, tex_gpu; // textures laid out by the workers, the waits for them, and those the GPU laid out
	uint64_t pi_mip_n, pi_pitch_n, pi_tiled_n;
	uint64_t cache_evictions, cache_fail;
	uint64_t computes;
	// Compute-specific phase times (counted in addition to the draw+compute totals above).
	uint64_t compute_register_us, compute_writes_us, compute_reads_us, compute_ib_us;
	uint64_t compute_submit_us, compute_wait_us, compute_writeback_us;
	uint64_t compute_wb_drop_us, compute_wb_sync_us, compute_wb_img_us;
	uint64_t compute_wb_flushbuf_us, compute_wb_flushimg_us;
	uint64_t draw_drop_us;
	// Persistent compute shadow cache (buffers/images): hits, clean reloads, guest flushes, direct samples.
	uint64_t cp_buf_hit, cp_buf_reloads, cp_img_hit, cp_img_reloads, cp_buf_flush, cp_img_flush, cp_direct;
	uint64_t cp_buf_direct, cp_buf_direct_fail, cp_buf_direct_calls, cp_buf_direct_deny;
	uint64_t cp_buf_direct_deny_target, cp_buf_direct_deny_lin;
	// Native BO memory accounting snapshot (bytes; diagnostics only, refreshed by take_stats).
	uint64_t mem_fixed, mem_targets, mem_img_cache, mem_map_cache, mem_cp, mem_dyn, mem_userptr;
	uint32_t n_targets, n_img_cache, n_map_cache, n_cp, n_dyn, n_userptr;
} BcpsNativeStats;

void bcps_native_take_stats(BcpsNativeStats *out);
// End of a live frame: invalidates the per-frame texture-hash memo (safe to call anytime; no-op offline).
double bcps_native_now_us(void); // TSC based microseconds, for durations only
void bcps_native_frame_end(void);
// Call before the CP signals the guest CPU (EOP/EOS/ReleaseMem/WriteData); see BCPS_NATIVE_CS_FLUSH=fence.
void bcps_native_fence(void);
void bcps_native_label_sync(void); // before a label is written: what the CPU may read goes to the game's memory
uint32_t bcps_native_lane_kick(void); // bcps_lane.h
uint32_t bcps_native_lane_due(void);
uint32_t bcps_native_lane_done(void);
bool bcps_native_lane_took(void);
bool bcps_native_lane_likes(uint32_t prog_hash); // it went there lately without anything of ours before it
void bcps_native_over(int step); // dispatches that pass others: 1 the first, 2 one more, 0 that was all
bool bcps_native_lane_on(void);
uint64_t bcps_native_ops(void); // changes with every operation the open batch gets
void bcps_native_lane_join(void);
void bcps_native_op_quiet(void); // the operation being run leaves everything as it was
// Diagnostics (stall watchdog): compute outputs not yet written back to guest memory. Racy by design.
void bcps_native_dump_dirty(void);
int  bcps_native_dirty_at(uint64_t addr, uint64_t* base, uint64_t* size, int* kind); // kind 0 buffer, 1 image

// ---- for the two-thread mode (bcps_mt.c) ----
// Identity of the open draw batch (changes whenever one ends) and its number of draws.
uint64_t bcps_native_batch_state(int *ndraws);
void bcps_native_set_op(uint64_t seq);     // the queue operation the next calls belong to
double bcps_native_slow_us(uint64_t* from);
int  bcps_native_slow_say(char* out, size_t n); // the pieces of the present operation that took over 0.3 ms
int  bcps_native_kick(char *err, size_t errlen);
void bcps_native_set_maps_gen(const uint64_t *gen);
#ifndef BCPS_MAP_LOG
#define BCPS_MAP_LOG 8192
typedef struct { struct { uint64_t lo, hi; } at[BCPS_MAP_LOG]; } BcpsMapLog;
#endif
void bcps_native_set_maps_log(const BcpsMapLog *log);
// BCPS_NATIVE_NPROF=1: where the native thread's time goes, by step, in ns per draw and ms per frame every 120 frames.
extern int      g_np;
extern uint64_t g_npt, g_npv[32], g_npn[32];
#if defined(__x86_64__)
#include <x86intrin.h>
#define NP(i) do { if (g_np > 0) { const uint64_t np_ = __rdtsc(); g_npv[i] += np_ - g_npt, g_npn[i]++, g_npt = np_; } } while (0)
#else
#define NP(i) ((void)0)
#endif
extern uint32_t bcps_hx_scene_at[64]; // by token of a picture: the scene's number behind it
extern uint32_t bcps_live_bits; // DIR/off of BCPS_NATIVE_LIST: parts turned off in a running game, to compare (64: draw templates, 128: known maps)
uint64_t bcps_native_gpu_progress(void);   // last operation finished on the GPU
bool bcps_native_gpu_busy(void);
bool bcps_native_kick_due(void);
void bcps_native_write_note(uint64_t base, uint64_t size, int line); // BCPS_NATIVE_WRITERS: somebody wrote there
int bcps_native_writers(uint64_t addr, char* out, size_t size); // who wrote last in the 64 KB around ADDR; 0: nothing noted
void bcps_native_stuck(char* out, size_t n); // what the GPU has and has not done, for the log
// BCPS_NATIVE_IMG_SIG=1, any thread: the hash the image cache keeps for IMG's bytes in guest memory, 0 if the runtime
// does not know the image (KEY: BcpsImageKey) or takes it another way. FRAME: one value for all draws of a frame.
// BCPS_NATIVE_SNAP=1: BYTES of memory at BCPS_NATIVE_SNAP_VA (bcps_snap.h). 0: is it there?
#define BCPS_NATIVE_SNAP_VA (P4G_OWN_VA + 0x2180000000ull)
#define BCPS_NATIVE_SNAP_BYTES (48u << 20)
void*    bcps_native_snap_buffer(uint32_t bytes);
// Switches for comparing a running game with itself: the number (hex) in the file DIR/off of BCPS_NATIVE_LIST=DIR, read once a
// frame. 1: no copies of small buffers, 2: no repeated dispatches, 4: no dispatches side by side, 8: the counts of indirect
// draws read by the CPU after a wait, 16: a full barrier before every draw,
// 32: operation fences without the L2 write-back.
uint32_t bcps_native_live(void);
// Did an operation since the last call make the GPU read guest memory in place (not a copy, not a target)?
bool     bcps_native_direct_take(void);
bool     bcps_native_is_target(uint64_t base, uint64_t size); // memory of a live target or of its HTILE
#define BCPS_DIRECT_MAX 12
void     bcps_native_kernel_say(uint64_t frame); // once a frame: what the kernel took long for
int      bcps_native_direct_info(const uint64_t (**info)[3]); // kind (letter), address, size
bool     bcps_native_image_in_place(const BcpsNativeImage* img);
uint64_t bcps_native_image_sig(const BcpsNativeImage* img, uint64_t key, uint64_t frame);
bool bcps_native_haz_snap(void);  // BCPS_NATIVE_HAZ (bcps_haz.h)
void bcps_native_haz_check(void);
#define BCPS_NATIVE_ROWS_MAX (64 * 1024 - 256) // bytes of one bcps_native_gpu_rows
// CP DMA in the batch: BYTES from SRC, or VALUE everywhere (SRC 0). 1: queued, 0: not possible, -1: error.
int  bcps_native_gpu_dma(uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, bool lane, char *err, size_t errlen);
int  bcps_native_gpu_rows(uint64_t dst, uint64_t span, const uint32_t *runs, uint32_t nrun, const void *data,
                          uint32_t bytes, char *err, size_t errlen);
typedef struct { // a buffer the game shows on the screen: its layout in memory, and the one of the picture made of it
	uint64_t  va, size;
	uint32_t  width, height, bpe, sw_mode;
	GcnTiling tl;
} BcpsNativeDisplay;
int  bcps_native_hold(uint64_t uid); // the screen reads this picture: submissions that use it wait; 0: it is done. -1: not known
int  bcps_native_display_info(const BcpsNativeDisplay *d, char *err, size_t errlen); // nothing may be queued
int  bcps_native_display_uid(uint64_t guest_va, uint64_t *uid);
int  bcps_native_flush(char *err, size_t errlen); // submit and finish the open batch
// Guest memory in the range was already written by the CP thread: drop native copies of it.
int  bcps_native_note_guest_write(uint64_t base, uint64_t size, char *err, size_t errlen);
// {lo, hi} ranges whose current bytes are still in native compute shadows; -1 when they do not fit MAX.
int  bcps_native_dirty_ranges(uint64_t (*out)[2], int max);
// Native addresses of the live targets, and a counter that changes with that set.
uint64_t bcps_native_target_gen(void);
int  bcps_native_target_vas(uint64_t *out, int max);
// Guest memory writes that touch no runtime state and may run beside another thread's bcps_native_* call.
int  bcps_native_host_fill(uint64_t dst, uint64_t size, uint32_t value);
int  bcps_native_host_copy(uint64_t dst, uint64_t src, uint64_t size);

#ifdef __cplusplus
}
#endif
