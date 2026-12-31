// SPDX-License-Identifier: GPL-2.0-or-later
//
// ps4gfx in C: a gfx10 draw for the BC-250 built straight from PS4 (gfx7) register state, the same
// translation as gfx/ps4gfx.py (which stays the reference: the CLI here writes byte-identical
// .ib/.table/.map/.lst and the same report). This is the library the live path will call per draw;
// the inputs are in memory, the CLI (ps4gfx_cli.c) only reads files into them.

#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "../run/gcn_tiling.h"

#ifdef __cplusplus
extern "C" {
#endif
// A "KEY TOKEN..." text as ps4gfx.py's read_kv sees it: '#' starts a comment, empty lines dropped.
typedef struct {
	int    ntok;
	char** tok; // tok[0] is the key
} P4gLine;

typedef struct {
	int      nline;
	P4gLine* line;
} P4gKv;

// Guest memory the draw may read: where it is, which file holds it (for the map's "load" line), how big.
typedef struct {
	uint64_t    addr, size;
	const char* path;
} P4gMem;

// Whether the guest bytes [addr, addr + size) can be read (a capture holds them; in the live path: mapped).
typedef bool (*P4gReadable)(void* user, uint64_t addr, uint64_t size);

// --- structured inputs (live path, part 2): the state and the .meta/.txt lines without text ---
// The live path builds these straight from shadPS4's registers and our shader modules, so p4g_build does
// not have to render, print and tokenize strings on every draw. The text fields of P4gInput still work:
// the CLI and the replay tools parse them into the same structures.

#define P4G_STATE_MAX_REGS 640 // g_cand of ps4state.c must fit, else every draw takes its slow way

// One register of the state: reg is the index in p4g_rdb_gfx7()->regs (the last mapping of that name).
typedef struct {
	uint32_t reg, v;
} P4gStateReg;
const char* p4g_reg_name(uint32_t idx); // of P4gStateReg.reg

typedef struct {
	int         nregs;
	P4gStateReg regs[P4G_STATE_MAX_REGS];
	// The draw lines: draw_index_auto <d1> <d2> or draw_index_2 <max_size> <index_base> <icount> <initiator>.
	bool     have_draw, auto_draw;
	uint64_t d1, d2;                                  // auto: num_indices, initiator
	uint64_t max_size, index_base, icount, initiator; // indexed
	bool     have_itype;
	uint64_t index_type;
	bool     have_inst;
	uint64_t num_instances;
} P4gState;

// What ps4gfx reads from ps4_aco's .txt (the details of the ps4n-v2 ABI).
typedef struct {
	bool     ok;
	char     err[256]; // why not, when !ok: p4g_build's own message for that txt
	uint64_t rsrc1, rsrc2, param_exports, pos_exports, misc_exports, clip_dist_mask, cull_dist_mask;
	uint64_t spi_ps_input_ena, spi_ps_input_addr, col_format, uses_discard, num_interp, push_offset;
	uint64_t z_format; // SPI_SHADER_Z_FORMAT the PS exports in, plus one; 0: compiled before ps4_aco said so
	// Tessellation merged LS+HS (ps4_aco "ls_hs") metadata.
	uint64_t tess_num_patches, tess_in_cp, tess_out_cp, tess_prim_mode;
	uint64_t tess_offchip_ring_size, tess_factor_ring_size, tess_total_ring_size, tess_hs_offchip_param;
	// Geometry merged ES+GS (ps4_aco "geom") metadata and its generated GS copy shader.
	uint64_t gs_num_components[4], gs_vertices_in, gs_vertices_out, gs_invocations, gs_input_prim, gs_output_prim;
	uint64_t esgs_itemsize, vgt_esgs_ring_itemsize, gs_lds_size;
	uint64_t gs_es_verts_per_subgroup, gs_prims_per_subgroup, gs_inst_prims_in_subgroup;
	uint64_t copy_rsrc1, copy_rsrc2, copy_code_size, copy_num_sgprs, copy_num_vgprs;
} P4gOwn;

// A binding of a .meta (shadPS4's resource descriptor as the runtime builds it).
enum {
	P4G_BIND_GUEST, P4G_BIND_FLATBUF, P4G_BIND_BDA_PAGETABLE, P4G_BIND_FAULT_BUFFER, P4G_BIND_GDS,
	P4G_BIND_SHARED_MEMORY, P4G_BIND_CLIP_PLANES, P4G_BIND_ORDERED_COUNT, P4G_BIND_IMAGE, P4G_BIND_SAMPLER,
};
typedef struct {
	uint32_t index, type, written;
	bool     has_sharp, has_written, has_tiling, has_size;
	uint32_t navail; // sharp words present (at most 8); of a flat buffer: P4G_FLAT_OF_HS if it is the HS's in a merged LS+HS
	uint32_t words[8];
	const struct BcpsTexTable* tab; // an image binding that is a list of images: the shader picks one
	uint64_t tiling_size;
	GcnTiling tiling; // guest layout of an image binding (has_tiling)
	// Storage-image mip fallback (meta token "mip N"): this descriptor slot is a one-mip view selected at absolute
	// level N; dynamic-index fallback emits one binding slot per level.
	uint32_t mip;
	uint8_t  single_mip;
	// A buffer whose elements the shader picks by the number of the vertex (BY 1) or instance (2) alone, plus ADD (a word of
	// this draw's constants), and reads to REACH words past the element's beginning. 0, 4: not so (bcps_fixes.py, 20).
	uint8_t  by;
	uint8_t  reach;
	uint32_t add;
} P4gMetaBind;

#define P4G_META_MAX_BIND 256

// A sampled or written picture the way the native runtime (shadow/bcps_native.c) takes it.
typedef struct {
	int       slot;
	uint64_t  base;
	uint32_t  sharp[8];
	GcnTiling tiling;
	uint32_t  mip;        // storage-image mip view (meta token "mip N"): absolute mip level
	uint32_t  single_mip; // 1: this binding is a one-mip view selected at `mip`
	uint32_t  written;    // a storage image the shader writes
	const struct BcpsTexTable* tab; // a list of pictures instead (BASE is 0): the descriptor slot holds its address
} BcpsNativeImage;

// A list of pictures, one of which a shader picks by a number (shc/gcn2spv.cpp makes them, one per content). The descriptors
// lie one after the other, 32 bytes each.
#define BCPS_TABLE_MAX 256
typedef struct BcpsTexTable {
	uint64_t               key;
	uint32_t               n;
	const BcpsNativeImage* img; // base 0: nothing there
	uint64_t               lo, hi; // all of them lie in here
	uint32_t               read_seq; // the last queued operation that reads them (bcps_mt.c); 0: none
	// The native thread's: where the descriptors are, and what that was true for.
	uint64_t               va, stamp[6];
	uint64_t               pos; // VA's place in the ring, counted from the start of the run
	uint8_t*               desc;
} BcpsTexTable;

// The descriptor table: bindings 0..63 at 32 bytes each, push data from 2048 (and, for compute, flat words from 3072),
// the other bindings from 4096, and flat words that do not fit below 4096 (compute) after them.
#define P4G_BIND_MAX   256
#define P4G_TABLE_BASE 4096u
#define P4G_TABLE_FLAT (P4G_TABLE_BASE + (P4G_BIND_MAX - 64) * 32u)
#define P4G_TABLE_NUMWG 3008u // compute: address of the dispatch arguments (0: they follow), then the three group counts
#define P4G_TABLE_MAX  16384u
#define P4G_BIND_AT(slot) ((uint32_t)(slot) < 64u ? 32u * (uint32_t)(slot) : P4G_TABLE_BASE + 32u * ((uint32_t)(slot) - 64u))
// The bytes a buffer of the game (V#, its first three words) covers. The console counts in whole 32-bit words: a word of which the
// buffer still holds a part is read, as with vertices of 6 bytes, an odd number of them, that are fetched 8 bytes at a time.
static inline uint64_t P4gVBytes(const uint32_t* w) {
	const uint64_t base = w[0] | (uint64_t)(w[1] & 0xfffu) << 32, stride = w[1] >> 16 & 0x3fffu, n = stride ? w[2] * stride : w[2];
	return n ? ((base + n + 3) & ~3ull) - base : 0;
}
// Bytes of the table with bindings below TOP.
#define P4G_TABLE_BYTES(top) ((uint32_t)(top) <= 64u ? P4G_TABLE_BASE : P4G_TABLE_BASE + 32u * ((uint32_t)(top) - 64u))

typedef struct {
	uint32_t    num_user_data, n_user_data_tokens;
	uint32_t    user_data[16];
	uint32_t    cb_info[8];
	int         nbind;
	P4gMetaBind bind[P4G_META_MAX_BIND];
} P4gMeta;

// The native step's target layout (p4g_targets): what p4g_build builds its colour and depth state from. The
// live path passes these numbers instead of formatting and parsing the --colour-target/--depth-target strings.
typedef struct {
	int      nfields; // 0: no depth buffer; 3: VA, SW_MODE, SIZE; 5: ... STENCIL_OFFSET, STENCIL_SW_MODE
	uint64_t va, size;
	uint32_t sw_mode, stencil_offset, stencil_sw_mode;
	uint32_t bpe, width, height; // initial depth buffer: BPE bytes per texel (2 or 4)
	uint32_t clear;              // the value every depth texel starts at (D16 in low 16 bits, D32 bits)
	uint32_t stencil_clear;      // S8 value every stencil byte starts at
	uint64_t guest_va, stencil_guest_va; // PS4 guest target base (live target identity)
	uint32_t tile_mode;          // PS4 TileMode (DB_Z_INFO.TILE_MODE_INDEX)
	uint32_t stencil_tile_mode;  // the same of the stencil plane (DB_STENCIL_INFO)
	uint32_t slice;              // which slice of an array GUEST_VA is: each lies in the banks in its own order
	uint64_t htile_va;           // where the PS4 keeps this slice's HTILE; 0: it has none
	uint32_t htile_flags;        // 1 linear, 2 with stencil, 4 ZRANGE_PRECISION
	uint32_t samples;            // per pixel; 0 means 1
	uint64_t hz_off;             // our own HTILE (depth ranges of 8x8 pixels) starts that far into SIZE; 0: none
	uint64_t hz_surf;            // then the bytes of the surface itself
} P4gDepthTarget;
#define P4G_HZ_BYTES(w, h) ((((uint64_t)(w) + 1023) / 1024) * (((uint64_t)(h) + 511) / 512) * 32768) // gfx1013: blocks of 1024x512
#define P4G_HZ_FULL 0xFFFC000Fu // a word of it: pixels uncompressed, any depth in 0..1
#define P4G_DEPTH_BYTES(d) ((d)->hz_off ? (d)->hz_surf : (d)->size)

typedef struct {
	uint8_t     mrt;
	uint64_t    va, size;
	uint32_t    sw_mode;
	const char* hexclear; // bytes of the starting texel, lowercase hex without 0x
	uint64_t    guest_va;  // PS4 guest target base (live target identity)
	uint32_t    bpe, width, height, format, number_type;
	uint32_t    tile_mode; // PS4 TileMode (31 when LINEAR_GENERAL, else TILE_MODE_INDEX)
	uint32_t    slice;     // which slice of an array GUEST_VA is
	uint32_t    samples;   // per pixel; 0 means 1
} P4gColourTarget;

typedef struct {
	bool                   linear; // MRT0 is our linear surface at linear_va
	uint64_t               linear_va;
	bool                   have_linear; // there is a live MRT0 linear surface (p4g_targets knows its size)
	uint32_t               linear_w, linear_h, linear_bpe;
	uint64_t               linear_guest_va;
	uint32_t               linear_format, linear_number_type;
	bool                   have_depth;
	P4gDepthTarget         depth;
	int                    ncolour;
	P4gColourTarget        colour[8];
} P4gTargets;

typedef struct {
	const char* state_path; // only for the .lst header
	const char* outp;       // OUTPREFIX: the map names OUTPREFIX.table, .colourN.raw, .depth.raw
	P4gKv       state;      // STATE.ps4: "NAME VALUE" (gfx7 names), draw_index_auto / draw_index_2 / ...
	const char* own[2];     // ps4_aco's VS/ES and PS (prefix of .bin/.txt)
	P4gKv       own_txt[2]; // their .txt
	P4gKv       meta[2];    // ps4_shc's .meta of the VS/ES and PS
	// Tessellation (--ls-hs): merged LS+HS own/meta in addition to own[0] (ES) and own[1] (PS).
	const char* own_hs;
	P4gKv       own_hs_txt;
	P4gKv       meta_hs;
	// Geometry (--gs-meta): GS meta in addition to own[0] (merged ES+GS), own[1] (PS) and meta[0]/meta[1].
	P4gKv       meta_gs;
	// Structured inputs. When set they replace the text fields above.
	const P4gState* state_s;
	const P4gOwn*   own_s[2];
	const char*     own_err[2]; // a txt p4g_own_parse refused: its message
	const P4gMeta*  meta_s[2];
	const P4gOwn*   own_hs_s;
	const char*     own_hs_err;
	const P4gMeta*  meta_hs_s;
	const P4gMeta*  meta_gs_s;
	const uint32_t* flat[4];   // [0] VS/ES, [1] PS, [2] LS or GS, [3] HS; flattened user data for flatbuf bindings
	uint32_t        nflat[4];
	const P4gTargets* targets; // structured targets (live path); replaces the target strings below
	bool          use_colour_active_mask; // live path: pipeline mrt_mask overrides CB_TARGET_MASK bits
	uint8_t       colour_active_mask;
	bool          use_depth_active;       // live path: pipeline depth attachment presence overrides stale DB regs
	bool          depth_active;
	const P4gMem* mem;
	int           nmem;
	P4gReadable   readable; // the live path: memory checks through this instead of mem (which may be empty)
	void*         readable_user;
	const char*   clear; // NULL: "0xff402010"
	const char*   ref, *linear_target, *depth_target, *swizzled_target; // NULL when not given
	const char**  colour_target;
	int           ncolour_target;
	bool          no_text; // live path: only the IB and the descriptor table (no map/lst/report)
	bool          null_ps; // live path: there is no PS stage; own[1]/meta[1] describe a synthesized null PS
	// Live batched draws put per-draw code/table/ringdesc/fence/spare in a slot arena at
	// P4G_SLOT_VA_BASE + va_slot * P4G_SLOT_STRIDE (slot 0 is a valid slot when use_slots is set).
	bool          use_slots;
	uint32_t      va_slot;
	// Diagnostic/experimental event mask (0 = normal ps4_draw IB). Bit 0 omits EV_VGT_FLUSH, bit 1 omits the
	// CB/DB meta flushes, bit 2 replaces RELEASE_MEM's cache flush with a plain fence WRITE_DATA, bit 3 omits
	// EV_SQ_NON_EVENT, bit 4 omits EV_PIPELINESTAT_START, bit 5 omits the initial fence=0 WRITE_DATA, bit 6
	// omits ACQUIRE_MEM (the full-cache invalidation at the start of the IB), bit 7 omits the draw packet
	// itself (state-only timing), bit 8 omits CLEAR_STATE, bit 9 omits CONTEXT_CONTROL, bit 10 omits all
	// state register/SGPR setup and NUM_INSTANCES (fence-only timing), bit 11 leaves the tessellation and geometry rings' registers
	// to whoever submits: they are not part of the pipeline's state and may only change when it is empty.
	uint32_t      event_flags;
} P4gInput;
enum {
	P4G_EV_NO_VGT_FLUSH = 1u << 0,
	P4G_EV_NO_META_FLUSH = 1u << 1,
	P4G_EV_NO_RELEASE_FLUSH = 1u << 2,
	P4G_EV_NO_SQ_EVENT = 1u << 3,
	P4G_EV_NO_PIPESTAT = 1u << 4,
	P4G_EV_NO_FENCE_INIT = 1u << 5,
	P4G_EV_NO_ACQUIRE_MEM = 1u << 6,
	P4G_EV_NO_DRAW = 1u << 7,
	P4G_EV_NO_CLEAR_STATE = 1u << 8,
	P4G_EV_NO_CONTEXT_CONTROL = 1u << 9,
	P4G_EV_NO_STATE = 1u << 10,
	P4G_EV_NO_RINGS = 1u << 11,
};

typedef struct {
	char*  p;
	size_t n, cap;
} P4gText;

typedef struct {
	uint32_t* ib;
	size_t    nib, capib;
	uint8_t   table[P4G_TABLE_FLAT];
	uint32_t  table_bytes; // that the bindings of this draw take (at least 4096)
	uint32_t  draw_at;     // dword of NUM_INSTANCES: what follows up to the draw packet's end is this draw's own
	// Tessellation/geometry outputs needed by the native submitter (also written to OUT.ringdesc in text mode).
	bool      tess;
	uint64_t  tess_offchip_ring_size, tess_factor_ring_size, tess_total_ring_size;
	uint32_t  tess_offchip_param; // VGT_HS_OFFCHIP_PARAM
	bool      geometry;
	uint64_t  gsvs_ring_size;
	uint8_t   ringdesc[4096];
	P4gText   map, lst, report; // report: what ps4gfx.py prints on stdout
} P4gOutput;

// 0 on success; otherwise -1 and err holds the reason (ps4gfx.py's die() text, without "ps4gfx: ").
// out must be zero-initialized or a previous output (the buffers are reused).
int  p4g_build(const P4gInput* in, P4gOutput* out, char* err, size_t errlen);
int  p4g_table_again(const P4gInput* in, P4gOutput* out, char* err, size_t errlen); // the table alone (see ps4gfx.c)
// Batched-draw slot arena (design B): one BO covers all slots; each slot holds per-draw resources with the
// same relative layout (all 64 KB aligned blocks). The IB itself is concatenated in the submitter.
// Where the layer's own buffers lie for the GPU. The game's memory has the same addresses there as in the game, and a game may
// ask for any below 0xFC00000000 (God of War reserves 472 GB from 0x2000000000 on): ours begin at 1 TB, above all of them.
#define P4G_OWN_VA 0x10000000000ull
#define P4G_SLOT_VA_BASE (P4G_OWN_VA + 0x2000000000ull)
// 0x80000, or 0x20000 when no slot holds shader code (they are in the code heap): the areas of neighbours then
// interleave: spare 0x00000, ring descriptors 0x10000, fence 0x11000, table 0x12000 of every 0x20000.
extern uint64_t p4g_slot_stride;
extern bool     p4g_border_on;
extern uint64_t p4g_border_va; // set before the first build
#define P4G_SLOT_STRIDE  p4g_slot_stride
#define P4G_SLOT_VS      0x00010000ull
#define P4G_SLOT_PS      0x00020000ull
#define P4G_SLOT_HS      0x00030000ull
#define P4G_SLOT_TABLE   0x00052000ull
#define P4G_SLOT_RINGDESC 0x00050000ull
#define P4G_SLOT_FENCE   0x00051000ull
#define P4G_SLOT_SPARE   0x00060000ull
#define P4G_FLAT_OF_HS   3
// The spare window: 256 zero bytes (clip planes), then the flat buffers of VS/ES, PS, LS or GS and HS. With the last two in use
// the first one ends where they begin.
#define P4G_FLAT_AT(st)       ((st) == 0 ? 256u : (st) == 1 ? 32768u : (st) == 2 ? 16384u : 24576u)
#define P4G_FLAT_MAX(st, more) ((st) == 0 ? ((more) ? 16128u : 32512u) : (st) == 1 ? 32768u : 8192u)
#define P4G_SLOT_END     0x00070000ull

// Move a draw built with va_slot 0 to SLOT in place (IB and descriptor table). Returns the number of patched
// addresses, or -1 when the IB is not a plain PKT3 stream.
int  p4g_rebase_slot(uint32_t* ib, size_t nib, uint8_t* table, size_t table_bytes, uint32_t slot);
enum { P4G_REB_VS = 1, P4G_REB_PS, P4G_REB_HS, P4G_REB_ADDR, P4G_REB_TABLE };
int p4g_rebase_list(const uint32_t* ib, size_t nib, const uint8_t* table, size_t table_bytes, uint32_t* list, int max);

// ps4_draw --dry's address check on a built IB: packet structure, index range, internal shader/table/fence
// addresses, colour/depth target bases and guest memory coverage. 0: every address checked is valid.
int  p4g_check_ib(const P4gInput* in, const P4gOutput* out, char* err, size_t errlen);
void p4g_free(P4gOutput* out);
// ps4_aco's .txt as P4gOwn (one per shader module, cached). label: the name the error messages call it.
int  p4g_own_parse(const P4gKv* kv, bool is_ps, const char* label, P4gOwn* out, char* err, size_t errlen);
// ps4_aco's .txt for a named stage: "vs", "ps", "es" (4 user SGPRs), "ls_hs" (merged LS+HS) or "geom"
// (merged ES+GS).
int  p4g_own_parse_stage(const P4gKv* kv, const char* stage, const char* label, P4gOwn* out, char* err,
                         size_t errlen);
// ps4gfx.py --compare: how the final register state of `mine` differs from `theirs`, appended to `to`.
void p4g_compare(const uint32_t* mine, size_t nmine, const uint32_t* theirs, size_t ntheirs, const char* other_path,
                 P4gText* to);

#ifdef __cplusplus
}
#endif
