// SPDX-License-Identifier: GPL-2.0-or-later
//
// Shadow mode of the live path: for every draw shadPS4 makes, build what the native path would submit (state,
// shaders, gfx10 IB and descriptor table) and count what it would refuse and why. Nothing is submitted; the
// game still draws through Vulkan. The capture hook in shadPS4 calls this library (libbcps_shadow.so, loaded
// with dlopen); shadow_replay.c calls it on a capture session, to check it against the replay outputs.
//
// Guest memory is read in place (guest address == host address, as in shadPS4): readable() says which
// ranges may be read.

#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BCPS_SHADOW_API __attribute__((visibility("default")))

typedef bool (*BcpsReadable)(void* user, uint64_t addr, uint64_t size);

typedef struct {
	const uint32_t* code;      // the GCN program (shadPS4: the program address, SearchBinaryInfo length)
	uint32_t        code_dwords;
	uint64_t        hash;      // shadPS4's pgm_hash
	uint32_t        user_regs; // SPI_SHADER_PGM_RSRC2.USER_SGPR
	uint32_t        vgprs;     // allocated VGPRs (shadPS4's NumVgprs)
	uint32_t        vgpr_comp_cnt;
	const uint32_t* user_data; // 16 words
	const uint32_t* flat;      // shadPS4's flattened_ud_buf, to check our SRT walk against (NULL: no check)
	uint32_t        nflat;
} BcpsStage;

typedef struct {
	const uint32_t* regs; // Liverpool reg_array
	size_t          nregs;
	bool            indexed;
	uint32_t        index_offset, num_indices, num_instances, initiator;
	uint64_t        index_base;
	uint32_t        index_type, index_size, max_index_size;
	BcpsStage       vs, ps;
	// Tessellation draws (tess=1): LS (vertex fetch), HS (hull) and ES (TES, VS slot); ps holds the PS.
	uint8_t         tess;
	BcpsStage       ls, hs, es;
	// Geometry draws (geometry=1): es is the Export shader (ES), gs the geometry shader, copy the GS copy
	// shader in the VS slot; ps holds the PS.
	uint8_t         geometry;
	BcpsStage       gs, copy;
	// Live hook only (offline replay leaves these zero): persistent native targets keyed by guest address,
	// with shadPS4's CMASK/HTILE clear decisions and raw CB clear words / depth-stencil clear values.
	bool            live_targets;
	// Indirect draw arguments resolved by the live hook: nonzero offsets are refused for now (see bcps_shadow.cpp).
	uint32_t        base_vertex, base_instance;
	uint8_t         indirect;
	uint8_t         depth_only; // 1: no PS stage; use a synthesized null PS (col_format 0)
	uint8_t         colour_active_mask; // live hook: shadPS4 pipeline mrt_mask; offline replay ignores
	uint8_t         depth_active;       // live hook: shadPS4 depth attachment present
	uint8_t         colour_clear[8];
	uint32_t        colour_clear_word0[8], colour_clear_word1[8];
	uint8_t         depth_clear, stencil_clear;
	uint32_t        depth_clear_bits, stencil_clear_value;
	// Live hook only: seed a newly loaded target's linear image from shadPS4's Vulkan image (top-left
	// content). kind: 0 colour, 1 depth/stencil; plane 1 is the stencil plane.
	int             (*target_seed)(void* user, int kind, unsigned mrt, unsigned plane, uint64_t guest_va,
	                               unsigned w, unsigned h, unsigned bpe, uint8_t* out, char* err, size_t errlen);
	void*           target_seed_user;
	uint64_t        indirect_va; // indirect draw whose arguments queued GPU work still writes (bcps_shadow_gpu_pending)
	uint32_t        scene;       // set inside the library: which scene (bcps_hx.inc)
	uint32_t        frame;       // set inside the library: which frame, for the upscaler and BCPS_CAM_LOG
	uint32_t        guest_sync; // live hook: cache flushes, waits and end-of-pipe events the game has sent so far; 0 unknown
	uint32_t        colour_extent[8]; // live hook: width | height << 16 the game notes beside a target's registers; 0 unknown
	// Live hook: the blocks of 16 registers written since this was taken last (and cleared): word 0 bits 0 to 23 0x2C00..,
	// 24 to 27 0xC240..; word 1 0xA000... What a draw packet itself sets (counts, index buffer) is not in it. NULL: unknown.
	uint64_t*       regs_dirty;
} BcpsDraw;

// A compute dispatch as the live hook sees it (shadPS4's CsRegs + Shader::Info).
typedef struct {
	const uint32_t* code;
	uint32_t        code_dwords;
	uint64_t        hash;
	uint32_t        user_regs;
	uint32_t        vgprs;
	uint32_t        lds;
	uint32_t        num_thread[3];
	uint32_t        tgid_enable; // bit 3: TG_SIZE_EN
	uint32_t        dim[3], start[3];
	const uint32_t* user_data; // 16 words
	const uint32_t* flat;      // shadPS4's flattened_ud_buf, to check our SRT walk against
	uint32_t        nflat;
	uint64_t        indirect_va; // dispatch arguments queued GPU work still writes; DIM is a placeholder then
	uint32_t        nwritten;    // guest buffers the dispatch writes
	uint64_t        written[8][2]; // {base, size}
	uint64_t        border_base; // TA_BC_BASE_ADDR as an address: the border colours the game keeps
	uint32_t        guest_sync;  // as in BcpsDraw, of all queues together
	uint32_t        guest_cmd;   // without submissions: one that is not finished cannot be what the CPU waited for before it sent this
} BcpsCompute;

typedef struct {
	bool            ok;       // the native path would submit this dispatch
	const char*     step;     // "cs", "cs-aco", "cs-meta", "cs-build", "cs-native"
	const char*     reason;
	int             compiles;
	int             flat_mismatch;
	const char*     flat_note;
	double          us;
	int             submitted; // native mode: 1 if submitted to the GPU and completed
	double          native_us;
	const char*     native_err;
} BcpsComputeResult;

typedef struct {
	bool            ok;       // the native path would draw this
	const char*     step;     // where it stopped: "state", "args", "vs", "ps", "vs-aco", "ps-aco", "targets", "build"
	const char*     reason;   // why (valid until the next call)
	const uint32_t* ib;       // ok: the gfx10 IB and the descriptor table (valid until the next call)
	size_t          nib;
	const uint8_t*  table;    // 4096 bytes
	const char*     vs_meta;  // the .meta texts ps4gfx read (valid until the next call)
	const char*     ps_meta;
	const char*     ls_meta, *hs_meta, *es_meta; // tessellation: LS, HS and ES texts
	const char*     gs_meta;  // geometry: GS meta text (es_meta is the Export/ES meta)
	int             compiles; // shader compiles this draw needed (0: everything from the cache)
	int             flat_mismatch; // our SRT walk differs from shadPS4's flat buffer (stages, bit 0 VS, 1 PS)
	const char*     flat_note;     // the first difference per stage (valid until the next call)
	double          us;       // time spent here
	int             submitted; // native mode: 1 if this draw was submitted to the GPU and completed
	double          native_us; // native submission+wait time
	const char*     native_err; // native mode and !submitted: why (valid until the next call)
} BcpsResult;

// aco_lib: path of libps4aco.so (NULL: $BCPS_PS4ACO, else the board's Mesa build). log: the statistics file.
BCPS_SHADOW_API int  bcps_shadow_open(const char* aco_lib, const char* log, BcpsReadable readable, void* user,
                                      char* err, size_t errlen);
// The shadow runs on the game's GPU thread, so each frame gets a time budget (BCPS_SHADOW_BUDGET_MS, default 8;
// 0 = none). Once it is spent, the frame's remaining draws are not looked at ("unseen"); the next frame starts
// where this one stopped, so the looked-at window walks through the frame.
// bcps_shadow_want: whether the next draw will be looked at; if not, it is counted as unseen here and the hook
// must not call bcps_shadow_draw/skip for it (saves describing it).
BCPS_SHADOW_API int  bcps_shadow_want(void);
// r->step "unseen": not looked at (budget), "budget": a compile it needs waits for a later frame (deferred).
BCPS_SHADOW_API void bcps_shadow_draw(const BcpsDraw* d, BcpsResult* r);
// One compute dispatch (live hook): compile the shader with the same SRT/recompiler/ACO chain and, in native
// mode, submit it on the compute ring with storage buffer/image writeback.
BCPS_SHADOW_API void bcps_shadow_compute(const BcpsCompute* c, BcpsComputeResult* r);
// A draw the hook could not even describe (a GS, no PS, scratch...): counted as refused at step "hook".
BCPS_SHADOW_API void bcps_shadow_skip(uint64_t vs_hash, uint64_t ps_hash, const char* reason);
// A valid no-op draw (empty indirect draw: zero vertices or instances): accepted and counted as handled, no GPU job.
BCPS_SHADOW_API void bcps_shadow_empty(uint64_t vs_hash, uint64_t ps_hash, const char* reason);
// The end of a frame (a flip): one line of counts to the log; every `summary_every` frames the refusal table.
BCPS_SHADOW_API void bcps_shadow_frame(void);
// The guest CPU is about to be told that GPU work finished (shadPS4 Rasterizer::OnFence).
BCPS_SHADOW_API void bcps_shadow_fence(void);
// Labels of the command stream, for the two-thread mode. An end-of-pipe label tells the guest CPU that it may reuse
// memory earlier work reads. kind: 0 EOS, 1 EOP, 2 EOP with an interrupt, 3 RELEASE_MEM. BYTES 4 or 8, or 0 when the
// caller has to write it itself. Returns 1 when WRITE will be called later, from another thread; 0: write it now.
BCPS_SHADOW_API int bcps_shadow_label(int kind, uint64_t addr, uint64_t data, uint32_t bytes,
                                      void (*write)(uint64_t addr, uint64_t data, uint32_t bytes));
// WAIT_REG_MEM on memory (func as in the packet): 1 when a queued label will satisfy it.
BCPS_SHADOW_API void bcps_shadow_queue(int queue);
BCPS_SHADOW_API int bcps_shadow_label_wait(uint64_t addr, uint32_t ref, uint32_t mask, uint32_t func);
BCPS_SHADOW_API void bcps_shadow_wrote(uint64_t addr, uint64_t size, int who); // somebody else than the layer wrote there (WHO: 91001 .., see env.md)
BCPS_SHADOW_API int bcps_shadow_writers(uint64_t addr, char* out, size_t size); // for the crash report: who wrote last around ADDR (BCPS_NATIVE_WRITERS=1)
BCPS_SHADOW_API void bcps_shadow_tell(char* out, size_t size); // for the crash report: how far the queue and the GPU are
// WRITE_DATA is about to write guest memory.
// 1: queued GPU work that has not finished yet writes [addr, addr + bytes); the CPU still sees older bytes.
BCPS_SHADOW_API int bcps_shadow_gpu_pending(uint64_t addr, uint32_t bytes);
// WRITE_DATA: 1 if the bytes go to guest memory in order with the queued work, 0 if the caller writes them (after
// bcps_shadow_before_write).
// Everything queued so far, as a token for bcps_shadow_native_display_wait; 0: nothing to wait for. cpu_only: the GPU may
// still be at work, only the CPU side has read what it needs.
BCPS_SHADOW_API uint32_t bcps_shadow_native_display_fence(int cpu_only);
// The command thread is about to write over guest memory that queued draws may still read (constant engine dumps).
BCPS_SHADOW_API void bcps_shadow_over(uint64_t addr, uint32_t bytes);
// BCPS_NATIVE_TABCHECK=1, at the end of a frame: do its tables stay as they are until the GPU has finished it?
BCPS_SHADOW_API int bcps_shadow_query(uint64_t dst, uint64_t value, uint32_t n); // see bcps_shadow.cpp
BCPS_SHADOW_API void bcps_shadow_table_check(void);
BCPS_SHADOW_API void bcps_shadow_before_read(uint64_t addr, uint32_t bytes); // the command processor reads a condition: what is queued for it is written first
BCPS_SHADOW_API int  bcps_shadow_write_data(uint64_t addr, const void* data, uint32_t bytes);
BCPS_SHADOW_API void bcps_shadow_before_write(uint64_t addr, uint32_t bytes);
// Native mode (BCPS_NATIVE=1): save the last submitted draw's targets as PREFIX.colourN.raw / PREFIX.depth.raw
// (and PREFIX.target.raw for a linear target). Only valid until the next draw; offline comparison/testing.
BCPS_SHADOW_API int bcps_shadow_native_save(const char* prefix, char* err, size_t errlen);
// Live sample-frame comparison: save the persistent native target for a PS4 guest address. kind: 0 colour,
// 1 depth, 2 linear MRT0. Fills the target geometry from the native target map.
BCPS_SHADOW_API int bcps_shadow_native_save_guest(uint64_t guest_va, int kind, const char* path, uint64_t* size,
                                                  uint32_t* width, uint32_t* height, uint32_t* bpe, char* err,
                                                  size_t errlen);
// Copy a persistent native target directly to linear memory (no files). kind 0 colour, 1 depth, 2 linear.
// out == NULL: query geometry only; otherwise out_size must cover width * height * bpe.
BCPS_SHADOW_API int bcps_shadow_native_read_linear(uint64_t guest_va, int kind, void* out, size_t out_size,
                                                   uint32_t* width, uint32_t* height, uint32_t* bpe, char* err,
                                                   size_t errlen);
// D2 display: identify a live native target BO and optionally export its dma-buf fd (NULL fd: metadata only).
// Returns target uid/geometry/layout/size; caller owns fd. 0 or -1 with err.
BCPS_SHADOW_API int bcps_shadow_native_export_target(uint64_t guest_va, int kind, int* fd, uint64_t* uid,
                                                     uint32_t* width, uint32_t* height, uint32_t* bpe,
                                                     uint32_t* sw_mode, uint64_t* bo_size,
                                                     uint64_t* content_size, char* err, size_t errlen);
// Before the one above and the one below: what the game says about the display buffer (PITCH in pixels), so that a picture can be made of one that
// was not drawn but written by a dispatch, a copy or the processor. Cheap when nothing changed.
BCPS_SHADOW_API void bcps_shadow_native_display_info(uint64_t guest_va, uint32_t pitch, uint32_t height, uint32_t bpe, int tiled);
// The same target as at the last successful export of GUEST_VA, without waiting (BCPS_NATIVE_ASYNC_FRAME=1). The picture
// is complete once bcps_shadow_native_display_wait(token) returns (any thread). -1: use bcps_shadow_native_export_target.
BCPS_SHADOW_API int bcps_shadow_native_display(uint64_t guest_va, uint64_t* uid, uint32_t* width, uint32_t* height,
                                               uint32_t* bpe, uint32_t* sw_mode, uint64_t* bo_size,
                                               uint64_t* content_size, uint32_t* token);
BCPS_SHADOW_API void bcps_shadow_native_display_wait(uint32_t token);
// The screen is reading the picture UID and the game is told it may go on: whatever uses that picture waits until HOLD(0). -1: it
// cannot be held (any thread).
BCPS_SHADOW_API int bcps_shadow_native_hold(uint64_t uid);
// GEN counts changes of the guest memory map; the library then reads /proc/self/maps again only after one.
BCPS_SHADOW_API void bcps_shadow_set_maps_gen(const uint64_t* gen);
// Where those changes were: change number N (from 0 on, GEN is N + 1 after it) at place N % BCPS_MAP_LOG. Without it, or when more came than
// it holds, everything known of the map is asked for again.
#ifndef BCPS_MAP_LOG
#define BCPS_MAP_LOG 8192
typedef struct { struct { uint64_t lo, hi; } at[BCPS_MAP_LOG]; } BcpsMapLog;
#endif
BCPS_SHADOW_API void bcps_shadow_set_maps_log(const BcpsMapLog* log);
// Vulkan on only: FN serves requests of other threads while the command thread waits for the native one.
BCPS_SHADOW_API void bcps_shadow_set_pump(void (*fn)(void));
// CP DMA on the native side: fill a word range or copy bytes between guest memory and/or GDS. 0 or -1.
BCPS_SHADOW_API int bcps_shadow_native_cp_fill(uint64_t dst, uint32_t num_bytes, uint32_t value, bool is_gds,
                                               char* err, size_t errlen);
BCPS_SHADOW_API int bcps_shadow_native_cp_copy(uint64_t dst, uint64_t src, uint32_t num_bytes, bool dst_gds,
                                               bool src_gds, char* err, size_t errlen);
BCPS_SHADOW_API int bcps_shadow_native_cp_copy_rows(uint64_t dst_base, uint64_t src_base, uint64_t ctl_base,
                                                       uint32_t dim_x, uint32_t stride, char* err, size_t errlen);
// For a temporal upscaler (../helix); as in bcps_native.h, FRAME is a BcpsHxFrame. TOKEN: of bcps_shadow_native_display.
BCPS_SHADOW_API void bcps_shadow_helix_mode(int mode, uint32_t out_w);
BCPS_SHADOW_API int  bcps_shadow_helix_frame(uint32_t token, void* frame, uint32_t bytes);
BCPS_SHADOW_API int  bcps_shadow_helix_buffer(int* fd, uint64_t* size);
BCPS_SHADOW_API void bcps_shadow_close(void);

#ifdef __cplusplus
}
#endif
