// SPDX-License-Identifier: GPL-2.0-or-later
//
// The draw's state for ps4gfx, straight from the PS4 register array: game/draw_replay.py's write_state
// (regs.bin -> OUT.ps4) in C, the same lines byte for byte. The live path calls it with shadPS4's
// Liverpool reg_array; the CLI (ps4state_cli.c) with a capture's regs.bin and draw.txt.

#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ps4gfx.h"

#ifdef __cplusplus
extern "C" {
#endif
// The draw packet: draw.txt's "draw" and "index" lines.
// Dual-source blending: a factor of target 0 is the PS's second colour (SRC1_COLOR, INV_SRC1_COLOR, SRC1_ALPHA, INV_SRC1_ALPHA,
// the same numbers on gfx7 and gfx10). The PS exports it as MRT1, in the format of MRT0; no other target is drawn to.
static inline int p4g_dual_source(uint32_t blend0) {
	const uint32_t f[4] = {blend0 & 31, blend0 >> 8 & 31, blend0 >> 16 & 31, blend0 >> 24 & 31};
	if (!(blend0 >> 30 & 1)) return 0;
	for (int i = 0; i < (blend0 >> 29 & 1 ? 4 : 2); i++)
		if (f[i] >= 15 && f[i] <= 18) return 1;
	return 0;
}
static inline uint32_t p4g_dual_word(uint32_t w) { return (w & 0xf) * 0x11; } // four bits a target: MRT1's are MRT0's, no others

typedef struct {
	bool     indexed;
	uint32_t index_offset, num_indices, num_instances, initiator;
	uint64_t index_base;                         // indexed only
	uint32_t index_type, index_size, max_index_size; // indexed only
} P4gDraw;

// regs: the PS4 register array (Liverpool reg_array; word i is byte offset 4 * i), nregs words.
// header: the text after "# " on the first line (draw_replay writes "<ddir>: PS4 (gfx7) registers ...").
// outname: the name the report uses for the file ("<out>.ps4"). readable may be NULL (no index check).
// state gets the .ps4 text; report (may be NULL) what draw_replay prints: the register count, "left out" lines.
// 0 on success; -1 with err set to draw_replay's die() text (without "draw_replay: ").
int p4g_state(const uint32_t* regs, size_t nregs, const P4gDraw* draw, const char* header, const char* outname,
              P4gReadable readable, void* user, P4gText* state, P4gText* report, char* err, size_t errlen);

// The same state as p4g_state, in a structure (no text): the registers it selects, in the same order, and
// the draw lines. Same checks and the same error text.
int p4g_state_struct(const uint32_t* regs, size_t nregs, const P4gDraw* draw, P4gReadable readable, void* user,
                     P4gState* out, char* err, size_t errlen);

// A "KEY TOKEN..." text as ps4gfx reads it ('#' starts a comment, empty lines dropped). The tokens point
// into `text`, which is changed in place and must outlive kv. p4g_kv_free frees only the arrays.
void p4g_kv_parse(char* text, P4gKv* kv);
void p4g_kv_free(P4gKv* kv);

// What draw_replay's compile_stages takes from the registers for ps4_shc and ps4_aco, after its checks
// (user clip planes, clipping off, near/far clipping that differ, depth clipping without the clamp).
typedef struct {
	uint32_t vs_out_cntl, step_rate[2];                        // VS: PA_CL_VS_OUT_CNTL, VGT_INSTANCE_STEP_RATE_0/1
	uint32_t ps_input_ena, ps_input_addr, interp, ps_input_cntl[32]; // PS: SPI_PS_INPUT_*, NUM_INTERP, CNTL_0..
	uint32_t cb_info[8], col_format;                           // CB_COLORi_INFO, SPI_SHADER_COL_FORMAT
	uint32_t live_colours;                                     // one bit a target with a mask and a format
	uint32_t aco_col_format;                                   // ps4_aco's: 0 without a colour target
	uint32_t z_export_format, mrtz_mask;                       // SPI_SHADER_Z_FORMAT.Z_EXPORT_FORMAT, DB_SHADER_CONTROL enables (MRTZ)
	uint32_t front_face_all_bits;                              // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS: PS front face VGPR is 1/0 not 1.0/-1.0
	// Shader::RuntimeInfo fields from the live registers (shadPS4 PipelineCache::BuildRuntimeInfo):
	// FLOAT_MODE bits 0..7 (round32, round64, denorm32, denorm64) and DX10_CLAMP in bit 8, per stage.
	uint32_t vs_fp_modes, ps_fp_modes;
	// Geometry pipelines: Export (ES slot), Geometry (GS slot) and the copy shader in the VS slot.
	uint32_t es_fp_modes, gs_fp_modes;
	// Geometry pipeline VGT registers (raw gfx7 values; geometry StageProgram reads them).
	uint32_t gs_in_itemsize, gs_out_itemsize, gs_output_vertices, gs_in_primitive, gs_out_primitive;
	uint32_t gs_instance_cnt, gs_mode;
	uint32_t depth_before_shader;                              // DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER
	uint32_t num_samples;                                      // PS sample coverage (PA_SC_AA_CONFIG) or 1
	// Tessellation: merged LS+HS patch layout, VGT_TF_PARAM fields and the HS/LS float modes.
	uint32_t hs_input_cp, hs_output_cp, oc_lds;
	uint32_t tess_type, tess_topology, tess_partitioning;
	uint32_t ls_fp_modes, hs_fp_modes;
} P4gStageArgs;
int p4g_stage_args(const uint32_t* regs, size_t nregs, P4gStageArgs* out, char* err, size_t errlen);

// The targets draw_replay's native step gives ps4gfx: the depth surface and the colour targets laid out by
// addrlib (layout: ps4_dsurf's "layout"; kind 0 depth, 1 colour, 2 depth+stencil), or the linear target.
// P4gTargets itself is in ps4gfx.h (p4g_build takes it as its structured target input).
// KIND: 0 depth, 1 colour, 2 depth and stencil; from bit 8 on the logarithm of the samples per pixel.
typedef int (*P4gLayoutFn)(void* user, int kind, unsigned w, unsigned h, unsigned bpe, unsigned* sw_mode,
                           uint64_t* size, uint64_t* stencil_offset, unsigned* stencil_sw_mode, char* err,
                           size_t errlen);
int p4g_targets(const uint32_t* regs, size_t nregs, P4gLayoutFn layout, void* user, P4gTargets* out, char* err,
                size_t errlen);
// EXT: width | height << 16 of each colour target as the game's library notes them beside the registers; 0 unknown.
int p4g_targets_ext(const uint32_t* regs, size_t nregs, const uint32_t ext[8], P4gLayoutFn layout, void* user, P4gTargets* out,
                    char* err, size_t errlen);

#ifdef __cplusplus
}
#endif
