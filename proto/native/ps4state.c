// SPDX-License-Identifier: GPL-2.0-or-later
//
// p4g_state (see ps4state.h): draw_replay.py's write_state in C. Which registers go to the state depends
// only on their names, so that part is worked out once (a table of the gfx7 registers in the Python's order,
// each with what the name says); per draw only the values are looked at.
//   - The Python walks its register dict (one entry per name, the offset and fields of the last mapping
//     with that name, in the order the names first appear) sorted by offset, stably. The table here is the same.
//   - Python's {:#x} is "0x%x" here (0 is "0x0"), {:#010x} "0x%08x", {:40s} "%-40s".

#define _GNU_SOURCE
#include "ps4state.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <regex.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p4g_internal.h"

// draw_replay.py's SKIP: the name and why it stays out.
static const struct {
	const char* name;
	const char* why;
} kSkip[] = {
	{"PA_SC_RASTER_CONFIG", "the PS4's render-backend layout; gfx10 has its own (golden state)"},
	{"PA_SC_RASTER_CONFIG_1", "the PS4's render-backend layout"},
	{"VGT_MAX_VTX_INDX", "gfx10: GE_MAX_VTX_INDX (ps4gfx's GFX10_INIT)"},
	{"VGT_MIN_VTX_INDX", "gfx10: GE_MIN_VTX_INDX"},
	{"VGT_INDX_OFFSET", "gfx10: GE_INDX_OFFSET"},
	{"IA_MULTI_VGT_PARAM", "gfx10: GE_CNTL (ps4gfx)"},
	{"VGT_DRAW_INITIATOR", "written by the draw packet"},
	{"VGT_GS_PER_ES", "no GS"},
	{"VGT_ES_PER_GS", "no GS"},
	{"VGT_GS_PER_VS", "no GS"},
	{"VGT_OUT_DEALLOC_CNTL", "gfx10 has no such register (legacy VGT deallocation distance)"},
	{"VGT_DMA_BASE", "the index buffer: the draw line"},
	{"VGT_DMA_BASE_HI", "the index buffer: the draw line"},
	{"VGT_DMA_MAX_SIZE", "the index buffer: the draw line"},
	{"VGT_DMA_SIZE", "the index buffer: the draw line"},
	{"VGT_DMA_INDEX_TYPE", "the index buffer: the draw line"},
	{"VGT_DMA_NUM_INSTANCES", "num_instances line"},
};

#define SKIP_RE                                                                                                  \
	"^(VGT_GS_|VGT_ES_|VGT_HS_|VGT_LS_|VGT_TF_|VGT_STRMOUT_|SPI_SHADER_PGM_RSRC3_(GS|ES|HS|LS)|"                \
	"PA_SC_VPORT_ZM(IN|AX)_([1-9]|1[0-5])$|PA_SC_VPORT_SCISSOR_([1-9]|1[0-5])_)"
#define SH_RE      "^SPI_SHADER_(PGM_(LO|HI|RSRC1|RSRC2)_(VS|PS|ES|GS)|PGM_RSRC2_ES_GS|USER_DATA_(VS|PS|ES|GS)_[0-9]+)$"
#define CB_RE      "^CB_COLOR([0-9])_([A-Za-z0-9_]+)$"
#define PSIN_RE    "^SPI_PS_INPUT_CNTL_([0-9]+)$"

static const char* const kAlwaysFixed[] = {
	"PA_CL_VPORT_XSCALE", "PA_CL_VPORT_XOFFSET", "PA_CL_VPORT_YSCALE", "PA_CL_VPORT_YOFFSET", "PA_CL_VPORT_ZSCALE",
	"PA_CL_VPORT_ZOFFSET", "PA_SC_VPORT_ZMIN_0", "PA_SC_VPORT_ZMAX_0", "DB_Z_INFO", "DB_STENCIL_INFO",
	"DB_RENDER_CONTROL", "DB_DEPTH_CONTROL", "CB_COLOR_CONTROL", "PA_SU_SC_MODE_CNTL", "PA_CL_CLIP_CNTL",
	"PA_CL_VS_OUT_CNTL", "PA_CL_VTE_CNTL", "SPI_VS_OUT_CONFIG", "SPI_PS_IN_CONTROL", "SPI_SHADER_POS_FORMAT",
	"VGT_SHADER_STAGES_EN", "VGT_GS_MODE", "PA_SC_MODE_CNTL_0", "CB_TARGET_MASK", "CB_SHADER_MASK",
	"DB_RENDER_OVERRIDE", "DB_RENDER_OVERRIDE2", "DB_DEPTH_CLEAR", "PA_SU_POLY_OFFSET_CLAMP",
	"PA_SU_POLY_OFFSET_FRONT_SCALE", "PA_SU_POLY_OFFSET_FRONT_OFFSET", "PA_SU_POLY_OFFSET_BACK_SCALE",
	"PA_SU_POLY_OFFSET_BACK_OFFSET", "PA_SU_POLY_OFFSET_DB_FMT_CNTL",
};
static const char* const kCbKeep[] = {"BASE", "PITCH", "SLICE", "VIEW", "INFO", "ATTRIB", "CMASK", "CMASK_SLICE",
                                      "FMASK", "FMASK_SLICE"};
static const char* const kCbAlways[] = {"BASE", "PITCH", "SLICE", "VIEW", "INFO", "ATTRIB"};

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

// What a register's name says, for write_state's loop.
typedef struct {
	const RdbReg* r;
	uint32_t      off;
	bool          ctx, sh;
	int           cb;       // CB_COLORn_*: n, else -1
	bool          cb_keep;  // the suffix is in CB_KEEP
	bool          cb_info;  // the suffix is INFO
	const char*   skip_why; // in SKIP / SKIP_RE: why; else NULL
	bool          always;
	int           ps_input; // SPI_PS_INPUT_CNTL_n: n, else -1
	bool          db_depth_clear;
	bool          tess_only; // skipped unless the draw is tessellation (VGT_LS_HS_CONFIG, VGT_TF_PARAM)
	bool          geom_only; // skipped unless the draw has a geometry shunt (ES/GS and VGT_GS_* geometry state)
	bool          vp_only;   // skipped unless the vertex stage picks a viewport (PA_SC_VPORT_SCISSOR_1.., PA_SC_VPORT_ZMIN_1..)
	bool          raw_vgt_geom; // raw VGT_GSVS_*/VGT_ESGS_* passthrough only for non-tess/non-geometry (old baseline)
} Entry;

// Compact candidate for p4g_state_struct (the same order as the text loop's static filters): 8 bytes
// fits the whole candidate list in L1, where the Entry struct was 48 bytes.
enum { CF_CB_KEEP = 1, CF_CB_INFO = 2, CF_CTX = 4, CF_ALWAYS = 8, CF_DB_CLEAR = 16, CF_TESS = 32, CF_GEOM = 64,
       CF_RAW_VGT = 128, CF_VP = 256 };
enum { ACT_CTX_ZERO, ACT_EMIT, ACT_PS, ACT_CB, ACT_DB };
typedef struct {
	uint16_t word;     // register offset / 4
	uint16_t idx;      // index in db->regs
	uint16_t flags;
	int8_t   cb;       // CB_COLORn_*: n, else -1
	int8_t   ps_input; // SPI_PS_INPUT_CNTL_n: n, else -1
	uint8_t  act;      // the usual path for this candidate
} Cand;

static Entry*         g_entries;
static size_t         g_nentries;
static Cand*          g_cand; // p4g_state_struct's candidates: the static filters of the text loop
static size_t         g_ncand;
static uint16_t       g_maxword;
static bool           g_unique_off;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

// Direct field/register refs for the registers read on every draw: resolved once (finding a register by
// name is a hash lookup and a field a walk over the register's fields; together they were ~10 us per draw).
typedef struct {
	uint32_t word, shift, width;
	bool     ok;
} FRef;
typedef struct {
	uint32_t word;
	bool     ok;
} RRef;
static FRef          g_cb_info_fmt[8], g_cb_info_nt[8], g_cb_pitch_tile[8], g_cb_slice_tile[8];
static FRef          g_cb_view_s0[8], g_cb_view_s1[8], g_cb_attrib_tile[8], g_cb_info_linear[8];
static RRef          g_cb_base[8], g_db_z_read_base, g_db_stencil_read_base, g_db_z_info, g_db_stencil_info, g_db_htile_base, g_db_htile_surface;
static FRef          g_db_z_fmt, g_db_s_fmt, g_db_size_pitch, g_db_size_height, g_db_z_tile, g_db_s_tile;
static FRef          g_db_slice_tmax, g_db_view_s0, g_db_view_s1, g_db_view_zro, g_db_view_sro;
static FRef          g_vgt_gs_mode, g_cb_color_mode, g_db_bounds_en, g_spi_num_interp;
static FRef          g_db_render_clamp, g_pa_clip_disable, g_pa_clip_znear, g_pa_clip_zfar, g_cb0_attrib_tile;
static FRef          g_ps_zfmt, g_dbsc_zexp, g_dbsc_stest, g_dbsc_sop, g_dbsc_mask, g_dbsc_cov, g_baryc_ffbits;
static FRef          g_vs_float_mode, g_vs_dx10, g_ps_float_mode, g_ps_dx10, g_dbsc_depth_before;
static FRef          g_es_float_mode, g_es_dx10, g_gs_float_mode, g_gs_dx10;
static FRef          g_ps_ena_sample, g_ps_addr_sample, g_aa_msaa, g_aa_on, g_db_z_samples, g_cb_frags[8];
static FRef          g_vgt_ls_en, g_vgt_hs_en, g_vgt_es_en, g_vgt_gs_en, g_vgt_vs_en, g_vgt_prim_type;
static FRef          g_hs_in_cp, g_hs_out_cp, g_hs_oc_lds, g_tf_type, g_tf_topo, g_tf_part;
static FRef          g_hs_float_mode, g_hs_dx10, g_ls_float_mode, g_ls_dx10;
static RRef          g_vgt_stages, g_cb_target_mask, g_db_depth_clear, g_db_stencil_clear, g_vgt_prim, g_db_bounds_min, g_db_bounds_max;
static RRef          g_pa_cl_clip, g_pa_cl_vs_out, g_step_rate0, g_step_rate1, g_ps_input_ena, g_ps_input_addr;
static RRef          g_cb_blend0, g_col_format, g_gs_in_itemsize_reg, g_gs_out_itemsize_reg, g_gs_max_vert_out_reg;
static RRef          g_gs_out_prim_reg, g_gs_instance_reg, g_gs_mode_reg;
static const RdbReg* g_cb_info_reg[8], *g_ps_cntl[32], *g_vgt_prim_reg;

static bool In(const char* const* l, size_t n, const char* s) {
	for (size_t i = 0; i < n; i++)
		if (!strcmp(l[i], s)) return true;
	return false;
}

static bool IsRawVgtGeometryName(const char* name) {
	if (!strcmp(name, "VGT_GSVS_RING_OFFSET_1") || !strcmp(name, "VGT_GSVS_RING_OFFSET_2") ||
	    !strcmp(name, "VGT_GSVS_RING_OFFSET_3") || !strcmp(name, "VGT_GSVS_RING_ITEMSIZE") ||
	    !strcmp(name, "VGT_ESGS_RING_ITEMSIZE") || !strcmp(name, "VGT_ESGS_RING_SIZE") ||
	    !strcmp(name, "VGT_GSVS_RING_SIZE"))
		return true;
	return false;
}

static bool IsGeomOnlyName(const char* name) {
	if (!strncmp(name, "SPI_SHADER_PGM_", 15)) {
		if (!strcmp(name, "SPI_SHADER_PGM_RSRC2_ES_GS")) return true;
		const size_t n = strlen(name);
		if (n >= 3 && (!strcmp(name + n - 3, "_ES") || !strcmp(name + n - 3, "_GS"))) return true;
	}
	if (!strncmp(name, "SPI_SHADER_USER_DATA_", 21)) {
		if (!strncmp(name + 21, "ES_", 3) || !strncmp(name + 21, "GS_", 3)) return true;
	}
	if (!strcmp(name, "VGT_GS_MODE") || !strcmp(name, "VGT_GS_ONCHIP_CNTL") ||
	    !strcmp(name, "VGT_GSVS_RING_OFFSET_1") || !strcmp(name, "VGT_GSVS_RING_OFFSET_2") ||
	    !strcmp(name, "VGT_GSVS_RING_OFFSET_3") || !strcmp(name, "VGT_GS_OUT_PRIM_TYPE") ||
	    !strcmp(name, "VGT_ESGS_RING_ITEMSIZE") || !strcmp(name, "VGT_GSVS_RING_ITEMSIZE") ||
	    !strcmp(name, "VGT_GS_MAX_VERT_OUT") || !strcmp(name, "VGT_GS_VERT_ITEMSIZE") ||
	    !strcmp(name, "VGT_GS_VERT_ITEMSIZE_1") || !strcmp(name, "VGT_GS_VERT_ITEMSIZE_2") ||
	    !strcmp(name, "VGT_GS_VERT_ITEMSIZE_3") || !strcmp(name, "VGT_GS_INSTANCE_CNT") ||
	    !strcmp(name, "VGT_ESGS_RING_SIZE") || !strcmp(name, "VGT_GSVS_RING_SIZE"))
		return true;
	return false;
}

static FRef RefField(const char* reg, const char* field) {
	const Rdb*      db = p4g_rdb_gfx7();
	const RdbReg*   r  = RdbFind(db, reg);
	const RdbField* f  = RdbField_(db, r, field);
	FRef            o  = {0, 0, 0, false};
	if (r && f) {
		o.word  = r->off / 4;
		o.shift = f->lo;
		o.width = f->hi - f->lo + 1u;
		o.ok    = true;
	}
	return o;
}

static RRef RefReg(const char* reg) {
	const Rdb*    db = p4g_rdb_gfx7();
	const RdbReg* r  = RdbFind(db, reg);
	RRef          o  = {0, false};
	if (r) {
		o.word = r->off / 4;
		o.ok   = true;
	}
	return o;
}

static void Init(void) {
	const Rdb* db = p4g_rdb_gfx7();
	regex_t    skip_re, sh_re, cb_re, psin_re;
	if (regcomp(&skip_re, SKIP_RE, REG_EXTENDED) || regcomp(&sh_re, SH_RE, REG_EXTENDED) ||
	    regcomp(&cb_re, CB_RE, REG_EXTENDED) || regcomp(&psin_re, PSIN_RE, REG_EXTENDED))
		abort();
	// The dict's keys: names in the order they first appear; each with its last mapping (RdbFind).
	struct Key {
		const RdbReg* r;
		size_t        order;
	}* keys = calloc(db->nregs, sizeof(*keys));
	Entry* e = calloc(db->nregs, sizeof(Entry));
	if (!keys || !e) abort();
	size_t n = 0;
	for (uint32_t i = 0; i < db->nregs; i++) {
		const char* name = db->regs[i].name;
		bool        dup  = false;
		for (uint32_t j = 0; j < i && !dup; j++) dup = !strcmp(db->regs[j].name, name);
		if (dup) continue;
		keys[n].r     = RdbFind(db, name);
		keys[n].order = n;
		n++;
	}
	// Stable sort by offset: insertion sort on (offset, order) keeps the dict order among equal offsets.
	for (size_t i = 1; i < n; i++) {
		struct Key k = keys[i];
		size_t     j = i;
		while (j > 0 && keys[j - 1].r->off > k.r->off) {
			keys[j] = keys[j - 1];
			j--;
		}
		keys[j] = k;
	}
	for (size_t i = 0; i < n; i++) {
		const char* name = keys[i].r->name;
		Entry*      x    = &e[i];
		x->r             = keys[i].r;
		x->off           = keys[i].r->off;
		x->ctx           = x->off >= 0x28000 && x->off < 0x29000;
		x->sh            = regexec(&sh_re, name, 0, NULL, 0) == 0;
		x->cb            = -1;
		x->ps_input      = -1;
		regmatch_t m[3];
		if (regexec(&cb_re, name, 3, m, 0) == 0) {
			x->cb              = name[m[1].rm_so] - '0';
			const char* suffix = name + m[2].rm_so;
			x->cb_keep         = In(kCbKeep, COUNT(kCbKeep), suffix);
			x->cb_info         = !strcmp(suffix, "INFO");
		}
		for (size_t k = 0; k < COUNT(kSkip); k++)
			if (!strcmp(kSkip[k].name, name)) x->skip_why = kSkip[k].why;
		if (!x->skip_why && regexec(&skip_re, name, 0, NULL, 0) == 0) x->skip_why = "stage or viewport not used";
		x->tess_only = !strcmp(name, "VGT_LS_HS_CONFIG") || !strcmp(name, "VGT_TF_PARAM");
		x->geom_only = IsGeomOnlyName(name) && !IsRawVgtGeometryName(name);
		x->vp_only = !strncmp(name, "PA_SC_VPORT_", 12) && x->skip_why;
		x->raw_vgt_geom = IsRawVgtGeometryName(name);
		x->always = In(kAlwaysFixed, COUNT(kAlwaysFixed), name);
		if (!strncmp(name, "CB_BLEND", 8) && name[8] >= '0' && name[8] <= '7' && !strcmp(name + 9, "_CONTROL"))
			x->always = true;
		if (x->cb >= 0 && x->cb < 8 && In(kCbAlways, COUNT(kCbAlways), name + 10)) x->always = true;
		if (regexec(&psin_re, name, 2, m, 0) == 0) x->ps_input = atoi(name + m[1].rm_so);
		x->db_depth_clear = !strcmp(name, "DB_DEPTH_CLEAR");
	}
	free(keys);
	regfree(&skip_re), regfree(&sh_re), regfree(&cb_re), regfree(&psin_re);
	g_entries  = e;
	g_nentries = n;
	char nb[40];
	for (int i = 0; i < 8; i++) {
		snprintf(nb, sizeof(nb), "CB_COLOR%d_INFO", i);
		g_cb_info_reg[i] = RdbFind(db, nb);
		g_cb_info_fmt[i] = RefField(nb, "FORMAT");
		g_cb_info_nt[i]  = RefField(nb, "NUMBER_TYPE");
		g_cb_info_linear[i] = RefField(nb, "LINEAR_GENERAL");
		snprintf(nb, sizeof(nb), "CB_COLOR%d_ATTRIB", i);
		g_cb_attrib_tile[i] = RefField(nb, "TILE_MODE_INDEX");
		snprintf(nb, sizeof(nb), "CB_COLOR%d_PITCH", i);
		g_cb_pitch_tile[i] = RefField(nb, "TILE_MAX");
		snprintf(nb, sizeof(nb), "CB_COLOR%d_SLICE", i);
		g_cb_slice_tile[i] = RefField(nb, "TILE_MAX");
		snprintf(nb, sizeof(nb), "CB_COLOR%d_VIEW", i);
		g_cb_view_s0[i] = RefField(nb, "SLICE_START");
		g_cb_view_s1[i] = RefField(nb, "SLICE_MAX");
	}
	for (int i = 0; i < 32; i++) {
		snprintf(nb, sizeof(nb), "SPI_PS_INPUT_CNTL_%d", i);
		g_ps_cntl[i] = RdbFind(db, nb);
	}
	for (int i = 0; i < 8; i++) {
		snprintf(nb, sizeof(nb), "CB_COLOR%d_BASE", i);
		g_cb_base[i] = RefReg(nb);
	}
	g_db_z_read_base       = RefReg("DB_Z_READ_BASE");
	g_db_z_info            = RefReg("DB_Z_INFO");
	g_db_stencil_info      = RefReg("DB_STENCIL_INFO");
	g_db_htile_base        = RefReg("DB_HTILE_DATA_BASE");
	g_db_htile_surface     = RefReg("DB_HTILE_SURFACE");
	g_db_stencil_read_base = RefReg("DB_STENCIL_READ_BASE");
	g_db_z_fmt       = RefField("DB_Z_INFO", "FORMAT");
	g_db_z_tile      = RefField("DB_Z_INFO", "TILE_MODE_INDEX");
	g_db_s_fmt       = RefField("DB_STENCIL_INFO", "FORMAT");
	g_db_s_tile      = RefField("DB_STENCIL_INFO", "TILE_MODE_INDEX");
	g_db_size_pitch  = RefField("DB_DEPTH_SIZE", "PITCH_TILE_MAX");
	g_db_size_height = RefField("DB_DEPTH_SIZE", "HEIGHT_TILE_MAX");
	g_db_slice_tmax  = RefField("DB_DEPTH_SLICE", "SLICE_TILE_MAX");
	g_db_view_s0     = RefField("DB_DEPTH_VIEW", "SLICE_START");
	g_db_view_s1     = RefField("DB_DEPTH_VIEW", "SLICE_MAX");
	g_db_view_zro    = RefField("DB_DEPTH_VIEW", "Z_READ_ONLY");
	g_db_view_sro    = RefField("DB_DEPTH_VIEW", "STENCIL_READ_ONLY");
	g_vgt_gs_mode    = RefField("VGT_GS_MODE", "MODE");
	g_cb_color_mode  = RefField("CB_COLOR_CONTROL", "MODE");
	g_db_bounds_en   = RefField("DB_DEPTH_CONTROL", "DEPTH_BOUNDS_ENABLE");
	g_spi_num_interp = RefField("SPI_PS_IN_CONTROL", "NUM_INTERP");
	g_db_render_clamp = RefField("DB_RENDER_OVERRIDE", "DISABLE_VIEWPORT_CLAMP");
	g_pa_clip_disable = RefField("PA_CL_CLIP_CNTL", "CLIP_DISABLE");
	g_pa_clip_znear   = RefField("PA_CL_CLIP_CNTL", "ZCLIP_NEAR_DISABLE");
	g_pa_clip_zfar    = RefField("PA_CL_CLIP_CNTL", "ZCLIP_FAR_DISABLE");
	g_cb0_attrib_tile = RefField("CB_COLOR0_ATTRIB", "TILE_MODE_INDEX");
	g_vgt_stages      = RefReg("VGT_SHADER_STAGES_EN");
	g_cb_target_mask  = RefReg("CB_TARGET_MASK");
	g_db_depth_clear  = RefReg("DB_DEPTH_CLEAR");
	g_db_stencil_clear = RefReg("DB_STENCIL_CLEAR");
	g_db_bounds_min   = RefReg("DB_DEPTH_BOUNDS_MIN");
	g_db_bounds_max   = RefReg("DB_DEPTH_BOUNDS_MAX");
	g_vgt_prim        = RefReg("VGT_PRIMITIVE_TYPE");
	g_vgt_prim_reg    = RdbFind(db, "VGT_PRIMITIVE_TYPE");
	g_pa_cl_clip      = RefReg("PA_CL_CLIP_CNTL");
	g_pa_cl_vs_out    = RefReg("PA_CL_VS_OUT_CNTL");
	g_step_rate0      = RefReg("VGT_INSTANCE_STEP_RATE_0");
	g_step_rate1      = RefReg("VGT_INSTANCE_STEP_RATE_1");
	g_ps_input_ena    = RefReg("SPI_PS_INPUT_ENA");
	g_ps_input_addr   = RefReg("SPI_PS_INPUT_ADDR");
	g_cb_blend0       = RefReg("CB_BLEND0_CONTROL");
	g_col_format      = RefReg("SPI_SHADER_COL_FORMAT");
	g_gs_in_itemsize_reg = RefReg("VGT_ESGS_RING_ITEMSIZE");
	g_gs_out_itemsize_reg = RefReg("VGT_GS_VERT_ITEMSIZE");
	g_gs_max_vert_out_reg = RefReg("VGT_GS_MAX_VERT_OUT");
	g_gs_out_prim_reg = RefReg("VGT_GS_OUT_PRIM_TYPE");
	g_gs_instance_reg = RefReg("VGT_GS_INSTANCE_CNT");
	g_gs_mode_reg = RefReg("VGT_GS_MODE");
	g_ps_zfmt         = RefField("SPI_SHADER_Z_FORMAT", "Z_EXPORT_FORMAT");
	g_dbsc_zexp       = RefField("DB_SHADER_CONTROL", "Z_EXPORT_ENABLE");
	g_dbsc_stest      = RefField("DB_SHADER_CONTROL", "STENCIL_TEST_VAL_EXPORT_ENABLE");
	g_dbsc_sop        = RefField("DB_SHADER_CONTROL", "STENCIL_OP_VAL_EXPORT_ENABLE");
	g_dbsc_mask       = RefField("DB_SHADER_CONTROL", "MASK_EXPORT_ENABLE");
	g_dbsc_cov        = RefField("DB_SHADER_CONTROL", "COVERAGE_TO_MASK_ENABLE");
	g_baryc_ffbits    = RefField("SPI_BARYC_CNTL", "FRONT_FACE_ALL_BITS");
	g_vs_float_mode   = RefField("SPI_SHADER_PGM_RSRC1_VS", "FLOAT_MODE");
	g_vs_dx10         = RefField("SPI_SHADER_PGM_RSRC1_VS", "DX10_CLAMP");
	g_ps_float_mode   = RefField("SPI_SHADER_PGM_RSRC1_PS", "FLOAT_MODE");
	g_ps_dx10         = RefField("SPI_SHADER_PGM_RSRC1_PS", "DX10_CLAMP");
	g_es_float_mode   = RefField("SPI_SHADER_PGM_RSRC1_ES", "FLOAT_MODE");
	g_es_dx10         = RefField("SPI_SHADER_PGM_RSRC1_ES", "DX10_CLAMP");
	g_gs_float_mode   = RefField("SPI_SHADER_PGM_RSRC1_GS", "FLOAT_MODE");
	g_gs_dx10         = RefField("SPI_SHADER_PGM_RSRC1_GS", "DX10_CLAMP");
	g_dbsc_depth_before = RefField("DB_SHADER_CONTROL", "DEPTH_BEFORE_SHADER");
	g_ps_ena_sample   = RefField("SPI_PS_INPUT_ENA", "SAMPLE_COVERAGE_ENA");
	g_ps_addr_sample  = RefField("SPI_PS_INPUT_ADDR", "SAMPLE_COVERAGE_ENA");
	g_aa_msaa         = RefField("PA_SC_AA_CONFIG", "MSAA_NUM_SAMPLES");
	g_aa_on           = RefField("PA_SC_MODE_CNTL_0", "MSAA_ENABLE");
	g_db_z_samples    = RefField("DB_Z_INFO", "NUM_SAMPLES");
	for (int i = 0; i < 8; i++) {
		static const char* const kAttrib[8] = {"CB_COLOR0_ATTRIB", "CB_COLOR1_ATTRIB", "CB_COLOR2_ATTRIB", "CB_COLOR3_ATTRIB",
		                                       "CB_COLOR4_ATTRIB", "CB_COLOR5_ATTRIB", "CB_COLOR6_ATTRIB", "CB_COLOR7_ATTRIB"};
		g_cb_frags[i] = RefField(kAttrib[i], "NUM_FRAGMENTS");
	}
	g_vgt_ls_en       = RefField("VGT_SHADER_STAGES_EN", "LS_EN");
	g_vgt_hs_en       = RefField("VGT_SHADER_STAGES_EN", "HS_EN");
	g_vgt_es_en       = RefField("VGT_SHADER_STAGES_EN", "ES_EN");
	g_vgt_gs_en       = RefField("VGT_SHADER_STAGES_EN", "GS_EN");
	g_vgt_vs_en       = RefField("VGT_SHADER_STAGES_EN", "VS_EN");
	g_vgt_prim_type   = RefField("VGT_PRIMITIVE_TYPE", "PRIM_TYPE");
	g_hs_in_cp        = RefField("VGT_LS_HS_CONFIG", "HS_NUM_INPUT_CP");
	g_hs_out_cp       = RefField("VGT_LS_HS_CONFIG", "HS_NUM_OUTPUT_CP");
	g_hs_oc_lds       = RefField("SPI_SHADER_PGM_RSRC2_HS", "OC_LDS_EN");
	g_tf_type         = RefField("VGT_TF_PARAM", "TYPE");
	g_tf_topo         = RefField("VGT_TF_PARAM", "TOPOLOGY");
	g_tf_part         = RefField("VGT_TF_PARAM", "PARTITIONING");
	g_hs_float_mode   = RefField("SPI_SHADER_PGM_RSRC1_HS", "FLOAT_MODE");
	g_hs_dx10         = RefField("SPI_SHADER_PGM_RSRC1_HS", "DX10_CLAMP");
	g_ls_float_mode   = RefField("SPI_SHADER_PGM_RSRC1_LS", "FLOAT_MODE");
	g_ls_dx10         = RefField("SPI_SHADER_PGM_RSRC1_LS", "DX10_CLAMP");
	g_cand = calloc(n, sizeof(Cand));
	if (!g_cand) abort();
	g_ncand = 0;
	for (size_t i = 0; i < n; i++) {
		const Entry* x = &e[i];
		if (!x->ctx && !x->sh) continue;
		if (x->skip_why && !x->tess_only && !x->geom_only && !x->vp_only) continue;
		if (x->cb >= 0 && !x->cb_keep) continue;
		Cand* c        = &g_cand[g_ncand++];
		c->word        = (uint16_t)(x->off / 4);
		c->idx         = (uint16_t)(x->r - db->regs);
		c->flags       = (x->ctx ? CF_CTX : 0) | (x->always ? CF_ALWAYS : 0) | (x->cb_keep ? CF_CB_KEEP : 0) |
		                 (x->cb_info ? CF_CB_INFO : 0) | (x->db_depth_clear ? CF_DB_CLEAR : 0) |
		                 (x->tess_only ? CF_TESS : 0) | (x->geom_only ? CF_GEOM : 0) |
		                 (x->raw_vgt_geom ? CF_RAW_VGT : 0) | (x->vp_only ? CF_VP : 0);
		c->cb          = (int8_t)x->cb;
		c->ps_input    = (int8_t)x->ps_input;
		if (x->db_depth_clear) c->act = ACT_DB;
		else if (x->ps_input >= 0) c->act = ACT_PS;
		else if (x->cb >= 0) c->act = ACT_CB;
		else if (x->ctx && !x->always) c->act = ACT_CTX_ZERO;
		else c->act = ACT_EMIT;
		if (c->word > g_maxword) g_maxword = c->word;
	}
	g_unique_off = true;
	for (size_t i = 1; i < n; i++)
		if (e[i].off == e[i - 1].off) g_unique_off = false;
}

// --- the registers, as draw_replay's Regs ---

typedef struct {
	const uint32_t* w;
	size_t          n;
	const Rdb*      db;
	bool            bad; // a register outside the array was read
} R;

// The names passed here are literals (stable pointers): a small per-thread cache keyed by pointer identity.
typedef struct {
	const Rdb*    db;
	const char*   name;
	const RdbReg* r;
} VCache;
static _Thread_local VCache g_vcache[64];

static const RdbReg* VReg(R* r, const char* name) {
	const uintptr_t h = ((uintptr_t)name >> 3) & 63;
	VCache*         e = &g_vcache[h];
	if (e->db == r->db && e->name == name) return e->r;
	const RdbReg* x = RdbFind(r->db, name);
	e->db = r->db, e->name = name, e->r = x;
	return x;
}

typedef struct {
	const Rdb*      db;
	const char*     name, *field;
	const RdbReg*   x;
	const RdbField* f;
} FCache;
static _Thread_local FCache g_fcache[256];

static uint32_t Val(R* r, const char* name) {
	const RdbReg* x = VReg(r, name);
	if (!x || x->off / 4 >= r->n) {
		r->bad = true;
		return 0;
	}
	return r->w[x->off / 4];
}

static uint32_t Fld(R* r, const char* name, const char* field) {
	const uintptr_t h = (((uintptr_t)name >> 3) ^ ((uintptr_t)field >> 2)) & 255;
	FCache*         e = &g_fcache[h];
	const RdbReg*   x;
	const RdbField* f;
	if (e->db == r->db && e->name == name && e->field == field) {
		x = e->x, f = e->f;
	} else {
		x = VReg(r, name);
		f = RdbField_(r->db, x, field);
		e->db = r->db, e->name = name, e->field = field, e->x = x, e->f = f;
	}
	if (!f || !x || x->off / 4 >= r->n) {
		r->bad = true;
		return 0;
	}
	return RdbGet(r->w[x->off / 4], f);
}

static uint32_t VRead(R* r, const RdbReg* x) {
	if (!x || x->off / 4 >= r->n) {
		r->bad = true;
		return 0;
	}
	return r->w[x->off / 4];
}

static uint32_t FRead(R* r, FRef f) {
	if (!f.ok || f.word >= r->n) {
		r->bad = true;
		return 0;
	}
	const uint32_t w = f.width;
	return (r->w[f.word] >> f.shift) & (w >= 32 ? 0xffffffffu : (1u << w) - 1u);
}

static uint32_t RRead(R* r, RRef f) {
	if (!f.ok || f.word >= r->n) {
		r->bad = true;
		return 0;
	}
	return r->w[f.word];
}

// live_targets: MRT i is drawn when the CB is on and it has a format and a CB_TARGET_MASK nibble. A bit mask.
static unsigned LiveTargets(R* r) {
	if (FRead(r, g_cb_color_mode) == 0) return 0;
	unsigned       live = 0;
	const uint32_t mask = RRead(r, g_cb_target_mask);
	for (int i = 0; i < 8; i++)
		if ((mask >> (4 * i)) & 0xF && FRead(r, g_cb_info_fmt[i])) live |= 1u << i;
	if (FRead(r, g_cb_color_mode) == 3 && (live & 1) && FRead(r, g_cb_info_fmt[1])) live |= 2; // a resolve writes MRT1 whatever its mask
	return live;
}

static float F32(uint32_t w) {
	float f;
	memcpy(&f, &w, 4);
	return f;
}

static int Fail(char* err, size_t errlen, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
static int CheckStages(R* r, char* err, size_t errlen);

static uint32_t DepthStart(R* r) {
	if (FRead(r, g_db_bounds_en)) {
		const double mid = ((double)F32(RRead(r, g_db_bounds_min)) + (double)F32(RRead(r, g_db_bounds_max))) / 2;
		const float  f   = (float)mid;
		uint32_t     w;
		memcpy(&w, &f, 4);
		return w;
	}
	return RRead(r, g_db_depth_clear);
}

// 0: VS -> PS only; 1: tessellation (LS+HS -> ES -> VS) with VGT_PRIMITIVE_TYPE PATCH; 2: legacy geometry
// shunt (ES + GS + copy VS, no HS/LS); -1: refused.
static int CheckStages(R* r, char* err, size_t errlen) {
	const uint32_t st = RRead(r, g_vgt_stages), gm = FRead(r, g_vgt_gs_mode);
	if (st == 0 && gm == 0) return 0;
	if (FRead(r, g_vgt_ls_en) == 1 && FRead(r, g_vgt_hs_en) == 1 && FRead(r, g_vgt_es_en) == 0 &&
	    FRead(r, g_vgt_gs_en) == 0 && FRead(r, g_vgt_vs_en) == 1 && gm == 0) {
		if (FRead(r, g_vgt_prim_type) != 9)
			return Fail(err, errlen, "VGT_PRIMITIVE_TYPE 0x%x: tessellation needs PATCH (9)", RRead(r, g_vgt_prim));
		return 1;
	}
	if (FRead(r, g_vgt_ls_en) == 0 && FRead(r, g_vgt_hs_en) == 0 && FRead(r, g_vgt_es_en) == 2 &&
	    FRead(r, g_vgt_gs_en) == 1 && FRead(r, g_vgt_vs_en) == 2 && gm != 0)
		return 2;
	Fail(err, errlen, "VGT_SHADER_STAGES_EN 0x%x / VGT_GS_MODE: only VS -> PS, tessellation or geometry", st);
	return -1;
}

static int Fail(char* err, size_t errlen, const char* fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	if (err && errlen) vsnprintf(err, errlen, fmt, ap);
	va_end(ap);
	return -1;
}

int p4g_state(const uint32_t* regs, size_t nregs, const P4gDraw* d, const char* header, const char* outname,
              P4gReadable readable, void* user, P4gText* state, P4gText* report, char* err, size_t errlen) {
	pthread_once(&g_once, Init);
	R r = {regs, nregs, p4g_rdb_gfx7(), false};
	if (d->indexed) {
		const uint64_t first  = d->index_base + (uint64_t)d->index_offset * d->index_size;
		const uint64_t nbytes = (uint64_t)d->num_indices * d->index_size;
		if (d->num_indices > d->max_index_size)
			return Fail(err, errlen, "%u indices, max_index_size %u", d->num_indices, d->max_index_size);
		if (readable && !readable(user, first, nbytes))
			return Fail(err, errlen,
			            "indices 0x%" PRIx64 "..0x%" PRIx64 " (index_offset %u) are not in the capture (captures "
			            "before step 15 kept the index buffer from its base)",
			            first, first + nbytes, d->index_offset);
	}
	const int stage_kind = CheckStages(&r, err, errlen);
	if (stage_kind < 0) return -1;
	const bool tess = stage_kind == 1, geom = stage_kind == 2;
	const bool vports = Val(&r, "PA_CL_VS_OUT_CNTL") >> 19 & 1; // USE_VTX_VIEWPORT_INDX
	const uint32_t zf = Fld(&r, "DB_Z_INFO", "FORMAT");
	if (zf != 0 && zf != 1 && zf != 3) return Fail(err, errlen, "DB_Z_INFO.FORMAT %u: only Z_16 and Z_32_FLOAT", zf);

	const unsigned live      = LiveTargets(&r);
	const uint32_t num_interp = Fld(&r, "SPI_PS_IN_CONTROL", "NUM_INTERP");
	const uint32_t dstart     = DepthStart(&r);
	if (r.bad) return Fail(err, errlen, "the register array is too short or the database lacks a register");

	P4gText skipped = {0};
	state->n        = 0;
	p4g_text_printf(state, "# %s\n", header);
	int nlines = 1;
	// `seen`: offsets already written (the Python's set); a bitmap over the context and SH words is enough.
	static const uint32_t kSeenWords = 0x30000 / 4;
	uint8_t*              seen       = calloc(kSeenWords / 8, 1);
	if (!seen) abort();
	for (size_t i = 0; i < g_nentries; i++) {
		const Entry* e  = &g_entries[i];
		const uint32_t at = e->off;
		if (at / 4 < kSeenWords && seen[at / 32] >> (at / 4 % 8) & 1) continue;
		if (!e->ctx && !e->sh) continue;
		if (at / 4 >= nregs) {
			free(seen), free(skipped.p);
			return Fail(err, errlen, "%s at 0x%x: past the register array", e->r->name, at);
		}
		uint32_t v = regs[at / 4];
		if (e->cb >= 0 && (!e->cb_keep || (!(live >> e->cb & 1) && !e->cb_info))) {
			if (v) p4g_text_printf(&skipped, "%s = 0x%x: not needed by the retarget\n", e->r->name, v);
			continue;
		}
		if (e->skip_why && !(tess && e->tess_only) && !(geom && e->geom_only) && !(vports && e->vp_only)) {
			if (v) p4g_text_printf(&skipped, "%s = 0x%x: %s\n", e->r->name, v, e->skip_why);
			continue;
		}
		if (e->geom_only && !geom) {
			if (v) p4g_text_printf(&skipped, "%s = 0x%x: only for geometry\n", e->r->name, v);
			continue;
		}
		if (e->raw_vgt_geom && (tess || geom)) {
			if (v) p4g_text_printf(&skipped, "%s = 0x%x: raw GS ring state replaced by gfx10 geometry constants\n",
			                       e->r->name, v);
			continue;
		}
		if (e->ctx && !v && !e->always && e->ps_input < 0) continue;
		if (e->ps_input >= 0 && (uint32_t)e->ps_input >= num_interp) continue;
		if (at / 4 < kSeenWords) seen[at / 32] |= (uint8_t)(1u << (at / 4 % 8));
		if (e->db_depth_clear && v != dstart) {
			p4g_text_printf(&skipped, "%s = 0x%x: the replay starts the depth buffer at 0x%x (depth bounds)\n",
			                e->r->name, v, dstart);
			v = dstart;
		}
		p4g_text_printf(state, "%-40s 0x%08x\n", e->r->name, v);
		nlines++;
	}
	free(seen);
	p4g_text_printf(state, "VGT_PRIMITIVE_TYPE 0x%x\n", Val(&r, "VGT_PRIMITIVE_TYPE"));
	nlines++;
	if (d->indexed) {
		p4g_text_printf(state, "draw_index_2 %u 0x%" PRIx64 " %u 0x%x\n", d->max_index_size,
		                d->index_base + (uint64_t)d->index_offset * d->index_size, d->num_indices, d->initiator);
		p4g_text_printf(state, "index_type 0x%x\n", d->index_type);
		nlines += 2;
	} else {
		p4g_text_printf(state, "draw_index_auto %u 0x%x\n", d->num_indices, d->initiator);
		nlines++;
	}
	p4g_text_printf(state, "num_instances %u\n", d->num_instances);
	nlines++;
	if (report) {
		p4g_text_printf(report, "%s: %d registers\n", outname, nlines - 4);
		for (char *p = skipped.p, *nl; p && *p; p = nl + 1) {
			nl = strchr(p, '\n');
			p4g_text_printf(report, "  left out: %.*s\n", (int)(nl - p), p);
		}
	}
	free(skipped.p);
	return 0;
}

const char* p4g_reg_name(uint32_t idx) { return idx < p4g_rdb_gfx7()->nregs ? p4g_rdb_gfx7()->regs[idx].name : "?"; }
int p4g_state_struct(const uint32_t* regs, size_t nregs, const P4gDraw* d, P4gReadable readable, void* user,
                     P4gState* out, char* err, size_t errlen) {
	pthread_once(&g_once, Init);
	out->nregs        = 0;
	out->have_draw    = false;
	out->auto_draw    = false;
	out->d1           = 0;
	out->d2           = 0;
	out->max_size     = 0;
	out->index_base   = 0;
	out->icount       = 0;
	out->initiator    = 0;
	out->have_itype   = false;
	out->index_type   = 0;
	out->have_inst    = false;
	out->num_instances = 0;
	R r = {regs, nregs, p4g_rdb_gfx7(), false};
	if (d->indexed) {
		const uint64_t first  = d->index_base + (uint64_t)d->index_offset * d->index_size;
		const uint64_t nbytes = (uint64_t)d->num_indices * d->index_size;
		if (d->num_indices > d->max_index_size)
			return Fail(err, errlen, "%u indices, max_index_size %u", d->num_indices, d->max_index_size);
		if (readable && !readable(user, first, nbytes))
			return Fail(err, errlen,
			            "indices 0x%" PRIx64 "..0x%" PRIx64 " (index_offset %u) are not in the capture (captures "
			            "before step 15 kept the index buffer from its base)",
			            first, first + nbytes, d->index_offset);
	}
	const int stage_kind = CheckStages(&r, err, errlen);
	if (stage_kind < 0) return -1;
	const bool tess = stage_kind == 1, geom = stage_kind == 2;
	const bool vports = Val(&r, "PA_CL_VS_OUT_CNTL") >> 19 & 1; // USE_VTX_VIEWPORT_INDX
	const uint32_t zf = FRead(&r, g_db_z_fmt);
	if (zf != 0 && zf != 1 && zf != 3) return Fail(err, errlen, "DB_Z_INFO.FORMAT %u: only Z_16 and Z_32_FLOAT", zf);
	const unsigned live       = LiveTargets(&r);
	const uint32_t num_interp = FRead(&r, g_spi_num_interp);
	const uint32_t dstart     = DepthStart(&r);
	if (r.bad) return Fail(err, errlen, "the register array is too short or the database lacks a register");
	// The selection of p4g_state, without its text. The static filters are applied once in Init (g_cand);
	// the gfx7 table has unique names and offsets, so the text version's `seen` bitmap is only a fallback.
	static const uint32_t kSeenWords = 0x30000 / 4;
	const Rdb*            db         = p4g_rdb_gfx7();
	if (__builtin_expect(g_unique_off && g_ncand <= P4G_STATE_MAX_REGS && nregs > g_maxword, 1)) {
		P4gStateReg* dst  = out->regs;
		int          nout = 0;
		for (size_t i = 0; i < g_ncand; i++) {
			const Cand* c   = &g_cand[i];
			const uint32_t v = regs[c->word];
			const uint8_t act = c->act;
			uint32_t     ov  = v;
			if ((c->flags & CF_TESS) && !tess) continue;
			if ((c->flags & CF_GEOM) && !geom) continue;
			if ((c->flags & CF_RAW_VGT) && (tess || geom)) continue;
			if ((c->flags & CF_VP) && !vports) continue;
			if (act == ACT_CTX_ZERO) {
				if (!v) continue;
			} else if (act == ACT_CB) {
				if (!(live >> c->cb & 1) && !(c->flags & CF_CB_INFO)) continue;
				if (!v && !(c->flags & CF_ALWAYS)) continue;
			} else if (act == ACT_PS) {
				if ((uint32_t)c->ps_input >= num_interp) continue;
			} else if (act == ACT_DB) {
				ov = dstart;
			}
			dst[nout++] = (P4gStateReg){(uint32_t)c->idx, ov};
		}
		out->nregs = nout;
	} else {
		uint8_t seen[kSeenWords / 8];
		const bool use_seen = !g_unique_off;
		if (use_seen) memset(seen, 0, sizeof(seen));
		for (size_t i = 0; i < g_ncand; i++) {
			const Cand*    c = &g_cand[i];
			const uint32_t w = c->word;
			if (use_seen && w < kSeenWords && seen[w / 8] >> (w % 8) & 1) continue;
			if ((size_t)w >= nregs)
				return Fail(err, errlen, "%s at 0x%x: past the register array", db->regs[c->idx].name, w * 4);
			uint32_t      v  = regs[w];
			const uint16_t fl = c->flags;
			if ((fl & CF_TESS) && !tess) continue;
			if ((fl & CF_GEOM) && !geom) continue;
			if ((fl & CF_RAW_VGT) && (tess || geom)) continue;
			if ((fl & CF_VP) && !vports) continue;
			if (c->cb >= 0 && (!(fl & CF_CB_KEEP) || (!(live >> c->cb & 1) && !(fl & CF_CB_INFO)))) continue;
			if ((fl & CF_CTX) && !v && !(fl & CF_ALWAYS) && c->ps_input < 0) continue;
			if (c->ps_input >= 0 && (uint32_t)c->ps_input >= num_interp) continue;
			if (use_seen && w < kSeenWords) seen[w / 8] |= (uint8_t)(1u << (w % 8));
			if ((fl & CF_DB_CLEAR) && v != dstart) v = dstart;
			if (out->nregs == P4G_STATE_MAX_REGS)
				return Fail(err, errlen, "more than %d state registers", P4G_STATE_MAX_REGS);
			out->regs[out->nregs++] = (P4gStateReg){(uint32_t)c->idx, v};
		}
	}
	if (out->nregs == P4G_STATE_MAX_REGS) return Fail(err, errlen, "more than %d state registers", P4G_STATE_MAX_REGS);
	out->regs[out->nregs++] = (P4gStateReg){(uint32_t)(g_vgt_prim_reg - db->regs), RRead(&r, g_vgt_prim)};
	if (d->indexed) {
		out->have_draw = true, out->auto_draw = false;
		out->max_size   = d->max_index_size;
		out->index_base = d->index_base + (uint64_t)d->index_offset * d->index_size;
		out->icount     = d->num_indices;
		out->initiator  = d->initiator;
		out->have_itype = true, out->index_type = d->index_type;
	} else {
		out->have_draw = true, out->auto_draw = true;
		out->d1 = d->num_indices, out->d2 = d->initiator;
	}
	out->have_inst     = true;
	out->num_instances = d->num_instances;
	return 0;
}

// --- KEY TOKEN... text ---

void p4g_kv_parse(char* text, P4gKv* kv) {
	int cap   = 0;
	kv->nline = 0;
	kv->line  = NULL;
	for (char *line = text, *next; line && *line; line = next) {
		next = strchr(line, '\n');
		if (next) *next++ = 0;
		char* h = strchr(line, '#');
		if (h) *h = 0;
		P4gLine l  = {0};
		int     tc = 0;
		for (char *save = NULL, *t = strtok_r(line, " \t\r\v\f", &save); t; t = strtok_r(NULL, " \t\r\v\f", &save)) {
			if (l.ntok == tc) {
				tc    = tc ? 2 * tc : 8;
				l.tok = realloc(l.tok, sizeof(char*) * (size_t)tc);
				if (!l.tok) abort();
			}
			l.tok[l.ntok++] = t;
		}
		if (!l.ntok) continue;
		if (kv->nline == cap) {
			cap      = cap ? 2 * cap : 64;
			kv->line = realloc(kv->line, sizeof(P4gLine) * (size_t)cap);
			if (!kv->line) abort();
		}
		kv->line[kv->nline++] = l;
	}
}

void p4g_kv_free(P4gKv* kv) {
	for (int i = 0; i < kv->nline; i++) free(kv->line[i].tok);
	free(kv->line);
	kv->line  = NULL;
	kv->nline = 0;
}

// --- compile arguments and targets (draw_replay's compile_stages and native step) ---

int p4g_stage_args(const uint32_t* regs, size_t nregs, P4gStageArgs* a, char* err, size_t errlen) {
	pthread_once(&g_once, Init);
	R r = {regs, nregs, p4g_rdb_gfx7(), false};
	memset(a, 0, sizeof(*a));
	// User clip planes (PA_CL_CLIP_CNTL.UCP_ENA with PA_CL_UCP_n) go to the hardware as they are: gfx10 clips the exported
	// position against the same registers (radeonsi relies on it too).
	// CLIP_DISABLE is passed through to the native IB: gfx10 applies the same bit to the PS4's screen-space
	// position output (the Vulkan reference needs shadPS4's clip-space conversion, the native path does not).
	const uint32_t zclip_near = FRead(&r, g_pa_clip_znear), zclip_far = FRead(&r, g_pa_clip_zfar);
	// Near and far may differ: gfx10 has both bits too (Vulkan turns both off or neither).
	if (zclip_near && zclip_far && FRead(&r, g_db_render_clamp))
		return Fail(err, errlen, "depth clipping off without the viewport clamp: Vulkan's depthClipEnable without depthClamp");
	a->vs_out_cntl   = RRead(&r, g_pa_cl_vs_out);
	a->step_rate[0]  = RRead(&r, g_step_rate0);
	a->step_rate[1]  = RRead(&r, g_step_rate1);
	a->ps_input_ena  = RRead(&r, g_ps_input_ena);
	a->ps_input_addr = RRead(&r, g_ps_input_addr);
	a->interp        = FRead(&r, g_spi_num_interp);
	for (uint32_t i = 0; i < a->interp && i < 32; i++) a->ps_input_cntl[i] = VRead(&r, g_ps_cntl[i]);
	for (int i = 0; i < 8; i++) a->cb_info[i] = VRead(&r, g_cb_info_reg[i]);
	a->col_format     = RRead(&r, g_col_format);
	a->live_colours   = LiveTargets(&r);
	if ((a->live_colours & 1) && p4g_dual_source(RRead(&r, g_cb_blend0))) {
		a->live_colours = 1;
		a->cb_info[1]   = a->cb_info[0]; // the same conversion for both colours
		a->col_format   = p4g_dual_word(a->col_format);
	}
	a->aco_col_format = a->live_colours ? a->col_format : 0;
	a->z_export_format = FRead(&r, g_ps_zfmt);
	a->mrtz_mask       = FRead(&r, g_dbsc_zexp) | ((FRead(&r, g_dbsc_stest) | FRead(&r, g_dbsc_sop)) << 1) |
	                     (FRead(&r, g_dbsc_mask) << 2) | (FRead(&r, g_dbsc_cov) << 3);
	a->front_face_all_bits = FRead(&r, g_baryc_ffbits);
	a->vs_fp_modes = (FRead(&r, g_vs_float_mode) & 0xffu) | (FRead(&r, g_vs_dx10) << 8);
	a->ps_fp_modes = (FRead(&r, g_ps_float_mode) & 0xffu) | (FRead(&r, g_ps_dx10) << 8);
	a->es_fp_modes = (FRead(&r, g_es_float_mode) & 0xffu) | (FRead(&r, g_es_dx10) << 8);
	a->gs_fp_modes = (FRead(&r, g_gs_float_mode) & 0xffu) | (FRead(&r, g_gs_dx10) << 8);
	a->gs_in_itemsize = RRead(&r, g_gs_in_itemsize_reg);
	a->gs_out_itemsize = RRead(&r, g_gs_out_itemsize_reg);
	a->gs_output_vertices = RRead(&r, g_gs_max_vert_out_reg);
	a->gs_in_primitive = RRead(&r, g_vgt_prim);
	a->gs_out_primitive = RRead(&r, g_gs_out_prim_reg);
	a->gs_instance_cnt = RRead(&r, g_gs_instance_reg);
	a->gs_mode = RRead(&r, g_gs_mode_reg);
	a->depth_before_shader = FRead(&r, g_dbsc_depth_before);
	a->num_samples = FRead(&r, g_aa_on) || (FRead(&r, g_ps_ena_sample) && FRead(&r, g_ps_addr_sample))
	                     ? (1u << (FRead(&r, g_aa_msaa) & 3))
	                     : 1u;
	a->hs_input_cp = FRead(&r, g_hs_in_cp);
	a->hs_output_cp = FRead(&r, g_hs_out_cp);
	a->oc_lds = FRead(&r, g_hs_oc_lds);
	a->tess_type = FRead(&r, g_tf_type);
	a->tess_topology = FRead(&r, g_tf_topo);
	a->tess_partitioning = FRead(&r, g_tf_part);
	a->ls_fp_modes = (FRead(&r, g_ls_float_mode) & 0xffu) | (FRead(&r, g_ls_dx10) << 8);
	a->hs_fp_modes = (FRead(&r, g_hs_float_mode) & 0xffu) | (FRead(&r, g_hs_dx10) << 8);
	if (r.bad) return Fail(err, errlen, "the register array is too short or the database lacks a register");
	return 0;
}

// draw_replay's CB_FORMATS: (FORMAT, NUMBER_TYPE) -> bytes per texel and the starting texel (hex).
static const struct {
	uint32_t    format, number_type, bpe;
	const char* start;
} kCbFormats[] = {
	{0xA, 0, 4, "102040ff"}, {0xA, 6, 4, "102040ff"}, {0xC, 7, 8, "002c00300034003c"}, {0x5, 7, 4, "002c0030"},
	{0x4, 7, 4, "0000803d"}, {0x1, 0, 1, "10"},       {0x6, 7, 4, "c0021868"},
};

// Bytes per texel and starting texel of a colour format; 0 for one there is none of. Any other than those of the first
// game starts black.
static uint32_t CbFormat(uint32_t format, uint32_t number_type, const char** start) {
	static const uint8_t kBpe[23] = {0, 1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 16, 0, 2, 2, 2, 2, 4, 4, 8};
	static const char    kZeros[] = "00000000000000000000000000000000";
	for (size_t j = 0; j < COUNT(kCbFormats); j++)
		if (kCbFormats[j].format == format && kCbFormats[j].number_type == number_type) {
			*start = kCbFormats[j].start;
			return kCbFormats[j].bpe;
		}
	const uint32_t bpe = format < COUNT(kBpe) ? kBpe[format] : 0;
	*start             = kZeros + (32 - 2 * bpe);
	return bpe;
}

int p4g_targets(const uint32_t* regs, size_t nregs, P4gLayoutFn layout, void* user, P4gTargets* t, char* err,
                size_t errlen) {
	return p4g_targets_ext(regs, nregs, NULL, layout, user, t, err, errlen);
}
int p4g_targets_ext(const uint32_t* regs, size_t nregs, const uint32_t ext[8], P4gLayoutFn layout, void* user, P4gTargets* t,
                    char* err, size_t errlen) {
	pthread_once(&g_once, Init);
	R r = {regs, nregs, p4g_rdb_gfx7(), false};
	memset(t, 0, sizeof(*t));
	char lerr[256] = "";
	if (FRead(&r, g_db_z_fmt)) {
		const unsigned w = (FRead(&r, g_db_size_pitch) + 1) * 8;
		const unsigned h = (FRead(&r, g_db_size_height) + 1) * 8;
		const bool     st   = FRead(&r, g_db_s_fmt) != 0;
		const unsigned dbpe = FRead(&r, g_db_z_fmt) == 1 ? 2 : 4;
		unsigned       sw = 0, ssw = 0;
		uint64_t       size = 0, soff = 0;
		const uint32_t dlog = FRead(&r, g_db_z_samples);
		if (layout(user, (st ? 2 : 0) | (int)dlog << 8, w, h, dbpe, &sw, &size, &soff, &ssw, lerr, sizeof(lerr)))
			return Fail(err, errlen, "ps4_dsurf %s layout %u %u %u: %s", st ? "depthstencil" : "depth", w, h, dbpe, lerr);
		t->have_depth         = true;
		t->depth.nfields      = st ? 5 : 3;
		t->depth.va           = P4G_OWN_VA + 0xA0000000u;
		t->depth.sw_mode      = sw;
		t->depth.size         = size;
		t->depth.stencil_offset = soff;
		t->depth.stencil_sw_mode = ssw;
		t->depth.bpe          = dbpe;
		t->depth.width        = w;
		t->depth.height       = h;
		t->depth.tile_mode    = FRead(&r, g_db_z_tile);
		t->depth.samples      = 1u << dlog;
		static int hz = -1; // BCPS_NATIVE_HIZ=0: no HTILE of our own
		if (hz < 0) hz = !(getenv("BCPS_NATIVE_HIZ") && *getenv("BCPS_NATIVE_HIZ") == '0');
		if (hz && !dlog && sw == 24 && w >= 256 && h >= 256) {
			t->depth.hz_surf = size;
			t->depth.hz_off  = (size + 0xFFFF) & ~0xFFFFull;
			t->depth.size    = t->depth.hz_off + P4G_HZ_BYTES(w, h);
		}
		t->depth.stencil_tile_mode = st ? FRead(&r, g_db_s_tile) : 0;
		const uint32_t dc     = DepthStart(&r); // DB_DEPTH_CLEAR or the bounds midpoint (p4g_state's ACT_DB)
		uint32_t       fill   = dc;
		if (dbpe == 2) {
			float f;
			memcpy(&f, &dc, 4);
			double d = f > 0.0f ? (double)f : 0.0;
			if (d > 1.0) d = 1.0;
			fill = (uint32_t)nearbyint(d * 65535.0);
		}
		t->depth.clear         = fill;
		t->depth.stencil_clear = RRead(&r, g_db_stencil_clear) & 0xFF;
		// DB_DEPTH_VIEW selects a slice of a layered depth surface. The PS4 keeps the slices
		// contiguous, each GetDepthSliceSize() bytes. Native target identity and seeding use the
		// selected slice's guest base address; the hook gives that slice its own native target BO.
		const uint32_t s0   = FRead(&r, g_db_view_s0);
		// Read only: ps4gfx says so to the GPU. Several slices: a draw comes once for each it writes (LayeredDraw in the hook).
		// The guest footprint of one depth slice is (slice_tile_max+1)*64 texels * bpe, which
		// matches width*height*bpe; the native allocation size from ps4_dsurf may be padded larger.
		const uint64_t slice_texels = (uint64_t)(FRead(&r, g_db_slice_tmax) + 1) * 64;
		const uint64_t slice_bytes = (slice_texels * dbpe) << dlog;
		if (slice_texels != (uint64_t)w * h)
			return Fail(err, errlen, "DB_DEPTH_SLICE slice size %" PRIu64 " differs from %ux%u x %u",
			            slice_bytes, w, h, dbpe);
		const uint64_t slice_off = (uint64_t)s0 * slice_bytes;
		t->depth.guest_va = ((uint64_t)RRead(&r, g_db_z_read_base) << 8) + slice_off;
		t->depth.slice    = s0;
		const uint64_t stencil_base = (uint64_t)RRead(&r, g_db_stencil_read_base) << 8;
		t->depth.stencil_guest_va = stencil_base ? stencil_base + ((uint64_t)s0 * slice_texels << dlog) : 0;
		const uint32_t zi = RRead(&r, g_db_z_info), si = RRead(&r, g_db_stencil_info);
		const uint64_t hb = (uint64_t)RRead(&r, g_db_htile_base) << 8;
		if ((zi >> 29 & 1) && hb) { // TILE_SURFACE_ENABLE; a slice is whole blocks of 512x512 pixels, 16 KB each
			t->depth.htile_va    = hb + (uint64_t)s0 * ((w + 511) / 512) * ((h + 511) / 512) * 16384;
			t->depth.htile_flags = (RRead(&r, g_db_htile_surface) & 1) | (si >> 29 & 1 ? 0 : 2) | (zi >> 31) << 2;
		}
	}
	const unsigned live = LiveTargets(&r);
	t->linear           = true;
	t->linear_va        = P4G_OWN_VA + 0x88000000u;
	// A linear target is drawn as it lies there when gfx10 can: 8_8_8_8 and rows of whole 256 bytes. Any other gets a
	// surface of ours like a tiled one.
	const bool linear = live == 1 && FRead(&r, g_cb0_attrib_tile) == 8 && FRead(&r, g_cb_info_fmt[0]) == 0xA &&
	                    FRead(&r, g_cb_info_nt[0]) == 0 && !((FRead(&r, g_cb_pitch_tile[0]) + 1) * 32 % 256) &&
	                    !FRead(&r, g_cb_view_s0[0]) && !FRead(&r, g_cb_view_s1[0]);
	if (linear) {
		const unsigned lw = (FRead(&r, g_cb_pitch_tile[0]) + 1) * 8;
		const unsigned lh = (FRead(&r, g_cb_slice_tile[0]) + 1) * 64 / lw;
		t->have_linear        = true;
		t->linear_w           = lw;
		t->linear_h           = lh;
		t->linear_bpe         = 4;
		t->linear_guest_va    = (uint64_t)RRead(&r, g_cb_base[0]) << 8;
		t->linear_format      = FRead(&r, g_cb_info_fmt[0]);
		t->linear_number_type = FRead(&r, g_cb_info_nt[0]);
	}
	if (live && !linear) {
		t->linear = false;
		uint64_t va  = P4G_OWN_VA + 0x88000000u;
		for (int i = 0; i < 8; i++) {
			if (!(live >> i & 1)) continue;
			const unsigned w = (FRead(&r, g_cb_pitch_tile[i]) + 1) * 8;
			const unsigned hs = (FRead(&r, g_cb_slice_tile[i]) + 1) * 64 / w;
			const uint32_t s0 = FRead(&r, g_cb_view_s0[i]);
			unsigned       h  = hs;
			// One level of a picture: the slice size in the register may be the one of the whole picture, so pitch and slice
			// give far too many rows. The size the game's library notes beside the registers says how many there are.
			if (ext && ext[i] >> 16 && !s0) {
				const unsigned tm = FRead(&r, g_cb_info_linear[i]) ? 31 : FRead(&r, g_cb_attrib_tile[i]);
				const unsigned al = tm == 5 || tm == 9 || tm == 13 || tm == 8 || tm == 31 ? 8 : 128;
				const unsigned eh = ((ext[i] >> 16) + al - 1) / al * al;
				if (h > 2 * eh) h = eh;
			}
			const uint32_t fmt = FRead(&r, g_cb_info_fmt[i]), nt = FRead(&r, g_cb_info_nt[i]);
			const char*    start = NULL;
			const uint32_t bpe   = CbFormat(fmt, nt, &start);
			if (!bpe) return Fail(err, errlen, "MRT%d: CB_COLOR%d_INFO format %u number type %u not handled", i, i, fmt, nt);
			unsigned sw = 0, ssw = 0;
			uint64_t size = 0, soff = 0;
			const uint32_t clog = FRead(&r, g_cb_frags[i]);
			if (layout(user, 1 | (int)clog << 8, w, h, bpe, &sw, &size, &soff, &ssw, lerr, sizeof(lerr)))
				return Fail(err, errlen, "ps4_dsurf color layout %u %u %u: %s", w, h, bpe, lerr);
			P4gColourTarget* c = &t->colour[t->ncolour++];
			c->mrt             = (uint8_t)i;
			c->va              = va;
			c->sw_mode         = sw;
			c->size            = size;
			c->hexclear        = start;
			// CB_COLORi_VIEW selects a slice of a layered colour surface (cubemap / 2D array). The
			// slices are contiguous, each (slice_tile_max+1)*64 texels * bpe = w*h*bpe bytes; the
			// slice's guest base is the native target identity, like DB_DEPTH_VIEW for depth.
			c->guest_va        = ((uint64_t)RRead(&r, g_cb_base[i]) << 8) +
			                     ((uint64_t)s0 * (uint64_t)w * hs * bpe << clog);
			c->bpe             = bpe;
			c->width           = w;
			c->height          = h;
			c->format          = fmt;
			c->number_type     = nt;
			c->tile_mode       = FRead(&r, g_cb_info_linear[i]) ? 31 : FRead(&r, g_cb_attrib_tile[i]);
			c->slice           = s0;
			c->samples         = 1u << clog;
			va += (size + 0xFFFFFF) & ~(uint64_t)0xFFFFFF;
		}
	}
	if (r.bad) return Fail(err, errlen, "the register array is too short or the database lacks a register");
	return 0;
}
