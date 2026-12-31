/*
 * PS4 native prototype: SPIR-V from shadPS4's recompiler -> NIR -> ACO -> gfx1013 code, with our own
 * ABI instead of RADV's. No Vulkan device: the chip parameters come from the amdgpu kernel driver.
 *
 * ABI "ps4n-v2" (compute):
 *   s[0:1]  64-bit address of the binding table
 *   then    workgroup id x, y, z (TGID_*_EN), then the thread group size word if used (TG_SIZE_EN)
 *   v0..v2  local invocation id x, y, z
 *   table   [32 * b]               gfx10 descriptor of shadPS4 binding b (unified numbering): buffer
 *                                  (16 bytes), image (32 bytes) or sampler (16 bytes)
 *           [PUSH_OFFSET + offset] shadPS4's push data block (PUSH_OFFSET = 32 * 64)
 *   No scratch (the tool refuses shaders that spill to memory).
 *
 * Graphics (legacy hardware VS and PS on gfx10, same table and push data):
 *   VS      s[0:1] table; v0 vertex id, v1 -, v2 primitive id, v3 instance id (VGPR_COMP_CNT as used).
 *           Vertex and instance ids are the hardware's, with no base added in the shader: base vertex and
 *           start instance are the draw's (VGT_INDX_OFFSET, as on the PS4), not user SGPRs as in RADV.
 *           Output VARn (shadPS4's PS4 parameter n) is exported to parameter n; position to POS0.
 *   PS      s[0:1] table, s2 PRIM_MASK; VGPRs as SPI_PS_INPUT_ENA (computed here, written to OUT.txt).
 *           Input VARn is read from parameter n (SPI_PS_INPUT_CNTL_n = n); MRTn exported with the
 *           SPI_SHADER_COL_FORMAT given on the command line (the title's).
 *
 * The NIR passes follow RADV's compute path (radv_shader.c, Mesa main); descriptors and arguments
 * are ours. Built inside the Mesa tree (src/amd/ps4proto), MIT like the code it follows.
 *
 *   ps4_aco IN.spv OUT [cs|vs|ps] [COL_FORMAT]
 *                            -> OUT.bin (code), OUT.txt (registers, ABI), OUT.s (ACO disassembly)
 *
 * The work is ps4aco_compile (ps4_aco.h), which the live path calls from libps4aco.so; built with
 * -DPS4ACO_LIB there is no main. Errors unwind with longjmp to ps4aco_compile and come back as text.
 */

#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "ac_gpu_info.h"
#include "ac_linux_drm.h"
#include "ac_shader_args.h"
#include "ac_surface.h"
#include "ac_shader_util.h"
#include "addrlib/inc/addrinterface.h"
#include "drm-uapi/drm_fourcc.h"
#include "aco_interface.h"
#include "nir/ac_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_tcs_info.h"
#include "spirv/nir_spirv.h"
#include "spirv_info.h"
#include "util/u_math.h"
#include "ps4_aco.h"

/* PS4_ACO_PROF (a build of its own, for measuring): time of every NIR pass and of ACO, printed when the process ends. */
#ifdef PS4_ACO_PROF
#include <time.h>
static struct prof { const char *name; int line; uint64_t ns; unsigned n, hit; } g_prof[256];
static unsigned g_nprof;
static uint64_t prof_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
static int prof_cmp(const void *a, const void *b) { const struct prof *x = a, *y = b; return x->ns < y->ns ? 1 : x->ns > y->ns ? -1 : 0; }
static void prof_print(void) {
   qsort(g_prof, g_nprof, sizeof(g_prof[0]), prof_cmp);
   for (unsigned i = 0; i < g_nprof && i < 45; i++)
      fprintf(stderr, "PROF %8.2f ms %6u runs %6u changed  %s:%d\n", g_prof[i].ns / 1e6, g_prof[i].n, g_prof[i].hit, g_prof[i].name, g_prof[i].line);
}
static struct prof *prof_new(const char *name, int line) {
   if (!g_nprof) atexit(prof_print);
   g_prof[g_nprof].name = name, g_prof[g_nprof].line = line;
   return &g_prof[g_nprof++];
}
#define PROF_BEGIN(nm) static struct prof *pr_; if (!pr_) pr_ = prof_new(nm, __LINE__); const uint64_t t0_ = prof_now()
#define PROF_END() (pr_->ns += prof_now() - t0_, pr_->n++)
#undef NIR_PASS
#define NIR_PASS(progress, nir, pass, ...) do { PROF_BEGIN(#pass); UNUSED bool _ = false; \
   if (pass(nir, ##__VA_ARGS__)) { progress = true; pr_->hit++; nir_metadata_require_all_dummy(); } PROF_END(); } while (0)
#define nir_metadata_require_all_dummy() ((void)0)
#else
#define PROF_BEGIN(nm) ((void)0)
#define PROF_END() ((void)0)
#endif

#define SLOT        32u   /* bytes per binding in the table */
#define MAX_BINDING 256u
#define PUSH_OFFSET (SLOT * 64u)
#define NUMWG_OFFSET 3008 /* P4G_TABLE_NUMWG */
#define SLOT_AT(b)  ((b) < 64u ? SLOT * (b) : 4096u + SLOT * ((b) - 64u)) /* native/ps4gfx.h: P4G_BIND_AT */

/* Errors: fail() records the reason and unwinds to ps4aco_compile (one compile per thread at a time). */
struct fail_ctx {
   jmp_buf jb;
   char *err;
   size_t errlen;
};
static _Thread_local struct fail_ctx *fail_ctx;
static _Thread_local unsigned cs_wave = 64; /* 32: a compute shader that asks for it (stage "cs32") */

static void fail(const char *fmt, ...) __attribute__((format(printf, 1, 2), noreturn));
static void
fail(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   if (fail_ctx->err && fail_ctx->errlen)
      vsnprintf(fail_ctx->err, fail_ctx->errlen, fmt, ap);
   va_end(ap);
   longjmp(fail_ctx->jb, 1);
}

struct ps4n_args {
   struct ac_shader_args ac;
   struct ac_arg table;
   struct ac_arg rings; /* TES-only: descriptor table of tessellation rings */
};

/* ------------------------------------------------------------------------------------------ */
/* Descriptors: every buffer access reads its gfx10 descriptor from the table.                 */

static nir_def *
table_addr(nir_builder *b, const struct ps4n_args *args)
{
   return nir_pack_64_2x32(b, ac_nir_load_arg(b, &args->ac, args->table));
}

static nir_def *
load_desc(nir_builder *b, const struct ps4n_args *args, nir_def *rsrc, unsigned access)
{
   nir_def *offset = nir_channel(b, rsrc, 1);
   if (access & ACCESS_NON_UNIFORM) {
      nir_def *addr = nir_iadd(b, table_addr(b, args), nir_u2u64(b, offset));
      return nir_load_global(b, 4, 32, addr, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER, .align_mul = 16);
   }
   return ac_nir_load_smem(b, 4, table_addr(b, args), offset, 16, 0);
}

/* Image (8 dwords) or sampler (4 dwords) descriptor of a texture/sampler/image variable. */
static nir_def *
load_deref_desc(nir_builder *b, const struct ps4n_args *args, nir_deref_instr *deref, unsigned dwords)
{
   nir_def *index = NULL;
   while (deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type != nir_deref_type_array) {
         fail("unexpected deref of a descriptor variable");
      }
      nir_def *tmp = nir_imul_imm(b, deref->arr.index.ssa, MAX2(glsl_get_aoa_size(deref->type), 1));
      index = index ? nir_iadd(b, index, tmp) : tmp;
      deref = nir_deref_instr_parent(deref);
   }
   nir_variable *var = deref->var;
   if (var->data.descriptor_set == 1 && var->data.binding < MAX_BINDING && index) {
      /* A list of images: the slot holds its address. The number came from a scalar register, so one per wave. */
      nir_def *at = ac_nir_load_smem(b, 2, table_addr(b, args), nir_imm_int(b, SLOT_AT(var->data.binding)), 8, 0);
      index = nir_read_first_invocation(b, index);
      return ac_nir_load_smem(b, dwords, nir_pack_64_2x32(b, at), nir_imul_imm(b, index, SLOT), dwords * 4, 0);
   }
   if (var->data.descriptor_set != 0 || var->data.binding >= MAX_BINDING) {
      fail("set %u binding %u not in the table", var->data.descriptor_set, var->data.binding);
   }
   nir_def *offset = nir_imm_int(b, SLOT_AT(var->data.binding));
   if (index)
      offset = nir_iadd(b, offset, nir_imul_imm(b, index, SLOT));
   /* Non-uniform indices were turned into waterfall loops by nir_lower_non_uniform_access,
    * so the offset is uniform here, as ACO needs descriptors in SGPRs. */
   return ac_nir_load_smem(b, dwords, table_addr(b, args), offset, dwords * 4, 0);
}

static bool
lower_descriptors_tex(nir_builder *b, const struct ps4n_args *args, nir_tex_instr *tex)
{
   b->cursor = nir_before_instr(&tex->instr);
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF || tex->op == nir_texop_fragment_mask_fetch_amd ||
       nir_tex_instr_src_index(tex, nir_tex_src_plane) >= 0) {
      fail("texel buffers, FMASK and planar images are not handled");
   }
   bool progress = false;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      switch (tex->src[i].src_type) {
      case nir_tex_src_texture_deref: {
         nir_def *image = load_deref_desc(b, args, nir_src_as_deref(tex->src[i].src), 8);
         if (tex->op == nir_texop_descriptor_amd) {
            nir_def_replace(&tex->def, image);
            return true;
         }
         tex->src[i].src_type = nir_tex_src_texture_handle;
         nir_src_rewrite(&tex->src[i].src, image);
         progress = true;
         break;
      }
      case nir_tex_src_sampler_deref:
         tex->src[i].src_type = nir_tex_src_sampler_handle;
         nir_src_rewrite(&tex->src[i].src, load_deref_desc(b, args, nir_src_as_deref(tex->src[i].src), 4));
         progress = true;
         break;
      default:
         break;
      }
   }
   return progress;
}

static bool
lower_descriptors_intrin(nir_builder *b, nir_intrinsic_instr *intrin, const struct ps4n_args *args)
{
   b->cursor = nir_before_instr(&intrin->instr);

   switch (intrin->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      if (nir_intrinsic_desc_set(intrin) != 0) {
         fail("descriptor set %u (only set 0)", nir_intrinsic_desc_set(intrin));
      }
      if (nir_intrinsic_binding(intrin) >= MAX_BINDING) {
         fail("binding %u >= %u", nir_intrinsic_binding(intrin), MAX_BINDING);
      }
      nir_def *off = nir_iadd_imm(b, nir_imul_imm(b, intrin->src[0].ssa, SLOT), SLOT_AT(nir_intrinsic_binding(intrin)));
      nir_def_replace(&intrin->def, nir_vec3(b, nir_imm_int(b, 0), off, nir_imm_int(b, SLOT)));
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex: {
      nir_def *off = nir_channel(b, intrin->src[0].ssa, 1);
      nir_def *stride = nir_channel(b, intrin->src[0].ssa, 2);
      off = nir_iadd(b, off, nir_imul(b, intrin->src[1].ssa, stride));
      nir_def_replace(&intrin->def, nir_vector_insert_imm(b, intrin->src[0].ssa, off, 1));
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor:
      nir_def_replace(&intrin->def, nir_vector_insert_imm(b, intrin->src[0].ssa, nir_imm_int(b, 0), 2));
      return true;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      nir_src_rewrite(&intrin->src[0], load_desc(b, args, intrin->src[0].ssa,
                                                 nir_intrinsic_has_access(intrin) ? nir_intrinsic_access(intrin) : 0));
      return true;
   case nir_intrinsic_store_ssbo:
      nir_src_rewrite(&intrin->src[1], load_desc(b, args, intrin->src[1].ssa, nir_intrinsic_access(intrin)));
      return true;
   case nir_intrinsic_ssbo_descriptor_amd:
      nir_def_replace(&intrin->def, load_desc(b, args, intrin->src[0].ssa, nir_intrinsic_access(intrin)));
      return true;
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_descriptor_amd: {
      nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
      if (glsl_get_sampler_dim(deref->type) == GLSL_SAMPLER_DIM_BUF) {
         fail("texel buffer images are not handled");
      }
      nir_def *desc = load_deref_desc(b, args, deref, 8);
      if (intrin->intrinsic == nir_intrinsic_image_deref_descriptor_amd)
         nir_def_replace(&intrin->def, desc);
      else
         nir_rewrite_image_intrinsic(intrin, desc, nir_image_intrinsic_type_bindless);
      return true;
   }
   case nir_intrinsic_load_num_workgroups: {
      /* The table names the arguments of an indirect dispatch, or holds the three numbers itself. Read in two pieces:
       * four dwords could reach past the end of the game's buffer. */
      nir_def *t = table_addr(b, args);
      nir_def *ptr = nir_pack_64_2x32(b, ac_nir_load_smem(b, 2, t, nir_imm_int(b, NUMWG_OFFSET), 4, 0));
      nir_def *at = nir_bcsel(b, nir_ieq_imm(b, ptr, 0), nir_iadd_imm(b, t, NUMWG_OFFSET + 8), ptr);
      nir_def *xy = ac_nir_load_smem(b, 2, at, nir_imm_int(b, 0), 4, 0);
      nir_def *z = ac_nir_load_smem(b, 1, at, nir_imm_int(b, 8), 4, 0);
      nir_def *v = nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1), z);
      nir_def_replace(&intrin->def, intrin->def.bit_size == 64 ? nir_u2u64(b, v) : v);
      return true;
   }
   case nir_intrinsic_load_push_constant: {
      if (intrin->def.bit_size != 32) {
         fail("%u-bit push constant load", intrin->def.bit_size);
      }
      nir_def *off = nir_iadd_imm(b, intrin->src[0].ssa, PUSH_OFFSET + nir_intrinsic_base(intrin));
      nir_def_replace(&intrin->def, ac_nir_load_smem(b, intrin->def.num_components, table_addr(b, args), off, 4, 0));
      return true;
   }
   default:
      return false;
   }
}

static bool
lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type == nir_instr_type_tex)
      return lower_descriptors_tex(b, data, nir_instr_as_tex(instr));
   if (instr->type == nir_instr_type_intrinsic)
      return lower_descriptors_intrin(b, nir_instr_as_intrinsic(instr), data);
   return false;
}

/* RADV's unlinked IO slot layout; LS/HS/TES and PS4 parameter numbers agree through this mapping. */
static unsigned
ps4_map_io_driver_location(unsigned semantic)
{
   if ((semantic >= VARYING_SLOT_PATCH0 && semantic < VARYING_SLOT_TESS_MAX) ||
       semantic == VARYING_SLOT_TESS_LEVEL_INNER || semantic == VARYING_SLOT_TESS_LEVEL_OUTER)
      return ac_shader_io_get_unique_index_patch(semantic);
   switch (semantic) {
   case VARYING_SLOT_POS: return 0;
   case VARYING_SLOT_CLIP_DIST0: return 1;
   case VARYING_SLOT_CLIP_DIST1: return 2;
   case VARYING_SLOT_PSIZ: return 3;
   default:
      if (semantic >= VARYING_SLOT_VAR0 && semantic <= VARYING_SLOT_VAR31)
         return 4 + (semantic - VARYING_SLOT_VAR0);
      fail("IO slot %u is not in the ABI yet", semantic);
   }
}

static unsigned
ps4_unlinked_io_last_bit(uint64_t mask)
{
   uint64_t mapped = 0;
   u_foreach_bit64 (slot, mask)
      mapped |= BITFIELD64_BIT(ps4_map_io_driver_location(slot));
   return util_last_bit64(mapped);
}

struct tess_ctx {
   uint32_t num_patches, lds_stride, mem_stride, patch_data_offset, num_tcs_mem_outputs;
   uint32_t patch_vertices_in, tess_vertices_out, primitive_mode, lds_total;
   bool tes_reads_tf;
};
struct tess_abi_state {
   struct ps4n_args *args;
   const struct tess_ctx *tc;
};

static nir_def *
load_tess_ring_desc(nir_builder *b, const struct ps4n_args *args, bool merged, unsigned ring)
{
   struct ac_arg arg = merged ? args->ac.ring_offsets : args->rings;
   if (!arg.used)
      fail("ring arg unused (merged=%d stage=%d idx=%d)", merged, b->shader->info.stage, arg.arg_index);
   nir_def *va = ac_nir_load_arg(b, &args->ac, arg);
   va = nir_pack_64_2x32_split(b, nir_channel(b, va, 0), nir_channel(b, va, 1));
   return ac_nir_load_smem(b, 4, va, nir_imm_int(b, ring * 16u), 4, ACCESS_CAN_SPECULATE);
}

static bool
lower_tess_abi_instr(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   struct tess_abi_state *st = data;
   const struct tess_ctx *tc = st->tc;
   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *repl = NULL;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_ring_tess_factors_amd:
      repl = load_tess_ring_desc(b, st->args, b->shader->info.stage != MESA_SHADER_TESS_EVAL, 5);
      break;
   case nir_intrinsic_load_ring_tess_offchip_amd:
      repl = load_tess_ring_desc(b, st->args, b->shader->info.stage != MESA_SHADER_TESS_EVAL, 6);
      break;
   case nir_intrinsic_load_tcs_num_patches_amd:
      repl = nir_imm_int(b, tc->num_patches);
      break;
   case nir_intrinsic_load_tcs_tess_levels_to_tes_amd:
      repl = nir_imm_bool(b, tc->tes_reads_tf);
      break;
   case nir_intrinsic_load_tcs_primitive_mode_amd:
      repl = nir_imm_int(b, tc->primitive_mode);
      break;
   case nir_intrinsic_load_patch_vertices_in:
      repl = nir_imm_int(b, b->shader->info.stage == MESA_SHADER_TESS_CTRL ? tc->patch_vertices_in : tc->tess_vertices_out);
      break;
   case nir_intrinsic_load_lshs_vertex_stride_amd:
      repl = nir_imm_int(b, tc->lds_stride);
      break;
   case nir_intrinsic_load_tcs_mem_attrib_stride:
      repl = nir_imm_int(b, tc->mem_stride);
      break;
   case nir_intrinsic_load_hs_out_patch_data_offset_amd:
      repl = nir_imm_int(b, tc->patch_data_offset);
      break;
   default:
      return false;
   }
   nir_def_replace(&intrin->def, repl);
   return true;
}

/* Legacy geometry (merged ES+GS on gfx10 + separate GS copy shader on HW VS). */
#define PS4_RING_ESGS_VS 1u
#define PS4_RING_ESGS_GS 2u
#define PS4_RING_GSVS_VS 3u
#define PS4_RING_GSVS_GS 4u

struct geom_ctx {
   unsigned esgs_itemsize; /* bytes */
   unsigned vertices_in, vertices_out, invocations;
   unsigned input_prim, output_prim;
   uint64_t es_outputs_written, gs_inputs_read, gs_outputs_written;
   uint8_t param_offsets[VARYING_SLOT_MAX];
   unsigned num_params;
   uint32_t clip_dist_mask, cull_dist_mask;
   unsigned es_vgpr_comp_cnt, gs_vgpr_comp_cnt;
   bool es_uses_instance_id, gs_uses_invocation_id, gs_uses_prim_id;
   ac_legacy_gs_subgroup_info subgroup;
   uint8_t num_components_per_stream[4];
   unsigned lds_size;
};

struct geom_abi_state {
   const struct ps4n_args *args;
   const struct geom_ctx *gc;
   bool copy;
   nir_def *gsvs_ring[4];
};

static bool
geom_esgs_slot_supported(unsigned slot)
{
   return slot == VARYING_SLOT_POS || slot == VARYING_SLOT_CLIP_DIST0 || slot == VARYING_SLOT_CLIP_DIST1 ||
          slot == VARYING_SLOT_PSIZ || (slot >= VARYING_SLOT_VAR0 && slot <= VARYING_SLOT_VAR31);
}

/* What a vertex says beside its position (the "misc" export): point size, layer and viewport of its primitive. */
static bool
misc_slot(unsigned slot)
{
   return slot == VARYING_SLOT_PSIZ || slot == VARYING_SLOT_LAYER || slot == VARYING_SLOT_VIEWPORT;
}

/* The same as bits 16-19 of PA_CL_VS_OUT_CNTL. */
static unsigned
misc_exports(uint64_t written)
{
   return (written & VARYING_BIT_PSIZ ? 1 : 0) | (written & VARYING_BIT_LAYER ? 4 : 0) | (written & VARYING_BIT_VIEWPORT ? 8 : 0);
}

static bool
geom_gs_param_slot(unsigned slot)
{
   return (slot >= VARYING_SLOT_VAR0 && slot <= VARYING_SLOT_VAR31) || slot == VARYING_SLOT_LAYER ||
          slot == VARYING_SLOT_VIEWPORT || slot == VARYING_SLOT_PRIMITIVE_ID;
}

static unsigned
geom_compact_slot(unsigned slot, uint64_t mask)
{
   if (slot >= 64)
      fail("geometry IO slot %u is not handled yet", slot);
   return util_bitcount64(mask & BITFIELD64_MASK(slot));
}

static uint32_t
geom_desc_stride(unsigned stride)
{
   return (stride & 0x3fffu) << 16;
}

static nir_def *
load_geom_ring_desc(nir_builder *b, const struct ps4n_args *args, unsigned ring)
{
   if (!args->ac.ring_offsets.used)
      fail("geometry ring offsets arg is unused");
   nir_def *ring_offsets = ac_nir_load_arg(b, &args->ac, args->ac.ring_offsets);
   ring_offsets = nir_pack_64_2x32_split(b, nir_channel(b, ring_offsets, 0), nir_channel(b, ring_offsets, 1));
   return ac_nir_load_smem(b, 4, ring_offsets, nir_imm_int(b, ring * 16u), 4, ACCESS_CAN_SPECULATE);
}

static nir_def *
geom_load_gsvs_ring_desc(nir_builder *b, const struct ps4n_args *args, const struct geom_ctx *gc,
                         unsigned stream_id)
{
   nir_def *ring = load_geom_ring_desc(b, args, PS4_RING_GSVS_GS);
   unsigned stream_offset = 0, stride = 0;
   for (unsigned i = 0; i <= stream_id; i++) {
      stride = 4u * (uint32_t)gc->num_components_per_stream[i] * gc->vertices_out;
      if (i < stream_id)
         stream_offset += stride * 64u;
   }
   if (stride >= (1u << 14))
      fail("GSVS stride %u does not fit the gfx10 descriptor field", stride);
   if (stream_offset) {
      nir_def *addr = nir_pack_64_2x32_split(b, nir_channel(b, ring, 0), nir_channel(b, ring, 1));
      addr = nir_iadd_imm(b, addr, stream_offset);
      ring = nir_vector_insert_imm(b, ring, nir_unpack_64_2x32_split_x(b, addr), 0);
      ring = nir_vector_insert_imm(b, ring, nir_unpack_64_2x32_split_y(b, addr), 1);
   }
   ring = nir_vector_insert_imm(b, ring, nir_ior_imm(b, nir_channel(b, ring, 1), geom_desc_stride(stride)), 1);
   return nir_vector_insert_imm(b, ring, nir_imm_int(b, 64), 2);
}

static bool
lower_geom_abi_instr(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   struct geom_abi_state *st = data;
   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *repl = NULL;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_esgs_vertex_stride_amd:
      repl = nir_imm_int(b, st->gc->esgs_itemsize / 4);
      break;
   case nir_intrinsic_load_ring_esgs_amd:
      repl = load_geom_ring_desc(b, st->args, b->shader->info.stage == MESA_SHADER_GEOMETRY ? PS4_RING_ESGS_GS
                                                                                            : PS4_RING_ESGS_VS);
      break;
   case nir_intrinsic_load_ring_gsvs_amd:
      if (st->copy) {
         repl = load_geom_ring_desc(b, st->args, PS4_RING_GSVS_VS);
      } else {
         const unsigned stream = nir_intrinsic_stream_id(intrin);
         if (!st->gsvs_ring[stream])
            fail("GSVS ring stream %u was not preloaded", stream);
         repl = st->gsvs_ring[stream];
      }
      break;
   default:
      return false;
   }
   nir_def_replace(&intrin->def, repl);
   return true;
}

static unsigned type_size_vec4(const struct glsl_type *type, bool bindless);

static void
lower_geom_io_shader(nir_shader *sh)
{
   NIR_PASS(_, sh, nir_lower_array_deref_of_vec, nir_var_shader_in | nir_var_shader_out, NULL,
            nir_lower_direct_array_deref_of_vec_load | nir_lower_indirect_array_deref_of_vec_load |
               nir_lower_direct_array_deref_of_vec_store | nir_lower_indirect_array_deref_of_vec_store);
   NIR_PASS(_, sh, nir_lower_io, nir_var_shader_in | nir_var_shader_out, type_size_vec4,
            nir_lower_io_lower_64bit_to_32 | nir_lower_io_use_interpolated_input_intrinsics);
   sh->info.io_lowered = true;
   NIR_PASS(_, sh, nir_opt_constant_folding);
   NIR_PASS(_, sh, nir_opt_dce);
   NIR_PASS(_, sh, nir_remove_dead_variables, nir_var_shader_in | nir_var_shader_out, NULL);
   NIR_PASS(_, sh, nir_lower_io_to_scalar, nir_var_shader_in | nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, sh, nir_opt_copy_prop);
   NIR_PASS(_, sh, nir_opt_constant_folding);
   nir_shader_gather_info(sh, nir_shader_get_entrypoint(sh));
}

static bool
check_supported(nir_builder *b, nir_instr *instr, void *data)
{
   (void)b;
   (void)data;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
      const char *name = nir_intrinsic_infos[intrin->intrinsic].name;
      if (strstr(name, "bindless")) {
         fail("%s is not handled", name);
      }
   }
   return false;
}

/* RADV's: a waterfall loop only for the descriptor index, not for whole vectors. */
static nir_component_mask_t
non_uniform_access_callback(const nir_src *src, void *_)
{
   (void)_;
   if (src->ssa->num_components == 1)
      return 0x1;
   return nir_chase_binding(*src).success ? 0x2 : 0x3;
}

/* ------------------------------------------------------------------------------------------ */
/* NIR passes, after RADV's compute path.                                                      */

static uint8_t
vectorize_vec2_16bit(const nir_instr *instr, const void *_)
{
   if (instr->type != nir_instr_type_alu)
      return 0;
   return nir_instr_as_alu(instr)->def.bit_size == 16 ? 2 : 1;
}

static void
optimize(nir_shader *s)
{
   bool progress;
   NIR_PASS(_, s, nir_lower_alu_width, vectorize_vec2_16bit, NULL);
   NIR_PASS(_, s, nir_opt_fp_math_ctrl);
   /* The passes of radv_optimize_nir, and as there a pass that found nothing runs again only after another one changed
    * something. Unlike there the dear ones that seldom find anything (upper bounds, variables, loops) wait until the
    * others are done: each round of theirs would otherwise cost as much as the rest (2026-12-27: 60 large shaders,
    * nir_opt_uub 538 runs, 121 of use). */
   struct set *skip = _mesa_pointer_set_create(NULL);
   do {
      NIR_LOOP_PASS(_, skip, s, nir_split_array_vars, nir_var_function_temp);
      NIR_LOOP_PASS(_, skip, s, nir_shrink_vec_array_vars, nir_var_function_temp | nir_var_mem_shared);
      NIR_LOOP_PASS(_, skip, s, nir_opt_copy_prop_vars);
      NIR_LOOP_PASS(_, skip, s, nir_opt_dead_write_vars);
      do {
         progress = false;
         NIR_LOOP_PASS(_, skip, s, nir_lower_phis_to_scalar, ac_nir_lower_phis_to_scalar_cb, NULL);
         NIR_LOOP_PASS(progress, skip, s, nir_opt_copy_prop);
         NIR_LOOP_PASS(progress, skip, s, nir_opt_remove_phis);
         NIR_LOOP_PASS(progress, skip, s, nir_opt_dce);
         NIR_LOOP_PASS(progress, skip, s, nir_opt_dead_cf);
         NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, s, nir_opt_loop);
         NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, s, nir_opt_if, nir_opt_if_optimize_phi_true_false);
         NIR_LOOP_PASS(progress, skip, s, nir_opt_cse);
         nir_opt_peephole_select_options peephole = {
            .limit = 8, .indirect_load_ok = true, .expensive_alu_ok = true, .discard_ok = true};
         NIR_LOOP_PASS(progress, skip, s, nir_opt_peephole_select, &peephole);
         NIR_LOOP_PASS(progress, skip, s, nir_opt_constant_folding);
         NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, s, nir_opt_algebraic);
      } while (progress);
      NIR_LOOP_PASS(progress, skip, s, nir_split_array_vars, nir_var_function_temp);
      NIR_LOOP_PASS(progress, skip, s, nir_shrink_vec_array_vars, nir_var_function_temp | nir_var_mem_shared);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_copy_prop_vars);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_dead_write_vars);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_uub, &(nir_opt_uub_options){0});
      NIR_LOOP_PASS(progress, skip, s, nir_opt_intrinsics);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_phi_to_bool);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_phi_precision);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_undef);
      if (s->options->max_unroll_iterations) {
         bool unrolled = false;
         NIR_LOOP_PASS_NOT_IDEMPOTENT(unrolled, skip, s, nir_opt_loop_unroll);
         if (unrolled) {
            progress = true;
            NIR_LOOP_PASS(_, skip, s, nir_opt_remove_phis);
         }
      }
   } while (progress);
   _mesa_set_destroy(skip, NULL);
   NIR_PASS(_, s, nir_opt_shrink_vectors, true);
   NIR_PASS(_, s, nir_remove_dead_variables, nir_var_function_temp | nir_var_mem_shared, NULL);
   /* radv_shader.c:245-246, before nir_opt_move. */
   if (s->info.stage == MESA_SHADER_FRAGMENT && s->info.fs.uses_discard)
      NIR_PASS(_, s, nir_opt_move_discards_to_top);
   NIR_PASS(_, s, nir_opt_move, nir_move_load_ubo);
}

static void
optimize_algebraic(nir_shader *s, enum amd_gfx_level gfx_level)
{
   bool progress = true;
   struct set *skip = _mesa_pointer_set_create(NULL);
   while (progress) {
      progress = false;
      NIR_LOOP_PASS(_, skip, s, nir_opt_copy_prop);
      NIR_LOOP_PASS(_, skip, s, nir_opt_dce);
      NIR_LOOP_PASS(_, skip, s, nir_opt_constant_folding);
      NIR_LOOP_PASS(_, skip, s, nir_opt_cse);
      nir_opt_peephole_select_options peephole = {
         .limit = 8, .indirect_load_ok = true, .expensive_alu_ok = true, .discard_ok = true};
      NIR_LOOP_PASS(progress, skip, s, nir_opt_peephole_select, &peephole);
      NIR_LOOP_PASS(_, skip, s, nir_opt_undef);
      NIR_LOOP_PASS(_, skip, s, nir_opt_phi_to_bool);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_remove_phis);
      NIR_LOOP_PASS(progress, skip, s, nir_opt_dead_cf);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, s, nir_opt_algebraic);
   }
   _mesa_set_clear(skip, NULL);
   const nir_opt_offsets_options offsets = {
      .uniform_max = 0,
      .buffer_max = ~0,
      .shared_max = UINT16_MAX,
      .shared_atomic_max = UINT16_MAX,
      .allow_offset_wrap_cb = ac_nir_allow_offset_wrap_cb,
      .cb_data = &gfx_level,
   };
   NIR_PASS(_, s, nir_opt_offsets, &offsets);
   NIR_PASS(_, s, nir_opt_reassociate_for_fma);
   bool more = true;
   while (more) {
      more = false;
      NIR_LOOP_PASS_NOT_IDEMPOTENT(more, skip, s, nir_opt_algebraic_late);
      NIR_LOOP_PASS(_, skip, s, nir_opt_constant_folding);
      NIR_LOOP_PASS(_, skip, s, nir_opt_copy_prop);
      NIR_LOOP_PASS(_, skip, s, nir_opt_dce);
      NIR_LOOP_PASS(_, skip, s, nir_opt_cse);
   }
   _mesa_set_destroy(skip, NULL);
   NIR_PASS(_, s, nir_opt_uadd_carry, 32 | 64);
}

/* A register read relative to M0 (V_MOVRELS_B32) reaches NIR as a chain: x == 47 ? v47 : x == 46 ? v46 : ... : v0, two
 * scalar instructions and a select for every register it might read, although the index is one for all lanes. This finds
 * such chains by their shape alone and reads the element with the hardware's own relative addressing: vectors of 16
 * registers, made before the innermost loops whose values they do not use. The result is the same for every x. */
#define MR_MIN 6
#define MR_MAX 128

static bool
mr_link(nir_def *d, nir_scalar *x, uint32_t *k, nir_scalar *then_v, nir_scalar *else_v)
{
   nir_scalar s = nir_get_scalar(d, 0);
   if (d->num_components != 1 || d->bit_size != 32 || !nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_bcsel)
      return false;
   nir_scalar c = nir_scalar_chase_alu_src(s, 0);
   if (!nir_scalar_is_alu(c))
      return false;
   const nir_op op = nir_scalar_alu_op(c);
   if (op != nir_op_ieq && op != nir_op_ine)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(c, 0), b = nir_scalar_chase_alu_src(c, 1);
   if (nir_scalar_is_const(a)) {
      nir_scalar t = a;
      a = b, b = t;
   }
   if (!nir_scalar_is_const(b) || nir_scalar_is_const(a) || a.def->bit_size != 32)
      return false;
   *x = a, *k = nir_scalar_as_uint(b);
   *then_v = nir_scalar_chase_alu_src(s, op == nir_op_ieq ? 1 : 2);
   *else_v = nir_scalar_chase_alu_src(s, op == nir_op_ieq ? 2 : 1);
   return true;
}

static bool
mr_inside(const nir_block *b, const nir_loop *loop)
{
   for (const nir_cf_node *n = &b->cf_node; n; n = n->parent)
      if (n == &loop->cf_node)
         return true;
   return false;
}

static nir_def *
mr_vector(nir_builder *b, nir_scalar *v, unsigned n) /* the vector, as far out of the loops as its values allow */
{
   const nir_cursor at = b->cursor;
   nir_loop *out = NULL;
   for (nir_cf_node *c = nir_cursor_current_block(at)->cf_node.parent; c; c = c->parent) {
      if (c->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(c);
      bool uses = false;
      for (unsigned i = 0; i < n; i++)
         uses |= !nir_scalar_is_const(v[i]) && mr_inside(nir_def_block(v[i].def), loop);
      if (uses)
         break;
      out = loop;
   }
   if (out)
      b->cursor = nir_before_cf_node(&out->cf_node);
   nir_scalar w[16];
   for (unsigned i = 0; i < n; i++) /* a constant may be defined later than here */
      w[i] = nir_scalar_is_const(v[i]) ? nir_get_scalar(nir_imm_int(b, nir_scalar_as_uint(v[i])), 0) : v[i];
   nir_def *vec = nir_vec_scalars(b, w, n);
   if (out)
      b->cursor = at;
   return vec;
}

/* A loop that does nothing but read one word until it has the value this wave waits for: the turn of DS_ORDERED_COUNT.
 * Hundreds of waves asking for the same word as fast as they can stand in line before the wave whose turn it is, and
 * the barrier inside throws the first two cache levels away at every try (God of War: 8 ms for 735 groups). The
 * barrier moves behind the loop, and a wave sleeps the longer the further away its turn is: handing over takes two
 * trips to the second-level cache, more than the 128 clocks a place counts for here, so none sleeps through its turn. */
static bool
opt_spin(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_safe(block, impl) {
      nir_cf_node *parent = block->cf_node.parent;
      if (!parent || parent->type != nir_cf_node_loop || nir_loop_first_block(nir_cf_node_as_loop(parent)) != block)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(parent);
      nir_if *nif = nir_block_get_following_if(block);
      if (!nif || nir_cf_node_next(&nif->cf_node) != &nir_loop_last_block(loop)->cf_node ||
          nir_loop_has_continue_construct(loop) || !exec_list_is_empty(&nir_loop_last_block(loop)->instr_list))
         continue;
      nir_intrinsic_instr *load = NULL, *barrier = NULL;
      nir_alu_instr *cmp = NULL;
      bool other = false;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_ssbo && !load && in->def.num_components == 1 && in->def.bit_size == 32 &&
                (nir_intrinsic_access(in) & ACCESS_ATOMIC))
               load = in;
            else if (in->intrinsic == nir_intrinsic_barrier && !barrier && nir_intrinsic_execution_scope(in) == SCOPE_NONE)
               barrier = in;
            else
               other = true;
         } else if (instr->type == nir_instr_type_alu && !cmp) {
            cmp = nir_instr_as_alu(instr);
         } else if (instr->type != nir_instr_type_load_const) {
            other = true;
         }
      }
      if (other || !load || !cmp || cmp->op != nir_op_ieq || nif->condition.ssa != &cmp->def)
         continue;
      const int got = cmp->src[0].src.ssa == &load->def ? 0 : cmp->src[1].src.ssa == &load->def ? 1 : -1;
      nir_block *yes = nir_if_first_then_block(nif), *no = nir_if_first_else_block(nif);
      if (got < 0 || nir_if_last_then_block(nif) != yes || nir_if_last_else_block(nif) != no || !exec_list_is_empty(&no->instr_list) ||
          nir_block_last_instr(yes) != nir_block_first_instr(yes) || !nir_block_ends_in_break(yes))
         continue;
      if (barrier) {
         nir_instr_remove(&barrier->instr);
         nir_instr_insert(nir_after_cf_node_and_phis(&loop->cf_node), &barrier->instr);
      }
      b.cursor = nir_after_block(no);
      nir_def *want = nir_ssa_for_alu_src(&b, cmp, 1 - got);
      nir_def *n = nir_umin_imm(&b, nir_iand_imm(&b, nir_iadd_imm(&b, nir_isub(&b, want, &load->def), -1), 2047), 63);
      for (unsigned bit = 32; bit; bit >>= 1) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, n, bit), 0));
         nir_sleep_amd(&b, .base = bit * 2);
         nir_pop_if(&b, NULL);
      }
      progress = true;
      break;
   }
   return nir_progress(progress, impl, nir_metadata_none);
}

static bool
opt_movrels(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   bool progress = false;
   nir_divergence_analysis(s);
   nir_builder b = nir_builder_create(impl);
   struct set *done = _mesa_pointer_set_create(NULL);
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         if (instr->type != nir_instr_type_alu || _mesa_set_search(done, instr))
            continue;
         nir_alu_instr *root = nir_instr_as_alu(instr);
         if (root->op != nir_op_bcsel)
            continue;
         nir_scalar x, x1, t, e, at[MR_MAX];
         bool have[MR_MAX] = {0};
         uint32_t k, lo = UINT32_MAX, hi = 0, links = 0;
         nir_def *d = &root->def;
         nir_instr *chain[MR_MAX];
         /* First the range of the constants, then the values. */
         for (; links < MR_MAX && mr_link(d, &x1, &k, &t, &e); links++) {
            if (links && (x1.def != x.def || x1.comp != x.comp))
               break;
            if (MAX2(hi, k) - MIN2(lo, k) >= MR_MAX)
               break;
            x = x1, lo = MIN2(lo, k), hi = MAX2(hi, k);
            chain[links] = nir_def_instr(d);
            if (e.comp != 0) {
               links++;
               break;
            }
            d = e.def;
         }
         if (links < MR_MIN || x.def->divergent)
            continue;
         if (lo == 1) /* what is left over at the end belongs to 0 */
            lo = 0;
         nir_scalar rest = e;
         d = &root->def;
         for (unsigned i = 0; i < links; i++) {
            mr_link(d, &x1, &k, &t, &e);
            if (!have[k - lo])
               have[k - lo] = true, at[k - lo] = t;
            rest = e, d = e.def;
         }
         const unsigned n = hi - lo + 1;
         if (n > links * 2)
            continue;
         for (unsigned i = 0; i < n; i++)
            if (!have[i])
               at[i] = rest;
         for (unsigned i = 0; i < links; i++)
            _mesa_set_add(done, chain[i]);
         b.cursor = nir_before_instr(instr);
         nir_def *index = nir_mov_scalar(&b, x);
         if (lo)
            index = nir_iadd_imm(&b, index, -(int64_t)lo);
         const unsigned width = n > 8 ? 16 : 8;
         nir_def *low = nir_iand_imm(&b, index, width - 1); /* never a register outside the vector */
         nir_def *res = NULL;
         /* Down from the highest group; an index past the end gives the chain's last value. */
         for (int g = (int)(n - 1) / 16; g >= 0; g--) {
            const unsigned size = MIN2(n - g * 16, 16);
            nir_scalar v[16];
            for (unsigned i = 0; i < width; i++)
               v[i] = i < size ? at[g * 16 + i] : rest;
            nir_def *in = nir_ult_imm(&b, index, n);
            nir_def *el = size == 1 ? nir_mov_scalar(&b, v[0]) : nir_movrels_amd(&b, mr_vector(&b, v, width), low);
            if (!res)
               res = nir_bcsel(&b, in, el, nir_mov_scalar(&b, rest));
            else
               res = nir_bcsel(&b, nir_ult_imm(&b, index, (g + 1) * 16), el, res);
         }
         nir_def_rewrite_uses(&root->def, res);
         progress = true;
      }
   }
   _mesa_set_destroy(done, NULL);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   uint32_t comp_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false);
}

/* Clip/cull distance components written (radv_shader_info.c, gather_info_output_decl). */
struct clip_masks {
   unsigned clip, cull, clip_array_size;
};

static bool
gather_clip_masks(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   struct clip_masks *cm = data;
   if (intrin->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intrin);
   if (sem.location != VARYING_SLOT_CLIP_DIST0 && sem.location != VARYING_SLOT_CLIP_DIST1)
      return false;
   const unsigned base = (sem.location == VARYING_SLOT_CLIP_DIST1 ? 4 : 0) + nir_intrinsic_component(intrin);
   const unsigned w = nir_intrinsic_write_mask(intrin) << base;
   cm->clip |= w & BITFIELD_MASK(cm->clip_array_size);
   cm->cull |= w & ~BITFIELD_MASK(cm->clip_array_size);
   return false;
}

/* Our ABI has no base vertex, start instance or draw id in the shader: the hardware ids are the PS4's. */
static bool
lower_draw_params(nir_builder *b, nir_intrinsic_instr *intrin, void *_)
{
   (void)_;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id:
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def_replace(&intrin->def, nir_imm_int(b, 0));
      return true;
   case nir_intrinsic_load_is_indexed_draw:
      fail("is_indexed_draw is not in the ABI");
   default:
      return false;
   }
}

/* PS: what the shader reads, as radv_nir_shader_info_pass gathers it, for SPI_PS_INPUT_ENA. */
struct ps_reads {
   bool persp_center, persp_centroid, persp_sample, linear_center, linear_centroid, linear_sample, pull_model;
   bool front_face, pixel_coord, sample_id, sample_mask_in, other;
   unsigned frag_coord_mask;
};

static bool
gather_ps_reads(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   (void)b;
   struct ps_reads *r = data;
   switch (in->intrinsic) {
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset: {
      const bool center = in->intrinsic == nir_intrinsic_load_barycentric_pixel ||
                          in->intrinsic == nir_intrinsic_load_barycentric_at_sample ||
                          in->intrinsic == nir_intrinsic_load_barycentric_at_offset;
      const bool centroid = in->intrinsic == nir_intrinsic_load_barycentric_centroid;
      if (in->intrinsic == nir_intrinsic_load_barycentric_at_sample)
         r->other = true; /* needs sample positions: not in the ABI */
      switch (nir_intrinsic_interp_mode(in)) {
      case INTERP_MODE_SMOOTH:
      case INTERP_MODE_NONE:
         *(center ? &r->persp_center : centroid ? &r->persp_centroid : &r->persp_sample) = true;
         break;
      case INTERP_MODE_NOPERSPECTIVE:
         *(center ? &r->linear_center : centroid ? &r->linear_centroid : &r->linear_sample) = true;
         break;
      default:
         break;
      }
      break;
   }
   case nir_intrinsic_load_frag_coord_xy:
      r->frag_coord_mask |= nir_def_components_read(&in->def);
      break;
   case nir_intrinsic_load_frag_coord_z:
      r->frag_coord_mask |= 4;
      break;
   case nir_intrinsic_load_frag_coord_w_rcp:
      r->frag_coord_mask |= 8;
      break;
   case nir_intrinsic_load_pixel_coord:
      r->pixel_coord = true;
      break;
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_front_face_fsign:
      r->front_face = true;
      break;
   case nir_intrinsic_load_sample_id:
      r->sample_id = true;
      break;
   case nir_intrinsic_load_sample_mask_in:
      r->sample_mask_in = true;
      break;
   case nir_intrinsic_load_barycentric_model:
      r->pull_model = true;
      break;
   case nir_intrinsic_load_sample_positions_amd:
   case nir_intrinsic_load_layer_id:
   case nir_intrinsic_load_frag_shading_rate:
   case nir_intrinsic_load_fully_covered:
   case nir_intrinsic_load_provoking_vtx_amd:
   case nir_intrinsic_load_rasterization_primitive_amd:
      r->other = true;
      break;
   default:
      break;
   }
   return false;
}

/* radv_compute_spi_ps_input for gfx10 (field positions of SPI_PS_INPUT_ENA). */
static unsigned
spi_ps_input(const struct ps_reads *r)
{
   unsigned v = r->persp_sample << 0 | r->persp_center << 1 | r->persp_centroid << 2 | r->pull_model << 3 |
                r->linear_sample << 4 | r->linear_center << 5 | r->linear_centroid << 6 | r->front_face << 12 |
                r->pixel_coord << 15;
   v |= (r->frag_coord_mask & 0xf) << 8; /* POS_X/Y/Z/W_FLOAT_ENA */
   if (r->sample_id)
      v |= 1u << 13; /* ANCILLARY_ENA */
   if (r->sample_mask_in)
      v |= 1u << 14; /* SAMPLE_COVERAGE_ENA */
   if ((v & (1u << 11)) && !(v & 0xf)) /* POS_W_FLOAT needs a perspective set */
      v |= 1u << 1;
   if (!(v & 0x7f) && !(v & (1u << 7)))
      v |= 1u << 7; /* LINE_STIPPLE_TEX_ENA: the cheapest way to have one interpolation set */
   return v;
}

/* ------------------------------------------------------------------------------------------ */

struct result {
   uint32_t *code;
   uint32_t code_dw, exec_size;
   struct ac_shader_config config;
   char *disasm;
};

static void
build_binary(void **priv, const aco_callback_params *p)
{
   struct result *r = *priv;
   r->code_dw = p->code_dw;
   r->exec_size = p->exec_size;
   r->config = p->config;
   r->code = malloc(p->code_dw * 4);
   memcpy(r->code, p->code, p->code_dw * 4);
   if (p->disasm_str && p->disasm_size) {
      r->disasm = malloc(p->disasm_size + 1);
      memcpy(r->disasm, p->disasm_str, p->disasm_size);
      r->disasm[p->disasm_size] = 0;
   }
}

/* The chip, queried once per process from the kernel driver (the same query RADV makes at device creation). */
static struct radeon_info gpu_info;
static int gpu_status; /* 0 not yet, 1 ok, -1 failed */
static pthread_once_t gpu_once = PTHREAD_ONCE_INIT;

static void
gpu_init(void)
{
   if (gpu_status == 1) /* given by ps4aco_set_chip_info: do not open the GPU in this process */
      return;
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   uint32_t drm_major, drm_minor;
   ac_drm_device *dev;
   if (fd < 0 || ac_drm_device_initialize(fd, false, &drm_major, &drm_minor, &dev)) {
      gpu_status = -1;
      return;
   }
   gpu_info.drm_major = drm_major;
   gpu_info.drm_minor = drm_minor;
   gpu_status = ac_query_gpu_info(fd, dev, &gpu_info, false, false) ? 1 : -1;
   ac_drm_device_deinitialize(dev);
   close(fd);
}

/* The chip query as bytes, for a process that must not open the GPU itself (libbcps_shadow.so inside the game:
 * libdrm would hand it the game's own amdgpu device). radeon_info is plain data. Returns its size, 0 on failure;
 * copies it when `size` matches. */
PS4ACO_API size_t
ps4aco_chip_info(void *out, size_t size)
{
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1)
      return 0;
   if (out && size == sizeof(gpu_info))
      memcpy(out, &gpu_info, sizeof(gpu_info));
   return sizeof(gpu_info);
}

/* Before any other call: use these bytes (from ps4aco_chip_info in another process with the same library). */
PS4ACO_API int
ps4aco_set_chip_info(const void *in, size_t size)
{
   if (size != sizeof(gpu_info) || gpu_status != 0)
      return -1;
   memcpy(&gpu_info, in, sizeof(gpu_info));
   gpu_status = 1;
   return 0;
}

PS4ACO_API int
ps4aco_chip(int *family, int *gfx_level)
{
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1)
      return -1;
   *family = (int)gpu_info.family;
   *gfx_level = (int)gpu_info.compiler_info.gfx_level;
   return 0;
}


/* Parallel surface copies.
 *
 * addrlib's gfx10 surface<->memory copies are single-threaded, and the native live path calls
 * ps4aco_surface_linearize/texture/tile for every retiled target view, compute target read and
 * compute target writeback. Split one copy into horizontal bands and run the bands on a small
 * persistent pthread pool, each worker with its own addrlib handle for the copy helpers.
 * Arrangement of the surface itself still comes from a fresh addrlib in the callers so layouts
 * keep the no-tile-swizzle rule; these handles are only used by ac_surface_copy_*. */
#define ACO_POOL_MAX 16
#define ACO_COPY_MIN_BYTES (128u * 1024u)

static pthread_mutex_t g_copy_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pool_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_pool_done = PTHREAD_COND_INITIALIZER;
static int g_pool_inited;
static int g_pool_total = 1;
static int g_pool_extra;
static pthread_t g_pool_th[ACO_POOL_MAX];
static struct ac_addrlib *g_pool_lib[ACO_POOL_MAX];
static int g_pool_stop;
static uint64_t g_pool_gen;
static int g_pool_nbands;
static int g_pool_next;
static int g_pool_remaining;
static int g_pool_fail;
static struct ac_surface_copy_region g_pool_base;
static const struct ac_surf_info *g_pool_info;
static const struct radeon_surf *g_pool_surf;
static int g_pool_to_surface;
static uint32_t g_band_y[ACO_POOL_MAX], g_band_h[ACO_POOL_MAX];
static uint8_t *g_band_host[ACO_POOL_MAX];
/* Micro-tile copy job mode for ps4aco_target_view_into: pool workers copy rows of whole 256-byte
 * micro-tiles directly between two tiled layouts, without a linear intermediate. */
static int g_pool_mtcopy;
static const uint8_t *g_mt_src;
static uint8_t *g_mt_dst;
static const uint64_t *g_mt_sbase, *g_mt_dbase;
static uint32_t g_mt_sstride, g_mt_dstride, g_mt_cols;
static uint32_t g_mt_nruns;
static uint16_t g_mt_srun[256], g_mt_drun[256], g_mt_rlen[256];
static uint32_t g_mt_npix, g_mt_bpe;
static uint8_t g_mt_ps[256], g_mt_pd[256];
static int g_mt_same;
static uint32_t g_mt_w, g_mt_h, g_mt_mw, g_mt_mh, g_mt_src_pitch, g_mt_pw, g_mt_ph;

static struct ac_addrlib *aco_thread_lib(int id)
{
   if (!g_pool_lib[id]) {
      uint64_t max_align;
      g_pool_lib[id] = ac_addrlib_create(&gpu_info, &max_align);
   }
   return g_pool_lib[id];
}

static int aco_copy_band(int id, int idx)
{
   struct ac_addrlib *lib = aco_thread_lib(id);
   if (!lib)
      return 0;
   struct ac_surface_copy_region r = g_pool_base;
   r.offset.y = g_pool_base.offset.y + g_band_y[idx];
   r.extent.height = g_band_h[idx];
   r.host_ptr = g_band_host[idx];
   if (g_pool_to_surface)
      return ac_surface_copy_mem_to_surface(lib, &gpu_info, g_pool_surf, g_pool_info, &r);
   return ac_surface_copy_surface_to_mem(lib, &gpu_info, g_pool_surf, g_pool_info, &r);
}

static inline void aco_mt_copy_run(uint8_t *d, const uint8_t *s, uint32_t n)
{
#if defined(__SSE2__)
   while (n >= 16) {
      _mm_storeu_si128((__m128i *)d, _mm_loadu_si128((const __m128i *)s));
      d += 16; s += 16; n -= 16;
   }
#endif
   if (n >= 8) { memcpy(d, s, 8); d += 8; s += 8; n -= 8; }
   if (n >= 4) { memcpy(d, s, 4); d += 4; s += 4; n -= 4; }
   if (n) memcpy(d, s, n);
}

union AcoMtTmp {
   uint8_t b[256];
   uint16_t u16[128];
   uint32_t u32[64];
   uint64_t u64[32];
#if defined(__SSE2__)
   __m128i v[16];
#endif
};

static void aco_mt_copy_row(int row)
{
   const uint8_t *src = g_mt_src;
   uint8_t *dst = g_mt_dst;
   const uint64_t *sb = g_mt_sbase + (size_t)row * g_mt_sstride;
   const uint64_t *db = g_mt_dbase + (size_t)row * g_mt_dstride;
   const uint32_t mw = g_mt_mw, mh = g_mt_mh, vw = g_mt_w, vh = g_mt_h;
   for (uint32_t x = 0; x < g_mt_cols; x++) {
      const uint8_t *sp = src + sb[x];
      uint8_t *dp = dst + db[x];
      const int edge = (x + 1) * mw > vw || ((uint32_t)row + 1) * mh > vh;
      if (g_mt_same && !edge) {
         aco_mt_copy_run(dp, sp, 256);
      } else if (edge) {
         // Last microtile row/column: copy only texels inside the view and zero the hidden padding
         // texels, matching the packed path (which leaves layout padding untouched/zero).
         union AcoMtTmp tmp;
         memset(tmp.b, 0, sizeof(tmp.b));
         const uint32_t npix = g_mt_npix, bpe = g_mt_bpe;
         const uint32_t bx = x * mw, by = (uint32_t)row * mh;
         for (uint32_t p = 0; p < npix; p++) {
            const uint32_t lx = p % mw, ly = p / mw;
            if (bx + lx < vw && by + ly < vh)
               memcpy(tmp.b + g_mt_pd[p], sp + g_mt_ps[p], bpe);
         }
         aco_mt_copy_run(dp, tmp.b, 256);
      } else {
         union AcoMtTmp tmp;
         const uint32_t npix = g_mt_npix, bpe = g_mt_bpe;
         switch (bpe) {
         case 4:
            for (uint32_t p = 0; p < npix; p++) {
               uint32_t v;
               memcpy(&v, sp + g_mt_ps[p], 4);
               tmp.u32[g_mt_pd[p] >> 2] = v;
            }
            break;
         case 8:
            for (uint32_t p = 0; p < npix; p++) {
               uint64_t v;
               memcpy(&v, sp + g_mt_ps[p], 8);
               tmp.u64[g_mt_pd[p] >> 3] = v;
            }
            break;
         case 2:
            for (uint32_t p = 0; p < npix; p++) {
               uint16_t v;
               memcpy(&v, sp + g_mt_ps[p], 2);
               tmp.u16[g_mt_pd[p] >> 1] = v;
            }
            break;
         case 1:
            for (uint32_t p = 0; p < npix; p++)
               tmp.b[g_mt_pd[p]] = sp[g_mt_ps[p]];
            break;
         case 16:
#if defined(__SSE2__)
            for (uint32_t p = 0; p < npix; p++)
               _mm_storeu_si128((__m128i *)(tmp.b + g_mt_pd[p]),
                                _mm_loadu_si128((const __m128i *)(sp + g_mt_ps[p])));
#else
            for (uint32_t p = 0; p < npix; p++)
               memcpy(tmp.b + g_mt_pd[p], sp + g_mt_ps[p], 16);
#endif
            break;
         default:
            for (uint32_t p = 0; p < npix; p++)
               memcpy(tmp.b + g_mt_pd[p], sp + g_mt_ps[p], bpe);
            break;
         }
         aco_mt_copy_run(dp, tmp.b, 256);
      }
   }
}

/* Packed linear rows -> addrlib surface, directly in 256-byte micro-tiles. The destination is written
 * with non-temporal full-line stores so callers do not need a separate clflush pass over the target BO.
 * Micro-tiles that stick out of the image get zeros there. */
static void aco_mt_linear_row(int row)
{
   const uint32_t mw = g_mt_mw, mh = g_mt_mh, npix = g_mt_npix, bpe = g_mt_bpe;
   const uint64_t pitch = g_mt_src_pitch;
   const uint8_t *src = g_mt_src + (uint64_t)row * mh * pitch;
   uint8_t *dst = g_mt_dst;
   const uint64_t *db = g_mt_dbase + (size_t)row * g_mt_dstride;
   const uint32_t rows_in = (uint32_t)(row + 1) * mh > g_mt_ph ? g_mt_ph - (uint32_t)row * mh : mh;
   const uint64_t full_pitch = pitch;
   for (uint32_t x = 0; x < g_mt_cols; x++) {
      const uint8_t *sp = src + (uint64_t)x * mw * bpe;
      uint8_t *dp = dst + db[x];
      union AcoMtTmp tmp;
      uint8_t part[256];
      uint64_t pitch = full_pitch;
      if (rows_in < mh || (x + 1) * mw > g_mt_pw) {
         const uint32_t cols_in = (x + 1) * mw > g_mt_pw ? g_mt_pw - x * mw : mw;
         memset(part, 0, sizeof(part));
         for (uint32_t ly = 0; ly < rows_in; ly++)
            memcpy(part + ly * mw * bpe, sp + ly * full_pitch, (size_t)cols_in * bpe);
         sp = part;
         pitch = (uint64_t)mw * bpe;
      }
      switch (bpe) {
      case 4:
         for (uint32_t ly = 0; ly < mh; ly++) {
            const uint8_t *rp = sp + (uint64_t)ly * pitch;
            for (uint32_t lx = 0; lx < mw; lx++) {
               uint32_t v;
               memcpy(&v, rp + lx * 4, 4);
               tmp.u32[g_mt_pd[ly * mw + lx] >> 2] = v;
            }
         }
         break;
      case 8:
         for (uint32_t p = 0; p < npix; p++) {
            const uint32_t lx = p % mw, ly = p / mw;
            uint64_t v;
            memcpy(&v, sp + (uint64_t)ly * pitch + (uint64_t)lx * 8, 8);
            tmp.u64[g_mt_pd[p] >> 3] = v;
         }
         break;
      case 2:
         for (uint32_t p = 0; p < npix; p++) {
            const uint32_t lx = p % mw, ly = p / mw;
            uint16_t v;
            memcpy(&v, sp + (uint64_t)ly * pitch + (uint64_t)lx * 2, 2);
            tmp.u16[g_mt_pd[p] >> 1] = v;
         }
         break;
      case 1:
         for (uint32_t p = 0; p < npix; p++) {
            const uint32_t lx = p % mw, ly = p / mw;
            tmp.b[g_mt_pd[p]] = sp[(uint64_t)ly * pitch + lx];
         }
         break;
      case 16:
#if defined(__SSE2__)
         for (uint32_t p = 0; p < npix; p++) {
            const uint32_t lx = p % mw, ly = p / mw;
            _mm_storeu_si128((__m128i *)(tmp.b + g_mt_pd[p]),
                             _mm_loadu_si128((const __m128i *)(sp + (uint64_t)ly * pitch +
                                                               (uint64_t)lx * 16)));
         }
#else
         for (uint32_t p = 0; p < npix; p++) {
            const uint32_t lx = p % mw, ly = p / mw;
            memcpy(tmp.b + g_mt_pd[p], sp + (uint64_t)ly * pitch + (uint64_t)lx * 16, 16);
         }
#endif
         break;
      default:
         for (uint32_t p = 0; p < npix; p++) {
            const uint32_t lx = p % mw, ly = p / mw;
            memcpy(tmp.b + g_mt_pd[p], sp + (uint64_t)ly * pitch + (uint64_t)lx * bpe, bpe);
         }
         break;
      }
#if defined(__SSE2__)
      for (int k = 0; k < 16; k++)
         _mm_stream_si128((__m128i *)(dp + k * 16), _mm_loadu_si128((const __m128i *)(tmp.b + k * 16)));
#else
      memcpy(dp, tmp.b, 256);
#endif
   }
}

/* Patch a top-left W x H region of an existing packed linear source into a tiled target surface,
 * preserving texels outside the region (edge micro-tiles keep their old raw bytes). */
static void aco_mt_patch_row(int row)
{
   const uint32_t mw = g_mt_mw, mh = g_mt_mh, bpe = g_mt_bpe;
   const uint64_t pitch = g_mt_src_pitch;
   const uint32_t pw = g_mt_pw, ph = g_mt_ph;
   const uint8_t *src = g_mt_src + (uint64_t)row * mh * pitch;
   uint8_t *dst = g_mt_dst;
   const uint64_t *db = g_mt_dbase + (size_t)row * g_mt_dstride;
   const uint32_t by = (uint32_t)row * mh;
   for (uint32_t x = 0; x < g_mt_cols; x++) {
      const uint32_t bx = x * mw;
      const int edge = bx + mw > pw || by + mh > ph;
      uint8_t *dp = dst + db[x];
      const uint8_t *sp = src + (uint64_t)bx * bpe;
      union AcoMtTmp tmp;
      if (edge)
         aco_mt_copy_run(tmp.b, dp, 256);
      switch (bpe) {
      case 4:
         for (uint32_t ly = 0; ly < mh; ly++) {
            const uint8_t *rp = sp + (uint64_t)ly * pitch;
            for (uint32_t lx = 0; lx < mw; lx++) {
               if (!edge || (bx + lx < pw && by + ly < ph)) {
                  uint32_t v;
                  memcpy(&v, rp + lx * 4, 4);
                  tmp.u32[g_mt_pd[ly * mw + lx] >> 2] = v;
               }
            }
         }
         break;
      case 8:
         for (uint32_t ly = 0; ly < mh; ly++) {
            const uint8_t *rp = sp + (uint64_t)ly * pitch;
            for (uint32_t lx = 0; lx < mw; lx++) {
               if (!edge || (bx + lx < pw && by + ly < ph)) {
                  uint64_t v;
                  memcpy(&v, rp + (uint64_t)lx * 8, 8);
                  tmp.u64[g_mt_pd[ly * mw + lx] >> 3] = v;
               }
            }
         }
         break;
      case 2:
         for (uint32_t ly = 0; ly < mh; ly++) {
            const uint8_t *rp = sp + (uint64_t)ly * pitch;
            for (uint32_t lx = 0; lx < mw; lx++) {
               if (!edge || (bx + lx < pw && by + ly < ph)) {
                  uint16_t v;
                  memcpy(&v, rp + (uint64_t)lx * 2, 2);
                  tmp.u16[g_mt_pd[ly * mw + lx] >> 1] = v;
               }
            }
         }
         break;
      case 1:
         for (uint32_t ly = 0; ly < mh; ly++) {
            const uint8_t *rp = sp + (uint64_t)ly * pitch;
            for (uint32_t lx = 0; lx < mw; lx++) {
               if (!edge || (bx + lx < pw && by + ly < ph))
                  tmp.b[g_mt_pd[ly * mw + lx]] = rp[lx];
            }
         }
         break;
      case 16:
         for (uint32_t ly = 0; ly < mh; ly++) {
            const uint8_t *rp = sp + (uint64_t)ly * pitch;
            for (uint32_t lx = 0; lx < mw; lx++) {
               if (!edge || (bx + lx < pw && by + ly < ph))
                  memcpy(tmp.b + g_mt_pd[ly * mw + lx], rp + (uint64_t)lx * 16, 16);
            }
         }
         break;
      default:
         for (uint32_t ly = 0; ly < mh; ly++) {
            const uint8_t *rp = sp + (uint64_t)ly * pitch;
            for (uint32_t lx = 0; lx < mw; lx++) {
               if (!edge || (bx + lx < pw && by + ly < ph))
                  memcpy(tmp.b + g_mt_pd[ly * mw + lx], rp + (uint64_t)lx * bpe, bpe);
            }
         }
         break;
      }
#if defined(__SSE2__)
      for (int k = 0; k < 16; k++)
         _mm_stream_si128((__m128i *)(dp + k * 16), _mm_loadu_si128((const __m128i *)(tmp.b + k * 16)));
#else
      memcpy(dp, tmp.b, 256);
#endif
   }
}

static void *aco_copy_worker(void *arg)
{
   const int id = (int)(intptr_t)arg;
   pthread_detach(pthread_self());
   pthread_mutex_lock(&g_pool_mu);
   uint64_t seen = 0;
   for (;;) {
      while (!g_pool_stop && g_pool_gen == seen)
         pthread_cond_wait(&g_pool_start, &g_pool_mu);
      if (g_pool_stop)
         break;
      seen = g_pool_gen;
      for (;;) {
         if (g_pool_next >= g_pool_nbands)
            break;
         const int idx = g_pool_next++;
         pthread_mutex_unlock(&g_pool_mu);
         int ok;
         if (g_pool_mtcopy == 1) {
            aco_mt_copy_row(idx);
            ok = 1;
         } else if (g_pool_mtcopy == 2) {
            aco_mt_linear_row(idx);
#if defined(__SSE2__)
            _mm_sfence();
#endif
            ok = 1;
         } else if (g_pool_mtcopy == 3) {
            aco_mt_patch_row(idx);
#if defined(__SSE2__)
            _mm_sfence();
#endif
            ok = 1;
         } else {
            ok = aco_copy_band(id, idx);
         }
         pthread_mutex_lock(&g_pool_mu);
         if (!ok)
            g_pool_fail = 1;
         if (--g_pool_remaining == 0)
            pthread_cond_signal(&g_pool_done);
      }
   }
   pthread_mutex_unlock(&g_pool_mu);
   return NULL;
}

static void aco_pool_ensure(void)
{
   if (g_pool_inited)
      return;
   g_pool_inited = 1;
   int want = 8;
   const char *env = getenv("BCPS_ACO_COPY_THREADS");
   if (!env || atoi(env) <= 0)
      env = getenv("BCPS_ACO_THREADS");
   if (env && atoi(env) > 0)
      want = atoi(env);
   const long nc = sysconf(_SC_NPROCESSORS_ONLN);
   if (nc > 0 && want > nc)
      want = (int)nc;
   if (want < 1)
      want = 1;
   if (want > ACO_POOL_MAX)
      want = ACO_POOL_MAX;
   g_pool_total = 1;
   for (int i = 1; i < want; i++) {
      if (pthread_create(&g_pool_th[i], NULL, aco_copy_worker, (void *)(intptr_t)i))
         break;
      g_pool_total++;
   }
   g_pool_extra = g_pool_total - 1;
}

static void aco_block_dims(const struct radeon_surf *surf, uint32_t *bw, uint32_t *bh)
{
   *bw = *bh = 1;
   if (surf->blk_w > 1 || surf->blk_h > 1)
      return;
   const uint32_t sw = surf->u.gfx9.swizzle_mode;
   int log2blk = 0;
   if (sw >= 1 && sw <= 3)
      log2blk = 8;
   else if ((sw >= 4 && sw <= 7) || (sw >= 20 && sw <= 23))
      log2blk = 12;
   else if ((sw >= 8 && sw <= 11) || (sw >= 16 && sw <= 19) || (sw >= 24 && sw <= 27))
      log2blk = 16;
   else
      return;
   const uint32_t bpe = surf->bpe;
   int log2bpe = -1;
   for (int i = 0; i < 6; i++)
      if ((1u << i) == bpe)
         log2bpe = i;
   if (log2bpe < 0 || log2bpe >= log2blk)
      return;
   const int numele = log2blk - log2bpe;
   const int log2w = (numele + 1) / 2;
   *bw = 1u << log2w;
   *bh = 1u << (numele - log2w);
}

/* A thread that lays out many surfaces next to others like it: its copies take its own addrlib handle, no lock and
 * no help from the pool. For good, from the first call. */
static _Thread_local struct ac_addrlib *t_own_lib;
PS4ACO_API int ps4aco_thread_alone(void)
{
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1)
      return -1;
   uint64_t max_align;
   if (!t_own_lib)
      t_own_lib = ac_addrlib_create(&gpu_info, &max_align);
   return t_own_lib ? 0 : -1;
}

static int aco_copy_region(int to_surface, const struct ac_surface_copy_region *r,
                           const struct ac_surf_info *info, const struct radeon_surf *surf)
{
   if (t_own_lib)
      return to_surface ? ac_surface_copy_mem_to_surface(t_own_lib, &gpu_info, surf, info, r)
                        : ac_surface_copy_surface_to_mem(t_own_lib, &gpu_info, surf, info, r);
   const uint32_t h = r->extent.height;
   const uint64_t row_bytes = (uint64_t)r->extent.width * surf->bpe;
   const uint64_t total = row_bytes * h * (uint64_t)r->extent.depth * (r->num_layers ? r->num_layers : 1);
   pthread_mutex_lock(&g_copy_mu);
   aco_pool_ensure();
   if (g_pool_total <= 1 || h < 2 || total < ACO_COPY_MIN_BYTES) {
      struct ac_addrlib *lib = aco_thread_lib(0);
      if (!lib) {
         pthread_mutex_unlock(&g_copy_mu);
         return 0;
      }
      const int ok = to_surface ? ac_surface_copy_mem_to_surface(lib, &gpu_info, surf, info, r)
                                : ac_surface_copy_surface_to_mem(lib, &gpu_info, surf, info, r);
      pthread_mutex_unlock(&g_copy_mu);
      return ok;
   }
   int nb = g_pool_total;
   if ((uint32_t)nb > h)
      nb = (int)h;
   uint32_t step = (h + (uint32_t)nb - 1) / (uint32_t)nb;
   uint32_t band_align = 8u;
   if (r->memcpy && !to_surface) {
      uint32_t bw = 1, bh = 1;
      aco_block_dims(surf, &bw, &bh);
      if (bh > 8u)
         band_align = bh;
   }
   step = (step + band_align - 1u) / band_align * band_align;
   if (!step)
      step = h;
   int nbands = 0;
   for (int i = 0; i < nb; i++) {
      const uint32_t y0 = (uint32_t)i * step;
      if (y0 >= h)
         break;
      uint32_t y1 = y0 + step;
      if (y1 > h)
         y1 = h;
      g_band_y[nbands] = y0;
      g_band_h[nbands] = y1 - y0;
      g_band_host[nbands] = (uint8_t *)r->host_ptr + (uint64_t)y0 * r->mem_row_pitch;
      nbands++;
   }
   if (nbands <= 1) {
      struct ac_addrlib *lib = aco_thread_lib(0);
      const int ok = lib && (to_surface ? ac_surface_copy_mem_to_surface(lib, &gpu_info, surf, info, r)
                                        : ac_surface_copy_surface_to_mem(lib, &gpu_info, surf, info, r));
      pthread_mutex_unlock(&g_copy_mu);
      return ok;
   }
   g_pool_base = *r;
   g_pool_info = info;
   g_pool_surf = surf;
   g_pool_to_surface = to_surface;
   g_pool_mtcopy = 0;
   g_pool_nbands = nbands;
   g_pool_next = 1;
   g_pool_remaining = nbands;
   g_pool_fail = 0;
   pthread_mutex_lock(&g_pool_mu);
   g_pool_gen++;
   pthread_cond_broadcast(&g_pool_start);
   pthread_mutex_unlock(&g_pool_mu);
   const int main_ok = aco_copy_band(0, 0);
   pthread_mutex_lock(&g_pool_mu);
   if (!main_ok)
      g_pool_fail = 1;
   if (--g_pool_remaining > 0)
      while (g_pool_remaining > 0)
         pthread_cond_wait(&g_pool_done, &g_pool_mu);
   const int ok = !g_pool_fail;
   pthread_mutex_unlock(&g_pool_mu);
   pthread_mutex_unlock(&g_copy_mu);
   return ok;
}



/* Micro-tile base-offset cache for the direct target-view copy. A gfx10 256-byte micro-tile has
 * the same intra-block layout across every tile of one geometry; the base table holds the byte
 * offset of each tile, so a target view can be copied block-by-block between two tiled layouts
 * without materialising a packed linear image in between. Only used when addrlib confirms the
 * intra-block assumption for both layouts; otherwise the caller falls back to the two-step copy. */
#define ACO_MT_MAX 160
typedef struct {
   int used, is_tex, kind;
   unsigned w, h, bpe;
   uint32_t mw, mh, nbx, nby;
   uint8_t intra[256];
   int intra_ok, base_ok;
   uint64_t *base;
} AcoMtCache;
static AcoMtCache g_mt_cache[ACO_MT_MAX];
static int g_nmt;

static uint64_t aco_mt_addr(struct ac_addrlib *lib, const struct radeon_surf *surf, unsigned w, unsigned h,
                            unsigned x, unsigned y)
{
   ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in = {0};
   ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT out = {0};
   in.size = sizeof(in);
   out.size = sizeof(out);
   in.x = x;
   in.y = y;
   in.slice = 0;
   in.mipId = 0;
   in.unalignedWidth = DIV_ROUND_UP(w, surf->blk_w);
   in.unalignedHeight = DIV_ROUND_UP(h, surf->blk_h);
   in.numSlices = 1;
   in.numMipLevels = 1;
   in.numSamples = 1;
   in.numFrags = 1;
   in.swizzleMode = (AddrSwizzleMode)surf->u.gfx9.swizzle_mode;
   in.resourceType = (AddrResourceType)surf->u.gfx9.resource_type;
   in.pipeBankXor = surf->tile_swizzle;
   in.bpp = surf->bpe * 8;
   if (Addr2ComputeSurfaceAddrFromCoord(ac_addrlib_get_handle(lib), &in, &out) != ADDR_OK)
      return UINT64_MAX;
   return out.addr;
}

static AcoMtCache *aco_mt_get(int is_tex, int kind, unsigned w, unsigned h, unsigned bpe,
                              const struct radeon_surf *surf)
{
   for (int i = 0; i < g_nmt; i++) {
      AcoMtCache *e = &g_mt_cache[i];
      if (e->used && e->is_tex == is_tex && e->kind == kind && e->w == w && e->h == h && e->bpe == bpe)
         return e;
   }
   if (g_nmt >= ACO_MT_MAX)
      return NULL;
   AcoMtCache *e = &g_mt_cache[g_nmt++];
   memset(e, 0, sizeof(*e));
   e->used = 1; e->is_tex = is_tex; e->kind = kind; e->w = w; e->h = h; e->bpe = bpe;
   if (surf->blk_w > 1 || surf->blk_h > 1 || !bpe)
      return e;
   int log2bpe = -1;
   for (int i = 0; i < 6; i++)
      if ((1u << i) == bpe)
         log2bpe = i;
   if (log2bpe < 0 || log2bpe > 4)
      return e;
   const int numele = 8 - log2bpe;
   const int log2w = (numele + 1) / 2;
   e->mw = 1u << log2w;
   e->mh = 1u << (numele - log2w);
   if ((uint32_t)bpe * e->mw * e->mh != 256u)
      return e;
   e->nbx = (w + e->mw - 1) / e->mw;
   e->nby = (h + e->mh - 1) / e->mh;
   struct ac_addrlib *lib = aco_thread_lib(0);
   if (!lib || !e->nbx || !e->nby)
      return e;
   const uint64_t a00 = aco_mt_addr(lib, surf, w, h, 0, 0);
   if (a00 == UINT64_MAX || (a00 & 255u))
      return e;
   const uint32_t npix = e->mw * e->mh;
   uint8_t seen[256] = {0};
   int ok = 1;
   for (uint32_t ly = 0; ly < e->mh && ok; ly++) {
      for (uint32_t lx = 0; lx < e->mw; lx++) {
         const uint64_t a = aco_mt_addr(lib, surf, w, h, lx, ly);
         if (a == UINT64_MAX || (a & ~(uint64_t)255) != a00) {
            ok = 0;
            break;
         }
         const uint32_t off = (uint32_t)(a & 255u);
         if (off % bpe || seen[off]) {
            ok = 0;
            break;
         }
         seen[off] = 1;
         e->intra[ly * e->mw + lx] = (uint8_t)off;
      }
   }
   if (ok) {
      const uint32_t tiles[3][2] = {{e->nbx > 1 ? 1 : 0, 0},
                                    {0, e->nby > 1 ? 1 : 0},
                                    {e->nbx > 2 ? e->nbx - 1 : 0, e->nby > 2 ? e->nby - 1 : 0}};
      for (int t = 0; t < 3 && ok; t++) {
         const uint32_t mx = tiles[t][0], my = tiles[t][1];
         if (!mx && !my)
            continue;
         const uint64_t b = aco_mt_addr(lib, surf, w, h, mx * e->mw, my * e->mh);
         if (b == UINT64_MAX || (b & 255u) || (b & ~(uint64_t)255) == a00) {
            ok = 0;
            break;
         }
         for (uint32_t ly = 0; ly < e->mh && ok; ly++) {
            for (uint32_t lx = 0; lx < e->mw; lx++) {
               if (mx * e->mw + lx >= w || my * e->mh + ly >= h)
                  continue; /* a tile that sticks out */
               const uint64_t a = aco_mt_addr(lib, surf, w, h, mx * e->mw + lx, my * e->mh + ly);
               if (a == UINT64_MAX || (a & ~(uint64_t)255) != b ||
                   (uint8_t)(a & 255u) != e->intra[ly * e->mw + lx]) {
                  ok = 0;
                  break;
               }
            }
         }
      }
   }
   e->intra_ok = ok;
   if (!ok)
      return e;
   e->base = calloc((size_t)e->nbx * e->nby, sizeof(uint64_t));
   if (!e->base)
      return e;
   int bok = 1;
   /* The address is the block's place plus, inside the block, the bits of x XOR the bits of y: a row and a column
    * give the whole table (one library call per tile was 5-65 ms for a new size). Checked on tiles all over it. */
   for (uint32_t mx = 0; mx < e->nbx && bok; mx++)
      if ((e->base[mx] = aco_mt_addr(lib, surf, w, h, mx * e->mw, 0)) == UINT64_MAX)
         bok = 0;
   for (uint32_t my = 1; my < e->nby && bok; my++) {
      const uint64_t col = aco_mt_addr(lib, surf, w, h, 0, my * e->mh);
      if (col == UINT64_MAX) {
         bok = 0;
         break;
      }
      uint64_t *line = e->base + (size_t)my * e->nbx;
      for (uint32_t mx = 0; mx < e->nbx; mx++)
         line[mx] = (col >> 16 << 16) + (e->base[mx] >> 16 << 16) + ((col ^ e->base[mx] ^ e->base[0]) & 0xffffu);
   }
   const size_t ntiles = (size_t)e->nbx * e->nby;
   for (size_t k = 0; k < ntiles && bok; k += ntiles > 600 ? ntiles / 599 | 1 : 1)
      bok = e->base[k] == aco_mt_addr(lib, surf, w, h, (uint32_t)(k % e->nbx) * e->mw,
                                      (uint32_t)(k / e->nbx) * e->mh);
   for (size_t k = 0; k < ntiles && bok; k++)
      bok = !(e->base[k] & 255u) && e->base[k] <= surf->total_size && surf->total_size - e->base[k] >= 256u;
   if (bok) {
      e->base_ok = 1;
      return e;
   }
   bok = 1;
   for (uint32_t my = 0; my < e->nby && bok; my++) {
      for (uint32_t mx = 0; mx < e->nbx; mx++) {
         const uint64_t a = aco_mt_addr(lib, surf, w, h, mx * e->mw, my * e->mh);
         if (a == UINT64_MAX || (a & 255u) || a > surf->total_size ||
             surf->total_size - a < 256u) {
            bok = 0;
            break;
         }
         e->base[(size_t)my * e->nbx + mx] = a;
      }
   }
   e->base_ok = bok;
   return e;
}

/* Cache the addrlib layout computation by geometry. ac_compute_surface plus a fresh addrlib is pure for
 * these fixed single-sample/level shapes, and rebuilding it for every retiled target view or compute read
 * was a large share of the native frame time. ac_surface_copy itself still runs on a clean layout. */
#define ACO_LAYOUT_MAX 128
typedef struct {
   int used, tag, kind;
   unsigned w, h, d, levels, bpe, block;
   int is3d;
   struct ac_surf_config cfg;
   struct radeon_surf surf;
} AcoLayoutCache;
static pthread_mutex_t g_layout_mu = PTHREAD_MUTEX_INITIALIZER;
static AcoLayoutCache g_layout_cache[ACO_LAYOUT_MAX];
static int g_nlayout;

static const char *aco_surface_cached(int tag, int kind, unsigned w, unsigned h, unsigned d, unsigned levels,
                                      unsigned bpe, unsigned block, int is3d, struct ac_surf_config *cfg,
                                      struct radeon_surf *surf)
{
   pthread_mutex_lock(&g_layout_mu);
   for (int i = 0; i < g_nlayout; i++) {
      AcoLayoutCache *e = &g_layout_cache[i];
      if (e->used && e->tag == tag && e->kind == kind && e->w == w && e->h == h && e->d == d &&
          e->levels == levels && e->bpe == bpe && e->block == block && e->is3d == is3d) {
         *cfg = e->cfg;
         *surf = e->surf;
         pthread_mutex_unlock(&g_layout_mu);
         return NULL;
      }
   }
   pthread_mutex_unlock(&g_layout_mu);
   uint64_t max_align;
   struct ac_addrlib *addrlib = ac_addrlib_create(&gpu_info, &max_align);
   if (!addrlib)
      return "addrlib";
   memset(surf, 0, sizeof(*surf));
   surf->blk_w = cfg->blk_w;
   surf->blk_h = cfg->blk_h;
   surf->bpe = cfg->bpe;
   surf->flags = cfg->surf_flags;
   surf->modifier = cfg->modifier;
   const int failed = ac_compute_surface(addrlib, &gpu_info, cfg, RADEON_SURF_MODE_2D, surf);
   ac_addrlib_destroy(addrlib);
   if (failed)
      return "ac_compute_surface failed";
   pthread_mutex_lock(&g_layout_mu);
   if (g_nlayout < ACO_LAYOUT_MAX) {
      AcoLayoutCache *e = &g_layout_cache[g_nlayout++];
      e->used = 1; e->tag = tag; e->kind = kind; e->w = w; e->h = h; e->d = d;
      e->levels = levels; e->bpe = bpe; e->block = block; e->is3d = is3d;
      e->cfg = *cfg; e->surf = *surf;
   }
   pthread_mutex_unlock(&g_layout_mu);
   return NULL;
}

/* ps4_dsurf's "layout": the surface addrlib picks for a single-sample, single-level colour target (no DCC/FMASK)
 * or D16/D32 (+S8) buffer (no HTILE), as RADV asks for one. The live path lays out its own targets with it. */
PS4ACO_API int
ps4aco_surface_layout(int kind, unsigned w, unsigned h, unsigned bpe, struct ps4aco_layout *out, char *err,
                      size_t errlen)
{
   const unsigned samples = 1u << (kind >> 8 & 3);
   kind &= 0xff;
   memset(out, 0, sizeof(*out));
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   const bool color = kind == PS4ACO_SURF_COLOR, stencil = kind == PS4ACO_SURF_DEPTHSTENCIL;
   if (!w || !h || w > 16384 || h > 16384 ||
       (color ? (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) : (bpe != 2 && bpe != 4))) {
      snprintf(err, errlen, "bad size or bytes per texel (depth 2 or 4, colour 1, 2, 4, 8 or 16)");
      return -1;
   }
   /* A new addrlib per surface, as ps4_dsurf has: addrlib counts surfaces and gives every colour surface after
    * the first a pipe/bank XOR swizzle (RADV's tile swizzle); the native path's surfaces have none. */
   uint64_t max_align;
   struct ac_addrlib *addrlib = ac_addrlib_create(&gpu_info, &max_align);
   if (!addrlib) {
      snprintf(err, errlen, "addrlib");
      return -1;
   }
   struct ac_surf_config cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.info.width = w;
   cfg.info.height = h;
   cfg.info.depth = 1;
   cfg.info.samples = samples;
   cfg.info.storage_samples = samples;
   cfg.info.levels = 1;
   cfg.info.num_channels = color ? 4 : 1;
   cfg.info.array_size = 1;
   cfg.bpe = bpe;
   cfg.blk_w = cfg.blk_h = 1;
   cfg.surf_flags = color ? RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK
                          : RADEON_SURF_ZBUFFER | RADEON_SURF_NO_HTILE | RADEON_SURF_NO_STENCIL_ADJUST |
                               (stencil ? RADEON_SURF_SBUFFER : 0);
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   surf.blk_w = surf.blk_h = 1;
   surf.bpe = bpe;
   surf.flags = cfg.surf_flags;
   surf.modifier = DRM_FORMAT_MOD_INVALID;
   const char *why = NULL;
   const int failed = ac_compute_surface(addrlib, &gpu_info, &cfg, RADEON_SURF_MODE_2D, &surf);
   ac_addrlib_destroy(addrlib);
   if (failed)
      why = "ac_compute_surface failed";
   else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset)
      why = "unexpected tile swizzle or metadata";
   else if (stencil && (!surf.has_stencil || !surf.u.gfx9.zs.stencil_offset ||
                        surf.u.gfx9.zs.stencil_offset + surf.stencil_surf_size > surf.total_size))
      why = "no stencil plane";
   else if (!stencil && surf.total_size != surf.surf_size)
      why = "surface size and total size differ";
   if (why) {
      snprintf(err, errlen, "%s (tile swizzle %u, metadata at %" PRIu64 ", surface at %" PRIu64 ", flags 0x%" PRIx64 ")",
               why, (unsigned)surf.tile_swizzle, (uint64_t)surf.meta_offset, (uint64_t)surf.u.gfx9.surf_offset,
               (uint64_t)surf.flags);
      return -1;
   }
   out->sw_mode = surf.u.gfx9.swizzle_mode;
   out->size = surf.surf_size;
   out->total_size = surf.total_size;
   out->stencil_offset = stencil ? surf.u.gfx9.zs.stencil_offset : 0;
   out->stencil_sw_mode = stencil ? surf.u.gfx9.zs.stencil_swizzle_mode : 0;
   return 0;
}

/* ps4_dsurf's linearize, restricted to a top-left VIEW_W x VIEW_H sub-rectangle and packed tightly. The layout
 * is recomputed from (w, h, bpe) in a fresh addrlib, exactly like ps4aco_surface_layout, so the address map
 * matches the native target BO. */
PS4ACO_API int
ps4aco_surface_linearize(int kind, unsigned w, unsigned h, unsigned bpe, unsigned view_w, unsigned view_h,
                         const void *raw, size_t raw_size, void *out, char *err, size_t errlen)
{
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   const bool color = kind == PS4ACO_SURF_COLOR, stencil = kind == PS4ACO_SURF_DEPTHSTENCIL;
   if (!w || !h || w > 16384 || h > 16384 || !view_w || !view_h || view_w > w || view_h > h ||
       (color ? (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) : (bpe != 2 && bpe != 4))) {
      snprintf(err, errlen, "bad size or bytes per texel (depth 2 or 4, colour 1, 2, 4, 8 or 16)");
      return -1;
   }
   if (!raw || !out) {
      snprintf(err, errlen, "missing raw or linear buffer");
      return -1;
   }
   struct ac_surf_config cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.info.width = w;
   cfg.info.height = h;
   cfg.info.depth = 1;
   cfg.info.samples = 1;
   cfg.info.storage_samples = 1;
   cfg.info.levels = 1;
   cfg.info.num_channels = color ? 4 : 1;
   cfg.info.array_size = 1;
   cfg.bpe = bpe;
   cfg.blk_w = cfg.blk_h = 1;
   cfg.surf_flags = color ? RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK
                          : RADEON_SURF_ZBUFFER | RADEON_SURF_NO_HTILE | RADEON_SURF_NO_STENCIL_ADJUST |
                               (stencil ? RADEON_SURF_SBUFFER : 0);
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   surf.blk_w = surf.blk_h = 1;
   surf.bpe = bpe;
   surf.flags = cfg.surf_flags;
   surf.modifier = DRM_FORMAT_MOD_INVALID;
   const char *why = aco_surface_cached(0, kind, w, h, 1, 1, bpe, 0, 0, &cfg, &surf);
   if (why) {
   } else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset)
      why = "unexpected tile swizzle or metadata";
   else if (stencil && (!surf.has_stencil || !surf.u.gfx9.zs.stencil_offset ||
                        surf.u.gfx9.zs.stencil_offset + surf.stencil_surf_size > surf.total_size))
      why = "no stencil plane";
   else if (!stencil && surf.total_size != surf.surf_size)
      why = "surface size and total size differ";
   else if (raw_size < surf.total_size)
      why = "raw surface shorter than layout total size";
   if (why) {
      snprintf(err, errlen, "%s (raw %zu, total %" PRIu64 ")", why, raw_size, (uint64_t)surf.total_size);
      return -1;
   }
   struct ac_surface_copy_region r;
   memset(&r, 0, sizeof(r));
   r.surf_ptr = raw;
   r.host_ptr = out;
   r.extent.width = view_w;
   r.extent.height = view_h;
   r.extent.depth = 1;
   r.num_layers = 1;
   r.mem_row_pitch = (uint64_t)view_w * bpe;
   r.mem_slice_pitch = (uint64_t)view_w * view_h * bpe;
   /* Never set r.memcpy here: addrlib's blockMemcpy keeps the memory side pre-swizzled, block by block
    * (VK_HOST_IMAGE_COPY_MEMCPY), so the output would be the tiled bytes and not packed rows. */
   if (!aco_copy_region(0, &r, &cfg.info, &surf)) {
      snprintf(err, errlen, "addrlib surface-to-memory copy failed");
      return -1;
   }
   return 0;
}

static int aco_surface_tile_addrlib(unsigned w, unsigned h, unsigned bpe, const struct ac_surf_config *cfg,
                                    const struct radeon_surf *surf, const void *linear, void *out)
{
   struct ac_surface_copy_region r;
   memset(&r, 0, sizeof(r));
   r.surf_ptr = out;
   r.host_ptr = (void *)linear;
   r.extent.width = w;
   r.extent.height = h;
   r.extent.depth = 1;
   r.num_layers = 1;
   r.mem_row_pitch = (uint64_t)w * bpe;
   r.mem_slice_pitch = (uint64_t)w * h * bpe;
   return aco_copy_region(1, &r, &cfg->info, surf) ? 1 : 0;
}

/* Returns -1 on a failed copy, 0 when the layout is not eligible for the micro-tile path, 1 when the raw
 * surface was written non-temporally (after sfence). */
static int aco_surface_tile_mt(int kind, unsigned w, unsigned h, unsigned bpe, const void *linear, void *raw,
                               const struct radeon_surf *surf)
{
#if !defined(__SSE2__)
   (void)kind; (void)w; (void)h; (void)bpe; (void)linear; (void)raw; (void)surf;
   return 0;
#else
   if (surf->blk_w > 1 || surf->blk_h > 1 || ((uintptr_t)raw & 15u))
      return 0;
   int log2bpe = -1;
   for (int i = 0; i < 6; i++)
      if ((1u << i) == bpe)
         log2bpe = i;
   if (log2bpe < 0 || log2bpe > 4)
      return 0;
   pthread_mutex_lock(&g_copy_mu);
   aco_pool_ensure();
   AcoMtCache *dm = aco_mt_get(0, kind, w, h, bpe, surf);
   if (!dm || !dm->intra_ok || !dm->base_ok || !dm->mw || !dm->mh) {
      pthread_mutex_unlock(&g_copy_mu);
      return 0;
   }
   const uint32_t mw = dm->mw, mh = dm->mh;
   const uint32_t cols = dm->nbx, rows = dm->nby;
   if (!cols || !rows) {
      pthread_mutex_unlock(&g_copy_mu);
      return 0;
   }
   const uint32_t npix = mw * mh;
   g_mt_src = (const uint8_t *)linear;
   g_mt_dst = (uint8_t *)raw;
   g_mt_dbase = dm->base;
   g_mt_dstride = dm->nbx;
   g_mt_cols = cols;
   g_mt_npix = npix;
   g_mt_bpe = bpe;
   g_mt_mw = mw;
   g_mt_mh = mh;
   g_mt_src_pitch = w * bpe;
   g_mt_pw = w;
   g_mt_ph = h;
   for (uint32_t p = 0; p < npix; p++)
      g_mt_pd[p] = dm->intra[p];
   const uint64_t total = (uint64_t)cols * rows * 256u;
   int ok = 1;
   if (g_pool_total > 1 && rows > 1 && total >= ACO_COPY_MIN_BYTES) {
      g_pool_mtcopy = 2;
      g_pool_nbands = (int)rows;
      g_pool_next = 1;
      g_pool_remaining = (int)rows;
      g_pool_fail = 0;
      pthread_mutex_lock(&g_pool_mu);
      g_pool_gen++;
      pthread_cond_broadcast(&g_pool_start);
      pthread_mutex_unlock(&g_pool_mu);
      aco_mt_linear_row(0);
      _mm_sfence();
      pthread_mutex_lock(&g_pool_mu);
      if (--g_pool_remaining > 0)
         while (g_pool_remaining > 0)
            pthread_cond_wait(&g_pool_done, &g_pool_mu);
      ok = !g_pool_fail;
      g_pool_mtcopy = 0;
      pthread_mutex_unlock(&g_pool_mu);
   } else {
      for (uint32_t r = 0; r < rows; r++) {
         aco_mt_linear_row((int)r);
         _mm_sfence();
      }
   }
   pthread_mutex_unlock(&g_copy_mu);
   _mm_sfence();
   return ok ? 1 : -1;
#endif
}

static int g_tile_mode = -1;
static int aco_tile_mode(void)
{
   if (g_tile_mode < 0) {
      const char *nt = getenv("BCPS_ACO_TILE_NT");
      const char *vf = getenv("BCPS_ACO_TILE_VERIFY");
      g_tile_mode = (!nt || atoi(nt) != 0 ? 1 : 0) | (vf && atoi(vf) ? 2 : 0);
   }
   return g_tile_mode;
}

static int surface_tile_impl(int kind, unsigned w, unsigned h, unsigned bpe, int plane, const void *linear,
                             void *raw, size_t raw_size, char *err, size_t errlen, int *nt_flag)
{
   if (nt_flag)
      *nt_flag = 0;
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   const bool color = kind == PS4ACO_SURF_COLOR, stencil = kind == PS4ACO_SURF_DEPTHSTENCIL;
   if (!w || !h || w > 16384 || h > 16384 ||
       (color ? (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) : (bpe != 2 && bpe != 4))) {
      snprintf(err, errlen, "bad size or bytes per texel");
      return -1;
   }
   if (plane < 0 || plane > (stencil ? 1 : 0)) {
      snprintf(err, errlen, "bad plane for surface kind %d", kind);
      return -1;
   }
   if (!linear || !raw) {
      snprintf(err, errlen, "missing linear or raw buffer");
      return -1;
   }
   struct ac_surf_config cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.info.width = w;
   cfg.info.height = h;
   cfg.info.depth = 1;
   cfg.info.samples = 1;
   cfg.info.storage_samples = 1;
   cfg.info.levels = 1;
   cfg.info.num_channels = color ? 4 : 1;
   cfg.info.array_size = 1;
   cfg.bpe = bpe;
   cfg.blk_w = cfg.blk_h = 1;
   cfg.surf_flags = color ? RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK
                          : RADEON_SURF_ZBUFFER | RADEON_SURF_NO_HTILE | RADEON_SURF_NO_STENCIL_ADJUST |
                               (stencil ? RADEON_SURF_SBUFFER : 0);
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   surf.blk_w = surf.blk_h = 1;
   surf.bpe = bpe;
   surf.flags = cfg.surf_flags;
   surf.modifier = DRM_FORMAT_MOD_INVALID;
   const char *why = aco_surface_cached(0, kind, w, h, 1, 1, bpe, 0, 0, &cfg, &surf);
   if (why) {
   } else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset)
      why = "unexpected tile swizzle or metadata";
   else if (stencil && (!surf.has_stencil || !surf.u.gfx9.zs.stencil_offset ||
                        surf.u.gfx9.zs.stencil_offset + surf.stencil_surf_size > surf.total_size))
      why = "no stencil plane";
   else if (!stencil && surf.total_size != surf.surf_size)
      why = "surface size and total size differ";
   else if (raw_size < surf.total_size)
      why = "raw surface shorter than layout total size";
   if (why) {
      snprintf(err, errlen, "%s (raw %zu, total %" PRIu64 ")", why, raw_size, (uint64_t)surf.total_size);
      return -1;
   }
   uint8_t *out = raw;
   if (!plane) {
      const int mode = aco_tile_mode();
      if (mode & 1) {
         const int mr = aco_surface_tile_mt(kind, w, h, bpe, linear, out, &surf);
         if (mr < 0) {
            snprintf(err, errlen, "micro-tile memory-to-surface copy failed");
            return -1;
         }
         if (mr == 1) {
            if (mode & 2) {
               void *tmp = malloc((size_t)surf.total_size);
               if (!tmp) {
                  snprintf(err, errlen, "verify buffer allocation failed");
                  return -1;
               }
               if (!aco_surface_tile_addrlib(w, h, bpe, &cfg, &surf, linear, tmp)) {
                  free(tmp);
                  snprintf(err, errlen, "addrlib memory-to-surface copy failed (verify)");
                  return -1;
               }
               const size_t cmp = (size_t)w * h * bpe <= (size_t)surf.total_size
                                     ? (size_t)w * h * bpe
                                     : (size_t)surf.total_size;
               if (memcmp(tmp, out, cmp) != 0) {
                  size_t at = 0;
                  const uint8_t *a = tmp, *b = out;
                  while (at < cmp && a[at] == b[at])
                     at++;
                  free(tmp);
                  snprintf(err, errlen,
                           "micro-tile verify mismatch kind=%d w=%u h=%u bpe=%u off=%zu got=%u want=%u",
                           kind, w, h, bpe, at, at < cmp ? b[at] : 0, at < cmp ? a[at] : 0);
                  return -1;
               }
               free(tmp);
            }
            if (nt_flag)
               *nt_flag = 1;
            return 0;
         }
      }
      if (!aco_surface_tile_addrlib(w, h, bpe, &cfg, &surf, linear, out)) {
         snprintf(err, errlen, "addrlib memory-to-surface copy failed");
         return -1;
      }
      return 0;
   } else {
      const uint64_t off = surf.u.gfx9.zs.stencil_offset;
      memset(out + off, 0, surf.stencil_surf_size);
      /* One library call per texel took 0.2-0.4 s for a full-screen plane, inside the frame that opens a scene. */
      if (aco_tile_mode() & 1) {
         struct radeon_surf st = surf; /* the plane as a surface of its own */
         st.bpe = 1;
         st.flags = RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK;
         st.surf_size = st.total_size = surf.stencil_surf_size;
         st.u.gfx9.swizzle_mode = surf.u.gfx9.zs.stencil_swizzle_mode;
         st.u.gfx9.epitch = surf.u.gfx9.zs.stencil_epitch;
         if (aco_surface_tile_addrlib(w, h, 1, &cfg, &st, linear, out + off))
            return 0;
      }
      uint64_t max_align;
      struct ac_addrlib *addrlib = ac_addrlib_create(&gpu_info, &max_align);
      if (!addrlib) {
         snprintf(err, errlen, "addrlib");
         return -1;
      }
      const uint8_t *src = linear;
      for (unsigned y = 0; y < h; y++) {
         for (unsigned x = 0; x < w; x++) {
            ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in = {0};
            ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT o = {0};
            in.size = sizeof(in);
            o.size = sizeof(o);
            in.x = x;
            in.y = y;
            in.swizzleMode = (AddrSwizzleMode)surf.u.gfx9.zs.stencil_swizzle_mode;
            in.flags.stencil = 1;
            in.resourceType = (AddrResourceType)surf.u.gfx9.resource_type;
            in.bpp = 8;
            in.unalignedWidth = w;
            in.unalignedHeight = h;
            in.numSlices = 1;
            in.numMipLevels = 1;
            in.numSamples = in.numFrags = 1;
            if (Addr2ComputeSurfaceAddrFromCoord(ac_addrlib_get_handle(addrlib), &in, &o) != ADDR_OK) {
               ac_addrlib_destroy(addrlib);
               snprintf(err, errlen, "addrlib: stencil address");
               return -1;
            }
            if (off + o.addr >= surf.total_size) {
               ac_addrlib_destroy(addrlib);
               snprintf(err, errlen, "stencil address outside the surface");
               return -1;
            }
            out[off + o.addr] = src[(size_t)y * w + x];
         }
      }
      ac_addrlib_destroy(addrlib);
   }
   return 0;
}

PS4ACO_API int
ps4aco_surface_tile(int kind, unsigned w, unsigned h, unsigned bpe, int plane, const void *linear, void *raw,
                    size_t raw_size, char *err, size_t errlen)
{
   return surface_tile_impl(kind, w, h, bpe, plane, linear, raw, raw_size, err, errlen, NULL);
}

/* Same copy, reporting whether the destination was written non-temporally and is already coherent
 * without a separate cache flush: -1 error, 0 success but caller must FlushCpu, 2 success + no flush. */
PS4ACO_API int
ps4aco_surface_tile_nt(int kind, unsigned w, unsigned h, unsigned bpe, int plane, const void *linear, void *raw,
                       size_t raw_size, char *err, size_t errlen)
{
   int nt = 0;
   if (surface_tile_impl(kind, w, h, bpe, plane, linear, raw, raw_size, err, errlen, &nt))
      return -1;
   return nt ? 2 : 0;
}

/* Patch the top-left W x H region of a target surface from a packed LINEAR image with PITCH texels per row,
 * preserving all texels outside the region. Returns 2 when the raw surface was written non-temporally (already
 * coherent), 1 when the layout/target is not eligible and the caller should use the linearize+tile fallback,
 * -1 on error. */
PS4ACO_API int
ps4aco_surface_patch_nt(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w, unsigned h,
                        const void *linear, unsigned pitch, void *raw, size_t raw_size, char *err, size_t errlen)
{
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   if (kind != PS4ACO_SURF_COLOR || !tw || !th || tw > 16384 || th > 16384 || !w || !h || w > tw || h > th ||
       !linear || !raw || !pitch || pitch < w ||
       (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16)) {
      snprintf(err, errlen, "bad patch size, pitch or bytes per texel");
      return -1;
   }
   struct ac_surf_config cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.info.width = tw;
   cfg.info.height = th;
   cfg.info.depth = 1;
   cfg.info.samples = 1;
   cfg.info.storage_samples = 1;
   cfg.info.levels = 1;
   cfg.info.num_channels = 4;
   cfg.info.array_size = 1;
   cfg.bpe = bpe;
   cfg.blk_w = cfg.blk_h = 1;
   cfg.surf_flags = RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK;
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   surf.blk_w = surf.blk_h = 1;
   surf.bpe = bpe;
   surf.flags = cfg.surf_flags;
   surf.modifier = DRM_FORMAT_MOD_INVALID;
   const char *why = aco_surface_cached(0, kind, tw, th, 1, 1, bpe, 0, 0, &cfg, &surf);
   if (why || gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11 || surf.tile_swizzle ||
       surf.meta_offset || surf.u.gfx9.surf_offset || surf.total_size != surf.surf_size ||
       raw_size < surf.total_size)
      return 1;
#if !defined(__SSE2__)
   return 1;
#else
   if ((aco_tile_mode() & 1) == 0 || ((uintptr_t)raw & 15u) || surf.blk_w > 1 || surf.blk_h > 1)
      return 1;
   const int verify = aco_tile_mode() & 2;
   uint8_t *exp = NULL, *orig = NULL;
   if (verify) {
      uint8_t *lin = malloc((size_t)tw * th * bpe);
      exp = malloc((size_t)surf.total_size);
      orig = malloc((size_t)surf.total_size);
      if (!lin || !exp || !orig) {
         free(lin);
         free(exp);
         free(orig);
         snprintf(err, errlen, "patch verify allocation failed");
         return -1;
      }
      memcpy(orig, raw, (size_t)surf.total_size);
      if (ps4aco_surface_linearize(kind, tw, th, bpe, tw, th, raw, raw_size, lin, err, errlen)) {
         free(lin);
         free(exp);
         free(orig);
         return -1;
      }
      for (unsigned y = 0; y < h; y++)
         memcpy(lin + (size_t)y * tw * bpe, (const uint8_t *)linear + (size_t)y * pitch * bpe, (size_t)w * bpe);
      if (!aco_surface_tile_addrlib(tw, th, bpe, &cfg, &surf, lin, exp)) {
         free(lin);
         free(exp);
         free(orig);
         snprintf(err, errlen, "patch verify addrlib tile failed");
         return -1;
      }
      free(lin);
   }
   pthread_mutex_lock(&g_copy_mu);
   aco_pool_ensure();
   AcoMtCache *dm = aco_mt_get(0, kind, tw, th, bpe, &surf);
   if (!dm || !dm->intra_ok || !dm->base_ok || !dm->mw || !dm->mh) {
      pthread_mutex_unlock(&g_copy_mu);
      free(exp);
      free(orig);
      return 1;
   }
   const uint32_t mw = dm->mw, mh = dm->mh;
   const uint32_t cols = (w + mw - 1) / mw, rows = (h + mh - 1) / mh;
   if (!cols || !rows || cols > dm->nbx || rows > dm->nby) {
      pthread_mutex_unlock(&g_copy_mu);
      free(exp);
      free(orig);
      return 1;
   }
   const uint32_t npix = mw * mh;
   g_mt_src = (const uint8_t *)linear;
   g_mt_dst = (uint8_t *)raw;
   g_mt_dbase = dm->base;
   g_mt_dstride = dm->nbx;
   g_mt_cols = cols;
   g_mt_npix = npix;
   g_mt_bpe = bpe;
   g_mt_mw = mw;
   g_mt_mh = mh;
   g_mt_src_pitch = (uint64_t)pitch * bpe;
   g_mt_pw = w;
   g_mt_ph = h;
   for (uint32_t p = 0; p < npix; p++)
      g_mt_pd[p] = dm->intra[p];
   const uint64_t total = (uint64_t)cols * rows * 256u;
   int ok = 1;
   if (g_pool_total > 1 && rows > 1 && total >= ACO_COPY_MIN_BYTES) {
      g_pool_mtcopy = 3;
      g_pool_nbands = (int)rows;
      g_pool_next = 1;
      g_pool_remaining = (int)rows;
      g_pool_fail = 0;
      pthread_mutex_lock(&g_pool_mu);
      g_pool_gen++;
      pthread_cond_broadcast(&g_pool_start);
      pthread_mutex_unlock(&g_pool_mu);
      aco_mt_patch_row(0);
      _mm_sfence();
      pthread_mutex_lock(&g_pool_mu);
      if (--g_pool_remaining > 0)
         while (g_pool_remaining > 0)
            pthread_cond_wait(&g_pool_done, &g_pool_mu);
      ok = !g_pool_fail;
      g_pool_mtcopy = 0;
      pthread_mutex_unlock(&g_pool_mu);
   } else {
      for (uint32_t r = 0; r < rows; r++) {
         aco_mt_patch_row((int)r);
         _mm_sfence();
      }
   }
   pthread_mutex_unlock(&g_copy_mu);
   _mm_sfence();
   if (!ok) {
      free(exp);
      free(orig);
      snprintf(err, errlen, "micro-tile surface patch failed");
      return -1;
   }
   if (exp) {
      const uint32_t npix = mw * mh;
      int bad = 0;
      size_t bad_off = 0;
      unsigned bad_exp = 0, bad_raw = 0, bad_old = 0;
      const uint8_t *rg = (const uint8_t *)raw;
      for (uint32_t my = 0; my < dm->nby && !bad; my++) {
         for (uint32_t mx = 0; mx < dm->nbx && !bad; mx++) {
            const uint64_t b = dm->base[(size_t)my * dm->nbx + mx];
            for (uint32_t p = 0; p < npix && !bad; p++) {
               const uint32_t lx = p % mw, ly = p / mw;
               const uint32_t cx = mx * mw + lx, cy = my * mh + ly;
               const uint64_t off = b + dm->intra[p];
               const uint8_t *want = (cx < w && cy < h) ? exp : orig;
               for (unsigned k = 0; k < bpe; k++) {
                  if (rg[off + k] != want[off + k]) {
                     bad = 1;
                     bad_off = (size_t)(off + k);
                     bad_exp = want[bad_off];
                     bad_raw = rg[bad_off];
                     bad_old = orig[bad_off];
                     break;
                  }
               }
            }
         }
      }
      if (bad) {
         fprintf(stderr,
                 "PATCH-VERIFY mismatch kind=%d target=%ux%u region=%ux%u pitch=%u bpe=%u off=%zu "
                 "want=%u raw=%u old=%u\n",
                 kind, tw, th, w, h, pitch, bpe, bad_off, bad_exp, bad_raw, bad_old);
         snprintf(err, errlen,
                  "micro-tile patch verify mismatch kind=%d target=%ux%u region=%ux%u pitch=%u bpe=%u off=%zu",
                  kind, tw, th, w, h, pitch, bpe, bad_off);
         free(exp);
         free(orig);
         return -1;
      }
      free(exp);
      free(orig);
   }
   return 2;
#endif
}

PS4ACO_API int
ps4aco_texture_into(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe, unsigned block, int is3d,
                    const void *packed, void *dst, size_t dst_size, unsigned *sw_mode, uint64_t *out_size,
                    unsigned *out_align, char *err, size_t errlen)
{
   /* LEVELS bits 8..: the finest level that is there; the ones before it get no data, and no memory where they lie last. */
   const unsigned first = levels >> 8;
   levels &= 0xff;
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   if (!packed) {
      snprintf(err, errlen, "no packed input");
      return -1;
   }
   if (!w || !h || !d || w > 16384 || h > 16384 || d > 8192 || !levels || levels > 15 || first >= levels ||
       (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) || (block && bpe != 8 && bpe != 16) ||
       (!is3d && d > 8192)) {
      snprintf(err, errlen, "bad texture size, levels or bytes per element (%ux%ux%u, %u levels, %u bytes, block %u, 3d %d)", w, h, d, levels, bpe, block, is3d);
      return -1;
   }
   const unsigned layers = is3d ? 1 : d;
   const unsigned b = block ? 4 : 1;
   struct ac_surf_config cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.info.width = w;
   cfg.info.height = h;
   cfg.info.depth = is3d ? d : 1;
   cfg.info.samples = 1;
   cfg.info.storage_samples = 1;
   cfg.info.levels = levels;
   cfg.info.num_channels = 4;
   cfg.info.array_size = layers;
   cfg.is_3d = is3d;
   cfg.bpe = bpe;
   cfg.blk_w = cfg.blk_h = b;
   cfg.surf_flags = RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK;
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   const char *why = aco_surface_cached(1, 0, w, h, d, levels, bpe, block, is3d, &cfg, &surf);
   if (why) {
   } else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset || surf.total_size != surf.surf_size)
      why = "unexpected tile swizzle or metadata";
   if (why) {
      snprintf(err, errlen, "%s (tile swizzle %u, metadata at %" PRIu64 ", surface at %" PRIu64 ")",
               why, (unsigned)surf.tile_swizzle, (uint64_t)surf.meta_offset, (uint64_t)surf.u.gfx9.surf_offset);
      return -1;
   }
   if (sw_mode) *sw_mode = surf.u.gfx9.swizzle_mode;
   uint64_t total = surf.total_size;
   const unsigned mode = surf.u.gfx9.swizzle_mode;
   if (first && layers == 1 && !is3d && ((mode >= 8 && mode <= 11) || (mode >= 24 && mode <= 27))) {
      /* gfx10 64 KB blocks: the tail with the small levels first, then the others up to level 0. */
      const unsigned lg = util_logbase2(65536 / bpe), bw = 1u << ((lg + 1) / 2), bh = 1u << (lg / 2);
      for (unsigned m = 0; m < first; m++) {
         const uint64_t lw = MAX2((DIV_ROUND_UP(w, b) + (1u << m) - 1) >> m, 1u), lh = MAX2((DIV_ROUND_UP(h, b) + (1u << m) - 1) >> m, 1u);
         const uint64_t sz = (uint64_t)DIV_ROUND_UP(lw, bw) * DIV_ROUND_UP(lh, bh) * 65536;
         if (total < sz + 65536)
            break;
         total -= sz;
      }
   }
   if (out_size) *out_size = total;
   if (out_align) *out_align = 1u << surf.surf_alignment_log2;
   if (!dst || dst_size < total)
      return 1;
   uint8_t *data = dst;
   const uint8_t *in = packed;
   uint64_t off = 0;
   for (unsigned m = 0; m < levels; m++) {
      const unsigned ew = DIV_ROUND_UP(MAX2(w >> m, 1u), b), eh = DIV_ROUND_UP(MAX2(h >> m, 1u), b);
      const unsigned ed = is3d ? MAX2(d >> m, 1u) : layers;
      if (m < first) {
         off += (uint64_t)ew * eh * ed * bpe;
         continue;
      }
      struct ac_surface_copy_region r;
      memset(&r, 0, sizeof(r));
      r.surf_ptr = data;
      r.host_ptr = (void *)(in + off);
      r.level = m;
      r.extent.width = ew;
      r.extent.height = eh;
      r.extent.depth = is3d ? ed : 1;
      r.num_layers = is3d ? 1 : layers;
      r.mem_row_pitch = (uint64_t)ew * bpe;
      r.mem_slice_pitch = (uint64_t)ew * eh * bpe;
      if (!aco_copy_region(1, &r, &cfg.info, &surf)) {
         snprintf(err, errlen, "addrlib memory-to-surface copy failed at mip %u", m);
         return -1;
      }
      off += (uint64_t)ew * eh * ed * bpe;
   }
   return 0;
}

PS4ACO_API int
ps4aco_texture_slice_into(unsigned w, unsigned h, unsigned layers, unsigned bpe, unsigned sw_mode, unsigned z,
                          const void *lin_slice, void *dst, size_t dst_size, char *err, size_t errlen)
{
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   if (!lin_slice || !dst || !w || !h || !layers || z >= layers || w > 16384 || h > 16384 || layers > 8192 ||
       (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16)) {
      snprintf(err, errlen, "bad slice update arguments");
      return -1;
   }
   /* Same surface configuration as ps4aco_texture_into with levels=1, no blocks, a 2D array. */
   struct ac_surf_config cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.info.width = w;
   cfg.info.height = h;
   cfg.info.depth = 1;
   cfg.info.samples = 1;
   cfg.info.storage_samples = 1;
   cfg.info.levels = 1;
   cfg.info.num_channels = 4;
   cfg.info.array_size = layers;
   cfg.is_3d = 0;
   cfg.bpe = bpe;
   cfg.blk_w = cfg.blk_h = 1;
   cfg.surf_flags = RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK;
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   const char *why = aco_surface_cached(1, 0, w, h, layers, 1, bpe, 0, 0, &cfg, &surf);
   if (why) {
   } else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset || surf.total_size != surf.surf_size)
      why = "unexpected tile swizzle or metadata";
   if (why) {
      snprintf(err, errlen, "%s", why);
      return -1;
   }
   if (surf.u.gfx9.swizzle_mode != sw_mode) {
      snprintf(err, errlen, "swizzle mode %u, caller expected %u", (unsigned)surf.u.gfx9.swizzle_mode, sw_mode);
      return -1;
   }
   if (dst_size < surf.total_size)
      return 1;
   struct ac_surface_copy_region r;
   memset(&r, 0, sizeof(r));
   r.surf_ptr = dst;
   r.host_ptr = lin_slice;
   r.level = 0;
   r.base_layer = z;
   r.num_layers = 1;
   r.extent.width = w;
   r.extent.height = h;
   r.extent.depth = 1;
   r.mem_row_pitch = (uint64_t)w * bpe;
   r.mem_slice_pitch = (uint64_t)w * h * bpe;
   if (!aco_copy_region(1, &r, &cfg.info, &surf)) {
      snprintf(err, errlen, "addrlib slice copy failed");
      return -1;
   }
   return 0;
}

/* Combined target view retile: copy a top-left W x H view out of a target laid out by
 * ps4aco_surface_layout(KIND, TW, TH, BPE) directly into a sampled layout of W x H (as
 * ps4aco_texture_into) without a packed linear intermediate. Returns 0 on success, 1 when the
 * layout fields were filled but DST is too small, 2 when the direct micro-tile path cannot be
 * used and the caller should fall back to ps4aco_surface_linearize + ps4aco_texture_into, or -1
 * with err set. */
PS4ACO_API int
ps4aco_target_view_into(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w, unsigned h,
                        const void *raw, size_t raw_size, void *dst, size_t dst_size, unsigned *sw_mode,
                        uint64_t *out_size, unsigned *out_align, char *err, size_t errlen)
{
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   const bool color = kind == PS4ACO_SURF_COLOR, stencil = kind == PS4ACO_SURF_DEPTHSTENCIL;
   if (!tw || !th || tw > 16384 || th > 16384 || !w || !h || w > tw || h > th ||
       (color ? (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) : (bpe != 2 && bpe != 4))) {
      snprintf(err, errlen, "bad target view size or bytes per texel");
      return -1;
   }
   if (!raw)
      return -1;
   struct ac_surf_config cfg_s;
   memset(&cfg_s, 0, sizeof(cfg_s));
   cfg_s.info.width = tw;
   cfg_s.info.height = th;
   cfg_s.info.depth = 1;
   cfg_s.info.samples = 1;
   cfg_s.info.storage_samples = 1;
   cfg_s.info.levels = 1;
   cfg_s.info.num_channels = color ? 4 : 1;
   cfg_s.info.array_size = 1;
   cfg_s.bpe = bpe;
   cfg_s.blk_w = cfg_s.blk_h = 1;
   cfg_s.surf_flags = color ? RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK
                            : RADEON_SURF_ZBUFFER | RADEON_SURF_NO_HTILE | RADEON_SURF_NO_STENCIL_ADJUST |
                                 (stencil ? RADEON_SURF_SBUFFER : 0);
   cfg_s.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf_s;
   memset(&surf_s, 0, sizeof(surf_s));
   const char *why = aco_surface_cached(0, kind, tw, th, 1, 1, bpe, 0, 0, &cfg_s, &surf_s);
   if (why) {
   } else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf_s.tile_swizzle || surf_s.meta_offset || surf_s.u.gfx9.surf_offset)
      why = "unexpected tile swizzle or metadata";
   else if (stencil && (!surf_s.has_stencil || !surf_s.u.gfx9.zs.stencil_offset ||
                        surf_s.u.gfx9.zs.stencil_offset + surf_s.stencil_surf_size > surf_s.total_size))
      why = "no stencil plane";
   else if (!stencil && surf_s.total_size != surf_s.surf_size)
      why = "surface size and total size differ";
   else if (raw_size < surf_s.total_size)
      why = "raw surface shorter than layout total size";
   if (why) {
      snprintf(err, errlen, "%s (raw %zu, total %" PRIu64 ")", why, raw_size, (uint64_t)surf_s.total_size);
      return -1;
   }
   struct ac_surf_config cfg_d;
   memset(&cfg_d, 0, sizeof(cfg_d));
   cfg_d.info.width = w;
   cfg_d.info.height = h;
   cfg_d.info.depth = 1;
   cfg_d.info.samples = 1;
   cfg_d.info.storage_samples = 1;
   cfg_d.info.levels = 1;
   cfg_d.info.num_channels = 4;
   cfg_d.info.array_size = 1;
   cfg_d.bpe = bpe;
   cfg_d.blk_w = cfg_d.blk_h = 1;
   cfg_d.surf_flags = RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK;
   cfg_d.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf_d;
   memset(&surf_d, 0, sizeof(surf_d));
   why = aco_surface_cached(1, 0, w, h, 1, 1, bpe, 0, 0, &cfg_d, &surf_d);
   if (why) {
   } else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf_d.tile_swizzle || surf_d.meta_offset || surf_d.u.gfx9.surf_offset ||
            surf_d.total_size != surf_d.surf_size)
      why = "unexpected tile swizzle or metadata";
   if (why) {
      snprintf(err, errlen, "%s", why);
      return -1;
   }
   if (sw_mode) *sw_mode = surf_d.u.gfx9.swizzle_mode;
   if (out_size) *out_size = surf_d.total_size;
   if (out_align) *out_align = 1u << surf_d.surf_alignment_log2;
   if (dst && dst_size < surf_d.total_size)
      return 1;
   pthread_mutex_lock(&g_copy_mu);
   aco_pool_ensure();
   AcoMtCache *sm = aco_mt_get(0, kind, tw, th, bpe, &surf_s);
   AcoMtCache *dm = aco_mt_get(1, 0, w, h, bpe, &surf_d);
   if (!sm || !dm || !sm->intra_ok || !dm->intra_ok || !sm->base_ok || !dm->base_ok ||
       sm->mw != dm->mw || sm->mh != dm->mh) {
      pthread_mutex_unlock(&g_copy_mu);
      return 2;
   }
   const uint32_t mw = sm->mw, mh = sm->mh;
   const uint32_t cols = (w + mw - 1) / mw, rows = (h + mh - 1) / mh;
   if (!cols || !rows) {
      pthread_mutex_unlock(&g_copy_mu);
      return 2;
   }
   if (!dst) {
      pthread_mutex_unlock(&g_copy_mu);
      return 1;
   }
   const uint32_t npix = mw * mh;
   int same = 1;
   for (uint32_t p = 0; p < npix; p++) {
      g_mt_ps[p] = sm->intra[p];
      g_mt_pd[p] = dm->intra[p];
      if (g_mt_ps[p] != g_mt_pd[p])
         same = 0;
   }
   g_mt_src = (const uint8_t *)raw;
   g_mt_dst = (uint8_t *)dst;
   g_mt_sbase = sm->base;
   g_mt_dbase = dm->base;
   g_mt_sstride = sm->nbx;
   g_mt_dstride = dm->nbx;
   g_mt_cols = cols;
   g_mt_npix = npix;
   g_mt_bpe = bpe;
   g_mt_same = same;
   g_mt_nruns = 0;
   g_mt_w = w;
   g_mt_h = h;
   g_mt_mw = mw;
   g_mt_mh = mh;
   const uint64_t total = (uint64_t)cols * rows * 256u;
   if (g_pool_total > 1 && rows > 1 && total >= ACO_COPY_MIN_BYTES) {
      pthread_mutex_lock(&g_pool_mu);
      g_pool_mtcopy = 1;
      g_pool_nbands = (int)rows;
      g_pool_next = 1;
      g_pool_remaining = (int)rows;
      g_pool_fail = 0;
      g_pool_gen++;
      pthread_cond_broadcast(&g_pool_start);
      pthread_mutex_unlock(&g_pool_mu);
      aco_mt_copy_row(0);
      pthread_mutex_lock(&g_pool_mu);
      if (--g_pool_remaining > 0)
         while (g_pool_remaining > 0)
            pthread_cond_wait(&g_pool_done, &g_pool_mu);
      const int fail = g_pool_fail;
      g_pool_mtcopy = 0;
      pthread_mutex_unlock(&g_pool_mu);
      if (fail) {
         pthread_mutex_unlock(&g_copy_mu);
         snprintf(err, errlen, "micro-tile copy failed");
         return -1;
      }
   } else {
      for (uint32_t r = 0; r < rows; r++)
         aco_mt_copy_row((int)r);
   }
   pthread_mutex_unlock(&g_copy_mu);
   return 0;
}

/* ps4_dsurf's "texture": a sampled image (1D/2D/3D/array, mips, power-of-two or block-compressed) laid
 * out in a fresh addrlib surface. ps4_dsurf also checks every element back through the address equation;
 * the native path only needs the copy. packed is the linear mip chain the detiler gathered. */
PS4ACO_API int
ps4aco_texture(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe, unsigned block, int is3d,
               const void *packed, struct ps4aco_texture *out, char *err, size_t errlen)
{
   memset(out, 0, sizeof(*out));
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   if (!packed) {
      snprintf(err, errlen, "no packed input");
      return -1;
   }
   if (!w || !h || !d || w > 16384 || h > 16384 || d > 8192 || !levels || levels > 15 ||
       (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) || (block && bpe != 8 && bpe != 16) ||
       (!is3d && d > 8192)) {
      snprintf(err, errlen, "bad texture size, levels or bytes per element (%ux%ux%u, %u levels, %u bytes, block %u, 3d %d)", w, h, d, levels, bpe, block, is3d);
      return -1;
   }
   const unsigned layers = is3d ? 1 : d;
   const unsigned b = block ? 4 : 1;
   struct ac_surf_config cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.info.width = w;
   cfg.info.height = h;
   cfg.info.depth = is3d ? d : 1;
   cfg.info.samples = 1;
   cfg.info.storage_samples = 1;
   cfg.info.levels = levels;
   cfg.info.num_channels = 4;
   cfg.info.array_size = layers;
   cfg.is_3d = is3d;
   cfg.bpe = bpe;
   cfg.blk_w = cfg.blk_h = b;
   cfg.surf_flags = RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK;
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   surf.blk_w = surf.blk_h = b;
   surf.bpe = bpe;
   surf.flags = cfg.surf_flags;
   surf.modifier = DRM_FORMAT_MOD_INVALID;
   const char *why = aco_surface_cached(1, 0, w, h, d, levels, bpe, block, is3d, &cfg, &surf);
   if (why) {
   } else if (gpu_info.gfx_level < GFX10 || gpu_info.gfx_level >= GFX11)
      why = "only gfx10";
   else if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset || surf.total_size != surf.surf_size)
      why = "unexpected tile swizzle or metadata";
   if (why) {
      snprintf(err, errlen, "%s (tile swizzle %u, metadata at %" PRIu64 ", surface at %" PRIu64 ")",
               why, (unsigned)surf.tile_swizzle, (uint64_t)surf.meta_offset, (uint64_t)surf.u.gfx9.surf_offset);
      return -1;
   }
   uint8_t *data = calloc(1, surf.total_size);
   if (!data) {
      snprintf(err, errlen, "out of memory for %" PRIu64 " bytes", (uint64_t)surf.total_size);
      return -1;
   }
   const uint8_t *in = packed;
   uint64_t off = 0;
   for (unsigned m = 0; m < levels; m++) {
      const unsigned ew = DIV_ROUND_UP(MAX2(w >> m, 1u), b), eh = DIV_ROUND_UP(MAX2(h >> m, 1u), b);
      const unsigned ed = is3d ? MAX2(d >> m, 1u) : layers;
      struct ac_surface_copy_region r;
      memset(&r, 0, sizeof(r));
      r.surf_ptr = data;
      r.host_ptr = (void *)(in + off);
      r.level = m;
      r.extent.width = ew;
      r.extent.height = eh;
      r.extent.depth = is3d ? ed : 1;
      r.num_layers = is3d ? 1 : layers;
      r.mem_row_pitch = (uint64_t)ew * bpe;
      r.mem_slice_pitch = (uint64_t)ew * eh * bpe;
      if (!aco_copy_region(1, &r, &cfg.info, &surf)) {
         free(data);
         snprintf(err, errlen, "addrlib memory-to-surface copy failed at mip %u", m);
         return -1;
      }
      off += (uint64_t)ew * eh * ed * bpe;
   }
   out->sw_mode = surf.u.gfx9.swizzle_mode;
   out->size = surf.total_size;
   out->align = 1u << surf.surf_alignment_log2;
   out->data = data;
   return 0;
}

PS4ACO_API void
ps4aco_texture_free(struct ps4aco_texture *out)
{
   free(out->data);
   memset(out, 0, sizeof(*out));
}

PS4ACO_API void
ps4aco_free(struct ps4aco_out *out)
{
   free(out->code);
   free(out->txt);
   free(out->disasm);
   free(out->copy_code);
   free(out->copy_txt);
   free(out->copy_disasm);
   memset(out, 0, sizeof(*out));
}

static nir_shader *
build_nir(const uint32_t *spv, size_t spv_words, mesa_shader_stage stage, const struct radeon_info *info,
          const struct ac_compiler_info *ci, enum amd_gfx_level gfx_level,
          const struct spirv_to_nir_options *spirv_options, const nir_shader_compiler_options *nir_options)
{
   nir_shader *s;
   { PROF_BEGIN("spirv_to_nir");
   s = spirv_to_nir(spv, spv_words, NULL, stage, "main", spirv_options, nir_options);
   PROF_END(); }
   if (!s) {
      fail("spirv_to_nir failed");
   }

   if (cs_wave == 32)
      s->info.api_subgroup_size = s->info.min_subgroup_size = s->info.max_subgroup_size = 32;

   /* radv_shader_spirv_to_nir */
   NIR_PASS(_, s, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, s, nir_lower_returns);
   NIR_PASS(_, s, nir_inline_functions);
   NIR_PASS(_, s, nir_opt_copy_prop_vars);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_deref);
   nir_remove_non_entrypoints(s);
   NIR_PASS(_, s, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, s, nir_split_per_member_structs);
   NIR_PASS(_, s, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value | nir_var_mem_shared, NULL);
   NIR_PASS(_, s, nir_lower_global_vars_to_local);
   NIR_PASS(_, s, nir_lower_vars_to_ssa);
   /* radv_shader_spirv_to_nir: ClipDistance and CullDistance into one compact array at CLIP_DIST0/1 (clip
    * first, then cull), as ac_nir_lower_legacy_vs exports them. */
   nir_gather_clip_cull_distance_sizes_from_vars(s);
   NIR_PASS(_, s, nir_merge_clip_cull_distance_vars);
   NIR_PASS(_, s, nir_lower_system_values);
   if (stage == MESA_SHADER_COMPUTE) {
      const nir_lower_compute_system_values_options csv = {0};
      NIR_PASS(_, s, nir_lower_compute_system_values, &csv);
   }
   /* RADV runs this at the end of radv_shader_spirv_to_nir: fsin/fcos -> v_sin/v_cos (input in turns). */
   NIR_PASS(_, s, nir_normalize_sin_cos);

   nir_lower_tex_options tex_options = { /* RADV's, compute */
      .lower_txp = ~0,
      .lower_txf_offset = true,
      .lower_tg4_offsets = true,
      .lower_txs_cube_array = true,
      .lower_lod_zero_width = true,
      .lower_invalid_implicit_lod = true,
      .lower_1d = gfx_level == GFX9,
      .optimize_txd = true,
      .lower_tg4_shadow_to_16bit = ci->has_fma_mix,
   };
   NIR_PASS(_, s, nir_lower_tex, &tex_options);
   static const nir_lower_image_options image_options = {.lower_cube_size = true};
   NIR_PASS(_, s, nir_lower_image, &image_options);
   /* radv_shader.c:804-810: FS/GS output stores move to their exits; GS copies them before EmitVertex. */
   if (stage == MESA_SHADER_FRAGMENT || stage == MESA_SHADER_GEOMETRY)
      NIR_PASS(_, s, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(s), nir_var_shader_out);
   NIR_PASS(_, s, nir_lower_global_vars_to_local);
   NIR_PASS(_, s, nir_remove_dead_variables, nir_var_function_temp, NULL);
   nir_shader_gather_info(s, nir_shader_get_entrypoint(s));

   const nir_lower_subgroups_options subgroups = { /* RADV's, for ACO */
      .subgroup_size = cs_wave,
      .ballot_bit_size = cs_wave,
      .ballot_components = 1,
      .lower_to_scalar = 1,
      .lower_subgroup_masks = 1,
      .lower_relative_shuffle = 1,
      .lower_shuffle_to_32bit = 1,
      .lower_vote_feq = 1,
      .lower_vote_ieq = 1,
      .lower_vote_bool_eq = 1,
      .lower_quad_broadcast_dynamic = 1,
      .lower_shuffle_to_swizzle_amd = 1,
      .lower_ballot_bit_count_to_mbcnt_amd = 1,
      .lower_boolean_reduce = 1,
      .lower_boolean_shuffle = true,
   };
   NIR_PASS(_, s, nir_lower_subgroups, &subgroups);
   NIR_PASS(_, s, nir_lower_load_const_to_scalar);
   /* radv_shader.c:847-850, after FS outputs became temporaries and locals. */
   NIR_PASS(_, s, nir_opt_find_array_copies);
   NIR_PASS(_, s, nir_lower_vars_to_ssa);
   optimize(s);
   NIR_PASS(_, s, nir_lower_var_copies);
   NIR_PASS(_, s, nir_lower_memcpy);

   NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_push_const, nir_address_format_32bit_offset);
   NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo, nir_address_format_vec2_index_32bit_offset);
   /* Also for explicitly laid out group memory: the pass keeps that layout and is what works out shared_size. Without it
    * the group gets 0 bytes of LDS: loads give 0, stores are lost. */
   NIR_PASS(_, s, nir_lower_vars_to_explicit_types, nir_var_mem_shared, shared_var_info);
   NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
   NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_global | nir_var_mem_constant, nir_address_format_64bit_global);
   NIR_PASS(_, s, nir_opt_large_constants, glsl_get_natural_size_align_bytes, 16);
   NIR_PASS(_, s, nir_lower_global_vars_to_local);
   /* A console shader's scratch memory is an array of the thread's own; by a computed index it is picked out of registers. */
   NIR_PASS(_, s, nir_lower_indirect_derefs_to_if_else_trees, nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, s, nir_lower_vars_to_ssa);
   NIR_PASS(_, s, nir_remove_dead_variables, nir_var_function_temp, NULL);
   optimize(s);
   nir_shader_instructions_pass(s, check_supported, nir_metadata_all, NULL);

   return s;
}

static int
ps4aco_compile_impl(const uint32_t *spv, size_t spv_words, const uint32_t *spv_hs, size_t spv_hs_words,
                    const struct ps4aco_tess_opts *tess_opts, const struct ps4aco_geom_opts *geom_opts,
                    const char *stage_name, unsigned col_format,
                    struct ps4aco_out *out, char *err, size_t errlen)
{
   memset(out, 0, sizeof(*out));
   pthread_once(&gpu_once, gpu_init);
   if (gpu_status != 1) {
      snprintf(err, errlen, "cannot open or query the GPU");
      return -1;
   }
   /* What the error path frees: volatile, as it is read after longjmp. */
   static _Thread_local struct {
      nir_shader *volatile s;
      nir_shader *volatile s2;
      nir_shader *volatile copy;
      volatile bool glsl_ref;
      char *volatile txt;
   } lib;
   struct fail_ctx ctx = {.err = err, .errlen = errlen};
   fail_ctx = &ctx;
   lib.s = NULL;
   lib.s2 = NULL;
   lib.copy = NULL;
   lib.glsl_ref = false;
   lib.txt = NULL;
   if (setjmp(ctx.jb)) {
      if (lib.s)
         ralloc_free(lib.s);
      if (lib.s2)
         ralloc_free(lib.s2);
      if (lib.copy)
         ralloc_free(lib.copy);
      if (lib.glsl_ref)
         glsl_type_singleton_decref();
      free(lib.txt);
      fail_ctx = NULL;
      return -1;
   }
   const struct radeon_info info = gpu_info;
   nir_shader *s;
   nir_shader *s2 = NULL;
   const bool is_vs = strcmp(stage_name, "vs") == 0, is_msaa = strcmp(stage_name, "psms") == 0;
   const bool is_ps = is_msaa || strcmp(stage_name, "ps") == 0;
   const bool is_cs = strcmp(stage_name, "cs") == 0 || strcmp(stage_name, "cs32") == 0;
   cs_wave = is_cs && stage_name[2] ? 32 : 64;
   const bool is_ls_hs = strcmp(stage_name, "ls_hs") == 0;
   const bool is_es = strcmp(stage_name, "es") == 0;
   const bool is_geom = strcmp(stage_name, "geom") == 0;
   if (!is_vs && !is_ps && !is_cs && !is_ls_hs && !is_es && !is_geom)
      fail("stage cs, vs, ps, ls_hs, es or geom");
   const mesa_shader_stage stage = is_ls_hs || is_vs || is_geom ? MESA_SHADER_VERTEX :
                                   is_es ? MESA_SHADER_TESS_EVAL :
                                   is_ps ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE;
   const struct ac_compiler_info *ci = &info.compiler_info;
   const enum amd_gfx_level gfx_level = ci->gfx_level;

   glsl_type_singleton_init_or_ref();
   lib.glsl_ref = true;
   nir_shader_compiler_options nir_options;
   memset(&nir_options, 0, sizeof(nir_options));
   ac_nir_set_options(ci, false, &nir_options);
   nir_options.max_unroll_iterations = 32;
   nir_options.max_unroll_iterations_aggressive = 128;
   nir_options.lower_doubles_options = nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq | nir_lower_ddiv;
   // RADV's get_nir_options_for_stage: AC lowers frag_coord to the separate POS_X/Y/Z/W inputs the PS4
   // hardware supplies; the combined load_frag_coord intrinsic has no ACO selection on its own.
   nir_options.frag_coord_form = nir_frag_coord_xy_z_w_separate | nir_frag_coord_use_w_rcp;

   const struct spirv_capabilities caps = {
      .Shader = true, .Int8 = true, .Int16 = true, .Int64 = true, .Float16 = true, .Float64 = true,
      .StorageBuffer8BitAccess = true, .StorageBuffer16BitAccess = true,
      .UniformAndStorageBuffer8BitAccess = true, .StorageUniform16 = true,
      .StoragePushConstant8 = true, .StoragePushConstant16 = true,
      .DenormFlushToZero = true, .DenormPreserve = true, .SignedZeroInfNanPreserve = true,
      .RoundingModeRTE = true, .RoundingModeRTZ = true,
      .GroupNonUniform = true, .GroupNonUniformVote = true, .GroupNonUniformArithmetic = true,
      .GroupNonUniformBallot = true, .GroupNonUniformShuffle = true, .GroupNonUniformShuffleRelative = true,
      .GroupNonUniformClustered = true, .GroupNonUniformQuad = true, .SubgroupBallotKHR = true,
      .ImageQuery = true, .Sampled1D = true, .Image1D = true, .StorageImageExtendedFormats = true,
      .StorageImageReadWithoutFormat = true, .StorageImageWriteWithoutFormat = true,
      .Int64Atomics = true, .VulkanMemoryModel = true, .VulkanMemoryModelDeviceScope = true, .PhysicalStorageBufferAddresses = true,
      /* RADV reports this extension, so spirv_to_nir turns OpKill into demote (ac_nir_set_options
       * sets discard_is_demote). Without the capability the PS terminates, and derivatives in a
       * branch whose lanes were killed read different inactive lanes than RADV. */
      .DemoteToHelperInvocation = true,
      .WorkgroupMemoryExplicitLayoutKHR = true, .WorkgroupMemoryExplicitLayout8BitAccessKHR = true,
      .WorkgroupMemoryExplicitLayout16BitAccessKHR = true,
      /* Images, as RADV reports them on gfx10 (texel buffers and FMASK are refused later). */
      .ImageReadWriteLodAMD = true, .ImageGatherBiasLodAMD = true, .ImageGatherExtended = true, .MinLod = true,
      .SampledCubeArray = true, .ImageCubeArray = true, .ImageMSArray = true, .StorageImageMultisample = true,
      .SparseResidency = true, .Int64ImageEXT = true, .SampledBuffer = true, .ImageBuffer = true,
      .Tessellation = true,
      .Geometry = true, .MultiViewport = true, .ShaderLayer = true, .ShaderViewportIndex = true, .ShaderViewportIndexLayerEXT = true,
      .DrawParameters = true,
      /* Packed dot products: ac_nir_set_options has them taken apart where the chip has none. */
      .DotProduct = true, .DotProductInputAll = true, .DotProductInput4x8Bit = true, .DotProductInput4x8BitPacked = true,
   };
   const struct spirv_to_nir_options spirv_options = {
      .amd_gcn_shader = true,
      .amd_shader_ballot = true,
      .amd_trinary_minmax = true,
      .amd_shader_explicit_vertex_parameter = true,
      .capabilities = &caps,
      .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_logical,
      .shared_addr_format = nir_address_format_32bit_offset,
      .constant_addr_format = nir_address_format_64bit_global,
   };
   s = build_nir(spv, spv_words, stage, &info, ci, gfx_level, &spirv_options, &nir_options);
   lib.s = s;
   if (is_ls_hs || is_geom) {
      if (!spv_hs)
         fail(is_geom ? "geom needs the geometry shader" : "ls_hs needs the hull shader");
      s2 = build_nir(spv_hs, spv_hs_words, is_geom ? MESA_SHADER_GEOMETRY : MESA_SHADER_TESS_CTRL,
                     &info, ci, gfx_level, &spirv_options, &nir_options);
      lib.s2 = s2;
   }
   struct tess_ctx tc = {0};
   struct geom_ctx gc = {0};
   struct tess_abi_state tess_abi_state = {NULL, NULL};
   uint64_t tess_saved_outputs_written = 0, tess_saved_inputs_read = 0, vs_outputs_written = 0;
   if (is_geom) {
      nir_shader *nsh[2] = {s, s2};
      for (unsigned i = 0; i < 2; i++)
         nir_shader_gather_info(nsh[i], nir_shader_get_entrypoint(nsh[i]));

      /* RADV lowers GS intrinsic counters before I/O lowering and before AC's legacy GS lowering. */
      NIR_PASS(_, s2, nir_lower_gs_intrinsics, nir_lower_gs_intrinsics_per_stream);
      NIR_PASS(_, s2, nir_lower_vars_to_ssa);
      nir_shader_gather_info(s2, nir_shader_get_entrypoint(s2));

      if (s2->xfb_info)
         fail("geometry transform feedback is not handled yet");
      if (!s2->info.gs.active_stream_mask || (s2->info.gs.active_stream_mask & ~1u))
         fail("geometry streams 0x%x are not handled yet", s2->info.gs.active_stream_mask);
      gc.vertices_in = s2->info.gs.vertices_in;
      gc.vertices_out = s2->info.gs.vertices_out;
      gc.invocations = s2->info.gs.invocations;
      gc.input_prim = s2->info.gs.input_primitive;
      gc.output_prim = s2->info.gs.output_primitive;
      if (!gc.vertices_out)
         fail("geometry shader has zero output vertices");
      if (gc.output_prim != MESA_PRIM_POINTS && gc.output_prim != MESA_PRIM_LINE_STRIP &&
          gc.output_prim != MESA_PRIM_TRIANGLE_STRIP)
         fail("geometry output primitive %u is not handled yet", gc.output_prim);

      const uint64_t special_mask = VARYING_BIT_PRIMITIVE_COUNT | VARYING_BIT_PRIMITIVE_INDICES | VARYING_BIT_CULL_PRIMITIVE;
      const uint64_t per_prim = s2->info.outputs_written & s2->info.per_primitive_outputs & ~special_mask;
      const uint64_t per_vtx = s2->info.outputs_written & ~s2->info.per_primitive_outputs & ~special_mask;
      memset(gc.param_offsets, AC_EXP_PARAM_UNDEFINED, sizeof(gc.param_offsets));
      u_foreach_bit64 (slot, per_vtx) {
         if (geom_gs_param_slot(slot))
            gc.param_offsets[slot] = gc.num_params++;
      }
      u_foreach_bit64 (slot, per_prim) {
         if (geom_gs_param_slot(slot))
            gc.param_offsets[slot] = gc.num_params++;
      }

      /* Linked ES/GS I/O uses the GS inputs_read mask as a dense slot map, exactly like RADV's
       * linked shaders (map_io == NULL in ac_nir_lower_*_to_mem). */
      const uint64_t gs_pre_in = s2->info.inputs_read;
      nir_foreach_variable_with_modes (var, s2, nir_var_shader_in | nir_var_shader_out) {
         const bool out = var->data.mode == nir_var_shader_out;
         const unsigned loc = var->data.location;
         if (!out) {
            if (!geom_esgs_slot_supported(loc))
               fail("geometry GS input slot %u is not handled yet", loc);
            var->data.driver_location = geom_compact_slot(loc, gs_pre_in);
         } else if (loc == VARYING_SLOT_POS || loc == VARYING_SLOT_PSIZ || loc == VARYING_SLOT_CLIP_DIST0 ||
                    loc == VARYING_SLOT_CLIP_DIST1) {
            var->data.driver_location = 0;
         } else if (geom_gs_param_slot(loc)) {
            var->data.driver_location = gc.param_offsets[loc] == AC_EXP_PARAM_UNDEFINED ? 0 : gc.param_offsets[loc];
         } else {
            fail("geometry GS output slot %u is not handled yet", loc);
         }
      }
      gc.gs_outputs_written = s2->info.outputs_written;
      lower_geom_io_shader(s2);
      gc.gs_inputs_read = s2->info.inputs_read;
      u_foreach_bit64 (slot, gc.gs_inputs_read) {
         if (!geom_esgs_slot_supported(slot))
            fail("geometry ESGS slot %u is not handled yet", (unsigned)slot);
      }

      gc.es_outputs_written = s->info.outputs_written;
      nir_foreach_variable_with_modes (var, s, nir_var_shader_in | nir_var_shader_out) {
         const bool out = var->data.mode == nir_var_shader_out;
         const unsigned loc = var->data.location;
         if (!out)
            fail("geometry ES input variables are not in the ABI yet");
         if (loc == VARYING_SLOT_LAYER || loc == VARYING_SLOT_VIEWPORT ||
             loc == VARYING_SLOT_PRIMITIVE_SHADING_RATE) {
            var->data.driver_location = 0; /* ignored by ac_nir_lower_es_outputs_to_mem */
         } else if (geom_esgs_slot_supported(loc)) {
            var->data.driver_location =
               (gc.gs_inputs_read & BITFIELD64_BIT(loc)) ? geom_compact_slot(loc, gc.gs_inputs_read) : 0;
         } else {
            fail("geometry ES output slot %u is not handled yet", loc);
         }
      }
      lower_geom_io_shader(s);

      const unsigned esgs_slots = util_bitcount64(gc.gs_inputs_read);
      gc.esgs_itemsize = esgs_slots * 16u;
      if (geom_opts && geom_opts->esgs_itemsize && geom_opts->esgs_itemsize != gc.esgs_itemsize)
         fail("ESGS item size mismatch: linked IO needs %u bytes, captured %u bytes", gc.esgs_itemsize,
              geom_opts->esgs_itemsize);
      NIR_PASS(_, s, ac_nir_lower_es_outputs_to_mem, NULL, gfx_level, gc.esgs_itemsize, gc.gs_inputs_read);
      NIR_PASS(_, s2, ac_nir_lower_gs_inputs_to_mem, NULL, gfx_level, false);
      NIR_PASS(_, s, nir_opt_constant_folding);
      NIR_PASS(_, s, nir_opt_dce);
      NIR_PASS(_, s2, nir_opt_constant_folding);
      NIR_PASS(_, s2, nir_opt_dce);

      struct clip_masks cm = {0, 0, s2->info.clip_distance_array_size};
      nir_shader_intrinsics_pass(s2, gather_clip_masks, nir_metadata_all, &cm);
      gc.clip_dist_mask = cm.clip;
      gc.cull_dist_mask = cm.cull;

      ac_legacy_gs_compute_subgroup_info((enum mesa_prim)gc.input_prim, gc.vertices_out, gc.invocations,
                                         gc.esgs_itemsize, &gc.subgroup);
      gc.lds_size = align(gc.subgroup.esgs_lds_size * 4u, ac_shader_get_lds_alloc_granularity(gfx_level));
      gc.es_uses_instance_id = BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);
      gc.es_vgpr_comp_cnt = gc.es_uses_instance_id ? 3 : 0;
      gc.gs_uses_invocation_id = BITSET_TEST(s2->info.system_values_read, SYSTEM_VALUE_INVOCATION_ID);
      gc.gs_uses_prim_id = BITSET_TEST(s2->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
      gc.gs_vgpr_comp_cnt = gc.gs_uses_invocation_id ? 3 : gc.gs_uses_prim_id ? 2 : gc.vertices_in >= 3 ? 1 : 0;
   } else if (is_ls_hs || is_es) {
      nir_shader *tshaders[2] = {s, s2};
      const unsigned tn = is_ls_hs ? 2 : 1;
      for (unsigned ti = 0; ti < tn; ti++) {
         nir_shader *sh = tshaders[ti];
         const mesa_shader_stage tstage = sh->info.stage;
         nir_foreach_variable_with_modes(var, sh, nir_var_shader_in | nir_var_shader_out) {
            const bool out = var->data.mode == nir_var_shader_out;
            const unsigned loc = var->data.location;
            if (loc >= VARYING_SLOT_VAR0 && loc <= VARYING_SLOT_VAR31) {
               var->data.driver_location = loc - VARYING_SLOT_VAR0;
            } else if (loc >= VARYING_SLOT_PATCH0 && loc < VARYING_SLOT_TESS_MAX) {
               var->data.driver_location = loc - VARYING_SLOT_PATCH0;
            } else if (tstage == MESA_SHADER_TESS_CTRL &&
                       (loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER)) {
               var->data.driver_location = 0;
            } else if (loc == VARYING_SLOT_POS) {
               var->data.driver_location = 0;
            } else if (loc == VARYING_SLOT_CLIP_DIST0 || loc == VARYING_SLOT_CLIP_DIST1) {
               var->data.driver_location = 1;
            } else if (tstage == MESA_SHADER_VERTEX && !out) {
               fail("LS input variables are not in the ABI yet");
            } else {
               fail("tess %s slot %d is not handled yet", out ? "output" : "input", loc);
            }
         }
         NIR_PASS(_, sh, nir_lower_array_deref_of_vec, nir_var_shader_in | nir_var_shader_out, NULL,
                  nir_lower_direct_array_deref_of_vec_load | nir_lower_indirect_array_deref_of_vec_load |
                     nir_lower_direct_array_deref_of_vec_store | nir_lower_indirect_array_deref_of_vec_store);
         if (tstage == MESA_SHADER_TESS_CTRL)
            NIR_PASS(_, sh, nir_lower_tess_level_array_vars_to_vec);
         NIR_PASS(_, sh, nir_lower_io, nir_var_shader_in | nir_var_shader_out, type_size_vec4,
                  nir_lower_io_lower_64bit_to_32 | nir_lower_io_use_interpolated_input_intrinsics);
         sh->info.io_lowered = true;
         NIR_PASS(_, sh, nir_opt_constant_folding);
         NIR_PASS(_, sh, nir_opt_dce);
         NIR_PASS(_, sh, nir_remove_dead_variables, nir_var_shader_in | nir_var_shader_out, NULL);
         nir_shader_gather_info(sh, nir_shader_get_entrypoint(sh));
      }
      if (is_ls_hs) {
         tc.patch_vertices_in = tess_opts && tess_opts->in_cp ? tess_opts->in_cp : 1;
         tc.tess_vertices_out = tess_opts && tess_opts->out_cp ? tess_opts->out_cp :
                                (s2->info.tess.tcs_vertices_out ? s2->info.tess.tcs_vertices_out : 1);
         s2->info.tess.tcs_vertices_out = tc.tess_vertices_out;
         tc.primitive_mode = tess_opts && tess_opts->prim_mode ? tess_opts->prim_mode :
                             (s2->info.tess._primitive_mode ? s2->info.tess._primitive_mode : TESS_PRIMITIVE_TRIANGLES);
         s2->info.tess._primitive_mode = tc.primitive_mode;
         const unsigned num_ls_outputs = ps4_unlinked_io_last_bit(s->info.outputs_written);
         tc.lds_stride = num_ls_outputs ? num_ls_outputs * 16 + 4 : 0;
         const uint64_t tes_in = tess_opts ? tess_opts->tes_inputs_read : ~0ull;
         const uint32_t tes_patch = tess_opts ? (uint32_t)tess_opts->tes_patch_inputs_read : 0;
         nir_tcs_info tcs_info;
         nir_gather_tcs_info(s2, &tcs_info, s2->info.tess._primitive_mode, s2->info.tess.spacing);
         ac_nir_tess_io_info io_info;
         ac_nir_get_tess_io_info(s2, &tcs_info, tes_in, tes_patch, ps4_map_io_driver_location, true, &io_info);
         ac_nir_lower_hs_inputs_to_mem(s2, ps4_map_io_driver_location, gfx_level, false, 0, ~0ull);
         ac_nir_lower_hs_outputs_to_mem(s2, &tcs_info, &io_info, ps4_map_io_driver_location, gfx_level, 64);
         ac_nir_lower_ls_outputs_to_mem(s, ps4_map_io_driver_location, gfx_level, false, 0, ~0ull);
         tc.num_tcs_mem_outputs = io_info.highest_remapped_vram_output;
         unsigned num_patches = 0, lds = 0;
         const unsigned num_ls_inputs = ps4_unlinked_io_last_bit(s2->info.inputs_read);
         const unsigned lds_input_step = num_ls_inputs ? num_ls_inputs * 16 + 4 : 0;
         ac_nir_compute_tess_wg_info(ci, &io_info, tc.tess_vertices_out, 64, false, tc.patch_vertices_in,
                                     lds_input_step, 0, &num_patches, &lds);
         tc.num_patches = num_patches;
         tc.lds_total = lds;
         tc.mem_stride = align(num_patches * tc.tess_vertices_out * 16, 256);
         tc.patch_data_offset = tc.mem_stride * tc.num_tcs_mem_outputs;
         tc.tes_reads_tf = !!(tes_in & (VARYING_BIT_TESS_LEVEL_OUTER | VARYING_BIT_TESS_LEVEL_INNER));
      } else {
         tess_saved_outputs_written = s->info.outputs_written;
         tess_saved_inputs_read = s->info.inputs_read;
         tc.num_patches = tess_opts ? tess_opts->num_patches : 0;
         tc.mem_stride = tess_opts ? tess_opts->mem_stride : 0;
         tc.patch_data_offset = tess_opts ? tess_opts->patch_data_offset : 0;
         tc.tes_reads_tf = tess_opts ? !!tess_opts->tes_reads_tf : false;
         tc.patch_vertices_in = tess_opts && tess_opts->in_cp ? tess_opts->in_cp : 1;
         tc.tess_vertices_out = tess_opts && tess_opts->out_cp ? tess_opts->out_cp :
                                (s->info.tess.tcs_vertices_out ? s->info.tess.tcs_vertices_out : 1);
         s->info.tess.tcs_vertices_out = tc.tess_vertices_out;
         tc.primitive_mode = tess_opts && tess_opts->prim_mode ? tess_opts->prim_mode : s->info.tess._primitive_mode;
         s->info.tess._primitive_mode = tc.primitive_mode;
         tc.tes_reads_tf = !!(s->info.inputs_read & (VARYING_BIT_TESS_LEVEL_OUTER | VARYING_BIT_TESS_LEVEL_INNER));
         ac_nir_lower_tes_inputs_to_mem(s, ps4_map_io_driver_location);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_lower_io_to_scalar, nir_var_shader_in | nir_var_shader_out, NULL, NULL);
      }
   } else if (stage != MESA_SHADER_COMPUTE && !is_geom) {
      nir_foreach_variable_with_modes(var, s, nir_var_shader_in | nir_var_shader_out) {
         const bool out = var->data.mode == nir_var_shader_out;
         if (stage == MESA_SHADER_VERTEX && !out) {
            fail("VS input variables (vertex attributes) are not in the ABI yet");
         }
         if (stage == MESA_SHADER_FRAGMENT && out) {
            if (var->data.location < FRAG_RESULT_DATA0) {
               if (var->data.location != FRAG_RESULT_DEPTH && var->data.location != FRAG_RESULT_STENCIL &&
                   var->data.location != FRAG_RESULT_SAMPLE_MASK) {
                  fail("PS output %d is not handled yet", var->data.location);
               }
               var->data.driver_location = var->data.location;
            } else {
               var->data.driver_location = var->data.location - FRAG_RESULT_DATA0;
            }
         } else if (var->data.location >= VARYING_SLOT_VAR0) {
            var->data.driver_location = var->data.location - VARYING_SLOT_VAR0;
         } else if (var->data.location == VARYING_SLOT_POS && stage == MESA_SHADER_VERTEX) {
            var->data.driver_location = 0;
         } else if (stage == MESA_SHADER_VERTEX && out &&
                    (var->data.location == VARYING_SLOT_CLIP_DIST0 || var->data.location == VARYING_SLOT_CLIP_DIST1)) {
            var->data.driver_location = 1; /* exported by position, not as a parameter */
         } else if (stage == MESA_SHADER_VERTEX && out && misc_slot(var->data.location)) {
            var->data.driver_location = 1; /* as above */
         } else {
            fail("%s slot %d is not handled yet", out ? "output" : "input", var->data.location);
         }
      }
      NIR_PASS(_, s, nir_lower_array_deref_of_vec, nir_var_shader_in | nir_var_shader_out, NULL,
               nir_lower_direct_array_deref_of_vec_load | nir_lower_indirect_array_deref_of_vec_load |
                  nir_lower_direct_array_deref_of_vec_store | nir_lower_indirect_array_deref_of_vec_store);
      NIR_PASS(_, s, nir_lower_io, nir_var_shader_in | nir_var_shader_out, type_size_vec4,
               nir_lower_io_lower_64bit_to_32 | nir_lower_io_use_interpolated_input_intrinsics);
      s->info.io_lowered = true;
      NIR_PASS(_, s, nir_opt_constant_folding);
      if (stage == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, s, nir_lower_system_values);
      NIR_PASS(_, s, nir_opt_dce);
      NIR_PASS(_, s, nir_remove_dead_variables, nir_var_shader_in | nir_var_shader_out, NULL);
      NIR_PASS(_, s, nir_lower_io_to_scalar, nir_var_shader_in | nir_var_shader_out, NULL, NULL);
      NIR_PASS(_, s, nir_opt_copy_prop);
      NIR_PASS(_, s, nir_opt_constant_folding);
      if (stage == MESA_SHADER_FRAGMENT) {
         ac_nir_lower_ps_early_options early = {
            .msaa_disabled = !is_msaa, /* "psms": the PS of a draw with several samples per pixel */
            .vrs_disabled = true,
            .custom_sample_locations_disabled = true,
            .alpha_func = COMPARE_FUNC_ALWAYS,
            .color_mask = 0xffffffff,
            .has_front_face_select = false, /* front face from the hardware VGPR, as on the PS4 (RADV: a dynamic select SGPR) */
         };
         NIR_PASS(_, s, ac_nir_lower_ps_early, &early);
      }
      NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_draw_params, nir_metadata_control_flow, NULL);
      optimize(s);
   }

   /* Our arguments. */
   struct ps4n_args args;
   memset(&args, 0, sizeof(args));
   if (!is_ls_hs && !is_es && !is_geom)
      nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
   const bool uses_wg_id = BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID);
   const bool uses_tg_size = BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_LOCAL_INVOCATION_INDEX) ||
                             BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID) ||
                             BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_NUM_SUBGROUPS);
   unsigned num_user_sgprs = 0;
   if (!is_ls_hs && !is_es && !is_geom) {
      ac_add_arg(&args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &args.table);
      num_user_sgprs = args.ac.num_sgprs_used; /* the table pointer */
   }
   unsigned spi_ps = 0, vgpr_comp_cnt = 0, num_params = 0, num_interp = 0, clip_dist_mask = 0, cull_dist_mask = 0;
   unsigned geom_es_vgpr_comp_cnt = 0, geom_gs_vgpr_comp_cnt = 0;
   uint8_t param_offsets[VARYING_SLOT_MAX];
   memset(param_offsets, AC_EXP_PARAM_UNDEFINED, sizeof(param_offsets));
   if (is_ls_hs) {
      /* Merged LS+HS on gfx10: s0:s1 rw/ring descriptors, six hardware system SGPRs at s2..s7,
       * user SGPRs start at s8 (RADV's merged hull ABI). */
      ac_add_arg(&args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &args.ac.ring_offsets);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.tess_offchip_offset);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.merged_wave_info);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.tcs_factor_offset);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.scratch_offset);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &args.table);
      num_user_sgprs = 2;
      /* VGPRs: v0 patch id, v1 rel ids/invocation id, v2 vertex id, v3 vs rel patch id, v4 null, v5 instance id. */
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.tcs_patch_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.tcs_rel_ids);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.vertex_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.vs_rel_patch_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.instance_id);
      vgpr_comp_cnt = BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID) ? 3 : 1;
   } else if (is_es) {
      ac_add_arg(&args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &args.table);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &args.rings);
      num_user_sgprs = 4;
      /* Hardware system SGPRs of TES in the VS slot: placeholder + tess_offchip_offset. */
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.tess_offchip_offset);
      const bool uses_prim = BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
      vgpr_comp_cnt = uses_prim ? 3 : 2;
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.tes_u);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.tes_v);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.tes_rel_patch_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.tes_patch_id);
      u_foreach_bit64 (slot, tess_saved_outputs_written) {
         if (slot >= VARYING_SLOT_VAR0 && slot <= VARYING_SLOT_VAR31) {
            param_offsets[slot] = slot - VARYING_SLOT_VAR0;
            num_params = MAX2(num_params, slot - VARYING_SLOT_VAR0 + 1);
         } else if (slot != VARYING_SLOT_POS && slot != VARYING_SLOT_CLIP_DIST0 && slot != VARYING_SLOT_CLIP_DIST1 && !misc_slot(slot)) {
            fail("TES output slot %u is not handled yet", (unsigned)slot);
         }
      }
      struct clip_masks cm = {0, 0, s->info.clip_distance_array_size};
      nir_shader_intrinsics_pass(s, gather_clip_masks, nir_metadata_all, &cm);
      clip_dist_mask = cm.clip;
      cull_dist_mask = cm.cull;
   } else if (is_geom) {
      /* Merged ES+GS on gfx10: s0:s1 ring descriptors, six hardware system SGPRs at s2..s7,
       * user SGPRs start at s8 (s8:s9 = our binding table pointer). */
      ac_add_arg(&args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &args.ac.ring_offsets);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.gs2vs_offset);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.merged_wave_info);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.tess_offchip_offset);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.scratch_offset);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &args.table);
      num_user_sgprs = 2;
      /* VGPRs: v0..v4 GS vertex offsets/prim/invocation, then VS slot inputs at v5..v8. */
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.gs_vtx_offset[0]);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.gs_vtx_offset[1]);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.gs_prim_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.gs_invocation_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.gs_vtx_offset[2]);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.vertex_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.vs_prim_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.instance_id);
      geom_es_vgpr_comp_cnt = gc.es_vgpr_comp_cnt;
      geom_gs_vgpr_comp_cnt = gc.gs_vgpr_comp_cnt;
      vgpr_comp_cnt = geom_gs_vgpr_comp_cnt;
      num_params = gc.num_params;
      clip_dist_mask = gc.clip_dist_mask;
      cull_dist_mask = gc.cull_dist_mask;
      memcpy(param_offsets, gc.param_offsets, sizeof(param_offsets));
   } else if (stage == MESA_SHADER_VERTEX) {
      vs_outputs_written = s->info.outputs_written;
      const bool uses_instance = BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);
      const bool uses_prim = BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
      if (uses_prim) {
         fail("VS primitive id is not handled yet");
      }
      vgpr_comp_cnt = uses_instance ? 3 : 0;
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.vertex_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, NULL);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.vs_prim_id);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.instance_id);
      u_foreach_bit64 (slot, s->info.outputs_written) {
         if (slot >= VARYING_SLOT_VAR0 && slot <= VARYING_SLOT_VAR31) {
            param_offsets[slot] = slot - VARYING_SLOT_VAR0;
            num_params = MAX2(num_params, slot - VARYING_SLOT_VAR0 + 1);
         } else if (slot != VARYING_SLOT_POS && slot != VARYING_SLOT_CLIP_DIST0 && slot != VARYING_SLOT_CLIP_DIST1 && !misc_slot(slot)) {
            fail("VS output slot %u is not handled yet", (unsigned)slot);
         }
      }
      /* radv_shader_info gather_info_output_decl: which distance components the shader writes, clip
       * (below clip_distance_array_size) or cull. */
      struct clip_masks cm = {0, 0, s->info.clip_distance_array_size};
      nir_shader_intrinsics_pass(s, gather_clip_masks, nir_metadata_all, &cm);
      clip_dist_mask = cm.clip;
      cull_dist_mask = cm.cull;
   } else if (stage == MESA_SHADER_FRAGMENT) {
      struct ps_reads reads = {0};
      nir_shader_intrinsics_pass(s, gather_ps_reads, nir_metadata_all, &reads);
      if (reads.other || reads.pull_model) {
         fail("PS reads something not in the ABI yet (sample positions, layer, VRS...)");
      }
      spi_ps = spi_ps_input(&reads);
      u_foreach_bit64 (slot, s->info.inputs_read) {
         if (slot < VARYING_SLOT_VAR0 || slot > VARYING_SLOT_VAR31) {
            fail("PS input slot %u is not handled yet", (unsigned)slot);
         }
         num_interp = MAX2(num_interp, slot - VARYING_SLOT_VAR0 + 1);
      }
      ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.prim_mask);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &args.ac.persp_sample);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &args.ac.persp_center);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &args.ac.persp_centroid);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 3, AC_ARG_VALUE, &args.ac.pull_model);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &args.ac.linear_sample);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &args.ac.linear_center);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &args.ac.linear_centroid);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.line_stipple_tex_ena);
      for (int i = 0; i < 4; i++)
         ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.frag_pos[i]);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.front_face);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.ancillary);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.sample_coverage);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.pos_fixed_pt);
      ac_compact_ps_vgpr_args(&args.ac, spi_ps);
   }
   if (stage != MESA_SHADER_COMPUTE) {
      /* the compute arguments below are not declared */
   } else if (uses_wg_id) {
      for (int i = 0; i < 3; i++)
         ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.workgroup_ids[i]);
   }
   if (stage == MESA_SHADER_COMPUTE) {
      if (uses_tg_size)
         ac_add_arg(&args.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.ac.tg_size);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.local_invocation_id_x);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.local_invocation_id_y);
      ac_add_arg(&args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.ac.local_invocation_id_z);
   }

   if (is_ls_hs || is_es) {
      tess_abi_state.args = &args;
      tess_abi_state.tc = &tc;
   }
   struct geom_abi_state geom_abi_state = {.args = &args, .gc = &gc, .copy = false};
   /* radv_postprocess_nir, for every shader stage in this hardware program. */
   const unsigned workgroup_size = stage == MESA_SHADER_COMPUTE
                                      ? s->info.workgroup_size[0] * s->info.workgroup_size[1] * s->info.workgroup_size[2]
                                      /* ES+GS: the subgroup shares its LDS. With 64 ACO leaves out the s_barrier between the two halves,
                                       * and a GS wave reads vertices that another wave of the subgroup has not stored yet. */
                                      : is_geom ? MAX3(gc.subgroup.es_verts_per_subgroup, gc.subgroup.gs_inst_prims_in_subgroup, 64)
                                      : 64;
   const unsigned shader_count = is_ls_hs || is_geom ? 2 : 1;
   nir_shader *shaders[2] = {s, s2};
   for (unsigned si = 0; si < shader_count; si++) {
      nir_shader *sh = shaders[si];
      const mesa_shader_stage sh_stage = sh->info.stage;
   /* radv_postprocess_nir, compute parts. */
   NIR_PASS(_, sh, ac_nir_flag_smem_for_loads, gfx_level, false);
   NIR_PASS(_, sh, nir_lower_memory_model);
   nir_load_store_vectorize_options vec = {
      .modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_push_const | nir_var_mem_shared |
               nir_var_mem_global | nir_var_shader_temp,
      .callback = ac_nir_mem_vectorize_callback,
      .cb_data = &(struct ac_nir_config){gfx_level, true},
      .bounds_checked_modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared,
   };
   bool vec_progress = false;
   NIR_PASS(vec_progress, sh, nir_opt_load_store_vectorize, &vec);
   if (vec_progress) {
      NIR_PASS(_, sh, nir_opt_copy_prop);
      NIR_PASS(_, sh, nir_opt_shrink_stores, true);
   }
   const enum nir_lower_non_uniform_access_type non_uniform_types =
      nir_lower_non_uniform_ubo_access | nir_lower_non_uniform_ssbo_access | nir_lower_non_uniform_texture_access |
      nir_lower_non_uniform_image_access | nir_lower_non_uniform_texture_query | nir_lower_non_uniform_image_query;
   if (nir_has_non_uniform_access(sh, non_uniform_types)) {
      NIR_PASS(_, sh, nir_opt_non_uniform_access);
      const nir_lower_non_uniform_access_options nu = {
         .types = non_uniform_types,
         .callback = &non_uniform_access_callback,
      };
      NIR_PASS(_, sh, nir_lower_non_uniform_access, &nu);
   }
   NIR_PASS(_, sh, ac_nir_lower_mem_access_bit_sizes, gfx_level, false);
   NIR_PASS(_, sh, ac_nir_lower_tex_coords,
            &(ac_nir_lower_tex_coords_options){
               .lower_array_layer_round_even = !ci->conformant_trunc_coord,
               .max_wqm_vgprs = 64,
               /* radv_shader.c:3027: ACO FS moves coords out of divergent CF. */
               .fix_derivs_in_divergent_cf = sh_stage == MESA_SHADER_FRAGMENT,
            });
   NIR_PASS(_, sh, ac_nir_lower_image_tex, &(ac_nir_lower_image_tex_options){.gfx_level = gfx_level});
   if (sh->info.uses_resource_info_query)
      NIR_PASS(_, sh, ac_nir_lower_resinfo, gfx_level);
   NIR_PASS(_, sh, nir_shader_instructions_pass, lower_descriptors_instr, nir_metadata_control_flow, &args);
   if (is_ls_hs || is_es || is_geom)
      NIR_PASS(_, sh, nir_shader_intrinsics_pass, lower_draw_params, nir_metadata_control_flow, NULL);
   if (is_geom) {
      if (sh_stage == MESA_SHADER_GEOMETRY) {
         ac_nir_lower_legacy_gs_options gs_opts = {
            .gfx_level = gfx_level,
            .export_clipdist_mask = gc.clip_dist_mask | gc.cull_dist_mask,
            .param_offsets = gc.param_offsets,
            .has_param_exports = gc.num_params > 0,
            .disable_streamout = true,
            .force_vrs = false,
         };
         ac_nir_legacy_gs_info gi = {0};
         nir_shader *copy = NULL;
         if (!ac_nir_lower_legacy_gs(sh, &gs_opts, &copy, &gi) || !copy)
            fail("ac_nir_lower_legacy_gs failed");
         for (unsigned i = 0; i < 4; i++)
            gc.num_components_per_stream[i] = gi.num_components_per_stream[i];
         lib.copy = copy;
      }
   } else if ((sh_stage == MESA_SHADER_VERTEX && !is_ls_hs && !is_geom) || is_es) {
      NIR_PASS(_, sh, ac_nir_lower_legacy_vs, gfx_level, clip_dist_mask | cull_dist_mask, false, param_offsets,
               num_params > 0, false, true, false);
   } else if (sh_stage == MESA_SHADER_FRAGMENT) {
      unsigned colors_written = 0;
      u_foreach_bit64 (slot, sh->info.outputs_written) {
         if (slot >= FRAG_RESULT_DATA0)
            colors_written |= 0xfu << (4 * (slot - FRAG_RESULT_DATA0));
      }
      ac_nir_lower_ps_late_options late = {
         .gfx_level = gfx_level,
         .use_aco = true,
         .bc_optimize_for_persp = (spi_ps & 0x2) && (spi_ps & 0x4),
         .bc_optimize_for_linear = (spi_ps & 0x20) && (spi_ps & 0x40),
         .uses_discard = sh->info.fs.uses_discard,
         .spi_shader_col_format = col_format & colors_written,
      };
      NIR_PASS(_, sh, ac_nir_lower_ps_late, &late);
      NIR_PASS(_, sh, ac_nir_lower_fs_input_loads, &args.ac);
   }
   NIR_PASS(_, sh, nir_lower_alu_width, ac_nir_opt_vectorize_cb, &gfx_level);
   NIR_PASS(_, sh, nir_opt_licm, NULL);
   NIR_PASS(_, sh, nir_lower_flrp, 16 | 32 | 64, false); /* from FMix; no PS4 shader has one, AMD's own programs do */
   NIR_PASS(_, sh, nir_opt_idiv_const, 8);
   NIR_PASS(_, sh, nir_lower_idiv, &(nir_lower_idiv_options){.allow_fp16 = true});
   NIR_PASS(_, sh, ac_nir_lower_intrinsics_to_args, &args.ac,
            &(ac_nir_lower_intrinsics_to_args_options){
               .gfx_level = gfx_level,
               .hw_stage = is_geom ? AC_HW_LEGACY_GEOMETRY_SHADER : is_ls_hs ? AC_HW_HULL_SHADER : is_es ? AC_HW_VERTEX_SHADER : is_vs ? AC_HW_VERTEX_SHADER : is_ps ? AC_HW_PIXEL_SHADER : AC_HW_COMPUTE_SHADER,
               .wave_size = cs_wave,
               /* HS: with 64 here Mesa takes the lane number for the invocation index of the threadgroup. Patches 64
                * and up then overwrite the off-chip outputs of patches 0.. and TES reads leftovers of another draw. */
               .workgroup_size = is_ls_hs ? MAX2(tc.num_patches * MAX2(tc.patch_vertices_in, tc.tess_vertices_out), 1)
                                          : workgroup_size,
            });
   if (tess_abi_state.tc)
      NIR_PASS(_, sh, nir_shader_intrinsics_pass, lower_tess_abi_instr, nir_metadata_control_flow, &tess_abi_state);
   if (is_geom) {
      if (sh_stage == MESA_SHADER_GEOMETRY) {
         nir_function_impl *impl = nir_shader_get_entrypoint(sh);
         nir_builder gb = nir_builder_at(nir_before_impl(impl));
         for (unsigned ring_stream = 0; ring_stream < 4; ring_stream++)
            geom_abi_state.gsvs_ring[ring_stream] =
               geom_load_gsvs_ring_desc(&gb, &args, &gc, ring_stream);
         nir_progress(true, impl, nir_metadata_control_flow);
      }
      NIR_PASS(_, sh, nir_shader_intrinsics_pass, lower_geom_abi_instr, nir_metadata_control_flow, &geom_abi_state);
   }
   NIR_PASS(_, sh, nir_opt_dce);
   NIR_PASS(_, sh, nir_opt_copy_prop);
   NIR_PASS(_, sh, nir_opt_constant_folding);
   NIR_PASS(_, sh, nir_opt_cse);
   NIR_PASS(_, sh, nir_opt_if, nir_opt_if_optimize_phi_true_false);
   NIR_PASS(_, sh, nir_opt_shrink_vectors, true);
   NIR_PASS(_, sh, ac_nir_flag_smem_for_loads, gfx_level, false);
   NIR_PASS(_, sh, ac_nir_lower_mem_access_bit_sizes, gfx_level, false);
   NIR_PASS(_, sh, ac_nir_lower_global_access, gfx_level);
   NIR_PASS(_, sh, nir_lower_int64);
   NIR_PASS(_, sh, nir_opt_algebraic_sorts);
   NIR_PASS(_, sh, nir_opt_intrinsics);
   NIR_PASS(_, sh, nir_opt_uub, &(nir_opt_uub_options){0});
   optimize_algebraic(sh, gfx_level);
   NIR_PASS(_, sh, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
   if (ac_nir_might_lower_bit_size(sh)) {
      nir_divergence_analysis(sh);
      NIR_PASS(_, sh, nir_lower_bit_size, ac_nir_lower_bit_size_callback, (void *)&gfx_level);
   }
   NIR_PASS(_, sh, nir_lower_alu_width, ac_nir_opt_vectorize_cb, &gfx_level);
   NIR_PASS(_, sh, nir_lower_load_const_to_scalar);
   NIR_PASS(_, sh, nir_opt_copy_prop);
   if (!getenv("PS4_ACO_NO_SPIN")) {
      bool spin = false;
      for (int i = 0; i < 16; i++) { /* one loop at a time: the blocks are new after each */
         spin = false;
         NIR_PASS(spin, sh, opt_spin);
         if (!spin)
            break;
      }
   }
   if (!getenv("PS4_ACO_NO_MOVRELS")) {
      bool movrels = false;
      NIR_PASS(movrels, sh, opt_movrels);
      if (movrels) {
         NIR_PASS(_, sh, nir_opt_constant_folding);
         NIR_PASS(_, sh, nir_opt_copy_prop);
         NIR_PASS(_, sh, nir_opt_cse);
      }
   }
   NIR_PASS(_, sh, nir_opt_dce);
   NIR_PASS(_, sh, nir_opt_sink, nir_move_const_undef | nir_move_copies | nir_move_comparisons | nir_move_load_ubo |
                               nir_move_load_ssbo | nir_move_alu);
   NIR_PASS(_, sh, nir_opt_move, nir_move_const_undef | nir_move_load_ubo | nir_move_comparisons | nir_move_copies |
                               nir_dont_move_byte_word_vecs | nir_move_alu);
   NIR_PASS(_, sh, nir_opt_move, nir_move_comparisons);

   if (getenv("PS4_ACO_PRINT_NIR")) {
      fprintf(stderr, "===== NIR stage %s =====\n", stage_name);
      nir_print_shader(sh, stderr);
   }
   }
   /* ACO */
   const unsigned lds_size = is_geom ? gc.lds_size : is_ls_hs ? tc.lds_total : s->info.shared_size;
   const bool wgp_mode = lds_size == 0 && stage == MESA_SHADER_COMPUTE;
   const unsigned ls_hs_wg_size = tc.num_patches * MAX2(tc.patch_vertices_in, tc.tess_vertices_out);
   struct aco_compiler_options opts = {
      .compiler_info = ci,
      .record_asm = getenv("PS4_ACO_DISASM") != NULL, /* ACO runs clrxdisasm for it: a new process per shader */
      .wgp_mode = wgp_mode,
      .family = info.family,
      .gfx_level = gfx_level,
      .address32_hi = info.address32_hi,
   };
   struct aco_shader_info ainfo = {
      .hw_stage = is_geom ? AC_HW_LEGACY_GEOMETRY_SHADER : is_ls_hs ? AC_HW_HULL_SHADER : is_es ? AC_HW_VERTEX_SHADER :
                 is_vs ? AC_HW_VERTEX_SHADER : is_ps ? AC_HW_PIXEL_SHADER : AC_HW_COMPUTE_SHADER,
      .wave_size = cs_wave,
      .workgroup_size = is_ls_hs ? ls_hs_wg_size : workgroup_size,
      .lds_size = lds_size,
   };
   if (is_ls_hs) {
      ainfo.vs.tcs_in_out_eq = false;
      ainfo.vs.any_tcs_inputs_via_lds = true;
   }
   if (is_ps) {
      ainfo.ps.num_inputs = util_bitcount64(s->info.inputs_read);
      ainfo.ps.spi_ps_input_ena = spi_ps;
      ainfo.ps.spi_ps_input_addr = spi_ps;
   }
   struct result res = {0};
   void *priv = &res;
   if (is_ls_hs || is_geom) {
      nir_shader *two[2] = {s, s2};
      aco_compile_shader(&opts, &ainfo, 2, two, &args.ac, build_binary, &priv);
   } else {
   { PROF_BEGIN("ACO");
      aco_compile_shader(&opts, &ainfo, 1, &s, &args.ac, build_binary, &priv);
   PROF_END(); }
   }
   if (!res.code) {
      fail("ACO produced nothing");
   }
   if (res.config.scratch_bytes_per_wave)
      fail("shader needs scratch (%u bytes per wave); not in the ABI yet", res.config.scratch_bytes_per_wave);

   /* The geometry copy shader is a plain HW VS program that reads the GSVS ring. */
   struct result res_copy = {0};
   unsigned copy_num_user_sgprs = 0, copy_num_vgprs = 0;
   uint32_t copy_rsrc1 = 0, copy_rsrc2 = 0;
   if (is_geom) {
      nir_shader *copy = lib.copy;
      if (!copy)
         fail("geometry copy shader was not created");
      struct ps4n_args copy_args;
      memset(&copy_args, 0, sizeof(copy_args));
      ac_add_arg(&copy_args.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &copy_args.ac.ring_offsets);
      ac_add_arg(&copy_args.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &copy_args.ac.vertex_id);
      copy_num_user_sgprs = 2;
      nir_shader_gather_info(copy, nir_shader_get_entrypoint(copy));
      NIR_PASS(_, copy, nir_lower_memory_model);
      NIR_PASS(_, copy, ac_nir_lower_mem_access_bit_sizes, gfx_level, false);
      NIR_PASS(_, copy, ac_nir_lower_intrinsics_to_args, &copy_args.ac,
               &(ac_nir_lower_intrinsics_to_args_options){
                  .gfx_level = gfx_level,
                  .hw_stage = AC_HW_VERTEX_SHADER,
                  .wave_size = 64,
                  .workgroup_size = 64,
               });
      struct geom_abi_state copy_abi = {.args = &copy_args, .gc = &gc, .copy = true};
      NIR_PASS(_, copy, nir_shader_intrinsics_pass, lower_geom_abi_instr, nir_metadata_control_flow, &copy_abi);
      NIR_PASS(_, copy, nir_opt_dce);
      NIR_PASS(_, copy, nir_opt_copy_prop);
      NIR_PASS(_, copy, nir_opt_constant_folding);
      NIR_PASS(_, copy, nir_opt_cse);
      NIR_PASS(_, copy, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(_, copy, nir_opt_shrink_vectors, true);
      NIR_PASS(_, copy, ac_nir_lower_global_access, gfx_level);
      NIR_PASS(_, copy, nir_lower_int64);
      NIR_PASS(_, copy, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
      NIR_PASS(_, copy, nir_lower_alu_width, ac_nir_opt_vectorize_cb, &gfx_level);
      optimize_algebraic(copy, gfx_level);
      NIR_PASS(_, copy, nir_lower_load_const_to_scalar);
      NIR_PASS(_, copy, nir_opt_copy_prop);
      NIR_PASS(_, copy, nir_opt_dce);
      NIR_PASS(_, copy, nir_opt_sink, nir_move_const_undef | nir_move_copies | nir_move_comparisons | nir_move_alu);
      NIR_PASS(_, copy, nir_opt_move, nir_move_const_undef | nir_move_comparisons | nir_move_copies |
                                       nir_dont_move_byte_word_vecs | nir_move_alu);
      if (getenv("PS4_ACO_PRINT_NIR")) {
         fprintf(stderr, "===== NIR stage geom_copy =====\n");
         nir_print_shader(copy, stderr);
      }
      struct aco_compiler_options opts_copy = opts;
      opts_copy.wgp_mode = false;
      struct aco_shader_info ainfo_copy = {
         .hw_stage = AC_HW_VERTEX_SHADER,
         .wave_size = 64,
         .workgroup_size = 64,
         .lds_size = 0,
      };
      void *priv_copy = &res_copy;
      aco_compile_shader(&opts_copy, &ainfo_copy, 1, &copy, &copy_args.ac, build_binary, &priv_copy);
      if (!res_copy.code)
         fail("ACO produced nothing for geometry copy shader");
      if (res_copy.config.scratch_bytes_per_wave)
         fail("geometry copy shader needs scratch (%u bytes per wave)", res_copy.config.scratch_bytes_per_wave);
      copy_num_vgprs = MAX2(res_copy.config.num_vgprs, copy_args.ac.num_vgprs_used);
      copy_rsrc1 = ((copy_num_vgprs - 1) / 4) | (res_copy.config.float_mode & 0xff) << 12 | 1u << 21 |
                   (res_copy.config.mem_ordered ? 1u << 27 : 0);
      copy_rsrc2 = (copy_num_user_sgprs & 0x1f) << 1 | ((copy_num_user_sgprs >> 5) & 1u) << 27;
   }

   /* Registers (COMPUTE_PGM_RSRC*, SPI_SHADER_PGM_RSRC*_VS/PS; gfx10 field positions, as RADV sets them). */
   const unsigned num_vgprs = MAX2(res.config.num_vgprs, args.ac.num_vgprs_used);
   const unsigned lds_alloc = DIV_ROUND_UP(lds_size, 512);
   uint32_t rsrc1, rsrc2;
   if (stage == MESA_SHADER_COMPUTE) {
      rsrc1 = ((num_vgprs - 1) / (cs_wave == 32 ? 8 : 4)) | (res.config.float_mode & 0xff) << 12 | 1u << 21 /* DX10_CLAMP */ |
              (wgp_mode ? 1u << 29 : 0) | (res.config.mem_ordered ? 1u << 30 : 0);
      rsrc2 = (num_user_sgprs & 0x1f) << 1 | (uses_wg_id ? 7u << 7 : 0) | (uses_tg_size ? 1u << 10 : 0) |
              2u << 11 /* TIDIG_COMP_CNT */ | (lds_alloc & 0x1ff) << 15;
   } else {
      if (lds_size && !is_ls_hs && !is_geom) {
         fail("LDS in a VS/PS/TES");
      }
      rsrc1 = ((num_vgprs - 1) / 4) | (res.config.float_mode & 0xff) << 12 | 1u << 21 /* DX10_CLAMP */;
      rsrc2 = (num_user_sgprs & 0x1f) << 1 | ((num_user_sgprs >> 5) & 1u) << 27;
      if (is_ls_hs) {
         rsrc1 |= (vgpr_comp_cnt & 3u) << 28 | (res.config.mem_ordered ? 1u << 24 : 0);
         if (res.config.wgp_mode)
            rsrc1 |= 1u << 26;
         rsrc2 |= (ac_shader_encode_lds_size(lds_size, gfx_level, MESA_SHADER_VERTEX) & 0x1ff) << 18;
      } else if (is_geom) {
         rsrc1 |= (geom_gs_vgpr_comp_cnt & 3u) << 29 | (res.config.mem_ordered ? 1u << 25 : 0) |
                  (res.config.wgp_mode ? 1u << 27 : 0);
         rsrc2 |= (geom_es_vgpr_comp_cnt & 3u) << 16 |
                  (ac_shader_encode_lds_size(lds_size, gfx_level, MESA_SHADER_VERTEX) & 0xffu) << 19;
      } else if (is_es) {
         rsrc1 |= (vgpr_comp_cnt & 3u) << 24 | (res.config.mem_ordered ? 1u << 27 : 0);
         rsrc2 |= 1u << 7; /* OC_LDS_EN: TES writes per-vertex outputs to offchip memory */
      } else if (is_vs)
         rsrc1 |= vgpr_comp_cnt << 24 | (res.config.mem_ordered ? 1u << 27 : 0);
      else
         rsrc1 |= res.config.mem_ordered ? 1u << 25 : 0;
   }

   size_t txt_size = 0;
   FILE *f = open_memstream(&out->txt, &txt_size);
   if (!f)
      fail("out of memory");
   fprintf(f, "abi ps4n-v2\nslot %u\nstage %s\n", SLOT, is_ps ? "ps" : is_cs ? "cs" : stage_name);
   if (is_vs || is_es) {
      /* radv_get_num_pos_exports: the distances are packed by ac_nir_export_position, clip first. */
      const unsigned nclip = util_bitcount(clip_dist_mask), ncull = util_bitcount(cull_dist_mask);
      const unsigned packed = BITFIELD_MASK(nclip + ncull);
      const unsigned misc = misc_exports(is_es ? tess_saved_outputs_written : vs_outputs_written);
      fprintf(f, "vgpr_comp_cnt %u\nparam_exports %u\n", vgpr_comp_cnt, num_params);
      fprintf(f, "clip_dist_mask 0x%02x\ncull_dist_mask 0x%02x\npos_exports %u\n", BITFIELD_MASK(nclip),
              BITFIELD_RANGE(nclip, ncull), 1 + !!(packed & 0x0f) + !!(packed & 0xf0) + !!misc);
      if (misc)
         fprintf(f, "misc_exports %u\n", misc);
   }
   if (is_ps)
      fprintf(f, "spi_ps_input_ena 0x%08x\nspi_ps_input_addr 0x%08x\nnum_interp %u\ncol_format 0x%08x\n"
                 "uses_discard %u\nz_format %u\n",
              res.config.spi_ps_input_ena, res.config.spi_ps_input_addr, num_interp, col_format,
              (unsigned)s->info.fs.uses_discard,
              /* as emit_ps_mrtz_export has it */
              ac_get_spi_shader_z_format(!!(s->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)),
                                         !!(s->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_STENCIL)),
                                         !!(s->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)), false));
   if (is_ls_hs)
      fprintf(f, "tess_num_patches %u\ntess_in_cp %u\ntess_out_cp %u\ntess_prim_mode %u\n"
                 "tess_lds_stride %u\ntess_mem_stride %u\ntess_patch_data_offset %u\ntess_num_mem_outputs %u\n"
                 "hs_vgpr_comp_cnt %u\ntess_offchip_ring_size %u\ntess_factor_ring_size %u\n"
                 "tess_total_ring_size %u\ntess_hs_offchip_param 0x%08x\n",
              tc.num_patches, tc.patch_vertices_in, tc.tess_vertices_out, tc.primitive_mode, tc.lds_stride,
              tc.mem_stride, tc.patch_data_offset, tc.num_tcs_mem_outputs, vgpr_comp_cnt,
              info.tess_offchip_ring_size, info.tess_factor_ring_size, info.total_tess_ring_size,
              info.hs_offchip_param);
   if (is_es)
      fprintf(f, "tess_in_cp %u\ntess_out_cp %u\ntess_prim_mode %u\ntessel_vgpr_comp_cnt %u\n"
                 "inputs_read 0x%llx\npatch_inputs_read 0x%llx\ntess_reads_tf %u\n",
              tc.patch_vertices_in, tc.tess_vertices_out, tc.primitive_mode, vgpr_comp_cnt,
              (unsigned long long)tess_saved_inputs_read, (unsigned long long)s->info.patch_inputs_read,
              (unsigned)tc.tes_reads_tf);
   if (is_geom) {
      const unsigned nclip = util_bitcount(clip_dist_mask), ncull = util_bitcount(cull_dist_mask);
      const unsigned packed = BITFIELD_MASK(nclip + ncull);
      fprintf(f, "vgpr_comp_cnt %u\nes_vgpr_comp_cnt %u\ngs_vgpr_comp_cnt %u\nparam_exports %u\n"
                 "esgs_itemsize %u\nvgt_esgs_ring_itemsize %u\n"
                 "gs_num_components %u %u %u %u\n"
                 "gs_vertices_in %u\ngs_vertices_out %u\ngs_invocations %u\n"
                 "gs_input_prim %u\ngs_output_prim %u\ngs_lds_size %u\n"
                 "gs_es_verts_per_subgroup %u\ngs_prims_per_subgroup %u\ngs_inst_prims_in_subgroup %u\n"
                 "es_outputs_written 0x%llx\ngs_inputs_read 0x%llx\ngs_outputs_written 0x%llx\n"
                 "clip_dist_mask 0x%02x\ncull_dist_mask 0x%02x\npos_exports %u\n",
              vgpr_comp_cnt, geom_es_vgpr_comp_cnt, geom_gs_vgpr_comp_cnt, num_params, gc.esgs_itemsize,
              gc.esgs_itemsize / 4, gc.num_components_per_stream[0], gc.num_components_per_stream[1],
              gc.num_components_per_stream[2], gc.num_components_per_stream[3], gc.vertices_in, gc.vertices_out,
              gc.invocations, gc.input_prim, gc.output_prim, gc.lds_size, gc.subgroup.es_verts_per_subgroup,
              gc.subgroup.gs_prims_per_subgroup, gc.subgroup.gs_inst_prims_in_subgroup,
              (unsigned long long)gc.es_outputs_written, (unsigned long long)gc.gs_inputs_read,
              (unsigned long long)gc.gs_outputs_written, BITFIELD_MASK(nclip), BITFIELD_RANGE(nclip, ncull),
              1 + !!(packed & 0x0f) + !!(packed & 0xf0) + !!misc_exports(gc.gs_outputs_written));
      if (misc_exports(gc.gs_outputs_written))
         fprintf(f, "misc_exports %u\n", misc_exports(gc.gs_outputs_written));
      for (unsigned slot = 0; slot < VARYING_SLOT_MAX; slot++) {
         if (geom_gs_param_slot(slot) && gc.param_offsets[slot] != AC_EXP_PARAM_UNDEFINED)
            fprintf(f, "gs_param_offset %u %u\n", slot, gc.param_offsets[slot]);
      }
      fprintf(f, "copy_code_size %u\ncopy_exec_size %u\ncopy_rsrc1 0x%08x\ncopy_rsrc2 0x%08x\n"
                 "copy_num_sgprs %u\ncopy_num_vgprs %u\ncopy_user_sgprs %u\n",
              res_copy.code_dw * 4, res_copy.exec_size, copy_rsrc1, copy_rsrc2, res_copy.config.num_sgprs,
              copy_num_vgprs, copy_num_user_sgprs);
   }
   fprintf(f, "code_size %u\nexec_size %u\n", res.code_dw * 4, res.exec_size);
   fprintf(f, "rsrc1 0x%08x\nrsrc2 0x%08x\nrsrc3 0x%08x\n", rsrc1, rsrc2, 0u);
   fprintf(f, "num_thread 0x%08x 0x%08x 0x%08x\n", s->info.workgroup_size[0], s->info.workgroup_size[1], s->info.workgroup_size[2]);
   fprintf(f, "num_sgprs %u\nnum_vgprs %u\nlds_size %u\nscratch_bytes_per_wave 0\nwave_size %u\n",
           res.config.num_sgprs, num_vgprs, lds_size, cs_wave);
   fprintf(f, "user_sgprs %u\ntable_sgpr 0\npush_offset %u\nworkgroup_id %d\ntg_size %d\n", num_user_sgprs,
           PUSH_OFFSET, uses_wg_id, uses_tg_size);
   fclose(f);
   out->code = res.code;
   out->code_dw = res.code_dw;
   out->disasm = res.disasm ? res.disasm : strdup("");
   out->num_sgprs = res.config.num_sgprs;
   out->num_vgprs = num_vgprs;
   out->lds_size = lds_size;
   out->rsrc1 = rsrc1;
   out->rsrc2 = rsrc2;
   res.code = NULL;
   res.disasm = NULL;
   if (is_geom) {
      size_t ctxt_size = 0;
      FILE *cf = open_memstream(&out->copy_txt, &ctxt_size);
      if (!cf)
         fail("out of memory");
      fprintf(cf, "abi ps4n-v2\nstage geom_copy\ncode_size %u\nexec_size %u\n"
                  "rsrc1 0x%08x\nrsrc2 0x%08x\nnum_sgprs %u\nnum_vgprs %u\nlds_size 0\n"
                  "scratch_bytes_per_wave 0\nwave_size 64\nuser_sgprs %u\n",
              res_copy.code_dw * 4, res_copy.exec_size, copy_rsrc1, copy_rsrc2, res_copy.config.num_sgprs,
              copy_num_vgprs, copy_num_user_sgprs);
      fclose(cf);
      out->copy_code = res_copy.code;
      out->copy_code_dw = res_copy.code_dw;
      out->copy_disasm = res_copy.disasm ? res_copy.disasm : strdup("");
      out->copy_num_sgprs = res_copy.config.num_sgprs;
      out->copy_num_vgprs = copy_num_vgprs;
      out->copy_lds_size = 0;
      out->copy_rsrc1 = copy_rsrc1;
      out->copy_rsrc2 = copy_rsrc2;
      res_copy.code = NULL;
      res_copy.disasm = NULL;
      if (lib.copy) {
         ralloc_free(lib.copy);
         lib.copy = NULL;
      }
   }
   if (s2) {
      ralloc_free(s2);
      lib.s2 = NULL;
   }
   ralloc_free(s);
   lib.s = NULL;
   glsl_type_singleton_decref();
   fail_ctx = NULL;
   return 0;
}

PS4ACO_API int
ps4aco_compile(const uint32_t *spv, size_t spv_words, const char *stage, unsigned col_format,
               struct ps4aco_out *out, char *err, size_t errlen)
{
   return ps4aco_compile_impl(spv, spv_words, NULL, 0, NULL, NULL, stage, col_format, out, err, errlen);
}

PS4ACO_API int
ps4aco_compile_tess(const uint32_t *spv, size_t spv_words, const uint32_t *spv_hs, size_t spv_hs_words,
                    const char *stage, const struct ps4aco_tess_opts *opts, struct ps4aco_out *out, char *err,
                    size_t errlen)
{
   return ps4aco_compile_impl(spv, spv_words, spv_hs, spv_hs_words, opts, NULL, stage, 0, out, err, errlen);
}

PS4ACO_API int
ps4aco_compile_geom(const uint32_t *spv_es, size_t spv_es_words, const uint32_t *spv_gs, size_t spv_gs_words,
                    const struct ps4aco_geom_opts *opts, struct ps4aco_out *out, char *err, size_t errlen)
{
   return ps4aco_compile_impl(spv_es, spv_es_words, spv_gs, spv_gs_words, NULL, opts, "geom", 0, out, err, errlen);
}

#ifndef PS4ACO_LIB
static void *
read_file(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      perror(path);
      exit(1);
   }
   fseek(f, 0, SEEK_END);
   *size = ftell(f);
   fseek(f, 0, SEEK_SET);
   void *data = malloc(*size);
   if (fread(data, 1, *size, f) != *size)
      exit(1);
   fclose(f);
   return data;
}

int
main(int argc, char **argv)
{
   if (argc < 3) {
      fprintf(stderr, "usage: ps4_aco IN.spv OUT [cs|vs|ps|es|ls_hs|geom] [COL_FORMAT] [--hs FILE] [--gs FILE] [--esgs-itemsize BYTES] [--tes-inputs HEX] [--tes-patch-inputs HEX] [--in-cp N] [--out-cp N] [--prim N]\n");
      return 1;
   }
   const char *stage_name = argc > 3 && strncmp(argv[3], "--", 2) ? argv[3] : "cs";
   const unsigned col_format = argc > 4 && strncmp(argv[4], "--", 2) ? (unsigned)strtoul(argv[4], NULL, 0) : 0;
   const char *hs_path = NULL, *gs_path = NULL;
   struct ps4aco_tess_opts tess_opts = {0};
   struct ps4aco_geom_opts geom_opts = {0};
   for (int i = 3; i < argc; i++) {
      if (!strcmp(argv[i], "--hs") && i + 1 < argc)
         hs_path = argv[++i];
      else if (!strcmp(argv[i], "--gs") && i + 1 < argc)
         gs_path = argv[++i];
      else if (!strcmp(argv[i], "--esgs-itemsize") && i + 1 < argc)
         geom_opts.esgs_itemsize = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--tes-inputs") && i + 1 < argc)
         tess_opts.tes_inputs_read = strtoull(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--tes-patch-inputs") && i + 1 < argc)
         tess_opts.tes_patch_inputs_read = strtoull(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--in-cp") && i + 1 < argc)
         tess_opts.in_cp = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--out-cp") && i + 1 < argc)
         tess_opts.out_cp = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--prim") && i + 1 < argc)
         tess_opts.prim_mode = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--num-patches") && i + 1 < argc)
         tess_opts.num_patches = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--mem-stride") && i + 1 < argc)
         tess_opts.mem_stride = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--patch-data-offset") && i + 1 < argc)
         tess_opts.patch_data_offset = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--tes-reads-tf") && i + 1 < argc)
         tess_opts.tes_reads_tf = strtoul(argv[++i], NULL, 0);
   }
   int family, gfx_level;
   if (ps4aco_chip(&family, &gfx_level)) {
      fprintf(stderr, "ps4_aco: cannot open or query the GPU\n");
      return 1;
   }
   printf("chip: family %d, gfx_level %d\n", family, gfx_level);
   size_t spv_size;
   uint32_t *spv = read_file(argv[1], &spv_size);
   uint32_t *spv_hs = NULL;
   size_t spv_hs_size = 0;
   const char *second_path = gs_path ? gs_path : hs_path;
   if (second_path)
      spv_hs = read_file(second_path, &spv_hs_size);
   setenv("PS4_ACO_DISASM", "1", 1);
   struct ps4aco_out out;
   char err[1024];
   const bool is_tess = !strcmp(stage_name, "ls_hs") || !strcmp(stage_name, "es");
   const bool is_geom = !strcmp(stage_name, "geom");
   int rc = is_tess ?
               ps4aco_compile_tess(spv, spv_size / 4, spv_hs, spv_hs_size / 4, stage_name, &tess_opts, &out, err, sizeof(err)) :
               is_geom ? ps4aco_compile_geom(spv, spv_size / 4, spv_hs, spv_hs_size / 4, &geom_opts, &out, err,
                                             sizeof(err)) :
                         ps4aco_compile(spv, spv_size / 4, stage_name, col_format, &out, err, sizeof(err));
   if (rc) {
      fprintf(stderr, "ps4_aco: %s\n", err);
      return 1;
   }
   char path[1024];
   snprintf(path, sizeof(path), "%s.bin", argv[2]);
   FILE *f = fopen(path, "wb");
   fwrite(out.code, 4, out.code_dw, f);
   fclose(f);
   snprintf(path, sizeof(path), "%s.s", argv[2]);
   f = fopen(path, "w");
   fputs(out.disasm, f);
   fclose(f);
   snprintf(path, sizeof(path), "%s.txt", argv[2]);
   f = fopen(path, "w");
   fputs(out.txt, f);
   fclose(f);
   printf("%s.bin: %u bytes, %u SGPRs, %u VGPRs, LDS %u, rsrc1 %08x rsrc2 %08x\n", argv[2], out.code_dw * 4,
          out.num_sgprs, out.num_vgprs, out.lds_size, out.rsrc1, out.rsrc2);
   if (is_geom) {
      snprintf(path, sizeof(path), "%s.copy.bin", argv[2]);
      f = fopen(path, "wb");
      fwrite(out.copy_code, 4, out.copy_code_dw, f);
      fclose(f);
      snprintf(path, sizeof(path), "%s.copy.s", argv[2]);
      f = fopen(path, "w");
      fputs(out.copy_disasm ? out.copy_disasm : "", f);
      fclose(f);
      snprintf(path, sizeof(path), "%s.copy.txt", argv[2]);
      f = fopen(path, "w");
      fputs(out.copy_txt ? out.copy_txt : "", f);
      fclose(f);
      printf("%s.copy.bin: %u bytes, %u SGPRs, %u VGPRs, rsrc1 %08x rsrc2 %08x\n", argv[2],
             out.copy_code_dw * 4, out.copy_num_sgprs, out.copy_num_vgprs, out.copy_rsrc1, out.copy_rsrc2);
   }
   ps4aco_free(&out);
   free(spv);
   return 0;
}
#endif
