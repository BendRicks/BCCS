/*
 * ps4_aco as a library (libps4aco.so): SPIR-V from shadPS4's recompiler -> gfx1013 code with the ps4n-v2 ABI.
 * The CLI (ps4_aco.c's main) writes out.code to OUT.bin, out.txt to OUT.txt, out.disasm to OUT.s.
 * MIT, like the Mesa code it follows.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(PS4ACO_LIB)
#define PS4ACO_API __attribute__((visibility("default")))
#else
#define PS4ACO_API
#endif

struct ps4aco_out {
   uint32_t *code;
   uint32_t code_dw;
   char *txt;    /* the OUT.txt text: ABI, registers */
   char *disasm; /* ACO's disassembly */
   unsigned num_sgprs, num_vgprs, lds_size;
   uint32_t rsrc1, rsrc2;
   /* Geometry only: the separate GS copy shader (HW VS slot). */
   uint32_t *copy_code;
   uint32_t copy_code_dw;
   char *copy_txt;
   char *copy_disasm;
   unsigned copy_num_sgprs, copy_num_vgprs, copy_lds_size;
   uint32_t copy_rsrc1, copy_rsrc2;
};

enum { PS4ACO_SURF_DEPTH, PS4ACO_SURF_COLOR, PS4ACO_SURF_DEPTHSTENCIL };
struct ps4aco_layout {
   unsigned sw_mode, stencil_sw_mode;
   uint64_t size, total_size, stencil_offset; /* ps4_dsurf's "size" is total_size */
};

/* A sampled texture laid out by addrlib (ps4_dsurf texture). data is malloc'd; free with ps4aco_texture_free. */
struct ps4aco_texture {
   unsigned sw_mode, align;
   uint64_t size;
   void *data;
};

/* The chip from the kernel driver (opened once per process). 0 on success. */
PS4ACO_API int ps4aco_chip(int *family, int *gfx_level);
/* The chip query as bytes (returns the size; copies when `size` matches) / taken from another process instead
 * of opening the GPU here (call before anything else). */
PS4ACO_API size_t ps4aco_chip_info(void *out, size_t size);
PS4ACO_API int ps4aco_set_chip_info(const void *in, size_t size);
/* stage: "cs", "vs" or "ps"; col_format: SPI_SHADER_COL_FORMAT for a PS. 0 on success; -1 with err set. */
PS4ACO_API int ps4aco_compile(const uint32_t *spv, size_t spv_words, const char *stage, unsigned col_format,
                              struct ps4aco_out *out, char *err, size_t errlen);
struct ps4aco_tess_opts {
   uint64_t tes_inputs_read, tes_patch_inputs_read;
   unsigned in_cp, out_cp, prim_mode; /* HS input/output patch vertices and tess primitive mode */
   unsigned num_patches, mem_stride, patch_data_offset; /* TES: values from the HS compile */
   unsigned tes_reads_tf;
};
/* stage "ls_hs": merged LS+HS (spv=LS, spv_hs=HS); stage "es": tessellation evaluation (HW VS slot). */
PS4ACO_API int ps4aco_compile_tess(const uint32_t *spv, size_t spv_words, const uint32_t *spv_hs,
                                   size_t spv_hs_words, const char *stage, const struct ps4aco_tess_opts *opts,
                                   struct ps4aco_out *out, char *err, size_t errlen);
struct ps4aco_geom_opts {
   /* Captured VGT_ESGS_RING_ITEMSIZE * 4, in bytes; 0 derives it from the linked IO. */
   unsigned esgs_itemsize;
};
/* Legacy geometry: merged ES (spv_es) + GS (spv_gs) plus a separate GS copy shader. */
PS4ACO_API int ps4aco_compile_geom(const uint32_t *spv_es, size_t spv_es_words,
                                   const uint32_t *spv_gs, size_t spv_gs_words,
                                   const struct ps4aco_geom_opts *opts, struct ps4aco_out *out,
                                   char *err, size_t errlen);
PS4ACO_API int ps4aco_surface_layout(int kind, unsigned w, unsigned h, unsigned bpe, struct ps4aco_layout *out,
                                     char *err, size_t errlen);
/* Copy the top-left VIEW_W x VIEW_H texels out of a surface laid out by ps4aco_surface_layout(kind, w, h, bpe)
 * into a tightly packed linear buffer (VIEW_W * VIEW_H * bpe bytes). Used to sample a native render target
 * through a T# view that is smaller than the allocated surface. RAW_SIZE must cover the full surface. 0 on
 * success; -1 with err set. */
PS4ACO_API int ps4aco_surface_linearize(int kind, unsigned w, unsigned h, unsigned bpe, unsigned view_w,
                                        unsigned view_h, const void *raw, size_t raw_size, void *out, char *err,
                                        size_t errlen);
/* Lay out a tightly packed W x H plane into a surface laid out by ps4aco_surface_layout(kind, w, h, bpe).
 * PLANE is 0 for colour/depth and the depth plane of depthstencil, 1 for the stencil plane (LINEAR holds
 * one byte per texel then). RAW must cover the layout's total size. Writes only the selected plane. */
PS4ACO_API int ps4aco_surface_tile(int kind, unsigned w, unsigned h, unsigned bpe, int plane, const void *linear,
                                   void *raw, size_t raw_size, char *err, size_t errlen);
/* Same copy as ps4aco_surface_tile, returning 2 when RAW was written non-temporally and no cache flush is
 * needed, 0 when the caller must flush, -1 on error. */
PS4ACO_API int ps4aco_surface_tile_nt(int kind, unsigned w, unsigned h, unsigned bpe, int plane,
                                      const void *linear, void *raw, size_t raw_size, char *err, size_t errlen);
/* Patch the top-left W x H region of a target surface from a packed LINEAR image with PITCH texels per row.
 * Returns 2 when written non-temporally (no flush needed), 1 when unsupported (use linearize+tile), -1 error. */
PS4ACO_API int ps4aco_surface_patch_nt(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w, unsigned h,
                                       const void *linear, unsigned pitch, void *raw, size_t raw_size,
                                       char *err, size_t errlen);
/* Lay out packed linear mips of a sampled image (W x H, D slices of a 3D image or LAYERS, LEVELS mips, BPE bytes
 * per element, BLOCK 1 for 4x4 block compression) the way ps4_dsurf texture does. 0 on success; -1 with err. */
PS4ACO_API int ps4aco_texture(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe, unsigned block,
                              int is3d, const void *packed, struct ps4aco_texture *out, char *err, size_t errlen);
/* From now on this thread copies surfaces alone, with its own addrlib handle (0: ok). */
PS4ACO_API int ps4aco_thread_alone(void);

/* Same layout as ps4aco_texture, but write directly into DST when DST is large enough (returns 0).
 * With DST == NULL or DST_SIZE < the needed size this only fills the layout outputs and returns 1. */
PS4ACO_API int ps4aco_texture_into(unsigned w, unsigned h, unsigned d, unsigned levels, unsigned bpe,
                                   unsigned block, int is3d, const void *packed, void *dst, size_t dst_size,
                                   unsigned *sw_mode, uint64_t *out_size, unsigned *out_align, char *err,
                                   size_t errlen);
/* Write ONE slice Z (W x H, BPE bytes/element, tightly packed LIN_SLICE) of a single-mip 2D array of LAYERS
 * slices into DST, which already holds the array laid out by ps4aco_texture/_into for the same geometry.
 * SW_MODE must be the swizzle mode that call returned (checked; -1 on mismatch). Only the texels of slice Z
 * are written, through the same addrlib surface the whole-array call builds (so slice-dependent XOR is
 * honoured). Returns 0 on success, 1 when DST_SIZE is smaller than the array, -1 on error. */
PS4ACO_API int ps4aco_texture_slice_into(unsigned w, unsigned h, unsigned layers, unsigned bpe, unsigned sw_mode,
                                         unsigned z, const void *lin_slice, void *dst, size_t dst_size,
                                         char *err, size_t errlen);
/* Combined target-view retile: target layout of TW x TH -> sampled layout of the top-left W x H view,
 * without a linear intermediate. Returns 1 when only the layout outputs were filled (DST null/small),
 * 2 when the direct path is unavailable and the caller should fall back to linearize+texture_into. */
PS4ACO_API int ps4aco_target_view_into(int kind, unsigned tw, unsigned th, unsigned bpe, unsigned w,
                                       unsigned h, const void *raw, size_t raw_size, void *dst,
                                       size_t dst_size, unsigned *sw_mode, uint64_t *out_size,
                                       unsigned *out_align, char *err, size_t errlen);
PS4ACO_API void ps4aco_texture_free(struct ps4aco_texture *out);
PS4ACO_API void ps4aco_free(struct ps4aco_out *out);

#ifdef __cplusplus
}
#endif
