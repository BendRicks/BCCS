/*
 * PS4 native prototype: the gfx10 depth and colour surfaces the native draw renders into, through Mesa's
 * own surface code (ac_surface + addrlib, the code RADV lays its images out with). Nothing here touches the
 * GPU: the device is only opened for the chip parameters.
 *
 *   ps4_dsurf [KIND] layout W H BPE
 *   ps4_dsurf [KIND] compare W H BPE RAW REF CLEAR [OUT]
 *   ps4_dsurf [KIND] linearize W H BPE RAW OUT
 *   ps4_dsurf texture W H D LEVELS BPE BLOCK IS3D IN OUT
 *
 * texture: lays out a sampled image (W x H texels, D slices of a 3D image or 1, LEVELS mips, BPE bytes per
 * element, BLOCK 1 for 4x4 block-compressed formats) the way RADV would without DCC, and writes IN (every mip
 * packed: slice, row, element, mip after mip; elements are blocks for BCn) to OUT in that layout through
 * addrlib's memory-to-surface copy. Prints "sw_mode M size BYTES align BYTES".
 * KIND: depth (the default), color, depthstencil (the depth plane of a depth + 8-bit stencil surface) or
 * stencil (its stencil plane; BPE stays the depth's).
 * color: a single-sample render target of BPE 1, 2, 4, 8 or 16 bytes without DCC or FMASK (what RADV allocates
 * for a colour attachment, minus the compression). CLEAR is then the texel's bytes in memory order as hex
 * (e.g. 102040ff); compare reports texels that differ in any byte and the largest difference of a channel
 * (8-bit channels for BPE 4, 16-bit for 2 and 8, 32-bit for 16); OUT is a PPM for BPE 4 (RGBA8) and 8 (RGBA16F).
 * depthstencil/stencil layout adds "stencil_offset O stencil_sw_mode S"; stencil compare reads REF as one byte
 * per texel and CLEAR as the stencil clear value, and finds each texel through addrlib's address equation.
 *
 *   ps4_dsurf layout W H BPE
 *       prints the layout addrlib picks for a W x H depth buffer of BPE bytes per texel, no HTILE:
 *       "sw_mode M size BYTES align BYTES epitch E pitch P"
 *   ps4_dsurf compare W H BPE RAW REF CLEAR [OUT.pgm]
 *       RAW: the surface as the GPU left it (ps4_draw); REF: the same depth buffer, linear (RADV's
 *       vkCmdCopyImageToBuffer). Converts RAW to linear with addrlib's surface-to-memory copy, checks a
 *       sample of texels against addrlib's address equation, and compares every texel with REF.
 *       CLEAR: the 32-bit value both buffers started with (counts the texels the draw wrote).
 *   ps4_dsurf [color|depth|depthstencil] linearize W H BPE RAW OUT
 *       RAW: a gfx10 surface of this layout; OUT: its texels linear, tightly packed W*H*BPE bytes.
 */
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ac_gpu_info.h"
#include "ac_linux_drm.h"
#include "ac_surface.h"
#include "addrlib/inc/addrinterface.h"
#include "drm-uapi/drm_fourcc.h"
#include "util/macros.h"

static void
die(const char *msg)
{
   fprintf(stderr, "ps4_dsurf: %s\n", msg);
   exit(1);
}

static void *
read_file(const char *path, size_t want)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      die(path);
   void *p = malloc(want ? want : 1);
   size_t got = fread(p, 1, want, f);
   if (got != want || fgetc(f) != EOF) {
      fprintf(stderr, "ps4_dsurf: %s: %zu bytes, want %zu\n", path, got, want);
      exit(1);
   }
   fclose(f);
   return p;
}

static unsigned
hexbytes(const char *s, uint8_t *out, unsigned max)
{
   unsigned n = 0;
   if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
      s += 2;
   while (s[0] && s[1] && n < max) {
      char b[3] = {s[0], s[1], 0};
      out[n++] = (uint8_t)strtoul(b, NULL, 16);
      s += 2;
   }
   return s[0] ? 0 : n;
}

static float
half_to_float(uint16_t h)
{
   const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
   float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m | 0x400), (int)e - 25);
   return h & 0x8000 ? -v : v;
}

static int texture_main(int argc, char **argv);

int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "texture"))
      return texture_main(argc - 1, argv + 1);
   enum { DEPTH, COLOR, DEPTHSTENCIL, STENCIL } kind = DEPTH;
   if (argc > 1 && (!strcmp(argv[1], "color") || !strcmp(argv[1], "depth") || !strcmp(argv[1], "depthstencil") ||
                    !strcmp(argv[1], "stencil"))) {
      kind = !strcmp(argv[1], "color") ? COLOR : !strcmp(argv[1], "depth") ? DEPTH
             : !strcmp(argv[1], "stencil") ? STENCIL : DEPTHSTENCIL;
      argv++;
      argc--;
   }
   const bool color = kind == COLOR, stencil = kind == DEPTHSTENCIL || kind == STENCIL;
   const bool linearize = argc > 1 && !strcmp(argv[1], "linearize");
   const bool htile = argc > 1 && !strcmp(argv[1], "htile"); /* the layout of the HTILE beside such a surface */
   if (argc < 5 || (strcmp(argv[1], "layout") && strcmp(argv[1], "compare") && !linearize && !htile) ||
       (!strcmp(argv[1], "compare") && argc < 8) || (linearize && (argc < 7 || kind == STENCIL)))
      die("usage: [depth|color|depthstencil|stencil] layout W H BPE | compare W H BPE RAW REF CLEAR [OUT] | "
          "linearize W H BPE RAW OUT");
   const unsigned w = strtoul(argv[2], NULL, 0), h = strtoul(argv[3], NULL, 0), bpe = strtoul(argv[4], NULL, 0);
   if (!w || !h || w > 16384 || h > 16384 ||
       (color ? (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) : (bpe != 2 && bpe != 4)))
      die("bad size or bytes per texel (depth 2 or 4, colour 1, 2, 4, 8 or 16)");

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   uint32_t drm_major, drm_minor;
   ac_drm_device *dev;
   struct radeon_info info;
   memset(&info, 0, sizeof(info));
   if (fd < 0 || ac_drm_device_initialize(fd, false, &drm_major, &drm_minor, &dev))
      die("cannot open the GPU");
   info.drm_major = drm_major;
   info.drm_minor = drm_minor;
   if (!ac_query_gpu_info(fd, dev, &info, false, false))
      die("cannot query the GPU");
   uint64_t max_align;
   struct ac_addrlib *addrlib = ac_addrlib_create(&info, &max_align);
   if (!addrlib)
      die("addrlib");

   /* What RADV asks for a single-sample, single-level D16/D32 (+S8) attachment, minus HTILE (the native draw
    * has no HiZ buffer), or a colour attachment without DCC/FMASK. */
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
                          : RADEON_SURF_ZBUFFER | (htile ? 0 : RADEON_SURF_NO_HTILE) | RADEON_SURF_NO_STENCIL_ADJUST |
                               (stencil ? RADEON_SURF_SBUFFER : 0);
   cfg.modifier = DRM_FORMAT_MOD_INVALID;
   struct radeon_surf surf;
   memset(&surf, 0, sizeof(surf));
   surf.blk_w = surf.blk_h = 1;
   surf.bpe = bpe;
   surf.flags = cfg.surf_flags;
   surf.modifier = DRM_FORMAT_MOD_INVALID;
   if (ac_compute_surface(addrlib, &info, &cfg, RADEON_SURF_MODE_2D, &surf))
      die("ac_compute_surface failed");
   if (info.gfx_level < GFX10 || info.gfx_level >= GFX11)
      die("only gfx10");
   if (htile) {
      const struct gfx9_meta_equation *q = &surf.u.gfx9.zs.htile_equation;
      printf("sw_mode %u surf %" PRIu64 " meta_offset %" PRIu64 " meta_size %" PRIu64 " align %u block %ux%u gb %08x coherent %u",
             surf.u.gfx9.swizzle_mode, surf.surf_size, (uint64_t)surf.meta_offset, (uint64_t)surf.meta_size, 1u << surf.meta_alignment_log2,
             q->meta_block_width, q->meta_block_height, info.gb_addr_config, !info.tcc_rb_non_coherent);
      for (unsigned i = 0; i < ARRAY_SIZE(q->u.gfx10_bits); i++)
         printf("%s%x", i % 4 ? "," : " ", q->u.gfx10_bits[i]);
      printf("\n");
      return 0;
   }
   if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset)
      die("unexpected tile swizzle or metadata");
   if (stencil && (!surf.has_stencil || !surf.u.gfx9.zs.stencil_offset ||
                   surf.u.gfx9.zs.stencil_offset + surf.stencil_surf_size > surf.total_size))
      die("no stencil plane");
   if (!stencil && surf.total_size != surf.surf_size)
      die("surface size and total size differ");

   if (!strcmp(argv[1], "layout")) {
      printf("sw_mode %u size %" PRIu64 " align %u epitch %u pitch %u", surf.u.gfx9.swizzle_mode, surf.total_size,
             1u << surf.surf_alignment_log2, surf.u.gfx9.epitch, surf.u.gfx9.surf_pitch);
      if (stencil)
         printf(" stencil_offset %" PRIu64 " stencil_sw_mode %u", (uint64_t)surf.u.gfx9.zs.stencil_offset,
                surf.u.gfx9.zs.stencil_swizzle_mode);
      printf("\n");
      return 0;
   }

   /* RAW: the whole surface (with a stencil plane: depth, then stencil at stencil_offset; total_size). */
   uint8_t *raw = read_file(argv[5], surf.total_size);
   if (linearize) {
      uint8_t *lin = calloc((size_t)w * h, bpe);
      struct ac_surface_copy_region r;
      memset(&r, 0, sizeof(r));
      r.surf_ptr = raw;
      r.host_ptr = lin;
      r.extent.width = w;
      r.extent.height = h;
      r.extent.depth = 1;
      r.num_layers = 1;
      r.mem_row_pitch = (uint64_t)w * bpe;
      r.mem_slice_pitch = (uint64_t)w * h * bpe;
      if (!ac_surface_copy_surface_to_mem(addrlib, &info, &surf, &cfg.info, &r))
         die("addrlib surface-to-memory copy failed");
      unsigned checked = 0;
      for (unsigned i = 0; i < 4096; i++) {
         const unsigned x = (i * 2654435761u) % w, y = (i * 40503u + i / 7) % h;
         const uint64_t a = ac_surface_addr_from_coord(addrlib, &info, &surf, &cfg.info, 0, x, y, 0, false);
         if (a + bpe > surf.surf_size || memcmp(raw + a, lin + ((size_t)y * w + x) * bpe, bpe))
            die("addrlib copy and address equation disagree");
         checked++;
      }
      FILE *f = fopen(argv[6], "wb");
      const size_t bytes = (size_t)w * h * bpe;
      if (!f || fwrite(lin, 1, bytes, f) != bytes || fclose(f))
         die(argv[6]);
      printf("linearized %ux%u bpe %u sw_mode %u size %" PRIu64 " -> %s (%zu bytes)\n", w, h, bpe,
             surf.u.gfx9.swizzle_mode, surf.total_size, argv[6], bytes);
      free(lin);
      free(raw);
      ac_addrlib_destroy(addrlib);
      return 0;
   }
   if (kind == STENCIL) {
      const unsigned clear = strtoul(argv[7], NULL, 0) & 0xff;
      uint8_t *ref = read_file(argv[6], (size_t)w * h);
      uint8_t *lin = malloc((size_t)w * h);
      size_t written = 0, diff = 0;
      for (unsigned y = 0; y < h; y++) {
         for (unsigned x = 0; x < w; x++) {
            /* The stencil plane: its own swizzle mode at stencil_offset, 8 bits per texel. (Mesa's
             * ac_surface_addr_from_coord has no stencil mode: its last argument is is_3d.) */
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
            if (Addr2ComputeSurfaceAddrFromCoord(ac_addrlib_get_handle(addrlib), &in, &o) != ADDR_OK)
               die("addrlib: stencil address");
            const uint64_t a = surf.u.gfx9.zs.stencil_offset + o.addr;
            if (a >= surf.total_size)
               die("stencil address outside the surface");
            const uint8_t g = raw[a], e = ref[(size_t)y * w + x];
            lin[(size_t)y * w + x] = g;
            written += g != clear;
            if (g != e && diff++ < 6)
               printf("  stencil (%u,%u): native %#x, RADV %#x\n", x, y, g, e);
         }
      }
      if (argc > 8) {
         FILE *f = fopen(argv[8], "wb");
         if (f) {
            fprintf(f, "P5\n%u %u\n255\n", w, h);
            fwrite(lin, 1, (size_t)w * h, f);
            fclose(f);
         }
      }
      printf("%s: stencil %ux%u sw_mode %u at %" PRIu64 ": %zu texels written; %zu of %zu stencil values differ "
             "from RADV's (every texel through addrlib's stencil address equation)\n",
             diff ? "FAIL" : "PASS", w, h, surf.u.gfx9.zs.stencil_swizzle_mode,
             (uint64_t)surf.u.gfx9.zs.stencil_offset, written, diff, (size_t)w * h);
      ac_addrlib_destroy(addrlib);
      return diff ? 2 : 0;
   }

   uint8_t clearb[16];
   uint32_t clear = 0;
   if (color) {
      if (hexbytes(argv[7], clearb, 16) != bpe)
         die("CLEAR: the texel's bytes as hex, BPE of them");
   } else {
      clear = strtoul(argv[7], NULL, 0);
      memcpy(clearb, &clear, 4);
   }
   uint8_t *ref = read_file(argv[6], (size_t)w * h * bpe);
   uint8_t *lin = calloc((size_t)w * h, bpe);
   struct ac_surface_copy_region r;
   memset(&r, 0, sizeof(r));
   r.surf_ptr = raw;
   r.host_ptr = lin;
   r.extent.width = w;
   r.extent.height = h;
   r.extent.depth = 1;
   r.num_layers = 1;
   r.mem_row_pitch = (uint64_t)w * bpe;
   r.mem_slice_pitch = (uint64_t)w * h * bpe;
   if (!ac_surface_copy_surface_to_mem(addrlib, &info, &surf, &cfg.info, &r))
      die("addrlib surface-to-memory copy failed");
   /* The copy and the per-texel address equation must agree. */
   unsigned checked = 0;
   for (unsigned i = 0; i < 4096; i++) {
      const unsigned x = (i * 2654435761u) % w, y = (i * 40503u + i / 7) % h;
      const uint64_t a = ac_surface_addr_from_coord(addrlib, &info, &surf, &cfg.info, 0, x, y, 0, false);
      if (a + bpe > surf.surf_size || memcmp(raw + a, lin + ((size_t)y * w + x) * bpe, bpe))
         die("addrlib copy and address equation disagree");
      checked++;
   }

   size_t written = 0, diff = 0;
   uint32_t max_ulp = 0;
   if (color) { /* any format: texels compared byte for byte, channel differences by the channel size */
      const unsigned cb = bpe == 4 || bpe == 1 ? 1 : bpe == 16 ? 4 : 2;
      for (size_t i = 0; i < (size_t)w * h; i++) {
         const uint8_t *g = lin + i * bpe, *e = ref + i * bpe;
         written += memcmp(g, clearb, bpe) != 0;
         if (memcmp(g, e, bpe)) {
            for (unsigned c = 0; c < bpe; c += cb) {
               uint32_t gv = 0, ev = 0;
               memcpy(&gv, g + c, cb);
               memcpy(&ev, e + c, cb);
               const uint32_t d = gv > ev ? gv - ev : ev - gv;
               max_ulp = d > max_ulp ? d : max_ulp;
            }
            if (diff++ < 6) {
               printf("  texel (%zu,%zu): native ", i % w, i / w);
               for (unsigned c = 0; c < bpe; c++)
                  printf("%02x", g[c]);
               printf(", RADV ");
               for (unsigned c = 0; c < bpe; c++)
                  printf("%02x", e[c]);
               printf("\n");
            }
         }
      }
      if (argc > 8 && (bpe == 4 || bpe == 8)) {
         FILE *f = fopen(argv[8], "wb");
         if (f) {
            fprintf(f, "P6\n%u %u\n255\n", w, h);
            for (size_t i = 0; i < (size_t)w * h; i++) {
               if (bpe == 4) {
                  fwrite(lin + i * 4, 1, 3, f);
                  continue;
               }
               for (int c = 0; c < 3; c++) {
                  uint16_t hv;
                  memcpy(&hv, lin + i * 8 + c * 2, 2);
                  float v = half_to_float(hv);
                  v = isnan(v) ? 0 : v < 0 ? 0 : v > 1 ? 1 : v;
                  fputc((int)lroundf(v * 255), f);
               }
            }
            fclose(f);
         }
      }
      printf("%s: colour %ux%u %u bytes/texel sw_mode %u: %zu texels drawn; %zu of %zu texels differ from RADV's "
             "(max channel difference %u); %u texel addresses checked against addrlib\n",
             diff ? "FAIL" : "PASS", w, h, bpe, surf.u.gfx9.swizzle_mode, written, diff, (size_t)w * h, max_ulp,
             checked);
      ac_addrlib_destroy(addrlib);
      return diff ? 2 : 0;
   }
   for (size_t i = 0; i < (size_t)w * h; i++) {
      uint32_t g = 0, e = 0;
      memcpy(&g, lin + i * bpe, bpe);
      memcpy(&e, ref + i * bpe, bpe);
      written += g != (clear & (bpe == 4 ? 0xffffffffu : 0xffffu));
      if (g != e) {
         const uint32_t u = g > e ? g - e : e - g;
         max_ulp = u > max_ulp ? u : max_ulp;
         if (diff++ < 6) {
            float gf, ef;
            memcpy(&gf, &g, 4);
            memcpy(&ef, &e, 4);
            printf("  texel (%zu,%zu): native %#x, RADV %#x", i % w, i / w, g, e);
            if (bpe == 4)
               printf(" (%.9g vs %.9g)", gf, ef);
            printf("\n");
         }
      }
   }
   if (argc > 8) {
      /* A picture of the result: depth 0..1 -> white..black (D32 float) or the raw D16 value. */
      FILE *f = fopen(argv[8], "wb");
      if (f) {
         fprintf(f, "P5\n%u %u\n255\n", w, h);
         for (size_t i = 0; i < (size_t)w * h; i++) {
            float v;
            if (bpe == 4)
               memcpy(&v, lin + i * 4, 4);
            else
               v = (lin[i * 2] | lin[i * 2 + 1] << 8) / 65535.0f;
            v = isnan(v) ? 0 : v < 0 ? 0 : v > 1 ? 1 : v;
            fputc(255 - (int)lroundf(v * 255), f);
         }
         fclose(f);
      }
   }
   const int ok = diff == 0;
   printf("%s: depth %ux%u sw_mode %u: %zu texels written; %zu of %zu texels differ from RADV's depth "
          "(max difference %u units); %u texel addresses checked against addrlib\n",
          ok ? "PASS" : "FAIL", w, h, surf.u.gfx9.swizzle_mode, written, diff, (size_t)w * h, max_ulp, checked);
   ac_addrlib_destroy(addrlib);
   return ok ? 0 : 2;
}

static struct ac_addrlib *
open_addrlib(struct radeon_info *info)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   uint32_t drm_major, drm_minor;
   ac_drm_device *dev;
   memset(info, 0, sizeof(*info));
   if (fd < 0 || ac_drm_device_initialize(fd, false, &drm_major, &drm_minor, &dev))
      die("cannot open the GPU");
   info->drm_major = drm_major;
   info->drm_minor = drm_minor;
   if (!ac_query_gpu_info(fd, dev, info, false, false))
      die("cannot query the GPU");
   if (info->gfx_level < GFX10 || info->gfx_level >= GFX11)
      die("only gfx10");
   uint64_t max_align;
   struct ac_addrlib *addrlib = ac_addrlib_create(info, &max_align);
   if (!addrlib)
      die("addrlib");
   return addrlib;
}

/* texture W H D LEVELS BPE BLOCK IS3D IN OUT */
static int
texture_main(int argc, char **argv)
{
   if (argc != 10)
      die("usage: texture W H D|LAYERS LEVELS BPE BLOCK IS3D IN OUT");
   const unsigned w = strtoul(argv[1], NULL, 0), h = strtoul(argv[2], NULL, 0), d = strtoul(argv[3], NULL, 0);
   const unsigned levels = strtoul(argv[4], NULL, 0), bpe = strtoul(argv[5], NULL, 0);
   const bool block = strtoul(argv[6], NULL, 0), is3d = strtoul(argv[7], NULL, 0);
   if (!w || !h || !d || w > 16384 || h > 16384 || d > 8192 || !levels || levels > 15 ||
       (bpe != 1 && bpe != 2 && bpe != 4 && bpe != 8 && bpe != 16) || (block && bpe != 8 && bpe != 16) ||
       (!is3d && d > 2048))
      die("bad texture size, levels or bytes per element");
   /* D: the volume depth (IS3D 1), or the number of array layers (IS3D 0; a PS4 cube map is a 2D array of
    * 6 faces per cube, as shadPS4 samples it). Every layer has every mip. */
   const unsigned layers = is3d ? 1 : d;
   const unsigned b = block ? 4 : 1;
   /* addrlib sizes mips in elements: max(1, (W / 4) >> mip) for BCn, which must be the hardware's
    * ceil(max(1, W >> mip) / 4) (true for power-of-two sizes) or the mips would not line up. */
   for (unsigned m = 0; m < levels; m++) {
      const unsigned hw_w = DIV_ROUND_UP(MAX2(w >> m, 1u), b), hw_h = DIV_ROUND_UP(MAX2(h >> m, 1u), b);
      if (hw_w != MAX2(DIV_ROUND_UP(w, b) >> m, 1u) || hw_h != MAX2(DIV_ROUND_UP(h, b) >> m, 1u))
         die("block-compressed mip chain whose block counts do not halve evenly");
   }
   struct radeon_info info;
   struct ac_addrlib *addrlib = open_addrlib(&info);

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
   if (ac_compute_surface(addrlib, &info, &cfg, RADEON_SURF_MODE_2D, &surf))
      die("ac_compute_surface failed");
   if (surf.tile_swizzle || surf.meta_offset || surf.u.gfx9.surf_offset || surf.total_size != surf.surf_size)
      die("unexpected tile swizzle or metadata");

   uint64_t packed = 0;
   for (unsigned m = 0; m < levels; m++)
      packed += (uint64_t)DIV_ROUND_UP(MAX2(w >> m, 1u), b) * DIV_ROUND_UP(MAX2(h >> m, 1u), b) *
                (is3d ? MAX2(d >> m, 1u) : layers) * bpe;
   uint8_t *in = read_file(argv[8], packed);
   /* The surface through addrlib's memory-to-surface copy, mip by mip; every element is then checked
    * against addrlib's address equation (ac_surface_addr_from_coord). The result was compared byte for
    * byte with RADV's own memory for the same image after vkCmdCopyBufferToImage (ps4_shc draw with
    * PS4_DIAG_DUMP_IMAGES): identical. */
   uint8_t *out = calloc(1, surf.total_size);
   size_t o = 0;
   for (unsigned m = 0; m < levels; m++) {
      const unsigned ew = DIV_ROUND_UP(MAX2(w >> m, 1u), b), eh = DIV_ROUND_UP(MAX2(h >> m, 1u), b);
      const unsigned ed = is3d ? MAX2(d >> m, 1u) : layers;
      struct ac_surface_copy_region r;
      memset(&r, 0, sizeof(r));
      r.surf_ptr = out;
      r.host_ptr = in + o;
      r.level = m;
      /* Extent in elements, pitches in bytes (addrlib's memRowPitch / memSlicePitch). */
      r.extent.width = ew;
      r.extent.height = eh;
      r.extent.depth = is3d ? ed : 1;
      r.num_layers = is3d ? 1 : layers;
      r.mem_row_pitch = (uint64_t)ew * bpe;
      r.mem_slice_pitch = (uint64_t)ew * eh * bpe;
      if (!ac_surface_copy_mem_to_surface(addrlib, &info, &surf, &cfg.info, &r))
         die("addrlib memory-to-surface copy failed");
      o += (size_t)ew * eh * ed * bpe;
   }
   unsigned eq_bad_levels = 0;
   o = 0;
   for (unsigned m = 0; m < levels; m++) {
      const unsigned ew = DIV_ROUND_UP(MAX2(w >> m, 1u), b), eh = DIV_ROUND_UP(MAX2(h >> m, 1u), b);
      const unsigned ed = is3d ? MAX2(d >> m, 1u) : layers;
      bool bad = false;
      for (unsigned z = 0; z < ed; z++)
         for (unsigned y = 0; y < eh; y++)
            for (unsigned x = 0; x < ew; x++, o += bpe) {
               const uint64_t a = ac_surface_addr_from_coord(addrlib, &info, &surf, &cfg.info, m, x, y, z, is3d);
               bad |= a + bpe > surf.total_size || memcmp(out + a, in + o, bpe);
            }
      eq_bad_levels += bad;
   }
   FILE *f = fopen(argv[9], "wb");
   if (!f || fwrite(out, 1, surf.total_size, f) != surf.total_size || fclose(f))
      die(argv[9]);
   printf("sw_mode %u size %" PRIu64 " align %u\n", surf.u.gfx9.swizzle_mode, surf.total_size,
          1u << surf.surf_alignment_log2);
   if (eq_bad_levels) {
      fprintf(stderr, "ps4_dsurf: ac_surface_addr_from_coord disagrees with the copy on %u of %u mips\n",
              eq_bad_levels, levels);
      die("texture layout check");
   }
   ac_addrlib_destroy(addrlib);
   return 0;
}
