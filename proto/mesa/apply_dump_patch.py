#!/usr/bin/env python3
"""Adds RADV_PS4PROTO_DUMP=<prefix> to radv_pipeline_compute.c: after a compute shader is compiled,
writes <prefix>.bin (the gfx1013 code) and <prefix>.txt (registers and user SGPR layout).
The same for graphics pipelines (radv_pipeline_graphics.c): <prefix>.vs.bin/.txt and <prefix>.ps.bin/.txt.
Prototype only; this RADV build is used to compile and for reference draws, never as the system driver."""
import sys
path = sys.argv[1] + "/src/amd/vulkan/radv_pipeline_compute.c"
src = open(path).read()
if "RADV_PS4PROTO_DUMP" in src:
    print("compute: already patched")
    src = None
anchor = "   cs_stage.feedback.duration += os_time_get_nano() - stage_start;\n"
assert src is None or src.count(anchor) == 1, "anchor not found"
hook = anchor + r'''
   {
      const char *ps4_dump = getenv("RADV_PS4PROTO_DUMP");
      const struct radv_shader *cs = pipeline->base.shaders[MESA_SHADER_COMPUTE];
      if (ps4_dump && cs && cs->alloc) {
         char path[1024];
         snprintf(path, sizeof(path), "%s.bin", ps4_dump);
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite((const char *)cs->alloc->arena->ptr + cs->alloc->offset, 1, cs->code_size, f);
            fclose(f);
         }
         snprintf(path, sizeof(path), "%s.txt", ps4_dump);
         f = fopen(path, "w");
         if (f) {
            fprintf(f, "code_size %u\nexec_size %u\n", cs->code_size, cs->exec_size);
            fprintf(f, "rsrc1 0x%08x\nrsrc2 0x%08x\nrsrc3 0x%08x\n", cs->config.rsrc1, cs->config.rsrc2,
                    cs->config.rsrc3);
            fprintf(f, "resource_limits 0x%08x\n", cs->regs.cs.compute_resource_limits);
            fprintf(f, "num_thread 0x%08x 0x%08x 0x%08x\n", cs->regs.cs.compute_num_thread_x,
                    cs->regs.cs.compute_num_thread_y, cs->regs.cs.compute_num_thread_z);
            fprintf(f, "num_sgprs %u\nnum_vgprs %u\nlds_size %u\nscratch_bytes_per_wave %u\n",
                    cs->config.num_sgprs, cs->config.num_vgprs, cs->config.lds_size,
                    cs->config.scratch_bytes_per_wave);
            fprintf(f, "wave_size %u\nblock_size %u %u %u\n", cs->info.wave_size, cs->info.cs.block_size[0],
                    cs->info.cs.block_size[1], cs->info.cs.block_size[2]);
            fprintf(f, "uses_grid_size %u\n", cs->info.cs.uses_grid_size);
            fprintf(f, "address32_hi 0x%08x\n", device->compiler_info.hw.address32_hi);
            fprintf(f, "push_constant_size %u\ninline_push_constant_mask 0x%016llx\n",
                    cs->info.push_constant_size, (unsigned long long)cs->info.inline_push_constant_mask);
            const struct radv_userdata_locations *locs = &cs->info.user_sgprs_locs;
            for (unsigned i = 0; i < MAX_SETS; i++) {
               if (locs->descriptor_sets_enabled & (1u << i))
                  fprintf(f, "set %u sgpr %d count %u\n", i, locs->descriptor_sets[i].sgpr_idx,
                          locs->descriptor_sets[i].num_sgprs);
            }
            for (unsigned i = 0; i < AC_UD_MAX_UD; i++) {
               if (locs->shader_data[i].sgpr_idx >= 0)
                  fprintf(f, "ud %u sgpr %d count %u\n", i, locs->shader_data[i].sgpr_idx,
                          locs->shader_data[i].num_sgprs);
            }
            fclose(f);
         }
      }
   }
'''
if src is not None:
    src = src.replace(anchor, hook)
    open(path, "w").write(src)
    print("patched", path)

# The device's graphics preamble (radv_emit_graphics: CONTEXT_CONTROL, CLEAR_STATE and the registers RADV
# sets once), which every gfx submission calls as an IB2 and RADV_DEBUG=dumpibs does not follow:
# <prefix>.gfx_init.bin (raw dwords) and <prefix>.gfx_init.txt (decoded like dumpibs).
dpath = sys.argv[1] + "/src/amd/vulkan/radv_device.c"
dsrc = open(dpath).read()
if "RADV_PS4PROTO_DUMP" in dsrc:
    print("preamble: already patched")
else:
    danchor = "   memcpy(map, cs->b->buf, cs->b->cdw * 4);\n"
    assert dsrc.count(danchor) == 1, "preamble anchor not found"
    dhook = danchor + r'''
   {
      const char *ps4_dump = getenv("RADV_PS4PROTO_DUMP");
      if (ps4_dump) {
         const struct radv_physical_device *ps4_pdev = radv_device_physical(device);
         char path[1024];
         snprintf(path, sizeof(path), "%s.gfx_init.bin", ps4_dump);
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite(cs->b->buf, 4, cs->b->cdw, f);
            fclose(f);
         }
         snprintf(path, sizeof(path), "%s.gfx_init.txt", ps4_dump);
         f = fopen(path, "w");
         if (f) {
            struct ac_ib_parser ps4_ib = {
               .f = f,
               .ib = cs->b->buf,
               .num_dw = cs->b->cdw,
               .gfx_level = ps4_pdev->info.gfx_level,
               .family = ps4_pdev->info.family,
               .ip_type = AMD_IP_GFX,
            };
            fprintf(f, "gfx_init_va 0x%016llx\n", (unsigned long long)radv_buffer_get_va(device->gfx_init));
            ac_parse_ib(&ps4_ib, "gfx_init");
            fclose(f);
         }
      }
   }
'''
    dsrc = dsrc.replace(danchor, dhook)
    if '#include "ac_debug.h"' not in dsrc:
        first = dsrc.index("#include ")
        dsrc = dsrc[:first] + '#include "ac_debug.h"\n' + dsrc[first:]
    open(dpath, "w").write(dsrc)
    print("patched", dpath)

# Graphics: after radv_graphics_pipeline_init has the shaders (application pipelines only, not RADV's meta).
gpath = sys.argv[1] + "/src/amd/vulkan/radv_pipeline_graphics.c"
gsrc = open(gpath).read()
if "RADV_PS4PROTO_DUMP" in gsrc:
    print("graphics: already patched"); sys.exit(0)
ganchor = "   pipeline->base.pipeline_hash = *(uint64_t *)pipeline->base.blake3;\n"
assert gsrc.count(ganchor) == 1, "graphics anchor not found"
ghook = ganchor + r'''
   {
      const char *ps4_dump = getenv("RADV_PS4PROTO_DUMP");
      static const struct {
         unsigned stage;
         const char *name;
      } ps4_stages[] = {{MESA_SHADER_VERTEX, "vs"}, {MESA_SHADER_FRAGMENT, "ps"}};
      for (unsigned k = 0; ps4_dump && !pipeline->base.is_internal && k < 2; k++) {
         const struct radv_shader *sh = pipeline->base.shaders[ps4_stages[k].stage];
         if (!sh || !sh->alloc)
            continue;
         char path[1024];
         snprintf(path, sizeof(path), "%s.%s.bin", ps4_dump, ps4_stages[k].name);
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite((const char *)sh->alloc->arena->ptr + sh->alloc->offset, 1, sh->code_size, f);
            fclose(f);
         }
         snprintf(path, sizeof(path), "%s.%s.txt", ps4_dump, ps4_stages[k].name);
         f = fopen(path, "w");
         if (!f)
            continue;
         fprintf(f, "stage %s\ncode_size %u\nexec_size %u\n", ps4_stages[k].name, sh->code_size, sh->exec_size);
         fprintf(f, "is_ngg %u\nwave_size %u\n", sh->info.is_ngg, sh->info.wave_size);
         fprintf(f, "rsrc1 0x%08x\nrsrc2 0x%08x\nrsrc3 0x%08x\n", sh->config.rsrc1, sh->config.rsrc2,
                 sh->config.rsrc3);
         fprintf(f, "num_sgprs %u\nnum_vgprs %u\nscratch_bytes_per_wave %u\nlds_size %u\n", sh->config.num_sgprs,
                 sh->config.num_vgprs, sh->config.scratch_bytes_per_wave, sh->config.lds_size);
         fprintf(f, "spi_ps_input_ena 0x%08x\nspi_ps_input_addr 0x%08x\n", sh->config.spi_ps_input_ena,
                 sh->config.spi_ps_input_addr);
         fprintf(f, "address32_hi 0x%08x\n", device->compiler_info.hw.address32_hi);
         fprintf(f, "push_constant_size %u\ninline_push_constant_mask 0x%016llx\n", sh->info.push_constant_size,
                 (unsigned long long)sh->info.inline_push_constant_mask);
         const struct radv_userdata_locations *locs = &sh->info.user_sgprs_locs;
         for (unsigned i = 0; i < MAX_SETS; i++) {
            if (locs->descriptor_sets_enabled & (1u << i))
               fprintf(f, "set %u sgpr %d count %u\n", i, locs->descriptor_sets[i].sgpr_idx,
                       locs->descriptor_sets[i].num_sgprs);
         }
         for (unsigned i = 0; i < AC_UD_MAX_UD; i++) {
            if (locs->shader_data[i].sgpr_idx >= 0)
               fprintf(f, "ud %u sgpr %d count %u\n", i, locs->shader_data[i].sgpr_idx,
                       locs->shader_data[i].num_sgprs);
         }
         fclose(f);
      }
   }
'''
gsrc = gsrc.replace(ganchor, ghook)
open(gpath, "w").write(gsrc)
print("patched", gpath)
