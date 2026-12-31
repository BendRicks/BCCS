#!/usr/bin/env python3
"""A NIR intrinsic for reading one element of a vector by a uniform index, which ACO turns into v_movrels_b32 (GFX10).
aco/ps4_aco.c makes it from the chains of selects that a register read relative to M0 becomes on the way through
SPIR-V. Argument: the Mesa tree."""
import sys
M = sys.argv[1] + '/src/'
def edit(path, marker, old, new, count=1):
    p = M + path; s = open(p).read()
    if marker in s: return print('already', path)
    assert s.count(old) == count, (path, s.count(old))
    open(p, 'w').write(s.replace(old, new)); print('patched', path)
edit('compiler/nir/nir_intrinsics.py', 'movrels_amd',
     '# Compiled to v_permlane16_b32. src = [ value, lanesel_lo, lanesel_hi ]\n',
     '# Compiled to v_movrels_b32: src[0][src[1]], src[1] uniform and inside the vector. src = [ vector, index ]\n'
     'intrinsic("movrels_amd", src_comp=[0, 1], dest_comp=1, bit_sizes=[32], flags=[CAN_REORDER, CAN_ELIMINATE])\n'
     '# Compiled to v_permlane16_b32. src = [ value, lanesel_lo, lanesel_hi ]\n')
edit('compiler/nir/nir_divergence_analysis.c', 'movrels_amd',
     '   case nir_intrinsic_lane_permute_16_amd:\n', '   case nir_intrinsic_lane_permute_16_amd:\n   case nir_intrinsic_movrels_amd:\n')
edit('amd/compiler/instruction_selection/aco_isel_setup.cpp', 'movrels_amd',
     '               case nir_intrinsic_lane_permute_16_amd:\n',
     '               case nir_intrinsic_lane_permute_16_amd:\n               case nir_intrinsic_movrels_amd:\n')
edit('amd/compiler/instruction_selection/aco_select_nir_intrinsics.cpp', 'movrels_amd',
     '   case nir_intrinsic_lane_permute_16_amd:\n   case nir_intrinsic_lane_permute_x16_amd: {\n',
     '''   case nir_intrinsic_movrels_amd: {
      assert(ctx->program->gfx_level >= GFX10 && ctx->program->gfx_level < GFX11);
      Temp vec = as_vgpr(ctx, get_ssa_temp(ctx, instr->src[0].ssa));
      Temp idx = bld.as_uniform(get_ssa_temp(ctx, instr->src[1].ssa));
      bld.vop1(aco_opcode::v_movrels_b32, Definition(get_ssa_temp(ctx, &instr->def)), Operand(vec),
               bld.m0((Temp)bld.copy(bld.def(s1, m0), idx)));
      break;
   }
   case nir_intrinsic_lane_permute_16_amd:
   case nir_intrinsic_lane_permute_x16_amd: {
''')
