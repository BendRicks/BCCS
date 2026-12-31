# PS4 native prototype: SPIR-V -> NIR -> ACO with our own ABI (no Vulkan device).
ps4aco_args = {
  'include_directories' : [inc_include, inc_src, inc_amd, inc_amd_common, inc_compiler, inc_util],
  'link_with' : [libamd_common, libamdgpu_addrlib],
  'dependencies' : [idep_aco, idep_vtn, idep_nir, idep_mesautil, idep_amd_generated_headers,
                    dep_libdrm_amdgpu, dep_thread, dep_m, dep_dl],
}
executable(
  'ps4_aco',
  'ps4_aco.c',
  c_args : [no_override_init_args],
  install : true,
  kwargs : ps4aco_args,
)

# The same compiler as a library for the live path (shadow/): only the ps4aco_* functions are visible, so
# Mesa's code inside does not meet the copy in the Vulkan driver the emulator loads.
shared_library(
  'ps4aco',
  'ps4_aco.c',
  c_args : [no_override_init_args, '-DPS4ACO_LIB'],
  gnu_symbol_visibility : 'hidden',
  link_args : ['-Wl,-Bsymbolic', '-Wl,--exclude-libs,ALL'],
  install : true,
  kwargs : ps4aco_args,
)

# The native draw's depth surface: layout and readback through ac_surface/addrlib (no Vulkan device).
executable(
  'ps4_dsurf',
  'ps4_dsurf.c',
  include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_util],
  link_with : [libamd_common, libamdgpu_addrlib],
  dependencies : [idep_mesautil, idep_amd_generated_headers, dep_libdrm_amdgpu, dep_thread, dep_m, dep_dl],
  c_args : [no_override_init_args],
  install : true,
)
