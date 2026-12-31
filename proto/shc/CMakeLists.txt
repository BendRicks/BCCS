# PS4 native prototype: shadPS4's shader recompiler built on its own, plus the ps4_shc driver.
cmake_minimum_required(VERSION 3.22)
project(ps4_shc C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SRC_ROOT "$ENV{HOME}/Projects/BCPS/src" CACHE PATH "pinned sources")
set(SHAD "${SRC_ROOT}/shadPS4/src")

find_package(fmt REQUIRED)
find_package(Boost REQUIRED)
find_package(Vulkan REQUIRED)
find_package(SPIRV-Headers QUIET)

file(GLOB_RECURSE RECOMPILER_SRC CONFIGURE_DEPENDS "${SHAD}/shader_recompiler/*.cpp")
list(FILTER RECOMPILER_SRC EXCLUDE REGEX "flatten_extended_userdata_pass\\.cpp$")
file(GLOB_RECURSE SIRIT_SRC "${SRC_ROOT}/sirit/src/*.cpp")

add_library(sirit STATIC ${SIRIT_SRC})
target_include_directories(sirit PUBLIC "${SRC_ROOT}/sirit/include" PRIVATE "${SRC_ROOT}/sirit/src")
target_compile_options(sirit PRIVATE -w)

# shadPS4's recompiler with our SRT back end and the gcn2spv core: shared by ps4_shc and libbcps_shadow.so.
add_library(recompiler OBJECT gcn2spv.cpp stubs.cpp srt_pass.cpp ${RECOMPILER_SRC}
            "${SHAD}/video_core/amdgpu/pixel_format.cpp" "${SHAD}/video_core/amdgpu/tiling.cpp")
# Name of the compile cache's directory: a hash of everything that decides the recompiler's output (gcn2spv.cpp).
file(GLOB_RECURSE SPV_SOURCES CONFIGURE_DEPENDS "${SHAD}/shader_recompiler/*.cpp" "${SHAD}/shader_recompiler/*.h"
     "${SHAD}/video_core/amdgpu/*.cpp" "${SHAD}/video_core/amdgpu/*.h" "${SRC_ROOT}/sirit/src/*.cpp"
     "${SRC_ROOT}/sirit/src/*.h")
list(APPEND SPV_SOURCES "${CMAKE_SOURCE_DIR}/gcn2spv.cpp" "${CMAKE_SOURCE_DIR}/gcn2spv.h" "${CMAKE_SOURCE_DIR}/stubs.cpp"
     "${CMAKE_SOURCE_DIR}/srt_pass.cpp" "${CMAKE_SOURCE_DIR}/../run/srt_vm.h")
list(SORT SPV_SOURCES)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${SPV_SOURCES})
set(SPV_HASHES "")
foreach(f IN LISTS SPV_SOURCES)
    file(SHA256 "${f}" h)
    string(APPEND SPV_HASHES "${h}")
endforeach()
string(SHA256 SPV_HASH "${SPV_HASHES}")
string(SUBSTRING "${SPV_HASH}" 0 16 SPV_HASH)
set_property(SOURCE gcn2spv.cpp APPEND PROPERTY COMPILE_DEFINITIONS "BCPS_SPV_SOURCES=\"${SPV_HASH}\"")

set(SHC_INCLUDES_BEFORE "${CMAKE_SOURCE_DIR}/stubs" "${CMAKE_SOURCE_DIR}" "${CMAKE_SOURCE_DIR}/../run")
set(SHC_INCLUDES "${SHAD}" "${SRC_ROOT}/shadPS4" "${SRC_ROOT}/magic_enum/include" "${SRC_ROOT}/xbyak"
    "${SRC_ROOT}/half/include")
target_include_directories(recompiler BEFORE PRIVATE ${SHC_INCLUDES_BEFORE})
target_include_directories(recompiler PRIVATE ${SHC_INCLUDES})
target_compile_definitions(recompiler PRIVATE BOOST_ASIO_STANDALONE)
# Frame pointers: the sampler (shadow/bcps_samp.h) walks the stack by them.
target_compile_options(recompiler PRIVATE -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer -Wno-everything -fvisibility=hidden -fvisibility-inlines-hidden)
target_link_libraries(recompiler PRIVATE fmt::fmt sirit Vulkan::Headers)
set_source_files_properties(gcn2spv.cpp PROPERTIES COMPILE_OPTIONS "-O3;-march=native")
set_target_properties(sirit PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(sirit PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)

add_executable(ps4_shc ps4_shc.cpp $<TARGET_OBJECTS:recompiler>)
target_include_directories(ps4_shc BEFORE PRIVATE ${SHC_INCLUDES_BEFORE})
target_include_directories(ps4_shc PRIVATE ${SHC_INCLUDES})
target_compile_definitions(ps4_shc PRIVATE BOOST_ASIO_STANDALONE)
target_compile_options(ps4_shc PRIVATE -Wno-everything)
target_link_libraries(ps4_shc PRIVATE sirit fmt::fmt Vulkan::Vulkan)

# The live path's shadow mode (../shadow): the recompiler, the native state/ps4gfx library and the cache, as
# one library shadPS4 loads with dlopen. Only bcps_shadow_* is visible, so the recompiler copy inside does not
# meet shadPS4's own.
set(NATIVE "${CMAKE_SOURCE_DIR}/../native")
set(SHADOW "${CMAKE_SOURCE_DIR}/../shadow")
add_library(bcps_shadow SHARED "${SHADOW}/bcps_shadow.cpp" "${SHADOW}/bcps_native.c" "${SHADOW}/bcps_mt.c" "${SHADOW}/bcps_pin.c" "${SHADOW}/bcps_delta.c"
            "${NATIVE}/ps4state.c"
            "${NATIVE}/ps4gfx.c" $<TARGET_OBJECTS:recompiler>)
target_include_directories(bcps_shadow BEFORE PRIVATE ${SHC_INCLUDES_BEFORE} "${NATIVE}" "${SHADOW}")
target_include_directories(bcps_shadow PRIVATE ${SHC_INCLUDES})
target_compile_definitions(bcps_shadow PRIVATE BOOST_ASIO_STANDALONE)
target_compile_options(bcps_shadow PRIVATE -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer -fvisibility=hidden -O3 -march=native -mtls-dialect=gnu2
                       $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
                       $<$<COMPILE_LANGUAGE:CXX>:-Wno-everything> $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra>)
target_link_options(bcps_shadow PRIVATE -Wl,--exclude-libs,ALL -Wl,-Bsymbolic -Wl,--no-undefined)
target_link_libraries(bcps_shadow PRIVATE sirit fmt::fmt Vulkan::Headers dl m pthread) # no libvulkan

# The ACO compile server libbcps_shadow.so starts with posix_spawn (it looks for it next to itself).
add_executable(bcps_aco_server "${SHADOW}/bcps_aco_server.c")
target_compile_options(bcps_aco_server PRIVATE -O2 -Wall -Wextra)
target_link_libraries(bcps_aco_server PRIVATE dl)
add_dependencies(bcps_shadow bcps_aco_server)

add_executable(shadow_replay "${SHADOW}/shadow_replay.c")
target_include_directories(shadow_replay PRIVATE "${SHADOW}")
target_link_libraries(shadow_replay PRIVATE bcps_shadow pthread)
