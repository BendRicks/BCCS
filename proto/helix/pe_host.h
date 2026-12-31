// SPDX-License-Identifier: GPL-2.0-or-later
//
// Loads an unmodified x64 Windows DLL that needs only the C runtime and a handful of KERNEL32 calls into a Linux
// process and calls its exports. Written for HelixSR's Vulkan upscaler (amd_fidelityfx_upscaler_vk.dll): the file is
// mapped, relocated and bound the way any PE loader does it; nothing in it is changed or looked into.
//
// Up to four stay loaded side by side, one loads at a time: the upscaler, and AMD's amd_fidelityfx_vk.dll for frame generation.
//
// Calls from the DLL into Vulkan go through small stubs that change the calling convention. GS (the Windows thread
// block) is set only while the DLL runs: shadPS4 keeps its own things there.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PeModule PeModule;
typedef void* (*PeResolve)(void* user, const char* name); // an address the DLL can call (pe_thunk), NULL if there is none

// RESOLVE answers GetProcAddress on "vulkan-1.dll" (of the first DLL) and what a DLL imports from it.
PeModule* pe_load(const char* path, PeResolve resolve, void* user, char* err, size_t errlen);
void*     pe_export(PeModule* m, const char* name);
// An address the DLL can call for a host function that takes only integers and pointers (up to 16).
void*     pe_thunk(void* host_fn);
// Calls a Windows function with up to 4 integer arguments on this thread.
uint64_t  pe_call(void* fn, uint64_t a, uint64_t b, uint64_t c, uint64_t d);

#ifdef __cplusplus
}
#endif
