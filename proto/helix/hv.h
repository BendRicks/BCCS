// SPDX-License-Identifier: GPL-2.0-or-later
//
// The functions of Vulkan's interface that HelixSR's upscaler and AMD's frame generation ask for, over our own memory, compiler and commands
// (../screen/bcps_gpu.h, ../aco). No Vulkan driver and no libvulkan: the header gives the shapes of the structures only.
// What it can: 2D images, one set of descriptors per pipeline, compute. Anything else is refused and said.
#pragma once
#include <vulkan/vulkan_core.h>

#include "../screen/bcps_gpu.h"

// SERVER: bcps_aco_server, LIB: libps4aco.so. 0 or -1. Each user (hx.c, fg.c) opens it once; the last hv_close ends it.
int   hv_open(const char* server, const char* lib);
void  hv_close(void); // the GPU has finished; what the upscaler has not given back goes
void* hv_proc(const char* name); // NULL: not one of them, and it is said
void* hv_import(const char* name); // the same for a DLL that names all it could ever want: what is not here refuses when it is called
VkImage hv_wrap(const Img* image, VkFormat format); // an image of ours; hv_unwrap or hv_close ends it
void  hv_unwrap(VkImage image);
bool  hv_failed(void); // something was refused since hv_open: do not run what was recorded
// SPIR-V to a program in memory of its own.
int   hv_program(const uint32_t* spv, size_t words, bool wave32, GpuProg* p, Bo* code);
#define HV_DEVICE ((VkDevice)(uintptr_t)0x10)
#define HV_PHYSICAL ((VkPhysicalDevice)(uintptr_t)0x20)
#define HV_COMMANDS ((VkCommandBuffer)(uintptr_t)0x30)
