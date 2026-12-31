// SPDX-License-Identifier: GPL-2.0-or-later
//
// HelixSR for PS5 games. Kyty upscales PSSR with "FSR" when its folder (--fsr-folder) has amd_fidelityfx_loader_vk.dll,
// which it opens as a library of this system: under that name lies this file. It has the four calls of AMD's loader and
// passes them to HelixSR's unchanged Windows upscaler (upscaler_vk.dll beside it, or BCCS_HELIX_DLL) through pe_host.
// Works for every game that asks for PSSR; nothing here knows a game.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "pe_host.h"
#define __declspec(x)
#include "ffx/ffx_upscale.h"

#define EXPORT __attribute__((visibility("default")))
#define BACKEND_VK 0x0000003u
struct Backend {
	ffxCreateContextDescHeader header;
	VkDevice                   device;
	VkPhysicalDevice           physical;
	void*                      get;
};

static pthread_mutex_t         g_lock = PTHREAD_MUTEX_INITIALIZER; // the DLL's C runtime is used by one thread at a time
static void                   *g_create, *g_destroy, *g_dispatch, *g_query;
static bool                    g_tried;
static void*                   g_vulkan;
static PFN_vkGetDeviceProcAddr g_gdpa;

static __attribute__((ms_abi)) void* WinGdpa(VkDevice d, const char* n);
static __attribute__((ms_abi)) void* WinGipa(VkInstance i, const char* n) {
	if (!strcmp(n, "vkGetInstanceProcAddr")) return (void*)WinGipa;
	if (!strcmp(n, "vkGetDeviceProcAddr")) return (void*)WinGdpa;
	void* f = dlsym(g_vulkan, n); // the loader's own entry points need no instance, and there is none to be had here
	char  core[96];
	const size_t len = strlen(n);
	if (!f && len > 3 && len < sizeof core && !strcmp(n + len - 3, "KHR")) memcpy(core, n, len - 3), core[len - 3] = 0, f = dlsym(g_vulkan, core);
	if (!f && i) f = (void*)((PFN_vkGetInstanceProcAddr)dlsym(g_vulkan, "vkGetInstanceProcAddr"))(i, n);
	return f ? pe_thunk(f) : NULL;
}
static __attribute__((ms_abi)) void* WinGdpa(VkDevice d, const char* n) {
	if (!strcmp(n, "vkGetDeviceProcAddr")) return (void*)WinGdpa;
	void* f = g_gdpa ? (void*)g_gdpa(d, n) : NULL;
	return f ? pe_thunk(f) : NULL;
}
static void* Resolve(void* user, const char* n) { (void)user; return WinGipa(NULL, n); }

static __attribute__((ms_abi)) void Message(uint32_t type, const wchar_t* m) {
	const uint16_t* w = (const uint16_t*)m;
	char            t[512];
	size_t          i = 0;
	for (; w && w[i] && i + 1 < sizeof t; i++) t[i] = w[i] < 128 ? (char)w[i] : '?';
	t[i] = 0;
	fprintf(stderr, "[helix] %s: %s\n", type ? "warning" : "error", t);
}

static ffxReturnCode_t Call(void* fn, void* a, const void* b) {
	return fn ? (ffxReturnCode_t)pe_call(fn, (uint64_t)a, (uint64_t)b, 0, 0) : FFX_API_RETURN_ERROR;
}

static bool Load(void) {
	if (g_tried) return g_create != NULL;
	g_tried = true;
	char        path[4096], err[256] = "";
	const char* set = getenv("BCCS_HELIX_DLL");
	Dl_info     me;
	if (set && *set) snprintf(path, sizeof path, "%s", set);
	else {
		if (!dladdr((void*)Load, &me) || !me.dli_fname) return false;
		const char* slash = strrchr(me.dli_fname, '/');
		snprintf(path, sizeof path, "%.*supscaler_vk.dll", slash ? (int)(slash + 1 - me.dli_fname) : 0, me.dli_fname);
	}
	if (!(g_vulkan = dlopen("libvulkan.so.1", RTLD_NOW))) { fprintf(stderr, "[helix] %s\n", dlerror()); return false; }
	PeModule* dll = pe_load(path, Resolve, NULL, err, sizeof err);
	if (!dll) { fprintf(stderr, "[helix] %s: %s\n", path, err); return false; }
	g_destroy = pe_export(dll, "ffxDestroyContext"), g_dispatch = pe_export(dll, "ffxDispatch"), g_query = pe_export(dll, "ffxQuery");
	if (g_destroy && g_dispatch && g_query) g_create = pe_export(dll, "ffxCreateContext");
	if (!g_create) fprintf(stderr, "[helix] %s is not an upscaler\n", path);
	return g_create != NULL;
}

EXPORT ffxReturnCode_t ffxQuery(ffxContext* context, ffxQueryDescHeader* desc) {
	pthread_mutex_lock(&g_lock);
	ffxReturnCode_t rc = FFX_API_RETURN_ERROR;
	if (Load()) {
		if (desc->type == FFX_API_QUERY_DESC_TYPE_GET_VERSIONS) {
			// AMD's loader is given the backend's three handles here, the upscaler itself wants the device.
			struct ffxQueryDescGetVersions q = *(struct ffxQueryDescGetVersions*)desc;
			const VkDevice device = q.device ? *(VkDevice*)q.device : VK_NULL_HANDLE;
			if (q.device) g_gdpa = (PFN_vkGetDeviceProcAddr)((void**)q.device)[2];
			q.device = device;
			rc = Call(g_query, context, &q);
		} else rc = Call(g_query, context, desc);
	}
	pthread_mutex_unlock(&g_lock);
	return rc;
}

EXPORT ffxReturnCode_t ffxCreateContext(ffxContext* context, ffxCreateContextDescHeader* desc, const ffxAllocationCallbacks* memory) {
	(void)memory;
	struct Backend be = {.header.type = BACKEND_VK};
	const struct ffxCreateContextDescUpscale* up = NULL;
	for (const ffxCreateContextDescHeader* h = desc; h; h = h->pNext) {
		if (h->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE) up = (const struct ffxCreateContextDescUpscale*)h;
		if (h->type == BACKEND_VK) be = *(const struct Backend*)h;
	}
	if (!up || !be.device) return FFX_API_RETURN_ERROR_PARAMETER;
	pthread_mutex_lock(&g_lock);
	ffxReturnCode_t rc = FFX_API_RETURN_ERROR;
	if (Load()) {
		g_gdpa = (PFN_vkGetDeviceProcAddr)be.get;
		be.header.pNext = NULL, be.get = (void*)WinGdpa;
		struct ffxCreateContextDescUpscale cd = *up;
		cd.header.pNext = &be.header, cd.fpMessage = (ffxApiMessage)(void*)Message;
		rc = Call(g_create, context, &cd);
		fprintf(stderr, "[helix] %ux%u to %ux%u, flags %x: %u\n", cd.maxRenderSize.width, cd.maxRenderSize.height,
		        cd.maxUpscaleSize.width, cd.maxUpscaleSize.height, cd.flags, rc);
	}
	pthread_mutex_unlock(&g_lock);
	return rc;
}

EXPORT ffxReturnCode_t ffxDestroyContext(ffxContext* context, const ffxAllocationCallbacks* memory) {
	(void)memory;
	pthread_mutex_lock(&g_lock);
	const ffxReturnCode_t rc = Call(g_destroy, context, NULL);
	pthread_mutex_unlock(&g_lock);
	return rc;
}

EXPORT ffxReturnCode_t ffxDispatch(ffxContext* context, const ffxDispatchDescHeader* desc) {
	pthread_mutex_lock(&g_lock);
	const ffxReturnCode_t rc = Call(g_dispatch, context, desc);
	static uint64_t n;
	if (!rc && (++n == 1 || n == 600)) fprintf(stderr, "[helix] frame %llu upscaled\n", (unsigned long long)n);
	pthread_mutex_unlock(&g_lock);
	return rc;
}
