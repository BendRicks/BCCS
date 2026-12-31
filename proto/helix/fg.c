// SPDX-License-Identifier: GPL-2.0-or-later
// See fg.h.
#include "fg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hv.h"
#include "pe_host.h"
#define __declspec(x)
#include "ffx_framegen.h"
#include "hx_cs.inc"

static GpuProg kStill = {.c = kStillCode, .bytes = sizeof kStillCode, .rsrc = {STILL_RSRC}, .group = {8, 8, 1}};
static GpuProg kMend = {.c = kMendCode, .bytes = sizeof kMendCode, .rsrc = {MEND_RSRC}, .group = {8, 8, 1}};

typedef struct { // FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK
	ffxApiHeader header;
	VkDevice     device;
	VkPhysicalDevice physical;
	void*        proc;
} FgBackend;

struct Fg {
	FgInfo in;
	void  *create, *destroy, *dispatch, *configure, *query;
	ffxContext ctx;
	uint64_t frame;
	bool     first, forgot; // forgot: what stood still before is no longer known
	Bo       still;
	char     version[64];
};

static __attribute__((ms_abi)) void* WinGdpa(void* d, const char* n);
static __attribute__((ms_abi)) void* WinGipa(void* i, const char* n) {
	(void)i;
	if (!strcmp(n, "vkGetInstanceProcAddr")) return (void*)WinGipa;
	if (!strcmp(n, "vkGetDeviceProcAddr")) return (void*)WinGdpa;
	void* f = hv_proc(n);
	return f ? pe_thunk(f) : NULL;
}
static __attribute__((ms_abi)) void* WinGdpa(void* d, const char* n) { return WinGipa(d, n); }
static void* Resolve(void* user, const char* n) {
	(void)user;
	if (!strcmp(n, "vkGetInstanceProcAddr")) return (void*)WinGipa;
	if (!strcmp(n, "vkGetDeviceProcAddr")) return (void*)WinGdpa;
	return pe_thunk(hv_import(n));
}
static __attribute__((ms_abi)) void Message(uint32_t type, const wchar_t* m) {
	const uint16_t* w = (const uint16_t*)m;
	char            t[512];
	size_t          i = 0;
	for (; w && w[i] && i + 1 < sizeof t; i++) t[i] = w[i] < 128 ? (char)w[i] : '?';
	t[i] = 0;
	fprintf(stderr, "[frames] %s: %s\n", type ? "warning" : "error", t);
}
static uint32_t CallFfx(void* fn, void* a, void* b, void* c) { return (uint32_t)pe_call(fn, (uint64_t)a, (uint64_t)b, (uint64_t)c, 0); }
static uint32_t Format(uint32_t f) {
	switch (f) {
	case G_RGBA8: return FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
	case G_RGBA16F: return FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
	case G_R32F: return FFX_API_SURFACE_FORMAT_R32_FLOAT;
	case G_RG16F: return FFX_API_SURFACE_FORMAT_R16G16_FLOAT;
	default: return FFX_API_SURFACE_FORMAT_UNKNOWN;
	}
}
static VkFormat Vk(uint32_t f) { return f == G_RGBA8 ? VK_FORMAT_R8G8B8A8_UNORM : f == G_RGBA16F ? VK_FORMAT_R16G16B16A16_SFLOAT : f == G_R32F ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R16G16_SFLOAT; }

Fg* fg_create(const FgInfo* info, char* err, size_t errlen) {
	static PeModule* dll; // stays for the life of the process
	Fg* f = calloc(1, sizeof *f);
	if (!f) return snprintf(err, errlen, "out of memory"), NULL;
	f->in = *info, f->first = f->forgot = true;
	if (hv_open(info->server, info->lib)) { snprintf(err, errlen, "%s does not start", info->server); goto fail; }
	if (!dll) dll = pe_load(info->dll, Resolve, NULL, err, errlen);
	if (!dll) goto fail;
	f->create = pe_export(dll, "ffxCreateContext"), f->destroy = pe_export(dll, "ffxDestroyContext"), f->dispatch = pe_export(dll, "ffxDispatch");
	f->configure = pe_export(dll, "ffxConfigure"), f->query = pe_export(dll, "ffxQuery");
	if (!f->create || !f->destroy || !f->dispatch || !f->configure || !f->query) { snprintf(err, errlen, "%s has no frame generation", info->dll); goto fail; }

	uint64_t    ids[8] = {0}, n = 8;
	const char* names[8] = {0};
	struct ffxQueryDescGetVersions q = {.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS, .createDescType = FG_CREATE, .device = HV_DEVICE, .outputCount = &n, .versionIds = ids, .versionNames = names};
	uint32_t rc = CallFfx(f->query, NULL, &q, NULL);
	if (rc || !n) { snprintf(err, errlen, "it lists no versions (%u)", rc); goto fail; }
	snprintf(f->version, sizeof f->version, "%s", names[0] ? names[0] : "?");
	struct ffxConfigureDescGlobalDebug1 say = {.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG1, .fpMessage = (ffxApiMessage)(void*)Message, .debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_VERBOSE};
	CallFfx(f->configure, NULL, &say, NULL);
	const bool checks = getenv("FG_CHECKS") != NULL;
	FgBackend be = {.header.type = 3, .device = HV_DEVICE, .physical = HV_PHYSICAL, .proc = (void*)WinGdpa};
	FgCreate  c = {.header = {FG_CREATE, &be.header}, .flags = (info->inverted ? FG_CREATE_DEPTH_INVERTED : 0) | (checks ? FG_CREATE_CHECKS : 0), .display = {info->out_w, info->out_h}, .render = {info->in_w, info->in_h}, .format = Format(info->format)};
	rc = CallFfx(f->create, &f->ctx, &c, NULL);
	if (rc || hv_failed()) { snprintf(err, errlen, "it did not start (%u)", rc); goto fail; }
	if (GpuMake(&f->still, GpuImageSize(info->in_w, info->in_h, GPU_TILED, G_R8), 0xF80000000ull, GPU_GTT_WC, false)) { snprintf(err, errlen, "no memory for the pictures"); goto fail; }
	return f;
fail:
	fg_destroy(f);
	return NULL;
}
void fg_destroy(Fg* f) {
	if (!f) return;
	if (f->ctx) CallFfx(f->destroy, &f->ctx, NULL, NULL);
	hv_close();
	GpuFree(&f->still);
	free(f);
}
static struct FfxApiResource Res(const Img* i, VkImage* vk, uint32_t w, uint32_t h, bool out) {
	struct FfxApiResource r;
	memset(&r, 0, sizeof r);
	r.resource = (void*)(*vk = hv_wrap(i, Vk(i->format)));
	r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D, r.description.format = Format(i->format);
	r.description.width = w, r.description.height = h, r.description.depth = r.description.mipCount = 1;
	r.description.usage = out ? FFX_API_RESOURCE_USAGE_UAV : FFX_API_RESOURCE_USAGE_READ_ONLY;
	r.state = out ? FFX_API_RESOURCE_STATE_UNORDERED_ACCESS : FFX_API_RESOURCE_STATE_COMPUTE_READ;
	return r;
}
// AMD's code takes a game's letters for a part of the scene behind them, and a turn of the camera tears them.
static int Mend(Fg* f, const FgFrame* n) {
	const FgInfo* const in = &f->in;
	const Img still = {&f->still, in->in_w, in->in_h, GPU_TILED, G_R8, 0, 0, 0, 0};
	if (GpuProgram(&kStill) || GpuProgram(&kMend)) return -1;
	for (int i = 0; i < 2; i++) {
		uint64_t        va;
		uint32_t* const t = (uint32_t*)GpuTable(2048 + 128, &va);
		memset(t, 0, 2048 + 128);
		GpuTexture(&n->colour, t), GpuTexture(&n->last, t + 8), GpuTexture(&n->depth, t + 16), GpuTexture(&still, t + 24);
		if (i) GpuTexture(&n->made, t + 32), GpuTexture(&n->motion, t + 48);
		GpuSampler(true, true, t + (i ? 40 : 32));
		float* const p = (float*)(t + 512);
		const float  w = (float)in->out_w, h = (float)in->out_h;
		memcpy(p, n->reproj, 32), memcpy(p + 8, n->reproj + 12, 16), memcpy(p + 12, n->depth_scale, 8);
		p[18] = p[19] = 1;
		if (n->rect[2]) p[16] = (float)n->rect[0] / w, p[17] = (float)n->rect[1] / h, p[18] = (float)n->rect[2] / w, p[19] = (float)n->rect[3] / h;
		t[512 + 20] = in->in_w, t[512 + 21] = in->in_h, t[512 + 22] = in->out_w, t[512 + 23] = in->out_h, t[512 + 24] = f->forgot;
		GpuDispatch(i ? &kMend : &kStill, va, ((i ? in->out_w : in->in_w) + 7) / 8, ((i ? in->out_h : in->in_h) + 7) / 8, 1);
		GpuBarrier();
	}
	f->forgot = false;
	return 0;
}
int fg_record(Fg* f, const FgFrame* n, char* err, size_t errlen) {
	const FgInfo* const in = &f->in;
	VkImage  vk[4] = {0};
	uint32_t rc;
	f->frame++;
	FgConfigure c;
	memset(&c, 0, sizeof c);
	c.header.type = FG_CONFIGURE, c.enabled = true, c.flags = FG_NO_SWAPCHAIN, c.rect = n->rect[2] ? (struct FfxApiRect2D){n->rect[0], n->rect[1], n->rect[2], n->rect[3]} : (struct FfxApiRect2D){0, 0, (int32_t)in->out_w, (int32_t)in->out_h}, c.frame = f->frame;
	if ((rc = CallFfx(f->configure, &f->ctx, &c, NULL))) return snprintf(err, errlen, "it refused its settings (%u)", rc), -1;

	FgCamera  k = {.header.type = FG_PREPARE_CAMERA, .up = {0, 1, 0}, .right = {1, 0, 0}, .forward = {0, 0, 1}};
	FgPrepare p;
	memset(&p, 0, sizeof p);
	p.header = (ffxApiHeader){FG_PREPARE, &k.header}, p.frame = f->frame, p.commands = HV_COMMANDS, p.render = (struct FfxApiDimensions2D){in->in_w, in->in_h};
	p.jitter = (struct FfxApiFloatCoords2D){n->jitter[0], n->jitter[1]}, p.motion_scale = (struct FfxApiFloatCoords2D){1, 1};
	p.dt_ms = n->dt_ms, p.near_z = n->near_z, p.far_z = n->far_z, p.fov_y = n->fov_y, p.metres = 1;
	p.depth = Res(&n->depth, &vk[0], in->in_w, in->in_h, false), p.motion = Res(&n->motion, &vk[1], in->in_w, in->in_h, false);
	rc = CallFfx(f->dispatch, &f->ctx, &p, NULL);
	if (!rc) {
		GpuBarrier();
		FgDispatch d;
		memset(&d, 0, sizeof d);
		d.header.type = FG_DISPATCH, d.commands = HV_COMMANDS, d.n = 1, d.reset = n->reset || f->first, d.luminance[1] = 200, d.rect = c.rect, d.frame = f->frame;
		d.colour = Res(&n->colour, &vk[2], in->out_w, in->out_h, false), d.out[0] = Res(&n->made, &vk[3], in->out_w, in->out_h, true);
		rc = CallFfx(f->dispatch, &f->ctx, &d, NULL);
	}
	for (int i = 0; i < 4; i++) hv_unwrap(vk[i]);
	if (rc || hv_failed()) return snprintf(err, errlen, "it refused the frame (%u)", rc), -1;
	f->first = false;
	GpuBarrier();
	if (n->reset) f->forgot = true;
	if (n->last.bo && !n->reset && Mend(f, n)) return snprintf(err, errlen, "no room for the programs"), -1;
	return 0;
}
const char* fg_version(const Fg* f) { return f->version; }
